"""双流 Transformer（XLNet 式）：内容流按生成时间因果，预测来自只含位置的查询流。

每个词的预测只读到调度允许它看到的词；PlanLM 在此基础上给每块加 K 个离散计划码。
阶段 3 的 LatentLM、WindowLM 在 stage3/models.py，复用这里的 TwoStreamLayer。
"""


import torch
from torch import nn
import torch.nn.functional as F

from common.layers import RMSNorm, SwiGLU


def rope_cache(length, head_dim, base=10000.0, device=None):
    if head_dim % 2:
        raise ValueError("RoPE requires an even head_dim")
    inv_freq = 1.0 / (
        base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    pos = torch.arange(length, device=device, dtype=torch.float32)
    angles = pos[:, None] * inv_freq[None, :]
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    calc = torch.float64 if x.dtype == torch.float64 else torch.float32
    x1, x2 = x.to(calc).chunk(2, dim=-1)
    c = cos.to(calc)[None, None, :, :]
    s = sin.to(calc)[None, None, :, :]
    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).to(x.dtype)


class TwoStreamLayer(nn.Module):
    def __init__(self, dim, heads, ff_dim):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = RMSNorm(dim), RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.ff = SwiGLU(dim, ff_dim)

    def forward(self, content, query, mask, rope=None):
        batch, n, width = content.shape
        x = torch.cat((content, query), 1)
        q, k, v = (
            self.qkv(self.norm1(x))
            .view(batch, x.shape[1], 3, self.heads, width // self.heads)
            .transpose(1, 3)
            .unbind(2)
        )
        # 两个流的 key/value 都只来自内容流；查询流不被任何位置读取。
        k, v = k[:, :, :n], v[:, :, :n]
        if rope is not None:
            q_cos, q_sin, k_cos, k_sin = rope
            q = apply_rope(q, q_cos, q_sin)
            k = apply_rope(k, k_cos, k_sin)
        value = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.out(value.transpose(1, 2).reshape(batch, x.shape[1], width))
        x = x + self.ff(self.norm2(x))
        return x[:, :n], x[:, n:]


class TwoStreamLM(nn.Module):
    POS_EMBS = ("learned", "rope")

    def __init__(self, vocab_size, length, dim, layers, heads, ff_dim, pos_emb="learned"):
        super().__init__()
        if pos_emb not in self.POS_EMBS:
            raise ValueError(f"pos_emb must be one of {self.POS_EMBS}")
        self.pos_emb = pos_emb
        self.token = nn.Embedding(vocab_size, dim)
        if pos_emb == "learned":
            self.position = nn.Embedding(length, dim)
            self.query = nn.Parameter(torch.zeros(dim))
        else:
            self.position = None
            self.query = nn.Parameter(torch.empty(dim))
            cos, sin = rope_cache(length, dim // heads)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        self.layers = nn.ModuleList(
            TwoStreamLayer(dim, heads, ff_dim) for _ in range(layers)
        )
        self.norm = RMSNorm(dim)
        self.output = nn.Linear(dim, vocab_size, bias=False)
        self.output.weight = self.token.weight
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        if pos_emb == "rope":
            nn.init.normal_(self.query, std=0.02)

    def forward(self, ids, visible, targets, query_visible=None):
        """visible 为 [N, N]；targets 是要预测的位置下标，返回其 logits。

        query_visible 给出各查询自己的可见行 [len(targets), N]；默认取 visible[targets]。
        同一位置可以出现多次，用不同的可见行（如重解码）。
        """
        n = ids.shape[1]
        positions = torch.arange(n, device=ids.device)
        if self.pos_emb == "learned":
            content = self.token(ids) + self.position(positions)
            query = (self.query + self.position(targets)).expand(ids.shape[0], -1, -1)
            rope = None
        else:
            content = self.token(ids)
            query = self.query.expand(ids.shape[0], len(targets), -1)
            k_cos, k_sin = self.rope_cos[positions], self.rope_sin[positions]
            q_cos = torch.cat((k_cos, self.rope_cos[targets]), 0)
            q_sin = torch.cat((k_sin, self.rope_sin[targets]), 0)
            rope = (q_cos, q_sin, k_cos, k_sin)
        # 内容流位置 k 额外看到自己；查询流只看到调度允许的词，看不到自己。
        content_mask = visible | torch.eye(n, dtype=torch.bool, device=ids.device)
        rows = visible[targets] if query_visible is None else query_visible
        mask = torch.cat((content_mask, rows), 0)
        for layer in self.layers:
            content, query = layer(content, query, mask, rope=rope)
        return self.output(self.norm(query))


class PlanLM(nn.Module):
    def __init__(self, vocab_size, length, blocks, block_size, codes, choices,
                 dim, layers, heads, ff_dim, encoder_dim=64):
        super().__init__()
        self.blocks, self.block_size = blocks, block_size
        self.codes, self.choices = codes, choices
        self.token = nn.Embedding(vocab_size, dim)
        self.position = nn.Embedding(length, dim)
        self.plan_position = nn.Embedding(blocks * codes, dim)
        self.codebook = nn.Parameter(torch.zeros(choices, dim))
        self.query = nn.Parameter(torch.zeros(dim))
        self.layers = nn.ModuleList(TwoStreamLayer(dim, heads, ff_dim) for _ in range(layers))
        self.norm = RMSNorm(dim)
        self.output = nn.Linear(dim, vocab_size, bias=False)
        self.output.weight = self.token.weight
        self.plan_output = nn.Linear(dim, choices, bias=False)
        # 计划编码器：与 ChunkEncoder 同式的块内 MLP，只读本块真实文字。
        self.encoder_token = nn.Embedding(vocab_size, encoder_dim)
        self.encoder = nn.Sequential(
            nn.Linear(block_size * encoder_dim, dim), nn.GELU(),
            nn.Linear(dim, codes * choices),
        )
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        nn.init.normal_(self.codebook, std=0.02)

    def encode(self, ids, prompt):
        """返回计划码的直通 one-hot [batch, blocks·codes, choices] 与码号。"""
        words = ids[:, prompt:].reshape(ids.shape[0], self.blocks, -1)
        logits = self.encoder(self.encoder_token(words).flatten(2)).float()
        logits = logits.view(ids.shape[0], self.blocks * self.codes, self.choices)
        soft = logits.softmax(-1)
        index = logits.argmax(-1)
        hard = F.one_hot(index, self.choices).to(soft.dtype)
        return hard + soft - soft.detach(), index

    def forward(self, ids, visible, prompt):
        """返回 (词 logits [batch, 生成词数, vocab], 码 logits, 直通码, 码号)。"""
        batch, n = ids.shape
        plan, index = self.encode(ids, prompt)
        slots = torch.arange(self.blocks * self.codes, device=ids.device)
        content = torch.cat((
            self.token(ids) + self.position(torch.arange(n, device=ids.device)),
            (plan.to(self.codebook.dtype) @ self.codebook) + self.plan_position(slots),
        ), 1)
        targets = torch.arange(prompt, n, device=ids.device)
        query = torch.cat((
            self.query + self.position(targets),
            self.query + self.plan_position(slots),
        ), 0).expand(batch, -1, -1)
        total = content.shape[1]
        rows = torch.arange(prompt, total, device=ids.device)
        content_mask = visible | torch.eye(total, dtype=torch.bool, device=ids.device)
        mask = torch.cat((content_mask, visible[rows]), 0)
        for layer in self.layers:
            content, query = layer(content, query, mask)
        query = self.norm(query)
        words = n - prompt
        return self.output(query[:, :words]), self.plan_output(query[:, words:]), plan, index
