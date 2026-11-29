"""单流 Transformer（RoPE、任意布尔注意力 mask），以及在它上面的 MTP 与 BD3-LM。

层的结构与 stage2.models.TwoStreamLayer 相同（RMSNorm、qkv、SwiGLU、残差），输出与词嵌入共享权重，
所以同宽度、同层数时参数量与 RoPE 双流模型基本一致（MTP 多出 K−1 个轻量预测头）。
"""

import torch
from torch import nn
import torch.nn.functional as F

from common.layers import RMSNorm, SwiGLU
from stage2.models import apply_rope, rope_cache


class Layer(nn.Module):
    def __init__(self, dim, heads, ff_dim):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = RMSNorm(dim), RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.ff = SwiGLU(dim, ff_dim)

    def forward(self, x, mask, cos, sin):
        batch, n, width = x.shape
        q, k, v = (
            self.qkv(self.norm1(x)).view(batch, n, 3, self.heads, width // self.heads)
            .transpose(1, 3).unbind(2)
        )
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        value = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.out(value.transpose(1, 2).reshape(batch, n, width))
        return x + self.ff(self.norm2(x))


class Backbone(nn.Module):
    """词嵌入（可带额外的特殊词，如 [MASK]）+ 层堆叠 + 末层归一化；输出层与词嵌入共享。"""

    def __init__(self, vocab_size, length, dim, layers, heads, ff_dim, extra_tokens=0):
        super().__init__()
        self.vocab_size = vocab_size
        self.token = nn.Embedding(vocab_size + extra_tokens, dim)
        self.layers = nn.ModuleList(Layer(dim, heads, ff_dim) for _ in range(layers))
        self.norm = RMSNorm(dim)
        cos, sin = rope_cache(length, dim // heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def hidden(self, ids, positions, mask):
        """ids [B, S]，positions [S]（RoPE 用的文本位置），mask [S, S]（True = 可读）。"""
        x = self.token(ids)
        cos, sin = self.rope_cos[positions], self.rope_sin[positions]
        for layer in self.layers:
            x = layer(x, mask, cos, sin)
        return self.norm(x)

    def logits(self, h):
        # 只对真实词表打分，额外的特殊词不会被预测。
        return F.linear(h, self.token.weight[: self.vocab_size])


def init_weights(module):
    for m in module.modules():
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)


class MTPLM(nn.Module):
    """多词预测（Gloeckle et al. 2024）：共享因果主干，K 个头，第 k 个头在位置 t 预测第 t+k 个词。

    头 1 就是普通的下一词输出；头 2..K 各是一个残差块 h + SiLU(W h)（Medusa 式的轻量头，W 零初始化），
    再接共享的归一化和输出层，参数只多 (K−1)·dim²。
    """

    def __init__(self, vocab_size, length, dim, layers, heads, ff_dim, predict=4):
        super().__init__()
        self.predict = predict
        self.backbone = Backbone(vocab_size, length, dim, layers, heads, ff_dim)
        self.extra = nn.ModuleList(nn.Linear(dim, dim, bias=False) for _ in range(predict - 1))
        self.head_norm = RMSNorm(dim)
        init_weights(self)
        for linear in self.extra:
            nn.init.zeros_(linear.weight)
        causal = torch.ones(length, length, dtype=torch.bool).tril()
        self.register_buffer("causal", causal, persistent=False)

    def states(self, ids):
        n = ids.shape[1]
        positions = torch.arange(n, device=ids.device)
        return self.backbone.hidden(ids, positions, self.causal[:n, :n])

    def head_logits(self, h, k):
        """h [..., dim] 是位置 t 的状态；返回预测第 t+k 个词（k = 1..K）的 logits。"""
        if k == 1:
            return self.backbone.logits(h)
        return self.backbone.logits(self.head_norm(h + F.silu(self.extra[k - 2](h))))


class BD3LM(nn.Module):
    """块扩散（Arriola et al. 2025）：块与块之间自回归，块内做掩码扩散，双向注意。

    训练时把加噪序列 x_t（只含生成块）和干净序列 x_0 拼在一起一次前向：
      x_t 的块 b 读：x_t 的同一块（双向）+ x_0 中更早的块；
      x_0 的块 b 读：x_0 中不晚于 b 的块（块级因果）；x_0 从不读 x_t。
    prompt 正好是一个块（16 词），当作第 0 块，永远是干净的。
    """

    def __init__(self, vocab_size, prompt, blocks, block_size, dim, layers, heads, ff_dim):
        super().__init__()
        if prompt != block_size:
            raise ValueError("BD3LM 假设 prompt 恰好是一个块")
        self.prompt, self.blocks, self.block_size = prompt, blocks, block_size
        self.mask_id = vocab_size
        length = prompt + blocks * block_size
        self.backbone = Backbone(vocab_size, length, dim, layers, heads, ff_dim, extra_tokens=1)
        init_weights(self)
        gen = blocks * block_size
        noisy_block = torch.arange(gen) // block_size + 1           # 生成块编号 1..blocks
        clean_block = torch.arange(length) // block_size              # 0 = prompt
        nn_ = noisy_block[:, None] == noisy_block[None, :]
        nc = clean_block[None, :] < noisy_block[:, None]
        cc = clean_block[None, :] <= clean_block[:, None]
        mask = torch.cat((torch.cat((nn_, nc), 1),
                          torch.cat((torch.zeros(length, gen, dtype=torch.bool), cc), 1)), 0)
        positions = torch.cat((torch.arange(prompt, length), torch.arange(length)))
        self.register_buffer("mask", mask, persistent=False)
        self.register_buffer("positions", positions, persistent=False)

    def denoise_logits(self, noisy, clean):
        """noisy [B, blocks·L]（生成区，含 [MASK]），clean [B, N]；返回生成区每个位置的 logits。"""
        h = self.backbone.hidden(torch.cat((noisy, clean), 1), self.positions, self.mask)
        return self.backbone.logits(h[:, : noisy.shape[1]])
