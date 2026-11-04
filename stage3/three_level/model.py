"""三级解码模型（条件先验的层级 VAE）：H 装主要信息，z 补具体内容，D 只管表面衔接。

记号（与 stage3/docs/idea-three-level.md 一致）：一组 64 词 = parts(4) 份 × L(16) 词。
序列 = prompt（整数个组，完全已知）+ groups 个生成组。第 T 个生成组：

    f_g   = E(第 g 组的词)                             历史编码器，组内双向
    H_T   = B(f_{<T})                                  主干，按组因果
    z_T   ~ p(z_T | H_T)                               先验：4 份联合的低秩高斯，一步采样
    x_T   ~ D(z_T, H_T, 左边 window 份已写出的词)       解码器，按 group_visibility 的调度写词

训练目标是合法的似然上界（每组）：
    −log p(x_T | 前文) ≤ E_q[−log p(x_T | z_T, H_T, …)] + KL(q(z_T | x_T, H_T) ‖ p(z_T | H_T))
D 从 H 拿信息不付代价，从 z 拿信息要付 KL，所以能从前文预测的内容会放进 H，
z 只装 H 预测不了的那部分。E、B 由词 CE（D 读 H）和 KL（先验读 H）直接训练。

先验 p(z_T | H_T) 是 4 份拼起来（parts·d_z 维）的高斯，协方差 = U Uᵀ + diag(d²)：
U 是 rank 列的低秩因子，4 份共享同一组低秩噪声，所以 4 个 z 相关；rank=0 时给定 H 各维独立。

D 的窗口只在 mask 里（group_visibility 的 window）：每一层每个生成词只读本份和左边 window
份的词，再加上本组的 z 与 H。多层叠加后感受野会向左扩，更远的上下文主要经由 H 进入。

所有子网络都用阶段 2 的 TwoStreamLayer：query 流为空时它就是普通的 pre-norm Transformer 层，
注意力范围完全由传入的布尔 mask 决定（True = 可读）。
"""


import torch
from torch import nn
from torch.distributions import LowRankMultivariateNormal

from common.layers import RMSNorm
from stage2.models import TwoStreamLayer


def run_layers(layers, x, mask):
    """只有内容流的 Transformer：x [batch, n, dim]，mask [n, n]。"""
    empty = x[:, :0]
    for layer in layers:
        x, _ = layer(x, empty, mask)
    return x


class ThreeLevelLM(nn.Module):
    READ_Z = ("own", "group")

    def __init__(self, vocab_size, prompt, groups, parts=4, part_size=16, latent_dim=64,
                 dim=256, heads=4, ff_dim=768, decoder_layers=4, posterior_layers=2,
                 history_layers=2, backbone_layers=2, prior_layers=2, feedback_slots=4,
                 prior_rank=8, read_z="group"):
        super().__init__()
        if read_z not in self.READ_Z:
            raise ValueError(f"read_z must be one of {self.READ_Z}")
        if prior_rank < 0:
            raise ValueError("prior_rank must be nonnegative")
        group_size = parts * part_size
        if prompt % group_size:
            raise ValueError("prompt must be a whole number of groups")
        self.prompt, self.groups, self.parts, self.part_size = prompt, groups, parts, part_size
        self.group_size, self.latent_dim, self.feedback_slots = group_size, latent_dim, feedback_slots
        self.prior_rank, self.read_z = prior_rank, read_z
        self.length = prompt + groups * group_size
        block = lambda count: nn.ModuleList(TwoStreamLayer(dim, heads, ff_dim) for _ in range(count))

        # 共享词嵌入（D 的输出层与它绑定）。
        self.token = nn.Embedding(vocab_size, dim)

        # 历史编码器 E：一组 64 词 + feedback_slots 个可学习槽，组内双向，槽的输出就是 f_g。
        self.history_position = nn.Embedding(group_size, dim)
        self.history_slots = nn.Parameter(torch.zeros(feedback_slots, dim))
        self.history_layers = block(history_layers)
        self.history_norm = RMSNorm(dim)

        # 主干 B：在 [组 × 槽] 的 f 序列上按组因果。
        self.backbone_group = nn.Embedding(self.length // group_size, dim)
        self.backbone_slot = nn.Embedding(feedback_slots, dim)
        self.backbone_layers = block(backbone_layers)
        self.backbone_norm = RMSNorm(dim)

        # 后验 q(z | 一份 16 词, H_T)：本份的词加本组 H 的槽，全双向。
        self.posterior_position = nn.Embedding(part_size, dim)
        self.posterior_h_in = nn.Linear(dim, dim, bias=False)
        self.posterior_layers = block(posterior_layers)
        self.posterior_norm = RMSNorm(dim)
        self.posterior_out = nn.Linear(part_size * dim, 2 * latent_dim)

        # 先验 p(z_T | H_T)：读 [H_T 的槽 | 每份一个查询 token]，每份输出 μ、log d 和低秩因子的一行块。
        self.prior_part = nn.Parameter(torch.zeros(parts, dim))
        self.prior_layers = block(prior_layers)
        self.prior_norm = RMSNorm(dim)
        self.prior_out = nn.Linear(dim, latent_dim * (2 + prior_rank))

        # 解码器 D：双流，内容流 = 词 + 每份一个 z 位置 + 每组 feedback_slots 个 H 位置，
        # 查询流 = 每个生成词一个查询。
        self.position = nn.Embedding(self.length, dim)
        self.latent_in = nn.Linear(latent_dim, dim, bias=False)
        self.latent_token = nn.Parameter(torch.zeros(dim))
        self.latent_part = nn.Embedding(parts, dim)
        self.decoder_h_in = nn.Linear(dim, dim, bias=False)
        self.h_token = nn.Parameter(torch.zeros(dim))
        self.query = nn.Parameter(torch.zeros(dim))
        self.decoder_layers = block(decoder_layers)
        self.decoder_norm = RMSNorm(dim)
        self.output = nn.Linear(dim, vocab_size, bias=False)
        self.output.weight = self.token.weight

        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        nn.init.normal_(self.history_slots, std=0.02)
        nn.init.normal_(self.prior_part, std=0.02)

    # ------------------------------------------------------------------ E 与 B：大 H
    def history(self, ids):
        """返回 H [batch, groups, feedback_slots, dim]：H[:, T] 只依赖第 T 个生成组之前的词。"""
        batch = ids.shape[0]
        prompt_groups = self.prompt // self.group_size
        # E 只需要编码生成第 1..groups 组时用得到的组：prompt 各组和前 groups−1 个生成组。
        used = prompt_groups + self.groups - 1
        words = ids[:, : used * self.group_size].reshape(batch * used, self.group_size)
        x = torch.cat((
            self.token(words) + self.history_position.weight,
            self.history_slots.expand(batch * used, -1, -1),
        ), 1)
        total = self.group_size + self.feedback_slots
        full = torch.ones(total, total, dtype=torch.bool, device=ids.device)
        f = self.history_norm(run_layers(self.history_layers, x, full))[:, self.group_size:]
        f = f.reshape(batch, used, self.feedback_slots, -1)
        group = torch.arange(used, device=ids.device)
        f = f + self.backbone_group(group)[:, None] + self.backbone_slot.weight
        # B：f 序列按组因果（同组的槽互相可读，因为那一组已经写完）。
        flat_group = group.repeat_interleave(self.feedback_slots)
        causal = flat_group[None, :] <= flat_group[:, None]
        h = run_layers(self.backbone_layers, f.flatten(1, 2), causal)
        h = self.backbone_norm(h).view(batch, used, self.feedback_slots, -1)
        # 第 T 个生成组（T = 1..groups）用 B 在第 prompt_groups+T−2 组位置上的输出。
        return h[:, prompt_groups - 1 :]

    # ------------------------------------------------------------------ 后验 q(z | 份, H)
    def encode(self, ids, h):
        """后验 (均值, 对数方差)，形状 [batch, groups·parts, d_z]；每份读本份真实词和本组 H。"""
        batch = ids.shape[0]
        words = ids[:, self.prompt:].reshape(-1, self.part_size)
        h_parts = h[:, :, None].expand(-1, -1, self.parts, -1, -1).reshape(
            -1, self.feedback_slots, h.shape[-1])
        x = torch.cat((
            self.token(words) + self.posterior_position.weight,
            self.posterior_h_in(h_parts),
        ), 1)
        total = x.shape[1]
        full = torch.ones(total, total, dtype=torch.bool, device=ids.device)
        x = self.posterior_norm(run_layers(self.posterior_layers, x, full))[:, : self.part_size]
        stats = self.posterior_out(x.flatten(1)).float().view(batch, -1, 2, self.latent_dim)
        return stats[:, :, 0], stats[:, :, 1].clamp(-8, 8)

    def posterior(self, mean, logvar):
        """后验写成与先验同类的分布：[batch, groups] 个 parts·d_z 维的对角高斯。"""
        batch = mean.shape[0]
        loc = mean.reshape(batch, self.groups, -1).float()
        diag = logvar.reshape(batch, self.groups, -1).float().exp()
        factor = torch.zeros(*loc.shape, 1, device=loc.device)
        return LowRankMultivariateNormal(loc, factor, diag)

    # ------------------------------------------------------------------ 先验 p(z | H)
    def prior_params(self, h):
        """h [..., slots, dim] → (μ [..., D], U [..., D, rank], d² [..., D])，D = parts·d_z。

        先验网络的序列是 [H 的槽 | 每份一个查询 token]：H 槽只读 H 槽，查询 token 读全部
        H 槽和全部查询 token。每份的输出给出本份 d_z 维的 μ、log d 和低秩因子 U 的对应行块。
        """
        lead = h.shape[:-2]
        h = h.reshape(-1, self.feedback_slots, h.shape[-1])
        slots, total = self.feedback_slots, self.feedback_slots + self.parts
        mask = torch.zeros(total, total, dtype=torch.bool, device=h.device)
        mask[:, :slots] = True
        mask[slots:, slots:] = True
        x = torch.cat((h, self.prior_part.expand(h.shape[0], -1, -1)), 1)
        x = run_layers(self.prior_layers, x, mask)[:, slots:]
        out = self.prior_out(self.prior_norm(x)).float()
        dz, rank = self.latent_dim, self.prior_rank
        loc = out[..., :dz].reshape(*lead, self.parts * dz)
        log_d = out[..., dz : 2 * dz].clamp(-6, 3).reshape(*lead, self.parts * dz)
        if rank:
            factor = out[..., 2 * dz :].reshape(-1, self.parts, dz, rank)
            factor = factor.reshape(*lead, self.parts * dz, rank)
        else:
            factor = torch.zeros(*lead, self.parts * dz, 1, device=h.device)
        return loc, factor, (2 * log_d).exp() + 1e-4

    def prior(self, h):
        """p(z_T | H_T)：h [batch, groups, slots, dim] → [batch, groups] 个低秩高斯。"""
        return LowRankMultivariateNormal(*self.prior_params(h))

    def sample_prior(self, h, generator=None):
        """一步采样：z = μ + U ε_r + d ⊙ ε。h [batch, slots, dim] → z [batch, parts, d_z]。"""
        loc, factor, diag = self.prior_params(h)
        shared = torch.randn(*factor.shape[:-2], factor.shape[-1], device=h.device,
                             generator=generator)
        own = torch.randn(loc.shape, device=h.device, generator=generator)
        z = loc + (factor @ shared[..., None])[..., 0] + diag.sqrt() * own
        return z.view(h.shape[0], self.parts, self.latent_dim)

    # ------------------------------------------------------------------ D：倒序错开解码
    def decoder_mask(self, visible):
        """D 的完整 mask，[N + Z + K + W, N + Z + K]。

        N 词、Z = groups·parts 个 z 位置、K = groups·slots 个 H 位置、W 个生成词查询。
        内容流：词按 visible 读词（加上自己）；生成词还读本组的 H 槽，不读 z。
                z 位置和 H 位置都只读自己。
        查询流：生成词按 visible 读词；读本组的 H 槽；读 z 的范围由 read_z 决定：own 只读本份
                的 z，group 读本组 4 份的 z。一组的 H 和 z 都在该组任何词之前就已确定，不违反因果。
        visible 已含窗口（group_visibility 的 window），每一层都按它读。
        """
        device = visible.device
        n = self.length
        z_count, h_count = self.groups * self.parts, self.groups * self.feedback_slots
        total = n + z_count + h_count
        position = torch.arange(n, device=device)
        word_group = torch.where(
            position >= self.prompt, (position - self.prompt) // self.group_size, -1)
        h_group = torch.arange(h_count, device=device) // self.feedback_slots
        reads_h = word_group[:, None] == h_group[None, :]
        content = torch.zeros(total, total, dtype=torch.bool, device=device)
        content[:n, :n] = visible
        content[:n, n + z_count :] = reads_h
        content |= torch.eye(total, dtype=torch.bool, device=device)
        targets = position[self.prompt :]
        part = (targets - self.prompt) // self.part_size
        z_part = torch.arange(z_count, device=device)
        if self.read_z == "own":
            reads_z = part[:, None] == z_part[None, :]
        else:
            reads_z = (part[:, None] // self.parts) == (z_part[None, :] // self.parts)
        query = torch.cat((visible[targets], reads_z, reads_h[targets]), 1)
        return torch.cat((content, query), 0)

    def decode(self, ids, visible, z, h, mask=None):
        """ids [batch, N]，z [batch, groups·parts, d_z]，h [batch, groups, slots, dim]
        → 生成词的 logits [batch, W, vocab]。"""
        batch, n = ids.shape
        device = ids.device
        latent = self.latent_in(z.to(self.latent_in.weight.dtype))
        z_part = torch.arange(z.shape[1], device=device) % self.parts
        content = torch.cat((
            self.token(ids) + self.position(torch.arange(n, device=device)),
            latent + self.latent_token + self.latent_part(z_part),
            self.decoder_h_in(h.flatten(1, 2)) + self.h_token,
        ), 1)
        targets = torch.arange(self.prompt, n, device=device)
        own = (targets - self.prompt) // self.part_size
        # 每个查询直接加上本份的 z：本份内容的主要来源，与读 z、H 位置的注意力并行。
        query = self.query + self.position(targets) + latent[:, own]
        mask = self.decoder_mask(visible) if mask is None else mask
        for layer in self.decoder_layers:
            content, query = layer(content, query, mask)
        return self.output(self.decoder_norm(query))
