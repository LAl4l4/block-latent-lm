import torch
from torch.distributions import Normal, kl_divergence

from stage2.schedules import rounds
from stage3.schedules import group_clock, group_visibility
from stage3.three_level.model import ThreeLevelLM
from stage3.three_level.samples import generate
from stage3.three_level.train import group_kl, losses

PROMPT, GROUPS, PARTS, L = 64, 2, 4, 16
N = PROMPT + GROUPS * PARTS * L
SLOTS, DIM, DZ = 2, 32, 8


def small_model(**kwargs):
    torch.manual_seed(0)
    options = dict(latent_dim=DZ, dim=DIM, heads=2, ff_dim=64, decoder_layers=2,
                   posterior_layers=1, history_layers=1, backbone_layers=1, prior_layers=1,
                   feedback_slots=SLOTS) | kwargs
    return ThreeLevelLM(50, PROMPT, GROUPS, PARTS, L, **options).eval()


def inputs(batch=1):
    return (torch.randint(0, 50, (batch, N)), torch.randn(batch, GROUPS * PARTS, DZ),
            torch.randn(batch, GROUPS, SLOTS, DIM))


def test_group_clock_reverse_segments_and_group_span():
    clock = group_clock("reverse", GROUPS, PARTS, L, stagger=8, segment=8).view(GROUPS, PARTS, L)
    # 组内：第 j 份晚 j·s 起步；按段倒序，slot 8 最先写，slot 0 最先写的前半段之首。
    assert clock[0, :, 8].tolist() == [0, 8, 16, 24]
    assert clock[0, :, 0].tolist() == [8, 16, 24, 32]
    # 一组跨度 (parts−1)·s + L = 40：下一组在上一组最后一个词之后起步。
    assert int(clock[0].max()) == 39 and int(clock[1].min()) == 40


def test_group_visibility_keeps_every_cross_group_pair():
    visible = group_visibility("reverse", PROMPT, GROUPS, PARTS, L, stagger=8, segment=8)
    second = slice(PROMPT + PARTS * L, N)
    first = slice(PROMPT, PROMPT + PARTS * L)
    # 第二组任何词都读得到 prompt 和第一组全部词：组与组之间的衔接处不丢依赖。
    assert visible[second, :PROMPT].all() and visible[second, first].all()
    # 组内：第 2..4 份的首词（衔接处）能读左边一份的全部词；按段倒序时还能读本份后半段。
    for j in range(1, PARTS):
        head = PROMPT + j * L
        assert visible[head, head - L : head].all()
        assert visible[head, head + 8 : head + L].all() and not visible[head, head + 1 : head + 8].any()
    # 从不读右边的份。
    part = (torch.arange(N) - PROMPT).div(L, rounding_mode="floor")
    assert not (visible & (part[None, :] > part[:, None]))[PROMPT:].any()


def test_group_visibility_window_and_rounds():
    visible = group_visibility("forward", PROMPT, GROUPS, PARTS, L, stagger=8, window=1)
    part = (torch.arange(N) - PROMPT).div(L, rounding_mode="floor")
    for i in range(PROMPT, N):
        assert not visible[i, part < part[i] - 1].any()
    # 组间衔接：第 2 组第 0 份的首词读得到第 1 组第 3 份全部词。
    head = PROMPT + PARTS * L
    assert visible[head, head - L : head].all()
    # 每组 40 轮，两组 80 轮（1.6 词/步）。
    assert int(rounds(visible, PROMPT).max()) + 1 == 80


def test_decoder_window_is_per_layer():
    """窗口只在 mask 里：一层解码器时严格只看本份和左边一份；两层时信息能再往左传一份。"""
    visible = group_visibility("causal", PROMPT, GROUPS, PARTS, L, window=1)
    part, start = 5, PROMPT + 5 * L
    rows = slice(part * L, (part + 1) * L)
    for layers, leaks in ((1, False), (2, True)):
        model = small_model(decoder_layers=layers)
        ids, z, h = inputs()
        base = model.decode(ids, visible, z, h)
        changed = ids.clone()
        changed[0, start - 2 * L : start - L] = (ids[0, start - 2 * L : start - L] + 1) % 50
        out = model.decode(changed, visible, z, h)
        assert torch.allclose(out[0, rows], base[0, rows], atol=1e-5) != leaks


def test_decoder_reads_only_visible_words_allowed_z_and_own_group_h():
    for read_z in ("own", "group"):
        model = small_model(read_z=read_z)
        visible = group_visibility("reverse", PROMPT, GROUPS, PARTS, L, stagger=8, segment=8)
        ids, z, h = inputs()
        base = model.decode(ids, visible, z, h)
        for target in (PROMPT, PROMPT + 8, PROMPT + 5 * L + 3, N - 1):
            hidden = ~visible[target]
            changed = ids.clone()
            changed[0, hidden] = (ids[0, hidden] + 1) % 50
            part = (target - PROMPT) // L
            z_changed, h_changed = z.clone(), h.clone()
            for j in range(GROUPS * PARTS):
                allowed = j == part if read_z == "own" else j // PARTS == part // PARTS
                if not allowed:
                    z_changed[0, j] += 5
            # 后面各组的 H 不能读（前面组的 H 可以经由前面组的词间接读到，那是合法的）。
            for g in range(part // PARTS + 1, GROUPS):
                h_changed[0, g] += 5
            out = model.decode(changed, visible, z_changed, h_changed)
            row = target - PROMPT
            assert torch.allclose(out[0, row], base[0, row], atol=1e-5), (read_z, target)
            # 本组的 H 会被读到。
            h_own = h.clone()
            h_own[0, part // PARTS] += 5
            assert not torch.allclose(model.decode(ids, visible, z, h_own)[0, row], base[0, row])


def test_history_is_group_causal():
    model = small_model()
    ids = torch.randint(0, 50, (2, N))
    h = model.history(ids)
    assert h.shape[:3] == (2, GROUPS, SLOTS)
    changed = ids.clone()
    changed[:, PROMPT:] = (changed[:, PROMPT:] + 1) % 50
    # H_1 只读 prompt；改生成词不影响它。H_2 读第一组，会变。
    h2 = model.history(changed)
    assert torch.allclose(h[:, 0], h2[:, 0], atol=1e-5)
    assert not torch.allclose(h[:, 1], h2[:, 1], atol=1e-5)


def test_prior_rank_controls_correlation_between_parts():
    h = torch.randn(3, SLOTS, DIM)
    for rank, coupled in ((0, False), (4, True)):
        model = small_model(prior_rank=rank)
        prior = model.prior(h[None])
        cov = prior.covariance_matrix[0, 0]
        off = cov[:DZ, DZ:]                     # 第 1 份与第 2 份之间的协方差块
        assert (off.abs().max() > 1e-6) == coupled
        z = model.sample_prior(h, torch.Generator().manual_seed(0))
        assert z.shape == (3, PARTS, DZ)


def test_group_kl_matches_diagonal_formula_when_rank_zero():
    model = small_model(prior_rank=0)
    ids, _, h = inputs(batch=2)
    mean, logvar = model.encode(ids, h)
    kl = group_kl(model, mean, logvar, h)
    loc, _, diag = model.prior_params(h)
    q = Normal(mean.reshape(2, GROUPS, -1), (0.5 * logvar).exp().reshape(2, GROUPS, -1))
    p = Normal(loc, diag.sqrt())
    assert torch.allclose(kl, kl_divergence(q, p).sum(-1), rtol=1e-4, atol=1e-4)


def test_losses_train_every_part_through_ce_and_kl():
    model = small_model().train()
    visible = group_visibility("reverse", PROMPT, GROUPS, PARTS, L, stagger=8, segment=8, window=1)
    ids = torch.randint(0, 50, (3, N))
    word_nll, kl, (mean, logvar), h = losses(model, ids, visible)
    assert word_nll.shape == (3, GROUPS * PARTS, L) and kl.shape == (3, GROUPS)
    assert (kl >= -1e-4).all()
    # 只用词 CE：E/B（经 D 读 H）、后验、D 都有梯度。
    word_nll.mean().backward(retain_graph=True)
    for name in ("history_slots", "backbone_norm.weight", "decoder_h_in.weight",
                 "posterior_out.weight"):
        assert dict(model.named_parameters())[name].grad.abs().sum() > 0, name
    model.zero_grad()
    # 只用 KL：先验网络和 E/B 都有梯度。
    kl.mean().backward()
    for name in ("prior_out.weight", "history_slots", "posterior_out.weight"):
        assert dict(model.named_parameters())[name].grad.abs().sum() > 0, name


def test_generate_fills_every_position():
    model = small_model()
    visible = group_visibility("reverse", PROMPT, GROUPS, PARTS, L, stagger=8, segment=8, window=1)
    prompt_ids = torch.randint(1, 50, (2, PROMPT))
    generator = torch.Generator().manual_seed(0)
    ids, z = generate(model, visible, prompt_ids, 1.0, generator)
    assert ids.shape == (2, N) and z.shape == (2, GROUPS * PARTS, DZ)
    assert torch.equal(ids[:, :PROMPT], prompt_ids)
    real = torch.randint(0, 50, (2, N))
    ids, z = generate(model, visible, prompt_ids, 1.0, generator, posterior_ids=real)
    assert torch.allclose(z, model.encode(real, model.history(real))[0])


def test_robust_losses_keep_real_targets():
    """robust 只改 D 的输入；目标仍是真实词，所以 NLL 形状不变、梯度照常。"""
    model = small_model().train()
    visible = group_visibility("reverse", PROMPT, GROUPS, PARTS, L, stagger=8, segment=8, window=1)
    ids = torch.randint(0, 50, (8, N))
    torch.manual_seed(1)
    clean, kl_clean, _, _ = losses(model, ids, visible)
    torch.manual_seed(1)
    noisy, kl_noisy, _, _ = losses(model, ids, visible, robust=True)
    assert noisy.shape == clean.shape
    assert torch.allclose(kl_noisy, kl_clean)          # 后验和先验都读真实文本，KL 不受影响
    assert not torch.allclose(noisy, clean)            # D 的输入确实变了
    noisy.mean().backward()


def test_rl_single_forward_logp_matches_sampling():
    """RL 的策略梯度用一次前向重算 log π；它必须与逐轮采样时的分布完全一致。"""
    from stage3.three_level.rl import policy_logp, rollout
    model = small_model()
    visible = group_visibility("reverse", PROMPT, GROUPS, PARTS, L, stagger=8, segment=8, window=1)
    mask = model.decoder_mask(visible)
    clock = group_clock("reverse", GROUPS, PARTS, L, stagger=8, segment=8)
    real = torch.randint(0, 50, (3, N))
    for group, part in ((0, 0), (1, 2)):
        ids, z, h, positions, sampled = rollout(model, visible, mask, clock, real, group, part, 2,
                                                torch.Generator().manual_seed(0))
        assert ids.shape == (6, N) and positions.shape == (L,)
        # 只有被重写的那一份变了，其余位置仍是真实文本。
        untouched = torch.ones(N, dtype=torch.bool)
        untouched[positions] = False
        assert torch.equal(ids[:, untouched], real.repeat_interleave(2, 0)[:, untouched])
        recomputed = policy_logp(model, visible, mask, ids, z, h, positions)
        assert torch.allclose(recomputed, sampled, atol=1e-5)


def test_profile_weights_follow_the_bump():
    """压平曲线的权重：平的曲线全为 1；鼓包所在的槽权重最大，低于平均的槽权重变小但为正。"""
    from stage3.three_level.rl import profile_weights
    flat = torch.full((16,), 3.4)
    assert torch.allclose(profile_weights(flat, 2.0), torch.ones(16))
    bumpy = flat.clone()
    bumpy[6], bumpy[9] = 6.0, 1.0
    w = profile_weights(bumpy, 2.0)
    assert w.argmax() == 6 and w[9] == 0.2 and (w > 0).all() and w.max() <= 5.0
    # 权重正比于 mean + (λ/2)·Var 对各槽的梯度（未截断时）
    p = (flat + 0.1 * torch.randn(16)).requires_grad_()
    (p.mean() + 0.5 * p.var(unbiased=False)).backward()
    assert torch.allclose(profile_weights(p.detach(), 1.0) / 16, p.grad, atol=1e-6)


def test_rl_kl_to_base_is_zero_at_start():
    """KL 惩罚在起点为 0：base 是模型的拷贝，同样输入下逐词分布完全相同。"""
    import copy
    from stage3.three_level.rl import policy_log_probs, rollout
    model = small_model()
    base = copy.deepcopy(model).eval().requires_grad_(False)
    visible = group_visibility("reverse", PROMPT, GROUPS, PARTS, L, stagger=8, segment=8, window=1)
    mask = model.decoder_mask(visible)
    clock = group_clock("reverse", GROUPS, PARTS, L, stagger=8, segment=8)
    real = torch.randint(0, 50, (2, N))
    ids, z, h, positions, _ = rollout(model, visible, mask, clock, real, 1, 1, 2,
                                      torch.Generator().manual_seed(0))
    lp = policy_log_probs(model, visible, mask, ids, z, h, positions)
    lb = policy_log_probs(base, visible, mask, ids, z, h, positions)
    kl = (lp.exp() * (lp - lb)).sum(-1)
    assert kl.abs().max() < 1e-6
    kl.mean().backward()


def test_rl_decoder_only_leaves_h_and_z_untouched():
    """--train decoder 留下的参数不影响 H、后验和先验：微调前后的 D 收到同样的 H 和 z。"""
    from stage3.three_level.rl import freeze_upper_levels
    model = small_model()
    params = freeze_upper_levels(model)
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    assert params and "token.weight" not in names and any(n.startswith("decoder_layers") for n in names)
    for p in params:
        p.requires_grad_(True)
    others = [p for p in model.parameters() if not any(p is q for q in params)]
    for p in others:
        p.requires_grad_(False)
    ids = torch.randint(0, 50, (2, N))
    h = model.history(ids)
    mean, logvar = model.encode(ids, h)
    out = h.sum() + mean.sum() + logvar.sum() + sum(x.sum() for x in model.prior_params(h))
    assert not out.requires_grad   # 上层的输出与 D 的参数无关


def test_kl_penalty_shapes():
    """inverse 形状：鼓包处（w 大）的 KL 几乎不罚，w 小的槽重罚；w 全为 1 时与 uniform 相同。"""
    from stage3.three_level.rl import kl_penalty
    kl = torch.tensor([0.05] * 15 + [0.15])
    ones = torch.ones(16)
    assert torch.allclose(kl_penalty(kl, ones, 0.1, "inverse"), kl_penalty(kl, ones, 0.1, "uniform"))
    w = torch.tensor([0.2] + [1.0] * 14 + [5.0])
    kl_ = kl.clone().requires_grad_()
    kl_penalty(kl_, w, 0.1, "inverse").backward()
    assert torch.isclose(kl_.grad[0] / kl_.grad[1], torch.tensor(5.0))     # 套话槽：5 倍
    assert torch.isclose(kl_.grad[15] / kl_.grad[1], torch.tensor(0.2))    # 鼓包处：1/5


def test_drift_front_only_touches_the_late_segment():
    """有针对性的 robust：只换每份前半段（后写的那一段）的输入，prompt 和后半段不动；目标仍是真实词。"""
    from stage3.three_level.train import drift_front, losses
    model = small_model()
    visible = group_visibility("reverse", PROMPT, GROUPS, PARTS, L, stagger=8, segment=8, window=1)
    ids = torch.randint(0, 50, (4, N))
    h = model.history(ids)
    z = model.encode(ids, h)[0]
    out = drift_front(model, ids, visible, z.detach(), h.detach(), 1.0, 8,
                      torch.Generator().manual_seed(0))
    assert torch.equal(out[:, :PROMPT], ids[:, :PROMPT])
    words, real = out[:, PROMPT:].view(4, -1, L), ids[:, PROMPT:].view(4, -1, L)
    assert torch.equal(words[..., 8:], real[..., 8:])      # 后半段永远是真实词
    assert (words[..., :8] != real[..., :8]).any()         # 前半段确实被换了
    word_nll, _, _, _ = losses(model, ids, visible, drift=0.5, segment=8)
    word_nll.mean().backward()


def test_rlvr_rollout_keeps_target_real_and_shares_prefix():
    """RLVR 的 A1 rollout：后半段和其余位置是真实文本；同一上下文的样本共享写偏的前缀；
    一次前向重算的 log π 与采样时一致。"""
    from stage3.three_level.rl import policy_logp
    from stage3.three_level.rlvr import rollout_a1
    model = small_model()
    visible = group_visibility("reverse", PROMPT, GROUPS, PARTS, L, stagger=8, segment=8, window=1)
    mask = model.decoder_mask(visible)
    clock = group_clock("reverse", GROUPS, PARTS, L, stagger=8, segment=8)
    real = torch.randint(0, 50, (3, N))
    keep, draws = 3, 4
    ids, z, h, positions, logp = rollout_a1(model, visible, mask, clock, real, 1, 2, keep, draws, 8,
                                            torch.Generator().manual_seed(0))
    start = PROMPT + 1 * PARTS * L + 2 * L   # 第 1 组第 2 份
    assert positions.tolist() == list(range(start + keep, start + 8))
    untouched = torch.ones(N, dtype=torch.bool)
    untouched[start : start + 8] = False
    assert torch.equal(ids[:, untouched], real.repeat_interleave(draws, 0)[:, untouched])
    prefix = ids.view(3, draws, N)[:, :, start : start + keep]
    assert (prefix == prefix[:, :1]).all()
    assert torch.allclose(policy_logp(model, visible, mask, ids, z, h, positions), logp, atol=1e-5)


def test_dagger_completion_mask_covers_only_the_completed_slots():
    """DAgger 的 SFT 只在补全的槽（第 g 组第 j 份的 slot k..L−g−1）上算损失，写偏的前缀不当标签。"""
    from stage3.three_level.dagger import completion_mask
    model = small_model()
    groups, parts, keeps = torch.tensor([0, 1]), torch.tensor([3, 0]), torch.tensor([2, 5])
    m = completion_mask(model, groups, parts, keeps, 8)
    assert m.shape == (2, GROUPS * PARTS * L)
    first = 0 * PARTS * L + 3 * L
    second = 1 * PARTS * L + 0 * L
    assert m[0].nonzero().flatten().tolist() == list(range(first + 2, first + 8))
    assert m[1].nonzero().flatten().tolist() == list(range(second + 5, second + 8))
