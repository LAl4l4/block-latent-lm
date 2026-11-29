"""去掉 z 的对照实验（stage3.two_stream.rlvr）：阶段 2 双流 transformer 上的 A1 rollout。"""

import torch

from stage2.models import TwoStreamLM
from stage2.schedules import visibility
from stage3.two_stream.rlvr import layout, policy_log_probs, rollout_a1


C = {"schedule": "reverse", "stagger": 8, "segment": 8, "prompt": 4, "blocks": 3, "block_size": 16}
N = C["prompt"] + C["blocks"] * C["block_size"]


def test_a1_rollout_rewrites_only_the_front_half_and_matches_one_pass_logp():
    torch.manual_seed(0)
    model = TwoStreamLM(30, N, 32, 2, 2, 64).eval()
    visible = visibility("reverse", C["prompt"], C["blocks"], C["block_size"], 8, 8)
    clock, front, jump = layout(C)
    assert (front, jump) == (8, 8)
    real = torch.randint(0, 30, (3, N))
    block, keep, draws = 1, 3, 4
    ids, positions, logp = rollout_a1(model, visible, clock, C, real, block, keep, draws,
                                      torch.Generator().manual_seed(0))
    start = C["prompt"] + block * C["block_size"]
    assert positions.tolist() == list(range(start + keep, start + 8))
    untouched = torch.ones(N, dtype=torch.bool)
    untouched[start : start + 8] = False
    assert torch.equal(ids[:, untouched], real.repeat_interleave(draws, 0)[:, untouched])
    prefix = ids.view(3, draws, N)[:, :, start : start + keep]
    assert (prefix == prefix[:, :1]).all()                      # 同一上下文共享写偏的前缀
    recomputed = policy_log_probs(model, ids, visible, positions)
    recomputed = recomputed.gather(-1, ids[:, positions][..., None])[..., 0]
    assert torch.allclose(recomputed, logp, atol=1e-5)          # 一次前向与逐轮采样一致


def test_near_repeats_catches_short_range_repetition():
    """近距离重复：与前 1–2 个词相同，或重复出现的 bigram（"explore and explore"、"brave and brave and brave"）。"""
    from stage3.two_stream.rlvr import near_repeats
    clean = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    stutter = torch.tensor([[1, 2, 3, 4, 7, 7, 7, 8, 9, 10]])        # explore explore explore
    alternate = torch.tensor([[1, 2, 3, 4, 7, 5, 7, 5, 7, 10]])      # brave and brave and brave
    span = torch.arange(4, 9)
    assert near_repeats(clean, span).item() == 0
    assert near_repeats(stutter, span).item() >= 3
    assert near_repeats(alternate, span).item() >= 3


def test_nucleus_keeps_the_smallest_set_reaching_top_p():
    from stage3.two_stream.rlvr import nucleus
    probs = torch.tensor([[0.5, 0.3, 0.15, 0.05]])
    assert torch.allclose(nucleus(probs, 0.9), torch.tensor([[0.5, 0.3, 0.15, 0.0]]) / 0.95)
    assert torch.allclose(nucleus(probs, 0.5), torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    assert torch.allclose(nucleus(probs, 1.0), probs)


def test_top_p_one_leaves_sampling_unchanged_and_causal_continuation_only_reads_left():
    torch.manual_seed(0)
    model = TwoStreamLM(30, N, 32, 2, 2, 64).eval()
    visible = visibility("reverse", C["prompt"], C["blocks"], C["block_size"], 8, 8)
    clock = layout(C)[0]
    real = torch.randint(0, 30, (3, N))
    a = rollout_a1(model, visible, clock, C, real, 1, 0, 2, torch.Generator().manual_seed(5))[0]
    b = rollout_a1(model, visible, clock, C, real, 1, 0, 2, torch.Generator().manual_seed(5), top_p=1.0)[0]
    assert torch.equal(a, b)

    from stage3.two_stream.fill_eval import clock_of
    c = {"schedule": "causal", "segment": 1, "prompt": 4, "blocks": 3, "block_size": 16}
    causal = visibility("causal", c["prompt"], c["blocks"], c["block_size"])
    start = c["prompt"] + 1 * c["block_size"]
    changed = real.clone()
    changed[:, start + 8:] = (changed[:, start + 8:] + 1) % 30      # 改掉片段右边的全部真实文本
    x = rollout_a1(model, causal, clock_of(c), c, real, 1, 0, 1, torch.Generator().manual_seed(3), front=8)[0]
    y = rollout_a1(model, causal, clock_of(c), c, changed, 1, 0, 1, torch.Generator().manual_seed(3), front=8)[0]
    assert torch.equal(x[:, start:start + 8], y[:, start:start + 8])   # causal 续写看不到右边


def test_truncate_applies_top_k_then_top_p():
    from stage3.two_stream.rlvr import truncate
    probs = torch.tensor([[0.4, 0.3, 0.2, 0.1]])
    assert torch.allclose(truncate(probs), probs)
    assert torch.allclose(truncate(probs, top_k=2), torch.tensor([[0.4, 0.3, 0.0, 0.0]]) / 0.7)
    # top-k 3 后是 [4/9, 3/9, 2/9]；top-p 0.7 留下前两个（4/9 < 0.7 ≤ 7/9）
    assert torch.allclose(truncate(probs, top_p=0.7, top_k=3), torch.tensor([[4 / 7, 3 / 7, 0.0, 0.0]]))


def test_token_reverse_a1_writes_slots_right_to_left_and_never_reads_the_next_block():
    """逐词倒序（g = 1）：A1 重写 slot 0..7，slot 7 先写、slot 0 最后写；下一块改动不影响重写结果。"""
    c = {"schedule": "reverse", "stagger": 8, "segment": 1, "prompt": 4, "blocks": 3, "block_size": 16}
    torch.manual_seed(0)
    model = TwoStreamLM(30, N, 32, 2, 2, 64).eval()
    visible = visibility("reverse", c["prompt"], c["blocks"], c["block_size"], 8, 1)
    clock, front, _ = layout(c)
    assert front == 8
    block = 1
    start = c["prompt"] + block * c["block_size"]
    span = clock[start - c["prompt"] : start - c["prompt"] + 8]
    assert (span.diff() < 0).all()                               # 从右往左写
    assert span.min() > clock[start - c["prompt"] - 16 : start - c["prompt"]].max()   # 上一块已写完
    real = torch.randint(0, 30, (2, N))
    changed = real.clone()
    changed[:, start + 16 :] = torch.randint(0, 30, (2, N - start - 16))
    x = rollout_a1(model, visible, clock, c, real, block, 0, 1, torch.Generator().manual_seed(3))[0]
    y = rollout_a1(model, visible, clock, c, changed, block, 0, 1, torch.Generator().manual_seed(3))[0]
    assert torch.equal(x[:, start : start + 8], y[:, start : start + 8])
    assert torch.equal(x[:, start + 8 : start + 16], real[:, start + 8 : start + 16])


def test_token_reverse_keep_prefix_is_the_first_written_slots():
    """逐词倒序：前 keep 个共享的词是最先写的 slot 7、6，补全只采 slot 5..0，log π 与一次前向一致。"""
    c = {"schedule": "reverse", "stagger": 8, "segment": 1, "prompt": 4, "blocks": 3, "block_size": 16}
    torch.manual_seed(0)
    model = TwoStreamLM(30, N, 32, 2, 2, 64).eval()
    visible = visibility("reverse", c["prompt"], c["blocks"], c["block_size"], 8, 1)
    clock = layout(c)[0]
    real = torch.randint(0, 30, (3, N))
    block, draws = 1, 4
    start = c["prompt"] + block * c["block_size"]
    ids, positions, logp = rollout_a1(model, visible, clock, c, real, block, 2, draws,
                                      torch.Generator().manual_seed(0))
    assert positions.tolist() == list(range(start + 5, start - 1, -1))
    shared = ids.view(3, draws, N)[:, :, start + 6 : start + 8]
    assert (shared == shared[:, :1]).all()
    recomputed = policy_log_probs(model, ids, visible, positions)
    recomputed = recomputed.gather(-1, ids[:, positions][..., None])[..., 0]
    assert torch.allclose(recomputed, logp, atol=1e-5)
