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
