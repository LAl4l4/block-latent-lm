"""外部 baseline（MTP、BD3-LM）的可见性、似然口径、自推测解码的无损性，以及 LM 评委的字符对齐。"""

from contextlib import nullcontext
import itertools

import torch

from stage2.baselines.lm_judge import assign
from stage2.baselines.models import BD3LM, MTPLM
from stage2.baselines.sample_eval import bd3_sample, mtp_lossy, mtp_spec
from stage2.baselines.train import lossy_nll, mtp_head_nll


def test_mtp_is_causal_and_lossy_uses_step_start_state():
    torch.manual_seed(0)
    n, prompt = 20, 4
    model = MTPLM(30, n, 32, 2, 2, 64, predict=3).double().eval()
    ids = torch.randint(0, 30, (1, n))
    h = model.states(ids)
    for j in range(n):
        other = ids.clone()
        other[0, j] = (other[0, j] + 1) % 30
        change = (model.states(other) - h).abs().amax(-1)[0]
        assert change[:j].max() == 0 if j else True
        assert change[j:].min() > 0
    heads = mtp_head_nll(model, ids, prompt, 3)
    lossy = lossy_nll(heads, prompt, 3)
    logp = lambda state, k, target: -torch.log_softmax(model.head_logits(h[0, state], k), -1)[target]
    for g in range(n - prompt):
        start = prompt + (g // 3) * 3          # 本步第一个生成位置
        k = g % 3 + 1
        assert torch.allclose(lossy[0, g].double(), logp(start - 1, k, ids[0, prompt + g]), atol=1e-5)


def test_bd3_noisy_block_reads_only_earlier_clean_blocks_and_itself():
    torch.manual_seed(0)
    L, blocks = 4, 3
    model = BD3LM(20, L, blocks, L, 32, 2, 2, 64).double().eval()
    clean = torch.randint(0, 20, (1, L + blocks * L))
    noisy = clean[:, L:].clone()
    noisy[0, ::3] = model.mask_id
    base = model.denoise_logits(noisy, clean)
    for b in range(blocks):
        rows = slice(b * L, (b + 1) * L)
        for j in range(clean.shape[1]):              # 干净序列：只有更早的块（含 prompt）可见
            other = clean.clone()
            other[0, j] = (other[0, j] + 1) % 20
            change = (model.denoise_logits(noisy, other) - base)[0, rows].abs().max()
            assert (change > 0) == (j // L < b + 1), (b, j)
        for j in range(noisy.shape[1]):              # 加噪序列：只有本块可见
            other = noisy.clone()
            other[0, j] = (other[0, j] + 1) % 20
            change = (model.denoise_logits(other, clean) - base)[0, rows].abs().max()
            assert (change > 0) == (j // L == b), (b, j)


def test_bd3_sampler_fills_every_position_once():
    torch.manual_seed(0)
    model = BD3LM(20, 4, 3, 4, 16, 1, 2, 32).eval()
    prompts = torch.randint(0, 20, (5, 4))
    for steps, order in ((4, "random"), (2, "confidence"), (3, "random")):
        ids, serial = bd3_sample(model, prompts, steps, order, torch.Generator().manual_seed(1), nullcontext)
        assert serial == 3 * steps
        assert (ids[:, :4] == prompts).all() and (ids < 20).all()


def test_mtp_lossy_writes_width_tokens_per_step():
    model = MTPLM(20, 16, 16, 1, 2, 32, predict=4).eval()
    ids, steps = mtp_lossy(model, torch.randint(0, 20, (3, 4)), 16, 4, torch.Generator().manual_seed(0), nullcontext)
    assert steps == 3 and ids.shape == (3, 16)


def test_mtp_speculative_decoding_is_lossless():
    """头 2 是故意不准的草稿；自推测解码的前两个生成词的联合分布必须等于头 1 的自回归分布。"""
    torch.manual_seed(0)
    vocab, prompt = 4, 3
    model = MTPLM(vocab, prompt + 2, 16, 1, 2, 32, predict=2).eval()
    with torch.no_grad():
        model.backbone.token.weight.mul_(40)
        model.extra[0].weight.normal_(0, 1.0)
    row = torch.tensor([1, 2, 3])
    with torch.no_grad():
        exact = {}
        h = model.states(row[None])[0, -1]
        p1 = torch.softmax(model.head_logits(h, 1), -1)
        for a, b in itertools.product(range(vocab), repeat=2):
            h2 = model.states(torch.tensor([[1, 2, 3, a]]))[0, -1]
            exact[(a, b)] = float(p1[a] * torch.softmax(model.head_logits(h2, 1), -1)[b])
        q2 = torch.softmax(model.head_logits(h, 2), -1)
    # 草稿必须确实和目标不同，否则测不到拒绝分支。
    assert max(abs(sum(exact[(a, b)] for a in range(vocab)) - float(q2[b])) for b in range(vocab)) > 0.05
    generator = torch.Generator().manual_seed(0)
    counts, trials = {}, 6000
    for _ in range(trials):
        ids, _ = mtp_spec(model, row, prompt + 2, generator, nullcontext)
        key = (int(ids[3]), int(ids[4]))
        counts[key] = counts.get(key, 0) + 1
    tv = 0.5 * sum(abs(counts.get(k, 0) / trials - v) for k, v in exact.items())
    assert tv < 0.05, tv


def test_lm_judge_assigns_by_last_character():
    # 我们的词结束于字符 3, 7, 10, 14（前 1 个词是 prompt）；评委词的 (起, 止) 与 NLL。
    ends = [3, 7, 10, 14]
    spans = [(0, 2), (2, 5), (5, 9), (9, 14)]
    nlls = [9.0, 1.0, 2.0, 4.0]
    out = assign(ends, spans, nlls, prompt_chars=3, count=3)
    # (0,2) 在 prompt 内，不计；(2,5) 止于 5 → 第 2 个词；(5,9) → 第 3 个词；(9,14) → 第 4 个词。
    assert out == [1.0, 2.0, 4.0]
