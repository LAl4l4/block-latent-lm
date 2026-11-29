"""MTP / BD3-LM 的自由生成与评委打分，prompt、采样种子、评委与 stage2.mask.sample_eval 相同。

解码方式（T=1）：
  MTP  ar        头 1 逐词自回归（1 词/步）
       lossy{W}  每步从同一状态用头 1..W 各写一个词（W 词/步，有损）
       spec      自推测解码：头 1 精确采样，头 2..K 起草，用头 1 做推测采样验证（无损，输出分布与 ar 相同）；
                 报告每次前向平均产出的词数
  BD3  T{T}-{random|confidence}  每块 T 步去噪，每步揭开 16/T 个位置（随机选，或按所采词的概率选最高的）；
                 揭开后不再改（只写一次）

  python -m stage2.baselines.sample_eval --root runs/baselines-5k --runs mtp7-s42 bd3-s42 \
      --judge runs/rope-5k/causal-s43 --out runs/baselines-5k/sample-eval.json --save-ids ...
"""

import argparse
import json
from pathlib import Path
import random

import torch
from tokenizers import Tokenizer

from common.data import Windows
from common.training import precision_context
from stage2.baselines.models import BD3LM, MTPLM
from stage2.mask.sample_eval import judge, load as load_two_stream, repeated_4grams


def load(run, device):
    saved = torch.load(run / "model.pt", map_location=device)
    c = saved["config"]
    vocab = saved["model"]["backbone.token.weight"].shape[0] - (1 if c["model"] == "bd3" else 0)
    length = c["prompt"] + c["blocks"] * c["block_size"]
    if c["model"] == "mtp":
        model = MTPLM(vocab, length, c["dim"], c["layers"], c["heads"], c["ff_dim"], c["predict"])
    else:
        model = BD3LM(vocab, c["prompt"], c["blocks"], c["block_size"], c["dim"], c["layers"],
                      c["heads"], c["ff_dim"])
    model.load_state_dict(saved["model"])
    return model.to(device).eval(), c


def sample_from(logits, generator):
    probs = torch.softmax(logits.float(), -1)
    flat = probs.reshape(-1, probs.shape[-1])
    x = torch.multinomial(flat, 1, generator=generator).view(probs.shape[:-1])
    return x, probs


@torch.inference_mode()
def mtp_lossy(model, prompts, length, width, generator, autocast):
    ids = torch.zeros(prompts.shape[0], length, dtype=torch.long, device=prompts.device)
    pos = prompts.shape[1]
    ids[:, :pos] = prompts
    steps = 0
    while pos < length:
        with autocast():
            last = model.states(ids[:, :pos])[:, -1]
            for k in range(1, min(width, length - pos) + 1):
                ids[:, pos + k - 1], _ = sample_from(model.head_logits(last, k), generator)
        pos += width
        steps += 1
    return ids, steps


@torch.inference_mode()
def mtp_spec(model, prompt_row, length, generator, autocast):
    """单条序列的自推测解码。返回 (ids [length], 前向次数)。

    状态 a 处的头 k 预测第 a+k 个位置。e = 状态 a 之后已提交的词数（0 或 1）。
    e = 0 时头 1 的采样就是目标分布本身，直接提交；其余位置用头 e+1..K 起草，下一次前向用头 1 验证。"""
    K = model.predict
    seq = prompt_row.tolist()
    with autocast():
        state = model.states(prompt_row[None])[0, -1]
    forwards, extra = 1, 0
    while len(seq) < length:
        if extra == 0:
            x, _ = sample_from(model.head_logits(state, 1), generator)
            seq.append(int(x))
            extra = 1
            if len(seq) >= length:
                break
        drafts, qs = [], []
        for k in range(extra + 1, K + 1):
            if len(seq) + len(drafts) >= length:
                break
            with autocast():
                d, q = sample_from(model.head_logits(state, k), generator)
            drafts.append(int(d))
            qs.append(q)
        cand = torch.tensor(seq + drafts, device=prompt_row.device)
        with autocast():
            h = model.states(cand[None])[0]
        forwards += 1
        base = len(seq)
        if not drafts:
            state, extra = h[-1], 0
            continue
        rejected = False
        for i, (d, q) in enumerate(zip(drafts, qs)):
            with autocast():
                p = torch.softmax(model.head_logits(h[base + i - 1], 1).float(), -1)
            u = torch.rand((), device=p.device, generator=generator)
            if u < torch.clamp(p[d] / q[d], max=1.0):
                seq.append(d)
                continue
            residual = torch.clamp(p - q, min=0)
            r = torch.multinomial(residual / residual.sum(), 1, generator=generator)
            seq.append(int(r))
            state, extra = h[base + i - 1], 1     # 状态在被拒位置之前一个词；其后已提交 1 个词
            rejected = True
            break
        if not rejected:
            state, extra = h[-1], 0
    return torch.tensor(seq[:length], device=prompt_row.device), forwards


@torch.inference_mode()
def bd3_sample(model, prompts, steps, order, generator, autocast):
    b = prompts.shape[0]
    L, P = model.block_size, model.prompt
    length = P + model.blocks * L
    clean = torch.zeros(b, length, dtype=torch.long, device=prompts.device)
    clean[:, :P] = prompts
    counts = [L // steps + (1 if s < L % steps else 0) for s in range(steps)]
    for block in range(model.blocks):
        noisy = torch.full((b, model.blocks * L), model.mask_id, dtype=torch.long, device=prompts.device)
        span = slice(block * L, (block + 1) * L)
        for n in counts:
            with autocast():
                logits = model.denoise_logits(noisy, clean)[:, span]
            x, probs = sample_from(logits, generator)
            still = noisy[:, span] == model.mask_id
            if order == "random":
                score = torch.rand(still.shape, device=still.device, generator=generator)
            else:
                score = probs.gather(-1, x[..., None])[..., 0]
            score = torch.where(still, score, torch.full_like(score, -1.0))
            pick = score.topk(n, -1).indices
            current = noisy[:, span]
            current.scatter_(1, pick, x.gather(1, pick))
            noisy[:, span] = current
        clean[:, P + block * L : P + (block + 1) * L] = noisy[:, span]
    return clean, model.blocks * steps


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--judge", type=Path, required=True, help="RoPE causal 评委的运行目录")
    p.add_argument("--data", type=Path, default=Path("data/prepared"))
    p.add_argument("--prompts", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=2042)
    p.add_argument("--bd3-steps", type=int, nargs="+", default=[16, 8, 4, 2])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--save-ids", type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    device = torch.device(args.device)
    autocast = precision_context(device, "bf16")
    judge_model, judge_visible, jc = load_two_stream(args.judge, device)
    prompt, blocks, size = jc["prompt"], jc["blocks"], jc["block_size"]
    length = prompt + blocks * size
    dev = Windows(args.data / "dev.bin", length)
    real = dev.batch(dev.random_starts(random.Random(args.seed), args.prompts)).to(device)
    tokenizer = Tokenizer.from_file(str(args.data / "tokenizer.json"))

    def score(ids):
        nll = torch.cat([
            judge(judge_model, judge_visible, ids[i : i + args.batch_size], prompt, blocks, size, autocast)
            for i in range(0, len(ids), args.batch_size)
        ])
        steady = nll[:, 2:]
        return {
            "judge_ce": float(nll.mean()),
            "judge_steady_ce": float(steady.mean()),
            "judge_steady_first_ce": float(steady[:, :, 0].mean()),
            "judge_steady_by_slot": steady.mean((0, 1)).tolist(),
            "repeated_4gram": repeated_4grams(ids[:, prompt:]),
        }

    results = {"reference_real_text": score(real)}
    saved = {"reference_real_text": real.int().cpu()}
    for name in args.runs:
        model, c = load(args.root / name, device)
        if (c["prompt"], c["blocks"], c["block_size"]) != (prompt, blocks, size):
            raise ValueError(f"{name} 的序列布局与评委不同")
        decoders = []
        if c["model"] == "mtp":
            widths = sorted({1, 2, c["predict"]})
            decoders += [(f"lossy{w}" if w > 1 else "ar", ("lossy", w)) for w in widths]
            if c["predict"] > 1:
                decoders.append(("spec", ("spec", None)))
        else:
            decoders += [(f"T{t}-{o}", ("bd3", (t, o))) for t in args.bd3_steps
                         for o in ("random", "confidence")]
        for label, (kind, arg) in decoders:
            generator = torch.Generator(device=device).manual_seed(args.seed)
            parts, extra = [], {}
            if kind == "lossy":
                for i in range(0, args.prompts, args.batch_size):
                    ids, steps = mtp_lossy(model, real[i : i + args.batch_size, :prompt], length, arg,
                                           generator, autocast)
                    parts.append(ids)
                extra = {"serial_steps": steps, "tokens_per_step": blocks * size / steps}
            elif kind == "spec":
                forwards = 0
                for i in range(args.prompts):
                    ids, f = mtp_spec(model, real[i, :prompt], length, generator, autocast)
                    parts.append(ids[None])
                    forwards += f
                extra = {"forwards_per_sample": forwards / args.prompts,
                         "tokens_per_forward": blocks * size * args.prompts / forwards, "lossless": True}
            else:
                steps_per_block, order = arg
                for i in range(0, args.prompts, args.batch_size):
                    ids, steps = bd3_sample(model, real[i : i + args.batch_size, :prompt],
                                            steps_per_block, order, generator, autocast)
                    parts.append(ids)
                extra = {"serial_steps": steps, "tokens_per_step": blocks * size / steps}
            ids = torch.cat(parts)
            key = f"{name}:{label}"
            saved[key] = ids.int().cpu()
            results[key] = score(ids) | extra | {
                "examples": [{"prompt": tokenizer.decode(ids[i, :prompt].tolist()),
                              "continuation": tokenizer.decode(ids[i, prompt:].tolist())} for i in range(4)],
            }
            print(key, json.dumps({k: v for k, v in results[key].items()
                                   if k not in ("examples", "judge_steady_by_slot")}), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.save_ids:
        args.save_ids.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"prompt": prompt, "blocks": blocks, "block_size": size, "seed": args.seed,
                    "temperature": 1.0, "ids": saved}, args.save_ids)


if __name__ == "__main__":
    main()
