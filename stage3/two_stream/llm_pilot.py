"""试点：大模型（Haiku）能不能看出前半段与两边接不上，给出可用作奖励的分数？

make：A1 设置（阶段 2 模型只重写第 b 块的前半段 slot 0..7，其余全是真实文本），三种来源各 n 条：
      real（不重写）、各 --runs 模型写的。每条把整段 128 个词解码成文本，重写的那 8 个词用 ⟦ ⟧ 标出，
      打乱顺序写到 items.jsonl（只有 id 和文本，不含来源）；来源、块号、奖励模型 s42 的 Δ（slot 6..9）
      和评委 s43 的逐槽高出量写到 meta.json。
analyze：读回 scores.jsonl（每行 {"id", "score", "why"}），按来源报告平均分，以及分数与 Δ 的相关。

用法（在仓库根目录）：
  python -m stage3.two_stream.llm_pilot make --runs runs/schedule-mask/reverse8g8-s42 \\
      runs/schedule-mask-rl/reverse8g8-s42-rlvr-d0.5-kl0.1-a0.3-s7 --out runs/llm-judge/pilot
  python -m stage3.two_stream.llm_pilot analyze --dir runs/llm-judge/pilot
"""


import argparse
import json
from pathlib import Path
import random

import torch
from tokenizers import Tokenizer

from common.data import Windows
from common.training import precision_context
from stage2.mask.sample_eval import load
from stage3.two_stream.rlvr import layout, rollout_a1, scorer


def make(args):
    device = torch.device(args.device)
    autocast = precision_context(device, "bf16")
    tokenizer = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    models = [(run.name, *load(run, device)) for run in args.runs]
    _, _, _, c = models[0]
    clock, front, jump = layout(c)
    clock = clock.to(device)
    prompt, size = c["prompt"], c["block_size"]
    length = prompt + c["blocks"] * size
    s42 = scorer(args.reward, device, autocast, c)
    s43 = scorer(args.judge, device, autocast, c)
    rng = random.Random(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    dev = Windows(args.data / "dev.bin", length)
    real = dev.batch(dev.random_starts(rng, args.n)).to(device)
    blocks = [rng.choice(args.blocks) for _ in range(args.n)]
    window = list(range(jump - 2, jump + 2))
    items, meta = [], {}
    for source, model, visible in [("real", None, None)] + [(n, m, v) for n, m, v, _ in models]:
        for i in range(args.n):
            b = blocks[i]
            row = real[i : i + 1]
            if model is not None:
                with autocast():
                    row, _, _ = rollout_a1(model, visible, clock, c, row, b, 0, 1, gen)
            d42 = (s42(row, b) - s42(real[i : i + 1], b))[0]
            d43 = (s43(row, b) - s43(real[i : i + 1], b))[0]
            start = prompt + b * size
            ids = row[0].tolist()
            text = (tokenizer.decode(ids[:start]) + "⟦" + tokenizer.decode(ids[start : start + front])
                    + "⟧" + tokenizer.decode(ids[start + front :]))
            key = f"{len(items):04d}"
            items.append({"id": key, "text": text})
            meta[key] = {"source": source, "block": b, "context": i,
                         "delta_s42": float(d42[window].mean()),
                         "excess_s43": [round(float(x), 3) for x in d43.tolist()]}
    order = list(range(len(items)))
    rng.shuffle(order)
    remap = {items[j]["id"]: f"{k:04d}" for k, j in enumerate(order)}
    items = [{"id": remap[items[j]["id"]], "text": items[j]["text"]} for j in order]
    meta = {remap[key]: value for key, value in meta.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "items.jsonl", "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"wrote {len(items)} items to {args.out}")


def analyze(args):
    meta = json.loads((args.dir / "meta.json").read_text(encoding="utf-8"))
    scores = {}
    for line in (args.dir / "scores.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            scores[str(row["id"]).zfill(4)] = float(row["score"])
    missing = sorted(set(meta) - set(scores))
    print(f"scored {len(scores)}/{len(meta)}; missing {len(missing)}")
    by_source = {}
    for key, m in meta.items():
        if key in scores:
            by_source.setdefault(m["source"], []).append((scores[key], m["delta_s42"],
                                                          m["excess_s43"][8]))
    for source, rows in by_source.items():
        s = torch.tensor([r[0] for r in rows])
        low = (s <= 3).float().mean()
        print(f"{source[-44:]:44s} n={len(rows):3d} score {s.mean():.2f} ± {s.std():.2f}  "
              f"share<=3 {low:.0%}  mean Δ(s42) {sum(r[1] for r in rows) / len(rows):+.2f}")
    generated = [(scores[k], m["delta_s42"], m["excess_s43"][8]) for k, m in meta.items()
                 if k in scores and m["source"] != "real"]
    if len(generated) > 2:
        t = torch.tensor(generated)
        rank = lambda x: x.argsort().argsort().float()
        for j, name in ((1, "Δ s42 (slot 6..9)"), (2, "s43 slot 8 excess")):
            r = torch.corrcoef(torch.stack([rank(t[:, 0]), rank(t[:, j])]))[0, 1]
            print(f"Spearman(score, {name}) on generated items: {r:+.2f}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    pm = sub.add_parser("make")
    pm.add_argument("--runs", type=Path, nargs="+", required=True)
    pm.add_argument("--reward", type=Path, default=Path("runs/schedule-mask/causal-s42"))
    pm.add_argument("--judge", type=Path, default=Path("runs/schedule-mask/causal-s43"))
    pm.add_argument("--data", type=Path, default=Path("data/prepared"))
    pm.add_argument("--blocks", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    pm.add_argument("--n", type=int, default=50, help="每种来源多少条")
    pm.add_argument("--seed", type=int, default=13)
    pm.add_argument("--out", type=Path, required=True)
    pm.add_argument("--device", default="cuda")
    pa = sub.add_parser("analyze")
    pa.add_argument("--dir", type=Path, required=True)
    args = p.parse_args()
    make(args) if args.command == "make" else analyze(args)


if __name__ == "__main__":
    main()
