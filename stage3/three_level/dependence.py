"""直接测"前半段从哪个槽开始往第 8 槽拐"：前半段每个位置的输出分布有多依赖后半段。

对第一个生成组的每一份（其余位置为真实文本），前半段 slot 0..L−g−1 取两种前缀：
  real  真实文本（teacher forcing，训练时见到的情况）
  own   模型自己按调度写的，后半段为真实文本，z 取后验均值（即 junction.py 的 A1）
在每种前缀上做三种替换，看前半段第 k 个位置的分布变了多少，KL(p_原 ‖ p_换)：
  back    只把后半段 slot L−g..L−1 换成另一条样本的（真实文本）
  z       只把这一份的 z 换成另一条样本的
  back+z  两者一起换
可见关系保证前半段第 k 个位置读得到 slot < k 的前半段、整个后半段、左边一份和 z，所以对每种 ids
做一次前向就得到所有位置的分布。会提前拐的模型：写偏以后（own）对后半段的依赖应当比 real 更大，
并且从较早的槽就开始；只在最后一步拐的模型，依赖集中在 slot 6、7。

用法（在仓库根目录）：
  python -m stage3.three_level.dependence --runs reverse8g8-r8-zgroup-w1-cap4-s42
"""


import argparse
import json
from pathlib import Path
import random

import torch

from common.data import Windows
from common.training import precision_context
from stage3.schedules import group_clock
from stage3.three_level.samples import load_three_level


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/three-level"))
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--data", type=Path, default=Path("data/prepared"))
    p.add_argument("--windows", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--out", type=Path, help="可选：把结果写成 JSON")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    device = torch.device(args.device)
    autocast = precision_context(device, "bf16")
    results = {}
    for name in args.runs:
        model, visible, c = load_three_level(args.root / name, device)
        model.eval()
        if c["schedule"] != "reverse" or c.get("segment", 1) <= 1:
            raise ValueError("只针对按段倒序（reverse, segment > 1）")
        dev = Windows(args.data / "dev.bin", model.length)
        real_all = dev.batch(dev.random_starts(random.Random(args.seed), args.windows)).to(device)
        mask = model.decoder_mask(visible)
        clock = group_clock(c["schedule"], model.groups, model.parts, model.part_size,
                            c.get("stagger"), c.get("segment", 1)).to(device)
        gen = torch.Generator(device=device).manual_seed(0)
        prompt, size = model.prompt, model.part_size
        front_size = size - c["segment"]
        sums, count = {}, 0

        for chunk in real_all.split(args.batch_size):
            batch = chunk.shape[0]
            donor = torch.roll(torch.arange(batch, device=device), 1)   # 每条换成另一条
            with torch.inference_mode(), autocast():
                h = model.history(chunk)
                z = model.encode(chunk, h)[0].float()

            def log_probs(ids, z_, positions):
                with torch.inference_mode(), autocast():
                    logits = model.decode(ids, visible, z_, h, mask)[:, positions - prompt]
                return logits.float().log_softmax(-1)

            for part in range(model.parts):
                start = prompt + part * size
                front = torch.arange(start, start + front_size, device=device)
                back = torch.arange(start + front_size, start + size, device=device)
                own = chunk.clone()
                order = clock[front - prompt]
                for t in sorted(set(order.tolist())):
                    chosen = front[order == t]
                    lp = log_probs(own, z, chosen)
                    draws = torch.multinomial(lp.exp().flatten(0, 1), 1, generator=gen)
                    own[:, chosen] = draws.view(batch, -1)
                z_swap = z.clone()
                z_swap[:, part] = z[donor, part]
                for prefix, ids in (("real", chunk), ("own", own)):
                    swapped = ids.clone()
                    swapped[:, back] = chunk[donor][:, back]
                    base = log_probs(ids, z, front)
                    for kind, (ids_, z_) in (("back", (swapped, z)), ("z", (ids, z_swap)),
                                             ("back+z", (swapped, z_swap))):
                        other = log_probs(ids_, z_, front)
                        kl = (base.exp() * (base - other)).sum(-1).sum(0)
                        sums[f"{prefix} | {kind}"] = sums.get(f"{prefix} | {kind}", 0) + kl
                    entropy = -(base.exp() * base).sum(-1).sum(0)
                    sums[f"{prefix} | entropy"] = sums.get(f"{prefix} | entropy", 0) + entropy
                count += batch

        result = {key: (value / count).tolist() for key, value in sums.items()}
        results[name] = result
        print(f"== {name}")
        print(f"{'':20} " + " ".join(f"s{k:<5}" for k in range(front_size)))
        for key in sorted(result):
            print(f"{key:20} " + " ".join(f"{x:5.2f} " for x in result[key]))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
