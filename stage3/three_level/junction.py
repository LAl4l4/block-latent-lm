"""接合处实验：倒序份内第 8 槽的断裂出在哪一步？

对第一个生成组的每一份 j，其余位置全部保留真实文本，只重写这一份的一部分：
  A1        模型只重写 slot 0..7（后半段 8..15 是真实文本），z 取真实文本的后验均值
  A2        模型按调度先写 8..15、再写 0..7，z 取后验均值
  A2 prior  同上，z 从先验 p(z | H) 采样
  judge     causal 评委自己从左往右写 slot 0..7（它看不到 8..15），作为"完全不瞄准"的基线
报告：评委 NLL 比同一位置真实文本高出多少（按槽，4 份和全部样本平均），以及重写的前半段
与真实词相同的比例。评委写前半段那一行的 slot 0..7 是评委给自己打分，偏低，只看 slot 8 起。

用法（在仓库根目录）：
  python -m stage3.three_level.junction --run runs/three-level/reverse8g8-r8-zgroup-w1-cap4-s42
"""


import argparse
import json
from pathlib import Path
import random

import torch

from common.data import Windows
from common.training import precision_context
from stage2.mask.sample_eval import judge, load
from stage3.schedules import group_clock
from stage3.three_level.samples import load_three_level


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--judge", type=Path, default=Path("runs/schedule-mask/causal-s43"))
    p.add_argument("--data", type=Path, default=Path("data/prepared"))
    p.add_argument("--windows", type=int, default=512)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--out", type=Path, help="可选：把结果写成 JSON")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    device = torch.device(args.device)
    autocast = precision_context(device, "bf16")
    model, visible, c = load_three_level(args.run, device)
    if c["schedule"] != "reverse" or c.get("segment", 1) <= 1:
        raise ValueError("接合处实验只针对按段倒序（reverse, segment > 1）")
    jm, jv, jc = load(args.judge, device)
    j_length = jc["prompt"] + jc["blocks"] * jc["block_size"]
    group_end = model.prompt + model.group_size
    if group_end != j_length or jc["block_size"] != model.part_size:
        raise ValueError("评委窗口必须正好覆盖 prompt 和第一个生成组，且块长等于份长")
    # 评委的块从它自己的 prompt 之后算起：第一个生成组从评委的第 first_part 块开始。
    first_part = (j_length - model.group_size - jc["prompt"]) // model.part_size
    dev = Windows(args.data / "dev.bin", model.length)
    real = dev.batch(dev.random_starts(random.Random(args.seed), args.windows)).to(device)
    mask = model.decoder_mask(visible)
    clock = group_clock(c["schedule"], model.groups, model.parts, model.part_size,
                        c.get("stagger"), c.get("segment", 1)).to(device)
    gen = torch.Generator(device=device).manual_seed(0)
    prompt, size = model.prompt, model.part_size
    front_size = size - c["segment"]  # 后写的那一段：slot 0 .. L−g−1

    with torch.inference_mode(), autocast():
        h = model.history(real)
        z_post = model.encode(real, h)[0].float()
        z_prior = z_post.clone()
        z_prior[:, : model.parts] = model.sample_prior(h[:, 0], gen)

    @torch.inference_mode()
    def model_rewrite(positions, z):
        ids = real.clone()
        order = clock[positions - prompt]
        for t in sorted(set(order.tolist())):
            chosen = positions[order == t]
            with autocast():
                logits = model.decode(ids, visible, z, h, mask)[:, chosen - prompt].float()
            draws = torch.multinomial(logits.softmax(-1).flatten(0, 1), 1, generator=gen)
            ids[:, chosen] = draws.view(ids.shape[0], -1)
        return ids

    @torch.inference_mode()
    def judge_rewrite(positions):
        ids = real.clone()
        for pos in positions.tolist():
            with autocast():
                logits = jm(ids[:, :j_length], jv, torch.tensor([pos], device=device))[:, 0].float()
            ids[:, pos] = torch.multinomial(logits.softmax(-1), 1, generator=gen)[:, 0]
        return ids

    @torch.inference_mode()
    def judge_nll(ids, part):
        nll = judge(jm, jv, ids[:, :j_length], jc["prompt"], jc["blocks"], jc["block_size"], autocast)
        return nll[:, first_part + part].float()

    rows = {}
    for part in range(model.parts):
        start = prompt + part * size
        front = torch.arange(start, start + front_size, device=device)
        whole = torch.arange(start, start + size, device=device)
        base = judge_nll(real, part)
        cases = {
            "A1 front only, back half real (z posterior)": model_rewrite(front, z_post),
            "A2 back then front (z posterior)": model_rewrite(whole, z_post),
            "A2 back then front (z prior)": model_rewrite(whole, z_prior),
            "judge writes front, cannot see back": judge_rewrite(front),
        }
        rows.setdefault("real text NLL", []).append(base.mean(0))
        for name, ids in cases.items():
            rows.setdefault(name, []).append((judge_nll(ids, part) - base).mean(0))
            same = (ids[:, start : start + front_size] == real[:, start : start + front_size])
            rows.setdefault(name + " | same-as-real", []).append(same.float().mean(0))

    result = {name: torch.stack(values).mean(0).tolist() for name, values in rows.items()}
    print(f"{'':52} " + " ".join(f"s{k:<5}" for k in range(size)))
    for name, v in result.items():
        if "same-as-real" in name:
            print(f"{name:52} " + " ".join(f"{x:5.0%} " for x in v))
        elif name == "real text NLL":
            print(f"{name:52} " + " ".join(f"{x:5.2f}  " for x in v))
        else:
            print(f"{name:52} " + " ".join(f"{x:+5.2f} " for x in v))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
