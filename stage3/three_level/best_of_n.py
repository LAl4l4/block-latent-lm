"""可行性测试：从模型自己写偏的前缀出发，用自己的 D 采 N 条补全、挑最好的一条，能不能接上第 8 槽？

这是"先 SFT 再 RL"（结果文档第 12 节）的第一步，不训练。对第一个生成组的每一份，其余位置都是真实文本：
  A1  后半段 slot L−g..L−1 是真实文本，z 取后验均值（与 junction.py 相同）
  A2  后半段由模型按调度先写，z 从先验采样（生成时的真实情况，也是 SFT 数据的来源）
前半段先由模型完整写一遍，得到一条"写偏的样本"。对每个截取点 k，保留它的前 k 个词，从 slot k 起
采 N 条补全，只用奖励模型（默认 causal-s42）在这一份 16 个词上的总 NLL 挑最好的一条。best-of-n 在
前 n 条里挑，n = 1 等于随便采一条。
报告用另外两个评委（默认 s43 和 wide-1m），给出每个槽比真实文本高出多少；A1 另外报告前半段与真实词
相同的比例。如果挑出来的补全能接上，slot 8 的高出量应该明显下降；从它在哪些槽开始和真实词重合、
哪些槽的代价上升，可以看出接得上的补全从哪里开始拐。

用法（在仓库根目录）：
  python -m stage3.three_level.best_of_n --run runs/three-level/reverse8g8-r8-zgroup-w1-cap4-s42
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
    p.add_argument("--reward", type=Path, default=Path("runs/schedule-mask/causal-s42"),
                   help="只用它来挑选")
    p.add_argument("--judges", type=Path, nargs="+",
                   default=[Path("runs/schedule-mask/causal-s43"),
                            Path("runs/schedule-mask-wide-1m/causal-s42")], help="只用它们来报告")
    p.add_argument("--data", type=Path, default=Path("data/prepared"))
    p.add_argument("--windows", type=int, default=256)
    p.add_argument("--contexts", type=int, default=16, help="每批多少条上下文（每条再乘 --draws）")
    p.add_argument("--draws", type=int, default=64)
    p.add_argument("--best", type=int, nargs="+", default=[1, 4, 16, 64])
    p.add_argument("--keep", type=int, nargs="+", default=[0, 2, 4, 6], help="截取点 k：保留前 k 个词")
    p.add_argument("--settings", nargs="+", default=["A1", "A2"], choices=("A1", "A2"))
    p.add_argument("--decode-batch", type=int, default=128,
                   help="每次前向的行数；全词表 logits 很大，8 GB 显存下不要调高")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--out", type=Path, help="可选：把结果写成 JSON")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if max(args.best) > args.draws:
        raise ValueError("--best 不能超过 --draws")
    device = torch.device(args.device)
    autocast = precision_context(device, "bf16")
    model, visible, c = load_three_level(args.run, device)
    model.eval()
    if c["schedule"] != "reverse" or c.get("segment", 1) <= 1:
        raise ValueError("只针对按段倒序（reverse, segment > 1）")
    scorers = {"reward": load(args.reward, device)} | {
        f"{j.parent.name}/{j.name}": load(j, device) for j in args.judges}
    for name, (_, _, jc) in scorers.items():
        if jc["prompt"] + jc["blocks"] * jc["block_size"] != model.prompt + model.group_size:
            raise ValueError(f"{name} 的窗口必须正好覆盖 prompt 和第一个生成组")
    _, _, jc = scorers["reward"]
    first_part = (jc["blocks"] * jc["block_size"] - model.group_size) // model.part_size
    window = model.prompt + model.group_size

    dev = Windows(args.data / "dev.bin", model.length)
    real_all = dev.batch(dev.random_starts(random.Random(args.seed), args.windows)).to(device)
    mask = model.decoder_mask(visible)
    clock = group_clock(c["schedule"], model.groups, model.parts, model.part_size,
                        c.get("stagger"), c.get("segment", 1)).to(device)
    gen = torch.Generator(device=device).manual_seed(0)
    prompt, size = model.prompt, model.part_size
    front_size = size - c["segment"]

    @torch.inference_mode()
    def write(ids, positions, z, h):
        """按调度顺序采样 positions 上的词（就地写入 ids），分小批前向。"""
        order = clock[positions - prompt]
        for t in sorted(set(order.tolist())):
            chosen = positions[order == t]
            for rows in torch.arange(ids.shape[0], device=device).split(args.decode_batch):
                with autocast():
                    logits = model.decode(ids[rows], visible, z[rows], h[rows], mask)
                probs = logits[:, chosen - prompt].float().softmax(-1)
                draws = torch.multinomial(probs.flatten(0, 1), 1, generator=gen)
                ids[rows[:, None], chosen[None, :]] = draws.view(len(rows), -1)
        return ids

    @torch.inference_mode()
    def score(name, ids, part):
        jm, jv, jc_ = scorers[name]
        out = []
        for rows in ids.split(args.decode_batch):
            nll = judge(jm, jv, rows[:, :window], jc_["prompt"], jc_["blocks"], jc_["block_size"],
                        autocast)
            out.append(nll[:, first_part + part].float())
        return torch.cat(out)

    sums, counts = {}, {}

    def add(key, value):
        sums[key] = sums.get(key, 0) + value.sum(0)
        counts[key] = counts.get(key, 0) + value.shape[0]

    done = 0
    for chunk in real_all.split(args.contexts):
        b = chunk.shape[0]
        with torch.inference_mode(), autocast():
            h = model.history(chunk)
            z_post = model.encode(chunk, h)[0].float()
        z_prior = z_post.clone()
        z_prior[:, : model.parts] = model.sample_prior(h[:, 0], gen)
        h_rep = h.repeat_interleave(args.draws, 0)
        for setting in args.settings:
            z = z_post if setting == "A1" else z_prior
            z_rep = z.repeat_interleave(args.draws, 0)
            for part in range(model.parts):
                start = prompt + part * size
                front = torch.arange(start, start + front_size, device=device)
                back = torch.arange(start + front_size, start + size, device=device)
                ids = chunk.clone()
                if setting == "A2":
                    ids = write(ids, back, z, h)
                drifted = write(ids.clone(), front, z, h)
                real_nll = {name: score(name, chunk, part) for name in scorers if name != "reward"}
                for k in args.keep:
                    cand = drifted.repeat_interleave(args.draws, 0)
                    cand = write(cand, front[k:], z_rep, h_rep)
                    reward = score("reward", cand, part).sum(-1).view(b, args.draws)
                    nll = {name: score(name, cand, part).view(b, args.draws, size)
                           for name in real_nll}
                    same = (cand.view(b, args.draws, -1)[:, :, front]
                            == chunk[:, None, front]).float()
                    for n in args.best:
                        pick = reward[:, :n].argmin(1)
                        rows = torch.arange(b, device=device)
                        for name in real_nll:
                            add(f"{setting} k={k} best-of-{n} | {name}",
                                nll[name][rows, pick] - real_nll[name])
                        add(f"{setting} k={k} best-of-{n} | same-as-real", same[rows, pick])
                        add(f"{setting} k={k} best-of-{n} | reward", reward[rows, pick][:, None])
        done += b
        print(f"{done}/{real_all.shape[0]} contexts done", flush=True)

    result = {key: (sums[key] / counts[key]).tolist() for key in sums}
    print(f"{'':48} " + " ".join(f"s{k:<5}" for k in range(size)))
    for key, v in result.items():
        if key.endswith("| reward"):
            continue
        if key.endswith("same-as-real"):
            print(f"{key:48} " + " ".join(f"{x:5.0%} " for x in v))
        else:
            print(f"{key:48} " + " ".join(f"{x:+5.2f} " for x in v))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
