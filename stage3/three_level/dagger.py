"""DAgger：在模型自己写偏的状态上，用自己的 best-of-N 当专家，再做 SFT（结果文档第 16 节）。

只用 k > 0 的状态：k = 0 时挑出来的整条路径和真实文本一样"一定接得上"，前面的词靠左边就能猜对，
训练它等于回到 teacher forcing。k > 0 时前缀是模型自己写偏的，左边会误导，正确的下一个词只有看后半段
才知道，这正是 teacher forcing 里从来没有的状态。

collect：A1 设置（后半段和其余位置是真实文本，z 取后验均值）。每批随机挑组、份和截取点 k
（--keep，默认 1..5）。前 k 个词由模型写一次，再采 N 条补全。先要接上：接合处 slot L−g、L−g+1
的奖励模型（causal-s42）NLL 比接在真实前半段之后高出不到 δ；再在接上的候选里按这一份 16 个词的
总 NLL 挑最好的一条（用总 NLL，slot 7 被写得别扭也会被扣分）。一条都接不上的状态丢掉。

train：只训练 D。损失只算在补全的那几个槽上（写偏的前缀只作为输入），再在真实文本上加原训练损失
作锚。H 和 z 由真实文本算出（上层冻结，与采数据时相同）。

用法（在仓库根目录）：
  python -m stage3.three_level.dagger collect --run runs/three-level/reverse8g8-r8-zgroup-w1-cap4-s42
  python -m stage3.three_level.dagger train --run runs/three-level/reverse8g8-r8-zgroup-w1-cap4-s42 \\
      --data runs/three-level/dagger-data-cap4.pt
"""


import argparse
import json
import math
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F

from common.data import Windows
from common.training import GracefulStop, append_record, precision_context
from stage2.mask.sample_eval import judge, load
from stage3.schedules import group_clock
from stage3.three_level.rl import freeze_upper_levels
from stage3.three_level.rlvr import rollout_a1
from stage3.three_level.samples import load_three_level
from stage3.three_level.train import evaluate, losses


def completion_mask(model, groups, parts, keeps, segment):
    """[batch, N − prompt] 布尔矩阵：每条样本补全的那几个槽（第 g 组第 j 份的 slot k..L−g−1）。"""
    batch = len(groups)
    mask = torch.zeros(batch, model.groups * model.group_size, dtype=torch.bool,
                       device=groups.device)
    start = groups * model.group_size + parts * model.part_size
    slot = torch.arange(model.groups * model.group_size, device=groups.device)
    offset = slot[None, :] - start[:, None]
    mask |= (offset >= keeps[:, None]) & (offset < model.part_size - segment)
    return mask


def collect(args):
    device = torch.device(args.device)
    autocast = precision_context(device, "bf16")
    model, visible, c = load_three_level(args.run, device)
    model.eval()
    segment = c.get("segment", 1)
    if c["schedule"] != "reverse" or segment <= 1:
        raise ValueError("只针对按段倒序（reverse, segment > 1）")
    rm, rv, rc = load(args.reward, device)
    rm.requires_grad_(False)
    r_length = rc["prompt"] + rc["blocks"] * rc["block_size"]
    r_first = (r_length - model.group_size - rc["prompt"]) // model.part_size
    jump = model.part_size - segment
    mask = model.decoder_mask(visible)
    clock = group_clock(c["schedule"], model.groups, model.parts, model.part_size,
                        c.get("stagger"), segment).to(device)
    rng = random.Random(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    train = Windows(Path(c["data"]) / "train.bin", model.length)

    def score(ids, group, part):
        end = model.prompt + (group + 1) * model.group_size
        with torch.inference_mode():
            return judge(rm, rv, ids[:, end - r_length : end], rc["prompt"], rc["blocks"],
                         rc["block_size"], autocast)[:, r_first + part].float()

    kept = {"ids": [], "real": [], "group": [], "part": [], "keep": []}
    stats = {"delta_first": [], "delta_best": [], "connected": []}
    begin = time.perf_counter()
    for batch in range(args.states // args.contexts):
        group, part = rng.randrange(model.groups), rng.randrange(model.parts)
        keep = rng.choice(args.keep)
        real = train.batch(train.random_starts(rng, args.contexts)).to(device)
        with autocast():
            ids, _, _, _, _ = rollout_a1(model, visible, mask, clock, real, group, part, keep,
                                         args.draws, segment, generator)
        nll = torch.cat([score(rows, group, part) for rows in ids.split(args.score_batch)])
        nll = nll.view(args.contexts, args.draws, -1)
        nll_real = score(real, group, part)[:, None]
        delta = (nll[..., [jump, jump + 1]] - nll_real[..., [jump, jump + 1]]).mean(-1)
        # 先要接上（Δ < δ），再在接上的候选里挑总 NLL 最低的（slot 7 写得别扭也会被扣分）。
        connected = delta < args.delta
        pick = nll.sum(-1).masked_fill(~connected, float("inf")).argmin(1)
        rows = torch.arange(args.contexts, device=device)
        best = delta[rows, pick]
        good = connected.any(1)
        chosen = ids.view(args.contexts, args.draws, -1)[rows, pick]
        kept["ids"].append(chosen[good].cpu())
        kept["real"].append(real[good].cpu())
        for key, value in (("group", group), ("part", part), ("keep", keep)):
            kept[key].append(torch.full((int(good.sum()),), value))
        stats["delta_first"].append(delta[:, 0].cpu())
        stats["delta_best"].append(best.cpu())
        stats["connected"].append(good.float().cpu())
        if (batch + 1) % 64 == 0:
            done = (batch + 1) * args.contexts
            print(f"{done}/{args.states} states, kept {sum(len(x) for x in kept['ids'])}, "
                  f"{time.perf_counter() - begin:.0f}s", flush=True)
    data = {key: torch.cat(value) for key, value in kept.items()}
    summary = {
        "states": args.states, "kept": len(data["ids"]),
        "delta_first_median": float(torch.cat(stats["delta_first"]).median()),
        "delta_best_median": float(torch.cat(stats["delta_best"]).median()),
        "connected_rate": float(torch.cat(stats["connected"]).mean()),
        "first_sample_connected_rate": float((torch.cat(stats["delta_first"]) < args.delta)
                                             .float().mean()),
    }
    print(json.dumps(summary), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"data": data, "summary": summary, "args": vars(args) | {
        "run": str(args.run), "reward": str(args.reward), "out": str(args.out)}}, args.out)


def train_sft(args):
    device = torch.device(args.device)
    autocast = precision_context(device, "bf16")
    model, visible, c = load_three_level(args.run, device)
    model.train()
    segment = c.get("segment", 1)
    blob = torch.load(args.data, map_location="cpu", weights_only=False)
    data = blob["data"]
    out = args.out or args.run.parent / (
        f"{args.run.name}-dagger-{args.data.stem}-a{args.anchor:g}-s{args.seed}")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"必须使用新的实验目录：{out}")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    train = Windows(Path(c["data"]) / "train.bin", model.length)
    dev = Windows(Path(c["data"]) / "dev.bin", model.length)
    mask = model.decoder_mask(visible)
    params = freeze_upper_levels(model)
    optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1,
                                  fused=device.type == "cuda")
    config = c | {"dagger": vars(args) | {"run": str(args.run), "data": str(args.data),
                                          "out": str(out), "collect": blob["summary"]}}
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
    eval_args = argparse.Namespace(eval_windows=args.eval_windows,
                                   eval_batch_size=args.eval_batch_size)

    def dev_record(step):
        return {"kind": "dev", "step": step} | evaluate(model, dev, visible, eval_args, device,
                                                        autocast)

    record = dev_record(0)
    append_record(out / "metrics.jsonl", record)
    print(json.dumps({k: v for k, v in record.items() if k != "ce_by_part_slot"}), flush=True)
    size = len(data["ids"])
    sums = {}
    with GracefulStop() as stop:
        for step in range(1, args.steps + 1):
            index = torch.tensor([rng.randrange(size) for _ in range(args.batch_size)])
            ids = data["ids"][index].to(device)
            real = data["real"][index].to(device)
            targets = completion_mask(model, data["group"][index].to(device),
                                      data["part"][index].to(device),
                                      data["keep"][index].to(device), segment)
            anchor_ids = train.batch(train.random_starts(rng, args.anchor_batch)).to(device)
            with autocast():
                with torch.no_grad():
                    h = model.history(real)
                    z = model.encode(real, h)[0].float()
                logits = model.decode(ids, visible, z, h, mask)
                nll = F.cross_entropy(logits.float()[targets], ids[:, model.prompt:][targets])
                word_nll, kl, _, _ = losses(model, anchor_ids, visible)
                penalty = kl.mean(0).clamp(min=model.parts * c["capacity"]).mean()
                loss = nll + args.anchor * (word_nll.mean() + penalty / model.group_size)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            lr = args.lr * min(1.0, step / args.warmup) * (
                0.5 * (1 + math.cos(math.pi * step / args.steps)) if step > args.warmup else 1.0)
            for group_ in optimizer.param_groups:
                group_["lr"] = lr
            optimizer.step()
            for key, value in (("sft_nll", nll), ("anchor_word_ce", word_nll.mean())):
                sums.setdefault(key, []).append(float(value.detach()))
            if step % args.log_every == 0:
                record = {"kind": "train", "step": step, "lr": lr, "grad_norm": float(norm)} | {
                    key: sum(v) / len(v) for key, v in sums.items()}
                sums = {}
                append_record(out / "metrics.jsonl", record)
                print(json.dumps(record), flush=True)
            if stop.requested:
                break
    record = dev_record(step)
    append_record(out / "metrics.jsonl", record)
    print(json.dumps({k: v for k, v in record.items() if k != "ce_by_part_slot"}), flush=True)
    (out / "final.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    torch.save({"config": config, "model": model.state_dict()}, out / "model.pt")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    pc = sub.add_parser("collect")
    pc.add_argument("--run", type=Path, required=True)
    pc.add_argument("--reward", type=Path, default=Path("runs/schedule-mask/causal-s42"))
    pc.add_argument("--states", type=int, default=4096)
    pc.add_argument("--contexts", type=int, default=8, help="每批多少条上下文（每条再乘 --draws）")
    pc.add_argument("--draws", type=int, default=32)
    pc.add_argument("--keep", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    pc.add_argument("--delta", type=float, default=0.5)
    pc.add_argument("--score-batch", type=int, default=128)
    pc.add_argument("--seed", type=int, default=5)
    pc.add_argument("--out", type=Path, default=Path("runs/three-level/dagger-data-cap4.pt"))
    pc.add_argument("--device", default="cuda")
    pt = sub.add_parser("train")
    pt.add_argument("--run", type=Path, required=True)
    pt.add_argument("--data", type=Path, required=True)
    pt.add_argument("--steps", type=int, default=1000)
    pt.add_argument("--batch-size", type=int, default=32)
    pt.add_argument("--anchor", type=float, default=1.0)
    pt.add_argument("--anchor-batch", type=int, default=32)
    pt.add_argument("--lr", type=float, default=1e-4)
    pt.add_argument("--warmup", type=int, default=20)
    pt.add_argument("--log-every", type=int, default=50)
    pt.add_argument("--eval-windows", type=int, default=2048)
    pt.add_argument("--eval-batch-size", type=int, default=64)
    pt.add_argument("--seed", type=int, default=7)
    pt.add_argument("--out", type=Path)
    pt.add_argument("--device", default="cuda")
    args = p.parse_args()
    collect(args) if args.command == "collect" else train_sft(args)


if __name__ == "__main__":
    main()
