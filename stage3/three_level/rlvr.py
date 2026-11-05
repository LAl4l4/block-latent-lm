"""RLVR：接上了就奖励，没接上就惩罚（结果文档第 14 节）。

设置与 junction.py 的 A1 相同：第 g 组第 j 份的后半段 slot L−g..L−1 和其余位置都是真实文本，z 取真实
文本的后验均值。后半段是定死的真实文本，模型没法挑一个好接的后半段，也没法把断点挪走。

每一步：
  1. 随机挑组、份和截取点 k（--keep，默认 0..5）。前半段的前 k 个词由当前策略写一次（同一条上下文
     的 K 个样本共享这个写偏的前缀），再从 slot k 起采 K 条补全，按调度顺序逐词写。
  2. 判定：奖励模型（默认 causal-s42）给接合处 slot L−g、L−g+1 的 NLL，减去同一位置接在真实前半段
     之后的 NLL，取平均得 Δ。Δ < δ 算接上，奖励 1，否则 0。参照来自同一条上下文，所以不会因为
     slot 8 本身是个生僻词而判失败。
  3. 优势 = 奖励 − 同一上下文 K 条的平均（GRPO），除以批内标准差；只作用在补全的词上。
  4. 防护同 rl.py：只训练 D；在真实文本上加原训练损失作锚，权重 --anchor；在补全位置上加对原模型的
     逐词 KL，权重 --kl-base。
--calibrate N：不训练，用当前模型采 N 批，报告每个 k 下 Δ 的分位数和不同 δ 下的成功率，用来选 δ。

用法（在仓库根目录）：
  python -m stage3.three_level.rlvr --run runs/three-level/reverse8g8-r8-zgroup-w1-cap4-s42 --calibrate 16
  python -m stage3.three_level.rlvr --run runs/three-level/reverse8g8-r8-zgroup-w1-cap4-s42 --delta 1
"""


import argparse
import copy
import json
import math
from pathlib import Path
import random
import time

import torch

from common.data import Windows
from common.training import GracefulStop, append_record, precision_context
from stage2.mask.sample_eval import judge, load
from stage3.schedules import group_clock
from stage3.three_level.rl import freeze_upper_levels, policy_log_probs
from stage3.three_level.samples import load_three_level
from stage3.three_level.train import evaluate, losses


def write_positions(model, ids, visible, z, h, mask, clock, positions, generator):
    """按调度顺序在 positions 上逐轮采样（就地写入 ids），返回采样时的 log π，[batch, len(positions)]。"""
    order = clock[positions - model.prompt]
    logp = torch.zeros(ids.shape[0], len(positions), device=ids.device)
    for t in sorted(set(order.tolist())):
        index = (order == t).nonzero(as_tuple=True)[0]
        chosen = positions[index]
        lp = model.decode(ids, visible, z, h, mask)[:, chosen - model.prompt].float().log_softmax(-1)
        draws = torch.multinomial(lp.exp().flatten(0, 1), 1, generator=generator)
        draws = draws.view(ids.shape[0], -1)
        ids[:, chosen] = draws
        logp[:, index] = lp.gather(-1, draws[..., None])[..., 0]
    return logp


@torch.no_grad()
def rollout_a1(model, visible, mask, clock, real, group, part, keep, draws, segment, generator):
    """A1 下重写第 group 组第 part 份的前半段：前 keep 个词每条上下文写一次，其余采 draws 条。

    返回 (ids [batch·draws, N], z, h, 补全位置, 补全的采样 log π)。
    """
    h = model.history(real)
    z = model.encode(real, h)[0].float()
    start = model.prompt + group * model.group_size + part * model.part_size
    front = torch.arange(start, start + model.part_size - segment, device=real.device)
    ids = real.clone()
    if keep:
        write_positions(model, ids, visible, z, h, mask, clock, front[:keep], generator)
    ids = ids.repeat_interleave(draws, 0)
    z, h = z.repeat_interleave(draws, 0), h.repeat_interleave(draws, 0)
    logp = write_positions(model, ids, visible, z, h, mask, clock, front[keep:], generator)
    return ids, z, h, front[keep:], logp


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--reward", type=Path, default=Path("runs/schedule-mask/causal-s42"))
    p.add_argument("--delta", type=float, help="Δ < δ 算接上（nats）；训练时必须给")
    p.add_argument("--keep", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--contexts", type=int, default=8)
    p.add_argument("--draws", type=int, default=8)
    p.add_argument("--kl-base", type=float, default=0.1)
    p.add_argument("--anchor", type=float, default=1.0)
    p.add_argument("--anchor-batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--eval-windows", type=int, default=2048)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--calibrate", type=int, default=0, help=">0：不训练，只采这么多批来选 δ")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if not args.calibrate and args.delta is None:
        p.error("训练时必须给 --delta（先用 --calibrate 选）")
    device = torch.device(args.device)
    autocast = precision_context(device, "bf16")
    model, visible, c = load_three_level(args.run, device)
    segment = c.get("segment", 1)
    if c["schedule"] != "reverse" or segment <= 1:
        raise ValueError("RLVR 的 A1 设置只针对按段倒序（reverse, segment > 1）")
    reward_model, reward_visible, rc = load(args.reward, device)
    reward_model.requires_grad_(False)
    r_length = rc["prompt"] + rc["blocks"] * rc["block_size"]
    r_first = (r_length - model.group_size - rc["prompt"]) // model.part_size
    if rc["block_size"] != model.part_size or r_length < model.prompt + model.group_size:
        raise ValueError("奖励模型的块长必须等于份长，且窗口能容下 prompt 末尾和一整组")
    jump = model.part_size - segment
    slots = [jump, jump + 1]
    front_size = model.part_size - segment

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    data = Path(c["data"])
    train = Windows(data / "train.bin", model.length)
    dev = Windows(data / "dev.bin", model.length)
    mask = model.decoder_mask(visible)
    clock = group_clock(c["schedule"], model.groups, model.parts, model.part_size,
                        c.get("stagger"), segment).to(device)

    def score(ids, group, part):
        end = model.prompt + (group + 1) * model.group_size
        with torch.no_grad():
            return judge(reward_model, reward_visible, ids[:, end - r_length : end], rc["prompt"],
                         rc["blocks"], rc["block_size"], autocast)[:, r_first + part].float().clone()

    def step_rollout(real, group, part, keep):
        with autocast():
            ids, z, h, positions, logp = rollout_a1(model, visible, mask, clock, real, group, part,
                                                    keep, args.draws, segment, generator)
        nll = score(ids, group, part)
        nll_real = score(real, group, part).repeat_interleave(args.draws, 0)
        delta = (nll[:, slots] - nll_real[:, slots]).mean(-1)
        completion = (nll - nll_real)[:, keep:front_size].mean(-1)
        return ids, z, h, positions, delta, completion

    if args.calibrate:
        model.eval()
        deltas = {k: [] for k in args.keep}
        for _ in range(args.calibrate):
            real = train.batch(train.random_starts(rng, args.contexts)).to(device)
            group, part = rng.randrange(model.groups), rng.randrange(model.parts)
            for keep in args.keep:
                deltas[keep].append(step_rollout(real, group, part, keep)[4].cpu())
        thresholds = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0)
        print("k   Δ 的 10/25/50/75/90 分位          成功率 δ=" + " ".join(f"{d:<5g}" for d in thresholds))
        for keep, values in deltas.items():
            v = torch.cat(values)
            q = torch.quantile(v, torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9]))
            rates = [(v < d).float().mean().item() for d in thresholds]
            print(f"{keep}   " + " ".join(f"{x:+5.2f}" for x in q.tolist()) + "        "
                  + " ".join(f"{r:5.0%}" for r in rates))
        return

    model.train()
    out = args.out or args.run.parent / (
        f"{args.run.name}-rlvr-d{args.delta:g}-kl{args.kl_base:g}-a{args.anchor:g}-s{args.seed}")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"必须使用新的实验目录：{out}")
    out.mkdir(parents=True, exist_ok=True)
    base = copy.deepcopy(model).eval().requires_grad_(False) if args.kl_base > 0 else None
    params = freeze_upper_levels(model)
    optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1,
                                  fused=device.type == "cuda")
    config = c | {"rlvr": vars(args) | {"run": str(args.run), "reward": str(args.reward),
                                        "out": str(out)}}
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
    eval_args = argparse.Namespace(eval_windows=args.eval_windows,
                                   eval_batch_size=args.eval_batch_size)

    def dev_record(step):
        return {"kind": "dev", "step": step} | evaluate(model, dev, visible, eval_args, device,
                                                        autocast)

    record = dev_record(0)
    append_record(out / "metrics.jsonl", record)
    print(json.dumps({k: v for k, v in record.items() if k != "ce_by_part_slot"}), flush=True)
    sums = {}
    with GracefulStop() as stop:
        for step in range(1, args.steps + 1):
            begin = time.perf_counter()
            group, part = rng.randrange(model.groups), rng.randrange(model.parts)
            keep = rng.choice(args.keep)
            real = train.batch(train.random_starts(rng, args.contexts)).to(device)
            ids, z, h, positions, delta, completion = step_rollout(real, group, part, keep)
            reward = (delta < args.delta).float()
            grouped = reward.view(args.contexts, args.draws)
            advantage = (grouped - grouped.mean(1, keepdim=True)).flatten()
            advantage = advantage / (advantage.std() + 1e-6)
            anchor_ids = train.batch(train.random_starts(rng, args.anchor_batch)).to(device)
            with autocast():
                log_probs = policy_log_probs(model, visible, mask, ids, z, h, positions)
                logp = log_probs.gather(-1, ids[:, positions][..., None])[..., 0]
                policy_loss = -(advantage[:, None] * logp).mean()
                kl_base = torch.zeros((), device=device)
                if base is not None:
                    with torch.no_grad():
                        base_log_probs = policy_log_probs(base, visible, mask, ids, z, h, positions)
                    kl_base = (log_probs.exp() * (log_probs - base_log_probs)).sum(-1).mean()
                    policy_loss = policy_loss + args.kl_base * kl_base
                word_nll, kl, _, _ = losses(model, anchor_ids, visible)
                penalty = kl.mean(0).clamp(min=model.parts * c["capacity"]).mean()
                loss = policy_loss + args.anchor * (word_nll.mean() + penalty / model.group_size)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            lr = args.lr * min(1.0, step / args.warmup) * (
                0.5 * (1 + math.cos(math.pi * step / args.steps)) if step > args.warmup else 1.0)
            for group_ in optimizer.param_groups:
                group_["lr"] = lr
            optimizer.step()
            for key, value in (("success", reward.mean()), ("delta", delta.mean()),
                               ("completion_excess", completion.mean()), ("kl_base", kl_base),
                               ("anchor_word_ce", word_nll.mean()), (f"success_k{keep}", reward.mean()),
                               ("seconds", torch.tensor(time.perf_counter() - begin))):
                sums.setdefault(key, []).append(float(value.detach()))
            if step % args.log_every == 0:
                record = {"kind": "train", "step": step, "lr": lr, "grad_norm": float(norm)} | {
                    key: sum(v) / len(v) for key, v in sorted(sums.items())}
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


if __name__ == "__main__":
    main()
