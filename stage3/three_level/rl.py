"""用 RL 微调三级解码模型，修复份内接合处（第 8 槽）的断裂。

问题（见 stage3/docs/three-level-step1-results.md 第 5 节）：前半段看得见第 8 槽，但从 slot 0
往右写时逐渐偏离，只有最后一个词转向，所以接不上。teacher forcing 下前缀永远是真实词，
模型学不到"写偏了要提前拐回来"。这里直接在模型自己写的前缀上训练。

每一步：
  1. 取 B 条真实文本，随机挑一个生成组 g 和其中一份 j；其余位置保留真实文本。
  2. 本组的 4 个 z 从先验 p(z | H) 采样（与生成时相同），每条上下文采 K 个样本：
     按调度先写 slot 8..15、再写 0..7（每轮一个词，共 16 轮）。
  3. 奖励模型（阶段 2 的 causal，默认 causal-s42，与评估用的 s43 分开）从左往右给这一份的
     16 个词打分：R = −Σ_k w_k · NLL_k / Σ_k w_k，接合处（见 bridge_slots）的权重为 --junction-weight。
     覆盖整份是为了防止作弊（例如把前半段写成万能过渡句，只让 slot 8 显得自然）。
  4. 优势 A = R − 同一上下文 K 个样本的平均奖励（GRPO 式基线），再除以批内标准差。
  5. 策略梯度 −A · mean_k log π(x_k) 只作用在这 16 个采样位置上；log π 用一次带梯度的前向
     重新算出（可见关系保证它与采样时的分布完全相同）。H 和 z 不求梯度，所以 RL 只更新 D。
  6. 同时在另一批真实文本上加原来的训练损失（词 CE + free bits KL）作锚，权重 --anchor，
     防止模型为了迎合奖励模型而越写越单调、似然变差。

输出到 <run>-rl<...>/，格式与 train.py 相同，可直接用 samples.py、junction.py 评估。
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
from stage3.three_level.samples import load_three_level
from stage3.three_level.train import evaluate, losses


def bridge_slots(config, part_size):
    """接合处的槽和其中最关键的一个：两段分别写好的路在这里接上。

    按段倒序（g > 1）：后写的前半段要接上先写的跳跃词 L−g，接合处是 L−g−1、L−g、L−g+1；
    逐词倒序（g = 1）：从右往左写的链要在 slot 0 接上左边一份的结尾，接合处是 slot 0、1；
    正序和 causal 没有份内接合处，取 slot 0、1（衔接处）。
    """
    segment = config.get("segment", 1)
    if config["schedule"] == "reverse" and segment > 1:
        jump = part_size - segment
        return [jump - 1, jump, jump + 1], jump
    return [0, 1], 0


def influence_matrix(part_clock):
    """[L, L] 布尔矩阵 M：M[k, m] 表示第 k 个词能影响奖励模型在第 m 个词上的 NLL。

    奖励模型从左往右打分，第 m 项只依赖 slot ≤ m 的词。词 k 能影响第 m 项，当且仅当
    k ≤ m（直接作为上文），或者 slot ≤ m 里有比 k 晚写的词（k 通过策略影响了它）。
    其余的项与 k 无关，从 k 的信用里去掉只会降低方差，不改变梯度的期望。
    """
    size = part_clock.shape[0]
    slot = torch.arange(size, device=part_clock.device)
    later = part_clock[None, :] > part_clock[:, None]               # [k, j]：j 比 k 晚写
    later_upto = (later[:, :, None] & (slot[None, :, None] <= slot[None, None, :])).any(1)
    return (slot[:, None] <= slot[None, :]) | later_upto


def rollout(model, visible, mask, clock, real, group, part, draws, generator):
    """在真实上下文里重写第 group 组第 part 份；返回 (ids, z, h, 位置, 采样时的 log π)。"""
    batch = real.shape[0] * draws
    ids = real.repeat_interleave(draws, 0)
    with torch.no_grad():
        h = model.history(ids)
        z = model.encode(ids, h)[0].float()
        parts = slice(group * model.parts, (group + 1) * model.parts)
        z[:, parts] = model.sample_prior(h[:, group], generator)
    start = model.prompt + group * model.group_size + part * model.part_size
    positions = torch.arange(start, start + model.part_size, device=ids.device)
    order = clock[positions - model.prompt]
    sampled_logp = torch.zeros(batch, model.part_size, device=ids.device)
    with torch.no_grad():
        for t in sorted(set(order.tolist())):
            index = (order == t).nonzero(as_tuple=True)[0]
            chosen = positions[index]
            logits = model.decode(ids, visible, z, h, mask)[:, chosen - model.prompt].float()
            logp = logits.log_softmax(-1)
            draws_ = torch.multinomial(logp.exp().flatten(0, 1), 1, generator=generator)
            draws_ = draws_.view(batch, -1)
            ids[:, chosen] = draws_
            sampled_logp[:, index] = logp.gather(-1, draws_[..., None])[..., 0]
    return ids, z, h, positions, sampled_logp


def policy_logp(model, visible, mask, ids, z, h, positions):
    """一次带梯度的前向：每个采样位置的 log π(x_k | 调度允许看到的内容)，[batch, L]。"""
    logits = model.decode(ids, visible, z, h, mask)[:, positions - model.prompt].float()
    return logits.log_softmax(-1).gather(-1, ids[:, positions][..., None])[..., 0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True, help="要微调的三级解码运行目录")
    p.add_argument("--reward", type=Path, default=Path("runs/schedule-mask/causal-s42"))
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--contexts", type=int, default=16, help="每步多少条真实上下文")
    p.add_argument("--draws", type=int, default=4, help="每条上下文采几个样本（K）")
    p.add_argument("--junction-weight", type=float, default=2.0, help="接合处在奖励里的权重")
    p.add_argument("--credit", choices=("sequence", "token"), default="sequence",
                   help="sequence：整份一个优势；token：每个词只对它能影响的奖励项负责（见 influence_matrix）")
    p.add_argument("--anchor", type=float, default=1.0, help="原训练损失（锚）的权重")
    p.add_argument("--anchor-batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--eval-windows", type=int, default=2048)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", type=Path, help="默认：<run>-rl-jw<权重>-a<锚>-s<种子>")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    device = torch.device(args.device)
    autocast = precision_context(device, "bf16")
    model, visible, c = load_three_level(args.run, device)
    model.train()
    reward_model, reward_visible, rc = load(args.reward, device)
    if rc["schedule"] != "causal":
        raise ValueError("奖励模型必须是 causal 运行")
    r_length = rc["prompt"] + rc["blocks"] * rc["block_size"]
    r_first = (r_length - model.group_size - rc["prompt"]) // model.part_size
    if rc["block_size"] != model.part_size or r_length < model.prompt + model.group_size:
        raise ValueError("奖励模型的块长必须等于份长，且窗口能容下 prompt 末尾和一整组")
    credit = "" if args.credit == "sequence" else "-tok"
    out = args.out or args.run.parent / (
        f"{args.run.name}-rl{credit}-jw{args.junction_weight:g}-a{args.anchor:g}-s{args.seed}")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"必须使用新的实验目录：{out}")
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    data = Path(c["data"])
    train = Windows(data / "train.bin", model.length)
    dev = Windows(data / "dev.bin", model.length)
    mask = model.decoder_mask(visible)
    clock = group_clock(c["schedule"], model.groups, model.parts, model.part_size,
                        c.get("stagger"), c.get("segment", 1)).to(device)
    bridge, main_slot = bridge_slots(c, model.part_size)
    weights = torch.ones(model.part_size, device=device)
    weights[bridge] = args.junction_weight
    ordinary = [k for k in range(1, model.part_size) if k not in bridge]
    influence = influence_matrix(clock[: model.part_size]).float()  # 每份的书写顺序都一样
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                                  weight_decay=0.1, fused=device.type == "cuda")
    config = c | {"rl": vars(args) | {"run": str(args.run), "reward": str(args.reward),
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
            real = train.batch(train.random_starts(rng, args.contexts)).to(device)
            with autocast():
                ids, z, h, positions, _ = rollout(model, visible, mask, clock, real, group, part,
                                                  args.draws, generator)
            end = model.prompt + (group + 1) * model.group_size
            nll = judge(reward_model, reward_visible, ids[:, end - r_length : end], rc["prompt"],
                        rc["blocks"], rc["block_size"], autocast)[:, r_first + part].float().clone()
            contrib = -(nll * weights) / weights.sum()                       # [batch, L]
            reward = contrib.sum(-1)
            if args.credit == "sequence":
                credit = reward[:, None].expand(-1, model.part_size)
            else:
                credit = contrib @ influence.T                                # [batch, L]
            grouped = credit.reshape(args.contexts, args.draws, -1)
            advantage = (grouped - grouped.mean(1, keepdim=True)).reshape(-1, model.part_size)
            advantage = advantage / (advantage.std() + 1e-6)
            anchor_ids = train.batch(train.random_starts(rng, args.anchor_batch)).to(device)
            with autocast():
                logp = policy_logp(model, visible, mask, ids, z, h, positions)
                policy_loss = -(advantage * logp).mean()
                word_nll, kl, _, _ = losses(model, anchor_ids, visible)
                penalty = kl.mean(0).clamp(min=model.parts * c["capacity"]).mean()
                anchor_loss = word_nll.mean() + penalty / model.group_size
                loss = policy_loss + args.anchor * anchor_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            lr = args.lr * min(1.0, step / args.warmup) * (
                0.5 * (1 + math.cos(math.pi * step / args.steps)) if step > args.warmup else 1.0)
            for group_ in optimizer.param_groups:
                group_["lr"] = lr
            optimizer.step()
            others = nll[:, ordinary].mean(1)  # 普通位置：除 slot 0 和接合处以外
            for key, value in (
                ("reward", reward.mean()), ("reward_nll_mean", nll.mean()),
                ("reward_junction_excess", (nll[:, main_slot] - others).mean()),
                ("reward_before_junction_excess", (nll[:, max(main_slot - 1, 0)] - others).mean()),
                ("anchor_word_ce", word_nll.mean()), ("anchor_kl_per_part", kl.mean() / model.parts),
                ("logp_mean", logp.mean()), ("seconds", torch.tensor(time.perf_counter() - begin)),
            ):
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


if __name__ == "__main__":
    main()
