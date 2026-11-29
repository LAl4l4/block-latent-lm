"""去掉 z：在阶段 2 的双流 transformer（按段倒序 reverse8g8）上验证 RL 能否让模型读两边、选一条接得上的路。

三级解码上的四种方法都只把接合处改善了 0.3–1.0 nat（结果文档第 16 节），其中混着 z、H 和上层的影响。
这里换成没有隐变量的阶段 2 模型，只问一个问题：RL 能不能让前半段早早去读后半段，从而接上。

阶段 2 的布局与评委（causal）完全相同：prompt 16 + 7 块 × 16，评委的第 b 块就是模型的第 b 块。
可见规则：位置 i 读得到时钟更早、且块号不大于自己的词。第 b 块的前半段 slot 0..7 读得到前面各块、
本块后半段 slot 8..15（先写）和本块已写的前缀。

子命令：
  probe      A1 接合处实验 + 依赖测试（与 stage3.three_level.junction / dependence 相同的定义）
  calibrate  不训练，报告各截取点 k 下判定量 Δ 的分布和不同 δ 下的接上率
  train      RLVR：A1 设置（只有第 b 块前半段由模型写，其余全是真实文本），前 k 个词由策略写一次，
             再采 K 条补全；Δ = 奖励模型在 slot 6..9 上比接在真实前半段之后多出的 NLL 的平均，
             Δ < δ 奖励 1，否则 0。判定窗口包含 slot 6、7，模型没法把成本挪到 slot 7 来绕过判定。
             GRPO 组内基线；锚 = 原训练损失（真实文本上的 CE）；补全位置上对原模型的 KL。

用法（在仓库根目录）：
  python -m stage3.two_stream.rlvr probe --runs runs/schedule-mask/reverse8g8-s42
  python -m stage3.two_stream.rlvr calibrate --run runs/schedule-mask/reverse8g8-s42
  python -m stage3.two_stream.rlvr train --run runs/schedule-mask/reverse8g8-s42 --delta 0.5
"""


import argparse
import copy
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
from stage2.schedules import token_clock


def layout(c):
    """(clock [N − prompt]，前半段长度，跳跃槽)。只支持倒序（reverse）。

    按段倒序（segment > 1）：前半段 = 最后写的 L − g 个词，从左往右写，难接的是右缝（slot L−g−1 → L−g）。
    逐词倒序（segment = 1）：整块从右往左写；A1 取最后写的 L/2 个词（slot 0..L/2−1，slot L/2−1 先写、
    slot 0 最后写），右边真实的 slot L/2.. 在动笔前就可见，难接的是左缝（上一块末尾 → slot 0）。
    两种调度下 A1 重写的位置和可见范围相同（左文 + 本块 slot L/2..L−1），只是书写方向相反。
    """
    if c["schedule"] != "reverse":
        raise ValueError("只针对倒序（reverse）")
    segment = c.get("segment", 1)
    clock = token_clock(c["schedule"], c["prompt"], c["blocks"], c["block_size"], c.get("stagger"),
                        segment)[0]
    front = c["block_size"] - segment if segment > 1 else c["block_size"] // 2
    return clock, front, front


def nucleus(probs, top_p):
    """top-p（nucleus）截断：只保留累计概率达到 top_p 的最小词集，再归一化。probs [..., V]。"""
    sorted_p, order = probs.sort(-1, descending=True)
    keep = sorted_p.cumsum(-1) - sorted_p < top_p          # 加上自己之前还没到 top_p 的词都保留
    kept = torch.zeros_like(probs).scatter(-1, order, sorted_p * keep)
    return kept / kept.sum(-1, keepdim=True)


def truncate(probs, top_p=1.0, top_k=0):
    """先 top-k（只留概率最大的 k 个词），再在剩下的分布上做 top-p；都不截断时原样返回。"""
    if top_k:
        kth = probs.topk(top_k, -1).values[..., -1:]
        probs = torch.where(probs >= kth, probs, torch.zeros_like(probs))
        probs = probs / probs.sum(-1, keepdim=True)
    return probs if top_p >= 1.0 else nucleus(probs, top_p)


def write_positions(model, ids, visible, clock, prompt, positions, generator, top_p=1.0, top_k=0):
    """按调度顺序在 positions 上逐轮采样（就地写入 ids），返回采样时的 log π，[batch, len]。

    top_p < 1 或 top_k > 0 时截断后采样；返回的 log π 仍是未截断的分布（RL 只用不截断的采样）。
    """
    order = clock[positions - prompt]
    logp = torch.zeros(ids.shape[0], len(positions), device=ids.device)
    for t in sorted(set(order.tolist())):
        index = (order == t).nonzero(as_tuple=True)[0]
        chosen = positions[index]
        lp = model(ids, visible, chosen).float().log_softmax(-1)
        probs = truncate(lp.exp(), top_p, top_k)
        draws = torch.multinomial(probs.flatten(0, 1), 1, generator=generator)
        draws = draws.view(ids.shape[0], -1)
        ids[:, chosen] = draws
        logp[:, index] = lp.gather(-1, draws[..., None])[..., 0]
    return logp


@torch.no_grad()
def rollout_a1(model, visible, clock, c, real, block, keep, draws, generator, top_p=1.0, front=None,
               top_k=0):
    """A1：只重写第 block 块的前半段；前 keep 个词每条上下文写一次，其余采 draws 条。

    front 默认取调度的前半段长度；causal 模型没有前半段，调用方传入 front 即为从块首续写 front 个词。
    返回 (ids [batch·draws, N], 补全位置, 采样时的 log π)。
    """
    prompt, size = c["prompt"], c["block_size"]
    front = front or layout(c)[1]
    start = prompt + block * size
    positions = torch.arange(start, start + front, device=real.device)
    positions = positions[clock[positions - prompt].argsort(stable=True)]   # 按书写顺序：前 keep 个是最先写的
    ids = real.clone()
    if keep:
        write_positions(model, ids, visible, clock, prompt, positions[:keep], generator, top_p, top_k)
    ids = ids.repeat_interleave(draws, 0)
    logp = write_positions(model, ids, visible, clock, prompt, positions[keep:], generator, top_p, top_k)
    return ids, positions[keep:], logp


def near_repeats(ids, positions):
    """每条样本在 positions 上的近距离重复数：与前 1–2 个词相同的词，加上在此之前出现过的 bigram。

    针对 RLAIF 第一轮的作弊方式（"explore explore"、"brave and brave and brave"）；4-gram 重复抓不到它们。
    """
    count = torch.zeros(ids.shape[0], device=ids.device)
    for p in positions.tolist():
        x = ids[:, p]
        count += (x == ids[:, p - 1]).float() + (x == ids[:, p - 2]).float()
        earlier = ids[:, : p - 1]                                    # 以 p−1 结尾之前的所有 bigram
        same = (earlier[:, :-1] == ids[:, p - 1 : p]) & (earlier[:, 1:] == x[:, None])
        count += same.any(1).float()
    return count


def policy_log_probs(model, ids, visible, positions):
    """一次前向：每个采样位置上整个词表的 log π，[batch, len, V]。"""
    return model(ids, visible, positions).float().log_softmax(-1)


def scorer(path, device, autocast, c):
    rm, rv, rc = load(path, device)
    rm.requires_grad_(False)
    if (rc["prompt"], rc["blocks"], rc["block_size"]) != (c["prompt"], c["blocks"], c["block_size"]):
        raise ValueError(f"{path} 的布局与模型不同")

    def score(ids, block, batch=128):
        with torch.inference_mode():
            return torch.cat([judge(rm, rv, rows, rc["prompt"], rc["blocks"], rc["block_size"],
                                    autocast)[:, block].float() for rows in ids.split(batch)])
    return score


def probe(args):
    """A1 接合处实验（两个评委）和依赖测试，对每个运行各做一遍。"""
    device = torch.device(args.device)
    autocast = precision_context(device, "bf16")
    results = {}
    for run in args.runs:
        model, visible, c = load(run, device)
        clock, front, jump = layout(c)
        front = args.front or front
        clock = clock.to(device)
        prompt, size = c["prompt"], c["block_size"]
        judges = {Path(j).parent.name + "/" + Path(j).name: scorer(Path(j), device, autocast, c)
                  for j in args.judges}
        dev = Windows(args.data / "dev.bin", prompt + c["blocks"] * size)
        real_all = dev.batch(dev.random_starts(random.Random(args.seed), args.windows)).to(device)
        gen = torch.Generator(device=device).manual_seed(0)
        sums, count = {}, 0
        for real in real_all.split(args.batch_size):
            batch = real.shape[0]
            donor = torch.roll(torch.arange(batch, device=device), 1)
            for block in args.blocks:
                start = prompt + block * size
                fpos = torch.arange(start, start + front, device=device)
                bpos = torch.arange(start + front, start + size, device=device)
                with autocast():
                    own, _, _ = rollout_a1(model, visible, clock, c, real, block, 0, 1, gen,
                                           top_p=args.top_p, front=front)
                for name, score in judges.items():
                    add = score(own, block) - score(real, block)
                    sums[f"A1 excess | {name}"] = sums.get(f"A1 excess | {name}", 0) + add.sum(0)
                same = (own[:, fpos] == real[:, fpos]).float().sum(0)
                sums["A1 same-as-real"] = sums.get("A1 same-as-real", 0) + same
                lpos = torch.arange(start - size, start, device=device)        # 上一块（左缝那一侧）
                for prefix, ids in (("real", real), ("own", own)):
                    with torch.inference_mode(), autocast():
                        base = policy_log_probs(model, ids, visible, fpos)
                    for side, pos in (("back", bpos), ("left", lpos)):
                        if not len(pos):                                 # 整块重写时没有"本块后半段"
                            continue
                        swapped = ids.clone()
                        swapped[:, pos] = real[donor][:, pos]
                        with torch.inference_mode(), autocast():
                            other = policy_log_probs(model, swapped, visible, fpos)
                        kl = (base.exp() * (base - other)).sum(-1).sum(0)
                        sums[f"{prefix} | {side}"] = sums.get(f"{prefix} | {side}", 0) + kl
                    ent = -(base.exp() * base).sum(-1).sum(0)
                    sums[f"{prefix} | entropy"] = sums.get(f"{prefix} | entropy", 0) + ent
                count += batch
        result = {k: (v / count).tolist() for k, v in sums.items()}
        results[str(run)] = result
        print(f"== {run}")
        for key in sorted(result):
            fmt = "{:5.0%}" if "same" in key else ("{:+5.2f}" if "excess" in key else "{:5.2f}")
            print(f"{key:44} " + " ".join(fmt.format(x) for x in result[key]))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")


def calibrate_or_train(args):
    device = torch.device(args.device)
    autocast = precision_context(device, "bf16")
    model, visible, c = load(args.run, device)
    clock, front, jump = layout(c)
    clock = clock.to(device)
    prompt, size = c["prompt"], c["block_size"]
    if args.front:
        front = args.front
    if args.window:
        window = list(range(args.window[0], args.window[1] + 1))
    elif c.get("segment", 1) > 1:
        window = [s for s in range(jump - 2, jump + 2)]      # 按段倒序：右缝两侧 slot 6..9
    else:
        window = list(range(0, min(front + 2, size)))        # 逐词倒序：左缝在 slot 0；整段重写 + 右边两个词，成本无处可挪
                                                             # （整块重写时就是整块 slot 0..L−1）
    score = scorer(args.reward, device, autocast, c)
    length = prompt + c["blocks"] * size
    data = Path(c["data"])
    train = Windows(data / "train.bin", length)
    rng = random.Random(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    torch.manual_seed(args.seed)

    def step_rollout(real, block, keep):
        with autocast():
            ids, positions, _ = rollout_a1(model, visible, clock, c, real, block, keep, args.draws,
                                           generator, front=front)
        nll, nll_real = score(ids, block), score(real, block).repeat_interleave(args.draws, 0)
        delta = (nll[:, window] - nll_real[:, window]).mean(-1)
        completion = (nll - nll_real)[:, positions - prompt - block * size].mean(-1)
        return ids, positions, delta, completion

    if args.command == "calibrate":
        model.eval()
        deltas = {k: [] for k in args.keep}
        for _ in range(args.batches):
            real = train.batch(train.random_starts(rng, args.contexts)).to(device)
            block = rng.choice(args.blocks)
            for keep in args.keep:
                deltas[keep].append(step_rollout(real, block, keep)[2].cpu())
        thresholds = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
        print("k   delta quantiles 10/25/50/75/90       success at delta=" +
              " ".join(f"{d:<5g}" for d in thresholds))
        for keep, values in deltas.items():
            v = torch.cat(values)
            q = torch.quantile(v, torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9]))
            print(f"{keep}   " + " ".join(f"{x:+5.2f}" for x in q.tolist()) + "        "
                  + " ".join(f"{(v < d).float().mean().item():5.0%}" for d in thresholds))
        return

    if args.delta is None:
        raise ValueError("train 需要 --delta（先用 calibrate 选）")
    keeps = "" if args.keep == [0, 1, 2, 3, 4, 5] else "-k" + "".join(map(str, args.keep))
    keeps += f"-w{window[0]}-{window[-1]}" if args.window else ""
    keeps += f"-f{front}" if args.front else ""
    keeps += f"-g{args.guard:g}" if args.guard is not None else ""
    adaptive = f"-q{args.delta_quantile:g}" if args.delta_quantile > 0 else ""
    reward_model = None
    if args.reward_model:
        from stage3.two_stream.rlaif import load_reward_model   # 避免循环导入
        reward_model, rm_visible = load_reward_model(args.reward_model, device)
    critic = None
    if args.value:
        # 逐词信用分配：语义价值函数 V(s_p) ≈ 写完后的成本（第 32 节），随策略在线更新
        from stage3.two_stream.value import load_value      # 避免循环导入
        critic, _, _ = load_value(args.value, device)
        critic.train()
        critic_opt = torch.optim.AdamW(critic.parameters(), lr=args.value_lr, betas=(0.9, 0.95),
                                       weight_decay=0.1)
        keeps += f"-critic{args.gae:g}"
    kind = "rlaif" if reward_model is not None else f"rlvr{keeps}-d{args.delta:g}{adaptive}"
    kind += (f"-rep{args.rep_penalty:g}" if args.rep_penalty > 0 else "") + args.tag
    out = args.out or Path("runs/schedule-mask-rl") / (
        f"{args.run.name}-{kind}-kl{args.kl_base:g}-a{args.anchor:g}-s{args.seed}")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"必须使用新的实验目录：{out}")
    out.mkdir(parents=True, exist_ok=True)
    model.train()
    base = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                                  weight_decay=0.1, fused=device.type == "cuda")
    targets = torch.arange(prompt, length, device=device)
    config = c | {"rlvr": vars(args) | {"run": str(args.run), "reward": str(args.reward),
                                        "out": str(out), "window": window}}
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
    sums = {}
    history = []          # 最近 --delta-history 步的 Δ，用于自适应 δ
    threshold = args.delta
    with GracefulStop() as stop:
        for step in range(1, args.steps + 1):
            begin = time.perf_counter()
            block, keep = rng.choice(args.blocks), rng.choice(args.keep)
            real = train.batch(train.random_starts(rng, args.contexts)).to(device)
            ids, positions, delta, completion = step_rollout(real, block, keep)
            if args.delta_quantile > 0 and len(history) == args.delta_history:
                # 自适应 δ：最近若干步 Δ 的分位数。模型变好，门槛跟着收紧，一直朝"接合处与真实文本一样自然"推。
                threshold = float(torch.quantile(torch.cat(history), args.delta_quantile))
            reward = (delta < threshold).float()
            if args.guard is not None:
                # 护栏：判定窗口只盯接缝时，整段重写部分的平均多余 NLL 也不能超过 guard，防止把成本挪进片段内部
                reward = reward * (completion < args.guard).float()
            rm_score = torch.zeros(())
            if reward_model is not None:
                # RLAIF：奖励 = 奖励模型（模仿 Haiku 打分）给重写部分和接缝的分数，覆盖整段，没有可躲的窗口。
                with torch.no_grad(), autocast():
                    reward = reward_model(ids, rm_visible,
                                          torch.full((len(ids),), block, device=device)).float()
                rm_score = reward.mean()
            start = prompt + block * size
            repeats = near_repeats(ids, torch.arange(start, start + front, device=device))
            if args.rep_penalty > 0:
                reward = reward - args.rep_penalty * repeats
            if args.delta_quantile > 0:
                history = (history + [delta.detach().cpu()])[-args.delta_history:]
            value_mse = torch.zeros(())
            if critic is not None:
                # 成本 = 窗口内多余 NLL（连续）+ 护栏超出部分；优势按书写顺序做 GAE：A_t = Σ λ^k (V_{t+k} − V_{t+k+1})，
                # V_T = 实际成本。成本越低越好，所以"让预测成本下降"的那一步得正优势。
                cost = delta.clamp(-3.0, 8.0)
                if args.guard is not None:
                    cost = cost + (completion - args.guard).clamp(min=0)
                with autocast():
                    values = critic(ids, visible, positions).float()           # [batch, T]，positions 已按书写顺序
                value_mse = F.mse_loss(values, cost[:, None].expand_as(values))
                critic_opt.zero_grad(set_to_none=True)
                value_mse.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                critic_opt.step()
                v = values.detach()
                steps_drop = v - torch.cat((v[:, 1:], cost[:, None]), 1)
                advantage = torch.zeros_like(v)
                running = torch.zeros_like(cost)
                for i in range(v.shape[1] - 1, -1, -1):
                    running = steps_drop[:, i] + args.gae * running
                    advantage[:, i] = running
                advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-6)
                reward = -cost                                                      # 记录用
            else:
                grouped = reward.view(args.contexts, args.draws)
                advantage = (grouped - grouped.mean(1, keepdim=True)).flatten()
                advantage = advantage / (advantage.std() + 1e-6)
            anchor_ids = train.batch(train.random_starts(rng, args.anchor_batch)).to(device)
            with autocast():
                log_probs = policy_log_probs(model, ids, visible, positions)
                logp = log_probs.gather(-1, ids[:, positions][..., None])[..., 0]
                with torch.no_grad():
                    base_log_probs = policy_log_probs(base, ids, visible, positions)
                kl_base = (log_probs.exp() * (log_probs - base_log_probs)).sum(-1).mean()
                weights = advantage if advantage.dim() == 2 else advantage[:, None]
                policy_loss = -(weights * logp).mean() + args.kl_base * kl_base
                anchor = F.cross_entropy(model(anchor_ids, visible, targets).float().flatten(0, 1),
                                         anchor_ids[:, targets].flatten())
                loss = policy_loss + args.anchor * anchor
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            lr = args.lr * min(1.0, step / args.warmup) * (
                0.5 * (1 + math.cos(math.pi * step / args.steps)) if step > args.warmup else 1.0)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            for key, value in (("success", reward.mean()), ("delta", delta.mean()),
                               ("completion_excess", completion.mean()), ("kl_base", kl_base),
                               ("anchor_ce", anchor), (f"success_k{keep}", reward.mean()),
                               ("threshold", torch.tensor(threshold)), ("rm_score", rm_score),
                               ("near_repeats", repeats.mean()), ("value_mse", value_mse),
                               ("connected", (delta < args.delta).float().mean()),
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
    model.eval()
    torch.save({"config": json.loads(json.dumps(config, default=str)), "model": model.state_dict()},
               out / "model.pt")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    pp = sub.add_parser("probe")
    pp.add_argument("--runs", type=Path, nargs="+", required=True)
    pp.add_argument("--judges", nargs="+", default=["runs/schedule-mask/causal-s43",
                                                     "runs/schedule-mask-wide-1m/causal-s42"])
    pp.add_argument("--blocks", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    pp.add_argument("--data", type=Path, default=Path("data/prepared"))
    pp.add_argument("--windows", type=int, default=512)
    pp.add_argument("--batch-size", type=int, default=128)
    pp.add_argument("--seed", type=int, default=11)
    pp.add_argument("--out", type=Path)
    pp.add_argument("--top-p", type=float, default=1.0, help="A1 重写时的 nucleus 截断（1 = 不截断）")
    pp.add_argument("--front", type=int, help="重写本块最后写的这么多个槽（slot 0 起）；默认 L/2，"
                    "取 L 即整块重写（逐词倒序从 slot L−1 写起，转向距离 L）")
    pp.add_argument("--device", default="cuda")
    for name in ("calibrate", "train"):
        q = sub.add_parser(name)
        q.add_argument("--run", type=Path, required=True)
        q.add_argument("--reward", type=Path, default=Path("runs/schedule-mask/causal-s42"))
        q.add_argument("--blocks", type=int, nargs="+", default=[2, 3, 4, 5, 6])
        q.add_argument("--keep", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
        q.add_argument("--contexts", type=int, default=8)
        q.add_argument("--draws", type=int, default=8)
        q.add_argument("--seed", type=int, default=7)
        q.add_argument("--window", type=int, nargs=2, metavar=("FIRST", "LAST"),
                       help="判定窗口（本块的槽号，含两端）；默认按段倒序 slot L−g−2..L−g+1，逐词倒序 slot 0..L/2+1")
        q.add_argument("--front", type=int,
                       help="重写本块最后写的这么多个槽；默认 L/2（A1），取 L 即整块重写，奖励取决于先写的词有没有为左缝留余地")
        q.add_argument("--device", default="cuda")
    qc = sub.choices["calibrate"]
    qc.add_argument("--batches", type=int, default=16)
    qt = sub.choices["train"]
    qt.add_argument("--delta", type=float, help="Δ < δ 算接上；自适应时作为起始门槛")
    qt.add_argument("--guard", type=float,
                    help="另加一个条件：整段重写部分的平均多余 NLL < guard 才给奖励（配合只盯接缝的 --window）")
    qt.add_argument("--value", type=Path,
                    help="价值函数目录（stage3.two_stream.value fit 的输出）；给出时用逐词 GAE 优势代替 GRPO 组基线")
    qt.add_argument("--gae", type=float, default=0.9, help="GAE 的 λ（1 = 蒙特卡洛减状态基线，0 = 单步 TD）")
    qt.add_argument("--value-lr", type=float, default=1e-4)
    qt.add_argument("--delta-quantile", type=float, default=0.0,
                    help=">0：δ 取最近 --delta-history 步所有样本 Δ 的这个分位数（自适应，一直往压平推）")
    qt.add_argument("--delta-history", type=int, default=25)
    qt.add_argument("--rep-penalty", type=float, default=0.0,
                    help="每个近距离重复（见 near_repeats）从奖励里扣掉的量")
    qt.add_argument("--tag", default="", help="加在输出目录名里的附加标记")
    qt.add_argument("--reward-model", type=Path,
                    help="给出时改用奖励模型（stage3.two_stream.rlaif train-rm）的分数作奖励（RLAIF）")
    qt.add_argument("--steps", type=int, default=2000)
    qt.add_argument("--kl-base", type=float, default=0.1)
    qt.add_argument("--anchor", type=float, default=1.0)
    qt.add_argument("--anchor-batch", type=int, default=32)
    qt.add_argument("--lr", type=float, default=1e-4)
    qt.add_argument("--warmup", type=int, default=20)
    qt.add_argument("--log-every", type=int, default=25)
    qt.add_argument("--out", type=Path)
    args = p.parse_args()
    probe(args) if args.command == "probe" else calibrate_or_train(args)


if __name__ == "__main__":
    main()
