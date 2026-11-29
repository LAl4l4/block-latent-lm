"""语义价值函数：给逐词倒序的整块重写做逐词信用分配（第 32 节）。

RLVR 的 GRPO 给整段 16 个词同一个优势（第 31 节），真正决定"有没有为左缝留余地"的只是其中几步，信号太稀。
这里训练 V(左文, 本块已写部分) ≈ 写完后左缝的多余 NLL Δ，用来把最终奖励拆到每一步上。

V 必须读得懂语义，所以它就是一个双流 Transformer（从策略模型复制初始化），在查询流上接一个标量头：
本块第 p 个槽的查询向量只看得到调度允许的词（左文 + 本块已写的 slot p+1..15），正好是"写 slot p 之前"的状态 s_p。
每条 rollout 写完后的 Δ 是它所有 16 个中间状态的回归目标（蒙特卡洛，CD-FUDGE 式）。

子命令：
  branch 不靠价值函数：从同一中间状态分叉采样，直接估计 E[Δ | s_p]，给出任何价值函数的组内 R² 上限
  fit   在策略的 rollout 上在线训练 V，定期在留出的 dev rollout 上报告每个状态 s_p 的预测力：
        整体相关，以及同一上下文内（去掉组均值后）的相关和可解释方差 R²。
        同组内的部分才是 GRPO 组基线之外、逐词信用分配能多用上的信息。

用法（在仓库根目录）：
  python -m stage3.two_stream.value fit --run runs/schedule-mask-1m/reverse8-ep1-s42
"""

import argparse
import json
import math
from pathlib import Path
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.data import Windows
from common.training import append_record, precision_context
from stage2.mask.sample_eval import load
from stage3.two_stream.rlvr import layout, rollout_a1, scorer


class Value(nn.Module):
    """双流 Transformer 主体 + 查询流上的标量头。forward 返回各 targets 位置上的 V，[batch, len]。"""

    def __init__(self, body):
        super().__init__()
        self.body = body
        dim = body.query.shape[0]
        self.head = nn.Linear(dim, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, ids, visible, targets):
        b = self.body
        n = ids.shape[1]
        positions = torch.arange(n, device=ids.device)
        content = b.token(ids) + b.position(positions)
        query = (b.query + b.position(targets)).expand(ids.shape[0], -1, -1)
        content_mask = visible | torch.eye(n, dtype=torch.bool, device=ids.device)
        mask = torch.cat((content_mask, visible[targets]), 0)
        for layer in b.layers:
            content, query = layer(content, query, mask)
        return self.head(b.norm(query))[..., 0]


def load_value(path, device):
    saved = torch.load(path / "value.pt", map_location="cpu", weights_only=False)
    body, visible, c = load(Path(saved["policy"]), device)
    value = Value(body)
    value.load_state_dict(saved["value"])
    return value.to(device).eval(), visible, c


def make_rollouts(policy, visible, clock, c, real, block, draws, generator, score, window, autocast,
                  front, top_p=1.0):
    """整块重写的 rollout 和目标 Δ（窗口内多余 NLL 的平均），返回 (ids, 本块各槽位置, Δ)。"""
    prompt, size = c["prompt"], c["block_size"]
    with torch.no_grad(), autocast():
        ids, _, _ = rollout_a1(policy, visible, clock, c, real, block, 0, draws, generator,
                               top_p=top_p, front=front)
    nll, nll_real = score(ids, block), score(real, block).repeat_interleave(draws, 0)
    delta = (nll[:, window] - nll_real[:, window]).mean(-1)
    start = prompt + block * size
    return ids, torch.arange(start, start + front, device=ids.device), delta


def report(value, visible, dev_sets, autocast, draws, clip):
    """每个状态 s_p（写 slot p 之前）的预测力。dev_sets: [(ids, positions, Δ)]。"""
    preds, targets = [], []
    with torch.inference_mode(), autocast():
        for ids, positions, delta in dev_sets:
            preds.append(value(ids, visible, positions).float())
            targets.append(delta.clamp(*clip))
    v, d = torch.cat(preds), torch.cat(targets)                        # [rollouts, slots], [rollouts]
    groups = v.shape[0] // draws
    vg, dg = v.view(groups, draws, -1), d.view(groups, draws)
    v_in = (vg - vg.mean(1, keepdim=True)).flatten(0, 1)
    d_in = (dg - dg.mean(1, keepdim=True)).flatten()
    out = {}
    for slot in range(v.shape[1]):
        x, xi = v[:, slot], v_in[:, slot]
        out[slot] = {
            "corr": float(torch.corrcoef(torch.stack((x, d)))[0, 1]),
            "corr_within": float(torch.corrcoef(torch.stack((xi, d_in)))[0, 1]),
            "r2_within": float(1 - ((d_in - xi) ** 2).mean() / d_in.pow(2).mean()),
        }
    return out, float(d.var()), float(d_in.pow(2).mean())


def fit(args):
    device = torch.device(args.device)
    autocast = precision_context(device, "bf16")
    policy, visible, c = load(args.run, device)
    policy.requires_grad_(False)
    body, _, _ = load(args.run, device)
    value = Value(body).to(device).train()
    clock, _, _ = layout(c)
    clock = clock.to(device)
    prompt, size = c["prompt"], c["block_size"]
    front = size
    window = list(range(args.window[0], args.window[1] + 1))
    score = scorer(args.reward, device, autocast, c)
    length = prompt + c["blocks"] * size
    data = Path(c["data"])
    train = Windows(data / "train.bin", length)
    dev = Windows(data / "dev.bin", length)
    rng = random.Random(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    torch.manual_seed(args.seed)
    out = args.out or Path("runs/schedule-mask-value") / (
        f"{args.run.name}-w{window[0]}-{window[-1]}-s{args.seed}")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"必须使用新的实验目录：{out}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args) | {"window": window}, indent=2, default=str),
                                     encoding="utf-8")

    dev_rng = random.Random(args.seed + 1)
    dev_sets = []
    for _ in range(args.dev_batches):
        real = dev.batch(dev.random_starts(dev_rng, args.contexts)).to(device)
        dev_sets.append(make_rollouts(policy, visible, clock, c, real, dev_rng.choice(args.blocks),
                                      args.draws, generator, score, window, autocast, front))

    optimizer = torch.optim.AdamW(value.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    clip = (args.clip_low, args.clip_high)
    mean = torch.cat([d for _, _, d in dev_sets]).clamp(*clip).mean()
    nn.init.constant_(value.head.bias, float(mean))                    # 从均值起步
    losses = []
    for step in range(1, args.steps + 1):
        begin = time.perf_counter()
        real = train.batch(train.random_starts(rng, args.contexts)).to(device)
        ids, positions, delta = make_rollouts(policy, visible, clock, c, real, rng.choice(args.blocks),
                                              args.draws, generator, score, window, autocast, front)
        with autocast():
            pred = value(ids, visible, positions).float()
        loss = F.mse_loss(pred, delta.clamp(*clip)[:, None].expand_as(pred))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(value.parameters(), 1.0)
        lr = args.lr * min(1.0, step / args.warmup) * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.step()
        losses.append(float(loss.detach()))
        if step % args.eval_every == 0 or step == args.steps:
            value.eval()
            per_slot, var, var_in = report(value, visible, dev_sets, autocast, args.draws, clip)
            value.train()
            record = {"step": step, "train_mse": sum(losses) / len(losses), "dev_var": var,
                      "dev_var_within": var_in, "seconds": time.perf_counter() - begin,
                      "slots": per_slot}
            losses = []
            append_record(out / "metrics.jsonl", record)
            print(f"step {step}  train mse {record['train_mse']:.3f}  dev var {var:.3f} "
                  f"(within-context {var_in:.3f})", flush=True)
            for name in ("corr", "corr_within", "r2_within"):
                print(f"  {name:12} slot 15→0: " + " ".join(
                    f"{per_slot[s][name]:+.2f}" for s in range(size - 1, -1, -1)), flush=True)
    torch.save({"policy": str(args.run), "window": window, "value": value.state_dict()}, out / "value.pt")


@torch.no_grad()
def branch(args):
    """不靠价值函数：从同一个中间状态分叉采样，直接估计 E[Δ | s_p]，看早写的词决定了多少左缝。

    每个上下文先整块写 trunks 条主干；对每个分叉点 p，保留主干上已写的 slot p+1..15，从 slot p 起重写
    branches 条。同一上下文内，E[Δ | s_p] 在主干之间的方差（扣掉有限分叉数的噪声）占 Δ 组内方差的比例，
    就是任何价值函数在 s_p 上能达到的组内 R² 上限。
    """
    device = torch.device(args.device)
    autocast = precision_context(device, "bf16")
    results = {}
    for run in args.runs:
        policy, visible, c = load(run, device)
        clock = layout(c)[0].to(device)
        prompt, size = c["prompt"], c["block_size"]
        window = list(range(args.window[0], args.window[1] + 1))
        score = scorer(args.reward, device, autocast, c)
        dev = Windows(Path(c["data"]) / "dev.bin", prompt + c["blocks"] * size)
        rng = random.Random(args.seed)
        generator = torch.Generator(device=device).manual_seed(args.seed)
        sums = {p: {"between": 0.0, "noise": 0.0} for p in args.points}
        total_within, groups = 0.0, 0
        for _ in range(args.batches):
            real = dev.batch(dev.random_starts(rng, args.contexts)).to(device)
            block = rng.choice(args.blocks)
            n, t, m = args.contexts, args.trunks, args.branches
            trunks, _, delta = make_rollouts(policy, visible, clock, c, real, block, t, generator, score,
                                             window, autocast, size, args.top_p)
            d = delta.clamp(*args.clip).view(n, t)
            total_within += float(((d - d.mean(1, keepdim=True)) ** 2).sum() / (t - 1))
            groups += n
            nll_real = score(real, block)
            for p in args.points:
                with autocast():
                    ids, _, _ = rollout_a1(policy, visible, clock, c, trunks, block, 0, m, generator,
                                           top_p=args.top_p, front=p + 1)
                nll = score(ids, block)
                ref = nll_real.repeat_interleave(t * m, 0)
                db = (nll[:, window] - ref[:, window]).mean(-1).clamp(*args.clip).view(n, t, m)
                means = db.mean(2)                                                    # E[Δ | s_p] 的估计
                noise = db.var(2).mean(1) / m                                         # 均值的抽样噪声
                between = ((means - means.mean(1, keepdim=True)) ** 2).sum(1) / (t - 1)
                sums[p]["between"] += float(between.sum())
                sums[p]["noise"] += float(noise.sum())
        var_within = total_within / groups
        rows = {}
        for p in args.points:
            between, noise = sums[p]["between"] / groups, sums[p]["noise"] / groups
            rows[p] = {"var_between_trunks": between, "noise": noise,
                       "r2_ceiling": (between - noise) / var_within}
        results[str(run)] = {"var_within": var_within, "points": rows}
        print(f"== {run}  (Δ = slot {window[0]}..{window[-1]}，top-p {args.top_p}，组内方差 {var_within:.3f})")
        print("  分叉点 p（写 slot p 之前）:  " + "  ".join(f"{p:>6}" for p in args.points))
        print("  E[Δ|s_p] 组内方差占比上限:  " + "  ".join(f"{rows[p]['r2_ceiling']:6.1%}" for p in args.points))
        del policy
        torch.cuda.empty_cache()
    if args.out:
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("branch")
    b.add_argument("--runs", type=Path, nargs="+", required=True)
    b.add_argument("--reward", type=Path, default=Path("runs/schedule-mask/causal-s42"))
    b.add_argument("--window", type=int, nargs=2, default=[0, 3], metavar=("FIRST", "LAST"))
    b.add_argument("--points", type=int, nargs="+", default=[12, 8, 6, 4, 3, 2, 1, 0])
    b.add_argument("--blocks", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    b.add_argument("--contexts", type=int, default=8)
    b.add_argument("--trunks", type=int, default=8)
    b.add_argument("--branches", type=int, default=8)
    b.add_argument("--batches", type=int, default=8)
    b.add_argument("--top-p", type=float, default=1.0)
    b.add_argument("--clip", type=float, nargs=2, default=[-3.0, 8.0])
    b.add_argument("--seed", type=int, default=11)
    b.add_argument("--out", type=Path)
    b.add_argument("--device", default="cuda")
    q = sub.add_parser("fit")
    q.add_argument("--run", type=Path, required=True, help="策略（也用来初始化 V）")
    q.add_argument("--reward", type=Path, default=Path("runs/schedule-mask/causal-s42"))
    q.add_argument("--window", type=int, nargs=2, default=[0, 3], metavar=("FIRST", "LAST"))
    q.add_argument("--blocks", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    q.add_argument("--contexts", type=int, default=8)
    q.add_argument("--draws", type=int, default=8)
    q.add_argument("--steps", type=int, default=1500)
    q.add_argument("--lr", type=float, default=1e-4)
    q.add_argument("--warmup", type=int, default=50)
    q.add_argument("--clip-low", type=float, default=-3.0)
    q.add_argument("--clip-high", type=float, default=8.0)
    q.add_argument("--dev-batches", type=int, default=16)
    q.add_argument("--eval-every", type=int, default=250)
    q.add_argument("--seed", type=int, default=7)
    q.add_argument("--out", type=Path)
    q.add_argument("--device", default="cuda")
    args = p.parse_args()
    branch(args) if args.command == "branch" else fit(args)


if __name__ == "__main__":
    main()
