"""RLAIF：让大模型（Haiku）判断重写的前半段是否通顺、不重复、讲得通、和两边接得上，再用它的分数训练
一个小奖励模型，最后拿奖励模型做 RL（结果文档第 20、21 节）。

为什么要奖励模型：RL 需要给十几万个样本打分，训练循环里没法直接调用大模型；打分交给不带上下文的
Haiku 子代理离线完成（每批几百条），奖励模型学会模仿它的分数，RL 时在本地给分。

子命令：
  make      A1 设置（阶段 2 模型只重写第 b 块前半段 slot 0..7，其余为真实文本）。每条上下文出
            "真实" + 若干个模型版本，解码成文本、重写部分用 ⟦ ⟧ 标出；同一上下文的各版本放在同一个
            文件里、文件内打乱。写出 items_XX.jsonl（给 Haiku，只有 id 和文本）、data.pt（词 id、块号、
            上下文、来源）和 meta.json。
  merge     读回各 scores_XX.jsonl，合成 labels.json，报告覆盖率和按来源的平均分。
  train-rm  奖励模型：用 causal 评委（默认 s42）的权重初始化，取第 b 块 slot 0..11（重写部分和后面的
            接缝）上的隐状态平均池化，加上这些位置的平均 NLL，经一个小 MLP 输出分数（Haiku 分数 / 10）。
            损失 = MSE + 同一上下文内的成对排序损失。按上下文留出验证集，保存验证集上与 Haiku 一致性
            最好的那一步。

用法（在仓库根目录）：
  python -m stage3.two_stream.rlaif make --runs <阶段 2 运行目录...> --out runs/llm-judge/label
  python -m stage3.two_stream.rlaif merge --dir runs/llm-judge/label
  python -m stage3.two_stream.rlaif train-rm --dir runs/llm-judge/label
"""


import argparse
import json
from pathlib import Path
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from common.data import Windows
from common.training import precision_context
from stage2.mask.sample_eval import load
from stage3.two_stream.rlvr import layout, rollout_a1, scorer

SPAN = 12   # 重写的 8 个词 + 后面 4 个词的接缝


class RewardModel(nn.Module):
    """causal 评委 + 打分头。输入整段词 id 和块号，输出第 b 块重写部分的分数（约 0..1）。"""

    def __init__(self, lm, prompt, block_size):
        super().__init__()
        self.lm, self.prompt, self.block_size = lm, prompt, block_size
        dim = lm.token.embedding_dim
        self.head = nn.Sequential(nn.Linear(dim + 2, dim), nn.GELU(), nn.Linear(dim, 1))

    def forward(self, ids, visible, blocks):
        lm = self.lm
        n = ids.shape[1]
        positions = torch.arange(n, device=ids.device)
        targets = torch.arange(self.prompt, n, device=ids.device)
        content = lm.token(ids) + lm.position(positions)
        query = (lm.query + lm.position(targets)).expand(ids.shape[0], -1, -1)
        content_mask = visible | torch.eye(n, dtype=torch.bool, device=ids.device)
        mask = torch.cat((content_mask, visible[targets]), 0)
        for layer in lm.layers:
            content, query = layer(content, query, mask)
        hidden = lm.norm(query)                                            # [B, N − prompt, dim]
        nll = F.cross_entropy(lm.output(hidden).float().transpose(1, 2), ids[:, targets],
                              reduction="none")                            # [B, N − prompt]
        index = blocks[:, None] * self.block_size + torch.arange(SPAN, device=ids.device)
        h = hidden.gather(1, index[..., None].expand(-1, -1, hidden.shape[-1])).float().mean(1)
        span_nll = nll.gather(1, index)
        extra = torch.stack((span_nll[:, :8].mean(1), span_nll[:, 8:].mean(1)), 1) / 5
        return self.head(torch.cat((h, extra), 1)).squeeze(1)


def load_reward_model(path, device):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    lm, visible, c = load(Path(blob["judge"]), device)
    rm = RewardModel(lm, c["prompt"], c["block_size"]).to(device)
    rm.load_state_dict(blob["model"])
    return rm.eval().requires_grad_(False), visible


def make(args):
    device = torch.device(args.device)
    autocast = precision_context(device, "bf16")
    tokenizer = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    models = [(str(run), *load(run, device)) for run in args.runs]
    c = models[0][3]
    clock, front, jump = layout(c)
    clock = clock.to(device)
    prompt, size = c["prompt"], c["block_size"]
    length = prompt + c["blocks"] * size
    s42 = scorer(args.reward, device, autocast, c)
    rng = random.Random(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    windows = Windows(args.data / f"{args.split}.bin", length)
    real = windows.batch(windows.random_starts(rng, args.contexts)).to(device)
    blocks = [rng.choice(args.blocks) for _ in range(args.contexts)]
    versions = args.versions or len(models)
    plan = {i: rng.sample(range(len(models)), versions) for i in range(args.contexts)}
    window = list(range(jump - 2, jump + 2))
    rows, meta = [], []
    for i in range(args.contexts):
        rows.append(real[i]); meta.append({"source": "real", "context": i, "block": blocks[i]})
    for m, (name, model, visible, cm) in enumerate(models):
        # 每个模型按自己的调度写（错开步长可以不同，例如 reverse16g8）；前半段长度必须一样
        clock_m, front_m, _ = layout(cm)
        if front_m != front or cm["prompt"] != prompt or cm["block_size"] != size:
            raise ValueError(f"{name} 的布局与第一个模型不同")
        clock_m = clock_m.to(device)
        for b in sorted(set(blocks)):
            chosen = [i for i in range(args.contexts) if m in plan[i] and blocks[i] == b]
            if not chosen:
                continue
            with autocast():
                ids, _, _ = rollout_a1(model, visible, clock_m, cm, real[chosen], b, 0, 1, gen)
            for j, i in enumerate(chosen):
                rows.append(ids[j]); meta.append({"source": name, "context": i, "block": b})
    ids = torch.stack(rows)
    for start in range(0, len(ids), 256):
        part = ids[start : start + 256]
        for j in range(len(part)):
            b = meta[start + j]["block"]
            i = meta[start + j]["context"]
            d = s42(part[j : j + 1], b) - s42(real[i : i + 1], b)
            meta[start + j]["delta_s42"] = float(d[0, window].mean())
    args.out.mkdir(parents=True, exist_ok=True)
    by_file = {}
    contexts = list(range(args.contexts))
    rng.shuffle(contexts)
    file_of = {ctx: k // args.contexts_per_file for k, ctx in enumerate(contexts)}
    for row, m in enumerate(meta):
        m["id"] = f"{row:05d}"
        start = prompt + m["block"] * size
        t = ids[row].tolist()
        text = (tokenizer.decode(t[:start]) + "⟦" + tokenizer.decode(t[start : start + front]) + "⟧"
                + tokenizer.decode(t[start + front :]))
        by_file.setdefault(file_of[m["context"]], []).append({"id": m["id"], "text": text})
    for k, items in sorted(by_file.items()):
        rng.shuffle(items)
        with open(args.out / f"items_{k:02d}.jsonl", "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    torch.save({"ids": ids.cpu(), "meta": meta, "config": {"split": args.split, "seed": args.seed,
                                                           "runs": [str(r) for r in args.runs]}},
               args.out / "data.pt")
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"{len(meta)} items in {len(by_file)} files -> {args.out}")


def merge(args):
    meta = json.loads((args.dir / "meta.json").read_text(encoding="utf-8"))
    labels = {}
    for path in sorted(args.dir.glob("scores_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                labels[str(row["id"]).zfill(5)] = float(row["score"])
    (args.dir / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    known = {m["id"] for m in meta}
    print(f"labels {len(labels)}/{len(meta)}; unknown ids {len(set(labels) - known)}")
    by = {}
    for m in meta:
        if m["id"] in labels:
            by.setdefault(m["source"], []).append(labels[m["id"]])
    for source, s in sorted(by.items()):
        t = torch.tensor(s)
        print(f"{source[-50:]:50s} n={len(s):4d} score {t.mean():.2f} ± {t.std():.2f} "
              f"<=3 {(t <= 3).float().mean():.0%}")


def spearman(a, b):
    rank = lambda x: x.argsort().argsort().float()
    return float(torch.corrcoef(torch.stack([rank(a), rank(b)]))[0, 1])


def train_rm(args):
    device = torch.device(args.device)
    autocast = precision_context(device, "bf16")
    parts = {"ids": [], "blocks": [], "score": [], "context": [], "real": []}
    for n, directory in enumerate(args.dirs):
        blob = torch.load(directory / "data.pt", weights_only=False)
        labels = json.loads((directory / "labels.json").read_text(encoding="utf-8"))
        meta = blob["meta"]
        keep = [k for k, m in enumerate(meta) if m["id"] in labels]
        parts["ids"].append(blob["ids"][keep])
        parts["blocks"].append(torch.tensor([meta[k]["block"] for k in keep]))
        parts["score"].append(torch.tensor([labels[meta[k]["id"]] / 10 for k in keep]))
        # 不同标注目录的上下文编号互不相干，加偏移区分
        parts["context"].append(torch.tensor([meta[k]["context"] + 100000 * n for k in keep]))
        parts["real"].append(torch.tensor([meta[k]["source"] == "real" for k in keep]))
    ids, blocks, score, context, real = (torch.cat(parts[k]) for k in
                                         ("ids", "blocks", "score", "context", "real"))
    out = args.out or args.dirs[-1] / "reward_model.pt"
    rng = random.Random(args.seed)
    contexts = sorted(set(context.tolist()))
    rng.shuffle(contexts)
    val_ctx = set(contexts[: int(len(contexts) * args.val_fraction)])
    is_val = torch.tensor([c in val_ctx for c in context.tolist()])
    train_ctx = [c for c in contexts if c not in val_ctx]
    lm, visible, c = load(args.judge, device)
    rm = RewardModel(lm, c["prompt"], c["block_size"]).to(device).train()
    optimizer = torch.optim.AdamW([{"params": rm.lm.parameters(), "lr": args.lr},
                                   {"params": rm.head.parameters(), "lr": args.lr * 10}],
                                  weight_decay=0.1)
    torch.manual_seed(args.seed)

    def predict(index):
        out = []
        rm.eval()
        with torch.no_grad(), autocast():
            for rows in index.split(64):
                out.append(rm(ids[rows].to(device), visible, blocks[rows].to(device)).float().cpu())
        rm.train()
        return torch.cat(out)

    def report(step):
        val = is_val.nonzero().flatten()
        pred = predict(val)
        gen = ~real[val]
        pairs = correct = 0
        for ctx in val_ctx:
            m = (context[val] == ctx)
            s, p = score[val][m], pred[m]
            for a in range(len(s)):
                for b in range(a + 1, len(s)):
                    if abs(s[a] - s[b]) >= 0.2:
                        pairs += 1
                        correct += int((s[a] > s[b]) == (p[a] > p[b]))
        return {"step": step, "val_spearman_all": spearman(pred, score[val]),
                "val_spearman_generated": spearman(pred[gen], score[val][gen]),
                "val_pair_accuracy": correct / max(1, pairs), "val_pairs": pairs,
                "val_mse": float(((pred - score[val]) ** 2).mean())}

    best, history = None, []
    for step in range(1, args.steps + 1):
        chosen = rng.sample(train_ctx, args.contexts_per_batch)
        index = torch.cat([(context == ctx).nonzero().flatten() for ctx in chosen])
        index = index[~is_val[index]]
        with autocast():
            pred = rm(ids[index].to(device), visible, blocks[index].to(device)).float()
        target = score[index].to(device)
        loss = F.mse_loss(pred, target)
        ctx = context[index].to(device)
        same = (ctx[:, None] == ctx[None, :]) & ((target[:, None] - target[None, :]) >= 0.2)
        if same.any():
            margin = pred[:, None] - pred[None, :]
            loss = loss + args.pair_weight * F.softplus(-margin[same] * 10).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rm.parameters(), 1.0)
        optimizer.step()
        if step % args.eval_every == 0 or step == args.steps:
            record = report(step) | {"loss": float(loss)}
            history.append(record)
            print(json.dumps(record), flush=True)
            if best is None or record["val_spearman_generated"] > best["val_spearman_generated"]:
                best = record
                torch.save({"model": rm.state_dict(), "judge": str(args.judge), "record": record,
                            "dirs": [str(d) for d in args.dirs]}, out)
    out.with_suffix(".json").write_text(json.dumps({"best": best, "history": history}, indent=1),
                                        encoding="utf-8")
    print("best", json.dumps(best))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    pm = sub.add_parser("make")
    pm.add_argument("--runs", type=Path, nargs="+", required=True)
    pm.add_argument("--reward", type=Path, default=Path("runs/schedule-mask/causal-s42"))
    pm.add_argument("--data", type=Path, default=Path("data/prepared"))
    pm.add_argument("--split", default="train")
    pm.add_argument("--blocks", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    pm.add_argument("--contexts", type=int, default=400)
    pm.add_argument("--versions", type=int, default=5, help="每条上下文几个模型版本；0 表示全部")
    pm.add_argument("--contexts-per-file", type=int, default=50)
    pm.add_argument("--seed", type=int, default=31)
    pm.add_argument("--out", type=Path, required=True)
    pm.add_argument("--device", default="cuda")
    pg = sub.add_parser("merge")
    pg.add_argument("--dir", type=Path, required=True)
    pt = sub.add_parser("train-rm")
    pt.add_argument("--dirs", type=Path, nargs="+", required=True, help="一个或多个已 merge 的标注目录")
    pt.add_argument("--out", type=Path, help="默认：最后一个目录下的 reward_model.pt")
    pt.add_argument("--judge", type=Path, default=Path("runs/schedule-mask/causal-s42"))
    pt.add_argument("--steps", type=int, default=1500)
    pt.add_argument("--contexts-per-batch", type=int, default=8)
    pt.add_argument("--lr", type=float, default=5e-5)
    pt.add_argument("--pair-weight", type=float, default=0.5)
    pt.add_argument("--val-fraction", type=float, default=0.15)
    pt.add_argument("--eval-every", type=int, default=100)
    pt.add_argument("--seed", type=int, default=3)
    pt.add_argument("--device", default="cuda")
    args = p.parse_args()
    {"make": make, "merge": merge, "train-rm": train_rm}[args.command](args)


if __name__ == "__main__":
    main()
