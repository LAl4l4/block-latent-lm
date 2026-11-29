"""第三方建议的两个实验（结果文档第 27 节），先小规模。

实验 1（make1）：对齐上下文的采样与续写对照。
  - 倒序模型（新底座和一个 RL 版本）× 采样方式（原采样 = 温度 1、全分布；top-p 0.9，温度不变），
    在新抽的 dev 上下文上做 A1：只重写第 b 块前半段 8 个词，其余全是真实文本。
  - 模型写前半段时，右边只看得到本块后半段这 8 个词（第 b+1 块完全不可见），所以给 Haiku 两种视图：
      visible：左文 + 片段 + 右边 8 个词，只评模型实际可见范围内的接合；
      full：左文 + 片段 + 窗口里剩下的全部真实文本，评全文一致性（含模型看不到的后文）。
  - 同规模、同训练预算的 causal 模型在同一位置续写 8 个词，视图 cont：只给左文 + 片段，
    不要求接上它没见过的真实后缀。
  - 真实片段在 visible、full、cont 三种视图下各一条，作参照。
  - 同一片段的两种视图不进同一批：visible 和模型续写为一组（文件 v_XX），full 和真实片段的 cont 为一组（f_XX）。
实验 2（make2）：语义标准的 best-of-16。新底座在前 n 个上下文上从 slot 0 采 16 条完整补全（visible 视图），
  同时记下 wide 评委在本块 16 个位置上的总 NLL，作为"按 NLL 选"的依据。
pick2：按第一次 Haiku 分数选语义最优、按 NLL 选最优，再加一条随机的，交给另一个 Haiku 子代理复核（r_XX）。
human：抽一部分 visible/cont 条目，生成给人盲评的表。
analyze：汇总三种评分。

Haiku 评分提示词见 stage3/two_stream/haiku_fill_prompt.md，分数写到同目录的 scores_<文件名>.jsonl。

用法（在仓库根目录）：
  python -m stage3.two_stream.fill_eval make1 --reverse runs/schedule-mask-1m/reverse8g8-ep1-s42 \
      runs/schedule-mask-rl/reverse8g8-ep1-s42-rlvr-d0.5-kl0.1-a0.3-s7 \
      --causal runs/schedule-mask-1m/causal-ep1-s42 --out runs/llm-judge/fill
  python -m stage3.two_stream.fill_eval make2 --dir runs/llm-judge/fill
  python -m stage3.two_stream.fill_eval pick2 --dir runs/llm-judge/fill
  python -m stage3.two_stream.fill_eval analyze --dir runs/llm-judge/fill
"""


import argparse
import json
import math
from pathlib import Path
import random
import re

import torch
from tokenizers import Tokenizer

from common.data import Windows
from common.training import precision_context
from stage2.mask.sample_eval import load
from stage2.schedules import token_clock
from stage3.two_stream.rlvr import layout, rollout_a1, scorer

SPAN = 8
FLAGS = ("seam_before", "seam_after", "grammar", "reference", "logic")


def clock_of(c):
    if c["schedule"] == "causal":
        return token_clock("causal", c["prompt"], c["blocks"], c["block_size"])[0]
    return layout(c)[0]


def run_label(run, c):
    """条件名里的模型标签：causal；rlvr（RL 版本）；g1（逐词倒序）；base（按段倒序底座）。"""
    if c["schedule"] == "causal":
        return "causal"
    if "rlvr" in Path(run).name:
        return "rlvr"
    return "g1" if c.get("segment", 1) <= 1 else "base"


def views(tokenizer, ids, start):
    t = ids.tolist()
    left = tokenizer.decode(t[:start])
    span = "⟦" + tokenizer.decode(t[start:start + SPAN]) + "⟧"
    return {"visible": left + span + tokenizer.decode(t[start + SPAN:start + 2 * SPAN]),
            "full": left + span + tokenizer.decode(t[start + SPAN:]),
            "cont": left + span}


def write_batches(out, prefix, items, rng, per_file):
    rng.shuffle(items)
    count = math.ceil(len(items) / per_file)
    size = math.ceil(len(items) / count)
    names = []
    for k in range(count):
        name = f"{prefix}_{k:02d}"
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for item in items[k * size:(k + 1) * size]:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        names.append((name, len(items[k * size:(k + 1) * size])))
    return names


def contexts(args, c, rng):
    length = c["prompt"] + c["blocks"] * c["block_size"]
    windows = Windows(args.data / f"{args.split}.bin", length)
    real = windows.batch(windows.random_starts(rng, args.contexts))
    blocks = [rng.choice(args.blocks) for _ in range(args.contexts)]
    return real, blocks


@torch.no_grad()
def sample(run, real, blocks, top_p, seed, draws, device, autocast, top_k=0):
    """在每个上下文第 b 块的前 8 个位置上采样；倒序模型 = A1 重写前半段，causal 模型 = 从块首续写。"""
    model, visible, c = load(run, device)
    clock = clock_of(c).to(device)
    gen = torch.Generator(device=device).manual_seed(seed)
    out = [None] * len(blocks)
    for b in sorted(set(blocks)):
        chosen = [i for i, x in enumerate(blocks) if x == b]
        with autocast():
            ids, _, _ = rollout_a1(model, visible, clock, c, real[chosen].to(device), b, 0, draws, gen,
                                   top_p=top_p, front=SPAN, top_k=top_k)
        ids = ids.view(len(chosen), draws, -1).cpu()
        for j, i in enumerate(chosen):
            out[i] = ids[j]
    del model
    torch.cuda.empty_cache()
    return out, c


def make1(args):
    device = torch.device(args.device)
    autocast = precision_context(device, "bf16")
    tokenizer = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    rng = random.Random(args.seed)
    _, _, c = load(args.reverse[0], device)
    real, blocks = contexts(args, c, rng)
    prompt, size = c["prompt"], c["block_size"]
    rows, meta = [], []
    for i in range(args.contexts):
        rows.append(real[i])
        meta.append({"cond": "real", "label": "real", "model": "real", "kind": "real", "top_p": None,
                     "context": i, "block": blocks[i]})
    for run in args.reverse + [args.causal]:
        for p in args.top_p:
            ids, cm = sample(run, real, blocks, p, args.seed, 1, device, autocast)
            kind = "causal" if cm["schedule"] == "causal" else "reverse"
            label = run_label(run, cm)
            for i in range(args.contexts):
                rows.append(ids[i][0])
                meta.append({"cond": f"{label} p{p:g}", "label": label, "model": str(run), "kind": kind,
                             "top_p": p, "context": i, "block": blocks[i]})
    args.out.mkdir(parents=True, exist_ok=True)
    groups = {"v": [], "f": []}
    items_meta = []
    for row, m in enumerate(meta):
        start = prompt + m["block"] * size
        text = views(tokenizer, rows[row], start)
        if m["kind"] == "real":
            wanted = [("visible", "v"), ("full", "f"), ("cont", "f")]
        elif m["kind"] == "causal":
            wanted = [("cont", "v")]
        else:
            wanted = [("visible", "v"), ("full", "f")]
        for view, group in wanted:
            item_id = f"{len(items_meta):05d}"
            items_meta.append(m | {"id": item_id, "row": row, "view": view, "group": group})
            groups[group].append({"id": item_id, "text": text[view]})
    files = {}
    for group, items in groups.items():
        for name, n in write_batches(args.out, group, items, rng, args.per_file):
            files[name] = n
    torch.save({"ids": torch.stack(rows), "meta": meta, "config": vars(args) | {"prompt": prompt, "size": size}},
               args.out / "data.pt")
    (args.out / "meta.json").write_text(json.dumps(items_meta, indent=1, default=str), encoding="utf-8")
    print(f"{len(items_meta)} items: " + ", ".join(f"{k} ({n})" for k, n in files.items()))


def setting(top_p, top_k):
    return f"p{top_p:g}" + (f"k{top_k}" if top_k else "")


def extend(args):
    """在 make1 的同一批上下文上加一种采样设置，写成新前缀的批次。

    同批里混入一种已打过分的条件（visible 视图）当锚点，换新编号重新打分：
    新设置和锚点在同一批里比较，不受批次之间标尺差异的影响，也顺带得到这批锚点的重测一致性。
    """
    device = torch.device(args.device)
    autocast = precision_context(device, "bf16")
    blob = torch.load(args.dir / "data.pt", weights_only=False)
    cfg, rows, meta = blob["config"], list(blob["ids"]), blob["meta"]
    items_meta = json.loads((args.dir / "meta.json").read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file(str(Path(cfg["data"]) / "tokenizer.json"))
    prompt, size = cfg["prompt"], cfg["size"]
    real_rows = [k for k, m in enumerate(meta) if m["kind"] == "real"]
    real = torch.stack([rows[k] for k in real_rows])
    blocks = [meta[k]["block"] for k in real_rows]
    tag = setting(args.top_p, args.top_k)
    if any(m["cond"].endswith(" " + tag) for m in meta):
        raise ValueError(f"{tag} 已经生成过")
    items = []
    for run in args.runs:
        ids, cm = sample(run, real, blocks, args.top_p, cfg["seed"], 1, device, autocast, args.top_k)
        kind = "causal" if cm["schedule"] == "causal" else "reverse"
        label = run_label(run, cm)
        for i, b in enumerate(blocks):
            rows.append(ids[i][0])
            m = {"cond": f"{label} {tag}", "label": label, "model": str(run), "kind": kind,
                 "top_p": args.top_p, "top_k": args.top_k, "context": i, "block": b}
            meta.append(m)
            view = "cont" if kind == "causal" else "visible"
            item_id = f"{len(items_meta):05d}"
            items_meta.append(m | {"id": item_id, "row": len(rows) - 1, "view": view, "group": args.prefix})
            items.append({"id": item_id, "text": views(tokenizer, ids[i][0], prompt + b * size)[view]})
    texts = {}
    for path in args.dir.glob("*.jsonl"):
        if not path.name.startswith(("scores_", "bad_")):
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                texts[row["id"]] = row["text"]
    for m in [m for m in items_meta if m["cond"] == args.anchor and m["view"] == "visible"]:
        item_id = f"{len(items_meta):05d}"
        items_meta.append(m | {"id": item_id, "cond": f"{args.anchor} (anchor)", "anchor_of": m["id"],
                               "group": args.prefix})
        items.append({"id": item_id, "text": texts[m["id"]]})
    rng = random.Random(cfg["seed"] + len(items_meta))
    files = write_batches(args.dir, args.prefix, items, rng, args.per_file)
    torch.save(blob | {"ids": torch.stack(rows), "meta": meta}, args.dir / "data.pt")
    (args.dir / "meta.json").write_text(json.dumps(items_meta, indent=1, default=str), encoding="utf-8")
    print(f"{len(items)} items: " + ", ".join(f"{k} ({n})" for k, n in files))


def make2(args):
    device = torch.device(args.device)
    autocast = precision_context(device, "bf16")
    blob = torch.load(args.dir / "data.pt", weights_only=False)
    cfg = blob["config"]
    data = Path(cfg["data"])
    tokenizer = Tokenizer.from_file(str(data / "tokenizer.json"))
    run = Path(cfg["reverse"][0]) if args.run is None else args.run
    real_rows = [k for k, m in enumerate(blob["meta"]) if m["cond"] == "real"][: args.contexts]
    real = blob["ids"][real_rows]
    blocks = [blob["meta"][k]["block"] for k in real_rows]
    ids, c = sample(run, real, blocks, 1.0, cfg["seed"] + 1, args.draws, device, autocast)
    wide = scorer(Path(args.judge), device, autocast, c)
    prompt, size = c["prompt"], c["block_size"]
    rng = random.Random(cfg["seed"] + 2)
    rows, meta, items = [], [], []
    for i, b in enumerate(blocks):
        nll = wide(ids[i].to(device), b).sum(-1).cpu()
        for d in range(args.draws):
            item_id = f"b{len(meta):04d}"
            rows.append(ids[i][d])
            meta.append({"id": item_id, "context": i, "block": b, "draw": d, "nll_wide": float(nll[d]),
                         "view": "visible", "model": str(run)})
            items.append({"id": item_id, "text": views(tokenizer, ids[i][d], prompt + b * size)["visible"]})
    files = write_batches(args.dir, "b", items, rng, args.per_file)
    torch.save({"ids": torch.stack(rows), "meta": meta}, args.dir / "bestof.pt")
    (args.dir / "bestof.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"{len(items)} items: " + ", ".join(f"{k} ({n})" for k, n in files))


def read_scores(directory, prefix, judge="scores"):
    """judge = "scores"：Haiku 子代理的分数；"qwen" 等：stage3.two_stream.local_grade 写出的 <tag>_*.jsonl。"""
    out = {}
    for path in sorted(directory.glob(f"{judge}_{prefix}_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                m = re.search(r'"id":\s*"([^"]+)".*?"score":\s*(\d+)', line)
                if not m:
                    continue
                row = {"id": m.group(1), "score": int(m.group(2))}
                for f in FLAGS:
                    hit = re.search(rf'"{f}":\s*(true|false|null|0|1)', line)
                    row[f] = None if not hit or hit.group(1) == "null" else hit.group(1) in ("true", "1")
            out[str(row["id"])] = row
    return out


def passed(row):
    return row["score"] >= 7


STOP = set("the a an and to of in is was it he she they his her its with that this on for at as be not no but "
           "or so very just one span seam seams before after text follows follow flows fine good clean reads "
           "natural awkward broken break grammar grammatical ungrammatical nonsense odd slightly minor connects "
           "connect smooth sense makes logic logical reference mild repetition repeats repeated unclear abrupt "
           "continuation continues perfect perfectly well into from by are has have had who what then".split())


def misaligned(directory):
    """子代理偶尔把分数写在别的 id 下。若一行的 why 和自己的片段毫无共同词、却和另一条的片段有 ≥2 个共同词，就报出来。"""
    words = lambda s: {w for w in re.findall(r"[a-z']+", s.lower()) if len(w) > 2 and w not in STOP}
    found = []
    for path in sorted(directory.glob("scores_*.jsonl")):
        source = directory / (path.name[len("scores_"):])
        if not source.exists():
            continue
        spans = {}
        for line in source.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            before, rest = row["text"].split("⟦", 1)
            span, after = rest.split("⟧", 1)
            spans[row["id"]] = words(span + " " + after[:60])
        for row in read_scores(directory, path.stem[len("scores_"):]).values():
            why = words(row.get("why", ""))
            if row["id"] in spans and why and not why & spans[row["id"]]:
                best = max(spans, key=lambda k: len(why & spans[k]))
                if best != row["id"] and len(why & spans[best]) >= 2:
                    found.append((path.name, row["id"], best))
    return found


def pick2(args):
    meta = json.loads((args.dir / "bestof.json").read_text(encoding="utf-8"))
    scores = read_scores(args.dir, "b")
    blob = torch.load(args.dir / "bestof.pt", weights_only=False)
    cfg = torch.load(args.dir / "data.pt", weights_only=False)["config"]
    tokenizer = Tokenizer.from_file(str(Path(cfg["data"]) / "tokenizer.json"))
    rng = random.Random(cfg["seed"] + 3)
    by = {}
    for k, m in enumerate(meta):
        if m["id"] in scores:
            by.setdefault(m["context"], []).append((k, m, scores[m["id"]]))
    picks, items = [], []
    for ctx, rows in sorted(by.items()):
        def flags(r):
            return sum(bool(r.get(f)) for f in FLAGS)
        best = max(r[2]["score"] for r in rows)
        top = [r for r in rows if r[2]["score"] == best]
        fewest = min(flags(r[2]) for r in top)
        semantic = rng.choice([r for r in top if flags(r[2]) == fewest])
        nll = min(rows, key=lambda r: r[1]["nll_wide"])
        random_one = rng.choice(rows)
        chosen = {}
        for how, r in (("semantic", semantic), ("nll", nll), ("random", random_one)):
            chosen.setdefault(r[0], []).append(how)
        for k, hows in chosen.items():
            item_id = f"r{len(picks):04d}"
            m = meta[k]
            picks.append({"id": item_id, "source": m["id"], "context": ctx, "how": hows})
            prompt, size = cfg["prompt"], cfg["size"]
            text = views(tokenizer, blob["ids"][k], prompt + m["block"] * size)["visible"]
            items.append({"id": item_id, "text": text})
    files = write_batches(args.dir, "r", items, rng, args.per_file)
    (args.dir / "recheck.json").write_text(json.dumps(picks, indent=1), encoding="utf-8")
    print(f"{len(items)} items: " + ", ".join(f"{k} ({n})" for k, n in files))


def human(args):
    meta = json.loads((args.dir / "meta.json").read_text(encoding="utf-8"))
    texts = {}
    for path in sorted(args.dir.glob("v_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            texts[row["id"]] = row["text"]
    rng = random.Random(11)
    pool = [m for m in meta if m["group"] == "v"]
    chosen = rng.sample(pool, min(args.count, len(pool)))
    lines = ["# 人工盲评（第 27 节校准用）", "",
             "每条只评 ⟦ ⟧ 里的片段和它两侧的接缝；后面没有文字的，只评它和前文的衔接。",
             "在每条下面填 0–10 分（标准同 Haiku：接缝断了最多 3 分），可以加一句理由。", ""]
    key = {}
    for n, m in enumerate(chosen, 1):
        key[n] = m["id"]
        lines += [f"## {n}", "", texts[m["id"]].strip(), "", "分数：", ""]
    (args.dir / "human_sheet.md").write_text("\n".join(lines), encoding="utf-8")
    (args.dir / "human_key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    print(f"{len(chosen)} items -> {args.dir / 'human_sheet.md'}")


def summarize(rows):
    s = torch.tensor([float(r["score"]) for r in rows])
    out = {"n": len(rows), "mean": float(s.mean()),
           "se": float(s.std() / math.sqrt(len(s))) if len(s) > 1 else 0.0,
           "pass": float((s >= 7).float().mean()), "broken": float((s <= 3).float().mean())}
    for f in FLAGS:
        known = [r[f] for r in rows if r.get(f) is not None]
        out[f] = sum(map(bool, known)) / len(known) if known else None
    return out


def paired(a, b):
    common = sorted(set(a) & set(b))
    d = torch.tensor([a[k] - b[k] for k in common], dtype=torch.float)
    return float(d.mean()), float(d.std() / math.sqrt(len(d))), len(common)


def analyze(args):
    meta = json.loads((args.dir / "meta.json").read_text(encoding="utf-8"))
    scores = {}
    for group in sorted({m["group"] for m in meta}):
        scores |= read_scores(args.dir, group, args.judge)
    if args.judge == "scores":                     # 本地模型逐条打分，不会写错 id
        suspect = misaligned(args.dir)
        print(f"编号可能错位的分数：{suspect if suspect else '无'}")
    print(f"实验 1：{len(scores)}/{len(meta)} 条有分数")
    table, per = {}, {}
    for m in meta:
        if m["id"] in scores:
            key = (m["cond"], m["view"])
            table.setdefault(key, []).append(scores[m["id"]])
            per.setdefault(key, {})[m["context"]] = scores[m["id"]]["score"]
    head = f"{'条件':12s} {'视图':8s}  n   均分   se   ≥7    ≤3   " + "  ".join(f"{f[:9]:>9s}" for f in FLAGS)
    print(head)
    for key in sorted(table, key=lambda k: (k[1], k[0])):
        r = summarize(table[key])
        flags = "  ".join(f"{'-':>9s}" if r[f] is None else f"{r[f]:9.0%}" for f in FLAGS)
        print(f"{key[0]:12s} {key[1]:8s} {r['n']:3d} {r['mean']:5.2f} {r['se']:4.2f} "
              f"{r['pass']:4.0%} {r['broken']:4.0%}   {flags}")
    print("\n配对差（按上下文，a − b）")
    conds = sorted({k[0] for k in per})
    settings = sorted({c.split(" ", 1)[1] for c in conds if " " in c},
                      key=lambda s: (s.endswith("(anchor)"), s))
    pairs = []
    for label in ("base", "rlvr", "g1", "causal"):
        for view in ("visible", "full", "cont"):
            mine = [s for s in settings if (f"{label} {s}", view) in per]
            pairs += [((f"{label} {a}", view), (f"{label} {b}", view))
                      for n, a in enumerate(mine) for b in mine[n + 1:]]
    for s in settings:
        for view in ("visible", "full"):
            pairs.append(((f"rlvr {s}", view), (f"base {s}", view)))
            pairs.append(((f"g1 {s}", view), (f"base {s}", view)))
        for label in ("base", "rlvr", "g1"):
            pairs.append(((f"{label} {s}", "visible"), (f"{label} {s}", "full")))
            pairs.append(((f"{label} {s}", "visible"), (f"causal {s}", "cont")))
        pairs.append(((f"causal {s}", "cont"), ("real", "cont")))
    pairs.append((("real", "visible"), ("real", "cont")))
    for a, b in pairs:
        if a in per and b in per:
            m, se, n = paired(per[a], per[b])
            print(f"  {a[0]:9s} {a[1]:8s} − {b[0]:9s} {b[1]:8s} {m:+.2f} ± {se:.2f} (n={n})")

    if (args.dir / "bestof.json").exists():
        best = json.loads((args.dir / "bestof.json").read_text(encoding="utf-8"))
        bs = read_scores(args.dir, "b", args.judge)
        by = {}
        for m in best:
            if m["id"] in bs:
                by.setdefault(m["context"], []).append(bs[m["id"]])
        if by:
            one = sum(sum(map(passed, r)) / len(r) for r in by.values()) / len(by)
            any_ = sum(any(map(passed, r)) for r in by.values()) / len(by)
            print(f"\n实验 2：{len(by)} 个上下文，每个 {max(map(len, by.values()))} 条")
            print(f"  随机一条合格（≥7）的比例 {one:.0%}；16 条里至少一条合格的上下文 {any_:.0%}")
            for ctx, r in sorted(by.items()):
                s = sorted((x["score"] for x in r), reverse=True)
                print(f"  上下文 {ctx}: 合格 {sum(x >= 7 for x in s):2d}/{len(s)}  分数 {s}")
        if (args.dir / "recheck.json").exists():
            picks = json.loads((args.dir / "recheck.json").read_text(encoding="utf-8"))
            rs = read_scores(args.dir, "r", args.judge)
            first = {m["id"]: bs.get(m["id"]) for m in best}
            print("  复核（另一个 Haiku 子代理）：")
            for how in ("semantic", "nll", "random"):
                rows = [(rs[p["id"]], first[p["source"]]) for p in picks if how in p["how"] and p["id"] in rs]
                if rows:
                    again = sum(passed(r[0]) for r in rows) / len(rows)
                    mean = sum(r[0]["score"] for r in rows) / len(rows)
                    before = sum(r[1]["score"] for r in rows if r[1]) / len(rows)
                    print(f"    {how:8s} n={len(rows)} 复核均分 {mean:.2f}（第一次 {before:.2f}），复核合格 {again:.0%}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    m1 = sub.add_parser("make1")
    m1.add_argument("--reverse", type=Path, nargs="+", required=True)
    m1.add_argument("--causal", type=Path, required=True)
    m1.add_argument("--top-p", type=float, nargs="+", default=[1.0, 0.9])
    m1.add_argument("--data", type=Path, default=Path("data/prepared-1m"))
    m1.add_argument("--split", default="dev")
    m1.add_argument("--contexts", type=int, default=20)
    m1.add_argument("--blocks", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    m1.add_argument("--seed", type=int, default=58, help="与第 21–26 节的种子 57 不同，是新抽的上下文")
    m1.add_argument("--per-file", type=int, default=48)
    m1.add_argument("--out", type=Path, required=True)
    m1.add_argument("--device", default="cuda")
    m2 = sub.add_parser("make2")
    m2.add_argument("--dir", type=Path, required=True)
    m2.add_argument("--run", type=Path, help="默认取 make1 的第一个倒序模型")
    m2.add_argument("--contexts", type=int, default=8)
    m2.add_argument("--draws", type=int, default=16)
    m2.add_argument("--judge", default="runs/schedule-mask-wide-1m/causal-s42")
    m2.add_argument("--per-file", type=int, default=48)
    m2.add_argument("--device", default="cuda")
    pk = sub.add_parser("pick2")
    pk.add_argument("--dir", type=Path, required=True)
    pk.add_argument("--per-file", type=int, default=48)
    ex = sub.add_parser("extend")
    ex.add_argument("--dir", type=Path, required=True)
    ex.add_argument("--runs", type=Path, nargs="+", required=True, help="倒序模型和/或 causal 模型")
    ex.add_argument("--top-p", type=float, default=1.0)
    ex.add_argument("--top-k", type=int, default=0)
    ex.add_argument("--anchor", default="base p0.9", help="同批重新打分的已有条件（visible 视图）")
    ex.add_argument("--prefix", required=True, help="新批次的文件前缀，例如 w")
    ex.add_argument("--per-file", type=int, default=40)
    ex.add_argument("--device", default="cuda")
    hm = sub.add_parser("human")
    hm.add_argument("--dir", type=Path, required=True)
    hm.add_argument("--count", type=int, default=20)
    an = sub.add_parser("analyze")
    an.add_argument("--dir", type=Path, required=True)
    an.add_argument("--judge", default="scores", help="scores = Haiku；qwen = 本地模型（local_grade 的 --tag）")
    args = p.parse_args()
    {"make1": make1, "make2": make2, "extend": extend, "pick2": pick2, "human": human,
     "analyze": analyze}[args.command](args)


if __name__ == "__main__":
    main()
