"""三级解码的完整生成：逐组 E → B 得 H → 从 p(z | H) 采 z → D 按调度逐轮并行写词，由 causal 评委打分。

每个生成组：
  1. 用已写好的词算 H_T（E 只读之前各组，B 按组因果）；
  2. 从先验 p(z | H_T) 一步采出本组 4 个 z（--z posterior 时改用真实文本的后验均值，相当于完美先验）；
  3. D 读 z、H_T 和窗口内已写的词，按 group_visibility 的轮次写本组 64 个词，同一轮内互不可见的词同时采。
评委是阶段 2 的 causal 模型（prompt 16 + 7×16 = 128 词）：对每个生成组取以它结尾的
128 词窗口，评委对最后 4 块（正好是这一组的 4 份）逐词打分。
"""


import argparse
import json
from pathlib import Path
import random

import torch
from tokenizers import Tokenizer

from common.data import Windows
from common.training import precision_context
from stage2.mask.sample_eval import judge, load, repeated_4grams
from stage2.schedules import rounds
from stage3.three_level.train import build, visibility_of


def load_three_level(run, device):
    checkpoint = torch.load(run / "model.pt", map_location=device, weights_only=True)
    c = checkpoint["config"]
    metadata = json.loads((Path(c["data"]) / "metadata.json").read_text(encoding="utf-8"))
    model = build(c, metadata["vocab_size"]).to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval(), visibility_of(c).to(device), c


@torch.inference_mode()
def generate(model, visible, prompt_ids, temperature, generator, posterior_ids=None):
    """返回 (ids [batch, N], z [batch, groups·parts, d_z])。

    posterior_ids 不为 None 时，z 取这些真实文本的后验均值（后验读真实文本的 H），
    只用来检验 D 本身；D 读的 H 仍由实际写出的词算出。
    """
    batch, device = prompt_ids.shape[0], prompt_ids.device
    ids = torch.zeros(batch, model.length, dtype=torch.long, device=device)
    ids[:, : model.prompt] = prompt_ids
    z = torch.zeros(batch, model.groups * model.parts, model.latent_dim, device=device)
    if posterior_ids is not None:
        z = model.encode(posterior_ids, model.history(posterior_ids))[0].float()
    order = rounds(visible, model.prompt)
    mask = model.decoder_mask(visible)
    for group in range(model.groups):
        parts = slice(group * model.parts, (group + 1) * model.parts)
        # H 的第 group 项只依赖本组之前的词，后面还没写的位置（0）不影响它；
        # 后面各组的 H 此时是错的，但本组的词和查询不读它们，到那一组时会重算。
        h = model.history(ids)
        if posterior_ids is None:
            z[:, parts] = model.sample_prior(h[:, group], generator)
        words = slice(group * model.group_size, (group + 1) * model.group_size)
        group_order = order[words]
        for step in torch.unique(group_order).tolist():
            chosen = group * model.group_size + (group_order == step).nonzero(as_tuple=True)[0]
            logits = model.decode(ids, visible, z, h, mask)[:, chosen].float()
            draws = torch.multinomial((logits / temperature).softmax(-1).flatten(0, 1), 1,
                                      generator=generator)
            ids[:, model.prompt + chosen] = draws.view(batch, -1)
    return ids, z


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/three-level"))
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--z", choices=("prior", "posterior"), nargs="+", default=["prior"])
    p.add_argument("--judge", type=Path, default=Path("runs/schedule-mask/causal-s43"))
    p.add_argument("--data", type=Path, default=Path("data/prepared"))
    p.add_argument("--prompts", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--show", type=int, default=3)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    device = torch.device(args.device)
    autocast = precision_context(device, "bf16")
    tokenizer = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    judge_model, judge_visible, jc = load(args.judge, device)
    if jc["schedule"] != "causal":
        raise ValueError("评委必须是 causal 运行")
    j_prompt, j_blocks, j_size = jc["prompt"], jc["blocks"], jc["block_size"]
    j_length = j_prompt + j_blocks * j_size

    results = {}
    for name in args.runs:
        model, visible, c = load_three_level(args.root / name, device)
        if model.part_size != j_size or model.group_size > j_blocks * j_size:
            raise ValueError("评委的块长必须等于份长，且评委能容下一整组")
        dev = Windows(args.data / "dev.bin", model.length)
        real = dev.batch(dev.random_starts(random.Random(args.seed), args.prompts)).to(device)

        def score(ids):
            """[样本, 生成组, 份, 槽] 的评委 NLL。"""
            per_group = []
            for g in range(model.groups):
                end = model.prompt + (g + 1) * model.group_size
                window = ids[:, end - j_length : end]
                nll = torch.cat([
                    judge(judge_model, judge_visible, window[i : i + args.batch_size],
                          j_prompt, j_blocks, j_size, autocast)
                    for i in range(0, len(window), args.batch_size)
                ]).float()
                per_group.append(nll[:, -model.parts:])
            return torch.stack(per_group, 1)

        reference = score(real)
        results[f"{name} real-text"] = {
            "judge_ce": float(reference.mean()),
            "repeated_4gram": repeated_4grams(real[:, model.prompt :]),
        }
        for source in args.z:
            generator = torch.Generator(device=device).manual_seed(args.seed)
            chunks = []
            for i in range(0, args.prompts, args.batch_size):
                chunk = real[i : i + args.batch_size]
                with autocast():
                    ids, _ = generate(model, visible, chunk[:, : model.prompt], args.temperature,
                                      generator, chunk if source == "posterior" else None)
                chunks.append(ids)
            ids = torch.cat(chunks)
            nll = score(ids)
            by_part_slot = nll.mean((0, 1))
            label = f"{name} z={source}"
            results[label] = {
                "judge_ce": float(nll.mean()),
                "judge_by_part_slot": by_part_slot.tolist(),
                # 组首（第 1 份 slot 0）接上一组，其余份的 slot 0 接组内左边一份。
                "group_seam": float(nll[:, :, 0, 0].mean()),
                "part_seam": float(nll[:, :, 1:, 0].mean()),
                # 生成部分里重复出现的 4-gram 占比：RL 若把文本写得单调，这个数会上升。
                "repeated_4gram": repeated_4grams(ids[:, model.prompt :]),
                "examples": [
                    {"prompt": tokenizer.decode(real[i, : model.prompt].tolist()),
                     "sample": tokenizer.decode(ids[i, model.prompt :].tolist())}
                    for i in range(args.show)
                ],
            }
            r = results[label]
            print(f"{label:50} judge {r['judge_ce']:.2f}  group seam {r['group_seam']:.2f}  "
                  f"part seam {r['part_seam']:.2f}  rep4 {r['repeated_4gram']:.3f}  "
                  f"(real text {reference.mean():.2f})",
                  flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
