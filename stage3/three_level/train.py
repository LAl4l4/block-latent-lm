"""训练三级解码模型（条件先验的层级 VAE），一个循环端到端训练全部部件，不做 detach。

每组的损失 = 词 CE（z 取后验采样，D 读 z、H 和窗口内的词）
          + β · max(KL(q(z | x, H) ‖ p(z | H)), parts·capacity) / 每组词数。
不加 free bits 时这正是 −log p(x) 的上界（ELBO）。KL 只罚 z 比 H 多带的信息，所以能从前文
预测的内容会放进 H（免费），z 只装 H 预测不了的部分；free bits 保证 z 至少装 capacity nats/份。

验证报告：
  bound            词 CE + KL/每组词数，真实 KL、无 free bits，是合法的似然上界，可直接与 causal LM 比
  word_ce          后验 z 下的词 CE
  word_ce_prior_z  同样的词，但 z 从先验 p(z | H) 采样（生成时的情形）
  kl_per_part      KL(q ‖ p(z | H)) / parts：z 比 H 多带的信息；停在 capacity 上说明 free bits 在起作用
  h_std            H 在不同样本之间的标准差，接近 0 说明 H 塌成了常数

--robust：训练时把 D 读到的输入弄乱（预测目标仍是真实文本），让 D 学会在前缀偏掉、
或 z 与已写的词对不上时仍往回收；做法与 window 实验相同（stage3.window.train.corrupt）：
每份 30% 概率给 z 加噪，15% 概率整份换成批内另一条序列的同一份，其余生成词 10% 换成随机词。
E 和后验仍读真实文本。

--drift-front：有针对性的 robust。只弄乱每份后写那一段（按段倒序时的前半段）的输入，换成模型
自己的采样；后半段和 z 永远保持真实，逼 D 在左边写偏时去依赖目标。
"""


import argparse
import json
import math
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F
from torch.distributions import kl_divergence

from common.data import Windows
from common.training import GracefulStop, append_record, precision_context
from stage3.schedules import GROUP_SCHEDULES, group_visibility
from stage3.three_level.model import ThreeLevelLM
from stage3.window.train import corrupt


def posterior_sample(mean, logvar, generator=None):
    noise = torch.randn(mean.shape, device=mean.device, generator=generator)
    return mean + (0.5 * logvar).exp() * noise


def group_kl(model, mean, logvar, h):
    """KL(q ‖ p(z | H))，[batch, groups]；在 FP32 里算（不受 autocast 影响）。"""
    with torch.autocast(device_type=mean.device.type, enabled=False):
        return kl_divergence(model.posterior(mean, logvar), model.prior(h.float()))


def drift_front(model, ids, visible, z, h, rate, segment, generator=None):
    """有针对性的 robust：只弄乱每份"后写的那一段"（slot 0..L−g−1）的输入，模拟生成时写偏的前缀。

    每份以概率 rate 被选中，把前 m 个词（m ~ U{1..L−g}）换成模型自己的采样（teacher forcing 下
    一次前向，逐位置按 softmax 采样）。后半段、prompt、z 和 H 一律保持真实，预测目标仍是真实词：
    左边写偏时，只有后半段和 z 能告诉 D 该往哪里写。
    """
    batch, parts, size = ids.shape[0], model.groups * model.parts, model.part_size
    with torch.no_grad():
        logits = model.decode(ids, visible, z, h).float()
        samples = torch.multinomial(logits.softmax(-1).flatten(0, 1), 1, generator=generator)
    samples = samples.view(batch, parts, size)
    words = ids[:, model.prompt:].reshape(batch, parts, size)
    hit = torch.rand(batch, parts, 1, device=ids.device, generator=generator) < rate
    length = torch.randint(1, size - segment + 1, (batch, parts, 1), device=ids.device,
                           generator=generator)
    replace = hit & (torch.arange(size, device=ids.device) < length)
    inputs = ids.clone()
    inputs[:, model.prompt:] = torch.where(replace, samples, words).flatten(1)
    return inputs


def losses(model, ids, visible, generator=None, robust=False, drift=0.0, segment=1):
    """返回 (词 NLL [batch, groups·parts, L], KL [batch, groups], 后验 (均值, 对数方差), H)。

    robust 时 D 读弄乱的词和加噪的 z，目标仍是真实词；E 和后验始终读真实文本。
    drift > 0 时只弄乱每份后写那一段的输入（见 drift_front）。
    """
    h = model.history(ids)
    mean, logvar = model.encode(ids, h)
    z = posterior_sample(mean, logvar, generator)
    inputs = ids
    if robust:
        inputs, z = corrupt(ids, z, model.prompt, model.part_size, model.token.num_embeddings)
    if drift > 0:
        inputs = drift_front(model, ids, visible, z.detach(), h.detach(), drift, segment, generator)
    logits = model.decode(inputs, visible, z, h)
    word_nll = F.cross_entropy(
        logits.float().flatten(0, 1), ids[:, model.prompt:].flatten(), reduction="none"
    ).view(ids.shape[0], -1, model.part_size)
    return word_nll, group_kl(model, mean, logvar, h), (mean, logvar), h


@torch.inference_mode()
def evaluate(model, data, visible, args, device, autocast):
    was = model.training
    model.eval()
    starts = data.random_starts(random.Random(1042), args.eval_windows)
    generator = torch.Generator(device=device).manual_seed(1042)
    parts = model.groups * model.parts
    word = torch.zeros(parts, model.part_size, dtype=torch.float64)
    prior_word = torch.zeros(parts, model.part_size, dtype=torch.float64)
    kl = torch.zeros(model.groups, dtype=torch.float64)
    h_values = []
    mask = model.decoder_mask(visible)
    count = 0
    for begin in range(0, len(starts), args.eval_batch_size):
        ids = data.batch(starts[begin : begin + args.eval_batch_size]).to(device)
        batch = ids.shape[0]
        with autocast():
            word_nll, kl_nats, _, h = losses(model, ids, visible, generator)
            z = model.sample_prior(h.flatten(0, 1), generator).view(batch, parts, -1)
            logits = model.decode(ids, visible, z, h, mask)
            nll = F.cross_entropy(
                logits.float().flatten(0, 1), ids[:, model.prompt:].flatten(), reduction="none"
            ).view(batch, parts, model.part_size)
        word += word_nll.sum(0).double().cpu()
        prior_word += nll.sum(0).double().cpu()
        kl += kl_nats.sum(0).double().cpu()
        h_values.append(h.float().flatten(1).cpu())
        count += batch
    model.train(was)
    word, prior_word = word / count, prior_word / count
    kl = kl / count
    h_all = torch.cat(h_values)
    return {
        "bound": float(word.mean() + kl.mean() / model.group_size),
        "word_ce": float(word.mean()),
        "word_ce_prior_z": float(prior_word.mean()),
        "kl_per_part": float(kl.mean() / model.parts),
        "kl_by_group": (kl / model.parts).tolist(),
        "h_std": float(h_all.std(0).mean()),
        "ce_by_part_slot": word.view(model.groups, model.parts, -1).mean(0).tolist(),
        "windows": count,
    }


def arm_name(args):
    window = f"w{args.window}" if args.window >= 0 else "wall"
    extra = "-robust" if args.robust else ""
    if getattr(args, "drift_front", 0) > 0:
        extra += f"-drift{args.drift_front:g}"
    tail = f"r{args.prior_rank}-z{args.read_z}-{window}-cap{args.capacity:g}{extra}-s{args.seed}"
    if args.schedule == "causal":
        return f"causal-{tail}"
    if args.schedule == "reverse" and args.segment > 1:
        return f"reverse{args.stagger}g{args.segment}-{tail}"
    return f"{args.schedule}{args.stagger}-{tail}"


def build(config, vocab_size):
    return ThreeLevelLM(
        vocab_size, config["prompt"], config["groups"], config["parts"], config["part_size"],
        config["latent_dim"], config["dim"], config["heads"], config["ff_dim"],
        config["decoder_layers"], config["posterior_layers"], config["history_layers"],
        config["backbone_layers"], config["prior_layers"], config["feedback_slots"],
        config["prior_rank"], config["read_z"],
    )


def visibility_of(config):
    return group_visibility(
        config["schedule"], config["prompt"], config["groups"], config["parts"],
        config["part_size"], config.get("stagger"), config.get("segment", 1),
        config["window"] if config.get("window", -1) >= 0 else None,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--schedule", choices=GROUP_SCHEDULES, required=True)
    p.add_argument("--stagger", type=int)
    p.add_argument("--segment", type=int, default=1)
    p.add_argument("--window", type=int, default=1,
                   help="mask 里每层只读本份和左边几份的词（-1 表示不限）")
    p.add_argument("--prior-rank", type=int, default=8,
                   help="先验低秩因子的秩：4 份 z 之间的相关性；0 表示给定 H 各维独立")
    p.add_argument("--read-z", choices=ThreeLevelLM.READ_Z, default="group")
    p.add_argument("--capacity", type=float, default=16.0,
                   help="每份 z 至少装多少 nats（相对先验 p(z | H) 的 KL）")
    p.add_argument("--latent-dim", type=int, default=64)
    p.add_argument("--robust", action="store_true",
                   help="训练时把 D 的输入词和 z 弄乱（目标不变），见 stage3.window.train.corrupt")
    p.add_argument("--drift-front", type=float, default=0.0,
                   help="有针对性的 robust：每份以此概率把后写那一段的前 m 个输入词换成模型采样，"
                        "后半段和 z 保持真实（见 drift_front；只用于 reverse 且 segment > 1）")
    p.add_argument("--kl-warmup", type=int, default=1000)
    p.add_argument("--data", type=Path, default=Path("data/prepared"))
    p.add_argument("--out", type=Path, default=Path("runs/three-level"))
    p.add_argument("--prompt", type=int, default=64, help="prompt 长度，必须是整数个组")
    p.add_argument("--groups", type=int, default=2)
    p.add_argument("--parts", type=int, default=4)
    p.add_argument("--part-size", type=int, default=16)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--ff-dim", type=int, default=768)
    p.add_argument("--decoder-layers", type=int, default=4)
    p.add_argument("--posterior-layers", type=int, default=2)
    p.add_argument("--history-layers", type=int, default=2)
    p.add_argument("--backbone-layers", type=int, default=2)
    p.add_argument("--prior-layers", type=int, default=2)
    p.add_argument("--feedback-slots", type=int, default=4)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--eval-windows", type=int, default=2048)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.schedule == "causal" and args.stagger is not None:
        p.error("causal 不使用 --stagger")
    if args.schedule != "causal" and args.stagger is None:
        p.error("forward/reverse 需要 --stagger")
    if args.segment != 1 and args.schedule != "reverse":
        p.error("只有 reverse 使用 --segment")
    if args.drift_front > 0 and (args.schedule != "reverse" or args.segment <= 1 or args.robust):
        p.error("--drift-front 只用于 reverse 且 segment > 1，且不能和 --robust 同时用")
    run_dir = args.out / arm_name(args)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"必须使用新的实验目录：{run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)
    autocast = precision_context(device, "bf16")
    metadata = json.loads((args.data / "metadata.json").read_text(encoding="utf-8"))
    config = vars(args) | {"data": str(args.data), "out": str(args.out)}
    model = build(config, metadata["vocab_size"]).to(device)
    visible = visibility_of(config).to(device)
    train = Windows(args.data / "train.bin", model.length)
    dev = Windows(args.data / "dev.bin", model.length)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1,
        fused=device.type == "cuda",
    )
    config["parameters"] = sum(x.numel() for x in model.parameters())
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps(config), flush=True)

    record = {}
    model.train()
    with GracefulStop() as stop:
        for step in range(1, args.steps + 1):
            begin = time.perf_counter()
            ids = train.batch(train.random_starts(rng, args.batch_size)).to(device)
            beta = min(1.0, step / args.kl_warmup) if args.kl_warmup > 0 else 1.0
            with autocast():
                word_nll, kl, _, _ = losses(model, ids, visible, robust=args.robust,
                                            drift=args.drift_front, segment=args.segment)
                # 每组的批平均 KL 低于 parts·capacity 的部分不罚：z 至少装这么多，又不白装更多。
                penalty = kl.mean(0).clamp(min=model.parts * args.capacity).mean()
                loss = word_nll.mean() + beta * penalty / model.group_size
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            progress = (step - args.warmup) / max(1, args.steps - args.warmup)
            lr = args.lr * (
                step / args.warmup
                if step <= args.warmup
                else 0.1 + 0.45 * (1 + math.cos(math.pi * progress))
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            if step % 100 == 0 or step == 1:
                record = {
                    "kind": "train", "step": step, "loss": loss.item(),
                    "word_ce": word_nll.mean().item(),
                    "kl_per_part": kl.mean().item() / model.parts,
                    "bound": word_nll.mean().item() + kl.mean().item() / model.group_size,
                    "beta": beta, "lr": lr, "grad_norm": float(norm),
                    "seconds": time.perf_counter() - begin,
                }
                append_record(run_dir / "metrics.jsonl", record)
                print(json.dumps(record), flush=True)
            if step % args.eval_every == 0 or step == args.steps or stop.requested:
                record = {"kind": "dev", "step": step} | evaluate(
                    model, dev, visible, args, device, autocast
                )
                append_record(run_dir / "metrics.jsonl", record)
                print(json.dumps(record), flush=True)
            if stop.requested:
                break
    (run_dir / "final.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    torch.save({"config": config, "model": model.state_dict()}, run_dir / "model.pt")


if __name__ == "__main__":
    main()
