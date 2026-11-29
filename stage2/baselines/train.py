"""训练 MTP 或 BD3-LM baseline；数据窗口、优化器、学习率计划、评估窗口与 stage2.mask.train 完全相同。

  python -m stage2.baselines.train --model mtp --predict 7 --out runs/baselines-5k
  python -m stage2.baselines.train --model bd3 --out runs/baselines-5k

评估（4096 个固定 dev 窗口，稳态 = 第 2–6 个生成块）：
- MTP：steady_ce 是头 1 的自回归 CE（与 Causal 可比）；lossy{K'} 是"每步从同一状态用头 1..K' 写 K' 个词"
  这一有损解码对应的精确似然（与各调度的数据 CE 可比）。
- BD3：steady_nelbo 是负 ELBO（似然的上界，不能和精确 CE 直接比）。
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
from stage2.baselines.models import BD3LM, MTPLM


def arm_name(args):
    base = f"mtp{args.predict}" if args.model == "mtp" else "bd3"
    return base + (f"-ep{args.epochs:g}" if args.epochs > 0 else "") + f"-s{args.seed}"


def build(args, vocab_size):
    length = args.prompt + args.blocks * args.block_size
    if args.model == "mtp":
        return MTPLM(vocab_size, length, args.dim, args.layers, args.heads, args.ff_dim, args.predict)
    return BD3LM(vocab_size, args.prompt, args.blocks, args.block_size, args.dim, args.layers,
                 args.heads, args.ff_dim)


def mtp_head_nll(model, ids, prompt, predict):
    """[K, B, gen]：头 k 在状态 p−k 预测生成位置 p 的 NLL。"""
    h = model.states(ids)
    n = ids.shape[1]
    out = []
    for k in range(1, predict + 1):
        logits = model.head_logits(h[:, prompt - k : n - k], k)
        out.append(F.cross_entropy(logits.float().transpose(1, 2), ids[:, prompt:], reduction="none"))
    return torch.stack(out)


def lossy_nll(head_nll, prompt, width):
    """每步从同一状态写 width 个词：生成序号 g 用头 g mod width + 1，状态在本步起点之前。

    头 k 在 head_nll[k−1] 里按"预测位置"对齐，所以只需按 g 选头。"""
    gen = head_nll.shape[-1]
    head = torch.arange(gen, device=head_nll.device) % width
    return head_nll.gather(0, head.view(1, 1, gen).expand(1, head_nll.shape[1], gen))[0]


def bd3_nll(model, ids, generator, prompt, eps=1e-3):
    """负 ELBO 的单样本估计 [B, gen]：每个（窗口, 块）抽一个 t~U(eps,1)，以概率 t 遮住每个词，
    被遮住的词贡献 CE/t（线性噪声日程下的 MDLM/BD3 权重）。"""
    clean = ids
    gen = clean[:, prompt:]
    b, n = gen.shape
    blocks = n // model.block_size
    t = torch.rand(b, blocks, 1, device=ids.device, generator=generator) * (1 - eps) + eps
    t = t.expand(b, blocks, model.block_size).reshape(b, n)
    masked = torch.rand(b, n, device=ids.device, generator=generator) < t
    noisy = torch.where(masked, torch.full_like(gen, model.mask_id), gen)
    logits = model.denoise_logits(noisy, clean)
    ce = F.cross_entropy(logits.float().transpose(1, 2), gen, reduction="none")
    return torch.where(masked, ce / t, torch.zeros_like(ce))


@torch.inference_mode()
def evaluate(model, data, args, device, autocast):
    was = model.training
    model.eval()
    starts = data.random_starts(random.Random(1042), args.eval_windows)
    generator = torch.Generator(device=device).manual_seed(2042)
    sums, count = {}, 0
    for begin in range(0, len(starts), args.eval_batch_size):
        ids = data.batch(starts[begin : begin + args.eval_batch_size]).to(device)
        with autocast():
            if args.model == "mtp":
                heads = mtp_head_nll(model, ids, args.prompt, args.predict)
                values = {"ce": heads[0]}
                for width in sorted({2, 4, 7, args.predict} & set(range(2, args.predict + 1))):
                    values[f"lossy{width}"] = lossy_nll(heads, args.prompt, width)
            else:
                values = {"nelbo": bd3_nll(model, ids, generator, args.prompt)}
        for key, v in values.items():
            per = v.double().view(ids.shape[0], args.blocks, args.block_size).sum(0).cpu()
            sums[key] = sums.get(key, 0) + per
        count += ids.shape[0]
    model.train(was)
    record = {"windows": count}
    for key, total in sums.items():
        per = total / count
        steady = per[2:]   # 第 0、1 个生成块仍直接读 prompt，不算稳态（与 stage2.mask.train 相同）
        record[f"steady_{key}"] = float(steady.mean())
        record[f"steady_{key}_by_slot"] = steady.mean(0).tolist()
        record[f"{key}_by_block"] = per.mean(1).tolist()
    if args.model == "mtp":
        record["steady_ce_lossy"] = {k[len("steady_lossy"):]: v for k, v in record.items()
                                     if k.startswith("steady_lossy") and not k.endswith("by_slot")}
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=("mtp", "bd3"), required=True)
    p.add_argument("--predict", type=int, default=4, help="MTP：头数 K（每步最多写 K 个词）")
    p.add_argument("--data", type=Path, default=Path("data/prepared"))
    p.add_argument("--out", type=Path, default=Path("runs/baselines"))
    p.add_argument("--prompt", type=int, default=16)
    p.add_argument("--blocks", type=int, default=7)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--ff-dim", type=int, default=768)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--epochs", type=float, default=0.0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--eval-windows", type=int, default=4096)
    p.add_argument("--eval-batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.model == "bd3":
        args.predict = 1
    run_dir = args.out / arm_name(args)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"必须使用新的实验目录：{run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)
    autocast = precision_context(device, "bf16")
    metadata = json.loads((args.data / "metadata.json").read_text(encoding="utf-8"))
    length = args.prompt + args.blocks * args.block_size
    train = Windows(args.data / "train.bin", length)
    dev = Windows(args.data / "dev.bin", length)
    epoch_stream = None
    if args.epochs > 0:
        args.steps = math.ceil(args.epochs * train.epoch_windows() / args.batch_size)
        epoch_stream = train.epoch_starts(random.Random(args.seed + 7))
    model = build(args, metadata["vocab_size"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1,
        fused=device.type == "cuda",
    )
    noise = torch.Generator(device=device).manual_seed(args.seed + 3)
    config = vars(args) | {
        "data": str(args.data), "out": str(args.out), "pos_emb": "rope",
        "parameters": sum(x.numel() for x in model.parameters()),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps(config), flush=True)

    model.train()
    record = None
    with GracefulStop() as stop:
        for step in range(1, args.steps + 1):
            begin = time.perf_counter()
            starts = ([next(epoch_stream) for _ in range(args.batch_size)] if epoch_stream
                      else train.random_starts(rng, args.batch_size))
            ids = train.batch(starts).to(device)
            with autocast():
                if args.model == "mtp":
                    loss = mtp_head_nll(model, ids, args.prompt, args.predict).mean()
                else:
                    loss = bd3_nll(model, ids, noise, args.prompt).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            progress = (step - args.warmup) / max(1, args.steps - args.warmup)
            lr = args.lr * (
                step / args.warmup if step <= args.warmup
                else 0.1 + 0.45 * (1 + math.cos(math.pi * progress))
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            if step % 100 == 0 or step == 1:
                rec = {"kind": "train", "step": step, "loss": float(loss), "lr": lr,
                       "grad_norm": float(norm), "seconds": time.perf_counter() - begin}
                append_record(run_dir / "metrics.jsonl", rec)
                print(json.dumps(rec), flush=True)
            if step % args.eval_every == 0 or step == args.steps or stop.requested:
                record = {"kind": "dev", "step": step} | evaluate(model, dev, args, device, autocast)
                append_record(run_dir / "metrics.jsonl", record)
                print(json.dumps({k: v for k, v in record.items() if "by_" not in k}), flush=True)
            if stop.requested:
                break
    (run_dir / "final.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    torch.save({"config": config, "model": model.state_dict()}, run_dir / "model.pt")


if __name__ == "__main__":
    main()
