"""Teacher-forced dev CE of saved two-stream runs, with exactly the evaluation of stage2.mask.train.

Used for checkpoints that were not written by stage2.mask.train, such as the RL fine-tuned models in
runs/schedule-mask-rl: 4096 fixed development windows (seed 1042), steady state = generated blocks 2 and
later, per-slot CE in text order. Evaluating a stage2.mask.train run reproduces its final.json.

Usage (from the repository root):
  python -m stage3.two_stream.eval_ce --runs runs/schedule-mask-rl/<run> ... --out runs/<file>.json
"""


import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from common.data import Windows
from common.training import precision_context
from stage2.mask.sample_eval import load
from stage2.mask.train import evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", type=Path, required=True)
    p.add_argument("--data", type=Path, help="data directory with dev.bin (default: the run's own)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    device = torch.device(args.device)
    autocast = precision_context(device, "bf16")
    results = {}
    for run in args.runs:
        model, visible, c = load(run, device)
        data = args.data or Path(c["data"])
        length = c["prompt"] + c["blocks"] * c["block_size"]
        dev = Windows(data / "dev.bin", length)
        targets = torch.arange(c["prompt"], length, device=device)
        settings = SimpleNamespace(
            eval_windows=c.get("eval_windows", 4096), eval_batch_size=c.get("eval_batch_size", 128),
            blocks=c["blocks"], block_size=c["block_size"],
        )
        record = evaluate(model, dev, visible, targets, settings, device, autocast)
        results[run.as_posix()] = record
        print(run.as_posix(), json.dumps({k: v for k, v in record.items() if not isinstance(v, list)}),
              flush=True)
        del model
        torch.cuda.empty_cache()
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
