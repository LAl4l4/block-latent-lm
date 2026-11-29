#!/usr/bin/env bash
# Paper v2: fully trained (one epoch on 1M stories) versions of every schedule in Table 2, the
# teacher-forced CE and samples of the RL fine-tuned models, and samples of the new runs.
# Runs one GPU job at a time. Finished runs (final.json present) are skipped, so the script can be rerun.
set -u
cd "$(dirname "$0")/../.."
PY=/d/Code/venv313/Scripts/python.exe
export PYTHONPATH=. PYTHONIOENCODING=utf-8
OUT=runs/schedule-mask-1m
RL_G1=schedule-mask-rl/reverse8-ep1-s42-rlvr-d0.5-kl0.1-a0.3-s7
RL_G8=schedule-mask-rl/reverse8g8-ep1-s42-rlvr-d0.5-kl0.1-a0.3-s7

# 1. Teacher-forced CE of the fine-tuned models; their bases are included as a check against final.json.
$PY -m stage3.two_stream.eval_ce \
    --runs $OUT/reverse8-ep1-s42 runs/$RL_G1 $OUT/reverse8g8-ep1-s42 runs/$RL_G8 \
    --out $OUT/ce-rl.json > $OUT/ce-rl.log 2>&1

# 2. Free samples of the fine-tuned models under the two judges of the paper.
$PY -m stage2.mask.sample_eval --root runs --runs $RL_G1 $RL_G8 --judge schedule-mask/causal-s43 \
    --out $OUT/samples-rl-s43.json > $OUT/samples-rl-s43.log 2>&1
$PY -m stage2.mask.sample_eval --root runs --runs $RL_G1 $RL_G8 --judge schedule-mask-wide/causal-s42 \
    --out $OUT/samples-rl-paperwide.json > $OUT/samples-rl-paperwide.log 2>&1

# 3. One-epoch training of the schedules that only had 5000-step versions.
train() {
  name=$1; shift
  if [ -f $OUT/$name/final.json ]; then echo "skip $name"; return; fi
  $PY -m stage2.mask.train "$@" --data data/prepared-1m --epochs 1 --out $OUT > $OUT-$name.log 2>&1
}
train forward8-ep1-s42  --schedule forward --stagger 8
train reverse16-ep1-s42 --schedule reverse --stagger 16
train reverse0-ep1-s42  --schedule reverse --stagger 0
train forward0-ep1-s42  --schedule forward --stagger 0
train landing-ep1-s42   --schedule landing
train delayed-ep1-s42   --schedule delayed

# 4. Free samples of the new runs under the two judges.
NEW="schedule-mask-1m/forward8-ep1-s42 schedule-mask-1m/reverse16-ep1-s42 schedule-mask-1m/reverse0-ep1-s42"
NEW="$NEW schedule-mask-1m/forward0-ep1-s42 schedule-mask-1m/landing-ep1-s42 schedule-mask-1m/delayed-ep1-s42"
$PY -m stage2.mask.sample_eval --root runs --runs $NEW --judge schedule-mask/causal-s43 \
    --out $OUT/samples-full-s43.json > $OUT/samples-full-s43.log 2>&1
$PY -m stage2.mask.sample_eval --root runs --runs $NEW --judge schedule-mask-wide/causal-s42 \
    --out $OUT/samples-full-paperwide.json > $OUT/samples-full-paperwide.log 2>&1
echo done
