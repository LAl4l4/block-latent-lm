#!/usr/bin/env bash
# 第 19 节：锚损失是不是把模型拉回 teacher forcing 的行为？第 17 节的设置只改锚权重：0.3 和 0。
# 一次只跑一个 GPU 任务，按顺序：两轮训练 → A1 和依赖测试 → 两个评委的生成样本。
# 在仓库根目录运行：bash stage3/scripts/run_two_stream_anchor.sh
set -e
PY=${PY:-/d/Code/venv313/Scripts/python.exe}
O=runs/schedule-mask-rl
BASE=runs/schedule-mask/reverse8g8-s42
for A in 0.3 0; do
  $PY -m stage3.two_stream.rlvr train --run $BASE --delta 0.5 --anchor $A \
      > $O/reverse8g8-s42-rlvr-d0.5-kl0.1-a$A-s7.log 2>&1
done
$PY -m stage3.two_stream.rlvr probe --runs $O/reverse8g8-s42-rlvr-d0.5-kl0.1-a0.3-s7 \
    $O/reverse8g8-s42-rlvr-d0.5-kl0.1-a0-s7 --out $O/probe-anchor.json > $O/probe-anchor.txt 2>&1
RUNS="schedule-mask/reverse8g8-s42 schedule-mask-rl/reverse8g8-s42-rlvr-d0.5-kl0.1-a1-s7"
RUNS="$RUNS schedule-mask-rl/reverse8g8-s42-rlvr-d0.5-kl0.1-a0.3-s7 schedule-mask-rl/reverse8g8-s42-rlvr-d0.5-kl0.1-a0-s7"
$PY -m stage2.mask.sample_eval --root runs --runs $RUNS --judge schedule-mask/causal-s43 \
    --out $O/samples-anchor-s43.json > $O/samples-anchor-s43.log 2>&1
$PY -m stage2.mask.sample_eval --root runs --runs $RUNS --judge schedule-mask-wide-1m/causal-s42 \
    --out $O/samples-anchor-wide.json > $O/samples-anchor-wide.log 2>&1
echo done
