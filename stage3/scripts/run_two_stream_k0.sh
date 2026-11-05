#!/usr/bin/env bash
# 第 18 节：阶段 2 RLVR 只用 k = 0（前半段 8 个词每步都训练），δ 固定 0.5 与自适应（35% 分位）各一轮。
# 一次只跑一个 GPU 任务，按顺序：两轮训练 → A1 和依赖测试 → 两个评委的生成样本。
# 在仓库根目录运行：bash stage3/scripts/run_two_stream_k0.sh
set -e
PY=${PY:-/d/Code/venv313/Scripts/python.exe}
O=runs/schedule-mask-rl
BASE=runs/schedule-mask/reverse8g8-s42
FIXED=reverse8g8-s42-rlvr-k0-d0.5-kl0.1-a1-s7
ADAPT=reverse8g8-s42-rlvr-k0-d0.5-q0.35-kl0.1-a1-s7
$PY -m stage3.two_stream.rlvr train --run $BASE --keep 0 --delta 0.5 > $O/$FIXED.log 2>&1
$PY -m stage3.two_stream.rlvr train --run $BASE --keep 0 --delta 0.5 --delta-quantile 0.35 > $O/$ADAPT.log 2>&1
$PY -m stage3.two_stream.rlvr probe --runs $O/$FIXED $O/$ADAPT --out $O/probe-k0.json > $O/probe-k0.txt 2>&1
RUNS="schedule-mask/reverse8g8-s42 schedule-mask-rl/reverse8g8-s42-rlvr-d0.5-kl0.1-a1-s7 schedule-mask-rl/$FIXED schedule-mask-rl/$ADAPT"
$PY -m stage2.mask.sample_eval --root runs --runs $RUNS --judge schedule-mask/causal-s43 \
    --out $O/samples-k0-s43.json > $O/samples-k0-s43.log 2>&1
$PY -m stage2.mask.sample_eval --root runs --runs $RUNS --judge schedule-mask-wide-1m/causal-s42 \
    --out $O/samples-k0-wide.json > $O/samples-k0-wide.log 2>&1
echo done
