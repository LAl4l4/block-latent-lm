#!/usr/bin/env bash
# 去掉 z 的对照：阶段 2 reverse8g8-s42 上的 RLVR（判定窗口 slot 6..9，δ = 0.5），再评估。
# 一次只跑一个 GPU 任务，按顺序：训练 → A1 和依赖测试 → 两个评委的生成样本 → 各 k 的接上率。
# 在仓库根目录运行：bash stage3/scripts/run_two_stream_rlvr.sh
set -e
PY=${PY:-/d/Code/venv313/Scripts/python.exe}
O=runs/schedule-mask-rl
BASE=runs/schedule-mask/reverse8g8-s42
RUN=reverse8g8-s42-rlvr-d0.5-kl0.1-a1-s7
$PY -m stage3.two_stream.rlvr train --run $BASE --delta 0.5 > $O/$RUN.log 2>&1
$PY -m stage3.two_stream.rlvr probe --runs $O/$RUN --out $O/probe-rlvr.json > $O/probe-rlvr.txt 2>&1
$PY -m stage2.mask.sample_eval --root runs --runs schedule-mask/reverse8g8-s42 schedule-mask-rl/$RUN \
    --judge schedule-mask/causal-s43 --out $O/samples-s43.json > $O/samples-s43.log 2>&1
$PY -m stage2.mask.sample_eval --root runs --runs schedule-mask/reverse8g8-s42 schedule-mask-rl/$RUN \
    --judge schedule-mask-wide-1m/causal-s42 --out $O/samples-wide.json > $O/samples-wide.log 2>&1
$PY -m stage3.two_stream.rlvr calibrate --run $O/$RUN > $O/calibrate-rlvr.txt 2>&1
echo done
