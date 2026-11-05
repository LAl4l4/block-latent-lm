#!/usr/bin/env bash
# RLVR（第 14 节）：A1 设置、从写偏的前缀出发、接上了奖励 1，δ = 0.5（由 --calibrate 选出）。
# 一次只跑一个 GPU 任务，按顺序：训练 → 两个评委的样本 → 接合处 → 依赖测试。
# 在仓库根目录运行：bash stage3/scripts/run_rlvr.sh
set -e
PY=${PY:-/d/Code/venv313/Scripts/python.exe}
R=runs/three-level
BASE=reverse8g8-r8-zgroup-w1-cap4-s42
RUN=$BASE-rlvr-d0.5-kl0.1-a1-s7
WIDE=runs/schedule-mask-wide-1m/causal-s42
$PY -m stage3.three_level.rlvr --run $R/$BASE --delta 0.5 > $R/$RUN.log 2>&1
$PY -m stage3.three_level.samples --runs $RUN --z prior --out $R/samples-rlvr.json > $R/samples-rlvr.log 2>&1
$PY -m stage3.three_level.samples --runs $RUN --z prior --judge $WIDE --out $R/samples-rlvr-wide.json \
    > $R/samples-rlvr-wide.log 2>&1
$PY -m stage3.three_level.junction --run $R/$RUN --out $R/junction-rlvr.json > $R/junction-rlvr.txt 2>&1
$PY -m stage3.three_level.junction --run $R/$RUN --judge $WIDE --out $R/junction-rlvr-wide.json \
    > $R/junction-rlvr-wide.txt 2>&1
$PY -m stage3.three_level.dependence --runs $BASE $RUN --out $R/dependence-rlvr.json > $R/dependence-rlvr.txt 2>&1
echo done
