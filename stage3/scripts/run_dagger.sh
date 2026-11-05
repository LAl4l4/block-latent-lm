#!/usr/bin/env bash
# DAgger（第 16 节）：k = 1..5 的写偏状态上，用自己的 best-of-32 当专家（先接上、再挑最通顺），SFT 1000 步。
# 一次只跑一个 GPU 任务，按顺序：采数据 → SFT → 两个评委的样本 → 接合处 → 依赖测试 → 各 k 的成功率。
# 在仓库根目录运行：bash stage3/scripts/run_dagger.sh
set -e
PY=${PY:-/d/Code/venv313/Scripts/python.exe}
R=runs/three-level
BASE=reverse8g8-r8-zgroup-w1-cap4-s42
DATA=$R/dagger-data-cap4.pt
RUN=$BASE-dagger-dagger-data-cap4-a1-s7
WIDE=runs/schedule-mask-wide-1m/causal-s42
$PY -m stage3.three_level.dagger collect --run $R/$BASE --out $DATA > $R/dagger-collect.log 2>&1
$PY -m stage3.three_level.dagger train --run $R/$BASE --data $DATA > $R/$RUN.log 2>&1
$PY -m stage3.three_level.samples --runs $RUN --z prior --out $R/samples-dagger.json > $R/samples-dagger.log 2>&1
$PY -m stage3.three_level.samples --runs $RUN --z prior --judge $WIDE --out $R/samples-dagger-wide.json \
    > $R/samples-dagger-wide.log 2>&1
$PY -m stage3.three_level.junction --run $R/$RUN --out $R/junction-dagger.json > $R/junction-dagger.txt 2>&1
$PY -m stage3.three_level.junction --run $R/$RUN --judge $WIDE --out $R/junction-dagger-wide.json \
    > $R/junction-dagger-wide.txt 2>&1
$PY -m stage3.three_level.dependence --runs $BASE $RUN --out $R/dependence-dagger.json > $R/dependence-dagger.txt 2>&1
$PY -m stage3.three_level.rlvr --run $R/$RUN --calibrate 16 > $R/calibrate-dagger.txt 2>&1
echo done
