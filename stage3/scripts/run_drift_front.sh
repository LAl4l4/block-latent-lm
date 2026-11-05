#!/usr/bin/env bash
# 有针对性的 robust（--drift-front 0.5）：与 cap4 基础模型同配置、同种子从零训练，再评估。
# 在仓库根目录运行：bash stage3/scripts/run_drift_front.sh
set -e
PY=${PY:-/d/Code/venv313/Scripts/python.exe}
R=runs/three-level
BASE=reverse8g8-r8-zgroup-w1-cap4-s42
RUN=reverse8g8-r8-zgroup-w1-cap4-drift0.5-s42
WIDE=runs/schedule-mask-wide-1m/causal-s42
$PY -m stage3.three_level.train --schedule reverse --stagger 8 --segment 8 --capacity 4 \
    --drift-front 0.5 > $R/$RUN.log 2>&1
$PY -m stage3.three_level.samples --runs $RUN --z prior --out $R/samples-drift.json > $R/samples-drift.log 2>&1
$PY -m stage3.three_level.samples --runs $RUN --z prior --judge $WIDE --out $R/samples-drift-wide.json \
    > $R/samples-drift-wide.log 2>&1
$PY -m stage3.three_level.junction --run $R/$RUN --out $R/junction-drift.json > $R/junction-drift.txt 2>&1
$PY -m stage3.three_level.junction --run $R/$RUN --judge $WIDE --out $R/junction-drift-wide.json \
    > $R/junction-drift-wide.txt 2>&1
$PY -m stage3.three_level.dependence --runs $BASE $RUN --out $R/dependence-drift.json > $R/dependence-drift.txt 2>&1
echo done
