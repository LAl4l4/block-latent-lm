#!/usr/bin/env bash
# 第 11 节：KL 惩罚是不是瓶颈？g8、g1 各用 --kl-base 0.02 重跑（其余同第 10 节），再评估。
# 在仓库根目录运行：bash stage3/scripts/run_rl_kl.sh
set -e
PY=${PY:-/d/Code/venv313/Scripts/python.exe}
R=runs/three-level
G8=reverse8g8-r8-zgroup-w1-cap4-s42
G1=reverse8-r8-zgroup-w1-cap4-s42
WIDE=runs/schedule-mask-wide-1m/causal-s42
LOOSE=rl-tok-pv2-kl0.02-a1-s7
for RUN in $G8 $G1; do
  $PY -m stage3.three_level.rl --run $R/$RUN --credit token --profile-lambda 2 --kl-base 0.02 \
      --steps 2000 > $R/$RUN-$LOOSE.log 2>&1
done
$PY -m stage3.three_level.samples --runs $G8-$LOOSE $G1-$LOOSE --z prior --out $R/samples-kl002.json > $R/samples-kl002.log 2>&1
$PY -m stage3.three_level.samples --runs $G8-$LOOSE $G1-$LOOSE --z prior --judge $WIDE \
    --out $R/samples-kl002-wide.json > $R/samples-kl002-wide.log 2>&1
$PY -m stage3.three_level.junction --run $R/$G8-$LOOSE --out $R/junction-kl002.json > $R/junction-kl002.txt 2>&1
$PY -m stage3.three_level.junction --run $R/$G8-$LOOSE --judge $WIDE --out $R/junction-kl002-wide.json > $R/junction-kl002-wide.txt 2>&1
echo done
