#!/usr/bin/env bash
# 第 10 节：压平逐槽曲线的 RL（只训练 D + 对原模型的 KL），g8 和 g1 各一轮，然后评估。
# 在仓库根目录运行：bash stage3/scripts/run_rl_profile.sh
set -e
PY=${PY:-/d/Code/venv313/Scripts/python.exe}
R=runs/three-level
G8=reverse8g8-r8-zgroup-w1-cap4-s42
G1=reverse8-r8-zgroup-w1-cap4-s42
TAG=rl-tok-pv2-kl0.1-a1-s7
WIDE=runs/schedule-mask-wide-1m/causal-s42
for RUN in $G8 $G1; do
  $PY -m stage3.three_level.rl --run $R/$RUN --credit token --profile-lambda 2 --kl-base 0.1 \
      --steps 2000 > $R/$RUN-$TAG.log 2>&1
done
$PY -m stage3.three_level.samples --runs $G8-$TAG $G1-$TAG --z prior --out $R/samples-pv.json > $R/samples-pv.log 2>&1
$PY -m stage3.three_level.samples --runs $G8 $G8-rl-tok-jw4-a1-s7 $G8-$TAG $G1 $G1-$TAG --z prior \
    --judge $WIDE --out $R/samples-wide-judge.json > $R/samples-wide-judge.log 2>&1
$PY -m stage3.three_level.junction --run $R/$G8-$TAG --out $R/junction-pv.json > $R/junction-pv.txt 2>&1
echo done
