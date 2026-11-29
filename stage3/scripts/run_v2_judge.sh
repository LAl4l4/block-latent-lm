#!/usr/bin/env bash
# 论文 v2：用论文附录 F 表 cross 的评委（runs/schedule-mask-wide/causal-s42，31.5M，真实文本 1.81）
# 给 1 个 epoch 的模型打分，使"样本里的排序代价"能和论文 20k 步的 0.70 直接比较。
# 在 run_v2_train.sh 之后运行（一次只跑一个 GPU 任务）：bash stage3/scripts/run_v2_judge.sh
set -e
PY=${PY:-/d/Code/venv313/Scripts/python.exe}
export PYTHONPATH=. PYTHONIOENCODING=utf-8
OUT=runs/schedule-mask-1m
RUNS="schedule-mask-1m/causal-ep1-s42 schedule-mask-1m/reverse8g8-ep1-s42 schedule-mask-1m/reverse8-ep1-s42"
RUNS="$RUNS schedule-mask-1m/reverse16g8-ep1-s42 schedule-mask-1m/reverse8g8-ep1-s43 schedule-mask-1m/reverse8-ep1-s43"
$PY -m stage2.mask.sample_eval --root runs --runs $RUNS --judge schedule-mask-wide/causal-s42 \
    --out $OUT/samples-paperwide.json > $OUT/samples-paperwide.log 2>&1
echo done
