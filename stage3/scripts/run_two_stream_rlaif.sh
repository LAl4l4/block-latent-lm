#!/usr/bin/env bash
# 第 21 节：RLAIF。奖励 = 模仿 Haiku 打分的奖励模型（runs/llm-judge/label/reward_model.pt），锚 0.3，KL 0.1。
# 一次只跑一个 GPU 任务，按顺序：训练 → A1 和依赖测试 → 两个评委的生成样本 → 给 Haiku 的最终评估样本（dev）。
# 在仓库根目录运行：bash stage3/scripts/run_two_stream_rlaif.sh
set -e
PY=${PY:-/d/Code/venv313/Scripts/python.exe}
O=runs/schedule-mask-rl
BASE=runs/schedule-mask/reverse8g8-s42
RUN=reverse8g8-s42-rlaif-kl0.1-a0.3-s7
RLVR=reverse8g8-s42-rlvr-d0.5-kl0.1-a0.3-s7
$PY -m stage3.two_stream.rlvr train --run $BASE --delta 0.5 --anchor 0.3 \
    --reward-model runs/llm-judge/label/reward_model.pt > $O/$RUN.log 2>&1
$PY -m stage3.two_stream.rlvr probe --runs $O/$RUN --out $O/probe-rlaif.json > $O/probe-rlaif.txt 2>&1
RUNS="schedule-mask/reverse8g8-s42 schedule-mask-rl/$RLVR schedule-mask-rl/$RUN"
$PY -m stage2.mask.sample_eval --root runs --runs $RUNS --judge schedule-mask/causal-s43 \
    --out $O/samples-rlaif-s43.json > $O/samples-rlaif-s43.log 2>&1
$PY -m stage2.mask.sample_eval --root runs --runs $RUNS --judge schedule-mask-wide-1m/causal-s42 \
    --out $O/samples-rlaif-wide.json > $O/samples-rlaif-wide.log 2>&1
$PY -m stage3.two_stream.rlaif make --split dev --seed 57 --contexts 50 --versions 0 --contexts-per-file 50 \
    --runs $BASE $O/$RLVR $O/$RUN --out runs/llm-judge/final > runs/llm-judge/final-make.log 2>&1
echo done
