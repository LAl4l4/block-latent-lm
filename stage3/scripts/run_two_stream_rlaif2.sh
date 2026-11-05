#!/usr/bin/env bash
# 第 22 节：RLAIF 第 2 轮。奖励模型用两轮 Haiku 标注（label + label2）重训；KL 0.5，近距离重复惩罚 0.1，锚 0.3。
# 一次只跑一个 GPU 任务，按顺序：训练 → A1 和依赖测试 → 两个评委的生成样本 → 最终评估样本（与第 21 节同一批 dev 上下文）。
# 在仓库根目录运行：bash stage3/scripts/run_two_stream_rlaif2.sh
set -e
PY=${PY:-/d/Code/venv313/Scripts/python.exe}
O=runs/schedule-mask-rl
BASE=runs/schedule-mask/reverse8g8-s42
RLVR=reverse8g8-s42-rlvr-d0.5-kl0.1-a0.3-s7
RUN=reverse8g8-s42-rlaif-rep0.1-r2-kl0.5-a0.3-s7
$PY -m stage3.two_stream.rlvr train --run $BASE --delta 0.5 --anchor 0.3 --kl-base 0.5 --rep-penalty 0.1 \
    --tag=-r2 --reward-model runs/llm-judge/label2/reward_model.pt > $O/$RUN.log 2>&1
$PY -m stage3.two_stream.rlvr probe --runs $O/$RUN --out $O/probe-rlaif2.json > $O/probe-rlaif2.txt 2>&1
RUNS="schedule-mask/reverse8g8-s42 schedule-mask-rl/$RLVR schedule-mask-rl/$RUN"
$PY -m stage2.mask.sample_eval --root runs --runs $RUNS --judge schedule-mask/causal-s43 \
    --out $O/samples-rlaif2-s43.json > $O/samples-rlaif2-s43.log 2>&1
$PY -m stage2.mask.sample_eval --root runs --runs $RUNS --judge schedule-mask-wide-1m/causal-s42 \
    --out $O/samples-rlaif2-wide.json > $O/samples-rlaif2-wide.log 2>&1
# 与第 21 节同一个种子和同一批上下文：原模型和 RLVR 的输出与上次相同，沿用上次的 Haiku 分数。
$PY -m stage3.two_stream.rlaif make --split dev --seed 57 --contexts 50 --versions 0 --contexts-per-file 50 \
    --runs $BASE $O/$RLVR $O/$RUN --out runs/llm-judge/final2 > runs/llm-judge/final2-make.log 2>&1
echo done
