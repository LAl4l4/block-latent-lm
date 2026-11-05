#!/usr/bin/env bash
# 第 25 节：在 1 个 epoch 的底座（第 24 节）上重做 RLVR，设置同第 19 节（锚 0.3，判定窗口 slot 6–9，δ = 0.5，2000 步）。
# 一次只跑一个 GPU 任务，按顺序：训练 → A1 和依赖测试 → 两个评委的生成样本 → 给 Haiku 的 A1 样本（与第 21、23、24 节同一批上下文）。
# 在仓库根目录运行：bash stage3/scripts/run_epoch_rlvr.sh
set -e
PY=${PY:-/d/Code/venv313/Scripts/python.exe}
O=runs/schedule-mask-rl
BASE=runs/schedule-mask-1m/reverse8g8-ep1-s42
RUN=reverse8g8-ep1-s42-rlvr-d0.5-kl0.1-a0.3-s7
$PY -m stage3.two_stream.rlvr train --run $BASE --delta 0.5 --anchor 0.3 > $O/$RUN.log 2>&1
$PY -m stage3.two_stream.rlvr probe --runs $O/$RUN --out $O/probe-ep1.json > $O/probe-ep1.txt 2>&1
RUNS="schedule-mask-1m/reverse8g8-ep1-s42 schedule-mask-rl/$RUN"
$PY -m stage2.mask.sample_eval --root runs --runs $RUNS --judge schedule-mask/causal-s43 \
    --out $O/samples-ep1-s43.json > $O/samples-ep1-s43.log 2>&1
$PY -m stage2.mask.sample_eval --root runs --runs $RUNS --judge schedule-mask-wide-1m/causal-s42 \
    --out $O/samples-ep1-wide.json > $O/samples-ep1-wide.log 2>&1
$PY -m stage3.two_stream.rlaif make --split dev --seed 57 --contexts 50 --versions 0 --contexts-per-file 50 \
    --runs $O/$RUN --out runs/llm-judge/epoch1m-rlvr > runs/llm-judge/epoch1m-rlvr-make.log 2>&1
echo done
