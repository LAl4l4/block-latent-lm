#!/usr/bin/env bash
# 第 26 节：验证器太弱了吗？在 1 个 epoch 的底座上重做 RLVR，奖励换成 512×8、全量数据训练的从左往右模型
# （schedule-mask-wide-1m/causal-s42），其余设置同第 25 节（锚 0.3，判定窗口 slot 6–9，δ = 0.5，2000 步）。
# 注意：wide 评委因此不再独立，评估以 s43 和 Haiku 为准。
# 一次只跑一个 GPU 任务，按顺序：训练 → A1 和依赖测试 → 两个评委的生成样本 → 给 Haiku 的 A1 样本（与第 21–25 节同一批上下文）。
# 在仓库根目录运行：bash stage3/scripts/run_epoch_rlvr_wide.sh
set -e
PY=${PY:-/d/Code/venv313/Scripts/python.exe}
O=runs/schedule-mask-rl
BASE=runs/schedule-mask-1m/reverse8g8-ep1-s42
RUN=reverse8g8-ep1-s42-rlvr-d0.5-vwide-kl0.1-a0.3-s7
$PY -m stage3.two_stream.rlvr train --run $BASE --reward runs/schedule-mask-wide-1m/causal-s42 \
    --delta 0.5 --anchor 0.3 --tag=-vwide > $O/$RUN.log 2>&1
$PY -m stage3.two_stream.rlvr probe --runs $O/$RUN --out $O/probe-ep1-vwide.json > $O/probe-ep1-vwide.txt 2>&1
RUNS="schedule-mask-rl/$RUN"
$PY -m stage2.mask.sample_eval --root runs --runs $RUNS --judge schedule-mask/causal-s43 \
    --out $O/samples-ep1-vwide-s43.json > $O/samples-ep1-vwide-s43.log 2>&1
$PY -m stage2.mask.sample_eval --root runs --runs $RUNS --judge schedule-mask-wide-1m/causal-s42 \
    --out $O/samples-ep1-vwide-wide.json > $O/samples-ep1-vwide-wide.log 2>&1
$PY -m stage3.two_stream.rlaif make --split dev --seed 57 --contexts 50 --versions 0 --contexts-per-file 50 \
    --runs $O/$RUN --out runs/llm-judge/epoch1m-rlvr-wide > runs/llm-judge/epoch1m-rlvr-wide-make.log 2>&1
echo done
