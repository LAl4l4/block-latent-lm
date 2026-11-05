#!/usr/bin/env bash
# 第 24 节：256×6 的 reverse8g8 在全量 TinyStories（prepared-1m，约 2.2 亿 token）上无放回完整跑 1 个 epoch，再评估。
# 一次只跑一个 GPU 任务，按顺序：训练 → 两个评委的生成样本 → A1 和依赖测试 → 给 Haiku 的 A1 样本（与第 21、23 节同一批上下文）。
# 在仓库根目录运行：bash stage3/scripts/run_epoch_1m.sh
set -e
PY=${PY:-/d/Code/venv313/Scripts/python.exe}
OUT=runs/schedule-mask-1m
RUN=reverse8g8-ep1-s42
$PY -m stage2.mask.train --schedule reverse --stagger 8 --segment 8 --data data/prepared-1m --epochs 1 \
    --out $OUT > $OUT-$RUN.log 2>&1
RUNS="schedule-mask/reverse8g8-s42 schedule-mask-long/reverse8g8-s42 schedule-mask-1m/$RUN"
$PY -m stage2.mask.sample_eval --root runs --runs $RUNS --judge schedule-mask/causal-s43 \
    --out $OUT/samples-s43.json > $OUT/samples-s43.log 2>&1
$PY -m stage2.mask.sample_eval --root runs --runs $RUNS --judge schedule-mask-wide-1m/causal-s42 \
    --out $OUT/samples-wide.json > $OUT/samples-wide.log 2>&1
$PY -m stage3.two_stream.rlvr probe --runs $OUT/$RUN --out $OUT/probe.json > $OUT/probe.txt 2>&1
$PY -m stage3.two_stream.rlaif make --split dev --seed 57 --contexts 50 --versions 0 --contexts-per-file 50 \
    --runs $OUT/$RUN --out runs/llm-judge/epoch1m > runs/llm-judge/epoch1m-make.log 2>&1
echo done
