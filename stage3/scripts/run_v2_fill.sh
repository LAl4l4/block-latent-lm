#!/usr/bin/env bash
# 论文 v2 的补充实验（2026-11-06），一次只跑一个 GPU 任务，按顺序：
# 1. causal 1 个 epoch 的自由生成（与 samples-s43 / samples-wide 同协议：512 个 prompt，T = 1，seed 2042）
# 2. 60 个新上下文（seed 59）× {真实, causal, g8, g1}，全部 top-p 0.9，给 Haiku 的条目
# 在仓库根目录运行：bash stage3/scripts/run_v2_fill.sh
set -e
PY=${PY:-/d/Code/venv313/Scripts/python.exe}
export PYTHONPATH=. PYTHONIOENCODING=utf-8
OUT=runs/schedule-mask-1m
$PY -m stage2.mask.sample_eval --root runs --runs schedule-mask-1m/causal-ep1-s42 --judge schedule-mask/causal-s43 \
    --out $OUT/samples-causal-s43.json > $OUT/samples-causal-s43.log 2>&1
$PY -m stage2.mask.sample_eval --root runs --runs schedule-mask-1m/causal-ep1-s42 --judge schedule-mask-wide-1m/causal-s42 \
    --out $OUT/samples-causal-wide.json > $OUT/samples-causal-wide.log 2>&1
$PY -m stage3.two_stream.fill_eval make1 --reverse $OUT/reverse8-ep1-s42 $OUT/reverse8g8-ep1-s42 \
    --causal $OUT/causal-ep1-s42 --top-p 0.9 --contexts 60 --seed 59 --per-file 400 \
    --out runs/llm-judge/g1g8-60 > runs/llm-judge/g1g8-60-make.log 2>&1
echo done
