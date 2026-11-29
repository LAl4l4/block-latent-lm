#!/usr/bin/env bash
# 第 28 节：逐词倒序（reverse8，g = 1）在全量 TinyStories（prepared-1m）上跑 1 个 epoch，与第 24 节的
# reverse8g8-ep1 同规模、同预算，再做同样的评估。
# 一次只跑一个 GPU 任务，按顺序：训练 → 两个评委的生成样本 → A1 和依赖测试（top-p 1 / 0.9，g1 与 g8 同表）
# → 第 27 节实验 1 的填空条目（g1、g8、causal × top-p 1 / 0.9）。打分另外用本地模型（local_grade），
# 不能和这里的任何一步同时占 GPU。
# 在仓库根目录运行：bash stage3/scripts/run_g1_epoch.sh
set -e
PY=${PY:-/d/Code/venv313/Scripts/python.exe}
export PYTHONPATH=. PYTHONIOENCODING=utf-8
OUT=runs/schedule-mask-1m
RUN=reverse8-ep1-s42
if [ ! -f $OUT/$RUN/final.json ]; then
  $PY -m stage2.mask.train --schedule reverse --stagger 8 --data data/prepared-1m --epochs 1 \
      --out $OUT > $OUT-$RUN.log 2>&1
fi
RUNS="schedule-mask/reverse8-s42 schedule-mask-1m/$RUN schedule-mask-1m/reverse8g8-ep1-s42"
$PY -m stage2.mask.sample_eval --root runs --runs $RUNS --judge schedule-mask/causal-s43 \
    --out $OUT/samples-g1-s43.json > $OUT/samples-g1-s43.log 2>&1
$PY -m stage2.mask.sample_eval --root runs --runs $RUNS --judge schedule-mask-wide-1m/causal-s42 \
    --out $OUT/samples-g1-wide.json > $OUT/samples-g1-wide.log 2>&1
for P in 1.0 0.9; do
  $PY -m stage3.two_stream.rlvr probe --runs $OUT/$RUN $OUT/reverse8g8-ep1-s42 --top-p $P \
      --out runs/schedule-mask-rl/probe-g1-ep1-p$P.json > runs/schedule-mask-rl/probe-g1-ep1-p$P.txt 2>&1
done
$PY -m stage3.two_stream.fill_eval make1 --reverse $OUT/$RUN $OUT/reverse8g8-ep1-s42 \
    --causal $OUT/causal-ep1-s42 --out runs/llm-judge/g1-ep1 > runs/llm-judge/g1-ep1-make.log 2>&1
echo done
