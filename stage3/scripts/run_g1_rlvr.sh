#!/usr/bin/env bash
# 第 29 节：在逐词倒序 1 个 epoch 的底座（第 28 节）上做 RLVR。设置同第 25 节（δ = 0.5、锚 0.3、KL 0.1、2000 步），
# 只换判定窗口：逐词倒序的断点在左缝 slot 0，窗口取整段重写 slot 0..7 加右边 slot 8、9（默认值）。
# 一次只跑一个 GPU 任务，按顺序：训练 → A1 和依赖测试（top-p 1 / 0.9）→ 两个评委的生成样本 → 填空条目（与第 27、28 节同一批上下文）。
# 在仓库根目录运行：bash stage3/scripts/run_g1_rlvr.sh
set -e
PY=${PY:-/d/Code/venv313/Scripts/python.exe}
export PYTHONPATH=. PYTHONIOENCODING=utf-8
O=runs/schedule-mask-rl
BASE=runs/schedule-mask-1m/reverse8-ep1-s42
RUN=reverse8-ep1-s42-rlvr-d0.5-kl0.1-a0.3-s7
$PY -m stage3.two_stream.rlvr train --run $BASE --delta 0.5 --anchor 0.3 > $O/$RUN.log 2>&1
for P in 1.0 0.9; do
  $PY -m stage3.two_stream.rlvr probe --runs $BASE $O/$RUN --top-p $P \
      --out $O/probe-g1-rlvr-p$P.json > $O/probe-g1-rlvr-p$P.txt 2>&1
done
RUNS="schedule-mask-1m/reverse8-ep1-s42 schedule-mask-rl/$RUN"
$PY -m stage2.mask.sample_eval --root runs --runs $RUNS --judge schedule-mask/causal-s43 \
    --out $O/samples-g1-rlvr-s43.json > $O/samples-g1-rlvr-s43.log 2>&1
$PY -m stage3.two_stream.fill_eval make1 --reverse $BASE $O/$RUN --causal runs/schedule-mask-1m/causal-ep1-s42 \
    --out runs/llm-judge/g1-rlvr > runs/llm-judge/g1-rlvr-make.log 2>&1
echo done
