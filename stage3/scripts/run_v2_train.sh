#!/usr/bin/env bash
# 论文 v2 的补充训练（2026-11-06），在 run_v2_fill.sh 之后运行；一次只跑一个 GPU 任务。
# 1. order-only 的 \sfill（reverse16g8，s = L，不丢任何依赖）1 个 epoch：按论文的严格定义量 1 个 epoch 的排序代价
# 2. 第二个种子：reverse8g8、reverse8 各 1 个 epoch（seed 43）
# 3. 新模型的自由生成（s43、wide 两个评委，同 samples-*.json 协议）和 A1 探针（top-p 1 / 0.9）
# 每次训练约 1 小时；已经训练完的跳过。在仓库根目录运行：bash stage3/scripts/run_v2_train.sh
set -e
PY=${PY:-/d/Code/venv313/Scripts/python.exe}
export PYTHONPATH=. PYTHONIOENCODING=utf-8
OUT=runs/schedule-mask-1m
train() {  # $1 = 运行名，其余 = train 参数
  local name=$1; shift
  if [ ! -f $OUT/$name/final.json ]; then
    $PY -m stage2.mask.train "$@" --data data/prepared-1m --epochs 1 --out $OUT > $OUT-$name.log 2>&1
  fi
}
train reverse16g8-ep1-s42 --schedule reverse --stagger 16 --segment 8
train reverse8g8-ep1-s43 --schedule reverse --stagger 8 --segment 8 --seed 43
train reverse8-ep1-s43 --schedule reverse --stagger 8 --seed 43
RUNS="schedule-mask-1m/reverse16g8-ep1-s42 schedule-mask-1m/reverse8g8-ep1-s43 schedule-mask-1m/reverse8-ep1-s43"
$PY -m stage2.mask.sample_eval --root runs --runs $RUNS --judge schedule-mask/causal-s43 \
    --out $OUT/samples-v2-s43.json > $OUT/samples-v2-s43.log 2>&1
$PY -m stage2.mask.sample_eval --root runs --runs $RUNS --judge schedule-mask-wide-1m/causal-s42 \
    --out $OUT/samples-v2-wide.json > $OUT/samples-v2-wide.log 2>&1
for P in 1.0 0.9; do
  $PY -m stage3.two_stream.rlvr probe --runs $OUT/reverse8-ep1-s43 $OUT/reverse8g8-ep1-s43 --top-p $P \
      --out runs/schedule-mask-rl/probe-s43-ep1-p$P.json > runs/schedule-mask-rl/probe-s43-ep1-p$P.txt 2>&1
done
echo done
