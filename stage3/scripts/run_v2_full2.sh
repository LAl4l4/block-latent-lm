#!/usr/bin/env bash
# Follow-up to run_v2_full.sh: forward8-ep1-s42 died after ~1100 steps with a transient CUDA
# "illegal memory access", so its partial directory is removed and the run is repeated; then the
# free samples of all six new one-epoch runs are drawn and judged (run_v2_full.sh could not, because
# forward8 was missing). One GPU job at a time.
set -u
cd "$(dirname "$0")/../.."
PY=/d/Code/venv313/Scripts/python.exe
export PYTHONPATH=. PYTHONIOENCODING=utf-8
OUT=runs/schedule-mask-1m

for name in forward8-ep1-s42 reverse16-ep1-s42 reverse0-ep1-s42 forward0-ep1-s42 landing-ep1-s42 delayed-ep1-s42; do
  if [ -f $OUT/$name/final.json ]; then echo "have $name"; continue; fi
  rm -rf $OUT/$name
  set -- $(case $name in
    forward8*)  echo --schedule forward --stagger 8 ;;
    reverse16*) echo --schedule reverse --stagger 16 ;;
    reverse0*)  echo --schedule reverse --stagger 0 ;;
    forward0*)  echo --schedule forward --stagger 0 ;;
    landing*)   echo --schedule landing ;;
    delayed*)   echo --schedule delayed ;;
  esac)
  $PY -m stage2.mask.train "$@" --data data/prepared-1m --epochs 1 --out $OUT > $OUT-$name.log 2>&1
done

NEW="schedule-mask-1m/forward8-ep1-s42 schedule-mask-1m/reverse16-ep1-s42 schedule-mask-1m/reverse0-ep1-s42"
NEW="$NEW schedule-mask-1m/forward0-ep1-s42 schedule-mask-1m/landing-ep1-s42 schedule-mask-1m/delayed-ep1-s42"
$PY -m stage2.mask.sample_eval --root runs --runs $NEW --judge schedule-mask/causal-s43 \
    --out $OUT/samples-full-s43.json > $OUT/samples-full-s43.log 2>&1
$PY -m stage2.mask.sample_eval --root runs --runs $NEW --judge schedule-mask-wide/causal-s42 \
    --out $OUT/samples-full-paperwide.json > $OUT/samples-full-paperwide.log 2>&1
echo done
