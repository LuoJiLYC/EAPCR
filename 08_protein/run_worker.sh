#!/usr/bin/env bash
set -euo pipefail

GPU="$1"
shift
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
mkdir -p logs results

for task in "$@"; do
  model="${task%%:*}"
  seed="${task##*:}"
  result="results/${model}/seed_${seed}/final_metrics.json"
  if [ -f "$result" ]; then
    echo "SKIP completed ${model} seed ${seed}"
    continue
  fi
  echo "START $(date -Iseconds) ${model} seed ${seed} GPU ${GPU}"
  /home/gongchengxueyuan/miniconda3/bin/conda run \
    -n gpt-oss --no-capture-output \
    python train_seed.py \
      --model "$model" --seed "$seed" --gpu "$GPU" \
      --epochs 2000 --batch-size 128 \
      --learning-rate 0.0002 --weight-decay 0 --dropout 0.4 \
      2>&1 | tee "logs/${model}_seed_${seed}.log"
  echo "DONE $(date -Iseconds) ${model} seed ${seed} GPU ${GPU}"
  /home/gongchengxueyuan/miniconda3/bin/conda run \
    -n gpt-oss python summarize.py
done
