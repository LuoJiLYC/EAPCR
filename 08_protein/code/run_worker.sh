#!/usr/bin/env bash
set -euo pipefail

GPU="$1"
shift
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
DATA_DIR="${DATA_DIR:-$ROOT/data}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/results/reproduced}"
LOG_DIR="${LOG_DIR:-$ROOT/results/reproduction_logs}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-eapcr310}"
CONDA_BIN="${CONDA_BIN:-}"

if [[ -z "$CONDA_BIN" ]]; then
  if command -v conda >/dev/null 2>&1; then
    CONDA_BIN="$(command -v conda)"
  elif [[ -x /mnt/data/anaconda3/bin/conda ]]; then
    CONDA_BIN=/mnt/data/anaconda3/bin/conda
  else
    echo "ERROR: conda not found; set CONDA_BIN explicitly" >&2
    exit 2
  fi
fi

mkdir -p "$LOG_DIR" "$OUTPUT_DIR"

for task in "$@"; do
  model="${task%%:*}"
  seed="${task##*:}"
  result="$OUTPUT_DIR/${model}/seed_${seed}/final_metrics.json"
  if [ -f "$result" ]; then
    echo "SKIP completed ${model} seed ${seed}"
    continue
  fi
  echo "START $(date -Iseconds) ${model} seed ${seed} GPU ${GPU}"
  "$CONDA_BIN" run \
    -n "$CONDA_ENV_NAME" --no-capture-output \
    python "$ROOT/code/train_seed.py" \
      --model "$model" --seed "$seed" --gpu "$GPU" \
      --data-dir "$DATA_DIR" --output-dir "$OUTPUT_DIR" \
      --epochs 2000 --batch-size 128 \
      --learning-rate 0.0002 --weight-decay 0 --dropout 0.4 \
      2>&1 | tee "$LOG_DIR/${model}_seed_${seed}.log"
  echo "DONE $(date -Iseconds) ${model} seed ${seed} GPU ${GPU}"
  "$CONDA_BIN" run -n "$CONDA_ENV_NAME" \
    python "$ROOT/code/summarize.py" --results-dir "$OUTPUT_DIR"
done
