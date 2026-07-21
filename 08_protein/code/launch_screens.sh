#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
LOG_DIR="${LOG_DIR:-$ROOT/results/reproduction_logs}"
mkdir -p "$LOG_DIR" "${OUTPUT_DIR:-$ROOT/results/reproduced}"

screen -S davis_orig5_g0 -dm bash -lc \
  "cd '$ROOT' && bash code/run_worker.sh 0 eapcr:47 eacr:47 eapcr:49 eacr:49 eapcr:51 > '$LOG_DIR/worker_gpu0.log' 2>&1"
screen -S davis_orig5_g1 -dm bash -lc \
  "cd '$ROOT' && bash code/run_worker.sh 1 eacr:48 eapcr:48 eacr:50 eapcr:50 eacr:51 > '$LOG_DIR/worker_gpu1.log' 2>&1"
screen -ls
