#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
mkdir -p logs results

screen -S davis_orig5_g0 -dm bash -lc \
  "cd '$ROOT' && bash run_worker.sh 0 eapcr:47 eacr:47 eapcr:49 eacr:49 eapcr:51 > logs/worker_gpu0.log 2>&1"
screen -S davis_orig5_g1 -dm bash -lc \
  "cd '$ROOT' && bash run_worker.sh 1 eacr:48 eapcr:48 eacr:50 eapcr:50 eacr:51 > logs/worker_gpu1.log 2>&1"
screen -ls
