# Experiment 1: common pure-parity model-family comparison

## Contents

- `data/`: fixed support, run-matrix and environment records; `data/generated/` is created by `prepare`.
- `code/`: experiment implementation, dependencies and the reproduction entry point.
- `results/raw/`: immutable run-level reference result; `results/reproduced/` receives reruns.
- `report/`: Chinese technical report in Markdown and self-contained HTML.

## Design

- Inputs: complete `2^20` binary truth table.
- Label: `Y = XOR(active K bits)`.
- `K = {1,2,3,4,8,12}`.
- Training sizes: `500, 1000, 5000, 10000, 50000, 100000, 200000, 500000`.
- Five supports per layout and three split/model seeds.
- `K=1` uses `single`; `K>1` uses `fixed_adj` and `fixed_nonadj`.
- Models: EAPCR, MLP, CNN1D-k12, feature-token Transformer and XGBoost-d15.
- Total: 55 tasks x 8 sizes x 3 seeds x 5 models = 6,600 runs.

For a fixed seed, all training sizes and models share the same held-out test rows. Validation is used for early stopping and checkpoint selection.

## Run

```powershell
python -m pip install -r .\code\requirements.txt
.\code\reproduce.ps1 -Action prepare
.\code\reproduce.ps1 -Action run -ShardCount 1 -ShardIndex 0
```

Production reruns should use multiple shards. Generated data are written to `data/generated/`, rerun results to `results/reproduced/`, and the reference result is `results/raw/results_long_all.csv`.
