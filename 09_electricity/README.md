# EAPCR electricity forecasting experiments

This directory is the self-contained execution package for the load and
electricity-price experiments. The packaged data, code, reference results,
server reproduction and checkpoints are kept separately so
that rerunning an experiment does not overwrite its provenance.

## Directory layout

```text
09_electricity/
├── load_prediction/          # code, data and results for load forecasting
├── price_prediction/         # code, data and results for price forecasting
├── results/server_20260720/  # independent RTX 4090 reproduction snapshot
├── scripts/                  # unified runner and verification entry point
└── environment.yml           # tested Python dependency versions
```

## Environment

The independent server run used Python 3.10.20, NumPy 2.2.6, pandas 2.3.3,
PyTorch 2.11.0+cu128 and two RTX 4090 GPUs. The existing server environment is
named `eapcr310`.

```bash
conda env create -f environment.yml
conda activate eapcr310
```

PyTorch GPU wheels depend on the host CUDA driver. When the exact `+cu128`
build is unavailable from the default pip index, install the matching PyTorch
build from the official PyTorch package index before running the experiments.

## Verify the package before running

```bash
python scripts/verify_reproduction.py
```

The verifier checks all packaged-data hashes, expected run counts, failed or
duplicate rows, five-seed aggregation, sample counts, and RMSE drift against
the independent server snapshot. The default acceptable drift is 3%.

## Run the experiments

Two GPUs, one task per GPU:

```bash
python scripts/run_all.py --force --parallel --load-device 0 --price-device 1
```

Single task or selected configuration:

```bash
python scripts/run_all.py --task load --seeds 0,1,2,3,4
python scripts/run_all.py --task price --config P10_dual_anchor_final --force
```

`--force` replaces only the requested `(config, seed)` rows. It does not append
duplicates. Run logs are written under `results/run_logs/<timestamp>/`.

## Results

- Active per-seed results: `<task>/results/raw/experiment_runs.csv`
- Active aggregated results: `<task>/results/summary.csv`
- Final checkpoints: `<task>/results/models/`
- Independent server snapshot: `results/server_20260720/`
The technical report defining labels, feature nodes, time splits, sample
counts, training settings, 168-hour metric aggregation, SHAPformer comparison
scope, weather-covariate assumptions, and the implemented EAPCR interaction is
archived outside the release in `20260720/报告/09_electricity/`.
