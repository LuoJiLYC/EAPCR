# Experiment 4: XGBoost depth boundary

## Contents

- `data/`: deterministic on-the-fly data specification; `data/generated/` is created by `prepare`.
- `code/`: experiment implementation, dependencies and reproduction entry point.
- `results/`: run-level reference data, summaries and future reruns.
- `report/`: Chinese technical report in Markdown and self-contained HTML.

This experiment keeps the pure-parity task and evaluates XGBoost maximum depths 4, 8, 12 and 15 across parity orders, layouts and training sizes.

- Suite: `E6_xgboost_depth_sweep`.
- Total: 1,200 runs.

## Run

```powershell
python -m pip install -r .\code\requirements.txt
.\code\reproduce.ps1 -Action prepare
.\code\reproduce.ps1 -Action run
```

Reference result: `results/raw/xgb_depth_sweep.csv`.
