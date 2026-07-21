# Experiment 3: pure-parity Transformer controls

## Contents

- `data/`: deterministic on-the-fly data specification; `data/generated/` is created by `prepare`.
- `code/`: experiment implementation, dependencies and reproduction entry point.
- `results/`: run-level reference data, summaries and future reruns.
- `report/`: Chinese technical report in Markdown and self-contained HTML.

This experiment keeps the target as pure parity and varies Transformer depth, head count, learning rate and training duration.

- Suites: `T3_transformer_hparam` and `T4_transformer_long_training`.
- Total: 1,290 runs.

Its purpose is to test whether the pure-parity failure in Experiment 1 is explained by an obvious hyperparameter or training-duration choice.

## Run

```powershell
python -m pip install -r .\code\requirements.txt
.\code\reproduce.ps1 -Action prepare
.\code\reproduce.ps1 -Action run
```

Reference result: `results/raw/t3_t4_transformer_controls.csv`.
