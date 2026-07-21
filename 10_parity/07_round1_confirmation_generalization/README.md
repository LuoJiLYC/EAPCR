# Experiment 7: round-1 confirmation and generalization boundary

## Contents

- `data/`: fixed positions, run matrix and environment record; `data/generated/` is created by `prepare`.
- `code/`: experiment implementation, dependencies and reproduction entry point.
- `results/`: run-level reference data, summaries, field dictionary and future reruns.
- `report/`: Chinese technical report in Markdown and self-contained HTML.

This folder contains three subexperiments from one pre-specified run matrix:

1. `exp1_independent_confirmation`: K=8 finite-data comparison at 5K, 10K, 20K and 30K; 1,200 runs.
2. `exp2_unseen_config_generalization`: disjoint active-bit configurations; 300 runs.
3. `exp3a_branch_attribution`: full, residual-only and interaction-only paths; 300 runs.

Total: 1,800 runs. The final manuscript uses subexperiments 1 and 2. The delivered interaction-only implementation is retained for audit but is not used as clean manuscript evidence.

## Run

```powershell
python -m pip install -r .\code\requirements.txt
.\code\reproduce.ps1 -Action prepare
.\code\reproduce.ps1 -Action run
```

Use `-Experiments exp1_independent_confirmation` or another exact experiment name to run only one subexperiment. Reference result: `results/raw/remaining_results_long_all.csv`.
