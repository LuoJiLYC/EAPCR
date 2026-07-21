# Experiment 8: round-2 capacity, independent-support and PC controls

## Contents

- `data/`: fixed support, coverage and run-matrix records; `data/generated/` is created by `prepare`.
- `code/`: initial and confirmation implementations, dependencies and reproduction entry point.
- `results/`: merged run-level reference data, summaries, field dictionary and future reruns.
- `report/`: Chinese technical report in Markdown and self-contained HTML.

The initial run matrix contains:

1. `exp1_capacity_matched_controls`: matched MLP and matched residual-only controls; 400 runs.
2. `exp2_independent_support_coverage`: ten supports sampled independently of the designed permutation; 300 runs.
3. `exp3_pc_causal_screen`: designed/no/duplicate/deep/random PC controls on full and interaction paths; 350 runs.

The confirmation matrix adds five seeds to the PC screen: 350 runs. Total reference records: 1,400.

The final manuscript uses the capacity controls, independent-support results and valid full-path 10-seed PC controls. Interaction-path rows remain available for audit but are not treated as clean interaction-only evidence.

## Run

```powershell
python -m pip install -r .\code\requirements.txt
.\code\reproduce.ps1 -Action prepare
.\code\reproduce.ps1 -Action run
.\code\reproduce.ps1 -Action confirm
```

Run `prepare` before either execution phase. The complete reference result is `results/raw/remaining2_all_results_with_confirm.csv`.
