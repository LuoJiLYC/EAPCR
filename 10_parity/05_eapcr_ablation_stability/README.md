# Experiment 5: earlier EAPCR ablation and stability controls

## Contents

- `data/`: deterministic on-the-fly data specification; `data/generated/` is created by `prepare`.
- `code/`: experiment implementation, dependencies and reproduction entry point.
- `results/`: run-level reference data, summaries and future reruns.
- `report/`: Chinese technical report in Markdown and self-contained HTML.

- `K = {8,12}`.
- Training sizes: 100K, 200K and 500K.
- Adjacent and dispersed layouts, five supports per layout and ten seeds.
- Variants: full, no-PC, duplicate-original and deep-no-PC.
- Total: 2,400 runs.

These are historical stability/branch controls. The final manuscript uses later round-2 controls for its main PC and capacity statements.

## Run

```powershell
python -m pip install -r .\code\requirements.txt
.\code\reproduce.ps1 -Action prepare
.\code\reproduce.ps1 -Action run
```

Reference result: `results/raw/eapcr_ablation.csv`.
