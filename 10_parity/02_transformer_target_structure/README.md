# Experiment 2: Transformer target-structure contrast

## Contents

- `data/`: deterministic on-the-fly data specification; `data/generated/` is created by `prepare`.
- `code/`: experiment implementation, dependencies and reproduction entry point.
- `results/`: run-level reference data, summaries and future reruns.
- `report/`: Chinese technical report in Markdown and self-contained HTML.

The feature-token Transformer is evaluated on a pairwise-factorized target:

`Y = XOR_j (X[a_j] AND X[b_j])`.

The model family is kept comparable to Experiment 1; the data-generating target changes from irreducible pure parity to a target with explicit pairwise intermediate components.

- `K = {4,8,12}`.
- Eight training sizes.
- Two layouts, five supports per layout and three seeds.
- Transformer only.
- Total: 720 runs.

## Run

```powershell
python -m pip install -r .\code\requirements.txt
.\code\reproduce.ps1 -Action prepare
.\code\reproduce.ps1 -Action run
```

Reference result: `results/raw/t2_pairwise_transformer.csv`.
