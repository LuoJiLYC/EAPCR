# Experiment 6: P1 EAPCR-kernel and MLP comparison

## Contents

- `data/`: deterministic on-the-fly data specification; `data/generated/` is created by `prepare`.
- `code/`: experiment implementation, dependencies and reproduction entry point.
- `results/`: run-level reference data, summaries and future reruns.
- `report/`: Chinese technical report in Markdown and self-contained HTML.

- `K = {8,12}`.
- Training sizes: 10K, 50K and 100K.
- Adjacent and PC-aligned dispersed layouts.
- Five supports per layout and five seeds.
- Conditions: EAPCR kernels 3, 5, 7 and 12, plus MLP.
- Total: 1,500 runs.

The final manuscript uses this experiment primarily for kernel-sensitivity assessment, not for a post-hoc best-kernel superiority claim.

## Run

```powershell
python -m pip install -r .\code\requirements.txt
.\code\reproduce.ps1 -Action prepare
.\code\reproduce.ps1 -Action run
```

Reference result: `results/raw/p1_eapcr_mlp_kernel.csv`.
