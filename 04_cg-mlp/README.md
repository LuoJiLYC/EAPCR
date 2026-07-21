# CG-MLP CIFAR-10 experiment

This directory is the organized, reproducible package for the CG-MLP experiment on four-level, reindexed CIFAR-10 features.

## Directory map

```text
04_cg-mlp/
├── data/       # fixed train/test image folders and data documentation
├── code/       # model implementations, audit utilities and plotting code
├── results/    # curated tables, final figures and downloaded raw new results
```

The technical report, figure contract, QA notes, and checksums are archived
outside the GitHub release in `20260720/报告/04_cg-mlp/`.

Historical per-method output folders remain under `code/<method>/results/` so that the original scripts and relative paths are not broken. Curated outputs and all newly produced Random CG-MLP results are indexed under `results/`.

## Main commands

Run from this directory:

```powershell
python code\audit_experiment.py
python code\visualization\plot_updated_results.py
```

The plotting script reads only the reviewed tables under `results/tables/` and writes publication exports to `results/figures/`.

## Final result change

The historical Random CG-MLP used 187 non-overlapping groups and was substantially smaller than the dependence-based CG-MLPs. The updated control uses random overlapping groups whose group count and total group memberships match the six dependence-based methods on average. Across all 60 runs, its parameter count is 0.999945--1.000089 times the corresponding six-method mean.

The updated figures label the new control simply as Random CG-MLP. Its capacity-matching construction is documented in the methods and the external report rather than in the displayed method name.
