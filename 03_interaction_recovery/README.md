# EAPCR Interaction-Recovery Package

This package contains the final two-version Lemma1 synthetic interaction-recovery experiment.

## Directory structure

- `data/original_csv/`: original feature-order CSV datasets, 10 seeds, train/test split.
- `data/reordered_csv/`: alternative feature-order CSV datasets generated from the same samples by applying `feature_order` from `reordered_results.json`.
- `data/reordered_csv/feature_order_mapping.csv`: mapping from reordered feature positions to source feature indices.
- `code/EAPCR/`: EAPCR experiment, model, attribution, merge, and metric scripts.
- `code/plot_true_and_trap_pairs.py`: script used to plot true interaction pairs and marginal-MI trap pairs.
- `code/plot_minimal_giu_and_confusion.py`: script used to plot binarized GIU matrices and confusion matrices.
- `outputs/`: final PNG figures used in the report.
- `source/`: source result JSON/CSV files used to compute reported metrics and figures.

## Final reported metrics

| Feature order | Bayes accuracy bound | Test accuracy | PR-AUC (AP) | Best threshold | Predicted pairs | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original order | 0.82506 | 0.80916 | 0.76055 | 0.008938 | 7 | 6 | 1 | 2 | 0.857 | 0.750 | 0.800 |
| Alternative order | 0.82506 | 0.81184 | 0.40772 | 0.001311 | 5 | 3 | 2 | 5 | 0.600 | 0.375 | 0.462 |

The random PR-AUC baseline is the positive-pair prevalence, `8 / 1770 = 0.00452`.
