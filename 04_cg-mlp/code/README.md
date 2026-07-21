# Code

## Model implementations

- `eapcr/`: EAPCR configurations and training pipeline.
- `mlp/`: ungrouped MLP baseline.
- `vgg16/`: VGG16 baseline.
- `covariance_cgmlp/`, `distance_cgmlp/`, `kendall_cgmlp/`, `mutual_info_cgmlp/`, `pearson_cgmlp/`, `spearman_cgmlp/`: six dependence-based grouping criteria.
- `random_cgmlp/`: historical random baseline plus the new capacity-matched random control.

The ten `cgmlp_1`--`cgmlp_10` entries are ten network configurations, not ten random seeds. VGG16 is the method evaluated with ten seeds.

## Capacity-matched random control

- Entry point: `random_cgmlp/main_capacity_matched.py`.
- Group construction: `random_cgmlp/utils.py`.
- Aggregation: `random_cgmlp/summarize_capacity_matched.py`.
- For each training size, the random group count and total group memberships equal the rounded mean across the six dependence-based groupings.
- Feature identities are sampled independently inside each group; group overlap is allowed, but no dependence score is used.

## Reproducibility utilities

- `audit_experiment.py`: validates data splits, original result-row counts, 60 new JSON files, epoch counts, last-ten-epoch aggregation and parameter ratios.
- `visualization/plot_updated_results.py`: regenerates both final figures and the plot-source summary.

Plotting requirements: Python 3.10+ with `numpy`, `matplotlib` and `Pillow`.

