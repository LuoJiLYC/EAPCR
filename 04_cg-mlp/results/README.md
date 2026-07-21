# Results

## `tables/`

- `original_results.csv`: unchanged 600-row consolidated result table from the original experiment.
- `capacity_matched_random_runs.csv`: 60 newly completed per-configuration results.
- `capacity_matched_random_summary.csv`: six training-size summaries for the new random control.
- `updated_accuracy_summary.csv`: reviewed source data used by both updated figures.
- `data_manifest.csv`: split-level image audit.
- `experiment_audit.json`: machine-readable completeness and integrity checks.

## `figures/`

Each updated figure is exported as editable SVG, PDF, 600-dpi PNG and 600-dpi TIFF. `figure_caption.txt` defines the aggregation and uncertainty shown.

## `raw/`

- `capacity_matched_random/`: downloaded raw JSON results and generated group files for the 60 new runs.
- `capacity_matched_random_complete.tar.gz`: immutable transfer archive of the same server outputs.

Historical raw result folders remain under `../code/<method>/results/` to preserve the original scripts' relative paths.

