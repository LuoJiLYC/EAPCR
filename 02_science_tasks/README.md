# Scientific-task reproduction package

Clean, reproducible deliverables for 22 scientific tabular datasets, 10 models, and 220 final five-fold result records.

## Directory map

- `data/`: raw/processed datasets used by the scripts and the archived preprocessing workbook.
- `code/`: 22 task directories plus five package-level entry scripts.
- `results/`: final long-form results in CSV, JSON, and Excel; `run_summary.json` records the completed server rerun.
- `ranking_figure/`: rank radar in PNG/PDF/SVG plus source score/rank matrices and metadata.

The detailed technical report and audit artifacts are archived outside the
GitHub release in `20260720/报告/02_science_tasks/`.

Temporary logs, checkpoints, fold plots, and tuning trial folders are intentionally excluded. New runs write them to `work/`, which can be deleted after aggregation.

## Environments

```bash
conda activate modelspackage  # DT/RF/GBDT/CatBoost/XGBoost/LightGBM/SVM/linear models/EAPCR
conda activate tabpfn         # TabPFN only
```

Default server interpreters are `/data/anaconda3/envs/modelspackage/bin/python` and `/data/anaconda3/envs/tabpfn/bin/python`. Override them with `MODELSPACKAGE_PYTHON` and `TABPFN_PYTHON`.

## Full reproduction

From `code/`:

```bash
python run_science_reproduction.py --work-dir ../work
python collect_science_rerun.py ../work/rerun_logs \
  --json ../results/results.json \
  --csv ../results/results.csv \
  --xlsx ../results/results.xlsx
python generate_rank_figure.py
python validate_package.py
```

The full launcher executes 132 script jobs. Airlines–TabPFN is computationally expensive on CPU (about 22 hours in the archived run); the delivered final result reused its complete five-fold log when the corrected aggregation was rebuilt.

## Targeted EAPCR tuning

The final defaults are already written into the task configs:

- BandgapReg: `bins=8, embed=32, dropout=0.3, epochs=300, batch=16, lr=5e-4, kernel=5, channels=4, hidden=256, patience=50`.
- Coercive: `bins=5, embed=64, dropout=0.2, epochs=300, batch=32, lr=1e-3, kernel=5, channels=4, hidden=1024, patience=50`.

Replay only the selected configuration:

```bash
python run_targeted_tuning.py BandgapReg --selected-only --gpu 0
python run_targeted_tuning.py Coercive --selected-only --gpu 1
```

Remove `--selected-only` to replay every candidate in the local tuning
configuration. The archived tuning evidence is kept with the technical report
outside the release tree.

## Statistical meaning

All reported `mean ± std` values are arithmetic means and population standard deviations (`ddof=0`) across the same five fixed outer folds. They are not multi-seed uncertainty estimates.
