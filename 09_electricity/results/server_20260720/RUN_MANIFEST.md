# Electricity experiment reproduction manifest

- Run date: 2026-07-20 (Asia/Shanghai)
- Server working directory: `/mnt/data/luyuchao/06_EAPCR/101_fuxian/electricity`
- Conda environment: `eapcr310`
- Python: 3.10.20
- PyTorch: 2.11.0+cu128
- CUDA reported by PyTorch: 12.8
- GPUs: two NVIDIA GeForce RTX 4090 cards (24,564 MiB each)
- Load task mapping: physical GPU 0
- Price task mapping: physical GPU 1
- Neural seeds: 0, 1, 2, 3, 4

## Commands

```bash
CUDA_VISIBLE_DEVICES=0 /mnt/data/anaconda3/bin/conda run -n eapcr310 \
  python /mnt/data/luyuchao/06_EAPCR/101_fuxian/electricity/load_prediction/code/load_experiments.py --force

CUDA_VISIBLE_DEVICES=1 /mnt/data/anaconda3/bin/conda run -n eapcr310 \
  python /mnt/data/luyuchao/06_EAPCR/101_fuxian/electricity/price_prediction/code/price_experiments.py --force
```

The remote result directories were cleared before launch. The two commands ran concurrently on separate GPUs. All uploaded data-file SHA-256 values matched the local `DATA_MANIFEST.json` files.

## Completion checks

- Load: 53 data rows, all `status=ok`, no duplicated `(config, seed)` keys.
- Price: 43 data rows, all `status=ok`, no duplicated `(config, seed)` keys.
- Total: 6 deterministic baseline rows plus 90 neural-network runs.
- All 18 neural configurations retained the same train/development/test sample counts as the archived experiment.
- Across the 18 neural configurations, mean absolute RMSE drift from the archived summaries was 0.464%; maximum absolute drift was 1.716% (`L10_qkv4`).

## Final configurations

| Task | Configuration | Server RMSE, mean ± population SD | Archived RMSE, mean ± population SD | Relative mean difference |
|---|---|---:|---:|---:|
| Load (MW) | `L12_final_no336` | 288.42 ± 3.70 | 289.19 ± 7.99 | -0.27% |
| Price (EUR/MWh) | `P10_dual_anchor_final` | 34.16 ± 0.45 | 33.80 ± 0.76 | +1.04% |

The reproduction establishes code-and-packaged-data numerical reproducibility. It does not independently reconstruct the datasets from raw upstream sources, and it does not rerun the literature baselines reported by SHAPformer.
