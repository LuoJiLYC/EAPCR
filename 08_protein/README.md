# Davis protein–ligand affinity experiment

This package contains the fixed Davis train/test protocol for EAPCR and the EACR no-permutation control, with seeds 47–51 and final-epoch reporting at epoch 2000.

## Contents

- `data/`: fixed text train/test pairs and token mappings.
- `code/`: model, training, launch, summary, and artifact-verification scripts.
- `results/eapcr/` and `results/eacr/`: complete saved histories, final predictions, and final metrics for five seeds per model.
- `results/seed_results.csv` and `results/summary.json`: aggregate outputs.

## Environment

```bash
python -m pip install -r code/requirements.txt
```

A CUDA-capable GPU is required by `train_seed.py`.

## Verify archived artifacts

Run from `08_protein/`:

```bash
python code/verify_artifacts.py
```

## Reproduce one seed and summarize

```bash
python code/train_seed.py --model eapcr --seed 47 --gpu 0 --data-dir data --output-dir results/reproduced
python code/train_seed.py --model eacr --seed 47 --gpu 0 --data-dir data --output-dir results/reproduced
python code/summarize.py --results-dir results/reproduced
```

Repeat both model commands for seeds 48–51. The package reproduces the archived warm-pair split and implementation; it is not a cold-protein or cold-ligand evaluation.
