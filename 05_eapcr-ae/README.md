# EAPCR-AE anomaly-detection experiment

This package compares traditional unsupervised detectors, GDN, MLP-AE, and EAPCR-AE on the packaged Erhai dataset.

## Contents

- `data/Erhai_1230.csv`: fixed input data; the runner verifies its SHA-256 hash.
- `code/`: implementations, dependency files, unified runner, and result summarizer.
- `results/article_reported_metrics.csv`: archived paper values.
- `results/reproduced/`: saved predictions, figures, selections, and recomputed metrics.

## Environment

```bash
conda env create -f code/environment.yml
conda activate eapcr-ae-repro
python -m pip install -r code/requirements.txt
```

If the environment name in `environment.yml` differs, activate the name declared in that file. Install a CUDA-compatible PyTorch build separately when GPU execution is required.

## Reproduce all methods

Run from `05_eapcr-ae/`:

```bash
python code/run_all.py --gpu 0
```

Run a subset with, for example:

```bash
python code/run_all.py --methods traditional,mlp_ae,eapcr_ae --gpu 0 --no-verify
```

The full run executes `traditional,gdn,mlp_ae,eapcr_ae`, then rebuilds `results/reproduced/metrics.csv` and checks it against the documented expected metrics. This protocol is an in-sample anomaly-score/threshold comparison; it does not provide an independent held-out test split.
