# LSTM–EAPCR sequence-classification experiments

This package compares LSTM-EAPCR, LSTM with cross-attention, and a weighted LSTM baseline on the SWaT and WaterHub multivariate time-series datasets.

## Contents

- `swat/data/` and `waterhub/data/`: fixed train/test CSV files.
- `swat/<method>/` and `waterhub/code/<method>/`: model code and configuration.
- Method-local `output/` directories and each dataset's `results.csv`: archived five-seed results.

## Environment

Use Python 3.10 with a CUDA-compatible PyTorch build plus NumPy, pandas, scikit-learn, imbalanced-learn, matplotlib, and seaborn.

## Run one dataset and method

Launch scripts from the method directory because `config.py` uses relative data paths:

```bash
cd 06_lstm-eapcr/swat/LSTM_EAPCR
python main.py

cd ../../waterhub/code/LSTM_EAPCR
python main.py
```

Replace `LSTM_EAPCR` with `LSTM_cross_attention` or `LSTM_w` for the baselines. The released result matrix uses seeds `1, 2, 7, 42, 100`; set `seed` in the selected method's `config.py` before each run. The archived protocol uses 100 epochs, window size 120, hidden size 128, batch size 1024, learning rate `1e-5`, and the final epoch for reporting.

`SWaT_train.csv` is stored through Git LFS. Run `git lfs pull` before starting if the checkout contains only its pointer file.
