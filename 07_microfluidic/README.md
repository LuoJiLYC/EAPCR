# Microfluidic regression experiment

This experiment predicts mean particle angle from six microfluidic geometry features using EAPCR, classical machine-learning regressors, and TabPFN v2.

## Contents

- `data/microfluidic.csv`: 108 packaged observations.
- `code/eapcr/`: EAPCR five-fold regression.
- `code/ml/`: decision tree, random forest, XGBoost, LightGBM, and CatBoost five-fold baselines.
- `code/tabpfn/`: TabPFN five-fold baseline.
- Method-local result directories contain archived fold metrics and out-of-fold predictions.

## Environment

Use Python 3.10 with PyTorch, NumPy, pandas, scikit-learn, XGBoost, LightGBM, CatBoost, matplotlib, and seaborn. Install a TabPFN v2-compatible package/checkpoint for the TabPFN run.

## Reproduce

Run each method from its own directory so the relative data path resolves correctly:

```bash
cd 07_microfluidic/code/eapcr
python main.py

cd ../ml
python ml_model.py

cd ../tabpfn
python tabfpn_reg.py
```

All methods use the same shuffled five-fold split (`random_state=42`). Results are fold-level estimates on one 108-row dataset, not independent repeated experiments.
