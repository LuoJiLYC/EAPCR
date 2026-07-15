import sys
try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold
import numpy as np
import pandas as pd
import logging
import os
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from tabpfn import TabPFNRegressor


SEED = 2025
N_SPLITS = 5


def Get_DLD_XY(csv_path, feature_cols=None, target_col='mean_angle'):
    """
    为本次 DLD 回归任务专用：
    - 使用指定 6 列连续特征作为 X
    - 使用 mean_angle 作为 y
    - 返回完整的 X, y（交叉验证在外部完成）
    """
    if feature_cols is None:
        feature_cols = [
            'X,Y Gap (G)/um',
            'Pillar size (Dp)/um',
            'Row shift angle (theta)/degree',
            'Row shift (delta lambda)/um',
            'Row shift fraction (epsilon)',
            'size'
        ]

    df = pd.read_csv(csv_path)

    X = df[feature_cols].astype(float).values
    y = df[target_col].astype(float).values

    return X, y, feature_cols


def metrics_regression(all_labels, all_preds):

    r2 = r2_score(all_labels, all_preds)
    mae = mean_absolute_error(all_labels, all_preds)
    mse = mean_squared_error(all_labels, all_preds)
    rmse = np.sqrt(mse)

    return r2, mae, mse, rmse


if __name__ == '__main__':

    logging.basicConfig(
        filename=f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    output_dir = './tabpfn_results'
    os.makedirs(output_dir, exist_ok=True)

    # Load data
    data_path = '../../data/microfluidic.csv'
    X, y, feature_cols = Get_DLD_XY(data_path)

    # 折划分种子固定为 42，与 ml / eapcr / eapcr2 完全一致，保证各模型评估在相同的 5 折上
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

    fold_rows = []
    oof_predictions = []

    for fold_idx, (train_index, test_index) in enumerate(kf.split(X), start=1):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]

        # Initialize a regressor (每折全新)
        regressor = TabPFNRegressor(ignore_pretraining_limits=True)
        regressor.fit(X_train, y_train)

        # Predict labels
        predictions = regressor.predict(X_test)
        r2, mae, mse, rmse = metrics_regression(y_test, predictions)

        fold_rows.append({
            'fold': fold_idx,
            'r2_test': r2, 'mae_test': mae,
            'mse_test': mse, 'rmse_test': rmse,
        })

        oof_predictions.append(pd.DataFrame({
            'fold': [fold_idx] * len(y_test),
            'set': ['test'] * len(y_test),
            'sample_index': test_index,
            'mean_angle_true': y_test,
            'mean_angle_pred': predictions
        }))

        msg = (f'[Fold {fold_idx}/{N_SPLITS}] '
               f'r2: {r2:.4f} | mae: {mae:.4f} | mse: {mse:.4f} | rmse: {rmse:.4f}')
        print(msg)
        logging.info(msg)

    # 汇总
    dfm = pd.DataFrame(fold_rows)
    dfm.to_csv(os.path.join(output_dir, 'tabpfn_cv_folds.csv'), index=False)

    pred_df = pd.concat(oof_predictions, ignore_index=True)
    pred_df.to_csv(os.path.join(output_dir, 'tabpfn_oof_predictions.csv'), index=False)

    metric_keys = ['r2_test', 'mae_test', 'mse_test', 'rmse_test']
    means = {k: dfm[k].mean() for k in metric_keys}
    stds = {k: dfm[k].std(ddof=0) for k in metric_keys}

    summary = f"""
    Model: TabPFNRegressor   ({N_SPLITS}-Fold Cross Validation)
    Test R²:   {means['r2_test']:.6f} +/- {stds['r2_test']:.6f}
    Test MAE:  {means['mae_test']:.6f} +/- {stds['mae_test']:.6f}
    Test MSE:  {means['mse_test']:.6f} +/- {stds['mse_test']:.6f}
    Test RMSE: {means['rmse_test']:.6f} +/- {stds['rmse_test']:.6f}
    """
    with open(os.path.join(output_dir, 'tabpfn_evaluation.txt'), 'w', encoding='utf-8') as f:
        f.write(summary)

    print('-' * 50)
    print(f'TabPFN ({N_SPLITS}-fold CV):')
    print(f"Test R²:   {means['r2_test']:.4f} +/- {stds['r2_test']:.4f}")
    print(f"Test MAE:  {means['mae_test']:.4f} +/- {stds['mae_test']:.4f}")
    print(f"Test MSE:  {means['mse_test']:.4f} +/- {stds['mse_test']:.4f}")
    print(f"Test RMSE: {means['rmse_test']:.4f} +/- {stds['rmse_test']:.4f}")

    logging.info(f"CV mean r2: {means['r2_test']:.4f} +/- {stds['r2_test']:.4f}")
    logging.info(f"CV mean mae: {means['mae_test']:.4f} +/- {stds['mae_test']:.4f}")
    logging.info(f"CV mean mse: {means['mse_test']:.4f} +/- {stds['mse_test']:.4f}")
    logging.info(f"CV mean rmse: {means['rmse_test']:.4f} +/- {stds['rmse_test']:.4f}")
