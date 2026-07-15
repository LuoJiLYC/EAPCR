import sys
try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
import os
import random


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


SEED = 42
N_SPLITS = 5
np.random.seed(SEED)
random.seed(SEED)


def make_models():
    """每折都重新构建一组全新的模型，避免折间状态泄漏。"""
    return {
        'Decision Tree': DecisionTreeRegressor(random_state=SEED),
        'Random Forest': RandomForestRegressor(random_state=SEED),
        'XGBoost': xgb.XGBRegressor(random_state=SEED),
        'LightGBM': lgb.LGBMRegressor(random_state=SEED, verbose=-1),
        'CatBoost': cb.CatBoostRegressor(verbose=0, random_state=SEED)
    }


output_dir = f'./ml_models_results'
os.makedirs(output_dir, exist_ok=True)

data_path = '../../data/microfluidic.csv'

X, y, feature_cols = Get_DLD_XY(data_path)

kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

# 每个模型的逐折指标
fold_metrics = {name: [] for name in make_models().keys()}
# 每个模型的逐折预测（含 out-of-fold 测试预测）
all_predictions = {name: [] for name in make_models().keys()}

for fold_idx, (train_index, test_index) in enumerate(kf.split(X), start=1):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    models = make_models()

    for model_name, model in models.items():

        model.fit(X_train, y_train)

        y_pred_test = model.predict(X_test)
        y_pred_train = model.predict(X_train)

        r2_test = r2_score(y_test, y_pred_test)
        mae_test = mean_absolute_error(y_test, y_pred_test)
        mse_test = mean_squared_error(y_test, y_pred_test)
        rmse_test = np.sqrt(mse_test)

        r2_train = r2_score(y_train, y_pred_train)
        mae_train = mean_absolute_error(y_train, y_pred_train)
        mse_train = mean_squared_error(y_train, y_pred_train)
        rmse_train = np.sqrt(mse_train)

        fold_metrics[model_name].append({
            'fold': fold_idx,
            'r2_train': r2_train, 'r2_test': r2_test,
            'mae_train': mae_train, 'mae_test': mae_test,
            'mse_train': mse_train, 'mse_test': mse_test,
            'rmse_train': rmse_train, 'rmse_test': rmse_test,
        })

        # 收集该折的测试集预测（out-of-fold）
        all_predictions[model_name].append(pd.DataFrame({
            'fold': [fold_idx] * len(y_test),
            'set': ['test'] * len(y_test),
            'model': [model_name] * len(y_test),
            'sample_index': test_index,
            'mean_angle_true': y_test,
            'mean_angle_pred': y_pred_test
        }))

        print(f"[Fold {fold_idx}/{N_SPLITS}] {model_name}: "
              f"Test R²={r2_test:.4f}, MAE={mae_test:.4f}, "
              f"MSE={mse_test:.4f}, RMSE={rmse_test:.4f}")

    print('-' * 60)


# 汇总每个模型 5 折的均值 ± 标准差，并保存
summary_rows = []
for model_name in fold_metrics.keys():
    dfm = pd.DataFrame(fold_metrics[model_name])

    # 逐折明细 + 均值/方差 保存到 csv
    fold_csv_path = os.path.join(output_dir, f'{model_name}_cv_folds.csv')
    dfm.to_csv(fold_csv_path, index=False)

    # 保存 out-of-fold 预测
    pred_df = pd.concat(all_predictions[model_name], ignore_index=True)
    pred_csv_path = os.path.join(output_dir, f'{model_name}_oof_predictions.csv')
    pred_df.to_csv(pred_csv_path, index=False)

    metric_keys = ['r2_train', 'r2_test', 'mae_train', 'mae_test',
                   'mse_train', 'mse_test', 'rmse_train', 'rmse_test']
    means = {k: dfm[k].mean() for k in metric_keys}
    stds = {k: dfm[k].std(ddof=0) for k in metric_keys}

    evaluation_results = f"""
    Model: {model_name}   ({N_SPLITS}-Fold Cross Validation)
    Train R²:   {means['r2_train']:.6f} +/- {stds['r2_train']:.6f}
    Test  R²:   {means['r2_test']:.6f} +/- {stds['r2_test']:.6f}
    Train MAE:  {means['mae_train']:.6f} +/- {stds['mae_train']:.6f}
    Test  MAE:  {means['mae_test']:.6f} +/- {stds['mae_test']:.6f}
    Train MSE:  {means['mse_train']:.6f} +/- {stds['mse_train']:.6f}
    Test  MSE:  {means['mse_test']:.6f} +/- {stds['mse_test']:.6f}
    Train RMSE: {means['rmse_train']:.6f} +/- {stds['rmse_train']:.6f}
    Test  RMSE: {means['rmse_test']:.6f} +/- {stds['rmse_test']:.6f}
    """

    with open(os.path.join(output_dir, f'{model_name}_evaluation.txt'), 'w', encoding='utf-8') as f:
        f.write(evaluation_results)

    summary_rows.append({
        'model': model_name,
        'r2_test_mean': means['r2_test'], 'r2_test_std': stds['r2_test'],
        'mae_test_mean': means['mae_test'], 'mae_test_std': stds['mae_test'],
        'mse_test_mean': means['mse_test'], 'mse_test_std': stds['mse_test'],
        'rmse_test_mean': means['rmse_test'], 'rmse_test_std': stds['rmse_test'],
    })

    print(f"Results for {model_name} ({N_SPLITS}-fold CV):")
    print(f"Test R²:   {means['r2_test']:.4f} +/- {stds['r2_test']:.4f}")
    print(f"Test MAE:  {means['mae_test']:.4f} +/- {stds['mae_test']:.4f}")
    print(f"Test MSE:  {means['mse_test']:.4f} +/- {stds['mse_test']:.4f}")
    print(f"Test RMSE: {means['rmse_test']:.4f} +/- {stds['rmse_test']:.4f}")
    print('-' * 50)

# 所有模型汇总表
summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(os.path.join(output_dir, 'cv_summary_all_models.csv'), index=False)

print("All models' cross-validation predictions and evaluation results "
      "have been saved to the folder:", output_dir)
