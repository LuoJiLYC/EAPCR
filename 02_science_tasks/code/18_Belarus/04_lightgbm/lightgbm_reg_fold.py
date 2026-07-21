from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
import pandas as pd
import logging
import os
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMRegressor


def Get_Datas_CSV_all(csv_path):
    df = pd.read_csv(csv_path)

    X_df = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    X_df = pd.get_dummies(X_df, drop_first=False)
    X = X_df
    return X, y


def Get_Datas_CSV_all_SMOTE(csv_path, random_state):

    df = pd.read_csv(csv_path)
    X_raw = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    num_cols = X_raw.select_dtypes(exclude=['object']).columns
    cat_cols = X_raw.select_dtypes(include=['object']).columns

    encoder = ColumnTransformer(
        transformers=[
            ('num', 'passthrough', num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),
        ],
        sparse_threshold=0.0
    )

    X_enc = encoder.fit_transform(X_raw)

    feat_names = encoder.get_feature_names_out()
    X_enc = pd.DataFrame(X_enc, columns=feat_names)

    smote = SMOTE(random_state=random_state)
    x, y_res = smote.fit_resample(X_enc, y)

    return x, y_res



def metrics_regression(all_labels, all_preds):
    mse = mean_squared_error(all_labels, all_preds)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(all_labels, all_preds)
    r2 = r2_score(all_labels, all_preds)
    return mse, rmse, mae, r2



def plot_pred_vs_true(y_true, y_pred, save_path, title=None):
    plt.figure(figsize=(6, 6))
    sns.scatterplot(x=y_true, y=y_pred)

    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')

    plt.xlabel('True')
    plt.ylabel('Predicted')
    if title is not None:
        plt.title(title)
    else:
        plt.title('Prediction vs True')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Pred vs True saved to: {save_path}")


if __name__ == '__main__':

    output_path = './output'
    os.makedirs(output_path, exist_ok=True)
    log_file = os.path.join(output_path, f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    data_path = '../../../data/18_Belarus/belarus_processed.csv'
    X_all, y_all = Get_Datas_CSV_all(csv_path=data_path)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    all_y_test = []
    all_predictions = []

    mse_folds = []
    rmse_folds = []
    mae_folds = []
    r2_folds = []

    for fold, (train_idx, test_idx) in enumerate(kf.split(X_all, y_all), 1):

        X_train, X_test = X_all.iloc[train_idx], X_all.iloc[test_idx]
        y_train, y_test = y_all[train_idx], y_all[test_idx]

        model = LGBMRegressor(
            objective='regression',
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=-1,
        )

        model.fit(
            X_train,
            y_train,
            eval_set=[(X_test, y_test)],
            eval_metric='l2',
        )

        predictions = model.predict(X_test)

        mse, rmse, mae, r2 = metrics_regression(y_test, predictions)

        print(f'=============== fold_{fold} ===============')
        logging.info(f'fold {fold}')

        print(f'MSE : {mse:.4f}')
        print(f'RMSE: {rmse:.4f}')
        print(f'MAE : {mae:.4f}')
        print(f'R²  : {r2:.4f}')

        logging.info(f'MSE : {mse:.4f}')
        logging.info(f'RMSE: {rmse:.4f}')
        logging.info(f'MAE : {mae:.4f}')
        logging.info(f'R²  : {r2:.4f}')

        fold_fig_path = os.path.join(output_path, f'fold_{fold}_pred_vs_true.png')
        plot_pred_vs_true(y_test, predictions, fold_fig_path, title=f'Fold {fold} Prediction vs True')

        all_y_test.extend(y_test)
        all_predictions.extend(predictions)

        mse_folds.append(mse)
        rmse_folds.append(rmse)
        mae_folds.append(mae)
        r2_folds.append(r2)

    print("\n========= Cross-validation Averages (Regression) =========")
    logging.info("========= Cross-validation Averages (Regression) =========")

    all_y_test = np.array(all_y_test)
    all_predictions = np.array(all_predictions)

    overall_mse = float(np.mean(mse_folds))
    overall_rmse = float(np.mean(rmse_folds))
    overall_mae = float(np.mean(mae_folds))
    overall_r2 = float(np.mean(r2_folds))

    mse_std = np.std(mse_folds)
    rmse_std = np.std(rmse_folds)
    mae_std = np.std(mae_folds)
    r2_std = np.std(r2_folds)

    print(f"Mean MSE : {overall_mse:.6f} ± {mse_std:.6f}")
    print(f"Mean RMSE: {overall_rmse:.6f} ± {rmse_std:.6f}")
    print(f"Mean MAE : {overall_mae:.6f} ± {mae_std:.6f}")
    print(f"Mean R²  : {overall_r2:.6f} ± {r2_std:.6f}")

    logging.info(f"Mean MSE : {overall_mse:.6f} ± {mse_std:.6f}")
    logging.info(f"Mean RMSE: {overall_rmse:.6f} ± {rmse_std:.6f}")
    logging.info(f"Mean MAE : {overall_mae:.6f} ± {mae_std:.6f}")
    logging.info(f"Mean R²  : {overall_r2:.6f} ± {r2_std:.6f}")

    overall_fig_path = os.path.join(output_path, f'overall_pred_vs_true.png')
    plot_pred_vs_true(all_y_test, all_predictions, overall_fig_path, title='Overall Prediction vs True')
