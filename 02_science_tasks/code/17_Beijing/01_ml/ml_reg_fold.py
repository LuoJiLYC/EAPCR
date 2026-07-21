from sklearn.datasets import load_breast_cancer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from imblearn.over_sampling import SMOTE
import pandas as pd
import logging
import os
from datetime import datetime
import seaborn as sns
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt



class DTRegressor:
    def __init__(
        self,
        criterion="squared_error",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=None,
        random_state=42
    ):
        self.model = DecisionTreeRegressor(
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            random_state=random_state
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)


class RFRegressor:
    def __init__(
        self,
        n_estimators=200,
        max_depth=None,
        max_features="sqrt",
        min_samples_split=2,
        min_samples_leaf=1,
        bootstrap=True,
        random_state=42,
        n_jobs=-1
    ):
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            max_features=max_features,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            bootstrap=bootstrap,
            random_state=random_state,
            n_jobs=n_jobs,
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)


class SVMRegressor:
    def __init__(
        self,
        C=1.0,
        kernel="rbf",
        gamma="scale",
        epsilon=0.1,
        tol=1e-3,
        max_iter=-1
    ):
        self.model = make_pipeline(
            StandardScaler(),
            SVR(
                C=C,
                kernel=kernel,
                gamma=gamma,
                epsilon=epsilon,
                tol=tol,
                max_iter=max_iter
            )
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)


class LinearRegressor:
    def __init__(
        self,
        n_jobs=None
    ):
        self.model = make_pipeline(
            StandardScaler(),
            LinearRegression(n_jobs=n_jobs)
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)


class GBDTRegressor:
    def __init__(
        self,
        learning_rate=0.05,
        max_depth=3,
        max_leaf_nodes=31,
        max_iter=200,
        l2_regularization=0.0,
        max_bins=255,
        categorical_features=None,
        random_state=42
    ):
        self.model = HistGradientBoostingRegressor(
            learning_rate=learning_rate,
            max_depth=max_depth,
            max_leaf_nodes=max_leaf_nodes,
            max_iter=max_iter,
            l2_regularization=l2_regularization,
            max_bins=max_bins,
            categorical_features=categorical_features,
            random_state=random_state,
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)



def Get_Datas_CSV_all(csv_path):
    df = pd.read_csv(csv_path)

    X_df = df.iloc[:, :-1]
    y = df.iloc[:, -1].values

    X_df = pd.get_dummies(X_df, drop_first=False)
    X = X_df.values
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

    smote = SMOTE(random_state=random_state)
    x, y = smote.fit_resample(X_enc, y)

    return x, y



def metrics_regression(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    return mse, rmse, mae, r2


def plot_pred_vs_true(y_true, y_pred, save_path, title=None):
    plt.figure(figsize=(6, 6))
    sns.scatterplot(x=y_true, y=y_pred)

    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')

    plt.xlabel("True")
    plt.ylabel("Predicted")
    if title is not None:
        plt.title(title)
    else:
        plt.title("Prediction vs True")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Pred vs True saved to: {save_path}")



if __name__ == '__main__':

    models = {
        "DT": DTRegressor(),
        "RF": RFRegressor(),
        "GBDT": GBDTRegressor(),
        "SVM": SVMRegressor(),
        "Linear": LinearRegressor(),
    }

    for model_name, model_obj in models.items():
        print(f"\n{'=' * 40}  {model_name}  {'=' * 40}")

        output_path = f'./output_{model_name}_reg'
        os.makedirs(output_path, exist_ok=True)
        log_file = os.path.join(output_path, f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
        logging.basicConfig(
            filename=log_file,
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            force=True
        )

        params = model_obj.model.get_params()
        for k, v in params.items():
            logging.info("%-30s : %s", k, v)

        data_path = '../../../data/17_Beijing/beijing_processed.csv'
        X_all, y_all = Get_Datas_CSV_all(csv_path=data_path)

        kf = KFold(n_splits=5, shuffle=True, random_state=42)

        all_y_test = []
        all_predictions = []

        mse_folds = []
        rmse_folds = []
        mae_folds = []
        r2_folds = []

        for fold, (train_idx, test_idx) in enumerate(kf.split(X_all, y_all), 1):
            X_train, X_test = X_all[train_idx], X_all[test_idx]
            y_train, y_test = y_all[train_idx], y_all[test_idx]

            model = models[model_name].__class__()

            model.fit(X_train, y_train)
            predictions = model.predict(X_test)

            mse, rmse, mae, r2 = metrics_regression(y_test, predictions)

            print(f'=============== fold_{fold} ===============')
            logging.info(f'fold {fold}')

            print(f'MSE : {mse:.6f}')
            print(f'RMSE: {rmse:.6f}')
            print(f'MAE : {mae:.6f}')
            print(f'R²  : {r2:.6f}')
            logging.info(f'MSE : {mse:.6f}')
            logging.info(f'RMSE: {rmse:.6f}')
            logging.info(f'MAE : {mae:.6f}')
            logging.info(f'R²  : {r2:.6f}')

            fold_fig_path = os.path.join(output_path, f'fold_{fold}_pred_vs_true.png')
            plot_pred_vs_true(y_test, predictions, fold_fig_path, title=f'{model_name} Fold {fold}')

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
        plot_pred_vs_true(all_y_test, all_predictions, overall_fig_path, title=f'{model_name} Overall')
