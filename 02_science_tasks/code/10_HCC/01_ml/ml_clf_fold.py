from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from imblearn.over_sampling import SMOTE, RandomOverSampler
import pandas as pd
import logging
import os
from datetime import datetime
import seaborn as sns
import numpy as np
import matplotlib.pyplot
matplotlib.use("Agg") 
import matplotlib.pyplot as plt



class DTClassifier:
    def __init__(
        self,
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=None,
        class_weight="balanced",
        random_state=42
    ):
        self.model = DecisionTreeClassifier(
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            class_weight=class_weight,
            random_state=random_state
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)



class RFClassifier:
    def __init__(
        self,
        n_estimators = 200,
        max_depth = None,
        max_features = "sqrt",
        min_samples_split = 2,
        min_samples_leaf = 1,
        bootstrap = True,
        class_weight = "balanced",
        random_state = 42,
        n_jobs = -1
    ):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            max_features=max_features,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            bootstrap=bootstrap,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=n_jobs,
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)



class SVMClassifier:
    def __init__(
        self,
        C = 1.0,
        kernel = "rbf",
        gamma = "scale",
        class_weight = "balanced",
        random_state = 42,
        tol: float = 1e-3,
        max_iter = -1
    ):
        self.model = make_pipeline(
            StandardScaler(),
            SVC(
                C=C,
                kernel=kernel,
                gamma=gamma,
                class_weight=class_weight,
                random_state=random_state,
                tol=tol,
                max_iter=max_iter
            )
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)



class LogRegClassifier:
    def __init__(
        self,
        C = 1.0,
        penalty = "l2",
        solver = "lbfgs",
        max_iter = 1000,
        class_weight = "balanced",
        random_state = 42,
        n_jobs = -1
    ):
        self.model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=C,
                penalty=penalty,
                solver=solver,
                max_iter=max_iter,
                class_weight=class_weight,
                random_state=random_state,
                n_jobs=n_jobs
            )
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)



class GBDTClassifier:
    def __init__(
        self,
        learning_rate = 0.05,
        max_depth = 3,
        max_leaf_nodes = 31,
        max_iter = 200,
        l2_regularization = 0.0,
        max_bins = 255,
        categorical_features = None,
        class_weight = None,
        random_state = 42
    ):
        self.model = HistGradientBoostingClassifier(
            learning_rate=learning_rate,
            max_depth=max_depth,
            max_leaf_nodes=max_leaf_nodes,
            max_iter=max_iter,
            l2_regularization=l2_regularization,
            max_bins=max_bins,
            categorical_features=categorical_features,
            class_weight=class_weight,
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
    X_raw  = df.iloc[:, :-1]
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



def Get_Datas_CSV_all_RandomOver(csv_path, random_state):
    
    df = pd.read_csv(csv_path)

    x = df.iloc[:, :-1]
    y = df.iloc[:, -1].values

    cat_cols = x.select_dtypes(include=['object']).columns
    if len(cat_cols) > 0:
        ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        x_encoded = ohe.fit_transform(x[cat_cols])
        x_encoded = pd.DataFrame(x_encoded, index=x.index, columns=ohe.get_feature_names_out(cat_cols))

        x_numeric = x.drop(columns=cat_cols)

        x = pd.concat([x_numeric, x_encoded], axis=1)
    x = x.values

    ros = RandomOverSampler(random_state=random_state)
    x_res, y_res = ros.fit_resample(x, y)

    return x_res, y_res



def metrics_classification(all_labels, all_preds):
    accuracy = accuracy_score(all_labels, all_preds)
    conf_matrix = confusion_matrix(all_labels, all_preds)

    recall_per_class = recall_score(all_labels, all_preds, average=None, zero_division=0)
    precision_per_class = precision_score(all_labels, all_preds, average=None, zero_division=0)
    f1_per_class = f1_score(all_labels, all_preds, average=None, zero_division=0)

    macro_recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    macro_precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)

    weighted_recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    weighted_precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    weighted_f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)

    return accuracy, recall_per_class, precision_per_class, f1_per_class, macro_recall, macro_precision, macro_f1, weighted_recall, weighted_precision, weighted_f1, conf_matrix



def plot_confusion_matrix(conf_matrix, save_path):
    plt.figure(figsize=(6, 6))

    num_classes = conf_matrix.shape[0]  
    class_names = [str(i) for i in range(num_classes)]

    sns.heatmap(
        conf_matrix,
        annot=True,
        fmt='d',
        cmap=plt.cm.Blues,
        # vmin=0,
        # vmax=100,   
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws={'size': 20},
        cbar=False
    )

    plt.xlabel('Predicted Labels', fontsize=20)
    plt.ylabel('True Labels', fontsize=20)
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)

    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Confusion matrix saved to: {save_path}")



if __name__=='__main__':
    
    models = {
        "DT": DTClassifier(),
        "RF":  RFClassifier(),
        "GBDT": GBDTClassifier(),
        "SVM": SVMClassifier(),
        "LogReg": LogRegClassifier(),

    }
    
    for model_name, model_obj in models.items():
        print(f"\n{'='*40}  {model_name}  {'='*40}")


        output_path = f'./output_{model_name}'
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

        data_path = '../../../data/10_HCC/hcc_processed.csv'
        X_all, y_all = Get_Datas_CSV_all(csv_path=data_path)

        kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        all_y_test = []
        all_predictions = []
        
        total_conf_matrix = np.zeros((len(np.unique(y_all)), len(np.unique(y_all))), dtype=int)

        acc_flods = []
        recall_class_folds = []
        precision_class_folds = []
        f1_class_folds = []

        recall_macro_folds = []
        precision_macro_folds = []
        f1_macro_folds = []

        recall_weighted_folds = []
        precision_weighted_folds = []
        f1_weighted_folds = []

        for fold, (train_idx, test_idx) in enumerate(kf.split(X_all, y_all), 1):

            X_train, X_test = X_all[train_idx], X_all[test_idx]
            y_train, y_test = y_all[train_idx], y_all[test_idx]

            model =  models[model_name].__class__() 

            model.fit(X_train, y_train)
            
            predictions  = model.predict(X_test)

            accuracy, recall_per_class, precision_per_class, f1_per_class, macro_recall, macro_precision, macro_f1, weighted_recall, weighted_precision, weighted_f1, conf_matrix = metrics_classification(y_test, predictions)
            print(f'=============== fold_{fold} ===============')
            
            
            print(f'accuracy: {accuracy:.4f}')
            logging.info(f'fold {fold}')
            logging.info(f'accuracy: {accuracy:.4f}')
            
            print("Per-class Recall:   ", np.round(recall_per_class, 4))
            logging.info("Per-class Recall:    %s", np.round(recall_per_class, 4))
            print("Per-class Precision:", np.round(precision_per_class, 4))
            logging.info("Per-class Precision: %s", np.round(precision_per_class, 4))
            print("Per-class F1:       ", np.round(f1_per_class, 4))
            logging.info("Per-class F1:        %s", np.round(f1_per_class, 4))
            
            print("macro Recall:   ", np.round(macro_recall, 4))
            logging.info("macro Recall:    %s", np.round(macro_recall, 4))
            print("macro Precision:", np.round(macro_precision, 4))
            logging.info("macro Precision: %s", np.round(macro_precision, 4))
            print("macro F1:       ", np.round(macro_f1, 4))
            logging.info("macro F1:        %s", np.round(macro_f1, 4))

            print("weighted Recall:   ", np.round(weighted_recall, 4))
            logging.info("weighted Recall:    %s", np.round(weighted_recall, 4))
            print("weighted Precision:", np.round(weighted_precision, 4))
            logging.info("weighted Precision: %s", np.round(weighted_precision, 4))
            print("weighted F1:       ", np.round(weighted_f1, 4))
            logging.info("weighted F1:        %s", np.round(weighted_f1, 4))

            plot_confusion_matrix(conf_matrix, os.path.join(f'{output_path}', f'fold_{fold}_confusion_matrix.png'))

            all_y_test.extend(y_test)
            all_predictions.extend(predictions)
            total_conf_matrix += conf_matrix

            acc_flods.append(accuracy)
            recall_class_folds.append(recall_per_class)
            precision_class_folds.append(precision_per_class)
            f1_class_folds.append(f1_per_class)

            recall_macro_folds.append(macro_recall)
            precision_macro_folds.append(macro_precision)
            f1_macro_folds.append(macro_f1)

            recall_weighted_folds.append(weighted_recall)
            precision_weighted_folds.append(weighted_precision)
            f1_weighted_folds.append(weighted_f1)



        print("\n========= Cross-validation Averages =========")
        logging.info("========= Cross-validation Averages =========")

        all_accuracy = float(np.mean(acc_flods))
        all_recall_per_class = np.mean(np.asarray(recall_class_folds), axis=0)
        all_precision_per_class = np.mean(np.asarray(precision_class_folds), axis=0)
        all_f1_per_class = np.mean(np.asarray(f1_class_folds), axis=0)
        all_macro_recall = float(np.mean(recall_macro_folds))
        all_macro_precision = float(np.mean(precision_macro_folds))
        all_macro_f1 = float(np.mean(f1_macro_folds))
        all_weighted_recall = float(np.mean(recall_weighted_folds))
        all_weighted_precision = float(np.mean(precision_weighted_folds))
        all_weighted_f1 = float(np.mean(f1_weighted_folds))

        acc_std  = np.std(acc_flods)
        recall_class_std = np.std(recall_class_folds, axis=0)
        precision_class_std = np.std(precision_class_folds, axis=0)
        f1_class_std = np.std(f1_class_folds, axis=0)
        
        recall_macro_std = np.std(recall_macro_folds, axis=0)
        precision_macro_std = np.std(precision_macro_folds, axis=0)
        f1_macro_std = np.std(f1_macro_folds, axis=0)

        recall_weighted_std = np.std(recall_weighted_folds, axis=0)
        precision_weighted_std = np.std(precision_weighted_folds, axis=0)
        f1_weighted_std = np.std(f1_weighted_folds, axis=0)

        print(f"Mean accuracy: {all_accuracy:.4f} ± {acc_std:.4f}")
        logging.info(f"Mean accuracy: {all_accuracy:.4f} ± {acc_std:.4f}")

        print("Mean Per-class Recall:   ", np.round(all_recall_per_class, 4), "±", np.round(recall_class_std, 4))
        logging.info("Mean Per-class Recall:    %s ± %s", np.round(all_recall_per_class, 4), np.round(recall_class_std, 4))
        print("Mean Per-class Precision:", np.round(all_precision_per_class, 4), "±", np.round(precision_class_std, 4))
        logging.info("Mean Per-class Precision: %s ± %s", np.round(all_precision_per_class, 4), np.round(precision_class_std, 4))
        print("Mean Per-class F1:       ", np.round(all_f1_per_class, 4), "±", np.round(f1_class_std, 4))
        logging.info("Mean Per-class F1:        %s ± %s", np.round(all_f1_per_class, 4), np.round(f1_class_std, 4))

        print(f"Mean macro recall:    {all_macro_recall:.4f} ± {recall_macro_std:.4f}")
        logging.info(f"Mean macro recall:    {all_macro_recall:.4f} ± {recall_macro_std:.4f}")
        print(f"Mean macro precision: {all_macro_precision:.4f} ± {precision_macro_std:.4f}")
        logging.info(f"Mean macro precision: {all_macro_precision:.4f} ± {precision_macro_std:.4f}")
        print(f"Mean macro f1:        {all_macro_f1:.4f} ± {f1_macro_std:.4f}")
        logging.info(f"Mean macro f1:        {all_macro_f1:.4f} ± {f1_macro_std:.4f}")

        print(f"Mean weighted recall:    {all_weighted_recall:.4f} ± {recall_weighted_std:.4f}")
        logging.info(f"Mean weighted recall:    {all_weighted_recall:.4f} ± {recall_weighted_std:.4f}")
        print(f"Mean weighted precision: {all_weighted_precision:.4f} ± {precision_weighted_std:.4f}")
        logging.info(f"Mean weighted precision: {all_weighted_precision:.4f} ± {precision_weighted_std:.4f}")
        print(f"Mean weighted f1:        {all_weighted_f1:.4f} ± {f1_weighted_std:.4f}")
        logging.info(f"Mean weighted f1:        {all_weighted_f1:.4f} ± {f1_weighted_std:.4f}")

        plot_confusion_matrix(total_conf_matrix, os.path.join(f'{output_path}', f'overall_confusion_matrix.png'))