from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.model_selection import KFold, StratifiedKFold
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
from lightgbm import LGBMClassifier 



def Get_Datas_CSV_all(csv_path):
    df = pd.read_csv(csv_path)

    X_df = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    X_df = pd.get_dummies(X_df, drop_first=False)
    X = X_df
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

    feat_names = encoder.get_feature_names_out()
    X_enc = pd.DataFrame(X_enc, columns=feat_names)

    smote = SMOTE(random_state=random_state)
    x, y = smote.fit_resample(X_enc, y)
    
    return x, y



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
    
    output_path = './output'
    os.makedirs(output_path, exist_ok=True)
    log_file = os.path.join(output_path, f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    data_path = '../../../data/19_DI-Bandgap/02_direct_indirect_bandgap_cls.csv'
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

        X_train, X_test = X_all.iloc[train_idx], X_all.iloc[test_idx]
        y_train, y_test = y_all[train_idx], y_all[test_idx]

        n_classes = len(np.unique(y_train))
        if n_classes <= 2:
            objective = 'binary'
        else:
            objective = 'multiclass'

        model = LGBMClassifier(
            objective=objective,
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            class_weight='balanced',
            verbosity=-1,
        )

        model.fit(
            X_train,
            y_train,
            eval_set=[(X_test, y_test)],
            eval_metric='logloss',
        )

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