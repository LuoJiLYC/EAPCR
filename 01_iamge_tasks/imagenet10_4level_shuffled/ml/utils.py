import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import random
import json
import re

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)


def load_data_train(file_path):
    data = []
    labels = []
    label_dict = {}
    feature_num=-1
    with open(file_path, 'r') as f:
        for line in f.readlines():
            parts = line.strip().split('\t')
            features = list(map(float, parts[1].split(',')))
            if feature_num==-1:
                feature_num=len(features)
            label = parts[2]

            if label not in label_dict:
                label_dict[label] = len(label_dict)
            
            data.append(features)
            labels.append(label_dict[label])
    
    X = np.array(data)
    y = np.array(labels)
    return X, y, label_dict,feature_num


def load_data_test(file_path, label_dict):
    data = []
    labels = []
    
    with open(file_path, 'r') as f:
        for line in f.readlines():
            parts = line.strip().split('\t')
            features = list(map(float, parts[1].split(',')))
            label = parts[2]

            if label in label_dict:
                labels.append(label_dict[label])
            else:
                print(f"Warning: Label '{label}' not found in label_dict!")
                labels.append(-1)
            
            data.append(features)
    
    X = np.array(data)
    y = np.array(labels)
    return X, y


def build_rf(n_estimators, depth, feature_num, seed=42):
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=depth, random_state=seed)

    num_nodes = 2 * depth - 1
    params_per_tree = feature_num * num_nodes
    total_params = n_estimators * params_per_tree

    return model, total_params


def build_xgboost(n_estimators, depth, feature_num, seed=42):
    model = xgb.XGBClassifier(n_estimators=n_estimators, max_depth=depth, random_state=seed)

    num_nodes = 2 * depth - 1
    params_per_tree = feature_num * num_nodes
    total_params = n_estimators * params_per_tree

    return model, total_params


def build_catboost(n_estimators, depth, feature_num, seed=42):
    model = CatBoostClassifier(iterations=n_estimators, max_depth=depth, random_state=seed, logging_level='Silent', allow_writing_files=False)

    num_nodes = 2 * depth - 1
    params_per_tree = feature_num * num_nodes
    total_params = n_estimators * params_per_tree

    return model, total_params


def build_lightgbm(n_estimators, depth, feature_num, seed=42):
    import warnings
    warnings.filterwarnings(
        "ignore", message=".*X does not have valid feature names.*")
    model = lgb.LGBMClassifier(n_estimators=n_estimators, max_depth=depth, random_state=seed, verbosity=-1)

    num_nodes = 2 * depth - 1
    params_per_tree = feature_num * num_nodes
    total_params = n_estimators * params_per_tree

    return model, total_params


def train_test_one(X_train, y_train, X_test, y_test,model,total_params):
    
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    metrics=metrics_classification(y_test, pred, total_params)
    return metrics


def metrics_classification(all_labels, all_preds,total_params):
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

    metrics_dict = {
        'accuracy': round(accuracy, 4),
        'recall_per_class': np.round(recall_per_class, 4),
        'precision_per_class': np.round(precision_per_class, 4),
        'f1_per_class': np.round(f1_per_class, 4),
        'macro_recall': round(macro_recall, 4),
        'macro_precision': round(macro_precision, 4),
        'macro_f1': round(macro_f1, 4),
        'weighted_recall': round(weighted_recall, 4),
        'weighted_precision': round(weighted_precision, 4),
        'weighted_f1': round(weighted_f1, 4),
        'conf_matrix': conf_matrix,
        "num_params":total_params
    }

    return metrics_dict


def dump_json(data, path):
    s = json.dumps(data, indent=4)
    s = re.sub(
        r'\[\n\s+([\d\.\-e]+(?:,\n\s+[\d\.\-e]+)*)\n\s+\]',
        lambda m: '[' + ', '.join(re.findall(r'[\d\.\-e]+', m.group(0))) + ']',
        s
    )
    with open(f'{path}.json', 'w', encoding='utf-8') as f:
        f.write(s)


if __name__ == "__main__":


    import config as C
    
    train_path = C.train_path
    test_path=C.test_path
    X_train, y_train, label2id, feature_num= load_data_train(train_path)
    print(X_train)
    print(y_train)
    exit()
    
    X_test, y_test = load_data_test(test_path,label2id)
    model,total_params=build_rf(100,2,feature_num)
    metrics=train_test_one(X_train, y_train, X_test, y_test,model,total_params)
    print(metrics)