import os
import cv2
import glob
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from torch.utils.data import Dataset
from imblearn.over_sampling import SMOTE
import pandas as pd
import config as C

class CustomDataset(Dataset):
    def __init__(self, datas, labels):
        self.datas = datas
        self.labels = labels
        
    def __len__(self):
        return len(self.labels)
        
    def __getitem__(self, index):
        data = self.datas[index]
        label = self.labels[index]
        
        return data, label


class MultiSourceDataset(Dataset):
    def __init__(self, data1, data2, labels):
        self.data1 = data1
        self.data2 = data2
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        data1 = self.data1[index]
        data2 = self.data2[index]
        label = self.labels[index]
        
        return data1, data2, label


def Get_Datas_CSV(csv_path):
    test_size=C.test_size
    df = pd.read_csv(csv_path)

    train_x = df.iloc[:, :-1].values
    train_y = df.iloc[:, -1].values

    X_train, X_test, y_train, y_test = train_test_split(
        train_x, train_y, test_size=test_size, random_state=42, shuffle=True, stratify=train_y
    )

    return X_train, X_test, y_train, y_test


def Get_Datas_CSV_all(csv_path):
    df = pd.read_csv(csv_path)
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    return X, y


def Get_Datas_CSV_all_SMOTE(csv_path, random_state):
    df = pd.read_csv(csv_path)
    x = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    
    smote = SMOTE(random_state=random_state)
    x, y = smote.fit_resample(x, y)
    
    return x, y


def plot_loss_curve(loss_history, save_path):
    epochs = range(1, len(loss_history) + 1)

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, loss_history, label='Loss')
    plt.title('Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    full_path = os.path.join(f'{save_path}', 'loss.png')
    plt.savefig(full_path, dpi=300)
    plt.close()
    print(f"Loss curve saved to: {full_path}")

    
def plot_accuracy_curve(train_accuracy_list, test_accuracy_list, save_path):
    epochs = range(1, len(train_accuracy_list)+1)

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_accuracy_list, label='Train Accuracy')
    plt.plot(epochs, test_accuracy_list, label='Test Accuracy')
    plt.title('Train and Test Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    # plt.ylim(0, 1)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    
    full_path = os.path.join(f'{save_path}', 'accuracy_plot.png')
    plt.savefig(full_path, dpi=300)
    plt.close()
    print(f"Accuracy curve saved to: {full_path}")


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
    
    full_path = os.path.join(f'{save_path}', 'confusion_matrix.png')
    plt.savefig(full_path, dpi=300)
    plt.close()
    print(f"Confusion matrix saved to: {full_path}")
    
    
def plot_confusion_matrix_overall(conf_matrix):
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
    
    filename = f'{C.outpath}/overall_confusion_matrix.png'
    plt.savefig(filename, dpi=300)
    plt.close()
    
    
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
