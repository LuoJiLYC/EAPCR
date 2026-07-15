import os
import cv2
import glob
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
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



def metrics_regression(all_labels, all_preds):
    r2 = r2_score(all_labels, all_preds)
    mae = mean_absolute_error(all_labels, all_preds)
    mse = mean_squared_error(all_labels, all_preds)
    rmse = np.sqrt(mse)

    return r2, mae, mse, rmse



def plot_R2(train_R2_list, test_R2_list, save_path):
    epochs = range(1, len(train_R2_list)+1)

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_R2_list, label='Train R2')
    plt.plot(epochs, test_R2_list, label='Test R2')
    plt.title('Train and Test R2')
    plt.xlabel('Epochs')
    plt.ylabel('R2')
    # plt.ylim(0, 1)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    
    full_path = os.path.join(f'{save_path}', 'R2_plot.png')
    plt.savefig(full_path, dpi=300)
    plt.close()
    print(f"R2 curve saved to: {full_path}")



def plot_MAE(train_MAE_list, test_MAE_list, save_path):
    epochs = range(1, len(train_MAE_list)+1)

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_MAE_list, label='Train MAE')
    plt.plot(epochs, test_MAE_list, label='Test MAE')
    plt.title('Train and Test MAE')
    plt.xlabel('Epochs')
    plt.ylabel('MAE')
    # plt.ylim(0, 1)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    
    full_path = os.path.join(f'{save_path}', 'MAE_plot.png')
    plt.savefig(full_path, dpi=300)
    plt.close()
    print(f"MAE curve saved to: {full_path}")



def plot_MSE(train_MSE_list, test_MSE_list, save_path):
    epochs = range(1, len(train_MSE_list)+1)

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_MSE_list, label='Train MSE')
    plt.plot(epochs, test_MSE_list, label='Test MSE')
    plt.title('Train and Test MSE')
    plt.xlabel('Epochs')
    plt.ylabel('MSE')
    # plt.ylim(0, 1)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    
    full_path = os.path.join(f'{save_path}', 'MSE_plot.png')
    plt.savefig(full_path, dpi=300)
    plt.close()
    print(f"MSE curve saved to: {full_path}")



def plot_RMSE(train_RMSE_list, test_RMSE_list, save_path):
    epochs = range(1, len(train_RMSE_list)+1)

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_RMSE_list, label='Train RMSE')
    plt.plot(epochs, test_RMSE_list, label='Test RMSE')
    plt.title('Train and Test RMSE')
    plt.xlabel('Epochs')
    plt.ylabel('RMSE')
    # plt.ylim(0, 1)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    
    full_path = os.path.join(f'{save_path}', 'RMSE_plot.png')
    plt.savefig(full_path, dpi=300)
    plt.close()
    print(f"RMSE curve saved to: {full_path}") 



def plot_pred_vs_true(y_true, y_pred, save_path, title=None):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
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
