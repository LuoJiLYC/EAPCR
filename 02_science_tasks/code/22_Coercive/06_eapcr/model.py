from util import *
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import datetime
import os
from itertools import combinations
import time
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from torchmetrics.classification import Accuracy
import config as C
import logging
import math


class EAPCR(nn.Module):

        
    def __init__(self, num_embed=0, embed_dim=0, dropout_prob=0, device='CPU', num_features=10):
        super().__init__()

        self.device = device

        T, size, l, m = EAPCR.Generator_matrix_auto(num_features)
        self.T = torch.tensor(T, dtype=torch.float32).to(self.device)

        self.embedding = nn.Embedding(num_embed, embed_dim)
        
        self.tanh = nn.Tanh()

        cnn_kernel_size = C.cnn_kernel_size

        cnn_out_channels = C.cnn_out_channels
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=cnn_out_channels, kernel_size=cnn_kernel_size, stride=2, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=cnn_out_channels, kernel_size=cnn_kernel_size, stride=2, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
        )

        dummy = torch.zeros(1, 1, num_features, num_features)
        conv_out = self.conv1(dummy)
        flat_dim = conv_out.numel() * 2
        mlp_hidden = C.mlp_hidden
        self.fc =  nn.Sequential(
                                nn.Linear(flat_dim, mlp_hidden),
                                nn.ReLU(),
                                nn.Dropout(dropout_prob),
                                nn.Linear(mlp_hidden, 1)
                                )

        flat_dim_2 = num_features * C.embed_dim
        self.res = nn.Sequential(
                                nn.Linear(flat_dim_2, mlp_hidden),
                                nn.ReLU(),
                                nn.Dropout(dropout_prob),
                                nn.Linear(mlp_hidden, 1)
                                )

        self.weight = nn.Parameter(torch.tensor(0.0))

        self.to(self.device)

    def forward(self, x):

        x = x.long()
        E = self.embedding(x)

        R = E.reshape(E.size(0), -1)
        R = self.res(R)

        ET = E.transpose(1, 2)
        A = torch.matmul(E, ET)
        PA = torch.matmul(self.T, A)
        PA = torch.matmul(PA, self.T.transpose(0,1))
        PA = self.tanh(PA).unsqueeze(1)
        A = self.tanh(A).unsqueeze(1)

        C = self.conv1(A)

        CC = self.conv2(PA)
        
        C_cat = torch.cat((C, CC), dim=1)
        C_cat = C_cat.reshape(C_cat.size(0), -1)
        C_cat = self.fc(C_cat)
        
        W = torch.sigmoid(self.weight)
        Output = W * C_cat + (1 - W) * R
        # Output = R

        return Output


    def train_model(self, train_loader, test_loader, epochs=10, lr=1, k=0):
        
        fold_output_dir = f"{C.outpath}/fold_{k}"
        os.makedirs(fold_output_dir, exist_ok=True)
        
        loss_fn = nn.MSELoss()
        opt = optim.Adam(self.parameters(), lr=lr, weight_decay=C.weight_decay)

        patience = C.patience
        best_r2 = -float('inf')
        best_epoch = 0
        best_preds = []
        best_labels = []
        no_improve = 0

        current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        loss_epoch_list = []
        train_R2_list = []
        test_R2_list = []
        train_MAE_list = []
        test_MAE_list = []
        train_MSE_list = []
        test_MSE_list = []
        train_RMSE_list = []
        test_RMSE_list = []
        all_test_preds = []
        all_test_labels = []

        for epoch in range(epochs):

            self.train()
            loss_epoch = 0
            epoch_train_preds = []
            epoch_train_labels = []
            epoch_test_preds = []
            epoch_test_labels = []


            for batch_idx, (train_x, train_y) in enumerate(train_loader):

                train_x = train_x.long().to(self.device)
                train_y = train_y.float().unsqueeze(1).to(self.device)
                train_preds = self(train_x)
                loss_batch = loss_fn(train_preds, train_y)
                
                epoch_train_preds.extend(train_preds.detach().cpu().numpy())
                epoch_train_labels.extend(train_y.detach().cpu().numpy())

                opt.zero_grad()
                loss_batch.backward()
                opt.step()
                loss_epoch += loss_batch.item()

            loss_epoch = loss_epoch / len(train_loader)
            loss_epoch_list.append(loss_epoch)

            train_R2, train_MAE, train_MSE, train_RMSE = metrics_regression(epoch_train_labels, epoch_train_preds)

            self.eval()
            with torch.no_grad():
                for x_test, y_test in test_loader:
                    x_test = x_test.long().to(self.device)
                    y_test = y_test.float().unsqueeze(1).to(self.device)
                    test_preds = self(x_test)

                    epoch_test_preds.extend(test_preds.detach().cpu().numpy())
                    epoch_test_labels.extend(y_test.detach().cpu().numpy())
                
            test_R2, test_MAE, test_MSE, test_RMSE = metrics_regression(epoch_test_labels, epoch_test_preds)

            train_R2_list.append(train_R2)
            test_R2_list.append(test_R2)
            
            train_MAE_list.append(train_MAE)
            test_MAE_list.append(test_MAE)
            
            train_MSE_list.append(train_MSE)
            test_MSE_list.append(test_MSE)
            
            train_RMSE_list.append(train_RMSE)
            test_RMSE_list.append(test_RMSE)

            if C.verbose:
                print(f'Fold_{k}/{5} | Epoch:{epoch+1}/{epochs} | Loss:{loss_epoch:.4f} | Train_R2:{train_R2:.4f} | Test_R2:{test_R2:.4f} | Test_MAE:{test_MAE:.4f} | Test_MSE:{test_MSE:.4f} | Test_RMSE:{test_RMSE:.4f}')

            if test_R2 > best_r2:
                best_r2 = test_R2
                best_epoch = epoch
                best_preds = epoch_test_preds[:]
                best_labels = epoch_test_labels[:]
                best_MAE = test_MAE
                best_MSE = test_MSE
                best_RMSE = test_RMSE
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    logging.info(f'Early stopping at epoch {epoch+1}, best epoch {best_epoch+1}, best R2 {best_r2:.4f}')
                    break

        if C.save_plots:
            plot_R2(train_R2_list, test_R2_list, fold_output_dir)
            plot_MAE(train_MAE_list, test_MAE_list, fold_output_dir)
            plot_MSE(train_MSE_list, test_MSE_list, fold_output_dir)
            plot_RMSE(train_RMSE_list, test_RMSE_list, fold_output_dir)
            plot_loss_curve(loss_epoch_list, fold_output_dir)
            fold_fig_path = os.path.join(fold_output_dir, f'pred_vs_true.png')
            plot_pred_vs_true(best_labels, best_preds, fold_fig_path, title=f'Fold {k} Prediction vs True')

        return loss_epoch_list, best_r2, best_MAE, best_MSE, best_RMSE, best_preds, best_labels

    @staticmethod
    def give_num(num=1024, l=32, m=32):
        a = np.array([x for x in range(num)])
        a = a.reshape((l,m))
        a = np.transpose(a,(1,0))
        a = a.reshape([-1,])
        return a


    @staticmethod
    def auto_generate_parameters(new_size):
        l = math.floor(math.sqrt(new_size))
        m = math.ceil(new_size / l)
        size = l * m
        return size, l, m


    @staticmethod
    def Generator_matrix_auto(new_size):
        size, l, m = EAPCR.auto_generate_parameters(new_size)
        num_list = EAPCR.give_num(size, l, m)
        num_list = num_list[num_list < new_size]
        M = np.zeros((new_size, new_size))
        for i in range(len(num_list)):
            num = num_list[i]
            M[i][num] = 1
        return M, size, l, m

