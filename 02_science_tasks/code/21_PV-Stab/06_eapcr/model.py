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

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=getattr(C, 'cnn_out_channels', 4), kernel_size=cnn_kernel_size, stride=2, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=getattr(C, 'cnn_out_channels', 4), kernel_size=cnn_kernel_size, stride=2, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
        )

        dummy = torch.zeros(1, 1, num_features, num_features)
        conv_out = self.conv1(dummy)
        flat_dim = conv_out.numel() * 2
        self.fc =  nn.Sequential(
                                nn.Linear(flat_dim, getattr(C, 'mlp_hidden', 32)),
                                nn.ReLU(),
                                nn.Dropout(dropout_prob),
                                nn.Linear(getattr(C, 'mlp_hidden', 32), 2)
                                )

        flat_dim_2 = num_features * C.embed_dim
        self.res = nn.Sequential(
                                nn.Linear(flat_dim_2, getattr(C, 'mlp_hidden', 32)),
                                nn.ReLU(),
                                nn.Dropout(dropout_prob),
                                nn.Linear(getattr(C, 'mlp_hidden', 32), 2)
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

        return Output


    def train_model(self, train_loader, test_loader, epochs=10, lr=1, k=0):
        
        fold_output_dir = f"{C.outpath}/fold_{k}"
        os.makedirs(fold_output_dir, exist_ok=True)
        
        loss_fn = nn.CrossEntropyLoss()
        opt = optim.Adam(self.parameters(), lr=lr)

        current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


        patience = getattr(C, 'patience', 50)
        best_acc = 0.0
        no_improve = 0
        best_ep_preds = []
        best_ep_labels = []
        loss_epoch_list = []
        train_accuracy_list = []
        test_accuracy_list = []
        test_recall_per_class_list = []
        test_precision_per_class_list = []
        test_F1_per_class_list = []
        test_recall_macro_list = []
        test_precision_macro_list = []
        test_F1_macro_list = []
        test_recall_weighted_list = []
        test_precision_weighted_list = []
        test_F1_weighted_list = []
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
                train_y = train_y.long().to(self.device)
                preds = self(train_x)
                loss_batch = loss_fn(preds, train_y)
                
                probas = preds.softmax(dim=1)
                top_prob, top_class = torch.max(probas, 1)
                epoch_train_preds.extend(top_class.cpu().numpy())
                epoch_train_labels.extend(train_y.cpu().numpy())

                opt.zero_grad()
                loss_batch.backward()
                opt.step()
                loss_epoch += loss_batch.item()

            loss_epoch = loss_epoch / len(train_loader)
            loss_epoch_list.append(loss_epoch)

            train_accuracy, train_recall_per_class, train_precision_per_class, train_f1_per_class, train_macro_recall, train_macro_precision, train_macro_f1, train_weighted_recall, train_weighted_precision, train_weighted_f1, train_conf_matrix = metrics_classification(epoch_train_labels, epoch_train_preds)

            self.eval()
            with torch.no_grad():
                for x_test, y_test in test_loader:
                    x_test = x_test.long().to(self.device)
                    y_test = y_test.long().to(self.device)
                    outputs = self(x_test)
                    probas = outputs.softmax(dim=1)
                    top_prob, top_class = torch.max(probas, 1)
                    epoch_test_preds.extend(top_class.cpu().numpy())
                    epoch_test_labels.extend(y_test.cpu().numpy())
                
            test_accuracy, test_recall_per_class, test_precision_per_class, test_f1_per_class, test_macro_recall, test_macro_precision, test_macro_f1, test_weighted_recall, test_weighted_precision, test_weighted_f1, test_conf_matrix = metrics_classification(epoch_test_labels, epoch_test_preds)

            train_accuracy_list.append(train_accuracy)
            test_accuracy_list.append(test_accuracy)

            if test_accuracy > best_acc:
                best_acc = test_accuracy
                no_improve = 0
                best_ep_preds = epoch_test_preds[:]
                best_ep_labels = epoch_test_labels[:]
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f'Early stop epoch {epoch+1}')
                    break


            test_recall_per_class_list.append(test_recall_per_class)
            test_precision_per_class_list.append(test_precision_per_class)
            test_F1_per_class_list.append(test_f1_per_class)
            
            test_recall_macro_list.append(test_macro_recall)
            test_precision_macro_list.append(test_macro_precision)
            test_F1_macro_list.append(test_macro_f1)
            
            test_recall_weighted_list.append(test_weighted_recall)
            test_precision_weighted_list.append(test_weighted_precision)
            test_F1_weighted_list.append(test_weighted_f1)

            print(f'Fold_{k}/{5} | Epoch:{epoch+1}/{epochs} | Loss:{loss_epoch:.4f} | Train_acc:{train_accuracy*100:.4f}% | Test_acc:{test_accuracy*100:.4f}% ')

        all_test_preds = best_ep_preds if best_ep_preds else epoch_test_preds
        all_test_labels = best_ep_labels if best_ep_labels else epoch_test_labels

        acc_last = test_accuracy_list[-1]

        recall_per_class_last = test_recall_per_class_list[-1]
        precision_per_class_last = test_precision_per_class_list[-1]
        F1_per_class_last = test_F1_per_class_list[-1]

        recall_macro_last = test_recall_macro_list[-1]
        precision_macro_last = test_precision_macro_list[-1]
        F1_macro_last = test_F1_macro_list[-1]

        recall_weighted_last = test_recall_weighted_list[-1]
        precision_weighted_last = test_precision_weighted_list[-1]
        F1_weighted_last = test_F1_weighted_list[-1]

        plot_accuracy_curve(train_accuracy_list, test_accuracy_list, fold_output_dir)
        plot_confusion_matrix(test_conf_matrix, fold_output_dir)
        plot_loss_curve(loss_epoch_list, fold_output_dir)

        return acc_last, recall_per_class_last, precision_per_class_last, F1_per_class_last, recall_macro_last, precision_macro_last, F1_macro_last, recall_weighted_last, precision_weighted_last, F1_weighted_last, test_conf_matrix, all_test_preds, all_test_labels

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

