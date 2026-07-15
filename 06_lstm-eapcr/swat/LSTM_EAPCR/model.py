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
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, roc_curve
import config as C
import logging
import math


# Tag for ablation; persisted in metrics.json
VARIANT_TAG = "v4_wider_64"


class EAPCR(nn.Module):

    def __init__(self, hidden_size=0, dropout_prob=0, device='CPU', num_features=10):
        super().__init__()

        self.device = device

        self.lstms = nn.ModuleList([
            nn.LSTM(input_size=1, hidden_size=hidden_size, batch_first=True) for _ in range(num_features)
        ])

        T, size, l, m = EAPCR.Generator_matrix_auto(num_features)
        self.T = torch.tensor(T, dtype=torch.float32).to(self.device)

        self.tanh = nn.Tanh()

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=7, stride=3, padding=3),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

        self.pconv = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=7, stride=3, padding=3),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

        # Auto-compute flatten dim by dummy forward
        dummy = torch.zeros(1, 1, num_features, num_features)
        conv_out = self.conv(dummy)
        flat_dim = conv_out.numel() * 2
        self.fc = nn.Sequential(
            nn.Linear(flat_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 2)
        )

        flat_dim_2 = num_features * hidden_size
        self.res = nn.Sequential(
            nn.Linear(flat_dim_2, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 2)
        )

        self.weight = nn.Parameter(torch.tensor(0.0))

        self.to(self.device)

        self.total_params = sum(p.numel() for p in self.parameters())
        print(f"[{VARIANT_TAG}] Total number of parameters: {self.total_params}")
        logging.info(f"[{VARIANT_TAG}] Total number of parameters: {self.total_params}")


    def forward(self, x):
        lstm_outputs = []
        for i, lstm in enumerate(self.lstms):
            xi = x[:, :, i].unsqueeze(-1)
            yi, (h_n, c_n) = lstm(xi)
            vec_last = yi[:, -1, :]
            lstm_outputs.append(vec_last)
        E = torch.stack(lstm_outputs, dim=1)

        R = E.reshape(E.size(0), -1)
        R = self.res(R)

        ET = E.transpose(1, 2)
        A = torch.matmul(E, ET)
        PA = torch.matmul(self.T, A)
        PA = torch.matmul(PA, self.T.transpose(0, 1))
        PA = self.tanh(PA).unsqueeze(1)
        A = self.tanh(A).unsqueeze(1)

        C = self.conv(A)
        PC = self.pconv(PA)

        C_cat = torch.cat((C, PC), dim=1)
        C_cat = C_cat.reshape(C_cat.size(0), -1)
        C_cat = self.fc(C_cat)

        W = torch.sigmoid(self.weight)
        Output = W * C_cat + (1 - W) * R

        return Output


    def train_model(self, train_loader, test_loader, epochs=10, lr=1):

        loss_fn = nn.CrossEntropyLoss()
        opt = optim.Adam(self.parameters(), lr=lr)

        current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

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

        test_pr_auc_c1_list = []
        test_pr_auc_pc_list = []

        for epoch in range(epochs):
            self.train()
            loss_epoch = 0
            epoch_train_preds = []
            epoch_train_labels = []
            epoch_train_probs = []
            epoch_test_preds = []
            epoch_test_labels = []
            epoch_test_probs = []

            for batch_idx, (train_time, train_y) in enumerate(train_loader):
                train_time = train_time.float().to(self.device)
                train_y = train_y.long().to(self.device)
                preds = self(train_time)
                loss_batch = loss_fn(preds, train_y)
                probas = preds.softmax(dim=1)
                top_prob, top_class = torch.max(probas, 1)
                epoch_train_preds.extend(top_class.cpu().numpy())
                epoch_train_labels.extend(train_y.cpu().numpy())
                epoch_train_probs.extend(probas.detach().cpu().numpy())

                opt.zero_grad()
                loss_batch.backward()
                opt.step()
                loss_epoch += loss_batch.item()

            loss_epoch = loss_epoch / len(train_loader)
            loss_epoch_list.append(loss_epoch)

            _ = metrics_classification(epoch_train_labels, epoch_train_preds, epoch_train_probs)

            self.eval()
            with torch.no_grad():
                for time_test, y_test in test_loader:
                    time_test = time_test.float().to(self.device)
                    y_test = y_test.long().to(self.device)
                    outputs = self(time_test)
                    probas_test = outputs.softmax(dim=1)
                    top_prob, top_class = torch.max(probas_test, 1)
                    epoch_test_preds.extend(top_class.cpu().numpy())
                    epoch_test_labels.extend(y_test.cpu().numpy())
                    epoch_test_probs.extend(probas_test.detach().cpu().numpy())

            if epoch == epochs - 1:
                (test_accuracy, test_recall_per_class, test_precision_per_class, test_f1_per_class,
                 test_macro_recall, test_macro_precision, test_macro_f1,
                 test_weighted_recall, test_weighted_precision, test_weighted_f1,
                 test_conf_matrix, test_pr_auc_c1, test_pr_auc_pc) = metrics_classification(
                    epoch_test_labels, epoch_test_preds, epoch_test_probs)
                print(f"[{VARIANT_TAG}] Epoch:{epoch+1}/{epochs} | Loss:{loss_epoch:.4f} | "
                      f"Test_f1_pos:{test_f1_per_class[1]:.4f} | Test_pr_auc_c1:{test_pr_auc_c1:.4f}")
                plot_confusion_matrix(test_conf_matrix)
                plot_loss_curve(loss_epoch_list)

        acc_last = test_accuracy
        recall_per_class_last = test_recall_per_class
        precision_per_class_last = test_precision_per_class
        F1_per_class_last = test_F1_per_class

        recall_macro_last = test_macro_recall
        precision_macro_last = test_macro_precision
        F1_macro_last = test_macro_f1

        recall_weighted_last = test_weighted_recall
        precision_weighted_last = test_weighted_precision
        F1_weighted_last = test_weighted_f1

        print(f"[{VARIANT_TAG}] accuracy: {acc_last:.4f}")
        logging.info(f"[{VARIANT_TAG}] accuracy: {acc_last:.4f}")

        print("Per-class Recall:", np.round(recall_per_class_last, 4))
        logging.info("Per-class Recall: %s", np.round(recall_per_class_last, 4))
        print("Per-class Precision:", np.round(precision_per_class_last, 4))
        logging.info("Per-class Precision: %s", np.round(precision_per_class_last, 4))
        print("Per-class F1:", np.round(F1_per_class_last, 4))
        logging.info("Per-class F1: %s", np.round(F1_per_class_last, 4))

        print("macro Recall:", np.round(recall_macro_last, 4))
        logging.info("macro Recall: %s", np.round(recall_macro_last, 4))
        print("macro Precision:", np.round(precision_macro_last, 4))
        logging.info("macro Precision: %s", np.round(precision_macro_last, 4))
        print("macro F1:", np.round(F1_macro_last, 4))
        logging.info("macro F1: %s", np.round(F1_macro_last, 4))

        print("weighted Recall:", np.round(recall_weighted_last, 4))
        logging.info("weighted Recall: %s", np.round(recall_weighted_last, 4))
        print("weighted Precision:", np.round(precision_weighted_last, 4))
        logging.info("weighted Precision: %s", np.round(precision_weighted_last, 4))
        print("weighted F1:", np.round(F1_weighted_last, 4))
        logging.info("weighted F1: %s", np.round(F1_weighted_last, 4))
        if test_pr_auc_c1 is not None:
            print("PR-AUC class 1 (positive):", round(test_pr_auc_c1, 4))
            print("PR-AUC per class:", np.round(test_pr_auc_pc, 4))
            logging.info("PR-AUC class 1 (positive): %s", round(test_pr_auc_c1, 4))
            logging.info("PR-AUC per class: %s", np.round(test_pr_auc_pc, 4))

        plot_confusion_matrix(test_conf_matrix)
        plot_loss_curve(loss_epoch_list)

    @staticmethod
    def give_num(num=1024, l=32, m=32):
        a = np.array([x for x in range(num)])
        a = a.reshape((l, m))
        a = np.transpose(a, (1, 0))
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
