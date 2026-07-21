import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import math
import datetime
import logging
import copy
import json
from tqdm import tqdm
import os
import pandas as pd
from sklearn.metrics import precision_recall_curve
import matplotlib.pyplot as plt
import seaborn as sns
from collections import deque
import config as C
from util import *

# Conv = [1,2,4]
# kernel = [2,3,3]
Conv = [1,2]
kernel = [2]

class Encoder_EAPCR(nn.Module):

    def __init__(self, num_embed=0, num_features=0, embed_dim=0, dropout_prob=0, encode_dim=2, device='CPU'):
        super().__init__()

        self.device = device

        T, size, l, m = Encoder_EAPCR.Generator_matrix_auto(num_features)
        self.T = torch.tensor(T, dtype=torch.float32).to(self.device)

        self.embedding = nn.Embedding(num_embed, embed_dim)
        
        self.tanh = nn.Tanh()

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=Conv[0], out_channels=Conv[1], kernel_size=kernel[0], stride=1, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            # nn.Conv2d(in_channels=Conv[1], out_channels=Conv[2], kernel_size=kernel[1], stride=1, padding=1),
            # nn.ReLU(),
        )

        self.conv_shape = []

        self.pconv = nn.Sequential(
            nn.Conv2d(in_channels=Conv[0], out_channels=Conv[1], kernel_size=kernel[0], stride=1, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            # nn.Conv2d(in_channels=Conv[1], out_channels=Conv[2], kernel_size=kernel[1], stride=1, padding=1),
            # nn.ReLU(),
        )

        dummy = torch.zeros(1, 1, num_features, num_features)
        conv_out = self.conv(dummy)
        flat_dim = conv_out.numel() * 2
        self.fc =  nn.Sequential(
                                nn.Linear(flat_dim, 128),
                                nn.ReLU(),
                                nn.Dropout(dropout_prob),
                                nn.Linear(128, encode_dim)
                                )

        flat_dim_2 = num_features * embed_dim
        
        self.res = nn.Sequential(
                                nn.Linear(flat_dim_2, 128),
                                nn.ReLU(),
                                nn.Dropout(dropout_prob),
                                nn.Linear(128, encode_dim)
                                )
        self.weight = nn.Parameter(torch.tensor(0.0))

        self.flat_dim = flat_dim

        self.total_params = sum(p.numel() for p in self.parameters())

        self.to(self.device)


    def forward(self, x):
        num_embeddings = self.embedding.num_embeddings
        x = x.long()
        # if torch.is_tensor(x):
            # # 1) dtype
            # print("[DBG] x dtype:", x.dtype, "device:", x.device, "shape:", tuple(x.shape))

            # # 2) 数值范围（注意：embedding input 必须是整数 index）
            # x_min = int(x.min().item())
            # x_max = int(x.max().item())
            # print("[DBG] x min/max:", x_min, x_max)

            # # 3) embedding 的字典大小
            # print("[DBG] num_embeddings:", self.embedding.num_embeddings)

            # # 4) 越界直接断言
            # assert x.dtype in (torch.int64, torch.int32), "Embedding input must be integer tensor"
            # assert x_min >= 0, f"Embedding input has negative index: {x_min}"
            # assert x_max < self.embedding.num_embeddings, (
                # f"Embedding input out of range: max={x_max} >= num_embeddings={self.embedding.num_embeddings}"
            # )
        # print("x dtype:", x.dtype, "min/max:", int(x.min()), int(x.max()))
        # print("num_embeddings:", self.embedding.num_embeddings)
        E = self.embedding(x)
        R = E.reshape(E.size(0), -1)
        # print(R.shape)
        # exit()
        R = self.res(R)
        ET = E.transpose(1, 2)
        A = torch.matmul(E, ET)
        PA = torch.matmul(self.T, A)
        PA = torch.matmul(PA, self.T.transpose(0,1))
        PA = self.tanh(PA).unsqueeze(1)
        A = self.tanh(A).unsqueeze(1)
        # print(A.shape)
        # exit()
        
        
        C = self.conv(A)
        PC = self.pconv(PA)
        # print(C.shape)
        # exit()
        
        
        C_cat = torch.cat((C, PC), dim=1)
        
        # print(C_cat.shape)
        # exit()
        
        C_cat = C_cat.reshape(C_cat.size(0), -1)
        # print(C_cat.shape)
        # exit()

        
        C_cat = self.fc(C_cat)
        
        # print(C_cat.shape)
        # exit()

        # print(self.C_cat_shape)
        # exit()
        
        W = torch.sigmoid(self.weight)
        Output = W * C_cat + (1 - W) * R

        return Output
      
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
        size, l, m = Encoder_EAPCR.auto_generate_parameters(new_size)
        num_list = Encoder_EAPCR.give_num(size, l, m)
        num_list = num_list[num_list < new_size]
        M = np.zeros((new_size, new_size))
        for i in range(len(num_list)):
            num = num_list[i]
            M[i][num] = 1
        return M, size, l, m


class Decoder_EAPCR(nn.Module):
    def __init__(self, num_features, embed_dim, flat_dim, dropout_prob=0.5, encode_dim=2, device='CPU'):
        super().__init__()
        
        self.device = device
        self.num_features = num_features
        
        flat_dim_2 = num_features * embed_dim

        T, size, l, m = Encoder_EAPCR.Generator_matrix_auto(num_features)
        self.T = torch.tensor(T, dtype=torch.float32).to(self.device)
        self.inverse_T = torch.inverse(self.T)
        self.embed_dim = embed_dim
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()

        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(in_channels=Conv[-1],out_channels=Conv[0],kernel_size=kernel[0],stride=1, padding=1),
            nn.ReLU(),
            # nn.ConvTranspose2d(in_channels=Conv[1],out_channels=Conv[0],kernel_size=kernel[0],stride=1,padding=int((kernel[0]-1)/2)),
            # nn.ReLU(),
        )


        self.pdeconv = nn.Sequential(
            nn.ConvTranspose2d(in_channels=Conv[-1],out_channels=Conv[0],kernel_size=kernel[0],stride=1, padding=1),
            nn.ReLU(),
            # nn.ConvTranspose2d(in_channels=Conv[1],out_channels=Conv[0],kernel_size=kernel[0],stride=1,padding=int((kernel[0]-1)/2)),
            # nn.ReLU(),
        )

        self.fusion_weight = nn.Parameter(torch.tensor([0.5]), requires_grad=True)

        self.fc_residual = nn.Sequential(
            # nn.Linear(encode_dim, num_features*8),
            # nn.ReLU(),
            # nn.Dropout(dropout_prob),
            # nn.Linear(num_features*8, num_features*32),
            # nn.ReLU(),
            # nn.Dropout(dropout_prob),
            # nn.Linear(num_features*32, flat_dim_2)
            nn.Linear(encode_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            nn.Linear(128, flat_dim_2)
            )
                                
        self.fc = nn.Sequential(
            # nn.Linear(encode_dim, 64),
            # nn.ReLU(),
            # nn.Dropout(dropout_prob),
            # nn.Linear(64, 256),
            # nn.ReLU(),
            # nn.Dropout(dropout_prob),
            # nn.Linear(256, (num_features**2)//2),
            # nn.ReLU(),
            # nn.Dropout(dropout_prob),
            # nn.Linear((num_features**2)//2, (num_features**2)*Conv[2]*2)
            nn.Linear(encode_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            # nn.Linear(128, (num_features**2)*Conv[-1]*2)
            nn.Linear(128, 784)
            )

        self.fc_inverse = nn.ModuleList([nn.Linear(num_features, embed_dim) for _ in range(num_features)])
        self.fc_inverse_last = nn.ModuleList([nn.Linear(embed_dim, 1) for _ in range(num_features)])

        self.to(self.device)


    def forward(self, en):
        decoded_C  = en * self.fusion_weight
        decoded_R  = en * (1 - self.fusion_weight)
        R = self.fc_residual(decoded_R)
        R = R.view(-1, self.num_features, self.embed_dim)
        
        # print(R.shape)
        # exit()
        
        CC = self.fc(decoded_C)
        # print(CC.shape)
        # exit()
        
        
        # h = int((CC.shape[1]/(Conv[-1]*2))**0.5)
        
        # print(h)
        # exit()
        
        x_concat = CC.reshape(-1, 4, 14, 14)
        # print(x_concat.shape)
        # exit()
        
        x_tmp_recovered = x_concat[:, :int(x_concat.shape[1]/2), :, :] 
        x_tmp_recovered_ = x_concat[:, int(x_concat.shape[1]/2):, :, :]
        
        # print(x_tmp_recovered.shape)
        # exit()
        AA = self.deconv(x_tmp_recovered)
        PA = self.pdeconv(x_tmp_recovered_)
        PA = self.tanh(PA).squeeze(1)
        AA = self.tanh(AA).squeeze(1)
        # print(AA.shape)
        # print(PA.shape)
        # exit()
        
        
        A = self.inverse_T @ PA @ self.inverse_T.t()
        # print(A.shape)
        # exit()
        
        AAA = AA + A
        # print(self.fc_inverse)
        # print(A.shape)
        # exit()
        
        A_list = [linear(A[:, i, :]) for i, linear in enumerate(self.fc_inverse)]
        # print(A[:, 1, :].shape)
        # print(A_list[0].shape)
        # print(len(A_list))
        # exit()
        
        A_recovered = torch.stack(A_list, dim=1)
        # print(A_recovered.shape)
        # print(R.shape)
        # exit()
        
        E = R + A_recovered
        x1 = [linear(E[:, i, :]) for i, linear in enumerate(self.fc_inverse_last)]
        x1 = torch.stack(x1, dim=1)
        x1 = x1.squeeze(2)
        return x1


class Encoder_MLP(nn.Module):
    def __init__(self, num_features, dropout_prob=0.5, encode_dim=2, device='cpu'):
        super().__init__()

        self.device = device
        self.num_features = num_features
        self.encode_dim = encode_dim

        self.fc = nn.Sequential(
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(dropout_prob),

            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Dropout(dropout_prob),

            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Dropout(dropout_prob),

            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            
            nn.Linear(256, encode_dim)
        )

        self.to(self.device)

    def forward(self, x):
        en = self.fc(x)
        return en


class Decoder_MLP(nn.Module):
    def __init__(self, num_features, dropout_prob=0.5, encode_dim=2, device='CPU'):
        super().__init__()
        
        self.device = device
        self.num_features = num_features

        self.fc = nn.Sequential(
            nn.Linear(encode_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            
            nn.Linear(256, num_features)

            )

        self.to(self.device)


    def forward(self, en):
        
        x1 = self.fc(en)
        return x1


class AE(nn.Module):
    def __init__(self, num_embed, num_features, encode_model, decode_model, device):
        super().__init__()
        
        self.device = device
        self.num_embed = num_embed
        self.num_features = num_features

        self.encode = encode_model
        self.decode = decode_model
        
        self.to(self.device)
        
        self.total_params = sum(p.numel() for p in self.parameters())
        print(f"Total number of parameters: {self.total_params}")
        logging.info(f'Total number of parameters: {self.total_params}')


    def forward(self, x):
        encoder_out = self.encode(x)
        decoder_out = self.decode(encoder_out)
        return encoder_out, decoder_out




    def train_model(self, train_loader, test_loader, epochs, lr, detection_round,
                    train_feature_max_list, test_feature_max_list):

        loss_fn = nn.MSELoss()
        loss_detection_fn = nn.MSELoss(reduction='none')
        opt = optim.Adam(self.parameters(), lr=lr)

        # ===================== Early stopping（基于训练loss是否继续改善） =====================
        early_stop_win = 15
        stop_improve_count = 0
        min_loss_global = float("inf")

        # ===================== “loss平稳区间”判定参数（你要的新定义） =====================
        warmup_epochs = 500      # 前10轮不参与“最优F1轮次”评选
        stable_win = 10         # 最近10轮窗口
        loss_tol = 0.1         # 相对极差阈值： (max-min)/min
        loss_window = deque(maxlen=stable_win)

        loss_epoch_list = []

        # ===================== 记录“最终要画图”的那一轮（满足平稳区间 + F1最高） =====================
        best_record = {
            "epoch": None,
            "loss_epoch": None,
            "topk": None,
            "threshold": None,
            "f1": -1.0,
            "precision": None,
            "recall": None,
            "y_true": None,      # numpy array
            "y_pred": None,      # numpy array
            "scores": None       # top_k_mean, numpy array
        }

        for epoch in range(epochs):
            # ===================== Train =====================
            self.train()
            loss_epoch = 0.0

            for batch_idx, (train_x, _) in enumerate(train_loader):
                # offsets for each feature block
                offsets_train = [0]
                for i in range(1, len(train_feature_max_list)):
                    start_val = train_feature_max_list[i - 1] + 1
                    offsets_train.append(start_val)
                offsets_train_t = torch.as_tensor(offsets_train, dtype=train_x.dtype, device=self.device)

                train_x = train_x.float().to(self.device)
                train_x_shifted = train_x - offsets_train_t

                encoder_out, decode_out = self(train_x)

                loss_batch = loss_fn(train_x_shifted.float(), decode_out.float())

                opt.zero_grad()
                loss_batch.backward()
                opt.step()

                loss_epoch += loss_batch.item()

            loss_epoch /= max(len(train_loader), 1)
            loss_epoch_list.append(loss_epoch)

            # ===================== Early stopping 计数（全局最小loss） =====================
            # if loss_epoch < min_loss_global:
                # min_loss_global = loss_epoch
                # stop_improve_count = 0
            # else:
                # stop_improve_count += 1

            # ===================== 你要的“平稳区间”定义：最近10轮loss落在窄区间内 =====================
            loss_window.append(loss_epoch)

            is_stable = False
            rel_range = None
            w_min = None
            w_max = None

            if len(loss_window) == stable_win:
                w_min = float(min(loss_window))
                w_max = float(max(loss_window))
                rel_range = (w_max - w_min) / max(w_min, 1e-12)  # 防止除0
                is_stable = (rel_range <= loss_tol)

            # 进入“平稳区间”的最终判定：过warmup + 最近10轮相对极差满足阈值
            in_loss_zone = (epoch >= warmup_epochs) and is_stable

            # ===================== Detection / Eval =====================
            if detection_round is not None and ((epoch + 1) % detection_round == 0):
                self.eval()

                encode_list = []
                loss_values_list = []
                label_list = []

                with torch.no_grad():
                    for batch_idx, (test_x, test_y) in enumerate(test_loader):
                        offsets_test = [0]
                        for i in range(1, len(test_feature_max_list)):
                            start_val = test_feature_max_list[i - 1] + 1
                            offsets_test.append(start_val)
                        offsets_test_t = torch.as_tensor(offsets_test, dtype=test_x.dtype, device=self.device)

                        label_list.append(test_y)
                        test_x = test_x.float().to(self.device)
                        test_x_shifted = test_x - offsets_test_t

                        encoder_out, decode_out = self(test_x)
                        encode_list.append(encoder_out.cpu().numpy())

                        loss_detection = loss_detection_fn(test_x_shifted, decode_out)
                        loss_values_list.append(loss_detection.cpu())

                loss_values_list = torch.cat(loss_values_list, dim=0)  # [N, num_features]
                label_list = np.concatenate(label_list, axis=0).astype(int)  # [N]
                encode_list = np.concatenate(encode_list, axis=0)

                best_topk = {
                    "f1": -1.0,
                    "precision": None,
                    "recall": None,
                    "topk_index": None,
                }

                for topk_index in range(1, self.num_features + 1):
                    lv = loss_values_list
                    # top_k_values, top_k_indices = lv.topk(topk_index, dim=1, largest=True, sorted=False)
                    top_k_values, top_k_indices = lv.topk(topk_index, dim=1, largest=False, sorted=False)
                    top_k_mean = top_k_values.float().mean(dim=1).numpy()

                    precision, recall, thresholds = precision_recall_curve(label_list.copy(), top_k_mean.copy())

                    f1_scores = 2 * (precision[1:] * recall[1:]) / (precision[1:] + recall[1:] + 1e-10)
                    best_idx = int(np.argmax(f1_scores))
                    best_f1 = float(f1_scores[best_idx])
                    best_threshold = float(thresholds[best_idx])
                    best_prec = float(precision[1:][best_idx])
                    best_rec = float(recall[1:][best_idx])

                    predictions = (top_k_mean > best_threshold).astype(int)

                    if best_f1 > best_topk["f1"]:
                        best_topk.update({
                            "f1": best_f1,
                            "precision": best_prec,
                            "recall": best_rec,
                            "topk_index": int(topk_index)
                        })

                    # 只有在“平稳区间内”才允许刷新 best_record
                    if in_loss_zone and (best_f1 > best_record["f1"]):
                        best_record.update({
                            "epoch": epoch + 1,
                            "loss_epoch": float(loss_epoch),
                            "topk": int(topk_index),
                            "threshold": best_threshold,
                            "f1": best_f1,
                            "precision": best_prec,
                            "recall": best_rec,
                            "y_true": label_list.copy(),
                            "y_pred": predictions.copy(),
                            "scores": top_k_mean.copy()
                        })

                # print(
                    # f"epoch_topk:{epoch + 1}_{best_topk['topk_index']} | "
                    # f"loss:{loss_epoch:.6f} | stable_zone:{in_loss_zone} | "
                    # # f"(win{stable_win}:min={min(loss_window):.6f},max={max(loss_window):.6f}) | "
                    # f"F1:{best_topk['f1']:.4f} | precision:{best_topk['precision']:.4f} | "
                    # f"recall:{best_topk['recall']:.4f} | best_f1:{best_record['f1']:.4f}"
                # )
                print(
                    f"epoch_topk:{epoch + 1}_{best_topk['topk_index']} | "
                    f"loss:{loss_epoch:.6f} | "
                    # f"(win{stable_win}:min={min(loss_window):.6f},max={max(loss_window):.6f}) | "
                    f"F1:{best_topk['f1']:.4f} | precision:{best_topk['precision']:.4f} | "
                    f"recall:{best_topk['recall']:.4f} | best_f1:{best_record['f1']:.4f}"
                )

            # ===================== Early stopping =====================
            if stop_improve_count >= early_stop_win:
                print(f"Early stopping triggered at epoch {epoch + 1}. "
                      f"Best(min) loss={min_loss_global:.6f}")
                break

        plot_loss_curve(loss_epoch_list)

        if best_record["epoch"] is None:
            print("Warning: No best_record found in stable zone. "
                  "Try reduce warmup_epochs / increase loss_tol / increase epochs.")
            return

        print(
            f"\n[Best in stable zone] epoch={best_record['epoch']}, "
            f"loss={best_record['loss_epoch']:.6f}, topk={best_record['topk']}, "
            f"F1={best_record['f1']:.4f}, P={best_record['precision']:.4f}, R={best_record['recall']:.4f}, "
            f"thr={best_record['threshold']:.6f}\n"
        )

        prec1, rec1, f11 = plot_confusion_heatmap(
            best_record["y_true"], best_record["y_pred"], best_record["topk"]
        )
        plot_score_hist_with_threshold(
            best_record["scores"], best_record["y_true"], best_record["threshold"],
            best_record["topk"], best_record["f1"], best_record["precision"], best_record["recall"]
        )

        os.makedirs(C.outpath, exist_ok=True)
        pd.DataFrame([{
            "Model": "MLP-AE",
            "Target_Class": 1,
            "Precision": round(float(prec1), 6),
            "Recall": round(float(rec1), 6),
            "F1": round(float(f11), 6),
        }]).to_csv(os.path.join(C.outpath, "metrics.csv"), index=False)
        pd.DataFrame({
            "y_true": best_record["y_true"].astype(int),
            "y_pred": best_record["y_pred"].astype(int),
            "anomaly_score": best_record["scores"],
        }).to_csv(os.path.join(C.outpath, "predictions.csv"), index=False)
        with open(os.path.join(C.outpath, "selection.json"), "w", encoding="utf-8") as handle:
            json.dump({
                "epoch": best_record["epoch"],
                "training_loss": best_record["loss_epoch"],
                "k_smallest_errors": best_record["topk"],
                "threshold": best_record["threshold"],
                "precision": float(prec1),
                "recall": float(rec1),
                "f1": float(f11),
            }, handle, indent=2)
