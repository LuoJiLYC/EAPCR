import os
import glob
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, roc_auc_score, average_precision_score
from torch.utils.data import Dataset, IterableDataset
import pandas as pd
import config as C




class CustomDataset(Dataset):
    def __init__(self, time_window, labels):
        self.time_window = time_window
        self.labels = labels
        
    def __len__(self):
        return len(self.labels)
        
    def __getitem__(self, index):
        data_time = self.time_window[index]
        label = self.labels[index]
        return data_time, label



def Get_Datas_CSV(data_file, test_size):
    df = pd.read_excel(data_file)

    data = df.iloc[:, 1:-1].values
    label = df.iloc[:, -1].values

    split_idx = int((1-test_size)* len(data))

    train_data = data[:split_idx]
    test_data = data[split_idx:]

    train_labels = label[:split_idx]
    test_labels = label[split_idx:]

    return train_data, test_data, train_labels, test_labels


def Get_Datas_CSV_all(data_file):
    df = pd.read_csv(data_file)
    data = df.iloc[:, 1:-1].values
    label = df.iloc[:, -1].values
    
    return data, label


# def create_dataset(data ,labels , window_size, stride=1):

    # X, y = [], []
    # T, F = data.shape
  
    # for i in range(0, T-window_size+1, 1):
        # X.append(data[i:i+window_size, :])
        # y.append(labels[i+window_size-1])

    # return np.array(X), np.array(y)



def create_dataset(data, labels, window_size, stride=1):
    data = np.asarray(data)
    labels = np.asarray(labels).ravel()

    X, y = [], []
    T = len(labels)
    i = 0
    while i < T:
        j = i
        while j < T and labels[j] == labels[i]:
            j += 1
        # print(j)
        for s in range(i, j-window_size+1, stride):
            X.append(data[s:s+window_size])
            y.append(labels[s+window_size-1])
        i = j
    return np.array(X), np.array(y)


def _gen(data, labels, window_size, stride):
    data   = np.asarray(data, dtype=np.float32)
    labels = np.asarray(labels).ravel()
    T = len(labels)
    i = 0
    while i < T:
        j = i
        while j < T and labels[j] == labels[i]:
            j += 1
        for s in range(i, j - window_size + 1, stride):
           yield data[s:s+window_size], labels[s+window_size-1]
        i = j


# def count_windows(labels, W, stride=1):
    # labels = np.asarray(labels).ravel()
    # T = len(labels)
    # i = 0
    # total = 0
    # while i < T:
        # j = i
        # while j < T and labels[j] == labels[i]:
            # j += 1
        # n = j - i - W + 1
        # if n > 0:
            # total += (n + stride - 1) // stride
        # i = j
    # return total



def count_windows(labels, W, stride=1):
    labels = np.asarray(labels).ravel()
    T = len(labels)
    i = 0
    total = 0
    while i < T:
        j = i
        while j < T and labels[j] == labels[i]:
            j += 1
        L = j - i
        if L >= W:
            total += (L - W) // stride + 1
            # print((L - W) // stride + 1)
            # exit()
        i = j
    return total



class WindowDS(IterableDataset):
    def __init__(self, data, labels, window_size, stride=1):
        self.data = data
        self.labels = labels
        self.window_size = window_size
        self.stride = stride
        self._len = count_windows(self.labels, self.window_size, self.stride)
    def __len__(self):
        
        return self._len
        
    def __iter__(self):
        return _gen(self.data, self.labels, self.window_size, self.stride)



def plot_confusion_matrix(conf_matrix):
    plt.figure(figsize=(8, 6))

    num_classes = conf_matrix.shape[0]  
    class_names = [str(i) for i in range(num_classes)]

    sns.heatmap(
        conf_matrix,
        annot=True,
        fmt='d',
        cmap=plt.cm.Blues,
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws={'size': 20}
    )

    plt.xlabel('Predicted Labels', fontsize=20)
    plt.ylabel('True Labels', fontsize=20)
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)

    full_path = os.path.join(f'{C.outpath}', 'confusion_matrix.png')
    plt.savefig(full_path, dpi=300)
    plt.close()
    print(f"Confusion matrix saved to: {full_path}")


def plot_loss_curve(loss_history):
    epochs = range(1, len(loss_history) + 1)

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, loss_history, label='Loss')
    plt.title('Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    full_path = os.path.join(f'{C.outpath}', 'loss.png')
    plt.savefig(full_path, dpi=300)
    print(f"Loss curve saved to: {full_path}")


def plot_accuracy_curve(train_accuracy_list, test_accuracy_list):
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
    
    full_path = os.path.join(f'{C.outpath}', 'accuracy_plot.png')
    plt.savefig(full_path, dpi=300)
    plt.close()
    print(f"Accuracy curve saved to: {full_path}")



def metrics_classification(all_labels, all_preds, all_probs=None):
    """
    Returns:
        accuracy, recall_per_class, precision_per_class, f1_per_class,
        macro_recall, macro_precision, macro_f1,
        weighted_recall, weighted_precision, weighted_f1,
        conf_matrix,
        pr_auc_class1,            # None if all_probs is None
        pr_auc_per_class,         # np.ndarray, length = num_classes
    """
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

    pr_auc_class1 = None
    pr_auc_per_class = None
    if all_probs is not None:
        all_labels_np = np.asarray(all_labels)
        all_probs_np = np.asarray(all_probs)
        num_classes = all_probs_np.shape[1]
        pr_auc_per_class = np.zeros(num_classes, dtype=np.float64)
        for c in range(num_classes):
            y_bin = (all_labels_np == c).astype(int)
            if y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
                # 没有正样本/全正样本 -> AP 未定义，置 NaN
                pr_auc_per_class[c] = float('nan')
            else:
                pr_auc_per_class[c] = average_precision_score(y_bin, all_probs_np[:, c])
        # 1 类 (异常类) 的 PR-AUC
        if num_classes >= 2:
            pr_auc_class1 = float(pr_auc_per_class[1])
        else:
            pr_auc_class1 = float(pr_auc_per_class[0])

    return (accuracy, recall_per_class, precision_per_class, f1_per_class,
            macro_recall, macro_precision, macro_f1,
            weighted_recall, weighted_precision, weighted_f1,
            conf_matrix, pr_auc_class1, pr_auc_per_class)




def upsample_minority_to_ratio(X, y, target_pos_ratio=0.30, random_seed=42, shuffle=True):
    """
    X: np.ndarray, shape (N, T, F) 或 (N, ...)
    y: np.ndarray, shape (N,)
    target_pos_ratio: 目标正类(=1)占比，例如 0.30 表示 7:3
    """
    assert X.shape[0] == y.shape[0], "X 与 y 的样本数不一致"
    assert 0 < target_pos_ratio < 1, "target_pos_ratio 应在 (0,1) 内"
    rng = np.random.default_rng(random_seed)

    N = y.shape[0] 
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_pos = pos_idx.size
    n_neg = neg_idx.size
    curr_ratio = n_pos / N if N > 0 else 0.0

    print(f"[Before] total={N}, class0={n_neg}, class1={n_pos}, pos_ratio={curr_ratio:.4f}")

    # 若当前正类占比已不低于目标占比，则不做上采样
    if curr_ratio >= target_pos_ratio or n_pos == 0:
        if n_pos == 0:
            print("[WARN] 数据中没有正类(=1)，无法对正类上采样。返回原数据。")
        else:
            print("[Info] 当前正类占比已≥目标占比，不做上采样。")
        X_out, y_out = X, y
    else:
        # 解方程 (n_pos + k) / (N + k) = target_pos_ratio
        # 得 k = (target*N - n_pos) / (1 - target)
        k_float = (target_pos_ratio * N - n_pos) / (1.0 - target_pos_ratio)
        k = int(np.ceil(k_float))
        # 有放回抽样 k 个正类样本
        sampled_pos = rng.choice(pos_idx, size=k, replace=True)

        X_up = np.concatenate([X, X[sampled_pos]], axis=0)
        y_up = np.concatenate([y, y[sampled_pos]], axis=0)

        if shuffle:
            perm = rng.permutation(X_up.shape[0])
            X_up = X_up[perm]
            y_up = y_up[perm]

        X_out, y_out = X_up, y_up

        # 统计新比例
        n_pos_new = int((y_out == 1).sum())
        n_neg_new = int((y_out == 0).sum())
        N_new = y_out.shape[0]
        print(f"[After ] total={N_new}, class0={n_neg_new}, class1={n_pos_new}, pos_ratio={n_pos_new/N_new:.4f}")

    return X_out, y_out
    
    

def downsample_negative_to_ratio(X, y, target_pos_ratio=0.30, random_seed=42, shuffle=True):
    """
    X: np.ndarray, shape (N, T, F) 或 (N, ...)
    y: np.ndarray, shape (N,)
    target_pos_ratio: 目标正类(=1)占比，例如 0.30 表示 7:3
    策略：在正类占比低于目标时，随机下采样负类至恰好（或略高于）目标占比。
    """
    assert X.shape[0] == y.shape[0], "X 与 y 的样本数不一致"
    assert 0 < target_pos_ratio < 1, "target_pos_ratio 应在 (0,1) 内"
    rng = np.random.default_rng(random_seed)

    N = y.shape[0]
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_pos = pos_idx.size
    n_neg = neg_idx.size
    curr_ratio = n_pos / N if N > 0 else 0.0

    print(f"[Before] total={N}, class0={n_neg}, class1={n_pos}, pos_ratio={curr_ratio:.4f}")

    # 若当前正类占比已不低于目标占比，则不做下采样
    if curr_ratio >= target_pos_ratio or n_neg == 0:
        if n_neg == 0:
            print("[WARN] 数据中没有负类(=0)，无法对负类下采样。返回原数据。")
        else:
            print("[Info] 当前正类占比已≥目标占比，不做下采样。")
        X_out, y_out = X, y
    else:
        # 目标：n_pos / (n_pos + n_neg_keep) = target_pos_ratio
        # 解得：n_neg_keep = n_pos * (1 - target) / target
        n_neg_keep_float = n_pos * (1.0 - target_pos_ratio) / target_pos_ratio
        # 取 floor，保证最终比例 >= 目标（因分母更小或相等）
        n_neg_keep = int(np.floor(n_neg_keep_float))

        # 边界：若所需负类数 ≥ 现有负类数，说明当前已满足或超过目标（理论上不会进来，因为上面已判断 curr_ratio < target）
        n_neg_keep = min(n_neg_keep, n_neg)

        # 随机保留 n_neg_keep 个负类 + 全部正类
        kept_neg = rng.choice(neg_idx, size=n_neg_keep, replace=False)
        keep_idx = np.concatenate([pos_idx, kept_neg])

        X_ds = X[keep_idx]
        y_ds = y[keep_idx]

        if shuffle:
            perm = rng.permutation(X_ds.shape[0])
            X_ds = X_ds[perm]
            y_ds = y_ds[perm]

        X_out, y_out = X_ds, y_ds

        # 统计新比例
        n_pos_new = int((y_out == 1).sum())
        n_neg_new = int((y_out == 0).sum())
        N_new = y_out.shape[0]
        print(f"[After ] total={N_new}, class0={n_neg_new}, class1={n_pos_new}, pos_ratio={n_pos_new/N_new:.4f}")

    return X_out, y_out
