import pandas as pd
import os
from torch.utils.data import Dataset
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, roc_auc_score
import matplotlib.pyplot as plt
import config as C
import seaborn as sns
from matplotlib.patches import Patch


def Get_Datas_CSV_all(csv_path):
    df = pd.read_csv(csv_path)
    # x = df.iloc[:, :-1].values
    # y = df.iloc[:, -1].values
    x = df.iloc[:, 1:].values
    y = df.iloc[:, 0].values
    return x, y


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


def metrics_classification(model, data_loader, device):
    all_preds = []
    all_labels = []
    
    for x_test, y_test in data_loader:
        x_test = x_test.long().to(device)
        y_test = y_test.long().to(device)

        outputs = model(x_test)
        probas = outputs.softmax(dim=1)
        top_prob, top_class = torch.max(probas, 1)
        all_preds.extend(top_class.cpu().numpy())
        all_labels.extend(y_test.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_preds)
    conf_matrix = confusion_matrix(all_labels, all_preds)
    
    recall_per_class = recall_score(all_labels, all_preds, average=None, zero_division=0)
    precision_per_class = precision_score(all_labels, all_preds, average=None, zero_division=0)
    f1_per_class = f1_score(all_labels, all_preds, average=None, zero_division=0)

    macro_recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    macro_precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)

    return accuracy, recall_per_class, precision_per_class, f1_per_class, macro_recall, macro_precision, macro_f1, conf_matrix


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



def plot_confusion_heatmap(all_labels, all_preds, topk_index):

    conf_matrix = confusion_matrix(all_labels, all_preds)

    prec1 = precision_score(all_labels, all_preds, average='binary', pos_label=1, zero_division=0)
    rec1  = recall_score(all_labels, all_preds, average='binary', pos_label=1, zero_division=0)
    f11   = f1_score(all_labels, all_preds, average='binary', pos_label=1, zero_division=0)

    plt.figure(figsize=(8, 6))
    ax = sns.heatmap(
        conf_matrix,
        annot=True,
        fmt="d",
        cmap='Blues',
        xticklabels=["Predicted Normal", "Predicted Anomaly"],
        yticklabels=["Actual Normal", "Actual Anomaly"],
        annot_kws={"size": 20},
        cbar=False
    )

    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    plt.title(f"F1:{f11:.4f},precision:{prec1:.4f},recall:{rec1:.4f}",fontsize=20)
    plt.tight_layout()

    save_path = os.path.join(C.outpath, f"output_matrix_{topk_index}.png")
    plt.savefig(save_path, dpi=300)
    plt.close()

    return prec1, rec1, f11




def plot_score_hist_with_threshold(top_k_mean, label_list, best_threshold, topk_index, f11, prec1, rec1):

    label_name_map = {0: "Normal Sample", 1: "Anomaly Sample"}

    data = pd.DataFrame({"Data": top_k_mean, "Label": label_list})

    plt.figure(figsize=(10, 5))
    ax = plt.gca()

    label_classes = sorted(data["Label"].unique())
    label_colors = sns.color_palette(n_colors=len(label_classes))

    sns.histplot(
        data=data,
        x="Data",
        hue="Label",
        bins=60,
        stat="density",
        common_norm=False,
        alpha=0.7,
        edgecolor="black",
        linewidth=0.5,
        ax=ax,
        legend=False
    )

    threshold_line = ax.axvline(
        x=best_threshold,
        color="red",
        linestyle="--",
        linewidth=2,
        label="Best Threshold"
    )

    custom_handles = [
        Patch(
            facecolor=label_colors[i],
            edgecolor="black",
            label=label_name_map.get(label, str(label))
        )
        for i, label in enumerate(label_classes)
    ]
    custom_handles.append(threshold_line)
    ax.legend(handles=custom_handles, loc="upper right")

    ax.set_xlabel('Reconstruction Error')
    ax.set_ylabel('Histogram Density')
    ax.grid(True)

    plt.title(f"Top-k:{topk_index} , F1:{f11:.4f} , Precision:{prec1:.4f}, recall:{rec1:.4f}", fontsize=20)

    plt.tight_layout()

    save_path = os.path.join(C.outpath, f"normal_and_abnormal_cls_{topk_index}.png")
    plt.savefig(save_path, dpi=300)
    plt.close()

    return save_path
