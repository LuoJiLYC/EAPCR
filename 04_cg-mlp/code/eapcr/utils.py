import json
import random
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset

import model as M
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_image_folder(root_dir):
    root_dir = Path(root_dir)
    data = []
    labels = []

    class_dirs = sorted(path for path in root_dir.iterdir() if path.is_dir())
    if len(class_dirs) != 10:
        raise ValueError(f"Expected 10 class directories under {root_dir}, got {len(class_dirs)}")

    for label, class_dir in enumerate(class_dirs):
        for image_path in sorted(class_dir.glob("*.png")):
            with Image.open(image_path) as image:
                array = np.asarray(image.convert("L"), dtype=np.float32)
                array = (array // 85).astype(np.float32).reshape(-1)
            data.append(array)
            labels.append(label)

    if not data:
        raise FileNotFoundError(f"No PNG images found under: {root_dir}")

    return np.stack(data), np.asarray(labels, dtype=np.int64)


class CustomDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


def create_dataloader(train_features, train_labels, test_features, test_labels, batch_size=32):
    train_dataset = CustomDataset(train_features, train_labels)
    test_dataset = CustomDataset(test_features, test_labels)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader


def preprocess_eapcr(train_x, test_x):
    unique_vals = sorted(np.unique(train_x))
    pixel_map = {value: index for index, value in enumerate(unique_vals)}
    remap = np.vectorize(lambda value: pixel_map.get(value, 0))
    return remap(train_x), remap(test_x)


def build_eapcr(
    num_embed,
    num_features,
    class_num,
    device,
    embed_dim,
    atten_activation,
    conv_channels,
    conv_kernel_size,
    conv_stride,
    conv_padding,
    batchnorm,
    cnn_activation,
    pool_kernel_size,
    pool_stride,
    cnn_dropout,
    res_hidden,
    res_activation,
    res_dropout,
    cls_hidden,
    cls_activation,
    cls_dropout,
):
    model = M.EAPCR(
        num_embed=num_embed,
        num_features=num_features,
        class_num=class_num,
        device=device,
        embed_dim=embed_dim,
        atten_activation=atten_activation,
        conv_channels=conv_channels,
        conv_kernel_size=conv_kernel_size,
        conv_stride=conv_stride,
        conv_padding=conv_padding,
        batchnorm=batchnorm,
        cnn_activation=cnn_activation,
        pool_kernel_size=pool_kernel_size,
        pool_stride=pool_stride,
        cnn_dropout=cnn_dropout,
        res_hidden=res_hidden,
        res_activation=res_activation,
        res_dropout=res_dropout,
        cls_hidden=cls_hidden,
        cls_activation=cls_activation,
        cls_dropout=cls_dropout,
    )
    num_params = sum(p.numel() for p in model.parameters())
    model_structure = str(model)
    return model, num_params, model_structure


def train_test_one(train_loader, test_loader, model, epochs, lr):
    loss_fn = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=lr)
    history = {
        "loss_epoch_list": [],
        "train_accuracy_list": [],
        "test_accuracy_list": [],
    }

    test_metrics_dict = {}
    for epoch in range(1, epochs + 1):
        loss_epoch = train_model_one_epoch(train_loader, model, loss_fn, opt)
        loss_epoch = loss_epoch / len(train_loader)
        history["loss_epoch_list"].append(loss_epoch)

        train_metrics_dict = test_model_one_epoch(train_loader, model)
        test_metrics_dict = test_model_one_epoch(test_loader, model)

        train_accuracy = train_metrics_dict["accuracy"]
        test_accuracy = test_metrics_dict["accuracy"]
        history["train_accuracy_list"].append(train_accuracy)
        history["test_accuracy_list"].append(test_accuracy)

        print(
            f"Epoch:{epoch}/{epochs} | Loss:{loss_epoch:.4f} | "
            f"Train_acc:{train_accuracy * 100:.4f}% | Test_acc:{test_accuracy * 100:.4f}%"
        )

    return history, test_metrics_dict


def train_model_one_epoch(train_loader, model, loss_fn, opt):
    model.train()
    loss_epoch = 0
    for train_x, train_y in train_loader:
        train_x = train_x.float().to(model.device)
        train_y = train_y.long().to(model.device)
        preds = model(train_x)
        loss_batch = loss_fn(preds, train_y)
        opt.zero_grad()
        loss_batch.backward()
        opt.step()
        loss_epoch += loss_batch.item()
    return loss_epoch


def test_model_one_epoch(test_loader, model):
    epoch_test_preds = []
    epoch_test_labels = []

    model.eval()
    with torch.no_grad():
        for x_test, y_test in test_loader:
            x_test = x_test.float().to(model.device)
            y_test = y_test.long().to(model.device)
            outputs = model(x_test)
            probas = outputs.softmax(dim=1)
            _, top_class = torch.max(probas, 1)

            epoch_test_preds.extend(top_class.cpu().numpy())
            epoch_test_labels.extend(y_test.cpu().numpy())

    return metrics_classification(epoch_test_labels, epoch_test_preds)


def metrics_classification(all_labels, all_preds):
    labels = list(range(10))
    accuracy = accuracy_score(all_labels, all_preds)
    conf_matrix = confusion_matrix(all_labels, all_preds, labels=labels)

    recall_per_class = recall_score(all_labels, all_preds, labels=labels, average=None, zero_division=0)
    precision_per_class = precision_score(all_labels, all_preds, labels=labels, average=None, zero_division=0)
    f1_per_class = f1_score(all_labels, all_preds, labels=labels, average=None, zero_division=0)

    metrics_dict = {
        "accuracy": round(accuracy, 4),
        "recall_per_class": np.round(recall_per_class, 4),
        "precision_per_class": np.round(precision_per_class, 4),
        "f1_per_class": np.round(f1_per_class, 4),
        "macro_recall": round(recall_score(all_labels, all_preds, average="macro", zero_division=0), 4),
        "macro_precision": round(precision_score(all_labels, all_preds, average="macro", zero_division=0), 4),
        "macro_f1": round(f1_score(all_labels, all_preds, average="macro", zero_division=0), 4),
        "weighted_recall": round(recall_score(all_labels, all_preds, average="weighted", zero_division=0), 4),
        "weighted_precision": round(precision_score(all_labels, all_preds, average="weighted", zero_division=0), 4),
        "weighted_f1": round(f1_score(all_labels, all_preds, average="weighted", zero_division=0), 4),
        "conf_matrix": conf_matrix,
    }

    return metrics_dict


def calc_last10_stats(history):
    last10 = history["test_accuracy_list"][-10:]
    mean = float(np.mean(last10))
    std = float(np.std(last10))
    print(f"Last 10 Epochs | Mean: {mean:.4f} | Std: {std:.4f}")
    return mean, std





def plot_accuracy_curve(train_accuracy_list, test_accuracy_list, outpath):
    epochs = range(1, len(train_accuracy_list) + 1)

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_accuracy_list, label="Train Accuracy")
    plt.plot(epochs, test_accuracy_list, label="Test Accuracy")
    plt.title("Train and Test Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    full_path = f"{outpath}_accuracy_plot.png"
    plt.savefig(full_path, dpi=300)
    plt.close()
    print(f"Accuracy curve saved to: {full_path}")

def dump_json(data, full_path):
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [convert(i) for i in obj]
        return obj

    serializable = convert(data)
    s = json.dumps(serializable, indent=4)
    s = re.sub(
        r"\[\n\s+([\d\.\-e]+(?:,\n\s+[\d\.\-e]+)*)\n\s+\]",
        lambda m: "[" + ", ".join(re.findall(r"[\d\.\-e]+", m.group(0))) + "]",
        s,
    )
    with open(f"{full_path}.json", "w", encoding="utf-8") as f:
        f.write(s)

