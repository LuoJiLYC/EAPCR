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
from sklearn.preprocessing import StandardScaler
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


def preprocess_mlp(train_x, test_x):
    scaler = StandardScaler()
    train_x = scaler.fit_transform(train_x)
    test_x = scaler.transform(test_x)
    return train_x, test_x


def generate_random_groups(feature_num, min_group_size, max_group_size, seed):
    rng = random.Random(seed)
    indices = list(range(feature_num))
    rng.shuffle(indices)

    groups = []
    while indices:
        group_size = rng.randint(min_group_size, min(max_group_size, len(indices)))
        groups.append(sorted(indices[:group_size]))
        indices = indices[group_size:]

    return groups


def save_groups(groups, group_path):
    group_path = Path(group_path)
    group_path.parent.mkdir(parents=True, exist_ok=True)
    with group_path.open("w", encoding="utf-8") as f:
        for index, group in enumerate(groups, start=1):
            clean_group = [int(feature_index) for feature_index in group]
            f.write(f"Group {index}: {clean_group}\n")


def load_groups(group_path):
    groups = []
    with Path(group_path).open("r", encoding="utf-8") as f:
        for line in f:
            _, numbers = line.strip().split(":", 1)
            numbers = re.sub(r"np\.int64\((-?\d+)\)", r"\1", numbers)
            group = [int(num) for num in re.findall(r"-?\d+", numbers)]
            if group:
                groups.append(group)
    return groups


def get_or_create_groups(feature_num, train_size, groups_dir, min_group_size, max_group_size, seed):
    groups_dir = Path(groups_dir)
    group_path = groups_dir / f"random_{feature_num}_{min_group_size}_{max_group_size}_seed{seed}_cls.txt"

    if group_path.exists():
        return load_groups(group_path), group_path

    groups_dir.mkdir(parents=True, exist_ok=True)
    groups = generate_random_groups(feature_num, min_group_size, max_group_size, seed)
    save_groups(groups, group_path)
    print(f"Saved {len(groups)} random groups to: {group_path}")
    return groups, group_path


def build_cgmlp(
    feature_groups,
    classifier_hidden_layers,
    output_size,
    activation,
    dropout,
    group_hidden_size,
    group_output_size,
    device,
):
    model = M.CGMLP(
        feature_groups=feature_groups,
        classifier_hidden_layers=classifier_hidden_layers,
        output_size=output_size,
        activation=activation,
        dropout=dropout,
        group_hidden_size=group_hidden_size,
        group_output_size=group_output_size,
        device=device,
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
    accuracy = accuracy_score(all_labels, all_preds)
    conf_matrix = confusion_matrix(all_labels, all_preds, labels=list(range(10)))

    recall_per_class = recall_score(all_labels, all_preds, labels=list(range(10)), average=None, zero_division=0)
    precision_per_class = precision_score(all_labels, all_preds, labels=list(range(10)), average=None, zero_division=0)
    f1_per_class = f1_score(all_labels, all_preds, labels=list(range(10)), average=None, zero_division=0)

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

