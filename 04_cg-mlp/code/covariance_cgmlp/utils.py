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


def normalize_matrix(matrix):
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    matrix = np.abs(matrix).astype(np.float32)
    max_value = float(matrix.max())
    if max_value > 0:
        matrix = matrix / max_value
    np.fill_diagonal(matrix, 1.0)
    return matrix


def calc_correlation_matrix(features, method="distance"):
    features = np.asarray(features, dtype=np.float64)

    if method == "covariance":
        return normalize_matrix(np.cov(features, rowvar=False))

    if method in {"pearson", "pearson_abs"}:
        with np.errstate(invalid="ignore", divide="ignore"):
            corr_matrix = np.corrcoef(features, rowvar=False)
        return normalize_matrix(corr_matrix)

    if method == "spearman":
        from scipy.stats import rankdata

        ranked = np.apply_along_axis(rankdata, 0, features)
        with np.errstate(invalid="ignore", divide="ignore"):
            corr_matrix = np.corrcoef(ranked, rowvar=False)
        return normalize_matrix(corr_matrix)

    if method == "kendall":
        from scipy.stats import kendalltau

        feature_num = features.shape[1]
        corr_matrix = np.zeros((feature_num, feature_num), dtype=np.float32)
        for i in range(feature_num):
            corr_matrix[i, i] = 1.0
            for j in range(i + 1, feature_num):
                value = kendalltau(features[:, i], features[:, j], nan_policy="omit").statistic
                corr_matrix[i, j] = 0.0 if np.isnan(value) else abs(value)
                corr_matrix[j, i] = corr_matrix[i, j]
            if (i + 1) % 50 == 0 or i + 1 == feature_num:
                print(f"Kendall correlation rows done: {i + 1}/{feature_num}")
        return corr_matrix

    if method == "mutual_info":
        from sklearn.feature_selection import mutual_info_regression

        feature_num = features.shape[1]
        corr_matrix = np.zeros((feature_num, feature_num), dtype=np.float32)
        for i in range(feature_num):
            corr_matrix[i, i] = 1.0
            x = features[:, [i]]
            for j in range(i + 1, feature_num):
                value = mutual_info_regression(x, features[:, j], random_state=0, discrete_features=False)[0]
                corr_matrix[i, j] = value
                corr_matrix[j, i] = value
            if (i + 1) % 50 == 0 or i + 1 == feature_num:
                print(f"Mutual information rows done: {i + 1}/{feature_num}")
        return normalize_matrix(corr_matrix)

    if method == "distance":
        try:
            import dcor
        except ImportError as exc:
            raise ImportError("The 'dcor' package is required for distance correlation. Install it with: pip install dcor") from exc

        feature_num = features.shape[1]
        corr_matrix = np.zeros((feature_num, feature_num), dtype=np.float32)
        for i in range(feature_num):
            corr_matrix[i, i] = 1.0
            for j in range(i + 1, feature_num):
                value = dcor.distance_correlation(features[:, i], features[:, j])
                corr_matrix[i, j] = value
                corr_matrix[j, i] = value
            if (i + 1) % 50 == 0 or i + 1 == feature_num:
                print(f"Distance correlation rows done: {i + 1}/{feature_num}")
        return corr_matrix

    raise ValueError(f"Unsupported correlation method: {method}")


def build_groups_from_matrix(corr_matrix, threshold):
    groups = []
    for index in range(corr_matrix.shape[0]):
        group = set(np.where(corr_matrix[index] > threshold)[0])
        if not group:
            group = {index}
        groups.append(group)

    merged_groups = []
    while groups:
        group = groups.pop(0)
        merged = False
        for index, other_group in enumerate(merged_groups):
            if group.issubset(other_group):
                merged_groups[index] = other_group.union(group)
                merged = True
                break
            if other_group.issubset(group):
                merged_groups[index] = group.union(other_group)
                merged = True
                break
        if not merged:
            merged_groups.append(group)

    return [sorted(group) for group in merged_groups]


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


def get_or_create_groups(train_features, train_size, correlation_dir, groups_dir, threshold, method):
    correlation_dir = Path(correlation_dir)
    groups_dir = Path(groups_dir)
    correlation_path = correlation_dir / f"train_{train_size}_{method}.npy"
    group_path = groups_dir / f"train_{train_size}_{method}_{threshold}_cls.txt"

    if group_path.exists():
        return load_groups(group_path), group_path

    correlation_dir.mkdir(parents=True, exist_ok=True)
    groups_dir.mkdir(parents=True, exist_ok=True)

    if correlation_path.exists():
        corr_matrix = np.load(correlation_path)
    else:
        print(f"Calculating correlation matrix: {correlation_path}")
        corr_matrix = calc_correlation_matrix(train_features, method=method)
        np.save(correlation_path, corr_matrix)

    groups = build_groups_from_matrix(corr_matrix, threshold)
    save_groups(groups, group_path)
    print(f"Saved {len(groups)} groups to: {group_path}")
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




