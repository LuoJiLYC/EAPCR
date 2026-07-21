import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from model_seed import EAPCR


class DavisTextPairs(Dataset):
    def __init__(self, path, amino_to_id, ligand_to_id):
        proteins, ligands, labels = [], [], []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                protein, ligand, label = line.rstrip().split(" ")
                protein_ids = [amino_to_id.get(x, 0) for x in protein[:1200]]
                ligand_ids = [ligand_to_id.get(x, 0) for x in ligand[:85]]
                protein_ids.extend([0] * (1200 - len(protein_ids)))
                ligand_ids.extend([0] * (85 - len(ligand_ids)))
                proteins.append(protein_ids)
                ligands.append(ligand_ids)
                labels.append(float(label))
        self.proteins = torch.tensor(proteins, dtype=torch.long)
        self.ligands = torch.tensor(ligands, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.proteins[index], self.ligands[index], self.labels[index]


def read_mapping(path):
    mapping = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            token, value = line.rstrip().split("\t")
            mapping[token] = int(value)
    return mapping


def concordance_index(y_true, y_pred):
    order = np.argsort(y_true)
    y_true, y_pred = y_true[order], y_pred[order]
    comparable, concordant = 0, 0.0
    for i in range(1, len(y_true)):
        valid = y_true[:i] < y_true[i]
        if np.any(valid):
            differences = y_pred[i] - y_pred[:i][valid]
            concordant += np.sum(differences > 0)
            concordant += 0.5 * np.sum(differences == 0)
            comparable += int(np.sum(valid))
    return float(concordant / comparable)


def rm2_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    corr = np.corrcoef(y_true, y_pred)[0, 1]
    r2 = corr * corr
    denominator = np.sum(y_pred * y_pred)
    k = np.sum(y_true * y_pred) / denominator
    r02 = 1.0 - np.sum((y_true - k * y_pred) ** 2) / np.sum(
        (y_true - np.mean(y_true)) ** 2
    )
    return float(r2 * (1.0 - math.sqrt(abs(r2 - r02))))


def calculate_metrics(y_true, y_pred):
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "mse": mse,
        "ci": concordance_index(y_true, y_pred),
        "rm2": rm2_score(y_true, y_pred),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(math.sqrt(mse)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def evaluate(model, loader, device):
    model.eval()
    true_values, predictions = [], []
    with torch.inference_mode():
        for proteins, ligands, labels in loader:
            outputs = model(
                proteins.to(device, non_blocking=True),
                ligands.to(device, non_blocking=True),
            )
            true_values.append(labels.numpy())
            predictions.append(outputs.cpu().numpy())
    y_true = np.concatenate(true_values).reshape(-1)
    y_pred = np.concatenate(predictions).reshape(-1)
    return calculate_metrics(y_true, y_pred), y_true, y_pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["eapcr", "eacr"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="results/reproduced")
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.4)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)

    data_dir = Path(args.data_dir)
    amino_to_id = read_mapping(data_dir / "amnio2id.txt")
    ligand_to_id = read_mapping(data_dir / "ligand2id.txt")
    train_dataset = DavisTextPairs(
        data_dir / "train.txt", amino_to_id, ligand_to_id
    )
    test_dataset = DavisTextPairs(
        data_dir / "test.txt", amino_to_id, ligand_to_id
    )
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        pin_memory=True,
        num_workers=0,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=0,
    )

    model = EAPCR(
        dropout_prob=args.dropout,
        use_permutation=args.model == "eapcr",
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    criterion = nn.MSELoss()
    run_dir = Path(args.output_dir) / args.model / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    history_path = run_dir / "history.csv"
    fields = [
        "epoch", "train_mse", "test_mse", "test_ci", "test_rm2",
        "test_mae", "test_rmse", "test_r2", "seconds",
    ]
    final_metrics = final_true = final_predictions = None

    with history_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            started = time.time()
            model.train()
            loss_sum, sample_count = 0.0, 0
            for proteins, ligands, labels in train_loader:
                proteins = proteins.to(device, non_blocking=True)
                ligands = ligands.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                predictions = model(proteins, ligands)
                loss = criterion(predictions, labels)
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * len(labels)
                sample_count += len(labels)
            final_metrics, final_true, final_predictions = evaluate(
                model, test_loader, device
            )
            row = {
                "epoch": epoch,
                "train_mse": loss_sum / sample_count,
                **{f"test_{key}": value for key, value in final_metrics.items()},
                "seconds": time.time() - started,
            }
            writer.writerow(row)
            handle.flush()
            print(json.dumps(row), flush=True)

    with (run_dir / "final_predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["true_value", "predicted_value"])
        writer.writerows(zip(final_true, final_predictions))
    result = {
        "model": args.model,
        "seed": args.seed,
        "protocol": "original_fixed_train_test",
        "reported_epoch": args.epochs,
        "train_count": len(train_dataset),
        "test_count": len(test_dataset),
        "final_test": final_metrics,
        "args": vars(args),
        "model_parameters": {
            "hidden_embedding": 192,
            "cnn_filters": 128,
            "patch_dim": 128,
        },
    }
    (run_dir / "final_metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
