#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, log_loss, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(os.environ.get("PARITY_REMAINING_ROOT", "/mnt/data/eapcr_remaining_experiments_20260719"))
N_FEATURES = 20
N_SAMPLES = 2 ** N_FEATURES
K = 8
NEW_SUPPORT_IDS = list(range(100, 105))
EXP1_TRAIN_SIZES = [5000, 10000, 20000, 30000]
EXP1_SEEDS = list(range(100, 110))
EXP2_SEEDS = list(range(200, 210))
EXP3A_SEEDS = list(range(300, 310))
LAYOUTS = ["paired_adj", "paired_dispersed"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_DIR = ROOT / "data_generation"
SPLIT_DIR = ROOT / "splits"
RESULT_DIR = ROOT / "results"
LOG_DIR = ROOT / "training_curves"
PRED_DIR = ROOT / "predictions"
ENV_DIR = ROOT / "environment"
for path in [DATA_DIR, SPLIT_DIR, RESULT_DIR, LOG_DIR, PRED_DIR, ENV_DIR]:
    path.mkdir(parents=True, exist_ok=True)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def append_csv(path, row, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def base_x():
    path = DATA_DIR / "base_X.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    values = np.arange(N_SAMPLES, dtype=np.uint32)
    bits = ((values[:, None] >> np.arange(N_FEATURES - 1, -1, -1, dtype=np.uint32)) & 1).astype(np.uint8)
    np.save(path, bits)
    return np.load(path, mmap_mode="r")


def build_permutation(n):
    r = int(math.isqrt(n))
    while n % r != 0:
        r -= 1
    l = n // r
    idx = torch.arange(n)
    return idx.view(r, l).t().contiguous().view(-1).cpu().numpy().astype(int)


def build_permutation_matrix(n):
    perm = build_permutation(n)
    m = torch.zeros(n, n)
    for i, j in enumerate(perm):
        m[i, int(j)] = 1.0
    return m


def support_positions():
    path = DATA_DIR / "positions_remaining.csv"
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    starts = [1, 2, 4, 5, 7]
    perm = build_permutation(N_FEATURES).tolist()
    rows = []
    for pid, start in zip(NEW_SUPPORT_IDS, starts):
        adj = list(range(start, start + K))
        rows.append({"k": K, "position_type": "paired_adj", "position_set_id": pid, "positions": json.dumps(adj)})
        rows.append({"k": K, "position_type": "paired_dispersed", "position_set_id": pid, "positions": json.dumps([perm[p] for p in adj])})
    write_csv(path, rows, ["k", "position_type", "position_set_id", "positions"])
    return rows


def positions_for(ptype, pid):
    for row in support_positions():
        if row["position_type"] == ptype and int(row["position_set_id"]) == int(pid):
            return json.loads(row["positions"])
    raise KeyError((ptype, pid))


def parity_labels(X, positions):
    return np.bitwise_xor.reduce(X[:, positions], axis=1).astype(np.uint8)


def config_ids(X, positions):
    bits = np.asarray(X[:, positions], dtype=np.uint8)
    weights = (1 << np.arange(K - 1, -1, -1, dtype=np.uint16)).astype(np.uint16)
    return (bits * weights).sum(axis=1).astype(np.uint16)


def iid_split(seed, train_size):
    path = SPLIT_DIR / f"iid_seed{seed}_n{train_size}.npz"
    if path.exists():
        z = np.load(path)
        return z["train_idx"], z["val_idx"], z["test_idx"]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N_SAMPLES).astype(np.int32)
    n_test = int(0.2 * N_SAMPLES)
    pool = perm[:-n_test]
    val_size = min(max(2000, int(0.2 * train_size)), 50000, len(pool) - train_size)
    train_idx = pool[:train_size]
    val_idx = pool[train_size : train_size + val_size]
    test_idx = perm[-n_test:]
    np.savez_compressed(path, train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)
    return train_idx, val_idx, test_idx


def unseen_config_split(seed, positions, train_size=10000):
    pid = abs(hash(tuple(positions))) % 1_000_000
    path = SPLIT_DIR / f"unseen_cfg_seed{seed}_pos{pid}_n{train_size}.npz"
    if path.exists():
        z = np.load(path)
        return z["train_idx"], z["val_idx"], z["test_idx"], z["train_cfg"], z["val_cfg"], z["test_cfg"]
    X = base_x()
    rng = np.random.default_rng(seed)
    all_cfg = np.arange(2 ** K, dtype=np.uint16)
    labels = np.array([bin(int(c)).count("1") % 2 for c in all_cfg], dtype=np.uint8)
    train_cfg = []
    val_cfg = []
    test_cfg = []
    for label in [0, 1]:
        cfgs = all_cfg[labels == label].copy()
        rng.shuffle(cfgs)
        train_cfg.extend(cfgs[:90])
        val_cfg.extend(cfgs[90:109])
        test_cfg.extend(cfgs[109:128])
    train_cfg = np.array(sorted(train_cfg), dtype=np.uint16)
    val_cfg = np.array(sorted(val_cfg), dtype=np.uint16)
    test_cfg = np.array(sorted(test_cfg), dtype=np.uint16)
    cfg = config_ids(X, positions)

    def sample_from(cfg_set, size):
        eligible = np.flatnonzero(np.isin(cfg, cfg_set)).astype(np.int32)
        return rng.choice(eligible, size=size, replace=False).astype(np.int32)

    train_idx = sample_from(train_cfg, train_size)
    val_idx = sample_from(val_cfg, 20000)
    test_idx = sample_from(test_cfg, 50000)
    np.savez_compressed(
        path,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        train_cfg=train_cfg,
        val_cfg=val_cfg,
        test_cfg=test_cfg,
    )
    return train_idx, val_idx, test_idx, train_cfg, val_cfg, test_cfg


def split_arrays(run):
    X = base_x()
    positions = json.loads(run["positions"])
    if run["split_protocol"] == "iid":
        train_idx, val_idx, test_idx = iid_split(int(run["split_seed"]), int(run["train_size"]))
        train_cfg = val_cfg = test_cfg = None
    else:
        train_idx, val_idx, test_idx, train_cfg, val_cfg, test_cfg = unseen_config_split(int(run["split_seed"]), positions, int(run["train_size"]))
    y_all = parity_labels(X, positions)
    return (
        np.asarray(X[train_idx], dtype=np.float32),
        np.asarray(y_all[train_idx], dtype=np.float32),
        np.asarray(X[val_idx], dtype=np.float32),
        np.asarray(y_all[val_idx], dtype=np.float32),
        np.asarray(X[test_idx], dtype=np.float32),
        np.asarray(y_all[test_idx], dtype=np.float32),
        train_idx,
        val_idx,
        test_idx,
        train_cfg,
        val_cfg,
        test_cfg,
    )


def split_stats(run, ytr, yv, yte, Xtr, Xv, Xte, train_cfg, val_cfg, test_cfg):
    positions = json.loads(run["positions"])
    train_config_count = len(np.unique(config_ids(Xtr.astype(np.uint8), positions)))
    val_config_count = len(np.unique(config_ids(Xv.astype(np.uint8), positions)))
    test_config_count = len(np.unique(config_ids(Xte.astype(np.uint8), positions)))
    return {
        "train_pos_rate": float(np.mean(ytr)),
        "val_pos_rate": float(np.mean(yv)),
        "test_pos_rate": float(np.mean(yte)),
        "train_config_count": train_config_count,
        "val_config_count": val_config_count,
        "test_config_count": test_config_count,
        "train_config_coverage": train_config_count / float(2 ** K),
        "val_config_coverage": val_config_count / float(2 ** K),
        "test_config_coverage": test_config_count / float(2 ** K),
        "protocol_train_config_count": len(train_cfg) if train_cfg is not None else "",
        "protocol_val_config_count": len(val_cfg) if val_cfg is not None else "",
        "protocol_test_config_count": len(test_cfg) if test_cfg is not None else "",
    }


class MLPModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_FEATURES, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class EAPCRModel(nn.Module):
    def __init__(self, kernel=3, variant="full"):
        super().__init__()
        self.variant = variant
        self.embedding = nn.Embedding(2, 128)
        self.register_buffer("perm_matrix", build_permutation_matrix(N_FEATURES))
        pad = kernel // 2
        base_conv = [
            nn.Conv2d(1, 8, kernel_size=kernel, padding=pad),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        ]
        self.conv = nn.Sequential(*base_conv)
        with torch.no_grad():
            cnn_flat = self.conv(torch.zeros(1, 1, N_FEATURES, N_FEATURES)).numel()
        self.residual_mlp = nn.Sequential(nn.Linear(N_FEATURES, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 64), nn.ReLU())
        if variant == "residual_only":
            self.residual_head = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
            return
        branches = {"full": 2, "interaction_only": 2}
        if variant not in branches:
            raise ValueError(f"unknown EAPCR variant: {variant}")
        residual_dim = 0 if variant == "interaction_only" else 64
        self.merge = nn.Sequential(
            nn.Linear(cnn_flat * branches[variant] + residual_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        e = self.embedding(x.long().clamp(0, 1))
        residual = self.residual_mlp(e.mean(dim=2))
        if self.variant == "residual_only":
            return self.residual_head(residual).squeeze(-1)
        a = torch.tanh(torch.bmm(e, e.transpose(1, 2)))
        m = self.perm_matrix
        p = torch.matmul(torch.matmul(m, a), m.t())
        parts = [self.conv(a.unsqueeze(1)).flatten(1), self.conv(p.unsqueeze(1)).flatten(1)]
        if self.variant == "full":
            parts.append(residual)
        return self.merge(torch.cat(parts, dim=1)).squeeze(-1)


def get_config(train_size, model):
    if model == "mlp":
        if train_size <= 10000:
            return {"epochs": 100, "batch_size": 256, "lr": 1e-3}
        return {"epochs": 60, "batch_size": 512, "lr": 5e-4}
    if train_size <= 10000:
        return {"epochs": 100, "batch_size": 256, "lr": 1e-3}
    return {"epochs": 80, "batch_size": 2048, "lr": 1e-3}


def build_model(run):
    if run["model"] == "mlp":
        return MLPModel().to(DEVICE)
    return EAPCRModel(kernel=int(run["kernel"]), variant=run["eapcr_variant"]).to(DEVICE)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def safe_metrics(y, prob):
    pred = (prob > 0.5).astype(np.uint8)
    out = {
        "acc": accuracy_score(y, pred),
        "balanced_acc": balanced_accuracy_score(y, pred),
        "log_loss": log_loss(y, np.clip(prob, 1e-6, 1 - 1e-6)),
        "auprc": average_precision_score(y, prob),
    }
    try:
        out["auroc"] = roc_auc_score(y, prob)
    except ValueError:
        out["auroc"] = float("nan")
    return out, pred


def evaluate(model, X, y, batch_size=8192):
    model.eval()
    probs = []
    losses = []
    crit = nn.BCEWithLogitsLoss(reduction="sum")
    Xt = torch.from_numpy(X).float().to(DEVICE)
    yt = torch.from_numpy(y).float().to(DEVICE)
    with torch.no_grad():
        for i in range(0, len(Xt), batch_size):
            xb = Xt[i : i + batch_size]
            yb = yt[i : i + batch_size]
            logits = model(xb)
            losses.append(crit(logits, yb).item())
            probs.append(torch.sigmoid(logits).detach().cpu().numpy())
    prob = np.concatenate(probs)
    metrics, pred = safe_metrics(y.astype(np.uint8), prob)
    metrics["loss"] = sum(losses) / len(y)
    return metrics, prob, pred


def save_split_artifact(run, train_idx, val_idx, test_idx, train_cfg, val_cfg, test_cfg):
    path = SPLIT_DIR / f"{run['run_id']}_split.npz"
    if path.exists():
        return str(path)
    payload = {"train_idx": train_idx, "val_idx": val_idx, "test_idx": test_idx}
    if train_cfg is not None:
        payload.update({"train_cfg": train_cfg, "val_cfg": val_cfg, "test_cfg": test_cfg})
    np.savez_compressed(path, **payload)
    return str(path)


def train_one(run):
    set_seed(int(run["model_seed"]))
    (
        Xtr,
        ytr,
        Xv,
        yv,
        Xte,
        yte,
        train_idx,
        val_idx,
        test_idx,
        train_cfg,
        val_cfg,
        test_cfg,
    ) = split_arrays(run)
    model = build_model(run)
    parameter_count = count_parameters(model)
    cfg = get_config(int(run["train_size"]), run["model"])
    Xtr_t = torch.from_numpy(Xtr).float().to(DEVICE)
    ytr_t = torch.from_numpy(ytr).float().to(DEVICE)
    loader = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=cfg["batch_size"], shuffle=True)
    opt = optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    crit = nn.BCEWithLogitsLoss()
    best_state = None
    best_val = -1.0
    best_epoch = -1
    no_improve = 0
    log_rows = []
    t0 = time.time()
    for epoch in range(cfg["epochs"]):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total = 0
        grad_norms = []
        for xb, yb in loader:
            opt.zero_grad()
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            grad_norms.append(float(grad_norm.detach().cpu()))
            opt.step()
            total_loss += loss.item() * len(yb)
            total_correct += ((torch.sigmoid(logits) > 0.5).float() == yb).sum().item()
            total += len(yb)
        sched.step()
        val_metrics, _, _ = evaluate(model, Xv, yv)
        train_loss = total_loss / total
        train_acc = total_correct / total
        row = {
            "run_id": run["run_id"],
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["acc"],
            "lr": opt.param_groups[0]["lr"],
            "grad_norm_mean": float(np.mean(grad_norms)) if grad_norms else "",
        }
        log_rows.append(row)
        if val_metrics["acc"] > best_val + 1e-6:
            best_val = val_metrics["acc"]
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= 20 and epoch + 1 >= 30:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    val_metrics, _, _ = evaluate(model, Xv, yv)
    test_metrics, test_prob, test_pred = evaluate(model, Xte, yte)
    split_path = save_split_artifact(run, train_idx, val_idx, test_idx, train_cfg, val_cfg, test_cfg)
    pred_path = PRED_DIR / f"{run['run_id']}_predictions.npz"
    np.savez_compressed(
        pred_path,
        sample_id=test_idx.astype(np.int32),
        y_true=yte.astype(np.uint8),
        y_pred=test_pred.astype(np.uint8),
        prob=test_prob.astype(np.float32),
    )
    write_csv(LOG_DIR / f"{run['run_id']}.csv", log_rows, ["run_id", "epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "grad_norm_mean"])
    stats = split_stats(run, ytr, yv, yte, Xtr, Xv, Xte, train_cfg, val_cfg, test_cfg)
    return {
        "parameter_count": parameter_count,
        "epochs": cfg["epochs"],
        "batch_size": cfg["batch_size"],
        "lr": cfg["lr"],
        "val_acc": val_metrics["acc"],
        "val_balanced_acc": val_metrics["balanced_acc"],
        "val_auroc": val_metrics["auroc"],
        "val_auprc": val_metrics["auprc"],
        "val_loss": val_metrics["loss"],
        "test_acc": test_metrics["acc"],
        "test_balanced_acc": test_metrics["balanced_acc"],
        "test_auroc": test_metrics["auroc"],
        "test_auprc": test_metrics["auprc"],
        "test_loss": test_metrics["loss"],
        "best_epoch": best_epoch,
        "epochs_run": len(log_rows),
        "checkpoint_id": f"{run['run_id']}_best_epoch_{best_epoch}",
        "split_file": split_path,
        "prediction_file": str(pred_path),
        "train_time_sec": round(time.time() - t0, 2),
        "peak_mem_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if DEVICE.type == "cuda" else 0.0,
        "status": "success",
        "error": "",
        **stats,
    }


def run_config_rows():
    rows = []
    run_index = 0
    pos_rows = support_positions()

    def add_run(experiment, split_protocol, train_size, seed, pos, model, model_variant, kernel, eapcr_variant):
        nonlocal run_index
        rows.append(
            {
                "run_id": f"rem_{run_index:06d}",
                "experiment": experiment,
                "task_family": "pure_parity",
                "boolean_formula": "xor(active K bits)",
                "k": K,
                "n_features": N_FEATURES,
                "noise_features": N_FEATURES - K,
                "train_size": train_size,
                "position_type": pos["position_type"],
                "position_set_id": int(pos["position_set_id"]),
                "positions": pos["positions"],
                "split_protocol": split_protocol,
                "split_seed": seed,
                "model_seed": seed,
                "model": model,
                "model_variant": model_variant,
                "kernel": kernel,
                "eapcr_variant": eapcr_variant,
            }
        )
        run_index += 1

    for pos in pos_rows:
        for train_size in EXP1_TRAIN_SIZES:
            for seed in EXP1_SEEDS:
                add_run("exp1_independent_confirmation", "iid", train_size, seed, pos, "mlp", "mlp", "", "")
                add_run("exp1_independent_confirmation", "iid", train_size, seed, pos, "eapcr", "full_k3_primary", 3, "full")
                add_run("exp1_independent_confirmation", "iid", train_size, seed, pos, "eapcr", "full_k7_sensitivity", 7, "full")

    for pos in pos_rows:
        for seed in EXP2_SEEDS:
            add_run("exp2_unseen_config_generalization", "unseen_config", 10000, seed, pos, "mlp", "mlp", "", "")
            add_run("exp2_unseen_config_generalization", "unseen_config", 10000, seed, pos, "eapcr", "full_k3_primary", 3, "full")
            add_run("exp2_unseen_config_generalization", "unseen_config", 10000, seed, pos, "eapcr", "full_k7_sensitivity", 7, "full")

    for pos in pos_rows:
        for seed in EXP3A_SEEDS:
            add_run("exp3a_branch_attribution", "iid", 10000, seed, pos, "eapcr", "full_k3", 3, "full")
            add_run("exp3a_branch_attribution", "iid", 10000, seed, pos, "eapcr", "residual_only_k3", 3, "residual_only")
            add_run("exp3a_branch_attribution", "iid", 10000, seed, pos, "eapcr", "interaction_only_k3", 3, "interaction_only")
    return rows


RUN_FIELDS = [
    "run_id",
    "experiment",
    "task_family",
    "boolean_formula",
    "k",
    "n_features",
    "noise_features",
    "train_size",
    "position_type",
    "position_set_id",
    "positions",
    "split_protocol",
    "split_seed",
    "model_seed",
    "model",
    "model_variant",
    "kernel",
    "eapcr_variant",
]

RESULT_FIELDS = RUN_FIELDS + [
    "parameter_count",
    "epochs",
    "batch_size",
    "lr",
    "train_pos_rate",
    "val_pos_rate",
    "test_pos_rate",
    "train_config_count",
    "val_config_count",
    "test_config_count",
    "train_config_coverage",
    "val_config_coverage",
    "test_config_coverage",
    "protocol_train_config_count",
    "protocol_val_config_count",
    "protocol_test_config_count",
    "val_acc",
    "val_balanced_acc",
    "val_auroc",
    "val_auprc",
    "val_loss",
    "test_acc",
    "test_balanced_acc",
    "test_auroc",
    "test_auprc",
    "test_loss",
    "best_epoch",
    "epochs_run",
    "checkpoint_id",
    "split_file",
    "prediction_file",
    "train_time_sec",
    "peak_mem_mb",
    "status",
    "error",
]


def build_run_config():
    path = ROOT / "run_config.csv"
    if path.exists():
        return
    write_csv(path, run_config_rows(), RUN_FIELDS)


def load_run_config():
    with open(ROOT / "run_config.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def environment_snapshot():
    path = ENV_DIR / "environment.json"
    if path.exists():
        return
    info = {
        "python": os.popen("python --version").read().strip(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
    }
    path.write_text(json.dumps(info, indent=2), encoding="utf-8")


def read_done(result_file):
    if not result_file.exists():
        return set()
    done = set()
    with open(result_file, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            done.add(row["run_id"])
    return done


def run_one(run):
    try:
        metrics = train_one(run)
    except Exception as exc:
        metrics = {
            "parameter_count": "",
            "epochs": "",
            "batch_size": "",
            "lr": "",
            "train_pos_rate": "",
            "val_pos_rate": "",
            "test_pos_rate": "",
            "train_config_count": "",
            "val_config_count": "",
            "test_config_count": "",
            "train_config_coverage": "",
            "val_config_coverage": "",
            "test_config_coverage": "",
            "protocol_train_config_count": "",
            "protocol_val_config_count": "",
            "protocol_test_config_count": "",
            "val_acc": 0.0,
            "val_balanced_acc": 0.0,
            "val_auroc": "",
            "val_auprc": "",
            "val_loss": "",
            "test_acc": 0.0,
            "test_balanced_acc": 0.0,
            "test_auroc": "",
            "test_auprc": "",
            "test_loss": "",
            "best_epoch": -1,
            "epochs_run": 0,
            "checkpoint_id": "",
            "split_file": "",
            "prediction_file": "",
            "train_time_sec": 0.0,
            "peak_mem_mb": 0.0,
            "status": "failed",
            "error": repr(exc),
        }
    result = dict(run)
    result.update(metrics)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", default="")
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--output", default="results_remaining.csv")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if not (0 <= args.shard_index < args.shard_count):
        raise ValueError("invalid shard")
    print(f"Root: {ROOT}")
    print(f"Device: {DEVICE}")
    base_x()
    support_positions()
    build_run_config()
    environment_snapshot()
    if args.prepare_only:
        print(f"Prepared {len(load_run_config())} runs")
        return
    selected_experiments = {x for x in args.experiments.split(",") if x}
    result_file = RESULT_DIR / args.output
    done = read_done(result_file)
    rows = []
    for run in load_run_config():
        if selected_experiments and run["experiment"] not in selected_experiments:
            continue
        shard_key = int(run["run_id"].split("_")[1])
        if shard_key % args.shard_count != args.shard_index:
            continue
        rows.append(run)
    print(f"Selected runs: {len(rows)} done={sum(1 for r in rows if r['run_id'] in done)} remaining={sum(1 for r in rows if r['run_id'] not in done)} shard={args.shard_index}/{args.shard_count}", flush=True)
    for i, run in enumerate(rows):
        if run["run_id"] in done:
            continue
        print(
            f"[{i + 1}/{len(rows)}] {run['run_id']} {run['experiment']} {run['model_variant']} "
            f"{run['position_type']} pos={run['position_set_id']} n={run['train_size']} seed={run['model_seed']}",
            flush=True,
        )
        result = run_one(run)
        append_csv(result_file, result, RESULT_FIELDS)
        print(f"  -> val={float(result['val_acc']):.4f} test={float(result['test_acc']):.4f} status={result['status']} time={result['train_time_sec']}", flush=True)


if __name__ == "__main__":
    main()
