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
from sklearn.metrics import accuracy_score, log_loss
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(os.environ.get("PARITY_BOUNDARY_ROOT", "/mnt/data/parity_interaction_supplement_20260718"))
N_FEATURES = 20
N_SAMPLES = 2 ** N_FEATURES
K_VALUES = [4, 8, 12]
TRAIN_SIZES = [100000, 200000, 500000]
SEEDS = list(range(10))
POSITION_REPEATS = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_DIR = ROOT / "data_generation"
SPLIT_DIR = ROOT / "splits"
RESULT_DIR = ROOT / "results"
LOG_DIR = ROOT / "training_logs"
PRED_DIR = ROOT / "predictions"
CKPT_DIR = ROOT / "checkpoints"
ANALYSIS_DIR = ROOT / "analysis"
ENV_DIR = ROOT / "environment"
for path in [DATA_DIR, SPLIT_DIR, RESULT_DIR, LOG_DIR, PRED_DIR, CKPT_DIR, ANALYSIS_DIR, ENV_DIR]:
    path.mkdir(parents=True, exist_ok=True)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def base_x():
    path = DATA_DIR / "base_X.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    print("Generating full N=20 truth table")
    values = np.arange(N_SAMPLES, dtype=np.uint32)
    bits = ((values[:, None] >> np.arange(N_FEATURES - 1, -1, -1, dtype=np.uint32)) & 1).astype(np.uint8)
    np.save(path, bits)
    return np.load(path, mmap_mode="r")


def adjacent_positions(k):
    if k == 1:
        starts = np.linspace(0, N_FEATURES - 1, POSITION_REPEATS, dtype=int)
        return [[int(s)] for s in starts]
    max_start = N_FEATURES - k
    starts = np.linspace(0, max_start, POSITION_REPEATS, dtype=int)
    return [list(range(int(s), int(s) + k)) for s in starts]


def nonadjacent_positions(k):
    if k == 1:
        return adjacent_positions(k)
    rng = np.random.default_rng(10_000 + k)
    positions = []
    first = np.linspace(0, N_FEATURES - 1, k, dtype=int).tolist()
    positions.append(first)
    seen = {tuple(first)}
    while len(positions) < POSITION_REPEATS:
        candidate = sorted(rng.choice(N_FEATURES, size=k, replace=False).astype(int).tolist())
        if tuple(candidate) in seen:
            continue
        if candidate == list(range(candidate[0], candidate[0] + k)):
            continue
        seen.add(tuple(candidate))
        positions.append(candidate)
    return positions


def generate_positions():
    path = DATA_DIR / "positions.csv"
    if path.exists():
        return
    rows = []
    for k in K_VALUES:
        for i, pos in enumerate(adjacent_positions(k)):
            rows.append({"k": k, "position_type": "fixed_adj", "position_set_id": i, "positions": json.dumps(pos)})
        for i, pos in enumerate(nonadjacent_positions(k)):
            rows.append({"k": k, "position_type": "fixed_nonadj", "position_set_id": i, "positions": json.dumps(pos)})
    write_csv(path, rows, ["k", "position_type", "position_set_id", "positions"])


def position_rows():
    generate_positions()
    with open(DATA_DIR / "positions.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def generate_labels():
    X = base_x()
    for row in position_rows():
        k = int(row["k"])
        ptype = row["position_type"]
        pid = int(row["position_set_id"])
        out = DATA_DIR / f"K{k}_{ptype}_pos{pid}_clean_y.npy"
        if out.exists():
            continue
        positions = json.loads(row["positions"])
        y = np.bitwise_xor.reduce(X[:, positions], axis=1).astype(np.uint8)
        np.save(out, y)


def generate_splits():
    for seed in SEEDS:
        path = SPLIT_DIR / f"split_seed{seed}.npz"
        if path.exists():
            continue
        rng = np.random.default_rng(seed)
        perm = rng.permutation(N_SAMPLES).astype(np.int32)
        n_test = int(0.2 * N_SAMPLES)
        np.savez_compressed(path, train_val_pool=perm[:-n_test], test_idx=perm[-n_test:])


def train_val_indices(seed, train_size):
    split = np.load(SPLIT_DIR / f"split_seed{seed}.npz")
    pool = split["train_val_pool"]
    val_size = min(max(2000, int(0.2 * train_size)), 100000, len(pool) - train_size)
    train_idx = pool[:train_size]
    val_idx = pool[train_size : train_size + val_size]
    return train_idx, val_idx, split["test_idx"]


def get_train_config(n_samples):
    if n_samples <= 1000:
        return {"epochs": 200, "batch_size": min(n_samples, 128), "lr": 1e-3}
    if n_samples <= 10000:
        return {"epochs": 100, "batch_size": 256, "lr": 1e-3}
    if n_samples <= 100000:
        return {"epochs": 60, "batch_size": 512, "lr": 5e-4}
    return {"epochs": 40, "batch_size": 1024, "lr": 3e-4}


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


class CNN1DModel(nn.Module):
    def __init__(self, kernel_size=12):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(1, 64, kernel_size, padding=padding)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 128, kernel_size, padding=padding)
        self.bn2 = nn.BatchNorm1d(128)
        self.conv3 = nn.Conv1d(128, 64, kernel_size, padding=padding)
        self.bn3 = nn.BatchNorm1d(64)
        self.pool = nn.MaxPool1d(2)
        with torch.no_grad():
            x = torch.zeros(1, 1, N_FEATURES)
            x = torch.relu(self.bn1(self.conv1(x)))
            x = torch.relu(self.bn2(self.conv2(x)))
            x = self.pool(torch.relu(self.bn3(self.conv3(x))))
            pooled = x.size(-1)
        self.fc1 = nn.Linear(64 * pooled, 128)
        self.fc2 = nn.Linear(128, 32)
        self.fc3 = nn.Linear(32, 1)
        self.drop = nn.Dropout(0.2)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = self.pool(torch.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)
        x = self.drop(torch.relu(self.fc1(x)))
        x = self.drop(torch.relu(self.fc2(x)))
        return self.fc3(x).squeeze(-1)


def transformer_config_from_name(name):
    configs = {
        "tf_l1_h1_lr3e4": {"layers": 1, "heads": 1, "d_model": 128, "lr": 3e-4, "epoch_mult": 1.0},
        "tf_l1_h1_lr1e3": {"layers": 1, "heads": 1, "d_model": 128, "lr": 1e-3, "epoch_mult": 1.0},
        "tf_l2_h2_lr1e3": {"layers": 2, "heads": 2, "d_model": 128, "lr": 1e-3, "epoch_mult": 1.0},
        "tf_l4_h4_lr3e4": {"layers": 4, "heads": 4, "d_model": 128, "lr": 3e-4, "epoch_mult": 1.0},
        "tf_l4_h4_lr1e3": {"layers": 4, "heads": 4, "d_model": 128, "lr": 1e-3, "epoch_mult": 1.0},
        "tf_l4_h4_lr3e3": {"layers": 4, "heads": 4, "d_model": 128, "lr": 3e-3, "epoch_mult": 1.0},
        "tf_l4_h8_lr1e3": {"layers": 4, "heads": 8, "d_model": 128, "lr": 1e-3, "epoch_mult": 1.0},
        "tf_l4_h4_lr1e3_long": {"layers": 4, "heads": 4, "d_model": 128, "lr": 1e-3, "epoch_mult": 2.0},
    }
    if name not in configs:
        raise ValueError(f"unknown transformer config: {name}")
    return configs[name]


def eapcr_variant_from_name(name):
    prefix = "eapcr_"
    if not name.startswith(prefix):
        raise ValueError(f"unknown eapcr variant: {name}")
    return name[len(prefix) :]


class StandardTransformerModel(nn.Module):
    def __init__(self, d_model=128, nhead=4, num_layers=4, dropout=0.1):
        super().__init__()
        self.value_embed = nn.Embedding(2, d_model)
        self.pos = nn.Parameter(torch.randn(1, N_FEATURES, d_model) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 1))

    def forward(self, x):
        tokens = self.value_embed(x.long().clamp(0, 1)) + self.pos
        cls = self.cls.expand(x.size(0), -1, -1)
        encoded = self.encoder(torch.cat([cls, tokens], dim=1))
        return self.head(encoded[:, 0]).squeeze(-1)


def build_permutation_matrix(n):
    r = int(math.isqrt(n))
    while n % r != 0:
        r -= 1
    l = n // r
    idx = torch.arange(n)
    matrix = idx.view(r, l)
    perm = matrix.t().contiguous().view(-1)
    m = torch.zeros(n, n)
    for i in range(n):
        m[i, perm[i].item()] = 1.0
    return m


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
        if variant == "deep_no_pc":
            base_conv.extend([nn.Conv2d(16, 16, kernel_size=3, padding=1), nn.ReLU()])
        self.conv = nn.Sequential(*base_conv)
        with torch.no_grad():
            cnn_flat = self.conv(torch.zeros(1, 1, N_FEATURES, N_FEATURES)).numel()
        self.residual_mlp = nn.Sequential(nn.Linear(N_FEATURES, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 64), nn.ReLU())
        branches = {
            "full": 2,
            "no_pc": 1,
            "duplicate_original": 2,
            "deep_no_pc": 1,
            "permuted_only": 1,
            "no_residual": 2,
        }
        if variant not in branches:
            raise ValueError(f"unknown EAPCR variant: {variant}")
        residual_dim = 0 if variant == "no_residual" else 64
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
        a = torch.tanh(torch.bmm(e, e.transpose(1, 2)))
        m = self.perm_matrix
        p = torch.matmul(torch.matmul(m, a), m.t())
        if self.variant == "permuted_only":
            parts = [self.conv(p.unsqueeze(1)).flatten(1)]
        elif self.variant in {"no_pc", "deep_no_pc"}:
            parts = [self.conv(a.unsqueeze(1)).flatten(1)]
        elif self.variant == "duplicate_original":
            fa = self.conv(a.unsqueeze(1)).flatten(1)
            parts = [fa, fa]
        else:
            parts = [self.conv(a.unsqueeze(1)).flatten(1), self.conv(p.unsqueeze(1)).flatten(1)]
        if self.variant != "no_residual":
            parts.append(self.residual_mlp(e.mean(dim=2)))
        return self.merge(torch.cat(parts, dim=1)).squeeze(-1)


def load_arrays(k, ptype, pid, train_size, seed):
    X = base_x()
    y = np.load(DATA_DIR / f"K{k}_{ptype}_pos{pid}_clean_y.npy", mmap_mode="r")
    train_idx, val_idx, test_idx = train_val_indices(seed, train_size)
    return (
        np.asarray(X[train_idx], dtype=np.float32),
        np.asarray(y[train_idx], dtype=np.float32),
        np.asarray(X[val_idx], dtype=np.float32),
        np.asarray(y[val_idx], dtype=np.float32),
        np.asarray(X[test_idx], dtype=np.float32),
        np.asarray(y[test_idx], dtype=np.float32),
    )


def evaluate_dl(model, X, y, batch_size=8192):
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
    pred = (prob > 0.5).astype(np.uint8)
    return sum(losses) / len(y), accuracy_score(y, pred), prob, pred


def should_save_artifacts(run):
    return (
        run["model"] in {"eapcr_main", "mlp", "cnn1d_k12", "standard_transformer"}
        and int(run["seed"]) == 0
        and int(run["position_set_id"]) == 0
        and int(run["k"]) in {3, 12}
        and int(run["train_size"]) in {50000, 500000}
    )


def train_dl(run):
    seed = int(run["seed"])
    set_seed(seed)
    Xtr, ytr, Xv, yv, Xte, yte = load_arrays(int(run["k"]), run["position_type"], int(run["position_set_id"]), int(run["train_size"]), seed)
    if run["model"] == "mlp":
        model = MLPModel().to(DEVICE)
        cfg = get_train_config(int(run["train_size"]))
        use_warmup = True
    elif run["model"] == "cnn1d_k12":
        model = CNN1DModel(kernel_size=12).to(DEVICE)
        cfg = get_train_config(int(run["train_size"]))
        use_warmup = True
    elif run["model"].startswith("tf_") or run["model"] == "standard_transformer":
        tcfg = transformer_config_from_name(run["model"]) if run["model"].startswith("tf_") else {"layers": 4, "heads": 4, "d_model": 128, "lr": 1e-3, "epoch_mult": 1.0}
        model = StandardTransformerModel(d_model=tcfg["d_model"], nhead=tcfg["heads"], num_layers=tcfg["layers"]).to(DEVICE)
        base_cfg = get_train_config(int(run["train_size"]))
        cfg = {
            "epochs": int(float(run.get("epochs") or base_cfg["epochs"])),
            "batch_size": int(float(run.get("batch_size") or base_cfg["batch_size"])),
            "lr": float(run.get("lr") or tcfg["lr"]),
        }
        use_warmup = True
    elif run["model"] == "eapcr_main" or run["model"].startswith("eapcr_"):
        variant = "full" if run["model"] == "eapcr_main" else eapcr_variant_from_name(run["model"])
        model = EAPCRModel(kernel=int(float(run.get("kernel") or 3)), variant=variant).to(DEVICE)
        if int(run["train_size"]) <= 1000:
            cfg = {"epochs": 200, "batch_size": min(int(run["train_size"]), 128), "lr": 1e-3}
        elif int(run["train_size"]) <= 10000:
            cfg = {"epochs": 100, "batch_size": 256, "lr": 1e-3}
        else:
            cfg = {
                "epochs": int(float(run.get("epochs") or 80)),
                "batch_size": int(float(run.get("batch_size") or 2048)),
                "lr": float(run.get("lr") or 1e-3),
            }
        use_warmup = False
    else:
        raise ValueError(run["model"])

    Xtr_t = torch.from_numpy(Xtr).float().to(DEVICE)
    ytr_t = torch.from_numpy(ytr).float().to(DEVICE)
    loader = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=cfg["batch_size"], shuffle=True)
    opt = optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    if use_warmup:
        warmup = max(1, int(0.1 * cfg["epochs"]))

        def lr_lambda(epoch):
            if epoch < warmup:
                return (epoch + 1) / warmup
            progress = (epoch - warmup) / max(1, cfg["epochs"] - warmup)
            return 0.5 * (1 + math.cos(math.pi * progress))

        sched = optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    else:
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
        for xb, yb in loader:
            opt.zero_grad()
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item() * len(yb)
            total_correct += ((torch.sigmoid(logits) > 0.5).float() == yb).sum().item()
            total += len(yb)
        sched.step()
        val_loss, val_acc, _, _ = evaluate_dl(model, Xv, yv)
        train_loss = total_loss / total
        train_acc = total_correct / total
        lr = opt.param_groups[0]["lr"]
        log_rows.append(
            {
                "run_id": run["run_id"],
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "lr": lr,
            }
        )
        if val_acc > best_val + 1e-6:
            best_val = val_acc
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= 20 and epoch + 1 >= 30:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    val_loss, val_acc, _, _ = evaluate_dl(model, Xv, yv)
    test_loss, test_acc, test_prob, test_pred = evaluate_dl(model, Xte, yte)
    peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 2) if DEVICE.type == "cuda" else 0.0
    elapsed = time.time() - t0
    log_path = LOG_DIR / f"{run['run_id']}.csv"
    write_csv(log_path, log_rows, ["run_id", "epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr"])
    checkpoint_path = ""
    prediction_path = ""
    if should_save_artifacts(run):
        checkpoint_path = str(CKPT_DIR / f"{run['run_id']}.pt")
        torch.save({"model": run["model"], "state_dict": best_state, "run": run}, checkpoint_path)
        prediction_path = str(PRED_DIR / f"{run['run_id']}.npz")
        np.savez_compressed(prediction_path, y_true=yte.astype(np.uint8), y_pred=test_pred.astype(np.uint8), prob=test_prob.astype(np.float32))
    return {
        "val_acc": val_acc,
        "val_loss": val_loss,
        "test_acc": test_acc,
        "test_loss": test_loss,
        "best_epoch": best_epoch,
        "epochs_run": len(log_rows),
        "checkpoint": checkpoint_path,
        "prediction_file": prediction_path,
        "train_time_sec": round(elapsed, 2),
        "peak_mem_mb": round(peak_mem, 2),
        "status": "success",
        "error": "",
    }


def train_xgb(run):
    import xgboost as xgb

    seed = int(run["seed"])
    Xtr, ytr, Xv, yv, Xte, yte = load_arrays(int(run["k"]), run["position_type"], int(run["position_set_id"]), int(run["train_size"]), seed)
    t0 = time.time()
    max_depth = int(run["model"].split("_d")[-1]) if run["model"].startswith("xgb_d") else 15
    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=max_depth,
        learning_rate=0.1,
        n_jobs=8,
        random_state=seed,
        tree_method="hist",
        eval_metric="logloss",
    )
    model.fit(Xtr, ytr, eval_set=[(Xv, yv)], verbose=False)
    val_prob = model.predict_proba(Xv)[:, 1]
    test_prob = model.predict_proba(Xte)[:, 1]
    val_pred = (val_prob > 0.5).astype(np.uint8)
    test_pred = (test_prob > 0.5).astype(np.uint8)
    val_acc = accuracy_score(yv, val_pred)
    test_acc = accuracy_score(yte, test_pred)
    log_path = LOG_DIR / f"{run['run_id']}.csv"
    write_csv(
        log_path,
        [{"run_id": run["run_id"], "epoch": 300, "train_loss": "", "train_acc": "", "val_loss": log_loss(yv, val_prob), "val_acc": val_acc, "lr": 0.1}],
        ["run_id", "epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr"],
    )
    prediction_path = ""
    if should_save_artifacts(run):
        prediction_path = str(PRED_DIR / f"{run['run_id']}.npz")
        np.savez_compressed(prediction_path, y_true=yte.astype(np.uint8), y_pred=test_pred.astype(np.uint8), prob=test_prob.astype(np.float32))
    return {
        "val_acc": val_acc,
        "val_loss": log_loss(yv, val_prob),
        "test_acc": test_acc,
        "test_loss": log_loss(yte, test_prob),
        "best_epoch": 300,
        "epochs_run": 300,
        "checkpoint": "",
        "prediction_file": prediction_path,
        "train_time_sec": round(time.time() - t0, 2),
        "peak_mem_mb": 0.0,
        "status": "success",
        "error": "",
    }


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


def supplemental_rows():
    rows = []
    run_index = 0
    pos_rows = position_rows()

    # T3/T4: direct-supervision pure parity transformer controls on conditions
    # where the baseline transformer failed in the main experiment.
    tf_models = [
        "tf_l1_h1_lr3e4",
        "tf_l1_h1_lr1e3",
        "tf_l2_h2_lr1e3",
        "tf_l4_h4_lr3e4",
        "tf_l4_h4_lr1e3",
        "tf_l4_h4_lr3e3",
        "tf_l4_h8_lr1e3",
    ]
    for model in tf_models:
        tcfg = transformer_config_from_name(model)
        for pos in pos_rows:
            k = int(pos["k"])
            pid = int(pos["position_set_id"])
            if k not in {4, 8, 12} or pid not in {0, 1, 2}:
                continue
            for train_size in [100000, 500000]:
                base_cfg = get_train_config(train_size)
                for seed in range(5):
                    rows.append(
                        {
                            "run_id": f"run_{run_index:06d}",
                            "suite": "T3_transformer_hparam",
                            "task_family": "pure_parity",
                            "model": model,
                            "model_variant": model,
                            "kernel": "",
                            "k": k,
                            "position_type": pos["position_type"],
                            "position_set_id": pid,
                            "positions": pos["positions"],
                            "train_size": train_size,
                            "seed": seed,
                            "epochs": int(base_cfg["epochs"] * tcfg["epoch_mult"]),
                            "batch_size": base_cfg["batch_size"],
                            "lr": tcfg["lr"],
                            "transformer_layers": tcfg["layers"],
                            "transformer_heads": tcfg["heads"],
                            "transformer_d_model": tcfg["d_model"],
                            "eapcr_variant": "",
                        }
                    )
                    run_index += 1

    # T4: explicit long-training control for the baseline-size transformer.
    model = "tf_l4_h4_lr1e3_long"
    tcfg = transformer_config_from_name(model)
    for pos in pos_rows:
        k = int(pos["k"])
        pid = int(pos["position_set_id"])
        if k not in {4, 8, 12} or pid != 0:
            continue
        for train_size in [500000]:
            base_cfg = get_train_config(train_size)
            for seed in range(5):
                rows.append(
                    {
                        "run_id": f"run_{run_index:06d}",
                        "suite": "T4_transformer_long_training",
                        "task_family": "pure_parity",
                        "model": model,
                        "model_variant": model,
                        "kernel": "",
                        "k": k,
                        "position_type": pos["position_type"],
                        "position_set_id": pid,
                        "positions": pos["positions"],
                        "train_size": train_size,
                        "seed": seed,
                        "epochs": int(base_cfg["epochs"] * tcfg["epoch_mult"]),
                        "batch_size": base_cfg["batch_size"],
                        "lr": tcfg["lr"],
                        "transformer_layers": tcfg["layers"],
                        "transformer_heads": tcfg["heads"],
                        "transformer_d_model": tcfg["d_model"],
                        "eapcr_variant": "",
                    }
                )
                run_index += 1

    # EAPCR mechanism controls: fixed kernel, variants share the same support
    # sets/splits/seeds and checkpoint rule.
    eapcr_models = ["eapcr_full", "eapcr_no_pc", "eapcr_duplicate_original", "eapcr_deep_no_pc"]
    for model in eapcr_models:
        variant = eapcr_variant_from_name(model)
        for pos in pos_rows:
            k = int(pos["k"])
            if k not in {8, 12}:
                continue
            for train_size in [100000, 200000, 500000]:
                for seed in range(10):
                    rows.append(
                        {
                            "run_id": f"run_{run_index:06d}",
                            "suite": "EAPCR_ablation_stability",
                            "task_family": "pure_parity",
                            "model": model,
                            "model_variant": variant,
                            "kernel": 3,
                            "k": k,
                            "position_type": pos["position_type"],
                            "position_set_id": int(pos["position_set_id"]),
                            "positions": pos["positions"],
                            "train_size": train_size,
                            "seed": seed,
                            "epochs": 80,
                            "batch_size": 2048,
                            "lr": 1e-3,
                            "transformer_layers": "",
                            "transformer_heads": "",
                            "transformer_d_model": "",
                            "eapcr_variant": variant,
                        }
                    )
                    run_index += 1

    # E6: tree-depth control. Kept as a CPU-friendly independent sweep.
    for depth in [4, 8, 12, 15]:
        model = f"xgb_d{depth}"
        for pos in pos_rows:
            k = int(pos["k"])
            if k not in {4, 8, 12}:
                continue
            for train_size in [100000, 500000]:
                for seed in range(5):
                    rows.append(
                        {
                            "run_id": f"run_{run_index:06d}",
                            "suite": "E6_xgboost_depth_sweep",
                            "task_family": "pure_parity",
                            "model": model,
                            "model_variant": model,
                            "kernel": "",
                            "k": k,
                            "position_type": pos["position_type"],
                            "position_set_id": int(pos["position_set_id"]),
                            "positions": pos["positions"],
                            "train_size": train_size,
                            "seed": seed,
                            "epochs": 300,
                            "batch_size": "",
                            "lr": 0.1,
                            "transformer_layers": "",
                            "transformer_heads": "",
                            "transformer_d_model": "",
                            "eapcr_variant": "",
                        }
                    )
                    run_index += 1
    return rows


def build_run_config(models):
    path = ROOT / "run_config.csv"
    if path.exists():
        return
    rows = supplemental_rows()
    write_csv(
        path,
        rows,
        [
            "run_id",
            "suite",
            "task_family",
            "model",
            "model_variant",
            "kernel",
            "k",
            "position_type",
            "position_set_id",
            "positions",
            "train_size",
            "seed",
            "epochs",
            "batch_size",
            "lr",
            "transformer_layers",
            "transformer_heads",
            "transformer_d_model",
            "eapcr_variant",
        ],
    )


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
    t0 = time.time()
    try:
        if run["model"] == "xgboost_d15" or run["model"].startswith("xgb_d"):
            metrics = train_xgb(run)
        else:
            metrics = train_dl(run)
    except Exception as exc:
        metrics = {
            "val_acc": 0.0,
            "val_loss": "",
            "test_acc": 0.0,
            "test_loss": "",
            "best_epoch": -1,
            "epochs_run": 0,
            "checkpoint": "",
            "prediction_file": "",
            "train_time_sec": round(time.time() - t0, 2),
            "peak_mem_mb": 0.0,
            "status": "failed",
            "error": repr(exc),
        }
    result = dict(run)
    result.update(metrics)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="")
    parser.add_argument("--suites", default="")
    parser.add_argument("--ks", default="4,8,12")
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--position-types", default="fixed_adj,fixed_nonadj")
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--output", default="results_long.csv")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    models = {m for m in args.models.split(",") if m}
    suites = {s for s in args.suites.split(",") if s}
    ks_filter = {int(x) for x in args.ks.split(",") if x}
    seeds_filter = {int(x) for x in args.seeds.split(",") if x}
    ptype_filter = {x for x in args.position_types.split(",") if x}
    if not (0 <= args.shard_index < args.shard_count):
        raise ValueError("shard-index must satisfy 0 <= shard-index < shard-count")
    print(f"Root: {ROOT}")
    print(f"Device: {DEVICE}")
    generate_positions()
    generate_labels()
    generate_splits()
    environment_snapshot()
    build_run_config([])
    if args.prepare_only:
        return
    result_file = RESULT_DIR / args.output
    done = read_done(result_file)
    rows = []
    for r in load_run_config():
        if models and r["model"] not in models:
            continue
        if suites and r["suite"] not in suites:
            continue
        if int(r["k"]) not in ks_filter:
            continue
        if int(r["seed"]) not in seeds_filter:
            continue
        if r["position_type"] not in ptype_filter:
            continue
        shard_key = int(r["run_id"].split("_")[1])
        if shard_key % args.shard_count != args.shard_index:
            continue
        rows.append(r)
    fields = [
        "run_id",
        "suite",
        "task_family",
        "model",
        "model_variant",
        "kernel",
        "k",
        "position_type",
        "position_set_id",
        "positions",
        "train_size",
        "seed",
        "epochs",
        "batch_size",
        "lr",
        "transformer_layers",
        "transformer_heads",
        "transformer_d_model",
        "eapcr_variant",
        "val_acc",
        "val_loss",
        "test_acc",
        "test_loss",
        "best_epoch",
        "epochs_run",
        "checkpoint",
        "prediction_file",
        "train_time_sec",
        "peak_mem_mb",
        "status",
        "error",
    ]
    print(
        f"Total selected runs: {len(rows)} done: {sum(1 for r in rows if r['run_id'] in done)} "
        f"remaining: {sum(1 for r in rows if r['run_id'] not in done)} shard={args.shard_index}/{args.shard_count}"
    )
    for i, run in enumerate(rows):
        if run["run_id"] in done:
            continue
        print(f"[{i + 1}/{len(rows)}] {run['run_id']} {run['model']} K={run['k']} {run['position_type']} pos={run['position_set_id']} n={run['train_size']} seed={run['seed']}", flush=True)
        result = run_one(run)
        append_csv(result_file, result, fields)
        print(f"  -> val={float(result['val_acc']):.4f} test={float(result['test_acc']):.4f} status={result['status']} time={result['train_time_sec']}", flush=True)


if __name__ == "__main__":
    main()
