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


ROOT = Path(os.environ.get("PARITY_REMAINING2_ROOT", "/mnt/data/eapcr_remaining2_experiments_20260719"))
N_FEATURES = 20
N_SAMPLES = 2 ** N_FEATURES
K = 8
SUPPORT_IDS = list(range(100, 105))
SEEDS_100 = list(range(100, 110))
SEEDS_300 = list(range(300, 310))
EXP3_SEEDS = list(range(300, 305))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_DIR = ROOT / "data_generation"
SPLIT_DIR = ROOT / "splits"
RESULT_DIR = ROOT / "results"
LOG_DIR = ROOT / "training_curves"
PRED_DIR = ROOT / "predictions"
CKPT_DIR = ROOT / "checkpoints"
ENV_DIR = ROOT / "environment"
for path in [DATA_DIR, SPLIT_DIR, RESULT_DIR, LOG_DIR, PRED_DIR, CKPT_DIR, ENV_DIR]:
    path.mkdir(parents=True, exist_ok=True)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def append_csv(path, row, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        w.writerow(row)


def base_x():
    path = DATA_DIR / "base_X.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    values = np.arange(N_SAMPLES, dtype=np.uint32)
    bits = ((values[:, None] >> np.arange(N_FEATURES - 1, -1, -1, dtype=np.uint32)) & 1).astype(np.uint8)
    np.save(path, bits)
    return np.load(path, mmap_mode="r")


def designed_perm(n=N_FEATURES):
    r = int(math.isqrt(n))
    while n % r != 0:
        r -= 1
    l = n // r
    return torch.arange(n).view(r, l).t().contiguous().view(-1).cpu().numpy().astype(int)


def matrix_from_perm(perm):
    m = torch.zeros(len(perm), len(perm))
    for i, j in enumerate(perm):
        m[i, int(j)] = 1.0
    return m


def random_perm(seed):
    rng = np.random.default_rng(seed)
    return rng.permutation(N_FEATURES).astype(int)


def view_positions(positions, perm):
    inv = np.empty(len(perm), dtype=int)
    for i, j in enumerate(perm):
        inv[int(j)] = i
    return sorted(int(inv[p]) for p in positions)


def pair_coverage(positions, perm=None, max_dist=2):
    pos = sorted(positions) if perm is None else view_positions(positions, perm)
    total = 0
    covered = 0
    for i in range(len(pos)):
        for j in range(i + 1, len(pos)):
            total += 1
            if abs(pos[i] - pos[j]) <= max_dist:
                covered += 1
    return covered, total, covered / total


def support_positions_existing():
    starts = [1, 2, 4, 5, 7]
    perm = designed_perm().tolist()
    rows = []
    for pid, start in zip(SUPPORT_IDS, starts):
        adj = list(range(start, start + K))
        rows.append({"position_set_id": pid, "position_type": "paired_adj", "positions": json.dumps(adj), "support_source": "existing_aligned"})
        rows.append({"position_set_id": pid, "position_type": "paired_dispersed", "positions": json.dumps([perm[p] for p in adj]), "support_source": "existing_pc_aligned"})
    return rows


def random_independent_supports():
    path = DATA_DIR / "random_independent_supports.csv"
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    rng = np.random.default_rng(424242)
    candidates = []
    dperm = designed_perm()
    seen = set()
    while len(candidates) < 240:
        pos = tuple(sorted(rng.choice(N_FEATURES, size=K, replace=False).astype(int).tolist()))
        if pos in seen:
            continue
        seen.add(pos)
        if list(pos) == list(range(pos[0], pos[0] + K)):
            continue
        oc, total, ofrac = pair_coverage(pos, None)
        pc, _, pfrac = pair_coverage(pos, dperm)
        union_pairs = set()
        orig = sorted(pos)
        pcpos = view_positions(pos, dperm)
        for view in [orig, pcpos]:
            for i in range(len(view)):
                for j in range(i + 1, len(view)):
                    if abs(view[i] - view[j]) <= 2:
                        union_pairs.add((i, j))
        ufrac = len(union_pairs) / total
        candidates.append((pos, ofrac, pfrac, ufrac))
    candidates = sorted(candidates, key=lambda x: x[3])
    selected = candidates[:4] + candidates[len(candidates) // 2 - 3 : len(candidates) // 2 + 3] + candidates[-4:]
    rows = []
    for i, (pos, ofrac, pfrac, ufrac) in enumerate(selected[:14]):
        if i < 4:
            band = "low"
        elif i < 10:
            band = "mid"
        else:
            band = "high"
        rows.append(
            {
                "position_set_id": 200 + i,
                "position_type": "random_independent",
                "positions": json.dumps(list(map(int, pos))),
                "support_source": "random_independent",
                "coverage_band": band,
                "original_pair_coverage": ofrac,
                "pc_pair_coverage": pfrac,
                "union_pair_coverage": ufrac,
            }
        )
    write_csv(
        path,
        rows,
        ["position_set_id", "position_type", "positions", "support_source", "coverage_band", "original_pair_coverage", "pc_pair_coverage", "union_pair_coverage"],
    )
    return rows


def coverage_rows():
    path = DATA_DIR / "permutation_coverage.csv"
    if path.exists():
        return
    rows = []
    dperm = designed_perm()
    for row in support_positions_existing() + random_independent_supports():
        positions = json.loads(row["positions"])
        oc, total, ofrac = pair_coverage(positions, None)
        pc, _, pfrac = pair_coverage(positions, dperm)
        union = set()
        for perm_id, perm in [("original", None), ("designed_pc", dperm)]:
            view = sorted(positions) if perm is None else view_positions(positions, perm)
            for i in range(len(view)):
                for j in range(i + 1, len(view)):
                    if abs(view[i] - view[j]) <= 2:
                        union.add((i, j))
        base = {
            "position_set_id": row["position_set_id"],
            "position_type": row["position_type"],
            "positions": row["positions"],
            "support_source": row.get("support_source", ""),
            "coverage_band": row.get("coverage_band", ""),
            "permutation_id": "designed_pc",
            "permutation_type": "designed_grid_transpose",
            "permutation_seed": "",
            "permutation": json.dumps(dperm.tolist()),
            "original_pair_covered": oc,
            "pc_pair_covered": pc,
            "union_pair_covered": len(union),
            "total_pairs": total,
            "original_pair_coverage": ofrac,
            "pc_pair_coverage": pfrac,
            "union_pair_coverage": len(union) / total,
        }
        rows.append(base)
        for rseed in [0, 1, 2]:
            rp = random_perm(9000 + int(row["position_set_id"]) * 10 + rseed)
            rc, _, rfrac = pair_coverage(positions, rp)
            rr = dict(base)
            rr.update(
                {
                    "permutation_id": f"random_pc{rseed}",
                    "permutation_type": "random",
                    "permutation_seed": 9000 + int(row["position_set_id"]) * 10 + rseed,
                    "permutation": json.dumps(rp.tolist()),
                    "pc_pair_covered": rc,
                    "pc_pair_coverage": rfrac,
                }
            )
            rows.append(rr)
    write_csv(
        path,
        rows,
        [
            "position_set_id",
            "position_type",
            "positions",
            "support_source",
            "coverage_band",
            "permutation_id",
            "permutation_type",
            "permutation_seed",
            "permutation",
            "original_pair_covered",
            "pc_pair_covered",
            "union_pair_covered",
            "total_pairs",
            "original_pair_coverage",
            "pc_pair_coverage",
            "union_pair_coverage",
        ],
    )


def parity_y(X, positions):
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


def load_arrays(run):
    X = base_x()
    positions = json.loads(run["positions"])
    train_idx, val_idx, test_idx = iid_split(int(run["split_seed"]), int(run["train_size"]))
    y = parity_y(X, positions)
    return (
        np.asarray(X[train_idx], dtype=np.float32),
        np.asarray(y[train_idx], dtype=np.float32),
        np.asarray(X[val_idx], dtype=np.float32),
        np.asarray(y[val_idx], dtype=np.float32),
        np.asarray(X[test_idx], dtype=np.float32),
        np.asarray(y[test_idx], dtype=np.float32),
        train_idx,
        val_idx,
        test_idx,
    )


class StandardMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(20, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class MatchedMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(20, 512), nn.ReLU(), nn.Dropout(0.1), nn.Linear(512, 208), nn.ReLU(), nn.Dropout(0.1), nn.Linear(208, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class EAPCR(nn.Module):
    def __init__(self, kernel=3, variant="full", pc_mode="designed", random_seed=0):
        super().__init__()
        self.variant = variant
        self.pc_mode = pc_mode
        self.embedding = nn.Embedding(2, 128)
        if pc_mode == "random":
            perm = random_perm(random_seed)
        else:
            perm = designed_perm()
        self.register_buffer("perm_matrix", matrix_from_perm(perm))
        pad = kernel // 2
        conv = [nn.Conv2d(1, 8, kernel_size=kernel, padding=pad), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(8, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
        if variant == "deep_no_pc":
            conv.extend([nn.Conv2d(16, 16, kernel_size=3, padding=1), nn.ReLU()])
        self.conv = nn.Sequential(*conv)
        with torch.no_grad():
            flat = self.conv(torch.zeros(1, 1, N_FEATURES, N_FEATURES)).numel()
        self.residual_mlp = nn.Sequential(nn.Linear(20, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 64), nn.ReLU())
        if variant == "matched_residual_only":
            self.residual_head = nn.Sequential(nn.Linear(64, 480), nn.ReLU(), nn.Dropout(0.1), nn.Linear(480, 160), nn.ReLU(), nn.Dropout(0.1), nn.Linear(160, 64), nn.ReLU(), nn.Linear(64, 1))
            return
        branches = {"full": 2, "interaction_only": 2, "no_pc": 1, "interaction_no_pc": 1, "duplicate_original": 2, "interaction_duplicate_original": 2, "deep_no_pc": 1, "interaction_deep_no_pc": 1}
        residual_dim = 0 if variant.startswith("interaction") else 64
        self.merge = nn.Sequential(nn.Linear(flat * branches[variant] + residual_dim, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1))

    def forward(self, x):
        e = self.embedding(x.long().clamp(0, 1))
        residual = self.residual_mlp(e.mean(dim=2))
        if self.variant == "matched_residual_only":
            return self.residual_head(residual).squeeze(-1)
        a = torch.tanh(torch.bmm(e, e.transpose(1, 2)))
        p = torch.matmul(torch.matmul(self.perm_matrix, a), self.perm_matrix.t())
        if self.variant in {"no_pc", "interaction_no_pc", "deep_no_pc", "interaction_deep_no_pc"}:
            parts = [self.conv(a.unsqueeze(1)).flatten(1)]
        elif self.variant in {"duplicate_original", "interaction_duplicate_original"}:
            fa = self.conv(a.unsqueeze(1)).flatten(1)
            parts = [fa, fa]
        else:
            parts = [self.conv(a.unsqueeze(1)).flatten(1), self.conv(p.unsqueeze(1)).flatten(1)]
        if not self.variant.startswith("interaction"):
            parts.append(residual)
        return self.merge(torch.cat(parts, dim=1)).squeeze(-1)


def param_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(run):
    variant = run["model_variant"]
    if variant == "standard_mlp":
        return StandardMLP().to(DEVICE)
    if variant == "matched_mlp":
        return MatchedMLP().to(DEVICE)
    if variant == "matched_residual_only":
        return EAPCR(variant="matched_residual_only").to(DEVICE)
    pc_mode = "random" if str(run["permutation_type"]) == "random" else "designed"
    rseed = int(float(run["permutation_seed"])) if str(run["permutation_seed"]) not in {"", "nan"} else 0
    return EAPCR(kernel=int(run["kernel"]), variant=run["eapcr_variant"], pc_mode=pc_mode, random_seed=rseed).to(DEVICE)


def train_config(train_size, variant):
    if variant in {"standard_mlp", "matched_mlp"}:
        return {"epochs": 100 if train_size <= 10000 else 60, "batch_size": 256 if train_size <= 10000 else 512, "lr": 1e-3 if train_size <= 10000 else 5e-4}
    return {"epochs": 100 if train_size <= 10000 else 80, "batch_size": 256 if train_size <= 10000 else 2048, "lr": 1e-3}


def metrics(y, prob):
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
    Xt = torch.from_numpy(X).float().to(DEVICE)
    yt = torch.from_numpy(y).float().to(DEVICE)
    probs = []
    loss_sum = 0.0
    crit = nn.BCEWithLogitsLoss(reduction="sum")
    with torch.no_grad():
        for i in range(0, len(Xt), batch_size):
            xb = Xt[i : i + batch_size]
            yb = yt[i : i + batch_size]
            logits = model(xb)
            loss_sum += crit(logits, yb).item()
            probs.append(torch.sigmoid(logits).cpu().numpy())
    prob = np.concatenate(probs)
    out, pred = metrics(y.astype(np.uint8), prob)
    out["loss"] = loss_sum / len(y)
    return out, prob, pred


def train_one(run):
    set_seed(int(run["model_seed"]))
    Xtr, ytr, Xv, yv, Xte, yte, train_idx, val_idx, test_idx = load_arrays(run)
    model = build_model(run)
    cfg = train_config(int(run["train_size"]), run["model_variant"])
    opt = optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    loader = DataLoader(TensorDataset(torch.from_numpy(Xtr).float().to(DEVICE), torch.from_numpy(ytr).float().to(DEVICE)), batch_size=cfg["batch_size"], shuffle=True)
    crit = nn.BCEWithLogitsLoss()
    best = None
    best_val = -1
    best_epoch = -1
    no_improve = 0
    logs = []
    t0 = time.time()
    for epoch in range(cfg["epochs"]):
        model.train()
        total_loss = total_correct = total = 0
        grad_norms = []
        for xb, yb in loader:
            opt.zero_grad()
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            grad_norms.append(float(gn.detach().cpu()))
            opt.step()
            total_loss += loss.item() * len(yb)
            total_correct += ((torch.sigmoid(logits) > 0.5).float() == yb).sum().item()
            total += len(yb)
        sched.step()
        val_m, _, _ = evaluate(model, Xv, yv)
        logs.append({"run_id": run["run_id"], "epoch": epoch + 1, "train_loss": total_loss / total, "train_acc": total_correct / total, "val_loss": val_m["loss"], "val_acc": val_m["acc"], "lr": opt.param_groups[0]["lr"], "grad_norm_mean": float(np.mean(grad_norms))})
        if val_m["acc"] > best_val + 1e-6:
            best_val = val_m["acc"]
            best_epoch = epoch + 1
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= 20 and epoch + 1 >= 30:
            break
    if best is not None:
        model.load_state_dict(best)
    val_m, _, _ = evaluate(model, Xv, yv)
    test_m, prob, pred = evaluate(model, Xte, yte)
    write_csv(LOG_DIR / f"{run['run_id']}.csv", logs, ["run_id", "epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "grad_norm_mean"])
    pred_path = PRED_DIR / f"{run['run_id']}_predictions.npz"
    np.savez_compressed(pred_path, sample_id=test_idx.astype(np.int32), y_true=yte.astype(np.uint8), y_pred=pred.astype(np.uint8), prob=prob.astype(np.float32), checkpoint_id=f"{run['run_id']}_best_epoch_{best_epoch}")
    ckpt_path = CKPT_DIR / f"{run['run_id']}.pt"
    torch.save({"state_dict": best, "run": run}, ckpt_path)
    cfg_ids = config_ids(Xtr.astype(np.uint8), json.loads(run["positions"]))
    return {
        "parameter_count": param_count(model),
        "epochs": cfg["epochs"],
        "batch_size": cfg["batch_size"],
        "lr": cfg["lr"],
        "train_pos_rate": float(np.mean(ytr)),
        "val_pos_rate": float(np.mean(yv)),
        "test_pos_rate": float(np.mean(yte)),
        "train_config_count": int(len(np.unique(cfg_ids))),
        "train_config_coverage": float(len(np.unique(cfg_ids)) / (2 ** K)),
        "val_acc": val_m["acc"],
        "val_balanced_acc": val_m["balanced_acc"],
        "val_auroc": val_m["auroc"],
        "val_auprc": val_m["auprc"],
        "val_loss": val_m["loss"],
        "test_acc": test_m["acc"],
        "test_balanced_acc": test_m["balanced_acc"],
        "test_auroc": test_m["auroc"],
        "test_auprc": test_m["auprc"],
        "test_loss": test_m["loss"],
        "best_epoch": best_epoch,
        "epochs_run": len(logs),
        "checkpoint_file": str(ckpt_path),
        "prediction_file": str(pred_path),
        "training_curve_file": str(LOG_DIR / f"{run['run_id']}.csv"),
        "train_time_sec": round(time.time() - t0, 2),
        "peak_mem_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if DEVICE.type == "cuda" else 0.0,
        "status": "success",
        "error": "",
    }


RUN_FIELDS = [
    "run_id",
    "experiment",
    "task_family",
    "k",
    "n_features",
    "noise_features",
    "train_size",
    "position_type",
    "position_set_id",
    "positions",
    "coverage_band",
    "original_pair_coverage",
    "pc_pair_coverage",
    "union_pair_coverage",
    "split_protocol",
    "split_seed",
    "model_seed",
    "model_variant",
    "kernel",
    "eapcr_variant",
    "architecture_path",
    "permutation_id",
    "permutation_type",
    "permutation_seed",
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
    "train_config_coverage",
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
    "checkpoint_file",
    "prediction_file",
    "training_curve_file",
    "train_time_sec",
    "peak_mem_mb",
    "status",
    "error",
]


def add(rows, run_index, experiment, posrow, train_size, seed, model_variant, kernel="", eapcr_variant="", architecture_path="", perm_id="", perm_type="", perm_seed=""):
    rows.append(
        {
            "run_id": f"rem2_{run_index:06d}",
            "experiment": experiment,
            "task_family": "pure_parity",
            "k": K,
            "n_features": N_FEATURES,
            "noise_features": N_FEATURES - K,
            "train_size": train_size,
            "position_type": posrow["position_type"],
            "position_set_id": posrow["position_set_id"],
            "positions": posrow["positions"],
            "coverage_band": posrow.get("coverage_band", ""),
            "original_pair_coverage": posrow.get("original_pair_coverage", ""),
            "pc_pair_coverage": posrow.get("pc_pair_coverage", ""),
            "union_pair_coverage": posrow.get("union_pair_coverage", ""),
            "split_protocol": "iid",
            "split_seed": seed,
            "model_seed": seed,
            "model_variant": model_variant,
            "kernel": kernel,
            "eapcr_variant": eapcr_variant,
            "architecture_path": architecture_path,
            "permutation_id": perm_id,
            "permutation_type": perm_type,
            "permutation_seed": perm_seed,
        }
    )
    return run_index + 1


def build_rows():
    rows = []
    i = 0
    existing = support_positions_existing()
    # Exp1: capacity matched controls, reusing existing support/split/seed.
    for pos in existing:
        for n in [5000, 10000]:
            for seed in SEEDS_100:
                i = add(rows, i, "exp1_capacity_matched_controls", pos, n, seed, "matched_mlp")
                i = add(rows, i, "exp1_capacity_matched_controls", pos, n, seed, "matched_residual_only", 3, "matched_residual_only", "residual")
    # Exp2: independent random supports with coverage strata.
    for pos in random_independent_supports()[:10]:
        for seed in SEEDS_100:
            i = add(rows, i, "exp2_independent_support_coverage", pos, 10000, seed, "standard_mlp")
            i = add(rows, i, "exp2_independent_support_coverage", pos, 10000, seed, "matched_mlp")
            i = add(rows, i, "exp2_independent_support_coverage", pos, 10000, seed, "full_designed_pc", 3, "full", "full", "designed_pc", "designed", "")
    # Exp3: PC causal screening on existing PC-aligned layout.
    pc_aligned = [p for p in existing if p["position_type"] == "paired_dispersed"]
    for pos in pc_aligned:
        for seed in EXP3_SEEDS:
            for arch, variants in [
                ("full", [("full_designed_pc", "full", "designed_pc", "designed", ""), ("full_no_pc", "no_pc", "none", "none", ""), ("full_duplicate_original", "duplicate_original", "duplicate", "none", ""), ("full_deep_no_pc", "deep_no_pc", "none", "none", "")]),
                ("interaction", [("interaction_designed_pc", "interaction_only", "designed_pc", "designed", ""), ("interaction_no_pc", "interaction_no_pc", "none", "none", ""), ("interaction_duplicate_original", "interaction_duplicate_original", "duplicate", "none", ""), ("interaction_deep_no_pc", "interaction_deep_no_pc", "none", "none", "")]),
            ]:
                for name, ev, pid, ptype, pseed in variants:
                    i = add(rows, i, "exp3_pc_causal_screen", pos, 10000, seed, name, 3, ev, arch, pid, ptype, pseed)
                for r in [0, 1, 2]:
                    pseed = 9000 + int(pos["position_set_id"]) * 10 + r
                    i = add(rows, i, "exp3_pc_causal_screen", pos, 10000, seed, f"{arch}_random_pc{r}", 3, "full" if arch == "full" else "interaction_only", arch, f"random_pc{r}", "random", pseed)
    return rows


def prepare():
    base_x()
    coverage_rows()
    if not (ROOT / "run_config.csv").exists():
        write_csv(ROOT / "run_config.csv", build_rows(), RUN_FIELDS)
    env = ENV_DIR / "environment.json"
    if not env.exists():
        env.write_text(json.dumps({"python": os.popen("python --version").read().strip(), "torch": torch.__version__, "cuda_available": torch.cuda.is_available(), "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""}, indent=2), encoding="utf-8")


def load_runs():
    with open(ROOT / "run_config.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def done_ids(path):
    if not path.exists():
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {r["run_id"] for r in csv.DictReader(f)}


def run_one(row):
    try:
        out = train_one(row)
    except Exception as exc:
        out = {k: "" for k in RESULT_FIELDS if k not in RUN_FIELDS}
        out.update({"val_acc": 0.0, "test_acc": 0.0, "best_epoch": -1, "epochs_run": 0, "train_time_sec": 0.0, "peak_mem_mb": 0.0, "status": "failed", "error": repr(exc)})
    r = dict(row)
    r.update(out)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--output", default="results_remaining2.csv")
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    print(f"Root: {ROOT}")
    print(f"Device: {DEVICE}")
    prepare()
    runs = load_runs()
    print(f"Prepared {len(runs)} runs")
    if args.prepare_only:
        return
    result_file = RESULT_DIR / args.output
    done = done_ids(result_file)
    selected = []
    for r in runs:
        key = int(r["run_id"].split("_")[1])
        if key % args.shard_count == args.shard_index:
            selected.append(r)
    print(f"Selected {len(selected)} done={sum(1 for r in selected if r['run_id'] in done)} remaining={sum(1 for r in selected if r['run_id'] not in done)} shard={args.shard_index}/{args.shard_count}", flush=True)
    for j, row in enumerate(selected):
        if row["run_id"] in done:
            continue
        print(f"[{j+1}/{len(selected)}] {row['run_id']} {row['experiment']} {row['model_variant']} {row['position_type']} pos={row['position_set_id']} n={row['train_size']} seed={row['model_seed']}", flush=True)
        res = run_one(row)
        append_csv(result_file, res, RESULT_FIELDS)
        print(f"  -> val={float(res['val_acc']):.4f} test={float(res['test_acc']):.4f} status={res['status']} time={res['train_time_sec']}", flush=True)


if __name__ == "__main__":
    main()
