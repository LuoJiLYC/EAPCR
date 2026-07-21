"""Reproducible day-ahead electricity-price improvement ladder."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_core as T  # noqa: E402


DATA_FILE = ROOT / "data" / "master_price_2020_2025.npz"
RAW_DIR = ROOT / "results" / "raw"
MODEL_DIR = ROOT / "results" / "models"
RESULT_CSV = RAW_DIR / "experiment_runs.csv"
SUMMARY_CSV = ROOT / "results" / "summary.csv"
KMAX = 12
T0 = 336
RUN_COLUMNS = ["task", "config", "stage", "seed", "description", "features", "train_n", "dev_n", "test_n", "feature_nodes", "parameters", "best_epoch", "dev_rmse", "dev_mae", "test_rmse", "test_mae", "runtime_s", "status", "error"]
SUMMARY_COLUMNS = ['config', 'stage', 'description', 'features', 'seeds', 'train_n', 'dev_n', 'test_n', 'test_rmse_mean', 'test_rmse_std', 'test_mae_mean', 'test_mae_std', 'runtime_s_mean', 'runtime_s_std', 'status']

CONFIGS = [
    {
        "name": "P03_eapcr_no_weather",
        "stage": 3,
        "description": "EAPCR with calendar and last-week price only",
        "features": "hour,dow,month,holiday,price[t-168]",
        "kw": 0, "kg": 0, "include_weather": False,
        "qkv": 0, "cnn": "base", "anchor": "none",
    },
    {
        "name": "P04_eapcr_current_weather",
        "stage": 4,
        "description": "Add current 100m wind speed and irradiance",
        "features": "P03 + ws100[t] + ghi[t]",
        "kw": 0, "kg": 0, "include_weather": True,
        "qkv": 0, "cnn": "base", "anchor": "none",
    },
    {
        "name": "P05_weather_ws6_ghi12",
        "stage": 5,
        "description": "Add asymmetric weather windows: wind +/-6h, irradiance +/-12h",
        "features": "P04 + ws100[t-6:t+6] + ghi[t-12:t+12]",
        "kw": 6, "kg": 12, "include_weather": True,
        "qkv": 0, "cnn": "base", "anchor": "none",
    },
    {
        "name": "P06_weather_pm9",
        "stage": 6,
        "description": "Use symmetric wind and irradiance +/-9h windows",
        "features": "P04 + ws100[t-9:t+9] + ghi[t-9:t+9]",
        "kw": 9, "kg": 9, "include_weather": True,
        "qkv": 0, "cnn": "base", "anchor": "none",
    },
    {
        "name": "P07_qkv4_k5",
        "stage": 7,
        "description": "Transfer four-head QK and 5x5 CNN from load task",
        "features": "P06 features; four-head QK + 5x5 CNN",
        "kw": 9, "kg": 9, "include_weather": True,
        "qkv": 4, "cnn": "k5", "anchor": "none",
    },
    {
        "name": "P08_absolute_anchor",
        "stage": 8,
        "description": "Add previous-week mean-price regime anchor",
        "features": "P07 + b_t=mean(price[t-335:t-168])",
        "kw": 9, "kg": 9, "include_weather": True,
        "qkv": 4, "cnn": "k5", "anchor": "abs",
    },
    {
        "name": "P09_relative_anchor",
        "stage": 9,
        "description": "Use relative same-hour deviation anchor",
        "features": "P07 + price[t-168]-b_t",
        "kw": 9, "kg": 9, "include_weather": True,
        "qkv": 4, "cnn": "k5", "anchor": "rel",
    },
    {
        "name": "P10_dual_anchor_final",
        "stage": 10,
        "description": "Final model with absolute and relative price anchors",
        "features": "4 calendar + price[t-168] + 19 wind + 19 irradiance + b_t + relative anchor",
        "kw": 9, "kg": 9, "include_weather": True,
        "qkv": 4, "cnn": "k5", "anchor": "both",
        "save_model": True,
    },
]


def unix(s: str) -> int:
    return int(np.datetime64(s).astype("datetime64[s]").astype("int64"))


def set_determinism(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class PriceData:
    def __init__(self) -> None:
        m = np.load(DATA_FILE)
        self.unix = m["unix"]
        self.price = m["price"].astype(np.float32)
        self.ws100 = m["ws100"].astype(np.float32)
        self.ghi = m["ghi"].astype(np.float32)
        self.hour = m["hour"]
        self.dow = m["dow"]
        self.month = m["month"]
        self.hol = m["hol"]
        self.idx = np.arange(T0, len(self.price) - KMAX)
        ux = self.unix[self.idx]
        self.masks = {
            "train": (ux >= unix("2020-10-01")) & (ux < unix("2024-01-01")),
            "dev": (ux >= unix("2024-01-01")) & (ux < unix("2025-01-01")),
            "test": (ux >= unix("2025-01-01")) & (ux < unix("2026-01-01")),
        }
        self.cat = np.stack(
            [self.hour[self.idx], self.dow[self.idx],
             self.month[self.idx], self.hol[self.idx]], 1
        )
        self.p168 = self.price[self.idx - 168]
        self.y = self.price[self.idx]
        cs = np.r_[0.0, np.cumsum(self.price.astype(np.float64))]
        self.bt = np.array(
            [(cs[t - 167] - cs[t - 335]) / 168.0 for t in self.idx],
            dtype=np.float32,
        )
        self.rel = self.p168 - self.bt
        tr = self.masks["train"]
        self.stats = {
            "price_mean": float(self.y[tr].mean()),
            "price_std": float(self.y[tr].std()),
            "wind_mean": float(self.ws100[self.idx][tr].mean()),
            "wind_std": float(self.ws100[self.idx][tr].std() + 1e-9),
            "ghi_mean": float(self.ghi[self.idx][tr].mean()),
            "ghi_std": float(self.ghi[self.idx][tr].std() + 1e-9),
            "bt_mean": float(self.bt[tr].mean()),
            "bt_std": float(self.bt[tr].std() + 1e-9),
            "rel_mean": float(self.rel[tr].mean()),
            "rel_std": float(self.rel[tr].std() + 1e-9),
        }

    def pack(self, split: str, cfg: dict) -> dict[str, np.ndarray]:
        mask = self.masks[split]
        st = self.stats
        if cfg["include_weather"]:
            wind_offsets = range(-cfg["kw"], cfg["kw"] + 1)
            ghi_offsets = range(-cfg["kg"], cfg["kg"] + 1)
            temp = np.stack(
                [
                    (self.ws100[self.idx + o][mask] - st["wind_mean"]) /
                    st["wind_std"]
                    for o in wind_offsets
                ],
                1,
            )[..., None].astype(np.float32)
            precip = np.stack(
                [
                    (self.ghi[self.idx + o][mask] - st["ghi_mean"]) /
                    st["ghi_std"]
                    for o in ghi_offsets
                ],
                1,
            ).astype(np.float32)
        else:
            temp = np.zeros((mask.sum(), 0, 1), np.float32)
            precip = np.zeros((mask.sum(), 0), np.float32)
        anchors = []
        if cfg["anchor"] in {"abs", "both"}:
            anchors.append(
                ((self.bt[mask] - st["bt_mean"]) / st["bt_std"])[:, None]
            )
        if cfg["anchor"] in {"rel", "both"}:
            anchors.append(
                ((self.rel[mask] - st["rel_mean"]) / st["rel_std"])[:, None]
            )
        holdist = (
            np.concatenate(anchors, 1).astype(np.float32)
            if anchors else np.zeros((mask.sum(), 0), np.float32)
        )
        hr = self.hour[self.idx][mask]
        lin = np.stack(
            [
                (self.p168[mask] - st["price_mean"]) / st["price_std"],
                self.cat[mask, 3].astype(np.float32),
                np.sin(2 * np.pi * hr / 24),
                np.cos(2 * np.pi * hr / 24),
            ],
            1,
        ).astype(np.float32)
        return {
            "cat": self.cat[mask],
            "load": (
                (self.p168[mask, None] - st["price_mean"]) /
                st["price_std"]
            ).astype(np.float32),
            "temp": temp,
            "precip": precip,
            "holdist": holdist,
            "lin": lin,
            "y": (
                (self.y[mask] - st["price_mean"]) / st["price_std"]
            ).astype(np.float32),
        }


def predict(model: nn.Module, tensors: tuple[torch.Tensor, ...]) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(tensors[-1]), 8192):
            out.append(
                model(*[tensors[k][i:i + 8192].to(T.DEVICE) for k in range(6)])
                .cpu()
            )
    return torch.cat(out).numpy()


def metric(pred: np.ndarray, target: np.ndarray, price_std: float) -> tuple[float, float]:
    err = pred - target
    return (
        float(np.sqrt(np.mean(err ** 2))) * price_std,
        float(np.mean(np.abs(err))) * price_std,
    )


def run_neural(data: PriceData, cfg: dict, seed: int) -> dict:
    set_determinism(seed)
    tr, dv, te = (data.pack(s, cfg) for s in ["train", "dev", "test"])
    trt, dvt, tet = T.to_tensors(tr), T.to_tensors(dv), T.to_tensors(te)
    model = T.EAPCRLag(
        n_temp=tr["temp"].shape[1],
        n_precip=tr["precip"].shape[1],
        d=32,
        use_linear=True,
        mlp_branch=True,
        n_extra_hol=0,
        n_holdist=tr["holdist"].shape[1],
        qkv_heads=cfg["qkv"],
        cnn=cfg["cnn"],
        n_load=1,
        temp_in=1,
    ).to(T.DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    c, lo, tp, pr, hd, li, yy = trt
    best = float("inf")
    best_state = None
    best_epoch = 0
    patience_count = 0
    started = time.time()
    for epoch in range(80):
        model.train()
        perm = torch.randperm(len(yy))
        for i in range(0, len(yy), 2048):
            b = perm[i:i + 2048]
            optimizer.zero_grad()
            p = model(
                c[b].to(T.DEVICE), lo[b].to(T.DEVICE), tp[b].to(T.DEVICE),
                pr[b].to(T.DEVICE), hd[b].to(T.DEVICE), li[b].to(T.DEVICE),
            )
            loss_fn(p, yy[b].to(T.DEVICE)).backward()
            optimizer.step()
        dev_pred = predict(model, dvt)
        dev_rmse, _ = metric(dev_pred, dv["y"], data.stats["price_std"])
        if dev_rmse < best - 1e-4:
            best = dev_rmse
            best_epoch = epoch + 1
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            patience_count = 0
        else:
            patience_count += 1
        if patience_count >= 8:
            break
    assert best_state is not None
    model.load_state_dict(best_state)
    dev_rmse, dev_mae = metric(
        predict(model, dvt), dv["y"], data.stats["price_std"]
    )
    test_rmse, test_mae = metric(
        predict(model, tet), te["y"], data.stats["price_std"]
    )
    params = sum(p.numel() for p in model.parameters())
    if cfg.get("save_model"):
        torch.save(
            {
                "task": "price_prediction",
                "config_name": cfg["name"],
                "seed": seed,
                "config": cfg,
                "state_dict": best_state,
                "normalization": data.stats,
                "sample_counts": {
                    "train": len(tr["y"]),
                    "dev": len(dv["y"]),
                    "test": len(te["y"]),
                },
                "best_epoch": best_epoch,
                "dev_rmse": dev_rmse,
                "test_rmse": test_rmse,
            },
            MODEL_DIR / f"{cfg['name']}_seed{seed}.pt",
        )
    return {
        "task": "price_prediction",
        "config": cfg["name"],
        "stage": cfg["stage"],
        "seed": seed,
        "description": cfg["description"],
        "features": cfg["features"],
        "train_n": len(tr["y"]),
        "dev_n": len(dv["y"]),
        "test_n": len(te["y"]),
        "feature_nodes": (
            tr["cat"].shape[1] + tr["load"].shape[1] +
            tr["temp"].shape[1] + tr["precip"].shape[1] +
            tr["holdist"].shape[1]
        ),
        "parameters": params,
        "best_epoch": best_epoch,
        "dev_rmse": dev_rmse,
        "dev_mae": dev_mae,
        "test_rmse": test_rmse,
        "test_mae": test_mae,
        "runtime_s": time.time() - started,
        "status": "ok",
    }


def fit_ols(xtr: np.ndarray, ytr: np.ndarray, x: np.ndarray) -> np.ndarray:
    mu = xtr.mean(0)
    sd = xtr.std(0) + 1e-9
    a = np.c_[(xtr - mu) / sd, np.ones(len(xtr))]
    coef, *_ = np.linalg.lstsq(a, ytr, rcond=None)
    return np.c_[(x - mu) / sd, np.ones(len(x))] @ coef


def run_baselines(data: PriceData) -> list[dict]:
    tr, dv, te = data.masks["train"], data.masks["dev"], data.masks["test"]
    st = data.stats
    ytr = (data.y[tr] - st["price_mean"]) / st["price_std"]
    ydv = (data.y[dv] - st["price_mean"]) / st["price_std"]
    yte = (data.y[te] - st["price_mean"]) / st["price_std"]
    base = {
        "task": "price_prediction", "seed": -1,
        "train_n": int(tr.sum()), "dev_n": int(dv.sum()), "test_n": int(te.sum()),
        "best_epoch": 0, "runtime_s": 0.0, "status": "ok",
    }
    pred = (data.p168[te] - st["price_mean"]) / st["price_std"]
    rmse, mae = metric(pred, yte, st["price_std"])
    rows = [{
        **base, "config": "P00_persistence", "stage": 0,
        "description": "Last-week same-hour price persistence",
        "features": "price[t-168]", "feature_nodes": 1, "parameters": 0,
        "dev_rmse": np.nan, "dev_mae": np.nan,
        "test_rmse": rmse, "test_mae": mae,
    }]
    h = data.hour[data.idx]
    linear4 = np.stack(
        [
            data.p168, data.hol[data.idx].astype(np.float32),
            np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24),
        ],
        1,
    )
    linear7 = np.c_[
        linear4,
        np.sin(2 * np.pi * data.dow[data.idx] / 7),
        np.cos(2 * np.pi * data.dow[data.idx] / 7),
        np.sin(2 * np.pi * data.month[data.idx] / 12),
        np.cos(2 * np.pi * data.month[data.idx] / 12),
        data.ws100[data.idx],
        data.ghi[data.idx],
    ]
    for name, stage, x, desc in [
        (
            "P01_linear_first_week", 1, linear4,
            "OLS on price[t-168], holiday, sin/cos hour",
        ),
        (
            "P02_linear_calendar_weather", 2, linear7,
            "OLS first-week price + cyclic calendar + current wind/irradiance",
        ),
    ]:
        started = time.time()
        pdv = fit_ols(x[tr], ytr, x[dv])
        pte = fit_ols(x[tr], ytr, x[te])
        drmse, dmae = metric(pdv, ydv, st["price_std"])
        trmse, tmae = metric(pte, yte, st["price_std"])
        rows.append({
            **base, "config": name, "stage": stage,
            "description": desc, "features": desc,
            "feature_nodes": x.shape[1], "parameters": x.shape[1] + 1,
            "dev_rmse": drmse, "dev_mae": dmae,
            "test_rmse": trmse, "test_mae": tmae,
            "runtime_s": time.time() - started,
        })
    return rows


def append_row(row: dict) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([row]).reindex(columns=RUN_COLUMNS)
    if RESULT_CSV.exists():
        existing = pd.read_csv(RESULT_CSV).reindex(columns=RUN_COLUMNS)
        keep = ~(
            existing["config"].astype(str).eq(str(row["config"]))
            & existing["seed"].astype(int).eq(int(row["seed"]))
        )
        frame = pd.concat([existing.loc[keep], frame], ignore_index=True)
    temp_csv = RESULT_CSV.with_name(f"{RESULT_CSV.name}.tmp")
    frame.to_csv(temp_csv, index=False)
    temp_csv.replace(RESULT_CSV)



def refresh_summary_csv() -> None:
    if not RESULT_CSV.exists():
        return
    df = pd.read_csv(RESULT_CSV)
    if df.empty:
        return
    ok = df[df["status"] == "ok"].copy()
    rows = []
    if not ok.empty:
        ok["seed"] = ok["seed"].astype(int)
        grouped = ok.groupby(["config", "stage", "description", "features"], dropna=False, sort=True)
        for (config, stage, description, features), g in grouped:
            real_seed_mask = g["seed"] >= 0
            seeds = sorted(g.loc[real_seed_mask, "seed"].astype(int).unique().tolist())
            seed_text = ",".join(str(s) for s in seeds) if seeds else "baseline"
            rows.append({
                "config": config,
                "stage": int(stage) if pd.notna(stage) else "",
                "description": description,
                "features": features,
                "seeds": seed_text,
                "train_n": int(g["train_n"].dropna().iloc[0]) if g["train_n"].notna().any() else "",
                "dev_n": int(g["dev_n"].dropna().iloc[0]) if g["dev_n"].notna().any() else "",
                "test_n": int(g["test_n"].dropna().iloc[0]) if g["test_n"].notna().any() else "",
                "test_rmse_mean": float(g["test_rmse"].mean()) if g["test_rmse"].notna().any() else "",
                "test_rmse_std": float(g["test_rmse"].std(ddof=0)) if g["test_rmse"].notna().any() else "",
                "test_mae_mean": float(g["test_mae"].mean()) if g["test_mae"].notna().any() else "",
                "test_mae_std": float(g["test_mae"].std(ddof=0)) if g["test_mae"].notna().any() else "",
                "runtime_s_mean": float(g["runtime_s"].mean()) if g["runtime_s"].notna().any() else "",
                "runtime_s_std": float(g["runtime_s"].std(ddof=0)) if g["runtime_s"].notna().any() else "",
                "status": "ok",
            })
    failed = df[df["status"] != "ok"].copy()
    if not failed.empty:
        existing = {row["config"] for row in rows}
        failed = failed.sort_values(["config", "stage", "seed"]).groupby("config", sort=True).tail(1)
        for _, r in failed.iterrows():
            if r["config"] in existing:
                continue
            rows.append({
                "config": r.get("config", ""),
                "stage": int(r["stage"]) if pd.notna(r.get("stage")) else "",
                "description": r.get("description", ""),
                "features": r.get("features", ""),
                "seeds": "",
                "train_n": "",
                "dev_n": "",
                "test_n": "",
                "test_rmse_mean": "",
                "test_rmse_std": "",
                "test_mae_mean": "",
                "test_mae_std": "",
                "runtime_s_mean": "",
                "runtime_s_std": "",
                "status": str(r.get("status", "failed")),
            })
    summary = pd.DataFrame(rows).reindex(columns=SUMMARY_COLUMNS)
    summary = summary.sort_values(["stage", "config"], na_position="last")
    summary.to_csv(SUMMARY_CSV, index=False)

def completed_keys() -> set[tuple[str, int]]:
    if not RESULT_CSV.exists():
        return set()
    df = pd.read_csv(RESULT_CSV)
    return set(zip(df["config"].astype(str), df["seed"].astype(int)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--only", default="")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x]
    wanted = {x for x in args.only.split(",") if x}
    done = set() if args.force else completed_keys()
    data = PriceData()
    for row in run_baselines(data):
        key = (row["config"], int(row["seed"]))
        if (not wanted or row["config"] in wanted) and key not in done:
            append_row(row)
            refresh_summary_csv()
            print(json.dumps(row, ensure_ascii=False), flush=True)
    for cfg in CONFIGS:
        if wanted and cfg["name"] not in wanted:
            continue
        for seed in seeds:
            key = (cfg["name"], seed)
            if key in done:
                print(f"SKIP {key}", flush=True)
                continue
            print(f"START {cfg['name']} seed={seed}", flush=True)
            try:
                row = run_neural(data, cfg, seed)
            except Exception as exc:
                row = {
                    "task": "price_prediction", "config": cfg["name"],
                    "stage": cfg["stage"], "seed": seed,
                    "description": cfg["description"], "features": cfg["features"],
                    "status": "failed", "error": repr(exc),
                }
            append_row(row)
            refresh_summary_csv()
            print(json.dumps(row, ensure_ascii=False), flush=True)

    refresh_summary_csv()

if __name__ == "__main__":
    main()


