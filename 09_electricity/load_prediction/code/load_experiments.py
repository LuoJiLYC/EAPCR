"""Reproducible load-forecasting improvement ladder.

The released final configuration follows the historical paper-aligned protocol
and uses ``L12_final_no336`` as the default final model.
"""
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


DATA_DIR = ROOT / "data"
RAW_DIR = ROOT / "results" / "raw"
MODEL_DIR = ROOT / "results" / "models"
RESULT_CSV = RAW_DIR / "experiment_runs.csv"
SUMMARY_CSV = ROOT / "results" / "summary.csv"
STD_MW = T.STD_MW
RUN_COLUMNS = ["task", "config", "stage", "seed", "description", "features", "train_n", "dev_n", "test_n", "feature_nodes", "parameters", "best_epoch", "dev_rmse", "dev_mae", "test_rmse", "test_mae", "runtime_s", "status", "error"]
SUMMARY_COLUMNS = ['config', 'stage', 'description', 'features', 'seeds', 'train_n', 'dev_n', 'test_n', 'test_rmse_mean', 'test_rmse_std', 'test_mae_mean', 'test_mae_std', 'runtime_s_mean', 'runtime_s_std', 'status']

CONFIGS = [
    {
        "name": "L03_eapcr_basic",
        "stage": 3,
        "description": "Basic EAPCR: calendar + last-week load + current temperature/precipitation",
        "features": "hour,dow,month,holiday,load[t-168],temp[t],precip[t]",
        "kwargs": dict(N=0, precip_lag=False),
    },
    {
        "name": "L04_eapcr_basic_mlp",
        "stage": 4,
        "description": "Basic EAPCR plus four-feature MLP branch",
        "features": "L03 + MLP(load[t-168],holiday[t-168],sin/cos hour)",
        "kwargs": dict(N=0, precip_lag=False, use_linear=True, mlp_branch=True),
    },
    {
        "name": "L05_temp_lag12",
        "stage": 5,
        "description": "Add temperature thermal-inertia lags 1..12h",
        "features": "L04 + temperature[t..t-12]",
        "kwargs": dict(N=12, precip_lag=False, use_linear=True, mlp_branch=True),
    },
    {
        "name": "L06_histload",
        "stage": 6,
        "description": "Add two-week and adjacent-hour historical loads",
        "features": "L05 + load[t-336],load[t-169],load[t-167]",
        "kwargs": dict(
            N=12, precip_lag=False, use_linear=True, mlp_branch=True,
            histload=True,
        ),
    },
    {
        "name": "L07_holiday_pm24",
        "stage": 7,
        "description": "Add holiday context at +/-24h",
        "features": "L06 + holiday[t-24],holiday[t+24]",
        "kwargs": dict(
            N=12, precip_lag=False, use_linear=True, mlp_branch=True,
            histload=True, holctx=True,
        ),
    },
    {
        "name": "L08_holiday_distance",
        "stage": 8,
        "description": "Add distance to previous/next holiday",
        "features": "L07 + holiday distance previous/next",
        "kwargs": dict(
            N=12, precip_lag=False, use_linear=True, mlp_branch=True,
            histload=True, holctx=True, use_holdist=True,
        ),
    },
    {
        "name": "L09_holiday_pm48",
        "stage": 9,
        "description": "Add holiday context at +/-48h",
        "features": "L08 + holiday[t-48],holiday[t+48]",
        "kwargs": dict(
            N=12, precip_lag=False, use_linear=True, mlp_branch=True,
            histload=True, holctx=True, use_holdist=True, holwin48=True,
        ),
    },
    {
        "name": "L10_qkv4",
        "stage": 10,
        "description": "Replace symmetric E*E^T interaction with four-head QK",
        "features": "L09 features; four-head QK interaction",
        "kwargs": dict(
            N=12, precip_lag=False, use_linear=True, mlp_branch=True,
            histload=True, holctx=True, use_holdist=True, holwin48=True,
            qkv_heads=4,
        ),
    },
    {
        "name": "L11_cnn_k5",
        "stage": 11,
        "description": "Use 5x5 CNN kernels on both interaction views",
        "features": "L10 features; 5x5 CNN",
        "kwargs": dict(
            N=12, precip_lag=False, use_linear=True, mlp_branch=True,
            histload=True, holctx=True, use_holdist=True, holwin48=True,
            qkv_heads=4, cnn="k5",
        ),
    },
    {
        "name": "L12_final_no336",
        "stage": 12,
        "description": "Final historical protocol: remove load[t-336]",
        "features": "8 calendar/holiday + 3 loads + 13 temperatures + precipitation + 2 holiday distances",
        "kwargs": dict(
            N=12, precip_lag=False, use_linear=True, mlp_branch=True,
            histload=True, no336=True, holctx=True, use_holdist=True,
            holwin48=True, qkv_heads=4, cnn="k5",
        ),
        "save_model": True,
    },

]


def set_determinism(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def slice_example(ex: dict[str, np.ndarray], start: int) -> dict[str, np.ndarray]:
    return {k: v[start:] for k, v in ex.items()}


def prepare_examples(cfg: dict) -> tuple[dict, dict, dict, dict]:
    series = {s: T.reconstruct(s) for s in ["train", "dev", "test"]}
    t = series["train"]["temp"]
    p = series["train"]["precip"]
    stats = dict(tm=t.mean(), ts=t.std(), pm=p.mean(), ps=p.std())
    kw = dict(cfg["kwargs"])
    n_lag = kw.pop("N")
    precip_lag = kw.pop("precip_lag")
    build_keys = {
        "hdd", "histload", "histtemp", "histfuture", "holctx",
        "use_holdist", "no336", "holwin48", "holcount", "holwin72",
        "christmas", "tempday",
    }
    build_kw = {k: v for k, v in kw.items() if k in build_keys}
    examples = {
        s: T.build(series[s], n_lag, precip_lag, stats, **build_kw)
        for s in ["train", "dev", "test"]
    }
    trim = int(cfg.get("trim_boundary", 0))
    if trim:
        examples["dev"] = slice_example(examples["dev"], trim)
        examples["test"] = slice_example(examples["test"], trim)
    return examples["train"], examples["dev"], examples["test"], stats


def model_from_config(cfg: dict, ex: dict) -> T.EAPCRLag:
    kw = cfg["kwargs"]
    n_temp = ex["temp"].shape[1]
    n_precip = ex["precip"].shape[1]
    n_load = ex["load"].shape[1]
    n_extra_hol = ex["cat"].shape[1] - 4
    n_holdist = ex["holdist"].shape[1]
    return T.EAPCRLag(
        n_temp=n_temp,
        n_precip=n_precip,
        d=32,
        dropout=0.2,
        use_linear=bool(kw.get("use_linear", False)),
        temp_in=ex["temp"].shape[2],
        n_load=n_load,
        mlp_branch=bool(kw.get("mlp_branch", False)),
        n_extra_hol=n_extra_hol,
        n_holdist=n_holdist,
        qkv_heads=int(kw.get("qkv_heads", 0)),
        cnn=str(kw.get("cnn", "base")),
    ).to(T.DEVICE)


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


def metric(pred: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    err = pred - target
    return (
        float(np.sqrt(np.mean(err ** 2))) * STD_MW,
        float(np.mean(np.abs(err))) * STD_MW,
    )


def run_neural(cfg: dict, seed: int) -> dict:
    set_determinism(seed)
    tr, dv, te, stats = prepare_examples(cfg)
    trt, dvt, tet = T.to_tensors(tr), T.to_tensors(dv), T.to_tensors(te)
    model = model_from_config(cfg, tr)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    cat, load, temp, precip, holdist, lin, y = trt
    best = float("inf")
    best_state = None
    best_epoch = 0
    patience_count = 0
    started = time.time()
    for epoch in range(80):
        model.train()
        perm = torch.randperm(len(y))
        for i in range(0, len(y), 2048):
            b = perm[i:i + 2048]
            optimizer.zero_grad()
            p = model(
                cat[b].to(T.DEVICE), load[b].to(T.DEVICE),
                temp[b].to(T.DEVICE), precip[b].to(T.DEVICE),
                holdist[b].to(T.DEVICE), lin[b].to(T.DEVICE),
            )
            loss_fn(p, y[b].to(T.DEVICE)).backward()
            optimizer.step()
        dev_pred = predict(model, dvt)
        dev_rmse, _ = metric(dev_pred, dv["y"])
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
    dev_rmse, dev_mae = metric(predict(model, dvt), dv["y"])
    test_rmse, test_mae = metric(predict(model, tet), te["y"])
    params = sum(p.numel() for p in model.parameters())
    if cfg.get("save_model"):
        checkpoint = {
            "task": "load_prediction",
            "config_name": cfg["name"],
            "seed": seed,
            "config": cfg,
            "state_dict": best_state,
            "normalization": {
                "load_mean_mw": T.MEAN_MW,
                "load_std_mw": T.STD_MW,
                **{k: float(v) for k, v in stats.items()},
            },
            "sample_counts": {
                "train": len(tr["y"]), "dev": len(dv["y"]), "test": len(te["y"]),
            },
            "best_epoch": best_epoch,
            "dev_rmse": dev_rmse,
            "test_rmse": test_rmse,
        }
        torch.save(checkpoint, MODEL_DIR / f"{cfg['name']}_seed{seed}.pt")
    return {
        "task": "load_prediction",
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


def baseline_examples() -> tuple[dict, dict, dict]:
    cfg = next(c for c in CONFIGS if c["name"] == "L12_final_no336")
    tr, dv, te, _ = prepare_examples(cfg)
    return tr, dv, te


def fit_ols(x_train: np.ndarray, y_train: np.ndarray, x: np.ndarray) -> np.ndarray:
    mu = x_train.mean(0)
    sd = x_train.std(0) + 1e-9
    a = np.c_[(x_train - mu) / sd, np.ones(len(x_train))]
    coef, *_ = np.linalg.lstsq(a, y_train, rcond=None)
    return np.c_[(x - mu) / sd, np.ones(len(x))] @ coef


def run_baselines() -> list[dict]:
    tr, dv, te = baseline_examples()
    base = {
        "task": "load_prediction",
        "seed": -1,
        "train_n": len(tr["y"]),
        "dev_n": len(dv["y"]),
        "test_n": len(te["y"]),
        "parameters": 0,
        "best_epoch": 0,
        "runtime_s": 0.0,
        "status": "ok",
    }
    rows = []
    pred = te["load"][:, 0]
    rmse, mae = metric(pred, te["y"])
    rows.append({
        **base, "config": "L00_persistence", "stage": 0,
        "description": "Last-week same-hour persistence",
        "features": "load[t-168]", "feature_nodes": 1,
        "dev_rmse": np.nan, "dev_mae": np.nan,
        "test_rmse": rmse, "test_mae": mae,
    })
    variants = [
        ("L01_linear_first_week", 1, tr["lin"], dv["lin"], te["lin"],
         "OLS on load[t-168], holiday[t-168], sin/cos hour"),
        (
            "L02_linear_calendar", 2,
            np.c_[
                tr["lin"],
                np.sin(2 * np.pi * tr["cat"][:, 1] / 7),
                np.cos(2 * np.pi * tr["cat"][:, 1] / 7),
                np.sin(2 * np.pi * tr["cat"][:, 2] / 12),
                np.cos(2 * np.pi * tr["cat"][:, 2] / 12),
            ],
            np.c_[
                dv["lin"],
                np.sin(2 * np.pi * dv["cat"][:, 1] / 7),
                np.cos(2 * np.pi * dv["cat"][:, 1] / 7),
                np.sin(2 * np.pi * dv["cat"][:, 2] / 12),
                np.cos(2 * np.pi * dv["cat"][:, 2] / 12),
            ],
            np.c_[
                te["lin"],
                np.sin(2 * np.pi * te["cat"][:, 1] / 7),
                np.cos(2 * np.pi * te["cat"][:, 1] / 7),
                np.sin(2 * np.pi * te["cat"][:, 2] / 12),
                np.cos(2 * np.pi * te["cat"][:, 2] / 12),
            ],
            "OLS first-week features plus cyclic weekday/month",
        ),
    ]
    for name, stage, xtr, xdv, xte, desc in variants:
        started = time.time()
        pdv = fit_ols(xtr, tr["y"], xdv)
        pte = fit_ols(xtr, tr["y"], xte)
        drmse, dmae = metric(pdv, dv["y"])
        trmse, tmae = metric(pte, te["y"])
        rows.append({
            **base, "config": name, "stage": stage,
            "description": desc, "features": desc,
            "feature_nodes": xtr.shape[1],
            "parameters": xtr.shape[1] + 1,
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
    T.DATA = DATA_DIR
    T.OUT = RAW_DIR
    seeds = [int(x) for x in args.seeds.split(",") if x]
    wanted = {x for x in args.only.split(",") if x}
    done = set() if args.force else completed_keys()
    for row in run_baselines():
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
                row = run_neural(cfg, seed)
            except Exception as exc:
                row = {
                    "task": "load_prediction", "config": cfg["name"],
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






