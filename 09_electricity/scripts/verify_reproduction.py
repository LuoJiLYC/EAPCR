from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "load_prediction": {"rows": 53, "neural_configs": 10, "final": "L12_final_no336"},
    "price_prediction": {"rows": 43, "neural_configs": 8, "final": "P10_dual_anchor_final"},
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def aggregate(rows: list[dict[str, str]]) -> dict[str, dict[str, float | int]]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        if row["status"] == "ok":
            grouped.setdefault(row["config"], []).append(row)
    result = {}
    for config, group in grouped.items():
        seeded = [row for row in group if int(row["seed"]) >= 0]
        used = seeded or group
        rmse = [float(row["test_rmse"]) for row in used]
        mae = [float(row["test_mae"]) for row in used]
        result[config] = {
            "seeds": len({int(row["seed"]) for row in seeded}),
            "train_n": int(float(used[0]["train_n"])),
            "dev_n": int(float(used[0]["dev_n"])),
            "test_n": int(float(used[0]["test_n"])),
            "rmse_mean": statistics.fmean(rmse),
            "rmse_sd": statistics.pstdev(rmse),
            "mae_mean": statistics.fmean(mae),
            "mae_sd": statistics.pstdev(mae),
        }
    return result


def check_manifest(task_root: Path) -> list[str]:
    errors = []
    manifest = task_root / "data" / "DATA_MANIFEST.json"
    for item in json.loads(manifest.read_text(encoding="utf-8")):
        path = task_root / "data" / item["file"]
        if not path.exists():
            errors.append(f"missing data file: {path}")
        elif path.stat().st_size != item["bytes"]:
            errors.append(f"size mismatch: {path}")
        elif sha256(path) != item["sha256"]:
            errors.append(f"sha256 mismatch: {path}")
    return errors


def check_task(task: str, raw_path: Path, reference_path: Path,
               tolerance_pct: float) -> tuple[dict, list[str]]:
    errors: list[str] = []
    rows = read_csv(raw_path)
    keys = [(row["config"], int(row["seed"])) for row in rows]
    if len(rows) != EXPECTED[task]["rows"]:
        errors.append(f"{task}: expected {EXPECTED[task]['rows']} rows, found {len(rows)}")
    if len(keys) != len(set(keys)):
        errors.append(f"{task}: duplicate (config, seed) rows")
    failed = [row for row in rows if row["status"] != "ok"]
    if failed:
        errors.append(f"{task}: {len(failed)} failed rows")

    current = aggregate(rows)
    reference = aggregate(read_csv(reference_path))
    neural = [value for value in current.values() if value["seeds"] > 0]
    if len(neural) != EXPECTED[task]["neural_configs"]:
        errors.append(f"{task}: unexpected neural config count {len(neural)}")
    for config, values in current.items():
        expected_seeds = 0 if config.startswith(("L0", "P0")) and int(config[1:3]) < 3 else 5
        if values["seeds"] != expected_seeds:
            errors.append(f"{task}/{config}: expected {expected_seeds} seeds")
        if config in reference:
            ref = reference[config]
            if (values["train_n"], values["dev_n"], values["test_n"]) != (
                ref["train_n"], ref["dev_n"], ref["test_n"]
            ):
                errors.append(f"{task}/{config}: sample counts differ from reference")
            drift = 100.0 * (values["rmse_mean"] - ref["rmse_mean"]) / ref["rmse_mean"]
            values["rmse_reference"] = ref["rmse_mean"]
            values["rmse_drift_pct"] = drift
            if abs(drift) > tolerance_pct:
                errors.append(
                    f"{task}/{config}: RMSE drift {drift:.3f}% exceeds {tolerance_pct:.3f}%"
                )
    final = current[EXPECTED[task]["final"]]
    return {
        "rows": len(rows),
        "failed": len(failed),
        "duplicate_keys": len(keys) - len(set(keys)),
        "final_config": EXPECTED[task]["final"],
        "final_metrics": final,
    }, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate data, results and reproduction drift.")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--tolerance-pct", type=float, default=3.0)
    args = parser.parse_args()
    root = args.root.resolve()
    errors: list[str] = []
    output = {"root": str(root), "tasks": {}}

    for task in EXPECTED:
        task_root = root / task
        errors.extend(check_manifest(task_root))
        raw = task_root / "results" / "raw" / "experiment_runs.csv"
        reference = root / "results" / "server_20260720" / task / "experiment_runs.csv"
        summary, task_errors = check_task(task, raw, reference, args.tolerance_pct)
        output["tasks"][task] = summary
        errors.extend(task_errors)

    output["status"] = "ok" if not errors else "failed"
    output["errors"] = errors
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
