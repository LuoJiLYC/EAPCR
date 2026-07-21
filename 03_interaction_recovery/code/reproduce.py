"""Single entry point for auditing, analyzing, and rerunning the experiment."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
FINAL_CONFIG = {
    "N": 60,
    "K_int": 8,
    "K_add": 0,
    "K_spur": 8,
    "rho": 0.05,
    "beta_int": 1.2,
    "beta_add": 0.0,
    "n_train": 20000,
    "n_test": 5000,
    "emb_dim": 32,
    "hidden": 256,
    "batch_size": 256,
    "learning_rate": 5e-4,
    "weight_decay": 1e-5,
    "epochs": 20,
    "cnn_channels": [32, 64],
    "cnn_pool": 8,
    "variant": "full",
    "top_k": 8,
}


def resolve_under_root(value: str | Path) -> Path:
    path = Path(value)
    path = path if path.is_absolute() else ROOT / path
    path = path.resolve()
    try:
        path.relative_to(ROOT)
    except ValueError as error:
        raise ValueError(f"Path must stay inside the package: {path}") from error
    return path


def run_checked(command: list[str]) -> None:
    print("+", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def run_analysis(input_dir: Path, analysis_dir: Path) -> dict:
    analysis_dir.mkdir(parents=True, exist_ok=True)
    run_checked([
        PYTHON, str(ROOT / "code" / "audit.py"),
        "--package", str(ROOT), "--out", str(analysis_dir),
    ])
    run_checked([
        PYTHON, str(ROOT / "code" / "analyze.py"),
        "--original", str(input_dir / "original"),
        "--reordered", str(input_dir / "reordered"),
        "--out", str(analysis_dir), "--saved-package", str(ROOT),
    ])
    return verify(input_dir, analysis_dir)


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def config_matches(config: dict, reordered: bool) -> bool:
    base_ok = all(config.get(key) == value for key, value in FINAL_CONFIG.items())
    feature_order = config.get("feature_order")
    if reordered:
        mapping = read_json(ROOT / "data" / "reordered_manifest.json")
        return base_ok and feature_order == mapping["feature_order"]
    return base_ok and feature_order is None


def verify(input_dir: Path, analysis_dir: Path) -> dict:
    audit = read_json(analysis_dir / "data_audit.json")
    analysis = read_json(analysis_dir / "analysis_summary.json")
    source = read_json(analysis_dir / "source_mean_metrics.json")
    orders = {item["name"]: item for item in analysis["orders"]}
    checks: dict[str, bool] = {
        f"data_{name}": bool(value) for name, value in audit["checks"].items()
    }
    comparisons = {}
    layout_specs = [
        ("original", "generation_order", False),
        ("reordered", "fixed_reordered_layout", True),
    ]
    for layout, order_name, is_reordered in layout_specs:
        directory = input_dir / layout
        result = read_json(directory / "results.json")
        matrices = sorted(directory.glob("matrices_seed*.npz"))
        checks[f"{layout}_has_10_seed_matrices"] = len(matrices) == 10
        checks[f"{layout}_uses_final_config"] = config_matches(result["config"], is_reordered)
        saved_ap = source[layout]["metrics"]["upper"]["average_precision"]
        fresh_ap = orders[order_name]["aggregate_mean_matrix"]["upper"]["average_precision"]
        saved_result = read_json(
            ROOT / "results" / "manuscript_reference" / f"{layout}_results.json"
        )
        saved_accuracy = sum(row["test_accuracy"] for row in saved_result["per_seed"]) / 10
        fresh_accuracy = sum(row["test_accuracy"] for row in result["per_seed"]) / 10
        ap_delta = abs(fresh_ap - saved_ap)
        accuracy_delta = abs(fresh_accuracy - saved_accuracy)
        checks[f"{layout}_aggregate_ap_within_0.03"] = ap_delta <= 0.03
        checks[f"{layout}_accuracy_within_0.01"] = accuracy_delta <= 0.01
        comparisons[layout] = {
            "saved_test_accuracy": saved_accuracy,
            "reproduced_test_accuracy": fresh_accuracy,
            "absolute_accuracy_difference": accuracy_delta,
            "saved_aggregate_ap": saved_ap,
            "reproduced_aggregate_ap": fresh_ap,
            "absolute_ap_difference": ap_delta,
        }
    summary = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "input": str(input_dir),
        "checks": checks,
        "comparisons": comparisons,
        "note": "Statistical reproduction; bitwise identity is not expected.",
    }
    with (analysis_dir / "verification_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if summary["status"] != "PASS":
        raise SystemExit("Verification failed; inspect results/analysis/verification_summary.json")
    return summary


def training_command(output: Path, device: str, reordered: bool) -> list[str]:
    command = [
        PYTHON, str(ROOT / "code" / "train.py"),
        "--data-dir", str(ROOT / "data"),
        "--device", device, "--out", str(output),
    ]
    if reordered:
        command.extend(["--feature-order-seed", "20260714"])
    return command


def run_training(output: Path, device_original: str, device_reordered: str, serial: bool) -> None:
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"Refusing to overwrite non-empty output directory: {output}")
    original = output / "original"
    reordered = output / "reordered"
    original.mkdir(parents=True, exist_ok=True)
    reordered.mkdir(parents=True, exist_ok=True)
    commands = [
        (training_command(original, device_original, False), original / "run.log"),
        (training_command(reordered, device_reordered, True), reordered / "run.log"),
    ]
    if serial:
        for command, log_path in commands:
            print("+", subprocess.list2cmdline(command), flush=True)
            with log_path.open("w", encoding="utf-8") as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    else:
        processes = []
        logs = []
        for command, log_path in commands:
            print("+", subprocess.list2cmdline(command), flush=True)
            log = log_path.open("w", encoding="utf-8")
            logs.append(log)
            processes.append(subprocess.Popen(
                command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT
            ))
        return_codes = [process.wait() for process in processes]
        for log in logs:
            log.close()
        if any(code != 0 for code in return_codes):
            raise SystemExit(f"Training failed with return codes {return_codes}; inspect run.log")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("verify", "analyze", "train"))
    parser.add_argument("--input", default="results/reproduction_20260720")
    parser.add_argument("--output", default="results/reproduction_new")
    parser.add_argument("--analysis-output", default="results/analysis")
    parser.add_argument("--device-original", default="cuda:0")
    parser.add_argument("--device-reordered", default="cuda:1")
    parser.add_argument("--serial", action="store_true")
    args = parser.parse_args()
    analysis_dir = resolve_under_root(args.analysis_output)
    if args.mode in {"verify", "analyze"}:
        run_analysis(resolve_under_root(args.input), analysis_dir)
    else:
        output = resolve_under_root(args.output)
        run_training(output, args.device_original, args.device_reordered, args.serial)
        run_analysis(output, analysis_dir)


if __name__ == "__main__":
    main()
