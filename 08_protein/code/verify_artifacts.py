"""Validate the packaged Davis data split and all saved final-epoch results."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


METRICS = ("mse", "ci", "rm2", "mae", "rmse", "r2")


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
    corr = np.corrcoef(y_true, y_pred)[0, 1]
    r2 = corr * corr
    denominator = np.sum(y_pred * y_pred)
    r02 = 0.0 if denominator == 0 else 1 - np.sum((y_true - (np.sum(y_true * y_pred) / denominator) * y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2)
    return float(r2 * (1 - math.sqrt(abs(r2 - r02))))


def recompute(path):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    y_true = np.asarray([float(row["true_value"]) for row in rows])
    y_pred = np.asarray([float(row["predicted_value"]) for row in rows])
    mse = mean_squared_error(y_true, y_pred)
    return len(rows), {
        "mse": float(mse),
        "ci": concordance_index(y_true, y_pred),
        "rm2": rm2_score(y_true, y_pred),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(math.sqrt(mse)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    root = args.root.resolve()
    errors = []

    expected_lines = {"train.txt": 24044, "test.txt": 6012}
    for name, expected in expected_lines.items():
        count = sum(1 for _ in (root / "data" / name).open(encoding="utf-8"))
        if count != expected:
            errors.append(f"data/{name}: expected {expected} rows, found {count}")

    for model in ("eapcr", "eacr"):
        for seed in range(47, 52):
            run = root / "results" / model / f"seed_{seed}"
            metrics_path = run / "final_metrics.json"
            history_path = run / "history.csv"
            predictions_path = run / "final_predictions.csv"
            if not all(path.is_file() for path in (metrics_path, history_path, predictions_path)):
                errors.append(f"missing artifact(s): {model}/seed_{seed}")
                continue
            saved = json.loads(metrics_path.read_text(encoding="utf-8"))
            with history_path.open(encoding="utf-8", newline="") as handle:
                history = list(csv.DictReader(handle))
            if len(history) != 2000 or int(history[-1]["epoch"]) != 2000:
                errors.append(f"history incomplete: {model}/seed_{seed}")
            count, calculated = recompute(predictions_path)
            if count != 6012:
                errors.append(f"prediction count: {model}/seed_{seed}={count}")
            for key in METRICS:
                if not np.isclose(calculated[key], saved["final_test"][key], rtol=0, atol=2e-6):
                    errors.append(f"metric mismatch: {model}/seed_{seed}/{key}")

    if errors:
        print("VALIDATION FAILED")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)
    print("VALIDATION PASSED: 2 data splits and 10 complete seed runs are internally consistent.")


if __name__ == "__main__":
    main()
