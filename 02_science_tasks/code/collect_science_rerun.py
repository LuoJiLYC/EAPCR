from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


CLASSIFICATION_DATASETS = {
    "HeartD",
    "Lung",
    "Kidney",
    "Hepatitis",
    "HeartF",
    "Liver",
    "BreastW",
    "Dermatology",
    "Thyroid",
    "HCC",
    "BreastC",
    "COVID",
    "Airlines",
    "German",
    "Online",
    "DI-Bandgap",
    "PV-Stab",
}
MACRO_F1_DATASETS = {"Kidney", "Dermatology", "DI-Bandgap", "PV-Stab"}
MODEL_ORDER = [
    "DT",
    "RF",
    "GBDT",
    "CatBoost",
    "XGBoost",
    "LightGBM",
    "SVM",
    "LogReg/LinearReg",
    "TabPFN",
    "EAPCR",
]
MODEL_DIR_MAP = {
    "02_catboost": "CatBoost",
    "03_xgboost": "XGBoost",
    "04_lightgbm": "LightGBM",
    "05_tabpfn": "TabPFN",
    "06_eapcr": "EAPCR",
}


def last_pair(pattern: str, text: str, label: str) -> tuple[float, float]:
    matches = re.findall(pattern, text, flags=re.IGNORECASE)
    if not matches:
        raise ValueError(f"Missing {label}")
    mean, std = matches[-1]
    return float(mean), float(std)


def parse_per_class_f1(text: str) -> tuple[float, float]:
    matches = re.findall(
        r"Mean Per-class F1:\s*\[([^\]]+)\]\s*[±+]\s*\[([^\]]+)\]",
        text,
        flags=re.IGNORECASE,
    )
    if not matches:
        raise ValueError("Missing per-class F1")
    means = [float(value) for value in matches[-1][0].replace(",", " ").split()]
    stds = [float(value) for value in matches[-1][1].replace(",", " ").split()]
    if len(means) < 2 or len(stds) < 2:
        raise ValueError(f"Expected class-1 F1, found means={means}, stds={stds}")
    return means[1], stds[1]


def parse_metrics(dataset: str, model: str, text: str) -> dict[str, object]:
    if dataset in CLASSIFICATION_DATASETS:
        accuracy_mean, accuracy_std = last_pair(
            r"Mean accuracy:\s*([-+0-9.eE]+)\s*[±+]\s*([-+0-9.eE]+)", text, "accuracy"
        )
        if dataset in MACRO_F1_DATASETS:
            f1_mean, f1_std = last_pair(
                r"Mean macro f1:\s*([-+0-9.eE]+)\s*[±+]\s*([-+0-9.eE]+)",
                text,
                "macro F1",
            )
            f1_rule = "macro"
        else:
            f1_mean, f1_std = parse_per_class_f1(text)
            f1_rule = "class_1"
        return {
            "dataset": dataset,
            "model": model,
            "task_type": "classification",
            "metric1_name": "Accuracy",
            "metric1_mean": accuracy_mean,
            "metric1_std": accuracy_std,
            "metric2_name": "F1",
            "metric2_mean": f1_mean,
            "metric2_std": f1_std,
            "f1_rule": f1_rule,
        }

    r2_mean, r2_std = last_pair(
        r"Mean R(?:2|²)\s*:?\s*([-+0-9.eE]+)\s*[±+]\s*([-+0-9.eE]+)", text, "R2"
    )
    rmse_mean, rmse_std = last_pair(
        r"Mean RMSE\s*:?\s*([-+0-9.eE]+)\s*[±+]\s*([-+0-9.eE]+)", text, "RMSE"
    )
    return {
        "dataset": dataset,
        "model": model,
        "task_type": "regression",
        "metric1_name": "R2",
        "metric1_mean": r2_mean,
        "metric1_std": r2_std,
        "metric2_name": "RMSE",
        "metric2_mean": rmse_mean,
        "metric2_std": rmse_std,
        "f1_rule": "",
    }


def split_ml_sections(text: str) -> dict[str, str]:
    pattern = re.compile(r"={10,}\s+(DT|RF|GBDT|SVM|LogReg|Linear)\s+={10,}")
    matches = list(pattern.finditer(text))
    sections: dict[str, str] = {}
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        name = match.group(1)
        model = "LogReg/LinearReg" if name in {"LogReg", "Linear"} else name
        sections[model] = text[start:end]
    return sections


def collect(log_dir: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for log_path in sorted(log_dir.glob("*.out")):
        match = re.fullmatch(r"(?P<task>\d{2}_.+)__(?P<model_dir>\d{2}_.+)\.out", log_path.name)
        if not match:
            continue
        dataset = match.group("task").split("_", 1)[1]
        model_dir = match.group("model_dir")
        if model_dir != "01_ml" and model_dir not in MODEL_DIR_MAP:
            continue
        text = log_path.read_text(encoding="utf-8", errors="replace")
        if model_dir == "01_ml":
            sections = split_ml_sections(text)
            expected = {"DT", "RF", "GBDT", "SVM", "LogReg/LinearReg"}
            if set(sections) != expected:
                raise ValueError(f"{log_path}: model sections {sorted(sections)} != {sorted(expected)}")
            for model in ("DT", "RF", "GBDT", "SVM", "LogReg/LinearReg"):
                record = parse_metrics(dataset, model, sections[model])
                records.append(record)
        else:
            model = MODEL_DIR_MAP[model_dir]
            record = parse_metrics(dataset, model, text)
            records.append(record)

    records.sort(key=lambda row: (row["dataset"], MODEL_ORDER.index(str(row["model"]))))
    keys = {(str(row["dataset"]), str(row["model"])) for row in records}
    if len(records) != 220 or len(keys) != 220:
        raise ValueError(f"Expected 220 unique dataset-model records, found {len(records)} rows/{len(keys)} keys")
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("log_dir", type=Path)
    parser.add_argument("--json", dest="json_path", type=Path, required=True)
    parser.add_argument("--csv", dest="csv_path", type=Path, required=True)
    parser.add_argument("--xlsx", dest="xlsx_path", type=Path)
    args = parser.parse_args()

    records = collect(args.log_dir.resolve())
    args.json_path.parent.mkdir(parents=True, exist_ok=True)
    args.csv_path.parent.mkdir(parents=True, exist_ok=True)
    args.json_path.write_text(
        json.dumps({"records": records}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    fieldnames = list(records[0])
    with args.csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    if args.xlsx_path:
        import pandas as pd

        args.xlsx_path.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(records)
        with pd.ExcelWriter(args.xlsx_path, engine="openpyxl") as writer:
            frame.to_excel(writer, index=False, sheet_name="results")
    print(f"records={len(records)}")


if __name__ == "__main__":
    main()
