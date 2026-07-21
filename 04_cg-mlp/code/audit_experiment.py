"""Audit the organized CG-MLP experiment and write reproducibility manifests."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image


EXPERIMENT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = EXPERIMENT_DIR / "data"
TABLE_DIR = EXPERIMENT_DIR / "results" / "tables"
RAW_CAPACITY_DIR = (
    EXPERIMENT_DIR
    / "results"
    / "raw"
    / "capacity_matched_random"
    / "results_capacity_matched"
)
TRAIN_SIZES = [500, 1000, 2000, 4000, 7000, 10000]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_split(split_dir: Path) -> tuple[dict, set[str]]:
    image_paths = sorted(split_dir.rglob("*.png"))
    class_counts = Counter(path.parent.name for path in image_paths)
    sizes = set()
    modes = set()
    pixel_values = set()
    hashes = set()
    for path in image_paths:
        hashes.add(sha256(path))
        with Image.open(path) as image:
            sizes.add(tuple(image.size))
            modes.add(image.mode)
            pixel_values.update(int(value) for value in np.unique(np.asarray(image)))
    record = {
        "split": split_dir.name,
        "n_images": len(image_paths),
        "n_classes": len(class_counts),
        "class_counts": dict(sorted(class_counts.items())),
        "image_sizes": sorted(sizes),
        "image_modes": sorted(modes),
        "pixel_values": sorted(pixel_values),
        "unique_content_hashes": len(hashes),
    }
    return record, hashes


def audit_capacity_results() -> dict:
    paths = sorted(RAW_CAPACITY_DIR.glob("results_*/cgmlp_*.json"))
    errors = []
    parameter_ratios = []
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            result = json.load(handle)
        trajectory = result["history"]["test_accuracy_list"]
        expected_epochs = result["model_config"]["epochs"]
        if len(trajectory) != expected_epochs:
            errors.append(f"{path}: expected {expected_epochs} epochs, got {len(trajectory)}")
        recomputed = float(np.mean(trajectory[-10:]))
        if not np.isclose(recomputed, result["last10_mean_acc"], atol=1e-12):
            errors.append(f"{path}: last10 mean mismatch")
        parameter_ratios.append(result["parameter_ratio_to_reference_mean"])
    return {
        "completed_json": len(paths),
        "expected_json": 60,
        "validation_errors": errors,
        "min_parameter_ratio_to_six_method_mean": min(parameter_ratios),
        "max_parameter_ratio_to_six_method_mean": max(parameter_ratios),
    }


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    split_names = ["test"] + [f"train_{size}" for size in TRAIN_SIZES]
    split_records = []
    split_hashes = {}
    for split_name in split_names:
        record, hashes = audit_split(DATA_DIR / split_name)
        split_records.append(record)
        split_hashes[split_name] = hashes

    with (TABLE_DIR / "data_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "split",
                "n_images",
                "n_classes",
                "class_counts",
                "image_sizes",
                "image_modes",
                "pixel_values",
                "unique_content_hashes",
            ],
        )
        writer.writeheader()
        for record in split_records:
            row = dict(record)
            row["class_counts"] = json.dumps(row["class_counts"], ensure_ascii=False)
            row["image_sizes"] = json.dumps(row["image_sizes"])
            row["image_modes"] = json.dumps(row["image_modes"])
            row["pixel_values"] = json.dumps(row["pixel_values"])
            writer.writerow(row)

    nested_checks = {}
    prior = None
    for size in TRAIN_SIZES:
        current = split_hashes[f"train_{size}"]
        if prior is not None:
            nested_checks[f"previous_subset_of_train_{size}"] = prior.issubset(current)
        prior = current

    original_rows = sum(1 for _ in (TABLE_DIR / "original_results.csv").open(encoding="utf-8-sig")) - 1
    capacity_rows = sum(
        1 for _ in (TABLE_DIR / "capacity_matched_random_runs.csv").open(encoding="utf-8-sig")
    ) - 1
    audit = {
        "data": {
            "splits": split_records,
            "train_splits_are_nested_by_content": all(nested_checks.values()),
            "nested_checks": nested_checks,
            "test_overlap_with_train_10000": len(
                split_hashes["test"] & split_hashes["train_10000"]
            ),
        },
        "results": {
            "original_summary_rows": original_rows,
            "capacity_matched_summary_rows": capacity_rows,
            "capacity_matched_raw": audit_capacity_results(),
        },
    }
    (TABLE_DIR / "experiment_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    errors = audit["results"]["capacity_matched_raw"]["validation_errors"]
    if original_rows != 600 or capacity_rows != 60 or errors:
        raise SystemExit("Experiment audit failed; inspect experiment_audit.json")
    print("Audit passed: 600 original rows, 60 capacity-matched rows, 0 trajectory errors")
    print(f"Wrote: {TABLE_DIR / 'data_manifest.csv'}")
    print(f"Wrote: {TABLE_DIR / 'experiment_audit.json'}")


if __name__ == "__main__":
    main()
