"""Audit the canonical CSV data and the deterministic feature reordering."""

from __future__ import annotations

import argparse
import csv
import json
from math import comb
from pathlib import Path

import numpy as np


def binary_mi(first, second):
    counts = np.zeros((2, 2), dtype=np.float64)
    np.add.at(counts, (first.astype(int), second.astype(int)), 1)
    joint = counts / counts.sum()
    expected = joint.sum(axis=1, keepdims=True) @ joint.sum(axis=0, keepdims=True)
    valid = joint > 0
    return float(np.sum(joint[valid] * np.log(joint[valid] / expected[valid])))


def pair_positions(order):
    inverse = np.empty(len(order), dtype=np.int64)
    inverse[order] = np.arange(len(order))
    positives = [(index, 59 - index) for index in range(8)]
    traps = [(8 + 2 * index, 9 + 2 * index) for index in range(8)]

    def mapped(pair):
        return tuple(sorted((int(inverse[pair[0]]), int(inverse[pair[1]]))))

    return {
        "positive_pairs": [list(mapped(pair)) for pair in positives],
        "trap_pairs": [list(mapped(pair)) for pair in traps],
        "noise_columns": sorted(int(inverse[index]) for index in range(24, 52)),
    }


def summarize(values):
    values = np.asarray(values, dtype=float)
    return {"mean": float(values.mean()), "min": float(values.min()), "max": float(values.max())}


def load_layout(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data_dir = args.package / "data"

    mapping = np.loadtxt(
        data_dir / "feature_order_mapping.csv", delimiter=",", skiprows=1,
        usecols=(0, 1), dtype=np.int64,
    )
    order = mapping[:, 1]
    mapping_is_permutation = bool(
        np.array_equal(mapping[:, 0], np.arange(60))
        and np.array_equal(np.sort(order), np.arange(60))
    )
    if not mapping_is_permutation:
        raise ValueError("feature_order_mapping.csv is not a 60-column permutation")

    inverse = np.empty(60, dtype=np.int64)
    inverse[order] = np.arange(60)
    original_pairs = pair_positions(np.arange(60))
    reordered_pairs = pair_positions(order)
    split_rows = []
    domain_checks = []
    roundtrip_checks = []
    positive_mi, trap_mi = [], []
    positive_label_mi, trap_label_mi, trap_agreement = [], [], []

    for seed in range(10):
        for split, expected_rows in (("train", 20000), ("test", 5000)):
            path = data_dir / f"dataset_seed{seed}_{split}.csv"
            values = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.int8)
            shape_ok = values.shape == (expected_rows, 61)
            domain_ok = bool(np.isin(values, (0, 1)).all())
            reordered = values[:, :60][:, order]
            reconstructed = np.column_stack((reordered[:, inverse], values[:, 60]))
            roundtrip_ok = bool(np.array_equal(reconstructed, values))
            domain_checks.append(domain_ok)
            roundtrip_checks.append(roundtrip_ok)
            local_positive_mi = [
                binary_mi(values[:, i], values[:, j]) for i, j in original_pairs["positive_pairs"]
            ]
            local_trap_mi = [
                binary_mi(values[:, i], values[:, j]) for i, j in original_pairs["trap_pairs"]
            ]
            local_positive_label_mi = [
                binary_mi(values[:, column], values[:, 60])
                for pair in original_pairs["positive_pairs"] for column in pair
            ]
            local_trap_label_mi = [
                binary_mi(values[:, column], values[:, 60])
                for pair in original_pairs["trap_pairs"] for column in pair
            ]
            local_trap_agreement = [
                float(np.mean(values[:, i] == values[:, j]))
                for i, j in original_pairs["trap_pairs"]
            ]
            positive_mi.extend(local_positive_mi)
            trap_mi.extend(local_trap_mi)
            positive_label_mi.extend(local_positive_label_mi)
            trap_label_mi.extend(local_trap_label_mi)
            trap_agreement.extend(local_trap_agreement)
            split_rows.append({
                "seed": seed,
                "split": split,
                "rows": int(values.shape[0]),
                "columns_including_label": int(values.shape[1]),
                "shape_ok": shape_ok,
                "binary_domain_ok": domain_ok,
                "reordering_roundtrip_ok": roundtrip_ok,
                "positive_label_rate": float(values[:, 60].mean()),
                "mean_positive_pair_marginal_mi_nats": float(np.mean(local_positive_mi)),
                "mean_trap_pair_marginal_mi_nats": float(np.mean(local_trap_mi)),
                "mean_trap_pair_agreement": float(np.mean(local_trap_agreement)),
            })

    with (data_dir / "dataset_manifest.json").open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    with (data_dir / "reordered_manifest.json").open(encoding="utf-8") as handle:
        reordered_manifest = json.load(handle)
    original_layout = load_layout(data_dir / "column_layout.csv")
    reordered_layout = load_layout(data_dir / "reordered_column_layout.csv")
    layout_rows_match = len(original_layout) == len(reordered_layout) == 60
    for position, row in enumerate(reordered_layout):
        source_index = int(order[position])
        source = original_layout[source_index]
        expected_paired = ""
        if source["paired_feature"]:
            expected_paired = str(int(inverse[int(source["paired_feature"])]))
        layout_rows_match = layout_rows_match and all([
            row["feature_index"] == str(position),
            row["source_feature_index"] == str(source_index),
            row["role"] == source["role"],
            row["pair_index"] == source["pair_index"],
            row["paired_feature"] == expected_paired,
        ])

    beta = 1.2
    bayes_accuracy = sum(
        comb(8, successes) / (2 ** 8)
        * (1.0 / (1.0 + np.exp(-abs(beta * (2 * successes - 8)))))
        for successes in range(9)
    )
    checks = {
        "all_expected_shapes": bool(all(row["shape_ok"] for row in split_rows)),
        "all_values_binary": bool(all(domain_checks)),
        "fixed_reordering_is_a_permutation": mapping_is_permutation,
        "all_reordered_views_roundtrip_to_original": bool(all(roundtrip_checks)),
        "reordered_manifest_matches_mapping": reordered_manifest["feature_order"] == order.tolist(),
        "generation_configs_match": reordered_manifest["generation_config"] == manifest["config"],
        "reordered_column_layout_matches_mapping": bool(layout_rows_match),
    }
    report = {
        "package": str(args.package.resolve()),
        "audit_scope": "10 seeds x train/test; all canonical rows plus deterministic reorder roundtrip",
        "checks": checks,
        "generation_config": manifest["config"],
        "bayes_accuracy_recomputed": float(bayes_accuracy),
        "original_allocation": original_pairs,
        "reordered_allocation": reordered_pairs,
        "feature_order": order.tolist(),
        "empirical_checks_across_all_seed_split_pair_instances": {
            "positive_pair_marginal_mi_nats": summarize(positive_mi),
            "trap_pair_marginal_mi_nats": summarize(trap_mi),
            "positive_feature_label_mi_nats": summarize(positive_label_mi),
            "trap_feature_label_mi_nats": summarize(trap_label_mi),
            "trap_pair_agreement": summarize(trap_agreement),
        },
        "split_summary": split_rows,
        "quality_findings": [] if all(checks.values()) else [
            {"severity": "high", "finding": "one or more canonical data checks failed"}
        ],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "data_audit.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    print(json.dumps({"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
