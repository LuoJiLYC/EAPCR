"""Compute feature-pair precision and recall from two interaction matrices.

Feature pairs are treated as unordered: matrix entries (i, j) and (j, i)
represent one pair. The diagonal is excluded. By default, the predicted pairs
are the nonzero entries of the binary EAPCR GIU matrix, and the true pairs are
the eight largest entries of the ground-truth interaction-gain matrix.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


DEFAULT_RESULTS = Path(__file__).resolve().parent / "results" / "standalone_heatmaps"


def load_square_matrix(path):
    matrix = np.loadtxt(path, delimiter=",")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Expected a square matrix, got {matrix.shape}: {path}")
    return matrix


def nonzero_upper_pairs(matrix, threshold=0.5):
    """Extract unordered predicted pairs from a binary or thresholded matrix."""
    row, col = np.where(np.triu(matrix, k=1) > threshold)
    return {(int(i), int(j)) for i, j in zip(row, col)}


def top_k_upper_pairs(matrix, k):
    """Extract the k highest-scoring unordered off-diagonal pairs."""
    row, col = np.triu_indices_from(matrix, k=1)
    if k < 1 or k > len(row):
        raise ValueError(f"truth-top-k must be between 1 and {len(row)}, got {k}")
    scores = matrix[row, col]
    selected = np.argsort(-scores, kind="stable")[:k]
    return {(int(row[index]), int(col[index])) for index in selected}


def evaluate_pairs(predicted, truth):
    true_positive = predicted & truth
    false_positive = predicted - truth
    false_negative = truth - predicted
    precision = len(true_positive) / len(predicted) if predicted else 0.0
    recall = len(true_positive) / len(truth) if truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "true_positives": len(true_positive),
        "false_positives": len(false_positive),
        "false_negatives": len(false_negative),
        "predicted_pairs": len(predicted),
        "true_pairs": len(truth),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }, true_positive, false_positive, false_negative


def write_pair_details(path, predicted, truth):
    all_pairs = sorted(predicted | truth)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["feature_i", "feature_j", "predicted", "ground_truth", "class"]
        )
        writer.writeheader()
        for i, j in all_pairs:
            is_predicted = (i, j) in predicted
            is_truth = (i, j) in truth
            pair_class = "TP" if is_predicted and is_truth else "FP" if is_predicted else "FN"
            writer.writerow({
                "feature_i": i,
                "feature_j": j,
                "predicted": int(is_predicted),
                "ground_truth": int(is_truth),
                "class": pair_class,
            })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predicted-matrix",
        type=Path,
        default=DEFAULT_RESULTS / "eapcr_GIU_full_binary_top8.csv",
        help="Symmetric binary EAPCR feature-pair matrix.",
    )
    parser.add_argument(
        "--truth-matrix",
        type=Path,
        default=DEFAULT_RESULTS / "ground_truth_gain_G.csv",
        help="Symmetric ground-truth interaction-gain matrix.",
    )
    parser.add_argument("--prediction-threshold", type=float, default=0.5)
    parser.add_argument("--truth-top-k", type=int, default=8)
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_RESULTS,
        help="Directory for pair_precision_recall.json and pair_classification.csv.",
    )
    args = parser.parse_args()

    predicted_matrix = load_square_matrix(args.predicted_matrix)
    truth_matrix = load_square_matrix(args.truth_matrix)
    if predicted_matrix.shape != truth_matrix.shape:
        raise ValueError(
            f"Matrix shapes differ: {predicted_matrix.shape} vs {truth_matrix.shape}"
        )

    predicted = nonzero_upper_pairs(predicted_matrix, args.prediction_threshold)
    truth = top_k_upper_pairs(truth_matrix, args.truth_top_k)
    metrics, true_positive, false_positive, false_negative = evaluate_pairs(predicted, truth)
    result = {
        **metrics,
        "pair_convention": "unordered off-diagonal pairs from the strict upper triangle",
        "prediction_rule": f"matrix value > {args.prediction_threshold}",
        "truth_rule": f"top-{args.truth_top_k} interaction-gain values",
        "predicted_matrix": str(args.predicted_matrix.resolve()),
        "truth_matrix": str(args.truth_matrix.resolve()),
        "matched_pairs": [list(pair) for pair in sorted(true_positive)],
        "false_positive_pairs": [list(pair) for pair in sorted(false_positive)],
        "missed_pairs": [list(pair) for pair in sorted(false_negative)],
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "pair_precision_recall.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    write_pair_details(args.output_dir / "pair_classification.csv", predicted, truth)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
