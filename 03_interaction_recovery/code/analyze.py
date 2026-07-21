"""Analyze seed-wise GIU recovery and ranking stability for the reproduction.

This script consumes the per-seed ``matrices_seed*.npz`` files produced by
``run_no_main_effects.py`` for the original and reordered feature layouts.  It
reports the manuscript's strict-upper-triangle convention and two sensitivity
conventions (lower-triangle and the mean of both directed coordinates).
"""

from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score


def reindex_pairs(pairs, config):
    feature_order = config.get("feature_order")
    if feature_order is None:
        return {tuple(pair) for pair in pairs}
    inverse = np.empty(config["N"], dtype=np.int64)
    inverse[np.asarray(feature_order, dtype=np.int64)] = np.arange(config["N"])
    return {
        tuple(sorted((int(inverse[i]), int(inverse[j]))))
        for i, j in pairs
    }


def pair_sets(config):
    n_features = config["N"]
    positives = {
        (index, n_features - 1 - index)
        for index in range(config["K_int"])
    }
    trap_offset = config["K_int"] + config["K_add"]
    traps = {
        (trap_offset + 2 * index, trap_offset + 2 * index + 1)
        for index in range(config["K_spur"])
    }
    return reindex_pairs(positives, config), reindex_pairs(traps, config)


def conventions(matrix, rows, cols):
    upper = matrix[rows, cols]
    lower = matrix[cols, rows]
    return {
        "upper": upper,
        "lower": lower,
        "symmetric_mean": (upper + lower) / 2.0,
    }


def summarize(values):
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "ci95_half_width": (
            float(1.96 * values.std(ddof=1) / np.sqrt(len(values)))
            if len(values) > 1 else 0.0
        ),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def evaluate_vector(scores, all_pairs, positives, traps):
    labels = np.asarray([pair in positives for pair in all_pairs], dtype=np.uint8)
    positive_scores = np.asarray([scores[index] for index, pair in enumerate(all_pairs)
                                  if pair in positives])
    trap_scores = np.asarray([scores[index] for index, pair in enumerate(all_pairs)
                              if pair in traps])
    restricted_labels = np.r_[np.ones(len(positive_scores)), np.zeros(len(trap_scores))]
    restricted_scores = np.r_[positive_scores, trap_scores]
    ranked_indices = np.argsort(-scores, kind="stable")
    top_pairs = {all_pairs[index] for index in ranked_indices[:len(positives)]}
    rank_by_pair = {
        all_pairs[index]: rank + 1 for rank, index in enumerate(ranked_indices)
    }
    return {
        "average_precision": float(average_precision_score(labels, scores)),
        "target_vs_trap_auroc": float(roc_auc_score(restricted_labels, restricted_scores)),
        "mean_target_giu": float(positive_scores.mean()),
        "mean_trap_giu": float(trap_scores.mean()),
        "target_trap_mean_ratio": float(
            positive_scores.mean() / (trap_scores.mean() + 1e-15)
        ),
        "top8_true_positive": len(top_pairs & positives),
        "top8_pairs": [list(pair) for pair in sorted(top_pairs)],
        "target_ranks": {f"{pair[0]}-{pair[1]}": rank_by_pair[pair]
                         for pair in sorted(positives)},
    }


def pairwise_stability(score_vectors, top_sets):
    correlations = []
    jaccards = []
    for first, second in combinations(range(len(score_vectors)), 2):
        correlations.append(float(spearmanr(score_vectors[first], score_vectors[second]).statistic))
        union = top_sets[first] | top_sets[second]
        jaccards.append(len(top_sets[first] & top_sets[second]) / len(union))
    return {
        "pairwise_all_pair_spearman": summarize(correlations),
        "pairwise_top8_jaccard": summarize(jaccards),
        "pairwise_comparisons": len(correlations),
    }


def analyze_order(name, directory):
    with (directory / "results.json").open(encoding="utf-8") as handle:
        results = json.load(handle)
    config = results["config"]
    n_features = config["N"]
    rows, cols = np.triu_indices(n_features, k=1)
    all_pairs = list(zip(rows.tolist(), cols.tolist()))
    positives, traps = pair_sets(config)

    per_seed = []
    upper_vectors = []
    top_sets = []
    matrices = []
    accuracy_by_seed = {
        item["seed"]: item["test_accuracy"] for item in results["per_seed"]
    }
    for seed in sorted(accuracy_by_seed):
        matrix_path = directory / f"matrices_seed{seed}.npz"
        with np.load(matrix_path) as payload:
            matrix = payload["giu"]
        matrices.append(matrix)
        seed_metrics = {"order": name, "seed": seed,
                        "test_accuracy": float(accuracy_by_seed[seed])}
        score_by_convention = conventions(matrix, rows, cols)
        for convention, scores in score_by_convention.items():
            metrics = evaluate_vector(scores, all_pairs, positives, traps)
            for key, value in metrics.items():
                if key not in {"top8_pairs", "target_ranks"}:
                    seed_metrics[f"{convention}_{key}"] = value
        upper = score_by_convention["upper"]
        ranked = np.argsort(-upper, kind="stable")[:len(positives)]
        upper_vectors.append(upper)
        top_sets.append({all_pairs[index] for index in ranked})
        seed_metrics["upper_target_ranks"] = evaluate_vector(
            upper, all_pairs, positives, traps
        )["target_ranks"]
        per_seed.append(seed_metrics)

    aggregate_matrix = np.mean(matrices, axis=0)
    aggregate = {
        convention: evaluate_vector(scores, all_pairs, positives, traps)
        for convention, scores in conventions(aggregate_matrix, rows, cols).items()
    }
    summaries = {}
    scalar_suffixes = [
        "average_precision", "target_vs_trap_auroc", "mean_target_giu",
        "mean_trap_giu", "target_trap_mean_ratio", "top8_true_positive",
    ]
    for convention in ("upper", "lower", "symmetric_mean"):
        summaries[convention] = {
            suffix: summarize([row[f"{convention}_{suffix}"] for row in per_seed])
            for suffix in scalar_suffixes
        }
    stability = pairwise_stability(upper_vectors, top_sets)
    return {
        "name": name,
        "directory": str(directory.resolve()),
        "config": config,
        "positive_pairs": [list(pair) for pair in sorted(positives)],
        "trap_pairs": [list(pair) for pair in sorted(traps)],
        "per_seed": per_seed,
        "seed_summary": summaries,
        "aggregate_mean_matrix": aggregate,
        "stability_upper_convention": stability,
    }


def write_seed_csv(path, analyses):
    rows = []
    for analysis in analyses:
        for item in analysis["per_seed"]:
            rows.append({key: value for key, value in item.items()
                         if key != "upper_target_ranks"})
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_target_rank_csv(path, analyses):
    rows = []
    for analysis in analyses:
        for item in analysis["per_seed"]:
            for pair, rank in item["upper_target_ranks"].items():
                rows.append({"order": analysis["name"], "seed": item["seed"],
                             "target_pair": pair, "rank": rank})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze_saved_mean(package, name):
    reference = package / "results" / "manuscript_reference"
    with (reference / f"{name}_results.json").open(encoding="utf-8") as handle:
        config = json.load(handle)["config"]
    matrix = np.loadtxt(reference / f"{name}_mean_GIU.csv", delimiter=",")
    rows, cols = np.triu_indices(config["N"], k=1)
    all_pairs = list(zip(rows.tolist(), cols.tolist()))
    positives, traps = pair_sets(config)
    return {
        "config": config,
        "positive_pairs": [list(pair) for pair in sorted(positives)],
        "trap_pairs": [list(pair) for pair in sorted(traps)],
        "metrics": {
            convention: evaluate_vector(scores, all_pairs, positives, traps)
            for convention, scores in conventions(matrix, rows, cols).items()
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--reordered", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--saved-package", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    analyses = [
        analyze_order("generation_order", args.original),
        analyze_order("fixed_reordered_layout", args.reordered),
    ]
    with (args.out / "analysis_summary.json").open("w", encoding="utf-8") as handle:
        json.dump({"orders": analyses}, handle, indent=2)
    write_seed_csv(args.out / "seed_metrics.csv", analyses)
    write_target_rank_csv(args.out / "target_pair_ranks.csv", analyses)
    saved_means = None
    if args.saved_package is not None:
        saved_means = {
            name: analyze_saved_mean(args.saved_package, name)
            for name in ("original", "reordered")
        }
        with (args.out / "source_mean_metrics.json").open("w", encoding="utf-8") as handle:
            json.dump(saved_means, handle, indent=2)
    print(json.dumps({
        analysis["name"]: {
            "seed_upper_ap": analysis["seed_summary"]["upper"]["average_precision"],
            "aggregate_upper": analysis["aggregate_mean_matrix"]["upper"],
            "stability": analysis["stability_upper_convention"],
        }
        for analysis in analyses
    }, indent=2))


if __name__ == "__main__":
    main()
