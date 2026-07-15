"""Merge no-main-effect EAPCR shards and create final metrics and figures."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np

from run_no_main_effects import binary_pair_matrix, confusion_metrics, top_k_pairs


def save_figure(fig, output_dir, stem):
    for suffix, options in (
        ("png", {"dpi": 600}),
        ("pdf", {}),
        ("svg", {}),
        ("tiff", {"dpi": 600}),
    ):
        fig.savefig(output_dir / f"{stem}.{suffix}", bbox_inches="tight", **options)
    plt.close(fig)


def draw_truth_figure(gain, marginal_mi, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.15), constrained_layout=True)
    panels = [
        (gain, "Ground-truth interaction gain G", 0.0, float(gain.max())),
        (marginal_mi, "Ground-truth marginal MI", 0.0, float(marginal_mi.max())),
    ]
    for axis, (matrix, title, lower, upper) in zip(axes, panels):
        image = axis.imshow(matrix, cmap="viridis", vmin=lower, vmax=upper, interpolation="nearest")
        axis.set_title(title)
        axis.set_xlabel("Feature index")
        axis.set_ylabel("Feature index")
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    save_figure(fig, output_dir, "fig_truth_G_and_marginal_MI")


def draw_binary_figure(binary_giu, metrics, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.15), constrained_layout=True)
    binary_cmap = ListedColormap(["#f2f2f2", "#2166ac"])
    binary_norm = BoundaryNorm([-0.5, 0.5, 1.5], binary_cmap.N)
    image = axes[0].imshow(
        binary_giu, cmap=binary_cmap, norm=binary_norm, interpolation="nearest"
    )
    axes[0].set_title("EAPCR mean GIU, top-8 pairs")
    axes[0].set_xlabel("Feature index")
    axes[0].set_ylabel("Feature index")
    colorbar = fig.colorbar(image, ax=axes[0], fraction=0.046, pad=0.04, ticks=[0, 1])
    colorbar.ax.set_yticklabels(["0", "1"])

    confusion = np.array([
        [metrics["true_negative"], metrics["false_positive"]],
        [metrics["false_negative"], metrics["true_positive"]],
    ])
    confusion_image = axes[1].imshow(confusion, cmap="Blues", interpolation="nearest")
    axes[1].set_title("Feature-pair confusion matrix")
    axes[1].set_xticks([0, 1], labels=["Negative", "Positive"])
    axes[1].set_yticks([0, 1], labels=["Negative", "Positive"])
    axes[1].set_xlabel("Predicted class")
    axes[1].set_ylabel("Actual class")
    for row in range(2):
        for col in range(2):
            label = (("TN", "FP"), ("FN", "TP"))[row][col]
            axes[1].text(
                col, row, f"{label}\n{confusion[row, col]}", ha="center", va="center",
                color="white" if confusion[row, col] > confusion.max() / 2 else "black",
            )
    fig.colorbar(confusion_image, ax=axes[1], fraction=0.046, pad=0.04)
    save_figure(fig, output_dir, "fig_binary_GIU_and_confusion_matrix")


def mean_ci(values):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    half_width = float(1.96 * values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0
    return {"mean": mean, "ci95_half_width": half_width}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    payloads = []
    for directory in args.inputs:
        with (directory / "results.json").open(encoding="utf-8") as handle:
            payloads.append(json.load(handle))
    config = payloads[0]["config"]
    for payload in payloads[1:]:
        if payload["config"] != config:
            raise ValueError("Shard configurations differ")
    per_seed = sorted(
        [result for payload in payloads for result in payload["per_seed"]],
        key=lambda result: result["seed"],
    )
    if len({result["seed"] for result in per_seed}) != len(per_seed):
        raise ValueError("Duplicate seed results")

    matrices = []
    for result in per_seed:
        seed = result["seed"]
        source = next(directory / f"matrices_seed{seed}.npz" for directory in args.inputs
                      if (directory / f"matrices_seed{seed}.npz").exists())
        matrices.append(np.load(source))
    mean_giu = np.mean([item["giu"] for item in matrices], axis=0)
    mean_gain = np.mean([item["ground_truth_gain_G"] for item in matrices], axis=0)
    mean_marginal_mi = np.mean([item["ground_truth_marginal_MI"] for item in matrices], axis=0)

    predicted = top_k_pairs(mean_giu, config["top_k"])
    truth = {(index, config["N"] - 1 - index) for index in range(config["K_int"])}
    feature_order = config.get("feature_order")
    if feature_order is not None:
        inverse = np.empty(config["N"], dtype=np.int64)
        inverse[np.asarray(feature_order, dtype=np.int64)] = np.arange(config["N"])
        truth = {tuple(sorted((int(inverse[i]), int(inverse[j])))) for i, j in truth}
    metrics = confusion_metrics(predicted, truth, config["N"])
    metrics.update({
        "evaluation": "top-8 pairs from GIU averaged across all seeds",
        "predicted_pairs": [list(pair) for pair in sorted(predicted)],
        "matched_pairs": [list(pair) for pair in sorted(predicted & truth)],
        "false_positive_pairs": [list(pair) for pair in sorted(predicted - truth)],
        "missed_pairs": [list(pair) for pair in sorted(truth - predicted)],
    })
    binary_giu = binary_pair_matrix(config["N"], predicted)

    aggregate = {
        "seeds": [result["seed"] for result in per_seed],
        "test_accuracy": mean_ci([result["test_accuracy"] for result in per_seed]),
        "precision": mean_ci([result["precision"] for result in per_seed]),
        "recall": mean_ci([result["recall"] for result in per_seed]),
        "f1": mean_ci([result["f1"] for result in per_seed]),
        "mean_giu_top8_confusion": metrics,
    }
    with (args.out / "results.json").open("w", encoding="utf-8") as handle:
        json.dump({"config": config, "aggregate": aggregate, "per_seed": per_seed}, handle, indent=2)
    with (args.out / "metrics_per_seed.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "seed", "test_accuracy", "total_unordered_pairs", "true_positive",
            "false_positive", "false_negative", "true_negative", "precision", "recall", "f1",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(per_seed)
    with (args.out / "pair_classification.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["feature_i", "feature_j", "predicted", "ground_truth", "class"]
        )
        writer.writeheader()
        all_pairs = ((i, j) for i in range(config["N"]) for j in range(i + 1, config["N"]))
        for pair in all_pairs:
            is_predicted, is_truth = pair in predicted, pair in truth
            if is_predicted and is_truth:
                pair_class = "TP"
            elif is_predicted:
                pair_class = "FP"
            elif is_truth:
                pair_class = "FN"
            else:
                pair_class = "TN"
            writer.writerow({
                "feature_i": pair[0], "feature_j": pair[1],
                "predicted": int(is_predicted), "ground_truth": int(is_truth), "class": pair_class,
            })

    np.savetxt(args.out / "mean_GIU.csv", mean_giu, delimiter=",")
    np.savetxt(args.out / "binary_GIU_top8.csv", binary_giu, delimiter=",", fmt="%d")
    np.savetxt(args.out / "mean_ground_truth_G.csv", mean_gain, delimiter=",")
    np.savetxt(args.out / "mean_marginal_MI.csv", mean_marginal_mi, delimiter=",")
    if feature_order is not None:
        inverse = np.empty(config["N"], dtype=np.int64)
        inverse[np.asarray(feature_order, dtype=np.int64)] = np.arange(config["N"])
        with (args.out / "feature_order_mapping.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["new_feature_index", "original_feature_index"]
            )
            writer.writeheader()
            for new_index, original_index in enumerate(feature_order):
                writer.writerow({
                    "new_feature_index": new_index,
                    "original_feature_index": original_index,
                })
    np.savez_compressed(
        args.out / "source_matrices.npz", mean_giu=mean_giu, binary_giu_top8=binary_giu,
        mean_ground_truth_G=mean_gain, mean_marginal_MI=mean_marginal_mi,
    )
    draw_truth_figure(mean_gain, mean_marginal_mi, args.out)
    draw_binary_figure(binary_giu, metrics, args.out)

    report = f"""# EAPCR experiment without individual main effects

The additive main-effect features were removed (`K_add=0`). The experiment retained
60 binary features, eight positive XOR pairs, eight marginally correlated trap pairs,
and the full EAPCR model. No model variant was trained.

There are {metrics['total_unordered_pairs']} unordered off-diagonal feature pairs. The
mean GIU matrix across {len(per_seed)} seeds was binarized by selecting its top eight pairs.
The resulting confusion counts were TP={metrics['true_positive']},
FP={metrics['false_positive']}, FN={metrics['false_negative']}, and
TN={metrics['true_negative']}. Precision was {metrics['precision']:.4f}, recall was
{metrics['recall']:.4f}, and F1 was {metrics['f1']:.4f}.

Across seeds, test accuracy was {aggregate['test_accuracy']['mean']:.4f} +/-
{aggregate['test_accuracy']['ci95_half_width']:.4f} (95% CI half-width). Per-seed
precision was {aggregate['precision']['mean']:.4f} +/-
{aggregate['precision']['ci95_half_width']:.4f}, and per-seed recall was
{aggregate['recall']['mean']:.4f} +/- {aggregate['recall']['ci95_half_width']:.4f}.
"""
    (args.out / "REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
