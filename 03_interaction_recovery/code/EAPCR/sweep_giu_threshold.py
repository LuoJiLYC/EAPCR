"""Sweep mean-GIU binary thresholds and plot the best-F1 pair mask."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
import numpy as np
from sklearn.metrics import auc, average_precision_score, precision_recall_curve


def reindex_pairs(pairs, config):
    feature_order = config.get("feature_order")
    if feature_order is not None:
        inverse = np.empty(config["N"], dtype=np.int64)
        inverse[np.asarray(feature_order, dtype=np.int64)] = np.arange(config["N"])
        pairs = {tuple(sorted((int(inverse[i]), int(inverse[j])))) for i, j in pairs}
    return pairs


def ground_truth_pairs(config):
    pairs = {(index, config["N"] - 1 - index) for index in range(config["K_int"])}
    return reindex_pairs(pairs, config)


def marginal_trap_pairs(config):
    offset = config["K_int"] + config["K_add"]
    pairs = {
        (offset + 2 * index, offset + 2 * index + 1)
        for index in range(config["K_spur"])
    }
    return reindex_pairs(pairs, config)


def metrics_at_k(ranked_pairs, ranked_scores, truth, k, total_pairs):
    predicted = set(ranked_pairs[:k])
    true_positive = len(predicted & truth)
    false_positive = k - true_positive
    false_negative = len(truth) - true_positive
    true_negative = total_pairs - true_positive - false_positive - false_negative
    precision = true_positive / k
    recall = true_positive / len(truth)
    f1 = 2 * precision * recall / (precision + recall) if true_positive else 0.0
    return {
        "predicted_pairs": k,
        "threshold": float(ranked_scores[k - 1]),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def save_all(fig, output_dir, stem):
    for suffix, options in (
        ("png", {"dpi": 600}), ("pdf", {}), ("svg", {}), ("tiff", {"dpi": 600}),
    ):
        fig.savefig(output_dir / f"{stem}.{suffix}", bbox_inches="tight", **options)
    plt.close(fig)


def symmetric_coordinates(pairs):
    x, y = [], []
    for i, j in sorted(pairs):
        x.extend([j, i])
        y.extend([i, j])
    return x, y


def overlay_pair_markers(ax, truth, marginal_traps, truth_size=42, trap_size=34):
    for pairs, options in (
        (truth, {
            "marker": "o", "facecolors": "none", "edgecolors": "#009E73",
            "s": truth_size, "linewidths": 1.2, "alpha": 0.95,
        }),
        (marginal_traps, {
            "marker": "D", "facecolors": "none", "edgecolors": "#7B3294",
            "s": trap_size, "linewidths": 1.1, "alpha": 0.95,
        }),
    ):
        x, y = symmetric_coordinates(pairs)
        ax.scatter(x, y, **options)


def draw_binary_zoomed_pairs(n_features, predicted, truth, marginal_traps, metrics, output_dir):
    binary = np.zeros((n_features, n_features), dtype=np.uint8)
    for i, j in predicted:
        binary[i, j] = binary[j, i] = 1

    fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.7), constrained_layout=True)
    cmap = ListedColormap(["#f2f2f2", "#2166ac"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5], cmap.N)

    panels = [
        ("Global", None),
        ("G cluster, lower left", (-0.5, 10.5, n_features - 10.5, n_features - 0.5)),
        ("G cluster, upper right", (n_features - 10.5, n_features - 0.5, -0.5, 10.5)),
        ("Marginal-MI trap", (6.5, 25.5, 6.5, 25.5)),
    ]
    for ax, (title, limits) in zip(axes, panels):
        ax.imshow(binary, cmap=cmap, norm=norm, interpolation="nearest")
        overlay_pair_markers(ax, truth, marginal_traps)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("Feature index", fontsize=8)
        ax.set_ylabel("Feature index", fontsize=8)
        ax.tick_params(labelsize=7)
        if limits is not None:
            x0, x1, y0, y1 = limits
            ax.set_xlim(x0, x1)
            ax.set_ylim(y1, y0)

    axes[0].legend(
        handles=[
            Line2D([0], [0], marker="s", color="#2166ac", markeredgecolor="#2166ac",
                   markerfacecolor="#2166ac", linestyle="none", markersize=5.5,
                   label="Selected GIU pair"),
            Line2D([0], [0], marker="o", color="none", markeredgecolor="#009E73",
                   markerfacecolor="none", markersize=5.5, label="Ground-truth G pair"),
            Line2D([0], [0], marker="D", color="none", markeredgecolor="#7B3294",
                   markerfacecolor="none", markersize=5.0, label="Marginal-MI trap pair"),
        ],
        loc="upper left", frameon=True, fontsize=6,
    )
    fig.suptitle(
        f"EAPCR mean GIU binary pairs, threshold >= {metrics['threshold']:.6f}; "
        f"P={metrics['precision']:.3f}, R={metrics['recall']:.3f}, F1={metrics['f1']:.3f}",
        fontsize=10,
    )
    save_all(fig, output_dir, "fig_binary_GIU_best_F1_zoomed_pairs")


def draw_binary_and_confusion(n_features, predicted, truth, marginal_traps, metrics, output_dir):
    binary = np.zeros((n_features, n_features), dtype=np.uint8)
    for i, j in predicted:
        binary[i, j] = binary[j, i] = 1

    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.15), constrained_layout=True)
    cmap = ListedColormap(["#f2f2f2", "#2166ac"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5], cmap.N)
    image = axes[0].imshow(binary, cmap=cmap, norm=norm, interpolation="nearest")
    axes[0].set_title(
        f"EAPCR mean GIU, threshold >= {metrics['threshold']:.6f}\n"
        f"{metrics['predicted_pairs']} predicted pairs"
    )
    axes[0].set_xlabel("Feature index")
    axes[0].set_ylabel("Feature index")
    colorbar = fig.colorbar(image, ax=axes[0], fraction=0.046, pad=0.04, ticks=[0, 1])
    colorbar.ax.set_yticklabels(["0", "1"])

    for pairs, options in (
        (truth, {
            "marker": "o", "facecolors": "none", "edgecolors": "#009E73",
            "s": 58, "linewidths": 1.6,
        }),
        (marginal_traps, {
            "marker": "D", "facecolors": "none", "edgecolors": "#7B3294",
            "s": 48, "linewidths": 1.4,
        }),
    ):
        x, y = symmetric_coordinates(pairs)
        axes[0].scatter(x, y, **options)
    axes[0].legend(
        handles=[
            Line2D([0], [0], marker="s", color="#2166ac", markeredgecolor="#2166ac",
                   markerfacecolor="#2166ac", linestyle="none", markersize=5.5,
                   label="Selected GIU pair"),
            Line2D([0], [0], marker="o", color="none", markeredgecolor="#009E73",
                   markerfacecolor="none", markersize=6, label="Ground-truth G pair"),
            Line2D([0], [0], marker="D", color="none", markeredgecolor="#7B3294",
                   markerfacecolor="none", markersize=5.5, label="Marginal-MI trap pair"),
        ],
        loc="upper left", frameon=True, fontsize=6,
    )

    confusion = np.array([
        [metrics["true_negative"], metrics["false_positive"]],
        [metrics["false_negative"], metrics["true_positive"]],
    ])
    confusion_image = axes[1].imshow(confusion, cmap="Blues", interpolation="nearest")
    axes[1].set_title(
        f"Feature-pair confusion matrix\n"
        f"P={metrics['precision']:.3f}, R={metrics['recall']:.3f}, F1={metrics['f1']:.3f}"
    )
    axes[1].set_xticks([0, 1], labels=["Negative", "Positive"])
    axes[1].set_yticks([0, 1], labels=["Negative", "Positive"])
    axes[1].set_xlabel("Predicted class")
    axes[1].set_ylabel("Actual class")
    labels = (("TN", "FP"), ("FN", "TP"))
    for row in range(2):
        for col in range(2):
            axes[1].text(
                col, row, f"{labels[row][col]}\n{confusion[row, col]}",
                ha="center", va="center",
                color="white" if confusion[row, col] > confusion.max() / 2 else "black",
            )
    fig.colorbar(confusion_image, ax=axes[1], fraction=0.046, pad=0.04)
    save_all(fig, output_dir, "fig_binary_GIU_best_F1_and_confusion_matrix")
    np.savetxt(output_dir / "binary_GIU_best_F1.csv", binary, delimiter=",", fmt="%d")


def draw_sweep(rows, current_k, best_k, output_dir):
    shown = rows[: min(150, len(rows))]
    k = [row["predicted_pairs"] for row in shown]
    fig, ax = plt.subplots(figsize=(5.2, 3.2), constrained_layout=True)
    ax.plot(k, [row["precision"] for row in shown], label="Precision")
    ax.plot(k, [row["recall"] for row in shown], label="Recall")
    ax.plot(k, [row["f1"] for row in shown], label="F1")
    ax.axvline(current_k, color="#777777", linestyle="--", label=f"Current top-{current_k}")
    ax.axvline(best_k, color="#c0392b", linestyle=":", label=f"Best F1 top-{best_k}")
    ax.set_xlabel("Number of predicted feature pairs")
    ax.set_ylabel("Metric")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False)
    save_all(fig, output_dir, "fig_GIU_threshold_sweep")


def draw_pr_curve(labels, scores, current, best, output_dir):
    precision, recall, _ = precision_recall_curve(labels, scores)
    average_precision = average_precision_score(labels, scores)
    trapezoid_auc = auc(recall, precision)
    prevalence = float(labels.mean())
    fig, ax = plt.subplots(figsize=(4.1, 3.3), constrained_layout=True)
    ax.step(recall, precision, where="post", color="#2166ac", linewidth=1.5,
            label=f"PR curve (AP={average_precision:.3f})")
    ax.axhline(prevalence, color="#777777", linestyle="--", linewidth=1,
               label=f"Random baseline={prevalence:.4f}")
    ax.scatter(current["recall"], current["precision"], marker="s", color="#555555",
               s=35, label=f"Current top-{current['predicted_pairs']}")
    ax.scatter(best["recall"], best["precision"], marker="o", color="#c0392b",
               s=40, label=f"Best F1 top-{best['predicted_pairs']}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Precision-recall curve\nAP={average_precision:.4f}; trapezoidal AUC={trapezoid_auc:.4f}")
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    save_all(fig, output_dir, "fig_precision_recall_curve")
    return average_precision, trapezoid_auc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--results-json", type=Path, required=True)
    parser.add_argument("--current-k", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    matrix = np.loadtxt(args.matrix, delimiter=",")
    with args.results_json.open(encoding="utf-8") as handle:
        config = json.load(handle)["config"]
    truth = ground_truth_pairs(config)
    marginal_traps = marginal_trap_pairs(config)
    row, col = np.triu_indices_from(matrix, k=1)
    scores = matrix[row, col]
    order = np.argsort(-scores, kind="stable")
    ranked_pairs = [(int(row[index]), int(col[index])) for index in order]
    ranked_scores = scores[order]
    labels = np.array([
        (int(i), int(j)) in truth for i, j in zip(row, col)
    ], dtype=np.uint8)
    sweep = [
        metrics_at_k(ranked_pairs, ranked_scores, truth, k, len(ranked_pairs))
        for k in range(1, len(ranked_pairs) + 1)
    ]
    best = max(sweep, key=lambda item: (item["f1"], -item["predicted_pairs"]))
    current = sweep[args.current_k - 1]
    best_pairs = set(ranked_pairs[:best["predicted_pairs"]])

    with (args.out / "threshold_sweep.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sweep[0]))
        writer.writeheader()
        writer.writerows(sweep)
    true_pair_ranks = [
        {"rank": rank, "pair": list(pair), "giu": float(matrix[pair])}
        for rank, pair in enumerate(ranked_pairs, start=1) if pair in truth
    ]
    average_precision, trapezoid_auc = draw_pr_curve(
        labels, scores, current, best, args.out
    )
    summary = {
        "selection_note": "Exploratory threshold selected against known synthetic truth",
        "positive_pairs": len(truth),
        "all_unordered_pairs": len(ranked_pairs),
        "positive_prevalence": len(truth) / len(ranked_pairs),
        "average_precision": float(average_precision),
        "trapezoidal_pr_auc": float(trapezoid_auc),
        "current_top_k": current,
        "best_f1": best,
        "true_pair_ranks": true_pair_ranks,
    }
    with (args.out / "threshold_sweep_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    draw_binary_and_confusion(
        matrix.shape[0], best_pairs, truth, marginal_traps, best, args.out
    )
    draw_binary_zoomed_pairs(
        matrix.shape[0], best_pairs, truth, marginal_traps, best, args.out
    )
    draw_sweep(sweep, args.current_k, best["predicted_pairs"], args.out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
