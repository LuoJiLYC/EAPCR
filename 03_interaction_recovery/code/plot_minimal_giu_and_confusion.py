import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"


def save_png(fig, name):
    fig.savefig(ROOT / name, bbox_inches="tight", dpi=600)
    plt.close(fig)


def load_best(summary_path):
    with summary_path.open(encoding="utf-8") as handle:
        return json.load(handle)["best_f1"]


def selected_pairs(matrix_path, best):
    matrix = np.loadtxt(matrix_path, delimiter=",")
    row, col = np.triu_indices_from(matrix, k=1)
    scores = matrix[row, col]
    order = np.argsort(-scores, kind="stable")
    pairs = [(int(row[index]), int(col[index])) for index in order[:best["predicted_pairs"]]]
    binary = np.zeros_like(matrix, dtype=np.uint8)
    for i, j in pairs:
        binary[i, j] = binary[j, i] = 1
    return binary


def plot_giu_binary(binary, title, out_name):
    fig, ax = plt.subplots(figsize=(3.6, 3.6), constrained_layout=True)
    cmap = ListedColormap(["#f2f2f2", "#2166ac"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5], cmap.N)
    ax.imshow(binary, cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_xlabel("Feature index")
    ax.set_ylabel("Feature index")
    ax.set_xticks(np.arange(0, binary.shape[0], 10))
    ax.set_yticks(np.arange(0, binary.shape[0], 10))
    save_png(fig, out_name)


def plot_confusion(best, title, out_name):
    confusion = np.array([
        [best["true_negative"], best["false_positive"]],
        [best["false_negative"], best["true_positive"]],
    ])
    fig, ax = plt.subplots(figsize=(3.4, 3.1), constrained_layout=True)
    image = ax.imshow(confusion, cmap="Blues", interpolation="nearest")
    ax.set_xticks([0, 1], labels=["Negative", "Positive"])
    ax.set_yticks([0, 1], labels=["Negative", "Positive"])
    ax.tick_params(axis="y", labelrotation=90)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    labels = (("TN", "FP"), ("FN", "TP"))
    for row in range(2):
        for col in range(2):
            ax.text(
                col, row, f"{labels[row][col]}\n{confusion[row, col]}",
                ha="center", va="center",
                color="white" if confusion[row, col] > confusion.max() / 2 else "black",
                fontsize=10,
            )
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    save_png(fig, out_name)


def render(prefix, label):
    best = load_best(SOURCE / f"{prefix}_threshold_sweep_summary.json")
    binary = selected_pairs(SOURCE / f"{prefix}_mean_GIU.csv", best)
    plot_giu_binary(binary, label, f"fig_eapcr_giu_binary_{prefix}.png")
    plot_confusion(
        best,
        label,
        f"fig_eapcr_confusion_{prefix}.png",
    )


def main():
    render("original", "Original order")
    render("reordered", "Reordered order")


if __name__ == "__main__":
    main()
