import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap


ROOT = Path(__file__).resolve().parent


def reindex_pairs(pairs, config):
    feature_order = config.get("feature_order")
    if feature_order is None:
        return {tuple(sorted((int(i), int(j)))) for i, j in pairs}
    inverse = np.empty(config["N"], dtype=np.int64)
    inverse[np.asarray(feature_order, dtype=np.int64)] = np.arange(config["N"])
    return {tuple(sorted((int(inverse[i]), int(inverse[j])))) for i, j in pairs}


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


def load_config(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)["config"]


def plot_pairs(config_path, title, output_stem):
    config = load_config(config_path)
    n_features = config["N"]
    truth = sorted(ground_truth_pairs(config))
    traps = sorted(marginal_trap_pairs(config))

    matrix = np.zeros((n_features, n_features), dtype=np.uint8)
    for i, j in truth:
        matrix[i, j] = matrix[j, i] = 1
    for i, j in traps:
        matrix[i, j] = matrix[j, i] = 2

    fig, ax = plt.subplots(figsize=(4.2, 4.2), constrained_layout=True)
    cmap = ListedColormap(["#f2f2f2", "#009E73", "#7B3294"])
    ax.imshow(matrix, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")

    ax.set_xticks(np.arange(0, n_features, 10))
    ax.set_yticks(np.arange(0, n_features, 10))
    ax.set_xlabel("Feature index")
    ax.set_ylabel("Feature index")
    ax.set_title(title)
    ax.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color="#009E73", label="Ground-truth G pairs"),
            plt.Rectangle((0, 0), 1, 1, color="#7B3294", label="Marginal-MI trap pairs"),
        ],
        frameon=True, loc="upper left", fontsize=8,
    )

    fig.savefig(ROOT / f"{output_stem}.png", bbox_inches="tight", dpi=600)
    plt.close(fig)


def main():
    plot_pairs(
        ROOT / "source" / "original_results.json",
        "Original feature order",
        "fig_true_G_vs_marginal_MI_pairs_original",
    )
    plot_pairs(
        ROOT / "source" / "reordered_results.json",
        "Reordered feature order",
        "fig_true_G_vs_marginal_MI_pairs_reordered",
    )


if __name__ == "__main__":
    main()
