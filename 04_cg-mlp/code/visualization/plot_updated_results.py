"""Rebuild the CG-MLP learning-curve and heatmap figures.

The historical Random CG-MLP row is replaced by the completed updated random
control. Its parameter-matching protocol is documented separately. All other methods are read from the original consolidated
results table. The script exports editable SVG/PDF plus PNG/TIFF previews and
writes the exact aggregated source data used for plotting.
"""

from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


# Mandatory publication/export settings: keep SVG text editable.
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"

SCRIPT_DIR = Path(__file__).resolve().parent
EXPERIMENT_DIR = SCRIPT_DIR.parent.parent
TABLE_DIR = EXPERIMENT_DIR / "results" / "tables"
FIGURE_DIR = EXPERIMENT_DIR / "results" / "figures"

ORIGINAL_RESULTS = TABLE_DIR / "original_results.csv"
CAPACITY_RANDOM_RESULTS = TABLE_DIR / "capacity_matched_random_runs.csv"
OUT_SUMMARY = TABLE_DIR / "updated_accuracy_summary.csv"
OUT_CAPTION = FIGURE_DIR / "figure_caption.txt"

TRAIN_SIZES = [500, 1000, 2000, 4000, 7000, 10000]
METHOD_ORDER = [
    "eapcr",
    "covariance_cgmlp",
    "distance_cgmlp",
    "kendall_cgmlp",
    "mutual_info_cgmlp",
    "pearson_cgmlp",
    "spearman_cgmlp",
    "capacity_random_cgmlp",
    "mlp",
    "vgg16",
]
CGMLP_METHODS = [
    "covariance_cgmlp",
    "distance_cgmlp",
    "kendall_cgmlp",
    "mutual_info_cgmlp",
    "pearson_cgmlp",
    "spearman_cgmlp",
]
METHOD_LABELS = {
    "eapcr": "EAPCR",
    "covariance_cgmlp": "Covariance CG-MLP",
    "distance_cgmlp": "Distance CG-MLP",
    "kendall_cgmlp": "Kendall CG-MLP",
    "mutual_info_cgmlp": "Mutual information CG-MLP",
    "pearson_cgmlp": "Pearson CG-MLP",
    "spearman_cgmlp": "Spearman CG-MLP",
    "capacity_random_cgmlp": "Random CG-MLP",
    "mlp": "MLP",
    "vgg16": "VGG16",
}
HEATMAP_LABELS = {
    **METHOD_LABELS,
    "mutual_info_cgmlp": "Mutual information\nCG-MLP",
    "capacity_random_cgmlp": "Random CG-MLP",
}

INK = "#202124"
GRID = "#D9DDE5"
EAPCR = "#2E5B9A"
CGMLP = "#8A3A6F"
RANDOM_CGMLP = "#5B7F63"
MLP = "#707782"
VGG = "#C5793A"
HEATMAP_LOW = "#F4F5F7"
HEATMAP_HIGH = "#2E5B9A"


def set_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "font.size": 7,
            "axes.linewidth": 0.8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def read_results() -> dict[tuple[str, int], list[float]]:
    grouped: dict[tuple[str, int], list[float]] = defaultdict(list)
    with ORIGINAL_RESULTS.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            method = row["model_type"].strip()
            value = row.get("last10_mean_acc", "").strip()
            if value and method != "random_cgmlp":
                grouped[(method, int(row["train_size"]))].append(float(value))

    with CAPACITY_RANDOM_RESULTS.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            grouped[("capacity_random_cgmlp", int(row["train_size"]))].append(
                float(row["last10_mean_acc"])
            )
    return grouped


def validate_source(grouped: dict[tuple[str, int], list[float]]) -> None:
    missing = []
    wrong_n = []
    for method in METHOD_ORDER:
        for train_size in TRAIN_SIZES:
            values = grouped.get((method, train_size))
            if not values:
                missing.append((method, train_size))
            elif len(values) != 10:
                wrong_n.append((method, train_size, len(values)))
    if missing or wrong_n:
        raise ValueError(f"Incomplete plotting source: missing={missing}, wrong_n={wrong_n}")


def mean_std(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values)


def cgmlp_family_values(
    grouped: dict[tuple[str, int], list[float]], train_size: int
) -> list[float]:
    return [
        value
        for method in CGMLP_METHODS
        for value in grouped[(method, train_size)]
    ]


def write_summary(grouped: dict[tuple[str, int], list[float]]) -> None:
    records = []
    for method in METHOD_ORDER:
        for train_size in TRAIN_SIZES:
            values = grouped[(method, train_size)]
            records.append(
                {
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                    "train_size": train_size,
                    "n": len(values),
                    "mean_accuracy": statistics.mean(values),
                    "sample_std_accuracy": statistics.stdev(values),
                    "median_accuracy": statistics.median(values),
                    "min_accuracy": min(values),
                    "max_accuracy": max(values),
                    "run_basis": "10 seeds" if method == "vgg16" else "10 configurations",
                }
            )

    for train_size in TRAIN_SIZES:
        values = cgmlp_family_values(grouped, train_size)
        records.append(
            {
                "method": "cgmlp_family",
                "method_label": "CG-MLP family",
                "train_size": train_size,
                "n": len(values),
                "mean_accuracy": statistics.mean(values),
                "sample_std_accuracy": statistics.stdev(values),
                "median_accuracy": statistics.median(values),
                "min_accuracy": min(values),
                "max_accuracy": max(values),
                "run_basis": "6 grouping methods x 10 configurations",
            }
        )

    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    with OUT_SUMMARY.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def style_axis(ax: plt.Axes) -> None:
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    ax.tick_params(colors=INK, labelsize=7, width=0.8)


def plot_learning_curves(
    ax: plt.Axes, grouped: dict[tuple[str, int], list[float]]
) -> None:
    x = np.asarray(TRAIN_SIZES, dtype=float)
    styles = {
        "eapcr": dict(color=EAPCR, marker="o", linestyle="-", zorder=5),
        "capacity_random_cgmlp": dict(
            color=RANDOM_CGMLP, marker="P", linestyle=(0, (4, 2)), zorder=4
        ),
        "mlp": dict(color=MLP, marker="s", linestyle="--", zorder=3),
        "vgg16": dict(color=VGG, marker="^", linestyle="-.", zorder=3),
    }
    for method in ["eapcr", "capacity_random_cgmlp", "mlp", "vgg16"]:
        summaries = [mean_std(grouped[(method, size)]) for size in TRAIN_SIZES]
        means = [100 * mean for mean, _ in summaries]
        errors = [100 * std for _, std in summaries]
        ax.errorbar(
            x,
            means,
            yerr=errors,
            label=METHOD_LABELS[method],
            linewidth=1.05,
            markersize=3.2,
            markeredgewidth=0.65,
            markerfacecolor=(
                EAPCR
                if method == "eapcr"
                else RANDOM_CGMLP
                if method == "capacity_random_cgmlp"
                else "white"
            ),
            capsize=2.2,
            elinewidth=0.65,
            capthick=0.8,
            **styles[method],
        )

    family_summaries = [
        mean_std(cgmlp_family_values(grouped, size)) for size in TRAIN_SIZES
    ]
    family_mean = np.asarray([100 * mean for mean, _ in family_summaries])
    family_std = np.asarray([100 * std for _, std in family_summaries])
    ax.fill_between(
        x,
        family_mean - family_std,
        family_mean + family_std,
        color=CGMLP,
        alpha=0.12,
        linewidth=0,
        zorder=1,
    )
    ax.plot(
        x,
        family_mean,
        color=CGMLP,
        marker="D",
        markerfacecolor="white",
        markeredgecolor=CGMLP,
        markeredgewidth=0.65,
        linestyle=(0, (2, 1)),
        linewidth=1.05,
        markersize=3.2,
        label="CG-MLP family",
        zorder=2,
    )

    ax.set_xlim(200, 10300)
    ax.set_xticks(x, ["0.5k", "1k", "2k", "4k", "7k", "10k"])
    ax.set_xlabel("Training samples", fontsize=8, color=INK)
    ax.set_ylabel("Test accuracy (%)", fontsize=8, color=INK)
    ax.set_ylim(17, 41)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(5))
    ax.grid(axis="y", color=GRID, linewidth=0.7, linestyle=(0, (2, 2)))
    ax.set_axisbelow(True)
    style_axis(ax)

    handles, labels = ax.get_legend_handles_labels()
    handle_by_label = dict(zip(labels, handles))
    legend_order = [
        "EAPCR",
        "CG-MLP family",
        "Random CG-MLP",
        "MLP",
        "VGG16",
    ]
    ax.legend(
        [handle_by_label[label] for label in legend_order],
        legend_order,
        loc="upper left",
        frameon=False,
        fontsize=6.3,
        handlelength=2.35,
        borderaxespad=0.2,
        labelspacing=0.35,
    )
    ax.set_title(
        "Learning curves", loc="left", pad=8, fontsize=8, fontweight="bold", color=INK
    )


def interpolate_color(value: float, lower: float, upper: float) -> np.ndarray:
    low = np.asarray(matplotlib.colors.to_rgb(HEATMAP_LOW))
    high = np.asarray(matplotlib.colors.to_rgb(HEATMAP_HIGH))
    ratio = np.clip((value - lower) / (upper - lower), 0, 1)
    return low + ratio * (high - low)


def plot_heatmap(
    ax: plt.Axes, grouped: dict[tuple[str, int], list[float]]
) -> None:
    matrix = np.asarray(
        [
            [100 * statistics.mean(grouped[(method, size)]) for size in TRAIN_SIZES]
            for method in METHOD_ORDER
        ]
    )
    lower = np.floor(matrix.min())
    upper = np.ceil(matrix.max())
    heatmap_cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "cgmlp_blue", [HEATMAP_LOW, HEATMAP_HIGH]
    )
    ax.pcolormesh(
        np.arange(matrix.shape[1] + 1) - 0.5,
        np.arange(matrix.shape[0] + 1) - 0.5,
        matrix,
        cmap=heatmap_cmap,
        vmin=lower,
        vmax=upper,
        edgecolors="white",
        linewidth=1.0,
        shading="flat",
    )
    ax.set_xlim(-0.5, matrix.shape[1] - 0.5)
    ax.set_ylim(matrix.shape[0] - 0.5, -0.5)
    ax.set_xticks(
        np.arange(len(TRAIN_SIZES)), ["0.5k", "1k", "2k", "4k", "7k", "10k"], fontsize=7
    )
    ax.set_yticks(
        np.arange(len(METHOD_ORDER)),
        [HEATMAP_LABELS[method] for method in METHOD_ORDER],
        fontsize=5.2,
    )
    ax.set_xlabel("Training samples", fontsize=8, color=INK)
    ax.tick_params(axis="both", length=0, colors=INK)

    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = matrix[row, col]
            text_color = "white" if value > lower + 0.62 * (upper - lower) else INK
            ax.text(
                col,
                row,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=5.2,
                color=text_color,
            )

    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(
        "Mean test accuracy (%)",
        loc="left",
        pad=8,
        fontsize=8,
        fontweight="bold",
        color=INK,
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    base = FIGURE_DIR / stem
    fig.savefig(base.with_suffix(".svg"), facecolor="white", bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), facecolor="white", bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), dpi=600, facecolor="white", bbox_inches="tight")
    fig.savefig(
        base.with_suffix(".tiff"), dpi=600, facecolor="white", bbox_inches="tight"
    )
    plt.close(fig)


def write_caption() -> None:
    caption = (
        "Figure a. Learning curves across six training-set sizes. Points show mean test "
        "accuracy. Error bars for EAPCR, Random CG-MLP and MLP "
        "show the sample standard deviation across ten evaluated network configurations; "
        "VGG16 error bars show the sample standard deviation across ten random seeds. "
        "The CG-MLP-family line and shaded band show the mean and sample standard "
        "deviation across 60 results (six dependence criteria by ten configurations).\n\n"
        "Figure b. Mean test accuracy for every evaluated method and training-set size. "
        "The Random CG-MLP row reports the completed random control. Its average "
        "parameter count matches the six dependence-based variants. Each non-VGG16 cell summarizes ten network "
        "configurations; each VGG16 cell summarizes ten random seeds."
    )
    OUT_CAPTION.write_text(caption + "\n", encoding="utf-8")


def main() -> None:
    grouped = read_results()
    validate_source(grouped)
    write_summary(grouped)
    set_plot_style()

    fig_a, ax_a = plt.subplots(figsize=(5.25, 3.35), facecolor="white")
    plot_learning_curves(ax_a, grouped)
    fig_a.subplots_adjust(left=0.14, right=0.985, bottom=0.18, top=0.91)
    save_figure(fig_a, "figure_a_learning_curves")

    fig_b, ax_b = plt.subplots(figsize=(3.55, 3.35), facecolor="white")
    plot_heatmap(ax_b, grouped)
    fig_b.subplots_adjust(left=0.43, right=0.985, bottom=0.16, top=0.91)
    save_figure(fig_b, "figure_b_method_heatmap")
    write_caption()

    print(f"Validated 10 methods x 6 training sizes x 10 runs")
    print(f"Wrote source summary: {OUT_SUMMARY}")
    print(f"Wrote figures: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
