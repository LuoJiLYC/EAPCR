from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATASET_ORDER = [
    "HeartD", "Lung", "Kidney", "Hepatitis", "HeartF", "Liver",
    "BreastW", "Dermatology", "Thyroid", "HCC", "BreastC", "COVID",
    "Airlines", "German", "Online", "Bike", "Beijing", "Belarus",
    "DI-Bandgap", "BandgapReg", "PV-Stab", "Coercive",
]
MODEL_ORDER = [
    "DT", "RF", "GBDT", "CatBoost", "XGBoost", "LightGBM", "SVM",
    "LogReg/LinearReg", "TabPFN", "EAPCR",
]
DISPLAY_NAMES = {"LogReg/LinearReg": "LinearReg"}


def build_rank_tables(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {
        "dataset", "model", "metric1_name", "metric1_mean",
    }
    missing = required.difference(results.columns)
    if missing:
        raise ValueError(f"Missing result columns: {sorted(missing)}")
    if len(results) != 220 or results[["dataset", "model"]].duplicated().any():
        raise ValueError("Expected 220 unique dataset-model records")

    score = (
        results.pivot(index="model", columns="dataset", values="metric1_mean")
        .reindex(index=MODEL_ORDER, columns=DATASET_ORDER)
        .astype(float)
    )
    if score.isna().any().any():
        raise ValueError("The score matrix contains missing dataset-model values")
    rank = score.rank(axis=0, method="min", ascending=False).astype(int)
    score.index.name = "Model"
    rank.index.name = "Model"
    return score.reset_index(), rank.reset_index()


def draw_figure(rank_table: pd.DataFrame, output_base: Path) -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 8,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.linewidth": 0.7,
        }
    )

    angles = np.linspace(0, 2 * np.pi, len(DATASET_ORDER), endpoint=False)
    angles_closed = np.r_[angles, angles[0]]
    fill_color = "#78AFCB"
    outline_color = "#111111"
    grid_color = "#D7DCE0"
    outer_color = "#AEB4B8"

    fig, axes = plt.subplots(
        2,
        5,
        figsize=(17.8, 8.2),
        subplot_kw={"projection": "polar"},
        constrained_layout=False,
    )
    fig.subplots_adjust(left=0.035, right=0.99, top=0.93, bottom=0.055, wspace=0.22, hspace=0.38)

    rank_table = rank_table.set_index("Model")
    for index, (model, ax) in enumerate(zip(MODEL_ORDER, axes.flat)):
        values = rank_table.loc[model, DATASET_ORDER].to_numpy(dtype=float)
        closed = np.r_[values, values[0]]

        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        # Rank 1 is the radial boundary itself: no visual gap between a first-
        # place vertex and the outer circle.
        ax.set_ylim(10.0, 1.0)
        ax.set_axisbelow(False)
        ax.fill(angles_closed, closed, color=fill_color, alpha=0.78, zorder=1)
        ax.plot(
            angles_closed,
            closed,
            color=outline_color,
            linewidth=1.65,
            solid_joinstyle="round",
            zorder=4,
        )

        ax.set_yticks([1, 3, 5, 7, 9])
        ax.set_yticklabels(["1", "3", "5", "7", "9"], fontsize=7.2, color="#242424")
        ax.set_rlabel_position(20)
        ax.set_xticks(angles)
        if index == 0:
            ax.set_xticklabels(DATASET_ORDER, fontsize=7.2, color="#303030")
            ax.tick_params(axis="x", pad=2)
        else:
            ax.set_xticklabels([])

        # Keep both circular guides and spokes deliberately quiet.  The grid is
        # visible on close inspection but does not compete with the rank polygon.
        ax.yaxis.grid(True, color=grid_color, linewidth=0.38, alpha=0.62, zorder=2)
        ax.xaxis.grid(True, color=grid_color, linewidth=0.34, alpha=0.48, zorder=2)
        ax.spines["polar"].set_color(outer_color)
        ax.spines["polar"].set_linewidth(0.72)
        ax.set_facecolor("white")
        ax.set_title(
            DISPLAY_NAMES.get(model, model),
            fontsize=12.5,
            fontweight="bold",
            y=1.12 if index == 0 else 1.065,
            pad=0,
        )

    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild the 22-task rank radar figure.")
    parser.add_argument("--results", type=Path, default=Path("../results/results.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("../ranking_figure"))
    args = parser.parse_args()

    results_path = args.results.resolve()
    output_dir = args.output_dir.resolve()
    results = pd.read_csv(results_path)
    score, rank = build_rank_tables(results)
    output_dir.mkdir(parents=True, exist_ok=True)
    score.to_csv(output_dir / "results_acc_r2_foldmean.csv", index=False, encoding="utf-8-sig")
    rank.to_csv(output_dir / "results_acc_r2_rank.csv", index=False, encoding="utf-8-sig")
    draw_figure(rank, output_dir / "fig_task_science_rank2")

    rank_indexed = rank.set_index("Model")
    summary = []
    for model in MODEL_ORDER:
        values = rank_indexed.loc[model, DATASET_ORDER].astype(float)
        summary.append(
            {
                "model": model,
                "mean_rank": float(values.mean()),
                "median_rank": float(values.median()),
                "wins": int((values == 1).sum()),
                "top3": int((values <= 3).sum()),
            }
        )
    metadata = {
        "figure": "fig_task_science_rank2",
        "source": "results/results.csv",
        "sample_definition": "22 scientific datasets; 10 models per dataset",
        "score_definition": "arithmetic mean across five outer folds",
        "ranking_definition": (
            "descending Accuracy for classification and descending R2 for regression; "
            "minimum rank for ties"
        ),
        "uncertainty": "fold standard deviations are reported in the result tables, not encoded in this rank figure",
        "visual_contract": {
            "role": "cross-task comparison",
            "direction": "rank 1 is outermost; rank 10 is nearest the centre",
            "style": "low-saturation blue fill, black keyline, quiet grey grid",
        },
        "updated_tasks": {
            "BandgapReg": "mlp_hidden=256",
            "Coercive": "global_bins=5, batch_size=32, cnn_kernel_size=5",
        },
        "overall_rank_summary": summary,
        "outputs": ["png", "pdf", "svg", "source-score csv", "rank csv"],
    }
    (output_dir / "fig_task_science_rank2.metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote rank tables and figure to {output_dir}")


if __name__ == "__main__":
    main()
