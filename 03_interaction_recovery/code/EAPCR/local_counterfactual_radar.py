"""Per-sample counterfactual feature weights and radar plots for EAPCR.

For each selected binary sample x and feature j, keep x_-j fixed and evaluate
the trained model twice:

    w_j(x_-j) = P(Y=1 | x_j=1, x_-j) - P(Y=1 | x_j=0, x_-j)

Because x_j is binary, this is the exact finite-difference quotient. The script
stores both the user-requested product x_j*w_j and the current-state flip
effect:

    flip_effect_j = P(Y=1 | x) - P(Y=1 | x with x_j flipped)
                  = (2*x_j - 1) * w_j

All 60 feature weights are exported. Radar plots use one common top-10 feature
set selected by mean absolute flip effect across the ten samples.
"""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

import gen
import model as M
from run import acc, train_one


TOKENS = {
    "surface": "#FCFCFD",
    "panel": "#FFFFFF",
    "ink": "#1F2430",
    "muted": "#6F768A",
    "grid": "#E6E8F0",
    "y0": "#CC6F47",
    "y0_fill": "#FFBDA1",
    "y1": "#2E4780",
    "y1_fill": "#A3BEFA",
}


def feature_metadata(layout, n_features):
    names = [""] * n_features
    roles = [""] * n_features
    for k, (a, b) in enumerate(layout["pos_pairs"]):
        names[a], roles[a] = f"POS{k}_A", "positive_xor"
        names[b], roles[b] = f"POS{k}_B", "positive_xor"
    for k, col in enumerate(layout["m_cols"]):
        names[col], roles[col] = f"MAIN{k}", "main_effect"
    for k, (s, t) in enumerate(layout["trap_pairs"]):
        names[s], roles[s] = f"TRAP{k}_s", "trap"
        names[t], roles[t] = f"TRAP{k}_t", "trap"
    for k, col in enumerate(layout["noise_cols"]):
        names[col], roles[col] = f"NOISE{k}", "noise"
    return names, roles


@torch.no_grad()
def predict_p1(net, raw_x, offsets, device, batch_size=1024):
    net.eval()
    probs = []
    for start in range(0, len(raw_x), batch_size):
        token_x = M.to_tokens(raw_x[start:start + batch_size], offsets)
        logits = net(torch.as_tensor(token_x, dtype=torch.long, device=device))
        probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    return np.concatenate(probs)


def counterfactual_weights(net, samples, offsets, device):
    n_samples, n_features = samples.shape
    weights = np.zeros((n_samples, n_features), dtype=np.float64)
    current_from_pairs = np.zeros((n_samples, n_features), dtype=np.float64)
    p_current = predict_p1(net, samples, offsets, device)

    for i, x in enumerate(samples):
        counterfactuals = np.repeat(x[None, :], 2 * n_features, axis=0)
        rows = np.arange(n_features)
        counterfactuals[2 * rows, rows] = 0
        counterfactuals[2 * rows + 1, rows] = 1
        p = predict_p1(net, counterfactuals, offsets, device).reshape(n_features, 2)
        weights[i] = p[:, 1] - p[:, 0]
        current_from_pairs[i] = p[np.arange(n_features), x]

    requested = samples * weights
    flip_effect = (2 * samples - 1) * weights
    requested_radar, requested_bounds = minmax_01(requested)
    state_support, support_bounds = minmax_01(flip_effect)
    consistency_error = float(np.max(np.abs(current_from_pairs - p_current[:, None])))
    return (
        p_current, weights, requested, flip_effect, requested_radar,
        state_support, consistency_error, requested_bounds, support_bounds,
    )


def minmax_01(values):
    """Map one complete result matrix to [0, 1] with shared global bounds."""
    lower = float(values.min())
    upper = float(values.max())
    if upper == lower:
        return np.zeros_like(values, dtype=np.float64), [lower, upper]
    return (values - lower) / (upper - lower), [lower, upper]


def stratified_sample_indices(y, n_per_class, seed):
    rng = np.random.default_rng(seed)
    selected = []
    for label in (0, 1):
        pool = np.flatnonzero(y == label)
        chosen = np.sort(rng.choice(pool, size=n_per_class, replace=False))
        selected.extend(chosen.tolist())
    return np.asarray(selected, dtype=np.int64)


def loo_nearest_centroid(values, labels):
    predictions = []
    for i in range(len(values)):
        train_mask = np.arange(len(values)) != i
        centroids = {
            label: values[train_mask & (labels == label)].mean(axis=0)
            for label in (0, 1)
        }
        distances = {label: np.linalg.norm(values[i] - center)
                     for label, center in centroids.items()}
        predictions.append(min(distances, key=distances.get))
    return float(np.mean(np.asarray(predictions) == labels))


def radar_axis(ax, labels):
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
    closed_angles = np.r_[angles, angles[0]]
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles)
    ax.set_xticklabels(labels, fontsize=7, color=TOKENS["ink"])
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels([])
    ax.grid(color=TOKENS["grid"], linewidth=0.8)
    ax.spines["polar"].set_color(TOKENS["grid"])
    ax.set_facecolor(TOKENS["panel"])
    return closed_angles


def plot_sample_radars(values, labels, probs, pred_labels, feature_labels,
                       title, subtitle, output_path):
    fig, axes = plt.subplots(
        2, 5, figsize=(17, 8.2), subplot_kw={"projection": "polar"},
        facecolor=TOKENS["surface"],
    )
    for i, ax in enumerate(axes.flat):
        angles = radar_axis(ax, feature_labels)
        closed_values = np.r_[values[i], values[i, 0]]
        color = TOKENS["y1"] if labels[i] == 1 else TOKENS["y0"]
        fill = TOKENS["y1_fill"] if labels[i] == 1 else TOKENS["y0_fill"]
        ax.plot(angles, closed_values, color=color, linewidth=1.4)
        ax.fill(angles, closed_values, color=fill, alpha=0.28)
        ax.set_title(
            f"sample {i + 1}  y={labels[i]}  pred={pred_labels[i]}  p1={probs[i]:.3f}",
            fontsize=9, color=TOKENS["ink"], pad=16,
        )
    fig.text(0.04, 0.985, title, ha="left", va="top", fontsize=15,
             fontweight="semibold", color=TOKENS["ink"])
    fig.text(0.04, 0.952, subtitle, ha="left", va="top", fontsize=9,
             color=TOKENS["muted"])
    fig.subplots_adjust(left=0.035, right=0.985, bottom=0.035, top=0.88,
                        wspace=0.38, hspace=0.48)
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_class_overlay(raw, requested_radar, state_support, labels,
                       feature_labels, output_path, grouping_name="true label"):
    fig, axes = plt.subplots(
        1, 3, figsize=(16.5, 5.5), subplot_kw={"projection": "polar"},
        facecolor=TOKENS["surface"],
    )
    panels = [
        (raw, "Original binary features"),
        (requested_radar, "Corrected features: global min-max(x*w)"),
        (state_support, "Flip effects: global min-max normalization"),
    ]
    for ax, (values, panel_title) in zip(axes, panels):
        angles = radar_axis(ax, feature_labels)
        for label, color, fill in [
            (0, TOKENS["y0"], TOKENS["y0_fill"]),
            (1, TOKENS["y1"], TOKENS["y1_fill"]),
        ]:
            mean_values = values[labels == label].mean(axis=0)
            closed = np.r_[mean_values, mean_values[0]]
            ax.plot(
                angles, closed, color=color, linewidth=1.5,
                label=f"{grouping_name}={label}",
            )
            ax.fill(angles, closed, color=fill, alpha=0.18)
        ax.set_title(panel_title, fontsize=10, color=TOKENS["ink"], pad=18)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    axes[0].legend_.remove() if axes[0].legend_ else None
    fig.legend(
        handles, legend_labels, loc="upper left", bbox_to_anchor=(0.035, 0.885),
        frameon=False, ncol=2, fontsize=9,
    )
    fig.text(0.04, 0.985, "Do local EAPCR corrections separate label 0 from label 1?",
             ha="left", va="top", fontsize=15, fontweight="semibold",
             color=TOKENS["ink"])
    fig.text(
        0.04, 0.945,
        f"Means grouped by {grouping_name}; all panels use the same top-10 features.",
        ha="left", va="top", fontsize=9, color=TOKENS["muted"],
    )
    fig.subplots_adjust(left=0.035, right=0.985, bottom=0.04, top=0.70, wspace=0.38)
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_effect_heatmap(flip_effect, labels, feature_names, output_path):
    order = np.argsort(np.mean(np.abs(flip_effect), axis=0))[::-1]
    matrix = flip_effect[:, order]
    vmax = max(float(np.abs(matrix).max()), 1e-6)
    fig, ax = plt.subplots(figsize=(18, 5.8), facecolor=TOKENS["surface"])
    cmap = sns.diverging_palette(25, 250, s=70, l=55, as_cmap=True)
    sns.heatmap(
        matrix, ax=ax, cmap=cmap, center=0, vmin=-vmax, vmax=vmax,
        xticklabels=[feature_names[j] for j in order],
        yticklabels=[f"S{i + 1} | y={labels[i]}" for i in range(len(labels))],
        cbar_kws={"label": "P(current) - P(feature flipped)"},
    )
    ax.set_xlabel("All 60 features, sorted by mean absolute local flip effect")
    ax.set_ylabel("Selected test sample")
    ax.tick_params(axis="x", labelrotation=70, labelsize=7)
    ax.tick_params(axis="y", labelrotation=0, labelsize=8)
    fig.text(0.07, 0.985, "Per-sample EAPCR counterfactual effects across all features",
             ha="left", va="top", fontsize=15, fontweight="semibold",
             color=TOKENS["ink"])
    fig.text(
        0.07, 0.945,
        "Positive values support the sample's current probability of class 1; negative values support class 0.",
        ha="left", va="top", fontsize=9, color=TOKENS["muted"],
    )
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.28, top=0.84)
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--selection-seed", type=int, default=20260609)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--n-per-class", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--out", type=str, default="local_counterfactual_radar")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()

    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(args.checkpoint) if args.checkpoint else out_dir / (
        f"eapcr_full_seed{args.seed}_epochs{args.epochs}.pt"
    )

    cfg = dict(
        N=60, K_int=8, K_add=8, K_spur=8, rho=0.05,
        beta_int=1.2, beta_add=0.6, n_train=20000, n_test=5000,
    )
    data = gen.generate(seed=args.seed, **cfg)
    n_features = data["N"]
    offsets, vocab = M.make_offsets(n_features)
    x_train = torch.as_tensor(M.to_tokens(data["X_train"], offsets), dtype=torch.long)
    y_train = torch.as_tensor(data["y_train"], dtype=torch.long)
    x_test = torch.as_tensor(M.to_tokens(data["X_test"], offsets), dtype=torch.long)
    y_test = torch.as_tensor(data["y_test"], dtype=torch.long)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1000 + args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1000 + args.seed)
    net = M.EAPCR(
        n_features, vocab, data["layout"], emb_dim=16, hidden=128, variant="full"
    ).to(device)

    if checkpoint.exists() and not args.retrain:
        payload = torch.load(checkpoint, map_location=device, weights_only=False)
        net.load_state_dict(payload["model_state_dict"])
    else:
        train_one(
            net, x_train, y_train, x_test, y_test, device,
            epochs=args.epochs, bs=256, lr=1e-3, log=True,
        )
        torch.save(
            {
                "model_state_dict": net.state_dict(),
                "model_seed": 1000 + args.seed,
                "data_seed": args.seed,
                "epochs": args.epochs,
                "config": cfg,
                "variant": "full",
            },
            checkpoint,
        )

    test_accuracy = acc(net, x_test, y_test, device)
    chosen = stratified_sample_indices(
        data["y_test"], args.n_per_class, args.selection_seed
    )
    samples = data["X_test"][chosen]
    labels = data["y_test"][chosen]
    (
        p1, weights, requested, flip_effect, requested_radar, state_support,
        consistency_error, requested_bounds, support_bounds,
    ) = (
        counterfactual_weights(net, samples, offsets, device)
    )
    predicted = (p1 >= 0.5).astype(np.int64)

    feature_names, feature_roles = feature_metadata(data["layout"], n_features)
    importance = np.mean(np.abs(flip_effect), axis=0)
    top_features = np.argsort(importance)[::-1][:args.top_k]
    top_labels = [feature_names[j] for j in top_features]

    rows = []
    for sample_pos, test_index in enumerate(chosen):
        for j in range(n_features):
            rows.append({
                "sample_id": sample_pos + 1,
                "test_index": int(test_index),
                "true_label": int(labels[sample_pos]),
                "predicted_label": int(predicted[sample_pos]),
                "predicted_p1": float(p1[sample_pos]),
                "feature_index": j,
                "feature_name": feature_names[j],
                "feature_role": feature_roles[j],
                "feature_value": int(samples[sample_pos, j]),
                "local_weight_p1_minus_p0": float(weights[sample_pos, j]),
                "requested_x_times_weight": float(requested[sample_pos, j]),
                "current_minus_flipped_probability": float(flip_effect[sample_pos, j]),
                "requested_radar_value": float(requested_radar[sample_pos, j]),
                "current_state_support": float(state_support[sample_pos, j]),
                "selected_for_radar": bool(j in top_features),
            })
    pd.DataFrame(rows).to_csv(out_dir / "sample_feature_weights.csv", index=False)

    mean_top10_xw = requested[:, top_features].mean(axis=1)
    mean_top10_flip_effect = flip_effect[:, top_features].mean(axis=1)
    mean_top10_support = state_support[:, top_features].mean(axis=1)
    radar_prediction_xw = (mean_top10_xw >= 0).astype(np.int64)
    radar_prediction_support = (mean_top10_flip_effect >= 0).astype(np.int64)
    sample_summary = pd.DataFrame({
        "sample_id": np.arange(1, len(chosen) + 1),
        "test_index": chosen,
        "true_label": labels,
        "predicted_label": predicted,
        "predicted_p1": p1,
        "correct": predicted == labels,
        "mean_top10_x_times_weight": mean_top10_xw,
        "mean_top10_flip_effect": mean_top10_flip_effect,
        "mean_top10_current_state_support": mean_top10_support,
        "radar_prediction_xw": radar_prediction_xw,
        "radar_prediction_support": radar_prediction_support,
    })
    sample_summary.to_csv(out_dir / "selected_samples.csv", index=False)

    all_metrics = {
        "raw_60": loo_nearest_centroid(samples.astype(float), labels),
        "requested_xw_60": loo_nearest_centroid(requested, labels),
        "current_state_support_60": loo_nearest_centroid(state_support, labels),
        "raw_top10": loo_nearest_centroid(samples[:, top_features].astype(float), labels),
        "requested_xw_top10": loo_nearest_centroid(requested[:, top_features], labels),
        "current_state_support_top10": loo_nearest_centroid(
            state_support[:, top_features], labels
        ),
    }
    result = {
        "method": {
            "weight": "P(Y=1|x_j=1,x_-j) - P(Y=1|x_j=0,x_-j)",
            "requested_correction": "x_j * weight_j",
            "flip_effect": "(2*x_j-1) * weight_j = P(current)-P(flipped)",
            "radar_mapping_requested": (
                "global min-max normalization of x_j*weight_j to [0,1]"
            ),
            "radar_mapping_state_support": (
                "global min-max normalization of flip_effect_j to [0,1]"
            ),
            "requested_normalization_bounds": requested_bounds,
            "state_support_normalization_bounds": support_bounds,
        },
        "data_seed": args.seed,
        "model_seed": 1000 + args.seed,
        "selection_seed": args.selection_seed,
        "epochs": args.epochs,
        "device": device,
        "test_accuracy": test_accuracy,
        "selected_test_indices": chosen.tolist(),
        "selected_true_labels": labels.tolist(),
        "selected_predicted_labels": predicted.tolist(),
        "selected_predicted_p1": p1.tolist(),
        "selected_accuracy": float(np.mean(predicted == labels)),
        "counterfactual_probability_consistency_max_abs_error": consistency_error,
        "top_feature_indices": top_features.tolist(),
        "top_feature_names": top_labels,
        "top_feature_roles": [feature_roles[j] for j in top_features],
        "radar_summary": {
            "xw_sign_agreement_with_model_prediction": float(
                np.mean(radar_prediction_xw == predicted)
            ),
            "flip_effect_sign_agreement_with_model_prediction": float(
                np.mean(radar_prediction_support == predicted)
            ),
            "xw_sign_accuracy_against_true_label": float(
                np.mean(radar_prediction_xw == labels)
            ),
            "flip_effect_sign_accuracy_against_true_label": float(
                np.mean(radar_prediction_support == labels)
            ),
            "interpretation": (
                "The radar summary follows the EAPCR decision. It agrees with the "
                "true label only when the model prediction is correct."
            ),
        },
        "loo_nearest_centroid_accuracy_exploratory": all_metrics,
        "caution": (
            "Finite-difference weights are context-specific local sensitivities. "
            "They are not additive coefficients, so their sum need not reproduce "
            "the model probability."
        ),
    }
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    plot_sample_radars(
        samples[:, top_features].astype(float), labels, p1, predicted, top_labels,
        "Original feature radar plots for ten fixed test samples",
        "Five samples per true label; axes are the common top-10 counterfactual-effect features.",
        out_dir / "fig_radar_original.png",
    )
    plot_sample_radars(
        requested_radar[:, top_features], labels, p1, predicted, top_labels,
        "EAPCR-corrected radar plots using the requested x*w rule",
        "The same global min-max transform maps every x*w value to [0,1].",
        out_dir / "fig_radar_corrected_xw.png",
    )
    plot_sample_radars(
        state_support[:, top_features], labels, p1, predicted, top_labels,
        "EAPCR local support after flipping each current feature value",
        "The same global min-max transform maps every local flip effect to [0,1].",
        out_dir / "fig_radar_current_state_support.png",
    )
    plot_class_overlay(
        samples[:, top_features].astype(float),
        requested_radar[:, top_features],
        state_support[:, top_features],
        labels, top_labels,
        out_dir / "fig_radar_class_means.png",
        grouping_name="true label (five samples in each group)",
    )
    plot_class_overlay(
        samples[:, top_features].astype(float),
        requested_radar[:, top_features],
        state_support[:, top_features],
        predicted, top_labels,
        out_dir / "fig_radar_prediction_means.png",
        grouping_name="EAPCR predicted label",
    )
    plot_effect_heatmap(
        flip_effect, labels, feature_names, out_dir / "fig_all60_effect_heatmap.png"
    )

    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"outputs written to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
