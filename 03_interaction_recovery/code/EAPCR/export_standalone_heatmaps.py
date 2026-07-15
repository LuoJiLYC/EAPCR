"""Export standalone ground-truth and EAPCR GIU heatmaps for seed 0."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import torch
import torch.nn as nn

import attribution as ATTR
import gen
import model as M


CFG = dict(
    N=60,
    K_int=8,
    K_add=8,
    K_spur=8,
    rho=0.05,
    beta_int=1.2,
    beta_add=0.6,
    n_train=20000,
    n_test=5000,
)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 7,
    "axes.titlesize": 8,
    "axes.labelsize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "axes.linewidth": 0.7,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})


def train(net, x_train, y_train, device, epochs):
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        net.train()
        order = torch.randperm(len(x_train))
        for start in range(0, len(x_train), 256):
            idx = order[start:start + 256]
            optimizer.zero_grad()
            loss = loss_fn(net(x_train[idx].to(device)), y_train[idx].to(device))
            loss.backward()
            optimizer.step()
    return net


def top_k_binary(matrix, k):
    rows, cols = np.triu_indices_from(matrix, k=1)
    scores = matrix[rows, cols]
    order = np.argsort(-scores, kind="stable")[:k]
    selected = [(int(rows[i]), int(cols[i]), float(scores[i])) for i in order]
    binary = np.zeros_like(matrix, dtype=np.uint8)
    for i, j, _ in selected:
        binary[i, j] = 1
        binary[j, i] = 1
    return binary, selected


def format_axes(ax):
    ticks = np.arange(0, CFG["N"], 10)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel("Feature index")
    ax.set_ylabel("Feature index")
    ax.tick_params(length=2.5, width=0.7)


def save_continuous(matrix, title, stem, out_dir):
    fig, ax = plt.subplots(figsize=(3.50, 3.05), constrained_layout=True)
    image = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=float(matrix.max()),
                      interpolation="nearest")
    ax.set_title(f"{title}\nrange: 0-{matrix.max():.4g}", pad=4)
    format_axes(ax)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.047, pad=0.035)
    colorbar.ax.tick_params(labelsize=6, length=2, width=0.6)
    save_all(fig, out_dir / stem)


def save_binary(matrix, top_k, threshold, stem, out_dir):
    fig, ax = plt.subplots(figsize=(3.50, 3.05), constrained_layout=True)
    cmap = ListedColormap(["#f7f7f7", "#2166ac"])
    ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    ax.set_title(f"EAPCR GIU, top-{top_k} pairs\nbinary; cutoff >= {threshold:.3g}", pad=4)
    format_axes(ax)
    save_all(fig, out_dir / stem)


def save_all(fig, stem):
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("results/standalone_heatmaps"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    data = gen.generate(seed=args.seed, **CFG)
    n_features = data["N"]
    offsets, vocab = M.make_offsets(n_features)
    x_train = torch.tensor(M.to_tokens(data["X_train"], offsets))
    y_train = torch.tensor(data["y_train"])
    x_test = torch.tensor(M.to_tokens(data["X_test"], offsets))
    y_test = torch.tensor(data["y_test"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    n_subsample = min(8000, len(data["X_train"]))
    marginal_mi, gain = gen.truth_matrices(
        data["X_train"][:n_subsample], data["y_train"][:n_subsample]
    )

    torch.manual_seed(1000 + args.seed)
    network = M.EAPCR(
        n_features, vocab, data["layout"], emb_dim=16, hidden=128, variant="full"
    ).to(device)
    train(network, x_train, y_train, device, args.epochs)
    giu = ATTR.phi_L2(network, x_test, y_test, device)
    binary, selected = top_k_binary(giu, args.top_k)
    cutoff = selected[-1][2]
    positive_pairs = {tuple(pair) for pair in data["layout"]["pos_pairs"]}

    save_continuous(gain, "Ground-truth interaction gain, G",
                    "ground_truth_gain_G", args.out)
    save_continuous(marginal_mi, "Ground-truth marginal MI",
                    "ground_truth_marginal_MI", args.out)
    save_continuous(giu, "EAPCR GIU, full",
                    "eapcr_GIU_full", args.out)
    save_binary(binary, args.top_k, cutoff,
                "eapcr_GIU_full_binary_top8", args.out)

    np.savetxt(args.out / "ground_truth_gain_G.csv", gain, delimiter=",")
    np.savetxt(args.out / "ground_truth_marginal_MI.csv", marginal_mi, delimiter=",")
    np.savetxt(args.out / "eapcr_GIU_full.csv", giu, delimiter=",")
    np.savetxt(args.out / "eapcr_GIU_full_binary_top8.csv", binary, delimiter=",", fmt="%d")
    np.savez_compressed(
        args.out / "source_matrices_seed0.npz",
        ground_truth_gain_G=gain,
        ground_truth_marginal_MI=marginal_mi,
        eapcr_GIU_full=giu,
        eapcr_GIU_full_binary_top8=binary,
    )

    metadata = {
        "seed": args.seed,
        "epochs": args.epochs,
        "top_k": args.top_k,
        "binary_rule": "top-k scores in the strict upper triangle, mirrored",
        "cutoff": cutoff,
        "selected_pairs": [
            {"i": i, "j": j, "giu": score, "is_positive_pair": (i, j) in positive_pairs}
            for i, j, score in selected
        ],
        "precision_at_k": sum((i, j) in positive_pairs for i, j, _ in selected) / args.top_k,
        "device": device,
        "permutation_rule": "generator_matrix_auto_transpose",
    }
    with (args.out / "figure_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
