"""Draw standalone Lemma 1 heatmaps from the experiment source code.

The EAPCR binary panel selects the top-k unordered off-diagonal GIU pairs and
sets both symmetric matrix entries to one. It uses k=8 to match the experiment's
P@8 evaluation and does not read the locations of the positive pairs.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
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
    "axes.linewidth": 0.7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})


def train(net, X_train, y_train, device, epochs=10, batch_size=256):
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        net.train()
        permutation = torch.randperm(len(X_train))
        for start in range(0, len(X_train), batch_size):
            index = permutation[start:start + batch_size]
            x_batch = X_train[index].to(device)
            y_batch = y_train[index].to(device)
            optimizer.zero_grad()
            loss = loss_fn(net(x_batch), y_batch)
            loss.backward()
            optimizer.step()
    return net


def top_k_pair_mask(score_matrix, top_k):
    """Return a symmetric binary mask and ranked unordered pairs."""
    n_features = score_matrix.shape[0]
    row, col = np.triu_indices(n_features, k=1)
    scores = score_matrix[row, col]
    selected = np.argsort(-scores, kind="stable")[:top_k]

    mask = np.zeros_like(score_matrix, dtype=np.uint8)
    pairs = []
    for rank, index in enumerate(selected, start=1):
        i = int(row[index])
        j = int(col[index])
        score = float(scores[index])
        mask[i, j] = 1
        mask[j, i] = 1
        pairs.append({"rank": rank, "feature_i": i, "feature_j": j, "giu": score})
    return mask, pairs


def save_matrix_figure(matrix, title, stem, output_dir, cmap="viridis",
                       vmin=None, vmax=None, binary=False):
    fig, ax = plt.subplots(figsize=(3.50, 3.12))
    if binary:
        color_map = ListedColormap(["#f2f2f2", "#2166ac"])
        norm = BoundaryNorm([-0.5, 0.5, 1.5], color_map.N)
        image = ax.imshow(matrix, cmap=color_map, norm=norm, interpolation="nearest")
        colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, ticks=[0, 1])
        colorbar.ax.set_yticklabels(["0", "1"])
    else:
        image = ax.imshow(
            matrix,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest",
        )
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(0, matrix.shape[0], 10)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_title(title, pad=4)
    ax.set_aspect("equal")
    fig.tight_layout(pad=0.5)

    for suffix, options in (
        ("png", {"dpi": 600}),
        ("tiff", {"dpi": 600}),
        ("svg", {}),
        ("pdf", {}),
    ):
        fig.savefig(output_dir / f"{stem}.{suffix}", bbox_inches="tight", **options)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("results/individual_heatmaps"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = gen.generate(seed=args.seed, **CFG)
    n_features = data["N"]
    layout = data["layout"]
    offsets, vocabulary_size = M.make_offsets(n_features)

    X_train = torch.tensor(M.to_tokens(data["X_train"], offsets))
    y_train = torch.tensor(data["y_train"])
    X_test = torch.tensor(M.to_tokens(data["X_test"], offsets))
    y_test = torch.tensor(data["y_test"])

    truth_count = min(8000, len(data["X_train"]))
    marginal_mi, gain = gen.truth_matrices(
        data["X_train"][:truth_count], data["y_train"][:truth_count]
    )

    torch.manual_seed(1000 + args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1000 + args.seed)
    network = M.EAPCR(
        n_features,
        vocabulary_size,
        layout,
        emb_dim=16,
        hidden=128,
        variant="full",
    ).to(device)
    train(network, X_train, y_train, device, epochs=args.epochs)
    giu = ATTR.phi_L2(network, X_test, y_test, device)
    binary_giu, selected_pairs = top_k_pair_mask(giu, args.top_k)

    save_matrix_figure(
        gain,
        f"Ground-truth interaction gain G\n[0-{gain.max():.3f}]",
        "ground_truth_gain_G",
        args.out,
        vmin=0,
        vmax=float(gain.max()),
    )
    save_matrix_figure(
        marginal_mi,
        f"Ground-truth marginal MI\n[0-{marginal_mi.max():.3f}]",
        "ground_truth_marginal_MI",
        args.out,
        vmin=0,
        vmax=float(marginal_mi.max()),
    )
    save_matrix_figure(
        giu,
        f"EAPCR GIU, full\n[0-{giu.max():.4f}]",
        "eapcr_GIU_full_continuous",
        args.out,
        vmin=0,
        vmax=float(giu.max()),
    )
    save_matrix_figure(
        binary_giu,
        f"EAPCR GIU, top-{args.top_k} pairs",
        f"eapcr_GIU_full_binary_top{args.top_k}",
        args.out,
        binary=True,
    )

    np.savetxt(args.out / "ground_truth_gain_G.csv", gain, delimiter=",")
    np.savetxt(args.out / "ground_truth_marginal_MI.csv", marginal_mi, delimiter=",")
    np.savetxt(args.out / "eapcr_GIU_full.csv", giu, delimiter=",")
    np.savetxt(args.out / f"eapcr_GIU_full_binary_top{args.top_k}.csv", binary_giu,
               delimiter=",", fmt="%d")
    with (args.out / f"eapcr_GIU_top{args.top_k}_pairs.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["rank", "feature_i", "feature_j", "giu"])
        writer.writeheader()
        writer.writerows(selected_pairs)

    metadata = {
        "seed": args.seed,
        "epochs": args.epochs,
        "device": device,
        "top_k": args.top_k,
        "binary_rule": "top-k unordered off-diagonal GIU pairs; symmetric entries set to 1",
        "pair_score_convention": "use the upper-triangular GIU entry for i < j, matching metrics.py",
        "threshold": selected_pairs[-1]["giu"],
        "permutation_rule": "generator_matrix_auto_transpose",
        "selected_pairs": selected_pairs,
    }
    with (args.out / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    print(f"device={device}")
    print(f"GIU max={giu.max():.8f}")
    print(f"top-{args.top_k} threshold={metadata['threshold']:.8f}")
    print(f"selected pairs={[(p['feature_i'], p['feature_j']) for p in selected_pairs]}")
    print(f"saved to {args.out.resolve()}")


if __name__ == "__main__":
    main()
