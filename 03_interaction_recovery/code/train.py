"""Run full EAPCR on Lemma 1 data without additive main-effect features."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import attribution
import gen
import model


CONFIG = {
    "N": 60,
    "K_int": 8,
    "K_add": 0,
    "K_spur": 8,
    "rho": 0.05,
    "beta_int": 1.2,
    "beta_add": 0.0,
    "n_train": 20000,
    "n_test": 5000,
    "emb_dim": 32,
    "hidden": 256,
    "batch_size": 256,
    "learning_rate": 5e-4,
    "weight_decay": 1e-5,
    "cnn_channels": [32, 64],
    "cnn_pool": 8,
    "epochs": 20,
    "variant": "full",
    "top_k": 8,
    "truth_definition": "eight injected positive XOR pairs",
    "permutation_rule": "generator_matrix_auto_transpose",
}


def train(network, x_train, y_train, device, epochs, batch_size, learning_rate, weight_decay):
    optimizer = torch.optim.Adam(
        network.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    loss_function = nn.CrossEntropyLoss()
    for _ in range(epochs):
        network.train()
        order = torch.randperm(len(x_train))
        for start in range(0, len(x_train), batch_size):
            index = order[start:start + batch_size]
            optimizer.zero_grad()
            loss = loss_function(
                network(x_train[index].to(device)), y_train[index].to(device)
            )
            loss.backward()
            optimizer.step()


@torch.no_grad()
def accuracy(network, x_test, y_test, device, batch_size=1024):
    network.eval()
    correct = 0
    for start in range(0, len(x_test), batch_size):
        prediction = network(x_test[start:start + batch_size].to(device)).argmax(1).cpu()
        correct += (prediction == y_test[start:start + batch_size]).sum().item()
    return correct / len(x_test)


def top_k_pairs(score_matrix, k):
    row, col = np.triu_indices_from(score_matrix, k=1)
    scores = score_matrix[row, col]
    selected = np.argsort(-scores, kind="stable")[:k]
    return {(int(row[index]), int(col[index])) for index in selected}


def binary_pair_matrix(n_features, pairs):
    matrix = np.zeros((n_features, n_features), dtype=np.uint8)
    for i, j in pairs:
        matrix[i, j] = 1
        matrix[j, i] = 1
    return matrix


def confusion_metrics(predicted, truth, n_features):
    pair_count = n_features * (n_features - 1) // 2
    true_positive = len(predicted & truth)
    false_positive = len(predicted - truth)
    false_negative = len(truth - predicted)
    true_negative = pair_count - true_positive - false_positive - false_negative
    precision = true_positive / len(predicted) if predicted else 0.0
    recall = true_positive / len(truth) if truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "total_unordered_pairs": pair_count,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def load_data(seed, config):
    data_dir = config.get("data_dir")
    if not data_dir:
        return gen.generate(
            seed=seed,
            N=config["N"],
            K_int=config["K_int"],
            K_add=config["K_add"],
            K_spur=config["K_spur"],
            rho=config["rho"],
            beta_int=config["beta_int"],
            beta_add=config["beta_add"],
            n_train=config["n_train"],
            n_test=config["n_test"],
        )

    train = np.loadtxt(
        Path(data_dir) / f"dataset_seed{seed}_train.csv",
        delimiter=",", skiprows=1, dtype=np.int64,
    )
    test = np.loadtxt(
        Path(data_dir) / f"dataset_seed{seed}_test.csv",
        delimiter=",", skiprows=1, dtype=np.int64,
    )
    expected_columns = config["N"] + 1
    if train.shape != (config["n_train"], expected_columns):
        raise ValueError(f"Unexpected training CSV shape for seed {seed}: {train.shape}")
    if test.shape != (config["n_test"], expected_columns):
        raise ValueError(f"Unexpected test CSV shape for seed {seed}: {test.shape}")
    return {
        "X_train": train[:, :-1],
        "y_train": train[:, -1],
        "X_test": test[:, :-1],
        "y_test": test[:, -1],
        "layout": gen.column_layout(
            config["N"], config["K_int"], config["K_add"], config["K_spur"]
        ),
        "cfg": config,
        "N": config["N"],
    }


def apply_feature_order(data, feature_order):
    if feature_order is None:
        return data
    order = np.asarray(feature_order, dtype=np.int64)
    n_features = data["N"]
    if sorted(order.tolist()) != list(range(n_features)):
        raise ValueError("feature_order must be a permutation of all feature indices")
    inverse = np.empty(n_features, dtype=np.int64)
    inverse[order] = np.arange(n_features)

    layout = {}
    for key, values in data["layout"].items():
        if key.endswith("_pairs"):
            layout[key] = [tuple(sorted((int(inverse[i]), int(inverse[j])))) for i, j in values]
        elif key.endswith("_cols"):
            layout[key] = [int(inverse[index]) for index in values]
        else:
            layout[key] = values
    return {
        **data,
        "X_train": data["X_train"][:, order],
        "X_test": data["X_test"][:, order],
        "layout": layout,
    }


def run_seed(seed, config, epochs, device, output_dir):
    data = apply_feature_order(load_data(seed, config), config.get("feature_order"))
    offsets, vocabulary_size = model.make_offsets(config["N"])
    x_train = torch.tensor(model.to_tokens(data["X_train"], offsets))
    y_train = torch.tensor(data["y_train"])
    x_test = torch.tensor(model.to_tokens(data["X_test"], offsets))
    y_test = torch.tensor(data["y_test"])

    torch.manual_seed(1000 + seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1000 + seed)
    network = model.EAPCR(
        config["N"],
        vocabulary_size,
        data["layout"],
        emb_dim=config["emb_dim"],
        hidden=config["hidden"],
        variant="full",
        cnn_channels=tuple(config["cnn_channels"]),
        cnn_pool=config["cnn_pool"],
    ).to(device)
    train(
        network,
        x_train,
        y_train,
        device,
        epochs,
        config["batch_size"],
        config["learning_rate"],
        config["weight_decay"],
    )

    test_accuracy = accuracy(network, x_test, y_test, device)
    giu = attribution.phi_L2(network, x_test, y_test, device)
    marginal_mi, gain = gen.truth_matrices(
        data["X_train"][: min(8000, len(data["X_train"]))],
        data["y_train"][: min(8000, len(data["y_train"]))],
    )
    predicted = top_k_pairs(giu, config["top_k"])
    truth = {tuple(pair) for pair in data["layout"]["pos_pairs"]}
    metrics = confusion_metrics(predicted, truth, config["N"])
    metrics.update({
        "seed": seed,
        "test_accuracy": test_accuracy,
        "predicted_pairs": [list(pair) for pair in sorted(predicted)],
        "matched_pairs": [list(pair) for pair in sorted(predicted & truth)],
        "missed_pairs": [list(pair) for pair in sorted(truth - predicted)],
    })

    np.savez_compressed(
        output_dir / f"matrices_seed{seed}.npz",
        giu=giu,
        binary_giu=binary_pair_matrix(config["N"], predicted),
        ground_truth_gain_G=gain,
        ground_truth_marginal_MI=marginal_mi,
    )
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--n-train", type=int, default=CONFIG["n_train"])
    parser.add_argument("--n-test", type=int, default=CONFIG["n_test"])
    parser.add_argument("--emb-dim", type=int, default=CONFIG["emb_dim"])
    parser.add_argument("--hidden", type=int, default=CONFIG["hidden"])
    parser.add_argument("--cnn-channels", type=int, nargs=2, default=CONFIG["cnn_channels"])
    parser.add_argument("--cnn-pool", type=int, default=CONFIG["cnn_pool"])
    parser.add_argument("--learning-rate", type=float, default=CONFIG["learning_rate"])
    parser.add_argument("--weight-decay", type=float, default=CONFIG["weight_decay"])
    parser.add_argument("--batch-size", type=int, default=CONFIG["batch_size"])
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--feature-order-seed", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    config = dict(CONFIG)
    config.update(
        n_train=args.n_train,
        n_test=args.n_test,
        epochs=args.epochs,
        emb_dim=args.emb_dim,
        hidden=args.hidden,
        cnn_channels=args.cnn_channels,
        cnn_pool=args.cnn_pool,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        data_dir=str(args.data_dir.resolve()) if args.data_dir else None,
        feature_order_seed=args.feature_order_seed,
    )
    config["feature_order"] = (
        np.random.default_rng(args.feature_order_seed).permutation(config["N"]).tolist()
        if args.feature_order_seed is not None else None
    )
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    started = time.time()
    per_seed = []
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        print(f"seed={seed} device={device}", flush=True)
        result = run_seed(seed, config, args.epochs, device, args.out)
        per_seed.append(result)
        print(
            f"seed={seed} accuracy={result['test_accuracy']:.4f} "
            f"TP={result['true_positive']} precision={result['precision']:.4f} "
            f"recall={result['recall']:.4f}",
            flush=True,
        )

    payload = {
        "config": config,
        "device": str(device),
        "elapsed_seconds": time.time() - started,
        "per_seed": per_seed,
    }
    with (args.out / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    with (args.out / "metrics_per_seed.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "seed", "test_accuracy", "total_unordered_pairs", "true_positive",
            "false_positive", "false_negative", "true_negative", "precision", "recall", "f1",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(per_seed)
    print(f"completed in {time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
