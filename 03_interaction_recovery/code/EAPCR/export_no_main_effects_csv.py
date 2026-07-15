"""Export the no-main-effect Lemma 1 datasets and token-ID mapping as CSV."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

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
}


def write_dataset(path, features, labels):
    columns = [f"feature_{index}" for index in range(features.shape[1])] + ["label"]
    values = np.column_stack([features, labels])
    np.savetxt(
        path,
        values,
        fmt="%d",
        delimiter=",",
        header=",".join(columns),
        comments="",
    )


def write_token_mapping(path, n_features):
    offsets, vocabulary_size = model.make_offsets(n_features)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["feature_index", "raw_value", "token_id", "formula"]
        )
        writer.writeheader()
        for feature_index, offset in enumerate(offsets):
            for raw_value in (0, 1):
                writer.writerow({
                    "feature_index": feature_index,
                    "raw_value": raw_value,
                    "token_id": int(offset + raw_value),
                    "formula": "2 * feature_index + raw_value",
                })
    return vocabulary_size


def write_layout(path, layout, n_features):
    role = {index: "noise" for index in range(n_features)}
    pair_index = {index: "" for index in range(n_features)}
    pair_feature = {index: "" for index in range(n_features)}
    for index, (feature_i, feature_j) in enumerate(layout["pos_pairs"]):
        role[feature_i] = "positive_xor_a"
        role[feature_j] = "positive_xor_b"
        pair_index[feature_i] = pair_index[feature_j] = index
        pair_feature[feature_i] = feature_j
        pair_feature[feature_j] = feature_i
    for index, (feature_i, feature_j) in enumerate(layout["trap_pairs"]):
        role[feature_i] = "trap_source"
        role[feature_j] = "trap_correlated"
        pair_index[feature_i] = pair_index[feature_j] = index
        pair_feature[feature_i] = feature_j
        pair_feature[feature_j] = feature_i
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["feature_index", "role", "pair_index", "paired_feature"]
        )
        writer.writeheader()
        for index in range(n_features):
            writer.writerow({
                "feature_index": index,
                "role": role[index],
                "pair_index": pair_index[index],
                "paired_feature": pair_feature[index],
            })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path("data_csv"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    manifest = {"config": CONFIG, "datasets": [], "csv_values": "raw binary values"}
    reference_layout = None
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        data = gen.generate(seed=seed, **CONFIG)
        train_name = f"dataset_seed{seed}_train.csv"
        test_name = f"dataset_seed{seed}_test.csv"
        write_dataset(args.out / train_name, data["X_train"], data["y_train"])
        write_dataset(args.out / test_name, data["X_test"], data["y_test"])
        manifest["datasets"].append({
            "seed": seed,
            "train_file": train_name,
            "train_rows": len(data["X_train"]),
            "test_file": test_name,
            "test_rows": len(data["X_test"]),
            "feature_columns": CONFIG["N"],
            "label_column": "label",
        })
        reference_layout = data["layout"]
        print(f"exported seed {seed}: {train_name}, {test_name}", flush=True)

    vocabulary_size = write_token_mapping(args.out / "token_id_mapping.csv", CONFIG["N"])
    write_layout(args.out / "column_layout.csv", reference_layout, CONFIG["N"])
    manifest["tokenization"] = {
        "formula": "token_id = 2 * feature_index + raw_value",
        "vocabulary_size": vocabulary_size,
        "performed_by": "model.make_offsets and model.to_tokens",
    }
    with (args.out / "dataset_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(f"saved CSV datasets to {args.out.resolve()}")


if __name__ == "__main__":
    main()
