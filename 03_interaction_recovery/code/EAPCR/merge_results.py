"""Merge disjoint seed shards from the two-GPU EAPCR run."""
import argparse
import json
import os
import shutil

import run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    payloads = []
    for path in args.inputs:
        with open(path, encoding="utf-8") as f:
            payloads.append(json.load(f))

    config = payloads[0]["config"]
    for payload in payloads[1:]:
        if payload["config"] != config:
            raise ValueError("Cannot merge runs with different configurations")

    per_seed = sorted(
        (item for payload in payloads for item in payload["per_seed"]),
        key=lambda item: item["seed"],
    )
    seeds = [item["seed"] for item in per_seed]
    if len(seeds) != len(set(seeds)):
        raise ValueError(f"Duplicate seeds in shards: {seeds}")

    aggregate = run.aggregate(per_seed)
    os.makedirs(args.out, exist_ok=True)
    output_path = os.path.join(args.out, "results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            {"config": config, "per_seed": per_seed, "aggregate": aggregate},
            f,
            indent=2,
        )

    first_figure = os.path.join(os.path.dirname(args.inputs[0]), "fig_heatmaps.png")
    if os.path.exists(first_figure):
        shutil.copy2(first_figure, os.path.join(args.out, "fig_heatmaps.png"))

    print(f"merged seeds={seeds}")
    print(f"results={output_path}")
    print("test_acc", aggregate["test_acc"])
    for variant, levels in aggregate["variants"].items():
        for level, metrics in levels.items():
            print(
                variant,
                level,
                "AUPRC",
                metrics["auprc"],
                "trap_AUROC",
                metrics["trap_auroc"],
            )


if __name__ == "__main__":
    main()
