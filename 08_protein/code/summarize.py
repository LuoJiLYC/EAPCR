import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results/reproduced")
    args = parser.parse_args()
    root = Path(args.results_dir)
    rows, summary = [], {}
    metrics = ("mse", "ci", "rm2", "mae", "rmse", "r2")
    for model in ("eapcr", "eacr"):
        model_rows = []
        for path in sorted((root / model).glob("seed_*/final_metrics.json")):
            result = json.loads(path.read_text(encoding="utf-8"))
            row = {"model": model, "seed": result["seed"], **result["final_test"]}
            rows.append(row)
            model_rows.append(row)
        if model_rows:
            summary[model] = {
                "completed_seeds": len(model_rows),
                "seeds": [row["seed"] for row in model_rows],
                "final_test_mean": {
                    key: float(np.mean([row[key] for row in model_rows]))
                    for key in metrics
                },
                "final_test_std": {
                    key: (
                        float(np.std([row[key] for row in model_rows], ddof=1))
                        if len(model_rows) > 1 else None
                    )
                    for key in metrics
                },
            }
    root.mkdir(exist_ok=True)
    with (root / "seed_results.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["model", "seed", *metrics]
        )
        writer.writeheader()
        writer.writerows(rows)
    (root / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
