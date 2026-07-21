import csv
import json
import statistics
from pathlib import Path

import config as C


def main():
    rows = []
    for method in C.REFERENCE_METHODS:
        for train_size in C.TRAIN_SIZES:
            result_dir = C.PARAMETER_MATCHED_RESULTS_DIR / method / f"results_{train_size}"
            for model_name in C.cgmlp_config:
                result_path = result_dir / f"{model_name}.json"
                if not result_path.exists():
                    continue
                with result_path.open("r", encoding="utf-8") as file:
                    result = json.load(file)
                trajectory = result["history"]["test_accuracy_list"]
                rows.append(
                    {
                        "reference_method": method,
                        "train_size": train_size,
                        "model": model_name,
                        "num_params": result["num_params"],
                        "reference_num_params": result["reference_num_params"],
                        "parameter_match_exact": result["parameter_match_exact"],
                        "final_test_acc": trajectory[-1],
                        "best_test_acc": max(trajectory),
                        "last10_mean_acc": result["last10_mean_acc"],
                        "last10_std_acc": result["last10_std_acc"],
                    }
                )

    output_csv = C.BASE_DIR / "parameter_matched_results.csv"
    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)

    print(f"Completed runs: {len(rows)}/{len(C.REFERENCE_METHODS) * len(C.TRAIN_SIZES) * len(C.cgmlp_config)}")
    print(f"Wrote: {output_csv}")
    print("method,train_size,n,mean_percent,sample_std_percent,all_params_exact")
    for method in C.REFERENCE_METHODS:
        for train_size in C.TRAIN_SIZES:
            selected = [
                row for row in rows
                if row["reference_method"] == method and row["train_size"] == train_size
            ]
            values = [row["last10_mean_acc"] for row in selected]
            mean = statistics.mean(values) * 100 if values else float("nan")
            std = statistics.stdev(values) * 100 if len(values) > 1 else float("nan")
            exact = all(row["parameter_match_exact"] for row in selected)
            print(f"{method},{train_size},{len(values)},{mean:.4f},{std:.4f},{exact}")


if __name__ == "__main__":
    main()
