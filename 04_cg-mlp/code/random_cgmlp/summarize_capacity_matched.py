import csv
import json
import math
import statistics

import config as C


def main():
    rows = []
    validation_errors = []
    for train_size in C.TRAIN_SIZES:
        result_dir = C.CAPACITY_MATCHED_RESULTS_DIR / f"results_{train_size}"
        for model_name, conf in C.cgmlp_config.items():
            result_path = result_dir / f"{model_name}.json"
            if not result_path.exists():
                continue
            with result_path.open("r", encoding="utf-8") as file:
                result = json.load(file)

            trajectory = result["history"]["test_accuracy_list"]
            recomputed_last10 = statistics.mean(trajectory[-10:])
            if len(trajectory) != conf["epochs"]:
                validation_errors.append(f"{result_path}: epoch count")
            if not math.isclose(recomputed_last10, result["last10_mean_acc"], abs_tol=1e-12):
                validation_errors.append(f"{result_path}: last10 mean")

            rows.append(
                {
                    "train_size": train_size,
                    "model": model_name,
                    "num_params": result["num_params"],
                    "mean_reference_num_params": result["mean_reference_num_params"],
                    "parameter_ratio_to_reference_mean": result["parameter_ratio_to_reference_mean"],
                    "group_num": result["group_num"],
                    "total_group_memberships": result["total_group_memberships"],
                    "min_group_size": min(result["group_sizes"]),
                    "max_group_size": max(result["group_sizes"]),
                    "final_test_acc": trajectory[-1],
                    "best_test_acc": max(trajectory),
                    "last10_mean_acc": result["last10_mean_acc"],
                    "last10_std_acc": result["last10_std_acc"],
                }
            )

    output_csv = C.BASE_DIR / "capacity_matched_results.csv"
    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)

    summary_rows = []
    for train_size in C.TRAIN_SIZES:
        selected = [row for row in rows if row["train_size"] == train_size]
        values = [row["last10_mean_acc"] for row in selected]
        ratios = [row["parameter_ratio_to_reference_mean"] for row in selected]
        summary_rows.append(
            {
                "train_size": train_size,
                "n": len(selected),
                "mean_percent": statistics.mean(values) * 100 if values else float("nan"),
                "sample_std_percent": statistics.stdev(values) * 100 if len(values) > 1 else float("nan"),
                "group_num": selected[0]["group_num"] if selected else "",
                "total_group_memberships": selected[0]["total_group_memberships"] if selected else "",
                "min_group_size": selected[0]["min_group_size"] if selected else "",
                "max_group_size": selected[0]["max_group_size"] if selected else "",
                "min_parameter_ratio": min(ratios) if ratios else float("nan"),
                "max_parameter_ratio": max(ratios) if ratios else float("nan"),
            }
        )

    summary_csv = C.BASE_DIR / "capacity_matched_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    expected = len(C.TRAIN_SIZES) * len(C.cgmlp_config)
    print(f"Completed runs: {len(rows)}/{expected}")
    print(f"Validation errors: {len(validation_errors)}")
    for error in validation_errors:
        print(f"ERROR: {error}")
    print(f"Wrote: {output_csv}")
    print(f"Wrote: {summary_csv}")
    print("train_size,n,mean_percent,sample_std_percent,groups,memberships,min_ratio,max_ratio")
    for row in summary_rows:
        print(
            f"{row['train_size']},{row['n']},{row['mean_percent']:.4f},"
            f"{row['sample_std_percent']:.4f},{row['group_num']},"
            f"{row['total_group_memberships']},{row['min_parameter_ratio']:.6f},"
            f"{row['max_parameter_ratio']:.6f}"
        )

    if len(rows) != expected or validation_errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
