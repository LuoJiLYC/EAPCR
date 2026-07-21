"""Collect method-level metrics and verify them against the frozen rerun."""

from pathlib import Path
import argparse

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "reproduced"
EXPECTED = ROOT / "code" / "expected_metrics.csv"


def load_metrics() -> pd.DataFrame:
    tables = []
    sources = {
        "traditional": RESULTS / "traditional" / "metrics.csv",
        "gdn": RESULTS / "gdn" / "metrics.csv",
        "mlp_ae": RESULTS / "mlp_ae" / "metrics.csv",
        "eapcr_ae": RESULTS / "eapcr_ae" / "metrics.csv",
    }
    for source, path in sources.items():
        if not path.exists():
            continue
        table = pd.read_csv(path)
        rename = {
            "model": "Model",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1",
        }
        table = table.rename(columns=rename)
        table["Source"] = source
        tables.append(table[["Model", "Precision", "Recall", "F1", "Source"]])
    if not tables:
        raise FileNotFoundError("No method metrics were found under results/reproduced")
    return pd.concat(tables, ignore_index=True)


def verify(actual: pd.DataFrame, tolerance: float) -> None:
    expected = pd.read_csv(EXPECTED)
    merged = expected.merge(actual, on="Model", suffixes=("_expected", "_actual"))
    missing = sorted(set(expected["Model"]) - set(merged["Model"]))
    if missing:
        raise RuntimeError(f"Missing reproduced methods: {missing}")

    failures = []
    for _, row in merged.iterrows():
        for metric in ("Precision", "Recall", "F1"):
            delta = abs(row[f"{metric}_actual"] - row[f"{metric}_expected"])
            if delta > tolerance:
                failures.append(f"{row['Model']} {metric}: delta={delta:.8g}")
    if failures:
        raise RuntimeError("Result verification failed:\n" + "\n".join(failures))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--tolerance", type=float, default=5e-4)
    args = parser.parse_args()

    metrics = load_metrics()
    metrics.to_csv(RESULTS / "metrics.csv", index=False)
    print(metrics.to_string(index=False))
    if args.verify:
        verify(metrics, args.tolerance)
        print(f"PASS: all metrics match within tolerance {args.tolerance:g}")


if __name__ == "__main__":
    main()
