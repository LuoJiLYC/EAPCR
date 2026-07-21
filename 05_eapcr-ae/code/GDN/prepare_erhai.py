"""Prepare the supplied Erhai table for the bundled GDN baseline.

This reproduces the apparent intent of the supplied preparation script while
restoring its missing ``train_out`` assignment.  Both training and test files
contain all 128 samples; labels are written only to the test ``attack`` column.
"""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data" / "Erhai_1230.csv"
OUTPUT = Path(__file__).resolve().parent / "data" / "erhai"


def main() -> None:
    frame = pd.read_csv(SOURCE)
    label_column = frame.columns[0]
    feature_columns = frame.columns[1:].tolist()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "list.txt").write_text(
        "\n".join(feature_columns) + "\n", encoding="utf-8"
    )

    train = frame[feature_columns].copy()
    train.insert(0, "index", range(len(train)))
    train.to_csv(OUTPUT / "train.csv", index=False)

    test = frame[feature_columns].copy()
    test.insert(0, "index", range(len(test)))
    test["attack"] = frame[label_column].astype(int)
    test.to_csv(OUTPUT / "test.csv", index=False)

    print(
        f"prepared rows={len(frame)} features={len(feature_columns)} "
        f"normal={(frame[label_column] == 0).sum()} "
        f"anomaly={(frame[label_column] == 1).sum()} output={OUTPUT}"
    )


if __name__ == "__main__":
    main()
