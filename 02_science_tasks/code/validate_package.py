from __future__ import annotations

import ast
import json
from pathlib import Path

import pandas as pd


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    code = root / "code"
    tasks = sorted(code.glob("[0-9][0-9]_*"))
    require(len(tasks) == 22, f"Expected 22 task directories, found {len(tasks)}")

    python_files = sorted(code.rglob("*.py"))
    task_python_files = [path for task in tasks for path in task.rglob("*.py")]
    for path in python_files:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    require(len(python_files) == 226, f"Expected 226 Python files, found {len(python_files)}")

    for task in tasks:
        for group in ("01_ml", "02_catboost", "03_xgboost", "04_lightgbm", "05_tabpfn"):
            require(len(list((task / group).glob("*.py"))) == 1, f"Unexpected scripts in {task / group}")
        require((task / "06_eapcr" / "main.py").exists(), f"Missing EAPCR main: {task}")

    missing_data_paths = []
    for path in task_python_files:
        text = path.read_text(encoding="utf-8")
        for line in text.splitlines():
            if "../../../data/" not in line or ".csv" not in line:
                continue
            start = line.find("../../../data/")
            end = line.find(".csv", start) + 4
            target = (path.parent / line[start:end]).resolve()
            if not target.exists():
                missing_data_paths.append(f"{path.relative_to(root)} -> {target}")
    require(not missing_data_paths, "Missing code data paths:\n" + "\n".join(missing_data_paths))

    results = pd.read_csv(root / "results" / "results.csv")
    require(len(results) == 220, f"Expected 220 results, found {len(results)}")
    require(not results[["dataset", "model"]].duplicated().any(), "Duplicate dataset-model result")
    json_records = json.loads((root / "results" / "results.json").read_text(encoding="utf-8"))["records"]
    require(len(json_records) == 220, "results.json does not contain 220 records")
    require((root / "results" / "results.xlsx").exists(), "Missing results.xlsx")

    rank = pd.read_csv(root / "ranking_figure" / "results_acc_r2_rank.csv")
    require(rank.shape == (10, 23), f"Unexpected rank matrix shape: {rank.shape}")
    require(int(rank.loc[rank.Model == "EAPCR", "BandgapReg"].iloc[0]) == 2, "BandgapReg rank mismatch")
    require(int(rank.loc[rank.Model == "EAPCR", "Coercive"].iloc[0]) == 5, "Coercive rank mismatch")

    selected = results[(results.model == "EAPCR") & results.dataset.isin(["BandgapReg", "Coercive"])].set_index("dataset")
    require(abs(selected.loc["BandgapReg", "metric1_mean"] - 0.734916) < 5e-7, "BandgapReg result mismatch")
    require(abs(selected.loc["Coercive", "metric1_mean"] - 0.828808) < 5e-7, "Coercive result mismatch")

    for suffix in ("png", "pdf", "svg"):
        require((root / "ranking_figure" / f"fig_task_science_rank2.{suffix}").exists(), f"Missing figure {suffix}")

    forbidden = [p for p in root.rglob("*") if p.is_dir() and p.name in {"__pycache__", ".pytest_cache", "rerun_logs", "trials", "output"}]
    require(not forbidden, "Intermediate directories remain: " + ", ".join(str(p.relative_to(root)) for p in forbidden))
    print(
        json.dumps(
            {
                "status": "passed",
                "tasks": 22,
                "python_files": len(python_files),
                "results": 220,
                "report_artifacts": "external",
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
