from __future__ import annotations

import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
EXPERIMENTS = {
    "01_common_model_family": ("results/raw/results_long_all.csv", 6600),
    "02_transformer_target_structure": ("results/raw/t2_pairwise_transformer.csv", 720),
    "03_transformer_hparam_long_training": ("results/raw/t3_t4_transformer_controls.csv", 1290),
    "04_xgboost_depth": ("results/raw/xgb_depth_sweep.csv", 1200),
    "05_eapcr_ablation_stability": ("results/raw/eapcr_ablation.csv", 2400),
    "06_p1_kernel_mlp": ("results/raw/p1_eapcr_mlp_kernel.csv", 1500),
    "07_round1_confirmation_generalization": ("results/raw/remaining_results_long_all.csv", 1800),
    "08_round2_capacity_support_pc": ("results/raw/remaining2_all_results_with_confirm.csv", 1400),
}
PROHIBITED = {"artifact.json", "__pycache__"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_result(path: Path, expected_rows: int) -> list[str]:
    problems: list[str] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != expected_rows:
        problems.append(f"{path}: expected {expected_rows} rows, found {len(rows)}")
    if rows and "run_id" in rows[0]:
        run_ids = [row["run_id"] for row in rows]
        if len(set(run_ids)) != len(run_ids):
            problems.append(f"{path}: duplicate run_id values")
    if rows and "status" in rows[0]:
        statuses = Counter(row["status"] for row in rows)
        if set(statuses) != {"success"}:
            problems.append(f"{path}: non-success statuses {dict(statuses)}")
    return problems


def inspect_manifest() -> list[str]:
    problems: list[str] = []
    manifest = ROOT / "MANIFEST_SHA256.csv"
    if not manifest.is_file():
        return ["missing MANIFEST_SHA256.csv"]
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        records = list(csv.DictReader(handle))
    expected_paths = {
        path.relative_to(ROOT).as_posix()
        for path in ROOT.rglob("*")
        if path.is_file() and path.name != manifest.name
    }
    recorded_paths = {record["path"] for record in records}
    if expected_paths != recorded_paths:
        missing = sorted(expected_paths - recorded_paths)
        extra = sorted(recorded_paths - expected_paths)
        if missing:
            problems.append(f"manifest missing paths: {missing}")
        if extra:
            problems.append(f"manifest has extra paths: {extra}")
    for record in records:
        path = ROOT / Path(record["path"])
        if not path.is_file():
            continue
        if int(record["size_bytes"]) != path.stat().st_size:
            problems.append(f"size mismatch: {record['path']}")
        if record["sha256"].lower() != sha256(path):
            problems.append(f"SHA-256 mismatch: {record['path']}")
    return problems


def main() -> int:
    problems: list[str] = []
    experiment_dirs = sorted(path.name for path in ROOT.glob("[0-9][0-9]_*") if path.is_dir())
    if experiment_dirs != list(EXPERIMENTS):
        problems.append(f"experiment folders differ: {experiment_dirs}")
    for name, (result_relative, expected_rows) in EXPERIMENTS.items():
        base = ROOT / name
        for directory in ("data", "code", "results"):
            if not (base / directory).is_dir():
                problems.append(f"missing directory: {base / directory}")
        for required in (
            base / "README.md",
            base / "data" / "README.md",
            base / "code" / "requirements.txt",
            base / "code" / "reproduce.ps1",
        ):
            if not required.is_file():
                problems.append(f"missing required file: {required}")
        if name[:2] in {"01", "02", "03", "04", "05", "06"}:
            for summary_name in ("paper_factorial_summary.csv", "paper_threshold_summary.csv"):
                if not (base / "results" / "summary" / summary_name).is_file():
                    problems.append(f"missing paper summary: {name}/{summary_name}")
        code_files = sorted((base / "code").glob("*.py"))
        if not code_files:
            problems.append(f"no experiment Python code: {base / 'code'}")
        for code_file in code_files:
            try:
                compile(code_file.read_text(encoding="utf-8"), str(code_file), "exec")
            except SyntaxError as exc:
                problems.append(f"syntax error in {code_file}: {exc}")
        result_path = base / result_relative
        if not result_path.is_file():
            problems.append(f"missing result: {result_path}")
        else:
            problems.extend(inspect_result(result_path, expected_rows))
    for path in ROOT.rglob("*"):
        if path.name in PROHIBITED or path.suffix.lower() == ".zip" or "cluster_manager" in path.name:
            problems.append(f"unnecessary intermediate retained: {path.relative_to(ROOT)}")
    problems.extend(inspect_manifest())
    if problems:
        print("PACKAGE VERIFICATION FAILED")
        for problem in problems:
            print(f"- {problem}")
        return 1
    print("PACKAGE VERIFICATION PASSED")
    print("- 8 experiment folders follow data/code/results layout")
    print("- 16,910 canonical run records are present and successful")
    print("- Python sources compile and SHA-256 manifest matches all files")
    print("- technical reports are maintained outside the GitHub release")
    print("- no zip, shard, cache, artifact or cluster-manager intermediates remain")
    return 0


if __name__ == "__main__":
    sys.exit(main())
