from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import time
from pathlib import Path


TASK_DIRS = {
    "BandgapReg": "20_BandgapReg",
    "Coercive": "22_Coercive",
}
ENV_FIELDS = {
    "global_bins": "EAPCR_GLOBAL_BINS",
    "embed_dim": "EAPCR_EMBED_DIM",
    "dropout_prob": "EAPCR_DROPOUT",
    "epochs": "EAPCR_EPOCHS",
    "batch_size": "EAPCR_BATCH_SIZE",
    "learning_rate": "EAPCR_LR",
    "weight_decay": "EAPCR_WEIGHT_DECAY",
    "cnn_kernel_size": "EAPCR_KERNEL_SIZE",
    "cnn_out_channels": "EAPCR_CNN_CHANNELS",
    "mlp_hidden": "EAPCR_MLP_HIDDEN",
    "patience": "EAPCR_PATIENCE",
}


def read_trials(path: Path, task: str, selected_only: bool) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["task"] == task]
    if selected_only:
        rows = [row for row in rows if row.get("selected_final", "").lower() == "true"]
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Re-run the recorded BandgapReg/Coercive EAPCR search.")
    parser.add_argument("task", choices=sorted(TASK_DIRS))
    parser.add_argument("--trials", type=Path, default=Path("../report/eapcr_tuning_results.csv"))
    parser.add_argument("--python", type=Path, default=Path("/data/anaconda3/envs/modelspackage/bin/python"))
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--output-dir", type=Path, default=Path("../work/tuning"))
    parser.add_argument("--selected-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    code_root = Path(__file__).resolve().parent
    task_dir = code_root / TASK_DIRS[args.task] / "06_eapcr"
    trials = read_trials(args.trials.resolve(), args.task, args.selected_only)
    if not trials:
        raise RuntimeError("No matching tuning trials were found")
    if not args.python.exists():
        raise FileNotFoundError(args.python)

    output_root = args.output_dir.resolve() / args.task
    completed: list[dict[str, object]] = []
    for index, row in enumerate(trials, start=1):
        trial_id = row["trial_id"]
        trial_dir = output_root / trial_id
        summary_path = trial_dir / "summary_metrics.json"
        if args.resume and summary_path.exists():
            print(f"SKIP {index}/{len(trials)} {trial_id}", flush=True)
        else:
            trial_dir.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            env.update(
                {
                    "CUDA_VISIBLE_DEVICES": args.gpu,
                    "EAPCR_OUTPATH": str(trial_dir),
                    "EAPCR_VERBOSE": "0",
                    "EAPCR_SAVE_PLOTS": "0",
                }
            )
            for field, env_name in ENV_FIELDS.items():
                value = row.get(field, "")
                if value != "":
                    env[env_name] = value
            started = time.monotonic()
            with (trial_dir / "run.log").open("w", encoding="utf-8") as log:
                process = subprocess.run(
                    [str(args.python.resolve()), "main.py"],
                    cwd=task_dir,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
            (trial_dir / "run_status.json").write_text(
                json.dumps(
                    {
                        "returncode": process.returncode,
                        "elapsed_seconds": round(time.monotonic() - started, 3),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            if process.returncode:
                print(f"FAIL {index}/{len(trials)} {trial_id}", flush=True)
                continue
        if summary_path.exists():
            completed.append(json.loads(summary_path.read_text(encoding="utf-8")))
            print(f"DONE {index}/{len(trials)} {trial_id}", flush=True)

    (output_root / "completed_trials.json").write_text(
        json.dumps(completed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return 0 if len(completed) == len(trials) else 1


if __name__ == "__main__":
    raise SystemExit(main())
