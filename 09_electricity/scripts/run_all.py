from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    "load": ROOT / "load_prediction" / "code" / "load_experiments.py",
    "price": ROOT / "price_prediction" / "code" / "price_experiments.py",
}


def command(script: Path, args: argparse.Namespace) -> list[str]:
    cmd = [sys.executable, str(script), "--seeds", args.seeds]
    if args.config:
        cmd.extend(["--only", args.config])
    if args.force:
        cmd.append("--force")
    return cmd


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the packaged load and price experiments reproducibly."
    )
    parser.add_argument("--task", choices=["both", "load", "price"], default="both")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--config", default="", help="Comma-separated config names")
    parser.add_argument("--force", action="store_true", help="Replace requested rows")
    parser.add_argument("--parallel", action="store_true")
    parser.add_argument("--load-device", default="")
    parser.add_argument("--price-device", default="")
    args = parser.parse_args()

    selected = list(TASKS) if args.task == "both" else [args.task]
    if args.parallel and selected == ["load", "price"]:
        if not args.load_device or not args.price_device:
            parser.error("Parallel runs require --load-device and --price-device.")
        if args.load_device == args.price_device:
            parser.error("Parallel load and price runs require different CUDA devices.")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = ROOT / "results" / "run_logs" / stamp
    log_dir.mkdir(parents=True, exist_ok=True)
    processes: list[tuple[str, subprocess.Popen[bytes], object]] = []

    for task in selected:
        env = os.environ.copy()
        device = args.load_device if task == "load" else args.price_device
        if device:
            env["CUDA_VISIBLE_DEVICES"] = device
        log_path = log_dir / f"{task}.log"
        handle = log_path.open("wb")
        cmd = command(TASKS[task], args)
        print(f"START {task}: {' '.join(cmd)}")
        print(f"LOG   {log_path}")
        if args.parallel and len(selected) > 1:
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=handle,
                                    stderr=subprocess.STDOUT)
            processes.append((task, proc, handle))
        else:
            completed = subprocess.run(cmd, cwd=ROOT, env=env, stdout=handle,
                                       stderr=subprocess.STDOUT, check=False)
            handle.close()
            if completed.returncode:
                print(f"FAILED {task}: exit={completed.returncode}")
                return completed.returncode
            print(f"DONE  {task}")

    status = 0
    for task, proc, handle in processes:
        code = proc.wait()
        handle.close()
        print(f"{'DONE' if code == 0 else 'FAILED'} {task}: exit={code}")
        status = status or code
    return status


if __name__ == "__main__":
    raise SystemExit(main())
