from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path


DEFAULT_MODELS_PYTHON = Path("/data/anaconda3/envs/modelspackage/bin/python")
DEFAULT_TABPFN_PYTHON = Path("/data/anaconda3/envs/tabpfn/bin/python")


@dataclass(frozen=True)
class Job:
    task: str
    model_dir: str
    script: Path
    python: Path

    @property
    def key(self) -> str:
        return f"{self.task}/{self.model_dir}"


def discover_jobs(
    root: Path, models_python: Path, tabpfn_python: Path
) -> tuple[list[Job], list[Job], list[Job]]:
    baseline_jobs: list[Job] = []
    tabpfn_jobs: list[Job] = []
    eapcr_jobs: list[Job] = []
    task_dirs = sorted(path for path in root.iterdir() if path.is_dir() and path.name[:2].isdigit())
    for task_dir in task_dirs:
        for model_dir in ("01_ml", "02_catboost", "03_xgboost", "04_lightgbm"):
            scripts = sorted((task_dir / model_dir).glob("*.py"))
            if len(scripts) != 1:
                raise RuntimeError(f"Expected one script in {task_dir / model_dir}, found {scripts}")
            baseline_jobs.append(Job(task_dir.name, model_dir, scripts[0], models_python))

        tabpfn_scripts = sorted((task_dir / "05_tabpfn").glob("*.py"))
        if len(tabpfn_scripts) != 1:
            raise RuntimeError(f"Expected one TabPFN script in {task_dir / '05_tabpfn'}")
        tabpfn_jobs.append(Job(task_dir.name, "05_tabpfn", tabpfn_scripts[0], tabpfn_python))

        eapcr_script = task_dir / "06_eapcr" / "main.py"
        if not eapcr_script.exists():
            raise RuntimeError(f"Missing {eapcr_script}")
        eapcr_jobs.append(Job(task_dir.name, "06_eapcr", eapcr_script, models_python))

    if (len(baseline_jobs), len(tabpfn_jobs), len(eapcr_jobs)) != (88, 22, 22):
        raise RuntimeError(
            "Unexpected job counts: "
            f"baseline={len(baseline_jobs)}, tabpfn={len(tabpfn_jobs)}, eapcr={len(eapcr_jobs)}"
        )
    return baseline_jobs, tabpfn_jobs, eapcr_jobs


class Runner:
    def __init__(self, root: Path, work_dir: Path, resume: bool) -> None:
        self.root = root
        self.work_dir = work_dir
        self.log_dir = work_dir / "rerun_logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.status_path = work_dir / "run_status.jsonl"
        self.summary_path = work_dir / "run_summary.json"
        self.lock = threading.Lock()
        self.completed = self._read_completed() if resume else set()
        if not resume:
            self.status_path.write_text("", encoding="utf-8")

    def _read_completed(self) -> set[str]:
        completed: set[str] = set()
        if not self.status_path.exists():
            return completed
        for line in self.status_path.read_text(encoding="utf-8").splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("event") == "done" and event.get("returncode") == 0:
                completed.add(str(event["job"]))
        return completed

    def record(self, **event: object) -> None:
        event["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        line = json.dumps(event, ensure_ascii=False)
        with self.lock:
            with self.status_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
            print(line, flush=True)

    def run_job(self, job: Job, worker: str, gpu: str | None = None) -> int:
        if job.key in self.completed:
            self.record(event="skip", job=job.key, worker=worker, reason="resume")
            return 0

        log_path = self.log_dir / f"{job.task}__{job.model_dir}.out"
        env = os.environ.copy()
        env.update(
            {
                "MPLBACKEND": "Agg",
                "PYTHONUNBUFFERED": "1",
                "OMP_NUM_THREADS": "8",
                "MKL_NUM_THREADS": "8",
                "OPENBLAS_NUM_THREADS": "8",
                "NUMEXPR_NUM_THREADS": "8",
            }
        )
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = gpu

        start = time.monotonic()
        self.record(event="start", job=job.key, worker=worker, gpu=gpu, log=str(log_path))
        with log_path.open("w", encoding="utf-8") as log_handle:
            process = subprocess.run(
                [str(job.python), job.script.name],
                cwd=job.script.parent,
                env=env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
        duration = round(time.monotonic() - start, 3)
        self.record(
            event="done",
            job=job.key,
            worker=worker,
            gpu=gpu,
            returncode=process.returncode,
            duration_seconds=duration,
            log=str(log_path),
        )
        return process.returncode

    def worker_loop(self, jobs: queue.Queue[Job], worker: str, gpu: str | None = None) -> None:
        while True:
            try:
                job = jobs.get_nowait()
            except queue.Empty:
                return
            try:
                self.run_job(job, worker=worker, gpu=gpu)
            finally:
                jobs.task_done()

    def finalize(self, expected: int) -> None:
        events = []
        for line in self.status_path.read_text(encoding="utf-8").splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        latest_done: dict[str, dict[str, object]] = {}
        for event in events:
            if event.get("event") == "done":
                latest_done[str(event["job"])] = event
        succeeded = sorted(key for key, event in latest_done.items() if event.get("returncode") == 0)
        failed = sorted(key for key, event in latest_done.items() if event.get("returncode") != 0)
        summary = {
            "expected_script_jobs": expected,
            "completed_script_jobs": len(latest_done),
            "succeeded_script_jobs": len(succeeded),
            "failed_script_jobs": len(failed),
            "failed_jobs": failed,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        self.summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False), flush=True)


def fill_queue(jobs: list[Job]) -> queue.Queue[Job]:
    result: queue.Queue[Job] = queue.Queue()
    for job in jobs:
        result.put(job)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--work-dir", type=Path, default=Path(__file__).resolve().parent.parent / "work")
    parser.add_argument(
        "--models-python",
        type=Path,
        default=Path(os.getenv("MODELSPACKAGE_PYTHON", str(DEFAULT_MODELS_PYTHON))),
    )
    parser.add_argument(
        "--tabpfn-python",
        type=Path,
        default=Path(os.getenv("TABPFN_PYTHON", str(DEFAULT_TABPFN_PYTHON))),
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    work_dir = args.work_dir.resolve()
    for executable in (args.models_python, args.tabpfn_python):
        if not executable.exists():
            raise FileNotFoundError(f"Python executable not found: {executable}")
    baseline_jobs, tabpfn_jobs, eapcr_jobs = discover_jobs(
        root, args.models_python.resolve(), args.tabpfn_python.resolve()
    )
    runner = Runner(root, work_dir=work_dir, resume=args.resume)

    baseline_queue = fill_queue(baseline_jobs)
    tabpfn_queue = fill_queue(tabpfn_jobs)
    eapcr_queue = fill_queue(eapcr_jobs)
    threads = [
        threading.Thread(target=runner.worker_loop, args=(baseline_queue, "baseline-0"), daemon=False),
        threading.Thread(target=runner.worker_loop, args=(baseline_queue, "baseline-1"), daemon=False),
        threading.Thread(target=runner.worker_loop, args=(tabpfn_queue, "tabpfn-0"), daemon=False),
        threading.Thread(target=runner.worker_loop, args=(eapcr_queue, "eapcr-gpu0", "0"), daemon=False),
        threading.Thread(target=runner.worker_loop, args=(eapcr_queue, "eapcr-gpu1", "1"), daemon=False),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    expected = len(baseline_jobs) + len(tabpfn_jobs) + len(eapcr_jobs)
    runner.finalize(expected)
    summary = json.loads(runner.summary_path.read_text(encoding="utf-8"))
    return 0 if summary["failed_script_jobs"] == 0 and summary["succeeded_script_jobs"] == expected else 1


if __name__ == "__main__":
    raise SystemExit(main())
