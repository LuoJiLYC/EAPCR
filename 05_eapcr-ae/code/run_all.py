"""Run the complete EAPCR-AE comparison with the documented protocol."""

from pathlib import Path
import argparse
import hashlib
import os
import shutil
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA = PROJECT_ROOT / "data" / "Erhai_1230.csv"
EXPECTED_DATA_SHA256 = (
    "f3761f16b0e09662971cab8f7952565e4b8746841174a8095e428dfb0401baf8"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_command(name, command, cwd, environment):
    print(f"\n[{name}] cwd={cwd}", flush=True)
    print(f"[{name}] command={' '.join(command)}", flush=True)
    completed = subprocess.run(command, cwd=cwd, env=environment, check=False)
    if completed.returncode:
        raise RuntimeError(f"{name} failed with exit code {completed.returncode}")
    print(f"[{name}] complete", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--methods",
        default="traditional,gdn,mlp_ae,eapcr_ae",
        help="Comma-separated subset of traditional,gdn,mlp_ae,eapcr_ae",
    )
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()

    requested = [item.strip() for item in args.methods.split(",") if item.strip()]
    allowed = {"traditional", "gdn", "mlp_ae", "eapcr_ae"}
    unknown = sorted(set(requested) - allowed)
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}")

    data_hash = sha256(DATA)
    if data_hash != EXPECTED_DATA_SHA256:
        raise RuntimeError(
            f"Dataset hash mismatch: expected {EXPECTED_DATA_SHA256}, got {data_hash}"
        )

    environment = os.environ.copy()
    environment["MPLBACKEND"] = "Agg"
    environment["CUDA_VISIBLE_DEVICES"] = args.gpu
    environment["PYTHONHASHSEED"] = "42"
    environment["PYTHONDONTWRITEBYTECODE"] = "1"

    commands = {
        "traditional": (
            [sys.executable, "main.py"],
            PROJECT_ROOT / "code" / "traditional",
        ),
        "gdn": (
            [sys.executable, "main_erhai.py", "-device", "cpu"],
            PROJECT_ROOT / "code" / "gdn",
        ),
        "mlp_ae": (
            [sys.executable, "main.py"],
            PROJECT_ROOT / "code" / "mlp_ae",
        ),
        "eapcr_ae": (
            [sys.executable, "main.py"],
            PROJECT_ROOT / "code" / "eapcr_ae",
        ),
    }

    for method in requested:
        if method == "gdn":
            run_command(
                "gdn_prepare",
                [sys.executable, "prepare_erhai.py"],
                PROJECT_ROOT / "code" / "gdn",
                environment,
            )
        command, cwd = commands[method]
        run_command(method, command, cwd, environment)
        if method == "gdn":
            shutil.rmtree(PROJECT_ROOT / "code" / "gdn" / "data", ignore_errors=True)

    summary_command = [
        sys.executable,
        str(PROJECT_ROOT / "code" / "summarize_results.py"),
    ]
    if not args.no_verify and set(requested) == allowed:
        summary_command.append("--verify")
    run_command("summary", summary_command, PROJECT_ROOT, environment)
    print("\nReproduction complete.")


if __name__ == "__main__":
    main()
