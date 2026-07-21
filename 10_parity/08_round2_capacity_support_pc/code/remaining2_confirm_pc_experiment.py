#!/usr/bin/env python3
import argparse
import csv

import remaining2_eapcr_experiments as base


RUN_FIELDS = base.RUN_FIELDS
RESULT_FIELDS = base.RESULT_FIELDS
CONFIRM_CONFIG = base.ROOT / "run_config_confirm.csv"


def write_csv(path, rows, fieldnames):
    base.write_csv(path, rows, fieldnames)


def append_csv(path, row, fieldnames):
    base.append_csv(path, row, fieldnames)


def build_confirm_rows():
    rows = []
    run_index = 0
    pc_aligned = [p for p in base.support_positions_existing() if p["position_type"] == "paired_dispersed"]
    for pos in pc_aligned:
        for seed in range(305, 310):
            for arch, variants in [
                ("full", [
                    ("full_designed_pc", "full", "designed_pc", "designed", ""),
                    ("full_no_pc", "no_pc", "none", "none", ""),
                    ("full_duplicate_original", "duplicate_original", "duplicate", "none", ""),
                    ("full_deep_no_pc", "deep_no_pc", "none", "none", ""),
                ]),
                ("interaction", [
                    ("interaction_designed_pc", "interaction_only", "designed_pc", "designed", ""),
                    ("interaction_no_pc", "interaction_no_pc", "none", "none", ""),
                    ("interaction_duplicate_original", "interaction_duplicate_original", "duplicate", "none", ""),
                    ("interaction_deep_no_pc", "interaction_deep_no_pc", "none", "none", ""),
                ]),
            ]:
                for name, ev, pid, ptype, pseed in variants:
                    run_index = base.add(rows, run_index, "exp3_pc_causal_confirm", pos, 10000, seed, name, 3, ev, arch, pid, ptype, pseed)
                for r in [0, 1, 2]:
                    pseed = 9000 + int(pos["position_set_id"]) * 10 + r
                    run_index = base.add(
                        rows,
                        run_index,
                        "exp3_pc_causal_confirm",
                        pos,
                        10000,
                        seed,
                        f"{arch}_random_pc{r}",
                        3,
                        "full" if arch == "full" else "interaction_only",
                        arch,
                        f"random_pc{r}",
                        "random",
                        pseed,
                    )
    for idx, row in enumerate(rows):
        row["run_id"] = f"rem2c_{idx:06d}"
    return rows


def prepare():
    base.base_x()
    base.coverage_rows()
    if not CONFIRM_CONFIG.exists():
        write_csv(CONFIRM_CONFIG, build_confirm_rows(), RUN_FIELDS)
    base.environment_snapshot() if hasattr(base, "environment_snapshot") else None


def load_runs():
    with open(CONFIRM_CONFIG, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def done_ids(path):
    return base.done_ids(path)


def run_one(row):
    return base.run_one(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--output", default="results_remaining2_confirm.csv")
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    print(f"Root: {base.ROOT}")
    print(f"Device: {base.DEVICE}")
    prepare()
    runs = load_runs()
    print(f"Prepared {len(runs)} confirm runs")
    if args.prepare_only:
        return
    result_file = base.RESULT_DIR / args.output
    done = done_ids(result_file)
    selected = []
    for r in runs:
        key = int(r["run_id"].split("_")[1])
        if key % args.shard_count == args.shard_index:
            selected.append(r)
    print(f"Selected {len(selected)} done={sum(1 for r in selected if r['run_id'] in done)} remaining={sum(1 for r in selected if r['run_id'] not in done)} shard={args.shard_index}/{args.shard_count}", flush=True)
    for j, row in enumerate(selected):
        if row["run_id"] in done:
            continue
        print(f"[{j+1}/{len(selected)}] {row['run_id']} {row['experiment']} {row['model_variant']} pos={row['position_set_id']} seed={row['model_seed']}", flush=True)
        res = run_one(row)
        append_csv(result_file, res, RESULT_FIELDS)
        print(f"  -> val={float(res['val_acc']):.4f} test={float(res['test_acc']):.4f} status={res['status']} time={res['train_time_sec']}", flush=True)


if __name__ == "__main__":
    main()
