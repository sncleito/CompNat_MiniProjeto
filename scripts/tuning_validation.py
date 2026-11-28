"""Usage: python -m scripts.tuning_validation [--seeds 5] [--jobs 6] [--budget-divisor 10]  (writes results/validation)

Default versus tuned configuration of each tuned method, on held-out test instances never used in tuning."""

import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from rap import evaluate, operators
from rap.cli import load
from rap.methods import execute

FIRST_SEED = 1000
SELECTIONS = {
    "ga": {"set": "main", "n": "200", "alpha": "3"},
    "decoder": {"set": "main", "n": "200", "alpha": "3"},
    "coevo": {"set": "overlap", "n": "100"},
}
OUT = Path("results/validation")


def instances(method, manifest):
    rows = list(csv.DictReader(open(manifest)))
    chosen = [r for r in rows if all(r[key] == value for key, value in SELECTIONS[method].items()) and r["name"].endswith("_i0")]
    return [f"data/instances/{r['name']}.npz" for r in chosen]


def worker_init():
    evaluate.warmup()
    operators.warmup()


def task(args):
    path, method, label, params, seed, divisor = args
    inst = load(path)
    record, _ = execute(inst, method, seed, inst.n / divisor, params)
    return {"instance": Path(path).stem, "method": method, "config": label, "seed": seed, "certified": record["certified"]}


def summarize(rows):
    lines = ["# Validation of the parameter tuning", "",
             "Median over seeds per instance, then compared across instances (paired Wilcoxon, two-sided).", "",
             "| Method | Instances | Tuned better | Ties | Default better | Median improvement | p |", "|---|---|---|---|---|---|---|"]
    for method in sorted({r["method"] for r in rows}):
        table = {}
        for r in rows:
            if r["method"] == method:
                table.setdefault(r["instance"], {}).setdefault(r["config"], []).append(r["certified"])
        default = np.array([np.median(v["default"]) for v in table.values()])
        tuned = np.array([np.median(v["tuned"]) for v in table.values()])
        diff = default - tuned
        p = wilcoxon(default, tuned).pvalue if np.any(diff != 0) else 1.0
        improvement = 100 * np.median(diff / default)
        lines.append(f"| {method} | {len(diff)} | {(diff > 0).sum()} | {(diff == 0).sum()} | {(diff < 0).sum()} | {improvement:+.2f}% | {p:.4f} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--params-file", default="results/irace/best_params.json")
    parser.add_argument("--manifest", default="data/instances/manifest.csv")
    parser.add_argument("--budget-divisor", type=float, default=10.0)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tuned = json.loads(Path(args.params_file).read_text())
    tasks = []
    for method in SELECTIONS:
        if method not in tuned:
            print(f"{method}: no tuned configuration in {args.params_file}, skipped")
            continue
        for path in instances(method, args.manifest):
            for seed in range(FIRST_SEED, FIRST_SEED + args.seeds):
                tasks.append((path, method, "default", {}, seed, args.budget_divisor))
                tasks.append((path, method, "tuned", tuned[method], seed, args.budget_divisor))
    print(f"{len(tasks)} runs", flush=True)
    with Pool(args.jobs, initializer=worker_init) as pool:
        rows = []
        for k, row in enumerate(pool.imap_unordered(task, tasks), 1):
            rows.append(row)
            print(f"[{k}/{len(tasks)}] {row['instance']} {row['method']} {row['config']} s{row['seed']} -> {row['certified']}", flush=True)
    with open(OUT / "runs.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows)


if __name__ == "__main__":
    main()
