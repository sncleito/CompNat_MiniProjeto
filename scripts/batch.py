"""Usage: python scripts/batch.py --set pilot --methods nominal,ga --seeds 3 --jobs 4"""

import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

from rap import evaluate, operators
from rap.cli import load
from rap.methods import STOCHASTIC, append, execute


def done(path):
    if not Path(path).exists():
        return set()
    return {(r["instance"], r["method"], r["seed"]) for r in map(json.loads, open(path))}


def worker_init():
    evaluate.warmup()
    operators.warmup()


def task(args):
    path, method, seed, budget, params, history_dir = args
    inst = load(path)
    record, history = execute(inst, method, seed, budget, params)
    if history_dir and history:
        Path(history_dir, f"{inst.meta['name']}_{method}_{seed}.json").write_text(json.dumps(history))
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/instances/manifest.csv")
    parser.add_argument("--set", required=True)
    parser.add_argument("--methods", required=True)
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--budget-divisor", type=float, default=10.0)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--params", default="{}")
    parser.add_argument("--out")
    parser.add_argument("--history-dir")
    args = parser.parse_args()
    out = args.out or f"results/raw/{args.set}.jsonl"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    if args.history_dir:
        Path(args.history_dir).mkdir(parents=True, exist_ok=True)
    params = json.loads(args.params)
    finished = done(out)
    rows = [r for r in csv.DictReader(open(args.manifest)) if r["set"] == args.set]
    tasks = []
    for row in rows:
        budget = int(row["n"]) / args.budget_divisor
        for method in args.methods.split(","):
            for seed in range(args.seeds if method in STOCHASTIC else 1):
                if (row["name"], method, seed) not in finished:
                    tasks.append((row["path"], method, seed, budget, params.get(method, {}), args.history_dir))
    print(f"{len(tasks)} runs pending, {len(finished)} already done")
    with Pool(args.jobs, initializer=worker_init) as pool:
        for k, record in enumerate(pool.imap_unordered(task, tasks), 1):
            append(out, record)
            print(f"[{k}/{len(tasks)}] {record['instance']} {record['method']} s{record['seed']} -> {record['certified']}", flush=True)


if __name__ == "__main__":
    main()
