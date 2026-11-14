"""Usage: python -m scripts.batch --set pilot --methods nominal,ga --seeds 3 --jobs 4 [--match REGEX]"""

import argparse
import csv
import json
import os
import re
import signal
import sys
import traceback
from multiprocessing import Pool, Queue
from pathlib import Path

from rap import evaluate, operators
from rap.cli import load
from rap.methods import DISJOINT_ONLY, STOCHASTIC, append, execute


TIMEOUT_FACTOR = 3.0
TIMEOUT_EXTRA = 60.0


def expire(signum, frame):
    raise TimeoutError("run exceeded its hard time limit")


def done(path):
    path = Path(path)
    if not path.exists():
        return set()
    lines = path.read_text().splitlines()
    try:
        records = [json.loads(line) for line in lines]
    except json.JSONDecodeError:
        records = [json.loads(line) for line in lines[:-1]]
        path.write_text("".join(line + "\n" for line in lines[:-1]))
        print(f"dropped a truncated last line from {path}, that run will be repeated", flush=True)
    return {(r["instance"], r["method"], r["seed"]) for r in records}


def load_params(inline, path):
    params = json.loads(Path(path).read_text()) if path else {}
    for method, values in json.loads(inline).items():
        params.setdefault(method, {}).update(values)
    return params


def select(rows, kind):
    if kind == "all":
        return rows
    wanted = "1" if kind == "overlap" else "0"
    return [r for r in rows if r["overlap"] == wanted]


def plan(rows, methods, seeds, divisor, params, finished, history_dir, history_seeds, jobs=1):
    tasks = []
    for row in rows:
        budget = int(row["n"]) / divisor
        overlap = row["overlap"] == "1"
        for method in methods:
            if overlap and method in DISJOINT_ONLY:
                continue
            for seed in range(seeds if method in STOCHASTIC else 1):
                if (row["name"], method, seed) in finished:
                    continue
                keep = history_dir if seed < history_seeds else None
                tasks.append((row["path"], method, seed, budget, params.get(method, {}), keep, jobs))
    return tasks


def physical_cpus():
    cpus = set()
    for cpu in sorted(os.sched_getaffinity(0)):
        siblings = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text()
        first = int(siblings.replace("-", ",").split(",")[0])
        if first in os.sched_getaffinity(0):
            cpus.add(first)
    return sorted(cpus)


def worker_init(cpus):
    if cpus is not None:
        os.sched_setaffinity(0, {cpus.get_nowait()})
    evaluate.warmup()
    operators.warmup()


def task(args):
    path, method, seed, budget, params, history_dir, jobs = args
    signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, TIMEOUT_FACTOR * budget + TIMEOUT_EXTRA)
    try:
        inst = load(path)
        record, history = execute(inst, method, seed, budget, params)
    except Exception:
        return None, f"{Path(path).stem} {method} s{seed}\n{traceback.format_exc()}"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    record["jobs"] = jobs
    if history_dir and history:
        Path(history_dir, f"{inst.meta['name']}_{method}_{seed}.json").write_text(json.dumps(history))
    return record, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/instances/manifest.csv")
    parser.add_argument("--set", required=True)
    parser.add_argument("--methods", required=True)
    parser.add_argument("--instances", choices=["all", "disjoint", "overlap"], default="all")
    parser.add_argument("--match", default="")
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--budget-divisor", type=float, default=10.0)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--params", default="{}")
    parser.add_argument("--params-file")
    parser.add_argument("--out")
    parser.add_argument("--history-dir")
    parser.add_argument("--history-seeds", type=int, default=3)
    parser.add_argument("--pin", action="store_true")
    args = parser.parse_args()
    out = args.out or f"results/raw/{args.set}.jsonl"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    if args.history_dir:
        Path(args.history_dir).mkdir(parents=True, exist_ok=True)
    params = load_params(args.params, args.params_file)
    finished = done(out)
    rows = select([r for r in csv.DictReader(open(args.manifest)) if r["set"] == args.set], args.instances)
    rows = [r for r in rows if re.search(args.match, r["name"])]
    tasks = plan(rows, args.methods.split(","), args.seeds, args.budget_divisor, params, finished,
                 args.history_dir, args.history_seeds, args.jobs)
    print(f"{len(tasks)} runs pending, {len(finished)} already done, params {json.dumps(params)}", flush=True)
    failures = 0
    cpus = None
    if args.pin:
        free = physical_cpus()
        if len(free) < args.jobs:
            sys.exit(f"--pin needs {args.jobs} physical cores, found {len(free)}: {free}")
        cpus = Queue()
        for cpu in free[-args.jobs:]:
            cpus.put(cpu)
        print(f"pinned workers to cpus {free[-args.jobs:]}", flush=True)
    with Pool(args.jobs, initializer=worker_init, initargs=(cpus,)) as pool:
        for k, (record, error) in enumerate(pool.imap_unordered(task, tasks), 1):
            if error:
                failures += 1
                print(f"[{k}/{len(tasks)}] FAILED {error}", flush=True)
                continue
            append(out, record)
            print(f"[{k}/{len(tasks)}] {record['instance']} {record['method']} s{record['seed']} -> {record['certified']}", flush=True)
    if failures:
        sys.exit(f"{failures} runs failed, see FAILED lines above. Rerunning the same command retries only them.")


if __name__ == "__main__":
    main()
