"""Usage: python -m scripts.generate --set pilot|scale|tuning|tuning_overlap|main|overlap --out data/instances"""

import argparse
import csv
import math
import zlib
from pathlib import Path

from rap.generators import make

KINDS = ("synthetic", "geometric")


def budgets(K):
    return sorted({1, math.ceil(K / 4), math.ceil(K / 2)})


def grid(name):
    if name == "pilot":
        return [(kind, n, K, g, 3, False, 0) for kind in KINDS for n in (20, 40) for K in (5, 10) for g in (1, 2)]
    if name == "scale":
        return ([(kind, n, 20, 5, 3, False, 0) for kind in KINDS for n in (200, 400)]
                + [(kind, 100, 10, 3, 1, True, 0) for kind in KINDS])
    if name == "tuning":
        return [(kind, n, K, g, 3, False, 7) for kind in KINDS for n in (50, 100) for K in (5, 10, 20) for g in budgets(K)[:2]]
    if name == "tuning_overlap":
        return [(kind, n, K, g, 1, True, 7) for kind in KINDS for n in (50, 100) for K in (5, 10) for g in budgets(K)[:2]]
    if name == "main":
        return [(kind, n, K, g, a, False, i) for kind in KINDS for n in (50, 100, 200, 400) for K in (5, 10, 20)
                for g in budgets(K) for a in (1, 3) for i in range(3)]
    if name == "overlap":
        return [(kind, n, K, g, 1, True, i) for kind in KINDS for n in (50, 100, 200) for K in (5, 10)
                for g in budgets(K) for i in range(2)]
    raise ValueError(name)


def label(kind, n, K, g, alpha, overlap, index):
    return f"{kind[:3]}_n{n}_K{K}_G{g}_a{alpha}_{'ovl' if overlap else 'dis'}_i{index}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", required=True, choices=["pilot", "scale", "tuning", "tuning_overlap", "main", "overlap"])
    parser.add_argument("--out", default="data/instances")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.csv"
    rows = []
    if manifest.exists():
        rows = [r for r in csv.DictReader(manifest.open()) if r["set"] != args.set]
    for kind, n, K, g, alpha, overlap, index in grid(args.set):
        name = f"{args.set}_{label(kind, n, K, g, alpha, overlap, index)}"
        path = out / f"{name}.npz"
        seed = zlib.crc32(f"{name}:{args.set}".encode())
        if not path.exists():
            inst = make(kind, n, K, g, alpha, overlap, seed)
            inst.meta["name"] = name
            inst.save(path)
        rows.append({"name": name, "path": str(path), "set": args.set, "kind": kind, "n": n, "K": K,
                     "gamma": g, "alpha": alpha, "overlap": int(overlap), "seed": seed})
        print(name)
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
