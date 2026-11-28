"""Usage: python -m scripts.analyze --set pilot  (reads results/raw/<set>.jsonl, writes results/tables/<set>_*.csv)"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

REFERENCES = ("ga", "decoder", "coevo")
EXACT_REPORT = {"ga", "nested", "decoder", "coevo", "random", "milp"}
TOLERANCE = 1e-4
EVENTS = {0: "disjoint events", 1: "overlapping events"}


def load(set_name, manifest):
    raw = pd.DataFrame([json.loads(line) for line in open(f"results/raw/{set_name}.jsonl")])
    meta = pd.read_csv(manifest).rename(columns={"name": "instance"})
    return raw.merge(meta[["instance", "kind", "n", "K", "gamma", "alpha", "overlap"]], on="instance")


def holm(pvalues):
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues))
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(pvalues) - rank) * pvalues[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def per_instance(df):
    keys = ["instance", "overlap", "kind", "n", "K", "gamma", "alpha", "method"]
    table = df.groupby(keys).agg(certified=("certified", "median"), best=("certified", "min"),
                                 nominal_cost=("nominal_cost", "median"),
                                 time_to_best=("time_to_best", "median"), runs=("seed", "count")).reset_index()
    best_known = df.groupby("instance")["certified"].min().rename("best_known")
    table = table.merge(best_known, on="instance")
    if "bound" in df:
        bound = df.groupby("instance")["bound"].max().rename("bound")
        table = table.merge(bound, on="instance", how="left")
        table["gap_bound"] = (table["certified"] - table["bound"]) / table["bound"]
    table["gap_best"] = (table["certified"] - table["best_known"]) / table["best_known"]
    return table


def price_of_robustness(table):
    if "nominal" not in set(table["method"]):
        return None
    nominal = table[table["method"] == "nominal"][["instance", "nominal_cost", "certified"]]
    nominal = nominal.rename(columns={"nominal_cost": "cost_nominal", "certified": "worst_nominal"})
    merged = table.merge(nominal, on="instance")
    merged["cost_increase"] = (merged["nominal_cost"] - merged["cost_nominal"]) / merged["cost_nominal"]
    merged["worst_reduction"] = (merged["worst_nominal"] - merged["certified"]) / merged["worst_nominal"]
    merged["budget_ratio"] = merged["gamma"] / merged["K"]
    keys = ["overlap", "kind", "K", "gamma", "budget_ratio", "method"]
    return merged.groupby(keys)[["cost_increase", "worst_reduction"]].mean().reset_index()


def tests(table):
    rows = []
    wide = table.pivot_table(index=["overlap", "kind", "n", "instance"], columns="method", values="certified")
    for (overlap, kind, n), block in wide.groupby(level=["overlap", "kind", "n"]):
        for reference in REFERENCES:
            if reference not in block:
                continue
            for other in block.columns:
                if other == reference:
                    continue
                pair = block[[reference, other]].dropna()
                diff = pair[reference] - pair[other]
                if len(diff) == 0:
                    continue
                if len(diff) < 2 or np.all(diff == 0):
                    p = 1.0
                else:
                    p = float(wilcoxon(diff).pvalue)
                rows.append({"overlap": overlap, "kind": kind, "n": n, "reference": reference, "other": other, "instances": len(diff),
                             "wins": int((diff < 0).sum()), "ties": int((diff == 0).sum()),
                             "losses": int((diff > 0).sum()), "p": p})
    result = pd.DataFrame(rows)
    if len(result):
        result["p_holm"] = np.nan
        for reference, idx in result.groupby("reference").groups.items():
            result.loc[idx, "p_holm"] = holm(result.loc[idx, "p"].to_numpy())
    return result


def sanity(df):
    rows = []
    for method, block in df.groupby("method"):
        solved = block["certified"].notna()
        row = {"method": method, "runs": len(block), "without_solution": int((~solved).sum())}
        if "reported" in block and block["reported"].notna().any():
            both = block[solved & block["reported"].notna()]
            gap = (both["reported"] - both["certified"]) / both["certified"].abs().clip(lower=1)
            proven = both["status"].fillna(0) == 0 if "status" in both else True
            row["reported_below_certified"] = int((gap < -TOLERANCE).sum())
            row["reported_above_certified"] = int(((gap > TOLERANCE) & proven).sum())
        if "status" in block:
            for status, count in block["status"].dropna().astype(int).value_counts().items():
                row[f"status_{status}"] = int(count)
        rows.append(row)
    table = pd.DataFrame(rows).fillna(0)
    problems = []
    for row in rows:
        if row.get("reported_below_certified"):
            problems.append(f"{row['method']}: {row['reported_below_certified']} runs report a value below the certified worst case")
        if row["method"] in EXACT_REPORT and row.get("reported_above_certified"):
            problems.append(f"{row['method']}: {row['reported_above_certified']} runs report a value above the certified worst case")
        if row["without_solution"]:
            problems.append(f"{row['method']}: {row['without_solution']} runs without a solution")
    return table, problems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", required=True)
    parser.add_argument("--manifest", default="data/instances/manifest.csv")
    args = parser.parse_args()
    out = Path("results/tables")
    out.mkdir(parents=True, exist_ok=True)
    df = load(args.set, args.manifest)
    table = per_instance(df)
    summary = table.groupby(["overlap", "kind", "n", "method"])["gap_best"].agg(["mean", "max"]).reset_index()
    table.to_csv(out / f"{args.set}_per_instance.csv", index=False)
    summary.to_csv(out / f"{args.set}_gap_summary.csv", index=False)
    price = price_of_robustness(table)
    price_path = out / f"{args.set}_price_of_robustness.csv"
    if price is None:
        price_path.unlink(missing_ok=True)
        print("price of robustness skipped: run the nominal method on this set to get the reference", file=sys.stderr)
    else:
        price.to_csv(price_path, index=False)
    tests(table).to_csv(out / f"{args.set}_wilcoxon.csv", index=False)
    checks, problems = sanity(df)
    checks.to_csv(out / f"{args.set}_sanity.csv", index=False)
    for overlap, block in summary.groupby("overlap"):
        pivot = block.pivot_table(index=["kind", "n"], columns="method", values="mean")
        print(f"mean gap to best known value (%), {EVENTS[int(overlap)]}")
        print((100 * pivot).round(2).to_string())
        print()
    print("sanity checks:", "ok" if not problems else "")
    for problem in problems:
        print(f"  WARNING {problem}")


if __name__ == "__main__":
    main()
