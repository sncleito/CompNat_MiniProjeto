"""Usage: python -m scripts.upgrade_report --name upgrade  (reads results/raw/NAME.jsonl, writes results/NAME/summary.md)"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from scripts.analyze import holm

ABLATIONS = ["random_weights", "starts_ls", "subgradient"]
EXACT = ["milp", "milp_rsome", "gurobi", "gurobi_avg", "gurobi_dec"]
PAIRS = [("decoder", "gurobi"), ("decoder", "gurobi_avg"), ("gurobi_dec", "gurobi_avg"), ("gurobi_dec", "gurobi")]
HIGHS = [("decoder", "milp"), ("gurobi", "milp"), ("milp", "milp_rsome")]
TARGET = 0.001
ALPHA = 0.05


def load(raw):
    df = pd.DataFrame([json.loads(line) for line in raw.read_text().splitlines()])
    df["kind"] = np.where(df["instance"].str.contains("syn_"), "synthetic", "geometric")
    for column in ("bound", "status"):
        if column not in df:
            df[column] = np.nan
    return df


def compare(table, first, second):
    both = table[[first, second]].dropna()
    diff = both[second] - both[first]
    p = wilcoxon(both[first], both[second]).pvalue if (diff != 0).any() else 1.0
    return {"first": first, "second": second, "instances": len(both), "wins": int((diff > 0).sum()),
            "ties": int((diff == 0).sum()), "losses": int((diff < 0).sum()), "p": p}


def tests(table, pairs):
    rows = [compare(table, a, b) for a, b in pairs if a in table and b in table]
    for row, adjusted in zip(rows, holm(np.array([r["p"] for r in rows])) if rows else []):
        row["p_holm"] = adjusted
        row["better"] = bool(adjusted < ALPHA and row["wins"] > row["losses"])
    return rows


def gaps(df, table, methods, best, bound):
    lines = []
    for method in [m for m in methods if m in table]:
        runs = df[df["method"] == method]
        gap = 100 * (table[method] - best) / best
        to_bound = 100 * (table[method] - bound) / bound
        row = {"method": method, "runs": len(runs), "no solution": int(runs["certified"].isna().sum()),
               "proven optimal": int((runs["status"] == 0).sum()) if method in EXACT else "",
               "median gap %": round(float(gap.median()), 3)}
        for kind in ("geometric", "synthetic"):
            names = df.loc[df["kind"] == kind, "instance"].unique()
            row[f"{kind} %"] = round(float(gap[gap.index.isin(names)].median()), 3)
        row["gap to bound %"] = round(float(to_bound.median()), 3)
        lines.append(row)
    return pd.DataFrame(lines)


def time_to_target(df, best, history):
    rows = []
    for method in ["decoder", "gurobi", "gurobi_avg", "gurobi_dec"]:
        times, runs = [], 0
        for record in df[df["method"] == method].itertuples():
            path = history / f"{record.instance}_{method}_{record.seed}.json"
            if not path.exists():
                continue
            runs += 1
            goal = best[record.instance] * (1 + TARGET)
            reached = [h["time"] for h in json.loads(path.read_text()) if h["best"] <= goal]
            if reached:
                times.append(min(reached))
        if runs:
            rows.append({"method": method, "runs": runs, "reached": len(times),
                         "median time (s)": round(float(np.median(times)), 2) if times else ""})
    return pd.DataFrame(rows)


def cell(value):
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def block(title, frame):
    if not len(frame):
        return [f"## {title}", "", "no data", ""]
    header = ["| " + " | ".join(frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    rows = ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return [f"## {title}", "", *header, *rows, ""]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="upgrade")
    name = parser.parse_args().name
    out = Path("results", name)
    out.mkdir(parents=True, exist_ok=True)
    df = load(Path("results/raw", f"{name}.jsonl"))
    table = df.groupby(["instance", "method"])["certified"].median().unstack()
    best = df.groupby("instance")["certified"].min()
    bound = df.groupby("instance")["bound"].max()
    ablation = tests(table, [("decoder", m) for m in ABLATIONS])
    exact = tests(table, PAIRS)
    verdict = {(r["first"], r["second"]): r["better"] for r in ablation + exact}
    r1 = len(ablation) == len(ABLATIONS) and all(r["better"] for r in ablation)
    r2 = verdict.get(("gurobi_dec", "gurobi_avg"), False)
    r3 = verdict.get(("decoder", "gurobi_avg"), False)
    lines = ["# Upgrade experiment", "",
             f"{table.shape[0]} instances, budgets {', '.join(f'{b:g}' for b in sorted(df['budget'].unique()))} s, median over seeds per instance, paired Wilcoxon with Holm correction.",
             "Wins count instances where the first method has the lower certified worst case.", ""]
    lines += block("Ablations of the decoder", gaps(df, table, ["decoder"] + ABLATIONS, best, bound))
    lines += block("Decoder against each ablation", pd.DataFrame(ablation))
    lines += block("Exact and hybrid methods", gaps(df, table, ["decoder"] + EXACT, best, bound))
    lines += block("Paired comparisons", pd.DataFrame(exact))
    lines += block("HiGHS on one thread, not pre-registered", pd.DataFrame(tests(table, HIGHS)))
    lines += block(f"Time to reach {100 * TARGET:g}% of the best known value", time_to_target(df, best, Path("results/history", name)))
    lines += ["## Pre-registered decisions", "",
              f"- R1, the evolution strategy matters (decoder better than all three ablations): {'SUPPORTED' if r1 else 'NOT SUPPORTED'}",
              f"- R2, the decoder helps the exact solver (gurobi_dec better than gurobi_avg): {'SUPPORTED' if r2 else 'NOT SUPPORTED'}",
              f"- R3, the decoder stands alone (decoder better than gurobi_avg): {'SUPPORTED' if r3 else 'NOT SUPPORTED'}",
              f"- Venue: {'BRACIS' if r1 and (r2 or r3) else 'ENIAC, with the honest reframing'}", ""]
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
