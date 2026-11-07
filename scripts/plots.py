"""Usage: python -m scripts.plots --set main [--history-dir results/history/main]"""

import argparse
import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXCLUDED = {"random"}


def label(overlap, kind):
    return f"{kind}_{'overlap' if overlap else 'disjoint'}"


def gap_by_n(summary, out, set_name):
    summary = summary[~summary["method"].isin(EXCLUDED)]
    for (overlap, kind), block in summary.groupby(["overlap", "kind"]):
        figure, axis = plt.subplots(figsize=(6, 4))
        for method, series in block.groupby("method"):
            axis.plot(series["n"], 100 * series["mean"], marker="o", label=method)
        axis.set_xlabel("n")
        axis.set_ylabel("gap ao melhor valor conhecido (%)")
        axis.set_title(f"{label(overlap, kind)}: gap médio por n")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(out / f"{set_name}_gap_{label(overlap, kind)}.png", dpi=150)
        plt.close(figure)


def price(table, out, set_name):
    table = table[~table["method"].isin(EXCLUDED)]
    for (overlap, kind), block in table.groupby(["overlap", "kind"]):
        figure, axis = plt.subplots(figsize=(6, 4))
        for method, series in block.groupby("method"):
            curve = series.groupby("budget_ratio")["worst_reduction"].mean()
            axis.plot(curve.index, 100 * curve.values, marker="o", label=method)
        axis.set_xlabel("Γ/K")
        axis.set_ylabel("redução do pior caso vs. nominal (%)")
        axis.set_title(f"{label(overlap, kind)}: valor da robustez por Γ/K")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(out / f"{set_name}_robustness_{label(overlap, kind)}.png", dpi=150)
        plt.close(figure)


def convergence(history_dir, out, set_name):
    files = sorted(Path(history_dir).glob("*.json"))
    if not files:
        return
    instance = files[0].stem.rsplit("_", 2)[0]
    figure, axis = plt.subplots(figsize=(6, 4))
    for path in files:
        if path.stem.rsplit("_", 2)[0] != instance:
            continue
        history = json.loads(path.read_text())
        key = "best" if "best" in history[0] else "best_certified"
        axis.plot([h["time"] for h in history], [h[key] for h in history], label=path.stem[len(instance) + 1:])
    axis.set_xlabel("tempo (s)")
    axis.set_ylabel("melhor pior caso")
    axis.set_title(instance)
    axis.grid(alpha=0.3)
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(out / f"{set_name}_convergence.png", dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", required=True)
    parser.add_argument("--history-dir")
    args = parser.parse_args()
    out = Path("results/figs")
    out.mkdir(parents=True, exist_ok=True)
    tables = Path("results/tables")
    gap_by_n(pd.read_csv(tables / f"{args.set}_gap_summary.csv"), out, args.set)
    price_path = tables / f"{args.set}_price_of_robustness.csv"
    if price_path.exists():
        price(pd.read_csv(price_path), out, args.set)
    if args.history_dir:
        convergence(args.history_dir, out, args.set)


if __name__ == "__main__":
    main()
