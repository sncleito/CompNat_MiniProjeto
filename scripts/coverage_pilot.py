"""Usage: python -m scripts.coverage_pilot [--seeds 5] [--budget 20] [--plot-only]  (writes results/coverage, FIG_LANG=en|pt)

Pre-registered hypothesis: the gain of the decoder over the best cheap baseline (strict or averaged)
grows with the share of pairs covered by events. Supported if the median gain is at least 1% at the
highest coverage and does not decrease across levels, refuted otherwise."""

import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rap import evaluate, operators
from rap.generators import make
from rap.methods import execute
from scripts.realtime_pilot import write

N, K, GAMMA, ALPHA = 200, 20, 5, 1
LEVELS = [0.1, 0.2, 0.4, 0.6, 0.8]
FIRST_SEED = 300
CHEAP = ("strict", "averaged")
METHODS = ("nominal",) + CHEAP + ("milp", "ga", "decoder")
MIN_GAIN = 0.01
COLORS = {"nominal": "#7f7f7f", "strict": "#bcbd22", "averaged": "#8c564b", "milp": "#1f77b4", "ga": "#d62728", "decoder": "#2ca02c"}
OUT = Path("results/coverage")
PT = os.environ.get("FIG_LANG", "en") == "pt"
NAMES = {"nominal": "Nominal", "strict": "Estrito" if PT else "Strict", "averaged": "Médio" if PT else "Averaged",
         "milp": "MILP" if PT else "MILP", "ga": "GA" if PT else "GA", "decoder": "Decodificador" if PT else "Decoder"}


def collect(seeds, budget, params):
    rows = []
    for rho in LEVELS:
        for seed in seeds:
            inst = make("synthetic", N, K, GAMMA, ALPHA, False, seed, rho=rho)
            inst.meta["name"] = f"coverage_r{rho}_s{seed}"
            vulnerable = len(np.concatenate(inst.events)) / (N * N)
            for method in METHODS:
                record, _ = execute(inst, method, 0, budget, params.get(method, {}))
                rows.append({"rho": rho, "seed": seed, "covered": round(vulnerable, 4), "method": method,
                             "certified": record["certified"], "status": record.get("status"), "bound": record.get("bound")})
                print(f"rho {rho} seed {seed} {method:8s} W {record['certified']}", flush=True)
    write(OUT / "runs.csv", rows)
    return rows


def table(rows):
    return {(r["rho"], r["seed"], r["method"]): r["certified"] for r in rows}


def analyze(rows, seeds):
    w = table(rows)
    lines = ["# Coverage pilot", "", __doc__.split("\n\n", 1)[1], "",
             "Median gap to the best value found on each instance (%), and decoder gain over the best cheap baseline.", "",
             "| rho | Covered pairs | " + " | ".join(METHODS) + " | Decoder gain |",
             "|" + "---|" * (len(METHODS) + 3)]
    gains = []
    for rho in LEVELS:
        covered = np.median([r["covered"] for r in rows if r["rho"] == rho])
        cells = [f"{rho:g}", f"{covered:.0%}"]
        for method in METHODS:
            gaps = []
            for seed in seeds:
                best = min(v for (r, s, m), v in w.items() if r == rho and s == seed and v is not None)
                value = w[(rho, seed, method)]
                gaps.append(np.nan if value is None else 100 * (value - best) / best)
            cells.append(f"{np.nanmedian(gaps):.2f}" if not np.all(np.isnan(gaps)) else "none")
        gain = np.median([(min(w[(rho, s, m)] for m in CHEAP) - w[(rho, s, "decoder")]) / w[(rho, s, "decoder")] for s in seeds])
        gains.append(gain)
        cells.append(f"{100 * gain:+.2f}%")
        lines.append("| " + " | ".join(cells) + " |")
    supported = gains[-1] >= MIN_GAIN and all(b >= a for a, b in zip(gains, gains[1:]))
    lines += ["", f"Median gains: {', '.join(f'{100 * g:+.2f}%' for g in gains)}. Hypothesis {'SUPPORTED' if supported else 'REFUTED'}."]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def figure(rows, seeds):
    w = table(rows)
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    for method in METHODS:
        medians = []
        for rho in LEVELS:
            gaps = []
            for seed in seeds:
                best = min(v for (r, s, m), v in w.items() if r == rho and s == seed and v is not None)
                value = w[(rho, seed, method)]
                gaps.append(np.nan if value is None else 100 * (value - best) / best)
            medians.append(np.nanmedian(gaps) if not np.all(np.isnan(gaps)) else np.nan)
        ax.plot(LEVELS, medians, marker="o", color=COLORS[method], label=NAMES[method], linestyle="--" if method in ("nominal",) + CHEAP else "-")
    ax.set_xlabel("fração de pares coberta por eventos" if PT else "share of pairs covered by events (rho)")
    ax.set_ylabel("gap mediano ao melhor valor (%)" if PT else "median gap to best value (%)")
    ax.set_yscale("symlog", linthresh=0.1)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    fig.savefig(OUT / "coverage.pdf")
    fig.savefig(OUT / "coverage.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--budget", type=float, default=N / 10)
    parser.add_argument("--params-file", default="results/irace/best_params.json")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = list(range(FIRST_SEED, FIRST_SEED + args.seeds))
    if args.plot_only:
        rows = [{**r, "rho": float(r["rho"]), "seed": int(r["seed"]), "covered": float(r["covered"]),
                 "certified": float(r["certified"]) if r["certified"] else None} for r in csv.DictReader(open(OUT / "runs.csv"))]
        figure(rows, sorted({r["seed"] for r in rows}))
        return
    evaluate.warmup()
    operators.warmup()
    params = json.loads(Path(args.params_file).read_text()) if Path(args.params_file).exists() else {}
    rows = collect(seeds, args.budget, params)
    analyze(rows, seeds)
    figure(rows, seeds)


if __name__ == "__main__":
    main()
