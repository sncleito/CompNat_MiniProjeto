"""Usage: python -m scripts.realtime_pilot [--seeds 10] [--budgets 0.25,0.5,1,2,5,10]  (writes results/realtime)"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import scripts.engagement as engagement
from rap import evaluate, operators
from rap.methods import execute

N, GROUP, GAMMA = 200, 10, 5
STRETCHED = 0.03
SELECTION_SEEDS = range(3)
FIRST_TEST_SEED = 100
BASELINES = ("nominal", "strict", "averaged")
SEARCHERS = ("milp", "ga", "decoder")
REGIMES = [
    ("R1 defaults", engagement.Kinematics()),
    ("R2 tighter sectors", engagement.Kinematics(cluster=0.1)),
    ("R3 tighter sectors, faster cruise", engagement.Kinematics(cluster=0.1, speed=(0.7, 0.9))),
    ("R4 very tight sectors, faster cruise", engagement.Kinematics(cluster=0.05, speed=(0.7, 0.9))),
    ("R5 R3 with closer intruders", engagement.Kinematics(cluster=0.1, speed=(0.7, 0.9), radius=(1.2, 1.8))),
]
COLORS = {"nominal": "#7f7f7f", "strict": "#bcbd22", "averaged": "#8c564b", "milp": "#1f77b4", "ga": "#d62728", "decoder": "#2ca02c"}
NAMES = {"nominal": "Nominal", "strict": "Strict", "averaged": "Averaged", "milp": "MILP", "ga": "GA", "decoder": "Decoder"}
OUT = Path("results/realtime")


def instance(kinematics, seed):
    scenario = engagement.make_scenario(N, GROUP, seed, kinematics)
    return engagement.build_instance(scenario, GAMMA, seed)


def run(inst, method, budget, params):
    record, _ = execute(inst, method, 0, budget, params.get(method, {}))
    plan = record["certified"] is not None
    return {
        "method": method,
        "budget": budget,
        "breaches": engagement.breaches(inst, record) if plan else None,
        "certified": record["certified"],
        "status": record.get("status"),
        "bound": record.get("bound"),
    }


def select_regime():
    rows = []
    chosen = None
    for name, kinematics in REGIMES:
        strict = []
        for seed in SELECTION_SEEDS:
            inst = instance(kinematics, seed)
            for method in BASELINES:
                result = run(inst, method, 1.0, {})
                rows.append({"regime": name, "seed": seed} | result)
                if method == "strict":
                    strict.append(result["breaches"])
        stretched = np.median(strict) / N >= STRETCHED
        print(f"{name}: strict median breaches {np.median(strict):.0f} of {N}, stretched {stretched}", flush=True)
        if stretched and chosen is None:
            chosen = (name, kinematics)
    write(OUT / "regimes.csv", rows)
    if chosen is None:
        raise RuntimeError("no predefined regime stretches the defense")
    return chosen


def anytime(kinematics, seeds, budgets, params):
    rows = []
    for seed in seeds:
        inst = instance(kinematics, seed)
        for method in BASELINES:
            rows.append({"seed": seed} | run(inst, method, 0.0, params))
        for budget in budgets:
            for method in SEARCHERS:
                result = {"seed": seed} | run(inst, method, budget, params)
                rows.append(result)
                print(f"seed {seed} budget {budget:5.2f} {method:8s} breaches {result['breaches']}", flush=True)
    write(OUT / "runs.csv", rows)
    return rows


def write(path, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, budgets, regime, seeds):
    lines = [f"# Real-time swarm pilot", "", f"Regime: {regime}. {N} defenders, {N} intruders, {N // GROUP} groups, Γ = {GAMMA}, seeds {seeds[0]} to {seeds[-1]}.", ""]
    lines.append("Median worst-case breaches (seeds with a plan / seeds), budget-free baselines first.")
    lines.append("")
    lines.append("| Budget (s) | " + " | ".join(NAMES[m] for m in BASELINES + SEARCHERS) + " |")
    lines.append("|---" * (1 + len(BASELINES) + len(SEARCHERS)) + "|")
    baseline_cells = []
    for method in BASELINES:
        values = [r["breaches"] for r in rows if r["method"] == method]
        baseline_cells.append(f"{np.median(values):.0f}")
    for budget in budgets:
        cells = list(baseline_cells)
        for method in SEARCHERS:
            values = [r["breaches"] for r in rows if r["method"] == method and r["budget"] == budget]
            planned = [v for v in values if v is not None]
            cells.append(f"{np.median(planned):.0f} ({len(planned)}/{len(values)})" if planned else f"none (0/{len(values)})")
        lines.append(f"| {budget:g} | " + " | ".join(cells) + " |")
    optimal = {budget: sum(1 for r in rows if r["method"] == "milp" and r["budget"] == budget and r["status"] == 0) for budget in budgets}
    lines += ["", "MILP proven optimal per budget: " + ", ".join(f"{b:g} s: {optimal[b]}/{len(seeds)}" for b in budgets)]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def figure(rows, budgets):
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for method in SEARCHERS:
        medians, low, high, missing = [], [], [], []
        for budget in budgets:
            values = [r["breaches"] for r in rows if r["method"] == method and r["budget"] == budget]
            planned = np.array([v for v in values if v is not None], float)
            missing.append(len(values) - len(planned))
            medians.append(np.median(planned) if len(planned) else np.nan)
            low.append(np.percentile(planned, 25) if len(planned) else np.nan)
            high.append(np.percentile(planned, 75) if len(planned) else np.nan)
        ax.plot(budgets, medians, marker="o", color=COLORS[method], label=NAMES[method])
        ax.fill_between(budgets, low, high, color=COLORS[method], alpha=0.15)
        for budget, gap in zip(budgets, missing):
            if gap:
                ax.annotate(f"{gap} without plan", (budget, 1), fontsize=7, color=COLORS[method], rotation=90, va="bottom")
    for method in BASELINES:
        value = np.median([r["breaches"] for r in rows if r["method"] == method])
        ax.axhline(value, color=COLORS[method], linestyle="--", linewidth=1, label=f"{NAMES[method]} (no search)")
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=10)
    ax.set_ylim(bottom=0)
    ax.set_xticks(budgets, [f"{b:g}" for b in budgets])
    ax.set_xlabel("decision budget per replanning cycle (s)")
    ax.set_ylabel("certified worst-case breaches")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    fig.savefig(OUT / "anytime.pdf")
    fig.savefig(OUT / "anytime.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--budgets", default="0.25,0.5,1,2,5,10")
    parser.add_argument("--params-file", default="results/irace/best_params.json")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    evaluate.warmup()
    operators.warmup()
    params = json.loads(Path(args.params_file).read_text()) if Path(args.params_file).exists() else {}
    budgets = [float(b) for b in args.budgets.split(",")]
    name, kinematics = select_regime()
    seeds = list(range(FIRST_TEST_SEED, FIRST_TEST_SEED + args.seeds))
    rows = anytime(kinematics, seeds, budgets, params)
    summarize(rows, budgets, name, seeds)
    figure(rows, budgets)


if __name__ == "__main__":
    main()
