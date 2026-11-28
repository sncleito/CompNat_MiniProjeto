"""Usage: python -m scripts.sprint_pilot [--seeds 5] [--budget 20]  (writes results/sprint)

Pre-registered hypothesis: in the perimeter engagement, the gain of the decoder over the best cheap plan
(nominal, strict or averaged) grows with the share of feasible matchups that maneuvers threaten. The lever is
the intruders' hidden speed reserve (sprint factor), which changes the maneuvers only. Supported if the median
gain is at least 2 breaches at the highest level and does not decrease across levels, refuted otherwise."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import scripts.engagement as engagement
from rap import evaluate, operators
from scripts.realtime_pilot import GAMMA, GROUP, N, run, write

LEVELS = [1.0, 1.25, 1.5, 2.0, 3.0]
FIRST_SEED = 200
CHEAP = ("nominal", "strict", "averaged")
SEARCHERS = ("milp", "ga", "decoder")
MIN_GAIN = 2
COLORS = {"nominal": "#7f7f7f", "strict": "#bcbd22", "averaged": "#8c564b", "milp": "#1f77b4", "ga": "#d62728", "decoder": "#2ca02c"}
OUT = Path("results/sprint")


def kinematics(sprint):
    return engagement.Kinematics(cluster=0.1, speed=(0.7, 0.9), radius=(1.2, 1.8), sprint=sprint)


def collect(seeds, budget, params):
    rows = []
    for sprint in LEVELS:
        for seed in seeds:
            scenario = engagement.make_scenario(N, GROUP, seed, kinematics(sprint))
            inst = engagement.build_instance(scenario, GAMMA, seed)
            share = len(np.concatenate(inst.events)) / int(engagement.nominal_valid(scenario).sum())
            base = {"sprint": sprint, "seed": seed, "threat_share": round(share, 4)}
            for method in CHEAP:
                rows.append(base | run(inst, method, 0.0, params))
            for method in SEARCHERS:
                result = base | run(inst, method, budget, params)
                rows.append(result)
                print(f"sprint {sprint} seed {seed} share {share:.2f} {method:8s} breaches {result['breaches']}", flush=True)
    write(OUT / "runs.csv", rows)
    return rows


def value(rows, sprint, seed, method):
    for r in rows:
        if r["sprint"] == sprint and r["seed"] == seed and r["method"] == method:
            return r["breaches"]
    raise KeyError((sprint, seed, method))


def analyze(rows, seeds):
    lines = ["# Sprint pilot", "", __doc__.split("\n\n", 1)[1], "",
             f"{N} defenders, {N} intruders, {N // GROUP} groups, Γ = {GAMMA}, seeds {seeds[0]} to {seeds[-1]}. Median worst-case breaches.", "",
             "| Sprint factor | Threat share | " + " | ".join(CHEAP + SEARCHERS) + " | Decoder gain |",
             "|" + "---|" * (len(CHEAP) + len(SEARCHERS) + 3)]
    gains = []
    for sprint in LEVELS:
        share = np.median([r["threat_share"] for r in rows if r["sprint"] == sprint])
        cells = [f"{sprint:g}", f"{share:.0%}"]
        for method in CHEAP + SEARCHERS:
            values = [value(rows, sprint, s, method) for s in seeds]
            planned = [v for v in values if v is not None]
            cells.append(f"{np.median(planned):.0f}" + ("" if len(planned) == len(values) else f" ({len(planned)}/{len(values)})") if planned else "none")
        gain = np.median([min(value(rows, sprint, s, m) for m in CHEAP) - value(rows, sprint, s, "decoder") for s in seeds])
        gains.append(gain)
        cells.append(f"{gain:+.0f}")
        lines.append("| " + " | ".join(cells) + " |")
    supported = gains[-1] >= MIN_GAIN and all(b >= a for a, b in zip(gains, gains[1:]))
    lines += ["", f"Median gains: {', '.join(f'{g:+.0f}' for g in gains)}. Hypothesis {'SUPPORTED' if supported else 'REFUTED'}."]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def figure(rows, seeds):
    shares = [np.median([r["threat_share"] for r in rows if r["sprint"] == sprint]) for sprint in LEVELS]
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    for method in CHEAP + SEARCHERS:
        medians = []
        for sprint in LEVELS:
            values = [value(rows, sprint, s, method) for s in seeds]
            planned = [v for v in values if v is not None]
            medians.append(np.median(planned) if planned else np.nan)
        ax.plot(shares, medians, marker="o", color=COLORS[method], label=method, linestyle="--" if method in CHEAP else "-")
    ax.set_xlabel("share of feasible matchups threatened by some maneuver")
    ax.set_ylabel("median worst-case breaches")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    fig.savefig(OUT / "sprint.pdf")
    fig.savefig(OUT / "sprint.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--budget", type=float, default=N / 10)
    parser.add_argument("--params-file", default="results/irace/best_params.json")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    evaluate.warmup()
    operators.warmup()
    params = json.loads(Path(args.params_file).read_text()) if Path(args.params_file).exists() else {}
    seeds = list(range(FIRST_SEED, FIRST_SEED + args.seeds))
    rows = collect(seeds, args.budget, params)
    analyze(rows, seeds)
    figure(rows, seeds)


if __name__ == "__main__":
    main()
