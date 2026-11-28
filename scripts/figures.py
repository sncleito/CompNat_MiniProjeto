"""Usage: python -m scripts.figures --set main --set overlap  (writes results/figs/<set>/*.pdf and *.png, FIG_LANG=en|pt)"""

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TEXT = {
    "en": {
        "gap": "gap to best known (%)", "n": "number of agents n", "fraction": "fraction of instances",
        "ratio": "ratio to best known value", "time": "fraction of the time budget", "diversity": "population diversity",
        "improved": "offspring better than parents", "step": "mutation step size", "ratio_budget": "Γ/K",
        "cost": "nominal cost increase (%)", "reduction": "worst-case reduction (%)", "count": "instances",
        "optimal": "optimal", "time_best": "time limit, best known", "time_close": "time limit, within 1%",
        "time_poor": "time limit, worse", "none": "no solution", "failure": "MILP failure rate at n = {n}",
        "internal": "internal fitness", "certified": "certified", "win": "{a} better", "tie": "tie", "loss": "{b} better",
        "time_to_best": "time to best / budget", "synthetic": "synthetic", "geometric": "geometric",
    },
    "pt": {
        "gap": "gap ao melhor conhecido (%)", "n": "número de agentes n", "fraction": "fração das instâncias",
        "ratio": "razão ao melhor valor conhecido", "time": "fração do orçamento de tempo", "diversity": "diversidade da população",
        "improved": "filhos melhores que os pais", "step": "passo de mutação", "ratio_budget": "Γ/K",
        "cost": "aumento do custo nominal (%)", "reduction": "redução do pior caso (%)", "count": "instâncias",
        "optimal": "ótimo", "time_best": "tempo esgotado, melhor conhecido", "time_close": "tempo esgotado, até 1%",
        "time_poor": "tempo esgotado, pior", "none": "sem solução", "failure": "taxa de falha do MILP em n = {n}",
        "internal": "fitness interna", "certified": "certificado", "win": "{a} melhor", "tie": "empate", "loss": "{b} melhor",
        "time_to_best": "tempo até o melhor / orçamento", "synthetic": "sintética", "geometric": "geométrica",
    },
}
LANG = os.environ.get("FIG_LANG", "en")
NAMES = {"nominal": "Nominal", "strict": "Strict", "averaged": "Averaged", "milp": "MILP", "safe": "Safe",
         "random": "Random", "ga": "GA", "nested": "Nested GA", "coevo": "Coevolution", "decoder": "Decoder"}
if LANG == "pt":
    NAMES = {"nominal": "Nominal", "strict": "Estrito", "averaged": "Médio", "milp": "MILP", "safe": "Segura",
             "random": "Aleatória", "ga": "GA", "nested": "GA aninhado", "coevo": "Coevolução", "decoder": "Decodificador"}
COLORS = {"nominal": "#7f7f7f", "strict": "#bcbd22", "averaged": "#8c564b", "milp": "#1f77b4", "safe": "#17becf",
          "random": "#c7c7c7", "ga": "#d62728", "nested": "#ff7f0e", "coevo": "#9467bd", "decoder": "#2ca02c"}
ORDER = list(NAMES)
HIDDEN = {"random", "strict"}
EVOLUTIONARY = ["ga", "nested", "coevo", "decoder"]
PAIRS = [("decoder", "ga"), ("decoder", "milp"), ("ga", "milp"), ("decoder", "nested"), ("coevo", "nested"), ("decoder", "safe")]
GRID = np.linspace(0, 1, 51)
TOL = 1e-4


PROFILE_TICKS = [1, 1.1, 1.2, 1.3, 1.4, 1.5]
PROFILE_LEVELS = [0, 0.25, 0.5, 0.75, 1]


def number(value):
    label = f"{value:g}"
    return label.replace(".", ",") if LANG == "pt" else label


def outside_legend(ax, size=7):
    ax.legend(fontsize=size, loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0)


def text(key, **values):
    return TEXT[LANG][key].format(**values)


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"  {name}")


def load_runs(set_name, manifest):
    runs = pd.DataFrame([json.loads(line) for line in open(f"results/raw/{set_name}.jsonl")])
    meta = pd.read_csv(manifest).rename(columns={"name": "instance"})
    runs = runs.merge(meta[["instance", "kind", "n", "K", "gamma", "alpha", "overlap"]], on="instance")
    runs["best_known"] = runs.groupby("instance")["certified"].transform("min")
    runs["gap"] = (runs["certified"] - runs["best_known"]) / runs["best_known"]
    runs["budget_ratio"] = runs["gamma"] / runs["K"]
    return runs


def per_instance(runs):
    keys = ["instance", "kind", "n", "K", "gamma", "budget_ratio", "method", "best_known"]
    table = runs.groupby(keys)[["certified", "nominal_cost"]].median().reset_index()
    table["gap"] = (table["certified"] - table["best_known"]) / table["best_known"]
    return table


def methods_in(table, exclude=HIDDEN):
    present = set(table["method"])
    return [m for m in ORDER if m in present and m not in exclude]


def kinds_of(table):
    return sorted(table["kind"].unique())


def panels(count, width=3.4, height=2.6, rows=1):
    fig, axes = plt.subplots(rows, count, figsize=(width * count, height * rows), squeeze=False)
    return fig, axes


def gap_by_n(table, out):
    fig, axes = panels(len(kinds_of(table)))
    for ax, kind in zip(axes[0], kinds_of(table)):
        block = table[table.kind == kind]
        for method in methods_in(block):
            stats = block[block.method == method].groupby("n")["gap"].quantile([0.25, 0.5, 0.75]).unstack() * 100
            ax.plot(stats.index, stats[0.5], marker="o", color=COLORS[method], label=NAMES[method])
            ax.fill_between(stats.index, stats[0.25], stats[0.75], color=COLORS[method], alpha=0.15)
        ax.set_xscale("log", base=2)
        ax.set_yscale("symlog", linthresh=0.1)
        ax.set_xticks(sorted(block.n.unique()), [str(v) for v in sorted(block.n.unique())])
        ax.set_ylim(bottom=0)
        ax.set_title(text(kind))
        ax.set_xlabel(text("n"))
        ax.set_ylabel(text("gap"))
        ax.grid(alpha=0.3)
    outside_legend(axes[0][-1])
    save(fig, out, "gap_by_n")


def performance_profile(table, out):
    taus = np.linspace(1, 1.5, 251)
    fig, axes = panels(len(kinds_of(table)))
    for ax, kind in zip(axes[0], kinds_of(table)):
        block = table[table.kind == kind]
        for method in methods_in(block):
            ratios = (block[block.method == method]["certified"] / block[block.method == method]["best_known"]).to_numpy()
            ax.step(taus, [(ratios <= tau + 1e-12).mean() for tau in taus], where="post", color=COLORS[method], label=NAMES[method])
        ax.set_xticks(PROFILE_TICKS, [number(v) for v in PROFILE_TICKS])
        ax.set_yticks(PROFILE_LEVELS, [number(v) for v in PROFILE_LEVELS])
        ax.tick_params(labelsize=8)
        ax.set_xlim(1, 1.5)
        ax.set_title(text(kind))
        ax.set_xlabel(text("ratio"))
        ax.set_ylabel(text("fraction"))
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    outside_legend(axes[0][-1])
    save(fig, out, "performance_profile")


def largest_n(table, out):
    n = table.n.max()
    fig, axes = panels(len(kinds_of(table)))
    for ax, kind in zip(axes[0], kinds_of(table)):
        block = table[(table.kind == kind) & (table.n == n)]
        methods = methods_in(block)
        data = [100 * block[block.method == m]["gap"].dropna() for m in methods]
        boxes = ax.boxplot(data, patch_artist=True, showfliers=True)
        for patch, method in zip(boxes["boxes"], methods):
            patch.set_facecolor(COLORS[method])
            patch.set_alpha(0.5)
        ax.set_xticks(range(1, len(methods) + 1), [NAMES[m] for m in methods], rotation=45, ha="right")
        ax.set_yscale("symlog", linthresh=0.1)
        ax.set_ylim(bottom=0)
        ax.set_title(f"{text(kind)}, n = {n}")
        ax.set_ylabel(text("gap"))
        ax.grid(alpha=0.3, axis="y")
    save(fig, out, "largest_n_distribution")


def milp_outcomes(runs, out, method):
    milp = runs[runs.method == method]
    if milp.empty:
        return
    labels = ["optimal", "time_best", "time_close", "time_poor", "none"]
    colors = ["#2ca02c", "#98df8a", "#ffbb78", "#d62728", "#7f7f7f"]

    def outcome(row):
        if pd.isna(row.certified):
            return "none"
        if row.status == 0:
            return "optimal"
        if row.gap <= TOL:
            return "time_best"
        return "time_close" if row.gap <= 0.01 else "time_poor"

    milp = milp.assign(outcome=milp.apply(outcome, axis=1))
    fig, axes = panels(len(kinds_of(milp)))
    for ax, kind in zip(axes[0], kinds_of(milp)):
        counts = milp[milp.kind == kind].groupby(["n", "outcome"]).size().unstack(fill_value=0)
        bottom = np.zeros(len(counts))
        for label, color in zip(labels, colors):
            values = counts[label].to_numpy() if label in counts else np.zeros(len(counts))
            ax.bar([str(v) for v in counts.index], values, bottom=bottom, color=color, label=text(label))
            bottom += values
        ax.set_title(f"{NAMES[method]}, {text(kind)}")
        ax.set_xlabel(text("n"))
        ax.set_ylabel(text("count"))
    outside_legend(axes[0][-1])
    save(fig, out, f"{method}_outcomes")


def milp_failure_map(runs, out):
    n = runs.n.max()
    milp = runs[(runs.method == "milp") & (runs.n == n)]
    if milp.empty:
        return
    milp = milp.assign(failed=milp["gap"].isna() | (milp["gap"] > TOL), level=milp.groupby("K")["gamma"].rank(method="dense").astype(int))
    fig, axes = panels(len(kinds_of(milp)))
    for ax, kind in zip(axes[0], kinds_of(milp)):
        rate = milp[milp.kind == kind].pivot_table(index="K", columns="level", values="failed", aggfunc="mean")
        gammas = milp[milp.kind == kind].pivot_table(index="K", columns="level", values="gamma", aggfunc="first")
        image = ax.imshow(rate.to_numpy(), vmin=0, vmax=1, cmap="Reds")
        for (i, j), value in np.ndenumerate(rate.to_numpy()):
            ax.text(j, i, f"{value:.0%}\nΓ={int(gammas.iloc[i, j])}", ha="center", va="center", fontsize=7)
        ax.set_yticks(range(len(rate.index)), [f"K = {k}" for k in rate.index])
        ax.set_xticks(range(len(rate.columns)), ["Γ small", "Γ mid", "Γ large"][:len(rate.columns)])
        ax.set_title(f"{text('failure', n=n)}, {text(kind)}", fontsize=9)
        fig.colorbar(image, ax=ax, fraction=0.046)
    save(fig, out, "milp_failure_map")


def price_of_robustness(table, out):
    nominal = table[table.method == "nominal"][["instance", "nominal_cost", "certified"]]
    if nominal.empty:
        return
    nominal = nominal.rename(columns={"nominal_cost": "reference_cost", "certified": "reference_worst"})
    merged = table.merge(nominal, on="instance")
    merged["cost"] = 100 * (merged["nominal_cost"] - merged["reference_cost"]) / merged["reference_cost"]
    merged["reduction"] = 100 * (merged["reference_worst"] - merged["certified"]) / merged["reference_worst"]
    kinds = kinds_of(merged)
    fig, axes = panels(len(kinds), rows=2)
    for column, kind in enumerate(kinds):
        block = merged[(merged.kind == kind) & (merged.method != "nominal")]
        for row, metric in enumerate(["cost", "reduction"]):
            ax = axes[row][column]
            for method in methods_in(block):
                curve = block[block.method == method].groupby("budget_ratio")[metric].median()
                ax.plot(curve.index, curve.values, marker="o", color=COLORS[method], label=NAMES[method])
            ax.set_xlabel(text("ratio_budget"))
            ax.set_ylabel(text(metric))
            ax.set_title(text(kind))
            ax.grid(alpha=0.3)
    outside_legend(axes[0][-1])
    save(fig, out, "price_of_robustness")
    focus = "decoder" if "decoder" in set(merged.method) else methods_in(merged)[-1]
    fig, axes = panels(len(kinds))
    for ax, kind in zip(axes[0], kinds):
        block = merged[(merged.kind == kind) & (merged.method == focus)]
        points = ax.scatter(block["cost"], block["reduction"], c=block["budget_ratio"], cmap="viridis", s=12)
        ax.set_xlabel(text("cost"))
        ax.set_ylabel(text("reduction"))
        ax.set_title(f"{NAMES[focus]}, {text(kind)}")
        ax.grid(alpha=0.3)
        fig.colorbar(points, ax=ax, label=text("ratio_budget"))
    save(fig, out, "robustness_tradeoff")


def win_tie_loss(table, out):
    wide = table.pivot_table(index=["kind", "n", "instance"], columns="method", values="certified")
    pairs = [(a, b) for a, b in PAIRS if a in wide and b in wide and wide[[a, b]].dropna().shape[0] > 0]
    if not pairs:
        return
    fig, axes = panels(len(pairs), width=3.0)
    for ax, (a, b) in zip(axes[0], pairs):
        both = wide[[a, b]].dropna()
        diff = (both[a] - both[b]) / both.min(axis=1)
        summary = pd.DataFrame({
            "win": (diff < -TOL).groupby(level=["kind", "n"]).sum(),
            "tie": (diff.abs() <= TOL).groupby(level=["kind", "n"]).sum(),
            "loss": (diff > TOL).groupby(level=["kind", "n"]).sum(),
        })
        labels = [f"{text(k)[:3]} {n}" for k, n in summary.index]
        bottom = np.zeros(len(summary))
        for key, color in (("win", COLORS[a]), ("tie", "#dddddd"), ("loss", COLORS[b])):
            ax.bar(labels, summary[key], bottom=bottom, color=color, label=text(key, a=NAMES[a], b=NAMES[b]))
            bottom += summary[key].to_numpy()
        ax.set_title(f"{NAMES[a]} vs {NAMES[b]}")
        ax.set_ylabel(text("count"))
        ax.tick_params(axis="x", rotation=60, labelsize=7)
        ax.legend(fontsize=6)
    save(fig, out, "win_tie_loss")


def time_to_best(runs, out):
    stochastic = runs[runs.method.isin(EVOLUTIONARY)]
    if stochastic.empty:
        return
    stochastic = stochastic.assign(share=stochastic["time_to_best"] / stochastic["budget"])
    fig, axes = panels(len(kinds_of(stochastic)))
    for ax, kind in zip(axes[0], kinds_of(stochastic)):
        block = stochastic[stochastic.kind == kind]
        methods = [m for m in EVOLUTIONARY if m in set(block.method)]
        sizes = sorted(block.n.unique())
        width = 0.8 / len(methods)
        for index, method in enumerate(methods):
            data = [block[(block.method == method) & (block.n == n)]["share"] for n in sizes]
            positions = np.arange(len(sizes)) + (index - (len(methods) - 1) / 2) * width
            boxes = ax.boxplot(data, positions=positions, widths=width * 0.9, patch_artist=True, showfliers=False)
            for patch in boxes["boxes"]:
                patch.set_facecolor(COLORS[method])
                patch.set_alpha(0.6)
            ax.plot([], [], color=COLORS[method], label=NAMES[method], linewidth=6)
        ax.set_xticks(range(len(sizes)), [str(n) for n in sizes])
        ax.set_xlabel(text("n"))
        ax.set_ylabel(text("time_to_best"))
        ax.set_title(text(kind))
        ax.set_ylim(0, 1.05)
    outside_legend(axes[0][-1])
    save(fig, out, "time_to_best")


def sample(times, values):
    index = np.searchsorted(times, GRID, side="right") - 1
    result = np.full(len(GRID), np.nan)
    result[index >= 0] = np.asarray(values, float)[index[index >= 0]]
    return result


def load_histories(set_name, runs):
    folder = Path("results/history") / set_name
    info = runs.drop_duplicates("instance").set_index("instance")[["kind", "n", "best_known"]]
    frames = []
    for path in sorted(folder.glob("*.json")):
        instance, method, seed = path.stem.rsplit("_", 2)
        history = json.loads(path.read_text())
        if not history or instance not in info.index:
            continue
        kind, n, best = info.loc[instance]
        times = np.array([h["time"] for h in history]) / (n / 10)
        frame = {"instance": instance, "method": method, "seed": int(seed), "kind": kind, "n": n, "frac": GRID}
        best_key = "best" if "best" in history[0] else "best_certified"
        frame["gap"] = 100 * (sample(times, [h[best_key] for h in history]) - best) / best
        for key in ("diversity", "improved", "step"):
            if key in history[0]:
                frame[key] = sample(times, [h[key] for h in history])
        if "best_internal" in history[0]:
            frame["internal"] = 100 * (sample(times, [h["best_internal"] for h in history]) - best) / best
        frames.append(pd.DataFrame(frame))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def curves(history, out, metric, name, ylabel, methods, log=False):
    data = history[history.method.isin(methods)].dropna(subset=[metric]) if metric in history else pd.DataFrame()
    if data.empty:
        return
    kinds = kinds_of(data)
    sizes = sorted(data.n.unique())
    fig, axes = panels(len(sizes), width=2.6, height=2.3, rows=len(kinds))
    for row, kind in enumerate(kinds):
        for column, n in enumerate(sizes):
            ax = axes[row][column]
            block = data[(data.kind == kind) & (data.n == n)]
            for method in [m for m in methods if m in set(block.method)]:
                stats = block[block.method == method].groupby("frac")[metric].quantile([0.25, 0.5, 0.75]).unstack()
                ax.plot(stats.index, stats[0.5], color=COLORS[method], label=NAMES[method])
                ax.fill_between(stats.index, stats[0.25], stats[0.75], color=COLORS[method], alpha=0.15)
            if log:
                ax.set_yscale("symlog", linthresh=0.1)
            ax.set_title(f"{text(kind)}, n = {n}", fontsize=8)
            ax.set_xlabel(text("time"), fontsize=7)
            ax.set_ylabel(ylabel, fontsize=7)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.3)
    outside_legend(axes[0][-1], 6)
    save(fig, out, name)


def optimism(history, out):
    if "internal" not in history:
        return
    data = history[history.method == "coevo"].dropna(subset=["internal", "gap"])
    if data.empty:
        return
    kinds = kinds_of(data)
    fig, axes = panels(len(kinds))
    for ax, kind in zip(axes[0], kinds):
        block = data[data.kind == kind]
        for key, style in (("internal", "--"), ("gap", "-")):
            curve = block.groupby("frac")[key].median()
            ax.plot(curve.index, curve.values, linestyle=style, color=COLORS["coevo"], label=text("internal" if key == "internal" else "certified"))
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(f"{NAMES['coevo']}, {text(kind)}")
        ax.set_xlabel(text("time"))
        ax.set_ylabel(text("gap"))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    save(fig, out, "coevolution_optimism")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", action="append", required=True)
    parser.add_argument("--manifest", default="data/instances/manifest.csv")
    args = parser.parse_args()
    for set_name in args.set:
        out = Path("results/figs") / set_name
        out.mkdir(parents=True, exist_ok=True)
        print(f"{set_name}:")
        runs = load_runs(set_name, args.manifest)
        table = per_instance(runs)
        gap_by_n(table, out)
        performance_profile(table, out)
        largest_n(table, out)
        milp_outcomes(runs, out, "milp")
        milp_outcomes(runs, out, "safe")
        milp_failure_map(runs, out)
        price_of_robustness(table, out)
        win_tie_loss(table, out)
        time_to_best(runs, out)
        history = load_histories(set_name, runs)
        if history.empty:
            continue
        curves(history, out, "gap", "convergence", text("gap"), EVOLUTIONARY, log=True)
        curves(history, out, "diversity", "diversity", text("diversity"), ["ga", "nested", "coevo"])
        curves(history, out, "improved", "improvement_rate", text("improved"), ["ga", "nested"])
        curves(history, out, "step", "decoder_step_size", text("step"), ["decoder"])
        optimism(history, out)


if __name__ == "__main__":
    main()
