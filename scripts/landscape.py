"""Usage: python -m scripts.landscape [--instances NAME ...] [--out results/landscape]  (disjoint main-grid instances, FIG_LANG=en|pt)"""

import argparse
import json
import os
import zlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rap.decoder import Decoder
from rap.evaluate import penalties, two_swap, worst
from rap.ga import seeds
from rap.generators import make
from rap.instance import Instance
from rap.robust_milp import solve_disjoint

plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "font.size": 7})

DEFAULT = ["main_syn_n100_K10_G3_a3_dis_i0", "main_geo_n100_K10_G3_a3_dis_i0"]
KINDS = {"syn": "synthetic", "geo": "geometric"}
LANG = os.environ.get("FIG_LANG", "en")
TEXT = {
    "en": {"synthetic": "synthetic", "geometric": "geometric", "allocations": "{n} distinct assignments in the slice",
           "random": "random start", "seeded": "Hungarian seeds", "optimum": "optimum",
           "distance": "distance to the best (fraction of agents)",
           "weights_long": "{kind}: event weights (ES)\n{values} distinct values, minimum {gap}%",
           "optima_long": "{kind}: 2-swap local optima (GA)\nFDC $r={r}$",
           "weights": "({letter}) {kind}: weights (ES)", "permutations": "({letter}) {kind}: permutations (GA)"},
    "pt": {"synthetic": "sintética", "geometric": "geométrica", "allocations": "{n} alocações distintas na fatia",
           "random": "início aleatório", "seeded": "sementes húngaras", "optimum": "ótimo",
           "distance": "distância ao melhor (fração de agentes)",
           "weights_long": "{kind}: pesos dos eventos (ES)\n{values} valores distintos, mínimo {gap}%",
           "optima_long": "{kind}: ótimos locais da 2-troca (GA)\nFDC $r={r}$",
           "weights": "({letter}) {kind}: pesos (ES)", "permutations": "({letter}) {kind}: permutações (GA)"},
}[LANG]


def number(value, digits, math=False):
    label = f"{value:.{digits}f}"
    return label.replace(".", "{,}" if math else ",") if LANG == "pt" else label


def load(name, folder):
    path = folder / f"{name}.npz"
    if path.exists():
        inst = Instance.load(path)
    else:
        group, kind, n, K, g, alpha, overlap, index = name.split("_")
        seed = zlib.crc32(f"{name}:{group}".encode())
        inst = make(KINDS[kind], int(n[1:]), int(K[1:]), int(g[1:]), int(alpha[1:]), overlap == "ovl", seed)
    if not inst.disjoint:
        raise ValueError(f"{name}: the landscape uses the 2-swap evaluator, which needs disjoint events")
    return inst


def local_search(inst, sigma, seed):
    sigma = sigma.copy()
    value = two_swap(sigma, inst.cf, inst.pf, inst.event_of_pair, inst.n, inst.K, inst.budget, 10**6, seed)
    return sigma, value


def weight_slice(inst, resolution):
    decode = Decoder(inst)
    start = np.full(inst.K, inst.budget / inst.K)
    pi = penalties(decode(start), inst.event_of_pair, inst.pf, inst.n, inst.K)
    a, b = np.argsort(pi)[::-1][:2]
    grid = np.linspace(0, 1, resolution)
    values = np.empty((resolution, resolution))
    plateau = np.empty((resolution, resolution), np.int64)
    seen = {}
    for i, u in enumerate(grid):
        for j, v in enumerate(grid):
            w = start.copy()
            w[a], w[b] = u, v
            sigma = decode(w)
            plateau[j, i] = seen.setdefault(sigma.tobytes(), len(seen))
            values[j, i] = worst(inst, sigma)
    return {"events": (int(a), int(b)), "grid": grid, "values": values, "plateau": plateau, "start": inst.budget / inst.K,
            "best_sigma": decode_best(decode, start, a, b, grid, values)}


def decode_best(decode, start, a, b, grid, values):
    j, i = np.unravel_index(values.argmin(), values.shape)
    w = start.copy()
    w[a], w[b] = grid[i], grid[j]
    return decode(w)


def analyse(name, folder, resolution, starts, time_limit, seed):
    inst = load(name, folder)
    rng = np.random.default_rng(seed)
    exact = solve_disjoint(inst, time_limit)
    if exact.sigma is None:
        raise RuntimeError(f"{name}: HiGHS returned no solution in {time_limit} s")
    best = exact.sigma
    best_value = worst(inst, best)
    proven = exact.bound is not None and best_value - exact.bound <= 1e-4 * best_value
    print(f"{name}: W* = {best_value:.1f} ({'optimal' if proven else 'best known'}, {exact.time:.1f} s)")
    sliced = weight_slice(inst, resolution)
    optima = [local_search(inst, rng.permutation(inst.n), seed + s) for s in range(starts)]
    seeded = [local_search(inst, s, seed) for s in seeds(inst)]
    values = np.array([v for _, v in optima + seeded] + [sliced["values"].min()])
    if values.min() < best_value - 1e-9:
        best_value = float(values.min())
        proven = False
    gap = lambda v: 100 * (np.asarray(v) - best_value) / best_value
    distance = np.array([np.mean(s != best) for s, _ in optima])
    fdc = float(np.corrcoef(distance, gap([v for _, v in optima]))[0, 1])
    summary = {
        "instance": name, "kind": inst.meta["kind"], "n": inst.n, "K": inst.K, "gamma": inst.gamma,
        "best_value": best_value, "best_proven": bool(proven),
        "slice_events": sliced["events"], "slice_allocations": int(sliced["plateau"].max() + 1),
        "slice_values": int(np.unique(np.round(sliced["values"], 6)).size),
        "slice_best_gap": float(gap(sliced["values"].min())),
        "slice_share_within_1pct": float((gap(sliced["values"]) <= 1).mean()),
        "local_optima": starts, "local_optima_median_gap": float(np.median(gap([v for _, v in optima]))),
        "local_optima_median_distance": float(np.median(distance)), "fdc": fdc,
        "seeded_gaps": [float(g) for g in gap([v for _, v in seeded])],
        "seeded_distances": [float(np.mean(s != best)) for s, _ in seeded],
    }
    data = {"inst": inst, "slice": sliced, "gap": gap, "distance": distance,
            "optima_gap": gap([v for _, v in optima])}
    return summary, data


def surface(ax, summary, data, title):
    s = data["slice"]
    U, V = np.meshgrid(s["grid"], s["grid"])
    Z = data["gap"](s["values"])
    ax.plot_surface(U, V, Z, cmap="viridis", rstride=1, cstride=1, linewidth=0, antialiased=False)
    a, b = s["events"]
    ax.set_xlabel(f"$w_{{{a + 1}}}$", labelpad=-8)
    ax.set_ylabel(f"$w_{{{b + 1}}}$", labelpad=-8)
    ax.zaxis.set_rotate_label(False)
    ax.set_zlabel("gap (%)", labelpad=-6, rotation=90)
    ax.tick_params(pad=-3, labelsize=5.5)
    ax.view_init(elev=32, azim=-128)
    ax.set_title(title, fontsize=7)


def heatmap(ax, summary, data):
    s = data["slice"]
    image = ax.imshow(data["gap"](s["values"]), origin="lower", extent=(0, 1, 0, 1), cmap="viridis",
                      interpolation="nearest", aspect="auto")
    plt.colorbar(image, ax=ax, label="gap (%)")
    edge = 2 * s["start"]
    ax.plot([0, edge], [edge, 0], color="white", linewidth=0.8, linestyle="--")
    ax.plot(s["start"], s["start"], marker="o", color="white", markeredgecolor="black", markersize=4)
    a, b = s["events"]
    ax.set_xlabel(f"$w_{{{a + 1}}}$")
    ax.set_ylabel(f"$w_{{{b + 1}}}$")
    ax.set_title(TEXT["allocations"].format(n=summary["slice_allocations"]), fontsize=7)


def fdc(ax, summary, data, title, legend=True):
    ax.scatter(data["distance"], data["optima_gap"], s=5, color="#B5462F", alpha=0.6, linewidth=0,
               label=TEXT["random"])
    ax.scatter(summary["seeded_distances"], summary["seeded_gaps"], marker="D", s=14, color="#2F6DB5", zorder=3,
               label=TEXT["seeded"])
    ax.scatter([0], [0], marker="*", s=40, color="black", zorder=3, label=TEXT["optimum"])
    ax.set_xlim(-0.02, 1.02)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_ylim(bottom=-0.3)
    if legend:
        ax.legend(fontsize=5.5, loc="lower right", handletextpad=0.2, borderpad=0.3)
    ax.set_xlabel(TEXT["distance"])
    ax.set_ylabel("gap (%)")
    ax.set_title(title, fontsize=7)


def detailed(summary, data, out):
    fig = plt.figure(figsize=(7.5, 2.4))
    kind = TEXT[summary["kind"]]
    surface(fig.add_subplot(1, 3, 1, projection="3d"), summary, data,
            TEXT["weights_long"].format(kind=kind, values=summary["slice_values"],
                                        gap=number(summary["slice_best_gap"], 1)))
    heatmap(fig.add_subplot(1, 3, 2), summary, data)
    fdc(fig.add_subplot(1, 3, 3), summary, data,
        TEXT["optima_long"].format(kind=kind, r=number(summary["fdc"], 2, math=True)))
    fig.tight_layout()
    save(fig, out / summary["instance"])


def paper(results, out):
    fig = plt.figure(figsize=(7.0, 1.9))
    letters = "abcdefgh"
    for k, (summary, data) in enumerate(results):
        kind = TEXT[summary["kind"]]
        surface(fig.add_subplot(1, 2 * len(results), 2 * k + 1, projection="3d"), summary, data,
                TEXT["weights"].format(letter=letters[2 * k], kind=kind))
        fdc(fig.add_subplot(1, 2 * len(results), 2 * k + 2), summary, data,
            TEXT["permutations"].format(letter=letters[2 * k + 1], kind=kind), legend=k == 0)
    fig.subplots_adjust(left=0.02, right=0.99, bottom=0.22, top=0.88, wspace=0.5)
    save(fig, out / "landscape_paper")


def save(fig, path):
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--instances", nargs="+", default=DEFAULT)
    parser.add_argument("--data", default="data/instances")
    parser.add_argument("--out", default="results/landscape")
    parser.add_argument("--resolution", type=int, default=81)
    parser.add_argument("--starts", type=int, default=200)
    parser.add_argument("--time-limit", type=float, default=120)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = [analyse(name, Path(args.data), args.resolution, args.starts, args.time_limit, args.seed)
               for name in args.instances]
    for summary, data in results:
        detailed(summary, data, out)
    paper(results, out)
    (out / "summary.json").write_text(json.dumps([s for s, _ in results], indent=1))
    print(json.dumps([s for s, _ in results], indent=1))


if __name__ == "__main__":
    main()
