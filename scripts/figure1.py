"""Usage: python -m scripts.figure1 --out results/figs/robust_mrta_setting  (writes .pdf and .png, FIG_LANG=en|pt)"""

import argparse
import itertools
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse

ROBOTS = np.array([[x, 0.3] for x in (1.6, 3.3, 5.0, 6.7, 8.4)])
TASKS = np.array([[x, 5.0] for x in (1.6, 3.3, 5.0, 6.7, 8.4)])
ZONES = [((5.0, 2.65), 4.6, 1.3, "#1f77b4"), ((1.2, 2.65), 2.2, 1.3, "#ff7f0e"), ((8.8, 2.65), 2.2, 1.3, "#9467bd")]
PENALTY = 10.0
GAMMA = 1
LANG = os.environ.get("FIG_LANG", "en")
TEXT = {
    "en": {"region": "region {k}", "footer": "travel {travel}, tasks lost if a region closes: up to {lost}",
           "nominal": "(a) nominal assignment", "robust": "(b) robust assignment, $\\Gamma={gamma}$"},
    "pt": {"region": "região {k}", "footer": "deslocamento {travel}, tarefas perdidas se uma região fecha: até {lost}",
           "nominal": "(a) alocação nominal", "robust": "(b) alocação robusta, $\\Gamma={gamma}$"},
}[LANG]


def inside(point, zone):
    (cx, cy), width, height, _ = zone
    return ((point[0] - cx) / (width / 2)) ** 2 + ((point[1] - cy) / (height / 2)) ** 2 <= 1


def crossed(robot, task):
    samples = robot + np.linspace(0, 1, 400)[:, None] * (task - robot)
    return [k for k, zone in enumerate(ZONES) if any(inside(p, zone) for p in samples)]


def worst(sigma, cost, events):
    exposure = sorted((sum(PENALTY for i, j in enumerate(sigma) if k in events[i][j]) for k in range(len(ZONES))), reverse=True)
    return sum(cost[i, j] for i, j in enumerate(sigma)) + sum(exposure[:GAMMA]), exposure


def solve():
    n = len(ROBOTS)
    cost = np.linalg.norm(ROBOTS[:, None, :] - TASKS[None, :, :], axis=2)
    events = [[crossed(ROBOTS[i], TASKS[j]) for j in range(n)] for i in range(n)]
    perms = list(itertools.permutations(range(n)))
    nominal = min(perms, key=lambda s: sum(cost[i, j] for i, j in enumerate(s)))
    robust = min(perms, key=lambda s: worst(s, cost, events)[0])
    return cost, events, nominal, robust


def draw(ax, sigma, cost, events, title):
    for (center, width, height, color), label in zip(ZONES, [TEXT["region"].format(k=k + 1) for k in range(len(ZONES))]):
        ax.add_patch(Ellipse(center, width, height, facecolor=color, alpha=0.18, edgecolor=color, linewidth=1.2))
        ax.text(center[0], center[1], label, color=color, ha="center", va="center", fontsize=8, alpha=0.9)
    for i, j in enumerate(sigma):
        hit = events[i][j]
        color = ZONES[hit[0]][3] if hit else "#555555"
        style = "-" if hit else "--"
        ax.annotate("", xy=TASKS[j], xytext=ROBOTS[i],
                    arrowprops=dict(arrowstyle="-|>", color=color, linestyle=style, linewidth=1.4, shrinkA=7, shrinkB=7))
    ax.scatter(*ROBOTS.T, s=110, color="#1f6fd0", edgecolor="black", zorder=3)
    ax.scatter(*TASKS.T, s=110, marker="s", color="#f2a541", edgecolor="black", zorder=3)
    for k, point in enumerate(ROBOTS):
        ax.text(point[0], point[1] - 0.42, f"$r_{k + 1}$", ha="center", va="top", fontsize=9)
    for k, point in enumerate(TASKS):
        ax.text(point[0], point[1] + 0.38, f"$t_{k + 1}$", ha="center", va="bottom", fontsize=9)
    total, exposure = worst(sigma, cost, events)
    lost = [int(e / PENALTY) for e in exposure]
    ax.set_title(title, fontsize=9)
    travel = f"{sum(cost[i, j] for i, j in enumerate(sigma)):.1f}"
    if LANG == "pt":
        travel = travel.replace(".", ",")
    ax.text(5.0, -1.05, TEXT["footer"].format(travel=travel, lost=max(lost)), ha="center", fontsize=7.5)
    ax.set_xlim(0, 10)
    ax.set_ylim(-1.2, 5.8)
    ax.set_aspect("equal")
    ax.axis("off")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/figs/robust_mrta_setting")
    out = Path(parser.parse_args().out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cost, events, nominal, robust = solve()
    fig, axes = plt.subplots(2, 1, figsize=(3.6, 5.6))
    draw(axes[0], nominal, cost, events, TEXT["nominal"])
    draw(axes[1], robust, cost, events, TEXT["robust"].format(gamma=GAMMA))
    fig.tight_layout()
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    print("nominal", [j + 1 for j in nominal], "robust", [j + 1 for j in robust])


if __name__ == "__main__":
    main()
