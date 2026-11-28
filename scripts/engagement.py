"""Usage: python -m scripts.engagement [--seed 3] [--n 24] [--group 4] [--gamma 2] [--sprint 1.0] [--pairs nominal:decoder,ga:decoder]  (writes results/engagement)"""

import argparse
import csv
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, FancyArrowPatch, Polygon

from rap import evaluate, operators
from rap.instance import Instance
from rap.methods import execute

SCALE = 100
BREACH = 1000
BASELINES = ("nominal", "strict", "averaged")
METHODS = ["nominal", "strict", "averaged", "milp", "ga", "decoder"]
NAMES = {"nominal": "Nominal", "strict": "Strict", "averaged": "Averaged", "milp": "MILP",
         "ga": "GA", "decoder": "Decoder"}
FILL, EDGE, BLUE, RED, GRAY = "#eaf7ea", "#2e8b57", "#1f6fd0", "#e0242b", "#9a9a9a"
SPRINT, CRUISE_TRAIL, SPRINT_TRAIL = "#ff8c00", (1, 0.45, 0.45), (1, 0.55, 0)
PULSE = 0.2
GROUP_COLORS = ["#ff7f0e", "#9467bd", "#8c564b", "#17becf", "#bcbd22", "#e377c2"]
OUT = Path("results/engagement")
TARGET = "Alvo" if os.environ.get("FIG_LANG", "en") == "pt" else "Target"


@dataclass(frozen=True)
class Kinematics:
    reveal: float = 0.6
    shift: tuple = (np.pi / 6, np.pi / 2)
    speed: tuple = (0.55, 0.75)
    sprint: float = 1.0
    margin: float = 0.05
    cluster: float = 0.2
    radius: tuple = (1.4, 2.2)


@dataclass
class Scenario:
    theta: np.ndarray
    start: np.ndarray
    speed: np.ndarray
    entry: np.ndarray
    groups: list
    shifts: np.ndarray
    reveal: np.ndarray
    kinematics: Kinematics

    @property
    def n(self):
        return len(self.theta)

    @property
    def arrival(self):
        return np.linalg.norm(self.start - point(self.entry), axis=1) / self.speed

    @property
    def group_of(self):
        owner = np.full(self.n, -1)
        for k, members in enumerate(self.groups):
            owner[members] = k
        return owner


def point(angle):
    return np.stack([np.cos(angle), np.sin(angle)], axis=-1)


def arc(a, b):
    return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def toward(current, target, step):
    difference = (target - current + np.pi) % (2 * np.pi) - np.pi
    return current + np.sign(difference) * np.minimum(np.abs(difference), step)


def make_scenario(n, group, seed, kinematics=Kinematics()):
    k = kinematics
    rng = np.random.default_rng(seed)
    theta = 2 * np.pi * np.arange(n) / n + rng.uniform(-0.3, 0.3, n) * 2 * np.pi / n
    centers = np.sort(rng.uniform(0, 2 * np.pi, -(-n // group)))
    entry = np.repeat(centers, group)[:n] + rng.uniform(-k.cluster, k.cluster, n)
    radius = rng.uniform(*k.radius, n)
    start = radius[:, None] * point(entry + rng.uniform(-0.3, 0.3, n))
    speed = rng.uniform(*k.speed, n)
    groups = [np.arange(g, min(g + group, n)) for g in range(0, n, group)]
    shifts = rng.choice([-1, 1], len(groups)) * rng.uniform(*k.shift, len(groups))
    scenario = Scenario(theta, start, speed, entry, groups, shifts, np.zeros(len(groups)), k)
    scenario.reveal = np.array([k.reveal * scenario.arrival[members].min() for members in groups])
    return scenario


def maneuver(s, j):
    k = s.group_of[j]
    reveal = s.reveal[k]
    position = s.start[j] + (point(s.entry[j]) - s.start[j]) * reveal / s.arrival[j]
    bearing = np.arctan2(position[1], position[0])
    visible = max(0.0, np.arccos(1 / np.linalg.norm(position)) - s.kinematics.margin)
    offset = np.clip((s.entry[j] + s.shifts[k] - bearing + np.pi) % (2 * np.pi) - np.pi, -visible, visible)
    target = bearing + offset
    return reveal, position, target, reveal + np.linalg.norm(position - point(target)) / s.kinematics.sprint


def nominal_valid(s):
    return arc(s.theta[:, None], s.entry[None, :]) <= s.arrival[None, :]


def valid_after_maneuver(s):
    valid = nominal_valid(s).copy()
    for j in np.flatnonzero(s.group_of >= 0):
        reveal, _, target, arrival = maneuver(s, j)
        moved = toward(s.theta, s.entry[j], reveal)
        valid[:, j] = arc(moved, target) <= arrival - reveal
    return valid


def build_instance(s, gamma, seed):
    nominal = nominal_valid(s)
    after = valid_after_maneuver(s)
    travel = arc(s.theta[:, None], s.entry[None, :])
    c = np.rint(SCALE * travel).astype(np.int64) + BREACH * (~nominal)
    p = np.full((s.n, s.n), BREACH, np.int64)
    events = []
    for members in s.groups:
        agents, columns = np.nonzero(nominal[:, members] & ~after[:, members])
        events.append(np.sort(agents * s.n + members[columns]))
    return Instance(c=c, p=p, events=tuple(events), gamma=gamma, meta={"name": f"engagement_s{seed}"})


@dataclass
class Plan:
    method: str
    sigma: np.ndarray
    worst: float
    active: set
    captured: np.ndarray
    resolve: np.ndarray
    maneuvering: np.ndarray


def simulate(s, sigma, active):
    nominal = nominal_valid(s)
    captured = np.zeros(s.n, bool)
    resolve = s.arrival.copy()
    maneuvering = np.zeros(s.n, bool)
    for i, j in enumerate(sigma):
        if not nominal[i, j]:
            continue
        if s.group_of[j] in active:
            reveal, _, target, arrival = maneuver(s, j)
            moved = toward(s.theta[i], s.entry[j], reveal)
            captured[j] = arc(moved, target) <= arrival - reveal
            resolve[j] = arrival
            maneuvering[j] = True
        else:
            captured[j] = True
    return captured, resolve, maneuvering


def solve(s, inst, budget, params):
    plans = {}
    for method in METHODS:
        record, _ = execute(inst, method, 0, budget, params.get(method, {}))
        sigma = np.array(record["solution"])
        active = set(record["worst_set"])
        captured, resolve, maneuvering = simulate(s, sigma, active)
        travel = sum(inst.c[i, j] % BREACH for i, j in enumerate(sigma))
        if travel + BREACH * (~captured).sum() != record["certified"]:
            raise RuntimeError(f"{method}: simulated outcome disagrees with the certified worst case")
        plans[method] = Plan(method, sigma, record["certified"], active, captured, resolve, maneuvering)
    return plans


def breaches(inst, record):
    travel = sum(inst.c[i, j] % BREACH for i, j in enumerate(record["solution"]))
    return round((record["certified"] - travel) / BREACH)


def find_seed(n, group, gamma, budget, params, kinematics):
    for seed in range(1000):
        s = make_scenario(n, group, seed, kinematics)
        inst = build_instance(s, gamma, seed)
        if any(len(e) == 0 for e in inst.events):
            continue
        records = {m: execute(inst, m, 0, budget, params.get(m, {}))[0] for m in BASELINES + ("milp",)}
        best = min(breaches(inst, records[m]) for m in BASELINES)
        exact = breaches(inst, records["milp"])
        if best - exact < 1 or breaches(inst, records["nominal"]) - exact < 2:
            continue
        trained = [execute(inst, m, 0, budget, params.get(m, {}))[0] for m in ("ga", "decoder")]
        if all(breaches(inst, record) < best for record in trained):
            return seed
    raise RuntimeError("no seed in 0..999 where both trained methods beat every baseline")


def intruder_position(s, plan, j, t):
    if plan.maneuvering[j]:
        reveal, position, target, arrival = maneuver(s, j)
        if t <= reveal:
            return s.start[j] + (point(s.entry[j]) - s.start[j]) * t / s.arrival[j]
        return position + (point(target) - position) * min(1.0, (t - reveal) / (arrival - reveal))
    return s.start[j] + (point(s.entry[j]) - s.start[j]) * min(1.0, t / s.arrival[j])


def defender_angle(s, plan, i, t):
    j = plan.sigma[i]
    if plan.maneuvering[j]:
        reveal, _, target, _ = maneuver(s, j)
        if t <= reveal:
            return toward(s.theta[i], s.entry[j], t)
        return toward(toward(s.theta[i], s.entry[j], reveal), target, t - reveal)
    return toward(s.theta[i], s.entry[j], t)


def perimeter_arrow(ax, start, end, color, radius=1.17):
    sweep = (end - start + np.pi) % (2 * np.pi) - np.pi
    angles = start + sweep * np.linspace(0, 1, 40)
    points = radius * point(angles)
    ax.plot(*points[:-1].T, color=color, linewidth=1.2, alpha=0.85, zorder=3)
    ax.add_patch(FancyArrowPatch(points[-3], points[-1], arrowstyle="-|>", mutation_scale=9, color=color, linewidth=1.2, zorder=3))


def frame_axes(ax):
    ax.set_aspect("equal")
    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(-2.6, 2.6)
    ax.axis("off")


def triangle(center, heading, size=0.075):
    angles = heading + np.array([0, 2.5, -2.5])
    scales = np.array([size * 1.4, size, size])
    return center + scales[:, None] * point(angles)


def draw_frame(ax, s, plan, t, title=None):
    ax.cla()
    ax.add_patch(Circle((0, 0), 1, facecolor=FILL, edgecolor=EDGE, linewidth=1.6, zorder=1))
    ax.text(0, 0, TARGET, ha="center", va="center", fontsize=8, color=EDGE)
    for i, j in enumerate(plan.sigma):
        position = intruder_position(s, plan, j, t)
        defender = point(defender_angle(s, plan, i, t))
        resolved = t >= plan.resolve[j]
        if not resolved:
            lost = not plan.captured[j] and (not plan.maneuvering[j] or t >= maneuver(s, j)[0])
            ax.plot(*np.stack([defender, position]).T, linestyle=":", linewidth=0.8,
                    color=RED if lost else "#6aa36a", zorder=2)
        reveal = maneuver(s, j)[0] if plan.maneuvering[j] else np.inf
        sprinting = reveal <= t < plan.resolve[j]
        times = np.linspace(max(0.0, t - 0.6), t, 16)
        trail = np.array([intruder_position(s, plan, j, u) for u in times])
        segments = np.stack([trail[:-1], trail[1:]], axis=1)
        alphas = np.linspace(0.05, 0.6, len(segments))
        fast = times[1:] > reveal
        colors = [(*(SPRINT_TRAIL if f else CRUISE_TRAIL), a) for f, a in zip(fast, alphas)]
        ax.add_collection(LineCollection(segments, colors=colors, linewidths=np.where(fast, 3.5, 2.5), zorder=2))
        if 0 <= t - reveal < PULSE:
            fade = (t - reveal) / PULSE
            ax.add_patch(Circle(position, 0.08 + 0.35 * fade, fill=False, edgecolor=SPRINT, linewidth=1.5, alpha=1 - fade, zorder=5))
        if plan.maneuvering[j] and t >= maneuver(s, j)[0]:
            perimeter_arrow(ax, s.entry[j], maneuver(s, j)[2], GROUP_COLORS[s.group_of[j] % 6])
        if resolved and plan.captured[j]:
            ax.plot(*position, marker="x", color="black", markersize=6, zorder=5)
        elif resolved:
            ax.plot(*position, marker="*", color=RED, markersize=12, markeredgecolor="black", markeredgewidth=0.5, zorder=5)
        else:
            nxt = intruder_position(s, plan, j, t + 1e-3)
            heading = np.arctan2(*(nxt - position)[::-1]) if np.linalg.norm(nxt - position) > 0 else np.arctan2(-position[1], -position[0])
            if sprinting:
                ratio = s.kinematics.sprint / s.speed[j]
                back = point(heading + np.pi)
                side = point(heading + np.pi / 2)
                for offset in (-0.035, 0.0, 0.035):
                    tail = position + 0.11 * back + offset * side
                    ax.plot(*np.stack([tail, tail + 0.09 * ratio * back]).T, color=SPRINT, linewidth=0.9, zorder=3)
                ax.add_patch(Polygon(triangle(position, heading, 0.09), closed=True, facecolor=SPRINT, edgecolor="black", linewidth=0.5, zorder=4))
            else:
                ax.add_patch(Polygon(triangle(position, heading), closed=True, facecolor=RED, edgecolor="black", linewidth=0.4, zorder=4))
        ax.add_patch(Circle(defender, 0.06, facecolor=BLUE, edgecolor="black", linewidth=0.5, zorder=4))
    for k, members in enumerate(s.groups):
        active = [j for j in members if plan.maneuvering[j] and maneuver(s, j)[0] <= t < plan.resolve[j]]
        if active:
            center = np.mean([intruder_position(s, plan, j, t) for j in active], axis=0)
            ratio = np.median(s.kinematics.sprint / s.speed[active])
            ax.text(*(center * (1 + 0.3 / np.linalg.norm(center))), f"M{k + 1} sprint {ratio:.1f}×", fontsize=7,
                    color=GROUP_COLORS[k % 6], ha="center", va="center", fontweight="bold", zorder=6)
    breaches = int(((t >= plan.resolve) & ~plan.captured).sum())
    captures = int(((t >= plan.resolve) & plan.captured).sum())
    sprinting = sum(1 for j in np.flatnonzero(plan.maneuvering) if maneuver(s, j)[0] <= t < plan.resolve[j])
    ax.text(-2.5, -2.5, f"t = {t:4.2f}   captured {captures}   breached {breaches}   sprinting {sprinting}", fontsize=8, va="bottom")
    ax.text(2.5, 2.5, "pink trail: cruise speed\norange: sprint, using the hidden speed reserve", fontsize=6.5, ha="right", va="top", color="#555555")
    if title:
        ax.set_title(title, fontsize=10)
    frame_axes(ax)


def title_of(plan):
    breaches = int((~plan.captured).sum())
    return f"{NAMES[plan.method]}: worst case {breaches} breach{'es' if breaches != 1 else ''} (W = {plan.worst:.0f})"


def animate(s, left, right, path, fps=25, seconds=8):
    end = 1.06 * max(left.resolve.max(), right.resolve.max())
    times = np.linspace(0, end, fps * seconds)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.4))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.01, wspace=0.02)

    def update(frame):
        for ax, plan in zip(axes, (left, right)):
            draw_frame(ax, s, plan, times[frame], title_of(plan))
        return []

    animation = FuncAnimation(fig, update, frames=len(times), blit=False)
    animation.save(path.with_suffix(".gif"), writer=PillowWriter(fps=fps), dpi=80)
    if shutil.which("ffmpeg"):
        animation.save(path.with_suffix(".mp4"), writer=FFMpegWriter(fps=fps, bitrate=2400), dpi=150)
    plt.close(fig)


def snapshots(s, left, right, path):
    reveal_end = max([maneuver(s, j)[0] for plan in (left, right) for j in np.flatnonzero(plan.maneuvering)] or [0.0])
    end = 1.02 * max(left.resolve.max(), right.resolve.max())
    moments = [0.0, reveal_end + 0.35 * (end - reveal_end), end]
    labels = ["start", "after the maneuvers", "end"]
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.9))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.01, wspace=0.02, hspace=0.1)
    for row, plan in enumerate((left, right)):
        for column, (moment, label) in enumerate(zip(moments, labels)):
            draw_frame(axes[row][column], s, plan, moment, f"{NAMES[plan.method]}, {label}")
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


def scenario_figure(s, inst, path):
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.add_patch(Circle((0, 0), 1, facecolor=FILL, edgecolor=EDGE, linewidth=1.6))
    ax.text(0, 0, TARGET, ha="center", va="center", fontsize=9, color=EDGE)
    for k, members in enumerate(s.groups):
        color = GROUP_COLORS[k % 6]
        for j in members:
            entry = point(s.entry[j])
            ax.plot(*np.stack([s.start[j], entry]).T, color=RED, alpha=0.35, linewidth=1.2)
            ax.add_patch(Circle(s.start[j], 0.13, fill=False, edgecolor=color, linewidth=1.5, zorder=3))
            ax.add_patch(Polygon(triangle(s.start[j], np.arctan2(*(entry - s.start[j])[::-1])), closed=True,
                                 facecolor=RED, edgecolor="black", linewidth=0.4, zorder=4))
            perimeter_arrow(ax, s.entry[j], maneuver(s, j)[2], color, radius=1.17 + 0.05 * (k % 2))
        center = s.start[members].mean(axis=0)
        ax.text(*(center * 1.12), f"M{k + 1}", color=color, fontsize=9, ha="center", va="center", fontweight="bold")
    for angle in s.theta:
        ax.add_patch(Circle(point(angle), 0.06, facecolor=BLUE, edgecolor="black", linewidth=0.5, zorder=4))
    valid = nominal_valid(s).mean()
    vulnerable = len(np.concatenate(inst.events)) / (s.n * s.n)
    ax.set_title(f"{s.n} defenders, {s.n} intruders, {len(s.groups)} possible maneuvers, Γ = {inst.gamma}\n"
                 f"nominally valid pairs {valid:.0%}, made invalid by some maneuver {vulnerable:.0%}", fontsize=9)
    frame_axes(ax)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int)
    parser.add_argument("--n", type=int, default=24)
    parser.add_argument("--group", type=int, default=4)
    parser.add_argument("--gamma", type=int, default=2)
    parser.add_argument("--sprint", type=float, default=Kinematics().sprint)
    parser.add_argument("--budget", type=float)
    parser.add_argument("--pairs", default="nominal:decoder,averaged:decoder,strict:decoder,nominal:ga")
    parser.add_argument("--params-file", default="results/irace/best_params.json")
    args = parser.parse_args()
    evaluate.warmup()
    operators.warmup()
    params = json.loads(Path(args.params_file).read_text()) if Path(args.params_file).exists() else {}
    budget = args.budget if args.budget is not None else args.n / 10
    kinematics = Kinematics(sprint=args.sprint)
    seed = args.seed if args.seed is not None else find_seed(args.n, args.group, args.gamma, budget, params, kinematics)
    s = make_scenario(args.n, args.group, seed, kinematics)
    inst = build_instance(s, args.gamma, seed)
    plans = solve(s, inst, budget, params)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "summary.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["seed", "method", "travel", "worst_case_breaches", "certified_W", "worst_maneuvers"])
        for plan in plans.values():
            travel = sum(inst.c[i, j] % BREACH for i, j in enumerate(plan.sigma)) / SCALE
            row = [seed, plan.method, f"{travel:.2f}", int((~plan.captured).sum()), int(plan.worst),
                   " ".join(f"M{k + 1}" for k in sorted(plan.active))]
            writer.writerow(row)
            print(*row)
    scenario_figure(s, inst, OUT / "scenario")
    for pair in args.pairs.split(","):
        a, b = pair.split(":")
        name = f"{a}_vs_{b}"
        snapshots(s, plans[a], plans[b], OUT / f"snapshots_{name}")
        animate(s, plans[a], plans[b], OUT / name)
        print(f"wrote {name}")


if __name__ == "__main__":
    main()
