import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from rap.instance import Instance

NOMINAL_INVALID = 10**5
MAX_ATTEMPTS = 50


def is_star(event, n):
    agents, tasks = np.divmod(event, n)
    return len(np.unique(agents)) == 1 or len(np.unique(tasks)) == 1


def validate(inst, disjoint):
    if any(len(e) == 0 for e in inst.events):
        raise ValueError("empty event")
    if any(is_star(e, inst.n) for e in inst.events):
        raise ValueError("star event")
    if disjoint and not inst.disjoint:
        raise ValueError("events overlap")
    rows, cols = linear_sum_assignment(inst.c)
    if inst.c[rows, cols].max() >= NOMINAL_INVALID:
        raise ValueError("no nominally valid assignment")


def blocks(n, K, rho, rng):
    g = math.ceil(math.sqrt(K / rho))
    if n < 2 * g:
        raise ValueError(f"n={n} too small for K={K}")
    agents = np.array_split(rng.permutation(n), g)
    tasks = np.array_split(rng.permutation(n), g)
    chosen = rng.choice(g * g, K, replace=False)
    return [np.sort((agents[b // g][:, None] * n + tasks[b % g][None, :]).ravel()) for b in chosen]


def random_rectangles(n, K, rho, rng):
    side = max(2, round(n / math.ceil(math.sqrt(K / rho))))
    events = []
    for _ in range(K):
        agents = rng.choice(n, side, replace=False)
        tasks = rng.choice(n, side, replace=False)
        events.append(np.sort((agents[:, None] * n + tasks[None, :]).ravel()))
    return events


def synthetic_once(n, K, gamma, alpha, overlap, rng, rho, discount):
    c = rng.integers(1, 101, (n, n))
    events = random_rectangles(n, K, rho, rng) if overlap else blocks(n, K, rho, rng)
    flat = c.ravel()
    vulnerable = np.unique(np.concatenate(events))
    flat[vulnerable] = np.ceil(flat[vulnerable] * discount).astype(flat.dtype)
    return c, alpha * c, tuple(events)


def arc(a, b):
    return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def maneuver(group, theta, phi, deadline, valid, rng, tries=20):
    n = len(theta)
    event = np.empty(0, np.int64)
    for _ in range(tries):
        delta = rng.choice([-1, 1]) * rng.uniform(np.pi / 6, np.pi / 3)
        still = arc(theta[:, None], phi[group][None, :] + delta) <= deadline[group][None, :]
        agents, cols = np.nonzero(valid[:, group] & ~still)
        event = np.sort(agents * n + group[cols])
        if len(event) and not is_star(event, n):
            return event
    return event


def geometric_once(n, K, gamma, alpha, overlap, rng):
    theta = 2 * np.pi * np.arange(n) / n + rng.uniform(-np.pi / n, np.pi / n, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    radius = rng.uniform(1.2, 2.0, n)
    speed = rng.uniform(0.7, 1.0, n)
    reach = arc(theta[:, None], phi[None, :])
    deadline = (radius - 1) / speed
    valid = reach <= deadline[None, :]
    c = np.where(valid, np.rint(100 * reach).astype(np.int64) + 1, NOMINAL_INVALID)
    if overlap:
        size = max(2, round(1.5 * n / K))
        groups = [rng.choice(n, size, replace=False) for _ in range(K)]
    else:
        groups = np.array_split(rng.permutation(n), K)
    events = [maneuver(group, theta, phi, deadline, valid, rng) for group in groups]
    p = np.where(valid, alpha * c, 0)
    return c, p, tuple(events), {"theta": theta.tolist(), "phi": phi.tolist(),
                                 "radius": radius.tolist(), "speed": speed.tolist()}


def make(kind, n, K, gamma, alpha, overlap, seed, rho=0.6, discount=0.5):
    discards = []
    for attempt in range(MAX_ATTEMPTS):
        rng = np.random.default_rng([seed, attempt])
        extra = {}
        if kind == "synthetic":
            c, p, events = synthetic_once(n, K, gamma, alpha, overlap, rng, rho, discount)
        elif kind == "geometric":
            c, p, events, extra = geometric_once(n, K, gamma, alpha, overlap, rng)
        else:
            raise ValueError(f"unknown kind {kind}")
        meta = {"kind": kind, "n": n, "K": K, "gamma": gamma, "alpha": alpha,
                "overlap": overlap, "seed": seed, "attempt": attempt, "discards": discards, **extra}
        inst = Instance(c=c, p=p, events=events, gamma=gamma, meta=meta)
        try:
            validate(inst, disjoint=not overlap)
            return inst
        except ValueError as reason:
            discards.append(str(reason))
    raise RuntimeError(f"no valid instance after {MAX_ATTEMPTS} attempts: {discards[-3:]}")
