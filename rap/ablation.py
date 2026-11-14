from dataclasses import dataclass

import numpy as np

from rap.baselines import hungarian
from rap.decoder import Decoder
from rap.evaluate import penalties, two_swap, worst
from rap.ga import Clock, Run


@dataclass
class AblationParams:
    polish_passes: int = 1
    rho: float = 1.0
    patience: int = 10


class Tracker:
    """Same assess-and-polish rule as the decoder."""

    def __init__(self, inst, budget, seed, passes):
        self.inst, self.seed, self.passes = inst, seed, passes
        self.clock = Clock(budget)
        self.best, self.value, self.found, self.evaluations = None, np.inf, 0.0, 0
        self.history = []

    def keep(self, sigma, value):
        self.best, self.value, self.found = sigma, value, self.clock.elapsed()
        self.history.append({"time": self.found, "best": float(value)})

    def assess(self, sigma):
        value = worst(self.inst, sigma)
        self.evaluations += 1
        if value < self.value:
            self.keep(sigma, value)
            self.polish(self.passes)
        return value

    def polish(self, passes):
        inst = self.inst
        if passes == 0 or self.clock.expired():
            return False
        sigma = self.best.copy()
        value = two_swap(sigma, inst.cf, inst.pf, inst.event_of_pair, inst.n, inst.K,
                         inst.budget, passes, self.seed + self.evaluations)
        if value < self.value:
            self.keep(sigma, value)
            return True
        return False

    def result(self):
        return Run(self.best, self.value, self.evaluations, self.found, self.history)


def starts(inst):
    return [np.full(inst.K, inst.budget / inst.K), np.zeros(inst.K), np.ones(inst.K)]


def random_weights(inst, budget, seed, params=AblationParams()):
    rng = np.random.default_rng(seed)
    tracker, decode = Tracker(inst, budget, seed, params.polish_passes), Decoder(inst)
    for weights in starts(inst):
        tracker.assess(decode(weights))
    while not tracker.clock.expired():
        tracker.assess(decode(rng.uniform(0, 1, inst.K)))
    return tracker.result()


def starts_ls(inst, budget, seed, params=AblationParams()):
    tracker, decode = Tracker(inst, budget, seed, 0), Decoder(inst)
    best, history = Run(None, np.inf, 0, 0.0, []), []
    for weights in starts(inst):
        tracker.best, tracker.value = None, np.inf
        tracker.assess(decode(weights))
        while tracker.polish(1):
            tracker.evaluations += 1
        if tracker.value < best.value:
            best = Run(tracker.best, tracker.value, 0, tracker.found, [])
            history.append({"time": tracker.found, "best": float(tracker.value)})
    return Run(best.sigma, best.value, tracker.evaluations, best.time_to_best, history)


def project(weights, budget):
    clipped = np.clip(weights, 0, 1)
    if clipped.sum() <= budget:
        return clipped
    low, high = 0.0, float(weights.max())
    for _ in range(60):
        middle = (low + high) / 2
        if np.clip(weights - middle, 0, 1).sum() > budget:
            low = middle
        else:
            high = middle
    return np.clip(weights - high, 0, 1)


def priced(inst, weights):
    load = np.zeros(inst.n * inst.n)
    for k, event in enumerate(inst.events):
        load[event] += weights[k]
    cost = (inst.cf + np.minimum(load, 1.0) * inst.pf).reshape(inst.n, inst.n)
    sigma = hungarian(cost)
    return sigma, float(cost[np.arange(inst.n), sigma].sum())


def subgradient(inst, budget, seed, params=AblationParams()):
    tracker, decode = Tracker(inst, budget, seed, params.polish_passes), Decoder(inst)
    for weights in starts(inst)[1:]:
        tracker.assess(decode(weights))
    weights = starts(inst)[0]
    bound, rho, stall = -np.inf, params.rho, 0
    while not tracker.clock.expired():
        sigma, dual = priced(inst, weights)
        tracker.assess(sigma)
        if dual > bound + 1e-9:
            bound, stall = dual, 0
        else:
            stall += 1
        if stall >= params.patience:
            rho, stall = rho / 2, 0
        slope = penalties(sigma, inst.event_of_pair, inst.pf, inst.n, inst.K)
        gap = tracker.value - dual
        if gap <= 1e-9 or not slope.any() or rho < 1e-6:
            break
        weights = project(weights + rho * gap / (slope @ slope) * slope, inst.budget)
    run = tracker.result()
    run.history.append({"time": tracker.clock.elapsed(), "best": float(run.value), "dual": float(bound)})
    return run
