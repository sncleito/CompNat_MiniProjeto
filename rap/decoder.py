from dataclasses import dataclass

import numpy as np

from rap.baselines import hungarian
from rap.evaluate import two_swap, worst
from rap.ga import Clock, Run


@dataclass
class DecoderParams:
    mu: int = 5
    offspring: int = 20
    step: float = 0.2
    polish_passes: int = 5


class Decoder:
    def __init__(self, inst):
        self.inst = inst

    def __call__(self, weights):
        inst = self.inst
        load = np.zeros(inst.n * inst.n)
        for k, event in enumerate(inst.events):
            load[event] += weights[k]
        cost = inst.cf + np.minimum(load, 1.0) * inst.pf
        return hungarian(cost.reshape(inst.n, inst.n))


def run(inst, budget, seed, params=DecoderParams()):
    rng = np.random.default_rng(seed)
    clock = Clock(budget)
    decode = Decoder(inst)
    best, best_value, found, evaluations = None, np.inf, 0.0, 0

    def assess(weights):
        nonlocal best, best_value, found, evaluations
        sigma = decode(weights)
        value = worst(inst, sigma)
        evaluations += 1
        if value < best_value:
            best, best_value, found = sigma, value, clock.elapsed()
            polish()
        return value

    def polish():
        nonlocal best, best_value, found
        if not inst.disjoint or params.polish_passes == 0 or clock.expired():
            return
        sigma = best.copy()
        value = two_swap(sigma, inst.cf, inst.pf, inst.event_of_pair, inst.n, inst.K,
                         inst.budget, params.polish_passes, seed + evaluations)
        if value < best_value:
            best, best_value, found = sigma, value, clock.elapsed()

    starts = [np.full(inst.K, inst.budget / inst.K), np.zeros(inst.K), np.ones(inst.K)]
    while len(starts) < params.mu:
        starts.append(rng.uniform(0, 1, inst.K))
    genomes = np.array(starts[:params.mu])
    fitness = np.array([assess(w) for w in genomes])
    step = params.step
    history = []
    while not clock.expired():
        before = fitness.min()
        centroid = genomes.mean(axis=0)
        children = np.clip(centroid + step * rng.standard_normal((params.offspring, inst.K)), 0, 1)
        child_fitness = []
        for w in children:
            if clock.expired():
                break
            child_fitness.append(assess(w))
        pool = np.vstack([children[:len(child_fitness)], genomes])
        pool_fitness = np.concatenate([child_fitness, fitness])
        keep = np.argsort(pool_fitness, kind="stable")[:params.mu]
        genomes, fitness = pool[keep], pool_fitness[keep]
        step = min(0.5, step * 1.2) if fitness.min() <= before and len(child_fitness) and min(child_fitness) <= before else max(0.005, step * 0.85)
        history.append({
            "generation": len(history),
            "time": clock.elapsed(),
            "best": float(best_value),
            "population_best": float(fitness.min()),
            "mean": float(fitness.mean()),
            "step": step,
        })
    return Run(best, best_value, evaluations, found, history)
