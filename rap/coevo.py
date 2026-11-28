from dataclasses import dataclass
from math import comb

import numpy as np

from rap.evaluate import certify, coverage, greedy_worst, penalty_matrix
from rap.ga import Clock, Run, seeds
from rap.operators import crossover, diversity, swap_mutation, tournament


@dataclass
class CoevoParams:
    plans: int = 40
    adversaries: int = 40
    tournament: int = 3
    p_cross: float = 0.9
    p_mut: float = 0.3
    archive: int = 30
    certify_every: int = 10
    elite: int = 2


class Arena:
    def __init__(self, inst):
        self.inst = inst
        self.ptr, self.idx = inst.pair_events

    def exposure(self, plans):
        inst = self.inst
        pairs = [coverage(s, self.ptr, self.idx, inst.pf, inst.n, inst.K) for s in plans]
        covers = np.stack([c for c, _ in pairs])
        weights = np.stack([w for _, w in pairs])
        nominal = np.array([inst.nominal_cost(s) for s in plans])
        return covers, weights, nominal


def jensen_fitness(damage):
    rank = np.argsort(np.argsort(-damage, axis=1), axis=1)
    best_rank = rank.min(axis=0)
    mean = damage.mean(axis=0)
    return best_rank - mean / (mean.max() + 1.0)


def recombine(s1, s2, rng):
    pool = np.union1d(s1, s2)
    return np.sort(rng.choice(pool, s1.size, replace=False))


def mutate(S, K, rng):
    outside = np.setdiff1d(np.arange(K), S)
    if outside.size == 0:
        return S
    S = S.copy()
    S[rng.integers(S.size)] = rng.choice(outside)
    return np.sort(S)


def initial_adversaries(arena, plans, size, rng):
    inst = arena.inst
    size = min(size, comb(inst.K, inst.budget))
    covers, weights, _ = arena.exposure(plans)
    found = {tuple(greedy_worst(c, w, inst.budget)[1]) for c, w in zip(covers, weights)}
    while len(found) < size:
        found.add(tuple(np.sort(rng.choice(inst.K, inst.budget, replace=False))))
    return np.array(sorted(found)[:size], np.int64)


def next_plans(plans, fitness, params, rng):
    order = np.argsort(fitness)[:params.elite]
    children = [plans[i].copy() for i in order]
    while len(children) < params.plans:
        a = tournament(fitness, min(params.tournament, len(plans)), rng)
        b = tournament(fitness, min(params.tournament, len(plans)), rng)
        child = crossover(plans[a], plans[b], rng) if rng.random() < params.p_cross else plans[a].copy()
        if rng.random() < params.p_mut:
            swap_mutation(child, rng)
        children.append(child)
    return children


def next_adversaries(adversaries, fitness, params, K, rng):
    order = np.argsort(fitness)[:params.elite]
    children = [adversaries[i] for i in order]
    while len(children) < params.adversaries:
        a = tournament(fitness, min(params.tournament, len(adversaries)), rng)
        b = tournament(fitness, min(params.tournament, len(adversaries)), rng)
        child = recombine(adversaries[a], adversaries[b], rng) if rng.random() < params.p_cross else adversaries[a]
        if rng.random() < params.p_mut:
            child = mutate(child, K, rng)
        children.append(child)
    return np.array(children, np.int64)


def complete(S, K, g):
    S = list(dict.fromkeys(int(k) for k in S))
    S += [k for k in range(K) if k not in S][:g - len(S)]
    return tuple(sorted(S))


def run(inst, budget, seed, params=CoevoParams()):
    rng = np.random.default_rng(seed)
    clock = Clock(budget)
    arena = Arena(inst)
    plans = seeds(inst) + [rng.permutation(inst.n) for _ in range(params.plans - 3)]
    adversaries = initial_adversaries(arena, plans, params.adversaries, rng)
    archive = {}
    best, best_value, found, evaluations = None, np.inf, 0.0, 0
    history = []
    generation = 0
    while not clock.expired():
        covers, weights, nominal = arena.exposure(plans)
        stored = np.array(list(archive), np.int64).reshape(-1, inst.budget)
        damage = penalty_matrix(covers, weights, np.vstack([adversaries, stored]))
        plan_fitness = nominal + damage.max(axis=1)
        evaluations += len(plans)
        for i in np.argsort(plan_fitness)[:params.elite]:
            column = int(damage[i].argmax())
            chosen = adversaries[column] if column < len(adversaries) else stored[column - len(adversaries)]
            archive[complete(chosen, inst.K, inst.budget)] = generation
        if generation % params.certify_every == 0:
            leader = plans[int(plan_fitness.argmin())]
            value, S = certify(inst, leader)
            archive[complete(S, inst.K, inst.budget)] = generation
            if value < best_value:
                best, best_value, found = leader.copy(), value, clock.elapsed()
        while len(archive) > params.archive:
            del archive[min(archive, key=archive.get)]
        history.append({
            "generation": generation,
            "time": clock.elapsed(),
            "best_internal": float(plan_fitness.min()),
            "best_certified": float(best_value),
            "diversity": diversity(plans, rng),
            "archive": len(archive),
        })
        adversary_fitness = jensen_fitness(damage[:, :len(adversaries)])
        plans = next_plans(plans, plan_fitness, params, rng)
        adversaries = next_adversaries(adversaries, adversary_fitness, params, inst.K, rng)
        generation += 1
    for sigma in plans[:params.elite]:
        value, _ = certify(inst, sigma)
        if value < best_value:
            best, best_value, found = sigma.copy(), value, clock.elapsed()
    return Run(best, best_value, evaluations, found, history)
