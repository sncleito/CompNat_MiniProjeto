import time
from dataclasses import dataclass

import numpy as np

from rap.baselines import hungarian, scaled
from rap.evaluate import two_swap, worst
from rap.operators import crossover, diversity, swap_mutation, tournament


@dataclass
class GAParams:
    pop_size: int = 60
    tournament: int = 3
    p_cross: float = 0.9
    p_mut: float = 0.2
    p_ls: float = 0.5
    ls_passes: int = 2
    elite: int = 2


@dataclass
class Run:
    sigma: np.ndarray
    value: float
    evaluations: int
    time_to_best: float
    history: list


class Clock:
    def __init__(self, budget):
        self.budget = budget
        self.start = time.perf_counter()

    def elapsed(self):
        return time.perf_counter() - self.start

    def expired(self):
        return self.elapsed() >= self.budget


class Evaluator:
    def __init__(self, inst, clock, local_search, ls_passes, rng):
        self.inst, self.clock, self.rng = inst, clock, rng
        self.local_search = local_search and inst.disjoint
        self.ls_passes = ls_passes
        self.best, self.best_value, self.found, self.count = None, np.inf, 0.0, 0

    def __call__(self, sigma, improve):
        inst = self.inst
        if improve and self.local_search:
            seed = int(self.rng.integers(2**31))
            value = two_swap(sigma, inst.cf, inst.pf, inst.event_of_pair, inst.n, inst.K,
                             inst.budget, self.ls_passes, seed)
        else:
            value = worst(inst, sigma)
        self.count += 1
        if value < self.best_value:
            self.best, self.best_value, self.found = sigma.copy(), value, self.clock.elapsed()
        return value


def seeds(inst):
    return [hungarian(scaled(inst, lam)) for lam in (0.0, inst.budget / inst.K, 1.0)]


def initial_population(inst, params, evaluate, rng, clock):
    population = seeds(inst)
    while len(population) < params.pop_size:
        population.append(rng.permutation(inst.n))
    fitness = []
    for sigma in population:
        if clock.expired() and fitness:
            break
        fitness.append(evaluate(sigma, rng.random() < params.p_ls))
    return population[:len(fitness)], np.array(fitness)


def breed(population, fitness, params, rng):
    a = tournament(fitness, min(params.tournament, len(population)), rng)
    b = tournament(fitness, min(params.tournament, len(population)), rng)
    if rng.random() < params.p_cross:
        child = crossover(population[a], population[b], rng)
    else:
        child = population[a].copy()
    if rng.random() < params.p_mut:
        swap_mutation(child, rng)
    return child, min(fitness[a], fitness[b])


def run(inst, budget, seed, params=GAParams(), local_search=True):
    rng = np.random.default_rng(seed)
    clock = Clock(budget)
    evaluate = Evaluator(inst, clock, local_search, params.ls_passes, rng)
    population, fitness = initial_population(inst, params, evaluate, rng, clock)
    history = []
    while not clock.expired():
        order = np.argsort(fitness)[:params.elite]
        children = [population[i].copy() for i in order]
        child_fitness = [fitness[i] for i in order]
        seen = {c.tobytes() for c in children}
        improved = attempts = 0
        while len(children) < params.pop_size and attempts < 5 * params.pop_size and not clock.expired():
            attempts += 1
            child, parent_value = breed(population, fitness, params, rng)
            if child.tobytes() in seen:
                swap_mutation(child, rng)
            value = evaluate(child, rng.random() < params.p_ls)
            if child.tobytes() in seen:
                continue
            seen.add(child.tobytes())
            children.append(child)
            child_fitness.append(value)
            improved += value < parent_value
        population, fitness = children, np.array(child_fitness)
        history.append({
            "generation": len(history),
            "time": clock.elapsed(),
            "best": float(fitness.min()),
            "mean": float(fitness.mean()),
            "worst": float(fitness.max()),
            "diversity": diversity(population, rng),
            "improved": improved / max(len(children) - len(order), 1),
        })
    return Run(evaluate.best, evaluate.best_value, evaluate.count, evaluate.found, history)
