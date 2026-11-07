import itertools

import numpy as np
import pytest

from rap.baselines import averaged, hungarian
from rap.evaluate import warmup, worst
from rap.generators import make
from rap.instance import Instance


@pytest.fixture(scope="module", autouse=True)
def compiled():
    warmup()


def optimum(inst):
    return min(worst(inst, np.array(q)) for q in itertools.permutations(range(inst.n)))


def test_full_budget_equals_assignment_with_penalised_costs():
    inst = make("synthetic", 7, 3, 3, 2, False, 0)
    cost = inst.c + inst.p * inst.vulnerable.reshape(inst.n, inst.n)
    sigma = hungarian(cost)
    assert worst(inst, sigma) == pytest.approx(cost[np.arange(inst.n), sigma].sum())
    assert optimum(inst) == pytest.approx(cost[np.arange(inst.n), sigma].sum())


def test_star_events_reduce_to_bertsimas_sim():
    rng = np.random.default_rng(1)
    n, gamma = 6, 2
    c = rng.integers(1, 20, (n, n))
    p = rng.integers(1, 40, (n, n))
    events = tuple(np.sort(i * n + rng.choice(n, 3, replace=False)) for i in range(n))
    inst = Instance(c=c, p=p, events=events, gamma=gamma)
    vulnerable = inst.vulnerable
    for q in itertools.permutations(range(n)):
        sigma = np.array(q)
        used = [i * n + sigma[i] for i in range(n)]
        deviations = sorted((inst.pf[e] for e in used if vulnerable[e]), reverse=True)
        assert worst(inst, sigma) == pytest.approx(inst.nominal_cost(sigma) + sum(deviations[:gamma]))


def test_two_scenario_min_max_reduction():
    rng = np.random.default_rng(7)
    n = 6
    c1, c2 = rng.integers(0, 30, (n, n)), rng.integers(0, 30, (n, n))
    c = np.minimum(c1, c2)
    p = np.abs(c1 - c2)
    first = np.flatnonzero((c1 > c2).ravel())
    second = np.flatnonzero((c2 > c1).ravel())
    inst = Instance(c=c, p=p, events=(first, second), gamma=1)
    for q in itertools.permutations(range(n)):
        sigma = np.array(q)
        min_max = max(c1[np.arange(n), sigma].sum(), c2[np.arange(n), sigma].sum())
        assert worst(inst, sigma) == pytest.approx(min_max)


@pytest.mark.parametrize("seed", range(10))
def test_average_scenario_is_k_over_gamma_approximation(seed):
    rng = np.random.default_rng(seed)
    inst = make("synthetic", 7, int(rng.integers(2, 5)), int(rng.integers(1, 3)), 3, False, seed)
    assert worst(inst, averaged(inst)) <= (inst.K / inst.budget) * optimum(inst) + 1e-9
