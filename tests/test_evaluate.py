import itertools
from math import comb

import numpy as np
import pytest

from rap.evaluate import (certify, compressed_coverage, enumerate_worst, greedy_worst, penalties,
                          swap_delta, top_sum, two_swap, warmup, worst, worst_disjoint)
from rap.generators import make
from rap.robust_milp import max_coverage


def brute_force(inst, sigma):
    n = inst.n
    used = {i * n + sigma[i] for i in range(n)}
    best = 0.0
    for size in range(inst.budget + 1):
        for S in itertools.combinations(range(inst.K), size):
            pairs = set().union(*(set(inst.events[k].tolist()) for k in S)) if S else set()
            best = max(best, sum(inst.pf[e] for e in pairs & used))
    return inst.nominal_cost(sigma) + best


@pytest.fixture(scope="module", autouse=True)
def compiled():
    warmup()


@pytest.mark.parametrize("seed", range(40))
def test_disjoint_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    inst = make("synthetic", 7, int(rng.integers(2, 5)), int(rng.integers(1, 4)), 2, False, seed)
    for _ in range(25):
        sigma = rng.permutation(inst.n)
        assert worst(inst, sigma) == brute_force(inst, sigma)
        value, S = certify(inst, sigma)
        assert value == brute_force(inst, sigma)
        assert len(S) == inst.budget


@pytest.mark.parametrize("seed", range(20))
def test_overlap_enumeration_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    inst = make("synthetic", 7, int(rng.integers(2, 6)), int(rng.integers(1, 4)), 2, True, seed)
    for _ in range(10):
        sigma = rng.permutation(inst.n)
        assert worst(inst, sigma) == brute_force(inst, sigma)
        assert certify(inst, sigma)[0] == brute_force(inst, sigma)


def test_incremental_delta_matches_full_evaluation():
    rng = np.random.default_rng(0)
    inst = make("synthetic", 30, 8, 3, 3, False, 1)
    eop = inst.event_of_pair
    for _ in range(2000):
        sigma = rng.permutation(inst.n)
        pi = penalties(sigma, eop, inst.pf, inst.n, inst.K)
        top = top_sum(pi, inst.budget)
        i1, i2 = rng.choice(inst.n, 2, replace=False)
        delta = swap_delta(sigma, pi, top, i1, i2, inst.cf, inst.pf, eop, inst.n, inst.budget)
        swapped = sigma.copy()
        swapped[i1], swapped[i2] = swapped[i2], swapped[i1]
        assert abs((worst(inst, swapped) - worst(inst, sigma)) - delta) < 1e-9


def test_local_search_never_worsens_and_reports_true_value():
    rng = np.random.default_rng(3)
    inst = make("synthetic", 25, 6, 2, 3, False, 4)
    for seed in range(20):
        sigma = rng.permutation(inst.n)
        before = worst(inst, sigma)
        value = two_swap(sigma, inst.cf, inst.pf, inst.event_of_pair, inst.n, inst.K, inst.budget, 50, seed)
        assert value <= before
        assert value == worst(inst, sigma)
        assert sorted(sigma) == list(range(inst.n))


@pytest.mark.parametrize("seed", range(10))
def test_greedy_and_milp_coverage(seed):
    rng = np.random.default_rng(seed)
    inst = make("synthetic", 12, 6, 3, 2, True, seed)
    sigma = rng.permutation(inst.n)
    cover, w = compressed_coverage(inst, sigma)
    exact, _ = enumerate_worst(cover, w, inst.budget)
    greedy, S = greedy_worst(cover, w, inst.budget)
    milp_value, _ = max_coverage(cover, w, inst.budget)
    assert greedy <= exact + 1e-9
    assert greedy >= (1 - 1 / np.e) * exact - 1e-9
    assert abs(milp_value - exact) < 1e-6
    assert len(set(S.tolist())) == inst.budget


def test_enumeration_count_is_combinatorial():
    inst = make("synthetic", 12, 6, 2, 2, True, 0)
    assert comb(inst.K, inst.budget) == 15
