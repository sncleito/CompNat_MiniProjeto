import itertools

import numpy as np
import pytest

from rap import coevo, decoder, ga
from rap.evaluate import warmup, worst
from rap.generators import is_star, make, validate
from rap.instance import Instance
from rap.operators import crossover, cycle, pmx, swap_mutation
from rap.operators import warmup as warmup_operators
from rap.robust_milp import solve_disjoint, solve_overlap_safe


@pytest.fixture(scope="module", autouse=True)
def compiled():
    warmup()
    warmup_operators()


def optimum(inst):
    return min(worst(inst, np.array(q)) for q in itertools.permutations(range(inst.n)))


@pytest.mark.parametrize("seed", range(6))
def test_milp_is_optimal_on_small_instances(seed):
    inst = make("synthetic", 7, 3, 2, 3, False, seed)
    outcome = solve_disjoint(inst, 60)
    assert outcome.status == 0
    assert worst(inst, outcome.sigma) == pytest.approx(optimum(inst))
    assert outcome.objective == pytest.approx(optimum(inst))


def test_safe_approximation_is_an_upper_bound():
    inst = make("synthetic", 8, 4, 2, 2, True, 3)
    outcome = solve_overlap_safe(inst, 60)
    assert outcome.status == 0
    assert worst(inst, outcome.sigma) <= outcome.objective + 1e-6
    assert outcome.objective >= optimum(inst) - 1e-6


def test_operators_produce_permutations():
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(2, 40))
        p1, p2 = rng.permutation(n), rng.permutation(n)
        a, b = np.sort(rng.choice(n + 1, 2, replace=False))
        for child in (pmx(p1, p2, a, b), cycle(p1, p2), crossover(p1, p2, rng)):
            assert sorted(child.tolist()) == list(range(n))
        child = cycle(p1, p2)
        assert np.all((child == p1) | (child == p2))
        swap_mutation(child, rng)
        assert sorted(child.tolist()) == list(range(n))


def test_pmx_keeps_segment_of_first_parent():
    p1, p2 = np.array([0, 1, 2, 3, 4, 5]), np.array([5, 4, 3, 2, 1, 0])
    child = pmx(p1, p2, 2, 4)
    assert child[2:4].tolist() == [2, 3]


def test_ga_decoder_and_coevo_are_deterministic_and_valid():
    disjoint = make("synthetic", 20, 5, 2, 3, False, 0)
    overlap = make("synthetic", 16, 5, 2, 3, True, 0)
    params = ga.GAParams(pop_size=12)
    first, second = (ga.run(disjoint, 0.5, 11, params) for _ in range(2))
    assert first.value == second.value and np.array_equal(first.sigma, second.sigma)
    assert first.value == worst(disjoint, first.sigma)
    dec = decoder.run(disjoint, 0.5, 11, decoder.DecoderParams(mu=2, offspring=6))
    assert dec.value == worst(disjoint, dec.sigma)
    co = coevo.run(overlap, 0.5, 11, coevo.CoevoParams(plans=10, adversaries=10, certify_every=2))
    assert co.value == worst(overlap, co.sigma)
    assert sorted(co.sigma.tolist()) == list(range(overlap.n))


@pytest.mark.parametrize("kind", ["synthetic", "geometric"])
@pytest.mark.parametrize("overlap", [False, True])
def test_generator_invariants(kind, overlap):
    for seed in range(5):
        inst = make(kind, 40, 8, 3, 3, overlap, seed)
        validate(inst, disjoint=not overlap)
        assert all(not is_star(e, inst.n) for e in inst.events)
        if not overlap:
            assert inst.disjoint
        assert inst.K == 8


def test_instance_round_trip(tmp_path):
    inst = make("geometric", 15, 4, 2, 3, False, 2)
    inst.meta["name"] = "x"
    inst.save(tmp_path / "x.npz")
    back = Instance.load(tmp_path / "x.npz")
    assert np.array_equal(back.c, inst.c) and np.array_equal(back.p, inst.p)
    assert all(np.array_equal(a, b) for a, b in zip(back.events, inst.events))
    assert back.gamma == inst.gamma and back.meta["name"] == "x"


def test_methods_respect_the_time_budget():
    import time
    disjoint = make("synthetic", 120, 10, 3, 3, False, 5)
    for runner in (lambda: ga.run(disjoint, 1.0, 1), lambda: decoder.run(disjoint, 1.0, 1)):
        start = time.perf_counter()
        runner()
        assert time.perf_counter() - start < 2.0
    start = time.perf_counter()
    solve_disjoint(disjoint, 1.0)
    assert time.perf_counter() - start < 2.5
