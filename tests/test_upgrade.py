import numpy as np
import pytest

from rap import ablation
from rap.baselines import averaged
from rap.evaluate import warmup, worst
from rap.generators import make
from rap.methods import execute
from rap.robust_milp import solve_disjoint, solve_disjoint_rsome


@pytest.fixture(scope="module", autouse=True)
def compiled():
    warmup()


@pytest.fixture(scope="module")
def inst():
    instance = make("synthetic", 30, 5, 2, 3, False, 1)
    instance.meta["name"] = "upgrade_test"
    return instance


def test_projection_lands_in_the_budget_polytope():
    rng = np.random.default_rng(0)
    for _ in range(50):
        point = ablation.project(rng.uniform(-1, 2, 8), 3)
        assert point.min() >= 0 and point.max() <= 1 and point.sum() <= 3 + 1e-9
    inside = np.array([0.5, 0.2, 0.0, 1.0])
    assert np.allclose(ablation.project(inside, 3), inside)


@pytest.mark.parametrize("method", ["random_weights", "starts_ls", "subgradient"])
def test_ablations_never_lose_to_the_averaged_start(inst, method):
    record, _ = execute(inst, method, 0, 0.5, {})
    assert record["certified"] <= worst(inst, averaged(inst))
    assert record["certified"] == pytest.approx(record["reported"])


def test_subgradient_dual_is_a_lower_bound(inst):
    optimum = solve_disjoint(inst, 60)
    assert optimum.status == 0
    _, history = execute(inst, "subgradient", 0, 1.0, {})
    assert history[-1]["dual"] <= optimum.objective + 1e-6


def test_new_methods_reject_overlapping_events():
    overlapping = make("synthetic", 12, 4, 2, 1, True, 3)
    with pytest.raises(ValueError):
        execute(overlapping, "subgradient", 0, 0.2, {})


@pytest.mark.parametrize("method", ["gurobi", "gurobi_avg", "gurobi_dec"])
def test_gurobi_matches_highs_on_a_small_instance(inst, method):
    pytest.importorskip("gurobipy")
    optimum = solve_disjoint(inst, 60)
    record, history = execute(inst, method, 0, 4.0, {})
    assert record["status"] == 0
    assert record["certified"] == pytest.approx(optimum.objective)
    assert history[-1]["best"] == pytest.approx(optimum.objective)


def test_direct_and_rsome_models_have_the_same_optimum(inst):
    direct, rsome = solve_disjoint(inst, 60), solve_disjoint_rsome(inst, 60)
    assert direct.status == 0 and rsome.status == 0
    assert worst(inst, direct.sigma) == worst(inst, rsome.sigma)


@pytest.mark.parametrize("solve", [solve_disjoint, solve_disjoint_rsome])
def test_highs_is_limited_to_one_thread(inst, solve, monkeypatch):
    import scipy.optimize._milp as scipy_milp
    seen = {}
    original = scipy_milp._highs_wrapper

    def spy(c, indptr, indices, data, lhs, rhs, lb, ub, integrality, options):
        seen.update(options)
        return original(c, indptr, indices, data, lhs, rhs, lb, ub, integrality, options)

    monkeypatch.setattr(scipy_milp, "_highs_wrapper", spy)
    solve(inst, 60)
    assert seen["threads"] == 1
