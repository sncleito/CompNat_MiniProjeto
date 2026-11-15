import time
import warnings
from dataclasses import dataclass

import numpy as np
from rsome import ro
from rsome.lp import Solution
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, csr_matrix, hstack, identity, vstack



def highs(objective, options, **problem):
    """scipy's milp on one thread. HiGHS otherwise starts half the hardware threads, even on a pinned core."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected")
        return milp(objective, options={"threads": 1, **options}, **problem)


class Highs:
    """RSOME solver interface for scipy.optimize.milp with a time limit."""

    def __init__(self, deadline):
        self.deadline = deadline
        self.result = None

    def solve(self, formula, display=False, log=False, params={}):
        upper = formula.const
        lower = np.full(len(upper), -np.inf)
        lower[formula.sense == 1] = upper[formula.sense == 1]
        lb, ub = formula.lb.copy(), formula.ub.copy()
        binary = formula.vtype == "B"
        lb[binary], ub[binary] = 0, 1
        start = time.perf_counter()
        self.result = highs(
            formula.obj,
            {"time_limit": remaining(self.deadline)},
            constraints=LinearConstraint(formula.linear, lower, upper),
            bounds=Bounds(lb, ub),
            integrality=(formula.vtype != "C").astype(int),
        )
        if self.result.x is None:
            return None
        return Solution("HiGHS", formula.obj @ self.result.x, self.result.x,
                        self.result.status, time.perf_counter() - start)


def remaining(deadline):
    return max(0.1, deadline - time.perf_counter())


@dataclass
class MilpOutcome:
    sigma: np.ndarray | None
    objective: float | None
    bound: float | None
    status: int
    time: float


def outcome(result, n, start):
    bound = result.mip_dual_bound
    bound = float(bound) if bound is not None and np.isfinite(bound) else None
    elapsed = time.perf_counter() - start
    if result.x is None:
        return MilpOutcome(None, None, bound, result.status, elapsed)
    sigma = result.x[:n * n].reshape(n, n).argmax(axis=1).astype(np.int64)
    return MilpOutcome(sigma, float(result.fun), bound, result.status, elapsed)


def assignment_model(inst):
    model = ro.Model()
    x = model.dvar(inst.n * inst.n, "B")
    grid = x.reshape((inst.n, inst.n))
    model.st(grid.sum(axis=1) == 1, grid.sum(axis=0) == 1)
    return model, x


def compact(inst):
    """Model (4) as sparse matrices over the variables x (n*n), mu (K) and theta."""
    n, K, nn = inst.n, inst.K, inst.n * inst.n
    rows = np.concatenate([np.full(len(event), k) for k, event in enumerate(inst.events)])
    cols = np.concatenate(inst.events)
    coupling = hstack([coo_matrix((inst.pf[cols], (rows, cols)), shape=(K, nn)),
                       -identity(K), coo_matrix(-np.ones((K, 1)))])
    assignment = hstack([assignment_rows(n), coo_matrix((2 * n, K + 1))])
    objective = np.concatenate([inst.cf, np.ones(K), [inst.budget]])
    return objective, csr_matrix(assignment), csr_matrix(coupling)


def solve_disjoint(inst, time_limit):
    start = time.perf_counter()
    nn, K = inst.n * inst.n, inst.K
    objective, assignment, coupling = compact(inst)
    result = highs(
        objective,
        {"time_limit": remaining(start + time_limit)},
        constraints=[LinearConstraint(assignment, 1, 1), LinearConstraint(coupling, -np.inf, 0)],
        bounds=Bounds(np.zeros(nn + K + 1), np.concatenate([np.ones(nn), np.full(K + 1, np.inf)])),
        integrality=np.concatenate([np.ones(nn), np.zeros(K + 1)]),
    )
    return outcome(result, inst.n, start)


def solve_disjoint_rsome(inst, time_limit):
    start = time.perf_counter()
    model, x = assignment_model(inst)
    penalty = model.dvar(inst.K)
    lam = model.rvar(inst.K)
    P = np.zeros((inst.K, inst.n * inst.n))
    for k, event in enumerate(inst.events):
        P[k, event] = inst.pf[event]
    model.minmax(inst.cf @ x + lam @ penalty, lam >= 0, lam <= 1, lam.sum() <= inst.gamma)
    model.st(penalty == P @ x)
    solver = Highs(start + time_limit)
    model.solve(solver, display=False)
    result = solver.result
    bound = result.mip_dual_bound
    bound = float(bound) if bound is not None and np.isfinite(bound) else None
    if result.x is None:
        return MilpOutcome(None, None, bound, result.status, time.perf_counter() - start)
    sigma = x.get().reshape(inst.n, inst.n).argmax(axis=1).astype(np.int64)
    return MilpOutcome(sigma, float(model.get()), bound, result.status, time.perf_counter() - start)


def assignment_rows(n):
    agents = coo_matrix((np.ones(n * n), (np.repeat(np.arange(n), n), np.arange(n * n))), shape=(n, n * n))
    tasks = coo_matrix((np.ones(n * n), (np.tile(np.arange(n), n), np.arange(n * n))), shape=(n, n * n))
    return vstack([agents, tasks])


def solve_overlap_safe(inst, time_limit):
    start = time.perf_counter()
    n, K, nn = inst.n, inst.K, inst.n * inst.n
    pairs = np.flatnonzero(inst.vulnerable)
    m = len(pairs)
    column = np.full(nn, -1, np.int64)
    column[pairs] = np.arange(m)
    exposure = hstack([
        coo_matrix((-inst.pf[pairs], (np.arange(m), pairs)), shape=(m, nn)),
        coo_matrix((np.ones(m), (np.arange(m), np.arange(m))), shape=(m, m)),
        coo_matrix((np.ones(m), (np.arange(m), np.arange(m))), shape=(m, m)),
        coo_matrix((m, K + 1)),
    ])
    rows = np.concatenate([np.full(len(event), k) for k, event in enumerate(inst.events)])
    cols = np.concatenate([column[event] for event in inst.events])
    events = hstack([
        coo_matrix((K, nn)),
        coo_matrix((-np.ones(len(rows)), (rows, cols)), shape=(K, m)),
        coo_matrix((K, m)),
        coo_matrix((np.ones(K), (np.arange(K), np.arange(K))), shape=(K, K)),
        coo_matrix(np.ones((K, 1))),
    ])
    assignment = hstack([assignment_rows(n), coo_matrix((2 * n, 2 * m + K + 1))])
    objective = np.concatenate([inst.cf, np.zeros(m), np.ones(m), np.ones(K), [inst.budget]])
    result = highs(
        objective,
        {"time_limit": remaining(start + time_limit)},
        constraints=[
            LinearConstraint(csr_matrix(assignment), 1, 1),
            LinearConstraint(csr_matrix(exposure), 0, np.inf),
            LinearConstraint(csr_matrix(events), 0, np.inf),
        ],
        bounds=Bounds(np.zeros(nn + 2 * m + K + 1), np.concatenate([np.ones(nn), np.full(2 * m + K + 1, np.inf)])),
        integrality=np.concatenate([np.ones(nn), np.zeros(2 * m + K + 1)]),
    )
    return outcome(result, n, start)


def max_coverage(cover, w, g, time_limit=None):
    K, m = cover.shape
    objective = np.concatenate([np.zeros(K), -w])
    links = csr_matrix(np.hstack([-cover.T.astype(float), np.eye(m)]))
    budget = np.concatenate([np.ones(K), np.zeros(m)])[None, :]
    result = highs(
        objective,
        {} if time_limit is None else {"time_limit": time_limit},
        constraints=[LinearConstraint(links, -np.inf, 0), LinearConstraint(budget, -np.inf, g)],
        bounds=Bounds(0, 1),
        integrality=np.concatenate([np.ones(K), np.zeros(m)]),
    )
    if result.status != 0:
        raise RuntimeError(f"max coverage not solved: {result.message}")
    S = np.flatnonzero(result.x[:K] > 0.5)
    return -result.fun, S
