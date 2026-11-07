import time
from dataclasses import dataclass

import numpy as np
from rsome import ro
from rsome.lp import Solution
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix


class Highs:
    """RSOME solver interface for scipy.optimize.milp with a time limit."""

    def __init__(self, time_limit):
        self.time_limit = time_limit
        self.result = None

    def solve(self, formula, display=False, log=False, params={}):
        upper = formula.const
        lower = np.full(len(upper), -np.inf)
        lower[formula.sense == 1] = upper[formula.sense == 1]
        lb, ub = formula.lb.copy(), formula.ub.copy()
        binary = formula.vtype == "B"
        lb[binary], ub[binary] = 0, 1
        start = time.perf_counter()
        self.result = milp(
            formula.obj,
            constraints=LinearConstraint(formula.linear, lower, upper),
            bounds=Bounds(lb, ub),
            integrality=(formula.vtype != "C").astype(int),
            options={"time_limit": self.time_limit},
        )
        if self.result.x is None:
            return None
        return Solution("HiGHS", formula.obj @ self.result.x, self.result.x,
                        self.result.status, time.perf_counter() - start)


@dataclass
class MilpOutcome:
    sigma: np.ndarray | None
    objective: float
    bound: float
    status: int
    time: float


def assignment_model(inst):
    model = ro.Model()
    x = model.dvar(inst.n * inst.n, "B")
    grid = x.reshape((inst.n, inst.n))
    model.st(grid.sum(axis=1) == 1, grid.sum(axis=0) == 1)
    return model, x


def finish(model, x, solver, n, elapsed):
    result = solver.result
    bound = float(result.mip_dual_bound) if result.mip_dual_bound is not None else -np.inf
    if result.x is None:
        return MilpOutcome(None, np.inf, bound, result.status, elapsed)
    sigma = x.get().reshape(n, n).argmax(axis=1).astype(np.int64)
    return MilpOutcome(sigma, float(model.get()), bound, result.status, elapsed)


def solve_timed(model, x, n, time_limit):
    start = time.perf_counter()
    solver = Highs(time_limit)
    model.solve(solver, display=False)
    return finish(model, x, solver, n, time.perf_counter() - start)


def solve_disjoint(inst, time_limit):
    model, x = assignment_model(inst)
    penalty = model.dvar(inst.K)
    lam = model.rvar(inst.K)
    P = np.zeros((inst.K, inst.n * inst.n))
    for k, event in enumerate(inst.events):
        P[k, event] = inst.pf[event]
    model.minmax(inst.cf @ x + lam @ penalty, lam >= 0, lam <= 1, lam.sum() <= inst.gamma)
    model.st(penalty == P @ x)
    return solve_timed(model, x, inst.n, time_limit)


def solve_overlap_safe(inst, time_limit):
    pairs = np.flatnonzero(inst.vulnerable)
    incidence = np.zeros((len(pairs), inst.K))
    position = {pair: row for row, pair in enumerate(pairs)}
    for k, event in enumerate(inst.events):
        incidence[[position[e] for e in event], k] = 1
    model, x = assignment_model(inst)
    exposed = model.dvar(len(pairs))
    lam = model.rvar(inst.K)
    zeta = model.rvar(len(pairs))
    model.minmax(inst.cf @ x + zeta @ exposed,
                 lam >= 0, lam <= 1, lam.sum() <= inst.gamma,
                 zeta >= 0, zeta <= 1, zeta <= incidence @ lam)
    model.st(exposed == inst.pf[pairs] * x[pairs])
    return solve_timed(model, x, inst.n, time_limit)


def max_coverage(cover, w, g, time_limit=None):
    K, m = cover.shape
    objective = np.concatenate([np.zeros(K), -w])
    links = csr_matrix(np.hstack([-cover.T.astype(float), np.eye(m)]))
    budget = np.concatenate([np.ones(K), np.zeros(m)])[None, :]
    result = milp(
        objective,
        constraints=[LinearConstraint(links, -np.inf, 0), LinearConstraint(budget, -np.inf, g)],
        bounds=Bounds(0, 1),
        integrality=np.concatenate([np.ones(K), np.zeros(m)]),
        options={} if time_limit is None else {"time_limit": time_limit},
    )
    if result.status != 0:
        raise RuntimeError(f"max coverage not solved: {result.message}")
    S = np.flatnonzero(result.x[:K] > 0.5)
    return -result.fun, S
