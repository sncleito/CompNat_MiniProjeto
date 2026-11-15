import time
from dataclasses import dataclass

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from rap import baselines, decoder
from rap.robust_milp import MilpOutcome, compact, remaining


@dataclass
class GurobiParams:
    share: float = 0.25
    mu: int = 1
    offspring: int = 9
    step: float = 0.1812
    polish_passes: int = 1


def initial(inst, method, budget, seed, params):
    if method == "gurobi_avg":
        return baselines.averaged(inst), []
    if method == "gurobi_dec":
        settings = decoder.DecoderParams(params.mu, params.offspring, params.step, params.polish_passes)
        run = decoder.run(inst, params.share * budget, seed, settings)
        return run.sigma, [{"time": h["time"], "best": h["best"], "phase": "decoder"} for h in run.history]
    return None, []


def solve(inst, budget, seed, method, params=GurobiParams()):
    start = time.perf_counter()
    n, K, nn = inst.n, inst.K, inst.n * inst.n
    sigma, history = initial(inst, method, budget, seed, params)
    objective, assignment, coupling = compact(inst)
    kinds = np.array([GRB.BINARY] * nn + [GRB.CONTINUOUS] * (K + 1))
    with gp.Env(params={"OutputFlag": 0}) as env, gp.Model(env=env) as model:
        z = model.addMVar(nn + K + 1, lb=0.0, vtype=kinds)
        model.setObjective(objective @ z, GRB.MINIMIZE)
        model.addConstr(assignment @ z == 1)
        model.addConstr(coupling @ z <= 0)
        if sigma is not None:
            guess = np.full(nn + K + 1, GRB.UNDEFINED)
            guess[:nn] = 0
            guess[np.arange(n) * n + sigma] = 1
            z.Start = guess
        model.Params.Threads = 1
        model.Params.Seed = seed
        model.Params.TimeLimit = remaining(start + budget)

        def record(model, where):
            if where == GRB.Callback.MIPSOL:
                history.append({"time": time.perf_counter() - start, "phase": "gurobi",
                                "best": model.cbGet(GRB.Callback.MIPSOL_OBJ)})

        model.optimize(record)
        elapsed = time.perf_counter() - start
        status = 0 if model.Status == GRB.OPTIMAL else 1
        bound = float(model.ObjBound) if np.isfinite(model.ObjBound) else None
        if model.SolCount == 0:
            return MilpOutcome(sigma, None, bound, status, elapsed), history
        solution = z.X[:nn].reshape(n, n).argmax(axis=1).astype(np.int64)
        history.append({"time": elapsed, "phase": "gurobi", "best": float(model.ObjVal), "bound": bound})
        return MilpOutcome(solution, float(model.ObjVal), bound, status, elapsed), history
