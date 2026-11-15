import json
import os
import subprocess
from dataclasses import asdict, fields

import numpy as np

from rap import ablation, baselines, coevo, decoder, ga, robust_milp
from rap.evaluate import certify

DETERMINISTIC = {"nominal": baselines.nominal, "strict": baselines.strict, "averaged": baselines.averaged}
ABLATIONS = {"random_weights": ablation.random_weights, "starts_ls": ablation.starts_ls,
             "subgradient": ablation.subgradient}
GUROBI = {"gurobi", "gurobi_avg", "gurobi_dec"}
STOCHASTIC = {"random", "ga", "nested", "coevo", "decoder", "gurobi_dec"} | set(ABLATIONS)
EXACT = {"milp": robust_milp.solve_disjoint, "milp_rsome": robust_milp.solve_disjoint_rsome,
         "safe": robust_milp.solve_overlap_safe}
METHODS = sorted(DETERMINISTIC) + sorted(STOCHASTIC) + sorted(EXACT) + sorted(GUROBI - STOCHASTIC)
DISJOINT_ONLY = {"milp", "milp_rsome"} | set(ABLATIONS) | GUROBI


def commit():
    if os.environ.get("RAP_COMMIT"):
        return os.environ["RAP_COMMIT"]
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build(cls, params):
    known = {f.name for f in fields(cls)}
    unknown = set(params) - known
    if unknown:
        raise ValueError(f"unknown parameters for {cls.__name__}: {sorted(unknown)}")
    return cls(**params)


def execute(inst, method, seed, budget, params):
    extra, history = {}, []
    if method in DISJOINT_ONLY and not inst.disjoint:
        raise ValueError(f"{method} requires disjoint events")
    if method in DETERMINISTIC:
        sigma = DETERMINISTIC[method](inst)
        reported, evaluations, found = None, 1, 0.0
    elif method in EXACT:
        outcome = EXACT[method](inst, budget)
        sigma, reported, evaluations, found = outcome.sigma, outcome.objective, 1, outcome.time
        extra = {"bound": outcome.bound, "status": outcome.status}
    elif method in GUROBI:
        from rap import gurobi_milp
        settings = build(gurobi_milp.GurobiParams, params)
        outcome, history = gurobi_milp.solve(inst, budget, seed, method, settings)
        sigma, reported, evaluations, found = outcome.sigma, outcome.objective, 1, outcome.time
        extra = {"bound": outcome.bound, "status": outcome.status}
        params = asdict(settings)
    elif method in ABLATIONS:
        settings = build(ablation.AblationParams, params)
        run = ABLATIONS[method](inst, budget, seed, settings)
        sigma, reported, evaluations, found, history = run.sigma, run.value, run.evaluations, run.time_to_best, run.history
        params = asdict(settings)
    elif method == "random":
        sigma, reported, evaluations, found = baselines.random_search(inst, budget, seed)
    elif method == "coevo":
        settings = build(coevo.CoevoParams, params)
        run = coevo.run(inst, budget, seed, settings)
        sigma, reported, evaluations, found, history = run.sigma, run.value, run.evaluations, run.time_to_best, run.history
        params = asdict(settings)
    elif method == "decoder":
        settings = build(decoder.DecoderParams, params)
        run = decoder.run(inst, budget, seed, settings)
        sigma, reported, evaluations, found, history = run.sigma, run.value, run.evaluations, run.time_to_best, run.history
        params = asdict(settings)
    elif method in {"ga", "nested"}:
        settings = build(ga.GAParams, params)
        run = ga.run(inst, budget, seed, settings, local_search=method == "ga")
        sigma, reported, evaluations, found, history = run.sigma, run.value, run.evaluations, run.time_to_best, run.history
        params = asdict(settings)
    else:
        raise ValueError(f"unknown method {method}")
    if sigma is None:
        certified, worst_set, cost = None, None, None
    else:
        certified, S = certify(inst, sigma)
        worst_set, cost = S.tolist(), inst.nominal_cost(sigma)
    record = {
        "instance": inst.meta.get("name"),
        "method": method,
        "seed": seed,
        "budget": budget,
        "reported": reported,
        "certified": certified,
        "nominal_cost": cost,
        "worst_set": worst_set,
        "time_to_best": found,
        "evaluations": evaluations,
        "params": params,
        "commit": commit(),
        "solution": None if sigma is None else np.asarray(sigma).tolist(),
        **extra,
    }
    return record, history


def append(path, record):
    with open(path, "a") as handle:
        handle.write(json.dumps(record) + "\n")
