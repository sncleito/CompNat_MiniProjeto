import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from rap.evaluate import worst

STRICT_PENALTY = 10**7


def hungarian(cost):
    return linear_sum_assignment(cost)[1].astype(np.int64)


def scaled(inst, lam):
    return inst.c + lam * inst.p * inst.vulnerable.reshape(inst.n, inst.n)


def nominal(inst):
    return hungarian(inst.c)


def strict(inst):
    return hungarian(inst.c + STRICT_PENALTY * inst.vulnerable.reshape(inst.n, inst.n))


def averaged(inst):
    return hungarian(scaled(inst, inst.budget / inst.K))


def random_search(inst, budget, seed):
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    best, best_value, evaluations, found = None, np.inf, 0, 0.0
    while time.perf_counter() - start < budget:
        sigma = rng.permutation(inst.n)
        value = worst(inst, sigma)
        evaluations += 1
        if value < best_value:
            best, best_value, found = sigma, value, time.perf_counter() - start
    return best, best_value, evaluations, found
