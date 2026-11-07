from math import comb

import numpy as np
from numba import njit

from rap.generators import make
from rap.robust_milp import max_coverage

ENUMERATION_LIMIT = 10**5


@njit
def top_sum(pi, g):
    return np.sort(pi)[pi.size - g:].sum()


@njit
def penalties(sigma, eop, pf, n, K):
    pi = np.zeros(K)
    for i in range(n):
        e = i * n + sigma[i]
        if eop[e] >= 0:
            pi[eop[e]] += pf[e]
    return pi


@njit
def nominal(sigma, cf, n):
    total = 0.0
    for i in range(n):
        total += cf[i * n + sigma[i]]
    return total


@njit
def worst_disjoint(sigma, cf, pf, eop, n, K, g):
    return nominal(sigma, cf, n) + top_sum(penalties(sigma, eop, pf, n, K), g)


@njit
def shift(q, e, sign, eop, pf):
    if eop[e] >= 0:
        q[eop[e]] += sign * pf[e]


@njit
def swap_delta(sigma, pi, top, i1, i2, cf, pf, eop, n, g):
    old1, old2 = i1 * n + sigma[i1], i2 * n + sigma[i2]
    new1, new2 = i1 * n + sigma[i2], i2 * n + sigma[i1]
    delta = cf[new1] + cf[new2] - cf[old1] - cf[old2]
    if eop[old1] < 0 and eop[old2] < 0 and eop[new1] < 0 and eop[new2] < 0:
        return delta
    q = pi.copy()
    shift(q, old1, -1.0, eop, pf)
    shift(q, old2, -1.0, eop, pf)
    shift(q, new1, 1.0, eop, pf)
    shift(q, new2, 1.0, eop, pf)
    return delta + top_sum(q, g) - top


@njit
def two_swap(sigma, cf, pf, eop, n, K, g, max_passes, seed):
    np.random.seed(seed)
    pi = penalties(sigma, eop, pf, n, K)
    top = top_sum(pi, g)
    value = nominal(sigma, cf, n) + top
    for _ in range(max_passes):
        improved = False
        order = np.random.permutation(n)
        for a in range(n):
            for b in range(a + 1, n):
                i1, i2 = order[a], order[b]
                d = swap_delta(sigma, pi, top, i1, i2, cf, pf, eop, n, g)
                if d < -1e-9:
                    shift(pi, i1 * n + sigma[i1], -1.0, eop, pf)
                    shift(pi, i2 * n + sigma[i2], -1.0, eop, pf)
                    shift(pi, i1 * n + sigma[i2], 1.0, eop, pf)
                    shift(pi, i2 * n + sigma[i1], 1.0, eop, pf)
                    sigma[i1], sigma[i2] = sigma[i2], sigma[i1]
                    top = top_sum(pi, g)
                    value += d
                    improved = True
        if not improved:
            break
    return value


@njit
def coverage(sigma, ptr, idx, pf, n, K):
    cover = np.zeros((K, n), np.bool_)
    w = np.zeros(n)
    for i in range(n):
        e = i * n + sigma[i]
        w[i] = pf[e]
        for t in range(ptr[e], ptr[e + 1]):
            cover[idx[t], i] = True
    return cover, w


@njit
def union_weight(cover, w, S):
    total = 0.0
    for i in range(w.size):
        for k in S:
            if cover[k, i]:
                total += w[i]
                break
    return total


@njit
def enumerate_worst(cover, w, g):
    K = cover.shape[0]
    S = np.arange(g)
    best, best_S = -1.0, S.copy()
    while True:
        value = union_weight(cover, w, S)
        if value > best:
            best, best_S = value, S.copy()
        t = g - 1
        while t >= 0 and S[t] == K - g + t:
            t -= 1
        if t < 0:
            return best, best_S
        S[t] += 1
        for u in range(t + 1, g):
            S[u] = S[u - 1] + 1


@njit
def greedy_worst(cover, w, g):
    K, n = cover.shape
    covered = np.zeros(n, np.bool_)
    chosen = np.zeros(K, np.bool_)
    S = np.empty(g, np.int64)
    total = 0.0
    for step in range(g):
        best_k, best_gain = -1, -1.0
        for k in range(K):
            if chosen[k]:
                continue
            gain = 0.0
            for i in range(n):
                if cover[k, i] and not covered[i]:
                    gain += w[i]
            if gain > best_gain:
                best_k, best_gain = k, gain
        chosen[best_k] = True
        S[step] = best_k
        total += best_gain
        for i in range(n):
            covered[i] = covered[i] or cover[best_k, i]
    return total, np.sort(S)


def compressed_coverage(inst, sigma):
    ptr, idx = inst.pair_events
    cover, w = coverage(sigma, ptr, idx, inst.pf, inst.n, inst.K)
    hit = cover.any(axis=0)
    return cover[:, hit], w[hit]


def worst(inst, sigma):
    if inst.disjoint:
        return worst_disjoint(sigma, inst.cf, inst.pf, inst.event_of_pair, inst.n, inst.K, inst.budget)
    cover, w = compressed_coverage(inst, sigma)
    return inst.nominal_cost(sigma) + enumerate_worst(cover, w, inst.budget)[0]


def certify(inst, sigma):
    sigma = np.asarray(sigma, np.int64)
    if inst.disjoint:
        pi = penalties(sigma, inst.event_of_pair, inst.pf, inst.n, inst.K)
        S = np.sort(np.argsort(pi)[inst.K - inst.budget:])
        return inst.nominal_cost(sigma) + float(pi[S].sum()), S
    cover, w = compressed_coverage(inst, sigma)
    if comb(inst.K, inst.budget) <= ENUMERATION_LIMIT:
        value, S = enumerate_worst(cover, w, inst.budget)
    else:
        value, S = max_coverage(cover, w, inst.budget)
    return inst.nominal_cost(sigma) + float(value), np.asarray(S)


@njit
def penalty_matrix(covers, ws, adversaries):
    P, A = covers.shape[0], adversaries.shape[0]
    out = np.empty((P, A))
    for a in range(P):
        for b in range(A):
            out[a, b] = union_weight(covers[a], ws[a], adversaries[b])
    return out


def warmup():
    inst = make("synthetic", 8, 2, 1, 1, False, 0)
    sigma = np.arange(8)
    certify(inst, sigma)
    two_swap(sigma.copy(), inst.cf, inst.pf, inst.event_of_pair, 8, inst.K, 1, 1, 0)
    cover, w = compressed_coverage(inst, sigma)
    enumerate_worst(cover, w, 1)
    greedy_worst(cover, w, 1)
    ptr, idx = inst.pair_events
    full, weights = coverage(sigma, ptr, idx, inst.pf, 8, inst.K)
    penalty_matrix(full[None], weights[None], np.zeros((1, 1), np.int64))
