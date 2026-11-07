import numpy as np
from numba import njit


@njit
def pmx(p1, p2, a, b):
    n = p1.size
    child = np.full(n, -1, np.int64)
    taken = np.zeros(n, np.bool_)
    where2 = np.empty(n, np.int64)
    for i in range(n):
        where2[p2[i]] = i
    for i in range(a, b):
        child[i] = p1[i]
        taken[p1[i]] = True
    for i in range(a, b):
        v = p2[i]
        if taken[v]:
            continue
        j = i
        while a <= j < b:
            j = where2[p1[j]]
        child[j] = v
        taken[v] = True
    for i in range(n):
        if child[i] < 0:
            child[i] = p2[i]
    return child


@njit
def cycle(p1, p2):
    n = p1.size
    child = np.empty(n, np.int64)
    where1 = np.empty(n, np.int64)
    for i in range(n):
        where1[p1[i]] = i
    seen = np.zeros(n, np.bool_)
    from_first = True
    for start in range(n):
        if seen[start]:
            continue
        i = start
        while not seen[i]:
            seen[i] = True
            child[i] = p1[i] if from_first else p2[i]
            i = where1[p2[i]]
        from_first = not from_first
    return child


def crossover(p1, p2, rng):
    if rng.random() < 0.5:
        return cycle(p1, p2)
    a, b = np.sort(rng.choice(p1.size + 1, 2, replace=False))
    return pmx(p1, p2, a, b)


def swap_mutation(sigma, rng):
    i, j = rng.choice(sigma.size, 2, replace=False)
    sigma[i], sigma[j] = sigma[j], sigma[i]


def tournament(fitness, size, rng):
    contenders = rng.choice(fitness.size, size, replace=False)
    return contenders[np.argmin(fitness[contenders])]


def diversity(population, rng, samples=100):
    m = len(population)
    if m < 2:
        return 0.0
    pairs = rng.integers(0, m, (samples, 2))
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    return float(np.mean([np.mean(population[a] != population[b]) for a, b in pairs]))


def warmup():
    p1, p2 = np.arange(6), np.array([3, 5, 0, 1, 4, 2])
    pmx(p1, p2, 1, 4)
    cycle(p1, p2)
