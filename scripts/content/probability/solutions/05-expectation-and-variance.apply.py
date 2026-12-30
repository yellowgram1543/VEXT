# Reference solution for the A5.5 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import random


def expectation(pmf, g=lambda x: x):
    return sum(g(x) * p for x, p in pmf.items())


def variance(pmf):
    mu = expectation(pmf)
    return expectation(pmf, lambda x: (x - mu) ** 2)


def running_stats(xs):
    n, mean, total = 0, 0.0, 0.0
    for x in xs:
        n += 1
        delta = x - mean
        mean += delta / n
        total += delta * (x - mean)
    return mean, total / (n - 1)


def total_theory(pmf, n):
    return n * expectation(pmf), n * variance(pmf)


def simulate_totals(pmf, n, runs, seed=0):
    rng = random.Random(seed)
    values, probs = list(pmf), list(pmf.values())
    return [sum(rng.choices(values, probs, k=n)) for _ in range(runs)]
