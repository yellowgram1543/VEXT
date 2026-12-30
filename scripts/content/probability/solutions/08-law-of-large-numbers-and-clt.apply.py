# Reference solution for the A5.8 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import math

import numpy as np


def sample_means(draw, n, runs, seed=0):
    rng = np.random.default_rng(seed)
    return draw(rng, (runs, n)).mean(axis=1)


def skewness(xs):
    xs = np.asarray(xs, dtype=float)
    return float(np.mean(((xs - xs.mean()) / xs.std()) ** 3))


def standard_error(xs):
    xs = np.asarray(xs, dtype=float)
    return float(xs.std(ddof=1) / math.sqrt(len(xs)))


def coverage(draw, mu, n, runs, seed=0):
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(runs):
        xs = draw(rng, n)
        hits += abs(xs.mean() - mu) <= 1.96 * standard_error(xs)
    return hits / runs


def tail_probability(mu, sigma, n, threshold):
    z = (threshold - mu) / (sigma / math.sqrt(n))
    return 0.5 * (1 - math.erf(z / math.sqrt(2)))


def samples_needed(sigma, margin, z=1.96):
    return math.ceil((z * sigma / margin) ** 2)
