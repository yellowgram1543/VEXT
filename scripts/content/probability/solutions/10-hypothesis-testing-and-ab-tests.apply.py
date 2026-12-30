# Reference solution for the A5.10 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import math

import numpy as np


def two_proportion_test(k_a, n_a, k_b, n_b):
    pooled = (k_a + k_b) / (n_a + n_b)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    z = (k_b / n_b - k_a / n_a) / se
    return z, math.erfc(abs(z) / math.sqrt(2))


def permutation_test(a, b, B=5000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    observed = abs(b.mean() - a.mean())
    pool = np.concatenate([a, b])
    extreme = 0
    for _ in range(B):
        s = rng.permutation(pool)
        extreme += abs(s[len(a):].mean() - s[:len(a)].mean()) >= observed - 1e-12
    return (extreme + 1) / (B + 1)


def sample_size(p, delta, z_alpha=1.96, z_power=0.8416):
    return math.ceil(2 * p * (1 - p) * (z_alpha + z_power) ** 2 / delta**2)


def peeking_rate(looks, per_look, runs=2000, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((runs, looks, per_look)).sum(axis=2).cumsum(axis=1)
    b = rng.standard_normal((runs, looks, per_look)).sum(axis=2).cumsum(axis=1)
    n = per_look * np.arange(1, looks + 1)
    z = (b - a) / n / np.sqrt(2 / n)
    return float(np.mean(np.any(np.abs(z) > 1.96, axis=1)))
