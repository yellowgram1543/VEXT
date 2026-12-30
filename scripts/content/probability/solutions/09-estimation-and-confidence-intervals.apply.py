# Reference solution for the A5.9 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def mean_ci(xs, z=1.96):
    xs = np.asarray(xs, dtype=float)
    margin = z * xs.std(ddof=1) / np.sqrt(len(xs))
    return float(xs.mean() - margin), float(xs.mean() + margin)


def bootstrap(xs, stat, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    xs = np.asarray(xs)
    return np.array([stat(rng.choice(xs, size=len(xs), replace=True)) for _ in range(B)])


def percentile_interval(values, level=0.95):
    tail = (1 - level) / 2
    lo, hi = np.quantile(values, [tail, 1 - tail])
    return float(lo), float(hi)


def difference_ci(a, b, stat, B=2000, seed=0, level=0.95):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    diffs = [stat(rng.choice(b, len(b))) - stat(rng.choice(a, len(a))) for _ in range(B)]
    return percentile_interval(diffs, level)


def beta_update(a, b, k, n):
    a, b = a + k, b + n - k
    return a, b, a / (a + b)
