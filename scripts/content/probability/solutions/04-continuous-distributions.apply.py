# Reference solution for the A5.4 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import math
import random


def exp_cdf(x, lam):
    return 0.0 if x < 0 else 1 - math.exp(-lam * x)


def exp_quantile(u, lam):
    return -math.log(1 - u) / lam


def sample_exponential(n, lam, seed=0):
    rng = random.Random(seed)
    return [exp_quantile(rng.random(), lam) for _ in range(n)]


def density_histogram(samples, edges):
    out = []
    for lo, hi in zip(edges, edges[1:]):
        count = sum(lo <= x < hi for x in samples)
        out.append(count / (len(samples) * (hi - lo)))
    return out


def largest_gap(samples, cdf):
    xs, n = sorted(samples), len(samples)
    return max(max((i + 1) / n - cdf(x), cdf(x) - i / n) for i, x in enumerate(xs))
