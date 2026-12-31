# Reference solution for the A7.4 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import math
import numpy as np


def t_tail(t, df):
    angle = np.linspace(0, np.pi / 2, 20001)
    height = np.cos(angle) ** (df - 1)
    return float(height[angle >= np.arctan(abs(t) / math.sqrt(df))].sum() / height.sum())


def chi2_tail(value, df):
    u = np.linspace(0, 12 + math.sqrt(df) * 3, 40001)
    height = u ** (df - 1) * np.exp(-u ** 2 / 2)
    return float(height[u >= math.sqrt(value)].sum() / height.sum())


def t_one(x, mu=0.0):
    x = np.asarray(x, dtype=float)
    n = len(x)
    t = (x.mean() - mu) / (x.std(ddof=1) / math.sqrt(n))
    return float(t), n - 1, t_tail(t, n - 1)


def t_paired(a, b):
    return t_one(np.asarray(b, dtype=float) - np.asarray(a, dtype=float))


def t_welch(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    t = (b.mean() - a.mean()) / math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    return float(t), float(df), t_tail(t, df)


def chi2_test(table):
    table = np.asarray(table, dtype=float)
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / table.sum()
    value = float(((table - expected) ** 2 / expected).sum())
    df = (table.shape[0] - 1) * (table.shape[1] - 1)
    return value, df, chi2_tail(value, df)


def mcnemar(a_right, b_right):
    a, b = np.asarray(a_right, dtype=bool), np.asarray(b_right, dtype=bool)
    only_a, only_b = int((a & ~b).sum()), int((b & ~a).sum())
    if only_a + only_b == 0:
        return only_a, only_b, 1.0
    return only_a, only_b, chi2_tail((only_b - only_a) ** 2 / (only_a + only_b), 1)


def better_share(a, b):
    d = np.asarray(b, dtype=float)[:, None] - np.asarray(a, dtype=float)[None, :]
    return float(np.mean((d > 0) + 0.5 * (d == 0)))


def benjamini_hochberg(p, alpha=0.05):
    p = np.asarray(p, dtype=float)
    order, m = np.argsort(p), len(p)
    good = np.flatnonzero(p[order] <= alpha * np.arange(1, m + 1) / m)
    result = np.zeros(m, dtype=bool)
    if len(good):
        result[order[:good[-1] + 1]] = True
    return result


def sample_size(d, z_alpha=1.96, z_power=0.8416):
    return math.ceil(2 * (z_alpha + z_power) ** 2 / d ** 2)


def power(d, n, rng, rounds=500):
    hits = 0
    for _ in range(rounds):
        hits += t_welch(rng.normal(0, 1, n), rng.normal(d, 1, n))[2] < 0.05
    return hits / rounds
