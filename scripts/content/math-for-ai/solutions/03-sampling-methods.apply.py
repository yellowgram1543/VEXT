# Reference solution for the A7.3 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def pick(p, u):
    return int(min(np.searchsorted(np.cumsum(p), u, side="right"), len(p) - 1))


def rejection(f, propose, bound, n, rng):
    samples, tries = [], 0
    while len(samples) < n:
        x, tries = propose(rng), tries + 1
        if rng.random() * bound < f(x):
            samples.append(x)
    return np.array(samples), n / tries


def importance(f, log_p, log_q, x):
    logs = log_p(x) - log_q(x)
    w = np.exp(logs - np.max(logs))
    w = w / w.sum()
    return float(np.sum(w * f(x))), float(1 / np.sum(w ** 2))


def metropolis(log_f, x, step, n, rng):
    path, accepted, here = np.empty(n), 0, log_f(x)
    for i in range(n):
        y = x + step * rng.normal()
        there = log_f(y)
        if np.log(rng.random()) < there - here:
            x, here, accepted = y, there, accepted + 1
        path[i] = x
    return path, accepted / n


def soften(scores, temperature):
    x = np.asarray(scores, dtype=float) / temperature
    e = np.exp(x - x.max())
    return e / e.sum()


def top_k(p, k):
    keep = np.argsort(-p, kind="stable")[:k]
    q = np.zeros_like(p)
    q[keep] = p[keep]
    return q / q.sum()


def top_p(p, limit):
    order = np.argsort(-p, kind="stable")
    before = np.cumsum(p[order]) - p[order]
    keep = order[before < limit - 1e-12]
    q = np.zeros_like(p)
    q[keep] = p[keep]
    return q / q.sum()


def next_word(scores, u, temperature=1.0, k=None, limit=1.0):
    if temperature == 0:
        return int(np.argmax(scores))
    p = soften(scores, temperature)
    if k is not None:
        p = top_k(p, k)
    return pick(top_p(p, limit), u)
