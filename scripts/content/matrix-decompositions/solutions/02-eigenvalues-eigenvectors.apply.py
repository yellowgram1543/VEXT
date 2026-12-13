# Reference solution for the A3.2 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def power_iteration(A, iters=1000, tol=1e-12):
    A = np.asarray(A, dtype=float)
    v = np.ones(len(A)) / np.sqrt(len(A))
    for _ in range(iters):
        w = A @ v
        w = w / np.linalg.norm(w)
        done = np.linalg.norm(w - v) < tol
        v = w
        if done:
            break
    return float(v @ A @ v), v


def stationary_distribution(P):
    _, v = power_iteration(P)
    return v / v.sum()


def pagerank(links, d=0.85):
    pages = sorted(links)
    n = len(pages)
    idx = {p: i for i, p in enumerate(pages)}
    M = np.zeros((n, n))
    for p, outs in links.items():
        for q in outs:
            M[idx[q], idx[p]] = 1 / len(outs)
    G = d * M + (1 - d) / n
    r = stationary_distribution(G)
    return {p: float(r[idx[p]]) for p in pages}
