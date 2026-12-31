# Reference solution for the B5.4 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def squared_distances(X):
    return ((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)


def similarities(d, beta):
    p = np.exp(-beta * (d - d.min()))
    return p / p.sum()


def perplexity(p):
    p = p[p > 0]
    return float(2 ** -(p * np.log2(p)).sum())


def find_beta(d, target):
    low, high, beta = 0.0, np.inf, 1.0
    for _ in range(100):
        if perplexity(similarities(d, beta)) > target:
            low, beta = beta, beta * 2 if high == np.inf else (beta + high) / 2
        else:
            high, beta = beta, (low + beta) / 2
    return beta


def joint_similarities(X, target):
    D, n = squared_distances(X), len(X)
    P = np.zeros((n, n))
    for i in range(n):
        others = np.arange(n) != i
        P[i, others] = similarities(D[i, others], find_beta(D[i, others], target))
    return (P + P.T) / (2 * n)


def map_similarities(Y):
    W = 1 / (1 + squared_distances(Y))
    np.fill_diagonal(W, 0)
    return W / W.sum(), W


def gradient(P, Y):
    Q, W = map_similarities(Y)
    F = (P - Q) * W
    return 4 * (F.sum(axis=1)[:, None] * Y - F @ Y)


def tsne(P, rng, steps=500, rate=50.0):
    Y = rng.normal(0, 1e-2, (len(P), 2))
    move = np.zeros_like(Y)
    for step in range(steps):
        early = step < 100
        move = (0.5 if early else 0.8) * move - rate * gradient(P * (4 if early else 1), Y)
        Y = Y + move
        Y = Y - Y.mean(axis=0)
    return Y


def kept_neighbours(X, Y, k):
    A, B = squared_distances(X), squared_distances(Y)
    np.fill_diagonal(A, np.inf)
    np.fill_diagonal(B, np.inf)
    a, b = np.argsort(A, axis=1)[:, :k], np.argsort(B, axis=1)[:, :k]
    return float(np.mean([len(set(p) & set(q)) / k for p, q in zip(a, b)]))
