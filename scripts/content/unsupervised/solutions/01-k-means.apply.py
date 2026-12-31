# Reference solution for the B5.1 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def squared_distances(X, C):
    return ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)


def assign(X, C):
    return np.argmin(squared_distances(X, C), axis=1)


def move(X, labels, C):
    return np.array([X[labels == j].mean(axis=0) if np.any(labels == j) else C[j] for j in range(len(C))])


def inertia(X, labels, C):
    return float(((X - C[labels]) ** 2).sum())


def spread_out_start(X, k, rng):
    C = [X[rng.integers(len(X))]]
    while len(C) < k:
        d = squared_distances(X, np.array(C)).min(axis=1)
        C.append(X[rng.choice(len(X), p=d / d.sum())])
    return np.array(C)


def lloyd(X, C, max_steps=100):
    labels = assign(X, C)
    for _ in range(max_steps):
        C = move(X, labels, C)
        new = assign(X, C)
        if np.array_equal(new, labels):
            break
        labels = new
    return C, labels


def kmeans(X, k, rng, restarts=10):
    best = None
    for _ in range(restarts):
        C, labels = lloyd(X, spread_out_start(X, k, rng))
        cost = inertia(X, labels, C)
        if best is None or cost < best[2]:
            best = (C, labels, cost)
    return best


def silhouette(X, labels):
    D = np.sqrt(squared_distances(X, X))
    values = []
    for i in range(len(X)):
        own = labels == labels[i]
        if own.sum() == 1:
            values.append(0.0)
            continue
        a = D[i, own].sum() / (own.sum() - 1)
        b = min(D[i, labels == j].mean() for j in np.unique(labels) if j != labels[i])
        values.append((b - a) / max(a, b))
    return float(np.mean(values))


def choose_k(X, ks, rng):
    scores = [silhouette(X, kmeans(X, k, rng)[1]) for k in ks]
    return list(ks)[int(np.argmax(scores))], scores
