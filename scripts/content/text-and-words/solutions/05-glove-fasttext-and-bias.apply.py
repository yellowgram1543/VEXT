from itertools import combinations

import numpy as np


def weight(X, top=100, power=0.75):
    return np.minimum(1, (np.asarray(X, float) / top) ** power)


def errors(W, C, b, d, X):
    seen = X > 0
    return np.where(seen, W @ C.T + b[:, None] + d[None, :] - np.log(np.where(seen, X, 1)), 0)


def loss(W, C, b, d, X):
    return float((weight(X) * errors(W, C, b, d, X) ** 2).sum())


def slopes(W, C, b, d, X):
    G = 2 * weight(X) * errors(W, C, b, d, X)
    return G @ C, G.T @ W, G.sum(axis=1), G.sum(axis=0)


def pieces(word, low=3, high=5):
    w = f"<{word}>"
    return [w[i:i + n] for n in range(low, high + 1) for i in range(len(w) - n + 1)]


def learn_pieces(vectors, low=3, high=5):
    found = {}
    for w, v in vectors.items():
        for p in set(pieces(w, low, high)):
            found.setdefault(p, []).append(v)
    return {p: np.mean(v, axis=0) for p, v in found.items()}


def vector(word, vectors, table):
    if word in vectors:
        return vectors[word]
    known = [table[p] for p in pieces(word) if p in table]
    return np.mean(known, axis=0) if known else None


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def association(w, A, B):
    return float(np.mean([cosine(w, a) for a in A]) - np.mean([cosine(w, b) for b in B]))


def weat(X, Y, A, B):
    s = [association(w, A, B) for w in [*X, *Y]]
    n, total = len(X), sum(s)
    gap = lambda chosen: sum(chosen) / n - (total - sum(chosen)) / (len(s) - n)
    real = gap(s[:n])
    splits = [gap([s[i] for i in c]) for c in combinations(range(len(s)), n)]
    return real / float(np.std(s, ddof=1)), float(np.mean([g >= real - 1e-12 for g in splits]))


def remove(v, g):
    g = g / np.linalg.norm(g)
    return v - (v @ g) * g
