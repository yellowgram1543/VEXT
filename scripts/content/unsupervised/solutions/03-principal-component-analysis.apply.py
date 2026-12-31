# Reference solution for the B5.3 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def fix_signs(V):
    top = np.abs(V).argmax(axis=1)
    return V * np.sign(V[np.arange(len(V)), top])[:, None]


def fit_pca(X):
    mean = X.mean(axis=0)
    S = (X - mean).T @ (X - mean) / len(X)
    values, vectors = np.linalg.eigh(S)
    order = np.argsort(values)[::-1]
    return mean, fix_signs(vectors[:, order].T), values[order]


def fit_pca_svd(X):
    mean = X.mean(axis=0)
    _, s, V = np.linalg.svd(X - mean, full_matrices=False)
    return mean, fix_signs(V), s ** 2 / len(X)


def compress(X, mean, V, k):
    return (X - mean) @ V[:k].T


def rebuild(Z, mean, V):
    return mean + Z @ V[:Z.shape[1]]


def explained(variances):
    return np.cumsum(variances) / np.sum(variances)


def how_many(variances, share):
    return int(np.argmax(explained(variances) >= share - 1e-12)) + 1


def rebuild_error(X, k):
    mean, V, _ = fit_pca(X)
    return float(((X - rebuild(compress(X, mean, V, k), mean, V)) ** 2).sum(axis=1).mean())
