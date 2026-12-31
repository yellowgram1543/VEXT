# Reference solution for the B6.2 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def missing_share(X):
    return np.isnan(X).mean(axis=0)


def complete_rows(X):
    return ~np.isnan(X).any(axis=1)


def fit_fill(X, how="median"):
    return np.nanmedian(X, axis=0) if how == "median" else np.nanmean(X, axis=0)


def fill(X, values):
    return np.where(np.isnan(X), values, X)


def with_flags(X, values):
    return np.column_stack([fill(X, values), np.isnan(X).astype(float)])


def gap_distances(x, train):
    both = ~np.isnan(train) & ~np.isnan(x)
    total = np.where(both, train - np.where(np.isnan(x), 0, x), 0) ** 2
    shared = both.sum(axis=1)
    return np.where(shared > 0, total.sum(axis=1) * len(x) / np.maximum(shared, 1), np.inf)


def neighbour_fill(train, X, k):
    out = X.copy()
    for i, x in enumerate(X):
        order = np.argsort(gap_distances(x, train), kind="stable")
        for j in np.flatnonzero(np.isnan(x)):
            donors = [r for r in order if not np.isnan(train[r, j])][:k]
            out[i, j] = train[donors, j].mean()
    return out


def regression_fill(train, X, rounds=10):
    start = fit_fill(train, "mean")
    A, B = fill(train, start), fill(X, start)
    line = lambda M, j: np.column_stack([np.ones(len(M)), np.delete(M, j, axis=1)])
    for _ in range(rounds):
        for j in range(X.shape[1]):
            known = ~np.isnan(train[:, j])
            w = np.linalg.lstsq(line(A, j)[known], train[known, j], rcond=None)[0]
            A[:, j] = np.where(known, train[:, j], line(A, j) @ w)
            B[:, j] = np.where(np.isnan(X[:, j]), line(B, j) @ w, X[:, j])
    return B
