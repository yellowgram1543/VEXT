# Reference solution for the B1.2 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def split_indices(n, val_frac, test_frac, rng):
    order = rng.permutation(n)
    n_val, n_test = round(n * val_frac), round(n * test_frac)
    return order[n_val + n_test:], order[:n_val], order[n_val:n_val + n_test]


def fit_predict(X, y, train, test, k):
    mean, std = X[train].mean(axis=0), X[train].std(axis=0)
    Z = (X - mean) / std
    score = np.abs(Z[train].T @ (y[train] - y[train].mean()))
    best = np.argsort(score)[-k:]
    A = np.column_stack([Z[:, best], np.ones(len(X))])
    w = np.linalg.lstsq(A[train], y[train], rcond=None)[0]
    return A[test] @ w


def group_split(groups, test_frac, rng):
    groups = np.asarray(groups)
    names = rng.permutation(np.unique(groups))
    chosen = names[:round(len(names) * test_frac)]
    in_test = np.isin(groups, chosen)
    return np.flatnonzero(~in_test), np.flatnonzero(in_test)


def time_split(times, test_frac):
    order = np.argsort(np.asarray(times), kind="stable")
    n_test = round(len(order) * test_frac)
    return order[:len(order) - n_test], order[len(order) - n_test:]
