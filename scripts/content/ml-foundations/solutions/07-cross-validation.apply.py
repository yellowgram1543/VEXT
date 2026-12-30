# Reference solution for the B1.7 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def fit_ridge(X, y, lam):
    mean, std, center = X.mean(axis=0), X.std(axis=0), y.mean()
    Z = (X - mean) / std
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(X.shape[1]), Z.T @ (y - center))
    return lambda X_new: center + (X_new - mean) / std @ w


def pairs_from(parts):
    return [(np.concatenate([p for j, p in enumerate(parts) if j != i]), parts[i]) for i in range(len(parts))]


def kfold(n, k, rng):
    return pairs_from(np.array_split(rng.permutation(n), k))


def stratified_kfold(y, k, rng):
    y = np.asarray(y)
    parts = [[] for _ in range(k)]
    for c in np.unique(y):
        rows = rng.permutation(np.flatnonzero(y == c))
        for i, piece in enumerate(np.array_split(rows, k)):
            parts[i].append(piece)
    return pairs_from([np.concatenate(p) for p in parts])


def cross_validate(X, y, folds, fit):
    errors = []
    for train, val in folds:
        predict = fit(X[train], y[train])
        errors.append(np.mean((predict(X[val]) - y[val]) ** 2))
    return np.array(errors)


def choose_lambda(X, y, folds, lams):
    means = np.array([cross_validate(X, y, folds, lambda A, b: fit_ridge(A, b, lam)).mean() for lam in lams])
    return lams[int(np.argmin(means))], means


def one_se_choice(lams, fold_errors):
    fold_errors = np.asarray(fold_errors, dtype=float)
    means = fold_errors.mean(axis=1)
    best = int(np.argmin(means))
    limit = means[best] + fold_errors[best].std(ddof=1) / np.sqrt(fold_errors.shape[1])
    return max(lam for lam, m in zip(lams, means) if m <= limit)
