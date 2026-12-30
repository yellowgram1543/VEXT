# Reference solution for the B2.4 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def fit_ridge(X, y, lam):
    mean, std, level = X.mean(axis=0), X.std(axis=0), y.mean()
    Z = (X - mean) / std
    v = np.linalg.solve(Z.T @ Z + lam * np.eye(X.shape[1]), Z.T @ (y - level))
    w = v / std
    return w, float(level - w @ mean)


def soft(c, lam):
    return float(np.sign(c) * max(abs(c) - lam, 0.0))


def lasso(Z, t, lam, sweeps=200):
    w = np.zeros(Z.shape[1])
    for _ in range(sweeps):
        for j in range(len(w)):
            rest = t - Z @ w + Z[:, j] * w[j]
            w[j] = soft(Z[:, j] @ rest, lam) / (Z[:, j] @ Z[:, j])
    return w


def lambda_max(Z, t):
    return float(np.max(np.abs(Z.T @ t)))


def lasso_path(Z, t, lams):
    return np.array([lasso(Z, t, lam) for lam in lams])


def order_of_entry(path):
    first = {}
    for j in range(path.shape[1]):
        used = np.flatnonzero(path[:, j])
        if len(used):
            first[j] = int(used[0])
    return sorted(first, key=lambda j: (first[j], j))
