# Reference solution for the B1.4 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def gaussian_nll(x, mean, var):
    x = np.asarray(x, dtype=float)
    return float(np.sum(0.5 * np.log(2 * np.pi * var) + (x - mean) ** 2 / (2 * var)))


def gaussian_mle(x):
    x = np.asarray(x, dtype=float)
    mean = x.mean()
    return float(mean), float(np.mean((x - mean) ** 2))


def rate_mle(successes, n):
    return successes / n


def rate_map(successes, n, yes, no):
    return (successes + yes) / (n + yes + no)


def fit_map(X, y, noise_var, prior_var):
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    lam = noise_var / prior_var
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)
