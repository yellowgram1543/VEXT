# Reference solution for the A5.7 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def fit_gaussian(X):
    X = np.array(X, dtype=float)
    mu = X.mean(axis=0)
    centred = X - mu
    return mu, centred.T @ centred / (len(X) - 1)


def log_density(x, mu, Sigma):
    diff = np.array(x, dtype=float) - mu
    _, logdet = np.linalg.slogdet(Sigma)
    return float(-0.5 * (len(diff) * np.log(2 * np.pi) + logdet + diff @ np.linalg.solve(Sigma, diff)))


def sample_gaussian(mu, Sigma, n, seed=0):
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(Sigma)
    Z = rng.standard_normal((n, len(mu)))
    return np.array(mu) + Z @ L.T


def condition(mu, Sigma, x):
    mu, Sigma = np.array(mu, dtype=float), np.array(Sigma, dtype=float)
    k = Sigma[1:, 0] / Sigma[0, 0]
    return mu[1:] + k * (x - mu[0]), Sigma[1:, 1:] - np.outer(k, Sigma[0, 1:])
