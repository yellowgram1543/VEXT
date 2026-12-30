# Reference solution for the A5.6 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def covariance_matrix(X):
    X = np.array(X, dtype=float)
    centred = X - X.mean(axis=0)
    return centred.T @ centred / (len(X) - 1)


def correlation_matrix(X):
    S = covariance_matrix(X)
    sd = np.sqrt(np.diag(S))
    safe = np.where(sd > 0, sd, 1.0)
    R = S / np.outer(safe, safe)
    np.fill_diagonal(R, 1.0)
    return R


def combination_sd(weights, X):
    w = np.array(weights, dtype=float)
    return float(np.sqrt(w @ covariance_matrix(X) @ w))


def redundant_pairs(X, threshold=0.9):
    R = correlation_matrix(X)
    d = len(R)
    return [(i, j) for i in range(d) for j in range(i + 1, d) if abs(R[i, j]) > threshold]
