# Reference solution for the B2.1 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def design(X):
    X = np.asarray(X, dtype=float)
    return np.column_stack([np.ones(len(X)), X])


def fit(X, y):
    A = design(X)
    return np.linalg.solve(A.T @ A, A.T @ np.asarray(y, dtype=float))


def predict(w, X):
    return design(X) @ w


def standard_errors(X, y):
    A, y = design(X), np.asarray(y, dtype=float)
    residuals = y - predict(fit(X, y), X)
    s2 = residuals @ residuals / (len(y) - A.shape[1])
    return np.sqrt(s2 * np.diag(np.linalg.inv(A.T @ A)))


def one_hot(labels):
    labels = np.asarray(labels)
    names = sorted(set(labels.tolist()))[1:]
    return np.column_stack([(labels == name).astype(float) for name in names]), names


def slope_alone_and_together(X, y, j):
    X = np.asarray(X, dtype=float)
    return float(fit(X[:, [j]], y)[1]), float(fit(X, y)[j + 1])
