# Reference solution for the B3.3 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def signed_distances(w, b, X, y):
    return y * (X @ w + b) / np.linalg.norm(w)


def street_width(w):
    return 2 / np.linalg.norm(w)


def rescale(w, b, X, y):
    smallest = (y * (X @ w + b)).min()
    if smallest <= 0:
        return None
    return w / smallest, b / smallest


def fit_svm(X, y, tol=1e-8, max_steps=100000):
    K = X @ X.T
    alpha = np.zeros(len(y))
    E = y.astype(float)
    for _ in range(max_steps):
        up = (y == 1) | (alpha > 0)
        down = (y == -1) | (alpha > 0)
        i = np.argmax(np.where(up, E, -np.inf))
        j = np.argmin(np.where(down, E, np.inf))
        if E[i] - E[j] < tol:
            break
        t = (E[i] - E[j]) / (K[i, i] + K[j, j] - 2 * K[i, j])
        if y[i] == -1:
            t = min(t, alpha[i])
        if y[j] == 1:
            t = min(t, alpha[j])
        alpha[i] += y[i] * t
        alpha[j] -= y[j] * t
        E -= t * (K[i] - K[j])
    return alpha, (E[i] + E[j]) / 2


def weights(alpha, X, y):
    return (alpha * y) @ X


def support(alpha, tol=1e-6):
    return np.flatnonzero(alpha > tol)


def predict(X_new, X_sv, y_sv, alpha_sv, b):
    return np.where((X_new @ X_sv.T) @ (alpha_sv * y_sv) + b >= 0, 1, -1)


def loo_bound(alpha):
    return len(support(alpha)) / len(alpha)
