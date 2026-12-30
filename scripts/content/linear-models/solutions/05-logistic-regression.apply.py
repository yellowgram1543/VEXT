# Reference solution for the B2.5 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    small = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + small), small / (1 + small))


def log_loss(y, z):
    z = np.asarray(z, dtype=float)
    return float(np.mean(np.maximum(z, 0) - np.asarray(y) * z + np.log1p(np.exp(-np.abs(z)))))


def gradient(w, b, X, y, lam=0.0):
    error = sigmoid(X @ w + b) - y
    return X.T @ error / len(y) + lam * w, float(np.mean(error))


def fit(X, y, lr=1.0, steps=2000, lam=0.0):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        dw, db = gradient(w, b, X, y, lam)
        w, b = w - lr * dw, b - lr * db
    return w, b


def predict(w, b, X, threshold=0.5):
    return (sigmoid(X @ w + b) >= threshold).astype(int)


def boundary(w, b, x1, threshold=0.5):
    return (np.log(threshold / (1 - threshold)) - b - w[0] * np.asarray(x1, dtype=float)) / w[1]


def odds_factor(w, change=1.0):
    return float(np.exp(w * change))
