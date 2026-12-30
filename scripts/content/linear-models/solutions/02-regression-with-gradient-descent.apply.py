# Reference solution for the B2.2 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def loss(w, b, X, y):
    return float(np.mean((X @ w + b - y) ** 2))


def gradient(w, b, X, y):
    error = X @ w + b - y
    return 2 / len(y) * X.T @ error, float(2 * np.mean(error))


def numeric_gradient(w, b, X, y, h=1e-5):
    dw = np.zeros(len(w))
    for j in range(len(w)):
        step = np.zeros(len(w))
        step[j] = h
        dw[j] = (loss(w + step, b, X, y) - loss(w - step, b, X, y)) / (2 * h)
    return dw, (loss(w, b + h, X, y) - loss(w, b - h, X, y)) / (2 * h)


def standardize(X):
    mean, std = X.mean(axis=0), X.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    return (X - mean) / std, mean, std


def to_original(w, b, mean, std):
    return w / std, float(b - np.sum(w * mean / std))


def fit_gd(X, y, lr, tol=1e-8, max_steps=100000):
    Z, mean, std = standardize(X)
    w, b = np.zeros(X.shape[1]), 0.0
    for step in range(max_steps):
        dw, db = gradient(w, b, Z, y)
        if np.sqrt(dw @ dw + db * db) < tol:
            break
        w, b = w - lr * dw, b - lr * db
    else:
        step = max_steps
    return (*to_original(w, b, mean, std), step)


def online_update(w, b, x, y, lr):
    error = x @ w + b - y
    return w - lr * 2 * error * x, float(b - lr * 2 * error)
