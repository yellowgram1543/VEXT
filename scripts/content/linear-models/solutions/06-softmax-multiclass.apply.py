# Reference solution for the B2.6 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def softmax(Z, T=1.0):
    Z = np.asarray(Z, dtype=float) / T
    E = np.exp(Z - Z.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)


def cross_entropy(y, Z):
    Z = np.asarray(Z, dtype=float)
    top = Z.max(axis=1, keepdims=True)
    log_p = Z - top - np.log(np.exp(Z - top).sum(axis=1, keepdims=True))
    return float(-np.mean(log_p[np.arange(len(Z)), y]))


def gradient(W, b, X, y, lam=0.0):
    error = softmax(X @ W + b)
    error[np.arange(len(X)), y] -= 1
    return X.T @ error / len(X) + lam * W, error.mean(axis=0)


def fit(X, y, K, lr=0.5, steps=2000, lam=0.0):
    W, b = np.zeros((X.shape[1], K)), np.zeros(K)
    for _ in range(steps):
        dW, db = gradient(W, b, X, y, lam)
        W, b = W - lr * dW, b - lr * db
    return W, b


def predict(W, b, X):
    return np.argmax(X @ W + b, axis=1)


def confusion(y, pred, K):
    M = np.zeros((K, K), dtype=int)
    for t, p in zip(y, pred):
        M[t, p] += 1
    return M


def top_k_accuracy(y, P, k):
    best = np.argsort(-P, axis=1)[:, :k]
    return float(np.mean([t in row for t, row in zip(y, best)]))
