# Reference solution for the C1.5 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def log_softmax(S):
    T = S - S.max(axis=1, keepdims=True)
    return T - np.log(np.sum(np.exp(T), axis=1, keepdims=True))


def cross_entropy(S, y):
    return float(-np.mean(log_softmax(S)[np.arange(len(y)), y]))


def cross_entropy_slope(S, y):
    P = np.exp(log_softmax(S))
    P[np.arange(len(y)), y] -= 1
    return P / len(y)


def bce_with_scores(s, y):
    return float(np.mean(np.maximum(s, 0) - s * y + np.log1p(np.exp(-np.abs(s)))))


def huber(prediction, y, d=1.0):
    e = np.abs(prediction - y)
    return float(np.mean(np.where(e <= d, e ** 2 / 2, d * (e - d / 2))))


def numeric_slopes(f, S, h=1e-5):
    G = np.zeros_like(S, dtype=float)
    for i in np.ndindex(*S.shape):
        up, down = S.astype(float).copy(), S.astype(float).copy()
        up[i] += h
        down[i] -= h
        G[i] = (f(up) - f(down)) / (2 * h)
    return G
