# Reference solution for the C1.1 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def predict(w, b, X):
    return (np.asarray(X) @ np.asarray(w) + b > 0).astype(int)


def fit(X, y, epochs):
    w, b, history = np.zeros(X.shape[1]), 0.0, []
    for _ in range(epochs):
        mistakes = 0
        for x, target in zip(X, y):
            error = target - int(w @ x + b > 0)
            if error != 0:
                w = w + error * x
                b = b + error
                mistakes += 1
        history.append(mistakes)
        if mistakes == 0:
            break
    return w, b, history


def fit_average(X, y, epochs):
    w, b = np.zeros(X.shape[1]), 0.0
    sum_w, sum_b = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        for x, target in zip(X, y):
            error = target - int(w @ x + b > 0)
            w = w + error * x
            b = b + error
            sum_w = sum_w + w
            sum_b = sum_b + b
    n = epochs * len(X)
    return sum_w / n, sum_b / n


def two_layers(X, W1, b1, w2, b2):
    hidden = (np.asarray(X) @ np.asarray(W1).T + np.asarray(b1) > 0).astype(int)
    return (hidden @ np.asarray(w2) + b2 > 0).astype(int)


def xor_network():
    W1 = np.array([[1.0, 1.0], [-1.0, -1.0]])      # the neurons OR and NAND
    b1 = np.array([-0.5, 1.5])
    return W1, b1, np.array([1.0, 1.0]), -1.5       # and an AND behind them
