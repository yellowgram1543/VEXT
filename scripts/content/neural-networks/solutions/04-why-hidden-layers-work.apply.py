# Reference solution for the C1.4 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def corner_network(xs, ys):
    slopes = np.diff(ys) / np.diff(xs)
    v = np.concatenate([slopes[:1], np.diff(slopes)])
    return np.ones((len(v), 1)), -np.asarray(xs[:-1], dtype=float), v, float(ys[0])


def predict(x, net):
    W, b, v, c = net
    return np.maximum(0, np.asarray(x)[:, None] @ W.T + b) @ v + c


def neurons_needed(f, lo, hi, tolerance, most=300):
    places = np.linspace(lo, hi, 2001)
    for n in range(1, most + 1):
        xs = np.linspace(lo, hi, n + 1)
        if np.max(np.abs(predict(places, corner_network(xs, f(xs))) - f(places))) <= tolerance:
            return n
    return None


def fold_layers(k):
    b = np.array([0.0, -0.5])
    first = (np.array([[1.0], [1.0]]), b)
    middle = (np.array([[2.0, -4.0], [2.0, -4.0]]), b)
    return [first] + [middle] * (k - 1) + [(np.array([[2.0, -4.0]]), np.array([0.0]))]


def run_deep(x, layers):
    h = np.asarray(x, dtype=float)[:, None]
    for W, b in layers[:-1]:
        h = np.maximum(0, h @ W.T + b)
    W, b = layers[-1]
    return (h @ W.T + b)[:, 0]


def count_pieces(f, lo=0.0, hi=1.0, steps=4096):
    x = np.linspace(lo, hi, steps + 1)
    slopes = np.diff(f(x)) / np.diff(x)
    return int(np.sum(np.abs(np.diff(slopes)) > 1e-6)) + 1
