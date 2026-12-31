# Reference solution for the C1.3 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def sigmoid(z):
    e = np.exp(-np.abs(z))
    return np.where(np.asarray(z) >= 0, 1 / (1 + e), e / (1 + e))


def sigmoid_slope(z):
    s = sigmoid(z)
    return s * (1 - s)


def tanh_slope(z):
    return 1 - np.tanh(z) ** 2


def leaky(z, a=0.01):
    z = np.asarray(z, dtype=float)
    return np.where(z > 0, z, a * z)


def leaky_slope(z, a=0.01):
    return np.where(np.asarray(z) > 0, 1.0, a)


def numeric_slope(f, z, h=1e-5):
    return (f(z + h) - f(z - h)) / (2 * h)


def chain_slope(f, slope, x, weights):
    total = 1.0
    for w in weights:
        z = w * x
        total = total * w * slope(z)
        x = f(z)
    return float(total)


def dead_share(H):
    return float(np.mean(np.all(np.asarray(H) == 0, axis=0)))
