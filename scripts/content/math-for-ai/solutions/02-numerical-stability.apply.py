# Reference solution for the A7.2 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def log_sum_exp(x):
    m = np.max(x)
    return float(m + np.log(np.sum(np.exp(x - m))))


def softmax(x):
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def bce_with_logits(z, y):
    z, y = np.asarray(z, dtype=float), np.asarray(y, dtype=float)
    return float(np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))))


def kahan_sum(values):
    total, lost = np.float32(0), np.float32(0)
    for v in values:
        v = np.float32(v) - lost
        new = total + v
        lost = (new - total) - v
        total = new
    return total


def welford(values):
    n, mean, squares = 0, np.float32(0), np.float32(0)
    for v in values:
        n += 1
        d = np.float32(v) - mean
        mean += d / np.float32(n)
        squares += d * (np.float32(v) - mean)
    return mean, squares / np.float32(n)


def derivative(f, x):
    h = np.finfo(float).eps ** (1 / 3) * max(1.0, abs(x))
    return (f(x + h) - f(x - h)) / (2 * h)


def gradient_check(f, grad, x):
    x = np.asarray(x, dtype=float)
    a, b = np.asarray(grad(x), dtype=float), np.zeros_like(x)
    for i in range(len(x)):
        def along(t, i=i):
            z = x.copy()
            z[i] = t
            return f(z)
        b[i] = derivative(along, x[i])
    size = np.linalg.norm(a) + np.linalg.norm(b)
    return float(np.linalg.norm(a - b) / size) if size > 0 else 0.0


def scaled_step(gradient, scale, good, patience=100):
    small = np.asarray(gradient * scale).astype(np.float16)
    if not np.all(np.isfinite(small)):
        return None, scale / 2, 0
    good += 1
    result = small.astype(np.float64) / scale
    return (result, scale * 2, 0) if good >= patience else (result, scale, good)
