# Reference solution for the A6.1 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import math

import numpy as np


def gradient_descent(grad, x0, lr, tol=1e-6, max_iter=10000):
    x = np.array(x0, dtype=float)
    path = [x.copy()]
    for _ in range(max_iter):
        g = grad(x)
        if np.linalg.norm(g) < tol:
            break
        x = x - lr * g
        path.append(x.copy())
    return np.array(path)


def make_quadratic(A, b):
    A, b = np.array(A, dtype=float), np.array(b, dtype=float)
    return (lambda x: 0.5 * x @ A @ x - b @ x), (lambda x: A @ x - b)


def shrink_factor(A, lr):
    return float(np.max(np.abs(1 - lr * np.linalg.eigvalsh(A))))


def best_learning_rate(A):
    lam = np.linalg.eigvalsh(A)
    return float(2 / (lam[0] + lam[-1]))


def steps_needed(A, lr, target):
    rho = shrink_factor(A, lr)
    if rho >= 1:
        return math.inf
    if rho == 0:
        return 1
    return math.ceil(math.log(target) / math.log(rho))
