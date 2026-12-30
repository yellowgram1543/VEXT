# Reference solution for the A4.8 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def numerical_hessian(f, x, h=1e-4):
    x = np.array(x, dtype=float)
    n = len(x)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            ei, ej = np.eye(n)[i] * h, np.eye(n)[j] * h
            H[i, j] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h * h)
    return H


def numerical_gradient(f, x, h=1e-5):
    x = np.array(x, dtype=float)
    return np.array([(f(x + h * e) - f(x - h * e)) / (2 * h) for e in np.eye(len(x))])


def classify(H, tol=1e-6):
    eig = np.linalg.eigvalsh(H)
    if eig.min() < -tol and eig.max() > tol:
        return 'saddle'
    if np.any(np.abs(eig) <= tol):
        return 'inconclusive'
    return 'minimum' if eig.min() > 0 else 'maximum'


def taylor2(f, x0, delta):
    x0, delta = np.array(x0, dtype=float), np.array(delta, dtype=float)
    g, H = numerical_gradient(f, x0), numerical_hessian(f, x0)
    return f(x0) + g @ delta + 0.5 * delta @ H @ delta


def newton(grad, hess, x0, steps=10):
    x = np.array(x0, dtype=float)
    for _ in range(steps):
        x = x - np.linalg.solve(hess(x), grad(x))
    return x


def max_stable_lr(H):
    return 2 / np.linalg.eigvalsh(H).max()
