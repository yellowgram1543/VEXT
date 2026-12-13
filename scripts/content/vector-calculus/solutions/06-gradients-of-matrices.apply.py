# Reference solution for the A4.6 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def numerical_grad(f, X, h=1e-6):
    X = np.array(X, dtype=float)
    G = np.zeros_like(X)
    for idx in np.ndindex(X.shape):
        up, down = X.copy(), X.copy()
        up[idx] += h
        down[idx] -= h
        G[idx] = (f(up) - f(down)) / (2 * h)
    return G


def lsq_grad(A, x, b):
    return 2 * A.T @ (A @ x - b)


def solve_normal(A, b):
    return np.linalg.solve(A.T @ A, A.T @ b)


def quad_grad(A, x):
    return (A + A.T) @ x


def bilinear_grad(a, b):
    return np.outer(a, b)


def softmax(z):
    e = np.exp(z - np.max(z))
    return e / e.sum()


def softmax_ce_grad(z, y):
    return softmax(z) - y


def dense_backward(W, x, dz):
    return np.outer(dz, x), W.T @ dz, dz
