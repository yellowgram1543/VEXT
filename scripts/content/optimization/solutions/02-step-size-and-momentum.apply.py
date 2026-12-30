# Reference solution for the A6.2 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def run(grad, x0, lr, beta, steps):
    x = np.array(x0, dtype=float)
    v = np.zeros_like(x)
    path = [x.copy()]
    for _ in range(steps):
        v = beta * v + grad(x)
        x = x - lr * v
        path.append(x.copy())
    return np.array(path)


def behaviour(lr, lam):
    if lr * lam <= 1:
        return "smooth"
    if lr * lam < 2:
        return "zigzag"
    return "diverges"


def best_of_sweep(f, grad, x0, lrs, beta, steps):
    best, best_loss = None, np.inf
    for lr in lrs:
        with np.errstate(all="ignore"):
            loss = f(run(grad, x0, lr, beta, steps)[-1])
        if np.isfinite(loss) and loss < best_loss:
            best, best_loss = lr, loss
    return best


def tuned_momentum(lam_min, lam_max):
    small, large = np.sqrt(lam_min), np.sqrt(lam_max)
    return float(4 / (large + small) ** 2), float(((large - small) / (large + small)) ** 2)


def count_steps(grad, x0, lr, beta, tol=1e-6, max_steps=100000):
    x = np.array(x0, dtype=float)
    v = np.zeros_like(x)
    for k in range(max_steps):
        g = grad(x)
        if np.linalg.norm(g) < tol:
            return k
        v = beta * v + g
        x = x - lr * v
    return max_steps
