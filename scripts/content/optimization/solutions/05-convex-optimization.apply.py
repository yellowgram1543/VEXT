# Reference solution for the A6.5 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def find_violation(f, grid, tol=1e-9):
    worst, pair = tol, None
    for i, x in enumerate(grid):
        for y in grid[i + 1:]:
            gap = f((x + y) / 2) - (f(x) + f(y)) / 2
            if gap > worst:
                worst, pair = gap, (float(x), float(y))
    return pair


def numeric_hessian(f, p, h=1e-3):
    p = np.array(p, dtype=float)
    d = len(p)
    E = np.eye(d) * h
    H = np.zeros((d, d))
    for i in range(d):
        for j in range(d):
            H[i, j] = (f(p + E[i] + E[j]) - f(p + E[i] - E[j]) - f(p - E[i] + E[j]) + f(p - E[i] - E[j])) / (4 * h * h)
    return H


def convex_on_grid(f, xs, ys, tol=1e-4):
    for x in xs:
        for y in ys:
            if np.linalg.eigvalsh(numeric_hessian(f, [x, y]))[0] < -tol:
                return False
    return True


def newton(grad, hess, x0, steps):
    x = np.array(x0, dtype=float)
    path = [x.copy()]
    for _ in range(steps):
        x = x - np.linalg.solve(hess(x), grad(x))
        path.append(x.copy())
    return np.array(path)


def same_minimum(grad, starts, lr, steps, tol=1e-3):
    ends = []
    for start in starts:
        x = np.array(start, dtype=float)
        for _ in range(steps):
            x = x - lr * grad(x)
        ends.append(x)
    return all(np.linalg.norm(e - ends[0]) < tol for e in ends)
