# Reference solution for the A6.4 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def numeric_grad(f, p, h=1e-5):
    p = np.array(p, dtype=float)
    out = np.zeros_like(p)
    for i in range(len(p)):
        step = np.zeros_like(p)
        step[i] = h
        out[i] = (f(p + step) - f(p - step)) / (2 * h)
    return out


def is_candidate(f, g, p, tol=1e-4):
    if abs(g(np.array(p, dtype=float))) > tol:
        return False
    fx, fy = numeric_grad(f, p)
    gx, gy = numeric_grad(g, p)
    return bool(abs(fx * gy - fy * gx) < tol)


def project_line(p, a, c):
    p, a = np.array(p, dtype=float), np.array(a, dtype=float)
    return p - (a @ p - c) / (a @ a) * a


def projected_ascent(grad_f, a, c, start, lr, steps):
    p = project_line(start, a, c)
    for _ in range(steps):
        p = project_line(p + lr * grad_f(p), a, c)
    return p


def shadow_price(best_value, c, h=1e-3):
    return (best_value(c + h) - best_value(c - h)) / (2 * h)


def limited_minimum(target, limit):
    x = min(target, limit)
    return x, 2 * (target - x)
