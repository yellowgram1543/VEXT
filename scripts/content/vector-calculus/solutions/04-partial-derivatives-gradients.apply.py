# Reference solution for the A4.4 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import math


def partial(f, v, i, h=1e-5):
    up, down = list(v), list(v)
    up[i] += h
    down[i] -= h
    return (f(up) - f(down)) / (2 * h)


def numerical_gradient(f, v):
    return [partial(f, v, i) for i in range(len(v))]


def directional(f, v, u):
    norm = math.sqrt(sum(c * c for c in u))
    g = numerical_gradient(f, v)
    return sum(gi * ui / norm for gi, ui in zip(g, u))


def steepest_direction(f, v):
    g = numerical_gradient(f, v)
    norm = math.sqrt(sum(c * c for c in g))
    return [c / norm for c in g]


def mse(w, b, xs, ys):
    return sum((w * x + b - y) ** 2 for x, y in zip(xs, ys)) / len(xs)


def mse_grad(w, b, xs, ys):
    n = len(xs)
    errs = [w * x + b - y for x, y in zip(xs, ys)]
    return 2 * sum(e * x for e, x in zip(errs, xs)) / n, 2 * sum(errs) / n


def fit(xs, ys, lr=0.05, steps=2000):
    w = b = 0.0
    for _ in range(steps):
        dw, db = mse_grad(w, b, xs, ys)
        w, b = w - lr * dw, b - lr * db
    return w, b
