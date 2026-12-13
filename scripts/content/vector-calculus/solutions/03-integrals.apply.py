# Reference solution for the A4.3 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import math


def riemann(f, a, b, n, rule='left'):
    w = (b - a) / n
    offset = {'left': 0.0, 'right': 1.0, 'mid': 0.5}[rule]
    return w * sum(f(a + (i + offset) * w) for i in range(n))


def trapezoid(f, a, b, n):
    w = (b - a) / n
    return w * (f(a) / 2 + sum(f(a + i * w) for i in range(1, n)) + f(b) / 2)


def error_ratio(f, a, b, exact, n):
    return abs(trapezoid(f, a, b, n) - exact) / abs(trapezoid(f, a, b, 2 * n) - exact)


def normal_pdf(x, mu=0.0, sigma=1.0):
    return math.exp(-(x - mu) ** 2 / (2 * sigma ** 2)) / (sigma * math.sqrt(2 * math.pi))


def normal_prob(a, b, mu=0.0, sigma=1.0, n=1000):
    return trapezoid(lambda x: normal_pdf(x, mu, sigma), a, b, n)


def auc(xs, ys):
    return sum((xs[i + 1] - xs[i]) * (ys[i] + ys[i + 1]) / 2 for i in range(len(xs) - 1))
