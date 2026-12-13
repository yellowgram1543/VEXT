# Reference solution for the A4.2 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import math


def central_diff(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def compose_grad(df, g, dg):
    return lambda x: df(g(x)) * dg(x)


def softplus_grad(x):
    return sigmoid(x)


def log_sigmoid_grad(x):
    return 1 - sigmoid(x)


def bump_grad(x):
    return -2 * x * math.exp(-x * x)


def taylor_exp(x, n):
    return sum(x ** k / math.factorial(k) for k in range(n))


def taylor_sin(x, n):
    return sum((-1) ** k * x ** (2 * k + 1) / math.factorial(2 * k + 1) for k in range(n))


def terms_needed(approx, true, x, tol):
    n = 1
    while abs(approx(x, n) - true(x)) >= tol:
        n += 1
    return n


def error_table(approx, true, x, max_n):
    return [abs(approx(x, n) - true(x)) for n in range(1, max_n + 1)]
