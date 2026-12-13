# Reference solution for the A4.1 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import math


def forward_diff(f, x, h=1e-6):
    return (f(x + h) - f(x)) / h


def central_diff(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def sigmoid_grad(x):
    s = sigmoid(x)
    return s * (1 - s)


def relu(x):
    return x if x > 0 else 0


def relu_grad(x):
    return 1 if x > 0 else 0


def ascend(df, x0, lr=0.1, steps=200):
    x = x0
    for _ in range(steps):
        x = x + lr * df(x)
    return x


def revenue(price):
    return price * (100 - 2 * price)


def best_price():
    return ascend(lambda p: central_diff(revenue, p), 5.0, lr=0.1, steps=200)
