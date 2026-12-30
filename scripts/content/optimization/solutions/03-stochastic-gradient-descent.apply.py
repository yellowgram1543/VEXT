# Reference solution for the A6.3 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def grad(w, X, y):
    return 2 / len(X) * X.T @ (X @ w - y)


def minibatches(n, batch_size, rng):
    order = rng.permutation(n)
    return [order[i:i + batch_size] for i in range(0, n, batch_size)]


def sgd(X, y, lr, batch_size, epochs, rng, decay=0.0):
    w = np.zeros(X.shape[1])
    losses = [np.mean((X @ w - y) ** 2)]
    for epoch in range(epochs):
        rate = lr / (1 + decay * epoch)
        for idx in minibatches(len(X), batch_size, rng):
            w = w - rate * grad(w, X[idx], y[idx])
        losses.append(np.mean((X @ w - y) ** 2))
    return w, np.array(losses)


def epochs_to_reach(losses, target):
    for epoch, loss in enumerate(losses):
        if loss <= target:
            return epoch
    return None


def gradient_noise(w, X, y, batch_size, rng, repeats=2000):
    full = grad(w, X, y)
    total = 0.0
    for _ in range(repeats):
        idx = rng.choice(len(X), size=batch_size, replace=False)
        total += np.sum((grad(w, X[idx], y[idx]) - full) ** 2)
    return float(np.sqrt(total / repeats))
