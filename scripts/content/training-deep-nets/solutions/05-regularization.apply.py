import numpy as np


def dropout(A, p, rng, training=True):
    if not training or p == 0:
        return A, np.ones_like(A)
    mask = (rng.random(A.shape) >= p) / (1 - p)
    return A * mask, mask


def dropout_back(blame, mask):
    return blame * mask


class EarlyStop:
    def __init__(self, patience=5, margin=0.0):
        self.patience, self.margin = patience, margin
        self.best, self.kept, self.when, self.n, self.waiting = float("inf"), None, None, 0, 0

    def update(self, loss, params):
        self.n += 1
        if loss < self.best - self.margin:
            self.best, self.kept, self.when, self.waiting = loss, [p.copy() for p in params], self.n, 0
        else:
            self.waiting += 1
        return self.waiting >= self.patience


def smooth_targets(y, classes, share):
    return (1 - share) * np.eye(classes)[y] + share / classes


def mixup(X, T, rng, a=0.2):
    lam = rng.beta(a, a)
    other = rng.permutation(len(X))
    return lam * X + (1 - lam) * X[other], lam * T + (1 - lam) * T[other]
