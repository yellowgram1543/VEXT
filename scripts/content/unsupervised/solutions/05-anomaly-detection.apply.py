# Reference solution for the B5.5 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def robust_z(train, x):
    middle = np.median(train, axis=0)
    spread = 1.4826 * np.median(np.abs(train - middle), axis=0)
    return np.abs(x - middle) / spread


def mahalanobis(train, X):
    D = X - train.mean(axis=0)
    S = np.cov(train.T, bias=True)
    return np.sqrt((D @ np.linalg.inv(S) * D).sum(axis=1))


def average_path(n):
    return 0.0 if n <= 1 else float(2 * np.sum(1 / np.arange(1, n)) - 2 * (n - 1) / n)


def grow(X, depth, rng):
    low, high = X.min(axis=0), X.max(axis=0)
    usable = np.flatnonzero(high > low)
    if depth == 0 or len(X) <= 1 or len(usable) == 0:
        return len(X)
    f = rng.choice(usable)
    t = rng.uniform(low[f], high[f])
    left = X[:, f] < t
    return f, t, grow(X[left], depth - 1, rng), grow(X[~left], depth - 1, rng)


def path_lengths(tree, X, depth=0):
    if not isinstance(tree, tuple):
        return np.full(len(X), depth + average_path(tree))
    f, t, a, b = tree
    left, out = X[:, f] < t, np.zeros(len(X))
    out[left], out[~left] = path_lengths(a, X[left], depth + 1), path_lengths(b, X[~left], depth + 1)
    return out


def isolation_scores(train, X, rng, trees=100, size=256):
    size = min(size, len(train))
    limit, total = int(np.ceil(np.log2(size))), np.zeros(len(X))
    for _ in range(trees):
        some = train[rng.choice(len(train), size, replace=False)]
        total += path_lengths(grow(some, limit, rng), X)
    return 2 ** (-total / trees / average_path(size))


def threshold_for(normal_scores, false_alarms):
    return float(np.quantile(normal_scores, 1 - false_alarms))


def report(scores, truth, threshold):
    alarm = scores > threshold
    hits = int(np.sum(alarm & truth))
    return hits / int(np.sum(truth)), hits / int(np.sum(alarm)) if alarm.any() else 0.0
