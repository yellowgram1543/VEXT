# Reference solution for the B4.1 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


# ---- Given: a decision tree without a depth limit, for the classes 0 and 1 (like B3.5, but faster) ----
def grow(X, y, max_features, rng):
    # Before each question, only max_features randomly chosen features may be used.
    if y.min() == y.max():
        return int(y[0])
    best = (np.inf, None, None)
    for f in rng.choice(X.shape[1], max_features, replace=False):
        order = np.argsort(X[:, f], kind="stable")
        v, ones = X[order, f], np.cumsum(y[order])[:-1]
        n = np.arange(1, len(y))
        a, b = ones / n, (y.sum() - ones) / (len(y) - n)
        cost = np.where(v[1:] > v[:-1], n * a * (1 - a) + (len(y) - n) * b * (1 - b), np.inf)
        k = np.argmin(cost)
        if cost[k] < best[0]:
            best = (cost[k], f, (v[k] + v[k + 1]) / 2)
    if best[1] is None:
        return int(y.mean() > 0.5)
    left = X[:, best[1]] <= best[2]
    return (best[1], best[2], grow(X[left], y[left], max_features, rng), grow(X[~left], y[~left], max_features, rng))


def tree_predict(tree, X):
    if not isinstance(tree, tuple):
        return np.full(len(X), tree)
    f, t, low, high = tree
    left, out = X[:, f] <= t, np.zeros(len(X), dtype=int)
    out[left], out[~left] = tree_predict(low, X[left]), tree_predict(high, X[~left])
    return out


# ---- Solution ----
def bootstrap(n, rng):
    return rng.integers(0, n, n)


def left_out(idx, n):
    mask = np.ones(n, dtype=bool)
    mask[idx] = False
    return mask


def vote(P):
    return (np.asarray(P).mean(axis=0) > 0.5).astype(int)


def forest(X, y, n_trees, max_features, rng):
    trees = []
    for _ in range(n_trees):
        idx = bootstrap(len(y), rng)
        trees.append((grow(X[idx], y[idx], max_features, rng), idx))
    return trees


def forest_predict(trees, X):
    return vote([tree_predict(tree, X) for tree, _ in trees])


def oob_accuracy(trees, X, y):
    ones, votes = np.zeros(len(y)), np.zeros(len(y))
    for tree, idx in trees:
        out = left_out(idx, len(y))
        ones[out] += tree_predict(tree, X[out])
        votes[out] += 1
    seen = votes > 0
    return float(np.mean((ones[seen] / votes[seen] > 0.5) == y[seen]))


def permutation_importance(trees, X, y, rng, repeats=5):
    base, drops = np.mean(forest_predict(trees, X) == y), []
    for f in range(X.shape[1]):
        scores = []
        for _ in range(repeats):
            Z = X.copy()
            Z[:, f] = rng.permutation(Z[:, f])
            scores.append(np.mean(forest_predict(trees, Z) == y))
        drops.append(base - np.mean(scores))
    return np.array(drops)
