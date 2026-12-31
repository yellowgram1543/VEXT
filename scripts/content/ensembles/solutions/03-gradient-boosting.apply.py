# Reference solution for the B4.3 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


# ---- Given: a small regression tree (B3.5) that predicts the mean of the targets r in each leaf ----
def fit_tree(X, r, depth, min_leaf=5):
    n = len(r)
    best = (1e-12, None, None)
    if depth > 0 and n >= 2 * min_leaf:
        for f in range(X.shape[1]):
            order = np.argsort(X[:, f], kind="stable")
            v, s = X[order, f], np.cumsum(r[order])[:-1]
            k = np.arange(1, n)
            gain = s ** 2 / k + (r.sum() - s) ** 2 / (n - k) - r.sum() ** 2 / n
            gain[(v[1:] == v[:-1]) | (k < min_leaf) | (n - k < min_leaf)] = 0
            i = np.argmax(gain)
            if gain[i] > best[0]:
                best = (gain[i], f, (v[i] + v[i + 1]) / 2)
    if best[1] is None:
        return float(r.mean())
    left = X[:, best[1]] <= best[2]
    return (best[1], best[2], fit_tree(X[left], r[left], depth - 1, min_leaf), fit_tree(X[~left], r[~left], depth - 1, min_leaf))


def tree_predict(tree, X):
    if not isinstance(tree, tuple):
        return np.full(len(X), tree)
    f, t, low, high = tree
    left, out = X[:, f] <= t, np.zeros(len(X))
    out[left], out[~left] = tree_predict(low, X[left]), tree_predict(high, X[~left])
    return out


# ---- Solution ----
def boost(X, y, rounds, rate, depth):
    start = float(np.mean(y))
    F, trees = np.full(len(y), start), []
    for _ in range(rounds):
        tree = fit_tree(X, y - F, depth)
        F = F + rate * tree_predict(tree, X)
        trees.append(tree)
    return {"start": start, "rate": rate, "trees": trees}


def score(model, X, rounds=None):
    F = np.full(len(X), model["start"])
    for tree in model["trees"][:rounds]:
        F = F + model["rate"] * tree_predict(tree, X)
    return F


def staged_rmse(model, X, y):
    F, errors = np.full(len(X), model["start"]), []
    for tree in model["trees"]:
        F = F + model["rate"] * tree_predict(tree, X)
        errors.append(float(np.sqrt(np.mean((y - F) ** 2))))
    return errors


def stop_early(errors, patience):
    best = 0
    for i, e in enumerate(errors):
        if e < errors[best]:
            best = i
        elif i - best >= patience:
            break
    return best + 1


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def boost_classes(X, y, rounds, rate, depth):
    p = np.mean(y)
    start = float(np.log(p / (1 - p)))
    F, trees = np.full(len(y), start), []
    for _ in range(rounds):
        tree = fit_tree(X, y - sigmoid(F), depth)
        F = F + rate * tree_predict(tree, X)
        trees.append(tree)
    return {"start": start, "rate": rate, "trees": trees}


def probability(model, X):
    return sigmoid(score(model, X))
