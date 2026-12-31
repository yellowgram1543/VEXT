# Reference solution for the B4.4 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


# ---- Given: three small models. Each fit function returns a function: rows -> probability of class 1 ----
def fit_logistic(X, y, steps=500, rate=0.5, penalty=0.001):
    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-12
    Z, w, b = (X - mean) / std, np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        r = 1 / (1 + np.exp(-(Z @ w + b))) - y
        w, b = w - rate * (Z.T @ r / len(y) + penalty * w), b - rate * r.mean()

    def predict(Q):
        return 1 / (1 + np.exp(-((Q - mean) / std @ w + b)))
    predict.weights = w                      # so that you can look at them later
    return predict


def fit_knn(X, y, k=15):
    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-12
    Z = (X - mean) / std

    def predict(Q):
        d = ((((Q - mean) / std)[:, None, :] - Z[None, :, :]) ** 2).sum(axis=2)
        return y[np.argsort(d, axis=1, kind="stable")[:, :k]].mean(axis=1)
    return predict


def fit_tree(X, y, depth=4, min_leaf=10):
    n, best = len(y), (1e-12, None, None)
    if depth > 0:
        for f in range(X.shape[1]):
            order = np.argsort(X[:, f], kind="stable")
            v, s, k = X[order, f], np.cumsum(y[order])[:-1], np.arange(1, n)
            gain = s ** 2 / k + (y.sum() - s) ** 2 / (n - k) - y.sum() ** 2 / n
            gain[(v[1:] == v[:-1]) | (k < min_leaf) | (n - k < min_leaf)] = 0
            if len(gain) and gain.max() > best[0]:
                i = np.argmax(gain)
                best = (gain[i], f, (v[i] + v[i + 1]) / 2)
    if best[1] is None:
        share = (y.sum() + 1) / (n + 2)
        return lambda Q: np.full(len(Q), share)
    f, t = best[1:]
    left = X[:, f] <= t
    low, high = fit_tree(X[left], y[left], depth - 1, min_leaf), fit_tree(X[~left], y[~left], depth - 1, min_leaf)
    return lambda Q: np.where(Q[:, f] <= t, low(Q), high(Q))


# ---- Solution ----
def hard_vote(P):
    P = np.asarray(P)
    return ((P > 0.5).mean(axis=1) > 0.5).astype(int)


def soft_vote(P, weights=None):
    return np.average(np.asarray(P), axis=1, weights=weights)


def out_of_fold(fitters, X, y, folds):
    P = np.zeros((len(y), len(fitters)))
    for k in np.unique(folds):
        out = folds == k
        for j, fit in enumerate(fitters):
            P[out, j] = fit(X[~out], y[~out])(X[out])
    return P


def log_odds(P):
    P = np.clip(P, 0.02, 0.98)
    return np.log(P / (1 - P))


def fit_stack(fitters, X, y, folds):
    boss = fit_logistic(log_odds(out_of_fold(fitters, X, y, folds)), y)
    return [fit(X, y) for fit in fitters], boss


def stack_predict(stack, X):
    models, boss = stack
    return boss(log_odds(np.column_stack([m(X) for m in models])))
