# Reference solution for the B7.2 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def bins(x, k):
    edges = np.quantile(x, np.arange(1, k) / k)
    return np.searchsorted(edges, x, side="left")


def mutual_information(a, b):
    total = 0.0
    for u in np.unique(a):
        for v in np.unique(b):
            p = np.mean((a == u) & (b == v))
            if p > 0:
                total += p * np.log2(p / (np.mean(a == u) * np.mean(b == v)))
    return total


def drop_twins(X, scores, limit):
    C, kept = np.abs(np.corrcoef(X, rowvar=False)), []
    for j in np.argsort(-np.asarray(scores), kind="stable"):
        if all(C[j, i] <= limit for i in kept):
            kept.append(int(j))
    return kept


def cv_error(X, y, columns, folds=5):
    fold, total = np.arange(len(y)) % folds, 0.0
    A = np.column_stack([np.ones(len(y)), X[:, list(columns)]])
    for f in range(folds):
        w = np.linalg.lstsq(A[fold != f], y[fold != f], rcond=None)[0]
        total += np.sum((y[fold == f] - A[fold == f] @ w) ** 2)
    return float(total / len(y))


def forward(X, y, folds=5):
    chosen, best = [], cv_error(X, y, [], folds)
    while len(chosen) < X.shape[1]:
        error, j = min((cv_error(X, y, chosen + [j], folds), j) for j in range(X.shape[1]) if j not in chosen)
        if error >= best:
            break
        chosen, best = chosen + [j], error
    return chosen


def permutation_importance(predict, X, y, rng, repeats=5):
    base, result = np.mean((predict(X) - y) ** 2), []
    for j in range(X.shape[1]):
        worse = []
        for _ in range(repeats):
            Z = X.copy()
            Z[:, j] = rng.permutation(Z[:, j])
            worse.append(np.mean((predict(Z) - y) ** 2) - base)
        result.append(np.mean(worse))
    return np.array(result)


def top_columns(X, y, k):
    c = np.abs([np.corrcoef(X[:, j], y)[0, 1] for j in range(X.shape[1])])
    return [int(j) for j in np.argsort(-c, kind="stable")[:k]]


def honest_error(X, y, k, folds=5):
    fold, total = np.arange(len(y)) % folds, 0.0
    for f in range(folds):
        train, test = fold != f, fold == f
        columns = top_columns(X[train], y[train], k)
        A = np.column_stack([np.ones(len(y)), X[:, columns]])
        w = np.linalg.lstsq(A[train], y[train], rcond=None)[0]
        total += np.sum((y[test] - A[test] @ w) ** 2)
    return float(total / len(y))
