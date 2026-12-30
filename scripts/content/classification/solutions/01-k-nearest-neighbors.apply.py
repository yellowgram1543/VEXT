# Reference solution for the B3.1 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def distances(A, B):
    return np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2))


def scale_like(train, new):
    mean, std = train.mean(axis=0), train.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    return (train - mean) / std, (new - mean) / std


def vote(labels):
    labels = list(labels)
    return max(labels, key=labels.count)


def predict_class(X_train, y_train, X_new, k):
    order = np.argsort(distances(X_new, X_train), axis=1, kind="stable")[:, :k]
    return np.array([vote(np.asarray(y_train)[row]) for row in order])


def predict_value(X_train, y_train, X_new, k, weighted=False):
    D, y = distances(X_new, X_train), np.asarray(y_train, dtype=float)
    order = np.argsort(D, axis=1, kind="stable")[:, :k]
    if not weighted:
        return y[order].mean(axis=1)
    w = 1 / (np.take_along_axis(D, order, axis=1) + 1e-9)
    return (w * y[order]).sum(axis=1) / w.sum(axis=1)


def loo_accuracy(X, y, k):
    D = distances(X, X)
    np.fill_diagonal(D, np.inf)
    order = np.argsort(D, axis=1, kind="stable")[:, :k]
    return float(np.mean([vote(np.asarray(y)[row]) == t for row, t in zip(order, y)]))


def best_k(X, y, ks):
    scores = [loo_accuracy(X, y, k) for k in ks]
    return list(ks)[int(np.argmax(scores))], scores
