# Reference solution for the B2.3 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def poly_features(x, degree):
    x = np.asarray(x, dtype=float)
    return np.column_stack([x ** p for p in range(1, degree + 1)])


def quadratic_features(X):
    X = np.asarray(X, dtype=float)
    d = X.shape[1]
    pairs = [X[:, i] * X[:, j] for i in range(d) for j in range(i, d)]
    return np.column_stack([X] + pairs)


def cyclic_features(t, period):
    angle = 2 * np.pi * np.asarray(t, dtype=float) / period
    return np.column_stack([np.sin(angle), np.cos(angle)])


def hinge_features(x, knots):
    x = np.asarray(x, dtype=float)
    return np.column_stack([x] + [np.maximum(0, x - k) for k in knots])


def fit(make, x, y):
    F = make(x)
    mean, std = F.mean(axis=0), F.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    prepare = lambda F: np.column_stack([np.ones(len(F)), (F - mean) / std])
    w = np.linalg.lstsq(prepare(F), np.asarray(y, dtype=float), rcond=None)[0]
    return lambda x_new: prepare(make(x_new)) @ w


def cv_error(make, x, y, k):
    x, y = np.asarray(x), np.asarray(y, dtype=float)
    fold = np.arange(len(y)) % k
    errors = []
    for j in range(k):
        predict = fit(make, x[fold != j], y[fold != j])
        errors.append(np.mean((predict(x[fold == j]) - y[fold == j]) ** 2))
    return float(np.mean(errors))


def best_degree(x, y, degrees, k):
    errors = [cv_error(lambda v: poly_features(v, d), x, y, k) for d in degrees]
    return list(degrees)[int(np.argmin(errors))], errors
