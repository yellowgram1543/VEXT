# Reference solution for the B1.3 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def fit_poly(x, y, degree):
    A = np.vander(np.asarray(x, dtype=float), degree + 1)
    return np.linalg.lstsq(A, np.asarray(y, dtype=float), rcond=None)[0]


def predict_poly(model, x):
    return np.polyval(model, np.asarray(x, dtype=float))


def error_curve(x_train, y_train, x_val, y_val, degrees):
    train, val = [], []
    for degree in degrees:
        model = fit_poly(x_train, y_train, degree)
        train.append(np.mean((predict_poly(model, x_train) - y_train) ** 2))
        val.append(np.mean((predict_poly(model, x_val) - y_val) ** 2))
    return np.array(train), np.array(val)


def diagnose(train_error, val_error, target):
    if train_error > target:
        return "underfitting"
    if val_error > target:
        return "overfitting"
    return "good"


def bias_variance(truth, sample, degree, points, repeats):
    points = np.asarray(points, dtype=float)
    P = np.array([predict_poly(fit_poly(*sample(), degree), points) for _ in range(repeats)])
    bias_sq = np.mean((P.mean(axis=0) - truth(points)) ** 2)
    return float(bias_sq), float(np.mean(P.var(axis=0)))
