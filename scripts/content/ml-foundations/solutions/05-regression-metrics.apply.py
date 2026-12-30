# Reference solution for the B1.5 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def errors(y, p):
    return np.asarray(p, dtype=float) - np.asarray(y, dtype=float)


def mae(y, p):
    return float(np.mean(np.abs(errors(y, p))))


def mse(y, p):
    return float(np.mean(errors(y, p) ** 2))


def rmse(y, p):
    return float(np.sqrt(mse(y, p)))


def r2(y, p):
    y = np.asarray(y, dtype=float)
    return float(1 - np.sum(errors(y, p) ** 2) / np.sum((y - y.mean()) ** 2))


def mean_error(y, p):
    return float(np.mean(errors(y, p)))


def best_constant(y, metric):
    return float(np.mean(y)) if metric == "mse" else float(np.median(y))


def rank(y, models, metric):
    score = {"mae": mae, "rmse": rmse, "r2": r2}[metric]
    return sorted(models, key=lambda name: score(y, models[name]), reverse=metric == "r2")
