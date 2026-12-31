# Reference solution for the B6.4 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict


def total_cost(y, block, miss=100, alarm=5):
    y, block = np.asarray(y) == 1, np.asarray(block).astype(bool)
    return miss * int(np.sum(y & ~block)) + alarm * int(np.sum(~y & block))


def balanced_weights(y):
    y = np.asarray(y)
    positives = np.sum(y == 1)
    return np.where(y == 1, len(y) / (2 * positives), len(y) / (2 * (len(y) - positives)))


def cost_threshold(miss, alarm):
    return alarm / (alarm + miss)


def undersample(X, y, keep, rng):
    chosen = (y == 1) | (rng.random(len(y)) < keep)
    return X[chosen], y[chosen]


def correct(p, keep):
    p = np.asarray(p, dtype=float)
    return p * keep / (p * keep + 1 - p)


def best_threshold(y, p, miss=100, alarm=5):
    candidates = np.append(np.unique(p), np.inf)
    return candidates[np.argmin([total_cost(y, p >= t, miss, alarm) for t in candidates])]


def honest_probabilities(model, X, y):
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    return cross_val_predict(model, X, y, cv=folds, method="predict_proba")[:, 1]
