# Reference solution for the B6.5 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import math

import numpy as np
from scipy.stats import loguniform, randint
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score


def log_uniform(low, high, n, rng):
    return 10 ** rng.uniform(np.log10(low), np.log10(high), n)


def tries_needed(share, confidence):
    return math.ceil(math.log(1 - confidence) / math.log(1 - share))


def random_search(model, spaces, n_iter):
    folds = KFold(3, shuffle=True, random_state=0)
    return RandomizedSearchCV(model, spaces, n_iter=n_iter, cv=folds, scoring="neg_root_mean_squared_error", random_state=0)


def nested_error(search, X, y):
    outer = KFold(4, shuffle=True, random_state=1)
    return float(-cross_val_score(search, X, y, cv=outer, scoring="neg_root_mean_squared_error").mean())


def best_round(errors, patience):
    best = 0
    for i, error in enumerate(errors):
        if error < errors[best]:
            best = i
        elif i - best >= patience:
            break
    return best + 1


def trees_needed(model, X_val, y_val, patience):
    errors = [np.sqrt(np.mean((p - y_val) ** 2)) for p in model.staged_predict(X_val)]
    return best_round(errors, patience)
