# Reference solution for the B7.6 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def quality(column, low, high, max_missing):
    column = np.asarray(column, dtype=float)
    missing = np.isnan(column)
    known, problems = column[~missing], []
    if missing.mean() > max_missing:
        problems.append("missing")
    if len(known) and (known.min() < low or known.max() > high):
        problems.append("range")
    if len(known) > 1 and known.min() == known.max():
        problems.append("constant")
    return problems


def psi(old, new, k=10):
    edges = np.quantile(old, np.arange(1, k) / k)
    p, q = [np.maximum(np.bincount(np.searchsorted(edges, v), minlength=k) / len(v), 1e-4) for v in (old, new)]
    return float(np.sum((q - p) * np.log(q / p)))


def ks(a, b):
    a, b = np.sort(a), np.sort(b)
    places = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, places, side="right") / len(a) - np.searchsorted(b, places, side="right") / len(b))))


def correct_prior(p, old, new):
    odds = np.asarray(p, dtype=float) / (1 - np.asarray(p, dtype=float)) * (new / (1 - new)) / (old / (1 - old))
    return odds / (1 + odds)


def cusum(values, target, slack, limit):
    total = 0.0
    for day, value in enumerate(values):
        total = max(0.0, total + (target - value) - slack)
        if total > limit:
            return day
    return -1


def operate(days, fit, score, window, target, slack, limit):
    model, scores, alarms, start = fit(days[:window]), [], [], 0
    for d in range(window, len(days)):
        scores.append(score(model, days[d]))
        if cusum(scores[start:], target, slack, limit) >= 0:
            model = fit(days[d - window + 1:d + 1])
            alarms.append(d)
            start = len(scores)
    return scores, alarms
