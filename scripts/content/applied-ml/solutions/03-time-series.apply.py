# Reference solution for the B7.3 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def moving_average(x, k):
    x, h = np.asarray(x, dtype=float), k // 2
    result = np.full(len(x), np.nan)
    for t in range(h, len(x) - h):
        result[t] = x[t - h:t + h + 1].mean()
    return result


def decompose(x, period):
    x = np.asarray(x, dtype=float)
    trend = moving_average(x, period)
    rest = x - trend
    pattern = np.array([np.nanmean(rest[p::period]) for p in range(period)])
    pattern -= pattern.mean()
    season = pattern[np.arange(len(x)) % period]
    return trend, season, x - trend - season


def autocorrelation(x, lag):
    d = np.asarray(x, dtype=float) - np.mean(x)
    return float(np.sum(d[lag:] * d[:len(d) - lag]) / np.sum(d ** 2))


def difference(x, lag=1):
    x = np.asarray(x, dtype=float)
    return x[lag:] - x[:-lag]


def lag_table(x, lags, horizon):
    x = np.asarray(x, dtype=float)
    if min(lags) < horizon:
        raise ValueError("this value isn't known yet when you make the forecast")
    start = max(lags)
    return np.column_stack([x[start - k:len(x) - k] for k in lags]), x[start:]


def walk_forward(n, first, step):
    return [(np.arange(s), np.arange(s, s + step)) for s in range(first, n - step + 1, step)]


def backtest(X, y, first, step):
    errors = []
    for train, test in walk_forward(len(y), first, step):
        A = np.column_stack([np.ones(len(y)), X])
        w = np.linalg.lstsq(A[train], y[train], rcond=None)[0]
        errors.append(np.mean(np.abs(y[test] - A[test] @ w)))
    return float(np.mean(errors))
