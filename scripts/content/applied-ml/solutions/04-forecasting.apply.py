# Reference solution for the B7.4 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def seasonal_naive(y, h, period=1):
    last = np.asarray(y, dtype=float)[-period:]
    return last[np.arange(h) % period]


def mase(truth, forecast, y, period=1):
    y = np.asarray(y, dtype=float)
    scale = np.mean(np.abs(y[period:] - y[:-period]))
    return float(np.mean(np.abs(np.asarray(truth) - np.asarray(forecast))) / scale)


def smooth(y, alpha):
    level = float(y[0])
    for value in y[1:]:
        level += alpha * (value - level)
    return level


def holt_winters(y, h, alpha, beta, gamma, period):
    y = np.asarray(y, dtype=float)
    level = y[:period].mean()
    trend = (y[period:2 * period].mean() - level) / period
    season = list(y[:period] - level)
    for t in range(period, len(y)):
        old = level
        level = alpha * (y[t] - season[t - period]) + (1 - alpha) * (old + trend)
        trend = beta * (level - old) + (1 - beta) * trend
        season.append(gamma * (y[t] - level) + (1 - gamma) * season[t - period])
    last = np.array(season[-period:])
    steps = np.arange(1, h + 1)
    return level + steps * trend + last[(steps - 1) % period]


def backtest_errors(y, method, first, h, step=1):
    y = np.asarray(y, dtype=float)
    return np.array([y[s:s + h] - method(y[:s], h) for s in range(first, len(y) - h + 1, step)])


def interval(forecast, errors, coverage):
    rest = (1 - coverage) / 2
    return forecast + np.quantile(errors, rest, axis=0), forecast + np.quantile(errors, 1 - rest, axis=0)


def pinball(truth, forecast, q):
    d = np.asarray(truth, dtype=float) - np.asarray(forecast, dtype=float)
    return float(np.mean(np.where(d >= 0, q * d, (q - 1) * d)))
