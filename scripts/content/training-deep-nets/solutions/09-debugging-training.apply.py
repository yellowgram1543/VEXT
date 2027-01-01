import numpy as np


def gradient_check(loss, W, slope, count=10, h=1e-5, seed=0):
    rng, worst = np.random.default_rng(seed), 0.0
    for _ in range(count):
        i = tuple(rng.integers(0, s) for s in W.shape)
        old = W[i]
        W[i] = old + h
        up = loss()
        W[i] = old - h
        down = loss()
        W[i] = old
        measured = (up - down) / (2 * h)
        worst = max(worst, abs(measured - slope[i]) / max(abs(measured) + abs(slope[i]), 1e-6))
    return float(worst)


def one_batch(step, steps=200):
    losses = [step() for _ in range(steps)]
    if not np.all(np.isfinite(losses)) or losses[-1] > 3 * losses[0]:
        return "explodes"
    return "learns" if losses[-1] < 0.1 * losses[0] else "stuck"


def vitals(weights, slopes, rate):
    size = lambda a: np.sqrt((a ** 2).mean())
    return [float(rate * size(d) / size(w)) for w, d in zip(weights, slopes)]


def diagnose(train, new, expected):
    if not np.all(np.isfinite(train)) or train[-1] > 2 * train[0]:
        return "explodes"
    if abs(train[0] - expected) > 0.5 * expected:
        return "wrong start"
    if train[-1] > 0.9 * train[0]:
        return "doesn't learn"
    if new[-1] > 1.2 * min(new):
        return "overfits"
    if train[-1 - len(train) // 4] - train[-1] > 0.05 * expected:
        return "not finished"
    return "healthy"
