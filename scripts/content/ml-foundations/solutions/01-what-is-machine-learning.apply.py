# Reference solution for the B1.1 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np

FRAMES = {
    "cups": ("regression", "cups_sold"),
    "reviews": ("classification", "is_fake"),
    "groups": ("unsupervised", None),
    "prices": ("reinforcement", None),
    "digits": ("classification", "digit"),
}


def mse(predictions, targets):
    return float(np.mean((np.asarray(predictions) - np.asarray(targets)) ** 2))


def fit_line(x, y, lr, steps):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    w = b = 0.0
    for _ in range(steps):
        error = w * x + b - y
        w, b = w - lr * 2 * np.mean(error * x), b - lr * 2 * np.mean(error)
    return float(w), float(b)


def fit_threshold(x, labels):
    x, labels = np.asarray(x, dtype=float), np.asarray(labels)
    values = np.unique(x)
    candidates = [values[0] - 1] + [(a + c) / 2 for a, c in zip(values, values[1:])] + [values[-1] + 1]
    best, best_errors = None, len(x) + 1
    for t in candidates:
        errors = int(np.sum((x >= t).astype(int) != labels))
        if errors < best_errors:
            best, best_errors = float(t), errors
    return best, best_errors


def beats_baseline(predict, y_train, x_new, y_new):
    baseline = np.full(len(y_new), np.mean(y_train))
    return mse(predict(np.asarray(x_new, dtype=float)), y_new) < mse(baseline, y_new)
