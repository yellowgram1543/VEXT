# Reference solution for the B4.2 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def stump_predict(stump, X):
    f, t, s = stump
    return np.where(X[:, f] > t, s, -s)


def best_stump(X, y, w):
    best, best_error = None, np.inf
    for f in range(X.shape[1]):
        v = np.unique(X[:, f])
        for t in np.concatenate([[-np.inf], (v[:-1] + v[1:]) / 2]):
            for s in (1, -1):
                error = w[stump_predict((f, t, s), X) != y].sum()
                if error < best_error - 1e-12:
                    best, best_error = (f, float(t), s), error
    return best, float(best_error)


def say(error):
    error = min(max(error, 1e-10), 1 - 1e-10)
    return 0.5 * np.log((1 - error) / error)


def reweight(w, alpha, y, h):
    w = w * np.exp(-alpha * y * h)
    return w / w.sum()


def adaboost(X, y, rounds):
    w, model = np.full(len(y), 1 / len(y)), []
    for _ in range(rounds):
        stump, error = best_stump(X, y, w)
        if error >= 0.5 - 1e-9:
            break
        alpha = say(error)
        model.append((alpha, stump))
        w = reweight(w, alpha, y, stump_predict(stump, X))
    return model


def score(model, X):
    return sum((a * stump_predict(s, X) for a, s in model), np.zeros(len(X)))


def predict(model, X):
    return np.where(score(model, X) >= 0, 1, -1)


def staged_errors(model, X, y):
    total, errors = np.zeros(len(X)), []
    for a, s in model:
        total = total + a * stump_predict(s, X)
        errors.append(float(np.mean(np.where(total >= 0, 1, -1) != y)))
    return errors
