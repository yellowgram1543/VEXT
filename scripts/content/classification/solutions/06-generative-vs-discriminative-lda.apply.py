# Reference solution for the B3.6 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def portraits(X, y):
    classes = np.unique(y)
    groups = [X[y == c] for c in classes]
    means = np.array([g.mean(axis=0) for g in groups])
    sums = np.array([(g - m).T @ (g - m) for g, m in zip(groups, means)])
    sizes = np.array([len(g) for g in groups])
    return {"classes": classes, "shares": sizes / len(X), "means": means,
            "covs": sums / (sizes - 1)[:, None, None], "pooled": sums.sum(axis=0) / (len(X) - len(classes))}


def lda_scores(model, X):
    M = model["means"]
    P = np.linalg.solve(model["pooled"], M.T)
    return X @ P - np.sum(M.T * P, axis=0) / 2 + np.log(model["shares"])


def probabilities(scores):
    e = np.exp(scores - scores.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def squared_distances(X, mean, S):
    D = X - mean
    return np.sum(D @ np.linalg.inv(S) * D, axis=1)


def qda_scores(model, X, shrink=0.0):
    columns = []
    for mean, cov, share in zip(model["means"], model["covs"], model["shares"]):
        S = (1 - shrink) * cov + shrink * model["pooled"]
        columns.append(-np.linalg.slogdet(S)[1] / 2 - squared_distances(X, mean, S) / 2 + np.log(share))
    return np.array(columns).T


def best_direction(model):
    w = np.linalg.solve(model["pooled"], model["means"][1] - model["means"][0])
    return w / np.linalg.norm(w)


def strangers(model, X, limit):
    return np.min([squared_distances(X, m, model["pooled"]) for m in model["means"]], axis=0) > limit


def customers(n, seed):
    # 0 = office workers, 1 = students, 2 = tourists. Features: stay, spending. Tourists are very different from each other.
    rng = np.random.default_rng(seed)
    y = rng.choice(3, n, p=[0.5, 0.3, 0.2])
    centres = np.array([[3.0, 3.0], [6.0, 3.0], [6.0, 8.0]])
    shapes = np.array([[[1.4, 0.0], [0.7, 1.2]], [[1.4, 0.0], [0.7, 1.2]], [[3.5, 0.0], [-1.5, 2.5]]])
    return centres[y] + np.einsum("nij,nj->ni", shapes[y], rng.normal(size=(n, 2))), y
