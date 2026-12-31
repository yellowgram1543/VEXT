# Reference solution for the B5.6 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def distances(X):
    return np.linalg.norm(X[:, None] - X[None], axis=2)


def roles(X, eps, min_samples):
    near = distances(X) <= eps
    core = near.sum(axis=1) >= min_samples
    heard = (near & core).any(axis=1)
    return ["core" if c else "border" if h else "noise" for c, h in zip(core, heard)]


def k_distances(X, k):
    return np.sort(np.sort(distances(X), axis=1)[:, k])


def dbscan(X, eps, min_samples):
    near = distances(X) <= eps
    core = near.sum(axis=1) >= min_samples
    labels, group = np.full(len(X), -1), 0
    for i in range(len(X)):
        if not core[i] or labels[i] != -1:
            continue
        labels[i], todo = group, [i]
        while todo:
            p = todo.pop()
            if core[p]:
                for q in np.flatnonzero(near[p] & (labels == -1)):
                    labels[q] = group
                    todo.append(q)
        group += 1
    return labels


def agglomerate(X, link, groups):
    D, members, heights = distances(X), {i: [i] for i in range(len(X))}, []
    D[np.diag_indices(len(X))] = np.inf
    while len(members) > groups:
        a, b = np.unravel_index(D.argmin(), D.shape)
        heights.append(float(D[a, b]))
        na, nb = len(members[a]), len(members[b])
        new = {"single": np.minimum(D[a], D[b]), "complete": np.maximum(D[a], D[b]), "average": (na * D[a] + nb * D[b]) / (na + nb)}[link]
        D[a], D[:, a] = new, new
        D[b], D[:, b], D[a, a] = np.inf, np.inf, np.inf
        members[a] += members.pop(b)
    labels = np.zeros(len(X), dtype=int)
    for number, group in enumerate(sorted(members.values(), key=min)):
        labels[group] = number
    return labels, heights


def river(n, seed, dust=0):
    # two curved crowds along the river, and some people who walk about
    rng = np.random.default_rng(seed)
    y, a = np.arange(n) % 2, rng.random(n) * np.pi
    X = np.where(y[:, None] == 0, np.c_[np.cos(a), np.sin(a)], np.c_[1 - np.cos(a), 0.5 - np.sin(a)])
    X = X + rng.normal(0, 0.06, (n, 2))
    return np.r_[X, np.c_[rng.uniform(-2, 3, dust), rng.uniform(-1.5, 2, dust)]], np.r_[y, np.full(dust, -1)]


def pairs_right(y, labels):
    # the share of all pairs (without the dust) that are rightly together or rightly apart
    a, b = y[y >= 0], np.asarray(labels)[y >= 0]
    return np.mean((a[:, None] == a) == ((b[:, None] == b) & (b[:, None] >= 0)))
