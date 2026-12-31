# Reference solution for the B5.6 Apply stage. Used only by verify_chapter.py; never shipped to learners.
from collections import deque

import numpy as np


def region_query(X, idx, eps):
    return np.flatnonzero(np.linalg.norm(X - X[idx], axis=1) <= eps)


def dbscan(X, eps, min_samples):
    labels, cluster = np.full(len(X), -1), 0
    near = [region_query(X, i, eps) for i in range(len(X))]
    for i in range(len(X)):
        if labels[i] != -1 or len(near[i]) < min_samples:
            continue
        labels[i], queue = cluster, deque([i])       # a new core point starts a new cluster
        while queue:
            p = queue.popleft()
            if len(near[p]) < min_samples:
                continue                             # a border point belongs to it, but doesn't spread it
            for q in near[p]:
                if labels[q] == -1:
                    labels[q] = cluster
                    queue.append(q)
        cluster += 1
    return labels


def closest_pair(X):
    D = np.linalg.norm(X[:, None] - X[None], axis=2)
    D[np.tril_indices(len(X))] = np.inf              # each pair once, and never a point with itself
    i, j = np.unravel_index(D.argmin(), D.shape)
    return int(i), int(j)
