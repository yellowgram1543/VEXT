# Reference solution for the A7.7 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def adjacency(n, edges, directed=False):
    A = np.zeros((n, n))
    for i, j in edges:
        A[i, j] = 1
        if not directed:
            A[j, i] = 1
    return A


def distances(A, start):
    result = np.full(len(A), -1)
    result[start] = 0
    queue = [start]
    while queue:
        node = queue.pop(0)
        for other in np.flatnonzero(A[node]):
            if result[other] == -1:
                result[other] = result[node] + 1
                queue.append(int(other))
    return result


def pagerank(A, damping=0.85, rounds=100):
    n = len(A)
    out = A.sum(axis=1)
    share = np.divide(A, out[:, None], out=np.full((n, n), 1 / n), where=out[:, None] > 0)
    rank = np.full(n, 1 / n)
    for _ in range(rounds):
        rank = (1 - damping) / n + damping * rank @ share
    return rank


def laplacian(A):
    return np.diag(A.sum(axis=1)) - A


def components(A):
    return int(np.sum(np.linalg.eigvalsh(laplacian(A)) < 1e-8))


def split(A):
    second = np.linalg.eigh(laplacian(A))[1][:, 1]
    side = second > 0
    return side if side[0] else ~side


def normalize(A):
    B = A + np.eye(len(A))
    root = 1 / np.sqrt(B.sum(axis=1))
    return root[:, None] * B * root


def gnn_layer(A, H, W):
    return np.maximum(0, normalize(A) @ H @ W)


def spread(A, known, rounds=200):
    value = np.zeros(len(A))
    degree = np.maximum(A.sum(axis=1), 1)
    for _ in range(rounds):
        for node, number in known.items():
            value[node] = number
        value = A @ value / degree
    for node, number in known.items():
        value[node] = number
    return value
