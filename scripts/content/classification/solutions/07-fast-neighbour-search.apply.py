# Reference solution for the B3.7 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import heapq
import numpy as np


def brute(X, q, k):
    d = np.sum((X - q) ** 2, axis=1)
    return [int(i) for i in np.argsort(d, kind="stable")[:k]]


def build(X, rows=None, leaf=5):
    rows = np.arange(len(X)) if rows is None else rows
    if len(rows) <= leaf:
        return rows
    axis = int(np.argmax(np.ptp(X[rows], axis=0)))
    rows = rows[np.argsort(X[rows, axis], kind="stable")]
    middle = len(rows) // 2
    return axis, float(X[rows[middle], axis]), build(X, rows[:middle], leaf), build(X, rows[middle:], leaf)


def nearest(X, tree, q):
    best, seen = [np.inf, -1], [0]

    def visit(node):
        if not isinstance(node, tuple):
            for i in node:
                seen[0] += 1
                d = np.sum((X[i] - q) ** 2)
                if d < best[0]:
                    best[:] = [d, int(i)]
            return
        axis, border, left, right = node
        near, far = (left, right) if q[axis] < border else (right, left)
        visit(near)
        if (q[axis] - border) ** 2 <= best[0]:
            visit(far)

    visit(tree)
    return best[1], seen[0]


def signature(X, planes):
    return ((np.atleast_2d(X) @ planes.T) > 0).astype(int) @ (2 ** np.arange(len(planes)))


def lsh_candidates(X, q, tables):
    found = set()
    for planes in tables:
        found |= set(np.flatnonzero(signature(X, planes) == signature(q, planes)[0]).tolist())
    return sorted(found)


def recall(found, truth):
    return float(np.mean([len(set(f) & set(t)) / len(t) for f, t in zip(found, truth)]))


def graph_search(X, links, q, k, ef, start=0):
    d = lambda i: float(np.sum((X[i] - q) ** 2))
    seen, todo, best = {start}, [(d(start), start)], [(-d(start), start)]
    while todo:
        distance, i = heapq.heappop(todo)
        if len(best) >= ef and distance > -best[0][0]:
            break
        for j in links[i]:
            if j not in seen:
                seen.add(j)
                new = d(j)
                if len(best) < ef or new < -best[0][0]:
                    heapq.heappush(todo, (new, j))
                    heapq.heappush(best, (-new, j))
                    if len(best) > ef:
                        heapq.heappop(best)
    return [i for _, i in sorted((-a, i) for a, i in best)][:k], len(seen)
