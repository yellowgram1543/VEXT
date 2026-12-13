# Reference solution for the A3.1 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def minor(A, i, j):
    A = np.asarray(A, dtype=float)
    return np.delete(np.delete(A, i, axis=0), j, axis=1)


def det_cofactor(A):
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    if n == 1:
        return float(A[0, 0])
    return float(sum((-1) ** j * A[0, j] * det_cofactor(minor(A, 0, j)) for j in range(n) if A[0, j] != 0))


def _eliminate(A):
    U = np.asarray(A, dtype=float).copy()
    n, sign, pivots = len(U), 1.0, []
    for k in range(n):
        p = k + int(np.argmax(np.abs(U[k:, k])))
        if U[p, k] == 0:
            return 0.0, pivots + [0.0]
        if p != k:
            U[[k, p]] = U[[p, k]]
            sign = -sign
        for i in range(k + 1, n):
            U[i] -= U[i, k] / U[k, k] * U[k]
        pivots.append(U[k, k])
    return sign, pivots


def det_elimination(A):
    sign, pivots = _eliminate(A)
    return float(sign * np.prod(pivots))


def is_invertible(A, tol=1e-12):
    A = np.asarray(A, dtype=float)
    scale = np.abs(A).max()
    if scale == 0:
        return False
    _, pivots = _eliminate(A)
    return bool(len(pivots) == len(A) and all(abs(p) > tol * scale for p in pivots))


def orientation(p, q, r):
    d = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return int(np.sign(d))


def triangle_area(p, q, r):
    return abs((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])) / 2
