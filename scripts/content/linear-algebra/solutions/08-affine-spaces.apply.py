# Reference solution for the A1.8 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np

def rref(M, tol=1e-10):
    """Given (you wrote this in chapter 3). Returns (R, pivot_columns)."""
    R = np.array(M, dtype=float)
    rows, cols = R.shape
    pivots, r = [], 0
    for c in range(cols):
        if r == rows:
            break
        p = r + np.argmax(np.abs(R[r:, c]))
        if abs(R[p, c]) < tol:
            continue
        R[[r, p]] = R[[p, r]]
        R[r] = R[r] / R[r, c]
        for i in range(rows):
            if i != r:
                R[i] = R[i] - R[i, c] * R[r]
        pivots.append(c)
        r += 1
    R[np.abs(R) < tol] = 0.0
    return R, pivots


def particular_solution(A, b):
    A = np.asarray(A, dtype=float)
    n = A.shape[1]
    R, pivots = rref(np.column_stack([A, b]))
    if n in pivots:                      # a row [0 ... 0 | nonzero]
        return None
    x = np.zeros(n)
    for row, col in enumerate(pivots):
        x[col] = R[row, n]
    return x


def null_space_basis(A):
    A = np.asarray(A, dtype=float)
    n = A.shape[1]
    R, pivots = rref(A)
    basis = []
    for f in [c for c in range(n) if c not in pivots]:
        v = np.zeros(n)
        v[f] = 1.0
        for row, col in enumerate(pivots):
            v[col] = -R[row, f]
        basis.append(v)
    return basis


def solve(A, b):
    x_p = particular_solution(A, b)
    if x_p is None:
        return None
    return x_p, null_space_basis(A)


def in_solution_set(x_p, basis, point, tol=1e-9):
    r = np.asarray(point, dtype=float) - np.asarray(x_p, dtype=float)
    if len(basis) == 0:
        return bool(np.linalg.norm(r) < tol)
    D = np.column_stack(basis)
    lam = np.linalg.lstsq(D, r, rcond=None)[0]
    return bool(np.linalg.norm(D @ lam - r) < tol)


def feasible_interval(x_p, d):
    lo, hi = -np.inf, np.inf
    for xi, di in zip(np.asarray(x_p, dtype=float), np.asarray(d, dtype=float)):
        if di > 0:
            lo = max(lo, -xi / di)
        elif di < 0:
            hi = min(hi, -xi / di)
        elif xi < 0:
            return None
    return lo, hi
