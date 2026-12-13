# Reference solution for the A3.5 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def my_svd(A):
    A = np.asarray(A, dtype=float)
    lam, V = np.linalg.eigh(A.T @ A)
    order = np.argsort(lam)[::-1]
    lam, V = np.clip(lam[order], 0, None), V[:, order]
    s = np.sqrt(lam)
    U = (A @ V) / s
    return U, s, V


def condition_number(A):
    s = np.linalg.svd(np.asarray(A, dtype=float), compute_uv=False)
    if s[-1] <= 1e-12 * s[0]:
        return np.inf
    return float(s[0] / s[-1])


def error_amplification(A, b, db):
    A, b, db = (np.asarray(v, dtype=float) for v in (A, b, db))
    x = np.linalg.solve(A, b)
    x2 = np.linalg.solve(A, b + db)
    return float((np.linalg.norm(x2 - x) / np.linalg.norm(x)) / (np.linalg.norm(db) / np.linalg.norm(b)))


def pinv(A, tol=1e-10):
    U, s, Vt = np.linalg.svd(np.asarray(A, dtype=float), full_matrices=False)
    s_inv = np.array([1 / v if v > tol * s[0] else 0.0 for v in s])
    return Vt.T @ np.diag(s_inv) @ U.T
