# Reference solution for the A2.4 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def project(v, u):
    v, u = np.asarray(v, dtype=float), np.asarray(u, dtype=float)
    return (v @ u) / (u @ u) * u


def is_orthonormal(vectors, tol=1e-9):
    V = [np.asarray(v, dtype=float) for v in vectors]
    for i, a in enumerate(V):
        if abs(a @ a - 1) > tol:
            return False
        for b in V[:i]:
            if abs(a @ b) > tol:
                return False
    return True


def gram_schmidt(vectors, tol=1e-10):
    basis = []
    for v in vectors:
        w = np.asarray(v, dtype=float).copy()
        for u in basis:
            w = w - (w @ u) * u          # modified Gram-Schmidt
        n = np.linalg.norm(w)
        if n < tol * max(1.0, np.linalg.norm(v)):
            raise ValueError('vector depends on the earlier ones')
        basis.append(w / n)
    return basis


def qr(A):
    A = np.asarray(A, dtype=float)
    Q = np.column_stack(gram_schmidt([A[:, j] for j in range(A.shape[1])]))
    R = np.triu(Q.T @ A)
    return Q, R
