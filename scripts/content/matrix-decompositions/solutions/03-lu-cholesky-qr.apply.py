# Reference solution for the A3.3 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def forward_substitution(L, b):
    L, b = np.asarray(L, dtype=float), np.asarray(b, dtype=float)
    y = np.zeros(len(b))
    for i in range(len(b)):
        y[i] = (b[i] - L[i, :i] @ y[:i]) / L[i, i]
    return y


def back_substitution(U, y):
    U, y = np.asarray(U, dtype=float), np.asarray(y, dtype=float)
    x = np.zeros(len(y))
    for i in range(len(y) - 1, -1, -1):
        x[i] = (y[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x


def lu(A):
    U = np.asarray(A, dtype=float).copy()
    n = len(U)
    L = np.eye(n)
    for k in range(n):
        if U[k, k] == 0:
            raise ValueError('zero pivot: a row swap is needed')
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i] -= L[i, k] * U[k]
    return L, U


def lu_solve(L, U, b):
    return back_substitution(U, forward_substitution(L, b))


def cholesky(A):
    A = np.asarray(A, dtype=float)
    if not np.allclose(A, A.T):
        raise ValueError('not symmetric')
    n = len(A)
    L = np.zeros((n, n))
    for j in range(n):
        d = A[j, j] - L[j, :j] @ L[j, :j]
        if d <= 0:
            raise ValueError('not positive definite')
        L[j, j] = np.sqrt(d)
        for i in range(j + 1, n):
            L[i, j] = (A[i, j] - L[i, :j] @ L[j, :j]) / L[j, j]
    return L


def sample_gaussian(mu, Sigma, n, rng):
    L = cholesky(Sigma)
    z = rng.standard_normal(size=(n, len(mu)))
    return np.asarray(mu, dtype=float) + z @ L.T


def log_det_spd(A):
    return float(2 * np.sum(np.log(np.diag(cholesky(A)))))


def solve_three_ways(A, b):
    A, b = np.asarray(A, dtype=float), np.asarray(b, dtype=float)
    L, U = lu(A)
    try:
        C = cholesky(A)
        x_chol = back_substitution(C.T, forward_substitution(C, b))
    except ValueError:
        x_chol = None
    Q, R = np.linalg.qr(A)
    return {'lu': lu_solve(L, U, b), 'cholesky': x_chol, 'qr': back_substitution(R, Q.T @ b)}
