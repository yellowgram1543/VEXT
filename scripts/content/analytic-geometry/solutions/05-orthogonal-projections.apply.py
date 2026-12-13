# Reference solution for the A2.5 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def project_onto_line(x, b):
    x, b = np.asarray(x, dtype=float), np.asarray(b, dtype=float)
    return (b @ x) / (b @ b) * b


def projection_matrix(B):
    B = np.asarray(B, dtype=float)
    return B @ np.linalg.inv(B.T @ B) @ B.T


def least_squares(A, y):
    A, y = np.asarray(A, dtype=float), np.asarray(y, dtype=float)
    if np.linalg.matrix_rank(A) < A.shape[1]:
        raise ValueError('columns of A are dependent: A^T A is singular')
    return np.linalg.solve(A.T @ A, A.T @ y)


def back_substitute(R, z):
    R, z = np.asarray(R, dtype=float), np.asarray(z, dtype=float)
    n = len(z)
    c = np.zeros(n)
    for i in range(n - 1, -1, -1):
        c[i] = (z[i] - R[i, i + 1:] @ c[i + 1:]) / R[i, i]
    return c


def least_squares_qr(A, y):
    Q, R = np.linalg.qr(np.asarray(A, dtype=float))
    return back_substitute(R, Q.T @ np.asarray(y, dtype=float))
