# Reference solution for the A3.4 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import math

import numpy as np


def diagonalize(A, tol=1e-9):
    A = np.asarray(A, dtype=float)
    vals, P = np.linalg.eig(A)
    if np.any(np.abs(np.imag(vals)) > tol):
        raise ValueError('complex eigenvalues')
    vals, P = np.real(vals), np.real(P)
    if np.linalg.matrix_rank(P, tol=1e-8) < len(A):
        raise ValueError('not enough independent eigenvectors')
    return P, np.diag(vals)


def power_via_eig(A, k):
    P, D = diagonalize(A)
    return P @ np.diag(np.diag(D) ** k) @ np.linalg.inv(P)


def fibonacci(n):
    phi, psi = (1 + math.sqrt(5)) / 2, (1 - math.sqrt(5)) / 2
    return int(round((phi ** n - psi ** n) / math.sqrt(5)))


def spectral(S):
    return np.linalg.eigh(np.asarray(S, dtype=float))


def matrix_sqrt(S):
    vals, Q = spectral(S)
    if np.any(vals <= 0):
        raise ValueError('not positive definite')
    return Q @ np.diag(np.sqrt(vals)) @ Q.T


def whiten(X):
    X = np.asarray(X, dtype=float)
    Xc = X - X.mean(axis=0)
    vals, Q = spectral(np.cov(Xc.T))
    return Xc @ (Q @ np.diag(1 / np.sqrt(vals)) @ Q.T)
