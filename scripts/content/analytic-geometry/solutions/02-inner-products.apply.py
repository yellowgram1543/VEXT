# Reference solution for the A2.2 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def inner(x, y, A):
    return float(np.asarray(x, dtype=float) @ np.asarray(A, dtype=float) @ np.asarray(y, dtype=float))


def gram_matrix(vectors, A):
    n = len(vectors)
    return np.array([[inner(vectors[i], vectors[j], A) for j in range(n)] for i in range(n)])


def is_inner_product(A, tol=1e-10):
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or not np.allclose(A, A.T):
        return False
    return bool(np.linalg.eigvalsh(A).min() > tol)


def witness(A):
    A = np.asarray(A, dtype=float)
    w, V = np.linalg.eigh(A)
    if w[0] > 1e-10:
        raise ValueError('A is positive definite: no witness exists')
    return V[:, 0]
