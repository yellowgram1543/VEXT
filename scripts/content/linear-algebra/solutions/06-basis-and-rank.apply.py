# Reference solution for the A1.6 Apply stage. Used only by verify_chapter.py; never shipped to learners.
from fractions import Fraction


def rref(M):
    M = [[Fraction(v) for v in row] for row in M]
    rows, cols = len(M), len(M[0])
    pivots, pr = [], 0
    for c in range(cols):
        if pr == rows:
            break
        r = next((r for r in range(pr, rows) if M[r][c] != 0), None)
        if r is None:
            continue
        M[pr], M[r] = M[r], M[pr]
        p = M[pr][c]
        M[pr] = [v / p for v in M[pr]]
        for k in range(rows):
            if k != pr and M[k][c] != 0:
                f = M[k][c]
                M[k] = [a - f * b for a, b in zip(M[k], M[pr])]
        pivots.append(c)
        pr += 1
    return M, pivots


def rank(M):
    return len(rref(M)[1])


def compress(M):
    R, pivots = rref(M)
    return pivots, [row for row in R if any(v != 0 for v in row)]


def reconstruct(M, basis_cols, C):
    B = [[Fraction(row[j]) for j in basis_cols] for row in M]
    r, n = len(C), len(C[0])
    return [[sum(B[i][k] * C[k][j] for k in range(r)) for j in range(n)] for i in range(len(M))]


def storage(M, r):
    m, n = len(M), len(M[0])
    return m * n, r * (m + n)
