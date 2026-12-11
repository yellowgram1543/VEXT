# Reference solution for the A1.3 Apply stage. Used only by verify_chapter.py; never shipped to learners.
from fractions import Fraction


def rref(M):
    M = [[Fraction(v) for v in row] for row in M]
    rows, cols = len(M), len(M[0])
    pivot_row = 0
    for c in range(cols):
        if pivot_row == rows:
            break
        r = next((r for r in range(pivot_row, rows) if M[r][c] != 0), None)
        if r is None:
            continue
        M[pivot_row], M[r] = M[r], M[pivot_row]
        p = M[pivot_row][c]
        M[pivot_row] = [v / p for v in M[pivot_row]]
        for k in range(rows):
            if k != pivot_row and M[k][c] != 0:
                f = M[k][c]
                M[k] = [a - f * b for a, b in zip(M[k], M[pivot_row])]
        pivot_row += 1
    return M


def solve(A, b):
    n = len(A[0])
    R = rref([list(row) + [bi] for row, bi in zip(A, b)])
    for row in R:
        if all(v == 0 for v in row[:n]) and row[n] != 0:
            return 'none', None
    x = [Fraction(0)] * n
    pivots = 0
    for row in R:
        c = next((j for j in range(n) if row[j] != 0), None)
        if c is not None:
            x[c] = row[n]          # free variables are 0, so only the pivot term remains
            pivots += 1
    return ('unique' if pivots == n else 'infinite'), x


def inverse(A):
    n = len(A)
    R = rref([list(row) + [1 if i == j else 0 for j in range(n)] for i, row in enumerate(A)])
    for i in range(n):
        if any(R[i][j] != (1 if i == j else 0) for j in range(n)):
            raise ValueError('matrix is singular')
    return [row[n:] for row in R]
