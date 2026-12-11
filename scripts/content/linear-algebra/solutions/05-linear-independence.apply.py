# Reference solution for the A1.5 Apply stage. Used only by verify_chapter.py; never shipped to learners.
from fractions import Fraction


def pivot_columns(M):
    M = [[Fraction(v) for v in row] for row in M]
    rows, cols = len(M), len(M[0])
    pivots = []
    pivot_row = 0
    for c in range(cols):
        if pivot_row == rows:
            break
        r = next((r for r in range(pivot_row, rows) if M[r][c] != 0), None)
        if r is None:
            continue
        M[pivot_row], M[r] = M[r], M[pivot_row]
        for k in range(pivot_row + 1, rows):
            if M[k][c] != 0:
                f = M[k][c] / M[pivot_row][c]
                M[k] = [a - f * b for a, b in zip(M[k], M[pivot_row])]
        pivots.append(c)
        pivot_row += 1
    return pivots


def is_independent(vectors):
    columns_as_matrix = [list(row) for row in zip(*vectors)]
    return len(pivot_columns(columns_as_matrix)) == len(vectors)


def redundant_features(X, names):
    piv = set(pivot_columns(X))
    return [name for j, name in enumerate(names) if j not in piv]
