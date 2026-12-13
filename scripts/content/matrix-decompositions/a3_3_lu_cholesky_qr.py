"""
Generates A3.3 "LU, Cholesky and QR in Practice" (MML ch. 4.3, extended with LU and QR, written in our own words).

Run from the repo root:
    python3 scripts/content/matrix-decompositions/a3_3_lu_cholesky_qr.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os
from fractions import Fraction as F

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "matrix-decompositions", "chapters", "03-lu-cholesky-qr.json")

PURPLE, DARK, ORANGE, BLUE = "#7B287D", "#330C2F", "#E07A5F", "#3D8BFD"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def lu_nopivot(A):
    A = [[F(x) for x in r] for r in A]
    n = len(A)
    L = [[F(int(i == j)) for j in range(n)] for i in range(n)]
    U = [r[:] for r in A]
    for k in range(n):
        for i in range(k + 1, n):
            m = U[i][k] / U[k][k]
            L[i][k] = m
            U[i] = [a - m * b for a, b in zip(U[i], U[k])]
    return L, U


def chol(A):
    A = np.asarray(A, float)
    n = len(A)
    L = np.zeros((n, n))
    for j in range(n):
        d = A[j, j] - L[j, :j] @ L[j, :j]
        if d <= 0:
            raise ValueError
        L[j, j] = math.sqrt(d)
        for i in range(j + 1, n):
            L[i, j] = (A[i, j] - L[i, :j] @ L[j, :j]) / L[j, j]
    return L


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
A3 = [[2, 1, 1], [4, 3, 3], [2, 3, 4]]
L3, U3 = lu_nopivot(A3)
assert L3 == [[1, 0, 0], [2, 1, 0], [1, 2, 1]] and U3 == [[2, 1, 1], [0, 1, 1], [0, 0, 1]]
assert np.allclose(np.array(L3, float) @ np.array(U3, float), A3) and round(np.linalg.det(A3)) == 2
b3 = np.array(A3) @ [1, 1, 1]
assert b3.tolist() == [4, 10, 9]
y = [4, 10 - 2 * 4, 9 - 1 * 4 - 2 * 2]
assert y == [4, 2, 1]
x3 = 1; x2 = (2 - 1 * x3) / 1; x1 = (4 - 1 * x2 - 1 * x3) / 2
assert (x1, x2, x3) == (1, 1, 1)
L2, U2 = lu_nopivot([[2, 1], [6, 4]])
assert L2 == [[1, 0], [3, 1]] and U2 == [[2, 1], [0, 1]]
assert lu_nopivot([[2, 1], [4, 5]])[0] == [[1, 0], [2, 1]]
# Cholesky
assert np.allclose(chol([[4, 2], [2, 5]]), [[2, 0], [1, 2]])
assert np.allclose(chol([[9, 6], [6, 5]]), [[3, 0], [2, 1]])
SIG = np.array([[16, 12], [12, 25]])
assert np.allclose(chol(SIG), [[4, 0], [3, 4]]) and np.allclose(np.linalg.cholesky(SIG), [[4, 0], [3, 4]])
for M in ([[1, 2], [2, 1]], [[1, 1], [1, 1]], [[0, 0], [0, 1]]):
    try:
        chol(M); raise AssertionError
    except ValueError:
        pass
QC = [[[4, 2], [2, 5]], [[1, 2], [2, 1]], [[2, 0], [0, 3]], [[1, 1], [0, 1]], [[1, 1], [1, 1]]]
def spd(M):
    M = np.asarray(M, float)
    return np.allclose(M, M.T) and np.linalg.eigvalsh(M).min() > 1e-12
assert [spd(m) for m in QC] == [True, False, True, False, False]
Q1 = [[[4, 2], [2, 5]], [[1, 2], [2, 1]], np.eye(2), [[2, -1], [-1, 2]], [[0, 0], [0, 1]]]
assert [spd(m) for m in Q1] == [True, False, True, True, False]
# log det via Cholesky
assert np.isclose(2 * np.log(np.diag(chol(SIG))).sum(), np.log(np.linalg.det(SIG)))
# det via LU with a swap: diag (2, -3, 0.5), one swap -> 3
assert -(2 * -3 * 0.5) == 3 and 3 * -2 * 5 == -30
# small pivot disaster
eps = 1e-20
Abad = np.array([[eps, 1.0], [1.0, 1.0]]); bbad = np.array([1.0, 2.0])
l21 = 1.0 / eps
u22 = 1.0 - l21 * 1.0
y2 = 2.0 - l21 * 1.0
xx2 = y2 / u22
xx1 = (1.0 - xx2) / eps
assert xx1 == 0.0 and np.allclose(np.linalg.solve(Abad, bbad), [1, 1])
# [[0,1],[1,0]] has no LU without swaps
try:
    lu_nopivot([[0, 1], [1, 0]]); raise AssertionError
except ZeroDivisionError:
    pass

# Code trace: 2x2 Cholesky
TRACE_CODE = """a11, a21, a22 = 4, 2, 5
l11 = a11 ** 0.5
l21 = a21 / l11
l22 = (a22 - l21 ** 2) ** 0.5"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": dict(ns)})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[1]["vars"]["l11"] == 2.0 and TRACE[2]["vars"]["l21"] == 1.0 and TRACE[3]["vars"]["l22"] == 2.0
TRACE[1]["note"] = "The top-left entry must equal l11², so l11 = √4 = 2."
TRACE[2]["note"] = "Entry (2,1) of L Lᵀ is l21·l11, so l21 = 2 / 2 = 1."
TRACE[3]["note"] = "Entry (2,2) is l21² + l22², so l22 = √(5 − 1) = 2. L = [[2, 0], [1, 2]]."

CODE_LU = """import numpy as np

def lu(A):
    n = len(A)
    L, U = np.eye(n), A.astype(float).copy()
    for k in range(n):
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]      # remember the multiplier
            U[i] -= L[i, k] * U[k]           # eliminate
    return L, U

A = np.array([[2, 1, 1], [4, 3, 3], [2, 3, 4]])
L, U = lu(A)
print('L =', L.astype(int).tolist())
print('U =', U.astype(int).tolist())
print('L @ U == A:', np.allclose(L @ U, A))
print('det(A) = product of U diagonal =', np.prod(np.diag(U)))"""

CODE_SAMPLE = """import numpy as np

mu = np.array([50.0, 30.0])                 # average daily kg: tea, snacks
Sigma = np.array([[16.0, 12.0], [12.0, 25.0]])
L = np.linalg.cholesky(Sigma)               # lower triangular, L @ L.T == Sigma
print('L =', np.round(L, 6).tolist())

rng = np.random.default_rng(0)
z = rng.standard_normal(size=(100_000, 2))  # independent standard normals
days = mu + z @ L.T                         # each row: x = mu + L z

print('sample mean close to mu:', np.allclose(days.mean(axis=0), mu, atol=0.1))
print('sample covariance close to Sigma:', np.allclose(np.cov(days.T), Sigma, rtol=0.03))
print('tea and snacks move together (correlation 0.6):', np.isclose(np.corrcoef(days.T)[0, 1], 0.6, atol=0.01))"""

OUT_LU, OUT_SAMPLE = run(CODE_LU), run(CODE_SAMPLE)
assert "L = [[1, 0, 0], [2, 1, 0], [1, 2, 1]]" in OUT_LU and "product of U diagonal = 2.0" in OUT_LU
assert "L = [[4.0, 0.0], [3.0, 4.0]]" in OUT_SAMPLE and "True" in OUT_SAMPLE.splitlines()[-1] and "False" not in OUT_SAMPLE

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np

def forward_substitution(L, b):
    # Given: solve L y = b for lower-triangular L, top row first
    L, b = np.asarray(L, dtype=float), np.asarray(b, dtype=float)
    y = np.zeros(len(b))
    for i in range(len(b)):
        y[i] = (b[i] - L[i, :i] @ y[:i]) / L[i, i]
    return y

def back_substitution(U, y):
    # Given: solve U x = y for upper-triangular U, bottom row first
    U, y = np.asarray(U, dtype=float), np.asarray(y, dtype=float)
    x = np.zeros(len(y))
    for i in range(len(y) - 1, -1, -1):
        x[i] = (y[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x

def lu(A):
    # TODO: Gaussian elimination without row swaps. Return (L, U): L unit lower triangular
    # holding the multipliers, U upper triangular. Raise ValueError on a zero pivot.
    pass

def lu_solve(L, U, b):
    # TODO: L y = b, then U x = y
    pass

def cholesky(A):
    # TODO: A = L L^T for symmetric positive definite A (column by column).
    # Raise ValueError if A is not symmetric or a diagonal step would take sqrt of a number <= 0.
    pass

def sample_gaussian(mu, Sigma, n, rng):
    # TODO: n samples (rows) from N(mu, Sigma): x = mu + L z with z = rng.standard_normal(...)
    pass

def log_det_spd(A):
    # TODO: log(det A) for SPD A, via the Cholesky diagonal (never forms det itself)
    pass

def solve_three_ways(A, b):
    # TODO: return {'lu': ..., 'cholesky': ... (None if A is not SPD), 'qr': ...}
    # For QR use np.linalg.qr(A) then back_substitution(R, Q.T @ b)
    pass

A = np.array([[2.0, 1, 1], [4, 3, 3], [2, 3, 4]])
print(lu(A))
'''

M1_TESTS = """import numpy as np
A = np.array([[2.0, 1, 1], [4, 3, 3], [2, 3, 4]])
L, U = lu(A)
assert np.allclose(L, [[1, 0, 0], [2, 1, 0], [1, 2, 1]]) and np.allclose(U, [[2, 1, 1], [0, 1, 1], [0, 0, 1]])
assert np.allclose(L @ U, A)
assert np.allclose(lu_solve(L, U, np.array([4.0, 10, 9])), [1, 1, 1])
for b in np.random.default_rng(1).normal(size=(5, 3)):
    assert np.allclose(lu_solve(L, U, b), np.linalg.solve(A, b)), 'factor once, solve for many right-hand sides'
try:
    lu(np.array([[0.0, 1], [1, 0]]))
    raise AssertionError('a zero pivot needs a row swap: raise ValueError')
except ValueError:
    pass"""

M2_TESTS = """import numpy as np
assert np.allclose(cholesky(np.array([[4.0, 2], [2, 5]])), [[2, 0], [1, 2]])
S = np.array([[16.0, 12], [12, 25]])
assert np.allclose(cholesky(S), [[4, 0], [3, 4]])
B = np.random.default_rng(2).normal(size=(6, 4)); C = B.T @ B + 0.1 * np.eye(4)
Lc = cholesky(C)
assert np.allclose(Lc, np.tril(Lc)) and np.allclose(Lc @ Lc.T, C) and np.allclose(Lc, np.linalg.cholesky(C))
for bad in (np.array([[1.0, 2], [2, 1]]), np.array([[1.0, 1], [1, 1]]), np.array([[2.0, 1], [0, 2]])):
    try:
        cholesky(bad)
        raise AssertionError('Cholesky only exists for symmetric positive definite matrices')
    except ValueError:
        pass
rng = np.random.default_rng(0)
X = sample_gaussian(np.array([50.0, 30]), S, 100_000, rng)
assert X.shape == (100_000, 2)
assert np.allclose(X.mean(axis=0), [50, 30], atol=0.1) and np.allclose(np.cov(X.T), S, rtol=0.03), 'samples must have the requested mean and covariance'
assert np.isclose(log_det_spd(S), np.log(np.linalg.det(S)))"""

M3_TESTS = """import numpy as np
S = np.array([[16.0, 12], [12, 25]]); b = np.array([1.0, 2])
res = solve_three_ways(S, b)
assert set(res) == {'lu', 'cholesky', 'qr'}
for k in ('lu', 'cholesky', 'qr'):
    assert np.allclose(res[k], np.linalg.solve(S, b)), k
A = np.array([[2.0, 1, 1], [4, 3, 3], [2, 3, 4]])
res = solve_three_ways(A, np.array([4.0, 10, 9]))
assert res['cholesky'] is None, 'not symmetric: no Cholesky'
assert np.allclose(res['lu'], [1, 1, 1]) and np.allclose(res['qr'], [1, 1, 1])
big = np.random.default_rng(3).normal(size=(200, 200)); spd = big @ big.T + 200 * np.eye(200)
assert np.isclose(log_det_spd(spd), np.linalg.slogdet(spd)[1]), 'log-det of a 200 x 200 matrix without overflow'"""

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "md-lu-cholesky-qr",
    "slug": "03-lu-cholesky-qr",
    "title": "LU, Cholesky and QR in Practice",
    "glossary": [
        {"term": "matrix decomposition", "definition": "Writing a matrix as a product of simpler ones (triangular, orthogonal, diagonal) so that solving, inverting or analysing it becomes easy. Also called a factorisation."},
        {"term": "LU decomposition", "definition": "$A = LU$ with $L$ unit lower triangular (the elimination multipliers) and $U$ upper triangular (the echelon form). With row swaps: $PA = LU$.", "latex": "A = LU"},
        {"term": "Cholesky decomposition", "definition": "$A = LL^\\top$ for a symmetric positive definite $A$, with $L$ lower triangular with positive diagonal. Half the work of LU; it exists exactly when $A$ is positive definite.", "latex": "A = LL^\\top"},
        {"term": "forward substitution", "definition": "Solving a lower-triangular system $L\\mathbf{y} = \\mathbf{b}$ from the top row down, one unknown at a time."},
        {"term": "back substitution", "definition": "Solving an upper-triangular system $U\\mathbf{x} = \\mathbf{y}$ from the bottom row up."},
        {"term": "partial pivoting", "definition": "Swapping rows during elimination so the pivot is the largest available entry in its column. Avoids zero pivots and keeps rounding errors small; gives $PA = LU$."},
        {"term": "permutation matrix", "definition": "An identity matrix with its rows reordered. Multiplying by it on the left swaps the rows of a matrix.", "latex": "P"},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Same Matrix, New Numbers Every Week",
                 "content": "Meena's accountant balances the stall's books with the same set of equations every week: the same coefficients $A$ (recipes, prices, supplier ratios), only the right-hand side $\\mathbf{b}$ changes (this week's totals). Re-running full elimination every Monday repeats the same expensive work again and again.\n\nThe fix: do the elimination **once**, write down what it did as two triangular matrices, and from then on each week's solve is cheap. That's a **matrix decomposition**: split $A$ into simple pieces once, then reuse them. This chapter covers the three that do almost all practical work: **LU**, **Cholesky** and **QR**."},
                {"id": "u-idea", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Why triangular pieces?",
                          "body": "A **[[matrix decomposition]]** writes $A$ as a product of matrices that are easy to work with. Triangular systems are the easiest of all: in $L\\mathbf{y} = \\mathbf{b}$ the first row has one unknown, the second row two (one already known), and so on. That's **[[forward substitution]]**; going bottom-up through an upper-triangular system is **[[back substitution]]** (A2.5). Each costs about $n^2$ operations, versus about $n^3$ for elimination."}},
                {"id": "u-lu-def", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (LU decomposition)",
                          "body": "Gaussian elimination (A1.3) turns $A$ into an upper-triangular $U$ by subtracting multiples $\\ell_{ik}$ of row $k$ from row $i$. Storing those multipliers below the diagonal of an identity matrix gives a unit lower-triangular $L$, and\n\n$$A = LU.$$\n\nThis is the **[[LU decomposition]]**. To solve $A\\mathbf{x} = \\mathbf{b}$: first $L\\mathbf{y} = \\mathbf{b}$ (forward), then $U\\mathbf{x} = \\mathbf{y}$ (back). Factoring costs about $\\tfrac23 n^3$ operations **once**; every new $\\mathbf{b}$ costs only about $2n^2$."}},
                {"id": "u-we-lu", "type": "worked-example", "title": "LU of a 3 × 3 matrix",
                 "data": [
                     {"label": "Matrix", "content": "$A = \\begin{bmatrix} 2 & 1 & 1 \\\\ 4 & 3 & 3 \\\\ 2 & 3 & 4 \\end{bmatrix}$."},
                     {"label": "Column 1", "content": "$R_2 \\leftarrow R_2 - 2R_1$ and $R_3 \\leftarrow R_3 - 1R_1$: rows become $(0, 1, 1)$ and $(0, 2, 3)$. Multipliers $\\ell_{21} = 2$, $\\ell_{31} = 1$."},
                     {"label": "Column 2", "content": "$R_3 \\leftarrow R_3 - 2R_2$: row 3 becomes $(0, 0, 1)$. Multiplier $\\ell_{32} = 2$."},
                     {"label": "Read off", "content": "$L = \\begin{bmatrix} 1 & 0 & 0 \\\\ 2 & 1 & 0 \\\\ 1 & 2 & 1 \\end{bmatrix}$, $U = \\begin{bmatrix} 2 & 1 & 1 \\\\ 0 & 1 & 1 \\\\ 0 & 0 & 1 \\end{bmatrix}$. Check row 3 of $LU$: $1 \\cdot (2, 1, 1) + 2 \\cdot (0, 1, 1) + 1 \\cdot (0, 0, 1) = (2, 3, 4)$ ✓. Bonus: $\\det A = 2 \\cdot 1 \\cdot 1 = 2$ (A3.1)."}],
                 "meta": {"insight": "LU is not a new algorithm: it's elimination with a notebook. $U$ is where you end up; $L$ remembers how you got there."}},
                {"id": "u-we-solve", "type": "worked-example", "title": "Solving with the factors",
                 "data": [
                     {"label": "Right-hand side", "content": "Solve $A\\mathbf{x} = (4, 10, 9)$."},
                     {"label": "Forward: L y = b", "content": "$y_1 = 4$; $\\;2y_1 + y_2 = 10 \\Rightarrow y_2 = 2$; $\\;y_1 + 2y_2 + y_3 = 9 \\Rightarrow y_3 = 1$."},
                     {"label": "Back: U x = y", "content": "$x_3 = 1$; $\\;x_2 + x_3 = 2 \\Rightarrow x_2 = 1$; $\\;2x_1 + x_2 + x_3 = 4 \\Rightarrow x_1 = 1$."},
                     {"label": "Next week", "content": "A new $\\mathbf{b}$ reuses the same $L$ and $U$: two cheap triangular solves, no elimination."}],
                 "meta": {"insight": "This is what `np.linalg.solve` does internally: factor, then two substitutions."}},
                {"id": "u-pivot", "type": "text",
                 "content": "**When a pivot is zero.** $\\begin{bmatrix} 0 & 1 \\\\ 1 & 0 \\end{bmatrix}$ is perfectly invertible, but elimination can't start: the first pivot is 0. Swapping the rows fixes it. Recording swaps in a **[[permutation matrix]]** $P$ gives $PA = LU$, and **every** invertible matrix has such a factorisation. In practice libraries always swap in the largest available entry of the column (**[[partial pivoting]]**), even when the pivot isn't zero, because small pivots amplify rounding errors (see the optional section below)."},
                {"id": "u-chol-def", "type": "callout",
                 "data": {"variant": "theorem", "label": "Theorem (Cholesky decomposition)",
                          "body": "A symmetric matrix $A$ is positive definite (A2.2) **exactly when** it can be written as\n\n$$A = LL^\\top$$\n\nwith $L$ lower triangular with positive diagonal entries. This **[[Cholesky decomposition]]** is unique, needs no pivoting, and costs about $\\tfrac13 n^3$: half of LU. Trying to compute it is also the standard **test** for positive definiteness: it fails (a square root of a negative number appears) exactly when $A$ isn't positive definite.",
                          "proof": "If $A = LL^\\top$ with invertible $L$, then $\\mathbf{x}^\\top A\\mathbf{x} = \\lVert L^\\top\\mathbf{x}\\rVert^2 > 0$ for $\\mathbf{x} \\neq \\mathbf{0}$. Conversely, compare entries of $LL^\\top$ with $A$ column by column: $a_{11} = \\ell_{11}^2$ gives $\\ell_{11}$; $a_{i1} = \\ell_{i1}\\ell_{11}$ gives the rest of column 1; then $a_{22} = \\ell_{21}^2 + \\ell_{22}^2$ gives $\\ell_{22}$, and so on. Positive definiteness guarantees every number under a square root is positive."}},
                {"id": "u-chol-formula", "type": "formula-intuition",
                 "content": "Computing Cholesky column by column",
                 "data": {"formula": "\\ell_{jj} = \\sqrt{a_{jj} - \\sum_{k<j} \\ell_{jk}^2}, \\qquad \\ell_{ij} = \\frac{1}{\\ell_{jj}}\\Big(a_{ij} - \\sum_{k<j} \\ell_{ik}\\ell_{jk}\\Big) \\;\\; (i > j)",
                          "symbols": [{"symbol": "\\ell_{jj}", "meaning": "diagonal entry: what's left of $a_{jj}$ after earlier columns, square-rooted"},
                                      {"symbol": "\\ell_{ij}", "meaning": "below the diagonal: what's left of $a_{ij}$, divided by the diagonal"}]},
                 "meta": {"insight": "Each entry of $L$ is found by matching one entry of $LL^\\top$ to $A$. If a diagonal step needs $\\sqrt{\\text{negative}}$, $A$ wasn't positive definite: stop."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: a 2 × 2 Cholesky",
                 "data": {"steps": [
                     {"content": "Factor $A = \\begin{bmatrix} 9 & 6 \\\\ 6 & 5 \\end{bmatrix} = LL^\\top$."},
                     {"content": "$\\ell_{11} = \\sqrt9 = 3$ and $\\ell_{21} = 6/3 = 2$."},
                     {"blank": True, "prompt": "$\\ell_{22} = \\sqrt{5 - \\ell_{21}^2} = \\sqrt{5 - 4} = \\;?$", "format": "numeric", "answer": "1"},
                     {"content": "$L = \\begin{bmatrix} 3 & 0 \\\\ 2 & 1 \\end{bmatrix}$. Check: $LL^\\top = \\begin{bmatrix} 9 & 6 \\\\ 6 & 4 + 1 \\end{bmatrix}$ ✓"}],
                     "explanation": "$\\sqrt1 = 1$."}},
                {"id": "u-qc-chol", "type": "quick-check",
                 "data": {"question": "Which matrices have a Cholesky decomposition? Select all that apply.",
                          "format": "multi",
                          "options": ["$\\begin{bmatrix} 4 & 2 \\\\ 2 & 5 \\end{bmatrix}$", "$\\begin{bmatrix} 1 & 2 \\\\ 2 & 1 \\end{bmatrix}$", "$\\begin{bmatrix} 2 & 0 \\\\ 0 & 3 \\end{bmatrix}$", "$\\begin{bmatrix} 1 & 1 \\\\ 0 & 1 \\end{bmatrix}$", "$\\begin{bmatrix} 1 & 1 \\\\ 1 & 1 \\end{bmatrix}$"],
                          "answer": [0, 2],
                          "explanation": "Only symmetric positive definite ones. $\\begin{bmatrix} 1 & 2 \\\\ 2 & 1 \\end{bmatrix}$ needs $\\sqrt{1 - 4}$; the shear isn't symmetric; $\\begin{bmatrix} 1 & 1 \\\\ 1 & 1 \\end{bmatrix}$ is only semidefinite ($\\ell_{22} = \\sqrt{0}$, not positive)."}},
                {"id": "u-sample", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Cholesky makes correlated randomness",
                          "body": "Meena wants realistic simulated days: tea sales average 50 kg, snacks 30 kg, and they **rise and fall together**, with covariance $\\Sigma = \\begin{bmatrix} 16 & 12 \\\\ 12 & 25 \\end{bmatrix}$. Computers only produce independent standard normal numbers $\\mathbf{z}$. The fix: $\\mathbf{x} = \\boldsymbol{\\mu} + L\\mathbf{z}$ with $\\Sigma = LL^\\top$. Since $\\operatorname{Cov}(L\\mathbf{z}) = L\\,I\\,L^\\top = \\Sigma$, the samples have exactly the right spread and correlation. Here $L = \\begin{bmatrix} 4 & 0 \\\\ 3 & 4 \\end{bmatrix}$: tea $= 50 + 4z_1$, snacks $= 30 + 3z_1 + 4z_2$. The shared $z_1$ is what ties them together."}},
                {"id": "u-qr", "type": "text",
                 "content": "**QR, the third workhorse.** From A2.4–A2.5: $A = QR$ with orthonormal columns in $Q$ and upper-triangular $R$, for **any** matrix with independent columns, square or tall. Solving is $R\\mathbf{x} = Q^\\top\\mathbf{b}$ by back substitution. It costs about twice as much as LU for square matrices, but orthogonal matrices never amplify errors, which is why it's the safe choice for least squares (A2.5)."},
                {"id": "u-compare", "type": "comparison",
                 "data": {"headers": ["", "LU ($PA = LU$)", "Cholesky ($A = LL^\\top$)", "QR ($A = QR$)"],
                          "items": [
                              ["Works for", "any square invertible matrix", "symmetric positive definite only", "any matrix with independent columns (also tall)"],
                              ["Cost (square $n \\times n$)", "$\\approx \\tfrac23 n^3$", "$\\approx \\tfrac13 n^3$ (cheapest)", "$\\approx \\tfrac43 n^3$"],
                              ["Pivoting", "needed (row swaps)", "never", "not needed"],
                              ["Typical use", "general systems, determinants", "covariances, kernels, Gaussian sampling, PD test", "least squares, numerically delicate problems"]]}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "You must solve $A\\mathbf{x} = \\mathbf{b}$ for the same $1000 \\times 1000$ matrix $A$ and 500 different $\\mathbf{b}$'s. What's best?",
                 "data": {"options": ["Call a full solver 500 times", "Compute $A^{-1}$ once and multiply 500 times", "Factor $A = LU$ once, then do 500 pairs of triangular solves"],
                          "answer": "Factor once, then substitute.",
                          "explanation": "Factoring is the $n^3$ part; each pair of substitutions is only $n^2$. Computing $A^{-1}$ also costs $n^3$ and, multiplied out, is less accurate than substitution. 500 full solves would redo the $n^3$ work 500 times."}},
                {"id": "u-counter", "type": "counterexample", "title": "Invertible, but no LU without a row swap",
                 "content": "$A = \\begin{bmatrix} 0 & 1 \\\\ 1 & 0 \\end{bmatrix}$ has $\\det A = -1$, so it's invertible. But with $L$ unit lower triangular, the top-left entry of $LU$ is $u_{11}$, so $u_{11} = 0$; then the entry below it, $\\ell_{21}u_{11}$, would also be 0, not 1. No such $L$ and $U$ exist: the first pivot is 0.",
                 "meta": {"misconception": "Every invertible matrix has an LU decomposition.",
                          "correction": "Only after reordering rows: $PA = LU$ always exists for invertible $A$. That's why library routines return a permutation too."}},
                {"id": "u-pitfall", "type": "pitfall",
                 "meta": {"misconception": "To solve $A\\mathbf{x} = \\mathbf{b}$ in code, write `np.linalg.inv(A) @ b`.",
                          "correction": "Use `np.linalg.solve(A, b)` (LU inside), or `scipy.linalg.cho_solve` / `np.linalg.cholesky` for positive definite $A$. Forming the inverse is slower and less accurate, and is almost never what you actually need."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Why tiny pivots are dangerous",
                 "content": "Take $A = \\begin{bmatrix} 10^{-20} & 1 \\\\ 1 & 1 \\end{bmatrix}$, $\\mathbf{b} = (1, 2)$, whose solution is essentially $(1, 1)$. Without pivoting, the multiplier is $10^{20}$, $u_{22} = 1 - 10^{20}$ rounds to $-10^{20}$, back substitution gives $x_2 = 1$, and then $x_1 = (1 - 1)/10^{-20} = 0$: a completely wrong answer. Swapping the rows first (partial pivoting) makes the multiplier $10^{-20}$ and everything is accurate. Rule of thumb: never divide by a small pivot when a bigger one is available.",
                 "data": {"level": "optional"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**Gaussian processes** (a classic model for uncertainty-aware regression) need to solve systems with an $n \\times n$ kernel matrix and compute its log-determinant: both done with one Cholesky factorisation, $\\log\\det K = 2\\sum_i \\log\\ell_{ii}$. A common practical error, \"matrix not positive definite\", is fixed by adding a tiny \"jitter\" $10^{-6}I$. **Sampling** from multivariate Gaussians (simulation, data augmentation, Bayesian models) uses $\\boldsymbol{\\mu} + L\\mathbf{z}$. **Second-order optimisers** solve Hessian systems with Cholesky. And **least-squares solvers** for linear regression use QR (or SVD, A3.5) rather than the normal equations."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "Decompositions split $A$ into simple factors once; then solves are cheap triangular substitutions.",
                     "LU: elimination with the multipliers saved, $A = LU$ (or $PA = LU$ with row swaps). Factor $\\approx \\tfrac23 n^3$, each solve $\\approx 2n^2$.",
                     "Cholesky: $A = LL^\\top$ exactly for symmetric positive definite $A$; half the cost of LU, no pivoting, and a test for positive definiteness.",
                     "Sampling: $\\mathbf{x} = \\boldsymbol{\\mu} + L\\mathbf{z}$ has covariance $LL^\\top = \\Sigma$.",
                     "QR: $A = QR$ for any independent columns; the stable choice for least squares.",
                     "Don't compute $A^{-1}$ to solve a system; pivot to avoid tiny pivots."],
                     "formulas": ["A = LU \\;\\; (PA = LU)",
                                  "A = LL^\\top",
                                  "\\mathbf{x} = \\boldsymbol{\\mu} + L\\mathbf{z} \\;\\Rightarrow\\; \\operatorname{Cov}(\\mathbf{x}) = LL^\\top"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-we-logdet", "type": "worked-example", "title": "A log-determinant from Cholesky",
                 "data": [
                     {"label": "Matrix", "content": "$\\Sigma = \\begin{bmatrix} 16 & 12 \\\\ 12 & 25 \\end{bmatrix} = LL^\\top$ with $L = \\begin{bmatrix} 4 & 0 \\\\ 3 & 4 \\end{bmatrix}$."},
                     {"label": "Determinant", "content": "$\\det\\Sigma = \\det L\\,\\det L^\\top = (4 \\cdot 4)^2 = 256$. Check: $16 \\cdot 25 - 144 = 256$ ✓"},
                     {"label": "Log-determinant", "content": "$\\log\\det\\Sigma = 2(\\log 4 + \\log 4) \\approx 5.545$: a sum of logs, so it never overflows, even for huge matrices."}],
                 "meta": {"insight": "This is exactly how Gaussian likelihoods are computed in practice."}},
                {"id": "r-code-lu", "type": "runnable-code", "title": "LU in a few lines",
                 "data": {"code": CODE_LU, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_LU}},
                {"id": "r-trace", "type": "code-trace", "title": "A 2 × 2 Cholesky, entry by entry",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 3, "variable": "l22", "answer": "2.0"}]}},
                {"id": "r-code-sample", "type": "runnable-code", "title": "Simulating correlated sales with Cholesky",
                 "data": {"code": CODE_SAMPLE, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_SAMPLE}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["Claim: $A = \\begin{bmatrix} 1 & 2 \\\\ 2 & 1 \\end{bmatrix}$ has a Cholesky factor.",
                                    "$\\ell_{11} = \\sqrt{1} = 1$ and $\\ell_{21} = 2 / 1 = 2$.",
                                    "$\\ell_{22} = \\sqrt{1 - 2^2} = \\sqrt{3}$.",
                                    "So $A = LL^\\top$ with $L = \\begin{bmatrix} 1 & 0 \\\\ 2 & \\sqrt3 \\end{bmatrix}$."],
                          "errorLine": 2,
                          "explanation": "$1 - 4 = -3$, and $\\sqrt{-3}$ isn't real. The factorisation breaks down, which proves $A$ is not positive definite (as A2.2 found with $\\mathbf{x} = (1, -1)$)."}},
                {"id": "r-matching", "type": "matching", "title": "Match the task to the decomposition",
                 "data": {"left": ["Solve $A\\mathbf{x} = \\mathbf{b}$ for many $\\mathbf{b}$, general square $A$", "Sample from $\\mathcal{N}(\\boldsymbol{\\mu}, \\Sigma)$", "Least squares with a tall $A$", "Check whether a symmetric matrix is positive definite", "Compute $\\det A$ for a general square $A$"],
                          "right": ["LU (with pivoting)", "Cholesky of $\\Sigma$", "QR", "Try Cholesky: it fails if not", "Product of $U$'s diagonal (sign from swaps)"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "The right tool for each job."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "LU", "back": "$A = LU$: $L$ = multipliers (unit lower), $U$ = echelon form. With swaps, $PA = LU$."},
                     {"front": "Solving with LU", "back": "Forward $L\\mathbf{y} = \\mathbf{b}$, then back $U\\mathbf{x} = \\mathbf{y}$."},
                     {"front": "Cholesky exists exactly when…", "back": "$A$ is symmetric positive definite."},
                     {"front": "Cholesky cost vs LU", "back": "About half."},
                     {"front": "Sampling a Gaussian", "back": "$\\mathbf{x} = \\boldsymbol{\\mu} + L\\mathbf{z}$, $\\Sigma = LL^\\top$."},
                     {"front": "When to use QR", "back": "Least squares / tall matrices / when stability matters most."},
                     {"front": "`inv(A) @ b`?", "back": "Avoid: use `solve` (factor + substitute)."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain why factoring $A = LU$ once saves time when you solve with many right-hand sides.",
                          "minChars": 80,
                          "modelAnswer": "Elimination is the expensive part, about $n^3$ operations, and it only depends on $A$. LU stores the result of that work in $L$ and $U$. For each new $\\mathbf{b}$ we only do a forward and a back substitution, about $n^2$ each, so 500 right-hand sides cost one factorisation plus 500 cheap solves instead of 500 full eliminations.",
                          "rubric": ["Elimination/factoring is the $n^3$ part and depends only on $A$", "Each new right-hand side needs only two triangular solves ($n^2$)", "Concludes the factorisation is reused across all right-hand sides"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Find the LU decomposition of $\\begin{bmatrix} 2 & 1 \\\\ 6 & 4 \\end{bmatrix}$.",
                 "solution": "Multiplier $\\ell_{21} = 6/2 = 3$; $R_2 - 3R_1 = (0, 1)$. So $L = \\begin{bmatrix} 1 & 0 \\\\ 3 & 1 \\end{bmatrix}$, $U = \\begin{bmatrix} 2 & 1 \\\\ 0 & 1 \\end{bmatrix}$."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "Why does Cholesky never need row swaps?",
                 "solution": "For a positive definite matrix every diagonal step $a_{jj} - \\sum_k \\ell_{jk}^2$ is guaranteed positive (it's a ratio of determinants of leading blocks, all positive), so no pivot is ever zero, and the method is stable without reordering."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "A Gaussian-process library crashes with \"matrix not positive definite\" because two training points are identical. What's happening, and what's the usual fix?",
                 "solution": "Identical points give identical rows/columns in the kernel matrix, so it's singular (only semidefinite), and Cholesky hits $\\sqrt{0}$ or a tiny negative from rounding. Adding a small jitter $\\epsilon I$ (e.g. $10^{-6}$) makes it strictly positive definite."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-matrix",
                     "question": "For $A = \\begin{bmatrix} 2 & 1 \\\\ 6 & 4 \\end{bmatrix}$, give $L$ in $A = LU$ ($L$ unit lower triangular).",
                     "rows": 2, "cols": 2, "answer": [[1, 0], [3, 1]],
                     "hint": "The multiplier is $6/2$."},
                    {"id": "pm-2", "type": "math-matrix",
                     "question": "For the same $A$, give $U$.",
                     "rows": 2, "cols": 2, "answer": [[2, 1], [0, 1]],
                     "hint": "Row 2 minus 3 × row 1."},
                    {"id": "pm-3", "type": "math-matrix",
                     "question": "Find the Cholesky factor $L$ of $\\begin{bmatrix} 4 & 2 \\\\ 2 & 5 \\end{bmatrix}$.",
                     "rows": 2, "cols": 2, "answer": [[2, 0], [1, 2]],
                     "hint": "$\\ell_{11} = \\sqrt4$, $\\ell_{21} = 2/\\ell_{11}$, $\\ell_{22} = \\sqrt{5 - \\ell_{21}^2}$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "$A = LU$ with $L$ unit lower triangular and $U$ having diagonal $3, -2, 5$ (no row swaps). What is $\\det A$?",
                     "answer": "-30", "hint": "$\\det L = 1$."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "In the Cholesky factor of $\\begin{bmatrix} 16 & 12 \\\\ 12 & 25 \\end{bmatrix}$, what is $\\ell_{22}$?",
                     "answer": "4", "hint": "$\\ell_{11} = 4$, $\\ell_{21} = 3$, then $\\sqrt{25 - 9}$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `forward_substitution(L, b)` that solves a lower-triangular system $L\\mathbf{y} = \\mathbf{b}$ from the top row down. Don't use `np.linalg.solve`.",
                     "initialCode": "import numpy as np\n\ndef forward_substitution(L, b):\n    # TODO: y[i] = (b[i] - sum of L[i, j] * y[j] for j < i) / L[i, i]\n    pass\n\nprint(forward_substitution([[1, 0, 0], [2, 1, 0], [1, 2, 1]], [4, 10, 9]))",
                     "solution": "import numpy as np\n\ndef forward_substitution(L, b):\n    L, b = np.asarray(L, dtype=float), np.asarray(b, dtype=float)\n    y = np.zeros(len(b))\n    for i in range(len(b)):\n        y[i] = (b[i] - L[i, :i] @ y[:i]) / L[i, i]\n    return y\n\nprint(forward_substitution([[1, 0, 0], [2, 1, 0], [1, 2, 1]], [4, 10, 9]))",
                     "expected": "[4. 2. 1.]",
                     "tests": "import numpy as np\nassert np.allclose(forward_substitution([[1, 0, 0], [2, 1, 0], [1, 2, 1]], [4, 10, 9]), [4, 2, 1])\nassert np.allclose(forward_substitution([[2, 0], [1, 4]], [2, 9]), [1, 2]), 'divide by the diagonal'\nL = np.tril(np.random.default_rng(0).normal(size=(6, 6))) + 3 * np.eye(6); b = np.arange(6.0)\nassert np.allclose(forward_substitution(L, b), np.linalg.solve(L, b))",
                     "hints": ["Loop `i` from 0 upwards.", "`L[i, :i] @ y[:i]` is the part you already know."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `cholesky2(A)` for a symmetric $2 \\times 2$ matrix, returning $L$ as a NumPy array, and raising `ValueError` if $A$ isn't positive definite (a square root of a number $\\leq 0$ would be needed).",
                     "initialCode": "import numpy as np\n\ndef cholesky2(A):\n    # TODO: l11, l21, l22 as in the lesson; ValueError if a diagonal step is <= 0\n    pass\n\nprint(cholesky2([[4, 2], [2, 5]]))",
                     "solution": "import numpy as np\n\ndef cholesky2(A):\n    (a, b), (_, d) = A\n    if a <= 0:\n        raise ValueError('not positive definite')\n    l11 = a ** 0.5\n    l21 = b / l11\n    rest = d - l21 ** 2\n    if rest <= 0:\n        raise ValueError('not positive definite')\n    return np.array([[l11, 0.0], [l21, rest ** 0.5]])\n\nprint(cholesky2([[4, 2], [2, 5]]))",
                     "expected": "[[2. 0.]\n [1. 2.]]",
                     "tests": "import numpy as np\nassert np.allclose(cholesky2([[4, 2], [2, 5]]), [[2, 0], [1, 2]])\nassert np.allclose(cholesky2([[9, 6], [6, 5]]), [[3, 0], [2, 1]])\nL = cholesky2([[16, 12], [12, 25]])\nassert np.allclose(L @ L.T, [[16, 12], [12, 25]])\nfor bad in ([[1, 2], [2, 1]], [[1, 1], [1, 1]], [[-1, 0], [0, 1]]):\n    try:\n        cholesky2(bad)\n        raise AssertionError('should raise ValueError for a matrix that is not positive definite')\n    except ValueError:\n        pass",
                     "hints": ["Check `a > 0` before taking `a ** 0.5`.", "The second diagonal step is `d - l21 ** 2`: it must be positive."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "What does $L$ in $A = LU$ contain?",
                     "options": ["The inverse of $A$", "The multipliers used during elimination", "The eigenvalues of $A$", "An orthonormal basis"], "correctAnswer": 1,
                     "explanation": "$L$ records how much of each row was subtracted; $U$ is the result."},
                    {"id": "pcon-2", "question": "Why is $\\mathbf{x} = \\boldsymbol{\\mu} + L\\mathbf{z}$ (with $\\Sigma = LL^\\top$, $\\mathbf{z}$ standard normal) a sample from $\\mathcal{N}(\\boldsymbol{\\mu}, \\Sigma)$?",
                     "options": ["Because $L$ is triangular", "Because $\\operatorname{Cov}(L\\mathbf{z}) = L\\operatorname{Cov}(\\mathbf{z})L^\\top = LL^\\top = \\Sigma$", "Because $\\mathbf{z}$ has mean $\\boldsymbol{\\mu}$", "It isn't"], "correctAnswer": 1,
                     "explanation": "Linear maps of Gaussians are Gaussian, with covariance transformed as $L\\,\\Sigma_z\\,L^\\top$."},
                    {"id": "pcon-3", "question": "Which decomposition would you choose for a least-squares problem with a tall $1000 \\times 20$ matrix?",
                     "options": ["LU", "Cholesky of $A$", "QR", "None: invert $A$"], "correctAnswer": 2,
                     "explanation": "LU and Cholesky need square matrices; QR handles tall ones and is numerically safe."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which matrices have a Cholesky decomposition? (Select all.)",
             "options": ["$\\begin{bmatrix} 4 & 2 \\\\ 2 & 5 \\end{bmatrix}$", "$\\begin{bmatrix} 1 & 2 \\\\ 2 & 1 \\end{bmatrix}$", "$\\begin{bmatrix} 1 & 0 \\\\ 0 & 1 \\end{bmatrix}$", "$\\begin{bmatrix} 2 & -1 \\\\ -1 & 2 \\end{bmatrix}$", "$\\begin{bmatrix} 0 & 0 \\\\ 0 & 1 \\end{bmatrix}$"],
             "correctAnswer": [0, 2, 3],
             "explanation": "Exactly the symmetric positive definite ones; the last is only semidefinite."},
            {"id": "q2", "type": "matrix", "dimension": "Numerical", "rows": 2, "cols": 2,
             "question": "Give $L$ in the LU decomposition of $\\begin{bmatrix} 2 & 1 \\\\ 4 & 5 \\end{bmatrix}$.",
             "correctAnswer": [[1, 0], [2, 1]],
             "explanation": "Multiplier $4/2 = 2$; $U = \\begin{bmatrix} 2 & 1 \\\\ 0 & 3 \\end{bmatrix}$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "Every invertible matrix can be written as $A = LU$ without any row swaps.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: $\\begin{bmatrix} 0 & 1 \\\\ 1 & 0 \\end{bmatrix}$ needs a swap. With swaps, $PA = LU$ always works."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "Elimination with one row swap ends with $U$ having diagonal $2, -3, 0.5$. What is $\\det A$?",
             "correctAnswer": "3",
             "explanation": "$2 \\cdot (-3) \\cdot 0.5 = -3$, and one swap flips the sign: $3$."},
            {"id": "q5", "type": "mcq", "dimension": "Theory",
             "question": "Which decomposition is the usual choice for a least-squares fit with a tall data matrix?",
             "options": ["LU", "Cholesky of $A$", "QR", "Eigendecomposition"], "correctAnswer": 2,
             "explanation": "QR works for tall matrices and avoids squaring the conditioning like the normal equations do."},
            {"id": "q6", "type": "matrix", "dimension": "Numerical", "rows": 2, "cols": 2,
             "question": "Find the Cholesky factor of $\\begin{bmatrix} 9 & 6 \\\\ 6 & 5 \\end{bmatrix}$.",
             "correctAnswer": [[3, 0], [2, 1]],
             "explanation": "$\\ell_{11} = 3$, $\\ell_{21} = 2$, $\\ell_{22} = \\sqrt{5 - 4} = 1$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "A Gaussian-process fit crashes. The training data contains the same input twice. What's the cause and the standard fix?",
             "code": "import numpy as np\nX = np.array([[0.0], [1.0], [1.0], [2.0]])          # x = 1.0 appears twice\nK = np.exp(-0.5 * (X - X.T) ** 2)                  # kernel matrix\nL = np.linalg.cholesky(K)   # LinAlgError: Matrix is not positive definite",
             "options": ["Duplicate inputs make two rows of K identical, so K is singular (only semidefinite); add a small jitter: `np.linalg.cholesky(K + 1e-6 * np.eye(len(K)))`", "The kernel formula is wrong", "Cholesky only works on 2 × 2 matrices", "Use `np.linalg.inv(K)` instead"], "correctAnswer": 0,
             "explanation": "Identical rows mean $\\det K = 0$. A tiny diagonal jitter (often interpreted as observation noise) restores positive definiteness."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "A simulation draws tea and snack sales as $\\mathbf{x} = \\boldsymbol{\\mu} + L\\mathbf{z}$ with $L = \\begin{bmatrix} 4 & 0 \\\\ 3 & 4 \\end{bmatrix}$. Why do simulated tea and snack sales go up and down together?",
             "options": ["Both depend on the same random number $z_1$ (tea $= 50 + 4z_1$, snacks $= 30 + 3z_1 + 4z_2$)", "Because $\\boldsymbol{\\mu}$ is positive", "Because $L$ is triangular", "They don't"], "correctAnswer": 0,
             "explanation": "The off-diagonal 3 mixes $z_1$ into snacks, creating covariance $4 \\cdot 3 = 12$."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for solving $A\\mathbf{x} = \\mathbf{b}$ with LU.",
             "items": ["Back-substitute $U\\mathbf{x} = \\mathbf{y}$", "Factor $PA = LU$ (elimination, saving multipliers)", "Forward-substitute $L\\mathbf{y} = P\\mathbf{b}$", "Reuse $L, U, P$ for the next right-hand side"],
             "correctAnswer": [1, 2, 0, 3],
             "explanation": "Factor once, forward, back, and reuse."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"When would you use LU, Cholesky or QR?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["LU (with pivoting) for general square systems, especially many right-hand sides; Cholesky for symmetric positive definite matrices (half the cost)",
                               "QR for least squares / tall matrices / numerical stability",
                               "A practical detail: factor once and reuse, never invert explicitly, Cholesky as a PD test or Gaussian sampling/log-det"],
             "explanation": "Which decomposition for which matrix, and why."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Build the three workhorses.** You'll write LU and Cholesky yourself (the triangular solvers are given), use Cholesky to simulate realistic, correlated sales for Meena's stall, and check that all three decompositions solve the same system.\n\n1. `lu(A)` (no pivoting, `ValueError` on a zero pivot) and `lu_solve(L, U, b)`.\n2. `cholesky(A)` (column by column, `ValueError` if not symmetric positive definite), `sample_gaussian(mu, Sigma, n, rng)` and `log_det_spd(A)`.\n3. `solve_three_ways(A, b)`: LU, Cholesky (or `None` if $A$ isn't SPD) and QR, which must all agree.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "LU", "description": "Factor once, solve for many right-hand sides.", "tests": M1_TESTS},
                {"id": "m2", "title": "Cholesky and sampling", "description": "Factor positive definite matrices, sample correlated data, and compute log-determinants safely.", "tests": M2_TESTS},
                {"id": "m3", "title": "Three ways, one answer", "description": "LU, Cholesky and QR agree, and the log-determinant scales to 200 × 200.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(chapter, f, indent=2, ensure_ascii=False)
    f.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
