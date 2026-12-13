"""
Generates A3.1 "Determinant and Trace" (MML ch. 4.1, written in our own words).

Run from the repo root:
    python3 scripts/content/matrix-decompositions/a3_1_determinant_trace.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import os
from fractions import Fraction as F

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "matrix-decompositions", "chapters", "01-determinant-and-trace.json")

PURPLE, DARK, ORANGE, BLUE = "#7B287D", "#330C2F", "#E07A5F", "#3D8BFD"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def det(M):
    return round(float(np.linalg.det(np.asarray(M, float))), 9)


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
A2 = [[3, 1], [1, 2]]
assert det(A2) == 5 and np.trace(A2) == 5
assert det([[4, 6], [2, 3]]) == 0 and det([[2, 4], [1, 2]]) == 0
assert det([[1, 1], [0, 1]]) == 1 and det([[1, 0], [0, -1]]) == -1 and det([[0, -1], [1, 0]]) == 1
A3 = [[2, 0, 1], [1, 3, 2], [1, 1, 2]]
assert det(A3) == 6
# cofactor along the first row: 2*(3*2-2*1) - 0 + 1*(1*1-3*1) = 8 - 2 = 6
assert 2 * (3 * 2 - 2 * 1) - 0 + 1 * (1 * 1 - 3 * 1) == 6
# elimination: pivots 2, 3, 1
M = [[F(x) for x in r] for r in A3]
M[1] = [a - F(1, 2) * b for a, b in zip(M[1], M[0])]
M[2] = [a - F(1, 2) * b for a, b in zip(M[2], M[0])]
assert M[1] == [0, 3, F(3, 2)] and M[2] == [0, 1, F(3, 2)]
M[2] = [a - F(1, 3) * b for a, b in zip(M[2], M[1])]
assert M[2] == [0, 0, 1]
# quick-check multi: invertible?
QC = [[[1, 2], [3, 4]], [[2, 4], [1, 2]], [[0, 1], [1, 0]], [[3, 0], [0, 0]], [[1, 2, 3], [4, 5, 6], [7, 8, 9]], [[1, 0, 0], [0, 2, 0], [5, 7, 3]]]
assert [abs(det(m)) > 1e-9 for m in QC] == [True, False, True, False, False, True]
# properties
rng = np.random.default_rng(0)
A, B = rng.normal(size=(3, 3)), rng.normal(size=(3, 3))
assert np.isclose(np.linalg.det(A @ B), np.linalg.det(A) * np.linalg.det(B))
assert np.isclose(np.linalg.det(A.T), np.linalg.det(A)) and np.isclose(np.linalg.det(np.linalg.inv(A)), 1 / np.linalg.det(A))
assert np.isclose(np.linalg.det(2 * A), 8 * np.linalg.det(A))
assert np.isclose(np.trace(A @ B), np.trace(B @ A)) and not np.allclose(A @ B, B @ A)
assert det(2 * np.eye(2)) == 4                                                    # pitfall: det(I + I) = 4, not 2
assert np.isclose(np.linalg.det(0.1 * np.eye(10)), 1e-10) and np.isclose(np.linalg.cond(0.1 * np.eye(10)), 1)
# eigen preview: tr = sum, det = product
w = np.linalg.eigvals(np.array(A2, float))
assert np.isclose(w.sum(), 5) and np.isclose(w.prod(), 5)
# tr(AB) = tr(BA) concrete
Pm, Qm = np.array([[1, 2], [0, 1]]), np.array([[0, 1], [1, 0]])
assert np.trace(Pm @ Qm) == np.trace(Qm @ Pm) == 2 and not np.array_equal(Pm @ Qm, Qm @ Pm)
# Practice / quiz
assert det([[5, 2], [3, 4]]) == 14 and det([[1, 2, 0], [0, 3, 4], [0, 0, 5]]) == 15
assert 2 ** 3 * 4 == 32 and np.trace([[2, 7, 1], [0, -3, 4], [5, 5, 6]]) == 5 and det([[1, 2], [3, 6]]) == 0
assert det([[2, -1], [4, 3]]) == 10
assert abs(det([[4, 1], [1, 3]])) / 2 == 5.5                                       # triangle (0,0),(4,1),(1,3)
assert np.isclose(np.linalg.det(np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9.0]])), 0, atol=1e-12)
Q7 = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]])
assert np.linalg.det(Q7) != 0 and abs(np.linalg.det(Q7)) < 1e-12 and np.linalg.matrix_rank(Q7) == 2   # q7: floating point

# Code trace
TRACE_CODE = """a, b = 3, 1
c, d = 1, 2
det = a*d - b*c
trace = a + d"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": dict(ns)})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[2]["vars"]["det"] == 5 and TRACE[3]["vars"]["trace"] == 5
TRACE[0]["note"] = "Matrix [[3, 1], [1, 2]], read row by row."
TRACE[2]["note"] = "Main diagonal product minus the other diagonal: 6 − 1 = 5. The unit square's area becomes 5."
TRACE[3]["note"] = "Trace: just add the diagonal. Here it happens to equal the determinant too."

CODE_DET = """import numpy as np

A = np.array([[2.0, 0, 1], [1, 3, 2], [1, 1, 2]])

def det_by_elimination(M):
    U = M.astype(float).copy()
    n, sign = len(U), 1.0
    for k in range(n):
        p = k + np.argmax(np.abs(U[k:, k]))      # partial pivoting
        if U[p, k] == 0:
            return 0.0
        if p != k:
            U[[k, p]] = U[[p, k]]; sign = -sign   # a swap flips the sign
        for i in range(k + 1, n):
            U[i] -= U[i, k] / U[k, k] * U[k]      # adding multiples: det unchanged
    return sign * np.prod(np.diag(U))            # triangular: product of the diagonal

print('elimination:', round(det_by_elimination(A), 10))
print('numpy:      ', round(np.linalg.det(A), 10))
big = np.random.default_rng(1).normal(size=(300, 300))
sign, logdet = np.linalg.slogdet(big)
print('300 x 300: sign', int(sign), ', log|det| =', round(logdet, 2), '(det itself would be astronomically large)')"""

CODE_PROPS = """import numpy as np
rng = np.random.default_rng(0)
A, B = rng.normal(size=(3, 3)), rng.normal(size=(3, 3))
d = np.linalg.det

print('det(AB) = det(A) det(B):', np.isclose(d(A @ B), d(A) * d(B)))
print('det(A^T) = det(A):      ', np.isclose(d(A.T), d(A)))
print('det(2A) = 8 det(A):     ', np.isclose(d(2 * A), 8 * d(A)))
print('det(A+B) = det A + det B?', np.isclose(d(A + B), d(A) + d(B)))
print('tr(AB) = tr(BA):        ', np.isclose(np.trace(A @ B), np.trace(B @ A)))
print('but AB = BA?            ', np.allclose(A @ B, B @ A))"""

OUT_DET, OUT_PROPS = run(CODE_DET), run(CODE_PROPS)
assert "elimination: 6.0" in OUT_DET and "numpy:       6.0" in OUT_DET
assert "det(A+B) = det A + det B? False" in OUT_PROPS and "but AB = BA?             False" in OUT_PROPS

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np

def minor(A, i, j):
    # Given: A with row i and column j removed
    A = np.asarray(A, dtype=float)
    return np.delete(np.delete(A, i, axis=0), j, axis=1)

def det_cofactor(A):
    # TODO: Laplace expansion along the first row, recursively; 1 x 1 is the base case
    pass

def det_elimination(A):
    # TODO: Gaussian elimination with partial pivoting; each row swap flips the sign;
    # the determinant is sign * product of the pivots (0 if a column has no pivot)
    pass

def is_invertible(A, tol=1e-12):
    # TODO: eliminate; invertible if every pivot is larger than tol * (largest |entry| of A)
    # (do NOT test det(A) == 0: determinants of fine matrices can be tiny)
    pass

def orientation(p, q, r):
    # TODO: +1 if p -> q -> r turns anticlockwise, -1 if clockwise, 0 if collinear
    # (the sign of det [[q - p], [r - p]])
    pass

def triangle_area(p, q, r):
    # TODO: half the absolute determinant
    pass

print(det_cofactor([[2, 0, 1], [1, 3, 2], [1, 1, 2]]))
'''

M1_TESTS = """import numpy as np
assert np.isclose(det_cofactor([[7]]), 7)
assert np.isclose(det_cofactor([[3, 1], [1, 2]]), 5)
assert np.isclose(det_cofactor([[2, 0, 1], [1, 3, 2], [1, 1, 2]]), 6)
assert np.isclose(det_cofactor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), 0, atol=1e-9)
R = np.random.default_rng(5).normal(size=(5, 5))
assert np.isclose(det_cofactor(R), np.linalg.det(R)), 'matches NumPy on a random 5 x 5'"""

M2_TESTS = """import numpy as np
assert np.isclose(det_elimination([[0, 1], [1, 0]]), -1), 'needs a row swap, which flips the sign'
assert np.isclose(det_elimination([[2, 0, 1], [1, 3, 2], [1, 1, 2]]), 6)
assert np.isclose(det_elimination([[1, 2], [2, 4]]), 0)
R = np.random.default_rng(6).normal(size=(60, 60))
assert np.isclose(det_elimination(R), np.linalg.det(R), rtol=1e-6), 'elimination handles 60 x 60 (cofactor expansion never could)'
assert is_invertible(np.eye(3)) is True
assert is_invertible([[1, 2], [2, 4]]) is False
assert is_invertible([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]) is False, 'det comes out tiny (not exactly 0) here, but the rows are dependent'
assert is_invertible(0.1 * np.eye(10)) is True, 'det = 1e-10, but this matrix is perfectly invertible'"""

M3_TESTS = """import numpy as np
assert orientation((0, 0), (1, 0), (0, 1)) == 1, 'anticlockwise'
assert orientation((0, 0), (0, 1), (1, 0)) == -1, 'clockwise'
assert orientation((0, 0), (1, 1), (3, 3)) == 0, 'collinear'
assert np.isclose(triangle_area((0, 0), (4, 1), (1, 3)), 5.5)
assert np.isclose(triangle_area((1, 1), (5, 2), (2, 4)), 5.5), 'shifting the triangle does not change its area'
assert np.isclose(triangle_area((0, 0), (2, 2), (4, 4)), 0)"""

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "md-determinant-trace",
    "slug": "01-determinant-and-trace",
    "title": "Determinant and Trace",
    "glossary": [
        {"term": "determinant", "definition": "A number $\\det(A)$ for a square matrix: the factor by which $A$ scales areas (2D) or volumes, with a minus sign if it flips orientation. $\\det(A) = 0$ exactly when $A$ is not invertible.", "latex": "\\det(A)"},
        {"term": "cofactor expansion", "definition": "Laplace expansion: $\\det(A) = \\sum_j (-1)^{i+j} a_{ij}\\det(A_{ij})$ along a row $i$, where $A_{ij}$ is $A$ without row $i$ and column $j$ (a minor)."},
        {"term": "minor", "definition": "The smaller matrix $A_{ij}$ left after deleting row $i$ and column $j$ of $A$, or its determinant."},
        {"term": "triangular matrix", "definition": "A square matrix with only zeros below (upper triangular) or above (lower triangular) the main diagonal. Its determinant is the product of the diagonal entries."},
        {"term": "trace", "definition": "The sum of the diagonal entries: $\\operatorname{tr}(A) = \\sum_i a_{ii}$. It equals the sum of the eigenvalues, and $\\operatorname{tr}(AB) = \\operatorname{tr}(BA)$.", "latex": "\\operatorname{tr}(A)"},
        {"term": "singular matrix", "definition": "A square matrix that is not invertible: $\\det = 0$, rank below $n$, dependent columns."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "How Much Bigger Did the Delivery Zone Get?",
                 "content": "Meena marks her delivery zone on a city map, and a printing shop runs the map through a linear transformation to fit a flyer: it stretches, slants and maybe flips the picture. Whatever the shape of her zone (a square, a triangle, a blob), its area changes by **the same factor**, set entirely by the matrix. If the shop's matrix squashes the map flat onto a line, every zone gets area zero, and there's no way to recover the original map.\n\nThat one number (the area factor, with a sign for flipping) is the **determinant**. It's the first and simplest summary of what a matrix does, and this module, Matrix Decompositions, starts with it."},
                {"id": "u-def2", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Determinant of a 2 × 2 matrix)",
                          "body": "$$\\det\\begin{bmatrix} a & b \\\\ c & d \\end{bmatrix} = ad - bc.$$\n\nGeometrically, the columns $(a, c)$ and $(b, d)$ are where $A$ sends $\\mathbf{e}_1$ and $\\mathbf{e}_2$, so the unit square becomes the parallelogram they span, and $|\\det A|$ is its **area**. The sign says whether orientation is kept ($+$) or flipped ($-$, a reflection is involved, as in A2.6). Any other shape's area is multiplied by the same $|\\det A|$."}},
                {"id": "u-we2", "type": "worked-example", "title": "Reading the determinant off the picture",
                 "data": [
                     {"label": "Stretch and slant", "content": "$\\det\\begin{bmatrix} 3 & 1 \\\\ 1 & 2 \\end{bmatrix} = 6 - 1 = 5$: the unit square becomes a parallelogram of area 5."},
                     {"label": "Shear", "content": "$\\det\\begin{bmatrix} 1 & 1 \\\\ 0 & 1 \\end{bmatrix} = 1$: the square slants, but its area stays 1."},
                     {"label": "Squash", "content": "$\\det\\begin{bmatrix} 2 & 4 \\\\ 1 & 2 \\end{bmatrix} = 4 - 4 = 0$: the second column is twice the first, so the square collapses onto a line."},
                     {"label": "Mirror", "content": "$\\det\\begin{bmatrix} 1 & 0 \\\\ 0 & -1 \\end{bmatrix} = -1$: area kept, orientation flipped."}],
                 "meta": {"insight": "Determinant 0 means the columns are dependent: the map loses a dimension, so it can't be undone."}},
                {"id": "u-viz", "type": "visualizer", "title": "Watch the unit square's area: that's |det A|",
                 "data": {"lens": "matrix-transform", "visualizerData": {
                     "matrix": A2, "editable": True, "animate": True,
                     "show": ["grid", "basis", "unit-square", "determinant"],
                     "presets": [
                         {"label": "Area × 5", "matrix": A2},
                         {"label": "Shear (det 1)", "matrix": [[1, 1], [0, 1]]},
                         {"label": "Squash (det 0)", "matrix": [[2, 4], [1, 2]]},
                         {"label": "Mirror (det −1)", "matrix": [[1, 0], [0, -1]]},
                         {"label": "Rotate (det 1)", "matrix": [[0, -1], [1, 0]]}]}}},
                {"id": "u-qc-2x2", "type": "quick-check",
                 "data": {"question": "Compute $\\det\\begin{bmatrix} 4 & 6 \\\\ 2 & 3 \\end{bmatrix}$.",
                          "format": "numeric", "answer": "0",
                          "explanation": "$12 - 12 = 0$. The first column is twice the second, so it's a **[[singular matrix]]**."}},
                {"id": "u-cofactor", "type": "callout",
                 "data": {"variant": "definition", "label": "Bigger matrices: cofactor expansion",
                          "body": "For $n \\times n$ matrices, expand along any row $i$ (or column):\n\n$$\\det(A) = \\sum_{j=1}^{n} (-1)^{i+j}\\, a_{ij}\\, \\det(A_{ij}),$$\n\nwhere the **[[minor]]** $A_{ij}$ is $A$ with row $i$ and column $j$ deleted. The signs follow a checkerboard $\\begin{bmatrix} + & - & + \\\\ - & + & - \\\\ + & - & + \\end{bmatrix}$. This is **[[cofactor expansion]]**: an $n \\times n$ determinant becomes $n$ smaller ones. In 3D, $|\\det A|$ is the volume of the box (parallelepiped) spanned by the columns."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: a 3 × 3 determinant",
                 "data": {"steps": [
                     {"content": "Expand $A = \\begin{bmatrix} 2 & 0 & 1 \\\\ 1 & 3 & 2 \\\\ 1 & 1 & 2 \\end{bmatrix}$ along the first row."},
                     {"content": "Term 1: $+2 \\cdot \\det\\begin{bmatrix} 3 & 2 \\\\ 1 & 2 \\end{bmatrix} = 2 \\cdot (6 - 2) = 8$. Term 2: $-0 \\cdot (\\dots) = 0$ (zeros save work)."},
                     {"content": "Term 3: $+1 \\cdot \\det\\begin{bmatrix} 1 & 3 \\\\ 1 & 1 \\end{bmatrix} = 1 - 3 = -2$."},
                     {"blank": True, "prompt": "So $\\det(A) = 8 + 0 - 2 = \\;?$", "format": "numeric", "answer": "6"}],
                     "explanation": "$8 - 2 = 6$. Expanding along a row or column with zeros makes life easier."}},
                {"id": "u-elim", "type": "callout",
                 "data": {"variant": "key-idea", "label": "How computers actually do it: elimination",
                          "body": "Cofactor expansion needs about $n!$ multiplications: hopeless beyond $n \\approx 10$. Instead, row-reduce to a **[[triangular matrix]]** (A1.3), whose determinant is just the product of its diagonal, keeping track of what each row operation does:\n\n- adding a multiple of one row to another: **no change**;\n- swapping two rows: **sign flips**;\n- multiplying a row by $\\lambda$: determinant multiplied by $\\lambda$.\n\nSo $\\det(A) = \\pm$ (product of the pivots), at about $n^3/3$ operations. That's what `np.linalg.det` does."}},
                {"id": "u-props", "type": "callout",
                 "data": {"variant": "theorem", "label": "Theorem (Properties of the determinant)",
                          "body": "For $n \\times n$ matrices $A, B$ and a number $\\lambda$:\n\n1. $\\det(AB) = \\det(A)\\det(B)$: area factors multiply when maps are combined.\n2. $\\det(A^\\top) = \\det(A)$.\n3. $\\det(A^{-1}) = 1/\\det(A)$.\n4. $\\det(\\lambda A) = \\lambda^n\\det(A)$: every one of the $n$ directions is scaled.\n5. Similar matrices ($\\tilde A = S^{-1}AS$, A1.7) have the same determinant: it belongs to the map, not the basis.",
                          "proof": "Property 1 is the geometric heart: applying $B$ scales volumes by $|\\det B|$, then $A$ scales them by $|\\det A|$ (signs multiply the same way). Then 3 follows from $\\det(A)\\det(A^{-1}) = \\det(I) = 1$, and 5 from $\\det(S^{-1})\\det(A)\\det(S) = \\det(A)$. Property 4: $\\lambda A = (\\lambda I)A$ and $\\det(\\lambda I) = \\lambda^n$."}},
                {"id": "u-invert", "type": "callout",
                 "data": {"variant": "theorem", "label": "Theorem (The invertibility test)",
                          "body": "For a square matrix $A \\in \\mathbb{R}^{n \\times n}$, these are all equivalent:\n\n$$\\det(A) \\neq 0 \\iff A \\text{ invertible} \\iff \\operatorname{rk}(A) = n \\iff \\text{columns independent} \\iff A\\mathbf{x} = \\mathbf{0} \\text{ only for } \\mathbf{x} = \\mathbf{0}.$$\n\nEverything from A1.3–A1.6 connects here: a nonzero volume means no direction got crushed."}},
                {"id": "u-qc-inv", "type": "quick-check",
                 "data": {"question": "Which matrices are invertible? Select all that apply.",
                          "format": "multi",
                          "options": ["$\\begin{bmatrix} 1 & 2 \\\\ 3 & 4 \\end{bmatrix}$", "$\\begin{bmatrix} 2 & 4 \\\\ 1 & 2 \\end{bmatrix}$", "$\\begin{bmatrix} 0 & 1 \\\\ 1 & 0 \\end{bmatrix}$", "$\\begin{bmatrix} 3 & 0 \\\\ 0 & 0 \\end{bmatrix}$", "$\\begin{bmatrix} 1 & 2 & 3 \\\\ 4 & 5 & 6 \\\\ 7 & 8 & 9 \\end{bmatrix}$", "$\\begin{bmatrix} 1 & 0 & 0 \\\\ 0 & 2 & 0 \\\\ 5 & 7 & 3 \\end{bmatrix}$"],
                          "answer": [0, 2, 5],
                          "explanation": "Determinants: $-2$, $0$, $-1$, $0$, $0$ (row 3 = 2·row 2 − row 1), and $1 \\cdot 2 \\cdot 3 = 6$ (lower triangular)."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "$A$ is $3 \\times 3$ with $\\det(A) = 5$. What is $\\det(2A)$?",
                 "data": {"options": ["10", "25", "40"],
                          "answer": "40.",
                          "explanation": "Doubling a 3D box in all three directions multiplies its volume by $2^3 = 8$: $\\det(2A) = 8 \\cdot 5 = 40$."}},
                {"id": "u-trace", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Trace)",
                          "body": "The **[[trace]]** of a square matrix is the sum of its diagonal: $\\operatorname{tr}(A) = a_{11} + a_{22} + \\dots + a_{nn}$. It is linear, $\\operatorname{tr}(A + B) = \\operatorname{tr}(A) + \\operatorname{tr}(B)$, and **cyclic**: $\\operatorname{tr}(AB) = \\operatorname{tr}(BA)$, even though $AB \\neq BA$ in general. So similar matrices also share their trace.\n\nExample: $P = \\begin{bmatrix} 1 & 2 \\\\ 0 & 1 \\end{bmatrix}$, $Q = \\begin{bmatrix} 0 & 1 \\\\ 1 & 0 \\end{bmatrix}$ have $PQ \\neq QP$, but both products have trace 2."}},
                {"id": "u-preview", "type": "text",
                 "content": "**Determinant and trace are two faces of the same thing.** For $A = \\begin{bmatrix} 3 & 1 \\\\ 1 & 2 \\end{bmatrix}$: $\\det = 5$, $\\operatorname{tr} = 5$. In the next chapter you'll meet eigenvalues, the stretch factors along special directions, and see that\n\n$$\\det(A) = \\lambda_1\\lambda_2\\cdots\\lambda_n, \\qquad \\operatorname{tr}(A) = \\lambda_1 + \\lambda_2 + \\dots + \\lambda_n.$$\n\nThe determinant is the total volume change (stretches multiplied); the trace is the total stretch added up."},
                {"id": "u-compare", "type": "comparison",
                 "data": {"headers": ["", "Determinant", "Trace"],
                          "items": [
                              ["Formula", "$ad - bc$ (2D); cofactors or elimination", "sum of the diagonal"],
                              ["Meaning", "volume scale factor (signed)", "sum of the stretch factors (eigenvalues)"],
                              ["Of a product", "$\\det(AB) = \\det A\\det B$", "$\\operatorname{tr}(AB) = \\operatorname{tr}(BA)$"],
                              ["Of a sum", "no simple rule", "$\\operatorname{tr}(A + B) = \\operatorname{tr}A + \\operatorname{tr}B$"],
                              ["Zero means", "singular (not invertible)", "nothing special"]]}},
                {"id": "u-pitfall", "type": "pitfall",
                 "meta": {"misconception": "$\\det(A + B) = \\det(A) + \\det(B)$, and $\\det(2A) = 2\\det(A)$.",
                          "correction": "Neither holds. Even $A = B = I_2$ breaks the first: $\\det(2I) = 4$, not $1 + 1 = 2$. The determinant is **multiplicative** ($\\det AB = \\det A\\det B$), not additive, and scaling an $n \\times n$ matrix by $\\lambda$ multiplies it by $\\lambda^n$."}},
                {"id": "u-counter", "type": "counterexample", "title": "A tiny determinant doesn't mean \"nearly singular\"",
                 "content": "$A = 0.1\\,I_{10}$ (the $10 \\times 10$ identity times 0.1) has $\\det A = 0.1^{10} = 10^{-10}$. Yet it's as easy to invert as a matrix gets: $A^{-1} = 10\\,I$, and solving with it loses no accuracy.",
                 "meta": {"misconception": "If $\\det(A)$ is very close to 0, the matrix is almost singular.",
                          "correction": "The determinant's size depends on scale and dimension. To measure how close to singular a matrix is, compare its largest and smallest stretches: the **condition number**, coming in A3.5. In code, never test `det(A) == 0`; use rank or pivots with a tolerance."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Where the formula really comes from, and log-determinants",
                 "content": "The determinant is the **only** function of the columns that is linear in each column, changes sign when two columns swap, and gives 1 for $I$. Writing that out gives the Leibniz formula, a sum over all $n!$ permutations, from which cofactor expansion follows.\n\nIn practice, determinants of large matrices overflow or underflow floating point (a $300 \\times 300$ random matrix has a determinant around $10^{300}$). So libraries compute $\\log|\\det A|$ = sum of the logs of the pivots: `np.linalg.slogdet`. Gaussian likelihoods and normalising flows only ever need the log-determinant.",
                 "data": {"level": "optional"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "The density of a multivariate Gaussian contains $\\det(\\Sigma)^{-1/2}$: the determinant of the covariance measures how spread out (how much volume) the distribution occupies, and $\\det(\\Sigma) = 0$ signals perfectly redundant features. **Normalising flows**, a family of generative models, transform simple noise into images through invertible layers and track how probability density changes with $\\log|\\det J|$ of each layer's Jacobian (A4.5); they're designed so that determinant is cheap (triangular!). The **trace** appears as total variance ($\\operatorname{tr}\\Sigma$ = sum of the feature variances), in the squared Frobenius norm $\\lVert W\\rVert_F^2 = \\operatorname{tr}(W^\\top W)$ used for weight decay, and in tricks that estimate traces of huge matrices from random vectors."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "2 × 2: $\\det = ad - bc$, the signed area of the parallelogram spanned by the columns; $|\\det A|$ scales every area.",
                     "Larger: cofactor expansion by hand; elimination in practice ($\\pm$ product of pivots).",
                     "$\\det(AB) = \\det A\\det B$, $\\det A^\\top = \\det A$, $\\det A^{-1} = 1/\\det A$, $\\det(\\lambda A) = \\lambda^n\\det A$. Not additive.",
                     "$\\det A \\neq 0$ ⟺ invertible ⟺ full rank ⟺ independent columns.",
                     "Trace = sum of the diagonal; linear and cyclic ($\\operatorname{tr}AB = \\operatorname{tr}BA$).",
                     "Preview: $\\det$ = product of eigenvalues, $\\operatorname{tr}$ = sum.",
                     "A small determinant isn't \"almost singular\"; use rank or the condition number."],
                     "formulas": ["\\det\\begin{bmatrix} a & b \\\\ c & d \\end{bmatrix} = ad - bc",
                                  "\\det(AB) = \\det(A)\\det(B)",
                                  "\\operatorname{tr}(AB) = \\operatorname{tr}(BA)"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-we-elim", "type": "worked-example", "title": "The same 3 × 3 determinant by elimination",
                 "data": [
                     {"label": "Start", "content": "$A = \\begin{bmatrix} 2 & 0 & 1 \\\\ 1 & 3 & 2 \\\\ 1 & 1 & 2 \\end{bmatrix}$."},
                     {"label": "Clear column 1", "content": "$R_2 \\leftarrow R_2 - \\tfrac12 R_1$ and $R_3 \\leftarrow R_3 - \\tfrac12 R_1$: rows become $(0, 3, \\tfrac32)$ and $(0, 1, \\tfrac32)$. Determinant unchanged."},
                     {"label": "Clear column 2", "content": "$R_3 \\leftarrow R_3 - \\tfrac13 R_2$: row 3 becomes $(0, 0, 1)$. Still unchanged."},
                     {"label": "Multiply the pivots", "content": "The matrix is now upper triangular with diagonal $2, 3, 1$, and no swaps were made: $\\det A = 2 \\cdot 3 \\cdot 1 = 6$ ✓, matching the cofactor expansion."}],
                 "meta": {"insight": "This is the same elimination you did in A1.3, with one extra line of bookkeeping."}},
                {"id": "r-code-det", "type": "runnable-code", "title": "Determinant by elimination, and log-determinants",
                 "data": {"code": CODE_DET, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_DET}},
                {"id": "r-trace-block", "type": "code-trace", "title": "A 2 × 2 determinant and trace",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 2, "variable": "det", "answer": "5"}]}},
                {"id": "r-code-props", "type": "runnable-code", "title": "Which rules hold?",
                 "data": {"code": CODE_PROPS, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_PROPS}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["$A$ is a $3 \\times 3$ matrix with $\\det(A) = 4$.",
                                    "$\\det(A^\\top) = \\det(A) = 4$.",
                                    "$\\det(3A) = 3\\det(A) = 12$.",
                                    "$\\det(A^{-1}) = 1/\\det(A) = 0.25$."],
                          "errorLine": 2,
                          "explanation": "Scaling a $3 \\times 3$ matrix by 3 scales all three directions: $\\det(3A) = 3^3 \\cdot 4 = 108$."}},
                {"id": "r-matching", "type": "matching", "title": "Match the matrix to its determinant",
                 "data": {"left": ["$\\begin{bmatrix} 3 & 1 \\\\ 1 & 2 \\end{bmatrix}$", "$\\begin{bmatrix} 1 & 1 \\\\ 0 & 1 \\end{bmatrix}$", "$\\begin{bmatrix} 2 & 4 \\\\ 1 & 2 \\end{bmatrix}$", "$\\begin{bmatrix} 1 & 0 \\\\ 0 & -1 \\end{bmatrix}$", "$\\begin{bmatrix} 2 & 0 & 0 \\\\ 5 & 3 & 0 \\\\ 9 & 9 & 4 \\end{bmatrix}$"],
                          "right": ["5", "1 (shear: area kept)", "0 (squashed)", "−1 (mirror)", "24 (triangular: 2 · 3 · 4)"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "$ad - bc$ for the 2 × 2s; product of the diagonal for the triangular one."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "$\\det\\begin{bmatrix} a & b \\\\ c & d \\end{bmatrix}$", "back": "$ad - bc$."},
                     {"front": "Geometric meaning of $\\det$", "back": "Signed area/volume scale factor."},
                     {"front": "$\\det$ of a triangular matrix", "back": "Product of the diagonal."},
                     {"front": "Row swap / add a multiple / scale a row by $\\lambda$", "back": "Sign flips / no change / multiplied by $\\lambda$."},
                     {"front": "$\\det(\\lambda A)$ for $n \\times n$", "back": "$\\lambda^n\\det A$."},
                     {"front": "$\\det A = 0$ means…", "back": "Singular: dependent columns, rank $< n$, not invertible."},
                     {"front": "Trace rules", "back": "Linear; $\\operatorname{tr}(AB) = \\operatorname{tr}(BA)$; equals the sum of the eigenvalues."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain why a matrix with determinant 0 cannot be inverted.",
                          "minChars": 80,
                          "modelAnswer": "A determinant of 0 means the map squashes the unit square (or cube) to zero area or volume: it collapses space onto a lower-dimensional set. Then different inputs land on the same output (some nonzero $\\mathbf{x}$ goes to $\\mathbf{0}$), so there's no way to tell which input you came from. Algebraically, $\\det(A)\\det(A^{-1}) = 1$ would be impossible.",
                          "rubric": ["Says det 0 means volume is crushed to zero (a dimension is lost)", "Connects this to different inputs giving the same output / nonzero null space", "Mentions the algebraic argument or the equivalence with rank / dependent columns"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Find the area of the triangle with corners $(0, 0)$, $(4, 1)$, $(1, 3)$.",
                 "solution": "The triangle is half the parallelogram spanned by $(4, 1)$ and $(1, 3)$: $\\tfrac12|4 \\cdot 3 - 1 \\cdot 1| = \\tfrac{11}{2} = 5.5$."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "Why is the determinant of a rotation matrix always 1?",
                 "solution": "A rotation keeps areas and orientation, so its area factor is $+1$. Algebraically, $\\cos^2\\theta + \\sin^2\\theta = 1$ (A2.6)."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "If $\\det(A) = 3$ and $\\det(B) = -2$ (both $4 \\times 4$), what is $\\det(A^2B^{-1})$?",
                 "solution": "$\\det(A)^2 / \\det(B) = 9 / (-2) = -4.5$."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "Compute $\\det\\begin{bmatrix} 5 & 2 \\\\ 3 & 4 \\end{bmatrix}$.",
                     "answer": "14", "hint": "$ad - bc$."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "Compute $\\det\\begin{bmatrix} 1 & 2 & 0 \\\\ 0 & 3 & 4 \\\\ 0 & 0 & 5 \\end{bmatrix}$.",
                     "answer": "15", "hint": "It's upper triangular."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "$A$ is $3 \\times 3$ with $\\det(A) = 4$. What is $\\det(2A)$?",
                     "answer": "32", "hint": "$\\det(\\lambda A) = \\lambda^n\\det A$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "Compute $\\operatorname{tr}\\begin{bmatrix} 2 & 7 & 1 \\\\ 0 & -3 & 4 \\\\ 5 & 5 & 6 \\end{bmatrix}$.",
                     "answer": "5", "hint": "Only the diagonal matters."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "For which $k$ is $\\begin{bmatrix} k & 2 \\\\ 3 & 6 \\end{bmatrix}$ singular?",
                     "answer": "1", "hint": "Solve $6k - 6 = 0$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `det2(A)` for a $2 \\times 2$ matrix, and `parallelogram_area(u, v)`: the area of the parallelogram spanned by 2D vectors `u` and `v` (put them in the columns).",
                     "initialCode": "import numpy as np\n\ndef det2(A):\n    # TODO: ad - bc\n    pass\n\ndef parallelogram_area(u, v):\n    # TODO: |det| of the matrix with columns u and v\n    pass\n\nprint(det2([[3, 1], [1, 2]]), parallelogram_area([3, 1], [1, 2]))",
                     "solution": "import numpy as np\n\ndef det2(A):\n    (a, b), (c, d) = A\n    return a * d - b * c\n\ndef parallelogram_area(u, v):\n    return abs(det2([[u[0], v[0]], [u[1], v[1]]]))\n\nprint(det2([[3, 1], [1, 2]]), parallelogram_area([3, 1], [1, 2]))",
                     "expected": "5 5",
                     "tests": "import numpy as np\nassert det2([[3, 1], [1, 2]]) == 5\nassert det2([[1, 0], [0, -1]]) == -1\nassert det2([[2, 4], [1, 2]]) == 0\nassert parallelogram_area([3, 1], [1, 2]) == 5\nassert parallelogram_area([1, 2], [3, 1]) == 5, 'area is never negative'\nassert parallelogram_area([2, 4], [1, 2]) == 0, 'parallel vectors span no area'",
                     "hints": ["Unpack with `(a, b), (c, d) = A`.", "Columns $u, v$ means the matrix `[[u[0], v[0]], [u[1], v[1]]]`; take `abs`."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `det_triangular(U)` (product of the diagonal) and `det_after_ops(d, ops)`: given $\\det(A) = d$ and a list of row operations, return the determinant afterwards. Each op is `('swap',)`, `('scale', k)` or `('add',)` (add a multiple of one row to another).",
                     "initialCode": "import numpy as np\n\ndef det_triangular(U):\n    # TODO: product of the diagonal entries\n    pass\n\ndef det_after_ops(d, ops):\n    # TODO: swap flips the sign, scale by k multiplies by k, add changes nothing\n    pass\n\nprint(det_triangular([[2, 5, 1], [0, 3, 7], [0, 0, 4]]), det_after_ops(6, [('swap',), ('scale', 2), ('add',)]))",
                     "solution": "import numpy as np\n\ndef det_triangular(U):\n    return float(np.prod(np.diag(np.asarray(U, dtype=float))))\n\ndef det_after_ops(d, ops):\n    for op in ops:\n        if op[0] == 'swap':\n            d = -d\n        elif op[0] == 'scale':\n            d = d * op[1]\n    return d\n\nprint(det_triangular([[2, 5, 1], [0, 3, 7], [0, 0, 4]]), det_after_ops(6, [('swap',), ('scale', 2), ('add',)]))",
                     "expected": "24.0 -12",
                     "tests": "import numpy as np\nassert det_triangular([[2, 5, 1], [0, 3, 7], [0, 0, 4]]) == 24\nassert det_triangular([[1, 0], [9, 5]]) == 5, 'lower triangular works too'\nassert det_after_ops(6, []) == 6\nassert det_after_ops(6, [('swap',)]) == -6\nassert det_after_ops(6, [('swap',), ('swap',)]) == 6\nassert det_after_ops(6, [('add',), ('add',)]) == 6, 'adding multiples of rows never changes det'\nassert det_after_ops(6, [('swap',), ('scale', 2), ('add',)]) == -12",
                     "hints": ["`np.prod(np.diag(U))`.", "Loop over `ops` and update `d` for 'swap' and 'scale' only."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "What does $|\\det A| = 3$ tell you about the map $\\mathbf{x} \\mapsto A\\mathbf{x}$ in 2D?",
                     "options": ["Every vector gets 3 times longer", "Every area gets multiplied by 3", "It rotates by 3 radians", "It has rank 3"], "correctAnswer": 1,
                     "explanation": "The determinant is an area factor. Individual vectors can be stretched by different amounts."},
                    {"id": "pcon-2", "question": "Why do computers use elimination instead of cofactor expansion?",
                     "options": ["Cofactor expansion is wrong for big matrices", "Cofactor expansion needs about $n!$ operations, elimination about $n^3$", "Elimination doesn't need the matrix to be square", "They give different answers"], "correctAnswer": 1,
                     "explanation": "Same answer, wildly different cost: $20! \\approx 2.4 \\times 10^{18}$ versus $20^3 = 8000$."},
                    {"id": "pcon-3", "question": "Which is equivalent to $\\det(A) \\neq 0$ for square $A$?",
                     "options": ["All entries are nonzero", "The columns of $A$ are linearly independent", "$A$ is symmetric", "$\\operatorname{tr}(A) \\neq 0$"], "correctAnswer": 1,
                     "explanation": "Nonzero determinant ⟺ full rank ⟺ independent columns ⟺ invertible."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "For $n \\times n$ matrices $A, B$ with $n = 3$, which always hold? (Select all.)",
             "options": ["$\\det(AB) = \\det(A)\\det(B)$", "$\\det(A + B) = \\det(A) + \\det(B)$", "$\\det(A^\\top) = \\det(A)$", "$\\operatorname{tr}(AB) = \\operatorname{tr}(BA)$", "$\\det(2A) = 2\\det(A)$"],
             "correctAnswer": [0, 2, 3],
             "explanation": "The determinant is multiplicative, not additive, and $\\det(2A) = 8\\det(A)$ in 3D."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "Compute $\\det\\begin{bmatrix} 2 & -1 \\\\ 4 & 3 \\end{bmatrix}$.",
             "correctAnswer": "10",
             "explanation": "$6 - (-4) = 10$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "A square matrix has determinant 0 exactly when its columns are linearly dependent.",
             "options": ["True", "False"], "correctAnswer": 0,
             "explanation": "True: both mean the matrix is singular."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "Compute $\\det\\begin{bmatrix} 2 & 0 & 1 \\\\ 1 & 3 & 2 \\\\ 1 & 1 & 2 \\end{bmatrix}$.",
             "correctAnswer": "6",
             "explanation": "First-row expansion: $2(6 - 2) - 0 + 1(1 - 3) = 6$."},
            {"id": "q5", "type": "mcq", "dimension": "Theory",
             "question": "$\\det(A) = 4$. What is $\\det(A^{-1})$?",
             "options": ["$4$", "$-4$", "$\\tfrac14$", "It depends on the size of $A$"], "correctAnswer": 2,
             "explanation": "$\\det(A)\\det(A^{-1}) = \\det(I) = 1$."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "What is the area of the triangle with corners $(0, 0)$, $(4, 1)$, $(1, 3)$?",
             "correctAnswer": "5.5",
             "explanation": "Half of $|\\det| = |12 - 1| = 11$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This check says the matrix is invertible, but it isn't (row 3 = 2·row 2 − row 1). Why, and what's the fix?",
             "code": "import numpy as np\nA = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]])\nprint(np.linalg.det(A))          # something tiny like 6.7e-18\nprint(np.linalg.det(A) != 0)     # True  -> 'invertible'?",
             "options": ["Rounding errors make the computed determinant tiny but nonzero; use `np.linalg.matrix_rank(A) < 3` (or the condition number) instead of `det != 0`", "`np.linalg.det` is wrong for integer matrices", "The determinant should be computed by hand", "Use `np.linalg.det(A.T)`"], "correctAnswer": 0,
             "explanation": "0.1, 0.2, … aren't exact in binary, so floating-point elimination leaves a tiny leftover instead of 0. Exact comparisons with floats are unreliable; rank (with a tolerance) or the condition number are the robust tests."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "You compute the covariance matrix of your features and its determinant is 0 (and its rank is less than the number of features). What does that tell you?",
             "options": ["Some feature is an exact linear combination of others (redundant), so the Gaussian density and $\\Sigma^{-1}$ don't exist", "All features are independent", "The data has no variance at all", "The model will be very accurate"], "correctAnswer": 0,
             "explanation": "Singular covariance = the data lies in a lower-dimensional subspace. Drop the redundant feature or regularise ($\\Sigma + \\epsilon I$)."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for computing $\\det(A)$ by elimination.",
             "items": ["Multiply the diagonal entries and apply the sign", "Row-reduce to upper triangular form", "Start with sign = +1", "Flip the sign for every row swap you make"],
             "correctAnswer": [2, 1, 3, 0],
             "explanation": "Initialise, reduce, track swaps along the way, multiply the pivots."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"What does the determinant of a matrix tell you?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Geometric meaning: the signed factor by which the linear map scales areas/volumes (sign = orientation)",
                               "Zero determinant ⟺ singular: not invertible, dependent columns, rank deficient",
                               "A property or caveat: multiplicative, product of eigenvalues, computed by elimination, or 'small det ≠ nearly singular'"],
             "explanation": "Geometry, the invertibility link, and one deeper fact."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Build your own determinant, and use it for geometry.** Implement both ways of computing a determinant, see why one of them doesn't scale, write a robust invertibility check, and finish with the orientation test that underlies computational geometry (polygon areas, convex hulls, \"which side of the road is the stall on?\").\n\n1. `det_cofactor(A)`: recursive Laplace expansion along the first row (a `minor` helper is given).\n2. `det_elimination(A)` with row swaps tracked, and `is_invertible(A)` based on the pivots, not on `det == 0`.\n3. `orientation(p, q, r)` (the sign of a 2 × 2 determinant) and `triangle_area(p, q, r)`.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Cofactor expansion", "description": "Recursive determinant that matches NumPy.", "tests": M1_TESTS},
                {"id": "m2", "title": "Elimination and invertibility", "description": "The fast way, with signs from row swaps, and a pivot-based invertibility test.", "tests": M2_TESTS},
                {"id": "m3", "title": "Determinants in geometry", "description": "Left turn, right turn or straight on, and triangle areas.", "tests": M3_TESTS},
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
