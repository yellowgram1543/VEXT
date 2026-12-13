"""
Generates A2.2 "Inner Products" (MML ch. 3.2, written in our own words).

Run from the repo root:
    python3 scripts/content/analytic-geometry/a2_2_inner_products.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "analytic-geometry", "chapters", "02-inner-products.json")

PURPLE, DARK, ORANGE, BLUE = "#7B287D", "#330C2F", "#E07A5F", "#3D8BFD"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def is_pd(A):
    A = np.asarray(A, dtype=float)
    return np.allclose(A, A.T) and np.linalg.eigvalsh(A).min() > 1e-12


def ip(x, y, A):
    return float(np.asarray(x) @ np.asarray(A) @ np.asarray(y))


def ellipse_segments(A, color, n=48, dashed=False):
    """The 'unit circle' {x : x^T A x = 1} as a closed polygon of segments."""
    w, V = np.linalg.eigh(np.asarray(A, dtype=float))
    pts = []
    for k in range(n):
        t = 2 * math.pi * k / n
        p = V @ np.array([math.cos(t) / math.sqrt(w[0]), math.sin(t) / math.sqrt(w[1])])
        assert abs(p @ A @ p - 1) < 1e-9
        pts.append([round(float(p[0]), 4), round(float(p[1]), 4)])
    segs = []
    for k in range(n):
        s = {"from": pts[k], "to": pts[(k + 1) % n], "color": color, "width": 2}
        if dashed:
            s["dashed"] = True
        segs.append(s)
    return segs


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
# Story: bill = quantities . prices
Q, P = np.array([2, 1, 3]), np.array([200, 400, 250])
assert Q @ P == 1550

A_GOOD = np.array([[2, 1], [1, 2]])
A_BAD = np.array([[1, 2], [2, 1]])
A_MML = np.array([[1, -1], [-1, 2]])
assert is_pd(A_GOOD) and not is_pd(A_BAD) and is_pd(A_MML)
assert np.array([1, -1]) @ A_BAD @ np.array([1, -1]) == -2
# x^T A_GOOD x = 2x1^2 + 2x1x2 + 2x2^2 = (x1 + x2)^2 + x1^2 + x2^2
for x in np.random.default_rng(0).normal(size=(50, 2)):
    assert np.isclose(x @ A_GOOD @ x, (x[0] + x[1]) ** 2 + x[0] ** 2 + x[1] ** 2)
    assert np.isclose(x @ A_MML @ x, (x[0] - x[1]) ** 2 + x[1] ** 2)

# Quick check: which are inner products on R^2
QC_MATS = [np.eye(2), np.diag([1, -1]), A_MML, np.array([[0, 1], [1, 0]]), np.diag([2, 3]), np.diag([1, 0])]
assert [is_pd(M) for M in QC_MATS] == [True, False, True, False, True, False]

# Fill-step and prediction
assert ip([1, 0], [1, 1], A_GOOD) == 3
assert ip([1, 0], [0, 1], A_GOOD) == 1

# Weighted dot product example (weights 1, 4): x = (3, 1), y = (1, -1)
assert ip([3, 1], [1, -1], np.diag([1, 4])) == -1 and np.dot([3, 1], [1, -1]) == 2

# Practice / quiz numbers
assert np.dot([1, 2, 3], [4, -1, 2]) == 8                                     # pm-1
assert ip([1, 1], [2, -1], [[2, 1], [1, 3]]) == 2                             # pm-2
assert ip([1, -1], [1, -1], A_BAD) == -2                                      # pm-4
assert is_pd([[1, 1], [1, 4]]) and not is_pd([[1, 2], [2, 4]])                # pm-5: largest integer c is 1
assert ip([1, 2], [3, 0], [[1, 0], [0, 2]]) == 3                              # q4
assert is_pd([[4, 2], [2, 3]]) and not is_pd([[3, 4], [4, 5]])                # q5

# Code trace: x^T A y with A = [[2, 1], [1, 2]], x = (1, 2), y = (3, -1)
TRACE_CODE = """A = [[2, 1], [1, 2]]
x = (1, 2)
y = (3, -1)
Ay0 = A[0][0]*y[0] + A[0][1]*y[1]
Ay1 = A[1][0]*y[0] + A[1][1]*y[1]
result = x[0]*Ay0 + x[1]*Ay1"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": {k: (list(map(list, v)) if isinstance(v, list) else list(v) if isinstance(v, tuple) else v) for k, v in ns.items()}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[3]["vars"]["Ay0"] == 5 and TRACE[4]["vars"]["Ay1"] == 1 and TRACE[5]["vars"]["result"] == 7
assert ip([1, 2], [3, -1], A_GOOD) == 7
TRACE[3]["note"] = "First compute A y, one row at a time."
TRACE[5]["note"] = "Then the ordinary dot product of x with A y: 1·5 + 2·1 = 7."

CODE_BILL = """import numpy as np

kg = np.array([2, 1, 3])              # Assam, Darjeeling, Nilgiri
price = np.array([200, 400, 250])     # rupees per kg

print('bill:', kg @ price)             # 2*200 + 1*400 + 3*250
print('same thing:', np.dot(kg, price), sum(k * p for k, p in zip(kg, price)))
print('symmetric:', kg @ price == price @ kg)
print('linear in kg:', (2 * kg) @ price == 2 * (kg @ price))"""

CODE_PD = """import numpy as np

def is_positive_definite(A):
    A = np.asarray(A, dtype=float)
    if not np.allclose(A, A.T):
        return False
    return bool(np.linalg.eigvalsh(A).min() > 0)   # all eigenvalues positive

for name, A in [('[[2,1],[1,2]]', [[2, 1], [1, 2]]),
                ('[[1,2],[2,1]]', [[1, 2], [2, 1]]),
                ('[[1,0],[0,0]]', [[1, 0], [0, 0]])]:
    print(name, is_positive_definite(A))

x = np.array([1, -1])
print('x^T A x for [[1,2],[2,1]] and x = (1, -1):', x @ np.array([[1, 2], [2, 1]]) @ x)"""

OUT_BILL, OUT_PD = run(CODE_BILL), run(CODE_PD)
assert "bill: 1550" in OUT_BILL and "[[1,2],[2,1]] False" in OUT_PD and OUT_PD.endswith("-2")

CIRCLE = ellipse_segments(np.eye(2), PURPLE)
ELLIPSE = ellipse_segments(A_GOOD, ORANGE)

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np

def inner(x, y, A):
    # TODO: the inner product <x, y>_A = x^T A y, as a float
    pass

def gram_matrix(vectors, A):
    # TODO: G[i][j] = <v_i, v_j>_A for every pair, as a NumPy array
    pass

def is_inner_product(A, tol=1e-10):
    # TODO: True only if A is square, symmetric AND positive definite
    pass

def witness(A):
    # TODO: A is symmetric but NOT positive definite: return a nonzero x with x^T A x <= 0.
    # If A is positive definite there is no such x: raise ValueError.
    pass

W = np.diag([1.0, 4.0, 2.0])     # how much Meena cares about tea, snacks, sweets
print(inner([3, 1, 0], [1, -1, 2], W))
'''

M1_TESTS = """import numpy as np
assert np.isclose(inner([1, 2], [3, -1], np.array([[2, 1], [1, 2]])), 7)
assert np.isclose(inner([1, 2, 3], [4, -1, 2], np.eye(3)), 8), 'with A = I it is the dot product'
assert isinstance(inner([1, 0], [0, 1], np.eye(2)), float), 'return a plain float'
V = [np.array([1.0, 0]), np.array([1.0, 1]), np.array([0.0, 2])]
G = gram_matrix(V, np.array([[2, 1], [1, 2]]))
assert G.shape == (3, 3) and np.allclose(G, G.T), 'a Gram matrix is symmetric'
assert np.isclose(G[0, 1], 3) and np.isclose(G[1, 1], 6) and np.isclose(G[0, 2], 2)"""

M2_TESTS = """import numpy as np
assert is_inner_product(np.eye(3)) is True
assert is_inner_product(np.array([[2, 1], [1, 2]])) is True
assert is_inner_product(np.array([[1, -1], [-1, 2]])) is True
assert is_inner_product(np.array([[1, 2], [2, 1]])) is False, 'positive entries are not enough'
assert is_inner_product(np.array([[1, 0], [0, 0]])) is False, 'semidefinite: <e2, e2> = 0'
assert is_inner_product(np.array([[2, 1], [0, 2]])) is False, 'not symmetric'
assert is_inner_product(np.ones((2, 3))) is False, 'not square'
assert is_inner_product(-np.eye(2)) is False"""

M3_TESTS = """import numpy as np
for A in [np.array([[1, 2], [2, 1]]), np.array([[1, 0], [0, 0]]), np.diag([3.0, -1.0, 2.0]), np.array([[0, 1], [1, 0]])]:
    x = np.asarray(witness(A), dtype=float)
    assert np.linalg.norm(x) > 1e-9, 'the witness must be nonzero'
    assert x @ A @ x <= 1e-9, 'x^T A x must be <= 0'
try:
    witness(np.array([[2, 1], [1, 2]]))
    raise AssertionError('a positive definite matrix has no witness: raise ValueError')
except ValueError:
    pass"""

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "ag-inner-products",
    "slug": "02-inner-products",
    "title": "Inner Products",
    "glossary": [
        {"term": "dot product", "definition": "$\\mathbf{x}^\\top\\mathbf{y} = \\sum_i x_i y_i$: multiply matching entries and add. The standard inner product on $\\mathbb{R}^n$."},
        {"term": "bilinear mapping", "definition": "A map $\\Omega(\\mathbf{x}, \\mathbf{y})$ of two vectors that is linear in each argument when the other is held fixed."},
        {"term": "inner product", "definition": "A bilinear mapping that is symmetric, $\\langle\\mathbf{x}, \\mathbf{y}\\rangle = \\langle\\mathbf{y}, \\mathbf{x}\\rangle$, and positive definite, $\\langle\\mathbf{x}, \\mathbf{x}\\rangle > 0$ for every $\\mathbf{x} \\neq \\mathbf{0}$.", "latex": "\\langle \\mathbf{x}, \\mathbf{y} \\rangle"},
        {"term": "inner product space", "definition": "A vector space together with an inner product. With the dot product, $\\mathbb{R}^n$ is called a Euclidean vector space."},
        {"term": "positive definite", "definition": "A symmetric matrix $A$ with $\\mathbf{x}^\\top A\\mathbf{x} > 0$ for every $\\mathbf{x} \\neq \\mathbf{0}$. Exactly the matrices that define inner products."},
        {"term": "positive semidefinite", "definition": "A symmetric matrix with $\\mathbf{x}^\\top A\\mathbf{x} \\geq 0$ for every $\\mathbf{x}$: zero is allowed for nonzero $\\mathbf{x}$. Not enough for an inner product."},
        {"term": "Gram matrix", "definition": "The table of all pairwise inner products $G_{ij} = \\langle\\mathbf{v}_i, \\mathbf{v}_j\\rangle$ of a list of vectors. Always symmetric."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Meena's Bill Is a Dot Product",
                 "content": "A customer buys **2 kg** Assam, **1 kg** Darjeeling and **3 kg** Nilgiri. The prices are ₹200, ₹400 and ₹250 per kg. Meena's bill: multiply each amount by its price and add up,\n\n$$2 \\cdot 200 + 1 \\cdot 400 + 3 \\cdot 250 = ₹1550.$$\n\nTwo vectors in, one number out. That's a **dot product**, and it's the simplest example of the most useful tool in geometry: an **inner product**, which is what lets a vector space talk about lengths, angles and \"how similar are these two\"."},
                {"id": "u-norms-link", "type": "text",
                 "content": "In the last chapter, norms gave every vector a **size**. But a norm alone can't tell you whether two vectors point the same way, or are perpendicular. For that you need a way to **combine two vectors** into a number. This chapter builds it, and the next one turns it into lengths, distances and angles."},
                {"id": "u-dot", "type": "formula-intuition",
                 "content": "The dot product",
                 "data": {"formula": "\\mathbf{x}^\\top\\mathbf{y} = \\sum_{i=1}^{n} x_i y_i = x_1y_1 + x_2y_2 + \\dots + x_ny_n",
                          "symbols": [{"symbol": "\\mathbf{x}^\\top\\mathbf{y}", "meaning": "the [[dot product]] (a row times a column, from chapter A1.2)"},
                                      {"symbol": "x_i y_i", "meaning": "the contribution of coordinate $i$"}]},
                 "meta": {"insight": "Multiply matching entries and add. It's large and positive when the two vectors have big entries in the same places with the same signs, around zero when they don't line up, and negative when they pull in opposite directions."}},
                {"id": "u-signs", "type": "callout",
                 "data": {"variant": "key-idea", "label": "What the sign tells you",
                          "body": "In $\\mathbb{R}^2$: $(1, 0) \\cdot (2, 1) = 2 > 0$ (pointing roughly the same way); $(1, 0) \\cdot (0, 3) = 0$ (perpendicular); $(1, 0) \\cdot (-2, 1) = -2 < 0$ (pointing roughly opposite). The exact link to the angle, $\\mathbf{x}^\\top\\mathbf{y} = \\lVert\\mathbf{x}\\rVert\\,\\lVert\\mathbf{y}\\rVert\\cos\\theta$, is the next chapter's main result."}},
                {"id": "u-bilinear", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Bilinear mapping)",
                          "body": "A map $\\Omega: V \\times V \\to \\mathbb{R}$ is a **[[bilinear mapping]]** if it is linear in each argument separately:\n\n$$\\Omega(\\lambda\\mathbf{x} + \\psi\\mathbf{y}, \\mathbf{z}) = \\lambda\\Omega(\\mathbf{x}, \\mathbf{z}) + \\psi\\Omega(\\mathbf{y}, \\mathbf{z}), \\qquad \\Omega(\\mathbf{x}, \\lambda\\mathbf{y} + \\psi\\mathbf{z}) = \\lambda\\Omega(\\mathbf{x}, \\mathbf{y}) + \\psi\\Omega(\\mathbf{x}, \\mathbf{z}).$$\n\nIt is **symmetric** if $\\Omega(\\mathbf{x}, \\mathbf{y}) = \\Omega(\\mathbf{y}, \\mathbf{x})$, and **positive definite** if $\\Omega(\\mathbf{x}, \\mathbf{x}) > 0$ for every $\\mathbf{x} \\neq \\mathbf{0}$ (and $\\Omega(\\mathbf{0}, \\mathbf{0}) = 0$)."}},
                {"id": "u-def", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Inner product)",
                          "body": "A bilinear mapping that is **symmetric** and **positive definite** is an **[[inner product]]**, written $\\langle\\mathbf{x}, \\mathbf{y}\\rangle$. A vector space with an inner product is an **[[inner product space]]**. The dot product is the standard inner product on $\\mathbb{R}^n$, and $\\mathbb{R}^n$ with it is called a **Euclidean vector space**.\n\nIn Meena's terms: doubling the order doubles the bill (linear), swapping \"amounts\" and \"prices\" gives the same total (symmetric), and a nonzero vector paired with itself always gives a positive number (positive definite)."}},
                {"id": "u-other", "type": "text",
                 "content": "The dot product is not the only inner product on $\\mathbb{R}^2$. For example,\n\n$$\\langle\\mathbf{x}, \\mathbf{y}\\rangle = x_1y_1 - (x_1y_2 + x_2y_1) + 2x_2y_2$$\n\nis bilinear and symmetric by its form. Is it positive definite? Pair $\\mathbf{x}$ with itself and complete the square: $\\langle\\mathbf{x}, \\mathbf{x}\\rangle = x_1^2 - 2x_1x_2 + 2x_2^2 = (x_1 - x_2)^2 + x_2^2$. That's a sum of squares, and it's zero only if $x_2 = 0$ and $x_1 = x_2$, i.e. $\\mathbf{x} = \\mathbf{0}$. So yes: a perfectly good inner product, which measures geometry **differently** from the dot product."},
                {"id": "u-thm", "type": "callout",
                 "data": {"variant": "theorem", "label": "Theorem (Inner products are positive definite matrices)",
                          "body": "On $\\mathbb{R}^n$, every inner product can be written as\n\n$$\\langle\\mathbf{x}, \\mathbf{y}\\rangle = \\mathbf{x}^\\top A\\,\\mathbf{y}$$\n\nfor a **symmetric, [[positive definite]]** matrix $A$, with entries $A_{ij} = \\langle\\mathbf{e}_i, \\mathbf{e}_j\\rangle$. Conversely, every symmetric positive definite $A$ defines an inner product this way. (In a general space, the same holds with coordinates in a chosen basis: $\\langle\\mathbf{x}, \\mathbf{y}\\rangle = \\hat{\\mathbf{x}}^\\top A\\hat{\\mathbf{y}}$.)\n\nThe dot product is the case $A = I$. The example above is $A = \\begin{bmatrix} 1 & -1 \\\\ -1 & 2 \\end{bmatrix}$.",
                          "proof": "Write $\\mathbf{x} = \\sum_i x_i\\mathbf{e}_i$ and $\\mathbf{y} = \\sum_j y_j\\mathbf{e}_j$. Bilinearity gives $\\langle\\mathbf{x}, \\mathbf{y}\\rangle = \\sum_{i,j} x_i\\,\\langle\\mathbf{e}_i, \\mathbf{e}_j\\rangle\\, y_j = \\mathbf{x}^\\top A\\mathbf{y}$. Symmetry of the inner product makes $A$ symmetric, and positive definiteness of the inner product is exactly $\\mathbf{x}^\\top A\\mathbf{x} > 0$ for $\\mathbf{x} \\neq \\mathbf{0}$. Conversely, $\\mathbf{x}^\\top A\\mathbf{y}$ is bilinear by distributivity, symmetric because $\\mathbf{x}^\\top A\\mathbf{y} = (\\mathbf{x}^\\top A\\mathbf{y})^\\top = \\mathbf{y}^\\top A^\\top\\mathbf{x} = \\mathbf{y}^\\top A\\mathbf{x}$, and positive definite by assumption."}},
                {"id": "u-qc-which", "type": "quick-check",
                 "data": {"question": "Which of these are inner products on $\\mathbb{R}^2$? Select all that apply.",
                          "format": "multi",
                          "options": ["$x_1y_1 + x_2y_2$", "$x_1y_1 - x_2y_2$", "$x_1y_1 - (x_1y_2 + x_2y_1) + 2x_2y_2$", "$x_1y_2 + x_2y_1$", "$2x_1y_1 + 3x_2y_2$", "$x_1y_1$"],
                          "answer": [0, 2, 4],
                          "explanation": "Pair $\\mathbf{x}$ with itself. $x_1^2 - x_2^2$ is negative for $(0, 1)$. $2x_1x_2$ is negative for $(1, -1)$. $x_1^2$ is zero for $(0, 1) \\neq \\mathbf{0}$. The other three are always positive for $\\mathbf{x} \\neq \\mathbf{0}$."}},
                {"id": "u-we-test", "type": "worked-example", "title": "Is this matrix positive definite?",
                 "data": [
                     {"label": "Candidate 1", "content": "$A = \\begin{bmatrix} 2 & 1 \\\\ 1 & 2 \\end{bmatrix}$: $\\mathbf{x}^\\top A\\mathbf{x} = 2x_1^2 + 2x_1x_2 + 2x_2^2 = (x_1 + x_2)^2 + x_1^2 + x_2^2$."},
                     {"label": "Verdict 1", "content": "A sum of squares that is zero only at $\\mathbf{x} = \\mathbf{0}$: **positive definite** ✓"},
                     {"label": "Candidate 2", "content": "$B = \\begin{bmatrix} 1 & 2 \\\\ 2 & 1 \\end{bmatrix}$: symmetric, every entry positive. Try $\\mathbf{x} = (1, -1)$: $\\mathbf{x}^\\top B\\mathbf{x} = 1 - 2 - 2 + 1 = -2$."},
                     {"label": "Verdict 2", "content": "**Not** positive definite, so $\\mathbf{x}^\\top B\\mathbf{y}$ is not an inner product: it would give the nonzero vector $(1, -1)$ a negative \"squared length\"."},
                     {"label": "A fast test for 2 × 2", "content": "A symmetric $\\begin{bmatrix} a & b \\\\ b & d \\end{bmatrix}$ is positive definite exactly when $a > 0$ and $ad - b^2 > 0$. For $A$: $2 > 0$ and $4 - 1 = 3 > 0$ ✓. For $B$: $1 - 4 = -3 < 0$ ✗."}],
                 "meta": {"insight": "Positive entries don't make a matrix positive definite. What matters is that the diagonal outweighs the off-diagonal coupling."}},
                {"id": "u-viz", "type": "comparator", "title": "The \"unit circle\" depends on the inner product",
                 "data": {"layout": "horizontal",
                          "left": {"lens": "geometry", "title": "Dot product: x·x = 1 is a circle",
                                   "data": {"range": {"x": [-1.5, 1.5], "y": [-1.5, 1.5]},
                                            "segments": CIRCLE,
                                            "vectors": [{"x": 1, "y": 0, "label": "e1", "color": DARK, "width": 2},
                                                        {"x": 0, "y": 1, "label": "e2", "color": DARK, "width": 2}]}},
                          "right": {"lens": "geometry", "title": "With A = [[2, 1], [1, 2]]: an ellipse",
                                    "data": {"range": {"x": [-1.5, 1.5], "y": [-1.5, 1.5]},
                                             "segments": ELLIPSE,
                                             "lines": [{"m": 1, "c": 0, "color": PURPLE, "dashed": True}, {"m": -1, "c": 0, "color": PURPLE, "dashed": True}]}},
                          "insight": "Left: every point at dot-product length 1. Right: every point with xᵀAx = 1. The new inner product counts the (1, 1) direction 3 times as much, so the unit shape is squeezed along it; along (1, −1) nothing changes. Same space, different ruler."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: compute an inner product with a matrix",
                 "data": {"steps": [
                     {"content": "With $A = \\begin{bmatrix} 2 & 1 \\\\ 1 & 2 \\end{bmatrix}$, compute $\\langle\\mathbf{x}, \\mathbf{y}\\rangle_A = \\mathbf{x}^\\top A\\mathbf{y}$ for $\\mathbf{x} = (1, 0)$ and $\\mathbf{y} = (1, 1)$."},
                     {"content": "First $A\\mathbf{y} = (2 \\cdot 1 + 1 \\cdot 1,\\; 1 \\cdot 1 + 2 \\cdot 1) = (3, 3)$."},
                     {"blank": True, "prompt": "Then $\\mathbf{x}^\\top(A\\mathbf{y}) = 1 \\cdot 3 + 0 \\cdot 3 = \\;?$", "format": "numeric", "answer": "3"},
                     {"content": "Compare: the plain dot product gives $(1, 0) \\cdot (1, 1) = 1$. Different inner product, different number."}],
                     "explanation": "$3 + 0 = 3$."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "Under the dot product, $\\mathbf{e}_1 = (1, 0)$ and $\\mathbf{e}_2 = (0, 1)$ are perpendicular: $\\mathbf{e}_1 \\cdot \\mathbf{e}_2 = 0$. With $A = \\begin{bmatrix} 2 & 1 \\\\ 1 & 2 \\end{bmatrix}$, is $\\langle\\mathbf{e}_1, \\mathbf{e}_2\\rangle_A$ still 0?",
                 "data": {"options": ["Yes, perpendicular vectors are perpendicular", "No, it's 1"],
                          "answer": "No, it's 1.",
                          "explanation": "$\\langle\\mathbf{e}_1, \\mathbf{e}_2\\rangle_A = A_{12} = 1$. Whether two vectors count as perpendicular depends on which inner product you use. Orthogonality is not a property of the arrows alone."}},
                {"id": "u-compare", "type": "comparison",
                 "data": {"headers": ["Choice", "Formula", "Matrix", "Inner product?"],
                          "items": [
                              ["Dot product", "$\\sum_i x_iy_i$", "$I$", "Yes: the standard one"],
                              ["Weighted dot product", "$\\sum_i w_i x_iy_i$", "$\\operatorname{diag}(w_1, \\dots, w_n)$", "Yes, if every $w_i > 0$"],
                              ["General", "$\\mathbf{x}^\\top A\\mathbf{y}$", "symmetric $A$", "Yes, if $A$ is positive definite"],
                              ["Semidefinite", "$\\mathbf{x}^\\top A\\mathbf{y}$, some $\\mathbf{x} \\neq \\mathbf{0}$ with $\\mathbf{x}^\\top A\\mathbf{x} = 0$", "[[positive semidefinite]]", "No: a nonzero vector gets \"length\" 0"]]}},
                {"id": "u-props", "type": "callout",
                 "data": {"variant": "note", "label": "Handy facts about positive definite matrices",
                          "body": "- Every diagonal entry is positive: $A_{ii} = \\mathbf{e}_i^\\top A\\mathbf{e}_i > 0$.\n- $A$ is invertible: if $A\\mathbf{x} = \\mathbf{0}$ then $\\mathbf{x}^\\top A\\mathbf{x} = 0$, so $\\mathbf{x} = \\mathbf{0}$. The null space is $\\{\\mathbf{0}\\}$.\n- For any matrix $X$ with independent columns, $X^\\top X$ is positive definite, since $\\mathbf{v}^\\top X^\\top X\\mathbf{v} = \\lVert X\\mathbf{v}\\rVert^2 > 0$. This is where most positive definite matrices in ML come from."}},
                {"id": "u-counter", "type": "counterexample", "title": "Positive entries, but not positive definite",
                 "content": "$B = \\begin{bmatrix} 1 & 2 \\\\ 2 & 1 \\end{bmatrix}$ with $\\mathbf{x} = (1, -1)$: $\\mathbf{x}^\\top B\\mathbf{x} = 1 - 2 - 2 + 1 = -2$.",
                 "meta": {"misconception": "A symmetric matrix with all entries positive is positive definite.",
                          "correction": "The off-diagonal entries can outweigh the diagonal. Check $\\mathbf{x}^\\top A\\mathbf{x}$, or for $2 \\times 2$ the test $a > 0$, $ad - b^2 > 0$, not the signs of the entries."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Inner products of functions",
                 "content": "Vectors don't have to be lists of numbers. For functions on $[a, b]$,\n\n$$\\langle f, g\\rangle = \\int_a^b f(x)\\,g(x)\\,dx$$\n\nis an inner product: it's the dot product's \"multiply matching entries and add\", with infinitely many entries. For example, on $[-\\pi, \\pi]$, $\\langle \\sin, \\cos\\rangle = 0$: sine and cosine are perpendicular. This idea is the foundation of Fourier series and appears again in A2.6.",
                 "data": {"level": "optional"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "Inner products are everywhere ML measures similarity. **Attention** in transformers scores every pair of tokens with a dot product of a query and a key, $\\mathbf{q}^\\top\\mathbf{k}$. **Recommendation systems** score a user–item pair as the dot product of their embedding vectors. **Kernel methods** (SVMs) work entirely through a **[[Gram matrix]]** of inner products $\\langle\\mathbf{x}_i, \\mathbf{x}_j\\rangle$, and swapping the inner product changes what \"similar\" means without changing the algorithm. And the **Mahalanobis distance** uses $\\langle\\mathbf{x}, \\mathbf{y}\\rangle = \\mathbf{x}^\\top\\Sigma^{-1}\\mathbf{y}$ with a covariance matrix $\\Sigma$, so features measured in big units don't dominate. Choosing an inner product is choosing what your model treats as close."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "The dot product $\\mathbf{x}^\\top\\mathbf{y} = \\sum_i x_iy_i$ combines two vectors into a number; its sign says whether they point together, apart, or at right angles.",
                     "An inner product is bilinear, symmetric and positive definite. The dot product is one; there are many others.",
                     "On $\\mathbb{R}^n$, inner products are exactly $\\mathbf{x}^\\top A\\mathbf{y}$ with $A$ symmetric positive definite ($A_{ij} = \\langle\\mathbf{e}_i, \\mathbf{e}_j\\rangle$).",
                     "Positive definite: $\\mathbf{x}^\\top A\\mathbf{x} > 0$ for $\\mathbf{x} \\neq \\mathbf{0}$. For $2 \\times 2$: $a > 0$ and $ad - b^2 > 0$. Positive entries are not enough.",
                     "Changing the inner product changes the geometry: the unit circle becomes an ellipse, and which vectors are perpendicular changes.",
                     "In ML, inner products are similarity scores: attention, embeddings, kernels, Mahalanobis distance."],
                     "formulas": ["\\mathbf{x}^\\top\\mathbf{y} = \\sum_i x_iy_i",
                                  "\\langle\\mathbf{x}, \\mathbf{y}\\rangle = \\mathbf{x}^\\top A\\mathbf{y}",
                                  "\\mathbf{x}^\\top A\\mathbf{x} > 0 \\;\\; (\\mathbf{x} \\neq \\mathbf{0})"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-we-weighted", "type": "worked-example", "title": "A weighted dot product changes the answer",
                 "data": [
                     {"label": "Setup", "content": "Two survey answers, $\\mathbf{x} = (3, 1)$ and $\\mathbf{y} = (1, -1)$. Question 2 is 4 times as important, so use weights $(1, 4)$: $A = \\begin{bmatrix} 1 & 0 \\\\ 0 & 4 \\end{bmatrix}$."},
                     {"label": "Dot product", "content": "$\\mathbf{x}^\\top\\mathbf{y} = 3 - 1 = 2$: mildly similar."},
                     {"label": "Weighted", "content": "$\\mathbf{x}^\\top A\\mathbf{y} = 1 \\cdot 3 \\cdot 1 + 4 \\cdot 1 \\cdot (-1) = 3 - 4 = -1$: mildly opposed."},
                     {"label": "Why", "content": "The vectors agree on question 1 and disagree on question 2. Making question 2 count more flips the verdict."}],
                 "meta": {"insight": "Weights must all be positive, otherwise some nonzero vector would get a \"squared length\" of zero or less."}},
                {"id": "r-code-bill", "type": "runnable-code", "title": "The bill as a dot product",
                 "data": {"code": CODE_BILL, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_BILL}},
                {"id": "r-trace", "type": "code-trace", "title": "Computing xᵀAy by hand",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 5, "variable": "result", "answer": "7"}]}},
                {"id": "r-code-pd", "type": "runnable-code", "title": "Testing positive definiteness in code",
                 "data": {"code": CODE_PD, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_PD}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["Claim: $\\langle\\mathbf{x}, \\mathbf{y}\\rangle = x_1y_1 + 3x_1y_2 + 3x_2y_1 + x_2y_2$ is an inner product on $\\mathbb{R}^2$.",
                                    "It is bilinear: each term is (entry of $\\mathbf{x}$) × (entry of $\\mathbf{y}$).",
                                    "It is symmetric: swapping $\\mathbf{x}$ and $\\mathbf{y}$ swaps the two middle terms.",
                                    "It is positive definite, because every coefficient (1, 3, 3, 1) is positive."],
                          "errorLine": 3,
                          "explanation": "Positive coefficients don't imply positive definite. $\\langle\\mathbf{x}, \\mathbf{x}\\rangle = x_1^2 + 6x_1x_2 + x_2^2$, which is $1 - 6 + 1 = -4$ at $\\mathbf{x} = (1, -1)$. The matrix $\\begin{bmatrix} 1 & 3 \\\\ 3 & 1 \\end{bmatrix}$ fails $ad - b^2 > 0$."}},
                {"id": "r-matching", "type": "matching", "title": "Match the formula to its matrix",
                 "data": {"left": ["$x_1y_1 + x_2y_2$", "$2x_1y_1 + 5x_2y_2$", "$x_1y_1 - (x_1y_2 + x_2y_1) + 2x_2y_2$", "$x_1y_2 + x_2y_1$", "$x_1y_1$"],
                          "right": ["$\\begin{bmatrix} 1 & 0 \\\\ 0 & 1 \\end{bmatrix}$ (inner product)", "$\\begin{bmatrix} 2 & 0 \\\\ 0 & 5 \\end{bmatrix}$ (inner product)", "$\\begin{bmatrix} 1 & -1 \\\\ -1 & 2 \\end{bmatrix}$ (inner product)", "$\\begin{bmatrix} 0 & 1 \\\\ 1 & 0 \\end{bmatrix}$ (not positive definite)", "$\\begin{bmatrix} 1 & 0 \\\\ 0 & 0 \\end{bmatrix}$ (only semidefinite)"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "The coefficient of $x_iy_j$ goes in row $i$, column $j$; a cross term $c(x_1y_2 + x_2y_1)$ puts $c$ in both off-diagonal spots."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Dot product", "back": "$\\mathbf{x}^\\top\\mathbf{y} = \\sum_i x_iy_i$."},
                     {"front": "Three properties of an inner product", "back": "Bilinear, symmetric, positive definite."},
                     {"front": "Inner products on $\\mathbb{R}^n$ are…", "back": "$\\mathbf{x}^\\top A\\mathbf{y}$ with $A$ symmetric positive definite."},
                     {"front": "Entry $A_{ij}$ of the inner product's matrix", "back": "$\\langle\\mathbf{e}_i, \\mathbf{e}_j\\rangle$."},
                     {"front": "$2 \\times 2$ positive definite test", "back": "$a > 0$ and $ad - b^2 > 0$."},
                     {"front": "Is $\\begin{bmatrix} 1 & 2 \\\\ 2 & 1 \\end{bmatrix}$ positive definite?", "back": "No: $(1, -1)$ gives $-2$."},
                     {"front": "Gram matrix", "back": "$G_{ij} = \\langle\\mathbf{v}_i, \\mathbf{v}_j\\rangle$; always symmetric."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain why an inner product needs to be positive definite, not just bilinear and symmetric.",
                          "minChars": 80,
                          "modelAnswer": "We want $\\langle\\mathbf{x}, \\mathbf{x}\\rangle$ to act like a squared length. Positive definiteness guarantees every nonzero vector gets a positive squared length and only $\\mathbf{0}$ gets zero. Without it, some nonzero vector could have length zero or a negative \"squared length\", and lengths, distances and angles would stop making sense.",
                          "rubric": ["Connects $\\langle\\mathbf{x}, \\mathbf{x}\\rangle$ to squared length", "Says nonzero vectors must get a positive value (only $\\mathbf{0}$ gets zero)", "Explains what would break without it (lengths/distances/angles)"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "help",
                 "instruction": "Write $\\langle\\mathbf{x}, \\mathbf{y}\\rangle = 4x_1y_1 + 2x_1y_2 + 2x_2y_1 + 3x_2y_2$ as $\\mathbf{x}^\\top A\\mathbf{y}$. Is it an inner product?",
                 "solution": "$A = \\begin{bmatrix} 4 & 2 \\\\ 2 & 3 \\end{bmatrix}$. Symmetric, $4 > 0$ and $12 - 4 = 8 > 0$, so it's positive definite: yes, an inner product."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "Why must every diagonal entry of a positive definite matrix be positive?",
                 "solution": "$A_{ii} = \\mathbf{e}_i^\\top A\\mathbf{e}_i$, and $\\mathbf{e}_i \\neq \\mathbf{0}$, so positive definiteness forces $A_{ii} > 0$. (The converse fails: $\\begin{bmatrix} 1 & 2 \\\\ 2 & 1 \\end{bmatrix}$.)"},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "Show that $\\langle\\mathbf{x} + \\mathbf{y}, \\mathbf{x} + \\mathbf{y}\\rangle = \\langle\\mathbf{x}, \\mathbf{x}\\rangle + 2\\langle\\mathbf{x}, \\mathbf{y}\\rangle + \\langle\\mathbf{y}, \\mathbf{y}\\rangle$.",
                 "solution": "Expand with bilinearity: $\\langle\\mathbf{x}, \\mathbf{x}\\rangle + \\langle\\mathbf{x}, \\mathbf{y}\\rangle + \\langle\\mathbf{y}, \\mathbf{x}\\rangle + \\langle\\mathbf{y}, \\mathbf{y}\\rangle$, then use symmetry to merge the middle terms. It's $(a + b)^2 = a^2 + 2ab + b^2$ for vectors."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "Compute the dot product $(1, 2, 3) \\cdot (4, -1, 2)$.",
                     "answer": "8", "hint": "$1 \\cdot 4 + 2 \\cdot (-1) + 3 \\cdot 2$."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "With $A = \\begin{bmatrix} 2 & 1 \\\\ 1 & 3 \\end{bmatrix}$, compute $\\langle\\mathbf{x}, \\mathbf{y}\\rangle_A = \\mathbf{x}^\\top A\\mathbf{y}$ for $\\mathbf{x} = (1, 1)$, $\\mathbf{y} = (2, -1)$.",
                     "answer": "2", "hint": "$A\\mathbf{y} = (3, -1)$; then dot with $\\mathbf{x}$."},
                    {"id": "pm-3", "type": "math-matrix",
                     "question": "Write the matrix $A$ of $\\langle\\mathbf{x}, \\mathbf{y}\\rangle = 3x_1y_1 + 2x_1y_2 + 2x_2y_1 + 4x_2y_2$.",
                     "rows": 2, "cols": 2, "answer": [[3, 2], [2, 4]],
                     "hint": "The coefficient of $x_iy_j$ goes in row $i$, column $j$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "For $B = \\begin{bmatrix} 1 & 2 \\\\ 2 & 1 \\end{bmatrix}$ and $\\mathbf{x} = (1, -1)$, compute $\\mathbf{x}^\\top B\\mathbf{x}$.",
                     "answer": "-2", "hint": "$B\\mathbf{x} = (-1, 1)$."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "For which values of $c$ is $\\begin{bmatrix} 1 & c \\\\ c & 4 \\end{bmatrix}$ positive definite? Enter the **largest integer** $c$ that works.",
                     "answer": "1", "hint": "Need $1 > 0$ and $4 - c^2 > 0$, so $|c| < 2$. $c = 2$ gives determinant 0."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `inner(x, y, A)` returning $\\mathbf{x}^\\top A\\mathbf{y}$ as a Python `float`, and use it for `weighted_similarity(x, y, weights)`, the inner product with $A = \\operatorname{diag}(\\text{weights})$.",
                     "initialCode": "import numpy as np\n\ndef inner(x, y, A):\n    # TODO: x^T A y as a float\n    pass\n\ndef weighted_similarity(x, y, weights):\n    # TODO: use inner() with a diagonal matrix\n    pass\n\nprint(inner([1, 2], [3, -1], [[2, 1], [1, 2]]), weighted_similarity([3, 1], [1, -1], [1, 4]))",
                     "solution": "import numpy as np\n\ndef inner(x, y, A):\n    return float(np.asarray(x, dtype=float) @ np.asarray(A, dtype=float) @ np.asarray(y, dtype=float))\n\ndef weighted_similarity(x, y, weights):\n    return inner(x, y, np.diag(weights))\n\nprint(inner([1, 2], [3, -1], [[2, 1], [1, 2]]), weighted_similarity([3, 1], [1, -1], [1, 4]))",
                     "expected": "7.0 -1.0",
                     "tests": "import numpy as np\nassert inner([1, 2], [3, -1], [[2, 1], [1, 2]]) == 7.0\nassert isinstance(inner([1, 0], [0, 1], np.eye(2)), float)\nassert inner([1, 2, 3], [4, -1, 2], np.eye(3)) == 8.0, 'A = I gives the dot product'\nassert weighted_similarity([3, 1], [1, -1], [1, 4]) == -1.0\nassert weighted_similarity([3, 1], [1, -1], [1, 1]) == 2.0\nrng = np.random.default_rng(0)\nA = np.array([[2.0, 1], [1, 2]]); x, y = rng.normal(size=2), rng.normal(size=2)\nassert np.isclose(inner(x, y, A), inner(y, x, A)), 'symmetric A gives a symmetric inner product'",
                     "hints": ["`np.asarray(x) @ np.asarray(A) @ np.asarray(y)`.", "Wrap the result in `float(...)`.", "`np.diag(weights)` builds the diagonal matrix."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `is_positive_definite(A)` that returns `True` only for symmetric positive definite matrices. Use `np.linalg.eigvalsh` (eigenvalues of a symmetric matrix): positive definite means every eigenvalue is $> 0$. Eigenvalues come in A3; for now, treat this as a tool.",
                     "initialCode": "import numpy as np\n\ndef is_positive_definite(A, tol=1e-10):\n    # TODO: square? symmetric? all eigenvalues > tol?\n    pass\n\nprint(is_positive_definite([[2, 1], [1, 2]]), is_positive_definite([[1, 2], [2, 1]]))",
                     "solution": "import numpy as np\n\ndef is_positive_definite(A, tol=1e-10):\n    A = np.asarray(A, dtype=float)\n    if A.ndim != 2 or A.shape[0] != A.shape[1]:\n        return False\n    if not np.allclose(A, A.T):\n        return False\n    return bool(np.linalg.eigvalsh(A).min() > tol)\n\nprint(is_positive_definite([[2, 1], [1, 2]]), is_positive_definite([[1, 2], [2, 1]]))",
                     "expected": "True False",
                     "tests": "import numpy as np\nassert is_positive_definite([[2, 1], [1, 2]]) is True\nassert is_positive_definite([[1, 2], [2, 1]]) is False, 'positive entries are not enough'\nassert is_positive_definite([[1, 0], [0, 0]]) is False, 'semidefinite is not enough'\nassert is_positive_definite([[2, 1], [0, 2]]) is False, 'must be symmetric'\nassert is_positive_definite(np.ones((2, 3))) is False, 'must be square'\nX = np.random.default_rng(1).normal(size=(6, 3))\nassert is_positive_definite(X.T @ X) is True, 'X^T X with independent columns is positive definite'",
                     "hints": ["Check `A.shape[0] == A.shape[1]` and `np.allclose(A, A.T)` first.", "`np.linalg.eigvalsh(A).min() > tol`.", "Return a plain `bool`."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Which property is NOT required of an inner product?",
                     "options": ["Bilinear", "Symmetric", "Positive definite", "$\\langle\\mathbf{x}, \\mathbf{y}\\rangle \\geq 0$ for all $\\mathbf{x}, \\mathbf{y}$"], "correctAnswer": 3,
                     "explanation": "Inner products of different vectors can be negative (vectors pointing apart). Only $\\langle\\mathbf{x}, \\mathbf{x}\\rangle$ must be positive for $\\mathbf{x} \\neq \\mathbf{0}$."},
                    {"id": "pcon-2", "question": "Two vectors are orthogonal under the dot product. Are they orthogonal under every inner product?",
                     "options": ["Yes, always", "No: orthogonality depends on the inner product", "Only in $\\mathbb{R}^2$", "Only if they're unit vectors"], "correctAnswer": 1,
                     "explanation": "$\\mathbf{e}_1, \\mathbf{e}_2$ have dot product 0 but $\\langle\\mathbf{e}_1, \\mathbf{e}_2\\rangle_A = 1$ for $A = \\begin{bmatrix} 2 & 1 \\\\ 1 & 2 \\end{bmatrix}$."},
                    {"id": "pcon-3", "question": "Why is a positive definite matrix always invertible?",
                     "options": ["Its entries are positive", "If $A\\mathbf{x} = \\mathbf{0}$ then $\\mathbf{x}^\\top A\\mathbf{x} = 0$, which forces $\\mathbf{x} = \\mathbf{0}$", "It's symmetric", "It's diagonal"], "correctAnswer": 1,
                     "explanation": "So the null space is $\\{\\mathbf{0}\\}$, and a square matrix with trivial null space is invertible."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which symmetric matrices define an inner product $\\mathbf{x}^\\top A\\mathbf{y}$ on $\\mathbb{R}^2$? (Select all.)",
             "options": ["$\\begin{bmatrix} 3 & 0 \\\\ 0 & 1 \\end{bmatrix}$", "$\\begin{bmatrix} 1 & 3 \\\\ 3 & 1 \\end{bmatrix}$", "$\\begin{bmatrix} 2 & -1 \\\\ -1 & 2 \\end{bmatrix}$", "$\\begin{bmatrix} 0 & 0 \\\\ 0 & 1 \\end{bmatrix}$", "$\\begin{bmatrix} 5 & 2 \\\\ 2 & 1 \\end{bmatrix}$"],
             "correctAnswer": [0, 2, 4],
             "explanation": "Use $a > 0$, $ad - b^2 > 0$: $3$ ✓; $1 - 9 < 0$ ✗; $4 - 1 = 3$ ✓; $a = 0$ ✗; $5 - 4 = 1$ ✓."},
            {"id": "q2", "type": "true-false", "dimension": "Theory",
             "question": "If every entry of a symmetric matrix is positive, the matrix is positive definite.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: $\\begin{bmatrix} 1 & 2 \\\\ 2 & 1 \\end{bmatrix}$ gives $-2$ at $(1, -1)$."},
            {"id": "q3", "type": "numerical", "dimension": "Numerical",
             "question": "Compute $(2, -1, 3) \\cdot (1, 4, 2)$.",
             "correctAnswer": "4",
             "explanation": "$2 - 4 + 6 = 4$."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "With $A = \\begin{bmatrix} 1 & 0 \\\\ 0 & 2 \\end{bmatrix}$, compute $\\langle (1, 2), (3, 0) \\rangle_A$.",
             "correctAnswer": "3",
             "explanation": "$1 \\cdot 1 \\cdot 3 + 2 \\cdot 2 \\cdot 0 = 3$."},
            {"id": "q5", "type": "mcq", "dimension": "Theory",
             "question": "Which matrix is positive definite?",
             "options": ["$\\begin{bmatrix} 3 & 4 \\\\ 4 & 5 \\end{bmatrix}$", "$\\begin{bmatrix} 4 & 2 \\\\ 2 & 3 \\end{bmatrix}$", "$\\begin{bmatrix} -1 & 0 \\\\ 0 & 2 \\end{bmatrix}$", "$\\begin{bmatrix} 1 & 1 \\\\ 1 & 1 \\end{bmatrix}$"], "correctAnswer": 1,
             "explanation": "$4 > 0$ and $12 - 4 = 8 > 0$. The first has $15 - 16 < 0$, the third a negative diagonal, the last determinant 0."},
            {"id": "q6", "type": "matrix", "dimension": "Numerical", "rows": 2, "cols": 2,
             "question": "An inner product on $\\mathbb{R}^2$ has $\\langle\\mathbf{e}_1, \\mathbf{e}_1\\rangle = 5$, $\\langle\\mathbf{e}_1, \\mathbf{e}_2\\rangle = -2$, $\\langle\\mathbf{e}_2, \\mathbf{e}_2\\rangle = 1$. Write its matrix $A$.",
             "correctAnswer": [[5, -2], [-2, 1]],
             "explanation": "$A_{ij} = \\langle\\mathbf{e}_i, \\mathbf{e}_j\\rangle$, and symmetry fills in $A_{21} = A_{12}$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This similarity function should give $\\mathbf{x}^\\top A\\mathbf{y}$ but returns a matrix instead of a number. What's the fix?",
             "code": "import numpy as np\ndef sim(x, y, A):\n    return x * A * y     # x, y are 1-D arrays, A is 2-D\nprint(sim(np.array([1, 2]), np.array([3, -1]), np.array([[2, 1], [1, 2]])))",
             "options": ["Use `x @ A @ y`: `*` multiplies entry by entry (with broadcasting), it isn't matrix multiplication", "Use `np.dot(x, y) * A`", "Transpose `A`", "Use `sum(x * y)`"], "correctAnswer": 0,
             "explanation": "`*` is element-wise and broadcasts into a 2 × 2 array. `@` does the matrix products: `x @ A @ y` = 7."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "A recommender scores (user, item) pairs as the dot product of their embeddings. A user's embedding is $(2, 0)$; item P is $(1, 3)$, item Q is $(-1, 4)$. What does the model think?",
             "options": ["The user likes Q more", "The user likes P (score 2) and dislikes Q (score −2)", "Both scores are equal", "Dot products can't compare items"], "correctAnswer": 1,
             "explanation": "$(2, 0) \\cdot (1, 3) = 2$ and $(2, 0) \\cdot (-1, 4) = -2$. Only the first coordinate matters for this user, and Q points against it."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps to decide whether $\\langle\\mathbf{x}, \\mathbf{y}\\rangle = ax_1y_1 + b(x_1y_2 + x_2y_1) + dx_2y_2$ is an inner product.",
             "items": ["Check $ad - b^2 > 0$", "Write the matrix $\\begin{bmatrix} a & b \\\\ b & d \\end{bmatrix}$", "Conclude: inner product exactly when both checks pass", "Check $a > 0$"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Matrix, then the two conditions, then the verdict."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"What is an inner product, and why would you ever use one other than the dot product?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Defines it: bilinear, symmetric, positive definite (gives lengths and angles)",
                               "Says that on $\\mathbb{R}^n$ it's $\\mathbf{x}^\\top A\\mathbf{y}$ with $A$ symmetric positive definite",
                               "Gives a reason: weighting features, Mahalanobis distance / feature scales, or kernels changing what 'similar' means"],
             "explanation": "Definition, the matrix form, and a concrete use."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Build an inner-product toolkit.** Meena wants to compare customers' baskets (kg of tea, snacks, sweets), but she cares about some categories more than others, so she needs her own inner product. Before trusting any matrix as a \"similarity\", your code has to check it.\n\n1. `inner(x, y, A)` and `gram_matrix(vectors, A)`: every pairwise inner product in one table.\n2. `is_inner_product(A)`: square, symmetric and positive definite (you may use `np.linalg.eigvalsh`).\n3. `witness(A)`: for a symmetric matrix that is **not** positive definite, return proof: a nonzero $\\mathbf{x}$ with $\\mathbf{x}^\\top A\\mathbf{x} \\leq 0$. Raise `ValueError` if $A$ is positive definite. (Hint: `np.linalg.eigh` returns eigenvectors; the one for the smallest eigenvalue works.)",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Inner products and Gram matrices", "description": "Compute $\\mathbf{x}^\\top A\\mathbf{y}$ and the table of all pairwise inner products.", "tests": M1_TESTS},
                {"id": "m2", "title": "Is it really an inner product?", "description": "Accept only square, symmetric, positive definite matrices.", "tests": M2_TESTS},
                {"id": "m3", "title": "Prove it isn't", "description": "For a bad matrix, find a nonzero vector with $\\mathbf{x}^\\top A\\mathbf{x} \\leq 0$.", "tests": M3_TESTS},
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
