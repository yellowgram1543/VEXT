"""
Generates A2.5 "Orthogonal Projections" (MML ch. 3.8, written in our own words).

Run from the repo root:
    python3 scripts/content/analytic-geometry/a2_5_projections.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "analytic-geometry", "chapters", "05-orthogonal-projections.json")

PURPLE, DARK, ORANGE, BLUE = "#7B287D", "#330C2F", "#E07A5F", "#3D8BFD"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def proj_line(x, b):
    x, b = np.asarray(x, float), np.asarray(b, float)
    return (b @ x) / (b @ b) * b


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
X, B = np.array([1.0, 3.0]), np.array([2.0, 1.0])
assert np.allclose(proj_line(X, B), [2, 1])
R = X - proj_line(X, B)
assert np.allclose(R, [-1, 2]) and np.isclose(R @ B, 0) and np.isclose(R @ R, 5)
assert np.allclose(proj_line([3, 1], [1, 1]), [2, 2])                          # fill-step, pm-1
P_line = np.outer(B, B) / (B @ B)
assert np.allclose(P_line * 5, [[4, 2], [2, 1]]) and np.allclose(P_line @ P_line, P_line)
assert np.allclose(np.outer([1, 1], [1, 1]) / 2, [[0.5, 0.5], [0.5, 0.5]])     # quick check
assert np.allclose(np.outer([1, 2], [1, 2]) / 5, [[0.2, 0.4], [0.4, 0.8]])     # pm-3

# Projection onto the plane span{(1,1,0), (0,1,1)} of x = (6,0,0)
BP = np.array([[1, 0], [1, 1], [0, 1]], dtype=float)
lam = np.linalg.solve(BP.T @ BP, BP.T @ np.array([6.0, 0, 0]))
assert np.allclose(BP.T @ BP, [[2, 1], [1, 2]]) and np.allclose(lam, [4, -2])
PX = BP @ lam
assert np.allclose(PX, [4, 2, -2]) and np.allclose(np.array([6, 0, 0]) - PX, [2, -2, 2])
# Same via the orthonormal basis from A2.4
U1, U2 = np.array([1, 1, 0]) / math.sqrt(2), np.array([-1, 1, 2]) / math.sqrt(6)
assert np.isclose(U1 @ U2, 0) and np.isclose(U2 @ np.array([1, -1, 1]), 0)
assert np.allclose((6 * U1[0]) * U1, [3, 3, 0]) and np.allclose((6 * U2[0]) * U2, [1, -1, -2])
Pplane = np.outer(U1, U1) + np.outer(U2, U2)
assert np.allclose(Pplane, BP @ np.linalg.inv(BP.T @ BP) @ BP.T) and np.isclose(np.trace(Pplane), 2)

# Least squares: Meena's cups sold (dozens) on days 1-4
T = np.array([1, 2, 3, 4.0])
Y = np.array([2, 3, 5, 6.0])
A = np.column_stack([np.ones(4), T])
assert np.allclose(A.T @ A, [[4, 10], [10, 30]]) and np.allclose(A.T @ Y, [16, 47])
coef = np.linalg.solve(A.T @ A, A.T @ Y)
assert np.allclose(coef, [0.5, 1.4])
RES = Y - A @ coef
assert np.allclose(A @ coef, [1.9, 3.3, 4.7, 6.1]) and np.allclose(RES, [0.1, -0.3, 0.3, -0.1])
assert np.allclose(A.T @ RES, 0)
assert np.isclose(0.5 + 1.4 * 5, 7.5)                                          # q6

# pm-4: points (0,1), (1,2), (2,2): slope 0.5
A4 = np.column_stack([np.ones(3), [0, 1, 2.0]])
assert np.allclose(np.linalg.solve(A4.T @ A4, A4.T @ np.array([1, 2, 2.0])), [7 / 6, 0.5])
# q2, q4
assert np.allclose(proj_line([4, 2], [1, 1]), [3, 3])
assert np.isclose(np.sum((np.array([2, 0]) - proj_line([2, 0], [1, 1])) ** 2), 2)
# Oblique (non-orthogonal) idempotent
OB = np.array([[1, 1], [0, 0]])
assert np.allclose(OB @ OB, OB) and not np.allclose(OB, OB.T)

# Code trace
TRACE_CODE = """x = (1, 3)
b = (2, 1)
lam = (b[0]*x[0] + b[1]*x[1]) / (b[0]*b[0] + b[1]*b[1])
p = (lam*b[0], lam*b[1])
r = (x[0] - p[0], x[1] - p[1])
check = r[0]*b[0] + r[1]*b[1]"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": {k: (list(v) if isinstance(v, tuple) else v) for k, v in ns.items()}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[2]["vars"]["lam"] == 1.0 and TRACE[3]["vars"]["p"] == [2.0, 1.0] and TRACE[5]["vars"]["check"] == 0.0
TRACE[2]["note"] = "λ = (b·x)/(b·b) = 5/5 = 1: how many copies of b."
TRACE[4]["note"] = "The residual: what's left of x after removing its shadow."
TRACE[5]["note"] = "r·b = −2 + 2 = 0: the residual is orthogonal to the line. ✓"

CODE_P = """import numpy as np

b = np.array([2.0, 1.0])
P = np.outer(b, b) / (b @ b)          # projection onto the line through b
x = np.array([1.0, 3.0])

print('P =', (5 * P).tolist(), '/ 5')
print('P x =', (P @ x).tolist())
print('P @ P == P:', np.allclose(P @ P, P))
print('symmetric:', np.allclose(P, P.T))
print('rank:', np.linalg.matrix_rank(P))
print('residual . b =', (x - P @ x) @ b)"""

CODE_LS = """import numpy as np

days = np.array([1, 2, 3, 4.0])
cups = np.array([2, 3, 5, 6.0])              # dozens of cups sold
A = np.column_stack([np.ones(4), days])      # columns: intercept, slope

c1 = np.linalg.solve(A.T @ A, A.T @ cups)            # normal equations
c2 = np.linalg.lstsq(A, cups, rcond=None)[0]          # library solver
Q, R = np.linalg.qr(A)
c3 = np.linalg.solve(R, Q.T @ cups)                   # QR: R c = Q^T y

print('normal equations:', np.round(c1, 6).tolist())
print('lstsq:           ', np.round(c2, 6).tolist())
print('QR:              ', np.round(c3, 6).tolist())
r = cups - A @ c1
print('residuals:', np.round(r, 6).tolist())
print('A^T r =', (np.round(A.T @ r, 10) + 0).tolist())"""

OUT_P, OUT_LS = run(CODE_P), run(CODE_LS)
assert "P x = [2.0, 1.0]" in OUT_P and "rank: 1" in OUT_P
assert "normal equations: [0.5, 1.4]" in OUT_LS and "QR:               [0.5, 1.4]" in OUT_LS

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np

def project_onto_line(x, b):
    # TODO: (b.x / b.b) b
    pass

def projection_matrix(B):
    # TODO: P = B (B^T B)^{-1} B^T for a matrix B with independent columns
    pass

def least_squares(A, y):
    # TODO: solve the normal equations A^T A c = A^T y.
    # Raise ValueError if the columns of A are dependent (rank < number of columns).
    pass

def back_substitute(R, z):
    # TODO: solve R c = z for an upper-triangular R, from the last row upwards (no np.linalg.solve)
    pass

def least_squares_qr(A, y):
    # TODO: A = QR (you may use np.linalg.qr), then solve R c = Q^T y with back_substitute
    pass

days = np.array([1, 2, 3, 4.0]); cups = np.array([2, 3, 5, 6.0])
A = np.column_stack([np.ones(4), days])
print(least_squares(A, cups))
'''

M1_TESTS = """import numpy as np
assert np.allclose(project_onto_line(np.array([1.0, 3]), np.array([2.0, 1])), [2, 1])
assert np.allclose(project_onto_line(np.array([3.0, 1]), np.array([1.0, 1])), [2, 2])
x = np.array([1.0, 3]); b = np.array([2.0, 1])
assert np.isclose((x - project_onto_line(x, b)) @ b, 0), 'the residual must be orthogonal to the line'
B = np.array([[1.0, 0], [1, 1], [0, 1]])
P = projection_matrix(B)
assert P.shape == (3, 3)
assert np.allclose(P @ np.array([6.0, 0, 0]), [4, 2, -2])
assert np.allclose(P @ P, P), 'projecting twice changes nothing'
assert np.allclose(P, P.T), 'orthogonal projections are symmetric'
assert np.allclose(P @ B, B), 'vectors already in the subspace stay put'"""

M2_TESTS = """import numpy as np
days = np.array([1, 2, 3, 4.0]); cups = np.array([2, 3, 5, 6.0])
A = np.column_stack([np.ones(4), days])
c = least_squares(A, cups)
assert np.allclose(c, [0.5, 1.4]), 'best line: 0.5 + 1.4 t'
assert np.allclose(A.T @ (cups - A @ c), 0), 'residual orthogonal to every column'
rng = np.random.default_rng(1)
X = rng.normal(size=(30, 3)); y = rng.normal(size=30)
assert np.allclose(least_squares(X, y), np.linalg.lstsq(X, y, rcond=None)[0])
Xbad = np.column_stack([days, 2 * days])
try:
    least_squares(Xbad, cups)
    raise AssertionError('collinear columns make A^T A singular: raise ValueError')
except ValueError:
    pass"""

M3_TESTS = """import numpy as np
R = np.array([[2.0, 1, -1], [0, 3, 2], [0, 0, 4]]); c_true = np.array([1.0, -2, 0.5])
assert np.allclose(back_substitute(R, R @ c_true), c_true)
days = np.array([1, 2, 3, 4.0]); cups = np.array([2, 3, 5, 6.0])
A = np.column_stack([np.ones(4), days])
assert np.allclose(least_squares_qr(A, cups), [0.5, 1.4])
rng = np.random.default_rng(4)
X = rng.normal(size=(50, 4)); y = rng.normal(size=50)
assert np.allclose(least_squares_qr(X, y), np.linalg.lstsq(X, y, rcond=None)[0])
t = np.linspace(0, 1, 40)
V = np.column_stack([t ** k for k in range(10)])
w = np.arange(1.0, 11)
yv = V @ w
err_qr = np.linalg.norm(least_squares_qr(V, yv) - w)
assert err_qr < 1e-3, 'QR stays accurate on an ill-conditioned problem'"""

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "ag-projections",
    "slug": "05-orthogonal-projections",
    "title": "Orthogonal Projections",
    "glossary": [
        {"term": "projection", "definition": "A linear map $\\pi$ with $\\pi \\circ \\pi = \\pi$: applying it twice is the same as once. Its matrix satisfies $P^2 = P$ (idempotent)."},
        {"term": "orthogonal projection", "definition": "The projection onto a subspace $U$ whose residual $\\mathbf{x} - \\pi(\\mathbf{x})$ is orthogonal to $U$. It gives the point of $U$ closest to $\\mathbf{x}$; its matrix is symmetric.", "latex": "\\pi_U"},
        {"term": "projection matrix", "definition": "The matrix of an orthogonal projection. Onto the column space of $B$ (independent columns): $P = B(B^\\top B)^{-1}B^\\top$; onto a line through $\\mathbf{b}$: $P = \\mathbf{b}\\mathbf{b}^\\top / \\mathbf{b}^\\top\\mathbf{b}$.", "latex": "P"},
        {"term": "residual", "definition": "What's left after projecting: $\\mathbf{x} - \\pi(\\mathbf{x})$. For an orthogonal projection it is orthogonal to the subspace, and its length is the distance from $\\mathbf{x}$ to the subspace."},
        {"term": "normal equations", "definition": "$A^\\top A\\hat{\\mathbf{c}} = A^\\top\\mathbf{y}$: the equations for the least-squares solution, saying the residual is orthogonal to every column of $A$."},
        {"term": "least squares", "definition": "Choosing $\\hat{\\mathbf{c}}$ to minimise $\\lVert A\\mathbf{c} - \\mathbf{y}\\rVert^2$ when $A\\mathbf{c} = \\mathbf{y}$ has no exact solution. Geometrically: $A\\hat{\\mathbf{c}}$ is the projection of $\\mathbf{y}$ onto the column space of $A$."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "The Shortest Path to the Road",
                 "content": "Meena's stall sits a little way off a straight highway, and she wants to lay the shortest possible path to it. Any surveyor will tell her: walk at a **right angle** to the road. The spot where her path meets the highway is the **projection** of the stall onto the road, the closest point on it, and the path itself is the **residual**.\n\nThe same idea, in more dimensions, answers a question Meena cares about much more: her daily sales don't lie exactly on a straight line, so which line is *closest* to them? That's least squares, and it's nothing more than a projection."},
                {"id": "u-def", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Projection)",
                          "body": "A linear map $\\pi: V \\to U$ onto a subspace $U$ is a **[[projection]]** if $\\pi \\circ \\pi = \\pi$: projecting twice changes nothing. Its matrix satisfies $P^2 = P$.\n\nIt is an **[[orthogonal projection]]** if, in addition, the **[[residual]]** $\\mathbf{x} - \\pi(\\mathbf{x})$ is orthogonal to $U$. That's the \"walk at a right angle\" rule, and it's the kind we use almost always."}},
                {"id": "u-line-derive", "type": "worked-example", "title": "Deriving the projection onto a line",
                 "data": [
                     {"label": "Set up", "content": "The line is all multiples of a nonzero $\\mathbf{b}$, so the projection is $\\pi(\\mathbf{x}) = \\lambda\\mathbf{b}$ for some number $\\lambda$."},
                     {"label": "Orthogonality condition", "content": "The residual must be orthogonal to $\\mathbf{b}$: $\\langle\\mathbf{x} - \\lambda\\mathbf{b}, \\mathbf{b}\\rangle = 0$, i.e. $\\langle\\mathbf{x}, \\mathbf{b}\\rangle - \\lambda\\langle\\mathbf{b}, \\mathbf{b}\\rangle = 0$."},
                     {"label": "Solve", "content": "$\\lambda = \\dfrac{\\mathbf{b}^\\top\\mathbf{x}}{\\mathbf{b}^\\top\\mathbf{b}}$, so $\\pi(\\mathbf{x}) = \\dfrac{\\mathbf{b}^\\top\\mathbf{x}}{\\mathbf{b}^\\top\\mathbf{b}}\\,\\mathbf{b}$."},
                     {"label": "As a matrix", "content": "Since $(\\mathbf{b}^\\top\\mathbf{x})\\mathbf{b} = \\mathbf{b}\\mathbf{b}^\\top\\mathbf{x}$, the **[[projection matrix]]** is $P = \\dfrac{\\mathbf{b}\\mathbf{b}^\\top}{\\mathbf{b}^\\top\\mathbf{b}}$. If $\\lVert\\mathbf{b}\\rVert = 1$ it's just $\\mathbf{b}\\mathbf{b}^\\top$, the \"shadow\" from Gram–Schmidt."}],
                 "meta": {"insight": "Every projection formula in this chapter comes from the same single condition: the residual is orthogonal to whatever you project onto."}},
                {"id": "u-we-line", "type": "worked-example", "title": "A concrete projection",
                 "data": [
                     {"label": "Data", "content": "Project $\\mathbf{x} = (1, 3)$ onto the line through $\\mathbf{b} = (2, 1)$."},
                     {"label": "λ", "content": "$\\mathbf{b}^\\top\\mathbf{x} = 2 + 3 = 5$ and $\\mathbf{b}^\\top\\mathbf{b} = 5$, so $\\lambda = 1$ and $\\pi(\\mathbf{x}) = (2, 1)$."},
                     {"label": "Residual", "content": "$\\mathbf{x} - \\pi(\\mathbf{x}) = (-1, 2)$, and $(-1, 2) \\cdot (2, 1) = 0$ ✓"},
                     {"label": "Distance", "content": "The distance from $\\mathbf{x}$ to the line is the residual's length, $\\sqrt{1 + 4} = \\sqrt5$."}],
                 "meta": {"insight": "Projection gives you the closest point and the distance in one go."}},
                {"id": "u-viz-line", "type": "visualizer", "title": "x = (1, 3) projected onto the line through (2, 1); the residual (dashed) meets the line at a right angle",
                 "data": {"lens": "geometry", "visualizerData": {
                     "range": {"x": [-1, 4], "y": [-1, 4]},
                     "lines": [{"m": 0.5, "c": 0, "color": PURPLE}],
                     "vectors": [{"x": 1, "y": 3, "label": "x", "color": DARK, "width": 3},
                                 {"x": 2, "y": 1, "label": "π(x)", "color": PURPLE, "width": 3}],
                     "segments": [{"from": [2, 1], "to": [1, 3], "color": ORANGE, "dashed": True, "label": "residual"}]}}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: project onto a line",
                 "data": {"steps": [
                     {"content": "Project $\\mathbf{x} = (3, 1)$ onto the line through $\\mathbf{b} = (1, 1)$."},
                     {"content": "$\\mathbf{b}^\\top\\mathbf{x} = 3 + 1 = 4$ and $\\mathbf{b}^\\top\\mathbf{b} = 2$."},
                     {"blank": True, "prompt": "So $\\lambda = \\;?$", "format": "numeric", "answer": "2"},
                     {"content": "$\\pi(\\mathbf{x}) = 2\\,(1, 1) = (2, 2)$, residual $(1, -1)$, and $(1, -1) \\cdot (1, 1) = 0$ ✓"}],
                     "explanation": "$4 / 2 = 2$."}},
                {"id": "u-closest", "type": "callout",
                 "data": {"variant": "theorem", "label": "Theorem (The projection is the closest point)",
                          "body": "For the orthogonal projection $\\pi_U$ onto a subspace $U$ and any $\\mathbf{u} \\in U$,\n\n$$\\lVert\\mathbf{x} - \\mathbf{u}\\rVert^2 = \\lVert\\mathbf{x} - \\pi_U(\\mathbf{x})\\rVert^2 + \\lVert\\pi_U(\\mathbf{x}) - \\mathbf{u}\\rVert^2 \\;\\geq\\; \\lVert\\mathbf{x} - \\pi_U(\\mathbf{x})\\rVert^2.$$\n\nSo no point of $U$ is closer to $\\mathbf{x}$ than $\\pi_U(\\mathbf{x})$.",
                          "proof": "Write $\\mathbf{x} - \\mathbf{u} = (\\mathbf{x} - \\pi_U(\\mathbf{x})) + (\\pi_U(\\mathbf{x}) - \\mathbf{u})$. The first part is orthogonal to $U$; the second lies in $U$. So they're orthogonal, and Pythagoras ($\\lVert\\mathbf{a} + \\mathbf{c}\\rVert^2 = \\lVert\\mathbf{a}\\rVert^2 + \\lVert\\mathbf{c}\\rVert^2$ for $\\mathbf{a} \\perp \\mathbf{c}$, from expanding the inner product) gives the equation."}},
                {"id": "u-subspace", "type": "callout",
                 "data": {"variant": "theorem", "label": "Projection onto a subspace",
                          "body": "Let $U$ be spanned by the independent columns of $B \\in \\mathbb{R}^{n \\times k}$. The projection is $\\pi_U(\\mathbf{x}) = B\\boldsymbol{\\lambda}$, and the residual must be orthogonal to **every** column: $B^\\top(\\mathbf{x} - B\\boldsymbol{\\lambda}) = \\mathbf{0}$. That gives\n\n$$B^\\top B\\,\\boldsymbol{\\lambda} = B^\\top\\mathbf{x}, \\qquad P = B(B^\\top B)^{-1}B^\\top.$$\n\n$B^\\top B$ is invertible because the columns are independent (it's positive definite, A2.2). With $k = 1$ this is exactly the line formula. If the columns are **orthonormal**, $B^\\top B = I$ and simply $P = BB^\\top$."}},
                {"id": "u-we-plane", "type": "worked-example", "title": "Projecting onto a plane in R³",
                 "data": [
                     {"label": "Data", "content": "Project $\\mathbf{x} = (6, 0, 0)$ onto the plane spanned by $(1, 1, 0)$ and $(0, 1, 1)$, so $B = \\begin{bmatrix} 1 & 0 \\\\ 1 & 1 \\\\ 0 & 1 \\end{bmatrix}$."},
                     {"label": "Normal equations", "content": "$B^\\top B = \\begin{bmatrix} 2 & 1 \\\\ 1 & 2 \\end{bmatrix}$, $B^\\top\\mathbf{x} = (6, 0)$. Solving gives $\\boldsymbol{\\lambda} = (4, -2)$."},
                     {"label": "Projection", "content": "$\\pi(\\mathbf{x}) = 4(1, 1, 0) - 2(0, 1, 1) = (4, 2, -2)$."},
                     {"label": "Residual", "content": "$(6, 0, 0) - (4, 2, -2) = (2, -2, 2) = 2(1, -1, 1)$: a multiple of the plane's normal vector, found as its orthogonal complement in A2.4 ✓"}],
                 "meta": {"insight": "The residual always lands in the orthogonal complement $U^\\perp$. Every vector splits as (part in $U$) + (part in $U^\\perp$)."}},
                {"id": "u-props", "type": "callout",
                 "data": {"variant": "key-idea", "label": "How to recognise a projection matrix",
                          "body": "An orthogonal projection matrix $P$ is **idempotent** ($P^2 = P$) and **symmetric** ($P^\\top = P$). Its rank (and trace) equals the dimension of $U$. And $I - P$ is also an orthogonal projection: onto $U^\\perp$, giving the residual."}},
                {"id": "u-qc-matrix", "type": "quick-check",
                 "data": {"question": "Write the projection matrix onto the line through $(1, 1)$.",
                          "format": "matrix", "rows": 2, "cols": 2, "answer": [[0.5, 0.5], [0.5, 0.5]],
                          "explanation": "$\\mathbf{b}\\mathbf{b}^\\top / \\mathbf{b}^\\top\\mathbf{b} = \\begin{bmatrix} 1 & 1 \\\\ 1 & 1 \\end{bmatrix} / 2$. Check: it sends $(3, 1)$ to $(2, 2)$."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "$\\mathbf{y}$ already lies in the subspace $U$. What is its projection onto $U$?",
                 "data": {"options": ["$\\mathbf{0}$", "$\\mathbf{y}$ itself", "Something shorter than $\\mathbf{y}$"],
                          "answer": "$\\mathbf{y}$ itself.",
                          "explanation": "The closest point of $U$ to $\\mathbf{y}$ is $\\mathbf{y}$, with residual $\\mathbf{0}$. That's also why $P^2 = P$: after one projection you're already in $U$."}},
                {"id": "u-ls", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Least squares is a projection",
                          "body": "When $A\\mathbf{c} = \\mathbf{y}$ has no solution ($\\mathbf{y}$ is not in the column space of $A$), the best we can do is make $A\\mathbf{c}$ as close to $\\mathbf{y}$ as possible. By the closest-point theorem, that's the projection of $\\mathbf{y}$ onto the column space. The residual $\\mathbf{y} - A\\hat{\\mathbf{c}}$ must be orthogonal to every column of $A$:\n\n$$A^\\top(\\mathbf{y} - A\\hat{\\mathbf{c}}) = \\mathbf{0} \\quad\\Longleftrightarrow\\quad A^\\top A\\,\\hat{\\mathbf{c}} = A^\\top\\mathbf{y}.$$\n\nThese are the **[[normal equations]]**, and $\\hat{\\mathbf{c}}$ minimises $\\lVert A\\mathbf{c} - \\mathbf{y}\\rVert^2$, the sum of squared errors. That's **[[least squares]]**: geometry, not calculus."}},
                {"id": "u-we-ls", "type": "worked-example", "title": "Meena's best sales line",
                 "data": [
                     {"label": "Data", "content": "Days $t = 1, 2, 3, 4$; dozens of cups sold $y = 2, 3, 5, 6$. Fit $y \\approx c + mt$: $A = \\begin{bmatrix} 1 & 1 \\\\ 1 & 2 \\\\ 1 & 3 \\\\ 1 & 4 \\end{bmatrix}$, unknowns $(c, m)$."},
                     {"label": "Normal equations", "content": "$A^\\top A = \\begin{bmatrix} 4 & 10 \\\\ 10 & 30 \\end{bmatrix}$, $A^\\top\\mathbf{y} = (16, 47)$."},
                     {"label": "Solve", "content": "Determinant $120 - 100 = 20$: $c = (30 \\cdot 16 - 10 \\cdot 47)/20 = 0.5$, $m = (4 \\cdot 47 - 10 \\cdot 16)/20 = 1.4$. Best line: $y = 0.5 + 1.4t$."},
                     {"label": "Check the residual", "content": "Predictions $1.9, 3.3, 4.7, 6.1$; residuals $0.1, -0.3, 0.3, -0.1$. They sum to 0 (orthogonal to the column of ones) and $\\sum t_i r_i = 0.1 - 0.6 + 0.9 - 0.4 = 0$ (orthogonal to the days column) ✓"}],
                 "meta": {"insight": "Tomorrow (day 5) the line predicts $0.5 + 1.4 \\cdot 5 = 7.5$ dozen."}},
                {"id": "u-viz-ls", "type": "visualizer", "title": "Least-squares line y = 0.5 + 1.4t with the residuals (orange)",
                 "data": {"lens": "geometry", "visualizerData": {
                     "range": {"x": [0, 5], "y": [0, 7]},
                     "lines": [{"m": 1.4, "c": 0.5, "color": PURPLE}],
                     "points": [{"x": 1, "y": 2, "color": DARK, "radius": 5}, {"x": 2, "y": 3, "color": DARK, "radius": 5},
                                {"x": 3, "y": 5, "color": DARK, "radius": 5}, {"x": 4, "y": 6, "color": DARK, "radius": 5}],
                     "segments": [{"from": [1, 2], "to": [1, 1.9], "color": ORANGE, "width": 4},
                                  {"from": [2, 3], "to": [2, 3.3], "color": ORANGE, "width": 4},
                                  {"from": [3, 5], "to": [3, 4.7], "color": ORANGE, "width": 4},
                                  {"from": [4, 6], "to": [4, 6.1], "color": ORANGE, "width": 4}]}}},
                {"id": "u-pitfall", "type": "pitfall",
                 "meta": {"misconception": "The normal equations always work: just compute $(A^\\top A)^{-1}A^\\top\\mathbf{y}$.",
                          "correction": "If two columns of $A$ are dependent (say \"price in rupees\" and \"price in paise\"), $A$ has rank below its column count, $A^\\top A$ is singular and the inverse doesn't exist: infinitely many coefficient vectors fit equally well. Fixes: drop the redundant column, add regularisation (ridge, B2.4), or use the pseudo-inverse (A3.5). Even when $A^\\top A$ is invertible, forming it squares the matrix's sensitivity to rounding errors, so serious solvers use QR instead (you'll do this in the Apply stage)."}},
                {"id": "u-counter", "type": "counterexample", "title": "Idempotent but not orthogonal",
                 "content": "$P = \\begin{bmatrix} 1 & 1 \\\\ 0 & 0 \\end{bmatrix}$ has $P^2 = P$, so it is a projection onto the $x$-axis. But it isn't symmetric: it sends $(0, 1)$ to $(1, 0)$, sliding along the direction $(1, -1)$ instead of dropping straight down.",
                 "meta": {"misconception": "Every matrix with $P^2 = P$ is an orthogonal projection.",
                          "correction": "$P^2 = P$ only makes it *a* projection (possibly oblique). It's orthogonal, giving the closest point, exactly when it is also symmetric."}},
                {"id": "u-compare", "type": "comparison",
                 "data": {"headers": ["Project onto…", "Coefficients", "Projection matrix"],
                          "items": [
                              ["a line through $\\mathbf{b}$", "$\\lambda = \\mathbf{b}^\\top\\mathbf{x} / \\mathbf{b}^\\top\\mathbf{b}$", "$\\mathbf{b}\\mathbf{b}^\\top / \\mathbf{b}^\\top\\mathbf{b}$"],
                              ["the column space of $B$", "$B^\\top B\\boldsymbol{\\lambda} = B^\\top\\mathbf{x}$", "$B(B^\\top B)^{-1}B^\\top$"],
                              ["a subspace with orthonormal basis $Q$", "$\\boldsymbol{\\lambda} = Q^\\top\\mathbf{x}$", "$QQ^\\top$"],
                              ["the complement $U^\\perp$", "—", "$I - P$"]]}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Gram–Schmidt and affine subspaces, revisited",
                 "content": "Gram–Schmidt (A2.4) is repeated projection: each step subtracts the projection of $\\mathbf{v}_k$ onto the span of the earlier vectors, which is $(I - P_{k-1})\\mathbf{v}_k$. And to project onto an **affine** subspace $L = \\mathbf{x}_0 + U$ (A1.8), shift it to the origin, project, and shift back: $\\pi_L(\\mathbf{x}) = \\mathbf{x}_0 + \\pi_U(\\mathbf{x} - \\mathbf{x}_0)$. That's how the distance from a point to a classifier's decision boundary is computed.",
                 "data": {"level": "optional"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**Linear regression is a projection.** The fitted values $\\hat{\\mathbf{y}} = A\\hat{\\mathbf{c}} = P\\mathbf{y}$ (statisticians call $P$ the *hat matrix*), and the residuals are orthogonal to every feature column, which is why residuals of a model with an intercept always average to zero. **PCA** compresses data by projecting it onto the top few principal directions ($QQ^\\top\\mathbf{x}$ with orthonormal $Q$). **Recommendation and retrieval** systems project embeddings onto subspaces to remove unwanted directions (e.g. debiasing word embeddings by projecting out a \"gender direction\"). And the distance from a point to an SVM's decision boundary is a projection onto its normal vector."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "A projection satisfies $P^2 = P$; an orthogonal projection also has its residual orthogonal to the subspace (equivalently $P^\\top = P$).",
                     "Onto a line: $\\pi(\\mathbf{x}) = \\dfrac{\\mathbf{b}^\\top\\mathbf{x}}{\\mathbf{b}^\\top\\mathbf{b}}\\mathbf{b}$, matrix $\\mathbf{b}\\mathbf{b}^\\top / \\mathbf{b}^\\top\\mathbf{b}$.",
                     "Onto a column space: $B^\\top B\\boldsymbol{\\lambda} = B^\\top\\mathbf{x}$, $P = B(B^\\top B)^{-1}B^\\top$; with orthonormal columns, $P = QQ^\\top$.",
                     "The orthogonal projection is the closest point in the subspace; the residual's length is the distance.",
                     "Least squares projects $\\mathbf{y}$ onto the column space of $A$: $A^\\top A\\hat{\\mathbf{c}} = A^\\top\\mathbf{y}$, residual orthogonal to every column.",
                     "Dependent columns make $A^\\top A$ singular; QR is the numerically safer way to solve least squares."],
                     "formulas": ["\\pi(\\mathbf{x}) = \\frac{\\mathbf{b}^\\top\\mathbf{x}}{\\mathbf{b}^\\top\\mathbf{b}}\\,\\mathbf{b}",
                                  "P = B(B^\\top B)^{-1}B^\\top",
                                  "A^\\top A\\,\\hat{\\mathbf{c}} = A^\\top\\mathbf{y}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-we-onb", "type": "worked-example", "title": "The same plane projection, with an orthonormal basis",
                 "data": [
                     {"label": "Orthonormal basis", "content": "Gram–Schmidt on $(1, 1, 0), (0, 1, 1)$ gives $\\mathbf{u}_1 = \\tfrac{1}{\\sqrt2}(1, 1, 0)$ and $\\mathbf{u}_2 = \\tfrac{1}{\\sqrt6}(-1, 1, 2)$ (from $\\mathbf{w}_2 = (0, 1, 1) - \\tfrac12(1, 1, 0)$, normalised)."},
                     {"label": "Coordinates are dot products", "content": "For $\\mathbf{x} = (6, 0, 0)$: $\\mathbf{x} \\cdot \\mathbf{u}_1 = \\tfrac{6}{\\sqrt2}$ and $\\mathbf{x} \\cdot \\mathbf{u}_2 = -\\tfrac{6}{\\sqrt6}$."},
                     {"label": "Add the shadows", "content": "$\\tfrac{6}{\\sqrt2}\\mathbf{u}_1 = (3, 3, 0)$ and $-\\tfrac{6}{\\sqrt6}\\mathbf{u}_2 = (1, -1, -2)$, so $\\pi(\\mathbf{x}) = (4, 2, -2)$ ✓, the same answer as before, with no system to solve."}],
                 "meta": {"insight": "With an orthonormal basis, projecting onto a subspace is just adding the projections onto each basis vector."}},
                {"id": "r-code-p", "type": "runnable-code", "title": "A projection matrix and its properties",
                 "data": {"code": CODE_P, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_P}},
                {"id": "r-trace", "type": "code-trace", "title": "Projecting onto a line, step by step",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 2, "variable": "lam", "answer": "1.0"}]}},
                {"id": "r-code-ls", "type": "runnable-code", "title": "Least squares three ways",
                 "data": {"code": CODE_LS, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_LS}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["Goal: project onto the plane spanned by $(1, 1, 0)$ and $(0, 1, 1)$.",
                                    "Put the spanning vectors in the columns of $B = \\begin{bmatrix} 1 & 0 \\\\ 1 & 1 \\\\ 0 & 1 \\end{bmatrix}$.",
                                    "The projection matrix is $P = BB^\\top$.",
                                    "So $P(6, 0, 0) = B\\,(6, 0) = (6, 6, 0)$."],
                          "errorLine": 2,
                          "explanation": "$P = BB^\\top$ only works for **orthonormal** columns. Here the columns aren't even orthogonal, so we need $P = B(B^\\top B)^{-1}B^\\top$, giving $(4, 2, -2)$. A quick sanity check would have caught it: $(6, 6, 0)$ is longer than $(6, 0, 0)$, and an orthogonal projection never makes a vector longer."}},
                {"id": "r-matching", "type": "matching", "title": "Match the property to the statement",
                 "data": {"left": ["$P^2 = P$", "$P^\\top = P$", "$I - P$", "$A^\\top(\\mathbf{y} - A\\hat{\\mathbf{c}}) = \\mathbf{0}$", "$\\operatorname{rank}(P)$"],
                          "right": ["projecting twice = projecting once", "the projection is orthogonal (closest point)", "projection onto the orthogonal complement", "the normal equations", "the dimension of the subspace"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "The five facts you'll use most about projection matrices."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Projection onto a line through $\\mathbf{b}$", "back": "$\\dfrac{\\mathbf{b}^\\top\\mathbf{x}}{\\mathbf{b}^\\top\\mathbf{b}}\\,\\mathbf{b}$."},
                     {"front": "Projection matrix onto the column space of $B$", "back": "$B(B^\\top B)^{-1}B^\\top$."},
                     {"front": "With orthonormal columns $Q$", "back": "$P = QQ^\\top$."},
                     {"front": "The one condition behind every formula", "back": "The residual is orthogonal to the subspace."},
                     {"front": "Normal equations", "back": "$A^\\top A\\hat{\\mathbf{c}} = A^\\top\\mathbf{y}$."},
                     {"front": "Why residuals of a regression with intercept sum to 0", "back": "They're orthogonal to the column of ones."},
                     {"front": "When do the normal equations fail?", "back": "Dependent columns: $A^\\top A$ is singular."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain why least squares is \"a projection\".",
                          "minChars": 80,
                          "modelAnswer": "Every vector $A\\mathbf{c}$ lies in the column space of $A$, so minimising $\\lVert A\\mathbf{c} - \\mathbf{y}\\rVert$ means finding the point of the column space closest to $\\mathbf{y}$. The closest point is the orthogonal projection of $\\mathbf{y}$ onto that space, where the residual is orthogonal to every column. Writing that condition down gives the normal equations $A^\\top A\\hat{\\mathbf{c}} = A^\\top\\mathbf{y}$.",
                          "rubric": ["$A\\mathbf{c}$ ranges over the column space of $A$", "The closest point is the orthogonal projection (residual ⟂ columns)", "This condition gives the normal equations"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Find the distance from $(4, 1)$ to the line through $(3, 4)$.",
                 "solution": "$\\lambda = (12 + 4)/25 = 0.64$, projection $(1.92, 2.56)$, residual $(2.08, -1.56)$, length $\\sqrt{4.3264 + 2.4336} = \\sqrt{6.76} = 2.6$."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "Why can an orthogonal projection never make a vector longer?",
                 "solution": "$\\mathbf{x} = P\\mathbf{x} + (\\mathbf{x} - P\\mathbf{x})$ with the two parts orthogonal, so $\\lVert\\mathbf{x}\\rVert^2 = \\lVert P\\mathbf{x}\\rVert^2 + \\lVert\\mathbf{x} - P\\mathbf{x}\\rVert^2 \\geq \\lVert P\\mathbf{x}\\rVert^2$."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "A dataset has columns \"height in cm\" and \"height in inches\". What goes wrong when fitting least squares with both, and why?",
                 "solution": "One column is a multiple of the other (× 2.54), so the columns are dependent, $A^\\top A$ is singular, and the normal equations have infinitely many solutions. Drop one column (or regularise)."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-matrix",
                     "question": "Project $(3, 1)$ onto the line through $(1, 1)$. Enter the projection as a column.",
                     "rows": 2, "cols": 1, "answer": [[2], [2]],
                     "hint": "$\\lambda = \\mathbf{b}^\\top\\mathbf{x} / \\mathbf{b}^\\top\\mathbf{b}$."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "What is the **squared** distance from $(1, 3)$ to the line through $(2, 1)$?",
                     "answer": "5", "hint": "The residual is $(-1, 2)$."},
                    {"id": "pm-3", "type": "math-matrix",
                     "question": "Write the projection matrix onto the line through $(1, 2)$.",
                     "rows": 2, "cols": 2, "answer": [[0.2, 0.4], [0.4, 0.8]],
                     "hint": "$\\mathbf{b}\\mathbf{b}^\\top / 5$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "Fit $y \\approx c + mt$ by least squares to the points $(0, 1), (1, 2), (2, 2)$. What is the slope $m$?",
                     "answer": "0.5", "hint": "$A^\\top A = \\begin{bmatrix} 3 & 3 \\\\ 3 & 5 \\end{bmatrix}$, $A^\\top\\mathbf{y} = (5, 6)$."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "$P$ is the orthogonal projection onto a plane in $\\mathbb{R}^3$. What is the trace of $P$?",
                     "answer": "2", "hint": "For a projection, trace = rank = dimension of the subspace."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `project_onto_line(x, b)` and `distance_to_line(x, b)` (the length of the residual).",
                     "initialCode": "import numpy as np\n\ndef project_onto_line(x, b):\n    # TODO: (b.x / b.b) b\n    pass\n\ndef distance_to_line(x, b):\n    # TODO: length of x minus its projection\n    pass\n\nprint(project_onto_line(np.array([1.0, 3]), np.array([2.0, 1])), round(distance_to_line(np.array([4.0, 1]), np.array([3.0, 4])), 4))",
                     "solution": "import numpy as np\n\ndef project_onto_line(x, b):\n    x, b = np.asarray(x, dtype=float), np.asarray(b, dtype=float)\n    return (b @ x) / (b @ b) * b\n\ndef distance_to_line(x, b):\n    return float(np.linalg.norm(np.asarray(x, dtype=float) - project_onto_line(x, b)))\n\nprint(project_onto_line(np.array([1.0, 3]), np.array([2.0, 1])), round(distance_to_line(np.array([4.0, 1]), np.array([3.0, 4])), 4))",
                     "expected": "[2. 1.] 2.6",
                     "tests": "import numpy as np\nassert np.allclose(project_onto_line([1, 3], [2, 1]), [2, 1])\nassert np.allclose(project_onto_line([3, 1], [1, 1]), [2, 2])\nassert np.isclose(distance_to_line([4, 1], [3, 4]), 2.6)\nassert np.isclose(distance_to_line([2, 4], [1, 2]), 0), 'a point on the line has distance 0'\nx = np.array([1.0, -2, 5]); b = np.array([2.0, 1, -1])\nassert np.isclose((x - project_onto_line(x, b)) @ b, 0), 'residual orthogonal to b'",
                     "hints": ["`(b @ x) / (b @ b) * b`.", "`np.linalg.norm(x - project_onto_line(x, b))`."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `fit_line(t, y)` returning `(c, m)` for the least-squares line $y \\approx c + mt$, by building $A$ and solving the normal equations with `np.linalg.solve`.",
                     "initialCode": "import numpy as np\n\ndef fit_line(t, y):\n    # TODO: A has a column of ones and a column of t; solve A^T A c = A^T y\n    pass\n\nprint(np.round(fit_line(np.array([1, 2, 3, 4.0]), np.array([2, 3, 5, 6.0])), 6))",
                     "solution": "import numpy as np\n\ndef fit_line(t, y):\n    t, y = np.asarray(t, dtype=float), np.asarray(y, dtype=float)\n    A = np.column_stack([np.ones_like(t), t])\n    c, m = np.linalg.solve(A.T @ A, A.T @ y)\n    return float(c), float(m)\n\nprint(np.round(fit_line(np.array([1, 2, 3, 4.0]), np.array([2, 3, 5, 6.0])), 6))",
                     "expected": "[0.5 1.4]",
                     "tests": "import numpy as np\nc, m = fit_line([1, 2, 3, 4], [2, 3, 5, 6])\nassert np.isclose(c, 0.5) and np.isclose(m, 1.4)\nc, m = fit_line([0, 1, 2], [1, 2, 2])\nassert np.isclose(m, 0.5) and np.isclose(c, 7 / 6)\nrng = np.random.default_rng(0)\nt = rng.uniform(0, 10, 50); y = 3 - 2 * t + rng.normal(0, 0.1, 50)\nc, m = fit_line(t, y)\nassert np.allclose([m, c], np.polyfit(t, y, 1)), 'matches np.polyfit'",
                     "hints": ["`A = np.column_stack([np.ones_like(t), t])`.", "`np.linalg.solve(A.T @ A, A.T @ y)`."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "What single condition determines the orthogonal projection onto a subspace?",
                     "options": ["The projection has length 1", "The residual is orthogonal to the subspace", "The projection is parallel to $\\mathbf{x}$", "The coefficients are positive"], "correctAnswer": 1,
                     "explanation": "Every formula in the chapter comes from writing \"residual ⟂ subspace\" as equations."},
                    {"id": "pcon-2", "question": "Why does fitting least squares with two identical feature columns fail with the normal equations?",
                     "options": ["Because $\\mathbf{y}$ is too long", "Because $A^\\top A$ becomes singular, so the coefficients aren't unique", "Because the residual can't be orthogonal", "It doesn't fail"], "correctAnswer": 1,
                     "explanation": "Dependent columns mean many coefficient vectors give the same fitted values; $A^\\top A$ has no inverse."},
                    {"id": "pcon-3", "question": "$Q$ has orthonormal columns. What is the projection onto its column space?",
                     "options": ["$Q^\\top Q$", "$QQ^\\top$", "$Q^{-1}$", "$I$"], "correctAnswer": 1,
                     "explanation": "$B(B^\\top B)^{-1}B^\\top$ with $B^\\top B = I$ becomes $QQ^\\top$. ($Q^\\top Q = I$ is a different, smaller matrix.)"},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "$P$ is the orthogonal projection onto a 2-dimensional subspace of $\\mathbb{R}^3$. Which statements are true? (Select all.)",
             "options": ["$P^2 = P$", "$P^\\top = P$", "$P$ is invertible", "$I - P$ is also an orthogonal projection", "$\\det P = 1$"],
             "correctAnswer": [0, 1, 3],
             "explanation": "Idempotent and symmetric; $I - P$ projects onto the complement. $P$ has rank 2 in $\\mathbb{R}^3$, so it isn't invertible and $\\det P = 0$."},
            {"id": "q2", "type": "matrix", "dimension": "Numerical", "rows": 2, "cols": 1,
             "question": "Project $(4, 2)$ onto the line through $(1, 1)$. Enter the projection as a column.",
             "correctAnswer": [[3], [3]],
             "explanation": "$\\lambda = 6/2 = 3$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "The least-squares residual $\\mathbf{y} - A\\hat{\\mathbf{c}}$ is orthogonal to every column of $A$.",
             "options": ["True", "False"], "correctAnswer": 0,
             "explanation": "True: that is exactly the normal equations $A^\\top(\\mathbf{y} - A\\hat{\\mathbf{c}}) = \\mathbf{0}$."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "What is the squared distance from $(2, 0)$ to the line through $(1, 1)$?",
             "correctAnswer": "2",
             "explanation": "Projection $(1, 1)$, residual $(1, -1)$, squared length 2."},
            {"id": "q5", "type": "mcq", "dimension": "Theory",
             "question": "Which equations give the least-squares solution of $A\\mathbf{c} \\approx \\mathbf{y}$?",
             "options": ["$A\\hat{\\mathbf{c}} = \\mathbf{y}$", "$A^\\top A\\hat{\\mathbf{c}} = A^\\top\\mathbf{y}$", "$AA^\\top\\hat{\\mathbf{c}} = \\mathbf{y}$", "$\\hat{\\mathbf{c}} = A^\\top\\mathbf{y}$"], "correctAnswer": 1,
             "explanation": "The normal equations. $A\\hat{\\mathbf{c}} = \\mathbf{y}$ usually has no solution, which is why we need least squares."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "Meena's least-squares line is $y = 0.5 + 1.4t$. What does it predict for day $t = 5$?",
             "correctAnswer": "7.5",
             "explanation": "$0.5 + 7 = 7.5$ dozen cups."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This regression crashes with `LinAlgError: Singular matrix`. What's the cause and fix?",
             "code": "import numpy as np\nprice_rs = np.array([10, 12, 15, 20.0])\nX = np.column_stack([np.ones(4), price_rs, 100 * price_rs])   # rupees and paise\ny = np.array([50, 44, 35, 22.0])\nc = np.linalg.inv(X.T @ X) @ X.T @ y",
             "options": ["The paise column is 100 × the rupee column, so the columns are dependent and $X^\\top X$ is singular: drop one (or regularise / use lstsq)", "`y` has the wrong length", "`np.linalg.inv` only works on 2 × 2 matrices", "The intercept column must be removed"], "correctAnswer": 0,
             "explanation": "Dependent columns: rank 2 with 3 columns. Remove the redundant feature, or use ridge / `np.linalg.lstsq`, which picks the minimum-norm solution."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "After fitting linear regression **with an intercept**, the residuals always sum to exactly 0 (up to rounding). Why?",
             "options": ["The intercept column of ones is a column of $A$, and the residual is orthogonal to it: $\\mathbf{1}^\\top\\mathbf{r} = 0$", "Because the model is unbiased", "Because positive and negative errors are equally likely", "It's a coincidence"], "correctAnswer": 0,
             "explanation": "Orthogonality to the ones column is literally \"the residuals sum to 0\". Without an intercept this no longer holds."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for projecting $\\mathbf{x}$ onto the column space of $B$.",
             "items": ["Compute $\\pi(\\mathbf{x}) = B\\boldsymbol{\\lambda}$", "Form $B^\\top B$ and $B^\\top\\mathbf{x}$", "Check that $\\mathbf{x} - \\pi(\\mathbf{x})$ is orthogonal to the columns of $B$", "Solve $B^\\top B\\boldsymbol{\\lambda} = B^\\top\\mathbf{x}$"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Form, solve, combine, check."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"Explain least squares geometrically. Where do the normal equations come from?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["$A\\mathbf{c}$ ranges over the column space; we want the point there closest to $\\mathbf{y}$",
                               "The closest point is the orthogonal projection: the residual is orthogonal to every column, giving $A^\\top A\\hat{\\mathbf{c}} = A^\\top\\mathbf{y}$",
                               "Mentions a caveat: collinear columns make $A^\\top A$ singular, or QR/lstsq is preferred numerically"],
             "explanation": "The geometric picture, the derivation, and a practical caveat."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Build a least-squares solver, the honest way.** Start from projections, derive the normal equations, then fix their weakness with QR.\n\n1. `project_onto_line(x, b)` and `projection_matrix(B)`.\n2. `least_squares(A, y)` via the normal equations, refusing dependent columns with `ValueError`. Fit Meena's sales line with it.\n3. `back_substitute(R, z)` for an upper-triangular $R$, and `least_squares_qr(A, y)`: with $A = QR$, solve $R\\mathbf{c} = Q^\\top\\mathbf{y}$. The last test fits a degree-9 polynomial, a badly conditioned problem where QR keeps its accuracy.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Projections", "description": "Onto a line and onto any column space, with the residual orthogonal.", "tests": M1_TESTS},
                {"id": "m2", "title": "Normal equations", "description": "Least squares by projection, and catch dependent columns.", "tests": M2_TESTS},
                {"id": "m3", "title": "Least squares with QR", "description": "Back substitution and a QR solver that stays accurate on hard problems.", "tests": M3_TESTS},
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
