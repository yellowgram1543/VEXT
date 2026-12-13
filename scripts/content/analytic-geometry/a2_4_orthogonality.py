"""
Generates A2.4 "Orthogonality" (MML ch. 3.4-3.6 and 3.8.3, written in our own words).

Run from the repo root:
    python3 scripts/content/analytic-geometry/a2_4_orthogonality.py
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
OUT = os.path.join(ROOT, "src", "content", "modules", "analytic-geometry", "chapters", "04-orthogonality.json")

PURPLE, DARK, ORANGE, BLUE = "#7B287D", "#330C2F", "#E07A5F", "#3D8BFD"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def is_orth_matrix(Q):
    Q = np.asarray(Q, float)
    return Q.shape[0] == Q.shape[1] and np.allclose(Q.T @ Q, np.eye(len(Q)))


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
# Quick check: orthogonal pairs
PAIRS = [([1, 2], [2, -1]), ([1, 1], [1, -1]), ([1, 2, 3], [3, 0, -1]), ([2, 1], [1, 2]), ([1, 0, 1], [0, 1, 1])]
assert [np.dot(a, b) == 0 for a, b in PAIRS] == [True, True, True, False, False]

# Orthonormal basis b1 = (0.6, 0.8), b2 = (-0.8, 0.6); x = (5, 0) has coordinates (3, -4)
B1, B2 = np.array([0.6, 0.8]), np.array([-0.8, 0.6])
assert np.isclose(B1 @ B2, 0) and np.isclose(B1 @ B1, 1) and np.isclose(B2 @ B2, 1)
assert np.isclose(np.array([5, 0]) @ B1, 3) and np.isclose(np.array([5, 0]) @ B2, -4)
assert np.allclose(3 * B1 - 4 * B2, [5, 0])
assert np.allclose([np.array([2, 4]) @ B1, np.array([2, 4]) @ B2], [4.4, 0.8])          # pm-3

# Gram-Schmidt in 2D: v1 = (3, 4), v2 = (1, 0)
V1, V2 = np.array([3.0, 4.0]), np.array([1.0, 0.0])
U1 = V1 / np.linalg.norm(V1)
PROJ = (V2 @ U1) * U1
W2 = V2 - PROJ
U2 = W2 / np.linalg.norm(W2)
assert np.allclose(U1, [0.6, 0.8]) and np.allclose(PROJ, [0.36, 0.48]) and np.allclose(W2, [0.64, -0.48])
assert np.isclose(np.linalg.norm(W2), 0.8) and np.allclose(U2, [0.8, -0.6])

# Gram-Schmidt in 3D with exact fractions (unnormalized)
def gs_exact(vs):
    ws = []
    for v in vs:
        w = list(v)
        for u in ws:
            c = sum(a * b for a, b in zip(v, u)) / sum(a * a for a in u)
            w = [wi - c * ui for wi, ui in zip(w, u)]
        ws.append(w)
    return ws


V3D = [[F(1), F(1), F(0)], [F(1), F(0), F(1)], [F(0), F(1), F(1)]]
W3D = gs_exact(V3D)
assert W3D[1] == [F(1, 2), F(-1, 2), F(1)] and W3D[2] == [F(-2, 3), F(2, 3), F(2, 3)]
for i in range(3):
    for j in range(i):
        assert sum(a * b for a, b in zip(W3D[i], W3D[j])) == 0

# Dependent vectors: Gram-Schmidt produces the zero vector
assert gs_exact([[F(1), F(2)], [F(2), F(4)]])[1] == [0, 0]

# Orthogonal complement of span{(1,1,0), (0,1,1)} in R^3 is span{(1,-1,1)}
assert np.dot([1, 1, 0], [1, -1, 1]) == 0 and np.dot([0, 1, 1], [1, -1, 1]) == 0
assert np.dot([1, 2, -1], [2, -1, 0]) == 0                                              # normal vector example

# Orthogonal matrices
R90 = np.array([[0, -1], [1, 0]])
PERM = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
QC = [R90, np.diag([2, 1]), PERM, np.array([[1, 1], [-1, 1]]) / math.sqrt(2), np.array([[1, 1], [0, 1]])]
assert [is_orth_matrix(M) for M in QC] == [True, False, True, True, False]
assert not is_orth_matrix(np.diag([2, 3])) and np.allclose(np.diag([2, 3]).T @ np.diag([2, 3]), np.diag([4, 9]))
assert is_orth_matrix([[0.6, -0.8], [0.8, 0.6]])                                        # pm-4
Qtall = np.array([[1, 0], [0, 1], [0, 0]], dtype=float)
assert np.allclose(Qtall.T @ Qtall, np.eye(2)) and not np.allclose(Qtall @ Qtall.T, np.eye(3))

# Practice / quiz
assert np.dot([2, -1, 3], [1, 5, 1]) == 0                                              # pm-1
assert 4 * 1 + 2 * (-2) == 0                                                           # pm-2: k = -2
assert 3 * 1 + 1 * 2 + 1 * (-5) == 0                                                   # q3: k = 1

# Code trace
TRACE_CODE = """x = (5, 0)
b1 = (0.6, 0.8)
b2 = (-0.8, 0.6)
l1 = x[0]*b1[0] + x[1]*b1[1]
l2 = x[0]*b2[0] + x[1]*b2[1]
back = (l1*b1[0] + l2*b2[0], l1*b1[1] + l2*b2[1])"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": {k: ([round(t, 10) for t in v] if isinstance(v, tuple) else round(v, 10) if isinstance(v, float) else v) for k, v in ns.items()}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[3]["vars"]["l1"] == 3.0 and TRACE[4]["vars"]["l2"] == -4.0 and TRACE[5]["vars"]["back"] == [5.0, 0.0]
TRACE[3]["note"] = "Coordinate 1 is just a dot product: no system to solve."
TRACE[4]["note"] = "Same for coordinate 2."
TRACE[5]["note"] = "Rebuild x from its coordinates: 3·b1 − 4·b2 = (5, 0). ✓"

CODE_ORTH = """import numpy as np

theta = np.radians(30)
R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
P = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])     # permutation
S = np.array([[2, 0], [0, 3]])                       # orthogonal columns, not unit length

for name, Q in [('rotation', R), ('permutation', P), ('scaling', S)]:
    print(f'{name:12} Q^T Q = I? {np.allclose(Q.T @ Q, np.eye(len(Q)))}')

x = np.array([3.0, 4.0])
print('length before:', np.linalg.norm(x), ' after rotation:', round(np.linalg.norm(R @ x), 10))
print('inverse is transpose:', np.allclose(np.linalg.inv(R), R.T))"""

CODE_GS = """import numpy as np

def gram_schmidt(vectors):
    basis = []
    for v in vectors:
        w = v.astype(float)
        for u in basis:
            w = w - (w @ u) * u          # remove the part along u
        basis.append(w / np.linalg.norm(w))
    return np.column_stack(basis)

V = [np.array([1, 1, 0]), np.array([1, 0, 1]), np.array([0, 1, 1])]
Q = gram_schmidt(V)
print(np.round(Q, 3))
print('Q^T Q = I:', np.allclose(Q.T @ Q, np.eye(3)))
Qnp, _ = np.linalg.qr(np.column_stack(V))
print('same as numpy up to signs:', np.allclose(np.abs(Q), np.abs(Qnp)))"""

OUT_ORTH, OUT_GS = run(CODE_ORTH), run(CODE_GS)
assert "scaling      Q^T Q = I? False" in OUT_ORTH and "after rotation: 5.0" in OUT_ORTH
assert "Q^T Q = I: True" in OUT_GS and "same as numpy up to signs: True" in OUT_GS

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np

def project(v, u):
    # TODO: the projection of v onto the line through u: (v.u / u.u) u
    pass

def is_orthonormal(vectors, tol=1e-9):
    # TODO: True if every vector has length 1 and every pair has dot product 0
    pass

def gram_schmidt(vectors, tol=1e-10):
    # TODO: return a list of orthonormal vectors spanning the same space, in order.
    # Raise ValueError if a vector is (numerically) a combination of the earlier ones.
    pass

def qr(A):
    # TODO: A (m x n, independent columns) = Q R, with Q's columns orthonormal
    # (Gram-Schmidt on A's columns) and R = Q^T A upper triangular. Return (Q, R).
    pass

V = [np.array([1.0, 1, 0]), np.array([1.0, 0, 1]), np.array([0.0, 1, 1])]
print(gram_schmidt(V))
'''

M1_TESTS = """import numpy as np
assert np.allclose(project(np.array([1.0, 0]), np.array([3.0, 4])), [0.36, 0.48])
assert np.allclose(project(np.array([2.0, 2]), np.array([1.0, 0])), [2, 0])
assert np.allclose(project(np.array([0.0, 5]), np.array([2.0, 0])), [0, 0]), 'orthogonal vectors project to zero'
assert is_orthonormal([np.array([0.6, 0.8]), np.array([-0.8, 0.6])]) is True
assert is_orthonormal([np.array([1.0, 1]), np.array([1.0, -1])]) is False, 'orthogonal but not unit length'
assert is_orthonormal([np.array([1.0, 0]), np.array([0.6, 0.8])]) is False, 'unit length but not orthogonal'"""

M2_TESTS = """import numpy as np
V = [np.array([3.0, 4]), np.array([1.0, 0])]
U = gram_schmidt(V)
assert np.allclose(U[0], [0.6, 0.8]) and np.allclose(U[1], [0.8, -0.6]), 'the first output points along the first input'
V3 = [np.array([1.0, 1, 0]), np.array([1.0, 0, 1]), np.array([0.0, 1, 1])]
U3 = gram_schmidt(V3)
assert len(U3) == 3 and is_orthonormal(U3)
assert np.allclose(np.array(U3[2]) * np.sqrt(3), [-1, 1, 1]), 'third vector: (-2/3, 2/3, 2/3) normalised'
for v in V3:
    assert np.allclose(sum((v @ u) * u for u in U3), v), 'the new basis must span the same space'
try:
    gram_schmidt([np.array([1.0, 2]), np.array([2.0, 4])])
    raise AssertionError('dependent vectors leave a zero vector: raise ValueError')
except ValueError:
    pass"""

M3_TESTS = """import numpy as np
A = np.array([[1.0, 1, 0], [1, 0, 1], [0, 1, 1]]).T
Q, R = qr(A)
assert Q.shape == (3, 3) and R.shape == (3, 3)
assert np.allclose(Q.T @ Q, np.eye(3)), 'Q has orthonormal columns'
assert np.allclose(np.tril(R, -1), 0), 'R is upper triangular'
assert np.allclose(Q @ R, A), 'A = QR'
B = np.random.default_rng(0).normal(size=(5, 3))
Qb, Rb = qr(B)
assert Qb.shape == (5, 3) and Rb.shape == (3, 3), 'tall matrices: Q is m x n, R is n x n'
assert np.allclose(Qb @ Rb, B) and np.allclose(Qb.T @ Qb, np.eye(3))
Qn, Rn = np.linalg.qr(B)
assert np.allclose(np.abs(Qb), np.abs(Qn)), 'same Q as NumPy, up to signs'"""

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "ag-orthogonality",
    "slug": "04-orthogonality",
    "title": "Orthogonality",
    "glossary": [
        {"term": "orthogonal", "definition": "Two vectors with $\\langle\\mathbf{x}, \\mathbf{y}\\rangle = 0$, written $\\mathbf{x} \\perp \\mathbf{y}$. With the dot product: at a right angle. The zero vector is orthogonal to everything."},
        {"term": "orthonormal", "definition": "A set of vectors that are pairwise orthogonal **and** each of length 1."},
        {"term": "orthonormal basis", "definition": "A basis $\\mathbf{b}_1, \\dots, \\mathbf{b}_n$ with $\\langle\\mathbf{b}_i, \\mathbf{b}_j\\rangle = 0$ for $i \\neq j$ and $\\lVert\\mathbf{b}_i\\rVert = 1$. Coordinates in it are just inner products: $\\lambda_i = \\langle\\mathbf{x}, \\mathbf{b}_i\\rangle$."},
        {"term": "orthogonal matrix", "definition": "A square matrix $Q$ with $Q^\\top Q = QQ^\\top = I$: its columns (and rows) are orthonormal, and $Q^{-1} = Q^\\top$. It preserves lengths and angles.", "latex": "Q"},
        {"term": "Gram–Schmidt process", "definition": "An algorithm that turns independent vectors into an orthonormal basis of the same span: subtract from each vector its projections onto the earlier ones, then normalise."},
        {"term": "orthogonal complement", "definition": "For a subspace $U \\subseteq \\mathbb{R}^n$, the set $U^\\perp$ of all vectors orthogonal to every vector in $U$. It is a subspace with $\\dim U + \\dim U^\\perp = n$.", "latex": "U^\\perp"},
        {"term": "normal vector", "definition": "A nonzero vector orthogonal to a hyperplane. The hyperplane $\\mathbf{w}^\\top\\mathbf{x} = b$ has normal vector $\\mathbf{w}$."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Directions on a Grid vs a Slanted Map",
                 "content": "Meena gives delivery directions: \"3 blocks east, 2 blocks north\". East and north are at a right angle, so the two numbers don't interfere: walking east never changes how far north you are, and each number can be read off on its own.\n\nNow imagine a town whose streets meet at 60°. \"3 blocks along Main, 2 along Station Road\" still works, but to find those numbers for a given address you'd have to solve a little system of equations, because moving along one street also moves you along the other.\n\nRight angles make coordinates **independent and easy**. This chapter is about bases built entirely from right angles, how to get one from any basis, and why ML loves them."},
                {"id": "u-recap", "type": "text",
                 "content": "From the last chapter: $\\mathbf{x}$ and $\\mathbf{y}$ are **[[orthogonal]]**, $\\mathbf{x} \\perp \\mathbf{y}$, when $\\langle\\mathbf{x}, \\mathbf{y}\\rangle = 0$. If in addition both have length 1, they are **[[orthonormal]]**. As always, these depend on the inner product; in this chapter we use the dot product unless we say otherwise."},
                {"id": "u-qc-pairs", "type": "quick-check",
                 "data": {"question": "Which pairs are orthogonal (dot product)? Select all that apply.",
                          "format": "multi",
                          "options": ["$(1, 2)$ and $(2, -1)$", "$(1, 1)$ and $(1, -1)$", "$(1, 2, 3)$ and $(3, 0, -1)$", "$(2, 1)$ and $(1, 2)$", "$(1, 0, 1)$ and $(0, 1, 1)$"],
                          "answer": [0, 1, 2],
                          "explanation": "Dot products: $2 - 2 = 0$, $1 - 1 = 0$, $3 + 0 - 3 = 0$; but $2 + 2 = 4$ and $0 + 0 + 1 = 1$."}},
                {"id": "u-thm-indep", "type": "callout",
                 "data": {"variant": "theorem", "label": "Theorem (Orthogonal means independent)",
                          "body": "Nonzero vectors that are pairwise orthogonal are linearly independent. So $n$ nonzero, pairwise orthogonal vectors in $\\mathbb{R}^n$ automatically form a basis.",
                          "proof": "Suppose $\\lambda_1\\mathbf{v}_1 + \\dots + \\lambda_k\\mathbf{v}_k = \\mathbf{0}$. Take the inner product with $\\mathbf{v}_j$: every term with $i \\neq j$ vanishes, leaving $\\lambda_j\\lVert\\mathbf{v}_j\\rVert^2 = 0$. Since $\\mathbf{v}_j \\neq \\mathbf{0}$, $\\lambda_j = 0$, for every $j$."}},
                {"id": "u-def-onb", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Orthonormal basis)",
                          "body": "A basis $\\mathbf{b}_1, \\dots, \\mathbf{b}_n$ is an **[[orthonormal basis]]** (ONB) if\n\n$$\\langle\\mathbf{b}_i, \\mathbf{b}_j\\rangle = 0 \\;\\; (i \\neq j), \\qquad \\langle\\mathbf{b}_i, \\mathbf{b}_i\\rangle = 1.$$\n\nThe standard basis $\\mathbf{e}_1, \\dots, \\mathbf{e}_n$ is the obvious example; $\\big(\\tfrac35, \\tfrac45\\big), \\big(-\\tfrac45, \\tfrac35\\big)$ is a tilted one in $\\mathbb{R}^2$."}},
                {"id": "u-coords", "type": "formula-intuition",
                 "content": "Coordinates in an orthonormal basis",
                 "data": {"formula": "\\mathbf{x} = \\sum_{i=1}^{n} \\langle\\mathbf{x}, \\mathbf{b}_i\\rangle\\, \\mathbf{b}_i",
                          "symbols": [{"symbol": "\\langle\\mathbf{x}, \\mathbf{b}_i\\rangle", "meaning": "the $i$-th coordinate: how much of $\\mathbf{x}$ points along $\\mathbf{b}_i$"},
                                      {"symbol": "\\mathbf{b}_i", "meaning": "the orthonormal basis vectors"}]},
                 "meta": {"insight": "In a general basis, finding coordinates means solving a linear system (chapter A1.6). In an orthonormal basis each coordinate is one dot product: take the inner product of both sides with $\\mathbf{b}_j$ and every other term vanishes."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: coordinates by dot product",
                 "data": {"steps": [
                     {"content": "With the orthonormal basis $\\mathbf{b}_1 = (0.6, 0.8)$, $\\mathbf{b}_2 = (-0.8, 0.6)$, find the coordinates of $\\mathbf{x} = (5, 0)$."},
                     {"content": "$\\lambda_1 = \\mathbf{x} \\cdot \\mathbf{b}_1 = 5 \\cdot 0.6 + 0 \\cdot 0.8 = 3$."},
                     {"blank": True, "prompt": "$\\lambda_2 = \\mathbf{x} \\cdot \\mathbf{b}_2 = 5 \\cdot (-0.8) + 0 \\cdot 0.6 = \\;?$", "format": "numeric", "answer": "-4"},
                     {"content": "Check: $3\\,(0.6, 0.8) - 4\\,(-0.8, 0.6) = (1.8 + 3.2,\\; 2.4 - 2.4) = (5, 0)$ ✓"}],
                     "explanation": "$5 \\cdot (-0.8) = -4$."}},
                {"id": "u-def-q", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Orthogonal matrix)",
                          "body": "A square matrix $Q$ is an **[[orthogonal matrix]]** if its columns are orthonormal, i.e.\n\n$$Q^\\top Q = QQ^\\top = I, \\qquad\\text{so}\\qquad Q^{-1} = Q^\\top.$$\n\nInverting it costs nothing: just transpose. (The name is a historical accident: the columns must be ortho**normal**, not merely orthogonal.)"}},
                {"id": "u-thm-preserve", "type": "callout",
                 "data": {"variant": "theorem", "label": "Theorem (Orthogonal matrices preserve geometry)",
                          "body": "For an orthogonal $Q$: $\\lVert Q\\mathbf{x}\\rVert = \\lVert\\mathbf{x}\\rVert$ and $(Q\\mathbf{x})^\\top(Q\\mathbf{y}) = \\mathbf{x}^\\top\\mathbf{y}$, so lengths, distances and angles are all unchanged. Geometrically, $Q$ is a rotation, a reflection, or a combination; $\\det Q = \\pm 1$.",
                          "proof": "$(Q\\mathbf{x})^\\top(Q\\mathbf{y}) = \\mathbf{x}^\\top Q^\\top Q\\mathbf{y} = \\mathbf{x}^\\top I\\mathbf{y} = \\mathbf{x}^\\top\\mathbf{y}$. Taking $\\mathbf{y} = \\mathbf{x}$ gives the lengths. For the determinant: $1 = \\det(Q^\\top Q) = (\\det Q)^2$."}},
                {"id": "u-qc-inv", "type": "quick-check",
                 "data": {"question": "$Q = \\begin{bmatrix} 0.6 & -0.8 \\\\ 0.8 & 0.6 \\end{bmatrix}$ is a rotation. Write $Q^{-1}$ without doing any elimination.",
                          "format": "matrix", "rows": 2, "cols": 2, "answer": [[0.6, 0.8], [-0.8, 0.6]],
                          "explanation": "Orthogonal, so $Q^{-1} = Q^\\top$: swap rows and columns. It rotates back by the same angle."}},
                {"id": "u-counter", "type": "counterexample", "title": "Orthogonal columns are not enough",
                 "content": "$S = \\begin{bmatrix} 2 & 0 \\\\ 0 & 3 \\end{bmatrix}$ has orthogonal columns, but $S^\\top S = \\begin{bmatrix} 4 & 0 \\\\ 0 & 9 \\end{bmatrix} \\neq I$, and it stretches $\\mathbf{e}_2$ to length 3.",
                 "meta": {"misconception": "A matrix whose columns are orthogonal is an orthogonal matrix.",
                          "correction": "The columns must also have length 1. Dividing each column by its length fixes it, and then $Q^{-1} = Q^\\top$ holds."}},
                {"id": "u-gs-intro", "type": "text",
                 "content": "**Where do orthonormal bases come from?** Usually we're handed some independent vectors (data directions, columns of a matrix) that are not orthogonal. The **[[Gram–Schmidt process]]** straightens them one at a time: keep the first, then from each next vector remove the parts pointing along the ones you've already kept. What's left is orthogonal to all of them. Normalise, and repeat."},
                {"id": "u-gs-formula", "type": "formula-intuition",
                 "content": "One Gram–Schmidt step",
                 "data": {"formula": "\\mathbf{w}_k = \\mathbf{v}_k - \\sum_{i < k} \\langle\\mathbf{v}_k, \\mathbf{u}_i\\rangle\\, \\mathbf{u}_i, \\qquad \\mathbf{u}_k = \\frac{\\mathbf{w}_k}{\\lVert\\mathbf{w}_k\\rVert}",
                          "symbols": [{"symbol": "\\mathbf{v}_k", "meaning": "the next original vector"},
                                      {"symbol": "\\langle\\mathbf{v}_k, \\mathbf{u}_i\\rangle\\,\\mathbf{u}_i", "meaning": "its shadow (projection) along an earlier unit vector $\\mathbf{u}_i$"},
                                      {"symbol": "\\mathbf{w}_k", "meaning": "what's left: orthogonal to every earlier $\\mathbf{u}_i$"}]},
                 "meta": {"insight": "Each step is \"subtract the shadows, then rescale\". The span never changes, because each $\\mathbf{w}_k$ is $\\mathbf{v}_k$ plus a combination of the earlier vectors."}},
                {"id": "u-we-gs", "type": "worked-example", "title": "Gram–Schmidt on (3, 4) and (1, 0)",
                 "data": [
                     {"label": "Step 1: keep and normalise", "content": "$\\mathbf{u}_1 = \\dfrac{(3, 4)}{5} = (0.6, 0.8)$."},
                     {"label": "Step 2: the shadow of v₂ along u₁", "content": "$\\langle\\mathbf{v}_2, \\mathbf{u}_1\\rangle = 1 \\cdot 0.6 + 0 \\cdot 0.8 = 0.6$, so the shadow is $0.6\\,(0.6, 0.8) = (0.36, 0.48)$."},
                     {"label": "Step 3: subtract it", "content": "$\\mathbf{w}_2 = (1, 0) - (0.36, 0.48) = (0.64, -0.48)$. Check: $\\mathbf{w}_2 \\cdot \\mathbf{u}_1 = 0.384 - 0.384 = 0$ ✓"},
                     {"label": "Step 4: normalise", "content": "$\\lVert\\mathbf{w}_2\\rVert = \\sqrt{0.4096 + 0.2304} = 0.8$, so $\\mathbf{u}_2 = (0.8, -0.6)$."}],
                 "meta": {"insight": "The result $\\{(0.6, 0.8), (0.8, -0.6)\\}$ is an orthonormal basis of $\\mathbb{R}^2$ whose first vector points exactly along $(3, 4)$."}},
                {"id": "u-viz", "type": "visualizer", "title": "Gram–Schmidt: the dashed piece (v2 minus its shadow along v1) equals w2, which is orthogonal to v1",
                 "data": {"lens": "geometry", "visualizerData": {
                     "range": {"x": [-0.4, 1.4], "y": [-0.8, 1.1]},
                     "lines": [{"m": 4 / 3, "c": 0, "color": PURPLE, "dashed": True}],
                     "vectors": [{"x": 0.6, "y": 0.8, "label": "u1 = v1 / 5", "color": PURPLE, "width": 3},
                                 {"x": 1, "y": 0, "label": "v2", "color": DARK, "width": 3},
                                 {"x": 0.64, "y": -0.48, "label": "w2", "color": ORANGE, "width": 3}],
                     "segments": [{"from": [0.36, 0.48], "to": [1, 0], "color": ORANGE, "dashed": True}],
                     "points": [{"x": 0.36, "y": 0.48, "label": "shadow (0.36, 0.48)", "color": DARK, "radius": 4}]}}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "What happens if you run Gram–Schmidt on $(1, 2)$ and $(2, 4)$?",
                 "data": {"options": ["You get an orthonormal basis of $\\mathbb{R}^2$", "The second step leaves the zero vector, which can't be normalised", "You get two copies of the same unit vector"],
                          "answer": "The second step leaves the zero vector.",
                          "explanation": "$(2, 4)$ lies entirely along $(1, 2)$, so subtracting its shadow leaves nothing. Gram–Schmidt doubles as a dependence test: a (near-)zero $\\mathbf{w}_k$ means $\\mathbf{v}_k$ was a combination of the earlier vectors."}},
                {"id": "u-def-comp", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Orthogonal complement)",
                          "body": "For a subspace $U \\subseteq \\mathbb{R}^n$, its **[[orthogonal complement]]** is\n\n$$U^\\perp = \\{\\mathbf{v} \\in \\mathbb{R}^n : \\langle\\mathbf{v}, \\mathbf{u}\\rangle = 0 \\text{ for all } \\mathbf{u} \\in U\\}.$$\n\nIt is a subspace, $U \\cap U^\\perp = \\{\\mathbf{0}\\}$, and $\\dim U + \\dim U^\\perp = n$: every vector splits uniquely into a part in $U$ and a part in $U^\\perp$. In $\\mathbb{R}^3$, the complement of a plane through $\\mathbf{0}$ is the line along its **[[normal vector]]**: the plane $x + 2y - z = 0$ is exactly $\\{(1, 2, -1)\\}^\\perp$."}},
                {"id": "u-rowspace", "type": "callout",
                 "data": {"variant": "key-idea", "label": "The null space is the complement of the row space",
                          "body": "$A\\mathbf{x} = \\mathbf{0}$ says every row of $A$ has dot product 0 with $\\mathbf{x}$. So the null space of $A$ is exactly the orthogonal complement of the span of its rows. To find $U^\\perp$, put a spanning set of $U$ into the rows of a matrix and compute its null space (chapter A1.6). Rank–nullity then reads $\\dim U + \\dim U^\\perp = n$."}},
                {"id": "u-qc-comp", "type": "quick-check",
                 "data": {"question": "$U = \\operatorname{span}\\{(1, 1, 0), (0, 1, 1)\\}$ is a plane in $\\mathbb{R}^3$. Which vector spans $U^\\perp$? Enter it as a column, with first entry 1.",
                          "format": "matrix", "rows": 3, "cols": 1, "answer": [[1], [-1], [1]],
                          "explanation": "Need $x + y = 0$ and $y + z = 0$: with $x = 1$, $y = -1$, $z = 1$. Check both dot products: $1 - 1 + 0 = 0$, $0 - 1 + 1 = 0$ ✓"}},
                {"id": "u-compare", "type": "comparison",
                 "data": {"headers": ["Term", "Condition", "Example"],
                          "items": [
                              ["Orthogonal vectors", "$\\langle\\mathbf{x}, \\mathbf{y}\\rangle = 0$", "$(1, 1)$ and $(1, -1)$"],
                              ["Orthonormal vectors", "orthogonal and each of length 1", "$\\tfrac{1}{\\sqrt2}(1, 1)$ and $\\tfrac{1}{\\sqrt2}(1, -1)$"],
                              ["Orthogonal matrix", "square, $Q^\\top Q = I$ (orthonormal columns)", "rotations, reflections, permutations"],
                              ["Tall matrix with orthonormal columns", "$Q^\\top Q = I$ but $QQ^\\top \\neq I$", "the first two columns of $I_3$; $QQ^\\top$ is a projection (next chapter)"]]}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Gram–Schmidt is QR, and its numerical weak spot",
                 "content": "Stack the original vectors as columns of $A$ and the orthonormal results as columns of $Q$. Each $\\mathbf{v}_k$ is a combination of $\\mathbf{u}_1, \\dots, \\mathbf{u}_k$ only, so $A = QR$ with $R = Q^\\top A$ **upper triangular**. That's the **QR decomposition**, which you'll build in the Apply stage and meet again for solving least-squares problems.\n\nWritten exactly as above (\"classical\" Gram–Schmidt), rounding errors make the computed vectors drift away from orthogonal when the inputs are nearly dependent. The fix, \"modified\" Gram–Schmidt, subtracts each shadow from the **running** $\\mathbf{w}_k$ instead of from $\\mathbf{v}_k$. Libraries go further and use Householder reflections, which is what `np.linalg.qr` does.",
                 "data": {"level": "optional"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**PCA** returns orthonormal directions, so a data point's coordinates along them are plain dot products, and the new features are uncorrelated. **Orthogonal weight initialisation** makes a layer preserve the length of signals passing through it, which helps very deep and recurrent networks avoid exploding or vanishing activations. Least-squares solvers use **QR** instead of inverting $X^\\top X$, because orthogonal matrices never amplify rounding errors. And classic signal and image representations (Fourier, wavelets, the DCT behind JPEG) are orthonormal bases, which is why compressing them is just dropping small coordinates."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "Orthogonal: inner product 0. Orthonormal: orthogonal and length 1. Nonzero orthogonal vectors are independent.",
                     "In an orthonormal basis, coordinates are dot products: $\\lambda_i = \\langle\\mathbf{x}, \\mathbf{b}_i\\rangle$.",
                     "An orthogonal matrix has orthonormal columns: $Q^\\top Q = I$, $Q^{-1} = Q^\\top$. It preserves lengths and angles (rotations, reflections).",
                     "Gram–Schmidt turns independent vectors into an orthonormal basis of the same span by subtracting projections and normalising; a zero leftover reveals dependence.",
                     "Gram–Schmidt gives $A = QR$ with $R$ upper triangular.",
                     "The orthogonal complement $U^\\perp$ has $\\dim U + \\dim U^\\perp = n$; the null space of $A$ is the complement of its row space."],
                     "formulas": ["\\langle\\mathbf{x}, \\mathbf{y}\\rangle = 0",
                                  "Q^\\top Q = I",
                                  "\\mathbf{w}_k = \\mathbf{v}_k - \\sum_{i<k} \\langle\\mathbf{v}_k, \\mathbf{u}_i\\rangle\\mathbf{u}_i"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-we-gs3", "type": "worked-example", "title": "Gram–Schmidt in 3D with exact fractions",
                 "data": [
                     {"label": "Input", "content": "$\\mathbf{v}_1 = (1, 1, 0)$, $\\mathbf{v}_2 = (1, 0, 1)$, $\\mathbf{v}_3 = (0, 1, 1)$. We'll keep the vectors unnormalised to avoid square roots, using $\\dfrac{\\langle\\mathbf{v}, \\mathbf{w}\\rangle}{\\langle\\mathbf{w}, \\mathbf{w}\\rangle}\\mathbf{w}$ as the shadow."},
                     {"label": "w₁", "content": "$\\mathbf{w}_1 = (1, 1, 0)$, with $\\mathbf{w}_1 \\cdot \\mathbf{w}_1 = 2$."},
                     {"label": "w₂", "content": "$\\mathbf{v}_2 \\cdot \\mathbf{w}_1 = 1$, so $\\mathbf{w}_2 = (1, 0, 1) - \\tfrac12(1, 1, 0) = (\\tfrac12, -\\tfrac12, 1)$, with $\\mathbf{w}_2 \\cdot \\mathbf{w}_2 = \\tfrac32$."},
                     {"label": "w₃", "content": "$\\mathbf{v}_3 \\cdot \\mathbf{w}_1 = 1$ and $\\mathbf{v}_3 \\cdot \\mathbf{w}_2 = \\tfrac12$, so $\\mathbf{w}_3 = (0, 1, 1) - \\tfrac12(1, 1, 0) - \\tfrac13(\\tfrac12, -\\tfrac12, 1) = (-\\tfrac23, \\tfrac23, \\tfrac23)$."},
                     {"label": "Check and normalise", "content": "$\\mathbf{w}_3 \\cdot \\mathbf{w}_1 = 0$ and $\\mathbf{w}_3 \\cdot \\mathbf{w}_2 = -\\tfrac13 - \\tfrac13 + \\tfrac23 = 0$ ✓. Dividing by the lengths gives the orthonormal basis; e.g. $\\mathbf{u}_3 = \\tfrac{1}{\\sqrt3}(-1, 1, 1)$."}],
                 "meta": {"insight": "Normalising only at the end keeps hand calculations clean. Code usually normalises at every step instead."}},
                {"id": "r-code-orth", "type": "runnable-code", "title": "Which matrices are orthogonal?",
                 "data": {"code": CODE_ORTH, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_ORTH}},
                {"id": "r-trace", "type": "code-trace", "title": "Coordinates in an orthonormal basis",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 4, "variable": "l2", "answer": "-4.0"}]}},
                {"id": "r-code-gs", "type": "runnable-code", "title": "Gram–Schmidt in ten lines",
                 "data": {"code": CODE_GS, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_GS}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["Claim: for $A = \\begin{bmatrix} 1 & -2 \\\\ 2 & 1 \\end{bmatrix}$, the inverse is $A^\\top$.",
                                    "The columns $(1, 2)$ and $(-2, 1)$ have dot product $-2 + 2 = 0$: they're orthogonal.",
                                    "A matrix with orthogonal columns is an orthogonal matrix.",
                                    "So $A^{-1} = A^\\top = \\begin{bmatrix} 1 & 2 \\\\ -2 & 1 \\end{bmatrix}$."],
                          "errorLine": 2,
                          "explanation": "The columns have length $\\sqrt5$, not 1. Here $A^\\top A = 5I$, so $A^{-1} = \\tfrac15 A^\\top$. Orthogonal matrices need ortho**normal** columns."}},
                {"id": "r-matching", "type": "matching", "title": "Match the object to its defining property",
                 "data": {"left": ["Orthonormal basis", "Orthogonal matrix $Q$", "Orthogonal complement $U^\\perp$", "Gram–Schmidt", "Null space of $A$"],
                          "right": ["coordinates are dot products $\\langle\\mathbf{x}, \\mathbf{b}_i\\rangle$", "$Q^{-1} = Q^\\top$", "$\\dim U + \\dim U^\\perp = n$", "subtract projections, then normalise", "orthogonal complement of the row space"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Each object paired with the fact you'll use most."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Orthogonal vs orthonormal", "back": "Orthogonal: inner product 0. Orthonormal: also length 1."},
                     {"front": "Coordinate $\\lambda_i$ in an orthonormal basis", "back": "$\\langle\\mathbf{x}, \\mathbf{b}_i\\rangle$."},
                     {"front": "Inverse of an orthogonal matrix", "back": "Its transpose."},
                     {"front": "What orthogonal matrices preserve", "back": "Lengths, distances and angles; $\\det Q = \\pm 1$."},
                     {"front": "One Gram–Schmidt step", "back": "$\\mathbf{w}_k = \\mathbf{v}_k - \\sum_{i<k}\\langle\\mathbf{v}_k, \\mathbf{u}_i\\rangle\\mathbf{u}_i$, then normalise."},
                     {"front": "Gram–Schmidt gives a zero vector", "back": "The input vector depended on the earlier ones."},
                     {"front": "$\\dim U^\\perp$ in $\\mathbb{R}^n$", "back": "$n - \\dim U$."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain why coordinates in an orthonormal basis are just dot products.",
                          "minChars": 80,
                          "modelAnswer": "Write $\\mathbf{x} = \\lambda_1\\mathbf{b}_1 + \\dots + \\lambda_n\\mathbf{b}_n$ and take the inner product of both sides with $\\mathbf{b}_j$. Orthogonality kills every term except $\\lambda_j\\langle\\mathbf{b}_j, \\mathbf{b}_j\\rangle$, and unit length makes that equal to $\\lambda_j$. So $\\lambda_j = \\langle\\mathbf{x}, \\mathbf{b}_j\\rangle$, with no system of equations to solve.",
                          "rubric": ["Starts from $\\mathbf{x}$ as a combination of the basis vectors", "Uses orthogonality to remove the other terms", "Uses unit length to conclude $\\lambda_j = \\langle\\mathbf{x}, \\mathbf{b}_j\\rangle$"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Normalise $(1, 1)$ and $(1, -1)$ to get an orthonormal basis, then find the coordinates of $(3, 1)$ in it.",
                 "solution": "$\\mathbf{b}_1 = \\tfrac{1}{\\sqrt2}(1, 1)$, $\\mathbf{b}_2 = \\tfrac{1}{\\sqrt2}(1, -1)$. Coordinates: $\\tfrac{4}{\\sqrt2} = 2\\sqrt2$ and $\\tfrac{2}{\\sqrt2} = \\sqrt2$. Check: $2\\sqrt2 \\cdot \\tfrac{1}{\\sqrt2}(1, 1) + \\sqrt2 \\cdot \\tfrac{1}{\\sqrt2}(1, -1) = (2, 2) + (1, -1) = (3, 1)$ ✓"},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "Why must a $3 \\times 3$ orthogonal matrix have determinant $+1$ or $-1$? Which one is a rotation?",
                 "solution": "$\\det(Q^\\top Q) = \\det(Q)^2 = \\det I = 1$. Rotations have $+1$; reflections flip orientation and have $-1$."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "What is the orthogonal complement of the $x$-axis in $\\mathbb{R}^3$?",
                 "solution": "All vectors with first entry 0: the $yz$-plane. Dimensions check: $1 + 2 = 3$."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "Compute $(2, -1, 3) \\cdot (1, 5, 1)$. Are the vectors orthogonal?",
                     "answer": "0", "hint": "$2 - 5 + 3$."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "For which $k$ is $(1, k)$ orthogonal to $(4, 2)$?",
                     "answer": "-2", "hint": "Solve $4 + 2k = 0$."},
                    {"id": "pm-3", "type": "math-matrix",
                     "question": "In the orthonormal basis $\\mathbf{b}_1 = (0.6, 0.8)$, $\\mathbf{b}_2 = (-0.8, 0.6)$, find the coordinates of $\\mathbf{x} = (2, 4)$. Enter $(\\lambda_1, \\lambda_2)$ as a column.",
                     "rows": 2, "cols": 1, "answer": [[4.4], [0.8]],
                     "hint": "$\\lambda_i = \\mathbf{x} \\cdot \\mathbf{b}_i$."},
                    {"id": "pm-4", "type": "math-matrix",
                     "question": "Find the inverse of $Q = \\begin{bmatrix} 0.6 & -0.8 \\\\ 0.8 & 0.6 \\end{bmatrix}$.",
                     "rows": 2, "cols": 2, "answer": [[0.6, 0.8], [-0.8, 0.6]],
                     "hint": "Check the columns: orthonormal?"},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "$U$ is a 2-dimensional subspace of $\\mathbb{R}^5$. What is $\\dim U^\\perp$?",
                     "answer": "3", "hint": "$\\dim U + \\dim U^\\perp = n$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `is_orthogonal_matrix(Q)`: `True` only for a square matrix with $Q^\\top Q = I$ (use `np.allclose`).",
                     "initialCode": "import numpy as np\n\ndef is_orthogonal_matrix(Q):\n    # TODO: square, and Q^T Q equals the identity\n    pass\n\nprint(is_orthogonal_matrix([[0, -1], [1, 0]]), is_orthogonal_matrix([[2, 0], [0, 3]]))",
                     "solution": "import numpy as np\n\ndef is_orthogonal_matrix(Q):\n    Q = np.asarray(Q, dtype=float)\n    if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:\n        return False\n    return bool(np.allclose(Q.T @ Q, np.eye(Q.shape[0])))\n\nprint(is_orthogonal_matrix([[0, -1], [1, 0]]), is_orthogonal_matrix([[2, 0], [0, 3]]))",
                     "expected": "True False",
                     "tests": "import numpy as np\nassert is_orthogonal_matrix([[0, -1], [1, 0]]) is True\nassert is_orthogonal_matrix([[2, 0], [0, 3]]) is False, 'orthogonal columns but not unit length'\nassert is_orthogonal_matrix([[0, 1, 0], [0, 0, 1], [1, 0, 0]]) is True, 'permutation matrices are orthogonal'\nassert is_orthogonal_matrix(np.array([[1, 1], [-1, 1]]) / np.sqrt(2)) is True\nassert is_orthogonal_matrix([[1, 1], [0, 1]]) is False\nassert is_orthogonal_matrix([[1, 0], [0, 1], [0, 0]]) is False, 'must be square'",
                     "hints": ["Check `Q.shape[0] == Q.shape[1]` first.", "`np.allclose(Q.T @ Q, np.eye(n))`."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `coordinates(x, basis)` returning the coordinates of `x` in an **orthonormal** basis (a list of vectors) as a NumPy array, and `rebuild(coords, basis)` that turns them back into a vector. No linear solves: use dot products.",
                     "initialCode": "import numpy as np\n\ndef coordinates(x, basis):\n    # TODO: one dot product per basis vector\n    pass\n\ndef rebuild(coords, basis):\n    # TODO: sum of coords[i] * basis[i]\n    pass\n\nB = [np.array([0.6, 0.8]), np.array([-0.8, 0.6])]\nprint(coordinates(np.array([5.0, 0.0]), B))",
                     "solution": "import numpy as np\n\ndef coordinates(x, basis):\n    return np.array([np.dot(x, b) for b in basis])\n\ndef rebuild(coords, basis):\n    return sum(c * b for c, b in zip(coords, basis))\n\nB = [np.array([0.6, 0.8]), np.array([-0.8, 0.6])]\nprint(coordinates(np.array([5.0, 0.0]), B))",
                     "expected": "[ 3. -4.]",
                     "tests": "import numpy as np\nB = [np.array([0.6, 0.8]), np.array([-0.8, 0.6])]\nassert np.allclose(coordinates(np.array([5.0, 0]), B), [3, -4])\nassert np.allclose(coordinates(np.array([2.0, 4]), B), [4.4, 0.8])\nQ, _ = np.linalg.qr(np.random.default_rng(2).normal(size=(4, 4)))\nB4 = [Q[:, i] for i in range(4)]\nx = np.array([1.0, -2, 3, 0.5])\nc = coordinates(x, B4)\nassert np.allclose(rebuild(c, B4), x), 'rebuild must undo coordinates'\nassert np.isclose(np.linalg.norm(c), np.linalg.norm(x)), 'orthonormal coordinates keep the length'",
                     "hints": ["`np.dot(x, b)` for each `b` in `basis`.", "`sum(c * b for c, b in zip(coords, basis))`."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Why are nonzero orthogonal vectors always linearly independent?",
                     "options": ["Because they have length 1", "Taking the inner product of a combination equal to $\\mathbf{0}$ with each vector forces each coefficient to be 0", "Because they're in $\\mathbb{R}^2$", "They aren't always"], "correctAnswer": 1,
                     "explanation": "$\\langle\\sum_i\\lambda_i\\mathbf{v}_i, \\mathbf{v}_j\\rangle = \\lambda_j\\lVert\\mathbf{v}_j\\rVert^2 = 0$."},
                    {"id": "pcon-2", "question": "$Q$ is $5 \\times 3$ with orthonormal columns. Which is true?",
                     "options": ["$QQ^\\top = I_5$", "$Q^\\top Q = I_3$", "$Q$ is invertible", "$Q^\\top = Q$"], "correctAnswer": 1,
                     "explanation": "The columns are orthonormal, so $Q^\\top Q = I_3$. $QQ^\\top$ is $5 \\times 5$ of rank 3, so it can't be $I_5$ (it's a projection)."},
                    {"id": "pcon-3", "question": "What does Gram–Schmidt do when a vector is a combination of the earlier ones?",
                     "options": ["Returns it unchanged", "Leaves a zero vector, which can't be normalised", "Makes it longer", "Swaps it with the first vector"], "correctAnswer": 1,
                     "explanation": "All of it is shadow, so nothing remains: a built-in dependence check."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which are orthogonal matrices? (Select all.)",
             "options": ["$\\begin{bmatrix} 0 & -1 \\\\ 1 & 0 \\end{bmatrix}$", "$\\begin{bmatrix} 2 & 0 \\\\ 0 & 1 \\end{bmatrix}$", "$\\begin{bmatrix} 0 & 1 & 0 \\\\ 0 & 0 & 1 \\\\ 1 & 0 & 0 \\end{bmatrix}$", "$\\tfrac{1}{\\sqrt2}\\begin{bmatrix} 1 & 1 \\\\ -1 & 1 \\end{bmatrix}$", "$\\begin{bmatrix} 1 & 1 \\\\ 0 & 1 \\end{bmatrix}$"],
             "correctAnswer": [0, 2, 3],
             "explanation": "Rotation, permutation and a scaled rotation have orthonormal columns. The stretch has a column of length 2; the shear's columns aren't orthogonal."},
            {"id": "q2", "type": "true-false", "dimension": "Theory",
             "question": "Any set of nonzero, pairwise orthogonal vectors is linearly independent.",
             "options": ["True", "False"], "correctAnswer": 0,
             "explanation": "True: take inner products with each vector."},
            {"id": "q3", "type": "numerical", "dimension": "Numerical",
             "question": "For which $k$ is $(3, k, 1)$ orthogonal to $(1, 2, -5)$?",
             "correctAnswer": "1",
             "explanation": "$3 + 2k - 5 = 0$ gives $k = 1$."},
            {"id": "q4", "type": "matrix", "dimension": "Numerical", "rows": 2, "cols": 1,
             "question": "Run Gram–Schmidt on $\\mathbf{v}_1 = (3, 4)$, $\\mathbf{v}_2 = (1, 0)$. Enter $\\mathbf{u}_2$ as a column.",
             "correctAnswer": [[0.8], [-0.6]],
             "explanation": "$\\mathbf{u}_1 = (0.6, 0.8)$; $\\mathbf{w}_2 = (1, 0) - 0.6\\,\\mathbf{u}_1 = (0.64, -0.48)$, length 0.8, so $\\mathbf{u}_2 = (0.8, -0.6)$."},
            {"id": "q5", "type": "mcq", "dimension": "Theory",
             "question": "$Q$ is orthogonal and $\\lVert\\mathbf{x}\\rVert = 5$. What is $\\lVert Q\\mathbf{x}\\rVert$?",
             "options": ["$5$", "$25$", "$5\\det Q$", "It depends on $Q$"], "correctAnswer": 0,
             "explanation": "Orthogonal matrices preserve length: $\\lVert Q\\mathbf{x}\\rVert^2 = \\mathbf{x}^\\top Q^\\top Q\\mathbf{x} = \\lVert\\mathbf{x}\\rVert^2$."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "$U$ is a line through the origin in $\\mathbb{R}^4$. What is $\\dim U^\\perp$?",
             "correctAnswer": "3",
             "explanation": "$4 - 1 = 3$: a hyperplane."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This Gram–Schmidt step should make `w2` orthogonal to `v1`, but `w2 @ v1` is $-24$, not 0. What's the fix?",
             "code": "import numpy as np\nv1, v2 = np.array([3.0, 4.0]), np.array([1.0, 0.0])\nw2 = v2 - (v2 @ v1) * v1      # remove the part along v1\nprint(w2 @ v1)                 # -24.0",
             "options": ["Divide by `v1 @ v1` (or normalise `v1` first): `w2 = v2 - (v2 @ v1) / (v1 @ v1) * v1`", "Use `v1 @ v2` instead of `v2 @ v1`", "Add the projection instead of subtracting it", "Normalise `v2` first"], "correctAnswer": 0,
             "explanation": "The projection formula $\\langle\\mathbf{v}, \\mathbf{u}\\rangle\\mathbf{u}$ needs a **unit** $\\mathbf{u}$. With $\\lVert\\mathbf{v}_1\\rVert = 5$ the shadow is 25 times too big; dividing by $\\mathbf{v}_1 \\cdot \\mathbf{v}_1$ fixes it."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "A deep network initialised with an orthogonal matrix in each (square) layer keeps the length of its input signal roughly constant through the layers, before activations. Why?",
             "options": ["Orthogonal matrices preserve lengths: $\\lVert Q\\mathbf{x}\\rVert = \\lVert\\mathbf{x}\\rVert$", "Orthogonal matrices are diagonal", "Orthogonal matrices have all entries below 1", "They make the network linear"], "correctAnswer": 0,
             "explanation": "Repeated multiplication by $Q$ neither blows up nor shrinks the signal, which helps against exploding and vanishing activations."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for processing vector $\\mathbf{v}_k$ in Gram–Schmidt.",
             "items": ["Normalise: $\\mathbf{u}_k = \\mathbf{w}_k / \\lVert\\mathbf{w}_k\\rVert$", "Compute $\\langle\\mathbf{v}_k, \\mathbf{u}_i\\rangle$ for every earlier $\\mathbf{u}_i$", "If $\\mathbf{w}_k$ is (nearly) zero, stop: $\\mathbf{v}_k$ was dependent", "Subtract the shadows: $\\mathbf{w}_k = \\mathbf{v}_k - \\sum_i\\langle\\mathbf{v}_k, \\mathbf{u}_i\\rangle\\mathbf{u}_i$"],
             "correctAnswer": [1, 3, 2, 0],
             "explanation": "Inner products, subtract, check for zero, normalise."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"What is an orthogonal matrix, and why are they nice to work with numerically?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Defines it: square with orthonormal columns, $Q^\\top Q = I$, so $Q^{-1} = Q^\\top$",
                               "Says it preserves lengths and angles (rotations/reflections, $\\det = \\pm 1$)",
                               "Gives a numerical benefit: inverting is free, errors aren't amplified (condition number 1), QR for least squares / orthogonal init"],
             "explanation": "Definition, geometry, and why practitioners care."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Build Gram–Schmidt and QR from scratch.** These are the workhorses behind PCA, least-squares solvers and orthogonal initialisation.\n\n1. `project(v, u)` (the shadow of $\\mathbf{v}$ along $\\mathbf{u}$, for any nonzero $\\mathbf{u}$) and `is_orthonormal(vectors)`.\n2. `gram_schmidt(vectors)`: an orthonormal list spanning the same space, in the same order. Raise `ValueError` if a vector depends on the earlier ones.\n3. `qr(A)`: Gram–Schmidt on the columns of $A$ gives $Q$, and $R = Q^\\top A$ is upper triangular, so $A = QR$. It must work for tall matrices too.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Shadows and checks", "description": "Project onto a line and test orthonormality.", "tests": M1_TESTS},
                {"id": "m2", "title": "Gram–Schmidt", "description": "Orthonormalise, keep the span, and detect dependence.", "tests": M2_TESTS},
                {"id": "m3", "title": "QR decomposition", "description": "Turn Gram–Schmidt into $A = QR$, and compare with NumPy.", "tests": M3_TESTS},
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
