"""
Generates A4.6 "Gradients of Matrices" (MML 5.4-5.5, written in our own words).

Run from the repo root:
    python3 scripts/content/vector-calculus/a4_6_matrix_gradients.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "vector-calculus", "chapters", "06-gradients-of-matrices.json")

PURPLE, DARK, ORANGE, BLUE = "#7B287D", "#330C2F", "#E07A5F", "#3D8BFD"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def num_grad(f, X, h=1e-6):
    X = np.array(X, dtype=float)
    G = np.zeros_like(X)
    for idx in np.ndindex(X.shape):
        up, dn = X.copy(), X.copy()
        up[idx] += h
        dn[idx] -= h
        G[idx] = (f(up) - f(dn)) / (2 * h)
    return G


def softmax(z):
    e = np.exp(z - np.max(z))
    return e / e.sum()


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
A = np.array([[1.0, 2], [3, 4], [5, 6]])
b = np.ones(3)
x = np.array([1.0, 0])
r = A @ x - b
assert np.allclose(r, [0, 2, 4]) and r @ r == 20
G = 2 * A.T @ r
assert np.allclose(G, [52, 64]) and np.allclose(num_grad(lambda v: np.sum((A @ v - b) ** 2), x), G, atol=1e-5)
# normal equations give the least-squares solution
xs = np.linalg.solve(A.T @ A, A.T @ b)
assert np.allclose(xs, np.linalg.lstsq(A, b, rcond=None)[0]) and np.allclose(xs, [-1, 1])
# quadratic form x^T A x
Q = np.array([[2.0, 1], [0, 3]])
xq = np.array([1.0, 2])
assert xq @ Q @ xq == 16 and np.allclose((Q + Q.T) @ xq, [6, 13])
assert np.allclose(num_grad(lambda v: v @ Q @ v, xq), [6, 13], atol=1e-5)
# |x|^2 -> 2x
assert np.allclose(num_grad(lambda v: v @ v, [3, 4]), [6, 8], atol=1e-5)
# a^T X b -> a b^T
a2, b3 = np.array([1.0, 2]), np.array([3.0, 0, -1])
assert np.allclose(np.outer(a2, b3), [[3, 0, -1], [6, 0, -2]])
assert np.allclose(num_grad(lambda X: a2 @ X @ b3, np.arange(6.0).reshape(2, 3)), np.outer(a2, b3), atol=1e-5)
# dense layer z = W x + c, dL/dz = delta -> dW = delta x^T, dx = W^T delta, dc = delta
XD = np.array([1.0, 0, 2, -1])
DELTA = np.array([0.5, -1, 2])
DW = np.outer(DELTA, XD) + 0.0   # + 0.0 turns -0 into 0 for display
assert np.allclose(DW, [[0.5, 0, 1, -0.5], [-1, 0, -2, 1], [2, 0, 4, -2]])
WD = np.array([[1.0, 0, -1, 2], [0, 1, 1, 0], [2, -1, 0, 1]])
gvec = np.array([0.3, -0.7, 1.1])   # a fixed upstream gradient: L = g . z, so dL/dz = g
assert np.allclose(num_grad(lambda W: gvec @ (W @ XD), WD), np.outer(gvec, XD), atol=1e-5)
assert np.allclose(num_grad(lambda v: gvec @ (WD @ v), XD), WD.T @ gvec, atol=1e-5)
# softmax + cross-entropy: grad = p - y
Z = np.array([2.0, 1, 0])
Y = np.array([1.0, 0, 0])
P = softmax(Z)
assert np.allclose(np.round(P, 4), [0.6652, 0.2447, 0.09])
ce = lambda z: -np.sum(Y * np.log(softmax(z)))  # noqa: E731
assert np.allclose(num_grad(ce, Z), P - Y, atol=1e-6) and round(ce(Z), 4) == 0.4076
assert np.allclose(softmax(np.zeros(2)), [0.5, 0.5])
# shapes
assert 64 * 128 == 8192

TRACE_CODE = """x1, x2 = 1, 2
f = 2 * x1 ** 2 + x1 * x2 + 3 * x2 ** 2
g1 = 4 * x1 + x2
g2 = x1 + 6 * x2"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": dict(ns)})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[1]["vars"]["f"] == 16 and TRACE[3]["vars"]["g2"] == 13
TRACE[1]["note"] = "xᵀAx with A = [2 1; 0 3], written out: 2x₁² + x₁x₂ + 3x₂² = 16."
TRACE[2]["note"] = "∂f/∂x₁ = 4x₁ + x₂ = 6."
TRACE[3]["note"] = "∂f/∂x₂ = x₁ + 6x₂ = 13. Together (6, 13) = (A + Aᵀ)x, the identity in one line."

CODE_LSQ = """import numpy as np

A = np.array([[1., 2.], [3., 4.], [5., 6.]])
b = np.array([1., 1., 1.])

def loss(x):
    r = A @ x - b
    return r @ r                                 # ||Ax - b||²

def grad(x):
    return 2 * A.T @ (A @ x - b)                 # the identity: shape (2,), like x

def numerical(f, x, h=1e-6):
    g = np.zeros_like(x)
    for i in range(len(x)):
        e = np.zeros_like(x); e[i] = h
        g[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g

x = np.array([1., 0.])
print('loss', loss(x), ' gradient', grad(x))
print('formula matches numbers:', np.allclose(grad(x), numerical(loss, x)))
x_best = np.linalg.solve(A.T @ A, A.T @ b)       # gradient = 0  <=>  AᵀA x = Aᵀb
print('best x', np.round(x_best, 6) + 0.0, ' gradient there ~ 0:', np.allclose(grad(x_best), 0))"""

CODE_DENSE = """import numpy as np

def softmax(z):
    e = np.exp(z - z.max())                      # subtract the max for stability
    return e / e.sum()

W = np.array([[1., 0., -1., 2.], [0., 1., 1., 0.], [2., -1., 0., 1.]])   # 3 x 4
c = np.zeros(3)
x = np.array([1., 0., 2., -1.])
y = np.array([1., 0., 0.])                      # the true class is 0

def loss(W, c, x):
    p = softmax(W @ x + c)
    return -np.log(p[0])                         # cross-entropy with y = class 0

p = softmax(W @ x + c)
dz = p - y                                       # softmax + cross-entropy
dW, dx, dc = np.outer(dz, x), W.T @ dz, dz       # the three backward formulas
print('shapes:', W.shape, dW.shape, '|', x.shape, dx.shape)

h, ok = 1e-6, True
for i in range(3):
    for j in range(4):
        Wp, Wm = W.copy(), W.copy(); Wp[i, j] += h; Wm[i, j] -= h
        ok &= abs((loss(Wp, c, x) - loss(Wm, c, x)) / (2 * h) - dW[i, j]) < 1e-6
print('dW matches finite differences:', ok)
print('one step lowers the loss:', loss(W - 0.5 * dW, c, x) < loss(W, c, x))"""

OUT_LSQ, OUT_DENSE = run(CODE_LSQ), run(CODE_DENSE)
assert "loss 20.0  gradient [52. 64.]" in OUT_LSQ and "formula matches numbers: True" in OUT_LSQ and "best x [-1.  1.]" in OUT_LSQ and OUT_LSQ.endswith("True")
assert "shapes: (3, 4) (3, 4) | (4,) (4,)" in OUT_DENSE and OUT_DENSE.count("True") == 2


# Grid of dW = delta x^T with a diverging palette
def cell_color(v):
    if v > 0:
        return ["#FBE3DB", "#F2B19E", "#E07A5F"][min(2, int(abs(v) // 1.4))]
    if v < 0:
        return ["#D8E8FF", "#9CC3FF", "#3D8BFD"][min(2, int(abs(v) // 1.4))]
    return "#F7F7F7"


GRID_DW = {"rows": 3, "cols": 4, "showLabels": True,
           "cells": [[{"value": float(v), "label": f"{v:g}", "color": cell_color(v)} for v in row] for row in DW]}

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np

def numerical_grad(f, X, h=1e-6):
    # TODO: X is an array of ANY shape (vector or matrix); return an array of the same shape
    # whose entry [idx] is the central difference of f in that one entry.  Hint: np.ndindex(X.shape)
    pass

def lsq_grad(A, x, b):
    # TODO: gradient of ||Ax - b||^2 with respect to x
    pass

def solve_normal(A, b):
    # TODO: the x where lsq_grad is zero (the normal equations)
    pass

def quad_grad(A, x):
    # TODO: gradient of x^T A x  (A need not be symmetric)
    pass

def bilinear_grad(a, b):
    # TODO: gradient of a^T X b with respect to the MATRIX X
    pass

def softmax(z):
    # TODO: numerically stable softmax
    pass

def softmax_ce_grad(z, y):
    # TODO: gradient of -sum(y * log(softmax(z))) with respect to z
    pass

def dense_backward(W, x, dz):
    # TODO: z = W x + c and dL/dz = dz. Return (dW, dx, dc).
    pass

print(lsq_grad(np.array([[1., 2.], [3., 4.], [5., 6.]]), np.array([1., 0.]), np.ones(3)))
'''

M1_TESTS = """import numpy as np
A = np.array([[1., 2.], [3., 4.], [5., 6.]])
b = np.ones(3)
x = np.array([1., 0.])
G = numerical_grad(lambda v: np.sum((A @ v - b) ** 2), x)
assert G.shape == (2,) and np.allclose(G, [52, 64], atol=1e-4)
M = numerical_grad(lambda X: np.sum(X ** 2), np.arange(6.).reshape(2, 3))
assert M.shape == (2, 3) and np.allclose(M, 2 * np.arange(6.).reshape(2, 3), atol=1e-4), 'works for matrices too'
assert np.allclose(lsq_grad(A, x, b), [52, 64])
rng = np.random.default_rng(0)
A2, b2, x2 = rng.normal(size=(5, 3)), rng.normal(size=5), rng.normal(size=3)
assert np.allclose(lsq_grad(A2, x2, b2), numerical_grad(lambda v: np.sum((A2 @ v - b2) ** 2), x2), atol=1e-4)
xs = solve_normal(A2, b2)
assert np.allclose(xs, np.linalg.lstsq(A2, b2, rcond=None)[0]) and np.allclose(lsq_grad(A2, xs, b2), 0, atol=1e-9)"""

M2_TESTS = """import numpy as np
Q = np.array([[2., 1.], [0., 3.]])
assert np.allclose(quad_grad(Q, np.array([1., 2.])), [6, 13]), 'use A + A^T when A is not symmetric'
rng = np.random.default_rng(1)
B, v = rng.normal(size=(4, 4)), rng.normal(size=4)
assert np.allclose(quad_grad(B, v), numerical_grad(lambda t: t @ B @ t, v), atol=1e-4)
a, b = np.array([1., 2.]), np.array([3., 0., -1.])
G = bilinear_grad(a, b)
assert G.shape == (2, 3) and np.allclose(G, [[3, 0, -1], [6, 0, -2]])
assert np.allclose(G, numerical_grad(lambda X: a @ X @ b, rng.normal(size=(2, 3))), atol=1e-4)"""

M3_TESTS = """import numpy as np
p = softmax(np.array([2., 1., 0.]))
assert np.isclose(p.sum(), 1) and np.allclose(np.round(p, 4), [0.6652, 0.2447, 0.09])
assert np.allclose(softmax(np.array([1000., 1000.])), [0.5, 0.5]), 'subtract the max: no overflow'
z, y = np.array([2., 1., 0.]), np.array([1., 0., 0.])
g = softmax_ce_grad(z, y)
assert np.allclose(g, p - y)
assert np.allclose(g, numerical_grad(lambda t: -np.sum(y * np.log(softmax(t))), z), atol=1e-5)
W = np.array([[1., 0., -1., 2.], [0., 1., 1., 0.], [2., -1., 0., 1.]])
x = np.array([1., 0., 2., -1.])
dz = np.array([0.5, -1., 2.])
dW, dx, dc = dense_backward(W, x, dz)
assert dW.shape == W.shape and dx.shape == x.shape and dc.shape == dz.shape
assert np.allclose(dW, [[0.5, 0, 1, -0.5], [-1, 0, -2, 1], [2, 0, 4, -2]])
assert np.allclose(dW, numerical_grad(lambda M: dz @ (M @ x), W), atol=1e-4)
assert np.allclose(dx, numerical_grad(lambda t: dz @ (W @ t), x), atol=1e-4) and np.allclose(dc, dz)"""

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "vc-matrix-gradients",
    "slug": "06-gradients-of-matrices",
    "title": "Gradients of Matrices",
    "glossary": [
        {"term": "gradient with respect to a matrix", "definition": "For a scalar $L$ and a matrix $W$, the array of partials $\\frac{\\partial L}{\\partial W_{ij}}$. Stored with the same shape as $W$, so that $W - \\eta\\,\\frac{\\partial L}{\\partial W}$ makes sense."},
        {"term": "layout convention", "definition": "Whether derivatives are arranged by output then input (numerator layout, MML: $\\frac{\\partial f}{\\partial x}$ of a scalar is a $1 \\times n$ row) or by input (denominator layout, code: the gradient has the shape of $x$). They differ by a transpose."},
        {"term": "outer product", "definition": "$a\\,b^\\top$ for column vectors $a \\in \\mathbb{R}^m$, $b \\in \\mathbb{R}^n$: the $m \\times n$ matrix with entries $a_ib_j$. A weight gradient is an outer product.", "latex": "a\\,b^\\top"},
        {"term": "quadratic form", "definition": "$x^\\top A x = \\sum_{i,j}A_{ij}x_ix_j$, a scalar; its gradient is $(A + A^\\top)x$, which is $2Ax$ for symmetric $A$.", "latex": "x^\\top A x"},
        {"term": "normal equations", "definition": "$A^\\top A\\,x = A^\\top b$: what you get by setting the gradient of $\\|Ax - b\\|^2$ to zero; their solution is the least-squares fit."},
        {"term": "softmax", "definition": "$\\text{softmax}(z)_k = \\frac{e^{z_k}}{\\sum_j e^{z_j}}$: turns scores into probabilities that sum to 1."},
        {"term": "cross-entropy", "definition": "The loss $-\\sum_k y_k\\log p_k$ for a one-hot target $y$ and predicted probabilities $p$. With softmax outputs, its gradient w.r.t. the scores is $p - y$."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Twelve Knobs at Once",
                 "content": "Meena's app scores 3 dishes for a customer from 4 features (time of day, weather, past orders, budget) with a weight matrix: $z = Wx$, where $W$ is $3 \\times 4$. A loss $L$ measures how wrong the scores were.\n\nTraining needs one number per weight, 12 in all: how much $L$ changes when *that* weight changes. Arrange them like $W$ and you can update every weight in one line, $W \\leftarrow W - \\eta\\,\\frac{\\partial L}{\\partial W}$.\n\nThis chapter is about exactly these objects: gradients with respect to vectors and matrices, the **shapes** they must have, and a handful of identities that make deriving them quick. The big result: the gradient for $W$ is an outer product, $\\delta\\,x^\\top$."},
                {"id": "u-shape", "type": "callout",
                 "data": {"variant": "key-idea", "label": "The shape rule",
                          "body": "For a **scalar** $L$ and a parameter of any shape, the gradient has **the same shape as the parameter**: $\\frac{\\partial L}{\\partial x}$ is a vector like $x$, and the **[[gradient with respect to a matrix]]** $\\frac{\\partial L}{\\partial W}$ is a matrix like $W$, with entries $\\frac{\\partial L}{\\partial W_{ij}}$.\n\nThat's the convention in code (PyTorch's `.grad`, NumPy derivations). MML writes the gradient of a scalar as a **row** $1 \\times n$ (numerator layout, to match Jacobians): the same numbers, transposed. Pick one **[[layout convention]]** and check every formula's shape; a shape mismatch is the fastest way to spot a wrong derivation."}},
                {"id": "u-identities", "type": "comparison",
                 "data": {"headers": ["Scalar function", "Gradient (same shape as the variable)", "Compare (1 variable)"],
                          "items": [
                              ["$a^\\top x$", "$a$", "$(ax)' = a$"],
                              ["$x^\\top x = \\|x\\|^2$", "$2x$", "$(x^2)' = 2x$"],
                              ["$x^\\top A x$", "$(A + A^\\top)\\,x$  ($= 2Ax$ if $A$ symmetric)", "$(ax^2)' = 2ax$"],
                              ["$\\|Ax - b\\|^2$", "$2A^\\top(Ax - b)$", "$((ax - b)^2)' = 2a(ax - b)$"],
                              ["$a^\\top X b$ (w.r.t. matrix $X$)", "$a\\,b^\\top$", "$(axb)' = ab$"],
                              ["$\\operatorname{tr}(AX)$ (w.r.t. $X$)", "$A^\\top$", "$(ax)' = a$"]]}},
                {"id": "u-we-quad", "type": "worked-example", "title": "Checking the quadratic-form identity by hand",
                 "data": [
                     {"label": "Set-up", "content": "$A = \\begin{bmatrix} 2 & 1 \\\\ 0 & 3 \\end{bmatrix}$ (not symmetric), $x = (1, 2)$."},
                     {"label": "Write it out", "content": "$x^\\top Ax = 2x_1^2 + x_1x_2 + 3x_2^2$, which is $16$ at $(1, 2)$."},
                     {"label": "Partials", "content": "$\\frac{\\partial}{\\partial x_1} = 4x_1 + x_2 = 6$, $\\frac{\\partial}{\\partial x_2} = x_1 + 6x_2 = 13$."},
                     {"label": "Identity", "content": "$(A + A^\\top)x = \\begin{bmatrix} 4 & 1 \\\\ 1 & 6 \\end{bmatrix}\\begin{bmatrix} 1 \\\\ 2 \\end{bmatrix} = \\begin{bmatrix} 6 \\\\ 13 \\end{bmatrix}$ ✓. Using $2Ax = (8, 12)$ would be wrong: $A$ isn't symmetric."}],
                 "meta": {"insight": "When in doubt, expand a tiny $2 \\times 2$ case and compare; that's how all these identities are proved."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "The gradient of $\\|x\\|^2$ is $2x$. At $x = (3, 4)$, what is its second entry?",
                          "format": "numeric", "answer": "8",
                          "explanation": "$2x = (6, 8)$."}},
                {"id": "u-lsq", "type": "worked-example", "title": "Least squares by setting the gradient to zero",
                 "data": [
                     {"label": "Problem", "content": "Find $x$ minimising $\\|Ax - b\\|^2$, with $A = \\begin{bmatrix} 1 & 2 \\\\ 3 & 4 \\\\ 5 & 6 \\end{bmatrix}$ and $b = (1, 1, 1)$."},
                     {"label": "Gradient", "content": "$\\nabla = 2A^\\top(Ax - b)$. Shape check: $A^\\top$ is $2 \\times 3$, $Ax - b$ is $3 \\times 1$, result $2 \\times 1$ like $x$ ✓. At $x = (1, 0)$: residual $(0, 2, 4)$, loss 20, gradient $(52, 64)$."},
                     {"label": "Set to zero", "content": "$A^\\top A\\,x = A^\\top b$: the **[[normal equations]]**. Here they give $x = (-1, 1)$, which fits all three equations exactly."},
                     {"label": "Link", "content": "This is A2.5's projection onto the column space, now derived with calculus. Linear regression (B2) is this formula."}],
                 "meta": {"insight": "Many closed-form ML solutions come from 'gradient = 0' plus a matrix identity."}},
                {"id": "u-dense", "type": "callout",
                 "data": {"variant": "theorem", "label": "Gradients of a dense layer",
                          "body": "Let $z = Wx + c$ with $W \\in \\mathbb{R}^{m \\times n}$, and suppose we already know $\\delta = \\frac{\\partial L}{\\partial z} \\in \\mathbb{R}^m$ (the gradient arriving from later layers). Then\n\n$$\\frac{\\partial L}{\\partial W} = \\delta\\,x^\\top \\;(m \\times n), \\qquad \\frac{\\partial L}{\\partial x} = W^\\top\\delta \\;(n), \\qquad \\frac{\\partial L}{\\partial c} = \\delta \\;(m).$$\n\nThe weight gradient is an **[[outer product]]**: entry $(i, j)$ is $\\delta_i x_j$.",
                          "proof": "$z_i = \\sum_k W_{ik}x_k + c_i$, so $W_{ij}$ affects only $z_i$, with $\\frac{\\partial z_i}{\\partial W_{ij}} = x_j$. By the chain rule $\\frac{\\partial L}{\\partial W_{ij}} = \\frac{\\partial L}{\\partial z_i}x_j = \\delta_i x_j$. Similarly $x_j$ affects every $z_i$ with slope $W_{ij}$, so $\\frac{\\partial L}{\\partial x_j} = \\sum_i \\delta_i W_{ij} = (W^\\top\\delta)_j$; and $\\frac{\\partial z_i}{\\partial c_i} = 1$."}},
                {"id": "u-viz", "type": "visualizer", "title": "The weight gradient as a 3 × 4 grid, one cell per weight (rows = outputs, columns = inputs). Orange positive, blue negative",
                 "data": {"lens": "grid", "visualizerData": GRID_DW}},
                {"id": "u-we-grid", "type": "worked-example", "title": "Reading the gradient grid",
                 "data": [
                     {"label": "The numbers", "content": "The grid above is $\\delta\\,x^\\top$ for $\\delta = (0.5, -1, 2)$ and $x = (1, 0, 2, -1)$: entry $(i, j)$ is $\\delta_i x_j$."},
                     {"label": "Rows", "content": "Row $i$ is $\\delta_i$ times the whole input: output 3 had the biggest error signal ($\\delta_3 = 2$), so its weights get the biggest updates."},
                     {"label": "Columns", "content": "Column 2 is all zeros because $x_2 = 0$: a weight attached to a zero input can't have affected the loss, so it isn't changed."},
                     {"label": "Signs", "content": "Row 2 has the opposite sign pattern to rows 1 and 3, since $\\delta_2 < 0$."}],
                 "meta": {"insight": "Weight gradient = (error at the output) × (activity at the input). Neuroscientists call the rough analogue 'Hebbian': neurons that fire together, wire together."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: check the shapes",
                 "data": {"steps": [
                     {"content": "A layer has $W \\in \\mathbb{R}^{64 \\times 128}$, input $x \\in \\mathbb{R}^{128}$, and $\\delta \\in \\mathbb{R}^{64}$."},
                     {"content": "$\\delta\\,x^\\top$ is $(64 \\times 1)(1 \\times 128) = 64 \\times 128$, the shape of $W$ ✓."},
                     {"blank": True, "prompt": "How many numbers are in $\\frac{\\partial L}{\\partial W}$?", "format": "numeric", "answer": "8192"},
                     {"content": "And $W^\\top\\delta$ is $(128 \\times 64)(64) = 128$, the shape of $x$ ✓. Writing $W\\delta$ wouldn't even multiply."}],
                     "explanation": "$64 \\times 128$."}},
                {"id": "u-softmax", "type": "callout",
                 "data": {"variant": "theorem", "label": "Softmax + cross-entropy: the gradient is p − y",
                          "body": "A classifier turns scores $z$ into probabilities with the **[[softmax]]**, $p = \\text{softmax}(z)$, and is trained with **[[cross-entropy]]** $L = -\\sum_k y_k\\log p_k$ ($y$ one-hot). Despite the exponentials and logs, the gradient with respect to the scores is simply\n\n$$\\frac{\\partial L}{\\partial z} = p - y.$$\n\nFor $z = (2, 1, 0)$ and true class 0: $p \\approx (0.665, 0.245, 0.090)$, so $\\frac{\\partial L}{\\partial z} \\approx (-0.335, 0.245, 0.090)$. The true class's score is pushed up, the others down, each in proportion to how wrong it is.",
                          "proof": "With true class $c$, $L = -\\log p_c = -z_c + \\log\\sum_j e^{z_j}$. Differentiate in $z_k$: the first term gives $-1$ if $k = c$ (that's $-y_k$), and the second gives $\\frac{e^{z_k}}{\\sum_j e^{z_j}} = p_k$. So $\\frac{\\partial L}{\\partial z_k} = p_k - y_k$."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "A softmax classifier predicts $p = (0.98, 0.01, 0.01)$ and the true class is 0. How big is the gradient on the scores?",
                 "data": {"options": ["Large: the model must change a lot", "Tiny: about $(-0.02, 0.01, 0.01)$", "Exactly zero", "It depends on the learning rate"],
                          "answer": "Tiny.",
                          "explanation": "$p - y = (-0.02, 0.01, 0.01)$. A confident correct prediction barely changes; a confident wrong one ($p_c \\approx 0$) gets a gradient near $-1$ on the true class."}},
                {"id": "u-counter", "type": "counterexample", "title": "2Ax is not always the gradient of xᵀAx",
                 "content": "For $A = \\begin{bmatrix} 2 & 1 \\\\ 0 & 3 \\end{bmatrix}$ at $x = (1, 2)$, $2Ax = (8, 12)$ but the real gradient is $(6, 13)$.",
                 "meta": {"misconception": "$\\nabla(x^\\top Ax) = 2Ax$ for every matrix $A$.",
                          "correction": "In general it's $(A + A^\\top)x$. It reduces to $2Ax$ only for symmetric $A$ (covariance matrices, Hessians, $A^\\top A$, the usual cases in ML)."}},
                {"id": "u-pitfall", "type": "pitfall",
                 "meta": {"misconception": "$\\frac{\\partial L}{\\partial W} = x\\,\\delta^\\top$ or $W\\delta$: any arrangement of the right symbols will do.",
                          "correction": "Check shapes: the gradient must be $m \\times n$ like $W$, so it is $\\delta\\,x^\\top$ ($m \\times 1$ times $1 \\times n$), and the input gradient must be $n$-dimensional like $x$, so it is $W^\\top\\delta$. Then confirm with finite differences."}},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "The gradient of a scalar w.r.t. a vector or matrix has the variable's shape (code convention); MML's numerator layout writes the transpose.",
                     "Identities: $\\nabla a^\\top x = a$, $\\nabla\\|x\\|^2 = 2x$, $\\nabla x^\\top Ax = (A + A^\\top)x$, $\\nabla\\|Ax - b\\|^2 = 2A^\\top(Ax - b)$, $\\nabla_X a^\\top Xb = ab^\\top$.",
                     "Setting $2A^\\top(Ax - b) = 0$ gives the normal equations of least squares.",
                     "Dense layer: $\\partial L/\\partial W = \\delta x^\\top$, $\\partial L/\\partial x = W^\\top\\delta$, $\\partial L/\\partial c = \\delta$.",
                     "Softmax + cross-entropy: $\\partial L/\\partial z = p - y$.",
                     "Always check shapes, then check numbers with finite differences."],
                     "formulas": ["\\frac{\\partial L}{\\partial W} = \\delta\\,x^\\top, \\quad \\frac{\\partial L}{\\partial x} = W^\\top\\delta",
                                  "\\nabla_x\\|Ax - b\\|^2 = 2A^\\top(Ax - b)",
                                  "\\frac{\\partial}{\\partial z}\\Big(-\\sum_k y_k\\log\\text{softmax}(z)_k\\Big) = p - y"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "xᵀAx, expanded and differentiated",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 3, "variable": "g2", "answer": "13"}]}},
                {"id": "r-code-lsq", "type": "runnable-code", "title": "The least-squares gradient, checked and set to zero",
                 "data": {"code": CODE_LSQ, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_LSQ}},
                {"id": "r-code-dense", "type": "runnable-code", "title": "Backward through a dense layer with softmax + cross-entropy",
                 "data": {"code": CODE_DENSE, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_DENSE}},
                {"id": "r-we-bilinear", "type": "worked-example", "title": "A gradient with respect to a matrix: aᵀXb",
                 "data": [
                     {"label": "Expand", "content": "$a^\\top Xb = \\sum_{i,j}a_iX_{ij}b_j$: each entry $X_{ij}$ appears once, multiplied by $a_ib_j$."},
                     {"label": "Gradient", "content": "$\\frac{\\partial}{\\partial X_{ij}} = a_ib_j$, so $\\frac{\\partial}{\\partial X}(a^\\top Xb) = a\\,b^\\top$."},
                     {"label": "Numbers", "content": "$a = (1, 2)$, $b = (3, 0, -1)$: $ab^\\top = \\begin{bmatrix} 3 & 0 & -1 \\\\ 6 & 0 & -2 \\end{bmatrix}$, $2 \\times 3$ like $X$."}],
                 "meta": {"insight": "The dense-layer result is this identity with $a = \\delta$ and $b = x$."}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["Layer $z = Wx$ with $W \\in \\mathbb{R}^{3 \\times 4}$, $x \\in \\mathbb{R}^4$, $\\delta = \\frac{\\partial L}{\\partial z} \\in \\mathbb{R}^3$.",
                                    "$\\frac{\\partial L}{\\partial W} = \\delta x^\\top$, a $3 \\times 4$ matrix.",
                                    "$\\frac{\\partial L}{\\partial x} = W\\delta$, a vector like $x$.",
                                    "Update: $W \\leftarrow W - \\eta\\,\\delta x^\\top$."],
                          "errorLine": 2,
                          "explanation": "$W\\delta$ doesn't even multiply ($3 \\times 4$ times $3$). It is $W^\\top\\delta$, $4 \\times 3$ times $3$, giving 4 numbers like $x$."}},
                {"id": "r-matching", "type": "matching", "title": "Match the function to its gradient",
                 "data": {"left": ["$a^\\top x$", "$\\|x\\|^2$", "$x^\\top Ax$, $A$ symmetric", "$\\|Ax - b\\|^2$", "$a^\\top Xb$ (w.r.t. $X$)"],
                          "right": ["$a$", "$2x$", "$2Ax$", "$2A^\\top(Ax - b)$", "$ab^\\top$"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Each mirrors a one-variable rule."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Shape of $\\partial L/\\partial W$", "back": "Same as $W$."},
                     {"front": "Dense layer: $\\partial L/\\partial W$", "back": "$\\delta\\,x^\\top$ (outer product)."},
                     {"front": "Dense layer: $\\partial L/\\partial x$", "back": "$W^\\top\\delta$."},
                     {"front": "$\\nabla\\|Ax - b\\|^2$", "back": "$2A^\\top(Ax - b)$."},
                     {"front": "Normal equations", "back": "$A^\\top Ax = A^\\top b$."},
                     {"front": "Softmax + cross-entropy gradient", "back": "$p - y$."},
                     {"front": "$\\nabla x^\\top Ax$ in general", "back": "$(A + A^\\top)x$."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain why the weight gradient of a dense layer is δxᵀ, and how you'd convince yourself the shapes are right.",
                          "minChars": 80,
                          "modelAnswer": "Weight W_ij only affects output z_i, and it does so with slope x_j, so by the chain rule ∂L/∂W_ij = δ_i x_j. Collecting these gives the outer product δ xᵀ. Its shape is (m × 1)(1 × n) = m × n, the same as W, which is what an update W − η∂L/∂W needs; a finite-difference check confirms the numbers.",
                          "rubric": ["W_ij affects only z_i, with slope x_j", "Chain rule gives δ_i x_j → outer product", "Shape matches W; verify numerically"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Compute the gradient of $\\|Ax - b\\|^2$ for $A = \\begin{bmatrix} 1 & 0 \\\\ 0 & 2 \\end{bmatrix}$, $b = (1, 1)$ at $x = (0, 0)$.",
                 "solution": "$Ax - b = (-1, -1)$, $2A^\\top(Ax - b) = 2\\,(-1, -2) = (-2, -4)$."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "Softmax scores give $p = (0.2, 0.7, 0.1)$ and the true class is 0. What is $\\frac{\\partial L}{\\partial z}$, and which score moves the most when we step against it?",
                 "solution": "$p - y = (-0.8, 0.7, 0.1)$. Stepping against it raises $z_0$ by the most ($0.8\\eta$) and lowers $z_1$ by $0.7\\eta$, the confidently wrong class."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "Why must the gradient with respect to $W$ have exactly $W$'s shape?",
                 "solution": "Because we update elementwise, $W - \\eta\\,\\frac{\\partial L}{\\partial W}$: there must be one partial derivative per weight, in the same position. Any other shape is a sign of a wrong derivation."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "$W \\in \\mathbb{R}^{64 \\times 128}$. How many entries does $\\frac{\\partial L}{\\partial W}$ have?",
                     "answer": "8192", "hint": "Same shape as $W$."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "For $A = \\begin{bmatrix} 2 & 1 \\\\ 0 & 3 \\end{bmatrix}$ and $x = (1, 2)$, what is the first entry of $\\nabla(x^\\top Ax)$?",
                     "answer": "6", "hint": "$(A + A^\\top)x$."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "For $\\delta = (0.5, -1, 2)$ and $x = (1, 0, 2, -1)$, what is entry $(3, 3)$ of $\\delta x^\\top$?",
                     "answer": "4", "hint": "$\\delta_3 x_3$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "Softmax probabilities $p = (0.5, 0.5)$, true class 0. What is $\\frac{\\partial L}{\\partial z_0}$?",
                     "answer": "-0.5", "hint": "$p_0 - y_0$."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "At $x = (1, 0)$, the residual of $A = \\begin{bmatrix} 1 & 2 \\\\ 3 & 4 \\\\ 5 & 6 \\end{bmatrix}$, $b = (1, 1, 1)$ is $(0, 2, 4)$. What is the loss $\\|Ax - b\\|^2$?",
                     "answer": "20", "hint": "$0 + 4 + 16$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `dense_backward(W, x, dz)` returning `(dW, dx, dc)` for $z = Wx + c$.",
                     "initialCode": "import numpy as np\n\ndef dense_backward(W, x, dz):\n    # TODO\n    pass\n\nW = np.arange(12.).reshape(3, 4)\ndW, dx, dc = dense_backward(W, np.ones(4), np.array([1., 0., -1.]))\nprint(dW.shape, dx.shape, dc.shape)",
                     "solution": "import numpy as np\n\ndef dense_backward(W, x, dz):\n    return np.outer(dz, x), W.T @ dz, dz\n\nW = np.arange(12.).reshape(3, 4)\ndW, dx, dc = dense_backward(W, np.ones(4), np.array([1., 0., -1.]))\nprint(dW.shape, dx.shape, dc.shape)",
                     "expected": "(3, 4) (4,) (3,)",
                     "tests": "import numpy as np\nW = np.array([[1., 0., -1., 2.], [0., 1., 1., 0.], [2., -1., 0., 1.]])\nx = np.array([1., 0., 2., -1.])\ndz = np.array([0.5, -1., 2.])\ndW, dx, dc = dense_backward(W, x, dz)\nassert np.allclose(dW, [[0.5, 0, 1, -0.5], [-1, 0, -2, 1], [2, 0, 4, -2]])\nassert np.allclose(dx, W.T @ dz) and np.allclose(dc, dz)",
                     "hints": ["`np.outer(dz, x)` builds $\\delta x^\\top$.", "The input gradient uses the transpose: `W.T @ dz`."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write a stable `softmax(z)` and `softmax_ce_grad(z, y)` $= p - y$.",
                     "initialCode": "import numpy as np\n\ndef softmax(z):\n    # TODO\n    pass\n\ndef softmax_ce_grad(z, y):\n    # TODO\n    pass\n\nprint(softmax_ce_grad(np.array([0., 0.]), np.array([1., 0.])))",
                     "solution": "import numpy as np\n\ndef softmax(z):\n    e = np.exp(z - np.max(z))\n    return e / e.sum()\n\ndef softmax_ce_grad(z, y):\n    return softmax(z) - y\n\nprint(softmax_ce_grad(np.array([0., 0.]), np.array([1., 0.])))",
                     "expected": "[-0.5  0.5]",
                     "tests": "import numpy as np\nassert np.allclose(softmax(np.array([1000., 1000.])), [0.5, 0.5]), 'subtract the max first'\np = softmax(np.array([2., 1., 0.]))\nassert np.isclose(p.sum(), 1)\nassert np.allclose(softmax_ce_grad(np.array([2., 1., 0.]), np.array([1., 0., 0.])), p - np.array([1., 0., 0.]))",
                     "hints": ["`np.exp(z - np.max(z))` avoids overflow.", "The gradient is just `softmax(z) - y`."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Why is column $j$ of $\\frac{\\partial L}{\\partial W} = \\delta x^\\top$ zero when $x_j = 0$?",
                     "options": ["A bug", "Weights attached to a zero input had no effect on the output, so the loss doesn't depend on them (at this example)", "Because $\\delta_j = 0$", "Because $W_j = 0$"], "correctAnswer": 1,
                     "explanation": "$\\partial z_i / \\partial W_{ij} = x_j = 0$."},
                    {"id": "pcon-2", "question": "MML writes the gradient of a scalar w.r.t. $x \\in \\mathbb{R}^n$ as a $1 \\times n$ row; PyTorch stores it like $x$. What's the relationship?",
                     "options": ["Completely different numbers", "The same numbers, transposed: two layout conventions", "PyTorch's is the Hessian", "MML's is approximate"], "correctAnswer": 1,
                     "explanation": "Numerator vs denominator layout."},
                    {"id": "pcon-3", "question": "Setting $\\nabla_x\\|Ax - b\\|^2 = 0$ leads to…",
                     "options": ["$Ax = 0$", "The normal equations $A^\\top Ax = A^\\top b$", "$x = b$", "$A = I$"], "correctAnswer": 1,
                     "explanation": "$2A^\\top(Ax - b) = 0$."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? (Select all.)",
             "options": ["$\\frac{\\partial L}{\\partial W}$ has the same shape as $W$", "$\\nabla(x^\\top Ax) = 2Ax$ for every square $A$", "For $z = Wx$, $\\frac{\\partial L}{\\partial W} = \\delta x^\\top$", "Softmax + cross-entropy has gradient $p - y$ w.r.t. the scores", "$\\nabla\\|Ax - b\\|^2 = 2A^\\top(Ax - b)$"],
             "correctAnswer": [0, 2, 3, 4],
             "explanation": "$2Ax$ only for symmetric $A$; in general $(A + A^\\top)x$."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "For $A = \\begin{bmatrix} 2 & 1 \\\\ 0 & 3 \\end{bmatrix}$, $x = (1, 2)$: what is the second entry of $\\nabla(x^\\top Ax)$?",
             "correctAnswer": "13",
             "explanation": "$(A + A^\\top)x = (6, 13)$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "For $z = Wx$ with $W \\in \\mathbb{R}^{3 \\times 4}$, the input gradient is $W\\delta$.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: $W^\\top\\delta$; $W\\delta$ doesn't have compatible shapes."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "$W \\in \\mathbb{R}^{10 \\times 784}$. How many entries does $\\frac{\\partial L}{\\partial W}$ have?",
             "correctAnswer": "7840",
             "explanation": "Same shape as $W$."},
            {"id": "q5", "type": "mcq", "dimension": "Theory",
             "question": "What is $\\frac{\\partial}{\\partial X}(a^\\top Xb)$?",
             "options": ["$a^\\top b$", "$a\\,b^\\top$", "$b\\,a^\\top$", "$X$"], "correctAnswer": 1,
             "explanation": "Entry $(i, j)$ is $a_ib_j$."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "Softmax output $p = (0.2, 0.7, 0.1)$, true class 0. What is $\\frac{\\partial L}{\\partial z_0}$?",
             "correctAnswer": "-0.8",
             "explanation": "$p_0 - 1 = -0.8$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This backward pass crashes with a shape error for a $3 \\times 4$ layer. What's wrong?",
             "code": "def dense_backward(W, x, dz):\n    dW = np.outer(x, dz)        # (4, 3)\n    dx = W @ dz                 # error!\n    return dW, dx, dz",
             "options": ["Both are transposed: use `np.outer(dz, x)` (3 × 4, like W) and `W.T @ dz` (4, like x)", "Use `np.dot` instead of `@`", "`dz` should be squared", "Nothing; reshape x"], "correctAnswer": 0,
             "explanation": "Match each gradient to the shape of what it's the gradient of."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "Your hand-derived weight gradient has the right shape but disagrees with finite differences by a factor of exactly 2. What's the most likely cause?",
             "options": ["A dropped factor 2 from differentiating a square (e.g. $\\|r\\|^2 \\to 2r$), or a symmetric-matrix shortcut used on a non-symmetric matrix", "Finite differences are always off by 2", "The learning rate", "The shape is wrong after all"], "correctAnswer": 0,
             "explanation": "Constant-factor mismatches usually come from squares or symmetry assumptions."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for deriving and trusting a new matrix gradient.",
             "items": ["Compare with finite differences on a random small example", "Write the scalar loss in index form", "Differentiate one entry, e.g. $\\partial L/\\partial W_{ij}$", "Reassemble into matrix form and check the shape"],
             "correctAnswer": [1, 2, 3, 0],
             "explanation": "Index form, one entry, matrix form + shapes, numerical check."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"Derive the gradient of the weights of a linear layer, and of softmax cross-entropy.\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["$z = Wx + c$: $\\partial L/\\partial W = \\delta x^\\top$, $\\partial L/\\partial x = W^\\top\\delta$, $\\partial L/\\partial c = \\delta$",
                               "Shapes match the parameters (justify via $\\partial z_i/\\partial W_{ij} = x_j$)",
                               "Softmax + cross-entropy: $\\partial L/\\partial z = p - y$, from $L = -z_c + \\log\\sum e^{z_j}$"],
             "explanation": "The two derivations every ML interview expects."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Matrix calculus you can trust.** NumPy is available.\n\n1. `numerical_grad(f, X)` for an array `X` of any shape, then `lsq_grad(A, x, b)` $= 2A^\\top(Ax - b)$ checked against it, and `solve_normal(A, b)` where that gradient is zero.\n2. Identities: `quad_grad(A, x)` (careful: $A$ may not be symmetric) and `bilinear_grad(a, b)`, the gradient of $a^\\top Xb$ w.r.t. the matrix $X$.\n3. Layers: a stable `softmax`, `softmax_ce_grad(z, y)` $= p - y$, and `dense_backward(W, x, dz)` returning $(\\delta x^\\top, W^\\top\\delta, \\delta)$, all checked numerically.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Least squares", "description": "Any-shape numerical gradients and the least-squares gradient.", "tests": M1_TESTS},
                {"id": "m2", "title": "Identities", "description": "Quadratic forms and a gradient with respect to a matrix.", "tests": M2_TESTS},
                {"id": "m3", "title": "A layer's backward pass", "description": "Softmax + cross-entropy and a dense layer.", "tests": M3_TESTS},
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
