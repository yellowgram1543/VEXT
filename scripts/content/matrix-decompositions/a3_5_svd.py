"""
Generates A3.5 "Singular Value Decomposition" (MML ch. 4.5, plus condition number and pseudo-inverse,
written in our own words).

Run from the repo root:
    python3 scripts/content/matrix-decompositions/a3_5_svd.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "matrix-decompositions", "chapters", "05-singular-value-decomposition.json")

PURPLE, DARK, ORANGE, BLUE = "#7B287D", "#330C2F", "#E07A5F", "#3D8BFD"
R2 = math.sqrt(2)


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def sv(A):
    return np.linalg.svd(np.asarray(A, float), compute_uv=False)


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
A = np.array([[2.0, 2], [-1, 1]])
assert np.allclose(A.T @ A, [[5, 3], [3, 5]]) and np.allclose(np.linalg.eigvalsh(A.T @ A), [2, 8])
assert np.allclose(sv(A), [2 * R2, R2])
V = np.array([[1, 1], [1, -1]]) / R2
U = np.array([[1, 0], [0, -1.0]])
S = np.diag([2 * R2, R2])
assert np.allclose(A @ V[:, 0] / (2 * R2), U[:, 0]) and np.allclose(A @ V[:, 1] / R2, U[:, 1])
assert np.allclose(U @ S @ V.T, A)
assert np.allclose(2 * R2 * np.outer(U[:, 0], V[:, 0]) + R2 * np.outer(U[:, 1], V[:, 1]), A)
assert np.isclose(np.linalg.norm(A, 2), 2 * R2) and np.isclose(np.linalg.norm(A, 'fro') ** 2, 8 + 2)
assert np.isclose(np.linalg.cond(A), 2)
# Shear: eigenvalues 1, 1 but singular values phi, 1/phi
phi = (1 + math.sqrt(5)) / 2
assert np.allclose(sv([[1, 1], [0, 1]]), [phi, 1 / phi])
assert np.allclose(sv(np.diag([3, -5])), [5, 3]) and np.allclose(sv(np.diag([3, -7])), [7, 3])
# Symmetric with a negative eigenvalue: sigma = |lambda|
assert np.allclose(sv([[2, 3], [3, 2]]), [5, 1])
# Tall example: (1, 2, 2) column
c = np.array([[1.0], [2], [2]])
assert np.allclose(sv(c), [3]) and np.allclose(np.linalg.pinv(c), [[1 / 9, 2 / 9, 2 / 9]])
assert np.allclose(np.linalg.pinv(c), np.linalg.inv(c.T @ c) @ c.T)
# Condition number
B = np.array([[1, 1], [1, 1.0001]])
assert np.allclose(np.linalg.solve(B, [2, 2.0001]), [1, 1]) and np.allclose(np.linalg.solve(B, [2, 2.0002]), [0, 2])
assert 40000 < np.linalg.cond(B) < 40010
assert np.isclose(np.linalg.cond(0.1 * np.eye(10)), 1)
assert np.isclose(np.linalg.cond(B.T @ B), np.linalg.cond(B) ** 2, rtol=1e-6)
assert np.isclose(np.linalg.cond(np.diag([10, 0.5])), 20) and np.isclose(50 / 0.5, 100)
# Pseudo-inverse
assert np.allclose(np.linalg.pinv(np.diag([2.0, 0])), [[0.5, 0], [0, 0]]) and np.allclose(np.linalg.pinv(np.diag([4.0, 0])), [[0.25, 0], [0, 0]])
price = np.array([10, 12, 15, 20.0]); y = np.array([50, 44, 35, 22.0])
X = np.column_stack([np.ones(4), price, 100 * price])
assert np.linalg.matrix_rank(X) == 2
coef = np.linalg.pinv(X) @ y
assert np.allclose(X.T @ (y - X @ coef), 0)                         # least-squares residual
assert np.isclose(coef[2], 100 * coef[1])                            # minimum norm splits along (1, 100)
assert np.allclose(X @ np.linalg.pinv(X) @ X, X)
# Rank from singular values
assert np.linalg.matrix_rank(np.diag([7, 2, 0, 0])) == 2

# Code trace: sigma via the eigenvalues of A^T A (2 x 2)
TRACE_CODE = """a, b, c, d = 2, 2, -1, 1
p, q, r = a*a + c*c, a*b + c*d, b*b + d*d
t, det = p + r, p*r - q*q
lam1 = (t + (t*t - 4*det) ** 0.5) / 2
lam2 = (t - (t*t - 4*det) ** 0.5) / 2
sigma1 = lam1 ** 0.5"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in ns.items()}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert (TRACE[1]["vars"]["p"], TRACE[1]["vars"]["q"], TRACE[1]["vars"]["r"]) == (5, 3, 5)
assert TRACE[3]["vars"]["lam1"] == 8.0 and TRACE[4]["vars"]["lam2"] == 2.0 and TRACE[5]["vars"]["sigma1"] == 2.8284
TRACE[1]["note"] = "AᵀA = [[5, 3], [3, 5]]: symmetric, so the spectral theorem applies."
TRACE[3]["note"] = "Its eigenvalues are the squared singular values: 8 and 2."
TRACE[5]["note"] = "σ₁ = √8 = 2√2 ≈ 2.8284: the largest stretch A can apply."

CODE_SVD = """import numpy as np

A = np.array([[2.0, 2.0], [-1.0, 1.0]])
U, s, Vt = np.linalg.svd(A)            # NOTE: returns V transposed (Vt), and s as a 1-D array

print('singular values:', np.round(s, 4).tolist())
print('A == U diag(s) Vt:', np.allclose(U @ np.diag(s) @ Vt, A))
print('U, V orthogonal:', np.allclose(U.T @ U, np.eye(2)) and np.allclose(Vt @ Vt.T, np.eye(2)))
print('s^2 == eigenvalues of A^T A:', np.allclose(np.sort(s ** 2), np.linalg.eigvalsh(A.T @ A)))

shear = np.array([[1.0, 1.0], [0.0, 1.0]])
print('shear eigenvalues:', np.round(np.linalg.eigvals(shear).real, 4).tolist(),
      ' singular values:', np.round(np.linalg.svd(shear, compute_uv=False), 4).tolist())"""

CODE_COND = """import numpy as np

A = np.array([[1.0, 1.0], [1.0, 1.0001]])      # two nearly parallel equations
print('condition number:', round(np.linalg.cond(A)))

x1 = np.linalg.solve(A, np.array([2.0, 2.0001]))
x2 = np.linalg.solve(A, np.array([2.0, 2.0002]))   # b changed in the 4th decimal
print('x for b1:', np.round(x1, 6).tolist())
print('x for b2:', np.round(x2, 6).tolist())

print('cond of 0.1 * I (tiny det, but harmless):', round(np.linalg.cond(0.1 * np.eye(10)), 6))
print('cond(A^T A) == cond(A)^2:', np.isclose(np.linalg.cond(A.T @ A), np.linalg.cond(A) ** 2, rtol=1e-6))"""

OUT_SVD, OUT_COND = run(CODE_SVD), run(CODE_COND)
assert "singular values: [2.8284, 1.4142]" in OUT_SVD and "False" not in OUT_SVD and "[1.618, 0.618]" in OUT_SVD
assert "condition number: 40002" in OUT_COND and "x for b2: [0.0, 2.0]" in OUT_COND and "False" not in OUT_COND

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np

def my_svd(A):
    # TODO: thin SVD for A (m x n, m >= n) with independent columns, WITHOUT np.linalg.svd:
    # eigh(A^T A) gives the eigenvalues (sigma^2) and V; sort them largest first;
    # sigma = sqrt(eigenvalues); u_i = A v_i / sigma_i.  Return (U, s, V) with U m x n.
    pass

def condition_number(A):
    # TODO: sigma_max / sigma_min (use np.linalg.svd(A, compute_uv=False)); np.inf if sigma_min is 0
    pass

def error_amplification(A, b, db):
    # TODO: solve A x = b and A x2 = b + db; return
    # (|x2 - x| / |x|) / (|db| / |b|)  -- how much the relative error grew
    pass

def pinv(A, tol=1e-10):
    # TODO: pseudo-inverse V Sigma^+ U^T via np.linalg.svd(A, full_matrices=False):
    # invert singular values larger than tol * sigma_max, set the rest to 0
    pass

A = np.array([[2.0, 2.0], [-1.0, 1.0]])
print(my_svd(A))
'''

M1_TESTS = """import numpy as np
A = np.array([[2.0, 2], [-1, 1]])
U, s, V = my_svd(A)
assert np.allclose(s, [2 * np.sqrt(2), np.sqrt(2)]), 'singular values, largest first'
assert np.allclose(U @ np.diag(s) @ V.T, A)
assert np.allclose(U.T @ U, np.eye(2)) and np.allclose(V.T @ V, np.eye(2))
T = np.random.default_rng(0).normal(size=(6, 3))
U, s, V = my_svd(T)
assert U.shape == (6, 3) and s.shape == (3,) and V.shape == (3, 3)
assert np.allclose(s, np.linalg.svd(T, compute_uv=False)), 'matches NumPy'
assert np.allclose(U @ np.diag(s) @ V.T, T) and np.allclose(U.T @ U, np.eye(3))"""

M2_TESTS = """import numpy as np
assert np.isclose(condition_number(np.array([[2.0, 2], [-1, 1]])), 2)
assert np.isclose(condition_number(0.1 * np.eye(10)), 1), 'a tiny determinant is not ill-conditioning'
assert condition_number(np.array([[1.0, 2], [2, 4]])) == np.inf
B = np.array([[1.0, 1], [1, 1.0001]])
k = condition_number(B)
assert 4e4 < k < 4.01e4
amp = error_amplification(B, np.array([2.0, 2.0001]), np.array([0.0, 0.0001]))
assert amp > 1e4, 'a tiny change in b causes a huge change in x'
assert amp <= k * (1 + 1e-9), 'the condition number bounds the amplification'
assert np.isclose(error_amplification(np.eye(3), np.ones(3), np.array([0.1, 0, 0])), 1), 'the identity amplifies nothing'"""

M3_TESTS = """import numpy as np
assert np.allclose(pinv(np.diag([2.0, 0])), [[0.5, 0], [0, 0]]), 'zero singular values stay zero'
c = np.array([[1.0], [2], [2]])
assert np.allclose(pinv(c), [[1 / 9, 2 / 9, 2 / 9]])
T = np.random.default_rng(1).normal(size=(7, 4))
assert np.allclose(pinv(T), np.linalg.pinv(T))
price = np.array([10, 12, 15, 20.0]); y = np.array([50, 44, 35, 22.0])
X = np.column_stack([np.ones(4), price, 100 * price])
Xp = pinv(X)
assert np.allclose(X @ Xp @ X, X), 'A A+ A = A'
coef = Xp @ y
assert np.allclose(X.T @ (y - X @ coef), 0), 'still a least-squares solution, even with collinear columns'
assert np.isclose(coef[2], 100 * coef[1]), 'the minimum-norm solution shares the effect between the two collinear columns'"""

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "md-svd",
    "slug": "05-singular-value-decomposition",
    "title": "Singular Value Decomposition",
    "glossary": [
        {"term": "singular value decomposition", "definition": "$A = U\\Sigma V^\\top$ for **any** $m \\times n$ matrix: $U$ ($m \\times m$) and $V$ ($n \\times n$) orthogonal, $\\Sigma$ ($m \\times n$) diagonal with $\\sigma_1 \\geq \\sigma_2 \\geq \\dots \\geq 0$.", "latex": "A = U\\Sigma V^\\top"},
        {"term": "singular value", "definition": "A diagonal entry $\\sigma_i \\geq 0$ of $\\Sigma$: how much $A$ stretches along its $i$-th input direction. $\\sigma_i^2$ are the eigenvalues of $A^\\top A$.", "latex": "\\sigma_i"},
        {"term": "singular vectors", "definition": "The columns of $V$ (right singular vectors: input directions) and of $U$ (left singular vectors: output directions), with $A\\mathbf{v}_i = \\sigma_i\\mathbf{u}_i$."},
        {"term": "spectral norm", "definition": "$\\lVert A\\rVert_2 = \\sigma_1$: the largest factor by which $A$ can stretch a vector.", "latex": "\\lVert A\\rVert_2"},
        {"term": "condition number", "definition": "$\\kappa(A) = \\sigma_{\\max}/\\sigma_{\\min}$: how much relative errors in the data can be amplified when solving with $A$. 1 is perfect; huge means unreliable answers.", "latex": "\\kappa(A)"},
        {"term": "pseudo-inverse", "definition": "$A^+ = V\\Sigma^+U^\\top$, inverting only the nonzero singular values. $A^+\\mathbf{b}$ is the least-squares solution of smallest length; it exists for every matrix.", "latex": "A^+"},
        {"term": "thin SVD", "definition": "The economy version for tall $A$ ($m > n$): keep only the first $n$ columns of $U$, so $U$ is $m \\times n$ and $\\Sigma$ is $n \\times n$. `full_matrices=False` in NumPy."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "The Decomposition That Always Works",
                 "content": "Meena keeps a table of how many cups of each item her regulars buy per month: customers in the rows, items in the columns. It isn't square, so it has no eigenvalues, and even square matrices sometimes refuse to be diagonalised (the shear in A3.4). Yet hidden in that table is structure: a \"buys a lot\" pattern, a \"sweet tooth vs savoury\" pattern, and noise.\n\nOne decomposition finds such structure in **every** matrix, any shape, no conditions attached: the **singular value decomposition**. It's the most useful factorisation in data science, and it also answers two practical questions from earlier chapters: how close to singular is a matrix really (A3.1), and what do you do when the normal equations break (A2.5)?"},
                {"id": "u-def", "type": "callout",
                 "data": {"variant": "theorem", "label": "Theorem (Singular value decomposition)",
                          "body": "**Every** matrix $A \\in \\mathbb{R}^{m \\times n}$ can be written as\n\n$$A = U\\Sigma V^\\top,$$\n\nwhere $U \\in \\mathbb{R}^{m \\times m}$ and $V \\in \\mathbb{R}^{n \\times n}$ are orthogonal, and $\\Sigma \\in \\mathbb{R}^{m \\times n}$ is zero except for the **[[singular value]]s** $\\sigma_1 \\geq \\sigma_2 \\geq \\dots \\geq 0$ on its diagonal. This is the **[[singular value decomposition]]** (SVD). The columns of $V$ and $U$ are the right and left **[[singular vectors]]**, linked by $A\\mathbf{v}_i = \\sigma_i\\mathbf{u}_i$.",
                          "proof": "(Sketch.) $A^\\top A$ is symmetric and positive semidefinite, so by the spectral theorem (A3.4) $A^\\top A = V\\Lambda V^\\top$ with orthonormal $V$ and eigenvalues $\\lambda_i \\geq 0$. Set $\\sigma_i = \\sqrt{\\lambda_i}$ and, for $\\sigma_i > 0$, $\\mathbf{u}_i = A\\mathbf{v}_i / \\sigma_i$. These $\\mathbf{u}_i$ are orthonormal: $\\mathbf{u}_i^\\top\\mathbf{u}_j = \\mathbf{v}_i^\\top A^\\top A\\mathbf{v}_j / (\\sigma_i\\sigma_j) = \\lambda_j\\mathbf{v}_i^\\top\\mathbf{v}_j / (\\sigma_i\\sigma_j)$, which is 1 if $i = j$ and 0 otherwise. Extend them to an orthonormal basis of $\\mathbb{R}^m$ to get $U$; then $AV = U\\Sigma$."}},
                {"id": "u-geometry", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Rotate, stretch, rotate",
                          "body": "Read $U\\Sigma V^\\top\\mathbf{x}$ right to left: $V^\\top$ **rotates** (or reflects) so the special input directions $\\mathbf{v}_i$ line up with the axes; $\\Sigma$ **stretches** axis $i$ by $\\sigma_i$ (and may change the dimension); $U$ **rotates** the result into place. So **every** linear map is a rotation, an axis-aligned stretch and another rotation. The unit circle always becomes an ellipse whose semi-axes are $\\sigma_1\\mathbf{u}_1$ and $\\sigma_2\\mathbf{u}_2$."}},
                {"id": "u-viz", "type": "visualizer", "title": "A = [[2, 2], [−1, 1]]: the unit square's corners (1, 1) and (1, −1) are the input directions v₁, v₂, stretched by 2√2 and √2",
                 "data": {"lens": "matrix-transform", "visualizerData": {
                     "matrix": [[2, 2], [-1, 1]], "editable": True, "animate": True,
                     "show": ["grid", "unit-square", "determinant"],
                     "vectors": [{"x": round(1 / R2, 4), "y": round(1 / R2, 4), "label": "v1", "color": PURPLE},
                                 {"x": round(1 / R2, 4), "y": round(-1 / R2, 4), "label": "v2", "color": ORANGE}],
                     "presets": [
                         {"label": "A = [[2,2],[−1,1]]", "matrix": [[2, 2], [-1, 1]]},
                         {"label": "Vᵀ (a reflection here)", "matrix": [[round(1 / R2, 4), round(1 / R2, 4)], [round(1 / R2, 4), round(-1 / R2, 4)]]},
                         {"label": "Σ (stretch)", "matrix": [[round(2 * R2, 4), 0], [0, round(R2, 4)]]},
                         {"label": "Shear", "matrix": [[1, 1], [0, 1]]}]}}},
                {"id": "u-compute", "type": "callout",
                 "data": {"variant": "key-idea", "label": "How to compute it (by hand)",
                          "body": "1. Form $A^\\top A$ (symmetric, $n \\times n$).\n2. Its eigenvalues are $\\sigma_i^2$; its orthonormal eigenvectors are the $\\mathbf{v}_i$. Sort largest first.\n3. $\\sigma_i = \\sqrt{\\lambda_i}$ and $\\mathbf{u}_i = A\\mathbf{v}_i / \\sigma_i$.\n\nLibraries use cleverer algorithms that never form $A^\\top A$ (it squares the condition number, see below), but the result is the same."}},
                {"id": "u-we", "type": "worked-example", "title": "The SVD of [[2, 2], [−1, 1]]",
                 "data": [
                     {"label": "AᵀA", "content": "$A^\\top A = \\begin{bmatrix} 2 & -1 \\\\ 2 & 1 \\end{bmatrix}\\begin{bmatrix} 2 & 2 \\\\ -1 & 1 \\end{bmatrix} = \\begin{bmatrix} 5 & 3 \\\\ 3 & 5 \\end{bmatrix}$."},
                     {"label": "Eigen-pairs", "content": "Eigenvalues 8 and 2, eigenvectors $\\mathbf{v}_1 = \\tfrac{1}{\\sqrt2}(1, 1)$, $\\mathbf{v}_2 = \\tfrac{1}{\\sqrt2}(1, -1)$. So $\\sigma_1 = \\sqrt8 = 2\\sqrt2$, $\\sigma_2 = \\sqrt2$."},
                     {"label": "Left vectors", "content": "$A\\mathbf{v}_1 = \\tfrac{1}{\\sqrt2}(4, 0)$, divided by $2\\sqrt2$: $\\mathbf{u}_1 = (1, 0)$. $\\;A\\mathbf{v}_2 = \\tfrac{1}{\\sqrt2}(0, -2)$, divided by $\\sqrt2$: $\\mathbf{u}_2 = (0, -1)$."},
                     {"label": "Assemble", "content": "$A = \\underbrace{\\begin{bmatrix} 1 & 0 \\\\ 0 & -1 \\end{bmatrix}}_{U}\\underbrace{\\begin{bmatrix} 2\\sqrt2 & 0 \\\\ 0 & \\sqrt2 \\end{bmatrix}}_{\\Sigma}\\underbrace{\\tfrac{1}{\\sqrt2}\\begin{bmatrix} 1 & 1 \\\\ 1 & -1 \\end{bmatrix}}_{V^\\top}$ ✓"}],
                 "meta": {"insight": "The input direction $(1, 1)$ is stretched the most and lands on the $x$-axis; $(1, -1)$ is stretched least and lands pointing down."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: the largest singular value",
                 "data": {"steps": [
                     {"content": "For $A = \\begin{bmatrix} 2 & 2 \\\\ -1 & 1 \\end{bmatrix}$, $A^\\top A = \\begin{bmatrix} 5 & 3 \\\\ 3 & 5 \\end{bmatrix}$, with trace 10 and determinant $25 - 9 = 16$."},
                     {"content": "Its eigenvalues solve $\\lambda^2 - 10\\lambda + 16 = 0$, i.e. $(\\lambda - 8)(\\lambda - 2) = 0$."},
                     {"blank": True, "prompt": "So $\\sigma_1^2$, the larger eigenvalue, is…", "format": "numeric", "answer": "8"},
                     {"content": "$\\sigma_1 = \\sqrt8 \\approx 2.828$: no unit vector gets stretched by more than that."}],
                     "explanation": "$\\sigma_1^2 = 8$."}},
                {"id": "u-facts", "type": "callout",
                 "data": {"variant": "theorem", "label": "What the singular values tell you",
                          "body": "- **Rank** = the number of nonzero singular values.\n- **Largest stretch:** $\\max_{\\lVert\\mathbf{x}\\rVert = 1}\\lVert A\\mathbf{x}\\rVert = \\sigma_1$, the **[[spectral norm]]** $\\lVert A\\rVert_2$. Smallest stretch (square $A$): $\\sigma_n$.\n- **Frobenius norm:** $\\lVert A\\rVert_F^2 = \\sum_{ij}a_{ij}^2 = \\sum_i\\sigma_i^2$.\n- **Determinant (square):** $|\\det A| = \\sigma_1\\sigma_2\\cdots\\sigma_n$.\n- **Sum of rank-1 pieces:** $A = \\sum_i \\sigma_i\\mathbf{u}_i\\mathbf{v}_i^\\top$, ordered by importance. Keeping only the first few is the topic of A3.6."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "What is the **largest** singular value of $\\begin{bmatrix} 3 & 0 \\\\ 0 & -5 \\end{bmatrix}$?",
                          "format": "numeric", "answer": "5",
                          "explanation": "It stretches the $y$-axis by 5 (and flips it; the flip goes into $U$). Singular values are never negative: they're $5$ and $3$."}},
                {"id": "u-vs-eig", "type": "comparison",
                 "data": {"headers": ["", "Eigendecomposition $PDP^{-1}$", "SVD $U\\Sigma V^\\top$"],
                          "items": [
                              ["Works for", "some square matrices", "every matrix, any shape"],
                              ["Basis matrices", "one ($P$), often not orthogonal", "two ($U$, $V$), always orthogonal"],
                              ["Diagonal entries", "eigenvalues: any sign, possibly complex", "singular values: real, $\\geq 0$, sorted"],
                              ["Meaning", "directions $A$ maps to themselves", "input directions $\\mathbf{v}_i$ mapped to output directions $\\mathbf{u}_i$"],
                              ["Coincide when", "$A$ is symmetric positive semidefinite", "(then $U = V = Q$, $\\Sigma = \\Lambda$)"]]}},
                {"id": "u-counter", "type": "counterexample", "title": "Singular values are not |eigenvalues|",
                 "content": "The shear $\\begin{bmatrix} 1 & 1 \\\\ 0 & 1 \\end{bmatrix}$ has eigenvalues $1, 1$, but singular values $\\varphi \\approx 1.618$ and $1/\\varphi \\approx 0.618$ (the golden ratio again!). It stretches some direction by 62% and squashes another, even though no direction is just scaled.",
                 "meta": {"misconception": "The singular values are just the absolute values of the eigenvalues.",
                          "correction": "That's true only for symmetric matrices (e.g. $\\begin{bmatrix} 2 & 3 \\\\ 3 & 2 \\end{bmatrix}$: eigenvalues $5, -1$, singular values $5, 1$). In general compute them from $A^\\top A$."}},
                {"id": "u-cond", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Condition number)",
                          "body": "For an invertible square $A$ (or any full-rank $A$), the **[[condition number]]** is\n\n$$\\kappa(A) = \\frac{\\sigma_{\\max}}{\\sigma_{\\min}} \\geq 1.$$\n\nWhen solving $A\\mathbf{x} = \\mathbf{b}$, a relative error in $\\mathbf{b}$ can grow by up to a factor $\\kappa$ in $\\mathbf{x}$: $\\frac{\\lVert\\Delta\\mathbf{x}\\rVert}{\\lVert\\mathbf{x}\\rVert} \\leq \\kappa(A)\\frac{\\lVert\\Delta\\mathbf{b}\\rVert}{\\lVert\\mathbf{b}\\rVert}$. Rule of thumb: you lose about $\\log_{10}\\kappa$ correct digits. Orthogonal matrices have $\\kappa = 1$; singular ones $\\kappa = \\infty$. **This** is the honest measure of \"nearly singular\" that A3.1 promised: $0.1\\,I_{10}$ has determinant $10^{-10}$ but $\\kappa = 1$."}},
                {"id": "u-we-cond", "type": "worked-example", "title": "An ill-conditioned system in action",
                 "data": [
                     {"label": "Two nearly parallel equations", "content": "$x + y = 2$ and $x + 1.0001y = 2.0001$. Solution: $(1, 1)$."},
                     {"label": "Nudge the data", "content": "Change the right side to $2.0002$ (a 0.005% change): the solution jumps to $(0, 2)$."},
                     {"label": "Why", "content": "$\\begin{bmatrix} 1 & 1 \\\\ 1 & 1.0001 \\end{bmatrix}$ has $\\sigma_1 \\approx 2$ and $\\sigma_2 \\approx 0.00005$, so $\\kappa \\approx 40{,}000$: errors get amplified about 40,000 times. The lines are so nearly parallel that a tiny shift moves their crossing point far."},
                     {"label": "Lesson", "content": "With real data (measured to 3–4 digits), this system's answer is essentially meaningless. No algorithm can fix that: it's the problem, not the solver."}],
                 "meta": {"insight": "$\\kappa(A^\\top A) = \\kappa(A)^2$, which is exactly why the normal equations (A2.5) lose twice as many digits as QR or SVD."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "A feature matrix has singular values from $\\sigma_1 = 10$ down to $\\sigma_n = 0.001$. Roughly how many digits of accuracy might a least-squares fit lose?",
                 "data": {"options": ["About 1", "About 4", "About 12", "None"],
                          "answer": "About 4.",
                          "explanation": "$\\kappa = 10 / 0.001 = 10^4$, and you lose about $\\log_{10}\\kappa = 4$ digits. Through the normal equations, $\\kappa^2 = 10^8$: about 8 digits."}},
                {"id": "u-pinv", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Pseudo-inverse)",
                          "body": "For any $A = U\\Sigma V^\\top$, the (Moore–Penrose) **[[pseudo-inverse]]** is\n\n$$A^+ = V\\Sigma^+U^\\top,$$\n\nwhere $\\Sigma^+$ is $\\Sigma$ transposed with every **nonzero** $\\sigma_i$ replaced by $1/\\sigma_i$ (zeros stay zero). Then $\\hat{\\mathbf{x}} = A^+\\mathbf{b}$ is the least-squares solution of $A\\mathbf{x} \\approx \\mathbf{b}$, and among all least-squares solutions, the **shortest** one. If $A$ is invertible, $A^+ = A^{-1}$; if it has independent columns, $A^+ = (A^\\top A)^{-1}A^\\top$ (A2.5). But $A^+$ exists even when the normal equations break."}},
                {"id": "u-we-pinv", "type": "worked-example", "title": "Rescuing the rupees-and-paise regression",
                 "data": [
                     {"label": "The problem (A2.5)", "content": "A regression with columns \"intercept\", \"price in rupees\" and \"price in paise\" ($= 100 \\times$ rupees) has dependent columns: $X^\\top X$ is singular and `inv` crashes."},
                     {"label": "Pseudo-inverse", "content": "$X$ has rank 2, so one singular value is 0. $X^+$ simply ignores that direction: $\\hat{\\mathbf{c}} = X^+\\mathbf{y}$ still makes the residual orthogonal to every column."},
                     {"label": "Which answer?", "content": "Infinitely many coefficient vectors fit equally well (shift weight between the two price columns). $X^+$ picks the shortest, which splits the price effect between them in the ratio $1 : 100$."},
                     {"label": "Moral", "content": "The pseudo-inverse gives a sensible, stable answer instead of crashing, but dropping the redundant column is still the better fix: the split is arbitrary."}],
                 "meta": {"insight": "`np.linalg.lstsq` and `np.linalg.pinv` both use the SVD internally."}},
                {"id": "u-pitfall", "type": "pitfall",
                 "meta": {"misconception": "`U, s, V = np.linalg.svd(A)` returns $V$, and `U @ np.diag(s) @ V` rebuilds $A$.",
                          "correction": "NumPy returns $V^\\top$ (often named `Vh` or `Vt`), and `s` as a 1-D array of singular values, largest first. Rebuild with `U @ np.diag(s) @ Vt`. For non-square $A$ use `full_matrices=False` (the **[[thin SVD]]**), otherwise $U$ is $m \\times m$ and the shapes won't match."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Why not just eigen-decompose AᵀA?",
                 "content": "Mathematically the singular values are the square roots of the eigenvalues of $A^\\top A$. Numerically that's a trap: forming $A^\\top A$ squares the condition number, so singular values smaller than about $\\sqrt{10^{-16}}\\,\\sigma_1 = 10^{-8}\\sigma_1$ get lost in rounding. Production SVD algorithms (Golub–Kahan bidiagonalisation, then a QR-like iteration) work on $A$ directly and recover tiny singular values accurately. For huge matrices, **randomised SVD** finds just the top few singular vectors by multiplying $A$ with a handful of random vectors: the workhorse behind large-scale PCA and recommendation.",
                 "data": {"level": "optional"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**PCA** (B5) is usually computed as the SVD of the centred data matrix: the right singular vectors are the principal directions and $\\sigma_i^2/(n-1)$ the variances, with no need to form the covariance matrix. **Recommender systems** factor the user × item matrix into latent \"taste\" dimensions, the idea that won the Netflix Prize. **Latent semantic analysis** finds topics as singular vectors of a word × document matrix. The **condition number** of your feature matrix tells you whether regression coefficients can be trusted (huge $\\kappa$ = collinear features: regularise or drop some). Spectral normalisation in GANs divides weights by $\\sigma_1$ to keep training stable, and **LoRA** fine-tunes large language models with low-rank updates, the topic of A3.6."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "Every matrix: $A = U\\Sigma V^\\top$ with orthogonal $U, V$ and singular values $\\sigma_1 \\geq \\dots \\geq 0$.",
                     "Geometry: rotate ($V^\\top$), stretch along axes ($\\Sigma$), rotate ($U$); the unit circle becomes an ellipse with semi-axes $\\sigma_i\\mathbf{u}_i$.",
                     "By hand: $\\sigma_i^2$ and $\\mathbf{v}_i$ from the eigen-decomposition of $A^\\top A$; $\\mathbf{u}_i = A\\mathbf{v}_i/\\sigma_i$.",
                     "Rank = number of nonzero $\\sigma_i$; $\\lVert A\\rVert_2 = \\sigma_1$; $A = \\sum\\sigma_i\\mathbf{u}_i\\mathbf{v}_i^\\top$.",
                     "Condition number $\\kappa = \\sigma_{\\max}/\\sigma_{\\min}$: error amplification, the real measure of \"nearly singular\"; $\\kappa(A^\\top A) = \\kappa(A)^2$.",
                     "Pseudo-inverse $A^+ = V\\Sigma^+U^\\top$: the shortest least-squares solution, even for rank-deficient $A$.",
                     "NumPy returns $V^\\top$; use `full_matrices=False` for non-square matrices."],
                     "formulas": ["A = U\\Sigma V^\\top = \\sum_i \\sigma_i\\,\\mathbf{u}_i\\mathbf{v}_i^\\top",
                                  "\\kappa(A) = \\sigma_{\\max} / \\sigma_{\\min}",
                                  "A^+ = V\\Sigma^+U^\\top"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-we-tall", "type": "worked-example", "title": "The SVD of a tall matrix",
                 "data": [
                     {"label": "Matrix", "content": "$A = \\begin{bmatrix} 1 \\\\ 2 \\\\ 2 \\end{bmatrix}$ ($3 \\times 1$)."},
                     {"label": "AᵀA", "content": "$A^\\top A = 1 + 4 + 4 = 9$, so $\\sigma_1 = 3$ and $V = [1]$."},
                     {"label": "Left vector", "content": "$\\mathbf{u}_1 = A\\mathbf{v}_1/\\sigma_1 = \\tfrac13(1, 2, 2)$. Thin SVD: $A = \\mathbf{u}_1 \\cdot 3 \\cdot 1$."},
                     {"label": "Pseudo-inverse", "content": "$A^+ = V\\Sigma^+U^\\top = \\tfrac13 \\cdot \\tfrac13(1, 2, 2) = \\big(\\tfrac19, \\tfrac29, \\tfrac29\\big)$, the same as $(A^\\top A)^{-1}A^\\top$ ✓"}],
                 "meta": {"insight": "A tall matrix has at most $n$ nonzero singular values; the extra columns of a full $U$ just complete an orthonormal basis and get multiplied by zeros."}},
                {"id": "r-code-svd", "type": "runnable-code", "title": "SVD in NumPy (mind the Vt)",
                 "data": {"code": CODE_SVD, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_SVD}},
                {"id": "r-trace", "type": "code-trace", "title": "Singular values of a 2 × 2 by hand",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 3, "variable": "lam1", "answer": "8.0"}]}},
                {"id": "r-code-cond", "type": "runnable-code", "title": "Watching a condition number bite",
                 "data": {"code": CODE_COND, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_COND}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["Goal: the singular values of the shear $S = \\begin{bmatrix} 1 & 1 \\\\ 0 & 1 \\end{bmatrix}$.",
                                    "Its eigenvalues are 1 and 1 (it's triangular).",
                                    "Singular values are the absolute values of the eigenvalues, so they are 1 and 1.",
                                    "Hence $S$ stretches no vector at all, and $\\kappa(S) = 1$."],
                          "errorLine": 2,
                          "explanation": "That shortcut only works for symmetric matrices. From $S^\\top S = \\begin{bmatrix} 1 & 1 \\\\ 1 & 2 \\end{bmatrix}$ (eigenvalues $\\varphi^2$, $1/\\varphi^2$), the singular values are $\\varphi \\approx 1.618$ and $0.618$, and $\\kappa = \\varphi^2 \\approx 2.62$."}},
                {"id": "r-matching", "type": "matching", "title": "Match the quantity to its SVD formula",
                 "data": {"left": ["Rank of $A$", "$\\lVert A\\rVert_2$ (largest stretch)", "Condition number $\\kappa(A)$", "Pseudo-inverse $A^+$", "$\\lVert A\\rVert_F^2$"],
                          "right": ["number of nonzero $\\sigma_i$", "$\\sigma_1$", "$\\sigma_{\\max}/\\sigma_{\\min}$", "$V\\Sigma^+U^\\top$", "$\\sum_i\\sigma_i^2$"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Once you have the SVD, all of these are one line."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "SVD", "back": "$A = U\\Sigma V^\\top$: orthogonal $U, V$; $\\sigma_i \\geq 0$ sorted. Exists for every matrix."},
                     {"front": "Geometric meaning", "back": "Rotate, stretch along axes, rotate."},
                     {"front": "$\\sigma_i^2$ are…", "back": "The eigenvalues of $A^\\top A$."},
                     {"front": "$\\mathbf{u}_i$ from $\\mathbf{v}_i$", "back": "$\\mathbf{u}_i = A\\mathbf{v}_i / \\sigma_i$."},
                     {"front": "Condition number", "back": "$\\sigma_{\\max}/\\sigma_{\\min}$; lose about $\\log_{10}\\kappa$ digits."},
                     {"front": "Pseudo-inverse", "back": "$V\\Sigma^+U^\\top$: shortest least-squares solution."},
                     {"front": "`np.linalg.svd` returns", "back": "`U, s, Vt` (Vᵀ, not V); `full_matrices=False` for the thin SVD."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain why the condition number, not the determinant, tells you whether a matrix is \"nearly singular\".",
                          "minChars": 80,
                          "modelAnswer": "The determinant is the product of all singular values, so it shrinks just from scaling or from having many dimensions, e.g. $\\det(0.1I_{10}) = 10^{-10}$ for a perfectly well-behaved matrix. The condition number $\\sigma_{\\max}/\\sigma_{\\min}$ compares the largest and smallest stretch, which is what decides how much errors get amplified when solving. It is unaffected by rescaling $A$ and equals 1 for orthogonal or scaled-identity matrices.",
                          "rubric": ["Determinant depends on overall scale / dimension (product of all $\\sigma$)", "Condition number is a ratio of largest to smallest stretch", "Connects the ratio to error amplification when solving"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Find the singular values of $\\begin{bmatrix} 2 & 3 \\\\ 3 & 2 \\end{bmatrix}$ and its condition number.",
                 "solution": "It's symmetric with eigenvalues 5 and $-1$, so the singular values are $5$ and $1$, and $\\kappa = 5$."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "Why are singular values never negative, while eigenvalues can be?",
                 "solution": "Singular values are lengths: $\\sigma_i = \\lVert A\\mathbf{v}_i\\rVert$ for unit $\\mathbf{v}_i$ (square roots of eigenvalues of the positive semidefinite $A^\\top A$). Any sign or flip is absorbed into the orthogonal matrices $U$ and $V$."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "A regression's feature matrix has $\\kappa = 10^{12}$. What does that tell you, and what would you do?",
                 "solution": "Some features are (nearly) linear combinations of others, so the coefficients are wildly sensitive to tiny changes in the data and can't be interpreted. Remove or combine redundant features, standardise them, or regularise (ridge adds $\\lambda$ to every $\\sigma_i^2$, shrinking $\\kappa$)."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "What is the largest singular value of $\\begin{bmatrix} 3 & 0 \\\\ 0 & -5 \\end{bmatrix}$?",
                     "answer": "5", "hint": "Signs go into $U$ or $V$."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "For $A = \\begin{bmatrix} 2 & 2 \\\\ -1 & 1 \\end{bmatrix}$, what is $\\sigma_1^2$?",
                     "answer": "8", "hint": "Largest eigenvalue of $A^\\top A = \\begin{bmatrix} 5 & 3 \\\\ 3 & 5 \\end{bmatrix}$."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "A $4 \\times 4$ matrix has singular values $7, 2, 0, 0$. What is its rank?",
                     "answer": "2", "hint": "Count the nonzero ones."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "What is the condition number of $\\begin{bmatrix} 10 & 0 \\\\ 0 & 0.5 \\end{bmatrix}$?",
                     "answer": "20", "hint": "$\\sigma_{\\max}/\\sigma_{\\min}$."},
                    {"id": "pm-5", "type": "math-matrix",
                     "question": "Write the pseudo-inverse of $\\begin{bmatrix} 2 & 0 \\\\ 0 & 0 \\end{bmatrix}$.",
                     "rows": 2, "cols": 2, "answer": [[0.5, 0], [0, 0]],
                     "hint": "Invert the nonzero singular values only."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `singular_values(A)` **without** `np.linalg.svd`: the square roots of the eigenvalues of $A^\\top A$ (use `np.linalg.eigvalsh`), largest first. Clip tiny negative eigenvalues from rounding to 0 before the square root.",
                     "initialCode": "import numpy as np\n\ndef singular_values(A):\n    # TODO: eigvalsh(A^T A), clip at 0, sqrt, sort descending\n    pass\n\nprint(np.round(singular_values(np.array([[2.0, 2.0], [-1.0, 1.0]])), 4))",
                     "solution": "import numpy as np\n\ndef singular_values(A):\n    A = np.asarray(A, dtype=float)\n    lam = np.clip(np.linalg.eigvalsh(A.T @ A), 0, None)\n    return np.sqrt(lam)[::-1]\n\nprint(np.round(singular_values(np.array([[2.0, 2.0], [-1.0, 1.0]])), 4))",
                     "expected": "[2.8284 1.4142]",
                     "tests": "import numpy as np\nassert np.allclose(singular_values([[2, 2], [-1, 1]]), [2 * np.sqrt(2), np.sqrt(2)])\nassert np.allclose(singular_values(np.diag([3, -5])), [5, 3]), 'never negative, sorted descending'\nassert np.allclose(singular_values([[1, 1], [0, 1]]), [(1 + 5 ** 0.5) / 2, (5 ** 0.5 - 1) / 2]), 'the shear'\nT = np.random.default_rng(0).normal(size=(6, 3))\nassert np.allclose(singular_values(T), np.linalg.svd(T, compute_uv=False))\nassert np.allclose(singular_values([[1, 2], [2, 4]]), [5, 0], atol=1e-7), 'a singular matrix has a zero singular value'",
                     "hints": ["`np.linalg.eigvalsh(A.T @ A)` returns eigenvalues in ascending order.", "`np.clip(lam, 0, None)` then `np.sqrt(...)[::-1]`."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `condition_number(A)`: $\\sigma_{\\max}/\\sigma_{\\min}$ from `np.linalg.svd(A, compute_uv=False)`, returning `np.inf` when the smallest singular value is (numerically) 0, i.e. below `1e-12 * sigma_max`.",
                     "initialCode": "import numpy as np\n\ndef condition_number(A):\n    # TODO: ratio of largest to smallest singular value\n    pass\n\nprint(round(condition_number(np.array([[1.0, 1.0], [1.0, 1.0001]]))))",
                     "solution": "import numpy as np\n\ndef condition_number(A):\n    s = np.linalg.svd(np.asarray(A, dtype=float), compute_uv=False)\n    if s[-1] <= 1e-12 * s[0]:\n        return np.inf\n    return float(s[0] / s[-1])\n\nprint(round(condition_number(np.array([[1.0, 1.0], [1.0, 1.0001]]))))",
                     "expected": "40002",
                     "tests": "import numpy as np\nassert np.isclose(condition_number(np.eye(4)), 1)\nassert np.isclose(condition_number(0.1 * np.eye(10)), 1), 'scaling does not change the condition number'\nassert np.isclose(condition_number(np.diag([10, 0.5])), 20)\nassert condition_number([[1, 2], [2, 4]]) == np.inf\nQ, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(5, 5)))\nassert np.isclose(condition_number(Q), 1), 'orthogonal matrices are perfectly conditioned'",
                     "hints": ["`s = np.linalg.svd(A, compute_uv=False)` is sorted largest first.", "Compare `s[-1]` with `1e-12 * s[0]` before dividing."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Which matrices have an SVD?",
                     "options": ["Only square ones", "Only symmetric ones", "Only invertible ones", "All matrices"], "correctAnswer": 3,
                     "explanation": "That's what makes the SVD so useful."},
                    {"id": "pcon-2", "question": "What does a condition number of $10^6$ mean in practice?",
                     "options": ["The matrix has $10^6$ rows", "Relative errors in the data can be amplified up to a million times; expect to lose about 6 digits", "The determinant is $10^6$", "The matrix is singular"], "correctAnswer": 1,
                     "explanation": "$\\kappa$ bounds the error amplification when solving with $A$."},
                    {"id": "pcon-3", "question": "When does the pseudo-inverse give a different answer from the normal equations?",
                     "options": ["Never", "When the columns of $A$ are dependent: the normal equations fail, while $A^+$ still returns the shortest least-squares solution", "When $A$ is square", "When $\\mathbf{b} = \\mathbf{0}$"], "correctAnswer": 1,
                     "explanation": "With independent columns they agree; $A^+$ also handles the rank-deficient case."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? (Select all.)",
             "options": ["Every matrix has a singular value decomposition", "Singular values are always $\\geq 0$", "Singular values always equal the absolute values of the eigenvalues", "The rank equals the number of nonzero singular values", "In $A = U\\Sigma V^\\top$, $U$ and $V$ must be the same matrix"],
             "correctAnswer": [0, 1, 3],
             "explanation": "Singular values match |eigenvalues| only for symmetric matrices; $U$ and $V$ differ in general (they even have different sizes for non-square $A$)."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "What is $\\lVert A\\rVert_2$ (the largest stretch) for $A = \\begin{bmatrix} 3 & 0 \\\\ 0 & -7 \\end{bmatrix}$?",
             "correctAnswer": "7",
             "explanation": "$\\lVert A\\rVert_2 = \\sigma_1 = 7$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "$\\kappa(A^\\top A) = \\kappa(A)^2$ for a matrix with independent columns.",
             "options": ["True", "False"], "correctAnswer": 0,
             "explanation": "True: the singular values of $A^\\top A$ are $\\sigma_i^2$. That's why the normal equations lose twice the digits."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "A matrix has largest singular value 50 and smallest 0.5. What is its condition number?",
             "correctAnswer": "100",
             "explanation": "$50 / 0.5 = 100$: expect to lose about 2 digits."},
            {"id": "q5", "type": "mcq", "dimension": "Coding",
             "question": "`U, s, Vt = np.linalg.svd(A)`. How do you rebuild $A$ (square $A$)?",
             "options": ["`U @ s @ Vt`", "`U @ np.diag(s) @ Vt`", "`U @ np.diag(s) @ Vt.T`", "`Vt @ np.diag(s) @ U`"], "correctAnswer": 1,
             "explanation": "`s` is a 1-D array (make it a matrix with `np.diag`), and NumPy already returns $V^\\top$."},
            {"id": "q6", "type": "matrix", "dimension": "Numerical", "rows": 2, "cols": 2,
             "question": "Write the pseudo-inverse of $\\begin{bmatrix} 4 & 0 \\\\ 0 & 0 \\end{bmatrix}$.",
             "correctAnswer": [[0.25, 0], [0, 0]],
             "explanation": "Invert the nonzero singular value; the zero one stays zero."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "Rebuilding a $5 \\times 3$ matrix from its SVD raises a shape error. What's the fix?",
             "code": "import numpy as np\nA = np.random.default_rng(0).normal(size=(5, 3))\nU, s, Vt = np.linalg.svd(A)\nB = U @ np.diag(s) @ Vt     # ValueError: shapes (5,5) and (3,3) not aligned",
             "options": ["Use the thin SVD: `np.linalg.svd(A, full_matrices=False)` gives `U` of shape 5 × 3", "Transpose `A` first", "Use `np.diag(s, 5)`", "SVD only works for square matrices"], "correctAnswer": 0,
             "explanation": "By default $U$ is $5 \\times 5$ (a full orthonormal basis), but there are only 3 singular values. The thin SVD keeps the 3 columns that matter."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "Your regression's feature matrix has condition number $10^{12}$ and the fitted coefficients swing wildly when you add a few data points. What's going on?",
             "options": ["Some features are (almost) linear combinations of others; the coefficients aren't identifiable, so regularise or drop/combine features", "The model needs more layers", "The learning rate is too high", "Nothing; large condition numbers are good"], "correctAnswer": 0,
             "explanation": "A huge $\\kappa$ means near-collinearity: tiny data changes produce huge coefficient changes."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for computing the SVD of a small matrix by hand.",
             "items": ["Compute $\\mathbf{u}_i = A\\mathbf{v}_i/\\sigma_i$", "Form $A^\\top A$", "Take $\\sigma_i = \\sqrt{\\lambda_i}$, sorted largest first", "Find the eigenvalues $\\lambda_i$ and orthonormal eigenvectors $\\mathbf{v}_i$ of $A^\\top A$"],
             "correctAnswer": [1, 3, 2, 0],
             "explanation": "$A^\\top A$, its eigen-pairs, square roots, then the left singular vectors."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"What is the SVD, and why is it so useful?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Definition: $A = U\\Sigma V^\\top$ for any matrix, orthogonal $U, V$, nonnegative sorted singular values",
                               "Geometry or meaning: rotate–stretch–rotate, rank, largest stretch, or sum of rank-1 pieces",
                               "Uses: PCA, low-rank approximation / recommenders, pseudo-inverse / least squares, condition number"],
             "explanation": "Definition, intuition, and applications."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Build the SVD and use it as a diagnostic tool.** Compute singular value decompositions from the spectral theorem, measure how trustworthy a linear system is, and rescue the rank-deficient regression from A2.5 with a pseudo-inverse.\n\n1. `my_svd(A)`: a thin SVD from `eigh(A^T A)` (no `np.linalg.svd`), checked against NumPy.\n2. `condition_number(A)` and `error_amplification(A, b, db)`: see a 0.005% change in $\\mathbf{b}$ blow up by tens of thousands, and check it never beats $\\kappa$.\n3. `pinv(A)` from the SVD: invert only the meaningful singular values, then solve the rupees-and-paise regression.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "SVD from the spectral theorem", "description": "Build $U$, $\\boldsymbol{\\sigma}$, $V$ from the eigen-decomposition of $A^\\top A$.", "tests": M1_TESTS},
                {"id": "m2", "title": "How trustworthy is this system?", "description": "Condition numbers and measured error amplification.", "tests": M2_TESTS},
                {"id": "m3", "title": "The pseudo-inverse", "description": "Least squares that never crashes, even with collinear features.", "tests": M3_TESTS},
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
