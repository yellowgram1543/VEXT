"""
Generates A3.4 "Eigendecomposition and Diagonalisation" (MML ch. 4.4, written in our own words).

Run from the repo root:
    python3 scripts/content/matrix-decompositions/a3_4_eigendecomposition.py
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
OUT = os.path.join(ROOT, "src", "content", "modules", "matrix-decompositions", "chapters", "04-eigendecomposition-diagonalization.json")

PURPLE, DARK, ORANGE, BLUE = "#7B287D", "#330C2F", "#E07A5F", "#3D8BFD"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
A = np.array([[4.0, 1], [2, 3]])
P = np.array([[1.0, 1], [1, -2]])
D = np.diag([5.0, 2])
Pinv = np.linalg.inv(P)
assert np.allclose(Pinv, [[2 / 3, 1 / 3], [1 / 3, -1 / 3]]) and np.allclose(P @ D @ Pinv, A)
assert np.allclose(A @ P, P @ D)
assert np.allclose(P @ np.diag([125.0, 8]) @ Pinv, np.linalg.matrix_power(A, 3))
assert np.array_equal(np.linalg.matrix_power(A.astype(int), 2), [[18, 7], [14, 11]]) and np.array_equal(np.linalg.matrix_power(A.astype(int), 3), [[86, 39], [78, 47]])
assert np.isclose(np.trace(A @ A), 29) and 25 + 4 == 29
# Markov chain from A3.2
M = np.array([[0.9, 0.2], [0.1, 0.8]])
PM = np.array([[2.0, 1], [1, -1]])
assert np.allclose(M @ PM, PM @ np.diag([1, 0.7]))
assert np.allclose(np.linalg.inv(PM), [[1 / 3, 1 / 3], [1 / 3, -2 / 3]])
M100 = PM @ np.diag([1, 0.7 ** 100]) @ np.linalg.inv(PM)
assert np.allclose(M100, [[2 / 3, 2 / 3], [1 / 3, 1 / 3]]) and np.allclose(M100, np.linalg.matrix_power(M, 100))
assert 0.7 ** 100 < 4e-16
# Symmetric / spectral
S = np.array([[2.0, 1], [1, 2]])
Q = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
assert np.allclose(Q.T @ Q, np.eye(2)) and np.allclose(Q @ np.diag([3, 1]) @ Q.T, S)
assert np.allclose(3 * 0.5 * np.array([[1, 1], [1, 1]]) + 1 * 0.5 * np.array([[1, -1], [-1, 1]]), S)
assert np.allclose(Q @ np.diag([4, 2]) @ Q.T, [[3, 1], [1, 3]])
assert 3 ** 10 == 59049
assert np.allclose(np.linalg.eigvalsh([[2, -1], [-1, 2]]), [1, 3])
# matrix square root of S
R = Q @ np.diag(np.sqrt([3, 1])) @ Q.T
assert np.allclose(R @ R, S) and np.allclose(R, R.T)
# Quick check: diagonalisable over the reals?
def real_diag(Mx):
    Mx = np.asarray(Mx, float)
    w, V = np.linalg.eig(Mx)
    if np.any(np.abs(np.imag(w)) > 1e-12):
        return False
    return np.linalg.matrix_rank(np.real(V), tol=1e-8) == len(Mx)
QC = [[[2, 1], [1, 2]], [[1, 1], [0, 1]], [[4, 1], [2, 3]], [[0, -1], [1, 0]], [[3, 0], [0, 3]], [[2, 0], [1, 2]]]
assert [real_diag(m) for m in QC] == [True, False, True, False, True, False]
# Quiz q1 facts: projection diagonalisable but singular; shear invertible but not diagonalisable
assert real_diag([[1, 0], [0, 0]]) and np.linalg.det([[1, 1], [0, 1]]) == 1
# q4: eigenvalues 2 and 0.5 -> det(A^10) = 1
assert (2 * 0.5) ** 10 == 1
# Fibonacci via eigenvalues
FIB = np.array([[1, 1], [1, 0]])
phi, psi = (1 + math.sqrt(5)) / 2, (1 - math.sqrt(5)) / 2
assert np.allclose(sorted(np.linalg.eigvalsh(FIB)), [psi, phi])
assert round(phi ** 50 / math.sqrt(5)) == 12586269025
f = [0, 1]
for _ in range(80):
    f.append(f[-1] + f[-2])
assert f[50] == 12586269025
for n in range(0, 71):
    assert round((phi ** n - psi ** n) / math.sqrt(5)) == f[n], n

# Code trace: powers via the diagonal
TRACE_CODE = """d1, d2 = 5, 2
k = 3
p1 = d1 ** k
p2 = d2 ** k
det_Ak = p1 * p2"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": dict(ns)})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[2]["vars"]["p1"] == 125 and TRACE[3]["vars"]["p2"] == 8 and TRACE[4]["vars"]["det_Ak"] == 1000
TRACE[0]["note"] = "The eigenvalues of A = [[4, 1], [2, 3]]: D = diag(5, 2)."
TRACE[2]["note"] = "Powers of a diagonal matrix: just power each entry. D³ = diag(125, 8)."
TRACE[4]["note"] = "det(A³) = 125 · 8 = 1000 = det(A)³ = 10³ ✓"

CODE_POWER = """import numpy as np

A = np.array([[4.0, 1.0], [2.0, 3.0]])
vals, P = np.linalg.eig(A)
vals, P = vals.real, P.real           # real here; some NumPy versions return complex types
D = np.diag(vals)
P_inv = np.linalg.inv(P)

print('A == P D P^-1:', np.allclose(P @ D @ P_inv, A))
A20 = P @ np.diag(vals ** 20) @ P_inv     # power only the diagonal
print('A^20 via eigenvalues == repeated product:', np.allclose(A20, np.linalg.matrix_power(A, 20)))

M = np.array([[0.9, 0.2], [0.1, 0.8]])    # Meena's customer chain (A3.2)
w, V = np.linalg.eig(M)
w, V = w.real, V.real
M100 = V @ np.diag(w ** 100) @ np.linalg.inv(V)
print('week 100, starting all at stall A:', np.round(M100 @ np.array([1.0, 0.0]), 4).tolist())"""

CODE_SPECTRAL = """import numpy as np

S = np.array([[2.0, 1.0], [1.0, 2.0]])
vals, Q = np.linalg.eigh(S)             # eigh: for symmetric matrices, eigenvalues ascending
print('eigenvalues:', np.round(vals, 6).tolist())
print('Q orthogonal (Q^T Q = I):', np.allclose(Q.T @ Q, np.eye(2)))
print('S == Q Lambda Q^T:', np.allclose(Q @ np.diag(vals) @ Q.T, S))

parts = [lam * np.outer(q, q) for lam, q in zip(vals, Q.T)]
print('S == sum of lambda_i q_i q_i^T:', np.allclose(sum(parts), S))
print('positive definite (all eigenvalues > 0):', bool(np.all(vals > 0)))

root = Q @ np.diag(np.sqrt(vals)) @ Q.T  # a matrix square root
print('root @ root == S:', np.allclose(root @ root, S))"""

OUT_POWER, OUT_SPECTRAL = run(CODE_POWER), run(CODE_SPECTRAL)
assert "week 100, starting all at stall A: [0.6667, 0.3333]" in OUT_POWER and "False" not in OUT_POWER
assert "eigenvalues: [1.0, 3.0]" in OUT_SPECTRAL and "False" not in OUT_SPECTRAL

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np

def diagonalize(A, tol=1e-9):
    # TODO: return (P, D) with A = P D P^-1, using np.linalg.eig.
    # Raise ValueError if an eigenvalue is complex or the eigenvectors are not independent.
    pass

def power_via_eig(A, k):
    # TODO: A^k = P D^k P^-1  (power only the diagonal)
    pass

def fibonacci(n):
    # TODO: the n-th Fibonacci number (F0 = 0, F1 = 1) from the eigenvalues of [[1, 1], [1, 0]]:
    # F_n = (phi^n - psi^n) / sqrt(5), rounded to the nearest integer. No loops over n!
    pass

def spectral(S):
    # TODO: for symmetric S, return (eigenvalues ascending, Q) with S = Q diag(eigenvalues) Q^T (np.linalg.eigh)
    pass

def matrix_sqrt(S):
    # TODO: the symmetric square root of a positive definite S: Q diag(sqrt(eigenvalues)) Q^T.
    # Raise ValueError if S has an eigenvalue <= 0.
    pass

def whiten(X):
    # TODO: centre the rows of X, then multiply by Sigma^(-1/2) (Sigma = covariance of X, np.cov(X.T))
    # so the result has covariance I.
    pass

print(power_via_eig(np.array([[0.9, 0.2], [0.1, 0.8]]), 100) @ np.array([1.0, 0.0]))
'''

M1_TESTS = """import numpy as np
A = np.array([[4.0, 1], [2, 3]])
P, D = diagonalize(A)
assert np.allclose(P @ D @ np.linalg.inv(P), A) and np.allclose(D, np.diag(np.diag(D)))
assert np.allclose(sorted(np.diag(D)), [2, 5])
for bad in (np.array([[1.0, 1], [0, 1]]), np.array([[0.0, -1], [1, 0]])):
    try:
        diagonalize(bad)
        raise AssertionError('shears (too few eigenvectors) and rotations (complex eigenvalues) cannot be diagonalised over the reals')
    except ValueError:
        pass
assert np.allclose(power_via_eig(A, 20), np.linalg.matrix_power(A, 20))
M = np.array([[0.9, 0.2], [0.1, 0.8]])
assert np.allclose(power_via_eig(M, 100) @ np.array([1.0, 0]), [2 / 3, 1 / 3]), 'week 100 of the customer chain'"""

M2_TESTS = """import numpy as np
assert [fibonacci(n) for n in range(10)] == [0, 1, 1, 2, 3, 5, 8, 13, 21, 34]
assert fibonacci(50) == 12586269025
assert fibonacci(70) == 190392490709135
assert isinstance(fibonacci(12), int), 'return a Python int'"""

M3_TESTS = """import numpy as np
S = np.array([[2.0, 1], [1, 2]])
vals, Q = spectral(S)
assert np.allclose(vals, [1, 3]) and np.allclose(Q.T @ Q, np.eye(2)) and np.allclose(Q @ np.diag(vals) @ Q.T, S)
R = matrix_sqrt(S)
assert np.allclose(R @ R, S) and np.allclose(R, R.T)
try:
    matrix_sqrt(np.array([[1.0, 2], [2, 1]]))
    raise AssertionError('not positive definite: raise ValueError')
except ValueError:
    pass
rng = np.random.default_rng(0)
X = rng.standard_normal(size=(5000, 3)) @ np.array([[2.0, 0, 0], [1.5, 1, 0], [0.5, -0.3, 0.4]]).T + np.array([10.0, -5, 2])
W = whiten(X)
assert W.shape == X.shape
assert np.allclose(W.mean(axis=0), 0, atol=1e-10), 'whitened data is centred'
assert np.allclose(np.cov(W.T), np.eye(3), atol=1e-8), 'whitened data has identity covariance'"""

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "md-eigendecomposition",
    "slug": "04-eigendecomposition-diagonalization",
    "title": "Eigendecomposition and Diagonalisation",
    "glossary": [
        {"term": "diagonalisable", "definition": "A square matrix that can be written $A = PDP^{-1}$ with $D$ diagonal and $P$ invertible; equivalently, it has $n$ linearly independent eigenvectors."},
        {"term": "eigendecomposition", "definition": "The factorisation $A = PDP^{-1}$: the columns of $P$ are eigenvectors and the diagonal of $D$ holds the matching eigenvalues.", "latex": "A = PDP^{-1}"},
        {"term": "eigenbasis", "definition": "A basis made of eigenvectors of $A$. In it, $A$ acts as the diagonal matrix $D$: each coordinate is just stretched."},
        {"term": "defective matrix", "definition": "A matrix without enough independent eigenvectors to diagonalise it, like the shear $\\begin{bmatrix} 1 & 1 \\\\ 0 & 1 \\end{bmatrix}$."},
        {"term": "spectral theorem", "definition": "Every real symmetric matrix has real eigenvalues and an orthonormal basis of eigenvectors: $S = Q\\Lambda Q^\\top$ with $Q$ orthogonal."},
        {"term": "whitening", "definition": "Transforming data so its covariance becomes the identity: centre it and multiply by $\\Sigma^{-1/2}$. Removes correlations and equalises scales."},
        {"term": "matrix square root", "definition": "For symmetric positive definite $S = Q\\Lambda Q^\\top$, the matrix $S^{1/2} = Q\\Lambda^{1/2}Q^\\top$, which squares to $S$."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Week 100, Without 100 Multiplications",
                 "content": "In A3.2, Meena's customers moved between her two stalls by the matrix $M = \\begin{bmatrix} 0.9 & 0.2 \\\\ 0.1 & 0.8 \\end{bmatrix}$, and the split settled at $(\\tfrac23, \\tfrac13)$. Now her supplier asks for an exact forecast for **week 100**. Multiplying by $M$ a hundred times works, but it's slow and hides *why* the answer comes out as it does.\n\nThe trick: look at $M$ in the basis of its own eigenvectors. There, $M$ just multiplies each coordinate by its eigenvalue (1 and 0.7), so 100 weeks is simply $1^{100}$ and $0.7^{100}$. Writing a matrix this way is its **eigendecomposition**, and it turns powers, square roots and long-run behaviour into arithmetic on a few numbers."},
                {"id": "u-def", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Diagonalisable)",
                          "body": "A square matrix $A$ is **[[diagonalisable]]** if\n\n$$A = PDP^{-1}$$\n\nfor an invertible $P$ and a diagonal $D$. This is its **[[eigendecomposition]]**: the columns of $P$ are eigenvectors $\\mathbf{v}_1, \\dots, \\mathbf{v}_n$, and $D = \\operatorname{diag}(\\lambda_1, \\dots, \\lambda_n)$ holds their eigenvalues in the same order."}},
                {"id": "u-why", "type": "callout",
                 "data": {"variant": "theorem", "label": "Theorem (When can we diagonalise?)",
                          "body": "$A \\in \\mathbb{R}^{n \\times n}$ is diagonalisable exactly when it has $n$ linearly independent eigenvectors, i.e. an **[[eigenbasis]]**. A sufficient condition: $n$ **distinct** eigenvalues (eigenvectors of distinct eigenvalues are always independent).",
                          "proof": "$A = PDP^{-1}$ is the same as $AP = PD$. Column $i$ of $AP$ is $A\\mathbf{v}_i$; column $i$ of $PD$ is $\\lambda_i\\mathbf{v}_i$. So $AP = PD$ says exactly that each column of $P$ is an eigenvector, and $P$ is invertible exactly when those $n$ eigenvectors are independent."}},
                {"id": "u-we", "type": "worked-example", "title": "Diagonalising [[4, 1], [2, 3]]",
                 "data": [
                     {"label": "Eigen-pairs (from A3.2)", "content": "$\\lambda_1 = 5$ with $(1, 1)$; $\\lambda_2 = 2$ with $(1, -2)$."},
                     {"label": "Build P and D", "content": "$P = \\begin{bmatrix} 1 & 1 \\\\ 1 & -2 \\end{bmatrix}$ (eigenvectors as columns), $D = \\begin{bmatrix} 5 & 0 \\\\ 0 & 2 \\end{bmatrix}$ (same order)."},
                     {"label": "Invert P", "content": "$\\det P = -3$, so $P^{-1} = \\tfrac{1}{-3}\\begin{bmatrix} -2 & -1 \\\\ -1 & 1 \\end{bmatrix} = \\begin{bmatrix} \\tfrac23 & \\tfrac13 \\\\ \\tfrac13 & -\\tfrac13 \\end{bmatrix}$."},
                     {"label": "Check", "content": "$PDP^{-1} = \\begin{bmatrix} 5 & 2 \\\\ 5 & -4 \\end{bmatrix}\\begin{bmatrix} \\tfrac23 & \\tfrac13 \\\\ \\tfrac13 & -\\tfrac13 \\end{bmatrix} = \\begin{bmatrix} 4 & 1 \\\\ 2 & 3 \\end{bmatrix}$ ✓"}],
                 "meta": {"insight": "The order of the columns in $P$ must match the order of the eigenvalues in $D$. Swap one, swap the other."}},
                {"id": "u-geometry", "type": "text",
                 "content": "**Reading $PDP^{-1}$ right to left** (exactly like the change of basis $S^{-1}AS$ in A1.7): $P^{-1}$ converts a vector into eigen-coordinates, $D$ stretches each eigen-coordinate by its eigenvalue, and $P$ converts back. In its eigenbasis every diagonalisable matrix is just a stretch along independent axes. All the apparent \"mixing\" in $A$'s entries comes from looking at it in the wrong basis."},
                {"id": "u-viz", "type": "visualizer", "title": "Same map, two bases: A = [[4, 1], [2, 3]] versus D = diag(5, 2)",
                 "data": {"lens": "matrix-transform", "visualizerData": {
                     "matrix": [[4, 1], [2, 3]], "editable": False, "animate": True,
                     "show": ["grid", "unit-square", "determinant"],
                     "vectors": [{"x": 1, "y": 1, "label": "λ = 5", "color": PURPLE}, {"x": 1, "y": -2, "label": "λ = 2", "color": ORANGE}],
                     "presets": [
                         {"label": "A (standard basis)", "matrix": [[4, 1], [2, 3]]},
                         {"label": "D (eigenbasis view)", "matrix": [[5, 0], [0, 2]]}]}}},
                {"id": "u-powers", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Powers become easy",
                          "body": "$$A^k = (PDP^{-1})(PDP^{-1})\\cdots(PDP^{-1}) = PD^kP^{-1},$$\n\nbecause every inner $P^{-1}P$ cancels. And $D^k$ is just each diagonal entry to the $k$-th power. So $A^{100}$ costs two matrix products instead of 99. The same works for $A^{-1} = PD^{-1}P^{-1}$ (if no eigenvalue is 0), and for any function applied to the eigenvalues."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: a matrix power",
                 "data": {"steps": [
                     {"content": "For $A = PDP^{-1}$ with $D = \\operatorname{diag}(5, 2)$, find $D^3$."},
                     {"content": "Power each diagonal entry: the first is $5^3 = 125$."},
                     {"blank": True, "prompt": "The second is $2^3 = \\;?$", "format": "numeric", "answer": "8"},
                     {"content": "So $A^3 = P\\operatorname{diag}(125, 8)P^{-1} = \\begin{bmatrix} 86 & 39 \\\\ 78 & 47 \\end{bmatrix}$. Sanity check: $\\det A^3 = 125 \\cdot 8 = 1000 = 10^3$ ✓"}],
                     "explanation": "$2 \\times 2 \\times 2 = 8$."}},
                {"id": "u-we-markov", "type": "worked-example", "title": "Meena's week-100 forecast",
                 "data": [
                     {"label": "Eigendecomposition", "content": "$M = PDP^{-1}$ with $P = \\begin{bmatrix} 2 & 1 \\\\ 1 & -1 \\end{bmatrix}$, $D = \\operatorname{diag}(1, 0.7)$, $P^{-1} = \\tfrac13\\begin{bmatrix} 1 & 1 \\\\ 1 & -2 \\end{bmatrix}$."},
                     {"label": "Power", "content": "$M^{100} = P\\operatorname{diag}(1, 0.7^{100})P^{-1}$, and $0.7^{100} \\approx 3 \\times 10^{-16}$: effectively 0."},
                     {"label": "Result", "content": "$M^{100} \\approx P\\operatorname{diag}(1, 0)P^{-1} = \\tfrac13\\begin{bmatrix} 2 & 2 \\\\ 1 & 1 \\end{bmatrix}$. Whatever the starting split, after 100 weeks it's $(\\tfrac23, \\tfrac13)$."}],
                 "meta": {"insight": "The decomposition explains the A3.2 result: the 0.7 part decays geometrically, leaving only the eigenvalue-1 direction."}},
                {"id": "u-counter", "type": "counterexample", "title": "Not every matrix can be diagonalised",
                 "content": "The shear $\\begin{bmatrix} 1 & 1 \\\\ 0 & 1 \\end{bmatrix}$ has eigenvalue 1 twice but only one eigen-direction, $(1, 0)$ (A3.2). Two independent eigenvectors don't exist, so no invertible $P$ can be built. It's invertible ($\\det = 1$) yet not diagonalisable.",
                 "meta": {"misconception": "Every (invertible) square matrix is diagonalisable.",
                          "correction": "Diagonalisability is about having enough eigenvectors, not about invertibility. Such **[[defective matrix]]** cases are rare in practice (a tiny random perturbation fixes them), and symmetric matrices are never defective."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "Which matrices can be diagonalised with **real** $P$ and $D$? Select all that apply.",
                          "format": "multi",
                          "options": ["$\\begin{bmatrix} 2 & 1 \\\\ 1 & 2 \\end{bmatrix}$", "$\\begin{bmatrix} 1 & 1 \\\\ 0 & 1 \\end{bmatrix}$", "$\\begin{bmatrix} 4 & 1 \\\\ 2 & 3 \\end{bmatrix}$", "$\\begin{bmatrix} 0 & -1 \\\\ 1 & 0 \\end{bmatrix}$", "$\\begin{bmatrix} 3 & 0 \\\\ 0 & 3 \\end{bmatrix}$", "$\\begin{bmatrix} 2 & 0 \\\\ 1 & 2 \\end{bmatrix}$"],
                          "answer": [0, 2, 4],
                          "explanation": "Symmetric ✓; shear ✗ (one eigenvector); distinct eigenvalues 5, 2 ✓; rotation ✗ (complex eigenvalues); already diagonal ✓; the last is a shear again (eigenvalue 2 twice, only $(0, 1)$) ✗."}},
                {"id": "u-spectral", "type": "callout",
                 "data": {"variant": "theorem", "label": "Theorem (Spectral theorem)",
                          "body": "If $S \\in \\mathbb{R}^{n \\times n}$ is **symmetric**, then all its eigenvalues are real, and its eigenvectors can be chosen **orthonormal**. So\n\n$$S = Q\\Lambda Q^\\top,$$\n\nwith $Q$ orthogonal (A2.4) and $\\Lambda$ diagonal. No inverse needed: $Q^{-1} = Q^\\top$. Geometrically, every symmetric matrix is a **rotation into perpendicular axes, a stretch along them, and a rotation back**.",
                          "proof": "(Sketch of the orthogonality part.) If $S\\mathbf{u} = \\lambda\\mathbf{u}$ and $S\\mathbf{v} = \\mu\\mathbf{v}$ with $\\lambda \\neq \\mu$, then $\\lambda\\,\\mathbf{u}^\\top\\mathbf{v} = (S\\mathbf{u})^\\top\\mathbf{v} = \\mathbf{u}^\\top S\\mathbf{v} = \\mu\\,\\mathbf{u}^\\top\\mathbf{v}$, using $S^\\top = S$. Since $\\lambda \\neq \\mu$, $\\mathbf{u}^\\top\\mathbf{v} = 0$. (Real eigenvalues, and the case of repeated eigenvalues, need a little more work.)"}},
                {"id": "u-we-spectral", "type": "worked-example", "title": "The spectral decomposition of [[2, 1], [1, 2]]",
                 "data": [
                     {"label": "Eigen-pairs", "content": "$\\lambda = 3$ with $(1, 1)$, $\\lambda = 1$ with $(1, -1)$: already orthogonal, as promised."},
                     {"label": "Normalise", "content": "$Q = \\tfrac{1}{\\sqrt2}\\begin{bmatrix} 1 & 1 \\\\ 1 & -1 \\end{bmatrix}$, $\\Lambda = \\operatorname{diag}(3, 1)$, and $S = Q\\Lambda Q^\\top$."},
                     {"label": "As a sum of projections", "content": "$S = 3\\,\\mathbf{q}_1\\mathbf{q}_1^\\top + 1\\,\\mathbf{q}_2\\mathbf{q}_2^\\top = 3 \\cdot \\tfrac12\\begin{bmatrix} 1 & 1 \\\\ 1 & 1 \\end{bmatrix} + 1 \\cdot \\tfrac12\\begin{bmatrix} 1 & -1 \\\\ -1 & 1 \\end{bmatrix}$ ✓"}],
                 "meta": {"insight": "Each $\\mathbf{q}_i\\mathbf{q}_i^\\top$ is the projection onto one eigen-direction (A2.5). A symmetric matrix projects onto perpendicular axes and weights each by its eigenvalue."}},
                {"id": "u-pd", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Positive definite, finally explained",
                          "body": "With $S = Q\\Lambda Q^\\top$ and $\\mathbf{y} = Q^\\top\\mathbf{x}$: $\\;\\mathbf{x}^\\top S\\mathbf{x} = \\mathbf{y}^\\top\\Lambda\\mathbf{y} = \\sum_i \\lambda_i y_i^2$. So a symmetric matrix is **positive definite exactly when all its eigenvalues are positive**. The ellipse you saw in A2.2 has its axes along the eigenvectors, squeezed by $1/\\sqrt{\\lambda_i}$. And the **[[matrix square root]]** $S^{1/2} = Q\\Lambda^{1/2}Q^\\top$ exists for exactly these matrices."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "A linear system evolves as $\\mathbf{x}_{t+1} = A\\mathbf{x}_t$, and $A$ has eigenvalues $1.2$ and $0.5$. What does $\\mathbf{x}_t$ look like after many steps (for a typical start)?",
                 "data": {"options": ["It settles to a fixed point", "It shrinks to 0", "It grows like $1.2^t$, pointing along the λ = 1.2 eigenvector", "It oscillates"],
                          "answer": "It grows like $1.2^t$ along the λ = 1.2 eigenvector.",
                          "explanation": "$A^t = P\\operatorname{diag}(1.2^t, 0.5^t)P^{-1}$: the $0.5^t$ part dies out and the $1.2^t$ part takes over. Long-run behaviour is read straight from the eigenvalues."}},
                {"id": "u-compare", "type": "comparison",
                 "data": {"headers": ["", "General diagonalisable $A$", "Symmetric $S$"],
                          "items": [
                              ["Factorisation", "$A = PDP^{-1}$", "$S = Q\\Lambda Q^\\top$"],
                              ["Eigenvectors", "independent (any angles)", "orthonormal"],
                              ["Inverse of the basis matrix", "$P^{-1}$ (must compute)", "$Q^\\top$ (free)"],
                              ["Eigenvalues", "may be complex", "always real"],
                              ["Always possible?", "no (defective matrices)", "yes"],
                              ["NumPy", "`np.linalg.eig`", "`np.linalg.eigh` (faster, sorted, reliable)"]]}},
                {"id": "u-pitfall", "type": "pitfall",
                 "meta": {"misconception": "$P^{-1} = P^\\top$ for any eigendecomposition, and `np.linalg.eig` is the right call for covariance matrices.",
                          "correction": "$P^{-1} = P^\\top$ only when the eigenvectors are orthonormal: guaranteed for symmetric matrices, generally false otherwise ($P = \\begin{bmatrix} 1 & 1 \\\\ 1 & -2 \\end{bmatrix}$ is not orthogonal). For symmetric matrices use `np.linalg.eigh`: it returns real eigenvalues in ascending order and an orthonormal $Q$, while `eig` may give complex types and unsorted, non-orthogonal output."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Fibonacci in closed form",
                 "content": "The Fibonacci rule $F_{n+1} = F_n + F_{n-1}$ is a matrix power: $\\begin{bmatrix} F_{n+1} \\\\ F_n \\end{bmatrix} = \\begin{bmatrix} 1 & 1 \\\\ 1 & 0 \\end{bmatrix}^n\\begin{bmatrix} 1 \\\\ 0 \\end{bmatrix}$. That matrix has eigenvalues $\\varphi = \\tfrac{1 + \\sqrt5}{2} \\approx 1.618$ (the golden ratio) and $\\psi = \\tfrac{1 - \\sqrt5}{2} \\approx -0.618$. Diagonalising gives Binet's formula\n\n$$F_n = \\frac{\\varphi^n - \\psi^n}{\\sqrt5},$$\n\nand since $|\\psi| < 1$, $F_n$ is simply $\\varphi^n/\\sqrt5$ rounded. Every linear recurrence can be solved this way. You'll code it in the Apply stage.",
                 "data": {"level": "optional"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**PCA** (B5) is the spectral theorem applied to the covariance matrix $\\Sigma = Q\\Lambda Q^\\top$: the columns of $Q$ are the principal directions and $\\Lambda$ holds the variance along each. **[[whitening]]** multiplies centred data by $\\Sigma^{-1/2} = Q\\Lambda^{-1/2}Q^\\top$ to remove correlations and equalise scales, a classic preprocessing step. At a minimum of a loss, the Hessian (A4.8) is symmetric, and its eigenvalues say how sharply the loss curves in each direction (\"sharp vs flat minima\" in deep learning). **Spectral clustering** and graph neural networks work with eigendecompositions of graph Laplacians. And linear dynamics, from RNNs to Markov chains, are understood through $A^k = PD^kP^{-1}$."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "$A = PDP^{-1}$: eigenvectors in $P$'s columns, eigenvalues on $D$'s diagonal, in matching order.",
                     "Diagonalisable ⟺ $n$ independent eigenvectors; $n$ distinct eigenvalues is enough. Shears are defective.",
                     "In its eigenbasis, $A$ just stretches each axis. $A^k = PD^kP^{-1}$; long-run behaviour is set by the largest $|\\lambda|$.",
                     "Spectral theorem: symmetric $S = Q\\Lambda Q^\\top$ with real eigenvalues and orthonormal $Q$; $S = \\sum_i \\lambda_i\\mathbf{q}_i\\mathbf{q}_i^\\top$.",
                     "Symmetric $S$ is positive definite ⟺ all eigenvalues $> 0$; then $S^{1/2} = Q\\Lambda^{1/2}Q^\\top$.",
                     "Use `eigh` for symmetric matrices; $P^{-1} = P^\\top$ only when $P$ is orthogonal."],
                     "formulas": ["A = PDP^{-1}", "A^k = PD^kP^{-1}", "S = Q\\Lambda Q^\\top = \\sum_i \\lambda_i\\,\\mathbf{q}_i\\mathbf{q}_i^\\top"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-we-inverse", "type": "worked-example", "title": "The inverse and a square root, from eigenvalues",
                 "data": [
                     {"label": "Inverse", "content": "For $S = \\begin{bmatrix} 2 & 1 \\\\ 1 & 2 \\end{bmatrix} = Q\\operatorname{diag}(3, 1)Q^\\top$: $S^{-1} = Q\\operatorname{diag}(\\tfrac13, 1)Q^\\top = \\tfrac13\\begin{bmatrix} 2 & -1 \\\\ -1 & 2 \\end{bmatrix}$. Check: $\\det S = 3$, and the usual 2 × 2 inverse formula agrees."},
                     {"label": "Square root", "content": "$S^{1/2} = Q\\operatorname{diag}(\\sqrt3, 1)Q^\\top$. It's symmetric and $(S^{1/2})^2 = Q\\operatorname{diag}(3, 1)Q^\\top = S$."},
                     {"label": "The pattern", "content": "To apply any function $f$ to a symmetric matrix, apply it to the eigenvalues: $f(S) = Q\\,f(\\Lambda)\\,Q^\\top$."}],
                 "meta": {"insight": "This works only if $f$ makes sense on every eigenvalue: no $\\sqrt{\\;}$ of negatives, no $1/0$."}},
                {"id": "r-code-power", "type": "runnable-code", "title": "Powers through the eigenvalues",
                 "data": {"code": CODE_POWER, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_POWER}},
                {"id": "r-trace", "type": "code-trace", "title": "Powering a diagonal matrix",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 3, "variable": "p2", "answer": "8"}]}},
                {"id": "r-code-spectral", "type": "runnable-code", "title": "The spectral theorem in NumPy",
                 "data": {"code": CODE_SPECTRAL, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_SPECTRAL}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["$A = \\begin{bmatrix} 4 & 1 \\\\ 2 & 3 \\end{bmatrix}$ has eigenvectors $(1, 1)$ and $(1, -2)$, so $P = \\begin{bmatrix} 1 & 1 \\\\ 1 & -2 \\end{bmatrix}$.",
                                    "$D = \\operatorname{diag}(5, 2)$, in the same order as the columns of $P$.",
                                    "Eigenvector matrices are orthogonal, so $P^{-1} = P^\\top$.",
                                    "Therefore $A = PDP^\\top$."],
                          "errorLine": 2,
                          "explanation": "$(1, 1) \\cdot (1, -2) = -1 \\neq 0$: these eigenvectors aren't orthogonal (and aren't unit length), so $P^\\top \\neq P^{-1}$. Orthonormal eigenvectors are guaranteed only for symmetric matrices. Here $P^{-1} = \\begin{bmatrix} \\tfrac23 & \\tfrac13 \\\\ \\tfrac13 & -\\tfrac13 \\end{bmatrix}$."}},
                {"id": "r-matching", "type": "matching", "title": "Match the statement to the matrix",
                 "data": {"left": ["$\\begin{bmatrix} 4 & 1 \\\\ 2 & 3 \\end{bmatrix}$", "$\\begin{bmatrix} 2 & 1 \\\\ 1 & 2 \\end{bmatrix}$", "$\\begin{bmatrix} 1 & 1 \\\\ 0 & 1 \\end{bmatrix}$", "$\\begin{bmatrix} 0 & -1 \\\\ 1 & 0 \\end{bmatrix}$", "$\\begin{bmatrix} 0.9 & 0.2 \\\\ 0.1 & 0.8 \\end{bmatrix}$"],
                          "right": ["diagonalisable with a non-orthogonal $P$", "$Q\\Lambda Q^\\top$ with orthonormal $Q$", "defective: not diagonalisable", "complex eigenvalues: not diagonalisable over the reals", "$M^k \\to$ the stationary split as $0.7^k \\to 0$"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "General, symmetric, defective, rotation, Markov."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Eigendecomposition", "back": "$A = PDP^{-1}$: eigenvectors in $P$, eigenvalues in $D$."},
                     {"front": "Diagonalisable ⟺", "back": "$n$ independent eigenvectors."},
                     {"front": "$A^k$", "back": "$PD^kP^{-1}$."},
                     {"front": "Spectral theorem", "back": "Symmetric ⇒ $S = Q\\Lambda Q^\\top$, real $\\lambda$, orthonormal $Q$."},
                     {"front": "PD in terms of eigenvalues", "back": "Symmetric and all $\\lambda_i > 0$."},
                     {"front": "$f(S)$ for symmetric $S$", "back": "$Q\\,f(\\Lambda)\\,Q^\\top$ (e.g. square root, inverse)."},
                     {"front": "`eig` vs `eigh`", "back": "`eigh` for symmetric: real, sorted, orthonormal."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain why $A^k = PD^kP^{-1}$ and why that makes long-run behaviour easy to predict.",
                          "minChars": 80,
                          "modelAnswer": "Multiplying $k$ copies of $PDP^{-1}$, every $P^{-1}P$ in the middle cancels, leaving $PD^kP^{-1}$. Powers of a diagonal matrix just raise each eigenvalue to the $k$-th power. So for large $k$ the eigenvalues with $|\\lambda| < 1$ vanish, those above 1 explode, and the largest $|\\lambda|$ and its eigenvector dominate the behaviour.",
                          "rubric": ["Shows the cancellation of $P^{-1}P$", "Says $D^k$ just powers the eigenvalues", "Connects $|\\lambda|$ above/below 1 to growth/decay in the long run"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Diagonalise $\\begin{bmatrix} 2 & 3 \\\\ 3 & 2 \\end{bmatrix}$ orthogonally ($Q\\Lambda Q^\\top$).",
                 "solution": "Eigenvalues 5 (vector $(1, 1)$) and $-1$ (vector $(1, -1)$). $Q = \\tfrac{1}{\\sqrt2}\\begin{bmatrix} 1 & 1 \\\\ 1 & -1 \\end{bmatrix}$, $\\Lambda = \\operatorname{diag}(5, -1)$. Not positive definite: one eigenvalue is negative."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "A matrix has eigenvalues 1, 1 and 2, but its eigenvalue-1 eigenspace is only a line. Is it diagonalisable?",
                 "solution": "No. It needs 3 independent eigenvectors, but there's one direction for λ = 1 and one for λ = 2: only 2. (Eigenvalue 1 appears twice but has a 1-dimensional eigenspace.)"},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "Why can a projection matrix be diagonalised but not inverted?",
                 "solution": "A projection onto a subspace $U$ has eigenvalue 1 on $U$ and 0 on $U^\\perp$, with a full basis of eigenvectors (it's symmetric), so $P = Q\\operatorname{diag}(1, \\dots, 1, 0, \\dots, 0)Q^\\top$. But a 0 eigenvalue makes it singular. Diagonalisable and invertible are independent properties."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-matrix",
                     "question": "For $A = \\begin{bmatrix} 4 & 1 \\\\ 2 & 3 \\end{bmatrix}$, give $D$ in $A = PDP^{-1}$ with the larger eigenvalue first.",
                     "rows": 2, "cols": 2, "answer": [[5, 0], [0, 2]],
                     "hint": "Trace 7, determinant 10."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "$A$ has eigenvalues 5 and 2. What is $\\operatorname{tr}(A^2)$?",
                     "answer": "29", "hint": "$A^2$ has eigenvalues $25$ and $4$."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "What is the largest eigenvalue of $\\begin{bmatrix} 2 & 1 \\\\ 1 & 2 \\end{bmatrix}^{10}$?",
                     "answer": "59049", "hint": "$3^{10}$."},
                    {"id": "pm-4", "type": "math-matrix",
                     "question": "A symmetric matrix has eigenvalue 3 with unit eigenvector $\\tfrac{1}{\\sqrt2}(1, 1)$ and eigenvalue 1 with $\\tfrac{1}{\\sqrt2}(1, -1)$. Reconstruct it.",
                     "rows": 2, "cols": 2, "answer": [[2, 1], [1, 2]],
                     "hint": "$3\\mathbf{q}_1\\mathbf{q}_1^\\top + 1\\mathbf{q}_2\\mathbf{q}_2^\\top$."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "What is the smallest eigenvalue of $\\begin{bmatrix} 2 & -1 \\\\ -1 & 2 \\end{bmatrix}$? (Is it positive definite?)",
                     "answer": "1", "hint": "Eigenvectors $(1, 1)$ and $(1, -1)$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `reconstruct(P, eigenvalues)` returning $PDP^{-1}$, and `power_diag(P, eigenvalues, k)` returning $A^k = PD^kP^{-1}$ (power only the eigenvalues).",
                     "initialCode": "import numpy as np\n\ndef reconstruct(P, eigenvalues):\n    # TODO: P @ diag @ inv(P)\n    pass\n\ndef power_diag(P, eigenvalues, k):\n    # TODO: raise the eigenvalues to the k-th power\n    pass\n\nP = np.array([[1.0, 1.0], [1.0, -2.0]])\nprint(np.round(reconstruct(P, [5, 2]), 6), np.round(power_diag(P, [5, 2], 3), 6))",
                     "solution": "import numpy as np\n\ndef reconstruct(P, eigenvalues):\n    P = np.asarray(P, dtype=float)\n    return P @ np.diag(eigenvalues) @ np.linalg.inv(P)\n\ndef power_diag(P, eigenvalues, k):\n    return reconstruct(P, np.asarray(eigenvalues, dtype=float) ** k)\n\nP = np.array([[1.0, 1.0], [1.0, -2.0]])\nprint(np.round(reconstruct(P, [5, 2]), 6), np.round(power_diag(P, [5, 2], 3), 6))",
                     "expected": "[[4. 1.]\n [2. 3.]] [[86. 39.]\n [78. 47.]]",
                     "tests": "import numpy as np\nP = np.array([[1.0, 1], [1, -2]])\nassert np.allclose(reconstruct(P, [5, 2]), [[4, 1], [2, 3]])\nassert np.allclose(power_diag(P, [5, 2], 3), np.linalg.matrix_power(np.array([[4, 1], [2, 3]]), 3))\nassert np.allclose(power_diag(P, [5, 2], 0), np.eye(2)), 'A^0 is the identity'\nassert np.allclose(power_diag(P, [5, 2], -1), np.linalg.inv([[4, 1], [2, 3]])), 'k = -1 gives the inverse'",
                     "hints": ["`np.diag(eigenvalues)` builds $D$.", "`np.asarray(eigenvalues, dtype=float) ** k` powers each eigenvalue (floats allow negative $k$)."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `apply_function(S, f)` for a symmetric matrix: $Q\\,f(\\Lambda)\\,Q^\\top$ using `np.linalg.eigh`, where `f` is applied to each eigenvalue. Then `apply_function(S, np.sqrt)` is a matrix square root.",
                     "initialCode": "import numpy as np\n\ndef apply_function(S, f):\n    # TODO: eigh, apply f to the eigenvalues, rebuild\n    pass\n\nS = np.array([[2.0, 1.0], [1.0, 2.0]])\nR = apply_function(S, np.sqrt)\nprint(np.allclose(R @ R, S))",
                     "solution": "import numpy as np\n\ndef apply_function(S, f):\n    vals, Q = np.linalg.eigh(np.asarray(S, dtype=float))\n    return Q @ np.diag(f(vals)) @ Q.T\n\nS = np.array([[2.0, 1.0], [1.0, 2.0]])\nR = apply_function(S, np.sqrt)\nprint(np.allclose(R @ R, S))",
                     "expected": "True",
                     "tests": "import numpy as np\nS = np.array([[2.0, 1], [1, 2]])\nR = apply_function(S, np.sqrt)\nassert np.allclose(R @ R, S) and np.allclose(R, R.T)\nassert np.allclose(apply_function(S, lambda v: 1 / v), np.linalg.inv(S)), 'f = 1/x gives the inverse'\nassert np.allclose(apply_function(S, lambda v: v ** 3), np.linalg.matrix_power(S, 3))\nC = np.cov(np.random.default_rng(1).normal(size=(4, 50)))\nassert np.allclose(apply_function(C, np.sqrt) @ apply_function(C, np.sqrt), C)",
                     "hints": ["`vals, Q = np.linalg.eigh(S)`.", "`Q @ np.diag(f(vals)) @ Q.T`."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "What does $A = PDP^{-1}$ mean geometrically?",
                     "options": ["$A$ is a rotation", "In the basis of its eigenvectors, $A$ just stretches each axis by its eigenvalue", "$A$ is symmetric", "$A$ is invertible"], "correctAnswer": 1,
                     "explanation": "Change to eigen-coordinates, stretch, change back."},
                    {"id": "pcon-2", "question": "Which matrices are guaranteed to be diagonalisable with an orthogonal $Q$?",
                     "options": ["All invertible matrices", "All symmetric matrices", "All triangular matrices", "All matrices with positive entries"], "correctAnswer": 1,
                     "explanation": "That's the spectral theorem."},
                    {"id": "pcon-3", "question": "$x_{t+1} = Ax_t$ with eigenvalues $0.9$ and $0.5$. What happens long-term?",
                     "options": ["It explodes", "It decays to 0, slowest along the $0.9$ eigenvector", "It stays constant", "It rotates forever"], "correctAnswer": 1,
                     "explanation": "Both $|\\lambda| < 1$; $0.5^t$ dies first, then $0.9^t$."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? (Select all.)",
             "options": ["An $n \\times n$ matrix with $n$ distinct eigenvalues is diagonalisable", "Every symmetric matrix can be written $Q\\Lambda Q^\\top$ with orthogonal $Q$", "Every invertible matrix is diagonalisable", "Every diagonalisable matrix is invertible", "If $A = PDP^{-1}$, then $A^k = PD^kP^{-1}$"],
             "correctAnswer": [0, 1, 4],
             "explanation": "The shear is invertible but not diagonalisable; a projection is diagonalisable but not invertible."},
            {"id": "q2", "type": "matrix", "dimension": "Numerical", "rows": 2, "cols": 2,
             "question": "$A = PDP^{-1}$ with $D = \\operatorname{diag}(5, 2)$. Write $D^3$.",
             "correctAnswer": [[125, 0], [0, 8]],
             "explanation": "Power each diagonal entry."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "The shear $\\begin{bmatrix} 1 & 1 \\\\ 0 & 1 \\end{bmatrix}$ is diagonalisable.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: eigenvalue 1 twice, but only one eigen-direction."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "$A$ has eigenvalues 2 and 0.5. What is $\\det(A^{10})$?",
             "correctAnswer": "1",
             "explanation": "$(2 \\cdot 0.5)^{10} = 1$: one direction grows like $2^{10}$ while the other shrinks like $0.5^{10}$."},
            {"id": "q5", "type": "mcq", "dimension": "Theory",
             "question": "For a symmetric matrix $S = Q\\Lambda Q^\\top$, what is $Q^{-1}$?",
             "options": ["$Q$", "$Q^\\top$", "$\\Lambda^{-1}$", "It must be computed by elimination"], "correctAnswer": 1,
             "explanation": "$Q$ is orthogonal, so its inverse is its transpose."},
            {"id": "q6", "type": "matrix", "dimension": "Numerical", "rows": 2, "cols": 2,
             "question": "A symmetric matrix has eigenvalue 4 with eigenvector $\\tfrac{1}{\\sqrt2}(1, 1)$ and eigenvalue 2 with $\\tfrac{1}{\\sqrt2}(1, -1)$. Reconstruct it.",
             "correctAnswer": [[3, 1], [1, 3]],
             "explanation": "$4 \\cdot \\tfrac12\\begin{bmatrix} 1 & 1 \\\\ 1 & 1 \\end{bmatrix} + 2 \\cdot \\tfrac12\\begin{bmatrix} 1 & -1 \\\\ -1 & 1 \\end{bmatrix}$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This computes $A^{10}$ for a non-symmetric $A$ but disagrees with `np.linalg.matrix_power`. What's the bug?",
             "code": "import numpy as np\nA = np.array([[4.0, 1.0], [2.0, 3.0]])\nvals, P = np.linalg.eig(A)\nA10 = P @ np.diag(vals ** 10) @ P.T     # wrong!",
             "options": ["`P.T` is not `P^-1` here (the eigenvectors aren't orthonormal): use `np.linalg.inv(P)`", "`vals ** 10` should be `vals * 10`", "`eig` should be `eigh`", "The order should be `P.T @ D @ P`"], "correctAnswer": 0,
             "explanation": "Only symmetric matrices have orthonormal eigenvectors. (Switching to `eigh` would be wrong too: it assumes symmetry and would silently give a different matrix.)"},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "You whiten a dataset by multiplying centred data by $\\Sigma^{-1/2} = Q\\Lambda^{-1/2}Q^\\top$. What does the result look like, and when would this fail?",
             "options": ["Covariance $I$: uncorrelated features with unit variance; it fails if some eigenvalue of $\\Sigma$ is 0 (redundant features)", "All features become 0", "Features become perfectly correlated", "It always works, for any data"], "correctAnswer": 0,
             "explanation": "$\\Sigma^{-1/2}\\Sigma\\Sigma^{-1/2} = I$. A zero eigenvalue makes $\\Lambda^{-1/2}$ undefined; in practice add a small $\\epsilon$ or drop that direction."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for computing $A^{100}$ by diagonalisation.",
             "items": ["Form $P$ (eigenvectors as columns) and $D$", "Compute $PD^{100}P^{-1}$", "Find the eigenvalues and eigenvectors of $A$", "Raise each diagonal entry of $D$ to the 100th power"],
             "correctAnswer": [2, 0, 3, 1],
             "explanation": "Eigen-pairs, build $P$ and $D$, power the diagonal, multiply back."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"What does the spectral theorem say, and why does it matter in ML?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Symmetric matrices have real eigenvalues and orthonormal eigenvectors: $S = Q\\Lambda Q^\\top$",
                               "Geometric meaning: rotate to perpendicular axes, stretch, rotate back; or $S = \\sum\\lambda_i\\mathbf{q}_i\\mathbf{q}_i^\\top$",
                               "An ML use: PCA on the covariance, whitening, Hessian curvature at a minimum, or positive definiteness ⟺ positive eigenvalues"],
             "explanation": "Statement, geometry, and an application."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Diagonalise, forecast, and whiten.** Use eigendecompositions for three real jobs: long-run forecasts, a famous recurrence in closed form, and a classic preprocessing step.\n\n1. `diagonalize(A)` (refusing defective matrices and complex eigenvalues) and `power_via_eig(A, k)`, then Meena's week-100 forecast.\n2. `fibonacci(n)` from the eigenvalues of $\\begin{bmatrix} 1 & 1 \\\\ 1 & 0 \\end{bmatrix}$: no loop over $n$.\n3. `spectral(S)`, `matrix_sqrt(S)`, and `whiten(X)`: centre the data and multiply by $\\Sigma^{-1/2}$ so its covariance becomes the identity.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Diagonalise and power", "description": "$A = PDP^{-1}$, refuse what can't be diagonalised, and forecast week 100.", "tests": M1_TESTS},
                {"id": "m2", "title": "Fibonacci in closed form", "description": "Binet's formula from eigenvalues, exact up to $F_{70}$.", "tests": M2_TESTS},
                {"id": "m3", "title": "Spectral tools", "description": "Matrix square roots and whitening a correlated dataset.", "tests": M3_TESTS},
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
