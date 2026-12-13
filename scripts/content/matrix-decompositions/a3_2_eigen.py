"""
Generates A3.2 "Eigenvalues and Eigenvectors" (MML ch. 4.2, written in our own words).

Run from the repo root:
    python3 scripts/content/matrix-decompositions/a3_2_eigen.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "matrix-decompositions", "chapters", "02-eigenvalues-eigenvectors.json")

PURPLE, DARK, ORANGE, BLUE = "#7B287D", "#330C2F", "#E07A5F", "#3D8BFD"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def is_eig(A, v, lam):
    A, v = np.asarray(A, float), np.asarray(v, float)
    return np.linalg.norm(v) > 0 and np.allclose(A @ v, lam * v)


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
S = np.array([[2, 1], [1, 2]])
assert is_eig(S, [1, 1], 3) and is_eig(S, [1, -1], 1) and is_eig(S, [2, 2], 3) and not np.allclose(S @ [1, 0], [2, 0])
A = np.array([[4, 1], [2, 3]])
assert np.allclose(sorted(np.linalg.eigvals(A).real), [2.0, 5.0])
assert is_eig(A, [1, 1], 5) and is_eig(A, [1, -2], 2)
assert np.trace(A) == 7 and round(np.linalg.det(A)) == 10
# Markov chain: column-stochastic
M = np.array([[0.9, 0.2], [0.1, 0.8]])
assert np.allclose(M.sum(axis=0), 1)
assert np.allclose(sorted(np.linalg.eigvals(M)), [0.7, 1.0])
assert is_eig(M, [2, 1], 1) and is_eig(M, [1, -1], 0.7)
x = np.array([1.0, 0.0])
for _ in range(60):
    x = M @ x
assert np.allclose(x, [2 / 3, 1 / 3])
assert np.allclose(np.linalg.matrix_power(M, 1) @ [1, 0], [0.9, 0.1]) and np.allclose(M @ M @ [1, 0], [0.83, 0.17])
# Power iteration on S from (1, 0)
v = np.array([1.0, 0.0])
iterates = [v.copy()]
for _ in range(4):
    v = S @ v
    v = v / np.linalg.norm(v)
    iterates.append(v.copy())
raw = [np.array([1, 0]), S @ [1, 0], S @ S @ [1, 0], S @ S @ S @ [1, 0]]
assert [r.tolist() for r in raw] == [[1, 0], [2, 1], [5, 4], [14, 13]]
# Special matrices
assert np.allclose(sorted(np.linalg.eigvals([[2, 1, 0], [0, 3, 4], [0, 0, 5]]).real), [2, 3, 5])
assert is_eig([[2, 1, 0], [0, 3, 4], [0, 0, 5]], [1, 0, 0], 2)
ev_rot = np.linalg.eigvals([[0, -1], [1, 0]])
assert np.allclose(sorted(ev_rot.imag), [-1, 1]) and np.allclose(ev_rot.real, 0)
assert np.allclose(sorted(np.linalg.eigvals([[1, 0], [0, 0]]).real), [0, 1])
assert np.allclose(sorted(np.linalg.eigvals([[1, 0], [0, -1]]).real), [-1, 1])
# Shear: lambda = 1 twice, only one eigen-direction
SH = np.array([[1.0, 1], [0, 1]])
assert np.allclose(np.linalg.eigvals(SH), [1, 1]) and np.linalg.matrix_rank(SH - np.eye(2)) == 1
# Row reduction changes eigenvalues
assert np.allclose(sorted(np.linalg.eigvals([[4, 1], [0, 2.5]])), [2.5, 4])
# Quiz / practice
assert np.allclose(sorted(np.linalg.eigvals([[2, 3], [3, 2]]).real), [-1, 5])
assert is_eig([[1, 1], [4, 1]], [1, 2], 3)
assert 3 ** 2 + 1 == 10
ev = np.roots([1, -6, 8])
assert np.allclose(sorted(ev), [2, 4])
ZERO = [[[1, 2], [2, 4]], [[1, 0], [0, 0]], [[0, -1], [1, 0]], [[1, 0], [0, 1]], [[0, 1], [0, 0]]]
assert [bool(np.any(np.isclose(np.linalg.eigvals(m), 0))) for m in ZERO] == [True, True, False, False, True]
assert 1.5 ** 50 > 6e8
# np.linalg.eig returns eigenvectors as columns
vals, vecs = np.linalg.eig(A.astype(float))
for i in range(2):
    assert np.allclose(A @ vecs[:, i], vals[i] * vecs[:, i])
assert not all(np.allclose(A @ vecs[i], vals[i] * vecs[i]) for i in range(2))

# Code trace: power iteration without normalising, integers
TRACE_CODE = """A = [[2, 1], [1, 2]]
v = [1, 0]
v = [A[0][0]*v[0] + A[0][1]*v[1], A[1][0]*v[0] + A[1][1]*v[1]]
v = [A[0][0]*v[0] + A[0][1]*v[1], A[1][0]*v[0] + A[1][1]*v[1]]
v = [A[0][0]*v[0] + A[0][1]*v[1], A[1][0]*v[0] + A[1][1]*v[1]]
ratio = v[1] / v[0]"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": {k: (round(val, 6) if isinstance(val, float) else val) for k, val in ns.items()}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[2]["vars"]["v"] == [2, 1] and TRACE[3]["vars"]["v"] == [5, 4] and TRACE[4]["vars"]["v"] == [14, 13]
TRACE[2]["note"] = "One multiplication: (1, 0) → (2, 1)."
TRACE[3]["note"] = "Again: (5, 4). The entries are getting closer to each other."
TRACE[5]["note"] = "13/14 ≈ 0.93: the direction is approaching (1, 1), the top eigenvector (λ = 3)."

CODE_EIG = """import numpy as np

A = np.array([[4.0, 1.0], [2.0, 3.0]])
vals, vecs = np.linalg.eig(A)          # eigenvectors are the COLUMNS of vecs
vals, vecs = vals.real, vecs.real      # all real here; some NumPy versions return complex types

for i in range(2):
    lam, v = vals[i], vecs[:, i]
    print(f'lambda = {lam:.1f}, v = {np.round(v / v[0], 3).tolist()}, A v == lambda v: {np.allclose(A @ v, lam * v)}')

print('sum of eigenvalues =', round(vals.sum(), 6), ' trace =', np.trace(A))
print('product of eigenvalues =', round(vals.prod(), 6), ' det =', round(np.linalg.det(A), 6))"""

CODE_MARKOV = """import numpy as np

# Column j says where stall j's customers go next week
M = np.array([[0.9, 0.2],
              [0.1, 0.8]])
share = np.array([1.0, 0.0])          # week 0: everyone at stall A
for week in [1, 2, 5, 20, 60]:
    print(f'week {week:2}:', np.round(np.linalg.matrix_power(M, week) @ share, 4).tolist())

vals, vecs = np.linalg.eig(M)
vals, vecs = vals.real, vecs.real
v = vecs[:, np.argmax(vals)]
print('eigenvector for lambda = 1, scaled to sum 1:', np.round(v / v.sum(), 4).tolist())"""

OUT_EIG, OUT_MARKOV = run(CODE_EIG), run(CODE_MARKOV)
assert "lambda = 5.0, v = [1.0, 1.0]" in OUT_EIG and "lambda = 2.0, v = [1.0, -2.0]" in OUT_EIG
assert "week 60: [0.6667, 0.3333]" in OUT_MARKOV and "[0.6667, 0.3333]" in OUT_MARKOV.splitlines()[-1]

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
def ref_power(Am, iters=1000, tol=1e-12):
    Am = np.asarray(Am, float)
    v = np.ones(len(Am)) / math.sqrt(len(Am))
    for _ in range(iters):
        w = Am @ v
        w = w / np.linalg.norm(w)
        if np.linalg.norm(w - v) < tol:
            v = w
            break
        v = w
    return float(v @ Am @ v), v


def ref_stationary(P):
    _, v = ref_power(P)
    return v / v.sum()


def ref_pagerank(links, d=0.85):
    pages = sorted(links)
    n = len(pages)
    idx = {p: i for i, p in enumerate(pages)}
    Mm = np.zeros((n, n))
    for p, outs in links.items():
        for q in outs:
            Mm[idx[q], idx[p]] = 1 / len(outs)
    G = d * Mm + (1 - d) / n * np.ones((n, n))
    r = ref_stationary(G)
    return {p: float(r[idx[p]]) for p in pages}


WEB = {"menu": ["about", "chai"], "about": ["menu"], "chai": ["menu", "about", "snacks"], "snacks": ["chai"]}
pr = ref_pagerank(WEB)
assert np.isclose(sum(pr.values()), 1)
assert max(pr, key=pr.get) == "menu" and min(pr, key=pr.get) == "snacks"
lam_s, _ = ref_power(S)
assert np.isclose(lam_s, 3)
P3 = np.array([[0.5, 0.2, 0.3], [0.3, 0.6, 0.1], [0.2, 0.2, 0.6]])
st = ref_stationary(P3)
assert np.allclose(P3 @ st, st) and np.isclose(st.sum(), 1)

APPLY_STARTER = '''import numpy as np

def power_iteration(A, iters=1000, tol=1e-12):
    # TODO: start from a unit vector of ones; repeat v <- A v / |A v| until it stops changing.
    # Return (eigenvalue, v) with v of length 1 and eigenvalue = v . (A v)  (the Rayleigh quotient)
    pass

def stationary_distribution(P):
    # TODO: P is column-stochastic (columns sum to 1). Find the eigenvector for eigenvalue 1
    # with power iteration and scale it so its entries sum to 1.
    pass

def pagerank(links, d=0.85):
    # TODO: links maps each page to the pages it links to.
    # 1. Sort the page names; build M with M[j, i] = 1 / (number of links out of page i) if i links to j.
    # 2. Google matrix G = d * M + (1 - d) / n  (every entry).
    # 3. Return {page: score} from the stationary distribution of G.
    pass

WEB = {"menu": ["about", "chai"], "about": ["menu"], "chai": ["menu", "about", "snacks"], "snacks": ["chai"]}
print(power_iteration(np.array([[2.0, 1.0], [1.0, 2.0]])))
'''

M1_TESTS = """import numpy as np
lam, v = power_iteration(np.array([[2.0, 1.0], [1.0, 2.0]]))
assert np.isclose(lam, 3), 'the top eigenvalue of [[2, 1], [1, 2]] is 3'
assert np.isclose(np.linalg.norm(v), 1) and np.allclose(np.abs(v), [np.sqrt(0.5)] * 2)
lam, v = power_iteration(np.array([[4.0, 1.0], [2.0, 3.0]]))
assert np.isclose(lam, 5) and np.allclose(np.array([[4.0, 1.0], [2.0, 3.0]]) @ v, 5 * v)
rng = np.random.default_rng(7)
B = rng.normal(size=(6, 6)); C = B @ B.T
lam, v = power_iteration(C)
assert np.isclose(lam, np.linalg.eigvalsh(C).max()), 'matches the largest eigenvalue from NumPy'
assert np.allclose(C @ v, lam * v, atol=1e-6)"""

M2_TESTS = """import numpy as np
s = stationary_distribution(np.array([[0.9, 0.2], [0.1, 0.8]]))
assert np.allclose(s, [2 / 3, 1 / 3]), 'in the long run two thirds of the customers are at stall A'
P3 = np.array([[0.5, 0.2, 0.3], [0.3, 0.6, 0.1], [0.2, 0.2, 0.6]])
s3 = stationary_distribution(P3)
assert np.isclose(s3.sum(), 1) and np.all(s3 > 0)
assert np.allclose(P3 @ s3, s3), 'stationary: one more week changes nothing'"""

M3_TESTS = """import numpy as np
WEB = {"menu": ["about", "chai"], "about": ["menu"], "chai": ["menu", "about", "snacks"], "snacks": ["chai"]}
pr = pagerank(WEB)
assert set(pr) == set(WEB) and np.isclose(sum(pr.values()), 1)
assert max(pr, key=pr.get) == 'menu', 'the menu page collects the most links'
assert min(pr, key=pr.get) == 'snacks'
pages = sorted(WEB); n = len(pages); idx = {p: i for i, p in enumerate(pages)}
M = np.zeros((n, n))
for p, outs in WEB.items():
    for q in outs:
        M[idx[q], idx[p]] = 1 / len(outs)
G = 0.85 * M + 0.15 / n
vals, vecs = np.linalg.eig(G)
r = np.real(vecs[:, np.argmax(np.real(vals))]); r = r / r.sum()
assert np.allclose([pr[p] for p in pages], r, atol=1e-6), 'matches the eigenvector computed by NumPy'"""

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
POWER_PTS = [dict({"x": round(float(p[0]), 3), "y": round(float(p[1]), 3), "color": ORANGE if i else DARK, "radius": 4},
                  **({"label": f"step {i}"} if i < 2 else {}))
             for i, p in enumerate(iterates)] + [{"x": 0.707, "y": 0.707, "label": "target (1, 1)/√2", "color": PURPLE, "radius": 3}]

chapter = {
    "id": "md-eigen",
    "slug": "02-eigenvalues-eigenvectors",
    "title": "Eigenvalues and Eigenvectors",
    "glossary": [
        {"term": "eigenvector", "definition": "A nonzero vector $\\mathbf{x}$ that a matrix only stretches (or flips): $A\\mathbf{x} = \\lambda\\mathbf{x}$. Its direction is unchanged."},
        {"term": "eigenvalue", "definition": "The stretch factor $\\lambda$ in $A\\mathbf{x} = \\lambda\\mathbf{x}$. Negative means flipped; 0 means crushed; it can be a complex number.", "latex": "\\lambda"},
        {"term": "characteristic polynomial", "definition": "$p(\\lambda) = \\det(A - \\lambda I)$. Its roots are exactly the eigenvalues of $A$. For $2 \\times 2$: $\\lambda^2 - \\operatorname{tr}(A)\\lambda + \\det(A)$.", "latex": "p(\\lambda)"},
        {"term": "eigenspace", "definition": "All eigenvectors for one eigenvalue $\\lambda$, plus $\\mathbf{0}$: the null space of $A - \\lambda I$. A subspace.", "latex": "E_\\lambda"},
        {"term": "power iteration", "definition": "Repeatedly multiplying a vector by $A$ (and rescaling). It converges to the eigenvector of the eigenvalue with the largest absolute value."},
        {"term": "stationary distribution", "definition": "For a Markov chain with transition matrix $P$, a probability vector $\\boldsymbol{\\pi}$ with $P\\boldsymbol{\\pi} = \\boldsymbol{\\pi}$: an eigenvector for eigenvalue 1, describing the long-run behaviour."},
        {"term": "spectral radius", "definition": "The largest absolute value of the eigenvalues. If it's above 1, repeated multiplication blows up; below 1, it dies out.", "latex": "\\rho(A)"},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Where Do the Customers End Up?",
                 "content": "Meena now runs two stalls, A and B. Each week, 90% of A's regulars come back to A and 10% try B; of B's regulars, 80% stay and 20% drift over to A. As a matrix (column $j$ = where stall $j$'s customers go):\n\n$$M = \\begin{bmatrix} 0.9 & 0.2 \\\\ 0.1 & 0.8 \\end{bmatrix}.$$\n\nStart with everyone at A, $(1, 0)$. Next week the split is $M(1, 0) = (0.9, 0.1)$, then $(0.83, 0.17)$, and after a few months it settles at about $(0.667, 0.333)$ and **stops moving**. That final split is a vector $M$ leaves unchanged: $M\\mathbf{x} = 1 \\cdot \\mathbf{x}$. A vector that a matrix maps to a multiple of itself is an **eigenvector**, and the multiple is its **eigenvalue**."},
                {"id": "u-def", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Eigenvalue and eigenvector)",
                          "body": "For a square matrix $A$, a number $\\lambda$ and a **nonzero** vector $\\mathbf{x}$ with\n\n$$A\\mathbf{x} = \\lambda\\mathbf{x}$$\n\nare an **[[eigenvalue]]** and an **[[eigenvector]]** of $A$. Geometrically: $A$ doesn't turn $\\mathbf{x}$ at all, it only stretches it by $\\lambda$ (flips it if $\\lambda < 0$, crushes it if $\\lambda = 0$). Any nonzero multiple of an eigenvector is again an eigenvector, so really we find eigen-**directions**."}},
                {"id": "u-recall", "type": "text",
                 "content": "You've met two already. In A1.7, $\\begin{bmatrix} 2 & 1 \\\\ 1 & 2 \\end{bmatrix}$ stretched $(1, 1)$ by 3 and left $(1, -1)$ alone ($\\lambda = 1$); in that basis the matrix became $\\operatorname{diag}(3, 1)$. And in A2.6 a rotation by 30° turned **every** vector, so it had no real eigenvectors at all."},
                {"id": "u-viz", "type": "visualizer", "title": "[[2, 1], [1, 2]]: the arrows along (1, 1) and (1, −1) stay on their lines",
                 "data": {"lens": "matrix-transform", "visualizerData": {
                     "matrix": [[2, 1], [1, 2]], "editable": True, "animate": True,
                     "show": ["grid", "unit-square"],
                     "vectors": [{"x": 1, "y": 1, "label": "λ = 3", "color": PURPLE}, {"x": 1, "y": -1, "label": "λ = 1", "color": ORANGE}],
                     "presets": [
                         {"label": "Symmetric [[2,1],[1,2]]", "matrix": [[2, 1], [1, 2]]},
                         {"label": "[[4,1],[2,3]]", "matrix": [[4, 1], [2, 3]]},
                         {"label": "Shear (one direction)", "matrix": [[1, 1], [0, 1]]},
                         {"label": "Rotation (none)", "matrix": [[0, -1], [1, 0]]}]}}},
                {"id": "u-qc-which", "type": "quick-check",
                 "data": {"question": "Which are eigenvectors of $\\begin{bmatrix} 2 & 1 \\\\ 1 & 2 \\end{bmatrix}$? Select all that apply.",
                          "format": "multi",
                          "options": ["$(1, 1)$", "$(1, -1)$", "$(2, 2)$", "$(1, 0)$", "$(0, 0)$"],
                          "answer": [0, 1, 2],
                          "explanation": "$(1, 1) \\mapsto (3, 3)$ and $(2, 2) \\mapsto (6, 6)$ (λ = 3); $(1, -1) \\mapsto (1, -1)$ (λ = 1). $(1, 0) \\mapsto (2, 1)$ changes direction. $(0, 0)$ is excluded by definition: it would be an \"eigenvector\" of everything."}},
                {"id": "u-charpoly", "type": "callout",
                 "data": {"variant": "theorem", "label": "Theorem (Finding eigenvalues)",
                          "body": "$\\lambda$ is an eigenvalue of $A$ exactly when\n\n$$\\det(A - \\lambda I) = 0.$$\n\nThe left side is a polynomial in $\\lambda$ of degree $n$, the **[[characteristic polynomial]]**. For a $2 \\times 2$ matrix it is $\\lambda^2 - \\operatorname{tr}(A)\\,\\lambda + \\det(A)$.",
                          "proof": "$A\\mathbf{x} = \\lambda\\mathbf{x}$ rewrites as $(A - \\lambda I)\\mathbf{x} = \\mathbf{0}$. A **nonzero** solution exists exactly when $A - \\lambda I$ is singular (A1.6, A3.1), i.e. when its determinant is 0. For $2 \\times 2$, expand $\\det\\begin{bmatrix} a - \\lambda & b \\\\ c & d - \\lambda \\end{bmatrix} = \\lambda^2 - (a + d)\\lambda + (ad - bc)$."}},
                {"id": "u-we", "type": "worked-example", "title": "Eigenvalues and eigenvectors of [[4, 1], [2, 3]]",
                 "data": [
                     {"label": "Characteristic polynomial", "content": "$\\operatorname{tr} = 7$, $\\det = 12 - 2 = 10$: $\\lambda^2 - 7\\lambda + 10 = (\\lambda - 5)(\\lambda - 2)$. Eigenvalues 5 and 2."},
                     {"label": "λ = 5", "content": "$A - 5I = \\begin{bmatrix} -1 & 1 \\\\ 2 & -2 \\end{bmatrix}$. Its null space: $-x_1 + x_2 = 0$, so $\\mathbf{x} = (1, 1)$."},
                     {"label": "λ = 2", "content": "$A - 2I = \\begin{bmatrix} 2 & 1 \\\\ 2 & 1 \\end{bmatrix}$: $2x_1 + x_2 = 0$, so $\\mathbf{x} = (1, -2)$."},
                     {"label": "Check", "content": "$A(1, 1) = (5, 5)$ ✓ and $A(1, -2) = (2, -4)$ ✓. Also $5 + 2 = 7 = \\operatorname{tr}$ and $5 \\cdot 2 = 10 = \\det$."}],
                 "meta": {"insight": "Two steps every time: roots of $\\det(A - \\lambda I)$, then the null space of $A - \\lambda I$ for each root."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: use the trace and determinant",
                 "data": {"steps": [
                     {"content": "A $2 \\times 2$ matrix has trace 7 and determinant 10. One eigenvalue is 5."},
                     {"content": "The eigenvalues add up to the trace and multiply to the determinant."},
                     {"blank": True, "prompt": "The other eigenvalue is…", "format": "numeric", "answer": "2"},
                     {"content": "Check with the product: $5 \\cdot 2 = 10$ ✓"}],
                     "explanation": "$7 - 5 = 2$."}},
                {"id": "u-detr", "type": "callout",
                 "data": {"variant": "theorem", "label": "Theorem (Eigenvalues, determinant and trace)",
                          "body": "Counting eigenvalues with multiplicity (and allowing complex ones),\n\n$$\\det(A) = \\lambda_1\\lambda_2\\cdots\\lambda_n, \\qquad \\operatorname{tr}(A) = \\lambda_1 + \\lambda_2 + \\dots + \\lambda_n.$$\n\nThe promise from A3.1, kept. In particular $A$ is singular exactly when $0$ is an eigenvalue: some direction gets crushed."}},
                {"id": "u-eigenspace", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Eigenspace)",
                          "body": "For an eigenvalue $\\lambda$, the **[[eigenspace]]** $E_\\lambda$ is the null space of $A - \\lambda I$: all its eigenvectors plus $\\mathbf{0}$. It can be bigger than a line. The identity has $E_1 = \\mathbb{R}^n$ (every vector is an eigenvector). But it can also be smaller than you'd hope: the shear $\\begin{bmatrix} 1 & 1 \\\\ 0 & 1 \\end{bmatrix}$ has $\\lambda = 1$ as a **double** root, yet only **one** eigen-direction, $(1, 0)$. Such matrices are called *defective*; you'll see in A3.4 why they can't be diagonalised."}},
                {"id": "u-compare", "type": "comparison",
                 "data": {"headers": ["Matrix", "Eigenvalues", "Eigenvectors"],
                          "items": [
                              ["Triangular / diagonal", "the diagonal entries", "for diagonal: the standard basis"],
                              ["Projection (A2.5)", "1 (on the subspace) and 0 (its complement)", "the subspace and its orthogonal complement"],
                              ["Reflection", "$1$ and $-1$", "the mirror line and its normal"],
                              ["Rotation by $\\theta \\neq 0°, 180°$", "complex: $\\cos\\theta \\pm i\\sin\\theta$", "no real ones"],
                              ["Symmetric", "always real", "can be chosen orthogonal (A3.4)"]]}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "$A\\mathbf{x} = 3\\mathbf{x}$. What does $A^2$ do to $\\mathbf{x}$?",
                 "data": {"options": ["$A^2\\mathbf{x} = 3\\mathbf{x}$", "$A^2\\mathbf{x} = 6\\mathbf{x}$", "$A^2\\mathbf{x} = 9\\mathbf{x}$", "$\\mathbf{x}$ is no longer an eigenvector"],
                          "answer": "$A^2\\mathbf{x} = 9\\mathbf{x}$.",
                          "explanation": "$A(A\\mathbf{x}) = A(3\\mathbf{x}) = 3A\\mathbf{x} = 9\\mathbf{x}$. Powers keep the eigenvectors and raise the eigenvalues to that power: $A^k\\mathbf{x} = \\lambda^k\\mathbf{x}$. (Likewise $A^{-1}\\mathbf{x} = \\tfrac13\\mathbf{x}$.) This is the key to the next idea."}},
                {"id": "u-power", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Power iteration: why the customers settle",
                          "body": "Write the start as a mix of eigenvectors: for Meena's chain, $(1, 0) = \\tfrac13(2, 1) + \\tfrac13(1, -1)$, with eigenvalues 1 and 0.7. After $k$ weeks:\n\n$$M^k(1, 0) = \\tfrac13 \\cdot 1^k(2, 1) + \\tfrac13 \\cdot 0.7^k(1, -1).$$\n\nThe $0.7^k$ part fades away, leaving $\\tfrac13(2, 1) = (0.667, 0.333)$. In general, repeatedly multiplying by $A$ (and rescaling) makes the component with the **largest** $|\\lambda|$ dominate: this is **[[power iteration]]**, and it converges at the rate $|\\lambda_2 / \\lambda_1|$ per step. The settled split is the chain's **[[stationary distribution]]**."}},
                {"id": "u-viz-power", "type": "visualizer", "title": "Power iteration on [[2, 1], [1, 2]] from (1, 0): steps 2, 3, 4 (unlabelled) crowd in on the λ = 3 direction (dashed)",
                 "data": {"lens": "geometry", "visualizerData": {
                     "range": {"x": [-0.2, 1.2], "y": [-0.2, 1.0]},
                     "lines": [{"m": 1, "c": 0, "color": PURPLE, "dashed": True}],
                     "points": POWER_PTS}}},
                {"id": "u-counter", "type": "counterexample", "title": "Row reduction destroys eigenvalues",
                 "content": "$\\begin{bmatrix} 4 & 1 \\\\ 2 & 3 \\end{bmatrix}$ has eigenvalues 5 and 2. One elimination step ($R_2 \\leftarrow R_2 - \\tfrac12 R_1$) gives $\\begin{bmatrix} 4 & 1 \\\\ 0 & 2.5 \\end{bmatrix}$, whose eigenvalues are 4 and 2.5.",
                 "meta": {"misconception": "Row-reduce to triangular form and read the eigenvalues off the diagonal.",
                          "correction": "Row operations keep the solution set of $A\\mathbf{x} = \\mathbf{b}$, not the eigenvalues. Use the characteristic polynomial, or a change of basis $S^{-1}AS$ (similar matrices **do** share eigenvalues)."}},
                {"id": "u-pitfall", "type": "pitfall",
                 "meta": {"misconception": "`vals, vecs = np.linalg.eig(A)` gives the eigenvectors as `vecs[0]`, `vecs[1]`, …",
                          "correction": "They're the **columns**: `vecs[:, i]` goes with `vals[i]`. Rows are a common, silent bug. Also, eigenvectors come back scaled to length 1 with an arbitrary sign, so compare directions, not raw numbers."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "PageRank: Google's eigenvector",
                 "content": "Imagine a surfer clicking random links forever. The fraction of time they spend on each page is the stationary distribution of a huge Markov chain, i.e. an eigenvector for eigenvalue 1 of the link matrix. To make sure that eigenvector is unique and power iteration converges, the surfer occasionally (15% of the time) jumps to a random page. That vector, computed by power iteration over billions of pages, was PageRank: the original ranking signal behind Google search. You'll build a tiny version in the Apply stage.",
                 "data": {"level": "optional"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**PCA** (B5) finds the directions of greatest variance as the top eigenvectors of the covariance matrix, and the eigenvalues say how much variance each direction carries. **Recurrent networks** multiply by the same weight matrix at every time step, so its **[[spectral radius]]** decides whether signals and gradients explode ($> 1$) or vanish ($< 1$): $1.5^{50}$ is over half a billion. The **Hessian**'s eigenvalues (A4.8) describe the curvature of a loss surface: all positive at a minimum, mixed signs at a saddle point. **Spectral clustering** groups data using eigenvectors of a similarity graph, and **reinforcement learning** studies the stationary distributions of Markov chains."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "$A\\mathbf{x} = \\lambda\\mathbf{x}$ with $\\mathbf{x} \\neq \\mathbf{0}$: eigenvectors are directions $A$ only stretches; eigenvalues are the stretch factors.",
                     "Eigenvalues are the roots of $\\det(A - \\lambda I)$; eigenvectors span the null space of $A - \\lambda I$ (the eigenspace).",
                     "$\\det A = \\prod\\lambda_i$, $\\operatorname{tr}A = \\sum\\lambda_i$; $A$ singular ⟺ 0 is an eigenvalue.",
                     "Triangular: eigenvalues on the diagonal. Rotations: complex. Shears: too few eigenvectors (defective).",
                     "$A^k\\mathbf{x} = \\lambda^k\\mathbf{x}$, so repeated multiplication is dominated by the largest $|\\lambda|$: power iteration, Markov chains, PageRank.",
                     "Row reduction changes eigenvalues; `np.linalg.eig` returns eigenvectors as columns."],
                     "formulas": ["A\\mathbf{x} = \\lambda\\mathbf{x}",
                                  "\\det(A - \\lambda I) = 0",
                                  "\\lambda^2 - \\operatorname{tr}(A)\\,\\lambda + \\det(A) = 0"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-we-tri", "type": "worked-example", "title": "A 3 × 3 triangular matrix",
                 "data": [
                     {"label": "Matrix", "content": "$T = \\begin{bmatrix} 2 & 1 & 0 \\\\ 0 & 3 & 4 \\\\ 0 & 0 & 5 \\end{bmatrix}$."},
                     {"label": "Eigenvalues", "content": "$\\det(T - \\lambda I) = (2 - \\lambda)(3 - \\lambda)(5 - \\lambda)$ (a triangular determinant is the product of the diagonal), so $\\lambda = 2, 3, 5$."},
                     {"label": "Eigenvector for λ = 2", "content": "$T - 2I = \\begin{bmatrix} 0 & 1 & 0 \\\\ 0 & 1 & 4 \\\\ 0 & 0 & 3 \\end{bmatrix}$ forces $x_3 = 0$, $x_2 = 0$, with $x_1$ free: $\\mathbf{x} = (1, 0, 0)$."},
                     {"label": "Check with det and trace", "content": "$2 \\cdot 3 \\cdot 5 = 30 = \\det T$ and $2 + 3 + 5 = 10 = \\operatorname{tr}T$ ✓"}],
                 "meta": {"insight": "Triangular matrices give their eigenvalues for free: one reason so many algorithms try to reach triangular form (by similarity, not row operations)."}},
                {"id": "r-code-eig", "type": "runnable-code", "title": "Eigen-pairs in NumPy (mind the columns)",
                 "data": {"code": CODE_EIG, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_EIG}},
                {"id": "r-trace", "type": "code-trace", "title": "Power iteration by hand",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 3, "variable": "v", "answer": "[5, 4]"}]}},
                {"id": "r-code-markov", "type": "runnable-code", "title": "Meena's customers settle down",
                 "data": {"code": CODE_MARKOV, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_MARKOV}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["Goal: eigenvalues of $A = \\begin{bmatrix} 4 & 1 \\\\ 2 & 3 \\end{bmatrix}$.",
                                    "Row-reduce: $R_2 \\leftarrow R_2 - \\tfrac12 R_1$ gives $\\begin{bmatrix} 4 & 1 \\\\ 0 & 2.5 \\end{bmatrix}$.",
                                    "This is triangular, so its eigenvalues are the diagonal: 4 and 2.5.",
                                    "Row operations don't change eigenvalues, so $A$ has eigenvalues 4 and 2.5."],
                          "errorLine": 3,
                          "explanation": "Row operations **do** change eigenvalues (they're not similarity transformations). Quick check: $4 \\cdot 2.5 = 10 = \\det A$ happens to work, but $4 + 2.5 = 6.5 \\neq 7 = \\operatorname{tr}A$. The true eigenvalues are 5 and 2."}},
                {"id": "r-matching", "type": "matching", "title": "Match the matrix to its eigenvalues",
                 "data": {"left": ["$\\begin{bmatrix} 4 & 1 \\\\ 2 & 3 \\end{bmatrix}$", "$\\begin{bmatrix} 1 & 0 \\\\ 0 & 0 \\end{bmatrix}$ (projection)", "$\\begin{bmatrix} 1 & 0 \\\\ 0 & -1 \\end{bmatrix}$ (reflection)", "$\\begin{bmatrix} 0 & -1 \\\\ 1 & 0 \\end{bmatrix}$ (rotation)", "$\\begin{bmatrix} 0.9 & 0.2 \\\\ 0.1 & 0.8 \\end{bmatrix}$ (Markov)"],
                          "right": ["5 and 2", "1 and 0", "1 and −1", "$\\pm i$ (no real eigenvalues)", "1 and 0.7"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Check each with trace (sum) and determinant (product)."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Eigenvector", "back": "Nonzero $\\mathbf{x}$ with $A\\mathbf{x} = \\lambda\\mathbf{x}$: its direction is unchanged."},
                     {"front": "How to find eigenvalues", "back": "Solve $\\det(A - \\lambda I) = 0$."},
                     {"front": "How to find eigenvectors", "back": "Null space of $A - \\lambda I$."},
                     {"front": "2 × 2 characteristic polynomial", "back": "$\\lambda^2 - \\operatorname{tr}(A)\\lambda + \\det(A)$."},
                     {"front": "Eigenvalues of $A^k$", "back": "$\\lambda^k$, same eigenvectors."},
                     {"front": "0 is an eigenvalue ⟺", "back": "$A$ is singular."},
                     {"front": "Power iteration converges to…", "back": "The eigenvector of the largest $|\\lambda|$, at rate $|\\lambda_2/\\lambda_1|$."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain why Meena's customer split settles at the eigenvector for eigenvalue 1.",
                          "minChars": 80,
                          "modelAnswer": "Write the starting split as a combination of the two eigenvectors. Each week multiplies the first component by its eigenvalue 1 (unchanged) and the second by 0.7, so after $k$ weeks the second has shrunk by $0.7^k$ and vanishes. What remains is the eigenvector for eigenvalue 1, which $M$ leaves unchanged: the stationary split.",
                          "rubric": ["Writes the start as a combination of eigenvectors", "Explains that each component is multiplied by its eigenvalue every week ($\\lambda^k$)", "Concludes the λ = 1 part survives while the |λ| < 1 part fades"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Find the eigenvalues of $\\begin{bmatrix} 2 & 3 \\\\ 3 & 2 \\end{bmatrix}$ and one eigenvector for each.",
                 "solution": "$\\lambda^2 - 4\\lambda - 5 = (\\lambda - 5)(\\lambda + 1)$. For 5: $(1, 1)$. For $-1$: $(1, -1)$. Symmetric matrix, so the eigenvectors are orthogonal."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "Why is 0 an eigenvalue of every projection onto a line in $\\mathbb{R}^2$?",
                 "solution": "Any vector perpendicular to the line projects to $\\mathbf{0} = 0 \\cdot \\mathbf{x}$. Equivalently, a projection onto a line has rank 1, so it's singular, and singular ⟺ 0 is an eigenvalue."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "A recurrent network multiplies its hidden state by $W$ at every step, and $W$ has an eigenvalue $0.5$ with eigenvector $\\mathbf{x}$. What happens to the $\\mathbf{x}$-component after 20 steps?",
                 "solution": "It's multiplied by $0.5^{20} \\approx 10^{-6}$: it vanishes. Information along that direction is forgotten (the vanishing-gradient problem, seen through eigenvalues)."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "What is the **largest** eigenvalue of $\\begin{bmatrix} 2 & 3 \\\\ 3 & 2 \\end{bmatrix}$?",
                     "answer": "5", "hint": "$\\lambda^2 - 4\\lambda - 5 = 0$."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "$(1, 2)$ is an eigenvector of $\\begin{bmatrix} 1 & 1 \\\\ 4 & 1 \\end{bmatrix}$. What is its eigenvalue?",
                     "answer": "3", "hint": "Compute $A(1, 2)$ and compare with $(1, 2)$."},
                    {"id": "pm-3", "type": "math-matrix",
                     "question": "Find the eigenvector of $\\begin{bmatrix} 4 & 1 \\\\ 2 & 3 \\end{bmatrix}$ for $\\lambda = 2$, scaled so its first entry is 1. Enter it as a column.",
                     "rows": 2, "cols": 1, "answer": [[1], [-2]],
                     "hint": "Null space of $A - 2I = \\begin{bmatrix} 2 & 1 \\\\ 2 & 1 \\end{bmatrix}$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "A $2 \\times 2$ matrix has eigenvalues 2 and 5. What is its determinant?",
                     "answer": "10", "hint": "Product of the eigenvalues."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "$A\\mathbf{x} = 3\\mathbf{x}$. What is the eigenvalue of $A^2 + I$ for the same $\\mathbf{x}$?",
                     "answer": "10", "hint": "$(A^2 + I)\\mathbf{x} = 9\\mathbf{x} + \\mathbf{x}$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `eigenvalue_of(A, v)`: if `v` is an eigenvector of `A`, return its eigenvalue (as a float); otherwise return `None`. A zero vector is never an eigenvector.",
                     "initialCode": "import numpy as np\n\ndef eigenvalue_of(A, v, tol=1e-9):\n    # TODO: compute w = A v; v must be nonzero and w must be a multiple of v\n    pass\n\nprint(eigenvalue_of([[4, 1], [2, 3]], [1, 1]), eigenvalue_of([[4, 1], [2, 3]], [1, 0]))",
                     "solution": "import numpy as np\n\ndef eigenvalue_of(A, v, tol=1e-9):\n    A, v = np.asarray(A, dtype=float), np.asarray(v, dtype=float)\n    if np.linalg.norm(v) < tol:\n        return None\n    w = A @ v\n    lam = (v @ w) / (v @ v)\n    return float(lam) if np.allclose(w, lam * v, atol=tol) else None\n\nprint(eigenvalue_of([[4, 1], [2, 3]], [1, 1]), eigenvalue_of([[4, 1], [2, 3]], [1, 0]))",
                     "expected": "5.0 None",
                     "tests": "import numpy as np\nassert eigenvalue_of([[4, 1], [2, 3]], [1, 1]) == 5\nassert eigenvalue_of([[4, 1], [2, 3]], [1, -2]) == 2\nassert eigenvalue_of([[4, 1], [2, 3]], [1, 0]) is None\nassert eigenvalue_of([[4, 1], [2, 3]], [0, 0]) is None, 'the zero vector is never an eigenvector'\nassert eigenvalue_of([[1, 0], [0, 0]], [0, 3]) == 0, 'eigenvalue 0 is allowed'\nassert eigenvalue_of([[1, 0], [0, -1]], [0, 2]) == -1",
                     "hints": ["Best guess for $\\lambda$: $\\mathbf{v} \\cdot A\\mathbf{v} / \\mathbf{v} \\cdot \\mathbf{v}$.", "Then check `np.allclose(A @ v, lam * v)`."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `eig2(A)`: the eigenvalues of a $2 \\times 2$ matrix from the characteristic polynomial $\\lambda^2 - t\\lambda + d$ (with $t$ = trace, $d$ = det), largest first. Raise `ValueError` if they are complex.",
                     "initialCode": "import numpy as np\n\ndef eig2(A):\n    # TODO: quadratic formula with t = trace, d = det\n    pass\n\nprint(eig2([[4, 1], [2, 3]]))",
                     "solution": "import numpy as np\n\ndef eig2(A):\n    (a, b), (c, d_) = A\n    t, d = a + d_, a * d_ - b * c\n    disc = t * t - 4 * d\n    if disc < 0:\n        raise ValueError('complex eigenvalues')\n    r = disc ** 0.5\n    return ((t + r) / 2, (t - r) / 2)\n\nprint(eig2([[4, 1], [2, 3]]))",
                     "expected": "(5.0, 2.0)",
                     "tests": "import numpy as np\nassert np.allclose(eig2([[4, 1], [2, 3]]), (5, 2))\nassert np.allclose(eig2([[2, 3], [3, 2]]), (5, -1))\nassert np.allclose(eig2([[1, 1], [0, 1]]), (1, 1)), 'a repeated eigenvalue'\nassert np.allclose(eig2([[0.9, 0.2], [0.1, 0.8]]), (1.0, 0.7))\ntry:\n    eig2([[0, -1], [1, 0]])\n    raise AssertionError('a rotation has complex eigenvalues: raise ValueError')\nexcept ValueError:\n    pass",
                     "hints": ["$t = a + d$, $\\det = ad - bc$.", "$\\lambda = (t \\pm \\sqrt{t^2 - 4\\det})/2$; negative discriminant means complex."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Why must an eigenvector be nonzero?",
                     "options": ["Because $A\\mathbf{0} = \\lambda\\mathbf{0}$ for every $\\lambda$, so it would tell us nothing", "Because zero has no length", "Because eigenvalues must be positive", "It doesn't have to be"], "correctAnswer": 0,
                     "explanation": "Allowing $\\mathbf{0}$ would make every number an eigenvalue of every matrix."},
                    {"id": "pcon-2", "question": "What does power iteration converge to (for a typical start)?",
                     "options": ["The smallest eigenvalue's eigenvector", "The eigenvector of the eigenvalue with the largest absolute value", "The zero vector", "A random vector"], "correctAnswer": 1,
                     "explanation": "Each multiplication scales component $i$ by $\\lambda_i$, so the largest $|\\lambda|$ dominates."},
                    {"id": "pcon-3", "question": "A matrix has eigenvalues $3$ and $0$. Which is true?",
                     "options": ["It is invertible", "It is singular, with determinant 0", "Its trace is 0", "It is a rotation"], "correctAnswer": 1,
                     "explanation": "$\\det = 3 \\cdot 0 = 0$; a crushed direction means no inverse."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which matrices have 0 as an eigenvalue? (Select all.)",
             "options": ["$\\begin{bmatrix} 1 & 2 \\\\ 2 & 4 \\end{bmatrix}$", "$\\begin{bmatrix} 1 & 0 \\\\ 0 & 0 \\end{bmatrix}$", "$\\begin{bmatrix} 0 & -1 \\\\ 1 & 0 \\end{bmatrix}$", "$\\begin{bmatrix} 1 & 0 \\\\ 0 & 1 \\end{bmatrix}$", "$\\begin{bmatrix} 0 & 1 \\\\ 0 & 0 \\end{bmatrix}$"],
             "correctAnswer": [0, 1, 4],
             "explanation": "0 is an eigenvalue exactly for singular matrices: determinants $0, 0, 1, 1, 0$."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "What is the largest eigenvalue of $\\begin{bmatrix} 4 & 1 \\\\ 2 & 3 \\end{bmatrix}$?",
             "correctAnswer": "5",
             "explanation": "$\\lambda^2 - 7\\lambda + 10 = (\\lambda - 5)(\\lambda - 2)$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "Row-reducing a matrix to echelon form keeps its eigenvalues.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: $\\begin{bmatrix} 4 & 1 \\\\ 2 & 3 \\end{bmatrix}$ (5, 2) reduces to $\\begin{bmatrix} 4 & 1 \\\\ 0 & 2.5 \\end{bmatrix}$ (4, 2.5)."},
            {"id": "q4", "type": "matrix", "dimension": "Numerical", "rows": 2, "cols": 1,
             "question": "For Meena's chain $M = \\begin{bmatrix} 0.9 & 0.2 \\\\ 0.1 & 0.8 \\end{bmatrix}$, give an eigenvector for $\\lambda = 1$ scaled so its **second** entry is 1.",
             "correctAnswer": [[2], [1]],
             "explanation": "$(M - I)\\mathbf{x} = \\mathbf{0}$: $-0.1x_1 + 0.2x_2 = 0$, so $x_1 = 2x_2$."},
            {"id": "q5", "type": "mcq", "dimension": "Theory",
             "question": "What are the eigenvalues of a 2D rotation by 90°?",
             "options": ["1 and 1", "1 and −1", "$i$ and $-i$: no real eigenvalues", "0 and 1"], "correctAnswer": 2,
             "explanation": "$\\lambda^2 + 1 = 0$. Geometrically, a 90° turn leaves no direction on its own line."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "A $2 \\times 2$ matrix has trace 6 and determinant 8. What is its larger eigenvalue?",
             "correctAnswer": "4",
             "explanation": "$\\lambda^2 - 6\\lambda + 8 = (\\lambda - 4)(\\lambda - 2)$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This check fails even though NumPy's eigenvalues are right. What's the bug?",
             "code": "import numpy as np\nA = np.array([[4.0, 1.0], [2.0, 3.0]])\nvals, vecs = np.linalg.eig(A)\nv = vecs[0]                       # eigenvector for vals[0]?\nprint(np.allclose(A @ v, vals[0] * v))   # False",
             "options": ["Eigenvectors are the columns: use `vecs[:, 0]`", "`np.linalg.eig` is inaccurate; use `eigvalsh`", "The eigenvalues must be sorted first", "Use `A * v` instead of `A @ v`"], "correctAnswer": 0,
             "explanation": "`vecs[0]` is the first **row**. The eigenvector paired with `vals[0]` is `vecs[:, 0]`."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "A simple recurrent network multiplies its hidden state by $W$ at every step, and $W$'s largest eigenvalue is 1.5. What happens over a 50-step sequence?",
             "options": ["Signals along that eigenvector grow by about $1.5^{50} \\approx 6 \\times 10^8$: exploding activations/gradients", "Nothing; eigenvalues don't matter for networks", "Signals shrink to zero", "The network becomes linear"], "correctAnswer": 0,
             "explanation": "$W^{50}\\mathbf{x} = 1.5^{50}\\mathbf{x}$ along that direction. That's why RNNs use careful initialisation, gradient clipping, or gated designs (LSTM/GRU)."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for finding the eigenvalues and eigenvectors of a $2 \\times 2$ matrix by hand.",
             "items": ["For each eigenvalue, find the null space of $A - \\lambda I$", "Solve the quadratic for $\\lambda$", "Check with $\\sum\\lambda = \\operatorname{tr}A$ and $\\prod\\lambda = \\det A$", "Write $\\det(A - \\lambda I) = \\lambda^2 - \\operatorname{tr}(A)\\lambda + \\det(A)$"],
             "correctAnswer": [3, 1, 0, 2],
             "explanation": "Polynomial, roots, null spaces, sanity check."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"Explain eigenvectors and eigenvalues intuitively, and give one place they show up in ML.\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Eigenvectors are directions the matrix doesn't turn, only stretches; the eigenvalue is the stretch factor ($A\\mathbf{x} = \\lambda\\mathbf{x}$)",
                               "How to find them (det(A − λI) = 0) or how repeated multiplication is dominated by the largest eigenvalue",
                               "An ML use: PCA (covariance eigenvectors), RNN stability (spectral radius), Hessian curvature, PageRank / Markov chains"],
             "explanation": "Intuition, mechanics, and an application."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Power iteration, from Meena's stalls to PageRank.** Eigenvectors of huge matrices are found by repeated multiplication, not by solving polynomials. Build that algorithm and use it twice.\n\n1. `power_iteration(A)`: start from a unit vector of ones, repeat $\\mathbf{v} \\leftarrow A\\mathbf{v} / \\lVert A\\mathbf{v}\\rVert$ until it stops changing; return the eigenvalue $\\mathbf{v}^\\top A\\mathbf{v}$ and $\\mathbf{v}$.\n2. `stationary_distribution(P)` for a Markov chain (columns sum to 1): the eigenvector for eigenvalue 1, scaled to sum to 1.\n3. `pagerank(links)`: build the link matrix of a tiny website, mix in random jumps (the Google matrix), and rank the pages.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Power iteration", "description": "Find the dominant eigenvalue and eigenvector by repeated multiplication.", "tests": M1_TESTS},
                {"id": "m2", "title": "Where customers settle", "description": "The stationary distribution of a Markov chain.", "tests": M2_TESTS},
                {"id": "m3", "title": "A tiny PageRank", "description": "Rank the stall website's pages with the Google matrix.", "tests": M3_TESTS},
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
