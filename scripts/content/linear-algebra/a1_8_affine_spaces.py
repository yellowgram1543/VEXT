"""
Generates A1.8 "Affine Spaces" (MML ch. 2.8, written in our own words).

Run from the repo root:
    python3 scripts/content/linear-algebra/a1_8_affine_spaces.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "linear-algebra", "chapters", "08-affine-spaces.json")

PURPLE, DARK, ORANGE = "#7B287D", "#330C2F", "#E07A5F"


def run(code):
    """Run a runnable-code block here so expectedOutput is exactly what it prints."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
# Tea blend: a + b + c = 10, 200a + 400b + 250c = 2700
TEA_A = np.array([[1, 1, 1], [200, 400, 250]], dtype=float)
TEA_B = np.array([10, 2700], dtype=float)
XP = np.array([6.5, 3.5, 0.0])
D = np.array([-0.75, -0.25, 1.0])
assert np.allclose(TEA_A @ XP, TEA_B) and np.allclose(TEA_A @ D, 0)
assert np.allclose(XP + 2 * D, [5, 3, 2])                      # fill-step
assert np.allclose(XP + 8 * D, [0.5, 1.5, 8])
assert np.isclose(6.5 / 0.75, 26 / 3)                           # a >= 0 until c = 8.67

# x + 2y = 4: particular (4, 0), direction (-2, 1)
assert 4 + 2 * 0 == 4 and -2 + 2 * 1 == 0

# Plane through e1, e2, e3 is x + y + z = 1
P1, P2, P3 = np.eye(3)
for p in (P1, P2, P3, P1 + 0.3 * (P2 - P1) + 0.5 * (P3 - P1)):
    assert np.isclose(p.sum(), 1)

# Hyperplane x + 2y - z = 3
for v in ([-2, 1, 0], [1, 0, 1]):
    assert np.dot([1, 2, -1], v) == 0
assert np.dot([1, 2, -1], [3, 0, 0]) == 3

# Composition on R: phi2(phi1(x)) with phi1 = 2x + 1, phi2 = 3x - 4 gives 6x - 1
assert 3 * (2 * 0 + 1) - 4 == -1 and 3 * (2 * 1 + 1) - 4 == 5

# Practice / quiz numbers
R90 = np.array([[0, -1], [1, 0]])
assert np.allclose(2 * np.array([1, 0]) + np.array([0, 1]), [2, 1])           # pm-4 translation
H_q6 = np.array([[0, -1, 2], [1, 0, 1], [0, 0, 1]])
assert np.allclose(H_q6 @ [1, 0, 1], [2, 2, 1])
assert np.allclose(np.array([[1, 1, 1], [0, 1, -1]]) @ [4, 1, 1], [6, 0])      # q4

# Code trace
TRACE_CODE = """x = (1, 2)
Ax0 = 2*x[0] + 0*x[1]
Ax1 = 0*x[0] + 1*x[1]
b = (3, -1)
y0 = Ax0 + b[0]
y1 = Ax1 + b[1]"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": {k: (list(v) if isinstance(v, tuple) else v) for k, v in ns.items()}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[4]["vars"]["y0"] == 5 and TRACE[5]["vars"]["y1"] == 1
TRACE[1]["note"] = "The linear part: A = [[2, 0], [0, 1]] stretches x by 2."
TRACE[4]["note"] = "Then the shift: add b. An affine map is 'linear, then translate'."

CODE_TEA = """import numpy as np

# Meena's tea blend: a kg Assam, b kg Darjeeling, c kg Nilgiri
A = np.array([[1, 1, 1],          # total weight = 10 kg
              [200, 400, 250]])   # total cost = Rs 2700
rhs = np.array([10, 2700])

x_p = np.array([6.5, 3.5, 0.0])     # one particular blend
d = np.array([-0.75, -0.25, 1.0])   # spans the null space of A

print('A @ x_p =', (A @ x_p).tolist())
print('A @ d   =', (A @ d).tolist())
for t in [0, 2, 4, 8]:
    x = x_p + t * d
    print(f't={t}: blend={x.tolist()}  A@x={(A @ x).tolist()}')"""

CODE_HOMO = """import numpy as np

def homogeneous(A, b):
    # 3 x 3 matrix [[A, b], [0, 0, 1]] that does x -> A x + b
    H = np.eye(3)
    H[:2, :2] = A
    H[:2, 2] = b
    return H

R = np.array([[0, -1], [1, 0]])       # rotate 90 degrees
H = homogeneous(R, [2, 1])            # ...then shift by (2, 1)
p = np.array([1, 0, 1])               # the point (1, 0), with a 1 appended

print(H.astype(int).tolist())
print('rotate then shift (1, 0):', (H @ p)[:2].astype(int).tolist())
T = homogeneous(np.eye(2), [3, 0])
print('then shift by (3, 0):     ', (T @ H @ p)[:2].astype(int).tolist())
print('one matrix for both maps:', (T @ H).astype(int).tolist())"""

OUT_TEA, OUT_HOMO = run(CODE_TEA), run(CODE_HOMO)
assert "t=8: blend=[0.5, 1.5, 8.0]  A@x=[10.0, 2700.0]" in OUT_TEA
assert "rotate then shift (1, 0): [2, 2]" in OUT_HOMO

# ---------------------------------------------------------------------------
# Apply starter (rref is given: the learner wrote it in A1.3)
# ---------------------------------------------------------------------------
RREF_HELPER = '''def rref(M, tol=1e-10):
    """Given (you wrote this in chapter 3). Returns (R, pivot_columns)."""
    R = np.array(M, dtype=float)
    rows, cols = R.shape
    pivots, r = [], 0
    for c in range(cols):
        if r == rows:
            break
        p = r + np.argmax(np.abs(R[r:, c]))
        if abs(R[p, c]) < tol:
            continue
        R[[r, p]] = R[[p, r]]
        R[r] = R[r] / R[r, c]
        for i in range(rows):
            if i != r:
                R[i] = R[i] - R[i, c] * R[r]
        pivots.append(c)
        r += 1
    R[np.abs(R) < tol] = 0.0
    return R, pivots
'''

APPLY_STARTER = "import numpy as np\n\n" + RREF_HELPER + '''

def particular_solution(A, b):
    # TODO: row-reduce [A | b]. If a row reads [0 ... 0 | nonzero], return None.
    # Otherwise set every free variable to 0 and read the pivot variables off R.
    pass

def null_space_basis(A):
    # TODO: one vector per free variable: set that free variable to 1, the others to 0,
    # and solve for the pivot variables. Return a list of 1-D arrays (empty if none).
    pass

def solve(A, b):
    # TODO: return (x_p, basis) describing x_p + span(basis), or None if inconsistent
    pass

def in_solution_set(x_p, basis, point, tol=1e-9):
    # TODO: is point - x_p a combination of the basis vectors?
    pass

def feasible_interval(x_p, d):
    # TODO: all t with x_p + t*d >= 0 in every entry; return (t_min, t_max)
    # (use -np.inf / np.inf when a side is unbounded)
    pass

TEA_A = np.array([[1, 1, 1], [200, 400, 250]])
TEA_b = np.array([10, 2700])
print(solve(TEA_A, TEA_b))
'''

M1_TESTS = """import numpy as np
A = np.array([[1, 1, 1], [200, 400, 250]]); b = np.array([10, 2700])
x = particular_solution(A, b)
assert x is not None, 'the tea system is consistent'
assert np.allclose(A @ x, b), 'a particular solution must satisfy A x = b'
assert particular_solution(np.array([[1, 1], [2, 2]]), np.array([1, 3])) is None, 'x + y = 1 and 2x + 2y = 3 contradict each other'
assert np.allclose(particular_solution(np.array([[2, 1], [1, 3]]), np.array([5, 10])), [1, 3]), 'unique solution'
B = np.array([[1, 2, 0, 1], [0, 0, 1, 2], [1, 2, 1, 3]]); c = np.array([4, 5, 9])
assert np.allclose(B @ particular_solution(B, c), c)"""

M2_TESTS = """import numpy as np
A = np.array([[1, 1, 1], [200, 400, 250]])
N = null_space_basis(A)
assert len(N) == 1, 'tea system: 3 unknowns, rank 2, so one free variable'
assert np.allclose(A @ N[0], 0) and np.linalg.norm(N[0]) > 0
assert len(null_space_basis(np.eye(3))) == 0, 'an invertible matrix has only the zero vector in its null space'
B = np.array([[1, 2, 0, 1, 1], [0, 0, 1, 2, 1], [1, 2, 1, 3, 2]])
NB = null_space_basis(B)
assert len(NB) == 5 - np.linalg.matrix_rank(B), 'one vector per free variable (rank-nullity)'
assert all(np.allclose(B @ v, 0) for v in NB)
assert np.linalg.matrix_rank(np.column_stack(NB)) == len(NB), 'basis vectors must be independent'"""

M3_TESTS = """import numpy as np
A = np.array([[1, 1, 1], [200, 400, 250]]); b = np.array([10, 2700])
res = solve(A, b)
assert res is not None
x_p, basis = res
assert np.allclose(A @ x_p, b) and len(basis) == 1
assert solve(np.array([[1, 1], [2, 2]]), np.array([1, 3])) is None
assert in_solution_set(x_p, basis, np.array([5.0, 3.0, 2.0])), '(5, 3, 2) weighs 10 kg and costs 2700'
assert not in_solution_set(x_p, basis, np.array([5.0, 3.0, 3.0])), '(5, 3, 3) weighs 11 kg'
lo, hi = feasible_interval(np.array([6.5, 3.5, 0.0]), np.array([-0.75, -0.25, 1.0]))
assert np.isclose(lo, 0) and np.isclose(hi, 26 / 3), 'Nilgiri >= 0 gives t >= 0; Assam >= 0 gives t <= 6.5 / 0.75'
lo, hi = feasible_interval(np.array([1.0, 2.0]), np.array([1.0, 0.0]))
assert np.isclose(lo, -1) and hi == np.inf"""

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "la-affine-spaces",
    "slug": "08-affine-spaces",
    "title": "Affine Spaces",
    "glossary": [
        {"term": "affine subspace", "definition": "A set $L = \\mathbf{x}_0 + U = \\{\\mathbf{x}_0 + \\mathbf{u} : \\mathbf{u} \\in U\\}$: a vector subspace $U$ shifted by a point $\\mathbf{x}_0$. Lines and planes that need not pass through the origin."},
        {"term": "support point", "definition": "The point $\\mathbf{x}_0$ in $L = \\mathbf{x}_0 + U$. Any point of $L$ can serve as support point.", "latex": "\\mathbf{x}_0"},
        {"term": "direction space", "definition": "The vector subspace $U$ in $L = \\mathbf{x}_0 + U$: the directions you can move in while staying in $L$. Unlike the support point, it is unique."},
        {"term": "hyperplane", "definition": "An affine subspace of $\\mathbb{R}^n$ of dimension $n - 1$, e.g. the set of all $\\mathbf{x}$ with $\\mathbf{w}^\\top\\mathbf{x} = b$ for a nonzero $\\mathbf{w}$."},
        {"term": "particular solution", "definition": "Any one solution $\\mathbf{x}_p$ of $A\\mathbf{x} = \\mathbf{b}$. All solutions are $\\mathbf{x}_p$ plus the null space of $A$.", "latex": "\\mathbf{x}_p"},
        {"term": "affine mapping", "definition": "A map $\\phi(\\mathbf{x}) = A\\mathbf{x} + \\mathbf{b}$: a linear map followed by a translation. Linear only when $\\mathbf{b} = \\mathbf{0}$.", "latex": "\\phi"},
        {"term": "affine combination", "definition": "A weighted sum $\\lambda_1\\mathbf{p}_1 + \\dots + \\lambda_k\\mathbf{p}_k$ whose weights add up to 1, such as a midpoint or a centroid. Affine subspaces and affine maps respect them."},
        {"term": "homogeneous coordinates", "definition": "Writing a point $\\mathbf{x}$ as $(\\mathbf{x}, 1)$, so that an affine map becomes one bigger matrix $\\begin{bmatrix} A & \\mathbf{b} \\\\ \\mathbf{0}^\\top & 1 \\end{bmatrix}$."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Meena's Ten-Kilo Tea Blend",
                 "content": "A café orders **10 kg** of tea from Meena's stall for exactly **₹2700**. She has Assam (₹200/kg), Darjeeling (₹400/kg) and Nilgiri (₹250/kg). How much of each?\n\nThat's two equations in three unknowns, so there isn't one answer, there's a whole **line** of them: 6.5 kg Assam with 3.5 kg Darjeeling works, and so does 5 + 3 + 2. But the line doesn't pass through $(0, 0, 0)$: zero tea doesn't weigh 10 kg. So it's not a subspace. It's a subspace **shifted away from the origin**, and that's what this chapter is about."},
                {"id": "u-intro", "type": "text",
                 "content": "Chapter 4 insisted that subspaces pass through $\\mathbf{0}$. But most lines and planes you meet in practice don't: $y = 2x + 1$, a price list with a fixed fee, a classifier's decision boundary, the solutions of $A\\mathbf{x} = \\mathbf{b}$ when $\\mathbf{b} \\neq \\mathbf{0}$. They all have the same structure: **one point, plus a subspace of directions**."},
                {"id": "u-def", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Affine subspace)",
                          "body": "Let $U$ be a subspace of a vector space $V$ and $\\mathbf{x}_0 \\in V$. The set\n\n$$L = \\mathbf{x}_0 + U = \\{\\mathbf{x}_0 + \\mathbf{u} : \\mathbf{u} \\in U\\}$$\n\nis an **[[affine subspace]]** (or linear manifold) of $V$. $\\mathbf{x}_0$ is a **[[support point]]**, $U$ is the **[[direction space]]**, and $\\dim L = \\dim U$.\n\nIn $\\mathbb{R}^n$: dimension 0 is a single point, 1 a **line**, 2 a **plane**, and $n - 1$ a **[[hyperplane]]**."}},
                {"id": "u-viz-shift", "type": "visualizer", "title": "y = 2x + 1 (solid) is y = 2x (dashed) shifted by x0 = (0, 1). Dots: x0 + u = (1, 3) and x0 + 2u = (2, 5)",
                 "data": {"lens": "geometry", "visualizerData": {
                     "range": {"x": [-2, 4], "y": [-2, 7]},
                     "lines": [{"m": 2, "c": 0, "color": PURPLE, "dashed": True}, {"m": 2, "c": 1, "color": ORANGE}],
                     "vectors": [{"x": 0, "y": 1, "label": "x0", "color": ORANGE, "width": 3},
                                 {"x": 1, "y": 2, "label": "u", "color": PURPLE, "width": 3}],
                     "points": [{"x": 0, "y": 0, "label": "0", "color": DARK, "radius": 4},
                                {"x": 1, "y": 3, "color": DARK, "radius": 5},
                                {"x": 2, "y": 5, "label": "x0 + 2u", "color": DARK, "radius": 5}]}}},
                {"id": "u-keyidea", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Two facts about x0 + U",
                          "body": "1. **It's a vector subspace only if it contains $\\mathbf{0}$**, i.e. only if $\\mathbf{x}_0 \\in U$ (then $\\mathbf{x}_0 + U = U$). Otherwise sums leave the set: on $y = 2x + 1$, $(0, 1) + (1, 3) = (1, 4)$ is off the line.\n2. **The support point isn't unique, the direction space is.** Any point of $L$ works as $\\mathbf{x}_0$; but $U$ is always the set of differences $\\mathbf{p} - \\mathbf{q}$ of points in $L$."}},
                {"id": "u-qc-which", "type": "quick-check",
                 "data": {"question": "Which sets in $\\mathbb{R}^2$ are affine subspaces but **not** vector subspaces? Select all that apply.",
                          "format": "multi",
                          "options": ["$\\{(x, y) : x + y = 1\\}$", "$\\{(x, y) : y = 3x\\}$", "$\\{(x, y) : x^2 + y^2 = 1\\}$", "$\\{(2, 5)\\}$, a single point", "$\\{(x, y) : x \\geq 0\\}$"],
                          "answer": [0, 3],
                          "explanation": "$x + y = 1$ is a line missing the origin. A single point is $\\mathbf{x}_0 + \\{\\mathbf{0}\\}$, an affine subspace of dimension 0. $y = 3x$ is affine too, but it **is** a vector subspace. The circle and the half-plane aren't flat, so they're neither."}},
                {"id": "u-param", "type": "text",
                 "content": "**Parametric form.** Pick a basis $\\mathbf{d}_1, \\dots, \\mathbf{d}_k$ of the direction space. Then every point of $L$ is\n\n$$\\mathbf{x} = \\mathbf{x}_0 + \\lambda_1\\mathbf{d}_1 + \\dots + \\lambda_k\\mathbf{d}_k, \\qquad \\lambda_i \\in \\mathbb{R}.$$\n\nA line is $\\mathbf{x}_0 + \\lambda\\mathbf{d}$; a plane is $\\mathbf{x}_0 + \\lambda_1\\mathbf{d}_1 + \\lambda_2\\mathbf{d}_2$. The parameters $\\lambda_i$ are coordinates **inside** $L$, just as in chapter 6."},
                {"id": "u-we-plane", "type": "worked-example", "title": "The plane through three points",
                 "data": [
                     {"label": "The points", "content": "$\\mathbf{p}_1 = (1, 0, 0)$, $\\mathbf{p}_2 = (0, 1, 0)$, $\\mathbf{p}_3 = (0, 0, 1)$."},
                     {"label": "Support point", "content": "Take $\\mathbf{x}_0 = \\mathbf{p}_1$."},
                     {"label": "Directions = differences", "content": "$\\mathbf{d}_1 = \\mathbf{p}_2 - \\mathbf{p}_1 = (-1, 1, 0)$ and $\\mathbf{d}_2 = \\mathbf{p}_3 - \\mathbf{p}_1 = (-1, 0, 1)$. They're independent, so the plane is 2-dimensional."},
                     {"label": "Plane", "content": "$\\mathbf{x} = (1, 0, 0) + \\lambda_1(-1, 1, 0) + \\lambda_2(-1, 0, 1)$. Add up the coordinates: $x + y + z = 1 - \\lambda_1 - \\lambda_2 + \\lambda_1 + \\lambda_2 = 1$. So it's the plane $x + y + z = 1$, which misses the origin."}],
                 "meta": {"insight": "Directions come from differences of points, never from the points themselves."}},
                {"id": "u-thm", "type": "callout",
                 "data": {"variant": "theorem", "label": "Theorem (Solutions of Ax = b)",
                          "body": "If $A\\mathbf{x} = \\mathbf{b}$ has a solution $\\mathbf{x}_p$, then its **full** solution set is\n\n$$\\{\\mathbf{x} : A\\mathbf{x} = \\mathbf{b}\\} = \\mathbf{x}_p + \\ker A,$$\n\nan affine subspace with support point $\\mathbf{x}_p$ (a **[[particular solution]]**) and direction space the null space of $A$. Its dimension is $n - \\operatorname{rk}(A)$.",
                          "proof": "If $A\\mathbf{u} = \\mathbf{0}$, then $A(\\mathbf{x}_p + \\mathbf{u}) = \\mathbf{b} + \\mathbf{0} = \\mathbf{b}$, so every $\\mathbf{x}_p + \\mathbf{u}$ is a solution. Conversely, if $A\\mathbf{x} = \\mathbf{b}$, then $A(\\mathbf{x} - \\mathbf{x}_p) = \\mathbf{b} - \\mathbf{b} = \\mathbf{0}$, so $\\mathbf{x} - \\mathbf{x}_p \\in \\ker A$ and $\\mathbf{x} = \\mathbf{x}_p + (\\mathbf{x} - \\mathbf{x}_p)$."}},
                {"id": "u-link", "type": "text",
                 "content": "This is the \"particular + general\" recipe from chapter 3, now with a picture. Row reduction hands you both pieces: set the free variables to 0 to get $\\mathbf{x}_p$, then set each free variable to 1 in $A\\mathbf{x} = \\mathbf{0}$ to get a basis of $\\ker A$. **Whether** a solution exists is decided by the column space; **what the solutions look like** is decided by the null space."},
                {"id": "u-viz-ax-b", "type": "visualizer", "title": "x + 2y = 4 (solid) is x + 2y = 0 (dashed), shifted to pass through x_p = (4, 0)",
                 "data": {"lens": "geometry", "visualizerData": {
                     "range": {"x": [-3, 5], "y": [-2, 4]},
                     "lines": [{"m": -0.5, "c": 0, "color": PURPLE, "dashed": True}, {"m": -0.5, "c": 2, "color": ORANGE}],
                     "vectors": [{"x": -2, "y": 1, "label": "d = (−2, 1)", "color": PURPLE, "width": 3}],
                     "points": [{"x": 4, "y": 0, "label": "x_p", "color": ORANGE, "radius": 5},
                                {"x": 2, "y": 1, "label": "x_p + d", "color": DARK, "radius": 4},
                                {"x": 0, "y": 2, "label": "x_p + 2d", "color": DARK, "radius": 4}]}}},
                {"id": "u-we-tea", "type": "worked-example", "title": "Solving the tea blend",
                 "data": [
                     {"label": "Set up", "content": "$a + b + c = 10$ and $200a + 400b + 250c = 2700$."},
                     {"label": "Eliminate", "content": "Subtract $200\\times$ row 1 from row 2: $200b + 50c = 700$, so $b = 3.5 - 0.25c$. Then $a = 10 - b - c = 6.5 - 0.75c$. Here $c$ is free."},
                     {"label": "Particular + null space", "content": "$c = 0$ gives $\\mathbf{x}_p = (6.5, 3.5, 0)$. The direction (from $c = 1$ in the homogeneous system) is $\\mathbf{d} = (-0.75, -0.25, 1)$."},
                     {"label": "All blends", "content": "$(a, b, c) = (6.5, 3.5, 0) + t\\,(-0.75, -0.25, 1)$: a line in $\\mathbb{R}^3$. Real tea can't be negative, so only $0 \\leq t \\leq 6.5 / 0.75 \\approx 8.67$ is usable: a segment of the line."}],
                 "meta": {"insight": "Real constraints (amounts ≥ 0) cut the affine line down to a segment. That's the starting point of linear programming."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: pick a blend on the line",
                 "data": {"steps": [
                     {"content": "Meena wants exactly $c = 2$ kg of Nilgiri. That's $t = 2$ on the line."},
                     {"content": "$(a, b, c) = (6.5, 3.5, 0) + 2\\,(-0.75, -0.25, 1)$."},
                     {"blank": True, "prompt": "How many kg of Assam? $a = 6.5 - 2 \\cdot 0.75 = \\;?$", "format": "numeric", "answer": "5"},
                     {"content": "And $b = 3.5 - 0.5 = 3$. Check: $5 + 3 + 2 = 10$ kg, and $1000 + 1200 + 500 = ₹2700$ ✓"}],
                     "explanation": "$6.5 - 1.5 = 5$ kg of Assam."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "The café changes the budget from ₹2700 to ₹3000 (still 10 kg). Keep $A$, change $\\mathbf{b}$. What happens to the line of possible blends?",
                 "data": {"options": ["It turns to point in a new direction", "It slides to a parallel line: same direction, new support point", "It becomes a plane", "It disappears"],
                          "answer": "It slides to a parallel line.",
                          "explanation": "The direction space is $\\ker A$, which depends only on $A$. Changing $\\mathbf{b}$ only changes the particular solution. Every consistent right-hand side gives a parallel copy of the same null space."}},
                {"id": "u-def-map", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Affine mapping)",
                          "body": "A map of the form\n\n$$\\phi(\\mathbf{x}) = A\\mathbf{x} + \\mathbf{b}$$\n\nis an **[[affine mapping]]**: a linear map, then a translation. It is linear only when $\\mathbf{b} = \\mathbf{0}$. Affine maps:\n\n- send affine subspaces to affine subspaces (lines to lines or points), and keep parallel lines parallel;\n- respect **[[affine combination]]s** (weights adding to 1): $\\phi(\\tfrac12\\mathbf{p} + \\tfrac12\\mathbf{q}) = \\tfrac12\\phi(\\mathbf{p}) + \\tfrac12\\phi(\\mathbf{q})$, so midpoints go to midpoints;\n- compose to affine maps: first $\\phi_1 = A_1\\mathbf{x} + \\mathbf{b}_1$, then $\\phi_2 = A_2\\mathbf{x} + \\mathbf{b}_2$, gives $A_2A_1\\mathbf{x} + (A_2\\mathbf{b}_1 + \\mathbf{b}_2)$."}},
                {"id": "u-qc-compose", "type": "quick-check",
                 "data": {"question": "On $\\mathbb{R}$: first $\\phi_1(x) = 2x + 1$, then $\\phi_2(x) = 3x - 4$. The result is $\\phi_2(\\phi_1(x)) = 6x + c$. What is $c$?",
                          "format": "numeric", "answer": "-1",
                          "explanation": "$3(2x + 1) - 4 = 6x + 3 - 4 = 6x - 1$. The shift $\\mathbf{b}_1 = 1$ gets scaled by $A_2 = 3$ before $\\mathbf{b}_2 = -4$ is added."}},
                {"id": "u-pitfall", "type": "pitfall",
                 "meta": {"misconception": "A neural-network \"linear layer\" $\\mathbf{y} = W\\mathbf{x} + \\mathbf{b}$ is a linear map.",
                          "correction": "With a bias it's **affine**: $\\mathbf{x} = \\mathbf{0}$ goes to $\\mathbf{b}$, not $\\mathbf{0}$. Libraries call it \"Linear\" loosely (PyTorch's `nn.Linear` has a bias by default). The difference matters: an affine layer can put a decision boundary anywhere, a linear one only through the origin."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "The bias trick: homogeneous coordinates",
                 "content": "Append a 1 to every point: $\\mathbf{x} \\mapsto (\\mathbf{x}, 1)$. Then the affine map $A\\mathbf{x} + \\mathbf{b}$ becomes a single **linear** map one dimension up:\n\n$$\\begin{bmatrix} A & \\mathbf{b} \\\\ \\mathbf{0}^\\top & 1 \\end{bmatrix} \\begin{bmatrix} \\mathbf{x} \\\\ 1 \\end{bmatrix} = \\begin{bmatrix} A\\mathbf{x} + \\mathbf{b} \\\\ 1 \\end{bmatrix}.$$\n\nNow composing affine maps is just multiplying matrices. That's why every 3D graphics engine stores transforms as $4 \\times 4$ matrices, and why ML texts often hide the bias by appending a constant feature 1 to $\\mathbf{x}$ and folding $\\mathbf{b}$ into $W$. These are **[[homogeneous coordinates]]**.",
                 "data": {"level": "optional"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**Decision boundaries are hyperplanes.** A linear classifier (logistic regression, a linear SVM, a perceptron) predicts one class when $\\mathbf{w}^\\top\\mathbf{x} + b > 0$ and the other when it's $< 0$. The boundary $\\{\\mathbf{x} : \\mathbf{w}^\\top\\mathbf{x} = -b\\}$ is an affine hyperplane: $\\mathbf{w}$ fixes its orientation (the direction space is everything perpendicular to $\\mathbf{w}$), and the bias $b$ slides it off the origin. Without $b$, every boundary would be forced through $\\mathbf{0}$. The same idea runs through every layer $\\sigma(W\\mathbf{x} + \\mathbf{b})$ of a neural network, and through **underdetermined** problems (more unknowns than equations, like the tea blend), where training picks one point of an affine set of perfect fits."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "An affine subspace is a subspace shifted by a point: $L = \\mathbf{x}_0 + U$. Lines, planes and hyperplanes that may miss the origin.",
                     "It's a vector subspace only if it contains $\\mathbf{0}$. The support point can be any point of $L$; the direction space is unique.",
                     "Parametric form: $\\mathbf{x}_0 + \\lambda_1\\mathbf{d}_1 + \\dots + \\lambda_k\\mathbf{d}_k$; directions come from differences of points.",
                     "Solutions of a consistent $A\\mathbf{x} = \\mathbf{b}$: $\\mathbf{x}_p + \\ker A$, of dimension $n - \\operatorname{rk}(A)$. Changing $\\mathbf{b}$ slides it parallel.",
                     "Affine maps $A\\mathbf{x} + \\mathbf{b}$: linear plus a shift; they keep lines, parallelism and midpoints.",
                     "Homogeneous coordinates turn affine maps into matrices one size up.",
                     "In ML, $W\\mathbf{x} + \\mathbf{b}$ is affine, and decision boundaries are affine hyperplanes."],
                     "formulas": ["L = \\mathbf{x}_0 + U",
                                  "\\{\\mathbf{x} : A\\mathbf{x} = \\mathbf{b}\\} = \\mathbf{x}_p + \\ker A",
                                  "\\phi(\\mathbf{x}) = A\\mathbf{x} + \\mathbf{b}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-we-hyper", "type": "worked-example", "title": "A hyperplane in R³ in parametric form",
                 "data": [
                     {"label": "The equation", "content": "$x + 2y - z = 3$: one equation, so $A = [1 \\;\\; 2 \\;\\; -1]$ has rank 1, and the solution set has dimension $3 - 1 = 2$: a plane (a hyperplane of $\\mathbb{R}^3$)."},
                     {"label": "Particular solution", "content": "$y$ and $z$ are free; set them to 0: $\\mathbf{x}_p = (3, 0, 0)$."},
                     {"label": "Direction space", "content": "$y = 1, z = 0$: $x = -2$, so $\\mathbf{d}_1 = (-2, 1, 0)$. $y = 0, z = 1$: $x = 1$, so $\\mathbf{d}_2 = (1, 0, 1)$."},
                     {"label": "Answer", "content": "$\\mathbf{x} = (3, 0, 0) + \\lambda_1(-2, 1, 0) + \\lambda_2(1, 0, 1)$. Both directions are perpendicular to $\\mathbf{w} = (1, 2, -1)$, the normal vector."}],
                 "meta": {"insight": "An equation $\\mathbf{w}^\\top\\mathbf{x} = b$ and a parametric form describe the same plane: one by what it's perpendicular to, the other by how to move inside it."}},
                {"id": "r-code-tea", "type": "runnable-code", "title": "Every blend on the line works",
                 "data": {"code": CODE_TEA, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_TEA}},
                {"id": "r-trace", "type": "code-trace", "title": "An affine map, step by step",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 4, "variable": "y0", "answer": "5"}]}},
                {"id": "r-code-homo", "type": "runnable-code", "title": "The bias trick in code",
                 "data": {"code": CODE_HOMO, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_HOMO}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["Claim: $S = \\{(x, y) : x + y = 2\\}$ is a vector subspace of $\\mathbb{R}^2$.",
                                    "$(1, 1) \\in S$ and $(2, 0) \\in S$, since $1 + 1 = 2$ and $2 + 0 = 2$.",
                                    "Their sum $(3, 1)$ satisfies $3 + 1 = 2$, so $S$ is closed under addition.",
                                    "Scaling works the same way, so $S$ is a subspace."],
                          "errorLine": 2,
                          "explanation": "$3 + 1 = 4$, not 2: the sum leaves $S$. $S$ is a line that misses the origin, an affine subspace $(2, 0) + \\operatorname{span}\\{(-1, 1)\\}$, not a vector subspace."}},
                {"id": "r-matching", "type": "matching", "title": "Match the set to what it is",
                 "data": {"left": ["$\\{\\mathbf{x} : A\\mathbf{x} = \\mathbf{0}\\}$", "$\\{\\mathbf{x} : A\\mathbf{x} = \\mathbf{b}\\}$ with $\\mathbf{b} \\neq \\mathbf{0}$, consistent", "$\\{\\mathbf{x}_0 + \\lambda\\mathbf{d} : \\lambda \\in \\mathbb{R}\\}$, $\\mathbf{d} \\neq \\mathbf{0}$", "$\\{\\mathbf{x} \\in \\mathbb{R}^n : \\mathbf{w}^\\top\\mathbf{x} = b\\}$, $\\mathbf{w} \\neq \\mathbf{0}$", "$\\mathbf{x} \\mapsto A\\mathbf{x} + \\mathbf{b}$"],
                          "right": ["The null space: a vector subspace", "A particular solution plus the null space", "A line (affine, dimension 1)", "A hyperplane (dimension $n - 1$)", "An affine mapping"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Homogeneous systems give subspaces; inhomogeneous ones give shifted copies of them."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Affine subspace", "back": "$\\mathbf{x}_0 + U$: a subspace shifted by a support point."},
                     {"front": "When is $\\mathbf{x}_0 + U$ a vector subspace?", "back": "Exactly when it contains $\\mathbf{0}$, i.e. $\\mathbf{x}_0 \\in U$."},
                     {"front": "Solution set of a consistent $A\\mathbf{x} = \\mathbf{b}$", "back": "$\\mathbf{x}_p + \\ker A$, dimension $n - \\operatorname{rk}(A)$."},
                     {"front": "Direction vectors of the plane through $\\mathbf{p}_1, \\mathbf{p}_2, \\mathbf{p}_3$", "back": "$\\mathbf{p}_2 - \\mathbf{p}_1$ and $\\mathbf{p}_3 - \\mathbf{p}_1$."},
                     {"front": "Affine map", "back": "$\\phi(\\mathbf{x}) = A\\mathbf{x} + \\mathbf{b}$; linear only if $\\mathbf{b} = \\mathbf{0}$."},
                     {"front": "First $A_1\\mathbf{x} + \\mathbf{b}_1$, then $A_2\\mathbf{x} + \\mathbf{b}_2$", "back": "$A_2A_1\\mathbf{x} + (A_2\\mathbf{b}_1 + \\mathbf{b}_2)$."},
                     {"front": "Homogeneous coordinates", "back": "Append a 1: $A\\mathbf{x} + \\mathbf{b}$ becomes the matrix $\\begin{bmatrix} A & \\mathbf{b} \\\\ \\mathbf{0}^\\top & 1 \\end{bmatrix}$."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain why the solutions of $A\\mathbf{x} = \\mathbf{b}$ (when there are any) form a shifted copy of the null space of $A$.",
                          "minChars": 80,
                          "modelAnswer": "If $\\mathbf{x}_p$ is one solution and $A\\mathbf{u} = \\mathbf{0}$, then $A(\\mathbf{x}_p + \\mathbf{u}) = \\mathbf{b}$, so adding null-space vectors keeps you a solution. And any two solutions differ by a null-space vector, since $A(\\mathbf{x} - \\mathbf{x}_p) = \\mathbf{0}$. So the solution set is exactly $\\mathbf{x}_p + \\ker A$: the null space, moved to pass through $\\mathbf{x}_p$.",
                          "rubric": ["Adding a null-space vector to a solution gives another solution", "Two solutions differ by a null-space vector", "Concludes the set is $\\mathbf{x}_p + \\ker A$ (a shifted subspace)"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "help",
                 "instruction": "Write the line through $(1, 2)$ and $(4, 8)$ in parametric form. Does it pass through the origin?",
                 "solution": "Direction $(4, 8) - (1, 2) = (3, 6)$, so $\\mathbf{x} = (1, 2) + \\lambda(3, 6)$. With $\\lambda = -\\tfrac13$ you get $(0, 0)$: yes, it passes through the origin, so this line is actually a vector subspace ($y = 2x$)."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "Is the set of all $2 \\times 2$ matrices with trace 1 (diagonal entries adding to 1) a vector subspace, an affine subspace, or neither?",
                 "solution": "Affine, not a vector subspace. It's the solution set of one linear equation $a_{11} + a_{22} = 1$ in the 4 entries: a particular solution like $\\begin{bmatrix} 1 & 0 \\\\ 0 & 0 \\end{bmatrix}$ plus the 3-dimensional subspace of trace-0 matrices. It misses the zero matrix."},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "Show that $\\phi(\\mathbf{x}) = A\\mathbf{x} + \\mathbf{b}$ sends the midpoint of $\\mathbf{p}$ and $\\mathbf{q}$ to the midpoint of $\\phi(\\mathbf{p})$ and $\\phi(\\mathbf{q})$.",
                 "solution": "$\\phi\\big(\\tfrac12(\\mathbf{p} + \\mathbf{q})\\big) = \\tfrac12A\\mathbf{p} + \\tfrac12A\\mathbf{q} + \\mathbf{b} = \\tfrac12(A\\mathbf{p} + \\mathbf{b}) + \\tfrac12(A\\mathbf{q} + \\mathbf{b})$. The weights $\\tfrac12 + \\tfrac12 = 1$ are what let the single $\\mathbf{b}$ split into two halves."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-matrix",
                     "question": "Give a direction vector for the line through $(1, 2)$ and $(4, 8)$, as (second point − first point). Enter it as a column.",
                     "rows": 2, "cols": 1, "answer": [[3], [6]],
                     "hint": "Directions are differences of points."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "$A$ is $3 \\times 5$ with rank 3, and $A\\mathbf{x} = \\mathbf{b}$ is consistent. What is the dimension of its solution set?",
                     "answer": "2", "hint": "$\\dim = n - \\operatorname{rk}(A)$, with $n$ the number of unknowns."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "For $x + 2y = 4$, find the particular solution with $y = 0$. What is $x$?",
                     "answer": "4", "hint": "Set the free variable to 0."},
                    {"id": "pm-4", "type": "math-matrix",
                     "question": "First $\\phi_1(\\mathbf{x}) = R\\mathbf{x} + (1, 0)$ with $R$ a rotation, then $\\phi_2(\\mathbf{x}) = 2\\mathbf{x} + (0, 1)$. The result is $2R\\mathbf{x} + \\mathbf{c}$. Enter $\\mathbf{c}$ as a column.",
                     "rows": 2, "cols": 1, "answer": [[2], [1]],
                     "hint": "$\\mathbf{c} = A_2\\mathbf{b}_1 + \\mathbf{b}_2$ with $A_2 = 2I$."},
                    {"id": "pm-5", "type": "math-matrix",
                     "question": "Write the $3 \\times 3$ homogeneous-coordinate matrix of the translation $\\mathbf{x} \\mapsto \\mathbf{x} + (3, -2)$ in $\\mathbb{R}^2$.",
                     "rows": 3, "cols": 3, "answer": [[1, 0, 3], [0, 1, -2], [0, 0, 1]],
                     "hint": "$\\begin{bmatrix} A & \\mathbf{b} \\\\ \\mathbf{0}^\\top & 1 \\end{bmatrix}$ with $A = I$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `on_affine(x0, directions, p)` that returns `True` if the point `p` lies in $\\mathbf{x}_0 + \\operatorname{span}(\\text{directions})$. Idea: $\\mathbf{p} - \\mathbf{x}_0$ must be a combination of the directions. Solve for the best combination with `np.linalg.lstsq` and check that it reproduces $\\mathbf{p} - \\mathbf{x}_0$.",
                     "initialCode": "import numpy as np\n\ndef on_affine(x0, directions, p, tol=1e-9):\n    # TODO: is p - x0 in the span of the directions?\n    pass\n\nx0 = np.array([1.0, 0, 0])\ndirs = [np.array([-1.0, 1, 0]), np.array([-1.0, 0, 1])]\nprint(on_affine(x0, dirs, np.array([0.2, 0.3, 0.5])))",
                     "solution": "import numpy as np\n\ndef on_affine(x0, directions, p, tol=1e-9):\n    r = np.asarray(p, dtype=float) - np.asarray(x0, dtype=float)\n    if len(directions) == 0:\n        return bool(np.linalg.norm(r) < tol)\n    D = np.column_stack(directions).astype(float)\n    lam = np.linalg.lstsq(D, r, rcond=None)[0]\n    return bool(np.linalg.norm(D @ lam - r) < tol)\n\nx0 = np.array([1.0, 0, 0])\ndirs = [np.array([-1.0, 1, 0]), np.array([-1.0, 0, 1])]\nprint(on_affine(x0, dirs, np.array([0.2, 0.3, 0.5])))",
                     "expected": "True",
                     "tests": "import numpy as np\nx0 = np.array([1.0, 0, 0]); dirs = [np.array([-1.0, 1, 0]), np.array([-1.0, 0, 1])]\nassert on_affine(x0, dirs, np.array([0.2, 0.3, 0.5])) is True, 'coordinates add to 1: on the plane x + y + z = 1'\nassert on_affine(x0, dirs, np.array([0.0, 0, 0])) is False, 'the origin is not on x + y + z = 1'\nassert on_affine(x0, dirs, np.array([1.0, 1, 1])) is False\nassert on_affine(np.array([0.0, 1]), [np.array([1.0, 2])], np.array([2.0, 5])) is True, 'y = 2x + 1'\nassert on_affine(np.array([0.0, 1]), [np.array([1.0, 2])], np.array([2.0, 4])) is False\nassert on_affine(np.array([2.0, 5]), [], np.array([2.0, 5])) is True, 'a single point is an affine subspace'",
                     "hints": ["`r = p - x0`, `D = np.column_stack(directions)`.", "`lam = np.linalg.lstsq(D, r, rcond=None)[0]`, then compare `D @ lam` with `r`.", "Handle an empty list of directions: then `p` must equal `x0`."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `to_homogeneous(A, b)` that returns the $(n+1) \\times (n+1)$ matrix $\\begin{bmatrix} A & \\mathbf{b} \\\\ \\mathbf{0}^\\top & 1 \\end{bmatrix}$ for any $n$. The tests check that multiplying these matrices composes the affine maps.",
                     "initialCode": "import numpy as np\n\ndef to_homogeneous(A, b):\n    # TODO: build the (n+1) x (n+1) matrix\n    pass\n\nprint(to_homogeneous(np.array([[0, -1], [1, 0]]), np.array([2, 1])))",
                     "solution": "import numpy as np\n\ndef to_homogeneous(A, b):\n    A = np.asarray(A, dtype=float)\n    n = A.shape[0]\n    H = np.eye(n + 1)\n    H[:n, :n] = A\n    H[:n, n] = b\n    return H\n\nprint(to_homogeneous(np.array([[0, -1], [1, 0]]), np.array([2, 1])))",
                     "expected": "[[ 0. -1.  2.]\n [ 1.  0.  1.]\n [ 0.  0.  1.]]",
                     "tests": "import numpy as np\nH = to_homogeneous(np.array([[0, -1], [1, 0]]), np.array([2, 1]))\nassert np.allclose(H, [[0, -1, 2], [1, 0, 1], [0, 0, 1]])\nrng = np.random.default_rng(3)\nA1, A2 = rng.normal(size=(3, 3)), rng.normal(size=(3, 3))\nb1, b2, x = rng.normal(size=3), rng.normal(size=3), rng.normal(size=3)\nH1, H2 = to_homogeneous(A1, b1), to_homogeneous(A2, b2)\nassert H1.shape == (4, 4), 'works in any dimension'\ndirect = A2 @ (A1 @ x + b1) + b2\nassert np.allclose((H2 @ H1 @ np.append(x, 1))[:3], direct), 'first phi1, then phi2 is H2 @ H1'",
                     "hints": ["Start from `np.eye(n + 1)`.", "Fill the top-left block with `A` and the last column (above the 1) with `b`."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Which statement about $L = \\mathbf{x}_0 + U$ is true?",
                     "options": ["$\\mathbf{x}_0$ is the only possible support point", "$U$ is determined by $L$; the support point can be any point of $L$", "$L$ always contains $\\mathbf{0}$", "$L$ is closed under addition"], "correctAnswer": 1,
                     "explanation": "$U$ is the set of differences of points in $L$. Any point of $L$ can be the support point."},
                    {"id": "pcon-2", "question": "Two consistent systems $A\\mathbf{x} = \\mathbf{b}_1$ and $A\\mathbf{x} = \\mathbf{b}_2$ (same $A$) have solution sets that are…",
                     "options": ["always the same", "parallel: shifted copies of $\\ker A$", "always perpendicular", "unrelated"], "correctAnswer": 1,
                     "explanation": "Both are $\\mathbf{x}_p + \\ker A$ for different particular solutions."},
                    {"id": "pcon-3", "question": "Which operation do affine maps always preserve?",
                     "options": ["Lengths", "Angles", "Midpoints (affine combinations)", "The origin"], "correctAnswer": 2,
                     "explanation": "Affine maps respect weighted averages whose weights sum to 1. Lengths and angles change under stretches and shears; the origin moves under translations."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which of these are affine subspaces of $\\mathbb{R}^3$? (Select all.)",
             "options": ["The plane $x + y + z = 1$", "The line $\\{(1, 2, 3) + t(1, 0, 0) : t \\in \\mathbb{R}\\}$", "The unit sphere $x^2 + y^2 + z^2 = 1$", "The half-space $z \\geq 0$", "$\\mathbb{R}^3$ itself"],
             "correctAnswer": [0, 1, 4],
             "explanation": "Planes, lines and the whole space are flat (point + subspace). The sphere is curved; the half-space isn't closed under moving in direction $-\\mathbf{e}_3$."},
            {"id": "q2", "type": "true-false", "dimension": "Theory",
             "question": "An affine subspace is a vector subspace exactly when it contains the zero vector.",
             "options": ["True", "False"], "correctAnswer": 0,
             "explanation": "True: if $\\mathbf{0} \\in \\mathbf{x}_0 + U$, then $-\\mathbf{x}_0 \\in U$, so $\\mathbf{x}_0 \\in U$ and $\\mathbf{x}_0 + U = U$."},
            {"id": "q3", "type": "numerical", "dimension": "Numerical",
             "question": "$A \\in \\mathbb{R}^{4 \\times 6}$ has rank 4. What is the dimension of the solution set of $A\\mathbf{x} = \\mathbf{b}$ (for any $\\mathbf{b}$; it's always consistent here)?",
             "correctAnswer": "2",
             "explanation": "$6 - 4 = 2$. Rank 4 = number of rows means every $\\mathbf{b}$ is reachable."},
            {"id": "q4", "type": "matrix", "dimension": "Numerical", "rows": 3, "cols": 1,
             "question": "Solve $x + y + z = 6$, $y - z = 0$. Give the solution with $z = 1$, as a column.",
             "correctAnswer": [[4], [1], [1]],
             "explanation": "$y = z = 1$, so $x = 6 - 2 = 4$. (All solutions: $(6, 0, 0) + t(-2, 1, 1)$.)"},
            {"id": "q5", "type": "mcq", "dimension": "Theory",
             "question": "First apply $\\phi_1(\\mathbf{x}) = A_1\\mathbf{x} + \\mathbf{b}_1$, then $\\phi_2(\\mathbf{x}) = A_2\\mathbf{x} + \\mathbf{b}_2$. The combined map is…",
             "options": ["$A_2A_1\\mathbf{x} + \\mathbf{b}_1 + \\mathbf{b}_2$", "$A_2A_1\\mathbf{x} + A_2\\mathbf{b}_1 + \\mathbf{b}_2$", "$A_1A_2\\mathbf{x} + A_1\\mathbf{b}_2 + \\mathbf{b}_1$", "$(A_1 + A_2)\\mathbf{x} + \\mathbf{b}_1 + \\mathbf{b}_2$"], "correctAnswer": 1,
             "explanation": "$A_2(A_1\\mathbf{x} + \\mathbf{b}_1) + \\mathbf{b}_2$: the first shift also passes through $A_2$."},
            {"id": "q6", "type": "matrix", "dimension": "Numerical", "rows": 3, "cols": 3,
             "question": "Write the homogeneous-coordinate matrix of \"first rotate 90° anticlockwise, then shift by $(2, 1)$\".",
             "correctAnswer": [[0, -1, 2], [1, 0, 1], [0, 0, 1]],
             "explanation": "$\\begin{bmatrix} R & \\mathbf{b} \\\\ \\mathbf{0}^\\top & 1 \\end{bmatrix}$ with $R = \\begin{bmatrix} 0 & -1 \\\\ 1 & 0 \\end{bmatrix}$ and $\\mathbf{b} = (2, 1)$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This code should describe the plane through three points, but `on_affine(p1, D, p)` gives wrong answers. What's the bug?",
             "code": "import numpy as np\np1, p2, p3 = np.array([1, 0, 0]), np.array([0, 1, 0]), np.array([0, 0, 1])\nD = [p2, p3]               # direction vectors of the plane\n# plane = p1 + span(D)",
             "options": ["Directions must be differences: `D = [p2 - p1, p3 - p1]`", "`p1` should be the origin", "Use `D = [p1, p2, p3]`", "Nothing: `p2` and `p3` lie on the plane"], "correctAnswer": 0,
             "explanation": "Points on the plane aren't directions of the plane. With `[p2, p3]`, $\\mathbf{p}_1 + \\operatorname{span}$ is the plane $x = 1$, not $x + y + z = 1$."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "A logistic-regression model on 10 features classifies by the sign of $\\mathbf{w}^\\top\\mathbf{x} + b$. What is its decision boundary?",
             "options": ["A 10-dimensional subspace", "An affine hyperplane of dimension 9, shifted off the origin by $b$", "A line through the origin", "A sphere of radius $b$"], "correctAnswer": 1,
             "explanation": "$\\{\\mathbf{x} \\in \\mathbb{R}^{10} : \\mathbf{w}^\\top\\mathbf{x} = -b\\}$ is one linear equation in 10 unknowns: dimension 9. $b$ moves it away from $\\mathbf{0}$."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Put the steps for describing all solutions of $A\\mathbf{x} = \\mathbf{b}$ in order.",
             "items": ["Set every free variable to 0 to read off a particular solution $\\mathbf{x}_p$",
                       "Write the solution set as $\\mathbf{x}_p + \\operatorname{span}\\{\\dots\\}$",
                       "Row-reduce the augmented matrix $[A \\mid \\mathbf{b}]$",
                       "For each free variable, set it to 1 (the others 0) in $A\\mathbf{x} = \\mathbf{0}$ to get a null-space vector",
                       "Check for a row $[0 \\cdots 0 \\mid c]$ with $c \\neq 0$ (then there are no solutions)"],
             "correctAnswer": [2, 4, 0, 3, 1],
             "explanation": "Reduce, check consistency, particular solution, null-space basis, assemble."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"Why do neural-network layers have a bias term $\\mathbf{b}$ in $W\\mathbf{x} + \\mathbf{b}$?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Without $\\mathbf{b}$ the layer is linear, so it must send $\\mathbf{0}$ to $\\mathbf{0}$ (boundaries/outputs are pinned to the origin)",
                               "With $\\mathbf{b}$ the layer is affine: it can shift outputs and place decision hyperplanes anywhere",
                               "Mentions the bias trick (append a constant 1, fold $\\mathbf{b}$ into $W$) or that non-linear activations are still needed for depth"],
             "explanation": "Linear vs affine, what the shift buys you, and one connection."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Solve any linear system, completely.** Build a small solver that describes **all** solutions of $A\\mathbf{x} = \\mathbf{b}$ as an affine subspace, then use it on Meena's tea order. The `rref` you wrote in chapter 3 is given.\n\n1. `particular_solution(A, b)`: one solution (free variables = 0), or `None` if the system is inconsistent.\n2. `null_space_basis(A)`: one vector per free variable, so there are exactly $n - \\operatorname{rk}(A)$ of them.\n3. `solve(A, b)` returning `(x_p, basis)`, `in_solution_set(x_p, basis, point)`, and `feasible_interval(x_p, d)`: the values of $t$ for which $\\mathbf{x}_p + t\\mathbf{d}$ has no negative entries (which tea blends are actually possible?).",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "One particular solution", "description": "Find a solution of $A\\mathbf{x} = \\mathbf{b}$, or report that there is none.", "tests": M1_TESTS},
                {"id": "m2", "title": "The null space", "description": "A basis of $\\ker A$: one independent vector per free variable.", "tests": M2_TESTS},
                {"id": "m3", "title": "The whole solution set", "description": "Put them together, test membership, and find which blends have no negative amounts.", "tests": M3_TESTS},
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
