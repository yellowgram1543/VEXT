"""
Generates A1.6 "Basis and Rank" (MML ch. 2.6, written in our own words).

Run from the repo root:
    python3 scripts/content/linear-algebra/a1_6_basis_rank.py
Check with scripts/content/verify_chapter.py.
"""
import json
import os
from fractions import Fraction as Fr

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "linear-algebra", "chapters", "06-basis-and-rank.json")

PURPLE, DARK, ORANGE, BLUE, GREY = "#7B287D", "#330C2F", "#E07A5F", "#3D8BFD", "#BBBBBB"


# ---------------------------------------------------------------------------
# Exact helpers (rows are 0-based, like the row-reduction visualizer)
# ---------------------------------------------------------------------------
def mat(rows):
    return [[Fr(v) for v in r] for r in rows]


def apply_op(M, op):
    M = [r[:] for r in M]
    if op["op"] == "swap":
        M[op["a"]], M[op["b"]] = M[op["b"]], M[op["a"]]
    elif op["op"] == "scale":
        M[op["row"]] = [Fr(op["factor"]) * v for v in M[op["row"]]]
    else:
        f = Fr(op["factor"])
        M[op["target"]] = [t + f * s for t, s in zip(M[op["target"]], M[op["source"]])]
    return M


def run_ops(M, ops):
    out = [M]
    for op in ops:
        out.append(apply_op(out[-1], op))
    return out


def rref(M):
    M = [r[:] for r in M]
    rows, cols = len(M), len(M[0])
    pr, piv = 0, []
    for c in range(cols):
        if pr == rows:
            break
        r = next((r for r in range(pr, rows) if M[r][c] != 0), None)
        if r is None:
            continue
        M[pr], M[r] = M[r], M[pr]
        p = M[pr][c]
        M[pr] = [v / p for v in M[pr]]
        for k in range(rows):
            if k != pr and M[k][c] != 0:
                f = M[k][c]
                M[k] = [a - f * b for a, b in zip(M[k], M[pr])]
        piv.append(c)
        pr += 1
    return M, piv


def rank(M):
    return len(rref(mat(M))[1])


def frac_tex(v):
    v = Fr(v)
    if v.denominator == 1:
        return str(v.numerator)
    return ("-" if v < 0 else "") + f"\\tfrac{{{abs(v.numerator)}}}{{{v.denominator}}}"


def bmat(M):
    return "\\begin{bmatrix} " + " \\\\ ".join(" & ".join(frac_tex(v) for v in r) for r in M) + " \\end{bmatrix}"


def cols_to_mat(vectors):
    return [list(r) for r in zip(*vectors)]


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
# Story: blends A, B are a basis of Meena's "blend space"; C has coordinates (1/2, 1/2)
A_, B_, C_ = [40, 10, 50], [20, 30, 50], [30, 20, 50]
assert rank(cols_to_mat([A_, B_, C_])) == 2 and rank(cols_to_mat([A_, B_])) == 2

# Basis (1, 1), (1, -1): (5, 1) = 3 b1 + 2 b2 ; (4, 2) = 3 b1 + 1 b2 ; (7, 3) = 5 b1 + 2 b2
NB = np.array([[1, 1], [1, -1]], float).T
for v, coords in [((5, 1), (3, 2)), ((4, 2), (3, 1)), ((7, 3), (5, 2))]:
    assert np.allclose(np.linalg.solve(NB, v), coords)

# Plane x1 + x2 + x3 = 0 has dimension 2 (null space of a rank-1 1x3 matrix)
assert 3 - rank([[1, 1, 1]]) == 2

# Worked example: span of 4 vectors in R^3 -> basis {v1, v3}, dimension 2
V = [[1, 2, 1], [2, 4, 2], [0, 1, 1], [1, 3, 2]]
VM = mat(cols_to_mat(V))
V_OPS = [{"op": "add", "target": 1, "source": 0, "factor": "-2"},
         {"op": "add", "target": 2, "source": 0, "factor": "-1"},
         {"op": "add", "target": 2, "source": 1, "factor": "-1"}]
V_STATES = run_ops(VM, V_OPS)
assert V_STATES[-1] == mat([[1, 2, 0, 1], [0, 0, 1, 1], [0, 0, 0, 0]])
V_RREF, V_PIV = rref(VM)
assert V_PIV == [0, 2] and V_RREF == mat([[1, 2, 0, 1], [0, 0, 1, 1], [0, 0, 0, 0]])
assert np.array_equal(2 * np.array(V[0]), V[1]) and np.array_equal(np.array(V[0]) + np.array(V[2]), V[3])

# Pitfall: the REF's columns span a DIFFERENT space than the original columns
ref_col0 = [v for v in (r[0] for r in V_STATES[-1])]       # (1, 0, 0)
assert rank(cols_to_mat([V[0], V[2], [1, 0, 0]])) == 3     # (1,0,0) is NOT in span{v1, v3}

# Rank facts
R3 = [[1, 2, 3], [2, 4, 6], [1, 0, 1]]
assert rank(R3) == 2 and rank([list(r) for r in zip(*R3)]) == 2

# Quick check: 3 x 3, rank 2 consequences
QM = np.array([[1, 2, 3], [2, 4, 6], [1, 0, 1]], float)
assert np.linalg.matrix_rank(QM) == 2

# Practice / quiz
assert rank([[1, 2, 3], [2, 4, 6], [1, 0, 1]]) == 2                         # pm-1
assert rank(cols_to_mat([[1, 0, 2], [0, 1, 1], [1, 1, 3]])) == 2            # pm-2
assert rank([[1, 2], [3, 6]]) == 1 and rank([[1, 2], [3, 5]]) == 2          # pm-5: k = 6
Q1 = [[1, 0, 1], [0, 1, 1], [1, 1, 2]]
assert rank(Q1) == 2                                                         # q1
assert np.allclose(np.linalg.solve(np.array([[1, 2], [0, 1]], float).T, [3, 5]), [3, -1])   # q5
assert rank(cols_to_mat([[1, 0], [0, 1]])) == 2 and rank(cols_to_mat([[1, 1], [1, -1]])) == 2
assert rank(cols_to_mat([[1, 2], [2, 4]])) == 1

# Ratings matrix: 5 users x 4 dishes, built from 2 taste factors -> rank 2
U = np.array([[2, 0], [1, 1], [0, 2], [2, 1], [1, 0]])
D = np.array([[2, 1, 0, 1], [0, 1, 2, 1]])
RATINGS = U @ D
assert np.linalg.matrix_rank(RATINGS) == 2

# Debugging question: nullity must use the number of COLUMNS
_A = np.ones((3, 5))
assert _A.shape[0] - np.linalg.matrix_rank(_A) == 2 and _A.shape[1] - np.linalg.matrix_rank(_A) == 4

# Apply: sensor log, 6 readings x 5 sensors; s4 = s1 + s2, s5 = 2 s3 - s1
S123 = [[20, 5, 3], [22, 6, 4], [21, 4, 6], [25, 7, 2], [24, 5, 5], [23, 8, 1]]
LOG = [[a, b, c, a + b, 2 * c - a] for a, b, c in S123]
LOG_RREF, LOG_PIV = rref(mat(LOG))
assert LOG_PIV == [0, 1, 2] and rank(LOG) == 3
Cmat = [row for row in LOG_RREF if any(v != 0 for v in row)]
B = [[row[j] for j in LOG_PIV] for row in mat(LOG)]
recon = [[sum(B[i][k] * Cmat[k][j] for k in range(3)) for j in range(5)] for i in range(6)]
assert recon == mat(LOG)                                                     # LOG = B @ C exactly
assert Cmat == mat([[1, 0, 0, 1, -1], [0, 1, 0, 1, 0], [0, 0, 1, 0, 2]])

# Code trace: coordinates in the basis (1, 1), (1, -1)
TRACE_CODE = """x, y = 5, 1
a = (x + y) / 2
b = (x - y) / 2
check = (a*1 + b*1, a*1 + b*(-1))"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": {k: (list(v) if isinstance(v, tuple) else v) for k, v in ns.items()}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[1]["vars"]["a"] == 3.0 and TRACE[2]["vars"]["b"] == 2.0 and TRACE[3]["vars"]["check"] == [5.0, 1.0]
TRACE[1]["note"] = "Adding the two coordinates' equations a + b = x and a − b = y gives 2a = x + y."
TRACE[2]["note"] = "Subtracting them gives 2b = x − y."
TRACE[3]["note"] = "3·(1, 1) + 2·(1, −1) = (5, 1) ✓"


# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "la-basis-rank",
    "slug": "06-basis-and-rank",
    "title": "Basis and Rank",
    "glossary": [
        {"term": "generating set", "definition": "Vectors whose span is the whole space: every vector can be built from them."},
        {"term": "basis", "definition": "A generating set with no redundancy: linearly independent vectors that span the space. Every vector is a unique combination of them."},
        {"term": "coordinates", "definition": "The unique coefficients that express a vector as a combination of a chosen basis."},
        {"term": "dimension", "definition": "The number of vectors in any basis of a space. $\\dim\\mathbb{R}^n = n$.", "latex": "\\dim"},
        {"term": "rank", "definition": "The number of linearly independent columns of a matrix (equivalently, of rows), i.e. the number of pivots, and the dimension of its column space.", "latex": "\\operatorname{rk}(A)"},
        {"term": "nullity", "definition": "The dimension of the null space of $A$: the number of free variables in $A\\mathbf{x} = \\mathbf{0}$."},
        {"term": "full rank", "definition": "A matrix whose rank is as large as its size allows: $\\operatorname{rk}(A) = \\min(m, n)$."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "The Two Blends Meena Really Needs",
                 "content": "Last chapter, Meena discovered that blend C is just half of A plus half of B. So with only **A and B** on her shelf, she can still mix everything she could mix before, and dropping either one would lose something. She has found the **smallest** set of blends that still covers everything: a **basis** of her blend space.\n\nTwo more facts fall out. Every blend she can make has exactly one recipe in terms of A and B (C is \"½ A + ½ B\", its **coordinates**). And however she picks her essential blends, she'll always need exactly **two**. That number, the **dimension**, measures how much variety her shelf really holds. For a matrix, the same number is called its **rank**."},
                {"id": "u-generating", "type": "text",
                 "content": "A set of vectors is a [[generating set]] of a space $V$ if their span is all of $V$: every vector of $V$ can be built from them. A generating set can contain waste (like blend C). Remove redundant vectors one by one, without shrinking the span, until none is left to remove. What remains is independent **and** still generates $V$."},
                {"id": "u-def-basis", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Basis)",
                          "body": "A **[[basis]]** of a vector space $V$ is a set of vectors that\n\n1. **spans** $V$ (every vector in $V$ is a combination of them), and\n2. is **linearly independent** (none of them is redundant).\n\nEquivalently: a *smallest* generating set, or a *largest* independent set in $V$."}},
                {"id": "u-thm-unique", "type": "callout",
                 "data": {"variant": "theorem", "label": "Theorem (Unique coordinates)",
                          "body": "If $\\mathbf{b}_1, \\dots, \\mathbf{b}_n$ is a basis of $V$, every $\\mathbf{v} \\in V$ can be written as $\\mathbf{v} = \\lambda_1\\mathbf{b}_1 + \\dots + \\lambda_n\\mathbf{b}_n$ in **exactly one** way. The numbers $(\\lambda_1, \\dots, \\lambda_n)$ are the **[[coordinates]]** of $\\mathbf{v}$ in that basis.",
                          "proof": "Existence: the basis spans $V$. Uniqueness: if $\\mathbf{v} = \\sum \\lambda_i\\mathbf{b}_i = \\sum \\mu_i\\mathbf{b}_i$, subtract to get $\\sum (\\lambda_i - \\mu_i)\\mathbf{b}_i = \\mathbf{0}$. Independence forces every $\\lambda_i - \\mu_i = 0$."}},
                {"id": "u-standard", "type": "text",
                 "content": "**The standard basis, and others.** $\\mathbb{R}^n$ has the **standard basis** $\\mathbf{e}_1 = (1, 0, \\dots, 0), \\dots, \\mathbf{e}_n = (0, \\dots, 0, 1)$, in which a vector's coordinates are just its entries: $(5, 1) = 5\\mathbf{e}_1 + 1\\mathbf{e}_2$.\n\nBut a space has **many** bases. In $\\mathbb{R}^2$, $\\mathbf{b}_1 = (1, 1)$ and $\\mathbf{b}_2 = (1, -1)$ also form one, and in it the same point $(5, 1)$ has different coordinates: $(5, 1) = 3\\mathbf{b}_1 + 2\\mathbf{b}_2$. Same arrow, different description. Choosing a good basis, one that makes a problem simple, is one of the most powerful ideas in all of ML (PCA is exactly this)."},
                {"id": "u-viz-coords", "type": "visualizer", "title": "One point, two descriptions: (5, 1) = 3·b1 + 2·b2",
                 "data": {"lens": "geometry", "visualizerData": {
                     "range": {"x": [-1, 6], "y": [-3, 4]},
                     "vectors": [{"x": 1, "y": 1, "label": "b1", "color": PURPLE, "width": 3},
                                 {"x": 1, "y": -1, "label": "b2", "color": ORANGE, "width": 3}],
                     "segments": [{"from": [0, 0], "to": [3, 3], "color": PURPLE, "dashed": True, "label": "3·b1"},
                                  {"from": [3, 3], "to": [5, 1], "color": ORANGE, "dashed": True, "label": "2·b2"}],
                     "points": [{"x": 5, "y": 1, "label": "(5, 1)", "color": DARK, "radius": 6}]}}},
                {"id": "u-qc-coords", "type": "quick-check",
                 "data": {"question": "Find the coordinates of $(4, 2)$ in the basis $\\mathbf{b}_1 = (1, 1)$, $\\mathbf{b}_2 = (1, -1)$. Enter them as a column.",
                          "format": "matrix", "rows": 2, "cols": 1, "answer": [[3], [1]],
                          "explanation": "Solve $a + b = 4$, $a - b = 2$: $a = 3$, $b = 1$. Check: $3(1, 1) + 1(1, -1) = (4, 2)$ ✓"}},
                {"id": "u-thm-dim", "type": "callout",
                 "data": {"variant": "theorem", "label": "Theorem (Dimension)",
                          "body": "Every basis of a vector space $V$ has the **same number** of vectors. That number is the **[[dimension]]** $\\dim V$.\n\n- $\\dim \\mathbb{R}^n = n$ (the standard basis has $n$ vectors).\n- A line through the origin has dimension 1, a plane through the origin dimension 2, and $\\{\\mathbf{0}\\}$ dimension 0.\n\nSo in an $n$-dimensional space, any $n$ independent vectors automatically span it (they form a basis), and any $n + 1$ vectors are dependent, as you saw last chapter."}},
                {"id": "u-qc-dim", "type": "quick-check",
                 "data": {"question": "What is the dimension of the plane $\\{(x_1, x_2, x_3) : x_1 + x_2 + x_3 = 0\\}$?",
                          "format": "numeric", "answer": "2",
                          "explanation": "It's a plane through the origin. In equation terms: one equation in 3 unknowns gives 1 pivot and 2 free variables, so 2 basis vectors, e.g. $(-1, 1, 0)$ and $(-1, 0, 1)$."}},
                {"id": "u-find-basis", "type": "text",
                 "content": "**Finding a basis of a span.** Given vectors $\\mathbf{v}_1, \\dots, \\mathbf{v}_k$, put them in the columns of $A$ and row-reduce. The **pivot columns** tell you which of the **original** vectors to keep: those form a basis of $\\operatorname{span}\\{\\mathbf{v}_1, \\dots, \\mathbf{v}_k\\}$ (the column space of $A$). Every non-pivot vector is a combination of the pivot vectors before it, exactly as in chapter 5."},
                {"id": "u-we-basis", "type": "worked-example", "title": "A basis for the span of four vectors",
                 "data": [
                     {"label": "Question", "content": "Find a basis and the dimension of $\\operatorname{span}\\{\\mathbf{v}_1, \\mathbf{v}_2, \\mathbf{v}_3, \\mathbf{v}_4\\}$ with $\\mathbf{v}_1 = (1, 2, 1)$, $\\mathbf{v}_2 = (2, 4, 2)$, $\\mathbf{v}_3 = (0, 1, 1)$, $\\mathbf{v}_4 = (1, 3, 2)$."},
                     {"label": "Vectors as columns", "content": "$$" + bmat(VM) + "$$"},
                     {"label": "$R_2 \\leftarrow R_2 - 2R_1,\\; R_3 \\leftarrow R_3 - R_1$", "content": "$$" + bmat(V_STATES[2]) + "$$"},
                     {"label": "$R_3 \\leftarrow R_3 - R_2$", "content": "$$" + bmat(V_STATES[3]) + "$$ Pivots in columns 1 and 3."},
                     {"label": "Answer", "content": "Basis $\\{\\mathbf{v}_1, \\mathbf{v}_3\\}$, the **original** vectors in the pivot positions. Dimension 2: the four vectors only span a plane. Reading the other columns: $\\mathbf{v}_2 = 2\\mathbf{v}_1$ and $\\mathbf{v}_4 = \\mathbf{v}_1 + \\mathbf{v}_3$."}],
                 "meta": {"insight": "Four vectors, but only two directions' worth of information."}},
                {"id": "u-viz-rr", "type": "visualizer", "title": "Replay it: two pivots, so dimension 2",
                 "data": {"lens": "row-reduction", "visualizerData": {
                     "matrix": [[int(v) for v in r] for r in VM], "augmented": False, "mode": "guided", "steps": V_OPS,
                     "instructions": "Columns are v1, v2, v3, v4. Watch which columns end up with pivots."}}},
                {"id": "u-pitfall", "type": "pitfall",
                 "meta": {"misconception": "After row-reducing, the pivot columns **of the reduced matrix** are a basis of the column space.",
                          "correction": "Row operations change the columns. In the example, the reduced matrix's first column is $(1, 0, 0)$, which isn't even in the span of the original vectors (their span is a plane that doesn't contain it). Use elimination only to **find out which positions** are pivots, then take those columns **from the original matrix**."}},
                {"id": "u-def-rank", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Rank)",
                          "body": "The **[[rank]]** $\\operatorname{rk}(A)$ of a matrix is the number of linearly independent columns. Equivalently, it is\n\n- the number of pivots after Gaussian elimination,\n- the dimension of the column space of $A$, and, surprisingly,\n- the number of linearly independent **rows**. So $\\operatorname{rk}(A) = \\operatorname{rk}(A^\\top)$.\n\nAn $m \\times n$ matrix has $\\operatorname{rk}(A) \\le \\min(m, n)$. If equality holds it has **[[full rank]]**; otherwise it is **rank deficient**."}},
                {"id": "u-viz-rank", "type": "visualizer", "title": "Rank as what survives: full rank keeps the plane, rank 1 squashes it onto a line",
                 "data": {"lens": "matrix-transform", "visualizerData": {
                     "matrix": [[1, 2], [2, 4]], "editable": True, "animate": True,
                     "show": ["grid", "basis", "unit-square", "determinant"],
                     "presets": [{"label": "Rank 2", "matrix": [[2, 1], [1, 1]]},
                                 {"label": "Rank 1", "matrix": [[1, 2], [2, 4]]},
                                 {"label": "Rank 1 (another)", "matrix": [[1, 1], [0, 0]]},
                                 {"label": "Rank 0", "matrix": [[0, 0], [0, 0]]}]}}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "What is the largest possible rank of a $3 \\times 5$ matrix?",
                 "data": {"options": ["3", "5", "15"],
                          "answer": "3",
                          "explanation": "Rank counts pivots, and each pivot needs its own row: at most 3. (Equivalently: the 5 columns live in $\\mathbb{R}^3$, where at most 3 can be independent.)"}},
                {"id": "u-rank-nullity", "type": "callout",
                 "data": {"variant": "theorem", "label": "Theorem (Rank–nullity)",
                          "body": "For any $A \\in \\mathbb{R}^{m \\times n}$,\n\n$$\\operatorname{rk}(A) + \\dim(\\ker A) = n \\quad (\\text{the number of columns}).$$\n\nThe dimension of the null space is called the **[[nullity]]**.",
                          "proof": "Row-reduce $A$. Each of the $n$ columns either has a pivot (there are $\\operatorname{rk}(A)$ of these) or gives a free variable. Each free variable contributes one independent direction to the solutions of $A\\mathbf{x} = \\mathbf{0}$, so $\\dim(\\ker A)$ = number of free variables $= n - \\operatorname{rk}(A)$."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: rank–nullity",
                 "data": {"steps": [
                     {"content": "$A$ is a $4 \\times 6$ matrix with rank 3. How many free variables does $A\\mathbf{x} = \\mathbf{0}$ have?"},
                     {"content": "Rank–nullity counts **columns**: $\\operatorname{rk}(A) + \\dim(\\ker A) = 6$."},
                     {"blank": True, "prompt": "$\\dim(\\ker A) = 6 - 3 = \\;?$", "format": "numeric", "answer": "3"},
                     {"content": "So the solutions of $A\\mathbf{x} = \\mathbf{0}$ form a 3-dimensional subspace of $\\mathbb{R}^6$."}],
                     "explanation": "The number of rows (4) doesn't enter the formula; only the number of columns does."}},
                {"id": "u-rank-tells", "type": "comparison",
                 "data": {"headers": ["For an $m \\times n$ matrix $A$…", "What it means"],
                          "items": [
                              ["$\\operatorname{rk}(A) = n$ (full column rank)", "columns independent; $A\\mathbf{x} = \\mathbf{b}$ has **at most one** solution"],
                              ["$\\operatorname{rk}(A) = m$ (full row rank)", "columns span $\\mathbb{R}^m$; $A\\mathbf{x} = \\mathbf{b}$ has a solution for **every** $\\mathbf{b}$"],
                              ["square, $\\operatorname{rk}(A) = n$", "$A$ is **invertible**: exactly one solution for every $\\mathbf{b}$"],
                              ["$\\operatorname{rk}(A) < \\operatorname{rk}([A \\mid \\mathbf{b}])$", "$\\mathbf{b}$ adds a new direction: **no solution**"],
                              ["$\\operatorname{rk}(A) = \\operatorname{rk}([A \\mid \\mathbf{b}]) < n$", "solvable, with $n - \\operatorname{rk}(A)$ free variables: **infinitely many** solutions"]]}},
                {"id": "u-qc-rank2", "type": "quick-check",
                 "data": {"question": "$A$ is $3 \\times 3$ with rank 2. Which statements are true? Select all.",
                          "format": "multi",
                          "options": ["$A$ is not invertible", "$A\\mathbf{x} = \\mathbf{0}$ has a nonzero solution", "The columns of $A$ are linearly dependent", "$A\\mathbf{x} = \\mathbf{b}$ has a solution for every $\\mathbf{b}$"],
                          "answer": [0, 1, 2],
                          "explanation": "Rank 2 < 3: one free variable (nullity 1), dependent columns, no inverse. The column space is only a plane in $\\mathbb{R}^3$, so most $\\mathbf{b}$ are out of reach."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Why row rank equals column rank, and rank factorization",
                 "content": "Row operations replace rows with combinations of rows, so they never change the **row space**; the nonzero rows of the echelon form are a basis of it, and there is one per pivot. The pivot columns of the original matrix are a basis of the **column space**, also one per pivot. Both counts equal the number of pivots, so row rank = column rank.\n\nThis also gives the **rank factorization** $A = BC$: $B$ holds the $r$ pivot columns of $A$ ($m \\times r$) and $C$ holds the $r$ nonzero rows of the RREF ($r \\times n$). Storing $B$ and $C$ takes $r(m + n)$ numbers instead of $mn$, a big saving when $r$ is small. You'll build this in the Apply stage, and its approximate version (the SVD) in Matrix Decompositions.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "Real data matrices are often **approximately low rank**. A matrix of 10,000 users × 5,000 movies has 50 million ratings, but people's tastes are driven by a few dozen hidden factors (\"likes action\", \"prefers comedies\"…), so the matrix is close to rank ~30. Recommender systems exploit exactly this to fill in missing ratings. **LoRA**, the standard way to fine-tune large language models cheaply, trains only a rank-8 or rank-16 update $BC$ to a huge weight matrix instead of the whole thing. And a data matrix $X$ with $\\operatorname{rk}(X) <$ number of features is the multicollinearity problem from chapter 5, stated in one number."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "A basis is an independent set that spans the space; every vector has unique coordinates in it.",
                     "All bases of a space have the same size, the dimension. $\\dim\\mathbb{R}^n = n$.",
                     "To find a basis of a span: vectors as columns, row-reduce, keep the **original** vectors in the pivot positions.",
                     "Rank = number of pivots = independent columns = independent rows = dimension of the column space.",
                     "Rank–nullity: $\\operatorname{rk}(A) + \\dim\\ker A = n$ (number of columns).",
                     "Square $A$ is invertible ⟺ full rank. $A\\mathbf{x} = \\mathbf{b}$ is solvable ⟺ $\\operatorname{rk}(A) = \\operatorname{rk}([A \\mid \\mathbf{b}])$."],
                     "formulas": ["\\operatorname{rk}(A) = \\operatorname{rk}(A^\\top) \\le \\min(m, n)",
                                  "\\operatorname{rk}(A) + \\dim(\\ker A) = n"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-we-spaces", "type": "worked-example", "title": "Row space vs column space: what row reduction preserves",
                 "data": [
                     {"label": "The matrix", "content": "$$A = " + bmat(VM) + " \\;\\longrightarrow\\; \\text{REF} = " + bmat(V_STATES[3]) + "$$"},
                     {"label": "Rank", "content": "2 pivots, so $\\operatorname{rk}(A) = 2$. Nullity $= 4 - 2 = 2$ (free variables $x_2, x_4$)."},
                     {"label": "Column space basis", "content": "Columns 1 and 3 **of $A$**: $(1, 2, 1)$ and $(0, 1, 1)$."},
                     {"label": "Row space basis", "content": "The nonzero rows **of the REF**: $(1, 2, 0, 1)$ and $(0, 0, 1, 1)$. Here the REF is fine, because row operations don't change the row space."},
                     {"label": "Check", "content": "Two vectors in each basis: row rank = column rank = 2 ✓"}],
                 "meta": {"insight": "Columns: take the originals. Rows: the echelon form is fine. That asymmetry is the whole pitfall from the lesson."}},
                {"id": "r-trace", "type": "code-trace", "title": "Coordinates in the basis (1, 1), (1, −1)",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 2, "variable": "b", "answer": "2.0"}]}},
                {"id": "r-code-rank", "type": "runnable-code", "title": "Rank and rank–nullity in NumPy",
                 "data": {"code": "import numpy as np\n\nA = np.array([[1, 2, 0, 1],\n              [2, 4, 1, 3],\n              [1, 2, 1, 2]])\n\nr = np.linalg.matrix_rank(A)\nn = A.shape[1]\nprint('rank:', r, ' rank of transpose:', np.linalg.matrix_rank(A.T))\nprint('nullity:', n - r)\n\n# Solvability: compare rank(A) with rank([A | b])\nfor b in ([1, 3, 2], [1, 3, 3]):\n    Ab = np.column_stack([A, b])\n    print(b, 'solvable:', np.linalg.matrix_rank(Ab) == r)",
                          "editable": True, "packages": ["numpy"],
                          "expectedOutput": "rank: 2  rank of transpose: 2\nnullity: 2\n[1, 3, 2] solvable: True\n[1, 3, 3] solvable: False"}},
                {"id": "r-code-lowrank", "type": "runnable-code", "title": "A ratings table that is secretly rank 2",
                 "data": {"code": "import numpy as np\n\n# How much 5 customers like 2 hidden 'tastes' (spicy, sweet)\nusers = np.array([[2, 0], [1, 1], [0, 2], [2, 1], [1, 0]])\n# How much 4 dishes have of each taste\ndishes = np.array([[2, 1, 0, 1],    # spicy\n                   [0, 1, 2, 1]])   # sweet\n\nratings = users @ dishes        # 5 x 4 table of scores\nprint(ratings)\nprint('rank:', np.linalg.matrix_rank(ratings))\nprint('numbers stored:', ratings.size, 'vs', users.size + dishes.size)",
                          "editable": True, "packages": ["numpy"],
                          "expectedOutput": "[[4 2 0 2]\n [2 2 2 2]\n [0 2 4 2]\n [4 3 2 3]\n [2 1 0 1]]\nrank: 2\nnumbers stored: 20 vs 18"}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the mistake",
                 "data": {"mode": "math",
                          "lines": ["Find a basis of the column space of $A = \\begin{bmatrix} 1 & 2 \\\\ 2 & 4 \\\\ 3 & 6 \\end{bmatrix}$.",
                                    "Row-reduce: $\\begin{bmatrix} 1 & 2 \\\\ 0 & 0 \\\\ 0 & 0 \\end{bmatrix}$. One pivot, in column 1.",
                                    "So the rank is 1.",
                                    "A basis of the column space is the first column of the REF: $(1, 0, 0)$."],
                          "errorLine": 3,
                          "explanation": "The basis must be the first column **of $A$**: $(1, 2, 3)$. The vector $(1, 0, 0)$ isn't in the column space at all; every column of $A$ is a multiple of $(1, 2, 3)$."}},
                {"id": "r-matching", "type": "matching", "title": "What does the rank tell you?",
                 "data": {"left": ["$4 \\times 4$, rank 4", "$4 \\times 4$, rank 3", "$5 \\times 3$, rank 3", "$3 \\times 5$, rank 3", "$\\operatorname{rk}(A) < \\operatorname{rk}([A \\mid \\mathbf{b}])$"],
                          "right": ["Invertible", "Singular: $A\\mathbf{x} = \\mathbf{0}$ has nonzero solutions", "Columns independent: at most one solution", "Columns span $\\mathbb{R}^3$: always solvable", "$A\\mathbf{x} = \\mathbf{b}$ has no solution"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Compare the rank with the number of columns (uniqueness) and the number of rows (existence)."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Basis", "back": "Independent vectors that span the space."},
                     {"front": "Dimension", "back": "The number of vectors in any basis."},
                     {"front": "Basis of a span", "back": "Original vectors in the pivot positions."},
                     {"front": "Rank", "back": "Number of pivots = independent columns = independent rows."},
                     {"front": "Rank–nullity", "back": "$\\operatorname{rk}(A) + \\dim\\ker A = n$ (columns)."},
                     {"front": "When is square $A$ invertible?", "back": "When it has full rank."},
                     {"front": "Solvability test", "back": "$\\operatorname{rk}(A) = \\operatorname{rk}([A \\mid \\mathbf{b}])$"}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain the rank–nullity theorem in terms of pivots and free variables.",
                          "minChars": 80,
                          "modelAnswer": "After row-reducing $A$, every one of its $n$ columns is either a pivot column or a free-variable column. The number of pivot columns is the rank. Each free variable gives one independent direction of solutions to $A\\mathbf{x} = \\mathbf{0}$, so the null space's dimension equals the number of free variables. Together they account for all $n$ columns.",
                          "rubric": ["Each column is either a pivot column or a free variable", "Rank = number of pivots", "Nullity = number of free variables, so they add up to the number of columns"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "help",
                 "instruction": "Give a basis of the space of $2 \\times 2$ matrices. What is its dimension?",
                 "solution": "$\\begin{bmatrix} 1 & 0 \\\\ 0 & 0 \\end{bmatrix}, \\begin{bmatrix} 0 & 1 \\\\ 0 & 0 \\end{bmatrix}, \\begin{bmatrix} 0 & 0 \\\\ 1 & 0 \\end{bmatrix}, \\begin{bmatrix} 0 & 0 \\\\ 0 & 1 \\end{bmatrix}$: every matrix is a unique combination of these. Dimension 4."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "Can a $3 \\times 3$ matrix have rank 3 if one of its rows is all zeros?",
                 "solution": "No. Rank = number of independent rows, and a zero row can't be part of an independent set, so at most 2 rows count. The rank is at most 2."},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "Find a basis of the plane $x_1 - x_2 + 2x_3 = 0$.",
                 "solution": "One equation, pivot on $x_1$, free $x_2, x_3$. Setting $(x_2, x_3) = (1, 0)$ gives $(1, 1, 0)$; setting $(0, 1)$ gives $(-2, 0, 1)$. Basis $\\{(1, 1, 0), (-2, 0, 1)\\}$, dimension 2."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "What is the rank of $\\begin{bmatrix} 1 & 2 & 3 \\\\ 2 & 4 & 6 \\\\ 1 & 0 & 1 \\end{bmatrix}$?",
                     "answer": "2", "hint": "Compare row 2 with row 1."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "What is $\\dim \\operatorname{span}\\{(1, 0, 2), (0, 1, 1), (1, 1, 3)\\}$?",
                     "answer": "2", "hint": "Is the third vector a combination of the first two?"},
                    {"id": "pm-3", "type": "math-matrix",
                     "question": "Find the coordinates of $(7, 3)$ in the basis $\\mathbf{b}_1 = (1, 1)$, $\\mathbf{b}_2 = (1, -1)$. Enter them as a column.",
                     "rows": 2, "cols": 1, "answer": [[5], [2]],
                     "hint": "$a + b = 7$ and $a - b = 3$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "A $3 \\times 5$ matrix has rank 2. What is the dimension of its null space?",
                     "answer": "3", "hint": "Rank–nullity uses the number of **columns**."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "For which $k$ does $\\begin{bmatrix} 1 & 2 \\\\ 3 & k \\end{bmatrix}$ have rank 1?",
                     "answer": "6", "hint": "Rank 1 means the second row is a multiple of the first."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `coordinates(basis, v)` that returns the coordinates of `v` in a basis of $\\mathbb{R}^n$ given as a list of $n$ vectors. Put the basis vectors in the **columns** of a matrix $B$ and solve $B\\boldsymbol{\\lambda} = \\mathbf{v}$.",
                     "initialCode": "import numpy as np\n\ndef coordinates(basis, v):\n    # TODO: B = basis vectors as columns; return the solution of B @ lam = v\n    pass\n\nprint(coordinates([[1, 1], [1, -1]], [5, 1]))",
                     "solution": "import numpy as np\n\ndef coordinates(basis, v):\n    B = np.column_stack(basis).astype(float)\n    return np.linalg.solve(B, np.asarray(v, dtype=float))\n\nprint(coordinates([[1, 1], [1, -1]], [5, 1]))",
                     "expected": "[3. 2.]",
                     "tests": "import numpy as np\nassert np.allclose(coordinates([[1, 1], [1, -1]], [5, 1]), [3, 2])\nassert np.allclose(coordinates([[1, 0], [0, 1]], [-4, 9]), [-4, 9]), 'standard basis: coordinates are the entries'\nassert np.allclose(coordinates([[1, 2], [0, 1]], [3, 5]), [3, -1])\nbasis = [[1, 0, 1], [0, 1, 1], [1, 1, 0]]\nv = np.array([2.0, 3.0, 5.0])\nlam = coordinates(basis, v)\nassert np.allclose(np.column_stack(basis) @ lam, v), 'the coordinates must rebuild v'",
                     "hints": ["`np.column_stack(basis)` puts each basis vector in a column.", "Then `np.linalg.solve(B, v)`.", "Rows vs columns matters: try it with `np.array(basis)` and see what breaks."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `is_basis(vectors, n)` that returns `True` if the vectors form a basis of $\\mathbb{R}^n$: there must be exactly $n$ of them, each of length $n$, and they must be independent (rank $n$; use `np.linalg.matrix_rank`).",
                     "initialCode": "import numpy as np\n\ndef is_basis(vectors, n):\n    # TODO 1: exactly n vectors, each of length n?\n    # TODO 2: rank of the matrix with these columns equal to n?\n    pass\n\nprint(is_basis([[1, 1], [1, -1]], 2), is_basis([[1, 2], [2, 4]], 2))",
                     "solution": "import numpy as np\n\ndef is_basis(vectors, n):\n    if len(vectors) != n or any(len(v) != n for v in vectors):\n        return False\n    return bool(np.linalg.matrix_rank(np.column_stack(vectors)) == n)\n\nprint(is_basis([[1, 1], [1, -1]], 2), is_basis([[1, 2], [2, 4]], 2))",
                     "expected": "True False",
                     "tests": "assert is_basis([[1, 1], [1, -1]], 2) is True\nassert is_basis([[1, 2], [2, 4]], 2) is False, 'parallel vectors'\nassert is_basis([[1, 0], [0, 1], [1, 1]], 2) is False, 'too many vectors'\nassert is_basis([[1, 0, 0], [0, 1, 0]], 3) is False, 'too few vectors to span R^3'\nassert is_basis([[1, 1, 0], [0, 1, 1], [1, 0, 1]], 3) is True\nassert is_basis([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 3) is False, 'rank 2'",
                     "hints": ["Check the count first: `len(vectors) != n` means it can't be a basis.", "`np.linalg.matrix_rank(np.column_stack(vectors))`.", "Return a plain `bool`."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "You row-reduce $A$ and find pivots in columns 1, 2 and 4. Which vectors form a basis of the column space of $A$?",
                     "options": ["Columns 1, 2, 4 of the reduced matrix", "Columns 1, 2, 4 of the original matrix $A$", "All columns of $A$", "The nonzero rows of the reduced matrix"], "correctAnswer": 1,
                     "explanation": "Elimination tells you *which positions*; the basis vectors come from the original $A$. (The nonzero REF rows are a basis of the **row** space.)"},
                    {"id": "pcon-2", "question": "Two different bases of the same subspace of $\\mathbb{R}^5$ have 3 vectors and $k$ vectors. What is $k$?",
                     "options": ["Any number from 1 to 5", "3", "5", "It depends on the vectors"], "correctAnswer": 1,
                     "explanation": "All bases of a space have the same size, its dimension."},
                    {"id": "pcon-3", "question": "A $4 \\times 4$ matrix has a nonzero solution to $A\\mathbf{x} = \\mathbf{0}$. What can you conclude?",
                     "options": ["$\\operatorname{rk}(A) = 4$", "$\\operatorname{rk}(A) < 4$, so $A$ is not invertible", "$A$ is the zero matrix", "$A\\mathbf{x} = \\mathbf{b}$ always has a solution"], "correctAnswer": 1,
                     "explanation": "Nullity ≥ 1, so rank ≤ 3 by rank–nullity: not full rank, not invertible."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "numerical", "dimension": "Numerical",
             "question": "What is the rank of $\\begin{bmatrix} 1 & 0 & 1 \\\\ 0 & 1 & 1 \\\\ 1 & 1 & 2 \\end{bmatrix}$?",
             "correctAnswer": "2",
             "explanation": "Row 3 = row 1 + row 2, and rows 1 and 2 are independent."},
            {"id": "q2", "type": "mcq", "dimension": "Theory",
             "question": "A $4 \\times 7$ matrix has rank 4. What is the dimension of its null space?",
             "options": ["0", "3", "4", "7"], "correctAnswer": 1,
             "explanation": "$7 - 4 = 3$ by rank–nullity (columns, not rows)."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "For every matrix, $\\operatorname{rk}(A) = \\operatorname{rk}(A^\\top)$.",
             "options": ["True", "False"], "correctAnswer": 0,
             "explanation": "True: column rank equals row rank, and the rows of $A$ are the columns of $A^\\top$."},
            {"id": "q4", "type": "multi-select", "dimension": "Theory",
             "question": "Which sets are bases of $\\mathbb{R}^2$? (Select all.)",
             "options": ["$\\{(1, 0), (0, 1)\\}$", "$\\{(1, 1), (1, -1)\\}$", "$\\{(1, 2), (2, 4)\\}$", "$\\{(1, 0)\\}$", "$\\{(1, 0), (0, 1), (1, 1)\\}$"],
             "correctAnswer": [0, 1],
             "explanation": "A basis of $\\mathbb{R}^2$ needs exactly 2 independent vectors. $\\{(1, 2), (2, 4)\\}$ is dependent; one vector can't span; three are dependent."},
            {"id": "q5", "type": "matrix", "dimension": "Numerical", "rows": 2, "cols": 1,
             "question": "Find the coordinates of $(3, 5)$ in the basis $\\mathbf{b}_1 = (1, 2)$, $\\mathbf{b}_2 = (0, 1)$. Enter them as a column.",
             "correctAnswer": [[3], [-1]],
             "explanation": "First entry: $a = 3$. Second: $2a + b = 5$, so $b = -1$. Check: $3(1, 2) - (0, 1) = (3, 5)$ ✓"},
            {"id": "q6", "type": "mcq", "dimension": "Theory",
             "question": "$A$ is $5 \\times 3$ with rank 3. What can you say about $A\\mathbf{x} = \\mathbf{b}$?",
             "options": ["It has exactly one solution for every $\\mathbf{b}$", "It has at most one solution for every $\\mathbf{b}$", "It has infinitely many solutions for some $\\mathbf{b}$", "It never has a solution"], "correctAnswer": 1,
             "explanation": "Full column rank: no free variables, so never more than one solution. But the column space is only 3-dimensional inside $\\mathbb{R}^5$, so many $\\mathbf{b}$ have none."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This code should print the number of free variables in $A\\mathbf{x} = \\mathbf{0}$ for a $3 \\times 5$ matrix of ones. It prints 2, but the answer is 4. What's wrong?",
             "code": "import numpy as np\nA = np.ones((3, 5))\nnullity = A.shape[0] - np.linalg.matrix_rank(A)\nprint(nullity)   # 2 ?!",
             "options": ["`matrix_rank` is wrong for matrices of ones", "Rank–nullity uses the number of columns: it should be `A.shape[1] - rank`", "It should be `A.shape[0] + rank`", "Nullity can't be computed numerically"], "correctAnswer": 1,
             "explanation": "$\\operatorname{rk}(A) + \\dim\\ker A = n$, the number of **columns** (unknowns): $5 - 1 = 4$. `A.shape[0]` is the number of rows."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "A ratings matrix of 1,000 customers × 300 dishes turns out to be very close to rank 10. What is the most sensible interpretation?",
             "options": ["Only 10 customers gave ratings", "About 10 hidden taste factors explain most of the ratings, so the table can be compressed and missing ratings predicted", "Only 10 dishes are popular", "The data is corrupted"], "correctAnswer": 1,
             "explanation": "Low rank means every row (customer) is roughly a combination of ~10 underlying patterns, which is the idea behind recommender systems."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Put the steps for finding a basis of $\\operatorname{span}\\{\\mathbf{v}_1, \\dots, \\mathbf{v}_k\\}$ in order.",
             "items": ["Take the original vectors in those positions as the basis", "Place the vectors as columns of a matrix", "Note which columns contain pivots", "Row-reduce to echelon form", "Count them: that's the dimension of the span"],
             "correctAnswer": [1, 3, 2, 0, 4],
             "explanation": "Columns, eliminate, locate pivots, take the **original** vectors there, count."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"What is the rank of a matrix, and what does it tell you about solving $A\\mathbf{x} = \\mathbf{b}$?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Defines rank as the number of independent columns (= pivots = independent rows)",
                               "Uses rank–nullity: free variables = number of columns − rank, so rank < n means non-unique solutions",
                               "Mentions existence: rank = number of rows means solvable for every $\\mathbf{b}$, or the test $\\operatorname{rk}(A) = \\operatorname{rk}([A \\mid \\mathbf{b}])$"],
             "explanation": "Rank answers both questions at once: compare it with the columns for uniqueness and with the rows (or $[A \\mid \\mathbf{b}]$) for existence."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Compress a sensor log with a basis.** A weather kiosk logs 5 sensors every hour, but two of them are computed from the others: `s4 = s1 + s2`, and `s5 = 2·s3 − s1`. Their columns add no information. Store only what's needed:\n\n1. `rank(M)` computes the rank exactly (with `Fraction`).\n2. `compress(M)` returns `(basis_cols, C)`: the indices of the pivot columns, and $C$, the **nonzero rows of the RREF**. Then $M = B\\,C$, where $B$ is the matrix of pivot columns of $M$ (a *rank factorization*).\n3. `reconstruct(M, basis_cols, C)` rebuilds $M$ from $B$ and $C$, and `storage(M, r)` reports how many numbers are stored before ($mn$) and after ($r(m + n)$).\n\nFor a 6 × 5 log of rank 3 the saving is small, but for a year of hourly data (8,760 rows) it cuts storage by about 40%, and real logs with 100 correlated sensors save far more.",
            "initialCode": "from fractions import Fraction\n\ndef rref(M):\n    \"\"\"Reduced row echelon form and pivot columns (you wrote this in A1.3).\"\"\"\n    M = [[Fraction(v) for v in row] for row in M]\n    rows, cols = len(M), len(M[0])\n    pivots, pr = [], 0\n    for c in range(cols):\n        if pr == rows:\n            break\n        r = next((r for r in range(pr, rows) if M[r][c] != 0), None)\n        if r is None:\n            continue\n        M[pr], M[r] = M[r], M[pr]\n        p = M[pr][c]\n        M[pr] = [v / p for v in M[pr]]\n        for k in range(rows):\n            if k != pr and M[k][c] != 0:\n                f = M[k][c]\n                M[k] = [a - f * b for a, b in zip(M[k], M[pr])]\n        pivots.append(c)\n        pr += 1\n    return M, pivots\n\ndef rank(M):\n    # TODO: use rref\n    pass\n\ndef compress(M):\n    # TODO: return (pivot column indices, nonzero rows of the RREF)\n    pass\n\ndef reconstruct(M, basis_cols, C):\n    # TODO: B = columns basis_cols of M; return B @ C as a list of lists (plain loops are fine)\n    pass\n\ndef storage(M, r):\n    # TODO: return (m * n, r * (m + n))\n    pass\n\nLOG = [  # s1, s2, s3, s4 = s1 + s2, s5 = 2*s3 - s1\n    [20, 5, 3, 25, -14],\n    [22, 6, 4, 28, -14],\n    [21, 4, 6, 25, -9],\n    [25, 7, 2, 32, -21],\n    [24, 5, 5, 29, -14],\n    [23, 8, 1, 31, -21],\n]\nprint(rank(LOG), compress(LOG)[0])",
            "milestones": [
                {"id": "m1", "title": "Exact rank", "description": "`rank` is correct for full-rank, rank-deficient and wide matrices.",
                 "tests": "assert rank([[1, 2, 3], [2, 4, 6], [1, 0, 1]]) == 2\nassert rank([[1, 0], [0, 1]]) == 2\nassert rank([[0, 0], [0, 0]]) == 0\nassert rank([[1, 2, 0, 1], [2, 4, 1, 3], [1, 2, 1, 2]]) == 2\nassert rank([[2, 0], [1, 1], [0, 2], [2, 1], [1, 0]]) == 2\nLOG = [[20, 5, 3, 25, -14], [22, 6, 4, 28, -14], [21, 4, 6, 25, -9], [25, 7, 2, 32, -21], [24, 5, 5, 29, -14], [23, 8, 1, 31, -21]]\nassert rank(LOG) == 3, 'two of the five sensors are derived'"},
                {"id": "m2", "title": "Compress", "description": "`compress` returns the pivot columns and the nonzero RREF rows, which reveal how the derived sensors are built.",
                 "tests": "from fractions import Fraction as F\nLOG = [[20, 5, 3, 25, -14], [22, 6, 4, 28, -14], [21, 4, 6, 25, -9], [25, 7, 2, 32, -21], [24, 5, 5, 29, -14], [23, 8, 1, 31, -21]]\nbasis, C = compress(LOG)\nassert list(basis) == [0, 1, 2], 'sensors s1, s2, s3 form a basis of the column space'\nassert [[F(v) for v in r] for r in C] == [[1, 0, 0, 1, -1], [0, 1, 0, 1, 0], [0, 0, 1, 0, 2]], 'column 4 of C says s4 = s1 + s2; column 5 says s5 = -s1 + 2 s3'\nb2, C2 = compress([[1, 2], [2, 4]])\nassert list(b2) == [0] and [[F(v) for v in r] for r in C2] == [[1, 2]]"},
                {"id": "m3", "title": "Reconstruct and measure", "description": "`reconstruct` rebuilds the log exactly from $B$ and $C$, and `storage` reports the saving.",
                 "tests": "from fractions import Fraction as F\nLOG = [[20, 5, 3, 25, -14], [22, 6, 4, 28, -14], [21, 4, 6, 25, -9], [25, 7, 2, 32, -21], [24, 5, 5, 29, -14], [23, 8, 1, 31, -21]]\nbasis, C = compress(LOG)\nR = reconstruct(LOG, basis, C)\nassert [[F(v) for v in r] for r in R] == [[F(v) for v in r] for r in LOG], 'B @ C must equal the original log exactly'\nassert tuple(storage(LOG, 3)) == (30, 33), 'tiny table: no saving yet'\nbig = [[1, 2, 3, 3, 4]] * 8760\nassert tuple(storage(big, 3)) == (43800, 26295), 'a year of hourly data: about 40% less'\nM = [[1, 2, 3], [2, 4, 6], [1, 0, 1]]\nb, C3 = compress(M)\nassert [[F(v) for v in r] for r in reconstruct(M, b, C3)] == [[F(v) for v in r] for r in M]"},
            ],
            "tests": "",
        },
    },
}

chapter["stages"]["apply"]["tests"] = "\n".join(m["tests"] for m in chapter["stages"]["apply"]["milestones"])

# The log printed in the starter code / tests is the checked LOG
assert LOG == [[20, 5, 3, 25, -14], [22, 6, 4, 28, -14], [21, 4, 6, 25, -9], [25, 7, 2, 32, -21], [24, 5, 5, 29, -14], [23, 8, 1, 31, -21]]
assert (6 * 5, 3 * (6 + 5)) == (30, 33) and (8760 * 5, 3 * (8760 + 5)) == (43800, 26295)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(chapter, f, indent=2, ensure_ascii=False)
    f.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
