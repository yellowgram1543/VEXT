"""
Generates A1.3 "Gaussian Elimination" (MML ch. 2.3, written in our own words).

Run from the repo root:
    python3 scripts/content/linear-algebra/a1_3_gaussian.py

All row operations are simulated here with exact fractions, so every intermediate
matrix shown in the lesson is computed, not typed.
Check the result with scripts/content/verify_chapter.py.
"""
import json
import os
from fractions import Fraction as Fr

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "linear-algebra", "chapters", "03-gaussian-elimination.json")


# ---------------------------------------------------------------------------
# Exact row-operation helpers (row indices are 0-based, like the visualizer)
# ---------------------------------------------------------------------------
def mat(rows):
    return [[Fr(v) for v in r] for r in rows]


def apply(M, op):
    M = [r[:] for r in M]
    if op["op"] == "swap":
        M[op["a"]], M[op["b"]] = M[op["b"]], M[op["a"]]
    elif op["op"] == "scale":
        f = Fr(op["factor"])
        assert f != 0
        M[op["row"]] = [f * v for v in M[op["row"]]]
    elif op["op"] == "add":
        f = Fr(op["factor"])
        M[op["target"]] = [t + f * s for t, s in zip(M[op["target"]], M[op["source"]])]
    return M


def run_ops(M, ops):
    states = [M]
    for op in ops:
        states.append(apply(states[-1], op))
    return states


def rref(M):
    M = [r[:] for r in M]
    rows, cols = len(M), len(M[0])
    pr = 0
    for c in range(cols):
        piv = next((r for r in range(pr, rows) if M[r][c] != 0), None)
        if piv is None:
            continue
        M[pr], M[piv] = M[piv], M[pr]
        p = M[pr][c]
        M[pr] = [v / p for v in M[pr]]
        for r in range(rows):
            if r != pr and M[r][c] != 0:
                f = M[r][c]
                M[r] = [a - f * b for a, b in zip(M[r], M[pr])]
        pr += 1
        if pr == rows:
            break
    return M


def frac_tex(v):
    v = Fr(v)
    if v.denominator == 1:
        return str(v.numerator)
    sign = "-" if v < 0 else ""
    return f"{sign}\\tfrac{{{abs(v.numerator)}}}{{{v.denominator}}}"


def aug_tex(M, bar=True):
    n = len(M[0])
    spec = "c" * (n - 1) + ("|c" if bar else "c")
    body = " \\\\ ".join(" & ".join(frac_tex(v) for v in r) for r in M)
    return f"\\left[\\begin{{array}}{{{spec}}} {body} \\end{{array}}\\right]"


def ints(M):
    return [[int(v) if Fr(v).denominator == 1 else float(v) for v in r] for r in M]


def op_tex(op):
    if op["op"] == "swap":
        return f"R_{op['a'] + 1} \\leftrightarrow R_{op['b'] + 1}"
    if op["op"] == "scale":
        return f"R_{op['row'] + 1} \\leftarrow {frac_tex(op['factor'])}\\,R_{op['row'] + 1}"
    f = Fr(op["factor"])
    sign = "+" if f >= 0 else "-"
    coef = "" if abs(f) == 1 else frac_tex(abs(f))
    return f"R_{op['target'] + 1} \\leftarrow R_{op['target'] + 1} {sign} {coef}R_{op['source'] + 1}"


# ---------------------------------------------------------------------------
# Worked example 1: the furniture workshop from A1.1 -> (5, 3, 6)
# ---------------------------------------------------------------------------
WS = mat([[1, 2, 1, 17], [2, 4, 3, 40], [3, 2, 4, 45]])   # metal row first: pivot 1
WS_OPS = [
    {"op": "add", "target": 1, "source": 0, "factor": "-2"},
    {"op": "add", "target": 2, "source": 0, "factor": "-3"},
    {"op": "swap", "a": 1, "b": 2},
]
WS_STATES = run_ops(WS, WS_OPS)
assert WS_STATES[1] == mat([[1, 2, 1, 17], [0, 0, 1, 6], [3, 2, 4, 45]])
assert WS_STATES[2] == mat([[1, 2, 1, 17], [0, 0, 1, 6], [0, -4, 1, -6]])
assert WS_STATES[3] == mat([[1, 2, 1, 17], [0, -4, 1, -6], [0, 0, 1, 6]])     # row echelon form
WS_RREF_OPS = WS_OPS + [
    {"op": "scale", "row": 1, "factor": "-1/4"},
    {"op": "add", "target": 1, "source": 2, "factor": "1/4"},
    {"op": "add", "target": 0, "source": 2, "factor": "-1"},
    {"op": "add", "target": 0, "source": 1, "factor": "-2"},
]
WS_FULL = run_ops(WS, WS_RREF_OPS)
assert WS_FULL[-1] == mat([[1, 0, 0, 5], [0, 1, 0, 3], [0, 0, 1, 6]]) == rref(WS)

# ---------------------------------------------------------------------------
# Worked example 2: infinitely many solutions
#   x1 + 2x2 - x3 = 3,  2x1 + 4x2 + x3 = 9   ->  x = (4, 0, 1) + t(-2, 1, 0)
# ---------------------------------------------------------------------------
INF = mat([[1, 2, -1, 3], [2, 4, 1, 9]])
INF_OPS = [{"op": "add", "target": 1, "source": 0, "factor": "-2"},
           {"op": "scale", "row": 1, "factor": "1/3"},
           {"op": "add", "target": 0, "source": 1, "factor": "1"}]
INF_STATES = run_ops(INF, INF_OPS)
assert INF_STATES[1] == mat([[1, 2, -1, 3], [0, 0, 3, 3]])
assert INF_STATES[-1] == mat([[1, 2, 0, 4], [0, 0, 1, 1]]) == rref(INF)
A_inf = np.array([[1, 2, -1], [2, 4, 1]])
for t in (-3, 0, 2.5):
    assert np.allclose(A_inf @ (np.array([4, 0, 1]) + t * np.array([-2, 1, 0])), [3, 9])
assert np.allclose(A_inf @ [-2, 1, 0], 0)

# ---------------------------------------------------------------------------
# Worked example 3: no solution
# ---------------------------------------------------------------------------
NONE = mat([[1, 1, 1, 2], [1, 2, 3, 5], [2, 3, 4, 10]])
NONE_OPS = [{"op": "add", "target": 1, "source": 0, "factor": "-1"},
            {"op": "add", "target": 2, "source": 0, "factor": "-2"},
            {"op": "add", "target": 2, "source": 1, "factor": "-1"}]
NONE_STATES = run_ops(NONE, NONE_OPS)
assert NONE_STATES[-1] == mat([[1, 1, 1, 2], [0, 1, 2, 3], [0, 0, 0, 3]])

# ---------------------------------------------------------------------------
# Inverse with [A | I]: the chai matrix from A1.1/A1.2
# ---------------------------------------------------------------------------
CHAI_AI = mat([[3, 2, 1, 0], [1, 4, 0, 1]])
CHAI_OPS = [{"op": "swap", "a": 0, "b": 1},
            {"op": "add", "target": 1, "source": 0, "factor": "-3"},
            {"op": "scale", "row": 1, "factor": "-1/10"},
            {"op": "add", "target": 0, "source": 1, "factor": "-4"}]
CHAI_STATES = run_ops(CHAI_AI, CHAI_OPS)
assert CHAI_STATES[-1] == mat([[1, 0, "2/5", "-1/5"], [0, 1, "-1/10", "3/10"]]) == rref(CHAI_AI)
assert np.allclose(np.array([[float(v) for v in r[2:]] for r in CHAI_STATES[-1]]), np.linalg.inv([[3, 2], [1, 4]]))

# ---------------------------------------------------------------------------
# Reinforce: an example that needs a row swap (zero in the pivot position)
#   2x2 + x3 = 7, x1 + x2 + x3 = 6, 2x1 + x2 + 3x3 = 13  ->  (1, 2, 3)
# ---------------------------------------------------------------------------
SW = mat([[0, 2, 1, 7], [1, 1, 1, 6], [2, 1, 3, 13]])
SW_OPS = [{"op": "swap", "a": 0, "b": 1},
          {"op": "add", "target": 2, "source": 0, "factor": "-2"},
          {"op": "add", "target": 2, "source": 1, "factor": "1/2"}]
SW_STATES = run_ops(SW, SW_OPS)
assert SW_STATES[-1] == mat([[1, 1, 1, 6], [0, 2, 1, 7], [0, 0, "3/2", "9/2"]])
assert rref(SW) == mat([[1, 0, 0, 1], [0, 1, 0, 2], [0, 0, 1, 3]])

# Fill-step: R2 <- R2 - 2 R1 on [2, 4, 3 | 40] with R1 = [1, 2, 1 | 17]
assert [40 - 2 * 17] == [6]

# Quick checks / practice / quiz
assert rref(mat([[1, 2, 5], [3, 4, 11]])) == mat([[1, 0, 1], [0, 1, 2]])                      # pm-1
PM3 = mat([[1, 1, 1, 6], [0, 1, 2, 8], [1, 0, -1, -2]])
assert rref(PM3) == mat([[1, 0, -1, -2], [0, 1, 2, 8], [0, 0, 0, 0]])                          # pm-3 has a free variable!
PM3 = mat([[1, 1, 1, 6], [0, 1, 2, 8], [2, 0, 1, 5]])
assert round(np.linalg.det(np.array([[1, 1, 1], [0, 1, 2], [2, 0, 1]], float))) == 3
assert rref(PM3) == mat([[1, 0, 0, 1], [0, 1, 0, 2], [0, 0, 1, 3]])                            # pm-3 (fixed): x = (1, 2, 3)
assert np.allclose(np.linalg.inv([[1, 2], [3, 5]]), [[-5, 2], [3, -1]])                        # pm-4
# pm-5: x1 + x2 = 1, x1 + 2x2 = 3, 2x1 + 3x2 = k is consistent only for k = 4
for k in range(-10, 11):
    last = rref(mat([[1, 1, 1], [1, 2, 3], [2, 3, k]]))[-1]
    assert (last[-1] == 0) == (k == 4)
assert rref(mat([[1, 1, 2, 4], [2, 3, 5, 11]])) == mat([[1, 0, 1, 1], [0, 1, 1, 3]])            # q2
Q6 = mat([[1, 2, 0, 5], [0, 1, 1, 5], [1, 0, 1, 4]])
assert rref(Q6) == mat([[1, 0, 0, 1], [0, 1, 0, 2], [0, 0, 1, 3]])                             # q6
QC_FREE = [[1, 0, 2, 0, 1], [0, 1, -1, 0, 4], [0, 0, 0, 1, 2]]                                 # 4 unknowns + rhs
assert QC_FREE == [list(map(int, r)) for r in rref(mat(QC_FREE))]                               # already RREF, 1 free (x3)

# Debugging question: integer arrays silently truncate
_A = np.array([[2, 1], [1, 3]])
_A[1] = _A[1] - 0.5 * _A[0]
assert _A[1].tolist() == [0, 2]                      # should have been [0, 2.5]

# Code-trace: back substitution on the workshop's echelon form
TRACE_CODE = """# Echelon form: x1 + 2x2 + x3 = 17,  -4x2 + x3 = -6,  x3 = 6
x3 = 6
x2 = (-6 - x3) / -4
x1 = 17 - 2*x2 - x3
solution = (x1, x2, x3)"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": {k: v for k, v in ns.items()}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[-1]["vars"]["solution"] == (5.0, 3.0, 6)
TRACE[-1]["vars"]["solution"] = [5.0, 3.0, 6]            # JSON has no tuples
TRACE[1]["note"] = "The last row has one unknown: read it off."
TRACE[2]["note"] = "Row 2: -4x2 + x3 = -6, with x3 known."
TRACE[3]["note"] = "Row 1: every other unknown is known now."


def states_steps(states, ops, final_note):
    steps = [{"label": "Start", "content": "$$" + aug_tex(states[0]) + "$$"}]
    for op, st in zip(ops, states[1:]):
        steps.append({"label": "$" + op_tex(op) + "$", "content": "$$" + aug_tex(st) + "$$"})
    steps.append({"label": "Read the answer", "content": final_note})
    return steps


# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "la-gaussian",
    "slug": "03-gaussian-elimination",
    "title": "Gaussian Elimination",
    "glossary": [
        {"term": "elementary row operation", "definition": "One of three moves on the rows of a system that never change its solutions: swap two rows, multiply a row by a nonzero number, or add a multiple of one row to another."},
        {"term": "augmented matrix", "definition": "The coefficient matrix with the right-hand side attached as an extra column, written $[A \\mid \\mathbf{b}]$.", "latex": "[A \\mid \\mathbf{b}]"},
        {"term": "pivot", "definition": "The first nonzero entry of a row in row echelon form."},
        {"term": "row echelon form", "definition": "A staircase shape: zero rows at the bottom, and each row's pivot strictly to the right of the pivot in the row above."},
        {"term": "reduced row echelon form", "definition": "Row echelon form where every pivot is 1 and is the only nonzero entry in its column. Every matrix has exactly one."},
        {"term": "free variable", "definition": "An unknown whose column has no pivot. It can take any value, and the pivot (basic) variables are then determined by it."},
        {"term": "Gaussian elimination", "definition": "The algorithm that uses elementary row operations to bring a system into row echelon form, then solves it by back-substitution."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Substitution Doesn't Scale",
                 "content": "In chapter 1 you solved the furniture workshop's 3 × 3 system by substitution: isolate, plug in, simplify, repeat. It worked, but it needed some luck (an unknown happened to cancel) and a careful eye. Now imagine 1,000 unknowns, which is a small problem for a recommender system. Substitution has no fixed plan: which equation first? Which unknown? A computer needs a recipe that works the same way every time.\n\nThat recipe is **Gaussian elimination**. It turns any system into a staircase shape that can be solved from the bottom up, and it tells you along the way whether there are zero, one or infinitely many solutions."},
                {"id": "u-ops-idea", "type": "text",
                 "content": "**Three moves that never change the answer.** Take any system. You can:\n\n1. **Swap** two equations. (The order you list them in doesn't matter.)\n2. **Multiply** an equation by a **nonzero** number. ($x_1 + x_2 = 3$ and $2x_1 + 2x_2 = 6$ say the same thing.)\n3. **Add a multiple** of one equation to another. (If two equations are both true, their sum is true too.)\n\nEach move can be **undone** by another move of the same kind: swap back, divide by the same number, subtract the same multiple. So no solution is ever lost or gained. The new system has exactly the same [[solution set]] as the old one."},
                {"id": "u-def-ops", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Elementary row operations)",
                          "body": "The three [[elementary row operation]]s on a system (or on its matrix) are:\n\n- **Swap** rows $i$ and $j$: $R_i \\leftrightarrow R_j$\n- **Scale** row $i$ by a number $\\lambda \\neq 0$: $R_i \\leftarrow \\lambda R_i$\n- **Replace** row $i$ by itself plus $\\lambda$ times row $j$ ($j \\neq i$): $R_i \\leftarrow R_i + \\lambda R_j$\n\nSystems connected by these operations are **equivalent**: they have identical solution sets."}},
                {"id": "u-augmented", "type": "text",
                 "content": "**Drop the letters.** Row operations only ever touch the numbers, so we stop writing $x_1, x_2, x_3$ and work on the [[augmented matrix]] $[A \\mid \\mathbf{b}]$: the coefficient matrix with the right-hand side attached after a bar. The workshop system (with the metal equation listed first)\n\n$$\\begin{aligned} x_1 + 2x_2 + x_3 &= 17 \\\\ 2x_1 + 4x_2 + 3x_3 &= 40 \\\\ 3x_1 + 2x_2 + 4x_3 &= 45 \\end{aligned} \\quad \\text{becomes} \\quad " + aug_tex(WS) + ".$$\n\nEach row is one equation; the bar stands for \"=\"."},
                {"id": "u-qc-augmented", "type": "quick-check",
                 "data": {"question": "Write the augmented matrix of $\\;2x_1 - x_2 = 5,\\;\\; x_1 + 3x_2 = -1$.",
                          "format": "matrix", "rows": 2, "cols": 3, "answer": [[2, -1, 5], [1, 3, -1]],
                          "explanation": "One row per equation: the coefficients, then the right-hand side."}},
                {"id": "u-def-ref", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Row echelon form)",
                          "body": "A matrix is in **[[row echelon form]]** (REF) when:\n\n1. all rows of zeros are at the bottom, and\n2. the first nonzero entry of each row, its **[[pivot]]**, is strictly to the right of the pivot in the row above.\n\nThe pivots form a staircase going down and to the right:\n\n$$\\left[\\begin{array}{cccc|c} \\boxed{2} & 1 & 0 & 3 & 1 \\\\ 0 & \\boxed{5} & -1 & 0 & 2 \\\\ 0 & 0 & 0 & \\boxed{4} & 8 \\\\ 0 & 0 & 0 & 0 & 0 \\end{array}\\right]$$"}},
                {"id": "u-qc-ref", "type": "quick-check",
                 "data": {"question": "Which matrix is in row echelon form?",
                          "format": "choice",
                          "options": ["$\\begin{bmatrix} 1 & 2 & 3 \\\\ 0 & 0 & 1 \\\\ 0 & 1 & 4 \\end{bmatrix}$",
                                      "$\\begin{bmatrix} 1 & 2 & 3 \\\\ 0 & 4 & 1 \\\\ 0 & 0 & 7 \\end{bmatrix}$",
                                      "$\\begin{bmatrix} 0 & 0 & 0 \\\\ 1 & 2 & 3 \\\\ 0 & 1 & 4 \\end{bmatrix}$",
                                      "$\\begin{bmatrix} 1 & 2 & 3 \\\\ 2 & 4 & 1 \\\\ 0 & 0 & 7 \\end{bmatrix}$"],
                          "answer": 1,
                          "explanation": "Pivots 1, 4, 7 step down and to the right. In the first, row 3's pivot is *left* of row 2's; in the third, a zero row is on top; in the fourth, row 2 still has a nonzero entry under row 1's pivot."}},
                {"id": "u-we-workshop", "type": "worked-example", "title": "Elimination on the workshop system",
                 "data": states_steps(WS_STATES, WS_OPS,
                                      "This is row echelon form. Read it from the bottom: $x_3 = 6$; then $-4x_2 + 6 = -6$, so $x_2 = 3$; then $x_1 + 6 + 6 = 17$, so $x_1 = 5$. This is **back-substitution**, and it gives the same answer as chapter 1, with no cleverness needed."),
                 "meta": {"insight": "The plan never changes: use the pivot in each column to make every entry **below** it zero, move one row down and one column right, and repeat. Swap rows when a pivot position holds a 0."}},
                {"id": "u-viz-workshop", "type": "visualizer", "title": "Step through it: all the way to reduced form",
                 "data": {"lens": "row-reduction", "visualizerData": {
                     "matrix": ints(WS), "augmented": True, "mode": "guided", "steps": WS_RREF_OPS,
                     "instructions": "Press Next to apply one row operation at a time. The first three steps reach row echelon form; the last four clear the entries above each pivot too."}}},
                {"id": "u-def-rref", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Reduced row echelon form)",
                          "body": "A matrix is in **[[reduced row echelon form]]** (RREF) when it is in row echelon form, **every pivot is 1**, and **each pivot is the only nonzero entry in its column**. The workshop system ends as\n\n$$" + aug_tex(WS_FULL[-1]) + ",$$\n\nwhich *is* the answer: $x_1 = 5,\\; x_2 = 3,\\; x_3 = 6$. Going all the way to RREF is called **Gauss–Jordan elimination**. A useful fact: whatever row operations you choose, every matrix has **exactly one** RREF."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: one row operation",
                 "data": {"steps": [
                     {"content": "Row 1 is $[\\,1 \\;\\; 2 \\;\\; 1 \\mid 17\\,]$ and row 2 is $[\\,2 \\;\\; 4 \\;\\; 3 \\mid 40\\,]$. Apply $R_2 \\leftarrow R_2 - 2R_1$."},
                     {"content": "First three entries: $2 - 2 = 0,\\; 4 - 4 = 0,\\; 3 - 2 = 1$."},
                     {"blank": True, "prompt": "Right-hand side: $40 - 2 \\cdot 17 = \\;?$", "format": "numeric", "answer": "6"},
                     {"content": "New row 2: $[\\,0 \\;\\; 0 \\;\\; 1 \\mid 6\\,]$, i.e. $x_3 = 6$."}],
                     "explanation": "$40 - 34 = 6$. The row operation applies to the **whole** row, including the right-hand side. Forgetting the last column is the most common elimination mistake."}},
                {"id": "u-free-vars", "type": "text",
                 "content": "**When some columns have no pivot.** Not every column of $A$ ends up with a pivot. The unknowns whose columns **have** a pivot are **basic variables**; the rest are **[[free variable]]s**. A free variable can be anything you like, and the basic variables then adjust to keep every equation true. One free variable gives a line of solutions, two give a plane, and so on."},
                {"id": "u-we-infinite", "type": "worked-example", "title": "Infinitely many solutions",
                 "data": [{"label": "The system", "content": "$x_1 + 2x_2 - x_3 = 3,\\quad 2x_1 + 4x_2 + x_3 = 9$"}]
                 + states_steps(INF_STATES, INF_OPS, "")[0:4]
                 + [{"label": "Find the pivots", "content": "Pivots are in columns 1 and 3, so $x_1, x_3$ are basic and **$x_2$ is free**. Call it $x_2 = t$."},
                    {"label": "Solve for the basic variables", "content": "Row 2: $x_3 = 1$. Row 1: $x_1 + 2t = 4$, so $x_1 = 4 - 2t$."},
                    {"label": "Write the general solution", "content": "$$\\mathbf{x} = \\begin{bmatrix} 4 - 2t \\\\ t \\\\ 1 \\end{bmatrix} = \\underbrace{\\begin{bmatrix} 4 \\\\ 0 \\\\ 1 \\end{bmatrix}}_{\\text{particular}} + t\\underbrace{\\begin{bmatrix} -2 \\\\ 1 \\\\ 0 \\end{bmatrix}}_{\\text{solves } A\\mathbf{x} = \\mathbf{0}}, \\quad t \\in \\mathbb{R}.$$"}],
                 "meta": {"insight": "Check with $t = 0$: $(4, 0, 1)$ gives $4 + 0 - 1 = 3$ ✓ and $8 + 0 + 1 = 9$ ✓. Every value of $t$ gives another solution: a whole line of them."}},
                {"id": "u-general-solution", "type": "callout",
                 "data": {"variant": "key-idea", "label": "General solution = particular + homogeneous",
                          "body": "Every solution of $A\\mathbf{x} = \\mathbf{b}$ has the form\n\n$$\\mathbf{x} = \\mathbf{x}_p + \\mathbf{x}_h,$$\n\nwhere $\\mathbf{x}_p$ is **one** particular solution and $\\mathbf{x}_h$ is any solution of the **homogeneous** system $A\\mathbf{x} = \\mathbf{0}$. Each free variable contributes one direction to $\\mathbf{x}_h$. Why: if $A\\mathbf{x}_p = \\mathbf{b}$ and $A\\mathbf{x}_h = \\mathbf{0}$, then $A(\\mathbf{x}_p + \\mathbf{x}_h) = \\mathbf{b} + \\mathbf{0} = \\mathbf{b}$. You'll meet this \"point plus directions\" shape again as affine spaces in chapter 8."}},
                {"id": "u-we-none", "type": "worked-example", "title": "No solution",
                 "data": [{"label": "The system", "content": "$x_1 + x_2 + x_3 = 2,\\quad x_1 + 2x_2 + 3x_3 = 5,\\quad 2x_1 + 3x_2 + 4x_3 = 10$"}]
                 + states_steps(NONE_STATES, NONE_OPS, "")[0:4]
                 + [{"label": "Read the last row", "content": "$[\\,0 \\;\\; 0 \\;\\; 0 \\mid 3\\,]$ means $0x_1 + 0x_2 + 0x_3 = 3$, that is, $0 = 3$. Impossible. The system is **inconsistent**: no solution at all."}],
                 "meta": {"insight": "Elimination exposed a hidden contradiction: equation 3 says the sum of the first two equations equals 10, but those two sum to 7."}},
                {"id": "u-read-ref", "type": "comparison",
                 "data": {"headers": ["After elimination you see…", "Meaning", "Solutions"],
                          "items": [
                              ["a row $[\\,0 \\; \\cdots \\; 0 \\mid c\\,]$ with $c \\neq 0$", "an equation $0 = c$: a contradiction", "**none**"],
                              ["no contradiction, and every column of $A$ has a pivot", "no free variables", "**exactly one**"],
                              ["no contradiction, but some column of $A$ has no pivot", "at least one free variable", "**infinitely many**"],
                              ["a row $[\\,0 \\; \\cdots \\; 0 \\mid 0\\,]$", "$0 = 0$: that equation was redundant", "doesn't decide anything by itself"]]}},
                {"id": "u-qc-free", "type": "quick-check",
                 "data": {"question": "This augmented matrix is already in RREF. How many free variables does the system have?\n\n$$" + aug_tex(mat(QC_FREE)) + "$$",
                          "format": "numeric", "answer": "1",
                          "explanation": "There are 4 unknowns; pivots sit in columns 1, 2 and 4, so only $x_3$ (column 3) is free. No row reads $0 = c$, so there are infinitely many solutions, a line."}},
                {"id": "u-inverse", "type": "text",
                 "content": "**Bonus: computing an inverse.** To find $A^{-1}$, row-reduce $A$ with the identity attached:\n\n$$[\\,A \\mid I\\,] \\;\\longrightarrow\\; [\\,I \\mid A^{-1}\\,].$$\n\nWhy it works: the row operations that turn $A$ into $I$, applied to $I$, build exactly the matrix that undoes $A$. If the left side can't become $I$ (a row of zeros appears), $A$ is not invertible. For the chai matrix:\n\n$$" + aug_tex(CHAI_AI) + " \\longrightarrow " + aug_tex(CHAI_STATES[-1]) + "$$\n\nThe right half is $\\tfrac{1}{10}\\begin{bmatrix} 4 & -2 \\\\ -1 & 3 \\end{bmatrix}$, the same inverse the $2 \\times 2$ formula gave in chapter 2. But this method works for any size."},
                {"id": "u-viz-inverse", "type": "visualizer", "title": "Your turn: invert the chai matrix yourself",
                 "data": {"lens": "row-reduction", "visualizerData": {
                     "matrix": ints(CHAI_AI), "augmented": False, "mode": "free",
                     "instructions": "Use row operations to turn the left 2 × 2 block into the identity. A good start: swap the rows so the top-left entry is 1. When the left block is I, the right block is the inverse."}}},
                {"id": "u-pitfall", "type": "pitfall",
                 "meta": {"misconception": "Any operation on rows is fine, like multiplying a row by 0, or adding a row to itself, or doing the same things to columns.",
                          "correction": "Multiplying by 0 erases an equation, and that can't be undone, so it can add solutions that aren't real. $R_i \\leftarrow R_i + \\lambda R_i$ is just scaling (and with $\\lambda = -1$, it's multiplying by 0). Column operations mix up the **unknowns**, not the equations, so they change the solution. Stick to the three moves on **rows**."}},
                {"id": "u-deeper-numerics", "type": "go-deeper", "title": "How computers really do it",
                 "content": "For an $n \\times n$ system, elimination needs about $\\tfrac{2}{3}n^3$ arithmetic operations: 1,000 unknowns is under a billion, a fraction of a second. Real libraries add two refinements. **Partial pivoting**: in each column they swap up the row with the *largest* entry, because dividing by tiny pivots blows up rounding errors. **LU factorization**: they record the elimination steps as matrices $A = LU$ (lower × upper triangular) so a second right-hand side $\\mathbf{b}$ costs only $O(n^2)$. `np.linalg.solve` is exactly this. For huge sparse systems (millions of unknowns, mostly zeros), iterative methods such as conjugate gradients take over.",
                 "data": {"level": "optional"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "Training linear regression exactly means solving the **normal equations** $X^\\top X\\,\\mathbf{w} = X^\\top \\mathbf{y}$, a square system you solve by elimination (or its cousin, Cholesky factorization). When a column of your data is a combination of others, say \"price in rupees\" and \"price in thousands of rupees\", elimination produces a row of zeros and a free variable: the model has infinitely many equally good weight vectors. That's the textbook symptom of **multicollinearity**, and it's why chapter 6 (rank) and regularization matter."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "Swapping rows, scaling a row by a nonzero number, and adding a multiple of one row to another never change the solution set.",
                     "Work on the augmented matrix $[A \\mid \\mathbf{b}]$; every operation applies to the whole row.",
                     "Gaussian elimination reaches row echelon form (a staircase of pivots); back-substitution then solves from the bottom up.",
                     "A row $[0 \\cdots 0 \\mid c]$ with $c \\neq 0$ means no solution. Otherwise, columns without pivots are free variables (infinitely many solutions); no free variables means one solution.",
                     "General solution = one particular solution + every solution of $A\\mathbf{x} = \\mathbf{0}$.",
                     "Row-reducing $[A \\mid I]$ to $[I \\mid A^{-1}]$ computes the inverse."],
                     "formulas": ["[A \\mid \\mathbf{b}] \\xrightarrow{\\text{row ops}} \\text{REF} \\xrightarrow{\\text{back-substitute}} \\mathbf{x}",
                                  "\\mathbf{x} = \\mathbf{x}_p + \\mathbf{x}_h, \\quad A\\mathbf{x}_h = \\mathbf{0}",
                                  "[A \\mid I] \\to [I \\mid A^{-1}]"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-we-swap", "type": "worked-example", "title": "When the pivot position holds a zero",
                 "data": [{"label": "The system", "content": "$2x_2 + x_3 = 7,\\quad x_1 + x_2 + x_3 = 6,\\quad 2x_1 + x_2 + 3x_3 = 13$"}]
                 + states_steps(SW_STATES, SW_OPS,
                                "Back-substitute: $\\tfrac{3}{2}x_3 = \\tfrac{9}{2}$ gives $x_3 = 3$; $2x_2 + 3 = 7$ gives $x_2 = 2$; $x_1 + 2 + 3 = 6$ gives $x_1 = 1$. So $\\mathbf{x} = (1, 2, 3)$."),
                 "meta": {"insight": "Row 1 started with a 0, which can't be a pivot, so we swapped. Fractions appear naturally; don't round them mid-way."}},
                {"id": "r-viz-swap", "type": "visualizer", "title": "Replay it",
                 "data": {"lens": "row-reduction", "visualizerData": {
                     "matrix": ints(SW), "augmented": True, "mode": "guided", "steps": SW_OPS}}},
                {"id": "r-trace", "type": "code-trace", "title": "Back-substitution, line by line",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 2, "variable": "x2", "answer": "3.0"}]}},
                {"id": "r-code-exact", "type": "runnable-code", "title": "Exact elimination with Python fractions",
                 "data": {"code": "from fractions import Fraction as F\n\n# [A | b] for 2x2 + x3 = 7, x1 + x2 + x3 = 6, 2x1 + x2 + 3x3 = 13\nM = [[F(0), F(2), F(1), F(7)],\n     [F(1), F(1), F(1), F(6)],\n     [F(2), F(1), F(3), F(13)]]\n\ndef show(M):\n    for row in M:\n        print('  '.join(f'{str(v):>4}' for v in row))\n    print()\n\nM[0], M[1] = M[1], M[0]                            # R1 <-> R2\nM[2] = [a - 2 * b for a, b in zip(M[2], M[0])]     # R3 <- R3 - 2 R1\nM[2] = [a + F(1, 2) * b for a, b in zip(M[2], M[1])]  # R3 <- R3 + 1/2 R2\nshow(M)\n\n# Back-substitution\nx3 = M[2][3] / M[2][2]\nx2 = (M[1][3] - M[1][2] * x3) / M[1][1]\nx1 = M[0][3] - M[0][1] * x2 - M[0][2] * x3\nprint(x1, x2, x3)",
                          "editable": True, "packages": [],
                          "expectedOutput": "   1     1     1     6\n   0     2     1     7\n   0     0   3/2   9/2\n\n1 2 3"}},
                {"id": "r-code-numpy", "type": "runnable-code", "title": "Same answers, the fast way",
                 "data": {"code": "import numpy as np\n\nA = np.array([[0, 2, 1], [1, 1, 1], [2, 1, 3]], dtype=float)\nb = np.array([7, 6, 13], dtype=float)\nprint(np.linalg.solve(A, b))      # Gaussian elimination (LU) under the hood\n\nC = np.array([[3, 2], [1, 4]], dtype=float)\nprint(np.linalg.inv(C) * 10)      # the chai inverse, times 10",
                          "editable": True, "packages": ["numpy"],
                          "expectedOutput": "[1. 2. 3.]\n[[ 4. -2.]\n [-1.  3.]]"}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the mistake",
                 "data": {"mode": "math",
                          "lines": ["Start: $\\left[\\begin{array}{cc|c} 1 & 3 & 5 \\\\ 2 & 7 & 12 \\end{array}\\right]$",
                                    "$R_2 \\leftarrow R_2 - 2R_1$: $\\left[\\begin{array}{cc|c} 1 & 3 & 5 \\\\ 0 & 1 & 12 \\end{array}\\right]$",
                                    "So $x_2 = 12$.",
                                    "Then $x_1 = 5 - 3 \\cdot 12 = -31$."],
                          "errorLine": 1,
                          "explanation": "The right-hand side wasn't updated: $12 - 2 \\cdot 5 = 2$, not 12. Correctly $x_2 = 2$ and $x_1 = 5 - 6 = -1$. Check: $-1 + 6 = 5$ ✓, $-2 + 14 = 12$ ✓."}},
                {"id": "r-order", "type": "drag-order", "title": "Order the steps of Gaussian elimination",
                 "data": {"items": ["Write the augmented matrix $[A \\mid \\mathbf{b}]$",
                                    "In the current column, make sure the pivot position is nonzero (swap if needed)",
                                    "Add multiples of the pivot row to zero out every entry below the pivot",
                                    "Move one row down and one column right; repeat until row echelon form",
                                    "Check for a row $[0 \\cdots 0 \\mid c]$, $c \\neq 0$",
                                    "Back-substitute from the bottom row up"],
                          "correctOrder": [0, 1, 2, 3, 4, 5],
                          "explanation": "Set up, then for each column: pivot, eliminate below, move on. Check consistency before solving."}},
                {"id": "r-matching", "type": "matching", "title": "What does this row tell you?",
                 "data": {"left": ["$[\\,0 \\;\\; 0 \\;\\; 0 \\mid 4\\,]$", "$[\\,0 \\;\\; 0 \\;\\; 0 \\mid 0\\,]$", "$[\\,0 \\;\\; 0 \\;\\; 1 \\mid 4\\,]$", "a column of $A$ with no pivot"],
                          "right": ["No solution: it says $0 = 4$", "A redundant equation", "$x_3 = 4$", "A free variable"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3]],
                          "explanation": "Only a zero row with a nonzero right-hand side is a contradiction; a fully zero row is harmless."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "The three elementary row operations", "back": "Swap two rows; scale a row by a nonzero number; add a multiple of one row to another."},
                     {"front": "Why don't row operations change the solutions?", "back": "Each one can be undone by another row operation, so nothing is lost or gained."},
                     {"front": "Pivot", "back": "The first nonzero entry of a row in echelon form."},
                     {"front": "RREF", "back": "Echelon form where every pivot is 1 and is the only nonzero entry in its column."},
                     {"front": "Free variable", "back": "An unknown whose column has no pivot; it can take any value."},
                     {"front": "How to compute $A^{-1}$ by elimination", "back": "Row-reduce $[A \\mid I]$ to $[I \\mid A^{-1}]$."}]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "help",
                 "instruction": "A $3 \\times 5$ system (3 equations, 5 unknowns) has no contradiction after elimination. What is the **smallest** possible number of free variables, and why?",
                 "solution": "At least 2. There are at most 3 pivots (one per row), so at least $5 - 3 = 2$ columns have no pivot. A consistent system with more unknowns than equations always has infinitely many solutions."},
                {"id": "r-p2", "iconName": "calculator",
                 "instruction": "Solve $x_1 - x_2 = 1,\\; 2x_1 + x_2 = 8$ using row operations on the augmented matrix.",
                 "solution": "$R_2 \\leftarrow R_2 - 2R_1$ gives $[\\,0 \\;\\; 3 \\mid 6\\,]$, so $x_2 = 2$, then $x_1 = 3$."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "Why can't you multiply a row by 0 during elimination?",
                 "solution": "It deletes the equation, and you can't get it back (no row operation undoes it). The new system can have solutions the original didn't have."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-matrix",
                     "question": "Bring $\\left[\\begin{array}{cc|c} 1 & 2 & 5 \\\\ 3 & 4 & 11 \\end{array}\\right]$ to reduced row echelon form.",
                     "rows": 2, "cols": 3, "answer": [[1, 0, 1], [0, 1, 2]],
                     "hint": "$R_2 \\leftarrow R_2 - 3R_1$, then scale row 2, then clear above its pivot."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "A system has 4 unknowns. After elimination the augmented matrix has 2 pivots (both in $A$'s columns) and no contradictory row. How many free variables are there?",
                     "answer": "2", "hint": "Free variables = unknowns − pivots."},
                    {"id": "pm-3", "type": "math-matrix",
                     "question": "Solve by elimination: $x_1 + x_2 + x_3 = 6,\\; x_2 + 2x_3 = 8,\\; 2x_1 + x_3 = 5$. Enter $\\mathbf{x}$ as a column.",
                     "rows": 3, "cols": 1, "answer": [[1], [2], [3]],
                     "hint": "Start with $R_3 \\leftarrow R_3 - 2R_1$."},
                    {"id": "pm-4", "type": "math-matrix",
                     "question": "Use $[A \\mid I] \\to [I \\mid A^{-1}]$ to invert $A = \\begin{bmatrix} 1 & 2 \\\\ 3 & 5 \\end{bmatrix}$.",
                     "rows": 2, "cols": 2, "answer": [[-5, 2], [3, -1]],
                     "hint": "$R_2 \\leftarrow R_2 - 3R_1$ gives a pivot of $-1$ in row 2."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "For which value of $k$ does $x_1 + x_2 = 1,\\; x_1 + 2x_2 = 3,\\; 2x_1 + 3x_2 = k$ have a solution?",
                     "answer": "4", "hint": "Eliminate and look at the last row: it reads $0 = k - (\\text{something})$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `back_substitute(U, c)` that solves $U\\mathbf{x} = \\mathbf{c}$ when `U` is **upper triangular** with nonzero diagonal (the result of Gaussian elimination). Work from the last row up. Return a NumPy array.",
                     "initialCode": "import numpy as np\n\ndef back_substitute(U, c):\n    n = len(c)\n    x = np.zeros(n)\n    # TODO: for i = n-1 down to 0:\n    #   x[i] = (c[i] - sum of U[i][j] * x[j] for j > i) / U[i][i]\n    return x\n\nU = np.array([[1, 2, 1], [0, -4, 1], [0, 0, 1]], dtype=float)\nprint(back_substitute(U, np.array([17, -6, 6], dtype=float)))",
                     "solution": "import numpy as np\n\ndef back_substitute(U, c):\n    n = len(c)\n    x = np.zeros(n)\n    for i in range(n - 1, -1, -1):\n        x[i] = (c[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]\n    return x\n\nU = np.array([[1, 2, 1], [0, -4, 1], [0, 0, 1]], dtype=float)\nprint(back_substitute(U, np.array([17, -6, 6], dtype=float)))",
                     "expected": "[5. 3. 6.]",
                     "tests": "import numpy as np\nU = np.array([[1, 2, 1], [0, -4, 1], [0, 0, 1]], dtype=float)\nassert np.allclose(back_substitute(U, np.array([17, -6, 6.0])), [5, 3, 6]), 'the workshop echelon form'\nU2 = np.array([[1, 1, 1], [0, 2, 1], [0, 0, 1.5]])\nassert np.allclose(back_substitute(U2, np.array([6, 7, 4.5])), [1, 2, 3]), 'the row-swap example'\nrng = np.random.default_rng(3)\nfor n in (1, 2, 5, 8):\n    T = np.triu(rng.normal(size=(n, n))) + 3 * np.eye(n)\n    x_true = rng.normal(size=n)\n    assert np.allclose(back_substitute(T, T @ x_true), x_true), f'random {n}x{n} upper-triangular system'",
                     "hints": ["Loop `for i in range(n - 1, -1, -1)` goes from the last row to the first.", "The already-solved part is `U[i, i+1:] @ x[i+1:]`.", "Divide by the pivot `U[i, i]`."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `is_rref(M)` that returns `True` if the matrix (a list of lists of numbers) is in **reduced** row echelon form: zero rows at the bottom, pivots stepping strictly right, every pivot equal to 1, and every other entry in a pivot's column equal to 0.",
                     "initialCode": "def is_rref(M):\n    last_pivot_col = -1\n    seen_zero_row = False\n    for row in M:\n        # TODO 1: find the first nonzero entry of the row (its pivot column), or None\n        # TODO 2: a nonzero row after a zero row -> False\n        # TODO 3: pivot must be 1 and strictly right of the previous pivot\n        # TODO 4: every other row must have 0 in this pivot's column\n        pass\n    return True\n\nprint(is_rref([[1, 0, 2], [0, 1, 3]]), is_rref([[1, 2, 0], [0, 1, 3]]))",
                     "solution": "def is_rref(M):\n    last_pivot_col = -1\n    seen_zero_row = False\n    for i, row in enumerate(M):\n        pivot = next((j for j, v in enumerate(row) if v != 0), None)\n        if pivot is None:\n            seen_zero_row = True\n            continue\n        if seen_zero_row:\n            return False\n        if row[pivot] != 1 or pivot <= last_pivot_col:\n            return False\n        if any(M[k][pivot] != 0 for k in range(len(M)) if k != i):\n            return False\n        last_pivot_col = pivot\n    return True\n\nprint(is_rref([[1, 0, 2], [0, 1, 3]]), is_rref([[1, 2, 0], [0, 1, 3]]))",
                     "expected": "True False",
                     "tests": "assert is_rref([[1, 0, 2], [0, 1, 3]]) is True\nassert is_rref([[1, 2, 0], [0, 1, 3]]) is False, 'the 2 above the second pivot must be cleared'\nassert is_rref([[1, 0, 0, 5], [0, 1, 0, 3], [0, 0, 1, 6]]) is True, 'the workshop RREF'\nassert is_rref([[1, 2, 0, 4], [0, 0, 1, 1]]) is True, 'free variable x2 is fine'\nassert is_rref([[2, 0], [0, 1]]) is False, 'pivots must be 1'\nassert is_rref([[0, 1], [1, 0]]) is False, 'pivots must step to the right'\nassert is_rref([[0, 0], [1, 0]]) is False, 'zero rows go at the bottom'\nassert is_rref([[1, 0], [0, 0]]) is True\nassert is_rref([[0, 0, 0]]) is True",
                     "hints": ["`next((j for j, v in enumerate(row) if v != 0), None)` finds the pivot column.", "Track the previous pivot's column to check the staircase.", "Return `False` as soon as any rule breaks."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Which of these is **not** an elementary row operation?",
                     "options": ["Swap rows 1 and 3", "Multiply row 2 by $-\\tfrac{1}{2}$", "Add 4 times row 1 to row 2", "Multiply row 2 by 0"], "correctAnswer": 3,
                     "explanation": "Scaling must use a nonzero number; multiplying by 0 can't be undone."},
                    {"id": "pcon-2", "question": "After elimination you get a row $[\\,0 \\;\\; 0 \\;\\; 0 \\mid 0\\,]$ and no other unusual rows. What does it tell you?",
                     "options": ["The system has no solution", "One equation was redundant (a combination of the others)", "The solution is $\\mathbf{x} = \\mathbf{0}$", "The system has exactly one solution"], "correctAnswer": 1,
                     "explanation": "$0 = 0$ is always true. It means that equation added no new information. Whether there are free variables depends on the pivots."},
                    {"id": "pcon-3", "question": "A **square** system's reduced row echelon form has a pivot in every column. What can you say?",
                     "options": ["Exactly one solution, and $A$ is invertible", "Infinitely many solutions", "No solution", "Nothing without more information"], "correctAnswer": 0,
                     "explanation": "A pivot in every column means no free variables and no room for a contradiction; the left block is $I$, which is also exactly when $A^{-1}$ exists."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "mcq", "dimension": "Theory",
             "question": "Why do elementary row operations never change the solution set?",
             "options": ["Because they only change the right-hand side", "Because each one can be undone by another row operation", "Because they keep the determinant the same", "Because they only work on square systems"], "correctAnswer": 1,
             "explanation": "Every solution of the old system solves the new one, and since the step can be reversed, every solution of the new system solves the old one."},
            {"id": "q2", "type": "matrix", "dimension": "Numerical", "rows": 2, "cols": 4,
             "question": "Find the reduced row echelon form of $\\left[\\begin{array}{ccc|c} 1 & 1 & 2 & 4 \\\\ 2 & 3 & 5 & 11 \\end{array}\\right]$.",
             "correctAnswer": [[1, 0, 1, 1], [0, 1, 1, 3]],
             "explanation": "$R_2 \\leftarrow R_2 - 2R_1$ gives $[0 \\; 1 \\; 1 \\mid 3]$; then $R_1 \\leftarrow R_1 - R_2$ gives $[1 \\; 0 \\; 1 \\mid 1]$."},
            {"id": "q3", "type": "numerical", "dimension": "Theory",
             "question": "A consistent system has 3 equations and 5 unknowns, and elimination finds 3 pivots. How many free variables are there?",
             "correctAnswer": "2",
             "explanation": "Unknowns − pivots $= 5 - 3 = 2$."},
            {"id": "q4", "type": "multi-select", "dimension": "Theory",
             "question": "Which final rows (after elimination) mean the system has **no** solution? (Select all.)",
             "options": ["$[\\,0 \\;\\; 0 \\;\\; 0 \\mid 7\\,]$", "$[\\,0 \\;\\; 0 \\;\\; 0 \\mid 0\\,]$", "$[\\,0 \\;\\; 0 \\;\\; 2 \\mid 0\\,]$", "$[\\,0 \\;\\; 0 \\;\\; 0 \\mid -1\\,]$"],
             "correctAnswer": [0, 3],
             "explanation": "Only zero rows with a nonzero right-hand side are contradictions ($0 = 7$, $0 = -1$). $[0\\,0\\,2 \\mid 0]$ just says $x_3 = 0$."},
            {"id": "q5", "type": "matrix", "dimension": "Numerical", "rows": 3, "cols": 1,
             "question": "Solve $x_1 + 2x_2 = 5,\\; x_2 + x_3 = 5,\\; x_1 + x_3 = 4$. Enter $\\mathbf{x}$ as a column.",
             "correctAnswer": [[1], [2], [3]],
             "explanation": "$R_3 \\leftarrow R_3 - R_1$ gives $[0 \\; {-2} \\; 1 \\mid -1]$; $R_3 \\leftarrow R_3 + 2R_2$ gives $[0 \\; 0 \\; 3 \\mid 9]$, so $x_3 = 3$, $x_2 = 2$, $x_1 = 1$."},
            {"id": "q6", "type": "true-false", "dimension": "Theory",
             "question": "Two people row-reduce the same matrix using different sequences of row operations. They always end with the same **reduced** row echelon form.",
             "options": ["True", "False"], "correctAnswer": 0,
             "explanation": "True: the RREF of a matrix is unique. (Ordinary row echelon forms are not unique, which is one reason RREF is useful.)"},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This elimination step should turn row 2 into `[0, 2.5]`, but it prints `[0 2]`. Why?",
             "code": "import numpy as np\nA = np.array([[2, 1], [1, 3]])\nA[1] = A[1] - 0.5 * A[0]\nprint(A[1])   # [0 2] ?!",
             "options": ["`0.5 * A[0]` should be `A[0] / 2`", "`A` is an integer array, so the result 2.5 is truncated to 2 when stored back", "Row indices start at 1 in NumPy", "The pivot should have been 1 first"], "correctAnswer": 1,
             "explanation": "`np.array([[2, 1], [1, 3]])` has an integer dtype. Writing floats back into it silently truncates them. Create it with `dtype=float`. This bug is common in hand-written elimination code."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "Your dataset has columns `price_in_rupees` and `price_in_thousands` (the second is the first divided by 1,000). When you solve for regression weights, elimination produces a zero row and a free variable. What does that mean for the model?",
             "options": ["The data has a bug and can't be used", "Infinitely many weight vectors fit equally well, because the two columns carry the same information", "The model will have exactly one best solution", "Elimination failed and should be run again"], "correctAnswer": 1,
             "explanation": "One column is a multiple of another, so weight can be shifted between them without changing any prediction. Removing a duplicate column or adding regularization fixes it."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Put the steps for computing $A^{-1}$ by elimination in order.",
             "items": ["If the left block is $I$, read $A^{-1}$ from the right block", "Write $[A \\mid I]$", "Check that $AA^{-1} = I$", "Row-reduce until the left block is in echelon form", "Continue until the left block is in reduced form"],
             "correctAnswer": [1, 3, 4, 0, 2],
             "explanation": "Set up, eliminate below the pivots, eliminate above them too, read off, check."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"After Gaussian elimination, how can you tell whether a system has zero, one, or infinitely many solutions?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["A row $[0 \\cdots 0 \\mid c]$ with $c \\neq 0$ means no solution",
                               "Otherwise: a pivot in every column of $A$ means exactly one solution",
                               "Otherwise: a column without a pivot gives a free variable, so infinitely many solutions"],
             "explanation": "Check for a contradiction first; if there isn't one, count pivots against unknowns."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Build your own linear-system solver.** Write Gauss–Jordan elimination from scratch with exact arithmetic (Python's `fractions.Fraction`), then use it to solve systems and invert matrices.\n\n1. `rref(M)` returns the reduced row echelon form of a matrix (a list of lists). Go column by column: find a nonzero pivot (swap it up), scale it to 1, and clear every other entry in its column.\n2. `solve(A, b)` returns `('none', None)`, `('unique', x)` or `('infinite', x_p)`, where `x_p` is one particular solution with every free variable set to 0.\n3. `inverse(A)` row-reduces $[A \\mid I]$ and returns $A^{-1}$, or raises `ValueError` if $A$ is singular.\n\nThis is what `np.linalg.solve` does internally, minus the speed tricks.",
            "initialCode": "from fractions import Fraction\n\ndef rref(M):\n    M = [[Fraction(v) for v in row] for row in M]   # exact copy\n    rows, cols = len(M), len(M[0])\n    pivot_row = 0\n    for c in range(cols):\n        # TODO: find a row r >= pivot_row with M[r][c] != 0 (skip the column if none)\n        # TODO: swap it into position pivot_row, scale that row so the pivot is 1\n        # TODO: subtract multiples of it from EVERY other row to clear column c\n        # TODO: pivot_row += 1 (stop when pivot_row == rows)\n        pass\n    return M\n\ndef solve(A, b):\n    # TODO: rref of [A | b]; detect a 0 = c row; else read x (free variables = 0)\n    pass\n\ndef inverse(A):\n    # TODO: rref of [A | I]; if the left block isn't I, raise ValueError\n    pass\n\nprint(rref([[1, 2, 1, 17], [2, 4, 3, 40], [3, 2, 4, 45]]))",
            "milestones": [
                {"id": "m1", "title": "Reduced row echelon form", "description": "`rref` matches the unique RREF for systems with one, none and infinitely many solutions.",
                 "tests": "from fractions import Fraction as F\nfr = lambda M: [[F(v) for v in r] for r in M]\nassert fr(rref([[1, 2, 1, 17], [2, 4, 3, 40], [3, 2, 4, 45]])) == fr([[1, 0, 0, 5], [0, 1, 0, 3], [0, 0, 1, 6]]), 'workshop system'\nassert fr(rref([[0, 2, 1, 7], [1, 1, 1, 6], [2, 1, 3, 13]])) == fr([[1, 0, 0, 1], [0, 1, 0, 2], [0, 0, 1, 3]]), 'needs a row swap'\nassert fr(rref([[1, 2, -1, 3], [2, 4, 1, 9]])) == fr([[1, 2, 0, 4], [0, 0, 1, 1]]), 'free variable'\nassert fr(rref([[1, 1, 1, 2], [1, 2, 3, 5], [2, 3, 4, 10]])) == fr([[1, 0, -1, 0], [0, 1, 2, 0], [0, 0, 0, 1]]), 'inconsistent system'\nassert fr(rref([[3, 2, 1, 0], [1, 4, 0, 1]])) == fr([[1, 0, F(2, 5), F(-1, 5)], [0, 1, F(-1, 10), F(3, 10)]]), 'chai [A | I]'\nassert fr(rref([[0, 0], [0, 0]])) == fr([[0, 0], [0, 0]])\norig = [[2, 4], [1, 3]]\nrref(orig)\nassert orig == [[2, 4], [1, 3]], 'do not modify the input'"},
                {"id": "m2", "title": "Solve any system", "description": "`solve` reports none / unique / infinite and returns a correct solution.",
                 "tests": "from fractions import Fraction as F\nimport numpy as np\nkind, x = solve([[1, 2, 1], [2, 4, 3], [3, 2, 4]], [17, 40, 45])\nassert kind == 'unique' and [F(v) for v in x] == [5, 3, 6], 'workshop: unique (5, 3, 6)'\nkind, x = solve([[1, 1, 1], [1, 2, 3], [2, 3, 4]], [2, 5, 10])\nassert kind == 'none', 'this system says 0 = 3 after elimination'\nkind, x = solve([[1, 2, -1], [2, 4, 1]], [3, 9])\nassert kind == 'infinite', 'x2 is free'\nassert [F(v) for v in x] == [4, 0, 1], 'particular solution with the free variable set to 0'\nassert np.allclose(np.array([[1, 2, -1], [2, 4, 1]]) @ np.array([float(v) for v in x]), [3, 9])\nkind, x = solve([[3, 2], [1, 4]], [80, 100])\nassert kind == 'unique' and [F(v) for v in x] == [12, 22], 'the chai prices'"},
                {"id": "m3", "title": "Invert a matrix", "description": "`inverse` returns $A^{-1}$ via $[A \\mid I]$ and refuses singular matrices.",
                 "tests": "from fractions import Fraction as F\nimport numpy as np\nassert [[F(v) for v in r] for r in inverse([[3, 2], [1, 4]])] == [[F(2, 5), F(-1, 5)], [F(-1, 10), F(3, 10)]]\nA = [[2, 1, 1], [1, 3, 2], [1, 0, 0]]\nassert np.allclose(np.array([[float(v) for v in r] for r in inverse(A)]), np.linalg.inv(np.array(A, dtype=float)))\ntry:\n    inverse([[1, 2], [2, 4]])\n    raise AssertionError('a singular matrix should raise ValueError')\nexcept ValueError:\n    pass"},
            ],
            "tests": "",
        },
    },
}

chapter["stages"]["apply"]["tests"] = "\n".join(m["tests"] for m in chapter["stages"]["apply"]["milestones"])

# Last checks on numbers quoted in prose / quiz
assert rref(mat([[1, 1, 1, 2], [1, 2, 3, 5], [2, 3, 4, 10]])) == mat([[1, 0, -1, 0], [0, 1, 2, 0], [0, 0, 0, 1]])
assert np.allclose(np.linalg.inv(np.array([[2, 1, 1], [1, 3, 2], [1, 0, 0]], float)) @ np.array([[2, 1, 1], [1, 3, 2], [1, 0, 0]]), np.eye(3))

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(chapter, f, indent=2, ensure_ascii=False)
    f.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
