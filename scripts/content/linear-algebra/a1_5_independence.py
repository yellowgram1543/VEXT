"""
Generates A1.5 "Linear Independence" (MML ch. 2.5, written in our own words).

Run from the repo root:
    python3 scripts/content/linear-algebra/a1_5_independence.py
Check with scripts/content/verify_chapter.py.
"""
import json
import os
from fractions import Fraction as Fr

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "linear-algebra", "chapters", "05-linear-independence.json")

PURPLE, DARK, ORANGE, BLUE = "#7B287D", "#330C2F", "#E07A5F", "#3D8BFD"


# ---------------------------------------------------------------------------
# Exact helpers (same conventions as a1_3_gaussian.py; rows are 0-based)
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


def rref_pivots(M):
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


def cols_to_mat(vectors):
    return mat([list(r) for r in zip(*vectors)])


def frac_tex(v):
    v = Fr(v)
    if v.denominator == 1:
        return str(v.numerator)
    return ("-" if v < 0 else "") + f"\\tfrac{{{abs(v.numerator)}}}{{{v.denominator}}}"


def bmat(M):
    return "\\begin{bmatrix} " + " \\\\ ".join(" & ".join(frac_tex(v) for v in r) for r in M) + " \\end{bmatrix}"


def independent(vectors):
    return len(rref_pivots(cols_to_mat(vectors))[1]) == len(vectors)


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
# Story: spice blends (chilli, turmeric, coriander) in grams per 100 g
B1, B2, B3 = np.array([40, 10, 50]), np.array([20, 30, 50]), np.array([30, 20, 50])
assert np.array_equal(0.5 * B1 + 0.5 * B2, B3)
assert not independent([B1, B2, B3]) and independent([B1, B2])

# Quick-check sets
assert independent([[1, 0], [0, 1]])
assert not independent([[1, 2], [2, 4]])
assert independent([[1, 1], [1, -1]])
assert not independent([[0, 0], [1, 0]])
assert not independent([[1, 0], [0, 1], [1, 1]])

# Worked example: v3 = 2 v1 + v2
V1, V2, V3 = [1, 2, 3], [0, 1, 2], [2, 5, 8]
WM = cols_to_mat([V1, V2, V3])
W_OPS = [{"op": "add", "target": 1, "source": 0, "factor": "-2"},
         {"op": "add", "target": 2, "source": 0, "factor": "-3"},
         {"op": "add", "target": 2, "source": 1, "factor": "-2"},
         {"op": "add", "target": 0, "source": 1, "factor": "0"}]  # placeholder removed below
W_OPS = W_OPS[:3]
W_STATES = run_ops(WM, W_OPS)
assert W_STATES[-1] == mat([[1, 0, 2], [0, 1, 1], [0, 0, 0]])
W_RREF, W_PIV = rref_pivots(WM)
assert W_RREF == mat([[1, 0, 2], [0, 1, 1], [0, 0, 0]]) and W_PIV == [0, 1]
assert np.array_equal(2 * np.array(V1) + np.array(V2), V3)

# Quick check: (1,1,0), (0,1,1), (1,0,1) are independent
assert independent([[1, 1, 0], [0, 1, 1], [1, 0, 1]])
assert round(np.linalg.det(np.array([[1, 0, 1], [1, 1, 0], [0, 1, 1]], float))) == 2

# Pairwise non-parallel but dependent
assert not independent([[1, 0], [0, 1], [1, 1]])

# Spot the error: (1,2,3), (4,5,6), (7,8,9)
assert np.array_equal(2 * np.array([4, 5, 6]) - np.array([1, 2, 3]), [7, 8, 9])
assert not independent([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

# Dummy-variable trap
INTERCEPT, VEG, NONVEG = [1, 1, 1, 1], [1, 0, 1, 0], [0, 1, 0, 1]
assert np.array_equal(np.array(VEG) + np.array(NONVEG), INTERCEPT)
assert not independent([INTERCEPT, VEG, NONVEG]) and independent([INTERCEPT, VEG])

# Practice / quiz
assert not independent([[1, 2], [3, 6]]) and independent([[1, 3], [3, 6]])                       # pm-1: k = 2
assert np.array_equal(2 * np.array([1, 2, 3]) + 1 * np.array([0, 1, 2]), [2, 5, 8])               # pm-2
assert len(rref_pivots(cols_to_mat([[1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 3, 0]]))[1]) == 2         # pm-3
assert not independent([[1, 0, 1], [0, 1, 1], [1, 2, 3]]) and independent([[1, 0, 1], [0, 1, 1], [1, 2, 4]])  # pm-4: c = 3
assert not independent([[1, 3, 2], [2, 6, 4]]) and independent([[1, 3, 2], [2, 5, 4]])           # q4: k = 6
Q5, piv = rref_pivots(mat([[1, 0, -1], [0, 1, 2], [0, 0, 0]]))
assert piv == [0, 1]                                                                               # q5: v3 = -v1 + 2 v2
assert independent([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])

# Floating point demo
near_a = np.array([[1.0, 1.0], [1.0, 1.0 + 1e-12]])
near_b = np.array([[1.0, 1.0], [1.0, 1.0 + 1e-15]])
assert np.linalg.matrix_rank(near_a) == 2 and np.linalg.matrix_rank(near_b) == 1

# Debugging question: det on a non-square matrix
try:
    np.linalg.det(np.column_stack([[1, 2, 3], [0, 1, 2]]).astype(float))
    raise SystemExit("expected LinAlgError")
except np.linalg.LinAlgError as e:
    assert "square" in str(e)

# Apply dataset: area_sqft, bedrooms, bathrooms, total_rooms (= bed + bath), area_sqyd (= sqft / 9)
HOUSES = [[900, 2, 1], [1350, 3, 2], [1800, 3, 3], [2250, 4, 2], [1080, 2, 2]]
X = [[s, b, ba, b + ba, s // 9] for s, b, ba in HOUSES]
assert all(r[0] % 9 == 0 for r in X)
NAMES = ["area_sqft", "bedrooms", "bathrooms", "total_rooms", "area_sqyd"]
_, XPIV = rref_pivots(mat(X))
assert XPIV == [0, 1, 2], XPIV                     # the last two columns are redundant

# Code trace: verifying a dependency among the spice blends
TRACE_CODE = """b1 = [40, 10, 50]
b2 = [20, 30, 50]
b3 = [30, 20, 50]
combo = [0.5*x + 0.5*y - z for x, y, z in zip(b1, b2, b3)]
dependent = all(c == 0 for c in combo)"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": {k: v for k, v in ns.items()}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[3]["vars"]["combo"] == [0.0, 0.0, 0.0] and TRACE[4]["vars"]["dependent"] is True
TRACE[3]["note"] = "½·b1 + ½·b2 − b3, one spice at a time."
TRACE[4]["note"] = "Nonzero coefficients (½, ½, −1) give the zero vector, so the blends are dependent."


def multiples(vec, ts, color):
    return [{"x": round(t * vec[0], 6), "y": round(t * vec[1], 6), "color": color, "radius": 3} for t in ts]


# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "la-independence",
    "slug": "05-linear-independence",
    "title": "Linear Independence",
    "glossary": [
        {"term": "linearly independent", "definition": "Vectors $\\mathbf{v}_1, \\dots, \\mathbf{v}_k$ such that $\\lambda_1\\mathbf{v}_1 + \\dots + \\lambda_k\\mathbf{v}_k = \\mathbf{0}$ only when every $\\lambda_i = 0$. None of them is a combination of the others."},
        {"term": "linearly dependent", "definition": "Vectors for which some combination with not-all-zero coefficients gives $\\mathbf{0}$; equivalently, at least one of them is a combination of the others."},
        {"term": "trivial combination", "definition": "The linear combination with every coefficient equal to 0. It always gives the zero vector."},
        {"term": "pivot column", "definition": "A column that contains a pivot after Gaussian elimination. The original vectors in these positions are linearly independent."},
        {"term": "multicollinearity", "definition": "When a feature column in a dataset is (exactly or nearly) a linear combination of other columns."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Meena's Three Masala Blends",
                 "content": "Meena sells three spice blends. Per 100 g:\n\n- **Blend A:** 40 g chilli, 10 g turmeric, 50 g coriander\n- **Blend B:** 20 g chilli, 30 g turmeric, 50 g coriander\n- **Blend C:** 30 g chilli, 20 g turmeric, 50 g coriander\n\nShe wonders whether she really needs to stock all three. She notices that half a packet of A mixed with half a packet of B gives exactly C: $\\tfrac{1}{2}(40, 10, 50) + \\tfrac{1}{2}(20, 30, 50) = (30, 20, 50)$. Blend C is **redundant**: anything she can make with A, B and C, she can make with A and B alone.\n\nVectors where none is redundant are called **linearly independent**. This chapter is about telling the two cases apart, by hand and in code."},
                {"id": "u-idea", "type": "text",
                 "content": "In the last chapter, the span of some vectors was everything you can build from them. A redundant vector adds nothing to the span: it was already buildable. So the question \"is any vector redundant?\" is the same as \"could I throw one away without shrinking the span?\"\n\nChecking every vector against all the others would be slow. There's a cleaner, symmetric way to ask it, using the zero vector."},
                {"id": "u-def", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Linear independence)",
                          "body": "Vectors $\\mathbf{v}_1, \\dots, \\mathbf{v}_k$ are **[[linearly independent]]** if the only way to combine them into the zero vector is the [[trivial combination]]:\n\n$$\\lambda_1\\mathbf{v}_1 + \\lambda_2\\mathbf{v}_2 + \\dots + \\lambda_k\\mathbf{v}_k = \\mathbf{0} \\quad \\Longrightarrow \\quad \\lambda_1 = \\lambda_2 = \\dots = \\lambda_k = 0.$$\n\nIf some combination with **at least one nonzero** $\\lambda_i$ gives $\\mathbf{0}$, the vectors are **[[linearly dependent]]**."}},
                {"id": "u-def-intuition", "type": "formula-intuition",
                 "data": {"formula": "\\tfrac{1}{2}\\mathbf{a} + \\tfrac{1}{2}\\mathbf{b} - 1\\,\\mathbf{c} = \\mathbf{0}",
                          "symbols": [{"symbol": "\\tfrac{1}{2}, \\tfrac{1}{2}, -1", "meaning": "not all zero, so this is a non-trivial combination"},
                                      {"symbol": "\\mathbf{0}", "meaning": "the zero vector (0 g of every spice)"}]},
                 "content": "Meena's blends are dependent",
                 "meta": {"insight": "Half of A plus half of B, minus one C, leaves nothing. A non-trivial combination reaching $\\mathbf{0}$ is a certificate of dependence, and it's easy for anyone to check."}},
                {"id": "u-thm-equiv", "type": "callout",
                 "data": {"variant": "theorem", "label": "Theorem (Dependent means someone is redundant)",
                          "body": "$\\mathbf{v}_1, \\dots, \\mathbf{v}_k$ are linearly dependent **if and only if** at least one of them is a linear combination of the others.",
                          "proof": "($\\Leftarrow$) If $\\mathbf{v}_k = \\mu_1\\mathbf{v}_1 + \\dots + \\mu_{k-1}\\mathbf{v}_{k-1}$, then $\\mu_1\\mathbf{v}_1 + \\dots + \\mu_{k-1}\\mathbf{v}_{k-1} - 1\\cdot\\mathbf{v}_k = \\mathbf{0}$, a combination whose last coefficient is $-1 \\neq 0$. ($\\Rightarrow$) If $\\sum \\lambda_i\\mathbf{v}_i = \\mathbf{0}$ with some $\\lambda_j \\neq 0$, move that term across and divide by $\\lambda_j$: $\\mathbf{v}_j = -\\sum_{i \\neq j} \\tfrac{\\lambda_i}{\\lambda_j}\\mathbf{v}_i$."}},
                {"id": "u-viz-2d", "type": "comparator",
                 "data": {"layout": "horizontal",
                          "left": {"lens": "geometry", "title": "Independent: (1, 2) and (3, 1)",
                                   "data": {"range": {"x": [-1, 4], "y": [-1, 4]},
                                            "vectors": [{"x": 1, "y": 2, "label": "u", "color": PURPLE, "width": 3},
                                                        {"x": 3, "y": 1, "label": "v", "color": ORANGE, "width": 3}]}},
                          "right": {"lens": "geometry", "title": "Dependent: (1, 2) and (2, 4)",
                                    "data": {"range": {"x": [-1, 4], "y": [-1, 5]},
                                             "lines": [{"m": 2, "c": 0, "color": "#BBBBBB", "dashed": True}],
                                             "vectors": [{"x": 2, "y": 4, "label": "w = 2u", "color": ORANGE, "width": 3},
                                                         {"x": 1, "y": 2, "label": "u", "color": PURPLE, "width": 4}]}},
                          "insight": "Two vectors are dependent exactly when they are parallel (one is a multiple of the other). Then they span only a line instead of the whole plane."}},
                {"id": "u-qc-which", "type": "quick-check",
                 "data": {"question": "Which sets are linearly independent? Select all that apply.",
                          "format": "multi",
                          "options": ["$\\{(1, 0),\\, (0, 1)\\}$", "$\\{(1, 2),\\, (2, 4)\\}$", "$\\{(1, 1),\\, (1, -1)\\}$", "$\\{(0, 0),\\, (1, 0)\\}$", "$\\{(1, 0),\\, (0, 1),\\, (1, 1)\\}$"],
                          "answer": [0, 2],
                          "explanation": "$(2, 4) = 2(1, 2)$. Any set with $\\mathbf{0}$ is dependent ($1 \\cdot \\mathbf{0} = \\mathbf{0}$ is non-trivial). And $(1, 1) = (1, 0) + (0, 1)$, which is also why three vectors in $\\mathbb{R}^2$ can never be independent."}},
                {"id": "u-rules", "type": "comparison",
                 "data": {"headers": ["Situation", "Independent?", "Why"],
                          "items": [
                              ["The set contains $\\mathbf{0}$", "never", "$1 \\cdot \\mathbf{0} = \\mathbf{0}$ is a non-trivial combination"],
                              ["Two vectors", "exactly when they're not parallel", "dependent means one is a multiple of the other"],
                              ["Two equal vectors, or a repeated one", "never", "$\\mathbf{v} - \\mathbf{v} = \\mathbf{0}$"],
                              ["More than $n$ vectors in $\\mathbb{R}^n$", "never", "at most $n$ pivots fit in $n$ rows (see below)"],
                              ["A subset of an independent set", "always", "a dependency among a few would be one among all"]]}},
                {"id": "u-test", "type": "text",
                 "content": "**The general test: Gaussian elimination.** Put the vectors in the **columns** of a matrix $A = [\\,\\mathbf{v}_1 \\; \\cdots \\; \\mathbf{v}_k\\,]$. By the column picture, $\\lambda_1\\mathbf{v}_1 + \\dots + \\lambda_k\\mathbf{v}_k = A\\boldsymbol{\\lambda}$, so the vectors are independent exactly when\n\n$$A\\boldsymbol{\\lambda} = \\mathbf{0} \\text{ has only the solution } \\boldsymbol{\\lambda} = \\mathbf{0}.$$\n\nFrom chapter 3 you know when that happens: when elimination leaves **no free variables**, that is, when **every column gets a pivot**. In the language of chapter 4: the null space of $A$ is just $\\{\\mathbf{0}\\}$."},
                {"id": "u-key-pivots", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Independence test",
                          "body": "Stack the vectors as columns and row-reduce.\n\n- **A pivot in every column:** independent.\n- **Some column without a pivot:** dependent. That column's vector is a combination of the [[pivot column]]s to its left, and the reduced row echelon form tells you exactly which combination."}},
                {"id": "u-we", "type": "worked-example", "title": "Testing three vectors in ℝ³",
                 "data": [
                     {"label": "Question", "content": "Are $\\mathbf{v}_1 = (1, 2, 3)$, $\\mathbf{v}_2 = (0, 1, 2)$ and $\\mathbf{v}_3 = (2, 5, 8)$ independent?"},
                     {"label": "Vectors as columns", "content": "$$" + bmat(WM) + "$$"},
                     {"label": "$R_2 \\leftarrow R_2 - 2R_1,\\; R_3 \\leftarrow R_3 - 3R_1$", "content": "$$" + bmat(W_STATES[2]) + "$$"},
                     {"label": "$R_3 \\leftarrow R_3 - 2R_2$", "content": "$$" + bmat(W_STATES[3]) + "$$ Column 3 has no pivot, so the vectors are **dependent**."},
                     {"label": "Read off the dependency", "content": "This is already reduced: column 3 is $(2, 1, 0)$, meaning $\\mathbf{v}_3 = 2\\mathbf{v}_1 + 1\\mathbf{v}_2$. Check: $2(1, 2, 3) + (0, 1, 2) = (2, 5, 8)$ ✓"}],
                 "meta": {"insight": "Row operations don't change which combinations of the columns give zero, so a relationship between the columns of the reduced matrix holds between the original vectors too."}},
                {"id": "u-viz-rr", "type": "visualizer", "title": "Replay it: watch column 3 lose its pivot",
                 "data": {"lens": "row-reduction", "visualizerData": {
                     "matrix": [[int(v) for v in r] for r in WM], "augmented": False, "mode": "guided", "steps": W_OPS,
                     "instructions": "The columns are v1, v2, v3. After three steps, only columns 1 and 2 have pivots."}}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: read a dependency from RREF",
                 "data": {"steps": [
                     {"content": "Vectors $\\mathbf{a}, \\mathbf{b}, \\mathbf{c}$ placed as columns row-reduce to $\\begin{bmatrix} 1 & 0 & 3 \\\\ 0 & 1 & -2 \\\\ 0 & 0 & 0 \\end{bmatrix}$."},
                     {"content": "Columns 1 and 2 have pivots, so $\\mathbf{a}$ and $\\mathbf{b}$ are independent and $\\mathbf{c}$ is a combination of them."},
                     {"blank": True, "prompt": "$\\mathbf{c} = 3\\mathbf{a} + (\\;?\\;)\\,\\mathbf{b}$", "format": "numeric", "answer": "-2"},
                     {"content": "So $3\\mathbf{a} - 2\\mathbf{b} - \\mathbf{c} = \\mathbf{0}$, a non-trivial combination giving zero."}],
                     "explanation": "The entries of a non-pivot column in RREF are its coefficients on the pivot columns: $(3, -2)$."}},
                {"id": "u-qc-three", "type": "quick-check",
                 "data": {"question": "Are $(1, 1, 0)$, $(0, 1, 1)$ and $(1, 0, 1)$ linearly independent?",
                          "format": "choice", "options": ["Yes", "No"], "answer": 0,
                          "explanation": "Stack them as columns and eliminate: every column gets a pivot. No two are parallel, but that alone wouldn't prove it (see the pitfall below); the pivots do."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "Can **four** vectors in $\\mathbb{R}^3$ ever be linearly independent?",
                 "data": {"options": ["Yes, if they're chosen carefully", "No, never"],
                          "answer": "No, never.",
                          "explanation": "The matrix of columns is $3 \\times 4$. Each pivot needs its own row, so there are at most 3 pivots, and at least one column is left without one. In $\\mathbb{R}^n$, at most $n$ vectors can be independent."}},
                {"id": "u-pitfall", "type": "pitfall",
                 "meta": {"misconception": "If no two of the vectors are parallel, the whole set is independent.",
                          "correction": "Dependence can involve three or more vectors at once. $(1, 0)$, $(0, 1)$ and $(1, 1)$ are pairwise non-parallel, yet $(1, 0) + (0, 1) - (1, 1) = \\mathbf{0}$. Checking pairs is only enough for exactly two vectors; for more, use elimination."}},
                {"id": "u-deeper-combos", "type": "go-deeper", "title": "Combinations of independent vectors",
                 "content": "Suppose $\\mathbf{b}_1, \\dots, \\mathbf{b}_k$ are independent, and you build new vectors $\\mathbf{x}_j = \\sum_i \\lambda_{ij}\\mathbf{b}_i$. Then the $\\mathbf{x}_j$ are independent **exactly when their coefficient vectors** $(\\lambda_{1j}, \\dots, \\lambda_{kj})$ **are**. The independent $\\mathbf{b}_i$ behave like a coordinate system, so you can test the much smaller coefficient vectors instead of the originals. For example, with independent $\\mathbf{b}_1, \\mathbf{b}_2$: $\\mathbf{x}_1 = \\mathbf{b}_1 + \\mathbf{b}_2$ and $\\mathbf{x}_2 = \\mathbf{b}_1 - \\mathbf{b}_2$ are independent because $(1, 1)$ and $(1, -1)$ are. This idea becomes *coordinates* and *change of basis* in the next chapters.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "In a dataset, each **feature** is a column vector (one entry per example). If a feature is a linear combination of others, like `area_sqft` and `area_sqyd`, or `total_rooms = bedrooms + bathrooms`, the columns are **linearly dependent**. This is **[[multicollinearity]]**. A linear model then has no unique best weights: you can move weight between the dependent features without changing a single prediction. The matrix $X^\\top X$ used to solve for the weights becomes non-invertible, and the fitted coefficients become meaningless. Spotting and dropping dependent features is a routine first step in data cleaning, and you'll automate it in this chapter's Apply stage."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "Vectors are linearly independent if only the all-zero combination gives $\\mathbf{0}$; otherwise they're dependent.",
                     "Dependent ⟺ at least one vector is a combination of the others (it's redundant: it doesn't enlarge the span).",
                     "Two vectors are dependent exactly when they're parallel; any set containing $\\mathbf{0}$ is dependent; more than $n$ vectors in $\\mathbb{R}^n$ are always dependent.",
                     "Test: put the vectors in columns and row-reduce. A pivot in every column means independent.",
                     "Non-pivot columns of the RREF give the exact dependency on the pivot columns.",
                     "In ML, dependent feature columns (multicollinearity) make the best weights non-unique."],
                     "formulas": ["\\textstyle\\sum_i \\lambda_i\\mathbf{v}_i = \\mathbf{0} \\Rightarrow \\text{all } \\lambda_i = 0",
                                  "\\text{independent} \\iff A\\boldsymbol{\\lambda} = \\mathbf{0} \\text{ only for } \\boldsymbol{\\lambda} = \\mathbf{0} \\iff \\text{pivot in every column}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-we-dummies", "type": "worked-example", "title": "The dummy-variable trap",
                 "data": [
                     {"label": "The data", "content": "Four orders at Ravi's stall, with an intercept column of 1s (every linear model has one) and two indicator columns:\n\n$$\\underbrace{\\begin{bmatrix} 1 \\\\ 1 \\\\ 1 \\\\ 1 \\end{bmatrix}}_{\\text{intercept}} \\quad \\underbrace{\\begin{bmatrix} 1 \\\\ 0 \\\\ 1 \\\\ 0 \\end{bmatrix}}_{\\text{is\\_veg}} \\quad \\underbrace{\\begin{bmatrix} 0 \\\\ 1 \\\\ 0 \\\\ 1 \\end{bmatrix}}_{\\text{is\\_nonveg}}$$"},
                     {"label": "Spot the dependency", "content": "Every order is either veg or non-veg, so $\\text{is\\_veg} + \\text{is\\_nonveg} = \\text{intercept}$, that is, $1\\cdot\\text{intercept} - 1\\cdot\\text{is\\_veg} - 1\\cdot\\text{is\\_nonveg} = \\mathbf{0}$."},
                     {"label": "Consequence", "content": "The three columns are dependent, so a model with all three has infinitely many equally good weight vectors."},
                     {"label": "Fix", "content": "Drop one indicator (keep intercept + `is_veg`). Those two columns are independent, and nothing is lost: `is_nonveg` = intercept − `is_veg`."}],
                 "meta": {"insight": "This happens every time you one-hot encode a category **and** keep an intercept, which is why libraries offer `drop_first=True`."}},
                {"id": "r-trace", "type": "code-trace", "title": "Certifying a dependency, line by line",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 4, "variable": "dependent", "answer": "True"}]}},
                {"id": "r-code-rank", "type": "runnable-code", "title": "Counting independent columns with NumPy",
                 "data": {"code": "import numpy as np\n\nblends = np.array([[40, 20, 30],     # chilli    (columns: A, B, C)\n                   [10, 30, 20],     # turmeric\n                   [50, 50, 50]])    # coriander\nprint('independent blends:', np.linalg.matrix_rank(blends))\n\nV = np.column_stack([[1, 2, 3], [0, 1, 2], [2, 5, 8]])\nprint('independent among v1, v2, v3:', np.linalg.matrix_rank(V))\n\nprint('3 vectors in R^3 independent?', np.linalg.matrix_rank(V) == V.shape[1])",
                          "editable": True, "packages": ["numpy"],
                          "expectedOutput": "independent blends: 2\nindependent among v1, v2, v3: 2\n3 vectors in R^3 independent? False"}},
                {"id": "r-code-float", "type": "runnable-code", "title": "Careful: with decimals, \"dependent\" depends on a tolerance",
                 "data": {"code": "import numpy as np\n\n# Two columns that differ only by a tiny amount\nA = np.array([[1.0, 1.0],\n              [1.0, 1.0 + 1e-12]])\nB = np.array([[1.0, 1.0],\n              [1.0, 1.0 + 1e-15]])\n\nprint(np.linalg.matrix_rank(A))   # 2: technically independent\nprint(np.linalg.matrix_rank(B))   # 1: below NumPy's tolerance, treated as dependent\n\n# Real data is noisy, so features are rarely EXACTLY dependent.\n# NEARLY dependent columns (like A) cause the same instability in a model.",
                          "editable": True, "packages": ["numpy"],
                          "expectedOutput": "2\n1"}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the mistake",
                 "data": {"mode": "math",
                          "lines": ["Are $(1, 2, 3)$, $(4, 5, 6)$ and $(7, 8, 9)$ independent?",
                                    "$(4, 5, 6)$ is not a multiple of $(1, 2, 3)$.",
                                    "$(7, 8, 9)$ is not a multiple of $(1, 2, 3)$ or of $(4, 5, 6)$.",
                                    "No two of them are parallel, so the three vectors are independent."],
                          "errorLine": 3,
                          "explanation": "Pairwise non-parallel isn't enough for three vectors. In fact $(7, 8, 9) = 2(4, 5, 6) - (1, 2, 3)$, so they're dependent. Elimination would show only 2 pivots."}},
                {"id": "r-matching", "type": "matching", "title": "Independent or dependent, and why?",
                 "data": {"left": ["$\\{(3, 1),\\, (6, 2)\\}$", "$\\{(1, 0, 0),\\, (0, 1, 0),\\, (0, 0, 1)\\}$", "$\\{(1, 2),\\, (0, 0)\\}$", "five vectors in $\\mathbb{R}^4$", "$\\{(2, 1),\\, (1, 2)\\}$"],
                          "right": ["Dependent: parallel", "Independent: a pivot in every column", "Dependent: contains the zero vector", "Dependent: more vectors than dimensions", "Independent: not parallel"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Most quick decisions come from these four shortcuts; elimination handles everything else."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Definition of linear independence", "back": "$\\sum \\lambda_i\\mathbf{v}_i = \\mathbf{0}$ only when all $\\lambda_i = 0$."},
                     {"front": "Dependent means…", "back": "…at least one vector is a combination of the others."},
                     {"front": "Elimination test", "back": "Vectors as columns, row-reduce: a pivot in every column ⟺ independent."},
                     {"front": "Max number of independent vectors in $\\mathbb{R}^n$", "back": "$n$"},
                     {"front": "A set containing $\\mathbf{0}$ is…", "back": "…always dependent."},
                     {"front": "Multicollinearity", "back": "Feature columns that are (nearly) linear combinations of each other."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain why any 4 vectors in $\\mathbb{R}^3$ must be linearly dependent.",
                          "minChars": 80,
                          "modelAnswer": "Put the 4 vectors as columns of a $3 \\times 4$ matrix and row-reduce. Each pivot sits in its own row, so there are at most 3 pivots, which leaves at least one column without a pivot. That column is a free variable, so $A\\boldsymbol{\\lambda} = \\mathbf{0}$ has a nonzero solution: a non-trivial combination giving zero.",
                          "rubric": ["Puts the vectors as columns of a 3 × 4 matrix", "Says there can be at most 3 pivots (one per row)", "Concludes a column has no pivot, giving a free variable and a non-trivial solution"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "help",
                 "instruction": "If $\\mathbf{u}$ and $\\mathbf{v}$ are independent, are $\\mathbf{u} + \\mathbf{v}$ and $\\mathbf{u} - \\mathbf{v}$ independent?",
                 "solution": "Yes. If $a(\\mathbf{u} + \\mathbf{v}) + b(\\mathbf{u} - \\mathbf{v}) = \\mathbf{0}$, then $(a + b)\\mathbf{u} + (a - b)\\mathbf{v} = \\mathbf{0}$, so $a + b = 0$ and $a - b = 0$, giving $a = b = 0$."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "Meena drops blend C. Are blends A and B independent? How can you tell in one glance?",
                 "solution": "Yes: two vectors are dependent only if one is a multiple of the other, and $(40, 10, 50)$ isn't a multiple of $(20, 30, 50)$ (the ratios $40/20$ and $10/30$ differ)."},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "Find a non-trivial combination of $(1, 0)$, $(0, 1)$, $(2, 3)$ that gives $\\mathbf{0}$.",
                 "solution": "$2(1, 0) + 3(0, 1) - 1(2, 3) = (0, 0)$. (Any multiple of $(2, 3, -1)$ for the coefficients works.)"},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "For which $k$ are $(1, k)$ and $(3, 6)$ linearly **dependent**?",
                     "answer": "2", "hint": "Two vectors are dependent exactly when one is a multiple of the other."},
                    {"id": "pm-2", "type": "math-matrix",
                     "question": "Write $(2, 5, 8) = a(1, 2, 3) + b(0, 1, 2)$. Enter $(a, b)$ as a column.",
                     "rows": 2, "cols": 1, "answer": [[2], [1]],
                     "hint": "The first entry gives $a$ immediately."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "What is the largest number of linearly independent vectors you can pick from $(1, 0, 0)$, $(0, 1, 0)$, $(1, 1, 0)$, $(2, 3, 0)$?",
                     "answer": "2", "hint": "All four have third entry 0, so they live in a plane."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "For which $c$ are $(1, 0, 1)$, $(0, 1, 1)$ and $(1, 2, c)$ linearly dependent?",
                     "answer": "3", "hint": "They're dependent exactly when $(1, 2, c)$ is a combination of the first two: $a(1, 0, 1) + b(0, 1, 1) = (a, b, a + b)$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `are_dependent_pair(u, v)` for two vectors of any length. They're dependent exactly when one is a multiple of the other, which happens exactly when $u_i v_j - u_j v_i = 0$ for **every** pair of positions $i < j$ (all the $2 \\times 2$ \"cross products\" vanish). Use a tolerance of $10^{-9}$.",
                     "initialCode": "import numpy as np\n\ndef are_dependent_pair(u, v, tol=1e-9):\n    u, v = np.asarray(u, float), np.asarray(v, float)\n    # TODO: return True if u[i]*v[j] - u[j]*v[i] is ~0 for all i < j\n    pass\n\nprint(are_dependent_pair([1, 2, 3], [2, 4, 6]), are_dependent_pair([1, 2], [3, 1]))",
                     "solution": "import numpy as np\n\ndef are_dependent_pair(u, v, tol=1e-9):\n    u, v = np.asarray(u, float), np.asarray(v, float)\n    n = len(u)\n    return all(abs(u[i] * v[j] - u[j] * v[i]) <= tol for i in range(n) for j in range(i + 1, n))\n\nprint(are_dependent_pair([1, 2, 3], [2, 4, 6]), are_dependent_pair([1, 2], [3, 1]))",
                     "expected": "True False",
                     "tests": "assert are_dependent_pair([1, 2, 3], [2, 4, 6]) is True\nassert are_dependent_pair([1, 2], [3, 1]) is False\nassert are_dependent_pair([1, 2], [-3, -6]) is True, 'negative multiples are parallel too'\nassert are_dependent_pair([0, 0, 0], [5, 1, 2]) is True, 'the zero vector is dependent with anything'\nassert are_dependent_pair([1, 0, 0], [0, 0, 1]) is False\nassert are_dependent_pair([0, 3], [0, -7]) is True\nassert are_dependent_pair([40, 10, 50], [20, 30, 50]) is False, 'blends A and B'",
                     "hints": ["Two nested loops over `i < j`.", "Compare `abs(u[i]*v[j] - u[j]*v[i]) <= tol`.", "`all(...)` over a generator keeps it short."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `express(v1, v2, w)` that returns coefficients `(a, b)` with $\\mathbf{w} = a\\mathbf{v}_1 + b\\mathbf{v}_2$ as a NumPy array, or `None` if $\\mathbf{w}$ is not a combination of them. Use `np.linalg.lstsq` with the two vectors as columns, and check the result.",
                     "initialCode": "import numpy as np\n\ndef express(v1, v2, w):\n    # TODO 1: A = columns v1, v2 (np.column_stack), as floats\n    # TODO 2: coef = np.linalg.lstsq(A, w, rcond=None)[0]\n    # TODO 3: return coef if A @ coef is close to w, else None\n    pass\n\nprint(express([1, 2, 3], [0, 1, 2], [2, 5, 8]))",
                     "solution": "import numpy as np\n\ndef express(v1, v2, w):\n    A = np.column_stack([v1, v2]).astype(float)\n    w = np.asarray(w, dtype=float)\n    coef = np.linalg.lstsq(A, w, rcond=None)[0]\n    return coef if np.allclose(A @ coef, w) else None\n\nprint(express([1, 2, 3], [0, 1, 2], [2, 5, 8]))",
                     "expected": "[2. 1.]",
                     "tests": "import numpy as np\nassert np.allclose(express([1, 2, 3], [0, 1, 2], [2, 5, 8]), [2, 1])\nassert express([1, 2, 3], [0, 1, 2], [2, 5, 9]) is None, '(2, 5, 9) is not in the span'\nassert np.allclose(express([40, 10, 50], [20, 30, 50], [30, 20, 50]), [0.5, 0.5]), 'blend C = half A + half B'\nassert np.allclose(express([1, 0], [0, 1], [-3, 7]), [-3, 7])",
                     "hints": ["`np.column_stack([v1, v2])` makes the vectors columns.", "`lstsq` returns a tuple; the coefficients are element `[0]`.", "Return `None` when `np.allclose(A @ coef, w)` is False."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Vectors placed as columns row-reduce to a matrix with pivots in columns 1, 2 and 4 out of 4. What does that tell you?",
                     "options": ["All four vectors are independent", "Vector 3 is a combination of vectors 1 and 2; vectors 1, 2, 4 are independent", "Vector 4 is a combination of the others", "Nothing without the original numbers"], "correctAnswer": 1,
                     "explanation": "Pivot columns are independent; a non-pivot column is a combination of the pivot columns before it."},
                    {"id": "pcon-2", "question": "Which statement is true for vectors in $\\mathbb{R}^3$?",
                     "options": ["Any 3 vectors are independent", "Any 4 vectors are dependent", "Any 2 vectors are independent", "Independence depends only on how many vectors there are"], "correctAnswer": 1,
                     "explanation": "More than 3 vectors in $\\mathbb{R}^3$ can't all get pivots. Fewer can still be dependent (e.g. parallel ones)."},
                    {"id": "pcon-3", "question": "A dataset has columns `height_cm`, `height_m` and `weight_kg`. Are the three columns linearly independent?",
                     "options": ["Yes, they measure different things", "No: `height_cm` = 100 × `height_m`", "Only if there are more rows than columns", "It depends on the weights"], "correctAnswer": 1,
                     "explanation": "One column is an exact multiple of another, so they're dependent. Drop one of the height columns."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which sets are linearly independent? (Select all.)",
             "options": ["$\\{(1, 2, 0),\\, (0, 1, 1)\\}$", "$\\{(1, 1),\\, (2, 2)\\}$", "$\\{(1, 0, 0),\\, (1, 1, 0),\\, (1, 1, 1)\\}$", "$\\{(1, 0),\\, (0, 1),\\, (5, 7)\\}$", "$\\{(0, 0, 0),\\, (1, 2, 3)\\}$"],
             "correctAnswer": [0, 2],
             "explanation": "$(2, 2) = 2(1, 1)$; three vectors in $\\mathbb{R}^2$ are always dependent; any set containing $\\mathbf{0}$ is dependent. The 3D triple is triangular, with a pivot in every column."},
            {"id": "q2", "type": "true-false", "dimension": "Theory",
             "question": "Any set of vectors that contains the zero vector is linearly dependent.",
             "options": ["True", "False"], "correctAnswer": 0,
             "explanation": "True: put coefficient 1 on $\\mathbf{0}$ and 0 on the rest, a non-trivial combination giving $\\mathbf{0}$."},
            {"id": "q3", "type": "mcq", "dimension": "Theory",
             "question": "What is the largest possible number of linearly independent vectors in $\\mathbb{R}^4$?",
             "options": ["2", "3", "4", "There is no limit"], "correctAnswer": 2,
             "explanation": "At most one pivot per row, and there are 4 rows. The standard vectors $\\mathbf{e}_1, \\dots, \\mathbf{e}_4$ reach that maximum."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "For which $k$ are $(1, 3, 2)$ and $(2, k, 4)$ linearly dependent?",
             "correctAnswer": "6",
             "explanation": "The first and last entries show $(2, k, 4)$ would have to be $2(1, 3, 2) = (2, 6, 4)$, so $k = 6$."},
            {"id": "q5", "type": "matrix", "dimension": "Numerical", "rows": 2, "cols": 1,
             "question": "Vectors $\\mathbf{v}_1, \\mathbf{v}_2, \\mathbf{v}_3$ as columns row-reduce to $\\begin{bmatrix} 1 & 0 & -1 \\\\ 0 & 1 & 2 \\\\ 0 & 0 & 0 \\end{bmatrix}$. Write $\\mathbf{v}_3 = a\\mathbf{v}_1 + b\\mathbf{v}_2$ and enter $(a, b)$ as a column.",
             "correctAnswer": [[-1], [2]],
             "explanation": "The non-pivot column's entries are its coefficients: $\\mathbf{v}_3 = -\\mathbf{v}_1 + 2\\mathbf{v}_2$."},
            {"id": "q6", "type": "true-false", "dimension": "Intuition",
             "question": "If no two vectors in a set of three are parallel, the set is linearly independent.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: $(1, 0)$, $(0, 1)$, $(1, 1)$ are pairwise non-parallel but dependent."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This code tries to test whether two vectors in $\\mathbb{R}^3$ are independent, but it crashes. What's the right approach?",
             "code": "import numpy as np\nA = np.column_stack([[1, 2, 3], [0, 1, 2]])   # 3 x 2\nprint(np.linalg.det(A) != 0)\n# LinAlgError: Last 2 dimensions of the array must be square",
             "options": ["Transpose A first, then take the determinant", "The determinant only exists for square matrices; compare `np.linalg.matrix_rank(A)` with the number of columns (or row-reduce)", "Use `np.linalg.inv(A)` instead", "Two vectors in 3D can't be tested"], "correctAnswer": 1,
             "explanation": "The vectors are independent exactly when every column gets a pivot, i.e. the rank equals the number of columns, 2 here. (Transposing gives a $2 \\times 3$ matrix, still not square.)"},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "You one-hot encode `city` into `is_delhi`, `is_mumbai`, `is_bengaluru` (every row is exactly one city) and keep an intercept column of 1s. What goes wrong?",
             "options": ["Nothing, one-hot encoding is always safe", "The three indicators add up to the intercept column, so the columns are dependent and the weights aren't unique", "The model will only predict Delhi", "The intercept becomes zero"], "correctAnswer": 1,
             "explanation": "This is the dummy-variable trap. Drop one indicator (`drop_first=True`) or drop the intercept."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Put the steps for testing independence (and finding a dependency) in order.",
             "items": ["Read the dependency from a non-pivot column's entries", "Place the vectors as columns of a matrix", "Find which columns have pivots", "Row-reduce to (reduced) row echelon form", "If every column has a pivot, conclude they're independent"],
             "correctAnswer": [1, 3, 2, 4, 0],
             "explanation": "Columns, eliminate, find pivots, decide; if dependent, the RREF tells you how."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"What does it mean for features to be linearly dependent, and why do we care in linear regression?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Defines it: some feature column is a linear combination of others (a non-trivial combination gives zero)",
                               "Explains the effect: the best weights are not unique / $X^\\top X$ is not invertible, so coefficients are unstable or meaningless",
                               "Gives a fix: drop redundant features, avoid the dummy trap, or use regularization"],
             "explanation": "A strong answer defines it, explains the consequence for the fit, and says what to do about it."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Find redundant features automatically.** A property website's dataset has five feature columns: `area_sqft`, `bedrooms`, `bathrooms`, `total_rooms` and `area_sqyd`. Some of them carry no new information. Build a tool that finds them:\n\n1. `pivot_columns(M)` row-reduces a matrix (list of lists) with exact `Fraction` arithmetic and returns the **indices of the pivot columns**.\n2. `is_independent(vectors)` returns `True` if the vectors are linearly independent (place them as columns!).\n3. `redundant_features(X, names)` returns the names of the columns that are linear combinations of the columns **before** them, the non-pivot columns.\n\nThen think about which of the redundant columns you'd drop, and why `area_sqyd` is redundant even though no single column equals it.",
            "initialCode": "from fractions import Fraction\n\ndef pivot_columns(M):\n    M = [[Fraction(v) for v in row] for row in M]\n    rows, cols = len(M), len(M[0])\n    pivots = []\n    pivot_row = 0\n    for c in range(cols):\n        # TODO: find a row r >= pivot_row with M[r][c] != 0; if none, continue\n        # TODO: swap it up, then eliminate the entries BELOW it in column c\n        # TODO: record c in pivots, pivot_row += 1 (stop when pivot_row == rows)\n        pass\n    return pivots\n\ndef is_independent(vectors):\n    # TODO: build the matrix whose COLUMNS are the vectors, then compare\n    #       the number of pivot columns with the number of vectors\n    pass\n\ndef redundant_features(X, names):\n    # TODO: names of the columns that are NOT pivot columns\n    pass\n\nX = [  # area_sqft, bedrooms, bathrooms, total_rooms, area_sqyd\n    [900, 2, 1, 3, 100],\n    [1350, 3, 2, 5, 150],\n    [1800, 3, 3, 6, 200],\n    [2250, 4, 2, 6, 250],\n    [1080, 2, 2, 4, 120],\n]\nnames = ['area_sqft', 'bedrooms', 'bathrooms', 'total_rooms', 'area_sqyd']\nprint(redundant_features(X, names))",
            "milestones": [
                {"id": "m1", "title": "Find the pivot columns", "description": "`pivot_columns` returns the pivot column indices for independent, dependent and wide matrices.",
                 "tests": "assert pivot_columns([[1, 0, 2], [2, 1, 5], [3, 2, 8]]) == [0, 1], 'v3 = 2 v1 + v2, so column 2 has no pivot'\nassert pivot_columns([[1, 0, 1], [1, 1, 0], [0, 1, 1]]) == [0, 1, 2]\nassert pivot_columns([[0, 2, 1], [1, 1, 1], [2, 1, 3]]) == [0, 1, 2], 'needs a row swap'\nassert pivot_columns([[1, 2, 3, 4], [2, 4, 6, 8]]) == [0], 'every column is a multiple of the first'\nassert pivot_columns([[0, 1], [0, 2]]) == [1], 'an all-zero first column has no pivot'\nassert pivot_columns([[40, 20, 30], [10, 30, 20], [50, 50, 50]]) == [0, 1], 'blend C is redundant'"},
                {"id": "m2", "title": "Test independence", "description": "`is_independent` treats each vector as a column and decides correctly.",
                 "tests": "assert is_independent([[1, 0], [0, 1]]) is True\nassert is_independent([[1, 2], [2, 4]]) is False\nassert is_independent([[1, 0], [0, 1], [1, 1]]) is False, 'three vectors in R^2'\nassert is_independent([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) is False\nassert is_independent([[1, 1, 0], [0, 1, 1], [1, 0, 1]]) is True\nassert is_independent([[0, 0, 0], [1, 2, 3]]) is False, 'contains the zero vector'\nassert is_independent([[1, 2, 0, 1]]) is True, 'one nonzero vector'"},
                {"id": "m3", "title": "Spot redundant features", "description": "`redundant_features` finds `total_rooms` and `area_sqyd` in the housing data.",
                 "tests": "X = [[900, 2, 1, 3, 100], [1350, 3, 2, 5, 150], [1800, 3, 3, 6, 200], [2250, 4, 2, 6, 250], [1080, 2, 2, 4, 120]]\nnames = ['area_sqft', 'bedrooms', 'bathrooms', 'total_rooms', 'area_sqyd']\nassert redundant_features(X, names) == ['total_rooms', 'area_sqyd']\nassert redundant_features([[1, 0], [0, 1]], ['a', 'b']) == []\nI = [[1, 1, 0], [1, 0, 1], [1, 1, 0], [1, 0, 1]]\nassert redundant_features(I, ['intercept', 'is_veg', 'is_nonveg']) == ['is_nonveg'], 'the dummy-variable trap'"},
            ],
            "tests": "",
        },
    },
}

chapter["stages"]["apply"]["tests"] = "\n".join(m["tests"] for m in chapter["stages"]["apply"]["milestones"])

# Data shown in the Apply starter code matches the checked dataset
assert X == [[900, 2, 1, 3, 100], [1350, 3, 2, 5, 150], [1800, 3, 3, 6, 200], [2250, 4, 2, 6, 250], [1080, 2, 2, 4, 120]]

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(chapter, f, indent=2, ensure_ascii=False)
    f.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
