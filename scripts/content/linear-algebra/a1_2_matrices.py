"""
Generates A1.2 "Matrices" (MML ch. 2.2, written in our own words).

Run from the repo root:
    python3 scripts/content/linear-algebra/a1_2_matrices.py

Every number that appears in the lesson is computed or asserted here.
Check the result with scripts/content/verify_chapter.py.
"""
import json
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "linear-algebra", "chapters", "02-matrices.json")

PURPLE, DARK, ORANGE, BLUE = "#7B287D", "#330C2F", "#E07A5F", "#3D8BFD"

M = lambda rows: np.array(rows, dtype=float)  # noqa: E731

# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------

# Story: two stalls x three snacks (chai, samosa, vada); prices/costs per item.
# Chai = 12 and samosa = 22 are the prices found in A1.1.
S = M([[30, 20, 10],     # Ravi's stall
       [25, 40, 5]])     # Meena's stall
S_WEEK2 = M([[28, 25, 12],
             [30, 35, 8]])
p = M([12, 22, 15])                  # selling price per item
P = M([[12, 5], [22, 10], [15, 6]])  # columns: price, cost
REV = S @ p
assert np.allclose(REV, [950, 1255])
SP = S @ P
assert np.allclose(SP, [[950, 410], [1255, 555]])
assert np.allclose(SP[:, 0] - SP[:, 1], [540, 700])          # profit
assert np.allclose(S + S_WEEK2, [[58, 45, 22], [55, 75, 13]])
assert np.allclose(1.1 * p, [13.2, 24.2, 16.5])

# Quick check: 2A + B
QA, QB = M([[1, 0], [2, 3]]), M([[4, -1], [0, 2]])
assert np.allclose(2 * QA + QB, [[6, -1], [4, 8]])

# Not commutative
NA, NB = M([[1, 2], [0, 1]]), M([[1, 0], [1, 1]])
assert np.allclose(NA @ NB, [[3, 2], [1, 1]]) and np.allclose(NB @ NA, [[1, 2], [1, 3]])

# Composition in the matrix-transform visualizer: R = rotate 90 degrees, H = shear
R, H = M([[0, -1], [1, 0]]), M([[1, 1], [0, 1]])
HR, RH = H @ R, R @ H
assert np.allclose(HR, [[1, -1], [1, 0]]) and np.allclose(RH, [[0, -1], [1, 1]])

# Inverse of the A1.1 chai matrix, and solving with it
CHAI_A, CHAI_b = M([[3, 2], [1, 4]]), M([80, 100])
CHAI_INV = np.linalg.inv(CHAI_A)
assert np.allclose(CHAI_INV, M([[4, -2], [-1, 3]]) / 10)
assert np.allclose(CHAI_INV @ CHAI_b, [12, 22])

# Quick check inverse
assert np.allclose(np.linalg.inv(M([[2, 1], [1, 1]])), [[1, -1], [-1, 2]])

# Nilpotent counterexample: A != 0 but A @ A = 0;  AB = 0 with A, B != 0
NIL = M([[0, 1], [0, 0]])
assert np.allclose(NIL @ NIL, 0)
Z1, Z2 = M([[1, 1], [1, 1]]), M([[1, -1], [-1, 1]])
assert np.allclose(Z1 @ Z2, 0)

# Reinforce: three views of the same product
VA, VB = M([[1, 2], [3, 4]]), M([[5, 6], [7, 8]])
VAB = VA @ VB
assert np.allclose(VAB, [[19, 22], [43, 50]])

# Spot the error: (AB)^-1
assert np.allclose(np.linalg.inv(NA @ NB), np.linalg.inv(NB) @ np.linalg.inv(NA))

# Practice / quiz answers
assert np.allclose(M([[1, 2], [3, 4]]) @ M([[0, 1], [1, 0]]), [[2, 1], [4, 3]])           # pm-1
assert np.allclose(np.linalg.inv(M([[4, 7], [2, 6]])), [[0.6, -0.7], [-0.2, 0.4]])         # pm-3
assert np.allclose(M([[1, 2, 3], [4, 5, 6]]).T, [[1, 4], [2, 5], [3, 6]])                  # pm-4
assert 1 * 6 - 2 * 3 == 0                                                                  # pm-5: k = 1
assert np.allclose(M([[1, 0, 2], [-1, 3, 1]]) @ M([3, 1, 2]), [7, 2])                      # q1
QX, QY = M([[2, 1], [0, 3]]), M([[1, 4], [2, -1]])
assert (QX @ QY)[0, 1] == 7                                                                # q4
assert np.allclose(np.linalg.inv(CHAI_A), [[0.4, -0.2], [-0.1, 0.3]])                      # q6
F = M([[1, 1], [1, 0]])
assert np.linalg.matrix_power(F.astype(int), 10)[0, 1] == 55                               # apply m3


# Code-trace: computing a 2x2 product entry by entry
TRACE_CODE = """A = [[1, 2], [3, 4]]
B = [[5, 6], [7, 8]]
c11 = A[0][0]*B[0][0] + A[0][1]*B[1][0]
c12 = A[0][0]*B[0][1] + A[0][1]*B[1][1]
c21 = A[1][0]*B[0][0] + A[1][1]*B[1][0]
c22 = A[1][0]*B[0][1] + A[1][1]*B[1][1]
C = [[c11, c12], [c21, c22]]"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": {k: v for k, v in ns.items() if k in ("c11", "c12", "c21", "c22", "C")}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[-1]["vars"]["C"] == [[19, 22], [43, 50]] and TRACE[4]["vars"]["c21"] == 43
TRACE[0]["note"] = "A is 2 × 2."
TRACE[1]["note"] = "B is 2 × 2, so A @ B is defined and is 2 × 2."
TRACE[2]["note"] = "Row 1 of A · column 1 of B = 1·5 + 2·7."
TRACE[4]["note"] = "Row 2 of A · column 1 of B = 3·5 + 4·7."
TRACE[6]["note"] = "Same as VA @ VB in NumPy."


def mstr(a):
    """Format a small matrix for the LaTeX strings below, checked against numpy."""
    return " \\\\ ".join(" & ".join(f"{v:g}" for v in row) for row in np.atleast_2d(a))


# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "la-matrices",
    "slug": "02-matrices",
    "title": "Matrices",
    "glossary": [
        {"term": "matrix", "definition": "A rectangular table of numbers with $m$ rows and $n$ columns, written $A \\in \\mathbb{R}^{m \\times n}$."},
        {"term": "square matrix", "definition": "A matrix with the same number of rows and columns ($n \\times n$)."},
        {"term": "matrix product", "definition": "For $A$ ($m \\times n$) and $B$ ($n \\times k$), the $m \\times k$ matrix with entries $c_{ij} = \\sum_l a_{il} b_{lj}$: row $i$ of $A$ times column $j$ of $B$.", "latex": "AB"},
        {"term": "identity matrix", "definition": "The square matrix $I_n$ with 1s on the diagonal and 0s elsewhere. $AI = IA = A$.", "latex": "I_n"},
        {"term": "inverse", "definition": "For a square matrix $A$, the matrix $A^{-1}$ with $AA^{-1} = A^{-1}A = I$. Not every square matrix has one.", "latex": "A^{-1}"},
        {"term": "transpose", "definition": "The matrix $A^\\top$ whose rows are the columns of $A$: $(A^\\top)_{ij} = a_{ji}$.", "latex": "A^\\top"},
        {"term": "symmetric matrix", "definition": "A square matrix equal to its own transpose, $A = A^\\top$."},
        {"term": "Hadamard product", "definition": "Entry-by-entry multiplication of two matrices of the same size, written $A \\odot B$ (NumPy: `A * B`)."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Ravi Opens a Second Stall",
                 "content": "Business is good. Ravi now has a second stall run by his cousin Meena, and they sell three snacks: chai, samosa and vada. Last week's sales looked like this:\n\n- **Ravi:** 30 chai, 20 samosas, 10 vadas\n- **Meena:** 25 chai, 40 samosas, 5 vadas\n\nThat is a small table of numbers, 2 rows (stalls) by 3 columns (snacks). Ravi wants to know each stall's **revenue**, then its **cost**, then next week's totals. Every one of those questions turns out to be one matrix operation. A **matrix** is just a table of numbers, plus a set of rules for combining tables."},
                {"id": "u-def-matrix", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Matrix)",
                          "body": "An $m \\times n$ (read \"$m$ by $n$\") **[[matrix]]** is a rectangular table of real numbers with $m$ rows and $n$ columns:\n\n$$A = \\begin{bmatrix} a_{11} & a_{12} & \\cdots & a_{1n} \\\\ a_{21} & a_{22} & \\cdots & a_{2n} \\\\ \\vdots & & \\ddots & \\vdots \\\\ a_{m1} & a_{m2} & \\cdots & a_{mn} \\end{bmatrix}, \\qquad A \\in \\mathbb{R}^{m \\times n}.$$\n\nThe entry $a_{ij}$ sits in row $i$ and column $j$, the same convention as the coefficients $a_{ij}$ in the previous chapter. A matrix with one column is a **column vector**; one with one row is a **row vector**; one with $m = n$ is a **[[square matrix]]**."}},
                {"id": "u-sales-matrix", "type": "text",
                 "content": "The sales table becomes\n\n$$S = \\begin{bmatrix} " + mstr(S) + " \\end{bmatrix} \\quad \\begin{matrix} \\leftarrow \\text{Ravi} \\\\ \\leftarrow \\text{Meena} \\end{matrix}$$\n\nwith columns chai, samosa, vada. So $s_{23} = 5$ means Meena sold 5 vadas. The *order* of the indices matters: row first, then column, always."},
                {"id": "u-qc-size", "type": "quick-check",
                 "data": {"question": "What size is $S$, and what is $s_{12}$?",
                          "format": "choice",
                          "options": ["$3 \\times 2$, and $s_{12} = 25$", "$2 \\times 3$, and $s_{12} = 20$", "$2 \\times 3$, and $s_{12} = 25$", "$3 \\times 2$, and $s_{12} = 20$"],
                          "answer": 1,
                          "explanation": "2 rows (stalls) by 3 columns (snacks). $s_{12}$ is row 1 (Ravi), column 2 (samosa): 20."}},
                {"id": "u-add-scale", "type": "text",
                 "content": "**Adding and scaling.** Two matrices of the **same size** add entry by entry. If this week's sales are $S_2 = \\begin{bmatrix} " + mstr(S_WEEK2) + " \\end{bmatrix}$, the two-week total is\n\n$$S + S_2 = \\begin{bmatrix} " + mstr(S + S_WEEK2) + " \\end{bmatrix}.$$\n\nMultiplying by a number (a **scalar**) multiplies every entry: if all prices rise by 10%, the price vector $\\mathbf{p} = (12, 22, 15)$ becomes $1.1\\,\\mathbf{p} = (13.2, 24.2, 16.5)$.\n\nA $2 \\times 3$ matrix and a $3 \\times 2$ matrix **cannot** be added: there is no sensible way to pair up their entries."},
                {"id": "u-qc-add", "type": "quick-check",
                 "data": {"question": "Compute $2A + B$ for $A = \\begin{bmatrix} " + mstr(QA) + " \\end{bmatrix}$ and $B = \\begin{bmatrix} " + mstr(QB) + " \\end{bmatrix}$.",
                          "format": "matrix", "rows": 2, "cols": 2, "answer": (2 * QA + QB).astype(int).tolist(),
                          "explanation": "Double every entry of $A$, then add $B$ entry by entry: $\\begin{bmatrix} 2+4 & 0-1 \\\\ 4+0 & 6+2 \\end{bmatrix}$."}},
                {"id": "u-matvec", "type": "text",
                 "content": "**Matrix times vector: revenue.** Ravi's revenue is $30 \\cdot 12 + 20 \\cdot 22 + 10 \\cdot 15 = 950$: his row of $S$, multiplied entry by entry with the prices, then added up. Meena's is $25 \\cdot 12 + 40 \\cdot 22 + 5 \\cdot 15 = 1255$. Doing this for every row at once is the **matrix-vector product**:\n\n$$S\\mathbf{p} = \\begin{bmatrix} " + mstr(S) + " \\end{bmatrix} \\begin{bmatrix} 12 \\\\ 22 \\\\ 15 \\end{bmatrix} = \\begin{bmatrix} 950 \\\\ 1255 \\end{bmatrix}.$$\n\nThis is exactly the $A\\mathbf{x}$ from the last chapter. Each row gives one equation's left-hand side, and in the column picture it is $12 \\times$ (chai column) $+\\, 22 \\times$ (samosa column) $+\\, 15 \\times$ (vada column)."},
                {"id": "u-def-product", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Matrix product)",
                          "body": "For $A \\in \\mathbb{R}^{m \\times n}$ and $B \\in \\mathbb{R}^{n \\times k}$, the **[[matrix product]]** $C = AB \\in \\mathbb{R}^{m \\times k}$ has entries\n\n$$c_{ij} = \\sum_{l=1}^{n} a_{il}\\, b_{lj} = a_{i1}b_{1j} + a_{i2}b_{2j} + \\dots + a_{in}b_{nj}.$$\n\nIn words: **entry $(i, j)$ of $AB$ is row $i$ of $A$ times column $j$ of $B$**, multiplied entry by entry and added. The product only exists when the **inner sizes match**: $A$ must have as many columns as $B$ has rows."}},
                {"id": "u-sizes", "type": "formula-intuition",
                 "data": {"formula": "\\underbrace{A}_{m \\times \\mathbf{n}}\\;\\underbrace{B}_{\\mathbf{n} \\times k} = \\underbrace{C}_{m \\times k}",
                          "symbols": [{"symbol": "m", "meaning": "rows of A = rows of the result"},
                                      {"symbol": "n", "meaning": "must match: columns of A and rows of B (they 'cancel')"},
                                      {"symbol": "k", "meaning": "columns of B = columns of the result"}]},
                 "content": "The size rule",
                 "meta": {"insight": "Write the sizes side by side: $(2 \\times \\mathbf{3})(\\mathbf{3} \\times 2)$. If the inner numbers match, the outer ones give the result's size, here $2 \\times 2$."}},
                {"id": "u-we-cost", "type": "worked-example", "title": "Revenue and cost for both stalls in one product",
                 "data": [
                     {"label": "Set up", "content": "Put prices **and** costs side by side as columns: $P = \\begin{bmatrix} " + mstr(P) + " \\end{bmatrix}$ (column 1 = price, column 2 = cost; rows = chai, samosa, vada)."},
                     {"label": "Check sizes", "content": "$S$ is $2 \\times 3$ and $P$ is $3 \\times 2$, so $SP$ exists and is $2 \\times 2$."},
                     {"label": "Entry (1, 1): Ravi's revenue", "content": "Row 1 of $S$ · column 1 of $P$: $30 \\cdot 12 + 20 \\cdot 22 + 10 \\cdot 15 = 950$."},
                     {"label": "Entry (1, 2): Ravi's cost", "content": "Row 1 of $S$ · column 2 of $P$: $30 \\cdot 5 + 20 \\cdot 10 + 10 \\cdot 6 = 410$."},
                     {"label": "Entries in row 2: Meena", "content": "Revenue $25 \\cdot 12 + 40 \\cdot 22 + 5 \\cdot 15 = 1255$, cost $25 \\cdot 5 + 40 \\cdot 10 + 5 \\cdot 6 = 555$."},
                     {"label": "Result", "content": "$$SP = \\begin{bmatrix} " + mstr(SP) + " \\end{bmatrix}$$ Rows are stalls, columns are (revenue, cost). Profit: Ravi ₹540, Meena ₹700."}],
                 "meta": {"insight": "The product's rows come from $S$ (stalls) and its columns come from $P$ (price, cost). Reading the labels of the outer sizes tells you what the result means."}},
                {"id": "u-fill-entry", "type": "fill-step", "title": "Your turn: one entry of a product",
                 "data": {"steps": [
                     {"content": "$A = \\begin{bmatrix} 1 & 2 \\\\ 3 & 4 \\end{bmatrix},\\; B = \\begin{bmatrix} 5 & 6 \\\\ 7 & 8 \\end{bmatrix}$. Find $(AB)_{21}$."},
                     {"content": "Row 2 of $A$ is $(3, 4)$; column 1 of $B$ is $(5, 7)$."},
                     {"blank": True, "prompt": "$(AB)_{21} = 3 \\cdot 5 + 4 \\cdot 7 = \\;?$", "format": "numeric", "answer": str(int(VAB[1, 0]))},
                     {"content": "The full product is $AB = \\begin{bmatrix} " + mstr(VAB) + " \\end{bmatrix}$."}],
                     "explanation": "$15 + 28 = 43$."}},
                {"id": "u-qc-shape", "type": "quick-check",
                 "data": {"question": "$A$ is $3 \\times 2$ and $B$ is $2 \\times 4$. What about $AB$ and $BA$?",
                          "format": "choice",
                          "options": ["$AB$ is $3 \\times 4$; $BA$ is not defined", "Both are $3 \\times 4$", "$AB$ is $2 \\times 2$; $BA$ is $4 \\times 3$", "Neither is defined"],
                          "answer": 0,
                          "explanation": "$(3 \\times \\mathbf{2})(\\mathbf{2} \\times 4)$ matches, giving $3 \\times 4$. $(2 \\times \\mathbf{4})(\\mathbf{3} \\times 2)$ does not match."}},
                {"id": "u-not-commutative", "type": "callout",
                 "data": {"variant": "warning", "label": "Order matters: AB ≠ BA",
                          "body": "With numbers, $3 \\times 5 = 5 \\times 3$. With matrices, swapping the order usually changes the answer, and sometimes $BA$ doesn't even exist. Even for square matrices:\n\n$$\\begin{bmatrix} " + mstr(NA) + " \\end{bmatrix}\\begin{bmatrix} " + mstr(NB) + " \\end{bmatrix} = \\begin{bmatrix} " + mstr(NA @ NB) + " \\end{bmatrix}, \\qquad \\begin{bmatrix} " + mstr(NB) + " \\end{bmatrix}\\begin{bmatrix} " + mstr(NA) + " \\end{bmatrix} = \\begin{bmatrix} " + mstr(NB @ NA) + " \\end{bmatrix}.$$\n\nWe say matrix multiplication is **not commutative**. Always keep track of which matrix is on the left."}},
                {"id": "u-viz-compose", "type": "visualizer", "title": "A matrix moves the plane, and order matters",
                 "data": {"lens": "matrix-transform", "visualizerData": {
                     "matrix": HR.astype(int).tolist(),
                     "editable": True, "animate": True,
                     "show": ["grid", "basis", "unit-square"],
                     # Basis vectors come from show: ['basis']; extra vectors here would duplicate them.
                     "presets": [
                         {"label": "R: rotate 90°", "matrix": R.astype(int).tolist()},
                         {"label": "H: shear", "matrix": H.astype(int).tolist()},
                         {"label": "HR: rotate, then shear", "matrix": HR.astype(int).tolist()},
                         {"label": "RH: shear, then rotate", "matrix": RH.astype(int).tolist()}]}}},
                {"id": "u-compose-text", "type": "text",
                 "content": "A $2 \\times 2$ matrix can be seen as an action on the plane: it sends each point $\\mathbf{x}$ to $A\\mathbf{x}$. Use the presets above. $R$ rotates by 90° and $H$ shears. The product $HR$ means **first apply $R$, then $H$**, since $HR\\mathbf{x} = H(R\\mathbf{x})$, reading right to left. Compare the shapes for $HR$ and $RH$: different actions, different matrices. That is the geometric reason $AB \\neq BA$. You'll study matrices as maps properly in Linear Mappings (chapter 7)."},
                {"id": "u-prediction-assoc", "type": "prediction-prompt",
                 "content": "Order matters, but does **grouping**? For matrices where the sizes work, is $(AB)C$ always equal to $A(BC)$?",
                 "data": {"options": ["Yes, always", "No, not in general"],
                          "answer": "Yes, always.",
                          "explanation": "Matrix multiplication is **associative**. Both sides mean \"apply $C$, then $B$, then $A$\", so you can bracket however is cheapest to compute. You just can't reorder."}},
                {"id": "u-properties", "type": "comparison",
                 "data": {"headers": ["Property", "Rule", "True for matrices?"],
                          "items": [
                              ["Associative", "$(AB)C = A(BC)$", "✓ always"],
                              ["Distributive", "$A(B + C) = AB + AC$, and $(A + B)C = AC + BC$", "✓ always"],
                              ["Scalars move freely", "$A(\\lambda B) = \\lambda(AB)$", "✓ always"],
                              ["Commutative", "$AB = BA$", "✗ not in general"],
                              ["No zero divisors", "$AB = 0 \\Rightarrow A = 0$ or $B = 0$", "✗ false (see the counterexample below)"]]}},
                {"id": "u-identity", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Identity matrix)",
                          "body": "The $n \\times n$ **[[identity matrix]]** has 1s on the main diagonal and 0s everywhere else:\n\n$$I_3 = \\begin{bmatrix} 1 & 0 & 0 \\\\ 0 & 1 & 0 \\\\ 0 & 0 & 1 \\end{bmatrix}.$$\n\nIt is the matrix version of the number 1: $AI = A$ and $IA = A$ for every $A$ of matching size. As a map, it leaves every point where it is."}},
                {"id": "u-inverse", "type": "text",
                 "content": "**Undoing a matrix: the inverse.** For numbers, $5 \\cdot \\tfrac{1}{5} = 1$. For a square matrix $A$, the **[[inverse]]** $A^{-1}$ is the matrix with\n\n$$AA^{-1} = A^{-1}A = I.$$\n\nIf $A$ rotates the plane by 90°, $A^{-1}$ rotates it back. But some matrices destroy information and can't be undone: a matrix that squashes the whole plane onto a line sends many points to the same place, and no matrix can unsquash them. Such matrices are called **singular** (non-invertible); the others are **invertible** (regular). Only square matrices can have inverses."},
                {"id": "u-inverse-2x2", "type": "callout",
                 "data": {"variant": "theorem", "label": "Theorem (Inverse of a 2 × 2 matrix)",
                          "body": "$A = \\begin{bmatrix} a & b \\\\ c & d \\end{bmatrix}$ is invertible exactly when $ad - bc \\neq 0$, and then\n\n$$A^{-1} = \\frac{1}{ad - bc}\\begin{bmatrix} d & -b \\\\ -c & a \\end{bmatrix}.$$\n\nSwap the diagonal, negate the off-diagonal, divide by $ad - bc$. That is the same number that decided in chapter 1 whether a $2 \\times 2$ system has a unique solution. Not a coincidence.",
                          "proof": "Multiply out:\n\n$$\\begin{bmatrix} a & b \\\\ c & d \\end{bmatrix}\\begin{bmatrix} d & -b \\\\ -c & a \\end{bmatrix} = \\begin{bmatrix} ad - bc & -ab + ba \\\\ cd - dc & -cb + da \\end{bmatrix} = (ad - bc)\\, I.$$\n\nDividing by $ad - bc$ (allowed when it isn't 0) gives $AA^{-1} = I$; the product in the other order works the same way. If $ad - bc = 0$, the columns of $A$ are parallel, $A$ squashes the plane onto a line, and no inverse exists."}},
                {"id": "u-qc-inverse", "type": "quick-check",
                 "data": {"question": "Find the inverse of $\\begin{bmatrix} 2 & 1 \\\\ 1 & 1 \\end{bmatrix}$.",
                          "format": "matrix", "rows": 2, "cols": 2, "answer": [[1, -1], [-1, 2]],
                          "explanation": "$ad - bc = 2 - 1 = 1$, so $A^{-1} = \\begin{bmatrix} 1 & -1 \\\\ -1 & 2 \\end{bmatrix}$. Check: $AA^{-1} = I$ ✓"}},
                {"id": "u-solve-with-inverse", "type": "text",
                 "content": "**Inverses solve systems.** If $A$ is invertible, multiply both sides of $A\\mathbf{x} = \\mathbf{b}$ on the left by $A^{-1}$:\n\n$$\\mathbf{x} = A^{-1}\\mathbf{b}.$$\n\nFor the chai puzzle, $A = \\begin{bmatrix} 3 & 2 \\\\ 1 & 4 \\end{bmatrix}$ has $ad - bc = 10$, so $A^{-1} = \\tfrac{1}{10}\\begin{bmatrix} 4 & -2 \\\\ -1 & 3 \\end{bmatrix}$ and\n\n$$\\mathbf{x} = \\tfrac{1}{10}\\begin{bmatrix} 4 & -2 \\\\ -1 & 3 \\end{bmatrix}\\begin{bmatrix} 80 \\\\ 100 \\end{bmatrix} = \\tfrac{1}{10}\\begin{bmatrix} 120 \\\\ 220 \\end{bmatrix} = \\begin{bmatrix} 12 \\\\ 22 \\end{bmatrix}.$$\n\nThe same prices as before. In real code, though, we use `np.linalg.solve(A, b)` rather than computing `inv(A) @ b`: it is faster and more accurate. The inverse is mainly a tool for *thinking* and for algebra."},
                {"id": "u-transpose", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Transpose)",
                          "body": "The **[[transpose]]** of $A \\in \\mathbb{R}^{m \\times n}$ is $A^\\top \\in \\mathbb{R}^{n \\times m}$: its rows are the columns of $A$, so $(A^\\top)_{ij} = a_{ji}$.\n\n$$\\begin{bmatrix} 1 & 2 & 3 \\\\ 4 & 5 & 6 \\end{bmatrix}^\\top = \\begin{bmatrix} 1 & 4 \\\\ 2 & 5 \\\\ 3 & 6 \\end{bmatrix}.$$\n\nUseful rules: $(A^\\top)^\\top = A$, $(A + B)^\\top = A^\\top + B^\\top$, $(AB)^\\top = B^\\top A^\\top$, and $(A^{-1})^\\top = (A^\\top)^{-1}$. A square matrix with $A = A^\\top$ (a mirror image across the diagonal) is called a [[symmetric matrix]]."}},
                {"id": "u-pitfall-order", "type": "pitfall",
                 "meta": {"misconception": "$(AB)^\\top = A^\\top B^\\top$ and $(AB)^{-1} = A^{-1}B^{-1}$.",
                          "correction": "Both **reverse the order**: $(AB)^\\top = B^\\top A^\\top$ and $(AB)^{-1} = B^{-1}A^{-1}$. Think of socks and shoes: you put on socks, then shoes; to undo it you take off the shoes first. A quick check: if $A$ is $2 \\times 3$ and $B$ is $3 \\times 4$, then $A^\\top B^\\top$ is $(3 \\times 2)(4 \\times 3)$, which isn't even defined."}},
                {"id": "u-counterexample", "type": "counterexample", "title": "A nonzero matrix whose square is zero",
                 "content": "$$N = \\begin{bmatrix} 0 & 1 \\\\ 0 & 0 \\end{bmatrix}, \\qquad N^2 = \\begin{bmatrix} 0 & 0 \\\\ 0 & 0 \\end{bmatrix}.$$\n\nAnd two nonzero matrices can multiply to zero: $\\begin{bmatrix} 1 & 1 \\\\ 1 & 1 \\end{bmatrix}\\begin{bmatrix} 1 & -1 \\\\ -1 & 1 \\end{bmatrix} = 0$.",
                 "meta": {"misconception": "Matrices behave like numbers: if $AB = 0$ then $A = 0$ or $B = 0$, and you can cancel matrices from both sides of an equation.",
                          "correction": "Neither is true in general. You can only \"cancel\" $A$ from $AB = AC$ when $A$ is invertible (multiply both sides by $A^{-1}$)."}},
                {"id": "u-deeper-hadamard", "type": "go-deeper", "title": "The other multiplication: entry by entry",
                 "content": "Machine learning code also uses the **[[Hadamard product]]** $A \\odot B$: multiply matching entries, for two matrices of the same size. In NumPy, `A * B` is the Hadamard product and `A @ B` is the matrix product, a classic source of silent bugs (both run without error for square matrices). The Hadamard product *is* commutative, and it appears in gating (LSTMs), masking (attention) and dropout.",
                 "data": {"level": "optional"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "A dataset is a matrix $X$ with one **row per example** and one **column per feature**: 1,000 houses with 5 features is $X \\in \\mathbb{R}^{1000 \\times 5}$. A linear model with weights $\\mathbf{w} \\in \\mathbb{R}^5$ predicts every house at once with $X\\mathbf{w}$, a single matrix-vector product. A neural-network layer computes $W\\mathbf{x} + \\mathbf{b}$, and for a whole batch, $XW^\\top$, which is where the transpose shows up constantly. GPUs exist largely because they multiply matrices extremely fast."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "An $m \\times n$ matrix has $m$ rows and $n$ columns; $a_{ij}$ is row $i$, column $j$.",
                     "Add or scale entry by entry (same size only).",
                     "$(AB)_{ij}$ = row $i$ of $A$ times column $j$ of $B$. Needs inner sizes to match: $(m \\times n)(n \\times k) = m \\times k$.",
                     "Matrix multiplication is associative and distributive, but **not** commutative.",
                     "$A^{-1}$ undoes $A$ ($AA^{-1} = I$). It exists only for some square matrices; for $2 \\times 2$, exactly when $ad - bc \\neq 0$.",
                     "Transposing swaps rows and columns. Transposes and inverses of products reverse the order."],
                     "formulas": ["c_{ij} = \\sum_{l} a_{il} b_{lj}",
                                  "\\begin{bmatrix} a & b \\\\ c & d \\end{bmatrix}^{-1} = \\frac{1}{ad - bc}\\begin{bmatrix} d & -b \\\\ -c & a \\end{bmatrix}",
                                  "(AB)^\\top = B^\\top A^\\top, \\quad (AB)^{-1} = B^{-1}A^{-1}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-three-views", "type": "worked-example", "title": "Three ways to see the same product",
                 "data": [
                     {"label": "The product", "content": "$A = \\begin{bmatrix} 1 & 2 \\\\ 3 & 4 \\end{bmatrix},\\; B = \\begin{bmatrix} 5 & 6 \\\\ 7 & 8 \\end{bmatrix},\\; AB = \\begin{bmatrix} " + mstr(VAB) + " \\end{bmatrix}$"},
                     {"label": "View 1: entries (row · column)", "content": "$(AB)_{12} = 1 \\cdot 6 + 2 \\cdot 8 = 22$. Good for computing one number."},
                     {"label": "View 2: columns", "content": "Column $j$ of $AB$ is $A$ times column $j$ of $B$: $A\\begin{bmatrix} 5 \\\\ 7 \\end{bmatrix} = 5\\begin{bmatrix} 1 \\\\ 3 \\end{bmatrix} + 7\\begin{bmatrix} 2 \\\\ 4 \\end{bmatrix} = \\begin{bmatrix} 19 \\\\ 43 \\end{bmatrix}$. Each column of the result is a mix of the columns of $A$: the column picture from chapter 1."},
                     {"label": "View 3: rows", "content": "Row $i$ of $AB$ is row $i$ of $A$ times $B$: $(3, 4)\\,B = 3\\,(5, 6) + 4\\,(7, 8) = (43, 50)$. Each row of the result mixes the rows of $B$."}],
                 "meta": {"insight": "All three give the same matrix. Pick the view that makes your current question easiest: entries for a single number, columns for $A\\mathbf{x}$-style thinking, rows for data matrices where each row is an example."}},
                {"id": "r-code-numpy", "type": "runnable-code", "title": "Matrices in NumPy",
                 "data": {"code": "import numpy as np\n\nS = np.array([[30, 20, 10],     # Ravi\n              [25, 40, 5]])     # Meena\nP = np.array([[12, 5],          # chai:   price, cost\n              [22, 10],         # samosa\n              [15, 6]])         # vada\n\nprint(S.shape, P.shape)   # sizes\nprint(S @ P)              # revenue and cost per stall\nprint(S.T.shape)          # transpose flips the shape\n\nA = np.array([[3, 2], [1, 4]])\nprint(np.linalg.inv(A))   # the inverse from the lesson\nprint(np.allclose(A @ np.linalg.inv(A), np.eye(2)))",
                          "editable": True, "packages": ["numpy"],
                          "expectedOutput": "(2, 3) (3, 2)\n[[ 950  410]\n [1255  555]]\n(3, 2)\n[[ 0.4 -0.2]\n [-0.1  0.3]]\nTrue"}},
                {"id": "r-trace", "type": "code-trace", "title": "A 2 × 2 product, entry by entry",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 4, "variable": "c21", "answer": "43"}]}},
                {"id": "r-code-rules", "type": "runnable-code", "title": "Test the rules on random matrices",
                 "data": {"code": "import numpy as np\nrng = np.random.default_rng(0)\nA = rng.integers(-5, 5, size=(2, 3))\nB = rng.integers(-5, 5, size=(3, 4))\nC = rng.integers(-5, 5, size=(4, 2))\n\nprint('(AB)C == A(BC):  ', np.array_equal((A @ B) @ C, A @ (B @ C)))\nprint('(AB)^T == B^T A^T:', np.array_equal((A @ B).T, B.T @ A.T))\n\nX = rng.integers(-5, 5, size=(2, 2))\nY = rng.integers(-5, 5, size=(2, 2))\nprint('XY == YX:         ', np.array_equal(X @ Y, Y @ X))\n\n# Try it: replace B.T @ A.T with A.T @ B.T. What happens, and why?",
                          "editable": True, "packages": ["numpy"],
                          "expectedOutput": "(AB)C == A(BC):   True\n(AB)^T == B^T A^T: True\nXY == YX:          False"}},
                {"id": "r-matching", "type": "matching", "title": "NumPy ↔ maths",
                 "data": {"left": ["`A @ B`", "`A * B`", "`A.T`", "`np.linalg.inv(A)`", "`np.eye(3)`"],
                          "right": ["Matrix product $AB$", "Hadamard (entry-by-entry) product $A \\odot B$", "Transpose $A^\\top$", "Inverse $A^{-1}$", "Identity matrix $I_3$"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "The one to watch is `*`: in NumPy it multiplies entry by entry. The matrix product is `@`."}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the mistake",
                 "data": {"mode": "math",
                          "lines": ["We want to undo $C = AB$, where $A$ and $B$ are invertible.",
                                    "Guess: $C^{-1} = A^{-1}B^{-1}$.",
                                    "Check: $C\\,C^{-1} = AB\\,A^{-1}B^{-1}$.",
                                    "$= A A^{-1} B B^{-1}$, by swapping $B$ and $A^{-1}$ in the middle,",
                                    "$= I \\cdot I = I$, so the guess is right."],
                          "errorLine": 3,
                          "explanation": "Swapping $B$ and $A^{-1}$ uses commutativity, which matrices don't have. The correct inverse is $B^{-1}A^{-1}$: then $AB\\,B^{-1}A^{-1} = A\\,I\\,A^{-1} = I$, using only associativity."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Size of $AB$ if $A$ is $m \\times n$ and $B$ is $n \\times k$", "back": "$m \\times k$"},
                     {"front": "$(AB)_{ij}$", "back": "Row $i$ of $A$ times column $j$ of $B$."},
                     {"front": "Is $AB = BA$?", "back": "Not in general. Matrix multiplication is not commutative."},
                     {"front": "$\\begin{bmatrix} a & b \\\\ c & d \\end{bmatrix}^{-1}$", "back": "$\\frac{1}{ad - bc}\\begin{bmatrix} d & -b \\\\ -c & a \\end{bmatrix}$, if $ad - bc \\neq 0$"},
                     {"front": "$(AB)^\\top$", "back": "$B^\\top A^\\top$ (order reverses)"},
                     {"front": "Symmetric matrix", "back": "$A = A^\\top$"},
                     {"front": "`A * B` in NumPy", "back": "Entry-by-entry (Hadamard) product, not the matrix product."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain why $AB$ and $BA$ are usually different, using the idea of a matrix as an action on the plane.",
                          "minChars": 80,
                          "modelAnswer": "A matrix moves points of the plane: it rotates, stretches or shears them. $AB$ means \"apply $B$ first, then $A$\", while $BA$ applies them in the other order. Doing two actions in a different order usually ends somewhere different (rotating then shearing is not shearing then rotating), so the two products are different matrices.",
                          "rubric": ["Treats each matrix as an action/transformation", "Says $AB$ applies $B$ first, then $A$", "Gives or describes an example where the order changes the result"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "If $S$ is $2 \\times 3$ (stalls × snacks), what size must a matrix $Q$ be so that $SQ$ gives, for each stall, 4 different numbers (revenue, cost, tax, tips)?",
                 "solution": "$Q$ must be $3 \\times 4$: 3 rows to match the 3 snacks, 4 columns for the 4 quantities. Then $SQ$ is $2 \\times 4$."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "Show that $A^\\top A$ is always symmetric, for any matrix $A$.",
                 "solution": "$(A^\\top A)^\\top = A^\\top (A^\\top)^\\top = A^\\top A$, using $(XY)^\\top = Y^\\top X^\\top$ and $(A^\\top)^\\top = A$. This matrix shows up in linear regression (the normal equations)."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "Why can't a $2 \\times 3$ matrix have an inverse?",
                 "solution": "$AA^{-1} = I$ and $A^{-1}A = I$ would need $A^{-1}$ to be $3 \\times 2$, and the two products would be $2 \\times 2$ and $3 \\times 3$, which can't both be identity matrices of the same size. Inverses are defined only for square matrices."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-matrix",
                     "question": "Compute $AB$ for $A = \\begin{bmatrix} 1 & 2 \\\\ 3 & 4 \\end{bmatrix}$ and $B = \\begin{bmatrix} 0 & 1 \\\\ 1 & 0 \\end{bmatrix}$.",
                     "rows": 2, "cols": 2, "answer": [[2, 1], [4, 3]],
                     "hint": "$B$ swaps the columns of $A$. Check one entry with row · column."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "$A$ is $3 \\times 4$ and $B$ is $4 \\times 2$. How many entries does $AB$ have?",
                     "answer": "6", "hint": "First find the size of $AB$."},
                    {"id": "pm-3", "type": "math-matrix",
                     "question": "Find the inverse of $\\begin{bmatrix} 4 & 7 \\\\ 2 & 6 \\end{bmatrix}$ (decimals are fine).",
                     "rows": 2, "cols": 2, "answer": [[0.6, -0.7], [-0.2, 0.4]], "tolerance": 0.001,
                     "hint": "$ad - bc = 24 - 14 = 10$. Swap, negate, divide."},
                    {"id": "pm-4", "type": "math-matrix",
                     "question": "Write the transpose of $\\begin{bmatrix} 1 & 2 & 3 \\\\ 4 & 5 & 6 \\end{bmatrix}$.",
                     "rows": 3, "cols": 2, "answer": [[1, 4], [2, 5], [3, 6]],
                     "hint": "The first row becomes the first column."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "For which value of $k$ is $\\begin{bmatrix} k & 2 \\\\ 3 & 6 \\end{bmatrix}$ **not** invertible?",
                     "answer": "1", "hint": "Set $ad - bc = 0$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `transpose(A)` for a matrix stored as a **list of lists** (no NumPy). It should work for any size, including non-square.",
                     "initialCode": "def transpose(A):\n    # TODO: return a new list of lists whose rows are the columns of A\n    pass\n\nprint(transpose([[1, 2, 3], [4, 5, 6]]))",
                     "solution": "def transpose(A):\n    rows, cols = len(A), len(A[0])\n    return [[A[i][j] for i in range(rows)] for j in range(cols)]\n\nprint(transpose([[1, 2, 3], [4, 5, 6]]))",
                     "expected": "[[1, 4], [2, 5], [3, 6]]",
                     "tests": "import numpy as np\nassert transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]\nassert transpose([[7]]) == [[7]]\nassert transpose([[1], [2], [3]]) == [[1, 2, 3]], 'a column becomes a row'\nrng = np.random.default_rng(1)\nfor shape in [(2, 5), (4, 4), (3, 1)]:\n    M = rng.integers(-9, 9, size=shape).tolist()\n    assert transpose(M) == np.array(M).T.tolist(), f'wrong result for a {shape} matrix'\nM = [[1, 2], [3, 4]]\nT = transpose(M)\nassert M == [[1, 2], [3, 4]], 'do not change the input matrix'",
                     "hints": ["The result has `len(A[0])` rows and `len(A)` columns.", "Entry `(j, i)` of the result is `A[i][j]`.", "A nested list comprehension does it in one line."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `inverse_2x2(A)` using the formula from the lesson. `A` is a 2 × 2 NumPy array. Raise `ValueError` if the matrix is singular ($|ad - bc| < 10^{-12}$).",
                     "initialCode": "import numpy as np\n\ndef inverse_2x2(A):\n    a, b = A[0]\n    c, d = A[1]\n    # TODO 1: compute det = ad - bc; raise ValueError if it is (almost) 0\n    # TODO 2: return (1/det) * [[d, -b], [-c, a]] as a NumPy array\n    pass\n\nprint(inverse_2x2(np.array([[3, 2], [1, 4]])))",
                     "solution": "import numpy as np\n\ndef inverse_2x2(A):\n    a, b = A[0]\n    c, d = A[1]\n    det = a * d - b * c\n    if abs(det) < 1e-12:\n        raise ValueError('matrix is singular')\n    return np.array([[d, -b], [-c, a]], dtype=float) / det\n\nprint(inverse_2x2(np.array([[3, 2], [1, 4]])))",
                     "expected": "[[ 0.4 -0.2]\n [-0.1  0.3]]",
                     "tests": "import numpy as np\nA = np.array([[3, 2], [1, 4]])\nassert np.allclose(inverse_2x2(A), [[0.4, -0.2], [-0.1, 0.3]])\nassert np.allclose(A @ inverse_2x2(A), np.eye(2)), 'A times its inverse should be I'\nfor M in [np.array([[2, 1], [1, 1]]), np.array([[0, -1], [1, 0]]), np.array([[4.0, 7.0], [2.0, 6.0]])]:\n    assert np.allclose(inverse_2x2(M), np.linalg.inv(M))\ntry:\n    inverse_2x2(np.array([[1, 2], [2, 4]]))\n    raise AssertionError('a singular matrix should raise ValueError')\nexcept ValueError:\n    pass",
                     "hints": ["`det = a*d - b*c`", "`raise ValueError('singular')` when `abs(det) < 1e-12`.", "Build `np.array([[d, -b], [-c, a]], dtype=float)` and divide by `det`."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "$A$ is $2 \\times 3$ and $B$ is $3 \\times 2$. Which of these is **not** defined?",
                     "options": ["$AB$", "$BA$", "$A + B$", "$A^\\top + B$"], "correctAnswer": 2,
                     "explanation": "Addition needs the same size, and $2 \\times 3 \\neq 3 \\times 2$. Both products are defined ($2 \\times 2$ and $3 \\times 3$), and $A^\\top$ is $3 \\times 2$, the same size as $B$."},
                    {"id": "pcon-2", "question": "What is $(AB)^\\top$?",
                     "options": ["$A^\\top B^\\top$", "$B^\\top A^\\top$", "$BA$", "$(BA)^\\top$"], "correctAnswer": 1,
                     "explanation": "Transposing a product reverses the order: $(AB)^\\top = B^\\top A^\\top$."},
                    {"id": "pcon-3", "question": "Your data matrix $X$ is $500 \\times 20$ (500 examples, 20 features). To get one prediction per example with $X\\mathbf{w}$, what shape must $\\mathbf{w}$ be?",
                     "options": ["$500 \\times 1$", "$20 \\times 1$", "$1 \\times 20$", "$20 \\times 500$"], "correctAnswer": 1,
                     "explanation": "$(500 \\times \\mathbf{20})(\\mathbf{20} \\times 1) = 500 \\times 1$: one number per example."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "matrix", "dimension": "Numerical", "rows": 2, "cols": 1,
             "question": "Compute $\\begin{bmatrix} 1 & 0 & 2 \\\\ -1 & 3 & 1 \\end{bmatrix}\\begin{bmatrix} 3 \\\\ 1 \\\\ 2 \\end{bmatrix}$.",
             "correctAnswer": [[7], [2]],
             "explanation": "Row 1: $3 + 0 + 4 = 7$. Row 2: $-3 + 3 + 2 = 2$."},
            {"id": "q2", "type": "mcq", "dimension": "Theory",
             "question": "$A$ is $2 \\times 3$ and $B$ is $4 \\times 3$. What is the size of $AB^\\top$?",
             "options": ["$2 \\times 4$", "$4 \\times 2$", "$3 \\times 3$", "Not defined"], "correctAnswer": 0,
             "explanation": "$B^\\top$ is $3 \\times 4$, so $(2 \\times \\mathbf{3})(\\mathbf{3} \\times 4) = 2 \\times 4$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "For any two $n \\times n$ matrices, $AB = BA$.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False. For example $\\begin{bmatrix} 1 & 2 \\\\ 0 & 1 \\end{bmatrix}$ and $\\begin{bmatrix} 1 & 0 \\\\ 1 & 1 \\end{bmatrix}$ give different products in the two orders."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "For $A = \\begin{bmatrix} " + mstr(QX) + " \\end{bmatrix}$ and $B = \\begin{bmatrix} " + mstr(QY) + " \\end{bmatrix}$, what is the entry $(AB)_{12}$?",
             "correctAnswer": str(int((QX @ QY)[0, 1])),
             "hint": "Row 1 of $A$, column 2 of $B$.",
             "explanation": "$(2, 1) \\cdot (4, -1) = 8 - 1 = 7$."},
            {"id": "q5", "type": "multi-select", "dimension": "Theory",
             "question": "Which of these are true for **all** matrices of compatible sizes? (Select all.)",
             "options": ["$(AB)C = A(BC)$", "$AB = BA$", "$(A + B)^\\top = A^\\top + B^\\top$", "$(AB)^\\top = A^\\top B^\\top$", "$A(B + C) = AB + AC$"],
             "correctAnswer": [0, 2, 4],
             "explanation": "Associativity, the transpose of a sum, and distributivity always hold. Products don't commute, and the transpose of a product reverses the order."},
            {"id": "q6", "type": "matrix", "dimension": "Numerical", "rows": 2, "cols": 2, "tolerance": 0.001,
             "question": "Find the inverse of $\\begin{bmatrix} 3 & 2 \\\\ 1 & 4 \\end{bmatrix}$ (the chai matrix). Decimals are fine.",
             "correctAnswer": [[0.4, -0.2], [-0.1, 0.3]],
             "explanation": "$ad - bc = 10$, so $A^{-1} = \\tfrac{1}{10}\\begin{bmatrix} 4 & -2 \\\\ -1 & 3 \\end{bmatrix}$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "`X` holds 100 examples with 3 features each, and `w` has 3 weights. This line crashes with a shape error. What's the fix?",
             "code": "import numpy as np\nX = np.random.rand(100, 3)\nw = np.array([0.5, -1.0, 2.0])\npredictions = w @ X   # ValueError: shapes mismatch",
             "options": ["Use `X @ w`: (100 × 3)(3) gives 100 predictions", "Use `X * w` instead", "Transpose `w` with `w.T`", "Use `np.linalg.inv(X) @ w`"],
             "correctAnswer": 0,
             "explanation": "`w @ X` tries $(3)(100 \\times 3)$: the inner sizes 3 and 100 don't match. `X @ w` is $(100 \\times 3)(3)$, one prediction per row. (`X * w` runs, but it is the entry-by-entry product: a 100 × 3 array, not predictions. And `w.T` does nothing to a 1-D array.)"},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "Sales $S$ (rows = stalls; columns = chai, samosa, vada) times $P$ (rows = chai, samosa, vada; columns = price, cost) gave $SP = \\begin{bmatrix} 950 & 410 \\\\ 1255 & 555 \\end{bmatrix}$. What does the entry 555 mean?",
             "options": ["Meena's total cost", "Ravi's total cost", "Meena's revenue", "The cost of one samosa"], "correctAnswer": 0,
             "explanation": "Row 2 comes from row 2 of $S$ (Meena) and column 2 from column 2 of $P$ (cost)."},
            {"id": "q9", "type": "numerical", "dimension": "Theory",
             "question": "For which value of $k$ is $\\begin{bmatrix} 2 & k \\\\ 3 & 6 \\end{bmatrix}$ not invertible?",
             "correctAnswer": "4",
             "explanation": "$ad - bc = 12 - 3k = 0$ gives $k = 4$. Then the columns $(2, 3)$ and $(4, 6)$ are parallel."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"Why is $(AB)^{-1} = B^{-1}A^{-1}$ and not $A^{-1}B^{-1}$?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Checks the claim by multiplying: $AB\\,B^{-1}A^{-1} = A\\,I\\,A^{-1} = I$", "Notes that $A^{-1}B^{-1}$ would need $A$ and $B$ to commute", "Gives the intuition: undo the last action first (socks and shoes)"],
             "explanation": "Using only associativity, $AB\\,B^{-1}A^{-1} = A(BB^{-1})A^{-1} = AA^{-1} = I$. $AB$ applies $B$ first, so undoing it must undo $A$ first."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Build matrix multiplication yourself.** NumPy's `@` feels like magic, so write it from scratch with plain Python lists:\n\n1. `matmul(A, B)` multiplies two matrices stored as lists of lists, using the row · column rule (three nested loops).\n2. Make it **refuse bad sizes**: raise `ValueError` when the inner sizes don't match.\n3. `matpow(A, k)` computes $A^k$ by repeated multiplication ($A^0 = I$). Then use it on $F = \\begin{bmatrix} 1 & 1 \\\\ 1 & 0 \\end{bmatrix}$: the top-right entry of $F^k$ is the $k$-th Fibonacci number. A surprising place for matrices to show up!\n\nWhen it works, try a $100 \\times 100$ product with your `matmul` and with `@`, and time both. The gap is why ML libraries never multiply with Python loops.",
            "initialCode": "def matmul(A, B):\n    # A is m x n, B is n x k (lists of lists). Return the m x k product.\n    # TODO: check sizes, then fill C[i][j] = sum of A[i][l] * B[l][j]\n    pass\n\ndef identity(n):\n    return [[1 if i == j else 0 for j in range(n)] for i in range(n)]\n\ndef matpow(A, k):\n    # TODO: return A multiplied by itself k times (k >= 0); A^0 is the identity\n    pass\n\nprint(matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]]))\nprint(matpow([[1, 1], [1, 0]], 10))",
            "milestones": [
                {"id": "m1", "title": "Multiply", "description": "`matmul` matches NumPy for square and non-square matrices.",
                 "tests": "import numpy as np\nassert matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]]) == [[19, 22], [43, 50]]\nassert matmul([[30, 20, 10], [25, 40, 5]], [[12, 5], [22, 10], [15, 6]]) == [[950, 410], [1255, 555]], 'the stall example'\nrng = np.random.default_rng(2)\nfor (m, n, k) in [(1, 3, 1), (3, 1, 3), (2, 4, 5), (4, 4, 4)]:\n    A = rng.integers(-9, 9, size=(m, n)).tolist()\n    B = rng.integers(-9, 9, size=(n, k)).tolist()\n    assert np.array_equal(np.array(matmul(A, B)), np.array(A) @ np.array(B)), f'wrong result for ({m}x{n})({n}x{k})'"},
                {"id": "m2", "title": "Refuse bad sizes", "description": "`matmul` raises `ValueError` when the columns of A don't match the rows of B.",
                 "tests": "try:\n    matmul([[1, 2, 3]], [[1, 2, 3]])\n    raise AssertionError('(1x3)(1x3) should raise ValueError')\nexcept ValueError:\n    pass\ntry:\n    matmul([[1, 2], [3, 4]], [[1, 2], [3, 4], [5, 6]])\n    raise AssertionError('(2x2)(3x2) should raise ValueError')\nexcept ValueError:\n    pass\nassert matmul([[2]], [[3]]) == [[6]]"},
                {"id": "m3", "title": "Powers and Fibonacci", "description": "`matpow(A, k)` works for k = 0, 1, 2, …, and $F^{10}$ gives the 10th Fibonacci number, 55.",
                 "tests": "assert matpow([[1, 1], [1, 0]], 0) == [[1, 0], [0, 1]], 'A^0 is the identity'\nassert matpow([[1, 1], [1, 0]], 1) == [[1, 1], [1, 0]]\nassert matpow([[1, 1], [1, 0]], 10)[0][1] == 55, 'F^10 should hold the 10th Fibonacci number'\nassert matpow([[2, 0], [0, 3]], 4) == [[16, 0], [0, 81]]\nfib = [matpow([[1, 1], [1, 0]], k)[0][1] for k in range(1, 11)]\nassert fib == [1, 1, 2, 3, 5, 8, 13, 21, 34, 55]"},
            ],
            "tests": "",
        },
    },
}

chapter["stages"]["apply"]["tests"] = "\n".join(m["tests"] for m in chapter["stages"]["apply"]["milestones"])

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(chapter, f, indent=2, ensure_ascii=False)
    f.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
