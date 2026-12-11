"""
Generates A1.1 "Systems of Linear Equations" (MML ch. 2.1, written in our own words).

Run from the repo root:
    python3 scripts/content/linear-algebra/a1_1_systems.py

Every number that appears in the lesson is computed or asserted here, so the text
cannot drift away from the maths. The companion check is
scripts/content/linear-algebra/verify_chapter.py.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "linear-algebra", "chapters", "01-systems-of-equations.json")

PURPLE, DARK, ORANGE, BLUE = "#7B287D", "#330C2F", "#E07A5F", "#3D8BFD"


def solve(A, b):
    return np.linalg.solve(np.array(A, float), np.array(b, float))


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------

# Story: chai c and samosa s.  3c + 2s = 80,  c + 4s = 100  ->  c = 12, s = 22
CHAI = solve([[3, 2], [1, 4]], [80, 100])
assert np.allclose(CHAI, [12, 22])

assert -1.5 * 2 + 40 == 37 and -0.25 * 28 + 25 == 18

# Column-picture example: 2x1 + x2 = 4, x1 + 3x2 = 7 -> (1, 2)
COL = solve([[2, 1], [1, 3]], [4, 7])
assert np.allclose(COL, [1, 2])

# Workshop (reinforce): chairs, tables, shelves -> (5, 3, 6)
WS_A = [[2, 4, 3], [1, 2, 1], [3, 2, 4]]
WS_b = [40, 17, 45]
WS = solve(WS_A, WS_b)
assert np.allclose(WS, [5, 3, 6]) and abs(np.linalg.det(WS_A) + 4) < 1e-9

# Overdetermined but consistent: x1+x2=3, x1-x2=1, 2x1+x2=5 -> (2, 1)
assert np.allclose(np.array([[1, 1], [1, -1], [2, 1]]) @ [2, 1], [3, 1, 5])

# Practice / quiz answers
assert np.allclose(solve([[2, 1], [1, -1]], [7, -1]), [2, 3])            # pm-1
assert np.allclose(solve([[1, 1, 1], [0, 1, 1], [0, 0, 1]], [6, 5, 3]), [1, 2, 3])  # pm-3
assert np.allclose(solve([[1, 1], [1, -1]], [10, 4]), [7, 3])            # q1
assert np.allclose(solve([[2, 3], [1, -1]], [13, -1]), [2, 3])           # q2
assert np.allclose(np.array([[1, 2], [3, 4]]) @ [1, -1], [-1, -1])       # q3
# pm-4: kx1 + 2x2 = 3, 2x1 + x2 = 1 has no solution exactly when k = 4
assert 4 * 1 - 2 * 2 == 0 and 2 * 3 != 1 * 4   # parallel, and the right-hand sides are not in the same ratio
# q10: x1 + kx2 = 2, 3x1 + 6x2 = 5 has no solution exactly when k = 2
assert 1 * 6 - 2 * 3 == 0 and 3 * 2 != 5

# Apply: nutrition planner. Per 100 g (cooked): protein, carbs, fat.
FOODS = ["rice", "dal", "milk"]
NUTRIENTS = ["protein", "carbs", "fat"]
PER_100G = {"rice": [2.7, 28.0, 0.3], "dal": [9.0, 20.0, 0.4], "milk": [3.4, 5.0, 3.3]}
A_FOOD = np.array([PER_100G[f] for f in FOODS]).T          # rows = nutrients, columns = foods
PLAN = np.array([3.0, 2.0, 4.0])                            # 300 g rice, 200 g dal, 400 g milk
TARGET = A_FOOD @ PLAN
assert np.allclose(TARGET, [39.7, 144.0, 14.9])
BAD_TARGET = np.array([60.0, 100.0, 5.0])
BAD_PLAN = np.linalg.solve(A_FOOD, BAD_TARGET)
assert (BAD_PLAN < 0).any(), BAD_PLAN                     # maths says yes, the kitchen says no

# Code-trace: run the snippet line by line and record the variables after each line
TRACE_CODE = """x1, x2, x3 = 5, 3, 6
wood = 2*x1 + 4*x2 + 3*x3
metal = x1 + 2*x2 + x3
hours = 3*x1 + 2*x2 + 4*x3
ok = (wood == 40) and (metal == 17) and (hours == 45)"""


def build_trace(code):
    ns, trace = {}, []
    for i, line in enumerate(code.split("\n"), start=1):
        exec(line, {}, ns)
        trace.append({"line": i, "vars": {k: v for k, v in ns.items()}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[-1]["vars"]["ok"] is True and TRACE[3]["vars"]["hours"] == 45
TRACE[0]["note"] = "A candidate plan: 5 chairs, 3 tables, 6 shelves."
TRACE[1]["note"] = "Equation 1 (wood): 10 + 12 + 18."
TRACE[4]["note"] = "All three equations hold, so (5, 3, 6) is a solution."


def line(m, c, label, color, dashed=False):
    d = {"m": m, "c": c, "label": label, "color": color}
    if dashed:
        d["dashed"] = True
    return d


# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "la-systems",
    "slug": "01-systems-of-equations",
    "title": "Systems of Linear Equations",
    "glossary": [
        {"term": "linear equation", "definition": "An equation where each unknown is only multiplied by a number and the results are added, like $2x_1 - 5x_2 = 7$."},
        {"term": "system of linear equations", "definition": "Several linear equations in the same unknowns that must all hold at the same time."},
        {"term": "solution set", "definition": "The set of all values of the unknowns that satisfy every equation of a system. It is empty, a single point, or infinitely large."},
        {"term": "consistent", "definition": "A system with at least one solution. A system with no solution is called inconsistent."},
        {"term": "coefficient matrix", "definition": "The table $A$ of the numbers multiplying the unknowns, one row per equation and one column per unknown.", "latex": "A"},
        {"term": "column picture", "definition": "Reading $A\\mathbf{x} = \\mathbf{b}$ as: how much of each column of $A$ do we add up to reach $\\mathbf{b}$?"},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "The Chai Stall Puzzle",
                 "content": "Ravi runs a small stall near your college. On Monday a group of friends paid **₹80** for 3 chai and 2 samosas. On Tuesday another group paid **₹100** for 1 chai and 4 samosas. Ravi forgot to write the prices down. Can you work out what one chai and one samosa cost?\n\nYou have two unknowns (the two prices) and two facts that tie them together. That is a *system of linear equations*: the single most common problem shape in all of machine learning."},
                {"id": "u-what-linear", "type": "text",
                 "content": "Call the price of a chai $x_1$ and the price of a samosa $x_2$. The two bills become\n\n$$3x_1 + 2x_2 = 80, \\qquad x_1 + 4x_2 = 100.$$\n\nEach is a [[linear equation]]: every unknown is only **multiplied by a number** and the results are **added**. Nothing is squared, no two unknowns are multiplied together, and no unknown sits inside a function like $\\sin$ or $\\sqrt{\\;}$.\n\nThat restriction sounds small, but it is exactly what makes these problems solvable with clean, reliable methods, and why computers can solve systems with millions of unknowns."},
                {"id": "u-qc-linear", "type": "quick-check",
                 "data": {"question": "Which of these equations are linear? Select all that apply.",
                          "format": "multi",
                          "options": ["$2x_1 - 5x_2 = 7$", "$x_1 x_2 = 4$", "$3x_1 + 0.5x_2 - x_3 = 0$", "$x_1^2 + x_2 = 1$", "$\\sin(x_1) + x_2 = 0$"],
                          "answer": [0, 2],
                          "explanation": "Linear means: numbers times unknowns, added together. $x_1x_2$ multiplies two unknowns, $x_1^2$ squares one, and $\\sin(x_1)$ puts one inside a function. Decimals and negative coefficients are fine."}},
                {"id": "u-def-system", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (System of linear equations)",
                          "body": "A **system of $m$ linear equations in $n$ unknowns** $x_1, \\dots, x_n$ is\n\n$$\\begin{aligned} a_{11}x_1 + a_{12}x_2 + \\dots + a_{1n}x_n &= b_1 \\\\ \\vdots \\qquad\\qquad & \\;\\;\\vdots \\\\ a_{m1}x_1 + a_{m2}x_2 + \\dots + a_{mn}x_n &= b_m \\end{aligned}$$\n\nwhere the $a_{ij}$ and $b_i$ are known numbers. A **solution** is a choice of values for $x_1, \\dots, x_n$ that makes **every** equation true at once. The set of all solutions is the [[solution set]]."}},
                {"id": "u-indices", "type": "formula-intuition",
                 "data": {"formula": "a_{ij}\\,x_j",
                          "symbols": [{"symbol": "i", "meaning": "which equation (row), from 1 to m"},
                                      {"symbol": "j", "meaning": "which unknown (column), from 1 to n"},
                                      {"symbol": "a_{ij}", "meaning": "the number multiplying unknown j in equation i"},
                                      {"symbol": "b_i", "meaning": "the right-hand side of equation i"}]},
                 "content": "Reading the double index",
                 "meta": {"insight": "In the chai system, $a_{21} = 1$: equation 2 (Tuesday) has 1 chai. The first index is always the equation, the second is always the unknown."}},
                {"id": "u-geometric-2d", "type": "text",
                 "content": "**Picture it.** With two unknowns, every linear equation is a **straight line** in the $(x_1, x_2)$ plane: all the price pairs that would explain one bill. A solution has to lie on *both* lines, so the solution is where the lines **cross**.\n\nRewrite each equation as $x_2 = \\dots$ to draw it:\n\n- Monday: $x_2 = -1.5x_1 + 40$\n- Tuesday: $x_2 = -0.25x_1 + 25$"},
                {"id": "u-viz-chai", "type": "visualizer", "title": "Two bills, two lines, one crossing",
                 "data": {"lens": "geometry", "visualizerData": {
                     "range": {"x": [0, 30], "y": [0, 45]}, "showGrid": True,
                     "xAxisLabel": "x1 = price of chai (₹)", "yAxisLabel": "x2 = price of samosa (₹)",
                     # Line names sit at the line ends (as labelled points) so they don't pile up on the crossing.
                     "lines": [{"m": -1.5, "c": 40, "color": PURPLE}, {"m": -0.25, "c": 25, "color": ORANGE}],
                     "points": [{"x": 2, "y": 37, "label": "Monday: 3x1 + 2x2 = 80", "color": PURPLE, "radius": 3},
                                {"x": 28, "y": 18, "label": "Tuesday: x1 + 4x2 = 100", "color": ORANGE, "radius": 3},
                                {"x": round(float(CHAI[0]), 6), "y": round(float(CHAI[1]), 6), "label": "(12, 22)", "color": DARK, "radius": 6}]}}},
                {"id": "u-we-chai", "type": "worked-example", "title": "Solving the chai puzzle by substitution",
                 "data": [
                     {"label": "Step 1: Isolate one unknown", "content": "From Tuesday: $x_1 = 100 - 4x_2$."},
                     {"label": "Step 2: Substitute", "content": "Put it into Monday: $3(100 - 4x_2) + 2x_2 = 80$, so $300 - 12x_2 + 2x_2 = 80$."},
                     {"label": "Step 3: Solve for $x_2$", "content": "$-10x_2 = -220$, so $x_2 = 22$."},
                     {"label": "Step 4: Back-substitute", "content": "$x_1 = 100 - 4 \\cdot 22 = 12$."},
                     {"label": "Step 5: Check both bills", "content": "$3(12) + 2(22) = 80$ ✓ and $12 + 4(22) = 100$ ✓"}],
                 "meta": {"insight": "A chai costs ₹12 and a samosa ₹22. **Always do step 5**: a solution must satisfy *every* equation, not just the last one you used."}},
                {"id": "u-three-cases", "type": "comparison",
                 "data": {"headers": ["The two lines…", "Example system", "Number of solutions", "Name"],
                          "items": [
                              ["cross at one point", "$x_1 + x_2 = 6,\\; x_1 - x_2 = 2$", "exactly one: $(4, 2)$", "consistent, unique"],
                              ["are parallel (same slope, different height)", "$x_1 + x_2 = 2,\\; x_1 + x_2 = 5$", "none: no pair can add up to 2 and 5", "inconsistent"],
                              ["are the same line", "$x_1 + 2x_2 = 4,\\; 2x_1 + 4x_2 = 8$", "infinitely many: every point on the line", "consistent, infinitely many"]]}},
                {"id": "u-viz-cases", "type": "comparator",
                 "data": {"layout": "horizontal",
                          "left": {"lens": "geometry", "title": "Parallel: no solution",
                                   "data": {"range": {"x": [-1, 6], "y": [-2, 6]},
                                            "lines": [line(-1, 2, "x1 + x2 = 2", PURPLE), line(-1, 5, "x1 + x2 = 5", ORANGE)]}},
                          "right": {"lens": "geometry", "title": "Same line: infinitely many",
                                    "data": {"range": {"x": [-1, 6], "y": [-2, 6]},
                                             "lines": [line(-0.5, 2, "x1 + 2x2 = 4", PURPLE), line(-0.5, 2, "2x1 + 4x2 = 8", ORANGE, dashed=True)],
                                             "points": [{"x": 0, "y": 2, "label": "(0, 2)", "color": DARK}, {"x": 4, "y": 0, "label": "(4, 0)", "color": DARK}]}},
                          "insight": "The second system says the same thing twice: the second equation is just the first one doubled, so it adds no new information."}},
                {"id": "u-test-2x2", "type": "callout",
                 "data": {"variant": "key-idea", "label": "A quick test for 2 × 2 systems",
                          "body": "For $a x_1 + b x_2 = e$ and $c x_1 + d x_2 = f$, the lines are parallel (or identical) exactly when they have the same slope, which is the cross-multiplication test\n\n$$ad - bc = 0.$$\n\n- If $ad - bc \\neq 0$: **exactly one** solution.\n- If $ad - bc = 0$: **none** or **infinitely many**. It is infinitely many when the second equation is a multiple of the first *including* the right-hand side, and none otherwise.\n\nThe number $ad - bc$ has a name, the **determinant**, and you will meet it properly in Matrix Decompositions."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "Can a system of two linear equations in two unknowns have **exactly two** solutions?",
                 "data": {"options": ["Yes, if the lines touch twice", "No, never"],
                          "answer": "No, never.",
                          "explanation": "Two different straight lines meet at most once. If they share two points, they are the same line and share *every* point. So the count jumps from 1 straight to infinity."}},
                {"id": "u-3d", "type": "text",
                 "content": "**Three unknowns.** With $x_1, x_2, x_3$, each linear equation describes a flat **plane** in 3D space. A solution must lie on all the planes at once. Two planes usually meet in a line; a third plane usually cuts that line at a single point, giving one solution. But the planes can also share a whole line (infinitely many), be the same plane, or miss each other completely (none).\n\nIn $n$ dimensions the pictures stop being drawable, but the algebra, and the three possible answers, stay exactly the same."},
                {"id": "u-deeper-planes", "type": "go-deeper", "title": "How can three planes have no common point if no two are parallel?",
                 "content": "Picture the three faces of a long triangular tent. Each pair of faces meets along an edge, but the three edges are parallel and never meet. So there is no point on all three planes, even though no two planes are parallel. Example: $x_1 + x_2 = 1$, $x_1 - x_2 = 1$, $x_1 = 2$ (with $x_3$ free in every equation). The first two force $x_1 = 1$, contradicting the third.",
                 "data": {"level": "optional"}},
                {"id": "u-matrix-form", "type": "text",
                 "content": "**Writing it compactly.** Writing out every $a_{ij}x_j$ gets tiring. Instead we collect the coefficients into a table called the [[coefficient matrix]] $A$, the unknowns into a column $\\mathbf{x}$, and the right-hand sides into a column $\\mathbf{b}$:\n\n$$\\underbrace{\\begin{bmatrix} 3 & 2 \\\\ 1 & 4 \\end{bmatrix}}_{A} \\underbrace{\\begin{bmatrix} x_1 \\\\ x_2 \\end{bmatrix}}_{\\mathbf{x}} = \\underbrace{\\begin{bmatrix} 80 \\\\ 100 \\end{bmatrix}}_{\\mathbf{b}}$$\n\nRow $i$ of $A$ holds the coefficients of equation $i$; column $j$ holds everything that multiplies unknown $x_j$. The whole system is now one line: $A\\mathbf{x} = \\mathbf{b}$. The next chapter is all about matrices; for now, treat $A\\mathbf{x} = \\mathbf{b}$ as shorthand for the system."},
                {"id": "u-formula-axb", "type": "formula-intuition",
                 "data": {"formula": "A\\mathbf{x} = \\mathbf{b}",
                          "symbols": [{"symbol": "A", "meaning": "m × n coefficient matrix (m equations, n unknowns)"},
                                      {"symbol": "\\mathbf{x}", "meaning": "the n unknowns, stacked in a column"},
                                      {"symbol": "\\mathbf{b}", "meaning": "the m right-hand sides, stacked in a column"}]},
                 "content": "Every linear system, in one line",
                 "meta": {"insight": "Count before you compute: $A$ has one **row per equation** and one **column per unknown**."}},
                {"id": "u-column-picture", "type": "text",
                 "content": "**The column picture.** There is a second, very useful way to read $A\\mathbf{x} = \\mathbf{b}$: as a recipe. Multiply each **column** of $A$ by its unknown and add:\n\n$$x_1 \\begin{bmatrix} 3 \\\\ 1 \\end{bmatrix} + x_2 \\begin{bmatrix} 2 \\\\ 4 \\end{bmatrix} = \\begin{bmatrix} 80 \\\\ 100 \\end{bmatrix}.$$\n\nThe first column is \"what one chai adds to (Monday's bill, Tuesday's bill)\", the second is what one samosa adds. Solving the system means asking **how much of each column do I need to land exactly on $\\mathbf{b}$?** With $x_1 = 12$ and $x_2 = 22$: $12\\,(3, 1) + 22\\,(2, 4) = (36 + 44,\\; 12 + 88) = (80, 100)$ ✓.\n\nThis [[column picture]] comes back again and again: in linear regression, in neural networks, and in every chapter of this module."},
                {"id": "u-viz-columns", "type": "visualizer", "title": "Column picture: 1 × column 1 + 2 × column 2 = b",
                 "data": {"lens": "geometry", "visualizerData": {
                     "range": {"x": [-1, 6], "y": [-1, 8]},
                     "xAxisLabel": "first component", "yAxisLabel": "second component",
                     "vectors": [{"x": 2, "y": 1, "label": "a1 = (2, 1)", "color": PURPLE, "width": 3},
                                 {"x": 4, "y": 7, "label": "b = (4, 7)", "color": DARK, "width": 3}],
                     "segments": [{"from": [2, 1], "to": [4, 7], "color": ORANGE, "label": "2 · a2 = 2 · (1, 3)"}]}}},
                {"id": "u-qc-columns", "type": "quick-check",
                 "data": {"question": "For the system $2x_1 + x_2 = 4,\\; x_1 + 3x_2 = 7$ in the picture above, the solution is $x_1 = 1$, $x_2 = 2$. Using the column picture, what vector do you get from $3 \\cdot \\begin{bmatrix} 2 \\\\ 1 \\end{bmatrix} + 0 \\cdot \\begin{bmatrix} 1 \\\\ 3 \\end{bmatrix}$?",
                          "format": "matrix", "rows": 2, "cols": 1, "answer": [[6], [3]],
                          "explanation": "$3 \\cdot (2, 1) = (6, 3)$. That is not $\\mathbf{b} = (4, 7)$, so $(3, 0)$ is not a solution. The column picture turns \"is this a solution?\" into \"does this mix of columns reach $\\mathbf{b}$?\""}},
                {"id": "u-key-0-1-inf", "type": "callout",
                 "data": {"variant": "theorem", "label": "Theorem (0, 1 or ∞)",
                          "body": "Every system of linear equations has **either no solution, exactly one solution, or infinitely many solutions**. Never exactly 2, 3 or 100.",
                          "proof": "Suppose $\\mathbf{x}$ and $\\mathbf{y}$ are two **different** solutions, so $A\\mathbf{x} = \\mathbf{b}$ and $A\\mathbf{y} = \\mathbf{b}$. For any number $t$, look at $\\mathbf{z} = \\mathbf{x} + t(\\mathbf{y} - \\mathbf{x})$. Because each equation is linear,\n\n$$A\\mathbf{z} = A\\mathbf{x} + t\\,(A\\mathbf{y} - A\\mathbf{x}) = \\mathbf{b} + t(\\mathbf{b} - \\mathbf{b}) = \\mathbf{b}.$$\n\nSo every $\\mathbf{z}$ on the line through $\\mathbf{x}$ and $\\mathbf{y}$ is a solution too: infinitely many. Two solutions force infinitely many."}},
                {"id": "u-pitfall-count", "type": "pitfall",
                 "meta": {"misconception": "Same number of equations as unknowns means exactly one solution, and more equations than unknowns means no solution.",
                          "correction": "Counting equations is not enough. $x_1 + 2x_2 = 4,\\; 2x_1 + 4x_2 = 8$ is 2 equations in 2 unknowns with infinitely many solutions, because one equation repeats the other. What matters is how many equations bring **genuinely new information**. That idea becomes *rank* in chapter 6."}},
                {"id": "u-counterexample", "type": "counterexample", "title": "Three equations, two unknowns, one solution",
                 "content": "$x_1 + x_2 = 3,\\quad x_1 - x_2 = 1,\\quad 2x_1 + x_2 = 5$ has the unique solution $(2, 1)$: the first two give it, and it happens to satisfy the third too.",
                 "meta": {"misconception": "More equations than unknowns means the system has no solution.",
                          "correction": "Extra equations only rule solutions out if they contradict the others. Here the third line passes through the same crossing point."}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "Predicting a house price as $\\text{price} \\approx w_1 \\cdot \\text{area} + w_2 \\cdot \\text{rooms} + w_3$ is a linear equation in the unknown **weights** $w_1, w_2, w_3$. Every house in your dataset gives one equation, so 1,000 houses give 1,000 equations in 3 unknowns. Real data is noisy, so that system almost never has an exact solution. Linear regression finds the weights that come *closest*, and you will build exactly that in Linear Models. Every layer of a neural network also computes $A\\mathbf{x}$ millions of times. Fluency with $A\\mathbf{x} = \\mathbf{b}$ is the foundation for all of it."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "A linear equation only multiplies unknowns by numbers and adds them. A system asks for values that satisfy all its equations at once.",
                     "In 2D each equation is a line and in 3D a plane; solutions are where they all meet.",
                     "Every linear system has 0, 1 or infinitely many solutions. Two solutions force infinitely many.",
                     "Any system can be written $A\\mathbf{x} = \\mathbf{b}$: one row of $A$ per equation, one column per unknown.",
                     "Column picture: $\\mathbf{x}$ says how much of each column of $A$ to add to reach $\\mathbf{b}$.",
                     "For 2 × 2 systems, $ad - bc \\neq 0$ guarantees exactly one solution."],
                     "formulas": ["A\\mathbf{x} = \\mathbf{b}", "x_1\\mathbf{a}_1 + x_2\\mathbf{a}_2 + \\dots + x_n\\mathbf{a}_n = \\mathbf{b}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-workshop", "type": "worked-example", "title": "A 3 × 3 system: the furniture workshop",
                 "data": [
                     {"label": "The situation", "content": "A workshop makes chairs ($x_1$), tables ($x_2$) and shelves ($x_3$). This week it used **40** units of wood, **17** units of metal and **45** work hours:\n\n$$\\begin{aligned} 2x_1 + 4x_2 + 3x_3 &= 40 \\;\\text{(wood)} \\\\ x_1 + 2x_2 + x_3 &= 17 \\;\\text{(metal)} \\\\ 3x_1 + 2x_2 + 4x_3 &= 45 \\;\\text{(hours)} \\end{aligned}$$"},
                     {"label": "Step 1: Isolate $x_1$ from the simplest equation", "content": "Metal: $x_1 = 17 - 2x_2 - x_3$."},
                     {"label": "Step 2: Substitute into wood", "content": "$2(17 - 2x_2 - x_3) + 4x_2 + 3x_3 = 40 \\;\\Rightarrow\\; 34 + x_3 = 40 \\;\\Rightarrow\\; x_3 = 6$. The $x_2$ terms cancelled, which was lucky but legal."},
                     {"label": "Step 3: Substitute into hours", "content": "$3(17 - 2x_2 - x_3) + 2x_2 + 4x_3 = 45 \\;\\Rightarrow\\; 51 - 4x_2 + x_3 = 45$. With $x_3 = 6$: $57 - 4x_2 = 45$, so $x_2 = 3$."},
                     {"label": "Step 4: Back-substitute", "content": "$x_1 = 17 - 2(3) - 6 = 5$."},
                     {"label": "Step 5: Check all three", "content": "Wood $10 + 12 + 18 = 40$ ✓, metal $5 + 6 + 6 = 17$ ✓, hours $15 + 6 + 24 = 45$ ✓"}],
                 "meta": {"insight": "5 chairs, 3 tables, 6 shelves. Substitution works, but it gets messy fast. Chapter 3 (Gaussian elimination) turns it into a mechanical procedure a computer can run on thousands of unknowns."}},
                {"id": "r-code-solve", "type": "runnable-code", "title": "Let NumPy solve it",
                 "data": {"code": "import numpy as np\n\n# Rows = equations (wood, metal, hours); columns = unknowns (chairs, tables, shelves)\nA = np.array([[2, 4, 3],\n              [1, 2, 1],\n              [3, 2, 4]])\nb = np.array([40, 17, 45])\n\nx = np.linalg.solve(A, b)\nprint(x)\n\n# Always check: does A @ x give back b?\nprint(np.allclose(A @ x, b))",
                          "editable": True, "packages": ["numpy"],
                          "expectedOutput": "[5. 3. 6.]\nTrue"}},
                {"id": "r-trace", "type": "code-trace", "title": "Checking a candidate solution, line by line",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 3, "variable": "hours", "answer": "45"}]}},
                {"id": "r-code-singular", "type": "runnable-code", "title": "What NumPy does when there isn't one answer",
                 "data": {"code": "import numpy as np\n\n# Parallel lines: x1 + x2 = 2 and x1 + x2 = 5\nA = np.array([[1, 1],\n              [1, 1]])\nb = np.array([2, 5])\n\ntry:\n    print(np.linalg.solve(A, b))\nexcept np.linalg.LinAlgError as err:\n    print('NumPy refused:', err)\n\n# The 2x2 test from the lesson: ad - bc\na, bb, c, d = A[0, 0], A[0, 1], A[1, 0], A[1, 1]\nprint('ad - bc =', a * d - bb * c)\n\n# Try it: change b to [2, 4]. Still refused? Why does that make sense?",
                          "editable": True, "packages": ["numpy"],
                          "expectedOutput": "NumPy refused: Singular matrix\nad - bc = 0"}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the mistake",
                 "data": {"mode": "math",
                          "lines": ["Solve $x_1 + 3x_2 = 11$ and $2x_1 - x_2 = 1$.",
                                    "From the first: $x_1 = 11 - 3x_2$.",
                                    "Substitute: $2(11 - 3x_2) - x_2 = 1$, so $22 - 6x_2 - x_2 = 1$.",
                                    "So $22 - 5x_2 = 1$, giving $x_2 = 4.2$.",
                                    "Then $x_1 = 11 - 3(4.2) = -1.6$."],
                          "errorLine": 3,
                          "explanation": "$-6x_2 - x_2 = -7x_2$, not $-5x_2$. Correctly: $22 - 7x_2 = 1$, so $x_2 = 3$ and $x_1 = 2$. Check: $2 + 9 = 11$ ✓ and $4 - 3 = 1$ ✓. Step 5 (checking) would have caught this."}},
                {"id": "r-order", "type": "drag-order", "title": "Order the steps for a word problem",
                 "data": {"items": ["Name the unknowns (e.g. $x_1$ = price of chai)",
                                    "Turn each fact into one linear equation",
                                    "Write the system as $A\\mathbf{x} = \\mathbf{b}$",
                                    "Solve (by hand or with `np.linalg.solve`)",
                                    "Substitute the answer back into every equation"],
                          "correctOrder": [0, 1, 2, 3, 4],
                          "explanation": "Naming unknowns first keeps the equations honest, and checking last catches arithmetic slips."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "What makes an equation *linear*?", "back": "Unknowns are only multiplied by numbers and added: no powers, products of unknowns or functions."},
                     {"front": "Possible numbers of solutions of a linear system", "back": "0, 1 or infinitely many."},
                     {"front": "In $A\\mathbf{x} = \\mathbf{b}$, rows of $A$ are…", "back": "…equations. Columns are unknowns."},
                     {"front": "Column picture of $A\\mathbf{x} = \\mathbf{b}$", "back": "How much of each column of $A$ to add up to reach $\\mathbf{b}$."},
                     {"front": "2 × 2 test for a unique solution", "back": "$ad - bc \\neq 0$"},
                     {"front": "Consistent vs inconsistent", "back": "Consistent: at least one solution. Inconsistent: none."}]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Solve $x_1 + x_2 = 6$ and $x_1 - x_2 = 2$ by adding the two equations together. Why does adding work here?",
                 "solution": "Adding gives $2x_1 = 8$, so $x_1 = 4$ and then $x_2 = 2$. Adding works because $+x_2$ and $-x_2$ cancel: we combined equations to eliminate an unknown. That trick, done systematically, *is* Gaussian elimination (chapter 3)."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "Write $x_1 - 2x_3 = 5$ and $4x_2 + x_3 = 0$ as $A\\mathbf{x} = \\mathbf{b}$. What size is $A$?",
                 "solution": "$A = \\begin{bmatrix} 1 & 0 & -2 \\\\ 0 & 4 & 1 \\end{bmatrix}$, $\\mathbf{b} = \\begin{bmatrix} 5 \\\\ 0 \\end{bmatrix}$. $A$ is 2 × 3: 2 equations, 3 unknowns. A missing unknown gets a 0, not a gap."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "Give an example of a system with 2 equations and 3 unknowns that has **no** solution.",
                 "solution": "$x_1 + x_2 + x_3 = 1$ and $x_1 + x_2 + x_3 = 2$. The two planes are parallel. Having fewer equations than unknowns does not guarantee a solution."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "Solve $2x_1 + x_2 = 7$ and $x_1 - x_2 = -1$. What is $x_2$?",
                     "answer": "3", "hint": "Add the equations to eliminate $x_2$ and find $x_1$ first."},
                    {"id": "pm-2", "type": "math-matrix",
                     "question": "Write the coefficient matrix $A$ of the system $x_1 + 2x_2 - x_3 = 4$ and $3x_1 - x_2 = 2$.",
                     "rows": 2, "cols": 3, "answer": [[1, 2, -1], [3, -1, 0]],
                     "hint": "One row per equation, one column per unknown. An unknown that doesn't appear has coefficient 0."},
                    {"id": "pm-3", "type": "math-matrix",
                     "question": "Solve $x_1 + x_2 + x_3 = 6$, $x_2 + x_3 = 5$, $x_3 = 3$. Enter $\\mathbf{x}$ as a column.",
                     "rows": 3, "cols": 1, "answer": [[1], [2], [3]],
                     "hint": "Start from the bottom equation and work upwards (back-substitution)."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "For which value of $k$ does $kx_1 + 2x_2 = 3$, $2x_1 + x_2 = 1$ have **no** solution?",
                     "answer": "4", "hint": "Use the 2 × 2 test $ad - bc = 0$, then check that the right-hand sides don't match."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `is_solution(A, b, x)` that returns `True` if `x` solves $A\\mathbf{x} = \\mathbf{b}$ (allowing tiny floating-point error) and `False` otherwise. Use the matrix-vector product `A @ x`.",
                     "initialCode": "import numpy as np\n\ndef is_solution(A, b, x):\n    # TODO: compute A @ x and compare it with b using np.allclose\n    pass\n\nA = np.array([[3, 2], [1, 4]])\nb = np.array([80, 100])\nprint(is_solution(A, b, np.array([12, 22])), is_solution(A, b, np.array([20, 10])))",
                     "solution": "import numpy as np\n\ndef is_solution(A, b, x):\n    return bool(np.allclose(A @ x, b))\n\nA = np.array([[3, 2], [1, 4]])\nb = np.array([80, 100])\nprint(is_solution(A, b, np.array([12, 22])), is_solution(A, b, np.array([20, 10])))",
                     "expected": "True False",
                     "tests": "import numpy as np\nA = np.array([[3, 2], [1, 4]])\nb = np.array([80, 100])\nassert is_solution(A, b, np.array([12, 22])) is True, 'chai prices (12, 22) should be a solution'\nassert is_solution(A, b, np.array([20, 10])) is False, '(20, 10) only satisfies Monday, so it is not a solution'\nW = np.array([[2, 4, 3], [1, 2, 1], [3, 2, 4]])\nassert is_solution(W, np.array([40, 17, 45]), np.array([5.0, 3.0, 6.0 + 1e-12])) is True, 'tiny rounding error should still count'\nassert is_solution(W, np.array([40, 17, 45]), np.array([5, 3, 7])) is False",
                     "hints": ["`A @ x` gives the left-hand side of every equation at once.", "`np.allclose(u, v)` is True when all entries are nearly equal.", "Wrap the result in `bool(...)` so you return a plain Python bool."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `classify_2x2(A, b)` for a 2 × 2 system. Return `'unique'`, `'none'` or `'infinite'` using the lesson's test: if $ad - bc \\neq 0$ the solution is unique; otherwise the system has infinitely many solutions if the second row of $[A \\mid \\mathbf{b}]$ is a multiple of the first, and none if it isn't. Assume the first row is not all zeros.",
                     "initialCode": "import numpy as np\n\ndef classify_2x2(A, b, tol=1e-9):\n    a, bb = A[0]\n    c, d = A[1]\n    # TODO 1: if a*d - bb*c is not (close to) zero -> 'unique'\n    # TODO 2: otherwise compare the rows [a, bb, b[0]] and [c, d, b[1]]:\n    #         they are multiples exactly when every 2x2 cross-product is zero\n    pass\n\nprint(classify_2x2(np.array([[1, 1], [1, -1]]), np.array([6, 2])))",
                     "solution": "import numpy as np\n\ndef classify_2x2(A, b, tol=1e-9):\n    a, bb = A[0]\n    c, d = A[1]\n    if abs(a * d - bb * c) > tol:\n        return 'unique'\n    r1 = np.array([a, bb, b[0]], dtype=float)\n    r2 = np.array([c, d, b[1]], dtype=float)\n    crosses = [r1[i] * r2[j] - r1[j] * r2[i] for i in range(3) for j in range(i + 1, 3)]\n    return 'infinite' if all(abs(v) <= tol for v in crosses) else 'none'\n\nprint(classify_2x2(np.array([[1, 1], [1, -1]]), np.array([6, 2])))",
                     "expected": "unique",
                     "tests": "import numpy as np\nassert classify_2x2(np.array([[1, 1], [1, -1]]), np.array([6, 2])) == 'unique'\nassert classify_2x2(np.array([[1, 1], [1, 1]]), np.array([2, 5])) == 'none', 'parallel lines'\nassert classify_2x2(np.array([[1, 2], [2, 4]]), np.array([4, 8])) == 'infinite', 'same line'\nassert classify_2x2(np.array([[3, 2], [1, 4]]), np.array([80, 100])) == 'unique'\nassert classify_2x2(np.array([[4, 2], [2, 1]]), np.array([3, 1])) == 'none', 'k = 4 from the math practice'\nassert classify_2x2(np.array([[2, 4], [1, 2]]), np.array([6, 3])) == 'infinite'\nassert classify_2x2(np.array([[1, 2], [0, 0]]), np.array([4, 0])) == 'infinite', 'second equation is 0 = 0'\nassert classify_2x2(np.array([[1, 2], [0, 0]]), np.array([4, 1])) == 'none', 'second equation is 0 = 1'",
                     "hints": ["`a*d - bb*c` is the determinant test from the lesson.", "Two rows are multiples of each other exactly when every 2×2 cross-product of their entries is 0.", "Use `abs(value) <= tol` instead of `== 0` for floats."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "How many solutions does $x_1 + 2x_2 = 4,\\; 2x_1 + 4x_2 = 8$ have?",
                     "options": ["None", "Exactly one", "Exactly two", "Infinitely many"], "correctAnswer": 3,
                     "explanation": "The second equation is the first one doubled, so both describe the same line. Every point on it is a solution."},
                    {"id": "pcon-2", "question": "A system $A\\mathbf{x} = \\mathbf{b}$ has a $4 \\times 3$ matrix $A$. What does that tell you?",
                     "options": ["4 unknowns, 3 equations", "4 equations, 3 unknowns", "It has exactly 4 solutions", "It has no solution"], "correctAnswer": 1,
                     "explanation": "Rows are equations and columns are unknowns. The size alone does not tell you how many solutions there are."},
                    {"id": "pcon-3", "question": "Three planes in 3D, no two of them parallel. Is it possible that the system has **no** solution?",
                     "options": ["No: non-parallel planes always share a point", "Yes: like the three faces of a triangular tent"], "correctAnswer": 1,
                     "explanation": "Each pair can meet in a line while the three lines are parallel and never meet. No point lies on all three planes."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "mcq", "dimension": "Numerical",
             "question": "Solve $x_1 + x_2 = 10$ and $x_1 - x_2 = 4$.",
             "options": ["$x_1 = 6,\\; x_2 = 4$", "$x_1 = 7,\\; x_2 = 3$", "$x_1 = 3,\\; x_2 = 7$", "$x_1 = 14,\\; x_2 = -4$"],
             "correctAnswer": 1,
             "explanation": "Adding gives $2x_1 = 14$, so $x_1 = 7$ and $x_2 = 3$. Check: $7 + 3 = 10$ ✓ and $7 - 3 = 4$ ✓"},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "Solve $2x_1 + 3x_2 = 13$ and $x_1 - x_2 = -1$. What is $x_2$?",
             "correctAnswer": "3", "hint": "From the second equation, $x_1 = x_2 - 1$.",
             "explanation": "Substituting: $2(x_2 - 1) + 3x_2 = 13$, so $5x_2 = 15$ and $x_2 = 3$ (and $x_1 = 2$)."},
            {"id": "q3", "type": "matrix", "dimension": "Numerical", "rows": 2, "cols": 1,
             "question": "Compute $A\\mathbf{x}$ for $A = \\begin{bmatrix} 1 & 2 \\\\ 3 & 4 \\end{bmatrix}$ and $\\mathbf{x} = \\begin{bmatrix} 1 \\\\ -1 \\end{bmatrix}$.",
             "correctAnswer": [[-1], [-1]],
             "explanation": "Column picture: $1 \\cdot (1, 3) + (-1) \\cdot (2, 4) = (-1, -1)$."},
            {"id": "q4", "type": "true-false", "dimension": "Theory",
             "question": "A system of linear equations can have exactly 3 solutions.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False. If it has two different solutions, every point on the line through them is also a solution, so it has infinitely many."},
            {"id": "q5", "type": "multi-select", "dimension": "Theory",
             "question": "A system has **3 equations in 2 unknowns**. Which outcomes are possible? (Select all.)",
             "options": ["No solution", "Exactly one solution", "Exactly two solutions", "Infinitely many solutions"],
             "correctAnswer": [0, 1, 3],
             "explanation": "Three lines can miss each other (none), all pass through one point (one), or all be the same line (infinitely many). Exactly two is never possible."},
            {"id": "q6", "type": "numerical", "dimension": "Theory",
             "question": "For which value of $k$ does $x_1 + kx_2 = 2$, $3x_1 + 6x_2 = 5$ have no solution?",
             "correctAnswer": "2",
             "explanation": "$ad - bc = 1 \\cdot 6 - k \\cdot 3 = 0$ gives $k = 2$. Then the first equation times 3 is $3x_1 + 6x_2 = 6 \\neq 5$, so the lines are parallel and distinct."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This code is meant to check whether $\\mathbf{x}$ solves $A\\mathbf{x} = \\mathbf{b}$, but it prints a 2 × 2 array instead of $(4, 7)$. What is wrong?",
             "code": "import numpy as np\nA = np.array([[2, 1], [1, 3]])\nx = np.array([1, 2])\nprint(A * x)   # expected [4 7]",
             "options": ["`np.array` should be `np.matrix`", "`*` multiplies entry by entry; the matrix-vector product is `A @ x`", "`x` must be a row vector", "Nothing; `A * x` is the matrix product"],
             "correctAnswer": 1,
             "explanation": "In NumPy, `*` is element-wise (with broadcasting), giving `[[2, 2], [1, 6]]`. `A @ x` computes the row-times-column product `[4, 7]`."},
            {"id": "q8", "type": "model-selection", "dimension": "Practical",
             "question": "You fit $\\text{price} = w_1 \\cdot \\text{area} + w_2$ to 200 real houses. Viewed as a linear system in $w_1, w_2$, what should you expect?",
             "options": ["Exactly one exact solution, because there are 2 unknowns", "Almost certainly no exact solution, so we look for the weights that fit best", "Infinitely many exact solutions", "It cannot be written as a linear system"],
             "correctAnswer": 1,
             "explanation": "200 noisy equations in 2 unknowns almost never all hold exactly. Linear regression finds the best approximate solution (least squares)."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Put the steps for solving a word problem in order.",
             # Stored scrambled: the quiz ordering type sends `items` to the browser as written.
             "items": ["Solve the system", "Name the unknowns", "Check the answer in every equation", "Write one equation per fact", "Write the system as $A\\mathbf{x} = \\mathbf{b}$"],
             "correctAnswer": [1, 3, 4, 0, 2],
             "explanation": "Define, translate, organize, solve, verify."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"Why can't a system of linear equations have exactly two solutions?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Takes two different solutions $\\mathbf{x}$ and $\\mathbf{y}$", "Shows every point $\\mathbf{x} + t(\\mathbf{y} - \\mathbf{x})$ is also a solution, because the equations are linear", "Concludes the count is 0, 1 or infinitely many"],
             "explanation": "Linearity means $A(\\mathbf{x} + t(\\mathbf{y} - \\mathbf{x})) = \\mathbf{b} + t(\\mathbf{b} - \\mathbf{b}) = \\mathbf{b}$ for every $t$, so two solutions give a whole line of them."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Build a meal planner.** A hostel mess wants a daily plan of rice, dal and milk that hits exact targets for protein, carbs and fat. Nutrients per 100 g (cooked):\n\n- **Rice:** protein 2.7 g, carbs 28 g, fat 0.3 g\n- **Dal:** protein 9 g, carbs 20 g, fat 0.4 g\n- **Milk:** protein 3.4 g, carbs 5 g, fat 3.3 g\n\nThe unknowns are the amounts of each food in units of 100 g. Write three functions:\n\n1. `make_system(per_100g, target)` builds $A$ and $\\mathbf{b}$. Think about the column picture: **each food is a column**, each nutrient a row.\n2. `solve_plan(A, b)` returns the amounts.\n3. `is_valid_plan(A, b, x)` checks that the plan hits the targets **and** that no amount is negative. Maths can give an answer that a kitchen can't cook!",
            "initialCode": "import numpy as np\n\nFOODS = ['rice', 'dal', 'milk']\nPER_100G = {          # protein, carbs, fat\n    'rice': [2.7, 28.0, 0.3],\n    'dal':  [9.0, 20.0, 0.4],\n    'milk': [3.4, 5.0, 3.3],\n}\n\ndef make_system(per_100g, target):\n    # TODO: A has one ROW per nutrient and one COLUMN per food (in FOODS order)\n    # TODO: b is the target as a NumPy array\n    pass\n\ndef solve_plan(A, b):\n    # TODO: return x with A @ x = b\n    pass\n\ndef is_valid_plan(A, b, x):\n    # TODO: True only if A @ x is close to b AND every amount is >= 0\n    pass\n\nA, b = make_system(PER_100G, [39.7, 144.0, 14.9])\nx = solve_plan(A, b)\nprint(np.round(x, 3), is_valid_plan(A, b, x))",
            "milestones": [
                {"id": "m1", "title": "Build the system", "description": "`make_system` returns a 3 × 3 matrix whose columns are the foods and a target vector $\\mathbf{b}$.",
                 "tests": "import numpy as np\nA, b = make_system(PER_100G, [39.7, 144.0, 14.9])\nA, b = np.asarray(A, float), np.asarray(b, float)\nassert A.shape == (3, 3), 'A should be 3 x 3'\nassert np.allclose(A[:, 0], [2.7, 28.0, 0.3]), 'column 0 should be rice (protein, carbs, fat). Did you put foods in rows instead of columns?'\nassert np.allclose(A[:, 1], [9.0, 20.0, 0.4]), 'column 1 should be dal'\nassert np.allclose(b, [39.7, 144.0, 14.9])"},
                {"id": "m2", "title": "Solve for the amounts", "description": "`solve_plan` finds 300 g rice, 200 g dal and 400 g milk for the given targets.",
                 "tests": "import numpy as np\nA, b = make_system(PER_100G, [39.7, 144.0, 14.9])\nx = np.asarray(solve_plan(A, b), float)\nassert np.allclose(x, [3, 2, 4]), f'expected [3, 2, 4] (hundreds of grams), got {x}'\nassert np.allclose(np.asarray(A, float) @ x, b)"},
                {"id": "m3", "title": "Reject impossible plans", "description": "`is_valid_plan` accepts the real plan and rejects one that needs a negative amount of food.",
                 "tests": "import numpy as np\nA, b = make_system(PER_100G, [39.7, 144.0, 14.9])\nassert is_valid_plan(A, b, solve_plan(A, b)), 'the real plan (3, 2, 4) should be valid'\nA2, b2 = make_system(PER_100G, [60.0, 100.0, 5.0])\nx2 = solve_plan(A2, b2)\nassert np.allclose(np.asarray(A2, float) @ np.asarray(x2, float), b2), 'the maths should still solve the system'\nassert not is_valid_plan(A2, b2, x2), 'this plan needs a negative amount of one food, so it is not a valid meal'\nassert not is_valid_plan(A, b, np.array([3, 2, 5])), 'a plan that misses the targets is not valid'"},
            ],
            "tests": "",  # filled in below
        },
    },
}

chapter["stages"]["apply"]["tests"] = "\n".join(m["tests"] for m in chapter["stages"]["apply"]["milestones"])

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(chapter, f, indent=2, ensure_ascii=False)
    f.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
