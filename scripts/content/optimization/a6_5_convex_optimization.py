"""
Generates A6.5 "Convex Optimization" (MML 7.3, written in our own words).

Run from the repo root:
    python3 scripts/content/optimization/a6_5_convex_optimization.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "optimization", "chapters", "05-convex-optimization.json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def near(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
assert 3**2 == 9 and (1**2 + 5**2) / 2 == 13                      # worked example
assert (1 + 9) / 2 == 5                                           # quick check
hill = lambda x: 0.25 * x**4 - 2 * x**2 + x + 6                   # two valleys
assert hill(-2) == 0 and hill(2) == 4 and hill(0) == 6 > 2
_mins = [i / 1000 for i in range(-3300, 3300) if hill(i / 1000) < min(hill((i - 1) / 1000), hill((i + 1) / 1000))]
assert len(_mins) == 2 and round(_mins[0], 1) == -2.1 and round(_mins[1], 1) == 1.9 and hill(_mins[0]) < hill(_mins[1])
bell = lambda x: 1 - math.exp(-x * x)                             # one minimum, but not convex
assert round(bell(1), 2) == 0.63 and round((bell(0) + bell(2)) / 2, 2) == 0.49 and bell(1) > (bell(0) + bell(2)) / 2
assert 4 * 2 - 2 * 2 == 4 and 4 + 2 == 6                          # Hessian [4 2; 2 2]
# Newton for f(x) = e^x - 2x, start 2
w, newt = 2.0, []
for _ in range(4):
    w = w - (math.exp(w) - 2) / math.exp(w)
    newt.append(w)
print("newton", newt)
assert round(newt[0], 2) == 1.27 and round(newt[1], 2) == 0.83 and round(newt[2], 2) == 0.70 and round(math.log(2), 3) == 0.693
assert abs(newt[3] - math.log(2)) < 1e-4
# linear programs
corner = lambda pts, a, b: [a * x + b * y for x, y in pts]
assert corner([(0, 0), (3, 0), (3, 1), (0, 4)], 3, 2) == [0, 9, 11, 8]
assert max(corner([(0, 0), (4, 0), (2, 3), (0, 5)], 5, 4)) == 22 and max(corner([(0, 0), (5, 0), (3, 4), (0, 6)], 3, 2)) == 17
# practice and quiz
assert (4 + 36) / 2 == 20 and 3 - 12 / 4 == 0 and 2 - 3 == -1 and 5 - 6 / 3 == 3 and 0.75 * 2 + 0.25 * 10 == 4
assert (1000 ** 2) * 8 / 1e6 == 8 and (1_000_000 ** 2) * 8 / 1e12 == 8

TRACE_CODE = """x = 4
x = x - (x**2 - 4) / (2 * x)
x = x - (x**2 - 4) / (2 * x)
x = x - (x**2 - 4) / (2 * x)
error = round(x - 2, 4)"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {"round": round}, ns)
        trace.append({"line": i, "vars": dict(ns)})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[1]["vars"]["x"] == 2.5 and TRACE[2]["vars"]["x"] == 2.05 and TRACE[4]["vars"]["error"] == 0.0006
for step, note in zip(TRACE, [
        "We minimise f(x) = x³/3 − 4x for x > 0. There f' = x² − 4 and f'' = 2x, so the minimum is at 2.",
        "Slope 12, curvature 8: a step of −1.5.",
        "Slope 2.25, curvature 5: a step of −0.45.",
        "The errors so far were 2, 0.5 and 0.05. They shrink faster and faster.",
        "Three steps, and we're within 0.001 of the answer. No learning rate needed."]):
    step["note"] = note

CODE_CHECK = """import math

def worst_gap(f, a, b, n=41):
    # how far does f(midpoint) rise above the middle of the chord?
    grid = [a + (b - a) * i / (n - 1) for i in range(n)]
    return max(f((x + y) / 2) - (f(x) + f(y)) / 2 for x in grid for y in grid)

tests = [('x^2', lambda x: x * x),
         ('|x|', abs),
         ('e^x', math.exp),
         ('x^3', lambda x: x ** 3),
         ('sin x', math.sin),
         ('1 - e^(-x^2)', lambda x: 1 - math.exp(-x * x))]
print('function        worst gap   verdict on [-3, 3]')
for name, f in tests:
    gap = worst_gap(f, -3, 3)
    print(f'{name:<13}   {gap:>9.3f}   ' + ('no violation found' if gap < 1e-9 else 'not convex'))"""

CODE_NEWTON = """import math

grad = lambda x: math.exp(x) - 2       # f(x) = e^x - 2x, minimum at ln 2
curv = lambda x: math.exp(x)
target = math.log(2)

a = b = 2.0
print('step   gradient descent error   Newton error')
for step in range(1, 7):
    a = a - 0.2 * grad(a)
    b = b - grad(b) / curv(b)
    print(f'{step:>4}   {abs(a - target):>22.6f}   {abs(b - target):>12.6f}')"""

OUT_CHECK, OUT_NEWTON = run(CODE_CHECK), run(CODE_NEWTON)
print(OUT_CHECK, OUT_NEWTON, sep="\n")
assert [("no violation" in r) for r in OUT_CHECK.split("\n")[1:]] == [True] * 3 + [False] * 3
assert OUT_NEWTON.split("\n")[-1].split()[2] == "0.000000"

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np


def find_violation(f, grid, tol=1e-9):
    # TODO: test every pair x < y from the grid. The gap is f(midpoint) - (f(x) + f(y)) / 2.
    # Return the pair (x, y) with the LARGEST gap above tol, or None if there is none.
    pass


def numeric_hessian(f, p, h=1e-3):
    # TODO: matrix of second derivatives at p. Entry (i, j), with e_i a step of size h in direction i:
    #   (f(p + e_i + e_j) - f(p + e_i - e_j) - f(p - e_i + e_j) + f(p - e_i - e_j)) / (4 h^2)
    pass


def convex_on_grid(f, xs, ys, tol=1e-4):
    # TODO: f takes a point [x, y]. Return False if the smallest eigenvalue of the Hessian
    # is below -tol at any grid point, otherwise True.
    pass


def newton(grad, hess, x0, steps):
    # TODO: repeat x = x - H^(-1) grad(x). Use np.linalg.solve, not the inverse.
    # Return all points as an array, the start included.
    pass


def same_minimum(grad, starts, lr, steps, tol=1e-3):
    # TODO: run gradient descent from every start. True if all runs end within tol of the first one.
    pass


grid = np.linspace(-3, 3, 31)
print("x^2:", find_violation(lambda x: x ** 2, grid))
print("two valleys:", find_violation(lambda x: 0.25 * x ** 4 - 2 * x ** 2 + x + 6, grid))

bowl = lambda p: 2 * p[0] ** 2 + 2 * p[0] * p[1] + p[1] ** 2
saddle = lambda p: p[0] ** 2 + 3 * p[0] * p[1] + p[1] ** 2
axis = np.linspace(-2, 2, 5)
print("bowl:", convex_on_grid(bowl, axis, axis), " saddle:", convex_on_grid(saddle, axis, axis))
print("Newton path:", newton(lambda x: np.exp(x) - 2, lambda x: np.diag(np.exp(x)), [2.0], 4))
valley_grad = lambda x: x ** 3 - 4 * x + 1
print("same minimum from everywhere?", same_minimum(valley_grad, [[-3.0], [0.0], [3.0]], 0.05, 500))
'''
M1_TESTS = """import numpy as np
_grid = np.linspace(-3, 3, 31)
_v = find_violation(lambda x: 0.25 * x ** 4 - 2 * x ** 2 + x + 6, _grid)
assert _v is not None, 'find_violation returns nothing for a function with two valleys'
_f = lambda x: 0.25 * x ** 4 - 2 * x ** 2 + x + 6
_gap = lambda x, y: _f((x + y) / 2) - (_f(x) + _f(y)) / 2
assert abs(_gap(*_v) - max(_gap(x, y) for x in _grid for y in _grid)) < 1e-9, 'return the pair with the LARGEST gap'
assert _v[0] < _v[1]
assert find_violation(lambda x: x ** 2, _grid) is None, 'x^2 is convex'
assert find_violation(abs, _grid) is None, '|x| is convex, though not strictly: rounding errors need a tolerance'
assert find_violation(lambda x: 2 * x + 0.1, _grid) is None, 'straight lines are convex'
assert find_violation(lambda x: -x ** 2, _grid) is not None
_p = find_violation(lambda x: x ** 3, _grid)
assert _p is not None and _p[0] + _p[1] < 0, 'x^3 is only bent the wrong way for negative x'"""
M2_TESTS = """import numpy as np
_H = numeric_hessian(lambda p: 2 * p[0] ** 2 + 2 * p[0] * p[1] + p[1] ** 2, [1, -1])
assert _H is not None, 'numeric_hessian returns nothing yet'
assert np.allclose(_H, [[4, 2], [2, 2]], atol=1e-5)
assert np.allclose(numeric_hessian(lambda p: p[0] ** 2 * p[1], np.array([1.0, 3.0])), [[6, 2], [2, 0]], atol=1e-5), 'use the point p'
_ax = np.linspace(-2, 2, 5)
_c = convex_on_grid(lambda p: 2 * p[0] ** 2 + 2 * p[0] * p[1] + p[1] ** 2, _ax, _ax)
assert _c is not None, 'convex_on_grid returns nothing yet'
assert _c == True
assert convex_on_grid(lambda p: p[0] ** 2 + 3 * p[0] * p[1] + p[1] ** 2, _ax, _ax) == False, 'positive on the diagonal is not enough: check the eigenvalues'
assert convex_on_grid(lambda p: (p[0] + p[1]) ** 2, _ax, _ax) == True, 'an eigenvalue of 0 is allowed'
assert convex_on_grid(lambda p: p[0] ** 4 + p[1] ** 3, _ax, _ax) == False, 'one bad grid point is enough'
assert convex_on_grid(lambda p: -p[0] ** 3 + p[1] ** 2, _ax, _ax) == False, 'check every x, not only the first one'
assert convex_on_grid(lambda p: -p[0] ** 2 - p[1] ** 2, _ax, _ax) == False, 'a hill: the determinant is positive, but both eigenvalues are negative'
assert convex_on_grid(lambda p: p[0] ** 4 + p[1] ** 3, _ax, [0.5, 1, 2]) == True, 'only the given region counts'"""
M3_TESTS = """import numpy as np
_A = np.array([[100.0, 2.0], [2.0, 1.0]])
_b = np.array([3.0, -1.0])
_p = newton(lambda x: _A @ x - _b, lambda x: _A, [5, 5], 1)
assert _p is not None, 'newton returns nothing yet'
assert np.shape(_p) == (2, 2), 'the start plus one row per step'
assert np.allclose(_p[0], [5, 5]) and np.allclose(_A @ _p[1], _b), 'on a quadratic, one step must reach the minimum'
_p = newton(lambda x: np.exp(x) - 2, lambda x: np.diag(np.exp(x)), [2.0], 5)
assert abs(_p[1, 0] - (1 + 2 * np.exp(-2))) < 1e-9 and abs(_p[-1, 0] - np.log(2)) < 1e-6, 'use the Hessian at the CURRENT point'
_two = lambda x: x ** 3 - 4 * x + 1
_s = same_minimum(_two, [[-3.0], [0.0], [3.0]], 0.05, 500)
assert _s is not None, 'same_minimum returns nothing yet'
assert _s == False, 'this function has two valleys'
assert same_minimum(_two, [[1.0], [2.0], [3.0]], 0.05, 500) == True, 'these starts share one valley'
assert same_minimum(lambda x: _A @ x - _b, [[9, 9], [-4, 1], [0, 0]], 0.015, 3000) == True, 'a convex bowl: the start does not matter'
assert same_minimum(lambda x: 2 * x, [[0.0, 0.0], [0.0, -3.0]], 0.1, 0) == False, 'compare whole vectors, by their distance'"""
_ns = {}
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "05-convex-optimization.apply.py"), encoding="utf-8").read(), _ns)
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
_HILL = "0.25*x^4 - 2*x^2 + x + 6"


def _hill(v):
    return f"(0.25*{v}^4 - 2*{v}^2 + {v} + 6)"


chapter = {
    "id": "op-convex",
    "slug": "05-convex-optimization",
    "title": "Convex Optimization",
    "glossary": [
        {"term": "convex set", "definition": "A set without dents or holes: the straight line between any two of its points stays inside."},
        {"term": "convex function", "definition": "A function whose chords never run below its graph: $f(\\theta x + (1 - \\theta)y) \\le \\theta f(x) + (1 - \\theta)f(y)$."},
        {"term": "concave", "definition": "The opposite of convex: $f$ is concave if $-f$ is convex. It's shaped like a hill."},
        {"term": "strictly convex", "definition": "Every chord runs truly above the graph between its ends. Then there's at most one minimum."},
        {"term": "global minimum", "definition": "The lowest point of all, not only the lowest one nearby."},
        {"term": "positive semidefinite", "definition": "A symmetric matrix without negative eigenvalues. A Hessian like this everywhere means the function is convex."},
        {"term": "Newton's method", "definition": "An optimization method that also uses the curvature: $\\mathbf{x} \\leftarrow \\mathbf{x} - H^{-1}\\nabla f$."},
        {"term": "linear program", "definition": "An optimization problem with a linear objective and linear constraints."},
        {"term": "quadratic program", "definition": "Like a linear program, but the objective may also contain squares and products."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "\"How Do You Know It's the Lowest?\"",
                 "content": "Meena has walked downhill in the fog, and now the ground is flat. \"I'm at the bottom,\" she says. Her niece asks: \"How do you know? Maybe there's a deeper valley behind the next hill.\"\n\nMeena can't know. In fog you can only feel the ground under your feet. Unless someone tells her one thing about the landscape: *\"It's a single bowl.\"* Then the first flat spot is the bottom, and it doesn't matter where she started.\n\nFunctions with this wonderful property are called **convex**. For them, optimization is reliable: no luck, no restarts, no doubts. This chapter shows how to recognise them, why the promise holds, and what becomes possible with it."},
                {"id": "u-set", "type": "callout",
                 "data": {"variant": "definition", "label": "Convex sets: no dents",
                          "body": "A set is a **[[convex set]]** if the straight line between any two of its points stays inside the set.\n\n- **Convex:** a line, a triangle, a filled disc, a half-plane like $x + y \\le 4$, all of space.\n- **Not convex:** a crescent moon, a star, a ring, only the *edge* of a circle.\n\nEvery point between $\\mathbf{x}$ and $\\mathbf{y}$ can be written as $\\theta\\mathbf{x} + (1 - \\theta)\\mathbf{y}$ with $0 \\le \\theta \\le 1$. If several convex sets overlap, the common part is convex too. So a list of linear limits always describes a convex region."}},
                {"id": "u-fun", "type": "callout",
                 "data": {"variant": "definition", "label": "Convex functions: chords stay above",
                          "body": "A **[[convex function]]** never rises above the straight line between two of its points:\n\n$$f(\\theta x + (1 - \\theta)y) \\le \\theta f(x) + (1 - \\theta)f(y)$$\n\nfor all $x, y$ and all $\\theta$ from 0 to 1. The left side is the function *between* the points, and the right side is the chord.\n\nBoth ideas belong together: $f$ is convex exactly if the region **above** its graph is a convex set. If $-f$ is convex, then $f$ is called **[[concave]]**."}},
                {"id": "u-viz-chord", "type": "visualizer", "title": "The chord test on a bowl",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -3, "max": 3, "label": "x"},
                     "y": {"min": -0.5, "max": 9, "label": "f(x)"},
                     "params": [{"name": "a", "min": -3, "max": -0.1, "step": 0.1, "value": -2, "label": "left point"},
                                {"name": "b", "min": 0.1, "max": 3, "step": 0.1, "value": 2.5, "label": "right point"},
                                {"name": "t", "min": 0, "max": 1, "step": 0.05, "value": 0.5, "label": "position between them"}],
                     "functions": [{"expr": "x^2", "label": "x²", "color": PURPLE},
                                   {"expr": "a^2 + (b^2 - a^2)/(b - a)*(x - a)", "label": "chord", "color": GREY, "dashed": True}],
                     "points": [{"x": "a", "y": "a^2", "color": GREY}, {"x": "b", "y": "b^2", "color": GREY},
                                {"x": "a + t*(b - a)", "y": "a^2 + t*(b^2 - a^2)", "label": "chord", "color": ORANGE},
                                {"x": "a + t*(b - a)", "y": "(a + t*(b - a))^2", "label": "function", "color": PURPLE}],
                     "instructions": "Choose any two points and move along between them. The orange point on the chord is never below the purple one on the curve, whatever you try."}}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "You know that $f$ is convex and that $f(0) = 2$ and $f(4) = 10$. What can you say about $f(2)$?",
                 "data": {"options": ["It's exactly 6", "It's at most 6", "It's at least 6", "Nothing at all"],
                          "answer": "It's at most 6.",
                          "explanation": "The middle of the chord is at $\\frac{2 + 10}{2} = 6$. The function can't lie above it, but it may lie far below."}},
                {"id": "u-we", "type": "worked-example", "title": "Checking one chord by hand",
                 "data": [
                     {"label": "Setting", "content": "$f(x) = x^2$, with the points $x = 1$ and $y = 5$ and $\\theta = \\frac12$."},
                     {"label": "The function in the middle", "content": "The middle is 3, and $f(3) = 9$."},
                     {"label": "The chord in the middle", "content": "$\\frac{f(1) + f(5)}{2} = \\frac{1 + 25}{2} = 13$."},
                     {"label": "Compare", "content": "$9 \\le 13$ ✓. This chord passes. For a proof, *all* chords have to pass."}],
                 "meta": {"insight": "One failed chord proves \"not convex\". One passed chord proves nothing."}},
                {"id": "u-viz-hill", "type": "visualizer", "title": "Two valleys fail the test",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -3.3, "max": 3.3, "label": "x"},
                     "y": {"min": -1, "max": 14, "label": "f(x)"},
                     "params": [{"name": "a", "min": -3, "max": -0.1, "step": 0.1, "value": -2, "label": "left point"},
                                {"name": "b", "min": 0.1, "max": 3, "step": 0.1, "value": 2, "label": "right point"}],
                     "functions": [{"expr": _HILL, "label": "two valleys", "color": PURPLE},
                                   {"expr": f"{_hill('a')} + ({_hill('b')} - {_hill('a')})/(b - a)*(x - a)", "label": "chord", "color": GREY, "dashed": True}],
                     "points": [{"x": "a", "y": _hill("a"), "color": ORANGE}, {"x": "b", "y": _hill("b"), "color": ORANGE}],
                     "instructions": "Between the two orange points, the hill rises above the chord. So the function isn't convex. Gradient descent that starts on the right ends in the valley near $1.9$ and never learns that the one near $-2.1$ is deeper."}}},
                {"id": "u-theorem", "type": "callout",
                 "data": {"variant": "theorem", "label": "The big promise",
                          "body": "For a convex function on a convex set, **every local minimum is a [[global minimum]]**.\n\nIf the function is also differentiable, then every point with $\\nabla f = \\mathbf{0}$ is a global minimum. No false bottoms, no saddle points.",
                          "proof": "Suppose $x$ is a local minimum, but some other point $y$ is lower: $f(y) < f(x)$. Walk from $x$ a tiny part $\\theta$ of the way to $y$. By convexity, the value there is at most $(1 - \\theta)f(x) + \\theta f(y)$, and that's smaller than $f(x)$. So there are lower points as close to $x$ as you like, and $x$ isn't a local minimum after all. For the second part, use the tangent rule below: with $\\nabla f(x) = \\mathbf{0}$ it says $f(y) \\ge f(x)$ for every $y$."}},
                {"id": "u-tests", "type": "callout",
                 "data": {"variant": "theorem", "label": "Three ways to see convexity",
                          "body": "For smooth functions, these three statements mean the same thing:\n\n1. **Chords lie above:** the definition.\n2. **Tangents lie below:** $f(\\mathbf{y}) \\ge f(\\mathbf{x}) + \\nabla f(\\mathbf{x}) \\cdot (\\mathbf{y} - \\mathbf{x})$ for all $\\mathbf{x}, \\mathbf{y}$.\n3. **It never bends down:** $f'' \\ge 0$ everywhere. In several dimensions, the Hessian $H$ is **[[positive semidefinite]]** everywhere, so all its eigenvalues are $\\ge 0$ (A4.8).\n\nBy hand, the third test is usually the quickest."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: test a function of two variables",
                 "data": {"steps": [
                     {"content": "$f(x, y) = 2x^2 + 2xy + y^2$ has the Hessian $H = \\begin{pmatrix} 4 & 2 \\\\ 2 & 2 \\end{pmatrix}$."},
                     {"blank": True, "prompt": "The determinant is the product of the eigenvalues: $4 \\cdot 2 - 2 \\cdot 2 = \\;?$", "format": "numeric", "answer": "4"},
                     {"blank": True, "prompt": "The trace is their sum: $4 + 2 = \\;?$", "format": "numeric", "answer": "6"}],
                     "explanation": "The product is positive, so both eigenvalues have the same sign. The sum is positive, so both are positive. And $H$ is the same everywhere, so $f$ is convex."}},
                {"id": "u-table", "type": "comparison", "title": "Functions you'll meet",
                 "data": {"headers": ["Convex", "Not convex"],
                          "items": [["$x^2$, $\\lvert x\\rvert$, $e^x$", "$x^3$ on the whole line"],
                                    ["$-\\ln x$ for $x > 0$", "$\\ln x$ (it's concave)"],
                                    ["straight lines $ax + b$ (also concave)", "$\\sin x$"],
                                    ["lengths $\\lVert\\mathbf{x}\\rVert$", "$1 - e^{-x^2}$"]]}},
                {"id": "u-rules", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Building blocks",
                          "body": "You rarely check from scratch. These operations **keep** convexity:\n\n- adding convex functions, and multiplying one by a number $\\ge 0$\n- the **maximum** of convex functions\n- putting a linear expression inside: if $f$ is convex, so is $f(A\\mathbf{x} + \\mathbf{b})$\n\nExample: the squared error $\\lVert X\\mathbf{w} - \\mathbf{y}\\rVert^2$ is a sum of squares of linear expressions, so it's convex in $\\mathbf{w}$. Add $\\lambda\\lVert\\mathbf{w}\\rVert^2$ with $\\lambda \\ge 0$, and it stays convex.\n\nProducts, differences and minimums can **destroy** convexity."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "$f(x) = x^2$. How high is the chord between $x = 1$ and $x = 3$ at the midpoint?",
                          "format": "numeric", "answer": "5", "tolerance": 0.001,
                          "explanation": "$\\frac{1 + 9}{2} = 5$. The function itself has only $f(2) = 4$ there."}},
                {"id": "u-counter", "type": "counterexample", "title": "One minimum isn't enough",
                 "meta": {"misconception": "A function with exactly one minimum is convex.",
                          "correction": "Look at $f(x) = 1 - e^{-x^2}$: a pit in a flat plain. Its only minimum is at 0. But between 0 and 2, the middle of the chord is at $0.49$, and $f(1) = 0.63$ lies above it. That matters in practice too: far out in the plain the slope is almost 0, and gradient descent hardly moves. Convex implies \"no false minimum\", but not the other way round."}},
                {"id": "u-pitfall-exist", "type": "pitfall",
                 "meta": {"misconception": "A convex function always has exactly one minimum.",
                          "correction": "It can have none: $e^x$ gets closer and closer to 0 on the left, but never reaches a lowest value. It can also have many: a flat-bottomed bowl like $\\max(0, \\lvert x\\rvert - 1)$ is lowest everywhere between $-1$ and $1$. A [[strictly convex]] function has *at most* one. The promise is only this: *if* you've found a local minimum, nothing is lower."}},
                {"id": "u-problem", "type": "callout",
                 "data": {"variant": "definition", "label": "Convex optimization problems",
                          "body": "\"Minimise $f$ over an allowed region\" is a **convex problem** if $f$ is convex **and** the region is a convex set. Then:\n\n- every local minimum is global\n- a point that satisfies the KKT conditions (A6.4) is a global minimum\n- there are reliable solvers with guarantees\n\nTwo famous kinds:\n\n- **[[linear program]]**: a linear objective with linear limits.\n- **[[quadratic program]]**: the same, but with a convex quadratic objective."}},
                {"id": "u-viz-lp", "type": "visualizer", "title": "A linear program is solved at a corner",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 5, "label": "litres of masala chai"},
                     "y": {"min": 0, "max": 6, "label": "litres of lemon tea"},
                     "params": [{"name": "k", "min": 1, "max": 13, "step": 0.5, "value": 5, "label": "profit"}],
                     "functions": [{"expr": "4 - x", "label": "limit: 4 litres in total", "color": PURPLE},
                                   {"expr": "(k - 3*x)/2", "label": "all mixes with this profit", "color": ORANGE, "dashed": True}],
                     "shadeBetween": {"f": 0, "from": 0, "to": 3},
                     "points": [{"x": "3", "y": "0", "color": GREY}, {"x": "3", "y": "1", "label": "(3, 1)", "color": GREY}, {"x": "0", "y": "4", "color": GREY}, {"x": "0", "y": "0", "color": GREY}],
                     "instructions": "Meena can make at most 4 litres, and at most 3 of them masala chai (the shaded area). Profit: 3 per litre of masala chai and 2 per litre of lemon tea. Raise the profit line until it's about to leave the shaded area. The last point it touches is the corner $(3, 1)$, with a profit of 11."}}},
                {"id": "u-newton", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Newton's method: use the curvature",
                          "body": "Gradient descent only knows the slope, so it needs a learning rate. **[[Newton's method]]** also knows the curvature. At each point it builds the parabola that fits best (Taylor, A4.8) and jumps straight to the bottom of it:\n\n$$x \\leftarrow x - \\frac{f'(x)}{f''(x)}, \\qquad \\mathbf{x} \\leftarrow \\mathbf{x} - H^{-1}\\nabla f(\\mathbf{x}).$$\n\nOn a quadratic bowl, the parabola *is* the function. So **one** step is enough, however long and narrow the valley. Near the minimum of other smooth functions with positive curvature there, the number of correct digits roughly doubles with each step."}},
                {"id": "u-viz-newton", "type": "visualizer", "title": "Jump to the bottom of the fitted parabola",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -1.5, "max": 3, "label": "x"},
                     "y": {"min": 0, "max": 9, "label": "f(x)"},
                     "params": [{"name": "w", "min": -1, "max": 2.7, "step": 0.01, "value": 2, "label": "you are here"}],
                     "functions": [{"expr": "exp(x) - 2*x", "label": "f(x) = eˣ − 2x", "color": PURPLE},
                                   {"expr": "exp(w) - 2*w + (exp(w) - 2)*(x - w) + 0.5*exp(w)*(x - w)^2", "label": "fitted parabola", "color": GREY, "dashed": True}],
                     "points": [{"x": "w", "y": "exp(w) - 2*w", "label": "now", "color": ORANGE},
                                {"x": "w - 1 + 2*exp(-w)", "y": "exp(w - 1 + 2*exp(-w)) - 2*(w - 1 + 2*exp(-w))", "label": "next", "color": BLUE}],
                     "instructions": "The blue point is where Newton jumps next. Start at $2$: next is $1.27$. Move the slider there: next is $0.83$, then $0.70$. The minimum is at $\\ln 2 \\approx 0.693$. The closer you are, the better the parabola fits."}}},
                {"id": "u-pitfall-newton", "type": "pitfall",
                 "meta": {"misconception": "Newton's method is faster, so we should use it for everything.",
                          "correction": "The Hessian of a model with $d$ weights has $d^2$ entries. For a million weights, that's about 8 terabytes. And Newton only looks for $\\nabla f = \\mathbf{0}$: where the function bends down, it can head for a *maximum* or a saddle point. It shines on convex problems with few variables. For neural networks, we stay with SGD and its relatives."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Jensen's inequality",
                 "content": "The chord rule works for more than two points. For weights $\\theta_i \\ge 0$ that add up to 1,\n\n$$f\\Big(\\sum_i \\theta_i x_i\\Big) \\le \\sum_i \\theta_i f(x_i).$$\n\nRead the weights as probabilities, and you get **Jensen's inequality** for convex $f$:\n\n$$f(\\mathbb{E}[X]) \\le \\mathbb{E}[f(X)].$$\n\n- With $f(x) = x^2$: $\\mathbb{E}[X]^2 \\le \\mathbb{E}[X^2]$. That's why a variance is never negative.\n- With $f(x) = -\\ln x$, it proves that the KL divergence is never negative (A5.11).\n\n**How fast is it?** For convex functions with a Lipschitz gradient (curvature at most $L$), gradient descent with $\\alpha = 1/L$ is at most about $\\frac{L\\,\\lVert\\mathbf{x}_0 - \\mathbf{x}^*\\rVert^2}{2k}$ above the minimum after $k$ steps. If the curvature is also at least some $m > 0$ everywhere (**strongly convex**), the error shrinks by a fixed factor per step, as on the bowls of A6.1, with $\\kappa = L/m$.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**Convex models are predictable.** Linear regression, ridge, lasso, logistic regression and support vector machines all have convex losses. Two people with the same data and the same settings reach the same lowest loss, whatever their starting point (B2, B3).\n\n**Good losses are convex in the prediction.** Squared error and cross-entropy are both convex in the output of a linear model. If you combine a sigmoid with the *squared* error instead, convexity is lost, which is one reason for using cross-entropy in classification.\n\n**Neural networks aren't convex.** Swap two hidden neurons along with their weights, and you get different weights with exactly the same loss. So there are many equally good minima, with worse points between them. In practice, large networks still train well: many of the minima that SGD finds are about equally good. Why this works so well is still being researched.\n\n**What to take from it.** If your problem is convex and the loss looks bad, change the data, the features or the model, because the optimizer isn't to blame once it has converged. If it isn't convex, the starting point, the learning rate and the random seed matter too.\n\n**Planning problems.** Delivery routes, timetables and production plans often use linear programs, sometimes with millions of variables."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "Convex set: the line between any two points stays inside.",
                     "Convex function: chords above, tangents below, never bending down.",
                     "For convex problems, every local minimum is global.",
                     "One bad chord disproves convexity. A grid of good chords doesn't prove it.",
                     "Sums, maximums and linear insides keep convexity.",
                     "Linear programs have a linear objective and linear limits. If there's an optimum on a region with corners, some corner has it.",
                     "Newton's method uses the curvature: very few steps, but each one is expensive."],
                     "formulas": ["f'' \\ge 0 \\;\\Rightarrow\\; f \\text{ convex}",
                                  "f(y) \\ge f(x) + f'(x)(y - x)",
                                  "\\mathbf{x} \\leftarrow \\mathbf{x} - H^{-1}\\nabla f(\\mathbf{x})",
                                  "f(\\mathbb{E}[X]) \\le \\mathbb{E}[f(X)]"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Newton's method, three steps",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 1, "variable": "x", "answer": "2.5"},
                                      {"atStep": 2, "variable": "x", "answer": "2.05"}]}},
                {"id": "r-code-check", "type": "runnable-code", "title": "A chord test for six functions",
                 "data": {"code": CODE_CHECK, "editable": True, "packages": [], "expectedOutput": OUT_CHECK}},
                {"id": "r-code-newton", "type": "runnable-code", "title": "Gradient descent against Newton",
                 "data": {"code": CODE_NEWTON, "editable": True, "packages": [], "expectedOutput": OUT_NEWTON}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["Is $f(x, y) = x^2 + 3xy + y^2$ convex?",
                                    "The second derivatives by $x$ and by $y$ are both 2.",
                                    "Both are positive, so $f$ is convex.",
                                    "So $(0, 0)$ is the global minimum."],
                          "errorLine": 2,
                          "explanation": "The mixed derivative 3 matters as well. The Hessian has the determinant $2 \\cdot 2 - 3 \\cdot 3 = -5$, so one eigenvalue is negative. Along $y = -x$, the function is $-x^2$: it falls forever, and $(0, 0)$ is a saddle point."}},
                {"id": "r-matching", "type": "matching", "title": "Match the function to its description",
                 "data": {"left": ["$x^2$", "$e^x$", "$\\ln x$", "$x^3$", "$\\max(0, x)$"],
                          "right": ["Convex, with exactly one minimum", "Convex, without a minimum", "Concave", "Neither convex nor concave", "Convex, with many minima"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "$\\max(0, x)$ is the ReLU function from neural networks. It's lowest for every $x \\le 0$."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Convex set", "back": "The line between any two points stays inside."},
                     {"front": "Three views of a convex function", "back": "Chords above, tangents below, $f'' \\ge 0$ (Hessian without negative eigenvalues)."},
                     {"front": "The big promise", "back": "Every local minimum is a global minimum."},
                     {"front": "Which operations keep convexity?", "back": "Sums, factors $\\ge 0$, maximums, and a linear expression inside."},
                     {"front": "Newton step", "back": "$\\mathbf{x} \\leftarrow \\mathbf{x} - H^{-1}\\nabla f$."},
                     {"front": "Why not Newton for deep learning?", "back": "The Hessian has $d^2$ entries, and Newton is also drawn to saddle points."},
                     {"front": "Linear program", "back": "Linear objective and linear limits. If the region has corners and there's an optimum, one lies at a corner."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain why someone who walks downhill in fog can trust the first flat spot if the landscape is one single bowl.",
                          "minChars": 80,
                          "modelAnswer": "In a bowl, the straight line from where you stand to any lower point never runs under the ground. So if there were a lower point anywhere, the ground would already have to fall a little in its direction right at your feet. If the ground is flat in every direction, no lower point can exist. In a hilly landscape this argument fails, because a hill can hide a deeper valley.",
                          "rubric": ["A lower point would show up as a downward slope right here", "So flat means global minimum", "Says why this fails with several valleys"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "help",
                 "instruction": "A colleague tests a loss function on 1,000 random chords. All of them pass. \"So it's convex,\" he says. What do you answer?",
                 "solution": "It's a good sign, but no proof: the dent could lie between or outside the tested points. One failing chord would have settled the question the other way. For a proof, look at the Hessian or build the function from convex blocks with the rules."},
                {"id": "r-p2", "iconName": "calculator",
                 "instruction": "For which values of $b$ is $f(x, y) = x^2 + bxy + y^2$ convex?",
                 "solution": "The Hessian has 2 on the diagonal and $b$ elsewhere. Its eigenvalues are $2 + b$ and $2 - b$. Both are $\\ge 0$ exactly for $-2 \\le b \\le 2$. At $b = 2$ the function is $(x + y)^2$: still convex, but with a whole line of minima."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "You train logistic regression twice with different random starts. The final losses are 0.31 and 0.45. What do you conclude?",
                 "solution": "The loss is convex, so there's only one lowest value. At least one run hasn't reached it. Train longer, check the learning rate, and scale the features. With a neural network, the same result could also mean two different valleys."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "$f(x) = x^2$. How high is the chord between $x = 2$ and $x = 6$ at the midpoint?",
                     "answer": "20", "tolerance": 0.001, "hint": "$\\frac{f(2) + f(6)}{2}$."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "What is the largest $b$ for which $x^2 + bxy + y^2$ is convex?",
                     "answer": "2", "tolerance": 0.001, "hint": "The eigenvalues of the Hessian are $2 + b$ and $2 - b$."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "You're at $x = 3$, with slope 12 and second derivative 4. Where does Newton's method go next?",
                     "answer": "0", "tolerance": 0.001, "hint": "$x - \\frac{f'}{f''}$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "A linear program has the corners $(0,0)$, $(4,0)$, $(2,3)$ and $(0,5)$. What is the maximum of $5x + 4y$?",
                     "answer": "22", "tolerance": 0.001, "hint": "Try every corner."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "A Hessian has 2 at both diagonal places and 3 at the other two. What is its smallest eigenvalue?",
                     "answer": "-1", "tolerance": 0.001, "hint": "The eigenvalues are $2 + 3$ and $2 - 3$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `best_corner(corners, a, b)`: return the corner `(x, y)` with the largest value of `a*x + b*y`.",
                     "initialCode": "def best_corner(corners, a, b):\n    # TODO\n    pass\n\nprint(best_corner([(0, 0), (3, 0), (3, 1), (0, 4)], 3, 2))",
                     "solution": "def best_corner(corners, a, b):\n    return max(corners, key=lambda c: a * c[0] + b * c[1])\n\nprint(best_corner([(0, 0), (3, 0), (3, 1), (0, 4)], 3, 2))",
                     "expected": "(3, 1)",
                     "tests": "_c = [(0, 0), (3, 0), (3, 1), (0, 4)]\nassert best_corner(_c, 3, 2) == (3, 1)\nassert best_corner(_c, 1, 5) == (0, 4), 'other profits, another corner'\nassert best_corner(_c, -1, -1) == (0, 0), 'the best value may be 0'",
                     "hints": ["Use `max` with a `key` function."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `newton_sqrt(a, steps)`: start at `x = a` and repeat Newton's step `x = x - (x*x - a) / (2*x)`. Return `x` rounded to 6 decimals.",
                     "initialCode": "def newton_sqrt(a, steps):\n    # TODO\n    pass\n\nprint(newton_sqrt(4, 2), newton_sqrt(2, 5))",
                     "solution": "def newton_sqrt(a, steps):\n    x = a\n    for _ in range(steps):\n        x = x - (x * x - a) / (2 * x)\n    return round(x, 6)\n\nprint(newton_sqrt(4, 2), newton_sqrt(2, 5))",
                     "expected": "2.05 1.414214",
                     "tests": "assert newton_sqrt(4, 1) == 2.5\nassert newton_sqrt(4, 2) == 2.05\nassert newton_sqrt(2, 5) == 1.414214\nassert newton_sqrt(100, 0) == 100\nassert newton_sqrt(100, 10) == 10",
                     "hints": ["The formula is the same in every step. Only `x` changes."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Which of these sets is **not** convex?",
                     "options": ["A filled disc", "All points with $x + y \\le 4$", "Only the edge of a circle", "A straight line"], "correctAnswer": 2,
                     "explanation": "The line between two points on the edge runs through the inside, which doesn't belong to the set."},
                    {"id": "pcon-2", "question": "$f$ and $g$ are convex. Which function may fail to be convex?",
                     "options": ["$f - g$", "$f + g$", "$\\max(f, g)$", "$3f$"], "correctAnswer": 0,
                     "explanation": "With $f = 0$ and $g = x^2$, the difference is $-x^2$."},
                    {"id": "pcon-3", "question": "Gradient descent on a convex, differentiable loss stops at a point where the gradient is exactly zero. What do you know?",
                     "options": ["It may be a saddle point", "It's a global minimum", "It's a local minimum, but maybe not global", "You have to try other starts"], "correctAnswer": 1,
                     "explanation": "The tangent there is flat, and a convex function never goes below its tangents."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? Select all.",
             "options": ["For a convex function, every local minimum is global", "Every convex function has a minimum", "The sum of two convex functions is convex", "The product of two convex functions is always convex", "A twice differentiable function with $f'' \\ge 0$ everywhere is convex"],
             "correctAnswer": [0, 2, 4],
             "explanation": "$e^x$ has no minimum. And $x \\cdot x^2 = x^3$ isn't convex, although both factors are."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "A linear program has the corners $(0,0)$, $(5,0)$, $(3,4)$ and $(0,6)$. What is the maximum of $3x + 2y$?",
             "correctAnswer": "17", "tolerance": 0.001,
             "explanation": "The values are 0, 15, 17 and 12."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "A function with exactly one local minimum must be convex.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: $1 - e^{-x^2}$ has a single minimum, but it flattens out on both sides, and some chords run below the graph."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "You're at $x = 5$, where $f'(5) = 6$ and $f''(5) = 3$. Where does one Newton step take you?",
             "correctAnswer": "3", "tolerance": 0.001,
             "explanation": "$5 - \\frac63 = 3$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "Why are convex problems so pleasant to optimize?",
             "options": ["They need no data", "Their gradient is always large", "They always have a solution with whole numbers", "A downhill path can't end in a false minimum, so the starting point doesn't decide the result"], "correctAnswer": 3,
             "explanation": "Once you're at a local minimum, you're done."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "$f$ is convex, with $f(0) = 2$ and $f(4) = 10$. What is the largest value that $f(1)$ can have?",
             "correctAnswer": "4", "tolerance": 0.001,
             "explanation": "The chord at $x = 1$ is a quarter of the way: $\\frac34 \\times 2 + \\frac14 \\times 10 = 4$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This check calls $x^2 + 3xy + y^2$ convex. What's wrong?",
             "code": "def is_convex(H):\n    return all(H[i, i] >= 0 for i in range(len(H)))",
             "options": ["It should use `> 0` instead of `>= 0`", "It only looks at the diagonal; all eigenvalues of the Hessian must be at least 0", "`len(H)` is wrong for matrices", "Convexity can't be read from the Hessian"], "correctAnswer": 1,
             "explanation": "Use `np.linalg.eigvalsh(H).min() >= -tol`, with a small tolerance for rounding errors."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "Ridge regression, fully converged, has a validation error that's too high. Someone suggests ten new random starting points. What do you say?",
             "options": ["Good idea, one of them may find a better minimum", "Better use a hundred", "It won't help: the loss is convex, so every start leads to the same solution. Change the features, the data or the regularization", "Switch to a larger learning rate"], "correctAnswer": 2,
             "explanation": "Restarts are a tool for problems that aren't convex."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the parts of one Newton step.",
             "items": ["Jump to the bottom of that parabola", "Compute the gradient and the Hessian at the current point", "Check whether the gradient is small enough to stop", "Use them to build the best-fitting parabola"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Measure, fit, jump, check."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"What is convexity, and why should a machine learning engineer care?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Definition: chords lie above the graph (or the Hessian has no negative eigenvalues), which makes every local minimum global",
                               "Convex examples: linear and logistic regression, SVMs. There the starting point doesn't matter, and poor results aren't the optimizer's fault once it has converged",
                               "Neural networks aren't convex, so initialization, learning rate and seed matter, although SGD usually finds good solutions"],
             "explanation": "Definition, consequence, and where it does and doesn't hold."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Is it one bowl?** Build tools that look for dents in a function, and see what convexity buys you.\n\n1. `find_violation`: test all chords between grid points and return the worst one. `None` means \"no violation found\", not \"proved convex\".\n2. `numeric_hessian` and `convex_on_grid`: do the same for functions of two variables, with the eigenvalues of the Hessian.\n3. `newton` and `same_minimum`: jump to the minimum with the curvature, and check whether gradient descent ends at the same place from every start.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "The chord test", "description": "Find the worst chord on a grid.", "tests": M1_TESTS},
                {"id": "m2", "title": "The Hessian test", "description": "Eigenvalues at every grid point.", "tests": M2_TESTS},
                {"id": "m3", "title": "Use the curvature", "description": "Newton's method, and many starting points.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], _q["id"]

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
