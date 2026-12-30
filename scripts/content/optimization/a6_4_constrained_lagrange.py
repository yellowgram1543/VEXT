"""
Generates A6.4 "Constrained Optimization & Lagrange Multipliers" (MML 7.2, written in our own words).

Run from the repo root:
    python3 scripts/content/optimization/a6_4_constrained_lagrange.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "optimization", "chapters", "04-constrained-optimization-lagrange.json")
PURPLE, ORANGE, GREY = "#7B287D", "#E07A5F", "#94A3B8"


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
# rope of 20 m: 2x + 2y = 20, maximise xy. grad f = (y, x), grad g = (2, 2)
assert 9 * 1 == 9 and 7 * 3 == 21 and max(x / 10 * (10 - x / 10) for x in range(101)) == 25
assert 5 / 2 == 2.5 and near((21 / 4) ** 2, 27.5625) and near((21 / 4) ** 2 - 25, 2.5625)
# with a wall: x + 2y = 20 -> grad g = (1, 2): y = lam, x = 2 lam
lam = 20 / 4
assert (2 * lam, lam, 2 * lam * lam) == (10, 5, 50) and max(x / 10 * (20 - x / 10) / 2 for x in range(201)) == 50
# x + 2y on the circle x^2 + y^2 = 5
for s in (1, -1):
    x, y, l = s * 1, s * 2, s * 0.5
    assert 1 == 2 * l * x and 2 == 2 * l * y and x * x + y * y == 5 and x + 2 * y == 5 * s
# [[2,1],[1,2]] has eigenvalues 3 and 1
r = 1 / math.sqrt(2)
assert near(2 * r * r + 2 * r * r + 2 * r * r, 3) and near(2 * r * r - 2 * r * r + 2 * r * r, 1)
# min (x-3)^2 with x <= 1: mu = 4, dual 2mu - mu^2/4
assert 2 * (1 - 3) + 4 == 0 and max(2 * m / 10 - (m / 10) ** 2 / 4 for m in range(101)) == 4 == (1 - 3) ** 2
for m in (0, 1, 4, 7):
    x = 3 - m / 2
    assert near((x - 3) ** 2 + m * (x - 1), 2 * m - m * m / 4)
# practice and quiz
assert 12 / 4 == 3 and 20 * 10 == 200 and 3**2 + 3**2 == 18 and 6 * 6 == 36 and 7 * 7 == 49 and 4 * 0.5 == 2
assert 2 * (3 - 5) + 4 == 0
# r-p1: point on x + y = 4 closest to the origin
assert 2**2 + 2**2 == 8

TRACE_CODE = """x = 8
x = x + 0.25 * ((10 - x) - x)
x = x + 0.25 * ((10 - x) - x)
x = x + 0.25 * ((10 - x) - x)
area = x * (10 - x)"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": dict(ns)})
    return trace


TRACE = build_trace(TRACE_CODE)
assert [s["vars"]["x"] for s in TRACE[:4]] == [8, 6.5, 5.75, 5.375] and TRACE[4]["vars"]["area"] == 24.859375
for step, note in zip(TRACE, [
        "Width 8, so the height is 10 − 8 = 2 and the area 16. We always stay on the constraint.",
        "More width gains the height (2) but loses the width (8): slope −6. So we make it narrower.",
        "The slope is now 3.5 − 6.5 = −3.",
        "The slope is 4.25 − 5.75 = −1.5. Each step halves the distance to 5.",
        "Almost 25, the best possible area."]):
    step["note"] = note

CODE_ROPE = """print('width   height   area   grad f          grad g      same direction?')
for x in [1, 3, 5, 7, 9]:
    y = 10 - x                          # 2x + 2y = 20
    grad_f = (y, x)
    grad_g = (2, 2)
    cross = grad_f[0] * grad_g[1] - grad_f[1] * grad_g[0]
    print(f'{x:>5}   {y:>6}   {x * y:>4}   {str(grad_f):<13}   {grad_g}   {cross == 0}')

print()
print('rope   best area   gain per metre   lambda = rope / 8')
for rope in [20, 21, 24, 40]:
    best = (rope / 4) ** 2
    gain = ((rope + 0.001) / 4) ** 2 - best
    print(f'{rope:>4}   {best:>9.4f}   {gain / 0.001:>14.3f}   {rope / 8:>17.3f}')"""

CODE_KKT = """def solve(target, limit):
    # minimise (x - target)^2 with x <= limit
    x = min(target, limit)
    mu = 2 * (target - x)               # from 2(x - target) + mu = 0
    return x, mu

print('limit   best x   loss     mu   constraint')
for limit in [1, 2, 2.5, 3, 4, 10]:
    x, mu = solve(3, limit)
    state = 'active' if x == limit else 'has slack'
    print(f'{limit:>5}   {x:>6}   {(x - 3) ** 2:>4}   {mu:>4}   {state}')"""

OUT_ROPE, OUT_KKT = run(CODE_ROPE), run(CODE_KKT)
print(OUT_ROPE, OUT_KKT, sep="\n")

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np

# 20 m of rope around a rectangle: maximise the area with 2x + 2y = 20
def area(p):
    return p[0] * p[1]


def rope(p):
    return 2 * p[0] + 2 * p[1] - 20


def area_grad(p):
    return np.array([p[1], p[0]])


def numeric_grad(f, p, h=1e-5):
    # TODO: for each coordinate i: (f(p + h in i) - f(p - h in i)) / (2h). Return an array.
    pass


def is_candidate(f, g, p, tol=1e-4):
    # TODO: True if p = (x, y) could be a constrained optimum:
    #   1. p lies on the constraint: |g(p)| <= tol
    #   2. the gradients are parallel: |fx * gy - fy * gx| < tol
    pass


def project_line(p, a, c):
    # TODO: the point on the line a . x = c that is closest to p:
    #   p - (a . p - c) / (a . a) * a
    pass


def projected_ascent(grad_f, a, c, start, lr, steps):
    # TODO: project the start onto the line. Then repeat:
    #   a step UPHILL (we maximise), then project back onto the line. Return the last point.
    pass


def shadow_price(best_value, c, h=1e-3):
    # TODO: how fast does the best value grow with the constraint's constant c? (central difference)
    pass


def limited_minimum(target, limit):
    # TODO: minimise (x - target)^2 with x <= limit. Return (x, mu),
    # where mu >= 0 solves 2(x - target) + mu = 0.
    pass


for p in [(5, 5), (8, 2), (4, 4)]:
    print(p, "candidate?", is_candidate(area, rope, p))
best = projected_ascent(area_grad, [2, 2], 20, [9, 1], 0.2, 100)
if best is not None:
    print("best rectangle:", np.round(best, 4), "area", round(float(area(best)), 4))
print("one more metre of rope is worth:", shadow_price(lambda c: (c / 4) ** 2, 20))
print("limit 1:", limited_minimum(3, 1), " limit 5:", limited_minimum(3, 5))
'''
M1_TESTS = """import numpy as np
_a = lambda p: p[0] * p[1]
_g = lambda p: 2 * p[0] + 2 * p[1] - 20
_n = numeric_grad(lambda p: p[0] ** 2 + 3 * p[1], [2, 7])
assert _n is not None, 'numeric_grad returns nothing yet'
assert np.allclose(_n, [4, 3], atol=1e-6), 'change one coordinate at a time, and divide by 2h'
assert np.allclose(numeric_grad(lambda p: p[0] * p[1] * p[2], np.array([1.0, 2.0, 3.0])), [6, 3, 2], atol=1e-6)
_c = is_candidate(_a, _g, (5, 5))
assert _c is not None, 'is_candidate returns nothing yet'
assert _c == True
assert is_candidate(_a, _g, (8, 2)) == False, 'on the constraint, but the gradients are not parallel'
assert is_candidate(_a, _g, (4, 4)) == False, 'parallel gradients, but the point is not on the constraint'
_s, _k = (lambda p: p[0] + 2 * p[1]), (lambda p: p[0] ** 2 + p[1] ** 2 - 5)
assert is_candidate(_s, _k, (1, 2)) == True and is_candidate(_s, _k, (-1, -2)) == True, 'opposite directions are parallel too'
assert is_candidate(_s, _k, (2, 1)) == False"""
M2_TESTS = """import numpy as np
_p = project_line([9, 3], [2, 2], 20)
assert _p is not None, 'project_line returns nothing yet'
assert np.allclose(_p, [8, 2]), 'move along a until a . p = c'
assert np.allclose(project_line([0, 0], [3, 4], 25), [3, 4])
assert np.allclose(project_line([7, 3], [1, 1], 10), [7, 3]), 'a point on the line must stay where it is'
_ag = lambda p: np.array([p[1], p[0]])
_q = projected_ascent(_ag, [2, 2], 20, [9, 1], 0.2, 100)
assert _q is not None, 'projected_ascent returns nothing yet'
assert np.allclose(_q, [5, 5], atol=1e-3), 'the best rectangle is the square'
assert np.allclose(projected_ascent(_ag, [1, 2], 20, [2, 3], 0.1, 500), [10, 5], atol=1e-3), 'with a wall on one side: 10 by 5'
assert np.allclose(projected_ascent(_ag, [2, 2], 20, [9, 3], 0.2, 0), [8, 2]), 'project the start as well'
assert np.allclose(projected_ascent(_ag, [2, 2], 20, [8, 2], 0.5, 1), [6.5, 3.5]), 'one step uphill, then back onto the line'"""
M3_TESTS = """_s = shadow_price(lambda c: (c / 4) ** 2, 20)
assert _s is not None, 'shadow_price returns nothing yet'
assert abs(_s - 2.5) < 1e-6, 'the price should equal the multiplier lambda = 2.5'
assert abs(shadow_price(lambda c: c ** 3, 1, h=0.1) - 3.01) < 1e-9, 'use the central difference with the given h'
_l = limited_minimum(3, 1)
assert _l is not None, 'limited_minimum returns nothing yet: return (x, mu)'
assert tuple(_l) == (1, 4), 'the limit is active: x = 1 and mu = 4'
assert tuple(limited_minimum(3, 5)) == (3, 0), 'the limit has slack: it costs nothing, so mu = 0'
assert tuple(limited_minimum(3, 3)) == (3, 0)
assert tuple(limited_minimum(-1, -4)) == (-4, 6)"""
_ns = {}
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "04-constrained-optimization-lagrange.apply.py"), encoding="utf-8").read(), _ns)
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "op-constrained",
    "slug": "04-constrained-optimization-lagrange",
    "title": "Constrained Optimization & Lagrange Multipliers",
    "glossary": [
        {"term": "constraint", "definition": "A condition the solution must satisfy, such as $2x + 2y = 20$ or $x \\le 5$."},
        {"term": "feasible", "definition": "Allowed: a point that satisfies all constraints."},
        {"term": "Lagrange multiplier", "definition": "The number $\\lambda$ in $\\nabla f = \\lambda\\nabla g$. It also tells how much the best value changes if the constraint is loosened a little."},
        {"term": "Lagrangian", "definition": "The function $\\mathcal{L} = f - \\lambda g$. Setting all its partial derivatives to zero gives the Lagrange condition and the constraint."},
        {"term": "shadow price", "definition": "Another name for the multiplier: the value of one more unit of a limited resource."},
        {"term": "active constraint", "definition": "An inequality that holds with equality at the solution: you're standing right at the limit."},
        {"term": "KKT conditions", "definition": "The extension of Lagrange's idea to inequalities (Karush, Kuhn and Tucker)."},
        {"term": "projected gradient descent", "definition": "Take a normal gradient step, then move to the nearest allowed point."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Twenty Metres of Rope",
                 "content": "Meena may put tables outside the stall, as long as she marks the area with a rope. She has exactly 20 metres of it, and she wants the largest rectangle she can get.\n\nSo far we've looked for the lowest or highest point anywhere. That would be silly here: without a limit, the best area is infinite. What makes the question interesting is the rope.\n\nReal problems nearly always look like this. You want the best result **within a budget**: of money, time, memory, or size of the weights. In this chapter we learn a beautiful trick for such problems. It was found by Joseph-Louis Lagrange in the 18th century."},
                {"id": "u-setup", "type": "callout",
                 "data": {"variant": "definition", "label": "The problem",
                          "body": "$$\\text{maximise } f(x, y) \\quad \\text{subject to} \\quad g(x, y) = 0.$$\n\n$f$ is the **objective**, and $g(x, y) = 0$ is the **[[constraint]]**. A point that satisfies the constraint is called **[[feasible]]**.\n\nFor the rope: $f = xy$ is the area and $g = 2x + 2y - 20$. All feasible points lie on a line. We look for the best point *on this line*, not in the whole plane."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "Which rectangle with a perimeter of 20 metres has the largest area?",
                 "data": {"options": ["9 m × 1 m", "7 m × 3 m", "5 m × 5 m", "They're all equal, because the rope has the same length"],
                          "answer": "5 m × 5 m.",
                          "explanation": "The areas are 9, 21 and 25 m². The same rope can enclose very different areas, and the square is the best rectangle."}},
                {"id": "u-idea", "type": "callout",
                 "data": {"variant": "key-idea", "label": "The idea: walk along the constraint",
                          "body": "Imagine that you walk along the constraint line across a map of $f$. The contour lines show places of equal value.\n\n- While your path **crosses** contour lines, $f$ is changing. So you can still improve by going on, or by turning round.\n- At the best point, the path can't cross a contour any more. It only **touches** it.\n\nWhere two curves touch, they have the same direction. The gradient is always perpendicular to a contour line (A4.2), so there the two gradients point along the same line:\n\n$$\\nabla f \\parallel \\nabla g.$$"}},
                {"id": "u-viz-rope", "type": "visualizer", "title": "Find the point where the curves touch",
                 "data": {"lens": "constraint-plot", "visualizerData": {
                     "objective": "x*y", "constraint": "2*x + 2*y - 20", "range": {"x": [0, 10], "y": [0, 10]}, "showGradients": True,
                     "instructions": "Slide the point along the constraint. The green arrow is $\\nabla f$ and the purple one $\\nabla g$. As long as they point in different directions, the area can still grow. At $x = y = 5$ they line up, the contour just touches the line, and $\\lambda \\approx 2.5$."}}},
                {"id": "u-theorem", "type": "callout",
                 "data": {"variant": "theorem", "label": "The Lagrange condition",
                          "body": "If $f$ has a maximum or minimum on the curve $g = 0$ at some point, and $\\nabla g \\ne \\mathbf{0}$ there, then there is a number $\\lambda$ with\n\n$$\\nabla f = \\lambda\\,\\nabla g.$$\n\nThis number is the **[[Lagrange multiplier]]**. Together with $g(x, y) = 0$, you have as many equations as unknowns: three equations for $x$, $y$ and $\\lambda$.",
                          "proof": "Walk along the curve $g = 0$ with the velocity $\\mathbf{t}$. By the chain rule, $f$ changes at the rate $\\nabla f \\cdot \\mathbf{t}$. At a maximum or minimum on the curve this rate must be 0, so $\\nabla f$ is perpendicular to $\\mathbf{t}$. Along the curve $g$ stays 0, so $\\nabla g \\cdot \\mathbf{t} = 0$ too. In the plane, two vectors perpendicular to the same direction are parallel."}},
                {"id": "u-we", "type": "worked-example", "title": "The rope, step by step",
                 "data": [
                     {"label": "Gradients", "content": "$f = xy$ gives $\\nabla f = (y, x)$. $g = 2x + 2y - 20$ gives $\\nabla g = (2, 2)$."},
                     {"label": "Lagrange condition", "content": "$y = 2\\lambda$ and $x = 2\\lambda$. So $x = y$: a square."},
                     {"label": "Add the constraint", "content": "$2x + 2x = 20$, so $x = y = 5$."},
                     {"label": "Multiplier and value", "content": "$\\lambda = 5/2 = 2.5$, and the area is $25$ m²."}],
                 "meta": {"insight": "The Lagrange condition gave the shape, and the constraint gave the size."}},
                {"id": "u-lagrangian", "type": "callout",
                 "data": {"variant": "definition", "label": "Everything in one function",
                          "body": "Put both parts together in the **[[Lagrangian]]**:\n\n$$\\mathcal{L}(x, y, \\lambda) = f(x, y) - \\lambda\\,g(x, y).$$\n\nNow set **all** its partial derivatives to zero:\n\n- by $x$ and $y$: $\\nabla f = \\lambda\\nabla g$\n- by $\\lambda$: $g(x, y) = 0$\n\nA problem *with* a constraint has become a system of equations *without* one. Many books write $f + \\lambda g$. For an equality this only changes the sign of $\\lambda$."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: use the wall",
                 "data": {"steps": [
                     {"content": "Meena notices that one side can be the wall of the stall. The rope only has to cover $x + 2y = 20$. Maximise $xy$. Now $\\nabla f = (y, x)$ and $\\nabla g = (1, 2)$."},
                     {"content": "The Lagrange condition says $y = \\lambda$ and $x = 2\\lambda$."},
                     {"blank": True, "prompt": "Put both into the constraint: $2\\lambda + 2\\lambda = 20$, so $\\lambda = \\;?$", "format": "numeric", "answer": "5"},
                     {"blank": True, "prompt": "The side along the wall is $x = \\;?$", "format": "numeric", "answer": "10"},
                     {"blank": True, "prompt": "The area is $\\;?$", "format": "numeric", "answer": "50"}],
                     "explanation": "Twice the area with the same rope, and the best shape is no longer a square."}},
                {"id": "u-price", "type": "callout",
                 "data": {"variant": "theorem", "label": "The multiplier is the price of the limit",
                          "body": "Write the constraint as $h(x, y) = c$, for example $2x + 2y = 20$. Let $f^*(c)$ be the best value for the budget $c$. Then\n\n$$\\lambda = \\frac{d f^*}{d c}.$$\n\nIn words: $\\lambda$ says how much the best result improves per extra unit of budget. Economists call it the **[[shadow price]]**.\n\nFor the rope, $\\lambda = 2.5$: one more metre should bring about $2.5$ m² more. The true gain from 20 to 21 metres is $27.5625 - 25 = 2.5625$.",
                          "proof": "When $c$ changes, the best point $\\mathbf{x}(c)$ moves. By the chain rule, $\\frac{df^*}{dc} = \\nabla f \\cdot \\mathbf{x}'(c) = \\lambda\\nabla h \\cdot \\mathbf{x}'(c)$. And $h(\\mathbf{x}(c)) = c$ for every $c$, so $\\nabla h \\cdot \\mathbf{x}'(c) = 1$."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "Maximise $xy$ subject to $x + y = 12$. What is the largest value of $xy$?",
                          "format": "numeric", "answer": "36", "tolerance": 0.001,
                          "explanation": "$(y, x) = \\lambda(1, 1)$ gives $x = y = 6$, so $xy = 36$."}},
                {"id": "u-viz-circle", "type": "visualizer", "title": "One condition, two answers",
                 "data": {"lens": "constraint-plot", "visualizerData": {
                     "objective": "x + 2*y", "constraint": "x^2 + y^2 - 5", "range": {"x": [-3, 3], "y": [-3, 3]}, "showGradients": True,
                     "instructions": "The constraint is now a circle. Go all the way round. The arrows line up **twice**: near $(1, 2)$ with $f = 5$, and near $(-1, -2)$ with $f = -5$, where they point in opposite directions. One is the maximum and the other the minimum."}}},
                {"id": "u-pitfall-cand", "type": "pitfall",
                 "meta": {"misconception": "A solution of the Lagrange equations is the maximum.",
                          "correction": "It's only a *candidate*: it can be a maximum, a minimum, or neither. Find all candidates, compute $f$ at each one, and compare. If the feasible set has ends or corners, check those as well."}},
                {"id": "u-pitfall-zero", "type": "pitfall",
                 "meta": {"misconception": "At the best point the gradient of $f$ must be zero, as always.",
                          "correction": "That's the rule *without* constraints. With the rope, $\\nabla f = (5, 5)$ at the best point: $f$ would still like to grow, but only in a direction that the rope doesn't allow. What must be zero is the part of $\\nabla f$ *along* the constraint."}},
                {"id": "u-ineq", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Budgets are usually inequalities",
                          "body": "Meena doesn't have to use the whole rope. The honest constraint is \"**at most** 20 metres\". For a condition like $h(\\mathbf{x}) \\le 0$ there are only two cases:\n\n- **The limit doesn't matter.** The best point lies inside the allowed region. Then it's a normal optimum with $\\nabla f = \\mathbf{0}$, and the multiplier is 0.\n- **The limit matters.** The best point lies on the edge, and the limit is an **[[active constraint]]**. Then Lagrange's condition holds as before.\n\nSo a limit either costs nothing, or you're standing right at it."}},
                {"id": "u-viz-kkt", "type": "visualizer", "title": "When does the limit start to hurt?",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 6, "label": "x"},
                     "y": {"min": -0.5, "max": 9, "label": "loss"},
                     "params": [{"name": "b", "min": 0.5, "max": 5.5, "step": 0.1, "value": 1.5, "label": "limit: x at most"}],
                     "functions": [{"expr": "(x - 3)^2", "label": "loss (x − 3)²", "color": PURPLE}],
                     "points": [{"x": "min(b, 3)", "y": "(min(b, 3) - 3)^2", "label": "best allowed", "color": ORANGE},
                                {"x": "b", "y": "0", "label": "limit", "color": GREY}],
                     "instructions": "Only values up to the grey limit are allowed. While it's below 3, the best point sits right at the limit, and the curve still falls there: the limit costs you something. The slope $2(b - 3)$ shows how much. Move the limit past 3 and the orange point stops following. The limit no longer matters."}}},
                {"id": "u-kkt", "type": "callout",
                 "data": {"variant": "theorem", "label": "The KKT conditions",
                          "body": "To **minimise** $f(\\mathbf{x})$ subject to $h(\\mathbf{x}) \\le 0$, look for a point $\\mathbf{x}$ and a multiplier $\\mu$ with\n\n1. $\\nabla f + \\mu\\nabla h = \\mathbf{0}$ (the forces balance)\n2. $h(\\mathbf{x}) \\le 0$ (the point is allowed)\n3. $\\mu \\ge 0$ (a limit can only push back, never pull)\n4. $\\mu\\,h(\\mathbf{x}) = 0$ (either the limit is active, or $\\mu = 0$)\n\nThese are the **[[KKT conditions]]**. Under mild conditions, every minimum satisfies them. For convex problems (A6.5), a point that satisfies them is a global minimum."}},
                {"id": "u-we-kkt", "type": "worked-example", "title": "KKT on the simplest example",
                 "data": [
                     {"label": "Problem", "content": "Minimise $(x - 3)^2$ with $x \\le 1$, so $h = x - 1$. The first condition is $2(x - 3) + \\mu = 0$."},
                     {"label": "Try: limit inactive", "content": "$\\mu = 0$ gives $x = 3$. But $3 \\le 1$ is false, so this case is out."},
                     {"label": "Try: limit active", "content": "$x = 1$ gives $\\mu = -2(1 - 3) = 4$. That's not negative, so all conditions hold. ✓"},
                     {"label": "Meaning", "content": "The best loss is 4. If the limit were loosened a little, the loss would fall at the rate $\\mu = 4$ per unit."}],
                 "meta": {"insight": "Solving KKT by hand means trying the cases \"active\" and \"inactive\"."}},
                {"id": "u-table", "type": "comparison", "title": "Which condition when?",
                 "data": {"headers": ["Problem", "Condition at the optimum", "Multiplier"],
                          "items": [["No constraint", "$\\nabla f = \\mathbf{0}$", "none"],
                                    ["Equality $g = 0$", "$\\nabla f = \\lambda\\nabla g$ and $g = 0$", "any sign"],
                                    ["Inequality, with slack", "$\\nabla f = \\mathbf{0}$", "$\\mu = 0$"],
                                    ["Inequality, active", "$\\nabla f = -\\mu\\nabla h$ and $h = 0$", "$\\mu \\ge 0$"]]}},
                {"id": "u-counter", "type": "counterexample", "title": "More budget doesn't always help",
                 "meta": {"misconception": "Loosening a limit always gives a better result.",
                          "correction": "Only if the limit is active. If you're using 15 of 20 allowed metres because 15 is already ideal, a 30-metre rope changes nothing. The multiplier tells you in advance: $\\mu = 0$ means this limit isn't what's holding you back. Look for the constraint with a large multiplier instead."}},
                {"id": "u-proj", "type": "callout",
                 "data": {"variant": "key-idea", "label": "What if you can't solve the equations?",
                          "body": "Then use **[[projected gradient descent]]**: take a normal gradient step, and if you've left the allowed region, go to the nearest allowed point. Repeat.\n\nThis works well when projecting is easy. For a line or plane $\\mathbf{a} \\cdot \\mathbf{x} = c$, the nearest point is\n\n$$\\mathbf{p} - \\frac{\\mathbf{a} \\cdot \\mathbf{p} - c}{\\mathbf{a} \\cdot \\mathbf{a}}\\,\\mathbf{a}.$$\n\nFor a limit like $x \\le b$, you just cut $x$ off at $b$. You'll write this method in the Apply stage."}},
                {"id": "u-viz-pca", "type": "visualizer", "title": "A surprise: eigenvectors",
                 "data": {"lens": "constraint-plot", "visualizerData": {
                     "objective": "2*x^2 + 2*x*y + 2*y^2", "constraint": "x^2 + y^2 - 1", "range": {"x": [-1.5, 1.5], "y": [-1.5, 1.5]}, "showGradients": True,
                     "instructions": "The objective is $\\mathbf{w}^T S\\mathbf{w}$ for a matrix $S$ with 2 on the diagonal and 1 elsewhere. The constraint says that $\\mathbf{w}$ has length 1. Go round the circle: the arrows line up four times, along the two diagonals, with $\\lambda = 3$ and $\\lambda = 1$. Those are the eigenvectors and eigenvalues of $S$."}}},
                {"id": "u-deeper", "type": "go-deeper", "title": "The dual problem",
                 "content": "**Why eigenvectors?** Maximise $\\mathbf{w}^T S\\mathbf{w}$ subject to $\\mathbf{w}^T\\mathbf{w} = 1$, for a symmetric $S$. The gradients are $2S\\mathbf{w}$ and $2\\mathbf{w}$, so Lagrange's condition says\n\n$$S\\mathbf{w} = \\lambda\\mathbf{w}.$$\n\nEvery candidate is an eigenvector, and its value is $\\mathbf{w}^T S\\mathbf{w} = \\lambda$. So the maximum is the largest eigenvalue. This one line is the heart of PCA (B5.3).\n\n**Duality.** For \"minimise $f$ subject to $h \\le 0$\", fix a $\\mu \\ge 0$ and minimise the Lagrangian without any constraint:\n\n$$D(\\mu) = \\min_{\\mathbf{x}} \\left[f(\\mathbf{x}) + \\mu\\,h(\\mathbf{x})\\right].$$\n\n$D(\\mu)$ is never larger than the true answer, because at allowed points we've only added something that isn't positive. Finding the **best** lower bound, $\\max_{\\mu \\ge 0} D(\\mu)$, is called the **dual problem**.\n\nFor our example $(x - 3)^2$ with $x \\le 1$, the inner minimum is at $x = 3 - \\frac{\\mu}{2}$, which gives $D(\\mu) = 2\\mu - \\frac{\\mu^2}{4}$. Its maximum is at $\\mu = 4$, with the value 4: exactly the answer of the original problem. For convex problems this is normally the case. Support vector machines are often solved in this dual form (B3.3).",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**Regularization is a hidden constraint.** Ridge regression adds $\\lambda\\lVert\\mathbf{w}\\rVert^2$ to the loss. That's the Lagrangian of \"minimise the loss, with the weights inside a ball\". The $\\lambda$ you tune is the multiplier: a large $\\lambda$ means a small ball (B2.4).\n\n**Why lasso gives zeros.** With $\\lvert w_1\\rvert + \\lvert w_2\\rvert \\le t$, the allowed region is a diamond. Contours often touch it at a corner, and at a corner some weights are exactly 0.\n\n**Support vector machines.** \"Make the margin as wide as possible, with every point on the correct side.\" There's one multiplier per training point, and most of them are 0. The few points with $\\mu > 0$ are the support vectors.\n\n**PCA.** The direction with the largest variance, among all directions of length 1.\n\n**Probabilities.** They must add up to 1. With this constraint, the distribution of largest entropy over $K$ outcomes comes out as the uniform one, and maximum likelihood for categories comes out as counting.\n\n**Bounded weights.** Cutting weights off at a limit after each step is projected gradient descent."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "A constraint limits where you may search. Allowed points are called feasible.",
                     "At a constrained optimum, contour and constraint touch, so the gradients are parallel.",
                     "Lagrange condition plus constraint: as many equations as unknowns.",
                     "The solutions are candidates. Compare their values.",
                     "The multiplier is a price: the gain per extra unit of budget.",
                     "An inequality is either active or has the multiplier 0 (KKT).",
                     "If the equations are too hard, take gradient steps and project back."],
                     "formulas": ["\\nabla f = \\lambda\\,\\nabla g",
                                  "\\mathcal{L} = f - \\lambda g",
                                  "\\lambda = \\frac{d f^*}{d c}",
                                  "\\mu \\ge 0, \\quad \\mu\\,h(\\mathbf{x}) = 0"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Uphill, but only along the rope",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 1, "variable": "x", "answer": "6.5"},
                                      {"atStep": 2, "variable": "x", "answer": "5.75"}]}},
                {"id": "r-code-rope", "type": "runnable-code", "title": "Parallel gradients, and the price of a metre",
                 "data": {"code": CODE_ROPE, "editable": True, "packages": [], "expectedOutput": OUT_ROPE}},
                {"id": "r-code-kkt", "type": "runnable-code", "title": "Loosen the limit and watch the multiplier",
                 "data": {"code": CODE_KKT, "editable": True, "packages": [], "expectedOutput": OUT_KKT}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["Maximise $f = xy$ subject to $x + y = 8$.",
                                    "The gradient is $\\nabla f = (y, x)$.",
                                    "At a maximum the gradient is zero, so $x = 0$ and $y = 0$.",
                                    "So the largest value of $xy$ is 0."],
                          "errorLine": 2,
                          "explanation": "With a constraint, the condition is $\\nabla f = \\lambda\\nabla g$, not $\\nabla f = \\mathbf{0}$. The point $(0, 0)$ isn't even on the line. Correct: $(y, x) = \\lambda(1, 1)$, so $x = y = 4$ and $xy = 16$."}},
                {"id": "r-matching", "type": "matching", "title": "Match the idea to its meaning",
                 "data": {"left": ["$\\nabla f = \\lambda\\nabla g$", "$\\mu = 0$", "A large $\\lambda$", "Feasible", "Projection"],
                          "right": ["The contour touches the constraint", "This limit isn't holding you back", "Extra budget is worth a lot", "Satisfies all constraints", "Go to the nearest allowed point"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Condition, price and feasibility: the three ideas of this chapter."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Lagrange condition", "back": "$\\nabla f = \\lambda\\nabla g$, together with $g = 0$."},
                     {"front": "Why must the gradients be parallel?", "back": "Otherwise a step along the constraint would still improve $f$."},
                     {"front": "The Lagrangian", "back": "$\\mathcal{L} = f - \\lambda g$. Set all partial derivatives to 0."},
                     {"front": "What does $\\lambda$ tell you?", "back": "How much the best value changes per extra unit of budget."},
                     {"front": "The four KKT conditions", "back": "Balanced gradients, point allowed, $\\mu \\ge 0$, and $\\mu h = 0$."},
                     {"front": "Maximise $\\mathbf{w}^T S\\mathbf{w}$ with $\\lVert\\mathbf{w}\\rVert = 1$", "back": "The eigenvector with the largest eigenvalue ($S$ symmetric)."},
                     {"front": "Projected gradient descent", "back": "Gradient step, then move to the nearest allowed point."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain why the path along a constraint only touches a contour line at the best point and doesn't cross it.",
                          "minChars": 80,
                          "modelAnswer": "If the path crosses a contour line, the values on one side are higher than on the other. So by moving a bit further along the path, or a bit back, you'd reach a better value, and this point can't be the best. At the best point no direction along the path helps, so the path runs along the contour for a moment: they touch. That means both curves have the same direction there, and so their gradients are parallel.",
                          "rubric": ["Crossing means a better value on one side", "At the best point no move along the path helps", "Touching curves have parallel gradients"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Find the point on the line $x + y = 4$ that is closest to the origin. (Minimise $x^2 + y^2$.)",
                 "solution": "$\\nabla f = (2x, 2y)$ and $\\nabla g = (1, 1)$, so $2x = \\lambda = 2y$, and $x = y$. The constraint gives $x = y = 2$. The squared distance is 8, so the distance is $\\sqrt8 \\approx 2.83$. Note that $\\nabla f = (4, 4)$ is perpendicular to the line: the shortest way to a line meets it at a right angle."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "A company solves its production plan. The multiplier for machine hours is 120 (rupees per hour), and the one for storage space is 0. An extra machine hour can be rented for 90 rupees. What would you advise?",
                 "solution": "Renting is worth it: an extra hour brings about 120 rupees and costs 90. More storage would bring nothing, because the current space isn't used up. The numbers hold only for *small* changes. After some extra hours, another limit may become active and the price changes."},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "Maximise the entropy $-\\sum_i p_i \\ln p_i$ of $K$ probabilities with $\\sum_i p_i = 1$. What does Lagrange's condition say about the $p_i$?",
                 "solution": "The derivative by $p_i$ is $-\\ln p_i - 1$, and the constraint has the derivative 1. So $-\\ln p_i - 1 = \\lambda$ for every $i$. All $p_i$ must be equal, and since they add up to 1, $p_i = \\frac1K$. The most uncertain distribution is the uniform one, as we saw in A5.11."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "Maximise $xy$ subject to $x + 2y = 12$. What is $x$?",
                     "answer": "6", "tolerance": 0.001, "hint": "$y = \\lambda$ and $x = 2\\lambda$, so $4\\lambda = 12$."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "A rope of 40 m and a wall as one side: $x + 2y = 40$. What is the largest area in m²?",
                     "answer": "200", "tolerance": 0.001, "hint": "The best shape is $x = 2y$."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "Minimise $x^2 + y^2$ subject to $x + y = 6$. What is the smallest value?",
                     "answer": "18", "tolerance": 0.001, "hint": "$2x = \\lambda = 2y$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "A symmetric matrix $S$ has the eigenvalues 5 and 2. What is the largest value of $\\mathbf{w}^T S\\mathbf{w}$ with $\\lVert\\mathbf{w}\\rVert = 1$?",
                     "answer": "5", "tolerance": 0.001, "hint": "Every candidate is an eigenvector, and its value is its eigenvalue."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "Minimise $(x - 3)^2$ with $x \\le 7$. What is the multiplier $\\mu$?",
                     "answer": "0", "tolerance": 0.001, "hint": "Does the limit matter here?"},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `best_split(total)`: try all whole numbers `x` from 0 to `total`, with `y = total - x`, and return the `(x, y)` with the largest product. If two are equally good, take the smaller `x`.",
                     "initialCode": "def best_split(total):\n    # TODO\n    pass\n\nprint(best_split(20), best_split(7))",
                     "solution": "def best_split(total):\n    best = max(range(total + 1), key=lambda x: x * (total - x))\n    return best, total - best\n\nprint(best_split(20), best_split(7))",
                     "expected": "(10, 10) (3, 4)",
                     "tests": "assert tuple(best_split(20)) == (10, 10)\nassert tuple(best_split(7)) == (3, 4), 'with a tie, take the smaller x'\nassert tuple(best_split(1)) == (0, 1)\nassert tuple(best_split(0)) == (0, 0)",
                     "hints": ["`max(..., key=...)` returns the first of several equally good items."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `project_ball(w, r)`: if the list `w` is longer (as a vector) than `r`, scale it down to length `r`. Otherwise return it unchanged. Round the entries to 4 decimals.",
                     "initialCode": "def project_ball(w, r):\n    # TODO\n    pass\n\nprint(project_ball([3.0, 4.0], 1.0))\nprint(project_ball([0.3, 0.4], 1.0))",
                     "solution": "def project_ball(w, r):\n    length = sum(x * x for x in w) ** 0.5\n    scale = min(1.0, r / length) if length > 0 else 1.0\n    return [round(x * scale, 4) for x in w]\n\nprint(project_ball([3.0, 4.0], 1.0))\nprint(project_ball([0.3, 0.4], 1.0))",
                     "expected": "[0.6, 0.8]\n[0.3, 0.4]",
                     "tests": "assert project_ball([3.0, 4.0], 1.0) == [0.6, 0.8]\nassert project_ball([0.3, 0.4], 1.0) == [0.3, 0.4], 'points inside the ball are already allowed'\nassert project_ball([0.0, 0.0], 1.0) == [0.0, 0.0], 'watch out for division by zero'\nassert project_ball([-6.0, 8.0], 5.0) == [-3.0, 4.0]",
                     "hints": ["The length is $\\sqrt{\\sum w_i^2}$.", "Multiply every entry by `r / length` if the vector is too long."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "You move along a constraint and see that the path crosses a contour line of $f$. What do you know?",
                     "options": ["This is the maximum", "This isn't an optimum, because one direction along the path improves $f$", "The constraint is wrong", "$\\nabla f = \\mathbf{0}$ here"], "correctAnswer": 1,
                     "explanation": "On one side of the contour $f$ is larger, and on the other it's smaller."},
                    {"id": "pcon-2", "question": "An inequality has the multiplier $\\mu = 0$ at the solution. What happens if you loosen this limit a little?",
                     "options": ["The best value improves a lot", "The problem has no solution any more", "The best value gets worse", "Practically nothing"], "correctAnswer": 3,
                     "explanation": "A price of 0: this limit isn't what is holding you back."},
                    {"id": "pcon-3", "question": "Lagrange's equations have two solutions, with $f = 5$ and $f = -5$. What do you do?",
                     "options": ["Compare: 5 is the candidate for the maximum, and $-5$ for the minimum", "Take the first one", "Take the average", "Throw both away"], "correctAnswer": 0,
                     "explanation": "The condition finds candidates for both. The values decide."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? Select all.",
             "options": ["At a constrained optimum, $\\nabla f$ and $\\nabla g$ are parallel (if $\\nabla g \\ne \\mathbf{0}$)", "Every solution of the Lagrange equations is a maximum", "The multiplier shows how the best value changes with the budget", "At a constrained optimum, $\\nabla f$ is always zero", "An inequality that isn't active has the multiplier 0"],
             "correctAnswer": [0, 2, 4],
             "explanation": "The equations only give candidates, and $\\nabla f$ usually isn't zero at the edge."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "Maximise $xy$ subject to $x + y = 14$. What is the largest value of $xy$?",
             "correctAnswer": "49", "tolerance": 0.001,
             "explanation": "$x = y = 7$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "For the constraint $h(\\mathbf{x}) \\le 0$, the multiplier $\\mu$ in the KKT conditions may be negative.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: $\\mu \\ge 0$. A negative value would mean that the solution wants to move away from the limit into the allowed region, so it isn't the best point yet."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "The best profit under a budget has the multiplier $\\lambda = 4$. The budget grows by $0.5$. By about how much does the best profit grow?",
             "correctAnswer": "2", "tolerance": 0.001,
             "explanation": "$4 \\times 0.5 = 2$, as long as the change is small."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "What does the Lagrange condition look like on a contour map?",
             "options": ["The constraint passes through the highest point of the map", "The constraint crosses a contour at a right angle", "The constraint is a straight line", "The constraint touches a contour without crossing it"], "correctAnswer": 3,
             "explanation": "Touching curves share a direction, so their gradients are parallel."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "Minimise $(x - 5)^2$ with $x \\le 3$. What is the KKT multiplier $\\mu$, from $2(x - 5) + \\mu = 0$?",
             "correctAnswer": "4", "tolerance": 0.001,
             "explanation": "The limit is active, so $x = 3$ and $\\mu = -2(3 - 5) = 4$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This projected gradient descent should keep every weight between 0 and 1. The result still has weights below 0. Why?",
             "code": "for _ in range(steps):\n    w = np.clip(w, 0, 1)\n    w = w - lr * grad(w)\nreturn w",
             "options": ["`np.clip` only works for one number", "The projection comes before the step, so the last step can leave the allowed region; clip after the step", "The learning rate must be 1", "It should be `w + lr * grad(w)`"], "correctAnswer": 1,
             "explanation": "First the step, then the projection. Then every returned point is allowed."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "A delivery plan has three limits, with these multipliers: vans 0, drivers 850, fuel 40 (rupees per extra unit). Where should the manager look first?",
             "options": ["At the vans, because their multiplier is 0", "At the fuel", "At the drivers: one more driver improves the result the most", "All three equally"], "correctAnswer": 2,
             "explanation": "Then compare the 850 rupees with what an extra driver costs. More vans would bring nothing."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps of Lagrange's method.",
             "items": ["Solve for the variables and $\\lambda$", "Compare $f$ at all candidates", "Write down $f$ and the constraint $g = 0$", "Set $\\nabla f = \\lambda\\nabla g$ and add $g = 0$"],
             "correctAnswer": [2, 3, 0, 1],
             "explanation": "Set up, condition, solve, compare."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"What is a Lagrange multiplier, and where does the idea show up in machine learning?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["At a constrained optimum the gradients of objective and constraint are parallel, $\\nabla f = \\lambda\\nabla g$, because otherwise a move along the constraint would still improve $f$",
                               "The multiplier is a price: how much the best value changes if the limit is loosened; for inequalities it's 0 when the limit isn't active (KKT)",
                               "Examples: regularization as a limit on the size of the weights, support vectors in SVMs, PCA as an eigenvector problem"],
             "explanation": "Geometry, meaning, and applications."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**The largest area for a fixed rope.** Solve Meena's problem in three ways, and check that they agree.\n\n1. `numeric_grad` and `is_candidate`: test whether a point satisfies Lagrange's condition, using only function values.\n2. `project_line` and `projected_ascent`: walk uphill and return to the rope after every step. This also finds the best shape with a wall on one side.\n3. `shadow_price` and `limited_minimum`: measure what one more metre is worth, and solve a small problem with an inequality.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Check a candidate", "description": "On the constraint, with parallel gradients.", "tests": M1_TESTS},
                {"id": "m2", "title": "Walk along the rope", "description": "Gradient step, then projection.", "tests": M2_TESTS},
                {"id": "m3", "title": "The price of a limit", "description": "Shadow price and an inequality.", "tests": M3_TESTS},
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
