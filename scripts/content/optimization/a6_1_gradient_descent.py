"""
Generates A6.1 "Gradient Descent" (MML 7.1, written in our own words).

Run from the repo root:
    python3 scripts/content/optimization/a6_1_gradient_descent.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "optimization", "chapters", "01-gradient-descent.json")
PURPLE, ORANGE, GREY = "#7B287D", "#E07A5F", "#94A3B8"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
# one dimension: f(w) = (w - 3)^2 + 1, learning rate 0.25: the error halves at every step
w, seen = 0.0, [0.0]
for _ in range(4):
    w -= 0.25 * 2 * (w - 3)
    seen.append(w)
assert seen == [0, 1.5, 2.25, 2.625, 2.8125] and [(x - 3) ** 2 + 1 for x in seen[:3]] == [10, 3.25, 1.5625]
assert all(math.isclose(3 - s, 3 * 0.5**k) for k, s in enumerate(seen))
# two dimensions: f = x^2 + 4y^2 from (4, 2), learning rate 0.1
f = lambda x, y: x * x + 4 * y * y                                        # noqa: E731
gx, gy = 2 * 4, 8 * 2
assert (gx, gy) == (8, 16) and math.isclose(4 - 0.1 * gx, 3.2) and math.isclose(2 - 0.1 * gy, 0.4)
assert f(4, 2) == 32 and round(f(3.2, 0.4), 2) == 10.88
# the direction to the minimum is (-4, -2); the negative gradient is (-8, -16)
assert 4 * 16 != 2 * 8
# eigenvalues 2 and 8
assert 2 / 8 == 0.25 and round(abs(1 - 0.1 * 2), 9) == 0.8 and round(abs(1 - 0.1 * 8), 9) == 0.2
assert 2 / (2 + 8) == 0.2 and round(1 - 0.2 * 2, 9) == 0.6 and round(1 - 0.2 * 8, 9) == -0.6 and (4 - 1) / (4 + 1) == 0.6
assert math.ceil(math.log(0.01) / math.log(0.8)) == 21 and math.ceil(math.log(0.01) / math.log(0.6)) == 10
# saddle example: x^2 - y^2 + y^4/4 has minima at y = +-sqrt(2) with value -1
assert math.isclose(-2 + 4 / 4, -1) and math.isclose(-2 * math.sqrt(2) + math.sqrt(2) ** 3, 0, abs_tol=1e-12)
# simultaneous update on x^2 + xy + y^2 from (1, 1), learning rate 0.1
_x = 1 - 0.1 * (2 * 1 + 1)
assert round(_x, 9) == 0.7 and round(1 - 0.1 * (1 + 2 * 1), 9) == 0.7 and round(1 - 0.1 * (_x + 2 * 1), 9) == 0.73
# practice and quiz
assert 5 - 0.1 * 4 == 4.6 and round(3 - 0.1 * 6, 9) == 2.4 and 2 / 10 == 0.2 and 50 / 2 == 25 and round(1 - 0.1 * 3, 9) == 0.7
assert 1 - 0.25 * 2 * (1 - 5) == 3 and (9 - 1) / (9 + 1) == 0.8 and round(1 - 0.1 * 8, 9) == 0.2
assert round((6 + 0.4 - 4) ** 2, 2) == 5.76 and round((6 - 0.4 - 4) ** 2, 2) == 2.56

TRACE_CODE = """w, lr = 0, 0.25
w = w - lr * 2 * (w - 3)
w = w - lr * 2 * (w - 3)
w = w - lr * 2 * (w - 3)
slope = 2 * (w - 3)"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": dict(ns)})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[2]["vars"]["w"] == 2.25 and TRACE[3]["vars"]["w"] == 2.625 and TRACE[4]["vars"]["slope"] == -0.75
for step, note in zip(TRACE, [
        "Start without sugar. The learning rate is 0.25.",
        "The slope is −6: complaints fall as sugar rises, so move right by 0.25 · 6 = 1.5.",
        "Now the slope is only −3, so the step is half as long.",
        "Half as long again. The steps shrink on their own, because the slope does.",
        "The slope is close to 0: we're nearly at the bottom."]):
    step["note"] = note

CODE_2D = """def grad(x, y):
    return 2 * x, 8 * y                      # f(x, y) = x^2 + 4 y^2

x, y, lr = 4.0, 2.0, 0.1
for step in range(101):
    gx, gy = grad(x, y)
    size = (gx * gx + gy * gy) ** 0.5
    if step in (0, 1, 2, 5, 10, 20) or size < 1e-3:
        print(f'step {step:>2}:  x = {x:.4f}  y = {y:.4f}  f = {x * x + 4 * y * y:.5f}  |grad| = {size:.4f}')
    if size < 1e-3:
        print('gradient is almost zero: stop')
        break
    x, y = x - lr * gx, y - lr * gy          # update both at the same time"""

CODE_FIT = """temps = [10, 15, 20, 25, 30]
cups = [80, 70, 60, 55, 35]                 # the five days from A5.6
n = len(temps)

def train(xs, lr, steps):
    w = b = 0.0
    for _ in range(steps):
        errors = [w * x + b - y for x, y in zip(xs, cups)]
        dw = 2 / n * sum(e * x for e, x in zip(errors, xs))
        db = 2 / n * sum(errors)
        w, b = w - lr * dw, b - lr * db
    return sum((w * x + b - y) ** 2 for x, y in zip(xs, cups)) / n

mean = sum(temps) / n
sd = (sum((t - mean) ** 2 for t in temps) / n) ** 0.5
scaled = [(t - mean) / sd for t in temps]

print('steps   loss with raw degrees   loss with standardised degrees')
for steps in [1, 10, 100, 1000]:
    print(f'{steps:>5}   {train(temps, 0.002, steps):>21.1f}   {train(scaled, 0.2, steps):>30.1f}')"""

OUT_2D, OUT_FIT = run(CODE_2D), run(CODE_FIT)
print(OUT_2D, OUT_FIT, sep="\n")
assert "x = 3.2000  y = 0.4000  f = 10.88000" in OUT_2D and "stop" in OUT_2D
_last = OUT_FIT.split("\n")
assert (1150 - 525**2 / 250) / 5 == 9.5 and float(_last[3].split()[2]) == 9.5 and float(_last[4].split()[1]) > 50

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import math
import numpy as np

# Complaints as a function of (sugar, milk), up to a constant: f(x) = 1/2 x^T A x - b^T x
A = np.array([[4.0, 1.0], [1.0, 3.0]])
b = np.array([9.0, 5.0])


def gradient_descent(grad, x0, lr, tol=1e-6, max_iter=10000):
    # TODO: repeat x = x - lr * grad(x).
    # Stop when the length of the gradient is below tol, or after max_iter steps.
    # Return an array with ALL points of the path, the start included. Don't change x0.
    pass


def make_quadratic(A, b):
    # TODO: return two functions of x (A is symmetric):
    # f(x) = 1/2 x^T A x - b^T x   and its gradient   A x - b
    pass


def shrink_factor(A, lr):
    # TODO: the largest |1 - lr * eigenvalue| of A. Below 1 means that every error shrinks.
    pass


def best_learning_rate(A):
    # TODO: 2 / (smallest + largest eigenvalue)
    pass


def steps_needed(A, lr, target):
    # TODO: the smallest n with shrink_factor ** n <= target.
    # If the factor is 1 or more, return math.inf.
    pass


pair = make_quadratic(A, b)
if pair:
    f, grad = pair
    path = gradient_descent(grad, [0, 0], 0.1)
    if path is not None:
        print("steps:", len(path) - 1, " minimum near", path[-1], " f =", f(path[-1]))
    print("best learning rate:", best_learning_rate(A))
'''
M1_TESTS = """import numpy as np
_g = lambda x: np.array([2 * x[0], 8 * x[1]])
_p = gradient_descent(_g, [4, 2], 0.1, max_iter=1)
assert _p is not None, 'gradient_descent returns nothing yet'
assert np.shape(_p) == (2, 2) and np.allclose(_p[0], [4, 2]), 'the path starts with x0'
assert np.allclose(_p[1], [3.2, 0.4]), 'x - lr * gradient. Are you walking uphill, or stuck with integers?'
_p = gradient_descent(_g, [4, 2], 0.1)
assert np.linalg.norm(_g(_p[-1])) < 1e-6, 'keep going until the gradient is shorter than tol'
assert np.linalg.norm(_g(_p[-2])) >= 1e-6, 'stop as soon as the gradient is shorter than tol'
assert np.allclose(_p[2], [2.56, 0.08]), 'every row of the path must be its own copy'
_s = np.array([4.0, 2.0])
gradient_descent(_g, _s, 0.1)
assert np.array_equal(_s, [4, 2]), 'do not change the starting point in place'
assert len(gradient_descent(_g, [0, 0], 0.1)) == 1, 'already at the bottom: no steps'
assert len(gradient_descent(lambda x: np.ones(2), [0, 0], 0.1, max_iter=7)) == 8, 'max_iter limits the number of steps'"""
M2_TESTS = """import numpy as np
_A, _b = np.array([[4.0, 1.0], [1.0, 3.0]]), np.array([9.0, 5.0])
_r = make_quadratic(_A, _b)
assert _r is not None, 'make_quadratic returns nothing yet: return (f, grad)'
_f, _g = _r
assert abs(_f(np.array([1.0, 2.0])) - (-9.0)) < 1e-12, 'f = 1/2 x^T A x - b^T x: did you forget the 1/2?'
assert np.allclose(_g(np.array([1.0, 2.0])), [-3, 2]), 'the gradient is A x - b'
_end = gradient_descent(_g, [0, 0], 0.1)[-1]
assert np.allclose(_end, np.linalg.solve(_A, _b), atol=1e-5), 'the minimum is where A x = b'
_s = shrink_factor(np.diag([2.0, 8.0]), 0.1)
assert _s is not None, 'shrink_factor returns nothing yet'
assert abs(_s - 0.8) < 1e-12, 'the slowest direction decides: take the largest value'
assert abs(shrink_factor(np.diag([2.0, 8.0]), 0.3) - 1.4) < 1e-12, 'use absolute values: 1 - 0.3 * 8 = -1.4 means growing jumps'"""
M3_TESTS = """import math
import numpy as np
_D = np.diag([2.0, 8.0])
_l = best_learning_rate(_D)
assert _l is not None, 'best_learning_rate returns nothing yet'
assert abs(_l - 0.2) < 1e-12
assert all(shrink_factor(_D, _l) <= shrink_factor(_D, x) + 1e-12 for x in np.linspace(0.01, 0.4, 40)), 'no other learning rate should shrink the error faster'
_n = steps_needed(_D, 0.1, 0.01)
assert _n is not None, 'steps_needed returns nothing yet'
assert _n == 21, 'log(0.01) / log(0.8) = 20.6, so 21 steps'
assert steps_needed(_D, 0.2, 0.01) == 10
assert steps_needed(_D, 0.25, 0.01) == math.inf and steps_needed(_D, 0.3, 0.01) == math.inf, 'a factor of 1 or more never gets there'
assert steps_needed(3 * np.eye(2), best_learning_rate(3 * np.eye(2)), 0.01) == 1, 'on a round bowl the best learning rate needs a single step'
_p = gradient_descent(lambda x: _D @ x, [1, 0], 0.1, max_iter=21)
assert np.linalg.norm(_p[21]) <= 0.01 < np.linalg.norm(_p[20]), 'theory and practice should agree'"""
_ns = {}
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "01-gradient-descent.apply.py"), encoding="utf-8").read(), _ns)
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "op-gradient-descent",
    "slug": "01-gradient-descent",
    "title": "Gradient Descent",
    "glossary": [
        {"term": "objective function", "definition": "The function you want to make as small (or as large) as possible. In ML it's usually called the loss."},
        {"term": "gradient descent", "definition": "Repeat $\\mathbf{x} \\leftarrow \\mathbf{x} - \\alpha\\nabla f(\\mathbf{x})$: take small steps in the direction in which $f$ falls fastest."},
        {"term": "learning rate", "definition": "The number $\\alpha > 0$ that scales each step of gradient descent. Also called the step size."},
        {"term": "stationary point", "definition": "A point where the gradient is $\\mathbf{0}$: a minimum, a maximum or a saddle point. Gradient descent stops there."},
        {"term": "local minimum", "definition": "A point that is lower than everything in its neighbourhood, but not necessarily the lowest of all."},
        {"term": "global minimum", "definition": "A point with the smallest value of the whole function."},
        {"term": "saddle point", "definition": "A stationary point where the function rises in some directions and falls in others."},
        {"term": "condition number", "definition": "For a bowl: the largest eigenvalue of the Hessian divided by the smallest, $\\kappa = \\lambda_{max}/\\lambda_{min}$. A large value means a long narrow valley and slow progress."},
        {"term": "stopping criterion", "definition": "The rule that ends the loop, for example a very short gradient or a maximum number of steps."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "The Perfect Cup, Blindfolded",
                 "content": "How much sugar makes the fewest customers complain? Meena can't see the whole curve of \"sugar against complaints\". All she can do is try an amount, then change it a tiny bit and notice whether complaints go up or down.\n\nThat's enough. If a bit more sugar means fewer complaints, add some. If the change makes a big difference, take a big step; if it hardly matters, take a small one. Repeat until nothing improves.\n\nThis is like walking down a foggy hill: you can't see the valley, but you can feel the slope under your feet. The method is called **gradient descent**. It trains everything from a straight line through five points to language models with billions of parameters."},
                {"id": "u-problem", "type": "callout",
                 "data": {"variant": "definition", "label": "The problem and the idea",
                          "body": "We want the $\\mathbf{x}$ that makes an **[[objective function]]** $f(\\mathbf{x})$ as small as possible. In ML, $\\mathbf{x}$ holds the model's parameters and $f$ is the loss.\n\nSetting the gradient to $\\mathbf{0}$ and solving works for simple functions (A4). For most models there's no formula. **[[gradient descent]]** needs only the gradient at the current point:\n\n$$\\mathbf{x}_{k+1} = \\mathbf{x}_k - \\alpha\\,\\nabla f(\\mathbf{x}_k).$$\n\nThe gradient points uphill, so the **minus sign** takes you downhill. The **[[learning rate]]** $\\alpha > 0$ sets how far you go."}},
                {"id": "u-we", "type": "worked-example", "title": "Four steps towards the right amount of sugar",
                 "data": [
                     {"label": "Function", "content": "Complaints for $w$ spoons: $f(w) = (w - 3)^2 + 1$, with slope $f'(w) = 2(w - 3)$. Start at $w = 0$ with $\\alpha = 0.25$."},
                     {"label": "Step 1", "content": "Slope $-6$. New $w = 0 - 0.25 \\times (-6) = 1.5$. Complaints fall from 10 to $3.25$."},
                     {"label": "Step 2", "content": "Slope $-3$. New $w = 1.5 + 0.75 = 2.25$. Complaints: $1.56$."},
                     {"label": "Steps 3 and 4", "content": "$w = 2.625$, then $2.8125$."},
                     {"label": "Pattern", "content": "The distance to 3 is $3, 1.5, 0.75, 0.375, \\dots$: it halves at every step."}],
                 "meta": {"insight": "The learning rate stayed the same, but the steps got shorter by themselves, because the slope gets flatter near the bottom."}},
                {"id": "u-viz-1d", "type": "visualizer", "title": "Follow the slope downhill",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -0.5, "max": 6, "label": "spoons of sugar w"},
                     "y": {"min": 0, "max": 11, "label": "complaints"},
                     "params": [{"name": "k", "min": 0, "max": 12, "step": 1, "value": 0, "label": "steps taken"},
                                {"name": "a", "min": 0.02, "max": 0.48, "step": 0.02, "value": 0.24, "label": "learning rate"}],
                     "functions": [{"expr": "(x - 3)^2 + 1", "label": "complaints", "color": PURPLE},
                                   {"expr": "(3*(1 - 2*a)^k)^2 + 1 - 2*3*(1 - 2*a)^k*(x - (3 - 3*(1 - 2*a)^k))", "label": "slope at the current point", "color": GREY, "dashed": True}],
                     "points": [{"x": "3 - 3*(1 - 2*a)^k", "y": "(3*(1 - 2*a)^k)^2 + 1", "label": "current w", "color": ORANGE}],
                     "instructions": "Increase the steps one at a time. The dashed line is all that the method knows: the slope where it stands. Watch the line get flatter and the steps get shorter. Then set the learning rate to $0.04$ and count how many more steps you need."}}},
                {"id": "u-why", "type": "callout",
                 "data": {"variant": "theorem", "label": "Why the negative gradient?",
                          "body": "Among all directions of the same length, $-\\nabla f(\\mathbf{x})$ is the one in which $f$ falls fastest. And if the step is small enough, $f$ really goes down:\n\n$$f\\big(\\mathbf{x} - \\alpha\\nabla f(\\mathbf{x})\\big) \\approx f(\\mathbf{x}) - \\alpha\\,\\lVert\\nabla f(\\mathbf{x})\\rVert^2.$$\n\nThe last term is a positive number times a square, so the value drops, unless the gradient is $\\mathbf{0}$.",
                          "proof": "First-order Taylor (A4.2, A4.8): $f(\\mathbf{x} + \\mathbf{d}) \\approx f(\\mathbf{x}) + \\nabla f(\\mathbf{x})^\\top\\mathbf{d}$. By Cauchy–Schwarz (A2.2), for a fixed length of $\\mathbf{d}$ the dot product is smallest when $\\mathbf{d}$ points opposite to the gradient. Put in $\\mathbf{d} = -\\alpha\\nabla f(\\mathbf{x})$ to get the formula."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: one step in two dimensions",
                 "data": {"steps": [
                     {"content": "Sugar and milk together: $f(x, y) = x^2 + 4y^2$ (measured from the ideal cup). Start at $(4, 2)$ with $\\alpha = 0.1$. The gradient is $(2x, 8y)$."},
                     {"blank": True, "prompt": "First component of the gradient at $(4, 2)$: $\\;?$", "format": "numeric", "answer": "8"},
                     {"blank": True, "prompt": "Second component: $\\;?$", "format": "numeric", "answer": "16"},
                     {"blank": True, "prompt": "New $x = 4 - 0.1 \\times 8 = \\;?$", "format": "numeric", "answer": "3.2", "tolerance": 0.001},
                     {"blank": True, "prompt": "New $y = \\;?$", "format": "numeric", "answer": "0.4", "tolerance": 0.001}],
                     "explanation": "The value falls from $f(4, 2) = 32$ to $f(3.2, 0.4) = 10.88$ in a single step. The steep direction $y$ made most of the progress."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "At $(4, 2)$ on the bowl $f(x, y) = x^2 + 4y^2$, does the negative gradient point straight at the minimum $(0, 0)$?",
                 "data": {"options": ["Yes, it always points to the minimum", "No, it points down the steepest slope, which is a different direction here", "Yes, if the learning rate is small enough"],
                          "answer": "No, it points down the steepest slope, which is a different direction here.",
                          "explanation": "The negative gradient is $(-8, -16)$: mostly along $y$. The way to the minimum is $(-4, -2)$: mostly along $x$. They agree only on a perfectly round bowl, or if you stand on one of its axes."}},
                {"id": "u-viz-2d", "type": "visualizer", "title": "The path on a stretched bowl",
                 "data": {"lens": "optimizer-race", "visualizerData": {
                     "expr": "x^2 + 4*y^2", "range": {"x": [-5, 5], "y": [-3, 3]}, "start": [4, 2],
                     "optimizers": [{"type": "gd", "lr": 0.1, "label": "Gradient descent"}], "steps": 40, "editable": ["lr"],
                     "instructions": "The rings are lines of equal height. Press play: the path starts at a right angle to the ring, drops quickly into the valley, then creeps along its floor. Try a learning rate of about $0.02$ for a slow, smooth path, and about $0.23$ for a zigzag."}}},
                {"id": "u-conv", "type": "callout",
                 "data": {"variant": "theorem", "label": "On a bowl you can predict everything",
                          "body": "Take a bowl $f(\\mathbf{x}) = \\frac12\\mathbf{x}^\\top A\\mathbf{x} - \\mathbf{b}^\\top\\mathbf{x}$, where $A$ (its Hessian) has positive eigenvalues $\\lambda_{min} \\le \\dots \\le \\lambda_{max}$. In the direction of each eigenvector, every step multiplies the remaining error by\n\n$$1 - \\alpha\\lambda.$$\n\nSo gradient descent converges from **any** starting point exactly when all these factors lie between $-1$ and $1$:\n\n$$0 < \\alpha < \\frac{2}{\\lambda_{max}}.$$\n\nFor $x^2 + 4y^2$ the eigenvalues are 2 and 8, so $\\alpha$ must be below $0.25$. With $\\alpha = 0.1$ the factors are $0.8$ and $0.2$: fast along $y$, slow along $x$.",
                          "proof": "The minimum $\\mathbf{x}^*$ satisfies $A\\mathbf{x}^* = \\mathbf{b}$, so $\\nabla f(\\mathbf{x}) = A\\mathbf{x} - \\mathbf{b} = A(\\mathbf{x} - \\mathbf{x}^*)$. The error $\\mathbf{e}_k = \\mathbf{x}_k - \\mathbf{x}^*$ therefore follows $\\mathbf{e}_{k+1} = (I - \\alpha A)\\,\\mathbf{e}_k$. Along an eigenvector of $A$ (A3.2) this is just multiplication by $1 - \\alpha\\lambda$."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "The Hessian of a bowl has eigenvalues 1 and 8. Below which learning rate does gradient descent converge from every starting point?",
                          "format": "numeric", "answer": "0.25", "tolerance": 0.001,
                          "explanation": "$2/\\lambda_{max} = 2/8 = 0.25$. The steepest direction sets the limit."}},
                {"id": "u-cond", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Long narrow valleys are slow",
                          "body": "The steepest direction limits the learning rate, and then the flattest direction has to live with it. The best compromise is $\\alpha = \\frac{2}{\\lambda_{min} + \\lambda_{max}}$, and every step then shrinks the error by the factor\n\n$$\\frac{\\kappa - 1}{\\kappa + 1}, \\qquad \\kappa = \\frac{\\lambda_{max}}{\\lambda_{min}}.$$\n\n$\\kappa$ is the **[[condition number]]**. For $x^2 + 4y^2$: $\\kappa = 4$ and the factor is $0.6$, so 10 steps bring the error below 1%. With $\\kappa = 1000$ the factor is $0.998$, and you need more than 2,000 steps.\n\n**In practice:** if one feature runs from 0 to 1 and another from 0 to 10,000, the loss is such a valley. Standardise the features (A5.5) and the bowl becomes rounder."}},
                {"id": "u-stop", "type": "callout",
                 "data": {"variant": "key-idea", "label": "When do you stop?",
                          "body": "Gradient descent gets close to the minimum, but it rarely lands exactly on it. You need a **[[stopping criterion]]**:\n\n- the gradient is very short, $\\lVert\\nabla f(\\mathbf{x})\\rVert < 10^{-6}$;\n- the loss has hardly changed over the last steps;\n- **always** a maximum number of steps, as a safety net.\n\nWhen training models there's another one: stop when the loss on *validation* data no longer improves, even if the training loss still falls (*early stopping*, C2.4)."}},
                {"id": "u-counter", "type": "counterexample", "title": "A flat spot isn't always the bottom",
                 "meta": {"misconception": "If the gradient is 0, you've found the minimum.",
                          "correction": "It only means that the ground is flat here: a **stationary point**. It can be the lowest point of all, a dip that is only locally lowest, or a saddle, where the ground falls away in some direction. Gradient descent can't tell the difference: the slope is all it feels."}},
                {"id": "u-viz-saddle", "type": "visualizer", "title": "Slowing down at a saddle point",
                 "data": {"lens": "optimizer-race", "visualizerData": {
                     "expr": "x^2 - y^2 + 0.25*y^4", "range": {"x": [-2.5, 2.5], "y": [-2.5, 2.5]}, "start": [2, 0.01],
                     "optimizers": [{"type": "gd", "lr": 0.1, "label": "Gradient descent"}], "steps": 60, "editable": ["lr"],
                     "instructions": "The path heads for the centre, a saddle, and almost stops: the loss curve goes flat, as if training had finished. But the start was a tiny bit off the ridge, and after some steps the path slides away into the real valley. A flat loss curve doesn't always mean that you're done."}}},
                {"id": "u-pitfall-sim", "type": "pitfall",
                 "meta": {"misconception": "Update $x$ first, then use the new $x$ to compute the step for $y$.",
                          "correction": "Gradient descent computes the **whole** gradient at the old point and then moves all coordinates together. For $f = x^2 + xy + y^2$ at $(1, 1)$ with $\\alpha = 0.1$, both become $0.7$. If you update $x$ first, $y$ becomes $0.73$. That's a different method (coordinate descent), and it's a common bug when each parameter has its own line of code."}},
                {"id": "u-pitfall-local", "type": "pitfall",
                 "meta": {"misconception": "Gradient descent always finds the global minimum.",
                          "correction": "Only for bowl-like (*convex*) functions, such as the loss of linear regression (A6.5). With several valleys, you end up in one that depends on where you start. For large neural networks this turns out to be less of a problem than people once feared: many of the valleys are about equally good."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "A guarantee without a bowl",
                 "content": "**The descent lemma.** Suppose the curvature of $f$ is nowhere larger than $L$ (all eigenvalues of the Hessian lie between $-L$ and $L$). Then every step satisfies\n\n$$f(\\mathbf{x}_{k+1}) \\le f(\\mathbf{x}_k) - \\alpha\\left(1 - \\frac{\\alpha L}{2}\\right)\\lVert\\nabla f(\\mathbf{x}_k)\\rVert^2.$$\n\nFor $0 < \\alpha < 2/L$ the bracket is positive, so the value falls at **every** step, whatever the shape of $f$. If $f$ is also bounded below, the gradients must go to $\\mathbf{0}$. This is the same limit $2/\\lambda_{max}$ as for the bowl.\n\n**Finding a step automatically.** *Backtracking line search* starts with a large $\\alpha$ and halves it until the value drops by a reasonable amount. It works well when evaluating $f$ is cheap. For neural networks it isn't, and there people use fixed schedules (C2.3).",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**Training = gradient descent on the loss.** The parameters are the position, backpropagation (A4.7) delivers the gradient, and the optimiser takes the step. Everything from B2.2 to Part E uses this loop.\n\n**Why not solve for the minimum directly?** Linear regression has an exact formula, but it needs work that grows with the cube of the number of features. With a million features that's hopeless, while a gradient step costs only one pass over the data.\n\n**It improves step by step.** You can stop at any time and still have a usable model, and you can continue later, or start from someone else's parameters. Fine-tuning a pretrained model is just that: gradient descent with a very good starting point.\n\n**What the plain version lacks.** On huge data sets, even one full gradient is expensive (A6.3 uses small batches). In long valleys it's slow (A6.2 adds momentum). Adam (C2.2) builds on both ideas."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "Gradient descent repeats: compute the gradient, take a step against it.",
                     "The negative gradient is the direction of fastest decrease. It usually doesn't point straight at the minimum.",
                     "Steps get shorter near the bottom on their own, because the gradient does.",
                     "On a bowl, each step multiplies the error along an eigenvector by $1 - \\alpha\\lambda$. It converges for $0 < \\alpha < 2/\\lambda_{max}$.",
                     "A large condition number means a narrow valley and slow progress. Standardise your features.",
                     "Stop at a short gradient, and always limit the number of steps.",
                     "Gradient $\\mathbf{0}$ can also mean a local minimum or a saddle point."],
                     "formulas": ["\\mathbf{x}_{k+1} = \\mathbf{x}_k - \\alpha\\,\\nabla f(\\mathbf{x}_k)",
                                  "0 < \\alpha < \\frac{2}{\\lambda_{max}}",
                                  "\\alpha_{best} = \\frac{2}{\\lambda_{min} + \\lambda_{max}}",
                                  "\\text{factor} = \\frac{\\kappa - 1}{\\kappa + 1}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Three steps by hand",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 2, "variable": "w", "answer": "2.25"},
                                      {"atStep": 3, "variable": "w", "answer": "2.625"}]}},
                {"id": "r-code-2d", "type": "runnable-code", "title": "Gradient descent in two dimensions",
                 "data": {"code": CODE_2D, "editable": True, "packages": [], "expectedOutput": OUT_2D}},
                {"id": "r-code-fit", "type": "runnable-code", "title": "Fit a line, with and without scaling",
                 "data": {"code": CODE_FIT, "editable": True, "packages": [], "expectedOutput": OUT_FIT}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["Minimise $f(w) = (w - 4)^2$, starting at $w = 6$ with $\\alpha = 0.1$.",
                                    "The slope is $f'(6) = 2(6 - 4) = 4$.",
                                    "The new point is $w = 6 + 0.1 \\times 4 = 6.4$.",
                                    "The loss went up from 4 to $5.76$, so the learning rate must be too large."],
                          "errorLine": 2,
                          "explanation": "The step must go **against** the slope: $w = 6 - 0.4 = 5.6$, and the loss falls to $2.56$. If the loss rises from the very first step, check the sign before you blame the learning rate."}},
                {"id": "r-matching", "type": "matching", "title": "Match the symptom to its cause",
                 "data": {"left": ["The loss rises at every step, even with a tiny $\\alpha$", "The path zigzags across a valley", "The loss falls, but extremely slowly from the start", "The loss is flat for a while, then falls again", "Two runs end at different losses"],
                          "right": ["Wrong sign in the update", "$\\alpha$ close to the limit $2/\\lambda_{max}$", "$\\alpha$ far too small", "Passing a saddle point", "Several valleys, different starting points"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "The loss curve is your best tool for finding out what's wrong."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Update rule", "back": "$\\mathbf{x} \\leftarrow \\mathbf{x} - \\alpha\\nabla f(\\mathbf{x})$."},
                     {"front": "Why do the steps get shorter?", "back": "The gradient shrinks near a stationary point."},
                     {"front": "Limit for $\\alpha$ on a bowl", "back": "$2/\\lambda_{max}$."},
                     {"front": "Error factor along an eigenvector", "back": "$1 - \\alpha\\lambda$."},
                     {"front": "Condition number", "back": "$\\lambda_{max}/\\lambda_{min}$. Large means slow."},
                     {"front": "Three kinds of stationary points", "back": "Minimum, maximum, saddle point."},
                     {"front": "How do you make the bowl rounder?", "back": "Standardise the features."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain to Meena's nephew how you can find the bottom of a valley in thick fog, and what could go wrong.",
                          "minChars": 80,
                          "modelAnswer": "Feel which way the ground slopes down most steeply and take a step that way, longer if it's steep and shorter if it's nearly flat. Then feel again and repeat until the ground is flat. If your steps are too long you jump across the valley, and if they're too short you never arrive. And a flat spot could be a small hollow or a mountain pass instead of the lowest point.",
                          "rubric": ["Step in the direction of steepest descent, repeatedly", "The step length depends on the slope and the learning rate", "Names a risk: steps too long or too short, a local minimum or a saddle"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "$f(w) = (w - 3)^2 + 1$ with $\\alpha = 0.5$, starting anywhere. What happens in the first step, and why?",
                 "solution": "The factor is $1 - \\alpha f'' = 1 - 0.5 \\times 2 = 0$: you land exactly on 3. For a one-dimensional parabola, $\\alpha = 1/f''$ is perfect. In several dimensions the eigenvalues differ, so no single $\\alpha$ is perfect for all directions."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "You start exactly on the ridge of $f(x, y) = x^2 - y^2$, at $(1, 0)$. Where does gradient descent go?",
                 "solution": "The gradient is $(2x, -2y) = (2, 0)$, so $y$ stays 0 forever and the path ends in the saddle $(0, 0)$. The smallest disturbance in $y$ would grow and carry it away. In practice, rounding errors and noisy gradients (A6.3) provide that disturbance."},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "Every step multiplies the error by $0.9$. About how many steps do you need to make it 1,000 times smaller?",
                 "solution": "$0.9^n = 0.001$ gives $n = \\frac{\\ln 0.001}{\\ln 0.9} \\approx 65.6$, so 66 steps. Each further factor of 1,000 costs another 66: that's called *linear convergence*."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "You're at $w = 5$, the slope is $f'(5) = 4$ and $\\alpha = 0.1$. What is the next $w$?",
                     "answer": "4.6", "tolerance": 0.001, "hint": "Subtract $\\alpha$ times the slope."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "$f(x) = x^2$, $x = 3$, $\\alpha = 0.1$. What is $x$ after one step?",
                     "answer": "2.4", "tolerance": 0.001, "hint": "$f'(3) = 6$."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "The largest eigenvalue of the Hessian of a bowl is 10. Below which learning rate does gradient descent converge?",
                     "answer": "0.2", "tolerance": 0.001, "hint": "$2/\\lambda_{max}$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "The Hessian has eigenvalues 2 and 50. What is the condition number?",
                     "answer": "25", "hint": "Largest divided by smallest."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "$\\alpha = 0.1$ and $\\lambda = 3$. By which factor does the error along this eigenvector shrink in each step?",
                     "answer": "0.7", "tolerance": 0.001, "hint": "$1 - \\alpha\\lambda$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `descend(slope, w, lr, steps)` for a function of one variable. `slope(w)` returns the derivative. Return the final `w`.",
                     "initialCode": "def descend(slope, w, lr, steps):\n    # TODO: repeat the update rule `steps` times\n    pass\n\nprint(descend(lambda w: 2 * (w - 3), 0, 0.25, 4))",
                     "solution": "def descend(slope, w, lr, steps):\n    for _ in range(steps):\n        w = w - lr * slope(w)\n    return w\n\nprint(descend(lambda w: 2 * (w - 3), 0, 0.25, 4))",
                     "expected": "2.8125",
                     "tests": "_s = lambda w: 2 * (w - 3)\nassert descend(_s, 0, 0.25, 1) == 1.5, 'go against the slope: w - lr * slope(w)'\nassert descend(_s, 0, 0.25, 4) == 2.8125, 'compute the slope again at every new point'\nassert descend(_s, 5, 0.1, 0) == 5\nassert abs(descend(_s, -10, 0.1, 200) - 3) < 1e-9",
                     "hints": ["A `for` loop with one line inside is enough."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "A wrong gradient formula is the most common bug. Write `numeric_gradient(f, x, h)`, which estimates each partial derivative of `f` at the list `x` with the central difference $\\frac{f(x_i + h) - f(x_i - h)}{2h}$. You can then compare it with your own formula.",
                     "initialCode": "def numeric_gradient(f, x, h=1e-5):\n    # TODO: change one coordinate at a time, keep the others fixed\n    pass\n\nprint(numeric_gradient(lambda v: v[0]**2 + 4 * v[1]**2, [4, 2]))",
                     "solution": "def numeric_gradient(f, x, h=1e-5):\n    out = []\n    for i in range(len(x)):\n        up, down = list(x), list(x)\n        up[i] += h\n        down[i] -= h\n        out.append((f(up) - f(down)) / (2 * h))\n    return out\n\nprint([round(g, 4) for g in numeric_gradient(lambda v: v[0]**2 + 4 * v[1]**2, [4, 2])])",
                     "expected": "[8.0, 16.0]",
                     "tests": "_g = numeric_gradient(lambda v: v[0]**2 + 4 * v[1]**2, [4, 2])\nassert len(_g) == 2 and abs(_g[0] - 8) < 1e-4 and abs(_g[1] - 16) < 1e-4, 'divide by 2h'\n_g = numeric_gradient(lambda v: v[0] * v[1] * v[2], [1, 2, 3])\nassert all(abs(a - b) < 1e-4 for a, b in zip(_g, [6, 3, 2])), 'reset the other coordinates before you change the next one'\n_x = [1, 2]\nnumeric_gradient(lambda v: v[0] + v[1], _x)\nassert _x == [1, 2], 'do not change the input list'",
                     "hints": ["`list(x)` makes a copy.", "Make two copies for each coordinate: one with $+h$ and one with $-h$."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "The learning rate is fixed. Why do the steps still get shorter near a minimum?",
                     "options": ["The computer rounds the numbers", "The learning rate shrinks automatically", "The gradient gets shorter near a stationary point, and the step is proportional to it", "They don't"], "correctAnswer": 2,
                     "explanation": "Step = $\\alpha\\nabla f$, and $\\nabla f \\to \\mathbf{0}$ at the minimum."},
                    {"id": "pcon-2", "question": "Why does standardising the features usually speed up training?",
                     "options": ["It makes the curvature similar in all directions, so that one learning rate suits them all", "It makes the data set smaller", "It removes the noise from the labels", "It makes the loss 0"], "correctAnswer": 0,
                     "explanation": "The condition number falls, and the narrow valley becomes a rounder bowl."},
                    {"id": "pcon-3", "question": "Gradient descent stops at a point where the gradient is $\\mathbf{0}$. What do you know for certain?",
                     "options": ["It's the global minimum", "It's a stationary point: a minimum, a maximum or a saddle", "The learning rate was optimal", "The loss is 0"], "correctAnswer": 1,
                     "explanation": "To learn more, look at the Hessian (A4.8), or use what you know about the function, such as convexity."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? Select all.",
             "options": ["The negative gradient is the direction of fastest decrease", "The negative gradient always points at the minimum", "On a bowl, gradient descent converges for $0 < \\alpha < 2/\\lambda_{max}$", "A gradient of $\\mathbf{0}$ guarantees a minimum", "A large condition number makes gradient descent slow"],
             "correctAnswer": [0, 2, 4],
             "explanation": "On a stretched bowl the steepest direction isn't the way to the minimum, and saddles have gradient $\\mathbf{0}$ too."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "$f(w) = (w - 5)^2$, $w = 1$ and $\\alpha = 0.25$. What is $w$ after one step?",
             "correctAnswer": "3", "tolerance": 0.001,
             "explanation": "$f'(1) = 2(1 - 5) = -8$, so $w = 1 + 0.25 \\times 8 = 3$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "With a small enough learning rate, gradient descent always finds the global minimum of any differentiable function.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: it can end in a local minimum or a saddle point, depending on the start. On convex functions it does find the global minimum, if there is one."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "The Hessian of a bowl has eigenvalues 1 and 9. With the best learning rate, by which factor does the error shrink per step?",
             "correctAnswer": "0.8", "tolerance": 0.001,
             "explanation": "$\\kappa = 9$, so $\\frac{9 - 1}{9 + 1} = 0.8$, with $\\alpha = \\frac{2}{10} = 0.2$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "On a contour plot, the first step of gradient descent leaves the starting point…",
             "options": ["along the contour line", "straight towards the minimum", "in a random direction", "at a right angle to the contour line"], "correctAnswer": 3,
             "explanation": "The gradient is perpendicular to the line of equal height (A4.4)."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "$f(x, y) = x^2 + 4y^2$ at the point $(1, 1)$ with $\\alpha = 0.1$. What is the new $y$?",
             "correctAnswer": "0.2", "tolerance": 0.001,
             "explanation": "$\\frac{\\partial f}{\\partial y} = 8y = 8$, so $y = 1 - 0.8 = 0.2$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "The gradient formulas `dfx` and `dfy` are correct, but this code doesn't follow the path of gradient descent. What's wrong?",
             "code": "for _ in range(steps):\n    x = x - lr * dfx(x, y)\n    y = y - lr * dfy(x, y)",
             "options": ["The signs should be `+`", "`y` is updated with the **new** `x`; compute both derivatives first, then update", "`lr` must be different for x and y", "The loop needs `break`"], "correctAnswer": 1,
             "explanation": "Compute `gx, gy = dfx(x, y), dfy(x, y)` first, or update both on one line."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "The training loss falls quickly, stays flat for 2,000 steps, and then suddenly falls again. What is the best explanation?",
             "options": ["The loss function has a bug", "The model had found the global minimum and then lost it", "The path crossed a plateau or passed near a saddle point, where the gradient is very small", "The learning rate was negative for a while"], "correctAnswer": 2,
             "explanation": "Small gradients mean small steps. That's also why \"the loss looks flat\" is a risky reason to stop early."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps of one run of gradient descent.",
             "items": ["Move against the gradient, scaled by the learning rate", "Compute the gradient at the current point", "Choose a starting point and a learning rate", "Check whether the gradient is short enough to stop"],
             "correctAnswer": [2, 1, 3, 0],
             "explanation": "Start, gradient, check, move, and then back to the gradient."},
            {"id": "q10", "type": "interview", "dimension": "Practical",
             "question": "An interviewer asks: *\"Your linear model trains very slowly with gradient descent. One feature is age, another is yearly income. What's going on, and what would you do?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["The features have very different scales, so the loss is a long narrow valley (large condition number)",
                               "The steep direction limits the learning rate, and the flat direction then moves very slowly",
                               "Standardise the features (with statistics from the training set only); momentum or an adaptive method such as Adam also helps"],
             "explanation": "The shape of the loss, its effect on the learning rate, and the fix."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Gradient descent on a bowl, with a forecast.** Meena's complaints depend on sugar and milk through a quadratic bowl. Write the algorithm, and then predict how it will behave *before* you run it.\n\n1. `gradient_descent`: the full loop with a stopping criterion and a step limit. Keep the whole path, so that you can inspect it.\n2. `make_quadratic` and `shrink_factor`: the bowl $\\frac12\\mathbf{x}^\\top A\\mathbf{x} - \\mathbf{b}^\\top\\mathbf{x}$, its gradient $A\\mathbf{x} - \\mathbf{b}$, and the factor by which the error shrinks per step.\n3. `best_learning_rate` and `steps_needed`: use the eigenvalues to choose $\\alpha$ and to forecast the number of steps. The last test compares your forecast with a real run.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "The loop", "description": "Update, record the path, stop at the right moment.", "tests": M1_TESTS},
                {"id": "m2", "title": "The bowl", "description": "A quadratic function, its gradient and its shrink factor.", "tests": M2_TESTS},
                {"id": "m3", "title": "Forecast the run", "description": "The best learning rate and the number of steps.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
assert round(math.log(0.001) / math.log(0.9), 1) == 65.6                                      # r-p3
assert round(999 / 1001, 3) == 0.998 and math.log(0.01) / math.log(999 / 1001) > 2000        # condition number 1000
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], _q["id"]

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
