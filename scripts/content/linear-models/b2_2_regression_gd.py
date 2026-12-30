"""
Generates B2.2 "Regression with Gradient Descent" (topics as in Geron Ch. 4, written in our own words).

Run from the repo root:
    python3 scripts/content/linear-models/b2_2_regression_gd.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "linear-models", "chapters", "02-regression-with-gradient-descent.json")


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def near(a, b, tol=1e-9):
    return math.isclose(a, b, rel_tol=tol, abs_tol=tol)


def eig2(a, b, d):
    m, r = (a + d) / 2, math.sqrt(((a - d) / 2) ** 2 + b * b)
    return m + r, m - r


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
P = [(1, 3), (3, 7)]                                   # y = 2x + 1
grad = lambda w, b, pts: (2 * sum((w * x + b - y) * x for x, y in pts) / len(pts), 2 * sum(w * x + b - y for x, y in pts) / len(pts))
mse = lambda w, b, pts: sum((w * x + b - y) ** 2 for x, y in pts) / len(pts)
assert grad(0, 0, P) == (-24, -10) and mse(0, 0, P) == 29
assert 0.0625 * 24 == 1.5 and 0.0625 * 10 == 0.625 and round(mse(1.5, 0.625, P), 2) == 2.14 and mse(2, 1, P) == 0
assert grad(0, 0, [(0, 2), (2, 4)]) == (-8, -6) and near(0.1 * 8, 0.8)
# the two races: Hessians of the raw and of the centred problem
hi, lo = eig2(2 * 5, 2 * 2, 2 * 1)
assert round(hi, 1) == 11.7 and round(lo, 2) == 0.34 and round(hi / lo) == 34 and round(2 / hi, 2) == 0.17
# temperature with mean 25 and standard deviation 5
hi, lo = eig2(2 * 650, 2 * 25, 2)
assert round(hi / lo, -3) == 17000
assert -10 / 5 == -2 and 40 - (-10) * 25 / 5 == 90
assert (2 * 1 + 4 * 3) / 2 * 2 == 14
assert 2 * (3 - 1) / 2 == 2 and near(5 + 0.1 * 20, 7) and (35 - 25) / 5 == 2 and 10_000 // 100 * 5 == 500 and 50 / 2 == 25
assert 6 / 3 == 2 and 30 - 4 * 10 / 2 == 10 and 2 * (1 - 3 + 5) / 3 == 2
assert 10_000**2 * 8 / 1e6 == 800 and 1e6 * 100**2 == 1e10 and 1e4 ** 3 == 1e12

TRACE_CODE = """w, b, lr = 0, 0, 0.0625
error1 = w * 1 + b - 3
error2 = w * 3 + b - 7
dw = 2 * (error1 * 1 + error2 * 3) / 2
db = 2 * (error1 + error2) / 2
w = w - lr * dw
b = b - lr * db"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": dict(ns)})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[3]["vars"]["dw"] == -24.0 and TRACE[5]["vars"]["w"] == 1.5 and TRACE[6]["vars"]["b"] == 0.625
for step, note in zip(TRACE, [
        "We start with a flat line at 0.",
        "First point (1, 3): the prediction 0 is 3 too low.",
        "Second point (3, 7): 7 too low.",
        "The slope with respect to w: each error is weighted with its x. The point further out pulls harder.",
        "The slope with respect to b: twice the mean error.",
        "w moves towards the correct value 2.",
        "b moves towards 1. Both used the same errors, computed before the step."]):
    step["note"] = note

CODE_SCALE = """import random
random.seed(0)
temps = [random.gauss(25, 5) for _ in range(100)]
cups = [90 - 2 * t + random.gauss(0, 4) for t in temps]
n = len(temps)

def descend(x, lr, steps):
    w = b = 0.0
    for _ in range(steps):
        errors = [w * a + b - c for a, c in zip(x, cups)]
        dw = 2 * sum(e * a for e, a in zip(errors, x)) / n
        db = 2 * sum(errors) / n
        w, b = w - lr * dw, b - lr * db
    return w, b

mean = sum(temps) / n
std = (sum((t - mean) ** 2 for t in temps) / n) ** 0.5
scaled = [(t - mean) / std for t in temps]

print('steps    raw temperature: slope, intercept    scaled, converted back')
for steps in [1, 10, 100, 1000]:
    w, b = descend(temps, 0.0014, steps)               # a larger rate explodes!
    ws, bs = descend(scaled, 0.3, steps)
    print(f'{steps:>5}   {w:>22.2f}, {b:>9.2f}    {ws / std:>8.2f}, {bs - ws * mean / std:>6.2f}')"""

CODE_ONLINE = """import random
random.seed(2)

w = b = 0.0                             # model for scaled temperature: cups = w * z + b
late_online, late_fixed = [], []
seen = []
for day in range(600):
    z = random.gauss(0, 1)
    slope, level = (-10, 40) if day < 300 else (-4, 60)    # a new office building opens on day 300
    cups = slope * z + level + random.gauss(0, 3)

    if day >= 500:                      # compare on the last 100 days, always BEFORE learning
        late_online.append((w * z + b - cups) ** 2)
        mz, mc = sum(a for a, _ in seen) / day, sum(c for _, c in seen) / day
        s = sum((a - mz) * (c - mc) for a, c in seen) / sum((a - mz) ** 2 for a, _ in seen)
        late_fixed.append((mc + s * (z - mz) - cups) ** 2)

    error = w * z + b - cups            # one small step per day
    w, b = w - 0.05 * 2 * error * z, b - 0.05 * 2 * error
    seen.append((z, cups))

print(f'online model on day 600: cups = {w:.1f} * z + {b:.1f}')
print(f'error of the online model on the last 100 days:        {sum(late_online) / 100:6.1f}')
print(f'error of least squares on ALL days so far:             {sum(late_fixed) / 100:6.1f}')"""

OUT_SCALE, OUT_ONLINE = run(CODE_SCALE), run(CODE_ONLINE)
print(OUT_SCALE, OUT_ONLINE, sep="\n")
_o = [float(r.split()[-1]) for r in OUT_ONLINE.split("\n")[1:]]
assert _o[1] > 4 * _o[0]

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np

# X: 2D array (examples x features), w: array of weights, b: the intercept (a number)


def loss(w, b, X, y):
    # TODO: the mean squared error, as a float
    pass


def gradient(w, b, X, y):
    # TODO: return (dw, db). With error = prediction - y:
    #   dw = 2/n * X^T error,   db = 2 * mean(error)
    pass


def numeric_gradient(w, b, X, y, h=1e-5):
    # TODO: the same two results, but only from values of loss: (loss(+h) - loss(-h)) / (2h)
    # Change one weight at a time.
    pass


def standardize(X):
    # TODO: return (Z, mean, std) with Z = (X - mean) / std, column by column.
    # If a column is constant, use 1 as its std.
    pass


def to_original(w, b, mean, std):
    # TODO: weights and intercept were learned on standardized features. Convert them for the original ones:
    #   w_j / std_j   and   b - sum of w_j * mean_j / std_j
    pass


def fit_gd(X, y, lr, tol=1e-8, max_steps=100000):
    # TODO: standardize, start at 0, and take steps until the length of the whole gradient
    # (dw and db together) is below tol. Return (w, b, number of steps) for the ORIGINAL features.
    pass


def online_update(w, b, x, y, lr):
    # TODO: one gradient step from a single example (x is a 1D array). Return the new (w, b).
    pass


rng = np.random.default_rng(0)
n = 300
X = np.column_stack([rng.normal(25, 5, n), rng.normal(1200, 300, n), rng.integers(0, 2, n)])   # degrees, passers-by, weekend
y = 90 - 2 * X[:, 0] + 0.03 * X[:, 1] + 8 * X[:, 2] + rng.normal(0, 4, n)
A = np.column_stack([np.ones(n), X])
closed = np.linalg.solve(A.T @ A, A.T @ y)
print("normal equations: ", np.round(closed, 4))
result = fit_gd(X, y, 0.2)
if result:
    print("gradient descent: ", np.round([result[1], *result[0]], 4), "after", result[2], "steps")
'''
M1_TESTS = """import numpy as np
_X, _y = np.array([[1.0], [3.0]]), np.array([3.0, 7.0])
_z = np.zeros(1)
assert loss(_z, 0.0, _X, _y) is not None, 'loss returns nothing yet'
assert abs(loss(_z, 0.0, _X, _y) - 29) < 1e-9
_g = gradient(_z, 0.0, _X, _y)
assert _g is not None, 'gradient returns nothing yet'
assert np.allclose(_g[0], [-24]) and abs(_g[1] + 10) < 1e-9, 'error = prediction - y, and average over the examples'
_r = np.random.default_rng(0)
_X, _y, _w = _r.normal(size=(20, 3)), _r.normal(size=20), _r.normal(size=3)
_n = numeric_gradient(_w, 0.7, _X, _y)
assert _n is not None, 'numeric_gradient returns nothing yet'
_g = gradient(_w, 0.7, _X, _y)
assert np.shape(_g[0]) == (3,) and np.allclose(_g[0], _n[0], atol=1e-6) and abs(_g[1] - _n[1]) < 1e-6, 'formula and numeric check must agree'
_h = numeric_gradient(_w, 0.7, _X, _y, h=0.5)
assert np.allclose(_h[0], _g[0], atol=1e-6), 'the loss is quadratic, so even h = 0.5 must be exact: divide by 2h'"""
M2_TESTS = """import numpy as np
_X = np.array([[10.0, 1.0, 7.0], [20.0, 3.0, 7.0], [30.0, 5.0, 7.0]])
_s = standardize(_X)
assert _s is not None, 'standardize returns nothing yet'
_Z, _m, _d = _s
assert np.allclose(_m, [20, 3, 7]) and np.allclose(_Z[:, :2].std(axis=0), 1) and np.allclose(_Z.mean(axis=0), 0)
assert np.all(np.isfinite(_Z)) and np.allclose(_Z[:, 2], 0) and _d[2] == 1, 'a constant column has std 0: use 1 instead'
_o = to_original(np.array([-10.0]), 40.0, np.array([25.0]), np.array([5.0]))
assert _o is not None, 'to_original returns nothing yet'
assert np.allclose(_o[0], [-2]) and abs(_o[1] - 90) < 1e-9
_r = np.random.default_rng(1)
_X = _r.normal(size=(9, 3)) * np.array([1, 50, 0.1]) + np.array([3, -200, 1])
_Z, _m, _d = standardize(_X)
_w = np.array([1.0, -2.0, 0.5])
_a, _b = to_original(_w, 4.0, _m, _d)
assert np.allclose(_X @ _a + _b, _Z @ _w + 4.0), 'both versions must give the same predictions'"""
M3_TESTS = """import numpy as np
_r = np.random.default_rng(2)
_X = np.column_stack([_r.normal(25, 5, 80), _r.normal(1200, 300, 80)])
_y = 90 - 2 * _X[:, 0] + 0.03 * _X[:, 1] + _r.normal(0, 4, 80)
_A = np.column_stack([np.ones(80), _X])
_c = np.linalg.lstsq(_A, _y, rcond=None)[0]
_f = fit_gd(_X, _y, 0.2)
assert _f is not None, 'fit_gd returns nothing yet'
assert np.allclose(_f[0], _c[1:], atol=1e-6) and abs(_f[1] - _c[0]) < 1e-4, 'gradient descent must match the normal equations, for the original features'
assert 5 < _f[2] < 300, 'with standardized features, it should need far fewer than 300 steps. Stop when the gradient is short'
_q = fit_gd(_X, _y, 0.2, max_steps=3)
assert _q[2] == 3, 'stop after max_steps at the latest'
_Z = (_X - _X.mean(axis=0)) / _X.std(axis=0)
assert np.allclose(_Z @ (_q[0] * _X.std(axis=0)) + _y.mean() * (1 - 0.6 ** 3), _X @ _q[0] + _q[1]), 'take exactly max_steps steps from w = 0 and b = 0'
_u = online_update(np.array([1.0, 2.0]), 0.5, np.array([3.0, -1.0]), 5.5, 0.1)
assert _u is not None, 'online_update returns nothing yet'
assert np.allclose(_u[0], [3.4, 1.2]) and abs(_u[1] - 1.3) < 1e-9, 'the prediction is 1.5, so the error is -4'"""
_ns = {}
_sol = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "02-regression-with-gradient-descent.apply.py"), encoding="utf-8").read()
exec(_sol, _ns)
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)
print(run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("rng = np.random"):]))

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "lm-gd-regression",
    "slug": "02-regression-with-gradient-descent",
    "title": "Regression with Gradient Descent",
    "glossary": [
        {"term": "closed form", "definition": "A formula that gives the exact solution directly, such as the normal equations."},
        {"term": "iterative method", "definition": "A method that improves an approximate solution step by step, such as gradient descent."},
        {"term": "standardization", "definition": "Subtracting the mean and dividing by the standard deviation, so that a feature has mean 0 and spread 1."},
        {"term": "gradient check", "definition": "Comparing the gradient from your formula with one computed from small differences of the loss."},
        {"term": "online learning", "definition": "Updating the model with every new example, without storing the old ones."},
        {"term": "early stopping", "definition": "Ending the training when the validation error no longer improves."},
        {"term": "convergence", "definition": "The steps get smaller and smaller, and the weights approach their final values."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "The Notebook That Never Ends",
                 "content": "Meena's idea has spread. By now, 5,000 tea stalls send their daily notes to her niece: temperature, passers-by, prices, holidays, and hundreds of other columns. New lines arrive every minute.\n\nThe normal equations from B2.1 want to see *all* the data at once and solve one large system. The niece's laptop groans. And as soon as it has finished, the result is already out of date.\n\n\"Do you remember the walk in the fog?\" asks Meena. \"You don't need the whole map. Take the lines that you have, look which way is downhill, and take a small step.\"\n\nIn A6 you learned gradient descent. Here it meets linear regression. That's the ideal training ground, because we know the exact answer and can check every step. Everything you learn here works in the same way for neural networks, where no formula exists any more."},
                {"id": "u-why", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Why not simply use the formula?",
                          "body": "The normal equations are a **[[closed form]]**: compute once, and it's done. Gradient descent is an **[[iterative method]]**: many small improvements. With $N$ examples and $d$ features:\n\n- **Formula:** about $N d^2 + d^3$ operations. For $d = 100$, that's no problem. For $d = 10{,}000$, $X^TX$ alone needs 800 megabytes, and $d^3$ is a trillion.\n- **Gradient descent:** about $N d$ per step, or $B d$ with mini-batches of $B$ examples.\n\nThree reasons for the second way: **many features**, **data that doesn't fit into memory** or keeps arriving, and **models without a formula**. That's nearly all of them."}},
                {"id": "u-grad", "type": "callout",
                 "data": {"variant": "theorem", "label": "The gradient of the mean squared error",
                          "body": "With the errors $e_i = \\hat y_i - y_i$ (prediction minus truth):\n\n$$\\frac{\\partial L}{\\partial w_j} = \\frac2N \\sum_i e_i\\,x_{ij}, \\qquad \\frac{\\partial L}{\\partial b} = \\frac2N \\sum_i e_i.$$\n\nFor all weights at once: $\\nabla_{\\mathbf{w}} L = \\frac2N X^T\\mathbf{e}$.\n\nRead it like this: **error times input, averaged.** If the predictions are too high whenever $x_j$ is large, the sum is positive, and $w_j$ goes down.",
                          "proof": "$L = \\frac1N\\sum_i e_i^2$ with $e_i = \\sum_j w_jx_{ij} + b - y_i$. By the chain rule, the derivative of $e_i^2$ is $2e_i$ times the derivative of $e_i$. With respect to $w_j$ that's $x_{ij}$, and with respect to $b$ it's 1."}},
                {"id": "u-we", "type": "worked-example", "title": "One step by hand",
                 "data": [
                     {"label": "Setting", "content": "The points are $(1, 3)$ and $(3, 7)$. The perfect line is $y = 2x + 1$. We start at $w = 0$, $b = 0$, with the learning rate $0.0625$."},
                     {"label": "Errors", "content": "Both predictions are 0, so $e_1 = -3$ and $e_2 = -7$. The loss is $\\frac{9 + 49}{2} = 29$."},
                     {"label": "Gradient", "content": "For $w$: $\\frac22(-3 \\cdot 1 - 7 \\cdot 3) = -24$. For $b$: $\\frac22(-3 - 7) = -10$."},
                     {"label": "Step", "content": "$w = 0 + 0.0625 \\cdot 24 = 1.5$ and $b = 0 + 0.0625 \\cdot 10 = 0.625$. The loss falls to about $2.14$."}],
                 "meta": {"insight": "One step removed 93% of the loss. The remaining steps are for the fine details."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: compute the gradient",
                 "data": {"steps": [
                     {"content": "The points are $(0, 2)$ and $(2, 4)$. We start at $w = 0$, $b = 0$, so the errors are $-2$ and $-4$."},
                     {"blank": True, "prompt": "$\\frac{\\partial L}{\\partial b}$ = twice the mean error $= \\;?$", "format": "numeric", "answer": "-6"},
                     {"blank": True, "prompt": "$\\frac{\\partial L}{\\partial w}$ = twice the mean of error times $x$ $= \\;?$", "format": "numeric", "answer": "-8"},
                     {"blank": True, "prompt": "With the learning rate $0.1$, the new $w$ is $\\;?$", "format": "numeric", "answer": "0.8", "tolerance": 0.001}],
                     "explanation": "The first point has $x = 0$, so it says nothing about $w$. It only influences $b$."}},
                {"id": "u-viz-raw", "type": "visualizer", "title": "The loss for the two points, as a map",
                 "data": {"lens": "optimizer-race", "visualizerData": {
                     "expr": "((x + y - 3)^2 + (3*x + y - 7)^2)/2", "range": {"x": [-1, 4], "y": [-1.5, 4]}, "start": [0, 0],
                     "optimizers": [{"type": "gd", "lr": 0.0625, "label": "Gradient descent"}, {"type": "momentum", "lr": 0.0625, "beta": 0.7, "label": "With momentum"}],
                     "steps": 120, "editable": ["lr"],
                     "instructions": "To the right is the weight $w$, and upwards the intercept $b$. The goal is $(2, 1)$. Press play. The first step nearly crosses the valley. Then the path creeps along the floor, because this valley is long and slanted ($\\kappa \\approx 34$). A slightly wrong $w$ can be made up for by a slightly wrong $b$, so the loss hardly shows the difference."}}},
                {"id": "u-scale", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Why the valley is slanted, and how to straighten it",
                          "body": "The temperature lies around 25, and never near 0. If you change $w$, *all* the predictions move up or down, and $b$ has to compensate. So the two parameters get in each other's way. For temperatures with mean 25 and standard deviation 5, the condition number is about **17,000**. Gradient descent would need tens of thousands of steps for just two parameters.\n\nThe cure is **[[standardization]]**:\n\n$$z = \\frac{x - \\mu}{\\sigma}.$$\n\n- Subtracting the mean uncouples $w$ and $b$.\n- Dividing by the standard deviation gives all features the same scale.\n\nWith one standardized feature, the valley becomes a perfectly round bowl."}},
                {"id": "u-viz-scaled", "type": "visualizer", "title": "The same two points, after centring x",
                 "data": {"lens": "optimizer-race", "visualizerData": {
                     "expr": "((-x + y - 3)^2 + (x + y - 7)^2)/2", "range": {"x": [-3, 5], "y": [-1, 7]}, "start": [0, 0],
                     "optimizers": [{"type": "gd", "lr": 0.1, "label": "Small rate"}, {"type": "gd", "lr": 0.4, "label": "Large rate"}],
                     "steps": 40, "editable": ["lr"],
                     "instructions": "The $x$ values 1 and 3 have become $-1$ and $1$. Now the contours are circles, and both paths go straight to the goal $w = 2$, $b = 5$. The slope is the same as before. Only the intercept has a new meaning: it's the prediction for the *average* $x$. With the rate $0.5$, a single step is enough."}}},
                {"id": "u-back", "type": "callout",
                 "data": {"variant": "theorem", "label": "Back to the original units",
                          "body": "You've trained on $z$ and got the weights $w'_j$ and the intercept $b'$. For the original features, you need\n\n$$w_j = \\frac{w'_j}{\\sigma_j}, \\qquad b = b' - \\sum_j \\frac{w'_j\\,\\mu_j}{\\sigma_j}.$$\n\nExample: $w' = -10$, $b' = 40$, $\\mu = 25$ and $\\sigma = 5$. So $w = -2$ and $b = 40 + 50 = 90$: Meena's well-known line $90 - 2\\,T$.\n\nBoth ways of reading are useful. $b' = 40$ is the sales on an average day, and $w' = -10$ is the effect of a *typical* change in temperature. After scaling, you can compare the weights of different features with each other.",
                          "proof": "$w'\\frac{x - \\mu}{\\sigma} + b' = \\frac{w'}{\\sigma}x + \\big(b' - \\frac{w'\\mu}{\\sigma}\\big)$. Compare the factors."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "Two people fit the same linear regression by gradient descent. One starts with all weights at 0, and the other at random values between −100 and 100. Both train until convergence. Do they get the same model?",
                 "data": {"options": ["No, the start decides the result", "Yes, up to tiny rounding differences", "Only if they use the same learning rate", "Only with mini-batches"],
                          "answer": "Yes, up to tiny rounding differences.",
                          "explanation": "The squared error of a linear model is convex (A6.5). There's a single bowl, so every start leads to the same bottom, unless features repeat each other. For neural networks, this isn't true any more."}},
                {"id": "u-table", "type": "comparison", "title": "Three ways to the same line",
                 "data": {"headers": ["", "Normal equations", "Full-batch descent", "Mini-batch SGD"],
                          "items": [["Data per step", "all, once", "all", "$B$ examples"],
                                    ["Learning rate", "none", "yes", "yes, falling over time"],
                                    ["Scaling needed?", "no", "yes", "yes"],
                                    ["Many features", "slow", "good", "good"],
                                    ["Very many examples", "one pass, fine", "slow steps", "very good"],
                                    ["Result", "exact", "as exact as you like", "close, with some noise"]]}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "Two examples have $x = 1$ and $x = 3$. Their errors (prediction minus truth) are 2 and 4. What is $\\frac{\\partial L}{\\partial w}$?",
                          "format": "numeric", "answer": "14", "tolerance": 0.001,
                          "explanation": "$\\frac22(2 \\cdot 1 + 4 \\cdot 3) = 14$. Positive, so $w$ must go down."}},
                {"id": "u-check", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Trust, but verify: the gradient check",
                          "body": "A wrong sign or a forgotten factor in the gradient doesn't produce an error message, only a bad model. So test your formula once with small numbers, using nothing but the loss:\n\n$$\\frac{\\partial L}{\\partial w_j} \\approx \\frac{L(w_j + h) - L(w_j - h)}{2h}.$$\n\nThis is the **[[gradient check]]**. With $h = 10^{-5}$, both values should agree in at least five digits. It's far too slow for training, because every weight needs two evaluations of the loss, but perfect as a test. Here you even have a second check: the result must match the normal equations (B2.1)."}},
                {"id": "u-curve", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Read the loss curve",
                          "body": "Always plot the loss while training:\n\n- **It rises or becomes `nan`:** the learning rate is too large, or a feature isn't scaled.\n- **It falls extremely slowly:** the rate is too small, or the features have very different scales.\n- **It falls and becomes flat:** [[convergence]]. For regression, compare the final value with the noise that you expect, and not with 0.\n- **The training loss falls, and the validation loss rises:** overfitting. Stop here ([[early stopping]])."}},
                {"id": "u-viz-loss", "type": "visualizer", "title": "When to stop: many features, few examples",
                 "data": {"lens": "loss", "visualizerData": {
                     "labels": [0, 10, 20, 40, 80, 160, 320, 640, 1280], "trainLoss": [30, 14, 8.5, 5.2, 3.6, 2.6, 1.9, 1.4, 1.1], "valLoss": [31, 15.5, 10.2, 7.3, 6.2, 5.9, 6.3, 7.1, 8.0],
                     "xAxisLabel": "steps"}}},
                {"id": "u-counter", "type": "counterexample", "title": "Stopping early can be better than arriving",
                 "meta": {"misconception": "The exact solution of the normal equations is always better than an unfinished gradient descent.",
                          "correction": "It's better on the *training* data. With many features and few examples, though, the exact solution fits the noise as well. If gradient descent starts at 0, it learns the strong patterns first, and the doubtful details later. Whoever stops at the right moment (in the picture, around step 160) keeps the weights small. That has nearly the same effect as ridge regression (B2.4)."}},
                {"id": "u-pitfall-test", "type": "pitfall",
                 "meta": {"misconception": "I standardize the training data and the test data separately, each with its own mean.",
                          "correction": "Then the same temperature of 30 degrees gets different values in training and in the test, and the weights no longer fit. Learn $\\mu$ and $\\sigma$ from the training data, **save them together with the model**, and use exactly these for every new example (B1.2). A model without its scaling values is worthless."}},
                {"id": "u-pitfall-mean", "type": "pitfall",
                 "meta": {"misconception": "Whether I use the sum or the mean of the squared errors doesn't matter, because the minimum is the same.",
                          "correction": "The minimum is the same, but the gradient isn't. With the sum over 10,000 examples, it's 10,000 times as long, and a learning rate that worked before explodes. With the mean, a good learning rate hardly depends on the number of examples. Use the mean, and also check what your library does."}},
                {"id": "u-online", "type": "callout",
                 "data": {"variant": "definition", "label": "Learning day by day",
                          "body": "With **[[online learning]]**, every new example gives one small step, and then you can forget it:\n\n$$e = \\hat y - y, \\qquad \\mathbf{w} \\leftarrow \\mathbf{w} - 2\\alpha\\,e\\,\\mathbf{x}, \\qquad b \\leftarrow b - 2\\alpha\\,e.$$\n\nHere, a **constant** learning rate is even an advantage: the model slowly forgets the old days. If the world changes (a new office building opens next door), it adapts. Least squares on all the data would keep averaging over the past.\n\nThe price is a bit of jitter, and one more choice: a large rate forgets quickly, and a small one is calmer."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "What gradient descent learns first",
                 "content": "Suppose the features are standardized, and we start at $\\mathbf{w} = \\mathbf{0}$. Look at the matrix $H = \\frac2N X^TX$ and its eigenvectors. In the direction of an eigenvector with the eigenvalue $\\lambda$, after $k$ steps the weight has reached the share\n\n$$1 - (1 - \\alpha\\lambda)^k$$\n\nof its final value. Directions with a large $\\lambda$, in which the features vary strongly, are learned after a few steps. Directions with a small $\\lambda$ take very long. In these directions, the data says little, so the exact solution is mostly noise there.\n\nRidge regression, on the other hand, multiplies each direction by $\\frac{\\lambda}{\\lambda + \\lambda_{ridge}}$ (in matching units). Both factors do the same thing: keep the strong directions, and hold back the weak ones. That's why **the number of steps acts like a regularization parameter**.\n\n**More features than examples.** Then infinitely many weights give a training error of 0. Which one does gradient descent choose? Starting at $\\mathbf{0}$, it converges to the solution with the *smallest length*. The gradient $X^T\\mathbf{e}$ always lies in the span of the rows of $X$, and so the path never leaves it. This hidden preference of the training method is called **implicit regularization**. It's one of the ideas used to explain why huge networks generalize.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**The same loop everywhere.** Prediction, error, gradient, step. For a language model, the prediction becomes more complicated, and the gradient comes from backpropagation (A4.7). The loop stays the same (C3.4).\n\n**Scaling is preparation number one.** It matters for everything that uses gradients or distances: linear models, neural networks, nearest neighbours, support vector machines. Decision trees don't need it, because they only compare values of one feature at a time (B3.5).\n\n**Inside the network.** Batch norm and layer norm do for the inner layers what standardization does for the inputs (C2.5).\n\n**Advertising systems.** The click models of large companies are often linear models with millions of features, updated online around the clock.\n\n**In scikit-learn.** `LinearRegression` solves the problem exactly, and `SGDRegressor` trains with mini-steps and has `partial_fit` for online learning. For the second, `StandardScaler` in front is a must."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "The gradient of the MSE is \"error times input, averaged\".",
                     "The loss of linear regression is convex: every start leads to the same solution.",
                     "The formula is great for few features. Gradient descent wins with many features, huge data and data streams.",
                     "Standardize the features. Without it, the valley is long and slanted, and training crawls.",
                     "Convert the weights back, or save the scaling values with the model.",
                     "Check your gradient once with small differences.",
                     "Early stopping keeps the weights small and can prevent overfitting."],
                     "formulas": ["\\nabla_{\\mathbf{w}} L = \\frac2N X^T(\\hat{\\mathbf{y}} - \\mathbf{y})",
                                  "\\frac{\\partial L}{\\partial b} = \\frac2N \\sum_i (\\hat y_i - y_i)",
                                  "z = \\frac{x - \\mu}{\\sigma}",
                                  "w = \\frac{w'}{\\sigma}, \\quad b = b' - \\frac{w'\\mu}{\\sigma}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "The first step, line by line",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 3, "variable": "dw", "answer": "-24.0"},
                                      {"atStep": 5, "variable": "w", "answer": "1.5"}]}},
                {"id": "r-code-scale", "type": "runnable-code", "title": "Raw against scaled temperature",
                 "data": {"code": CODE_SCALE, "editable": True, "packages": [], "expectedOutput": OUT_SCALE}},
                {"id": "r-code-online", "type": "runnable-code", "title": "When the world changes",
                 "data": {"code": CODE_ONLINE, "editable": True, "packages": [], "expectedOutput": OUT_ONLINE}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["We train on $z = \\frac{x - 25}{5}$ and get $\\hat y = -10z + 40$.",
                                    "The slope for the original temperature is $\\frac{-10}{5} = -2$.",
                                    "The intercept stays 40, so the model is $\\hat y = -2x + 40$.",
                                    "At 25 degrees, we expect $-50 + 40 = -10$ cups."],
                          "errorLine": 2,
                          "explanation": "The intercept has to be converted as well: $40 - \\frac{(-10) \\cdot 25}{5} = 90$. A quick check would have shown the mistake: at $x = 25$ we have $z = 0$, so the prediction must be 40."}},
                {"id": "r-matching", "type": "matching", "title": "Match the symptom to the cause",
                 "data": {"left": ["The loss becomes `nan` after 5 steps", "After 10,000 steps, the loss is still falling slowly", "Validation loss rises while training loss falls", "Excellent in training, nonsense in real use", "The loss jitters around a constant value"],
                          "right": ["The learning rate is too large", "The features aren't scaled", "Overfitting: stop earlier", "New data wasn't scaled with the training values", "Mini-batch noise: lower the rate"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "The loss curve and one look at the scaling explain most problems."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "The gradient of the MSE in words", "back": "Twice the average of error times input."},
                     {"front": "Closed form or gradient descent for 50 features?", "back": "The closed form: exact, fast, no learning rate."},
                     {"front": "What does subtracting the mean do?", "back": "It uncouples the slope and the intercept."},
                     {"front": "After standardization, what does the intercept mean?", "back": "The prediction for an example with average features."},
                     {"front": "How do you test a gradient formula?", "back": "Compare it with $\\frac{L(w + h) - L(w - h)}{2h}$."},
                     {"front": "Why a constant learning rate in online learning?", "back": "So that the model can forget the past and adapt."},
                     {"front": "Why does early stopping help?", "back": "The weights stay small, and doubtful details aren't learned."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain why gradient descent is so much faster after subtracting the average temperature.",
                          "minChars": 80,
                          "modelAnswer": "All temperatures are around 25, so changing the slope a little lifts or lowers every prediction, and the intercept has to be corrected each time. The two always have to move together, along a narrow slanted valley. After subtracting the average, cold days are negative and warm days positive. Then the slope only tilts the line around its middle, and the intercept only moves it up and down. Each can find its best value without disturbing the other.",
                          "rubric": ["Without centring, slope and intercept depend on each other", "Leads to a long, narrow valley", "After centring, they can be learned independently"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "help",
                 "instruction": "You have 2 million rows and 30 features. The data fits into memory. Which method do you use for a linear regression, and why?",
                 "solution": "The closed form. $X^TX$ is only a 30 × 30 matrix, and it can be added up in a single pass over the data. That's about $2 \\cdot 10^6 \\cdot 900 \\approx 2 \\cdot 10^9$ operations, which takes a second or so. There's no learning rate to tune, and the result is exact. The number of *features* decides, not the number of rows."},
                {"id": "r-p2", "iconName": "calculator",
                 "instruction": "A model on standardized features says $\\hat y = 12z_1 - 3z_2 + 50$, with $\\mu_1 = 100$, $\\sigma_1 = 20$, $\\mu_2 = 5$ and $\\sigma_2 = 1$. Convert it. Which feature has the stronger effect?",
                 "solution": "$w_1 = \\frac{12}{20} = 0.6$ and $w_2 = \\frac{-3}{1} = -3$. $b = 50 - \\frac{12 \\cdot 100}{20} + \\frac{3 \\cdot 5}{1} = 50 - 60 + 15 = 5$. In the original units, the second weight looks larger. The standardized weights show that a typical change of the *first* feature has four times the effect."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "Your gradient check gives 0.0834 for a weight, and your formula gives 0.0417. What do you suspect? And what if it were 0.0834 and −0.0834?",
                 "solution": "In the first case, exactly a factor of 2 is missing: probably the 2 from the derivative of the square, or the loss is defined with $\\frac{1}{2N}$ in one place and $\\frac1N$ in the other. In the second case, the sign is wrong, usually because the error was computed as truth minus prediction. Gradient descent would then walk uphill."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "The errors (prediction minus truth) of two examples are 3 and −1. What is $\\frac{\\partial L}{\\partial b}$?",
                     "answer": "2", "tolerance": 0.001, "hint": "Twice the mean error."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "$w = 5$, the gradient is $-20$, and the learning rate is $0.1$. What is the new $w$?",
                     "answer": "7", "tolerance": 0.001, "hint": "$w - \\alpha\\,\\frac{\\partial L}{\\partial w}$."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "A feature has the mean 25 and the standard deviation 5. What is the standardized value of 35?",
                     "answer": "2", "tolerance": 0.001, "hint": "$\\frac{35 - 25}{5}$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "10,000 examples, mini-batches of 100, 5 epochs. How many steps does SGD take?",
                     "answer": "500", "tolerance": 0.001, "hint": "100 steps per epoch."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "The Hessian of a regression loss has the eigenvalues 50 and 2. What is the condition number?",
                     "answer": "25", "tolerance": 0.001, "hint": "Largest divided by smallest (A6.1)."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `step(w, b, x, y, lr)`: one gradient descent step for one feature. `x` and `y` are lists. Return the new `(w, b)`, rounded to 4 decimals.",
                     "initialCode": "def step(w, b, x, y, lr):\n    # TODO\n    pass\n\nprint(step(0, 0, [1, 3], [3, 7], 0.0625))",
                     "solution": "def step(w, b, x, y, lr):\n    errors = [w * a + b - c for a, c in zip(x, y)]\n    dw = 2 * sum(e * a for e, a in zip(errors, x)) / len(x)\n    db = 2 * sum(errors) / len(x)\n    return round(w - lr * dw, 4), round(b - lr * db, 4)\n\nprint(step(0, 0, [1, 3], [3, 7], 0.0625))",
                     "expected": "(1.5, 0.625)",
                     "tests": "assert tuple(step(0, 0, [1, 3], [3, 7], 0.0625)) == (1.5, 0.625)\nassert tuple(step(2, 1, [1, 3], [3, 7], 0.5)) == (2, 1), 'at the minimum, nothing changes'\nassert tuple(step(1, 0, [2], [5], 0.1)) == (2.2, 0.6), 'use the old w for both gradients'\nassert tuple(step(0, 0, [0, 2], [2, 4], 0.1)) == (0.8, 0.6)",
                     "hints": ["Compute all errors first, with the old `w` and `b`."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `convert(w, b, mean, std)`: a model with one standardized feature is $\\hat y = w z + b$. Return `(slope, intercept)` for the original feature, rounded to 3 decimals.",
                     "initialCode": "def convert(w, b, mean, std):\n    # TODO\n    pass\n\nprint(convert(-10, 40, 25, 5))",
                     "solution": "def convert(w, b, mean, std):\n    return round(w / std, 3), round(b - w * mean / std, 3)\n\nprint(convert(-10, 40, 25, 5))",
                     "expected": "(-2.0, 90.0)",
                     "tests": "assert tuple(convert(-10, 40, 25, 5)) == (-2, 90)\nassert tuple(convert(4, 30, 10, 2)) == (2, 10)\nassert tuple(convert(3, 7, 0, 1)) == (3, 7), 'already standardized: nothing changes'\nassert tuple(convert(1, 0, 1, 3)) == (0.333, -0.333)",
                     "hints": ["Insert $z = (x - \\mu)/\\sigma$ and multiply out."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "When does gradient descent have a clear advantage over the normal equations?",
                     "options": ["With 5 features and 100 examples", "If the result must be exact", "With 100,000 features", "If there's no learning rate available"], "correctAnswer": 2,
                     "explanation": "$X^TX$ would have ten billion entries."},
                    {"id": "pcon-2", "question": "You standardize the features and solve the *normal equations*. What changes compared with the original features?",
                     "options": ["The predictions stay the same, and only the weights have other units", "The predictions become better", "The model can't be computed any more", "The error doubles"], "correctAnswer": 0,
                     "explanation": "Least squares finds the same projection. Scaling helps gradient descent and matters for regularization, but it doesn't change the exact solution."},
                    {"id": "pcon-3", "question": "What does a gradient of (nearly) $\\mathbf{0}$ mean in linear regression?",
                     "options": ["The learning rate is too small", "The global minimum is (nearly) reached", "The model has zero error", "A saddle point"], "correctAnswer": 1,
                     "explanation": "The loss is convex. The error itself can still be large, because of noise or missing features."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? Select all.",
             "options": ["For linear regression, gradient descent and the normal equations lead to the same solution", "The normal equations need a learning rate", "Standardized features make gradient descent faster", "Test data must be standardized with its own mean", "With online learning, a constant learning rate helps to follow changes"],
             "correctAnswer": [0, 2, 4],
             "explanation": "The formula needs no learning rate, and the scaling values always come from the training data."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "On a standardized feature with $\\sigma = 3$, the learned weight is 6. What is the weight for the original feature?",
             "correctAnswer": "2", "tolerance": 0.001,
             "explanation": "$\\frac63 = 2$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "If linear regression is trained by gradient descent, the result depends on the starting point, even after full convergence (assuming that no features repeat each other).",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: the loss is a single convex bowl with exactly one lowest point."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "The model on a standardized feature is $\\hat y = 4z + 30$, with $\\mu = 10$ and $\\sigma = 2$. What is the intercept for the original feature?",
             "correctAnswer": "10", "tolerance": 0.001,
             "explanation": "$30 - \\frac{4 \\cdot 10}{2} = 10$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "Why do unscaled features slow down gradient descent?",
             "options": ["The computer needs more memory", "The gradient can't be computed", "The loss has several minima then", "The steep directions limit the learning rate, and in the flat ones it's far too small"], "correctAnswer": 3,
             "explanation": "That's the long valley from A6.1: a large condition number."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "The errors (prediction minus truth) of three examples are 1, −3 and 5. What is $\\frac{\\partial L}{\\partial b}$ for the mean squared error?",
             "correctAnswer": "2", "tolerance": 0.001,
             "explanation": "The mean error is 1, and twice that is 2."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "The training loss is excellent, but `predict` gives absurd values for new examples. What's missing?",
             "code": "Z = (X - X.mean(axis=0)) / X.std(axis=0)\nw, b = train(Z, y)\n\ndef predict(x_new):\n    return x_new @ w + b",
             "options": ["`predict` needs a learning rate", "New examples must be scaled with the mean and standard deviation of the training data before using `w` and `b`", "`w` must be trained again for every new example", "`x_new` must be sorted"], "correctAnswer": 1,
             "explanation": "Save the mean and the standard deviation with the model, or convert the weights back to the original units."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "After 100 steps, the loss is 41.7, after 1,000 steps it's 41.2, and it's hardly moving. The normal equations give 12.3. What's the most likely reason?",
             "options": ["41.2 is the best possible value", "The normal equations are wrong", "The features aren't standardized, so the path creeps along a flat valley", "There's too little data"], "correctAnswer": 2,
             "explanation": "A flat loss curve isn't proof of convergence. Comparing it with the exact solution reveals the problem."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps of a regression with gradient descent.",
             "items": ["Repeat: errors, gradient, step", "Learn mean and standard deviation from the training data, and standardize", "Convert the weights back, or save the scaling values", "Start with weights of 0 and choose a learning rate"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Scale, start, iterate, convert."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"Linear regression has a closed-form solution. Why would you ever use gradient descent for it, and what do you have to watch out for?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["With many features, the closed form costs about $Nd^2 + d^3$ operations and $d^2$ memory; gradient steps only need $Nd$, or less with mini-batches",
                               "It also works for data that doesn't fit into memory or keeps arriving, and it carries over to models without a formula",
                               "Watch out for: standardizing the features (with training values), the learning rate, and when to stop"],
             "explanation": "Cost, flexibility, and practical care."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Match the exact solution.** You know from B2.1 what the right answer is. So you can prove that your gradient descent works.\n\n1. `loss`, `gradient` and `numeric_gradient`: write the formula, and check it with small differences.\n2. `standardize` and `to_original`: prepare the features, and convert the weights back.\n3. `fit_gd` and `online_update`: train until the gradient has practically vanished, and learn from a single new example.\n\nThe features are degrees (around 25), passers-by (around 1,200) and weekend (0 or 1). Without scaling, you'd have no chance.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "A gradient you can trust", "description": "Formula and numeric check.", "tests": M1_TESTS},
                {"id": "m2", "title": "There and back", "description": "Standardize, and convert the weights.", "tests": M2_TESTS},
                {"id": "m3", "title": "Match the formula", "description": "Full training, and one online step.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
assert 1 - 2.14 / 29 > 0.92 and round(100 * (1 - 2.14 / 29)) == 93 and 50 - 12 * 100 / 20 + 3 * 5 == 5
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], _q["id"]

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
