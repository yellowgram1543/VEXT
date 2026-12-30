"""
Generates B2.3 "Polynomial Features" (topics as in ISLP Ch. 7 and Geron Ch. 4, written in our own words).

Run from the repo root:
    python3 scripts/content/linear-models/b2_3_polynomial_features.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "linear-models", "chapters", "03-polynomial-features.json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
assert [1 + x + 2 * x * x for x in (-1, 0, 1)] == [2, 1, 4]
peak = lambda T: -30 + 8 * T - 0.2 * T * T
assert all(abs(peak(T) - (50 - 0.2 * (T - 20) ** 2)) < 1e-9 for T in range(0, 40)) and abs(peak(30) - 30) < 1e-9 and abs(peak(10) - 30) < 1e-9 and 8 / 0.4 == 20
assert 5 + 4 * 3 - 9 == 8 and 5 + 4 * 2 - 4 == 9
C = math.comb
assert C(4, 2) == 6 and C(13, 3) == 286 and C(103, 3) == 176_851 and C(6, 2) == 15 and 3 + 6 == 9
assert 40 - 15 == 25 and 40 + 2 == 42 and 40 - 15 + 2 + 13 == 40 and -15 + 13 == -2
assert 35**5 == 52_521_875
# cyclic features: 23:00 and 00:00 are neighbours
pt = lambda h: (math.sin(2 * math.pi * h / 24), math.cos(2 * math.pi * h / 24))
dist = lambda a, b: math.dist(pt(a), pt(b))
assert abs(dist(23, 0) - dist(5, 6)) < 1e-12 and round(dist(0, 12), 6) == 2 and [round(v, 6) for v in pt(6)] == [1, 0]
assert 2 + 3 * 2 - 4 == 4 and 6 / 2 == 3 and 3 * 4 == 12

TRACE_CODE = """x = 3
features = [x**p for p in range(3)]
weights = [5, 4, -1]
parts = [w * f for w, f in zip(weights, features)]
prediction = sum(parts)
best_x = -weights[1] / (2 * weights[2])"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {a: (list(c) if isinstance(c, list) else c) for a, c in ns.items() if a != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[4]["vars"]["prediction"] == 8 and TRACE[5]["vars"]["best_x"] == 2.0
for step, note in zip(TRACE, [
        "One raw number.",
        "Three features made from it: 1, x and x².",
        "The learned weights of the model 5 + 4x − x².",
        "Every feature times its weight: 5, 12 and −9.",
        "A weighted sum, as in every linear model.",
        "The parabola has its top at x = 2."]):
    step["note"] = note

SOLVER = """import math, random
random.seed(1)

def fit(rows, y):                       # least squares: solve the normal equations
    d = len(rows[0])
    A = [[sum(r[i] * r[j] for r in rows) for j in range(d)] + [sum(r[i] * t for r, t in zip(rows, y))] for i in range(d)]
    for i in range(d):
        p = max(range(i, d), key=lambda r: abs(A[r][i]))
        A[i], A[p] = A[p], A[i]
        for r in range(d):
            if r != i:
                f = A[r][i] / A[i][i]
                A[r] = [a - f * b for a, b in zip(A[r], A[i])]
    return [A[i][d] / A[i][i] for i in range(d)]
"""
CODE_PEAK = SOLVER + """
truth = lambda t: 50 - 0.2 * (t - 20) ** 2           # best at 20 degrees
def days(n):
    t = [random.uniform(5, 35) for _ in range(n)]
    return t, [truth(a) + random.gauss(0, 4) for a in t]

recipes = {
    'line: t':             lambda t: [1, t],
    'parabola: t, t^2':    lambda t: [1, t, t * t],
    'hinge at 20 degrees': lambda t: [1, t, max(0, t - 20)],
}
t_train, y_train = days(60)
t_new, y_new = days(1000)
print('features               training error   new days')
for name, make in recipes.items():
    w = fit([make(t) for t in t_train], y_train)
    err = lambda ts, ys: sum((sum(a * b for a, b in zip(w, make(t))) - y) ** 2 for t, y in zip(ts, ys)) / len(ts)
    print(f'{name:<22} {err(t_train, y_train):>14.1f}   {err(t_new, y_new):>8.1f}')
w = fit([[1, t, t * t] for t in t_train], y_train)
print(f'best temperature according to the parabola: {-w[1] / (2 * w[2]):.1f}')"""

CODE_HOUR = SOLVER + """
# customers per hour, with a quiet night and a busy afternoon
truth = lambda h: 20 + 15 * math.sin(2 * math.pi * (h - 9) / 24)
hours = [random.uniform(0, 24) for _ in range(300)]
people = [truth(h) + random.gauss(0, 3) for h in hours]

circle = lambda h: [1, math.sin(2 * math.pi * h / 24), math.cos(2 * math.pi * h / 24)]
recipes = {'hour as a number': lambda h: [1, h], 'hour on a circle': circle}
for name, make in recipes.items():
    w = fit([make(h) for h in hours], people)
    predict = lambda h: sum(a * b for a, b in zip(w, make(h)))
    error = sum((predict(h) - p) ** 2 for h, p in zip(hours, people)) / len(hours)
    print(f'{name}: error {error:6.1f}   at 23:59: {predict(23.98):5.1f}   at 00:01: {predict(0.02):5.1f}')"""

OUT_PEAK, OUT_HOUR = run(CODE_PEAK), run(CODE_HOUR)
print(OUT_PEAK, OUT_HOUR, sep="\n")
_p = [float(r.split()[-1]) for r in OUT_PEAK.split("\n")[1:4]]
assert _p[0] > 5 * _p[1] and _p[1] < _p[2] < _p[0] and 19 < float(OUT_PEAK.split()[-1]) < 21

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np


def poly_features(x, degree):
    # TODO: columns x, x^2, ..., x^degree (no column of ones). x is a 1D array.
    pass


def quadratic_features(X):
    # TODO: X has d columns. Return the original columns, followed by all products x_i * x_j with i <= j:
    # x_0*x_0, x_0*x_1, ..., x_1*x_1, x_1*x_2, ...
    pass


def cyclic_features(t, period):
    # TODO: two columns: sin(2 pi t / period) and cos(2 pi t / period)
    pass


def hinge_features(x, knots):
    # TODO: the column x, and then one column max(0, x - knot) for each knot
    pass


def fit(make, x, y):
    # TODO: make is a function that turns x into a feature matrix, for example lambda v: poly_features(v, 3).
    # 1. F = make(x). Standardize its columns (constant column: use 1 as std) and add a column of ones.
    # 2. Solve with np.linalg.lstsq(..., rcond=None)[0]
    # 3. Return a function predict(x_new) that prepares new values with the TRAINING mean and std.
    pass


def cv_error(make, x, y, k):
    # TODO: k-fold cross-validation with the mean squared error. Row i belongs to fold i % k.
    # Return the mean of the k errors.
    pass


def best_degree(x, y, degrees, k):
    # TODO: the cv_error of poly_features for each degree. Return (best degree, list of errors).
    pass


rng = np.random.default_rng(4)
temp = rng.uniform(5, 35, 60)
cups = 50 - 0.2 * (temp - 20) ** 2 + rng.normal(0, 4, 60)
choice = best_degree(temp, cups, range(1, 11), 5)
if choice:
    print("CV error by degree:", np.round(choice[1], 1))
    print("best degree:", choice[0])
hour = rng.uniform(0, 24, 300)
people = 20 + 15 * np.sin(2 * np.pi * (hour - 9) / 24) + rng.normal(0, 3, 300)
if cyclic_features(hour, 24) is not None:
    recipes = {
        "hour as a number": lambda h: np.reshape(h, (-1, 1)),
        "polynomial, degree 3": lambda h: poly_features(h, 3),
        "hinges at 6, 12, 18": lambda h: hinge_features(h, [6, 12, 18]),
        "on a circle": lambda h: cyclic_features(h, 24),
    }
    for name, make in recipes.items():
        print(f"{name:<22}", cv_error(make, hour, people, 5))
'''
M1_TESTS = """import numpy as np
_p = poly_features(np.array([1.0, 2.0, 3.0]), 3)
assert _p is not None, 'poly_features returns nothing yet'
assert np.allclose(_p, [[1, 1, 1], [2, 4, 8], [3, 9, 27]]), 'columns x, x^2, x^3, without a column of ones'
_q = quadratic_features(np.array([[2.0, 3.0, 5.0], [1.0, 0.0, -1.0]]))
assert _q is not None, 'quadratic_features returns nothing yet'
assert np.shape(_q) == (2, 9), '3 original columns and 6 products'
assert np.allclose(_q[0], [2, 3, 5, 4, 6, 10, 9, 15, 25]), 'originals first, then x0*x0, x0*x1, x0*x2, x1*x1, ...'
assert np.allclose(_q[1], [1, 0, -1, 1, 0, -1, 0, 0, 1])"""
M2_TESTS = """import numpy as np
_c = cyclic_features(np.array([0.0, 6.0, 12.0, 24.0]), 24)
assert _c is not None, 'cyclic_features returns nothing yet'
assert np.allclose(_c, [[0, 1], [1, 0], [0, -1], [0, 1]]), '0:00 and 24:00 must be the same point. Column 1: sin, column 2: cos'
_h = hinge_features(np.array([1.0, 5.0, 9.0]), [4, 8])
assert _h is not None, 'hinge_features returns nothing yet'
assert np.allclose(_h, [[1, 0, 0], [5, 1, 0], [9, 5, 1]]), 'x itself, then max(0, x - knot)'
_x = np.linspace(10, 35, 12)
_f = fit(lambda v: poly_features(v, 2), _x, -30 + 8 * _x - 0.2 * _x ** 2)
assert _f is not None, 'fit returns nothing yet: it must return a function'
assert np.allclose(_f(np.array([20.0, 40.0])), [50, -30], atol=1e-6), 'new values must be prepared with the mean and std of the training data'
assert np.allclose(_f(np.array([20.0])), 50, atol=1e-6), 'a single new example must work too'
_g = fit(lambda v: np.column_stack([v, np.ones(len(v))]), np.array([1.0, 2.0, 3.0]), np.array([3.0, 5.0, 7.0]))
assert np.allclose(_g(np.array([10.0])), 21), 'a constant feature must not lead to a division by zero'
_r = np.random.default_rng(0)
_t = _r.uniform(1000, 1010, 40)
_y = np.sin(_t)
assert np.mean((fit(lambda v: poly_features(v - 1000, 9), _t, _y)(_t) - _y) ** 2) < 1e-6, 'degree 9 should follow a smooth curve closely'"""
M3_TESTS = """import numpy as np
_x, _y = np.arange(6.0), np.array([0.0, 1.0, 4.0, 9.0, 16.0, 40.0])
_make = lambda v: poly_features(v, 1)
_e = cv_error(_make, _x, _y, 3)
assert _e is not None, 'cv_error returns nothing yet'
_w = []
for _j in range(3):
    _v = np.arange(6) % 3 == _j
    _c = np.polyfit(_x[~_v], _y[~_v], 1)
    _w.append(np.mean((np.polyval(_c, _x[_v]) - _y[_v]) ** 2))
assert abs(_e - np.mean(_w)) < 1e-6, 'fit without the fold, measure ON the fold, and average. Row i belongs to fold i % k'
_r = np.random.default_rng(1)
_x = _r.uniform(-2, 2, 60)
_y = _x ** 3 - 2 * _x + _r.normal(0, 0.3, 60)
_b = best_degree(_x, _y, range(1, 10), 5)
assert _b is not None, 'best_degree returns nothing yet'
assert len(_b[1]) == 9 and _b[0] == 1 + int(np.argmin(_b[1])), 'return the degree itself, not its position'
assert _b[0] >= 3 and _b[1][2] < 0.3 * _b[1][0], 'the data is cubic: degree 3 must be much better than a line'"""
_ns = {}
_sol = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "03-polynomial-features.apply.py"), encoding="utf-8").read()
exec(_sol, _ns)
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)
print(run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("rng = np.random"):]))

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "lm-polynomial",
    "slug": "03-polynomial-features",
    "title": "Polynomial Features",
    "glossary": [
        {"term": "basis function", "definition": "A function $\\phi(x)$ that turns the raw input into a new feature, such as $x^2$ or $\\ln x$."},
        {"term": "polynomial regression", "definition": "Linear regression with the features $x, x^2, \\dots, x^p$."},
        {"term": "degree", "definition": "The highest power in a polynomial."},
        {"term": "interaction", "definition": "A product of two features. It lets the effect of one depend on the value of the other."},
        {"term": "hinge function", "definition": "$\\max(0, x - k)$: 0 up to the knot $k$, and then rising like a straight line."},
        {"term": "spline", "definition": "Several simple pieces, joined smoothly at the knots."},
        {"term": "cyclic feature", "definition": "A quantity that starts again after a period, such as the hour, encoded as a point on a circle."},
        {"term": "extrapolation", "definition": "Predicting outside the range of the training data."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Neither Too Cold Nor Too Hot",
                 "content": "Meena's new outdoor tables have been in use for a year. Her niece fits a line: guests at the tables against temperature. The slope is almost exactly 0. \"The temperature doesn't matter,\" she reports.\n\nMeena laughs out loud. \"At 5 degrees, nobody sits outside. At 35 degrees, nobody does either. At 20 degrees, I run out of chairs!\"\n\nThe data knew that all along. But a line can only go up *or* down. It averaged both ends and found nothing.\n\nDo we need a completely new method? No. We only have to give the line better ingredients. If it gets not only $T$ but also $T^2$, it can bend, with exactly the same mathematics as before."},
                {"id": "u-idea", "type": "callout",
                 "data": {"variant": "key-idea", "label": "The trick: new features, old method",
                          "body": "Linear regression needs a weighted sum. It doesn't care where the features come from. So make new ones from the raw input:\n\n$$\\hat y = w_0 + w_1\\,\\phi_1(x) + w_2\\,\\phi_2(x) + \\dots$$\n\nEach $\\phi_j$ is called a **[[basis function]]**. For the outdoor tables, $\\phi_1 = T$ and $\\phi_2 = T^2$ are enough.\n\nThe model is a *curve* in $x$ and still **linear in the weights**. So the normal equations, the single minimum and the standard errors from B2.1 all remain valid."}},
                {"id": "u-we", "type": "worked-example", "title": "A parabola from a table",
                 "data": [
                     {"label": "Raw data", "content": "The points are $(-1, 2)$, $(0, 1)$ and $(1, 4)$. No line fits: the values go down and then up."},
                     {"label": "New column", "content": "Add $x^2$. The rows (1, $x$, $x^2$) become $(1, -1, 1)$, $(1, 0, 0)$ and $(1, 1, 1)$."},
                     {"label": "Solve", "content": "The row with $x = 0$ gives $w_0 = 1$. The other two give $-w_1 + w_2 = 1$ and $w_1 + w_2 = 3$. So $w_2 = 2$ and $w_1 = 1$."},
                     {"label": "Result", "content": "$\\hat y = 1 + x + 2x^2$ passes through all three points."}],
                 "meta": {"insight": "We only solved linear equations. The squares were computed beforehand and are ordinary numbers in a table."}},
                {"id": "u-poly", "type": "callout",
                 "data": {"variant": "definition", "label": "Polynomial regression",
                          "body": "**[[polynomial regression]]** of [[degree]] $p$ uses all the powers up to $p$:\n\n$$\\hat y = w_0 + w_1x + w_2x^2 + \\dots + w_px^p.$$\n\n- Degree 1: a line.\n- Degree 2: a parabola, with one turning point at $x = -\\frac{w_1}{2w_2}$.\n- Degree $p$: up to $p - 1$ turning points.\n\nFor the tables, the result is $\\hat y = -30 + 8\\,T - 0.2\\,T^2$. The top is at $T = \\frac{8}{0.4} = 20$ degrees, with 50 guests. At 10 and at 30 degrees, it predicts 30."}},
                {"id": "u-viz-basis", "type": "visualizer", "title": "Mix the ingredients",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -3, "max": 3, "label": "x"},
                     "y": {"min": -6, "max": 8, "label": "prediction"},
                     "params": [{"name": "a", "min": -3, "max": 3, "step": 0.5, "value": 0, "label": "weight of 1"},
                                {"name": "b", "min": -3, "max": 3, "step": 0.5, "value": 1, "label": "weight of x"},
                                {"name": "c", "min": -2, "max": 2, "step": 0.25, "value": 0, "label": "weight of x²"}],
                     "functions": [{"expr": "a + b*x + c*x^2", "label": "your mixture", "color": PURPLE},
                                   {"expr": "b*x", "label": "share of x", "color": BLUE, "dashed": True},
                                   {"expr": "c*x^2", "label": "share of x²", "color": GREY, "dashed": True}],
                     "points": [{"x": "-1", "y": "2", "color": ORANGE}, {"x": "0", "y": "1", "color": ORANGE}, {"x": "1", "y": "4", "color": ORANGE}],
                     "instructions": "Try to hit all three orange points. Without $x^2$, it's impossible. With the weights 1, 1 and 2, the curve passes through all of them. The purple curve is simply the sum of the dashed ones and the constant."}}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: read a parabola",
                 "data": {"steps": [
                     {"content": "A model says $\\hat y = 5 + 4x - x^2$."},
                     {"blank": True, "prompt": "The prediction at $x = 3$ is $\\;?$", "format": "numeric", "answer": "8"},
                     {"blank": True, "prompt": "The turning point is at $x = -\\frac{w_1}{2w_2} = \\;?$", "format": "numeric", "answer": "2"},
                     {"blank": True, "prompt": "The largest prediction is $\\;?$", "format": "numeric", "answer": "9"}],
                     "explanation": "$w_2$ is negative, so the parabola opens downwards, and the turning point is a maximum."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "In a parabola model, the weight of $T$ is $8$. Does each degree bring 8 more guests?",
                 "data": {"options": ["Yes, that's what a weight means", "Only at $T = 0$; elsewhere, the effect depends on the temperature", "No, each degree brings 4 more", "Only if the features are scaled"],
                          "answer": "Only at $T = 0$; elsewhere, the effect depends on the temperature.",
                          "explanation": "\"All other features stay the same\" is impossible here: if $T$ changes, then $T^2$ changes too. The slope of the curve is $8 - 0.4\\,T$. At 10 degrees, one more degree brings about 4 guests, and at 30 degrees, it *costs* 4."}},
                {"id": "u-viz-fit", "type": "visualizer", "title": "How flexible should it be?",
                 "data": {"lens": "fit-lab", "visualizerData": {
                     "trueFunction": "2*sin(2*x)", "noise": 0.3, "n": 16, "seed": 1, "degree": {"min": 1, "max": 12, "value": 3}, "showErrorCurve": True,
                     "instructions": "You know this picture from B1.3. This time, look at the *edges* of the plot. At high degrees, the curve shoots up or down there, even if it looks fine in the middle. High powers grow so fast that they can hardly be tamed outside the data."}}},
                {"id": "u-extra", "type": "callout",
                 "data": {"variant": "key-idea", "label": "The dark side of high powers",
                          "body": "High degrees cause three kinds of trouble:\n\n1. **Overfitting.** Every power is another weight that can follow the noise (B1.3).\n2. **Wild edges.** Outside the data, the highest power takes over. A polynomial is the worst tool for [[extrapolation]].\n3. **Huge numbers.** At 35 degrees, $T^5$ is already 52 million, while $T$ is 35. The columns also become nearly parallel, and the computation gets inexact. **Standardize** $x$ first, and then form the powers.\n\nIn practice, one rarely goes beyond degree 3 or 4. Choose the degree by cross-validation (B1.7)."}},
                {"id": "u-inter", "type": "callout",
                 "data": {"variant": "definition", "label": "Interactions: \"it depends\"",
                          "body": "Rain keeps guests away, unless there's a roof. In a plain linear model, rain has *one* effect, with or without a roof. A product changes that:\n\n$$\\hat y = 40 - 15\\,R + 2\\,D + 13\\,R\\,D,$$\n\nwith $R = 1$ for rain and $D = 1$ for a roof. The column $R \\cdot D$ is an **[[interaction]]**.\n\n- Without a roof, rain costs 15 guests.\n- With a roof, rain costs only $15 - 13 = 2$.\n\nWhenever you say \"the effect of A depends on B\", you're talking about an interaction."}},
                {"id": "u-viz-inter", "type": "visualizer", "title": "Two lines that need not be parallel",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 10, "max": 35, "label": "temperature"},
                     "y": {"min": 0, "max": 90, "label": "cups"},
                     "params": [{"name": "s", "min": -10, "max": 30, "step": 1, "value": 10, "label": "extra level with a fan"},
                                {"name": "c", "min": 0, "max": 2, "step": 0.1, "value": 0, "label": "interaction: fan × temperature"}],
                     "functions": [{"expr": "90 - 2*x", "label": "without a fan", "color": GREY},
                                   {"expr": "90 - 2*x + s + c*(x - 10)", "label": "with a fan", "color": PURPLE}],
                     "points": [{"x": "35", "y": "20", "color": GREY}, {"x": "35", "y": "20 + s + 25*c", "color": PURPLE}],
                     "instructions": "With the interaction at 0, the fan lifts the whole line by the same amount: the two lines are parallel. Raise the interaction, and the lines spread apart: the hotter it is, the more the fan helps. A plain linear model can only show parallel lines."}}},
                {"id": "u-count", "type": "callout",
                 "data": {"variant": "theorem", "label": "The number of features explodes",
                          "body": "With $d$ raw features, the number of all products up to degree $p$ (including the constant) is\n\n$$\\binom{d + p}{p}.$$\n\n- $d = 2$, $p = 2$: 6, namely $1, x_1, x_2, x_1^2, x_1x_2, x_2^2$.\n- $d = 10$, $p = 3$: 286.\n- $d = 100$, $p = 3$: 176,851.\n\nWith many raw features, choose products by thinking about the problem, or use regularization (B2.4). Kernels (B3.4) are a clever way to use all the products without ever writing them down.",
                          "proof": "A product of degree at most $p$ corresponds to a way of distributing $p$ equal balls over $d + 1$ boxes: one box for each feature, and one for \"not used\". There are $\\binom{d + p}{p}$ ways to do this."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "An example has $x_1 = 3$ and $x_2 = 4$. What is the value of the interaction feature $x_1x_2$?",
                          "format": "numeric", "answer": "12", "tolerance": 0.001,
                          "explanation": "$3 \\cdot 4 = 12$."}},
                {"id": "u-table", "type": "comparison", "title": "More useful basis functions",
                 "data": {"headers": ["Situation", "Feature", "Example"],
                          "items": [["Each doubling has the same effect", "$\\ln x$", "income, population, price"],
                                    ["Something changes from a certain value on", "$\\max(0, x - k)$", "from 25 degrees on, people buy cold drinks"],
                                    ["A pattern that repeats", "$\\sin$ and $\\cos$", "hour of the day, month"],
                                    ["Clear steps", "0/1 for a range", "school holidays, opening hours"],
                                    ["\"It depends\"", "$x_1x_2$", "rain × roof"]]}},
                {"id": "u-hinge", "type": "callout",
                 "data": {"variant": "definition", "label": "Hinges and splines: local instead of global",
                          "body": "A power like $x^5$ acts everywhere. If one point on the left changes, the whole curve moves, also on the right. A **[[hinge function]]** $\\max(0, x - k)$ is better behaved: up to the knot $k$, it's 0, and only then does it join in.\n\nWith $x$, $\\max(0, x - 20)$ and $\\max(0, x - 30)$, you get a line with two bends. The weights say by how much the slope *changes* at each knot.\n\nIf you use curved pieces and join them smoothly, you have a **[[spline]]**. Splines are the usual choice for smooth curves in statistics. And the hinge with $k = 0$ is the ReLU function, the basic building block of modern neural networks (C1.3)."}},
                {"id": "u-viz-hinge", "type": "visualizer", "title": "Build a curve from hinges",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 40, "label": "temperature"},
                     "y": {"min": 0, "max": 60, "label": "guests"},
                     "params": [{"name": "k", "min": 10, "max": 30, "step": 1, "value": 20, "label": "knot k"},
                                {"name": "c", "min": -6, "max": 2, "step": 0.25, "value": -2, "label": "change of slope at k"}],
                     "functions": [{"expr": "10 + 2*x + c*max(0, x - k)", "label": "10 + 2x + c·max(0, x − k)", "color": PURPLE},
                                   {"expr": "50 - 0.2*(x - 20)^2", "label": "the true curve", "color": GREY, "dashed": True}],
                     "points": [{"x": "k", "y": "10 + 2*k", "label": "knot", "color": ORANGE}],
                     "instructions": "Up to the knot, the slope is 2. After it, the slope is $2 + c$. With $c = -2$, the line becomes flat, and with $c = -4$, it falls as steeply as it rose. One hinge already gives a rough copy of the peak. With a few more hinges, you could follow the curve as closely as you like."}}},
                {"id": "u-cyc", "type": "callout",
                 "data": {"variant": "theorem", "label": "The clock problem: 23:00 and 0:00 are neighbours",
                          "body": "As plain numbers, 23 and 0 are as far apart as possible. In reality, they're one hour apart. The solution is to put the time on a **circle**, as on a clock face. A **[[cyclic feature]]** needs two columns:\n\n$$\\sin\\frac{2\\pi t}{P} \\quad \\text{and} \\quad \\cos\\frac{2\\pi t}{P},$$\n\nwith the period $P$ (24 for hours, 12 for months, 7 for weekdays). Now 23:00 and 0:00 are exactly as close as 5:00 and 6:00.\n\nWhy both? The sine alone can't tell some times apart: 3:00 and 9:00 have the same sine. Only sine and cosine together fix the point on the circle.",
                          "proof": "The pair is the point on the unit circle at the angle $\\frac{2\\pi t}{P}$. After one period, the angle has grown by $2\\pi$, so it's the same point. The distance between two points on the circle depends only on the difference of their angles."}},
                {"id": "u-counter", "type": "counterexample", "title": "No correlation, and yet a perfect rule",
                 "meta": {"misconception": "The correlation between temperature and guests is 0, so the feature is useless and I'll delete it.",
                          "correction": "Correlation only sees *straight* relationships (A5.6). For the outdoor tables, it's close to 0, although the temperature nearly determines the number of guests: the rising and the falling side cancel. Look at a plot before you throw a feature away. With $T^2$ as an additional feature, the \"useless\" temperature becomes the most important one of all."}},
                {"id": "u-pitfall-low", "type": "pitfall",
                 "meta": {"misconception": "If I use $x^2$, I can leave out $x$ itself.",
                          "correction": "Then you force the turning point to lie exactly at $x = 0$. With Celsius that would be at 0 degrees, and with Fahrenheit somewhere else, so the result would depend on the unit. Keep the lower powers whenever you use a higher one. In the same way, keep $x_1$ and $x_2$ if you use $x_1x_2$."}},
                {"id": "u-pitfall-ext", "type": "pitfall",
                 "meta": {"misconception": "The curve fits perfectly from 10 to 30 degrees, so I can use it for 40 degrees as well.",
                          "correction": "At 40 degrees, our parabola predicts $-30$ guests. A polynomial of degree 9 might predict 4,000. The fit inside the data says nothing about the outside. For safe behaviour at the edges, use hinges or splines that continue as straight lines, and be suspicious even then."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Which basis is the best?",
                 "content": "**Any continuous curve.** The Weierstrass theorem says that every continuous function on a closed interval can be approximated as closely as you like by polynomials. So in principle, the flexibility is unlimited. But the theorem says nothing about noisy data, nor about how high the degree must be.\n\n**Better polynomials.** The columns $1, x, x^2, \\dots$ become more and more similar. If you make them orthogonal with Gram–Schmidt (A2.4), you get *orthogonal polynomials*. The predictions are the same, but the computation is stable, and the lower weights don't change when you add a higher degree.\n\n**Fourier features.** Sines and cosines of several frequencies are the natural basis for repeating patterns: a daily, a weekly and a yearly rhythm in one linear model.\n\n**Bumps.** The function $e^{-(x - c)^2/(2s^2)}$ is a bump at the place $c$. A linear regression with one bump per training example is closely related to kernel methods (B3.4).\n\n**Learned features.** Up to now, *you* chose the basis functions. A neural network with one hidden layer computes\n\n$$\\hat y = w_0 + \\sum_j w_j\\,\\sigma(a_jx + b_j)$$\n\nand also learns the positions $a_j$ and $b_j$. In the last step, it's still a linear regression, but on features that it invented itself (C1.2).",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**Feature engineering.** For tables, good features often bring more than a more complicated model. Knowing the business counts here: \"days since the last visit\", \"price compared with the competitor\", \"holiday tomorrow\" (B6.1).\n\n**Positions in language models.** The original Transformer tells the network where a word stands in the sentence with sines and cosines of different frequencies (Part D). It's the clock trick with many hands at once.\n\n**Recommendations.** \"This user × this film\" is an interaction. With millions of users and films, there are far too many products, so special models learn them in a compressed form.\n\n**Physics and engineering.** Often the formula is known, except for a few numbers. Air resistance grows with $v^2$, so $v^2$ is the right feature, and the model needs only one weight.\n\n**In scikit-learn.** `PolynomialFeatures`, `SplineTransformer` and `StandardScaler` can be put into a `Pipeline` together with `LinearRegression` (B6.3)."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "Linear regression can fit curves if you give it curved features. It only has to be linear in the weights.",
                     "Polynomials: simple and useful up to degree 3 or so, but wild at the edges.",
                     "Interactions let the effect of one feature depend on another.",
                     "Hinges and splines act locally, and sine and cosine handle everything that repeats.",
                     "Keep the lower terms, and standardize.",
                     "More features mean more variance. Choose by cross-validation.",
                     "A correlation of 0 doesn't mean that a feature is useless. Look at the plot."],
                     "formulas": ["\\hat y = w_0 + \\sum_j w_j\\,\\phi_j(x)",
                                  "x_{turn} = -\\frac{w_1}{2w_2}",
                                  "\\binom{d + p}{p}",
                                  "\\sin\\frac{2\\pi t}{P}, \\; \\cos\\frac{2\\pi t}{P}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "From one number to a prediction",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 4, "variable": "prediction", "answer": "8"},
                                      {"atStep": 5, "variable": "best_x", "answer": "2.0"}]}},
                {"id": "r-code-peak", "type": "runnable-code", "title": "Three recipes for the outdoor tables",
                 "data": {"code": CODE_PEAK, "editable": True, "packages": [], "expectedOutput": OUT_PEAK}},
                {"id": "r-code-hour", "type": "runnable-code", "title": "Put the clock on a circle",
                 "data": {"code": CODE_HOUR, "editable": True, "packages": [], "expectedOutput": OUT_HOUR}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["We want to fit $\\hat y = w_0 + w_1x + w_2x^2$.",
                                    "This is a curve and not a straight line.",
                                    "So it's a nonlinear model, and the normal equations can't be used.",
                                    "We need gradient descent and must fear local minima."],
                          "errorLine": 2,
                          "explanation": "What counts is linearity in the *weights*. $x$ and $x^2$ are just two columns of numbers. The normal equations work, and the loss has a single minimum."}},
                {"id": "r-matching", "type": "matching", "title": "Match the observation to the feature",
                 "data": {"left": ["Sales are highest at medium temperatures", "The effect of advertising depends on the city", "January and December are similar", "Up to 10 km delivery is free, and then each km costs the same", "Doubling the income always adds the same amount"],
                          "right": ["$x$ and $x^2$", "advertising × city", "sine and cosine of the month", "$\\max(0, x - 10)$", "$\\ln x$"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Describe the relationship in words first. The right feature usually follows from that."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "What does \"linear\" refer to in linear regression?", "back": "To the weights, not to the inputs."},
                     {"front": "Turning point of $w_0 + w_1x + w_2x^2$", "back": "$x = -\\frac{w_1}{2w_2}$."},
                     {"front": "Interaction", "back": "The product of two features: the effect of one depends on the other."},
                     {"front": "How do you encode the hour of the day?", "back": "With the sine *and* the cosine of $\\frac{2\\pi t}{24}$."},
                     {"front": "$\\max(0, x - k)$", "back": "A hinge: it changes the slope from the knot $k$ on."},
                     {"front": "Why standardize before forming powers?", "back": "High powers become huge and nearly parallel, and the computation gets inexact."},
                     {"front": "Correlation 0: is the feature useless?", "back": "Not necessarily. There may be a curved relationship."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain to Meena's niece why her line found \"no effect\" of the temperature, and what she should do.",
                          "minChars": 80,
                          "modelAnswer": "From 5 to 20 degrees, more warmth brings guests, and from 20 to 35 degrees, it drives them away. A straight line must choose one direction for the whole range, so the two halves cancel, and the slope is about 0. She should add the squared temperature as a second feature. Then the same linear regression can draw a hill with its top near 20 degrees.",
                          "rubric": ["Rising and falling parts cancel for a line", "Add a feature such as T²", "Still linear regression"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "A model for profit by price is $\\hat y = -100 + 40p - 2p^2$. Which price is best, and what profit does it predict? What does the model say about a price of 0?",
                 "solution": "The turning point is at $p = \\frac{40}{4} = 10$, with a profit of $-100 + 400 - 200 = 100$. At price 0, it predicts $-100$, a loss. That's plausible (the costs remain), but if no prices near 0 were ever tried, it's only extrapolation."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "A model for bike rentals has the feature \"month\" as a number from 1 to 12, with a positive weight. What's the problem? Suggest two better solutions, and say when you'd prefer which.",
                 "solution": "The model claims that rentals rise steadily from January to December and then suddenly drop. Solution 1: one-hot encoding with 11 columns. It's completely free, but each month is learned separately, which needs a lot of data. Solution 2: sine and cosine with the period 12. That's only two columns with a smooth yearly rhythm, but it allows only one peak and one low point. With little data, take the second; with a lot of data or special months, take the first."},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "You have 20 raw features and 500 examples. How many features does degree 2 give (without the constant)? Is that a problem? And degree 3?",
                 "solution": "Degree 2: $\\binom{22}{2} - 1 = 230$. That's fewer than 500, but the variance will be large, so regularize or choose. Degree 3: $\\binom{23}{3} - 1 = 1770$, more than there are examples. Without regularization, the model fits the training data perfectly and learns nothing."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "You form polynomial features of degree 3. Which value does the last one have for $x = 2$?",
                     "answer": "8", "tolerance": 0.001, "hint": "$2^3$."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "At which $x$ does $\\hat y = 5 + 4x - x^2$ have its largest value?",
                     "answer": "2", "tolerance": 0.001, "hint": "$-\\frac{w_1}{2w_2}$ with $w_2 = -1$."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "What is the value of the hinge $\\max(0, x - 25)$ at $x = 30$?",
                     "answer": "5", "tolerance": 0.001, "hint": "The knot is at 25."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "$\\hat y = 40 - 15R + 2D + 13RD$. By how much does the prediction change because of rain if there's a roof ($D = 1$)?",
                     "answer": "-2", "tolerance": 0.001, "hint": "$-15 + 13$."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "How many terms does a complete polynomial of degree 2 in 4 features have, including the constant?",
                     "answer": "15", "tolerance": 0.001, "hint": "$\\binom{6}{2}$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `powers(values, degree)`: for each number, a row `[1, x, x^2, ..., x^degree]`. Return a list of rows.",
                     "initialCode": "def powers(values, degree):\n    # TODO\n    pass\n\nprint(powers([2, 3], 3))",
                     "solution": "def powers(values, degree):\n    return [[x ** p for p in range(degree + 1)] for x in values]\n\nprint(powers([2, 3], 3))",
                     "expected": "[[1, 2, 4, 8], [1, 3, 9, 27]]",
                     "tests": "assert powers([2, 3], 3) == [[1, 2, 4, 8], [1, 3, 9, 27]]\nassert powers([5], 0) == [[1]], 'degree 0 is only the constant'\nassert powers([0, -1], 2) == [[1, 0, 0], [1, -1, 1]]\nassert powers([], 2) == []",
                     "hints": ["A list comprehension inside a list comprehension."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `clock_distance(a, b)`: put two hours on a circle with 24 hours (sine and cosine), and return their straight-line distance, rounded to 3 decimals.",
                     "initialCode": "import math\n\ndef clock_distance(a, b):\n    # TODO\n    pass\n\nprint(clock_distance(23, 0), clock_distance(5, 6), clock_distance(0, 12))",
                     "solution": "import math\n\ndef clock_distance(a, b):\n    point = lambda h: (math.sin(2 * math.pi * h / 24), math.cos(2 * math.pi * h / 24))\n    return round(math.dist(point(a), point(b)), 3)\n\nprint(clock_distance(23, 0), clock_distance(5, 6), clock_distance(0, 12))",
                     "expected": "0.261 0.261 2.0",
                     "tests": "assert clock_distance(23, 0) == clock_distance(5, 6) == 0.261\nassert clock_distance(0, 12) == 2, 'opposite points on a circle with radius 1'\nassert clock_distance(3, 9) == 1.414, 'sine alone would give 0 here'\nassert clock_distance(7, 7) == 0 and clock_distance(0, 24) == 0",
                     "hints": ["`math.dist` gives the distance between two points."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Which model is **not** linear in the weights?",
                     "options": ["$w_0 + w_1x + w_2x^3$", "$w_0 + w_1\\sin x$", "$w_0 + \\sin(w_1x)$", "$w_0 + w_1x_1x_2$"], "correctAnswer": 2,
                     "explanation": "$w_1$ is inside the sine. In the others, each weight simply multiplies a feature that can be computed beforehand."},
                    {"id": "pcon-2", "question": "What does an interaction of weekend and temperature allow?",
                     "options": ["The temperature may have another slope at weekends", "The weekend shifts the line by a constant", "The model becomes a parabola", "The features become independent"], "correctAnswer": 0,
                     "explanation": "The constant shift is already there with the weekend feature alone. The product changes the slope."},
                    {"id": "pcon-3", "question": "The training error falls with every degree. How do you choose the degree?",
                     "options": ["Take the highest one that can be computed", "By cross-validation", "Always 2", "Take the degree with the largest weights"], "correctAnswer": 1,
                     "explanation": "The training error can't decide this, because it can only fall."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? Select all.",
             "options": ["Polynomial regression can be solved with the normal equations", "A high degree is especially safe outside the range of the data", "An interaction lets the effect of one feature depend on another", "The hour of the day is best used as a plain number from 0 to 23", "A feature with correlation 0 can still be useful"],
             "correctAnswer": [0, 2, 4],
             "explanation": "High powers shoot off at the edges, and as a plain number, 23 and 0 are far apart."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "$\\hat y = 2 + 3x - x^2$. What does the model predict for $x = 2$?",
             "correctAnswer": "4", "tolerance": 0.001,
             "explanation": "$2 + 6 - 4 = 4$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "A regression with $x$ and $x^2$ as features isn't a linear model, because its graph is a curve.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: it's linear in the weights, and that's what the word means here."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "At which $x$ is $\\hat y = 1 + 6x - x^2$ the largest?",
             "correctAnswer": "3", "tolerance": 0.001,
             "explanation": "$-\\frac{6}{2 \\cdot (-1)} = 3$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "Why do you need sine *and* cosine to encode the time of day?",
             "options": ["To get larger numbers", "Because the day has two halves", "Because the normal equations need an even number of columns", "With only one of them, two different times get the same value"], "correctAnswer": 3,
             "explanation": "Every height on a circle occurs twice, on the left and on the right. The second coordinate tells them apart."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "You have 3 raw features. You add all squares and all products of two different features. How many features do you have in total (without the constant)?",
             "correctAnswer": "9", "tolerance": 0.001,
             "explanation": "3 original ones, 3 squares and 3 products."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "With degree 8 on temperatures from 10 to 35, `np.linalg.solve` gives strange results or a warning. What helps?",
             "code": "F = np.column_stack([temp ** p for p in range(9)])\nw = np.linalg.solve(F.T @ F, F.T @ cups)",
             "options": ["Use degree 9", "The columns have extremely different sizes and are nearly parallel: standardize `temp` before forming the powers, and use `np.linalg.lstsq`", "Delete the column of ones", "Round the temperatures"], "correctAnswer": 1,
             "explanation": "$35^8$ is about $2 \\cdot 10^{12}$. The matrix $F^TF$ then contains numbers from 1 to $10^{24}$, which is too much for ordinary floating point numbers."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "In the model $\\hat y = 60 - T + 20\\,A + 1.5\\,T\\,A$, $A = 1$ means air conditioning. How does one more degree act?",
             "options": ["It always costs 1 guest", "It always brings 1.5 guests", "Without air conditioning, it costs 1 guest, and with it, it brings 0.5", "It has no effect"], "correctAnswer": 2,
             "explanation": "The slope is $-1$ without and $-1 + 1.5 = 0.5$ with air conditioning."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for fitting a curved relationship.",
             "items": ["Choose the flexibility by cross-validation", "Plot the target against the feature", "Check the predictions at the edges of the data", "Create suitable features and standardize them"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Look, build, choose, check the edges."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"How can a linear model capture nonlinear relationships, and what are the risks?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Transform the inputs with basis functions (powers, products, hinges, logarithms, sine and cosine); the model stays linear in the weights and is still solved by least squares",
                               "Risks: overfitting, a quickly growing number of features, and wild behaviour outside the data, especially with high-degree polynomials",
                               "Remedies: choose by cross-validation, regularize, standardize, and use knowledge of the problem or local functions such as splines"],
             "explanation": "Method, risks, remedies."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**A small workshop for features.** The regression at the end is always the same. What changes is the function that prepares the input.\n\n1. `poly_features` and `quadratic_features`: powers of one feature, and all products of several.\n2. `cyclic_features`, `hinge_features` and `fit`: a clock, a line with bends, and a general fitting function that works with *any* recipe.\n3. `cv_error` and `best_degree`: let cross-validation choose. The true curve in the example has degree 2. If a higher degree wins, look at the errors: is it really better, or only by a hair? Remember the one-standard-error rule (B1.7).\n\nAt the end, four recipes compete for the number of customers during the day. Which one wins, and why?",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Powers and products", "description": "Polynomial and quadratic features.", "tests": M1_TESTS},
                {"id": "m2", "title": "Clocks, hinges and a fit", "description": "Any recipe, one regression.", "tests": M2_TESTS},
                {"id": "m3", "title": "Let the data choose", "description": "Cross-validation for the degree.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
assert -100 + 400 - 200 == 100 and C(22, 2) - 1 == 230 and C(23, 3) - 1 == 1770 and 2.0e12 < 35**8 < 2.4e12 and peak(40) < -29.9
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], _q["id"]

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
