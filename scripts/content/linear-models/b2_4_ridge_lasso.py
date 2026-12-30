"""
Generates B2.4 "Ridge and Lasso" (topics as in ISLP Ch. 6 and Geron Ch. 4, written in our own words).

Run from the repo root:
    python3 scripts/content/linear-models/b2_4_ridge_lasso.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "linear-models", "chapters", "04-ridge-lasso.json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def soft(c, lam):
    return (1 if c > 0 else -1) * max(abs(c) - lam, 0)


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
assert 12 / 4 == 3 and 12 / (4 + 2) == 2 and soft(12, 2) / 4 == 2.5 and soft(12, 12) / 4 == 0
f_l = lambda w, lam: 2 * (w - 3) ** 2 + lam * abs(w)             # 1/2 * 4 * (w-3)^2 + lam |w|
f_r = lambda w, lam: 2 * (w - 3) ** 2 + lam / 2 * w * w
grid = [i / 1000 for i in range(-1000, 5001)]
for lam in (2, 6, 12, 16):
    assert abs(min(grid, key=lambda w: f_l(w, lam)) - max(12 - lam, 0) / 4) < 2e-3
    assert abs(min(grid, key=lambda w: f_r(w, lam)) - 12 / (4 + lam)) < 2e-3
assert 10 / 5 == 2 and 10 / (5 + 5) == 1 and soft(10, 5) / 5 == 1 and soft(10, 10) == 0 and round(10 / 15, 2) == 0.67
assert 30 / (5 + 10) == 2 and soft(30, 10) / 5 == 4 and max(12, 20, 7) == 20 and 3 + 4 == 7 and 9 + 16 == 25
assert 20 / (8 + 2) == 2 and soft(20, 4) / 8 == 2 and soft(-9, 3) / 3 == -2 and soft(5, 8) == 0
# two identical columns: total weight 2 is shared
assert 1**2 + 1**2 == 2 < 2**2 + 0**2 and abs(1) + abs(1) == abs(2) + abs(0)

TRACE_CODE = """c, s, lam = 12, 4, 2
least_squares = c / s
ridge = c / (s + lam)
lasso = max(abs(c) - lam, 0) / s
ridge_strong = c / (s + 20)
lasso_strong = max(abs(c) - 20, 0) / s"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {"abs": abs, "max": max}, ns)
        trace.append({"line": i, "vars": dict(ns)})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[2]["vars"]["ridge"] == 2.0 and TRACE[3]["vars"]["lasso"] == 2.5 and TRACE[4]["vars"]["ridge_strong"] == 0.5 and TRACE[5]["vars"]["lasso_strong"] == 0.0
for step, note in zip(TRACE, [
        "For one feature: c is the sum of x · y, and s is the sum of x². The penalty is 2.",
        "Without a penalty, the weight is 3.",
        "Ridge makes the denominator larger: the weight shrinks by a factor.",
        "Lasso subtracts from the numerator: the weight shrinks by a fixed amount, here 2 / 4 = 0.5.",
        "Even with a penalty of 20, the ridge weight isn't 0.",
        "The lasso weight is exactly 0. The feature is out."]):
    step["note"] = note

COMMON = """import random

def soft(c, lam):
    return (1 if c > 0 else -1) * max(abs(c) - lam, 0)

def descend(X, y, lasso=0.0, ridge=0.0, sweeps=300):    # one weight after the other
    n, d = len(X), len(X[0])
    w = [0.0] * d
    rest = list(y)                                      # y minus the current prediction
    for _ in range(sweeps):
        for j in range(d):
            s = sum(X[i][j] ** 2 for i in range(n))
            c = sum(X[i][j] * rest[i] for i in range(n)) + s * w[j]
            new = soft(c, lasso) / (s + ridge)
            for i in range(n):
                rest[i] -= (new - w[j]) * X[i][j]
            w[j] = new
    return w
"""
CODE_SPARSE = COMMON + """
random.seed(2)
def data(n):                            # 10 features, but only the first two matter
    X = [[random.gauss(0, 1) for _ in range(10)] for _ in range(n)]
    return X, [3 * r[0] - 2 * r[1] + random.gauss(0, 2) for r in X]

X, y = data(20)
X_new, y_new = data(2000)
for name, args in [('least squares', {}), ('ridge, 3', {'ridge': 3}), ('lasso, 10', {'lasso': 10})]:
    w = descend(X, y, **args)
    error = sum((sum(a * b for a, b in zip(w, r)) - t) ** 2 for r, t in zip(X_new, y_new)) / 2000
    print(f'{name:<14}', ' '.join(f'{v:5.1f}' for v in w), f'  error on new data {error:5.2f}')"""

CODE_TWINS = COMMON + """
print('two nearly identical features; the target is 2 * x1 + noise')
print('sample    least squares        ridge, 5          lasso, 5')
for seed in range(5):
    random.seed(seed)
    a = [random.gauss(0, 1) for _ in range(30)]
    X = [[v, v + random.gauss(0, 0.05)] for v in a]     # the second one copies the first
    y = [2 * v + random.gauss(0, 1) for v in a]
    results = [descend(X, y, sweeps=6000), descend(X, y, ridge=5), descend(X, y, lasso=5, sweeps=3000)]
    print(f'{seed:>6}  ', '   '.join(f'{w[0]:6.1f}, {w[1]:6.1f}' for w in results))"""

OUT_SPARSE, OUT_TWINS = run(CODE_SPARSE), run(CODE_TWINS)
print(OUT_SPARSE, OUT_TWINS, sep="\n")
_e = [float(r.split()[-1]) for r in OUT_SPARSE.split("\n")]
assert _e[1] < _e[0] and _e[2] < _e[0]

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np


def fit_ridge(X, y, lam):
    # TODO: standardize the features (mean, std), and subtract the mean from y.
    # Solve (Z^T Z + lam * I) v = Z^T (y - mean of y). The intercept is never punished.
    # Convert back, and return (w, b) for the ORIGINAL features (see B2.2).
    pass


def soft(c, lam):
    # TODO: move c towards 0 by lam, but not beyond 0. Return a float.
    pass


def lasso(Z, t, lam, sweeps=200):
    # Z: standardized features, t: target with mean 0. Minimise 1/2 * sum of squares + lam * sum |w_j|.
    # TODO: start with all weights at 0. In every sweep, go through the features one by one:
    #   rest = t minus the prediction of all OTHER features
    #   w_j = soft(z_j . rest, lam) / (z_j . z_j)
    pass


def lambda_max(Z, t):
    # TODO: the smallest lam for which all lasso weights are 0: the largest |z_j . t|
    pass


def lasso_path(Z, t, lams):
    # TODO: an array with one row of lasso weights per lambda
    pass


def order_of_entry(path):
    # TODO: the rows of path belong to falling lambdas. Return the feature numbers in the order in which
    # their weights become different from 0. Same row: smaller number first. Never used: leave out.
    pass


rng = np.random.default_rng(0)
names = ["temperature", "passers-by", "rain", "moon phase", "car colours", "lucky number", "shoe size", "coin toss"]
n = 60
X = rng.normal(size=(n, 8))
y = 40 - 6 * X[:, 0] + 4 * X[:, 1] - 2 * X[:, 2] + rng.normal(0, 4, n)
for lam in [0, 30, 3000]:
    result = fit_ridge(X, y, lam)
    if result:
        print("ridge", lam, np.round(result[0], 1), "intercept", round(result[1], 1))
Z, t = (X - X.mean(axis=0)) / X.std(axis=0), y - y.mean()
top = lambda_max(Z, t)
if top:
    lams = top * np.logspace(0, -2.5, 12)
    path = lasso_path(Z, t, lams)
    print("lambda   " + " ".join(f"{name[:6]:>6}" for name in names))
    for lam, row in zip(lams, path):
        print(f"{lam:>6.1f}   " + " ".join(f"{v:>6.1f}" if v else "     ." for v in row))
    print("order of entry:", [names[j] for j in order_of_entry(path)])
'''
M1_TESTS = """import numpy as np
_r = np.random.default_rng(0)
_X = _r.normal(size=(25, 3)) * np.array([1, 20, 0.1]) + np.array([5, -3, 2])
_y = 7 + _X @ np.array([1.0, 0.2, -4.0]) + _r.normal(0, 1, 25)
_f = fit_ridge(_X, _y, 0)
assert _f is not None, 'fit_ridge returns nothing yet'
_c = np.linalg.lstsq(np.column_stack([np.ones(25), _X]), _y, rcond=None)[0]
assert np.allclose(_f[0], _c[1:]) and abs(_f[1] - _c[0]) < 1e-6, 'lam = 0 must give ordinary least squares, for the original features'
_w, _b = fit_ridge(_X, _y, 1e9)
assert np.allclose(_w * _X.std(axis=0), 0, atol=1e-6) and abs(_b - _y.mean()) < 1e-4, 'with a huge lam, only the mean is left: do not punish the intercept'
_w, _b = fit_ridge(_X, _y, 10.0)
_w2, _b2 = fit_ridge(_X * np.array([100, 1, 1]), _y, 10.0)
assert np.allclose(_X @ _w + _b, (_X * np.array([100, 1, 1])) @ _w2 + _b2), 'other units must not change the predictions: standardize before you punish'
_w, _b = fit_ridge(np.array([[0.0], [2.0]]), np.array([1.0, 5.0]), 2.0)
assert np.allclose(_w, [1]) and abs(_b - 2) < 1e-9, 'here z = -1 and 1, so v = 4 / (2 + 2) = 1'"""
M2_TESTS = """import numpy as np
assert soft(5, 2) is not None, 'soft returns nothing yet'
assert soft(5, 2) == 3 and soft(-5, 2) == -3 and soft(1, 2) == 0 and soft(-1, 2) == 0 and soft(2, 2) == 0
_r = np.random.default_rng(1)
_Z = _r.normal(size=(40, 6))
_Z = (_Z - _Z.mean(axis=0)) / _Z.std(axis=0)
_t = 3 * _Z[:, 0] - 2 * _Z[:, 1] + _r.normal(0, 1, 40)
_t = _t - _t.mean()
_w = lasso(_Z, _t, 0.0)
assert _w is not None, 'lasso returns nothing yet'
assert np.allclose(_w, np.linalg.lstsq(_Z, _t, rcond=None)[0], atol=1e-6), 'lam = 0 must give least squares. rest = t minus the prediction of the OTHER features'
for _lam in [5.0, 25.0]:
    _w = lasso(_Z, _t, _lam)
    _g = _Z.T @ (_t - _Z @ _w)
    assert np.all(np.abs(_g) <= _lam + 1e-6), 'no single weight may want to move any more'
    assert np.allclose(_g[_w != 0], _lam * np.sign(_w[_w != 0]), atol=1e-5), 'for used features, the pull of the data must equal lam'
assert np.sum(lasso(_Z, _t, 25.0) != 0) == 2, 'with lam = 25, exactly the two real features should be left'"""
M3_TESTS = """import numpy as np
_r = np.random.default_rng(2)
_Z = _r.normal(size=(50, 5))
_Z = (_Z - _Z.mean(axis=0)) / _Z.std(axis=0)
_t = -5 * _Z[:, 3] + 2 * _Z[:, 1] + _r.normal(0, 1, 50)
_t = _t - _t.mean()
_m = lambda_max(_Z, _t)
assert _m is not None, 'lambda_max returns nothing yet'
assert np.all(lasso(_Z, _t, _m * 1.0001) == 0) and np.any(lasso(_Z, _t, _m * 0.99) != 0), 'just below lambda_max, the first weight must appear. Mind negative relationships'
_l = [_m * 1.01, _m * 0.9, _m * 0.1]
_p = lasso_path(_Z, _t, _l)
assert _p is not None, 'lasso_path returns nothing yet'
assert np.shape(_p) == (3, 5) and np.all(_p[0] == 0) and np.allclose(_p[2], lasso(_Z, _t, _l[2])), 'one row per lambda, in the given order'
_o = order_of_entry(_p)
assert _o is not None, 'order_of_entry returns nothing yet'
assert list(_o)[:2] == [3, 1], 'the strongest feature enters first'
_q = np.array([[0, 0, 0, 0.0], [0, 0, -1, 0], [2, 0, -2, 0], [3, 1, 0, 0]])
assert list(order_of_entry(_q)) == [2, 0, 1], 'negative weights count, the last feature is never used, and feature 2 stays in the list although it leaves again'
assert list(order_of_entry(np.array([[1.0, 0, 2.0]]))) == [0, 2]"""
_ns = {}
_sol = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "04-ridge-lasso.apply.py"), encoding="utf-8").read()
exec(_sol, _ns)
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)
_demo = run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("rng = np.random"):])
print(_demo)
assert "['temperature', 'passers-by', 'rain'" in _demo

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "lm-regularization",
    "slug": "04-ridge-lasso",
    "title": "Ridge and Lasso",
    "glossary": [
        {"term": "regularization", "definition": "Restraining a model on purpose, here by making large weights expensive."},
        {"term": "penalty", "definition": "The extra term in the loss that grows with the size of the weights."},
        {"term": "ridge", "definition": "Regression with the penalty $\\lambda\\sum_j w_j^2$. All weights shrink, and none becomes exactly 0. Also called $\\ell_2$ or weight decay."},
        {"term": "lasso", "definition": "Regression with the penalty $\\lambda\\sum_j \\lvert w_j\\rvert$. Some weights become exactly 0. Also called $\\ell_1$."},
        {"term": "sparse", "definition": "With many zeros. A sparse model uses only a few of the features."},
        {"term": "elastic net", "definition": "A mixture of the ridge and lasso penalties."},
        {"term": "soft thresholding", "definition": "Moving a number towards 0 by a fixed amount, and setting it to 0 if it would cross over."},
        {"term": "regularization path", "definition": "The weights as a function of $\\lambda$, from \"all zero\" to \"no penalty\"."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "The Suitcase",
                 "content": "Meena's niece now has 200 features for 60 days: temperature, wind, holidays, but also the phase of the moon and the colours of the cars passing by. Her linear regression explains the past *perfectly*. For tomorrow, it predicts minus 340 cups.\n\n\"You pack like a tourist,\" says Meena. \"Everything goes into the suitcase, because you might need it. If you had to pay for every kilo, you'd think twice.\"\n\nThat's the idea of this chapter: weights cost money. A feature may have a large weight, but only if it earns it back with better predictions.\n\nThere are two ways to charge. One makes *everything* a little smaller: **ridge**. The other throws things out of the suitcase entirely: **lasso**."},
                {"id": "u-why", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Why large weights are suspicious",
                          "body": "With many features and few examples, least squares finds combinations that happen to fit the noise. Often it does so with huge weights that nearly cancel: $+80$ for one feature and $-79$ for a similar one. The smallest change in the input then turns the prediction upside down. That's high variance (B1.3).\n\nThe cure: add a **[[penalty]]** for large weights to the loss.\n\n$$\\text{loss} = \\text{error on the data} + \\lambda \\cdot \\text{size of the weights}$$\n\n$\\lambda \\ge 0$ sets the price. With $\\lambda = 0$, we have ordinary least squares. With a huge $\\lambda$, all weights are (nearly) 0, and the model only predicts the mean. In between, we give up a little bias for a lot less variance."}},
                {"id": "u-ridge", "type": "callout",
                 "data": {"variant": "theorem", "label": "Ridge: a price on squares",
                          "body": "**[[ridge]]** regression punishes the squares of the weights:\n\n$$\\frac12\\lVert\\mathbf{y} - X\\mathbf{w}\\rVert^2 + \\frac{\\lambda}{2}\\lVert\\mathbf{w}\\rVert^2.$$\n\nThere's still a formula, almost the same as before:\n\n$$\\mathbf{w} = (X^TX + \\lambda I)^{-1}X^T\\mathbf{y}.$$\n\nFor a single feature with $c = \\sum x_iy_i$ and $s = \\sum x_i^2$, that's\n\n$$w = \\frac{c}{s + \\lambda}.$$\n\nThe additional $\\lambda$ makes the denominator larger and the weight smaller, but **never exactly 0**.",
                          "proof": "The gradient is $-X^T(\\mathbf{y} - X\\mathbf{w}) + \\lambda\\mathbf{w}$. Set it to $\\mathbf{0}$: $(X^TX + \\lambda I)\\mathbf{w} = X^T\\mathbf{y}$. All eigenvalues of $X^TX$ are $\\ge 0$, so those of $X^TX + \\lambda I$ are at least $\\lambda > 0$. The matrix can always be inverted, even if features repeat each other or there are more features than examples."}},
                {"id": "u-lasso", "type": "callout",
                 "data": {"variant": "theorem", "label": "Lasso: a price on absolute values",
                          "body": "**[[lasso]]** punishes the absolute values:\n\n$$\\frac12\\lVert\\mathbf{y} - X\\mathbf{w}\\rVert^2 + \\lambda\\sum_j \\lvert w_j\\rvert.$$\n\nFor a single feature, the solution is\n\n$$w = \\frac{S(c, \\lambda)}{s}, \\qquad S(c, \\lambda) = \\text{sign}(c)\\,\\max(\\lvert c\\rvert - \\lambda,\\, 0).$$\n\n$S$ is called **[[soft thresholding]]**: move $c$ towards 0 by $\\lambda$, but not beyond it. If $\\lvert c\\rvert \\le \\lambda$, the weight is **exactly 0**. The feature isn't worth its price and drops out.",
                          "proof": "Take $c > 0$. For $w > 0$, the derivative is $sw - c + \\lambda$. It's 0 at $w = \\frac{c - \\lambda}{s}$, which is only positive if $c > \\lambda$. If $c \\le \\lambda$, the loss rises to the right of 0. To the left of 0 the derivative is $sw - c - \\lambda < 0$, so the loss falls towards 0. The minimum is at $w = 0$. For $c < 0$, everything is mirrored."}},
                {"id": "u-we", "type": "worked-example", "title": "One feature, three answers",
                 "data": [
                     {"label": "Least squares", "content": "Let $c = 12$ and $s = 4$. Without a penalty, $w = \\frac{12}{4} = 3$."},
                     {"label": "Ridge with a penalty of 2", "content": "$w = \\frac{12}{4 + 2} = 2$."},
                     {"label": "Lasso with a penalty of 2", "content": "$w = \\frac{12 - 2}{4} = 2.5$."},
                     {"label": "Both with a penalty of 12", "content": "Ridge: $\\frac{12}{16} = 0.75$. Lasso: $\\frac{12 - 12}{4} = 0$. The feature is out."}],
                 "meta": {"insight": "Ridge divides, and lasso subtracts. Only by subtracting can you reach zero."}},
                {"id": "u-viz-shrink", "type": "visualizer", "title": "What happens to a weight",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -4, "max": 4, "label": "least-squares weight"},
                     "y": {"min": -4, "max": 4, "label": "weight after the penalty"},
                     "params": [{"name": "l", "min": 0, "max": 3, "step": 0.1, "value": 1, "label": "penalty λ"}, {"name": "z", "min": -4, "max": 4, "step": 0.1, "value": 2, "label": "a weight"}],
                     "functions": [{"expr": "x", "label": "no penalty", "color": GREY, "dashed": True},
                                   {"expr": "x/(1 + l)", "label": "ridge", "color": BLUE},
                                   {"expr": "max(x - l, 0) - max(-x - l, 0)", "label": "lasso", "color": PURPLE}],
                     "points": [{"x": "z", "y": "z/(1 + l)", "color": BLUE}, {"x": "z", "y": "max(z - l, 0) - max(-z - l, 0)", "color": PURPLE}],
                     "instructions": "Here $s = 1$. Ridge turns the line: large weights lose the most, and small ones hardly anything. Lasso shifts it: every weight loses the same amount, and everything between $-\\lambda$ and $\\lambda$ becomes 0. Raise $\\lambda$ and watch the flat part grow."}}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: shrink a weight",
                 "data": {"steps": [
                     {"content": "For a feature, $c = 10$ and $s = 5$. The least-squares weight is 2."},
                     {"blank": True, "prompt": "Ridge with $\\lambda = 5$: $\\frac{c}{s + \\lambda} = \\;?$", "format": "numeric", "answer": "1"},
                     {"blank": True, "prompt": "Lasso with $\\lambda = 5$: $\\frac{c - \\lambda}{s} = \\;?$", "format": "numeric", "answer": "1"},
                     {"blank": True, "prompt": "Lasso with $\\lambda = 10$: $\\;?$", "format": "numeric", "answer": "0"}],
                     "explanation": "With $\\lambda = 5$, both happen to give the same value. With $\\lambda = 10$, ridge still has $\\frac{10}{15} \\approx 0.67$, but lasso has thrown the feature out."}},
                {"id": "u-viz-kink", "type": "visualizer", "title": "Why the lasso stops exactly at zero",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -1.5, "max": 4.5, "label": "weight w"},
                     "y": {"min": 0, "max": 42, "label": "loss + penalty"},
                     "params": [{"name": "l", "min": 0, "max": 18, "step": 0.5, "value": 6, "label": "penalty λ"}],
                     "functions": [{"expr": "2*(x - 3)^2", "label": "error on the data", "color": GREY, "dashed": True},
                                   {"expr": "2*(x - 3)^2 + l*abs(x)", "label": "with lasso", "color": PURPLE},
                                   {"expr": "2*(x - 3)^2 + l/2*x^2", "label": "with ridge", "color": BLUE}],
                     "points": [{"x": "max(12 - l, 0)/4", "y": "2*(max(12 - l, 0)/4 - 3)^2 + l*max(12 - l, 0)/4", "label": "lasso minimum", "color": PURPLE},
                                {"x": "12/(4 + l)", "y": "2*(12/(4 + l) - 3)^2 + l/2*(12/(4 + l))^2", "label": "ridge minimum", "color": BLUE}],
                     "instructions": "This is the example with $c = 12$ and $s = 4$. The absolute value has a kink at 0. Raise $\\lambda$: the purple minimum moves to the left and gets caught in the kink from $\\lambda = 12$ on. The blue curve is smooth everywhere, so its minimum comes closer and closer to 0 without ever arriving."}}},
                {"id": "u-geo", "type": "callout",
                 "data": {"variant": "key-idea", "label": "The picture with two weights: ball and diamond",
                          "body": "Every penalty corresponds to a budget (A6.4): make the error as small as possible, while the weights stay inside an allowed region.\n\n- **Ridge:** $w_1^2 + w_2^2 \\le t$ is a **disc**. It's round everywhere, so the best point can lie anywhere on its edge.\n- **Lasso:** $\\lvert w_1\\rvert + \\lvert w_2\\rvert \\le t$ is a **diamond** with corners on the axes. The contours of the error often touch it first at a corner. And at a corner, one of the weights is 0.\n\nWith 100 features, the diamond has very many corners and edges, and at most of them many weights are 0 at once. Such a solution is called **[[sparse]]**."}},
                {"id": "u-viz-ball", "type": "visualizer", "title": "Disc and diamond",
                 "data": {"lens": "unit-ball", "visualizerData": {
                     "norms": ["1", "2"], "pSlider": True, "vector": {"x": 0.8, "y": 0.4, "draggable": True},
                     "instructions": "You know this picture from A2.1. The diamond is the budget of the lasso, and the disc that of ridge. Compare the points $(1, 0)$ and $(0.7, 0.7)$: for ridge, they cost about the same, but for the lasso, the second one is 40% more expensive. So the lasso prefers one full weight and a zero to two halves."}}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "Two features are exact copies of each other. Together, they should have the weight 2. How does ridge distribute it?",
                 "data": {"options": ["2 and 0", "0 and 2", "1 and 1", "It can't be computed"],
                          "answer": "1 and 1.",
                          "explanation": "The predictions are the same for every distribution. But the squares cost $1^2 + 1^2 = 2$ for equal shares, and $2^2 + 0^2 = 4$ for \"all or nothing\". So ridge shares equally. For the lasso, both cost the same ($1 + 1 = 2 + 0$), so its choice is arbitrary."}},
                {"id": "u-table", "type": "comparison", "title": "Ridge or lasso?",
                 "data": {"headers": ["", "Ridge", "Lasso"],
                          "items": [["Penalty", "$\\frac{\\lambda}{2}\\sum w_j^2$", "$\\lambda\\sum \\lvert w_j\\rvert$"],
                                    ["Effect", "all weights a bit smaller", "some weights exactly 0"],
                                    ["Solution", "a formula", "step by step"],
                                    ["Similar features", "share the weight", "often only one survives, rather by chance"],
                                    ["Best if…", "many features each contribute a little", "only a few features matter"],
                                    ["Prior (B1.4)", "normal distribution", "Laplace distribution"]]}},
                {"id": "u-elastic", "type": "callout",
                 "data": {"variant": "definition", "label": "Elastic net: both at once",
                          "body": "If features come in groups of similar ones, the lasso picks one of them, and with other data another one. The **[[elastic net]]** uses both penalties:\n\n$$\\lambda_1\\sum_j \\lvert w_j\\rvert + \\frac{\\lambda_2}{2}\\sum_j w_j^2.$$\n\nFor one feature, $w = \\frac{S(c, \\lambda_1)}{s + \\lambda_2}$: first subtract, then divide. The first part throws out what's useless, and the second lets similar features share. A good choice if you don't know much about your features."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "For a feature, $c = 5$ and $s = 2$. Which weight does the lasso give it with $\\lambda = 8$?",
                          "format": "numeric", "answer": "0", "tolerance": 0.0001,
                          "explanation": "$\\lvert c\\rvert = 5 \\le 8$, so the feature isn't worth its price. The weight is 0, and not $-1.5$: the threshold never pushes beyond 0."}},
                {"id": "u-rules", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Three rules before you punish",
                          "body": "1. **Standardize the features.** A weight for metres is 1,000 times smaller than one for kilometres. Without scaling, the penalty would hit features depending on their unit, and that makes no sense.\n2. **Don't punish the intercept.** It only sets the overall level. If you sell 1,000 cups a day, a price on the intercept would push all predictions towards 0 for no reason.\n3. **Choose $\\lambda$ by cross-validation**, on a logarithmic grid such as $0.01, 0.1, 1, 10, 100$ (B1.7)."}},
                {"id": "u-viz-fit", "type": "visualizer", "title": "A wild polynomial, tamed",
                 "data": {"lens": "fit-lab", "visualizerData": {
                     "trueFunction": "2*sin(2*x)", "noise": 0.3, "n": 16, "seed": 1, "degree": {"min": 1, "max": 14, "value": 13}, "regularization": {"enabled": True, "type": "ridge", "lambda": 0}, "showErrorCurve": True,
                     "instructions": "Degree 13 on 16 points, without a penalty: a disaster. Move the ridge slider slowly to the right. The validation error drops at once. Then compare the error curves for all degrees: with a suitable $\\lambda$, it hardly matters any more whether you choose degree 6 or 13. Instead of choosing the number of features, you choose the strength of the brake."}}},
                {"id": "u-cd", "type": "callout",
                 "data": {"variant": "key-idea", "label": "How the lasso is computed: one weight at a time",
                          "body": "The kink at 0 rules out a simple formula. But for a *single* weight, we do have one. So go round and round:\n\n1. Take feature $j$, and hold all the others fixed.\n2. Compute what's left of the target after the prediction of all the *other* features.\n3. Set $w_j = \\frac{S(\\mathbf{z}_j \\cdot \\text{rest},\\, \\lambda)}{\\mathbf{z}_j \\cdot \\mathbf{z}_j}$.\n\nAfter some rounds, nothing changes any more. The problem is convex, so that's the global minimum. This method is called **coordinate descent**, and scikit-learn uses it as well.\n\nIf you solve the problem for many $\\lambda$ from large to small, you get the **[[regularization path]]**: at the start, all weights are 0. Then the features enter one after the other, the most useful ones first."}},
                {"id": "u-counter", "type": "counterexample", "title": "Zero doesn't mean \"unimportant\"",
                 "meta": {"misconception": "The lasso gave this feature the weight 0, so it has nothing to do with the target.",
                          "correction": "It only means: *given the other features*, it wasn't worth its price. If temperature and ice cream sales are both in the model, the lasso may keep one and drop the other, although both are strongly related to the target. With slightly different data, it might choose the other one. Before you write \"X has no influence\", repeat the lasso on several random samples, and count how often X survives."}},
                {"id": "u-pitfall-scale", "type": "pitfall",
                 "meta": {"misconception": "My code uses $\\lambda = 10$, and so does scikit-learn. Why are the results different?",
                          "correction": "Because everybody writes the loss a little differently. Our formulas use half the *sum* of the squared errors. In scikit-learn, `Ridge(alpha=...)` corresponds to our $\\lambda$. But `Lasso(alpha=...)` divides the squared errors by $2N$, so its `alpha` is our $\\lambda / N$. Never copy a $\\lambda$ from one program to another without checking the definition of the loss."}},
                {"id": "u-pitfall-bias", "type": "pitfall",
                 "meta": {"misconception": "The weights of a lasso are unbiased estimates of the true effects.",
                          "correction": "They've been pushed towards 0 on purpose, so they're systematically too small. For predictions, that's an advantage. If you're interested in the size of the effects, you can use the lasso only to *choose* the features, and then fit an ordinary regression with them. But careful: the usual standard errors are then too optimistic, because the same data was used for choosing."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "What ridge does in each direction",
                 "content": "**Ridge through the eigenvectors.** Look at the directions of the eigenvectors of $X^TX$ (the principal components, B5.3). In a direction with the eigenvalue $\\mu$, ridge multiplies the least-squares solution by\n\n$$\\frac{\\mu}{\\mu + \\lambda}.$$\n\nIf the features vary strongly in a direction ($\\mu \\gg \\lambda$), the factor is nearly 1. If they hardly vary there ($\\mu \\ll \\lambda$), it's nearly 0. These weak directions are exactly the ones in which least squares is most uncertain (B2.1). So ridge brakes where it's needed.\n\n**Effective degrees of freedom.** The sum of these factors, $\\sum_j \\frac{\\mu_j}{\\mu_j + \\lambda}$, says how many parameters the model *really* uses. With $\\lambda = 0$, it's the number of features, and with a growing $\\lambda$, it falls towards 0.\n\n**Is there always a $\\lambda > 0$ that helps?** Yes, in theory: for ridge regression, one can prove that some $\\lambda > 0$ always gives weights with a smaller expected squared distance from the true ones than least squares does. The theorem doesn't say how large it is, though. For that, you need validation.\n\n**When does the lasso find the right features?** Only if the useless features aren't too similar to the useful ones, and if the true effects are large enough compared with the noise. With strongly related features, it often chooses the wrong ones, even if there's a lot of data.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**Weight decay.** In neural networks, the ridge penalty is called *weight decay*. With plain gradient descent, each step first shrinks all weights by a small factor and then follows the data. Nearly all large models are trained with it (C2.4).\n\n**Genetics.** 20,000 genes, 100 patients. Without regularization, nothing works here. The lasso proposes a short list of candidates, which can then be examined in the laboratory.\n\n**Models that must be small.** A lasso model with 12 features instead of 500 is easier to explain, and 488 values never have to be measured or paid for again.\n\n**Logistic regression, support vector machines, boosting.** They all have a regularization parameter, sometimes hidden under another name. In scikit-learn's `LogisticRegression` it's `C`, and it works the other way round: a *small* `C` means strong regularization (B2.5).\n\n**The safe default.** Even if you have enough data: a small ridge penalty hardly ever hurts and protects you from features that nearly repeat each other."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "Regularization makes large weights expensive: a bit more bias, much less variance.",
                     "Ridge punishes squares: all weights shrink, none becomes 0, and there's a formula.",
                     "Lasso punishes absolute values: useless features get exactly 0.",
                     "Similar features share the weight in ridge. In the lasso, one of them wins rather by chance. The elastic net combines both.",
                     "Standardize first, leave the intercept alone, and choose λ by cross-validation.",
                     "A weight of 0 means \"not worth its price here\", not \"without influence\".",
                     "Check how your library defines the penalty."],
                     "formulas": ["\\mathbf{w}_{ridge} = (X^TX + \\lambda I)^{-1}X^T\\mathbf{y}",
                                  "w_{ridge} = \\frac{c}{s + \\lambda}",
                                  "w_{lasso} = \\frac{S(c, \\lambda)}{s}",
                                  "S(c, \\lambda) = \\text{sign}(c)\\max(\\lvert c\\rvert - \\lambda, 0)"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Dividing and subtracting",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 2, "variable": "ridge", "answer": "2.0"},
                                      {"atStep": 3, "variable": "lasso", "answer": "2.5"}]}},
                {"id": "r-code-sparse", "type": "runnable-code", "title": "Ten features, but only two matter",
                 "data": {"code": CODE_SPARSE, "editable": True, "packages": [], "expectedOutput": OUT_SPARSE}},
                {"id": "r-code-twins", "type": "runnable-code", "title": "Twins: who gets the weight?",
                 "data": {"code": CODE_TWINS, "editable": True, "packages": [], "expectedOutput": OUT_TWINS}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["We predict house prices from the area and the number of rooms.",
                                    "The area is measured in square metres, and we use ridge with $\\lambda = 100$.",
                                    "A colleague measures the area in square kilometres, and also uses $\\lambda = 100$ without scaling. The result must be the same.",
                                    "So the unit never matters for a linear model."],
                          "errorLine": 2,
                          "explanation": "For *least squares*, the unit doesn't matter: the weight adapts. With a penalty, it does. In square kilometres, the weight would have to be a million times as large, and the penalty makes that unaffordable. So the area practically disappears from the model. Standardize first."}},
                {"id": "r-matching", "type": "matching", "title": "Match the situation to the method",
                 "data": {"left": ["You need a short list of important features", "Hundreds of weak influences, all a little useful", "Groups of similar features, and many useless ones", "10,000 examples and 3 good features", "Features that repeat each other make $X^TX$ singular"],
                          "right": ["Lasso", "Ridge", "Elastic net", "Ordinary least squares is enough", "Any $\\lambda > 0$ in ridge repairs it"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Think about what you believe about the features, and what you need the model for."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Ridge penalty", "back": "The squares of the weights: $\\frac{\\lambda}{2}\\sum_j w_j^2$."},
                     {"front": "Lasso penalty", "back": "The absolute values of the weights: $\\lambda\\sum_j \\lvert w_j\\rvert$."},
                     {"front": "Which of them gives exact zeros?", "back": "The lasso, because of the kink at 0."},
                     {"front": "$\\lambda \\to \\infty$", "back": "All weights go to 0, and the model predicts the mean."},
                     {"front": "What must you do with the features before?", "back": "Standardize them."},
                     {"front": "Which parameter isn't punished?", "back": "The intercept."},
                     {"front": "Ridge with two identical features", "back": "They share the weight equally."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, use the suitcase to explain the difference between ridge and lasso.",
                          "minChars": 80,
                          "modelAnswer": "Both make you pay for what you pack. With ridge, big things get very expensive, but the last few grams of anything cost almost nothing. So you take a small version of everything, and nothing stays at home entirely. With the lasso, every gram costs the same, even the first. If something is hardly useful, it isn't even worth its first gram, and it stays at home.",
                          "rubric": ["Both charge for large weights", "Ridge: everything smaller, nothing zero", "Lasso: useless things are left out completely"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Two features aren't related to each other, and $s = 10$ for both. The first has $c_1 = 50$, and the second $c_2 = 5$. Compute both weights for least squares, for ridge with $\\lambda = 10$ and for lasso with $\\lambda = 10$. What do you notice?",
                 "solution": "Least squares: 5 and 0.5. Ridge: $\\frac{50}{20} = 2.5$ and $\\frac{5}{20} = 0.25$, so both are halved. Lasso: $\\frac{40}{10} = 4$ and 0. Ridge keeps the ratio of the weights, and hits the strong feature hard as well. The lasso removes the weak one and takes comparatively little from the strong one."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "Cross-validation chooses the largest $\\lambda$ in your grid (100). What do you do? And what if it chooses the smallest one?",
                 "solution": "In both cases, the best value may lie outside the grid, so extend it: to 1,000 and 10,000, or to 0.001 and 0.0001. If the error keeps falling for larger and larger $\\lambda$, the features probably contribute nothing, and the mean is the best prediction. If it keeps falling for smaller and smaller $\\lambda$, you don't need any regularization (or your model is too stiff)."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "A newspaper writes: \"Computer analysis shows: of 50 lifestyle factors, only 4 influence sleep. Everything else plays no role.\" The study used a lasso. What do you criticise?",
                 "solution": "The lasso chose 4 factors that are *enough for the prediction* at this price. Others may be related to the chosen ones (coffee and stress, for example) and were dropped for this reason. With other data or another $\\lambda$, other factors might have been chosen. And even the 4 show only a relationship, not a cause."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "$c = 30$, $s = 5$ and $\\lambda = 10$. What is the ridge weight?",
                     "answer": "2", "tolerance": 0.001, "hint": "$\\frac{c}{s + \\lambda}$."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "$c = 30$, $s = 5$ and $\\lambda = 10$. What is the lasso weight?",
                     "answer": "4", "tolerance": 0.001, "hint": "$\\frac{c - \\lambda}{s}$."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "For three features, $c$ is 12, −20 and 7. From which $\\lambda$ on are all lasso weights 0?",
                     "answer": "20", "tolerance": 0.001, "hint": "The largest absolute value decides."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "What is $\\sum_j \\lvert w_j\\rvert$ for the weights 3 and −4?",
                     "answer": "7", "tolerance": 0.001, "hint": "Ignore the signs, and add."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "What is $\\sum_j w_j^2$ for the weights 3 and −4?",
                     "answer": "25", "tolerance": 0.001, "hint": "$9 + 16$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `shrink(c, s, lam, kind)`: the weight for one feature. `kind` is `'ridge'` or `'lasso'`. `c` may be negative. Round to 3 decimals.",
                     "initialCode": "def shrink(c, s, lam, kind):\n    # TODO\n    pass\n\nprint(shrink(12, 4, 2, 'ridge'), shrink(12, 4, 2, 'lasso'))",
                     "solution": "def shrink(c, s, lam, kind):\n    if kind == 'ridge':\n        return round(c / (s + lam), 3)\n    size = max(abs(c) - lam, 0)\n    return round((size if c > 0 else -size) / s, 3)\n\nprint(shrink(12, 4, 2, 'ridge'), shrink(12, 4, 2, 'lasso'))",
                     "expected": "2.0 2.5",
                     "tests": "assert shrink(12, 4, 2, 'ridge') == 2 and shrink(12, 4, 2, 'lasso') == 2.5\nassert shrink(-9, 3, 3, 'lasso') == -2, 'negative weights move up towards 0'\nassert shrink(5, 2, 8, 'lasso') == 0, 'never beyond 0'\nassert shrink(-5, 2, 8, 'ridge') == -0.5\nassert shrink(7, 2, 0, 'lasso') == shrink(7, 2, 0, 'ridge') == 3.5, 'without a penalty, both are least squares'",
                     "hints": ["For the lasso: shrink the absolute value, and then put the sign back."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `survivors(runs)`: `runs` is a list of weight lists from lasso fits on different samples. Return, for each feature, the share of the runs in which its weight wasn't 0, rounded to 2 decimals.",
                     "initialCode": "def survivors(runs):\n    # TODO\n    pass\n\nprint(survivors([[1.2, 0, 0.3], [0.9, 0, 0], [1.1, -0.2, 0], [1.0, 0, 0.1]]))",
                     "solution": "def survivors(runs):\n    return [round(sum(w != 0 for w in column) / len(runs), 2) for column in zip(*runs)]\n\nprint(survivors([[1.2, 0, 0.3], [0.9, 0, 0], [1.1, -0.2, 0], [1.0, 0, 0.1]]))",
                     "expected": "[1.0, 0.25, 0.5]",
                     "tests": "assert survivors([[1.2, 0, 0.3], [0.9, 0, 0], [1.1, -0.2, 0], [1.0, 0, 0.1]]) == [1, 0.25, 0.5], 'negative weights count as well'\nassert survivors([[0, 5]]) == [0, 1]\nassert survivors([[1], [0], [0]]) == [0.33]",
                     "hints": ["`zip(*runs)` turns rows into columns."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "You increase $\\lambda$ in ridge regression. What happens to the *training* error?",
                     "options": ["It falls", "It rises or stays the same", "It first falls and then rises", "Nothing"], "correctAnswer": 1,
                     "explanation": "Least squares already has the smallest training error. Any brake can only make it larger. The *validation* error, however, usually falls at first."},
                    {"id": "pcon-2", "question": "Why does the lasso produce exact zeros, while ridge doesn't?",
                     "options": ["Because its $\\lambda$ is larger", "Because it rounds small values", "Because it's computed step by step", "Because $\\lvert w\\rvert$ still has a slope of size 1 right next to 0, while the slope of $w^2$ vanishes there"], "correctAnswer": 3,
                     "explanation": "With ridge, the last tiny bit of a weight costs nearly nothing, so it stays."},
                    {"id": "pcon-3", "question": "The validation error is much higher than the training error. In which direction do you change $\\lambda$?",
                     "options": ["Larger", "Smaller", "To 0", "It has nothing to do with $\\lambda$"], "correctAnswer": 0,
                     "explanation": "A large gap means variance (B1.3), and a stronger brake reduces it."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? Select all.",
             "options": ["Ridge can be solved even if features repeat each other", "Ridge sets useless weights to exactly 0", "The lasso can be used to select features", "The intercept should be punished most strongly", "Features should be standardized before regularization"],
             "correctAnswer": [0, 2, 4],
             "explanation": "Ridge only shrinks weights, and the intercept isn't punished at all."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "For a feature, $c = 20$ and $s = 8$. What is the ridge weight for $\\lambda = 2$?",
             "correctAnswer": "2", "tolerance": 0.001,
             "explanation": "$\\frac{20}{8 + 2} = 2$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "If the lasso gives a feature the weight 0, this proves that the feature isn't related to the target.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: another, similar feature may have taken over its job, or $\\lambda$ was simply too large."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "For a feature, $c = 20$ and $s = 8$. What is the lasso weight for $\\lambda = 4$?",
             "correctAnswer": "2", "tolerance": 0.001,
             "explanation": "$\\frac{20 - 4}{8} = 2$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "Why can regularization improve predictions, although it makes the training error larger?",
             "options": ["It adds new information to the data", "It removes the noise from the target", "It makes the features independent", "It adds a little bias, but lowers the variance by more"], "correctAnswer": 3,
             "explanation": "The model reacts less to the accidents of its training data."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "For a feature, $c = -9$ and $s = 3$. What is the lasso weight for $\\lambda = 3$?",
             "correctAnswer": "-2", "tolerance": 0.001,
             "explanation": "Move $-9$ towards 0 by 3: $-6$. Then divide by 3."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "With a growing `lam`, all predictions sink towards 0, although the average of `y` is 500. What's wrong?",
             "code": "A = np.column_stack([np.ones(n), Z])          # Z: standardized features\nw = np.linalg.solve(A.T @ A + lam * np.eye(d + 1), A.T @ y)",
             "options": ["`lam` must be negative", "The intercept is punished as well; set the first diagonal entry of the penalty to 0, or subtract the mean from `y` first", "`Z` shouldn't be standardized", "`np.eye(d)` would be the right size"], "correctAnswer": 1,
             "explanation": "The intercept carries the level of 500. It must be free."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "Ordinary regression: training error 2, validation error 90. Ridge with $\\lambda = 50$: 14 and 21. With $\\lambda = 5000$: 60 and 62. What do you read from this?",
             "options": ["$\\lambda = 0$ is the best, because 2 is the smallest number", "$\\lambda = 5000$ is the best, because the gap is the smallest", "$\\lambda = 50$ is the best of the three: 0 overfits, and 5000 underfits", "Regularization doesn't work here"], "correctAnswer": 2,
             "explanation": "The validation error decides. A small gap alone is worth nothing if both errors are high. Then look for an even better value between 5 and 500."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for a ridge regression.",
             "items": ["Train the final model with the best $\\lambda$ on all the training data", "Set up a logarithmic grid of $\\lambda$ values", "Put a test set aside", "Compute the cross-validation error for each $\\lambda$, standardizing inside every round"],
             "correctAnswer": [2, 1, 3, 0],
             "explanation": "Test set aside, grid, cross-validation, final model."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"What's the difference between L1 and L2 regularization, and when would you use which?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["L2 (ridge) punishes squares and shrinks all weights smoothly; L1 (lasso) punishes absolute values and sets some weights to exactly 0",
                               "The reason: the kink of the absolute value at 0, or the corners of the diamond compared with the round disc",
                               "Lasso for a few important features and short models, ridge for many weak or similar features, elastic net for a mixture; standardize, and choose $\\lambda$ by cross-validation"],
             "explanation": "Effect, reason, use."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Pack the suitcase.** Three real features and five absurd ones, from the phase of the moon to the coin toss. Will your algorithms notice?\n\n1. `fit_ridge`: with everything that belongs to it, namely scaling, a free intercept, and converting back.\n2. `soft` and `lasso`: coordinate descent, one weight after the other. The test checks whether the result really is the minimum.\n3. `lambda_max`, `lasso_path` and `order_of_entry`: start with an empty suitcase and lower the price step by step. In which order do the features come in?",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Ridge", "description": "Scaled, with a free intercept.", "tests": M1_TESTS},
                {"id": "m2", "title": "Lasso", "description": "Soft thresholding and coordinate descent.", "tests": M2_TESTS},
                {"id": "m3", "title": "The path", "description": "From an empty suitcase to a full one.", "tests": M3_TESTS},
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
