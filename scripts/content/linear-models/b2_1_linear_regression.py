"""
Generates B2.1 "Linear Regression" (topics as in ISLP Ch. 3 and MML Ch. 9, written in our own words).

Run from the repo root:
    python3 scripts/content/linear-models/b2_1_linear_regression.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "linear-models", "chapters", "01-linear-regression.json")
PURPLE, ORANGE, GREY, DARK, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#330C2F", "#3B82F6"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def line(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    return sxy, sxx, sxy / sxx, my - sxy / sxx * mx


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
X1, Y1 = [1, 2, 3], [2, 3, 7]
assert line(X1, Y1) == (5, 2, 2.5, -1)
R1 = [y - (2.5 * x - 1) for x, y in zip(X1, Y1)]
assert R1 == [0.5, -1, 0.5] and sum(R1) == 0 and sum(r * x for r, x in zip(R1, X1)) == 0 and sum(r * r for r in R1) == 1.5
# normal equations for the same data
assert sum(X1) == 6 and sum(x * x for x in X1) == 14 and sum(Y1) == 12 and sum(x * y for x, y in zip(X1, Y1)) == 29
assert 3 * -1 + 6 * 2.5 == 12 and 6 * -1 + 14 * 2.5 == 29
assert sum((y - 4) ** 2 for y in Y1) == 14            # loss along w: 14 - 10w + 2w^2
assert 14 - 10 * 2.5 + 2 * 2.5**2 == 1.5
X2, Y2 = [0, 2, 4], [2, 3, 10]
assert line(X2, Y2) == (16, 8, 2, 1)
# projection picture: feature (2,1), target (1,3)
assert 2 * 1 + 1 * 3 == 5 and 2 * 2 + 1 == 5 and (1 - 2) * 2 + (3 - 1) * 1 == 0
_p = [[1, 4.6], [1.5, 4.0], [2, 3.9], [2.6, 3.3], [3, 3.2], [3.6, 2.6], [4, 2.5], [4.7, 1.8], [5, 1.8]]
assert 4.8 < line([a for a, _ in _p], [b for _, b in _p])[3] < 5.8      # the slider for b ends at 6
assert 90 - 2 * 25 + 8 == 48 and 90 - 2 * 50 == -10 and 90 - 2 * 20 + 8 == 58
assert 12 - (1 + 2 * 4) == 3 and 5 + 3 * 4 == 17 and 10 - 2 * 3 == 4 and 4 / math.sqrt(64) == 0.5 and 11 - 2 * 4 == 3

TRACE_CODE = """x = [0, 2, 4]
y = [2, 3, 10]
mx = sum(x) / 3
my = sum(y) / 3
sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
sxx = sum((a - mx)**2 for a in x)
w = sxy / sxx
b = my - w * mx"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {a: (list(c) if isinstance(c, list) else c) for a, c in ns.items() if a != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[6]["vars"]["w"] == 2.0 and TRACE[7]["vars"]["b"] == 1.0
for step, note in zip(TRACE, [
        "Hours of sunshine.", "Glasses of lemon tea sold.", "The mean of x.", "The mean of y.",
        "Do x and y move together? (−2)(−3) + 0 + 2 · 5 = 16.",
        "How much does x vary? 4 + 0 + 4 = 8.",
        "The slope: 2 more glasses per hour of sunshine.",
        "The line passes through the point of the means, (2, 5)."]):
    step["note"] = note

CODE_CONF = """import random
random.seed(5)

days = []
for _ in range(400):
    temp = random.uniform(10, 35)
    umbrellas = 40 - temp + random.gauss(0, 4)         # cold days are also rainy days
    cups = 90 - 2 * temp + random.gauss(0, 5)          # umbrellas play NO role here!
    days.append((temp, umbrellas, cups))
temp, umb, cups = zip(*days)

def cov(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / len(a)

alone = cov(umb, cups) / cov(umb, umb)
print(f'only umbrellas in the model:  {alone:+.2f} cups per umbrella')

# both features: solve the 2 x 2 normal equations
a, b, d = cov(temp, temp), cov(temp, umb), cov(umb, umb)
p, q = cov(temp, cups), cov(umb, cups)
det = a * d - b * b
w_temp, w_umb = (p * d - b * q) / det, (a * q - b * p) / det
print(f'both features in the model:   {w_umb:+.2f} cups per umbrella, {w_temp:+.2f} cups per degree')"""

CODE_SE = """import random
random.seed(1)

def slope(low, high, n=20):             # true slope: -2
    x = [random.uniform(low, high) for _ in range(n)]
    y = [90 - 2 * a + random.gauss(0, 5) for a in x]
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / sxx

print('temperatures   average slope   middle 95% of the slopes')
for low, high in [(24, 26), (20, 30), (10, 40)]:
    s = sorted(slope(low, high) for _ in range(2000))
    print(f'{low} to {high}       {sum(s) / 2000:>12.2f}   from {s[50]:>6.2f} to {s[-51]:>5.2f}')"""

OUT_CONF, OUT_SE = run(CODE_CONF), run(CODE_SE)
print(OUT_CONF, OUT_SE, sep="\n")
_a = float(OUT_CONF.split("\n")[0].split()[5])
_b = OUT_CONF.split("\n")[1].split()
assert _a > 1 and abs(float(_b[5])) < 0.15 and abs(float(_b[9]) + 2) < 0.15

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np

# X is always a 2D array: one row per example, one column per feature


def design(X):
    # TODO: put a column of ones in FRONT of X, for the intercept
    pass


def fit(X, y):
    # TODO: solve the normal equations A^T A w = A^T y with A = design(X) and np.linalg.solve.
    # Return the weights: [intercept, w1, w2, ...]
    pass


def predict(w, X):
    # TODO
    pass


def standard_errors(X, y):
    # TODO: s2 = (sum of squared residuals) / (n - number of weights, with the intercept)
    # The standard errors are the roots of the diagonal of s2 * (A^T A)^(-1).
    pass


def one_hot(labels):
    # TODO: sort the different labels, and make one 0/1 column for each EXCEPT the first one.
    # Return (matrix, list of the column names).
    pass


def slope_alone_and_together(X, y, j):
    # TODO: the slope of feature j if it's the only feature, and its slope with all features in the model
    pass


rng = np.random.default_rng(0)
n = 200
temp = rng.uniform(10, 35, n)
umbrellas = 40 - temp + rng.normal(0, 4, n)                   # does not influence the sales!
weekday = rng.choice(["Mon-Thu", "Fri", "Weekend"], n)
cups = 90 - 2 * temp + 8 * (weekday == "Weekend") + rng.normal(0, 5, n)

X = np.column_stack([temp, umbrellas])
print("umbrellas, alone and together with temperature:", slope_alone_and_together(X, cups, 1))
encoded = one_hot(weekday)
if encoded:
    X = np.column_stack([X, encoded[0]])
    w, se = fit(X, cups), standard_errors(X, cups)
    for name, a, b in zip(["intercept", "temp", "umbrellas"] + encoded[1], w, se):
        print(f"{name:<10} {a:>7.2f}  +/- {2 * b:.2f}")
'''
M1_TESTS = """import numpy as np
_d = design([[1.0], [2.0], [3.0]])
assert _d is not None, 'design returns nothing yet'
assert np.allclose(_d, [[1, 1], [1, 2], [1, 3]]), 'the column of ones comes first'
_w = fit([[1.0], [2.0], [3.0]], [2.0, 3.0, 7.0])
assert _w is not None, 'fit returns nothing yet'
assert np.allclose(_w, [-1, 2.5]), 'intercept first, then the slope'
_p = predict(np.array([-1.0, 2.5]), [[2.0], [4.0]])
assert _p is not None, 'predict returns nothing yet'
assert np.allclose(_p, [4, 9])
_r = np.random.default_rng(0)
_X, _y = _r.normal(size=(30, 4)), _r.normal(size=30)
_w = fit(_X, _y)
_res = _y - predict(_w, _X)
assert np.shape(_w) == (5,) and abs(_res.sum()) < 1e-9 and np.allclose(_X.T @ _res, 0, atol=1e-9), 'the residuals must be perpendicular to every column'"""
M2_TESTS = """import numpy as np
_s = standard_errors([[0.0], [2.0], [4.0]], [2.0, 3.0, 10.0])
assert _s is not None, 'standard_errors returns nothing yet'
assert np.allclose(_s, [np.sqrt(6 * (1 / 3 + 4 / 8)), np.sqrt(6 / 8)]), 'the residuals are 1, -2, 1, so s2 = 6 / (3 - 2) = 6'
_r = np.random.default_rng(1)
_X = _r.normal(size=(50, 2))
_slopes = [fit(_X, 1 + _X @ np.array([2.0, 0.0]) + _r.normal(0, 3, 50)) for _ in range(1500)]
_est = np.mean([standard_errors(_X, 1 + _X @ np.array([2.0, 0.0]) + _r.normal(0, 3, 50)) for _ in range(300)], axis=0)
assert np.allclose(_est, np.std(_slopes, axis=0), rtol=0.12), 'the standard errors should match the real spread of the weights'"""
M3_TESTS = """import numpy as np
_o = one_hot(['b', 'a', 'c', 'a'])
assert _o is not None, 'one_hot returns nothing yet'
assert list(_o[1]) == ['b', 'c'], 'the first label in sorted order is the reference and gets no column'
assert np.allclose(_o[0], [[1, 0], [0, 0], [0, 1], [0, 0]])
_y = np.array([5.0, 1.0, 9.0, 3.0])
assert np.allclose(fit(_o[0], _y), [2, 3, 7]), 'intercept = mean of the reference group, weights = differences to it'
_r = np.random.default_rng(2)
_a = _r.normal(size=300)
_X = np.column_stack([_a, _a + _r.normal(0, 0.5, 300)])
_t = 4 * _a + _r.normal(0, 0.1, 300)
_q = slope_alone_and_together(_X, _t, 1)
assert _q is not None, 'slope_alone_and_together returns nothing yet'
assert 2.5 < _q[0] < 3.7 and abs(_q[1]) < 0.1, 'alone, the second feature looks important. Together with the first, it is not'
_q = slope_alone_and_together(_X, _t, 0)
assert abs(_q[0] - 4) < 0.1 and abs(_q[1] - 4) < 0.1, 'weight 0 is the intercept, so feature j has the weight j + 1'"""
_ns = {}
_sol = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "01-linear-regression.apply.py"), encoding="utf-8").read()
exec(_sol, _ns)
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)
print(run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("rng = np.random"):]))

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "lm-linear-regression",
    "slug": "01-linear-regression",
    "title": "Linear Regression",
    "glossary": [
        {"term": "linear model", "definition": "A weighted sum of the features plus a constant: $\\hat y = \\mathbf{w}^T\\mathbf{x} + b$."},
        {"term": "weight", "definition": "How much the prediction changes if this feature grows by 1 and all the others stay the same. Also called coefficient."},
        {"term": "intercept", "definition": "The constant $b$: the prediction when all features are 0."},
        {"term": "least squares", "definition": "Choosing the weights with the smallest sum of squared errors."},
        {"term": "normal equations", "definition": "$X^TX\\mathbf{w} = X^T\\mathbf{y}$: the linear equations whose solution are the least-squares weights."},
        {"term": "confounder", "definition": "A third quantity that influences both the feature and the target, and so creates a misleading relationship."},
        {"term": "collinearity", "definition": "Features that nearly repeat each other. Their separate weights become unstable."},
        {"term": "one-hot encoding", "definition": "Turning a category into columns of zeros and ones."},
        {"term": "standard error of a weight", "definition": "How much the weight would typically change with another sample of the same size."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "One More Degree",
                 "content": "\"If tomorrow is one degree warmer, how many cups fewer will I sell?\"\n\nMeena's question sounds simple. Her niece could answer with a complicated model that nobody understands. Instead, she opens the notebook, draws a point for every day (temperature to the right, cups upwards), and lays a ruler through the cloud of points.\n\n\"About two,\" she says. \"Two cups fewer per degree.\"\n\nA line with a slope: that's **linear regression**, more than 200 years old and still the first model to try for almost every problem with numbers. In A2.5 you saw that it's a projection. In B1.4 you saw that it's maximum likelihood. Now we use it as a tool: with several features, with categories, and with the question of how far its answers can be trusted."},
                {"id": "u-model", "type": "callout",
                 "data": {"variant": "definition", "label": "The model",
                          "body": "A **[[linear model]]** predicts with a weighted sum:\n\n$$\\hat y = w_1x_1 + w_2x_2 + \\dots + w_dx_d + b = \\mathbf{w}^T\\mathbf{x} + b.$$\n\n- Each **[[weight]]** $w_j$ says how the prediction changes if $x_j$ grows by 1 **and all other features stay the same**.\n- The **[[intercept]]** $b$ is the prediction when all features are 0.\n\nExample: $\\hat y = 90 - 2\\,T + 8\\,W$, with the temperature $T$ and $W = 1$ at the weekend (otherwise 0). Each degree costs 2 cups, and the weekend brings 8 more. At 25 degrees on a Sunday: $90 - 50 + 8 = 48$ cups."}},
                {"id": "u-viz-fit", "type": "visualizer", "title": "Lay the ruler yourself",
                 "data": {"lens": "scatter-fit", "visualizerData": {
                     "points": [[1, 4.6], [1.5, 4.0], [2, 3.9], [2.6, 3.3], [3, 3.2], [3.6, 2.6], [4, 2.5], [4.7, 1.8], [5, 1.8]], "fit": "linear", "showResiduals": True, "draggablePoints": True,
                     "manualLine": {"enabled": True, "w": -0.2, "b": 4},
                     "instructions": "The temperature goes to the right (scaled), and the cups upwards. Move your own line with the two sliders, and try to reach the smallest possible MSE. The vertical distances are the residuals. Then compare with the optimal line."}}},
                {"id": "u-ls", "type": "callout",
                 "data": {"variant": "theorem", "label": "The best line for one feature",
                          "body": "**[[least squares]]** chooses $w$ and $b$ so that the sum of the squared errors is as small as possible. For a single feature, the solution is\n\n$$w = \\frac{\\sum_i (x_i - \\bar x)(y_i - \\bar y)}{\\sum_i (x_i - \\bar x)^2}, \\qquad b = \\bar y - w\\bar x.$$\n\nOn top: do $x$ and $y$ move together? Below: how much does $x$ vary? So $w$ is the covariance divided by the variance of $x$ (A5.6).\n\nThe second formula says that the line always passes through the point of the means, $(\\bar x, \\bar y)$.",
                          "proof": "Set the derivative of $\\sum_i (y_i - wx_i - b)^2$ with respect to $b$ to 0: $\\sum_i (y_i - wx_i - b) = 0$, which gives $b = \\bar y - w\\bar x$. Put this in, and the sum becomes $\\sum_i \\big((y_i - \\bar y) - w(x_i - \\bar x)\\big)^2$. The derivative with respect to $w$ is 0 for the $w$ above."}},
                {"id": "u-we", "type": "worked-example", "title": "Three points, one line",
                 "data": [
                     {"label": "Data and means", "content": "The points are $(1, 2)$, $(2, 3)$ and $(3, 7)$. The means are $\\bar x = 2$ and $\\bar y = 4$."},
                     {"label": "Slope", "content": "On top: $(-1)(-2) + 0 \\cdot (-1) + 1 \\cdot 3 = 5$. Below: $1 + 0 + 1 = 2$. So $w = 2.5$."},
                     {"label": "Intercept", "content": "$b = 4 - 2.5 \\cdot 2 = -1$. The line is $\\hat y = 2.5x - 1$."},
                     {"label": "Residuals", "content": "The predictions are $1.5$, $4$ and $6.5$, so the errors $y - \\hat y$ are $0.5$, $-1$ and $0.5$. They add up to 0."}],
                 "meta": {"insight": "With an intercept, the errors of the least-squares line always add up to 0."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: sunshine and lemon tea",
                 "data": {"steps": [
                     {"content": "Hours of sunshine: 0, 2, 4. Glasses of lemon tea: 2, 3, 10. The means are 2 and 5."},
                     {"blank": True, "prompt": "The numerator $(-2)(-3) + 0 \\cdot (-2) + 2 \\cdot 5$ is $\\;?$", "format": "numeric", "answer": "16"},
                     {"blank": True, "prompt": "The denominator is $4 + 0 + 4 = 8$, so $w = \\;?$", "format": "numeric", "answer": "2"},
                     {"blank": True, "prompt": "$b = 5 - w \\cdot 2 = \\;?$", "format": "numeric", "answer": "1"}],
                     "explanation": "$\\hat y = 2x + 1$: one glass without sunshine, and two more for every hour."}},
                {"id": "u-matrix", "type": "callout",
                 "data": {"variant": "theorem", "label": "Any number of features: the normal equations",
                          "body": "Write all the examples as rows of a matrix $X$, with a first column of ones for the intercept. Then all predictions together are $X\\mathbf{w}$. The best weights solve the **[[normal equations]]**\n\n$$X^TX\\,\\mathbf{w} = X^T\\mathbf{y}.$$\n\nFor the three points above, $X^TX = \\begin{pmatrix} 3 & 6 \\\\ 6 & 14 \\end{pmatrix}$ and $X^T\\mathbf{y} = \\begin{pmatrix} 12 \\\\ 29 \\end{pmatrix}$. The solution is $b = -1$ and $w = 2.5$, as before. The method stays the same for 1 or 100 features.",
                          "proof": "The loss is $\\lVert\\mathbf{y} - X\\mathbf{w}\\rVert^2$. Its gradient is $-2X^T(\\mathbf{y} - X\\mathbf{w})$ (A4.6). Set it to $\\mathbf{0}$ and rearrange. The Hessian $2X^TX$ has no negative eigenvalues, so the loss is convex (A6.5), and every solution is a global minimum."}},
                {"id": "u-viz-loss", "type": "visualizer", "title": "The loss as a function of the slope",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 5, "label": "slope w"},
                     "y": {"min": 0, "max": 15, "label": "sum of squared errors"},
                     "params": [{"name": "w", "min": 0, "max": 5, "step": 0.1, "value": 1, "label": "your slope"}],
                     "functions": [{"expr": "14 - 10*x + 2*x^2", "label": "loss (best intercept for each slope)", "color": PURPLE}],
                     "points": [{"x": "w", "y": "14 - 10*w + 2*w^2", "label": "you", "color": ORANGE}, {"x": "2.5", "y": "1.5", "label": "minimum", "color": GREY}],
                     "instructions": "These are the three points from the example. The loss is a parabola with a single minimum at $w = 2.5$. There, the sum is $1.5$, and not 0, because no line passes through all three points. Since the bowl has only one bottom, everybody who uses least squares on this data gets the same line."}}},
                {"id": "u-geo", "type": "callout",
                 "data": {"variant": "key-idea", "label": "The geometric view: a shadow",
                          "body": "Look at the *columns* instead of the rows. With $N$ examples, the target $\\mathbf{y}$ is one arrow in $N$ dimensions, and so is every feature. All possible predictions $X\\mathbf{w}$ form a plane, the span of the columns.\n\nUsually, $\\mathbf{y}$ doesn't lie in this plane. The best prediction $\\hat{\\mathbf{y}}$ is the closest point in it: the **orthogonal projection** (A2.5). So the residual is perpendicular to every column:\n\n$$X^T(\\mathbf{y} - \\hat{\\mathbf{y}}) = \\mathbf{0}.$$\n\nThat's just another way of writing the normal equations. In words: **there's nothing left in the errors that these features could still explain linearly.**"}},
                {"id": "u-viz-geo", "type": "visualizer", "title": "Two examples, one feature x = (2, 1), target y = (1, 3), no intercept",
                 "data": {"lens": "geometry", "visualizerData": {
                     "range": {"x": [-1, 4], "y": [-1, 4]}, "lines": [{"m": 0.5, "c": 0, "color": PURPLE}],
                     "vectors": [{"x": 1, "y": 3, "label": "y", "color": DARK, "width": 3}, {"x": 2, "y": 1, "label": "ŷ = 1·x", "color": PURPLE, "width": 3}],
                     "segments": [{"from": [2, 1], "to": [1, 3], "color": ORANGE, "dashed": True, "label": "residual"}]}}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "On days with more umbrellas in the street, Meena sells more hot chai. Cold days are both rainy and good for chai. You put umbrellas *and* temperature into one linear model. What happens to the weight of the umbrellas?",
                 "data": {"options": ["It stays the same", "It gets larger", "It gets close to 0", "The model can't be computed"],
                          "answer": "It gets close to 0.",
                          "explanation": "The weight now answers another question: do more umbrellas mean more cups *at the same temperature*? No. The umbrellas were only a sign of cold weather. You can check this in the code of the next stage."}},
                {"id": "u-conf", "type": "callout",
                 "data": {"variant": "key-idea", "label": "\"All other features stay the same\"",
                          "body": "This is the most important phrase of the chapter. A weight always depends on **which other features are in the model**.\n\nThe temperature is a **[[confounder]]**: it influences the umbrellas *and* the sales. Without it, the umbrellas get the credit for its effect. With it, the credit goes where it belongs.\n\nBut a model can only take into account what you give it. A confounder that nobody measured remains invisible. That's why weights show relationships, not causes (B1.1)."}},
                {"id": "u-cat", "type": "callout",
                 "data": {"variant": "definition", "label": "Categories: one-hot encoding",
                          "body": "\"Monday\", \"Friday\" and \"Sunday\" aren't numbers. Coding them as 1, 5, 7 would claim that Sunday is seven times Monday. Instead, use a column of zeros and ones for each category: **[[one-hot encoding]]**.\n\nWith an intercept, leave out **one** category. It becomes the reference. For 3 categories, you need 2 columns:\n\n- The intercept is the level of the reference (with all other features at 0).\n- Each weight is the *difference* from the reference.\n\nWhy leave one out? All columns together would add up to the column of ones. Then the features repeat each other, and infinitely many weights give the same predictions."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "A model says $\\hat y = 1 + 2x$. At $x = 4$, the true value is 12. What is the residual $y - \\hat y$?",
                          "format": "numeric", "answer": "3", "tolerance": 0.001,
                          "explanation": "The prediction is 9, so $12 - 9 = 3$. The model predicted too little."}},
                {"id": "u-se", "type": "callout",
                 "data": {"variant": "theorem", "label": "How exact is a weight?",
                          "body": "With other days in the notebook, the slope would come out a little different. The **[[standard error of a weight]]** says how much. For one feature and noise with the standard deviation $\\sigma$:\n\n$$\\text{SE}(w) = \\frac{\\sigma}{\\sqrt{\\sum_i (x_i - \\bar x)^2}}.$$\n\nIt becomes small with little noise, many examples, and **widely spread** $x$ values. Whoever only measures between 24 and 26 degrees learns hardly anything about the effect of temperature.\n\nRule of thumb: $w \\pm 2\\,\\text{SE}$ is a 95% interval. For $w = -2$ and $\\text{SE} = 0.25$, that's $-2.5$ to $-1.5$. Zero isn't in it, so the effect is clearly visible in the data."}},
                {"id": "u-counter", "type": "counterexample", "title": "The largest weight isn't the most important feature",
                 "meta": {"misconception": "Feature A has the weight 500, and feature B has 0.3. So A matters much more.",
                          "correction": "Weights depend on the *unit*. If you measure a distance in kilometres instead of metres, its weight becomes 1,000 times as large, and the predictions stay exactly the same. To compare weights, first scale all features to a standard deviation of 1. Even then, be careful: features that are strongly related share their effect in a rather arbitrary way."}},
                {"id": "u-pitfall-col", "type": "pitfall",
                 "meta": {"misconception": "More features never hurt. If two of them say the same thing, all the better.",
                          "correction": "Take the temperature in Celsius *and* in Fahrenheit. The second is an exact function of the first, so $X^TX$ can't be inverted, and there's no unique solution. If two features are only *nearly* the same ([[collinearity]]), there's a solution, but it's shaky: one weight may be $+50$ and the other $-48$, and with a few other days it's the other way round. The *predictions* are often still fine. The single weights are worthless. Drop one of the features, or use ridge (B2.4)."}},
                {"id": "u-viz-ext", "type": "visualizer", "title": "Beyond the data, the line is only a guess",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 55, "label": "temperature"},
                     "y": {"min": -20, "max": 95, "label": "cups"},
                     "params": [{"name": "t", "min": 0, "max": 55, "step": 1, "value": 25, "label": "temperature"}],
                     "functions": [{"expr": "90 - 2*x", "label": "linear model", "color": PURPLE},
                                   {"expr": "10 + 70/(1 + exp((x - 22.5)/8.5))", "label": "what could really happen", "color": GREY, "dashed": True}],
                     "points": [{"x": "t", "y": "90 - 2*t", "label": "prediction", "color": ORANGE}, {"x": "15", "y": "60", "label": "data from here", "color": BLUE}, {"x": "35", "y": "20", "label": "to here", "color": BLUE}],
                     "instructions": "Meena's data covers 15 to 35 degrees (blue points). In this range, the line and the dashed curve hardly differ, so the data can't tell them apart. At 50 degrees, the line predicts −10 cups! Inside the range of the data, a linear model is often excellent. Outside, nobody has checked it."}}},
                {"id": "u-check", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Look at the residuals",
                          "body": "After fitting, plot the residuals against the prediction. If all is well, you see a shapeless cloud around 0. Patterns are messages:\n\n- **An arc:** the relationship is curved. Add $x^2$ or other features (B2.3).\n- **A funnel** that opens to one side: the noise isn't equal everywhere. The weights are still fine on average, but the simple standard errors are wrong. Predicting $\\ln y$ often helps.\n- **Waves over time:** neighbouring days are related. The standard errors come out too small.\n- **A single point far away:** check whether it's a mistake. One extreme point can turn the whole line (B1.5).\n\nThe residuals *don't* have to be normally distributed for the line to be useful. This only matters for exact intervals with few data."}},
                {"id": "u-pitfall-inv", "type": "pitfall",
                 "meta": {"misconception": "In code, I compute $\\mathbf{w} = (X^TX)^{-1}X^T\\mathbf{y}$ with `np.linalg.inv`.",
                          "correction": "The formula is right on paper, but in the computer it's slower and less exact than solving the equations directly: use `np.linalg.solve`. Even better is `np.linalg.lstsq` or scikit-learn. They work with an orthogonal decomposition of $X$ (A2.5, A3.5) and also cope with columns that nearly repeat each other."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "What else is behind least squares",
                 "content": "**Standard errors for many features.** With $s^2 = \\frac{\\text{sum of squared residuals}}{n - p}$, where $p$ counts all weights including the intercept, the variances of the weights are on the diagonal of\n\n$$s^2\\,(X^TX)^{-1}.$$\n\nWhy $n - p$? With $p$ weights, the model can already fit $p$ points exactly. Only the remaining $n - p$ carry information about the noise.\n\n**Gauss–Markov.** If the errors have mean 0, equal variance and no correlation, then least squares has the smallest variance among *all* linear unbiased methods. No normal distribution is needed. But the theorem only speaks about *unbiased* methods. With a little bias, you can often do better (B1.3): that's ridge regression.\n\n**Partialling out.** Here's a beautiful way to understand \"all other features stay the same\". First, predict the umbrellas from the temperature and keep the residuals. Then predict the cups from the temperature and keep those residuals too. The slope between the two sets of residuals is *exactly* the weight of the umbrellas in the joint model. This is known as the Frisch–Waugh–Lovell theorem.\n\n**More features than examples.** If $p > n$, there are infinitely many weights with a training error of 0. Then you need regularization to choose one of them.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**The first model for every problem.** It's trained in milliseconds and has no settings to tune. If your neural network isn't clearly better, take the line.\n\n**When reasons count.** Banks, doctors and authorities must explain decisions. \"Each year of age adds 0.4\" is an explanation, and a deep network has none that simple.\n\n**The building block of neural networks.** Every layer computes $W\\mathbf{x} + \\mathbf{b}$, followed by a simple nonlinear function (C1.2). Without this function, a hundred layers would again be only one linear regression.\n\n**Linear probes.** Researchers train a linear model on the inner values of a large network to find out what it has stored there. If a simple line can read something out, it's there.\n\n**\"Linear\" means linear in the weights.** $\\hat y = w_1x + w_2x^2 + w_3\\sin x$ is still linear regression, with new features. The next chapters use this trick."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "A linear model is a weighted sum of the features plus an intercept.",
                     "Least squares has a unique solution unless features repeat each other: solve the normal equations.",
                     "Geometrically, the prediction is the projection of the target onto the span of the features.",
                     "A weight tells the effect of a feature while all the others in the model stay the same.",
                     "Categories become 0/1 columns, with one category as the reference.",
                     "Weights are estimates. Their standard error shrinks with more and wider-spread data.",
                     "Look at the residuals, and don't trust the line outside the range of the data."],
                     "formulas": ["\\hat y = \\mathbf{w}^T\\mathbf{x} + b",
                                  "w = \\frac{\\sum_i (x_i - \\bar x)(y_i - \\bar y)}{\\sum_i (x_i - \\bar x)^2}",
                                  "b = \\bar y - w\\bar x",
                                  "X^TX\\,\\mathbf{w} = X^T\\mathbf{y}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "The line for sunshine and lemon tea",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 6, "variable": "w", "answer": "2.0"},
                                      {"atStep": 7, "variable": "b", "answer": "1.0"}]}},
                {"id": "r-code-conf", "type": "runnable-code", "title": "Do umbrellas sell chai?",
                 "data": {"code": CODE_CONF, "editable": True, "packages": [], "expectedOutput": OUT_CONF}},
                {"id": "r-code-se", "type": "runnable-code", "title": "Why the spread of x matters",
                 "data": {"code": CODE_SE, "editable": True, "packages": [], "expectedOutput": OUT_SE}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["A model for house prices has a feature \"district\" with the values 1, 2, 3 and 4.",
                                    "District 1 is the city centre, 2 is the harbour, 3 is the airport, 4 is the forest.",
                                    "The weight is $-20{,}000$, so each district further costs 20,000 less.",
                                    "The forest is therefore 60,000 cheaper than the centre."],
                          "errorLine": 2,
                          "explanation": "The numbers are only names. With one weight, the model is forced to put the districts at equal distances on a line, in the order in which somebody happened to number them. Use one-hot encoding: three columns, with the centre as the reference."}},
                {"id": "r-matching", "type": "matching", "title": "Match the picture of the residuals to the message",
                 "data": {"left": ["A shapeless cloud around 0", "An arc", "A funnel", "Waves over time", "One point far away from all the others"],
                          "right": ["All fine", "The relationship is curved", "The noise isn't equal everywhere", "Neighbouring examples are related", "Check for a mistake in the data"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Two minutes with this plot often teach you more than the $R^2$."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "What does a weight mean?", "back": "The change of the prediction if this feature grows by 1 and all the others stay the same."},
                     {"front": "Through which point does the least-squares line always pass?", "back": "The point of the means, $(\\bar x, \\bar y)$."},
                     {"front": "Normal equations", "back": "$X^TX\\mathbf{w} = X^T\\mathbf{y}$."},
                     {"front": "What is the residual vector perpendicular to?", "back": "To every column of $X$."},
                     {"front": "4 categories and an intercept: how many columns?", "back": "3. The fourth is the reference."},
                     {"front": "Confounder", "back": "Influences the feature and the target, and creates a misleading relationship."},
                     {"front": "What makes a slope more exact?", "back": "Less noise, more examples, and more widely spread $x$ values."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain why the weight of the umbrellas disappears as soon as the temperature is in the model.",
                          "minChars": 80,
                          "modelAnswer": "Cold days bring both umbrellas and thirst for hot chai. If the model only knows the umbrellas, it uses them as a sign of cold weather, so they get a large weight. If it also knows the temperature, the question becomes: do more umbrellas mean more sales on days that are equally cold? They don't, so the weight goes to about 0. The umbrellas never sold a single cup.",
                          "rubric": ["Temperature influences both", "Alone, umbrellas stand in for the cold", "Together, the weight means: at the same temperature"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "A model for rents: $\\hat y = 3000 + 200 \\cdot \\text{area} + 5000 \\cdot \\text{balcony} - 1500 \\cdot \\text{distance to the station in km}$. What rent does it predict for 50 m² with a balcony, 2 km from the station? What does the weight 200 mean?",
                 "solution": "$3000 + 10000 + 5000 - 3000 = 15000$. The weight says: of two flats that are equal in balcony and distance, the one that's 1 m² larger costs 200 more. It doesn't say that building an extra square metre would bring exactly 200, because larger flats may also differ in ways that aren't in the model."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "A study finds that people with more books at home earn more. Someone concludes: \"Let's give everybody 100 books.\" What would you ask, and what would you add to the regression?",
                 "solution": "Ask which other quantities influence both: the parents' education and income, or one's own education. Put them into the model, and look at what's left of the weight of the books. Even if something is left, there may be confounders nobody measured. Only an experiment can really show what giving away books does."},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "A slope is $0.8$ with the standard error $0.5$. A second study with four times as many examples finds $0.8$ again. What can you say in each case about whether there's an effect at all?",
                 "solution": "First study: $0.8 \\pm 1.0$, so from $-0.2$ to $1.8$. Zero is inside, so the data is compatible with \"no effect\" (which doesn't prove that there's none). With four times the examples, the standard error halves to $0.25$: $0.8 \\pm 0.5$, so from $0.3$ to $1.3$. Now zero is outside."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "The model is $\\hat y = 5 + 3x$. What does it predict for $x = 4$?",
                     "answer": "17", "tolerance": 0.001, "hint": "Put 4 in."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "$\\sum (x_i - \\bar x)(y_i - \\bar y) = 10$ and $\\sum (x_i - \\bar x)^2 = 5$. What is the slope?",
                     "answer": "2", "tolerance": 0.001, "hint": "Divide the first by the second."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "$\\bar x = 3$, $\\bar y = 10$, and the slope is 2. What is the intercept?",
                     "answer": "4", "tolerance": 0.001, "hint": "$b = \\bar y - w\\bar x$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "You encode the 7 weekdays, and the model has an intercept. How many 0/1 columns do you need?",
                     "answer": "6", "tolerance": 0.001, "hint": "One day is the reference."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "The noise has $\\sigma = 4$, and $\\sum (x_i - \\bar x)^2 = 64$. What is the standard error of the slope?",
                     "answer": "0.5", "tolerance": 0.001, "hint": "$\\frac{4}{\\sqrt{64}}$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `best_line(x, y)`: return `(w, b)` of the least-squares line for one feature, both rounded to 3 decimals. Don't use NumPy.",
                     "initialCode": "def best_line(x, y):\n    # TODO\n    pass\n\nprint(best_line([1, 2, 3], [2, 3, 7]))",
                     "solution": "def best_line(x, y):\n    mx, my = sum(x) / len(x), sum(y) / len(y)\n    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))\n    sxx = sum((a - mx) ** 2 for a in x)\n    w = sxy / sxx\n    return round(w, 3), round(my - w * mx, 3)\n\nprint(best_line([1, 2, 3], [2, 3, 7]))",
                     "expected": "(2.5, -1.0)",
                     "tests": "assert tuple(best_line([1, 2, 3], [2, 3, 7])) == (2.5, -1)\nassert tuple(best_line([0, 2, 4], [2, 3, 10])) == (2, 1)\nassert tuple(best_line([1, 2, 3, 4], [5, 5, 5, 5])) == (0, 5), 'a flat line'\nassert tuple(best_line([0, 1, 3], [1, 0, 4])) == (1.143, 0.143), 'round only at the end'",
                     "hints": ["First the two means, then the two sums."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `funnel(pred, resid)`: is the noise larger for large predictions? Sort the examples by prediction, cut them into a lower and an upper half (with an odd number, leave out the middle one), and return the mean absolute residual of the upper half divided by that of the lower half, rounded to 2 decimals.",
                     "initialCode": "def funnel(pred, resid):\n    # TODO\n    pass\n\nprint(funnel([10, 20, 30, 40], [1, -1, 3, -5]))",
                     "solution": "def funnel(pred, resid):\n    ordered = [abs(r) for _, r in sorted(zip(pred, resid))]\n    half = len(ordered) // 2\n    return round(sum(ordered[-half:]) / sum(ordered[:half]), 2)\n\nprint(funnel([10, 20, 30, 40], [1, -1, 3, -5]))",
                     "expected": "4.0",
                     "tests": "assert funnel([10, 20, 30, 40], [1, -1, 3, -5]) == 4\nassert funnel([40, 10, 30, 20], [-5, 1, 3, -1]) == 4, 'sort by prediction, and keep each residual with its prediction'\nassert funnel([1, 2, 3], [2, 100, 2]) == 1, 'with an odd number, leave out the middle one'\nassert funnel([1, 2], [4, 1]) == 0.25",
                     "hints": ["`sorted(zip(pred, resid))` keeps the pairs together."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "You change a feature from metres to kilometres. What happens to the predictions of the newly fitted model?",
                     "options": ["They become 1,000 times larger", "They stay the same", "They become less exact", "They can't be computed any more"], "correctAnswer": 1,
                     "explanation": "The weight becomes 1,000 times as large and makes up for the change exactly."},
                    {"id": "pcon-2", "question": "Two features are nearly identical. What's the main problem?",
                     "options": ["The predictions are always bad", "The training takes hours", "The $R^2$ becomes negative", "Their single weights are unstable and hard to interpret"], "correctAnswer": 3,
                     "explanation": "The model can't tell which of the two deserves the credit."},
                    {"id": "pcon-3", "question": "Which of these is **not** a linear regression?",
                     "options": ["$\\hat y = b + e^{wx}$", "$\\hat y = w_1x + w_2x^2 + b$", "$\\hat y = w_1\\ln x + b$", "$\\hat y = w_1x_1x_2 + b$"], "correctAnswer": 0,
                     "explanation": "\"Linear\" refers to the weights. In $e^{wx}$, the weight is inside a nonlinear function. The others only use new features."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? Select all.",
             "options": ["With an intercept, the residuals of the least-squares fit add up to 0", "The feature with the largest weight is always the most important one", "A weight can change completely when another feature is added", "Linear regression needs normally distributed features", "The least-squares prediction is a projection of the target onto the span of the columns"],
             "correctAnswer": [0, 2, 4],
             "explanation": "Weights depend on the units, and nothing is assumed about the distribution of the features."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "$\\sum (x_i - \\bar x)(y_i - \\bar y) = 12$ and $\\sum (x_i - \\bar x)^2 = 4$. What is the slope of the least-squares line?",
             "correctAnswer": "3", "tolerance": 0.001,
             "explanation": "$\\frac{12}{4} = 3$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "If a feature has a large weight, then changing this feature in reality will cause the target to change.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: the weight describes a relationship in the data. A confounder may be behind it, as with the umbrellas."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "$\\hat y = 90 - 2\\,T + 8\\,W$, with $W = 1$ at the weekend. What does the model predict for a Saturday with $T = 20$?",
             "correctAnswer": "58", "tolerance": 0.001,
             "explanation": "$90 - 40 + 8 = 58$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "Why does the residual vector have to be perpendicular to every feature column?",
             "options": ["Because the features are perpendicular to each other", "Because the residuals are normally distributed", "Because the intercept is 0", "Otherwise, changing the weight of this feature a little would make the error smaller"], "correctAnswer": 3,
             "explanation": "The closest point in a plane is reached exactly when the connecting line is perpendicular to the plane."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "$\\bar x = 4$, $\\bar y = 11$, and the slope is 2. What is the intercept?",
             "correctAnswer": "3", "tolerance": 0.001,
             "explanation": "$11 - 2 \\cdot 4 = 3$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "`np.linalg.solve` reports \"Singular matrix\". Why?",
             "code": "# columns: ones, is_mon, is_tue, ..., is_sun\nX = np.column_stack([np.ones(n), weekday_one_hot])   # 1 + 7 columns\nw = np.linalg.solve(X.T @ X, X.T @ y)",
             "options": ["There are too many examples", "The seven weekday columns add up to the column of ones, so the columns are linearly dependent; leave one weekday out", "`X.T @ y` has the wrong shape", "The weekdays must be numbers from 1 to 7"], "correctAnswer": 1,
             "explanation": "This is the \"dummy variable trap\". With one day as the reference, the solution is unique again."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "The residual plot shows a clear arc: positive on the left, negative in the middle, positive on the right. What do you do?",
             "options": ["Nothing, the mean of the residuals is 0", "Delete the points on the left and on the right", "The relationship is curved: add a feature such as $x^2$, or transform the data", "Collect more examples of the same kind"], "correctAnswer": 2,
             "explanation": "The line can't bend. More data would only show the same arc more clearly."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps of a careful linear regression.",
             "items": ["Look at the residuals", "Encode categories and build the matrix $X$ with a column of ones", "Interpret the weights with their standard errors", "Solve the normal equations"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Prepare, solve, check, and only then interpret."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"How do you interpret the coefficients of a linear regression, and what can go wrong?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["A coefficient is the change of the prediction for one more unit of the feature, with all other features in the model held fixed",
                               "Confounders that aren't in the model distort it, and it shows a relationship, not a cause",
                               "Its size depends on the unit, collinear features make it unstable, and it's an estimate with a standard error"],
             "explanation": "Meaning, confounding, and reliability."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Linear regression from scratch.** You'll build the tool, and then answer Meena's questions with it.\n\n1. `design`, `fit` and `predict`: the normal equations for any number of features.\n2. `standard_errors`: how exact are the weights? The test simulates 1,500 notebooks and compares.\n3. `one_hot` and `slope_alone_and_together`: use weekdays as a feature, and find out whether umbrellas really sell chai.\n\nIn the end, look at the table: which weights are clearly different from 0?",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "The normal equations", "description": "Fit and predict with any number of features.", "tests": M1_TESTS},
                {"id": "m2", "title": "How exact?", "description": "Standard errors of the weights.", "tests": M2_TESTS},
                {"id": "m3", "title": "Categories and confounders", "description": "One-hot encoding, alone and together.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
assert 3000 + 200 * 50 + 5000 - 1500 * 2 == 15000
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], _q["id"]

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
