"""
Generates A5.6 "Covariance, Correlation and Independence" (MML 6.4, written in our own words).

Run from the repo root:
    python3 scripts/content/probability/a5_6_covariance_correlation.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os
from fractions import Fraction as Fr

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "probability", "chapters", "06-covariance-correlation-independence.json")


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
# A5.3's joint table: X = cups of chai (1, 2), Y = samosas (0, 1, 2)
J = [[Fr(30, 100), Fr(15, 100), Fr(5, 100)], [Fr(10, 100), Fr(20, 100), Fr(20, 100)]]
CELLS = [(x, y, J[x - 1][y]) for x in (1, 2) for y in (0, 1, 2)]
EX, EY, EXY = (sum(f(x, y) * p for x, y, p in CELLS) for f in (lambda x, y: x, lambda x, y: y, lambda x, y: x * y))
assert (EX, EY, EXY) == (Fr(3, 2), Fr(85, 100), Fr(145, 100)) and EX * EY == Fr(1275, 1000) and EXY - EX * EY == Fr(175, 1000)
VX = sum(x * x * p for x, y, p in CELLS) - EX**2
VY = sum(y * y * p for x, y, p in CELLS) - EY**2
assert VX == Fr(1, 4) and VY == Fr(6275, 10000) and round(0.175 / math.sqrt(0.25 * 0.6275), 2) == 0.44
# five days: temperature and cups of chai
T, C = [10, 15, 20, 25, 30], [80, 70, 60, 55, 35]
S = np.cov(T, C)
assert sum(T) / 5 == 20 and sum(C) / 5 == 60 and sum((t - 20) * (c - 60) for t, c in zip(T, C)) == -525
assert np.allclose(S, [[62.5, -131.25], [-131.25, 287.5]]) and round(np.corrcoef(T, C)[0, 1], 3) == -0.979
assert round(math.sqrt(62.5), 2) == 7.91 and round(math.sqrt(287.5), 2) == 16.96
F = [1.8 * t + 32 for t in T]
assert np.isclose(np.cov(F, C)[0, 1], -236.25) and np.isclose(np.corrcoef(F, C)[0, 1], np.corrcoef(T, C)[0, 1])
# two stalls: sd 30 and 40
for rho, var in ((-0.5, 1300), (0, 2500), (1, 4900)):
    assert math.isclose(900 + 1600 + 2 * rho * 30 * 40, var)
assert round(math.sqrt(1300)) == 36 and math.sqrt(2500) == 50 and math.sqrt(4900) == 70
# zero correlation, full dependence
assert sum(Fr(x**3, 3) for x in (-1, 0, 1)) == 0 and Fr(1, 3) != Fr(1, 3) * Fr(1, 3)
PARABOLA = [[x / 2, (x / 2) ** 2] for x in range(-6, 7)]
assert abs(np.corrcoef(np.array(PARABOLA).T)[0, 1]) < 1e-12
# outlier demo: a shapeless cloud plus one far point
CLOUD = [[1, 2], [2, 1], [1, 1], [2, 2], [1.5, 2.5], [1.5, 0.5], [2.5, 1.5], [0.5, 1.5], [9, 9]]
assert abs(np.corrcoef(np.array(CLOUD[:-1], float).T)[0, 1]) < 1e-12 and round(np.corrcoef(np.array(CLOUD, float).T)[0, 1] ** 2, 2) == 0.89
# practice and quiz
assert 10 - 2 * 4 == 2 and 6 / (3 * 4) == 0.5 and 4 + 9 - 2 * 2 == 9 and 2 * 5 * 3 == 30
_w = np.array([1, -1])
assert _w @ np.array([[5, 2], [2, 9]]) @ _w == 10 and 14 - 12 == 2 and 10 + 5 - 2 * 3 == 9 and -12 / (4 * 5) == -0.6
assert np.linalg.det(np.array([[1, 3], [3, 4]])) < 0                                        # r-p2: impossible

TRACE_CODE = """xs, ys = [1, 2, 3], [1, 5, 6]
mx, my = sum(xs) / 3, sum(ys) / 3
products = [(x - mx) * (y - my) for x, y in zip(xs, ys)]
total = sum(products)
cov = total / (3 - 1)"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {k: (list(v) if isinstance(v, list) else v) for k, v in ns.items() if k != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[3]["vars"]["total"] == 5.0 and TRACE[4]["vars"]["cov"] == 2.5
for step, note in zip(TRACE, [
        "Three paired measurements.",
        "The means are 2 and 4.",
        "One product per pair. Positive when both are on the same side of their means.",
        "3 + 0 + 2 = 5.",
        "Divide by n − 1, as for the sample variance."]):
    step["note"] = note

CODE_MATRIX = """import numpy as np

# one row per day: temperature, cups of chai
X = np.array([[10, 80], [15, 70], [20, 60], [25, 55], [30, 35]], dtype=float)
centred = X - X.mean(axis=0)
S = centred.T @ centred / (len(X) - 1)
print('covariance matrix:')
print(S)
print('same as np.cov:', bool(np.allclose(S, np.cov(X, rowvar=False))))

sd = np.sqrt(np.diag(S))
print('correlation:', round(float(S[0, 1] / (sd[0] * sd[1])), 3))

F = X.copy()
F[:, 0] = 1.8 * F[:, 0] + 32              # Celsius to Fahrenheit
print('in Fahrenheit: covariance', round(float(np.cov(F, rowvar=False)[0, 1]), 2),
      ' correlation', round(float(np.corrcoef(F, rowvar=False)[0, 1]), 3))"""

CODE_CONFOUND = """import random

def corr(xs, ys):
    n, mx, my = len(xs), sum(xs) / len(xs), sum(ys) / len(ys)
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return cov / (sum((x - mx)**2 for x in xs) * sum((y - my)**2 for y in ys)) ** 0.5

rng = random.Random(6)
days = []
for _ in range(20000):
    temp = rng.uniform(10, 40)                       # the hidden cause
    chai = 120 - 2 * temp + rng.gauss(0, 10)         # hot day: less chai
    ice = 5 + 3 * temp + rng.gauss(0, 10)            # hot day: more ice cream
    days.append((temp, chai, ice))

print('all days:        corr(chai, ice cream) = %.1f' % corr([d[1] for d in days], [d[2] for d in days]))
same = [d for d in days if 24.5 < d[0] < 25.5]       # compare days with equal temperature
print('25-degree days:  corr(chai, ice cream) = %.1f' % (corr([d[1] for d in same], [d[2] for d in same]) + 0.0))"""

OUT_MATRIX, OUT_CONFOUND = run(CODE_MATRIX), run(CODE_CONFOUND)
OUT_CONFOUND_LINES = OUT_CONFOUND.split("\n")
assert "same as np.cov: True" in OUT_MATRIX and "covariance -236.25  correlation -0.979" in OUT_MATRIX
assert OUT_CONFOUND_LINES[0].endswith("= -0.8") and abs(float(OUT_CONFOUND_LINES[1].split("=")[1])) <= 0.1

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
DATA = [[10, 50.0, 80, 12], [15, 59.0, 70, 25], [20, 68.0, 60, 30], [25, 77.0, 55, 52], [30, 86.0, 35, 61], [12, 53.6, 74, 40]]
APPLY_STARTER = '''import numpy as np

# One row per day: temperature in Celsius, temperature in Fahrenheit, cups of chai, visitors to the park
DAYS = np.array([
    [10, 50.0, 80, 12],
    [15, 59.0, 70, 25],
    [20, 68.0, 60, 30],
    [25, 77.0, 55, 52],
    [30, 86.0, 35, 61],
    [12, 53.6, 74, 40],
])


def covariance_matrix(X):
    # TODO: rows are samples, columns are features. Without np.cov:
    # subtract each COLUMN's mean, then centred.T @ centred / (n - 1).
    # Don't change the caller's array.
    pass


def correlation_matrix(X):
    # TODO: divide entry (i, j) of the covariance matrix by sd_i * sd_j.
    # A constant column has sd 0: give it correlation 0 with the others and 1 with itself.
    pass


def combination_sd(weights, X):
    # TODO: the standard deviation of the weighted sum of the columns,
    # sqrt(w^T S w), using only the covariance matrix S
    pass


def redundant_pairs(X, threshold=0.9):
    # TODO: all pairs (i, j) with i < j and |correlation| > threshold
    pass


print(covariance_matrix(DAYS))
print(correlation_matrix(DAYS))
print(redundant_pairs(DAYS))
'''
M1_TESTS = """import numpy as np
_X = np.array([[10, 80], [15, 70], [20, 60], [25, 55], [30, 35]])
_S = covariance_matrix(_X)
assert _S is not None, 'covariance_matrix returns nothing yet'
assert np.shape(_S) == (2, 2), 'one row and one column per FEATURE, not per sample'
assert np.allclose(_S, [[62.5, -131.25], [-131.25, 287.5]]), 'centre each column (axis=0) and divide by n - 1'
assert np.allclose(covariance_matrix(_X + 1000), _S), 'shifting the data must not change the covariance'
_F = _X.astype(float)
covariance_matrix(_F)
assert np.array_equal(_F, _X), 'your function changed the input; work on a new array'
_R = np.array([[1., 0, 2], [2, 1, 0], [4, 1, 1], [0, 3, 5]])
assert np.allclose(covariance_matrix(_R), np.cov(_R, rowvar=False))"""
M2_TESTS = """import numpy as np
_X = np.array([[10., 80], [15, 70], [20, 60], [25, 55], [30, 35]])
_C = correlation_matrix(_X)
assert _C is not None, 'correlation_matrix returns nothing yet'
assert np.allclose(np.diag(_C), 1), 'every feature has correlation 1 with itself'
assert abs(_C[0, 1] + 525 / np.sqrt(250 * 1150)) < 1e-12, 'divide by the standard deviations, not by the variances'
assert np.allclose(correlation_matrix(_X * [1.8, -3]), [[1, -_C[0, 1]], [-_C[0, 1], 1]]), 'rescaling keeps the size of the correlation; a negative factor flips its sign'
_K = np.array([[1., 5, 2], [2, 5, 1], [3, 5, 5]])
_C = correlation_matrix(_K)
assert np.all(np.isfinite(_C)), 'a constant column has standard deviation 0: do not divide by it'
assert _C[0, 1] == 0 and _C[1, 1] == 1 and abs(_C[0, 2] - np.corrcoef(_K[:, 0], _K[:, 2])[0, 1]) < 1e-12"""
M3_TESTS = f"""import numpy as np
_D = np.array({DATA})
_w = np.array([0.5, 0, 2, -1])
_s = combination_sd(_w, _D)
assert _s is not None, 'combination_sd returns nothing yet'
assert abs(_s - np.std(_D @ _w, ddof=1)) < 1e-9, 'sqrt(w @ S @ w) must match the standard deviation of the combined column. Did you leave out the covariances or the root?'
_p = redundant_pairs(_D)
assert _p is not None, 'redundant_pairs returns nothing yet'
_p = [tuple(int(v) for v in q) for q in _p]
assert (0, 1) in _p, 'Celsius and Fahrenheit carry the same information'
assert (0, 2) in _p and (1, 2) in _p, 'a correlation near -1 is just as redundant: use the absolute value'
assert sorted(_p) == [(0, 1), (0, 2), (1, 2)], 'each pair once, with i < j, and no feature paired with itself'
assert redundant_pairs(_D, threshold=1.1) == []"""
_ns = {}
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "06-covariance-correlation-independence.apply.py"), encoding="utf-8").read(), _ns)
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "pr-covariance",
    "slug": "06-covariance-correlation-independence",
    "title": "Covariance, Correlation and Independence",
    "glossary": [
        {"term": "covariance", "definition": "$\\operatorname{Cov}(X, Y) = E[(X - \\mu_X)(Y - \\mu_Y)]$: positive if the two tend to be above their means together, negative if one tends to be high when the other is low."},
        {"term": "correlation", "definition": "$\\rho = \\frac{\\operatorname{Cov}(X, Y)}{\\sigma_X \\sigma_Y}$: covariance without units, always between $-1$ and $1$. It measures how close the relation is to a straight line."},
        {"term": "covariance matrix", "definition": "The matrix $\\Sigma$ with $\\Sigma_{ij} = \\operatorname{Cov}(X_i, X_j)$. Variances are on the diagonal. It is symmetric and positive semidefinite."},
        {"term": "uncorrelated", "definition": "Having covariance 0. Weaker than independent: a curved relation can still connect the two variables."},
        {"term": "confounder", "definition": "A third variable that influences both $X$ and $Y$ and so makes them correlated, although neither causes the other."},
        {"term": "outlier", "definition": "A data point far away from the rest. A single one can create or destroy a correlation."},
        {"term": "multicollinearity", "definition": "Features that are strongly correlated with each other. They carry nearly the same information and make the weights of a linear model unstable."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Hot Days, Cold Chai Sales",
                 "content": "Meena noticed a pattern: when it's hot, she sells less chai. When it's cold, she sells more. The two numbers seem to move together, in opposite directions.\n\nHer nephew has found another one. *\"On days when the ice-cream cart sells a lot, you sell little chai. The ice cream is stealing your customers!\"*\n\nBoth patterns are real. Only one of the two explanations is right. In this chapter you'll measure how strongly two quantities move together, learn what that number can hide, and see why it can never tell you *why*."},
                {"id": "u-cov", "type": "callout",
                 "data": {"variant": "definition", "label": "Covariance",
                          "body": "Take two variables and ask: when $X$ is above its mean, is $Y$ usually above its mean too? The **[[covariance]]** is the average product of the two deviations:\n\n$$\\operatorname{Cov}(X, Y) = E\\big[(X - \\mu_X)(Y - \\mu_Y)\\big] = E[XY] - \\mu_X\\,\\mu_Y.$$\n\n- Both high or both low: the product is **positive**.\n- One high, one low: the product is **negative**.\n- No pattern: the products cancel, and the average is near 0.\n\nNote that $\\operatorname{Cov}(X, X) = \\operatorname{Var}(X)$. From data, use $\\frac{1}{n - 1}\\sum (x_i - \\bar{x})(y_i - \\bar{y})$, with $n - 1$ for the same reason as in A5.5.",
                          "proof": "Expand the product and use linearity: $E[XY] - \\mu_Y E[X] - \\mu_X E[Y] + \\mu_X\\mu_Y = E[XY] - \\mu_X\\mu_Y$."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: chai and samosas",
                 "data": {"steps": [
                     {"content": "Back to the joint table of A5.3: $X$ is cups of chai and $Y$ is samosas in one order. We know $E[X] = 1.5$ and $E[Y] = 0.85$."},
                     {"content": "Only cells with $y > 0$ contribute to $E[XY]$: $1 \\cdot 1 \\cdot 0.15 + 1 \\cdot 2 \\cdot 0.05 + 2 \\cdot 1 \\cdot 0.20 + 2 \\cdot 2 \\cdot 0.20$."},
                     {"blank": True, "prompt": "$E[XY] = \\;?$", "format": "numeric", "answer": "1.45", "tolerance": 0.001},
                     {"blank": True, "prompt": "$\\operatorname{Cov}(X, Y) = 1.45 - 1.5 \\times 0.85 = \\;?$", "format": "numeric", "answer": "0.175", "tolerance": 0.001}],
                     "explanation": "$1.45 - 1.275 = 0.175 > 0$: people who drink more chai also tend to take more samosas."}},
                {"id": "u-we", "type": "worked-example", "title": "Five days of temperature and chai",
                 "data": [
                     {"label": "Data", "content": "Temperature (°C): 10, 15, 20, 25, 30. Cups sold: 80, 70, 60, 55, 35. The means are 20 and 60."},
                     {"label": "Products", "content": "$(-10)(20) + (-5)(10) + 0 \\cdot 0 + (5)(-5) + (10)(-25) = -525$."},
                     {"label": "Covariance", "content": "$-525 / 4 = -131.25$. Negative: hotter days go with fewer cups."},
                     {"label": "Is that a lot?", "content": "You can't tell. The unit is °C × cups. In Fahrenheit the same data gives $-236.25$. The size of a covariance depends on the units."}],
                 "meta": {"insight": "The sign of a covariance is meaningful. Its size, on its own, is not."}},
                {"id": "u-corr", "type": "callout",
                 "data": {"variant": "theorem", "label": "Correlation: covariance without units",
                          "body": "Divide by both standard deviations and the units cancel. This is the **[[correlation]]** coefficient:\n\n$$\\rho = \\frac{\\operatorname{Cov}(X, Y)}{\\sigma_X\\,\\sigma_Y}, \\qquad -1 \\le \\rho \\le 1.$$\n\n$\\rho = \\pm 1$ means that the points lie exactly on a straight line; $\\rho = 0$ means that there's no *linear* trend. For the five days: $\\rho = \\frac{-131.25}{7.91 \\times 16.96} \\approx -0.979$, in Celsius and in Fahrenheit.",
                          "proof": "Centre the two data columns and treat them as vectors $\\mathbf{a}$ and $\\mathbf{b}$. The factors $n - 1$ cancel, and what remains is $\\frac{\\mathbf{a}^\\top\\mathbf{b}}{\\lVert\\mathbf{a}\\rVert\\,\\lVert\\mathbf{b}\\rVert}$. **Correlation is the cosine of the angle between the centred columns** (A2.3), and Cauchy–Schwarz (A2.2) keeps a cosine between $-1$ and $1$."}},
                {"id": "u-viz-2d", "type": "visualizer", "title": "What different correlations look like",
                 "data": {"lens": "distribution-lab", "visualizerData": {
                     "distribution": "normal2d", "params": {"mu": [0, 0], "cov": [[1, 0.8], [0.8, 1]]}, "editable": ["cov"],
                     "sample": {"enabled": True, "maxN": 1000, "seed": 9},
                     "instructions": "Slide the correlation ρ from $0.8$ through $0$ to $-0.8$. The narrow ellipse opens into a round cloud at ρ = 0, then narrows again and leans the other way. Then set ρ back to $0.8$ and change only the widths: the picture stretches, but ρ stays the same."}}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "Let $X$ be $-1$, $0$ or $1$ with equal probability, and let $Y = X^2$. If you know $X$, you know $Y$ exactly. What is their correlation?",
                 "data": {"options": ["1, because $Y$ is determined by $X$", "About 0.5", "0", "$-1$"],
                          "answer": "0.",
                          "explanation": "$E[X] = 0$ and $E[XY] = E[X^3] = 0$, so the covariance is 0. The left half falls, the right half rises, and the two cancel."}},
                {"id": "u-indep", "type": "callout",
                 "data": {"variant": "theorem", "label": "Independent implies uncorrelated, but not the other way",
                          "body": "If $X$ and $Y$ are independent, then $\\operatorname{Cov}(X, Y) = 0$.\n\nThe reverse is **false**. Correlation only looks for a straight line. Two **[[uncorrelated]]** variables can still depend on each other in a curved way, like $X$ and $X^2$ above.",
                          "proof": "For independent variables, $E[XY] = \\sum_{x, y} x\\,y\\,p(x)\\,p(y) = \\big(\\sum_x x\\,p(x)\\big)\\big(\\sum_y y\\,p(y)\\big) = \\mu_X\\mu_Y$, so the covariance is 0. For the reverse, one counterexample is enough: with $Y = X^2$ from the prediction, $P(X = 0, Y = 0) = \\frac13$, but $P(X = 0)\\,P(Y = 0) = \\frac19$."}},
                {"id": "u-viz-parabola", "type": "visualizer", "title": "Perfectly dependent, yet R² = 0",
                 "data": {"lens": "scatter-fit", "visualizerData": {
                     "points": PARABOLA, "fit": "linear", "showResiduals": False, "draggablePoints": True,
                     "instructions": "Every point lies on $y = x^2$. The best line is flat and $R^2 = 0$. (For a fitted line, $R^2$ is the correlation squared.) Now drag two or three points on the left down to the axis: a trend appears, although the rest of the curve hasn't changed."}}},
                {"id": "u-counter", "type": "counterexample", "title": "One point can make a correlation",
                 "meta": {"misconception": "A correlation close to 1 means that most of the data follows a line.",
                          "correction": "Eight points in a shapeless cloud have $\\rho = 0$. Add **one** far-away point, an **outlier**, and $\\rho^2$ jumps to about $0.89$. Always plot the data before you trust the number."}},
                {"id": "u-viz-outlier", "type": "visualizer", "title": "Drag the far point and watch R²",
                 "data": {"lens": "scatter-fit", "visualizerData": {
                     "points": CLOUD, "fit": "linear", "showResiduals": False, "draggablePoints": True,
                     "instructions": "Drag the point at the top right into the cloud: $R^2$ falls from $0.89$ to almost 0. Then drag it to the bottom right: now the \"trend\" goes down. The other eight points never changed."}}},
                {"id": "u-sum", "type": "callout",
                 "data": {"variant": "theorem", "label": "The missing term in the variance of a sum",
                          "body": "A5.5 promised an extra term. Here it is, for any $X$ and $Y$:\n\n$$\\operatorname{Var}(X + Y) = \\operatorname{Var}(X) + \\operatorname{Var}(Y) + 2\\operatorname{Cov}(X, Y).$$\n\nTwo stalls have daily earnings with $\\sigma = 30$ and $\\sigma = 40$ rupees:\n\n- $\\rho = 1$: $\\sigma_{\\text{total}} = 70$. Good and bad days always coincide.\n- $\\rho = 0$: $\\sigma_{\\text{total}} = 50$.\n- $\\rho = -0.5$: $\\sigma_{\\text{total}} = \\sqrt{1300} \\approx 36$. A bad day at one is often a good day at the other.\n\nThat's **diversification**: chai *and* cold drinks give a steadier income than chai alone.",
                          "proof": "Expand $\\big((X - \\mu_X) + (Y - \\mu_Y)\\big)^2$ and take the mean of each part. The cross term is $2\\,E[(X - \\mu_X)(Y - \\mu_Y)] = 2\\operatorname{Cov}(X, Y)$."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "$\\operatorname{Var}(X) = 900$, $\\operatorname{Var}(Y) = 1600$ and $\\operatorname{Cov}(X, Y) = -600$. What is $\\operatorname{Var}(X + Y)$?",
                          "format": "numeric", "answer": "1300",
                          "explanation": "$900 + 1600 + 2 \\times (-600) = 1300$. Leaving out the covariance would give 2500."}},
                {"id": "u-matrix", "type": "callout",
                 "data": {"variant": "definition", "label": "The covariance matrix",
                          "body": "With $d$ features there is one covariance for every pair. Collect them in the **[[covariance matrix]]**:\n\n$$\\Sigma_{ij} = \\operatorname{Cov}(X_i, X_j), \\qquad \\Sigma = \\begin{bmatrix} 62.5 & -131.25 \\\\ -131.25 & 287.5 \\end{bmatrix} \\;\\text{for temperature and chai}.$$\n\nThe variances are on the diagonal, and $\\Sigma$ is symmetric. For a data matrix $X$ with one **row per sample**, subtract each column's mean to get $X_c$. Then\n\n$$\\Sigma = \\frac{1}{n - 1}\\,X_c^\\top X_c.$$"}},
                {"id": "u-psd", "type": "callout",
                 "data": {"variant": "theorem", "label": "One matrix for every combination",
                          "body": "The variance of any weighted sum $\\mathbf{w}^\\top\\mathbf{x} = w_1X_1 + \\dots + w_dX_d$ is\n\n$$\\operatorname{Var}(\\mathbf{w}^\\top\\mathbf{x}) = \\mathbf{w}^\\top\\Sigma\\,\\mathbf{w}.$$\n\nA variance can't be negative, so $\\mathbf{w}^\\top\\Sigma\\,\\mathbf{w} \\ge 0$ for **every** $\\mathbf{w}$. In other words, $\\Sigma$ is always positive semidefinite, so its eigenvalues are never negative (A3.4). More generally, $\\mathbf{y} = A\\mathbf{x} + \\mathbf{b}$ has the covariance matrix $A\\Sigma A^\\top$.",
                          "proof": "$\\mathbf{w}^\\top\\mathbf{x} - \\mathbf{w}^\\top\\boldsymbol\\mu = \\mathbf{w}^\\top(\\mathbf{x} - \\boldsymbol\\mu)$. Its square is $\\mathbf{w}^\\top(\\mathbf{x} - \\boldsymbol\\mu)(\\mathbf{x} - \\boldsymbol\\mu)^\\top\\mathbf{w}$. Take the mean; $\\mathbf{w}$ is constant and stays outside: $\\mathbf{w}^\\top\\Sigma\\,\\mathbf{w}$."}},
                {"id": "u-cause", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Correlation is not causation",
                          "body": "Ice-cream sales and chai sales have a strong negative correlation. The nephew's theory: ice cream steals customers. The better explanation: **hot weather** raises one and lowers the other. A hidden common cause like this is a **[[confounder]]**.\n\nWhenever $X$ and $Y$ are correlated, there are several possible reasons:\n\n1. $X$ causes $Y$.\n2. $Y$ causes $X$.\n3. Something else causes both.\n4. The data was selected in a way that creates the pattern.\n5. Chance. Check enough pairs and some will correlate.\n\nOne test: hold the suspect fixed. Among days with the **same** temperature, does ice cream still predict chai? The strongest evidence is an experiment in which you change $X$ yourself at random (A5.10)."}},
                {"id": "u-pitfall", "type": "pitfall",
                 "meta": {"misconception": "$\\rho = 0.9$ means that $Y$ changes a lot when $X$ changes.",
                          "correction": "$\\rho$ says how tightly the points follow a line, not how steep the line is. $Y = 0.001X$ has $\\rho = 1$, and yet $X$ hardly moves $Y$. The steepness is the slope: $\\operatorname{Cov}(X, Y)/\\operatorname{Var}(X)$ for the least-squares line."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Conditional independence, and correlation by rank",
                 "content": "**Conditional independence.** Chai and ice cream are correlated, but (almost) independent *given* the temperature. That is the assumption naive Bayes makes about words given the class (A5.2, B3.2).\n\n**When is uncorrelated enough?** If $(X, Y)$ is jointly Gaussian, zero correlation *does* imply independence. This special property is one reason why Gaussians are so convenient (A5.7).\n\n**Curved but increasing relations.** *Spearman's* correlation replaces every value by its rank and then computes the usual $\\rho$. It is 1 for any relation that always increases, straight or not, and a single outlier has less influence.",
                 "data": {"level": "optional"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**PCA works on the covariance matrix.** Its eigenvectors are the directions in which the data varies most (A3.4). Strongly correlated features can be squeezed into fewer dimensions with little loss (B5.3).\n\n**Redundant features confuse linear models.** If two columns are nearly copies (**[[multicollinearity]]**), a linear model can't decide how to share the weight between them, and the weights become large and unstable. Ridge regression helps (B2.4).\n\n**Models learn correlations, not causes.** A model that predicts well may rely on a confounder, such as a hospital's scanner type instead of the disease. It fails when the setting changes. To predict what happens *if you act*, you need an experiment or a causal model.\n\n**Batch averages depend on correlation.** The $\\sigma^2/n$ rule of A5.5 needs independent examples. Ten frames from the same video carry less information than ten different videos."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "Covariance: the average product of deviations. Its sign gives the direction; its size depends on the units.",
                     "Correlation is covariance divided by both standard deviations, always between $-1$ and $1$. It measures how straight the relation is.",
                     "Independent implies uncorrelated. Uncorrelated does **not** imply independent.",
                     "One [[outlier]] can create a correlation. Plot the data.",
                     "The variance of a sum contains $2\\operatorname{Cov}(X, Y)$; negative covariance reduces risk.",
                     "The covariance matrix is symmetric and positive semidefinite, and gives the variance of every weighted sum.",
                     "Correlation alone never shows a cause. Look for confounders."],
                     "formulas": ["\\operatorname{Cov}(X, Y) = E[XY] - \\mu_X\\mu_Y",
                                  "\\rho = \\frac{\\operatorname{Cov}(X, Y)}{\\sigma_X\\,\\sigma_Y}",
                                  "\\Sigma = \\tfrac{1}{n - 1}\\,X_c^\\top X_c",
                                  "\\operatorname{Var}(\\mathbf{w}^\\top\\mathbf{x}) = \\mathbf{w}^\\top\\Sigma\\,\\mathbf{w}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "A covariance, line by line",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 3, "variable": "total", "answer": "5.0"},
                                      {"atStep": 4, "variable": "cov", "answer": "2.5"}]}},
                {"id": "r-code-matrix", "type": "runnable-code", "title": "Covariance matrix, correlation and units",
                 "data": {"code": CODE_MATRIX, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_MATRIX}},
                {"id": "r-code-confound", "type": "runnable-code", "title": "Hold the temperature fixed and the correlation disappears",
                 "data": {"code": CODE_CONFOUND, "editable": True, "packages": [], "expectedOutput": OUT_CONFOUND}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["$X$ and $Y$ are independent, with $\\operatorname{Var}(X) = 10$ and $\\operatorname{Var}(Y) = 6$.",
                                    "Independent variables have covariance 0.",
                                    "So $\\operatorname{Var}(X - Y) = 10 - 6 = 4$.",
                                    "The standard deviation of the difference is 2."],
                          "errorLine": 2,
                          "explanation": "$X - Y = X + (-1)Y$, and $(-1)^2 = 1$, so the variances **add**: $\\operatorname{Var}(X - Y) = 10 + 6 = 16$ and $\\sigma = 4$. Subtracting a noisy quantity adds its noise. Only the covariance term changes sign: $-2\\operatorname{Cov}(X, Y)$."}},
                {"id": "r-matching", "type": "matching", "title": "Match the relation to its correlation",
                 "data": {"left": ["$Y = 3X + 1$", "$Y = -0.01X$", "$Y = X^2$, with $X$ symmetric around 0", "Temperature in °C and in °F, with a small measurement error"],
                          "right": ["exactly $1$", "exactly $-1$", "$0$, but dependent", "slightly below $1$"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3]],
                          "explanation": "The slope decides the sign, and never the size, of a perfect correlation."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Short formula for the covariance", "back": "$E[XY] - \\mu_X\\mu_Y$."},
                     {"front": "$\\operatorname{Cov}(X, X)$", "back": "$\\operatorname{Var}(X)$."},
                     {"front": "Range of $\\rho$", "back": "$-1$ to $1$."},
                     {"front": "Does $\\rho = 0$ mean independent?", "back": "No. It only means that there is no linear trend."},
                     {"front": "$\\operatorname{Var}(X + Y)$", "back": "$\\operatorname{Var}(X) + \\operatorname{Var}(Y) + 2\\operatorname{Cov}(X, Y)$."},
                     {"front": "What is on the diagonal of $\\Sigma$?", "back": "The variances."},
                     {"front": "Confounder", "back": "A common cause that makes two variables correlated."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "The nephew says that ice cream steals Meena's chai customers, because the two sales figures have a correlation of −0.8. In 2–4 sentences, explain to him what else could be going on and how he could check.",
                          "minChars": 80,
                          "modelAnswer": "A correlation shows that two things move together, not why. Here hot weather probably raises ice-cream sales and lowers chai sales at the same time, so temperature is a confounder. He could compare only days with the same temperature: if the correlation disappears, the weather explains it. Better still, he could ask the ice-cream cart to stay away on randomly chosen days and see whether chai sales change.",
                          "rubric": ["Correlation doesn't show a cause", "Names temperature as a common cause (confounder)", "Suggests holding temperature fixed or a randomised experiment"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Find $\\operatorname{Cov}(2X + 3, Y - 5)$ if $\\operatorname{Cov}(X, Y) = 4$. What happens to the correlation?",
                 "solution": "Shifts don't matter and factors come out: $2 \\times 4 = 8$. The correlation stays the same, because $\\sigma_X$ is also doubled. A negative factor would flip its sign."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "A colleague sends you the covariance matrix $\\begin{bmatrix} 1 & 3 \\\\ 3 & 4 \\end{bmatrix}$. Why must there be a mistake?",
                 "solution": "It implies $\\rho = \\frac{3}{\\sqrt{1 \\cdot 4}} = 1.5$, which is impossible. Equivalently, its determinant is $4 - 9 < 0$, so one eigenvalue is negative, and some weighted sum would have a negative variance."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "You test 1,000 random features against your target and keep the ones with the highest correlation. What will you find, even if none of them is useful?",
                 "solution": "Some will correlate noticeably by pure chance, more so with few samples. Check the selected features on data that you didn't use for the selection. (More on this in A5.10: multiple comparisons.)"},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "$E[XY] = 10$, $E[X] = 2$ and $E[Y] = 4$. What is $\\operatorname{Cov}(X, Y)$?",
                     "answer": "2", "hint": "$E[XY] - \\mu_X\\mu_Y$."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "$\\operatorname{Cov}(X, Y) = 6$, $\\sigma_X = 3$ and $\\sigma_Y = 4$. What is the correlation?",
                     "answer": "0.5", "hint": "Divide by both standard deviations."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "$\\operatorname{Var}(X) = 4$, $\\operatorname{Var}(Y) = 9$ and $\\operatorname{Cov}(X, Y) = -2$. What is $\\operatorname{Var}(X + Y)$?",
                     "answer": "9", "hint": "Don't forget the factor 2."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "$\\operatorname{Cov}(X, Y) = 3$. What is $\\operatorname{Cov}(2X, 5Y)$?",
                     "answer": "30", "hint": "Both factors come out."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "$\\Sigma = \\begin{bmatrix} 5 & 2 \\\\ 2 & 9 \\end{bmatrix}$. What is the variance of $X_1 - X_2$?",
                     "answer": "10", "hint": "$\\mathbf{w}^\\top\\Sigma\\,\\mathbf{w}$ with $\\mathbf{w} = (1, -1)$: $5 + 9 - 2 \\cdot 2$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `correlation(xs, ys)` in plain Python. Use sums of products and sums of squares; you'll notice that the factor $n - 1$ cancels.",
                     "initialCode": "def correlation(xs, ys):\n    n = len(xs)\n    mx, my = sum(xs) / n, sum(ys) / n\n    # TODO: sum of products / sqrt(sum of squares of x * sum of squares of y)\n    pass\n\nprint(correlation([10, 15, 20, 25, 30], [80, 70, 60, 55, 35]))",
                     "solution": "def correlation(xs, ys):\n    n = len(xs)\n    mx, my = sum(xs) / n, sum(ys) / n\n    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))\n    sxx = sum((x - mx) ** 2 for x in xs)\n    syy = sum((y - my) ** 2 for y in ys)\n    return sxy / (sxx * syy) ** 0.5\n\nprint(round(correlation([10, 15, 20, 25, 30], [80, 70, 60, 55, 35]), 3))",
                     "expected": "-0.979",
                     "tests": "_t, _c = [10, 15, 20, 25, 30], [80, 70, 60, 55, 35]\nassert abs(correlation(_t, _c) + 525 / (250 * 1150) ** 0.5) < 1e-12, 'subtract the means first, and take the square root of the product'\nassert abs(correlation([1.8 * t + 32 for t in _t], _c) - correlation(_t, _c)) < 1e-12, 'changing the units must not change it'\nassert abs(correlation([1, 2, 3], [5, 7, 9]) - 1) < 1e-12\nassert abs(correlation([-1, 0, 1], [1, 0, 1])) < 1e-12",
                     "hints": ["`zip(xs, ys)` gives the pairs.", "`(sxx * syy) ** 0.5` is the square root."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `total_sd(sd_x, sd_y, rho)`: the standard deviation of $X + Y$, given both standard deviations and the correlation.",
                     "initialCode": "def total_sd(sd_x, sd_y, rho):\n    # TODO: the covariance is rho * sd_x * sd_y\n    pass\n\nfor rho in [1, 0, -0.5]:\n    print(rho, total_sd(30, 40, rho))",
                     "solution": "def total_sd(sd_x, sd_y, rho):\n    var = sd_x ** 2 + sd_y ** 2 + 2 * rho * sd_x * sd_y\n    return var ** 0.5\n\nfor rho in [1, 0, -0.5]:\n    print(rho, round(total_sd(30, 40, rho), 2))",
                     "expected": "1 70.0\n0 50.0\n-0.5 36.06",
                     "tests": "assert abs(total_sd(30, 40, 0) - 50) < 1e-9, 'uncorrelated: add the variances, then take the root'\nassert abs(total_sd(30, 40, 1) - 70) < 1e-9, 'only at rho = 1 do the standard deviations add'\nassert abs(total_sd(30, 40, -0.5) - 1300 ** 0.5) < 1e-9, 'the covariance term has a factor 2'\nassert abs(total_sd(5, 5, -1)) < 1e-9",
                     "hints": ["$\\operatorname{Var}(X + Y) = \\sigma_X^2 + \\sigma_Y^2 + 2\\rho\\,\\sigma_X\\sigma_Y$.", "Return the square root."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "You record heights in metres instead of centimetres. What happens to the covariance and the correlation between height and weight?",
                     "options": ["Both stay the same", "The covariance becomes 100 times smaller; the correlation stays the same", "Both become 100 times smaller", "The correlation changes sign"], "correctAnswer": 1,
                     "explanation": "Covariance carries the units; correlation divides them out."},
                    {"id": "pcon-2", "question": "Two features have correlation 0. What can you conclude?",
                     "options": ["They are independent", "One of them is constant", "Neither is useful for predicting the target", "There's no linear trend between them, but they may still be related in a curved way"], "correctAnswer": 3,
                     "explanation": "$Y = X^2$ is the standard example."},
                    {"id": "pcon-3", "question": "Why can a covariance matrix never have a negative eigenvalue?",
                     "options": ["The eigenvalue is the variance of the data along the eigenvector, and a variance is never negative", "Because all covariances are positive", "Because it has ones on the diagonal", "It can, if some features are negatively correlated"], "correctAnswer": 0,
                     "explanation": "For a unit eigenvector $\\mathbf{q}$: $\\operatorname{Var}(\\mathbf{q}^\\top\\mathbf{x}) = \\mathbf{q}^\\top\\Sigma\\mathbf{q} = \\lambda \\ge 0$."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are always true (when the variances exist)? Select all.",
             "options": ["$\\operatorname{Cov}(X, X) = \\operatorname{Var}(X)$", "Uncorrelated variables are independent", "Independent variables are uncorrelated", "A covariance lies between $-1$ and $1$", "A covariance matrix is symmetric"],
             "correctAnswer": [0, 2, 4],
             "explanation": "Only the *correlation* lies between $-1$ and $1$, and zero correlation can hide a curved relation."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "$E[X] = 3$, $E[Y] = 4$ and $E[XY] = 14$. What is $\\operatorname{Cov}(X, Y)$?",
             "correctAnswer": "2",
             "explanation": "$14 - 3 \\times 4 = 2$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "If the correlation between $X$ and $Y$ is 0, then knowing $X$ tells you nothing about $Y$.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: with $Y = X^2$ and $X$ symmetric around 0, $X$ determines $Y$ completely, and the correlation is still 0."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "$\\operatorname{Var}(X) = 10$, $\\operatorname{Var}(Y) = 5$ and $\\operatorname{Cov}(X, Y) = 3$. What is $\\operatorname{Var}(X - Y)$?",
             "correctAnswer": "9",
             "explanation": "$10 + 5 - 2 \\times 3 = 9$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "Which change can alter the correlation between $X$ and $Y$?",
             "options": ["Adding 100 to every $X$", "Measuring $Y$ in other units (a positive factor)", "Adding a single extreme data point", "Swapping the roles of $X$ and $Y$"], "correctAnswer": 2,
             "explanation": "Shifts, positive rescaling and swapping leave $\\rho$ unchanged. An outlier can move it a lot."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "$\\Sigma = \\begin{bmatrix} 16 & -12 \\\\ -12 & 25 \\end{bmatrix}$. What is the correlation between the two variables?",
             "correctAnswer": "-0.6", "tolerance": 0.001,
             "explanation": "$\\frac{-12}{\\sqrt{16}\\sqrt{25}} = \\frac{-12}{20} = -0.6$. The diagonal holds variances, so take their roots."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "`X` has 1000 rows (customers) and 5 columns (features). You expected a 5 × 5 covariance matrix, but `S.shape` is `(1000, 1000)`. What's wrong?",
             "code": "S = np.cov(X)\nprint(S.shape)",
             "options": ["`X` has to be standardised first", "`np.cov` divides by the wrong number", "1000 samples are too few", "`np.cov` treats each row as a variable by default; use `np.cov(X, rowvar=False)`"], "correctAnswer": 3,
             "explanation": "With samples in rows, pass `rowvar=False` (or `X.T`). Otherwise you get the covariances between customers."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "Users who switched on dark mode stay subscribed longer (a clear positive correlation). A manager wants to switch on dark mode for everyone to keep more subscribers. What is the best response?",
             "options": ["Do it: the correlation proves that it works", "Engaged users may simply explore the settings more. Test it: switch it on for a random half of the users and compare", "Dark mode must be harmful, because correlation is not causation", "Collect more users until the correlation is close to 1"], "correctAnswer": 1,
             "explanation": "Engagement is a likely confounder. Randomising breaks its link with dark mode. \"Not proven\" doesn't mean \"false\"."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for computing a correlation matrix from a data matrix with samples in rows.",
             "items": ["Divide entry $(i, j)$ by $\\sigma_i\\,\\sigma_j$", "Subtract each column's mean", "Take the square roots of the diagonal to get the standard deviations", "Compute $X_c^\\top X_c / (n - 1)$"],
             "correctAnswer": [1, 3, 2, 0],
             "explanation": "Centre, covariance matrix, standard deviations, divide."},
            {"id": "q10", "type": "interview", "dimension": "Arch",
             "question": "An interviewer asks: *\"Two of your features have a correlation of 0.98. Is that a problem, and what would you do?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["They carry almost the same information. The predictions of a linear model may be fine, but its individual weights become unstable and hard to interpret",
                               "Options: drop one, combine them (for example with PCA), or use regularisation such as ridge; tree-based models are affected less",
                               "First look at a plot and ask why: a duplicate in other units, a common cause, or an outlier; correlation only catches linear relations between pairs"],
             "explanation": "What goes wrong, what to do, and what to check first."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Build a covariance matrix from scratch.** Meena's records have four columns per day: temperature in Celsius, temperature in Fahrenheit, cups of chai, and visitors to the park next door. Which columns tell her something new?\n\n1. `covariance_matrix`: centre each column and compute $\\frac{1}{n - 1}X_c^\\top X_c$. No `np.cov`.\n2. `correlation_matrix`: divide out the standard deviations, and survive a column that never changes.\n3. `combination_sd` uses $\\mathbf{w}^\\top\\Sigma\\,\\mathbf{w}$ to get the spread of any weighted sum without going back to the data. `redundant_pairs` lists the features that are nearly copies of each other.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Covariance matrix", "description": "Centre, multiply, divide by n − 1.", "tests": M1_TESTS},
                {"id": "m2", "title": "Correlation matrix", "description": "Remove the units and handle constant columns.", "tests": M2_TESTS},
                {"id": "m3", "title": "Put it to work", "description": "The spread of any combination, and redundant features.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], _q["id"]

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(chapter, f, indent=2, ensure_ascii=False)
    f.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
