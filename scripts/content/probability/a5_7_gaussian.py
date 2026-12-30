"""
Generates A5.7 "The Gaussian Distribution" (MML 6.5, written in our own words).

Run from the repo root:
    python3 scripts/content/probability/a5_7_gaussian.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "probability", "chapters", "07-gaussian-distribution.json")
PURPLE, ORANGE, GREY = "#7B287D", "#E07A5F", "#94A3B8"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def Phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
assert [round(Phi(k) - Phi(-k), 3) for k in (1, 2, 3)] == [0.683, 0.954, 0.997]
assert round(1000 * (1 - Phi(2) + Phi(-2))) == 46 and round(1 / (5 * math.sqrt(2 * math.pi)), 2) == 0.08
assert (round(Phi(2), 3), round(Phi(-1), 3), round(Phi(1), 3)) == (0.977, 0.159, 0.841)
assert round(Phi(2) - Phi(-1), 2) == 0.82 and round(Phi(1.645), 3) == 0.950 and round(150 + 1.645 * 5, 1) == 158.2
assert round(math.sqrt(50), 2) == 7.07
# temperature and cups of chai: mean (20, 60)
MU, SIG = np.array([20.0, 60.0]), np.array([[25.0, -30.0], [-30.0, 100.0]])
assert -30 / (5 * 10) == -0.6 and np.allclose(np.linalg.cholesky(SIG), [[5, 0], [-6, 8]])
SLOPE = -30 / 25
assert SLOPE == -1.2 and 60 + SLOPE * (30 - 20) == 48 and 100 - 30**2 / 25 == 64
assert math.isclose(1 - 0.6**2, 64 / 100)
# conditional = joint / marginal, checked on densities
_n1 = lambda x, m, v: math.exp(-(x - m) ** 2 / (2 * v)) / math.sqrt(2 * math.pi * v)       # noqa: E731
_d = np.array([30.0, 45.0]) - MU
_joint = math.exp(-0.5 * _d @ np.linalg.solve(SIG, _d)) / (2 * math.pi * math.sqrt(np.linalg.det(SIG)))
assert math.isclose(_joint / _n1(30, 20, 25), _n1(45, 48, 64))
# Mahalanobis: two points at the same Euclidean distance from the mean
_m = lambda d: math.sqrt(np.array(d) @ np.linalg.solve(SIG, np.array(d)))                    # noqa: E731
assert round(_m([5, -10]), 2) == 1.12 and round(_m([5, 10]), 2) == 2.24
# combining two measurements: precisions add
assert 1 / (1 / 4 + 1 / 4) == 2 and (148 / 4 + 152 / 4) * 2 == 150
# practice and quiz
assert (162 - 150) / 5 == 2.4 and 3 * math.sqrt(4) == 6 and round(1 - Phi(2), 3) == 0.023
assert 0 + 2 / 4 * 2 == 1 and 9 - 2 * 2 / 4 == 8 and math.sqrt(9 + 16) == 5 and 10 + 6 / 4 * (3 - 1) == 13
assert round(100 * (1 - Phi(3) + Phi(-3)), 1) == 0.3 and round(1 - Phi(0.4), 2) == 0.34

TRACE_CODE = """mean_t, mean_c = 20, 60
var_t, cov, var_c = 25, -30, 100
slope = cov / var_t
t = 30
cond_mean = mean_c + slope * (t - mean_t)
cond_var = var_c - slope * cov"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": dict(ns)})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[4]["vars"]["cond_mean"] == 48.0 and TRACE[5]["vars"]["cond_var"] == 64.0
for step, note in zip(TRACE, [
        "Mean temperature and mean cups of chai.",
        "The three different entries of the covariance matrix.",
        "Expected change in cups for each extra degree.",
        "Today it's 30 degrees.",
        "10 degrees above average, so 12 cups below average.",
        "Knowing the temperature removes 36 of the 100 units of variance."]):
    step["note"] = note

CODE_CDF = """import math

def Phi(z):                                   # P(Z <= z) for a standard normal
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))

for k in [1, 2, 3]:
    print(f'within {k} standard deviations: {Phi(k) - Phi(-k):.4f}')

mu, sigma = 150, 5                            # millilitres per cup
z_low, z_high = (145 - mu) / sigma, (160 - mu) / sigma
print(f'z-scores: {z_low} and {z_high}')
print(f'P(145 <= X <= 160) = {Phi(z_high) - Phi(z_low):.4f}')
print(f'P(X > 160)         = {1 - Phi(z_high):.4f}')"""

CODE_SAMPLE = """import numpy as np

mu = np.array([20.0, 60.0])                   # temperature, cups of chai
Sigma = np.array([[25.0, -30.0], [-30.0, 100.0]])
L = np.linalg.cholesky(Sigma)                 # Sigma = L L^T  (A3.3)
print('L =')
print(L)

rng = np.random.default_rng(0)
Z = rng.standard_normal((200000, 2))          # independent standard normals
X = mu + Z @ L.T                              # x = mu + L z, one row per sample
print('sample mean is close to mu:   ', bool(np.allclose(X.mean(axis=0), mu, atol=0.2)))
print('sample cov is close to Sigma: ', bool(np.allclose(np.cov(X, rowvar=False), Sigma, atol=2)))

hot = X[np.abs(X[:, 0] - 30) < 0.5]           # only days with about 30 degrees
print('cups at 30 degrees: mean about', round(float(hot[:, 1].mean())), ' sd about', round(float(hot[:, 1].std())))"""

OUT_CDF, OUT_SAMPLE = run(CODE_CDF), run(CODE_SAMPLE)
assert "= 0.8186" in OUT_CDF and "0.6827" in OUT_CDF
assert OUT_SAMPLE.count("True") == 2 and "mean about 48  sd about 8" in OUT_SAMPLE

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np

# One row per day: temperature (Celsius), cups of chai, samosas
DAYS = np.array([
    [12, 74, 40], [15, 70, 33], [18, 58, 36], [20, 66, 30],
    [22, 55, 34], [25, 57, 24], [28, 44, 27], [30, 49, 20],
], dtype=float)


def fit_gaussian(X):
    # TODO: return (mean of each column, covariance matrix with n - 1)
    pass


def log_density(x, mu, Sigma):
    # TODO: log N(x; mu, Sigma)
    #   = -1/2 * ( d*log(2 pi) + log det(Sigma) + diff^T Sigma^-1 diff )
    # Use np.linalg.slogdet for log det, and np.linalg.solve instead of an inverse.
    pass


def sample_gaussian(mu, Sigma, n, seed=0):
    rng = np.random.default_rng(seed)
    # TODO: n rows of mu + L z, where Sigma = L L^T (np.linalg.cholesky)
    # and z = rng.standard_normal(...). Don't use multivariate_normal.
    pass


def condition(mu, Sigma, x):
    # TODO: the FIRST variable is known to be x.
    # Return (mean, covariance matrix) of all the other variables.
    pass


fitted = fit_gaussian(DAYS)
if fitted:
    mu, Sigma = fitted
    print("mean:", mu)
    print("covariance:", Sigma)
    print("a 30-degree day:", condition(mu, Sigma, 30))
'''
M1_TESTS = """import numpy as np
_X = np.array([[1., 2, 0], [3, 1, 4], [5, 6, 2], [7, 3, 9]])
_f = fit_gaussian(_X)
assert _f is not None, 'fit_gaussian returns nothing yet: return (mu, Sigma)'
assert np.allclose(_f[0], [4, 3, 3.75]) and np.allclose(_f[1], np.cov(_X, rowvar=False)), 'one mean per column; covariance with n - 1'
_l = log_density([0.0], np.array([0.0]), np.array([[1.0]]))
assert _l is not None, 'log_density returns nothing yet'
assert abs(_l + 0.5 * np.log(2 * np.pi)) < 1e-12, 'the peak of the standard normal is 1 / sqrt(2 pi)'
_m, _S = np.array([20., 60]), np.array([[25., -30], [-30, 100]])
_want = -np.log(2 * np.pi) - 0.5 * np.log(1600) - 0.5 * 1.25
assert abs(log_density([25, 50], _m, _S) - _want) < 1e-9, 'check the factor 1/2 and the inverse of Sigma'
assert np.isfinite(log_density(np.zeros(400), np.zeros(400), 0.01 * np.eye(400))), 'det(Sigma) underflows to 0 here; use slogdet'"""
M2_TESTS = """import numpy as np
_m, _S = np.array([20., 60]), np.array([[25., -30], [-30, 100]])
_s = sample_gaussian(_m, _S, 50000, seed=1)
assert _s is not None, 'sample_gaussian returns nothing yet'
assert np.shape(_s) == (50000, 2), 'one row per sample'
assert np.array_equal(_s, sample_gaussian(_m, _S, 50000, seed=1)), 'the same seed must give the same samples'
assert np.allclose(np.mean(_s, axis=0), _m, atol=0.4), 'add the mean'
_c = np.cov(_s, rowvar=False)
assert np.allclose(_c, _S, atol=4), 'wrong covariance. With samples in rows, x = mu + L z becomes mu + Z @ L.T (not Z @ L)'"""
M3_TESTS = """import numpy as np
_r = condition([20, 60], [[25, -30], [-30, 100]], 30)
assert _r is not None, 'condition returns nothing yet: return (mean, covariance)'
assert np.allclose(_r[0], [48]), '60 + (-30 / 25) * (30 - 20) = 48'
assert np.allclose(_r[1], [[64]]), '100 - 30 * 30 / 25 = 64: knowing x can only reduce the variance'
_m3 = np.array([1., 2, 3])
_S3 = np.array([[4., 2, -1], [2, 5, 1], [-1, 1, 3]])
_a, _A = condition(_m3, _S3, 3)
assert np.allclose(_a, [3, 2.5]), 'it must work for more than two variables'
assert np.allclose(_A, [[4, 1.5], [1.5, 2.75]]), 'subtract the full outer product, not only the diagonal'
assert np.allclose(condition(_m3, _S3, 100)[1], _A), 'the conditional covariance does not depend on x'"""
_ns = {}
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "07-gaussian-distribution.apply.py"), encoding="utf-8").read(), _ns)
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "pr-gaussian",
    "slug": "07-gaussian-distribution",
    "title": "The Gaussian Distribution",
    "glossary": [
        {"term": "Gaussian distribution", "definition": "The bell curve $\\mathcal{N}(\\mu, \\sigma^2)$, also called the normal distribution. It is fixed completely by its mean and its variance."},
        {"term": "standard normal", "definition": "The Gaussian with mean 0 and variance 1. Its CDF is written $\\Phi$."},
        {"term": "z-score", "definition": "$z = \\frac{x - \\mu}{\\sigma}$: how many standard deviations $x$ lies above (or below) the mean."},
        {"term": "multivariate Gaussian", "definition": "The Gaussian for a vector, $\\mathcal{N}(\\boldsymbol\\mu, \\Sigma)$, with a mean vector and a covariance matrix. Its contours are ellipses."},
        {"term": "Mahalanobis distance", "definition": "$\\sqrt{(\\mathbf{x} - \\boldsymbol\\mu)^\\top\\Sigma^{-1}(\\mathbf{x} - \\boldsymbol\\mu)}$: the distance from the mean, measured in standard deviations and taking correlation into account."},
        {"term": "Gaussian mixture", "definition": "A weighted average of several Gaussian **densities**. It can have several peaks, so it is generally not Gaussian."},
        {"term": "precision", "definition": "One divided by the variance (or $\\Sigma^{-1}$). High precision means little uncertainty."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Never Exactly 150",
                 "content": "Meena pours 150 ml of chai into each cup. Or she tries to. Her nephew measures: 148, 153, 150, 146, 151… Most cups are close to 150, a few are 10 ml off, and almost none are 20 ml off. Too much and too little are equally common.\n\nDraw a histogram of many cups and you get a **bell**. The same shape shows up for measurement errors, heights and the noise in sensors. This chapter is about that curve, the **Gaussian**.\n\nIt is popular for two reasons. It appears whenever many small effects add up (A5.8 explains why). And the maths is unusually kind: add Gaussians, scale them, or learn one variable from another, and the result is Gaussian again."},
                {"id": "u-def", "type": "callout",
                 "data": {"variant": "definition", "label": "The Gaussian density",
                          "body": "$X \\sim \\mathcal{N}(\\mu, \\sigma^2)$ means that $X$ has the density\n\n$$p(x) = \\frac{1}{\\sigma\\sqrt{2\\pi}}\\,\\exp\\!\\left(-\\frac{(x - \\mu)^2}{2\\sigma^2}\\right).$$\n\nThis is the **[[Gaussian distribution]]**, or normal distribution. Two numbers decide everything: $\\mu$ is the centre, and $\\sigma$ is the width. The factor in front makes the total area 1 (A4.3).\n\nFor Meena's cups we'll use $\\mu = 150$ ml and $\\sigma = 5$ ml. The one with $\\mu = 0$ and $\\sigma = 1$ is the **[[standard normal]]**."}},
                {"id": "u-viz-1d", "type": "visualizer", "title": "Move the centre, change the width",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -6, "max": 6, "label": "x"},
                     "y": {"min": 0, "max": 0.85, "label": "density"},
                     "params": [{"name": "m", "min": -3, "max": 3, "step": 0.1, "value": 1, "label": "mean μ"},
                                {"name": "s", "min": 0.5, "max": 3, "step": 0.1, "value": 1.5, "label": "standard deviation σ"}],
                     "functions": [{"expr": "exp(-(x - m)^2/(2*s^2))/(s*sqrt(2*pi))", "label": "your Gaussian", "color": PURPLE},
                                   {"expr": "exp(-x^2/2)/sqrt(2*pi)", "label": "standard normal", "color": GREY, "dashed": True}],
                     "points": [{"x": "m - s", "y": "exp(-0.5)/(s*sqrt(2*pi))", "label": "one sd below", "color": ORANGE},
                                {"x": "m + s", "y": "exp(-0.5)/(s*sqrt(2*pi))", "label": "one sd above", "color": ORANGE}],
                     "instructions": "The mean only shifts the curve. The standard deviation stretches it: a wider curve must be lower, because the area stays 1. The orange points are one standard deviation from the mean. That's where the curve switches from bending down to bending up."}}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "Meena pours 1,000 cups ($\\mu = 150$, $\\sigma = 5$). About how many are off by more than **10 ml**, that is, by more than two standard deviations?",
                 "data": {"options": ["About 3", "About 46", "About 160", "About 320"],
                          "answer": "About 46.",
                          "explanation": "About 95.4% of a Gaussian lies within two standard deviations, so about 4.6% lies outside. 320 would be right for *one* standard deviation, and 3 for three."}},
                {"id": "u-z", "type": "callout",
                 "data": {"variant": "theorem", "label": "Every Gaussian is a stretched standard normal",
                          "body": "If $X \\sim \\mathcal{N}(\\mu, \\sigma^2)$, then the **[[z-score]]**\n\n$$Z = \\frac{X - \\mu}{\\sigma}$$\n\nis standard normal. So one function, the CDF $\\Phi(z) = P(Z \\le z)$, answers every question:\n\n$$P(X \\le x) = \\Phi\\!\\left(\\frac{x - \\mu}{\\sigma}\\right).$$\n\nThe 68–95–99.7 rule: about 68.3% lies within $1\\sigma$, 95.4% within $2\\sigma$, and 99.7% within $3\\sigma$. $\\Phi$ has no simple formula; computers get it from the function `erf`.",
                          "proof": "Change of variables (A5.4): $x = \\mu + \\sigma z$, so $\\left|\\frac{dx}{dz}\\right| = \\sigma$. Then $p_Z(z) = \\sigma \\cdot \\frac{1}{\\sigma\\sqrt{2\\pi}}\\,e^{-z^2/2} = \\frac{1}{\\sqrt{2\\pi}}\\,e^{-z^2/2}$."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: cups between 145 and 160 ml",
                 "data": {"steps": [
                     {"content": "$X \\sim \\mathcal{N}(150, 25)$, so $\\sigma = 5$. From a table: $\\Phi(2) \\approx 0.977$ and $\\Phi(-1) \\approx 0.159$."},
                     {"blank": True, "prompt": "z-score of 145: $\\;?$", "format": "numeric", "answer": "-1"},
                     {"blank": True, "prompt": "z-score of 160: $\\;?$", "format": "numeric", "answer": "2"},
                     {"blank": True, "prompt": "$P(145 \\le X \\le 160) = \\Phi(2) - \\Phi(-1) = \\;?$ (2 decimals)", "format": "numeric", "answer": "0.8186", "tolerance": 0.005}],
                     "explanation": "$0.977 - 0.159 \\approx 0.82$. Going backwards also works: 95% of cups are below $150 + 1.645 \\times 5 \\approx 158.2$ ml, because $\\Phi(1.645) \\approx 0.95$."}},
                {"id": "u-pitfall-var", "type": "pitfall",
                 "meta": {"misconception": "`np.random.normal(150, 25)` samples from $\\mathcal{N}(150, 25)$.",
                          "correction": "In the notation $\\mathcal{N}(\\mu, \\sigma^2)$ the second number is the **variance**. NumPy, SciPy and PyTorch expect the **standard deviation**. Here $\\sigma = 5$, so write `np.random.normal(150, 5)`. Otherwise your cups vary five times too much."}},
                {"id": "u-linear", "type": "callout",
                 "data": {"variant": "theorem", "label": "Scaling and adding keep it Gaussian",
                          "body": "If $X \\sim \\mathcal{N}(\\mu, \\sigma^2)$, then\n\n$$aX + b \\sim \\mathcal{N}(a\\mu + b,\\; a^2\\sigma^2) \\qquad (a \\ne 0).$$\n\nIf $X$ and $Y$ are **independent** Gaussians, then\n\n$$X + Y \\sim \\mathcal{N}(\\mu_X + \\mu_Y,\\; \\sigma_X^2 + \\sigma_Y^2).$$\n\nThe means and variances follow the rules of A5.5. What's new is that the **shape** survives. For most distributions it doesn't: the sum of two dice isn't uniform.",
                          "proof": "The first line is a change of variables with a straight line, as for the z-score. For the sum, $p(s) = \\int p_X(x)\\,p_Y(s - x)\\,dx$. The exponent is quadratic in $x$; completing the square and integrating over $x$ leaves a quadratic in $s$, so the result is a Gaussian in $s$. Its mean and variance come from A5.5."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "Two cups are poured independently, each $\\mathcal{N}(150, 25)$. What is the **variance** of the total amount?",
                          "format": "numeric", "answer": "50",
                          "explanation": "$25 + 25 = 50$, so $\\sigma = \\sqrt{50} \\approx 7.07$ ml, not 10 ml. The total is $\\mathcal{N}(300, 50)$."}},
                {"id": "u-counter-mix", "type": "counterexample", "title": "Adding variables or mixing densities",
                 "meta": {"misconception": "Combine two Gaussians and you always get a Gaussian.",
                          "correction": "**Adding** two independent Gaussian variables gives a Gaussian. **Mixing** them doesn't: suppose half of the cups are small ($\\mu = 100$) and half are large ($\\mu = 200$), each with $\\sigma = 5$. The histogram has two separate peaks, and almost no cup is near the average of 150. This is a **Gaussian mixture** (B5.2)."}},
                {"id": "u-mvn", "type": "callout",
                 "data": {"variant": "definition", "label": "Several variables: the multivariate Gaussian",
                          "body": "For a vector $\\mathbf{x}$ with $d$ entries, the **[[multivariate Gaussian]]** $\\mathcal{N}(\\boldsymbol\\mu, \\Sigma)$ has a mean vector and a covariance matrix (A5.6):\n\n$$p(\\mathbf{x}) = \\frac{1}{\\sqrt{(2\\pi)^d \\det\\Sigma}}\\,\\exp\\!\\left(-\\tfrac12(\\mathbf{x} - \\boldsymbol\\mu)^\\top\\Sigma^{-1}(\\mathbf{x} - \\boldsymbol\\mu)\\right).$$\n\nCompare it with one dimension: $(x - \\mu)^2/\\sigma^2$ has become $(\\mathbf{x} - \\boldsymbol\\mu)^\\top\\Sigma^{-1}(\\mathbf{x} - \\boldsymbol\\mu)$, the squared **[[Mahalanobis distance]]**. Points with equal density lie on an **ellipse**. Its axes point along the eigenvectors of $\\Sigma$, with lengths proportional to the square roots of the eigenvalues (A3.4)."}},
                {"id": "u-viz-2d", "type": "visualizer", "title": "The ellipses of a two-dimensional Gaussian",
                 "data": {"lens": "distribution-lab", "visualizerData": {
                     "distribution": "normal2d", "params": {"mu": [0, 0], "cov": [[1, -0.9], [-0.9, 2.25]]}, "editable": ["mu", "cov"],
                     "sample": {"enabled": True, "maxN": 1000, "seed": 4},
                     "instructions": "This is the shape of temperature against chai: ρ is $-0.6$. Set ρ to 0 and the ellipse lines up with the axes: for a joint Gaussian, that means independent. Then move the means: the ellipse slides around without changing its shape."}}},
                {"id": "u-marg", "type": "callout",
                 "data": {"variant": "theorem", "label": "Marginals and conditionals are Gaussian too",
                          "body": "Let $(X, Y)$ be jointly Gaussian.\n\n**Marginal:** ignore a variable by deleting its row and column. $X \\sim \\mathcal{N}(\\mu_X, \\sigma_X^2)$. No integral needed.\n\n**Conditional:** learn that $X = x$, and $Y$ is Gaussian with\n\n$$\\mu_{Y \\mid x} = \\mu_Y + \\frac{\\operatorname{Cov}(X, Y)}{\\sigma_X^2}\\,(x - \\mu_X), \\qquad \\sigma_{Y \\mid x}^2 = \\sigma_Y^2 - \\frac{\\operatorname{Cov}(X, Y)^2}{\\sigma_X^2}.$$\n\nThe mean moves along a **straight line** in $x$. The variance shrinks to $(1 - \\rho^2)\\,\\sigma_Y^2$, by the same amount for every $x$.",
                          "proof": "Let $k = \\operatorname{Cov}(X, Y)/\\sigma_X^2$ and $R = Y - kX$. Then $\\operatorname{Cov}(X, R) = \\operatorname{Cov}(X, Y) - k\\,\\sigma_X^2 = 0$. $(X, R)$ is a linear transform of a joint Gaussian, so it is jointly Gaussian; uncorrelated then means independent. So learning $X = x$ doesn't change $R$, and $Y = kx + R$ is Gaussian with mean $kx + \\mu_Y - k\\mu_X$ and variance $\\operatorname{Var}(R) = \\sigma_Y^2 - k^2\\sigma_X^2$."}},
                {"id": "u-we", "type": "worked-example", "title": "How much chai on a 30-degree day?",
                 "data": [
                     {"label": "Model", "content": "Temperature and cups are jointly Gaussian with $\\boldsymbol\\mu = (20, 60)$ and $\\Sigma = \\begin{bmatrix} 25 & -30 \\\\ -30 & 100 \\end{bmatrix}$. So $\\rho = \\frac{-30}{5 \\times 10} = -0.6$."},
                     {"label": "Without a forecast", "content": "The marginal: cups are $\\mathcal{N}(60, 100)$, so 60 give or take 10."},
                     {"label": "Conditional mean", "content": "The slope is $\\frac{-30}{25} = -1.2$ cups per degree. At 30 degrees: $60 - 1.2 \\times 10 = 48$."},
                     {"label": "Conditional variance", "content": "$100 - \\frac{(-30)^2}{25} = 64$, so 48 give or take 8."}],
                 "meta": {"insight": "The conditional mean is the regression line, and the conditional variance is the noise that remains around it. A Gaussian model gives you linear regression for free."}},
                {"id": "u-viz-cond", "type": "visualizer", "title": "Learn the temperature, update the chai forecast",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 20, "max": 100, "label": "cups of chai"},
                     "y": {"min": 0, "max": 0.06, "label": "density"},
                     "params": [{"name": "t", "min": 5, "max": 35, "step": 1, "value": 30, "label": "temperature"}],
                     "functions": [{"expr": "exp(-(x - (60 - 1.2*(t - 20)))^2/128)/(8*sqrt(2*pi))", "label": "cups, given the temperature", "color": PURPLE},
                                   {"expr": "exp(-(x - 60)^2/200)/(10*sqrt(2*pi))", "label": "cups, temperature unknown", "color": GREY, "dashed": True}],
                     "points": [{"x": "60 - 1.2*(t - 20)", "y": "1/(8*sqrt(2*pi))", "label": "conditional mean", "color": ORANGE}],
                     "instructions": "Slide the temperature. The forecast moves by 1.2 cups per degree, but its width stays the same. It is always narrower than the dashed curve, even at the average temperature of 20: any information about $X$ reduces the uncertainty."}}},
                {"id": "u-counter-joint", "type": "pitfall",
                 "meta": {"misconception": "If $X$ and $Y$ are each Gaussian and uncorrelated, they are independent.",
                          "correction": "They must be **jointly** Gaussian. Take a standard normal $X$, flip a fair coin, and set $Y = X$ or $Y = -X$. Then $Y$ is also standard normal and the correlation is 0, but $|Y| = |X|$ every time. A Gaussian histogram for each feature doesn't prove that the data is jointly Gaussian."}},
                {"id": "u-chol", "type": "callout",
                 "data": {"variant": "theorem", "label": "Sampling with Cholesky",
                          "body": "If $\\mathbf{x} \\sim \\mathcal{N}(\\boldsymbol\\mu, \\Sigma)$, then $A\\mathbf{x} + \\mathbf{b} \\sim \\mathcal{N}(A\\boldsymbol\\mu + \\mathbf{b},\\; A\\Sigma A^\\top)$ (for an invertible $A$). Turn this around to **create** any Gaussian from independent standard normals $\\mathbf{z}$:\n\n$$\\Sigma = LL^\\top \\;\\text{(Cholesky, A3.3)}, \\qquad \\mathbf{x} = \\boldsymbol\\mu + L\\mathbf{z}.$$\n\nFor temperature and chai, $L = \\begin{bmatrix} 5 & 0 \\\\ -6 & 8 \\end{bmatrix}$. Read the second row: cups are 60, minus 6 for each standard deviation of temperature, plus independent noise of size 8. That 8 is the conditional standard deviation from the example above.",
                          "proof": "$\\mathbf{z}$ has mean $\\mathbf{0}$ and covariance $I$. So $\\boldsymbol\\mu + L\\mathbf{z}$ has mean $\\boldsymbol\\mu$ and covariance $L I L^\\top = LL^\\top = \\Sigma$, and a linear transform keeps it Gaussian."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Combining measurements: precisions add",
                 "content": "Two measuring jugs measure the same cup of chai with independent Gaussian errors: one says 148 ml with variance 4, the other says 152 ml with variance 4. What do you believe now?\n\nMultiplying the two Gaussian likelihoods gives another Gaussian (after normalising). Its **[[precision]]** (one over the variance) is the sum of the precisions, and its mean is the average weighted by precision:\n\n$$\\frac{1}{\\sigma^2} = \\frac{1}{\\sigma_1^2} + \\frac{1}{\\sigma_2^2}, \\qquad \\mu = \\sigma^2\\left(\\frac{\\mu_1}{\\sigma_1^2} + \\frac{\\mu_2}{\\sigma_2^2}\\right).$$\n\nHere $\\sigma^2 = 2$ and $\\mu = 150$: more certain than either jug alone. This is Bayes' theorem (A5.2) for Gaussians, and repeating it over time is the core of the **Kalman filter** used in GPS and robotics.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**Squared error comes from the Gaussian.** If the target is a prediction plus Gaussian noise, $-\\log p(y)$ is $\\frac{(y - \\hat{y})^2}{2\\sigma^2}$ plus a term that doesn't depend on $\\hat{y}$. Maximising the likelihood is the same as minimising the squared error (B1.4).\n\n**Anomaly detection.** Fit a Gaussian to normal behaviour and flag points with a large Mahalanobis distance. A cool day with few cups can be stranger than a very hot day with few cups, even if each number on its own looks normal (B5.5).\n\n**Generative models start from noise.** Variational autoencoders and diffusion models begin with samples of $\\mathcal{N}(\\mathbf{0}, I)$. The formula $\\mathbf{x} = \\boldsymbol\\mu + \\sigma\\mathbf{z}$ is the *reparameterisation trick*: the randomness sits in $\\mathbf{z}$, so gradients can flow through $\\boldsymbol\\mu$ and $\\sigma$.\n\n**Real data often has heavier tails.** Prices, file sizes and waiting times produce extreme values far more often than a Gaussian allows. Look at the data before you trust a $3\\sigma$ rule."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "A Gaussian is fixed by its mean and variance. The second number in $\\mathcal{N}(\\mu, \\sigma^2)$ is the variance.",
                     "The z-score turns any Gaussian into the standard normal: 68.3%, 95.4% and 99.7% lie within 1, 2 and 3 standard deviations.",
                     "Linear transforms and sums of independent Gaussians stay Gaussian. Mixtures don't.",
                     "The multivariate Gaussian has elliptical contours, set by the covariance matrix.",
                     "Marginals: delete rows and columns. Conditionals: the mean moves on a line and the variance shrinks.",
                     "Uncorrelated means independent only for *jointly* Gaussian variables.",
                     "To sample from any Gaussian: $\\mathbf{x} = \\boldsymbol\\mu + L\\mathbf{z}$ with $\\Sigma = LL^\\top$."],
                     "formulas": ["z = \\frac{x - \\mu}{\\sigma}",
                                  "aX + b \\sim \\mathcal{N}(a\\mu + b,\\, a^2\\sigma^2)",
                                  "\\sigma_{Y \\mid x}^2 = (1 - \\rho^2)\\,\\sigma_Y^2",
                                  "\\mathbf{x} = \\boldsymbol\\mu + L\\mathbf{z}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Conditioning a Gaussian, step by step",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 4, "variable": "cond_mean", "answer": "48.0"},
                                      {"atStep": 5, "variable": "cond_var", "answer": "64.0"}]}},
                {"id": "r-code-cdf", "type": "runnable-code", "title": "Probabilities from z-scores",
                 "data": {"code": CODE_CDF, "editable": True, "packages": [], "expectedOutput": OUT_CDF}},
                {"id": "r-code-sample", "type": "runnable-code", "title": "Sample with Cholesky, then check the conditional",
                 "data": {"code": CODE_SAMPLE, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_SAMPLE}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["Cups are $X \\sim \\mathcal{N}(150, 25)$.",
                                    "We want $P(X > 160)$, so we need the z-score of 160.",
                                    "$z = \\frac{160 - 150}{25} = 0.4$.",
                                    "$P(X > 160) = 1 - \\Phi(0.4) \\approx 0.34$."],
                          "errorLine": 2,
                          "explanation": "25 is the variance; the z-score divides by $\\sigma = 5$. So $z = 2$ and $P(X > 160) = 1 - \\Phi(2) \\approx 0.023$."}},
                {"id": "r-matching", "type": "matching", "title": "Match the operation to its result",
                 "data": {"left": ["$Z = (X - \\mu)/\\sigma$", "Sum of independent $\\mathcal{N}(1, 4)$ and $\\mathcal{N}(2, 5)$", "$2X$ for $X \\sim \\mathcal{N}(1, 4)$", "Half of the data from $\\mathcal{N}(0, 1)$, half from $\\mathcal{N}(9, 1)$"],
                          "right": ["$\\mathcal{N}(0, 1)$", "$\\mathcal{N}(3, 9)$", "$\\mathcal{N}(2, 16)$", "not Gaussian: two peaks"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3]],
                          "explanation": "Variances add for independent sums, and a factor is squared."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Share within 1, 2 and 3 standard deviations", "back": "About 68.3%, 95.4% and 99.7%."},
                     {"front": "z-score", "back": "$(x - \\mu)/\\sigma$."},
                     {"front": "What is 25 in $\\mathcal{N}(150, 25)$?", "back": "The variance. $\\sigma = 5$."},
                     {"front": "Marginal of a joint Gaussian", "back": "Delete the rows and columns of the other variables."},
                     {"front": "Slope of the conditional mean", "back": "$\\operatorname{Cov}(X, Y)/\\operatorname{Var}(X)$."},
                     {"front": "Shape of the contours in 2D", "back": "Ellipses along the eigenvectors of $\\Sigma$."},
                     {"front": "Sampling recipe", "back": "$\\mathbf{x} = \\boldsymbol\\mu + L\\mathbf{z}$ with $\\Sigma = LL^\\top$."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain what happens to Meena's chai forecast when she learns today's temperature. What changes in the Gaussian, and what doesn't depend on the temperature?",
                          "minChars": 80,
                          "modelAnswer": "Before she knows the temperature, the forecast is the marginal Gaussian: 60 cups, give or take 10. When she learns the temperature, the mean moves along a straight line, 1.2 cups down for each degree above average, and the spread shrinks to 8. The new spread is the same for every temperature, because it depends only on the correlation, not on the value she observed.",
                          "rubric": ["The mean shifts, linearly in the observed value", "The variance becomes smaller", "The new variance doesn't depend on the observed value"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "A cup overflows at 162 ml. With $\\mathcal{N}(150, 25)$, how many standard deviations is that above the mean? Is overflow common?",
                 "solution": "$z = \\frac{162 - 150}{5} = 2.4$. $P(Z > 2.4) \\approx 0.008$, so about 8 cups in 1,000 overflow."},
                {"id": "r-p2", "iconName": "calculator",
                 "instruction": "Two days are both 5 degrees warmer than average. On day A, 10 cups fewer than average were sold; on day B, 10 cups more. With the lesson's $\\Sigma$, which day is stranger?",
                 "solution": "Day B. Warm and few cups fits the negative correlation; warm and many cups goes against it. The Mahalanobis distances are about $1.12$ for A and $2.24$ for B, although both are equally far from the mean on ordinary graph paper."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "`np.linalg.cholesky(S)` fails with \"Matrix is not positive definite\" for your covariance matrix. What are the likely reasons, and what can you do?",
                 "solution": "One feature may be an exact combination of the others, there may be fewer samples than features, or rounding produced a tiny negative eigenvalue. Remove the redundant feature, collect more data, or add a small number to the diagonal: $\\Sigma + 10^{-6}I$."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "$X \\sim \\mathcal{N}(150, 25)$. What is the z-score of 162?",
                     "answer": "2.4", "tolerance": 0.001, "hint": "Divide by $\\sigma$, not by the variance."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "$X \\sim \\mathcal{N}(10, 4)$. What is the standard deviation of $3X + 1$?",
                     "answer": "6", "hint": "$\\sigma_X = 2$."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "About what fraction of a Gaussian lies **above** $\\mu + 2\\sigma$? (3 decimals)",
                     "answer": "0.0228", "tolerance": 0.003, "hint": "4.6% lies outside two standard deviations, split over two equal tails."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "$(X, Y)$ is jointly Gaussian with means 0 and $\\Sigma = \\begin{bmatrix} 4 & 2 \\\\ 2 & 9 \\end{bmatrix}$. You observe $X = 2$. What is the conditional mean of $Y$?",
                     "answer": "1", "hint": "$0 + \\frac{2}{4} \\times 2$."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "Same $\\Sigma$: what is the conditional variance of $Y$ given $X = 2$?",
                     "answer": "8", "hint": "$9 - \\frac{2^2}{4}$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `normal_between(mu, sigma, a, b)`, the probability that a Gaussian with mean `mu` and **standard deviation** `sigma` lies between `a` and `b`. `Phi` is given.",
                     "initialCode": "import math\n\ndef Phi(z):\n    return 0.5 * (1 + math.erf(z / math.sqrt(2)))\n\ndef normal_between(mu, sigma, a, b):\n    # TODO: z-scores of a and b, then a difference of Phi\n    pass\n\nprint(normal_between(150, 5, 145, 160))",
                     "solution": "import math\n\ndef Phi(z):\n    return 0.5 * (1 + math.erf(z / math.sqrt(2)))\n\ndef normal_between(mu, sigma, a, b):\n    return Phi((b - mu) / sigma) - Phi((a - mu) / sigma)\n\nprint(round(normal_between(150, 5, 145, 160), 4))",
                     "expected": "0.8186",
                     "tests": "assert abs(normal_between(0, 1, -1, 1) - 0.6826894921) < 1e-9\nassert abs(normal_between(150, 5, 145, 160) - 0.8185946141) < 1e-9, 'subtract mu and divide by sigma'\nassert abs(normal_between(150, 5, 150, 10000) - 0.5) < 1e-9, 'half of the area lies above the mean'",
                     "hints": ["$P(a \\le X \\le b) = \\Phi(z_b) - \\Phi(z_a)$."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `gaussian_nll(ys, mu, sigma)`: the **average** of $-\\log p(y)$ over the data, for the density of $\\mathcal{N}(\\mu, \\sigma^2)$. Many regression models are trained with this loss.",
                     "initialCode": "import math\n\ndef gaussian_nll(ys, mu, sigma):\n    # TODO: -log p(y) = log(sigma) + log(2 pi)/2 + (y - mu)^2 / (2 sigma^2)\n    pass\n\nprint(gaussian_nll([1, 2, 3], 2, 1))",
                     "solution": "import math\n\ndef gaussian_nll(ys, mu, sigma):\n    const = math.log(sigma) + 0.5 * math.log(2 * math.pi)\n    return const + sum((y - mu) ** 2 for y in ys) / (2 * sigma ** 2 * len(ys))\n\nprint(round(gaussian_nll([1, 2, 3], 2, 1), 4))",
                     "expected": "1.2523",
                     "tests": "import math\n_c = 0.5 * math.log(2 * math.pi)\nassert abs(gaussian_nll([5], 5, 1) - _c) < 1e-12\nassert abs(gaussian_nll([1, 2, 3], 2, 1) - (_c + 1/3)) < 1e-12, 'average over the data; do not add everything up'\nassert abs(gaussian_nll([7, 7], 5, 2) - (_c + math.log(2) + 0.5)) < 1e-12, 'divide by 2 * sigma**2 and add log(sigma)'\nassert gaussian_nll([0], 0, 0.01) < 0, 'a density above 1 gives a negative loss, and that is fine'",
                     "hints": ["Take the logarithm of the density term by term.", "The part $\\log\\sigma + \\frac12\\log 2\\pi$ is the same for every $y$."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "$(X, Y)$ is jointly Gaussian. You observe $X$. What happens to the variance of $Y$?",
                     "options": ["It grows if $X$ is far from its mean", "It always stays the same", "It becomes 0", "It shrinks (or stays equal if $\\rho = 0$), by an amount that doesn't depend on the observed value"], "correctAnswer": 3,
                     "explanation": "$\\sigma^2_{Y \\mid x} = (1 - \\rho^2)\\sigma_Y^2$ doesn't contain $x$."},
                    {"id": "pcon-2", "question": "Which operation on Gaussians can give a result with two peaks?",
                     "options": ["Mixing two densities", "Adding two independent variables", "Multiplying a variable by 3", "Conditioning on one variable of a joint Gaussian"], "correctAnswer": 0,
                     "explanation": "The other three keep the Gaussian shape."},
                    {"id": "pcon-3", "question": "Why does minimising the squared error correspond to Gaussian noise?",
                     "options": ["Because squared error is always the best loss", "Because Gaussian noise has mean 0", "Because $-\\log$ of the Gaussian density is a constant plus the squared error divided by $2\\sigma^2$", "Because the CDF of the Gaussian is a parabola"], "correctAnswer": 2,
                     "explanation": "The logarithm undoes the exponential and leaves the square."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? Select all.",
             "options": ["The sum of two independent Gaussian variables is Gaussian", "A mixture of two Gaussians is always Gaussian", "Every marginal of a joint Gaussian is Gaussian", "A larger $\\sigma$ makes the peak higher", "If $X \\sim \\mathcal{N}(\\mu, \\sigma^2)$, then $(X - \\mu)/\\sigma$ is standard normal"],
             "correctAnswer": [0, 2, 4],
             "explanation": "A mixture can have several peaks, and a wider curve must be lower to keep the area at 1."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "$X \\sim \\mathcal{N}(5, 9)$ and $Y \\sim \\mathcal{N}(2, 16)$ are independent. What is the **standard deviation** of $X + Y$?",
             "correctAnswer": "5",
             "explanation": "The variances add: $9 + 16 = 25$, so $\\sigma = 5$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "If two variables are each Gaussian and have correlation 0, they must be independent.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: that needs a *joint* Gaussian. Flipping the sign of $X$ with a coin gives a dependent, uncorrelated pair of Gaussians."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "With $\\Phi(1) \\approx 0.841$, what fraction of a Gaussian lies **below** $\\mu - \\sigma$? (2 decimals)",
             "correctAnswer": "0.159", "tolerance": 0.005,
             "explanation": "By symmetry, $\\Phi(-1) = 1 - \\Phi(1) \\approx 0.159$."},
            {"id": "q5", "type": "mcq", "dimension": "Theory",
             "question": "You have a joint Gaussian over 10 features and need the distribution of features 2 and 7 only. What do you do?",
             "options": ["Integrate numerically over the other 8", "Condition on the other 8", "Fit a new Gaussian to new data", "Keep entries 2 and 7 of $\\boldsymbol\\mu$ and rows and columns 2 and 7 of $\\Sigma$"], "correctAnswer": 3,
             "explanation": "Marginals of a Gaussian can simply be read off. Conditioning would mean that you *know* the other values."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "$(X, Y)$ is jointly Gaussian with $\\boldsymbol\\mu = (1, 10)$ and $\\Sigma = \\begin{bmatrix} 4 & 6 \\\\ 6 & 25 \\end{bmatrix}$. You observe $X = 3$. What is the conditional mean of $Y$?",
             "correctAnswer": "13",
             "explanation": "$10 + \\frac{6}{4}(3 - 1) = 13$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "The samples should follow $\\mathcal{N}(150, 25)$, but some \"cups\" hold 90 ml and others 210 ml. What's wrong?",
             "code": "cups = np.random.normal(150, 25, size=1000)",
             "options": ["`size` is too small", "NumPy expects the standard deviation: use 5 instead of 25", "The mean should be 0", "Gaussian samples have to be sorted first"], "correctAnswer": 1,
             "explanation": "With $\\sigma = 5$, a cup of 90 ml would be 12 standard deviations away and would practically never happen."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "You flag payments more than 3 standard deviations above or below the mean, expecting about 0.3% of them. In fact 2% are flagged. What is the best reading?",
             "options": ["2% of the payments must be fraud", "The standard deviation was computed with $n$ instead of $n - 1$", "The amounts aren't Gaussian: they probably have a heavy tail, so the 0.3% rule doesn't apply", "The mean should be removed first"], "correctAnswer": 2,
             "explanation": "The 99.7% figure holds for Gaussians only. Try the logarithm of the amount, or use quantiles from the data."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for sampling from $\\mathcal{N}(\\boldsymbol\\mu, \\Sigma)$ and checking the result.",
             "items": ["Compute $\\mathbf{x} = \\boldsymbol\\mu + L\\mathbf{z}$", "Compute the Cholesky factor $L$ of $\\Sigma$", "Compare the sample mean and covariance with $\\boldsymbol\\mu$ and $\\Sigma$", "Draw independent standard normals $\\mathbf{z}$"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Factor, draw, transform, check."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"Why is mean squared error such a common loss, and when would you choose something else?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Minimising MSE is maximum likelihood under Gaussian noise with constant variance",
                               "It estimates the conditional mean, is smooth, and is easy to optimise",
                               "Squaring makes it sensitive to outliers; with heavy-tailed noise, absolute error or Huber loss is better, and for classes use cross-entropy"],
             "explanation": "The assumption behind it, its benefits, and when it fails."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**A Gaussian model of Meena's days.** Each day has a temperature, cups of chai and samosas. Fit one Gaussian to all three, then use it to simulate days and to make forecasts.\n\n1. `fit_gaussian` and `log_density`: estimate $\\boldsymbol\\mu$ and $\\Sigma$, and score how plausible a day is. Work with the **log** density: in many dimensions the determinant becomes too small to store.\n2. `sample_gaussian`: simulate new days with the Cholesky factor from A3.3.\n3. `condition`: tomorrow's temperature is known. Return the Gaussian for everything else. With $\\mathbf{c}$ for the covariances between the first variable and the rest: mean $\\boldsymbol\\mu_{\\text{rest}} + \\frac{\\mathbf{c}}{\\Sigma_{11}}(x - \\mu_1)$, covariance $\\Sigma_{\\text{rest}} - \\frac{\\mathbf{c}\\mathbf{c}^\\top}{\\Sigma_{11}}$.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Fit and score", "description": "Mean, covariance and a log density that survives many dimensions.", "tests": M1_TESTS},
                {"id": "m2", "title": "Simulate", "description": "Correlated samples from independent noise.", "tests": M2_TESTS},
                {"id": "m3", "title": "Forecast", "description": "Condition on the first variable, for any number of others.", "tests": M3_TESTS},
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
