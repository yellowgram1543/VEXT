"""
Generates B1.4 "Maximum Likelihood and MAP" (topics as in MML Ch. 8, written in our own words).

Run from the repo root:
    python3 scripts/content/ml-foundations/b1_4_mle_map.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "ml-foundations", "chapters", "04-mle-and-map.json")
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
L = lambda p: p**7 * (1 - p) ** 3
assert round(L(0.5), 5) == 0.00098 and round(L(0.7), 5) == 0.00222 and round(L(0.7) / L(0.5), 1) == 2.3 and round(L(0.9), 5) == 0.00048
assert max(range(1, 100), key=lambda i: L(i / 100)) == 70
X = [2, 4, 6, 8]
assert sum(X) / 4 == 5 and sum((v - 5) ** 2 for v in X) / 4 == 5 and round(20 / 3, 2) == 6.67
assert 0.5**2000 == 0.0 and round(2000 * math.log(0.5)) == -1386
MAP = lambda k, n, a, b: (k + a) / (n + a + b)
assert near(MAP(7, 10, 5, 5), 0.6) and round(MAP(3, 3, 5, 5), 2) == 0.62 and round(MAP(70, 100, 5, 5), 2) == 0.68 and round(MAP(700, 1000, 5, 5), 3) == 0.698
assert near(MAP(3, 3, 1, 1), 0.8)
assert 15 / 25 == 0.6 and 12 / 20 == 0.6 and 0.5**3 == 0.125 and ((1 - 3) ** 2 + (5 - 3) ** 2) / 2 == 4
assert near(MAP(9, 10, 5, 5), 0.7) and 6 / 2 == 3 and 18 / 24 == 0.75 and (3 + 5 + 10) / 3 == 6 and near(MAP(6, 10, 4, 6), 0.5)
# r-p2: prior N(40, 5^2), 4 days with mean 52, noise sd 10
w_data, w_prior = 4 / 100, 1 / 25
assert near((w_data * 52 + w_prior * 40) / (w_data + w_prior), 46)

TRACE_CODE = """x = [2, 4, 6, 8]
n = len(x)
mean = sum(x) / n
squares = [(v - mean)**2 for v in x]
variance = sum(squares) / n"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {k: (list(v) if isinstance(v, list) else v) for k, v in ns.items() if k != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[2]["vars"]["mean"] == 5.0 and TRACE[4]["vars"]["variance"] == 5.0
for step, note in zip(TRACE, [
        "Four waiting times in minutes. We assume they come from a normal distribution.",
        "The number of values.",
        "The mean that makes these four values most likely is simply their average.",
        "The squared distances: 9, 1, 1, 9.",
        "The most likely variance is the average squared distance: divide by n, not by n − 1."]):
    step["note"] = note

CODE_GRID = """import math

came_back = [1, 1, 0, 1, 1, 1, 0, 1, 0, 1]      # 7 of 10 customers

def log_likelihood(p, data):
    return sum(math.log(p if d == 1 else 1 - p) for d in data)

print('  p    likelihood   log-likelihood')
for p in [0.3, 0.5, 0.6, 0.7, 0.8, 0.9]:
    ll = log_likelihood(p, came_back)
    print(f'{p:.1f}   {math.exp(ll):>10.6f}   {ll:>14.3f}')

best = max((i / 1000 for i in range(1, 1000)), key=lambda p: log_likelihood(p, came_back))
print('best p from trying 999 values:', best, '| simple share:', 7 / 10)

print()
many = came_back * 300                          # 3,000 customers
product = 1.0
for d in many:
    product *= 0.7 if d == 1 else 0.3
print('product of 3,000 probabilities:', product)
print('sum of 3,000 logarithms:       ', round(log_likelihood(0.7, many), 1))"""

CODE_COMPARE = """import random
random.seed(0)

def error(estimate, n, trials=4000):
    total = 0
    for _ in range(trials):
        true_rate = random.betavariate(6, 6)    # most products have a return rate near 50%
        returned = sum(random.random() < true_rate for _ in range(n))
        total += (estimate(returned, n) - true_rate) ** 2
    return (total / trials) ** 0.5

mle = lambda k, n: k / n
map_ = lambda k, n: (k + 5) / (n + 10)          # 5 + 5 imaginary customers

print('customers   typical error MLE   typical error MAP')
for n in [2, 5, 20, 100, 500]:
    print(f'{n:>9}   {error(mle, n):>17.3f}   {error(map_, n):>17.3f}')"""

OUT_GRID, OUT_COMPARE = run(CODE_GRID), run(CODE_COMPARE)
print(OUT_GRID, OUT_COMPARE, sep="\n")
assert "product of 3,000 probabilities: 0.0" in OUT_GRID and "values: 0.7 |" in OUT_GRID
_c = [[float(v) for v in r.split()] for r in OUT_COMPARE.split("\n")[1:]]
assert _c[0][1] > 2 * _c[0][2] and abs(_c[-1][1] - _c[-1][2]) < 0.002

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np


def gaussian_nll(x, mean, var):
    # TODO: the negative log-likelihood of all values under N(mean, var), as a float.
    # For one value: 0.5 * log(2 * pi * var) + (x - mean)^2 / (2 * var). Add them all up.
    pass


def gaussian_mle(x):
    # TODO: return (mean, variance) with the smallest negative log-likelihood
    pass


def rate_mle(successes, n):
    # TODO: the most likely success rate
    pass


def rate_map(successes, n, yes, no):
    # TODO: the MAP estimate. The prior acts like extra customers seen before:
    # `yes` imaginary successes and `no` imaginary failures.
    pass


def fit_map(X, y, noise_var, prior_var):
    # TODO: a linear model y = X w + noise, with the prior w_j ~ N(0, prior_var).
    # With lam = noise_var / prior_var, the MAP weights solve
    #   (X^T X + lam * I) w = X^T y
    # A huge prior_var gives ordinary least squares: the maximum likelihood solution.
    pass


rng = np.random.default_rng(3)
waiting = rng.normal(6, 2, 40)                    # true mean 6, true variance 4
result = gaussian_mle(waiting)
if result:
    print("MLE: mean %.2f, variance %.2f" % result)
    for mean, var in [result, (6.0, 4.0), (5.0, 4.0), (6.0, 9.0)]:
        print(f"  mean {mean:.2f}, variance {var:.2f} -> negative log-likelihood", gaussian_nll(waiting, mean, var))

print("3 of 3 customers came back. MLE:", rate_mle(3, 3), " MAP:", rate_map(3, 3, 5, 5))

# Only 8 examples for 5 weights. A single data set can be lucky, so we average over 300 of them.
true_w = np.array([1.0, -1.0, 0.5, 0.0, 0.0])
for prior_var in [1e9, 1.0, 0.5, 0.01]:
    distances = []
    for _ in range(300):
        X = rng.normal(size=(8, 5))
        y = X @ true_w + rng.normal(0, 1, 8)
        w = fit_map(X, y, 1.0, prior_var)
        if w is not None:
            distances.append(np.linalg.norm(w - true_w))
    if distances:
        print(f"prior variance {prior_var:g}: average distance to the true weights {np.mean(distances):.2f}")
'''
M1_TESTS = """import numpy as np
_v = gaussian_nll([0.0], 0.0, 1.0)
assert _v is not None, 'gaussian_nll returns nothing yet'
assert abs(_v - 0.5 * np.log(2 * np.pi)) < 1e-9
assert abs(gaussian_nll([1.0, 3.0], 2.0, 4.0) - (np.log(8 * np.pi) + 0.25)) < 1e-9, 'var is the variance, not the standard deviation. Sum over all values'
_x = np.array([2.0, 4.0, 6.0, 8.0])
_m = gaussian_mle(_x)
assert _m is not None, 'gaussian_mle returns nothing yet'
assert np.allclose(_m, (5, 5)), 'maximum likelihood divides by n, not by n - 1'
_y = np.random.default_rng(0).normal(3, 2, 50)
_a, _b = gaussian_mle(_y)
_best = gaussian_nll(_y, _a, _b)
assert all(gaussian_nll(_y, _a + d, _b * f) > _best for d, f in [(0.1, 1), (-0.1, 1), (0, 1.1), (0, 0.9)]), 'other values must not be more likely than the MLE'"""
M2_TESTS = """assert rate_mle(7, 10) is not None, 'rate_mle returns nothing yet'
assert abs(rate_mle(7, 10) - 0.7) < 1e-12
_r = rate_map(3, 3, 5, 5)
assert _r is not None, 'rate_map returns nothing yet'
assert abs(_r - 8 / 13) < 1e-12, 'add the imaginary successes on top, and ALL imaginary customers below'
assert abs(rate_map(6, 10, 4, 6) - 0.5) < 1e-12
assert abs(rate_map(1, 4, 0, 5) - 1 / 9) < 1e-12
assert abs(rate_map(7, 10, 0, 0) - rate_mle(7, 10)) < 1e-12, 'without a prior, MAP is maximum likelihood'
assert abs(rate_map(7000, 10000, 5, 5) - 0.7) < 1e-3, 'with a lot of data, the prior hardly matters'"""
M3_TESTS = """import numpy as np
_w = fit_map([[1.0], [2.0]], [2.0, 4.0], 5.0, 1.0)
assert _w is not None, 'fit_map returns nothing yet'
assert np.allclose(_w, [1.0]), 'here X^T X = 5, lam = 5 and X^T y = 10, so w = 10 / 10'
_r = np.random.default_rng(1)
_X = _r.normal(size=(20, 3))
_y = _X @ np.array([1.0, 2.0, -1.0]) + _r.normal(0, 0.5, 20)
_ols = np.linalg.lstsq(_X, _y, rcond=None)[0]
assert np.allclose(fit_map(_X, _y, 0.25, 1e12), _ols, atol=1e-6), 'a very wide prior must give least squares'
_a, _b = fit_map(_X, _y, 0.25, 1.0), fit_map(_X, _y, 0.25, 0.01)
assert np.linalg.norm(_b) < np.linalg.norm(_a) < np.linalg.norm(_ols), 'a narrower prior must pull the weights towards 0: lam = noise_var / prior_var'
_J = lambda w, s, t: np.sum((_y - _X @ w) ** 2) / (2 * s) + np.sum(w ** 2) / (2 * t)
_w = fit_map(_X, _y, 0.25, 0.1)
assert all(_J(_w + d, 0.25, 0.1) > _J(_w, 0.25, 0.1) for d in np.vstack([np.eye(3), -np.eye(3)]) * 0.01), 'the result must have the largest posterior'"""
_ns = {}
_sol = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "04-mle-and-map.apply.py"), encoding="utf-8").read()
exec(_sol, _ns)
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)
_demo = run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("rng = np.random"):])
print(_demo)
_dist = [float(r.split()[-1]) for r in _demo.split("\n")[-4:]]
assert _dist[1] < 0.8 * _dist[0] and _dist[2] < 0.8 * _dist[0] and _dist[3] > _dist[2]

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
_LIK = "(x/h)^(h*n)*((1 - x)/(1 - h))^((1 - h)*n)"
_POST_M = "((h*n + s)/(n + 2*s))"

chapter = {
    "id": "mf-mle-map",
    "slug": "04-mle-and-map",
    "title": "Maximum Likelihood and MAP",
    "glossary": [
        {"term": "likelihood", "definition": "The probability (or density) of the observed data, seen as a function of the parameters: $L(\\theta) = p(\\text{data} \\mid \\theta)$."},
        {"term": "maximum likelihood", "definition": "Choosing the parameters under which the observed data is most probable. Short: MLE."},
        {"term": "log-likelihood", "definition": "The logarithm of the likelihood. It turns a product into a sum and has its maximum at the same place."},
        {"term": "negative log-likelihood", "definition": "The log-likelihood with a minus sign, so that it can be minimised like a loss. Short: NLL."},
        {"term": "prior", "definition": "What you believe about the parameters before seeing the data, written as a distribution $p(\\theta)$."},
        {"term": "posterior", "definition": "What you believe after seeing the data: $p(\\theta \\mid \\text{data}) \\propto p(\\text{data} \\mid \\theta)\\,p(\\theta)$."},
        {"term": "MAP", "definition": "Maximum a posteriori: choosing the parameters with the largest posterior."},
        {"term": "pseudo-counts", "definition": "Imaginary observations that represent a prior, for example \"5 yes and 5 no, seen before\"."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Three Out of Three",
                 "content": "Meena's new rose lassi has had three customers so far, and all three came back for a second one.\n\n\"One hundred percent!\" cheers her niece. \"Everybody comes back!\" She isn't completely wrong: of all possible return rates, 100% explains these three visits best.\n\nMeena smiles. \"I've sold drinks for twenty years. Usually about half of the people come back. Three customers won't make me believe in a miracle. But if it's still like this after a hundred, then I will.\"\n\nThe niece uses **maximum likelihood**: only the data counts. Meena uses **MAP**: data plus experience. Behind these two ideas hides the answer to a question that we've left open so far: where do loss functions actually come from?"},
                {"id": "u-lik", "type": "callout",
                 "data": {"variant": "definition", "label": "Likelihood: turn the question round",
                          "body": "In probability, we know the parameters and ask about the data: *with a return rate of $p = 0.7$, how probable is \"7 of 10\"?*\n\nIn learning, we know the data and ask about the parameters: *7 of 10 came back. Which $p$ explains that best?*\n\nThe **[[likelihood]]** uses the same formula, but now the data is fixed and $\\theta$ is the variable:\n\n$$L(\\theta) = p(\\text{data} \\mid \\theta).$$\n\nFor ten particular customers, 7 of whom came back, it is $L(p) = p^7 (1 - p)^3$."}},
                {"id": "u-we-lik", "type": "worked-example", "title": "Which return rate explains the data best?",
                 "data": [
                     {"label": "The data", "content": "7 of 10 customers came back: $L(p) = p^7(1 - p)^3$."},
                     {"label": "Try a rate of 0.5", "content": "$L(0.5) = 0.5^{10} \\approx 0.00098$."},
                     {"label": "Try a rate of 0.7", "content": "$L(0.7) = 0.7^7 \\cdot 0.3^3 \\approx 0.00222$: about 2.3 times as much."},
                     {"label": "Try a rate of 0.9", "content": "$L(0.9) = 0.9^7 \\cdot 0.1^3 \\approx 0.00048$. Too high again."}],
                 "meta": {"insight": "The absolute numbers are tiny and don't matter. Only the comparison counts."}},
                {"id": "u-viz-lik", "type": "visualizer", "title": "The likelihood of a return rate",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 1, "label": "return rate p"},
                     "y": {"min": 0, "max": 1.15, "label": "likelihood (highest = 1)"},
                     "params": [{"name": "h", "min": 0.05, "max": 0.95, "step": 0.05, "value": 0.7, "label": "observed share"},
                                {"name": "n", "min": 1, "max": 200, "step": 1, "value": 10, "label": "customers"}],
                     "functions": [{"expr": _LIK, "label": "likelihood", "color": PURPLE}],
                     "points": [{"x": "h", "y": "1", "label": "maximum", "color": ORANGE}],
                     "instructions": "The best rate is always the observed share. But look at the *width*: with 10 customers, many rates explain the data nearly as well. Go up to 200 customers, and only a narrow range is left. More data doesn't just give an answer, it gives a more certain one."}}},
                {"id": "u-mle", "type": "callout",
                 "data": {"variant": "definition", "label": "Maximum likelihood",
                          "body": "**[[maximum likelihood]]** (MLE) chooses the parameters under which the observed data is most probable:\n\n$$\\hat\\theta_{MLE} = \\arg\\max_\\theta \\prod_{i=1}^{N} p(x_i \\mid \\theta).$$\n\nThe product is correct if the examples are independent (i.i.d., B1.2). Products of many small numbers are unpleasant, so we take the logarithm:\n\n$$\\hat\\theta_{MLE} = \\arg\\max_\\theta \\sum_{i=1}^{N} \\ln p(x_i \\mid \\theta).$$\n\nThis is the **[[log-likelihood]]**. The logarithm is increasing, so the maximum stays at the same place."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "A computer multiplies 3,000 probabilities, each of them 0.3 or 0.7. What does it get?",
                 "data": {"options": ["About 0.5", "A small but useful number", "Exactly 0", "An error message"],
                          "answer": "Exactly 0.",
                          "explanation": "The true value is far smaller than anything a normal floating point number can hold, so it's rounded to 0, for *every* $\\theta$. Then nothing can be compared any more. The sum of the logarithms is an ordinary number, around $-1{,}800$. That's why all software works with logs."}},
                {"id": "u-derive", "type": "callout",
                 "data": {"variant": "theorem", "label": "MLE for a rate: just the share",
                          "body": "If $k$ of $n$ customers came back, the maximum likelihood estimate of the rate is\n\n$$\\hat p = \\frac{k}{n}.$$",
                          "proof": "The log-likelihood is $\\ell(p) = k\\ln p + (n - k)\\ln(1 - p)$. Its derivative is $\\frac{k}{p} - \\frac{n - k}{1 - p}$. Set it to 0 and multiply by $p(1 - p)$: $k(1 - p) = (n - k)p$, so $k = np$. The function is concave, so this is the maximum."}},
                {"id": "u-gauss", "type": "callout",
                 "data": {"variant": "theorem", "label": "MLE for a normal distribution",
                          "body": "If the values come from $\\mathcal{N}(\\mu, \\sigma^2)$, the most likely parameters are\n\n$$\\hat\\mu = \\frac1N\\sum_i x_i, \\qquad \\hat\\sigma^2 = \\frac1N \\sum_i (x_i - \\hat\\mu)^2.$$\n\nMean and average squared distance: the formulas you know, now with a reason.\n\nNote the $\\frac1N$. In A5.9 we divided by $N - 1$ to get an unbiased estimate. The most likely variance is, on average, slightly too small. With large $N$, the difference disappears.",
                          "proof": "The log-likelihood is $-\\frac{N}{2}\\ln(2\\pi\\sigma^2) - \\frac{1}{2\\sigma^2}\\sum_i (x_i - \\mu)^2$. For any $\\sigma^2$, the best $\\mu$ makes the sum of squares smallest, and that's the average. Then set the derivative with respect to $\\sigma^2$ to 0: $\\frac{N}{2\\sigma^2} = \\frac{1}{2\\sigma^4}\\sum_i (x_i - \\hat\\mu)^2$, which gives $\\hat\\sigma^2$."}},
                {"id": "u-viz-gauss", "type": "visualizer", "title": "Fit the bell curve to four waiting times",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -3, "max": 13, "label": "waiting time (minutes)"},
                     "y": {"min": 0, "max": 0.4, "label": "density"},
                     "params": [{"name": "m", "min": 0, "max": 10, "step": 0.1, "value": 2, "label": "mean μ"},
                                {"name": "s", "min": 1, "max": 5, "step": 0.1, "value": 1.5, "label": "standard deviation σ"}],
                     "functions": [{"expr": "exp(-(x - m)^2/(2*s^2))/(s*sqrt(2*pi))", "label": "N(μ, σ²)", "color": PURPLE}],
                     "points": [{"x": str(v), "y": f"exp(-({v} - m)^2/(2*s^2))/(s*sqrt(2*pi))", "color": ORANGE} for v in X],
                     "instructions": "The data is 2, 4, 6 and 8. The height of each orange point is the density of that value, and the likelihood is the product of the four heights. So *all* points should be high; a single one near 0 ruins the product. Move the curve. The best choice is $\\mu = 5$ and $\\sigma = \\sqrt5 \\approx 2.2$: wide enough to reach all of them, but not wider."}}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: MLE by hand",
                 "data": {"steps": [
                     {"content": "The waiting times are 2, 4, 6 and 8 minutes, and we assume a normal distribution."},
                     {"blank": True, "prompt": "$\\hat\\mu = \\;?$", "format": "numeric", "answer": "5"},
                     {"blank": True, "prompt": "The sum of the squared distances from the mean is $\\;?$", "format": "numeric", "answer": "20"},
                     {"blank": True, "prompt": "$\\hat\\sigma^2 = \\;?$", "format": "numeric", "answer": "5"}],
                     "explanation": "$20/4 = 5$. The unbiased version would be $20/3 \\approx 6.67$."}},
                {"id": "u-loss", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Where loss functions come from",
                          "body": "Now the big moment. Suppose the target is the model's prediction plus normally distributed noise: $y_i = f_\\theta(\\mathbf{x}_i) + \\varepsilon_i$. Then the **[[negative log-likelihood]]** is\n\n$$-\\ln L(\\theta) = \\frac{1}{2\\sigma^2}\\sum_i \\big(y_i - f_\\theta(\\mathbf{x}_i)\\big)^2 + \\text{const}.$$\n\nMinimising it is the same as minimising the **sum of squared errors**. So the squared loss isn't arbitrary: it's maximum likelihood with normal noise.\n\nThe general rule: **choose a distribution for the target, take the negative logarithm, and you have a loss.**"}},
                {"id": "u-table", "type": "comparison", "title": "Assumption in, loss function out",
                 "data": {"headers": ["Target", "Assumed distribution", "Resulting loss"],
                          "items": [["an amount", "normal", "squared error"],
                                    ["an amount, with some extreme outliers", "Laplace (heavier tails)", "absolute error"],
                                    ["yes or no", "Bernoulli", "binary cross-entropy"],
                                    ["one of $K$ classes", "categorical", "cross-entropy"],
                                    ["a count", "Poisson", "Poisson loss"]]}},
                {"id": "u-counter", "type": "counterexample", "title": "Most likely isn't always sensible",
                 "meta": {"misconception": "Maximum likelihood gives the best estimate, because it fits the data best.",
                          "correction": "3 of 3 customers came back, so the MLE says 100%. According to this model, it's *impossible* that the next customer doesn't return. If it happens anyway, the log-loss is infinite. With little data, \"fits best\" also means \"fits the accidents best\": that's overfitting (B1.3), here with a single parameter. We need something that puts on the brakes."}},
                {"id": "u-map", "type": "callout",
                 "data": {"variant": "definition", "label": "MAP: data plus prior knowledge",
                          "body": "Write down what you believe *before* seeing the data, as a distribution over the parameters: the **[[prior]]** $p(\\theta)$. Bayes' rule (A5.2) combines it with the likelihood into the **[[posterior]]**:\n\n$$p(\\theta \\mid \\text{data}) \\propto p(\\text{data} \\mid \\theta)\\;p(\\theta).$$\n\n**[[MAP]]** chooses the $\\theta$ at which the posterior is largest. In logarithms:\n\n$$\\hat\\theta_{MAP} = \\arg\\max_\\theta \\Big[\\sum_i \\ln p(x_i \\mid \\theta) + \\ln p(\\theta)\\Big].$$\n\nThe first part is maximum likelihood. The second is a correction that keeps away from implausible values. With a completely flat prior, MAP and MLE are the same."}},
                {"id": "u-pseudo", "type": "callout",
                 "data": {"variant": "key-idea", "label": "A prior is like imaginary customers",
                          "body": "For rates, the prior has a very simple meaning. Meena's experience, \"usually about half\", acts as if she'd already seen 5 customers who came back and 5 who didn't. These **[[pseudo-counts]]** are simply added:\n\n$$\\hat p_{MAP} = \\frac{k + a}{n + a + b}$$\n\nwith $a$ imaginary successes and $b$ imaginary failures. For 3 out of 3: $\\frac{3 + 5}{3 + 10} \\approx 0.62$. A good sign, but no miracle.\n\n(In formulas, this prior is a Beta distribution with the parameters $a + 1$ and $b + 1$.)"}},
                {"id": "u-we-map", "type": "worked-example", "title": "How the data wins over the prior",
                 "data": [
                     {"label": "7 of 10", "content": "MLE: $0.7$. MAP with 5 + 5 imaginary customers: $\\frac{7 + 5}{10 + 10} = 0.6$. Half of the information comes from the prior."},
                     {"label": "70 of 100", "content": "MLE: $0.7$. MAP: $\\frac{75}{110} \\approx 0.68$."},
                     {"label": "700 of 1,000", "content": "MLE: $0.7$. MAP: $\\frac{705}{1010} \\approx 0.698$. The prior hardly matters any more."}],
                 "meta": {"insight": "A prior helps when data is scarce and gets out of the way when there's plenty."}},
                {"id": "u-viz-map", "type": "visualizer", "title": "Prior × likelihood → posterior",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 1, "label": "return rate p"},
                     "y": {"min": 0, "max": 1.15, "label": "relative height (highest = 1)"},
                     "params": [{"name": "h", "min": 0.05, "max": 0.95, "step": 0.05, "value": 0.9, "label": "observed share"},
                                {"name": "n", "min": 1, "max": 200, "step": 1, "value": 10, "label": "customers"},
                                {"name": "s", "min": 0, "max": 30, "step": 1, "value": 5, "label": "imaginary customers of each kind"}],
                     "functions": [{"expr": "(4*x*(1 - x))^s", "label": "prior", "color": GREY, "dashed": True},
                                   {"expr": _LIK, "label": "likelihood", "color": BLUE},
                                   {"expr": f"(x/{_POST_M})^(h*n + s)*((1 - x)/(1 - {_POST_M}))^((1 - h)*n + s)", "label": "posterior", "color": PURPLE}],
                     "points": [{"x": "h", "y": "1", "label": "MLE", "color": BLUE}, {"x": _POST_M, "y": "1", "label": "MAP", "color": PURPLE}],
                     "instructions": "The posterior lies between the prior and the likelihood. Raise the number of customers: the purple curve moves over to the blue one. Raise the imaginary customers: the prior becomes more stubborn. Set them to 0: MAP and MLE are the same."}}},
                {"id": "u-reg", "type": "callout",
                 "data": {"variant": "theorem", "label": "Regularization is a prior",
                          "body": "For a linear model, take the prior \"weights are probably small\": $w_j \\sim \\mathcal{N}(0, \\tau^2)$. With normal noise of variance $\\sigma^2$, the MAP estimate minimises\n\n$$\\sum_i (y_i - \\mathbf{w}^T\\mathbf{x}_i)^2 + \\lambda \\lVert\\mathbf{w}\\rVert^2, \\qquad \\lambda = \\frac{\\sigma^2}{\\tau^2}.$$\n\nThat's exactly **ridge regression** (B2.4). A narrow prior (small $\\tau^2$) or noisy data (large $\\sigma^2$) gives a large $\\lambda$. With a Laplace prior instead, you get the absolute values of the **lasso**.",
                          "proof": "The negative log-posterior is $\\frac{1}{2\\sigma^2}\\sum_i (y_i - \\mathbf{w}^T\\mathbf{x}_i)^2 + \\frac{1}{2\\tau^2}\\lVert\\mathbf{w}\\rVert^2 + \\text{const}$. Multiplying by $2\\sigma^2$ doesn't move the minimum and gives the formula."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "15 of 25 customers came back. What is the maximum likelihood estimate of the return rate?",
                          "format": "numeric", "answer": "0.6", "tolerance": 0.001,
                          "explanation": "$15/25 = 0.6$."}},
                {"id": "u-pitfall-prob", "type": "pitfall",
                 "meta": {"misconception": "The likelihood $L(0.7)$ is the probability that $p = 0.7$.",
                          "correction": "It's the probability of the *data*, if $p$ were $0.7$. As a function of $p$, the likelihood isn't a distribution: the area under it isn't 1. To speak about the probability of parameter values, you need a prior and Bayes' rule. That's the posterior."}},
                {"id": "u-pitfall-prior", "type": "pitfall",
                 "meta": {"misconception": "A prior is cheating. Without one, the analysis is objective.",
                          "correction": "Maximum likelihood makes assumptions as well: the kind of distribution, the features, the shape of the model. A prior states one more assumption openly, so that others can discuss it. What would be cheating: choosing the prior *after* seeing the result you'd like. In practice, the strength of the prior is chosen like any hyperparameter, with validation data."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "The whole posterior, not only its peak",
                 "content": "MAP keeps one number and throws the rest of the posterior away. A fully **Bayesian** approach keeps the whole distribution.\n\nThat has advantages. You know how uncertain you are. And for predictions, you average over all plausible parameters:\n\n$$p(x_{new} \\mid \\text{data}) = \\int p(x_{new} \\mid \\theta)\\;p(\\theta \\mid \\text{data})\\;d\\theta.$$\n\nFor 3 of 3 customers and a flat prior, the MLE and the MAP estimate for the next customer are both 100%. The average over the posterior is $\\frac{3 + 1}{3 + 2} = 80\\%$. This is known as Laplace's rule of succession.\n\nThe disadvantage: the integral can only be solved exactly in special cases. For large models, people use approximations or random sampling, which is much more work. That's why MAP, in the form of a regularized loss, is so popular.\n\n**A subtle point.** The peak of a density depends on the scale you use. If you describe the same situation with $\\ln p$ instead of $p$, the MAP estimate can move. The MLE doesn't have this problem.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**One principle, many models.** Linear regression, logistic regression, softmax classifiers and neural networks are nearly all trained with maximum likelihood, even if the code only says `mse_loss` or `cross_entropy`. Language models, too: they maximise the probability of the next word.\n\n**Choosing a loss.** Instead of asking \"which loss is popular?\", ask \"what does the noise look like?\". Many outliers? Then normal noise is a bad assumption, and the absolute error fits better.\n\n**Weight decay.** The $\\lambda\\lVert\\mathbf{w}\\rVert^2$ in neural networks can be read as a normal prior on the weights.\n\n**Rare words.** A spam filter that has never seen \"invoice\" in a spam mail would give it the probability 0 and so rule out spam completely. Adding 1 to every count prevents this: pseudo-counts, known as *Laplace smoothing* (B3.2).\n\n**Ratings in shops.** A product with one 5-star review shouldn't rank above one with 4.8 stars from 2,000 reviews. Many ranking formulas add a few imaginary average reviews. That's MAP in everyday life."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "Likelihood: how probable the data is, as a function of the parameters.",
                     "MLE chooses the parameters that make the data most probable. For rates it's the share, and for a normal distribution the mean and the average squared distance.",
                     "We maximise the sum of logarithms, because products of many probabilities become 0 in the computer.",
                     "Negative log-likelihood is a loss: normal noise gives the squared error, and classes give the cross-entropy.",
                     "MAP adds a prior. For rates it works like imaginary customers.",
                     "A normal prior on the weights is ridge regularization.",
                     "The prior matters with little data and fades with a lot of data."],
                     "formulas": ["\\hat\\theta_{MLE} = \\arg\\max_\\theta \\sum_i \\ln p(x_i \\mid \\theta)",
                                  "p(\\theta \\mid D) \\propto p(D \\mid \\theta)\\,p(\\theta)",
                                  "\\hat p_{MAP} = \\frac{k + a}{n + a + b}",
                                  "\\lambda = \\frac{\\sigma^2}{\\tau^2}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Maximum likelihood for four waiting times",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 2, "variable": "mean", "answer": "5.0"},
                                      {"atStep": 4, "variable": "variance", "answer": "5.0"}]}},
                {"id": "r-code-grid", "type": "runnable-code", "title": "Try many rates, and see why we need logarithms",
                 "data": {"code": CODE_GRID, "editable": True, "packages": [], "expectedOutput": OUT_GRID}},
                {"id": "r-code-compare", "type": "runnable-code", "title": "Niece against Meena: who is closer to the truth?",
                 "data": {"code": CODE_COMPARE, "editable": True, "packages": [], "expectedOutput": OUT_COMPARE}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["7 of 10 customers came back, so $L(p) = p^7(1 - p)^3$.",
                                    "The likelihood is largest at $p = 0.7$, with $L(0.7) \\approx 0.0022$.",
                                    "So the probability that $p$ is $0.7$ is only $0.22\\%$.",
                                    "This means we can't trust the estimate."],
                          "errorLine": 2,
                          "explanation": "$0.0022$ is the probability of this exact sequence of ten customers *if* $p = 0.7$. It says nothing about the probability of $p$. Every sequence of ten is improbable. What counts is that $0.7$ makes the data more probable than any other value."}},
                {"id": "r-matching", "type": "matching", "title": "Match the assumption to its consequence",
                 "data": {"left": ["Normal noise", "Yes/no target", "Noise with extreme outliers (Laplace)", "Normal prior on the weights", "Flat prior"],
                          "right": ["Squared error", "Cross-entropy", "Absolute error", "Ridge penalty", "MAP = maximum likelihood"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "The likelihood gives the loss, and the prior gives the regularization."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "What is a likelihood?", "back": "The probability of the data, as a function of the parameters."},
                     {"front": "MLE for $k$ successes in $n$ trials", "back": "$k/n$."},
                     {"front": "MLE for a normal distribution", "back": "The average, and the average squared distance (divided by $N$)."},
                     {"front": "Why logarithms?", "back": "Products become sums, so nothing is rounded to 0, and derivatives are easy."},
                     {"front": "MAP in one line", "back": "Maximise the log-likelihood plus the log-prior."},
                     {"front": "What does a normal prior on the weights give?", "back": "An $\\ell_2$ penalty with $\\lambda = \\sigma^2/\\tau^2$."},
                     {"front": "When does the prior matter most?", "back": "With little data."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain why training with the squared error is a hidden assumption about the noise.",
                          "minChars": 80,
                          "modelAnswer": "If the targets scatter around the prediction like a normal distribution, then the probability of the data gets smaller with the square of each error. Making the data as probable as possible is then the same as making the sum of the squared errors as small as possible. So whoever uses the squared error behaves as if the noise were normal. If there are many extreme outliers, this assumption is wrong, and another loss fits better.",
                          "rubric": ["Normal noise leads to squared errors in the log-likelihood", "Maximising the likelihood = minimising the squared error", "Mentions that other noise calls for another loss"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "help",
                 "instruction": "Product A has one review with 5 stars, and product B has 4.7 stars from 300 reviews. The average over all products is 4.0. Suggest a fair score with 10 imaginary reviews, and compute it for both.",
                 "solution": "Add 10 imaginary reviews of 4.0 stars. A: $\\frac{1 \\cdot 5 + 10 \\cdot 4}{11} \\approx 4.09$. B: $\\frac{300 \\cdot 4.7 + 10 \\cdot 4}{310} \\approx 4.68$. Now B is ahead, as most people would expect. Without the prior, A would lead with 5.0."},
                {"id": "r-p2", "iconName": "calculator",
                 "instruction": "From experience, Meena expects about 40 cups a day at a new place, give or take 5 (prior $\\mathcal{N}(40, 5^2)$). The first 4 days have an average of 52, and single days scatter with $\\sigma = 10$. The MAP estimate weights the data with $\\frac{n}{\\sigma^2}$ and the prior with $\\frac{1}{\\tau^2}$. What does she get?",
                 "solution": "Data: $\\frac{4}{100} = 0.04$. Prior: $\\frac{1}{25} = 0.04$. Both have the same weight, so the estimate lies in the middle: $\\frac{52 + 40}{2} = 46$ cups. Four noisy days carry as much information as her experience. After 40 days, the data would weigh ten times as much."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "A colleague trains with the squared error. One day in the data has 5,000 cups instead of 50, a typing mistake. Explain in terms of the likelihood why this single value ruins the fit.",
                 "solution": "The squared error assumes normal noise. Under a normal distribution, a value that far away is practically impossible. To make it less impossible, the fit bends strongly towards it, at the expense of all other days. A distribution with heavier tails expects a few such values. It leads to the absolute error, which barely reacts. (And the typing mistake should of course be corrected.)"},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "12 of 20 customers came back. What is the maximum likelihood estimate of the rate?",
                     "answer": "0.6", "tolerance": 0.001, "hint": "$k/n$."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "Three customers: yes, yes, no. What is the likelihood of exactly this sequence for $p = 0.5$?",
                     "answer": "0.125", "tolerance": 0.0005, "hint": "Multiply three probabilities."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "The data is 1 and 5, from a normal distribution. What is the maximum likelihood estimate of the *variance*?",
                     "answer": "4", "tolerance": 0.001, "hint": "The mean is 3. Divide by $n = 2$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "9 of 10 customers came back. The prior corresponds to 5 imaginary successes and 5 failures. What is the MAP estimate?",
                     "answer": "0.7", "tolerance": 0.001, "hint": "$\\frac{9 + 5}{10 + 10}$."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "The noise has the variance $\\sigma^2 = 6$, and the prior on the weights has the variance $\\tau^2 = 2$. Which $\\lambda$ belongs to this in ridge regression?",
                     "answer": "3", "tolerance": 0.001, "hint": "$\\lambda = \\sigma^2/\\tau^2$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `log_likelihood(p, data)` for a list of zeros and ones: the sum of $\\ln p$ for every 1 and $\\ln(1 - p)$ for every 0. Round to 3 decimals.",
                     "initialCode": "import math\n\ndef log_likelihood(p, data):\n    # TODO\n    pass\n\nprint(log_likelihood(0.5, [1, 1, 0]), log_likelihood(0.7, [1, 1, 0]))",
                     "solution": "import math\n\ndef log_likelihood(p, data):\n    return round(sum(math.log(p if d == 1 else 1 - p) for d in data), 3)\n\nprint(log_likelihood(0.5, [1, 1, 0]), log_likelihood(0.7, [1, 1, 0]))",
                     "expected": "-2.079 -1.917",
                     "tests": "import math\nassert log_likelihood(0.5, [1, 1, 0]) == -2.079\nassert log_likelihood(0.7, [1, 1, 0]) == -1.917\nassert abs(log_likelihood(0.9, [0]) - math.log(0.1)) < 0.001, 'a 0 has the probability 1 - p'\nassert abs(log_likelihood(0.7, [1, 0] * 2000) - 2000 * math.log(0.21)) < 0.01, 'add logarithms. A product of 4,000 probabilities becomes 0'",
                     "hints": ["`math.log` is the natural logarithm."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `smoothed_shares(counts)`: `counts` maps words to how often they occurred. Add 1 to every count (Laplace smoothing) and return a dictionary with the shares, rounded to 3 decimals.",
                     "initialCode": "def smoothed_shares(counts):\n    # TODO\n    pass\n\nprint(smoothed_shares({'offer': 5, 'hello': 2, 'invoice': 0}))",
                     "solution": "def smoothed_shares(counts):\n    total = sum(counts.values()) + len(counts)\n    return {word: round((c + 1) / total, 3) for word, c in counts.items()}\n\nprint(smoothed_shares({'offer': 5, 'hello': 2, 'invoice': 0}))",
                     "expected": "{'offer': 0.6, 'hello': 0.3, 'invoice': 0.1}",
                     "tests": "assert smoothed_shares({'offer': 5, 'hello': 2, 'invoice': 0}) == {'offer': 0.6, 'hello': 0.3, 'invoice': 0.1}\n_s = smoothed_shares({'a': 0, 'b': 0})\nassert _s == {'a': 0.5, 'b': 0.5}, 'without any data, all words are equally probable'\nassert abs(sum(smoothed_shares({'a': 7, 'b': 1, 'c': 0, 'd': 0}).values()) - 1) < 0.01, 'the shares must add up to 1: the total grows by one per word'",
                     "hints": ["The new total is the old total plus the number of words."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "You have 100,000 observations of a rate. How different are MLE and MAP with 5 + 5 imaginary observations?",
                     "options": ["Very different", "Practically equal", "MAP is always 0.5", "MLE can't be computed"], "correctAnswer": 1,
                     "explanation": "Ten imaginary observations don't count against 100,000 real ones."},
                    {"id": "pcon-2", "question": "Which assumption leads to the squared error as a loss?",
                     "options": ["The features are normally distributed", "The weights are small", "The noise in the target is normally distributed, with the same variance everywhere", "The data has no outliers in the features"], "correctAnswer": 2,
                     "explanation": "What counts is the distribution of the target around the prediction, not that of the features."},
                    {"id": "pcon-3", "question": "You believe very firmly that the weights are close to 0. What does this mean for the ridge parameter $\\lambda$?",
                     "options": ["$\\lambda$ is large", "$\\lambda$ is small", "$\\lambda = 0$", "$\\lambda$ doesn't depend on it"], "correctAnswer": 0,
                     "explanation": "A firm belief is a narrow prior: small $\\tau^2$, and so a large $\\lambda = \\sigma^2/\\tau^2$."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? Select all.",
             "options": ["Maximising the likelihood and the log-likelihood gives the same parameters", "The likelihood is the probability of the parameters", "With normal noise, maximum likelihood means minimising the squared error", "MAP ignores the data if a prior is given", "Ridge regularization can be read as a normal prior on the weights"],
             "correctAnswer": [0, 2, 4],
             "explanation": "The likelihood is about the data, and MAP combines data and prior."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "18 of 24 customers came back. What is the maximum likelihood estimate of the return rate?",
             "correctAnswer": "0.75", "tolerance": 0.001,
             "explanation": "$18/24 = 0.75$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "The more data you have, the more the prior determines the MAP estimate.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: the log-likelihood grows with every example, while the log-prior stays the same. So the data takes over."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "The values 3, 5 and 10 come from a normal distribution. What is the maximum likelihood estimate of the mean?",
             "correctAnswer": "6", "tolerance": 0.001,
             "explanation": "The average: $18/3 = 6$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "Two coins: one shows heads 2 times in 2 tosses, and the other 95 times in 100. For which one does a prior \"coins are usually fair\" change the estimate more?",
             "options": ["For both equally", "For the second one", "For neither", "For the first one, because two tosses carry little information"], "correctAnswer": 3,
             "explanation": "With imaginary tosses 5 + 5, the first goes from 100% to 58%, and the second from 95% to 91%."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "6 of 10 customers came back. The prior corresponds to 4 imaginary successes and 6 imaginary failures. What is the MAP estimate?",
             "correctAnswer": "0.5", "tolerance": 0.001,
             "explanation": "$\\frac{6 + 4}{10 + 10} = 0.5$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "With 20 examples this works. With 20,000, every parameter gets the score 0. Why?",
             "code": "def score(theta, data):\n    return np.prod(probability(data, theta))",
             "options": ["`np.prod` only works for small arrays", "The product of many probabilities is rounded to 0; use `np.sum(np.log(...))` instead", "The probabilities are negative", "The data must be sorted"], "correctAnswer": 1,
             "explanation": "This is called underflow. The log-likelihood has its maximum at the same place and stays an ordinary number."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "A new medicine helped 4 of 4 patients. A report says: \"Success rate 100%.\" What do you say?",
             "options": ["Correct, the numbers prove it", "The rate must be 50%, because there are two outcomes", "100% is the maximum likelihood estimate, but with 4 patients many other rates fit nearly as well. Give an uncertainty, or combine it with earlier knowledge", "One should use the median"], "correctAnswer": 2,
             "explanation": "Even with a true rate of 80%, 4 of 4 would happen in about 41% of cases ($0.8^4$)."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps from an assumption to a trained model.",
             "items": ["Take the negative logarithm of the likelihood: that's the loss", "Choose a distribution for the target, given the prediction", "Minimise the loss over the parameters", "Write down the likelihood of all examples as a product"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Distribution, likelihood, negative log, minimise."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"What's the difference between MLE and MAP, and how are they connected to loss functions and regularization?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["MLE chooses the parameters that make the data most probable; MAP also takes a prior into account and maximises likelihood times prior",
                               "The negative log-likelihood is the loss: normal noise gives the squared error, and categories give the cross-entropy",
                               "The negative log-prior is the regularization: a normal prior gives an L2 penalty; it matters with little data and fades with more data"],
             "explanation": "Definitions, loss, regularization."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**From an assumption to an estimate.** You build maximum likelihood and MAP for three models, from a bell curve to a linear model.\n\n1. `gaussian_nll` and `gaussian_mle`: measure how well a normal distribution explains the data, and find the best mean and variance. Compare the result with other values: no other choice can have a smaller negative log-likelihood.\n2. `rate_mle` and `rate_map`: the niece and Meena, in one line of code each.\n3. `fit_map`: a linear model with a prior on the weights. There are only 8 examples for 5 weights. Watch how a sensible prior brings the weights closer to the truth, and how one that's far too narrow does harm.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "A bell curve", "description": "Negative log-likelihood and its minimum.", "tests": M1_TESTS},
                {"id": "m2", "title": "Rates", "description": "MLE, and MAP with imaginary customers.", "tests": M2_TESTS},
                {"id": "m3", "title": "Weights with a prior", "description": "MAP for a linear model.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
assert round((5 + 40) / 11, 2) == 4.09 and round((300 * 4.7 + 40) / 310, 2) == 4.68
assert round(7 / 12, 2) == 0.58 and round(100 / 110, 2) == 0.91 and round(0.8**4, 2) == 0.41 and (3 + 1) / (3 + 2) == 0.8
assert round(math.log(0.21) * 2000, 1) == -3121.3 and -1850 < 2100 * math.log(0.7) + 900 * math.log(0.3) < -1800
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], _q["id"]

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
