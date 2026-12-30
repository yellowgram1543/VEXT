"""
Generates A5.5 "Expectation and Variance" (MML 6.4, written in our own words).

Run from the repo root:
    python3 scripts/content/probability/a5_5_expectation_variance.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os
from fractions import Fraction as Fr

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "probability", "chapters", "05-expectation-and-variance.json")
PURPLE, ORANGE = "#7B287D", "#E07A5F"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def E(pmf, g=lambda x: x):
    return sum(g(x) * p for x, p in pmf.items())


def V(pmf):
    return E(pmf, lambda x: (x - E(pmf)) ** 2)


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
STATION = {90: Fr(1, 2), 110: Fr(1, 2)}
FAIR = {0: Fr(8, 10), 500: Fr(2, 10)}
assert E(STATION) == E(FAIR) == 100 and V(STATION) == 100 and V(FAIR) == 40000 and math.sqrt(40000) == 200
assert round(0.8**5, 2) == 0.33
# samosas per order: the marginal of A5.3's joint table
S = {0: Fr(40, 100), 1: Fr(35, 100), 2: Fr(25, 100)}
assert E(S) == Fr(85, 100) and E(S, lambda x: x * x) == Fr(135, 100) and V(S) == Fr(6275, 10000)
assert E(S) ** 2 == Fr(7225, 10000) and round(math.sqrt(0.6275), 2) == 0.79
assert E(S, lambda x: 15 * x - 2) == 15 * E(S) - 2 == Fr(1075, 100) and round(15 * math.sqrt(0.6275), 1) == 11.9
# conditional expectation from the same table
J = [[Fr(30, 100), Fr(15, 100), Fr(5, 100)], [Fr(10, 100), Fr(20, 100), Fr(20, 100)]]
CM = [sum(y * p for y, p in enumerate(r)) / sum(r) for r in J]
assert CM == [Fr(1, 2), Fr(12, 10)] and Fr(1, 2) * CM[0] + Fr(1, 2) * CM[1] == E(S)
# squared error around c: V + (mu - c)^2
for c in (Fr(0), Fr(1), Fr(2)):
    assert E(S, lambda x: (x - c) ** 2) == V(S) + (E(S) - c) ** 2
# die
DIE = {k: Fr(1, 6) for k in range(1, 7)}
assert E(DIE) == Fr(7, 2) and V(DIE) == Fr(35, 12) and round(35 / 12, 2) == 2.92
# binomial(5, 0.4)
B5 = {k: math.comb(5, k) * Fr(2, 5) ** k * Fr(3, 5) ** (5 - k) for k in range(6)}
assert E(B5) == 2 and V(B5) == Fr(12, 10)
# geometric, Poisson, uniform, exponential formulas, checked numerically
_g = {k: 0.6 ** (k - 1) * 0.4 for k in range(1, 400)}
assert math.isclose(E(_g), 1 / 0.4) and math.isclose(V(_g), 0.6 / 0.4**2)
_p = {k: math.exp(-3 + k * math.log(3) - math.lgamma(k + 1)) for k in range(100)}
assert math.isclose(E(_p), 3) and math.isclose(V(_p), 3)
_n, _w = 200000, 100 / 200000
_e = [(i + 0.5) * _w for i in range(_n)]
_m = sum(t * 0.3 * math.exp(-0.3 * t) * _w for t in _e)
assert math.isclose(_m, 1 / 0.3, rel_tol=1e-6)
assert math.isclose(sum((t - _m) ** 2 * 0.3 * math.exp(-0.3 * t) * _w for t in _e), 1 / 0.09, rel_tol=1e-5)
assert math.isclose(sum(((i + 0.5) / 1000 - 0.5) ** 2 / 1000 for i in range(1000)), 1 / 12, rel_tol=1e-5)
# sample variance
D = [3, 5, 7, 5, 10]
assert sum(D) / 5 == 6 and sum((x - 6) ** 2 for x in D) == 28 and 28 / 5 == 5.6 and 28 / 4 == 7 and round(math.sqrt(7), 2) == 2.65
# practice and quiz
assert E({0: Fr(5, 10), 1: Fr(3, 10), 4: Fr(2, 10)}) == Fr(11, 10) and math.hypot(3, 4) == 5
assert sum((x - 3) ** 2 for x in (1, 3, 5)) / 2 == 4 and 100 * Fr(2, 10) * Fr(8, 10) == 16 and 4 + 3**2 == 13

TRACE_CODE = """xs = [2, 4, 9]
n = len(xs)
mean = sum(xs) / n
squares = [(x - mean) ** 2 for x in xs]
total = sum(squares)
sample_var = total / (n - 1)"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {k: (list(v) if isinstance(v, list) else v) for k, v in ns.items() if k != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[2]["vars"]["mean"] == 5.0 and TRACE[4]["vars"]["total"] == 26.0 and TRACE[5]["vars"]["sample_var"] == 13.0
for step, note in zip(TRACE, [
        "Three measurements.",
        "n = 3.",
        "The sample mean: 15 / 3 = 5.",
        "Squared distances from the mean. Squaring keeps + and − from cancelling.",
        "9 + 1 + 16 = 26.",
        "Divide by n − 1 = 2, not by 3, because the mean came from the same data."]):
    step["note"] = note

CODE_SIM = """import random

pmf = {0: 0.40, 1: 0.35, 2: 0.25}            # samosas per order
mean = sum(x * p for x, p in pmf.items())
var = sum((x - mean) ** 2 * p for x, p in pmf.items())
print(f'formula:     mean {mean:.4f}  variance {var:.4f}')

rng = random.Random(4)
for n in [10, 1000, 100000]:
    xs = rng.choices(list(pmf), list(pmf.values()), k=n)
    m = sum(xs) / n
    v = sum((x - m) ** 2 for x in xs) / (n - 1)
    print(f'n = {n:>6}:  mean {m:.4f}  variance {v:.4f}')"""

CODE_BIAS = """import random

rng = random.Random(8)
true_var = 35 / 12                            # variance of one fair die
runs, n = 100000, 3
by_n = by_n1 = 0
for _ in range(runs):
    xs = [rng.randint(1, 6) for _ in range(n)]
    m = sum(xs) / n
    ss = sum((x - m) ** 2 for x in xs)
    by_n += ss / n / runs
    by_n1 += ss / (n - 1) / runs
print(f'true variance            {true_var:.2f}')
print(f'average of ss / n        {by_n:.2f}   (too small: {(n - 1) / n:.2f} of the truth)')
print(f'average of ss / (n - 1)  {by_n1:.2f}')"""

OUT_SIM, OUT_BIAS = run(CODE_SIM), run(CODE_BIAS)
assert "mean 0.8500  variance 0.6275" in OUT_SIM
assert "ss / n        1.9" in OUT_BIAS and "ss / (n - 1)  2.9" in OUT_BIAS and round(35 / 12 * 2 / 3, 2) == 1.94

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import random

SAMOSAS = {0: 0.40, 1: 0.35, 2: 0.25}      # samosas per order: value -> probability


def expectation(pmf, g=lambda x: x):
    # TODO: E[g(X)] = the sum of g(x) * p(x). With the default g this is E[X].
    pass


def variance(pmf):
    # TODO: E[(X - mean)^2]. You can call expectation with a suitable g.
    pass


def running_stats(xs):
    # TODO: the mean and the SAMPLE variance (n - 1) in ONE pass, without storing xs.
    # Welford's method, for each new x:
    #   n += 1;  delta = x - mean;  mean += delta / n;  total += delta * (x - mean)
    # Note that the last line uses the NEW mean. The sample variance is total / (n - 1).
    # Return (mean, variance).
    pass


def total_theory(pmf, n):
    # TODO: (mean, variance) of the total of n INDEPENDENT orders, from the rules
    pass


def simulate_totals(pmf, n, runs, seed=0):
    rng = random.Random(seed)
    # TODO: a list of `runs` totals. Each total adds n independent draws:
    # rng.choices(values, probabilities, k=n) returns a list of n draws.
    pass


print("one order:", expectation(SAMOSAS), variance(SAMOSAS))
print("50 orders, theory:", total_theory(SAMOSAS, 50))
totals = simulate_totals(SAMOSAS, 50, 5000)
if totals:
    print("50 orders, simulated:", running_stats(totals))
'''
M1_TESTS = """_s = {0: 0.40, 1: 0.35, 2: 0.25}
_e = expectation(_s)
assert _e is not None, 'expectation returns nothing yet'
assert abs(_e - 0.85) < 1e-12, 'weight each value by its probability; a plain average of 0, 1, 2 gives 1'
assert abs(expectation(_s, lambda x: x * x) - 1.35) < 1e-12, 'apply g to the value, not to the probability'
_v = variance(_s)
assert _v is not None, 'variance returns nothing yet'
assert abs(_v - 0.6275) < 1e-12, 'E[X^2] - E[X]^2 = 1.35 - 0.7225'
assert abs(variance({7: 1.0})) < 1e-12, 'a constant has variance 0'
assert abs(variance({x + 100: p for x, p in _s.items()}) - 0.6275) < 1e-9, 'adding a constant does not change the variance'"""
M2_TESTS = """_r = running_stats([3, 5, 7, 5, 10])
assert _r is not None, 'running_stats returns nothing yet'
assert abs(_r[0] - 6) < 1e-12
assert abs(_r[1] - 7) < 1e-12, 'divide by n - 1: 28 / 4 = 7'
_r = running_stats(iter([2.0, 4.0, 9.0]))
assert abs(_r[0] - 5) < 1e-12 and abs(_r[1] - 13) < 1e-12, 'it must work in one pass over a stream'
_r = running_stats(1e9 + x for x in [3, 5, 7, 5, 10])
assert abs(_r[1] - 7) < 1e-3, 'mean of squares minus squared mean loses all its digits here; use the update rule'"""
M3_TESTS = """_s = {0: 0.40, 1: 0.35, 2: 0.25}
_t = total_theory(_s, 50)
assert _t is not None, 'total_theory returns nothing yet'
assert abs(_t[0] - 42.5) < 1e-9
assert abs(_t[1] - 31.375) < 1e-9, 'variances of independent orders add: n * variance. n^2 * variance is for one order copied n times'
_x = simulate_totals(_s, 50, 4000, seed=1)
assert _x is not None, 'simulate_totals returns nothing yet'
assert len(_x) == 4000 and _x == simulate_totals(_s, 50, 4000, seed=1), 'one total per run, repeatable with the same seed'
_m, _v = running_stats(_x)
assert abs(_m - 42.5) < 0.5 and abs(_v - 31.375) < 4, 'theory and simulation should agree; draw every order separately'"""
_ns = {}
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "05-expectation-and-variance.apply.py"), encoding="utf-8").read(), _ns)
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "pr-expectation",
    "slug": "05-expectation-and-variance",
    "title": "Expectation and Variance",
    "glossary": [
        {"term": "expected value", "definition": "$E[X]$: the average of the possible values, weighted by their probabilities. Also called the mean, $\\mu$. It's what the average of many repetitions settles near."},
        {"term": "linearity of expectation", "definition": "$E[aX + bY] = a\\,E[X] + b\\,E[Y]$. It holds for **all** random variables, independent or not."},
        {"term": "variance", "definition": "$\\operatorname{Var}(X) = E[(X - \\mu)^2]$: the average squared distance from the mean, written $\\sigma^2$."},
        {"term": "standard deviation", "definition": "$\\sigma = \\sqrt{\\operatorname{Var}(X)}$: a typical distance from the mean, in the same units as $X$."},
        {"term": "conditional expectation", "definition": "$E[Y \\mid X = x]$: the mean of $Y$ among the cases where $X = x$. It's what a regression model tries to predict."},
        {"term": "law of total expectation", "definition": "$E[Y] = \\sum_x E[Y \\mid X = x]\\,P(X = x)$: the overall mean is the weighted mean of the group means."},
        {"term": "sample mean", "definition": "$\\bar{x} = \\frac1n\\sum x_i$: the average of the data, used to estimate $\\mu$."},
        {"term": "sample variance", "definition": "$s^2 = \\frac{1}{n - 1}\\sum (x_i - \\bar{x})^2$: the estimate of $\\sigma^2$ from data. Dividing by $n - 1$ makes it right on average."},
        {"term": "indicator variable", "definition": "A variable that is 1 if an event happens and 0 if not. Its expected value is the probability of the event."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Two Stalls, One Average",
                 "content": "Meena can rent a second spot, and she has two offers.\n\n- **At the station:** she earns ₹90 or ₹110 a day, each half of the time.\n- **At the fairground:** most days it's closed and she earns nothing. On 1 day in 5 there's a fair and she earns ₹500.\n\nBoth spots bring in ₹100 a day on average. Are they equally good? Not if the rent is due every evening.\n\nThis chapter gives you two numbers that sum up a whole distribution: the **expected value** (where its centre is) and the **variance** (how far it spreads). In ML you'll meet both every day: training minimises an average loss, and the noise in training is a variance."},
                {"id": "u-exp", "type": "callout",
                 "data": {"variant": "definition", "label": "Expected value",
                          "body": "The **[[expected value]]** is the average of the possible values, weighted by how likely they are:\n\n$$E[X] = \\sum_x x\\,p(x) \\quad\\text{(discrete)}, \\qquad E[X] = \\int x\\,p(x)\\,dx \\quad\\text{(continuous)}.$$\n\nStation: $90 \\times 0.5 + 110 \\times 0.5 = 100$. Fairground: $0 \\times 0.8 + 500 \\times 0.2 = 100$.\n\nThe expected value needn't be a possible value. A fair die has $E[X] = 3.5$. Think of it as the balance point of the distribution, or as the long-run average."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "At the fairground the average is ₹100 a day. Meena starts there for a 5-day week. How likely is it that she earns **nothing at all**?",
                 "data": {"options": ["Almost impossible", "About 5%", "About 20%", "About 33%"],
                          "answer": "About 33%.",
                          "explanation": "If the days are independent, $0.8^5 \\approx 0.33$. The average is true in the long run, but it says nothing about one week. For that you need the spread."}},
                {"id": "u-lotus", "type": "callout",
                 "data": {"variant": "key-idea", "label": "The average of a function",
                          "body": "To average $g(X)$, apply $g$ to each value and keep the same probabilities:\n\n$$E[g(X)] = \\sum_x g(x)\\,p(x).$$\n\nLet $X$ be the samosas in one order, with $p(0) = 0.4$, $p(1) = 0.35$, $p(2) = 0.25$ (the marginal from A5.3). Then\n\n$$E[X] = 0.35 + 2 \\times 0.25 = 0.85, \\qquad E[X^2] = 0.35 + 4 \\times 0.25 = 1.35.$$\n\nNote that $E[X^2] = 1.35$ is not $(E[X])^2 = 0.7225$. In general, $E[g(X)] \\ne g(E[X])$."}},
                {"id": "u-linear", "type": "callout",
                 "data": {"variant": "theorem", "label": "Linearity of expectation",
                          "body": "For any random variables and any constants:\n\n$$E[aX + b] = a\\,E[X] + b, \\qquad E[X + Y] = E[X] + E[Y].$$\n\nThe second rule holds **even if $X$ and $Y$ depend on each other**. That makes [[linearity of expectation]] one of the most useful facts in probability.",
                          "proof": "For the sum, use the joint PMF: $E[X + Y] = \\sum_{x, y} (x + y)\\,p(x, y) = \\sum_x x \\sum_y p(x, y) + \\sum_y y \\sum_x p(x, y)$. The inner sums are the marginals $p(x)$ and $p(y)$, which gives $E[X] + E[Y]$. Independence was never used."}},
                {"id": "u-we-ind", "type": "worked-example", "title": "The mean of a binomial, almost for free",
                 "data": [
                     {"label": "The hard way", "content": "$E[X] = \\sum_k k\\binom{n}{k}p^k(1 - p)^{n - k}$. It works, but the algebra is long."},
                     {"label": "Split the count", "content": "Let $I_j = 1$ if customer $j$ buys and $0$ if not (an **[[indicator variable]]**). Then $X = I_1 + \\dots + I_n$."},
                     {"label": "One indicator", "content": "$E[I_j] = 1 \\times p + 0 \\times (1 - p) = p$. The mean of an indicator is a probability."},
                     {"label": "Add up", "content": "By linearity, $E[X] = np$. For 5 customers with $p = 0.4$ that is $2$, the nephew's guess in A5.3."}],
                 "meta": {"insight": "Break a complicated count into 0/1 pieces and add their means. The pieces don't even have to be independent."}},
                {"id": "u-var", "type": "callout",
                 "data": {"variant": "definition", "label": "Variance and standard deviation",
                          "body": "With $\\mu = E[X]$, the **[[variance]]** is the average squared distance from the mean:\n\n$$\\operatorname{Var}(X) = E\\big[(X - \\mu)^2\\big] = E[X^2] - \\mu^2.$$\n\nIts unit is squared (rupees²), so we usually report the **[[standard deviation]]** $\\sigma = \\sqrt{\\operatorname{Var}(X)}$, which is in rupees again.\n\n- Station: every day is ₹10 away from ₹100, so $\\operatorname{Var} = 100$ and $\\sigma = 10$.\n- Fairground: $0.8 \\times 100^2 + 0.2 \\times 400^2 = 40000$, so $\\sigma = 200$.\n\nSame mean, twenty times the spread.",
                          "proof": "For the short form, expand the square and use linearity: $E[X^2 - 2\\mu X + \\mu^2] = E[X^2] - 2\\mu\\,E[X] + \\mu^2 = E[X^2] - \\mu^2$."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: the spread of samosa orders",
                 "data": {"steps": [
                     {"content": "For samosas per order we found $E[X] = 0.85$ and $E[X^2] = 1.35$."},
                     {"blank": True, "prompt": "Square of the mean: $0.85^2 = \\;?$", "format": "numeric", "answer": "0.7225", "tolerance": 0.003},
                     {"blank": True, "prompt": "Variance: $E[X^2] - \\mu^2 = \\;?$ (2 decimals or more)", "format": "numeric", "answer": "0.6275", "tolerance": 0.003},
                     {"blank": True, "prompt": "Standard deviation: $\\sigma = \\;?$ (2 decimals)", "format": "numeric", "answer": "0.7921", "tolerance": 0.005}],
                     "explanation": "$1.35 - 0.7225 = 0.6275$ and $\\sqrt{0.6275} \\approx 0.79$. A typical order is about 0.8 samosas away from the mean."}},
                {"id": "u-viz-mse", "type": "visualizer", "title": "Which single guess has the smallest squared error?",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -0.5, "max": 2.5, "label": "your guess c"},
                     "y": {"min": 0, "max": 3, "label": "average squared error"},
                     "params": [{"name": "c", "min": 0, "max": 2, "step": 0.05, "value": 1.5, "label": "guess c"}],
                     "functions": [{"expr": "0.4*x^2 + 0.35*(1 - x)^2 + 0.25*(2 - x)^2", "label": "average squared error", "color": PURPLE}],
                     "points": [{"x": "c", "y": "0.4*c^2 + 0.35*(1 - c)^2 + 0.25*(2 - c)^2", "label": "your guess", "color": ORANGE}],
                     "instructions": "Predict the samosas in the next order with one number $c$, and pay the squared error. Slide $c$ to the bottom of the curve: the best guess is the mean, $0.85$. The error that remains there is the variance, $0.6275$."}}},
                {"id": "u-best", "type": "callout",
                 "data": {"variant": "theorem", "label": "The mean minimises squared error",
                          "body": "For every constant $c$:\n\n$$E\\big[(X - c)^2\\big] = \\operatorname{Var}(X) + (\\mu - c)^2.$$\n\nThe second term is 0 only at $c = \\mu$. So the mean is the best constant prediction under squared error, and the variance is the error you can't avoid.",
                          "proof": "Write $X - c = (X - \\mu) + (\\mu - c)$ and expand. The middle term is $2(\\mu - c)\\,E[X - \\mu] = 0$, because $E[X] = \\mu$."}},
                {"id": "u-rules", "type": "callout",
                 "data": {"variant": "theorem", "label": "Rules for the variance",
                          "body": "$$\\operatorname{Var}(aX + b) = a^2\\operatorname{Var}(X).$$\n\nShifting by $b$ moves everything together, so the spread stays the same. Scaling by $a$ scales $\\sigma$ by $|a|$.\n\nIf $X$ and $Y$ are **independent**:\n\n$$\\operatorname{Var}(X + Y) = \\operatorname{Var}(X) + \\operatorname{Var}(Y).$$\n\nUnlike the mean, this one does need a condition. Without independence there is an extra term, the covariance (A5.6).",
                          "proof": "First rule: $aX + b - (a\\mu + b) = a(X - \\mu)$; square it and take the mean. Second rule: expanding $((X - \\mu_X) + (Y - \\mu_Y))^2$ leaves the cross term $2\\,E[(X - \\mu_X)(Y - \\mu_Y)]$. For independent variables the mean of a product is the product of the means, so it is $2 \\cdot 0 \\cdot 0 = 0$."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "Five independent customers each buy a samosa with probability $0.4$. One indicator has variance $p(1 - p) = 0.24$. What is the variance of the number of buyers?",
                          "format": "numeric", "answer": "1.2", "tolerance": 0.001,
                          "explanation": "Variances of independent variables add: $5 \\times 0.24 = 1.2$. In general, a binomial has variance $np(1 - p)$."}},
                {"id": "u-counter", "type": "counterexample", "title": "Two orders, or one order twice",
                 "meta": {"misconception": "$X + X$ and $X_1 + X_2$ (two independent copies) have the same variance.",
                          "correction": "$\\operatorname{Var}(X + X) = \\operatorname{Var}(2X) = 4\\operatorname{Var}(X)$, but $\\operatorname{Var}(X_1 + X_2) = 2\\operatorname{Var}(X)$. With two separate orders, a big one is often balanced by a small one. Doubling one order also doubles its bad luck. This is why spreading a risk works."}},
                {"id": "u-pitfall-sd", "type": "pitfall",
                 "meta": {"misconception": "Standard deviations add: with $\\sigma_X = 3$ and $\\sigma_Y = 4$, the sum has $\\sigma = 7$.",
                          "correction": "For independent variables the **variances** add: $9 + 16 = 25$, so $\\sigma = 5$. Convert to variances, add, and take the root at the end."}},
                {"id": "u-table", "type": "comparison", "title": "Means and variances of the distributions so far",
                 "data": {"headers": ["Distribution", "Mean", "Variance"],
                          "items": [["Bernoulli($p$)", "$p$", "$p(1 - p)$"],
                                    ["Binomial($n, p$)", "$np$", "$np(1 - p)$"],
                                    ["Geometric($p$)", "$1/p$", "$(1 - p)/p^2$"],
                                    ["Poisson($\\lambda$)", "$\\lambda$", "$\\lambda$"],
                                    ["Uniform on $[a, b]$", "$(a + b)/2$", "$(b - a)^2/12$"],
                                    ["Exponential($\\lambda$)", "$1/\\lambda$", "$1/\\lambda^2$"]]}},
                {"id": "u-viz-lab", "type": "visualizer", "title": "Mean and variance of a binomial",
                 "data": {"lens": "distribution-lab", "visualizerData": {
                     "distribution": "binomial", "params": {"n": 5, "p": 0.4}, "editable": ["n", "p"],
                     "sample": {"enabled": True, "maxN": 2000, "seed": 3}, "show": ["pdf", "histogram", "mean"],
                     "instructions": "Now you can read all the boxes: the mean is $np$ and the variance is $np(1 - p)$. Keep $n$ fixed and slide $p$: the spread is largest at $p = 0.5$ and shrinks towards both ends, where the result is almost certain."}}},
                {"id": "u-cond", "type": "callout",
                 "data": {"variant": "definition", "label": "Conditional expectation",
                          "body": "$E[Y \\mid X = x]$ is the mean of $Y$ **among the cases with $X = x$**. In A5.3's table, $X$ is cups of chai and $Y$ is samosas:\n\n- One cup: $E[Y \\mid X = 1] = \\frac{1 \\times 0.15 + 2 \\times 0.05}{0.5} = 0.5$.\n- Two cups: $E[Y \\mid X = 2] = \\frac{1 \\times 0.20 + 2 \\times 0.20}{0.5} = 1.2$.\n\nThe **[[law of total expectation]]** puts the groups back together: $E[Y] = 0.5 \\times 0.5 + 0.5 \\times 1.2 = 0.85$, as before.\n\nIf you may use $x$ for your prediction, the best guess under squared error is the [[conditional expectation]] $E[Y \\mid X = x]$. **That is exactly what a regression model tries to learn.**"}},
                {"id": "u-sample", "type": "callout",
                 "data": {"variant": "theorem", "label": "From data: sample mean and sample variance",
                          "body": "Usually you don't know the distribution; you only have data $x_1, \\dots, x_n$. The estimates are the **[[sample mean]]** and the **[[sample variance]]**:\n\n$$\\bar{x} = \\frac1n \\sum_{i=1}^n x_i, \\qquad s^2 = \\frac{1}{n - 1}\\sum_{i=1}^n (x_i - \\bar{x})^2.$$\n\n**Why $n - 1$?** The distances are measured from $\\bar{x}$, which was computed from the same data and so lies closer to it than the true $\\mu$ does. The sum of squares comes out too small. Dividing by $n - 1$ instead of $n$ corrects this exactly, on average.",
                          "proof": "For i.i.d. data, $\\sum (x_i - \\bar{x})^2 = \\sum (x_i - \\mu)^2 - n(\\bar{x} - \\mu)^2$. The first part has mean $n\\sigma^2$. For the second, $\\operatorname{Var}(\\bar{x}) = \\frac{1}{n^2} \\cdot n\\sigma^2 = \\frac{\\sigma^2}{n}$, so it has mean $\\sigma^2$. Together: $E\\big[\\sum (x_i - \\bar{x})^2\\big] = (n - 1)\\,\\sigma^2$."}},
                {"id": "u-we-sample", "type": "worked-example", "title": "Five days of data",
                 "data": [
                     {"label": "Data", "content": "Samosas left over on five evenings: $3, 5, 7, 5, 10$."},
                     {"label": "Mean", "content": "$\\bar{x} = 30/5 = 6$."},
                     {"label": "Sum of squares", "content": "$(-3)^2 + (-1)^2 + 1^2 + (-1)^2 + 4^2 = 28$."},
                     {"label": "Sample variance", "content": "$s^2 = 28/4 = 7$, so $s = \\sqrt{7} \\approx 2.65$. (Dividing by 5 would give $5.6$.)"}],
                 "meta": {"insight": "With 5 values the choice matters: 7 against 5.6. With 5,000 values nobody would notice."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Jensen's inequality, and means that don't exist",
                 "content": "**Curved functions shift the average.** If $g$ is convex (curves upwards, like $x^2$ or $e^x$), then $E[g(X)] \\ge g(E[X])$. This is Jensen's inequality. With $g(x) = x^2$ it says $E[X^2] \\ge \\mu^2$, so a variance is never negative. The same inequality proves that KL divergence is never negative (A5.11), and it is behind the training objective of variational autoencoders.\n\n**Some averages don't exist.** If a distribution has very heavy tails, the sum or integral for $E[X]$ may not converge. Then the average of more and more data never settles. You'll see an example in A5.8.\n\n**Mean or median?** The mean minimises the squared error; the median minimises the absolute error. That's why absolute error is less sensitive to outliers.",
                 "data": {"level": "optional"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**Training minimises an expected value.** The goal is a small *expected* loss on new data. We can't compute it, so we average over a sample.\n\n**A mini-batch gradient is a sample mean.** On average it equals the full gradient, and with $B$ independent examples its variance is $\\sigma^2 / B$. So a batch four times as large only halves the noise ($\\sigma/\\sqrt{B}$).\n\n**Weight initialisation controls a variance.** A neuron adds $n$ products $w_i x_i$. If they are independent with mean 0, the variance of the sum is $n \\operatorname{Var}(w)\\operatorname{Var}(x)$. Choosing $\\operatorname{Var}(w) = 1/n$ keeps signals at the same size from layer to layer.\n\n**Check your library's default.** `np.var` divides by $n$, while `torch.var` and pandas divide by $n - 1$. The same data can give two different numbers."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "The expected value is a weighted average: the centre of the distribution and the long-run mean.",
                     "Expectation is linear, always, even for dependent variables.",
                     "Variance is the mean squared distance from $\\mu$. The standard deviation is its square root, in the original units.",
                     "Scaling by $a$ multiplies the variance by $a^2$; shifting does nothing.",
                     "Variances add for independent variables. Standard deviations don't.",
                     "The mean is the best constant guess under squared error; $E[Y \\mid X = x]$ is the best guess when you know $x$.",
                     "The sample variance divides by $n - 1$, because $\\bar{x}$ comes from the same data."],
                     "formulas": ["E[g(X)] = \\sum_x g(x)\\,p(x)",
                                  "\\operatorname{Var}(X) = E[X^2] - \\mu^2",
                                  "\\operatorname{Var}(aX + b) = a^2\\operatorname{Var}(X)",
                                  "s^2 = \\frac{1}{n - 1}\\sum_i (x_i - \\bar{x})^2"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "A sample variance, line by line",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 4, "variable": "total", "answer": "26.0"},
                                      {"atStep": 5, "variable": "sample_var", "answer": "13.0"}]}},
                {"id": "r-code-sim", "type": "runnable-code", "title": "Simulation closes in on the formula",
                 "data": {"code": CODE_SIM, "editable": True, "packages": [], "expectedOutput": OUT_SIM}},
                {"id": "r-code-bias", "type": "runnable-code", "title": "Why divide by n − 1? Try both",
                 "data": {"code": CODE_BIAS, "editable": True, "packages": [], "expectedOutput": OUT_BIAS}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["Each samosa earns ₹15, and every order costs Meena ₹2 for a plate. Profit per order: $Y = 15X - 2$.",
                                    "$E[Y] = 15 \\times 0.85 - 2 = 10.75$.",
                                    "$\\operatorname{Var}(Y) = 15 \\times 0.6275 - 2 \\approx 7.41$.",
                                    "So the standard deviation is about ₹2.7."],
                          "errorLine": 2,
                          "explanation": "That uses the rule for the mean. For the variance the factor is squared and the constant drops out: $15^2 \\times 0.6275 \\approx 141.2$, so $\\sigma \\approx$ ₹11.9."}},
                {"id": "r-matching", "type": "matching", "title": "Match the expression to its simpler form",
                 "data": {"left": ["$E[aX + b]$", "$\\operatorname{Var}(aX + b)$", "$E[X^2] - (E[X])^2$", "$E[X + Y]$", "Variance of the mean of $n$ i.i.d. values"],
                          "right": ["$a\\,E[X] + b$", "$a^2\\operatorname{Var}(X)$", "$\\operatorname{Var}(X)$", "$E[X] + E[Y]$", "$\\sigma^2 / n$"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Means follow linear rules; variances follow squared ones."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "$E[X]$ for a discrete $X$", "back": "$\\sum_x x\\,p(x)$."},
                     {"front": "Does $E[X + Y] = E[X] + E[Y]$ need independence?", "back": "No, it always holds."},
                     {"front": "Short formula for the variance", "back": "$E[X^2] - \\mu^2$."},
                     {"front": "Variance of $X + Y$, independent", "back": "$\\operatorname{Var}(X) + \\operatorname{Var}(Y)$."},
                     {"front": "Mean and variance of a Poisson", "back": "Both are $\\lambda$."},
                     {"front": "Which constant minimises $E[(X - c)^2]$?", "back": "The mean, $c = \\mu$."},
                     {"front": "Why divide by $n - 1$?", "back": "The data lies closer to its own mean than to $\\mu$, so the sum of squares is too small."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain to Meena why the station and the fairground are different offers although both average ₹100 a day. Use the words mean and standard deviation.",
                          "minChars": 80,
                          "modelAnswer": "Both places have the same mean, 100 rupees a day, so over a very long time they earn the same. The standard deviation shows how far a typical day is from that mean: 10 rupees at the station but 200 at the fairground. At the fairground there is a one in three chance of earning nothing in a whole 5-day week, so she needs savings to survive the bad stretches.",
                          "rubric": ["Same mean, so the same long-run earnings", "The standard deviation measures the spread around the mean", "A large spread means a real risk of long bad runs"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Ten guests put their hats in a box and each takes one back at random. How many people get their own hat, on average?",
                 "solution": "Exactly 1. Let $I_j = 1$ if guest $j$ gets their own hat; $E[I_j] = \\frac{1}{10}$. By linearity the mean is $10 \\times \\frac{1}{10} = 1$, for any number of guests. The indicators are dependent, and it doesn't matter."},
                {"id": "r-p2", "iconName": "calculator",
                 "instruction": "Daily sales have mean ₹800 and standard deviation ₹60, independent from day to day. Find the mean and the standard deviation of the total over 9 days.",
                 "solution": "Mean $9 \\times 800 = 7200$. The variances add: $9 \\times 60^2 = 32400$, so $\\sigma = 180$. That is 3 times the daily value, not 9 times: relative to the total, the spread has shrunk."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "Your training loss is the average squared error, and the best constant prediction still has a loss of 25. What does that tell you about the targets, and what should a useful model achieve?",
                 "solution": "The best constant is the mean of the targets, and its loss is their variance: 25, so $\\sigma = 5$. A useful model must get clearly below 25. The fraction of this variance it removes is the $R^2$ score (B1.5)."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "$X$ is 0, 1 or 4 with probabilities $0.5$, $0.3$ and $0.2$. What is $E[X]$?",
                     "answer": "1.1", "tolerance": 0.001, "hint": "$1 \\times 0.3 + 4 \\times 0.2$."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "$\\operatorname{Var}(X) = 9$. What is the standard deviation of $2X + 5$?",
                     "answer": "6", "hint": "$\\sigma$ is scaled by $|a|$; the shift does nothing."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "$X$ and $Y$ are independent with standard deviations 3 and 4. What is the standard deviation of $X + Y$?",
                     "answer": "5", "hint": "Add the variances, then take the root."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "What is the **sample** variance ($n - 1$) of the data 1, 3, 5?",
                     "answer": "4", "hint": "The mean is 3 and the sum of squares is 8."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "You guess on 20 multiple-choice questions with 4 options each. How many do you get right on average?",
                     "answer": "5", "hint": "One indicator per question, each with mean $1/4$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Before training, features are often **standardised**: subtract the mean and divide by the standard deviation. Write `standardize(xs)`, using the standard deviation that divides by $n$ (as scikit-learn does). If all values are equal, return a list of zeros.",
                     "initialCode": "def standardize(xs):\n    # TODO: mean, then standard deviation (divide by n), then (x - mean) / sd\n    pass\n\nprint(standardize([2, 4, 4, 4, 5, 5, 7, 9]))",
                     "solution": "def standardize(xs):\n    n = len(xs)\n    mean = sum(xs) / n\n    sd = (sum((x - mean) ** 2 for x in xs) / n) ** 0.5\n    if sd == 0:\n        return [0.0] * n\n    return [(x - mean) / sd for x in xs]\n\nprint([round(z, 3) for z in standardize([2, 4, 4, 4, 5, 5, 7, 9])])",
                     "expected": "[-1.5, -0.5, -0.5, -0.5, 0.0, 0.0, 1.0, 2.0]",
                     "tests": "_z = standardize([2, 4, 4, 4, 5, 5, 7, 9])\nassert abs(sum(_z)) < 1e-9, 'the new mean must be 0'\nassert abs(sum(z * z for z in _z) / 8 - 1) < 1e-9, 'the new variance must be 1. Divide by the standard deviation, not by the variance'\nassert abs(_z[-1] - 2) < 1e-9\nassert list(standardize([3, 3, 3])) == [0, 0, 0], 'constant data: do not divide by 0'",
                     "hints": ["The standard deviation is the square root of the average squared distance.", "Check for `sd == 0` before you divide."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "`joint[i][j]` is $P(X = x_i, Y = y_j)$. Write `conditional_means(joint, y_values)`, which returns $E[Y \\mid X = x_i]$ for every row.",
                     "initialCode": "import numpy as np\n\ndef conditional_means(joint, y_values):\n    joint = np.array(joint, dtype=float)\n    # TODO: weighted sum of y_values in each row, divided by the row total\n    pass\n\nprint(conditional_means([[0.30, 0.15, 0.05], [0.10, 0.20, 0.20]], [0, 1, 2]))",
                     "solution": "import numpy as np\n\ndef conditional_means(joint, y_values):\n    joint = np.array(joint, dtype=float)\n    return joint @ np.array(y_values) / joint.sum(axis=1)\n\nprint(np.round(conditional_means([[0.30, 0.15, 0.05], [0.10, 0.20, 0.20]], [0, 1, 2]), 3))",
                     "expected": "[0.5 1.2]",
                     "tests": "import numpy as np\n_j = [[0.30, 0.15, 0.05], [0.10, 0.20, 0.20]]\n_c = conditional_means(_j, [0, 1, 2])\nassert np.allclose(_c, [0.5, 1.2]), 'divide by the row total P(X = x)'\nassert np.allclose(conditional_means([[0.1, 0.1], [0.2, 0.6]], [10, 20]), [15, 17.5]), 'use y_values, not the column numbers'\nassert np.isclose(np.dot([0.5, 0.5], _c), 0.85), 'the weighted average of the group means is E[Y]'",
                     "hints": ["`joint @ y_values` gives one weighted sum per row.", "`joint.sum(axis=1)` gives $P(X = x_i)$ for each row."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Which rule needs independence?",
                     "options": ["$E[X + Y] = E[X] + E[Y]$", "$E[3X] = 3E[X]$", "$\\operatorname{Var}(X + 2) = \\operatorname{Var}(X)$", "$\\operatorname{Var}(X + Y) = \\operatorname{Var}(X) + \\operatorname{Var}(Y)$"], "correctAnswer": 3,
                     "explanation": "Without independence there is an extra covariance term (A5.6). Linearity of expectation never needs it."},
                    {"id": "pcon-2", "question": "You must predict $Y$ with a single constant and are charged the squared error. Which constant is best on average?",
                     "options": ["The most likely value", "The mean of $Y$", "The largest value", "Zero"], "correctAnswer": 1,
                     "explanation": "$E[(Y - c)^2] = \\operatorname{Var}(Y) + (\\mu - c)^2$ is smallest at $c = \\mu$."},
                    {"id": "pcon-3", "question": "Why does dividing by $n$ make the variance estimate too small on average?",
                     "options": ["The distances are measured from $\\bar{x}$, which was fitted to the same data", "Computers round down", "Large samples contain more outliers", "The mean is always underestimated"], "correctAnswer": 0,
                     "explanation": "$\\bar{x}$ minimises the sum of squares for this data, so the sum around $\\mu$ would be at least as large."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are always true (when the means and variances exist)? Select all.",
             "options": ["$E[X + Y] = E[X] + E[Y]$", "$E[X^2] = (E[X])^2$", "$\\operatorname{Var}(X) \\ge 0$", "$\\operatorname{Var}(3X) = 3\\operatorname{Var}(X)$", "$\\operatorname{Var}(X + 7) = \\operatorname{Var}(X)$"],
             "correctAnswer": [0, 2, 4],
             "explanation": "$E[X^2]$ exceeds $(E[X])^2$ by exactly the variance, and $\\operatorname{Var}(3X) = 9\\operatorname{Var}(X)$."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "$E[X] = 4$. What is $E[3X - 2]$?",
             "correctAnswer": "10",
             "explanation": "$3 \\times 4 - 2 = 10$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "$E[X + Y] = E[X] + E[Y]$ is only valid when $X$ and $Y$ are independent.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: linearity of expectation always holds. It's the variance rule that needs a condition."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "$X \\sim$ Binomial$(100, 0.2)$. What is the standard deviation of $X$?",
             "correctAnswer": "4",
             "explanation": "$\\operatorname{Var}(X) = 100 \\times 0.2 \\times 0.8 = 16$, so $\\sigma = 4$."},
            {"id": "q5", "type": "mcq", "dimension": "Theory",
             "question": "A regression model is trained with squared error on unlimited data. What is the ideal prediction at an input $x$?",
             "options": ["The most common $y$ in the whole data set", "$E[Y]$", "$E[Y \\mid X = x]$", "The largest $y$ seen at that $x$"], "correctAnswer": 2,
             "explanation": "Among the cases with this $x$, the mean minimises the squared error."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "$E[X] = 3$ and $\\operatorname{Var}(X) = 4$. What is $E[X^2]$?",
             "correctAnswer": "13",
             "explanation": "$E[X^2] = \\operatorname{Var}(X) + \\mu^2 = 4 + 9 = 13$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "You estimate the variance of a population from 3 measurements. Averaged over many experiments, this function gives only about two thirds of the true variance. What's wrong?",
             "code": "def estimate_variance(xs):\n    m = np.mean(xs)\n    return np.sum((xs - m) ** 2) / len(xs)",
             "options": ["`np.mean` should be `np.median`", "The square should be an absolute value", "It needs a square root", "It should divide by `len(xs) - 1`, because `m` was computed from the same data"], "correctAnswer": 3,
             "explanation": "Dividing by $n$ gives $\\frac{n - 1}{n}\\sigma^2$ on average: $\\frac23$ for $n = 3$. In NumPy: `np.var(xs, ddof=1)`."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "Two delivery services both take 30 minutes on average. The standard deviation is 2 minutes for A and 15 minutes for B. You promise customers delivery within 40 minutes. What is the best reading?",
             "options": ["They're equally good, because the averages are the same", "A keeps the promise far more reliably; B will often be late although its average is the same", "B is better, because it's sometimes much faster", "You can't compare them without knowing the median"], "correctAnswer": 1,
             "explanation": "40 minutes is 5 standard deviations above the mean for A, but less than one for B."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for computing a sample standard deviation by hand.",
             "items": ["Divide the sum of squares by $n - 1$", "Compute the mean", "Take the square root", "Add up the squared distances from the mean"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Mean, sum of squares, divide, root."},
            {"id": "q10", "type": "interview", "dimension": "Arch",
             "question": "An interviewer asks: *\"What happens to the noise in the gradient if you make the batch 4 times larger, and is it worth it?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["A mini-batch gradient is a sample mean: on average it equals the full gradient, for any batch size",
                               "Its variance is $\\sigma^2/B$, so a batch 4 times larger cuts the variance to a quarter but the standard deviation only by half",
                               "It costs about 4 times the computation per step, so there are diminishing returns; hardware and learning rate decide what is worth it"],
             "explanation": "Right on average, the $1/\\sqrt{B}$ rule, and the cost."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Theory against simulation.** How many samosas do 50 orders need, and how much does that total vary? Compute the answer from the rules, then check it with a simulation.\n\n1. `expectation` and `variance` from a PMF, given as a dictionary `{value: probability}`.\n2. `running_stats`: the mean and the sample variance of a stream of numbers in **one pass**, without storing them. This is how systems track statistics over data that is too big for memory. The short formula $E[X^2] - \\mu^2$ breaks down in floating point when the numbers are large, so use the update rule in the comments.\n3. `total_theory` and `simulate_totals`: the total of $n$ independent orders, from the rules and from random draws. The two should agree.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Mean and variance of a PMF", "description": "Weighted averages of X and of the squared distance.", "tests": M1_TESTS},
                {"id": "m2", "title": "One-pass statistics", "description": "Mean and sample variance of a stream, safe for large numbers.", "tests": M2_TESTS},
                {"id": "m3", "title": "Totals: rules against simulation", "description": "The mean and variance of a sum of independent orders.", "tests": M3_TESTS},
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
