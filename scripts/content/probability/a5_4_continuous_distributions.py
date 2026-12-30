"""
Generates A5.4 "Continuous Distributions" (MML 6.2.2 and 6.7, written in our own words).

Run from the repo root:
    python3 scripts/content/probability/a5_4_continuous_distributions.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "probability", "chapters", "04-continuous-distributions.json")
PURPLE, DARK, ORANGE, GREY = "#7B287D", "#330C2F", "#E07A5F", "#94A3B8"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def close(a, b, tol=1e-9):
    return math.isclose(a, b, rel_tol=tol, abs_tol=tol)


def area(f, a, b, n=20000):
    """Midpoint rule (A4.3), to check closed forms independently."""
    h = (b - a) / n
    return h * sum(f(a + (i + 0.5) * h) for i in range(n))


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
LAM = 0.3                                                    # 3 customers per 10 minutes (A5.3)
pdf = lambda t: LAM * math.exp(-LAM * t)                     # noqa: E731
cdf = lambda t: 1 - math.exp(-LAM * t)                       # noqa: E731
assert close(area(pdf, 2, 5), cdf(5) - cdf(2), 1e-7) and round(cdf(5) - cdf(2), 3) == 0.326
assert round(math.exp(-0.6), 3) == 0.549 and round(math.exp(-1.5), 3) == 0.223 and round(cdf(5), 3) == 0.777
assert round(1 - cdf(10), 3) == 0.050 and close(1 - cdf(10), math.exp(-3))        # = Poisson(3) at 0
assert round(math.log(2) / LAM, 2) == 2.31 and round(math.log(10) / LAM, 2) == 7.68
assert close(cdf(math.log(10) / LAM), 0.9) and round(pdf(4), 3) == 0.090 and round(pdf(0), 1) == 0.3
assert close((1 - cdf(12)) / (1 - cdf(7)), 1 - cdf(5))       # memoryless
# uniform wait on [0, 20]
assert close((12 - 5) / 20, 0.35) and 1 / 20 == 0.05 and 1 / 0.5 == 2
# Y = X^2, X uniform on [0, 1]
assert close(area(lambda y: 1 / (2 * math.sqrt(y)), 0.04, 0.25), 0.3, 1e-6) and close(math.sqrt(0.25), 0.5)
# minutes to seconds
assert close(area(lambda s: pdf(s / 60) / 60, 120, 300), cdf(5) - cdf(2), 1e-7)
# practice and quiz
assert 1 / 4 == 0.25 and close((20 - 15) / 20, 0.25) and 0.5**2 == 0.25 and round(math.sqrt(0.5), 3) == 0.707
assert close(0.8**2 - 0.5**2, 0.39) and round(math.exp(-1), 3) == 0.368 and close(0.6 / 3, 0.2)
assert close(area(lambda x: 3 * x * x, 0, 1), 1, 1e-6) and 1 - 0.5**3 == 0.875                       # r-p1

TRACE_CODE = """a, b = 0, 8
height = 1 / (b - a)
lo, hi = 2, 5
prob = (hi - lo) * height
first_quarter = a + 0.25 * (b - a)"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": dict(ns)})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[1]["vars"]["height"] == 0.125 and TRACE[3]["vars"]["prob"] == 0.375 and TRACE[4]["vars"]["first_quarter"] == 2.0
for step, note in zip(TRACE, [
        "A bus comes some time in the next 8 minutes, uniformly.",
        "The area must be 1, so the height is 1 / width.",
        "We want the probability of a wait between 2 and 5 minutes.",
        "Probability = area = width × height. The height alone is not a probability.",
        "The 25% quantile: a quarter of the way along, because the density is flat."]):
    step["note"] = note

CODE_POINT = """import math

lam = 0.3
pdf = lambda t: lam * math.exp(-lam * t)
cdf = lambda t: 1 - math.exp(-lam * t)

print('P(4 <= T <= 4 + h) for a shrinking window h:')
for h in [1, 0.1, 0.01, 0.001]:
    prob = cdf(4 + h) - cdf(4)
    print(f'  h = {h:<5}  probability {prob:.6f}   probability / h = {prob / h:.4f}')
print(f'density at 4: {pdf(4):.4f}')

# area under the density from 2 to 5, with 1000 thin rectangles (A4.3)
n = 1000
w = (5 - 2) / n
area = sum(pdf(2 + (i + 0.5) * w) * w for i in range(n))
print(f'area {area:.4f}   F(5) - F(2) = {cdf(5) - cdf(2):.4f}')"""

CODE_SQUARE = """import random

rng = random.Random(1)
n = 100000
ys = [rng.random() ** 2 for _ in range(n)]      # Y = X^2 with X uniform on [0, 1]

density = lambda y: 1 / (2 * y ** 0.5)          # from the change of variables formula
print('interval     simulated  area of density  if Y were uniform')
for lo, hi in [(0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0)]:
    frac = sum(lo <= y < hi for y in ys) / n
    m = 2000
    w = (hi - lo) / m
    area = sum(density(lo + (i + 0.5) * w) * w for i in range(m))
    print(f'{lo:.2f}-{hi:.2f}     {frac:.2f}       {area:.2f}             {hi - lo:.2f}')"""

OUT_POINT, OUT_SQUARE = run(CODE_POINT), run(CODE_SQUARE)
assert "density at 4: 0.0904" in OUT_POINT and "area 0.3257   F(5) - F(2) = 0.3257" in OUT_POINT
assert "0.00-0.25     0.50       0.50             0.25" in OUT_SQUARE

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import math
import random


def exp_cdf(x, lam):
    # TODO: P(T <= x) for an exponential with rate lam. It is 0 for x < 0.
    pass


def exp_quantile(u, lam):
    # TODO: the x with exp_cdf(x, lam) == u. Solve u = 1 - e^(-lam x) for x.
    pass


def sample_exponential(n, lam, seed=0):
    rng = random.Random(seed)
    # TODO: draw n uniform numbers with rng.random() and push each one
    # through exp_quantile. Return the list.
    pass


def density_histogram(samples, edges):
    # TODO: for each bin [lo, hi): (count in the bin) / (number of samples * bin width),
    # so that the bars have total area 1 and can be compared with a density.
    pass


def largest_gap(samples, cdf):
    # TODO: sort the samples. At the i-th one (i = 0, 1, ...), the fraction of the
    # samples jumps from i / n to (i + 1) / n. Return the largest distance between
    # either of these two values and cdf(x), over all samples.
    pass


waits = sample_exponential(2000, 0.3, seed=1)
if waits:
    print("longest wait:", round(max(waits), 1))
    print("histogram:", density_histogram(waits, [0, 1, 2, 4, 8]))
    print("largest gap:", largest_gap(waits, lambda x: exp_cdf(x, 0.3)))
'''
M1_TESTS = """import math
_c = exp_cdf(5, 0.3)
assert _c is not None, 'exp_cdf returns nothing yet'
assert abs(_c - (1 - math.exp(-1.5))) < 1e-12, 'F(x) = 1 - e^(-lam x). The density is lam * e^(-lam x): did you mix them up?'
assert exp_cdf(-1, 0.3) == 0, 'a waiting time is never negative'
_q = exp_quantile(0.5, 0.3)
assert _q is not None, 'exp_quantile returns nothing yet'
assert abs(_q - math.log(2) / 0.3) < 1e-12, 'x = -ln(1 - u) / lam'
assert exp_quantile(0.0, 2) == 0
assert all(abs(exp_cdf(exp_quantile(u, 1.7), 1.7) - u) < 1e-12 for u in (0.1, 0.5, 0.99)), 'the quantile function must undo the CDF'"""
M2_TESTS = """import math
_s = sample_exponential(20000, 0.3, seed=5)
assert _s is not None, 'sample_exponential returns nothing yet'
assert len(_s) == 20000 and min(_s) >= 0
assert _s == sample_exponential(20000, 0.3, seed=5), 'the same seed must give the same samples'
_f = sum(x <= 5 for x in _s) / len(_s)
assert abs(_f - (1 - math.exp(-1.5))) < 0.02, 'about 78% of the waits should be at most 5 minutes. Push the uniforms through the quantile function, not through the CDF'
_h = density_histogram([0.1, 0.2, 0.3, 1.5], [0, 1, 3])
assert _h is not None, 'density_histogram returns nothing yet'
assert len(_h) == 2 and abs(_h[0] - 0.75) < 1e-12 and abs(_h[1] - 0.125) < 1e-12, 'divide by the bin width as well: 1 of 4 samples in a bin of width 2 gives 0.125'
assert density_histogram([0, 1, 1], [0, 1, 2]) == [1/3, 2/3], 'a sample on an edge belongs to the bin on its right'
_d = density_histogram(_s, [0, 0.5, 1, 2])
assert abs(_d[0] - (1 - math.exp(-0.15)) / 0.5) < 0.02, 'near 0 the bars should be close to the density lam = 0.3'"""
M3_TESTS = """_u = lambda x: min(1.0, max(0.0, x))
_g = largest_gap([0.9, 0.1, 0.2], _u)
assert _g is not None, 'largest_gap returns nothing yet'
assert abs(_g - (2/3 - 0.2)) < 1e-12, 'sort first; at x = 0.2 the fraction is already 2/3'
assert abs(largest_gap([0.8, 0.9], _u) - 0.8) < 1e-12, 'also compare with the value before the jump, i / n'
_s = sample_exponential(5000, 0.3, seed=2)
assert largest_gap(_s, lambda x: exp_cdf(x, 0.3)) < 0.03, 'your samples should match their own CDF'
assert largest_gap(_s, lambda x: exp_cdf(x, 0.5)) > 0.1, 'and clearly not match a wrong rate'"""
_ns = {}
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "04-continuous-distributions.apply.py"), encoding="utf-8").read(), _ns)
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "pr-continuous",
    "slug": "04-continuous-distributions",
    "title": "Continuous Distributions",
    "glossary": [
        {"term": "continuous random variable", "definition": "A random variable that can take any value in an interval, such as a time or a weight. Each single value has probability 0; intervals have positive probability."},
        {"term": "probability density function", "definition": "The PDF $p(x)$: a non-negative function with total area 1. Areas under it are probabilities; its height is probability **per unit** of $x$."},
        {"term": "quantile", "definition": "The $u$-quantile is the value $x$ with $F(x) = u$: a fraction $u$ of the probability lies below it. The median is the 0.5-quantile."},
        {"term": "quantile function", "definition": "The inverse of the CDF, $F^{-1}(u)$. Give it a probability and it returns a value."},
        {"term": "continuous uniform distribution", "definition": "Constant density $\\frac{1}{b - a}$ on an interval $[a, b]$ and 0 elsewhere."},
        {"term": "exponential distribution", "definition": "The waiting time until the next event when events happen independently at a constant rate $\\lambda$: $p(t) = \\lambda e^{-\\lambda t}$ for $t \\ge 0$."},
        {"term": "memoryless", "definition": "Having already waited $s$ doesn't change the distribution of the remaining wait: $P(T > s + t \\mid T > s) = P(T > t)$."},
        {"term": "change of variables", "definition": "The rule for the density of $Y = g(X)$: $p_Y(y) = p_X(x)\\,\\left|\\frac{dx}{dy}\\right|$ with $x = g^{-1}(y)$, for $g$ that is strictly increasing or decreasing."},
        {"term": "inverse-CDF sampling", "definition": "Turning uniform random numbers into samples of any distribution by applying its quantile function: $X = F^{-1}(U)$."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "How Long Until the Next Customer?",
                 "content": "In A5.3, Meena counted customers: on average 3 every 10 minutes. Now it's quiet, and she wonders if she has time to wash the cups. That takes 5 minutes. **How long will it be until the next customer?**\n\nA count is 0, 1, 2, and so on. A time can be 4 minutes, or 4.1, or 4.0732… There are infinitely many possible values, so you can't give each one its own probability in a list.\n\nThe answer is to stop asking about single values and ask about **intervals**. Probability becomes area under a curve, and the integrals of A4.3 do the counting."},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "The waiting time can be any positive number of minutes. What is the probability that it is **exactly** 4 minutes, with infinitely many zeros after the point?",
                 "data": {"options": ["About 0.25", "About 0.09", "Exactly 0", "It can't be defined"],
                          "answer": "Exactly 0.",
                          "explanation": "A window of width $h$ around 4 has a probability of roughly $h$ times a constant, and that goes to 0 with $h$. The constant is about $0.09$. It's called the **density** at 4."}},
                {"id": "u-pdf", "type": "callout",
                 "data": {"variant": "definition", "label": "Density: probability is area",
                          "body": "A **[[continuous random variable]]** $X$ is described by a **[[probability density function]]** (PDF) $p(x)$ with\n\n$$p(x) \\ge 0, \\qquad \\int_{-\\infty}^{\\infty} p(x)\\,dx = 1.$$\n\nThe probability of an interval is the area under the curve over that interval:\n\n$$P(a \\le X \\le b) = \\int_a^b p(x)\\,dx.$$\n\nA single point has no width, so $P(X = a) = 0$. That's why $\\le$ and $<$ give the same answer here, unlike in A5.3."}},
                {"id": "u-unif", "type": "callout",
                 "data": {"variant": "definition", "label": "Uniform: a flat density",
                          "body": "If every part of $[a, b]$ is equally likely, the density is a rectangle. Its area must be 1, so its height is one over its width. This is the **[[continuous uniform distribution]]**:\n\n$$p(x) = \\frac{1}{b - a} \\;\\text{ for } a \\le x \\le b, \\qquad p(x) = 0 \\;\\text{ elsewhere.}$$\n\nMilk is delivered some time in the next 20 minutes, uniformly. The density is $\\frac{1}{20} = 0.05$ per minute."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "The milk comes uniformly within the next 20 minutes. What is the probability that it comes between minute 5 and minute 12?",
                          "format": "numeric", "answer": "0.35", "tolerance": 0.001,
                          "explanation": "Width times height: $(12 - 5) \\times 0.05 = 0.35$."}},
                {"id": "u-counter", "type": "counterexample", "title": "A density can be larger than 1",
                 "meta": {"misconception": "A density value is a probability, so it can't be more than 1.",
                          "correction": "The uniform density on $[0, 0.5]$ has height $\\frac{1}{0.5} = 2$. The **area** is still $0.5 \\times 2 = 1$. Height is probability *per unit*: change the unit from minutes to hours and every density value changes, but no probability does."}},
                {"id": "u-exp", "type": "callout",
                 "data": {"variant": "theorem", "label": "Exponential: waiting for the next event",
                          "body": "If events happen independently at a constant rate $\\lambda$ per unit of time, the waiting time $T$ until the next one follows the **[[exponential distribution]]**:\n\n$$p(t) = \\lambda e^{-\\lambda t} \\quad (t \\ge 0), \\qquad P(T > t) = e^{-\\lambda t}.$$\n\nFor Meena, 3 customers per 10 minutes means $\\lambda = 0.3$ **per minute**.",
                          "proof": "You wait longer than $t$ exactly when **no** event happens in $[0, t]$. The number of events there is Poisson with mean $\\lambda t$ (A5.3), so $P(T > t) = \\frac{(\\lambda t)^0 e^{-\\lambda t}}{0!} = e^{-\\lambda t}$. Then $P(T \\le t) = 1 - e^{-\\lambda t}$, and its derivative is the density $\\lambda e^{-\\lambda t}$."}},
                {"id": "u-viz-area", "type": "visualizer", "title": "Waiting time: drag the interval and read the area",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 15, "label": "minutes until the next customer"},
                     "y": {"min": 0, "max": 0.62, "label": "density per minute"},
                     "params": [{"name": "a", "min": 0, "max": 15, "step": 0.5, "value": 2, "label": "from a"},
                                {"name": "b", "min": 0, "max": 15, "step": 0.5, "value": 5, "label": "to b"},
                                {"name": "r", "min": 0.1, "max": 0.6, "step": 0.05, "value": 0.3, "label": "rate λ"}],
                     "functions": [{"expr": "r*exp(-r*x)", "label": "density", "color": PURPLE}],
                     "points": [{"x": "a", "y": "r*exp(-r*a)", "label": "a", "color": ORANGE},
                                {"x": "b", "y": "r*exp(-r*b)", "label": "b", "color": ORANGE}],
                     "shadeBetween": {"f": 0, "from": "a", "to": "b"},
                     "instructions": "From 2 to 5 minutes the shaded area is about $0.326$. Move $a$ to equal $b$: the area disappears, because a single moment has probability 0. Then raise the rate: the curve starts higher but falls faster, and its total area stays 1."}}},
                {"id": "u-cdf", "type": "callout",
                 "data": {"variant": "theorem", "label": "CDF: the area so far",
                          "body": "The CDF still means $F(x) = P(X \\le x)$, but the sum of A5.3 is now an integral:\n\n$$F(x) = \\int_{-\\infty}^{x} p(t)\\,dt, \\qquad p(x) = F'(x).$$\n\nOnce you know $F$, no more integrals are needed:\n\n$$P(a \\le X \\le b) = F(b) - F(a).$$\n\nFor the exponential, $F(t) = 1 - e^{-\\lambda t}$ for $t \\ge 0$.",
                          "proof": "This is the fundamental theorem of calculus (A4.3): $F$ collects area at the rate $p(x)$, so its derivative is $p$ wherever $p$ is continuous. The area from $a$ to $b$ is the area up to $b$ minus the area up to $a$."}},
                {"id": "u-we", "type": "worked-example", "title": "Can Meena wash the cups?",
                 "data": [
                     {"label": "Rate", "content": "$\\lambda = 0.3$ per minute, so $F(t) = 1 - e^{-0.3t}$. Washing takes 5 minutes."},
                     {"label": "She is interrupted", "content": "$P(T \\le 5) = 1 - e^{-1.5} \\approx 1 - 0.223 = 0.777$."},
                     {"label": "Interrupted halfway", "content": "Between 2 and 5 minutes: $F(5) - F(2) = e^{-0.6} - e^{-1.5} \\approx 0.549 - 0.223 = 0.326$."},
                     {"label": "Check with A5.3", "content": "$P(T > 10) = e^{-3} \\approx 0.050$. That is the Poisson probability of 0 customers in 10 minutes: the same event, described in two ways."}],
                 "meta": {"insight": "The Poisson counts events in a fixed time; the exponential measures the time to the next event. They are two views of the same process."}},
                {"id": "u-quant", "type": "callout",
                 "data": {"variant": "definition", "label": "Quantiles: the CDF backwards",
                          "body": "The CDF turns a value into a probability. The **[[quantile function]]** $F^{-1}$ goes the other way. Which wait is long enough in 90% of cases? Solve $F(t) = u$:\n\n$$1 - e^{-\\lambda t} = u \\quad\\Longrightarrow\\quad t = F^{-1}(u) = -\\frac{\\ln(1 - u)}{\\lambda}.$$\n\n- Median ($u = 0.5$): $\\frac{\\ln 2}{0.3} \\approx 2.31$ minutes.\n- 90% [[quantile]]: $\\frac{\\ln 10}{0.3} \\approx 7.68$ minutes."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: a density from scratch",
                 "data": {"steps": [
                     {"content": "Let $p(x) = 2x$ on $[0, 1]$ and 0 elsewhere. It's a triangle with area $\\frac12 \\times 1 \\times 2 = 1$, so it is a valid density."},
                     {"content": "Its CDF on $[0, 1]$ is $F(x) = \\int_0^x 2t\\,dt = x^2$."},
                     {"blank": True, "prompt": "$P(X \\le 0.5) = F(0.5) = \\;?$", "format": "numeric", "answer": "0.25"},
                     {"blank": True, "prompt": "$P(X > 0.5) = \\;?$", "format": "numeric", "answer": "0.75"},
                     {"blank": True, "prompt": "Median: solve $x^2 = 0.5$. $x = \\;?$ (2 decimals)", "format": "numeric", "answer": "0.7071", "tolerance": 0.005}],
                     "explanation": "The density grows with $x$, so large values are more likely, and the median ($\\approx 0.71$) lies to the right of the middle."}},
                {"id": "u-viz-lab", "type": "visualizer", "title": "Exponential: density, CDF and samples",
                 "data": {"lens": "distribution-lab", "visualizerData": {
                     "distribution": "exponential", "params": {"lambda": 0.3}, "editable": ["lambda"],
                     "sample": {"enabled": True, "maxN": 2000, "seed": 5}, "show": ["pdf", "cdf", "histogram"],
                     "instructions": "Where the density is high, the CDF climbs steeply. Read the median from the lower plot: it's where the CDF crosses $0.5$. Then draw more samples and watch the bars settle on the curve."}}},
                {"id": "u-memory", "type": "callout",
                 "data": {"variant": "key-idea", "label": "The exponential has no memory",
                          "body": "Meena has already waited 7 minutes. Is a customer \"due\"? No. The chance of waiting 5 **more** minutes is\n\n$$P(T > 12 \\mid T > 7) = \\frac{e^{-0.3 \\times 12}}{e^{-0.3 \\times 7}} = e^{-0.3 \\times 5} = P(T > 5).$$\n\nThe distribution is **[[memoryless]]**: the wait starts fresh at every moment. That fits independent customers. It doesn't fit a bus with a timetable or a machine part that wears out."}},
                {"id": "u-cov", "type": "callout",
                 "data": {"variant": "theorem", "label": "Change of variables",
                          "body": "Let $Y = g(X)$, where $g$ is strictly increasing or strictly decreasing and differentiable. Then with $x = g^{-1}(y)$,\n\n$$p_Y(y) = p_X(x)\\,\\left|\\frac{dx}{dy}\\right|.$$\n\nProbability can't appear or disappear, so $p_Y(y)\\,|dy| = p_X(x)\\,|dx|$. Where $g$ **stretches** the axis, the density gets lower; where it **squeezes**, the density gets higher.",
                          "proof": "For increasing $g$: $F_Y(y) = P(g(X) \\le y) = P(X \\le g^{-1}(y)) = F_X(g^{-1}(y))$. Differentiate with the chain rule (A4.2): $p_Y(y) = p_X(g^{-1}(y)) \\cdot \\frac{d}{dy}g^{-1}(y)$. For decreasing $g$ the inequality flips, which gives a minus sign; the absolute value covers both cases."}},
                {"id": "u-we-cov", "type": "worked-example", "title": "Squaring a uniform number",
                 "data": [
                     {"label": "Setup", "content": "$X$ is uniform on $[0, 1]$, so $p_X(x) = 1$. Let $Y = X^2$, which is increasing on $[0, 1]$."},
                     {"label": "Invert", "content": "$x = \\sqrt{y}$, so $\\frac{dx}{dy} = \\frac{1}{2\\sqrt{y}}$."},
                     {"label": "Density", "content": "$p_Y(y) = 1 \\cdot \\frac{1}{2\\sqrt{y}}$ for $0 < y \\le 1$. It is very high near 0: squaring squeezes small numbers together."},
                     {"label": "Check", "content": "$P(Y \\le 0.25) = P(X \\le 0.5) = 0.5$. So half of all results land in the first quarter."}],
                 "meta": {"insight": "A function of a uniform variable is usually not uniform. The derivative says by how much."}},
                {"id": "u-pitfall-cov", "type": "pitfall",
                 "meta": {"misconception": "To get the density of $Y = 60T$ (seconds instead of minutes), just substitute: $p_Y(y) = p_T(y/60)$.",
                          "correction": "That curve has area 60, not 1. The factor $\\left|\\frac{dt}{dy}\\right| = \\frac{1}{60}$ is missing: $p_Y(y) = \\frac{1}{60}\\,p_T(y/60)$. (For a PMF no factor is needed, because single points can't be stretched.)"}},
                {"id": "u-inv", "type": "callout",
                 "data": {"variant": "theorem", "label": "Inverse-CDF sampling",
                          "body": "A computer gives you uniform numbers $U$ on $[0, 1)$. To get samples with CDF $F$, use\n\n$$X = F^{-1}(U).$$\n\nFor the exponential: $T = -\\frac{\\ln(1 - U)}{\\lambda}$. One line of code turns `random()` into realistic waiting times.",
                          "proof": "For a continuous, strictly increasing $F$: $P(X \\le x) = P(F^{-1}(U) \\le x) = P(U \\le F(x)) = F(x)$. The last step holds because a uniform number on $[0, 1)$ is below $c$ with probability $c$."}},
                {"id": "u-viz-inv", "type": "visualizer", "title": "From a uniform number to a waiting time",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 15, "label": "waiting time (minutes)"},
                     "y": {"min": 0, "max": 1.05, "label": "u = F(t)"},
                     "params": [{"name": "u", "min": 0.01, "max": 0.98, "step": 0.01, "value": 0.5, "label": "uniform number u"}],
                     "functions": [{"expr": "1 - exp(-0.3*x)", "label": "CDF", "color": PURPLE},
                                   {"expr": "x <= -log(1 - u)/0.3 ? u : NaN", "label": "go across from u", "color": GREY, "dashed": True}],
                     "points": [{"x": "-log(1 - u)/0.3", "y": "u", "label": "hit the curve", "color": ORANGE},
                                {"x": "-log(1 - u)/0.3", "y": 0, "label": "sample", "color": ORANGE}],
                     "instructions": "Pick $u$ on the vertical axis, go across to the curve, then down to read the sample. With $u = 0.5$ you get the median, 2.31. Equal steps in $u$ give samples close together where the CDF is steep, and that is exactly where the density is high."}}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Many dimensions: the determinant appears",
                 "content": "For a vector $\\mathbf{y} = g(\\mathbf{x})$ with an invertible, differentiable $g$, the stretching factor is a volume. The derivative becomes a Jacobian (A4.5) and its size is a determinant (A3.1):\n\n$$p_Y(\\mathbf{y}) = p_X(\\mathbf{x})\\,\\left|\\det \\frac{\\partial \\mathbf{x}}{\\partial \\mathbf{y}}\\right|.$$\n\n**Normalising flows** are generative models built on this formula. They push simple noise through invertible layers whose determinants are cheap to compute, and so they know the exact density of everything they generate.\n\n**Joint densities** work like the joint tables of A5.3, with integrals instead of sums: $p(x) = \\int p(x, y)\\,dy$ and $p(y \\mid x) = p(x, y)/p(x)$.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**A likelihood can be larger than 1.** Models of continuous data output densities. So a negative log-likelihood below zero is not a bug: the density at the data was simply above 1. It also means that you can't compare such losses if the data was scaled differently.\n\n**Quantiles describe service quality.** An average response time hides slow requests, so teams watch the 95% or 99% quantile (\"p95\", \"p99\"). Quantile regression trains a model to predict such a value directly.\n\n**Sampling is a transformation of noise.** Weight initialisation often starts from a uniform or Gaussian distribution with a chosen width. Generative models go further and learn the function that turns simple noise into images or sound. Inverse-CDF sampling is the simplest example of the same idea."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "For a continuous variable, probability is area under the density. Single points have probability 0.",
                     "A density is probability per unit. It can be larger than 1, but its total area is 1.",
                     "The CDF is the area so far, and the density is its derivative.",
                     "Uniform: flat, height $\\frac{1}{b - a}$. Exponential: the wait for the next event at rate $\\lambda$, with no memory.",
                     "A quantile inverts the CDF: from a probability to a value.",
                     "For $Y = g(X)$, multiply the density by $|dx/dy|$.",
                     "$F^{-1}(U)$ turns uniform numbers into samples with CDF $F$."],
                     "formulas": ["P(a \\le X \\le b) = \\int_a^b p(x)\\,dx",
                                  "p(x) = F'(x)",
                                  "P(T > t) = e^{-\\lambda t}",
                                  "p_Y(y) = p_X(x)\\,\\left|\\tfrac{dx}{dy}\\right|"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "A uniform wait, step by step",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 1, "variable": "height", "answer": "0.125"},
                                      {"atStep": 3, "variable": "prob", "answer": "0.375"}]}},
                {"id": "r-code-point", "type": "runnable-code", "title": "Density = probability per unit",
                 "data": {"code": CODE_POINT, "editable": True, "packages": [], "expectedOutput": OUT_POINT}},
                {"id": "r-code-square", "type": "runnable-code", "title": "Change of variables, checked by simulation",
                 "data": {"code": CODE_SQUARE, "editable": True, "packages": [], "expectedOutput": OUT_SQUARE}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["$X$ is uniform on $[0, 1]$, so $p_X(x) = 1$. Let $Y = 5X$, which lies in $[0, 5]$.",
                                    "The inverse is $x = y/5$.",
                                    "So $p_Y(y) = p_X(y/5) = 1$ on $[0, 5]$.",
                                    "Then $P(Y \\le 5) = 5 \\times 1 = 5$."],
                          "errorLine": 2,
                          "explanation": "The factor $\\left|\\frac{dx}{dy}\\right| = \\frac15$ is missing, so $p_Y(y) = \\frac15$. A \"probability\" of 5 in the last line is the warning sign: always check that the total area is 1."}},
                {"id": "r-matching", "type": "matching", "title": "Match the question to the tool",
                 "data": {"left": ["How likely is a value between $a$ and $b$?", "How likely is a value of at most $x$?", "Below which value do 95% of cases fall?", "How dense is the probability near $x$?", "What is the density of $g(X)$?"],
                          "right": ["$F(b) - F(a)$", "$F(x)$", "$F^{-1}(0.95)$", "$p(x)$", "change of variables"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "The CDF goes from values to probabilities, and the quantile function goes back."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "$P(X = a)$ for a continuous $X$", "back": "0."},
                     {"front": "Two conditions for a density", "back": "$p(x) \\ge 0$ and total area 1."},
                     {"front": "Density from the CDF", "back": "Differentiate: $p(x) = F'(x)$."},
                     {"front": "Uniform density on $[a, b]$", "back": "$\\frac{1}{b - a}$."},
                     {"front": "Exponential: $P(T > t)$", "back": "$e^{-\\lambda t}$."},
                     {"front": "Median", "back": "The 0.5-quantile: $F(x) = 0.5$."},
                     {"front": "Inverse-CDF sampling", "back": "$X = F^{-1}(U)$ with $U$ uniform on $[0, 1)$."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain the difference between a probability and a probability density, and why a density may be larger than 1.",
                          "minChars": 80,
                          "modelAnswer": "A probability belongs to an event such as an interval, and it is always between 0 and 1. A density is a height: it tells you how much probability there is per unit of x near a point. To get a probability you multiply by a width, or integrate. If all the probability sits in a narrow interval, such as [0, 0.5], the height must be above 1 for the area to equal 1.",
                          "rubric": ["Probability = area over an interval", "Density = probability per unit, a height", "Only the total area must be 1, so the height can exceed 1"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Find $c$ so that $p(x) = c\\,x^2$ is a density on $[0, 1]$. Then compute $P(X > 0.5)$.",
                 "solution": "$\\int_0^1 c\\,x^2\\,dx = \\frac{c}{3} = 1$, so $c = 3$. Then $F(x) = x^3$ and $P(X > 0.5) = 1 - 0.125 = 0.875$."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "A colleague models the lifetime of a phone battery as exponential. What does this assume about a 3-year-old battery, and is that reasonable?",
                 "solution": "It assumes that an old battery that still works is as good as new, because the exponential has no memory. Batteries wear out, so that isn't reasonable. A model whose failure rate grows with age fits better."},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "You can only draw $U$ uniform on $[0, 1)$. How do you get a sample that is uniform on $[3, 7]$? Check your answer with the inverse CDF.",
                 "solution": "$X = 3 + 4U$. The CDF on $[3, 7]$ is $F(x) = \\frac{x - 3}{4}$. Solving $F(x) = u$ gives $x = 3 + 4u$, the same formula."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "A density is constant on $[0, 4]$ and 0 elsewhere. What is its height?",
                     "answer": "0.25", "hint": "Width × height must be 1."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "$X$ has density $p(x) = 2x$ on $[0, 1]$. What is $P(0.5 \\le X \\le 0.8)$?",
                     "answer": "0.39", "tolerance": 0.001, "hint": "$F(x) = x^2$. Subtract."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "Errors arrive at a constant rate of $0.5$ per hour. What is the probability of more than 2 hours without an error? (2 decimals)",
                     "answer": "0.3679", "tolerance": 0.005, "hint": "$P(T > t) = e^{-\\lambda t}$ with $\\lambda t = 1$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "$X$ is uniform on $[10, 30]$. What is its 90% quantile?",
                     "answer": "28", "hint": "Go 90% of the way from 10 to 30."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "$X$ is uniform on $[0, 1]$ and $Y = 3X + 2$. What is the density of $Y$ at $y = 4$? (A fraction, or 2 decimals.)",
                     "answer": "1/3", "tolerance": 0.005, "hint": "$x = (y - 2)/3$, so $|dx/dy| = 1/3$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `uniform_prob(a, b, lo, hi)`: the probability that a uniform variable on $[a, b]$ lands between `lo` and `hi`. Parts of the interval outside $[a, b]$ count as nothing.",
                     "initialCode": "def uniform_prob(a, b, lo, hi):\n    # TODO: cut [lo, hi] down to [a, b], then width * height\n    pass\n\nprint(uniform_prob(0, 20, 5, 12))",
                     "solution": "def uniform_prob(a, b, lo, hi):\n    width = min(b, hi) - max(a, lo)\n    return max(0, width) / (b - a)\n\nprint(uniform_prob(0, 20, 5, 12))",
                     "expected": "0.35",
                     "tests": "assert abs(uniform_prob(0, 20, 5, 12) - 0.35) < 1e-12\nassert uniform_prob(0, 4, 3, 100) == 0.25, 'only the part inside [a, b] counts'\nassert uniform_prob(0, 4, -5, 9) == 1\nassert uniform_prob(0, 4, 6, 8) == 0, 'no overlap means probability 0, never a negative number'",
                     "hints": ["The overlap runs from `max(a, lo)` to `min(b, hi)`.", "Use `max(0, width)` in case there is no overlap."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Some CDFs have no formula for their inverse. Write `quantile(cdf, u, lo, hi)`, which finds the $x$ with `cdf(x) = u` by **bisection**: look at the middle and keep the half that contains the answer. Do 60 steps.",
                     "initialCode": "def quantile(cdf, u, lo, hi):\n    for _ in range(60):\n        mid = (lo + hi) / 2\n        # TODO: move lo or hi to mid\n    return None  # TODO\n\nprint(quantile(lambda x: x ** 2, 0.25, 0, 1))",
                     "solution": "def quantile(cdf, u, lo, hi):\n    for _ in range(60):\n        mid = (lo + hi) / 2\n        if cdf(mid) < u:\n            lo = mid\n        else:\n            hi = mid\n    return round((lo + hi) / 2, 9)\n\nprint(quantile(lambda x: x ** 2, 0.25, 0, 1))",
                     "expected": "0.5",
                     "tests": "import math\nassert abs(quantile(lambda x: x ** 2, 0.25, 0, 1) - 0.5) < 1e-6, 'if cdf(mid) < u, the answer is to the right of mid'\nassert abs(quantile(lambda x: 1 - math.exp(-0.3 * x), 0.5, 0, 100) - math.log(2) / 0.3) < 1e-6\nassert abs(quantile(lambda x: x / 8, 0.9, 0, 8) - 7.2) < 1e-6",
                     "hints": ["A CDF never decreases. So if `cdf(mid) < u`, the answer lies above `mid`.", "In that case set `lo = mid`; otherwise set `hi = mid`. Return the middle of the final interval (rounded to 9 decimals)."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "For a continuous $X$, why is $P(X \\le 3) = P(X < 3)$?",
                     "options": ["Because $P(X = 3) = 0$: a single point has no width and so no area", "Because 3 is never a possible value", "Because the density at 3 is 0", "It isn't true"], "correctAnswer": 0,
                     "explanation": "The density at 3 may be large, but the area above one point is 0."},
                    {"id": "pcon-2", "question": "Customers arrive at a constant rate of $\\lambda$ per minute. Which pair is right?",
                     "options": ["Count per hour: exponential; waiting time: Poisson", "Both are uniform", "Count per hour: Poisson; waiting time: exponential", "Count per hour: binomial; waiting time: geometric"], "correctAnswer": 2,
                     "explanation": "Counts are discrete and waiting times are continuous. Both come from the same process."},
                    {"id": "pcon-3", "question": "$g$ stretches the axis strongly around some point. What happens to the density of $Y = g(X)$ there?",
                     "options": ["It rises, because there is more room", "It falls, because the same probability is spread over a longer stretch", "It stays the same", "It becomes negative"], "correctAnswer": 1,
                     "explanation": "$|dx/dy|$ is small where $g$ stretches."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true for a continuous variable with density $p$ and CDF $F$? Select all.",
             "options": ["The total area under $p$ is 1", "$p(x) = P(X = x)$", "$P(a \\le X \\le b) = F(b) - F(a)$", "$p$ can never be larger than 1", "$F$ never decreases"],
             "correctAnswer": [0, 2, 4],
             "explanation": "$P(X = x)$ is 0 for every single point, and a density is a height that may be above 1."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "$X$ has CDF $F(x) = x^3$ on $[0, 1]$. What is $P(X > 0.5)$? (A fraction, or 3 decimals.)",
             "correctAnswer": "0.875", "tolerance": 0.001,
             "explanation": "$1 - 0.5^3 = 0.875$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "If a model gives a data point the density 3.2, the model must contain a bug.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: a density can be larger than 1. Only areas (probabilities) are limited to 1."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "Customers arrive at a constant rate of $0.2$ per minute. What is the probability that the next one comes within 5 minutes? (2 decimals)",
             "correctAnswer": "0.632", "tolerance": 0.005,
             "explanation": "$1 - e^{-0.2 \\times 5} = 1 - e^{-1} \\approx 0.632$. The answer $0.37$ is the probability of waiting *longer* than 5 minutes."},
            {"id": "q5", "type": "mcq", "dimension": "Theory",
             "question": "You have the formula of a CDF $F$. How do you get the density?",
             "options": ["Integrate $F$", "Take $1 - F$", "Invert $F$", "Differentiate $F$"], "correctAnswer": 3,
             "explanation": "$F$ collects area at the rate $p(x)$, so $p = F'$. Inverting $F$ gives the quantile function."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "The density of $X$ at $x = 2$ is $0.6$. Let $Y = 3X$. What is the density of $Y$ at $y = 6$?",
             "correctAnswer": "0.2", "tolerance": 0.001,
             "explanation": "$p_Y(6) = p_X(2) \\cdot \\frac13 = 0.2$. The axis is stretched by 3, so the density is 3 times lower."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This sampler should produce exponential waiting times with rate $\\lambda = 0.3$. All the results are below 1, but waits of several minutes should be common. What's wrong?",
             "code": "def sample(lam):\n    u = random.random()\n    return 1 - math.exp(-lam * u)",
             "options": ["`random.random()` should be called twice", "It applies the CDF to `u`; it should apply the inverse: `-math.log(1 - u) / lam`", "`lam` should be negative", "It should return `u * lam`"], "correctAnswer": 1,
             "explanation": "A CDF returns probabilities, which are never above 1. To go from a uniform number to a value you need $F^{-1}$."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "The 95% quantile of a service's response time is 800 ms. What does this tell you?",
             "options": ["The average response time is 800 ms", "95% of requests take exactly 800 ms", "95% of requests finish within 800 ms, and 1 in 20 takes longer", "No request takes longer than 800 ms"], "correctAnswer": 2,
             "explanation": "$F(800\\,\\text{ms}) = 0.95$. It says nothing about how slow the remaining 5% are."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for drawing samples by inverting a CDF.",
             "items": ["Put a uniform random number into the inverse", "Integrate the density to get the CDF", "Compare a histogram of the results with the density", "Solve $F(x) = u$ for $x$"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "CDF, inverse, sample, check."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"You only have a uniform random number generator. How would you generate exponential waiting times, and why does it work?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Draw $U$ uniform on $[0, 1)$ and return $F^{-1}(U) = -\\ln(1 - U)/\\lambda$",
                               "It works because $P(F^{-1}(U) \\le x) = P(U \\le F(x)) = F(x)$, so the result has the right CDF",
                               "Check it: compare a density histogram or the empirical CDF with the theory; the method needs a CDF you can invert (by formula or numerically)"],
             "explanation": "The recipe, the reason, and a check."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Simulate waiting times from scratch.** You have only `rng.random()`, which is uniform on $[0, 1)$. Turn it into waiting times at Meena's stall, then prove that they're right.\n\n1. `exp_cdf` and `exp_quantile`: the exponential CDF and its inverse. One must undo the other.\n2. `sample_exponential` and `density_histogram`: draw samples, then build a histogram whose bars have total area 1. A raw count depends on the bin width, so divide by $n \\times \\text{width}$.\n3. `largest_gap`: a stricter check without bins. The **empirical CDF** at $x$ is the fraction of samples that are at most $x$; find its largest distance from the true CDF. (Statisticians call this the Kolmogorov–Smirnov statistic.)",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "CDF and its inverse", "description": "Two functions that undo each other.", "tests": M1_TESTS},
                {"id": "m2", "title": "Sample and draw a histogram", "description": "Inverse-CDF sampling, with bars on the scale of a density.", "tests": M2_TESTS},
                {"id": "m3", "title": "Compare the CDFs", "description": "The largest gap between the samples and the theory.", "tests": M3_TESTS},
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
