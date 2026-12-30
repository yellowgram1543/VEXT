"""
Generates A5.8 "The Law of Large Numbers and the Central Limit Theorem"
(after Think Stats and All of Statistics, written in our own words).

Run from the repo root:
    python3 scripts/content/probability/a5_8_limit_theorems.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os
from fractions import Fraction as Fr

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "probability", "chapters", "08-law-of-large-numbers-and-clt.json")
PURPLE, ORANGE, GREY = "#7B287D", "#E07A5F", "#94A3B8"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def Phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def binom_sf(k, n):
    """P(X >= k) for a fair coin."""
    return float(sum(Fr(math.comb(n, j), 2**n) for j in range(k, n + 1)))


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
# spending per customer: exponential with mean 40, so sd 40
assert 40 / math.sqrt(100) == 4 and (46 - 40) / 4 == 1.5 and round(1 - Phi(1.5), 3) == 0.067
# exact answer for the same event (sum of 100 exponentials > 4600), from Poisson: P(N <= 99), N ~ Poisson(115)
EXACT = sum(math.exp(-115 + k * math.log(115) - math.lgamma(k + 1)) for k in range(100))
assert round(EXACT, 3) == 0.072
# a day's total
assert 100 * 40 == 4000 and 40 * math.sqrt(100) == 400 and (3500 - 4000) / 400 == -1.25 and round(Phi(-1.25), 2) == 0.11
# more than 60% of the customers buy, true rate 50%
SMALL, BIG = binom_sf(10, 15), binom_sf(91, 150)
assert round(SMALL, 2) == 0.15 and round(BIG, 3) == 0.006
# sample size: Chebyshev against the CLT, within 4 rupees with 95%
assert math.isclose(40**2 / (4**2 * 0.05), 2000) and math.ceil((1.96 * 40 / 4) ** 2) == 385
# coin: gap grows, proportion settles
assert round(0.5 * math.sqrt(100)) == 5 and round(0.5 * math.sqrt(10000)) == 50 and 50 / 10000 == 0.005 and 5 / 100 == 0.05
# binomial(100, 0.4)
assert round(math.sqrt(100 * 0.4 * 0.6), 1) == 4.9
_e = sum(math.comb(100, k) * 0.4**k * 0.6 ** (100 - k) for k in range(51))
assert round(_e, 3) == 0.983 and round(Phi((50.5 - 40) / math.sqrt(24)), 3) == 0.984 and round(Phi(10 / math.sqrt(24)), 3) == 0.979
# test accuracy
assert round(math.sqrt(0.9 * 0.1 / 1000), 4) == 0.0095 and round(1.96 * 0.0095, 3) == 0.019
# practice and quiz
assert 12 / math.sqrt(36) == 2 and 50 * 3**2 == 450 and 5 * math.sqrt(64) == 40 and (53 - 50) / (10 / 5) == 1.5
assert (2 * 20 / 2) ** 2 == 400 and 30 / math.sqrt(9) == 10 and 3 / 3 == 1 and math.isclose(math.sqrt(0.8 * 0.2 / 1600), 0.01)

TRACE_CODE = """mu, sigma, n = 40, 40, 100
root_n = n ** 0.5
se = sigma / root_n
z = (46 - mu) / se
n_for_se_2 = (sigma / 2) ** 2"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": dict(ns)})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[2]["vars"]["se"] == 4.0 and TRACE[3]["vars"]["z"] == 1.5 and TRACE[4]["vars"]["n_for_se_2"] == 400.0
for step, note in zip(TRACE, [
        "Customers spend 40 rupees on average, with a standard deviation of 40.",
        "The square root of the sample size.",
        "Standard error: how much the AVERAGE of 100 customers varies.",
        "An average of 46 is 1.5 standard errors above the mean.",
        "To halve the standard error to 2, you need 4 times as many customers."]):
    step["note"] = note

CODE_LLN = """import math, random

rng = random.Random(4)          # try other seeds: only the last column changes much
total_spend = total_wild = 0
print('       n   average spend   average of a Cauchy variable')
n = 0
for stop in [10, 100, 1000, 10000, 100000, 1000000]:
    while n < stop:
        u = rng.random()
        total_spend += -40 * math.log(1 - u)              # exponential, mean 40
        total_wild += math.tan(math.pi * (u - 0.5))       # Cauchy: has no mean
        n += 1
    print(f'{n:>8}   {total_spend / n:>13.1f}   {total_wild / n:>10.1f}')"""

CODE_CLT = """import math, random

rng = random.Random(5)
mu = sigma = 40                                 # exponential spending: strongly skewed

def average(n):
    return sum(-mu * math.log(1 - rng.random()) for _ in range(n)) / n

print('  n   sd of the average   sigma/sqrt(n)   within 1.96 SE   too high / too low')
for n in [1, 5, 30, 200]:
    zs = [(average(n) - mu) / (sigma / math.sqrt(n)) for _ in range(10000)]
    sd = math.sqrt(sum(z * z for z in zs) / len(zs)) * sigma / math.sqrt(n)
    high = sum(z > 1.96 for z in zs) / len(zs)
    low = sum(z < -1.96 for z in zs) / len(zs)
    print(f'{n:>3}   {sd:>17.0f}   {sigma / math.sqrt(n):>13.1f}   {1 - high - low:>14.2f}   {high:.2f} / {low:.2f}')"""

OUT_LLN, OUT_CLT = run(CODE_LLN), run(CODE_CLT)
print(OUT_LLN, OUT_CLT, sep="\n")
_rows = [r.split() for r in OUT_LLN.split("\n")[1:]]
assert abs(float(_rows[-1][1]) - 40) <= 0.2 and min(abs(float(_rows[i][2]) - float(_rows[i + 1][2])) for i in (3, 4)) > 1
assert OUT_CLT.split("\n")[1].endswith("0.05 / 0.00")

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import math
import numpy as np


def spending(rng, size):
    """Money spent by customers: many small amounts, a few large ones. Mean 40, sd 40."""
    return rng.exponential(40, size)


def sample_means(draw, n, runs, seed=0):
    rng = np.random.default_rng(seed)
    # TODO: an array with `runs` averages, each over n fresh values.
    # draw(rng, (runs, n)) gives one experiment per row.
    pass


def skewness(xs):
    # TODO: the average of z**3, where z = (x - mean) / sd. It is 0 for a symmetric shape.
    pass


def standard_error(xs):
    # TODO: from ONE sample: s / sqrt(n), with the n - 1 standard deviation
    pass


def coverage(draw, mu, n, runs, seed=0):
    rng = np.random.default_rng(seed)
    # TODO: repeat `runs` times: draw n values, and check whether the true mean mu lies
    # within 1.96 standard errors (estimated from that sample) of the average.
    # Return the fraction of successes.
    pass


def tail_probability(mu, sigma, n, threshold):
    # TODO: by the CLT, P(average of n values > threshold). Use math.erf.
    pass


def samples_needed(sigma, margin, z=1.96):
    # TODO: the smallest n with z * sigma / sqrt(n) <= margin
    pass


for n in [1, 5, 30, 200]:
    means = sample_means(spending, n, 5000)
    if means is not None:
        print(n, "sd", np.std(means), "skewness", skewness(means))
'''
M1_TESTS = """import numpy as np
_d = lambda rng, size: rng.exponential(40, size)
_m = sample_means(_d, 25, 4000, seed=1)
assert _m is not None, 'sample_means returns nothing yet'
assert np.shape(_m) == (4000,), 'one average per experiment: average over axis=1'
assert abs(np.mean(_m) - 40) < 1 and abs(np.std(_m) - 8) < 0.5, 'the averages of 25 customers should have sd 40 / sqrt(25) = 8'
_k = skewness([1, 1, 1, 5])
assert _k is not None, 'skewness returns nothing yet'
assert abs(_k - 2 / 3 ** 0.5) < 1e-9, 'average the cubed z-scores (sd with n)'
assert abs(skewness([1, 2, 3])) < 1e-12 and skewness([-5, -1, -1, -1]) < 0
_s1, _s100 = skewness(sample_means(_d, 1, 20000)), skewness(sample_means(_d, 100, 20000))
assert _s1 > 1.6 and abs(_s100) < 0.35, 'averaging should remove most of the skewness'"""
M2_TESTS = """import numpy as np
_e = standard_error([2, 4, 4, 4, 5, 5, 7, 9])
assert _e is not None, 'standard_error returns nothing yet'
assert abs(_e - (32 / 7) ** 0.5 / 8 ** 0.5) < 1e-12, 'divide the sample standard deviation (n - 1) by sqrt(n)'
_n = lambda rng, size: rng.normal(10, 3, size)
_c = coverage(_n, 10, 100, 3000, seed=2)
assert _c is not None, 'coverage returns nothing yet'
assert abs(_c - 0.95) < 0.02, 'for Gaussian data and n = 100, about 95% of the experiments should succeed'
_x = lambda rng, size: rng.exponential(40, size)
assert coverage(_x, 40, 5, 3000) < 0.9, 'with 5 skewed values the 95% promise fails. Estimate the standard error from each sample'
assert coverage(_x, 40, 200, 3000) > 0.92
assert coverage(_n, 11, 100, 500) < 0.2, 'compare with the mu that was passed in'"""
M3_TESTS = """import math
_t = tail_probability(40, 40, 100, 46)
assert _t is not None, 'tail_probability returns nothing yet'
assert abs(_t - 0.0668072) < 1e-6, 'z = (46 - 40) / (40 / sqrt(100)) = 1.5; then 1 - Phi(z)'
assert abs(tail_probability(40, 40, 100, 40) - 0.5) < 1e-12
assert tail_probability(40, 40, 400, 46) < _t, 'with more customers, an average of 46 is less likely'
_q = samples_needed(40, 4)
assert _q is not None, 'samples_needed returns nothing yet'
assert _q == 385, 'n = (1.96 * 40 / 4)^2 = 384.16, and 384 customers are not quite enough: round up'
assert samples_needed(20, 2, z=2) == 400 and samples_needed(40, 2) == 1537"""
_ns = {}
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "08-law-of-large-numbers-and-clt.apply.py"), encoding="utf-8").read(), _ns)
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "pr-limit-theorems",
    "slug": "08-law-of-large-numbers-and-clt",
    "title": "The Law of Large Numbers and the Central Limit Theorem",
    "glossary": [
        {"term": "law of large numbers", "definition": "The average of $n$ i.i.d. values gets as close as you like to the true mean $\\mu$ as $n$ grows, as long as $\\mu$ exists."},
        {"term": "central limit theorem", "definition": "For large $n$, the average of $n$ i.i.d. values with finite variance is approximately Gaussian with mean $\\mu$ and variance $\\sigma^2/n$, whatever the shape of the original distribution."},
        {"term": "standard error", "definition": "The standard deviation of an estimate. For an average it is $\\sigma/\\sqrt{n}$, estimated by $s/\\sqrt{n}$."},
        {"term": "Chebyshev's inequality", "definition": "For any distribution with finite variance: $P(|X - \\mu| \\ge \\varepsilon) \\le \\sigma^2/\\varepsilon^2$."},
        {"term": "gambler's fallacy", "definition": "The false belief that after a run of one result, the opposite is \"due\". Independent trials have no memory."},
        {"term": "skewness", "definition": "How lopsided a distribution is. It is 0 for a symmetric one and positive if there is a long tail to the right."},
        {"term": "heavy-tailed distribution", "definition": "A distribution in which extreme values are so common that a single one can dominate a sum. Its variance, or even its mean, may not exist."},
        {"term": "Monte Carlo method", "definition": "Estimating a quantity by averaging random samples. Its error shrinks like $1/\\sqrt{n}$."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "How Many Customers Until You Know?",
                 "content": "Meena wants to know how much a customer spends on average. The first three spend ₹12, ₹95 and ₹20: an average of ₹42. *\"So it's 42,\"* says her nephew. The next three average only ₹18. *\"Now it's 18?\"*\n\nThree customers are too few; everyone feels that. But how many are enough: 30, 300, 3,000? And when you stop, how far off can you still be?\n\nTwo famous theorems answer this. The **law of large numbers** says that the average settles at the true value. The **central limit theorem** says how fast, and it brings back the bell curve of A5.7, even though the spending itself looks nothing like a bell."},
                {"id": "u-setup", "type": "callout",
                 "data": {"variant": "definition", "label": "An average is a random variable",
                          "body": "Take $n$ i.i.d. values with mean $\\mu$ and standard deviation $\\sigma$, and average them: $\\bar{X}_n = \\frac1n\\sum X_i$. Another set of customers would give another average, so $\\bar{X}_n$ has a distribution of its own. From the rules of A5.5:\n\n$$E[\\bar{X}_n] = \\mu, \\qquad \\operatorname{Var}(\\bar{X}_n) = \\frac{\\sigma^2}{n}, \\qquad \\text{SE} = \\frac{\\sigma}{\\sqrt{n}}.$$\n\nThe standard deviation of the average has its own name: the **[[standard error]]**.\n\nWe'll model spending as exponential with $\\mu = 40$, and so $\\sigma = 40$ too: many small bills, a few big ones. With 100 customers, the standard error is $40/\\sqrt{100} = 4$ rupees."}},
                {"id": "u-lln", "type": "callout",
                 "data": {"variant": "theorem", "label": "The law of large numbers",
                          "body": "However small you choose the tolerance $\\varepsilon > 0$, the chance that the average misses $\\mu$ by $\\varepsilon$ or more goes to 0:\n\n$$P\\big(|\\bar{X}_n - \\mu| \\ge \\varepsilon\\big) \\to 0 \\quad\\text{as } n \\to \\infty.$$\n\nThis is the **[[law of large numbers]]** (LLN). It's the reason why frequencies approach probabilities (A5.1), why casinos earn money, and why averaging a loss over data tells you anything at all.",
                          "proof": "(For finite variance.) First, [[Chebyshev's inequality]]: whenever $|Y - \\mu| \\ge \\varepsilon$, we have $\\frac{(Y - \\mu)^2}{\\varepsilon^2} \\ge 1$. Taking the mean gives $P(|Y - \\mu| \\ge \\varepsilon) \\le \\frac{\\operatorname{Var}(Y)}{\\varepsilon^2}$. Now put $Y = \\bar{X}_n$: the bound is $\\frac{\\sigma^2}{n\\varepsilon^2}$, which goes to 0."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "At two stalls, every customer buys a samosa with probability 50%. The small stall has 15 customers a day, the big one 150. Which stall has **more days** on which over 60% of the customers buy one?",
                 "data": {"options": ["The big stall", "The small stall", "Both about equally often"],
                          "answer": "The small stall.",
                          "explanation": "It happens there on about 15% of days, against about 0.6% at the big stall. Small samples swing more. Extreme results, good and bad, come mostly from small groups."}},
                {"id": "u-counter", "type": "counterexample", "title": "Nothing is ever due",
                 "meta": {"misconception": "After five heads in a row, tails is more likely, because the law of large numbers has to balance things out.",
                          "correction": "The coin has no memory: tails still has probability 50%. This mistake is the **gambler's fallacy**. Early luck isn't cancelled; it's *diluted*. After 100 tosses the number of heads is typically 5 away from half, and after 10,000 tosses typically 50 away. The gap **grows**, but as a share it falls from 5% to 0.5%."}},
                {"id": "u-clt", "type": "callout",
                 "data": {"variant": "theorem", "label": "The central limit theorem",
                          "body": "If the values are i.i.d. with a finite variance, then for large $n$\n\n$$\\bar{X}_n \\;\\approx\\; \\mathcal{N}\\!\\left(\\mu,\\; \\frac{\\sigma^2}{n}\\right).$$\n\nMore exactly, the distribution of $\\frac{\\bar{X}_n - \\mu}{\\sigma/\\sqrt{n}}$ approaches the standard normal. This is the **[[central limit theorem]]** (CLT).\n\n**The shape of the original distribution doesn't matter.** Dice, waiting times, yes/no answers: average enough of them and you get a bell. That's why the Gaussian is everywhere: many quantities are sums of many small independent effects.",
                          "proof": "Idea: standardise the values and look at $E[e^{tZ_n}]$ for $Z_n = \\frac{1}{\\sqrt{n}}\\sum Z_i$. By independence it is $\\big(E[e^{tZ_i/\\sqrt{n}}]\\big)^n$. A Taylor expansion (A4.2) with mean 0 and variance 1 gives $\\left(1 + \\frac{t^2}{2n} + \\dots\\right)^n \\to e^{t^2/2}$, which is exactly the value for a standard normal. All the other details of the distribution sit in terms that vanish."}},
                {"id": "u-viz-clt", "type": "visualizer", "title": "Average more customers and watch the bell appear",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0.01, "max": 3, "label": "average spend, as a multiple of the true mean"},
                     "y": {"min": 0, "max": 2.4, "label": "density"},
                     "params": [{"name": "n", "min": 1, "max": 30, "step": 1, "value": 1, "label": "customers averaged"}],
                     "functions": [{"expr": "exp(n*log(n) + (n - 1)*log(x) - n*x)/gamma(n)", "label": "exact density of the average", "color": PURPLE},
                                   {"expr": "sqrt(n/(2*pi))*exp(-n*(x - 1)^2/2)", "label": "Gaussian promised by the CLT", "color": GREY, "dashed": True}],
                     "points": [{"x": 1, "y": 0, "label": "true mean", "color": ORANGE}],
                     "instructions": "With one customer, the curve is the exponential: nothing like a bell. Slide to 2, 5, 10, 30. Two things happen at once: the curve gets **narrower** (law of large numbers) and **rounder** (central limit theorem). At 30 a slight lean to the left is still visible."}}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: is an average of 46 surprising?",
                 "data": {"steps": [
                     {"content": "Spending has $\\mu = 40$ and $\\sigma = 40$. Today 100 customers came. How likely is an average above ₹46?"},
                     {"blank": True, "prompt": "Standard error: $\\frac{40}{\\sqrt{100}} = \\;?$", "format": "numeric", "answer": "4"},
                     {"blank": True, "prompt": "z-score of 46: $\\frac{46 - 40}{\\text{SE}} = \\;?$", "format": "numeric", "answer": "1.5"},
                     {"blank": True, "prompt": "With $\\Phi(1.5) \\approx 0.933$: $P(\\bar{X} > 46) \\approx \\;?$ (2 decimals)", "format": "numeric", "answer": "0.0668", "tolerance": 0.005}],
                     "explanation": "About 1 day in 15. The exact answer for exponential spending is $0.072$: the CLT is close, but slightly off in the tail."}},
                {"id": "u-we", "type": "worked-example", "title": "The whole day's takings",
                 "data": [
                     {"label": "Sums work too", "content": "The total $S_n = n\\bar{X}_n$ is approximately $\\mathcal{N}(n\\mu,\\; n\\sigma^2)$, so its standard deviation is $\\sigma\\sqrt{n}$."},
                     {"label": "100 customers", "content": "Mean $100 \\times 40 = 4000$ rupees, standard deviation $40 \\times 10 = 400$."},
                     {"label": "A bad day", "content": "Below ₹3,500: $z = \\frac{3500 - 4000}{400} = -1.25$, so the probability is $\\Phi(-1.25) \\approx 0.11$."},
                     {"label": "Counts are sums", "content": "A binomial is a sum of 0s and 1s, so it's roughly Gaussian too: $\\mathcal{N}(np,\\; np(1 - p))$. That's the hill you saw in A5.3."}],
                 "meta": {"insight": "For a sum the spread grows like √n; for an average it shrinks like 1/√n. It's the same fact, divided by n."}},
                {"id": "u-viz-se", "type": "visualizer", "title": "Precision is expensive",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 1, "max": 400, "label": "number of customers"},
                     "y": {"min": 0, "max": 42, "label": "standard error (rupees)"},
                     "params": [{"name": "n", "min": 1, "max": 400, "step": 1, "value": 25, "label": "customers"}],
                     "functions": [{"expr": "40/sqrt(x)", "label": "standard error", "color": PURPLE}],
                     "points": [{"x": "n", "y": "40/sqrt(n)", "label": "you are here", "color": ORANGE}],
                     "instructions": "The first 25 customers bring the error from 40 down to 8 rupees. Go to 100: it's 4. To halve it once more you need 400. Every halving costs four times as much data."}}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "With 100 customers the standard error is ₹4. How many customers do you need in total to get it down to ₹2?",
                          "format": "numeric", "answer": "400",
                          "explanation": "The standard error falls with $\\sqrt{n}$, so half the error needs 4 times the data: $40/\\sqrt{400} = 2$."}},
                {"id": "u-size", "type": "callout",
                 "data": {"variant": "key-idea", "label": "How many are enough?",
                          "body": "About 95% of a Gaussian lies within $1.96$ standard deviations. So with about 95% probability, the average misses $\\mu$ by at most $1.96\\,\\frac{\\sigma}{\\sqrt{n}}$. Solve for $n$ with a margin $m$:\n\n$$n \\ge \\left(\\frac{1.96\\,\\sigma}{m}\\right)^2.$$\n\nTo know Meena's average to within ₹4: $(1.96 \\times 40/4)^2 = 384.16$, so **385 customers**. Chebyshev's inequality, which knows nothing about the bell shape, would ask for 2,000.\n\nYou don't know $\\sigma$? Estimate it from a small first sample. A5.9 turns this into confidence intervals."}},
                {"id": "u-pitfall-data", "type": "pitfall",
                 "meta": {"misconception": "By the central limit theorem, a large data set is Gaussian.",
                          "correction": "The theorem is about the **average**, not about the data. A million bills still form an exponential histogram, with many small ones and a long tail. What becomes Gaussian is the distribution of averages, if you could repeat the whole experiment many times."}},
                {"id": "u-pitfall-30", "type": "pitfall",
                 "meta": {"misconception": "30 values are always enough for the central limit theorem.",
                          "correction": "It depends on the shape. For dice, 5 are plenty. For strongly skewed data you may need hundreds, and rare events need more still: for a yes/no rate, a common rule asks for at least 10 expected successes **and** 10 expected failures. At a click rate of 0.1%, that is 10,000 views."}},
                {"id": "u-viz-binom", "type": "visualizer", "title": "When is a count close to a bell?",
                 "data": {"lens": "distribution-lab", "visualizerData": {
                     "distribution": "binomial", "params": {"n": 40, "p": 0.05}, "editable": ["n", "p"],
                     "sample": {"enabled": False}, "show": ["pdf", "mean"],
                     "instructions": "Here only 2 successes are expected, and the shape is pressed against 0. Slide $p$ up to $0.3$: with 12 expected successes, the bell is there. The number of customers hasn't changed."}}},
                {"id": "u-heavy", "type": "callout",
                 "data": {"variant": "key-idea", "label": "When averaging fails: heavy tails",
                          "body": "Both theorems have a condition. The LLN needs a mean that exists; the CLT needs a finite variance. A **[[heavy-tailed distribution]]** can break them.\n\nThe classic example is the **Cauchy** distribution, with density $\\frac{1}{\\pi(1 + x^2)}$. It looks like a bell, but its tails fall so slowly that $E[X]$ doesn't exist. The average of a million values is exactly as unreliable as a single one: every now and then a gigantic value throws it off again. You'll watch this happen in the next stage.\n\nReal data is rarely that extreme, but insurance claims, file sizes and social-media reach come close. There, one observation can outweigh all the others together. Look at the median or at the logarithm of the values instead."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "How fast does the bell appear?",
                 "content": "**The main error comes from the [[skewness]].** The exponential has skewness 2. The average of $n$ values has skewness $2/\\sqrt{n}$: about $0.9$ for 5 values and $0.2$ for 100. The Berry–Esseen theorem makes this precise: the error of the Gaussian approximation is at most a constant times $1/\\sqrt{n}$, and the constant depends on how extreme the values can be.\n\n**The centre first, the tails last.** The approximation is good near the middle long before it is good far out. So be careful with statements such as \"a 5-sigma event\".\n\n**Dependence.** The i.i.d. condition can be relaxed, but not dropped. If the values are positively correlated, the true standard error is larger than $\\sigma/\\sqrt{n}$ (A5.6). For averages along a Markov chain, people speak of the *effective* sample size.",
                 "data": {"level": "optional"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**A test score has a standard error.** Accuracy is an average of 0s and 1s, so $\\text{SE} = \\sqrt{\\frac{p(1 - p)}{n}}$. With 90% accuracy on 1,000 test examples, that's about 0.95 percentage points, or roughly ±1.9 points at 95%. A new model with 90.5% on this test set is **not** clearly better.\n\n**Mini-batches.** The gradient of a batch is an average, so its noise falls like $1/\\sqrt{B}$, and it's often close to Gaussian. That's why gradient noise is commonly modelled that way.\n\n**Monte Carlo.** Integrals that nobody can solve are estimated by averaging random samples. This **[[Monte Carlo method]]** converges like $1/\\sqrt{n}$ *in any number of dimensions*, which is why it's used where grids are hopeless.\n\n**Wide neural networks.** A neuron adds up many roughly independent products at initialisation, so its input is approximately Gaussian. Theories of very wide networks start from this observation."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "An average is a random variable with mean $\\mu$ and standard deviation $\\sigma/\\sqrt{n}$, the standard error.",
                     "Law of large numbers: the average settles at $\\mu$. Early luck is diluted, not balanced out.",
                     "Central limit theorem: the average is approximately Gaussian, whatever the shape of the data (finite variance needed).",
                     "Half the error costs four times the data.",
                     "Small groups produce the most extreme averages, in both directions.",
                     "The theorem is about averages; the data itself doesn't become Gaussian. How large $n$ must be depends on the skewness.",
                     "Heavy tails can break both theorems."],
                     "formulas": ["\\text{SE} = \\frac{\\sigma}{\\sqrt{n}}",
                                  "\\bar{X}_n \\approx \\mathcal{N}\\!\\left(\\mu, \\tfrac{\\sigma^2}{n}\\right)",
                                  "P(|\\bar{X}_n - \\mu| \\ge \\varepsilon) \\le \\tfrac{\\sigma^2}{n\\varepsilon^2}",
                                  "n \\ge \\left(\\frac{1.96\\,\\sigma}{m}\\right)^2"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Standard error, z-score and sample size",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 2, "variable": "se", "answer": "4.0"},
                                      {"atStep": 4, "variable": "n_for_se_2", "answer": "400.0"}]}},
                {"id": "r-code-lln", "type": "runnable-code", "title": "One average settles, the other never does",
                 "data": {"code": CODE_LLN, "editable": True, "packages": [], "expectedOutput": OUT_LLN}},
                {"id": "r-code-clt", "type": "runnable-code", "title": "Test the central limit theorem on skewed data",
                 "data": {"code": CODE_CLT, "editable": True, "packages": [], "expectedOutput": OUT_CLT}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["Each customer's spending has mean 40 and standard deviation 40.",
                                    "The average of 100 customers has mean 40.",
                                    "Its standard deviation is $40/100 = 0.4$.",
                                    "So an average of 45 is $5/0.4 = 12.5$ standard deviations away: practically impossible."],
                          "errorLine": 2,
                          "explanation": "The **variance** is divided by $n$, so the standard deviation is divided by $\\sqrt{n}$: $40/10 = 4$. An average of 45 is only $1.25$ standard errors away, which happens all the time."}},
                {"id": "r-matching", "type": "matching", "title": "Match the statement to its source",
                 "data": {"left": ["The average gets close to $\\mu$", "The average is roughly bell-shaped around $\\mu$", "At most $\\sigma^2/\\varepsilon^2$ of the probability is $\\varepsilon$ or more away", "The average of a million values is no better than one value", "\"Tails is due\""],
                          "right": ["Law of large numbers", "Central limit theorem", "Chebyshev's inequality", "Cauchy distribution", "Gambler's fallacy"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "The LLN says where the average goes; the CLT describes the error that remains."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Standard error of an average", "back": "$\\sigma/\\sqrt{n}$, estimated by $s/\\sqrt{n}$."},
                     {"front": "Standard deviation of a **sum** of $n$ values", "back": "$\\sigma\\sqrt{n}$."},
                     {"front": "To halve the standard error you need…", "back": "4 times as much data."},
                     {"front": "What becomes Gaussian in the CLT?", "back": "The distribution of the average (or sum), not the data."},
                     {"front": "Condition for the CLT", "back": "i.i.d. values with finite variance (and $n$ large enough)."},
                     {"front": "Standard error of an accuracy", "back": "$\\sqrt{p(1 - p)/n}$."},
                     {"front": "Where do the most extreme averages come from?", "back": "The smallest groups."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "The nephew says: \"By the central limit theorem, if you collect enough bills, the bills will follow a bell curve.\" In 2–4 sentences, correct him.",
                          "minChars": 80,
                          "modelAnswer": "The bills themselves keep their own shape: many small ones and a few large ones, however many you collect. The theorem is about the average. If you took many groups of, say, 100 customers and computed the average bill of each group, those averages would form a bell curve around the true mean. Its width is the standard error, sigma divided by the square root of 100.",
                          "rubric": ["The data keeps its own distribution", "The averages of many samples are what becomes Gaussian", "Centre at the true mean, with width sigma/sqrt(n)"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "A lift carries at most 850 kg and holds 12 people. People weigh 68 kg on average, with a standard deviation of 12 kg. Estimate the chance that 12 random people are too heavy.",
                 "solution": "The total has mean $12 \\times 68 = 816$ and standard deviation $12\\sqrt{12} \\approx 41.6$. $z = \\frac{850 - 816}{41.6} \\approx 0.82$, so the probability is about $0.21$. (People in a group may not be independent: a rugby team is a risk.)"},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "The regions with the *highest* rate of a rare disease are mostly small villages. The regions with the *lowest* rate are small villages too. How can that be?",
                 "solution": "Small populations have a large standard error. One or two cases make a village's rate extremely high, and zero cases make it 0. In large cities the rates stay near the average. No local cause is needed to explain the pattern."},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "Model A has 91% accuracy and model B 90%, each measured on its own random test set of 400 examples. Is A better?",
                 "solution": "Each accuracy has $\\text{SE} \\approx \\sqrt{0.9 \\times 0.1/400} = 0.015$. For the difference the variances add: $\\sqrt{2} \\times 0.015 \\approx 0.021$. The gap of $0.01$ is only half a standard error, so you can't tell. Use the same, larger test set for both and compare example by example."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "$\\sigma = 12$ and $n = 36$. What is the standard error of the average?",
                     "answer": "2", "hint": "$\\sigma/\\sqrt{n}$."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "You have 50 measurements. How many do you need in total to make the standard error 3 times smaller?",
                     "answer": "450", "hint": "$3^2 = 9$ times as many."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "64 independent customers each spend an amount with standard deviation 5. What is the standard deviation of their **total**?",
                     "answer": "40", "hint": "$\\sigma\\sqrt{n}$ for a sum."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "$\\mu = 50$, $\\sigma = 10$, $n = 25$. What is the z-score of an observed average of 53?",
                     "answer": "1.5", "tolerance": 0.001, "hint": "Divide the difference by the standard error, 2."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "$\\sigma = 20$. How many values do you need so that **2 standard errors** are at most 2?",
                     "answer": "400", "hint": "$n = (2 \\times 20/2)^2$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `accuracy_margin(correct, n)`: the margin $1.96 \\times \\text{SE}$ of an accuracy measured on `n` test examples, where $\\text{SE} = \\sqrt{p(1 - p)/n}$ and $p$ is the measured accuracy.",
                     "initialCode": "def accuracy_margin(correct, n):\n    # TODO: accuracy p, then 1.96 * standard error\n    pass\n\nfor n in [100, 1000, 10000]:\n    print(n, accuracy_margin(0.9 * n, n))",
                     "solution": "def accuracy_margin(correct, n):\n    p = correct / n\n    return 1.96 * (p * (1 - p) / n) ** 0.5\n\nfor n in [100, 1000, 10000]:\n    print(n, round(accuracy_margin(0.9 * n, n), 4))",
                     "expected": "100 0.0588\n1000 0.0186\n10000 0.0059",
                     "tests": "assert abs(accuracy_margin(900, 1000) - 1.96 * (0.9 * 0.1 / 1000) ** 0.5) < 1e-12, 'p is correct / n'\nassert abs(accuracy_margin(50, 100) - 0.098) < 1e-9, 'take the square root of p(1 - p)/n'\nassert abs(accuracy_margin(200, 400) * 2 - accuracy_margin(50, 100)) < 1e-12, '4 times the data halves the margin'",
                     "hints": ["`p = correct / n`.", "`** 0.5` is the square root."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `running_means(xs)`: a list whose $k$-th entry is the average of the first $k$ values. Go through the list only **once**; don't call `sum` on a slice each time.",
                     "initialCode": "def running_means(xs):\n    # TODO: keep a running total\n    pass\n\nprint(running_means([12, 95, 20, 9]))",
                     "solution": "def running_means(xs):\n    out, total = [], 0\n    for k, x in enumerate(xs, start=1):\n        total += x\n        out.append(total / k)\n    return out\n\nprint([round(m, 2) for m in running_means([12, 95, 20, 9])])",
                     "expected": "[12.0, 53.5, 42.33, 34.0]",
                     "tests": "_m = running_means([12, 95, 20, 9])\nassert len(_m) == 4, 'one average per value'\nassert all(abs(a - b) < 1e-9 for a, b in zip(_m, [12, 53.5, 127 / 3, 34])), 'the k-th average divides by k'\nassert running_means([]) == []\n_l = running_means(range(200000))\nassert abs(_l[-1] - 99999.5) < 1e-6",
                     "hints": ["`enumerate(xs, start=1)` gives $k$ together with the value.", "Append `total / k` after adding each value."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "A sample is made 100 times larger. What happens to the standard error of its average?",
                     "options": ["It becomes 100 times smaller", "It becomes 50 times smaller", "It becomes 10 times smaller", "It stays the same"], "correctAnswer": 2,
                     "explanation": "$\\sqrt{100} = 10$."},
                    {"id": "pcon-2", "question": "A roulette wheel has shown red 8 times in a row. What does the law of large numbers say about the next spin?",
                     "options": ["Nothing: the spins are independent, and the law only describes long-run averages", "Black is more likely now", "Red is more likely now", "The wheel must be broken"], "correctAnswer": 0,
                     "explanation": "The run is diluted by thousands of later spins; no single spin has to make up for it."},
                    {"id": "pcon-3", "question": "Which data would make you distrust the average most?",
                     "options": ["Heights of adults", "Rolls of a die", "Measurement errors of a scale", "Views per video on a platform where a few videos go viral"], "correctAnswer": 3,
                     "explanation": "Heavy tails: one viral video can outweigh all the others, so the average jumps when it appears."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "The values are i.i.d. with finite variance. Which statements are true? Select all.",
             "options": ["The average of $n$ values has mean $\\mu$ for every $n$", "For large $n$ the data itself becomes Gaussian", "For large $n$ the average is approximately Gaussian", "Doubling $n$ halves the standard error", "The standard deviation of the sum grows like $\\sqrt{n}$"],
             "correctAnswer": [0, 2, 4],
             "explanation": "Doubling $n$ divides the standard error by $\\sqrt2 \\approx 1.41$ only, and the data keeps its own shape."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "$\\sigma = 30$ and $n = 9$. What is the standard error of the average?",
             "correctAnswer": "10",
             "explanation": "$30/\\sqrt{9} = 10$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "After ten heads in a row, a fair coin is more likely to show tails, because the proportion must return to 50%.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: each toss is still 50/50. The proportion returns to 50% because later tosses dilute the run."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "With 100 samples the standard error is 3. What is it with 900 samples?",
             "correctAnswer": "1",
             "explanation": "9 times the data makes the standard error $\\sqrt{9} = 3$ times smaller."},
            {"id": "q5", "type": "mcq", "dimension": "Theory",
             "question": "Why can you use a Gaussian to describe the average bill of 400 customers, although single bills are strongly skewed?",
             "options": ["Because bills are never negative", "Because 400 bills form a bell-shaped histogram", "Because the mean and the median are equal", "Because the central limit theorem applies to averages of many i.i.d. values, whatever their shape"], "correctAnswer": 3,
             "explanation": "Only a finite variance and a large enough sample are needed."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "A classifier gets 80% right on 1,600 test examples. What is the standard error of this accuracy (as a number between 0 and 1)?",
             "correctAnswer": "0.01", "tolerance": 0.0005,
             "explanation": "$\\sqrt{0.8 \\times 0.2/1600} = \\sqrt{0.0001} = 0.01$: one percentage point."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "A report says: \"average delivery time 30.2 ± 14.7 minutes\", meant as the uncertainty of the **average** over 2,500 deliveries. What's wrong with the code?",
             "code": "mean = times.mean()\nerr = times.std(ddof=1)\nprint(f'{mean:.1f} ± {err:.1f}')",
             "options": ["`ddof=1` should be `ddof=0`", "`err` is the spread of single deliveries; for the average, divide it by `np.sqrt(len(times))`", "It should use the median", "2,500 deliveries are too few"], "correctAnswer": 1,
             "explanation": "The standard error is $14.7/50 \\approx 0.29$ minutes. Both numbers are useful, but they answer different questions."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "A chain ranks its 500 shops by average customer rating. Both the top 10 and the bottom 10 are shops with very few ratings. What is the best reading?",
             "options": ["Small shops are either excellent or terrible", "The ranking software has a bug", "Averages of few ratings vary the most, so small shops fill both ends by chance; take the number of ratings into account", "Large shops manipulate their ratings"], "correctAnswer": 2,
             "explanation": "The standard error is $\\sigma/\\sqrt{n}$. A fair ranking pulls averages with few ratings towards the overall mean."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for estimating the probability that an average exceeds a threshold.",
             "items": ["Convert the threshold into a z-score", "Find $\\mu$ and $\\sigma$ of a single value", "Look up $1 - \\Phi(z)$", "Compute the standard error $\\sigma/\\sqrt{n}$"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Single value, average, z-score, probability."},
            {"id": "q10", "type": "interview", "dimension": "Arch",
             "question": "An interviewer asks: *\"Our new model scores 90.5% on the 1,000-example test set and the old one 90.0%. Should we ship it?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["The standard error of each accuracy is about 0.95 points, so a gap of 0.5 points can easily be noise",
                               "Compare both models on the same examples (a paired comparison), get a larger test set, or run an online experiment",
                               "A standard error shrinks only with the square root of the sample size, so detecting small gains takes far more data; also weigh the cost and risk of the change"],
             "explanation": "The size of the noise, a better comparison, and the price of precision."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Put the two theorems to the test.** Customer spending is strongly skewed: many small bills, a few large ones. Check with your own simulations whether averages really behave as promised, and find out when they don't.\n\n1. `sample_means` repeats an experiment many times, and `skewness` measures how lopsided the result is. Watch it fall as $n$ grows.\n2. `standard_error` and `coverage`: in real life you have **one** sample and must estimate $\\sigma$ from it. How often does \"average ± 1.96 standard errors\" really contain the true mean? For small skewed samples you'll get less than the promised 95%.\n3. `tail_probability` and `samples_needed`: use the CLT to answer Meena's questions without any simulation.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Averages of skewed data", "description": "Simulate many averages and measure their skewness.", "tests": M1_TESTS},
                {"id": "m2", "title": "Is the 95% promise kept?", "description": "Standard errors from single samples, checked by simulation.", "tests": M2_TESTS},
                {"id": "m3", "title": "Answers without simulation", "description": "Tail probabilities and sample sizes from the CLT.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
# r-p1, r-p3
assert 12 * 68 == 816 and round(12 * math.sqrt(12), 1) == 41.6 and round(34 / 41.6, 2) == 0.82 and round(1 - Phi(0.82), 2) == 0.21
assert math.isclose(math.sqrt(0.9 * 0.1 / 400), 0.015) and round(math.sqrt(2) * 0.015, 3) == 0.021
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], _q["id"]

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(chapter, f, indent=2, ensure_ascii=False)
    f.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
