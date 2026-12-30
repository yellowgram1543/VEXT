"""
Generates A5.9 "Estimation and Confidence Intervals"
(after Think Stats and All of Statistics, written in our own words).

Run from the repo root:
    python3 scripts/content/probability/a5_9_estimation.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "probability", "chapters", "09-estimation-and-confidence-intervals.json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#2E86AB"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
SALES = [52, 61, 48, 70, 55, 64, 58, 49, 73, 60]
S = math.sqrt(sum((x - 59) ** 2 for x in SALES) / 9)
SE = S / math.sqrt(10)
assert sum(SALES) / 10 == 59 and round(S, 2) == 8.39 and round(SE, 2) == 2.65
assert (round(59 - 1.96 * SE, 1), round(59 + 1.96 * SE, 1)) == (53.8, 64.2)
assert (round(59 - 2.262 * SE, 1), round(59 + 2.262 * SE, 1)) == (53.0, 65.0)
# 2.262 is the 97.5% quantile of Student's t with 9 degrees of freedom: integrate its density
_c = math.gamma(5) / (math.sqrt(9 * math.pi) * math.gamma(4.5))
_h = 2.262 / 20000
_area = sum(_c * (1 + ((i + 0.5) * _h) ** 2 / 9) ** -5 * _h for i in range(20000))
assert round(0.5 + _area, 4) == 0.975
# MSE of the two variance estimators for Gaussian data, n = 5, sigma = 1
assert 2 / (5 - 1) == 0.5 and (2 * 5 - 1) / 5**2 == 0.36
# shrinking: mu = 2, SE = 1
assert 2**2 / (2**2 + 1) == 0.8 and math.isclose(0.8**2 * 1 + (1 - 0.8) ** 2 * 4, 0.8)
# survey: 240 of 400
assert 240 / 400 == 0.6 and round(math.sqrt(0.6 * 0.4 / 400), 4) == 0.0245 and round(1.96 * 0.0245, 3) == 0.048
# zero complaints: rule of three
assert 3 / 150 == 0.02 and round(1 - 0.05 ** (1 / 150), 3) == 0.020 and round(-math.log(0.05), 2) == 3.0
# share of distinct points in a bootstrap sample
assert round(1 - math.exp(-1), 3) == 0.632 and round(1 - (1 - 1 / 1000) ** 1000, 3) == 0.632
# Beta-Bernoulli
assert (2 + 3) / (4 + 4) == 0.625 and round((2 + 30) / (4 + 40), 3) == 0.727 and (3 + 1) / (4 + 2) == 2 / 3
# practice and quiz
assert 2**2 + 5 == 9 and math.isclose(1.96 * 20 / math.sqrt(100), 3.92) and (1 + 7) / (2 + 8) == 0.8 and 3 / 60 == 0.05
assert 3**2 + 4**2 == 25 and (2 + 14) / (4 + 16) == 0.8 and 40 * 5 / 4 == 50

TRACE_CODE = """data = [2, 5, 8]
picks = [2, 0, 2]
sample = [data[i] for i in picks]
boot_mean = sum(sample) / 3
shift = boot_mean - sum(data) / 3"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {k: (list(v) if isinstance(v, list) else v) for k, v in ns.items() if k not in ("__builtins__", "i")}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[3]["vars"]["boot_mean"] == 6.0 and TRACE[4]["vars"]["shift"] == 1.0
for step, note in zip(TRACE, [
        "Three observations. Their mean is 5.",
        "Three random positions, drawn with replacement: position 2 came up twice.",
        "The bootstrap sample: 8 appears twice and 5 not at all.",
        "The mean of this bootstrap sample.",
        "It missed the original mean by 1. Thousands of such misses show how much a mean of 3 values varies."]):
    step["note"] = note

CODE_BOOT = """import random, statistics

sales = [52, 61, 48, 70, 55, 64, 58, 49, 73, 60]      # cups of chai on ten days
rng = random.Random(1)

def bootstrap(stat, B=10000):
    return sorted(stat(rng.choices(sales, k=len(sales))) for _ in range(B))

for name, stat in [('mean', statistics.fmean), ('median', statistics.median)]:
    values = bootstrap(stat)
    low, high = values[250], values[9749]              # cut off 2.5% on each side
    print(f'{name:<7} estimate {stat(sales):.1f}   standard error {statistics.stdev(values):.1f}   95% interval {low:.0f} to {high:.0f}')

s = statistics.stdev(sales)
print(f'formula for the mean: standard error {s / 10 ** 0.5:.1f}')"""

CODE_COVER = """import random, statistics

rng = random.Random(7)
mu, sigma, n, runs = 60, 8, 10, 20000                 # we know the truth here
hits_z = hits_t = 0
for _ in range(runs):
    xs = [rng.gauss(mu, sigma) for _ in range(n)]
    miss = abs(statistics.fmean(xs) - mu)
    se = statistics.stdev(xs) / n ** 0.5
    hits_z += miss <= 1.96 * se
    hits_t += miss <= 2.262 * se                      # Student's t for n = 10
print(f'intervals with 1.96  contain the true mean in {hits_z / runs:.2f} of the runs')
print(f'intervals with 2.262 contain the true mean in {hits_t / runs:.2f} of the runs')"""

OUT_BOOT, OUT_COVER = run(CODE_BOOT), run(CODE_COVER)
print(OUT_BOOT, OUT_COVER, sep="\n")
assert "mean    estimate 59.0   standard error 2.5" in OUT_BOOT and "formula for the mean: standard error 2.7" in OUT_BOOT
assert "0.92 of" in OUT_COVER and "0.95 of" in OUT_COVER

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np

# Cups of chai sold per day
OLD_SPOT = [52, 61, 48, 70, 55, 64, 58, 49, 73, 60]
NEW_SPOT = [66, 59, 81, 72, 64, 90, 58, 77]


def mean_ci(xs, z=1.96):
    # TODO: (low, high) = mean -/+ z * s / sqrt(n), with the n - 1 standard deviation
    pass


def bootstrap(xs, stat, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    # TODO: an array of B values of stat, each computed on a resample of xs:
    # same size as xs, drawn WITH replacement (rng.choice)
    pass


def percentile_interval(values, level=0.95):
    # TODO: (low, high), cutting off the same share on both sides. Use np.quantile.
    pass


def difference_ci(a, b, stat, B=2000, seed=0, level=0.95):
    rng = np.random.default_rng(seed)
    # TODO: bootstrap interval for stat(b) - stat(a). Resample a and b separately.
    pass


def beta_update(a, b, k, n):
    # TODO: prior Beta(a, b), then k successes in n trials.
    # Return (new a, new b, posterior mean).
    pass


print("mean, by formula:", mean_ci(OLD_SPOT))
medians = bootstrap(OLD_SPOT, np.median)
if medians is not None:
    print("median, by bootstrap:", percentile_interval(medians))
    print("new minus old spot:", difference_ci(OLD_SPOT, NEW_SPOT, np.mean))
'''
NEW = [66, 59, 81, 72, 64, 90, 58, 77]
M1_TESTS = f"""import numpy as np
_x = {SALES}
_c = mean_ci(_x)
assert _c is not None, 'mean_ci returns nothing yet'
_se = (634 / 9) ** 0.5 / 10 ** 0.5
assert abs(_c[0] - (59 - 1.96 * _se)) < 1e-9 and abs(_c[1] - (59 + 1.96 * _se)) < 1e-9, 'use the standard ERROR s / sqrt(n), with n - 1 inside s'
_c = mean_ci(_x, z=2.262)
assert abs(_c[1] - (59 + 2.262 * _se)) < 1e-9, 'use the z that was passed in'
_b = bootstrap(_x, np.mean, B=4000, seed=1)
assert _b is not None, 'bootstrap returns nothing yet'
assert len(_b) == 4000, 'one value of the statistic per resample'
assert np.std(_b) > 0.5, 'all the resamples are equal: draw WITH replacement'
assert abs(np.std(_b) - 7.96 / 10 ** 0.5) < 0.2, 'each resample must have the same size as the data'
assert abs(np.mean(_b) - 59) < 0.3
assert np.array_equal(_b, bootstrap(_x, np.mean, B=4000, seed=1)), 'the same seed must give the same result'
assert set(np.unique(bootstrap(_x, np.max, B=500))) <= set(_x), 'apply stat to each resample'"""
M2_TESTS = f"""import numpy as np
_p = percentile_interval(np.arange(1001))
assert _p is not None, 'percentile_interval returns nothing yet'
assert np.allclose(_p, (25, 975)), 'a 95% interval cuts off 2.5% on EACH side'
assert np.allclose(percentile_interval(np.arange(1001), level=0.8), (100, 900))
_lo, _hi = percentile_interval(bootstrap({SALES}, np.median, B=4000, seed=3))
assert 49 <= _lo <= 54 and 62 <= _hi <= 68, 'interval for the median of the sales'"""
M3_TESTS = f"""import numpy as np
_a, _b = {SALES}, {NEW}
_d = difference_ci(_a, _b, np.mean, B=4000, seed=2)
assert _d is not None, 'difference_ci returns nothing yet'
assert _d[0] < 11.875 < _d[1], 'compute stat(b) - stat(a): the observed difference is 11.875'
assert abs(_d[0] - 3.4) < 1.5 and abs(_d[1] - 20.5) < 1.5, 'resample the two lists separately, each with its own size'
_n = difference_ci(_a, _b, np.mean, B=4000, seed=2, level=0.5)
assert _n[1] - _n[0] < 0.5 * (_d[1] - _d[0]), 'pass the level on: a 50% interval is much narrower'
_u = beta_update(2, 2, 3, 4)
assert _u is not None, 'beta_update returns nothing yet'
assert tuple(_u[:2]) == (5, 3), 'add the successes to a and the FAILURES to b'
assert abs(_u[2] - 0.625) < 1e-12
_s = beta_update(*beta_update(1, 1, 3, 5)[:2], 4, 5)
assert np.allclose(_s, beta_update(1, 1, 7, 10)), 'two updates in a row must equal one update with all the data'"""
_ns = {}
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "09-estimation-and-confidence-intervals.apply.py"), encoding="utf-8").read(), _ns)
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "pr-estimation",
    "slug": "09-estimation-and-confidence-intervals",
    "title": "Estimation and Confidence Intervals",
    "glossary": [
        {"term": "estimator", "definition": "A rule that turns data into a guess for an unknown quantity, such as the sample mean for $\\mu$. Because the data is random, the estimator is a random variable."},
        {"term": "bias of an estimator", "definition": "$E[\\hat\\theta] - \\theta$: how far the estimator is off on average. 0 means unbiased."},
        {"term": "mean squared error", "definition": "$E[(\\hat\\theta - \\theta)^2]$, which equals $\\text{bias}^2 + \\text{variance}$."},
        {"term": "consistent estimator", "definition": "An estimator that gets as close as you like to the true value as the sample grows."},
        {"term": "confidence interval", "definition": "A range computed from data by a method that captures the true value in a chosen share of repeated experiments, for example 95%."},
        {"term": "bootstrap", "definition": "Estimating how much a statistic varies by computing it on many resamples of the data, drawn with replacement."},
        {"term": "Student's t distribution", "definition": "A bell curve with heavier tails than the Gaussian. It replaces the Gaussian when $\\sigma$ is estimated from a small sample."},
        {"term": "Beta distribution", "definition": "A distribution over numbers between 0 and 1, used for unknown probabilities. $\\text{Beta}(a, b)$ has mean $\\frac{a}{a + b}$."},
        {"term": "credible interval", "definition": "A range that contains the unknown value with a given probability according to the posterior. It needs a prior."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "59 Cups, Give or Take",
                 "content": "Meena wants a loan for a second stall. The bank asks: *\"How many cups do you sell on an average day?\"* She has notes for ten days: 52, 61, 48, 70, 55, 64, 58, 49, 73, 60. The mean is 59.\n\nBut ten other days would have given another number. If she says \"59\", she sounds more certain than she is. The banker would prefer an honest answer: *\"About 59, and most likely between 53 and 65.\"*\n\nThis chapter is about such answers. What makes a guess a good one, how do you attach a fair range to it, and what do you do when there's no formula?"},
                {"id": "u-estimator", "type": "callout",
                 "data": {"variant": "definition", "label": "Estimator, bias and variance",
                          "body": "An **[[estimator]]** $\\hat\\theta$ is a rule that turns data into a guess for an unknown number $\\theta$. New data would give a new guess, so $\\hat\\theta$ is random. Judge the **rule**, not one lucky or unlucky guess:\n\n- **Bias**: $E[\\hat\\theta] - \\theta$. Is it right on average?\n- **Variance**: $\\operatorname{Var}(\\hat\\theta)$. How much does it jump around? Its square root is the standard error (A5.8).\n\nThe sample mean is unbiased for $\\mu$. The variance with $\\frac1n$ is biased, and with $\\frac{1}{n - 1}$ it's unbiased (A5.5)."}},
                {"id": "u-mse", "type": "callout",
                 "data": {"variant": "theorem", "label": "Total error = bias² + variance",
                          "body": "The average squared distance from the truth, the **[[mean squared error]]**, splits into two parts:\n\n$$E\\big[(\\hat\\theta - \\theta)^2\\big] = \\text{bias}^2 + \\operatorname{Var}(\\hat\\theta).$$\n\nThink of darts. Bias means that your throws centre on the wrong spot. Variance means that they're scattered. Both cost points.",
                          "proof": "Let $m = E[\\hat\\theta]$. Write $\\hat\\theta - \\theta = (\\hat\\theta - m) + (m - \\theta)$ and square. The cross term is $2(m - \\theta)\\,E[\\hat\\theta - m] = 0$. What remains is $\\operatorname{Var}(\\hat\\theta) + (m - \\theta)^2$."}},
                {"id": "u-counter", "type": "counterexample", "title": "Unbiased isn't always best",
                 "meta": {"misconception": "A biased estimator is always worse than an unbiased one.",
                          "correction": "Take the variance of 5 Gaussian values with $\\sigma = 1$. Dividing by $n - 1$ is unbiased, with mean squared error $0.5$. Dividing by $n$ is biased, but it varies less, and its mean squared error is only $0.36$. A small bias can be a good price for a large drop in variance. Regularisation in ML is built on exactly this trade."}},
                {"id": "u-viz-shrink", "type": "visualizer", "title": "Trade a little bias for less variance",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 1.2, "label": "shrink factor c"},
                     "y": {"min": 0, "max": 4.2, "label": "squared error"},
                     "params": [{"name": "m", "min": 0.5, "max": 4, "step": 0.1, "value": 2, "label": "true mean μ"},
                                {"name": "s", "min": 0.2, "max": 2, "step": 0.1, "value": 1, "label": "standard error"}],
                     "functions": [{"expr": "x^2*s^2 + (1 - x)^2*m^2", "label": "total error", "color": PURPLE},
                                   {"expr": "(1 - x)^2*m^2", "label": "bias squared", "color": ORANGE, "dashed": True},
                                   {"expr": "x^2*s^2", "label": "variance", "color": BLUE, "dashed": True}],
                     "points": [{"x": "m^2/(m^2 + s^2)", "y": "m^2*s^2/(m^2 + s^2)", "label": "best factor", "color": ORANGE}],
                     "instructions": "Instead of the sample mean $\\bar{X}$, report $c\\bar{X}$. At $c = 1$ it is unbiased, but the lowest total error lies to the left of 1. Make the standard error larger (little data): the best factor shrinks further. Make it small (lots of data): the best factor moves back to 1."}}},
                {"id": "u-ci", "type": "callout",
                 "data": {"variant": "theorem", "label": "A 95% confidence interval for a mean",
                          "body": "By the central limit theorem, $\\bar{X}$ lies within $1.96$ standard errors of $\\mu$ in about 95% of all samples. Turn this around: the interval\n\n$$\\bar{x} \\pm 1.96\\,\\frac{s}{\\sqrt{n}}$$\n\ncontains $\\mu$ in about 95% of all samples. That's a **[[confidence interval]]**. For 90% use $1.645$, and for 99% use $2.576$.\n\n**Small samples:** $s$ is itself uncertain, so the interval must be a bit wider. For roughly Gaussian data, [[Student's t distribution]] gives the right factor: $2.262$ for $n = 10$, $2.045$ for $n = 30$, and $1.96$ in the limit.",
                          "proof": "$P\\big(|\\bar{X} - \\mu| \\le 1.96\\,\\text{SE}\\big) \\approx 0.95$. The event \"$\\bar{X}$ is within $1.96\\,\\text{SE}$ of $\\mu$\" is the same event as \"$\\mu$ is within $1.96\\,\\text{SE}$ of $\\bar{X}$\". Replacing $\\sigma$ by $s$ changes little when $n$ is large."}},
                {"id": "u-we", "type": "worked-example", "title": "An answer for the bank",
                 "data": [
                     {"label": "Estimate", "content": "Ten days: $\\bar{x} = 59$ and $s \\approx 8.39$."},
                     {"label": "Standard error", "content": "$\\frac{8.39}{\\sqrt{10}} \\approx 2.65$ cups."},
                     {"label": "With 1.96", "content": "$59 \\pm 5.2$, so 53.8 to 64.2."},
                     {"label": "With the t factor", "content": "Only ten days, so use $2.262$: $59 \\pm 6.0$, or **53 to 65**."}],
                 "meta": {"insight": "The interval is about the average day, not about single days. Single days went from 48 to 73."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "Meena's 95% confidence interval is 53 to 65 cups. What does the \"95%\" refer to?",
                 "data": {"options": ["95% of all days have sales between 53 and 65", "The method: about 95% of intervals built this way contain the true mean", "95% of the ten observed days are in the interval", "Next month's mean will be in the interval with probability 95%"],
                          "answer": "The method: about 95% of intervals built this way contain the true mean.",
                          "explanation": "Of her ten days, only five are between 53 and 65. The interval is about the unknown *mean*, not about days."}},
                {"id": "u-pitfall-ci", "type": "pitfall",
                 "meta": {"misconception": "There's a 95% probability that the true mean lies between 53 and 65.",
                          "correction": "In the frequentist view, the true mean is a fixed number: it either is in this interval or it isn't. What is random is the interval. If 100 people each collected data and built a 95% interval, about 95 of them would catch the true mean, and you can't tell from the outside whether you're one of the unlucky five. To talk about the probability of the *parameter*, you need a prior; see the Beta example below."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: an interval for a proportion",
                 "data": {"steps": [
                     {"content": "240 of 400 customers prefer ginger chai. A proportion is an average of 0s and 1s, so $\\text{SE} = \\sqrt{\\hat{p}(1 - \\hat{p})/n}$."},
                     {"blank": True, "prompt": "Estimate $\\hat{p} = \\;?$", "format": "numeric", "answer": "0.6"},
                     {"blank": True, "prompt": "Standard error $\\sqrt{0.6 \\times 0.4/400} = \\;?$ (3 decimals)", "format": "numeric", "answer": "0.0245", "tolerance": 0.0006},
                     {"blank": True, "prompt": "Margin $1.96 \\times \\text{SE} = \\;?$ (2 or 3 decimals)", "format": "numeric", "answer": "0.048", "tolerance": 0.0025}],
                     "explanation": "The interval is $0.60 \\pm 0.048$, or about 55% to 65%. That's where the \"margin of error\" in opinion polls comes from."}},
                {"id": "u-three", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Zero complaints doesn't mean zero risk",
                          "body": "150 customers tried the new masala and nobody complained. $\\hat{p} = 0$, and the formula gives a margin of 0. That can't be right: a rate of 1% could easily produce 150 happy customers in a row.\n\nAsk instead: how large can $p$ be before \"zero in $n$\" becomes surprising? Solve $(1 - p)^n = 0.05$. For small $p$ this gives the **rule of three**:\n\n$$p \\lesssim \\frac{3}{n}.$$\n\nWith 95% confidence, the complaint rate is below $3/n$. The same rule applies to a model that made no mistakes on a small test set."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "Zero complaints in 150 servings. By the rule of three, below which value does the complaint rate lie with 95% confidence?",
                          "format": "numeric", "answer": "0.02", "tolerance": 0.0005,
                          "explanation": "$3/150 = 0.02$, so up to 2% is still plausible."}},
                {"id": "u-boot", "type": "callout",
                 "data": {"variant": "key-idea", "label": "The bootstrap: no formula needed",
                          "body": "What if Meena wants the **median**, or a ratio, or the F1 score of a classifier? There's no simple formula for the standard error. If only she could collect thousands of new samples!\n\nThe **[[bootstrap]]** does the next best thing. The data is our best picture of the population, so draw new samples **from the data**:\n\n1. Draw $n$ values from your $n$ data points, **with replacement**.\n2. Compute the statistic on this resample.\n3. Repeat a few thousand times.\n4. The standard deviation of the results estimates the standard error. The middle 95% of them is a **percentile interval**.\n\nIn each resample some points appear several times and others not at all. On average, about 63% of the points are included."}},
                {"id": "u-boot-counter", "type": "pitfall",
                 "meta": {"misconception": "The bootstrap creates new data, so it makes the estimate more accurate.",
                          "correction": "No new information appears. The bootstrap measures the uncertainty that is already there. It also has limits: with 5 data points the picture of the population is too coarse; for the maximum it fails, because no resample can exceed the largest observed value; and dependent data (such as time series) must be resampled in blocks."}},
                {"id": "u-beta", "type": "callout",
                 "data": {"variant": "theorem", "label": "The Bayesian answer: a distribution for the unknown",
                          "body": "Four customers taste a new recipe and three like it. Is the true share really 75%? Start with a prior belief about $p$, a **[[Beta distribution]]**, and update it with Bayes' theorem (A5.2). The result is remarkably simple:\n\n$$\\text{Beta}(a, b) \\;\\xrightarrow{\\;k \\text{ successes in } n\\;}\\; \\text{Beta}(a + k,\\; b + n - k).$$\n\nThe prior acts like $a$ earlier successes and $b$ earlier failures. With $\\text{Beta}(2, 2)$ (\"probably near one half\") and 3 of 4 successes, you get $\\text{Beta}(5, 3)$, with mean $\\frac58 = 0.625$. With 30 of 40, the mean is $\\frac{32}{44} \\approx 0.727$: the data takes over.\n\nThe middle 95% of the posterior is a **[[credible interval]]**. Here you *may* say \"$p$ is in it with probability 95%\", given your prior.",
                          "proof": "The density of $\\text{Beta}(a, b)$ is proportional to $p^{a - 1}(1 - p)^{b - 1}$, and the likelihood is proportional to $p^k(1 - p)^{n - k}$. Their product is proportional to $p^{a + k - 1}(1 - p)^{b + n - k - 1}$, which is again a Beta density."}},
                {"id": "u-viz-beta", "type": "visualizer", "title": "Belief about a probability, updated by data",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 1, "label": "share of customers who like it"},
                     "y": {"min": 0, "max": 6, "label": "density"},
                     "params": [{"name": "k", "min": 0, "max": 20, "step": 1, "value": 3, "label": "liked it"},
                                {"name": "f", "min": 0, "max": 20, "step": 1, "value": 1, "label": "didn't like it"}],
                     "functions": [{"expr": "gamma(k + f + 4)/(gamma(k + 2)*gamma(f + 2))*x^(k + 1)*(1 - x)^(f + 1)", "label": "belief after the data", "color": PURPLE},
                                   {"expr": "6*x*(1 - x)", "label": "belief before", "color": GREY, "dashed": True}],
                     "points": [{"x": "(k + 2)/(k + f + 4)", "y": 0, "label": "posterior mean", "color": ORANGE}],
                     "instructions": "Start with 3 likes and 1 dislike: the belief moves, but stays wide. Go to 15 and 5, the same ratio: it becomes narrow and lies closer to 75%. Then try 0 likes and 5 dislikes: the estimate is low, but not 0."}}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Consistency, smoothing and better bootstrap intervals",
                 "content": "**Consistency.** A [[consistent estimator]] reaches the truth with unlimited data. The variance with $\\frac1n$ is biased but consistent: its bias, $-\\sigma^2/n$, disappears. For most work, consistency matters more than being exactly unbiased.\n\n**Laplace smoothing is a prior.** In A5.2 you added 1 to the counts. That's the posterior mean under $\\text{Beta}(1, 1)$, the uniform prior.\n\n**Better intervals for proportions.** The simple formula is poor for small $n$ or for $\\hat{p}$ near 0 or 1. The *Wilson* interval fixes this and is a good default in software. For skewed statistics, the *BCa* bootstrap corrects the percentile interval.\n\n**Two kinds of 95%.** Confidence and credible intervals often look almost the same when there's plenty of data. They answer different questions: *how reliable is my method?* and *what should I believe now?*",
                 "data": {"level": "optional"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**Report metrics with an interval.** \"F1 = 0.83\" says little; \"0.83, with a 95% interval of 0.79 to 0.87\" says how far to trust it. For metrics without a formula, resample the **test examples** and recompute the metric a few thousand times. To compare two models, resample the same examples for both and look at the *difference*.\n\n**Bagging and random forests** train each tree on a bootstrap sample and average the results, which reduces the variance (B4.1). The roughly 37% of points left out of each sample even provide a free validation set.\n\n**Bias and variance of models.** A model is an estimator too. Simple models have high bias, flexible ones high variance, and regularisation moves you between the two (B1.3).\n\n**Learning while choosing.** Recommendation systems keep a Beta distribution for the click rate of each item, draw one random value from each, and show the item with the highest draw. Uncertain items get tried, and poor ones fade out. This is called *Thompson sampling*."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "An estimator is a rule and a random variable. Judge it by bias and variance.",
                     "Mean squared error = bias² + variance. A little bias can pay off.",
                     "95% confidence interval for a mean: $\\bar{x} \\pm 1.96\\,s/\\sqrt{n}$. For small samples use the larger t factor.",
                     "The 95% describes the method: about 95% of such intervals catch the true value.",
                     "Zero events in $n$ trials: the rate may still be up to about $3/n$.",
                     "Bootstrap: resample the data with replacement and recompute the statistic. It measures uncertainty; it doesn't add information.",
                     "Beta–Bernoulli: add successes to $a$ and failures to $b$."],
                     "formulas": ["\\text{MSE} = \\text{bias}^2 + \\text{variance}",
                                  "\\bar{x} \\pm 1.96\\,\\frac{s}{\\sqrt{n}}",
                                  "\\hat{p} \\pm 1.96\\sqrt{\\tfrac{\\hat{p}(1 - \\hat{p})}{n}}",
                                  "\\text{mean} = \\frac{a + k}{a + b + n}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "One bootstrap sample by hand",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 3, "variable": "boot_mean", "answer": "6.0"},
                                      {"atStep": 4, "variable": "shift", "answer": "1.0"}]}},
                {"id": "r-code-boot", "type": "runnable-code", "title": "Bootstrap the mean and the median",
                 "data": {"code": CODE_BOOT, "editable": True, "packages": [], "expectedOutput": OUT_BOOT}},
                {"id": "r-code-cover", "type": "runnable-code", "title": "Do 95% intervals keep their promise?",
                 "data": {"code": CODE_COVER, "editable": True, "packages": [], "expectedOutput": OUT_COVER}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["100 customers spend 60 rupees on average, with $s = 20$.",
                                    "The standard error is $20/\\sqrt{100} = 2$.",
                                    "The 95% confidence interval for the mean is $60 \\pm 1.96 \\times 20$, so 20.8 to 99.2.",
                                    "So 100 customers tell us almost nothing about the mean."],
                          "errorLine": 2,
                          "explanation": "The margin uses the standard **error**: $60 \\pm 1.96 \\times 2$, or 56.1 to 63.9. The range 20.8 to 99.2 describes where most *single customers* lie (if spending is roughly Gaussian)."}},
                {"id": "r-matching", "type": "matching", "title": "Match the question to the method",
                 "data": {"left": ["Interval for a mean, 500 values", "Interval for a mean, 8 roughly Gaussian values", "Interval for the median", "No failure seen in 300 tests", "Click rate of a new item, with a prior belief"],
                          "right": ["$\\bar{x} \\pm 1.96\\,s/\\sqrt{n}$", "The same with a larger t factor", "Bootstrap", "Rule of three", "Beta posterior"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "With a formula and enough data, use the formula. Otherwise resample, or bring in a prior."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Bias of an estimator", "back": "$E[\\hat\\theta] - \\theta$."},
                     {"front": "Mean squared error, in two parts", "back": "$\\text{bias}^2 + \\text{variance}$."},
                     {"front": "95% interval for a mean, large $n$", "back": "$\\bar{x} \\pm 1.96\\,s/\\sqrt{n}$."},
                     {"front": "What does the 95% describe?", "back": "The method: the share of intervals that contain the true value."},
                     {"front": "How do you draw a bootstrap sample?", "back": "With replacement, the same size as the data."},
                     {"front": "Zero events in $n$ trials", "back": "The rate is below about $3/n$ (95% confidence)."},
                     {"front": "Update of $\\text{Beta}(a, b)$", "back": "$\\text{Beta}(a + \\text{successes},\\; b + \\text{failures})$."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "The banker asks: \"So there's a 95% chance that you sell between 53 and 65 cups tomorrow?\" In 2–4 sentences, explain what Meena's interval really says.",
                          "minChars": 80,
                          "modelAnswer": "No, the interval is about her average day, not about tomorrow. Single days vary much more: in her notes they went from 48 to 73. The interval 53 to 65 comes from a method that catches the true long-run average in about 95% of cases, so it shows how precisely ten days pin that average down. With more days it would become narrower, but single days would stay just as variable.",
                          "rubric": ["The interval is about the mean, not about a single day", "95% describes how often the method works", "More data narrows the interval, but not the spread of single days"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Tickets are numbered 1, 2, 3, … up to an unknown $N$. You find 4 tickets, and the highest number is 40. Why is 40 a biased estimate of $N$, and how can you correct it?",
                 "solution": "The highest number you see can never exceed $N$ and is usually below it, so the estimate is too low on average. For values spread evenly over $(0, N]$, the mean of the maximum is $\\frac{n}{n + 1}N$. So multiply by $\\frac{n + 1}{n}$: $40 \\times \\frac54 = 50$."},
                {"id": "r-p2", "iconName": "calculator",
                 "instruction": "Meena wants a margin of ±2 cups instead of ±5.2. She has 10 days of data. About how many days does she need?",
                 "solution": "The margin must become $5.2/2 = 2.6$ times smaller, so she needs $2.6^2 \\approx 6.8$ times as much data: about 68 days in total."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "Two 95% intervals overlap slightly: 53 to 65 for the old spot, and 63 to 80 for the new one. Does the overlap prove that there's no difference?",
                 "solution": "No. The right question is whether an interval for the **difference** contains 0. The standard error of a difference is $\\sqrt{\\text{SE}_1^2 + \\text{SE}_2^2}$, which is smaller than $\\text{SE}_1 + \\text{SE}_2$, so two intervals can overlap a little although the difference is clear. You'll compute it in Apply."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "The true value is 50. An estimator gives 48 on average. What is its bias?",
                     "answer": "-2", "hint": "Expected value minus truth. The sign matters."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "An estimator has bias 2 and variance 5. What is its mean squared error?",
                     "answer": "9", "hint": "Square the bias; the variance is already squared."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "$s = 20$ and $n = 100$. What is the margin $1.96 \\times \\text{SE}$ of the 95% interval for the mean?",
                     "answer": "3.92", "tolerance": 0.01, "hint": "The standard error is 2."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "Prior $\\text{Beta}(1, 1)$, then 7 successes in 8 trials. What is the posterior mean?",
                     "answer": "0.8", "tolerance": 0.001, "hint": "$\\frac{1 + 7}{2 + 8}$. This is the Laplace smoothing of A5.2."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "A model makes no errors on 60 test cases. By the rule of three, up to what error rate is plausible with 95% confidence?",
                     "answer": "0.05", "tolerance": 0.001, "hint": "$3/n$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `proportion_ci(k, n)`, which returns the 95% interval `(low, high)` for a proportion with `k` successes in `n` trials. A proportion can't be below 0 or above 1, so cut the interval off there.",
                     "initialCode": "def proportion_ci(k, n):\n    # TODO: p, standard error, margin; then keep the ends inside [0, 1]\n    pass\n\nprint(proportion_ci(240, 400))",
                     "solution": "def proportion_ci(k, n):\n    p = k / n\n    margin = 1.96 * (p * (1 - p) / n) ** 0.5\n    return max(0, p - margin), min(1, p + margin)\n\nlow, high = proportion_ci(240, 400)\nprint(round(low, 3), round(high, 3))",
                     "expected": "0.552 0.648",
                     "tests": "_l, _h = proportion_ci(240, 400)\nassert abs(_l - (0.6 - 1.96 * 0.0006 ** 0.5)) < 1e-12 and abs(_h - (0.6 + 1.96 * 0.0006 ** 0.5)) < 1e-12, 'margin = 1.96 * sqrt(p(1 - p)/n)'\n_l, _h = proportion_ci(1, 10)\nassert _l == 0 and 0.28 < _h < 0.29, 'the lower end must not be negative'\nassert proportion_ci(9, 10)[1] == 1, 'the upper end must not exceed 1'",
                     "hints": ["`p = k / n`.", "`max(0, ...)` and `min(1, ...)` cut off the ends."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "You ran an estimator many times in a simulation where you know the truth. Write `error_parts(estimates, truth)`, which returns `(bias, variance, mse)`. Divide by the number of estimates everywhere, so that `mse == bias**2 + variance`.",
                     "initialCode": "def error_parts(estimates, truth):\n    n = len(estimates)\n    # TODO: bias, variance around the MEAN of the estimates, mse around the TRUTH\n    pass\n\nprint(error_parts([4, 6, 8, 6], 5))",
                     "solution": "def error_parts(estimates, truth):\n    n = len(estimates)\n    mean = sum(estimates) / n\n    variance = sum((e - mean) ** 2 for e in estimates) / n\n    mse = sum((e - truth) ** 2 for e in estimates) / n\n    return mean - truth, variance, mse\n\nprint(error_parts([4, 6, 8, 6], 5))",
                     "expected": "(1.0, 2.0, 3.0)",
                     "tests": "_b, _v, _m = error_parts([4, 6, 8, 6], 5)\nassert abs(_b - 1) < 1e-12, 'bias = average estimate - truth'\nassert abs(_v - 2) < 1e-12, 'the variance is measured around the average estimate'\nassert abs(_m - 3) < 1e-12, 'the mse is measured around the truth'\n_b, _v, _m = error_parts([1, 2, 9], 7)\nassert abs(_m - (_b ** 2 + _v)) < 1e-12 and _b < 0",
                     "hints": ["Compute the average estimate first.", "The two sums differ only in what you subtract."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "You collect 4 times as much data. What happens to a 95% confidence interval for the mean?",
                     "options": ["It becomes about 4 times narrower", "It stays the same, because the level is still 95%", "It becomes wider, because there is more data to cover", "It becomes about half as wide"], "correctAnswer": 3,
                     "explanation": "The width is proportional to $1/\\sqrt{n}$. The level doesn't change; the precision does."},
                    {"id": "pcon-2", "question": "Why must a bootstrap sample be drawn **with** replacement?",
                     "options": ["Because it's faster", "Because otherwise every resample of size $n$ contains exactly the same values, and nothing varies", "Because the data has to be sorted", "Because the data isn't Gaussian"], "correctAnswer": 1,
                     "explanation": "Drawing all $n$ points without replacement just shuffles the data."},
                    {"id": "pcon-3", "question": "When does the prior matter most in a Beta–Bernoulli model?",
                     "options": ["When there's little data", "When there's a lot of data", "Always equally", "Never"], "correctAnswer": 0,
                     "explanation": "The prior counts like $a + b$ earlier observations. Hundreds of real ones outweigh it."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? Select all.",
             "options": ["An estimator is a random variable", "An unbiased estimator always has the smallest mean squared error", "Mean squared error = bias² + variance", "A 99% confidence interval is narrower than a 95% one from the same data", "More data narrows a confidence interval for the mean"],
             "correctAnswer": [0, 2, 4],
             "explanation": "A biased estimator with less variance can win, and more confidence requires a *wider* interval."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "An estimator has bias 3 and **standard deviation** 4. What is its mean squared error?",
             "correctAnswer": "25",
             "explanation": "$3^2 + 4^2 = 25$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "A 95% confidence interval for the mean contains about 95% of the data points.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: it's a range for the *mean*. With a lot of data it becomes very narrow and contains hardly any points."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "A 95% interval for a mean is 4 units wide, with $n = 50$. About how wide will it be with $n = 200$?",
             "correctAnswer": "2",
             "explanation": "4 times the data halves the width."},
            {"id": "q5", "type": "mcq", "dimension": "Theory",
             "question": "You have 80 data points. What does one bootstrap sample look like?",
             "options": ["40 points, drawn without replacement", "80 new measurements", "80 points drawn from the data with replacement", "The data with the outliers removed"], "correctAnswer": 2,
             "explanation": "Same size, with replacement, so some points repeat and others are missing."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "Your prior is $\\text{Beta}(2, 2)$. Then 14 of 16 customers like the recipe. What is the posterior mean?",
             "correctAnswer": "0.8", "tolerance": 0.001,
             "explanation": "$\\frac{2 + 14}{4 + 16} = 0.8$, a bit below the raw share of $0.875$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This bootstrap reports a standard error of exactly 0 for the mean. What's wrong?",
             "code": "means = [rng.choice(x, size=len(x), replace=False).mean()\n         for _ in range(5000)]\nprint(np.std(means))",
             "options": ["5000 repetitions are too few", "It should use the median", "`np.std` needs `ddof=1`", "`replace=False` only shuffles the data, so every mean is the same; use `replace=True`"], "correctAnswer": 3,
             "explanation": "All $n$ points without replacement are always the same $n$ points."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "A new model improves accuracy by 0.6 points, with a 95% interval for the improvement of −0.2 to 1.4 points. What is the best reading?",
             "options": ["The new model is better, because 0.6 is positive", "The data is consistent with a small loss, no change, or a gain of up to about 1.4 points; more test data would narrow this down", "The new model is worse, because the interval contains negative values", "The improvement is exactly 0"], "correctAnswer": 1,
             "explanation": "An interval that contains 0 doesn't prove \"no difference\". It says that the question is still open."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps of a bootstrap interval for the median.",
             "items": ["Repeat a few thousand times", "Take the 2.5% and 97.5% quantiles of all the medians", "Draw $n$ points with replacement", "Compute the median of the resample"],
             "correctAnswer": [2, 3, 0, 1],
             "explanation": "Resample, compute, repeat, cut off the tails."},
            {"id": "q10", "type": "interview", "dimension": "Arch",
             "question": "An interviewer asks: *\"How would you put error bars on the F1 score of your classifier, and on the difference between two classifiers?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Bootstrap the test set: resample examples with replacement, recompute F1 each time, and take the 2.5% and 97.5% quantiles",
                               "For the comparison, use the same resampled examples for both models and look at the interval of the difference",
                               "Name the limits: examples must be independent (resample whole users or documents if they belong together), and this doesn't cover randomness in training; for that, train with several seeds"],
             "explanation": "Resample examples, compare in pairs, and know what the interval leaves out."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Honest numbers for the bank.** Meena has ten days of sales at her old spot and eight days at a trial spot. Turn them into estimates with fair ranges.\n\n1. `mean_ci` and `bootstrap`: an interval from the formula, and a general resampling tool that works for **any** statistic.\n2. `percentile_interval`: turn the bootstrap values into an interval, for example for the median.\n3. `difference_ci`: is the new spot really better? Build an interval for the **difference**, and see whether it contains 0. `beta_update`: keep track of a success rate, one batch of customers at a time.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Formula and bootstrap", "description": "An interval for the mean, and resampling for any statistic.", "tests": M1_TESTS},
                {"id": "m2", "title": "Percentile intervals", "description": "From bootstrap values to an interval, at any level.", "tests": M2_TESTS},
                {"id": "m3", "title": "Compare and update", "description": "An interval for a difference, and Beta updates.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
assert sum(53 <= x <= 65 for x in SALES) == 5                                   # prediction explanation
assert sum(NEW) / len(NEW) - 59 == 11.875 and round((5.2 / 2) ** 2, 1) == 6.8   # m3 tests, r-p2
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], _q["id"]

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(chapter, f, indent=2, ensure_ascii=False)
    f.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
