"""
Generates A5.10 "Hypothesis Testing and A/B Tests"
(after Think Stats and All of Statistics, written in our own words).

Run from the repo root:
    python3 scripts/content/probability/a5_10_hypothesis_testing.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import itertools
import json
import math
import os
from fractions import Fraction as Fr

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "probability", "chapters", "10-hypothesis-testing-and-ab-tests.json")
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
# recipes: 90 of 200 come back (old), 110 of 200 (new)
assert 90 / 200 == 0.45 and 110 / 200 == 0.55 and (90 + 110) / 400 == 0.5
assert math.isclose(math.sqrt(0.25 * (2 / 200)), 0.05) and round(2 * (1 - Phi(2)), 3) == 0.046
# exact permutation p-value: how the 200 returners fall into the new group
EXACT = float(sum(Fr(math.comb(200, k) * math.comb(200, 200 - k), math.comb(400, 200)) for k in range(201) if abs(k - 100) >= 10))
assert round(EXACT, 3) == 0.057
_se = math.sqrt(2 * 0.45 * 0.55 / 200)
assert (round(0.1 - 1.96 * _se, 3), round(0.1 + 1.96 * _se, 3)) == (0.002, 0.198)
# six evenings: exact permutation test
QUIET, MUSIC = [52, 48, 50], [58, 61, 55]
_all = QUIET + MUSIC
_d = [sum(c) / 3 - (sum(_all) - sum(c)) / 3 for c in itertools.combinations(_all, 3)]
assert sum(MUSIC) / 3 - sum(QUIET) / 3 == 8 and len(_d) == 20 and sum(abs(x) >= 8 - 1e-9 for x in _d) == 2
# many tests
assert round(1 - 0.95**20, 2) == 0.64 and 0.05 / 20 == 0.0025 and 20 * 0.05 == 1
# power and sample size
assert round(1 - Phi(1.96 - 2), 2) == 0.52 and math.isclose(16 * 0.25 / 0.01, 400)
assert math.isclose(16 * 0.25 / 0.05**2, 1600) and math.isclose(16 * 0.25 / 0.04**2, 2500)
assert round(2 * (1.96 + 0.84) ** 2, 1) == 15.7
# how many significant results are false? 10% of ideas work, power 80%
assert 0.05 * 900 == 45 and 0.8 * 100 == 80 and 45 / 125 == 0.36
# practice and quiz
assert round(0.06 / 0.03, 9) == 2 and round(30 / 1001, 3) == 0.030 and 200 * 0.05 == 10 and 0.05 / 0.02 == 2.5
assert math.isclose(0.05 * 90 / (0.05 * 90 + 0.8 * 10), 0.36)

TRACE_CODE = """quiet, music = [52, 48, 50], [58, 61, 55]
observed = sum(music) / 3 - sum(quiet) / 3
splits = 6 * 5 * 4 // (3 * 2 * 1)
as_extreme = 2
p_value = as_extreme / splits"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {k: (list(v) if isinstance(v, list) else v) for k, v in ns.items() if k != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[1]["vars"]["observed"] == 8.0 and TRACE[4]["vars"]["p_value"] == 0.1
for step, note in zip(TRACE, [
        "Cups sold on three quiet evenings and three evenings with music.",
        "58 − 50: music evenings sold 8 cups more on average.",
        "Ways to choose which 3 of the 6 evenings get the label \"music\".",
        "Only the real split and its mirror image give a difference of 8 or more in size.",
        "2 of 20 splits: a difference like this isn't rare enough to rule out luck."]):
    step["note"] = note

CODE_PERM = """import random

old = [1] * 90 + [0] * 110          # 1 = the customer came back
new = [1] * 110 + [0] * 90
observed = sum(new) / 200 - sum(old) / 200
print(f'observed difference: {observed:.2f}')

rng = random.Random(3)
pool = old + new
runs, extreme = 20000, 0
for _ in range(runs):
    rng.shuffle(pool)               # if the recipe doesn't matter, the labels are arbitrary
    diff = sum(pool[200:]) / 200 - sum(pool[:200]) / 200
    extreme += abs(diff) >= observed - 1e-9
print(f'p-value by shuffling: {(extreme + 1) / (runs + 1):.2f}')"""

CODE_PEEK = """import random

rng = random.Random(11)
runs = 4000
peek = end = 0
for _ in range(runs):                             # A/A tests: there is NO difference
    total = 0
    stopped = False
    for look in range(1, 11):                     # 10 looks, 100 customers per group each
        total += rng.gauss(0, (2 * 100) ** 0.5)   # sum of the differences so far
        z = total / (2 * 100 * look) ** 0.5
        stopped = stopped or abs(z) > 1.96
    peek += stopped
    end += abs(z) > 1.96                          # only the last look counts
print(f'false alarms, one test at the end:       {end / runs:.2f}')
print(f'false alarms, stopping at any good look: {peek / runs:.1f}')"""

OUT_PERM, OUT_PEEK = run(CODE_PERM), run(CODE_PEEK)
print(OUT_PERM, OUT_PEEK, sep="\n")
assert "difference: 0.10" in OUT_PERM and "shuffling: 0.06" in OUT_PERM
assert "at the end:       0.05" in OUT_PEEK and "good look: 0.2" in OUT_PEEK

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import math
import numpy as np

# Rupees spent by customers who tasted each recipe
SPEND_OLD = [35, 42, 28, 51, 39, 44, 30, 47, 36, 40]
SPEND_NEW = [45, 52, 38, 49, 60, 41, 55, 47, 58, 43]


def two_proportion_test(k_a, n_a, k_b, n_b):
    # TODO: return (z, two-sided p-value) for the difference rate_b - rate_a.
    # Pool both groups for the standard error:
    #   p = all successes / all customers,  SE = sqrt(p (1 - p) (1/n_a + 1/n_b))
    # The two-sided p-value is math.erfc(abs(z) / math.sqrt(2)).
    pass


def permutation_test(a, b, B=5000, seed=0):
    rng = np.random.default_rng(seed)
    # TODO: two-sided p-value for the difference of the means.
    # Shuffle all values together (rng.permutation), split them into groups of the
    # original sizes, and count differences at least as large in size as the observed one.
    # Return (count + 1) / (B + 1).
    pass


def sample_size(p, delta, z_alpha=1.96, z_power=0.8416):
    # TODO: customers needed PER GROUP to detect a difference delta around a base rate p:
    # 2 p (1 - p) (z_alpha + z_power)^2 / delta^2, rounded up
    pass


def peeking_rate(looks, per_look, runs=2000, seed=0):
    rng = np.random.default_rng(seed)
    # TODO: simulate A/A tests (both groups standard normal, no difference).
    # Before every look, each group gets per_look NEW values. At each look compute
    # z = (mean_b - mean_a) / sqrt(2 / n) from ALL n values per group so far.
    # Return the fraction of runs in which ANY look has |z| > 1.96.
    pass


print("came back:", two_proportion_test(90, 200, 110, 200))
print("spending:", permutation_test(SPEND_OLD, SPEND_NEW))
print("needed per group for +5 points:", sample_size(0.5, 0.05))
print("false alarms with 10 looks:", peeking_rate(10, 100))
'''
OLD_S = [35, 42, 28, 51, 39, 44, 30, 47, 36, 40]
NEW_S = [45, 52, 38, 49, 60, 41, 55, 47, 58, 43]
M1_TESTS = """import math
_r = two_proportion_test(90, 200, 110, 200)
assert _r is not None, 'two_proportion_test returns nothing yet'
assert abs(_r[0] - 2) < 1e-9, 'z = 0.10 / 0.05: use the pooled rate 0.5 for the standard error'
assert abs(_r[1] - 0.0455002639) < 1e-8, 'two-sided: count both tails'
_n = two_proportion_test(110, 200, 90, 200)
assert abs(_n[0] + 2) < 1e-9 and abs(_n[1] - _r[1]) < 1e-12, 'swapping the groups flips the sign of z, not the p-value'
_u = two_proportion_test(10, 100, 60, 400)
_p = 70 / 500
assert abs(_u[0] - 0.05 / math.sqrt(_p * (1 - _p) * (1/100 + 1/400))) < 1e-9, 'pool the counts, not the two rates: the groups can have different sizes'"""
M2_TESTS = f"""_p = permutation_test([52, 48, 50], [58, 61, 55], B=20000, seed=1)
assert _p is not None, 'permutation_test returns nothing yet'
assert abs(_p - 0.1) < 0.01, 'exactly 2 of the 20 splits are as extreme (in either direction), so p is about 0.1'
_q = permutation_test([58, 61, 55], [52, 48, 50], B=20000, seed=1)
assert abs(_q - 0.1) < 0.01, 'two-sided: compare the absolute values'
assert permutation_test([1, 2, 3], [1, 2, 3], B=500) == 1, 'no observed difference: every split is at least as extreme'
_s = permutation_test({OLD_S}, {NEW_S}, B=20000, seed=4)
assert 0.005 < _s < 0.03, 'spending on the two recipes'
_w = permutation_test([1, 2, 3, 4], [5, 6], B=20000, seed=3)
assert abs(_w - 2 / 15) < 0.012, 'split the shuffled values into the ORIGINAL group sizes, not into halves'
_f = permutation_test([0] * 12, [100] * 30, B=2000, seed=2)
assert 0 < _f < 0.01, 'groups may have different sizes; and a p-value from shuffling is never exactly 0'"""
M3_TESTS = """_n = sample_size(0.5, 0.05)
assert _n is not None, 'sample_size returns nothing yet'
assert _n == 1570, 'about 1570 customers in EACH group; round up'
assert abs(sample_size(0.5, 0.025) / _n - 4) < 0.01, 'half the effect needs four times the customers'
assert sample_size(0.1, 0.05) < _n
_one = peeking_rate(1, 50, runs=8000, seed=1)
assert _one is not None, 'peeking_rate returns nothing yet'
assert abs(_one - 0.05) < 0.012, 'a single look gives 5% false alarms'
_ten = peeking_rate(10, 50, runs=4000, seed=1)
assert 0.15 < _ten < 0.24, 'ten looks should give about 19%. Use ALL the data so far at every look, not only the newest batch'"""
_ns = {}
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "10-hypothesis-testing-and-ab-tests.apply.py"), encoding="utf-8").read(), _ns)
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "pr-hypothesis-testing",
    "slug": "10-hypothesis-testing-and-ab-tests",
    "title": "Hypothesis Testing and A/B Tests",
    "glossary": [
        {"term": "null hypothesis", "definition": "$H_0$: the assumption that there's no effect, for example that both recipes are equally good. A test asks whether the data fits it."},
        {"term": "alternative hypothesis", "definition": "$H_1$: what you suspect instead, for example that the recipes differ."},
        {"term": "p-value", "definition": "The probability, **if the null hypothesis is true**, of a result at least as extreme as the one observed. It is not the probability that $H_0$ is true."},
        {"term": "significance level", "definition": "$\\alpha$, often 0.05: the false-alarm rate you accept. You reject $H_0$ if $p < \\alpha$. Choose it before you look at the data."},
        {"term": "type I error", "definition": "A false alarm: rejecting a true null hypothesis. Its probability is $\\alpha$."},
        {"term": "type II error", "definition": "A miss: not rejecting $H_0$ although there is an effect. Its probability is one minus the power."},
        {"term": "statistical power", "definition": "The probability that a test detects an effect of a given size. It grows with the sample size and with the size of the effect."},
        {"term": "permutation test", "definition": "A test that shuffles the group labels many times to see which differences arise by chance alone."},
        {"term": "A/B test", "definition": "An experiment in which users are assigned at random to version A or B, so that a difference in results can be attributed to the version."},
        {"term": "multiple comparisons", "definition": "Running many tests at once. The chance of at least one false alarm grows quickly, so the threshold must be adjusted."},
        {"term": "Bonferroni correction", "definition": "With $m$ tests, compare each p-value with $\\alpha/m$. Then the chance of any false alarm is at most $\\alpha$."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Is the New Recipe Better?",
                 "content": "Meena has a new masala. For a week, every customer gets one of the two recipes, decided by a coin toss. Then she counts who comes back.\n\n- **Old recipe:** 90 of 200 customers came back, 45%.\n- **New recipe:** 110 of 200 customers came back, 55%.\n\n*\"Ten points better!\"* says her nephew. *\"Switch!\"* But two groups of 200 people would never match exactly, even if they drank the same chai. Could a gap of ten points be plain luck?\n\nA **hypothesis test** answers this kind of question. It is simple to run and famously easy to misread, so we'll spend as much time on what it *doesn't* say."},
                {"id": "u-null", "type": "callout",
                 "data": {"variant": "definition", "label": "Play devil's advocate",
                          "body": "Start by assuming the boring explanation:\n\n- **[[null hypothesis]]** $H_0$: the recipe makes no difference; the gap is luck.\n- **[[alternative hypothesis]]** $H_1$: the recipes differ.\n\nThen ask: *in a world where $H_0$ is true, how often would we see a gap at least this large?* That probability is the **[[p-value]]**.\n\n- Small p-value: the data would be surprising under $H_0$. If $p < \\alpha$, you **reject** $H_0$ and call the result *statistically significant*.\n- Large p-value: luck explains the data well enough. You **don't reject** $H_0$.\n\nThe [[significance level]] $\\alpha$, usually $0.05$, must be chosen **before** you see the data."}},
                {"id": "u-perm", "type": "callout",
                 "data": {"variant": "key-idea", "label": "The permutation test: let luck speak",
                          "body": "How do you find out what luck alone can do? If the recipe makes no difference, then the labels \"old\" and \"new\" are arbitrary: each customer would have done the same with the other label. So **shuffle the labels**:\n\n1. Put all the results in one pile.\n2. Deal them at random into two groups of the original sizes.\n3. Compute the difference.\n4. Repeat thousands of times. The p-value is the share of shuffles with a difference at least as large as the real one.\n\nA **[[permutation test]]** needs no formula and no Gaussian, and it works for any statistic: means, medians, or the F1 scores of two models."}},
                {"id": "u-we-perm", "type": "worked-example", "title": "Six evenings, all shuffles by hand",
                 "data": [
                     {"label": "Data", "content": "Cups sold on 3 quiet evenings: 52, 48, 50. On 3 evenings with music: 58, 61, 55. The means are 50 and 58: a difference of 8."},
                     {"label": "All splits", "content": "There are $\\binom{6}{3} = 20$ ways to choose which three evenings get the label \"music\"."},
                     {"label": "Count", "content": "The three largest numbers are already in the music group. Only this split and its mirror image give a difference of 8 or more in size: 2 of 20."},
                     {"label": "p-value", "content": "$\\frac{2}{20} = 0.1$. Not significant at $0.05$, although *every* music evening beat *every* quiet one."}],
                 "meta": {"insight": "With 3 against 3, the p-value can't get below 0.1. A test that small could never convince anyone. Think about the sample size before the experiment."}},
                {"id": "u-ztest", "type": "callout",
                 "data": {"variant": "theorem", "label": "The shortcut for two proportions",
                          "body": "For large groups, the central limit theorem replaces the shuffling. Under $H_0$ both groups share one rate, so estimate it from everyone together, $\\hat{p}$, and divide the difference by its standard error:\n\n$$z = \\frac{\\hat{p}_B - \\hat{p}_A}{\\sqrt{\\hat{p}(1 - \\hat{p})\\left(\\frac{1}{n_A} + \\frac{1}{n_B}\\right)}}.$$\n\nUnder $H_0$, $z$ is approximately standard normal (A5.7). The two-sided p-value is $2\\,(1 - \\Phi(|z|))$, and it's below $0.05$ exactly when $|z| > 1.96$.",
                          "proof": "The two groups are independent, so the variances of the two averages add (A5.5): $\\frac{p(1 - p)}{n_A} + \\frac{p(1 - p)}{n_B}$. A difference of two approximately Gaussian averages is approximately Gaussian, with mean 0 under $H_0$."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: test the new recipe",
                 "data": {"steps": [
                     {"content": "Old recipe: 90 of 200. New recipe: 110 of 200. The observed difference is $0.55 - 0.45 = 0.10$."},
                     {"blank": True, "prompt": "Pooled rate: $\\frac{90 + 110}{400} = \\;?$", "format": "numeric", "answer": "0.5"},
                     {"blank": True, "prompt": "Standard error: $\\sqrt{0.5 \\times 0.5 \\times \\frac{2}{200}} = \\;?$", "format": "numeric", "answer": "0.05", "tolerance": 0.0005},
                     {"blank": True, "prompt": "$z = \\frac{0.10}{\\text{SE}} = \\;?$", "format": "numeric", "answer": "2", "tolerance": 0.01}],
                     "explanation": "$z = 2$ gives a p-value of about $0.046$: just below $0.05$. The exact permutation test gives $0.057$: just above. Nothing magical happens at $0.05$. Both say the same: some evidence, but not strong."}},
                {"id": "u-viz-p", "type": "visualizer", "title": "The p-value is the area in the tails",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -4, "max": 4, "label": "z, if there is no difference"},
                     "y": {"min": 0, "max": 0.45, "label": "density"},
                     "params": [{"name": "a", "min": 0, "max": 4, "step": 0.05, "value": 2, "label": "observed z"}],
                     "functions": [{"expr": "exp(-x^2/2)/sqrt(2*pi)", "label": "what luck produces", "color": PURPLE}],
                     "points": [{"x": "a", "y": "exp(-a^2/2)/sqrt(2*pi)", "label": "observed", "color": ORANGE}],
                     "shadeBetween": {"f": 0, "from": "a", "to": 4},
                     "instructions": "The shaded tail is **half** of the two-sided p-value; an equally large tail on the left counts too. At $z = 2$ each tail holds about 2.3%, which makes 4.6%. Move $z$ to 1: the area is large, and luck explains such a result easily. Move it to 3: almost nothing is left."}}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "The test gives $p = 0.046$. Which statement is correct?",
                 "data": {"options": ["There's a 4.6% chance that the recipes are equally good", "There's a 95.4% chance that the new recipe is better", "If the recipes were equally good, a gap this large would appear in about 4.6% of such experiments", "The new recipe is 4.6% better"],
                          "answer": "If the recipes were equally good, a gap this large would appear in about 4.6% of such experiments.",
                          "explanation": "A p-value is $P(\\text{data this extreme} \\mid H_0)$. Reading it as $P(H_0 \\mid \\text{data})$ swaps a conditional, the same mistake as in A5.2."}},
                {"id": "u-pitfall-p", "type": "pitfall",
                 "meta": {"misconception": "Significant ($p < 0.05$) means that there's a 95% chance that the effect is real.",
                          "correction": "That depends on how often your ideas work at all: the **base rate**. Test 1,000 ideas of which 100 really work, with a power of 80%. You get 80 true discoveries, and also $0.05 \\times 900 = 45$ false alarms. So $45/125 = 36\\%$ of your \"significant\" results are wrong. It's the screening test of A5.2 again."}},
                {"id": "u-errors", "type": "comparison", "title": "Two ways to be wrong",
                 "data": {"headers": ["What you decide", "No real difference", "A real difference"],
                          "items": [["Reject $H_0$ (\"significant\")", "**Type I error**: false alarm, probability $\\alpha$", "Correct: probability = **power**"],
                                    ["Don't reject $H_0$", "Correct: probability $1 - \\alpha$", "**Type II error**: a miss, probability 1 − power"]]}},
                {"id": "u-counter", "type": "counterexample", "title": "No evidence of a difference isn't evidence of no difference",
                 "meta": {"misconception": "$p = 0.3$, so the two versions are equally good.",
                          "correction": "A large p-value only says that luck *could* explain the data. Perhaps there's no effect; perhaps the test was too small to see it. With 200 customers per recipe, a real gap of ten points would be missed about **half** of the time. Report a confidence interval: it shows which effects are still possible."}},
                {"id": "u-power", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Power: how many customers do you need?",
                          "body": "The **[[statistical power]]** is the chance that your test finds an effect that is really there. The usual goal is 80%. To detect a difference $\\delta$ around a base rate $p$ (with $\\alpha = 0.05$), you need about\n\n$$n \\approx \\frac{16\\,p(1 - p)}{\\delta^2} \\quad\\text{customers in \\textbf{each} group.}$$\n\nFor $p = 0.5$:\n\n- $\\delta = 10$ points: $\\frac{16 \\times 0.25}{0.01} = 400$ per group. (Meena had 200.)\n- $\\delta = 5$ points: 1,600 per group.\n\nHalf the effect needs **four times** the customers. Decide on the smallest effect that would matter to you, compute $n$, and only then start."}},
                {"id": "u-viz-power", "type": "visualizer", "title": "Power is the part of the curve beyond the threshold",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -4, "max": 10, "label": "z"},
                     "y": {"min": 0, "max": 0.45, "label": "density"},
                     "params": [{"name": "n", "min": 50, "max": 1000, "step": 50, "value": 200, "label": "customers per group"},
                                {"name": "g", "min": 1, "max": 15, "step": 1, "value": 10, "label": "true difference (points)"}],
                     "functions": [{"expr": "exp(-(x - g/100*sqrt(n/2)/0.5)^2/2)/sqrt(2*pi)", "label": "if the difference is real", "color": PURPLE},
                                   {"expr": "exp(-x^2/2)/sqrt(2*pi)", "label": "if there is no difference", "color": GREY, "dashed": True}],
                     "points": [{"x": 1.96, "y": 0, "label": "threshold 1.96", "color": ORANGE}],
                     "shadeBetween": {"f": 0, "from": 1.96, "to": 10},
                     "instructions": "Shaded: the results that lead to \"significant\" when the difference is real. That's the power. For Meena's test it is only about half. Raise the customers to 400: about 80%. Then set the true difference to 3 points, and even 1,000 customers per group are not enough."}}},
                {"id": "u-many", "type": "callout",
                 "data": {"variant": "theorem", "label": "Test often enough and something will be significant",
                          "body": "Meena tests 20 spice mixes, and none of them has any effect. Each test has a 5% chance of a false alarm. The chance of **at least one** is\n\n$$1 - 0.95^{20} \\approx 0.64.$$\n\nThis is the problem of **[[multiple comparisons]]**. The simplest cure is the **[[Bonferroni correction]]**: with $m$ tests, demand $p < \\alpha/m$. For 20 tests that's $0.0025$.\n\nThe same trap appears when you test many metrics, many user groups or many models, even if you only *report* the one that worked.",
                          "proof": "The probability that at least one of several events happens is at most the sum of their probabilities. With the threshold $\\alpha/m$, the $m$ false-alarm probabilities add up to at most $m \\cdot \\frac{\\alpha}{m} = \\alpha$, whether the tests are independent or not."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "20 useless mixes are tested at $\\alpha = 0.05$. How many false alarms do you expect on average?",
                          "format": "numeric", "answer": "1",
                          "explanation": "$20 \\times 0.05 = 1$, by linearity of expectation (A5.5)."}},
                {"id": "u-ab", "type": "callout",
                 "data": {"variant": "key-idea", "label": "A/B tests: why the coin toss matters",
                          "body": "An **[[A/B test]]** is a hypothesis test on top of a **randomised experiment**. The coin toss does the heavy lifting: it spreads regulars, tourists and hungry students evenly over both groups, on average. So the only systematic difference is the recipe, and a real gap must be **caused** by it. That's what correlations in A5.6 could never give you.\n\nA sound A/B test:\n\n1. Choose **one** main metric and the smallest effect worth having.\n2. Compute the sample size.\n3. Assign users at random, and keep each user in the same group.\n4. Wait until the planned size is reached.\n5. Report the effect **with its confidence interval**, not only the p-value."}},
                {"id": "u-pitfall-peek", "type": "pitfall",
                 "meta": {"misconception": "I check the p-value every day and stop as soon as it's below 0.05. That saves time.",
                          "correction": "Every look is another chance for a false alarm. With ten looks, about 19% of experiments *without any effect* get called significant at some point, not 5%. Fix the sample size in advance, or use a method designed for repeated looks (*sequential testing*)."}},
                {"id": "u-table", "type": "comparison", "title": "Which test?",
                 "data": {"headers": ["You compare…", "Common choice", "Note"],
                          "items": [["two rates (clicks, returns)", "z-test for two proportions", "needs about 10 successes and 10 failures per group"],
                                    ["two means", "Welch's t-test", "doesn't assume equal variances"],
                                    ["the same users or examples twice", "paired test on the differences", "often far more sensitive"],
                                    ["any other statistic, or small samples", "permutation test", "shuffle whole users if rows belong together"]]}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Intervals as tests, false discoveries, and garden paths",
                 "content": "**Tests and intervals are two sides of one coin.** A 95% confidence interval contains exactly those values that a test at the 5% level would *not* reject. For the recipes, the interval for the difference is about 0.2 to 19.8 points. It barely excludes 0, and it also shows how little we know about the size of the effect.\n\n**False discovery rate.** Bonferroni is strict. If you screen thousands of genes or features, you may accept that a small *share* of the discoveries is false. The **Benjamini–Hochberg** method does this: sort the $m$ p-values, find the largest $k$ with $p_{(k)} \\le \\frac{k}{m}\\,q$, and accept the first $k$.\n\n**The garden of forking paths.** You don't need to run 20 tests to have the problem. Deciding *after* seeing the data which outliers to drop, or which subgroup to look at, has the same effect. That's why serious studies write down their plan first (*pre-registration*).",
                 "data": {"level": "optional"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**Offline gains don't always survive online.** A model with a better test score may not please users more. The A/B test is the final exam for most changes to search, feeds and recommendations.\n\n**Leaderboards are multiple comparisons.** Try 50 configurations on the same validation set, and the best one is partly lucky. Its score drops on fresh data. Keep a final test set that you use once (B1.2).\n\n**Comparing two classifiers.** Both see the same test examples, so use a paired test: McNemar's test looks only at the examples on which the models disagree. A permutation test that randomly swaps the two models' answers works for any metric.\n\n**Significant isn't the same as important.** With 100 million users per group, a gain of 0.02 points can be highly significant and still not pay for the extra servers. Always look at the size of the effect.\n\n**Drift alarms** compare today's data with the training data using such tests. With hundreds of features checked every day, you must correct for multiple comparisons, or the alarm never stops ringing."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "Assume there is no effect ($H_0$) and ask how surprising the data would be. That's the p-value.",
                     "A p-value is $P(\\text{data this extreme} \\mid H_0)$, not $P(H_0 \\mid \\text{data})$.",
                     "Permutation test: shuffle the labels to see what luck can do. It works for any statistic.",
                     "Type I error: false alarm ($\\alpha$). Type II error: a miss (1 − power).",
                     "Plan the sample size: about $16\\,p(1 - p)/\\delta^2$ per group for 80% power.",
                     "Many tests or repeated looks inflate false alarms. Correct for them or plan ahead.",
                     "Randomisation is what allows a causal conclusion. Report the effect size with an interval."],
                     "formulas": ["p = P(\\text{as extreme} \\mid H_0)",
                                  "z = \\frac{\\hat{p}_B - \\hat{p}_A}{\\text{SE}}",
                                  "n \\approx \\frac{16\\,p(1 - p)}{\\delta^2}",
                                  "1 - (1 - \\alpha)^m"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "An exact permutation test",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 1, "variable": "observed", "answer": "8.0"},
                                      {"atStep": 4, "variable": "p_value", "answer": "0.1"}]}},
                {"id": "r-code-perm", "type": "runnable-code", "title": "Shuffle the labels 20,000 times",
                 "data": {"code": CODE_PERM, "editable": True, "packages": [], "expectedOutput": OUT_PERM}},
                {"id": "r-code-peek", "type": "runnable-code", "title": "What peeking does to false alarms",
                 "data": {"code": CODE_PEEK, "editable": True, "packages": [], "expectedOutput": OUT_PEEK}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["We test 20 spice mixes at $\\alpha = 0.05$. Suppose that none of them has any effect.",
                                    "Each single test gives a false alarm with probability $0.05$.",
                                    "So the probability of at least one false alarm is also $0.05$.",
                                    "Mix 13 came out with $p = 0.03$. We can trust it."],
                          "errorLine": 2,
                          "explanation": "With 20 independent tests it's $1 - 0.95^{20} \\approx 0.64$. One result with $p = 0.03$ is what you'd expect from luck. Bonferroni would ask for $p < 0.0025$, or test mix 13 again on new customers."}},
                {"id": "r-matching", "type": "matching", "title": "Match the mistake to its name",
                 "data": {"left": ["\"Significant\", but there's no effect", "A real effect was missed", "Stopping as soon as $p < 0.05$", "Testing 50 metrics and reporting the best", "Reading $p$ as the probability of $H_0$"],
                          "right": ["Type I error", "Type II error", "Peeking", "Multiple comparisons", "Swapped conditional"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "The first two can happen in a perfect study. The last three are avoidable."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "p-value", "back": "The probability of data at least this extreme, *if* $H_0$ is true."},
                     {"front": "Type I error", "back": "False alarm: rejecting a true $H_0$."},
                     {"front": "Power", "back": "The probability of detecting a real effect of a given size."},
                     {"front": "Sample size per group (80% power)", "back": "About $16\\,p(1 - p)/\\delta^2$."},
                     {"front": "Bonferroni", "back": "Compare each p-value with $\\alpha/m$."},
                     {"front": "Why randomise?", "back": "It balances everything else on average, so a difference has one cause."},
                     {"front": "Does $p = 0.4$ prove that there's no effect?", "back": "No. The test may be too small. Look at the confidence interval."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "The nephew says: \"p is 0.046, so the new recipe is better with 95% certainty. Let's throw the old one away!\" In 2–4 sentences, what do you tell him?",
                          "minChars": 80,
                          "modelAnswer": "The p-value says that if both recipes were equally good, a gap of ten points or more would appear in about 4.6% of such tests. It doesn't say how likely it is that the new recipe is better; that also depends on how often new recipes work. The interval for the improvement goes from almost 0 to about 20 points, so we don't know the size of the effect. It's a promising result, and we should repeat the test with at least 400 customers per recipe.",
                          "rubric": ["Correct meaning: assuming there's no difference", "It is not the probability that the recipe is better", "Mentions the uncertain effect size or the need for more data"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "A shop's click rate is 10%. You want to detect a rise to 11% with 80% power. About how many visitors do you need per group?",
                 "solution": "$n \\approx \\frac{16 \\times 0.1 \\times 0.9}{0.01^2} = 14400$ per group. Small improvements of small rates need a lot of traffic."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "New recipe on weekends, old recipe on weekdays: 60% against 45% come back, $p = 0.001$. Why does this not show that the new recipe is better?",
                 "solution": "The groups weren't randomised. Weekend customers may simply be more loyal. The tiny p-value rules out *luck*, but not a confounder (A5.6)."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "Your test shows no overall effect, but among left-handed customers under 25 there's a gain with $p = 0.02$. What do you do?",
                 "solution": "Be suspicious: after slicing the data into many groups, some group will look good by chance. Treat it as an idea, and test it in a new experiment with that hypothesis fixed in advance."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "The observed difference is $0.06$ and its standard error is $0.03$. What is $z$?",
                     "answer": "2", "tolerance": 0.001, "hint": "Difference divided by standard error."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "In 1,000 shuffles, 29 differences were at least as extreme as the real one. What is the p-value $\\frac{29 + 1}{1000 + 1}$? (2 decimals)",
                     "answer": "0.03", "tolerance": 0.001, "hint": "The +1 counts the real data as one of the possible splits, so p is never 0."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "You run 10 tests and want at most a 5% chance of any false alarm. Which threshold does Bonferroni give for each test?",
                     "answer": "0.005", "tolerance": 0.00001, "hint": "$\\alpha/m$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "Base rate $p = 0.5$, smallest interesting effect $\\delta = 0.04$. How many customers per group by the rule $16\\,p(1 - p)/\\delta^2$?",
                     "answer": "2500", "tolerance": 1, "hint": "$4/0.0016$."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "You test 1,000 ideas at $\\alpha = 0.05$, and 900 of them have no effect. How many false alarms do you expect?",
                     "answer": "45", "hint": "Only ideas *without* an effect can give a false alarm."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "For small groups you can try **every** split. Write `exact_p(a, b)`: the share of all splits whose difference of means is at least as large in absolute value as the observed one. `combinations(range(N), k)` gives every choice of positions for the second group.",
                     "initialCode": "from itertools import combinations\n\ndef exact_p(a, b):\n    pool = a + b\n    observed = abs(sum(b) / len(b) - sum(a) / len(a))\n    # TODO: for every choice of len(b) positions, compute the difference of the means\n    # and count those with abs(diff) >= observed - 1e-9\n    pass\n\nprint(exact_p([52, 48, 50], [58, 61, 55]))",
                     "solution": "from itertools import combinations\n\ndef exact_p(a, b):\n    pool = a + b\n    observed = abs(sum(b) / len(b) - sum(a) / len(a))\n    extreme = splits = 0\n    for chosen in combinations(range(len(pool)), len(b)):\n        in_b = sum(pool[i] for i in chosen)\n        diff = in_b / len(b) - (sum(pool) - in_b) / len(a)\n        extreme += abs(diff) >= observed - 1e-9\n        splits += 1\n    return extreme / splits\n\nprint(exact_p([52, 48, 50], [58, 61, 55]))",
                     "expected": "0.1",
                     "tests": "assert abs(exact_p([52, 48, 50], [58, 61, 55]) - 0.1) < 1e-12, 'count both directions: use abs(diff)'\nassert exact_p([1, 2], [1, 2]) == 1, 'observed difference 0: every split counts'\nassert abs(exact_p([1, 2, 3, 4], [5, 6]) - 2 / 15) < 1e-12, 'the groups can have different sizes'",
                     "hints": ["The sum of the first group is `sum(pool) - in_b`.", "Keep two counters: all splits, and the extreme ones."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `bonferroni(p_values, alpha)`, which returns the **positions** of the results that stay significant after the correction.",
                     "initialCode": "def bonferroni(p_values, alpha=0.05):\n    # TODO: compare each p-value with alpha / number of tests\n    pass\n\nprint(bonferroni([0.03, 0.001, 0.2, 0.012, 0.04]))",
                     "solution": "def bonferroni(p_values, alpha=0.05):\n    limit = alpha / len(p_values)\n    return [i for i, p in enumerate(p_values) if p < limit]\n\nprint(bonferroni([0.03, 0.001, 0.2, 0.012, 0.04]))",
                     "expected": "[1]",
                     "tests": "assert bonferroni([0.03, 0.001, 0.2, 0.012, 0.04]) == [1], 'the limit is 0.05 / 5 = 0.01'\nassert bonferroni([0.03]) == [0], 'with a single test nothing changes'\nassert bonferroni([0.004, 0.5, 0.004], alpha=0.03) == [0, 2]\nassert bonferroni([0.02] * 20) == []",
                     "hints": ["`len(p_values)` is the number of tests.", "`enumerate` gives the positions."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "What does $p = 0.01$ mean?",
                     "options": ["The null hypothesis is true with probability 1%", "The effect is large", "The result will be repeated in 99% of new experiments", "If there were no effect, data at least this extreme would occur about 1% of the time"], "correctAnswer": 3,
                     "explanation": "A p-value assumes $H_0$ and describes the data. It says nothing directly about the size or the repeatability of the effect."},
                    {"id": "pcon-2", "question": "What raises the power of a test **without** raising the false-alarm rate?",
                     "options": ["Using $\\alpha = 0.1$ instead of $0.05$", "Collecting more data", "Checking the results every day", "Testing more metrics"], "correctAnswer": 1,
                     "explanation": "The other three all increase false alarms."},
                    {"id": "pcon-3", "question": "Why are users assigned to the versions at random?",
                     "options": ["So that the groups are alike on average, and a difference must come from the version", "So that both groups have exactly the same size", "Because the CLT requires it", "To make the p-value smaller"], "correctAnswer": 0,
                     "explanation": "Randomisation breaks the link between the version and any hidden cause."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? Select all.",
             "options": ["The p-value is computed under the assumption that $H_0$ is true", "$p > 0.05$ proves that there's no effect", "More data increases the power", "A significant result is always important in practice", "A permutation test shuffles the group labels"],
             "correctAnswer": [0, 2, 4],
             "explanation": "Not rejecting isn't proving, and with enough data even a tiny, useless effect becomes significant."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "You run 200 tests at $\\alpha = 0.05$, and none of the tested changes has an effect. How many significant results do you expect?",
             "correctAnswer": "10",
             "explanation": "$200 \\times 0.05 = 10$, all of them false alarms."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "$p = 0.03$ means that the null hypothesis is true with probability 3%.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: it is $P(\\text{data this extreme} \\mid H_0)$. To get $P(H_0 \\mid \\text{data})$ you'd need a prior and Bayes' theorem."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "Version A converts 20%, version B 25%. The standard error of the difference is $0.02$. What is $z$?",
             "correctAnswer": "2.5", "tolerance": 0.001,
             "explanation": "$0.05/0.02 = 2.5$, which is beyond $1.96$: significant at the 5% level."},
            {"id": "q5", "type": "mcq", "dimension": "Practical",
             "question": "A team planned 10,000 users per group, but stops after 3,000 because $p$ has just dropped to $0.04$. What's the problem?",
             "options": ["Nothing: significant is significant", "3,000 users are too few for the CLT", "Stopping at the first good moment raises the false-alarm rate far above 5%", "They should have used $\\alpha = 0.1$"], "correctAnswer": 2,
             "explanation": "p-values wander. Look often enough, and they dip below 0.05 even without any effect."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "Of 100 tested ideas, 10 really work. The power is 80% and $\\alpha = 0.05$. What fraction of the significant results are false alarms? (2 decimals)",
             "correctAnswer": "0.36", "tolerance": 0.005,
             "explanation": "True discoveries: 8. False alarms: $0.05 \\times 90 = 4.5$. Fraction: $4.5/12.5 = 0.36$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This permutation test always returns 1.0, even for very different groups. What's wrong?",
             "code": "for _ in range(B):\n    a2 = rng.permutation(a)\n    b2 = rng.permutation(b)\n    count += abs(b2.mean() - a2.mean()) >= observed",
             "options": ["`B` is too small", "It shuffles within each group, so the means never change; pool both groups, shuffle, then split", "`>=` should be `>`", "It should use medians"], "correctAnswer": 1,
             "explanation": "Reordering the values inside a group doesn't change its mean. The *labels* have to be mixed."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "With 100 million users per group, a new button raises the click rate from 50.00% to 50.02%, with $p = 0.005$. It doubles the loading time on old phones. What is the best reading?",
             "options": ["Ship it: the result is highly significant", "The p-value must be wrong, because the effect is tiny", "Run the test longer to make the effect bigger", "The effect is probably real but very small; decide whether 0.02 points are worth the cost"], "correctAnswer": 3,
             "explanation": "Significance says \"probably not luck\". Whether the effect *matters* is a separate question about its size, benefit and cost."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps of a sound A/B test.",
             "items": ["Assign users at random and collect the planned amount of data", "Choose the main metric and the smallest effect that matters", "Report the effect with its confidence interval and p-value", "Compute the sample size"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Decide, plan, run, analyse once."},
            {"id": "q10", "type": "interview", "dimension": "Arch",
             "question": "An interviewer asks: *\"Design an A/B test for a new recommendation model. What could go wrong?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Plan first: one main metric (plus a few guardrail metrics such as latency), the smallest effect that matters, and the sample size for 80% power",
                               "Randomise by user, keep each user in one group, run for full weeks, and don't stop early because of a good p-value",
                               "Pitfalls: many metrics or segments without correction, novelty effects, users influencing each other, and significant effects too small to matter; report intervals"],
             "explanation": "Plan, randomise, and know the traps."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Run Meena's A/B test, properly.** You have the counts of returning customers, and the amounts that customers spent. Test both, plan the next experiment, and find out what impatience costs.\n\n1. `two_proportion_test`: the z-test for the returning customers.\n2. `permutation_test`: no formula, no Gaussian assumption. Use it on the spending data.\n3. `sample_size`: how many customers would a proper test need? `peeking_rate`: simulate tests in which *nothing* is different, and measure how often a daily look at the p-value raises a false alarm.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "The z-test", "description": "Pooled standard error, z and a two-sided p-value.", "tests": M1_TESTS},
                {"id": "m2", "title": "The permutation test", "description": "Shuffle the labels and count.", "tests": M2_TESTS},
                {"id": "m3", "title": "Plan it, and don't peek", "description": "Sample size per group, and the price of repeated looks.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
assert math.isclose(16 * 0.1 * 0.9 / 0.01**2, 14400)      # r-p1
assert round(2 * (1 - Phi(0.0002 / math.sqrt(0.25 * 2 / 1e8))), 3) == 0.005   # q8
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], _q["id"]

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(chapter, f, indent=2, ensure_ascii=False)
    f.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
