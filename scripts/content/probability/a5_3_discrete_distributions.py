"""
Generates A5.3 "Discrete Distributions" (MML 6.2.1 and 6.6, written in our own words).

Run from the repo root:
    python3 scripts/content/probability/a5_3_discrete_distributions.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os
from fractions import Fraction as Fr

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "probability", "chapters", "03-discrete-distributions.json")


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def binom(k, n, p):
    return math.comb(n, k) * p**k * (1 - p) ** (n - k)


def pois(k, lam):
    return math.exp(-lam) * lam**k / math.factorial(k)


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
P = Fr(2, 5)
B5 = [binom(k, 5, P) for k in range(6)]
assert [float(x) for x in B5] == [0.07776, 0.2592, 0.3456, 0.2304, 0.0768, 0.01024] and sum(B5) == 1
assert float(sum(B5[:3])) == 0.68256 and float(1 - B5[0]) == 0.92224 and float(B5[4] + B5[5]) == 0.08704
assert math.comb(5, 2) == 10 and P**2 * (1 - P) ** 3 == Fr(3456, 100000)
assert float((1 - P) ** 2 * P) == 0.144 and float((1 - P) ** 3) == 0.216
assert round(pois(0, 3), 3) == 0.050 and round(pois(2, 3), 3) == 0.224 and round(1 - pois(0, 3), 2) == 0.95
assert round(sum(pois(k, 3) for k in range(3)), 3) == 0.423
assert [round(binom(2, n, 3 / n), 4) for n in (10, 100, 1000)] == [0.2335, 0.2252, 0.2242]
# categorical / multinomial: chai 0.5, coffee 0.3, lassi 0.2; counts (2, 1, 1)
assert math.factorial(4) // (2 * 1 * 1) == 12 and 12 * Fr(1, 4) * Fr(3, 10) * Fr(2, 10) == Fr(18, 100)
# joint table: X = cups of chai (1, 2), Y = samosas (0, 1, 2)
J = [[Fr(30, 100), Fr(15, 100), Fr(5, 100)], [Fr(10, 100), Fr(20, 100), Fr(20, 100)]]
assert [sum(r) for r in J] == [Fr(1, 2)] * 2 and [sum(c) for c in zip(*J)] == [Fr(40, 100), Fr(35, 100), Fr(25, 100)]
assert J[1][2] / sum(J[1]) == Fr(4, 10) and Fr(1, 2) * Fr(1, 4) == Fr(125, 1000) != J[1][2]
# practice and quiz
assert binom(2, 4, Fr(1, 2)) == Fr(375, 1000) and Fr(8, 10) ** 2 * Fr(2, 10) == Fr(128, 1000)
assert round(math.exp(-2), 3) == 0.135
assert Fr(8, 10) ** 3 == Fr(512, 1000) and 1 - Fr(9, 10) ** 3 == Fr(271, 1000)
assert round(binom(5, 10, 0.5), 3) == 0.246
# q7: P(X >= 3) for Binomial(5, 0.4)
assert float(1 - sum(B5[:3])) == 0.31744 and float(1 - sum(B5[:4])) == 0.08704

TRACE_CODE = """n, p = 3, 0.5
q = 1 - p
p0 = q ** n
p1 = 3 * p * q ** 2
p2 = 3 * p ** 2 * q
cdf2 = p0 + p1 + p2"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": dict(ns)})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[3]["vars"]["p1"] == 0.375 and TRACE[5]["vars"]["cdf2"] == 0.875
for step, note in zip(TRACE, [
        "Three customers; each buys a samosa with probability 0.5.",
        "The probability that a customer does not buy.",
        "Nobody buys: three failures in a row.",
        "One buyer: 3 possible positions, each with probability p · q².",
        "Two buyers: again 3 arrangements.",
        "The CDF at 2 adds the PMF for 0, 1 and 2. Only 'all three buy' (0.125) is missing."]):
    step["note"] = note

CODE_BINOM = """import math, random

def binomial_pmf(k, n, p):
    return math.comb(n, k) * p**k * (1 - p)**(n - k)

n, p, days = 5, 0.4, 20000
rng = random.Random(3)
counts = [0] * (n + 1)
for _ in range(days):
    buyers = sum(rng.random() < p for _ in range(n))    # n Bernoulli trials
    counts[buyers] += 1

cdf = 0
print('k   PMF     CDF     simulated')
for k in range(n + 1):
    pmf = binomial_pmf(k, n, p)
    cdf += pmf
    print(f'{k}   {pmf:.3f}   {cdf:.3f}   {counts[k] / days:.2f}')"""

CODE_LIMIT = """import math

lam, k = 3, 2
print('P(exactly 2 customers), 3 expected in 10 minutes')
for n in [10, 100, 1000, 100000]:        # cut the 10 minutes into n tiny slots
    p = lam / n                          # at most one customer per slot
    b = math.comb(n, k) * p**k * (1 - p)**(n - k)
    print(f'  Binomial(n={n:>6}, p={p:g}): {b:.4f}')
print(f'  Poisson(3)              : {math.exp(-lam) * lam**k / math.factorial(k):.4f}')"""

OUT_BINOM, OUT_LIMIT = run(CODE_BINOM), run(CODE_LIMIT)
assert "2   0.346   0.683" in OUT_BINOM and "Poisson(3)              : 0.2240" in OUT_LIMIT

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
SAMOSAS = [4, 3, 4, 5, 3, 4, 3, 4, 4, 3]
ARRIVALS = [1, 3, 0, 5, 2, 4, 3, 7, 2, 3]
APPLY_STARTER = f'''import math

# Samosas ordered at ten tables of 5 people (each person orders at most one)
SAMOSAS = {SAMOSAS}
# Customers arriving in ten different 10-minute slots
ARRIVALS = {ARRIVALS}


def binomial_pmf(k, n, p):
    # TODO: P(X = k) for n trials. Return 0.0 for an impossible k.
    pass


def poisson_pmf(k, lam):
    # TODO: P(X = k) for an average of lam. Return 0.0 for k < 0.
    # For large k, factorials overflow. Work with logs and take exp at the end:
    # log P = k*log(lam) - lam - log(k!)   and   math.lgamma(k + 1) is log(k!)
    pass


def log_likelihood(counts, pmf):
    # TODO: the sum of log(pmf(k)) over all counts. pmf is a function of k only.
    pass


def compare_models(counts, n):
    # TODO: match both models to the average m of the counts:
    # Binomial(n, m / n) and Poisson(m).
    # Return {{"binomial": ..., "poisson": ..., "better": "binomial" or "poisson"}}
    # with the two log-likelihoods and the name of the larger one.
    pass


def cups_needed(lam, risk=0.05):
    # TODO: the smallest c with P(X > c) <= risk, for X ~ Poisson(lam)
    pass


print(compare_models(SAMOSAS, 5))
print(compare_models(ARRIVALS, 10))
print(cups_needed(3))
'''
M1_TESTS = """import math
_b = binomial_pmf(2, 5, 0.4)
assert _b is not None, 'binomial_pmf returns nothing yet'
assert abs(_b - 0.3456) < 1e-12, 'did you include the number of arrangements, math.comb(n, k)?'
assert abs(sum(binomial_pmf(k, 8, 0.3) for k in range(9)) - 1) < 1e-12, 'a PMF must sum to 1'
assert binomial_pmf(6, 5, 0.4) == 0 and binomial_pmf(-1, 5, 0.4) == 0, 'impossible counts have probability 0'
_p = poisson_pmf(2, 3)
assert _p is not None, 'poisson_pmf returns nothing yet'
assert abs(_p - 4.5 * math.exp(-3)) < 1e-12
assert abs(poisson_pmf(0, 3) - math.exp(-3)) < 1e-12 and poisson_pmf(-1, 3) == 0
assert abs(sum(poisson_pmf(k, 150) for k in range(400)) - 1) < 1e-9, 'use logs, so that large k works'"""
M2_TESTS = f"""import math
_l = log_likelihood([0, 1, 1], lambda k: [0.5, 0.25][k])
assert _l is not None, 'log_likelihood returns nothing yet'
assert abs(_l - math.log(1/32)) < 1e-12, 'add the logs: log(0.5) + log(0.25) + log(0.25)'
_s = compare_models({SAMOSAS}, 5)
assert _s is not None, 'compare_models returns nothing yet'
assert _s['better'] == 'binomial', 'at most 5 samosas per table: the binomial fits better. The larger (less negative) log-likelihood wins'
_a = compare_models({ARRIVALS}, 10)
assert _a['better'] == 'poisson', 'the arrivals are spread out more than Binomial(10, 0.3) allows'
assert abs(_a['poisson'] - sum(k * math.log(3) - 3 - math.lgamma(k + 1) for k in {ARRIVALS})) < 1e-9, 'use the average of the counts (3) as lambda'
assert abs(_a['binomial'] - sum(math.log(math.comb(10, k) * 0.3**k * 0.7**(10 - k)) for k in {ARRIVALS})) < 1e-9, 'use p = average / n'"""
M3_TESTS = """_c = cups_needed(3)
assert _c is not None, 'cups_needed returns nothing yet'
assert _c == 6, 'P(X > 5) is about 0.084 and P(X > 6) is about 0.034, so 6 cups are enough and 5 are not'
assert cups_needed(3, risk=0.5) == 3
assert cups_needed(0.01) == 0, 'if customers are very rare, 0 cups can be enough'
assert cups_needed(3, risk=0.001) > cups_needed(3, risk=0.05), 'a smaller risk needs more cups'"""
F3 = [sum(pois(j, 3) for j in range(k + 1)) for k in range(8)]
assert round(1 - F3[5], 3) == 0.084 and round(1 - F3[6], 3) == 0.034 and F3[2] < 0.5 < F3[3]
_ns = {}
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "03-discrete-distributions.apply.py"), encoding="utf-8").read(), _ns)
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "pr-discrete",
    "slug": "03-discrete-distributions",
    "title": "Discrete Distributions",
    "glossary": [
        {"term": "discrete random variable", "definition": "A random variable whose possible values can be listed: 0, 1, 2, … or a finite set."},
        {"term": "probability mass function", "definition": "The PMF $p(x) = P(X = x)$: one probability for each possible value. All values are between 0 and 1 and they sum to 1."},
        {"term": "cumulative distribution function", "definition": "The CDF $F(x) = P(X \\le x)$: the total probability up to and including $x$. It never decreases, and goes from 0 to 1."},
        {"term": "i.i.d.", "definition": "Independent and identically distributed: the variables don't influence each other and all follow the same distribution."},
        {"term": "Bernoulli distribution", "definition": "One yes/no trial: $X = 1$ with probability $p$ and $X = 0$ with probability $1 - p$."},
        {"term": "binomial distribution", "definition": "The number of successes in $n$ independent trials with the same success probability $p$."},
        {"term": "binomial coefficient", "definition": "$\\binom{n}{k} = \\frac{n!}{k!\\,(n - k)!}$: the number of ways to choose which $k$ of the $n$ trials succeed."},
        {"term": "geometric distribution", "definition": "The number of independent trials up to and including the first success."},
        {"term": "Poisson distribution", "definition": "The number of events in a fixed interval when events happen independently at a constant average rate $\\lambda$."},
        {"term": "categorical distribution", "definition": "One trial with $K$ possible categories and probabilities $p_1, \\dots, p_K$ that sum to 1. A classifier's softmax output is one."},
        {"term": "multinomial distribution", "definition": "How many of $n$ independent categorical trials land in each category. With two categories it is the binomial."},
        {"term": "overdispersion", "definition": "When counts vary more than the chosen model (for example Poisson) allows, often because the rate itself changes."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "How Many Samosas?",
                 "content": "Every morning Meena has to decide how many samosas to fry. From her notebook she knows that about 40% of customers buy one. Five people have just sat down.\n\n*\"So, two samosas,\"* says her nephew. *\"40% of five is two.\"* Two is the most likely number, but is it a safe bet? What are the chances of needing three, or five?\n\nOne number isn't enough here. Meena needs the probability of **every** possible count. That list is called a **distribution**, and a few standard ones cover a surprising number of situations, from samosas to the next word a language model picks."},
                {"id": "u-pmf", "type": "callout",
                 "data": {"variant": "definition", "label": "PMF and CDF",
                          "body": "A **[[discrete random variable]]** $X$ has values you can list. Its **[[probability mass function]]** (PMF) gives each value a probability:\n\n$$p(x) = P(X = x), \\qquad p(x) \\ge 0, \\qquad \\sum_x p(x) = 1.$$\n\nIts **[[cumulative distribution function]]** (CDF) adds them up from the left:\n\n$$F(x) = P(X \\le x) = \\sum_{t \\le x} p(t).$$\n\nThe PMF answers \"exactly how many?\" and the CDF answers \"at most how many?\". You can go back too: for whole numbers, $p(k) = F(k) - F(k - 1)$."}},
                {"id": "u-bern", "type": "callout",
                 "data": {"variant": "definition", "label": "Bernoulli: one yes/no trial",
                          "body": "One customer either buys a samosa ($X = 1$) or doesn't ($X = 0$). With $P(X = 1) = p$, this is the **[[Bernoulli distribution]]**. Both cases fit in one formula:\n\n$$p(x) = p^x (1 - p)^{1 - x}, \\qquad x \\in \\{0, 1\\}.$$\n\nPut in $x = 1$ and you get $p$; put in $x = 0$ and you get $1 - p$. The compact form is worth remembering: its logarithm becomes the loss function of logistic regression (B2.5)."}},
                {"id": "u-binom", "type": "callout",
                 "data": {"variant": "theorem", "label": "Binomial: successes in n trials",
                          "body": "Repeat the trial $n$ times, independently and with the same $p$ (**[[i.i.d.]]** trials). The number of successes follows the **[[binomial distribution]]**:\n\n$$P(X = k) = \\binom{n}{k}\\, p^k (1 - p)^{n - k}, \\qquad k = 0, 1, \\dots, n.$$",
                          "proof": "Take one particular order with $k$ successes and $n - k$ failures. The trials are independent, so its probability is the product $p^k (1 - p)^{n - k}$. Every such order has the same probability, and the [[binomial coefficient]] $\\binom{n}{k}$ counts how many orders there are. They are disjoint, so their probabilities add."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "Five customers, each buying a samosa with probability $0.4$. The average is two. How likely is **exactly** two?",
                 "data": {"options": ["About 90%", "About 65%", "About 35%", "About 10%"],
                          "answer": "About 35%.",
                          "explanation": "Two is the most likely count, but the other counts together are more likely. The next example computes it."}},
                {"id": "u-we", "type": "worked-example", "title": "Exactly two samosas, and enough samosas",
                 "data": [
                     {"label": "One order", "content": "Say the first two buy and the last three don't: $0.4^2 \\times 0.6^3 = 0.16 \\times 0.216 = 0.03456$."},
                     {"label": "All orders", "content": "The two buyers can be any 2 of the 5 people: $\\binom{5}{2} = 10$ ways. So $P(X = 2) = 10 \\times 0.03456 = 0.3456$."},
                     {"label": "At most two", "content": "$F(2) = P(0) + P(1) + P(2) = 0.07776 + 0.2592 + 0.3456 \\approx 0.683$."},
                     {"label": "At least one", "content": "Use the complement: $1 - P(0) = 1 - 0.6^5 \\approx 0.922$. That's much faster than adding five terms."}],
                 "meta": {"insight": "If Meena fries only two samosas, she runs out about 32% of the time. The average alone would have hidden that."}},
                {"id": "u-viz-binom", "type": "visualizer", "title": "Binomial: PMF, CDF and samples",
                 "data": {"lens": "distribution-lab", "visualizerData": {
                     "distribution": "binomial", "params": {"n": 5, "p": 0.4}, "editable": ["n", "p"],
                     "sample": {"enabled": True, "maxN": 2000, "seed": 7}, "show": ["pdf", "cdf", "histogram", "mean"],
                     "instructions": "Compare the samples with the exact probabilities, then draw more samples and watch them get closer. Next raise $n$ to 40: the shape becomes a smooth hill. You'll see why in A5.8. (The standard deviation and variance boxes are explained in A5.5.)"}}},
                {"id": "u-pitfall-cdf", "type": "pitfall",
                 "meta": {"misconception": "$P(X \\ge 3) = 1 - F(3)$.",
                          "correction": "$F(3)$ already includes 3, so $1 - F(3)$ is $P(X > 3)$. For whole numbers, $P(X \\ge 3) = 1 - F(2)$. For the samosas that is $0.317$ instead of $0.087$: a big difference from a small slip."}},
                {"id": "u-geom", "type": "callout",
                 "data": {"variant": "definition", "label": "Geometric: waiting for the first success",
                          "body": "Now count something else: how many customers does it take until the first one buys a samosa? For the answer to be $k$, the first $k - 1$ must say no and then one says yes. This is the **[[geometric distribution]]**:\n\n$$P(X = k) = (1 - p)^{k - 1}\\, p, \\qquad k = 1, 2, 3, \\dots$$\n\nWith $p = 0.4$: $P(X = 3) = 0.6^2 \\times 0.4 = 0.144$. (Some books count only the failures before the success, so their values start at 0. Check which version a library uses.)"}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "Each customer buys a samosa with probability $0.4$. What is the probability that **none** of the first three buys one, so the wait is longer than 3?",
                          "format": "numeric", "answer": "0.216", "tolerance": 0.005,
                          "explanation": "Three failures in a row: $0.6^3 = 0.216$. In general, $P(X > k) = (1 - p)^k$ for the geometric distribution."}},
                {"id": "u-pois", "type": "callout",
                 "data": {"variant": "theorem", "label": "Poisson: events in an interval",
                          "body": "How many customers arrive in the next 10 minutes? There is no fixed number of trials now. If customers arrive independently at a constant average rate, with $\\lambda$ expected in the interval, the count follows the **[[Poisson distribution]]**:\n\n$$P(X = k) = \\frac{\\lambda^k e^{-\\lambda}}{k!}, \\qquad k = 0, 1, 2, \\dots$$\n\nIt is what the binomial turns into when $n$ is huge and $p = \\lambda / n$ is tiny.",
                          "proof": "Cut the interval into $n$ tiny slots, each with at most one arrival and probability $\\lambda/n$. Then $P(X = k) = \\binom{n}{k}\\left(\\frac{\\lambda}{n}\\right)^k \\left(1 - \\frac{\\lambda}{n}\\right)^{n - k}$. As $n \\to \\infty$ with $k$ fixed, $\\binom{n}{k}\\frac{1}{n^k} \\to \\frac{1}{k!}$ and $\\left(1 - \\frac{\\lambda}{n}\\right)^{n - k} \\to e^{-\\lambda}$. Multiply by $\\lambda^k$."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: a quiet ten minutes",
                 "data": {"steps": [
                     {"content": "On average $\\lambda = 3$ customers arrive in 10 minutes. Use $e^{-3} \\approx 0.0498$."},
                     {"blank": True, "prompt": "Nobody comes: $P(X = 0) = \\frac{3^0 e^{-3}}{0!} = \\;?$ (2 decimals)", "format": "numeric", "answer": "0.0498", "tolerance": 0.005},
                     {"blank": True, "prompt": "Exactly two: $P(X = 2) = \\frac{3^2 e^{-3}}{2!} = \\;?$ (2 decimals)", "format": "numeric", "answer": "0.224", "tolerance": 0.005},
                     {"blank": True, "prompt": "At least one customer: $P(X \\ge 1) = \\;?$ (2 decimals)", "format": "numeric", "answer": "0.9502", "tolerance": 0.005}],
                     "explanation": "$0! = 1$ and $3^0 = 1$, so $P(X = 0) = e^{-3} \\approx 0.05$. Then $4.5\\,e^{-3} \\approx 0.224$, and the complement gives $1 - 0.05 = 0.95$."}},
                {"id": "u-viz-pois", "type": "visualizer", "title": "Poisson: customers in ten minutes",
                 "data": {"lens": "distribution-lab", "visualizerData": {
                     "distribution": "poisson", "params": {"lambda": 3}, "editable": ["lambda"],
                     "sample": {"enabled": True, "maxN": 2000, "seed": 11}, "show": ["pdf", "histogram", "mean"],
                     "instructions": "Slide the rate from a quiet slot (below 1) to rush hour (12 or more). The peak moves right **and** the hill gets wider: with a Poisson, a higher average always means more variation."}}},
                {"id": "u-cat", "type": "callout",
                 "data": {"variant": "definition", "label": "Categorical and multinomial: more than two outcomes",
                          "body": "One customer picks chai ($0.5$), coffee ($0.3$) or lassi ($0.2$). One draw with $K$ options follows the **[[categorical distribution]]**. It is a Bernoulli with more than two sides.\n\nServe $n$ customers and count how many chose each drink, and you have the **[[multinomial distribution]]**:\n\n$$P(n_1, \\dots, n_K) = \\frac{n!}{n_1! \\cdots n_K!}\\; p_1^{n_1} \\cdots p_K^{n_K}.$$\n\nFor 4 customers with 2 chai, 1 coffee and 1 lassi: $\\frac{4!}{2!\\,1!\\,1!} \\times 0.5^2 \\times 0.3 \\times 0.2 = 12 \\times 0.015 = 0.18$."}},
                {"id": "u-table", "type": "comparison", "title": "Which distribution?",
                 "data": {"headers": ["Distribution", "It counts…", "Values", "Example"],
                          "items": [["Bernoulli($p$)", "success in one trial", "0 or 1", "does this customer buy a samosa?"],
                                    ["Binomial($n, p$)", "successes in a fixed number of trials", "0 to $n$", "buyers among 5 customers"],
                                    ["Geometric($p$)", "trials until the first success", "1, 2, 3, …", "customers until the first buyer"],
                                    ["Poisson($\\lambda$)", "events in an interval, no fixed maximum", "0, 1, 2, …", "arrivals in 10 minutes"],
                                    ["Categorical($p_1, \\dots, p_K$)", "which category, in one trial", "$K$ categories", "chai, coffee or lassi"],
                                    ["Multinomial", "how many trials land in each category", "counts that sum to $n$", "drinks ordered by 4 customers"]]}},
                {"id": "u-pitfall-binom", "type": "pitfall",
                 "meta": {"misconception": "Any count of successes out of $n$ is binomial.",
                          "correction": "The trials must be independent and share the same $p$. If the five people are one family that orders together, you'll see 0 or 5 samosas far more often than Binomial$(5, 0.4)$ says."}},
                {"id": "u-joint", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Two variables: joint and marginal PMFs",
                          "body": "The sum and product rules of A5.2 work for random variables too. Let $X$ be the cups of chai and $Y$ the samosas in one order. The **joint PMF** $p(x, y) = P(X = x, Y = y)$ is the table below.\n\n- **Marginal**: add along a row or column, $p(x) = \\sum_y p(x, y)$.\n- **Conditional**: $p(y \\mid x) = p(x, y) / p(x)$. Someone with two cups takes two samosas with probability $0.20 / 0.50 = 0.4$.\n- **Independent** means $p(x, y) = p(x)\\,p(y)$ in **every** cell. Here $0.5 \\times 0.25 = 0.125 \\ne 0.20$, so $X$ and $Y$ are dependent."}},
                {"id": "u-joint-table", "type": "comparison", "title": "Joint PMF of chai cups and samosas",
                 "data": {"headers": ["Cups of chai", "0 samosas", "1 samosa", "2 samosas", "Marginal of $X$"],
                          "items": [[f"$X = {x + 1}$"] + [f"{float(v):.2f}" for v in row] + [f"**{float(sum(row)):.2f}**"] for x, row in enumerate(J)]
                                   + [["Marginal of $Y$"] + [f"**{float(sum(c)):.2f}**" for c in zip(*J)] + ["**1.00**"]]}},
                {"id": "u-counter", "type": "counterexample", "title": "Same distribution, different variable",
                 "meta": {"misconception": "If $X$ and $Y$ have the same distribution, then $X = Y$.",
                          "correction": "Roll a die and let $X$ be the face on top and $Y = 7 - X$. Both are uniform on 1 to 6, yet they are **never** equal. A distribution says how often each value appears, not what happens in one particular roll."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "No memory, and why logs are used",
                 "content": "**The geometric distribution has no memory.** Suppose five customers in a row said no. The probability of waiting for more than one further customer is the same as at the start: $P(X > 6 \\mid X > 5) = \\frac{(1 - p)^6}{(1 - p)^5} = 1 - p = P(X > 1)$. Past failures don't make a success \"due\".\n\n**Rates scale.** If arrivals are Poisson with 3 per 10 minutes, then half an hour is Poisson with $\\lambda = 9$. Adding independent Poisson counts gives another Poisson, and the rates add.\n\n**Work with logs.** $200!$ doesn't fit in a floating-point number, although $P(X = 200)$ may be perfectly ordinary. So code computes $\\log P = k\\log\\lambda - \\lambda - \\log k!$ and takes the exponential at the end. `math.lgamma(k + 1)` returns $\\log k!$ directly.",
                 "data": {"level": "optional"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**Every classifier outputs a distribution.** A yes/no classifier predicts the $p$ of a Bernoulli. A classifier with $K$ classes uses softmax to predict a categorical distribution. The usual training loss, $-\\log p(\\text{correct class})$, is the negative log of that PMF at the true label.\n\n**Language models sample from a categorical.** At each step the model gives a probability to every token in its vocabulary, and one is drawn. Temperature makes that distribution sharper or flatter.\n\n**Dropout is Bernoulli noise.** During training, each unit is switched off by an independent Bernoulli draw, so the number of active units in a layer is binomial.\n\n**Counts need a count model.** Clicks per hour or orders per day are often modelled as Poisson. If the real counts vary much more than that (**[[overdispersion]]**), the rate probably isn't constant."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "PMF: probability of each exact value; it sums to 1. CDF: probability of at most $x$.",
                     "Binomial: successes in a fixed number of i.i.d. trials. The coefficient counts the possible orders.",
                     "Geometric: trials until the first success. Poisson: events in an interval at a constant rate.",
                     "Poisson is the limit of the binomial for large $n$ and small $p$, with $\\lambda = np$.",
                     "Categorical and multinomial extend Bernoulli and binomial to more than two outcomes.",
                     "For whole numbers, $P(X \\ge k) = 1 - F(k - 1)$.",
                     "Joint PMF tables obey the same sum and product rules as events."],
                     "formulas": ["F(x) = \\sum_{t \\le x} p(t)",
                                  "\\binom{n}{k}\\, p^k (1 - p)^{n - k}",
                                  "(1 - p)^{k - 1}\\, p",
                                  "\\frac{\\lambda^k e^{-\\lambda}}{k!}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "A small binomial, term by term",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 3, "variable": "p1", "answer": "0.375"},
                                      {"atStep": 5, "variable": "cdf2", "answer": "0.875"}]}},
                {"id": "r-code-binom", "type": "runnable-code", "title": "PMF, CDF and a simulation side by side",
                 "data": {"code": CODE_BINOM, "editable": True, "packages": [], "expectedOutput": OUT_BINOM}},
                {"id": "r-code-limit", "type": "runnable-code", "title": "Watch the binomial become a Poisson",
                 "data": {"code": CODE_LIMIT, "editable": True, "packages": [], "expectedOutput": OUT_LIMIT}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["Five customers, each buys a samosa with probability $0.4$, independently.",
                                    "Two buyers contribute $0.4^2 = 0.16$.",
                                    "Three non-buyers contribute $0.6^3 = 0.216$.",
                                    "So $P(X = 2) = 0.16 \\times 0.216 \\approx 0.035$."],
                          "errorLine": 3,
                          "explanation": "That is the probability of **one** particular order, such as yes, yes, no, no, no. There are $\\binom{5}{2} = 10$ orders with two buyers, so $P(X = 2) \\approx 0.346$."}},
                {"id": "r-matching", "type": "matching", "title": "Match the situation to the distribution",
                 "data": {"left": ["Spam or not, for one email", "Spam emails among the next 20", "Emails until the first spam", "Emails arriving in one hour", "The next token a language model picks"],
                          "right": ["Bernoulli", "Binomial", "Geometric", "Poisson", "Categorical"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Ask: is the number of trials fixed, am I waiting for something, or am I counting events in an interval?"}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "PMF", "back": "$p(x) = P(X = x)$; non-negative and sums to 1."},
                     {"front": "CDF", "back": "$F(x) = P(X \\le x)$; never decreases."},
                     {"front": "Binomial PMF", "back": "$\\binom{n}{k} p^k (1 - p)^{n - k}$."},
                     {"front": "Geometric PMF", "back": "$(1 - p)^{k - 1} p$ for $k = 1, 2, \\dots$"},
                     {"front": "Poisson PMF", "back": "$\\lambda^k e^{-\\lambda} / k!$"},
                     {"front": "$P(X \\ge k)$ from the CDF (whole numbers)", "back": "$1 - F(k - 1)$."},
                     {"front": "What does i.i.d. mean?", "back": "Independent, and all with the same distribution."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain when you would use a binomial and when a Poisson distribution, and how they are connected.",
                          "minChars": 80,
                          "modelAnswer": "Use a binomial when there is a fixed number n of independent yes/no trials with the same success probability, such as buyers among 5 customers. Use a Poisson for the number of events in an interval with a constant average rate and no fixed maximum, such as arrivals in 10 minutes. If you cut the interval into very many tiny slots, each slot is a trial with a tiny success probability, and the binomial becomes a Poisson with lambda = np.",
                          "rubric": ["Binomial: fixed number of independent trials, same p", "Poisson: events in an interval at a constant average rate", "Poisson is the limit for large n and small p, with lambda = np"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Five customers, samosa probability $0.4$. Meena has only 3 samosas left. What is the probability that she runs out?",
                 "solution": "She runs out if 4 or 5 want one: $P(4) + P(5) = 5 \\times 0.4^4 \\times 0.6 + 0.4^5 = 0.0768 + 0.01024 \\approx 0.087$."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "Customers arrive at an average of 3 per 10 minutes, at a constant rate. Which distribution describes the number of arrivals in half an hour?",
                 "solution": "Poisson with $\\lambda = 3 \\times 3 = 9$. The rate scales with the length of the interval."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "You draw 5 cards from a deck *without* putting them back and count the hearts. Is this binomial with $n = 5$ and $p = \\frac14$?",
                 "solution": "No. Each card you remove changes the deck, so the draws aren't independent. With replacement it would be binomial. When the population is very large compared with the sample, the binomial is still a good approximation."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "$X$ takes the values 0, 1, 2 with $p(0) = 0.2$ and $p(1) = 0.5$. What is $p(2)$?",
                     "answer": "0.3", "hint": "A PMF sums to 1."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "You toss a fair coin 4 times. What is the probability of exactly 2 heads? (A fraction, or 3 decimals.)",
                     "answer": "0.375", "tolerance": 0.005, "hint": "$\\binom{4}{2} = 6$ orders out of $2^4 = 16$."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "An ad is clicked with probability $0.2$ per view, independently. What is the probability that the first click comes on view 3?",
                     "answer": "0.128", "tolerance": 0.002, "hint": "Two views without a click, then one with: $0.8^2 \\times 0.2$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "A website has on average 2 errors per day (Poisson). What is the probability of a day without errors? (2 decimals)",
                     "answer": "0.1353", "tolerance": 0.006, "hint": "$P(X = 0) = e^{-\\lambda}$."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "In the lesson's joint table, $P(X = 1, Y = 0) = 0.30$ and $P(X = 1) = 0.50$. What is $P(Y = 0 \\mid X = 1)$?",
                     "answer": "0.6", "hint": "Joint divided by marginal."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "A PMF is given as a dictionary `{value: probability}`. Write `cdf(pmf, x)`, which returns $P(X \\le x)$ for **any** number `x`, even one that isn't a possible value.",
                     "initialCode": "def cdf(pmf, x):\n    # TODO: add the probabilities of all values <= x\n    pass\n\nprint(cdf({0: 0.25, 1: 0.5, 3: 0.25}, 2))",
                     "solution": "def cdf(pmf, x):\n    return sum(p for value, p in pmf.items() if value <= x)\n\nprint(cdf({0: 0.25, 1: 0.5, 3: 0.25}, 2))",
                     "expected": "0.75",
                     "tests": "_m = {0: 0.25, 1: 0.5, 3: 0.25}\nassert cdf(_m, 1) == 0.75, 'the CDF includes x itself: use <=, not <'\nassert cdf(_m, 2.9) == 0.75, 'x does not have to be a possible value'\nassert cdf(_m, -1) == 0 and cdf(_m, 100) == 1",
                     "hints": ["Loop over `pmf.items()`.", "Keep a probability only if its value is `<= x`."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `geometric_pmf(k, p)`: the probability that the first success comes on trial `k`. Return 0 if `k` is less than 1.",
                     "initialCode": "def geometric_pmf(k, p):\n    # TODO\n    pass\n\nprint(round(geometric_pmf(3, 0.4), 3))",
                     "solution": "def geometric_pmf(k, p):\n    if k < 1:\n        return 0\n    return (1 - p) ** (k - 1) * p\n\nprint(round(geometric_pmf(3, 0.4), 3))",
                     "expected": "0.144",
                     "tests": "assert abs(geometric_pmf(1, 0.4) - 0.4) < 1e-12, 'success on the first trial: no failures before it, so k - 1 failures'\nassert abs(geometric_pmf(3, 0.4) - 0.144) < 1e-12\nassert geometric_pmf(0, 0.4) == 0, 'the first success cannot come on trial 0'\nassert abs(sum(geometric_pmf(k, 0.3) for k in range(1, 200)) - 1) < 1e-12",
                     "hints": ["Before trial $k$ there are $k - 1$ failures.", "Handle `k < 1` first."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "What does the coefficient $\\binom{n}{k}$ in the binomial PMF count?",
                     "options": ["The probability of $k$ successes", "The number of different orders with exactly $k$ successes", "The number of trials", "The average number of successes"], "correctAnswer": 1,
                     "explanation": "Each order has probability $p^k(1 - p)^{n - k}$, and there are $\\binom{n}{k}$ of them."},
                    {"id": "pcon-2", "question": "You count the customers who enter between 9:00 and 9:10. Why is a Poisson more natural than a binomial?",
                     "options": ["Because customers are numbered", "Because the probability is above 0.5", "Because the binomial only works for 0 and 1", "Because there is no fixed number of trials, only an average rate"], "correctAnswer": 3,
                     "explanation": "A binomial needs a known $n$ with a yes or no for each trial."},
                    {"id": "pcon-3", "question": "A model's softmax output for one image is (cat 0.7, dog 0.2, bird 0.1). What kind of distribution is this?",
                     "options": ["Categorical", "Poisson", "Geometric", "Binomial"], "correctAnswer": 0,
                     "explanation": "One draw from three categories, with probabilities that sum to 1."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? Select all.",
             "options": ["The values of a PMF sum to 1", "A PMF value can be larger than 1", "A CDF never decreases", "A Binomial($n, p$) variable is never larger than $n$", "A Poisson variable is never larger than $\\lambda$"],
             "correctAnswer": [0, 2, 3],
             "explanation": "A PMF value is a probability, so it is at most 1. $\\lambda$ is the average of a Poisson variable, not its maximum; there is no maximum."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "Each of 3 requests fails independently with probability $0.2$. What is the probability that none fails? (2 or 3 decimals)",
             "correctAnswer": "0.512", "tolerance": 0.005,
             "explanation": "$0.8^3 = 0.512$. This is Binomial$(3, 0.2)$ at $k = 0$."},
            {"id": "q3", "type": "true-false", "dimension": "Intuition",
             "question": "If you toss a fair coin 10 times, exactly 5 heads is more likely than all the other results together.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: $P(X = 5) = 252/1024 \\approx 0.246$. It is the most likely single count, but three times out of four you get something else."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "$X$ takes whole-number values, with $F(3) = 0.6$ and $F(4) = 0.85$. What is $P(X = 4)$?",
             "correctAnswer": "0.25",
             "explanation": "$F(4) - F(3) = 0.25$."},
            {"id": "q5", "type": "mcq", "dimension": "Practical",
             "question": "You test phones from a production line until you find the first faulty one. Which distribution describes the number of phones tested?",
             "options": ["Binomial", "Poisson", "Geometric", "Categorical"], "correctAnswer": 2,
             "explanation": "You are waiting for the first success (here, a fault). The number of trials isn't fixed in advance."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "A server crashes on any given day with probability $0.1$, independently. What is the probability of **at least one** crash in 3 days? (2 or 3 decimals)",
             "correctAnswer": "0.271", "tolerance": 0.002,
             "explanation": "$1 - 0.9^3 = 0.271$. Adding $0.1$ three times gives $0.3$, which counts days with several crashes more than once."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "For $X \\sim$ Binomial$(5, 0.4)$ this code should print $P(X \\ge 3) \\approx 0.317$, but it prints about `0.087`. What's wrong?",
             "code": "def cdf(k):\n    return sum(binomial_pmf(j, 5, 0.4) for j in range(k + 1))\n\nprint(1 - cdf(3))",
             "options": ["It should be `1 - cdf(2)`: `cdf(3)` already contains the probability of 3", "`range(k + 1)` should be `range(k)`", "The CDF should multiply instead of add", "$p$ should be $0.6$"], "correctAnswer": 0,
             "explanation": "$1 - F(3) = P(X > 3)$. The `cdf` function itself is right: changing its range would break every other use of it."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "You model orders per hour as Poisson with $\\lambda = 10$. In the data, many hours have 0 to 2 orders and many have more than 20. What is the best reading?",
             "options": ["The Poisson model is right, and the data is just unlucky", "$\\lambda$ should be changed to 20", "Orders can't be counted with a distribution", "The counts are overdispersed: the rate probably changes, for example between quiet hours and rush hours, so one constant $\\lambda$ doesn't fit"], "correctAnswer": 3,
             "explanation": "A Poisson with $\\lambda = 10$ rarely goes below 3 or above 20. A common fix is a separate rate for each time of day, or a more flexible count model."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for modelling a count.",
             "items": ["Compare the model's probabilities with the data", "Choose the distribution whose assumptions fit", "Say exactly what is being counted", "Estimate its parameter, such as $p$ or $\\lambda$"],
             "correctAnswer": [2, 1, 3, 0],
             "explanation": "Define the variable, choose the family, fit it, then check it."},
            {"id": "q10", "type": "interview", "dimension": "Arch",
             "question": "An interviewer asks: *\"We want to model the number of support tickets per hour. Which distribution would you start with, and how would you know that it's wrong?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Start with a Poisson: a count in a fixed interval with no fixed maximum; estimate $\\lambda$ by the average count",
                               "It assumes independent arrivals and a constant rate; an outage or the time of day breaks both",
                               "Check it by comparing predicted and observed frequencies; much more spread than the model predicts means overdispersion, so use different rates or a more flexible model"],
             "explanation": "A choice, its assumptions, and a way to test them."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Plan Meena's stall with distributions.** She recorded two kinds of counts: samosas ordered at tables of five, and customers arriving in 10-minute slots. Which model fits which?\n\n1. `binomial_pmf` and `poisson_pmf`: write both from their formulas. Impossible counts get probability 0, and large counts must not crash.\n2. `log_likelihood` and `compare_models`: how probable is the data under each model? Multiplying many small probabilities gives numbers too tiny to store, so **add their logs**. The larger (less negative) total is the better fit. You'll see why this works in B1.4.\n3. `cups_needed`: how many cups should be ready so that the chance of running out is at most `risk`?",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Two PMFs", "description": "Binomial and Poisson probabilities that handle impossible and very large counts.", "tests": M1_TESTS},
                {"id": "m2", "title": "Which model fits?", "description": "Fit both models to the average and compare log-likelihoods.", "tests": M2_TESTS},
                {"id": "m3", "title": "Plan with the CDF", "description": "The smallest number of cups that keeps the risk of running out low.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
assert J[0][0] / sum(J[0]) == Fr(6, 10)                    # pm-5
assert sum(pois(k, 10) for k in range(3)) + 1 - sum(pois(k, 10) for k in range(21)) < 0.005   # q8: "rarely"
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], _q["id"]

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(chapter, f, indent=2, ensure_ascii=False)
    f.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
