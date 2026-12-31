"""
Generates B5.2 "Gaussian Mixtures and EM" (topics as in Géron Ch. 9 and MML Ch. 11, written in our own words).

Run from the repo root:
    python3 scripts/content/unsupervised/b5_2_gmm.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "unsupervised", "chapters", "02-gaussian-mixtures-em.json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


_ns = {}
_sol = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "02-gaussian-mixtures-em.apply.py"), encoding="utf-8").read()
exec(_sol, _ns)

# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
close = lambda a, b, tol=5e-4: abs(a - b) < tol
bell = lambda x, m, s: math.exp(-((x - m) ** 2) / (2 * s * s)) / (s * math.sqrt(2 * math.pi))
share = lambda x, w=0.5: w * bell(x, 5, 2) / (w * bell(x, 5, 2) + (1 - w) * bell(x, 15, 5))
assert close(bell(10, 5, 2), 0.0088) and close(bell(10, 15, 5), 0.0484) and close(share(10), 0.15, 0.005)
assert close(share(8), 0.68, 0.005) and close(share(10, 0.8), 0.42, 0.005)
# worked M-step: 2, 5, 10 with the responsibilities 1, 0.5, 0
_n = 1.5
assert (2 * 1 + 5 * 0.5) / _n == 3 and (1 * 1 + 0.5 * 4) / _n == 2 and _n / 3 == 0.5
assert (2 * 1 + 8 * 0.5) / 1.5 == 4 and 30 / 120 == 0.25 and close(0.03 / 0.04, 0.75) and close(0.02 / 0.1, 0.2)
assert close(0.6 * 0.1 / (0.6 * 0.1 + 0.4 * 0.1), 0.6) and 5 * 6 + 200 == 230 and 3 * 4 - 1 == 11
BIC = lambda p, n, ll: p * math.log(n) - 2 * ll
assert close(BIC(5, 100, -500), 1023.0, 0.05) and close(BIC(8, 100, -497), 1030.8, 0.05)

TRACE_CODE = """minutes = [2, 5, 10]
quick = [1.0, 0.5, 0.0]
size = sum(quick)
weight = size / 3
mean = sum(r * m for r, m in zip(quick, minutes)) / size
variance = sum(r * (m - mean) ** 2 for r, m in zip(quick, minutes)) / size
std = round(variance ** 0.5, 2)"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {x: (list(c) if isinstance(c, list) else c) for x, c in ns.items() if x != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[3]["vars"]["weight"] == 0.5 and TRACE[4]["vars"]["mean"] == 3 and TRACE[6]["vars"]["std"] == 1.41
for step, note in zip(TRACE, [
        "Three guests stayed for 2, 5 and 10 minutes.",
        "How much does each one belong to the quick group? The second one only half.",
        "Together, that's one and a half guests.",
        "So half of all guests are quick.",
        "The mean, where the second guest counts only half.",
        "The variance, with the same weights.",
        "The standard deviation: the new width of the bell."]):
    step["note"] = note

CODE_EM = """import math, random
random.seed(1)

# 200 quick guests (about 5 minutes) and 100 talkers (about 15). Nobody wrote down who was who!
minutes = [random.gauss(5, 2) for _ in range(200)] + [random.gauss(15, 5) for _ in range(100)]

def bell(x, m, s):
    return math.exp(-(x - m) ** 2 / (2 * s * s)) / (s * math.sqrt(2 * math.pi))

w, a, sa, b, sb = 0.5, 4, 6, 12, 6                     # a rough guess
print('step   share quick   quick: mean, std   talkers: mean, std   log-likelihood')
for step in range(61):
    top = [w * bell(x, a, sa) for x in minutes]
    low = [(1 - w) * bell(x, b, sb) for x in minutes]
    fit = sum(math.log(p + q) for p, q in zip(top, low))
    if step in (0, 1, 2, 5, 10, 20, 40, 60):
        print(f'{step:>4}   {w:>11.2f}   {a:>10.2f}, {sa:.2f}   {b:>13.2f}, {sb:.2f}   {fit:>14.2f}')
    r = [p / (p + q) for p, q in zip(top, low)]        # E: how much is each guest a quick one?
    n = sum(r)                                         # M: weighted share, means and widths
    w = n / 300
    a = sum(ri * x for ri, x in zip(r, minutes)) / n
    b = sum((1 - ri) * x for ri, x in zip(r, minutes)) / (300 - n)
    sa = math.sqrt(sum(ri * (x - a) ** 2 for ri, x in zip(r, minutes)) / n)
    sb = math.sqrt(sum((1 - ri) * (x - b) ** 2 for ri, x in zip(r, minutes)) / (300 - n))"""

CODE_HARD = """import math, random
random.seed(2)

quick = [random.gauss(5, 1) for _ in range(900)]       # many, and all very similar
talkers = [random.gauss(13, 5) for _ in range(300)]    # few, and very different
minutes = quick + talkers

a, b = min(minutes), max(minutes)                      # k-means
for _ in range(100):
    left = [x for x in minutes if abs(x - a) <= abs(x - b)]
    right = [x for x in minutes if abs(x - a) > abs(x - b)]
    a, b = sum(left) / len(left), sum(right) / len(right)

def bell(x, m, s):
    return math.exp(-(x - m) ** 2 / (2 * s * s)) / s

w, m1, s1, m2, s2 = 0.5, a, 2, b, 2                    # mixture, starting from the k-means result
for _ in range(300):
    r = [w * bell(x, m1, s1) / (w * bell(x, m1, s1) + (1 - w) * bell(x, m2, s2)) for x in minutes]
    n, N = sum(r), len(minutes)
    w, m1 = n / N, sum(p * x for p, x in zip(r, minutes)) / n
    m2 = sum((1 - p) * x for p, x in zip(r, minutes)) / (N - n)
    s1 = math.sqrt(sum(p * (x - m1) ** 2 for p, x in zip(r, minutes)) / n)
    s2 = math.sqrt(sum((1 - p) * (x - m2) ** 2 for p, x in zip(r, minutes)) / (N - n))

def right_share(is_quick):
    return (sum(map(is_quick, quick)) + sum(not is_quick(x) for x in talkers)) / len(minutes)

soft = lambda x: w * bell(x, m1, s1) > (1 - w) * bell(x, m2, s2)
print(f'k-means: centres {a:.1f} and {b:.1f}, border at {(a + b) / 2:.1f}      right: {right_share(lambda x: abs(x - a) <= abs(x - b)):.1%}')
border = min(x / 100 for x in range(500, 2000) if not soft(x / 100))
print(f'mixture: means   {m1:.1f} and {m2:.1f}, widths {s1:.1f} and {s2:.1f}, upper border at {border:.1f}   right: {right_share(soft):.1%}')"""

OUT_EM, OUT_HARD = run(CODE_EM), run(CODE_HARD)
print(OUT_EM, OUT_HARD, sep="\n")

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np


def log_parts(x, w, mu, sigma):
    # TODO: one row per value, one column per group: ln(w * bell curve), that is
    # ln(w) - z**2 / 2 - ln(sigma) - ln(2 pi) / 2   with z = (x - mu) / sigma
    pass


def e_step(x, w, mu, sigma):
    # TODO: the responsibilities: exp of log_parts, divided by the sum of each row.
    # Subtract the largest value of each row first, so that nothing is rounded to 0 / 0.
    pass


def log_likelihood(x, w, mu, sigma):
    # TODO: the sum over all values of ln(sum of the parts). Use the same trick with the largest value.
    pass


def m_step(x, R, floor=1e-2):
    # TODO: new (w, mu, sigma) from the responsibilities R. No sigma may be smaller than floor.
    pass


def em(x, k, max_steps=1000, tol=1e-6):
    # Start: equal weights, means at the quantiles (j + 0.5) / k, and the std of all the data as every sigma
    w, mu, sigma = np.full(k, 1 / k), np.quantile(x, (np.arange(k) + 0.5) / k), np.full(k, x.std())
    # TODO: history = [log-likelihood at the start]. Repeat: E-step, M-step, append the new log-likelihood.
    # Stop when it rises by less than tol. Return (w, mu, sigma, history).
    pass


def sample(n, w, mu, sigma, rng):
    # TODO: invent n new values: first choose a group with the probabilities w, then draw from its bell curve
    pass


def bic(x, k):
    # TODO: (number of free parameters) * ln(n) - 2 * log-likelihood of em(x, k).
    # Parameters: k means, k widths, and k - 1 weights.
    pass


def choose_k(x, ks):
    # TODO: return (the k with the smallest BIC, list of all BIC values)
    pass


rng = np.random.default_rng(0)
minutes = np.concatenate([rng.normal(5, 1.5, 250), rng.normal(15, 3, 150), rng.normal(32, 4, 60)])     # three kinds of guests
if log_parts(minutes, np.array([1.0]), np.array([5.0]), np.array([1.0])) is not None and em(minutes, 1) is not None:
    k, values = choose_k(minutes, [1, 2, 3, 4, 5])
    print("BIC for k = 1 to 5:", np.round(values, 1), "-> k =", k)
    w, mu, sigma, history = em(minutes, k)
    for j in range(k):
        print(f"group {j + 1}: {w[j]:.0%} of the guests, {mu[j]:.1f} minutes, plus or minus {sigma[j]:.1f}")
    for t in [4.0, 9.0, 24.0]:
        print(f"{t:>4} minutes: belongs to the groups with", np.round(e_step(np.array([t]), w, mu, sigma)[0], 2))
    print("five invented guests:", np.round(sample(5, w, mu, sigma, rng), 1))
'''
SETUP = """import numpy as np
_w, _m, _s = np.array([0.5, 0.5]), np.array([5.0, 15.0]), np.array([2.0, 5.0])
_bell = lambda x, m, s: np.exp(-(x - m) ** 2 / (2 * s * s)) / (s * np.sqrt(2 * np.pi))
"""
M1_TESTS = SETUP + """_x = np.array([5.0, 10.0, 8.0])
_l = log_parts(_x, np.array([0.8, 0.2]), _m, _s)
assert _l is not None, 'log_parts returns nothing yet'
assert np.allclose(np.exp(_l), np.column_stack([0.8 * _bell(_x, 5, 2), 0.2 * _bell(_x, 15, 5)])), 'rows: values, columns: groups. Do not forget the weight and ln(sigma)'
_r = e_step(_x, _w, _m, _s)
assert _r is not None, 'e_step returns nothing yet'
assert np.allclose(_r.sum(axis=1), 1) and abs(_r[1, 0] - _bell(10, 5, 2) / (_bell(10, 5, 2) + _bell(10, 15, 5))) < 1e-9, 'each row must add up to 1'
assert np.allclose(e_step(np.array([1e4]), _w, _m, _s), [[0, 1]]), 'a very distant value: subtract the largest log value first'
_f = log_likelihood(_x, _w, _m, _s)
assert _f is not None, 'log_likelihood returns nothing yet'
assert abs(_f - np.log(0.5 * _bell(_x, 5, 2) + 0.5 * _bell(_x, 15, 5)).sum()) < 1e-9, 'first add the parts of a value, then take the logarithm, then add up'
assert np.isfinite(log_likelihood(np.array([1e4]), _w, _m, _s))"""
M2_TESTS = SETUP + """_t = m_step(np.array([2.0, 5.0, 10.0]), np.array([[1, 0], [0.5, 0.5], [0, 1.0]]))
assert _t is not None, 'm_step returns nothing yet'
assert np.allclose(_t[0], [0.5, 0.5]) and np.allclose(_t[1], [3, 12.5 / 1.5]), 'shares and weighted means'
assert np.allclose(_t[2], [np.sqrt(2), np.sqrt((0.5 * (5 - 25 / 3) ** 2 + (10 - 25 / 3) ** 2) / 1.5)]), 'the root of the weighted variance around the NEW mean'
assert np.allclose(m_step(np.array([3.0, 3.0, 9.0]), np.array([[1, 0], [1, 0], [0, 1.0]]), 0.1)[2], [0.1, 0.1]), 'no width below floor'
_g = np.random.default_rng(0)
_x = np.concatenate([_g.normal(5, 1.5, 300), _g.normal(15, 3, 100)])
_o = em(_x, 2)
assert _o is not None, 'em returns nothing yet'
_h = np.array(_o[3])
assert len(_h) > 5 and (np.diff(_h) > -1e-6).all(), 'the log-likelihood must never fall'
assert abs(_h[0] - log_likelihood(_x, np.array([0.5, 0.5]), np.quantile(_x, [0.25, 0.75]), np.full(2, _x.std()))) < 1e-6, 'history begins with the log-likelihood of the start'
assert _h[-1] - _h[-2] < 1e-6 and abs(_h[-1] - log_likelihood(_x, *_o[:3])) < 1e-6, 'repeat until it hardly rises any more'
assert abs(_o[0][0] - 0.75) < 0.05 and abs(_o[1][0] - 5) < 0.4 and abs(_o[1][1] - 15) < 1.2 and abs(_o[2][1] - 3) < 0.8"""
M3_TESTS = SETUP + """_g = np.random.default_rng(1)
_v = sample(40000, np.array([0.8, 0.2]), np.array([0.0, 100.0]), np.array([1.0, 5.0]), _g)
assert _v is not None, 'sample returns nothing yet'
assert _v.shape == (40000,) and abs(np.mean(_v > 50) - 0.2) < 0.01, 'choose the group with the probabilities w'
assert abs(_v[_v < 50].std() - 1) < 0.05 and abs(_v[_v > 50].std() - 5) < 0.2 and abs(_v[_v > 50].mean() - 100) < 0.3
_x = np.concatenate([_g.normal(0, 1, 120), _g.normal(8, 1, 120)])
assert bic(_x, 2) is not None, 'bic returns nothing yet'
assert abs(bic(_x, 1) - (2 * np.log(240) - 2 * em(_x, 1)[3][-1])) < 1e-6 and abs(bic(_x, 3) - (8 * np.log(240) - 2 * em(_x, 3)[3][-1])) < 1e-6, 'k groups have 3k - 1 free parameters'
_c = choose_k(_x, [1, 2, 3])
assert _c is not None, 'choose_k returns nothing yet'
assert _c[0] == 2 and len(_c[1]) == 3 and abs(_c[1][1] - bic(_x, 2)) < 1e-6, 'the smallest BIC wins'"""
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, dict(_ns))
_demo = run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("rng = np.random"):])
print(_demo)

Q = "(w*exp(0-(x-5)^2/8)/(2*2.5066))"
T = "((1-w)*exp(0-(x-m)^2/(2*s^2))/(s*2.5066))"

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "un-gmm-em",
    "slug": "02-gaussian-mixtures-em",
    "title": "Gaussian Mixtures and EM",
    "glossary": [
        {"term": "Gaussian mixture model", "definition": "A model that describes data as a mixture of several bell curves. Short: GMM."},
        {"term": "soft clustering", "definition": "An example can belong to several groups, each with a certain share."},
        {"term": "responsibility", "definition": "The probability that an example comes from a certain group, given its value."},
        {"term": "mixture weight", "definition": "The share of a group among all the examples. All the weights add up to 1."},
        {"term": "EM algorithm", "definition": "*Expectation–Maximization*: guess the memberships, improve the groups, and repeat."},
        {"term": "hidden variable", "definition": "Something that influences the data but was never written down, such as the group of an example."},
        {"term": "BIC", "definition": "A score for choosing between models: poor fit and many parameters both cost points. Smaller is better."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Two Thirds a Quick One",
                 "content": "For a week, the helper has written down how long each guest stays at the stall. Only the minutes, nothing else.\n\nMeena looks at the list. \"There are two kinds. The quick ones drink up and go: about five minutes. And the talkers stay for a quarter of an hour, some shorter, some much longer.\"\n\n\"And this one here, with eight minutes?\"\n\n\"Hm. A slow quick one or a fast talker. I'd say, two thirds quick.\"\n\n\"But you must decide!\"\n\n\"Why?\" asks her niece. \"Two thirds is an honest answer.\" She thinks. \"But how do you know that the quick ones stay for *five* minutes? For that, you'd have to know who's a quick one. And to know who's a quick one, you'd have to know how long they stay.\"\n\nA circle! And yet there's a way out: **guess first, then improve, again and again**. It's called the **EM algorithm**, and it's one of the most beautiful ideas in this course."},
                {"id": "u-mix", "type": "callout",
                 "data": {"variant": "definition", "label": "A mixture of bells",
                          "body": "A **[[Gaussian mixture model]]** (GMM) imagines that the data was made like this:\n\n1. Choose a group at random. Group $k$ has the probability $\\pi_k$, its **[[mixture weight]]**.\n2. Draw a value from the bell curve of this group, with the mean $\\mu_k$ and the standard deviation $\\sigma_k$.\n\nSo the density of the data is\n\n$$p(x) = \\sum_k \\pi_k\\, \\mathcal{N}(x \\mid \\mu_k, \\sigma_k).$$\n\nWe see only the values. The group is a **[[hidden variable]]**: it was there, but nobody wrote it down.\n\nThis is the same picture as in Gaussian naive Bayes (B3.2). There, we knew the classes. Here, we have to find them."}},
                {"id": "u-viz-mix", "type": "visualizer", "title": "Two bells make one curve",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 30, "label": "minutes at the stall"},
                     "y": {"min": 0, "max": 0.17, "label": "density"},
                     "params": [{"name": "w", "min": 0, "max": 1, "step": 0.05, "value": 0.6, "label": "share of quick guests"},
                                {"name": "m", "min": 5, "max": 22, "step": 0.5, "value": 15, "label": "mean of the talkers"},
                                {"name": "s", "min": 1.5, "max": 8, "step": 0.5, "value": 5, "label": "std of the talkers"}],
                     "functions": [{"expr": f"{Q} + {T}", "label": "what we see", "color": PURPLE},
                                   {"expr": Q, "label": "quick guests", "color": ORANGE, "dashed": True},
                                   {"expr": T, "label": "talkers", "color": BLUE, "dashed": True}],
                     "instructions": "Only the purple curve can be seen in the data. The dashed ones are what we want to find. Move the mean of the talkers closer to 5: the two humps melt into one. From which point on can your eye no longer see that there are two groups? The algorithm sometimes still can, but the closer they are, the more data it needs."}}},
                {"id": "u-resp", "type": "callout",
                 "data": {"variant": "definition", "label": "Who's responsible for this guest?",
                          "body": "If we knew the bells, then Bayes' rule would tell us how much a guest belongs to each group. This share is called the **[[responsibility]]**:\n\n$$r_{k} = \\frac{\\pi_k\\, \\mathcal{N}(x \\mid \\mu_k, \\sigma_k)}{\\sum_j \\pi_j\\, \\mathcal{N}(x \\mid \\mu_j, \\sigma_j)}.$$\n\nQuick guests: mean 5, standard deviation 2. Talkers: mean 15, standard deviation 5. Both are equally frequent. Somebody stays for 10 minutes, exactly in the middle:\n\n- Height of the quick bell: $0.0088$.\n- Height of the talkers' bell: $0.0484$.\n\nSo $r = 0.15$ for quick and $0.85$ for talker! k-means would have flipped a coin. The mixture knows that the talkers vary more. This is **[[soft clustering]]**."}},
                {"id": "u-viz-resp", "type": "visualizer", "title": "From certain to undecided and back",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -5, "max": 20, "label": "minutes"},
                     "y": {"min": 0, "max": 1.05, "label": "share quick"},
                     "params": [{"name": "w", "min": 0.05, "max": 0.95, "step": 0.05, "value": 0.5, "label": "share of quick guests overall"},
                                {"name": "s", "min": 1.5, "max": 8, "step": 0.5, "value": 5, "label": "std of the talkers"},
                                {"name": "t", "min": -5, "max": 20, "step": 0.5, "value": 8, "label": "this guest"}],
                     "functions": [{"expr": f"{Q}/({Q} + {T.replace('m', '15')})", "label": "responsibility of the quick group", "color": PURPLE}, {"expr": "0.5", "label": "undecided", "color": GREY, "dashed": True}],
                     "points": [{"x": "t", "y": f"{Q}/({Q} + {T.replace('m', '15')})".replace("exp", "EXP").replace("x", "t").replace("EXP", "exp"), "label": "guest", "color": ORANGE}],
                     "instructions": "At 8 minutes, the guest is about two thirds quick, just as Meena said. Raise the share of quick guests overall: the curve moves to the right, because the prior counts too. And look at the far left: there, the share falls again! Extremely small values fit the wide bell better than the narrow one. (Negative minutes don't exist, of course, but the bells don't know that.)"}}},
                {"id": "u-em", "type": "callout",
                 "data": {"variant": "key-idea", "label": "EM: out of the circle",
                          "body": "If we knew the bells, we could compute the responsibilities. If we knew the responsibilities, we could compute the bells. So the **[[EM algorithm]]** does both in turn:\n\n1. **Start** with any guess for the bells.\n2. **E-step** (*expectation*): compute the responsibilities with the current bells.\n3. **M-step** (*maximization*): compute new bells. Each example counts as much as it belongs to the group.\n4. Repeat from 2 until hardly anything changes.\n\nCompare this with k-means (B5.1): *assign* and *move*. EM is the same dance, only softer. Instead of \"all or nothing\", each guest is shared out."}},
                {"id": "u-we", "type": "worked-example", "title": "An M-step by hand",
                 "data": [
                     {"label": "Given", "content": "Three guests with 2, 5 and 10 minutes. The E-step says that they belong to the quick group with $1$, $0.5$ and $0$."},
                     {"label": "Size of the group", "content": "$1 + 0.5 + 0 = 1.5$ guests. So the weight is $\\frac{1.5}{3} = 0.5$."},
                     {"label": "Mean", "content": "$\\frac{1 \\cdot 2 + 0.5 \\cdot 5}{1.5} = 3$ minutes."},
                     {"label": "Variance", "content": "$\\frac{1 \\cdot (2-3)^2 + 0.5 \\cdot (5-3)^2}{1.5} = 2$. So the standard deviation is about $1.41$."}],
                 "meta": {"insight": "These are the usual formulas for mean and variance. The only new thing is that a guest may count as half a guest."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: E and M",
                 "data": {"steps": [
                     {"content": "E-step: for a guest, weight times height is $0.03$ for the quick bell and $0.01$ for the talkers' bell."},
                     {"blank": True, "prompt": "The responsibility of the quick group is $\\;?$", "format": "numeric", "answer": "0.75", "tolerance": 0.001},
                     {"content": "M-step: two guests with 2 and 8 minutes belong to a group with $1$ and $0.5$."},
                     {"blank": True, "prompt": "The new mean of the group is $\\;?$", "format": "numeric", "answer": "4", "tolerance": 0.001}],
                     "explanation": "$\\frac{0.03}{0.04} = 0.75$, and $\\frac{2 + 4}{1.5} = 4$."}},
                {"id": "u-viz-em", "type": "visualizer", "title": "Watch the bells find their place",
                 "data": {"lens": "cluster-animator", "visualizerData": {
                     "algorithm": "gmm-em", "k": 3, "dataset": "anisotropic", "seed": 4, "init": "kmeans++", "showInertia": True,
                     "instructions": "With two features, a bell becomes an ellipse. Go through the steps: the ellipses turn, stretch and shrink until they fit the clouds. The curve shows how well the model explains the data. This time it *rises*, because we maximize the log-likelihood. Try other starts. Does it always end in the same place?"}}},
                {"id": "u-viz-km", "type": "visualizer", "title": "The same clouds with k-means",
                 "data": {"lens": "cluster-animator", "visualizerData": {
                     "algorithm": "kmeans", "k": 3, "dataset": "anisotropic", "seed": 4, "init": "kmeans++", "showInertia": True,
                     "instructions": "The same points as above. k-means only knows distances to the centres, so it cuts the long clouds with straight borders. Compare the examples at the ends of the clouds. In which picture would you have grouped them as you see them here?"}}},
                {"id": "u-like", "type": "callout",
                 "data": {"variant": "theorem", "label": "It gets better in every round",
                          "body": "EM looks for the maximum of the log-likelihood (B1.4):\n\n$$\\ln L = \\sum_i \\ln \\sum_k \\pi_k\\, \\mathcal{N}(x_i \\mid \\mu_k, \\sigma_k).$$\n\nThe sum *inside* the logarithm makes this awkward: there's no simple formula for the best values. EM gets around that. And it has a wonderful property: **no round ever lowers the likelihood.** No learning rate is needed, and nothing can explode.\n\nLike k-means, though, it finds only a *local* maximum. So use several starts here too. A k-means result is a popular starting point.",
                          "proof": "For any responsibilities $r$, Jensen's inequality (A6.5) gives a lower bound: $\\ln\\sum_k p_k \\ge \\sum_k r_k \\ln\\frac{p_k}{r_k}$. The E-step chooses $r$ so that both sides are equal: the bound touches the curve. The M-step maximizes the bound. The curve lies above it, so it has risen at least as much."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "One bell of the mixture sits exactly on a single guest, and becomes narrower and narrower. What happens to the likelihood?",
                 "data": {"options": ["It falls to 0", "It stays the same", "It grows without end", "It becomes negative"],
                          "answer": "It grows without end.",
                          "explanation": "The narrower the bell, the higher it is at its centre: $\\frac{1}{\\sigma\\sqrt{2\\pi}}$. For $\\sigma \\to 0$, that's infinite! So the \"best\" model of all would be a useless needle on one guest. It's the strangest kind of overfitting. All libraries prevent it with a smallest allowed width (`reg_covar` in scikit-learn)."}},
                {"id": "u-viz-needle", "type": "visualizer", "title": "The needle",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 10, "label": "value"},
                     "y": {"min": 0, "max": 4.2, "label": "density"},
                     "params": [{"name": "s", "min": 0.05, "max": 2, "step": 0.05, "value": 1, "label": "std of the second bell"}],
                     "functions": [{"expr": "0.5*exp(0-(x-5)^2/8)/(2*2.5066) + 0.5*exp(0-(x-7)^2/(2*s^2))/(s*2.5066)", "label": "mixture", "color": PURPLE}],
                     "points": [{"x": "7", "y": "0.5*exp(0-1/2)/(2*2.5066) + 0.5/(s*2.5066)", "label": "the guest at 7", "color": ORANGE}]
                               + [{"x": v, "y": "0", "label": "other guests", "color": GREY} for v in ("2", "3.5", "4.5", "5", "5.5", "6.2", "8.5")],
                     "instructions": "One bell is wide and covers everyone. The other one sits on the guest at 7. Make it narrower: the density at this one point shoots up, and it doesn't cost the others much. That's exactly what the likelihood rewards. A sensible smallest width, or a restart, solves the problem."}}},
                {"id": "u-bic", "type": "callout",
                 "data": {"variant": "definition", "label": "How many bells?",
                          "body": "More bells always fit at least as well. But this time, we have a real probability model, and so a better tool than the elbow: the **[[BIC]]**,\n\n$$\\text{BIC} = p\\,\\ln N - 2\\ln L.$$\n\n$p$ is the number of free parameters. For $k$ bells with one feature, it's $3k - 1$: $k$ means, $k$ widths, and $k - 1$ weights (the last one follows from the sum 1). **Smaller is better.**\n\nExample with 100 guests: two bells reach $\\ln L = -500$, and three $-497$.\n\n- $k = 2$: $5 \\cdot 4.605 + 1000 \\approx 1023$.\n- $k = 3$: $8 \\cdot 4.605 + 994 \\approx 1031$.\n\nThe third bell fits a little better, but not enough for its price. So take two."}},
                {"id": "u-counter", "type": "counterexample", "title": "Several bells don't always mean several groups",
                 "meta": {"misconception": "BIC says $k = 3$, so there are three kinds of guests.",
                          "correction": "It only says that three *bells* describe the data well. If the real distribution isn't bell-shaped at all, the model stacks several bells to imitate its shape. Waiting times, for example, are often strongly skewed: many short, few very long. One single, homogeneous group of this kind quickly gets two or three bells. So look at the bells: are they clearly separated, or do they lie on top of each other? Taking the logarithm of the values first often makes one bell out of three."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "For a guest, weight times height is $0.02$ for group A and $0.08$ for group B. What's the responsibility of group A?",
                          "format": "numeric", "answer": "0.2", "tolerance": 0.001,
                          "explanation": "$\\frac{0.02}{0.02 + 0.08} = 0.2$."}},
                {"id": "u-table", "type": "comparison", "title": "k-means or mixture?",
                 "data": {"headers": ["", "k-means", "Gaussian mixture"],
                          "items": [["Membership", "all or nothing", "in shares"],
                                    ["Shape of the groups", "round, similar extent", "ellipses, any size"],
                                    ["Goal", "small inertia", "large likelihood"],
                                    ["Choosing k", "elbow, silhouette", "BIC"],
                                    ["Can invent new data", "no", "yes"],
                                    ["Speed", "very fast", "slower"],
                                    ["Danger", "wrong shapes", "needles, many parameters"]]}},
                {"id": "u-pitfall-cov", "type": "pitfall",
                 "meta": {"misconception": "With 50 features, I simply use the full mixture with 10 groups.",
                          "correction": "Each group then has a covariance matrix with $\\frac{50 \\cdot 51}{2} = 1{,}275$ numbers. That's more than 12,000 for all ten, and with little data, they can't be estimated. Restrict the shape: `covariance_type='diag'` allows only ellipses parallel to the axes (50 numbers per group), and `'spherical'` only circles. Or reduce the features first with PCA (B5.3)."}},
                {"id": "u-pitfall-name", "type": "pitfall",
                 "meta": {"misconception": "Group 1 was the quick guests yesterday. So group 1 is the quick guests today, too.",
                          "correction": "The numbers of the groups are arbitrary. After a new training run with another start, the quick ones can suddenly be group 2. If other programs use these numbers, everything gets mixed up. Sort the groups after training, for example by their mean, and check them before you give them names."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "EM is much more than mixtures",
                 "content": "**k-means as a special case.** Give all the bells the same weight and the same width $\\sigma$, and let $\\sigma$ go to 0. Then each responsibility becomes 0 or 1: the nearest centre takes everything. The E-step turns into *assign*, and the M-step into *move*.\n\n**Several features.** Everything stays the same, only with vectors and matrices (A5):\n\n$$\\boldsymbol\\mu_k = \\frac{1}{N_k}\\sum_i r_{ik}\\,\\mathbf{x}_i, \\qquad \\Sigma_k = \\frac{1}{N_k}\\sum_i r_{ik}\\,(\\mathbf{x}_i - \\boldsymbol\\mu_k)(\\mathbf{x}_i - \\boldsymbol\\mu_k)^T.$$\n\nThe eigenvectors of $\\Sigma_k$ are the axes of the ellipse (A3).\n\n**The general principle.** EM works whenever something is *missing* that would make the problem simple: the group, a forgotten measurement, the hidden state of a machine. Fill the gap with an expectation, solve the simple problem, repeat. Hidden Markov models, for example, are trained like this. Dempster, Laird and Rubin described the general form in 1977.\n\n**The bridge to deep learning.** The lower bound in the proof above has a name: *ELBO*. Variational autoencoders maximize exactly this bound, but there, a neural network computes the \"responsibilities\".\n\n**AIC and BIC.** There's also the AIC with $2p$ instead of $p\\ln N$. It's less strict and tends to choose more groups. A more direct test is the likelihood of data that wasn't used for training.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**Recognising voices.** For about twenty years, speech recognition was built on Gaussian mixtures: each sound was described by a mixture of bells. The same went for the question \"who's speaking?\".\n\n**Moving objects in a video.** A fixed camera stores a small mixture for each pixel: the wall in the sun, the wall in the shade. If a new value fits none of the bells, something is moving through the picture.\n\n**Finding strange cases.** A mixture gives each example a *density*. If it's extremely small, the example is unusual: a broken sensor, or a suspicious payment (B5.5).\n\n**Inventing data.** You can draw new examples from a mixture. That's the simplest *generative model*. Diffusion models and language models follow the same basic idea (learn the distribution, then draw from it), only with incomparably richer distributions.\n\n**Several answers at once.** A *mixture density network* doesn't predict one number, but a mixture: \"probably 5 minutes or 15, but not 10\". That's useful for robots that can pass an obstacle on the left *or* on the right.\n\n**Mixture of experts.** Some of the large language models have many expert networks, and a small network decides how much each one is responsible for the current word. The word \"mixture\" is no coincidence."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "A Gaussian mixture describes data as a sum of weighted bell curves.",
                     "The group of each example is hidden. The responsibilities say how much it belongs to each one.",
                     "EM alternates: compute the responsibilities (E), then the bells (M).",
                     "The likelihood never falls, but it can end in a local maximum.",
                     "Prevent needles with a smallest width.",
                     "BIC weighs the fit against the number of parameters.",
                     "Unlike k-means, it handles long groups of different sizes, and it can invent new data."],
                     "formulas": ["p(x) = \\sum_k \\pi_k\\, \\mathcal{N}(x \\mid \\mu_k, \\sigma_k)",
                                  "r_k = \\frac{\\pi_k \\mathcal{N}_k}{\\sum_j \\pi_j \\mathcal{N}_j}",
                                  "\\mu_k = \\frac{\\sum_i r_{ik} x_i}{\\sum_i r_{ik}}",
                                  "\\text{BIC} = p\\ln N - 2\\ln L"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Count half a guest",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 2, "variable": "size", "answer": "1.5"},
                                      {"atStep": 6, "variable": "std", "answer": "1.41"}]}},
                {"id": "r-code-em", "type": "runnable-code", "title": "Out of a rough guess, two groups appear",
                 "data": {"code": CODE_EM, "editable": True, "packages": [], "expectedOutput": OUT_EM}},
                {"id": "r-code-hard", "type": "runnable-code", "title": "A narrow and a wide group",
                 "data": {"code": CODE_HARD, "editable": True, "packages": [], "expectedOutput": OUT_HARD}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["The quick group has the mean 5, and the talkers have the mean 15.",
                                    "A guest stays for 10 minutes, so he's equally far from both means.",
                                    "Therefore, both groups are equally responsible for him: 50% each.",
                                    "In the M-step, he counts half in each group."],
                          "errorLine": 2,
                          "explanation": "The responsibility depends on the *height* of the bells, and so also on their widths and weights. With the standard deviations 2 and 5, it's 15% and 85%. Only k-means looks at the distance alone."}},
                {"id": "r-matching", "type": "matching", "title": "Match the k-means idea to its EM counterpart",
                 "data": {"left": ["Assign to the nearest centre", "Move the centre to the mean", "Centre", "Inertia falls", "Size of the group"],
                          "right": ["E-step: compute the responsibilities", "M-step: weighted mean, width and share", "Bell with mean and width", "Log-likelihood rises", "Sum of the responsibilities"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "If you've understood k-means, you've already understood half of EM."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "What does the E-step compute?", "back": "The responsibilities: how much each example belongs to each group."},
                     {"front": "What does the M-step compute?", "back": "New weights, means and widths, with the responsibilities as weights."},
                     {"front": "What's hidden in a mixture model?", "back": "Which group each example came from."},
                     {"front": "Can the likelihood fall during EM?", "back": "No, it never falls."},
                     {"front": "What's a needle?", "back": "A bell that shrinks onto a single example. The likelihood then grows without end."},
                     {"front": "BIC: large or small?", "back": "Small is better."},
                     {"front": "Free parameters of $k$ bells with one feature", "back": "$3k - 1$"}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain the circle that Meena's niece noticed, and how EM gets out of it.",
                          "minChars": 80,
                          "modelAnswer": "To know who's a quick guest, you'd have to know how long quick guests usually stay. But to compute that, you'd have to know who they are. EM simply starts with a rough guess for the two groups and computes how well each guest fits each of them. With these shares, it computes better groups, then better shares, and so on. Each round fits the data at least as well as the one before, until nothing changes any more.",
                          "rubric": ["Memberships and groups depend on each other", "Start with a guess, then improve both in turn", "Each round gets better, until it stops"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Quick guests: mean 5, standard deviation 2. Talkers: mean 15, standard deviation 5. Now 80% of all guests are quick. How much does a guest with 10 minutes belong to the quick group? (Heights: $0.0088$ and $0.0484$.)",
                 "solution": "Quick: $0.8 \\cdot 0.0088 = 0.00704$. Talkers: $0.2 \\cdot 0.0484 = 0.00968$. So $r = \\frac{0.00704}{0.01672} \\approx 0.42$, instead of $0.15$ with equal weights. The height of the bell still speaks for a talker, but quick guests are so much more frequent that it's nearly undecided. It's the same effect as with the prior in Bayes' rule."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "Your EM program reports after 40 rounds: one group has the weight $0.002$ and the standard deviation $0.00001$. The log-likelihood is far better than in all the other runs. Is this your best model?",
                 "solution": "No, it's a needle: the bell sits on one or two (perhaps identical) examples, and the likelihood is high only because of the tiny width. With 500 examples, the weight $0.002$ is exactly one. Discard this run. Set a sensible smallest width, for example a hundredth of the overall standard deviation, use several starts, and compare the likelihood on data that wasn't used for training: there, the needle is worthless. If many values are exactly identical, check whether they were rounded, or whether there's an error in the data."},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "For 1,000 guests, you get $\\ln L = -3200$ with two bells, $-3150$ with three, and $-3146$ with four. Which $k$ does BIC choose? ($\\ln 1000 \\approx 6.908$)",
                 "solution": "$k = 2$: $5 \\cdot 6.908 + 6400 \\approx 6434.5$. $k = 3$: $8 \\cdot 6.908 + 6300 \\approx 6355.3$. $k = 4$: $11 \\cdot 6.908 + 6292 \\approx 6368.0$. So $k = 3$. The step from two to three bells brings 50 points of likelihood for 3 parameters: very worthwhile. The step from three to four brings only 4. For each additional bell, the gain must be at least $\\frac{3 \\cdot 6.908}{2} \\approx 10.4$."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "How many free parameters does a mixture of 4 bells with one feature have?",
                     "answer": "11", "tolerance": 0.001, "hint": "$3k - 1$"},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "Four guests belong to a group with the responsibilities $1$, $0.5$, $0.5$ and $0$. How large is the group (sum)?",
                     "answer": "2", "tolerance": 0.001, "hint": "Add them."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "Two guests with the values 1 and 5 both belong completely to a group. Which variance does the M-step give?",
                     "answer": "4", "tolerance": 0.001, "hint": "The mean is 3. Divide by the size 2."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "A model has 5 parameters, $\\ln N = 6$ and $\\ln L = -100$. What's its BIC?",
                     "answer": "230", "tolerance": 0.001, "hint": "$5 \\cdot 6 - 2 \\cdot (-100)$"},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "Two groups have the weights $0.6$ and $0.4$. For a guest, both bells have the same height. What's the responsibility of the first group?",
                     "answer": "0.6", "tolerance": 0.001, "hint": "The heights cancel out."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `responsibilities(x, groups)`: `groups` is a list of `(weight, mean, std)`. Return the list of responsibilities, rounded to 3 decimals.",
                     "initialCode": "import math\n\ndef responsibilities(x, groups):\n    # TODO\n    pass\n\nprint(responsibilities(10, [(0.5, 5, 2), (0.5, 15, 5)]))",
                     "solution": "import math\n\ndef responsibilities(x, groups):\n    parts = [w * math.exp(-(x - m) ** 2 / (2 * s * s)) / s for w, m, s in groups]\n    return [round(p / sum(parts), 3) for p in parts]\n\nprint(responsibilities(10, [(0.5, 5, 2), (0.5, 15, 5)]))",
                     "expected": "[0.153, 0.847]",
                     "tests": "assert responsibilities(10, [(0.5, 5, 2), (0.5, 15, 5)]) == [0.153, 0.847]\nassert responsibilities(0, [(0.9, 0, 1), (0.1, 0, 1)]) == [0.9, 0.1], 'equal bells: the weights decide'\nassert responsibilities(3, [(0.5, 3, 1), (0.5, 3, 4)]) == [0.8, 0.2], 'a narrow bell is higher at its centre: divide by std'\nassert responsibilities(7, [(1, 0, 1)]) == [1.0]",
                     "hints": ["The factor $\\frac{1}{\\sqrt{2\\pi}}$ cancels out, but $\\frac1\\sigma$ doesn't."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `new_group(values, r)`: the M-step for one group. `r` holds its responsibilities. Return `(weight, mean, std)`, each rounded to 3 decimals.",
                     "initialCode": "def new_group(values, r):\n    # TODO\n    pass\n\nprint(new_group([2, 5, 10], [1, 0.5, 0]))",
                     "solution": "def new_group(values, r):\n    n = sum(r)\n    mean = sum(ri * v for ri, v in zip(r, values)) / n\n    var = sum(ri * (v - mean) ** 2 for ri, v in zip(r, values)) / n\n    return round(n / len(values), 3), round(mean, 3), round(var ** 0.5, 3)\n\nprint(new_group([2, 5, 10], [1, 0.5, 0]))",
                     "expected": "(0.5, 3.0, 1.414)",
                     "tests": "assert new_group([2, 5, 10], [1, 0.5, 0]) == (0.5, 3, 1.414)\nassert new_group([1, 5], [1, 1]) == (1, 3, 2), 'with full membership: the usual mean and standard deviation'\nassert new_group([0, 10, 20, 30], [0.2, 0.2, 0, 0]) == (0.1, 5, 5)",
                     "hints": ["Divide by the sum of the responsibilities, and not by the number of values. Only the weight is divided by the number."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Which data speaks clearly for a mixture instead of k-means?",
                     "options": ["Three round clouds of equal size", "A small, dense group in the middle of a wide, thin one", "Only one group", "Ten million examples and two seconds of time"], "correctAnswer": 1,
                     "explanation": "k-means can't express that two groups have different widths."},
                    {"id": "pcon-2", "question": "Why does EM need no learning rate?",
                     "options": ["Because it uses random steps", "Because it runs only once", "Because the likelihood is linear", "Because the M-step computes the best values directly with a formula"], "correctAnswer": 3,
                     "explanation": "Each M-step jumps to the maximum of the lower bound."},
                    {"id": "pcon-3", "question": "Two runs of EM end with the log-likelihoods $-812$ and $-790$ (no needles). Which one do you keep?",
                     "options": ["The one with $-790$", "The one with $-812$", "The mean of both", "Neither, they should be equal"], "correctAnswer": 0,
                     "explanation": "Larger is better, and $-790 > -812$. The other run is stuck in a poorer local maximum."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements about Gaussian mixtures are true? Select all.",
             "options": ["An example can belong to several groups in shares", "EM always finds the best solution of all", "Groups can have different widths", "The likelihood can fall in some rounds", "New data can be drawn from the model"],
             "correctAnswer": [0, 2, 4],
             "explanation": "EM can end in a local maximum, but it never gets worse on the way."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "Weight times height is $0.03$ for group A and $0.01$ for group B. What's the responsibility of A?",
             "correctAnswer": "0.75", "tolerance": 0.001,
             "explanation": "$\\frac{0.03}{0.04} = 0.75$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "The larger the number of bells, the better the BIC.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: the likelihood rises, but each parameter costs $\\ln N$ points."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "Two examples with the values 2 and 8 belong to a group with $1$ and $0.5$. What's the new mean of the group?",
             "correctAnswer": "4", "tolerance": 0.001,
             "explanation": "$\\frac{2 + 4}{1.5} = 4$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "What's the main difference between the E-step and the assignment in k-means?",
             "options": ["The E-step needs labels", "The E-step moves the centres", "The E-step is random", "The E-step shares each example among the groups, instead of giving it to only one"], "correctAnswer": 3,
             "explanation": "Soft instead of hard. The widths and the weights also play a part."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "The responsibilities of a group add up to 30, and there are 120 examples. What's its new mixture weight?",
             "correctAnswer": "0.25", "tolerance": 0.001,
             "explanation": "$\\frac{30}{120} = 0.25$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "For values far away from all the groups, this E-step gives `nan`. Why?",
             "code": "P = w * np.exp(-0.5 * ((x[:, None] - mu) / sigma) ** 2) / sigma\nR = P / P.sum(axis=1, keepdims=True)",
             "options": ["`sigma` is negative", "All the parts are rounded to 0, and 0 / 0 isn't defined; work with logarithms and subtract the largest one first", "`w` doesn't add up to 1", "`x` must be sorted"], "correctAnswer": 1,
             "explanation": "It's the same trick as for softmax (B2.6) and naive Bayes (B3.2)."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "BIC: $k = 1$: 5210, $k = 2$: 4890, $k = 3$: 4884, $k = 4$: 4901. What do you do?",
             "options": ["Take $k = 4$, because it fits best", "Take $k = 1$, because it has the largest BIC", "2 and 3 are nearly equal: look at both, and choose the one you can explain", "BIC doesn't work here"], "correctAnswer": 2,
             "explanation": "A difference of 6 is small compared with 320 from $k = 1$ to 2. Your knowledge about the data may decide."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps of the EM algorithm.",
             "items": ["Compute new weights, means and widths", "Guess the bells", "Stop when the likelihood hardly rises any more", "Compute the responsibilities"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Guess, E, M, check."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"Explain the EM algorithm for a Gaussian mixture. How does it relate to k-means?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["E-step: compute the probability that each example belongs to each group. M-step: recompute weights, means and covariances with these shares as weights. Repeat",
                               "The likelihood never falls, but only a local maximum is found; use several starts and a smallest width against needles",
                               "k-means is the special case with equal, very narrow round bells and hard assignments; a mixture also handles different sizes and shapes, and k can be chosen with BIC"],
             "explanation": "The two steps, their properties, and the relationship."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Who's been sitting here?** All you have is a list of minutes. Build the EM algorithm, and find out how many kinds of guests there are.\n\n1. `log_parts`, `e_step` and `log_likelihood`: how much does each guest belong to each group?\n2. `m_step` and `em`: improve the groups, round after round.\n3. `sample`, `bic` and `choose_k`: invent new guests, and choose the number of groups.\n\nThe data was made with three groups: 5, 15 and 32 minutes. Does your program find them? Look at the guest with 9 minutes: who's responsible for him? In your own projects, `GaussianMixture` from scikit-learn does the same for any number of features.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Who belongs where?", "description": "Responsibilities and likelihood, safely with logarithms.", "tests": M1_TESTS},
                {"id": "m2", "title": "Round after round", "description": "M-step and the whole algorithm.", "tests": M2_TESTS},
                {"id": "m3", "title": "Invent and choose", "description": "New guests, and the right number of groups.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
assert close(0.8 * 0.0088 / (0.8 * 0.0088 + 0.2 * 0.0484), 0.42, 0.002) and 50 * 51 // 2 == 1275
assert [round(BIC(p, 1000, l), 1) for p, l in ((5, -3200), (8, -3150), (11, -3146))] == [6434.5, 6355.3, 6368.0]
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], (_q["id"], run(_q["solution"]))

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
