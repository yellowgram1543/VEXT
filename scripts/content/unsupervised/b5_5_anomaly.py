"""
Generates B5.5 "Anomaly Detection" (topics as in Géron Ch. 9, written in our own words).

Run from the repo root:
    python3 scripts/content/unsupervised/b5_5_anomaly.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "unsupervised", "chapters", "05-anomaly-detection.json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


_ns = {}
_sol = open(os.path.join(HERE, "solutions", "05-anomaly-detection.apply.py"), encoding="utf-8").read()
exec(_sol, _ns)

# Numbers used in the lesson (all checked)
close = lambda a, b, tol=5e-4: abs(a - b) < tol
V = np.array([4.0, 4, 5, 5, 6, 50])
assert close(V.mean(), 12.33, 0.005) and close((50 - V.mean()) / V.std(), 2.23, 0.01) and np.median(V) == 5 and np.median(np.abs(V - 5)) == 1
assert close(45 / 1.4826, 30.4, 0.05) and (6 - 4) / 0.5 == 4 and (30 - 20) / 2 == 5 and (11 - 5) / 2 == 3
c = _ns["average_path"]
assert close(c(256), 10.24, 0.01) and close(c(3), 1.667) and c(2) == 1 and close(2 ** (-3 / 10.24), 0.816) and 2 ** (-10 / 5) == 0.25
assert close(44 / 46, 0.957) and close(9 / (9 + 0.01 * 9990), 0.083)
maha2 = lambda x, y, r: (x * x - 2 * r * x * y + y * y) / (1 - r * r)
assert close(math.sqrt(maha2(2, 2, 0.9)), 2.05, 0.005) and close(math.sqrt(maha2(1.2, -1.2, 0.9)), 5.37, 0.005)

TRACE_CODE = """values = [4, 4, 5, 5, 6, 50]
middle = (sorted(values)[2] + sorted(values)[3]) / 2
away = sorted(abs(v - middle) for v in values)
mad = (away[2] + away[3]) / 2
spread = round(1.4826 * mad, 2)
strange = [v for v in values if abs(v - middle) / spread > 3.5]"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {x: (list(q) if isinstance(q, list) else q) for x, q in ns.items() if x != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[4]["vars"]["spread"] == 1.48 and TRACE[5]["vars"]["strange"] == [50]
for step, note in zip(TRACE, [
        "Six readings of the fridge. One is clearly wrong.",
        "The median: the 50 has no influence on it.",
        "How far is each value from the median?",
        "The median of these distances (MAD).",
        "Made comparable with a standard deviation.",
        "Only the 50 is more than 3.5 spreads away."]):
    step["note"] = note

CODE_MASK = """import statistics as st

for broken in [[], [50], [50, 52], [50, 52, 49]]:
    values = [4, 4, 5, 5, 6, 4, 5, 6, 5] + broken
    mean, std = st.mean(values), st.pstdev(values)
    middle = st.median(values)
    mad = 1.4826 * st.median(abs(v - middle) for v in values)
    a = [v for v in values if abs(v - mean) / std > 3]
    b = [v for v in values if abs(v - middle) / mad > 3.5]
    print(f'broken: {str(broken):<13} mean {mean:5.1f}, std {std:4.1f} finds {str(a):<5}  median {middle}, MAD {mad:.1f} finds {b}')"""

CODE_ISO = """import random
random.seed(0)

values = [4.0, 4.2, 4.5, 4.8, 5.0, 5.1, 5.3, 5.6, 6.0, 9.5]

def cuts_until_alone(x):                 # cut at random places, and keep the side with x
    group, cuts = values, 0
    while len(group) > 1:
        t = random.uniform(min(group), max(group))
        group = [v for v in group if (v < t) == (x < t)]
        cuts += 1
    return cuts

print('value   cuts needed, on average')
for x in values:
    average = sum(cuts_until_alone(x) for _ in range(3000)) / 3000
    print(f'{x:>5}   {average:.2f}  ' + '#' * round(8 * average))"""

OUT_MASK, OUT_ISO = run(CODE_MASK), run(CODE_ISO)
print(OUT_MASK, OUT_ISO, sep="\n")

APPLY_STARTER = '''import numpy as np


def robust_z(train, x):
    # TODO: |x - median| / (1.4826 * median of |train - median|). Median and spread come from train, per column (axis=0).
    pass


def mahalanobis(train, X):
    # TODO: sqrt(d^T S^-1 d) for each row, with d = row - mean of train, and S = covariance of train (divide by n)
    pass


def average_path(n):
    # TODO: how many cuts does it take on average to isolate one of n values?
    # 0 for n <= 1, otherwise 2 * (1/1 + 1/2 + ... + 1/(n-1)) - 2 (n-1) / n
    pass


def grow(X, depth, rng):
    # TODO: a random tree. Stop if depth is 0, at most 1 row is left, or all the rows are equal: return the number of rows.
    # Otherwise: a random feature that isn't constant, a random threshold t between its min and max, left = (value < t).
    # Return (feature, t, left tree, right tree), with depth - 1 for the subtrees.
    pass


def path_lengths(tree, X, depth=0):
    # Given: for each row, the number of cuts on its way. A group that wasn't cut further counts with its average path.
    if not isinstance(tree, tuple):
        return np.full(len(X), depth + average_path(tree))
    f, t, a, b = tree
    left, out = X[:, f] < t, np.zeros(len(X))
    out[left], out[~left] = path_lengths(a, X[left], depth + 1), path_lengths(b, X[~left], depth + 1)
    return out


def isolation_scores(train, X, rng, trees=100, size=256):
    # TODO: grow many trees, each on `size` random rows of train (without replacement), with the depth ceil(log2(size)).
    # Average the path lengths of the rows of X, and return 2 ** (-average / average_path(size)).
    # If train has fewer rows, use them all as size.
    pass


def threshold_for(normal_scores, false_alarms):
    # TODO: the threshold that only this share of the normal scores exceeds (np.quantile)
    pass


def report(scores, truth, threshold):
    # TODO: alarm = score above the threshold. Return (share of the real problems found, share of the alarms that are right).
    # Without any alarm, the second number is 0.0
    pass


def fridge(n, rng):
    # temperature inside and power of the motor: when it's warmer inside, the motor works harder
    t = rng.normal(5, 0.6, n)
    return np.column_stack([t, 60 + 20 * (t - 5) + rng.normal(0, 3, n)])


rng = np.random.default_rng(0)
train, normal = fridge(2000, rng), fridge(3000, rng)
hot = np.column_stack([rng.normal(9, 0.5, 10), rng.normal(100, 5, 10)])            # the door was left open
weak = np.column_stack([rng.normal(5.8, 0.2, 10), rng.normal(45, 3, 10)])          # warm, but the motor hardly works
X = np.vstack([normal, hot, weak])
truth = np.arange(len(X)) >= 3000
if robust_z(train, X) is not None and isolation_scores(train, X[:2], rng, 2) is not None:
    methods = {"robust z (largest column)": lambda A: robust_z(train, A).max(axis=1),
               "Mahalanobis distance": lambda A: mahalanobis(train, A),
               "isolation forest": lambda A: isolation_scores(train, A, np.random.default_rng(1))}
    print("threshold: 0.2% false alarms on normal data     found   of these: hot, weak   alarms that are right")
    for name, method in methods.items():
        limit = threshold_for(method(train), 0.002)
        s = method(X)
        found, right = report(s, truth, limit)
        print(f"{name:<46} {found:>6.0%}   {np.sum(s[3000:3010] > limit):>14}, {np.sum(s[3010:] > limit):>4}   {right:>21.0%}")
'''
M1_TESTS = """import numpy as np
_t = np.array([[4.0, 1], [4, 2], [5, 3], [5, 4], [6, 5], [50, 6]])
_z = robust_z(_t, np.array([[50.0, 3.5], [5, 9.5], [4, 3.5]]))
assert _z is not None, 'robust_z returns nothing yet'
assert np.allclose(_z, [[45 / 1.4826, 0], [0, 6 / (1.4826 * 1.5)], [1 / 1.4826, 0]]), 'median and MAD per column, and the absolute distance'
_g = np.random.default_rng(0)
_X = _g.normal(size=(200, 2)) @ np.array([[1.0, 0.9], [0, 0.4]]) + 3
_m = mahalanobis(_X, _X[:5] + 1)
assert _m is not None, 'mahalanobis returns nothing yet'
_S = np.linalg.inv(np.cov(_X.T, bias=True))
_want = [np.sqrt((r - _X.mean(axis=0)) @ _S @ (r - _X.mean(axis=0))) for r in _X[:5] + 1]
assert np.allclose(_m, _want), 'mean and covariance from the training data, then the root'"""
M2_TESTS = """import numpy as np
assert average_path(3) is not None, 'average_path returns nothing yet'
assert average_path(0) == 0 and average_path(1) == 0 and abs(average_path(2) - 1) < 1e-12 and abs(average_path(3) - 5 / 3) < 1e-12
_g = np.random.default_rng(0)
_X = np.column_stack([_g.normal(size=40), np.full(40, 7.0)])
_t = grow(_X, 3, _g)
assert _t is not None, 'grow returns nothing yet'
def _walk(t, d=0):
    return [(t, d)] if not isinstance(t, tuple) else _walk(t[2], d + 1) + _walk(t[3], d + 1)
def _features(t):
    return [] if not isinstance(t, tuple) else [t[0]] + _features(t[2]) + _features(t[3])
assert sum(n for n, _ in _walk(_t)) == 40 and max(d for _, d in _walk(_t)) == 3, 'no row may get lost, and the depth is limited'
assert set(_features(_t)) == {0}, 'a constant column cannot be cut'
assert grow(np.ones((5, 2)), 4, _g) == 5 and all(n == 1 for n, _ in _walk(grow(_X, 99, _g)))
_roots = [grow(_X, 1, _g)[1] for _ in range(400)]
_lo, _hi = _X[:, 0].min(), _X[:, 0].max()
assert _lo <= min(_roots) and max(_roots) <= _hi and abs(np.mean(_roots) - (_lo + _hi) / 2) < 0.2 * (_hi - _lo) and np.std(_roots) > 0.2 * (_hi - _lo), 'the threshold must be evenly random between min and max'"""
M3_TESTS = """import numpy as np
_g = np.random.default_rng(1)
_T = _g.normal(size=(500, 2))
_s = isolation_scores(_T, np.array([[0.0, 0], [8, 8], [0, 7]]), _g)
assert _s is not None, 'isolation_scores returns nothing yet'
assert 0.35 < _s[0] < 0.5 and _s[1] > 0.7 and _s[2] > 0.55, 'normal examples below 0.5, strange ones well above'
_s = isolation_scores(np.array([[0.0], [1.0]]), np.array([[0.0]]), _g, 5)
assert abs(_s[0] - 0.5) < 1e-12, 'with 2 rows, one cut is needed, and that is exactly the average: 0.5'
assert threshold_for(np.arange(1001.0), 0.01) is not None, 'threshold_for returns nothing yet'
assert abs(threshold_for(np.arange(1001.0), 0.01) - 990) < 1e-9
_r = report(np.array([0.9, 0.2, 0.8, 0.5, 0.1]), np.array([True, False, False, True, False]), 0.5)
assert _r is not None, 'report returns nothing yet'
assert _r == (0.5, 0.5), 'an alarm needs a score ABOVE the threshold'
assert report(np.array([0.9, 0.8, 0.7]), np.array([True, False, False]), 0.1) == (1, 1 / 3) and report(np.array([0.1, 0.2]), np.array([True, False]), 0.5) == (0, 0)"""
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, dict(_ns))
_demo = run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("def fridge"):])
print(_demo)
_found = {line[:20].strip(): line[46:].split()[0] for line in _demo.split("\n")[1:]}
assert _found["Mahalanobis distance"] == "100%" and _found["isolation forest"] == "50%"

chapter = {
    "id": "un-anomaly",
    "slug": "05-anomaly-detection",
    "title": "Anomaly Detection",
    "glossary": [
        {"term": "anomaly", "definition": "An example that clearly differs from the usual pattern. Also: *outlier*."},
        {"term": "robust", "definition": "Hardly influenced by a few extreme values. The median is robust, the mean isn't."},
        {"term": "MAD", "definition": "*Median absolute deviation*: the median of the distances to the median. A robust measure of spread."},
        {"term": "Mahalanobis distance", "definition": "A distance that takes into account the spread and the relationships of the features."},
        {"term": "isolation forest", "definition": "A method that finds strange examples because they can be separated with only a few random cuts."},
        {"term": "false alarm", "definition": "An alarm although everything is normal."},
        {"term": "novelty detection", "definition": "Learning from clean, normal data, and then checking whether new examples fit in."},
    ],
    "stages": {
        "understand": {"blocks": [
            {"id": "u-story", "type": "story", "title": "The Fridge That Cried Wolf",
             "content": "Meena has bought a fridge with an alarm for the milk. On the first day, it beeps eleven times: whenever the door is open for a moment, or somebody puts in warm milk.\n\nOn the third day, nobody listens any more. On the fifth day, the motor really breaks down. The alarm beeps. \"There it goes again,\" says the helper, and carries on serving. In the evening, thirty litres of milk are sour.\n\n\"The alarm was right,\" says Meena.\n\n\"The alarm was *useless*,\" says her niece. \"An alarm that's nearly always wrong is like none at all.\" She looks through the readings. \"And here's something else. The temperature was only a little high. That happens. But the motor was hardly working at the same time! *That* has never happened before.\"\n\nTwo lessons in one evening: what counts isn't only finding strange things, but also **not** crying wolf all the time. And sometimes, two harmless numbers *together* are very strange."},
            {"id": "u-what", "type": "callout", "data": {"variant": "definition", "label": "Looking for what doesn't fit",
             "body": "An **[[anomaly]]** is an example that clearly differs from the usual pattern: a stolen credit card, a failing machine, a typing error.\n\nWhy not simply train a classifier? Because there are usually hardly any examples of the strange cases, and the next one will look *different* from all the previous ones. So we turn it around: we learn what's **normal**, and report everything that isn't.\n\nEach method gives a **score** for how strange an example is. Then a **threshold** decides when the alarm rings. Both parts are equally important. If you do have many labelled cases, though, take a classifier (B3, B4)!"}},
            {"id": "u-z", "type": "callout", "data": {"variant": "definition", "label": "One number: how many spreads away?",
             "body": "The simplest score is the distance from the mean in standard deviations (A5):\n\n$$z = \\frac{\\lvert x - \\bar x\\rvert}{s}.$$\n\nThe fridge usually has 4 degrees with a standard deviation of $0.5$. A reading of 6 gives $z = 4$. If the values follow a bell curve, that happens by chance only once in many thousands of readings.\n\nA common rule is: alarm from $z = 3$ on. But careful: in a bell curve, about 3 of 1,000 perfectly normal values are beyond that. With one reading per second, you'd have a false alarm every six minutes."}},
            {"id": "u-we", "type": "worked-example", "title": "The outlier that hides itself",
             "data": [
                 {"label": "Readings", "content": "4, 4, 5, 5, 6 and 50 degrees. The 50 is obviously a sensor error."},
                 {"label": "With mean and standard deviation", "content": "The mean is $12.3$ and the standard deviation $16.9$. So $z = \\frac{50 - 12.3}{16.9} \\approx 2.2$. No alarm!"},
                 {"label": "What happened?", "content": "The 50 has pulled the mean upwards, and above all, it has blown up the standard deviation. It hides behind its own effect."},
                 {"label": "With the median", "content": "The median is 5. The distances from it are 1, 1, 0, 0, 1 and 45, and *their* median is 1."},
                 {"label": "Robust score", "content": "$\\frac{45}{1.48 \\cdot 1} \\approx 30$. Now nobody can miss it."}],
             "meta": {"insight": "Measure the normal state with numbers that the strange cases can't move."}},
            {"id": "u-robust", "type": "callout", "data": {"variant": "key-idea", "label": "Median and MAD",
             "body": "The mean and the standard deviation follow each extreme value. The median doesn't care whether the largest value is 10 or 10 million. It's **[[robust]]**.\n\nThe matching spread is the **[[MAD]]**: the median of the distances to the median. The robust score is\n\n$$z_{\\text{robust}} = \\frac{\\lvert x - \\text{median}\\rvert}{1.4826 \\cdot \\text{MAD}}.$$\n\nThe factor $1.4826$ makes sure that the spread equals the standard deviation for a bell curve. A usual limit is $3.5$. It works even if nearly half of the values are garbage."}},
            {"id": "u-viz-mask", "type": "visualizer", "title": "It can never reach 3",
             "data": {"lens": "function-plot", "visualizerData": {
                 "x": {"min": 6, "max": 60, "label": "the sixth reading"}, "y": {"min": 0, "max": 10, "label": "score"},
                 "params": [{"name": "v", "min": 6, "max": 60, "step": 1, "value": 20, "label": "the sixth reading"}],
                 "functions": [{"expr": "(x - (24 + x)/6)/sqrt((118 + x^2)/6 - ((24 + x)/6)^2)", "label": "ordinary z-score", "color": ORANGE},
                               {"expr": "(x - 5)/1.4826", "label": "robust score", "color": PURPLE}, {"expr": "3", "label": "limit 3", "color": GREY, "dashed": True}],
                 "points": [{"x": "v", "y": "(v - (24 + v)/6)/sqrt((118 + v^2)/6 - ((24 + v)/6)^2)", "label": "z", "color": ORANGE}, {"x": "v", "y": "(v - 5)/1.4826", "label": "robust", "color": PURPLE}],
                 "instructions": "The other five readings are 4, 4, 5, 5 and 6. Move the sixth one to 60: the ordinary score gets stuck at about $2.2$. With six values, it can *never* get above $\\sqrt5 \\approx 2.24$, no matter how wrong the reading is! The robust score rises straight up and leaves the picture."}}},
            {"id": "u-prediction", "type": "prediction-prompt",
             "content": "A detector finds 90% of all faults, and rings falsely in only 1% of the normal cases. Out of 10,000 readings, 10 are real faults. An alarm rings. How probable is a real fault?",
             "data": {"options": ["About 90%", "About 99%", "About 50%", "About 8%"], "answer": "About 8%.",
                      "explanation": "Real alarms: 9. False alarms: 1% of 9,990, so about 100. So only $\\frac{9}{109} \\approx 8\\%$ are right. Rare things are hard to detect, because the few false alarms from the huge normal crowd add up. It's Bayes' rule again (A5, B1.6)."}},
            {"id": "u-viz-base", "type": "visualizer", "title": "Why rare things cause so many false alarms",
             "data": {"lens": "function-plot", "visualizerData": {
                 "x": {"min": 0.0001, "max": 0.1, "label": "share of real faults"}, "y": {"min": 0, "max": 1.05, "label": "share of alarms that are right"},
                 "params": [{"name": "r", "min": 0.1, "max": 1, "step": 0.05, "value": 0.9, "label": "faults found"}, {"name": "f", "min": 0.001, "max": 0.05, "step": 0.001, "value": 0.01, "label": "false alarm rate"},
                            {"name": "p", "min": 0.001, "max": 0.1, "step": 0.001, "value": 0.001, "label": "share of real faults"}],
                 "functions": [{"expr": "r*x/(r*x + f*(1 - x))", "label": "precision", "color": PURPLE}],
                 "points": [{"x": "p", "y": "r*p/(r*p + f*(1 - p))", "label": "you", "color": ORANGE}],
                 "instructions": "At the start, one of 1,000 readings is a real fault, and only 8% of the alarms are right. First raise the share of faults found to 1: that hardly helps. Then lower the false alarm rate to $0.001$: the precision jumps to nearly 50%. With rare events, fewer false alarms are worth more than a few more hits."}}},
            {"id": "u-fill", "type": "fill-step", "title": "Your turn: how many alarms?",
             "data": {"steps": [
                 {"content": "A sensor sends 100,000 readings. 20 are real faults. The detector finds 15 of them, and rings falsely 85 times."},
                 {"blank": True, "prompt": "It rings this many times in total: $\\;?$", "format": "numeric", "answer": "100"},
                 {"blank": True, "prompt": "The share of alarms that are right (precision) is $\\;?$", "format": "numeric", "answer": "0.15", "tolerance": 0.001},
                 {"blank": True, "prompt": "The share of faults that were found (recall) is $\\;?$", "format": "numeric", "answer": "0.75", "tolerance": 0.001}],
                 "explanation": "Accuracy would be useless here: a detector that never rings is right in 99.98% of the cases."}},
            {"id": "u-maha", "type": "callout", "data": {"variant": "theorem", "label": "Several numbers: the relationship counts",
             "body": "The motor of the fridge works harder when it gets warmer inside. Both features are strongly related ($\\rho = 0.9$). Two readings, in standard deviations from the mean:\n\n- A: $(2,\\; 2)$. Rather warm, and the motor is working hard. That fits together.\n- B: $(1.2,\\; -1.2)$. A little warm, but the motor is hardly working.\n\nEach feature of B is harmless on its own. Together, they're alarming! The **[[Mahalanobis distance]]** sees that:\n\n$$d = \\sqrt{(\\mathbf{x} - \\boldsymbol\\mu)^T\\,\\Sigma^{-1}(\\mathbf{x} - \\boldsymbol\\mu)}.$$\n\nIt gives $2.1$ for A, and $5.4$ for B.",
             "proof": "Turn to the principal components (B5.3). There, the features are independent, with the variances $1 + \\rho = 1.9$ and $1 - \\rho = 0.1$. A lies on the first axis: $\\frac{8}{1.9} \\approx 4.2$, root $2.05$. B lies on the second one: $\\frac{2.88}{0.1} = 28.8$, root $5.37$. So a small step in a direction in which nothing ever happens counts a lot."}},
            {"id": "u-viz-maha", "type": "visualizer", "title": "The border of the normal",
             "data": {"lens": "function-plot", "visualizerData": {
                 "x": {"min": -4, "max": 4, "label": "temperature (in standard deviations)"}, "y": {"min": -4, "max": 4, "label": "power of the motor"},
                 "params": [{"name": "r", "min": 0, "max": 0.95, "step": 0.05, "value": 0.9, "label": "relationship of the two"}, {"name": "d", "min": 0.5, "max": 3.5, "step": 0.1, "value": 3, "label": "limit"}],
                 "functions": [{"expr": "r*x + sqrt((1 - r^2)*(d^2 - x^2))", "label": "border of the normal", "color": PURPLE}, {"expr": "r*x - sqrt((1 - r^2)*(d^2 - x^2))", "label": "border of the normal", "color": PURPLE}],
                 "points": [{"x": "2", "y": "2", "label": "A", "color": BLUE}, {"x": "1.2", "y": "0-1.2", "label": "B", "color": ORANGE}],
                 "instructions": "Inside the ellipse, everything counts as normal. A (blue) is further from the middle, but it's inside. B (orange) is closer, but outside! Now lower the relationship to 0: the ellipse becomes a circle, and B is suddenly harmless. The strangeness of B comes only from the *combination*."}}},
            {"id": "u-dens", "type": "callout", "data": {"variant": "definition", "label": "Where hardly anyone lives",
             "body": "The Mahalanobis distance assumes *one* cloud in the shape of a bell. For several clouds or strange shapes, estimate the **density**: how crowded is it around this example?\n\n- **Gaussian mixture** (B5.2): report examples with a tiny density.\n- **Neighbours** (B3.1): how far is the $k$-th nearest neighbour? Far means lonely.\n- **LOF** (*local outlier factor*): compares the crowd around you with the crowd around your neighbours. A distance that's normal in a village would be strange in the city centre.\n- **Reconstruction** (B5.3): what PCA or an autoencoder can only rebuild badly doesn't follow the usual pattern."}},
            {"id": "u-iso", "type": "callout", "data": {"variant": "key-idea", "label": "Isolation forest: cut until you're alone",
             "body": "A wonderfully simple idea turns the question around. Don't ask what's normal. Ask: **how easily can this example be separated from the others?**\n\nCut the data at completely random places: a random feature, a random threshold. Continue until the example is alone. A strange example stands apart and is alone after *few* cuts. A normal one is in the middle of the crowd and needs *many*.\n\nFor 4, 4, 5, 5, 6 and 50, a random cut between 4 and 50 isolates the 50 at once with a probability of $\\frac{44}{46} \\approx 96\\%$!\n\nThe **[[isolation forest]]** averages the number of cuts over 100 such random trees. It's fast, needs no scaling and no distances, and each tree only needs about 256 examples."}},
            {"id": "u-viz-iso", "type": "visualizer", "title": "From the number of cuts to a score",
             "data": {"lens": "function-plot", "visualizerData": {
                 "x": {"min": 0, "max": 20, "label": "average number of cuts"}, "y": {"min": 0, "max": 1.05, "label": "score"},
                 "params": [{"name": "h", "min": 1, "max": 20, "step": 0.5, "value": 4, "label": "cuts for this example"}],
                 "functions": [{"expr": "2^(0 - x/10.24)", "label": "score", "color": PURPLE}, {"expr": "0.5", "label": "as usual", "color": GREY, "dashed": True}],
                 "points": [{"x": "h", "y": "2^(0 - h/10.24)", "label": "example", "color": ORANGE}],
                 "instructions": "The score is $2^{-h/c}$. $c$ is the usual number of cuts: about $10.2$ for 256 examples. If an example needs exactly as many, it gets $0.5$. With only 3 cuts, it's $0.82$: very suspicious. A long way gives a score well below $0.5$: completely normal."}}},
            {"id": "u-thr", "type": "callout", "data": {"variant": "definition", "label": "When should it ring?",
             "body": "A score isn't a decision yet. Three ways to a threshold:\n\n- **By the work:** \"We can check 20 cases per day.\" Then report the 20 highest scores.\n- **By false alarms:** choose the threshold so that only 0.1% of the *normal* data is above it (a quantile).\n- **By cost:** if you have some labelled cases, compare what a missed fault costs with what a false alarm costs (B1.6).\n\nAnd reduce false alarms with common sense: ring only if several readings in a row are strange. Show *why* it rang. And let people mark false alarms, so that you can learn from them."}},
            {"id": "u-viz-thr", "type": "visualizer", "title": "Few faults, many normal readings",
             "data": {"lens": "threshold-slider", "visualizerData": {"scores": {"generate": {"nPos": 8, "nNeg": 250, "separation": 2.4, "seed": 3}}, "threshold": 0.5, "show": ["histogram", "confusion", "metrics"]}}},
            {"id": "u-counter", "type": "counterexample", "title": "Strange isn't the same as bad",
             "meta": {"misconception": "What the anomaly detector reports is an error, so I delete it automatically.",
                      "correction": "It only says \"unusual\". The report can be an error, a fraud, or the best news of the year: a new regular customer who orders for his whole office, for example. The hole in the ozone layer is a famous warning: in the 1980s, the software for the satellite data had marked the extremely low values as suspicious, and at first, nobody looked into them properly. So: first look, then decide. Delete only what's demonstrably impossible, such as minus 300 degrees."}},
            {"id": "u-qc", "type": "quick-check",
             "data": {"question": "The median is 20, and $1.4826 \\cdot \\text{MAD} = 2$. What's the robust score of the value 30?", "format": "numeric", "answer": "5", "tolerance": 0.001, "explanation": "$\\frac{30 - 20}{2} = 5$. Above $3.5$: suspicious."}},
            {"id": "u-table", "type": "comparison", "title": "Which method, and when?",
             "data": {"headers": ["", "Good for", "Weakness"],
                      "items": [["Robust z-score", "one feature, simple to explain", "misses strange combinations"],
                                ["Mahalanobis", "related features, one cloud", "needs a bell-like shape"],
                                ["Mixture, neighbours, LOF", "several clouds, any shape", "slow, many features are difficult"],
                                ["Isolation forest", "many examples, a first attempt", "cuts only parallel to the axes"],
                                ["Autoencoder", "images, sound, long signals", "needs much data and care"]]}},
            {"id": "u-pitfall-train", "type": "pitfall",
             "meta": {"misconception": "I train my detector on all the data of last year.",
                      "correction": "If there were faults in it, the detector learns them as part of the normal state. If you can, train on a period that's known to be clean (**[[novelty detection]]**). If you can't, use robust methods, and look at the most suspicious training examples by hand. And remember that \"normal\" changes: in summer, the fridge behaves differently than in winter. So update the detector regularly."}},
            {"id": "u-pitfall-context", "type": "pitfall",
             "meta": {"misconception": "30 degrees outside is a normal temperature, so there's never a reason for an alarm.",
                      "correction": "In May, yes. In January, it would be a sensation! Many anomalies are only strange *in their context*: the time of day, the season, the place. So compare with the same hour of the same weekday, or predict the expected value with a model and look at the *difference*. Then the simple methods work again, on the residuals."}},
            {"id": "u-deeper", "type": "go-deeper", "title": "Where the usual number of cuts comes from",
             "content": "**The formula.** For $n$ examples, a random search tree needs on average\n\n$$c(n) = 2H_{n-1} - \\frac{2(n-1)}{n}, \\qquad H_m = 1 + \\tfrac12 + \\dots + \\tfrac1m$$\n\nsteps for an unsuccessful search. For $n = 256$, that's about $10.2$. Dividing by it makes scores from differently sized samples comparable. Liu, Ting and Zhou presented the isolation forest in 2008.\n\n**Why so few examples per tree?** With small samples, dense groups of outliers get thinner, and normal examples don't get so close to them. So 256 often work *better* than all of them. The trees are cut off at the depth $\\log_2 256 = 8$, because we're only interested in short paths anyway.\n\n**A weakness.** The cuts are parallel to the axes. So the method hardly notices examples such as B above, which lie *between* the axes, off the diagonal. You'll see this in the Apply stage. *Extended isolation forests* cut in slanted directions. Rotating the data with PCA first also helps.\n\n**One-class SVM.** It draws a border around the normal data with a kernel (B3.4). The parameter $\\nu$ limits the share of training examples outside. Works well with little, clean data.\n\n**How do you compare detectors without labels?** Honestly: only badly. Collect at least a few dozen real cases, or insert artificial faults of the kinds that you fear. Then use precision and recall, and not the accuracy.",
             "data": {"level": "advanced"}},
            {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
             "content": "**Payments.** A card is used in Mumbai at 10 o'clock and in Lisbon at 11. Neither purchase is strange, but the combination is impossible. Banks usually combine a classifier for known tricks with anomaly detection for new ones.\n\n**Machines.** Vibration, temperature and current reveal weeks in advance that a bearing is wearing out. Repairing it on a quiet Sunday is much cheaper than a breakdown on Monday.\n\n**Computer networks.** Somebody who never works at night suddenly copies 50 gigabytes at 3 a.m.\n\n**Checking your own data.** Before every training run: which rows are the strangest? In five minutes, you'll find typing errors, wrong units and duplicated tables. This is probably the most useful application for you.\n\n**Watching a model at work.** Do the inputs today still look like the training data? If many are \"strange\", the world has changed, and the model needs new data.\n\n**Knowing one's limits.** A classifier for cats and dogs should say \"I don't know\" to a photo of a car. This is called *out-of-distribution detection*, and it's the same question as here."},
            {"id": "u-summary", "type": "summary", "data": {"points": [
                "Anomaly detection learns what's normal, and reports what doesn't fit.",
                "Extreme values distort the mean and the standard deviation. Use the median and the MAD.",
                "Two harmless values can be alarming together. The Mahalanobis distance sees that.",
                "An isolation forest finds strange examples because they're alone after few random cuts.",
                "With rare events, most alarms are false, even with a good detector.",
                "Choose the threshold by work, false alarms or cost.",
                "Strange isn't the same as wrong. Look first, then decide."],
                "formulas": ["\\frac{\\lvert x - \\text{median}\\rvert}{1.4826 \\cdot \\text{MAD}}", "\\sqrt{(\\mathbf{x} - \\boldsymbol\\mu)^T\\Sigma^{-1}(\\mathbf{x} - \\boldsymbol\\mu)}",
                             "s = 2^{-h/c(n)}", "\\frac{\\text{real alarms}}{\\text{all alarms}}"]}},
        ]},
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Unmask the outlier",
                 "data": {"code": TRACE_CODE, "trace": TRACE, "predict": [{"atStep": 4, "variable": "spread", "answer": "1.48"}, {"atStep": 5, "variable": "strange", "answer": "[50]"}]}},
                {"id": "r-code-mask", "type": "runnable-code", "title": "Three broken readings hide each other",
                 "data": {"code": CODE_MASK, "editable": True, "packages": [], "expectedOutput": OUT_MASK}},
                {"id": "r-code-iso", "type": "runnable-code", "title": "How many cuts until you're alone?",
                 "data": {"code": CODE_ISO, "editable": True, "packages": [], "expectedOutput": OUT_ISO}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["Our detector rings falsely in only 1% of the normal cases.", "It finds 95% of the real faults.", "So if it rings, it's a real fault with a probability of 99%.", "We therefore stop the machine automatically at each alarm."],
                          "errorLine": 2, "explanation": "The share of real faults is missing. If only 1 of 1,000 readings is a fault, then only about 9% of the alarms are right: $\\frac{0.95}{0.95 + 9.99}$."}},
                {"id": "r-matching", "type": "matching", "title": "Match the case to the method",
                 "data": {"left": ["One sensor, a few broken values", "Two strongly related features", "Millions of rows, many features, a first look", "30 degrees in January", "We can check 20 cases per day"],
                          "right": ["Median and MAD", "Mahalanobis distance", "Isolation forest", "Compare with the season", "Report the 20 highest scores"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]], "explanation": "First ask what \"strange\" means in your case. Then the method is often clear."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Why not mean and standard deviation?", "back": "Outliers shift both, and so hide themselves."},
                     {"front": "What's the MAD?", "back": "The median of the distances to the median."},
                     {"front": "What does the Mahalanobis distance consider?", "back": "The spread of the features and their relationships."},
                     {"front": "Idea of the isolation forest", "back": "Strange examples are alone after a few random cuts."},
                     {"front": "Isolation score 0.5", "back": "Needs about as many cuts as usual: normal."},
                     {"front": "Why are most alarms false?", "back": "Real faults are rare, and the normal crowd is huge."},
                     {"front": "Novelty detection", "back": "Train on clean data, then check new examples."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain to Meena why her fridge alarm was useless although it noticed the fault, and what she should change.", "minChars": 80,
                          "modelAnswer": "The alarm rang so often without a reason that nobody took it seriously any more. Real faults are rare, so even a small rate of false alarms means that nearly every beep is wrong. She should set the limit higher or let it beep only if the temperature stays high for several minutes. And it should watch the motor as well, because \"warm and a lazy motor\" is a much clearer sign than the temperature alone.",
                          "rubric": ["Too many false alarms make people ignore it", "Faults are rare, so false alarms dominate", "A better threshold, several readings, or a combination of features"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Daily sales: 100, 104, 98, 102, 96, 240, 101. Compute the median, the MAD and the robust score of the 240. Would you delete this day?",
                 "solution": "Sorted: 96, 98, 100, 101, 102, 104, 240. The median is 101. Distances: 5, 3, 1, 0, 1, 3, 139; sorted 0, 1, 1, 3, 3, 5, 139, so the MAD is 3. Score: $\\frac{139}{1.4826 \\cdot 3} \\approx 31$. Extremely unusual! But don't delete it before you've asked: perhaps it was a festival. Then it's not an error, but valuable information for next year. If it was a typing error (24.0? 140?), correct it."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "Your detector checks one million payments per day. About 200 are fraudulent. The team can check 500 cases per day. Which target do you set for the false alarm rate, and how do you choose the threshold?",
                 "solution": "At most 500 alarms per day, of which hopefully 100 to 150 are real. So there may be about 400 false alarms among 999,800 normal payments: a rate of 0.04%! \"1% false alarms\" would mean 10,000 cases per day. The simplest threshold: each day, take the 500 highest scores. Measure how many of them are really fraud, and use these checked cases as labels: soon you'll have enough for a classifier that sorts the suspicious cases better."},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "Two standardized features have the correlation $0.8$. Compute the Mahalanobis distance of $(2, 2)$ and of $(1, -1)$. Use $d^2 = \\frac{x^2 - 2\\rho xy + y^2}{1 - \\rho^2}$.",
                 "solution": "$(2, 2)$: $\\frac{4 - 6.4 + 4}{0.36} = \\frac{1.6}{0.36} \\approx 4.44$, so $d \\approx 2.11$. $(1, -1)$: $\\frac{1 + 1.6 + 1}{0.36} = 10$, so $d \\approx 3.16$. The second point is only half as far from the middle, but it's stranger, because the two features usually move in the same direction."},
            ],
        },
        "practice": {"tabs": {
            "math": {"questions": [
                {"id": "pm-1", "type": "math-numerical", "question": "What's the MAD of 4, 4, 5, 5, 6 and 50 (without the factor $1.4826$)?", "answer": "1", "tolerance": 0.001, "hint": "Distances from the median 5: 1, 1, 0, 0, 1, 45."},
                {"id": "pm-2", "type": "math-numerical", "question": "A sensor sends 100,000 normal readings. The false alarm rate is 1%. How many false alarms are there?", "answer": "1000", "tolerance": 0.5, "hint": "$0.01 \\cdot 100000$"},
                {"id": "pm-3", "type": "math-numerical", "question": "Isolation forest: an example needs 10 cuts on average, and the usual number is $c = 5$. What's its score?", "answer": "0.25", "tolerance": 0.001, "hint": "$2^{-10/5}$"},
                {"id": "pm-4", "type": "math-numerical", "question": "What's the usual number of cuts $c(3) = 2(1 + \\frac12) - \\frac{2 \\cdot 2}{3}$? (3 decimals)", "answer": "1.667", "tolerance": 0.001, "hint": "$3 - 1.333$"},
                {"id": "pm-5", "type": "math-numerical", "question": "At which depth is a tree cut off if each tree gets 256 examples?", "answer": "8", "tolerance": 0.001, "hint": "$\\log_2 256$"},
            ]},
            "coding": {"questions": [
                {"id": "pc-1", "type": "code-completion", "instruction": "Write `strange(values, limit)`: all the values whose robust score (median and MAD, factor 1.4826) is above `limit`, in the original order.",
                 "initialCode": "from statistics import median\n\ndef strange(values, limit):\n    # TODO\n    pass\n\nprint(strange([4, 4, 5, 5, 6, 50], 3.5))",
                 "solution": "from statistics import median\n\ndef strange(values, limit):\n    middle = median(values)\n    spread = 1.4826 * median(abs(v - middle) for v in values)\n    return [v for v in values if abs(v - middle) / spread > limit]\n\nprint(strange([4, 4, 5, 5, 6, 50], 3.5))",
                 "expected": "[50]",
                 "tests": "assert strange([4, 4, 5, 5, 6, 50], 3.5) == [50]\nassert strange([-90, 4, 5, 6, 5, 4, 80, 6], 3.5) == [-90, 80], 'strange values can also be too small'\nassert strange([1, 2, 3, 4, 5], 1.3) == [1, 5], 'the MAD is 1 here, so the scores of the edges are 1.35'",
                 "hints": ["Two medians: first of the values, then of the distances."]},
                {"id": "pc-2", "type": "code-completion", "instruction": "Write `right_alarms(found, false_rate, share)`: the share of alarms that are right. `found` is the share of faults found, `false_rate` the share of normal cases with an alarm, and `share` the share of faults in all cases. Round to 3 decimals.",
                 "initialCode": "def right_alarms(found, false_rate, share):\n    # TODO\n    pass\n\nprint(right_alarms(0.9, 0.01, 0.001))",
                 "solution": "def right_alarms(found, false_rate, share):\n    real = found * share\n    false = false_rate * (1 - share)\n    return round(real / (real + false), 3)\n\nprint(right_alarms(0.9, 0.01, 0.001))",
                 "expected": "0.083",
                 "tests": "assert right_alarms(0.9, 0.01, 0.001) == 0.083\nassert right_alarms(0.9, 0.01, 0.5) == 0.989, 'with frequent faults, the same detector is excellent'\nassert right_alarms(1, 0, 0.001) == 1\nassert right_alarms(0.5, 0.5, 0.2) == 0.2, 'a detector that guesses'",
                 "hints": ["Bayes' rule: real alarms divided by all alarms."]},
            ]},
            "concept": {"questions": [
                {"id": "pcon-1", "question": "Why does an isolation forest use random cuts and not the best ones?",
                 "options": ["Because it has no computing power", "Because the best cuts need scaling", "Because there's no target; and random cuts already isolate strange examples quickly", "So that the result is different each time"], "correctAnswer": 2, "explanation": "Without labels, there's no \"best\" question."},
                {"id": "pcon-2", "question": "You have 50,000 labelled cases, 6,000 of them fraud. What do you use?",
                 "options": ["A classifier such as gradient boosting", "Only the z-score", "An isolation forest without labels", "k-means"], "correctAnswer": 0, "explanation": "With enough labels, supervised learning is nearly always better. Anomaly detection can still help to find *new* tricks."},
                {"id": "pcon-3", "question": "The alarm rings 200 times a day, and nearly always for nothing. What's the greatest danger?",
                 "options": ["The computer gets slow", "The threshold rises by itself", "The data gets lost", "People ignore it, even when it's right"], "correctAnswer": 3, "explanation": "That's exactly what happened to Meena's milk."},
            ]},
        }},
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory", "question": "Which statements are true? Select all.",
             "options": ["The median hardly reacts to a few extreme values", "Every anomaly is an error", "An isolation forest gives strange examples short paths", "Accuracy is the best measure for rare faults", "Two harmless values can be strange in combination"],
             "correctAnswer": [0, 2, 4], "explanation": "Strange can also be good or simply new, and with rare faults, a detector that never rings has an excellent accuracy."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical", "question": "The mean is 5, and the standard deviation 2. What's the z-score of the value 11?", "correctAnswer": "3", "tolerance": 0.001, "explanation": "$\\frac{11 - 5}{2} = 3$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory", "question": "A detector with 1% false alarms is right with 99% of its alarms.", "options": ["True", "False"], "correctAnswer": 1, "explanation": "False: it depends on how frequent real faults are. With rare faults, most alarms are false."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical", "question": "A detector rings 90 times. 9 of the alarms are real faults. What share of the alarms is right?", "correctAnswer": "0.1", "tolerance": 0.001, "explanation": "$\\frac{9}{90} = 0.1$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition", "question": "Why can an extreme outlier have a small ordinary z-score?",
             "options": ["Because the median is used", "Because the values are sorted", "Because z-scores are always below 2", "Because it raises the mean and the standard deviation itself"], "correctAnswer": 3, "explanation": "It hides behind its own effect. This is called *masking*."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical", "question": "Isolation forest: an example needs exactly as many cuts as usual ($h = c$). What's its score?", "correctAnswer": "0.5", "tolerance": 0.001, "explanation": "$2^{-1} = 0.5$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding", "question": "This detector never reports anything in new data, although a sensor is broken. Why?",
             "code": "mean, std = new.mean(), new.std()\nalarm = np.abs(new - mean) / std > 3",
             "options": ["`np.abs` is wrong", "The normal state is computed from the new data, including the broken values; use clean training data or median and MAD", "The limit must be negative", "`std` must be squared"], "correctAnswer": 1,
             "explanation": "If the sensor is always broken in the new data, its broken values even count as the mean."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical", "question": "The three strangest rows in your training data have an age of 999. What do you do?",
             "options": ["Nothing, the model will learn it", "Delete all the rows with an age above 60", "Find out what 999 means (probably \"unknown\"), and treat it as a missing value", "Multiply the age by 0.1"], "correctAnswer": 2, "explanation": "Such special codes are very common. Anomaly detection finds them in seconds."},
            {"id": "q9", "type": "ordering", "dimension": "Practical", "question": "Order the steps for an anomaly detector.",
             "items": ["Choose the threshold by false alarms or by the work", "Collect data from a normal period", "Look at the alarms, and collect feedback", "Train a method that gives scores"],
             "correctAnswer": [1, 3, 0, 2], "explanation": "Normal data, score, threshold, feedback."},
            {"id": "q10", "type": "interview", "dimension": "Intuition", "question": "An interviewer asks: *\"How would you detect anomalies in sensor data without labels?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Describe the normal state with clean or robust statistics, or a density model, and take relationships and context (time, season) into account",
                               "For many features, use an isolation forest: random cuts isolate strange examples quickly, and the average path gives a score",
                               "Choose the threshold by false alarms, capacity or cost, because faults are rare; have people check the alarms, and use their feedback"],
             "explanation": "Normal state, method, threshold and feedback."},
        ]},
        "apply": {
            "instruction": "**Save the milk!** Build three detectors for Meena's fridge and let them compete. The fridge sends its temperature and the power of the motor. There are two kinds of faults: the door was left open (very warm), and a *weak motor* (only a little warm, but the motor hardly works).\n\n1. `robust_z` and `mahalanobis`: distances from the normal state.\n2. `average_path` and `grow`: random trees that isolate.\n3. `isolation_scores`, `threshold_for` and `report`: scores, a threshold, and an honest result.\n\nAll three get the same limit: 0.2% false alarms. Who finds the open door, and who finds the weak motor? Why does the winner win here, and when would another one be better? Then change the threshold to 1% and look at the last column.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Distance from normal", "description": "Robust, and with relationships.", "tests": M1_TESTS},
                {"id": "m2", "title": "Random cuts", "description": "Trees without a target.", "tests": M2_TESTS},
                {"id": "m3", "title": "When does it ring?", "description": "Scores, threshold and report.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
assert close(139 / (1.4826 * 3), 31.25, 0.01) and close(math.sqrt(1.6 / 0.36), 2.11, 0.005) and close(0.95 / (0.95 + 9.99), 0.087)
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], (_q["id"], run(_q["solution"]))

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
