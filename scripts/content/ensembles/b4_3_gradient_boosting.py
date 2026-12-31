"""
Generates B4.3 "Gradient Boosting" (topics as in ISLP Ch. 8 and Géron Ch. 7, written in our own words).

The default settings named in the lesson were checked with xgboost 3.5, lightgbm 4.7 and scikit-learn 1.9.

Run from the repo root:
    python3 scripts/content/ensembles/b4_3_gradient_boosting.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "ensembles", "chapters", "03-gradient-boosting.json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


_ns = {}
_sol = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "03-gradient-boosting.apply.py"), encoding="utf-8").read()
exec(_sol, _ns)
GIVEN = _sol[_sol.index("import numpy"):_sol.index("# ---- Solution ----")].rstrip()

# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
close = lambda a, b, tol=5e-4: abs(a - b) < tol
Y4 = [10, 14, 26, 30]


def one_round(F, rate):
    """Best single cut on the residuals of the four days. Returns (cut, new predictions, residuals before)."""
    r = [y - f for y, f in zip(Y4, F)]
    def after(k):
        a, b = sum(r[:k]) / k, sum(r[k:]) / (4 - k)
        return sum((v - a) ** 2 for v in r[:k]) + sum((v - b) ** 2 for v in r[k:]), a, b
    k = min((1, 2, 3), key=lambda k: after(k)[0])
    _, a, b = after(k)
    return k, [f + rate * (a if i < k else b) for i, f in enumerate(F)], r


mse = lambda F: sum((y - f) ** 2 for y, f in zip(Y4, F)) / 4
F0 = [20] * 4
k1, F1, r0 = one_round(F0, 0.5)
k2, F2, r1 = one_round(F1, 0.5)
assert sum(Y4) / 4 == 20 and (k1, r0, F1) == (2, [-10, -6, 6, 10], [16, 16, 24, 24])
assert (k2, r1, F2) == (2, [-6, -2, 2, 6], [14, 14, 26, 26]) and [mse(F) for F in (F0, F1, F2)] == [68, 20, 8]
assert close(0.9**10, 0.349) and close(0.9**22, 0.098) and 30 + 0.1 * 50 == 35 and 25 + 0.2 * 10 == 27 and 100 + 0.1 * 40 == 104
assert 16 * 0.5**2 == 4 and (6 + 10) / (2 + 2) == 4 and (6 + 10) / 2 == 8 and close((6 + 10) / (2 + 1), 5.333)
assert close(math.log(4), 1.386) and (10 + 20 + 60) / 3 == 30


def weather(n, rng):
    """The same data as in the Apply demo: cups sold, depending on 5 of 10 features, with chance (standard deviation 2)."""
    X = rng.random((n, 10))
    y = 10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.5) ** 2 + 10 * X[:, 3] + 5 * X[:, 4]
    return X, 20 + y + rng.normal(0, 2, n)


ROUNDS = [1, 3, 10, 30, 100, 300, 1000]


def curves(rate, runs=4):
    rng, total = np.random.default_rng(6), np.zeros((2, len(ROUNDS)))
    for _ in range(runs):
        (X, y), (V, v) = weather(200, rng), weather(1000, rng)
        model = _ns["boost"](X, y, ROUNDS[-1], rate, 3)
        a, b = _ns["staged_rmse"](model, X, y), _ns["staged_rmse"](model, V, v)
        total += [[a[r - 1] for r in ROUNDS], [b[r - 1] for r in ROUNDS]]
    return [[round(float(e), 2) for e in row] for row in total / runs]


FAST, SLOW = curves(1.0), curves(0.1)
print("rate 1  ", FAST, "\nrate 0.1", SLOW)
assert min(SLOW[1]) < min(FAST[1]) - 0.3

TRACE_CODE = """target = [10, 14, 26, 30]
prediction = [20, 20, 20, 20]
residual = [t - p for t, p in zip(target, prediction)]
left = round((residual[0] + residual[1]) / 2)
right = round((residual[2] + residual[3]) / 2)
rate = 0.5
prediction = [20 + rate * left] * 2 + [20 + rate * right] * 2
residual = [t - p for t, p in zip(target, prediction)]
error = sum(r * r for r in residual) / 4"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {x: (list(c) if isinstance(c, list) else c) for x, c in ns.items() if x != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[3]["vars"]["left"] == -8 and TRACE[7]["vars"]["residual"] == [-6, -2, 2, 6] and TRACE[8]["vars"]["error"] == 20
for step, note in zip(TRACE, [
        "Cups sold on four days, from cool to hot.",
        "Start: the mean for every day.",
        "What's missing? Too much on cool days, too little on hot ones.",
        "The stump cuts in the middle. The mean of the two residuals on the left...",
        "...and on the right.",
        "We only go half of the way.",
        "Add the correction to the prediction.",
        "The new residuals are smaller. They are the target of the next tree.",
        "The mean squared error has fallen from 68 to 20."]):
    step["note"] = note

CODE_HAND = """cups = [10, 14, 26, 30]                  # four days, from cool to hot
prediction = [sum(cups) / 4] * 4
rate = 0.5

def best_cut(r):                         # a stump: the cut with the smallest squared error
    options = []
    for k in (1, 2, 3):
        a, b = sum(r[:k]) / k, sum(r[k:]) / (4 - k)
        options.append((sum((v - a) ** 2 for v in r[:k]) + sum((v - b) ** 2 for v in r[k:]), k, a, b))
    return min(options)[1:]

print('round   residuals                       tree says        error afterwards')
for step in range(1, 7):
    residual = [y - p for y, p in zip(cups, prediction)]
    k, a, b = best_cut(residual)
    prediction = [p + rate * (a if i < k else b) for i, p in enumerate(prediction)]
    error = sum((y - p) ** 2 for y, p in zip(cups, prediction)) / 4
    shown = ' '.join(f'{r:6.2f}' for r in residual)
    print(f'{step:>5}   {shown}   {k} days {a:+.2f}, {4 - k} days {b:+.2f}   {error:.2f}')"""

CODE_RATE = """import math, random
random.seed(5)

def days(n):
    x = sorted(random.uniform(0, 10) for _ in range(n))
    return x, [20 + 8 * math.sin(v) + random.gauss(0, 3) for v in x]

def stump(x, r):                         # x is sorted, so one pass is enough
    best, left, total, n = (-1,), 0, sum(r), len(r)
    for k in range(1, n):
        left += r[k - 1]
        gain = left ** 2 / k + (total - left) ** 2 / (n - k)
        if gain > best[0]:
            best = (gain, (x[k - 1] + x[k]) / 2, left / k, (total - left) / (n - k))
    return best[1:]

(x, y), (xv, yv) = days(80), days(400)
print('rate   best number of trees   validation error   error after 2000 trees')
for rate in [1, 0.3, 0.1, 0.03]:
    f, fv, errors = [sum(y) / 80] * 80, [sum(y) / 80] * 400, []
    for _ in range(2000):
        t, a, b = stump(x, [yi - fi for yi, fi in zip(y, f)])
        f = [fi + rate * (a if v <= t else b) for v, fi in zip(x, f)]
        fv = [fi + rate * (a if v <= t else b) for v, fi in zip(xv, fv)]
        errors.append(math.sqrt(sum((yi - fi) ** 2 for yi, fi in zip(yv, fv)) / 400))
    print(f'{rate:>4}   {errors.index(min(errors)) + 1:>20}   {min(errors):>16.3f}   {errors[-1]:>22.3f}')"""

OUT_HAND, OUT_RATE = run(CODE_HAND), run(CODE_RATE)
print(OUT_HAND, OUT_RATE, sep="\n")
_t = [[float(v) for v in line.split()] for line in OUT_RATE.split("\n")[1:]]
assert max(r[2] for r in _t) - min(r[2] for r in _t) < 0.05 and _t[0][3] > _t[-1][3] + 0.8

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = GIVEN + '''


# ---- Your part ----
def boost(X, y, rounds, rate, depth):
    # TODO: start with the mean of y. In each round: fit_tree to the residuals y - F,
    # and add rate * (its predictions) to F.
    # Return {"start": first prediction, "rate": rate, "trees": list of all trees}
    pass


def score(model, X, rounds=None):
    # TODO: start + rate * (sum of the tree predictions). With a number for rounds, use only the first trees.
    pass


def staged_rmse(model, X, y):
    # TODO: a list: the root mean squared error with the first 1, 2, 3, ... trees.
    # Update F tree by tree, and don't start from the beginning each time.
    pass


def stop_early(errors, patience):
    # TODO: go through the validation errors. Remember the best one so far.
    # Stop as soon as there was no improvement for "patience" rounds. Return the best number of trees (counted from 1).
    pass


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def boost_classes(X, y, rounds, rate, depth):
    # TODO: classification (y is 0 or 1). F is now the log-odds.
    # Start: ln(p / (1 - p)) with p = share of ones. Residuals: y - sigmoid(F). Everything else as in boost.
    pass


def probability(model, X):
    # TODO: the probability of class 1
    pass


def weather(n, rng):
    X = rng.random((n, 10))                                 # 10 features, only the first 5 matter
    cups = 10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.5) ** 2 + 10 * X[:, 3] + 5 * X[:, 4]
    return X, 20 + cups + rng.normal(0, 2, n)               # nobody can predict the last part: RMSE about 2


rng = np.random.default_rng(0)
(X, y), (X_val, y_val), (X_test, y_test) = weather(300, rng), weather(300, rng), weather(1000, rng)
rmse = lambda p: np.sqrt(np.mean((y_test - p) ** 2))
if boost(X, y, 1, 0.1, 3) is not None:
    print("always the mean:      ", rmse(y.mean()).round(2))
    print("one tree, depth 5:    ", rmse(tree_predict(fit_tree(X, y, 5), X_test)).round(2))
    for rate in [1.0, 0.1]:
        model = boost(X, y, 400, rate, 3)
        best = stop_early(staged_rmse(model, X_val, y_val), 30)
        print(f"boosting, rate {rate}:    {rmse(score(model, X_test, best)):.2f}  with {best} trees")
    busy = lambda t: (t > 34).astype(int)                   # will it be a busy day?
    model = boost_classes(X, busy(y), 150, 0.3, 3)
    p = probability(model, X_test)
    print("busy day or not: accuracy", np.mean((p > 0.5) == busy(y_test)), " guessing the majority:", max(busy(y_test).mean(), 1 - busy(y_test).mean()).round(3))
'''
M1_TESTS = """import numpy as np
_X = np.arange(10.0).reshape(-1, 1)
_y = np.array([10.0] * 5 + [30] * 5)
_m = boost(_X, _y, 2, 0.5, 1)
assert _m is not None, 'boost returns nothing yet'
assert _m['start'] == 20 and _m['rate'] == 0.5 and len(_m['trees']) == 2, 'start with the mean of y'
assert np.allclose(_m['trees'][0][2:], [-10, 10]), 'the first tree must learn the residuals y - 20'
assert np.allclose(_m['trees'][1][2:], [-5, 5]), 'the second tree must learn what is STILL missing after half a step'
assert boost(np.arange(3.0).reshape(-1, 1), np.array([0.0, 0, 9]), 1, 0.5, 1)['start'] == 3, 'the mean, not the median'
_d = boost(np.arange(20.0).reshape(-1, 1), np.repeat([0.0, 1, 5, 9], 5), 1, 0.5, 2)['trees'][0]
assert isinstance(_d[2], tuple) and isinstance(_d[3], tuple), 'pass the depth on to fit_tree'
_s = score(_m, np.array([[0.0], [9.0]]))
assert _s is not None, 'score returns nothing yet'
assert np.allclose(_s, [12.5, 27.5]), 'start + rate * (sum of all trees)'
assert np.allclose(score(_m, np.array([[0.0], [9.0]]), 1), [15, 25]) and np.allclose(score(_m, _X, 0), 20), 'use only the first trees'"""
M2_TESTS = """import numpy as np
_r = np.random.default_rng(0)
_X = _r.random((120, 3))
_y = 5 * _X[:, 0] + 3 * _X[:, 1] ** 2 + _r.normal(0, 0.1, 120)
_m = boost(_X, _y, 30, 0.3, 2)
_e = staged_rmse(_m, _X, _y)
assert _e is not None, 'staged_rmse returns nothing yet'
assert len(_e) == 30 and all(b <= a + 1e-9 for a, b in zip(_e, _e[1:])), 'one value per tree. The training error must never rise'
for _k in (1, 7, 30):
    assert abs(_e[_k - 1] - np.sqrt(np.mean((_y - score(_m, _X, _k)) ** 2))) < 1e-9, 'the root of the mean squared error with the first k trees'
_E = [5, 4, 3, 3.5, 3.2, 2.9, 3.1]
assert stop_early(_E, 2) is not None, 'stop_early returns nothing yet'
assert stop_early(_E, 2) == 3, 'after 3 trees, there were 2 rounds without improvement: stop, and never see the 2.9'
assert stop_early(_E, 3) == 6 and stop_early([3, 2, 1], 5) == 3 and stop_early([1, 2, 3], 1) == 1
assert stop_early([2, 2, 2, 1], 2) == 1, 'an equal value is no improvement'"""
M3_TESTS = """import numpy as np
_X = np.arange(20.0).reshape(-1, 1)
_y = np.array([0] * 15 + [1] * 5)
_m = boost_classes(_X, _y, 1, 0.5, 1)
assert _m is not None, 'boost_classes returns nothing yet'
assert abs(_m['start'] - np.log(1 / 3)) < 1e-12, 'start with the log-odds ln(p / (1 - p)), here p = 0.25'
assert np.allclose(_m['trees'][0][2:], [-0.25, 0.75]), 'the first tree learns y - p: -0.25 and 0.75'
_p = probability(_m, np.array([[0.0], [19.0]]))
assert _p is not None, 'probability returns nothing yet'
assert np.allclose(_p, 1 / (1 + np.exp(-np.log(1 / 3) - 0.5 * np.array([-0.25, 0.75])))), 'the sigmoid of the score'
_m = boost_classes(_X, _y, 2, 0.5, 1)
assert np.allclose(_m['trees'][1][2:], [-_p[0], 1 - _p[1]]), 'compute new residuals y - sigmoid(F) in each round'
_r = np.random.default_rng(1)
_Q = _r.uniform(-1, 1, (300, 2))
_z = (_Q[:, 0] * _Q[:, 1] > 0).astype(int)
assert np.mean((probability(boost_classes(_Q, _z, 60, 0.5, 2), _Q) > 0.5) == _z) > 0.95"""
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, dict(_ns))
_demo = run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("def weather"):])
print(_demo)

SIDE = "(x - 2.5)/abs(x - 2.5)"

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "en-gradient-boosting",
    "slug": "03-gradient-boosting",
    "title": "Gradient Boosting",
    "glossary": [
        {"term": "gradient boosting", "definition": "Boosting in which each new model learns the negative gradient of the loss. With the squared error, that's simply what's still missing."},
        {"term": "residual", "definition": "Target minus prediction: what's still missing."},
        {"term": "learning rate", "definition": "The share of each correction that's really added. Small steps need more trees, but usually give better models."},
        {"term": "early stopping", "definition": "Stopping the training when the validation error no longer improves."},
        {"term": "XGBoost", "definition": "A fast, regularized library for gradient boosting. LightGBM and CatBoost are its best-known relatives."},
        {"term": "histogram trees", "definition": "Trees that first sort each feature into a few hundred bins. That makes the search for the best split much faster."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "What's Still Missing?",
                 "content": "How many cups of chai will be sold tomorrow? Meena wants to buy the right amount of milk.\n\n\"On average, it's 20 at this hour,\" says her niece. \"Let's start with that.\"\n\n\"On cool days, that's wrong,\" Meena objects.\n\n\"Then we look at what's *missing* each day.\" She writes: ten too many, six too many, six too few, ten too few. \"On hot days, we're missing about eight. So: hot, add eight. Cool, take away eight.\"\n\n\"Take only half of it,\" says Meena. \"Perhaps it was only chance.\"\n\nThey add four, and look again at what's missing now. A second small correction, then a third. After an hour, there's a whole column of tiny corrections on the page, and the estimate is better than any single rule they've ever had.\n\n**Gradient boosting** does exactly this. No weights on customers as in AdaBoost, just one question, again and again: *what's still missing?*"},
                {"id": "u-idea", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Learn the leftovers",
                          "body": "The **[[residual]]** is what's still missing: target minus prediction. **[[gradient boosting]]** for numbers:\n\n1. Start with a simple prediction: the mean of all targets.\n2. Compute the residuals.\n3. Train a **small regression tree** (B3.5) that predicts the *residuals*.\n4. Add a part of its prediction to yours: $F \\leftarrow F + \\eta \\cdot \\text{tree}$.\n5. Go back to step 2.\n\nThe number $\\eta$ (\"eta\") is the **[[learning rate]]**, often $0.1$ or less. The final prediction is the start value plus hundreds of small corrections."}},
                {"id": "u-we", "type": "worked-example", "title": "Four days, two trees",
                 "data": [
                     {"label": "Data", "content": "Four days, from cool to hot, with 10, 14, 26 and 30 cups. The mean is 20."},
                     {"label": "What's missing", "content": "$-10,\\; -6,\\; 6,\\; 10$. The mean squared error is 68."},
                     {"label": "First tree", "content": "The best cut is in the middle. Left: the mean $-8$. Right: $+8$."},
                     {"label": "Half a step", "content": "With $\\eta = 0.5$: $16, 16, 24, 24$. Still missing: $-6, -2, 2, 6$. The error is now 20."},
                     {"label": "Second tree", "content": "Same cut, now $-4$ and $+4$. The new predictions are $14, 14, 26, 26$, and the error is 8."}],
                 "meta": {"insight": "The second tree never sees the cups. Its targets are only the leftovers of the first one."}},
                {"id": "u-viz-steps", "type": "visualizer", "title": "Add correction after correction",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0.5, "max": 4.5, "label": "day, from cool to hot"},
                     "y": {"min": 0, "max": 40, "label": "cups"},
                     "params": [{"name": "r", "min": 0, "max": 1, "step": 0.05, "value": 0.5, "label": "learning rate"},
                                {"name": "n", "min": 0, "max": 10, "step": 1, "value": 0, "label": "number of trees"}],
                     "functions": [{"expr": f"20 + 8*(1 - (1 - r)^n)*{SIDE}", "label": "prediction", "color": PURPLE}, {"expr": "20", "label": "start: the mean", "color": GREY, "dashed": True}],
                     "points": [{"x": str(i + 1), "y": str(v), "label": "sold", "color": ORANGE} for i, v in enumerate(Y4)],
                     "instructions": "Every tree in this picture makes the same cut in the middle. Raise the number of trees step by step: each correction is smaller than the one before, because less is missing. With the rate 1, everything happens in the first step. With $0.1$, you need many trees. (Real trees would later also cut between the first two or the last two days.)"}}},
                {"id": "u-grad", "type": "callout",
                 "data": {"variant": "theorem", "label": "Why is it called \"gradient\"?",
                          "body": "Take the squared error $L = \\frac12 (y - F)^2$ and ask: in which direction should the *prediction* $F$ move, so that the loss falls fastest? By the negative gradient (A6.1):\n\n$$-\\frac{\\partial L}{\\partial F} = y - F.$$\n\nThat's exactly the residual! So each tree is a step of **gradient descent**. But we don't change weights here. We change the *predictions themselves*, and each tree is one step.\n\nThe great thing: this works with **any** loss that has a derivative. Compute the negative gradient for each example, train a tree on it, take a step. AdaBoost (B4.2) is nearly the same thing with the exponential loss.",
                          "proof": "$\\frac{\\partial}{\\partial F}\\frac12(y - F)^2 = -(y - F)$, by the chain rule."}},
                {"id": "u-class", "type": "callout",
                 "data": {"variant": "definition", "label": "Classification: the same trick",
                          "body": "For two classes, let $F$ be the log-odds, as in logistic regression (B2.5): $p = \\sigma(F)$. With the cross-entropy, the negative gradient is\n\n$$-\\frac{\\partial L}{\\partial F} = y - p.$$\n\nTruth minus probability! It's the same error signal as in B2.5 and B2.6.\n\n- A chai drinker ($y = 1$) with $p = 0.3$: missing $0.7$.\n- A coffee drinker ($y = 0$) with $p = 0.3$: missing $-0.3$.\n\nStart with the log-odds of the class share. For 80% chai, that's $\\ln\\frac{0.8}{0.2} \\approx 1.39$. And note: even for classification, the trees are *regression* trees, because they predict residuals."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: one small step",
                 "data": {"steps": [
                     {"content": "A day with 50 cups. The current prediction is 30."},
                     {"blank": True, "prompt": "The residual is $\\;?$", "format": "numeric", "answer": "20"},
                     {"content": "The new tree predicts exactly this residual. The learning rate is $0.1$."},
                     {"blank": True, "prompt": "The new prediction is $\\;?$", "format": "numeric", "answer": "32", "tolerance": 0.001},
                     {"blank": True, "prompt": "The next tree sees the residual $\\;?$", "format": "numeric", "answer": "18", "tolerance": 0.001}],
                     "explanation": "$30 + 0.1 \\cdot 20 = 32$. In each round, 10% of the leftovers disappear."}},
                {"id": "u-rate", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Small steps, many trees",
                          "body": "Why not go the whole way at once, with $\\eta = 1$? Because each tree also learns some chance. If you only take a small part, later trees can correct its mistakes, and a single coincidence has little influence.\n\nThe price: you need more trees. If $\\eta$ is ten times smaller, you need roughly ten times as many.\n\nA good recipe:\n\n1. Choose $\\eta$ between $0.03$ and $0.1$.\n2. Allow far too many trees, for example 5,000.\n3. Let **[[early stopping]]** find the right number: stop when the validation error hasn't improved for, say, 50 rounds."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "Same data, same trees (depth 3). One model uses the learning rate 1, and the other $0.1$. Each may stop at its best moment. Which one is better on new data?",
                 "data": {"options": ["Rate 1: it learns faster", "Rate 0.1: small steps make better models", "Both are equal, only the number of trees differs", "It can't be said at all"],
                          "answer": "Rate 0.1: small steps make better models.",
                          "explanation": f"In the two pictures below, the best error is {min(SLOW[1])} cups with $0.1$, but {min(FAST[1])} with 1. With large steps, the model is already full of coincidences after a few trees. It isn't a law. In the small example of the next stage, with only one feature, all the rates reach nearly the same best error. But there too, the fast model gets much worse if you don't stop it in time."}},
                {"id": "u-viz-fast", "type": "visualizer", "title": "Learning rate 1: fast and restless",
                 "data": {"lens": "loss", "visualizerData": {"labels": ROUNDS, "trainLoss": FAST[0], "valLoss": FAST[1], "xAxisLabel": "number of trees (error in cups; nobody can get below 2)"}}},
                {"id": "u-viz-slow", "type": "visualizer", "title": "Learning rate 0.1: slow and better",
                 "data": {"lens": "loss", "visualizerData": {"labels": ROUNDS, "trainLoss": SLOW[0], "valLoss": SLOW[1], "xAxisLabel": "number of trees (error in cups; nobody can get below 2)"}}},
                {"id": "u-knobs", "type": "callout",
                 "data": {"variant": "definition", "label": "The knobs that matter",
                          "body": "Gradient boosting has many settings. These are the important ones, roughly in this order:\n\n- **Number of trees and learning rate:** as above, with early stopping.\n- **Size of the trees:** depth 3 to 8. The depth decides how many features can work together. Stumps can't learn interactions.\n- **Minimum per leaf:** larger values make it calmer.\n- **Random parts:** each tree sees only, for example, 80% of the rows and columns. As in the forest (B4.1), this makes the trees less similar.\n- **Penalty on the leaves:** like ridge (B2.4), it pulls the leaf values towards 0.\n\nWith the residuals 6 and 10 in a leaf, the plain value is 8. With the penalty $\\lambda = 1$, it's only $\\frac{16}{2 + 1} \\approx 5.3$. Leaves with few examples are held back the most."}},
                {"id": "u-viz-rate", "type": "visualizer", "title": "How fast do the leftovers disappear?",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 100, "label": "number of trees"},
                     "y": {"min": 0, "max": 1.05, "label": "share that is still missing"},
                     "params": [{"name": "r", "min": 0.01, "max": 1, "step": 0.01, "value": 0.1, "label": "learning rate"},
                                {"name": "n", "min": 0, "max": 100, "step": 1, "value": 22, "label": "trees"}],
                     "functions": [{"expr": "(1 - r)^x", "label": "still missing", "color": PURPLE}, {"expr": "0.1", "label": "10% left", "color": GREY, "dashed": True}],
                     "points": [{"x": "n", "y": "(1 - r)^n", "label": "you", "color": ORANGE}],
                     "instructions": "Simplified: every tree hits the residuals exactly. With the rate $0.1$, about 10% are left after 22 trees. Set the rate to $0.03$, and find out how many you need now. What about $0.01$? Halving the rate means about twice as many trees."}}},
                {"id": "u-libs", "type": "callout",
                 "data": {"variant": "definition", "label": "In practice: XGBoost, LightGBM and friends",
                          "body": "Nobody writes the trees by hand. The best-known libraries:\n\n- **[[XGBoost]]** (2014): regularized and very widespread. Defaults: rate $0.3$, depth 6, $\\lambda = 1$.\n- **LightGBM**: especially fast on large data. It always splits the leaf with the largest gain. The main knob is `num_leaves` (default 31), and the rate is $0.1$.\n- **CatBoost**: handles categories (city, brand) especially well.\n- **scikit-learn**: `HistGradientBoostingRegressor` and `...Classifier`. It's quick, and needs no extra installation.\n\nTheir speed comes from **[[histogram trees]]**: each feature is sorted into at most about 255 bins. Then the search for a split only has to look at 255 places, instead of a million. All four also deal with missing values by themselves: at each split, they learn to which side the gaps should go."}},
                {"id": "u-counter", "type": "counterexample", "title": "One wrong number spoils many trees",
                 "meta": {"misconception": "Gradient boosting has no weights on the examples, so it isn't sensitive to outliers.",
                          "correction": "With the *squared* error, it is. Somebody types 3,000 cups instead of 30. The residual is about 3,000, a hundred times larger than all the others, and the next trees work almost only for this one day. The remedy is elegant: change the loss. With the *absolute* error, the negative gradient is only $+1$ or $-1$: every example pulls equally hard, no matter how far away it is. The *Huber loss* combines the two: like the squared error for small residuals, and limited for large ones. In the libraries, it's a single setting."}},
                {"id": "u-viz-pull", "type": "visualizer", "title": "How hard does an example pull?",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -10, "max": 10, "label": "residual (target minus prediction)"},
                     "y": {"min": -10, "max": 10, "label": "what the next tree sees"},
                     "params": [{"name": "d", "min": 0.5, "max": 8, "step": 0.5, "value": 3, "label": "limit of the Huber loss"},
                                {"name": "m", "min": -10, "max": 10, "step": 0.5, "value": 8, "label": "one example"}],
                     "functions": [{"expr": "x", "label": "squared error", "color": GREY, "dashed": True},
                                   {"expr": "(abs(x + d) - abs(x - d))/2", "label": "Huber", "color": PURPLE},
                                   {"expr": "x/abs(x)", "label": "absolute error", "color": ORANGE}],
                     "points": [{"x": "m", "y": "m", "label": "squared", "color": GREY}, {"x": "m", "y": "(abs(m + d) - abs(m - d))/2", "label": "Huber", "color": PURPLE}],
                     "instructions": "Move the example to the far right. With the squared error, its pull grows without end. With Huber, it stops at the limit. With the absolute error, everyone pulls with the strength 1, near or far. Which one would you take if some of the numbers were typed in wrongly?"}}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "The target is 40, and the prediction 25. The tree says $+10$ for this example, and the learning rate is $0.2$. What residual is left afterwards?",
                          "format": "numeric", "answer": "13", "tolerance": 0.001,
                          "explanation": "New prediction: $25 + 0.2 \\cdot 10 = 27$. Left: $40 - 27 = 13$."}},
                {"id": "u-table", "type": "comparison", "title": "Which ensemble for your table?",
                 "data": {"headers": ["", "Random forest", "AdaBoost", "Gradient boosting"],
                          "items": [["Next tree learns from", "a new random sample", "reweighted examples", "the leftovers"],
                                    ["Works for", "classes and numbers", "mostly classes", "any loss"],
                                    ["Tuning", "hardly any", "little", "worth it"],
                                    ["Too many trees", "no harm", "can overfit", "can overfit: stop early"],
                                    ["Typical quality on tables", "good", "medium", "very good"]]}},
                {"id": "u-pitfall-test", "type": "pitfall",
                 "meta": {"misconception": "I use early stopping on the test set, and then report the best test error.",
                          "correction": "Then you've chosen the number of trees with the test data, and the result is too optimistic (B1.2). You need three parts: training data for the trees, validation data for stopping, and test data for the final number. The libraries don't warn you: they stop on whatever data you give them."}},
                {"id": "u-pitfall-extra", "type": "pitfall",
                 "meta": {"misconception": "A model that wins competitions can also predict the growing sales of next year.",
                          "correction": "It's still a sum of trees. Beyond the training data, it stays constant (B3.5). If the sales grow by 20% each year, it predicts at most about the highest values it has seen. Help it: let it predict the *change* compared with last year, or remove the trend with a linear model first, and let the trees learn the rest."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "What XGBoost does differently",
                 "content": "**Two derivatives.** Ordinary gradient boosting only knows the slope of the loss. XGBoost also uses the curvature, as in Newton's method (A6.5). For each example, let $g_i$ be the first derivative and $h_i$ the second. The best value for a leaf is then\n\n$$w = -\\frac{\\sum_i g_i}{\\sum_i h_i + \\lambda}.$$\n\nFor the squared error, $g_i = -(y_i - F_i)$ and $h_i = 1$. That's the sum of the residuals divided by $n + \\lambda$: the shrunken mean from above. For cross-entropy, $h_i = p_i(1 - p_i)$. So a leaf with uncertain examples takes more careful steps than one with nearly certain ones.\n\n**A split with a price.** The gain of a split follows from the same formula:\n\n$$\\tfrac12\\left[\\frac{G_L^2}{H_L + \\lambda} + \\frac{G_R^2}{H_R + \\lambda} - \\frac{(G_L + G_R)^2}{H_L + H_R + \\lambda}\\right] - \\gamma.$$\n\n$G$ and $H$ are the sums on each side. If the result is negative, the split isn't worth it. $\\gamma$ is the price of a new leaf (B3.5).\n\n**By level or by leaf.** XGBoost normally grows a tree level by level. LightGBM always splits the leaf that brings the most. With the same number of leaves, that lowers the loss faster, but it can also give very deep, narrow branches. So limit `num_leaves`, especially with little data.\n\nJerome Friedman described gradient boosting around 1999 to 2001. XGBoost, by Tianqi Chen and Carlos Guestrin, made it fast enough for everyday use.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**The standard for tables.** Customer data, prices, sensor values, payments: if your data fits into a spreadsheet, gradient boosting is one of the first things to try, and often the last. In competitions with tabular data, it has been part of many winning solutions.\n\n**And neural networks?** For images, sound and text, they're far ahead. For ordinary tables with some thousand to a million rows, several careful studies found boosted trees at least equally good, with much less effort. New networks for tables are catching up, so it's worth comparing.\n\n**Ranking.** In which order should search results appear? The method LambdaMART is gradient boosting with a loss for *orders*. It has been used in large search engines for years.\n\n**Not only the mean.** With the *quantile loss*, the model predicts, for example, the value that's exceeded only on 10% of the days. That's how much milk Meena should buy if she never wants to run out.\n\n**The idea behind it is everywhere.** \"Predict what's still missing, and add it.\" In Part C, you'll meet networks with *residual connections* that are built on the same thought."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "Gradient boosting adds small trees one after another. Each one learns what's still missing.",
                     "The residual is the negative gradient of the squared error. So it's gradient descent on the predictions.",
                     "With another loss, the same recipe works for classes, orders or quantiles.",
                     "A small learning rate needs more trees, but usually gives a better model.",
                     "Early stopping on validation data finds the number of trees.",
                     "XGBoost, LightGBM, CatBoost and scikit-learn's version are fast and handle missing values.",
                     "It's one of the best methods for tables, but it can't extrapolate."],
                     "formulas": ["F \\leftarrow F + \\eta \\cdot \\text{tree}",
                                  "-\\frac{\\partial L}{\\partial F} = y - F",
                                  "-\\frac{\\partial L}{\\partial F} = y - p",
                                  "\\frac{\\sum r_i}{n + \\lambda}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "One round by hand",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 3, "variable": "left", "answer": "-8"},
                                      {"atStep": 4, "variable": "right", "answer": "8"}]}},
                {"id": "r-code-hand", "type": "runnable-code", "title": "Watch the leftovers shrink",
                 "data": {"code": CODE_HAND, "editable": True, "packages": [], "expectedOutput": OUT_HAND}},
                {"id": "r-code-rate", "type": "runnable-code", "title": "Four learning rates in a race",
                 "data": {"code": CODE_RATE, "editable": True, "packages": [], "expectedOutput": OUT_RATE}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["The current prediction for a customer is $F = 30$, and the target is $y = 50$.",
                                    "The residual is $y - F = 20$.",
                                    "The next tree is trained on the target 50, because that's the right answer.",
                                    "It predicts 50, so with $\\eta = 0.1$, the new prediction is $30 + 5 = 35$."],
                          "errorLine": 2,
                          "explanation": "The next tree learns the *residual* 20, and not the target. The correct new prediction is $30 + 2 = 32$. If every tree learned the target, the sum would grow far beyond 50."}},
                {"id": "r-matching", "type": "matching", "title": "Match the loss to what the next tree learns",
                 "data": {"left": ["Squared error", "Absolute error", "Cross-entropy", "Huber loss", "Exponential loss"],
                          "right": ["$y - F$", "only the sign: $+1$ or $-1$", "$y - p$", "$y - F$, but limited", "nearly the same as AdaBoost"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "You change the loss, and the rest of the algorithm stays the same."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "What does each new tree learn?", "back": "The residuals: what's still missing (the negative gradient of the loss)."},
                     {"front": "Where does the prediction start?", "back": "At the mean, or at the log-odds for classification."},
                     {"front": "What does the learning rate do?", "back": "It adds only a part of each correction."},
                     {"front": "Smaller learning rate, so...", "back": "...more trees are needed, but the model is usually better."},
                     {"front": "Early stopping", "back": "Stop when the validation error hasn't improved for some rounds."},
                     {"front": "Which trees are used for classification?", "back": "Regression trees, because they predict $y - p$."},
                     {"front": "Why are the libraries so fast?", "back": "They sort each feature into a few hundred bins (histograms)."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain gradient boosting to Meena with the example of the cups of chai, and why she's right to take only half of each correction.",
                          "minChars": 80,
                          "modelAnswer": "We start with the average number of cups and write down how many are missing or too many on each day. Then we look for a simple rule that explains these differences, and add a part of it to our estimate. After that, we look at what's still missing, and find the next rule. By taking only a part each time, we don't trust a coincidence completely, and later rules can still correct it.",
                          "rubric": ["Start with the mean, then learn the differences", "Many small rules are added up", "Small steps protect against coincidences"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Three days have the targets 10, 20 and 60. Do two rounds by hand with $\\eta = 0.5$ and stumps that cut between the second and the third day. How large is the mean squared error at the start and after each round?",
                 "solution": "Start: 30 for all. Residuals $-20, -10, 30$; error $\\frac{400 + 100 + 900}{3} \\approx 466.7$. Tree 1: left $-15$, right $30$. New predictions $22.5, 22.5, 45$. Residuals $-12.5, -2.5, 15$; error $\\frac{156.25 + 6.25 + 225}{3} \\approx 129.2$. Tree 2: left $-7.5$, right $15$. Predictions $18.75, 18.75, 52.5$. Residuals $-8.75, 1.25, 7.5$; error $\\frac{76.56 + 1.56 + 56.25}{3} \\approx 44.8$."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "A colleague trains with the rate $0.01$ and 100 trees. The training error is high, and the validation error nearly the same. \"Boosting doesn't work for our data\", he says. What do you answer?",
                 "solution": "That's underfitting, not a failure of the method. With the rate $0.01$, even after 100 perfect trees, a share of $0.99^{100} \\approx 0.37$ of the residuals would still be there. He needs many more trees, for example up to 5,000 with early stopping, or a larger rate such as $0.05$. As long as the validation error is still falling, he shouldn't stop."},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "Leaf A holds 2 examples with the residual 8 each, and leaf B 200 examples with the residual 8 each. Compute both leaf values with $\\lambda = 2$. What's the idea behind it?",
                 "solution": "A: $\\frac{16}{2 + 2} = 4$. B: $\\frac{1600}{200 + 2} \\approx 7.92$. The mean is 8 in both, but the penalty halves the small leaf, and hardly touches the large one. Two examples could be a coincidence, while 200 can't. That's the same behaviour as in ridge regression and in MAP estimation (B1.4): with little data, stay close to 0, and with a lot, believe the data."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "The prediction is 100. The tree says $+40$, and the learning rate is $0.1$. What's the new prediction?",
                     "answer": "104", "tolerance": 0.001, "hint": "Add only 10% of the correction."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "A residual is 16. Two trees in a row hit it exactly, with $\\eta = 0.5$. What's left?",
                     "answer": "4", "tolerance": 0.001, "hint": "Half of it remains each time."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "A leaf holds the residuals 6 and 10. What's its value with the penalty $\\lambda = 2$?",
                     "answer": "4", "tolerance": 0.001, "hint": "$\\frac{6 + 10}{2 + 2}$"},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "Classification: a customer with $y = 0$ has the probability $p = 0.3$. What does the next tree see as its target?",
                     "answer": "-0.3", "tolerance": 0.001, "hint": "$y - p$"},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "80% of the examples have the class 1. With which log-odds does the boosting start? (2 or 3 decimals)",
                     "answer": "1.386", "tolerance": 0.005, "hint": "$\\ln\\frac{0.8}{0.2}$"},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `one_step(targets, predictions, cut, rate)`: one round with a given stump. The first `cut` examples go to the left, and the rest to the right. Each side gets the mean of its residuals. Return the new predictions.",
                     "initialCode": "def one_step(targets, predictions, cut, rate):\n    # TODO\n    pass\n\nprint(one_step([10, 14, 26, 30], [20, 20, 20, 20], 2, 0.5))",
                     "solution": "def one_step(targets, predictions, cut, rate):\n    r = [t - p for t, p in zip(targets, predictions)]\n    left = sum(r[:cut]) / cut\n    right = sum(r[cut:]) / (len(r) - cut)\n    return [p + rate * (left if i < cut else right) for i, p in enumerate(predictions)]\n\nprint(one_step([10, 14, 26, 30], [20, 20, 20, 20], 2, 0.5))",
                     "expected": "[16.0, 16.0, 24.0, 24.0]",
                     "tests": "assert one_step([10, 14, 26, 30], [20, 20, 20, 20], 2, 0.5) == [16, 16, 24, 24]\nassert one_step([10, 14, 26, 30], [16, 16, 24, 24], 2, 0.5) == [14, 14, 26, 26], 'use the residuals of the current predictions'\nassert one_step([0, 3, 6], [1, 2, 3], 1, 1) == [0, 4, 5], 'the sides can have different sizes'",
                     "hints": ["Residuals first, then the two means, then add."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `leaf_value(residuals, penalty, limit)`: the sum of the residuals divided by (number + penalty). Each residual is first limited to the range from `-limit` to `limit` (Huber). Round to 3 decimals.",
                     "initialCode": "def leaf_value(residuals, penalty, limit):\n    # TODO\n    pass\n\nprint(leaf_value([6, 10], 2, 100), leaf_value([1, 2, 3000], 0, 6))",
                     "solution": "def leaf_value(residuals, penalty, limit):\n    clipped = [max(-limit, min(limit, r)) for r in residuals]\n    return round(sum(clipped) / (len(clipped) + penalty), 3)\n\nprint(leaf_value([6, 10], 2, 100), leaf_value([1, 2, 3000], 0, 6))",
                     "expected": "4.0 3.0",
                     "tests": "assert leaf_value([6, 10], 2, 100) == 4\nassert leaf_value([1, 2, 3000], 0, 6) == 3, 'the typing error counts only as 6'\nassert leaf_value([-50, 5], 0, 10) == -2.5, 'limit negative values too'\nassert leaf_value([8] * 200, 2, 10) == 7.921",
                     "hints": ["`max(-limit, min(limit, r))` limits a number on both sides."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Your model uses the rate $0.1$, and early stopping chose 300 trees. You now set the rate to $0.05$. How many trees do you expect?",
                     "options": ["About 150", "About 300", "About 600", "Exactly 3,000"], "correctAnswer": 2,
                     "explanation": "Half the step, about twice as many steps."},
                    {"id": "pcon-2", "question": "Some targets contain gross typing errors. What do you change first?",
                     "options": ["The loss: Huber or absolute error", "The number of trees: more", "The depth: larger", "The learning rate: 1"], "correctAnswer": 0,
                     "explanation": "Then an extreme residual can't dominate the trees any more. (And of course: correct the data, if you can.)"},
                    {"id": "pcon-3", "question": "Why are regression trees used even for classification?",
                     "options": ["Because classification trees are slower", "Because there are always two classes", "Because the libraries know no others", "Because each tree predicts the difference $y - p$, and that's a number"], "correctAnswer": 3,
                     "explanation": "The sum of the trees gives the log-odds, and the sigmoid turns it into a probability."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements about gradient boosting are true? Select all.",
             "options": ["Each tree learns the residuals of the model so far", "All the trees can be trained at the same time", "A small learning rate needs more trees", "It only works with the squared error", "Too many trees can lead to overfitting"],
             "correctAnswer": [0, 2, 4],
             "explanation": "Each tree needs the residuals of those before, and any loss with a derivative works."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "The prediction is 30. The tree says $+50$, and the learning rate is $0.1$. What's the new prediction?",
             "correctAnswer": "35", "tolerance": 0.001,
             "explanation": "$30 + 5 = 35$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "The learning rate 1 is best, because the model then learns the most from each tree.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: it also learns each tree's coincidences in full. Small steps usually generalize better."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "The targets are 10, 20 and 60. With which prediction does gradient boosting (squared error) start?",
             "correctAnswer": "30", "tolerance": 0.001,
             "explanation": "The mean: $\\frac{90}{3} = 30$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "Why is it called *gradient* boosting?",
             "options": ["Because the trees are built with backpropagation", "Because the features have to be differentiable", "Because the weights of the trees are random", "Because each tree learns the negative gradient of the loss with respect to the predictions"], "correctAnswer": 3,
             "explanation": "So each tree is one step of gradient descent on the predictions."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "Classification: a customer with $y = 1$ currently has the probability $p = 0.2$. What does the next tree see as its target?",
             "correctAnswer": "0.8", "tolerance": 0.001,
             "explanation": "$y - p = 1 - 0.2 = 0.8$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "The predictions of this model become far too large. Why?",
             "code": "F = np.full(n, y.mean())\nfor _ in range(100):\n    tree = fit_tree(X, y, 3)\n    F = F + 0.1 * tree_predict(tree, X)",
             "options": ["100 rounds are too many", "The trees are trained on `y` instead of the residuals `y - F`, so the target is added again and again", "The mean is the wrong start", "The depth must be 1"], "correctAnswer": 1,
             "explanation": "With `y - F`, the corrections get smaller and smaller as the prediction gets better."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "Rate $0.05$, 200 trees: training error $4.1$, validation error $4.2$. Both are still falling. What do you do?",
             "options": ["Stop now, before it overfits", "Lower the rate to $0.01$, with the same number of trees", "Allow many more trees, with early stopping", "Remove features"], "correctAnswer": 2,
             "explanation": "The model hasn't finished learning. Early stopping will notice when it's enough."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps of one round of gradient boosting.",
             "items": ["Multiply its predictions by the learning rate", "Compute the residuals (the negative gradient)", "Add the result to the current predictions", "Train a small tree on them"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "What's missing, learn it, shrink it, add it."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"Explain gradient boosting. How would you tune XGBoost?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Start with a constant, then add small trees one after another, each trained on the negative gradient of the loss (the residuals for squared error)",
                               "Use a small learning rate with many trees, and find their number with early stopping on validation data",
                               "Then tune tree size, minimum per leaf, row and column sampling and the penalty; it's among the best for tables, but can't extrapolate"],
             "explanation": "The idea, the most important pair of knobs, and the rest."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**How much milk for tomorrow?** Build gradient boosting from scratch. A small regression tree is given, so you can concentrate on the leftovers.\n\n1. `boost` and `score`: learn what's missing, and add it up.\n2. `staged_rmse` and `stop_early`: follow the error, and stop at the right moment.\n3. `boost_classes` and `probability`: the same idea for \"will it be a busy day?\".\n\nThe number of cups depends on 5 of the 10 features, and there's some chance that nobody can predict: about 2 cups. How close do you get? Compare the two learning rates. If you've installed LightGBM or XGBoost on your own computer, try them on the same data.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Learn the leftovers", "description": "Tree after tree on the residuals.", "tests": M1_TESTS},
                {"id": "m2", "title": "Stop in time", "description": "The error after each tree, and early stopping.", "tests": M2_TESTS},
                {"id": "m3", "title": "Yes or no", "description": "The same recipe with another loss.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
assert close(0.99**100, 0.366) and close(1600 / 202, 7.92, 0.001)
_F, _y3 = np.array([30.0] * 3), np.array([10.0, 20, 60])
for _want in (466.7, 129.2, 44.8):
    _r = _y3 - _F
    assert close((_r**2).mean(), _want, 0.05)
    _F = _F + 0.5 * np.array([_r[:2].mean()] * 2 + [_r[2]])
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], (_q["id"], run(_q["solution"]))

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
