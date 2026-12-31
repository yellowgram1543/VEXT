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


def left_over(r, k):
    a, b = sum(r[:k]) / k, sum(r[k:]) / (len(r) - k)
    return sum((v - a) ** 2 for v in r[:k]) + sum((v - b) ** 2 for v in r[k:])


assert [round(left_over(r0, k), 1) for k in (1, 2, 3)] == [138.7, 16, 138.7] and sum(v * v for v in r0) == 272
r2 = [y - f for y, f in zip(Y4, F2)]
assert r2 == [-4, 0, 0, 4] and [round(left_over(r2, k), 2) for k in (1, 2, 3)] == [10.67, 16, 10.67]
F3 = [14 - 0.5 * 4] + [f + 0.5 * 4 / 3 for f in F2[1:]]
assert [round(f, 2) for f in F3] == [12, 14.67, 26.67, 26.67] and round(mse(F3), 6) == 4 and round(20 + 4 + 2 + 2 / 3, 2) == 26.67
# the slope of the loss for one day: target 26, prediction 20
assert 0.5 * 6**2 == 18 and round(0.5 * 5.99**2, 2) == 17.94 and close((0.5 * 5.99**2 - 18) / 0.01, -6, 0.01)
# three losses, residuals 2, -1, 3000
assert round((2 - 1 + 3000) / 3, 1) == 1000.3 and round((1 - 1 + 1) / 3, 2) == 0.33 and (2 - 1 + 5) / 3 == 2
# classification by hand: one coffee drinker, three chai drinkers
_s = lambda z: 1 / (1 + math.exp(-z))
_F = math.log(3)
assert close(_F, 1.0986) and close(_s(_F), 0.75) and close(-0.75 / 0.1875, -4) and close(0.75 / (3 * 0.1875), 4 / 3)
_l, _rr = _F - 2, _F + 2 / 3
assert [round(v, 2) for v in (_l, _s(_l), _rr, _s(_rr))] == [-0.90, 0.29, 1.77, 0.85]
assert round(-(math.log(0.25) + 3 * math.log(0.75)) / 4, 2) == 0.56 and round(-(math.log(1 - _s(_l)) + 3 * math.log(_s(_rr))) / 4, 2) == 0.20
# the gain of a cut with the penalty 1
_gain = lambda k: 0.5 * (sum(r0[:k]) ** 2 / (k + 1) + sum(r0[k:]) ** 2 / (4 - k + 1))
assert [round(_gain(k), 1) for k in (1, 2, 3)] == [37.5, 85.3, 37.5] and round(-16 / 3, 2) == -5.33
# exercises
_t = [5, 7, 6, 18]
_r = [v - 9 for v in _t]
assert [round(left_over(_r, k), 1) for k in (1, 2, 3)] == [88.7, 74, 2] and sum(v * v for v in _r) / 4 == 27.5
_p1 = [7.5, 7.5, 7.5, 13.5]
_p2 = [6.75, 6.75, 6.75, 15.75]
assert sum((a - b) ** 2 for a, b in zip(_t, _p1)) / 4 == 7.25 and sum((a - b) ** 2 for a, b in zip(_t, _p2)) / 4 == 2.1875
assert round(_s(0.5), 2) == 0.62 and round((1 - _s(0.5)) / (_s(0.5) * (1 - _s(0.5))), 2) == 1.61 and round(_s(0.5 + 0.25 * 1.61), 2) == 0.71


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

# a real tuning table: 400 days for training, 2,000 new days; best error and the number of trees where it was reached
from sklearn.ensemble import GradientBoostingRegressor
_rng = np.random.default_rng(6)
(_X, _y), (_V, _v) = weather(400, _rng), weather(2000, _rng)
GRID = {}
for _d in (1, 2, 3, 6):
    for _q in (1, 0.3, 0.1, 0.03):
        _m = GradientBoostingRegressor(n_estimators=1000, learning_rate=_q, max_depth=_d, random_state=0).fit(_X, _y)
        _e = [float(np.sqrt(np.mean((p - _v) ** 2))) for p in _m.staged_predict(_V)]
        GRID[_d, _q] = (round(min(_e), 2), int(np.argmin(_e)) + 1)
print("grid", GRID)
assert GRID[6, 1] == (3.68, 1) and GRID[3, 0.1] == (2.47, 102) and GRID[3, 0.03] == (2.47, 335) and GRID[1, 0.1][0] == 2.59 and GRID[1, 1][0] == 3.02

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

CODE_YES = """import math
chai = [0, 0, 1, 0, 1, 1, 1, 1]              # eight customers, from cool to hot days; one of them is unusual
sigmoid = lambda z: 1 / (1 + math.exp(-z))
F = [math.log(5 / 3)] * 8                    # start: the log-odds of 5 to 3

def left_over(r):                            # squared distance from the mean
    m = sum(r) / len(r)
    return sum((v - m) ** 2 for v in r)

for round_ in range(1, 31):
    p = [sigmoid(f) for f in F]
    r = [y - q for y, q in zip(chai, p)]                                         # what's missing
    cut = min(range(1, 8), key=lambda k: left_over(r[:k]) + left_over(r[k:]))
    for side in (range(cut), range(cut, 8)):
        value = sum(r[i] for i in side) / sum(p[i] * (1 - p[i]) for i in side)   # in log-odds
        for i in side:
            F[i] += 0.3 * value
    if round_ in (1, 2, 3, 30):
        print(f'round {round_:>2}, cut after customer {cut}:', ' '.join(f'{sigmoid(f):.2f}' for f in F))"""
OUT_YES = run(CODE_YES)
print(OUT_YES)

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
                {"id": "u-map", "type": "callout",
                 "data": {"variant": "key-idea", "label": "The most useful method for tables, in five parts",
                          "body": "If you only learn one method for data in tables really well, take this one. The chapter has five parts:\n\n1. **Learn the leftovers:** three trees built completely by hand.\n2. **Why it's called gradient:** each prediction gets its own slope.\n3. **Yes or no:** the same thing with probabilities.\n4. **The knobs:** small steps, the size of the trees, and a real tuning table.\n5. **In practice:** the libraries, outliers, and limits.\n\nYou need three things from earlier chapters: how a tree chooses its cut (B3.5), what a gradient is (A6.1), and the log-odds (B2.5). A good place for a break is after part 2."}},
                {"id": "u-idea", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Part 1: Learn the leftovers",
                          "body": "The **[[residual]]** is what's still missing: target minus prediction. **[[gradient boosting]]** for numbers:\n\n1. Start with a simple prediction: the mean of all targets.\n2. Compute the residuals.\n3. Train a **small regression tree** (B3.5) that predicts the *residuals*.\n4. Add a part of its prediction to yours: $F \\leftarrow F + \\eta \\cdot \\text{tree}$.\n5. Go back to step 2.\n\nThe number $\\eta$ (\"eta\") is the **[[learning rate]]**, often $0.1$ or less. The final prediction is the start value plus hundreds of small corrections."}},
                {"id": "u-we", "type": "worked-example", "title": "Four days, two trees",
                 "data": [
                     {"label": "Data", "content": "Four days, from cool to hot, with 10, 14, 26 and 30 cups. The mean is 20."},
                     {"label": "What's missing", "content": "$-10,\\; -6,\\; 6,\\; 10$. The mean squared error is 68."},
                     {"label": "First tree", "content": "The best cut is in the middle. Left: the mean $-8$. Right: $+8$."},
                     {"label": "Half a step", "content": "With $\\eta = 0.5$: $16, 16, 24, 24$. Still missing: $-6, -2, 2, 6$. The error is now 20."},
                     {"label": "Second tree", "content": "Same cut, now $-4$ and $+4$. The new predictions are $14, 14, 26, 26$, and the error is 8."}],
                 "meta": {"insight": "The second tree never sees the cups. Its targets are only the leftovers of the first one."}},
                {"id": "u-we-cut", "type": "worked-example", "title": "How did the first tree find its cut?",
                 "data": [
                     {"label": "The residuals", "content": "From cool to hot: $-10,\\ -6,\\ 6,\\ 10$. Squared and added up: $100 + 36 + 36 + 100 = 272$. We look for the cut that leaves the least."},
                     {"label": "Cut after day 1", "content": "Left: $-10$. Right: the mean of $-6, 6, 10$ is $3.33$. What's left on the right: $(-9.33)^2 + 2.67^2 + 6.67^2 \\approx 138.7$. On the left: 0."},
                     {"label": "Cut after day 2", "content": "Left: the mean is $-8$, and $4 + 4 = 8$ is left. Right: the mean is $8$, and again $8$ is left. Together: $16$."},
                     {"label": "Cut after day 3", "content": "The mirror image of the first one: $138.7$."},
                     {"label": "Decision", "content": "The cut in the middle wins easily: from 272 down to 16."}],
                 "meta": {"insight": "This is the ordinary regression tree from B3.5. Nothing about it is new. Only its target is unusual: not the cups, but what's still missing."}},
                {"id": "u-we-third", "type": "worked-example", "title": "The third tree does something different",
                 "data": [
                     {"label": "Where we are", "content": "The predictions are $14, 14, 26, 26$. The residuals are $-4,\\ 0,\\ 0,\\ 4$."},
                     {"label": "Cut in the middle", "content": "Left: the mean $-2$, right $+2$. What's left: $4 \\cdot 4 = 16$."},
                     {"label": "Cut after day 1", "content": "Left: $-4$, nothing left over. Right: the mean of $0, 0, 4$ is $1.33$. What's left: $1.78 + 1.78 + 7.11 \\approx 10.67$. That's better! (The cut after day 3 is just as good.)"},
                     {"label": "Half a step", "content": "Day 1: $14 - 2 = 12$. The others: $+0.67$. New predictions: $12,\\ 14.67,\\ 26.67,\\ 26.67$."},
                     {"label": "The error", "content": "$68 \\to 20 \\to 8 \\to 4$."},
                     {"label": "Look at the staircase", "content": "Now there are *three* different levels, although each tree has only one cut."}],
                 "meta": {"insight": "Each tree asks again: where is the most missing NOW? The first ones found the big difference between cool and hot. The later ones work on the details. The sum of many simple steps can follow any curve."}},
                {"id": "u-we-new", "type": "worked-example", "title": "And how does the model predict a new day?",
                 "data": [
                     {"label": "Tomorrow", "content": "The temperature is like day 3. We don't know the number of cups, of course."},
                     {"label": "Start", "content": "The mean: $20$."},
                     {"label": "Ask tree 1", "content": "Warmer than the cut, so $+8$. We take half: $+4$."},
                     {"label": "Ask tree 2", "content": "Also on the right: $+4$, half of it is $+2$."},
                     {"label": "Ask tree 3", "content": "Warmer than day 1, so $+1.33$. Half: $+0.67$."},
                     {"label": "Add up", "content": "$20 + 4 + 2 + 0.67 = 26.67$ cups."}],
                 "meta": {"insight": "The residuals are only needed in training. For a prediction, the day simply runs through all the trees, and each one adds its small correction."}},
                {"id": "u-qc-sum", "type": "quick-check",
                 "data": {"question": "A model starts at 20. For a new day, its three trees say $+8$, $+4$ and $-2$. The learning rate is $0.5$. What's the prediction?",
                          "format": "numeric", "answer": "25", "tolerance": 0.001, "explanation": "$20 + 0.5 \\cdot (8 + 4 - 2) = 25$."}},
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
                 "data": {"variant": "theorem", "label": "Part 2: Why is it called \"gradient\"?",
                          "body": "Take the squared error $L = \\frac12 (y - F)^2$ and ask: in which direction should the *prediction* $F$ move, so that the loss falls fastest? By the negative gradient (A6.1):\n\n$$-\\frac{\\partial L}{\\partial F} = y - F.$$\n\nThat's exactly the residual! So each tree is a step of **gradient descent**. But we don't change weights here. We change the *predictions themselves*, and each tree is one step.\n\nThe great thing: this works with **any** loss that has a derivative. Compute the negative gradient for each example, train a tree on it, take a step. AdaBoost (B4.2) is nearly the same thing with the exponential loss.",
                          "proof": "$\\frac{\\partial}{\\partial F}\\frac12(y - F)^2 = -(y - F)$, by the chain rule."}},
                {"id": "u-we-nudge", "type": "worked-example", "title": "Feel the slope with your fingers",
                 "data": [
                     {"label": "One day", "content": "26 cups were sold, and we've predicted $F = 20$. The loss is $\\frac12 \\cdot 6^2 = 18$."},
                     {"label": "Nudge the prediction", "content": "Raise it just a little, to $20.01$. The loss is now $\\frac12 \\cdot 5.99^2 \\approx 17.94$."},
                     {"label": "The slope", "content": "$\\frac{17.94 - 18}{0.01} = -6$. For each unit upwards, the loss falls by about 6."},
                     {"label": "So where to?", "content": "Against the slope: upwards, with the strength $+6$. And $26 - 20 = 6$ is exactly the residual!"},
                     {"label": "All four days", "content": "Each day has its own prediction, and so its own slope. Together, the four numbers $-10, -6, 6, 10$ are one big arrow: *this* is how the predictions should change."}],
                 "meta": {"insight": "In linear regression, there were a few weights to turn. Here, we imagine that every single prediction had its own little knob."}},
                {"id": "u-prediction-knob", "type": "prediction-prompt",
                 "content": "If every prediction has its own knob, we could simply turn each one until it's perfect. Why do we need trees at all?",
                 "data": {"options": ["Because turning knobs is too slow", "Because a new day has no knob yet", "Because the gradient is wrong", "Because trees have no error"], "answer": "Because a new day has no knob yet.",
                          "explanation": "The gradient only says what should change for the days in the training data. For tomorrow, it says nothing. The tree turns the arrow into a *rule*: \"on hot days: up\". This rule also works for days that nobody has seen. That's the learning."}},
                {"id": "u-viz-slope", "type": "visualizer", "title": "The slope is the residual",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 40, "label": "prediction F (the truth is 26)"}, "y": {"min": -20, "max": 200, "label": "loss"},
                     "params": [{"name": "f", "min": 0, "max": 40, "step": 0.5, "value": 14, "label": "your prediction"}, {"name": "r", "min": 0, "max": 1, "step": 0.05, "value": 0.5, "label": "learning rate"}],
                     "functions": [{"expr": "0.5*(26 - x)^2", "label": "loss", "color": PURPLE}, {"expr": "0.5*(26 - f)^2 - (26 - f)*(x - f)", "label": "slope at your place", "color": GREY, "dashed": True}],
                     "points": [{"x": "f", "y": "0.5*(26 - f)^2", "label": "you", "color": PURPLE}, {"x": "f + r*(26 - f)", "y": "0.5*(26 - f - r*(26 - f))^2", "label": "after one step", "color": ORANGE}],
                     "instructions": "The further away you are, the steeper the dashed line, and the larger the step. With the rate 1, you jump straight to the bottom. With $0.5$, you get half of the way. Try to go past 26: the slope turns round, and the step goes back. So it's quite ordinary gradient descent, only that you're moving a prediction and not a weight."}}},
                {"id": "u-we-losses", "type": "worked-example", "title": "Change the loss, change the leftovers",
                 "data": [
                     {"label": "Three days in one leaf", "content": "Their residuals are $2$, $-1$ and $3000$. The last one is a typing error."},
                     {"label": "Squared error", "content": "The tree sees the residuals as they are. The leaf value is $\\frac{2 - 1 + 3000}{3} \\approx 1000$. For the two normal days, that's a disaster."},
                     {"label": "Absolute error", "content": "The slope of $\\lvert y - F\\rvert$ is always $\\pm 1$. The tree sees $1, -1, 1$, with the mean $0.33$. The typing error counts no more than anybody else."},
                     {"label": "Huber with the limit 5", "content": "The tree sees $2, -1, 5$. The leaf value is $2$. Small differences count exactly, and huge ones are cut off."}],
                 "meta": {"insight": "This is the strength of the word \"gradient\" in the name: you only replace one line, the loss. The trees, the sum and the learning rate stay the same."}},
                {"id": "u-class", "type": "callout",
                 "data": {"variant": "definition", "label": "Part 3: Classification, the same trick",
                          "body": "For two classes, let $F$ be the log-odds, as in logistic regression (B2.5): $p = \\sigma(F)$. With the cross-entropy, the negative gradient is\n\n$$-\\frac{\\partial L}{\\partial F} = y - p.$$\n\nTruth minus probability! It's the same error signal as in B2.5 and B2.6.\n\n- A chai drinker ($y = 1$) with $p = 0.3$: missing $0.7$.\n- A coffee drinker ($y = 0$) with $p = 0.3$: missing $-0.3$.\n\nStart with the log-odds of the class share. For 80% chai, that's $\\ln\\frac{0.8}{0.2} \\approx 1.39$. And note: even for classification, the trees are *regression* trees, because they predict residuals."}},
                {"id": "u-we-class", "type": "worked-example", "title": "One round with yes and no",
                 "data": [
                     {"label": "Four customers", "content": "From cool to hot days: one coffee drinker (0) and three chai drinkers (1, 1, 1)."},
                     {"label": "Start", "content": "The share of chai is $\\frac34$, so the log-odds are $\\ln 3 \\approx 1.10$ for everybody. That's $p = 0.75$."},
                     {"label": "What's missing", "content": "$y - p$: $-0.75$ for the first one, and $0.25$ for each of the other three."},
                     {"label": "The tree", "content": "It cuts after the first customer. The sums of the residuals are $-0.75$ on the left, and $0.75$ on the right."},
                     {"label": "A new problem", "content": "The residuals are *probabilities*, but we add to *log-odds*. These are different units! So we have to convert: divide by the sum of $p(1 - p)$."},
                     {"label": "Leaf values", "content": "$p(1 - p) = 0.1875$. Left: $\\frac{-0.75}{0.1875} = -4$. Right: $\\frac{0.75}{3 \\cdot 0.1875} \\approx 1.33$."},
                     {"label": "Half a step", "content": "Left: $1.10 - 2 = -0.90$, so $p \\approx 0.29$. Right: $1.10 + 0.67 = 1.77$, so $p \\approx 0.85$."},
                     {"label": "The loss", "content": "The average log-loss falls from $0.56$ to $0.20$. All four are now on the right side."}],
                 "meta": {"insight": "$p(1 - p)$ is the slope of the sigmoid (B2.5): it says how much the probability moves if the log-odds move by 1. Where the curve is flat, you have to go further in the log-odds for the same effect. Libraries do this conversion automatically."}},
                {"id": "u-qc-newton", "type": "quick-check",
                 "data": {"question": "A leaf holds two customers with $p = 0.5$ and the residuals $0.5$ and $0.5$. What's its value in log-odds? (Sum of the residuals, divided by the sum of $p(1 - p)$.)",
                          "format": "numeric", "answer": "2", "tolerance": 0.001, "explanation": "$\\frac{0.5 + 0.5}{0.25 + 0.25} = 2$."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: one small step",
                 "data": {"steps": [
                     {"content": "A day with 50 cups. The current prediction is 30."},
                     {"blank": True, "prompt": "The residual is $\\;?$", "format": "numeric", "answer": "20"},
                     {"content": "The new tree predicts exactly this residual. The learning rate is $0.1$."},
                     {"blank": True, "prompt": "The new prediction is $\\;?$", "format": "numeric", "answer": "32", "tolerance": 0.001},
                     {"blank": True, "prompt": "The next tree sees the residual $\\;?$", "format": "numeric", "answer": "18", "tolerance": 0.001}],
                     "explanation": "$30 + 0.1 \\cdot 20 = 32$. In each round, 10% of the leftovers disappear."}},
                {"id": "u-rate", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Part 4: Small steps, many trees",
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
                {"id": "u-we-gain", "type": "worked-example", "title": "How XGBoost judges a cut",
                 "data": [
                     {"label": "The idea", "content": "Each leaf gets a score: $\\frac{(\\text{sum of the residuals})^2}{n + \\lambda}$. A leaf is good if its residuals all point in the same direction, because then the sum is large."},
                     {"label": "Before the cut", "content": "The four days $-10, -6, 6, 10$ add up to 0. The score is 0: one common correction would be useless."},
                     {"label": "Cut in the middle", "content": "Left: the sum is $-16$. With $\\lambda = 1$: $\\frac{256}{3} \\approx 85.3$. The same on the right."},
                     {"label": "The gain", "content": "$\\frac12 (85.3 + 85.3 - 0) = 85.3$."},
                     {"label": "Cut after day 1", "content": "Left: $\\frac{100}{2} = 50$. Right: $\\frac{10^2}{4} = 25$. The gain is only $\\frac12 (50 + 25) = 37.5$."},
                     {"label": "The leaf values", "content": "Left: $\\frac{-16}{3} \\approx -5.33$, and not $-8$. The penalty holds back."},
                     {"label": "Is it worth it at all?", "content": "You can demand a minimum gain (`gamma`). If the best cut brings less than that, the leaf stays whole."}],
                 "meta": {"insight": "It's the same decision as with \"how much error is left\", only written differently, and with a brake built in. A leaf with a single day is held back by half, and one with a hundred days hardly at all."}},
                {"id": "u-viz-trust", "type": "visualizer", "title": "How much do we believe a leaf?",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 1, "max": 50, "label": "number of examples in the leaf"}, "y": {"min": 0, "max": 8.5, "label": "leaf value (the mean residual is 8)"},
                     "params": [{"name": "l", "min": 0, "max": 20, "step": 0.5, "value": 1, "label": "penalty λ"}, {"name": "n", "min": 1, "max": 50, "step": 1, "value": 2, "label": "your leaf"}],
                     "functions": [{"expr": "8", "label": "without a penalty", "color": GREY, "dashed": True}, {"expr": "8*x/(x + l)", "label": "with the penalty", "color": PURPLE}],
                     "points": [{"x": "n", "y": "8*n/(n + l)", "label": "you", "color": ORANGE}],
                     "instructions": "In every leaf, about 8 cups are missing on average. But an average of 2 days can be a coincidence. With $\\lambda = 1$, a leaf with 2 days gets $5.3$, and one with 50 days $7.8$. Raise the penalty to 20: now even 20 days are only believed by half."}}},
                {"id": "u-grid", "type": "comparison", "title": "A real tuning table: best error on new days (and the number of trees needed)",
                 "data": {"headers": ["", "rate 1", "rate 0.3", "rate 0.1", "rate 0.03"],
                          "items": [[f"depth {d}"] + [f"{GRID[d, q][0]} ({GRID[d, q][1]})" for q in (1, 0.3, 0.1, 0.03)] for d in (1, 2, 3, 6)]}},
                {"id": "u-we-grid", "type": "worked-example", "title": "What the table tells you",
                 "data": [
                     {"label": "The data", "content": "400 days for training, with 10 features, of which 5 matter. The noise is 2 cups, so nobody gets below 2."},
                     {"label": "Read the first column", "content": "With the rate 1, all depths are bad (3.0 to 3.7). With depth 6, the very first tree is the best, and everything after it does harm!"},
                     {"label": "Read a row", "content": "Depth 3: $3.50 \\to 2.55 \\to 2.47 \\to 2.47$. From $0.1$ to $0.03$, nothing is gained any more, but it takes three times as many trees."},
                     {"label": "Read a column", "content": "Rate $0.1$: depth 1 gives $2.59$, depth 3 gives $2.47$, and depth 6 only $2.76$. Stumps can't see that two features work together. Deep trees learn too much chance."},
                     {"label": "The choice", "content": "Rate $0.1$ and depth 3: about 100 trees. Good, and quick."}],
                 "meta": {"insight": "Notice that all the settings with a rate of $0.1$ or less and a small depth lie between $2.47$ and $2.60$. Gradient boosting is quite good-natured, as long as you stay away from the extremes."}},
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
                 "data": {"variant": "definition", "label": "Part 5: In practice, XGBoost, LightGBM and friends",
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
                {"id": "r-code-yes", "type": "runnable-code", "title": "Boosting with yes and no, in 25 lines",
                 "data": {"code": CODE_YES, "editable": True, "packages": [], "expectedOutput": OUT_YES}},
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
                {"id": "r-p4", "iconName": "calculator",
                 "instruction": "Four days, from cool to hot, with 5, 7, 6 and 18 cups. Do two complete rounds by hand with stumps and $\\eta = 0.5$. This time, find the best cut yourself. What does the model say about a day like day 2? How does the error change?",
                 "solution": "**Start:** the mean is 9. Residuals: $-4, -2, -3, 9$. The error is $\\frac{16 + 4 + 9 + 81}{4} = 27.5$.\n\n**Which cut?** After day 1: $88.7$ is left. After day 2: $2 + 72 = 74$. After day 3: left has the mean $-3$ and $1 + 1 + 0 = 2$ left, and right 0. Together 2, so this is the best one.\n\n**Tree 1:** left $-3$, right $+9$. Half a step: $7.5, 7.5, 7.5, 13.5$. Residuals: $-2.5, -0.5, -1.5, 4.5$. The error is $7.25$.\n\n**Tree 2:** the same cut again, with the means $-1.5$ and $4.5$. Predictions: $6.75, 6.75, 6.75, 15.75$. The error is $2.19$.\n\n**A day like day 2:** $9 - 1.5 - 0.75 = 6.75$ cups. The hot day pulled the mean up to 9 at the beginning, and the trees repair this step by step."},
                {"id": "r-p5", "iconName": "calculator",
                 "instruction": "Four customers: 1, 1, 0, 0. Start with the log-odds 0. The tree always cuts in the middle, and $\\eta = 0.25$. Calculate two rounds for the *left* side, with the conversion by $p(1 - p)$. Does the probability grow by the same amount both times? Why, or why not?",
                 "solution": "**Round 1:** $p = 0.5$, and the residuals are $0.5$ and $0.5$. The leaf value is $\\frac{1}{0.5} = 2$. The log-odds: $0 + 0.25 \\cdot 2 = 0.5$, so $p \\approx 0.62$.\n\n**Round 2:** the residuals are now $0.38$ each, and $p(1 - p) \\approx 0.235$. The leaf value is $\\frac{0.38}{0.235} \\approx 1.61$. The log-odds: $0.5 + 0.40 = 0.90$, so $p \\approx 0.71$.\n\nThe probability grew by 12 points first, and then only by 9. Less is missing, so the correction is smaller. Without early stopping, it would creep on towards 1 for ever, because these four customers can be separated perfectly (B2.5)."},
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
                    {"id": "pm-6", "type": "math-numerical",
                     "question": "The residuals of four days are $-3, -1, 2, 10$. You cut after the second day. What's the value of the right leaf (without a penalty)?",
                     "answer": "6", "tolerance": 0.001, "hint": "The mean of 2 and 10."},
                    {"id": "pm-7", "type": "math-numerical",
                     "question": "The same cut: which sum of squares is left on both sides together?",
                     "answer": "34", "tolerance": 0.001, "hint": "Left: the mean is $-2$, so $1 + 1$. Right: the mean is 6, so $16 + 16$."},
                    {"id": "pm-8", "type": "math-numerical",
                     "question": "A leaf holds the residuals 2, 3 and 40. The Huber loss has the limit 5. What's the leaf value (without a penalty)? (3 decimals)",
                     "answer": "3.333", "tolerance": 0.001, "hint": "The 40 only counts as 5."},
                    {"id": "pm-9", "type": "math-numerical",
                     "question": "A leaf holds 3 examples, and their residuals add up to 12. What's its score $\\frac{(\\text{sum})^2}{n + \\lambda}$ for $\\lambda = 1$?",
                     "answer": "36", "tolerance": 0.001, "hint": "$\\frac{144}{4}$"},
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
                    {"id": "pc-3", "type": "code-completion",
                     "instruction": "Write `best_cut(residuals)`: where should the stump cut? Try every position `k` from 1 to `n - 1` (the first `k` go to the left). Return the `k` for which the sum of the squared distances from the two means is the smallest.",
                     "initialCode": "def best_cut(residuals):\n    # TODO\n    pass\n\nprint(best_cut([-10, -6, 6, 10]), best_cut([-4, -2, -3, 9]))",
                     "solution": "def best_cut(residuals):\n    def left_over(part):\n        mean = sum(part) / len(part)\n        return sum((v - mean) ** 2 for v in part)\n    return min(range(1, len(residuals)), key=lambda k: left_over(residuals[:k]) + left_over(residuals[k:]))\n\nprint(best_cut([-10, -6, 6, 10]), best_cut([-4, -2, -3, 9]))",
                     "expected": "2 3",
                     "tests": "assert best_cut([-10, -6, 6, 10]) == 2\nassert best_cut([-4, -2, -3, 9]) == 3\nassert best_cut([8, 0, 0, 1, 0]) == 1\nassert best_cut([5, 1]) == 1\nassert best_cut([1, 1, 1, 1, 9, 9]) == 4, 'the sides can have different sizes'",
                     "hints": ["Write a small helper first: mean, and then the sum of the squared distances from it.", "`min(range(1, n), key=...)` returns the position with the smallest value."]},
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
