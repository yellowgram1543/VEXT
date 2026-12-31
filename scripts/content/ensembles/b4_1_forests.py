"""
Generates B4.1 "Bagging and Random Forests" (topics as in ISLP Ch. 8 and Géron Ch. 7, written in our own words).

Run from the repo root:
    python3 scripts/content/ensembles/b4_1_forests.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "ensembles", "chapters", "01-bagging-random-forests.json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


_ns = {}
_sol = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "01-bagging-random-forests.apply.py"), encoding="utf-8").read()
exec(_sol, _ns)
GIVEN = _sol[_sol.index("import numpy"):_sol.index("# ---- Solution ----")].rstrip()

# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
close = lambda a, b, tol=5e-4: abs(a - b) < tol
crowd = lambda n, p: sum(math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n // 2 + 1, n + 1))
assert close(crowd(3, 0.7), 0.784) and close(0.7**3, 0.343) and close(3 * 0.7**2 * 0.3, 0.441)
assert close(crowd(25, 0.7), 0.983) and close(crowd(3, 0.4), 0.352) and crowd(101, 0.4) < 0.03
assert close(crowd(3, 0.6), 0.648) and close(crowd(3, 0.8), 0.896)
var = lambda rho, s2, B: rho * s2 + (1 - rho) * s2 / B
assert var(0, 100, 25) == 4 and close(var(0.5, 1, 5), 0.6) and var(0, 8, 4) == 2 and 0.2 * 10 == 2
assert close(var(0.6, 1, 100), 0.604) and close(var(0.2, 1, 100), 0.208)
assert close((1 - 1 / 10) ** 10, 0.349) and close((1 - 1 / 1000) ** 1000, 0.368) and close(math.exp(-1), 0.368)
assert (1 - 1 / 2) ** 2 == 0.25 and math.sqrt(64) == 8 and close(300 * math.exp(-1), 110.4, 0.05)


def customers(n, rng):
    """The same data as in the Apply demo: 10 features, 5 useful ones, and 10% wrong labels."""
    X, y = rng.normal(size=(n, 10)), rng.integers(0, 2, n)
    X[:, :5] += np.outer(2 * y - 1, [1, 0.6, 0.6, 0.6, 0.6])
    return X, np.where(rng.random(n) < 0.1, 1 - y, y)


SIZES = [1, 3, 5, 9, 15, 25, 51, 101, 201]


def curves(rounds=5):
    rng, total = np.random.default_rng(1), np.zeros((2, len(SIZES)))
    for _ in range(rounds):
        (X, y), (V, v) = customers(300, rng), customers(1000, rng)
        trees = _ns["forest"](X, y, SIZES[-1], 3, rng)
        A = np.array([_ns["tree_predict"](t, X) for t, _ in trees])
        B = np.array([_ns["tree_predict"](t, V) for t, _ in trees])
        for k, s in enumerate(SIZES):
            total[:, k] += [np.mean(_ns["vote"](A[:s]) != y), np.mean(_ns["vote"](B[:s]) != v)]
    return [[round(float(e), 3) for e in row] for row in total / rounds]


TR_B, CV_B = curves()
print("curve", TR_B, CV_B)
assert CV_B[0] > CV_B[-1] + 0.1 and abs(CV_B[-1] - CV_B[-2]) < 0.01 and TR_B[-1] < 0.01

TRACE_CODE = """customers = ['Arun', 'Priya', 'Dev', 'Ravi', 'Sita']
drawn = [0, 3, 3, 1, 0]
sample = [customers[i] for i in drawn]
out = [c for i, c in enumerate(customers) if i not in drawn]
votes = ['chai', 'lassi', 'chai', 'chai', 'lassi']
chai = votes.count('chai')
share = chai / len(votes)
answer = 'chai' if share > 0.5 else 'lassi'"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {x: (list(c) if isinstance(c, list) else c) for x, c in ns.items() if x != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[3]["vars"]["out"] == ["Dev", "Sita"] and TRACE[6]["vars"]["share"] == 0.6
for step, note in zip(TRACE, [
        "Five known customers.",
        "Five random draws. After each one, the customer goes back into the pot.",
        "Ravi and Arun are in the sample twice.",
        "Dev and Sita weren't drawn. This tree has never seen them: a free test.",
        "Later, five trees vote on a new customer.",
        "Count the votes for chai.",
        "The share can be used as a probability.",
        "The majority wins."]):
    step["note"] = note

CODE_CROWD = """import random
random.seed(0)

def crowd(n, p, copy):
    # n helpers, each right with probability p. Some just repeat what the first one says.
    right = 0
    for _ in range(4000):
        first = random.random() < p
        votes = [first] + [first if random.random() < copy else random.random() < p for _ in range(n - 1)]
        right += sum(votes) > n / 2
    return right / 4000

print('helpers   all think alone   30% copy   60% copy   everyone copies')
for n in [1, 5, 25, 101]:
    print(f'{n:>7}   {crowd(n, 0.7, 0):>15.1%}   {crowd(n, 0.7, 0.3):>8.1%}   {crowd(n, 0.7, 0.6):>8.1%}   {crowd(n, 0.7, 1):>15.1%}')"""

CODE_BAG = """import math, random
random.seed(1)

def day():                               # hour of the day -> cups sold, with a lot of chance
    x = random.uniform(0, 10)
    return x, 20 + 10 * math.sin(x) + random.gauss(0, 5)

train = [day() for _ in range(150)]

def deep_tree(sample, x):                # one feature, no limit: practically the nearest known day
    return min(sample, key=lambda r: abs(r[0] - x))[1]

points = [i / 10 for i in range(5, 96)]
print('trees   average error against the true curve')
for trees in [1, 2, 5, 20, 100]:
    samples = [random.choices(train, k=len(train)) for _ in range(trees)]
    error = 0
    for x in points:
        guess = sum(deep_tree(s, x) for s in samples) / trees
        error += abs(guess - (20 + 10 * math.sin(x)))
    print(f'{trees:>5}   {error / len(points):.2f}')
error = sum(abs(deep_tree(train, x) - (20 + 10 * math.sin(x))) for x in points)
print(f'one tree with all the days: {error / len(points):.2f}')"""

OUT_CROWD, OUT_BAG = run(CODE_CROWD), run(CODE_BAG)
print(OUT_CROWD, OUT_BAG, sep="\n")

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = GIVEN + '''


# ---- Your part ----
def bootstrap(n, rng):
    # TODO: n random row numbers from 0 to n - 1, drawn WITH replacement (rng.integers)
    pass


def left_out(idx, n):
    # TODO: an array of n booleans: True for the rows that don't occur in idx
    pass


def vote(P):
    # TODO: P has one row per tree and one column per example, with the values 0 and 1.
    # Return 1 for each example where MORE than half of the trees say 1, else 0.
    pass


def forest(X, y, n_trees, max_features, rng):
    # TODO: a list with n_trees pairs (tree, idx): draw a bootstrap sample idx,
    # and grow a tree on exactly these rows (with grow(..., max_features, rng))
    pass


def forest_predict(trees, X):
    # TODO: let all the trees predict (tree_predict), and vote
    pass


def oob_accuracy(trees, X, y):
    # TODO: for each example, let only those trees vote that have NOT seen it (left_out).
    # Return the share of correct votes. Leave out examples that every tree has seen.
    pass


def permutation_importance(trees, X, y, rng, repeats=5):
    # TODO: for each feature: shuffle its column (rng.permutation) in a COPY of X, and measure how much
    # the accuracy of forest_predict drops. Average over the repeats. Return an array with one drop per feature.
    pass


def customers(n, rng):
    X, y = rng.normal(size=(n, 10)), rng.integers(0, 2, n)
    X[:, :5] += np.outer(2 * y - 1, [1, 0.6, 0.6, 0.6, 0.6])      # only the first 5 features say something about y
    return X, np.where(rng.random(n) < 0.1, 1 - y, y)       # 10% of the labels are wrong


rng = np.random.default_rng(0)
(X, y), (X_test, y_test) = customers(300, rng), customers(2000, rng)
if forest(X, y, 1, 3, rng) is not None:
    one = grow(X, y, 10, rng)
    print("one deep tree:             test", np.mean(tree_predict(one, X_test) == y_test))
    for name, m in [("bagging, all 10 features", 10), ("random forest, 3 features", 3)]:
        trees = forest(X, y, 100, m, rng)
        print(f"{name}:  test {np.mean(forest_predict(trees, X_test) == y_test):.3f}   out-of-bag {oob_accuracy(trees, X, y):.3f}")
    print("importance:", permutation_importance(trees, X_test, y_test, rng).round(3))
'''
M1_TESTS = """import numpy as np
_r = np.random.default_rng(0)
_i = bootstrap(1000, _r)
assert _i is not None, 'bootstrap returns nothing yet'
assert len(_i) == 1000 and _i.min() >= 0 and _i.max() <= 999
assert 600 < len(np.unique(_i)) < 665, 'draw WITH replacement: about 63% of the rows should occur'
assert not np.array_equal(_i, bootstrap(1000, _r)), 'every sample must be different: use the given rng'
assert left_out(np.array([0, 3, 3, 1, 0]), 5) is not None, 'left_out returns nothing yet'
assert list(left_out(np.array([0, 3, 3, 1, 0]), 5)) == [False, False, True, False, True]
_v = vote(np.array([[1, 0, 1, 1], [1, 0, 0, 1], [0, 1, 0, 1], [1, 0, 1, 0]]))
assert _v is not None, 'vote returns nothing yet'
assert list(_v) == [1, 0, 0, 1], 'one result per column. 2 of 4 is not more than half'"""
M2_TESTS = """import numpy as np
_r = np.random.default_rng(1)
_X, _y = _r.normal(size=(120, 5)), _r.integers(0, 2, 120)
_g = forest.__globals__
_calls, _old = [], _g['grow']
def _spy(X, y, max_features, rng):
    _calls.append((len(y), max_features)) if len(_calls) < 3 else None
    return _old(X, y, max_features, rng)
_g['grow'] = _spy
try:
    _f = forest(_X, _y, 3, 2, _r)
finally:
    _g['grow'] = _old
assert _f is not None, 'forest returns nothing yet'
assert len(_f) == 3 and _calls[0] == (120, 2), 'each tree gets as many rows as there are examples, and max_features'
assert not np.array_equal(_f[0][1], _f[1][1]), 'every tree needs its own sample'
for _t, _i in _f:
    assert (tree_predict(_t, _X[_i]) == _y[_i]).all(), 'a deep tree knows its own sample by heart. Are X and y drawn with the same idx?'
    _o = np.setdiff1d(np.arange(120), _i)
    assert (tree_predict(_t, _X[_o]) == _y[_o]).mean() < 0.8, 'the labels are random, so a tree cannot know the rows outside its sample. Did it see all the rows?'
_p = forest_predict([(0, None), (1, None), ((0, 0.0, 0, 1), None)], np.array([[-1.0], [1.0]]))
assert _p is not None, 'forest_predict returns nothing yet'
assert list(_p) == [0, 1], 'the trees say 0/0, 1/1 and 0/1'"""
M3_TESTS = """import numpy as np
_X, _y = np.array([[-1.0], [1.0], [2.0], [3.0]]), np.array([0, 1, 1, 0])
_f = [(1, np.array([0, 0, 1, 3])), ((0, 0.0, 0, 1), np.array([1, 1, 3, 3])), (0, np.array([1, 2, 2, 3]))]
_o = oob_accuracy(_f, _X, _y)
assert _o is not None, 'oob_accuracy returns nothing yet'
assert abs(_o - 1) < 1e-12, 'rows 1 and 3 are in every sample, so they are skipped. Row 0 may ask trees 1 and 2, and row 2 trees 0 and 1'
_f[1] = (0, _f[1][1])
assert abs(oob_accuracy(_f, _X, _y) - 0.5) < 1e-12, 'row 2 now gets the votes 1 and 0: not more than half'
_r = np.random.default_rng(2)
_X, _y = _r.normal(size=(150, 4)), _r.integers(0, 2, 150)
assert oob_accuracy(forest(_X, _y, 30, 2, _r), _X, _y) < 0.7, 'with random labels, the result must be near 0.5'
_Q = _r.normal(size=(400, 3))
_K, _z = _Q.copy(), (_Q[:, 1] > 0).astype(int)
_m = permutation_importance([((1, 0.0, 0, 1), None)], _Q, _z, _r)
assert _m is not None, 'permutation_importance returns nothing yet'
assert len(_m) == 3 and _m[0] == 0 and _m[2] == 0 and 0.4 < _m[1] < 0.6, 'only feature 1 matters: without it, the accuracy falls from 1 to about 0.5'
assert np.array_equal(_Q, _K), 'shuffle a copy, not the data itself'"""
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, dict(_ns))
_demo = run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("def customers"):])
print(_demo)
_acc = [float(line.split("test")[1].split()[0]) for line in _demo.split("\n")[:3]]
assert _acc[0] + 0.05 < _acc[1] < _acc[2]

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "en-bagging-rf",
    "slug": "01-bagging-random-forests",
    "title": "Bagging and Random Forests",
    "glossary": [
        {"term": "ensemble", "definition": "Several models whose predictions are combined into one."},
        {"term": "bootstrap", "definition": "Drawing a new dataset from the old one: same size, at random, and with replacement."},
        {"term": "bagging", "definition": "Training many models on bootstrap samples, and averaging them or letting them vote. Short for *bootstrap aggregating*."},
        {"term": "random forest", "definition": "Bagging with deep trees, where each question may only use a few randomly chosen features."},
        {"term": "out-of-bag error", "definition": "An honest error estimate without extra data: each example is judged only by the trees that haven't seen it."},
        {"term": "permutation importance", "definition": "How much worse the predictions get when the values of one feature are shuffled."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Five Pieces of Cardboard",
                 "content": "The nephew's cardboard was such a success that now all the cousins want one. Each of them watches the stall for one week and writes down their own questions.\n\nThe results are quite different. Asha asks first about the temperature. Rohan asks about the age. Little Kiran writes: \"Does he have an umbrella?\"\n\n\"Which one is right?\" asks Meena.\n\n\"None of them completely,\" says her niece. \"Each one has a few strange rules, because something strange happened in that week. But they're *different* strange rules. Let's ask all five for each customer, and do what the majority says.\"\n\nIt works surprisingly well. The coincidences of the single weeks cancel out. What stays is what everyone has seen.\n\n\"But next time, don't let them copy from each other,\" says the niece. \"Five times the same opinion is only *one* opinion.\"\n\nWith this sentence, she has understood the **random forest** better than many a textbook."},
                {"id": "u-crowd", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Why a crowd can be smarter",
                          "body": "Three helpers are each right in 70% of the cases, independently of each other. The majority decides. How often is it right?\n\n- All three right: $0.7^3 = 0.343$.\n- Exactly two right: $3 \\cdot 0.7^2 \\cdot 0.3 = 0.441$.\n\nTogether: **78.4%**. Better than each single one! With 25 helpers, it's already 98.3%.\n\nThere are two conditions:\n\n1. Each helper must be **better than chance**. With 40% each, the majority gets *worse* and worse.\n2. They must make **different mistakes**. If everyone copies from one, you're back at 70%.\n\nCombining several models is called an **[[ensemble]]**."}},
                {"id": "u-viz-crowd", "type": "visualizer", "title": "Three or five heads are better than one",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 1, "label": "how often one helper is right"},
                     "y": {"min": 0, "max": 1, "label": "how often the majority is right"},
                     "params": [{"name": "p", "min": 0, "max": 1, "step": 0.01, "value": 0.7, "label": "one helper"}],
                     "functions": [{"expr": "x", "label": "one helper alone", "color": GREY, "dashed": True},
                                   {"expr": "x^3 + 3*x^2*(1 - x)", "label": "3 helpers", "color": ORANGE},
                                   {"expr": "x^5 + 5*x^4*(1 - x) + 10*x^3*(1 - x)^2", "label": "5 helpers", "color": PURPLE}],
                     "points": [{"x": "p", "y": "p", "label": "1", "color": GREY}, {"x": "p", "y": "p^3 + 3*p^2*(1 - p)", "label": "3", "color": ORANGE},
                                {"x": "p", "y": "p^5 + 5*p^4*(1 - p) + 10*p^3*(1 - p)^2", "label": "5", "color": PURPLE}],
                     "instructions": "Right of $0.5$, the crowd is better than the single helper, and five are better than three. Now go below $0.5$: the crowd makes it worse. In the middle, voting changes nothing. All of this only holds if the helpers think independently."}}},
                {"id": "u-boot", "type": "callout",
                 "data": {"variant": "definition", "label": "Bagging: many datasets out of one",
                          "body": "We want many different trees, but we have only one dataset. The solution is the **[[bootstrap]]**: draw $N$ examples from your $N$ examples, at random and **with replacement**. Some occur twice or three times, and others not at all.\n\n**[[bagging]]** (*bootstrap aggregating*) works like this:\n\n1. Draw $B$ bootstrap samples.\n2. Train a model on each of them. For trees: **without a depth limit**.\n3. Classification: majority vote. Regression: mean.\n\nWhy deep trees, although they overfit? A deep tree has a low bias and a high variance (B1.3). Averaging lowers the variance and leaves the bias as it is. So we take models whose only problem is the variance."}},
                {"id": "u-we", "type": "worked-example", "title": "One sample, by hand",
                 "data": [
                     {"label": "Data", "content": "Five customers: Arun, Priya, Dev, Ravi, Sita."},
                     {"label": "Draw five times", "content": "The random numbers say: Arun, Ravi, Ravi, Priya, Arun. That's the first tree's dataset."},
                     {"label": "Left out", "content": "Dev and Sita. This tree doesn't know them."},
                     {"label": "Repeat", "content": "The second tree gets other customers, twice others, and other gaps. So it asks other questions."},
                     {"label": "Vote", "content": "For a new customer, three trees say chai, and two lassi. The forest says chai, with a share of 60%."}],
                 "meta": {"insight": "No new data was collected. The differences come only from drawing at random."}},
                {"id": "u-corr", "type": "callout",
                 "data": {"variant": "theorem", "label": "Averaging helps only as far as the trees differ",
                          "body": "Each tree has the variance $\\sigma^2$, and two trees have the correlation $\\rho$ (A5). Then the mean of $B$ trees has the variance\n\n$$\\rho\\,\\sigma^2 + \\frac{1 - \\rho}{B}\\,\\sigma^2.$$\n\n- The **second** part disappears with many trees.\n- The **first** part stays, no matter how many trees you take!\n\nWith $\\rho = 0.6$ and 100 trees, about 60% of the variance is left. With $\\rho = 0.2$, only about 21%.\n\nSo more trees aren't enough. We need trees that are *less similar*.",
                          "proof": "The variance of a sum is the sum of all variances and covariances. There are $B$ variances $\\sigma^2$ and $B(B-1)$ covariances $\\rho\\sigma^2$. Divide by $B^2$: $\\frac{\\sigma^2}{B} + \\frac{B-1}{B}\\rho\\sigma^2 = \\rho\\sigma^2 + \\frac{1-\\rho}{B}\\sigma^2$."}},
                {"id": "u-viz-corr", "type": "visualizer", "title": "The floor you can't get below",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 1, "max": 100, "label": "number of trees"},
                     "y": {"min": 0, "max": 1.05, "label": "variance that is left"},
                     "params": [{"name": "r", "min": 0, "max": 1, "step": 0.05, "value": 0.6, "label": "correlation of the trees"},
                                {"name": "b", "min": 1, "max": 100, "step": 1, "value": 10, "label": "trees"}],
                     "functions": [{"expr": "r + (1 - r)/x", "label": "variance of the mean", "color": PURPLE}, {"expr": "r", "label": "the floor", "color": GREY, "dashed": True}],
                     "points": [{"x": "b", "y": "r + (1 - r)/b", "label": "you", "color": ORANGE}],
                     "instructions": "With the correlation $0.6$, going from 20 to 100 trees hardly changes anything. Now lower the correlation: the floor drops, and suddenly many trees are worth it. At $1$, all the trees are the same, and even a thousand of them don't help."}}},
                {"id": "u-rf", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Random forest: forbid some of the questions",
                          "body": "If one feature is very strong, nearly every tree asks about it first. Then all the trees look alike, and $\\rho$ is large.\n\nThe **[[random forest]]** has a surprising remedy: before **each** question, draw a few features at random. The tree may only choose among these. Usual for classification is about $\\sqrt{d}$ of the $d$ features: 3 of 10, or 10 of 100.\n\nEach single tree gets a little *worse*, because it often isn't allowed to ask the best question. But the trees become so different that the forest as a whole gets *better*.\n\nIn scikit-learn, it's `max_features`. For regression, the default there is all the features, but it's worth trying fewer."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "You add more and more trees to a random forest: 100, 1,000, 10,000. What happens to the error on new data?",
                 "data": {"options": ["It falls to 0", "It falls at first, and then stays about the same", "It falls at first, and then rises again: overfitting", "It rises"],
                          "answer": "It falls at first, and then stays about the same.",
                          "explanation": "Each additional tree only makes the mean more stable. More trees don't make the model more flexible. So the number of trees isn't a knob that you have to tune carefully: take as many as your patience allows. That's very different from boosting (B4.2)."}},
                {"id": "u-viz-loss", "type": "visualizer", "title": "Share of errors for a growing forest",
                 "data": {"lens": "loss", "visualizerData": {
                     "labels": SIZES, "trainLoss": TR_B, "valLoss": CV_B, "xAxisLabel": "number of trees (300 customers, 10% wrong labels, average of 5 forests)"}}},
                {"id": "u-oob", "type": "callout",
                 "data": {"variant": "theorem", "label": "Free test data: out of the bag",
                          "body": "Each bootstrap sample leaves out about **37%** of the examples. For the tree of this sample, they're new!\n\nSo we can test without a validation set: for each example, only those trees vote that haven't seen it. The share of wrong votes is the **[[out-of-bag error]]** (OOB).\n\nWith 300 trees, every example is judged by about 110 of them. The result is usually close to cross-validation (B1.7), but without a single additional training run. In scikit-learn: `oob_score=True`.",
                          "proof": "In one draw, a certain example is missed with the probability $1 - \\frac1N$. In $N$ draws, it's always missed with $\\left(1 - \\frac1N\\right)^N$. For $N = 10$, that's $0.349$, and for large $N$, it approaches $\\frac1e \\approx 0.368$."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: inside and outside the bag",
                 "data": {"steps": [
                     {"content": "Five examples with the numbers 1 to 5. The draws are 2, 2, 5, 1, 5."},
                     {"blank": True, "prompt": "How many *different* examples are in the sample? $\\;?$", "format": "numeric", "answer": "3"},
                     {"blank": True, "prompt": "How many are out of the bag? $\\;?$", "format": "numeric", "answer": "2"},
                     {"content": "Four trees haven't seen example 3. Three of them say chai, and one says lassi."},
                     {"blank": True, "prompt": "The out-of-bag share for chai is $\\;?$", "format": "numeric", "answer": "0.75", "tolerance": 0.001}],
                     "explanation": "The examples 3 and 4 are missing in this sample. $\\frac34 = 0.75$."}},
                {"id": "u-imp", "type": "callout",
                 "data": {"variant": "definition", "label": "Which features matter?",
                          "body": "You can read one tree, but not 500. Still, you can ask the forest what's important:\n\n- **Impurity importance:** add up how much each feature has lowered the Gini impurity, over all the trees. Fast and always there (`feature_importances_`), but it favours columns with many different values (B3.5).\n- **[[permutation importance]]:** shuffle the values of *one* column in the test data. How much does the accuracy fall? If nothing happens, the forest doesn't need the feature.\n\nThe second way works for *every* model and measures what really counts: the quality on new data."}},
                {"id": "u-viz-one", "type": "visualizer", "title": "What a single deep tree looks like",
                 "data": {"lens": "boundary-painter", "visualizerData": {
                     "dataset": "moons", "seed": 5, "models": ["tree", "knn"], "params": {"tree": {"maxDepth": 7}, "knn": {"k": 15}}, "allowDrawing": True,
                     "instructions": "Scatter a few points of the wrong class. The deep tree gives each one its own box. In another sample, these points would be missing, and the box would be too. A forest averages over hundreds of such pictures: the boxes fade, and only the common shape stays. (The forest itself isn't drawn here. The smooth border of kNN with a large $k$ gives you an idea of the effect of averaging.)"}}},
                {"id": "u-counter", "type": "counterexample", "title": "100% in training, and that's fine?",
                 "meta": {"misconception": "My random forest has 100% training accuracy, so it's overfitted and I must limit the depth.",
                          "correction": "For a forest of deep trees, a training accuracy close to 100% is normal: each tree has seen about 63% of the examples and knows them by heart, so it votes correctly there. The number says nothing, neither good nor bad. Look at the out-of-bag error or at a test set instead. In our curve above, the training error is practically 0, and the error on new data is still much lower than for a single tree. Demanding more examples per leaf can still help if the labels are very noisy. Try it out!"}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "Four trees make completely independent errors, each with the variance 8. What's the variance of their mean?",
                          "format": "numeric", "answer": "2", "tolerance": 0.001,
                          "explanation": "$\\rho = 0$, so $\\frac{8}{4} = 2$."}},
                {"id": "u-table", "type": "comparison", "title": "From one tree to a forest",
                 "data": {"headers": ["", "One tree", "Bagging", "Random forest"],
                          "items": [["Data for each tree", "all", "bootstrap sample", "bootstrap sample"],
                                    ["Features per question", "all", "all", "a few, at random"],
                                    ["Depth", "limited", "unlimited", "unlimited"],
                                    ["Similarity of the trees", "–", "high", "lower"],
                                    ["Readable", "yes", "no", "no"],
                                    ["Usual quality", "medium", "good", "very good"]]}},
                {"id": "u-pitfall-corr", "type": "pitfall",
                 "meta": {"misconception": "Permutation importance 0 means that the feature has nothing to do with the target.",
                          "correction": "It only means that the forest can do without it. Suppose you have the temperature in Celsius and again in Fahrenheit. If you shuffle one of them, the forest simply uses the other one. So both look unimportant, although the temperature is the most important thing of all! With strongly related features, shuffle them together, or keep only one."}},
                {"id": "u-pitfall-group", "type": "pitfall",
                 "meta": {"misconception": "The out-of-bag error is always honest, because the tree hasn't seen the example.",
                          "correction": "It hasn't seen this *row*. But perhaps it has seen another row of the same customer, or the same day one minute later. Then the OOB error is far too optimistic, just like ordinary cross-validation (B1.7). For groups and time series, you need your own split."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "How far does the averaging go?",
                 "content": "**The bootstrap beyond forests.** Bradley Efron introduced it in 1979 for a different purpose: how uncertain is a number that you've computed from data? Draw 1,000 bootstrap samples, compute the number each time, and look at how much it varies. This works for a median, a correlation, or the accuracy of a model, without any formula (compare A5).\n\n**Extra trees.** *Extremely randomized trees* go one step further. They also choose the thresholds at random, and take the best of these random questions. The single trees get worse again, the correlation falls again, and training is faster.\n\n**Voting or averaging?** scikit-learn doesn't count votes, but averages the *probabilities* of the trees. For completely deep trees, it's the same, because each leaf is pure. For trees with a limit, it's usually a bit better.\n\n**A forest as a measure of similarity.** Count how often two examples land in the same leaf. That's a similarity learned from the data. You can find neighbours with it (B3.1), or strange cases (B5.5).\n\n**The limits.** The mean of staircases is a finer staircase, but still one. Beyond the edge of the training data, the forest stays constant, exactly like a single tree (B3.5).\n\nLeo Breiman presented bagging in 1996 and the random forest in 2001, building on Tin Kam Ho's idea of choosing features at random (1995).",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**The best first model for tables.** A random forest with the default settings is nearly always good. No scaling, hardly any tuning, robust to outliers in the features. Many teams train one first, and measure everything else against it.\n\n**Body tracking in games.** Around 2010, a well-known game console camera recognised body parts in depth images with random forests, in real time.\n\n**Science.** In remote sensing (which plants grow in this satellite image?) and in biology, forests are among the standard tools, because they manage with few examples and many features.\n\n**Fast on many processors.** Each tree is trained on its own. With 16 processor cores, it's nearly 16 times as fast (`n_jobs=-1`). Boosting can't do that so easily.\n\n**Knowing when you don't know.** If the trees disagree strongly, the prediction is uncertain. That's a cheap warning sign.\n\n**The principle goes further.** Large neural networks are also averaged: train five with different starting values and take the mean. It's called a *deep ensemble*, and the reason is exactly the same."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "Many models that are better than chance and make different mistakes are stronger together.",
                     "The bootstrap draws a new dataset with replacement. About 37% of the examples are left out.",
                     "Bagging averages deep trees. The variance falls, and the bias stays.",
                     "The more similar the trees, the less averaging helps.",
                     "A random forest allows only a few random features for each question, so the trees differ more.",
                     "More trees don't lead to overfitting. The error levels off.",
                     "The out-of-bag error is a free test, and permutation importance shows what matters."],
                     "formulas": ["\\rho\\sigma^2 + \\frac{1-\\rho}{B}\\sigma^2",
                                  "\\left(1 - \\frac1N\\right)^N \\approx 0.368",
                                  "p^3 + 3p^2(1-p)",
                                  "m \\approx \\sqrt{d}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "In the bag, out of the bag",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 5, "variable": "chai", "answer": "3"},
                                      {"atStep": 6, "variable": "share", "answer": "0.6"}]}},
                {"id": "r-code-crowd", "type": "runnable-code", "title": "Don't copy from each other",
                 "data": {"code": CODE_CROWD, "editable": True, "packages": [], "expectedOutput": OUT_CROWD}},
                {"id": "r-code-bag", "type": "runnable-code", "title": "Average the coincidences away",
                 "data": {"code": CODE_BAG, "editable": True, "packages": [], "expectedOutput": OUT_BAG}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["A single tree has the variance $\\sigma^2$.",
                                    "The mean of $B$ independent trees has the variance $\\frac{\\sigma^2}{B}$.",
                                    "The trees of a forest are trained on different bootstrap samples, so they're independent.",
                                    "So with enough trees, the variance falls to 0."],
                          "errorLine": 2,
                          "explanation": "All the samples come from the *same* data, so the trees resemble each other. The part $\\rho\\sigma^2$ stays."}},
                {"id": "r-matching", "type": "matching", "title": "Match the knob to its effect",
                 "data": {"left": ["More trees", "Fewer features per question", "Larger `min_samples_leaf`", "`oob_score=True`", "`n_jobs=-1`"],
                          "right": ["A more stable mean, but slower", "Trees become less similar", "Smoother trees, helpful with noisy labels", "Free error estimate", "Uses all the processor cores"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "If you only want to tune one thing, take the number of features per question."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "What's a bootstrap sample?", "back": "$N$ draws with replacement from $N$ examples."},
                     {"front": "How many examples are left out?", "back": "About 37%."},
                     {"front": "What does bagging lower?", "back": "The variance. The bias stays about the same."},
                     {"front": "What does a random forest add to bagging?", "back": "Only a few random features are allowed for each question."},
                     {"front": "Why does that help?", "back": "The trees become less similar, so averaging removes more variance."},
                     {"front": "Can too many trees overfit?", "back": "No. The error levels off."},
                     {"front": "Out-of-bag error", "back": "Each example is judged only by trees that haven't seen it."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain why a random forest gets better when you make each single tree worse.",
                          "minChars": 80,
                          "modelAnswer": "If all the trees may use every feature, nearly all of them start with the same strong question. Then they also make the same mistakes, and averaging can't remove them. With a random choice of features, each tree is a bit weaker, but they make different mistakes. In the mean, these cancel out, and this gain is larger than the loss of the single trees.",
                          "rubric": ["Without the restriction, the trees are very similar", "Similar mistakes don't cancel out", "The gain from diversity is larger than the loss of each tree"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Bagged trees have $\\sigma^2 = 1$ and $\\rho = 0.6$. A random forest has $\\sigma^2 = 1.2$ (worse trees!) but $\\rho = 0.2$. Compare the variance of the mean for 100 trees.",
                 "solution": "Bagging: $0.6 + \\frac{0.4}{100} = 0.604$. Forest: $0.2 \\cdot 1.2 + \\frac{0.8 \\cdot 1.2}{100} = 0.24 + 0.0096 \\approx 0.25$. Although each tree of the forest is 20% more restless, the forest as a whole is more than twice as calm. (The bias can rise a little through the restriction. That's why you should try several values of `max_features`.)"},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "A dataset has 1,000 features. Only 5 of them are useful. What happens to a random forest with $\\sqrt{1000} \\approx 32$ features per question?",
                 "solution": "For each question, 32 of the 1,000 features are drawn. The probability that at least one of the 5 useful ones is among them is only about $1 - 0.968^5 \\approx 15\\%$. So 85% of the questions concern pure noise, and the trees become very weak. Remedies: a larger `max_features`, or removing useless features beforehand, for example those with a permutation importance around 0. That's a case in which plain bagging can beat the default forest."},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "With 20 trees, how probable is it that a certain example is in *every* bootstrap sample and so gets no out-of-bag vote? And with 5 trees?",
                 "solution": "One sample contains the example with the probability of about $0.632$. In all 20: $0.632^{20} \\approx 0.0001$, practically never. With 5 trees: $0.632^5 \\approx 0.10$, so every tenth example has no vote. In addition, the other examples are judged by very few trees. So the OOB error is only useful with many trees: with few, it judges a much smaller forest than the one you really use, and looks too pessimistic."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "Three independent models are each right in 60% of the cases. How often is the majority right? (3 decimals)",
                     "answer": "0.648", "tolerance": 0.001, "hint": "$0.6^3 + 3 \\cdot 0.6^2 \\cdot 0.4$"},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "The trees have the variance 10 and the correlation $0.2$. What variance is left with infinitely many trees?",
                     "answer": "2", "tolerance": 0.001, "hint": "Only $\\rho\\sigma^2$ stays."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "A dataset has only 2 examples. How probable is it that the first one isn't in a bootstrap sample?",
                     "answer": "0.25", "tolerance": 0.001, "hint": "It must be missed twice."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "How many features per question does the rule $\\sqrt{d}$ give for 64 features?",
                     "answer": "8", "tolerance": 0.001, "hint": "The square root of 64."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "A forest has 300 trees and is trained on a large dataset. By about how many trees is each example judged out of the bag? (whole number)",
                     "answer": "110", "tolerance": 1.5, "hint": "$300 \\cdot 0.368$"},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `out_of_bag(items, draws)`: `draws` is a list of positions (a bootstrap sample). Return a list with all items that weren't drawn, in the original order.",
                     "initialCode": "def out_of_bag(items, draws):\n    # TODO\n    pass\n\nprint(out_of_bag(['a', 'b', 'c', 'd', 'e'], [1, 1, 4, 0, 4]))",
                     "solution": "def out_of_bag(items, draws):\n    drawn = set(draws)\n    return [item for i, item in enumerate(items) if i not in drawn]\n\nprint(out_of_bag(['a', 'b', 'c', 'd', 'e'], [1, 1, 4, 0, 4]))",
                     "expected": "['c', 'd']",
                     "tests": "assert out_of_bag(['a', 'b', 'c', 'd', 'e'], [1, 1, 4, 0, 4]) == ['c', 'd']\nassert out_of_bag([5, 6], [0, 1]) == []\nassert out_of_bag(['x', 'x', 'y'], [0, 0, 0]) == ['x', 'y'], 'go by the position, not by the value: two customers can have the same name'",
                     "hints": ["`enumerate` gives you the position and the item."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `oob_votes(votes, bags)`: the out-of-bag prediction for one example. `votes[t]` is the class given by tree `t`, and `bags[t]` says whether the example was in the sample of this tree (`True`). Return the most frequent class among the trees that haven't seen it, or `None` if there are none.",
                     "initialCode": "def oob_votes(votes, bags):\n    # TODO\n    pass\n\nprint(oob_votes(['chai', 'lassi', 'lassi', 'chai', 'chai'], [True, False, False, True, False]))",
                     "solution": "def oob_votes(votes, bags):\n    free = [v for v, seen in zip(votes, bags) if not seen]\n    return max(free, key=free.count) if free else None\n\nprint(oob_votes(['chai', 'lassi', 'lassi', 'chai', 'chai'], [True, False, False, True, False]))",
                     "expected": "lassi",
                     "tests": "assert oob_votes(['chai', 'lassi', 'lassi', 'chai', 'chai'], [True, False, False, True, False]) == 'lassi'\nassert oob_votes(['a', 'b'], [True, True]) is None, 'every tree has seen it'\nassert oob_votes(['a', 'b', 'b'], [False, True, True]) == 'a'",
                     "hints": ["First collect the votes of the trees with `False`."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Which models profit most from bagging?",
                     "options": ["Models with a high bias, such as a straight line", "Models with a high variance, such as deep trees", "All models equally", "Models that are already perfect"], "correctAnswer": 1,
                     "explanation": "Averaging removes variance. A straight line that doesn't fit remains one, even as the mean of a hundred."},
                    {"id": "pcon-2", "question": "All the trees of your forest start with the same feature. What do you try?",
                     "options": ["More trees", "A bigger training set", "A smaller depth", "Fewer features per question"], "correctAnswer": 3,
                     "explanation": "Then the strong feature is often not available, and the trees become more different."},
                    {"id": "pcon-3", "question": "You shuffle one column in the test data, and the accuracy stays the same. What do you conclude?",
                     "options": ["The forest doesn't need this feature, at least as long as the others are there", "The feature is the most important one", "The forest is overfitted", "The test set is too large"], "correctAnswer": 0,
                     "explanation": "Perhaps another column contains the same information."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements about random forests are true? Select all.",
             "options": ["Each tree is trained on a bootstrap sample", "The trees are built one after another, and each corrects the last one", "For each question, only some features are available", "Too many trees lead to overfitting", "They mainly lower the variance"],
             "correctAnswer": [0, 2, 4],
             "explanation": "Correcting one after another is boosting (B4.2). More trees only make the mean more stable."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "25 independent predictions each have the variance 100. What's the variance of their mean?",
             "correctAnswer": "4", "tolerance": 0.001,
             "explanation": "$\\frac{100}{25} = 4$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "The majority of many models is always better than a single one.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: if the models are worse than chance, or all make the same mistakes, voting doesn't help."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "Five trees have the variance 1 and the correlation $0.5$. What's the variance of their mean?",
             "correctAnswer": "0.6", "tolerance": 0.001,
             "explanation": "$0.5 + \\frac{0.5}{5} = 0.6$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "Why may each question in a random forest use only a few random features?",
             "options": ["To make each tree more accurate", "To need less data", "So that the trees can be read more easily", "So that the trees become more different, and their mistakes cancel out better"], "correctAnswer": 3,
             "explanation": "The correlation falls, and with it the part of the variance that averaging can't remove."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "Three independent models are each right in 80% of the cases. How often is the majority right? (3 decimals)",
             "correctAnswer": "0.896", "tolerance": 0.001,
             "explanation": "$0.512 + 3 \\cdot 0.64 \\cdot 0.2 = 0.896$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This \"forest\" isn't better than a single tree. Why?",
             "code": "for _ in range(100):\n    idx = rng.permutation(n)\n    trees.append(grow(X[idx], y[idx], X.shape[1], rng))",
             "options": ["100 trees aren't enough", "`permutation` only changes the order: every tree sees the same data and asks the same questions; draw with replacement", "`grow` needs the test data", "`idx` must be sorted"], "correctAnswer": 1,
             "explanation": "`rng.integers(0, n, n)` gives a bootstrap sample. In addition, use fewer features per question."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "A random forest: training accuracy 100%, out-of-bag 88%, test 87%. What do you say?",
             "options": ["Severe overfitting, the model is useless", "The test set is broken", "Everything's normal: the OOB value has predicted the test result well", "More trees will raise the test accuracy to 100%"], "correctAnswer": 2,
             "explanation": "Deep trees know their training data by heart. The OOB value is the honest one."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for a random forest.",
             "items": ["Repeat this for many trees", "Draw a bootstrap sample", "Let all the trees vote on a new example", "Grow a deep tree with random features at each question"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Draw, grow, repeat, vote."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"How does a random forest work, and why is it better than a single decision tree?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Many deep trees, each on a bootstrap sample, with a random choice of features at each split; then a vote or a mean",
                               "Averaging lowers the variance of unstable trees; the random features lower the correlation between them, so averaging helps more",
                               "The out-of-bag error is a free estimate, more trees don't overfit, and permutation importance shows which features matter"],
             "explanation": "The recipe, the reason, and the practical advantages."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Let the cousins vote.** Turn single trees into a random forest. A tree is given (it's like the one from B3.5, but faster), so you can concentrate on the idea of the forest.\n\n1. `bootstrap`, `left_out` and `vote`: draw, remember who's missing, and count votes.\n2. `forest` and `forest_predict`: a hundred trees, each with its own data.\n3. `oob_accuracy` and `permutation_importance`: a free test, and a look at what matters.\n\nCompare the three test results at the end, and check how close the out-of-bag values are. (With only 300 examples, a gap of a few percentage points is normal.) 10% of the labels are wrong on purpose, so nobody can get more than about 90%. The forest's lead over plain bagging is small, but it shows up again with other random seeds. Try a few! Which features does the forest find important, and which one most of all?",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Draw and vote", "description": "Bootstrap samples and majorities.", "tests": M1_TESTS},
                {"id": "m2", "title": "Plant a forest", "description": "Each tree gets its own data.", "tests": M2_TESTS},
                {"id": "m3", "title": "Test for free", "description": "Out-of-bag accuracy and importance.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
assert close(0.2 * 1.2 + 0.8 * 1.2 / 100, 0.2496) and close(1 - 0.968**5, 0.15, 0.001) and close(0.632**20, 0.0001, 5e-5) and close(0.632**5, 0.10, 0.002)
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], (_q["id"], run(_q["solution"]))

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
