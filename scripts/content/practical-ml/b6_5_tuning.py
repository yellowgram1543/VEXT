"""
Generates B6.5 "Hyperparameter Tuning" (topics as in the scikit-learn user guide and Géron Ch. 2, written in our own words).

Run from the repo root:
    python3 scripts/content/practical-ml/b6_5_tuning.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import os
import sys
import types
import warnings

import numpy as np

warnings.simplefilter("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "practical-ml", "chapters", "05-hyperparameter-tuning.json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6"


def run(code):
    """Runs the code in a real __main__ module, as in the browser (pickle needs that for classes)."""
    module, before, buf = types.ModuleType("__main__"), sys.modules["__main__"], io.StringIO()
    sys.modules["__main__"] = module
    try:
        with contextlib.redirect_stdout(buf):
            exec(code, module.__dict__)
    finally:
        sys.modules["__main__"] = before
    return buf.getvalue().rstrip("\n")


# Numbers used in the lesson (all checked)
assert round(1 - 0.95 ** 60, 2) == 0.95 and round(1 - 0.95 ** 14, 2) == 0.51 and 3 * 3 * 3 * 3 == 81 and 4 * 3 * 5 + 1 == 61 and 5 * 61 == 305
assert 20 * 5 + 1 == 101 and 5 * 101 == 505 and 3 * (10 * 5 + 1) == 153 and 6 ** 3 == 216 and 40 * 5 + 1 == 201 and 1 - 0.5 ** 3 == 0.875
assert 10 ** ((-3 + 1) / 2) == 0.1 and 10 ** ((-4 + 0) / 2) == 0.01 and 32 * 1 + 16 * 2 + 8 * 4 + 4 * 8 + 2 * 16 == 160 and 32 * 16 == 512
assert round((1 - 0.1) / (1000 - 0.1), 4) == 0.0009

TRACE_CODE = """folds, minutes = 5, 2
depths, rates = [2, 4, 6, 8], [0.01, 0.1, 1]
settings = len(depths) * len(rates)
one_search = settings * folds + 1
nested = folds * one_search
hours = round(nested * minutes / 60, 1)"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {x: (list(q) if isinstance(q, list) else q) for x, q in ns.items() if x != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[3]["vars"]["one_search"] == 61 and TRACE[4]["vars"]["nested"] == 305 and TRACE[5]["vars"]["hours"] == 10.2
for step, note in zip(TRACE, ["5 folds, and 2 minutes per training.", "Two knobs, with 4 and 3 values.", "Every combination: the numbers multiply.", "Every setting is trained once per fold, and the best one again at the end.", "Nested: the whole search runs once in each outer fold.", "A small grid already costs a whole day of work."]):
    step["note"] = note

CODE_GRID = """import numpy as np
rng = np.random.default_rng(0)

def missed(tries, best):
    # only the first two knobs matter; how far away from the best score is the best try?
    return np.min(np.sum((tries[:, :2] - best) ** 2, axis=1))

levels = np.array([1 / 6, 3 / 6, 5 / 6])                                  # 3 values per knob, evenly spread
grid = np.array([[a, b, c, d] for a in levels for b in levels for c in levels for d in levels])

grid_miss, random_miss = [], []
for _ in range(2000):
    best = rng.random(2)                                                  # nobody knows where the best point is
    grid_miss.append(missed(grid, best))
    random_miss.append(missed(rng.random((len(grid), 4)), best))

print('tries:', len(grid), 'each')
print('different values tried per knob:  grid', len(levels), ' random', len(grid))
print(f'average distance from the best score:  grid {np.mean(grid_miss):.4f}  random {np.mean(random_miss):.4f}')"""

CODE_LUCK = """import numpy as np
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score
from sklearn.tree import DecisionTreeClassifier

rng = np.random.default_rng(0)
spaces = {'max_depth': [1, 2, 3, 4, 5], 'max_features': [1, 2, 3], 'random_state': range(100)}
reported, nested = [], []
for i in range(5):
    X, y = rng.normal(size=(60, 10)), rng.permutation(np.repeat([0, 1], 30))      # pure chance: nothing can be learned here!
    search = RandomizedSearchCV(DecisionTreeClassifier(), spaces, n_iter=30, cv=KFold(5), random_state=i)
    reported.append(search.fit(X, y).best_score_)
    nested.append(cross_val_score(search, X, y, cv=KFold(5)).mean())

print('average over 5 datasets of pure chance')
print(f'the best of 30 settings reports:  {np.mean(reported):.0%}')
print(f'nested cross-validation reports:  {np.mean(nested):.0%}')"""

OUT_GRID, OUT_LUCK = run(CODE_GRID), run(CODE_LUCK)
print(OUT_GRID, OUT_LUCK, sep="\n")

APPLY_STARTER = '''import math

import numpy as np
from scipy.stats import loguniform, randint
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score


def log_uniform(low, high, n, rng):
    # TODO: draw the exponents evenly between log10(low) and log10(high), then compute 10 ** exponent
    pass


def tries_needed(share, confidence):
    # TODO: how many random tries until at least one is among the best `share`, with this confidence?
    # Solve 1 - (1 - share) ** n >= confidence, and round up (math.ceil).
    pass


def random_search(model, spaces, n_iter):
    # TODO: a RandomizedSearchCV (not fitted yet) with KFold(3, shuffle=True, random_state=0),
    # scoring="neg_root_mean_squared_error" and random_state=0
    pass


def nested_error(search, X, y):
    # TODO: cross_val_score of the whole search, with KFold(4, shuffle=True, random_state=1)
    # and the same scoring. Return the mean as a positive number.
    pass


def best_round(errors, patience):
    # TODO: go through the errors. Stop when `patience` rounds in a row brought no new best.
    # Return the number of the best round so far (the first round is 1).
    pass


def trees_needed(model, X_val, y_val, patience):
    # TODO: the RMSE after each tree (model.staged_predict(X_val) gives the predictions), then best_round
    pass


def orders(n, rng):
    X = rng.uniform(0, 1, (n, 6))                                   # only the first four matter
    y = 20 + 10 * np.sin(np.pi * X[:, 0] * X[:, 1] * 2) + 20 * (X[:, 2] - 0.5) ** 2 + 8 * X[:, 3] + rng.normal(0, 2, n)
    return X, y


rng = np.random.default_rng(0)
(X, y), (X_test, y_test) = orders(240, rng), orders(2000, rng)
rmse = lambda model: np.sqrt(np.mean((model.predict(X_test) - y_test) ** 2))
if log_uniform(0.01, 1, 3, np.random.default_rng(0)) is not None:
    print("learning rates to try:", log_uniform(0.01, 1, 6, np.random.default_rng(0)).round(3))
    print("tries for the top 5%, 95% sure:", tries_needed(0.05, 0.95))
print(f"without tuning:   test error {rmse(GradientBoostingRegressor(random_state=0).fit(X, y)):.2f}")
spaces = {"learning_rate": loguniform(0.01, 1), "max_depth": randint(1, 7), "n_estimators": randint(20, 120), "subsample": [0.5, 0.75, 1.0]}
search = random_search(GradientBoostingRegressor(random_state=0), spaces, 15)
if search is not None:
    search.fit(X, y)
    print("best setting:", {k: round(float(v), 3) for k, v in search.best_params_.items()})
    print(f"search reports:   {-search.best_score_:.2f}")
    print(f"tuned:            test error {rmse(search):.2f}")
    if nested_error(search, X, y) is not None:
        print(f"nested reports:   {nested_error(search, X, y):.2f}   (this takes a while)")
if best_round([3, 2, 1], 2) is not None:
    train, val = np.arange(240) < 180, np.arange(240) >= 180
    for rate in [0.5, 0.1, 0.03]:
        model = GradientBoostingRegressor(n_estimators=500, learning_rate=rate, max_depth=3, random_state=0).fit(X[train], y[train])
        n = trees_needed(model, X[val], y[val], 20)
        if n is not None:
            print(f"learning rate {rate}: stop at {n} trees")
'''
M1_TESTS = """import numpy as np
_v = log_uniform(0.001, 10, 4000, np.random.default_rng(0))
assert _v is not None, 'log_uniform returns nothing yet'
assert np.shape(_v) == (4000,) and 0.001 <= np.min(_v) and np.max(_v) <= 10
assert 0.21 < np.mean(_v < 0.01) < 0.29 and 0.21 < np.mean(_v > 1) < 0.29, 'each factor of 10 must get about the same number of tries'
_n = tries_needed(0.05, 0.95)
assert _n is not None, 'tries_needed returns nothing yet'
assert _n == 59 and tries_needed(0.5, 0.9) == 4 and tries_needed(0.1, 0.99) == 44"""
M2_TESTS = """import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
_g = np.random.default_rng(0)
_X = _g.normal(size=(60, 2))
_y = 3 * _X[:, 0] + _g.normal(0, 0.5, 60)
_s = random_search(Ridge(), {'alpha': loguniform(1e-3, 1e4)}, 8)
assert _s is not None, 'random_search returns nothing yet'
assert not hasattr(_s, 'best_params_'), 'return the search without fitting it'
_s.fit(_X, _y)
assert len(_s.cv_results_['params']) == 8 and _s.n_splits_ == 3, 'use n_iter and three folds'
_b = -cross_val_score(Ridge(**_s.best_params_), _X, _y, cv=KFold(3, shuffle=True, random_state=0), scoring='neg_root_mean_squared_error').mean()
assert abs(-_s.best_score_ - _b) < 1e-9, 'use the given folds and scoring'
_a = random_search(Ridge(), {'alpha': loguniform(1e-3, 1e4)}, 8).fit(_X, _y)
assert _a.best_params_ == _s.best_params_, 'the search must be repeatable: random_state=0'
_t = random_search(KNeighborsRegressor(), {'n_neighbors': randint(1, 30)}, 6)
_e = nested_error(_t, _X, _y)
assert _e is not None, 'nested_error returns nothing yet'
_w = []
for _i, _j in KFold(4, shuffle=True, random_state=1).split(_X):
    _p = random_search(KNeighborsRegressor(), {'n_neighbors': randint(1, 30)}, 6).fit(_X[_i], _y[_i]).predict(_X[_j])
    _w.append(np.sqrt(np.mean((_p - _y[_j]) ** 2)))
assert abs(_e - np.mean(_w)) < 1e-9, 'the whole search must run again in each of the four outer folds'"""
M3_TESTS = """import numpy as np
_r = best_round([5, 4, 3, 3.5, 3.6, 1], 2)
assert _r is not None, 'best_round returns nothing yet'
assert _r == 3, 'after two rounds without a new best, stop. The 1 at the end is never seen'
assert best_round([5, 4, 3, 3.5, 3.6, 1], 3) == 6, 'with more patience, the last round is reached'
assert best_round([3, 2, 1], 5) == 3 and best_round([1, 2, 3], 1) == 1
assert best_round([2, 2, 2, 1], 2) == 1, 'an equal error is not a new best'
_g = np.random.default_rng(0)
_X, _y = _g.normal(size=(80, 2)), _g.normal(size=80)
_y = _y + 3 * _X[:, 0]
_m = GradientBoostingRegressor(n_estimators=60, learning_rate=0.3, random_state=0).fit(_X[:50], _y[:50])
_n = trees_needed(_m, _X[50:], _y[50:], 60)
assert _n is not None, 'trees_needed returns nothing yet'
assert _n == 1 + int(np.argmin([np.mean((_p - _y[50:]) ** 2) for _p in _m.staged_predict(_X[50:])]))
class _Fake:
    def staged_predict(self, X):
        return iter([np.full(4, v) for v in (3.0, 2.0, 2.5, 2.6, 1.0)])
assert trees_needed(_Fake(), np.zeros((4, 1)), np.zeros(4), 2) == 2, 'use best_round with patience, and not the smallest error of all'"""
_sol = open(os.path.join(HERE, "solutions", "05-hyperparameter-tuning.apply.py"), encoding="utf-8").read()
for _q in (M1_TESTS, M2_TESTS, M3_TESTS):
    run(_sol + "\n" + _q)
print(run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("def orders"):]))

# Early stopping curves for the picture
from sklearn.ensemble import GradientBoostingRegressor
_ns = {}
exec(APPLY_STARTER[APPLY_STARTER.index("def orders"):APPLY_STARTER.index("(X, y)")], {"np": np}, _ns)
_g = np.random.default_rng(5)
_X, _y = _ns["orders"](240, _g)
_y = _y + _g.normal(0, 5, 240)      # a noisy day: here, too many trees really hurt
_m = GradientBoostingRegressor(n_estimators=200, learning_rate=0.2, max_depth=4, random_state=0).fit(_X[:180], _y[:180])
_tr, _va = [[float(np.sqrt(np.mean((p - _y[a]) ** 2))) for p in _m.staged_predict(_X[a])] for a in (slice(0, 180), slice(180, 240))]
ROUNDS = [1, 2, 3, 5, 8, 12, 16, 20, 30, 40, 60, 80, 120, 160, 200]
TRAIN, VAL = [[round(c[r - 1], 2) for r in ROUNDS] for c in (_tr, _va)]
assert int(np.argmin(_va)) + 1 == 25 and TRAIN[-1] < 0.05 and VAL[-1] > min(_va) + 0.15

# More numbers used in the lesson
assert 199 // 5 == 39 and round(1 - 0.9 ** 39, 2) == 0.98 and round(1 - 0.95 ** 39, 2) == 0.86 and 4 * (15 * 3 + 1) == 184 and 216 * 5 + 1 == 1081
assert round(float(np.random.default_rng(0).normal(size=(20000, 40)).max(axis=1).mean()), 1) == 2.2 and round(float(np.random.default_rng(0).normal(size=(20000, 100)).max(axis=1).mean()), 1) == 2.5

P = lambda *steps: {"orientation": "horizontal", "steps": [{"id": f"s{i}", "label": a, "type": t, "status": s, "description": d} for i, (a, t, s, d) in enumerate(steps, 1)]}
chapter = {
    "id": "pm-tuning",
    "slug": "05-hyperparameter-tuning",
    "title": "Hyperparameter Tuning",
    "glossary": [
        {"term": "hyperparameter", "definition": "A setting that you choose before the training, such as the depth of a tree or the learning rate."},
        {"term": "grid search", "definition": "Trying every combination from fixed lists of values."},
        {"term": "random search", "definition": "Trying a fixed number of randomly drawn combinations."},
        {"term": "nested cross-validation", "definition": "A cross-validation around the whole search, to measure honestly how well \"tune and train\" works."},
        {"term": "early stopping", "definition": "Ending the training when the error on validation data hasn't improved for a while."},
        {"term": "patience", "definition": "How many rounds without improvement you allow before you stop."},
    ],
    "stages": {
        "understand": {"blocks": [
            {"id": "u-story", "type": "story", "title": "Five Knobs on a New Stove",
             "content": "Meena has a new stove with five knobs: flame, time, lid, height, air. The manual is in a language nobody can read.\n\nThe helper has a plan. \"Three positions for each knob, and we try *everything*!\" He takes a pen and calculates. $3 \\cdot 3 \\cdot 3 \\cdot 3 \\cdot 3 = 243$ pots of chai. \"Hm.\"\n\n\"In the evening, I'd have drunk 243 cups and still know only three positions of the flame\", says Meena. \"Turn all the knobs *at random*, twenty times. Write down each one. Then we look at what the good ones have in common.\"\n\nAfter twenty pots, it's clear: only the flame and the time matter. The other three hardly make a difference.\n\n\"Number 14 was the best!\" shouts the helper. \"Nobody makes better chai!\" Meena smiles. \"Maybe number 14 was also just lucky. Cook it again tomorrow, for customers who haven't tasted any of the twenty. Then we'll know.\""},
            {"id": "u-idea", "type": "callout", "data": {"variant": "key-idea", "label": "Learned or chosen?",
             "body": "- **Parameters** are learned by the model itself: the weights of a line, the splits of a tree.\n- **[[hyperparameter]]s** are set by *you* before the training: the depth of the tree, the penalty $\\lambda$, the learning rate, the number of neighbours.\n\nWhy can't the model learn the depth on the training data, too? Because deeper always looks better there (B1.3). You need data that the training hasn't seen. So tuning means:\n\n1. Choose a setting.\n2. Measure it with cross-validation (B1.7).\n3. Repeat, and take the best one."}},
            {"id": "u-grid", "type": "callout", "data": {"variant": "definition", "label": "Grid search: try everything",
             "body": "In a **[[grid search]]**, you write down a list of values for each knob, and every combination is tried:\n\n```python\ngrid = {\"max_depth\": [2, 4, 6, 8], \"learning_rate\": [0.01, 0.1, 1]}\nGridSearchCV(model, grid, cv=5)\n```\n\nThese are $4 \\cdot 3 = 12$ settings, times 5 folds, plus 1 training at the end: 61 trainings.\n\nWith one or two knobs, that's fine. But each additional knob *multiplies* the work. With 6 values each, three knobs already need 216 settings."}},
            {"id": "u-random", "type": "callout", "data": {"variant": "definition", "label": "Random search: roll the dice",
             "body": "In a **[[random search]]**, you give a *range* for each knob, and a number of tries:\n\n```python\nspaces = {\"max_depth\": randint(1, 9),\n          \"learning_rate\": loguniform(0.01, 1)}\nRandomizedSearchCV(model, spaces, n_iter=40, cv=5)\n```\n\nThat sounds careless, but it's usually better. In most problems, only one or two knobs really matter, and you don't know which ones. A grid of $3 \\cdot 3 \\cdot 3 \\cdot 3 = 81$ settings tests only **3 different values** of the important knob, again and again. 81 random tries test **81 different values**.\n\nAnd you can stop at any time, or add more tries later."}},
            {"id": "u-we", "type": "worked-example", "title": "How many tries are enough?", "data": [
                {"label": "Goal", "content": "We want at least one try among the best 5% of all the settings in our range."}, {"label": "One try", "content": "It misses with the probability $0.95$."},
                {"label": "60 tries", "content": "All of them miss with the probability $0.95^{60} \\approx 0.05$."}, {"label": "Result", "content": "With about 95% probability, at least one hits."}],
             "meta": {"insight": "The number of knobs doesn't appear in this calculation! But careful: it only says \"among the best 5% of your range\". If the range is bad, the best 5% are bad, too."}},
            {"id": "u-viz-hit", "type": "visualizer", "title": "The chance of a good hit", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": 0, "max": 100, "label": "number of random tries"}, "y": {"min": 0, "max": 1, "label": "chance of at least one hit"},
                "params": [{"name": "q", "min": 0.01, "max": 0.5, "step": 0.01, "value": 0.05, "label": "share of settings that count as good"}, {"name": "n", "min": 1, "max": 100, "step": 1, "value": 60, "label": "tries"}],
                "functions": [{"expr": "1 - exp(x*log(1 - q))", "label": "chance", "color": PURPLE}],
                "points": [{"x": "n", "y": "1 - exp(n*log(1 - q))", "label": "you", "color": ORANGE}],
                "instructions": "With 14 tries, you already have a chance of about 50% to hit the best 5%. With 60, it's about 95%. After that, more tries hardly help. If you want one of the best 1% instead, 60 tries are far from enough: move the share to $0.01$."}}},
            {"id": "u-log", "type": "callout", "data": {"variant": "key-idea", "label": "Search in powers of ten",
             "body": "For the learning rate or a penalty, the step from 0.001 to 0.01 matters as much as the one from 0.1 to 1. So draw the *exponent* evenly, and not the value.\n\nIf you draw evenly between 0.1 and 1,000, less than 0.1% of the tries are below 1. A whole region is practically never tested! On a log scale, each factor of ten gets the same share: 25% here.\n\nThe middle between $10^{-3}$ and $10^{1}$ is then $10^{-1} = 0.1$.\n\n**If the best value lies at the edge** of your range, the really best one is probably outside. Extend the range and search again."}},
            {"id": "u-viz-log", "type": "visualizer", "title": "A typical curve on a log scale", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": -4, "max": 4, "label": "exponent of the penalty (-2 means 0.01)"}, "y": {"min": 0, "max": 1, "label": "validation error"},
                "params": [{"name": "e", "min": -4, "max": 4, "step": 0.5, "value": -3, "label": "your exponent"}],
                "functions": [{"expr": "0.2 + 0.25/(1 + exp(2.5*(x + 1))) + 0.6/(1 + exp(0-(2*(x - 2))))", "label": "validation error", "color": PURPLE}],
                "points": [{"x": "e", "y": "0.2 + 0.25/(1 + exp(2.5*(e + 1))) + 0.6/(1 + exp(0-(2*(e - 2))))", "label": "you", "color": ORANGE}],
                "instructions": "On the left, the penalty is too weak (overfitting), and on the right it's too strong (underfitting). In between, there's a wide, flat valley. So you don't have to hit the best value exactly: the right power of ten is nearly always enough. First search roughly, then finer in the valley. (An invented, but typical curve.)"}}},
            {"id": "u-fill", "type": "fill-step", "title": "Your turn: what does the search cost?", "data": {"steps": [
                {"content": "A random search tries 40 settings with 5 folds. At the end, the best one is trained again on all the training data."},
                {"blank": True, "prompt": "Number of trainings in total $\\;?$", "format": "numeric", "answer": "201", "tolerance": 0.5},
                {"content": "Now a grid with three knobs and 6 values each."},
                {"blank": True, "prompt": "Number of settings $\\;?$", "format": "numeric", "answer": "216", "tolerance": 0.5}], "explanation": "$40 \\cdot 5 + 1 = 201$, and $6^3 = 216$. With 5 folds, the grid needs 1,081 trainings, more than five times as many."}},
            {"id": "u-luck", "type": "callout", "data": {"variant": "theorem", "label": "The best result is also the luckiest",
             "body": "Each cross-validation score is a bit off by chance. If you take the *best* of many scores, you also pick the one with the most luck. So **`best_score_` is too optimistic**, and the more settings you try, the worse it gets.\n\nIn the next stage, you'll see it with pure chance data: the best of 30 settings reports 61%, although only 50% is possible.\n\nThe chosen setting may still be a good one. Only its *score* must not go into the report.",
             "proof": "Take 40 settings that are all equally good, with scores that fluctuate with a standard deviation of 2 points. The largest of 40 normal random numbers lies on average about 2.2 standard deviations above the mean. So the winner looks more than 4 points better than it is, and there wasn't even a difference."}},
            {"id": "u-viz-luck", "type": "visualizer", "title": "How much luck is in the winner?", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": 2, "max": 1000, "label": "number of settings tried (all equally good)"}, "y": {"min": 0, "max": 20, "label": "winner looks better by (points)"},
                "params": [{"name": "s", "min": 0.5, "max": 5, "step": 0.5, "value": 2, "label": "fluctuation of a score (points)"}, {"name": "k", "min": 2, "max": 1000, "step": 1, "value": 40, "label": "settings"}],
                "functions": [{"expr": "s*sqrt(2*log(x))", "label": "rough upper estimate", "color": PURPLE}],
                "points": [{"x": "k", "y": "s*sqrt(2*log(k))", "label": "you", "color": ORANGE}],
                "instructions": "This rule of thumb $s\\sqrt{2 \\ln k}$ is slightly too high, but the shape is right. A few settings already bring a lot of luck, and after that it grows slowly. The fluctuation matters more: with little data, the scores fluctuate strongly, and the winner is mostly lucky. More data makes the search more honest."}}},
            {"id": "u-nested", "type": "callout", "data": {"variant": "definition", "label": "How to get an honest number",
             "body": "**With enough data:** set a test set aside at the very beginning. Search only on the rest. At the end, test **once**.\n\n**With little data:** **[[nested cross-validation]]**. The outer cross-validation holds back one fold each time. Within the other folds, the *whole search* runs, and its winner is tested on the fold that was held back:\n\n```python\nsearch = RandomizedSearchCV(pipe, spaces, n_iter=20, cv=5)\ncross_val_score(search, X, y, cv=5)\n```\n\nThe result doesn't judge one setting, but your whole *method*: \"search like this, then train\". It's allowed that each outer fold finds a different winner.\n\nIt's expensive: $5 \\cdot (20 \\cdot 5 + 1) = 505$ trainings."}},
            {"id": "u-viz-nested", "type": "visualizer", "title": "One round of the nested version", "data": {"lens": "pipeline", "visualizerData": P(
                ("Hold back", "data", "completed", "one outer fold"), ("Search", "transform", "completed", "with inner folds, on the rest"), ("Train", "model", "active", "the winner, on the rest"), ("Test", "output", "pending", "on the fold held back"))}},
            {"id": "u-prediction", "type": "prediction-prompt", "content": "The search reports an error of 3.36, and the nested cross-validation reports 3.57. Which number do you tell your boss?",
             "data": {"options": ["3.36, because it's the best", "3.57", "The mean of both", "Neither of them"], "answer": "3.57.", "explanation": "3.36 has already helped to choose the winner, so it contains luck. But don't forget: 3.57 comes from models with slightly less training data, so it may be a little too pessimistic."}},
            {"id": "u-early", "type": "callout", "data": {"variant": "definition", "label": "Early stopping: tune while training",
             "body": "For models that learn in rounds (boosting, neural networks), you don't have to *search* for the number of rounds. Watch the error on validation data after each round, and stop when it no longer gets better: **[[early stopping]]**.\n\nSince the error wobbles, you wait for a few rounds: the **[[patience]]**. With a patience of 20, you stop after 20 rounds without a new best value, and take the best round.\n\nThat saves one knob and a lot of time. And watch out: the validation data has now been used for a choice. So it can't be the test data any more.\n\nIn the picture below, the training error falls to almost 0. But the validation error is lowest after about 25 trees, and then slowly rises again."}},
            {"id": "u-viz-early", "type": "visualizer", "title": "When should we have stopped?", "data": {"lens": "loss", "visualizerData": {"labels": ROUNDS, "trainLoss": TRAIN, "valLoss": VAL, "xAxisLabel": "number of trees (delivery times with a lot of noise)"}}},
            {"id": "u-counter", "type": "counterexample", "title": "Three weeks for 0.1 minutes",
             "meta": {"misconception": "With enough tuning, I get the best model.",
                      "correction": "In the Apply stage, tuning improves the test error from 3.49 to 3.36 minutes. That's nice, but not a miracle, and nobody can get below 2 there, because that much is pure noise. Good libraries have sensible default values. A useful new feature (B6.1), cleaned labels, or twice as much data usually bring much more. So tune at the end, with a fixed time budget, and not at the beginning."}},
            {"id": "u-qc", "type": "quick-check", "data": {"question": "The validation errors are 9, 7, 6, 6.5, 6.2, 6.1, 5. The patience is 3. Which round do you keep (the first one is 1)?", "format": "numeric", "answer": "3", "tolerance": 0.001, "explanation": "After round 3 (error 6), three rounds bring no new best value, so you stop after round 6. The 5 in round 7 is never seen. That's the price of too little patience."}},
            {"id": "u-table", "type": "comparison", "title": "Which kind of search?", "data": {"headers": ["Method", "Good for", "Careful"], "items": [
                ["Grid", "one or two knobs, few values", "explodes with more knobs"], ["Random", "nearly everything; the standard", "needs sensible ranges"], ["Halving", "many settings, much data", "slow starters are thrown out early"], ["Model-based (Bayesian)", "each training is expensive", "extra library, harder to run in parallel"], ["Early stopping", "number of rounds", "needs its own validation data"]]}},
            {"id": "u-pitfall-test", "type": "pitfall", "meta": {"misconception": "I tested ten versions on the test set, and publish the best one with its score.",
                "correction": "Then the test set was part of your search, and its score contains luck. It's like taking an exam ten times and showing only the best mark. If it has already happened, be honest about it, and collect fresh data for a last test. For the future: compare versions with cross-validation, and open the test set once."}},
            {"id": "u-pitfall-pre", "type": "pitfall", "meta": {"misconception": "I search with the data that I scaled and filled beforehand.",
                "correction": "Then each inner fold has already seen something of its test part (B6.3). Always search over the whole *pipeline*, with names like `model__max_depth`. As a bonus, you can also tune the preparation. And use the right folds: with several rows per customer `GroupKFold`, and with time `TimeSeriesSplit`, inside and outside."}},
            {"id": "u-deeper", "type": "go-deeper", "title": "Smarter than chance",
             "content": "**Successive halving.** Start with 32 settings and very little data. Keep the better half, and double the data. Repeat until one is left. All rounds together cost only 160 units instead of $32 \\cdot 16 = 512$. In scikit-learn: `HalvingRandomSearchCV`.\n\n**Bayesian optimization.** A second model learns from all the previous tries where good settings could be, and where it's still uncertain. The next try goes there. This pays off if a single training takes hours. Well-known libraries are Optuna and scikit-optimize.\n\n**The one-standard-error rule.** Among all the settings that are within one standard error of the best, take the *simplest* one. It's nearly as good, and less likely to be a lucky winner.\n\n**Which knobs matter?** Plot the score against each knob from your random search. If the points form a flat cloud, forget this knob. If there's a slope, search there again.\n\n**Good starting ranges.** Boosting: learning rate 0.01 to 0.3, depth 3 to 8. Forest: `max_features` first, and simply enough trees. Ridge and logistic regression: penalty from $10^{-4}$ to $10^{4}$. SVM: $C$ and $\\gamma$ together, both on a log scale (B3.4).\n\n**In parallel.** Random tries don't depend on each other. With `n_jobs=-1`, all the processor cores work at the same time.\n\n**Write it down.** Save each try with its setting, score, data version and seed. In a month, you won't remember.",
             "data": {"level": "advanced"}},
            {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
             "content": "**Unfair comparisons.** \"Our new method beats the old one!\" Often, the new one was tuned for weeks, and the old one ran with default values. In a fair comparison, both get the same budget. When people repeated some celebrated results this way, the advantage was gone.\n\n**Large networks.** One training can cost a fortune, so nobody tries 60 settings. People tune on small versions, and transfer the settings to the large one.\n\n**Competitions.** On the public ranking, some teams adapt to the visible test data with hundreds of attempts. On the hidden data, they then fall by hundreds of places. That's exactly the luck of the winner.\n\n**Electricity.** A thousand unnecessary trainings cost money and energy. Early stopping and halving are also good manners.\n\n**In a team.** \"We used 40 random settings, 5 folds, seed 0\" is one sentence in the report. With it, everybody can repeat your search."},
            {"id": "u-summary", "type": "summary", "data": {"points": ["Hyperparameters are chosen before the training, with data the training hasn't seen.", "A grid multiplies with each knob. Random search tests many more values of the important ones.", "About 60 random tries hit the best 5% of your range with 95% probability.",
                "Search learning rates and penalties on a log scale, and check the edges.", "The best score of a search is too optimistic.", "Report the score of a test set used once, or of a nested cross-validation.", "Early stopping finds the number of rounds during training."],
                "formulas": ["P = 1 - (1 - q)^n", "\\text{fits} = n \\cdot k + 1"]}},
        ]},
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "What does a nested search cost?", "data": {"code": TRACE_CODE, "trace": TRACE, "predict": [{"atStep": 3, "variable": "one_search", "answer": "61"}, {"atStep": 4, "variable": "nested", "answer": "305"}]}},
                {"id": "r-code-grid", "type": "runnable-code", "title": "Grid against dice", "data": {"code": CODE_GRID, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_GRID}},
                {"id": "r-code-luck", "type": "runnable-code", "title": "Tuning on pure chance (takes a little while)", "data": {"code": CODE_LUCK, "editable": True, "packages": ["numpy", "scikit-learn"], "expectedOutput": OUT_LUCK}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw", "data": {"mode": "math", "lines": ["We set 20% of the data aside for the test, and don't touch it.", "On the other 80%, we try 200 settings with a 5-fold cross-validation.", "The best setting reaches 91.4% there. So we report 91.4% as the expected accuracy.", "Then we train this setting again on the whole 80%."],
                    "errorLine": 2, "explanation": "91.4% is the best of 200 scores, so it contains luck. The number for the report comes from the untouched test set, measured once at the very end."}},
                {"id": "r-matching", "type": "matching", "title": "Match the situation to the step", "data": {
                    "left": ["The best learning rate is the largest one in your range", "Five knobs, and no idea which one matters", "How many trees does the boosting need?", "Only 150 rows, and an honest number is needed", "Two settings are practically equally good"],
                    "right": ["Extend the range and search again", "Random search", "Early stopping", "Nested cross-validation", "Take the simpler one"], "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]], "explanation": "Random search is the standard. The rest depends on what you want to know."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall", "data": {"shuffle": True, "cards": [
                    {"front": "Parameter or hyperparameter: the depth of a tree?", "back": "A hyperparameter: you choose it."}, {"front": "Why is random often better than a grid?", "back": "It tests many more different values of the knobs that matter."},
                    {"front": "How many random tries for the best 5% with 95%?", "back": "About 60."}, {"front": "Which scale for the learning rate?", "back": "A log scale: powers of ten."},
                    {"front": "Why is `best_score_` too good?", "back": "The winner of many tries was also lucky."}, {"front": "What does nested cross-validation measure?", "back": "The whole method: searching and training."}, {"front": "What is patience?", "back": "The rounds without improvement that you allow before stopping."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back", "data": {"prompt": "In 2–4 sentences, explain with Meena's stove why the best of twenty pots will probably be a bit worse tomorrow.", "minChars": 80,
                    "modelAnswer": "Each pot turns out a bit better or worse by chance, even with the same knobs. If you pick the best of twenty, you pick a good setting, but also a lucky day. Tomorrow, the setting is the same, but the luck isn't. So you should judge the winner with new pots and new customers, and not with the taste that made it the winner.",
                    "rubric": ["Every score contains chance", "Choosing the best also chooses luck", "Judge the winner on fresh data"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator", "instruction": "One training takes 3 minutes. You have one night (10 hours) and one processor core. You want 5 folds. How many settings can you try? What's your chance of hitting the best 10%?",
                 "solution": "600 minutes allow 200 trainings. With 5 folds and the final training: $(200 - 1) / 5 = 39$ settings. The chance is $1 - 0.9^{39} \\approx 98\\%$. For the best 5%, it's $1 - 0.95^{39} \\approx 86\\%$. If that isn't enough: use fewer folds for the search, a part of the data for the first round, or more cores."},
                {"id": "r-p2", "iconName": "help", "instruction": "A random search with 50 tries gives these five best settings: learning rate 0.28, 0.30, 0.27, 0.29, 0.30, with depths 3, 7, 5, 4, 6. The ranges were 0.001 to 0.3 for the learning rate and 2 to 8 for the depth. What do you read from this?",
                 "solution": "1. The learning rates all lie at the upper edge. The best value is probably above 0.3, so extend the range, for example to 1. 2. The depths are spread over nearly the whole range. So the depth hardly matters here: take a small one, because it's faster and simpler. 3. Look at the scores, too: if all fifty are close together, tuning isn't the lever here, and you should rather look at the features and the data."},
                {"id": "r-p3", "iconName": "calculator", "instruction": "Your cross-validation scores fluctuate by about 1.5 points by chance. You try 100 settings, and the best one is 3 points above the average. Is it really better?",
                 "solution": "Not proven at all! The largest of 100 random values lies on average about 2.5 standard deviations above the mean, so $2.5 \\cdot 1.5 \\approx 3.8$ points, even if all the settings are equally good. Your winner with 3 points is even below that. Test the top five again with different folds (repeated cross-validation), or on a fresh test set."},
            ],
        },
        "practice": {"tabs": {
            "math": {"questions": [
                {"id": "pm-1", "type": "math-numerical", "question": "A grid has 4 knobs with 3 values each. How many settings are there?", "answer": "81", "tolerance": 0.5, "hint": "$3^4$"},
                {"id": "pm-2", "type": "math-numerical", "question": "Half of all the settings are good enough for you. You try 3 at random. What's the chance of at least one hit?", "answer": "0.875", "tolerance": 0.001, "hint": "$1 - 0.5^3$"},
                {"id": "pm-3", "type": "math-numerical", "question": "What's the middle between $0.0001$ and $1$ on a log scale?", "answer": "0.01", "tolerance": 0.0001, "hint": "The exponents are $-4$ and $0$."},
                {"id": "pm-4", "type": "math-numerical", "question": "A random search with 20 settings, 5 folds and a final training. How many trainings?", "answer": "101", "tolerance": 0.5, "hint": "$20 \\cdot 5 + 1$"},
                {"id": "pm-5", "type": "math-numerical", "question": "Validation errors: 5, 4, 4.5, 3.9, 4.1, 4.2, 3. The patience is 2. Which round do you keep (the first one is 1)?", "answer": "4", "tolerance": 0.001, "hint": "After round 4, two rounds bring nothing better."},
            ]},
            "coding": {"questions": [
                {"id": "pc-1", "type": "code-completion", "instruction": "Write `count_fits(grid, folds)`: how many trainings does a grid search need, including the final one? `grid` is a dictionary with a list of values for each knob.",
                 "initialCode": "def count_fits(grid, folds):\n    # TODO\n    pass\n\nprint(count_fits({'depth': [2, 4, 6, 8], 'rate': [0.01, 0.1, 1]}, 5))",
                 "solution": "def count_fits(grid, folds):\n    settings = 1\n    for values in grid.values():\n        settings *= len(values)\n    return settings * folds + 1\n\nprint(count_fits({'depth': [2, 4, 6, 8], 'rate': [0.01, 0.1, 1]}, 5))", "expected": "61",
                 "tests": "assert count_fits({'depth': [2, 4, 6, 8], 'rate': [0.01, 0.1, 1]}, 5) == 61\nassert count_fits({'k': [1, 3, 5]}, 10) == 31\nassert count_fits({'a': [1, 2], 'b': [1, 2], 'c': [1, 2, 3]}, 3) == 37", "hints": ["Multiply the lengths of the lists. Then times the folds, plus 1."]},
                {"id": "pc-2", "type": "code-completion", "instruction": "Write `halving(settings, error)`: start with the budget 1. Compute `error(setting, budget)` for each setting, keep the better half (the smaller errors), and double the budget. Repeat until one setting is left, and return it. (The number of settings is a power of 2.)",
                 "initialCode": "def halving(settings, error):\n    # TODO\n    pass\n\n# setting 6 is the best one, but small budgets are inaccurate\nprint(halving([1, 2, 3, 4, 5, 6, 7, 8], lambda s, budget: abs(s - 6) + (1 / budget if s == 6 else 0)))",
                 "solution": "def halving(settings, error):\n    budget = 1\n    while len(settings) > 1:\n        ranked = sorted(settings, key=lambda s: error(s, budget))\n        settings = ranked[:len(settings) // 2]\n        budget *= 2\n    return settings[0]\n\n# setting 6 is the best one, but small budgets are inaccurate\nprint(halving([1, 2, 3, 4, 5, 6, 7, 8], lambda s, budget: abs(s - 6) + (1 / budget if s == 6 else 0)))", "expected": "6",
                 "tests": "assert halving([1, 2, 3, 4, 5, 6, 7, 8], lambda s, budget: abs(s - 6)) == 6, 'keep the smaller errors'\n_seen = []\ndef _e(s, budget):\n    _seen.append(budget)\n    return s\nassert halving([4, 3, 2, 1], _e) == 1\nassert _seen == [1, 1, 1, 1, 2, 2], 'four settings with the budget 1, then two with the budget 2'\nassert halving(['only'], lambda s, b: 0) == 'only'", "hints": ["`sorted(settings, key=...)` and then the first half."]},
            ]},
            "concept": {"questions": [
                {"id": "pcon-1", "question": "Which of these is *not* a hyperparameter?", "options": ["The number of neighbours in KNN", "The learning rate", "The weights of a linear regression", "The number of trees in a forest"], "correctAnswer": 2, "explanation": "The weights are learned from the data."},
                {"id": "pcon-2", "question": "Each outer fold of a nested cross-validation finds a different best setting. What does this mean?", "options": ["Several settings are similarly good, or the data is scarce; the outer score is still valid", "The code has an error", "The model can't be used", "You must average the settings"], "correctAnswer": 0, "explanation": "The method is judged, and not a single setting. For the final model, run the search once on all the data."},
                {"id": "pcon-3", "question": "You want to compare your new model with an old one. What's fair?", "options": ["Only tune the new one", "Test both on the training data", "Tune the old one until it's worse", "The same folds and the same tuning budget for both"], "correctAnswer": 3, "explanation": "Otherwise you compare the effort, and not the models."},
            ]},
        }},
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory", "question": "Which statements are true? Select all.", "options": ["Random search tests more different values per knob than a grid with the same number of tries", "The best score of a search is an honest estimate", "Learning rates should be searched on a log scale", "The test set may be used to choose the winner", "Early stopping needs validation data"], "correctAnswer": [0, 2, 4], "explanation": "The winner's score contains luck, and the test set stays closed until the end."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical", "question": "A grid with 5 values for one knob and 4 for another, and 5 folds. How many trainings are needed, with the final one?", "correctAnswer": "101", "tolerance": 0.5, "explanation": "$5 \\cdot 4 \\cdot 5 + 1 = 101$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory", "question": "The more settings you try, the more honest the best cross-validation score becomes.", "options": ["True", "False"], "correctAnswer": 1, "explanation": "False: with more tries, the winner contains more luck."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical", "question": "What's the middle between $0.001$ and $10$ on a log scale?", "correctAnswer": "0.1", "tolerance": 0.001, "explanation": "The exponents are $-3$ and $1$. The middle is $-1$, so $0.1$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition", "question": "Why does random search often beat a grid when there are many knobs?", "options": ["Because random numbers are more exact", "Because it needs no cross-validation", "Because it always finds the best setting", "Because only a few knobs matter, and it tries many different values of them"], "correctAnswer": 3, "explanation": "The grid repeats the same few values of the important knob again and again."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical", "question": "Nested cross-validation: 3 outer folds. Inside, 10 settings with 5 folds, and a final training each time. How many trainings are there in total?", "correctAnswer": "153", "tolerance": 0.5, "explanation": "$3 \\cdot (10 \\cdot 5 + 1) = 153$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding", "question": "What's wrong with this search?", "code": "X_scaled = StandardScaler().fit_transform(X_train)\nspaces = {\"C\": uniform(0.0001, 1000)}\nsearch = RandomizedSearchCV(SVC(), spaces, n_iter=30)\nsearch.fit(X_scaled, y_train)",
             "options": ["`n_iter` must be at least 100", "Scale inside a pipeline, and draw C on a log scale (`loguniform`)", "`SVC` has no `C`", "`y_train` must be scaled as well"], "correctAnswer": 1, "explanation": "Drawn evenly, nearly all the tries lie above 1. And the scaler has already seen the folds."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical", "question": "The best penalty of your search is the smallest value in the range. What do you do?", "options": ["Take it, the search has decided", "Use fewer folds", "Extend the range downwards and search again", "Choose the middle of the range"], "correctAnswer": 2, "explanation": "At the edge, the really best value is probably outside."},
            {"id": "q9", "type": "ordering", "dimension": "Practical", "question": "Order the steps.", "items": ["Search roughly with random tries on a wide range", "Set the test data aside, and build a pipeline", "Test the winner once", "Search again around the good region"], "correctAnswer": [1, 0, 3, 2], "explanation": "Split, search roughly, search finely, test."},
            {"id": "q10", "type": "interview", "dimension": "Intuition", "question": "An interviewer asks: *\"How do you tune a model, and how do you make sure that the result is honest?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Random search over a whole pipeline, with sensible ranges (log scale for learning rates and penalties) and a fixed budget",
                               "The best score of a search is too optimistic, so I use a test set once, or nested cross-validation",
                               "Early stopping with separate validation data for the number of rounds; and I check whether better data or features would bring more"], "explanation": "A good search, an honest number, and a sense of proportion."},
        ]},
        "apply": {
            "instruction": "**Tune like a professional.** A boosting model predicts delivery times. It has four knobs that you can turn.\n\n1. `log_uniform` and `tries_needed`: draw sensible values, and plan the budget.\n2. `random_search` and `nested_error`: search, and then measure honestly.\n3. `best_round` and `trees_needed`: find the number of trees without searching.\n\n(The nested version trains more than 180 models. In the browser, that can take a minute or longer.)\n\nThen compare: how much does tuning bring? How far is the number from the search away from the nested one? And how does the number of trees change when you make the learning rate smaller? Remember: the noise in this data is 2 minutes, so nobody can get below that.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Plan the search", "description": "Log scale and budget.", "tests": M1_TESTS},
                {"id": "m2", "title": "Search and measure", "description": "Random search, with a nested check.", "tests": M2_TESTS},
                {"id": "m3", "title": "Stop in time", "description": "Early stopping with patience.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], (_q["id"], run(_q["solution"]))

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
