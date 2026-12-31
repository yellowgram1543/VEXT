"""
Generates B6.3 "Pipelines with scikit-learn" (topics as in Géron Ch. 2 and the scikit-learn user guide, written in our own words).

Checked with scikit-learn 1.9. Only functions that have existed for years are used, because the browser may load an older version.

Run from the repo root:
    python3 scripts/content/practical-ml/b6_3_pipelines.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import os
import sys
import types
import warnings

warnings.simplefilter("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "practical-ml", "chapters", "03-sklearn-pipelines.json")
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
assert (26 - 20) / 3 == 2 and 5 * 2 + 1 == 11 and (30 - 10) / (50 - 10) == 0.5 and 100 - 100 // 5 == 80
assert 4 + 3 + 6 == 13 and 2 * 3 * 5 == 30 and 3 * 4 * 5 + 1 == 61 and 3 + 3 + 4 == 10 and 2 + 5 == 7 and 4 * -1 + 10 == 6

TRACE_CODE = """train = [10, 20, 30]
middle = sum(train) / len(train)
reach = max(abs(v - middle) for v in train)
scaled = [(v - middle) / reach for v in train]
new = [40, 15]
new_scaled = [(v - middle) / reach for v in new]"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {x: (list(q) if isinstance(q, list) else q) for x, q in ns.items() if x != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[5]["vars"]["new_scaled"] == [2, -0.5]
for step, note in zip(TRACE, ["The training data.", "fit: learn the mean...", "...and the largest distance from it.", "transform: apply both to the training data.", "Later, new values arrive.", "transform again, with the OLD numbers. 40 becomes 2: outside the usual range, and that's correct."]):
    step["note"] = note

CODE_MINI = """class Scale:
    def fit(self, X, y=None):
        self.mean = sum(X) / len(X)
        self.reach = max(abs(v - self.mean) for v in X)
        return self
    def transform(self, X):
        return [(v - self.mean) / self.reach for v in X]

class Line:
    def fit(self, X, y):
        mx, my = sum(X) / len(X), sum(y) / len(y)
        self.w = sum((a - mx) * (b - my) for a, b in zip(X, y)) / sum((a - mx) ** 2 for a in X)
        self.b = my - self.w * mx
        return self
    def predict(self, X):
        return [self.w * v + self.b for v in X]

class Chain:                                     # that's a whole pipeline!
    def __init__(self, *steps):
        self.steps = steps
    def fit(self, X, y):
        for step in self.steps[:-1]:
            X = step.fit(X, y).transform(X)      # learn and apply
        self.steps[-1].fit(X, y)
        return self
    def predict(self, X):
        for step in self.steps[:-1]:
            X = step.transform(X)                # only apply
        return self.steps[-1].predict(X)

chain = Chain(Scale(), Line()).fit([10, 20, 30], [25, 45, 65])
print('predictions for 40 and 15:', chain.predict([40, 15]))
print('one single customer:      ', chain.predict([20]))"""

CODE_LEAK = """import numpy as np
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(0)
y = np.repeat([0, 1], 50)
wrong, right = [], []
for _ in range(10):
    X = rng.normal(size=(100, 5000))                            # pure chance: nothing can be learned here!

    chosen = SelectKBest(k=20).fit_transform(X, y)              # wrong: choose the best columns with ALL the data
    wrong.append(cross_val_score(LogisticRegression(), chosen, y, cv=5).mean())

    pipe = make_pipeline(SelectKBest(k=20), LogisticRegression())      # right: choose again within each fold
    right.append(cross_val_score(pipe, X, y, cv=5).mean())

print('average accuracy over 10 datasets of pure chance')
print(f'columns chosen before the cross-validation: {np.mean(wrong):.0%}')
print(f'columns chosen inside the pipeline:         {np.mean(right):.0%}')"""

OUT_MINI, OUT_LEAK = run(CODE_MINI), run(CODE_LEAK)
print(OUT_MINI, OUT_LEAK, sep="\n")

APPLY_STARTER = '''import pickle

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class Clock(BaseEstimator, TransformerMixin):
    # your own step for a pipeline: hours on a circle
    def __init__(self, period=24):
        self.period = period

    def fit(self, X, y=None):
        self.fitted_ = True                  # there's nothing to learn here
        return self

    def transform(self, X):
        # TODO: the sine and the cosine of 2 * pi * X / period, side by side (np.column_stack)
        pass


def build_preparer(numbers, categories, hours):
    # TODO: a ColumnTransformer with three parts, called "numbers", "categories" and "hours":
    #   numbers:    a Pipeline: SimpleImputer (median, add_indicator=True), then StandardScaler
    #   categories: a Pipeline: SimpleImputer (strategy "constant", fill_value "unknown"), then OneHotEncoder (handle_unknown "ignore")
    #   hours:      Clock(24)
    # The three arguments are lists with column names.
    pass


def build_model(preparer, estimator):
    # TODO: a Pipeline with the two steps "prepare" and "model"
    pass


def cv_error(pipe, X, y):
    # TODO: the mean RMSE of a 5-fold cross-validation, as a positive number.
    # Use KFold(5, shuffle=True, random_state=0) and scoring="neg_root_mean_squared_error".
    pass


def tune(pipe, grid, X, y):
    # TODO: a fitted GridSearchCV with the same folds and the same scoring
    pass


def pack(pipe):
    # TODO: the whole pipeline as bytes (pickle.dumps)
    pass


def predict_packed(data, X):
    # TODO: unpack (pickle.loads) and predict
    pass


def orders(n, rng, areas=("market", "station", "lake")):
    extra = {"market": 6, "station": 0, "lake": 14, "airport": 25}
    area, km, hour = rng.choice(areas, n), rng.uniform(0.3, 6, n), rng.integers(0, 24, n)
    y = 8 + 4 * km + np.array([extra[a] for a in area]) + 9 * np.cos(2 * np.pi * (hour - 22) / 24) + rng.normal(0, 2, n)
    X = pd.DataFrame({"km": km.round(1), "area": area.astype(object), "hour": hour})
    X.loc[rng.random(n) < 0.05, "km"] = np.nan
    X.loc[rng.random(n) < 0.05, "area"] = np.nan
    return X, y


rng = np.random.default_rng(0)
(X, y), (X_test, y_test) = orders(400, rng), orders(400, rng)
print(X.head(3).to_string())
preparer = build_preparer(["km"], ["area"], ["hour"])
if preparer is not None and Clock().fit([[1]]).transform([[1]]) is not None:
    for name, estimator in [("ridge", Ridge()), ("random forest", RandomForestRegressor(100, random_state=0))]:
        print(f"{name:<14} cross-validation error: {cv_error(build_model(preparer, estimator), X, y):.2f} minutes")
    best = tune(build_model(preparer, Ridge()), {"model__alpha": [0.01, 0.1, 1, 10, 100], "prepare__numbers__fill__strategy": ["mean", "median"]}, X, y)
    print("best setting:", best.best_params_)
    print("test error:", np.sqrt(np.mean((best.predict(X_test) - y_test) ** 2)).round(2), "minutes")
    data = pack(best.best_estimator_)
    strange = pd.DataFrame({"km": [2.0, np.nan], "area": ["airport", "lake"], "hour": [9, 23]})
    print("packed:", len(data) // 1000, "kB.  A new area and a gap are no problem:", predict_packed(data, strange).round(1))
'''
M1_TESTS = """import numpy as np
import pandas as pd
_c = Clock(12).fit([[0]]).transform([[0], [3], [6]])
assert _c is not None, 'transform returns nothing yet'
assert np.allclose(_c, [[0, 1], [1, 0], [0, -1]]), 'first the sine, then the cosine. Use self.period'
_n = np.nan
_T = pd.DataFrame({'a': [1.0, _n, 3, 100], 'b': ['x', 'y', _n, 'x'], 'h': [0, 6, 12, 18]})
_T['b'] = _T['b'].astype(object)
_p = build_preparer(['a'], ['b'], ['h'])
assert _p is not None, 'build_preparer returns nothing yet'
_z = np.asarray(_p.fit_transform(_T))
assert _z.shape == (4, 7), 'columns: the number and its flag, three categories (unknown, x, y), sine and cosine'
_a = np.array([1.0, 3, 3, 100])
assert np.allclose(_z[:, 0], (_a - _a.mean()) / _a.std()), 'fill with the median, and then standardize'
assert _z[1, 1] > 0 > _z[0, 1] and np.allclose(_z[:, 2:5], [[0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0]]) and np.allclose(_z[:, 5:], [[0, 1], [1, 0], [0, -1], [-1, 0]])
_new = pd.DataFrame({'a': [_n], 'b': ['never seen'], 'h': [6]})
_z = np.asarray(_p.transform(_new))
assert np.allclose(_z[0, 2:5], 0) and np.allclose(_z[0, 0], (3 - _a.mean()) / _a.std()), 'an unknown category gives zeros. The median comes from the training data'"""
M2_TESTS = """import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
_g = np.random.default_rng(0)
_X = pd.DataFrame({'a': _g.normal(size=60), 'b': _g.choice(['x', 'y'], 60).astype(object), 'h': _g.integers(0, 24, 60)})
_y = 3 * _X['a'].to_numpy() + 5 * (_X['b'] == 'x').to_numpy() + _g.normal(0, 0.5, 60)
_m = build_model(build_preparer(['a'], ['b'], ['h']), Ridge(0.1))
assert _m is not None, 'build_model returns nothing yet'
assert list(_m.named_steps) == ['prepare', 'model'], 'the steps must be called prepare and model'
_e = cv_error(_m, _X, _y)
assert _e is not None, 'cv_error returns nothing yet'
assert 0.3 < _e < 0.9, 'the error must be positive, and near 0.5'
_d = build_model(build_preparer(['a'], ['b'], ['h']), DummyRegressor())
_want = []
for _t, _v in KFold(5, shuffle=True, random_state=0).split(_X):
    _want.append(np.sqrt(np.mean((_y[_v] - _y[_t].mean()) ** 2)))
assert abs(cv_error(_d, _X, _y) - np.mean(_want)) < 1e-9, 'the mean of the five RMSE values, with the given folds'"""
M3_TESTS = """import numpy as np
import pandas as pd
_g = np.random.default_rng(1)
_X = pd.DataFrame({'a': _g.normal(size=80), 'b': _g.choice(['x', 'y'], 80).astype(object), 'h': _g.integers(0, 24, 80)})
_y = 3 * _X['a'].to_numpy() + 5 * (_X['b'] == 'x').to_numpy() + _g.normal(0, 0.5, 80)
_m = build_model(build_preparer(['a'], ['b'], ['h']), Ridge())
_s = tune(_m, {'model__alpha': [0.01, 1000.0]}, _X, _y)
assert _s is not None, 'tune returns nothing yet'
assert _s.best_params_ == {'model__alpha': 0.01} and _s.n_splits_ == 5
assert abs(-_s.best_score_ - cv_error(build_model(build_preparer(['a'], ['b'], ['h']), Ridge(0.01)), _X, _y)) < 1e-9, 'use the same folds and scoring as in cv_error'
_b = pack(_s.best_estimator_)
assert isinstance(_b, bytes), 'pack must return bytes'
assert predict_packed(_b, _X) is not None, 'predict_packed returns nothing yet'
assert np.allclose(predict_packed(_b, _X), _s.predict(_X))"""
_sol = open(os.path.join(HERE, "solutions", "03-sklearn-pipelines.apply.py"), encoding="utf-8").read()
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    run(_sol + "\n" + _t)
_demo = run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("def orders"):])
print(_demo)

P = lambda *steps: {"orientation": "horizontal", "steps": [{"id": f"s{i}", "label": a, "type": t, "status": s, "description": d} for i, (a, t, s, d) in enumerate(steps, 1)]}
chapter = {
    "id": "pm-pipelines",
    "slug": "03-sklearn-pipelines",
    "title": "Pipelines with scikit-learn",
    "glossary": [
        {"term": "pipeline", "definition": "Several preparation steps and a model, packed into one object with `fit` and `predict`."},
        {"term": "transformer", "definition": "A step that learns something with `fit` and changes the data with `transform`."},
        {"term": "estimator", "definition": "Any object in scikit-learn that has `fit`. A model also has `predict`."},
        {"term": "data leakage", "definition": "Information from the test data, or from the future, gets into the training."},
        {"term": "reproducible", "definition": "Somebody else (or you, in half a year) gets the same result with the same code and data."},
        {"term": "random seed", "definition": "A start number for the random generator. The same seed gives the same \"random\" numbers."},
    ],
    "stages": {
        "understand": {"blocks": [
            {"id": "u-story", "type": "story", "title": "The Recipe Card",
             "content": "Meena's chai tastes the same every day. When the helper makes it, it's different each time.\n\n\"I do everything exactly like you!\" he protests. Meena watches him. He puts the sugar in before the milk boils. Yesterday, he forgot the ginger. And when he once made a double portion, he doubled the tea, but not the water.\n\nShe takes a card and writes: *1. Boil the water. 2. Ginger. 3. Tea. 4. Milk. 5. Sugar.* The quantities next to it. \"Always all the steps. Always in this order. Whether it's one cup or a hundred.\"\n\nHer niece reads the card and laughs. \"I need something like this for my model! On Monday, I forgot to fill the gaps in the new data. On Tuesday, I scaled with the wrong mean. And last week, the test data slipped into the preparation.\"\n\nA **pipeline** is this recipe card. You write it once, and then nobody can forget a step any more, not even you."},
            {"id": "u-idea", "type": "callout", "data": {"variant": "key-idea", "label": "fit, transform, predict",
             "body": "In scikit-learn, everything follows the same simple pattern:\n\n- **`fit(X, y)`**: learn something from the data.\n- **`transform(X)`**: apply what was learned, and return changed data.\n- **`predict(X)`**: give predictions.\n\nA **[[transformer]]** (scaler, imputer, encoder) has `fit` and `transform`. A model has `fit` and `predict`.\n\nWith the data 10, 20, 30, a scaler learns the mean 20 in `fit`. In `transform`, it always uses this 20, also for new values. That's the whole secret of clean preparation: **learn once, apply often.**"}},
            {"id": "u-pipe", "type": "callout", "data": {"variant": "definition", "label": "Chain the steps together",
             "body": "A **[[pipeline]]** packs several steps into one object:\n\n```python\npipe = make_pipeline(SimpleImputer(), StandardScaler(), Ridge())\npipe.fit(X_train, y_train)\npipe.predict(X_new)\n```\n\n- `fit`: every step learns from the training data and passes its result on. In the end, the model learns.\n- `predict`: every step only *applies* what it has learned. Then the model predicts.\n\nFrom outside, the pipeline looks like an ordinary model. So you can use it everywhere a model is expected: in cross-validation, in the search for good settings, in a stack (B4.4)."}},
            {"id": "u-viz-fit", "type": "visualizer", "title": "What happens during fit", "data": {"lens": "pipeline", "visualizerData": P(
                ("Fill", "transform", "completed", "learns the medians, fills"), ("Scale", "transform", "completed", "learns mean and std, scales"), ("Encode", "transform", "completed", "learns the categories"), ("Model", "model", "active", "learns the weights"))}},
            {"id": "u-we", "type": "worked-example", "title": "One new customer goes through the chain", "data": [
                {"label": "After fit", "content": "The scaler has learned the mean 20 and the standard deviation 3. The linear model has learned $w = 5$ and $b = 1$."},
                {"label": "New value", "content": "A customer comes with 26."}, {"label": "Scale", "content": "$\\frac{26 - 20}{3} = 2$. Nothing new is learned."},
                {"label": "Predict", "content": "$5 \\cdot 2 + 1 = 11$."}],
             "meta": {"insight": "A single customer is enough. With his own mean and standard deviation (0!), nobody could calculate anything."}},
            {"id": "u-fill", "type": "fill-step", "title": "Your turn: learn, then apply", "data": {"steps": [
                {"content": "The training data is 10, 30 and 50. A min-max scaler learns the minimum and the maximum."},
                {"blank": True, "prompt": "It has learned the maximum $\\;?$", "format": "numeric", "answer": "50"},
                {"blank": True, "prompt": "The new value 30 becomes $\\;?$", "format": "numeric", "answer": "0.5", "tolerance": 0.001},
                {"blank": True, "prompt": "The new value 70 becomes $\\;?$", "format": "numeric", "answer": "1.5", "tolerance": 0.001}], "explanation": "$\\frac{70 - 10}{40} = 1.5$. Values outside the range from 0 to 1 are allowed for new data. They even tell you something: we've never seen that before."}},
            {"id": "u-leak", "type": "callout", "data": {"variant": "theorem", "label": "The most important reason: no leaks",
             "body": "In cross-validation (B1.7), each fold is the test data once. So the preparation must be learned *again in each round*, only from the other folds. By hand, everybody forgets that at some point. With a pipeline, it happens automatically:\n\n```python\ncross_val_score(pipe, X, y, cv=5)\n```\n\nHow bad can a [[data leakage]] be? Take 100 examples with **5,000 columns of pure chance**, and choose the 20 columns that fit the target best. If you choose them *before* the cross-validation, it reports about 87% accuracy, out of nothing! Within the pipeline, you get the truth: about 50%.",
             "proof": "Among 5,000 random columns, some fit the 100 labels by pure luck, *including* the labels of the later test folds. This luck was used for the choice. So the test is no longer independent. If the choice is made anew without the test fold, the luck doesn't reach it."}},
            {"id": "u-viz-luck", "type": "visualizer", "title": "The best of many useless columns", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": 2, "max": 5000, "label": "number of columns with pure chance"}, "y": {"min": 0, "max": 1, "label": "correlation of the best one with the target"},
                "params": [{"name": "n", "min": 20, "max": 1000, "step": 10, "value": 100, "label": "number of examples"}, {"name": "d", "min": 2, "max": 5000, "step": 2, "value": 5000, "label": "columns"}],
                "functions": [{"expr": "sqrt(1 - exp(0 - 2*log(x)/n))", "label": "typical size of the largest coincidence", "color": PURPLE}],
                "points": [{"x": "d", "y": "sqrt(1 - exp(0 - 2*log(d)/n))", "label": "you", "color": ORANGE}],
                "instructions": "No column has anything to do with the target. Still, with 100 examples and 5,000 columns, the best one typically has a correlation of about $0.4$. That looks like a real discovery! With 1,000 examples, it's only about $0.13$. So the more columns and the fewer examples you have, the more dangerous it is to choose first and test later. (The curve is a rule of thumb.)"}}},
            {"id": "u-ct", "type": "callout", "data": {"variant": "definition", "label": "Different columns, different treatment",
             "body": "Numbers must be scaled, categories encoded. The `ColumnTransformer` sends each group of columns through its own steps, and puts the results side by side:\n\n```python\nprepare = ColumnTransformer([\n    (\"numbers\", make_pipeline(SimpleImputer(strategy=\"median\"),\n                              StandardScaler()), [\"km\", \"people\"]),\n    (\"categories\", OneHotEncoder(handle_unknown=\"ignore\"), [\"area\"]),\n])\npipe = make_pipeline(prepare, Ridge())\n```\n\nEach line has a name, a step, and a list of columns.\n\nCareful: columns that you *don't* mention are dropped! With `remainder=\"passthrough\"`, they go through unchanged."}},
            {"id": "u-viz-ct", "type": "visualizer", "title": "From the raw table to the prediction", "data": {"lens": "pipeline", "visualizerData": P(
                ("Table", "data", "completed", "numbers, categories and gaps"), ("Split up", "transform", "completed", "each group gets its own steps"), ("Side by side", "transform", "active", "one table of numbers"), ("Model", "output", "pending", "trains and predicts"))}},
            {"id": "u-prediction", "type": "prediction-prompt", "content": "You use a pipeline with a scaler and a model in a 5-fold cross-validation. How many times does the scaler learn a mean?",
             "data": {"options": ["Once", "Five times", "Ten times", "Never"], "answer": "Five times.", "explanation": "Once per round, each time only from the four training folds. The five means differ slightly, and that's exactly right: it's how the model would work without knowing the test fold."}},
            {"id": "u-knobs", "type": "callout", "data": {"variant": "key-idea", "label": "All the knobs in one place",
             "body": "Every step has a name, so you can reach every setting from outside, with **two underscores**:\n\n```python\ngrid = {\"model__alpha\": [0.1, 1, 10],\n        \"prepare__numbers__fill__strategy\": [\"mean\", \"median\"]}\nsearch = GridSearchCV(pipe, grid, cv=5).fit(X_train, y_train)\n```\n\nNow the *preparation* is tuned together with the model, honestly and without a leak. Here, there are $3 \\cdot 2 = 6$ combinations with 5 folds each: 30 trainings, plus one at the end with the best setting on all the training data.\n\nHow to search cleverly is the topic of B6.5."}},
            {"id": "u-own", "type": "callout", "data": {"variant": "definition", "label": "Your own steps",
             "body": "If something is missing, write it yourself. For simple functions without learning, one line is enough:\n\n```python\nFunctionTransformer(np.log1p)\n```\n\nIf your step has to *learn* something, write a small class with `fit` and `transform`. Three rules:\n\n1. `__init__` only stores the settings, and calculates nothing.\n2. `fit` learns, stores the results in names with an underscore at the end (`self.mean_`), and returns `self`.\n3. `transform` changes nothing about the object, and never learns.\n\nIf you inherit from `BaseEstimator` and `TransformerMixin`, you get the rest for free, for example `fit_transform`."}},
            {"id": "u-repro", "type": "callout", "data": {"variant": "definition", "label": "The same result tomorrow",
             "body": "A result that nobody can repeat is worth little. Your work is **[[reproducible]]** if you fix these things:\n\n- **Chance:** set a **[[random seed]]** (`random_state=0`) for splits and models.\n- **Data:** store the version you used. Don't change the original file.\n- **Versions:** write down the libraries (`pip freeze > requirements.txt`).\n- **Everything as code:** no manual steps in a spreadsheet in between.\n\nAnd be honest: if the result is only good with the seed 7, it isn't good. Try several seeds, and report the mean and the spread."}},
            {"id": "u-save", "type": "callout", "data": {"variant": "key-idea", "label": "Pack it up and take it along",
             "body": "A fitted pipeline contains *everything*: medians, categories, weights. Save it as one file:\n\n```python\njoblib.dump(pipe, \"model.joblib\")\npipe = joblib.load(\"model.joblib\")\n```\n\nThe app then needs only one line: `pipe.predict(new_rows)`. It gets the raw table, with gaps and all. So training and app are guaranteed to do the same.\n\nTwo warnings: load it with the **same version** of scikit-learn. And never open such a file from a stranger: while loading, it can execute any code."}},
            {"id": "u-counter", "type": "counterexample", "title": "The pipeline that still leaks",
             "meta": {"misconception": "I use a pipeline, so I can't have any data leakage.",
                      "correction": "It only protects you from what happens *inside* it. If you removed outliers, chose columns or computed target means before it, on all the data, the damage is already done. It also can't know that the column \"reminders sent\" comes from the future (B6.1), or that the same customer is in several folds (B1.7). For that, you need `GroupKFold` or `TimeSeriesSplit`, and your own head. A good habit: the first line after loading is the split. After that, only the pipeline may touch the data."}},
            {"id": "u-qc", "type": "quick-check", "data": {"question": "A `ColumnTransformer` gets 3 number columns, all with gaps (filled, with an indicator each), and one category column with 4 different values (one-hot). How many columns come out?", "format": "numeric", "answer": "10", "tolerance": 0.001, "explanation": "3 numbers + 3 indicators + 4 categories = 10."}},
            {"id": "u-table", "type": "comparison", "title": "By hand or with a pipeline?", "data": {"headers": ["", "By hand", "Pipeline"], "items": [
                ["Forgotten steps", "a matter of time", "impossible"], ["Cross-validation", "easily leaks", "clean"], ["Tuning the preparation", "tedious", "one line"], ["Into the app", "rebuild everything", "one file"], ["Looking inside", "easy", "through `named_steps`"]]}},
            {"id": "u-pitfall-fit", "type": "pitfall", "meta": {"misconception": "I call `fit_transform` on the training data, and then again on the test data.",
                "correction": "On the test data, only `transform` is allowed! `fit_transform` would learn a new mean and new categories there. Then the same value would mean something else in the test than in training, and a category could even land in another column. In a pipeline, this mistake can't happen, because `predict` only ever calls `transform`."}},
            {"id": "u-pitfall-unknown", "type": "pitfall", "meta": {"misconception": "It worked with the test data, so it will also work in the app.",
                "correction": "In the app, things arrive that never occurred before: a new area, an empty field, a number as text. Test your pipeline on purpose with such rows before you publish it: a single row, all the fields empty, an unknown category, an absurdly large number. Decide what should happen in each case. `handle_unknown=\"ignore\"` and an imputer cover most of it, but a clear error message is sometimes better than a wild guess."}},
            {"id": "u-deeper", "type": "go-deeper", "title": "Useful extras",
             "content": "**Prepare the target too.** `TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)` trains on the logarithm of the target and converts the predictions back automatically (B6.1).\n\n**Look inside.** `pipe.named_steps[\"model\"].coef_` shows the weights, and `pipe[:-1].get_feature_names_out()` the matching column names. Without the names, weights after one-hot encoding are unreadable.\n\n**Save time.** With `memory=\"folder\"`, a pipeline remembers the results of expensive steps. That's worth it if you try many models on the same preparation.\n\n**Swap whole steps.** In the grid, you can replace an entire step: `{\"model\": [Ridge(), RandomForestRegressor()]}`. Even `\"passthrough\"` is allowed, to skip a step. So you can test whether scaling helps at all.\n\n**Choosing columns by type.** `make_column_selector(dtype_include=\"number\")` finds all the number columns by itself. Practical, but dangerous with postcodes.\n\n**Beyond scikit-learn.** For large projects, there are tools that chain whole programs: load the data, check it, train, test, publish. The idea is the same as on Meena's card, only with more steps and with a schedule.",
             "data": {"level": "advanced"}},
            {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
             "content": "**A famous mistake in science.** In studies with gene data (few patients, thousands of genes), the genes were repeatedly chosen with all the data first, and only then was the model tested. Several celebrated results turned out to be pure chance. The experiment in the next stage shows you how easily that happens.\n\n**Two teams, two truths.** One team trains in Python, and another one rebuilds the preparation for the app in a different language. A median here, a mean there, and the model is worse than in the test, without any error message. A packed pipeline prevents this.\n\n**Retraining at night.** Many models are trained anew every day with fresh data. Nobody sits there and checks each step. That only works if everything runs in one chain.\n\n**Explaining a decision.** \"Why was I rejected in March?\" With a saved pipeline, a data version and a seed, you can repeat the calculation from March exactly.\n\n**Working in a team.** A pipeline is also a document: in twenty lines, a colleague sees everything that happens to the data."},
            {"id": "u-summary", "type": "summary", "data": {"points": ["`fit` learns, `transform` applies, `predict` predicts.", "A pipeline chains all the steps into one object that behaves like a model.", "In cross-validation, the preparation is learned anew in each round, so nothing leaks.",
                "A `ColumnTransformer` treats each group of columns in its own way.", "Reach every setting with two underscores, and tune preparation and model together.", "Fix seeds, data and versions, so that others can repeat your result.", "Save the whole fitted pipeline, and test it with strange rows."],
                "formulas": ["\\text{fits} = \\text{settings} \\cdot \\text{folds} + 1", "\\text{learn once, apply often}"]}},
        ]},
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Learn once, apply often", "data": {"code": TRACE_CODE, "trace": TRACE, "predict": [{"atStep": 3, "variable": "scaled", "answer": "[-1.0, 0.0, 1.0]"}, {"atStep": 5, "variable": "new_scaled", "answer": "[2.0, -0.5]"}]}},
                {"id": "r-code-mini", "type": "runnable-code", "title": "Your own pipeline in 30 lines", "data": {"code": CODE_MINI, "editable": True, "packages": [], "expectedOutput": OUT_MINI}},
                {"id": "r-code-leak", "type": "runnable-code", "title": "A great result out of nothing", "data": {"code": CODE_LEAK, "editable": True, "packages": ["scikit-learn"], "expectedOutput": OUT_LEAK}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw", "data": {"mode": "math", "lines": ["We have 80 patients and 10,000 measured values each.", "First we split off 20 patients for the test.", "Then we choose the 30 values that differ the most between ill and healthy, using all 80 patients.", "The model reaches 95% on the 20 test patients."],
                    "errorLine": 2, "explanation": "The test patients helped with the choice. The split came first, but it wasn't respected. Only the 60 training patients may be used for choosing."}},
                {"id": "r-matching", "type": "matching", "title": "Match the task to the tool", "data": {
                    "left": ["Chain several steps", "Treat numbers and categories differently", "Fill gaps", "Tune preparation and model together", "Keep the finished model"],
                    "right": ["`Pipeline`", "`ColumnTransformer`", "`SimpleImputer`", "`GridSearchCV`", "`joblib.dump`"], "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]], "explanation": "With these five, you can build nearly every project with tables."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall", "data": {"shuffle": True, "cards": [
                    {"front": "What does `fit` do in a scaler?", "back": "It learns the mean and the standard deviation."}, {"front": "What does `predict` of a pipeline do with the scaler?", "back": "Only `transform`, with the learned values."},
                    {"front": "What happens to columns not mentioned in a `ColumnTransformer`?", "back": "They're dropped, unless you set `remainder`."}, {"front": "How do you reach `alpha` of the step `model`?", "back": "`model__alpha`"},
                    {"front": "`fit_transform` on the test data?", "back": "Never. Only `transform`."}, {"front": "Why set `random_state`?", "back": "So that the result can be repeated."}, {"front": "What's in a saved pipeline?", "back": "All the learned values of all the steps, and the model."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back", "data": {"prompt": "In 2–4 sentences, explain with Meena's recipe card why a pipeline is more than just tidy code.", "minChars": 80,
                    "modelAnswer": "The card makes sure that all the steps happen, always in the same order and with the same quantities, whoever is cooking. A pipeline does the same for data: new rows are filled, scaled and encoded exactly like the training data. In cross-validation, it also learns the preparation again in every round without the test part, so the result is honest. And you can hand over the whole recipe as a single file.",
                    "rubric": ["Always the same steps in the same order", "New data is treated like training data", "No leaks in cross-validation"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator", "instruction": "Your grid has 4 values for alpha, 2 ways of filling and 3 encodings. You use 5 folds. How many times is the whole pipeline trained? One training takes 20 seconds. How long does it take on 4 processor cores?",
                 "solution": "$4 \\cdot 2 \\cdot 3 = 24$ combinations, times 5 folds: 120 trainings, plus 1 at the end: 121. That's about 40 minutes on one core, and about 10 minutes on four (`n_jobs=-1`). Each additional setting *multiplies* the time. That's why it's worth thinking about which knobs really matter (B6.5)."},
                {"id": "r-p2", "iconName": "help", "instruction": "A colleague sends you his model as a file `model.joblib` and writes: \"Just feed it with the scaled data.\" Which problems do you see? What do you ask him for?",
                 "solution": "Which scaling? With which mean, from which data? In which order do the columns come? How were gaps and unknown categories treated? All of that is missing. Ask for the *whole* fitted pipeline that accepts the raw table, a list of the columns with units, the version of scikit-learn, and a few example rows with the expected predictions, so that you can check whether everything arrives correctly. And only open the file if you really trust the source: loading can execute code."},
                {"id": "r-p3", "iconName": "calculator", "instruction": "The table has the columns km (with gaps), people (no gaps), area (4 values), weekday (7 values) and hour. You use: median + indicator and scaling for km, scaling for people, one-hot for area and weekday, sine and cosine for the hour. How many columns does the model get?",
                 "solution": "km: 1 + 1 indicator = 2. People: 1. Area: 4. Weekday: 7. Hour: 2. In total: 16. Whether the weekday needs 7 columns is a good question: perhaps \"weekend: yes or no\" is enough. With `get_feature_names_out()`, you can check which column is which. And with `SimpleImputer(add_indicator=True)`, an indicator is only added for columns that had gaps in the *training* data."},
            ],
        },
        "practice": {"tabs": {
            "math": {"questions": [
                {"id": "pm-1", "type": "math-numerical", "question": "A min-max scaler was fitted on values from 10 to 50. What does it turn 30 into?", "answer": "0.5", "tolerance": 0.001, "hint": "$\\frac{30 - 10}{40}$"},
                {"id": "pm-2", "type": "math-numerical", "question": "100 rows, 5-fold cross-validation. From how many rows does the scaler in the pipeline learn in each round?", "answer": "80", "tolerance": 0.5, "hint": "Four of the five folds."},
                {"id": "pm-3", "type": "math-numerical", "question": "4 scaled number columns, one category with 3 values and one with 6 (one-hot). How many columns does the model get?", "answer": "13", "tolerance": 0.001, "hint": "$4 + 3 + 6$"},
                {"id": "pm-4", "type": "math-numerical", "question": "A grid has 2 imputers and 3 values for alpha, with 5 folds. How many trainings are needed (without the final one)?", "answer": "30", "tolerance": 0.001, "hint": "$2 \\cdot 3 \\cdot 5$"},
                {"id": "pm-5", "type": "math-numerical", "question": "In a pipeline, the scaler turns a value into $-1$. The linear model has $w = 4$ and $b = 10$. What's the prediction?", "answer": "6", "tolerance": 0.001, "hint": "$4 \\cdot (-1) + 10$"},
            ]},
            "coding": {"questions": [
                {"id": "pc-1", "type": "code-completion", "instruction": "Write the class `MedianFill` with `fit(values)` (learn the median of the known values, gaps are `None`, and return `self`) and `transform(values)` (fill the gaps with the learned median).",
                 "initialCode": "from statistics import median\n\nclass MedianFill:\n    def fit(self, values):\n        # TODO\n        pass\n\n    def transform(self, values):\n        # TODO\n        pass\n\nfiller = MedianFill().fit([1, None, 5, 3])\nprint(filler.transform([None, 100]) if filler else None)",
                 "solution": "from statistics import median\n\nclass MedianFill:\n    def fit(self, values):\n        self.median_ = median(v for v in values if v is not None)\n        return self\n\n    def transform(self, values):\n        return [self.median_ if v is None else v for v in values]\n\nfiller = MedianFill().fit([1, None, 5, 3])\nprint(filler.transform([None, 100]) if filler else None)", "expected": "[3, 100]",
                 "tests": "_f = MedianFill().fit([1, None, 5, 3])\nassert _f is not None, 'fit must return self'\nassert _f.transform([None, 100]) == [3, 100]\nassert _f.transform([None, 50, 60]) == [3, 50, 60], 'transform must not learn anything new'\nassert _f.transform([0, None]) == [0, 3], '0 is a value, not a gap'", "hints": ["Store the median in `self.median_`, and end `fit` with `return self`."]},
                {"id": "pc-2", "type": "code-completion", "instruction": "Write `run_chain(steps, train, new)`: `steps` is a list of objects with `fit(values)` and `transform(values)`. Fit each step on the (already changed) training data, and apply it to both. Return the changed `new`.",
                 "initialCode": "class Shift:                              # subtracts the smallest value\n    def fit(self, v):\n        self.low = min(v)\n        return self\n    def transform(self, v):\n        return [x - self.low for x in v]\n\nclass Shrink:                             # divides by the largest value\n    def fit(self, v):\n        self.high = max(v)\n        return self\n    def transform(self, v):\n        return [x / self.high for x in v]\n\ndef run_chain(steps, train, new):\n    # TODO\n    pass\n\nprint(run_chain([Shift(), Shrink()], [10, 30, 50], [30, 70]))",
                 "solution": "class Shift:                              # subtracts the smallest value\n    def fit(self, v):\n        self.low = min(v)\n        return self\n    def transform(self, v):\n        return [x - self.low for x in v]\n\nclass Shrink:                             # divides by the largest value\n    def fit(self, v):\n        self.high = max(v)\n        return self\n    def transform(self, v):\n        return [x / self.high for x in v]\n\ndef run_chain(steps, train, new):\n    for step in steps:\n        step.fit(train)\n        train, new = step.transform(train), step.transform(new)\n    return new\n\nprint(run_chain([Shift(), Shrink()], [10, 30, 50], [30, 70]))", "expected": "[0.5, 1.5]",
                 "tests": "assert run_chain([Shift(), Shrink()], [10, 30, 50], [30, 70]) == [0.5, 1.5]\nassert run_chain([Shrink(), Shift()], [10, 30, 50], [30]) == [0.6 - 0.2], 'the second step must learn from the output of the first one'\nassert run_chain([], [1], [5]) == [5]", "hints": ["Both lists change after each step, but only `train` is used for learning."]},
            ]},
            "concept": {"questions": [
                {"id": "pcon-1", "question": "Why is `StandardScaler().fit_transform(X)` before `cross_val_score` a leak?", "options": ["Because scaling is random", "Because `X` gets smaller", "Because the mean also contains the later test folds", "Because the target was used"], "correctAnswer": 2, "explanation": "For scaling, the effect is usually tiny. For choosing columns or target encoding, it's huge. The pipeline avoids both."},
                {"id": "pcon-2", "question": "You save only the `Ridge` model, and not the pipeline. What's missing in the app?", "options": ["All the learned values of the preparation", "The weights", "The training data", "Nothing"], "correctAnswer": 0, "explanation": "Medians, means and categories would have to be rebuilt by hand."},
                {"id": "pcon-3", "question": "Your result is 0.81 with the seed 0, and between 0.74 and 0.82 with other seeds. What do you report?", "options": ["0.82, the best one", "0.81, because the seed 0 is the standard", "Nothing", "The mean and the spread over several seeds"], "correctAnswer": 3, "explanation": "Choosing the luckiest seed is also a kind of overfitting."},
            ]},
        }},
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory", "question": "Which statements about pipelines are true? Select all.", "options": ["In cross-validation, each step is learned again in each round", "`predict` learns a new mean for new data", "They can be used wherever a model is expected", "They prevent every kind of data leakage", "They can be saved as one file"], "correctAnswer": [0, 2, 4], "explanation": "`predict` only applies, and what happens before the pipeline isn't protected by it."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical", "question": "2 number columns (scaled) and one category with 5 values (one-hot). How many columns does the `ColumnTransformer` give?", "correctAnswer": "7", "tolerance": 0.001, "explanation": "$2 + 5 = 7$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory", "question": "You should call `fit_transform` on the test data, so that it's scaled correctly.", "options": ["True", "False"], "correctAnswer": 1, "explanation": "False: only `transform`, with the values learned from the training data."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical", "question": "A pipeline with an imputer and a model runs through a 5-fold cross-validation. How many times does the imputer learn its medians?", "correctAnswer": "5", "tolerance": 0.001, "explanation": "Once per round."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition", "question": "Why did choosing 20 of 5,000 random columns lead to nearly 90% accuracy?", "options": ["Because some columns really contained information", "Because logistic regression always overfits", "Because 100 examples are enough", "Because the choice had already seen the labels of the test folds"], "correctAnswer": 3, "explanation": "The coincidences were chosen so that they fit the test folds, too."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical", "question": "`GridSearchCV` tries 3 values for one setting and 4 for another, with 5 folds, and trains the best one again on all the data. How many trainings are there in total?", "correctAnswer": "61", "tolerance": 0.001, "explanation": "$3 \\cdot 4 \\cdot 5 + 1 = 61$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding", "question": "The model ignores the column \"people\" completely. Why?", "code": "prepare = ColumnTransformer([\n    (\"num\", StandardScaler(), [\"km\"]),\n    (\"cat\", OneHotEncoder(), [\"area\"]),\n])  # the table has: km, area, people",
             "options": ["\"people\" has too many values", "Columns that aren't mentioned are dropped; add it to a list, or set `remainder=\"passthrough\"`", "`StandardScaler` can only handle one column", "The names must be numbers"], "correctAnswer": 1, "explanation": "This happens silently, so always check the number of columns that come out."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical", "question": "In the cross-validation, the model reaches 88%, but on new data from the app only 70%. The preparation was rebuilt by hand for the app. What do you check first?", "options": ["Whether the model needs more trees", "Whether the seed was right", "Whether the app prepares the data exactly as in training; compare the numbers for a few rows", "Whether 88% was too low"], "correctAnswer": 2, "explanation": "Differences between training and app are among the most frequent causes. A saved pipeline makes them impossible."},
            {"id": "q9", "type": "ordering", "dimension": "Practical", "question": "Order the steps of a clean project.", "items": ["Tune the pipeline with cross-validation on the training data", "Set the test data aside", "Test once, and save the fitted pipeline", "Build a pipeline of preparation and model"], "correctAnswer": [1, 3, 0, 2], "explanation": "Split, build, tune, test and save."},
            {"id": "q10", "type": "interview", "dimension": "Intuition", "question": "An interviewer asks: *\"Why do you use pipelines, and how do they prevent data leakage?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["They chain preparation and model into one object, so that new data goes through exactly the same steps with the learned values",
                               "In cross-validation and grid search, all the steps are fitted again on the training folds only, so nothing from the test fold gets in",
                               "A ColumnTransformer handles different columns, everything can be tuned together and saved as one file; but steps before the pipeline, grouped rows and future information still need care"], "explanation": "Same steps, honest tests, practical benefits, and the limits."},
        ]},
        "apply": {
            "instruction": "**Write the recipe card.** Build a complete pipeline with scikit-learn for the delivery times, with gaps, categories and hours. (Loading scikit-learn and pandas takes a few seconds the first time.)\n\n1. `Clock` and `build_preparer`: your own step, and a `ColumnTransformer` for all the columns.\n2. `build_model` and `cv_error`: chain it with a model, and test it honestly.\n3. `tune`, `pack` and `predict_packed`: tune everything together, and pack it up for the app.\n\nAt the end, two strange orders arrive: from an airport that nobody has ever heard of, and one without a distance. Your pipeline should cope with both. Is the guess for the airport any good? (In truth, it takes 25 minutes longer there.) What could you do about it?",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Prepare every column", "description": "Your own step and a ColumnTransformer.", "tests": M1_TESTS},
                {"id": "m2", "title": "Chain and test", "description": "A pipeline in cross-validation.", "tests": M2_TESTS},
                {"id": "m3", "title": "Tune and pack", "description": "One search, one file.", "tests": M3_TESTS},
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
