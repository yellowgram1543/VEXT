"""
Generates B6.6 "A Project from Start to Finish" (topics as in the scikit-learn user guide and Géron Ch. 2, written in our own words).

Run from the repo root:
    python3 scripts/content/practical-ml/b6_6_project.py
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
OUT = os.path.join(ROOT, "src", "content", "modules", "practical-ml", "chapters", "06-end-to-end-project.json")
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
assert round(1862 / 10.764) == 173 and round(10 / 240 ** 0.5, 2) == 0.65 and 12 / 144 ** 0.5 == 1 and round(2 * 10 / 240 ** 0.5, 1) == 1.3 and 2 * 10 / 4 ** 0.5 == 10
assert (90 * 10 + 10 * 30) / 100 == 12 and (80 * 8 + 20 * 18) / 100 == 10 and 6 / 900 ** 0.5 == 0.2 and round(9 / 240 ** 0.5, 2) == 0.58
assert round(100 * 0.08 * (2 / 3.141592653589793) ** 0.5, 1) == 6.4      # the noise that nobody can predict (without the island)

TRACE_CODE = """prices = [100, 200, 400]
guesses = [110, 180, 460]
misses = [abs(g - p) for g, p in zip(guesses, prices)]
shares = [m / p for m, p in zip(misses, prices)]
average = sum(misses) / len(misses)
percent = round(100 * sum(shares) / len(shares), 1)"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {x: (list(q) if isinstance(q, list) else q) for x, q in ns.items() if x != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[2]["vars"]["misses"] == [10, 20, 60] and TRACE[5]["vars"]["percent"] == 11.7
for step, note in zip(TRACE, ["Three houses, prices in thousands.", "What the model says.", "How far off, in thousands.", "The same as a share of the price.", "On average 30 thousand. The expensive house dominates this number.", "In percent, all three houses count the same."]):
    step["note"] = note

HOUSES = '''def houses(n, rng):
    district = rng.choice(["center", "north", "south", "lake", "island"], n, p=[0.25, 0.3, 0.28, 0.15, 0.02])
    distance = np.where(district == "center", rng.uniform(0, 3, n), rng.uniform(3, 15, n))
    area, built = rng.gamma(9, 11, n).clip(25, 300), rng.integers(1890, 2025, n)
    condition = rng.choice(["poor", "normal", "good"], n, p=[0.2, 0.5, 0.3])
    log_price = (np.log(3000 * area) + pd.Series(district).map({"center": 0.35, "north": 0, "south": -0.15, "lake": 0.3, "island": 0.2}).to_numpy()
                 + pd.Series(condition).map({"poor": -0.25, "normal": 0, "good": 0.15}).to_numpy()
                 - 0.004 * (2026 - built) + 0.5 * (built < 1920) * (district == "center") - 0.03 * distance
                 + rng.normal(0, 0.08, n) + rng.normal(0, 0.35, n) * (district == "island"))
    price = np.exp(log_price).round(-2)
    table = pd.DataFrame({"area": area.round(), "rooms": (area / 28 + rng.normal(0, 0.6, n)).round().clip(1), "built": built, "distance": distance.round(1),
                          "district": district.astype(object), "condition": condition.astype(object), "commission": (0.03 * price).round(), "price": price})
    table.loc[rng.random(n) < 0.04, "area"] *= 10.764            # typed in square feet
    table.loc[rng.random(n) < 0.08, "distance"] = np.nan
    table.loc[rng.random(n) < 0.15, "condition"] = np.nan
    return pd.concat([table, table.sample(n // 25, random_state=0)], ignore_index=True)'''

CODE_LOOK = """import numpy as np
import pandas as pd

""" + HOUSES + """

table = houses(1000, np.random.default_rng(0))
print(table.head(4).to_string())
print('rows:', len(table), ' exact copies:', table.duplicated().sum())
print('gaps:', {k: int(v) for k, v in table.isna().sum().items() if v})
print('largest areas:', table['area'].nlargest(3).round().tolist())
related = table.corr(numeric_only=True)['price'].drop('price').sort_values(ascending=False)
print('correlation with the price:', {k: round(float(v), 2) for k, v in related.items()})"""

CODE_BOOT = """import numpy as np
rng = np.random.default_rng(0)

errors = rng.gamma(1.5, 5, 200)                  # the errors (in percent) on 200 test houses
means = [rng.choice(errors, 200).mean() for _ in range(2000)]     # draw 200 again, with repetition
low, high = np.percentile(means, [2.5, 97.5])
print(f'error on the test houses: {errors.mean():.1f}%')
print(f'plausible range:          {low:.1f}% to {high:.1f}%')
print(f'half of the houses are off by less than {np.median(errors):.1f}%, one in ten by more than {np.percentile(errors, 90):.1f}%')"""

OUT_LOOK, OUT_BOOT = run(CODE_LOOK), run(CODE_BOOT)
print(OUT_LOOK, OUT_BOOT, sep="\n")

APPLY_STARTER = '''import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

NUMBERS, CATEGORIES = ["area", "rooms", "age", "distance"], ["district", "condition"]


def clean(table):
    # TODO: remove exact copies (drop_duplicates) and the column "commission",
    # and number the rows anew (reset_index(drop=True))
    pass


def percent_error(y, guess):
    # TODO: the mean of |guess - y| / y, in percent
    pass


def prepare(X):
    # TODO: on a copy of X:
    #   areas above 400 were typed in square feet: divide them by 10.764
    #   new column "age" = 2026 - built
    pass


def build(estimator):
    # TODO: a Pipeline with three steps:
    #   "prepare":  FunctionTransformer(prepare)
    #   "columns":  ColumnTransformer: NUMBERS (fill with the median, scale), CATEGORIES (fill with "unknown", one-hot, ignore unknown ones)
    #   "model":    the estimator
    # Wrap it in TransformedTargetRegressor(pipe, func=np.log, inverse_func=np.exp), so that it learns the log of the price.
    pass


def compare(models, X, y):
    # TODO: a dictionary: name -> percent error in a 5-fold cross-validation (as a positive number, 10 means 10%)
    # Use KFold(5, shuffle=True, random_state=0) and scoring="neg_mean_absolute_percentage_error" (this one gives 0.1 for 10%).
    pass


def error_by_group(y, guess, groups):
    # TODO: a dictionary: group -> percent error, the worst group first
    pass


def train_final(table):
    # TODO: your best model! Clean the raw table, and train on all of it. Return the fitted model.
    # It will be graded on houses it has never seen: the error must be below 11%.
    pass


''' + HOUSES + '''


table = houses(1200, np.random.default_rng(1))
if clean(table) is not None and percent_error([1], [1]) is not None:
    data = clean(table)
    print(f"{len(table)} rows, {len(data)} after cleaning")
    train, test = train_test_split(data, test_size=0.2, random_state=0)
    X, y, X_test, y_test = train.drop(columns="price"), train["price"], test.drop(columns="price"), test["price"]
    print(f"baseline (always the median): {percent_error(y_test, np.full(len(test), y.median())):.1f}% error")
    if prepare(X) is not None and build(Ridge()) is not None:
        models = {"ridge": build(Ridge()), "forest": build(RandomForestRegressor(60, random_state=0)), "boosting": build(GradientBoostingRegressor(random_state=0))}
        errors = compare(models, X, y)
        if errors is not None:
            for name, error in errors.items():
                print(f"{name:<9} {error:.1f}% in cross-validation")
            best = models[min(errors, key=errors.get)].fit(X, y)
            guess = best.predict(X_test)
            print(f"test, opened once: {percent_error(y_test, guess):.1f}% error")
            if error_by_group(y_test, guess, X_test["district"]) is not None:
                print("by district:", {k: round(v, 1) for k, v in error_by_group(y_test, guess, X_test["district"]).items()})
                print("test houses per district:", X_test["district"].value_counts().to_dict())
'''
M1_TESTS = """import numpy as np
import pandas as pd
_t = pd.DataFrame({'area': [50.0, 80.0, 50.0, 50.0], 'commission': [3.0, 6.0, 3.0, 4.0], 'price': [100.0, 200.0, 100.0, 130.0]})
_c = clean(_t)
assert _c is not None, 'clean returns nothing yet'
assert list(_c.columns) == ['area', 'price'], 'the commission is only known after the sale: remove it'
assert _c['price'].tolist() == [100, 200, 130] and list(_c.index) == [0, 1, 2], 'one exact copy must go, and the rows are numbered anew'
assert len(_t) == 4 and 'commission' in _t, 'the original table must not change'
_e = percent_error([100, 200, 400], [110, 180, 460])
assert _e is not None, 'percent_error returns nothing yet'
assert abs(_e - 35 / 3) < 1e-9, 'divide each miss by the true price'
_x = pd.DataFrame({'area': [50.0, 1076.4, 400.0, np.nan], 'built': [2000, 1926, 2020, 1900]})
_p = prepare(_x)
assert _p is not None, 'prepare returns nothing yet'
assert np.allclose(_p['area'], [50, 100, 400, np.nan], equal_nan=True), 'only areas above 400 are in square feet'
assert _p['age'].tolist() == [26, 100, 6, 126]
assert _x['area'].tolist()[1] == 1076.4 and 'age' not in _x, 'work on a copy'"""
M2_TESTS = """import numpy as np
import pandas as pd
_g = np.random.default_rng(0)
_X = pd.DataFrame({'area': _g.uniform(30, 200, 120), 'rooms': _g.integers(1, 7, 120), 'built': _g.integers(1900, 2020, 120), 'distance': _g.uniform(0, 10, 120), 'district': _g.choice(['a', 'b'], 120).astype(object), 'condition': _g.choice(['x', 'y'], 120).astype(object)})
_y = 1000 * _X['area'] * np.where(_X['district'] == 'a', 2, 1)
_X.loc[3, 'distance'] = np.nan
_X.loc[4, 'condition'] = np.nan
_m = build(Ridge(0.01))
assert _m is not None, 'build returns nothing yet'
assert isinstance(_m, TransformedTargetRegressor), 'wrap the pipeline, so that it learns the log of the price'
_m.fit(_X, _y)
assert list(_m.regressor_.named_steps) == ['prepare', 'columns', 'model'], 'the steps must be called prepare, columns and model'
_n = _X.iloc[[0, 0]].copy()
_n['district'] = ['a', 'b']
_a, _b = _m.predict(_n)
assert 1.9 < _a / _b < 2.1, 'with the log, the district works as a factor'
_u = _X.iloc[[0]].copy()
_u['district'], _u['condition'], _u['distance'] = 'never seen', None, np.nan
assert np.isfinite(_m.predict(_u)).all(), 'gaps and unknown districts must work'
_f = _X.iloc[[0, 0]].copy()
_f['area'] = [100.0, 1076.4]
assert abs(np.diff(_m.predict(_f))[0]) < 1, 'prepare must be a step of the pipeline'
_r = compare({'r': build(Ridge(0.01)), 's': build(Ridge(1000))}, _X, _y)
assert _r is not None, 'compare returns nothing yet'
assert list(_r) == ['r', 's'] and 0 < _r['r'] < _r['s'], 'one positive error for each model'
_w = []
for _i, _j in KFold(5, shuffle=True, random_state=0).split(_X):
    _w.append(percent_error(_y.iloc[_j], build(Ridge(0.01)).fit(_X.iloc[_i], _y.iloc[_i]).predict(_X.iloc[_j])))
assert abs(_r['r'] - np.mean(_w)) < 1e-6, 'in percent, with the given folds'"""
M3_TESTS = """import numpy as np
import pandas as pd
_e = error_by_group([100, 100, 200, 200], [110, 90, 260, 200], ['a', 'a', 'b', 'b'])
assert _e is not None, 'error_by_group returns nothing yet'
assert list(_e) == ['b', 'a'] and abs(_e['b'] - 15) < 1e-9 and abs(_e['a'] - 10) < 1e-9, 'the worst group first'
""" + HOUSES.replace("def houses(", "def _houses(") + """
_final = train_final(_houses(1200, np.random.default_rng(11)))
assert _final is not None, 'train_final returns nothing yet'
_new = _houses(1500, np.random.default_rng(12)).drop_duplicates()
_guess = _final.predict(_new.drop(columns=['price', 'commission']))
_score = 100 * np.mean(np.abs(_guess - _new['price']) / _new['price'])
print(f'graded on new houses: {_score:.1f}% error')
assert _score < 11, f'{_score:.1f}% error on new houses. It must be below 11%: try another model, or check your steps'"""
_sol = open(os.path.join(HERE, "solutions", "06-end-to-end-project.apply.py"), encoding="utf-8").read()
for _q in (M1_TESTS, M2_TESTS, M3_TESTS):
    print(run(_sol + "\n" + _q))
_demo = run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("def houses"):])
print(_demo)
for _w in ["median): 45.4%", "ridge     13.1%", "forest    13.1%", "boosting  11.5%", "opened once: 10.3%", "'island': 35.3", "'island': 4}"]:
    assert _w in _demo, _w
# the grades of simpler solutions, as mentioned in the instruction
for _est, _grade in [("Ridge()", "13.1%"), ("RandomForestRegressor(60, random_state=0)", "11.5%")]:
    assert _grade in run(_sol.replace("build(GradientBoostingRegressor(random_state=0)).fit", f"build({_est}).fit") + "\n" + M3_TESTS.replace("< 11,", "< 99,"))

# Learning curve for the picture
_ns = {"__name__": "__main__"}
exec(_sol + "\n" + HOUSES, _ns)
_new = _ns["houses"](1500, np.random.default_rng(12)).drop_duplicates()
SIZES, L_TRAIN, L_NEW = [50, 100, 200, 400, 800, 1600, 3200], [], []
for _n in SIZES:
    _t = _ns["houses"](_n, np.random.default_rng(3))
    _m, _c = _ns["train_final"](_t), _ns["clean"](_t)
    L_TRAIN.append(round(_ns["percent_error"](_c["price"], _m.predict(_c.drop(columns="price"))), 1))
    L_NEW.append(round(_ns["percent_error"](_new["price"], _m.predict(_new)), 1))
print("learning curve", L_TRAIN, L_NEW)
assert L_NEW[0] > 19 and 12 <= L_NEW[3] < 12.5 and L_NEW[5] - L_NEW[6] < 0.4 and (L_TRAIN[-1], L_NEW[-1]) == (8.3, 9.6)

P = lambda *steps: {"orientation": "horizontal", "steps": [{"id": f"s{i}", "label": a, "type": t, "status": s, "description": d} for i, (a, t, s, d) in enumerate(steps, 1)]}
chapter = {
    "id": "pm-capstone",
    "slug": "06-end-to-end-project",
    "title": "A Project from Start to Finish",
    "glossary": [
        {"term": "baseline", "definition": "The simplest possible solution, such as \"always the median\". Every model must beat it."},
        {"term": "error analysis", "definition": "Looking closely at where and why the model is wrong, for example group by group."},
        {"term": "learning curve", "definition": "The error, drawn against the number of training examples."},
        {"term": "model card", "definition": "One page that says what a model is for, how good it is, and where it shouldn't be used."},
        {"term": "data drift", "definition": "The world changes, so that new data no longer looks like the training data."},
        {"term": "percent error", "definition": "The average miss as a share of the true value (often called MAPE)."},
    ],
    "stages": {
        "understand": {"blocks": [
            {"id": "u-story", "type": "story", "title": "The House by the Lake",
             "content": "Meena wants to open a second stall, and to live above it. \"What does a house by the lake cost?\" she asks.\n\nHer niece is thrilled. \"I'll build you a model!\" She opens her laptop and has already typed the first line.\n\n\"Wait\", says Meena. \"What are you going to do with the answer?\"\n\nThe niece stops. \"I... tell you the price?\"\n\n\"I don't need a price to the last coin. I want to know whether an offer is *much too expensive*. If you're off by a tenth, that's fine. If you tell me nonsense about one single house, and I buy it, that's not fine.\"\n\nThe niece closes the laptop again and takes a sheet of paper. At the top, she writes: *What decision? How exact? What if it's wrong?*\n\n\"Now you're building me something\", says Meena, and brings her a chai."},
            {"id": "u-idea", "type": "callout", "data": {"variant": "key-idea", "label": "The whole way in eight steps",
             "body": "1. **Ask:** which decision will be made with it?\n2. **Look:** get to know the data.\n3. **Split:** put the test data away.\n4. **Baseline:** the simplest solution.\n5. **Build:** a pipeline with preparation and model.\n6. **Improve:** compare, look at the errors, tune.\n7. **Test:** once.\n8. **Write it up:** for people, with the limits.\n\nYou know every single step already. In this chapter, you do them all in one go, with house prices. The data is invented, but it has the same problems as real data."}},
            {"id": "u-viz-way", "type": "visualizer", "title": "Most people only see the third box", "data": {"lens": "pipeline", "visualizerData": P(
                ("Ask", "data", "completed", "decision, measure, risks"), ("Look", "transform", "completed", "errors, gaps, leaks"), ("Build", "model", "active", "baseline, pipeline, tuning"), ("Explain", "output", "pending", "test, write up, watch"))}},
            {"id": "u-frame", "type": "callout", "data": {"variant": "definition", "label": "Step 1: Ask before you type",
             "body": "Four questions, answered in writing:\n\n- **Which decision?** Recognize offers that are far too expensive.\n- **What's known at that moment?** Area, year, district. *Not* the commission, which only exists after the sale.\n- **How is success measured?** Meena thinks in shares: \"off by a tenth\". So we take the **[[percent error]]**:\n\n$$\\frac{100}{n} \\sum_{i=1}^{n} \\frac{|\\hat{y}_i - y_i|}{y_i}$$\n\n- **What's good enough?** About 10%. And what happens if it's wrong?\n\nOften, the answer is: \"For that, you don't need a model at all.\" That's a good result, too!"}},
            {"id": "u-we", "type": "worked-example", "title": "Percent or money?", "data": [
                {"label": "Three houses", "content": "True prices (in thousands): 100, 200, 400. The model says 110, 180, 460."}, {"label": "In money", "content": "The misses are 10, 20 and 60. That's 30 on average, and the expensive house makes up two thirds of it."},
                {"label": "As shares", "content": "$10\\%$, $10\\%$ and $15\\%$."}, {"label": "Percent error", "content": "$\\frac{35\\%}{3} \\approx 11.7\\%$. Each house counts the same."}],
             "meta": {"insight": "The measure decides what your model is good at. A bank that adds up losses in money would choose the first one."}},
            {"id": "u-look", "type": "callout", "data": {"variant": "definition", "label": "Step 2: Look at the data",
             "body": "Before anything else, look at a few rows. Then ask the table some questions. In our 1,040 rows, that brings to light:\n\n- **40 exact copies.** If one lands in the training and one in the test, you're testing from memory.\n- **An area of 1,862 square metres.** A palace? No: some people typed square *feet*. $1862 / 10.764 \\approx 173$.\n- **Gaps** in the distance and in the condition.\n- **A correlation of 1.0** between the commission and the price. Too good to be true: it's calculated *from* the price. A leak!\n- The area is only weakly related to the price (0.09)? That can't be. The wrong units have hidden the connection.\n\nEach of these five discoveries is worth more than a night of tuning."}},
            {"id": "u-prediction", "type": "prediction-prompt", "content": "You leave the column \"commission\" in the data. What happens?",
             "data": {"options": ["Nothing changes", "The test error gets much better, and the model is useless in practice", "The test error gets worse", "The training fails"], "answer": "The test error gets much better, and the model is useless in practice.", "explanation": "The commission is always 3% of the price. So the model calculates the price backwards. But for a house that hasn't been sold yet, there's no commission. No test can warn you about that, only the question: \"Do I know this at that moment?\""}},
            {"id": "u-split", "type": "callout", "data": {"variant": "key-idea", "label": "Steps 3 and 4: Put away, and start simply",
             "body": "**Split.** Set 20% aside and don't look at it any more. Even looking at pictures of the test data influences your ideas. (Remove the exact copies first!)\n\n**[[baseline]].** What does the simplest solution achieve? Always answer with the median price: 45% error.\n\nThis number gives everything else a meaning. \"13% error\" sounds good or bad only in comparison. And sometimes, the baseline is a person or a simple rule, such as \"area times the usual price per square metre in the district\". If your model can't clearly beat this rule, use the rule."}},
            {"id": "u-build", "type": "callout", "data": {"variant": "definition", "label": "Step 5: Build the pipeline",
             "body": "Everything that touches the data goes into *one* object (B6.3):\n\n- repair the units, and turn the year into an age\n- fill gaps, scale numbers, encode categories\n- the model\n\n**And the target?** Prices work with factors: a lake view makes a house 30% more expensive, and not \"by 50,000\". So let the model learn $\\log(\\text{price})$ (B6.1). Then factors become sums. `TransformedTargetRegressor` converts the predictions back.\n\nGet everything running with a *simple* model first. A complete chain with a ridge is worth more than half a chain with a neural network."}},
            {"id": "u-viz-inside", "type": "visualizer", "title": "Inside the finished model", "data": {"lens": "pipeline", "visualizerData": P(
                ("Repair", "transform", "completed", "units, age"), ("Prepare", "transform", "completed", "fill, scale, encode"), ("Model", "model", "active", "predicts the log"), ("Exp", "output", "pending", "back to a price"))}},
            {"id": "u-improve", "type": "callout", "data": {"variant": "definition", "label": "Step 6: Compare a few different ones",
             "body": "Try models of *different kinds*, each with cross-validation:\n\n- ridge: 13.1%\n- random forest: 13.1%\n- gradient boosting: 11.5%\n\nBoosting wins. Why? In this town, very old houses in the center are especially expensive. That's an interaction (B6.1), and a linear model can't see it.\n\nOnly then comes tuning (B6.5), and only as long as it's worth it."}},
            {"id": "u-viz-learn", "type": "visualizer", "title": "Would more data help?", "data": {"lens": "loss", "visualizerData": {"labels": SIZES, "trainLoss": L_TRAIN, "valLoss": L_NEW, "xAxisLabel": "number of training houses (error in percent)"}}},
            {"id": "u-curve", "type": "callout", "data": {"variant": "key-idea", "label": "What the learning curve tells you",
             "body": "The **[[learning curve]]** above shows the error on the training data and on new houses:\n\n- **A large gap** between the two: overfitting. More data helps, or a simpler model.\n- **Close together, but both high:** the model is too simple, or information is missing. More data of the same kind doesn't help.\n\nHere, the step from 50 to 400 houses brings a lot: from 20% to 12%. From 1,600 to 3,200, it's hardly anything. So before you spend weeks collecting more houses, ask instead: which *new column* would help?"}},
            {"id": "u-errors", "type": "callout", "data": {"variant": "definition", "label": "The most useful hour: error analysis",
             "body": "An average hides a lot. In an **[[error analysis]]**, you look at the errors group by group. In our project, by district:\n\n- center, lake, north, south: 8% to 11%\n- **island: 35%**\n\nOn the island, the model is practically guessing! There are only a few houses there, and the price depends on something that isn't in the table (the sea view, perhaps).\n\nNow you have choices: collect more island houses, add the missing column, or tell Meena honestly: \"I can't say anything about the island.\" Also look at the twenty largest errors one by one. Behind many of them, there's a mistake in the data."}},
            {"id": "u-test", "type": "callout", "data": {"variant": "theorem", "label": "Step 7: Test once, and say how sure you are",
             "body": "The test shows 10.3% error. But with other test houses, it would have been a slightly different number. If the errors of single houses have the standard deviation $s$, then the average over $n$ houses fluctuates by about\n\n$$\\frac{s}{\\sqrt{n}}.$$\n\nIn our test, $s = 10$ points and $n = 240$, so that's about $0.65$ points. A range of about two of them on each side is usual: \"10.3%, plus or minus 1.3\".\n\nOur test has only 4 island houses, with errors of 5%, 20%, 45% and 71%. So \"35%\" only means: *bad, but we don't know exactly how bad*.",
             "proof": "The variance of a sum of $n$ independent errors is $n s^2$. Dividing the sum by $n$ divides the variance by $n^2$, which leaves $\\frac{s^2}{n}$. The square root is $\\frac{s}{\\sqrt{n}}$ (A4.4)."}},
            {"id": "u-viz-sure", "type": "visualizer", "title": "How exact is a test result?", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": 4, "max": 1000, "label": "number of test houses"}, "y": {"min": 0, "max": 10, "label": "plus or minus (points)"},
                "params": [{"name": "s", "min": 1, "max": 20, "step": 1, "value": 10, "label": "spread of the single errors"}, {"name": "n", "min": 4, "max": 1000, "step": 4, "value": 240, "label": "test houses"}],
                "functions": [{"expr": "2*s/sqrt(x)", "label": "two standard errors", "color": PURPLE}], "points": [{"x": "n", "y": "2*s/sqrt(n)", "label": "you", "color": ORANGE}],
                "instructions": "With 240 test houses, the result is exact to about 1.3 points. With 4, it's plus or minus 10 points: practically worthless. For half the uncertainty, you need four times as many houses. If two models differ by less than this range, don't celebrate yet."}}},
            {"id": "u-fill", "type": "fill-step", "title": "Your turn: read a result", "data": {"steps": [
                {"content": "A model has an error of 9% on 144 test houses. The single errors have a standard deviation of 12 points."},
                {"blank": True, "prompt": "The standard error is $\\;?$ points", "format": "numeric", "answer": "1", "tolerance": 0.001},
                {"blank": True, "prompt": "Two standard errors below 9% is $\\;?$ %", "format": "numeric", "answer": "7", "tolerance": 0.001},
                {"blank": True, "prompt": "Two standard errors above 9% is $\\;?$ %", "format": "numeric", "answer": "11", "tolerance": 0.001}], "explanation": "$\\frac{12}{\\sqrt{144}} = 1$. So the plausible range goes from 7% to 11%. A second model with 8.5% isn't proven to be better."}},
            {"id": "u-write", "type": "callout", "data": {"variant": "definition", "label": "Step 8: Write it up on one page",
             "body": "A **[[model card]]** for our project:\n\n- **For what:** to recognize offers that are far too expensive. Not for loans or taxes.\n- **Data:** 1,200 houses, invented for this course. Copies removed, square feet repaired.\n- **Method:** gradient boosting on the log of the price, 5-fold cross-validation.\n- **Result:** 10.3% error (plus or minus 1.3) on 240 untouched houses. Always the median: 45%.\n- **Limits:** the island (35% error). Houses above 300 square metres never occurred.\n- **Next step:** collect the view and the noise level.\n\nStart with the *result*, not with your struggle. A reader with one minute should know what the model can do, and what it can't."}},
            {"id": "u-counter", "type": "counterexample", "title": "The project that was finished too early",
             "meta": {"misconception": "When the test result is good, the project is done.",
                      "correction": "That's when it begins to be useful, and to age. Prices rise, new districts are built, a website changes a form, and suddenly the area arrives in different units. This is called data drift. The model doesn't notice, and gives no error message: it just gets worse. So record what comes in and what goes out, compare the new data with the training data every week, check against real sales as soon as they're known, and decide beforehand when you'll train again."}},
            {"id": "u-qc", "type": "quick-check", "data": {"question": "A house cost 300 thousand. The model said 330 thousand. What's the percent error?", "format": "numeric", "answer": "10", "tolerance": 0.001, "explanation": "$\\frac{30}{300} = 10\\%$. You always divide by the *true* price."}},
            {"id": "u-table", "type": "comparison", "title": "Where does the time go?", "data": {"headers": ["Step", "Typical mistake", "Better"], "items": [
                ["Ask", "\"We have data, let's do something\"", "start from a decision"], ["Look", "straight to the model", "read 50 rows yourself"], ["Baseline", "left out", "the median, or a simple rule"], ["Improve", "tuning for weeks", "look at the errors first"], ["Test", "opened ten times", "once, with a range"], ["Write up", "only the best number", "limits and next steps"]]}},
            {"id": "u-pitfall-perfect", "type": "pitfall", "meta": {"misconception": "First I make every single step perfect, and then I go on to the next one.",
                "correction": "Build a simple version of the *whole chain* first, in one day: look, median, ridge, test on validation data, one paragraph of text. Only then do you see where the largest problem is. Often, it's somewhere quite different from where you'd have spent your time. After that, always improve the weakest place."}},
            {"id": "u-pitfall-cause", "type": "pitfall", "meta": {"misconception": "The model says that good condition adds 15%. So if I renovate, my house is worth 15% more.",
                "correction": "The model describes which houses are expensive, and not what makes them expensive. Perhaps rich owners renovate more often, *and* live in better streets. A prediction isn't a cause. For the question \"what happens if I change something?\", you need experiments or special methods. In the write-up, choose your words carefully: \"goes together with\" instead of \"leads to\"."}},
            {"id": "u-deeper", "type": "go-deeper", "title": "From a project to a product",
             "content": "**A range instead of a number.** \"Between 280 and 340 thousand\" is often more useful than \"310\". Train boosting with the quantile loss for 10% and 90%, or use conformal prediction.\n\n**Explaining single predictions.** Permutation importance shows which columns matter overall (B4.1). SHAP values explain one single house: \"+40 thousand because of the lake, -25 because of the condition\".\n\n**The choice of measure.** The percent error punishes guesses that are too high more than guesses that are too low: at most 100% too low, but without a limit too high. So models that minimize it guess a bit low. The error of the logarithm treats both sides the same.\n\n**The log and the mean.** If you average in the log world and convert back, you get something like the *median* and not the mean. For Meena's question, that's fine. For the sum of a thousand houses, the total would be too low.\n\n**Time.** If the data covers several years, train on the old ones and test on the new ones. A random split would let the model look into the future.\n\n**Fairness.** House prices contain old injustices, for example about who was allowed to live where. A model learns them, too. Check the errors for different neighbourhoods, and ask who has a disadvantage.\n\n**Projects for you.** Use a public dataset that you really care about: rents, football, weather, your own running times. For an application, one finished small project with a clear write-up counts more than ten half-finished ones.",
             "data": {"level": "advanced"}},
            {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
             "content": "**An expensive lesson.** A large property website once used its price model to buy thousands of houses itself. When the market turned, the predictions were too high, and it sat on houses that it could only sell at a loss. The company closed this business. Being off by a few percent is harmless for information on a website. It isn't if you buy on the strength of it.\n\n**The seller chooses.** There was a second effect, too: whoever is offered too much says yes, and whoever is offered too little says no. So you mainly get the houses that your model *overestimates*. A test on old data never shows this.\n\n**Job interviews.** \"Tell me about a project\" is one of the most frequent questions. People want to hear exactly these eight steps: the question, the data problems, the baseline, the errors, and what you'd do differently.\n\n**The largest part isn't the model.** Many teams report that most of the time goes into understanding, cleaning and checking the data. You've now seen why."},
            {"id": "u-summary", "type": "summary", "data": {"points": ["Start from a decision, and choose the measure that fits it.", "Look at the data yourself: copies, units, gaps, leaks.", "Put the test data away, and begin with a baseline.",
                "Build the whole chain simply first, and then improve the weakest place.", "Look at the errors group by group. An average hides disasters.", "Test once, and give a range.", "Write one page with the result and the limits, and keep watching the model."],
                "formulas": ["\\frac{100}{n}\\sum \\frac{|\\hat{y} - y|}{y}", "\\pm\\, 2\\,\\frac{s}{\\sqrt{n}}"]}},
        ]},
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Money or percent?", "data": {"code": TRACE_CODE, "trace": TRACE, "predict": [{"atStep": 2, "variable": "misses", "answer": "[10, 20, 60]"}, {"atStep": 5, "variable": "percent", "answer": "11.7"}]}},
                {"id": "r-code-look", "type": "runnable-code", "title": "Look at the table like a detective", "data": {"code": CODE_LOOK, "editable": True, "packages": ["numpy", "pandas"], "expectedOutput": OUT_LOOK}},
                {"id": "r-code-boot", "type": "runnable-code", "title": "How sure is the test result?", "data": {"code": CODE_BOOT, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_BOOT}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw", "data": {"mode": "math", "lines": ["We removed exact copies, and set 20% of the houses aside.", "Always the median gives 45% error. Our model reaches 11.5% in the cross-validation.", "On the test houses, it had 12%. So we tried three other models there, and one reached 10.8%.", "We report the error together with a range and with the limits of the model."],
                    "errorLine": 2, "explanation": "The test houses were used to choose a model. So 10.8% contains luck. The honest answer would have been 12%, or a fresh set of test houses."}},
                {"id": "r-matching", "type": "matching", "title": "Match the discovery to the step", "data": {
                    "left": ["A column has a correlation of 1.0 with the target", "Some areas are ten times too large", "Training error 3%, validation error 15%", "35% error in one district, 9% elsewhere", "The error rises month after month"],
                    "right": ["Ask when this value is known, and probably remove it", "Check the units and repair them", "Overfitting: more data or a simpler model", "Collect data there, or name this limit", "Data drift: compare, and train again"], "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]], "explanation": "None of these problems is solved by a more complicated model."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall", "data": {"shuffle": True, "cards": [
                    {"front": "The first question in a project?", "back": "Which decision will be made with it?"}, {"front": "What's a baseline for?", "back": "It shows what the simplest solution achieves."},
                    {"front": "Why the log of the price?", "back": "Prices work with factors, and the log turns them into sums."}, {"front": "A large gap in the learning curve?", "back": "Overfitting. More data can help."},
                    {"front": "The standard error of an average?", "back": "$\\frac{s}{\\sqrt{n}}$"}, {"front": "What belongs in a model card?", "back": "Purpose, data, method, result, limits, next steps."}, {"front": "What is data drift?", "back": "New data no longer looks like the training data."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back", "data": {"prompt": "In 3–5 sentences, tell Meena what your house-price model can do for her, and what it can't. No technical words!", "minChars": 100,
                    "modelAnswer": "I can tell you roughly what a house should cost, if you give me its size, age, district and condition. For most houses, I'm off by about a tenth. So if an offer is a third above my number, ask why. For the island, I can't help you, because I've seen too few houses there. And I don't know about things that aren't on my list, such as a leaking roof or a loud street, so please go and look at the house yourself.",
                    "rubric": ["What it's useful for, in her words", "How exact it is", "At least one honest limit"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "help", "instruction": "A hospital asks you: \"Predict which patients will miss their appointment.\" Write down the answers to the four questions of step 1.",
                 "solution": "One possible answer: **Decision:** who gets a phone call the day before. **Known at that moment:** earlier appointments, waiting time, distance, weekday; not whether somebody arrived late *on that day*. **Measure:** the staff can make 50 calls a day, so: how many of the missed appointments are among the 50 highest scores (B6.4)? **Good enough:** clearly better than the simple rule \"call everybody who has missed one before\". **If it's wrong:** an unnecessary call is harmless. But if the hospital used it to give appointments to other people instead, it would hit those who already have a hard time. So name this use as forbidden in the model card."},
                {"id": "r-p2", "iconName": "calculator", "instruction": "Model A has 10.3% error, model B 9.9%, both on the same 240 test houses. The single errors have a standard deviation of 9 points. Is B better?",
                 "solution": "The standard error is $\\frac{9}{\\sqrt{240}} \\approx 0.58$ points. The difference of 0.4 is smaller than that, so it could easily be chance. Better: calculate the *difference* for each house, and then its average and standard error. Because both models have the same hard houses, the differences fluctuate less. If it still isn't clear, take the simpler or faster model."},
                {"id": "r-p3", "iconName": "help", "instruction": "Your model has been running for a year. The error has risen from 10% to 16%. Which three causes do you check, and in which order?",
                 "solution": "1. **Has something broken?** Compare the new data with the training data, column by column: more gaps, different units, new categories? That's quick to check and quick to repair. 2. **Have the prices changed in general?** If the model is almost always too low, the level has risen. Then training with fresh data helps, or a column for the date. 3. **Have the houses changed?** Perhaps many offers now come from a district that hardly occurred before. An error analysis by group shows it. Afterwards, set up an alarm, so that you notice it after a week next time, and not after a year."},
            ],
        },
        "practice": {"tabs": {
            "math": {"questions": [
                {"id": "pm-1", "type": "math-numerical", "question": "A house cost 250 thousand. The model says 200 thousand. What's the percent error?", "answer": "20", "tolerance": 0.001, "hint": "$\\frac{50}{250}$"},
                {"id": "pm-2", "type": "math-numerical", "question": "The single errors have a standard deviation of 10 points. You have 100 test houses. What's the standard error of the average (in points)?", "answer": "1", "tolerance": 0.001, "hint": "$\\frac{10}{\\sqrt{100}}$"},
                {"id": "pm-3", "type": "math-numerical", "question": "An area was typed as 1,076.4 square feet. How many square metres is that? (Divide by 10.764.)", "answer": "100", "tolerance": 0.1, "hint": "$\\frac{1076.4}{10.764}$"},
                {"id": "pm-4", "type": "math-numerical", "question": "The north district has 90 test houses with 10% error, and the island has 10 with 30%. What's the overall error (in percent)?", "answer": "12", "tolerance": 0.001, "hint": "$\\frac{90 \\cdot 10 + 10 \\cdot 30}{100}$"},
                {"id": "pm-5", "type": "math-numerical", "question": "Your test result is exact to plus or minus 2 points with 100 houses. How many houses do you need for plus or minus 1 point?", "answer": "400", "tolerance": 0.5, "hint": "Half the uncertainty needs four times as many."},
            ]},
            "coding": {"questions": [
                {"id": "pc-1", "type": "code-completion", "instruction": "Write a clever baseline: `rule_of_thumb(train, new)`. `train` is a list of `(district, area, price)`, and `new` a list of `(district, area)`. Predict: area times the median price per square metre in this district. For an unknown district, use the median over all the training houses.",
                 "initialCode": "from statistics import median\n\ndef rule_of_thumb(train, new):\n    # TODO\n    pass\n\ntrain = [('lake', 100, 400), ('lake', 50, 250), ('lake', 80, 480), ('north', 100, 200)]\nprint(rule_of_thumb(train, [('lake', 60), ('north', 80), ('island', 10)]))",
                 "solution": "from statistics import median\n\ndef rule_of_thumb(train, new):\n    per_metre = {}\n    for district, area, price in train:\n        per_metre.setdefault(district, []).append(price / area)\n    overall = median(price / area for _, area, price in train)\n    return [area * (median(per_metre[d]) if d in per_metre else overall) for d, area in new]\n\ntrain = [('lake', 100, 400), ('lake', 50, 250), ('lake', 80, 480), ('north', 100, 200)]\nprint(rule_of_thumb(train, [('lake', 60), ('north', 80), ('island', 10)]))", "expected": "[300.0, 160.0, 45.0]",
                 "tests": "_t = [('lake', 100, 400), ('lake', 50, 250), ('lake', 80, 480), ('north', 100, 200)]\n_r = rule_of_thumb(_t, [('lake', 60), ('north', 80), ('island', 10)])\nassert _r is not None, 'nothing is returned yet'\nassert _r[0] == 300, 'the median price per square metre at the lake is 5'\nassert _r[1] == 160\nassert _r[2] == 45, 'unknown district: the median over all the houses is 4.5'", "hints": ["First collect a list of `price / area` for each district."]},
                {"id": "pc-2", "type": "code-completion", "instruction": "Write `plausible_range(errors, rounds, rng)`: draw `len(errors)` values from `errors` with repetition (`rng.choices`), and calculate the mean. Do this `rounds` times. Sort the means, and return the ones at the positions `int(0.025 * rounds)` and `int(0.975 * rounds)`.",
                 "initialCode": "import random\n\ndef plausible_range(errors, rounds, rng):\n    # TODO\n    pass\n\nprint(plausible_range([10, 10, 10], 100, random.Random(0)))",
                 "solution": "import random\n\ndef plausible_range(errors, rounds, rng):\n    means = sorted(sum(rng.choices(errors, k=len(errors))) / len(errors) for _ in range(rounds))\n    return means[int(0.025 * rounds)], means[int(0.975 * rounds)]\n\nprint(plausible_range([10, 10, 10], 100, random.Random(0)))", "expected": "(10.0, 10.0)",
                 "tests": "_r = plausible_range([10, 10, 10], 100, random.Random(0))\nassert _r is not None, 'nothing is returned yet'\nassert tuple(_r) == (10, 10)\n_g = random.Random(1)\n_e = [_g.gauss(10, 8) for _ in range(400)]\n_m = sum(_e) / 400\n_low, _high = plausible_range(_e, 1000, random.Random(2))\nassert _low < _m < _high\nassert 1.2 < _high - _low < 2.0, 'about four standard errors wide: draw as many values as there are errors'", "hints": ["`rng.choices(errors, k=len(errors))` draws with repetition."]},
            ]},
            "concept": {"questions": [
                {"id": "pcon-1", "question": "Your boss says: \"We have so much data, do something with AI!\" What do you do first?", "options": ["Train the largest model you can", "Clean all the tables", "Ask which decision should become better, and how it's made today", "Buy more storage"], "correctAnswer": 2, "explanation": "Without a decision, there's no measure, and no way to tell whether it worked. How it's done today is also your baseline."},
                {"id": "pcon-2", "question": "The training error and the validation error are both 25%, and close together. Which step helps?", "options": ["Better features or a more flexible model", "More rows of the same kind", "A stronger penalty", "More folds"], "correctAnswer": 0, "explanation": "That's underfitting. The model has already learned what it can from these columns."},
                {"id": "pcon-3", "question": "The model is excellent on average, but terrible for one small group. What belongs in the write-up?", "options": ["Only the average", "Nothing, because it's a small group", "The average without this group", "Both: the average, and this group as a clear limit"], "correctAnswer": 3, "explanation": "For the people in this group, the average is meaningless."},
            ]},
        }},
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Practical", "question": "Which of these are good habits? Select all.", "options": ["Remove exact copies before the split", "Try five models on the test data, and report the best one", "Compare with a simple baseline", "Hide the groups with large errors", "Give a range with the test result"], "correctAnswer": [0, 2, 4], "explanation": "The test is opened once, and limits belong in the write-up."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical", "question": "Two houses cost 100 and 400 thousand. The model says 120 and 360. What's the average percent error?", "correctAnswer": "15", "tolerance": 0.001, "explanation": "$20\\%$ and $10\\%$, so $15\\%$ on average."},
            {"id": "q3", "type": "true-false", "dimension": "Theory", "question": "A column with a correlation of 1.0 with the target is a lucky find, and should always be used.", "options": ["True", "False"], "correctAnswer": 1, "explanation": "False: it's nearly always a leak. Ask whether the value is known at the moment of the prediction."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical", "question": "The single errors have a standard deviation of 6 points. There are 900 test houses. What's the standard error of the average (in points)?", "correctAnswer": "0.2", "tolerance": 0.001, "explanation": "$\\frac{6}{\\sqrt{900}} = 0.2$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition", "question": "Why do we let the model learn the logarithm of the price?", "options": ["Because prices would otherwise be too large for the computer", "Because the log removes outliers", "Because trees need it", "Because influences on the price act as factors, and we care about the error in percent"], "correctAnswer": 3, "explanation": "In the log world, equal differences mean equal factors."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical", "question": "In the city, there are 80 test houses with 8% error, and in the villages 20 with 18%. What's the overall error (in percent)?", "correctAnswer": "10", "tolerance": 0.001, "explanation": "$\\frac{80 \\cdot 8 + 20 \\cdot 18}{100} = 10$. Each house counts, and not each group."},
            {"id": "q7", "type": "debugging", "dimension": "Coding", "question": "The test result is suspiciously good. What's the reason?", "code": "table = pd.read_csv(\"houses.csv\")\ntrain, test = train_test_split(table, test_size=0.2, random_state=0)\ntrain = train.drop_duplicates()\ntest = test.drop_duplicates()",
             "options": ["`random_state=0` is too good", "The copies were removed after the split, so the same house can be in both parts", "20% is too much for the test", "`drop_duplicates` changes the prices"], "correctAnswer": 1, "explanation": "Remove copies first, and then split."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical", "question": "The learning curve: training error 8.3%, error on new houses 9.6%, hardly any change from 1,600 to 3,200 houses. What's the best next step?", "options": ["Collect 10,000 more houses of the same kind", "Remove half of the columns", "Look for new information, such as the view or the noise", "Train for longer"], "correctAnswer": 2, "explanation": "The curve has become flat. The rest of the error comes from what isn't in the table."},
            {"id": "q9", "type": "ordering", "dimension": "Practical", "question": "Order the steps of a project.", "items": ["Baseline, and then a pipeline with several models", "Clarify the decision and the measure", "Test once, and write it up", "Look at the data, and set the test data aside"], "correctAnswer": [1, 3, 0, 2], "explanation": "Ask, look, build, explain."},
            {"id": "q10", "type": "interview", "dimension": "Intuition", "question": "An interviewer asks: *\"Tell me about a machine learning project, from start to finish.\"* Write your answer with the house prices, then tick the points you covered.",
             "correctAnswer": ["The question and the decision behind it, the measure that fits, and a simple baseline to compare with",
                               "The problems in the data that I found (copies, units, gaps, a leak), and one pipeline, compared with cross-validation",
                               "One honest test with a range, an error analysis with the limits, and what I would do next"], "explanation": "Interviewers listen for your decisions, and not for the names of the models."},
        ]},
        "apply": {
            "instruction": "**The final project of Part B.** You get a messy table with house prices: copies, wrong units, gaps, and a column that gives the answer away.\n\n1. `clean`, `percent_error`, `prepare`: repair the data, and measure what counts.\n2. `build` and `compare`: one pipeline for everything, tested with several models.\n3. `error_by_group` and `train_final`: find the weak spot, and hand in your best model.\n\n`train_final` is **graded on 1,500 new houses** that you've never seen. The error must be below 11%. (Ridge gets 13.1%, and a small random forest 11.5%.) How you get there is up to you.\n\nWhen you've passed, write a model card with five lines: for what, data, result, limits, next step. You've then done a complete project, from the first question to the last sentence. And if you want to go on: how low can you get? Below about 7%, there's only noise left.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Repair and measure", "description": "Clean data and the right measure.", "tests": M1_TESTS},
                {"id": "m2", "title": "Build and compare", "description": "One pipeline, several models.", "tests": M2_TESTS},
                {"id": "m3", "title": "Hand it in", "description": "Error analysis, and a grade on new houses.", "tests": M3_TESTS},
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
