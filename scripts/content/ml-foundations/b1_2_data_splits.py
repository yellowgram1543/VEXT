"""
Generates B1.2 "Train, Validation and Test Data" (topics as in ISLP Ch. 5, Geron Ch. 2, written in our own words).

Run from the repo root:
    python3 scripts/content/ml-foundations/b1_2_data_splits.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "ml-foundations", "chapters", "02-train-validation-test.json")
PURPLE, ORANGE = "#7B287D", "#E07A5F"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def near(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
se = lambda p, n: math.sqrt(p * (1 - p) / n)
assert (10 + 20 + 30) / 3 == 20 and (10 + 20 + 30 + 100) / 4 == 40 and (100 - 10) / (30 - 10) == 4.5
assert near(500 * 0.7, 350) and 500 * 0.15 == 75 and 800 * 0.2 == 160
assert near(se(0.9, 100), 0.03) and near(se(0.9, 10000), 0.003) and near(se(0.8, 400), 0.02) and near(se(0.9, 900), 0.01)
assert round(1.96 * 100 * se(0.9, 100), 1) == 5.9 and round(1.96 * 100 * se(0.9, 1000), 1) == 1.9
assert 450 * 0.6 == 270 and 40 * 0.25 * 5 == 50 and (50 - 10) / 20 == 2 and 200 * 0.05 == 10
assert 2500 * 0.1 == 250 and (4 + 6 + 8) / 3 == 6 and (4 + 6 + 8 + 30) / 4 == 12
VAL = [9.6, 6.1, 4.3, 3.6, 3.4, 3.7, 4.4, 5.6]
TRAIN_L = [9.2, 5.6, 3.7, 2.8, 2.2, 1.6, 1.0, 0.5]
assert VAL.index(min(VAL)) + 1 == 5 and TRAIN_L == sorted(TRAIN_L, reverse=True)

TRACE_CODE = """n = 10
n_val = int(0.2 * n)
n_test = int(0.2 * n)
n_train = n - n_val - n_test
first_test_day = n - n_test"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {"int": int}, ns)
        trace.append({"line": i, "vars": dict(ns)})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[3]["vars"]["n_train"] == 6 and TRACE[4]["vars"]["first_test_day"] == 8
for step, note in zip(TRACE, [
        "Ten days of sales, numbered 0 to 9 and sorted by date.",
        "20% for validation: 2 days.",
        "20% for the test: 2 days.",
        "The rest is for training. Computing it as \"what's left\" makes sure that no day is lost.",
        "Days 0–5 are for training, 6 and 7 for validation, 8 and 9 for the test: always the newest at the end."]):
    step["note"] = note

CODE_BEST = """import random
random.seed(1)

def questions(n):
    return [random.choice('AB') for _ in range(n)]

validation, test = questions(100), questions(100)

# 50 "models" that know nothing: they all just guess
results = []
for m in range(50):
    val_score = sum(g == a for g, a in zip(questions(100), validation))
    test_score = sum(g == a for g, a in zip(questions(100), test))
    results.append((val_score, test_score))

best = max(results)
print('average validation score:', sum(v for v, _ in results) / 50, '%')
print('best model on validation:', best[0], '%')
print('the same model on test:  ', best[1], '%')"""

CODE_LEAK = """import random
random.seed(0)

def accuracy(feature, labels, rows):
    return sum(feature[i] == labels[i] for i in rows) / len(rows)

def experiment(leak):
    n = 60
    labels = [random.randint(0, 1) for _ in range(n)]           # pure chance
    features = [[random.randint(0, 1) for _ in range(n)] for _ in range(500)]
    train, test = range(0, 40), range(40, 60)
    look_at = range(n) if leak else train                       # <- the only difference
    best = max(features, key=lambda f: accuracy(f, labels, look_at))
    return accuracy(best, labels, test)

for leak in [True, False]:
    scores = [experiment(leak) for _ in range(40)]
    name = 'feature chosen with ALL rows' if leak else 'feature chosen with TRAIN rows'
    print(f'{name:<31} test accuracy {sum(scores) / 40:.0%}')"""

OUT_BEST, OUT_LEAK = run(CODE_BEST), run(CODE_LEAK)
print(OUT_BEST, OUT_LEAK, sep="\n")
_best = [float(r.split(":")[1].split()[0]) for r in OUT_BEST.split("\n")]
assert _best[1] >= 58 and abs(_best[2] - 50) <= 8
_leak = [int(r.split()[-1][:-1]) for r in OUT_LEAK.split("\n")]
assert _leak[0] >= 65 and abs(_leak[1] - 50) <= 4

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np


def split_indices(n, val_frac, test_frac, rng):
    # TODO: shuffle the row numbers 0..n-1 with rng and cut them into three parts.
    # Sizes: round(n * val_frac) for validation, round(n * test_frac) for the test, the rest for training.
    # Return (train, val, test) as index arrays.
    pass


def fit_predict(X, y, train, test, k):
    # This pipeline runs without an error, and its results look fantastic.
    # TODO: they're too good to be true. Find every place where the test rows leak in, and fix it.
    mean, std = X.mean(axis=0), X.std(axis=0)
    Z = (X - mean) / std                                  # 1. scale every feature
    score = np.abs(Z.T @ (y - y.mean()))                  # 2. how strongly is it related to y?
    best = np.argsort(score)[-k:]                         #    keep the k best features
    A = np.column_stack([Z[:, best], np.ones(len(X))])
    w = np.linalg.lstsq(A[train], y[train], rcond=None)[0]   # 3. fit a linear model
    return A[test] @ w                                    # 4. predictions for the test rows


def group_split(groups, test_frac, rng):
    # TODO: groups[i] is the customer of row i. Put WHOLE customers into the test set:
    # round(number of customers * test_frac) of them, chosen at random.
    # Return (train rows, test rows).
    pass


def time_split(times, test_frac):
    # TODO: the newest round(n * test_frac) rows are the test. Return (train rows, test rows).
    # The rows may arrive in any order.
    pass


# Pure noise: nothing here can be predicted. An honest average R^2 is around 0 or below.
rng = np.random.default_rng(0)
r2 = []
for _ in range(10):
    X, y = rng.normal(size=(100, 2000)), rng.normal(size=100)
    parts = split_indices(100, 0.0, 0.3, rng) or (np.arange(70), None, np.arange(70, 100))
    train, test = parts[0], parts[2]
    prediction = fit_predict(X, y, train, test, 10)
    r2.append(1 - np.mean((prediction - y[test]) ** 2) / np.mean((y[train].mean() - y[test]) ** 2))
print("average R^2 on pure noise:", round(float(np.mean(r2)), 2))
print("groups:", group_split(["Asha", "Ravi", "Asha", "Lila", "Ravi"], 0.34, rng))
print("time:", time_split([2021, 2024, 2022, 2025, 2023], 0.4))
'''
M1_TESTS = """import numpy as np
_s = split_indices(50, 0.2, 0.3, np.random.default_rng(0))
assert _s is not None, 'split_indices returns nothing yet'
_tr, _va, _te = _s
assert (len(_tr), len(_va), len(_te)) == (25, 10, 15), 'sizes for 50 rows, 20% and 30%, in the order train, val, test'
assert sorted(int(i) for p in _s for i in p) == list(range(50)), 'every row in exactly one part'
assert sorted(int(i) for i in _te) != list(range(int(min(_te)), int(min(_te)) + 15)), 'shuffle before you cut'
_o = split_indices(50, 0.2, 0.3, np.random.default_rng(0))
assert all(np.array_equal(a, b) for a, b in zip(_s, _o)), 'the same seed must give the same split: use the given rng'
_z = split_indices(7, 0.0, 0.3, np.random.default_rng(1))
assert [len(p) for p in _z] == [5, 0, 2]"""
M2_TESTS = """import numpy as np
_r = np.random.default_rng(5)
_X, _y = _r.normal(size=(60, 300)) * 3 + 1, _r.normal(size=60)
_tr, _te = np.arange(40), np.arange(40, 60)
_p = fit_predict(_X, _y, _tr, _te, 4)
assert np.shape(_p) == (20,), 'one prediction per test row'
_y2 = _y.copy()
_y2[_te] = _r.normal(size=20) * 9
assert np.allclose(_p, fit_predict(_X, _y2, _tr, _te, 4)), 'the predictions change when the TEST answers change: something still looks at y[test]'
_X2 = _X.copy()
_X2[50:] = _X2[50:] * 20 + 100
assert np.allclose(_p[:10], fit_predict(_X2, _y, _tr, _te, 4)[:10]), 'the predictions for some rows change when OTHER test rows change: check the scaling'
_Xg = _r.normal(size=(80, 6)) * np.array([1, 10, 1000, 1, 100, 1])
_yg = 3 * _Xg[:, 1] - 0.5 * _Xg[:, 4] + 2
_pg = fit_predict(_Xg, _yg, np.arange(60), np.arange(60, 80), 2)
assert np.allclose(_pg, _yg[60:]), 'it must still scale BEFORE it chooses the best k features, and then fit the model'"""
M3_TESTS = """import numpy as np
_g = np.array(['a', 'b', 'a', 'c', 'd', 'b', 'a', 'e', 'c', 'e'])
_s = group_split(_g, 0.4, np.random.default_rng(0))
assert _s is not None, 'group_split returns nothing yet'
_tr, _te = _s
assert sorted([int(i) for i in _tr] + [int(i) for i in _te]) == list(range(10)), 'every row exactly once'
assert not set(_g[_tr]) & set(_g[_te]), 'a customer must not appear on both sides'
assert len(set(_g[_te])) == 2, '40% of the five customers are two'
assert len({tuple(sorted(set(_g[group_split(_g, 0.4, np.random.default_rng(s))[1]]))) for s in range(12)}) > 2, 'choose the customers at random'
_t = time_split([5, 1, 4, 2, 3], 0.4)
assert _t is not None, 'time_split returns nothing yet'
assert sorted(int(i) for i in _t[1]) == [0, 2], 'the newest rows are those with the times 5 and 4'
assert sorted(int(i) for i in _t[0]) == [1, 3, 4]
_t = time_split([1, 2, 3], 0.0)
assert len(_t[0]) == 3 and len(_t[1]) == 0, 'a test fraction of 0 must leave all rows for training'"""
_ns = {}
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "02-train-validation-test.apply.py"), encoding="utf-8").read(), _ns)
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)
_demo = APPLY_STARTER[APPLY_STARTER.index("# Pure noise"):]
_sol = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "02-train-validation-test.apply.py"), encoding="utf-8").read()
_broken, _fixed = run(APPLY_STARTER).split("\n")[0], run(_sol + "\n" + _demo).split("\n")[0]
print("broken:", _broken, "| fixed:", _fixed)
assert float(_broken.split()[-1]) > 0.2 and float(_fixed.split()[-1]) < 0

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "mf-data-splits",
    "slug": "02-train-validation-test",
    "title": "Train, Validation and Test Data",
    "glossary": [
        {"term": "training set", "definition": "The examples from which the model learns its parameters."},
        {"term": "validation set", "definition": "Examples used to compare models and choose settings. The model doesn't train on them."},
        {"term": "test set", "definition": "Examples that are used once, at the very end, for an honest estimate of the performance on new data."},
        {"term": "hyperparameter", "definition": "A setting that you choose before training, such as the learning rate or the depth of a tree."},
        {"term": "data leakage", "definition": "Information that you won't have in real use gets into training or into your decisions, and makes the results look too good."},
        {"term": "i.i.d.", "definition": "Independent and identically distributed: every example comes from the same source, and none tells you anything about another."},
        {"term": "stratified split", "definition": "A split that keeps the share of every class the same in all parts."},
        {"term": "distribution shift", "definition": "The data in real use differs from the training data, for example because time has passed."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Everybody Loves It (Says the Family)",
                 "content": "Meena has a new recipe. For three weeks her family has tasted it: more ginger, less sugar, a bit of fennel. She changed it until all six of them said \"perfect!\"\n\nProudly she puts it on the menu. The customers' verdict: \"Interesting…\"\n\nWhat went wrong? The recipe was tuned to exactly these six tongues. Asking the *same* six people whether it's good is no test at all. She'd have needed someone who had nothing to do with the recipe.\n\nModels are the same. They always look good on the data that shaped them. This chapter is about keeping some honest strangers in reserve, and about the many sneaky ways in which they stop being strangers."},
                {"id": "u-why", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Why we split",
                          "body": "We want to know how a model does on **new** data. But new data comes only later. The trick: pretend that part of our data is new. Hide it, train without it, and then compare the predictions with the hidden answers.\n\nThis works only as long as the hidden part has had **no influence at all** on the model."}},
                {"id": "u-three", "type": "callout",
                 "data": {"variant": "definition", "label": "Three parts with three jobs",
                          "body": "- **[[training set]]**: the model learns its parameters here (weights, thresholds).\n- **[[validation set]]**: *you* learn here. You compare models and choose the value of each [[hyperparameter]], such as the learning rate or the number of features.\n- **[[test set]]**: used **once**, at the very end. It says how good the final choice really is.\n\nA common split is 60/20/20 or 80/10/10. With millions of examples, 1% for the test can be plenty."}},
                {"id": "u-viz-pipe", "type": "visualizer", "title": "The honest order of work",
                 "data": {"lens": "pipeline", "visualizerData": {
                     "orientation": "horizontal",
                     "steps": [{"id": "s1", "label": "Split first", "type": "data", "status": "completed", "description": "and lock the test away"},
                               {"id": "s2", "label": "Train", "type": "model", "status": "completed", "description": "prepare the data and train many candidates"},
                               {"id": "s3", "label": "Choose", "type": "transform", "status": "active", "description": "the best one on validation"},
                               {"id": "s4", "label": "Test once", "type": "output", "status": "pending", "description": "report this number"}]}}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "50 \"models\" just toss a coin to answer 100 yes/no questions. You pick the one with the best validation score. What will this score be, roughly?",
                 "data": {"options": ["Exactly 50%", "About 60%", "About 90%", "Below 50%"],
                          "answer": "About 60%.",
                          "explanation": "Each one gets around 50%, with random ups and downs of about 5 points. The best of 50 was simply the luckiest. On new questions it falls back to about 50%. That's why the validation score of the *winner* is too good, and why you need a test set as well."}},
                {"id": "u-why-val", "type": "callout",
                 "data": {"variant": "theorem", "label": "Why two sets aren't enough",
                          "body": "Suppose you compare many models on the test set and report the best score. This score contains two things: real quality **and luck**. The more candidates you try, the more luck you pick up.\n\nSo choosing is a form of training too. Whatever you use for choosing is used up, and you need a third, untouched part for the final number.\n\nRule: **every decision that you make by looking at a score uses that data up a little.**"}},
                {"id": "u-viz-loss", "type": "visualizer", "title": "What the validation set is good for",
                 "data": {"lens": "loss", "visualizerData": {
                     "labels": [1, 2, 3, 4, 5, 6, 7, 8], "trainLoss": TRAIN_L, "valLoss": VAL, "xAxisLabel": "complexity of the model"}}},
                {"id": "u-loss-text", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Reading the picture",
                          "body": "On the training data, the more complex model always looks better. If you went by this curve, you'd choose number 8. The validation curve tells another story: up to number 5, the models really improve. After that, they only learn the training data by heart.\n\nSo you choose number 5. Why the curve has this U shape is the topic of B1.3."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: cut the data",
                 "data": {"steps": [
                     {"content": "Meena has 500 days of data and chooses the split 70/15/15."},
                     {"blank": True, "prompt": "Days for training: $\\;?$", "format": "numeric", "answer": "350"},
                     {"blank": True, "prompt": "Days for validation: $\\;?$", "format": "numeric", "answer": "75"},
                     {"blank": True, "prompt": "Days that she may not look at before the end: $\\;?$", "format": "numeric", "answer": "75"}],
                     "explanation": "More training data makes the model better, and more test data makes the measurement better. The split is a compromise."}},
                {"id": "u-size", "type": "callout",
                 "data": {"variant": "theorem", "label": "How exact is a test score?",
                          "body": "A test score is an estimate from a sample, so it has a standard error (A5.9). For an accuracy $p$ on $n$ test examples:\n\n$$\\text{SE} = \\sqrt{\\frac{p(1 - p)}{n}}.$$\n\nWith $p = 0.9$ and $n = 100$, that's 3 percentage points. So \"90%\" really means \"probably between 84% and 96%\". A model with 91% isn't clearly better than one with 90%. With $n = 10{,}000$, the standard error is only $0.3$ points."}},
                {"id": "u-viz-se", "type": "visualizer", "title": "Small test sets are blurry",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 1000, "label": "test examples n"},
                     "y": {"min": 0, "max": 20, "label": "± percentage points"},
                     "params": [{"name": "n", "min": 20, "max": 1000, "step": 10, "value": 100, "label": "test examples"},
                                {"name": "p", "min": 0.5, "max": 0.99, "step": 0.01, "value": 0.9, "label": "accuracy"}],
                     "functions": [{"expr": "196*sqrt(p*(1 - p)/x)", "label": "95% margin", "color": PURPLE}],
                     "points": [{"x": "n", "y": "196*sqrt(p*(1 - p)/n)", "label": "your test", "color": ORANGE}],
                     "instructions": "The curve shows how far the measured accuracy may easily be off (95% margin). With 100 examples and 90% accuracy it's about ±6 points, and with 1,000 it's about ±2. Before you celebrate an improvement, check whether it's larger than this margin."}}},
                {"id": "u-leak", "type": "callout",
                 "data": {"variant": "definition", "label": "Data leakage",
                          "body": "**[[data leakage]]** means: information that you won't have in real use has found its way into the training or the choice of the model. The score looks great, and in real life the model fails.\n\nThe four usual suspects:\n\n1. **A feature that knows the answer.** \"Date of cancellation\" in a model that predicts cancellations.\n2. **Preparation before the split.** Scaling, filling gaps or choosing features with *all* rows.\n3. **The same thing on both sides.** Duplicates, or several photos of the same patient.\n4. **The future in the training data.** Predicting Monday with the help of Tuesday."}},
                {"id": "u-we", "type": "worked-example", "title": "A leak in one line: scaling",
                 "data": [
                     {"label": "The data", "content": "The training values are 10, 20, 30, and the test value is 100."},
                     {"label": "Wrong", "content": "The mean of **all four** is 40. Subtract it, and every training value is shifted by something that only the test value knows."},
                     {"label": "Right", "content": "The mean of the **training** values is 20. Use this 20 for the test value too: $100 - 20 = 80$."},
                     {"label": "Looks odd?", "content": "With min–max scaling learned from the training data (10 to 30), the test value becomes $\\frac{100 - 10}{20} = 4.5$, far above 1. That's correct: in real use, unusual values will arrive as well."}],
                 "meta": {"insight": "Everything that is computed from data belongs to training: means, ranges, chosen features, and the weights."}},
                {"id": "u-counter", "type": "counterexample", "title": "Predicting pure chance",
                 "meta": {"misconception": "Choosing the best features first and splitting afterwards is harmless. The model itself is only trained on the training rows.",
                          "correction": "Take random features and random labels, so that nothing can be predicted. With hundreds of features, a few fit the labels by accident, *also in the test rows*. If you choose them with all rows, you choose exactly these lucky ones. The test then reports about 70% accuracy on pure chance. In the next stage you can run this experiment. Choose the features with the training rows only, and the score drops to an honest 50%."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "You have 800 examples and keep 20% for the test. How many test examples are there?",
                          "format": "numeric", "answer": "160", "tolerance": 0.001,
                          "explanation": "$0.2 \\times 800 = 160$."}},
                {"id": "u-iid", "type": "callout",
                 "data": {"variant": "definition", "label": "The assumption behind random splits",
                          "body": "A random split pretends that the examples are **[[i.i.d.]]**:\n\n- **identically distributed:** all come from the same source, and new data will too.\n- **independent:** one example tells you nothing about another.\n\nIf that's true, shuffling and cutting is fine. If not, a random split gives you a false sense of safety. So always ask: *what will be new when the model is in use?* New days? New customers? New shops? Then the test set must be new **in the same way**."}},
                {"id": "u-table", "type": "comparison", "title": "Which split for which data?",
                 "data": {"headers": ["Situation", "Split", "Why"],
                          "items": [["Independent examples", "Shuffle, then cut", "every part looks like the whole"],
                                    ["One class is rare", "Stratified: same share of each class", "otherwise the test may hardly contain any"],
                                    ["Several rows per person", "By person", "the model could recognise the person"],
                                    ["Data over time", "By date: newest for the test", "in real use you never know the future"]]}},
                {"id": "u-pitfall-time", "type": "pitfall",
                 "meta": {"misconception": "Shuffling is always right, as we learned for mini-batches.",
                          "correction": "Within the *training* set, shuffling is fine for SGD (A6.3). But if you split a time series at random, the training data contains the days right before and after each test day. The model only has to fill small gaps, which is much easier than predicting the future. Split by date first, and shuffle afterwards inside the training part."}},
                {"id": "u-pitfall-peek", "type": "pitfall",
                 "meta": {"misconception": "I can look at the test score now and then to see whether I'm on the right track.",
                          "correction": "Every look changes what you do next, and so the test data slowly turns into training data. After fifty looks, your test score is as flattering as a validation score. Use the validation set for all decisions. If you've used up the test set, you need fresh data."}},
                {"id": "u-smell", "type": "callout",
                 "data": {"variant": "key-idea", "label": "How to spot a leak",
                          "body": "- The score is **too good to be true**. Treat 99% on a hard problem as a warning.\n- **One feature** is far more important than all the others. Ask when and how it gets into the table.\n- The model is excellent in the test and **poor in real use**.\n- Test with **random labels**: shuffle the targets and repeat everything. If the score is still better than chance, the pipeline leaks.\n\nThe best protection: split first, and put all the preparation into one pipeline that only learns from the training rows (B6.3)."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "After the final test",
                 "content": "**Retraining on everything.** Once you've chosen the model and measured it, you can train the final version on all the data, with the same settings. It has seen more examples, so it's usually a bit better than the one you tested. The test score remains your (slightly cautious) estimate.\n\n**Little data?** If a validation set would be tiny, use cross-validation (B1.7): every example takes a turn in the validation part. Keep the separate test set anyway if you can.\n\n**Distribution shift.** Even a perfect test only speaks about data like the test data. In real use, [[distribution shift]] occurs:\n\n- the *inputs* change: a new kind of customer arrives\n- the *shares* change: suddenly there's much more fraud\n- the *relationship* changes: after a price rise, the same weather leads to fewer cups\n\nNo split protects you from this. Keep measuring while the model is in use, and retrain from time to time.\n\n**Public benchmarks wear out.** If thousands of people optimise for the same test set over the years, the results slowly become too good, even if nobody cheats.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Where this goes wrong in real projects",
                 "content": "**Medical images.** Several X-rays of the same patient end up on both sides of the split. The model recognises the patient, not the illness. Always split by patient.\n\n**Hospital equipment.** If sick people were mostly examined with one device and healthy people with another, a model can learn to recognise the *device*. The test from the same hospitals won't show this. A test with data from a new hospital will.\n\n**Forecasts.** Models for prices or demand shine with a random split and disappoint with a split by date.\n\n**Competitions.** On platforms like Kaggle, there's a public score during the competition and a private one at the end. People who tuned to the public score often fall many places on the last day.\n\n**Language models.** If the questions of a benchmark also appear somewhere in the huge training text, the model may simply know the answers. This is called *contamination*, and it's leakage in its largest form."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "A model always looks good on data that shaped it. Judge it on data that had no influence.",
                     "Training set: learn parameters. Validation set: make choices. Test set: measure once.",
                     "The best of many candidates is also the luckiest. That's why choosing uses data up.",
                     "A test score is an estimate with a margin. Small test sets are blurry.",
                     "Leakage: split first, and learn every preparation step from the training rows only.",
                     "Random splits assume i.i.d. examples. Otherwise split by time or by group.",
                     "If a result is too good to be true, look for a leak."],
                     "formulas": ["\\text{SE} = \\sqrt{\\frac{p(1 - p)}{n}}",
                                  "z = \\frac{x - \\mu_{train}}{\\sigma_{train}}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Cutting ten days by date",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 3, "variable": "n_train", "answer": "6"},
                                      {"atStep": 4, "variable": "first_test_day", "answer": "8"}]}},
                {"id": "r-code-best", "type": "runnable-code", "title": "The luckiest of 50 coin tossers",
                 "data": {"code": CODE_BEST, "editable": True, "packages": [], "expectedOutput": OUT_BEST}},
                {"id": "r-code-leak", "type": "runnable-code", "title": "How to \"predict\" pure chance",
                 "data": {"code": CODE_LEAK, "editable": True, "packages": [], "expectedOutput": OUT_LEAK}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["We split the data into 80% training and 20% test.",
                                    "We train 30 models with different settings on the training data.",
                                    "We choose the model with the best score on the test data: 91%.",
                                    "So on new data we expect 91%."],
                          "errorLine": 2,
                          "explanation": "The test data was used for *choosing*, so the 91% also contains the luck of the winner. Choose with a validation set, and then measure the winner once on the test set."}},
                {"id": "r-matching", "type": "matching", "title": "Match the situation to the right step",
                 "data": {"left": ["Learn the weights", "Choose the learning rate", "Report the final performance", "Predict next month's sales", "Ten recordings from each speaker"],
                          "right": ["Training set", "Validation set", "Test set", "Split by date", "Split by person"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "The test must be new in the same way as the real use."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "What's the validation set for?", "back": "Comparing models and choosing hyperparameters."},
                     {"front": "How often do you use the test set?", "back": "Once, at the end."},
                     {"front": "Data leakage", "back": "Information that you won't have in real use gets into training or choices."},
                     {"front": "From which rows do you compute the mean for scaling?", "back": "Only from the training rows. Then use it for all parts."},
                     {"front": "What does i.i.d. mean?", "back": "Same source for all examples, and none tells you about another."},
                     {"front": "Stratified split", "back": "Every part has the same share of each class."},
                     {"front": "A quick test for leaks", "back": "Shuffle the labels. The score must fall to the level of chance."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain to a colleague why you need a test set although you already have a validation set.",
                          "minChars": 80,
                          "modelAnswer": "We use the validation set to pick the best of many models. The winner is good, but it was also a bit lucky on exactly these examples, so its validation score is too high. The test set had no say in any decision. That's why only its score is an honest estimate for new data, and only as long as we use it once.",
                          "rubric": ["The validation data was used for choosing", "The winner's score contains luck", "The test set stays untouched and is used once"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "help",
                 "instruction": "A model predicts which customers will cancel their contract, with 99% accuracy. The most important feature is \"number of calls to the cancellation hotline\". What do you suspect, and what do you check?",
                 "solution": "A leak: people who are about to cancel call this hotline, so the feature almost contains the answer. Check *when* the value is recorded. Only calls from before the moment of the prediction are allowed. Then leave the feature out, train again, and see how much of the 99% is left."},
                {"id": "r-p2", "iconName": "calculator",
                 "instruction": "Model A has 88% and model B has 90% accuracy on the same 200 test examples. Is B better? (Compute the standard error for 90%.)",
                 "solution": "$\\sqrt{0.9 \\times 0.1 / 200} \\approx 0.021$, so about 2 percentage points. The difference is no larger than one standard error, so it may well be chance. A larger test set would help, or a closer look at the examples on which the two models disagree."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "Meena opens a second stall in another city. The model was trained and tested with data from the first stall, with a clean split. May she trust the test score?",
                 "solution": "Not for the new stall. The test says how well the model does on new days *at the first stall*. Weather, customers and habits are different in the other city: a distribution shift. She should collect some weeks of data there, test the old model on them, and then adjust or retrain it."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "450 examples, split 60/20/20. How many are in the training set?",
                     "answer": "270", "tolerance": 0.001, "hint": "$0.6 \\times 450$."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "There are 40 customers with 5 rows each. You split by customer and put 25% of the customers into the test set. How many test rows are there?",
                     "answer": "50", "tolerance": 0.001, "hint": "First count the test customers."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "The accuracy is 90%, measured on 900 test examples. How large is the standard error, in percentage points?",
                     "answer": "1", "tolerance": 0.01, "hint": "$\\sqrt{0.09/900} = 0.01$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "In the training data, the smallest value is 10 and the largest is 30. Which value does min–max scaling give for a test value of 50?",
                     "answer": "2", "tolerance": 0.001, "hint": "$\\frac{50 - 10}{30 - 10}$. Values above 1 are allowed."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "5% of 1,000 examples are positive. A stratified test set has 200 examples. How many of them are positive?",
                     "answer": "10", "tolerance": 0.001, "hint": "The share stays 5%."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `count_overlap(train, test)`: how many rows of `test` also occur in `train`? Each row is a tuple. Count every test row, even if it appears twice in `test`.",
                     "initialCode": "def count_overlap(train, test):\n    # TODO\n    pass\n\nprint(count_overlap([(1, 2), (3, 4), (5, 6)], [(3, 4), (7, 8), (3, 4)]))",
                     "solution": "def count_overlap(train, test):\n    seen = set(train)\n    return sum(row in seen for row in test)\n\nprint(count_overlap([(1, 2), (3, 4), (5, 6)], [(3, 4), (7, 8), (3, 4)]))",
                     "expected": "2",
                     "tests": "assert count_overlap([(1, 2), (3, 4), (5, 6)], [(3, 4), (7, 8), (3, 4)]) == 2, 'count every test row'\nassert count_overlap([(1, 2)], [(2, 1)]) == 0\nassert count_overlap([(1,), (1,)], [(1,)]) == 1, 'repeated rows in train count only once'\nassert count_overlap([], [(1,)]) == 0",
                     "hints": ["A `set` makes the lookup fast."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `scale_like_train(train, values)`: min–max scaling with the minimum and maximum of `train`. Return the scaled `values`, rounded to 2 decimals.",
                     "initialCode": "def scale_like_train(train, values):\n    # TODO\n    pass\n\nprint(scale_like_train([10, 20, 30], [10, 25, 100]))",
                     "solution": "def scale_like_train(train, values):\n    low, high = min(train), max(train)\n    return [round((v - low) / (high - low), 2) for v in values]\n\nprint(scale_like_train([10, 20, 30], [10, 25, 100]))",
                     "expected": "[0.0, 0.75, 4.5]",
                     "tests": "assert scale_like_train([10, 20, 30], [10, 25, 100]) == [0.0, 0.75, 4.5], 'use min and max of train, not of values'\nassert scale_like_train([0, 4], [-2]) == [-0.5], 'values below the training range become negative: do not cut them off'\nassert scale_like_train([5, 1, 3], [1, 3, 5]) == [0, 0.5, 1]",
                     "hints": ["`(v - low) / (high - low)`"]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "You fill in missing temperatures with the mean. From which rows do you compute this mean?",
                     "options": ["From all rows", "From the test rows", "From the training rows", "Separately for each part"], "correctAnswer": 2,
                     "explanation": "The mean is learned from data, so it belongs to training. The same value is then used in all parts."},
                    {"id": "pcon-2", "question": "You shuffle the targets at random and repeat your whole pipeline. The accuracy for two equally frequent classes is 71%. What does this mean?",
                     "options": ["The pipeline leaks", "The model is excellent", "The classes aren't balanced", "Nothing, it's normal"], "correctAnswer": 0,
                     "explanation": "There's nothing left to learn, so an honest score is about 50%."},
                    {"id": "pcon-3", "question": "Which split suits a model that predicts tomorrow's sales?",
                     "options": ["Random days", "Every second day", "The oldest days for the test", "The newest days for the test"], "correctAnswer": 3,
                     "explanation": "In real use, you always train on the past and predict the future."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? Select all.",
             "options": ["Hyperparameters are chosen with the validation set", "The test set should be used after every small change", "The mean for scaling is computed from the training rows only", "Shuffling is the right split for a forecast over time", "Rows from the same person should be on the same side of the split"],
             "correctAnswer": [0, 2, 4],
             "explanation": "The test set is used once, and data over time is split by date."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "2,500 examples are split 80/10/10. How many test examples are there?",
             "correctAnswer": "250", "tolerance": 0.001,
             "explanation": "$0.1 \\times 2500 = 250$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "The validation score of the best of 100 models is an unbiased estimate of its performance on new data.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: the winner was chosen because of this score, so luck is included. Usually it's too optimistic."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "A model has 80% accuracy on 400 test examples. How large is the standard error, in percentage points?",
             "correctAnswer": "2", "tolerance": 0.01,
             "explanation": "$\\sqrt{0.8 \\times 0.2/400} = \\sqrt{0.0004} = 0.02$, so 2 points."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "Why is it a problem to choose the best features before splitting?",
             "options": ["It takes too long", "The model then has too few features", "Features may only be chosen by hand", "The choice also uses the test rows, so features that fit them by accident are preferred"], "correctAnswer": 3,
             "explanation": "The test rows have influenced the model, so they aren't new any more."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "A feature has the training values 4, 6 and 8, and the test value 30. Which mean do you subtract from the test value when scaling?",
             "correctAnswer": "6", "tolerance": 0.001,
             "explanation": "The mean of the training values. The mean of all four (12) would be a leak."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "What's wrong with this preparation?",
             "code": "scaler = StandardScaler()\nX_train = scaler.fit_transform(X_train)\nX_test = scaler.fit_transform(X_test)",
             "options": ["`StandardScaler` can't be used for test data", "The scaler is fitted again on the test data; use `scaler.transform(X_test)` with the values learned from training", "The test data must be scaled first", "`fit_transform` changes the targets"], "correctAnswer": 1,
             "explanation": "With a second `fit`, the same original value gets different scaled values in training and test. `fit` belongs to training only."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "A model has 98% accuracy in the test and 71% in real use. What do you check first?",
             "options": ["Whether the model has too few parameters", "Whether the learning rate was too small", "Whether information leaked, or whether the real data differs from the test data", "Whether the computer has enough memory"], "correctAnswer": 2,
             "explanation": "A big gap between test and real use almost always means leakage or a distribution shift."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps of an honest evaluation.",
             "items": ["Choose the best model with the validation set", "Split the data", "Measure the chosen model once on the test set", "Learn the scaling and train the models on the training set"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Split, train, choose, measure."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"What is data leakage? Give examples and say how you prevent it.\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Definition: information that isn't available in real use influences training or model choice, so the score is too optimistic",
                               "Examples: a feature that contains the answer, scaling or feature selection with all rows, the same person or duplicates on both sides, training on the future",
                               "Prevention: split first (by time or group if needed), learn all preparation from the training rows, touch the test set once, and distrust results that are too good"],
             "explanation": "Definition, examples, and prevention."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Find the leak.** A colleague hands you a pipeline that can \"predict\" pure random noise. Run it first and look at the $R^2$: 1 would be perfect, and 0 is as good as always guessing the average. On noise, an average clearly above 0 isn't possible, unless something leaks.\n\n1. `split_indices`: a clean random split into three parts.\n2. `fit_predict`: find **every** place where the test rows influence the model, and repair it. The steps themselves (scale, choose features, fit) should stay. Some leaks change the result a lot, and others hardly at all. Repair them all: with another model, the harmless ones may hurt.\n3. `group_split` and `time_split`: two splits for data that isn't i.i.d.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "A clean split", "description": "Three parts without overlap.", "tests": M1_TESTS},
                {"id": "m2", "title": "Repair the pipeline", "description": "The test rows must have no influence.", "tests": M2_TESTS},
                {"id": "m3", "title": "Groups and time", "description": "Whole customers, and the newest rows.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], _q["id"]

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
