"""
Generates B1.5 "Regression Metrics" (topics as in ISLP Ch. 3 and Geron Ch. 2, written in our own words).

Run from the repo root:
    python3 scripts/content/ml-foundations/b1_5_regression_metrics.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os
import statistics

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "ml-foundations", "chapters", "05-regression-metrics.json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


mae = lambda e: sum(abs(v) for v in e) / len(e)
mse = lambda e: sum(v * v for v in e) / len(e)
rmse = lambda e: math.sqrt(mse(e))

# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
A, B = [4, -4, 4, -4, 4], [0, 0, 0, 0, 15]
assert mae(A) == 4 and mse(A) == 16 and rmse(A) == 4
assert mae(B) == 3 and mse(B) == 45 and round(rmse(B), 1) == 6.7
Y, P = [2, 4, 6, 8], [3, 4, 6, 7]
E1 = [p - y for y, p in zip(Y, P)]
assert mae(E1) == 0.5 and mse(E1) == 0.5 and sum(v * v for v in E1) == 2 and sum((y - 5) ** 2 for y in Y) == 20 and 1 - 2 / 20 == 0.9
C = [10, 11, 12, 13, 54]
assert statistics.mean(C) == 20 and statistics.median(C) == 12
assert round(1 - 25 / 400, 2) == 0.94 and round(1 - 25 / 36, 2) == 0.31
assert mse([2, -2, 4, -4]) == 10 and mae([5, -1, -3]) == 3 and rmse([3, -3, 3, -3]) == 3 and 1 - 12 / 60 == 0.8 and 1 - 25 / 100 == 0.75
assert mae([3, -4, 0, 5]) == 3 and rmse([1, -7]) == 5 and 1 - 24 / 60 == 0.6
assert mse([-3, -3, -3]) == 9 and (150 - 100) / 100 == 0.5 and round((100 - 150) / 150, 2) == -0.33

TRACE_CODE = """y = [2, 4, 6, 8]
p = [3, 4, 6, 7]
squared = [(b - a)**2 for a, b in zip(y, p)]
mse = sum(squared) / len(y)
mean = sum(y) / len(y)
total = sum((a - mean)**2 for a in y)
r2 = 1 - sum(squared) / total"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {k: (list(v) if isinstance(v, list) else v) for k, v in ns.items() if k != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[3]["vars"]["mse"] == 0.5 and TRACE[6]["vars"]["r2"] == 0.9
for step, note in zip(TRACE, [
        "The true values.",
        "The predictions.",
        "The squared errors: only the first and the last day are off by 1.",
        "The mean squared error.",
        "The baseline would always predict 5.",
        "The squared errors of this baseline: 9 + 1 + 1 + 9 = 20.",
        "Our errors are 2 instead of 20, so 90% of the baseline's squared error is gone."]):
    step["note"] = note

CODE_TWO = """true = [40, 42, 38, 45, 50]
models = {
    'steady':  [44, 38, 42, 41, 54],       # always 4 off
    'mostly':  [40, 42, 38, 45, 35],       # perfect, except for one day
    'average': [43, 43, 43, 43, 43],       # the baseline
}

mean = sum(true) / len(true)
total = sum((y - mean) ** 2 for y in true)
print('model      MAE    MSE   RMSE      R2')
for name, pred in models.items():
    errors = [p - y for y, p in zip(true, pred)]
    mae = sum(abs(e) for e in errors) / len(errors)
    mse = sum(e * e for e in errors) / len(errors)
    r2 = 1 - sum(e * e for e in errors) / total
    print(f'{name:<8} {mae:>5.2f}  {mse:>5.1f}  {mse ** 0.5:>5.2f}  {r2:>6.2f}')"""

CODE_OUT = """x = [1, 2, 3, 4, 5, 6]
clean = [2, 4, 6, 8, 10, 12]
typo = [2, 4, 6, 8, 10, 120]               # someone typed a zero too many

def best_slope(y, loss):
    # model: prediction = w * x. Try 30,001 slopes from 0 to 30.
    candidates = [i / 1000 for i in range(30001)]
    return min(candidates, key=lambda w: sum(loss(w * a - b) for a, b in zip(x, y)))

print('data     trained with squared error   with absolute error')
for name, y in [('clean', clean), ('typo', typo)]:
    s = best_slope(y, lambda e: e * e)
    a = best_slope(y, abs)
    print(f'{name:<5}    {s:>27.2f}   {a:>19.2f}')"""

OUT_TWO, OUT_OUT = run(CODE_TWO), run(CODE_OUT)
print(OUT_TWO, OUT_OUT, sep="\n")
_t = {r.split()[0]: [float(v) for v in r.split()[1:]] for r in OUT_TWO.split("\n")[1:]}
assert _t["steady"][0] == 4 and _t["mostly"][0] == 3 and _t["steady"][2] < _t["mostly"][2] and _t["average"][3] == 0 and _t["mostly"][3] < 0
_o = [r.split() for r in OUT_OUT.split("\n")[1:]]
assert _o[0][1:] == ["2.00", "2.00"] and float(_o[1][1]) > 8 and _o[1][2] == "2.00"

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np

# In all functions: y = true values, p = predictions (lists or arrays of the same length)


def mae(y, p):
    # TODO: mean absolute error
    pass


def mse(y, p):
    # TODO: mean squared error
    pass


def rmse(y, p):
    # TODO: root mean squared error, in the same unit as y
    pass


def r2(y, p):
    # TODO: 1 - (sum of squared errors) / (sum of squared distances of y from its mean)
    pass


def mean_error(y, p):
    # TODO: the mean of p - y. Positive: the model predicts too much on average.
    pass


def best_constant(y, metric):
    # TODO: if you must always predict the same number, which one is best?
    # metric is "mse" or "mae". Return the number as a float.
    pass


def rank(y, models, metric):
    # TODO: models maps names to predictions; metric is "mae", "rmse" or "r2".
    # Return the names in a list, the BEST model first.
    pass


y = np.array([40, 42, 38, 45, 50])
models = {
    "steady": [44, 38, 42, 41, 54],
    "mostly": [40, 42, 38, 45, 35],
    "average": [43, 43, 43, 43, 43],
}
for name, p in models.items():
    print(f"{name:<8}", "MAE", mae(y, p), " RMSE", rmse(y, p), " R2", r2(y, p), " mean error", mean_error(y, p))
for metric in ["mae", "rmse", "r2"]:
    print(metric, "->", rank(y, models, metric))
sales = [10, 11, 12, 13, 54]
print("best constant for MSE:", best_constant(sales, "mse"), " for MAE:", best_constant(sales, "mae"))
'''
M1_TESTS = """_y, _p = [2, 4, 6, 8], [3, 4, 6, 3]
assert mae(_y, _p) is not None, 'mae returns nothing yet'
assert abs(mae(_y, _p) - 1.5) < 1e-12, 'take the absolute value of each error BEFORE averaging'
assert mse(_y, _p) is not None, 'mse returns nothing yet'
assert abs(mse(_y, _p) - 6.5) < 1e-12
assert rmse(_y, _p) is not None, 'rmse returns nothing yet'
assert abs(rmse(_y, _p) - 6.5 ** 0.5) < 1e-12, 'first the mean, then the root'
assert mae([1], [1]) == 0 and rmse([1, 2], [1, 2]) == 0"""
M2_TESTS = """import numpy as np
_y = np.array([2.0, 4.0, 6.0, 8.0])
_r = r2(_y, [3, 4, 6, 7])
assert _r is not None, 'r2 returns nothing yet'
assert abs(_r - 0.9) < 1e-12
assert abs(r2(_y, [5, 5, 5, 5])) < 1e-12, 'predicting the mean must give 0'
assert abs(r2(_y, _y) - 1) < 1e-12
assert abs(r2(_y, [8, 6, 4, 2]) + 3) < 1e-12, 'R2 can be negative: do not cut it off, and do not use the squared correlation'
_m = mean_error(_y, [3, 4, 6, 3])
assert _m is not None, 'mean_error returns nothing yet'
assert abs(_m + 1) < 1e-12, 'prediction minus truth, with its sign'"""
M3_TESTS = """import numpy as np
_c = best_constant([1, 2, 9], 'mse')
assert _c is not None, 'best_constant returns nothing yet'
assert abs(_c - 4) < 1e-12 and abs(best_constant([1, 2, 9], 'mae') - 2) < 1e-12, 'which number minimises the sum of squares, and which one the sum of distances?'
_d = [5, 1, 30, 2, 2]
for _name, _f in [('mse', lambda c: sum((v - c) ** 2 for v in _d)), ('mae', lambda c: sum(abs(v - c) for v in _d))]:
    _b = best_constant(_d, _name)
    assert all(_f(_b) <= _f(c) + 1e-9 for c in np.linspace(0, 31, 311)), 'another constant is better for ' + _name
_y = [40, 42, 38, 45, 50]
_models = {'average': [43] * 5, 'steady': [44, 38, 42, 41, 54], 'mostly': [40, 42, 38, 45, 35]}
_k = rank(_y, _models, 'mae')
assert _k is not None, 'rank returns nothing yet'
assert list(_k) == ['mostly', 'average', 'steady']
assert list(rank(_y, _models, 'rmse')) == ['steady', 'average', 'mostly'] or abs(rmse(_y, _models['steady']) - 4) < 1e-9 and list(rank(_y, _models, 'rmse')) == sorted(_models, key=lambda k: rmse(_y, _models[k]))
assert list(rank(_y, _models, 'r2')) == list(rank(_y, _models, 'rmse')), 'for R2, larger is better'"""
_ns = {}
_sol = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "05-regression-metrics.apply.py"), encoding="utf-8").read()
exec(_sol, _ns)
_o1 = [_ns["rank"]([40, 42, 38, 45, 50], {"average": [43] * 5, "steady": [44, 38, 42, 41, 54], "mostly": [40, 42, 38, 45, 35]}, m) for m in ("mae", "rmse", "r2")]
print("ranks", _o1)
_line = [ln for ln in M3_TESTS.split("\n") if "'rmse')) == ['steady'" in ln][0]
M3_TESTS = M3_TESTS.replace(_line, f"assert list(rank(_y, _models, 'rmse')) == {_o1[1]}, 'for RMSE, smaller is better'")
M3_TESTS = M3_TESTS.replace("== ['mostly', 'average', 'steady']", f"== {_o1[0]}, 'for MAE, smaller is better'")
assert _o1[1] == _o1[2] != _o1[0]
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "mf-regression-metrics",
    "slug": "05-regression-metrics",
    "title": "Regression Metrics",
    "glossary": [
        {"term": "residual", "definition": "The difference between the true value and the prediction for one example. We also simply say \"error\"."},
        {"term": "MAE", "definition": "Mean absolute error: the average size of the errors, without their signs."},
        {"term": "MSE", "definition": "Mean squared error: the average of the squared errors. Large errors count much more."},
        {"term": "RMSE", "definition": "The root of the MSE. It has the same unit as the target."},
        {"term": "R²", "definition": "The share of the baseline's squared error that the model removes. 1 is perfect, 0 is as good as always predicting the mean, and negative is worse than that."},
        {"term": "outlier", "definition": "A value that lies far away from the others, because of a mistake or a rare event."},
        {"term": "Huber loss", "definition": "A mixture: squared for small errors, and absolute for large ones."},
        {"term": "MAPE", "definition": "Mean absolute percentage error: the average error relative to the true value."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Which Forecast Is Better?",
                 "content": "Meena tests two apps that predict how many cups she'll sell. She compares them for five days.\n\n**App A** is off by 4 cups every day. Never perfect, never terrible.\n\n**App B** is exactly right on four days. On the fifth, it's off by 15.\n\n\"B is better,\" says her niece. \"Its average error is only 3 cups!\" Meena shakes her head. \"On that fifth day, I'd have had to pour away 15 cups of chai, or send 15 people home. I can live with 4 cups every day.\"\n\nBoth are right. They only measure differently. In this chapter you'll learn four ways to turn a list of errors into a single number, and how to choose the one that fits what you care about."},
                {"id": "u-res", "type": "callout",
                 "data": {"variant": "definition", "label": "It all starts with the errors",
                          "body": "For each example, compare the prediction $\\hat y_i$ with the true value $y_i$. The difference is the error, or **[[residual]]**.\n\nWhy not simply average the errors? Because $+10$ and $-10$ would cancel, and a terrible model would look perfect. So we first remove the sign. There are two natural ways: take the **absolute value**, or take the **square**. Everything else follows from this choice."}},
                {"id": "u-three", "type": "callout",
                 "data": {"variant": "definition", "label": "MAE, MSE and RMSE",
                          "body": "**[[MAE]]**, the mean absolute error:\n\n$$\\text{MAE} = \\frac1N\\sum_i \\lvert y_i - \\hat y_i\\rvert$$\n\n**[[MSE]]**, the mean squared error:\n\n$$\\text{MSE} = \\frac1N\\sum_i (y_i - \\hat y_i)^2$$\n\n**[[RMSE]]**, its root:\n\n$$\\text{RMSE} = \\sqrt{\\text{MSE}}$$\n\nIf the target is in cups, then MAE and RMSE are in cups as well. The MSE is in \"square cups\", which nobody can picture. That's why people report the RMSE and train with the MSE. Both have their minimum at the same place."}},
                {"id": "u-we", "type": "worked-example", "title": "The two apps in numbers",
                 "data": [
                     {"label": "App A: errors 4, −4, 4, −4, 4", "content": "MAE $= 4$. MSE $= 16$. RMSE $= 4$."},
                     {"label": "App B: errors 0, 0, 0, 0, 15", "content": "MAE $= \\frac{15}{5} = 3$. MSE $= \\frac{225}{5} = 45$. RMSE $\\approx 6.7$."},
                     {"label": "The verdict", "content": "According to the MAE, B is better (3 against 4). According to the RMSE, A is better (4 against 6.7)."}],
                 "meta": {"insight": "Squaring punishes one large error more than many small ones. Neither metric is \"the right one\"; they answer different questions."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "For a model, MAE = 3 and RMSE = 9. What does the large difference between them tell you?",
                 "data": {"options": ["There's a calculation mistake", "A few errors are very large", "All errors are about the same size", "The model predicts too much on average"],
                          "answer": "A few errors are very large.",
                          "explanation": "If all errors have the same size, MAE and RMSE are equal, as for app A. The RMSE is never smaller than the MAE, and the further it lies above it, the more unequal the errors are."}},
                {"id": "u-viz-loss", "type": "visualizer", "title": "What does an error cost?",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -5, "max": 5, "label": "error"},
                     "y": {"min": 0, "max": 12, "label": "cost"},
                     "params": [{"name": "e", "min": -5, "max": 5, "step": 0.1, "value": 1, "label": "your error"},
                                {"name": "d", "min": 0.2, "max": 5, "step": 0.1, "value": 1.5, "label": "Huber: change at"}],
                     "functions": [{"expr": "x^2", "label": "squared", "color": PURPLE},
                                   {"expr": "abs(x)", "label": "absolute", "color": BLUE},
                                   {"expr": "min(abs(x), d)*(2*abs(x) - min(abs(x), d))", "label": "Huber (×2)", "color": GREY, "dashed": True}],
                     "points": [{"x": "e", "y": "e^2", "color": PURPLE}, {"x": "e", "y": "abs(e)", "color": BLUE}],
                     "instructions": "Raise the error from 1 to 2 and then to 3: the absolute cost goes 1, 2, 3 and the squared one 1, 4, 9. Below 1, the square is even the smaller of the two: tiny errors hardly count. The dashed curve is a compromise, squared near 0 and straight further out."}}},
                {"id": "u-r2", "type": "callout",
                 "data": {"variant": "definition", "label": "R²: compared with the baseline",
                          "body": "Is an RMSE of 5 cups good? For a stall that sells 40 cups, perhaps. For one that sells 5,000, it's sensational. **[[R²]]** has no unit and compares the model with the simplest baseline, always predicting the mean $\\bar y$:\n\n$$R^2 = 1 - \\frac{\\sum_i (y_i - \\hat y_i)^2}{\\sum_i (y_i - \\bar y)^2}.$$\n\n- $R^2 = 1$: perfect.\n- $R^2 = 0$: no better than the mean.\n- $R^2 < 0$: **worse** than the mean.\n\nThe usual way to say it: \"the model explains 90% of the variance\"."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: compute R²",
                 "data": {"steps": [
                     {"content": "True values: 2, 4, 6, 8, with the mean 5. Predictions: 3, 4, 6, 7."},
                     {"blank": True, "prompt": "The sum of the model's squared errors is $\\;?$", "format": "numeric", "answer": "2"},
                     {"blank": True, "prompt": "The sum of the baseline's squared errors, $9 + 1 + 1 + 9$, is $\\;?$", "format": "numeric", "answer": "20"},
                     {"blank": True, "prompt": "$R^2 = \\;?$", "format": "numeric", "answer": "0.9", "tolerance": 0.001}],
                     "explanation": "$1 - \\frac{2}{20} = 0.9$: the model removes 90% of the baseline's squared error."}},
                {"id": "u-center", "type": "callout",
                 "data": {"variant": "theorem", "label": "What each metric aims for",
                          "body": "Suppose you must predict **one** number for all cases. Which one is best?\n\n- For the **MSE**: the **mean**.\n- For the **MAE**: the **median**.\n\nExample: 10, 11, 12, 13, 54. The mean is 20, and the median is 12. One extreme value pulls the mean far away, while the median doesn't move.\n\nThe same is true for models. A model trained with squared errors aims for the mean of all similar cases, and one trained with absolute errors for their median.",
                          "proof": "MSE: the derivative of $\\sum_i (y_i - c)^2$ is $-2\\sum_i (y_i - c)$, which is 0 for $c = \\bar y$. MAE: if you move $c$ a little to the right, the distance grows by the same amount for every point on the left and shrinks for every point on the right. The sum stops changing when equally many points lie on both sides, and that's the median."}},
                {"id": "u-viz-const", "type": "visualizer", "title": "One outlier, two reactions",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 5, "max": 30, "label": "your constant prediction c"},
                     "y": {"min": 0, "max": 25, "label": "error"},
                     "params": [{"name": "o", "min": 14, "max": 60, "step": 1, "value": 40, "label": "fifth value"}],
                     "functions": [{"expr": "sqrt(((x-10)^2 + (x-11)^2 + (x-12)^2 + (x-13)^2 + (x-o)^2)/5)", "label": "RMSE", "color": PURPLE},
                                   {"expr": "(abs(x-10) + abs(x-11) + abs(x-12) + abs(x-13) + abs(x-o))/5", "label": "MAE", "color": BLUE}],
                     "points": [{"x": "(46 + o)/5", "y": "sqrt(((46+o)/5-10)^2/5 + ((46+o)/5-11)^2/5 + ((46+o)/5-12)^2/5 + ((46+o)/5-13)^2/5 + ((46+o)/5-o)^2/5)", "label": "mean", "color": PURPLE},
                                {"x": "12", "y": "(2 + 1 + 0 + 1 + abs(12 - o))/5", "label": "median", "color": BLUE}],
                     "instructions": "Four values are fixed: 10, 11, 12 and 13. The fifth starts at 40. Move it back to 14, and both metrics nearly agree. Then move it far away. The best constant for the RMSE follows it, up to 21, where none of the ordinary values are. The best constant for the MAE stays at 12."}}},
                {"id": "u-viz-line", "type": "visualizer", "title": "Pull a point and watch the line",
                 "data": {"lens": "scatter-fit", "visualizerData": {
                     "points": [[1, 1.2], [2, 1.8], [3, 3.1], [4, 3.9], [5, 5.2], [6, 5.8]], "fit": "linear", "showResiduals": True, "draggablePoints": True,
                     "instructions": "The line is fitted with squared errors. Drag the last point far down. The whole line turns towards it and gets worse for all the other points. Points at the edge have the strongest pull."}}},
                {"id": "u-table", "type": "comparison", "title": "The four metrics side by side",
                 "data": {"headers": ["Metric", "Unit", "Outliers", "Good for"],
                          "items": [["MAE", "same as the target", "robust", "easy to explain: \"typically 3 cups off\""],
                                    ["MSE", "squared", "very sensitive", "training, because it's smooth everywhere"],
                                    ["RMSE", "same as the target", "sensitive", "when large errors are especially bad"],
                                    ["$R^2$", "none", "sensitive", "comparing with the baseline"]]}},
                {"id": "u-choose", "type": "callout",
                 "data": {"variant": "key-idea", "label": "How to choose",
                          "body": "Ask what an error costs **in real life**.\n\n- Is one error of 20 as bad as ten errors of 2? Then use the MAE.\n- Is one error of 20 much worse? Then use the RMSE.\n- Are the extreme values measuring mistakes? Correct them, or use the MAE.\n- Are the extreme values real and important, such as floods or festivals? Then the RMSE makes sure they aren't ignored.\n\nChoose the metric **before** you compare the models. Otherwise, you'll be tempted to take the one that makes your favourite win."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "The errors are 2, −2, 4 and −4. What is the MSE?",
                          "format": "numeric", "answer": "10", "tolerance": 0.001,
                          "explanation": "$\\frac{4 + 4 + 16 + 16}{4} = 10$."}},
                {"id": "u-counter", "type": "counterexample", "title": "Equally good, and yet R² says otherwise",
                 "meta": {"misconception": "A model with $R^2 = 0.94$ predicts more precisely than one with $R^2 = 0.31$.",
                          "correction": "Two stalls, both with an RMSE of 5 cups. At the first, sales scatter with a standard deviation of 20 cups: $R^2 = 1 - \\frac{25}{400} \\approx 0.94$. At the second, sales are nearly the same every day, with a standard deviation of 6: $R^2 = 1 - \\frac{25}{36} \\approx 0.31$. The errors are equally large. $R^2$ also depends on how much there was to explain. So compare $R^2$ values only on the *same* data."}},
                {"id": "u-pitfall-train", "type": "pitfall",
                 "meta": {"misconception": "I added a feature and $R^2$ went up, so the feature is useful.",
                          "correction": "On the *training* data, $R^2$ of a least-squares model never goes down when you add a feature, not even with pure random numbers. The model can always ignore the feature, or use it to fit some accidents. Measure on validation data. There, a useless feature usually lowers the value a little."}},
                {"id": "u-pitfall-one", "type": "pitfall",
                 "meta": {"misconception": "One good number is enough to judge a model.",
                          "correction": "A metric hides *where* the errors are. Look at the mean error with its sign: if it's far from 0, the model is systematically too high or too low. Then plot the errors against the prediction, the weekday or the temperature. A pattern in this picture means that there's still something to learn. A good average can also hide that the model is useless for one group of cases."}},
                {"id": "u-mape", "type": "callout",
                 "data": {"variant": "note", "label": "What about percentages?",
                          "body": "\"On average 8% off\" is easy to understand. The **[[MAPE]]** averages $\\left\\lvert\\frac{y_i - \\hat y_i}{y_i}\\right\\rvert$. It has two traps:\n\n- If a true value is 0, it can't be computed. If it's close to 0, it explodes.\n- It's lopsided. A prediction of 150 when 100 is right counts as 50%. A prediction of 100 when 150 is right counts only as 33%. A model that's trained with it learns to predict too little.\n\nFor values of very different sizes (house prices, for example), an alternative is to compare the *logarithms*."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "When too much and too little cost differently",
                 "content": "**Huber loss.** The [[Huber loss]] is squared for errors up to a limit $\\delta$, and grows like a straight line beyond it. It combines the best of both: smooth at 0, and not thrown off by a single [[outlier]].\n\n**Lopsided costs.** Too much chai costs Meena 5 rupees per cup, and a customer sent away costs 20. Then neither the mean nor the median is the right goal: she should prepare rather too much. The **quantile loss** describes this. For the level $q$ and the error $u = y - \\hat y$:\n\n$$\\ell_q(u) = \\max\\big(q\\,u,\\; (q - 1)\\,u\\big).$$\n\nIts best constant is the $q$-quantile of the data. For $q = 0.5$, that's the median. With the costs 20 and 5, the right level is $q = \\frac{20}{20 + 5} = 0.8$: prepare so much that it's enough on 80% of the days. This is known as the *newsvendor problem*.\n\n**R² and correlation.** For a least-squares line with an intercept, on its own training data, $R^2$ is the square of the correlation between prediction and truth. In general, that's not true. A model that always predicts exactly twice the correct value has the correlation 1, and a terrible $R^2$.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**Loss and metric can differ.** The *loss* is what the optimizer minimises, so it must have useful gradients. The *metric* is what you report and use for decisions. You can train with the squared error and choose the model by its MAE.\n\n**The link to B1.4.** Squared error means normal noise, and absolute error means noise with heavier tails. The choice of metric is an assumption about the world.\n\n**Forecasting.** Compare with a clever baseline, not only with the mean. For daily sales, \"the same as a week ago\" is often surprisingly hard to beat.\n\n**Regression for safety.** If a model estimates the braking distance of a car, too short is dangerous and too long is only annoying. A symmetric metric doesn't know that.\n\n**Reports.** Give the metric, its unit, the number of test examples and the baseline. \"RMSE 5.2 cups on 200 test days; the average gives 11.8\" says more than \"$R^2 = 0.81$\"."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "MAE: average size of the errors. Robust, and easy to explain.",
                     "MSE: average squared error. Large errors count much more. Good for training.",
                     "RMSE: the root of the MSE, in the unit of the target. Never smaller than the MAE.",
                     "R² compares with always predicting the mean: 1 is perfect, 0 is no better, and negative is worse.",
                     "The best constant is the mean for the MSE and the median for the MAE.",
                     "Choose the metric by the real cost of errors, before comparing models.",
                     "Also look at the mean error and at plots of the errors."],
                     "formulas": ["\\text{MAE} = \\frac1N\\sum_i \\lvert y_i - \\hat y_i\\rvert",
                                  "\\text{MSE} = \\frac1N\\sum_i (y_i - \\hat y_i)^2",
                                  "\\text{RMSE} = \\sqrt{\\text{MSE}}",
                                  "R^2 = 1 - \\frac{\\sum_i (y_i - \\hat y_i)^2}{\\sum_i (y_i - \\bar y)^2}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "From errors to R²",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 3, "variable": "mse", "answer": "0.5"},
                                      {"atStep": 6, "variable": "r2", "answer": "0.9"}]}},
                {"id": "r-code-two", "type": "runnable-code", "title": "Three forecasts, four metrics",
                 "data": {"code": CODE_TWO, "editable": True, "packages": [], "expectedOutput": OUT_TWO}},
                {"id": "r-code-out", "type": "runnable-code", "title": "One typing mistake in the data",
                 "data": {"code": CODE_OUT, "editable": True, "packages": [], "expectedOutput": OUT_OUT}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["A model has the errors $+10$ and $-10$.",
                                    "The mean error is $\\frac{10 - 10}{2} = 0$.",
                                    "So the model makes no errors on average, and its MAE is 0.",
                                    "We can use it."],
                          "errorLine": 2,
                          "explanation": "The *mean error* is 0, but the *mean absolute error* is 10. Errors with opposite signs cancel only if you keep the signs. A mean error of 0 just says that the model isn't systematically too high or too low."}},
                {"id": "r-matching", "type": "matching", "title": "Match the wish to the metric",
                 "data": {"left": ["\"How many cups are we typically off?\"", "\"One huge miss is a disaster.\"", "\"Are we better than just using the average?\"", "\"Do we usually predict too much?\"", "\"We need something smooth for the optimizer.\""],
                          "right": ["MAE", "RMSE", "$R^2$", "Mean error, with its sign", "MSE"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "First the question, then the metric."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "When are MAE and RMSE equal?", "back": "When all errors have the same size."},
                     {"front": "$R^2 = 0$", "back": "As good as always predicting the mean."},
                     {"front": "Can $R^2$ be negative?", "back": "Yes: worse than predicting the mean."},
                     {"front": "Best constant for the MSE", "back": "The mean."},
                     {"front": "Best constant for the MAE", "back": "The median."},
                     {"front": "Which metric reacts less to outliers?", "back": "The MAE."},
                     {"front": "Why report the RMSE instead of the MSE?", "back": "It has the same unit as the target."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain to Meena's niece why app B has the smaller average error, and why Meena can still prefer app A.",
                          "minChars": 80,
                          "modelAnswer": "App B is perfect on four days, so its single large error of 15 is spread over five days, which gives an average of 3. App A is off by 4 every day. If ten wasted cups are ten times as bad as one, then B is better. But if one very bad day hurts more than five slightly bad ones, large errors should count more, and that's what the squared error does. Then A wins.",
                          "rubric": ["The average hides that all of B's error falls on one day", "Squaring makes large errors count more", "The right choice depends on what errors cost"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "help",
                 "instruction": "A model estimates delivery times. The RMSE is 25 minutes, the MAE is 6 minutes, and the mean error (prediction minus truth) is −4 minutes. What do you read from this, and what do you look at next?",
                 "solution": "RMSE far above MAE: most estimates are good, but a few are extremely wrong. The mean error is negative, so on average the model promises a delivery that's too early. Next, look at the orders with the largest errors. They may share something, such as one restaurant, heavy rain or a wrong address. Customers mind lateness more than earliness, so a metric with lopsided costs would also be worth considering."},
                {"id": "r-p2", "iconName": "calculator",
                 "instruction": "The true values are 10, 20 and 30, and a model predicts 13, 23 and 33. Compute the mean error, the MAE, the RMSE and $R^2$. How could you improve the model at once?",
                 "solution": "Every error is $+3$: mean error 3, MAE 3, RMSE 3. $R^2 = 1 - \\frac{27}{200} = 0.865$. The model is always 3 too high, so subtract 3 and it's perfect. The metrics without a sign wouldn't have told you that."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "In a test report you read: \"Our model has $R^2 = 0.99$ for predicting tomorrow's share price from today's.\" Why isn't this impressive?",
                 "solution": "$R^2$ compares with the *mean* over the whole period, which is a very weak baseline for a price that drifts over the years. \"Tomorrow = today\" also reaches about 0.99. The honest question is whether the model beats *this* baseline. Usually it doesn't."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "The errors are 5, −1 and −3. What is the MAE?",
                     "answer": "3", "tolerance": 0.001, "hint": "Add the sizes without the signs, and divide by 3."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "The errors are 3, −3, 3 and −3. What is the RMSE?",
                     "answer": "3", "tolerance": 0.001, "hint": "All errors have the same size."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "The sum of the model's squared errors is 12, and that of the baseline (the mean) is 60. What is $R^2$?",
                     "answer": "0.8", "tolerance": 0.001, "hint": "$1 - \\frac{12}{60}$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "The data is 3, 4 and 50. Which constant prediction has the smallest MAE?",
                     "answer": "4", "tolerance": 0.001, "hint": "It's the median."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "The RMSE is 5, and the target has the standard deviation 10 on the same data. What is $R^2$?",
                     "answer": "0.75", "tolerance": 0.001, "hint": "$1 - \\frac{\\text{MSE}}{\\text{variance}}$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `worst_cases(y, p, k)`: return the positions of the `k` largest absolute errors, the largest one first. With equal errors, the smaller position comes first.",
                     "initialCode": "def worst_cases(y, p, k):\n    # TODO\n    pass\n\nprint(worst_cases([10, 20, 30, 40], [11, 12, 33, 35], 2))",
                     "solution": "def worst_cases(y, p, k):\n    order = sorted(range(len(y)), key=lambda i: -abs(p[i] - y[i]))\n    return order[:k]\n\nprint(worst_cases([10, 20, 30, 40], [11, 12, 33, 35], 2))",
                     "expected": "[1, 3]",
                     "tests": "assert worst_cases([10, 20, 30, 40], [11, 12, 33, 35], 2) == [1, 3], 'errors: 1, 8, 3, 5'\nassert worst_cases([0, 0, 0], [2, -2, 1], 2) == [0, 1], 'ignore the sign. With equal errors, the smaller position first'\nassert worst_cases([1, 2], [1, 2], 0) == []\nassert worst_cases([5, 5], [5, 9], 2) == [1, 0]",
                     "hints": ["`sorted` keeps the original order of equal items."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `day_cost(sold_out, waste, demand, prepared)`: every missing cup costs `sold_out` rupees, and every cup too many costs `waste` rupees. Return the average cost per day for two lists of numbers.",
                     "initialCode": "def day_cost(sold_out, waste, demand, prepared):\n    # TODO\n    pass\n\nprint(day_cost(20, 5, [40, 50], [45, 40]))",
                     "solution": "def day_cost(sold_out, waste, demand, prepared):\n    total = 0\n    for d, p in zip(demand, prepared):\n        total += sold_out * (d - p) if d > p else waste * (p - d)\n    return total / len(demand)\n\nprint(day_cost(20, 5, [40, 50], [45, 40]))",
                     "expected": "112.5",
                     "tests": "assert day_cost(20, 5, [40, 50], [45, 40]) == 112.5\nassert day_cost(20, 5, [40], [45]) == 25, 'five cups too many at 5 rupees'\nassert day_cost(20, 5, [45], [40]) == 100, 'five cups too few at 20 rupees'\nassert day_cost(1, 1, [3, 3, 3], [3, 4, 1]) == 1, 'with equal costs, this is the MAE'",
                     "hints": ["Two cases: `demand > prepared` or not."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "A model has $R^2 = -0.4$ on the test data. What does this mean?",
                     "options": ["A calculation mistake, because squares aren't negative", "A strong negative correlation", "It's worse than always predicting the mean of the test data", "40% of the errors are negative"], "correctAnswer": 2,
                     "explanation": "$R^2$ is 1 minus a ratio. If the model's squared errors are larger than the baseline's, the ratio is above 1."},
                    {"id": "pcon-2", "question": "The data contains a few wrong entries that you can't identify. Which metric is less affected by them?",
                     "options": ["MSE", "MAE", "RMSE", "All equally"], "correctAnswer": 1,
                     "explanation": "In the MAE, an error counts in proportion to its size, and not with its square."},
                    {"id": "pcon-3", "question": "You multiply all targets and predictions by 100 (rupees to paise). Which metric stays the same?",
                     "options": ["$R^2$", "MAE", "RMSE", "MSE"], "correctAnswer": 0,
                     "explanation": "It's a ratio, so the unit cancels. MAE and RMSE grow by a factor of 100, and the MSE by 10,000."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? Select all.",
             "options": ["The RMSE has the same unit as the target", "The MAE punishes large errors more strongly than the RMSE", "$R^2$ can be negative", "The median is the constant with the smallest MSE", "MSE and RMSE put models into the same order"],
             "correctAnswer": [0, 2, 4],
             "explanation": "The RMSE punishes large errors more, and the best constant for the MSE is the mean."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "The errors are 3, −4, 0 and 5. What is the MAE?",
             "correctAnswer": "3", "tolerance": 0.001,
             "explanation": "$\\frac{3 + 4 + 0 + 5}{4} = 3$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "If a model's mean error is 0, all its predictions are correct.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: positive and negative errors can cancel. The MAE or the RMSE would show it."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "The errors are 1 and −7. What is the RMSE?",
             "correctAnswer": "5", "tolerance": 0.001,
             "explanation": "$\\sqrt{\\frac{1 + 49}{2}} = \\sqrt{25} = 5$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "Model 1 has MAE 4 and RMSE 4.2. Model 2 has MAE 3.5 and RMSE 11. What is typical of model 2?",
             "options": ["It's always a bit too high", "It makes the same error every time", "It's worse in every respect", "It's usually more precise, but sometimes extremely wrong"], "correctAnswer": 3,
             "explanation": "A small MAE with a much larger RMSE points to a few very large errors."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "A model's squared errors add up to 24. Those of the mean add up to 60. What is $R^2$?",
             "correctAnswer": "0.6", "tolerance": 0.001,
             "explanation": "$1 - \\frac{24}{60} = 0.6$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "The predictions are nearly perfect, but the computed MSE is huge. What's wrong?",
             "code": "print(y.shape)        # (100,)\nprint(p.shape)        # (100, 1)\nmse = np.mean((y - p) ** 2)",
             "options": ["`np.mean` can't handle squares", "NumPy turns `y - p` into a 100 × 100 matrix of all pairs; flatten first with `p.ravel()`", "The square must come after the mean", "The arrays must be sorted"], "correctAnswer": 1,
             "explanation": "This is broadcasting, and there's no error message. Check the shapes before computing a metric: `assert y.shape == p.shape`."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "A report says \"$R^2 = 0.85$ (training data)\". What do you ask first?",
             "options": ["Whether the value can be rounded up to 0.9", "Which programming language was used", "How large $R^2$ is on data that wasn't used for training", "Whether the MSE is larger than 1"], "correctAnswer": 2,
             "explanation": "On the training data, $R^2$ can be pushed up with any number of useless features."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for a fair comparison of two regression models.",
             "items": ["Compute the metric for both models and a baseline on the same unseen data", "Think about what small and large errors cost", "Look at the largest errors and at the mean error", "Choose the metric that fits these costs"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Costs, metric, comparison, closer look."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"When would you use MAE instead of RMSE, and what does R² tell you?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["The RMSE squares the errors, so large ones dominate; the MAE counts them in proportion and is more robust against outliers",
                               "The choice depends on the real cost of errors and on whether extreme values are mistakes or important events",
                               "$R^2$ compares with always predicting the mean: 1 is perfect, 0 no better, negative worse; it has no unit and depends on the spread of the target"],
             "explanation": "Difference, choice, and R²."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Your own toolbox of metrics.** Build all four metrics, and then use them to judge three forecasts.\n\n1. `mae`, `mse` and `rmse`.\n2. `r2` and `mean_error`: compare with the baseline, and find out whether a model is systematically too high or too low.\n3. `best_constant` and `rank`: which single number is best for which metric? And does the order of the models depend on the metric? (Careful: for one of the metrics, larger is better.)",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Three ways to average", "description": "MAE, MSE and RMSE.", "tests": M1_TESTS},
                {"id": "m2", "title": "Against the baseline", "description": "R² and the mean error.", "tests": M2_TESTS},
                {"id": "m3", "title": "Choose", "description": "Best constants, and a ranking.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
assert 1 - 27 / 200 == 0.865 and 20 / 25 == 0.8 and (46 + 60) / 5 == 21.2
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], _q["id"]

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
