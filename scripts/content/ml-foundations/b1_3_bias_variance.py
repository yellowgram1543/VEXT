"""
Generates B1.3 "The Bias-Variance Tradeoff" (topics as in ISLP Ch. 2 and Geron Ch. 4, written in our own words).

Run from the repo root:
    python3 scripts/content/ml-foundations/b1_3_bias_variance.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "ml-foundations", "chapters", "03-bias-variance-tradeoff.json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def parts(truth, preds):
    m = sum(preds) / len(preds)
    b, v = (m - truth) ** 2, sum((p - m) ** 2 for p in preds) / len(preds)
    assert abs(sum((p - truth) ** 2 for p in preds) / len(preds) - b - v) < 1e-9
    return b, v


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
assert parts(10, [6, 8]) == (9, 1) and parts(10, [5, 15]) == (0, 25)
assert parts(20, [22, 26]) == (16, 4) and 16 + 4 + 3 == 23 and 4 + 3 + 2 == 9
assert parts(5, [8, 8])[0] == 9 and parts(6, [4, 8])[1] == 4 and 3 + 5 + 2**2 == 12 and 5 / 10 == 0.5
assert parts(10, [11, 15]) == (9, 4) and 2 + 6 + 1 == 9
# the curve plot: bias 9/x^2, variance 0.06 x^2, minimum near 3.5
best = min((9 / (x / 100) ** 2 + 0.06 * (x / 100) ** 2, x / 100) for x in range(100, 1000))
assert 3.4 < best[1] < 3.6

TRACE_CODE = """truth = 10
a, b = 6, 8
mean = (a + b) / 2
bias_sq = (mean - truth)**2
variance = ((a - mean)**2 + (b - mean)**2) / 2
error = ((a - truth)**2 + (b - truth)**2) / 2"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": dict(ns)})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[3]["vars"]["bias_sq"] == 9.0 and TRACE[4]["vars"]["variance"] == 1.0 and TRACE[5]["vars"]["error"] == 10.0
for step, note in zip(TRACE, [
        "The true value at one point.",
        "The same method, trained on two different samples, predicts 6 and 8.",
        "The average prediction.",
        "On average the method is 3 too low. Squared: 9.",
        "Each prediction is 1 away from the average.",
        "The mean squared error against the truth is exactly 9 + 1 = 10."]):
    step["note"] = note

COMMON = """import math, random
random.seed(2)
truth = lambda x: 2 * math.sin(2 * x)
NOISE = 0.5

def sample(n):
    xs = [random.uniform(0, 3) for _ in range(n)]
    return [(x, truth(x) + random.gauss(0, NOISE)) for x in xs]

def knn(data, x, k):                    # average of the k nearest examples
    near = sorted(data, key=lambda p: abs(p[0] - x))[:k]
    return sum(y for _, y in near) / k
"""
CODE_PARTS = COMMON + """
points = [0.5, 1.0, 1.5, 2.0, 2.5]
print(' k   bias^2   variance   sum + noise   measured on new data')
for k in [1, 3, 8, 20, 40]:
    bias = var = measured = 0
    predictions = {x: [] for x in points}
    for _ in range(200):                # 200 parallel worlds, each with its own sample
        data = sample(40)
        for x in points:
            predictions[x].append(knn(data, x, k))
    for x, p in predictions.items():
        mean = sum(p) / len(p)
        bias += (mean - truth(x)) ** 2 / len(points)
        var += sum((v - mean) ** 2 for v in p) / len(p) / len(points)
        measured += sum((v - truth(x) - random.gauss(0, NOISE)) ** 2 for v in p) / len(p) / len(points)
    print(f'{k:>2}   {bias:>6.2f}   {var:>8.2f}   {bias + var + NOISE ** 2:>11.2f}   {measured:>20.2f}')"""

CODE_LEARN = COMMON + """
def line(data):                         # straight line by least squares
    n = len(data)
    mx, my = sum(x for x, _ in data) / n, sum(y for _, y in data) / n
    w = sum((x - mx) * (y - my) for x, y in data) / sum((x - mx) ** 2 for x, _ in data)
    return lambda x: my + w * (x - mx)

new = sample(500)
error = lambda f: sum((f(x) - y) ** 2 for x, y in new) / len(new)
print('examples   straight line   3 nearest neighbours')
for n in [5, 20, 100, 1000]:
    a = b = 0
    for _ in range(5):                  # average over 5 samples
        data = sample(n)
        a += error(line(data)) / 5
        b += error(lambda x: knn(data, x, 3)) / 5
    print(f'{n:>8}   {a:>13.2f}   {b:>20.2f}')
print('noise that nobody can predict:', NOISE ** 2)"""

OUT_PARTS, OUT_LEARN = run(CODE_PARTS), run(CODE_LEARN)
print(OUT_PARTS, OUT_LEARN, sep="\n")
_p = [[float(c) for c in r.split()] for r in OUT_PARTS.split("\n")[1:]]
assert [r[1] for r in _p] == sorted(r[1] for r in _p) and all(abs(r[3] - r[4]) < 0.12 * r[3] for r in _p)
assert min(_p, key=lambda r: r[3])[0] == 8
_l = [[float(c) for c in r.split()] for r in OUT_LEARN.split("\n")[1:-1]]
assert abs(_l[-1][1] - _l[-2][1]) < 0.1 and _l[-1][1] > 2 * _l[-1][2] and _l[-1][2] < 0.4

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np

rng = np.random.default_rng(1)


def truth(x):
    return np.sin(3 * x)


def sample(n=30):
    x = rng.uniform(-1, 1, n)
    return x, truth(x) + rng.normal(0, 0.3, n)


def fit_poly(x, y, degree):
    # TODO: least squares fit of a polynomial with this degree.
    # Hint: np.vander(x, degree + 1) builds the columns x^degree, ..., x, 1. Then np.linalg.lstsq.
    # Return the coefficients.
    pass


def predict_poly(model, x):
    # TODO: the predictions of a model from fit_poly at the points x (np.polyval helps)
    pass


def error_curve(x_train, y_train, x_val, y_val, degrees):
    # TODO: for every degree: fit on the TRAINING data, then compute the mean squared error
    # on both sets. Return (training errors, validation errors) as arrays.
    pass


def diagnose(train_error, val_error, target):
    # TODO: target is the error that would be good enough.
    #   training error above the target      -> "underfitting"
    #   otherwise, validation above target   -> "overfitting"
    #   otherwise                            -> "good"
    pass


def bias_variance(truth, sample, degree, points, repeats):
    # TODO: `repeats` times: draw a new data set with x, y = sample(), fit, and predict at `points`.
    # At every point: bias^2 = (mean prediction - truth)^2, and the variance of the predictions.
    # Return both, averaged over the points, as two floats.
    pass


degrees = range(1, 16)
curves = error_curve(*sample(), *sample(200), degrees)
if curves:
    print("degree   train    validation")
    for d, a, b in zip(degrees, *curves):
        print(f"{d:>6}   {a:.3f}   {b:>8.3f}  " + "#" * int(min(b, 1) * 40))
    points = np.linspace(-0.9, 0.9, 19)
    for d in [1, 3, 5, 9]:
        result = bias_variance(truth, sample, d, points, 300)
        if result:
            print(f"degree {d}: bias^2 = {result[0]:.4f}, variance = {result[1]:.4f}")
'''
M1_TESTS = """import numpy as np
_x = np.linspace(-1, 1, 12)
_m = fit_poly(_x, 2 * _x ** 2 - _x + 3, 2)
assert _m is not None, 'fit_poly returns nothing yet'
_p = predict_poly(_m, np.array([0.0, 0.5, 2.0]))
assert _p is not None, 'predict_poly returns nothing yet'
assert np.allclose(_p, [3, 3, 9]), 'a parabola must be fitted exactly by degree 2. Do not forget the constant term'
_p = predict_poly(fit_poly(_x, _x ** 2, 1), _x)
assert np.allclose(_p, np.mean(_x ** 2)), 'degree 1 must be a straight line, even if the data is curved'
_r = np.random.default_rng(0)
_y = _r.normal(size=12)
assert np.allclose(predict_poly(fit_poly(_x, _y, 11), _x), _y, atol=1e-6), 'degree 11 can pass through all 12 points'"""
M2_TESTS = """import numpy as np
_r = np.random.default_rng(3)
_xt, _xv = _r.uniform(-1, 1, 25), _r.uniform(-1, 1, 400)
_yt, _yv = np.sin(3 * _xt) + _r.normal(0, 0.3, 25), np.sin(3 * _xv) + _r.normal(0, 0.3, 400)
_c = error_curve(_xt, _yt, _xv, _yv, [1, 3, 12])
assert _c is not None, 'error_curve returns nothing yet'
assert np.shape(_c) == (2, 3), 'two rows (training, validation) with one error per degree'
_t, _v = _c
assert _t[0] > _t[1] > _t[2], 'the training error must fall with the degree'
assert _v[1] < _v[0] and _v[1] < _v[2], 'the validation error must be U-shaped here. Fit on the training data only'
_A = np.vander(_xt, 4)
_w = np.linalg.lstsq(_A, _yt, rcond=None)[0]
assert abs(_t[1] - np.mean((_A @ _w - _yt) ** 2)) < 1e-9 and abs(_v[1] - np.mean((np.vander(_xv, 4) @ _w - _yv) ** 2)) < 1e-9
assert diagnose(9, 10, 2) is not None, 'diagnose returns nothing yet'
assert diagnose(9, 10, 2) == 'underfitting'
assert diagnose(1, 10, 2) == 'overfitting'
assert diagnose(1, 1.5, 2) == 'good'
assert diagnose(5, 30, 2) == 'underfitting', 'if even the training data is not learned, fix that first'
assert diagnose(2, 2, 2) == 'good', 'exactly on target is good enough'"""
M3_TESTS = """import numpy as np
_preds = iter([4.0, 8.0])
def _s():
    v = next(_preds)
    return np.array([-1.0, 0.0, 1.0]), np.array([v, v, v])
_b = bias_variance(lambda x: 0 * x + 10, _s, 1, [0.0, 0.5], 2)
assert _b is not None, 'bias_variance returns nothing yet'
assert np.allclose(_b, (16, 4)), 'predictions 4 and 8 with the truth 10: the mean is 6, so bias^2 = 16 and variance = 4'
_preds = iter([4.0, 8.0])
_b = bias_variance(lambda x: 6 + 2 * x, _s, 1, [-1.0, 1.0], 2)
assert np.allclose(_b, (4, 4)), 'square the bias at every point BEFORE averaging, or errors with opposite signs cancel'
_r = np.random.default_rng(0)
_f = lambda x: np.sin(3 * x)
def _s2():
    x = _r.uniform(-1, 1, 30)
    return x, _f(x) + _r.normal(0, 0.3, 30)
_pts = np.linspace(-0.9, 0.9, 19)
_b1, _v1 = bias_variance(_f, _s2, 1, _pts, 200)
_b3, _v3 = bias_variance(_f, _s2, 3, _pts, 200)
_b9, _v9 = bias_variance(_f, _s2, 9, _pts, 200)
assert _b1 > 10 * _b3 and _v9 > 2 * _v3, 'the line should have a much larger bias than degree 3, and degree 9 a much larger variance'"""
_ns = {}
_sol = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "03-bias-variance-tradeoff.apply.py"), encoding="utf-8").read()
exec(_sol, _ns)
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)
print(run(APPLY_STARTER[:APPLY_STARTER.index("def fit_poly")] + _sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("degrees = range"):]))

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "mf-bias-variance",
    "slug": "03-bias-variance-tradeoff",
    "title": "The Bias–Variance Tradeoff",
    "glossary": [
        {"term": "underfitting", "definition": "The model is too simple for the pattern. It's already bad on the training data."},
        {"term": "overfitting", "definition": "The model has learned the accidents of its training data. It's good there and much worse on new data."},
        {"term": "capacity", "definition": "How flexible a model is: how many different shapes it can take."},
        {"term": "bias", "definition": "The systematic error of a method: how far its average prediction, over many training sets, is from the truth."},
        {"term": "variance", "definition": "How much a method's prediction changes from one training set to another."},
        {"term": "irreducible error", "definition": "The noise in the target itself. No model can predict it."},
        {"term": "learning curve", "definition": "A plot of the training and validation error against the number of training examples."},
        {"term": "regularization", "definition": "Everything that deliberately restrains a model, so that it reacts less to accidents in the data."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Two Bad Advisers",
                 "content": "Meena asks two friends how many cups to prepare tomorrow.\n\n**Mr. Simple** says \"40\", as he does every day. In summer and in winter, on Sundays and at festivals: 40. He's calm and reliable, and often wrong in the same way.\n\n**Mr. Detail** knows every day by heart. \"Last Tuesday it was 27 degrees, and a man in a red shirt bought six cups. Tomorrow is Tuesday, so if he wears the red shirt…\" On past days, he can explain everything. For tomorrow, his numbers jump around wildly.\n\nMr. Simple sees too little, and Mr. Detail sees too much. Nearly every problem in machine learning is one of these two. When you can tell which one you have in front of you, you know what to do next."},
                {"id": "u-under-over", "type": "callout",
                 "data": {"variant": "definition", "label": "Too simple, too flexible",
                          "body": "- **[[underfitting]]**: the model is too simple to follow the pattern. The error is large on the training data **and** on new data.\n- **[[overfitting]]**: the model follows the pattern *and* the random fluctuations of its training data. The training error is small, but the error on new data is much larger.\n\nIn between lies the right **[[capacity]]**: flexible enough for the pattern, and not so flexible that it chases the noise."}},
                {"id": "u-viz-fit", "type": "visualizer", "title": "Turn the flexibility up",
                 "data": {"lens": "fit-lab", "visualizerData": {
                     "trueFunction": "2*sin(2*x)", "noise": 0.3, "n": 16, "seed": 1, "degree": {"min": 1, "max": 14, "value": 1}, "showErrorCurve": True,
                     "instructions": "Start with degree 1: a straight line, which is too stiff. Raise the degree. The training error falls and falls. The validation error is lowest around degree 5, and then it climbs steeply. Then stay at degree 1 and press **New Sample** several times: the line hardly changes. Do the same at degree 12: the curve looks completely different each time."}}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "You make a model more and more flexible. What happens to the error on the *training* data?",
                 "data": {"options": ["It falls and then rises again", "It keeps falling", "It rises", "It stays the same"],
                          "answer": "It keeps falling.",
                          "explanation": "If a flexible model contains the simpler ones, it can always do at least as well on the training data. That's exactly why the training error can't tell you when to stop."}},
                {"id": "u-worlds", "type": "callout",
                 "data": {"variant": "key-idea", "label": "A thought experiment: parallel worlds",
                          "body": "Your training data is a random sample. In a parallel world, Meena would have written down other days, and the same method would have produced a somewhat different model.\n\nImagine many such worlds, and look at the predictions for **one** fixed input $x$. Two questions:\n\n1. Is the **average** of all these predictions right? If not, the method has a **[[bias]]**.\n2. How much do the predictions **scatter** around their average? That's the **[[variance]]**.\n\nMr. Simple has a large bias and no variance. Mr. Detail has hardly any bias and a huge variance."}},
                {"id": "u-we", "type": "worked-example", "title": "Splitting an error into its parts",
                 "data": [
                     {"label": "Setting", "content": "The true value is 10. In two worlds, the method predicts 6 and 8."},
                     {"label": "Bias", "content": "The average prediction is 7. That's 3 too low, so $\\text{bias}^2 = 9$."},
                     {"label": "Variance", "content": "Both predictions are 1 away from the average: $\\frac{1 + 1}{2} = 1$."},
                     {"label": "Check", "content": "The mean squared error against the truth is $\\frac{(6 - 10)^2 + (8 - 10)^2}{2} = \\frac{16 + 4}{2} = 10$. And $9 + 1 = 10$ ✓."}],
                 "meta": {"insight": "The error splits exactly into \"wrong on average\" and \"scattered around the average\"."}},
                {"id": "u-theorem", "type": "callout",
                 "data": {"variant": "theorem", "label": "The decomposition",
                          "body": "Let $y = f(x) + \\varepsilon$, with noise of mean 0 and variance $\\sigma^2$. For a new example at $x$, the expected squared error of a learned model $\\hat f$ is\n\n$$\\text{error} = \\text{bias}^2 + \\text{variance} + \\sigma^2.$$\n\nThe last part, $\\sigma^2$, is the **[[irreducible error]]**: the randomness in the target itself. Even the perfect model can't get below it.",
                          "proof": "Write $m = \\mathbb{E}[\\hat f(x)]$ for the average prediction. Then $\\hat f - y = (\\hat f - m) + (m - f) - \\varepsilon$. Square this and take the expected value. The mixed terms vanish, because $\\hat f - m$ and $\\varepsilon$ both have the mean 0 and are independent, and $m - f$ is a fixed number. What's left is $\\mathbb{E}[(\\hat f - m)^2] + (m - f)^2 + \\mathbb{E}[\\varepsilon^2]$: variance, bias squared, and noise."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: find the three parts",
                 "data": {"steps": [
                     {"content": "The truth is $f(x) = 20$, and the noise has the variance 3. In two worlds the method predicts 22 and 26, so the average is 24."},
                     {"blank": True, "prompt": "$\\text{bias}^2 = (24 - 20)^2 = \\;?$", "format": "numeric", "answer": "16"},
                     {"blank": True, "prompt": "Variance (the mean squared distance from 24): $\\;?$", "format": "numeric", "answer": "4"},
                     {"blank": True, "prompt": "Expected error on a new example: $\\;?$", "format": "numeric", "answer": "23"}],
                     "explanation": "$16 + 4 + 3$. Most of the error is bias here, so a more flexible model should help."}},
                {"id": "u-viz-sum", "type": "visualizer", "title": "Why the validation curve is U-shaped",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 1, "max": 10, "label": "flexibility"},
                     "y": {"min": 0, "max": 10, "label": "error"},
                     "params": [{"name": "s", "min": 0, "max": 3, "step": 0.1, "value": 1, "label": "noise σ²"},
                                {"name": "c", "min": 0.02, "max": 0.2, "step": 0.01, "value": 0.06, "label": "variance factor (less data = larger)"}],
                     "functions": [{"expr": "9/x^2", "label": "bias²", "color": BLUE},
                                   {"expr": "c*x^2", "label": "variance", "color": ORANGE},
                                   {"expr": "s", "label": "noise", "color": GREY, "dashed": True},
                                   {"expr": "9/x^2 + c*x^2 + s", "label": "total error", "color": PURPLE}],
                     "points": [{"x": "(9/c)^0.25", "y": "6*sqrt(c) + s", "label": "best", "color": PURPLE}],
                     "instructions": "With more flexibility, the bias falls and the variance rises. Their sum is a U. Lower the variance factor, as if you had more data: the best point moves to the right, so with more data you can afford a more flexible model. The noise lifts the whole curve, but it doesn't move the best point. (The curves are a simplified picture, not real data.)"}}},
                {"id": "u-tradeoff", "type": "callout",
                 "data": {"variant": "key-idea", "label": "The tradeoff",
                          "body": "Most knobs lower one part and raise the other:\n\n- **More flexible** (higher degree, deeper tree, fewer neighbours): bias down, variance up.\n- **More restrained** (simpler model, stronger [[regularization]]): variance down, bias up.\n\nSo don't aim for \"no bias\" or \"no variance\". Aim for the smallest **sum**. You can't see the two parts separately in a real project, because you have only one world. But the validation error shows you their sum."}},
                {"id": "u-counter", "type": "counterexample", "title": "Unbiased isn't automatically good",
                 "meta": {"misconception": "A method that's right on average is better than one that's systematically off.",
                          "correction": "The truth is 10. Method A predicts 6 or 8: always too low, with the squared error 10. Method B predicts 5 or 15: exactly right on average, with the squared error 25. You only live in *one* world and get *one* of these predictions. A small bias is often a good price for much less scatter. That's the whole idea behind ridge regression (B2.4)."}},
                {"id": "u-viz-bound", "type": "visualizer", "title": "The same thing with classes",
                 "data": {"lens": "boundary-painter", "visualizerData": {
                     "dataset": "moons", "seed": 5, "models": ["tree", "knn", "logistic"], "params": {"knn": {"k": 1}, "tree": {"maxDepth": 2}}, "allowDrawing": True,
                     "instructions": "Start with the tree and raise its depth: from coarse steps to little islands around single points. With nearest neighbours, $k = 1$ gives a ragged border, and a large $k$ a smooth one. The logistic model can only draw a straight border: it underfits here, whatever you do. Add a point in the wrong area and see which model lets itself be impressed."}}},
                {"id": "u-table", "type": "comparison", "title": "Diagnosis and treatment",
                 "data": {"headers": ["Training error", "Validation error", "Diagnosis", "What helps"],
                          "items": [["high", "high, close to training", "underfitting (bias)", "more flexible model, better features, less regularization, longer training"],
                                    ["low", "much higher", "overfitting (variance)", "more data, simpler model, more regularization, averaging several models"],
                                    ["low", "low", "fine", "stop, and run the final test"],
                                    ["high", "even much higher", "both", "first bring the training error down"]]}},
                {"id": "u-high", "type": "callout",
                 "data": {"variant": "key-idea", "label": "\"High\" compared to what?",
                          "body": "An error of 15% can be excellent or terrible. Compare it with what's possible: the noise level, the performance of experts, or the best known method.\n\n- Experts make 14% errors, your model makes 15% in training: hardly any bias left.\n- Experts make 1%, your model makes 15% in training: a lot of bias.\n\nThe **gap** between training and validation error points to variance. The **distance** between the training error and what's possible points to bias."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "$\\text{bias}^2 = 4$, variance $= 3$, and the noise has the variance $\\sigma^2 = 2$. What is the expected squared error on new data?",
                          "format": "numeric", "answer": "9", "tolerance": 0.001,
                          "explanation": "$4 + 3 + 2 = 9$."}},
                {"id": "u-viz-lc", "type": "visualizer", "title": "A learning curve: what does more data bring?",
                 "data": {"lens": "loss", "visualizerData": {
                     "labels": [10, 20, 40, 80, 160, 320, 640], "trainLoss": [0.1, 0.4, 0.7, 0.9, 1.05, 1.12, 1.16], "valLoss": [7.5, 4.6, 3.1, 2.2, 1.7, 1.45, 1.33],
                     "xAxisLabel": "number of training examples"}}},
                {"id": "u-lc", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Reading learning curves",
                          "body": "A **[[learning curve]]** shows both errors for a growing training set. The training error rises, because more examples are harder to fit by heart. The validation error falls.\n\n- **Large gap, still closing** (as above): variance. More data will help.\n- **Both curves flat, close together, and too high:** bias. A thousand more examples won't change anything. You need a better model or better features.\n\nDraw this curve *before* you spend months collecting data."}},
                {"id": "u-pitfall-data", "type": "pitfall",
                 "meta": {"misconception": "If the model is bad, we need more data.",
                          "correction": "More data shrinks the variance, but not the bias. A straight line through a curved pattern stays wrong, however many points you give it. In the code of the next stage, the line stops improving very early, while the flexible method keeps getting better. Diagnose first, then act."}},
                {"id": "u-pitfall-word", "type": "pitfall",
                 "meta": {"misconception": "\"Bias\" means that the model is unfair, or it's the $b$ in $wx + b$.",
                          "correction": "The word has three meanings. In this chapter: a systematic error of a learning method. In $wx + b$, the intercept is also called \"bias\", which has nothing to do with it. And in discussions about fairness, \"biased\" means that a model treats groups of people unfairly. A model with a tiny statistical bias can still be very unfair, for example if its training data is."}},
                {"id": "u-reduce", "type": "callout",
                 "data": {"variant": "theorem", "label": "Lowering variance without paying in bias",
                          "body": "Two tools are almost free of side effects:\n\n- **More data.** The model depends less on single accidents.\n- **Averaging.** Train several models and take the mean of their predictions. If their errors were independent, $B$ models would have only $\\frac{1}{B}$ of the variance, with the same bias.\n\nIn practice, the models are similar to each other, so the gain is smaller. Making them as different as possible is the idea behind random forests (B4.1).",
                          "proof": "The variance of an average of $B$ independent values with the variance $v$ is $\\frac{v}{B}$ (A5.6). The expected value of an average equals the average of the expected values, so the bias doesn't change."}},
                {"id": "u-viz-ridge", "type": "visualizer", "title": "Restrain a flexible model",
                 "data": {"lens": "fit-lab", "visualizerData": {
                     "trueFunction": "2*sin(2*x)", "noise": 0.3, "n": 16, "seed": 1, "degree": {"min": 1, "max": 14, "value": 12}, "regularization": {"enabled": True, "type": "ridge", "lambda": 0}, "showErrorCurve": True,
                     "instructions": "Degree 12 without regularization is much too wild. Now raise $\\lambda$ slowly: large weights cost something, and the curve calms down. A little helps a lot. With far too much, even degree 12 becomes stiff: underfitting again. You'll learn how this works in B2.4."}}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Double descent: a second valley",
                 "content": "The classical picture says: beyond the best point, the validation error only gets worse. For very large models, something surprising can happen.\n\nIf you raise the flexibility further, the error is often highest at the point where the model can *just* fit all training examples exactly. Beyond that, it can **fall again**, sometimes below the first valley. This is called **double descent**. It has been observed for linear models, random features and neural networks.\n\nWhy? At the critical point, there's just one way to pass through all the points, and it's usually wild. With many more parameters, there are countless ways, and the usual training methods tend to end up in smooth ones, with small weights.\n\nThe decomposition into bias, variance and noise remains correct. What's wrong is the simple rule \"more parameters = more variance\". **Counting parameters isn't the same as measuring flexibility.** What counts is also how the model is trained, how strongly it's restrained, and how much data there is.\n\nFor small and medium problems, the U curve is still the right guide.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "The most useful diagnosis in practice",
                 "content": "**Every method has its knob.** Trees: the depth. Nearest neighbours: $k$. Ridge and lasso: $\\lambda$. Support vector machines: $C$. Neural networks: size, training time, dropout and weight decay. You'll meet them all, and you'll always ask the same question: too stiff or too wild?\n\n**Early stopping.** Training time is a knob, too. At first the network learns the coarse pattern, and later the details of the training data. So stop when the validation error starts to rise.\n\n**Work in the right order.** First make the model good enough to fit the training data (bias). Then shrink the gap (variance). A model that can't even learn its training data doesn't need more regularization.\n\n**Random forests and boosting.** The first averages many wild trees and so lowers the variance. The second adds up many stiff trees and so lowers the bias (B4).\n\n**Money.** \"Shall we pay for 100,000 more labels?\" A learning curve answers this in an afternoon."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "Underfitting: too simple, bad everywhere. Overfitting: good in training, bad on new data.",
                     "Bias: wrong on average over many training sets. Variance: scatter from one training set to another.",
                     "Expected error = bias² + variance + noise. The noise can't be removed.",
                     "More flexibility lowers the bias and raises the variance. Look for the smallest sum.",
                     "Large gap between training and validation error: variance. High training error: bias.",
                     "More data and averaging lower the variance, but not the bias.",
                     "Diagnose first, then choose the treatment."],
                     "formulas": ["\\text{bias}^2 = (\\mathbb{E}[\\hat f] - f)^2",
                                  "\\text{var} = \\mathbb{E}[(\\hat f - \\mathbb{E}[\\hat f])^2]",
                                  "\\text{error} = \\text{bias}^2 + \\text{var} + \\sigma^2"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Two worlds, one decomposition",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 3, "variable": "bias_sq", "answer": "9.0"},
                                      {"atStep": 4, "variable": "variance", "answer": "1.0"}]}},
                {"id": "r-code-parts", "type": "runnable-code", "title": "200 parallel worlds: measure bias and variance",
                 "data": {"code": CODE_PARTS, "editable": True, "packages": [], "expectedOutput": OUT_PARTS}},
                {"id": "r-code-learn", "type": "runnable-code", "title": "Who profits from more data?",
                 "data": {"code": CODE_LEARN, "editable": True, "packages": [], "expectedOutput": OUT_LEARN}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["The training error is 2%, and the validation error is 15%.",
                                    "The gap is large, so the model is overfitting.",
                                    "To fix this, we use a more flexible model with more parameters.",
                                    "Then the validation error should come closer to 2%."],
                          "errorLine": 2,
                          "explanation": "The model is already too flexible for this amount of data. More flexibility usually makes the variance even larger. Better: more data, stronger regularization, a simpler model, or averaging."}},
                {"id": "r-matching", "type": "matching", "title": "Match the change to its effect",
                 "data": {"left": ["A deeper decision tree", "Ten times more training data", "Stronger regularization", "$k = 50$ instead of $k = 1$ nearest neighbours", "Less noisy measurements of the target"],
                          "right": ["Bias down, variance up", "Variance down, bias unchanged", "Large weights are punished: variance down, bias up", "Averages over a wider area: smoother, but stiffer", "The irreducible error falls"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Two knobs change the balance (in either direction), and only more data or better data improves things without a price."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Bias (of a learning method)", "back": "How far the average prediction, over many training sets, is from the truth."},
                     {"front": "Variance (of a learning method)", "back": "How much the prediction changes from one training set to another."},
                     {"front": "The decomposition", "back": "Expected error = bias² + variance + noise."},
                     {"front": "Low training error, high validation error", "back": "Overfitting: variance."},
                     {"front": "High training error", "back": "Underfitting: bias (compared to what's possible)."},
                     {"front": "What does more data do?", "back": "It lowers the variance, but not the bias."},
                     {"front": "What does a learning curve tell you?", "back": "Whether more data is worth it."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, use Mr. Simple and Mr. Detail to explain why neither a very simple nor a very flexible model is usually the best.",
                          "minChars": 80,
                          "modelAnswer": "Mr. Simple always says the same thing. He isn't confused by accidents, but he misses real differences such as summer and winter, so he's systematically wrong: that's bias. Mr. Detail reacts to everything, including pure accidents, so with other past days he'd say something quite different: that's variance. The best adviser is in between. He notices what repeats and ignores what happened by chance.",
                          "rubric": ["Simple: systematic error, misses the pattern", "Flexible: reacts to accidents, unstable", "The best is a balance of both"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "help",
                 "instruction": "Three models have these errors (training / validation): A 12% / 13%, B 1% / 11%, C 4% / 6%. People make about 3% errors. Diagnose each one and name one next step.",
                 "solution": "A: high training error compared to 3%, and a small gap: underfitting. Try a more flexible model or better features. B: very low training error and a large gap: overfitting. Get more data or regularize more. C: close to human level, with a small gap: the best of the three. If anything, work on the last points of both."},
                {"id": "r-p2", "iconName": "calculator",
                 "instruction": "One model has bias² 2 and variance 12, and the noise is 1. You average 4 models whose errors are independent. What's the expected error before and after?",
                 "solution": "Before: $2 + 12 + 1 = 15$. Averaging divides the variance by 4: $2 + 3 + 1 = 6$. Bias and noise stay the same. In reality, models trained on similar data aren't independent, so the gain is smaller."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "Meena's learning curve is flat: with 200, 500 and 1,000 days, both errors are about 60, very close to each other. The noise is estimated at 20. Should she collect data for another two years?",
                 "solution": "No. The curves have met and are flat, so there's hardly any variance left. The distance from 60 to 20 is bias. New *columns* would help (weekday, holidays, rain), or a model that can bend, but not more of the same rows."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "The truth is 5. Over many training sets, a method predicts 8 on average. What is $\\text{bias}^2$?",
                     "answer": "9", "tolerance": 0.001, "hint": "Square the distance between the average and the truth."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "In two worlds, a method predicts 4 and 8. What is its variance?",
                     "answer": "4", "tolerance": 0.001, "hint": "The average is 6. Take the mean of the squared distances from it."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "$\\text{bias}^2 = 3$, the variance is 5, and the noise has the *standard deviation* 2. What is the expected squared error?",
                     "answer": "12", "tolerance": 0.001, "hint": "You need the variance of the noise: $2^2$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "Ten models with independent errors each have the variance 5. What is the variance of their average?",
                     "answer": "0.5", "tolerance": 0.001, "hint": "$\\frac{v}{B}$."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "Validation errors by polynomial degree: degree 1: 9, degree 2: 4, degree 3: 2.5, degree 5: 3, degree 9: 12. Which degree do you choose?",
                     "answer": "3", "tolerance": 0.001, "hint": "Look for the lowest point of the U."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `decompose(truth, predictions)`: return `(bias squared, variance)` for a list of predictions from different worlds, both rounded to 2 decimals.",
                     "initialCode": "def decompose(truth, predictions):\n    # TODO\n    pass\n\nprint(decompose(10, [6, 8]))\nprint(decompose(10, [5, 15]))",
                     "solution": "def decompose(truth, predictions):\n    mean = sum(predictions) / len(predictions)\n    variance = sum((p - mean) ** 2 for p in predictions) / len(predictions)\n    return round((mean - truth) ** 2, 2), round(variance, 2)\n\nprint(decompose(10, [6, 8]))\nprint(decompose(10, [5, 15]))",
                     "expected": "(9.0, 1.0)\n(0.0, 25.0)",
                     "tests": "assert tuple(decompose(10, [6, 8])) == (9, 1)\nassert tuple(decompose(10, [5, 15])) == (0, 25)\nassert tuple(decompose(0, [2, 2, 2])) == (4, 0)\nassert tuple(decompose(1, [1, 2, 3])) == (1, 0.67), 'divide the variance by the number of predictions'",
                     "hints": ["The variance is measured around the mean prediction, not around the truth."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Early stopping: write `stop_epoch(val_errors, patience)`. Go through the validation errors, and stop as soon as there has been no new best value for `patience` epochs in a row. Return the index of the best epoch seen until then.",
                     "initialCode": "def stop_epoch(val_errors, patience):\n    # TODO\n    pass\n\nprint(stop_epoch([9, 6, 4, 5, 4.5, 6, 3], 2))",
                     "solution": "def stop_epoch(val_errors, patience):\n    best = 0\n    for i, e in enumerate(val_errors):\n        if e < val_errors[best]:\n            best = i\n        elif i - best >= patience:\n            break\n    return best\n\nprint(stop_epoch([9, 6, 4, 5, 4.5, 6, 3], 2))",
                     "expected": "2",
                     "tests": "assert stop_epoch([9, 6, 4, 5, 4.5, 6, 3], 2) == 2, 'after two epochs without a new best value, stop: the 3 is never reached'\nassert stop_epoch([9, 6, 4, 5, 4.5, 6, 3], 10) == 6, 'with a lot of patience, the later minimum is found'\nassert stop_epoch([5, 4, 3], 1) == 2\nassert stop_epoch([1, 2, 3], 1) == 0",
                     "hints": ["Remember the index of the best value so far.", "`i - best` says how long ago that was."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Training error 25%, validation error 26%, and people make 2% errors. What do you try first?",
                     "options": ["Collect ten times more data", "Stronger regularization", "Average several copies of the model", "A more flexible model or better features"], "correctAnswer": 3,
                     "explanation": "A high training error with hardly any gap: bias."},
                    {"id": "pcon-2", "question": "Which method has the largest variance?",
                     "options": ["Always predicting the training mean", "Copying the answer of the single nearest neighbour", "A straight line", "Averaging the 50 nearest neighbours"], "correctAnswer": 1,
                     "explanation": "A single, noisy example decides. With another training set, it would be another one."},
                    {"id": "pcon-3", "question": "Which part of the error can no model remove?",
                     "options": ["The noise in the target", "The bias", "The variance", "The gap between training and validation"], "correctAnswer": 0,
                     "explanation": "It can only shrink if you measure better or find features that explain part of the \"noise\"."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? Select all.",
             "options": ["An overfitted model has a much smaller error in training than on new data", "More training data removes the bias of a model that's too simple", "A more flexible model usually has less bias", "The method with the smallest bias always has the smallest error", "Averaging several models can lower the variance"],
             "correctAnswer": [0, 2, 4],
             "explanation": "More data doesn't make a stiff model flexible, and a method without bias can scatter so much that it's worse."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "The truth is 10. In two worlds, a method predicts 11 and 15. What is $\\text{bias}^2$?",
             "correctAnswer": "9", "tolerance": 0.001,
             "explanation": "The average is 13, and $(13 - 10)^2 = 9$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "The model with the smallest training error is the best choice for new data.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: the training error keeps falling with more flexibility. The validation error shows when the model starts to learn accidents."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "The same method as before predicts 11 and 15 in two worlds. What is its variance?",
             "correctAnswer": "4", "tolerance": 0.001,
             "explanation": "Both are 2 away from the average 13, so $\\frac{4 + 4}{2} = 4$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "You train the same method on ten different samples and get ten very different curves. What does this show?",
             "options": ["A large bias", "A lot of noise in the test data", "A learning rate that's too small", "A large variance"], "correctAnswer": 3,
             "explanation": "Variance is exactly this: how much the result depends on the accidental training sample."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "$\\text{bias}^2 = 2$, the variance is 6, and the noise has the variance 1. What is the expected squared error on new data?",
             "correctAnswer": "9", "tolerance": 0.001,
             "explanation": "$2 + 6 + 1 = 9$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This search always picks the highest degree. Why?",
             "code": "best = None\nfor degree in range(1, 16):\n    model = fit(x_train, y_train, degree)\n    error = mse(model, x_train, y_train)\n    if best is None or error < best[0]:\n        best = (error, degree)",
             "options": ["`range(1, 16)` starts at the wrong degree", "The error is measured on the training data; it must be computed on the validation data", "`best` must start at 0", "The model must be fitted on the validation data"], "correctAnswer": 1,
             "explanation": "The training error falls with every extra degree, so the most flexible model always wins."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "A learning curve shows a training error of 3% and a validation error of 12%, and the validation error is still falling clearly as data is added. What do you recommend?",
             "options": ["A simpler goal", "Less data, so that training is faster", "Collecting more data is worth it, and so is more regularization", "A much more flexible model"], "correctAnswer": 2,
             "explanation": "A large gap that is still closing: variance, and more data helps."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for improving a model.",
             "items": ["If the training error is too high, reduce the bias", "Measure the training and the validation error, and know what's possible", "When both are fine, run the final test", "Then shrink the gap to the validation error (variance)"],
             "correctAnswer": [1, 0, 3, 2],
             "explanation": "Measure, bias, variance, test."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"Explain the bias–variance tradeoff. How do you find out which problem your model has, and what do you do?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Bias is the systematic error of models that are too simple, variance is the dependence on the accidental training sample, and the expected error is bias² + variance + noise",
                               "Diagnosis: a high training error points to bias, and a large gap between training and validation error points to variance; learning curves show whether more data helps",
                               "Treatment: for bias, more flexibility or better features; for variance, more data, regularization, simpler models or averaging"],
             "explanation": "Definition, diagnosis, treatment."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Polynomials from degree 1 to 15.** You know the true curve here, which never happens in real life. So you can look behind the scenes.\n\n1. `fit_poly` and `predict_poly`: polynomials of any degree with least squares.\n2. `error_curve` and `diagnose`: the famous U shape of the validation error, and a first diagnosis from two numbers.\n3. `bias_variance`: create hundreds of parallel worlds and measure both parts of the error. Which degree is stiff, and which one is wild?",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Fit any degree", "description": "Least squares with powers of x.", "tests": M1_TESTS},
                {"id": "m2", "title": "The U curve", "description": "Training and validation error, and a diagnosis.", "tests": M2_TESTS},
                {"id": "m3", "title": "Parallel worlds", "description": "Measure bias² and variance.", "tests": M3_TESTS},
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
