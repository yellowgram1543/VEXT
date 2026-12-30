"""
Generates B1.7 "Cross-Validation" (topics as in ISLP Ch. 5 and Geron Ch. 2, written in our own words).

Run from the repo root:
    python3 scripts/content/ml-foundations/b1_7_cross_validation.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "ml-foundations", "chapters", "07-cross-validation.json")
PURPLE, ORANGE = "#7B287D", "#E07A5F"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
F = [4, 6, 5, 7, 8]
m = sum(F) / 5
v = sum((e - m) ** 2 for e in F) / 4
assert m == 6 and v == 2.5 and round(math.sqrt(v), 2) == 1.58 and round(math.sqrt(v / 5), 2) == 0.71
D = [2, 4, 6]
loo = [((sum(D) - d) / 2 - d) ** 2 for d in D]
assert loo == [9, 0, 9] and sum(loo) / 3 == 6 and round(sum((d - 4) ** 2 for d in D) / 3, 2) == 2.67
assert 5 * 8 == 40 and 5 * 5 * 8 == 200 and 150 / 5 == 30 and 100 / 4 == 25 and 100 - 25 == 75
assert (2 + 3 + 7) / 3 == 4 and 20 / 5 == 4 and 1.5 / 3 == 0.5 and 5 * 4 * 10 == 200 and 5 * 12 == 60 and 200 * 0.9 == 180 and (3 + 5 + 4 + 8) / 4 == 5
CV_T = [0.72, 0.66, 0.28, 0.24, 0.20, 0.18, 0.15, 0.12, 0.10]
CV_V = [0.80, 0.78, 0.36, 0.34, 0.33, 0.35, 0.42, 0.60, 0.95]
assert CV_V.index(min(CV_V)) + 1 == 5 and CV_V[2] - min(CV_V) < 0.04

TRACE_CODE = """errors = [4, 6, 5, 7, 8]
k = len(errors)
mean = sum(errors) / k
variance = sum((e - mean)**2 for e in errors) / (k - 1)
standard_error = round((variance / k)**0.5, 2)"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {a: (list(b) if isinstance(b, list) else b) for a, b in ns.items() if a != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[2]["vars"]["mean"] == 6.0 and TRACE[3]["vars"]["variance"] == 2.5 and TRACE[4]["vars"]["standard_error"] == 0.71
for step, note in zip(TRACE, [
        "The validation error from each of five rounds.",
        "Five folds.",
        "The cross-validation score: the average of the rounds.",
        "How much the rounds differ. Dividing by k − 1 gives the unbiased version (A5.9).",
        "A rough margin for the average. We'd report 6.0 ± 0.7."]):
    step["note"] = note

COMMON = """import math, random
random.seed(4)

def sample(n):
    xs = [random.uniform(0, 3) for _ in range(n)]
    return [(x, 2 * math.sin(2 * x) + random.gauss(0, 0.5)) for x in xs]

def knn(train, x, k):
    near = sorted(train, key=lambda p: abs(p[0] - x))[:k]
    return sum(y for _, y in near) / k

def error(train, val, k):
    return sum((knn(train, x, k) - y) ** 2 for x, y in val) / len(val)
"""
CODE_SPREAD = COMMON + """
data = sample(40)                       # one small data set, always the same
single, five_fold = [], []
for repeat in range(200):               # split it in 200 different ways
    random.shuffle(data)
    folds = [data[i::5] for i in range(5)]
    errors = [error([p for f in folds if f is not val for p in f], val, 3) for val in folds]
    single.append(errors[0])            # only one validation set
    five_fold.append(sum(errors) / 5)   # everybody gets a turn

def describe(name, values):
    values = sorted(values)
    print(f'{name:<13} from {values[5]:.2f} to {values[-6]:.2f}   (middle: {values[100]:.2f})')

print('estimated error, middle 95% of 200 random splits')
describe('single split', single)
describe('5-fold CV', five_fold)
truth = sum(error(data, sample(200), 3) for _ in range(5)) / 5
print(f'error on 1,000 new examples: {truth:.2f}')"""

CODE_SELECT = COMMON + """
data = sample(60)
folds = [data[i::5] for i in range(5)]
print('neighbours   CV error   +/- standard error')
results = []
for k in [1, 2, 4, 8, 16, 32]:
    errors = [error([p for f in folds if f is not val for p in f], val, k) for val in folds]
    mean = sum(errors) / 5
    se = (sum((e - mean) ** 2 for e in errors) / 4 / 5) ** 0.5
    results.append((mean, k))
    print(f'{k:>10}   {mean:>8.2f}   {se:>18.2f}')
print('best number of neighbours:', min(results)[1])"""

OUT_SPREAD, OUT_SELECT = run(CODE_SPREAD), run(CODE_SELECT)
print(OUT_SPREAD, OUT_SELECT, sep="\n")
_s = [r.split() for r in OUT_SPREAD.split("\n")]
_w1 = float(_s[1][5]) - float(_s[1][3])
_w5 = float(_s[2][5]) - float(_s[2][3])
print("widths", _w1, _w5)
assert _w1 > 2.5 * _w5

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np


def fit_ridge(X, y, lam):
    # Given: ridge regression that scales the features itself. It returns a prediction function.
    mean, std, center = X.mean(axis=0), X.std(axis=0), y.mean()
    Z = (X - mean) / std
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(X.shape[1]), Z.T @ (y - center))
    return lambda X_new: center + (X_new - mean) / std @ w


def kfold(n, k, rng):
    # TODO: shuffle the rows 0..n-1 and cut them into k parts whose sizes differ by at most 1.
    # Return a list of k pairs (train rows, validation rows). Each part is the validation set once.
    # Hint: np.array_split(rows, k)
    pass


def stratified_kfold(y, k, rng):
    # TODO: the same, but every class is spread evenly: for each class, the numbers of its rows
    # in the k validation sets differ by at most 1.
    pass


def cross_validate(X, y, folds, fit):
    # TODO: for every pair in folds: predict = fit(X_train, y_train), then the mean squared error
    # of predict(X_val). Return the k errors as an array.
    pass


def choose_lambda(X, y, folds, lams):
    # TODO: the mean cross-validation error of fit_ridge for each lambda, on the SAME folds.
    # Return (best lambda, array of all means).
    pass


def one_se_choice(lams, fold_errors):
    # TODO: fold_errors has one row per lambda and one column per fold.
    # Find the lambda with the smallest mean. Its limit is: mean + standard error, where
    # standard error = std(ddof=1) / sqrt(number of folds), from the row of this best lambda.
    # Return the LARGEST lambda whose mean is at most this limit.
    pass


rng = np.random.default_rng(7)
X = rng.normal(size=(40, 15))                       # few examples, many features
y = 5 + 2 * X[:, 0] - X[:, 1] + rng.normal(0, 1.5, 40)
folds = kfold(40, 5, rng)
lams = [0.01, 0.1, 1, 10, 30, 100, 1000]
if folds:
    print("sizes of the validation sets:", [len(v) for _, v in folds])
    result = choose_lambda(X, y, folds, lams)
    if result:
        X_new = rng.normal(size=(5000, 15))
        y_new = 5 + 2 * X_new[:, 0] - X_new[:, 1] + rng.normal(0, 1.5, 5000)
        print("lambda   CV error   error on 5,000 new examples")
        for lam, mean in zip(lams, result[1]):
            print(f"{lam:>6}   {mean:>8.2f}   {np.mean((fit_ridge(X, y, lam)(X_new) - y_new) ** 2):.2f}")
        print("best lambda:", result[0])
        table = [cross_validate(X, y, folds, lambda A, b: fit_ridge(A, b, lam)) for lam in lams]
        print("one-standard-error rule:", one_se_choice(lams, table))
labels = np.array([1] * 6 + [0] * 24)
strat = stratified_kfold(labels, 3, rng)
if strat:
    print("positives per validation set:", [int(labels[v].sum()) for _, v in strat])
'''
M1_TESTS = """import numpy as np
_f = kfold(11, 3, np.random.default_rng(0))
assert _f is not None, 'kfold returns nothing yet'
assert len(_f) == 3 and sorted(len(v) for _, v in _f) == [3, 4, 4], 'three validation sets with 4, 4 and 3 rows'
assert sorted(int(i) for _, v in _f for i in v) == list(range(11)), 'every row is in exactly one validation set'
assert all(sorted([int(i) for i in t] + [int(i) for i in v]) == list(range(11)) for t, v in _f), 'the training rows are ALL the other rows'
assert any(sorted(int(i) for i in v) != list(range(int(min(v)), int(min(v)) + len(v))) for _, v in kfold(30, 3, np.random.default_rng(1))), 'shuffle first'
_y = np.array([0] * 20 + [1] * 5)
_s = stratified_kfold(_y, 5, np.random.default_rng(0))
assert _s is not None, 'stratified_kfold returns nothing yet'
assert [int(_y[v].sum()) for _, v in _s] == [1] * 5 and [len(v) for _, v in _s] == [5] * 5, 'each validation set needs one of the five positives'
assert all(sorted([int(i) for i in t] + [int(i) for i in v]) == list(range(25)) for t, v in _s)
_y3 = np.array(['a', 'b', 'c', 'a'] * 6)
_c = [[int(np.sum(_y3[v] == c)) for _, v in stratified_kfold(_y3, 4, np.random.default_rng(2))] for c in 'abc']
assert all(max(r) - min(r) <= 1 and sum(r) == n for r, n in zip(_c, (12, 6, 6))), 'spread every class evenly, whatever its name'
assert len({tuple(sorted(int(i) for i in stratified_kfold(_y, 5, np.random.default_rng(s))[0][1])) for s in range(6)}) > 1, 'shuffle within each class'"""
M2_TESTS = """import numpy as np
_X, _y = np.arange(6.0).reshape(-1, 1), np.array([1.0, 2.0, 3.0, 4.0, 5.0, 9.0])
_folds = [(np.array([2, 3, 4, 5]), np.array([0, 1])), (np.array([0, 1, 2, 3]), np.array([4, 5]))]
_seen = []
def _fit(X, y):
    _seen.append((X.copy(), y.copy()))
    m = y.mean()
    return lambda Z: np.full(len(Z), m)
_e = cross_validate(_X, _y, _folds, _fit)
assert _e is not None, 'cross_validate returns nothing yet'
assert np.shape(_e) == (2,), 'one error per fold'
assert len(_seen) == 2 and all(len(a) == 4 for a, _ in _seen), 'fit once per fold, with the training rows only'
assert np.allclose(_e, [(4.25 ** 2 + 3.25 ** 2) / 2, (2.5 ** 2 + 6.5 ** 2) / 2]), 'the error must be measured on the VALIDATION rows'"""
M3_TESTS = """import numpy as np
_r = np.random.default_rng(3)
_X = _r.normal(size=(30, 12))
_y = 4 + 2 * _X[:, 0] + _r.normal(0, 1.5, 30)
_rows = np.arange(30)
_folds = [(np.setdiff1d(_rows, _rows[i::5]), _rows[i::5]) for i in range(5)]
_lams = [0.01, 2.5, 12, 1000]
_c = choose_lambda(_X, _y, _folds, _lams)
assert _c is not None, 'choose_lambda returns nothing yet'
_want = [np.mean([np.mean((fit_ridge(_X[t], _y[t], l)(_X[v]) - _y[v]) ** 2) for t, v in _folds]) for l in _lams]
assert np.allclose(_c[1], _want), 'one mean per lambda, in the given order'
assert _c[0] == _lams[int(np.argmin(_want))], 'choose the SMALLEST error, and return the lambda itself, not its position'
_table = [[3, 5, 4], [2, 4, 3], [3, 4, 3.5], [6, 6, 6]]
_o = one_se_choice([0.1, 1, 10, 100], _table)
assert _o is not None, 'one_se_choice returns nothing yet'
assert _o == 10, 'the best mean is 3 with the standard error 0.577, and lambda = 10 with 3.5 is still within the limit'
assert one_se_choice([0.1, 1, 10], [[1, 1, 1], [2, 2, 2], [3, 3, 3]]) == 0.1, 'nothing else is close enough'
assert one_se_choice([10, 1, 0.1], [[3, 4, 3.5], [2, 4, 3], [3, 5, 4]]) == 10, 'the lambdas may come in any order'
assert one_se_choice([1, 2], [[2, 4, 3], [3.7, 3.7, 3.7]]) == 1, 'divide by the root of the number of folds: the limit is 3.577'"""
_ns = {}
_sol = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "07-cross-validation.apply.py"), encoding="utf-8").read()
exec(_sol, _ns)
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)
print(run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("rng = np.random"):]))

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "mf-cross-validation",
    "slug": "07-cross-validation",
    "title": "Cross-Validation",
    "glossary": [
        {"term": "cross-validation", "definition": "Splitting the data several times, so that every example is in the validation part exactly once. Short: CV."},
        {"term": "fold", "definition": "One of the $k$ parts into which the data is cut."},
        {"term": "k-fold cross-validation", "definition": "Cross-validation with $k$ parts: train $k$ times, each time leaving out another part."},
        {"term": "stratified k-fold", "definition": "Every fold has the same share of each class as the whole data."},
        {"term": "leave-one-out", "definition": "Cross-validation with $k = N$: each time, a single example is left out."},
        {"term": "nested cross-validation", "definition": "A cross-validation inside another one: the inner one chooses the settings, and the outer one measures honestly."},
        {"term": "one-standard-error rule", "definition": "Take the simplest model whose error is within one standard error of the best."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "The Festival Week",
                 "content": "Meena's niece has 30 days of data for her new model. As she's learned, she puts six days aside for validation. The result is terrible: the model is off by 25 cups!\n\nThen she looks at the calendar. Three of the six days were a festival. Bad luck. She draws six other days, and the error drops to 5. *Good* luck this time?\n\n\"Which number should I believe?\" she asks. Meena thinks of how she tests recipes with her five neighbours: every evening, four of them help with the cooking, and the fifth one tastes without knowing the recipe. After five evenings, everyone has tasted once, and she takes the average of the five verdicts.\n\nThat's **cross-validation**: everybody gets a turn."},
                {"id": "u-problem", "type": "callout",
                 "data": {"variant": "key-idea", "label": "One split isn't enough when data is scarce",
                          "body": "A single validation set has two weaknesses:\n\n1. **Luck.** With few examples, the score depends on which ones happened to land there (B1.2).\n2. **Waste.** The validation examples are missing in training. With 30 days, that hurts.\n\nWith millions of examples, neither matters, and one split is fine. With hundreds or a few thousand, we want something better."}},
                {"id": "u-def", "type": "callout",
                 "data": {"variant": "definition", "label": "k-fold cross-validation",
                          "body": "This is how **[[k-fold cross-validation]]** works:\n\n1. Shuffle the data, and cut it into $k$ equal parts. Each part is called a [[fold]].\n2. Take part 1 as the validation set, and train on all the others. Note the error $E_1$.\n3. Do the same with part 2, part 3, and so on. Start with a fresh model every time.\n4. The result is the average:\n\n$$\\text{CV} = \\frac1k \\sum_{j=1}^{k} E_j.$$\n\nEvery example is used for validation **exactly once** and for training $k - 1$ times. Common choices are $k = 5$ and $k = 10$."}},
                {"id": "u-table", "type": "comparison", "title": "Five folds, five rounds",
                 "data": {"headers": ["Round", "Part 1", "Part 2", "Part 3", "Part 4", "Part 5", "Error"],
                          "items": [["1", "**validate**", "train", "train", "train", "train", "4"],
                                    ["2", "train", "**validate**", "train", "train", "train", "6"],
                                    ["3", "train", "train", "**validate**", "train", "train", "5"],
                                    ["4", "train", "train", "train", "**validate**", "train", "7"],
                                    ["5", "train", "train", "train", "train", "**validate**", "8"]]}},
                {"id": "u-we", "type": "worked-example", "title": "From five errors to one result",
                 "data": [
                     {"label": "Average", "content": "$\\frac{4 + 6 + 5 + 7 + 8}{5} = 6$. That's the cross-validation error."},
                     {"label": "Spread", "content": "The variance of the five errors is $\\frac{4 + 0 + 1 + 1 + 4}{4} = 2.5$, so the standard deviation is about $1.58$."},
                     {"label": "Margin", "content": "The standard error of the average is $\\frac{1.58}{\\sqrt5} \\approx 0.71$. We report $6.0 \\pm 0.7$."},
                     {"label": "Compare", "content": "With a single split, we'd have reported anything between 4 and 8, depending on luck."}],
                 "meta": {"insight": "Besides a steadier estimate, you get a feeling for how much to trust it."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "You run 5-fold cross-validation. How many models do you train, and which one do you use in the end?",
                 "data": {"options": ["1 model, and that's the one", "5 models, and I use the best of them", "5 models, and then I train a new one on all the data", "25 models"],
                          "answer": "5 models, and then I train a new one on all the data.",
                          "explanation": "The five models only serve to *measure* how well this recipe works. Then you apply the recipe to all the data, because more data gives a better model. The model with the lowest error among the five simply had the easiest validation part."}},
                {"id": "u-viz-luck", "type": "visualizer", "title": "How much does luck change a score?",
                 "data": {"lens": "fit-lab", "visualizerData": {
                     "trueFunction": "2*sin(2*x)", "noise": 0.3, "n": 16, "seed": 1, "degree": {"min": 1, "max": 10, "value": 6}, "showErrorCurve": True,
                     "instructions": "Stay at degree 6 and press **New Sample** ten times. The task is always the same, but the validation error (\"Val MSE\") jumps around, and so does the lowest point of the curve. A decision based on a single small sample is partly a lottery. Averaging over several rounds calms this down."}}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: plan a cross-validation",
                 "data": {"steps": [
                     {"content": "Meena has 100 days of data and uses 4-fold cross-validation."},
                     {"blank": True, "prompt": "Validation days per round: $\\;?$", "format": "numeric", "answer": "25"},
                     {"blank": True, "prompt": "Training days per round: $\\;?$", "format": "numeric", "answer": "75"},
                     {"blank": True, "prompt": "She compares 8 settings. How many models are trained altogether? $\\;?$", "format": "numeric", "answer": "32"}],
                     "explanation": "$4 \\times 8 = 32$. In the end, one more is added: the final model on all 100 days."}},
                {"id": "u-k", "type": "callout",
                 "data": {"variant": "key-idea", "label": "How many folds?",
                          "body": "Every model in the cross-validation sees only the share $\\frac{k-1}{k}$ of the data.\n\n- **Small $k$ (2 or 3):** fast, but the models learn from much less data than the final one. So the estimated error is a bit *too high*.\n- **Large $k$:** almost all the data for training, but many models to train.\n- **$k = 5$ or $10$:** a good compromise that has proven itself in practice.\n\nIf the data is small and training is fast, repeat the whole cross-validation with other random splits, and average again."}},
                {"id": "u-viz-k", "type": "visualizer", "title": "The share of the data that's used for training",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 2, "max": 30, "label": "number of folds k"},
                     "y": {"min": 0, "max": 1.05, "label": "share used for training"},
                     "params": [{"name": "k", "min": 2, "max": 30, "step": 1, "value": 5, "label": "folds (= models to train)"}],
                     "functions": [{"expr": "1 - 1/x", "label": "(k − 1)/k", "color": PURPLE}],
                     "points": [{"x": "k", "y": "1 - 1/k", "label": "your choice", "color": ORANGE}],
                     "instructions": "From 2 to 5 folds, the share rises from 50% to 80%. That's worth it. From 10 to 30 folds, it only rises from 90% to 97%, but you train three times as many models."}}},
                {"id": "u-loo", "type": "callout",
                 "data": {"variant": "definition", "label": "Leave-one-out",
                          "body": "In the extreme case, $k = N$: each time, a **single** example is left out. This is called **[[leave-one-out]]**.\n\nExample: the data is 2, 4, 6, and the \"model\" is the mean of the training data.\n\n- Without 2: the mean of 4 and 6 is 5, with the error $(5 - 2)^2 = 9$.\n- Without 4: the mean is 4, with the error 0.\n- Without 6: the mean is 3, with the error 9.\n\nThe average is **6**. On the training data itself, the error would be only $\\frac{4 + 0 + 4}{3} \\approx 2.67$: too optimistic, because every value helped to compute its own prediction.\n\nLeave-one-out uses the data in the best possible way and involves no luck in the split. But it needs $N$ trainings, so it's mainly for small data sets."}},
                {"id": "u-strat", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Stratified: a fair share for every class",
                          "body": "You have 100 examples, and only 5 of them are positive. With random folds, it easily happens that one fold contains no positive at all. Then the recall can't even be computed there.\n\n**[[stratified k-fold]]** distributes each class evenly: with 5 folds, each gets exactly one of the five positives. For classification, this should be your default."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "You have 150 examples and use 5-fold cross-validation. How many examples are in each validation part?",
                          "format": "numeric", "answer": "30", "tolerance": 0.001,
                          "explanation": "$150 / 5 = 30$. The other 120 are used for training."}},
                {"id": "u-select", "type": "callout",
                 "data": {"variant": "key-idea", "label": "The main use: choosing settings",
                          "body": "Which $\\lambda$? How many neighbours? How deep a tree?\n\n1. Fix the folds **once**, so that all candidates are compared on the same parts.\n2. Compute the CV error for every candidate.\n3. Take the one with the lowest error.\n4. Train it again on all the training data.\n5. Measure it **once** on the test set, which was put aside at the very beginning."}},
                {"id": "u-viz-curve", "type": "visualizer", "title": "Cross-validation error for nine models",
                 "data": {"lens": "loss", "visualizerData": {
                     "labels": [1, 2, 3, 4, 5, 6, 7, 8, 9], "trainLoss": CV_T, "valLoss": CV_V, "xAxisLabel": "complexity of the model"}}},
                {"id": "u-onese", "type": "callout",
                 "data": {"variant": "theorem", "label": "The one-standard-error rule",
                          "body": "In the picture, number 5 has the lowest error ($0.33$), but number 3 is nearly as good ($0.36$). If the standard error is $0.04$, this difference means nothing.\n\nThe **[[one-standard-error rule]]** says: take the **simplest** model whose error is at most one standard error above the best. Here, the limit is $0.33 + 0.04 = 0.37$, so number 3 wins.\n\nIt's a rule of thumb, not a law. The idea: when in doubt, the simpler model is easier to understand and less likely to have been chosen by luck."}},
                {"id": "u-counter", "type": "counterexample", "title": "The winner's score is too good",
                 "meta": {"misconception": "I tried 200 settings with cross-validation. The best one has an error of 4.1, so I report 4.1.",
                          "correction": "Cross-validation makes each single estimate steadier, but the best of 200 is still partly lucky, just like the 50 coin tossers in B1.2. The 4.1 was used for *choosing*, so it can't be used for *reporting*. Measure the winner on untouched test data, or use nested cross-validation."}},
                {"id": "u-pitfall-prep", "type": "pitfall",
                 "meta": {"misconception": "I scale the data and choose the features first, and then I run the cross-validation.",
                          "correction": "Then every validation part has already had a say in the preparation: leakage, $k$ times. **Everything** that learns from data must be repeated inside each round, using only its training part: scaling, filling gaps, choosing features, resampling. In scikit-learn, you pack all these steps into a `Pipeline` and hand that to `cross_val_score` (B6.3)."}},
                {"id": "u-pitfall-iid", "type": "pitfall",
                 "meta": {"misconception": "Cross-validation works for every kind of data.",
                          "correction": "Shuffled folds assume independent examples (B1.2). For several rows per person, keep each person in one fold (*group k-fold*). For data over time, never train on the future. Use growing windows instead: train on January, validate on February; train on January and February, validate on March; and so on."}},
                {"id": "u-table2", "type": "comparison", "title": "Which method when?",
                 "data": {"headers": ["Situation", "Method"],
                          "items": [["Very much data, slow training", "One fixed validation set"],
                                    ["Normal case, regression", "5- or 10-fold"],
                                    ["Classification", "Stratified 5- or 10-fold"],
                                    ["Fewer than about 50 examples", "Leave-one-out, or repeated k-fold"],
                                    ["Several rows per person", "Group k-fold"],
                                    ["Data over time", "Growing windows"]]}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Nested cross-validation, and a shortcut",
                 "content": "**Nested cross-validation.** Suppose the data is too small for a separate test set. Then put one cross-validation inside another:\n\n- The **outer** loop holds back one part, only for measuring.\n- The **inner** loop runs a complete cross-validation on the rest and chooses the settings.\n\nEvery outer part judges a model that was chosen without it. With 5 outer folds, 5 inner folds and 8 settings, that's $5 \\cdot 5 \\cdot 8 = 200$ trainings, plus 5 for the chosen models. The result measures the *whole procedure*, including the choice. The chosen settings may differ from one outer round to the next.\n\n**A shortcut for leave-one-out.** For linear regression with least squares, you don't need $N$ trainings. One fit on all the data is enough:\n\n$$\\text{LOO} = \\frac1N \\sum_i \\left(\\frac{y_i - \\hat y_i}{1 - h_{ii}}\\right)^2,$$\n\nwhere $h_{ii}$ is the $i$-th diagonal entry of the projection matrix $X(X^TX)^{-1}X^T$ (A2.5). For the mean of 2, 4, 6, every $h_{ii} = \\frac13$, so each error is multiplied by $1.5$: $3, 0, 3$, exactly as above.\n\n**How reliable is the margin?** The $k$ errors aren't quite independent, because the training parts overlap. So the standard error from $k$ folds is only a rough guide, and usually a bit too small.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**The everyday tool.** For classical models on tables, 5-fold cross-validation is the standard. `cross_val_score` and `GridSearchCV` in scikit-learn do exactly what you build in the Apply stage.\n\n**Deep learning rarely uses it.** If a single training run takes days, nobody wants to pay for five of them. There, one fixed validation set is usual, and the data is large enough for it.\n\n**Medicine and biology.** With 60 patients, every example is precious. Cross-validation is often the only way, and errors in doing it (such as choosing genes with all the patients first) have led to many results that couldn't be repeated.\n\n**Combining models.** The predictions for the left-out parts are honest predictions for *all* the examples. Stacking trains a second model on them (B4.4).\n\n**Competitions.** Experienced participants trust their own cross-validation more than the public leaderboard."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "A single small validation set depends on luck and wastes data.",
                     "k-fold: k rounds, and every example is in the validation part once. The result is the average.",
                     "The k models are only for measuring. The final model is trained on all the training data.",
                     "k = 5 or 10 is a good default, stratified for classification.",
                     "Leave-one-out is k = N: thorough, but it needs N trainings.",
                     "All preparation steps belong inside the rounds.",
                     "The error of the winner is too good. Report the result on untouched data."],
                     "formulas": ["\\text{CV} = \\frac1k \\sum_{j=1}^{k} E_j",
                                  "\\text{SE} = \\frac{s}{\\sqrt{k}}",
                                  "\\text{training share} = \\frac{k-1}{k}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Summarising five rounds",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 2, "variable": "mean", "answer": "6.0"},
                                      {"atStep": 3, "variable": "variance", "answer": "2.5"}]}},
                {"id": "r-code-spread", "type": "runnable-code", "title": "One split against five folds: who is steadier?",
                 "data": {"code": CODE_SPREAD, "editable": True, "packages": [], "expectedOutput": OUT_SPREAD}},
                {"id": "r-code-select", "type": "runnable-code", "title": "Choose the number of neighbours",
                 "data": {"code": CODE_SELECT, "editable": True, "packages": [], "expectedOutput": OUT_SELECT}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["We run 5-fold cross-validation and get the errors 4, 6, 5, 7 and 8.",
                                    "The average is 6.",
                                    "The model from round 1 is the best, because it has the error 4.",
                                    "We'll use this model from now on."],
                          "errorLine": 2,
                          "explanation": "The five models are practically the same recipe. Round 1 has the smallest error because its validation part was the easiest, not because its model is better. Train a new model on all the data, and expect an error of about 6 from it."}},
                {"id": "r-matching", "type": "matching", "title": "Match the situation to the method",
                 "data": {"left": ["2 million photos, training takes a day", "300 patients, 30 of them ill", "25 experiments", "Sales for the last 4 years", "10 recordings each from 50 speakers"],
                          "right": ["One fixed validation set", "Stratified k-fold", "Leave-one-out", "Growing time windows", "Group k-fold"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "How much data, how expensive, and are the examples independent?"}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "In k-fold CV, how often is each example used for validation?", "back": "Exactly once."},
                     {"front": "What share of the data does each model see in training?", "back": "$\\frac{k-1}{k}$."},
                     {"front": "Which model do you use after the cross-validation?", "back": "A new one, trained on all the training data."},
                     {"front": "Leave-one-out", "back": "$k = N$: $N$ trainings, with one example left out each time."},
                     {"front": "Where does scaling belong?", "back": "Inside every round, learned from its training part."},
                     {"front": "Why fix the folds when comparing settings?", "back": "So that all candidates face the same easy and hard parts."},
                     {"front": "One-standard-error rule", "back": "The simplest model within one standard error of the best."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain to Meena's niece why the average of five rounds is more trustworthy than one validation set of six days.",
                          "minChars": 80,
                          "modelAnswer": "With only six days, a single festival week can ruin the score, or six easy days can make it look great. In five rounds, every day is tested exactly once, so the festival counts, but only as much as its share of the data. The lucky and unlucky rounds balance each other in the average. And from the differences between the rounds, you can see how uncertain the result still is.",
                          "rubric": ["One small set depends on luck", "Every example is tested exactly once", "Averaging balances good and bad luck, or the spread shows the uncertainty"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "One training run takes 3 minutes. You want to compare 20 settings with 10-fold cross-validation. How long does this take? How could you halve the time?",
                 "solution": "$20 \\cdot 10 \\cdot 3 = 600$ minutes, so 10 hours. With 5 folds, it's 5 hours. The rounds are independent of each other, so you can also run them in parallel. Or first try all 20 settings roughly on a single split, and compare only the best few with cross-validation."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "Setting A has the CV error $5.0 \\pm 0.4$, and B has $4.8 \\pm 0.5$. B needs 200 features, and A needs 5. What do you choose?",
                 "solution": "The difference of 0.2 is much smaller than the standard error, so the data doesn't show that B is better. A with 5 features is simpler, cheaper and easier to explain. The one-standard-error rule also says A: $5.0 \\le 4.8 + 0.5$."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "A researcher picks the 20 genes (of 10,000) that differ most between healthy and ill patients. Then she runs a perfect 10-fold cross-validation with these 20 genes and gets 95% accuracy. What do you say?",
                 "solution": "The genes were chosen with *all* the patients, including those who are later left out for validation. With 10,000 genes, some will fit by pure chance, and in the validation patients too. The 95% may be worth nothing. The choice of the genes must be repeated inside each of the 10 rounds, using only its training patients."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "How many models does leave-one-out train for 80 examples?",
                     "answer": "80", "tolerance": 0.001, "hint": "$k = N$."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "The errors of three folds are 2, 3 and 7. What is the cross-validation error?",
                     "answer": "4", "tolerance": 0.001, "hint": "The average."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "Of 100 examples, 20 are positive. How many positives are in each part of a stratified 5-fold split?",
                     "answer": "4", "tolerance": 0.001, "hint": "Distribute the 20 evenly over 5 parts."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "The errors of 9 folds have the standard deviation $1.5$. What is the standard error of their average?",
                     "answer": "0.5", "tolerance": 0.001, "hint": "$\\frac{s}{\\sqrt{k}}$."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "Nested cross-validation with 5 outer folds, 4 inner folds and 10 settings: how many models does the inner search train altogether?",
                     "answer": "200", "tolerance": 0.001, "hint": "Multiply all three."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `loo_error(values)`: leave-one-out for the simplest model, the mean. For each value, predict it with the mean of all the others. Return the mean squared error, rounded to 2 decimals.",
                     "initialCode": "def loo_error(values):\n    # TODO\n    pass\n\nprint(loo_error([2, 4, 6]))",
                     "solution": "def loo_error(values):\n    total, n = sum(values), len(values)\n    return round(sum(((total - v) / (n - 1) - v) ** 2 for v in values) / n, 2)\n\nprint(loo_error([2, 4, 6]))",
                     "expected": "6.0",
                     "tests": "assert loo_error([2, 4, 6]) == 6, 'the value itself must not help to predict itself'\nassert loo_error([5, 5, 5, 5]) == 0\nassert loo_error([0, 10]) == 100\nassert loo_error([1, 1, 4]) == 4.5, 'leave out one position, not all equal values'",
                     "hints": ["The mean of the others is `(total - v) / (n - 1)`."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `growing_windows(n, start, step)` for data over time. Train on the first `start` rows and validate on the next `step` rows; then train on `start + step` rows, and so on. Only use complete validation windows. Return a list of `(train_end, val_end)`: train on rows `0..train_end-1`, validate on `train_end..val_end-1`.",
                     "initialCode": "def growing_windows(n, start, step):\n    # TODO\n    pass\n\nprint(growing_windows(10, 4, 2))",
                     "solution": "def growing_windows(n, start, step):\n    windows = []\n    while start + step <= n:\n        windows.append((start, start + step))\n        start += step\n    return windows\n\nprint(growing_windows(10, 4, 2))",
                     "expected": "[(4, 6), (6, 8), (8, 10)]",
                     "tests": "assert growing_windows(10, 4, 2) == [(4, 6), (6, 8), (8, 10)]\nassert growing_windows(11, 4, 3) == [(4, 7), (7, 10)], 'the last window would be incomplete: leave it out'\nassert growing_windows(5, 5, 1) == []\nassert growing_windows(12, 6, 6) == [(6, 12)]",
                     "hints": ["Use a `while` loop as long as a complete window still fits."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Why is the error from 2-fold cross-validation usually a little too high?",
                     "options": ["Because the data isn't shuffled", "Because each model learns from only half of the data", "Because the validation parts overlap", "Because two is an even number"], "correctAnswer": 1,
                     "explanation": "The final model gets all the data and is usually better than these two."},
                    {"id": "pcon-2", "question": "You compare 6 settings. Should they all use the same folds?",
                     "options": ["No, new folds each time, for more variety", "It doesn't matter", "Only for classification", "Yes, then all face the same examples, and the comparison is fair"], "correctAnswer": 3,
                     "explanation": "Otherwise, one setting may win because it happened to get easier parts."},
                    {"id": "pcon-3", "question": "What does the spread of the $k$ errors tell you?",
                     "options": ["Roughly how uncertain the average is", "Which model you should use", "Whether the target is normally distributed", "Nothing useful"], "correctAnswer": 0,
                     "explanation": "If the errors are very different, a small difference between two settings means little."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? Select all.",
             "options": ["In k-fold cross-validation, every example is in the validation part exactly once", "After cross-validation, you use the model from the best fold", "Scaling must be learned again in every round, from the training part", "Leave-one-out is the fastest kind of cross-validation", "A stratified split keeps the class shares the same in every fold"],
             "correctAnswer": [0, 2, 4],
             "explanation": "The final model is trained anew on all the data, and leave-one-out needs the most trainings."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "You compare 12 settings with 5-fold cross-validation. How many models are trained in the comparison?",
             "correctAnswer": "60", "tolerance": 0.001,
             "explanation": "$12 \\times 5 = 60$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "The cross-validation error of the best of 100 settings is an unbiased estimate for new data.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: it was used for choosing, so it contains the luck of the winner. Use an untouched test set, or nested cross-validation."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "You have 200 examples and use 10-fold cross-validation. How many examples does each model learn from?",
             "correctAnswer": "180", "tolerance": 0.001,
             "explanation": "Nine tenths of 200."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "When is a single, fixed validation set the better choice?",
             "options": ["With 40 examples", "With strongly imbalanced classes", "If you want to know the spread of the error", "With a very large data set and expensive training"], "correctAnswer": 3,
             "explanation": "Then the estimate is precise enough anyway, and $k$ trainings would be too expensive."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "The errors of four folds are 3, 5, 4 and 8. What is the cross-validation error?",
             "correctAnswer": "5", "tolerance": 0.001,
             "explanation": "$\\frac{3 + 5 + 4 + 8}{4} = 5$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "The cross-validation score is excellent, but new data disappoints. What's wrong here?",
             "code": "X = StandardScaler().fit_transform(X)\nX = SelectKBest(k=10).fit_transform(X, y)\nscores = cross_val_score(model, X, y, cv=5)",
             "options": ["`cv` must be 10", "Scaling and feature selection used all rows before the split; put them and the model into a `Pipeline`, and cross-validate that", "`SelectKBest` must come before the scaling", "`cross_val_score` needs the test data"], "correctAnswer": 1,
             "explanation": "Especially the feature selection has already seen the targets of the validation rows."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "The accuracies of five folds are 91%, 90%, 92%, 58% and 91%. What do you do?",
             "options": ["Report the average and move on", "Leave out the fold with 58%", "Look at the fold with 58%: its examples may be special, or something is wrong with the data", "Use 3 folds instead"], "correctAnswer": 2,
             "explanation": "A single fold that stands out often points to a group of unusual cases, sorted data or a mistake. The average would hide it."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for choosing a model with cross-validation.",
             "items": ["Compare all settings with cross-validation on the training data", "Put a test set aside", "Measure once on the test set", "Train the best setting on all the training data"],
             "correctAnswer": [1, 0, 3, 2],
             "explanation": "Test set aside, compare, train again, measure."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"How does k-fold cross-validation work, why use it, and what can go wrong?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Cut the data into k parts, train k times, each time validating on another part, and average the errors; then train the final model on all the data",
                               "It's steadier than one split and uses all the data, which matters most when data is scarce; the price is k trainings",
                               "Typical mistakes: preparation or feature selection outside the rounds, random folds for groups or time series, and reporting the winner's score as the final result"],
             "explanation": "Procedure, purpose, and pitfalls."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**k-fold cross-validation, by hand.** You have only 40 examples but 15 features, and only two of them matter. How strongly should ridge regression restrain the weights?\n\n1. `kfold` and `stratified_kfold`: cut the data into fair parts.\n2. `cross_validate`: the heart of the matter. It works with *any* model that comes as a `fit` function.\n3. `choose_lambda` and `one_se_choice`: find the best $\\lambda$, and then apply the one-standard-error rule. At the end, compare the CV error with the error on 5,000 new examples: does it point to the right area?",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Fair parts", "description": "k folds, with and without classes.", "tests": M1_TESTS},
                {"id": "m2", "title": "Everybody gets a turn", "description": "Cross-validate any model.", "tests": M2_TESTS},
                {"id": "m3", "title": "Choose", "description": "The best lambda, and the cautious one.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
assert abs(2 / (1 - 1 / 3) - 3) < 1e-9
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], _q["id"]

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
