"""
Generates B6.2 "Missing Data" (topics as in Géron Ch. 2, written in our own words).

Run from the repo root:
    python3 scripts/content/practical-ml/b6_2_missing.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "practical-ml", "chapters", "02-missing-data.json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


_ns = {}
_sol = open(os.path.join(HERE, "solutions", "02-missing-data.apply.py"), encoding="utf-8").read()
exec(_sol, _ns)

# Numbers used in the lesson (all checked)
close = lambda a, b, tol=5e-4: abs(a - b) < tol
var = lambda v: sum((x - sum(v) / len(v)) ** 2 for x in v) / len(v)
assert close(0.95**10, 0.599) and close(0.9**3, 0.729) and close(0.9**2, 0.81)
assert var([2, 4, 6, 8]) == 5 and var([2, 4, 6, 8] + [5] * 4) == 2.5 and var([2, 8]) == 9 and var([2, 8, 5]) == 6
INC = [20, 25, 30, 35, 40, 50, 60, 80, 120, 240]
assert sum(INC) / 10 == 70 and sum(INC[:7]) / 7 < 38 and close(sum(INC[:7]) / 7, 37.14, 0.005)

TRACE_CODE = """ages = [30, None, 50, 40, None]
known = [a for a in ages if a is not None]
middle = sorted(known)[len(known) // 2]
missing = [int(a is None) for a in ages]
filled = [middle if a is None else a for a in ages]
rows = list(zip(filled, missing))"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {x: ([list(e) if isinstance(e, tuple) else e for e in q] if isinstance(q, list) else q) for x, q in ns.items() if x != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[4]["vars"]["filled"] == [30, 40, 50, 40, 40]
for step, note in zip(TRACE, ["Five guests. Two didn't tell their age.", "The known values.", "Their median.", "The flag remembers where a gap was.", "Now every place holds a number.", "Two columns for the model: the value, and whether it was guessed."]):
    step["note"] = note

CODE_SHRINK = """import random, statistics as st
random.seed(0)

heat = [random.gauss(0, 1) for _ in range(5000)]
cups = [h + random.gauss(0, 0.6) for h in heat]          # the hotter, the more cups

def relation(a, b):
    ma, mb = st.mean(a), st.mean(b)
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / len(a) / (st.pstdev(a) * st.pstdev(b))

gap = [random.random() < 0.4 for _ in cups]              # 40% of the cups were not written down
known = [(h, c) for h, c, g in zip(heat, cups, gap) if not g]
mean = st.mean(c for _, c in known)
mh = st.mean(h for h, _ in known)
slope = sum((h - mh) * (c - mean) for h, c in known) / sum((h - mh) ** 2 for h, _ in known)
line = lambda h: mean + slope * (h - mh)
spread = st.pstdev([c - line(h) for h, c in known])

print('                      spread of cups   relation with heat')
def show(name, h, c):
    print(f'{name:<21} {st.pstdev(c):>14.2f}   {relation(h, c):>18.2f}')
show('truth', heat, cups)
show('drop the rows', [h for h, _ in known], [c for _, c in known])
show('fill with the mean', heat, [mean if g else c for c, g in zip(cups, gap)])
show('fill from the line', heat, [line(h) if g else c for h, c, g in zip(heat, cups, gap)])
show('line plus chance', heat, [line(h) + random.gauss(0, spread) if g else c for h, c, g in zip(heat, cups, gap)])"""

CODE_WHY = """import random
random.seed(1)

income = [random.lognormvariate(3.5, 0.6) for _ in range(20000)]        # in thousand rupees
mean = lambda v: sum(v) / len(v)
print(f'true mean:                                     {mean(income):.1f}')
print(f'25% missing at random:                         {mean([x for x in income if random.random() > 0.25]):.1f}')
top = sorted(income)[15000]
print(f'the richest 25% prefer not to say:             {mean([x for x in income if x < top]):.1f}')"""

OUT_SHRINK, OUT_WHY = run(CODE_SHRINK), run(CODE_WHY)
print(OUT_SHRINK, OUT_WHY, sep="\n")

APPLY_STARTER = '''import numpy as np


def missing_share(X):
    # TODO: the share of missing values (nan) in each column
    pass


def complete_rows(X):
    # TODO: one boolean per row: True if nothing is missing
    pass


def fit_fill(X, how="median"):
    # TODO: the "median" or the "mean" of each column, ignoring the missing values (np.nanmedian, np.nanmean)
    pass


def fill(X, values):
    # TODO: a copy of X in which each missing value is replaced by the value of its column
    pass


def with_flags(X, values):
    # TODO: the filled columns, followed by one column of 0 and 1 per feature: 1.0 where a value was missing
    pass


def gap_distances(x, train):
    # Given: squared distances from the row x to all the training rows, using only the columns that both know
    # (scaled up, so that rows with few common columns can be compared)
    both = ~np.isnan(train) & ~np.isnan(x)
    total = np.where(both, train - np.where(np.isnan(x), 0, x), 0) ** 2
    shared = both.sum(axis=1)
    return np.where(shared > 0, total.sum(axis=1) * len(x) / np.maximum(shared, 1), np.inf)


def neighbour_fill(train, X, k):
    # TODO: for each missing value: take the k nearest training rows (gap_distances) that KNOW this column,
    # and fill in the mean of their values. Return a new array.
    pass


def regression_fill(train, X, rounds=10):
    # TODO: 1. A = train and B = X, both filled with the column means of train
    #       2. repeat "rounds" times, for each column j:
    #          - linear regression (with intercept) that predicts column j from all the others,
    #            fitted on the rows of A where column j is really known in train
    #          - replace the guessed values of column j in A and in B by the new predictions
    # Return B. Values that were known must never change.
    pass


def days(n, rng):
    # four related columns: heat, cups, sugar and rubbish
    heat = rng.normal(0, 1, n)
    cups = 0.9 * heat + rng.normal(0, 0.4, n)
    return np.column_stack([heat, cups, 0.9 * cups + rng.normal(0, 0.3, n), 0.7 * cups - 0.5 * heat + rng.normal(0, 0.3, n)])


rng = np.random.default_rng(0)
train, truth = days(400, rng), days(400, rng)
holes = lambda M: np.where(rng.random(M.shape) < 0.2, np.nan, M)
A, X = holes(train), holes(truth)
if missing_share(A) is not None:
    print("missing per column:", missing_share(A).round(2), "  complete rows:", np.mean(complete_rows(A)).round(2))
    error = lambda filled: np.sqrt(np.mean((filled - truth)[np.isnan(X)] ** 2)).round(2)
    print("how far off are the filled values?")
    print("  mean:               ", error(fill(X, fit_fill(A, "mean"))))
    if neighbour_fill(A, X[:1], 3) is not None:
        print("  10 nearest rows:    ", error(neighbour_fill(A, X, 10)))
    if regression_fill(A, X[:1], 1) is not None:
        print("  regression, 10 rounds:", error(regression_fill(A, X)))

    # second question: here, the gap itself says something. People with high incomes often don't answer.
    income = np.exp(rng.normal(3.5, 0.6, (2000, 1)))
    spends = 5 + 0.5 * income[:, 0] + rng.normal(0, 3, 2000)
    asked = np.where(rng.random((2000, 1)) < np.clip((income - 20) / 80, 0, 0.9), np.nan, income)
    a, b, v = asked[:1000], asked[1000:], fit_fill(asked[:1000])

    def regression_error(P, Q):
        P, Q = np.column_stack([np.ones(1000), P]), np.column_stack([np.ones(1000), Q])
        return np.sqrt(np.mean((Q @ np.linalg.lstsq(P, spends[:1000], rcond=None)[0] - spends[1000:]) ** 2)).round(1)
    print("predicting the spending: median only", regression_error(fill(a, v), fill(b, v)), "  with flags", regression_error(with_flags(a, v), with_flags(b, v)))
'''
M1_TESTS = """import numpy as np
_n = np.nan
_X = np.array([[1, 10, _n], [3, _n, 5], [100, 30, 7], [_n, 40, 9]], dtype=float)
assert missing_share(_X) is not None, 'missing_share returns nothing yet'
assert np.allclose(missing_share(_X), [0.25] * 3)
assert complete_rows(_X) is not None, 'complete_rows returns nothing yet'
assert list(complete_rows(_X)) == [False, False, True, False]
assert fit_fill(_X) is not None, 'fit_fill returns nothing yet'
assert np.allclose(fit_fill(_X), [3, 30, 7]) and np.allclose(fit_fill(_X, 'mean'), [104 / 3, 80 / 3, 7]), 'per column, ignoring the gaps'
_c = _X.copy()
_f = fill(_X, np.array([3.0, 30, 7]))
assert _f is not None, 'fill returns nothing yet'
assert np.allclose(_f, [[1, 10, 7], [3, 30, 5], [100, 30, 7], [3, 40, 9]]) and np.array_equal(_X, _c, equal_nan=True), 'fill the gaps in a copy, and leave the original alone'
_g = with_flags(_X, np.array([3.0, 30, 7]))
assert _g is not None, 'with_flags returns nothing yet'
assert _g.shape == (4, 6) and np.allclose(_g[:, :3], _f) and np.allclose(_g[:, 3:], [[0, 0, 1], [0, 1, 0], [0, 0, 0], [1, 0, 0]])"""
M2_TESTS = """import numpy as np
_n = np.nan
_T = np.array([[0, 10, 1], [1, 20, 1], [2, _n, 1], [9, 90, 1], [_n, 50, 8]], dtype=float)
_X = np.array([[1.8, _n, 1], [5, 5, 5]], dtype=float)
_r = neighbour_fill(_T, _X, 2)
assert _r is not None, 'neighbour_fill returns nothing yet'
assert np.allclose(_r, [[1.8, 15, 1], [5, 5, 5]]), 'the nearest row (2, ?, 1) does not know this column, so ask the next two: 20 and 10'
assert np.isnan(_X[0, 1]), 'work on a copy'
assert np.allclose(neighbour_fill(_T, _X, 1)[0, 1], 20)
_r = neighbour_fill(_T, np.array([[_n, 88, _n]]), 1)
assert np.allclose(_r, [[9, 88, 1]]), 'several gaps in one row'"""
M3_TESTS = """import numpy as np
_n = np.nan
_g = np.random.default_rng(0)
_a = _g.normal(size=300)
_b = 2 * _a + 1
_T = np.column_stack([_a, _b, _g.normal(size=300)])
_T[::5, 1] = _n
_X = np.array([[4.0, _n, 0.3], [-1, 7, _n], [2, 5, 1]])
_r = regression_fill(_T, _X, 3)
assert _r is not None, 'regression_fill returns nothing yet'
assert abs(_r[0, 1] - 9) < 1e-6, 'column 1 is always 2 * column 0 + 1'
assert _r[1, 0] == -1 and _r[1, 1] == 7 and np.allclose(_r[2], [2, 5, 1]), 'known values must not change'
_c = np.column_stack([_a, 3 * _a + 2 + _g.normal(0, 0.3, 300), -_a + _g.normal(0, 0.3, 300)])
_t = _c.copy()
_t[_g.random(_c.shape) < 0.25] = _n
_h = _t[200:]
_e = lambda r: np.sqrt(np.mean((regression_fill(_t[:200], _h, r) - _c[200:])[np.isnan(_h) & (np.isnan(_h).sum(axis=1) < 3)[:, None]] ** 2))
assert _e(20) < 0.6 * _e(1), 'several rounds must improve the filled values: use the new guesses for the next column'"""
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, dict(_ns))
_demo = run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("def days"):])
print(_demo)

HX = [-2, -1.6, -1.1, -0.7, -0.3, 0.1, 0.5, 0.9, 1.4, 1.9]
HY = [-1.7, -1.8, -0.8, -0.9, -0.1, 0.0, 0.7, 0.6, 1.3, 1.9]
GAPS = [-1.8, -1.3, 1.1, 1.7]
_ind = lambda v: f"(1 + (c - {v})/abs(c - {v}))/2"
OBS = "((" + " + ".join(f"{v}*{_ind(v)}" for v in INC) + ")/(" + " + ".join(_ind(v) for v in INC) + "))"
chapter = {
    "id": "pm-missing-data",
    "slug": "02-missing-data",
    "title": "Missing Data",
    "glossary": [
        {"term": "imputation", "definition": "Filling gaps with sensible guesses."},
        {"term": "missing completely at random", "definition": "The gaps have nothing to do with anything, as if a coin had decided. Short: MCAR."},
        {"term": "missing at random", "definition": "The gaps depend only on things that we know, for example the weekday. Short: MAR."},
        {"term": "missing not at random", "definition": "The gaps depend on the missing value itself. Short: MNAR. The most dangerous case."},
        {"term": "indicator feature", "definition": "An extra column with 1 where a value was missing, and 0 otherwise. Also called a flag."},
        {"term": "complete-case analysis", "definition": "Using only the rows in which nothing is missing."},
    ],
    "stages": {
        "understand": {"blocks": [
            {"id": "u-story", "type": "story", "title": "The Empty Boxes",
             "content": "The new notebook has a column for everything: temperature, cups, sugar, waiting time. After a month, Meena's niece looks at it. Every fifth box is empty.\n\n\"I'll simply throw away all the rows with a gap,\" she says. Afterwards, fewer than half of the days are left.\n\n\"Wait,\" says Meena. \"*Why* are they empty?\" She runs her finger down the column with the waiting time. \"Here it was the helper's day off. That's just chance. But here, and here, and here... these were the festival days. We had so much to do that nobody had time to write.\"\n\nThe niece goes pale. \"So the longest waiting times are missing. If I calculate the mean of the rest, it looks as if we were always quick!\"\n\n\"An empty box isn't *nothing*,\" says Meena. \"Sometimes it's the loudest message on the whole page.\""},
            {"id": "u-types", "type": "callout", "data": {"variant": "definition", "label": "First ask: why is it missing?",
             "body": "**[[missing completely at random]]** (MCAR): a coffee stain on the page. The gaps have nothing to do with anything. The rest is a fair sample, only smaller.\n\n**[[missing at random]]** (MAR): on Sundays, the cousin forgets to write down the sugar. The gaps depend on something that we *know* (the weekday). So we can take it into account.\n\n**[[missing not at random]]** (MNAR): on festival days, the waiting time is missing *because it was so long*. The gap depends on the missing value itself. No trick can repair this from the data alone.\n\nThe names are unfortunate, but the difference is very important. And you can't compute which case you have. You have to **ask the people** who collected the data."}},
            {"id": "u-viz-mnar", "type": "visualizer", "title": "Those who earn more prefer not to say",
             "data": {"lens": "function-plot", "visualizerData": {
                 "x": {"min": 0, "max": 250, "label": "monthly income in thousand rupees"}, "y": {"min": 0, "max": 2, "label": " "},
                 "params": [{"name": "c", "min": 32.5, "max": 252.5, "step": 10, "value": 252.5, "label": "everybody above this income doesn't answer"}],
                 "functions": [{"expr": "0.6", "label": "ten people", "color": GREY, "dashed": True}],
                 "points": [{"x": str(v), "y": "0.6", "label": str(v), "color": GREY} for v in INC] + [{"x": "70", "y": "1.4", "label": "true mean", "color": PURPLE}, {"x": OBS, "y": "1.4", "label": "mean of the answers", "color": ORANGE}],
                 "instructions": "Below, you see ten people. Above, the true mean (purple, 70) and the mean of those who answer (orange). Move the slider down: with every rich person who keeps silent, the orange point moves further to the left. At $72.5$, it's only 37, about half of the truth. The table itself shows nothing suspicious, apart from three empty boxes!"}}},
            {"id": "u-drop", "type": "callout", "data": {"variant": "key-idea", "label": "Throwing away: easy, but expensive",
             "body": "**Drop rows** ([[complete-case analysis]]): fine if only a few rows are affected (say, below 5%) *and* the gaps are pure chance. Otherwise, you lose a lot of data and often distort it.\n\nIt adds up faster than you'd think: 10 columns with only 5% gaps each, and the share of complete rows is $0.95^{10} \\approx 60\\%$. You'd throw away 40% of your work!\n\n**Drop columns:** sensible if nearly everything is missing (over 60 to 80%) and the column isn't important. But first look at whether the *gap itself* tells you something.\n\nAnd one thing you may never drop: rows with a missing **target** can't be used for training, but don't invent the target either."}},
            {"id": "u-viz-rows", "type": "visualizer", "title": "How many complete rows are left?",
             "data": {"lens": "function-plot", "visualizerData": {
                 "x": {"min": 1, "max": 50, "label": "number of columns"}, "y": {"min": 0, "max": 1.05, "label": "share of complete rows"},
                 "params": [{"name": "p", "min": 0.01, "max": 0.3, "step": 0.01, "value": 0.05, "label": "gaps per column"}, {"name": "n", "min": 1, "max": 50, "step": 1, "value": 10, "label": "columns"}],
                 "functions": [{"expr": "(1 - p)^x", "label": "rows without any gap", "color": PURPLE}], "points": [{"x": "n", "y": "(1 - p)^n", "label": "you", "color": ORANGE}],
                 "instructions": "This assumes that the gaps are independent. With 5% gaps and 10 columns, 60% of the rows are left, and with 50 columns only 8%. Move the gaps to 20%: with 10 columns, only one row in ten survives."}}},
            {"id": "u-fill", "type": "callout", "data": {"variant": "definition", "label": "Simple guesses",
             "body": "Filling gaps is called **[[imputation]]**. The simplest way, column by column:\n\n- **Mean** or, better with outliers, **median** for numbers.\n- **Most frequent value**, or a category of its own called \"unknown\", for categories.\n- For time series: the **last known value**. (Never a later one: that would be a look into the future!)\n- A **fixed value** if the gap has a clear meaning: \"number of children: empty\" may really mean 0.\n\nBe careful with secret codes: 999, −1, \"n/a\", or 1 January 1900 are often gaps in disguise (B5.5). Find them before you compute a mean."}},
            {"id": "u-we", "type": "worked-example", "title": "What the mean does to a column", "data": [
                {"label": "Known", "content": "Four values: 2, 4, 6 and 8. The mean is 5, and the variance $\\frac{9 + 1 + 1 + 9}{4} = 5$."},
                {"label": "Four gaps", "content": "We fill each one with the mean, 5."},
                {"label": "New mean", "content": "Still 5. Good."},
                {"label": "New variance", "content": "$\\frac{9 + 1 + 1 + 9 + 0 + 0 + 0 + 0}{8} = 2.5$. Only half!"}],
             "meta": {"insight": "The mean stays right, but the column looks much calmer than it is. Relationships with other columns get weaker, too."}},
            {"id": "u-viz-line", "type": "visualizer", "title": "Fill with the mean, or from the relationship?",
             "data": {"lens": "function-plot", "visualizerData": {
                 "x": {"min": -2.5, "max": 2.5, "label": "heat"}, "y": {"min": -2.5, "max": 2.5, "label": "cups"},
                 "params": [{"name": "t", "min": 0, "max": 1, "step": 0.1, "value": 0, "label": "0 = mean of the cups, 1 = from the line"}],
                 "functions": [{"expr": "t*0.92*x", "label": "the rule for filling", "color": GREY, "dashed": True}],
                 "points": [{"x": str(a), "y": str(b), "label": "known", "color": PURPLE} for a, b in zip(HX, HY)] + [{"x": str(a), "y": f"t*{0.92 * a:.3f}", "label": "filled", "color": ORANGE} for a in GAPS],
                 "instructions": "On four days, the cups are missing, but the heat is known (orange). With the mean, they all land at 0, even on the hottest and the coldest day: that contradicts everything the other days say. Move the slider to 1: now each gap is filled with what fits its heat."}}},
            {"id": "u-smart", "type": "callout", "data": {"variant": "definition", "label": "Better guesses: ask the other columns",
             "body": "If columns are related, use that:\n\n- **Neighbours:** find the 5 or 10 most similar rows that know the value, and take their mean (kNN, B3.1). In scikit-learn: `KNNImputer`. Scale the columns first!\n- **Regression:** predict the missing column from all the others. Since these can have gaps as well, go round several times: fill roughly, improve column 1, then column 2, and so on, until hardly anything changes. In scikit-learn: `IterativeImputer`. (It reminds you of EM, B5.2, and rightly so.)\n\nThis helps only if there *is* a relationship. With unrelated columns, the median is just as good, and much simpler."}},
            {"id": "u-flag", "type": "callout", "data": {"variant": "key-idea", "label": "Remember that there was a gap",
             "body": "After filling, nobody can see any more which values are real. So add an **[[indicator feature]]**: a column with 1 for \"was missing\" and 0 for \"was known\".\n\nNow the model can learn: \"if the income is missing, the person usually spends *more*\". That's often the only way to use the message of the gap in the MNAR case.\n\nIn scikit-learn, one word is enough: `SimpleImputer(add_indicator=True)`. A good standard recipe: **median + indicator**.\n\nGradient boosting libraries (B4.3) can do without filling: at each question, they learn to which side the gaps should go. So leave the gaps in there, and try it out first."}},
            {"id": "u-fillstep", "type": "fill-step", "title": "Your turn: fill a gap", "data": {"steps": [
                {"content": "A column holds 2, ?, 4, 9."},
                {"blank": True, "prompt": "Filled with the mean, the gap becomes $\\;?$", "format": "numeric", "answer": "5", "tolerance": 0.001},
                {"blank": True, "prompt": "Filled with the median, it becomes $\\;?$", "format": "numeric", "answer": "4", "tolerance": 0.001},
                {"blank": True, "prompt": "The indicator for this row is $\\;?$", "format": "numeric", "answer": "1"}], "explanation": "Mean: $\\frac{15}{3} = 5$. Median of 2, 4, 9: 4. And the 1 says: this value was guessed."}},
            {"id": "u-prediction", "type": "prediction-prompt", "content": "In which data do you compute the median for filling?",
             "data": {"options": ["In all the data together", "Separately in training and test data", "Only in the training data", "Only in the test data"], "answer": "Only in the training data.",
                      "explanation": "The median is learned from data, exactly like the mean for scaling (B6.1). Learn it in training, and use the same number for the test data and later in the app. There, a single customer may come along: his own median would be meaningless."}},
            {"id": "u-table", "type": "comparison", "title": "Which remedy, and when?", "data": {"headers": ["", "Good if", "Danger"], "items": [
                ["Drop rows", "few gaps, pure chance", "loses data, distorts"], ["Median", "a quick start, unrelated columns", "less spread, weaker relationships"], ["Median + indicator", "the gap has a meaning", "more columns"],
                ["Neighbours", "similar rows exist", "slow with much data"], ["Regression in rounds", "related columns", "too smooth, can run off"], ["Leave it to the model", "boosted trees", "not every model can do it"]]}},
            {"id": "u-counter", "type": "counterexample", "title": "The best filling isn't always the best model",
             "meta": {"misconception": "The more accurately I guess the missing values, the better my predictions will be.",
                      "correction": "Often, but not always. If the gap itself carries the message, a perfect guess *hides* this message. A simple median with an indicator can then be better than the cleverest method. And with only a few gaps, you usually can't measure any difference at all. So treat the filling as a knob like any other: compare the variants by the validation error of the *whole* chain, and take the simplest one that's equally good."}},
            {"id": "u-qc", "type": "quick-check", "data": {"question": "A column holds 4, ?, 8, 12. Which value does filling with the mean give?", "format": "numeric", "answer": "8", "tolerance": 0.001, "explanation": "$\\frac{4 + 8 + 12}{3} = 8$. Divide by the number of *known* values."}},
            {"id": "u-pitfall-target", "type": "pitfall",
             "meta": {"misconception": "For filling, I use all the columns I have, including the target. Then the guesses are better.",
                      "correction": "They are, but only in training. For a new customer, you don't know the target: it's what you want to predict! The model gets used to values that contain the solution, and in real use, it fails. So never use the target to fill features. (In statistics, when you want to *explain* and not to predict, there are good reasons to do it differently.)"}},
            {"id": "u-pitfall-certain", "type": "pitfall",
             "meta": {"misconception": "After filling, I have 1,000 complete rows. So my results are as certain as with 1,000 real ones.",
                      "correction": "A guessed value isn't a measured one. If you compute error bars or tests as if nothing had been missing, they're too narrow. *Multiple imputation* solves this: fill the gaps several times, each time with a little chance, do the calculation for each version, and look at how much the results vary. For pure prediction, it's usually not necessary, but for scientific statements, it is."}},
            {"id": "u-deeper", "type": "go-deeper", "title": "What can be proven, and what can't",
             "content": "**MCAR** can partly be checked: train a classifier that predicts from the other columns whether a value is missing. If it's better than chance, the gaps aren't pure chance. That's a five-minute test, and well worth it.\n\n**MAR or MNAR** can't be distinguished with the data alone: the decisive information is exactly what's missing. Here, only knowledge about how the data came about helps, or asking some of the silent people again.\n\n**Likelihood instead of filling.** Under MAR, you can estimate a model directly from the incomplete data with EM (B5.2). No value has to be invented. Regression in rounds is a simple relative of this.\n\n**With chance or without?** Filling from the line gives the *most probable* value. All the filled points lie exactly on the line, so the relationship looks stronger than it is. If you want to describe the *distribution* correctly, add a random deviation. For the best single prediction, leave it out.\n\n**Plan for it.** In real use, a value that was always there in training can suddenly be missing: a sensor fails, a form gets a new field. Decide in advance what your program should do then, and count the gaps per day. A sudden jump is an alarm (B5.5).\n\nDonald Rubin introduced the three types in 1976.",
             "data": {"level": "advanced"}},
            {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
             "content": "**The planes that came back.** In the Second World War, the bullet holes on returning planes were counted, to find out where more armour was needed. The statistician Abraham Wald advised: put it where there are *no* holes. The planes that were hit there didn't come back. The missing data was the message.\n\n**Hospitals.** A certain blood test is ordered only if the doctor suspects something. The mere fact that it was *done* can predict more than its result. Models learn this quickly, and fail in a hospital with other habits.\n\n**Loans.** You only know who paid back among those who *got* a loan. Nothing is known about the rejected ones. A model trained on this data learns a distorted world.\n\n**Reviews.** Those who are delighted or furious write. The satisfied majority is silent.\n\n**Recommendations.** A film service knows only a few of the millions of possible ratings, and people mostly rate what they chose themselves. Filling the gaps of this giant table *is* the task here.\n\n**Sensors.** They like to fail exactly when it gets interesting: in extreme heat, with strong vibrations, just before the breakdown."},
            {"id": "u-summary", "type": "summary", "data": {"points": ["First ask why a value is missing. The gap can be the message.", "Pure chance is harmless. If the gap depends on the missing value itself, it's dangerous.", "Dropping rows is only fine with few, random gaps.", "The mean and the median are simple, but they shrink the spread and weaken relationships.",
                "Neighbours and regression use the other columns.", "An indicator tells the model where a value was guessed.", "Learn the filling from the training data only, and never use the target."],
                "formulas": ["(1 - p)^d", "\\bar x = \\frac{\\text{sum of known}}{\\text{number of known}}", "m = 1 \\text{ if missing}"]}},
        ]},
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Median plus indicator", "data": {"code": TRACE_CODE, "trace": TRACE, "predict": [{"atStep": 2, "variable": "middle", "answer": "40"}, {"atStep": 3, "variable": "missing", "answer": "[0, 1, 0, 0, 1]"}]}},
                {"id": "r-code-shrink", "type": "runnable-code", "title": "What filling does to spread and relationships", "data": {"code": CODE_SHRINK, "editable": True, "packages": [], "expectedOutput": OUT_SHRINK}},
                {"id": "r-code-why", "type": "runnable-code", "title": "The same number of gaps, two different worlds", "data": {"code": CODE_WHY, "editable": True, "packages": [], "expectedOutput": OUT_WHY}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw", "data": {"mode": "math", "lines": ["In our survey, 30% didn't answer the question about their debts.", "We compute the mean of the other 70%.", "70% is a large sample, so this mean is reliable for everybody.", "We report: on average, people have few debts."],
                    "errorLine": 2, "explanation": "The size doesn't help if the silent ones are different. People with many debts are probably less willing to answer. The mean only describes those who answered."}},
                {"id": "r-matching", "type": "matching", "title": "Match the case to the kind of gap or remedy", "data": {
                    "left": ["A page got wet, at random", "On Sundays, the sugar isn't written down", "Long waiting times aren't written down", "\"Number of children\" empty means 0", "The values 999 in the age column"],
                    "right": ["Missing completely at random", "Missing at random (weekday known)", "Missing not at random", "Fill with a fixed value", "Gaps in disguise"], "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]], "explanation": "The question \"why?\" comes before the question \"how do I fill it?\"."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall", "data": {"shuffle": True, "cards": [
                    {"front": "MCAR", "back": "The gaps are pure chance."}, {"front": "MAR", "back": "The gaps depend only on things we know."}, {"front": "MNAR", "back": "The gaps depend on the missing value itself."},
                    {"front": "What does filling with the mean destroy?", "back": "Spread and relationships."}, {"front": "What's an indicator feature?", "back": "A column that says whether the value was missing."},
                    {"front": "Where does the median for filling come from?", "back": "From the training data."}, {"front": "A good standard recipe", "back": "Median plus indicator."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back", "data": {"prompt": "In 2–4 sentences, explain why the mean waiting time from Meena's notebook was wrong, although each number in it was right.", "minChars": 80,
                    "modelAnswer": "On the busiest days, nobody had time to write down the waiting time. So exactly the longest times were missing, and the notebook contained mainly quiet days. The mean of these is correct for the quiet days, but not for all of them. No calculation with the written numbers can show that; one has to know why the boxes are empty.",
                    "rubric": ["The long times are missing systematically", "The rest isn't a fair sample", "You have to know the reason for the gaps"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator", "instruction": "A table has 20 columns with 3% independent gaps each, and 5,000 rows. How many complete rows are left? How many *values* are missing in total?",
                 "solution": "$0.97^{20} \\approx 0.544$, so about 2,720 rows. In total, $20 \\cdot 5000 \\cdot 0.03 = 3{,}000$ of the 100,000 values are missing: only 3%! By dropping rows, you'd throw away 46% of the rows, and with them more than 42,000 perfectly good values. Filling is clearly the better way here."},
                {"id": "r-p2", "iconName": "help", "instruction": "In an app, \"last login\" is empty for 12% of the users. What could that mean? How would you turn it into features?",
                 "solution": "Probably these users have *never* logged in again since they registered. That's no measurement error, but very important information, for example for the question of who'll leave. Possible features: \"has ever logged in\" (0 or 1), and \"days since the last login\", where the empty ones get the days since registration (or a large fixed value). Filling with the median would be nonsense: it would turn the most inactive users into average ones. First ask the developers whether the reason is right; it could also be an old version of the app that didn't store it."},
                {"id": "r-p3", "iconName": "calculator", "instruction": "Known pairs (heat, cups): $(20, 30)$, $(25, 40)$, $(30, 50)$. On a day with 35 degrees, the cups are missing. Fill the gap with the mean, with the nearest neighbour, and with the line. Which value would you believe?",
                 "solution": "Mean: 40. Nearest neighbour (30 degrees): 50. Line: each degree brings 2 cups, so $50 + 2 \\cdot 5 = 60$. The line fits the pattern best. But careful: 35 degrees lies outside the known range. Perhaps nobody drinks hot chai at 35 degrees any more. The neighbour stays on the safe side, and the mean ignores the heat completely."},
            ],
        },
        "practice": {"tabs": {
            "math": {"questions": [
                {"id": "pm-1", "type": "math-numerical", "question": "Three columns have 10% independent gaps each. What share of the rows is complete? (3 decimals)", "answer": "0.729", "tolerance": 0.001, "hint": "$0.9^3$"},
                {"id": "pm-2", "type": "math-numerical", "question": "A column holds 3, ?, 7. What does filling with the mean give?", "answer": "5", "tolerance": 0.001, "hint": "Only two values are known."},
                {"id": "pm-3", "type": "math-numerical", "question": "The known values 2 and 8 have the variance 9. One gap is filled with the mean 5. What's the variance of the three values (divide by 3)?", "answer": "6", "tolerance": 0.001, "hint": "$\\frac{9 + 9 + 0}{3}$"},
                {"id": "pm-4", "type": "math-numerical", "question": "The three nearest rows have the values 10, 20 and 60 in the missing column. What does kNN filling give?", "answer": "30", "tolerance": 0.001, "hint": "The mean."},
                {"id": "pm-5", "type": "math-numerical", "question": "30 of 200 values are missing. How much is that in percent?", "answer": "15", "tolerance": 0.001, "hint": "$\\frac{30}{200}$"},
            ]},
            "coding": {"questions": [
                {"id": "pc-1", "type": "code-completion", "instruction": "Write `fill_median(train, new)`: gaps are `None`. Fill the gaps in `new` with the median of the known values in `train`. Return a list of pairs `(value, flag)`, with the flag 1 where a gap was filled.",
                 "initialCode": "from statistics import median\n\ndef fill_median(train, new):\n    # TODO\n    pass\n\nprint(fill_median([10, None, 30, 20], [None, 5]))",
                 "solution": "from statistics import median\n\ndef fill_median(train, new):\n    middle = median(v for v in train if v is not None)\n    return [(middle, 1) if v is None else (v, 0) for v in new]\n\nprint(fill_median([10, None, 30, 20], [None, 5]))", "expected": "[(20, 1), (5, 0)]",
                 "tests": "assert fill_median([10, None, 30, 20], [None, 5]) == [(20, 1), (5, 0)]\nassert fill_median([1, 2, None, 90], [None, 1000, 0]) == [(2, 1), (1000, 0), (0, 0)], 'use the training median. And 0 is a value, not a gap'\nassert fill_median([4, 8], [None]) == [(6, 1)]", "hints": ["Test with `is None`, and not with `if not v`: otherwise 0 counts as a gap."]},
                {"id": "pc-2", "type": "code-completion", "instruction": "Write `carry_forward(values)`: for a time series, replace each gap (`None`) by the last known value before it. Gaps at the very beginning stay `None`.",
                 "initialCode": "def carry_forward(values):\n    # TODO\n    pass\n\nprint(carry_forward([None, 3, None, None, 7, None]))",
                 "solution": "def carry_forward(values):\n    result, last = [], None\n    for v in values:\n        if v is not None:\n            last = v\n        result.append(last)\n    return result\n\nprint(carry_forward([None, 3, None, None, 7, None]))", "expected": "[None, 3, 3, 3, 7, 7]",
                 "tests": "assert carry_forward([None, 3, None, None, 7, None]) == [None, 3, 3, 3, 7, 7]\nassert carry_forward([5, 0, None]) == [5, 0, 0], '0 is a real value'\nassert carry_forward([None, None]) == [None, None], 'never look into the future'", "hints": ["Keep the last known value in a variable."]},
            ]},
            "concept": {"questions": [
                {"id": "pcon-1", "question": "Which gaps are the most dangerous?", "options": ["Those that are pure chance", "Those that depend on the weekday, which we know", "Those that depend on the missing value itself", "Those in the last row"], "correctAnswer": 2, "explanation": "Then the visible data gives a distorted picture, and the data itself doesn't show it."},
                {"id": "pcon-2", "question": "Two columns have nothing to do with each other or with the rest. What do you fill their gaps with?", "options": ["The median: a more complicated method brings nothing", "Regression in ten rounds", "A neural network", "The target"], "correctAnswer": 0, "explanation": "Without relationships, there's nothing to learn from the other columns."},
                {"id": "pcon-3", "question": "Your boosting library accepts gaps directly. What's a sensible first attempt?", "options": ["Fill everything with 0", "Delete all the rows with gaps", "Fill with the mean of all the data", "Leave the gaps in, and compare with median + indicator on the validation data"], "correctAnswer": 3, "explanation": "The trees can then use the gap as information themselves."},
            ]},
        }},
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory", "question": "Which statements are true? Select all.", "options": ["Filling with the mean reduces the spread of the column", "Gaps are always pure chance", "An indicator tells the model where a value was missing", "The target may be used to fill gaps in the features", "The median for filling comes from the training data"], "correctAnswer": [0, 2, 4], "explanation": "Gaps often have a reason, and the target isn't known for new cases."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical", "question": "A column holds 1, 3, ?, 4, 100. What does filling with the median give?", "correctAnswer": "3.5", "tolerance": 0.001, "explanation": "The median of 1, 3, 4, 100 is $\\frac{3 + 4}{2} = 3.5$. The mean would be 27."},
            {"id": "q3", "type": "true-false", "dimension": "Theory", "question": "With enough rows, it doesn't matter why values are missing.", "options": ["True", "False"], "correctAnswer": 1, "explanation": "False: if the gaps depend on the missing value itself, even a million rows give a wrong mean."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical", "question": "Two columns have 10% independent gaps each. What share of the rows is complete?", "correctAnswer": "0.81", "tolerance": 0.001, "explanation": "$0.9 \\cdot 0.9 = 0.81$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition", "question": "Why is an indicator feature useful?", "options": ["It restores the missing value", "It makes the table smaller", "It replaces the scaling", "The model can learn that the gap itself means something"], "correctAnswer": 3, "explanation": "For example: those who hide their income often earn a lot."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical", "question": "In the data, cups $= 2 \\cdot$ heat $+ 1$ holds. For the heat 4, the cups are missing. What does regression filling give?", "correctAnswer": "9", "tolerance": 0.001, "explanation": "$2 \\cdot 4 + 1 = 9$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding", "question": "The model is excellent in the test, but poor in real use. What's wrong with the filling?", "code": "table = np.column_stack([X, y])\nfilled = IterativeImputer().fit_transform(table)\nX = filled[:, :-1]",
             "options": ["`IterativeImputer` can't handle numbers", "The target `y` was used for filling, and also the test rows; in real use, both are missing", "`column_stack` must be `row_stack`", "The last column must be kept"], "correctAnswer": 1, "explanation": "Fit the imputer on the features of the training data only."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical", "question": "A classifier can predict with 85% accuracy from the other columns *whether* the income is missing (guessing: 60%). What follows?", "options": ["The gaps are pure chance", "The income must be deleted", "The gaps are not completely random; dropping the rows would distort the data", "The classifier has a bug"], "correctAnswer": 2, "explanation": "So use the related columns for filling, and add an indicator."},
            {"id": "q9", "type": "ordering", "dimension": "Practical", "question": "Order the steps with missing data.", "items": ["Learn the filling from the training data", "Find gaps in disguise, such as 999 or \"n/a\"", "Compare variants by the validation error", "Ask why the values are missing"], "correctAnswer": [1, 3, 0, 2], "explanation": "Find them, understand them, fill them, compare."},
            {"id": "q10", "type": "interview", "dimension": "Intuition", "question": "An interviewer asks: *\"Your dataset has many missing values. What do you do?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["First find out how much is missing and why: completely at random, depending on known things, or on the missing value itself",
                               "Drop only with few random gaps; otherwise fill, starting with median plus indicator, or with neighbours or regression for related columns, or use a model that accepts gaps",
                               "Fit the filling on the training data only, never use the target, and compare variants by validation error"], "explanation": "Understand, fill, avoid leaks."},
        ]},
        "apply": {
            "instruction": "**Fill the empty boxes.** Every fifth value in the notebook is missing. We've kept the truth in a drawer, so you can check how good each method is.\n\n1. `missing_share`, `complete_rows`, `fit_fill`, `fill` and `with_flags`: look first, then the simple remedies.\n2. `neighbour_fill`: ask the most similar days.\n3. `regression_fill`: let the columns explain each other, round after round.\n\nThe second experiment is different: people with a high income often don't answer. Compare the median alone with median and flags. Why do the flags help so much here, although they don't make the guesses any better?",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Look and fill simply", "description": "Shares, median and flags.", "tests": M1_TESTS},
                {"id": "m2", "title": "Ask the neighbours", "description": "Similar rows that know the answer.", "tests": M2_TESTS},
                {"id": "m3", "title": "Columns explain columns", "description": "Regression in several rounds.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
assert close(0.97**20, 0.544) and 0.8**10 < 0.11 and close(0.95**50, 0.077, 0.001)
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], (_q["id"], run(_q["solution"]))

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
