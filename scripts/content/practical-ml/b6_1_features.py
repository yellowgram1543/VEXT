"""
Generates B6.1 "Feature Engineering and Scaling" (topics as in Géron Ch. 2, written in our own words).

Run from the repo root:
    python3 scripts/content/practical-ml/b6_1_features.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "practical-ml", "chapters", "01-feature-engineering-scaling.json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


_ns = {}
_sol = open(os.path.join(HERE, "solutions", "01-feature-engineering-scaling.apply.py"), encoding="utf-8").read()
exec(_sol, _ns)

# Numbers used in the lesson (all checked)
close = lambda a, b, tol=5e-4: abs(a - b) < tol
assert (30 - 20) / 5 == 2 and (18 - 10) / (30 - 10) == 0.4 and (25 - 10) / (30 - 10) == 0.75 and (15 - 10) / 10 == 0.5 and (16 - 10) / 3 == 2
smooth = lambda n, mean, g, m: (n * mean + m * g) / (n + m)
assert smooth(2, 50, 30, 8) == 34 and close(smooth(200, 50, 30, 8), 49.23, 0.005) and smooth(5, 40, 20, 5) == 30
chord = lambda a, b: math.dist(*[(math.sin(2 * math.pi * h / 24), math.cos(2 * math.pi * h / 24)) for h in (a, b)])
assert close(chord(23, 1), 0.518) and close(chord(0, 12), 2) and math.comb(5, 2) == 10 and close(math.log10(1000), 3)

TRACE_CODE = """areas = ['Market ', 'station', 'MARKET', 'Lake']
clean = [a.strip().lower() for a in areas]
names = sorted(set(clean))
table = [[int(a == n) for n in names] for a in clean]
new = 'airport'
row = [int(new == n) for n in names]"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {x: (list(q) if isinstance(q, list) else q) for x, q in ns.items() if x != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[3]["vars"]["table"][2] == [0, 1, 0] and TRACE[5]["vars"]["row"] == [0, 0, 0]
for step, note in zip(TRACE, [
        "Four orders, written down by three different people.", "Without extra spaces, and in lower case.",
        "Now there are three areas, and not four.", "One column per area: a 1 where it fits.",
        "Later, an order comes from an area that we've never seen.", "All zeros: \"none of the known ones\". The program doesn't crash."]):
    step["note"] = note

CODE_SCALE = """values = [10, 12, 15, 18, 20, 400]                # the last one is a typing error

def show(name, scaled):
    print(f'{name:<10}', '  '.join(f'{v:6.2f}' for v in scaled))

mean = sum(values) / 6
std = (sum((v - mean) ** 2 for v in values) / 6) ** 0.5
s = sorted(values)
median, box = (s[2] + s[3]) / 2, s[4] - s[1]      # the box: roughly the middle half of the values

show('raw', values)
show('min-max', [(v - min(values)) / (max(values) - min(values)) for v in values])
show('standard', [(v - mean) / std for v in values])
show('robust', [(v - median) / box for v in values])"""

CODE_CLOCK = """import math

def spot(hour):                                   # the position of the small hand on a 24-hour clock
    a = 2 * math.pi * hour / 24
    return math.sin(a), math.cos(a)

print('hours        as numbers   on the clock')
for a, b in [(23, 1), (1, 3), (11, 13), (6, 18), (0, 12)]:
    print(f'{a:>2} and {b:>2}   {abs(a - b):>10}   {math.dist(spot(a), spot(b)):>12.2f}')"""

OUT_SCALE, OUT_CLOCK = run(CODE_SCALE), run(CODE_CLOCK)
print(OUT_SCALE, OUT_CLOCK, sep="\n")

APPLY_STARTER = '''import numpy as np


def tidy(text):
    # TODO: lower case, no spaces at the ends, and only single spaces inside
    pass


def to_km(text):
    # TODO: "2.5 km" -> 2.5, "800 m" -> 0.8, "3,2 KM" -> 3.2 (a comma counts as a decimal point)
    pass


def fit_scale(values):
    # TODO: return (mean, std). If all the values are equal, use 1.0 as std.
    pass


def scale(values, fitted):
    # TODO: standardize with the mean and std in fitted
    pass


def fit_categories(values):
    # TODO: the sorted list of all different names, after tidy
    pass


def one_hot(values, categories):
    # TODO: one row per value, one column per category, with 1.0 where it fits (compare after tidy).
    # A value that isn't in the list gets only zeros.
    pass


def circle(values, period):
    # TODO: two columns: the sine and the cosine of 2 * pi * value / period
    pass


def fit_prepare(rows):
    # TODO: learn everything that must be learned from the TRAINING rows:
    # {"km": fit_scale of the distances in km, "areas": fit_categories of the areas}
    pass


def prepare(rows, fitted):
    # TODO: a matrix with the columns: scaled distance, one column per area, sine and cosine of the hour (period 24).
    # Don't learn anything new here!
    pass


def orders(n, rng):
    # a messy notebook: distance, area and hour of each delivery, and the minutes it took
    spellings = {"market": ["Market", "market ", "MARKET"], "station": ["station", " Station"], "lake side": ["Lake side", "lake  side", "LAKE SIDE "]}
    extra = {"market": 6, "station": 0, "lake side": 14}
    rows, minutes = [], []
    for _ in range(n):
        area, km, hour = rng.choice(list(spellings)), round(rng.uniform(0.3, 6), 1), int(rng.integers(0, 24))
        rows.append({"area": str(rng.choice(spellings[area])), "hour": hour, "distance": f"{km} km" if rng.random() < 0.6 else f"{km * 1000:.0f} m"})
        minutes.append(8 + 4 * km + extra[area] + 9 * np.cos(2 * np.pi * (hour - 22) / 24) + rng.normal(0, 2))
    return rows, np.array(minutes)


def test_error(A, y, B, z):                                # linear regression: train on A, y and test on B, z
    A, B = np.column_stack([np.ones(len(A)), A]), np.column_stack([np.ones(len(B)), B])
    return np.sqrt(np.mean((B @ np.linalg.lstsq(A, y, rcond=None)[0] - z) ** 2))


rng = np.random.default_rng(0)
(train, y), (test, z) = orders(300, rng), orders(300, rng)
for r in train[:4]:
    print(r)
if fit_prepare(train) is not None and prepare(test, fit_prepare(train)) is not None:
    names = sorted({r["area"] for r in train + test})
    raw = lambda rows: np.array([[float(r["distance"].split()[0]), names.index(r["area"]), r["hour"]] for r in rows])
    print("always the mean:              wrong by", np.sqrt(np.mean((y.mean() - z) ** 2)).round(1), "minutes")
    print("table as it is (numbered):    wrong by", test_error(raw(train), y, raw(test), z).round(1), "minutes")
    fitted = fit_prepare(train)
    print("well prepared:                wrong by", test_error(prepare(train, fitted), y, prepare(test, fitted), z).round(1), "minutes")
'''
M1_TESTS = """import numpy as np
assert tidy(' A ') is not None, 'tidy returns nothing yet'
assert tidy('  Lake   SIDE ') == 'lake side'
assert to_km('1 km') is not None, 'to_km returns nothing yet'
assert to_km('2.5 km') == 2.5 and to_km('3,2 KM ') == 3.2 and abs(to_km(' 800 m') - 0.8) < 1e-12 and to_km('4km') == 4, 'metres divided by 1000. Check for km before m'
_f = fit_scale([10, 20, 30])
assert _f is not None, 'fit_scale returns nothing yet'
assert _f[0] == 20 and abs(_f[1] - np.sqrt(200 / 3)) < 1e-12 and fit_scale([7, 7, 7]) == (7, 1), 'a constant column gets the std 1'
assert scale([25], (20, 5)) is not None, 'scale returns nothing yet'
assert np.allclose(scale([25, 10], (20, 5)), [1, -2]), 'use the given mean and std'"""
M2_TESTS = """import numpy as np
_c = fit_categories(['Station', 'market ', 'MARKET', ' lake  side'])
assert _c is not None, 'fit_categories returns nothing yet'
assert _c == ['lake side', 'market', 'station'], 'different spellings are the same category'
_h = one_hot(['MARKET', ' station', 'airport'], _c)
assert _h is not None, 'one_hot returns nothing yet'
assert np.array_equal(_h, [[0, 1, 0], [0, 0, 1], [0, 0, 0]]), 'one column per category. An unknown value gets only zeros'
_k = circle([0, 6, 12, 24], 24)
assert _k is not None, 'circle returns nothing yet'
assert np.allclose(_k, [[0, 1], [1, 0], [0, -1], [0, 1]]), 'first the sine, then the cosine. 0 and 24 are the same place'
assert np.allclose(circle([7], 7), [[0, 1]]), 'use the period'"""
M3_TESTS = """import numpy as np
_t = [{'area': 'Market', 'hour': 0, 'distance': '1 km'}, {'area': 'lake', 'hour': 6, 'distance': '3000 m'}]
_f = fit_prepare(_t)
assert _f is not None, 'fit_prepare returns nothing yet'
assert _f['km'] == (2, 1) and _f['areas'] == ['lake', 'market']
_p = prepare([{'area': ' LAKE', 'hour': 12, 'distance': '5 km'}, {'area': 'airport', 'hour': 18, 'distance': '2 km'}], _f)
assert _p is not None, 'prepare returns nothing yet'
assert _p.shape == (2, 5) and np.allclose(_p, [[3, 1, 0, 0, -1], [0, 0, 0, -1, 0]]), 'columns: distance, areas, sine, cosine. New rows must use the values learned from the training rows'"""
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, dict(_ns))
_demo = run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("def orders"):])
print(_demo)
_err = [float(line.split()[-2]) for line in _demo.split("\n")[-3:]]
assert _err[2] < 2.3 and _err[1] > 2 * _err[2]

VALS = (10, 14, 20, 26, 30)
MM = lambda v: f"({v} - 10)/((30 + o + abs(o - 30))/2 - 10)"
chapter = {
    "id": "pm-feature-engineering",
    "slug": "01-feature-engineering-scaling",
    "title": "Feature Engineering and Scaling",
    "glossary": [
        {"term": "feature engineering", "definition": "Turning raw data into columns from which a model can learn well."},
        {"term": "standardization", "definition": "Subtract the mean, and divide by the standard deviation."},
        {"term": "min-max scaling", "definition": "Squeeze a column into the range from 0 to 1."},
        {"term": "one-hot encoding", "definition": "One column per category, with a 1 where it fits and 0 everywhere else."},
        {"term": "ordinal encoding", "definition": "Numbering categories that have a natural order: small, medium, large."},
        {"term": "target encoding", "definition": "Replacing a category by the mean target of its examples."},
        {"term": "interaction", "definition": "A new feature made of two others, for example their product or ratio."},
    ],
    "stages": {
        "understand": {"blocks": [
            {"id": "u-story", "type": "story", "title": "Three People, One Notebook",
             "content": "Meena now delivers too. For a month, three helpers have written down every order: where to, how far, at what time, and how many minutes it took.\n\n\"Great,\" says her niece. \"Now I'll teach the computer to predict the delivery time.\" She opens the notebook.\n\n*Market, 2.5 km. MARKET, 800 m. market, 3,2 KM. Lake  side...*\n\n\"For you, that's all clear,\" she sighs. \"For the computer, \\\"Market\\\" and \\\"MARKET\\\" are two different places, and 800 is much more than 2.5. And 11 o'clock at night is 22 hours away from 1 o'clock.\"\n\nShe doesn't write a single line of machine learning that evening. She tidies up, converts, and thinks about what each column really *means*. The next morning, the simplest model in the world is off by only two minutes.\n\nMany people believe that machine learning is about models. Those who do it every day know: most of the time, it's about **the table**."},
            {"id": "u-what", "type": "callout", "data": {"variant": "key-idea", "label": "A model only sees numbers",
             "body": "A model gets a table of numbers. It doesn't know that 23:00 comes shortly before 1:00, that a flat has a price *per square metre*, or that \"n/a\" isn't a city.\n\n**[[feature engineering]]** means giving it this knowledge through better columns. Four kinds of work:\n\n1. **Clean:** units, spelling, impossible values.\n2. **Scale:** make numbers comparable.\n3. **Encode:** turn categories, dates and texts into numbers.\n4. **Create:** new columns that bring the answer closer.\n\nA simple model with good features often beats a complicated one with raw data. (For images, sound and text, deep networks find the features by themselves. For tables, it's still mostly your job.)"}},
            {"id": "u-scale", "type": "callout", "data": {"variant": "definition", "label": "Three ways to scale",
             "body": "- **[[standardization]]:** $\\frac{x - \\bar x}{s}$. The mean becomes 0, and the spread 1. The usual choice.\n- **[[min-max scaling]]:** $\\frac{x - \\min}{\\max - \\min}$. Everything lies between 0 and 1. Useful for pixels and for inputs with fixed limits.\n- **Robust scaling:** $\\frac{x - \\text{median}}{Q_3 - Q_1}$, with the middle half of the values as the measure. For data with outliers.\n\nExample with the mean 20, the standard deviation 5, the minimum 10 and the maximum 30: the value 18 becomes $-0.4$ (standardized) or $0.4$ (min-max).\n\nScaling doesn't change the *shape* of a distribution. A skewed column stays skewed."}},
            {"id": "u-viz-out", "type": "visualizer", "title": "One typing error squeezes everybody",
             "data": {"lens": "function-plot", "visualizerData": {
                 "x": {"min": -0.05, "max": 1.05, "label": "value after min-max scaling"}, "y": {"min": 0, "max": 2, "label": " "},
                 "params": [{"name": "o", "min": 30, "max": 400, "step": 10, "value": 30, "label": "the largest value in the column"}],
                 "functions": [{"expr": "1", "label": "the scale from 0 to 1", "color": GREY, "dashed": True}],
                 "points": [{"x": MM(v), "y": "1", "label": str(v), "color": PURPLE} for v in VALS] + [{"x": "1", "y": "1", "label": "largest", "color": ORANGE}],
                 "instructions": "Five values: 10, 14, 20, 26 and 30, and one more (orange). At first, it's also 30, and the values fill the whole range. Now somebody types 400 instead of 40: the five normal values are squeezed together near 0, and the model can hardly tell them apart. Min-max scaling depends on just two values: the smallest and the largest."}}},
            {"id": "u-who", "type": "comparison", "title": "Who needs scaling?",
             "data": {"headers": ["Model", "Scaling?", "Why"],
                      "items": [["kNN, k-means, SVM with RBF", "yes, always", "they compute distances"], ["PCA", "yes, with different units", "it follows the variance"],
                                ["Ridge, lasso, neural networks", "yes", "fair penalty, faster gradient descent"], ["Linear regression without penalty", "no", "the weights adapt"], ["Trees, forests, boosting", "no", "only the order counts"]]}},
            {"id": "u-fill", "type": "fill-step", "title": "Your turn: scale it", "data": {"steps": [
                {"content": "A column has the mean 20, the standard deviation 5, the minimum 10 and the maximum 30."},
                {"blank": True, "prompt": "Standardize the value 30: $\\;?$", "format": "numeric", "answer": "2", "tolerance": 0.001},
                {"blank": True, "prompt": "Min-max scale the value 18: $\\;?$", "format": "numeric", "answer": "0.4", "tolerance": 0.001}],
                "explanation": "$\\frac{30 - 20}{5} = 2$ and $\\frac{18 - 10}{20} = 0.4$."}},
            {"id": "u-log", "type": "callout", "data": {"variant": "key-idea", "label": "The logarithm for long tails",
             "body": "Incomes, prices, numbers of visitors: many small values, and a few huge ones. The step from 100 to 200 rupees often means as much as the one from 10,000 to 20,000: *twice as much*. The logarithm turns \"times\" into \"plus\", and brings the huge values closer.\n\n$$x \\to \\ln(1 + x)$$\n\nThe 1 inside takes care of zeros. It works for the target too: train on $\\ln(1 + y)$, and convert the prediction back. Then the model minimizes *relative* errors: 10% off is equally bad for a cheap and for an expensive house.\n\nLinear models and neural networks profit most. Trees don't care, except for the target."}},
            {"id": "u-viz-log", "type": "visualizer", "title": "Pull in the long tail",
             "data": {"lens": "function-plot", "visualizerData": {
                 "x": {"min": 0, "max": 1.05, "label": "position on the scale (0 = smallest, 1 = largest)"}, "y": {"min": 0, "max": 2, "label": " "},
                 "params": [{"name": "t", "min": 0, "max": 1, "step": 0.05, "value": 0, "label": "0 = raw, 1 = logarithm"}],
                 "functions": [{"expr": "1", "label": "eight monthly incomes, from 8,000 to 900,000 rupees", "color": GREY, "dashed": True}],
                 "points": [{"x": f"(1 - t)*{(v - 8) / 892:.4f} + t*{math.log(v / 8) / math.log(900 / 8):.4f}", "y": "1", "label": f"{v},000", "color": PURPLE} for v in (8, 12, 18, 25, 40, 70, 160, 900)],
                 "instructions": "On the raw scale, one rich person sits on the right, and everybody else is crowded on the left. Move the slider to 1: with the logarithm, the differences between 8,000, 12,000 and 18,000 become visible. For most questions, these differences are important!"}}},
            {"id": "u-cat", "type": "callout", "data": {"variant": "definition", "label": "Categories: don't just number them",
             "body": "market = 1, station = 2, lake = 3? Then the station lies *between* the market and the lake, and the lake is three times as much as the market. A linear model believes this nonsense.\n\n**[[one-hot encoding]]:** one column per category. \"station\" becomes $(0, 1, 0)$. Honest and simple, but with 5,000 towns, you'd get 5,000 columns.\n\n**[[ordinal encoding]]:** numbers are fine if there's a real order: small = 1, medium = 2, large = 3.\n\n**[[target encoding]]:** replace the town by its mean target, for example its average delivery time. Only one column, even with thousands of towns. But there's a trap, see below.\n\nWhat about a category that never occurred in training? One-hot: all zeros (`handle_unknown='ignore'`). Decide this *before* your program meets one."}},
            {"id": "u-target", "type": "callout", "data": {"variant": "theorem", "label": "Target encoding without fooling yourself",
             "body": "A town with only two deliveries, both 50 minutes. Is its mean really 50? Probably chance. So mix it with the overall mean of 30 (\"smoothing\", as in B3.2 and B1.4):\n\n$$\\frac{n \\cdot \\text{mean of the town} + m \\cdot \\text{overall mean}}{n + m}.$$\n\nWith $n = 2$ and $m = 8$: $\\frac{100 + 240}{10} = 34$. A town with 200 deliveries gets $49.2$: there, we believe the data.\n\nAnd the most important rule: the encoding of a row must **never contain its own target**. Otherwise you write the solution into the table! Compute it with other folds, exactly as in stacking (B4.4). scikit-learn's `TargetEncoder` does both for you with `fit_transform`.",
             "proof": "Extreme example: a column with customer numbers, each occurring once. Without smoothing, the \"mean of the category\" is the target itself. The model gets 100% in training, and learns nothing at all."}},
            {"id": "u-viz-smooth", "type": "visualizer", "title": "How many deliveries until we believe a town?",
             "data": {"lens": "function-plot", "visualizerData": {
                 "x": {"min": 0, "max": 60, "label": "number of deliveries n"}, "y": {"min": 20, "max": 60, "label": "encoded value (minutes)"},
                 "params": [{"name": "m", "min": 0, "max": 40, "step": 1, "value": 8, "label": "strength of the smoothing"}, {"name": "n", "min": 1, "max": 60, "step": 1, "value": 2, "label": "deliveries"}],
                 "functions": [{"expr": "(x*50 + m*30)/(x + m + 0.0001)", "label": "encoded value", "color": PURPLE}, {"expr": "50", "label": "mean of the town", "color": ORANGE, "dashed": True}, {"expr": "30", "label": "overall mean", "color": GREY, "dashed": True}],
                 "points": [{"x": "n", "y": "(n*50 + m*30)/(n + m)", "label": "town", "color": ORANGE}],
                 "instructions": "With few deliveries, the value stays close to the overall mean. With many, it approaches the town's own mean. The strength $m$ is the number of deliveries at which it lies exactly halfway. Set it to 0: now even a single delivery is believed completely."}}},
            {"id": "u-time", "type": "callout", "data": {"variant": "key-idea", "label": "Time goes in circles",
             "body": "As numbers, 23 and 1 are 22 apart. In reality, it's two hours. Put the hours on a circle, like the hand of a clock:\n\n$$\\left(\\sin\\frac{2\\pi h}{24},\\; \\cos\\frac{2\\pi h}{24}\\right).$$\n\nNow 23 and 1 are neighbours. You always need *both* columns: with the sine alone, 1 o'clock and 11 o'clock would be the same. It works for days of the week (period 7) and months (12) as well.\n\nA date contains much more: Is it a holiday? A weekend? How many days since the last order? Days until pay day? Such columns are often worth more than the date itself."}},
            {"id": "u-viz-clock", "type": "visualizer", "title": "The hours on a clock",
             "data": {"lens": "function-plot", "visualizerData": {
                 "x": {"min": -1.6, "max": 1.6, "label": "sine"}, "y": {"min": -1.2, "max": 1.2, "label": "cosine"},
                 "params": [{"name": "a", "min": 0, "max": 24, "step": 1, "value": 23, "label": "hour A"}, {"name": "b", "min": 0, "max": 24, "step": 1, "value": 1, "label": "hour B"}],
                 "functions": [{"expr": "sqrt(1 - x^2)", "label": "24 hours", "color": GREY}, {"expr": "0 - sqrt(1 - x^2)", "label": "24 hours", "color": GREY}],
                 "points": [{"x": "sin(2*3.14159265*a/24)", "y": "cos(2*3.14159265*a/24)", "label": "A", "color": PURPLE}, {"x": "sin(2*3.14159265*b/24)", "y": "cos(2*3.14159265*b/24)", "label": "B", "color": ORANGE}],
                 "instructions": "Midnight is at the top, 6 o'clock on the right, and noon at the bottom. 23 and 1 lie close together. Move A from 0 to 24: it goes round once, and ends exactly where it started. Now look only at the horizontal position (the sine) of 1 and 11 o'clock: the same! That's why you need the cosine too."}}},
            {"id": "u-we", "type": "worked-example", "title": "From one line in the notebook to a row of numbers", "data": [
                {"label": "Raw", "content": "\"MARKET, 800 m, 6 o'clock\""},
                {"label": "Clean", "content": "Area \"market\", distance $0.8$ km, hour 6."},
                {"label": "Scale", "content": "In the training data, the distances have the mean 3 and the standard deviation 2: $\\frac{0.8 - 3}{2} = -1.1$."},
                {"label": "Encode", "content": "The areas are lake, market, station: $(0, 1, 0)$. The hour: $\\sin 90° = 1$ and $\\cos 90° = 0$."},
                {"label": "Done", "content": "$(-1.1,\\; 0,\\; 1,\\; 0,\\; 1,\\; 0)$"}],
             "meta": {"insight": "Mean, standard deviation and the list of areas were learned from the training data. For new rows, they're only applied."}},
            {"id": "u-create", "type": "callout", "data": {"variant": "definition", "label": "New columns bring the answer closer",
             "body": "Ask yourself: what would an experienced person look at?\n\n- **Ratios:** price per square metre, debt per income, clicks per visit.\n- **Differences:** today compared with the same day last week.\n- **Counts and history:** number of orders in the last 30 days.\n- **[[interaction]]s:** rain *and* weekend. A linear model can only learn this if you give it the product (B2.3).\n- **From texts:** the length, or whether a certain word occurs.\n\nTrees find interactions by themselves, but have trouble with ratios and differences: they'd need a whole staircase for them (B3.5). So such columns help them, too.\n\nTest each idea with cross-validation. Many good ideas bring nothing, and that's completely normal."}},
            {"id": "u-prediction", "type": "prediction-prompt",
             "content": "You standardize a column with the mean and the standard deviation of *all* the data, and only then split it into training and test data. What's the problem?",
             "data": {"options": ["None, scaling doesn't use the target", "The test data has already had an influence on the training", "The column is no longer normal", "The test data gets too small"],
                      "answer": "The test data has already had an influence on the training.",
                      "explanation": "It's usually a small leak (B1.2), but a real one, and with target encoding or a selection of features, it becomes a big one. The rule is simple: **everything that's learned from data** (mean, categories, target means) comes from the training data only. In B6.3, a pipeline takes care of this for you."}},
            {"id": "u-viz-pipe", "type": "visualizer", "title": "The right order", "data": {"lens": "pipeline", "visualizerData": {"orientation": "horizontal", "steps": [
                {"id": "s1", "label": "Split", "type": "data", "status": "completed", "description": "set the test data aside"}, {"id": "s2", "label": "Learn", "type": "model", "status": "completed", "description": "means and categories from training data"},
                {"id": "s3", "label": "Apply", "type": "transform", "status": "active", "description": "the same rules for all the data"}, {"id": "s4", "label": "Model", "type": "output", "status": "pending", "description": "train and test"}]}}},
            {"id": "u-counter", "type": "counterexample", "title": "The feature that's too good",
             "meta": {"misconception": "My new feature raised the accuracy from 78% to 99%. What a great idea!",
                      "correction": "First ask: is this value really known at the moment of the prediction? \"Number of reminders sent\" predicts wonderfully who doesn't pay, but the reminders were sent *because* somebody didn't pay. \"Tip\" predicts the delivery time, but it's only given afterwards. Such leaks are the most expensive mistakes in practice, because everything looks perfect until the first day of real use. For every column, write down *when* it gets its value."}},
            {"id": "u-qc", "type": "quick-check", "data": {"question": "A column has the minimum 10 and the maximum 30. What does the value 25 become with min-max scaling?", "format": "numeric", "answer": "0.75", "tolerance": 0.001, "explanation": "$\\frac{25 - 10}{30 - 10} = 0.75$."}},
            {"id": "u-pitfall-trap", "type": "pitfall",
             "meta": {"misconception": "One-hot encoding needs all the columns, so I also keep all of them for linear regression.",
                      "correction": "If there's an intercept, one column is superfluous: whoever is neither at the market nor at the lake must be at the station. Without a penalty, the solution is then not unique (B2.1). Drop one column (`drop='first'`), or use ridge, which has no problem with it. For prediction, it hardly matters, but for *interpreting* the weights, it does."}},
            {"id": "u-pitfall-id", "type": "pitfall",
             "meta": {"misconception": "Postcodes and customer numbers are numbers, so they can go into the model as they are.",
                      "correction": "They're names that happen to consist of digits. The mean of two postcodes means nothing. Treat them as categories, group them (the first two digits, for example), or replace them by something meaningful: the distance to the centre, or the number of inhabitants."}},
            {"id": "u-deeper", "type": "go-deeper", "title": "More tools for the box",
             "content": "**Bins.** Divide the age into groups (under 18, 18 to 30, ...). A linear model can then learn a different level for each group. You lose detail, and the borders are arbitrary. *Splines* do the same smoothly.\n\n**Quantile transform.** Replace each value by its rank. The result is spread evenly, and outliers lose their power completely. Relationships between columns can get distorted, though.\n\n**Hashing.** For millions of categories: a fixed rule sends each name to one of, say, 1,000 columns. No list has to be stored, and new names are no problem. Sometimes, two different names share a column.\n\n**Embeddings.** Neural networks learn a small vector for each category, so that similar ones end up close together. You'll see this again with words in Part D.\n\n**Fewer can be better.** Every additional column is another chance for coincidences. Remove constant columns, nearly identical ones, and those whose shuffling changes nothing (permutation importance, B4.1).\n\n**Write it down.** For each column: the meaning, the unit, the source, the moment when it becomes known. In half a year, you'll be grateful to yourself.",
             "data": {"level": "advanced"}},
            {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
             "content": "**Competitions with tables.** Winning reports usually talk for pages about features, and in one sentence about the model: \"We used gradient boosting.\"\n\n**Fraud.** The amount of a payment says little. \"Amount compared with this customer's usual amount\" and \"minutes since the last payment\" say a lot.\n\n**Sales forecasts.** The strongest features are nearly always the sales of the same weekday in the last weeks, plus holidays and special offers.\n\n**Expensive units.** In 1999, NASA lost a Mars probe because one team calculated in metric units, and another in imperial ones. Your notebook with \"800 m\" and \"2.5 km\" is the same mistake on a small scale.\n\n**Feature stores.** Large companies keep their features in a central place, so that training and the running app compute them in *exactly* the same way. If the two differ only slightly, the model quietly gets worse, and nobody notices for weeks."},
            {"id": "u-summary", "type": "summary", "data": {"points": [
                "A model only sees numbers. Good columns give it your knowledge.", "Scale for models with distances, penalties or gradients. Trees don't need it.", "The logarithm tames long tails.",
                "Categories: one-hot, ordinal only with a real order, target encoding with smoothing and other folds.", "Put times on a circle with sine and cosine.", "Learn all the preparation from the training data only.",
                "If a feature is too good to be true, check when its value becomes known."],
                "formulas": ["\\frac{x - \\bar x}{s}", "\\frac{x - \\min}{\\max - \\min}", "\\ln(1 + x)", "\\frac{n\\,\\bar y_c + m\\,\\bar y}{n + m}"]}},
        ]},
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Tidy up and encode", "data": {"code": TRACE_CODE, "trace": TRACE, "predict": [{"atStep": 2, "variable": "names", "answer": "['lake', 'market', 'station']"}, {"atStep": 5, "variable": "row", "answer": "[0, 0, 0]"}]}},
                {"id": "r-code-scale", "type": "runnable-code", "title": "Who survives the outlier?", "data": {"code": CODE_SCALE, "editable": True, "packages": [], "expectedOutput": OUT_SCALE}},
                {"id": "r-code-clock", "type": "runnable-code", "title": "Midnight isn't the end of the world", "data": {"code": CODE_CLOCK, "editable": True, "packages": [], "expectedOutput": OUT_CLOCK}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw", "data": {"mode": "math",
                    "lines": ["We encode the 800 towns by the mean delivery time of all their orders.", "We compute these means from the training data.", "Many towns have only one order, so its encoded value is exactly its own delivery time.", "In training, the model is nearly perfect, so target encoding is an excellent idea."],
                    "errorLine": 2, "explanation": "Here, the row contains its own solution. Use smoothing, and compute the value for each row from other folds."}},
                {"id": "r-matching", "type": "matching", "title": "Match the column to the preparation", "data": {
                    "left": ["Monthly income with a long tail", "T-shirt size: S, M, L, XL", "Payment: cash, card, phone", "Month of the year", "Postcode with 9,000 values"],
                    "right": ["Logarithm", "Ordinal encoding", "One-hot encoding", "Sine and cosine", "Target encoding with smoothing"], "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]], "explanation": "First ask what the values mean, then choose."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall", "data": {"shuffle": True, "cards": [
                    {"front": "Which models don't need scaling?", "back": "Trees and everything made of trees."}, {"front": "When do you number categories?", "back": "Only if they have a real order."},
                    {"front": "An unknown category with one-hot", "back": "All zeros."}, {"front": "Why two columns for the hour?", "back": "With the sine alone, two different hours look the same."},
                    {"front": "What's target encoding?", "back": "Replacing a category by its mean target, with smoothing and other folds."}, {"front": "Where do the mean and std for scaling come from?", "back": "From the training data only."},
                    {"front": "First question about a suspiciously good feature", "back": "Is its value known at the moment of the prediction?"}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back", "data": {"prompt": "In 2–4 sentences, explain to the three helpers why they should agree on one way of writing things down, and what the niece did with the rest.", "minChars": 80,
                    "modelAnswer": "The computer compares letter by letter, so \"Market\" and \"MARKET\" are two different places for it, and 800 is more than 2.5, whatever unit is meant. If everyone writes in the same way, nothing has to be repaired later. The niece turned everything into one spelling and one unit, gave each area its own column, and put the hours on a circle, so that late evening and early morning are neighbours.",
                    "rubric": ["The computer doesn't recognise spellings and units", "One spelling, one unit", "Areas as columns or hours on a circle"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator", "instruction": "A town has 5 deliveries with a mean of 40 minutes. The overall mean is 20. Compute the target encoding with $m = 5$ and with $m = 45$. What happens for a completely new town?",
                 "solution": "$m = 5$: $\\frac{200 + 100}{10} = 30$, exactly halfway. $m = 45$: $\\frac{200 + 900}{50} = 22$. For a new town, $n = 0$, so the formula gives the overall mean, 20. That's a nice property: unknown categories are taken care of automatically. Choose $m$ by cross-validation; values between 5 and 50 are common."},
                {"id": "r-p2", "iconName": "help", "instruction": "You want to predict whether a customer will cancel next month. Which of these columns do you trust: (a) number of visits last month, (b) date of the cancellation letter, (c) number of calls to the hotline this month, (d) \"account status: closed\"?",
                 "solution": "(a) is fine: known at the time of the prediction. (b) and (d) are leaks: they only exist because the customer has cancelled. (c) depends on *when* exactly the prediction is made. If it's on the first of the month, then the calls of this month aren't known yet. Take the calls of last month instead. A good habit: rebuild the table exactly as it looked on the day of the prediction."},
                {"id": "r-p3", "iconName": "calculator", "instruction": "Weekdays from Monday = 0 to Sunday = 6, on a circle with the period 7. How far apart are Sunday and Monday, and how far Monday and Thursday? Use the distance $2\\sin\\left(\\pi\\,\\frac{\\Delta}{7}\\right)$.",
                 "solution": "Sunday to Monday: the difference is 6, or 1 the other way round: $2\\sin(\\pi/7) \\approx 0.87$. Monday to Thursday: $\\Delta = 3$, $2\\sin(3\\pi/7) \\approx 1.95$, nearly the largest possible distance of 2. As plain numbers, Sunday and Monday would be 6 apart, and Monday and Thursday only 3. Whether the circle helps is another question: often, a simple \"weekend: yes or no\" is the better feature."},
            ],
        },
        "practice": {"tabs": {
            "math": {"questions": [
                {"id": "pm-1", "type": "math-numerical", "question": "A town has 2 deliveries with the mean 50. The overall mean is 30, and $m = 8$. What's its target encoding?", "answer": "34", "tolerance": 0.001, "hint": "$\\frac{2 \\cdot 50 + 8 \\cdot 30}{10}$"},
                {"id": "pm-2", "type": "math-numerical", "question": "A column has the mean 50 and the standard deviation 10. What does 35 become when standardized?", "answer": "-1.5", "tolerance": 0.001, "hint": "$\\frac{-15}{10}$"},
                {"id": "pm-3", "type": "math-numerical", "question": "What's the logarithm to base 10 of 1,000?", "answer": "3", "tolerance": 0.001, "hint": "Count the zeros."},
                {"id": "pm-4", "type": "math-numerical", "question": "You have 5 numerical features, and add the product of each pair. How many new columns do you get?", "answer": "10", "tolerance": 0.001, "hint": "$\\frac{5 \\cdot 4}{2}$"},
                {"id": "pm-5", "type": "math-numerical", "question": "What's the sine column $\\sin\\frac{2\\pi h}{24}$ for $h = 6$?", "answer": "1", "tolerance": 0.001, "hint": "A quarter of a turn."},
            ]},
            "coding": {"questions": [
                {"id": "pc-1", "type": "code-completion", "instruction": "Write `min_max(train, new)`: scale the values in `new` with the minimum and maximum of `train`. Limit the results to the range from 0 to 1. Round to 3 decimals.",
                 "initialCode": "def min_max(train, new):\n    # TODO\n    pass\n\nprint(min_max([10, 30, 20], [18, 25, 99]))",
                 "solution": "def min_max(train, new):\n    low, high = min(train), max(train)\n    return [round(min(1, max(0, (v - low) / (high - low))), 3) for v in new]\n\nprint(min_max([10, 30, 20], [18, 25, 99]))", "expected": "[0.4, 0.75, 1]",
                 "tests": "assert min_max([10, 30, 20], [18, 25, 99]) == [0.4, 0.75, 1]\nassert min_max([0, 100], [50, 25]) == [0.5, 0.25], 'use the limits of the training data, not of the new values'\nassert min_max([5, 6], [-3]) == [0]", "hints": ["`min(1, max(0, x))` limits a number on both sides."]},
                {"id": "pc-2", "type": "code-completion", "instruction": "Write `target_means(categories, targets, m)`: a dictionary with the smoothed mean target of each category. Round to 2 decimals.",
                 "initialCode": "def target_means(categories, targets, m):\n    # TODO\n    pass\n\nprint(target_means(['a', 'a', 'b', 'c'], [50, 50, 10, 10], 2))",
                 "solution": "def target_means(categories, targets, m):\n    overall = sum(targets) / len(targets)\n    result = {}\n    for c in sorted(set(categories)):\n        own = [t for k, t in zip(categories, targets) if k == c]\n        result[c] = round((sum(own) + m * overall) / (len(own) + m), 2)\n    return result\n\nprint(target_means(['a', 'a', 'b', 'c'], [50, 50, 10, 10], 2))", "expected": "{'a': 40.0, 'b': 23.33, 'c': 23.33}",
                 "tests": "assert target_means(['a', 'a', 'b', 'c'], [50, 50, 10, 10], 2) == {'a': 40, 'b': 23.33, 'c': 23.33}\nassert target_means(['x', 'y'], [0, 10], 0) == {'x': 0, 'y': 10}, 'm = 0: the plain means'\nassert target_means(['x', 'x', 'y'], [0, 0, 9], 1000)['y'] == 3.01, 'a huge m: nearly the overall mean'", "hints": ["$n \\cdot \\text{mean}$ is simply the sum of the category."]},
            ]},
            "concept": {"questions": [
                {"id": "pcon-1", "question": "You multiply a column by 1,000. Which model gives different predictions?", "options": ["A decision tree", "A random forest", "kNN", "Linear regression without a penalty"], "correctAnswer": 2, "explanation": "The column now dominates the distances. Trees only look at the order, and linear regression adapts its weight."},
                {"id": "pcon-2", "question": "Your app gets an order from a town that wasn't in the training data. What should happen?", "options": ["Zeros in all the one-hot columns, or the overall mean with target encoding", "The program stops with an error", "A new column is added", "The town is counted as the first one in the list"], "correctAnswer": 0, "explanation": "The model expects the same columns as in training."},
                {"id": "pcon-3", "question": "Which feature will probably help a model for flat prices the most?", "options": ["The number of the advertisement", "The colour of the front door", "The time when the advertisement was read", "The mean price per square metre in the district (from other flats)"], "correctAnswer": 3, "explanation": "That's the first thing an experienced estate agent would look at."},
            ]},
        }},
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory", "question": "Which statements are true? Select all.", "options": ["kNN needs scaled features", "Decision trees need scaled features", "The mean for scaling comes from the training data", "Numbering cities from 1 to 50 is fine for linear regression", "The logarithm helps with long tails"], "correctAnswer": [0, 2, 4], "explanation": "Trees only look at the order, and numbered cities have an invented order."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical", "question": "A column has the minimum 10 and the maximum 20. What does the value 15 become with min-max scaling?", "correctAnswer": "0.5", "tolerance": 0.001, "explanation": "$\\frac{5}{10} = 0.5$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory", "question": "Standardizing turns a skewed distribution into a bell curve.", "options": ["True", "False"], "correctAnswer": 1, "explanation": "False: the shape stays the same, only the position and the scale change."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical", "question": "A column has the mean 10 and the standard deviation 3. What does 16 become when standardized?", "correctAnswer": "2", "tolerance": 0.001, "explanation": "$\\frac{16 - 10}{3} = 2$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition", "question": "Why do we put the hour on a circle?", "options": ["Because the model prefers small numbers", "To save a column", "Because sine and cosine are random", "So that 23 and 1 o'clock are close together, as in reality"], "correctAnswer": 3, "explanation": "As plain numbers, they'd be 22 apart."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical", "question": "The column \"drink\" has 4 values and \"size\" 3. How many columns does one-hot encoding give for both together (without dropping any)?", "correctAnswer": "7", "tolerance": 0.001, "explanation": "$4 + 3 = 7$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding", "question": "In real use, the predictions of this model are wrong. Why?", "code": "X_train = (X_train - X_train.mean(axis=0)) / X_train.std(axis=0)\nmodel.fit(X_train, y_train)\nX_new = (X_new - X_new.mean(axis=0)) / X_new.std(axis=0)\nmodel.predict(X_new)",
             "options": ["`axis` must be 1", "The new data is scaled with its own mean and std; use the values of the training data", "Scaling is never allowed", "`fit` must come after `predict`"], "correctAnswer": 1, "explanation": "With a single new row, the std would even be 0. Store the training values, and apply them."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical", "question": "The feature \"date of the last reminder\" raises the accuracy for unpaid bills from 74% to 98%. What do you do?", "options": ["Celebrate and publish the model", "Add more such features", "Check when the reminders are sent: probably only after a bill hasn't been paid", "Standardize the date"], "correctAnswer": 2, "explanation": "At the time of the prediction, the reminder doesn't exist yet. That's a leak."},
            {"id": "q9", "type": "ordering", "dimension": "Practical", "question": "Order the steps.", "items": ["Apply the learned rules to the training and test data", "Set the test data aside", "Train the model", "Learn means and categories from the training data"], "correctAnswer": [1, 3, 0, 2], "explanation": "Split, learn, apply, train."},
            {"id": "q10", "type": "interview", "dimension": "Intuition", "question": "An interviewer asks: *\"How do you prepare a table with numbers, categories and dates for a model?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Clean units, spellings and impossible values first; scale numbers for models with distances, penalties or gradients, and use the logarithm for long tails",
                               "One-hot for a few categories, ordinal only with a real order, target encoding with smoothing and out-of-fold values for many; cyclic encoding and calendar features for dates",
                               "Learn everything from the training data only, plan for unknown categories, and check that each feature is known at prediction time"], "explanation": "Numbers, categories and dates, and no leaks."},
        ]},
        "apply": {
            "instruction": "**Tidy up the notebook.** You get 300 delivery orders exactly as three people wrote them down: \"800 m\", \"2.5 km\", \"MARKET\", \"market \". Prepare the table so that the simplest model of all, a linear regression, can predict the minutes.\n\n1. `tidy`, `to_km`, `fit_scale` and `scale`: one spelling, one unit, one scale.\n2. `fit_categories`, `one_hot` and `circle`: areas and hours as honest numbers.\n3. `fit_prepare` and `prepare`: learn from the training rows, apply to all.\n\nThe model is the same in all the comparisons, only the table changes. About 2 minutes are pure chance. How close do you get?",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Clean and scale", "description": "One spelling, one unit, one scale.", "tests": M1_TESTS},
                {"id": "m2", "title": "Encode honestly", "description": "Categories as columns, hours on a circle.", "tests": M2_TESTS},
                {"id": "m3", "title": "Learn, then apply", "description": "Nothing is learned from new rows.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
assert smooth(5, 40, 20, 45) == 22 and close(2 * math.sin(math.pi / 7), 0.868) and close(2 * math.sin(3 * math.pi / 7), 1.95)
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], (_q["id"], run(_q["solution"]))

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
