"""
Deepens B6.1 Feature Engineering: target encoding step by step, history without peeking, bends, and what each step is worth.

Run from the repo root (needs scikit-learn):  python3 scripts/content/deepen/b6_1_features.py
"""
from deepen_kit import *  # noqa: F403

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder

# ---------------------------------------------------------------------------
# Target encoding by hand: six deliveries, two folds
# ---------------------------------------------------------------------------
TOWN, MIN, FOLD = ["A", "A", "B", "A", "B", "C"], np.array([50, 40, 20, 30, 10, 30]), np.array([0, 0, 0, 1, 1, 1])
assert MIN.mean() == 30 and [MIN[FOLD == f].mean().round(2) for f in (0, 1)] == [36.67, 23.33]


def smooth(train, town, m=2):
    v = MIN[train & (np.array(TOWN) == town)]
    return (v.sum() + m * MIN[train].mean()) / (len(v) + m)


NAIVE = [smooth(np.ones(6, bool), t, 0) if TOWN.count(t) else 0 for t in TOWN]
OOF = [smooth(FOLD != f, t) for t, f in zip(TOWN, FOLD)]
print("naive", NAIVE, "out of fold", np.round(OOF, 2))
assert NAIVE == [40, 40, 15, 40, 15, 30] and np.allclose(np.round(OOF, 2), [25.56, 25.56, 18.89, 40.83, 31.11, 36.67])

# ---------------------------------------------------------------------------
# Real experiments
# ---------------------------------------------------------------------------


def naive_encode(cat, y, new, m=0):
    table = {c: (y[cat == c].sum() + m * y.mean()) / ((cat == c).sum() + m) for c in np.unique(cat)}
    return [np.array([table.get(v, y.mean()) for v in z])[:, None] for z in (cat, new)]


ENC = {}
for useful in (False, True):
    rows = []
    for s in range(20):
        r = np.random.default_rng(s)
        effect = r.normal(0, 5 if useful else 0, 300)
        make = lambda n: (r.integers(0, 300, n), r.normal(size=(n, 3)))
        (t, X), (tt, Xt) = make(1000), make(5000)
        f = lambda t, X: 30 + 4 * X[:, 0] - 3 * X[:, 1] + effect[t] + r.normal(0, 5, len(t))
        y, yt = f(t, X), f(tt, Xt)
        real = 30 + 4 * Xt[:, 0] - 3 * Xt[:, 1] + effect[tt]
        err = lambda A, B: np.sqrt(((RidgeCV(np.logspace(-2, 3, 12)).fit(A, y).predict(B) - real) ** 2).mean())
        a, b = naive_encode(t, y, tt)
        te = TargetEncoder(target_type="continuous", random_state=0)
        c, d = te.fit_transform(t[:, None], y), te.transform(tt[:, None])
        eye = np.eye(300)
        w = RidgeCV(np.logspace(-2, 3, 12)).fit(np.c_[X, a], y)
        rows.append([err(X, Xt), err(np.c_[X, a], np.c_[Xt, b]), err(np.c_[X, c], np.c_[Xt, d]), err(np.c_[X, eye[t]], np.c_[Xt, eye[tt]]), w.coef_[3], w.score(np.c_[X, a], y)])
    ENC[useful] = np.mean(rows, 0)
    print("encode", useful, ENC[useful].round(2))
assert ENC[False][1] > 1.5 * ENC[False][0] and near(ENC[False][2], ENC[False][0], 0.1) and ENC[True][2] < ENC[True][0]


def orders(n, r):
    """hour, distance, kitchen load, weekday -> minutes. Rush hours, rain on long ways, weekend"""
    h, km, load, day = r.uniform(0, 24, n), np.exp(r.normal(1, 0.6, n)), r.poisson(4, n), r.integers(0, 7, n)
    rain = r.random(n) < 0.3
    y = 12 + 3.5 * km + 9 * np.exp(-((h - 23.5 + 12) % 24 - 12) ** 2 / 6) + 2.5 * rain * km + 1.5 * np.maximum(load - 5, 0) + 5 * (day >= 5) + r.normal(0, 3, n)
    return h, km, load, day, rain.astype(float), y


STEPS = ["raw columns", "+ hour on a circle", "+ weekend yes/no", "+ rain times distance", "+ kitchen load above 5"]
GAIN = []
for s in range(15):
    r = np.random.default_rng(s)
    A, B = orders(800, r), orders(4000, r)

    def table(o, k):
        h, km, load, day, rain, _ = o
        c = [h, km, load, day, rain]
        if k > 0:
            c += [f(2 * np.pi * j * h / 24) for j in (1, 2, 3) for f in (np.sin, np.cos)]
        if k > 1:
            c += [(day >= 5).astype(float)]
        if k > 2:
            c += [rain * km]
        if k > 3:
            c += [np.maximum(load - 5, 0)]
        return np.column_stack(c)

    GAIN.append([[np.abs(m.fit(table(A, k), A[-1]).predict(table(B, k)) - B[-1]).mean() for k in range(5)]
                 for m in (make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 3, 12))), HistGradientBoostingRegressor(max_iter=150, learning_rate=0.08, random_state=0))])
GAIN = np.mean(GAIN, 0)
print("steps", GAIN.round(2))
FLOOR = 3 * np.sqrt(2 / np.pi)
assert all(np.diff(GAIN[0]) < 0)

CODE_TE = """import numpy as np
rng = np.random.default_rng(0)
n = 1000
town = rng.integers(0, 300, n)                                # 300 towns, about 3 deliveries each
y = 30 + 5 * rng.normal(size=n)                               # the minutes have NOTHING to do with the town
new_town, new_y = rng.integers(0, 300, 5000), 30 + 5 * rng.normal(size=5000)

def learn(town, y, m):                                        # smoothed mean per town
    table = {t: (y[town == t].sum() + m * y.mean()) / ((town == t).sum() + m) for t in np.unique(town)}
    return lambda towns: np.array([table.get(t, y.mean()) for t in towns])

def r2(a, b):
    return 1 - np.mean((a - b) ** 2) / np.var(b)

def use(column, new_column):                                  # one line: minutes = w * column + b
    w, b = np.polyfit(column, y, 1)
    return w, r2(w * column + b, y), r2(w * new_column + b, new_y)

naive = learn(town, y, 0)
print('                    weight   explained in training   on new data')
print('naive             : {:>5.2f} {:>22.0%} {:>13.0%}'.format(*use(naive(town), naive(new_town))))

fold = rng.permutation(n) % 5                                 # out of fold: nobody sees their own target
column = np.empty(n)
for k in range(5):
    column[fold == k] = learn(town[fold != k], y[fold != k], 10)(town[fold == k])
print('out of fold, m = 10: {:>5.2f} {:>21.0%} {:>13.0%}'.format(*use(column, learn(town, y, 10)(new_town))))"""

CODE_WORK = """import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, SplineTransformer, StandardScaler, TargetEncoder
rng = np.random.default_rng(0)

n = 1500
d = pd.DataFrame({'time': pd.Timestamp('2026-01-01') + pd.to_timedelta(rng.uniform(0, 120 * 24, n), unit='h'),
                  'km': np.exp(rng.normal(1, 0.6, n)), 'area': rng.choice(['market', 'lake', 'station'], n), 'town': rng.integers(0, 150, n).astype(str)})
hour = d.time.dt.hour + d.time.dt.minute / 60
effect = rng.normal(0, 4, 150)
minutes = 12 + 3.5 * d.km + 8 * np.exp(-(hour - 19) ** 2 / 4) + 5 * (d.time.dt.day_of_week >= 5) + effect[d.town.astype(int)] + rng.normal(0, 3, n)

def from_time(t):                                             # one date contains many features
    t = t.iloc[:, 0]
    return np.column_stack([t.dt.hour + t.dt.minute / 60, t.dt.day_of_week >= 5]).astype(float)

simple = ColumnTransformer([('num', StandardScaler(), ['km']), ('area', OneHotEncoder(), ['area'])])
rich = ColumnTransformer([('num', make_pipeline(FunctionTransformer(np.log1p), SplineTransformer(5)), ['km']),
                          ('area', OneHotEncoder(handle_unknown='ignore'), ['area']),
                          ('time', make_pipeline(FunctionTransformer(from_time), ColumnTransformer([('hour', SplineTransformer(9, extrapolation='periodic'), [0]), ('weekend', 'passthrough', [1])])), ['time']),
                          ('town', TargetEncoder(target_type='continuous', random_state=0), ['town'])])
for name, prep in (('distance and area only', simple), ('with the ideas of this chapter', rich)):
    scores = -cross_val_score(make_pipeline(prep, RidgeCV(np.logspace(-3, 3, 13))), d, minutes, cv=KFold(5, shuffle=True, random_state=0), scoring='neg_mean_absolute_error')
    print(f'{name:<31} mean error {scores.mean():.2f} minutes')
print(f'pure noise                      mean error {3 * np.sqrt(2 / np.pi):.2f} minutes')"""

c = Chapter("practical-ml", "01-feature-engineering-scaling")
c.after("u-story", callout("u-map", "key-idea", "What this chapter is about", r"""
In practice, good columns bring more than good models. Five parts:

1. **Look first:** what's in the column, and what's wrong with it?
2. **Numbers:** scale, bend, take the logarithm.
3. **Categories:** one-hot and target encoding, step by step.
4. **Time and history** without peeking into the future.
5. **New columns,** and what each one is worth.

You need linear regression (B2.1) and cross-validation (B1.7). A good place for a break is after part 3."""))
c.label({"u-what": "Part 1: A model only sees numbers", "u-scale": "Part 2: Three ways to scale", "u-cat": "Part 3: Categories, don't just number them", "u-time": "Part 4: Time goes in circles", "u-create": "Part 5: New columns bring the answer closer"})
c.after("u-what", compare("u-table-look", "Ten minutes with each column, before you calculate anything", ["Look at", "What you often find", "What to do"], [
    ["smallest and largest value", "age 0 and 999, distance −3", "turn impossible values into gaps (B6.2)"], ["most frequent values", "1 January 1970, 0, 99999", "somebody's code for 'unknown': ask"], ["number of different values", "only one, or all different", "throw out, or it's an ID"], ["the units", "800 m and 0.8 km mixed", "one unit for all"], ["the spelling", "Patna, patna, PATNA, Patna City", "small letters, trim, a list"],
    ["the course over time", "a jump in March", "a new form, a new sensor: ask"], ["relationship to the target", "almost perfect", "a leak? (B1.2)"]]))
c.after("u-viz-log", worked("u-we-hinge", "Let a straight line bend", [
    ("The problem", r"Up to 5 orders at the same time, the kitchen manages easily. From the 6th on, each additional one costs 1.5 minutes. A straight line can't have a bend."),
    ("The new column", r"$z = \max(0, \text{orders} - 5)$. For 3 orders: 0. For 5: 0. For 8: 3."),
    ("The model", r"minutes $= 12 + 0 \cdot \text{orders} + 1.5 \cdot z$. For 8 orders: $12 + 4.5 = 16.5$. Flat, and then rising!"),
    ("Where should the bend be?", r"Ask someone who knows. Or offer several bends (at 2, 5, 8, 12), and let ridge or the lasso choose."),
    ("The smooth version", r"*Splines* join together curved pieces without a visible bend. In scikit-learn: `SplineTransformer`. That's nearly always better than cutting into bins, because nothing jumps at the borders.")],
    "The model is still linear. Only its columns have become smarter. A ReLU network does the same thing, but it finds the bends by itself (C1.4)."))
c.after("u-target",
    compare("u-table-te", "Six deliveries: the same column, encoded wrongly and correctly", ["Town", "Minutes", "Fold", "Mean of the town (naive)", "From the other fold, smoothed"], [[t, str(y), "ab"[f], f"{a:g}", f"{b:.1f}"] for t, y, f, a, b in zip(TOWN, MIN, FOLD, NAIVE, OOF)]),
    worked("u-we-te", "Target encoding, step by step", [
        ("The naive way", r"Town A: $\frac{50 + 40 + 30}{3} = 40$. Town B: $15$. Town C has only *one* delivery: $30$."),
        ("What's wrong with it", r"For town C, the new column contains *exactly the target of this row*! And for B, half of it. The model learns: *this column knows the answer*. For new deliveries, it doesn't."),
        ("Out of fold", r"Divide the rows into two halves, a and b. Calculate the values for half a *only from half b*, and the other way round."),
        ("Row 1 (town A, fold a)", r"In half b, A has one delivery: 30 minutes. The mean of half b is $23.3$. Smoothed with $m = 2$: $\frac{30 + 2 \cdot 23.3}{3} = 25.6$."),
        ("Row 6 (town C, fold b)", r"In half a, there's no C at all. So the overall mean of half a: $36.7$. That's honest: *we know nothing about C*."),
        ("For new data", r"Now you may use *all* six rows for the table, because the new target isn't in there."),
        ("Remember", r"The same town gets different numbers in training. That looks strange, but it's right.")],
        "In scikit-learn, the TargetEncoder does all this in fit_transform. Careful: fit followed by transform on the same data is the naive way!"),
    compare("u-table-enc", "300 towns, 1,000 deliveries: distance to the true minutes (smaller is better), 20 repetitions", ["What to do with the town", "The town doesn't matter", "The town matters"], [
        ["leave it out", f"{ENC[False][0]:.2f}", f"{ENC[True][0]:.2f}"], ["naive target encoding", f"{ENC[False][1]:.2f}", f"{ENC[True][1]:.2f}"], ["target encoding out of fold", f"{ENC[False][2]:.2f}", f"{ENC[True][2]:.2f}"], ["one-hot with ridge", f"{ENC[False][3]:.2f}", f"{ENC[True][3]:.2f}"]]),
    worked("u-we-enc", "Reading the table", [
        ("The town doesn't matter", rf"The naive encoding does great harm: ${ENC[False][1]:.2f}$ instead of ${ENC[False][0]:.2f}$. The model gave this worthless column the weight ${ENC[False][4]:.2f}$!"),
        ("Out of fold", rf"${ENC[False][2]:.2f}$: practically as good as leaving it out. It notices that nothing's in there."),
        ("The town matters", rf"Everybody who uses it wins. The naive way (${ENC[True][1]:.2f}$) is again worse than out of fold (${ENC[True][2]:.2f}$)."),
        ("One-hot", rf"300 columns with ridge: ${ENC[True][3]:.2f}$. For *linear* models, it's even the best way here. Trees, however, have a hard time with 300 thin columns."),
        ("The warning sign", r"Naive target encoding always shows itself in the same way: wonderful in training, terrible in reality.")],
        "The more categories and the fewer rows per category, the more dangerous the naive way."))
c.after("u-viz-clock",
    worked("u-we-history", "\"Number of orders in the last 30 days\", without peeking", [
        ("The orders of a customer", r"3 March, 20 March, 28 March, 15 April. We're building the row for the order on 28 March."),
        ("The window", r"From 26 February to 27 March, *without* the day itself. In it: 3 and 20 March. The value is 2."),
        ("The classic mistake", r"Calculate *orders per customer* over the whole table: 4. In there is the order of 15 April, which hadn't happened yet on 28 March!"),
        ("How long since the last one?", r"8 days. Often even more useful than the number. And for new customers: a gap, not 0."),
        ("With pandas", r"Sort by time, then `groupby('customer')`, and `shift(1)` before every `rolling` or `expanding`: this pushes everything down by one row, so that the present row isn't included."),
        ("The test", r"Take one row, cut off the table at this moment, and calculate the feature again. Is it the same number? If not, you've peeked (B7.7).")],
        "Three numbers explain a surprising amount about customers: how long ago, how often, how much."))
c.after("u-create",
    compare("u-table-steps", "Delivery times, 800 orders: mean error in minutes on new orders (15 repetitions)", ["Columns", "Linear model (ridge)", "Gradient boosting"], [[n, f"{a:.2f}", f"{b:.2f}"] for n, a, b in zip(STEPS, *GAIN)] + [["pure noise, nobody can do better", f"{FLOOR:.2f}", f"{FLOOR:.2f}"]]),
    worked("u-we-steps", "Reading the table", [
        ("The linear model", rf"From ${GAIN[0][0]:.2f}$ to ${GAIN[0][4]:.2f}$ minutes. The model has stayed the same. Only four ideas about how a kitchen works have been added."),
        ("The largest step", rf"The hour on a circle: ${GAIN[0][0] - GAIN[0][1]:.2f}$ minutes. The rush is around midnight, and 23:30 and 0:30 lie at the opposite ends of the raw column."),
        ("The boosting", rf"Starts much better (${GAIN[1][0]:.2f}$), because it finds bends and combinations by itself. Our ideas don't help it at all (${GAIN[1][4]:.2f}$): it had already found them on its own."),
        ("The surprise", rf"At the end, the simple line (${GAIN[0][4]:.2f}$) is ahead of the boosting. If the columns are right, the simplest model is enough."),
        ("Do it like this", r"Add *one* idea at a time, and measure with the same folds. Keep it only if it helps. And write down what didn't work.")],
        "This table is the best page in any project report: it shows which knowledge was worth how much."))
c.after("r-code-scale", runnable("r-code-te", "A worthless column that explains everything", CODE_TE))
c.after("r-code-clock", runnable("r-code-work", "The way you'd do it at work: everything in one pipeline", CODE_WORK, ("numpy", "pandas", "scikit-learn")))
c.practices([
    ("calculator", r"Five deliveries: town X with 20 and 30 minutes, town Y with 50, and town Z with 10 and 40. Calculate for every row: (a) the naive target encoding, (b) *leave-one-out* (the mean of the *other* rows of the same town, and the mean of all other rows if there are none). Compare the two columns with the target: what strange pattern do you see in (b) within a town? Why do people therefore prefer folds?",
     r"""The mean of all is $30$.

**(a) naive:** X: $25, 25$. Y: $50$. Z: $25, 25$.

Row Y contains its own target.

**(b) leave-one-out:**

- X with 20: the other one, $30$. X with 30: $20$.
- Y with 50: no others, so the mean of the other four: $\frac{20 + 30 + 10 + 40}{4} = 25$.
- Z with 10: $40$. Z with 40: $10$.

**The pattern:** within a town, the new column is exactly the *reverse* of the target! The row with the small target gets the large value. A clever model (a tree, for example) discovers: *within the same town, a low code means a high target*. So the target has leaked again, only with the opposite sign.

This is because the mean of the others is $\frac{\text{sum} - y}{n - 1}$: if you know the sum of the town, you can calculate $y$.

**With folds,** several rows of a town get the same value, calculated from a completely different part of the data. The pattern within a town disappears (nearly). Add smoothing, and it's safe enough for practice."""),
    ("help", r"**An open problem. There's no recipe this time.** A bakery chain with 40 shops wants to know every evening how many loaves of 12 kinds to bake for each shop tomorrow. You have 3 years of till receipts (time, shop, article, amount), the opening hours, and access to anything that's public. Unsold bread is thrown away in the evening, and if a kind is sold out at 3 p.m., the till notes nothing. Make a list of the 15 features you'd build first, in order. For each of them: what's the idea behind it, and can you know it on the evening before? Which trap is hidden in the target?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**The trap in the target comes first.** The till shows *sales*, not *demand*. If the rye bread was sold out at 3 p.m., it says 24, but perhaps 35 people wanted some. A model that learns from it bakes 24 again, and it's sold out again: the shortage confirms itself. So:

- For each day, shop and kind: *when was the last one sold?* If it was long before closing time, mark the day as *sold out*.
- Estimate the demand for such days: how many loaves are usually sold after 3 p.m., on days without a shortage? Or leave these days out of the training, and correct the mean.

**The list, roughly by importance:**

1. Demand on the same weekday, the last 4 weeks (median). *The simplest baseline.*
2. Weekday.
3. Public holiday tomorrow / the day after tomorrow / yesterday. (Before a holiday, people buy double.)
4. Shop, as target encoding or one-hot.
5. Kind of bread.
6. Shop × weekday (in the office district, Saturday is dead).
7. Trend: the last 2 weeks compared with the 6 before.
8. School holidays.
9. Weather *forecast* for tomorrow: rain, temperature. Careful: train with the *forecasts* of that time, not with the measured weather! That wasn't known the evening before.
10. Time of the year, on a circle.
11. Special offer tomorrow (from the marketing calendar).
12. Beginning or end of the month (salary day).
13. Building site or road closure in front of the shop.
14. Sold out yesterday? (Some come back today.)
15. Event nearby: market, football match.

**Known on the evening before?** Numbers 1–8, 10–12: yes. 9: only as a forecast. 13 and 15: only if someone enters it. The *number of customers tomorrow*: wonderful, and unknown. Out!

**Test:** always train on the past, and test on the following weeks (growing windows). Compare with number 1 alone, and with *what the shop manager would have ordered*: she knows things that aren't in any table. Show her the ten days with the largest differences. That's where the next features come from.

**The goal isn't the smallest mean error.** A loaf too many costs the ingredients, and a loaf too few costs the profit and perhaps a customer. So predict a *quantile* (B7.4), not the mean. And a croissant from yesterday is worthless, but a rye bread isn't."""),
], keep=3)
c.maths([
    (r"The bend $z = \max(0, x - 12)$. The model: $\hat y = 5 + 0.5x + 2z$. What does it predict for $x = 15$?", "18.5", 0.001, r"$5 + 7.5 + 2 \cdot 3$"),
    (r"In the *other* folds, a town has 3 deliveries with the sum 90. The overall mean there is 20, and $m = 2$. What's the out-of-fold code?", "26", 0.001, r"$\frac{90 + 2 \cdot 20}{5}$"),
    (r"A customer ordered on days 3, 10, 24 and 31. For the row of day 31: how many orders in the 14 days *before* it (days 17 to 30)?", "1", 0.001, "Only day 24."),
    (r"A column with the quartiles $Q_1 = 10$ and $Q_3 = 30$ and the median 18. What does the value 58 become with robust scaling?", "2", 0.001, r"$\frac{58 - 18}{20}$"),
], keep=5)
c.coding([
    ("Write `out_of_fold(categories, targets, folds, m)`: the encoded column for the training data. For each row, use only the rows of the OTHER folds: `(sum of the targets of this category + m · mean of these other rows) / (number + m)`. Round to 2 decimals.",
     "def out_of_fold(categories, targets, folds, m):\n    # TODO\n    pass\n\nprint(out_of_fold(['A', 'A', 'B', 'A', 'B', 'C'], [50, 40, 20, 30, 10, 30], [0, 0, 0, 1, 1, 1], 2))",
     "def out_of_fold(categories, targets, folds, m):\n    result = []\n    for c, f in zip(categories, folds):\n        others = [(d, t) for d, t, g in zip(categories, targets, folds) if g != f]\n        mean = sum(t for _, t in others) / len(others)\n        same = [t for d, t in others if d == c]\n        result.append(round((sum(same) + m * mean) / (len(same) + m), 2))\n    return result\n\nprint(out_of_fold(['A', 'A', 'B', 'A', 'B', 'C'], [50, 40, 20, 30, 10, 30], [0, 0, 0, 1, 1, 1], 2))",
     "_c, _t, _f = ['A', 'A', 'B', 'A', 'B', 'C'], [50, 40, 20, 30, 10, 30], [0, 0, 0, 1, 1, 1]\nassert out_of_fold(_c, _t, _f, 2) is not None, 'nothing is returned yet'\nassert out_of_fold(_c, _t, _f, 2) == [25.56, 25.56, 18.89, 40.83, 31.11, 36.67]\n_u = [999, 40, 20, 30, 10, 30]\nassert out_of_fold(_c, _u, _f, 2)[:3] == [25.56, 25.56, 18.89], 'a row must never see its own target, nor its own fold'\nassert out_of_fold(['x', 'x', 'y'], [10, 20, 60], [0, 1, 2], 1) == [30.0, 22.5, 15.0]",
     ["For each row: first collect the pairs (category, target) of the other folds.", "The mean is also calculated only from these."]),
], keep=2)
s = c.block("u-summary")["data"]["points"]
for p in ("Look at each column for ten minutes before you calculate.", "Features from the history may only use what was known at that moment.", "Add one idea at a time, and measure what it's worth."):
    if p not in s:
        s.append(p)
c.save()
