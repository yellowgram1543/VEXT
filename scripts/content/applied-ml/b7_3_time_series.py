"""
Generates B7.3 "Time Series: When the Order Matters" (in our own words).

Run from the repo root (needs scikit-learn for the experiments):
    python3 scripts/content/applied-ml/b7_3_time_series.py
Check with scripts/content/verify_chapter.py.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from chapter_kit import *  # noqa: E402,F403

import numpy as np

MODULE, SLUG = "applied-ml", "03-time-series"

# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
MINI = np.array([10, 20, 12, 13, 23, 15, 16, 26, 18])
_t = np.convolve(MINI, np.ones(3), "valid") / 3
assert _t.tolist() == [14, 15, 16, 17, 18, 19, 20] and (MINI[1:-1] - _t).tolist() == [6, -3, -3, 6, -3, -3, 6]
assert (MINI[3:] - MINI[:-3]).tolist() == [3] * 6


def acf(x, k):
    d = np.asarray(x, float) - np.mean(x)
    return float((d[k:] * d[:len(d) - k]).sum() / (d * d).sum())


assert acf([1, 3] * 4, 1) == -0.875 and acf([1, 3] * 4, 2) == 0.75
assert near(0.6 ** 5, 0.078, 0.001) and near(364 * 0.4 / 1.6, 91) and near(8 / math.sqrt(364), 0.42) and near(8 / math.sqrt(91), 0.84)
assert near(math.log(1.2), 0.18) and near(math.log(120) - math.log(100), math.log(240) - math.log(200))

# ---------------------------------------------------------------------------
# Real experiments
# ---------------------------------------------------------------------------
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_score

WEEK = np.array([0, -8, -4, 2, 10, 30, -30])


def stall(seed, n=364):
    """One year of cups: a slow trend, a weekly pattern, and a rest that remembers yesterday."""
    r, rest = np.random.default_rng(seed), np.zeros(n)
    for i in range(1, n):
        rest[i] = 0.6 * rest[i - 1] + 8 * r.normal()
    return 120 + 0.15 * np.arange(n) + WEEK[np.arange(n) % 7] + rest


Y = stall(0)
BARS = [round(float(v)) for v in Y[:28]]
ACF = [round(acf(Y, k), 2) for k in range(1, 22)]
print("acf", ACF)
assert ACF[6] == 0.80 and max(ACF[:6]) < 0.41 and ACF[13] > 0.7

_all = []
for s in range(10):
    y, t = stall(s), np.arange(364)
    X, forest = np.c_[t, t % 7], RandomForestRegressor(100, random_state=0)
    walk, mae = TimeSeriesSplit(5, test_size=28), "neg_mean_absolute_error"
    n = np.arange(14, 364)
    lags = np.c_[y[n - 7], y[n - 14], np.eye(7)[n % 7], n]
    lag1 = np.c_[y[n - 1], lags]
    _all.append([-cross_val_score(m, A, b, cv=c, scoring=mae).mean() for m, A, b, c in (
        (forest, X, y, KFold(5, shuffle=True, random_state=0)), (forest, X, y, walk), (Ridge(), lags, y[n], walk), (Ridge(), lag1, y[n], walk))] + [np.abs(y[7:] - y[:-7])[-140:].mean()])
SHUFFLED, HONEST, RIDGE7, RIDGE1, NAIVE = [round(float(v), 1) for v in np.mean(_all, 0)]
print("forest shuffled, walk-forward; ridge with lag 7, with lag 1; same day last week:", SHUFFLED, HONEST, RIDGE7, RIDGE1, NAIVE)

_w, _d = [], []
for s in range(1000):
    a, b = np.random.default_rng(s).normal(size=(2, 200))
    _w.append(abs(np.corrcoef(a.cumsum(), b.cumsum())[0, 1]))
    _d.append(abs(np.corrcoef(a, b)[0, 1]))
WALKS = [round(float(np.mean(_w)), 2), round(100 * np.mean(np.array(_w) > 0.5)), round(float(np.mean(_d)), 2), round(100 * np.mean(np.array(_d) > 0.5))]
print("random walks", WALKS)

TRACE = """cups = [100, 110, 105, 120, 130]
t = 3
lag1 = cups[t - 1]
mean_right = sum(cups[t-2:t]) / 2
mean_leak = sum(cups[t-1:t+1]) / 2"""

CODE_PARTS = """import numpy as np
rng = np.random.default_rng(1)
n, week = 140, np.array([0, -8, -4, 2, 10, 30, -30])
cups = 120 + 0.3 * np.arange(n) + week[np.arange(n) % 7] + 4 * rng.normal(size=n)

trend = np.convolve(cups, np.ones(7) / 7, 'valid')            # mean of 7 days: every weekday is in it once
rest = cups[3:-3] - trend                                     # the first and the last 3 days have no trend
weekday = np.arange(3, n - 3) % 7
pattern = np.array([rest[weekday == d].mean() for d in range(7)])
noise = rest - pattern[weekday]

print('trend at the start and at the end:', trend[0].round(1), trend[-1].round(1))
print('slope per day:', round((trend[-1] - trend[0]) / (len(trend) - 1), 2), ' (true: 0.3)')
print('weekday   found   true')
for d, name in enumerate(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']):
    print(f'{name:<8} {pattern[d]:>6.1f} {week[d]:>6}')
print(f'spread: everything {cups.std():.1f}, what is left {noise.std():.1f}')"""

CODE_WALK = """import numpy as np

def correlation(a, b):
    return abs(np.corrcoef(a, b)[0, 1])

levels, steps = [], []
for seed in range(500):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=(2, 200))                          # two series that have NOTHING to do with each other
    levels.append(correlation(a.cumsum(), b.cumsum()))        # as random walks: yesterday plus a coin toss
    steps.append(correlation(np.diff(a.cumsum()), np.diff(b.cumsum())))
levels, steps = np.array(levels), np.array(steps)
print(f'random walks:       mean |correlation| {levels.mean():.2f}, above 0.5 in {np.mean(levels > 0.5):.0%} of the cases')
print(f'their differences:  mean |correlation| {steps.mean():.2f}, above 0.5 in {np.mean(steps > 0.5):.0%} of the cases')"""

CODE_LIB = """import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_score

rng = np.random.default_rng(0)
days = pd.date_range('2025-01-06', periods=364)
rest = np.zeros(364)
for i in range(1, 364):
    rest[i] = 0.6 * rest[i - 1] + 8 * rng.normal()
table = pd.DataFrame({'cups': 120 + 0.15 * np.arange(364) + np.array([0, -8, -4, 2, 10, 30, -30])[days.weekday] + rest}, index=days)

table['same day last week'] = table['cups'].shift(7)          # shift: every value moves DOWN by 7 rows
table['mean of last 7'] = table['cups'].shift(1).rolling(7).mean()     # first shift, and only then the mean!
table['weekday'] = table.index.weekday
print(table.iloc[7:10].round(1).to_string())

table['day'] = np.arange(364)
table = table.dropna()                                        # the first rows have no past
X = pd.get_dummies(table.drop(columns='cups'), columns=['weekday'], dtype=float)
forest = RandomForestRegressor(50, random_state=0)            # only knows the date
for name, model, columns in (('forest, date', forest, ['day'] + [c for c in X.columns if 'weekday' in c]), ('ridge with lags', RidgeCV(), list(X.columns))):
    for how, cv in (('shuffled', KFold(5, shuffle=True, random_state=0)), ('walk-forward', TimeSeriesSplit(5, test_size=28))):
        e = -cross_val_score(model, X[columns], table['cups'], cv=cv, scoring='neg_mean_absolute_error').mean()
        print(f'{name:<16} {how:<13} error {e:5.1f}')"""

G, W = {"value": 0, "label": "·"}, lambda n: {"value": 0, "label": n}
_split = [[W("round")] + [W(f"wk {i}") for i in range(1, 9)]]
for r in range(4):
    _split.append([W(str(r + 1))] + [{"value": 1, "label": "learn"} if i < 4 + r else {"value": 2, "label": "test", "highlight": True} if i == 4 + r else G for i in range(8)])

UNDERSTAND = [
    story("The Perfect Prophet", r"""The helper bursts in with a sheet of paper. "I can see the future! I've trained a model on last year's cups. Only the date goes in. The average error is 8 cups!"

The niece whistles. "Not bad. How did you test it?"

"By the book! I shuffled all the days, put a fifth of them aside, and trained with the rest."

"So when you predicted the 14th of March, your model already knew the 13th *and* the 15th?"

"Of course. They were in the training data."

"And tomorrow, when you want to predict tomorrow, will you know the day *after* tomorrow?"

The helper opens his mouth and closes it again.

Meena pushes a glass of chai across the counter to him. "You haven't predicted anything, my dear. You've filled in a gap. Any child can do that: you look left, you look right, and you write down something in the middle." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
Until now, the order of the rows didn't matter. You could shuffle them, and nothing changed. If your data come from a calendar, that's over. Five parts:

1. **Three layers:** trend, season and rest.
2. **Memory:** how strongly does today depend on yesterday?
3. **Standing still:** why two series that have nothing to do with each other look related.
4. **Lags:** how to turn a series into an ordinary table, without looking into the future.
5. **Walk forward:** how to test honestly.

You need the correlation (A5.6), leakage (B1.2), and cross-validation (B1.7). The next chapter, B7.4, is then about the forecasts themselves. A good place for a break is after part 3."""),
    callout("u-layers", "definition", "Part 1: Three layers", r"""
A **[[time series]]** is a list of measurements with a fixed order: cups per day, temperature per hour, heartbeats, share prices.

Nearly every series is made of three layers:

- **[[Trend]]:** the slow, long movement. The stall is becoming better known.
- **[[Seasonality]]:** a pattern that repeats with a *fixed* period. Every Saturday is strong. Every December is cold. (The word is also used for the week and the day!)
- **Rest:** everything else. Rain, a broken stove, chance.

$$y_t = T_t + S_t + R_t$$

The small $t$ is the number of the day. To take a series apart like this is called *decomposition*."""),
    viz("u-viz-bars", "Four weeks at the stall: cups per day", "distribution", {
        "labels": [d if i % 7 != 5 else "SAT" for i, d in enumerate(["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"] * 4)], "values": BARS, "xAxisLabel": "day", "yAxisLabel": "cups"}),
    viz("u-viz-layers", "Build a series yourself", "function-plot", {
        "x": {"min": 0, "max": 42, "label": "day"}, "y": {"min": 60, "max": 220, "label": "cups"},
        "params": [{"name": "g", "min": -1, "max": 2, "step": 0.1, "value": 0.8, "label": "growth per day"}, {"name": "s", "min": 0, "max": 40, "step": 1, "value": 20, "label": "strength of the week"}],
        "functions": [{"expr": "120+g*x+s*sin(2*pi*x/7)", "label": "trend + season", "color": PURPLE}, {"expr": "120+g*x", "label": "trend only", "color": ORANGE, "dashed": True}],
        "instructions": "First set the strength of the week to 0: only the trend remains. Then set the growth to 0: only the season remains, and it always swings around the same height. Real weeks aren't such smooth waves, but the idea is the same."}),
    callout("u-how", "note", "How do you separate the layers?", r"""
The trick is an average over *exactly one period*:

1. **Trend:** for each day, take the mean of the 7 days around it (3 before, the day itself, 3 after). Every weekday is in it exactly once, so the weekly pattern cancels out. This is the **[[moving average]]**.
2. **Season:** subtract the trend. Then take the mean of all Mondays, all Tuesdays, and so on.
3. **Rest:** subtract both.

If the period is even (12 months), the window has no middle. Then you take 13 values, and count the first and the last one only half."""),
    worked("u-we-parts", "Taking a small series apart by hand", [
        ("The data", r"A mini-week with only 3 days, three times: $10, 20, 12 \mid 13, 23, 15 \mid 16, 26, 18$."),
        ("The trend", r"Always the mean of 3: $\frac{10 + 20 + 12}{3} = 14$, $\frac{20 + 12 + 13}{3} = 15$, then $16, 17, 18, 19, 20$. A perfect line: one cup more per day."),
        ("Without the trend", r"$20 - 14 = 6$, $12 - 15 = -3$, $13 - 16 = -3$, $23 - 17 = 6$, and so on."),
        ("The season", r"First day: $-3$. Second day: $+6$. Third day: $-3$. Together: 0, as it should be."),
        ("The rest", r"$0$ everywhere. Our example was that tidy. In real life, this is where the surprises are.")],
        "The first and the last day have no trend value, because a neighbour is missing. That isn't a mistake, but the price of looking to both sides."),
    worked("u-we-log", "When the waves grow with the sea", [
        ("The situation", r"In the first year, 100 cups on a normal day, and 120 at a festival. Two years later: 200 and 240."),
        ("Subtract", r"The festival brings 20 cups, and later 40. The season isn't constant!"),
        ("Divide", r"$\frac{120}{100} = 1.2$ and $\frac{240}{200} = 1.2$. In *percent*, it's constant: $+20\%$."),
        ("The model for this", r"$y_t = T_t \cdot S_t \cdot R_t$. *Multiplicative* instead of additive."),
        ("The trick", r"Take the logarithm: $\ln y_t = \ln T_t + \ln S_t + \ln R_t$. Now it's additive again! The festival is always $+\ln 1.2 \approx 0.18$.")],
        "Sales, visitors and prices are nearly always multiplicative. If the ups and downs in the picture grow together with the level, take the logarithm first."),

    callout("u-memory", "definition", "Part 2: How much does today remember?", r"""
You know the correlation between two columns. Now we take *the same* column twice, but shifted: today against yesterday. That's the **[[autocorrelation]]** with **[[lag]]** 1. With lag 7: today against the same weekday last week.

$$r_k = \frac{\sum_{t=k+1}^{n} (y_t - \bar y)(y_{t-k} - \bar y)}{\sum_{t=1}^{n} (y_t - \bar y)^2}$$

- $r_1$ large: whoever knows yesterday knows a lot about today.
- $r_7$ large: there's a weekly pattern.
- All of them near 0: the series has no memory. No model that only knows the past can make anything out of it. (*White noise*.)

For chance, there's a rule of thumb: values between $-\frac{2}{\sqrt n}$ and $\frac{2}{\sqrt n}$ mean nothing."""),
    worked("u-we-acf", "Autocorrelation by hand", [
        ("The data", r"The helper cleans the stove every second day. Bad mood, good mood: $1, 3, 1, 3, 1, 3, 1, 3$."),
        ("Distances from the mean", r"The mean is 2: $-1, 1, -1, 1, -1, 1, -1, 1$."),
        ("Below the line", r"The sum of the squares: $8$."),
        ("Lag 1", r"Each with its predecessor: 7 products, each of them $-1$. $r_1 = \frac{-7}{8} \approx -0.88$. If yesterday was good, today is bad."),
        ("Lag 2", r"6 products, each of them $+1$. $r_2 = \frac68 = 0.75$. Like the day before yesterday!")],
        "Why not exactly -1 and 1? At the edge, there are fewer pairs, but below the line, there are always all 8 squares. With long series, you don't notice this any more."),
    viz("u-viz-acf", "Autocorrelation of one year at the stall", "distribution", {"labels": [str(k) for k in range(1, 22)], "values": ACF, "xAxisLabel": "lag in days", "yAxisLabel": "autocorrelation"}),
    predict("u-prediction-acf", "Look at the bars: the values at 7, 14 and 21 stick out. But all the others are above 0, too, and never really fall to 0. Where does that come from?", ["From a second season of 3 days", "From the trend: days that are close to each other lie on the same side of the mean", "From rounding", "From too few data"], 1,
        "In spring, all the days are below the yearly mean, and in autumn, all are above it. So neighbours have the same sign, even without any real memory. A trend makes *all* the autocorrelations large. So take it away first, and only then look for patterns."),
    worked("u-we-eff", "365 days aren't 365 examples", [
        ("The question", r"What's the mean of the rest, and how exactly do we know it? Its spread is $8$, and there are $364$ days."),
        ("If all the days were independent", r"Standard error: $\frac{8}{\sqrt{364}} \approx 0.42$ (A5.8)."),
        ("But they aren't", r"Today resembles yesterday, with $r_1 = 0.6$. A rainy week isn't 7 independent pieces of evidence for bad business, but rather one or two."),
        ("The effective number", r"For a memory that fades evenly: $n \cdot \frac{1 - r_1}{1 + r_1} = 364 \cdot \frac{0.4}{1.6} = 91$."),
        ("The honest uncertainty", r"$\frac{8}{\sqrt{91}} \approx 0.84$. Twice as large!")],
        "Every formula with a square root of n assumes independent examples. With a time series, it's far too optimistic. That also holds for A/B tests over several days."),

    viz("u-viz-fade", "How quickly is a shock forgotten?", "function-plot", {
        "x": {"min": 0, "max": 21, "label": "days later"}, "y": {"min": 0, "max": 1.05, "label": "what is left of it"},
        "params": [{"name": "r", "min": 0.05, "max": 0.99, "step": 0.01, "value": 0.6, "label": "memory from day to day"}],
        "functions": [{"expr": "r^x", "label": "remaining share", "color": PURPLE}],
        "points": [{"x": "7", "y": "r^7", "label": "after a week", "color": ORANGE}],
        "instructions": "With a memory of 0.6, only 3% of a bad day is left after a week. So for a forecast two weeks ahead, yesterday is of hardly any use. At 0.9, it's still 48%. And at 0.99, the series nearly never forgets: this is almost a random walk, which you'll meet in the next part."}),
    callout("u-stationary", "definition", "Part 3: Standing still", r"""
A model learns rules from the past, and hopes that they'll also hold tomorrow. For this, the series has to stay the same kind of thing: the same mean, the same spread, the same memory, no matter whether you look at March or at October. Such a series is called **[[stationary]]**.

A series with a trend isn't stationary: its mean wanders. With a season, neither: Saturdays are different.

The remedy is surprisingly simple. Instead of the values, look at the *changes*. That's called **[[differencing]]**:

- $y_t - y_{t-1}$ removes a straight trend.
- $y_t - y_{t-7}$ removes a weekly pattern (and a straight trend becomes a constant).

Both together are possible, too. But no more than necessary: each unnecessary difference adds new noise."""),
    worked("u-we-diff", "Differences by hand", [
        ("Straight trend", r"$10, 12, 14, 16 \to 2, 2, 2$. The trend is gone. What's left is the speed."),
        ("The mini-week, lag 1", r"$10, 20, 12, 13, 23, 15 \to 10, -8, 1, 10, -8$. The trend is gone, but the season is still there."),
        ("The mini-week, lag 3", r"$13 - 10 = 3$, $23 - 20 = 3$, $15 - 12 = 3$, always 3. *Everything* is gone except the growth per period."),
        ("And back again", r"The last known value plus the predicted change. If the last three days were $16, 26, 18$, the next ones are $19, 29, 21$.")],
        "You predict the change, and then add it to what you already know. That's also the trick that makes trees able to follow a trend. We'll come to that in part 4."),
    callout("u-spurious", "warning", "Two drunks and their secret friendship", r"""
A *random walk*: each day, you go one step from where you were yesterday, in a random direction. Share prices behave nearly like this.

We've created 1,000 *pairs* of random walks with 200 days each. The two walks of a pair have nothing to do with each other: different dice. Then we measured their correlation (without the sign)."""),
    compare("u-table-walks", "1,000 pairs of independent random walks", ["Measured with", "Mean correlation", "Above 0.5"], [["the values themselves", f"{WALKS[0]:.2f}", f"{WALKS[1]}%"], ["the daily changes", f"{WALKS[2]:.2f}", f"{WALKS[3]}%"]]),
    callout("u-spurious2", "note", "Why does this happen?", rf"""
More than a third of the pairs have a correlation above 0.5, although there's nothing there! A wandering series spends long periods above its mean, and long ones below it. Two such series only have to be on the same side for a long time by chance, and the correlation is large. In truth, you haven't got 200 independent examples, but only a handful.

This is the reason for the famous nonsense correlations: for ten years, the consumption of margarine and the number of divorces fell side by side. Neither caused the other. Both simply went down.

**The rule:** never compare the *levels* of two wandering series, but their *changes*. If the changes are related as well ({WALKS[2]:.2f} would be chance here), it becomes interesting."""),
    quick("u-qc-diff", r"A series grows by 2 cups per day, and has a perfect weekly pattern. What do you get for $y_t - y_{t-7}$, every day?", "14", r"The weekly pattern cancels out. What's left is the growth in 7 days: $7 \cdot 2 = 14$."),

    callout("u-lags", "definition", "Part 4: From a series to a table", r"""
Now comes the most practical idea of the chapter. A model like ridge or a random forest wants a table with rows and columns. So we build one: **each day becomes a row, and its past becomes the columns.** These are **[[lag features]]**:

- the value 1 day ago, 7 days ago, 14 days ago
- the mean of the last 7 days, their spread, their maximum
- the calendar: weekday, month, holiday, days until the festival
- things that you know *in advance*: a planned advertisement, the weather *forecast*

After that, everything you know from Part B works again. In many forecasting competitions, exactly this has won: gradient boosting (B4.3) with well-made lag features.

There's only one iron rule: **in the row for day $t$, there may only be things that you'll really know when you make the forecast.**"""),
    worked("u-we-table", "Building the table by hand", [
        ("The series", r"Monday to Friday: $100, 110, 105, 120, 130$ cups."),
        ("The row for Wednesday", r"Yesterday: $110$. The day before: $100$. Mean of the last two: $105$. Target: $105$."),
        ("The row for Thursday", r"Yesterday: $105$. The day before: $110$. Mean: $107.5$. Target: $120$."),
        ("The row for Friday", r"$120$, $105$, mean $112.5$. Target: $130$."),
        ("Monday and Tuesday", r"They have no complete past. These rows drop out."),
        ("The classic mistake", r"A mean *including today*: on Thursday, $\frac{105 + 120}{2} = 112.5$. The target is hidden inside! The model calculates it back: $2 \cdot 112.5 - 105 = 120$. Error 0, and totally useless.")],
        "In pandas: first shift, then the mean. Never the other way round."),
    worked("u-we-horizon", "How far ahead do you want to see?", [
        ("The situation", r"The milk has to be ordered a week in advance. So Meena wants to know *today* how many cups she'll sell in 7 days. This distance is called the **horizon**."),
        ("May I use the value of the day before?", r"For next Friday, that would be next Thursday. Nobody knows it yet. No!"),
        ("The smallest permitted lag", r"$7$, exactly the horizon. So lag 7, 8, 14, and so on. And for means: the 7 days that end with *today*."),
        ("What does it cost?", rf"In our experiment: with yesterday's value, the average error is ${RIDGE1}$ cups. Without it: ${RIDGE7}$."),
        ("The conclusion", r"The larger error is the *honest* one. Whoever promises the smaller one for a forecast a week ahead has made a mistake.")],
        "First ask: when is the decision made, and what's known at that moment? Only then build features."),
    callout("u-trees", "warning", "Trees can't climb", r"""
A decision tree (B3.5) always answers with a mean of training targets. So a random forest that has seen at most 180 cups will *never* predict 190, no matter how clearly the trend goes upwards. The same holds for gradient boosting and kNN.

Two remedies:

1. **Predict the change** instead of the value: *how much more than on the same day last week?* The changes stay in the same range, even if the level climbs.
2. Remove the trend with a simple model, and let the forest learn the rest.

A linear model can go on climbing. But it does so for ever, and that's dangerous, too: no stall sells a million cups."""),

    callout("u-walk", "definition", "Part 5: Walk forward", r"""
Back to the helper. He shuffled the days. So his model knew the neighbours of each test day, on both sides, and only had to fill in the gap between them.

The honest test imitates real life: **always learn from the past, and test with the future.** Then move on a little, and do it again. This is called **[[walk-forward validation]]** (or *backtesting*):

1. Learn with weeks 1 to 4, and test with week 5.
2. Learn with weeks 1 to 5, and test with week 6.
3. And so on. At the end: the mean of the errors.

If your horizon is 7 days, leave a *gap* between learning and testing as well, if your features or targets reach into it."""),
    viz("u-viz-split", "Four rounds of walking forward", "grid", {"rows": 5, "cols": 9, "showLabels": True, "colorScale": {"min": 0, "max": 2, "startColor": "#ffffff", "endColor": "#D9A5E8"}, "cells": _split}),
    compare("u-table-honest", "The same data, 10 repetitions: average error in cups", ["Model", "Test", "Error"], [
        ["Forest with the date", "shuffled", f"{SHUFFLED}"], ["Forest with the date", "walk-forward", f"{HONEST}"], ["Same day last week (no model)", "walk-forward", f"{NAIVE}"], ["Ridge with lags of 7 and more", "walk-forward", f"{RIDGE7}"], ["Ridge, also with yesterday", "walk-forward", f"{RIDGE1}"]]),
    worked("u-we-honest", "Reading the table", [
        ("The dream", rf"${SHUFFLED}$ cups. That's the helper's number."),
        ("The truth", rf"${HONEST}$ cups. Same model, same data, only an honest test. The error is {round(100 * (HONEST / SHUFFLED - 1))}% larger."),
        ("The comparison", rf"Simply copying last week gives ${NAIVE}$. So the forest is hardly better than a model without any learning!"),
        ("The simple model", rf"Ridge with the right columns: ${RIDGE7}$. Clearly better than the forest, because it can follow the trend."),
        ("The danger", r"Judged by the shuffled test, the forest would have looked better than the honest ridge. You'd have chosen the wrong model.")],
        "A wrong test doesn't only give a wrong number. It also makes you choose the wrong model."),
    counter("u-counter", "More data are always better",
        "For the forecast for next week, I train with all the 12 years that we have. The more, the better.",
        "Only if the world has stayed the same. 12 years ago, the stall had other prices, other neighbours, and no delivery service. Old data teach the model rules that no longer hold. So test it: once with everything (a growing window), and once with only the last year (a sliding window of fixed length). The walk-forward test tells you which one is better. A compromise: keep everything, but give old examples less weight."),
    fill("u-fill", "Your turn: a mini-week with 3 days", [
        r"The series: $5, 11, 8, 8, 14, 11, 11, 17, 14$.",
        (r"The first value of the moving average over 3 days: $\frac{5 + 11 + 8}{3} = \;?$", "8"),
        (r"The second one: $\frac{11 + 8 + 8}{3} = \;?$", "9"),
        (r"So the second day of the mini-week lies above the trend by $11 - 8 = \;?$", "3"),
        (r"All the differences with lag 3 are equal to $\;?$", "3"),
        (r"So what will the next value be, after $11, 17, 14$?", "14")],
        r"The trend rises by 1 per day, so by 3 per mini-week. The next first day is $11 + 3 = 14$."),
    compare("u-table", "Everything at a glance", ["Problem", "How you see it", "What helps"], [
        ["Trend", "the mean wanders, all lags are large", "difference with lag 1, or a line"], ["Season", "peaks at 7, 14, 21", "difference with lag 7, or the weekday as a feature"], ["Growing waves", "the spread grows with the level", "logarithm"],
        ["Peeking", "suspiciously small error", "shift first, respect the horizon"], ["Shuffled test", "neighbours in the training data", "walk-forward"]]),
    pitfall("u-pitfall-scale", "I scale the whole series first (mean 0, spread 1), and then I split it into past and future.",
        "Then the mean and the spread of the *future* are already in there. If the stall doubles its sales in autumn, the scaled numbers from spring already whisper: \"it'll go up, you're far below the mean\". Calculate the mean and the spread only from the past, in each round anew. A pipeline (B6.3) with `TimeSeriesSplit` does this for you. The same holds for filling gaps: only fill them with *earlier* values, never by interpolating between before and after."),
    pitfall("u-pitfall-centered", "I use the centred moving average from part 1 as a feature.",
        "It looks 3 days into the future! It's right for *understanding* the past, where the future of each day is already known. As a *feature* for a forecast, only means are allowed that end before the forecast. The same tool, two purposes, and only one of them is honest."),
    deeper("u-deeper", "Partial autocorrelation, tests for stationarity, and several seasons", r"""
**Who remembers whom?** If each day depends only on the day before, with 0.6, then $r_2 = 0.36$ and $r_3 = 0.216$, although the day before yesterday has no *direct* influence at all. The **partial autocorrelation** asks: what does lag 2 still explain, if lag 1 is already known? Here: 0. You calculate it as the last weight of a regression on $y_{t-1}, \dots, y_{t-k}$. It tells you how many lags are really needed.

**Is it a random walk?** In $y_t = \phi\, y_{t-1} + \varepsilon_t$, everything depends on $\phi$. For $|\phi| < 1$, each shock fades away ($\phi^k$), and the variance stays at $\frac{\sigma^2}{1 - \phi^2}$. For $\phi = 1$, nothing is ever forgotten, and the variance grows without limit as $t \sigma^2$. The *Dickey–Fuller test* checks whether $\phi = 1$ can be ruled out. Be careful: the usual t-table doesn't hold here, exactly because the series wanders. Its counterpart, *KPSS*, begins with the opposite assumption. If the two contradict each other, you probably have too few data.

**Cointegration.** Two random walks can really belong together: a drunk and his dog on a lead. Each of them wanders, but their *distance* remains stationary. If you find such a combination, a regression of the levels is allowed again. (Clive Granger got the Nobel Prize for this idea in 2003.)

**Several seasons at once.** Electricity has a daily, a weekly and a yearly pattern. A lag of 365 costs you a whole year of data. More elegant are a few sine and cosine waves as features: $\sin\frac{2\pi k t}{365}$ and $\cos\frac{2\pi k t}{365}$ for $k = 1, 2, 3$. They describe a smooth yearly curve with 6 numbers. The mathematics behind it (Fourier) is a subject of its own in module A7.

**STL.** The moving average reacts badly to outliers, and assumes that the season never changes. STL (Cleveland and others, 1990) uses local regressions instead, lets the season change slowly, and gives outliers less weight. For looking at real data, it's today's standard."""),
    case_study(r"""**Google Flu Trends.** From 2008 on, Google estimated the number of flu cases from search queries. 50 million search terms were compared with the course of the flu, and the best ones were kept. Among the best hits were terms that simply also have their season in winter, such as basketball at school. They had to be thrown out by hand. In the season of 2012/13, the estimate was about twice as high as the real number. Researchers later showed that a simple model with the *lagged* official numbers would have been better. Trend, season, lag, the best of many: everything from the last two chapters.

**Sensors and machines.** A sensor that measures 100 times per second produces neighbours that are nearly identical. Whoever shuffles them has practically the same row in the training data and in the test data. The accuracy is 99%, and in the next factory, it's 60%.

**Finance.** Nowhere is it easier to fool yourself. Whoever tests 1,000 strategies with the same past will find a brilliant one. And whoever today selects the companies in the index and looks at their past has thrown out all those that went bankrupt.

**In deep learning,** the same ideas come back: recurrent networks and transformers get the last values as input, and learn for themselves which lags matter. But their targets are often still differences or logarithms, their tests still walk forward, and "same day last week" is still the opponent that has to be beaten first."""),
    summary(["A series consists of trend, season and rest. A mean over exactly one period separates them.",
             "If the ups and downs grow with the level, take the logarithm.",
             "Autocorrelation measures how strongly a series resembles its own past. Peaks at 7, 14, 21 mean: a week.",
             "Dependent days count less than independent ones.",
             "Two wandering series often look related by pure chance. Compare changes, not levels.",
             "Lag features turn a series into a table. Only what's known at the time of the forecast is allowed.",
             "Trees can't predict anything beyond the training range. Let them predict changes.",
             "Test by walking forward, never shuffled, and always against \"same day last week\"."],
            [r"y_t = T_t + S_t + R_t", r"r_k = \tfrac{\sum (y_t - \bar y)(y_{t-k} - \bar y)}{\sum (y_t - \bar y)^2}", r"n_{\text{eff}} \approx n \cdot \tfrac{1 - r_1}{1 + r_1}"]),
]

REINFORCE = ([
    trace_block("r-trace", "Two means, and one of them cheats", TRACE, ["Five days of cups.", "We build the row for day 3 (Thursday, 120 cups).", "Yesterday's value: allowed.", "The mean of the two days before: allowed.", "This mean includes today, so the target is hidden inside."], [(2, "lag1"), (3, "mean_right"), (4, "mean_leak")]),
    runnable("r-code-parts", "Take 20 weeks apart", CODE_PARTS),
    runnable("r-code-walk", "Friends by chance: random walks", CODE_WALK),
    runnable("r-code-lib", "The way you'd do it at work: pandas and TimeSeriesSplit", CODE_LIB, ("numpy", "pandas", "scikit-learn")),
    spot("Find the flaw", [r"We want to predict tomorrow's sales, today at closing time.", r"The features are: the weekday, today's sales, and the mean of the last 7 days including today.",
        r"The weather column contains the temperature measured tomorrow at noon, taken from last year's weather archive.", r"The model is tested with walk-forward validation."], 2,
        r"Tonight, nobody knows tomorrow's *measured* temperature, but only the forecast. In the archive, both exist, and it's easy to take the wrong one. The model then works brilliantly in the test, and worse in reality. (The mean including *today* is fine here: we predict tomorrow, so today is already the past.)"),
    matching("What does the picture tell you?", [("Autocorrelation with peaks at 12, 24, 36 (monthly data)", "A yearly season"), ("All autocorrelations large, falling very slowly", "A trend or a random walk"), ("All autocorrelations near 0", "No memory: white noise"), ("The waves get higher and higher as the level rises", "Take the logarithm"), ("The error is tiny in the shuffled test and large in the walk-forward test", "The neighbours had given it away")],
        "First draw the series, then its autocorrelation. Only then think about models."),
    cards([("Which three layers does a time series have?", "Trend, season and rest."), ("What does autocorrelation with lag 7 measure?", "How similar each day is to the same weekday one week earlier."), ("What does stationary mean?", "Mean, spread and memory stay the same over time."), ("How do you remove a weekly pattern?", "Subtract the value from 7 days ago."),
           ("What's a lag feature?", "An earlier value of the series as a column of the table."), ("Forecast 7 days ahead: what's the smallest permitted lag?", "7."), ("Why can't a forest follow a trend?", "Its answers are means of training targets, so they never leave the range that it has seen."), ("What does walk-forward validation do?", "It always learns from the past and tests with the time after it.")]),
    explain("In 3–5 sentences, explain to a friend why you mustn't shuffle the days when you test a forecast.", "If I shuffle the days, the neighbours of each test day are in the training data. Neighbouring days are similar, so the model only has to fill in a gap between two known days. In reality, I'm standing at the edge: I know the past, but not the day after tomorrow. So the test makes the error look too small, and it may even prefer the wrong model. That's why I always train with the past, test with the time after it, and then move forward step by step.",
            ["Neighbouring days are similar", "With shuffling, the model knows both neighbours", "In reality, only the past is known", "Train on the past, test on the time after it"]),
], practices([
    ("calculator", r"Decompose this series with a period of 3 days: $8, 15, 7, 14, 21, 13, 20, 27, 19$. Calculate the trend, the season, and the rest. What will the next three values probably be?",
     r"""**Trend** (always 3 values): $\frac{8 + 15 + 7}{3} = 10$, $\frac{15 + 7 + 14}{3} = 12$, $\frac{7 + 14 + 21}{3} = 14$, $\frac{14 + 21 + 13}{3} = 16$, $18$, $20$, $22$. It rises by 2 per day.

**Without the trend** (from the second day on): $15 - 10 = 5$, $7 - 12 = -5$, $14 - 14 = 0$, $21 - 16 = 5$, $13 - 18 = -5$, $20 - 20 = 0$, $27 - 22 = 5$.

**Season:** first day $0$, second day $+5$, third day $-5$. Sum: 0.

**Rest:** 0 everywhere.

**Forecast.** The last trend value is 22 (day 8). So day 10 has the trend $26$, day 11 has $28$, and day 12 has $30$. With the season: $26$, $33$, $25$.

**Check** with the difference of lag 3: always $6$. $20 + 6 = 26$, $27 + 6 = 33$, $19 + 6 = 25$. ✓"""),
    ("calculator", r"A forecast for tomorrow has the average error 6 cups in a shuffled test, and 11 in a walk-forward test. \"Same day last week\" gives 12, and \"same as yesterday\" 19. A colleague suggests training on the shuffled version, since it's more accurate. Answer him with numbers. What share of the naive error has the model really removed? And what would the shuffled test have claimed?".replace('\\"', '"'),
     r"""**The answer:** shuffling doesn't make the model more accurate, but only the *exam* easier. The model is the same.

**Really removed**, compared with the best naive method (12): $\frac{12 - 11}{12} \approx 8\%$.

**Claimed by the shuffled test:** $\frac{12 - 6}{12} = 50\%$.

So instead of half of the error, only one twelfth has gone. With 8%, you'd ask: is it worth running and maintaining a model for this? Perhaps not yet. It's better to look for new information first: the weather forecast, holidays, football matches.

Compare with the *best* naive method, too, and not with the worst one. Against "same as yesterday", the model would look wonderful: $\frac{19 - 11}{19} = 42\%$. That comparison would be a trick."""),
    ("help", "The mayor says: \"Since we've had the new cycle path, the number of cyclists has risen by 40%, from March to June!\" What does a person with knowledge of time series say? What data would you need, and what would you compare?",
     r"""**The objection:** from March to June, it gets warmer. The number of cyclists rises *every* year at this time. That's the season, not the path.

**What you need:** the same months from the years before. If it was +35% from March to June last year too, the path explains hardly anything.

**A better comparison:** June this year against June last year (difference with lag 12). But there may also be a trend: perhaps cycling has been growing by 5% per year anyway, in the whole city.

**Even better:** a second street without a new path. Compare the *changes* of both: if the new street has grown by 25% since last June, and the comparison street by 8%, then about 17 percentage points remain. (This idea is called *difference in differences*.)

**And weather:** if this June was unusually dry, both streets profit from it, so the comparison removes this, too.

Still open: perhaps the cyclists have only moved over from the neighbouring street. So count there as well!"""),
    ("help", "You're to predict the electricity consumption of a town for each hour of the next day. The forecast has to be ready at 10 in the morning. Which lag features are allowed for the hour from 18:00 to 19:00 tomorrow? Which ones for 5:00 to 6:00? Which other information would you use? And how do you test?",
     r"""**What's known at 10:00 today?** Everything up to 10:00 today (perhaps a little less, if the measurements arrive late: ask!).

**For tomorrow, 18:00:** the value from today, 18:00 (24 hours earlier) isn't known yet! The smallest useful lag is 48 hours (yesterday, 18:00). Then 168 hours (a week ago). 

**For tomorrow, 5:00:** today at 5:00 is known, so a lag of 24 hours is allowed.

So the permitted lags depend on the hour. A simple and safe solution: for all of them, only use lags of 48 hours and more, plus a few values such as "consumption today from 6 to 10 compared with the same hours yesterday". Or one model per hour.

**Other information:** weekday, holiday, bridge day, school holidays, the weather *forecast* for tomorrow (temperature, and clouds because of the solar power), sunset. For the training, you need the *archived forecasts*, and not the measured weather!

**Testing:** walk forward day by day, always with the situation at 10:00. At least one whole year, so that all the seasons occur. Compare with "same hour last week". Report the error for each hour separately, too, and for holidays: averages hide the evening peak, and this is exactly the hour that matters."""),
    ("help", "**An open problem. There's no recipe this time.** The municipal hospital wants to know how many patients will come to the emergency department next week, for each day, so that it can plan the shifts. You get 6 years of daily numbers. In these years, there was a pandemic, a second hospital opened in the neighbourhood, and the counting method was changed once. Make a plan. How do you treat the breaks? What do you use as features? How do you test? How do you find out in operation that the world has changed again?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. Look first.** Draw the series, and mark the three events. A break in the counting method is a jump on one day: find out *what* changed. Perhaps you can recalculate the old numbers. The new hospital is a jump, too, but a real one: the level drops, while the weekly pattern probably stays the same.

**2. Use the breaks, don't hide them.** Three possibilities, and you test which one is best: use only the data since the last break; give older data less weight; or keep everything, with columns such as "second hospital open: yes/no". For the pandemic: a separate column, or leave this period out. But don't delete it silently, and write it down.

**3. Differences instead of levels.** "How many more than on the same day in the last four weeks?" is much more robust against jumps: after four weeks, it has adapted by itself.

**4. Features:** weekday, holidays, the day after a holiday, school holidays, the temperature forecast, big events, reported flu cases (with their delay!), means of the last 7 and 28 days, *ending 7 days before*.

**5. Testing:** walk-forward, week by week, over at least one year after the last break. Against "mean of the same weekday in the last four weeks". That's a strong opponent.

**6. The target isn't the mean.** Too few nurses are worse than too many. So don't predict one number, but a range, and plan, for example, for the value that isn't exceeded on 9 of 10 days (the quantile, B1.5 and the next chapter).

**7. In operation:** compare the forecast with reality every week. If the error is always on the *same side* for three weeks, something has changed. Then inform a human, and retrain with a shorter window. (B7.6 is about exactly this.)

The most important part is 2 together with 6. Whoever simply throws six years into a model has predicted the pandemic of the year after next."""),
]))

PRACTICE = (maths([
    (r"The values are $12, 18, 15$ on three days in a row. What's the moving average over 3 days for the day in the middle?", "15", 0.001, r"Add the values inside the window and divide by the window length."),
    (r"A series has 100 days. You calculate a centred moving average over 7 days. For how many days do you get a value?", "94", 0.001, r"A centred window of odd width $w$ needs $(w - 1)/2$ neighbours on both the left and the right."),
    (r"$5, 9, 14, 20$: what's the last one of the differences with lag 1?", "6", 0.001, r"First differencing with lag 1 subtracts the immediately preceding observation: $y_t - y_{t-1}$."),
    (r"The distances from the mean are $2, -1, 1, -2$. What's $r_1$?", "-0.5", 0.001, r"Use $r_1 = \frac{\sum_{t=2}^n d_t d_{t-1}}{\sum_{t=1}^n d_t^2}$, where $d_t$ are the mean-centred values."),
    (r"200 days with $r_1 = 0.5$ (evenly fading memory). What's the effective number? (nearest whole number)", "67", 0.5, r"Apply the AR(1) effective sample size formula: $n_{\text{eff}} = n \cdot \frac{1 - r_1}{1 + r_1}$."),
    (r"For $n = 400$: from which absolute value on does an autocorrelation mean more than chance? (rule of thumb)", "0.1", 0.0005, r"Use the white-noise significance band rule of thumb: $\pm \frac{2}{\sqrt{n}}$."),
    (r"30 days, lags 1, 2 and 7. How many complete rows does the table have?", "23", 0.001, r"You must drop as many initial rows as the **largest** lag you include."),
    (r"100 days. The first training set has 70 days, and each test has 10 days. How many rounds does the walk-forward test have?", "3", 0.001, r"Count how many non-overlapping test blocks fit after the initial training window."),
    (r"Last Saturday: 160 cups. The model predicts a change of $+5\%$ compared with last week. What's the forecast?", "168", 0.001, r"Scale the seasonal baseline (last week's same weekday) by $(1 + \text{predicted relative change})$."),
]), coding([
    ("Write `autocorrelation(x, lag)`, rounded to 3 decimals. Below the line, there are always all the squares.",
     "def autocorrelation(x, lag):\n    # TODO\n    pass\n\nprint(autocorrelation([1, 3, 1, 3, 1, 3, 1, 3], 1))",
     "def autocorrelation(x, lag):\n    m = sum(x) / len(x)\n    d = [v - m for v in x]\n    above = sum(d[t] * d[t - lag] for t in range(lag, len(d)))\n    return round(above / sum(v * v for v in d), 3)\n\nprint(autocorrelation([1, 3, 1, 3, 1, 3, 1, 3], 1))",
     "_x = [1, 3, 1, 3, 1, 3, 1, 3]\nassert autocorrelation(_x, 1) is not None, 'nothing is returned yet'\nassert autocorrelation(_x, 1) == -0.875\nassert autocorrelation(_x, 2) == 0.75\nassert autocorrelation(_x, 0) == 1\nassert autocorrelation([2, 4, 9, 5, 10], 1) == -0.109\nassert autocorrelation([1, 2, 3, 4, 5, 6], 1) == 0.5, 'use the mean of the whole series'",
     ["First subtract the mean from all the values.", "Start the sum at `t = lag`, so that `t - lag` exists."]),
    ("Write `make_table(x, lags, horizon)`: for each day $t$ with a complete past, one row `[x[t - k] for k in lags]` and the target `x[t]`. Return `(rows, targets)`. If a lag is smaller than the horizon, raise a `ValueError`.",
     "def make_table(x, lags, horizon=1):\n    # TODO\n    pass\n\nprint(make_table([100, 110, 105, 120, 130], [1, 2]))",
     "def make_table(x, lags, horizon=1):\n    if min(lags) < horizon:\n        raise ValueError('this value is not known yet')\n    days = range(max(lags), len(x))\n    return [[x[t - k] for k in lags] for t in days], [x[t] for t in days]\n\nprint(make_table([100, 110, 105, 120, 130], [1, 2]))",
     "_r = make_table([100, 110, 105, 120, 130], [1, 2])\nassert _r is not None, 'nothing is returned yet'\nassert _r == ([[110, 100], [105, 110], [120, 105]], [105, 120, 130])\nassert make_table([1, 2, 3, 4], [3]) == ([[1]], [4])\nassert make_table([1, 2, 3, 4], [3, 2], 2) == ([[2, 1][::-1]], [4]), 'keep the order of the lags'\ntry:\n    make_table([1, 2, 3, 4, 5], [1, 3], 2)\n    _ok = False\nexcept ValueError:\n    _ok = True\nassert _ok, 'lag 1 is not known if you look 2 days ahead'",
     ["The first possible day is `max(lags)`.", "Check `min(lags) < horizon` first."]),
    ("Write `walk_forward(n, first, step, window=None)`: a list of `(train_start, train_end, test_end)`. The training goes from `train_start` to `train_end` (exclusive), and the test from there to `test_end` (exclusive). The first training ends at `first`. The window grows if `window` is `None`. Otherwise, the training contains at most the last `window` days. Leave out incomplete tests.",
     "def walk_forward(n, first, step, window=None):\n    # TODO\n    pass\n\nprint(walk_forward(100, 70, 10))",
     "def walk_forward(n, first, step, window=None):\n    result = []\n    end = first\n    while end + step <= n:\n        start = 0 if window is None else max(0, end - window)\n        result.append((start, end, end + step))\n        end += step\n    return result\n\nprint(walk_forward(100, 70, 10))",
     "assert walk_forward(100, 70, 10) is not None, 'nothing is returned yet'\nassert walk_forward(100, 70, 10) == [(0, 70, 80), (0, 80, 90), (0, 90, 100)]\nassert walk_forward(105, 70, 10) == [(0, 70, 80), (0, 80, 90), (0, 90, 100)], 'no half tests'\nassert walk_forward(100, 70, 10, 50) == [(20, 70, 80), (30, 80, 90), (40, 90, 100)]\nassert walk_forward(30, 10, 10, 15) == [(0, 10, 20), (5, 20, 30)], 'never start before 0'\nassert walk_forward(10, 8, 5) == []",
     ["A `while` loop: as long as `end + step <= n`.", "The sliding window begins at `max(0, end - window)`."]),
]), concepts([
    ("The number of ice creams sold and the number of swimming accidents are strongly correlated over 10 years. What's the most probable reason?", ["Ice cream makes swimmers careless", "It's a calculation mistake", "Both have the same season: summer", "The correlation doesn't exist"], 2, "A common season (or a common trend) makes nearly everything correlated. Compare what's left after you've removed the season."),
    ("A random forest is to predict sales that grow by 30% per year. In the next year, it's always too low. What's the best remedy?", ["Predict the change compared with last week or last year", "Use more trees", "Shuffle the training data", "Use deeper trees"], 0, "No forest can go beyond the values that it has seen. The *changes* stay in the same range."),
    ("Your autocorrelation has a large value at lag 1, and is near 0 everywhere else after you've removed the trend and the season. You want to predict 14 days ahead. What do you expect?", ["A very accurate forecast, because lag 1 is large", "Lag 1 can be used as a feature", "The forecast oscillates", "The memory is of hardly any use: trend and season are all you have"], 3, "After 14 days, a short memory has long faded away. And yesterday's value from the point of view of day 14 isn't known yet."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which statements are true? Select all.", [0, 2, 4], "A random walk isn't stationary, because its spread grows and grows. And a difference with lag 1 removes the trend, but not the weekly pattern.", {"options": ["A moving average over 7 days removes a weekly pattern", "A random walk is stationary", "Autocorrelation peaks at 7, 14 and 21 point to a weekly pattern", "Differencing with lag 1 removes any weekly pattern", "In a table with lag features, the first rows drop out"]}),
    ("numerical", "Numerical", r"Cups on four Saturdays: 150, 156, 162, 168. The weekly pattern is stable. What do you get for the difference with lag 7 on Saturdays?", "6", r"$156 - 150 = 6$, and so on.", {"tolerance": 0.001}),
    ("true-false", "Theory", "If two time series have a correlation of 0.8 over 200 days, they surely have something to do with each other.", 1, "False: independent random walks reach large values all the time. Compare the changes.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", r"The distances from the mean are $1, 1, -1, -1$. What's the autocorrelation with lag 1?", "0.25", r"$\frac{1 \cdot 1 + 1 \cdot (-1) + (-1) \cdot (-1)}{4} = \frac14$.", {"tolerance": 0.001}),
    ("mcq", "Intuition", "Why does the moving average for a weekly pattern use exactly 7 days?", 3, "Each window contains every weekday exactly once, so their effects add up to 0. With 5 days, the Saturday would be in some windows and not in others.", {"options": ["Because 7 is odd", "Because more days would be too slow", "Because the sum must be divisible by 7", "Because then every weekday is in each window exactly once"]}),
    ("numerical", "Numerical", "50 days, lags 7 and 14, horizon 7. How many complete rows does the table have?", "36", r"$50 - 14 = 36$: the largest lag decides.", {"tolerance": 0.001}),
    ("debugging", "Coding", "The model predicts today's cups from the columns of the same row. What's wrong with this feature?", 1, "`rolling(7).mean()` includes the current row, so the target is hidden in it. Right: `df['cups'].shift(1).rolling(7).mean()`.", {"code": "df['mean7'] = df['cups'].rolling(7).mean()\nX = df[['mean7', 'weekday']]\ny = df['cups']",
        "options": ["The mean needs 8 days", "The mean contains today's value, so it gives away the target", "The weekday mustn't be used", "The window is too short"]}),
    ("interpretation", "Practical", "Shuffled test: error 4. Walk-forward test: error 9. \"Same day last week\": error 8. What do you do?", 2, "The honest comparison is 9 against 8. The number 4 is worthless.", {"options": ["Use the model: 4 is much better than 8", "Take the mean of 4 and 9", "Don't use the model yet: it's worse than copying last week", "Shuffle again with another seed"]}),
    ("ordering", "Practical", "Order the steps for a forecasting project.", [2, 0, 3, 1], "First clarify what's known and when. Then look at the data, build features, and test honestly.", {"items": ["Draw the series and its autocorrelation: trend, season, breaks?", "Test by walking forward, against \"same day last week\"", "Clarify: how far ahead, when is the forecast made, and what's known at that time?", "Build lag and calendar features that respect the horizon"]}),
    ("interview", "Intuition", "An interviewer asks: *\"How would you turn a sales forecast into a normal machine learning problem, and what can go wrong?\"* Write your answer, then tick the points you covered.",
     ["One row per day (and product), with lag features, rolling means and calendar features. The target is the value at the horizon, or its change", "Leakage: only information that's available when the forecast is made. Shift before rolling, weather forecasts instead of measurements, scaling only with the past", "Validation: walk-forward instead of shuffled folds, compared with a seasonal naive forecast. And trees can't extrapolate a trend"], "A good sentence: \"Before I build a feature, I ask at what moment the forecast is made.\"", {}),
])

STARTER = '''import numpy as np


def moving_average(x, k):
    # TODO: centred moving average with an odd k. Where a neighbour is missing, write np.nan. The result is as long as x.
    pass


def decompose(x, period):
    # TODO: (trend, season, rest), each as long as x, for an odd period.
    # season: for each position in the period, the mean of x - trend (ignore the nan values: np.nanmean).
    # Then shift the pattern so that its sum is 0. rest = x - trend - season
    pass


def autocorrelation(x, lag):
    # TODO: below the line, always all the squares
    pass


def difference(x, lag=1):
    # TODO: each value minus the one "lag" days before it. The result is shorter by lag
    pass


def lag_table(x, lags, horizon):
    # TODO: (X, y). One column per lag, in this order, and one row for each day with a complete past.
    # If a lag is smaller than the horizon: raise ValueError
    pass


def walk_forward(n, first, step):
    # TODO: list of (train, test) with row numbers as arrays. The training always begins at 0, and first contains "first" rows.
    # Each test contains the next "step" rows. Leave out incomplete tests.
    pass


def backtest(X, y, first, step):
    # TODO: for each round of walk_forward: linear regression (with an intercept) on the training part,
    # mean absolute error on the test part. Return the mean over the rounds.
    pass


# ---- the demo ----
rng = np.random.default_rng(0)
n, week = 364, np.array([0, -8, -4, 2, 10, 30, -30])
rest = np.zeros(n)
for i in range(1, n):
    rest[i] = 0.6 * rest[i - 1] + 8 * rng.normal()
cups = 120 + 0.15 * np.arange(n) + week[np.arange(n) % 7] + rest

if decompose(cups, 7) is not None:
    trend, season, left = decompose(cups, 7)
    print("weekly pattern:", season[:7].round(1), " true:", week)
    print("trend from", trend[3].round(1), "to", trend[-4].round(1))
if autocorrelation(cups, 1) is not None and difference(cups, 7) is not None:
    print("lag                 1     2     3     7    14")
    for name, s in (("cups", cups), ("difference (7)", difference(cups, 7))):
        print(f"{name:<16}", "".join(f"{autocorrelation(s, k):6.2f}" for k in (1, 2, 3, 7, 14)))
if lag_table(cups, [7], 7) is not None and backtest(np.zeros((40, 1)), np.arange(40.0), 20, 10) is not None:
    print("error in cups, looking 7 days ahead:")
    X, y = lag_table(cups, [7, 14, 21, 28], 7)
    print("  same day last week  ", np.mean([np.abs(y[b] - X[b, 0]).mean() for a, b in walk_forward(len(y), 196, 28)]).round(1))
    print("  four lags           ", round(backtest(X, y, 196, 28), 1))
    print("  tomorrow, with lag 1", round(backtest(*lag_table(cups, [1, 7, 14, 21, 28], 1), 196, 28), 1))
'''
M1 = """import numpy as np
_x = np.array([10, 20, 12, 13, 23, 15, 16, 26, 18])
_m = moving_average(_x, 3)
assert _m is not None, 'moving_average returns nothing yet'
assert len(_m) == 9 and np.isnan(_m[0]) and np.isnan(_m[-1]), 'nan at the edges'
assert np.allclose(_m[1:-1], [14, 15, 16, 17, 18, 19, 20])
assert np.isnan(moving_average(np.arange(10), 5)).sum() == 4
_d = decompose(_x, 3)
assert _d is not None, 'decompose returns nothing yet'
assert np.allclose(_d[1], [-3, 6, -3] * 3) and np.allclose(_d[2][1:-1], 0)
_r = np.random.default_rng(0)
_y = np.arange(70) * 0.5 + np.tile([1, 5, -2, 0, 3, -4, -3], 10) + _r.normal(size=70)
_t, _s, _e = decompose(_y, 7)
assert abs(_s[:7].sum()) < 1e-9, 'the season has the sum 0'
assert np.allclose(_s[:63], _s[7:]) and np.allclose((_t + _s + _e)[3:-3], _y[3:-3])
assert np.abs(_s[:7] - [1, 5, -2, 0, 3, -4, -3]).max() < 1.2"""
M2 = """import numpy as np
_x = np.array([1, 3, 1, 3, 1, 3, 1, 3])
_a = autocorrelation(_x, 1)
assert _a is not None, 'autocorrelation returns nothing yet'
assert np.isclose(_a, -0.875) and np.isclose(autocorrelation(_x, 2), 0.75) and np.isclose(autocorrelation(_x, 0), 1)
assert np.isclose(autocorrelation(np.array([2, 4, 9, 5, 10]), 1), -5 / 46), 'the mean of the whole series'
_d = difference(np.array([10, 20, 12, 13, 23, 15]), 3)
assert _d is not None, 'difference returns nothing yet'
assert list(_d) == [3, 3, 3] and list(difference(np.array([5, 9, 14, 20]))) == [4, 5, 6]"""
M3 = """import numpy as np
_t = lag_table(np.array([100, 110, 105, 120, 130]), [1, 2], 1)
assert _t is not None, 'lag_table returns nothing yet'
assert _t[0].tolist() == [[110, 100], [105, 110], [120, 105]] and list(_t[1]) == [105, 120, 130]
assert lag_table(np.arange(10), [5, 3], 3)[0].tolist() == [[t - 5, t - 3] for t in range(5, 10)], 'keep the order of the lags'
_ok = False
try:
    lag_table(np.arange(30), [14, 6], 7)
except ValueError:
    _ok = True
assert _ok, 'with a horizon of 7 days, lag 6 is not known yet'
assert len(lag_table(np.arange(30), [7], 7)[1]) == 23, 'a lag that equals the horizon is allowed'
_w = walk_forward(25, 10, 5)
assert _w is not None, 'walk_forward returns nothing yet'
assert [(list(a), list(b)) for a, b in _w] == [(list(range(e)), list(range(e, e + 5))) for e in (10, 15, 20)]
assert len(walk_forward(24, 10, 5)) == 2, 'no half tests'
_r = np.random.default_rng(0)
_X = _r.normal(size=(60, 2))
_y = 5 + _X @ [2.0, -1.0]
_b = backtest(_X, _y, 30, 10)
assert _b is not None, 'backtest returns nothing yet'
assert _b < 1e-9, 'an exact linear rule with an intercept'
_z = np.r_[np.zeros(30), np.ones(30) * 10]
assert np.isclose(backtest(np.zeros((60, 1)), _z, 30, 10), np.mean([10, 7.5, 6])), 'learn only from the past: 0, then 2.5, then 4'
_u = np.r_[np.zeros(30), np.tile([0.0, 4.0], 15)]
assert np.isclose(backtest(np.zeros((60, 1)), _u, 30, 30), 2), 'the absolute error, not the squared one'"""

write_chapter(MODULE, "ap-time-series", SLUG, "Time Series", [
    ("time series", "Measurements with a fixed order in time, for example cups per day."),
    ("trend", "The slow, long movement of a series."),
    ("seasonality", "A pattern that repeats with a fixed period, for example every week or every year."),
    ("moving average", "The mean of a window that moves along the series. Over exactly one period, it removes the season."),
    ("autocorrelation", "The correlation of a series with itself, shifted by k steps.", r"r_k = \tfrac{\sum (y_t - \bar y)(y_{t-k} - \bar y)}{\sum (y_t - \bar y)^2}"),
    ("lag", "The number of steps that you look back."),
    ("stationary", "Mean, spread and memory of the series don't change over time."),
    ("differencing", "Looking at changes instead of values. Lag 1 removes a trend, and lag 7 a weekly pattern.", r"y_t - y_{t-k}"),
    ("lag features", "Earlier values of the series (or means of them) as columns of an ordinary table."),
    ("walk-forward validation", "Always learn from the past, test with the time after it, and then move on."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, """
**One year of cups.** Take the series apart, measure its memory, and build an honest forecast for next week.

1. `moving_average` and `decompose`: trend, season and rest.
2. `autocorrelation` and `difference`: what's left of the pattern when you subtract last week?
3. `lag_table`, `walk_forward` and `backtest`: from a series to a table, and an honest exam.

Then read the output. After the difference with lag 7, there's a *negative* value at lag 7. Where does it come from? (Think of a day with an unusually large value: in which two differences does it occur, and with which sign?) Compare the three errors at the end. Why is the smallest one of no use to Meena if she has to order the milk a week in advance?""", STARTER, [
    ("Three layers", "Trend, season and rest.", M1), ("Memory", "Autocorrelation and differences.", M2), ("Into the future, honestly", "Lags, horizon and walking forward.", M3)]))
