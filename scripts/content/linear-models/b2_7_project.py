"""
Generates B2.7 "Project: How Many Bicycles Tomorrow?" and its notebook notebooks/b2-7-bicycle-project.ipynb (in our own words).

Data: Bike Sharing Dataset (H. Fanaee-T, J. Gama 2013, UCI Machine Learning Repository, CC BY 4.0), 731 days in Washington, D.C.

Run from the repo root (needs pandas and scikit-learn; loads the data, 60 KB):
    python3 scripts/content/linear-models/b2_7_project.py
Check with scripts/content/verify_chapter.py.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from chapter_kit import *  # noqa: E402,F403
from notebook_kit import Notebook, output_apply, output_question  # noqa: E402

MODULE, SLUG = "linear-models", "07-bicycle-project"

nb = Notebook("b2-7-bicycle-project", "B2.7 Project: How Many Bicycles Tomorrow?", r"""
This notebook belongs to the VEXT chapter *Project: How Many Bicycles Tomorrow?* It has three parts:

1. **Lesson cells:** the project, step by step. Guess first, then run.
2. **Practice:** two detective problems.
3. **Apply:** three milestones, and your own solution.

**The data are real:** every day of 2011 and 2012 at the bicycle rental of Washington, D.C. (*Bike Sharing Dataset*, H. Fanaee-T and J. Gama, 2013, UCI Machine Learning Repository, licence CC BY 4.0.)

**New to notebooks?** Each grey box is a *cell*. Click into it, and press *Shift + Enter* to run it. Run the first cell below before anything else. If Colab forgets everything after a break, run the first cell again. Your changes are only kept if you choose *File → Save a copy in Drive*.
""", """import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
ADDRESS = 'https://raw.githubusercontent.com/christophM/interpretable-ml-book/8f470c85e5ed4ebd69de74425cb9832f1bdc25eb/data/bike-sharing-daily.csv'
file = Path(tempfile.gettempdir()) / 'bikes.csv'
if not file.exists():
    pd.read_csv(ADDRESS).to_csv(file, index=False)
raw = pd.read_csv(file)                                     # one line per day, exactly as it was published

# The same table in units that people understand
table = pd.DataFrame({
    'date': raw.dteday, 'weekday': raw.weekday, 'holiday': raw.holiday,       # weekday: 0 = Sunday ... 6 = Saturday
    'degrees': raw.temp * 47 - 8,                                             # Celsius, mean of the day
    'humidity': (raw.hum * 100).replace(0, np.nan).ffill(),                   # 0% is impossible: take the day before
    'wind': raw.windspeed * 67, 'mist': (raw.weathersit == 2) * 1, 'rain': (raw.weathersit >= 3) * 1,
    'time': np.arange(len(raw)) / 365})                                       # in years since 1 January 2011
y = raw.cnt.to_numpy(float)                                 # the answer: rentals on this day
YEAR2, EXAM, END = 365, 609, len(raw)                       # 1 January 2012, 1 September 2012, and the end


def columns(names):
    \"\"\"A matrix. 'weekdays' becomes six columns, and 'above20' the degrees above 20 (a hinge, B2.3).\"\"\"
    out = []
    for c in names.split():
        if c == 'weekdays': out += [(table.weekday == k).to_numpy(float) for k in range(1, 7)]
        elif c.startswith('above'): out.append(np.maximum(0, table.degrees.to_numpy() - float(c[5:])))
        elif c == 'yesterday': out.append(pd.Series(y).shift(1).to_numpy())
        elif c == 'last7': out.append(pd.Series(y).shift(1).rolling(7).mean().to_numpy())       # the 7 days BEFORE today
        else: out.append(table[c].to_numpy(float))
    return np.stack(out, 1)


def walk(X, start, end, memory=None):
    \"\"\"Each evening: learn from all the days so far, and forecast tomorrow. Day 7 is the first with a full week before it.\"\"\"
    out = []
    for day in range(start, end):
        age = day - np.arange(7, day)                       # how many days ago?
        weight = None if memory is None else np.exp(-age / memory)
        out.append(LinearRegression().fit(X[7:day], y[7:day], weight).predict(X[day:day + 1])[0])
    return np.maximum(0, out)


def miss(forecast, start, end):
    return np.abs(forecast - y[start:end]).mean()           # on average, how many rentals wrong?


print(f'{len(raw)} days, from {raw.dteday.iloc[0]} to {raw.dteday.iloc[-1]}')""")

nb.text("## Part 1: The project")
C_LOOK = nb.code("u-nb-look", "Look at it first", """print(raw.iloc[200].to_dict())
print(f'rentals per day: lowest {raw.cnt.min()}, middle {raw.cnt.median():.0f}, highest {raw.cnt.max()}')
for month in range(0, 24, 3):
    days = raw[(raw.yr * 12 + raw.mnth - 1) == month]
    print(f'{days.dteday.iloc[0][:7]}  {days.cnt.mean():>5.0f} ', '#' * round(days.cnt.mean() / 200))""", "One line is one day. Two things happen at the same time in the picture. Which two?")
C_DETECTIVE = nb.code("u-nb-detective", "What's wrong with this table?", """print('empty fields:', int(raw.isna().sum().sum()), '| duplicates:', int(raw.duplicated().sum()))
print('lowest humidity:', raw.hum.nsmallest(3).tolist(), 'on', raw.dteday[raw.hum.idxmin()])
low = raw.nsmallest(3, 'cnt')
print('fewest rentals:', dict(zip(low.dteday, low.cnt)))
feels = raw.atemp * 66 - 16                                 # the temperature that people feel
line = np.polyval(np.polyfit(table.degrees, feels, 1), table.degrees)
day = (feels - line).abs().idxmax()
print(f'{raw.dteday[day]}: {table.degrees[day]:.0f} degrees, and it feels like {abs(feels[day]):.0f}?')
print('casual + registered = cnt on', int((raw.casual + raw.registered == raw.cnt).sum()), 'of', len(raw), 'days')""", "No empty fields, no duplicates. Is everything fine with this table?")
C_LEAK = nb.code("u-nb-leak", "A perfect model in one line", """X = raw[['casual', 'registered']].to_numpy(float)
m = LinearRegression().fit(X[:EXAM], y[:EXAM])
print('weights:', m.coef_.round(3).tolist(), '| average miss:', abs(round(miss(m.predict(X[EXAM:]), EXAM, END), 3)))""", "With these two columns, the forecast is never wrong, not even by one bicycle. Why can't you use it?")
C_SPLIT = nb.code("u-nb-split", "One model, two examinations", """X = columns('degrees above20 above27 time humidity wind mist rain weekdays holiday')
learn = lambda days: LinearRegression().fit(X[days], y[days])
mixed = np.random.default_rng(0).permutation(END)
test = mixed[EXAM:]
print(f'days mixed at random       : wrong by {np.abs(learn(mixed[:EXAM]).predict(X[test]) - y[test]).mean():.0f}')
print(f'past -> the next 4 months  : wrong by {miss(learn(np.arange(EXAM)).predict(X[EXAM:]), EXAM, END):.0f}')""", "The same columns, the same formula, equally many days. How large is the difference between the two grades?")
C_SIMPLE = nb.code("u-nb-simple", "What can you do without any model?", """s = pd.Series(y)
rules = {'always the mean so far ': s.shift(1).expanding().mean(), 'like one year ago      ': s.shift(364),
         'like last week         ': s.shift(7), 'mean of the last 7 days': s.shift(1).rolling(7).mean(), 'like yesterday         ': s.shift(1)}
for name, f in rules.items():
    print(name, f': wrong by {miss(f.to_numpy()[YEAR2:EXAM], YEAR2, EXAM):>5.0f}')""", "Five forecasts that a child could make. Which one is the hardest to beat?")
C_CURVE = nb.code("u-nb-curve", "Is warmer always better?", """band = pd.cut(table.degrees, [-10, 0, 5, 10, 15, 20, 25, 30, 40])
for b, part in pd.Series(y).groupby(band, observed=True):
    print(f'{str(b):>10} degrees: {part.mean():>5.0f} ', '#' * round(part.mean() / 200), f'({len(part)} days)')
m = LinearRegression().fit(columns('degrees above20 above27 time')[:EXAM], y[:EXAM]).coef_
print(f'one degree more: {m[0]:+.0f} below 20, {m[0] + m[1]:+.0f} from 20 to 27, {m[0] + m[1] + m[2]:+.0f} above 27')""", "From which temperature on do people stop cycling more? Write down a number before you look.")
C_BUILD = nb.code("u-nb-build", "Column by column", """steps = ['degrees', '+ time', '+ humidity wind mist rain', '+ weekdays holiday', '+ above20 above27', '+ yesterday last7']
names = ''
for step in steps:
    names += ' ' + step.replace('+ ', '')
    X = columns(names)
    print(f'{step:<27} {X.shape[1]:>2} columns: wrong by {miss(walk(X, YEAR2, EXAM), YEAR2, EXAM):>5.0f}')""", "Each evening from January to August 2012, we learn anew and forecast the next day. *Like yesterday* is wrong by 847. Which step gets below it?")
C_RAIN = nb.code("u-nb-rain", "What does rain cost?", """past = np.arange(EXAM)
rain, dry = (table.rain[:EXAM] == 1).to_numpy(), ((table.rain + table.mist)[:EXAM] == 0).to_numpy()
print(f'simply compared: {y[:EXAM][rain].mean() - y[:EXAM][dry].mean():+.0f} rentals on a rainy day ({rain.sum()} days)')
names = 'rain mist degrees above20 above27 time humidity wind weekdays holiday'
print(f'with everything else held constant: {LinearRegression().fit(columns(names)[past], y[past]).coef_[0]:+.0f}')
print(f'humidity: {table.humidity[:EXAM][rain].mean():.0f}% on rainy days, {table.humidity[:EXAM][dry].mean():.0f}% on dry ones')
print(f'wind    : {table.wind[:EXAM][rain].mean():.0f} km/h on rainy days, {table.wind[:EXAM][dry].mean():.0f} km/h on dry ones')""", "On rainy days, far fewer bicycles are rented. But is that all due to the rain?")
C_TWINS = nb.code("u-nb-twins", "Two columns that say the same thing", """feels = (raw.atemp * 66 - 16).to_numpy()
both = np.stack([table.degrees, feels, table.time], 1)
print(f'correlation of degrees and feels: {np.corrcoef(table.degrees, feels)[0, 1]:.3f}')
for name, model in (('least squares', lambda: LinearRegression()), ('ridge        ', lambda: Ridge(20))):
    for half, days in (('odd days ', np.arange(1, EXAM, 2)), ('even days', np.arange(0, EXAM, 2))):
        scale = StandardScaler().fit(both[days])
        w = model().fit(scale.transform(both[days]), y[days]).coef_ / scale.scale_
        print(f'{name} {half}: degrees {w[0]:+4.0f}, feels {w[1]:+4.0f}, together {w[0] + w[1]:+4.0f}')""", "We learn once from the odd days, and once from the even ones. Shouldn't the weights be about the same?")
C_MEMORY = nb.code("u-nb-memory", "How long should the model remember?", """X = columns('degrees above20 above27 time humidity wind mist rain weekdays holiday yesterday last7')
for memory in (None, 365, 180, 120, 60, 30, 15):
    print(f'memory {str(memory):>4} days: wrong by {miss(walk(X, YEAR2, EXAM, memory), YEAR2, EXAM):.0f}')""", "Yesterday counts fully, and older days less and less. Is a very short memory the best, or a very long one?")
C_EXAM = nb.code("u-nb-exam", "The examination: once, and never again", """weather = 'degrees above20 above27 time humidity wind mist rain weekdays holiday'
s = pd.Series(y)
final = walk(columns(weather + ' yesterday last7'), EXAM, END, 120)
for name, f in (('like yesterday              ', s.shift(1).to_numpy()[EXAM:]), ('mean of the last 7 days     ', s.shift(1).rolling(7).mean().to_numpy()[EXAM:]),
                ('only degrees and time       ', walk(columns('degrees time'), EXAM, END)), ('all the weather, old = new  ', walk(columns(weather), EXAM, END)),
                ('weather, last days, memory  ', final)):
    print(f'{name}: wrong by {miss(f, EXAM, END):>5.0f} on average, and by {np.median(np.abs(f - y[EXAM:])):>4.0f} on a typical day')""", "September to December 2012. These 122 days have never been used for any decision. Does the order of the models stay the same?")
C_WORST = nb.code("u-nb-worst", "The seven worst days", """X = columns('degrees above20 above27 time humidity wind mist rain weekdays holiday yesterday last7')
f = walk(X, EXAM, END, 120)
error = f - y[EXAM:]
for i in np.argsort(-np.abs(error))[:7]:
    day = EXAM + i
    print(f'{raw.dteday[day]}: forecast {f[i]:>5.0f}, really {y[day]:>5.0f}   {table.degrees[day]:>3.0f} degrees, rain: {"yes" if table.rain[day] else "no"}')
print('too high on', int((error > 0).sum()), 'of', len(error), 'days')""", "Look at the dates. What do nearly all of them have in common?")
C_RANGE = nb.code("u-nb-range", "An honest forecast has two numbers", """X = columns('degrees above20 above27 time humidity wind mist rain weekdays holiday yesterday last7')
f = walk(X, YEAR2, END, 120)
error = np.abs(f - y[YEAR2:])
inside = []
for i in range(EXAM - YEAR2, END - YEAR2):
    width = np.quantile(error[i - 100:i], 0.8)              # of the last 100 misses, 80% were smaller than this
    inside.append(error[i] <= width)
print(f'for 31 December 2012: {f[-1]:.0f}, and with 80% probability between {f[-1] - width:.0f} and {f[-1] + width:.0f}')
print(f'we promised 80%. Really inside: {np.mean(inside):.0%} of {len(inside)} days')""", "We say *5,000, plus or minus so and so much*, and promise that it's right on 8 of 10 days. Is the promise kept?")
C_BUSY = nb.code("u-nb-busy", "Yes or no: do we need the second van?", """busy = (y > 6000).astype(int)
X = columns('degrees above20 above27 time humidity wind mist rain weekdays holiday yesterday last7')
p = []
for day in range(EXAM, END):
    scale = StandardScaler().fit(X[7:day])
    weight = np.exp(-(day - np.arange(7, day)) / 120)
    p.append(LogisticRegression(max_iter=2000).fit(scale.transform(X[7:day]), busy[7:day], weight).predict_proba(scale.transform(X[day:day + 1]))[0, 1])
p, truth = np.array(p), busy[EXAM:]
cost = lambda order: int((80 * order + 300 * (~order) * truth).sum())          # a van costs 80, a missing van 300
print('busy days:', truth.sum(), 'of', len(truth))
for name, order in (('never order it', p > 2), ('always order it', p > -1), ('if yesterday was busy', busy[EXAM - 1:END - 1] == 1), ('if the probability is above 80 / 300', p > 80 / 300)):
    print(f'{name:<36}: {cost(order):>6,} euros')
for low, high in ((0, 0.2), (0.2, 0.8), (0.8, 1)):
    part = (p >= low) & (p <= high)
    print(f'model says {low:.0%} to {high:.0%}: {part.sum():>2} days, really busy: {truth[part].mean():.0%}')""", "On days with more than 6,000 rentals, one van can't keep up. Ordering a second one costs 80 euros, and not having it costs 300. What do you order with a probability of 40%?")
C_WORK = nb.code("r-nb-work", "The way you'd do it at work: watch over your own model", """X = columns('degrees above20 above27 time humidity wind mist rain weekdays holiday yesterday last7')
f = walk(X, YEAR2, END, 120)
model, simple = np.abs(f - y[YEAR2:]), np.abs(y[YEAR2 - 1:-1] - y[YEAR2:])        # our misses, and those of "like yesterday"
for start in range(0, len(model) - 29, 30):
    a, b = model[start:start + 30].mean(), simple[start:start + 30].mean()
    print(f'from {raw.dteday[YEAR2 + start]}: model {a:>5.0f}, like yesterday {b:>5.0f}   {"ok" if a < b else "ALARM: the simple rule is better"}')""", "Every 30 days, we compare the model with *like yesterday*. Would you expect an alarm in this year?")

# ---------------------------------------------------------------------------
# Practice and Apply in the notebook
# ---------------------------------------------------------------------------
nb.text("## Part 2: Practice\n\nWrite your solution, run the cell, and then run the check cell under it. When the tests pass, it prints an output. Paste it on the page, in the *Practice* stage.\n\n**Four lines of pandas are enough for everything here:** `t['cnt']` is a column, `.to_numpy(float)` turns it into a NumPy array, `t.iloc[:500]` are the first 500 lines, and `pd.Series(y).shift(1)` moves everything down by one line, so that each day sees the value of the day before.")
P1 = nb.problem("Practice 1: The data detective", """
Write two tools that work for *any* table.

- `broken(a, b, limit)`: `a` and `b` are two arrays that belong together, such as the temperature and the temperature that people feel. Fit a **line** (`b` from `a`, least squares), and calculate the residuals. Return a sorted list of the positions at which the residual is further away from 0 than `limit` times the standard deviation of all the residuals.
- `adds_up(t, answer)`: `t` is a pandas table. Return a sorted list of pairs `(c, d)` of numeric columns, each pair in alphabetical order, whose sum is the column `answer` in **every** line. The answer itself mustn't be part of a pair.
""", """def broken(a, b, limit):
    # TODO
    pass


def adds_up(t, answer):
    # TODO
    pass""", """def broken(a, b, limit):
    a, b = np.asarray(a, float), np.asarray(b, float)
    slope, start = np.polyfit(a, b, 1)
    rest = b - (slope * a + start)
    return [int(i) for i in np.flatnonzero(np.abs(rest) > limit * rest.std())]


def adds_up(t, answer):
    names = sorted(c for c in t.columns if c != answer and pd.api.types.is_numeric_dtype(t[c]))
    return [(c, d) for i, c in enumerate(names) for d in names[i + 1:] if np.allclose(t[c] + t[d], t[answer])]""", '''def check():
    a = np.arange(40.0)
    b = 3 * a + 5
    b[7], b[31] = b[7] + 50, b[31] - 60
    out = broken(a, b, 3)
    assert out is not None, "broken returns nothing yet"
    assert 31 in out, "position 31 is far BELOW the line. Distances in both directions count"
    assert list(out) == [7, 31], f"{out}: compare each residual with limit * (standard deviation of the residuals)"
    assert list(broken(a, 3 * a + np.where(a % 2 == 0, 1.0, -1.0), 3)) == [], "here, nothing is unusual"
    t = pd.DataFrame({"sum": [3, 7, 9], "b": [1, 3, 4], "a": [2, 4, 5], "town": ["x", "y", "z"], "c": [1, 3, 5], "zero": [0, 0, 0]})
    out = adds_up(t, "sum")
    assert out is not None, "adds_up returns nothing yet"
    assert not any("sum" in p for p in out), "sum + zero = sum is no discovery. Leave the answer itself out"
    assert [tuple(p) for p in out] == [("a", "b")], f"{out}: a + c is only right in the first two lines"
    # And now for real
    day = broken(raw.temp, raw.atemp, 10)
    pairs = adds_up(raw, "cnt")
    return "broken sensor: " + ", ".join(raw.dteday[i] for i in day) + "\\n" + "gives the answer away: " + ", ".join(" + ".join(p) for p in pairs)''')
P2 = nb.problem("Practice 2: The forecast that was too good", """
Somebody has written this preparation, and is proud of how exact the forecast is. Repair it so that the examination becomes honest. We're not telling you how many mistakes it contains. `prepare(t)` gets the raw table, and returns `(Xtr, ytr, Xte, yte)`:

- Three columns, in this order: `temp`, `instant`, and the mean of `cnt` over the **seven days before** the day.
- The first seven days are left out, because they don't have a full week before them.
- Training: the days up to (and without) line number 500 of the raw table. Testing: everything from line 500 on.
- Each column: minus the mean, divided by the standard deviation (`.std()` of NumPy).
""", """def prepare(t):
    t = t.assign(week=t.cnt.rolling(7).mean()).iloc[7:]
    t = t.sample(frac=1, random_state=0)
    X = t[["temp", "instant", "week", "casual"]].to_numpy(float)
    X = (X - X.mean(0)) / X.std(0)
    y = t.cnt.to_numpy(float)
    return X[:493], y[:493], X[493:], y[493:]""", """def prepare(t):
    t = t.assign(week=t.cnt.shift(1).rolling(7).mean()).iloc[7:]
    X = t[["temp", "instant", "week"]].to_numpy(float)
    y = t.cnt.to_numpy(float)
    X = (X - X[:493].mean(0)) / X[:493].std(0)
    return X[:493], y[:493], X[493:], y[493:]""", '''def check():
    keep = raw.copy()
    out = prepare(raw)
    assert out is not None, "prepare returns nothing yet"
    Xtr, ytr, Xte, yte = out
    assert raw.equals(keep), "the raw table has been changed"
    assert len(ytr) == 493 and len(yte) == 231, f"{len(ytr)} and {len(yte)} days. Lines 7 to 499 are for learning, and the rest is for testing"
    real = raw.cnt.to_numpy(float)
    assert np.array_equal(yte, real[500:]) and np.array_equal(ytr, real[7:500]), "the days have been mixed. Learn from the past, and test on the future"
    assert Xtr.shape[1] == 3, f"three columns, and not {Xtr.shape[1]}. Which of them is only counted in the evening?"
    line = lambda v, w: abs(np.corrcoef(v, w)[0, 1]) > 1 - 1e-9
    week = raw.cnt.shift(1).rolling(7).mean().to_numpy()
    assert line(np.r_[Xtr[:, 0], Xte[:, 0]], raw.temp[7:]) and line(np.r_[Xtr[:, 1], Xte[:, 1]], raw.instant[7:]), "the first two columns should be temp and instant"
    assert not line(np.r_[Xtr[:, 2], Xte[:, 2]], raw.cnt.rolling(7).mean()[7:]), "the mean of the week contains the day itself, so a seventh of the answer is in it"
    assert line(np.r_[Xtr[:, 2], Xte[:, 2]], week[7:]), "the third column should be the mean of the seven days before"
    assert np.allclose(Xtr.mean(0), 0, atol=1e-9) and np.allclose(Xtr.std(0), 1, atol=1e-9), "mean and standard deviation: only from the days for learning"
    # And now for real
    def grade(Xtr, ytr, Xte, yte):
        return np.abs(LinearRegression().fit(Xtr, ytr).predict(Xte) - yte).mean()
    t = raw.assign(week=raw.cnt.rolling(7).mean()).iloc[7:].sample(frac=1, random_state=0)
    X, v = t[["temp", "instant", "week", "casual"]].to_numpy(float), t.cnt.to_numpy(float)
    return f"before: wrong by {grade(X[:493], v[:493], X[493:], v[493:]):.0f}\\nhonest: wrong by {grade(*out):.0f}"''')

nb.text("## Part 3: Apply\n\nYour own solution. Paste the three outputs on the page, in the *Apply* stage.")
A1 = nb.problem("Milestone 1: From the raw table to columns", """
- `weather_columns(t)`: gets the raw table (or a part of it), and returns a NumPy matrix with one line per day and **15 columns**, in this order:
    1. the degrees: `temp * 47 - 8`
    2. the degrees above 20, otherwise 0
    3. the degrees above 27, otherwise 0
    4. the time in years: `instant / 365`
    5. the humidity in per cent: `hum * 100`. A 0 is a broken sensor: take the value of the line before. (The first line is never broken.)
    6. the wind: `windspeed * 67`
    7. and 8. one column for `weathersit` equal to 2, and one for 3 or more (1.0 or 0.0)
    9. to 14. one column for each `weekday` from 1 to 6 (0, Sunday, has none)
    15. `holiday`
- `history(y)`: gets the rentals of all the days in order, and returns a matrix with **two columns**: the value of the day before, and the mean of the seven days before (without the day itself). Where there aren't enough days yet, `np.nan`.
""", """def weather_columns(t):
    # TODO
    pass


def history(y):
    # TODO
    pass""", """def weather_columns(t):
    degrees = t.temp.to_numpy(float) * 47 - 8
    humidity = t.hum.to_numpy(float) * 100
    for i in range(1, len(humidity)):
        if humidity[i] == 0:
            humidity[i] = humidity[i - 1]
    sky, weekday = t.weathersit.to_numpy(), t.weekday.to_numpy()
    out = [degrees, np.maximum(0, degrees - 20), np.maximum(0, degrees - 27), t.instant / 365, humidity, t.windspeed * 67, sky == 2, sky >= 3]
    out += [weekday == k for k in range(1, 7)] + [t.holiday]
    return np.stack([np.asarray(c, float) for c in out], 1)


def history(y):
    s = pd.Series(np.asarray(y, float)).shift(1)
    return np.stack([s, s.rolling(7).mean()], 1)""", '''def check():
    keep = raw.copy()
    X = weather_columns(raw)
    assert X is not None, "weather_columns returns nothing yet"
    assert isinstance(X, np.ndarray) and X.shape == (731, 15), f"731 lines and 15 columns, and not {np.shape(X)}"
    assert raw.equals(keep), "the raw table has been changed. Work with a copy of the column"
    assert np.allclose(X[:, 0], table.degrees), "column 1: temp * 47 - 8"
    assert X[:, 1].min() == 0 and np.allclose(X[:, 1], np.maximum(0, table.degrees - 20)), "column 2: below 20 degrees it's 0, and never negative"
    assert np.allclose(X[:, 2], np.maximum(0, table.degrees - 27)), "column 3: the degrees above 27"
    assert np.allclose(X[:, 3], raw.instant / 365), "column 4: instant / 365"
    assert X[:, 4].min() > 1, "10 March 2011 still has a humidity of 0%"
    assert np.allclose(X[:, 4], table.humidity), "column 5: per cent, and instead of 0 the value of the day before"
    assert np.allclose(X[:, 5], table.wind) and np.allclose(X[:, 6], table.mist) and np.allclose(X[:, 7], table.rain), "columns 6 to 8: wind, weathersit 2, weathersit 3 or more"
    assert np.allclose(X[:, 8:14], np.stack([raw.weekday == k for k in range(1, 7)], 1)), "columns 9 to 14: Monday to Saturday"
    assert np.allclose(X[:, 14], raw.holiday), "column 15: holiday"
    assert np.allclose(weather_columns(raw.iloc[400:410]), X[400:410]), "it also has to work for a part of the table, whose index doesn't begin with 0"
    H = history(np.arange(10.0) ** 2)
    assert H is not None, "history returns nothing yet"
    assert H.shape == (10, 2) and np.isnan(H[0, 0]) and np.isnan(H[:7, 1]).all(), "where there aren't enough days yet, there should be np.nan"
    assert H[3, 0] == 4, "column 1: the value of the day BEFORE"
    assert np.isclose(H[7, 1], 13), "column 2: day 7 gets the mean of days 0 to 6, without itself"
    # And now for real
    f = LinearRegression().fit(X[:EXAM], y[:EXAM]).coef_
    H = history(y)
    return f"for 31 December 2012: yesterday {H[-1, 0]:.0f}, the last week {H[-1, 1]:.0f}\\none degree more, when it's cold: {f[0]:+.0f} rentals\\none degree more, above 27 degrees: {f[0] + f[1] + f[2]:+.0f} rentals"''')
A2 = nb.problem("Milestone 2: Your own regression, with a memory and with ridge", """
- `memory_weights(n, memory)`: returns `n` weights for `n` days in order. The last day (yesterday) has the age 1, the one before it the age 2, and so on. Weight: $e^{-\\\\text{age} / \\\\text{memory}}$.
- the class `Forecaster(lam)`, a linear regression without scikit-learn:
    - `fit(X, y, weights)`: remembers the mean and the standard deviation of each column of `X` (ordinary ones, without the weights; where the deviation is 0, take 1). With the standardised columns, it finds the intercept $b$ and the weights $w$ that make $\\\\sum_i c_i (y_i - b - w^\\\\top z_i)^2 + \\\\lambda \\\\lVert w \\\\rVert^2$ as small as possible. The intercept isn't punished. Returns `self`.
    - `predict(X)`: returns the forecasts for new lines.

Put a column of ones in front of the standardised matrix, and call the result $A$. Then it's one system of equations: $(A^\\\\top C A + \\\\lambda D)\\\\,v = A^\\\\top C y$. $C$ has the weights on its diagonal, and $D$ is the identity matrix with a 0 at the place of the intercept.
""", """def memory_weights(n, memory):
    # TODO
    pass


class Forecaster:
    def __init__(self, lam):
        self.lam = lam

    def fit(self, X, y, weights):
        # TODO
        return self

    def predict(self, X):
        # TODO
        pass""", """def memory_weights(n, memory):
    age = np.arange(n, 0, -1)
    return np.exp(-age / memory)


class Forecaster:
    def __init__(self, lam):
        self.lam = lam

    def _matrix(self, X):
        return np.column_stack([np.ones(len(X)), (X - self.mean) / self.std])

    def fit(self, X, y, weights):
        self.mean, self.std = X.mean(0), X.std(0)
        self.std = np.where(self.std == 0, 1, self.std)
        A = self._matrix(X)
        D = np.eye(A.shape[1])
        D[0, 0] = 0
        self.v = np.linalg.solve(A.T @ (weights[:, None] * A) + self.lam * D, A.T @ (weights * y))
        return self

    def predict(self, X):
        return self._matrix(X) @ self.v""", '''def check():
    c = memory_weights(3, 2)
    assert c is not None, "memory_weights returns nothing yet"
    assert len(c) == 3 and c[-1] > c[0], "the LAST one is yesterday, and has the largest weight"
    assert np.allclose(c, np.exp([-1.5, -1, -0.5])), "yesterday has the age 1, and not 0"
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3)) * [1, 10, 0.1] + [5, -3, 0]
    v = X @ [2, -1, 30] + 7 + rng.normal(size=60)
    c = memory_weights(60, 20)
    p = Forecaster(0.0).fit(X, v, np.ones(60)).predict(X[:5])
    assert p is not None, "predict returns nothing yet"
    assert np.allclose(p, LinearRegression().fit(X, v).predict(X[:5])), "without ridge and with equal weights, it has to be ordinary least squares"
    assert np.allclose(Forecaster(0.0).fit(X, v, c).predict(X[:5]), LinearRegression().fit(X, v, c).predict(X[:5])), "the weights of the days aren't right yet. Each line of A and each y is multiplied once by its weight"
    scale = StandardScaler().fit(X)
    right = lambda lam: Ridge(lam).fit(scale.transform(X), v, c).predict(scale.transform(X[:5]))
    strong = Forecaster(1e9).fit(X, v, c).predict(X[:5])
    assert np.allclose(strong, np.average(v, weights=c), rtol=1e-3), "with a huge lambda, the weighted mean of y should be left over. Is the intercept being punished?"
    assert np.allclose(Forecaster(3.0).fit(X, v, c).predict(X[:5]), right(3.0)), "ridge isn't right yet. Lambda is added on the diagonal, once per column"
    one = np.column_stack([X, np.full(60, 4.0)])
    assert np.allclose(Forecaster(1.0).fit(one, v, c).predict(one[:5]), right(1.0)), "a column that's always the same has the deviation 0. Divide by 1 instead"
    # And now for real
    X = weather_columns(raw)
    both = [Forecaster(1.0).fit(X[:EXAM], y[:EXAM], w).predict(X[EXAM:EXAM + 1])[0] for w in (np.ones(EXAM), memory_weights(EXAM, 120))]
    return f"1 September 2012, really: {y[EXAM]:.0f}\\nforecast, all the days count equally: {both[0]:.0f}\\nforecast, with a memory of 120 days: {both[1]:.0f}"''')
A3_TEXT = """
- `examine(t, forecast, start)`: plays through the calendar. For each line number from `start` to the end of `t`, `forecast(past, today)` is called: `past` is the table of **all** the days before, and `today` is a table with one single line, **without the columns `casual`, `registered` and `cnt`**. It returns one number. Return all the numbers together, as one NumPy array.
- `my_forecast(past, today)`: **your own solution.** Everything is allowed that's known in the evening before: your columns, your `Forecaster`, other hinges, products, cyclic columns, a different memory, a rule, or a mixture.

The examination: the last 122 days. *Like yesterday* is wrong by 916 on average. Yours has to be wrong by **no more than 700**. **Play fair:** try things out on the days from 365 to 608 (`examine(raw.iloc[:609], my_forecast, 365)`), and use the check cell only when you've decided.
"""
A3_SOLUTION = """def examine(t, forecast, start):
    out = []
    for day in range(start, len(t)):
        today = t.iloc[day:day + 1].drop(columns=["casual", "registered", "cnt"])
        out.append(float(forecast(t.iloc[:day], today)))
    return np.array(out)


def my_forecast(past, today):
    X = weather_columns(pd.concat([past, today]))                 # so a broken sensor can look at the day before
    H = history(np.append(past.cnt.to_numpy(float), np.nan))      # today's own value isn't known
    X = np.concatenate([X, H], 1)
    model = Forecaster(1.0).fit(X[7:-1], past.cnt.to_numpy(float)[7:], memory_weights(len(past) - 7, 120))
    return max(0, model.predict(X[-1:])[0])"""
A3 = nb.problem("Milestone 3: Your solution, examined as in real life", A3_TEXT, """def examine(t, forecast, start):
    # TODO
    pass


def my_forecast(past, today):
    # TODO: your own solution. This one is the simple rule
    return past.cnt.iloc[-1]""", A3_SOLUTION, '''def check():
    seen = []
    def spy(past, today):
        seen.append((len(past), len(today), {"casual", "registered", "cnt"} & set(today.columns), "cnt" in past.columns, int(today.instant.iloc[0])))
        return len(past)
    out = examine(raw.iloc[:20], spy, 17)
    assert out is not None, "examine returns nothing yet"
    assert [s[0] for s in seen] == [17, 18, 19], f"lengths of the past: {[s[0] for s in seen]}. Each evening, one more day is known"
    assert all(s[1] == 1 for s in seen), "today is a table with one line: t.iloc[day:day + 1]"
    assert not any(s[2] for s in seen), "casual, registered and cnt are only counted tomorrow evening"
    assert all(s[3] for s in seen), "but for the past, the answers are needed"
    assert [s[4] for s in seen] == [18, 19, 20], "today has to be the day right after the past"
    assert isinstance(out, np.ndarray) and out.tolist() == [17, 18, 19]
    mine = np.abs(examine(raw, my_forecast, EXAM) - y[EXAM:])
    simple = np.abs(y[EXAM - 1:-1] - y[EXAM:])
    assert mine.mean() <= 700, f"wrong by {mine.mean():.0f} on average. Like yesterday: {simple.mean():.0f}, and the goal is 700. Does your model know both the weather and the last days? And does it follow when the world changes?"
    print(f"like yesterday {simple.mean():.0f}, YOU {mine.mean():.0f} | on a typical day: {np.median(simple):.0f}, YOU {np.median(mine):.0f}. Write these numbers into your report!")
    return f"122 days, each time learned only from the past\\nbetter than 'like yesterday': {mine.mean() < simple.mean()}\\nso much of the error is gone: {1 - mine.mean() / simple.mean():.0%}"''')
nb.text("""## Finished?

Paste the three outputs on the page. And then write your **report**, one page, for the head of the bicycle rental: the question, what you found in the data, how you examined it, the result (with *like yesterday* next to it), on which days the forecast is no good, and your recommendation. Put the notebook and the report on GitHub: this is your first project that you can show.""")
nb.save()

# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------
N = dict(nb.names)
np, EXAM, YEAR2, columns, walk, y = (N[k] for k in ("np", "EXAM", "YEAR2", "columns", "walk", "y"))
ALL = "degrees above20 above27 time humidity wind mist rain weekdays holiday yesterday last7"
m = N["LinearRegression"]().fit(columns("degrees above20 above27 time")[:EXAM], y[:EXAM])
assert [round(v) for v in (m.intercept_, *m.coef_)] == [568, 145, -99, -324, 2006] and near(568 + 145 * 25 - 99 * 5 + 2006 * 1.67, 7048, 1)
f = walk(columns(ALL), EXAM, 731, 120)
better = np.abs(y[EXAM - 1:-1] - y[EXAM:]) - np.abs(f - y[EXAM:])
wrong = np.sort(np.abs(f - y[EXAM:]))
assert round(better.mean(), -1) == 290 and round(better.std() / 122 ** 0.5) == 83 and round(100 * (better > 0).mean()) == 61 and round(100 * wrong[-7:].sum() / wrong.sum()) == 26 and round(wrong[:-7].mean()) == 494 and y[-1] == 2729
assert near(1 - 628 / 916, 0.314, 0.001) and round(np.exp(-30 / 120), 2) == 0.78 and round(np.exp(-1), 2) == 0.37 and round(np.exp(-365 / 120), 2) == 0.05 and round(sum(np.exp(-k / 120) for k in range(1, 3000))) == 120
assert round(5600 / 3406, 2) == 1.64 and N["raw"].registered.corr(N["raw"].cnt) > 0.94
ORANGE, PURPLE, GREY = "#E8871E", "#7B287D", "#8A8A8A"

TRACE = """degrees = 25
level = 568 + 2006 * 1.67
slope_cold = 145
slope_warm = 145 - 99
warm = degrees - 20
forecast = level + slope_cold * 20 + slope_warm * warm
forecast = round(forecast)
really = 6140
miss = abs(forecast - really)"""

CODE_MEMORY = """import numpy as np
rng = np.random.default_rng(1)
# 400 days. After day 250, a second station opens, and everything jumps up
days = np.arange(400)
weather = rng.normal(size=400)
y = 50 + 10 * weather + 40 * (days >= 250) + rng.normal(0, 5, 400)
A = np.stack([np.ones(400), weather], 1)

def walk(memory):
    miss = []
    for d in range(260, 400):                     # the examination begins 10 days after the jump
        c = np.exp(-(d - days[:d]) / memory)
        v = np.linalg.solve(A[:d].T @ (c[:, None] * A[:d]), A[:d].T @ (c * y[:d]))
        miss.append(abs(A[d] @ v - y[d]))
    return np.mean(miss)

for memory in (3, 10, 30, 100, 300, 10_000):
    print(f'memory {memory:>6} days: wrong by {walk(memory):5.1f}')
print('and the noise alone would already be:', round(5 * np.sqrt(2 / np.pi), 1))"""

UNDERSTAND = [
    story("Two Hundred Bicycles in the Rain", r"""
Ravi comes in soaking wet, and orders a chai before he's even sat down.

"Two hundred bicycles," he says. "I had two hundred extra ones brought to the station this morning. The sun was supposed to shine. And then it rains, and nobody comes."

Ravi works for the bicycle rental. Every evening, he has to say how many will be needed on the next day. If he says too many, they stand around, and the van was for nothing. If he says too few, people stand in front of empty racks, and get annoyed.

"How do you do it?" asks Meena's niece.

"By feeling."

The niece takes out her notebook. She's now learned six chapters about lines. Lines with many columns, bent lines, lines that are held back, lines that say yes or no. "I could draw you a line."

Ravi laughs. "A line? For *that*?"

Meena puts the chai in front of him. "How many did you need yesterday?"

"Four thousand, roughly."

"Then say four thousand," says Meena. "And if her line can do it better than that, I'll pay for your chai." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
This is your first project: **one question, real data, and everything from B2.** You get each day of two years at the bicycle rental of Washington, D.C.: 731 days, with weather, weekday, and number of rentals. (Ravi never wrote his numbers down. So we practise with a city that did.)

There isn't much new theory. What's new is that nobody tells you what the next step is. Seven stages, as in every real project:

1. **The question:** who decides what with it?
2. **Look,** and distrust.
3. **The examination:** as in real life.
4. **The simple solution** as a yardstick.
5. **The model,** column by column.
6. **The judgement:** when is it good, and when isn't it?
7. **The report.**

You need B1.2 (splitting data), B2.1, B2.3 (hinges), B2.4 (ridge) and B2.5 (yes or no). Take your time: two or three evenings are normal. A good place for a break is after stage 4."""),
    callout("u-notebook", "note", "This chapter runs in a notebook", r"""
In the chapters so far, your Python ran here on the page. A project needs a file with data, and you'd like to keep your code. So this one runs in a **notebook**: a page with cells of code, on a computer that Google (Colab) lends you for free. You only need a Google account.

- Every program on this page has the button **Open in Colab**. All of them are in *one* notebook, in the same order.
- First run the very first cell there. It loads the data. Then *Shift + Enter* runs any other cell.
- As always: first guess, and then run. The outputs are already printed here, so you can also read the chapter on the bus.

Most people who work with data use notebooks every day. So this is part of what you learn here."""),
    callout("u-question", "key-idea", "Stage 1: What is to be decided?", r"""
*"Predict the number of rentals"* isn't a question yet. Ask: **who does what differently because of it, and what do they know at that moment?**

Ravi decides in the *evening* how many bicycles will be ready on the *next day*. From this, a lot follows:

- We need a **number** for tomorrow, so this is a regression.
- We're allowed to use: the calendar, the weather **forecast**, and all the days up to today. Nothing that's only counted tomorrow.
- Our measure is the **average miss**: by how many rentals are we wrong? Ravi understands this without any explanation. (The name for it is *mean absolute error*, B1.5.)
- Later comes a second question, with yes or no: *do we need the second van?*

Write these sentences down before you open the table. They'll tell you later which columns are allowed."""),
    C_LOOK,
    worked("u-we-look", "Two things at the same time", [
        ("The seasons", "In January, hardly anybody cycles, and in July, many people do. You'd have expected that."),
        ("The growth", "April 2012 has far more rentals than April 2011: 5,807 instead of 3,162. The rental is new, and becomes better known."),
        ("How large is the growth?", r"On average over the year, from $3{,}406$ to $5{,}600$ per day. That's a factor of $1.64$."),
        ("Why does this matter so much?", "Whoever learns only from 2011 has never seen a day with 7,000 rentals. And *like a year ago* will be far too low."),
        ("The name for it", "If the level of a series rises or falls for a long time, this is a **[[trend]]**. What returns every year is a **[[season]]**. Both are in our data, and you mustn't mix them up.")],
        "Always draw data in the order of time first. Ten lines of `#` are enough for it."),
    callout("u-detective", "key-idea", "Stage 2: Look, and distrust", r"""
This table has been used in thousands of courses. It has no empty fields, and no duplicates. And still, there are mistakes in it. So for each column, ask:

1. **What does it mean,** and in which unit?
2. **When was it known?** In the evening before, or only afterwards?
3. **Which values are impossible?**
4. **Do two columns contradict each other?**
5. **Is a column too good to be true?**"""),
    C_DETECTIVE,
    worked("u-we-detective", "Four finds", [
        ("10 March 2011: a humidity of 0%", "That doesn't exist, not even in the desert. And on this day, it rained! The sensor was broken, and somebody entered a 0. This is a *missing value in disguise*. We take the value of the day before."),
        ("17 August 2012: 26 degrees, and it feels like 0", "Each of the two numbers is possible on its own. Only *together* do they make no sense. We found it with a line: fit *feels* from *degrees*, and look for the largest residual. So regression is also a tool for finding mistakes."),
        ("29 October 2012: 22 rentals", "A mistake? No! On this day, Hurricane Sandy came. The number is right, and the day is unusual. So it stays in."),
        ("`casual + registered = cnt`", "On all 731 days. Two columns that together *are* the answer. More about this in a moment."),
        ("What's the difference between the first three?", "A wrong value you repair. A strange but true value you keep. To find out which one it is, you don't need statistics. You need a newspaper.")],
        "Write down each find, and what you decided. In a year, somebody will ask."),
    C_LEAK,
    worked("u-we-leak", "Ask the evening before", [
        ("`casual` and `registered`", "How many people rented without being members, and how many with. Together, that's everybody."),
        ("Why must we not use them?", "They're counted *tomorrow*. In the evening, when Ravi decides, these two fields are empty."),
        ("Would you notice it from the result?", "An average miss of 0.0: here, yes. But if you take only `registered`, you get a model that's merely *suspiciously good*. And then many people are pleased, instead of distrusting it."),
        ("And the weather of the day?", "Good question! The table contains the weather as it was *measured*. Ravi only has the *forecast*. So our result will be a little too good. We can't repair this, because nobody saved the old forecasts. But it belongs in the report.")],
        "For each column: could I have filled it in the evening before? If not, out with it. This is called a *leak* (B1.2)."),
    compare("u-table-when", "When is each column known?", ["Column", "Known in the evening?", "So"], [
        ["weekday, holiday, date", "Yes, for years ahead", "Use it"], ["rentals of yesterday and last week", "Yes", "Use it: they show the level at the moment"], ["temperature, wind, rain, humidity", "Only as a forecast", "Use it, and say so in the report"],
        ["`casual`, `registered`", "**No.** Counted afterwards", "Throw them out"], ["\"feels like\"", "As a forecast. But it's nearly the same as the temperature", "Leave it out (stage 5)"]]),
    callout("u-exam", "key-idea", "Stage 3: An examination like real life", r"""
In real life, the model learns from the *past*, and is used *tomorrow*. So we also examine it like that: play through the calendar, one evening after another.

**[[walk-forward validation]]:** learn from all the days so far, and forecast the next one. Then move on by one day, learn again, and forecast again.

We split the two years into three parts:

- **Days 0 to 364,** the year 2011: only for learning.
- **Days 365 to 608,** January to August 2012: for *trying things out*. Which columns, which settings?
- **Days 609 to 730,** September to December 2012: the *examination*. Once, at the very end."""),
    C_SPLIT,
    worked("u-we-split", "Why is the mixed grade so much better?", [
        ("Mixed at random: wrong by 582", "To forecast a Tuesday in October, the model knows the Monday before it *and the Wednesday after it*."),
        ("Past → future: wrong by 871", "Now it doesn't know anything about October. That's how it will be for Ravi."),
        ("So how large is the self-deception?", r"$\frac{871}{582} \approx 1.5$. In real life, the error is one and a half times as large as promised."),
        ("When may you mix?", "If the examples have no order, and have nothing to do with each other. For example, 1,000 flowers on a meadow. With days, weeks and customers who return, nearly never.")],
        "The examination has to be as difficult as real life. Otherwise it's only a compliment."),
    callout("u-simple", "key-idea", "Stage 4: First, a simple solution", r"""
Meena has already said it: *"Say the same as yesterday."* That's a forecast without any learning, and nobody has to explain it.

**Every model has to beat the best simple rule.** If it can't, the rule is the solution. So measure it first, *before* you fall in love with your model."""),
    C_SIMPLE,
    worked("u-we-simple", "What the five rules tell you", [
        ("Always the mean so far: 2,071", "Hopeless. The mean contains the whole small year 2011."),
        ("Like a year ago: 2,300", "Even worse! The season is right, but the growth is missing."),
        ("Like last week: 1,003", "The same weekday, and the level is nearly right. But the weather has changed."),
        ("Like yesterday: 847", "Meena's rule. Level and season are right."),
        ("Mean of the last seven days: 784", "The best one here. One single day is random, and a mean of seven is calmer (A5.5)."),
        ("What did we learn from this?", "The most important thing is the *level at the moment*. Any model that doesn't know it will have a hard time. We'd never have noticed this if we'd begun with the model.")],
        "Simple rules aren't only a yardstick. They also show what the data are made of."),
    quick("u-qc-naive", "On Monday, there were 4,200 rentals, on Tuesday 3,600, and on Wednesday 4,500. By how much is *like yesterday* wrong on average, for Tuesday and Wednesday?", "750", r"$\frac{|4200 - 3600| + |3600 - 4500|}{2} = \frac{600 + 900}{2}$."),
    callout("u-model", "key-idea", "Stage 5: The model, column by column", r"""
Now come your lines. But not all the columns at once! Add one group after another, and measure each time. Then you know *what* helps, and *how much*.

Begin with the most important column, the temperature. Is a straight line good enough for it?"""),
    C_CURVE,
    viz("u-viz", "Bend the line yourself", "function-plot", {
        "x": {"min": -5, "max": 35, "label": "degrees"}, "y": {"min": 0, "max": 7000, "label": "rentals"},
        "params": [{"name": "a", "min": 0, "max": 250, "step": 10, "value": 130, "label": "slope when it's cold"}, {"name": "b", "min": -250, "max": 50, "step": 10, "value": 0, "label": "change of the slope at 20"}, {"name": "c", "min": -500, "max": 50, "step": 10, "value": 0, "label": "change of the slope at 27"}],
        "functions": [{"expr": "1800 + a*x + b*max(0, x - 20) + c*max(0, x - 27)", "label": "your line with two hinges", "color": PURPLE}],
        "points": [{"x": "-1", "y": "1509", "color": ORANGE}, {"x": "3", "y": "2050", "color": ORANGE}, {"x": "8", "y": "3525", "color": ORANGE}, {"x": "12.5", "y": "4300", "color": ORANGE}, {"x": "17.5", "y": "5491", "color": ORANGE}, {"x": "22.5", "y": "5665", "color": ORANGE}, {"x": "27.5", "y": "5754", "color": ORANGE}, {"x": "31", "y": "4804", "color": ORANGE}],
        "instructions": "The orange points are the means from the cell above. First try it with the upper slider alone: a straight line is either too low in spring, or too high in summer. Then bend it at 20 degrees, and again at 27. (The means contain both years, so the numbers differ a little from those of the model.)"}),
    worked("u-we-hand", "One forecast by hand", [
        ("The model", r"Four columns, learned from the first 609 days, rounded: $568 + 145 \cdot \text{degrees} - 99 \cdot \max(0, \text{degrees} - 20) - 324 \cdot \max(0, \text{degrees} - 27) + 2006 \cdot \text{years}$."),
        ("The day", r"1 September 2012: that's $1.67$ years after the start. Let's say that 25 degrees are forecast."),
        ("The temperature", r"$145 \cdot 25 = 3625$, and $-99 \cdot 5 = -495$. The third part is 0, because 25 is below 27."),
        ("The level", r"$568 + 2006 \cdot 1.67 = 3918$."),
        ("Together", r"$3918 + 3625 - 495 = 7048$ rentals."),
        ("What does the 2,006 mean?", "Each year, 2,006 rentals per day are added. So the model believes that it goes on like this *forever*. In the year 2030, half of Washington would be on a bicycle. A trend is only borrowed from the past.")],
        "Above 20 degrees, one more degree brings 46 instead of 145. Above 27, it costs 278. The hinges say it so clearly that Ravi understands it, too."),
    C_BUILD,
    worked("u-we-build", "Read the staircase", [
        ("Only the temperature: 1,533", "Much worse than *like yesterday*. A good column alone isn't a good model yet."),
        ("+ time: 873", "The largest step. Now the model knows that the rental is growing."),
        ("+ weather: 776, + weekday: 759", "The weather helps. The weekday hardly does! Why? On working days, the members cycle to work, and at weekends, the tourists come. Together, it's about the same."),
        ("+ two hinges: 623", "Two columns that cost nothing, and they bring 136. That's more than the weather and the weekday together. It pays to look at the picture."),
        ("+ yesterday and the last seven days: 566", "The simple rule isn't the *enemy* of the model. It can become a column of it."),
        ("Where are we?", r"*Like yesterday*: 847. Our line: 566. So a third of the error is gone.")],
        "No column was added because \"more is better\", but because it was measured. And always on the days for trying things out, never on those of the examination."),
    callout("u-weights", "definition", "What a weight means, and what it doesn't", r"""
The great strength of linear models: you can *read* them. But read carefully (B2.1):

**The weight of a column says how the forecast changes if this column grows by 1, *and all the other columns stay as they are*.**

The second half of the sentence is the important one. Two examples show what happens if you forget it."""),
    C_RAIN,
    worked("u-we-rain", "What does rain really cost?", [
        ("Simply compared: 2,802 fewer", "The mean of all the rainy days, minus the mean of all the dry ones."),
        ("In the model: 1,451 fewer", "Only half!"),
        ("Where is the other half?", "Rainy days are different in other ways, too. It's windier, and more humid. And with only 18 such days, chance decides which season and which year they fall in. All this, the simple comparison blames on the rain."),
        ("So is 1,451 the truth?", "Not quite, either. The humidity is so high *because* it's raining. But the model compares a rainy day with a dry one that's *equally humid*. So a part of the rain is hidden in the weight of the humidity."),
        ("What do you say to Ravi?", "*\"When it rains, expect about 1,500 to 2,800 fewer.\"* And that's honest: 18 days don't give more than that.")],
        "A weight answers exactly one question: everything else equal. Ask yourself whether this is the question that you have."),
    C_TWINS,
    worked("u-we-twins", "Two columns fight over one job", [
        ("A correlation of 0.99", "*Degrees* and *feels like* say almost the same thing."),
        ("Learned from the odd days", r"$-39$ for degrees, and $+119$ for feels. So does warmth drive people away?"),
        ("Learned from the even days", r"$+90$ and $+12$. Completely different!"),
        ("Look at the sum", r"$+80$ and $+102$. This is nearly equal. So the data know the *joint* effect quite well. They just don't know how to divide it between the two."),
        ("Ridge (B2.4)", "It doesn't like large weights, so it divides the work fairly: 49 and 47, and then 59 and 36. Much calmer."),
        ("The simplest solution", "Throw one of the two out. *Feels like* also had a broken sensor.")],
        "If two columns say the same, their single weights mean nothing. The forecast can still be good. This is called *collinearity*."),
    callout("u-memory", "definition", "A model that forgets", r"""
The rental of 2012 isn't that of 2011. So should an old day count as much as last week? We give each day a weight that gets smaller with its age:

$$c = e^{-\text{age} / \text{memory}}$$

and minimise $\sum_i c_i (y_i - \hat y_i)^2$. This is called **[[weighted least squares]]**. The normal equations stay almost the same: $X^\top C X\, w = X^\top C y$, with the weights $c_i$ on the diagonal of $C$.

It's the same idea as in B2.2, where a model keeps learning with every new example: what's new counts more."""),
    worked("u-we-memory", "How much is an old day still worth?", [
        ("A memory of 120 days", r"Yesterday: $e^{-1/120} = 0.99$."),
        ("A month ago", r"$e^{-30/120} = 0.78$."),
        ("Four months ago", r"$e^{-1} = 0.37$."),
        ("A year ago", r"$e^{-365/120} = 0.05$. Almost forgotten."),
        ("How many days does the model still have?", r"All the weights added up: about $120$. It learns as if it had 120 days, and no longer 600."),
        ("The price", "17 weights from 120 days: that's getting tight. If the memory is too short, the model chases after every random day. So there's a best value in the middle. It's the same balance as in B1.3.")],
        "A short memory follows quickly, and trembles. A long one is calm, and comes too late."),
    C_MEMORY,
    predict("u-predict", "We chose the memory of 120 days because it was the best one from January to August 2012 (514). How large will the average miss be in the examination, from September to December?", ["Exactly 514, because it's the same model", "Probably larger, because we looked for the best value on the old days, and because autumn is a new time", "Certainly smaller, because it has more days to learn from"], 1,
            "We tried out seven memories and six groups of columns, and kept the best. A bit of this was luck. And autumn has things that the model has hardly ever seen. Now look at what really comes out."),
    C_EXAM,
    worked("u-we-exam", "Read the result like a sceptic", [
        ("628 instead of 514", "The examination is harder than the trial. This is normal, and the 628 is the number that you write in the report."),
        ("Compared with *like yesterday*", r"$1 - \frac{628}{916} = 31\%$. Nearly a third of the error is gone. Meena has to pay for the chai."),
        ("Is that chance?", r"Day by day, our line is better by $290$ on average. The standard error is $83$. So the 95% range is about $125$ to $455$: clearly above 0."),
        ("Is it always better?", "No! On 61% of the days. On the other 39%, Meena's rule was closer."),
        ("Two measures, two stories", "On average, we're wrong by 628, and on a typical day (the median) by only 401. So there must be a few days on which everything goes wrong. Those are the ones we'll look at now."),
        ("And the line with only temperature and time?", "1,193: much *worse* than the simple rule. Anyone who'd stopped there, and hadn't measured the rule, would have sold Ravi a step backwards.")],
        "One number is never enough: next to it belong the simple rule, the uncertainty, and the typical day."),
    callout("u-judge", "key-idea", "Stage 6: Judge it from all sides", r"""
Three questions for every regression model:

1. **Where is it very wrong,** and what do these days have in common?
2. **How certain is a single forecast?** A number without a range promises too much.
3. **What does a mistake cost,** and in which direction?"""),
    C_WORST,
    worked("u-we-worst", "Seven days, and two causes", [
        ("22 and 24 November", "Thanksgiving, the largest family holiday in the USA. Many people leave the city for the whole weekend. Our column `holiday` only knows the Thursday."),
        ("29 and 30 October", "Hurricane Sandy. Buses and trains stood still."),
        ("22, 24 and 29 December", "The time around Christmas. Again, `holiday` only knows a single day."),
        ("How much do they weigh?", r"These 7 of 122 days make up $26\%$ of the whole error. Without them, we'd be wrong by $494$ on average, and not by $628$."),
        ("What would you do?", "For holidays: a new column, *days around a large holiday*. For the storm: nothing! No model learns that from two years. There, a human has to decide."),
        ("And may we put the column in now, and examine again?", "Put it in: yes, for next year. But we've *seen* the examination now. If we measure on the same days again, we're grading ourselves. For an honest number, we need new days.")],
        "The worst mistakes teach you more than the average. Look up the dates!"),
    C_RANGE,
    worked("u-we-range", "A range is a promise", [
        ("Where does the width come from?", "From our own mistakes: of the last 100 misses, 80% were smaller than this. No formula, and no assumption about a bell curve."),
        ("31 December 2012", "2,539, and with 80% between 1,564 and 3,514. In fact, there were 2,729."),
        ("Was the promise kept?", "Only 71% of the days were inside, and not 80%."),
        ("Why?", "The width was measured in summer, when the days are alike. Then came the storm and the holidays. The future was more varied than the past."),
        ("What do you tell Ravi?", "*\"On 7 of 10 days, it's within this range.\"* So the 71%, and not the 80%. What counts is what was measured.")],
        "For planning, the range is often more useful than the number in the middle. But check whether it's true."),
    callout("u-van", "key-idea", "The second question: yes or no", r"""
On days with more than 6,000 rentals, one van can't bring the bicycles back quickly enough. A second one has to be ordered in the evening, and costs 80 euros. If it's missing, 300 euros are lost.

Here, a number isn't enough. We need a **probability**, so that we can weigh up: that's logistic regression (B2.5), with the same columns, the same calendar, and the same memory.

Ordering is worth it if the expected loss without the van is larger than its price: $p \cdot 300 > 80$, so

$$p > \frac{80}{300} = 27\%.$$"""),
    C_BUSY,
    worked("u-we-van", "Why order with a probability of only 40%?", [
        ("Order it", "It costs 80 euros, whatever happens."),
        ("Don't order it", r"In 40 of 100 cases, we lose 300 euros. On average, $0.4 \cdot 300 = 120$ euros."),
        ("So", "80 is less than 120: order it, although the day will *probably* be quiet. The limit isn't 50%! It depends on the costs."),
        ("What does it bring in four months?", r"6,300 euros instead of 7,100 with *if yesterday was busy*. That's $800$ euros. Nice, but not a fortune."),
        ("Do the probabilities mean anything?", "Below 20%: really busy on 0 of 43 days. Above 80%: on 94%. Good at both ends. But in the middle, with 20 to 80%, only 27% were busy. There, the model is too optimistic."),
        ("In the report", "*The model is good at saying: clearly quiet, clearly busy. In between, it overestimates.* And 30 days are few, so this could still change.")],
        "First the probability, then the costs, and only then the decision. Never mix them up."),
    compare("u-table-tools", "Everything from B2 in one project", ["Chapter", "What we used it for"], [
        ["B2.1 Linear regression", "The forecast itself, reading the weights, and finding broken sensors"], ["B2.2 Gradient descent", "Not needed: with 17 columns, the normal equations take a millisecond. With millions of lines, it would be different"], ["B2.3 Polynomial features", "Two hinges for the temperature: the cheapest improvement"],
        ["B2.4 Ridge and lasso", "For columns that say the same thing"], ["B2.5 Logistic regression", "The second van: a probability, and then the costs"], ["B2.6 Softmax", "Would be needed for *one, two or three vans?*"]]),
    fill("u-fill", "Translate it for Ravi", [
        ("Like yesterday is wrong by 916 on average, and the model by 628. How many rentals closer is it?", "288"), ("Each rental that's planned wrongly costs about 0.25 euros. How many euros does the model save per day?", "72"), ("And in a year with 365 days, in euros?", "26280"), ("Running it costs 400 euros a month. How many euros is that in a year?", "4800"), ("How many euros are left over per year?", "21480")],
        "This number belongs at the top of the report. But write next to it that the 0.25 euros are an estimate. Everything depends on it!"),
    callout("u-report", "definition", "Stage 7: The report", r"""
One page. Ravi's boss has five minutes, and then she decides.

1. **The recommendation,** in one sentence, with a number that she understands.
2. **How it was examined,** and why she can believe it.
3. **A small table:** simple rule, model, typical day.
4. **When it's no good:** large holidays, storms, and we used measured weather instead of a forecast.
5. **What happens next:** who looks after it, and when does the alarm go off?

For example: *"Our forecast is wrong by 630 rentals a day, and 'like yesterday' by 920. We recommend it for ordinary days. Around large holidays and with storm warnings, Ravi decides, as before."*"""),
    pitfall("u-pitfall", "I've tried 50 different combinations on the last four months, and the best one is only wrong by 560! I'll write that in the report.", "Then these four months are no longer an examination. With 50 attempts, one always fits these particular 122 days well, by chance. That's why there are three parts: learn on the first, try out as much as you like on the second, and look at the third *once*. If you can't resist, and look a second time, write it down honestly: *examined twice*."),
    counter("u-counter", "Isn't a line too simple for the real world?",
            "For real data, you surely need something more powerful. Lines are only for learning.",
            "We tried it out: a random forest (B4.1) with the same columns, learned anew every week, is wrong by about 800 in the same four months. Our line is wrong by 628. How can that be? Trees can't continue a trend: they never forecast more than they've already seen. And 600 days are few. The line got the knowledge about hinges, level and memory *from us*. With a hundred times as many days, and dozens of columns, it can be the other way round. So measure it, and begin with the line."),
    deeper("u-deeper", "What's still in these data", r"""
**Adding or multiplying?** Our model says: one degree more brings 145 rentals, in 2011 as well as in 2012. But a rental that has grown by 64% probably also gains 64% more per degree. Then it's better to forecast the *logarithm* of the rentals, or to use the Poisson model from B2.1. Or you add the product *degrees × time* as a column (an interaction, B2.3). Try it out on the days from 365 to 608!

**Rentals aren't wishes.** If a station is empty, nobody can rent there. Then the table shows 4,000, although 4,500 people wanted a bicycle. So our model learns what was *possible*, and not what was *wanted*. This is called *censored data*, and it's in nearly every table with sales.

**The model changes its own world.** If Ravi plans with our number, and plans too few, fewer are rented, and the model feels confirmed. So now and then, one has to put out more than it says.

**Forecast weather.** A real test would need the weather *forecast* of each evening. Whoever builds such a system saves from the first day on what was known *at that time*, and not only what was true later. You can't get this back afterwards.

**Where it goes on.** In B7.3 and B7.4, you'll learn more about time series and forecasts: several days ahead, seasons, and better ranges. In B6.6, you'll do a project with houses. And in C3.8, a neural network has to beat a simple rule. It won't be easy for it."""),
    summary(["Begin with the decision: who does what differently, and what do they know at that moment?", "Look for impossible values, contradictions, and columns that already contain the answer.", "With time, never mix. Learn from the past, and examine on the future, in three parts.", "Measure the simplest rule first. Then add columns one by one, and keep what helps.",
             "A weight means: everything else equal. With columns that say the same thing, it means nothing.", "Old days may count less. The best memory lies in the middle.", "Judge the worst days, the range and the costs, and write down what the model can't do."],
            [r"c = e^{-\text{age} / \text{memory}}", r"X^\top C X\, w = X^\top C y", r"\text{act if } p > \frac{\text{cost of acting}}{\text{loss without it}}"]),
]

REINFORCE = ([
    trace_block("r-trace", "A forecast with one hinge, and its miss", TRACE, ["25 degrees.", "The level on 1 September 2012.", "So much per degree when it's cold.", "And above 20 degrees.", "5 degrees are above the hinge.", "20 cold degrees and 5 warm ones.", "Half a bicycle can't be rented.", "What was really counted.", "How far off was it?"], [(3, "slope_warm"), (6, "forecast"), (8, "miss")]),
    runnable("r-code-memory", "A second station opens: how quickly does a model forget? (runs here)", CODE_MEMORY),
    C_WORK,
    spot("Find the flaw", ["We learn from the first 609 days, and examine on the last 122.", "We compare with *like yesterday*.", "We choose the memory that gives the smallest error on the last 122 days.", "We report the average miss, and the miss on a typical day."], 2,
         "With this, the last 122 days have helped to choose the model. So they're no longer strange to it, and the grade becomes too good. Choose the memory on the days from 365 to 608, and then examine once."),
    matching("What's hidden behind it?", [("a humidity of 0%", "a broken sensor"), ("22 rentals on 29 October 2012", "a true value on a very unusual day"), ("casual + registered = cnt", "a leak: the answer itself"), ("weights of -39 and +119 for two nearly equal columns", "collinearity"), ("good on mixed days, bad on future ones", "an examination that was too easy")],
             "Five finds from one single, famous, *clean* table."),
    cards([("The first question in every project?", "Who decides what with it, and what do they know at that moment?"), ("What has to be beaten first?", "The best simple rule, here *like yesterday* or the mean of the last week."), ("Why not mix days at random?", "Then the model knows the day before and the day after. In real life, it doesn't."), ("What does a weight say?", "What changes if this column grows by 1, and all the others stay the same."),
           ("Weighted least squares?", "Each example counts with its own weight. New days can count more than old ones."), ("Mean much larger than the median of the misses?", "A few days on which everything goes wrong. Look them up."), ("From which probability on do you act?", "Cost of acting, divided by the loss without it."), ("Why three parts, and not two?", "Learn, try out, examine. Whoever tries out on the examination deceives himself.")]),
    explain("In 3–5 sentences, explain to Ravi why you don't simply trust the model that's only wrong by 582.", "The 582 come from an examination in which the days were mixed. To forecast a Tuesday, the model already knew the Wednesday after it. But in the evening, you don't know the next day. If we examine it the way you'll use it, always only with the days so far, it's wrong by 871. That's why I examined all the later versions like that, and the best one is wrong by 628.",
            ["In the mixed examination, the model knew days after the one it forecasts", "In the evening, nobody knows these days", "The honest examination goes forward in time", "So the honest number is larger, and it's the one that counts"]),
], practices([
    ("calculator", r"An ice cream seller uses the model $\hat y = 40 + 8 \cdot \text{degrees} - 12 \cdot \max(0, \text{degrees} - 30) - 60 \cdot \text{rain}$ for the portions per day. (a) What does it forecast for 25 degrees without rain, and for 34 degrees without rain? (b) What does one more degree bring at 20 degrees, and at 32? (c) One portion too many costs 0.50 euros, and one too few 1.50 euros. In which direction should he round, and why? (d) His model is wrong by 30 portions on average. *Like yesterday* is wrong by 33. What do you tell him?",
     r"""**(a)** 25 degrees: $40 + 200 = 240$. 34 degrees: $40 + 272 - 12 \cdot 4 = 264$.

**(b)** At 20 degrees: $+8$. At 32 degrees: $8 - 12 = -4$. It's so hot that people stay at home.

**(c)** Upwards! One too few costs three times as much. He should make so many that they're enough on about $\frac{1.5}{1.5 + 0.5} = 75\%$ of the days. To find this number, he looks at his old misses: how far above the forecast would he have had to go, so that it's enough on 75 of 100 days?

**(d)** *"The model is better by 3 portions a day. That's about 3 euros, if everything goes well. First we'd have to check whether this isn't chance: on how many days was it measured?"* With 30 days, 3 portions are probably within the noise. I'd tell him to go on with his rule, and to write down the weather every day. In half a year, we'll look again."""),
    ("search", "On the internet, you find a project with the same bicycle data. It says: *\"My linear regression reaches an R² of 0.97! Columns: season, year, month, weekday, weather, temperature, feels like, humidity, wind, registered. Train/test split: random 80/20.\"* Write a friendly, short comment in which you explain what's wrong, and what the author should do. Find at least three points.",
     r"""*Hello! Thank you for showing your project. I worked with the same data, and noticed three things that surprised me as well:*

*1. `registered` is a part of the answer: `casual + registered = cnt`. In the evening before, nobody knows it yet. I think that most of your 0.97 comes from this column.*

*2. With a random split, the model knows the days before and after each test day. I tried both: with mixed days, my model was wrong by 582, and with past → future by 871.*

*3. Without a simple rule next to it, one can't say how good 0.97 is. "Like yesterday" is a strong opponent here: it was wrong by only 916.*

*And a small thing: `temp` and `atemp` have a correlation of 0.99. If you want to read the weights, leave one of them out. By the way, atemp has a broken value on 17 August 2012.*

*If you examine it again with time, I'd be curious about your result!*

**What matters here:** not only *wrong*, but for each point a number, or a way to check it. And no mockery. Each of us has made these mistakes."""),
    ("help", "**An open problem. There's no recipe this time.** Look for a number in your own surroundings that's different every day, and that somebody would like to know the evening before: meals in the canteen, passengers on the last bus, customers in your uncle's shop, or how long you'll need to get to college. Plan the project on one page: the question, the columns, the simple rule, the examination, and when you'd give up. You don't need to write any code.",
     r"""**An example: how long will I need to get to college tomorrow?**

**The question.** Who decides what? *I* decide in the evening for when I set the alarm. Being late costs me much more than waiting for ten minutes. So I don't need the average, but a time that's enough on 9 of 10 days.

**What do I know in the evening?** Weekday, holidays, whether there are examinations, the weather forecast, and how long I needed on the last days. What I *don't* know: whether the bus will be full.

**The simple rule.** *Always 45 minutes.* My mother's rule is even better: *"45, and an hour when it rains."*

**The data.** I don't have any. So from tomorrow on, I write down three numbers every day: when I left, when I arrived, and the rain. After two months, I'll have about 40 days. That's enough for three or four columns, and not for twenty.

**Leaks.** *The number of people on the bus* would be a wonderful column. But I only know it when I'm sitting in the bus.

**The examination.** Learn from the first 25 days, and then walk forward day by day. I count: on how many days would I have been late, and how many minutes would I have waited for nothing?

**When do I give up?** If after two months I'm not late less often than with my mother's rule, with the same waiting time. Then I've learned something, too: she's been collecting data for 20 years.

---

Check your own plan:
- Is there a person who *does* something differently because of the number?
- Could you fill in each column the evening before?
- Is there a simple rule by somebody who knows the matter?
- Are there enough days for your columns? (A rule of thumb: at least 10 to 20 days per column.)
- Which mistake is more expensive: too much, or too little?

If you've answered all five, start tomorrow. The first step is a pencil."""),
]))
assert 40 + 8 * 34 - 48 == 264 and 288 * 0.25 * 365 == 26280

PRACTICE = (maths([
    (r"A model says $\hat y = 568 + 145 \cdot \text{degrees} - 99 \cdot \max(0, \text{degrees} - 20)$. What does it forecast for 22 degrees?", "3560", 0.001, r"$568 + 3190 - 198$"),
    (r"By how much does this forecast rise for one more degree above 20 degrees?", "46", 0.001, r"$145 - 99$"),
    (r"Forecasts: 400, 500, 600. Really: 450, 480, 690. How large is the average miss? (2 decimals)", "53.33", 0.005, r"$\frac{50 + 20 + 90}{3}$"),
    (r"The misses of five days are 100, 120, 90, 110, 1,080. How much larger is the mean than the median?", "190", 0.001, r"Mean $300$, median $110$. One single day makes the difference."),
    (r"Memory: 50 days. What weight $e^{-\text{age}/50}$ does a day have that was 100 days ago? (2 decimals)", "0.14", 0.005, r"$e^{-2}$"),
    (r"Three days with the values 10, 20, 40 and the weights 1, 1, 2. How large is the weighted mean?", "27.5", 0.001, r"$\frac{10 + 20 + 80}{4}$"),
    (r"A second van costs 60 euros. Without it, 240 euros are lost on a busy day. From which probability on do you order it, in per cent?", "25", 0.001, r"$\frac{60}{240}$"),
    (r"The simple rule is wrong by 800, and the model by 600. How many per cent of the error are gone?", "25", 0.001, r"$1 - \frac{600}{800}$"),
    (r"On average, the model is better by 40, with a standard error of 30. What's the lower end of the 95% range ($\pm 2$ standard errors)?", "-20", 0.001, r"$40 - 60$. So it could also be chance."),
]), coding([
    ("This one runs here in the browser. Write `hinges(x, knots)`: `x` is a list of numbers. Return a list with one line per number: first the number itself, and then for each knot $k$ the value $\\max(0, x - k)$.",
     "def hinges(x, knots):\n    # TODO\n    pass\n\nprint(hinges([10, 25], [20]))",
     "def hinges(x, knots):\n    return [[v] + [max(0, v - k) for k in knots] for v in x]\n\nprint(hinges([10, 25], [20]))",
     "assert hinges([1], [0]) is not None, 'nothing is returned yet'\nassert hinges([10, 25], [20]) == [[10, 0], [25, 5]], 'below the knot, the value is 0, and never negative'\nassert hinges([30], [20, 27]) == [[30, 10, 3]], 'one column for each knot'\nassert hinges([5], []) == [[5]]",
     ["Two loops: one over the numbers, and inside it one over the knots."]),
    ("Write `walk_forward(y, rule, start)`: for each day from `start` to the end, `rule(past)` gets the list of all the earlier values, and returns a forecast. Return the average miss (mean of the absolute differences).",
     "def walk_forward(y, rule, start):\n    # TODO\n    pass\n\nprint(walk_forward([10, 12, 11, 15], lambda past: past[-1], 1))",
     "def walk_forward(y, rule, start):\n    miss = [abs(rule(y[:day]) - y[day]) for day in range(start, len(y))]\n    return sum(miss) / len(miss)\n\nprint(walk_forward([10, 12, 11, 15], lambda past: past[-1], 1))",
     "assert walk_forward([1, 2], lambda p: p[-1], 1) is not None, 'nothing is returned yet'\nassert abs(walk_forward([10, 12, 11, 15], lambda p: p[-1], 1) - 7 / 3) < 1e-9\nseen = []\nwalk_forward([5, 6, 7, 8], lambda p: seen.append(list(p)) or 0, 2)\nassert seen == [[5, 6], [5, 6, 7]], 'the rule may only see the days BEFORE the one that it forecasts'\nassert walk_forward([4, 4, 4], lambda p: sum(p) / len(p), 1) == 0",
     ["`y[:day]` contains everything before `day`, without the day itself."]),
    ("Write `weighted_line(x, y, c)` with NumPy arrays: return `(slope, intercept)` of the line that makes $\\sum_i c_i (y_i - \\text{intercept} - \\text{slope} \\cdot x_i)^2$ as small as possible.",
     "import numpy as np\n\ndef weighted_line(x, y, c):\n    # TODO\n    pass\n\nprint(weighted_line(np.array([0., 1, 2]), np.array([0., 1, 4]), np.array([1., 1, 1])))",
     "import numpy as np\n\ndef weighted_line(x, y, c):\n    mx, my = (c * x).sum() / c.sum(), (c * y).sum() / c.sum()\n    slope = (c * (x - mx) * (y - my)).sum() / (c * (x - mx) ** 2).sum()\n    return round(float(slope), 9), round(float(my - slope * mx), 9)\n\nprint(weighted_line(np.array([0., 1, 2]), np.array([0., 1, 4]), np.array([1., 1, 1])))",
     "a = np.array\nout = weighted_line(a([0., 1, 2]), a([0., 1, 4]), np.ones(3))\nassert out is not None, 'nothing is returned yet'\nassert np.allclose(out, (2, -1 / 3)), 'with equal weights, it has to be the ordinary line'\nassert np.allclose(weighted_line(a([0., 1, 2]), a([0., 1, 4]), a([0., 1, 1])), (3, -2)), 'a point with the weight 0 is as good as not there. Are the two means weighted as well?'\nx = np.arange(20.)\nassert np.allclose(weighted_line(x, 3 * x - 5, np.exp(x / 7)), (3, -5)), 'if all the points lie on a line, the weights change nothing'",
     ["First the two **weighted** means.", "Then the slope as in B2.1, but with `c` in both sums."]),
    output_question("**In the notebook: Practice 1, *The data detective*.** Write `broken` and `adds_up` there, two tools that you can use for any table (the button *Open in Colab* is in the Understand stage, the problem is under *Part 2*). When the tests pass, they examine the bicycle data. Paste this output here.", P1, "Practice 1",
                    ["`np.polyfit(a, b, 1)` gives the slope and the intercept.", "For `adds_up`: two loops over the names of the columns, and `np.allclose` for the comparison."]),
    output_question("**In the notebook: Practice 2, *The forecast that was too good*.** Repair the preparation. When the tests pass, you see both numbers next to each other. Paste this output here.", P2, "Practice 2",
                    ["Ask about each line: would this have been possible in the evening before?", "Does the mean of the last seven days contain the day itself? `shift(1)` helps."]),
]), concepts([
    ("The model with only temperature and time was worse than *like yesterday*. What was it missing above all?", ["More training steps", "The level of the last days", "A larger computer", "The column `registered`"], 1, "Yesterday and the last week show where the rental stands at the moment. The temperature doesn't know this."),
    ("Why did the two temperature columns get completely different weights on the odd and on the even days?", ["Because there are more Sundays among the odd days", "Because least squares has a bug", "Because they say almost the same thing, so the data can't tell who does the work", "Because of the hurricane"], 2, "The sum of both is well known, but the division isn't. Ridge, or leaving one out, makes it calm."),
    ("The holiday column was 1 on Thanksgiving, and the model was still wrong by 4,000. What's the best next step?", ["Delete this day from the data", "Add a column for the days around large holidays, and examine it on new days", "Increase the weight of the holiday column by hand until it fits", "Use a longer memory"], 1, "The mistake shows what the model doesn't know. But the old examination has been used up by looking at it."),
]))
assert near(160 / 3, 53.33, 0.005) and near(np.exp(-2), 0.14, 0.005) and 568 + 145 * 22 - 99 * 2 == 3560

QUIZ = quiz([
    ("multi-select", "Practical", "It's evening, and you forecast the rentals of tomorrow. Which columns may the model use? Select all.", [0, 3], "The number of members who rent tomorrow is only counted tomorrow, and the mean from yesterday to tomorrow contains the answer.", {"options": ["The weekday of tomorrow", "The number of members who rent tomorrow", "The mean of yesterday, today and tomorrow", "The mean of the last seven days"]}),
    ("numerical", "Numerical", r"$\hat y = 1000 + 120 \cdot \text{degrees} - 200 \cdot \max(0, \text{degrees} - 25)$. What does the model forecast for 30 degrees?", "3600", r"$1000 + 3600 - 1000$.", {"tolerance": 0.001}),
    ("true-false", "Theory", "If two columns have a correlation of 0.99, the model's forecasts are necessarily bad.", 1, "False: the forecasts can be good. Only the single weights mean nothing, because the two can share the work in many ways.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", "A van costs 90 euros. Without it, 450 euros are lost on a busy day. From which probability on is it worth ordering, in per cent?", "20", r"$\frac{90}{450}$.", {"tolerance": 0.001}),
    ("mcq", "Practical", "With days mixed at random, your model is wrong by 580, and with past → future by 870. Which number do you write in the report?", 2, "It will be used on future days, so only this examination is like real life.", {"options": ["580, because it's based on the same model", "The mean of both", "870, because it will be used in the same way", "None, because the model is broken"]}),
    ("numerical", "Numerical", "Really: 300, 500, 400 on three days. What's the average miss of *like yesterday* for the second and third day?", "150", r"$\frac{200 + 100}{2}$.", {"tolerance": 0.001}),
    ("debugging", "Coding", "The column `week` should contain the mean of the last seven days, for a forecast in the evening before. Where's the mistake?", 1, "`rolling(7)` contains the day itself, so a seventh of the answer is in the column. First move everything down by one day with `shift(1)`.", {"code": "t['week'] = t.cnt.rolling(7).mean()\nX = t[['temp', 'week']].iloc[7:]\ny = t.cnt.iloc[7:]\nmodel.fit(X[:500], y[:500])", "options": ["It should be `rolling(8)`", "The mean contains the day that's to be forecast", "`fit` needs the whole table", "The mean has to be replaced by the sum"]}),
    ("interpretation", "Practical", "In the examination, the mean of the misses is 628, and the median is 401. What do you conclude?", 0, "A few very large misses pull the mean up. They're often days with something in common.", {"options": ["On most days it's better than the mean says, and on a few it's very wrong. Look at those", "The model is wrong by 401 on every day", "There's a mistake in the calculation, because both have to be equal", "The model is always too high"]}),
    ("ordering", "Practical", "Bring the stages of a project into the right order.", [2, 0, 3, 1], "The examination comes at the very end, and only once.", {"items": ["Look for broken values, and for columns that nobody knows beforehand", "Examine once on the last days", "Find out who decides what with it", "Measure a simple rule, and then improve the model on the days for trying things out"]}),
    ("interview", "Practical", "An interviewer asks: *\"You've forecast bicycle rentals with a linear model. Why didn't you use something more modern?\"* Prepare your answer, then tick the points you covered.",
     ["Began with a simple rule, and measured everything against it", "The model knows the trend, the bend in the temperature, and the level of the last days", "A random forest with the same columns was worse, because it can't continue a trend, and there are only 600 days", "The weights can be read and explained to the customer", "Under which conditions I'd change my mind: more data, more columns, interactions"], "Don't defend the line. Show that you've *compared*. The best sentence is: *\"I tried it, and here are the numbers.\"*", {}),
])

APPLY, SOLUTION = output_apply(r"""
**Your project.** You write everything in the notebook, with the real data of the bicycle rental. The tests are waiting there, too, and tell you what's still wrong.

When a milestone is right, your code is used for something real, and prints an **output**. Copy the three outputs, paste them into the editor here, and run the tests. (Spaces and line breaks don't matter.)

[Open the notebook in Colab](https://colab.research.google.com/github/yellowgram1543/VEXT/blob/master/notebooks/b2-7-bicycle-project.ipynb) (the milestones are under *Part 3: Apply*).

1. `weather_columns` and `history`: from the raw table to 17 columns, with the broken sensor repaired.
2. `memory_weights` and `Forecaster`: your own regression, with a memory and with ridge, and without scikit-learn. (In its output, the model *with* a memory is a little further off than the one without. Don't be alarmed: it's one single day, and one day proves nothing.)
3. `examine` and `my_forecast`: **your own solution** may be wrong by no more than 700 rentals in the last 122 days. *Like yesterday* is wrong by 916.

And then the most important part, which no test can check: write your **one-page report** for Ravi's boss, and put the project on GitHub. In the reflection, write down your recommendation in one sentence.""", [A1, A2, A3], [
    ("From the table to columns", "Hinges, weekdays, and a broken sensor. Output: what does one degree bring?"), ("Your own regression", "Weighted normal equations with ridge. Output: two forecasts for one day."), ("Your solution", "Walk forward through 122 days. Output: how much of the error is gone?")], allow={3: {0: (23, 60)}})
open(os.path.join(HERE, "solutions", SLUG + ".apply.py"), "w", encoding="utf-8").write("# The outputs that the notebook prints. The solutions of the milestones are in ../b2_7_project.py\n" + SOLUTION)

write_chapter(MODULE, "lm-bicycle-project", SLUG, "Project: How Many Bicycles Tomorrow?", [
    ("trend", "The level of a series rises or falls for a long time."),
    ("season", "A pattern that returns regularly, for example every year or every week."),
    ("walk-forward validation", "Learn from everything up to today, forecast the next day, and then move on by one day."),
    ("weighted least squares", "Least squares in which each example counts with its own weight."),
    ("collinearity", "Two or more columns say almost the same thing, so their single weights can't be determined well."),
    ("baseline", "The simplest useful solution. Every model has to beat it."),
    ("mean absolute error", "The average miss: the mean of the absolute differences between forecast and truth."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, APPLY)
