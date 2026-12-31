"""
Generates B7.2 "Feature Selection: Which Columns Deserve a Place?" (in our own words).

Run from the repo root (needs scikit-learn for the experiments):
    python3 scripts/content/applied-ml/b7_2_selection.py
Check with scripts/content/verify_chapter.py.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from chapter_kit import *  # noqa: E402,F403

import numpy as np

MODULE, SLUG = "applied-ml", "02-feature-selection"

# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------


def H(*p):
    return -sum(q * math.log2(q) for q in p if q > 0)


def mi(a, b):
    a, b = np.array(a), np.array(b)
    return sum(p * math.log2(p / np.mean(a == u) / np.mean(b == v)) for u in set(a.tolist()) for v in set(b.tolist()) if (p := np.mean((a == u) & (b == v))) > 0)


TEMP, BUSY = [-1, -1, 0, 0, 0, 0, 1, 1], [1, 1, 0, 0, 0, 0, 1, 1]
assert np.corrcoef(TEMP, BUSY)[0, 1] == 0 and mi(TEMP, BUSY) == 1
RAIN = [1, 1, 1, 1, 0, 0, 0, 0]
assert near(mi(RAIN, [1, 1, 1, 0, 1, 0, 0, 0]), 0.19) and near(H(0.75, 0.25), 0.811)
_m, _f = [0, 0, 1, 1], [0, 1, 0, 1]
assert mi(_m, [0, 1, 1, 0]) == 0 and mi(_f, [0, 1, 1, 0]) == 0 and mi([2 * p + q for p, q in zip(_m, _f)], [0, 1, 1, 0]) == 1
assert 2 ** 20 == 1048576 and sum(range(1, 21)) == 210
assert near(math.sqrt(2 * math.log(2000) / 60), 0.50) and near(math.sqrt(2 * math.log(40) / 20), 0.61)

# ---------------------------------------------------------------------------
# Real experiments
# ---------------------------------------------------------------------------
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_regression
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LassoCV, LinearRegression, LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

_wrong, _right, _largest = [], [], []
for s in range(20):
    r = np.random.default_rng(s)
    N, t = r.normal(size=(60, 2000)), np.arange(60) % 2
    c = np.abs(np.corrcoef(N.T, t)[-1, :-1])
    _largest.append(c.max())
    _wrong.append(cross_val_score(LogisticRegression(), N[:, np.argsort(-c)[:20]], t, cv=5).mean())
    _right.append(cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression()), N, t, cv=5).mean())
LEAK = [round(100 * np.mean(v)) for v in (_wrong, _right)]
print("leak", LEAK, "largest correlation with noise", np.mean(_largest))
assert LEAK == [93, 51] and near(np.mean(_largest), 0.45, 0.02)


def world(n, seed):
    """0 strong, 1 its twin, 2 curved, 3 and 4 only together, 5 weak, 6 to 19 noise."""
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 20))
    X[:, 1] = X[:, 0] + 0.2 * r.normal(size=n)
    return X, 2 * X[:, 0] + 1.5 * (X[:, 2] ** 2 - 1) + 3 * np.sign(X[:, 3] * X[:, 4]) + X[:, 5] + r.normal(size=n)


def judge(scores):
    """Is each kind of feature clearly above the noise columns?"""
    limit = max(scores[6:])
    return ["✓" if scores[j] > 1.5 * limit else "–" for j in (0, 1, 2)] + ["✓" if min(scores[3], scores[4]) > 1.5 * limit else "–"] + ["✓" if scores[5] > 1.5 * limit else "–"]


_S = {k: [] for k in ("corr", "mi", "lasso", "perm")}
for s in range(10):
    (X, y), (Z, t) = world(1500, s), world(1500, 100 + s)
    _S["corr"].append(np.abs(np.corrcoef(X.T, y)[-1, :-1]))
    _S["mi"].append(mutual_info_regression(X, y, random_state=0))
    _S["lasso"].append(np.abs(LassoCV().fit(X, y).coef_))
    f = RandomForestRegressor(150, random_state=0, min_samples_leaf=3).fit(X, y)
    _S["perm"].append(permutation_importance(f, Z, t, random_state=0, n_repeats=3).importances_mean)
_S = {k: np.mean(v, 0) for k, v in _S.items()}
for k, v in _S.items():
    print(k, v[:6].round(3), "noise up to", v[6:].max().round(3))
FOUND = [[n] + judge(_S[k]) for n, k in (("Correlation", "corr"), ("Mutual information", "mi"), ("Lasso", "lasso"), ("Permutation, with a forest", "perm"))]
print(*FOUND, sep="\n")

_o = []
for s in range(10):
    r = np.random.default_rng(s)
    X = np.c_[world(120, s)[0][:, [0, 5]], r.normal(size=(120, 60))]
    y = 2 * X[:, 0] + X[:, 1] + r.normal(size=120)
    T = np.r_["1", r.normal(size=(4000, 62))]
    u = 2 * T[:, 0] + T[:, 1] + r.normal(size=4000)
    _o.append([np.mean((LinearRegression().fit(X[:, :k], y).predict(T[:, :k]) - u) ** 2) for k in (1, 2, 10, 30, 62)])
CURVE = [round(float(v), 2) for v in np.mean(_o, 0)]
print("error with 1, 2, 10, 30, 62 columns", CURVE)

assert all(abs(121 / 120 * 118 / (118 - k) * (1 if k > 1 else 2) - v) < 0.06 for k, v in zip((1, 2, 10, 30, 62), CURVE)), "the exact formula"

_r = np.random.default_rng(5)
_X = _r.normal(size=(80, 12))
_y = 1.5 * _X[:, 0] + 0.8 * _X[:, 1] + 0.45 * _X[:, 2] + 1.5 * _r.normal(size=80)
_n = np.zeros(12, int)
for _ in range(100):
    i = _r.permutation(80)[:40]
    _n[np.argsort(-np.abs(np.corrcoef(_X[i].T, _y[i])[-1, :-1]))[:3]] += 1
print("stability", _n)
assert _n[0] >= 95 and _n.sum() == 300
STABLE = _n.tolist()

_r = np.random.default_rng(2)
TEAM = [(round(float(a), 1), round(float(b), 1)) for a, b in _r.uniform(-3.6, 3.6, size=(60, 2)) if min(abs(a), abs(b)) > 0.4][:36]

TRACE = """errors = {'temp': 60, 'temp in F': 60, 'market': 90}
first = min(errors, key=errors.get)
second = {'temp in F': 60, 'market': 35}
gain_twin = 60 - second['temp in F']
gain_market = 60 - second['market']"""

CODE_LEAK = """import numpy as np
rng = np.random.default_rng(0)
X = rng.normal(size=(60, 2000))                       # 2,000 columns of PURE NOISE
y = np.arange(60) % 2                                 # and labels that have nothing to do with them

def best(X, y, k=20):                                 # the k columns with the largest correlation
    c = (X - X.mean(0)).T @ (y - y.mean()) / (X.std(0) * y.std() * len(y))
    return np.argsort(-np.abs(c))[:k]

def accuracy(train, test, cols):                      # nearest class centre
    a, b = X[train][:, cols], X[test][:, cols]
    m0, m1 = a[y[train] == 0].mean(0), a[y[train] == 1].mean(0)
    guess = ((b - m1) ** 2).sum(1) < ((b - m0) ** 2).sum(1)
    return (guess == y[test]).mean()

fold = (np.arange(60) // 2) % 5
everything = best(X, y)                               # chosen with ALL the data: the mistake
wrong, right = [], []
for f in range(5):
    train, test = fold != f, fold == f
    wrong.append(accuracy(train, test, everything))
    right.append(accuracy(train, test, best(X[train], y[train])))    # chosen again in every fold
print(f'columns chosen before the cross-validation: {np.mean(wrong):.0%}')
print(f'columns chosen inside the cross-validation: {np.mean(right):.0%}')"""

CODE_MI = """import numpy as np
rng = np.random.default_rng(0)
n = 4000
a, b, c, d = rng.normal(size=(4, n))
y = a + (b ** 2 - 1) + 2 * np.sign(c) * np.sign(d) + 0.5 * rng.normal(size=n)

def cut(x, k=8):                                      # k groups with the same number of values
    return np.searchsorted(np.quantile(x, np.arange(1, k) / k), x)

def mutual_information(u, v):
    total = 0
    for i in np.unique(u):
        for j in np.unique(v):
            p = np.mean((u == i) & (v == j))
            if p > 0:
                total += p * np.log2(p / np.mean(u == i) / np.mean(v == j))
    return total

print('feature                    correlation   mutual information')
for name, x in (('a: straight line', a), ('b: a curve (b squared)', b), ('c: only together with d', c), ('pure noise', rng.normal(size=n))):
    print(f'{name:<26} {np.corrcoef(x, y)[0, 1]:>10.2f} {mutual_information(cut(x), cut(y)):>16.3f}')
both = 2 * (c > 0) + (d > 0)                      # c and d as ONE feature with four values
print(f"{'c and d as a team':<26} {'':>10} {mutual_information(both, cut(y)):>16.3f}")"""

CODE_LIB = """import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFECV, SelectFromModel
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(3)
names = np.array(['temp', 'market', 'holiday'] + [f'noise{i}' for i in range(27)])
X = rng.normal(size=(150, 30))
y = 3 * X[:, 0] + 2 * X[:, 1] + X[:, 2] + 2 * rng.normal(size=150)

rfe = RFECV(LinearRegression(), cv=5).fit(X, y)                    # wrapper: throw out the weakest, again and again
lasso = SelectFromModel(LassoCV(cv=5)).fit(X, y)                   # embedded: the model does it itself
print('RFECV keeps', rfe.n_features_, 'columns, lasso keeps', lasso.get_support().sum())
print('both keep:', ', '.join(names[rfe.support_ & lasso.get_support()]))

forest = RandomForestRegressor(100, random_state=0).fit(X[:100], y[:100])
importance = permutation_importance(forest, X[100:], y[100:], n_repeats=10, random_state=0).importances_mean
print('permutation:', ', '.join(f'{names[j]} {importance[j]:.2f}' for j in np.argsort(-importance)[:4]))

for label, model in (('all 30 columns', LinearRegression()), ('selection in the pipeline', make_pipeline(StandardScaler(), SelectFromModel(LassoCV(cv=5)), LinearRegression()))):
    print(f"{label:<26} R2 in cross-validation: {cross_val_score(model, X, y, cv=5).mean():.2f}")"""

UNDERSTAND = [
    story("The Forty Columns", r"""The helper has become ambitious. He wants to predict how many cups Meena will sell tomorrow, and so he's been writing down *everything* for twenty days. Forty columns: temperature, rain, market day, the price of milk. But also the colour of his socks, the number of crows on the roof, and what his aunt had for lunch.

"I've found the secret!" he calls. "The crows! The correlation is 0.61! On days with many crows, we sell more."

Meena looks up at the roof, a little impressed.

"How many columns did you try?" asks the niece.

"All forty."

"Then you'd have found something in any case." She takes twenty coins out of the till, and throws them. "If forty people throw coins, one of them will throw a whole row of heads. Does he have a gift?"

The helper looks at his crows. "So what do I do?"

"Throw out what doesn't deserve its place," says the niece. "But choose *cleverly*. And above all, never check the choice with the same days with which you made it." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
More columns sound like more knowledge. In reality, each useless column is one more chance to be fooled. Five parts:

1. **Why fewer can be better**, and why you can't simply try out everything.
2. **Filters:** look at each column on its own. Fast, but short-sighted.
3. **Wrappers:** try out combinations with the model.
4. **Embedded:** let the model decide, and ask it afterwards.
5. **The great trap:** how 2,000 columns of pure noise seem to be 93% right.

You need the correlation (A5.6), entropy (A5.11), lasso (B2.4), and cross-validation (B1.7). A good place for a break is after part 3."""),
    callout("u-why", "definition", "Part 1: Why leave something out?", r"""
**[[Feature selection]]** means: keep some columns, and throw out the rest. There are four good reasons:

- **Accuracy.** Each additional column gives the model another knob, and with few data, it turns useless knobs, too (variance, B1.3).
- **Cost.** Each column has to be collected, checked and delivered, every day, for years. Perhaps one of them costs money for each request.
- **Understanding.** You can explain a model with 8 columns to your boss. With 300, you can't.
- **Robustness.** Each column can break: a sensor fails, a form changes. Fewer columns, fewer calls at night.

And one reason *against* it: modern models with regularization (B2.4) and forests (B4.1) can live with a few dozen useless columns quite well. So don't expect a miracle for the accuracy. Often, the other three reasons are the more important ones.

It isn't the same as PCA (B5.3)! PCA *mixes* all the columns into new ones, so you still have to collect all of them. Selection really throws some out."""),
    compare("u-table-curve", "Linear regression with 120 examples: 2 useful columns, and then more and more useless ones", ["Columns", "1", "2", "10", "30", "62"], [["Error on new data"] + [f"{v:.2f}" for v in CURVE]]),
    worked("u-we-curve", "What the row tells you", [
        ("One column", rf"One of the two useful columns is missing. The error is ${CURVE[0]:.2f}$."),
        ("Both of them", rf"${CURVE[1]:.2f}$. The noise in the data itself is $1$. It can't get much better."),
        ("8 useless ones more", rf"${CURVE[2]:.2f}$. Hardly any damage."),
        ("60 useless ones", rf"${CURVE[4]:.2f}$. More than twice the error, although *all* the useful information is still in there!"),
        ("Why?", r"With 62 columns and 120 examples, each weight can only rely on about two examples. By chance, each useless column gets a small weight, and all of these together shake the prediction.")],
        "Useless columns aren't neutral. Each one costs a little, and the fewer examples you have, the more it costs."),
    viz("u-viz-curve", "What does a useless column cost?", "function-plot", {
        "x": {"min": 2, "max": 100, "label": "number of columns (2 of them useful)"}, "y": {"min": 0, "max": 5, "label": "error on new data"},
        "params": [{"name": "n", "min": 110, "max": 2000, "step": 10, "value": 120, "label": "examples"}],
        "functions": [{"expr": "(1+1/n)*(n-2)/(n-2-x)", "label": "average error", "color": PURPLE}, {"expr": "1+0*x", "label": "noise in the data", "color": GREY, "dashed": True}],
        "points": [{"x": "62", "y": "(1+1/n)*(n-2)/(n-2-62)", "label": "62 columns", "color": ORANGE}],
        "instructions": "This is the exact formula for the experiment in the table. Raise the number of examples from 120 to 1,000: now the 60 useless columns only cost 7%. So the question is never \"how many columns?\", but \"how many columns for how many examples?\""}),
    callout("u-twosthe", "warning", "Why not simply try out all the combinations?", r"""
With 20 columns, there are $2^{20} \approx$ one million combinations: each column is either in or out. If each test takes a second, that's 12 days. With 40 columns, it's 35,000 years.

And there's a second reason, which is even more important. If you test a million combinations and take the best one, then it's the *luckiest* one. It has adapted to the coincidences in your data, just like the crows.

So we need methods that look for good combinations without trying out everything. There are three families, and you should know one of each."""),

    callout("u-filter", "definition", "Part 2: Filters", r"""
A **[[filter method]]** gives each column a mark, *without* any model. Then you keep the best ones. That's fast, even with 100,000 columns. Three filters, in the order in which you use them:

**1. Does it change at all?** A column that has the same value in 99.9% of the rows can't explain anything. (*Variance threshold*. Be careful with rare but important events!)

**2. Is it a copy?** If two columns have a correlation above, say, 0.95, keep only one of them: temperature in °C and °F, or price with and without tax.

**3. Does it have anything to do with the target?** Calculate the correlation with $y$. But it only sees *straight* relationships. A better question is: how much does the column tell me about $y$, in whatever form?"""),
    callout("u-mi", "definition", "Mutual information: how many questions does it save?", r"""
You know the entropy $H(Y)$ (A5.11): how uncertain am I about $Y$, measured in yes/no questions (bits)? Now somebody tells you the value of $X$. How uncertain are you *then*, on average? The difference is the **[[mutual information]]**:

$$I(X; Y) = H(Y) - H(Y \mid X) = \sum_{x, y} p(x, y)\, \log_2 \frac{p(x, y)}{p(x)\,p(y)}.$$

- $0$: $X$ tells you nothing about $Y$. They're independent.
- $H(Y)$: $X$ tells you everything.

It doesn't matter whether the relationship is a line, a curve or a jump. If you've met decision trees (B3.5): the *information gain* of a split is exactly this number.

For columns with real numbers, you first cut them into groups, for example eight of equal size. (scikit-learn uses a cleverer method based on neighbours.)"""),
    worked("u-we-mi", "A relationship that the correlation doesn't see", [
        ("Eight days", r"Temperature: 2 cold days, 4 mild ones, 2 hot ones, as $-1, 0, 1$. The stall is busy on cold days (hot chai!) *and* on hot days (cold chai!), but not on mild ones."),
        ("The correlation", r"On the left, it goes down, and on the right, up. In total: $0$. A filter with the correlation would throw out the temperature!"),
        ("The entropy", r"4 days were busy, and 4 weren't: $H(Y) = 1$ bit. One yes/no question."),
        ("If I know the temperature", r"Cold: surely busy. Mild: surely not. Hot: surely busy. No uncertainty at all: $H(Y \mid X) = 0$."),
        ("The mutual information", r"$1 - 0 = 1$ bit. The temperature tells you *everything*.")],
        "Correlation 0 doesn't mean \"no relationship\", but only \"no straight one\". So look at a scatter plot before you throw a column out."),
    worked("u-we-mi2", "A column that helps a little", [
        ("Rain", r"On 4 days, it rained: 3 of them were busy. On 4 dry days, only 1 was busy."),
        ("Without knowing the weather", r"4 of 8: $H(Y) = 1$ bit."),
        ("If it's raining", r"The shares are $\frac34$ and $\frac14$: $H = -\frac34\log_2\frac34 - \frac14\log_2\frac14 \approx 0.81$ bits."),
        ("If it's dry", r"$\frac14$ and $\frac34$: also $0.81$."),
        ("The mutual information", r"$1 - 0.81 = 0.19$ bits. It helps, but only a little.")],
        "\"3 of 4\" sounds like a strong relationship. In bits, it's only a fifth of a question. Most columns in real life are like this one."),
    viz("u-viz-mi", "From useless to perfect", "function-plot", {
        "x": {"min": 0.5, "max": 1, "label": "on rainy days: share of busy days (dry days: the opposite)"}, "y": {"min": 0, "max": 1.05, "label": "bits"},
        "params": [{"name": "p", "min": 0.51, "max": 0.99, "step": 0.01, "value": 0.75, "label": "share"}],
        "functions": [{"expr": "1+x*log2(x)+(1-x)*log2(1-x+0.000001)", "label": "mutual information", "color": PURPLE}, {"expr": "2*x-1", "label": "correlation", "color": GREY, "dashed": True}],
        "points": [{"x": "p", "y": "1+p*log2(p)+(1-p)*log2(1-p)", "label": "rain", "color": ORANGE}],
        "instructions": "At 0.5, the rain tells you nothing. At 0.75, you're at our example: a correlation of 0.5, but only 0.19 bits. Go to 0.9: half a bit. The curve is flat on the left, so weak relationships are worth less than they seem."}),
    predict("u-prediction-team", "Imagine this: the stall is busy if there's *either* a market *or* a football match, but not both or neither. You calculate the mutual information of each column on its own. What do you get?", ["Both columns get 0 bits", "Both columns get half a bit", "Both columns get 1 bit", "One gets 1 bit, and the other one 0"], 0,
        "If you only know that there's a market, it's still 50:50. The same holds for the match. *Together*, they tell you everything: 1 bit. That's the blind spot of all filters that look at one column at a time: they throw out both members of a team."),

    viz("u-viz-team", "A team, seen from above", "geometry", {
        "gridSize": 4, "xAxisLabel": "first column", "yAxisLabel": "second column",
        "points": [{"x": a, "y": b, "color": PURPLE if a * b > 0 else ORANGE, "radius": 5} for a, b in TEAM]}),
    callout("u-team", "note", "Look at the picture with only one eye", r"""
Purple means *busy*, and orange means *quiet*. With both columns, you see the rule at once: same signs, busy.

Now look only from below, so that you only know the *first* column. On the left, purple and orange are mixed. On the right, too. You can't say anything. The same happens if you look only from the side. This isn't a weakness of one particular filter: the information really isn't there in a single column. It only exists *between* the two."""),
    callout("u-wrapper", "definition", "Part 3: Wrappers", r"""
A **[[wrapper method]]** asks the model itself: how good are you with *these* columns? The error in cross-validation decides. Two directions:

**[[Forward selection]]:** start with nothing.

1. Try each column on its own. Keep the best one.
2. Try each of the remaining ones *in addition*. Keep the best one.
3. Go on until nothing gets better any more.

**[[Recursive feature elimination]] (RFE):** start with everything. Train, throw out the column with the smallest weight (or importance), train again, and so on. (The columns must be scaled first, or else the sizes of the weights can't be compared.)

With 20 columns, forward selection needs at most $20 + 19 + \dots + 1 = 210$ tests instead of a million. The price: both are *greedy*. They never take back a decision."""),
    worked("u-we-forward", "Forward selection by hand", [
        ("Three columns", r"Temperature in °C, temperature in °F, and market day. Without any column, the error is 100."),
        ("Round 1", r"°C alone: 60. °F alone: 60. Market alone: 90. We take °C."),
        ("Round 2", r"°C and °F: 60. °C and market: 35. We take the market!"),
        ("Compare with a filter", r"A filter would have given the marks \"very good, very good, weak\", and it would have kept both temperatures.".replace('\\"', '"')),
        ("Round 3", r"All three: 35. It doesn't get any better, so stop. Result: °C and market.")],
        "The question isn't \"how good is this column?\", but \"how much does it bring *in addition* to what I already have?\" That's the great strength of the wrappers."),
    worked("u-we-greedy", "Where greedy goes wrong", [
        ("The situation", r"$A$ alone: error 50. $B$ alone: 80. $C$ alone: 80. $B$ and $C$ *together*: 10."),
        ("Round 1", r"Forward selection takes $A$."),
        ("Round 2", r"$A$ and $B$: 45. $A$ and $C$: 45. It takes $B$."),
        ("Round 3", r"All three: 10. It takes $C$, too."),
        ("The result", r"Three columns, although $B$ and $C$ would have been enough. And if $A$ and $B$ had been no better than $A$ alone, it would have stopped with 50.")],
        "RFE begins with everything, so it sees teams from the start. For this reason, it's often the better choice if there aren't too many columns. (Some programs do both: one step forward, and then check whether an old one can go.)"),
    quick("u-qc-forward", "You have 10 columns and run forward selection until all of them are chosen. How many combinations do you have to test?", "55", r"$10 + 9 + 8 + \dots + 1 = 55$. With 5-fold cross-validation, that's 275 trained models."),

    callout("u-embedded", "definition", "Part 4: Embedded, and asking afterwards", r"""
With an **[[embedded method]]**, the selection happens *while* the model is learning:

- **Lasso** (B2.4) sets the weights of useless columns to exactly 0. For many columns and linear relationships, it's the standard.
- **Trees and forests** simply never use a useless column, or only rarely.

And there's a way that works with *every* finished model, **[[permutation importance]]** (B4.1): shuffle one column in the *validation* data, and measure how much worse the model gets. If nothing happens, it doesn't need the column.

Why shuffle, and not simply set it to 0? Because then the column keeps its typical values, and only loses its connection with the row. The model gets inputs that look normal, but are wrong."""),
    worked("u-we-perm", "Shuffle and measure", [
        ("The finished model", r"It gets 90% of the validation data right."),
        ("Shuffle the temperature", r"Three times: 70%, 72%, 68%. On average, 70%. Importance: $90 - 70 = 20$ points."),
        ("Shuffle the crows", r"90%, 91%, 89%. Importance: 0. (It can also be slightly negative. That's noise.)"),
        ("Shuffle °C, if °F is also in the model", r"88%. Only 2 points! The model simply reads the temperature from the other column."),
        ("The danger", r"The same happens with °F. Both look unimportant. If you throw out *both* of them, the model collapses.")],
        "So deal with copies first, and then ask for the importance. And always throw out one column at a time, and measure again."),
    callout("u-test", "note", "A test with a known truth", r"""
We've invented data with 20 columns, in which we know exactly which ones matter:

- **Line:** a strong, straight relationship
- **Twin:** nearly a copy of the first one
- **Curve:** only the square counts
- **Team:** two columns that only work together (it matters whether they have the *same sign*)
- **Weak:** a straight, but small influence
- and 14 columns of pure noise.

Four methods gave their marks. ✓ means: clearly above the best of the 14 noise columns (at least one and a half times as high)."""),
    compare("u-table-found", "Who finds what? (1,500 examples, mean over 10 repetitions)", ["Method", "Line", "Twin", "Curve", "Team", "Weak"], FOUND),
    worked("u-we-found", "What the table tells you", [
        ("Correlation and lasso", r"They find everything that's straight, and they're blind to the curve and the team. That's no surprise: both think in lines."),
        ("Mutual information", r"It finds the curve. But not the team, because it looks at each column on its own."),
        ("The forest with permutation", r"It finds the curve *and* the team. It can bend, and it can combine."),
        ("And the twin?", r"All of them give the twin a good mark. None of them says: \"this one is superfluous\". For that, you need the filter for copies, or a wrapper.".replace('\\"', '"')),
        ("The price", r"The forest needed many thousand times as much time as the correlation. With 50,000 columns, you can't avoid a fast filter as the first step.")],
        "Each method finds what it understands. So look at the *disagreements*: a column that the forest loves and the correlation ignores is nearly always an interesting one."),

    callout("u-trap", "warning", "Part 5: The great trap", r"""
Now we'll do something absurd. We take 60 patients and 2,000 lab values, and *all of these are random numbers*. The diagnosis is a coin toss, too. There's nothing to find here.

1. We calculate the correlation of each column with the diagnosis, and keep the 20 best ones.
2. With these 20 columns, we test a logistic regression *very properly*, with 5-fold cross-validation.

The result: **93% accuracy.**

For random numbers! How can that be? Step 1 used the diagnoses of *all* 60 patients, including those who are later in the test fold. Among 2,000 columns, some always fit the 60 diagnoses by chance, and we've picked out exactly those. The cross-validation then only checks whether they fit. Of course they do.

If you choose the columns again *inside* each fold, only from the training part, you get **51%**. That's the truth: a coin toss.

This mistake isn't a beginner's mistake. It has been found in published medical studies again and again."""),
    worked("u-we-noise", "How large does a correlation get by chance?", [
        ("One column", r"With $n$ examples, a noise column typically has a correlation of about $\frac{1}{\sqrt n}$. With 60, that's $0.13$. Harmless."),
        ("The best of many", r"For the largest one among $p$ noise columns, there's a rule of thumb: $\sqrt{\frac{2 \ln p}{n}}$."),
        ("2,000 columns, 60 patients", r"$\sqrt{\frac{2 \cdot 7.6}{60}} \approx 0.50$. In our experiment, it was $0.45$ on average."),
        ("The helper's crows", r"40 columns and 20 days: $\sqrt{\frac{2 \cdot 3.69}{20}} \approx 0.61$. Exactly what he found!")],
        "Before you're happy about a correlation, ask: how many did I look at? The best of forty is nothing special."),
    viz("u-viz-noise", "The best correlation with nothing", "function-plot", {
        "x": {"min": 10, "max": 1000, "label": "number of examples"}, "y": {"min": 0, "max": 1, "label": "largest correlation by chance"},
        "params": [{"name": "p", "min": 2, "max": 5000, "step": 1, "value": 2000, "label": "columns tried"}],
        "functions": [{"expr": "(1+sqrt(2*log(p)/x)-abs(1-sqrt(2*log(p)/x)))/2", "label": "rule of thumb", "color": PURPLE}, {"expr": "1/sqrt(x)", "label": "a single noise column", "color": GREY, "dashed": True}],
        "points": [{"x": "60", "y": "(1+sqrt(2*log(p)/60)-abs(1-sqrt(2*log(p)/60)))/2", "label": "60 patients", "color": ORANGE}],
        "instructions": "Reduce the number of columns from 2,000 to 40: for 60 patients, it falls only from 0.50 to 0.35. The logarithm is slow! What really helps are more examples: with 1,000, even the best of 2,000 noise columns only reaches 0.12."}),
    counter("u-counter", "But I've used cross-validation",
        "I chose the columns with all the data, but the model itself was tested with cross-validation. So my result is honest.",
        "Cross-validation only protects the steps that are repeated INSIDE it. Everything that has seen the labels belongs in there: choosing columns, target encoding, tuning, LDA. The selection is a part of the training, and often the most dangerous one. In scikit-learn, you put it into a pipeline, and then it's repeated in every fold automatically. By the way, the final columns may be chosen from all the data at the end. That's fine. Only the MARK for your method has to come from the honest version."),
    callout("u-stable", "key-idea", "Is your choice stable?", r"""
Even an honest choice can be random: with slightly different data, you'd have got other columns. There's a simple test for this, **[[stability selection]]**:

1. Draw half of your rows at random.
2. Choose the columns with them.
3. Repeat this 100 times, and count how often each column was chosen.

Columns that appear in 90 of 100 rounds are reliable. Those that appear in 15 are a matter of luck, even if they were in your *one* final list.

This is also the honest answer to the question "which factors influence our sales?". Don't show a list, but a list *with frequencies*.

**A recipe for everyday life:**

1. Throw out constant columns and copies.
2. With thousands of columns: a fast filter down to a few hundred.
3. Lasso for linear models, or a forest with permutation importance.
4. Compare in cross-validation with "all the columns". If the difference is tiny, take the smaller set.
5. Everything inside one pipeline."""),
    viz("u-viz-stable", "How often was each column among the best three? (100 random halves of 80 examples)", "distribution", {
        "labels": ["real 1", "real 2", "real 3"] + [f"n{i}" for i in range(1, 10)], "values": STABLE, "xAxisLabel": "three real columns and nine noise columns", "yAxisLabel": "times chosen"}),
    worked("u-we-stable", "Reading the bars", [
        ("Column 1", rf"Chosen in {STABLE[0]} of 100 rounds. You can rely on it."),
        ("Column 2", rf"{STABLE[1]} of 100. Quite certain, too."),
        ("Column 3", rf"{STABLE[2]} of 100. And yet it's *real*: we've built it in ourselves! But its influence is weak, and in these few examples, chance has covered it up. Several noise columns do better."),
        ("The best noise column", rf"{max(STABLE[3:])} of 100. So a frequency like this one proves nothing."),
        ("The conclusion", r"Keep the first two. For the third one, there's only one honest answer: \"With these data, we can't tell. We need more of them.\"".replace('\\"', '"'))],
        "A single list would have had three names on it, and all three would have looked equally certain."),
    fill("u-fill", "Your turn: bits and chances", [
        r"A column has four equally frequent values. For two of them, the stall is always busy, and for the other two never.",
        (r"The entropy of *busy or not* is $\;?$ bits", "1"),
        (r"The mutual information of the column with it is $\;?$ bits", "1"),
        r"Now you try out 100 columns of pure noise with 100 examples. $\ln 100 \approx 4.6$.",
        (r"The largest correlation by chance is about $\sqrt{\frac{2 \cdot 4.6}{100}} \approx \;?$ (1 decimal)", "0.3"),
        (r"If you call everything with a p-value below $0.05$ a discovery, how many of the 100 noise columns do you \"discover\" on average?".replace('\\"', '"'), "5")],
        r"Half of the days are busy: 1 bit, and the column removes all the uncertainty. $\sqrt{0.092} \approx 0.30$. And $100 \cdot 0.05 = 5$: that's the problem of multiple comparisons from A5.10."),
    compare("u-table", "Everything at a glance", ["Family", "Asks", "Strong", "Blind for"], [
        ["Filter: correlation", "Is there a straight relationship?", "extremely fast", "curves, teams, copies"], ["Filter: mutual information", "Does it tell me anything at all?", "sees curves", "teams, copies"],
        ["Wrapper: forward, RFE", "Does it bring something in addition?", "removes copies", "slow, greedy"], ["Embedded: lasso", "Is its weight 0?", "fast, thousands of columns", "curves, teams"], ["Permutation importance", "What if it were nonsense?", "for every model", "copies look unimportant"]]),
    pitfall("u-pitfall-cause", "Permutation importance says: \"number of adverts\" is the most important feature. So more adverts will bring more sales.",
        "Importance says what the *model* uses to predict, and not what *causes* the sales. Perhaps you always advertise before festivals, and it's the festivals that bring the customers (a confounder, A5.6). If you now advertise in a quiet month, nothing will happen. If you want to know what an action achieves, you need an experiment (A5.10). Feature selection answers the question \"what do I need in order to predict?\", and no other."),
    pitfall("u-pitfall-weight", "I train a linear regression and throw out the columns with the smallest weights.",
        "The size of a weight depends on the *unit*. If you measure the distance in metres instead of kilometres, its weight becomes a thousand times smaller, and the column flies out, although it's exactly as important as before. So standardize first (B6.1). And even then, two copies share their weight, so each of them looks half as important. Or they get huge weights with opposite signs that cancel each other out."),
    deeper("u-deeper", "mRMR, knockoffs, and SHAP", r"""
**Relevant, but not redundant.** The *mRMR* method (Peng, Long and Ding, 2005) combines two of our filters into one mark: $I(X_j; Y) - \frac{1}{|S|}\sum_{i \in S} I(X_j; X_i)$. The first part rewards what the column says about the target, and the second one punishes what it repeats from the columns $S$ that have already been chosen. It's a filter that behaves a little like a wrapper.

**How many false discoveries are among them?** *Knockoffs* (Barber and Candès, 2015) have a beautiful idea: for each column, build a fake twin that has the same relationships with all the *other* columns, but nothing to do with $y$. Then let the originals and the fakes compete. If a fake wins as often as its original, the original isn't worth anything. In this way, you can control what share of your chosen columns is wrong on average. *Boruta* does something similar with shuffled copies and a forest.

**Fair shares: SHAP.** Permutation importance measures what's lost if you take *one* column away. With copies, that's unfair. The Shapley value from game theory (1953) adds each column in *all the possible orders* and takes the mean of its contributions. For copies, the value is divided fairly. For trees, there's a fast exact algorithm, and for other models only approximations. But be careful: SHAP explains the model, too, and not the world.

**Why does the lasso choose at random between twins?** With two identical columns, every distribution of the weight between them has the same penalty and the same error, so small coincidences decide. *Elastic net* (B2.4) adds a little ridge penalty and then prefers to give both of them the same weight.

**When is the lasso right?** With enough data, it finds exactly the right columns only if the useless ones aren't correlated too strongly with the useful ones (the *irrepresentable condition*). In practice, you never know that. It's one more reason for stability selection (Meinshausen and Bühlmann, 2010)."""),
    case_study(r"""**Genes.** 100 patients, 20,000 genes: here, without a selection, nothing works. And here, the great trap has done the most damage. In 2002, Ambroise and McLachlan recalculated well-known studies on cancer genes. When they repeated the selection inside each fold, the sensational error rates near 0% turned out to be clearly higher.

**Each column has a price.** A bank buys information about its customers for each application. If the model is just as good without two of the five sources, that saves a lot of money every year. There, "which column can go?" is a question for the management.

**Which columns are allowed?** Selection isn't only a technical matter. The postcode can be a stand-in for origin, and the first name for gender. That a column makes the prediction better isn't a sufficient reason to use it.

**In deep learning,** nobody chooses pixels by hand: the first layers do it themselves. But as soon as tables come into play (customers, sensors, sales), everything in this chapter is up to date again.

**The best filter is a conversation.** Ask somebody who knows the subject about your list. "The column *status* is only filled in after the machine has broken down." One sentence, and you've been spared a leak (B1.2) that no algorithm would have found."""),
    summary(["Useless columns do harm, especially with few examples. Fewer columns are also cheaper, easier to explain, and more robust.",
             "Filters judge each column on its own: fast, but blind for teams and copies.",
             "Mutual information measures any kind of relationship in bits. The correlation only sees straight ones.",
             "Forward selection and RFE ask what a column brings in addition.",
             "Lasso chooses while it learns. Permutation importance works for every model, but only with validation data.",
             "The selection belongs INSIDE the cross-validation. Otherwise, pure noise looks like 93%.",
             "The best of many columns always looks good. Ask how many were tried.",
             "Important for the model doesn't mean: a cause in the world."],
            [r"I(X; Y) = H(Y) - H(Y \mid X)", r"r_{\max} \approx \sqrt{\tfrac{2 \ln p}{n}}"]),
]

REINFORCE = ([
    trace_block("r-trace", "What does it bring in addition?", TRACE, ["Round 1: the error with each single column.", "The smallest error wins. With a tie, the first one.", "Round 2: the errors of the chosen column together with each other one.", "What does the copy bring in addition? Nothing.", "And the weak-looking market day?"], [(3, "gain_twin"), (4, "gain_market")]),
    runnable("r-code-leak", "The great trap: 2,000 columns of nothing", CODE_LEAK),
    runnable("r-code-mi", "Correlation against mutual information", CODE_MI),
    runnable("r-code-lib", "The way you'd do it at work: scikit-learn", CODE_LIB, ("numpy", "scikit-learn")),
    spot("Find the flaw", [r"A study has 80 patients and 5,000 measurements.", r"With an F-test, the 10 measurements with the strongest relationship to the disease are chosen.",
        r"After that, a model with these 10 is tested with 10-fold cross-validation, so its 95% accuracy is reliable.", r"To check it, one could repeat everything with shuffled diagnoses: then the result should be about 50%."], 2,
        r"The choice was made with *all* 80 patients, including those in the later test folds. The cross-validation comes too late. The check in the last line is excellent, by the way: with this procedure, the shuffled version would also give a fantastic result, and so expose the mistake."),
    matching("Which method would you use?", [("50,000 columns, and you need a first rough choice", "A fast filter"), ("300 columns, linear model", "Lasso"), ("20 columns, some of them only useful together", "RFE with a model that can combine"), ("Explain a finished neural network", "Permutation importance"), ("Two columns with a correlation of 0.99", "Throw out one of them")],
        "The number of columns decides what you can afford, and the kind of model decides what it can see."),
    cards([("What's the difference between selection and PCA?", "Selection throws columns out. PCA mixes all of them into new ones."), ("Mutual information 0 means ...?", "The two are independent: knowing one tells you nothing about the other."), ("What's a wrapper?", "A method that tests combinations of columns with the model itself."), ("Which columns do filters overlook?", "Teams: columns that are only useful together."),
           ("Why do copies look unimportant with permutation importance?", "The model reads the information from the other copy."), ("Where does the selection belong?", "Inside the cross-validation, in the pipeline."), ("Best noise correlation with p columns and n examples?", "About the square root of 2 ln(p) / n."), ("What does stability selection count?", "How often a column is chosen when you repeat the choice with random halves of the data.")]),
    explain("In 3–5 sentences, explain to a friend how you can get 93% accuracy with pure random numbers, and how to avoid this mistake.", "If you try out thousands of random columns, some of them fit the few labels by pure chance. If you choose exactly these columns with all the data, they also fit the examples with which you test later, because these took part in the choice. So the test only confirms the coincidence. To avoid it, you have to choose the columns again in every fold, using only the training part, for example with a pipeline. Then the result falls to 50%, and that's the truth.",
            ["Among many random columns, some fit by chance", "The choice has seen the test examples", "Choose again inside each fold", "The honest result is about 50%"]),
], practices([
    ("calculator", r"In 100 weeks, Meena notes whether there was a festival (F) and whether she ran out of milk (M). F and M: 15 weeks. F, not M: 5. No F, but M: 15. Neither: 65. Calculate $H(M)$, $H(M \mid F)$ and the mutual information. (Use $H(0.3) = 0.881$, $H(0.75) = 0.811$ and $H(0.1875) = 0.696$.) What share of the uncertainty does the festival remove?",
     r"""**$H(M)$:** the milk ran out in $15 + 15 = 30$ of 100 weeks. $H(0.3) = 0.881$ bits.

**With a festival** (20 weeks): in 15 of 20, so $0.75$. $H = 0.811$ bits.

**Without one** (80 weeks): in 15 of 80, so $0.1875$. $H = 0.696$ bits.

**On average:** $0.2 \cdot 0.811 + 0.8 \cdot 0.696 = 0.162 + 0.557 = 0.719$ bits.

**Mutual information:** $0.881 - 0.719 = 0.162$ bits.

**The share:** $\frac{0.162}{0.881} \approx 18\%$.

Although the risk is four times as high in festival weeks (75% against 19%), more than 80% of the uncertainty remains. One reason: festivals are rare, so in most weeks, knowing "no festival" doesn't help much."""),
    ("calculator", r"The errors for all the combinations of $A$, $B$, $C$: none: 100. $A$: 40. $B$: 70. $C$: 75. $AB$: 38. $AC$: 39. $BC$: 20. $ABC$: 19. Run forward selection and backward elimination (throw out the column whose loss does the least harm). Which result do you prefer, if each column costs 5 units per year and one point of error costs 1 unit?",
     r"""**Forward:** $A$ (40). Then $AB$ (38) or $AC$ (39): $AB$. Then $ABC$ (19). All three, error 19.

**Backward:** start with $ABC$ (19). Leave out $A$: $BC$, 20. Leave out $B$: 39. Leave out $C$: 38. The least harm: leave out $A$. $BC$, error 20. Leave out another one: $B$ alone 70, $C$ alone 75. Stop.

**Costs** (error + 5 per column): $ABC$: $19 + 15 = 34$. $BC$: $20 + 10 = 30$. $A$ alone: $40 + 5 = 45$. $AB$: $38 + 10 = 48$.

**Best: $BC$.** Only the backward method finds it, because $B$ and $C$ are a team, and forward selection first grabs the best *single* column. Once $A$ is in, it never leaves again."""),
    ("help", "Your model for house prices has 60 columns. Permutation importance shows that \"living area\" and \"number of rooms\" are both nearly unimportant. A colleague wants to delete both. What do you suspect, and how do you test it? Then she asks: \"And which of the two do we delete?\"",
     r"""**The suspicion:** the two are strongly correlated. If one is shuffled, the model reads the size of the house from the other one. Both together may be the most important thing of all.

**The test:** shuffle both columns *together* (with the same order, so that they still fit each other). If the error now rises strongly, the group is important. Or train the model once without both.

**Which one?** There's no purely statistical answer, if both are about equally good. Useful questions:

- Which one is more reliable and more complete? (The living area is measured, but sometimes missing. Do kitchens count as rooms?)
- Which one will be available at the time of the prediction?
- Which one is easier to explain to customers? "Per square metre" is understood by everybody.
- And try it out: train with only one of them, and compare the error in cross-validation.

Perhaps the best solution is a new column: area *per room*. Together with the area, it carries the same information, but it's hardly correlated with it."""),
    ("help", "A start-up promises: \"From 300 answers to our questionnaire, our AI has found the 12 that predict success at work. Accuracy 88%!\" The data: 90 employees. Which five questions do you ask? What result would you expect if all the answers were random?",
     r"""**Five questions:**

1. Were the 12 answers chosen with the *same* 90 employees with whom the 88% were measured? Was the choice repeated inside each fold?
2. How frequent is "successful"? If 80% are successful, 88% isn't much.
3. Who decided on "success", and did this person know the answers?
4. Do the same 12 answers appear if you repeat it with random halves? (Stability.)
5. Has it been tested in *another* company, with new people?

**With random answers:** the best of 300 noise columns with 90 people reach correlations of about $\sqrt{\frac{2 \ln 300}{90}} = \sqrt{\frac{11.4}{90}} \approx 0.36$. Twelve of these together easily give over 75% or 80% accuracy *if* the choice wasn't repeated in the folds. So 88% doesn't prove much.

**A cheap test** that they could do today: shuffle the column "success" and run the whole procedure again. If it still says 80%, the method is broken."""),
    ("help", "**An open problem. There's no recipe this time.** A hospital wants to predict which patients will come back within 30 days. There are 400 columns: lab values, diagnoses, text notes, and organizational data (ward, doctor, day of discharge). The model is to run at the bedside, and a doctor has to be able to understand it. Each lab value costs money, and some take a day. Plan how you choose the columns. What do you throw out without any statistics? How do you weigh accuracy against cost and time? How do you convince the doctors?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. Throw out without statistics.** Everything that isn't known yet at the moment of the prediction (the final diagnosis code is often entered days *after* the discharge: a leak!). Everything that you're not allowed to use. Everything that's missing in 95% of the cases, unless the *missing* itself says something: that a test was ordered at all shows that somebody was worried.

**2. Groups instead of single columns.** Lab values often come as a package: one blood sample gives ten of them. So the question isn't "which value?", but "which *test*?". Choose groups, with their price and their waiting time.

**3. A curve instead of one number.** Start with the free columns (age, earlier stays, diagnoses known so far). Add one group at a time: the one with the largest gain per rupee. Draw accuracy against cost. The doctors can then decide where to stop. Usually, the curve gets flat very soon.

**4. An honest measurement.** Everything inside the cross-validation, with the folds divided by *patient* (the same person can appear several times), and a final test with the most recent months. In addition, stability: which columns are chosen in 90 of 100 rounds?

**5. Convincing.** A small model with 10 to 15 columns, whose signs make medical sense. Show it to doctors *before* it's finished: "The model says that more earlier stays increase the risk, and that a planned admission reduces it." If a column has a strange sign, they'll find the reason faster than you.

**6. The question behind it.** What happens with patients at high risk? If there's no nurse who can call them, the best selection is useless.

If your plan contains 1, 3 and 4, it's good. The idea with groups and prices makes it excellent."""),
]))

PRACTICE = (maths([
    (r"How many combinations of 10 columns are there (including \"none\")?".replace('\\"', '"'), "1024", 0.001, r"Each column has two choices (include or exclude), independently."),
    (r"Forward selection with 12 columns, up to the end: how many combinations are tested?", "78", 0.001, r"Sum the number of candidate models evaluated in round 1, round 2, down to the final round: $p(p+1)/2$."),
    (r"$H(Y) = 0.9$ bits, and $H(Y \mid X) = 0.6$ bits. What's the mutual information?", "0.3", 0.001, r"Mutual information measures the reduction in uncertainty: $I(X; Y) = H(Y) - H(Y \mid X)$."),
    (r"$Y$ is yes or no, each half of the time. $X$ is always the opposite of $Y$. What's the mutual information, in bits?", "1", 0.001, r"Compute $H(Y)$ for a fair binary outcome, then ask how much uncertainty $H(Y \mid X)$ remains once $X$ is known."),
    (r"$X$ and $Y$ are independent. What's their mutual information?", "0", 0.001, r"When $X$ and $Y$ are independent, knowing $X$ does not change the distribution of $Y$, so $H(Y \mid X) = H(Y)$."),
    (r"Accuracy 0.84. With a shuffled column: 0.74, 0.70 and 0.75. What's its permutation importance?", "0.11", 0.0005, r"Average the shuffled validation scores first, then subtract that mean from the baseline score."),
    (r"400 noise columns are tested with the limit $p < 0.05$. How many false discoveries do you expect?", "20", 0.001, r"Under the null hypothesis, the expected number of false positives is the number of tests times the significance level $\alpha$."),
    (r"What's $\sqrt{\frac{2 \ln p}{n}}$ for $p = 1000$ and $n = 100$? ($\ln 1000 \approx 6.91$, 2 decimals)", "0.37", 0.006, r"Plug $p$ and $n$ into $\sqrt{\frac{2 \ln p}{n}}$ using the given approximation for $\ln p$."),
    (r"In stability selection, a column was chosen in 43 of 50 rounds. What's its share?", "0.86", 0.001, r"Divide the number of rounds in which the column was selected by the total number of rounds."),
]), coding([
    ("Write `mutual_information(a, b)` for two lists with labels, in bits, rounded to 3 decimals.",
     "import math\n\ndef mutual_information(a, b):\n    # TODO\n    pass\n\nprint(mutual_information(['rain'] * 4 + ['dry'] * 4, [1, 1, 1, 0, 1, 0, 0, 0]))",
     "import math\n\ndef mutual_information(a, b):\n    n, total = len(a), 0\n    for u in set(a):\n        for v in set(b):\n            p = sum(x == u and y == v for x, y in zip(a, b)) / n\n            if p > 0:\n                total += p * math.log2(p / (a.count(u) / n * b.count(v) / n))\n    return round(total, 3)\n\nprint(mutual_information(['rain'] * 4 + ['dry'] * 4, [1, 1, 1, 0, 1, 0, 0, 0]))",
     "_r = mutual_information([1, 1, 0, 0], [1, 1, 0, 0])\nassert _r is not None, 'nothing is returned yet'\nassert _r == 1\nassert mutual_information(['rain'] * 4 + ['dry'] * 4, [1, 1, 1, 0, 1, 0, 0, 0]) == 0.189\nassert mutual_information([0, 0, 1, 1], [0, 1, 0, 1]) == 0, 'independent'\nassert mutual_information([-1, -1, 0, 0, 0, 0, 1, 1], [1, 1, 0, 0, 0, 0, 1, 1]) == 1, 'a curve, too'\nassert mutual_information([1, 2, 3, 4], [1, 2, 3, 4]) == 2",
     ["Go through all the pairs of values. Skip those that never occur.", "The shares are `a.count(u) / n` and `b.count(v) / n`."]),
    ("Write `forward(error, columns)`: greedy forward selection. `error` is a function that takes a tuple of columns (in the order in which you chose them) and returns the error. Start with `()`. Stop when no additional column makes the error *smaller*. Return the list of the chosen columns. With a tie, take the column that comes first in `columns`.",
     "def forward(error, columns):\n    # TODO\n    pass\n\ntable = {'': 100, 'c': 60, 'f': 60, 'm': 90, 'cf': 60, 'cm': 35, 'fm': 35, 'cfm': 35}\nprint(forward(lambda s: table[''.join(sorted(s))], ['c', 'f', 'm']))",
     "def forward(error, columns):\n    chosen, best = (), error(())\n    while len(chosen) < len(columns):\n        rest = [c for c in columns if c not in chosen]\n        c = min(rest, key=lambda c: error(chosen + (c,)))\n        if error(chosen + (c,)) >= best:\n            break\n        chosen += (c,)\n        best = error(chosen)\n    return list(chosen)\n\ntable = {'': 100, 'c': 60, 'f': 60, 'm': 90, 'cf': 60, 'cm': 35, 'fm': 35, 'cfm': 35}\nprint(forward(lambda s: table[''.join(sorted(s))], ['c', 'f', 'm']))",
     "_t = {'': 100, 'c': 60, 'f': 60, 'm': 90, 'cf': 60, 'cm': 35, 'fm': 35, 'cfm': 35}\n_e = lambda s: _t[''.join(sorted(s))]\nassert forward(_e, ['c', 'f', 'm']) is not None, 'nothing is returned yet'\nassert forward(_e, ['c', 'f', 'm']) == ['c', 'm'], 'the copy brings nothing in addition'\nassert forward(_e, ['f', 'm', 'c']) == ['f', 'm']\nassert forward(lambda s: 5, ['a', 'b']) == [], 'perhaps no column helps at all'\nassert forward(lambda s: 10 - len(s), ['a', 'b', 'c']) == ['a', 'b', 'c']",
     ["Remember the best error so far.", "`min(rest, key=...)` finds the best additional column, and takes the first one if there's a tie."]),
    ("Write `drop_copies(scores, corr, limit)`: `scores` is a dictionary column → mark, and `corr(a, b)` returns the correlation of two columns. Go through the columns from the best mark to the worst one. Keep a column only if its correlation with every column that's *already kept* is at most `limit` in absolute value. Return the kept columns in this order.",
     "def drop_copies(scores, corr, limit):\n    # TODO\n    pass\n\npairs = {('c', 'f'): 0.99, ('c', 'm'): 0.1, ('f', 'm'): 0.1}\ncorr = lambda a, b: pairs[tuple(sorted((a, b)))]\nprint(drop_copies({'f': 0.7, 'm': 0.3, 'c': 0.8}, corr, 0.95))",
     "def drop_copies(scores, corr, limit):\n    kept = []\n    for c in sorted(scores, key=scores.get, reverse=True):\n        if all(abs(corr(c, k)) <= limit for k in kept):\n            kept.append(c)\n    return kept\n\npairs = {('c', 'f'): 0.99, ('c', 'm'): 0.1, ('f', 'm'): 0.1}\ncorr = lambda a, b: pairs[tuple(sorted((a, b)))]\nprint(drop_copies({'f': 0.7, 'm': 0.3, 'c': 0.8}, corr, 0.95))",
     "_p = {('a', 'b'): -0.97, ('b', 'c'): 0.97, ('a', 'c'): 0.9}\n_c = lambda x, y: _p[tuple(sorted((x, y)))]\n_r = drop_copies({'a': 3, 'b': 2, 'c': 1}, _c, 0.95)\nassert _r is not None, 'nothing is returned yet'\nassert _r == ['a', 'c'], 'b is a (negative) copy of a. c is only similar to b, and b is already gone'\nassert drop_copies({'a': 1, 'b': 3, 'c': 2}, _c, 0.95) == ['b'], 'the order of the marks decides'\nassert drop_copies({'a': 1, 'b': 3, 'c': 2}, _c, 0.99) == ['b', 'c', 'a']",
     ["`sorted(scores, key=scores.get, reverse=True)` gives the best one first.", "Compare only with the columns that you've kept, and use `abs`."]),
]), concepts([
    ("A column has the correlation 0 with the target, but a high mutual information. What does that mean?", ["One of the two calculations is wrong", "The column is noise", "There's a relationship, but not a straight one", "The column is a copy of another one"], 2, "For example a U shape: cold and hot days are busy, and mild ones aren't."),
    ("Why is RFE sometimes better than forward selection?", ["It begins with all the columns, so it sees teams that are only useful together", "It tests all the combinations", "It needs no model", "It's always faster"], 0, "Forward selection never gets to know the team if none of its members is good on its own."),
    ("Your selection from 5,000 columns is honest: it takes place inside the folds. The accuracy is 71%. For the final model, you now choose the columns once more, from all the data. Is that allowed?", ["No, that's the great trap", "Only if the accuracy is measured again with them", "Only if exactly the same columns come out", "Yes: the 71% are the mark for the procedure, and the final model is allowed to use all the data"], 3, "The trap is only to measure *with* these columns again and to report that result. The honest number is the 71% from before."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which statements are true? Select all.", [0, 2, 4], "PCA mixes all the columns, so you still have to collect all of them. And two independent columns have the mutual information 0.", {"options": ["Mutual information can discover curved relationships", "PCA reduces the number of columns that you have to collect", "Filters can overlook columns that are only useful together", "The mutual information of independent columns is 1", "Two copies can both look unimportant with permutation importance"]}),
    ("numerical", "Numerical", r"$H(Y) = 1$ bit. If you know $X$, on average $0.75$ bits of uncertainty are left. What's $I(X; Y)$?", "0.25", r"$1 - 0.75$.", {"tolerance": 0.001}),
    ("true-false", "Theory", "If you choose the columns with all the data, but then test the model with cross-validation, the result is honest.", 1, "False: the choice has already seen the test examples. With pure noise, this gave 93% instead of 51%.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", "Forward selection with 8 columns until all of them are chosen: how many combinations are tested?", "36", r"$8 + 7 + \dots + 1 = 36$.", {"tolerance": 0.001}),
    ("mcq", "Intuition", "The helper tested 40 columns with 20 days of data and found a correlation of 0.61 with the number of crows. What do you say?", 3, r"$\sqrt{\frac{2 \ln 40}{20}} \approx 0.61$. The best of 40 noise columns looks like this.", {"options": ["Crows bring customers", "0.61 is too weak to be interesting", "He should also try the mutual information", "With so many attempts and so few days, that's exactly what chance produces"]}),
    ("numerical", "Numerical", "The error is 12. After shuffling a column: 15, 17 and 16. What's its permutation importance (as the increase of the error)?", "4", r"$\frac{15 + 17 + 16}{3} - 12 = 4$.", {"tolerance": 0.001}),
    ("debugging", "Coding", "The result of this program looks excellent, but the model fails with new data. What's wrong?", 1, "The selection must be repeated inside every fold: `make_pipeline(SelectKBest(k=10), LogisticRegression())`, and then `cross_val_score` with the *original* `X`.", {"code": "X_best = SelectKBest(k=10).fit_transform(X, y)\nscore = cross_val_score(LogisticRegression(), X_best, y, cv=5)",
        "options": ["`k=10` is too small", "The selection has seen the labels of all the folds", "`cross_val_score` can't be used with a logistic regression", "`X` must be sorted"]}),
    ("interpretation", "Practical", "In stability selection with 100 rounds, column A was chosen 97 times and column B 22 times. Both of them are in your final list. How do you present this?", 2, "B's place in the list is mostly luck. Whoever makes decisions with it should know that.", {"options": ["Both are important, since both are in the list", "B is wrong and must be deleted", "A is reliable, and B is uncertain: show the frequencies with the list", "The 100 rounds were too few"]}),
    ("ordering", "Practical", "Order the steps for a table with 5,000 columns.", [3, 0, 2, 1], "From cheap to expensive. And at the end, the comparison with \"everything\", so that you know whether it was worth it.", {"items": ["Use a fast filter to get down to a few hundred", "Compare in cross-validation with the version that uses all the columns", "Lasso, or a forest with permutation importance", "Throw out constant columns, copies, and columns that aren't known at prediction time"]}),
    ("interview", "Intuition", "An interviewer asks: *\"You have 200 examples and 3,000 features. How do you proceed?\"* Write your answer, then tick the points you covered.",
     ["First remove leaks, constant columns and near-copies, and talk to somebody who knows the subject", "Then a strongly regularized model (lasso, elastic net, ridge) or a filter plus a simple model, as a pipeline, so that the selection is repeated inside every fold", "Checks the stability of the chosen features, and compares with a baseline or with shuffled labels, because with so many features, something always fits by chance"], "The sentence that interviewers are waiting for: \"The selection happens inside the cross-validation.\"", {}),
])

STARTER = '''import numpy as np


def bins(x, k):
    # TODO: cut the values into k groups with (about) the same number of values: 0, 1, ..., k-1.
    # The limits are the quantiles 1/k, 2/k, ... of x. A value that lies exactly on a limit belongs to the lower group.
    pass


def mutual_information(a, b):
    # TODO: for two arrays with labels, in bits
    pass


def drop_twins(X, scores, limit):
    # TODO: go through the columns from the best score to the worst. Keep a column only if its correlation
    # with every column that you've already kept is at most the limit (in absolute value). Return a list of column numbers.
    pass


def cv_error(X, y, columns, folds=5):
    # TODO: mean squared error of a linear regression (with an intercept) with these columns, in cross-validation.
    # Row i belongs to the fold i % folds. An empty list of columns is allowed: then only the intercept is left.
    pass


def forward(X, y, folds=5):
    # TODO: greedy forward selection with cv_error. Stop when no column makes the error smaller.
    pass


def permutation_importance(predict, X, y, rng, repeats=5):
    # TODO: for each column, by how much does the mean squared error rise if you shuffle it?
    # Use rng.permutation, take the mean over the repeats, and leave X as it is.
    pass


def honest_error(X, y, k, folds=5):
    # TODO: like cv_error, but in each fold, first choose the k best columns with top_columns, using ONLY the training rows
    pass


def top_columns(X, y, k):
    # given: the k columns with the largest correlation (in absolute value) with y
    c = np.abs([np.corrcoef(X[:, j], y)[0, 1] for j in range(X.shape[1])])
    return [int(j) for j in np.argsort(-c, kind="stable")[:k]]


# ---- the demo ----
NAMES = ["temp C", "temp F", "market", "mild?", "crows", "socks", "aunt", "moon"]
rng = np.random.default_rng(0)
X = rng.normal(size=(300, 8))
X[:, 1] = X[:, 0] + 0.05 * rng.normal(size=300)
y = 3 * X[:, 0] + 1.5 * X[:, 2] + 2 * (X[:, 3] ** 2 - 1) + rng.normal(size=300)       # nobody knows this rule!

if mutual_information(bins(X[:, 0], 6), bins(y, 6)) is not None:
    info = [mutual_information(bins(X[:, j], 6), bins(y, 6)) for j in range(8)]
    print("column      correlation   bits")
    for j in np.argsort(info)[::-1]:
        print(f"{NAMES[j]:<10} {np.corrcoef(X[:, j], y)[0, 1]:>10.2f} {info[j]:>9.3f}")
    print("without copies:", [NAMES[j] for j in drop_twins(X, info, 0.95) or []][:4])
if forward(X, y) is not None:
    print("forward:", [NAMES[j] for j in forward(X, y)], " error", round(cv_error(X, y, forward(X, y)), 2), " with everything", round(cv_error(X, y, range(8)), 2))
    better = np.column_stack([X, X[:, 3] ** 2])
    print("with 'mild?' squared as a new column:", round(cv_error(better, y, forward(better, y)), 2))
if honest_error(X, y, 3) is not None:
    noise, target = rng.normal(size=(60, 1000)), rng.normal(size=60)
    print(f"pure noise, variance of the target {target.var():.2f}:  trap {cv_error(noise, target, top_columns(noise, target, 10)):.2f}   honest {honest_error(noise, target, 10):.2f}")
'''
M1 = """import numpy as np
_b = bins(np.array([5.0, 1, 2, 8, 7, 3, 4, 6]), 4)
assert _b is not None, 'bins returns nothing yet'
assert list(_b) == [2, 0, 0, 3, 3, 1, 1, 2]
_x = np.random.default_rng(0).normal(size=1000)
assert list(bins(np.array([0.0, 1, 2, 3, 4]), 2)) == [0, 0, 0, 1, 1], 'exactly on the limit: the lower group'
assert np.bincount(bins(_x, 5)).tolist() == [200] * 5, 'groups of the same size, not of the same width'
_m = mutual_information(np.array([1, 1, 1, 1, 0, 0, 0, 0]), np.array([1, 1, 1, 0, 1, 0, 0, 0]))
assert _m is not None, 'mutual_information returns nothing yet'
assert np.isclose(_m, 0.18872188)
assert np.isclose(mutual_information(np.array([-1, -1, 0, 0, 0, 0, 1, 1]), np.array([1, 1, 0, 0, 0, 0, 1, 1])), 1)
assert abs(mutual_information(np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]))) < 1e-12
assert np.isclose(mutual_information(np.arange(8), np.arange(8)), 3), 'bits: logarithm to the base 2'
_X = np.column_stack([_x, -_x, np.random.default_rng(1).normal(size=1000)])
_d = drop_twins(_X, [0.5, 0.9, 0.7], 0.9)
assert _d is not None, 'drop_twins returns nothing yet'
assert list(_d) == [1, 2], 'a negative copy is a copy, too, and the one with the better score stays'
assert list(drop_twins(_X, [0.5, 0.4, 0.7], 0.9)) == [2, 0]"""
M2 = """import numpy as np
_r = np.random.default_rng(0)
_X = _r.normal(size=(200, 6))
_X[:, 1] = _X[:, 0] + 0.01 * _r.normal(size=200)
_y = 5 + 3 * _X[:, 0] + 1 * _X[:, 4] + 0.5 * _r.normal(size=200)
_e = cv_error(_X, _y, [])
assert _e is not None, 'cv_error returns nothing yet'
_f = np.arange(200) % 5
assert np.isclose(_e, np.mean([(_y[i] - _y[_f != _f[i]].mean()) ** 2 for i in range(200)])), 'without columns: predict the mean of the training part'
assert 0.2 < cv_error(_X, _y, [0, 4]) < 0.35 < cv_error(_X, _y, [0]), 'an intercept is needed'
_t = np.array([0.0, 1, 2, 3, 4, 100])
assert cv_error(_t[:, None], _t * 2 + 1, [0], folds=3) < 1e-15
_c = forward(_X, _y)
assert _c is not None, 'forward returns nothing yet'
assert _c[0] in (0, 1) and _c[1] == 4, 'first the temperature, and then what brings something in ADDITION'
assert all(cv_error(_X, _y, _c[:i + 1]) < cv_error(_X, _y, _c[:i]) for i in range(len(_c)))
_rest = [j for j in range(6) if j not in _c]
assert all(cv_error(_X, _y, list(_c) + [j]) >= cv_error(_X, _y, _c) for j in _rest), 'stop only when nothing helps any more'
assert list(forward(_X[:, 2:4], np.ones(200))) == [], 'perhaps no column helps at all'"""
M3 = """import numpy as np
_r = np.random.default_rng(0)
_X = _r.normal(size=(400, 3))
_old = _X.copy()
_p = permutation_importance(lambda Z: 2 * Z[:, 0] + Z[:, 1], _X, 2 * _X[:, 0] + _X[:, 1], np.random.default_rng(1))
assert _p is not None, 'permutation_importance returns nothing yet'
assert np.array_equal(_X, _old), 'X must stay as it is'
assert 7 < _p[0] < 9 and 1.7 < _p[1] < 2.3 and _p[2] == 0, 'shuffling doubles the variance: 2 * 4 and 2 * 1'
_q = permutation_importance(lambda Z: Z[:, 0], _X, _X[:, 0] + 5, np.random.default_rng(1))
assert 1.7 < _q[0] < 2.3, 'the increase, not the error itself'
_N, _t = _r.normal(size=(60, 2000)), _r.normal(size=60)
_h = honest_error(_N, _t, 10)
assert _h is not None, 'honest_error returns nothing yet'
assert _h > 0.95 * _t.var(), 'with pure noise, an honest result can not be better than the mean'
assert cv_error(_N, _t, top_columns(_N, _t, 10)) < 0.85 * _t.var(), 'and that is the trap'
_y = 3 * _X[:, 1] + 0.1 * _r.normal(size=400)
assert np.isclose(honest_error(_X, _y, 1), cv_error(_X, _y, [1])), 'if the choice is clear, both are the same'"""

write_chapter(MODULE, "ap-selection", SLUG, "Feature Selection", [
    ("feature selection", "Keeping only some of the columns and throwing out the rest."),
    ("filter method", "Gives each column a mark without any model, for example its correlation with the target."),
    ("mutual information", "How many bits of uncertainty about Y disappear on average if you know X. It sees relationships of any shape.", r"I(X; Y) = H(Y) - H(Y \mid X)"),
    ("wrapper method", "Tests combinations of columns with the model itself, for example with forward selection."),
    ("forward selection", "Start without any columns, and add the one that helps most in each round."),
    ("recursive feature elimination", "Start with all the columns, and throw out the least important one in each round (RFE)."),
    ("embedded method", "The selection happens while the model is learning, as with the lasso."),
    ("permutation importance", "How much worse does the finished model get if one column is shuffled?"),
    ("stability selection", "Repeat the selection with many random halves of the data, and count how often each column is chosen."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, """
**Bring order to the helper's notebook.** Eight columns, three of them important, one copy, and four that are nonsense.

1. `bins`, `mutual_information` and `drop_twins`: a filter that also sees curves, and gets rid of copies.
2. `cv_error` and `forward`: ask what each column brings *in addition*.
3. `permutation_importance` and `honest_error`: question a finished model, and choose without falling into the great trap.

Then read the output. *mild?* has a tiny correlation, but many bits. Forward selection takes it last, and the error hardly moves. Why can't a *linear* model use these bits? Look at what happens when its square is added as a new column. In the last line, compare the two numbers for pure noise: one of them promises that you can predict chance.""", STARTER, [
    ("A filter that sees curves", "Bits instead of correlation, and no copies.", M1), ("What does it bring in addition?", "Cross-validation and forward selection.", M2), ("Honest to the end", "Shuffle columns, and choose inside the folds.", M3)]))
