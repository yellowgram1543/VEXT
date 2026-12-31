"""
Deepens B4.1 Random Forests: a forest by hand, where the variance formula and the 37% come from, measured trees, importance.

Run from the repo root (needs scikit-learn):  python3 scripts/content/deepen/b4_1_forests.py
"""
from deepen_kit import *  # noqa: F403

import numpy as np
from sklearn.datasets import make_friedman1
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.tree import DecisionTreeRegressor

# ---------------------------------------------------------------------------
# A forest of three stumps by hand (the eight customers of B3.5)
# ---------------------------------------------------------------------------
ROWS = [(16, 30, 1), (18, 60, 1), (20, 20, 0), (22, 50, 1), (27, 40, 0), (30, 25, 0), (32, 65, 1), (35, 35, 0)]   # temperature, age, chai?
WHO = "ABCDEFGH"
NAME = {1: "chai", 0: "lassi"}


def stump(rows, f):
    """the best single question about feature f"""
    g = lambda r: 0 if not r else 2 * np.mean([x[2] for x in r]) * (1 - np.mean([x[2] for x in r]))
    v, best = sorted({r[f] for r in rows}), (9, None)
    for a, b in zip(v, v[1:]):
        t = (a + b) / 2
        L, R = [r for r in rows if r[f] <= t], [r for r in rows if r[f] > t]
        best = min(best, (round((len(L) * g(L) + len(R) * g(R)) / len(rows), 9), t))
    t = best[1]
    side = lambda s: int(np.mean([x[2] for x in s]) >= 0.5)
    return f, t, side([r for r in rows if r[f] <= t]), side([r for r in rows if r[f] > t])


BAGS = [("AABDEFFH", 1), ("BCCDEGHH", 0), ("ACEEFGGH", 1)]
TREES = [stump([ROWS[WHO.index(k)] for k in bag], f) for bag, f in BAGS]
say = lambda s, r: s[2] if r[s[0]] <= s[1] else s[3]
TABLE = [[f"tree {i + 1}", " ".join(bag), ["temperature", "age"][f] + f" ≤ {s[1]:g}?", f"{NAME[s[2]]} / {NAME[s[3]]}", " ".join(sorted(set(WHO) - set(bag)))] for i, ((bag, f), s) in enumerate(zip(BAGS, TREES))]
OOB = []
for k, row in zip(WHO, ROWS):
    votes = [say(s, row) for (bag, _), s in zip(BAGS, TREES) if k not in bag]
    if votes:
        OOB.append((k, votes, row[2]))
print(*TABLE, OOB, sep="\n")
NEW = (24, 55)
print("new", [NAME[say(s, NEW)] for s in TREES])

assert near(0.7 ** 5 + 5 * 0.7 ** 4 * 0.3 + 10 * 0.7 ** 3 * 0.3 ** 2, 0.837, 0.0005)
OUT = [[f"{n:,}", f"{(1 - 1 / n) ** n:.3f}"] for n in (2, 5, 10, 100, 10000)]
assert OUT[-1][1] == "0.368"

# ---------------------------------------------------------------------------
# Real experiments: measure variance and correlation of the trees (10 features, 5 of them useful)
# ---------------------------------------------------------------------------
Xt, truth = make_friedman1(300, noise=0, random_state=99)
FEAT = []
for m in (1, 3, 5, 10):
    trees = []
    for s in range(60):
        X, y = make_friedman1(200, noise=6, random_state=s)
        r = np.random.default_rng(s)
        draws = [r.integers(0, 200, 200) for _ in range(40)]
        trees.append([DecisionTreeRegressor(max_features=m, random_state=b).fit(X[i], y[i]).predict(Xt) for b, i in enumerate(draws)])
    trees = np.array(trees)
    var, F = trees.var(0).mean(), trees.mean(1)
    a, b = trees[:, :20].mean(1), trees[:, 20:].mean(1)       # two halves without common trees: their covariance is the one of two trees
    rho = ((a - a.mean(0)) * (b - b.mean(0))).mean() / var
    FEAT.append((m, var, rho, F.var(0).mean(), ((F.mean(0) - truth) ** 2).mean(), ((F - truth) ** 2).mean(), ((trees - truth) ** 2).mean()))
print("features", *np.round(FEAT, 3), sep="\n")
FT = [[f"{m} of 10", f"{e1:.0f}", f"{v:.0f}", f"{rho:.3f}", f"{fv:.1f}", f"{bias:.1f}", f"{e:.1f}"] for m, v, rho, fv, bias, e, e1 in FEAT]
assert all(x[2] < y[2] and x[4] > y[4] for x, y in zip(FEAT, FEAT[1:])) and min(FEAT, key=lambda f: f[5])[0] == 3


def weather(n, seed, twin):
    r = np.random.default_rng(seed)
    t, a, junk = r.uniform(15, 40, n), r.uniform(18, 80, n), r.integers(0, 10 ** 6, n)
    y = (r.random(n) < np.where((t > 24) & (a < 60), 0.9, 0.1)).astype(int)
    cols = [t, a, junk] + ([t * 1.8 + 32] if twin else [])
    return np.column_stack(cols), y


IMP = {}
for twin in (False, True):
    im, pe, inbag = [], [], []
    for s in range(10):
        X, y = weather(400, s, twin)
        X2, y2 = weather(1000, 100 + s, twin)
        f = RandomForestClassifier(100, random_state=s, n_jobs=-1).fit(X, y)
        im.append(f.feature_importances_)
        pe.append(permutation_importance(f, X2, y2, n_repeats=5, random_state=0).importances_mean)
        inbag.append((f.score(X, y), f.score(X2, y2)))
    IMP[twin] = np.mean(im, 0), np.mean(pe, 0)
    print("importance", twin, IMP[twin][0].round(2), IMP[twin][1].round(3), np.mean(inbag, 0).round(3))

CODE_FOREST = """import numpy as np
rng = np.random.default_rng(1)

def world(n):                                                 # ten features, only the first five matter
    X = rng.random((n, 10))
    y = 10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.5) ** 2 + 10 * X[:, 3] + 5 * X[:, 4]
    return X, y + rng.normal(size=n)

def grow(X, y, m):                                            # a tree without a limit, m random features per question
    if len(y) < 4 or np.ptp(y) == 0:
        return y.mean()
    best = (np.inf, None, None)
    for f in rng.choice(X.shape[1], m, replace=False):
        order = np.argsort(X[:, f])
        x, v = X[order, f], y[order]
        k = np.arange(1, len(v))
        s, q = np.cumsum(v)[:-1], np.cumsum(v ** 2)[:-1]
        error = q - s ** 2 / k + (v @ v - q) - (v.sum() - s) ** 2 / (len(v) - k)
        i = int(np.argmin(error))
        if error[i] < best[0]:
            best = (error[i], f, (x[i] + x[i + 1]) / 2)
    _, f, t = best
    left = X[:, f] <= t
    return f, t, grow(X[left], y[left], m), grow(X[~left], y[~left], m)

def predict(tree, X):
    if not isinstance(tree, tuple):
        return np.full(len(X), tree)
    f, t, a, b = tree
    return np.where(X[:, f] <= t, predict(a, X), predict(b, X))

X, y = world(300)
X_new, y_new = world(500)
print('features per question   one tree   forest of 40   out of the bag')
for m in (10, 3):
    total, count, alone, new = np.zeros(300), np.zeros(300), [], []
    for _ in range(40):
        draw = rng.integers(0, 300, 300)
        out = np.setdiff1d(np.arange(300), draw)
        tree = grow(X[draw], y[draw], m)
        total[out] += predict(tree, X[out])
        count[out] += 1
        new.append(predict(tree, X_new))
    alone = np.mean([(p - y_new) ** 2 for p in new])
    print(f'{m:>21} {alone:>10.1f} {np.mean((np.mean(new, axis=0) - y_new) ** 2):>14.1f} {np.mean((total / count - y) ** 2):>16.1f}')"""

CODE_WORK = """import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

data = load_breast_cancer()                                   # 569 samples of tissue, 30 measurements, benign or malignant
X, X_test, y, y_test = train_test_split(data.data, data.target, test_size=0.3, stratify=data.target, random_state=0)

one = DecisionTreeClassifier(random_state=0).fit(X, y)
forest = RandomForestClassifier(300, max_features='sqrt', min_samples_leaf=1, oob_score=True, random_state=0).fit(X, y)
extra = ExtraTreesClassifier(300, random_state=0).fit(X, y)
print(f'one tree {one.score(X_test, y_test):.1%}, random forest {forest.score(X_test, y_test):.1%}, extra trees {extra.score(X_test, y_test):.1%}')
print(f'out-of-bag estimate of the forest: {forest.oob_score_:.1%}  (no test data needed)')

result = permutation_importance(forest, X_test, y_test, n_repeats=10, random_state=0)
print('built-in importance, top 3 :', [str(data.feature_names[i]) for i in np.argsort(-forest.feature_importances_)[:3]])
print('largest loss by shuffling  :', f'{result.importances_mean.max():.3f}', ' -> each column has a twin that steps in')"""

c = Chapter("ensembles", "01-bagging-random-forests")
c.after("u-story", callout("u-map", "key-idea", "What this chapter is about", r"""
One tree is moody. Three hundred moody trees are one of the most reliable models there are. In five parts, you'll find out why:

1. **The crowd:** when many weak voices are stronger than one.
2. **Bagging:** many datasets out of one, and a small forest with a pencil.
3. **The random forest:** why it's worth making the single trees *worse*.
4. **Free test data:** out of the bag.
5. **Looking inside:** which features matter, and which knobs to turn.

You need decision trees (B3.5), and variance and correlation (A5.5, A5.6). A good place for a break is after part 3."""))
c.label({"u-crowd": "Part 1: Why a crowd can be smarter", "u-boot": "Part 2: Bagging, many datasets out of one", "u-rf": "Part 3: Random forest, forbid some of the questions", "u-oob": "Part 4: Free test data, out of the bag", "u-imp": "Part 5: Which features matter?"})
c.after("u-crowd", worked("u-we-five", "Five helpers, each right in 70% of the cases", [
    ("What's needed", r"The majority is right if 3, 4 or 5 of them are right. This is a binomial distribution (A5.3)."),
    ("All five", r"$0.7^5 = 0.168$."),
    ("Exactly four", r"5 ways to choose the one who's wrong: $5 \cdot 0.7^4 \cdot 0.3 = 0.360$."),
    ("Exactly three", r"$\binom53 = 10$ ways: $10 \cdot 0.7^3 \cdot 0.3^2 = 0.309$."),
    ("Together", r"$0.837$. One helper: 70%, three: 78.4%, five: 83.7%."),
    ("The same with 40%", r"One helper: 40%. Three: $0.4^3 + 3 \cdot 0.4^2 \cdot 0.6 = 35.2\%$. The crowd now agrees more and more firmly on the wrong answer.")],
    "Voting amplifies whatever is there: a bit of knowledge becomes a lot, and a bit of nonsense becomes a lot of nonsense."))
c.after("u-we",
    compare("u-table-hand", "A forest of three stumps for eight customers (A to H)", ["", "Drawn", "Best question", "Yes / no", "Never drawn"], TABLE),
    worked("u-we-forest", "Let this forest work", [
        ("The customers", r"The eight from B3.5, with temperature and age. Chai: A (16°, 30), B (18°, 60), D (22°, 50), G (32°, 65). Lassi: C (20°, 20), E (27°, 40), F (30°, 25), H (35°, 35)."),
        ("The first tree", rf"It has A and F twice, and has never seen C and G. We allow it only the age, and its best question is *{TABLE[0][2]}*"),
        ("The second tree", rf"Other customers, and only the temperature allowed: *{TABLE[1][2]}* A completely different cardboard."),
        ("A new customer: 24°, 55 years", "The three trees say *" + ", ".join(NAME[say(s, NEW)] for s in TREES) + r"*. The majority: **chai**."),
        ("Nobody was right about everything", r"Each stump makes mistakes on the eight customers. But they're *different* mistakes.")],
        "In reality, it's 300 deep trees instead of 3 stumps. But there's nothing in it that you haven't just done by hand."))
c.after("u-corr", worked("u-we-variance", "Where does this formula come from?", [
    ("The mean of B trees", r"Its variance is $\frac{1}{B^2}$ times the sum of *all* entries of the covariance matrix (A5.6)."),
    ("Count the entries", r"On the diagonal: $B$ times $\sigma^2$. Beside it: $B(B - 1)$ times $\rho\sigma^2$."),
    ("Put them together", r"$\frac{1}{B^2}\bigl( B\sigma^2 + B(B-1)\rho\sigma^2 \bigr) = \frac{\sigma^2}{B} + \rho\sigma^2 - \frac{\rho\sigma^2}{B}$."),
    ("Sort", r"$\rho\sigma^2 + \frac{1 - \rho}{B}\sigma^2$ ✓."),
    ("With numbers", r"$\sigma^2 = 10, \; \rho = 0.4, \; B = 20$: $4 + \frac{0.6}{20} \cdot 10 = 4.3$. With 2,000 trees: $4.003$. Buying 100 times as many trees brings almost nothing."),
    ("So where's the lever?", r"At $\rho$. If you halve it to $0.2$: $2 + 0.4 = 2.4$ with only 20 trees.")],
    "That's the entire reason for the random forest."))
c.after("u-rf",
    compare("u-table-feat", "Measured: 200 noisy examples, 10 features (5 useful), 40 trees, 60 repetitions", ["Features per question", "Error of one tree", "Its variance", "Correlation of two trees", "Variance of the forest", "Bias² of the forest", "Error of the forest"], FT),
    worked("u-we-feat", "Reading the table", [
        ("From bottom to top", rf"The fewer features a tree may choose from, the *less alike* two trees are: the correlation falls from ${FEAT[3][2]:.3f}$ to ${FEAT[0][2]:.3f}$."),
        ("The price", rf"Each single tree gets worse: its error rises from ${FEAT[3][6]:.0f}$ to ${FEAT[0][6]:.0f}$."),
        ("Check the formula", rf"All 10 features: $\rho\sigma^2 = {FEAT[3][2]:.3f} \cdot {FEAT[3][1]:.1f} = {FEAT[3][2] * FEAT[3][1]:.1f}$, plus $\frac{{1 - \rho}}{{40}}\sigma^2 = {(1 - FEAT[3][2]) / 40 * FEAT[3][1]:.1f}$. Together ${FEAT[3][2] * FEAT[3][1] + (1 - FEAT[3][2]) / 40 * FEAT[3][1]:.1f}$. Measured variance of the forest: ${FEAT[3][3]:.1f}$ ✓."),
        ("The best forest", rf"Not at the edge: with {min(FEAT, key=lambda f: f[5])[0]} features, the error is smallest (${min(f[5] for f in FEAT):.1f}$). With only 1, the trees become so blind that the *bias* grows (${FEAT[0][4]:.1f}$), and no averaging helps against that."),
        ("And above all", rf"Each forest is far better than its best single tree (${min(f[6] for f in FEAT):.0f}$).")],
        "So max_features is the one knob of a random forest that's really worth trying out."))
c.after("u-oob",
    compare("u-table-out", "How likely is it that an example is never drawn?", ["Number of examples N", "(1 − 1/N) to the power of N"], OUT),
    worked("u-we-oob", "Where do the 37% come from, and how do you count them?", [
        ("One draw", r"The chance of *not* drawing example 3: $1 - \frac1N$."),
        ("N draws", r"All independent: $(1 - \frac1N)^N$."),
        ("Large N", r"This goes towards $\frac1e = 0.368$ (A4.2). From 100 examples on, it's practically exact."),
        ("Our forest of three stumps", "Never drawn: " + "; ".join(f"tree {i + 1}: {t[4]}" for i, t in enumerate(TABLE)) + "."),
        ("The votes", ", ".join(f"{k}: {' and '.join(NAME[v] for v in vs)} (really {NAME[y]})" for k, vs, y in OOB) + "."),
        ("The catch", r"With 3 trees, some customers have no vote at all, and others only one. With 300 trees, everybody has about 110.")],
        "Only the trees that haven't seen a customer may judge them. That's why the estimate is honest."))
c.after("u-imp",
    worked("u-we-perm", "Permutation importance by hand", [
        ("The model", r"*Lassi if it's warmer than 24°.* Five test customers with 30°, 20°, 28°, 18°, 35°. Truth: lassi, chai, lassi, chai, lassi. All right: 100%."),
        ("Shuffle the temperature", r"The five numbers stay the same, but they change places: 18°, 30°, 28°, 35°, 20°."),
        ("Predict again", r"Chai, lassi, lassi, lassi, chai. Right: only the third one. 20%."),
        ("The importance", r"$100\% - 20\% = 80$ points. (Repeat it with other shuffles, and take the mean.)"),
        ("Shuffle the income", r"It isn't in the rule. Nothing changes: importance 0.")],
        "Nothing is trained again. You only take away the information from the finished model, and see how much it suffers."),
    compare("u-table-twin", "Three columns, then the temperature a second time in Fahrenheit", ["Importance", "temperature", "age", "random number", "temperature in °F"], [
        ["built-in, 3 columns"] + [f"{v:.2f}" for v in IMP[False][0]] + ["–"], ["by shuffling, 3 columns"] + [f"{v:.2f}" for v in IMP[False][1]] + ["–"],
        ["built-in, with the twin"] + [f"{v:.2f}" for v in IMP[True][0]], ["by shuffling, with the twin"] + [f"{v:.2f}" for v in IMP[True][1]]]),
    worked("u-we-twin", "Two lessons from this table", [
        ("The random number", rf"The built-in importance gives it ${IMP[False][0][2]:.2f}$, although it's pure chance. By shuffling: ${abs(IMP[False][1][2]):.2f}$. The second one is right."),
        ("The twin", rf"Now the temperature is there twice. By shuffling, it falls from ${IMP[False][1][0]:.2f}$ to ${IMP[True][1][0]:.2f}$, because the forest can fall back on the other column."),
        ("So how do you ask correctly?", r"First find groups of columns that belong together (correlation, A5.6), and then shuffle each *group* together."),
        ("And never forget", r"Both only tell you what *the model uses*. Neither says what would happen if you changed the feature in the real world.")],
        "Before you tell your boss that a feature is unimportant, look for its twin."),
    compare("u-table-knobs", "The knobs of a forest, in the order in which they're worth your time", ["Knob", "What it does", "Where to start"], [
        ["`n_estimators`", "more trees: calmer, never worse, only slower", "300, and more if the result still wobbles"], ["`max_features`", "fewer: trees differ more, but are blinder", "try √d, d/3 and d"], ["`min_samples_leaf`", "larger: calmer leaves, better probabilities", "1, then 3, 5, 10, 20"], ["`class_weight`", "rare classes count for more", "balanced, if one class is rare (B6.4)"], ["`n_jobs`", "trees grow at the same time on all cores", "−1: use them all"]]))
c.after("r-code-bag", runnable("r-code-forest", "A complete random forest for numbers, from scratch", CODE_FOREST),
        runnable("r-code-work", "The way you'd do it at work: scikit-learn", CODE_WORK, ("numpy", "scikit-learn")))
c.practices([
    ("help", r"Your random forest has 98% in training, 81% out of the bag, and 64% in the first month of live use. Explain each of the three numbers. What's probably wrong, and how do you check it?",
     r"""**98% in training** says nothing. Each tree has seen 63% of the examples, and knows them by heart.

**81% out of the bag** is an honest estimate for *new rows from the same pot*: the same time, the same customers, the same way of measuring.

**64% live** means: the new rows don't come from the same pot. The step from 98 to 81 is normal, but not the one from 81 to 64. Overfitting isn't the explanation; the OOB error has already accounted for that!

**What to check, in this order:**

1. **Groups.** Are there several rows per customer? Then the tree that hasn't seen row 17 has seen row 18 of the same person. Calculate it again with a split by customers (B1.7).
2. **Time.** Train up to September, and test on October. If you get around 64%, the world has changed (drift, B7.6), or it was never so good.
3. **A leak.** Is there a column that's only filled in *after* the event? Look at the most important feature. If it's suspiciously strong, ask when it's entered.
4. **Skew.** Take 100 live customers, and calculate their features with the training code. Are the numbers the same (B7.7)?

**The lesson:** the out-of-bag error replaces a *random* validation set. If a random split is the wrong test, then so is OOB."""),
    ("help", r"**An open problem. There's no recipe this time.** An insurance company for small farmers pays when a harvest fails. After each storm, 20,000 claims arrive, and 30 inspectors can visit only 1,500 farms per week. You have satellite pictures turned into 80 numbers per field, the weather, the history of each farm, and the results of 12,000 earlier visits (damage in percent). Use a random forest to decide who's visited first. What does the forest predict? What do you do with the claims it's sure about? How do you treat farmers fairly, and how do you notice that the forest is wrong?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. What's predicted?** The damage in percent: a regression forest. But for the decision, you also need to know *how sure* it is. A forest gives you that nearly for free: look at the spread of the 300 trees. If all say 70 to 80%, that's clear. If they say anything from 5 to 95%, nobody knows. (Better still: quantiles of the values in the leaves, a *quantile forest*.)

**2. Three piles instead of one ranking.**

- *Clearly large damage, and all the trees agree:* pay at once, without a visit. For a farmer who's lost everything, money in 3 days is worth more than exact money in 8 weeks.
- *Unclear:* that's where the inspectors go. This is where a visit changes the most.
- *Clearly no damage:* don't simply refuse! Send a photo request, or visit a sample.

**3. The 12,000 visits aren't a random sample.** Earlier, inspectors went where it was suspicious or easy to reach. For remote villages, the forest is guessing. So each week, give 100 of the 1,500 visits away *by lot*. They cost something, but without them, you'll never know how good the forest really is.

**4. Testing.** Split by *storms* and districts, not by fields: neighbouring fields are nearly twins. The question is: train with storms 1 to 7, and how good is it for storm 8? A forest can't predict damage it's never seen (it can't extrapolate). After the first flood of the century, all its numbers are worthless.

**5. Fairness.** Compare the errors for small and large farms, and per district. Small fields are only a few pixels in the satellite picture, so the forest is worse for them. Don't let that become *less money*: lower the threshold for a visit there.

**6. Every refusal needs a person and a reason,** and an easy way to object. *Permutation importance* doesn't explain an individual case. Better: show three similar fields that were visited, and what was found there.

**7. Cheating.** As soon as people know what the forest looks at, some will adapt. The 100 visits by lot help here, too.

Points 3 and 4 decide whether the number on your slide means anything."""),
], keep=3)
c.maths([
    (r"Five independent models are each right in 80% of the cases. How often are *exactly four* of them right? (2 decimals)", "0.41", 0.005, r"$5 \cdot 0.8^4 \cdot 0.2$"),
    (r"The trees have $\sigma^2 = 6$ and $\rho = 0.3$. What's the variance of the mean of 21 trees?", "2", 0.001, r"$0.3 \cdot 6 + \frac{0.7}{21} \cdot 6$"),
    (r"A dataset has 4 examples. How likely is it that the first one isn't in a bootstrap sample? (3 decimals)", "0.316", 0.001, r"$0.75^4$"),
    (r"A model has an accuracy of 91%. After shuffling the column *age* three times: 84%, 86%, 82%. What's its permutation importance, in percentage points?", "7", 0.001, "91 minus the mean of the three."),
], keep=5)
c.coding([
    ("Write `importance(model, rows, truth, column, new_order)`: the permutation importance of one column. `model` is a function that takes a row (a list) and returns a class. `new_order` is a list of positions: row `i` gets the value of row `new_order[i]` in this column. Return the accuracy before minus the accuracy afterwards, rounded to 3 decimals. Don't change `rows`!",
     "def importance(model, rows, truth, column, new_order):\n    # TODO\n    pass\n\nwarm = lambda row: 'lassi' if row[0] > 24 else 'chai'\nprint(importance(warm, [[30, 5], [20, 6], [28, 7]], ['lassi', 'chai', 'lassi'], 0, [1, 0, 2]))",
     "def importance(model, rows, truth, column, new_order):\n    def accuracy(table):\n        return sum(model(r) == t for r, t in zip(table, truth)) / len(truth)\n    shuffled = [list(r) for r in rows]\n    for i, j in enumerate(new_order):\n        shuffled[i][column] = rows[j][column]\n    return round(accuracy(rows) - accuracy(shuffled), 3)\n\nwarm = lambda row: 'lassi' if row[0] > 24 else 'chai'\nprint(importance(warm, [[30, 5], [20, 6], [28, 7]], ['lassi', 'chai', 'lassi'], 0, [1, 0, 2]))",
     "_w = lambda row: 'lassi' if row[0] > 24 else 'chai'\n_r = [[30, 5], [20, 6], [28, 7]]\n_t = ['lassi', 'chai', 'lassi']\nassert importance(_w, _r, _t, 0, [1, 0, 2]) is not None, 'nothing is returned yet'\nassert importance(_w, _r, _t, 0, [1, 0, 2]) == 0.667\nassert _r == [[30, 5], [20, 6], [28, 7]], 'do not change the rows'\nassert importance(_w, _r, _t, 1, [2, 0, 1]) == 0, 'this column is not used'\nassert importance(_w, _r, _t, 0, [2, 1, 0]) == 0\nassert importance(_w, _r, ['chai', 'lassi', 'lassi'], 0, [1, 0, 2]) == -0.667, 'by chance, it can also get better'",
     ["Make a copy of each row first: `[list(r) for r in rows]`.", "Take the new values from the ORIGINAL rows, not from the ones already changed."]),
], keep=2)
c.save()
