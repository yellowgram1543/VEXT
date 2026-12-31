"""
Deepens B6.5 Hyperparameter Tuning: halving, expected improvement and TPE by hand, three searches measured, which knobs for which model.

Run from the repo root (needs scikit-learn and scipy):  python3 scripts/content/deepen/b6_5_tuning.py
"""
from deepen_kit import *  # noqa: F403

import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

ei = lambda best, m, s: (best - m) * norm.cdf((best - m) / s) + s * norm.pdf((best - m) / s)
assert near(ei(5, 4.8, 0.1), 0.201, 0.001) and near(ei(5, 5.2, 1), 0.307, 0.001) and near(ei(5, 5.5, 0.2), 0.0004, 0.0002)
assert near((3 / 4) / (2 / 12), 4.5) and near((1 / 4) / (4 / 12), 0.75)
assert 27 * 1 + 9 * 3 + 3 * 9 + 1 * 27 == 108 and 27 * 27 == 729


# ---------------------------------------------------------------------------
# Real experiment: four knobs, two of them matter a lot, and every measurement wobbles
# ---------------------------------------------------------------------------
def error(u):
    a, b, c, d = u.T
    return 20 + 30 * (a - 0.72) ** 2 + 12 * (b - 0.25 - 0.4 * (a - 0.7)) ** 2 + (c - 0.5) ** 2 + 0.3 * (d - 0.3) ** 2


def search(kind, seed, n=40):
    r = np.random.default_rng(seed)
    measure = lambda u: error(u) + 0.15 * r.normal(size=len(u))
    if kind == "grid":
        U = np.array(np.meshgrid(*[[0.17, 0.5, 0.83]] * 4)).reshape(4, -1).T
        r.shuffle(U)
        U = U[:n]
        y = measure(U)
    elif kind == "random":
        U = r.random((n, 4))
        y = measure(U)
    else:
        U = r.random((8, 4))
        y = measure(U)
        while len(U) < n:
            k = ConstantKernel(1.0) * Matern(0.5 * np.ones(4), (0.05, 20), nu=2.5) + WhiteKernel(0.05, (1e-4, 1))
            g = GaussianProcessRegressor(k, normalize_y=True, random_state=0).fit(U, y)
            T = np.r_[r.random((1500, 4)), np.clip(U[y.argmin()] + 0.08 * r.normal(size=(300, 4)), 0, 1)]
            x = T[ei(y.min(), *g.predict(T, return_std=True)).argmax()][None]
            U, y = np.r_[U, x], np.r_[y, measure(x)]
    return [error(U[:k][y[:k].argmin()][None])[0] - 20 for k in (10, 20, 40)]


S = {k: np.mean([search(k, s) for s in range(20)], 0) for k in ("grid", "random", "model")}
print(S)
assert S["model"][2] < S["random"][2] < S["grid"][2] and S["model"][1] < S["random"][2]

CODE_BO = """import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from scipy.stats import norm
rng = np.random.default_rng(1)

def train(x):                                                 # pretend this takes an hour: error for the learning rate 10 ** x
    return 3 + 2.0 * (x + 1.3) ** 2 - 0.9 * np.exp(-(x + 3.2) ** 2 / 0.1) + 0.03 * rng.normal()

places = np.linspace(-4, 0, 401)
X = [-3.8, -2.0, -0.2]                                        # three first tries
Y = [train(x) for x in X]
model = GaussianProcessRegressor(1.0 * RBF(0.6, (0.2, 2)) + WhiteKernel(0.01, (1e-4, 0.1)), normalize_y=True, random_state=0)
print('try   learning rate   expected   +- unsure   measured')
for k in range(4, 13):
    model.fit(np.array(X)[:, None], Y)                        # 1. what do I believe, and how sure am I?
    m, s = model.predict(places[:, None], return_std=True)
    z = (min(Y) - m) / s
    hope = (min(Y) - m) * norm.cdf(z) + s * norm.pdf(z)       # 2. expected improvement
    i = int(np.argmax(hope))                                  # 3. go where the hope is greatest
    X.append(float(places[i])); Y.append(train(places[i]))
    print(f'{k:>3} {10 ** X[-1]:>15.4f} {m[i]:>10.2f} {s[i]:>11.2f} {Y[-1]:>10.2f}')
print(f'best: learning rate {10 ** X[int(np.argmin(Y))]:.3f} with the error {min(Y):.2f} (the lowest possible is about 3.00)')"""

CODE_WORK = """import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.datasets import load_diabetes
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_diabetes(return_X_y=True)
X, X_test, y, y_test = train_test_split(X, y, test_size=0.3, random_state=0)
folds = KFold(5, shuffle=True, random_state=0)
score = lambda m: -cross_val_score(m, X, y, cv=folds, scoring='neg_mean_absolute_error').mean()

simple = make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 3, 20)))     # 1. what does the simplest model achieve?
default = GradientBoostingRegressor(random_state=0)                           # 2. what do the default values achieve?
spaces = {'learning_rate': loguniform(0.005, 0.3), 'n_estimators': randint(50, 400), 'max_depth': randint(1, 6),
          'min_samples_leaf': randint(1, 40), 'subsample': uniform(0.5, 0.5)}
search = RandomizedSearchCV(default, spaces, n_iter=30, cv=folds, scoring='neg_mean_absolute_error', random_state=0).fit(X, y)      # 3. roll the dice
print('                        cross-validation   test')
for name, m, s in (('ridge', simple, score(simple)), ('boosting, default', default, score(default)), ('boosting, 30 tries', search.best_estimator_, -search.best_score_)):
    print(f'{name:<24} {s:>15.1f} {np.abs(m.fit(X, y).predict(X_test) - y_test).mean():>6.1f}')

r = search.cv_results_                                        # 4. learn from ALL the tries, not only from the winner
best = np.argsort(r['rank_test_score'])[:8]
print('the 8 best tries: depth', sorted(int(r['param_max_depth'][i]) for i in best), '| learning rate', sorted(round(float(r['param_learning_rate'][i]), 3) for i in best))"""

c = Chapter("practical-ml", "05-hyperparameter-tuning")
c.after("u-story", callout("u-map", "key-idea", "What this chapter is about", r"""
Turning knobs is the part of the work that eats the most computing time, and often brings the least. Five parts, so that you spend it well:

1. **Which knobs are there,** and which ones are worth your time?
2. **Grid and dice.**
3. **Smarter searches:** halving, and a model that learns from all the previous tries.
4. **Luck:** why the best score lies, and how to report an honest one.
5. **A plan** that you can use tomorrow.

You need cross-validation (B1.7). For part 3, the normal distribution (A5.7). A good place for a break is after part 3."""))
c.label({"u-idea": "Part 1: Learned or chosen?", "u-grid": "Part 2: Grid search, try everything", "u-luck": "Part 4: The best result is also the luckiest"})
c.after("u-idea", compare("u-table-knobs", "The knobs that are worth turning, the most important one first", ["Model", "Turn this", "Usual range", "Leave alone at first"], [
    ["ridge, lasso", "the penalty λ", "0.001 to 1,000, log", "everything else"], ["logistic regression", "C (= 1/λ)", "0.001 to 100, log", "the solver"], ["kNN", "k, then the distance", "1 to 50", "the search method"], ["SVM with RBF", "C and γ together", "both log, 5 powers of ten", "the tolerance"],
    ["random forest", "max_features, min_samples_leaf", "√d to d, 1 to 20", "the number of trees: simply 300 or more"], ["gradient boosting", "learning rate, with early stopping; then depth", "0.01 to 0.3 log, 2 to 8", "at least 4 others"], ["neural network", "learning rate", "0.00001 to 0.1, log", "the exact number of neurons"]]))
c.after("u-log",
    callout("u-smart", "definition", "Part 3: Learn from the tries you've already made", r"""
Random search has a bad memory: the 40th try knows nothing about the 39 before it. Two ideas use what's already been learned.

**[[Successive halving]]: throw out losers early.** Give many settings a *small* budget (little data, or few rounds). Keep the best third, and give them three times the budget. And so on. Bad settings nearly always show themselves early.

**[[Bayesian optimization]]: a map of the hills.** After each training, a second, tiny model estimates two things for *every* place:

- Which error do I *expect* there?
- How *uncertain* am I?

The next try goes where the hope is greatest: either because it looks good there, or because nobody's been there yet. (Exploit and explore, as in everyday life: your favourite restaurant or the new one?)

The usual measure for this hope is the **[[expected improvement]]**: *by how much will I beat my present best on average, if I count everything that isn't better as 0?*"""),
    worked("u-we-halving", "Halving with 27 settings", [
        ("Round 1", r"27 settings with the budget 1 each (say, 1,000 rows). Cost: 27."),
        ("Round 2", r"The best 9, with the budget 3. Cost: 27."),
        ("Round 3", r"The best 3, with the budget 9. Cost: 27."),
        ("Round 4", r"The winner, with the full budget of 27. Cost: 27."),
        ("Together", r"$108$, instead of $27 \cdot 27 = 729$. Nearly seven times as cheap!"),
        ("The danger", r"A low learning rate starts slowly and wins in the end. It gets thrown out in round 1. *Hyperband* therefore runs several versions at the same time, some of them with a more generous start.")],
        "Every round costs the same. That's no coincidence: a third of the settings, three times the budget."),
    worked("u-we-ei", "Expected improvement, calculated", [
        ("Our best error so far", r"$5.0$. Smaller is better. Two candidates for the next try."),
        ("Candidate A: safe", r"Expected $4.8$, uncertainty $0.1$. It's nearly always better than 5.0, but only by about $0.2$. Expected improvement: $0.20$."),
        ("Candidate B: adventurous", r"Expected $5.2$, so *worse*! But the uncertainty is $1.0$. In 42% of the cases, it's still better than 5.0, and then often by a lot. Expected improvement: $0.31$."),
        ("Decision", r"B. Even though the mean says it's worse."),
        ("The formula", r"With $z = \frac{\text{best} - \mu}{\sigma}$: $\;\text{EI} = (\text{best} - \mu)\,\Phi(z) + \sigma\,\varphi(z)$. For B: $z = -0.2$, so $-0.2 \cdot 0.42 + 1 \cdot 0.39 = 0.31$ ✓."),
        ("Candidate C", r"Expected $5.5$, uncertainty $0.2$: practically $0$. We know that it's bad there, so nobody goes there again.")],
        "A bad result isn't a wasted try. It crosses out an area."),
    worked("u-we-tpe", "The way Optuna does it: compare good and bad tries", [
        ("16 tries behind us", r"We sort them by error: the best 4 are *good*, and the other 12 *bad*."),
        ("Where were the learning rates?", r"*Good:* 0 low, 3 medium, 1 high. *Bad:* 6 low, 2 medium, 4 high."),
        ("The ratio of the shares", r"Medium: $\frac{3/4}{2/12} = 4.5$. High: $\frac{1/4}{4/12} = 0.75$. Low: $0$."),
        ("The next try", r"Draw where the ratio is large: medium. (Smooth curves instead of three boxes, and never exactly 0, so that no area dies out completely.)"),
        ("Why is this popular?", r"It also works with *categories* and with knobs that only exist sometimes (*the depth only matters if the model is a tree*).")],
        "This method is called TPE (tree-structured Parzen estimator). It's the default in the library Optuna."),
    compare("u-table-search", "Four knobs, noisy measurements: how far is the winner from the best possible error? (20 repetitions)", ["Search", "after 10 tries", "after 20", "after 40"], [["grid with 3 values each"] + [f"{v:.2f}" for v in S["grid"]], ["random"] + [f"{v:.2f}" for v in S["random"]], ["Bayesian (expected improvement)"] + [f"{v:.2f}" for v in S["model"]]]),
    worked("u-we-search", "Reading the table", [
        ("The dice beat the grid", rf"${S['random'][2]:.2f}$ against ${S['grid'][2]:.2f}$. The grid only knows three values of the most important knob, and the best one lies between two of them."),
        ("The Bayesian search", rf"After 20 tries (${S['model'][1]:.2f}$), it's better than random search after 40 (${S['random'][2]:.2f}$)."),
        ("When is it worth it?", r"If *one* training takes an hour. If it takes a second, simply roll the dice 500 times: that needs no extra library and runs on all cores at the same time."),
        ("How large is the difference really?", r"All this is about tenths. A missing feature or 10% wrong labels often cost ten times as much.")],
        "Compare the methods by the number of trainings, not by the number of steps. That's what you pay for."),
    callout("u-optuna", "note", "What it looks like with Optuna", r"""
```python
import optuna

def objective(trial):
    model = HistGradientBoostingRegressor(
        learning_rate=trial.suggest_float("lr", 0.01, 0.3, log=True),
        max_depth=trial.suggest_int("depth", 2, 8),
        l2_regularization=trial.suggest_float("l2", 1e-3, 10, log=True))
    return -cross_val_score(model, X, y, cv=5, scoring="neg_mean_absolute_error").mean()

study = optuna.create_study()
study.optimize(objective, n_trials=60)
print(study.best_params)
```

You only write down *what* may be turned. The library decides where to go next, and can stop hopeless tries early (*pruning*)."""))
c.after("u-table",
    callout("u-plan", "key-idea", "Part 5: A plan for tomorrow", r"""
1. **The simplest model first.** Ridge or logistic regression, one knob, one minute. That's the bar.
2. **Your real model with default values.** Is it clearly better? If not, look at the data, not at the knobs.
3. **Fix the folds and the metric.** Write down how much the score wobbles if only the random seed changes. Improvements smaller than this don't count.
4. **30 to 60 random tries** with wide ranges on a log scale, for the 2 to 4 most important knobs.
5. **Look at the best ten, not only at the winner.** Do they all have a high learning rate? Is the winner at the edge? Then shift the range.
6. **A second round** in the smaller range, perhaps Bayesian.
7. **Stop** when a round brings less than the wobbling. Test once, and write down everything."""),
    worked("u-we-top", "Read the result like a detective", [
        ("The best five of 40 tries", r"Learning rate: $0.03, \; 0.05, \; 0.04, \; 0.03, \; 0.06$. Depth: $2, \; 7, \; 4, \; 3, \; 6$. Errors: $4.10$ to $4.13$."),
        ("The learning rate", r"All between 0.03 and 0.06, although 0.001 to 1 was allowed. This knob *matters*, and we've found its place."),
        ("The depth", r"Anything from 2 to 7. It hardly matters. Take the smallest: simpler, faster, less overfitting."),
        ("The errors", r"$4.10$ or $4.13$: with a wobble of $0.05$, that's a tie. The *winner* isn't special."),
        ("The next step", r"Stop turning. You're on a flat plateau, and that's good news: small changes won't break anything.")],
        "A winner that stands alone, with bad neighbours all around, is probably luck."))
c.after("r-code-grid", runnable("r-code-bo", "Bayesian optimization in 25 lines", CODE_BO, ("numpy", "scipy", "scikit-learn")))
c.after("r-code-luck", runnable("r-code-work", "The way you'd do it at work: bar, default, dice, then look closely", CODE_WORK, ("numpy", "scipy", "scikit-learn")))
c.practices([
    ("calculator", r"After 5 tries, your best error is $8.0$. A model gives you for three places (expected error, uncertainty): $P = (7.9, \; 0.1), \; Q = (8.5, \; 1.0), \; R = (8.0, \; 0.5)$. Calculate the expected improvement of all three. (Use $\Phi(1) = 0.841, \varphi(1) = 0.242$; $\Phi(-0.5) = 0.309, \varphi(-0.5) = 0.352$; $\Phi(0) = 0.5, \varphi(0) = 0.399$.) Where do you go next? And where would you go if it were your *last* try, and you had to use its result afterwards?",
     r"""**P:** $z = \frac{8 - 7.9}{0.1} = 1$. $\text{EI} = 0.1 \cdot 0.841 + 0.1 \cdot 0.242 = 0.108$.

**Q:** $z = \frac{8 - 8.5}{1} = -0.5$. $\text{EI} = -0.5 \cdot 0.309 + 1 \cdot 0.352 = 0.198$.

**R:** $z = 0$. $\text{EI} = 0 + 0.5 \cdot 0.399 = 0.200$.

**The next try:** R, a hair ahead of Q. P, with the best expected value, is far behind: there's hardly anything to gain there.

**The last try, and you have to use the result:** now a bad outcome hurts, because you can no longer fall back on the 8.0. Then the expected error alone counts: P with $7.9$.

But in most cases, it isn't like that. If the last try turns out badly, you simply take the old setting with 8.0. Then the expected improvement is still the right measure, and R stays the best choice.

**The lesson:** uncertainty is valuable as long as you're allowed to throw bad results away. That's why you should be bold at the beginning of a search."""),
    ("help", r"**An open problem. There's no recipe this time.** You're to improve a model that predicts for 200 greenhouses how much to water tomorrow. One training takes 40 minutes. You've got one computer and two weeks. The model has 11 knobs. Your boss would like *\"the optimum\"*. At present, the mean error is 0.9 litres per m², and the sensors themselves are only accurate to about 0.5 litres. How do you spend the two weeks? What do you tell your boss, and when do you stop?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. How much is there to win at all?** The sensors have an error of 0.5. No model can get below about that. So between 0.9 and perhaps 0.55, there's room of 0.35. How much of this can knobs bring? From experience, 0.02 to 0.08. *That's the first sentence to the boss.*

**2. The budget.** 14 days × 24 hours × 60 minutes = 20,160 minutes, so about 500 trainings. With 5 folds, that's only 100 settings. For 11 knobs, that's little. So:

- *Make the training cheaper.* Does a quarter of the data give the same *order* of the settings? Try it with 10 settings. If so: 10 minutes instead of 40.
- *Fewer knobs.* 3 or 4 really matter. Which ones? After 30 random tries, you can see it: draw the error against each knob.

**3. The first week isn't for knobs.** Rather for:

- *Where are the errors?* Sort the 200 greenhouses by error. I'd bet that 15 of them cause half of it. Broken sensors? Another plant? A leak? Repairing one valve beats every Bayesian optimization.
- *New columns:* the weather forecast, the age of the plants, yesterday's error.
- *The right test:* train on the past, test on the following weeks. And whole greenhouses held back, if new ones are to be added.

**4. The second week:** 30 random tries over one night. Look at them. A second round with 30 tries (Bayesian, because each one is expensive) in the smaller range. Early stopping for the number of rounds.

**5. When do I stop?** Train the present best model 5 times with different random seeds. If the error wobbles by 0.01, then an improvement of 0.005 is nothing. If the last 20 tries brought less than 0.01: stop. The computer may be bored.

**6. What do I tell the boss?** *\"There's no optimum that we could find, and we don't need one. In two weeks, we got from 0.90 to 0.74. 0.12 of it came from 9 repaired sensors and the weather forecast, and 0.04 from the settings. The rest is mostly the inaccuracy of the sensors. If you want more, buy better ones, and not a larger computer.\"*

**7. And the question that nobody has asked:** is 0.1 litres more accurate worth anything at all? How do the plants react to 10% too much or too little water? Perhaps the mean error has long been good enough, and what matters are the 5 days a year with an error of 6 litres.

Points 1 and 3 decide. Turning knobs is so tempting because it feels like work, and the computer does it alone."""),
], keep=3)
c.maths([
    (r"Successive halving starts with 81 settings and keeps a third each time, with three times the budget. The first budget is 1. What does the *whole* thing cost (rounds with 81, 27, 9, 3 and 1 settings)?", "405", 0.001, r"$5 \cdot 81$"),
    (r"The best error so far is 10. A candidate has the expected value 10 and the uncertainty 2. What's its expected improvement? ($\varphi(0) = 0.399$; 2 decimals)", "0.80", 0.005, r"$2 \cdot 0.399$"),
    (r"TPE: of the 5 good tries, 4 have a depth below 4. Of the 20 bad ones, 5 do. What's the ratio of the shares?", "3.2", 0.001, r"$\frac{4/5}{5/20}$"),
    (r"A training takes 6 minutes. A random search with 20 settings and 5 folds runs on 4 cores at the same time. How many hours does it take (without the final training)?", "2.5", 0.001, r"$\frac{100 \cdot 6}{4 \cdot 60}$"),
], keep=5)
c.coding([
    ("Write `next_box(tries, good)`: the idea of TPE with boxes. `tries` is a list of tuples `(box, error)`. The `good` tries with the smallest errors are the good ones, and all the others are bad. For every box, calculate `(share among the good + 0.01) / (share among the bad + 0.01)`. Return the box with the largest ratio.",
     "def next_box(tries, good):\n    # TODO\n    pass\n\nprint(next_box([('low', 9), ('low', 8), ('mid', 3), ('mid', 4), ('high', 5), ('high', 7), ('mid', 6)], 3))",
     "def next_box(tries, good):\n    ranked = [box for box, _ in sorted(tries, key=lambda t: t[1])]\n    best, rest = ranked[:good], ranked[good:]\n    ratio = lambda b: (best.count(b) / len(best) + 0.01) / (rest.count(b) / len(rest) + 0.01)\n    return max(sorted(set(ranked)), key=ratio)\n\nprint(next_box([('low', 9), ('low', 8), ('mid', 3), ('mid', 4), ('high', 5), ('high', 7), ('mid', 6)], 3))",
     "_t = [('low', 9), ('low', 8), ('mid', 3), ('mid', 4), ('high', 5), ('high', 7), ('mid', 6)]\nassert next_box(_t, 3) is not None, 'nothing is returned yet'\nassert next_box(_t, 3) == 'mid'\nassert next_box([('a', 1), ('a', 9), ('a', 9), ('a', 9), ('b', 2), ('b', 8)], 2) == 'b', 'the share counts, not the number: a is much more frequent among the bad ones'\nassert next_box([('x', 5), ('y', 1), ('x', 6), ('x', 7)], 1) == 'y'",
     ["Sort by error, and split after `good`.", "For each box: the share among the good divided by the share among the bad (both plus 0.01)."]),
], keep=2)
c.glossary(("Successive halving", "Starts with many settings and a small budget, throws out the worst ones in each round, and gives the rest more."),
           ("Bayesian optimization", "A small model estimates for every setting which error to expect and how uncertain that is, and so chooses the next try."),
           ("expected improvement", "By how much a try will beat the present best on average, if everything that isn't better counts as 0."))
d = c.block("u-deeper")
a, b = d["content"].find("**Successive halving.**"), d["content"].find("**Bayesian optimization.**")
if a >= 0 and b > a:
    rest = d["content"][b:]
    nxt = rest.find("\n\n**", 5)
    d["content"] = (rest[nxt:].strip() if nxt > 0 else "") + r"""

**The model behind it: a Gaussian process.** It assumes that similar settings have similar errors. How similar is determined by a kernel (B3.4). From this follows a normal distribution for every untested place: near the known points narrow, far away wide. For $n$ tries, it costs about $n^3$ steps: negligible for 200 tries, and hopeless for 100,000.

**Settings with several goals.** Accurate *and* fast? Then there's no single winner, but a *Pareto front*: all the settings that nobody beats in both respects. Show them to your team, and let them choose.

**Large language models** are far too expensive to be tuned directly. Instead, one tunes small versions, and transfers the settings by rules (*scaling laws*, *µP*) to the large one."""
    d["title"] = "What's behind it, and several goals"
s = c.block("u-summary")["data"]["points"]
for p in ("Halving throws out losers early. Bayesian optimization goes where the expected improvement is greatest.", "Look at the best ten tries, not only at the winner. Stop when the gain is smaller than the wobbling."):
    if p not in s:
        s.append(p)
c.save()
