"""
Deepens B2.4 Ridge & Lasso: why weights explode, the proof of the exact zeros, coordinate descent by hand, two worlds measured.

Run from the repo root (needs scikit-learn):  python3 scripts/content/deepen/b2_4_ridge_lasso.py
"""
from deepen_kit import *  # noqa: F403

import numpy as np
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, RidgeCV

T = np.array([[1, 1], [2, 2], [3, 3.1]])
ls = lambda y, lam=0: np.linalg.solve(T.T @ T + lam * np.eye(2), T.T @ np.array(y))
assert np.allclose(ls([2, 4, 6]), [2, 0]) and np.allclose(ls([2, 4, 5.7]), [5, -3])
R1, R2 = ls([2, 4, 6], 0.5), ls([2, 4, 5.7], 0.5)
print("twins, ridge", R1.round(3), R2.round(3))
w1 = w2 = 0
ROUNDS = []
for k in range(4):
    w1 = (10 - 2 * w2 - 2) / 4
    w2 = (8 - 2 * w1 - 2) / 4
    ROUNDS.append((w1, w2))
assert ROUNDS[:2] == [(2, 0.5), (1.75, 0.625)] and near(ROUNDS[3][0], 1.667, 0.01) and np.allclose(np.linalg.solve([[4, 2], [2, 4]], [8, 6]), [5 / 3, 2 / 3])

# ---------------------------------------------------------------------------
# Real experiment: two worlds, 60 examples and 200 features
# ---------------------------------------------------------------------------


def world(kind, n, seed):
    r = np.random.default_rng(seed)
    w = np.zeros(200)
    if kind == "few":
        w[:5] = [3, -3, 2, -2, 2]
    else:
        w[:] = np.random.default_rng(5).normal(0, 5 / 200 ** 0.5, 200)
    common = r.normal(size=(n, 10))                              # features come in groups of 20 that resemble each other
    X = 0.6 * common[:, np.arange(200) % 10] + 0.8 * r.normal(size=(n, 200))
    return X, X @ w + r.normal(0, 2, n), w


RES = {}
for kind in ("few", "many"):
    rows = []
    for s in range(20):
        X, y, w = world(kind, 60, s)
        Xt, yt, _ = world(kind, 2000, 500 + s)
        grid = np.logspace(-2.5, 1, 30)
        ms = [LinearRegression(), RidgeCV(np.logspace(-1, 4, 30)), LassoCV(alphas=grid, cv=5, max_iter=20000), ElasticNetCV(l1_ratio=0.5, alphas=grid, cv=5, max_iter=20000)]
        row = []
        for m in ms:
            m.fit(X, y)
            row.append(((m.predict(Xt) - yt) ** 2).mean() / yt.var())
        la = ms[2]
        keep = np.flatnonzero(la.coef_)
        again = LinearRegression().fit(X[:, keep], y).predict(Xt[:, keep]) if len(keep) else np.full(len(yt), y.mean())
        rows.append(row + [len(keep), (np.abs(la.coef_[:5]) > 0).sum(), np.abs(la.coef_[:5]).mean(), ((again - yt) ** 2).mean() / yt.var()])
    RES[kind] = np.mean(rows, 0)
    print(kind, RES[kind].round(3))
F, G = RES["few"], RES["many"]
assert F[2] < F[3] < F[1] and G[1] < G[2]

CODE_CD = """import numpy as np
rng = np.random.default_rng(0)
n, d = 60, 200                                                # more features than days!
X = rng.normal(size=(n, d))
true = np.zeros(d); true[:4] = [4, -3, 2, 1]
y = X @ true + rng.normal(size=n)
X, y = (X - X.mean(0)) / X.std(0), y - y.mean()

def lasso(lam, w, sweeps=200):
    s = (X ** 2).sum(axis=0)
    rest = y - X @ w
    for _ in range(sweeps):
        biggest = 0
        for j in range(d):
            c = X[:, j] @ rest + s[j] * w[j]                  # as if feature j weren't there yet
            new = np.sign(c) * max(abs(c) - lam, 0) / s[j]
            if new != w[j]:
                rest += X[:, j] * (w[j] - new)
                biggest = max(biggest, abs(w[j] - new))
                w[j] = new
        if biggest < 1e-6:
            break
    return w

top = np.abs(X.T @ y).max()                                   # from this price on, everything is 0
print(f'highest useful price: {top:.0f}')
w = np.zeros(d)
print('  price   features   the first five weights   (true: 4 -3 2 1 0)')
for share in (0.9, 0.5, 0.25, 0.12, 0.04):                    # from expensive to cheap, each time from the last solution
    w = lasso(share * top, w)
    print(f'{share * top:>7.0f} {np.sum(w != 0):>10}   {w[:5].round(2)}')"""

CODE_WORK = """import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

X, y = load_diabetes(return_X_y=True)                         # 442 patients, 10 measurements, progress of the illness
wide = lambda model: make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(), model)     # 65 features
folds = KFold(5, shuffle=True, random_state=0)
models = {'least squares, 10 features': make_pipeline(StandardScaler(), LinearRegression()),
          'least squares, 65 features': wide(LinearRegression()),
          'ridge, 65 features': wide(RidgeCV(np.logspace(-1, 4, 30))),
          'lasso, 65 features': wide(LassoCV(cv=5, random_state=0, max_iter=20000)),
          'elastic net, 65 features': wide(ElasticNetCV(l1_ratio=[0.3, 0.7, 0.95], cv=5, random_state=0, max_iter=20000))}
for name, m in models.items():
    print(f'{name:<27} mean error {-cross_val_score(m, X, y, cv=folds, scoring="neg_root_mean_squared_error").mean():.1f}')

m = models['lasso, 65 features'].fit(X, y)
names, w = m[0].get_feature_names_out(load_diabetes().feature_names), m[-1].coef_
print('the lasso keeps', int((w != 0).sum()), 'of 65. The strongest:', [str(names[i]) for i in np.argsort(-np.abs(w))[:4]])

count = np.zeros(65)                                          # which ones does it also choose with other patients?
rng = np.random.default_rng(0)
for _ in range(50):
    half = rng.choice(442, 221, replace=False)
    count += m[-1].__class__(alphas=[m[-1].alpha_], cv=2, max_iter=20000).fit(m[:-1].transform(X[half]), y[half]).coef_ != 0
print('chosen in at least 45 of 50 halves:', [str(n) for n, k in zip(names, count) if k >= 45])"""

c = Chapter("linear-models", "04-ridge-lasso")
c.after("u-story", callout("u-map", "key-idea", "What this chapter is about", r"""
You'll meet the penalty for large weights again in nearly every model from here on, up to the largest language models. Five parts:

1. **Why weights explode,** and what a penalty does about it.
2. **Ridge:** everybody gets smaller.
3. **Lasso:** why some weights become *exactly* 0. With a proof.
4. **How the computer finds the solution:** weight by weight, with a pencil.
5. **Which one, and how strong?** Two worlds, measured.

You need linear regression (B2.1) and overfitting (B1.3). A good place for a break is after part 3."""))
c.label({"u-why": "Part 1: Why large weights are suspicious", "u-ridge": "Part 2: Ridge, a price on squares", "u-lasso": "Part 3: Lasso, a price on absolute values", "u-cd": "Part 4: How the lasso is computed, one weight at a time", "u-rules": "Part 5: Three rules before you punish"})
c.after("u-why", worked("u-we-explode", "Watch two weights explode", [
    ("Two thermometers", r"They show nearly the same: $(1, 1), \; (2, 2), \; (3, 3.1)$. The targets: $2, 4, 6$. Least squares finds the weights $(2, 0)$: sensible."),
    ("One small error", r"The last target is measured as $5.7$ instead of $6$. The new weights: $(5, -3)$!"),
    ("Why?", r"The third row differs from *\"2 times the reading\"* by $-0.3$. The only thing that can explain it is the tiny difference of $0.1$ between the thermometers: so its weight must be $\frac{-0.3}{0.1} = -3$. And the first one has to make up for it."),
    ("What does it cost ridge?", r"The squares: $2^2 + 0^2 = 4$ before, and $5^2 + 3^2 = 34$ now. Too expensive for an improvement of $0.3$ in a single row."),
    ("With a small penalty (λ = 0.5)", rf"Before: $({R1[0]:.2f}, {R1[1]:.2f})$. After the measuring error: $({R2[0]:.2f}, {R2[1]:.2f})$. Hardly any difference!")],
    "The penalty doesn't make the fit to these three points better. It makes the answer calm."))
c.after("u-viz-kink", worked("u-we-zero", "Why exactly 0? The proof takes four lines", [
    ("The loss for one weight", r"$f(w) = \frac s2 w^2 - c\,w + \lambda |w|$ (the constant is left out)."),
    ("Stand at 0 and look to the right", r"There, $|w| = w$. The slope at 0: $-c + \lambda$."),
    ("Look to the left", r"There, $|w| = -w$. The slope at 0: $-c - \lambda$."),
    ("When is 0 the lowest point?", r"If it goes *up* on both sides: $-c + \lambda \ge 0$ and $-c - \lambda \le 0$. Together: $|c| \le \lambda$. That's a whole *range* of values for $c$!"),
    ("With numbers", r"$c = 3, \; \lambda = 5$: slope $+2$ to the right and $-8$ to the left (so up as well, if you walk to the left). The weight stays at 0."),
    ("And ridge?", r"$\frac\lambda2 w^2$ is flat at 0: its slope is 0 there. What remains is $-c$. So as soon as $c$ isn't exactly 0, it goes downhill on one side, and the weight leaves 0.")],
    "The kink does it. A penalty that's flat at 0 never gives exact zeros, no matter how large λ is."))
c.after("u-cd",
    worked("u-we-cd", "Two weights, in turns, with a pencil", [
        ("What we need", r"Only five numbers: $z_1 \cdot z_1 = 4, \; z_2 \cdot z_2 = 4, \; z_1 \cdot z_2 = 2, \; z_1 \cdot y = 10, \; z_2 \cdot y = 8$. The price: $\lambda = 2$. Start: $w = (0, 0)$."),
        ("Round 1, first weight", r"$c = 10 - 2 \cdot 0 = 10$. So $w_1 = \frac{10 - 2}{4} = 2$."),
        ("Round 1, second weight", r"Take away what the first one already explains: $c = 8 - 2 \cdot 2 = 4$. So $w_2 = \frac{4 - 2}{4} = 0.5$."),
        ("Round 2", r"$w_1 = \frac{10 - 2 \cdot 0.5 - 2}{4} = 1.75$. $\; w_2 = \frac{8 - 2 \cdot 1.75 - 2}{4} = 0.625$."),
        ("Where's it going?", r"To $(\frac53, \frac23)$. After 4 rounds, two decimals are right."),
        ("The highest price", r"When is everything 0? If $|z_j \cdot y| \le \lambda$ for all $j$. Here from $\lambda = 10$ on. That's where every search begins, and then it goes downwards.")],
        "Alone, the second feature would get (8 − 2)/4 = 1.5. Because the first one resembles it, less than half remains."))
c.after("u-note-scale-before-reg",
    compare("u-table-worlds", "60 examples, 200 features. Error on new data (1 = always predicting the mean), 20 repetitions", ["", "World A: 5 features matter", "World B: all 200 matter a little"], [
        ["least squares", f"{F[0]:.2f}", f"{G[0]:.2f}"], ["ridge", f"{F[1]:.2f}", f"{G[1]:.2f}"], ["lasso", f"{F[2]:.2f}", f"{G[2]:.2f}"], ["elastic net", f"{F[3]:.2f}", f"{G[3]:.2f}"], ["weights kept by the lasso", f"{F[4]:.0f}", f"{G[4]:.0f}"]]),
    worked("u-we-worlds", "Reading the table", [
        ("World A", rf"The lasso wins clearly: ${F[2]:.2f}$ against ${F[1]:.2f}$ for ridge. It found on average {F[5]:.1f} of the 5 real features."),
        ("But look at the last row", rf"It keeps {F[4]:.0f} features, so more than half of those are false alarms! For *predicting*, cross-validation prefers to take a few too many with tiny weights."),
        ("World B", rf"Now ridge wins: ${G[1]:.2f}$ against ${G[2]:.2f}$. Where everybody contributes a little, throwing people out is a mistake."),
        ("Least squares", r"Surprisingly close to ridge! With more features than examples, countless solutions fit perfectly, and NumPy and scikit-learn take the one with the *smallest* weights. That's ridge with a tiny $\lambda$, without telling you."),
        ("Which world do you live in?", r"You usually don't know. So try both, and let cross-validation decide. The elastic net is never the worst one.")],
        "The question 'ridge or lasso?' is really a question about the world: a few strong causes, or many weak ones?"),
    worked("u-we-refit", "The lasso's weights are too small. Repair them?", [
        ("What happens", rf"In world A, the real weights have the mean size $2.4$. The lasso gives them ${F[6]:.1f}$: every one of them paid the price $\lambda$."),
        ("The idea", r"Use the lasso only to *choose*, and then fit ordinary least squares with the chosen features (*relaxed lasso*)."),
        ("The surprise", rf"The error becomes ${F[7]:.2f}$ instead of ${F[2]:.2f}$. {'Worse!' if F[7] > F[2] else 'Better.'} Among the chosen ones are many false alarms, and now they get full weights."),
        ("When does it help?", r"If you choose more strictly: take a larger $\lambda$ (the one-standard-error rule, B1.7), and *then* fit again."),
        ("What you must never do", r"Take the p-values of this second fit seriously. The features were chosen *because* they look good on these data. Of course they look significant.")],
        "Choose on one half of the data, and test on the other. That's the honest way to p-values."))
c.after("r-code-sparse", runnable("r-code-cd", "The lasso from scratch, from the highest price downwards", CODE_CD))
c.after("r-code-twins", runnable("r-code-work", "The way you'd do it at work: compare, choose, and check the choice", CODE_WORK, ("numpy", "scikit-learn")))
c.practices([
    ("calculator", r"$z_1 \cdot z_1 = 10, \; z_2 \cdot z_2 = 10, \; z_1 \cdot z_2 = 8, \; z_1 \cdot y = 20, \; z_2 \cdot y = 18$. Do coordinate descent by hand with $\lambda = 4$ until nothing changes any more. Then start with the *second* weight instead of the first one. Does the same thing come out? What would ridge do with these two similar features (also with $\lambda = 4$)?",
     r"""**Starting with $w_1$:**

- $w_1 = \frac{20 - 4}{10} = 1.6$.
- $w_2$: $c = 18 - 8 \cdot 1.6 = 5.2$. So $\frac{5.2 - 4}{10} = 0.12$.
- $w_1$: $c = 20 - 8 \cdot 0.12 = 19.04$. So $1.504$.
- $w_2$: $c = 18 - 12.03 = 5.97$. So $0.197$.
- ... slowly towards the limit. If both are positive, then $10w_1 + 8w_2 = 16$ and $8w_1 + 10w_2 = 14$. Solved: $w_1 = \frac{160 - 112}{36} = 1.33$, $\; w_2 = \frac{140 - 128}{36} = 0.33$.

**Starting with $w_2$:** $w_2 = \frac{18 - 4}{10} = 1.4$, then $w_1 = \frac{20 - 11.2 - 4}{10} = 0.48$, ... It goes to the *same* place, because the problem is convex: there's only one valley. It only takes more rounds. (The more alike the features, the slower.)

**Ridge:** $14w_1 + 8w_2 = 20$ and $8w_1 + 14w_2 = 18$. $w_1 = \frac{280 - 144}{132} = 1.03$, $\; w_2 = \frac{252 - 160}{132} = 0.70$.

**Compare:** least squares would give $(1.56, 0.56)$. The lasso keeps the *difference* of 1.0 between the two, and takes the same amount from both. Ridge pulls the twins *together* ($1.03$ and $0.70$), because equal shares are the cheapest for squares."""),
    ("help", r"**An open problem. There's no recipe this time.** A hospital network wants to predict which patients will come back as an emergency within 30 days of leaving. 40,000 patients, 1,800 columns (diagnoses, medicines, laboratory values, age, distance), 11% come back. The chief physician sets a condition: *\"At most 12 questions. A nurse must be able to calculate it on paper, and she must be able to explain it to the patient.\"* How do you get there with the tools of this chapter? What do you do if the lasso chooses a strange column? How much accuracy may the simplicity cost?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. First build the best one without any condition.** Gradient boosting (B4.3) with all the columns: say AUC 0.74. That's the ruler. Without it, you don't know what the 12 questions cost.

**2. Throw out before you calculate.** Columns that are only filled in after the patient has left (leak!). Columns that no nurse can know at the bedside. Columns that nobody would want to justify: the postcode, the insurance company. Perhaps 300 remain.

**3. The lasso with logistic loss** (B2.5) and a high price, until about 12 to 15 remain. But it chooses rather by chance among similar columns: *number of medicines*, *number of diagnoses* and *days in hospital* say nearly the same. So:

- *Stability:* run it on 100 random halves. Which columns are chosen nearly always? Only believe those.
- For each group of similar ones, let the *doctors* choose the member that's easiest to ask.

**4. A strange column.** Suppose the model says that asthma *lowers* the risk. (This really happened, with pneumonia.) Don't delete it silently, and don't believe it. Ask! There, patients with asthma had been sent to intensive care at once, and that's why they did better. The model has learned the *treatment*, not the risk. It would be deadly to send them home because of it.

**5. From weights to points.** Fit again with the 12, divide all the weights by the smallest one, and round: 1, 2, 3, −1 points. Add up, and read the risk from a small table. Many well-known scores in medicine look like this. Check what the rounding costs: nearly always less than 0.005 AUC.

**6. How much may it cost?** Compare: 0.74 with 300 columns, and 0.71 with 12 questions. Is it worth it? A score that's *used* beats a better one that nobody trusts. But translate it: *with the same number of phone calls, we'd miss 6 more of 100 returners.* Let the chief physician decide this, and not you.

**7. And then?** Predicting doesn't help anybody. What happens with 9 points? A phone call on day 3, a visit at home? Test *this* with a trial, and test the score at a hospital that didn't take part in building it.

Points 3 and 4 decide. A small model isn't automatically a right one, but at least people can *see* that it's wrong."""),
], keep=3)
c.maths([
    (r"$c = -9, \; s = 2, \; \lambda = 5$. What's the lasso weight?", "-2", 0.001, r"$-\frac{9 - 5}{2}$"),
    (r"Elastic net: $c = 14, \; s = 3, \; \lambda_1 = 4, \; \lambda_2 = 2$. What's the weight?", "2", 0.001, r"$\frac{14 - 4}{3 + 2}$"),
    (r"Coordinate descent: $z_2 \cdot z_2 = 5, \; z_1 \cdot z_2 = 3, \; z_2 \cdot y = 20$, currently $w_1 = 2$, and $\lambda = 4$. What's the new $w_2$?", "2", 0.001, r"$c = 20 - 3 \cdot 2 = 14$"),
    (r"In one direction, the eigenvalue of $X^\top X$ is $\mu = 6$. By which factor does ridge with $\lambda = 2$ multiply the least-squares solution there?", "0.75", 0.001, r"$\frac{\mu}{\mu + \lambda}$"),
], keep=5)
c.coding([
    ("Write `one_sweep(S, c, w, lam)`: one round of coordinate descent for the lasso. `S[i][j]` is $z_i \\cdot z_j$, and `c[j]` is $z_j \\cdot y$. Go through the weights in order, and use the new values at once. Return the new list, each rounded to 4 decimals at the end. Don't change `w`.",
     "def one_sweep(S, c, w, lam):\n    # TODO\n    pass\n\nprint(one_sweep([[4, 2], [2, 4]], [10, 8], [0, 0], 2))",
     "def one_sweep(S, c, w, lam):\n    w = list(w)\n    for j in range(len(w)):\n        rest = c[j] - sum(S[j][k] * w[k] for k in range(len(w)) if k != j)\n        size = max(abs(rest) - lam, 0) / S[j][j]\n        w[j] = size if rest > 0 else -size\n    return [round(v, 4) + 0 for v in w]\n\nprint(one_sweep([[4, 2], [2, 4]], [10, 8], [0, 0], 2))",
     "assert one_sweep([[4]], [10], [0], 2) is not None, 'nothing is returned yet'\nassert one_sweep([[4, 2], [2, 4]], [10, 8], [0, 0], 2) == [2, 0.5]\nassert one_sweep([[4, 2], [2, 4]], [10, 8], [2, 0.5], 2) == [1.75, 0.625]\nassert one_sweep([[4, 2], [2, 4]], [10, 8], [0, 0], 10) == [0, 0], 'too expensive for both'\nassert one_sweep([[2, 0], [0, 5]], [-9, 3], [0, 0], 5) == [-2, 0], 'negative weights'\n_w = [0, 0]\none_sweep([[4, 2], [2, 4]], [10, 8], _w, 2)\nassert _w == [0, 0], 'do not change the input'",
     ["First: `rest = c[j] − the sum over all the OTHER features of S[j][k] · w[k]`.", "Then soft thresholding, divided by `S[j][j]`."]),
], keep=2)
s = c.block("u-summary")["data"]["points"]
for p in ("The exact zeros come from the kink of |w| at 0. A penalty that's flat there never gives them.", "Few strong causes: lasso. Many weak ones: ridge. If you don't know, compare them."):
    if p not in s:
        s.append(p)
c.save()
