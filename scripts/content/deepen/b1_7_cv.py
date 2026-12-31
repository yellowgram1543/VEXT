"""
Deepens B1.7 Cross-Validation: a complete round by hand, groups and time measured, paired comparison, nested cross-validation.

Run from the repo root (needs scikit-learn):  python3 scripts/content/deepen/b1_7_cv.py
"""
from deepen_kit import *  # noqa: F403

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import GroupKFold, KFold, TimeSeriesSplit, cross_val_score
from sklearn.neighbors import KNeighborsClassifier

# ---------------------------------------------------------------------------
# By hand: six days, three folds, the model is "the mean"
# ---------------------------------------------------------------------------
V = np.array([2, 8, 6, 12, 4, 10])
E = []
for k in range(3):
    out = np.arange(6) // 2 == k
    E.append(((V[out] - V[~out].mean()) ** 2).mean())
assert E == [18, 18, 9] and np.mean(E) == 15 and near(((V - V.mean()) ** 2).mean(), 11.67, 0.004)
NONE = 1 - 20 ** 5 / math.comb(100, 5)
assert near(NONE, 0.957, 0.001)
A, B = np.array([10, 14, 8, 12, 11]), np.array([9, 13, 8, 11, 10])
D = A - B
assert A.mean() == 11 and near(B.mean(), 10.2, 1e-9) and near(A.std(ddof=1), 2.236, 0.001) and near(D.mean(), 0.8, 1e-9) and near(D.std(ddof=1), 0.447, 0.001)
assert near((0.2 * 0.2) ** 0.5, 0.2, 1e-9) and near((0.2 * 0.45) ** 0.5, 0.3, 1e-9)


# ---------------------------------------------------------------------------
# Real experiments
# ---------------------------------------------------------------------------
def patients(people, seed):
    """Ten measurements per person. Eight numbers are typical for the person, and only the first one has to do with the illness."""
    r = np.random.default_rng(seed)
    ill = r.integers(0, 2, people)
    person = r.normal(size=(people, 8))
    person[:, 0] += 0.8 * ill
    who = np.repeat(np.arange(people), 10)
    return person[who] + 0.3 * r.normal(size=(len(who), 8)), ill[who], who


GROUP = []
for s in range(20):
    X, y, who = patients(40, s)
    m = RandomForestClassifier(100, random_state=0, n_jobs=-1)
    a = cross_val_score(m, X, y, cv=KFold(5, shuffle=True, random_state=0)).mean()
    b = cross_val_score(m, X, y, cv=GroupKFold(5), groups=who).mean()
    Xn, yn, _ = patients(400, 1000 + s)
    GROUP.append((a, b, m.fit(X, y).score(Xn, yn)))
GROUP = np.mean(GROUP, 0)
print("groups", GROUP.round(3))

TIME = []
for s in range(20):
    r = np.random.default_rng(s)
    t = np.arange(400)
    level = np.cumsum(r.normal(0.1, 1, 400)) + 100 + 5 * np.sin(2 * np.pi * t / 7)
    X, Xf = np.c_[t, t % 7][:300], np.c_[t, t % 7][300:330]
    m = RandomForestRegressor(100, random_state=0, n_jobs=-1)
    err = lambda cv: -cross_val_score(m, X, level[:300], cv=cv, scoring="neg_mean_absolute_error").mean()
    TIME.append((err(KFold(5, shuffle=True, random_state=0)), err(TimeSeriesSplit(5, test_size=30)), np.abs(m.fit(X, level[:300]).predict(Xf) - level[300:330]).mean()))
TIME = np.mean(TIME, 0)
print("time", TIME.round(2))


def nested(seed, settings=100):
    """Labels made by tossing a coin. Each 'setting' is a random choice of 3 of 200 useless features."""
    r = np.random.default_rng(seed)
    X, y = r.normal(size=(60, 200)), r.integers(0, 2, 60)
    choices = [r.choice(200, 3, replace=False) for _ in range(settings)]
    score = lambda i, c, cv: cross_val_score(KNeighborsClassifier(5), X[np.ix_(i, c)], y[i], cv=cv).mean()
    best = max(score(np.arange(60), c, KFold(5)) for c in choices)
    outer = []
    for tr, te in KFold(5).split(X):
        c = max(choices, key=lambda c: score(tr, c, KFold(4)))
        outer.append(KNeighborsClassifier(5).fit(X[np.ix_(tr, c)], y[tr]).score(X[np.ix_(te, c)], y[te]))
    return best, np.mean(outer)


NEST = np.mean([nested(s) for s in range(20)], 0)
print("nested", NEST.round(3))

CODE_HAND = """import numpy as np
rng = np.random.default_rng(0)

def folds(n, k, groups=None):                                 # each number says in which fold an example is validated
    if groups is None:
        return rng.permutation(np.arange(n) % k)
    names = np.unique(groups)                                 # deal out whole people, not rows
    fold_of = dict(zip(rng.permutation(names).tolist(), np.arange(len(names)) % k))
    return np.array([fold_of[g] for g in groups.tolist()])

def nearest(X, y, X_new):                                     # the model: copy the most similar example
    return y[((X_new[:, None] - X[None]) ** 2).sum(axis=2).argmin(axis=1)]

people = 40                                                   # 10 measurements each. Healthy or ill: a coin toss!
who = np.repeat(np.arange(people), 10)
ill = rng.integers(0, 2, people)[who]
X = rng.normal(size=(people, 5))[who] + 0.3 * rng.normal(size=(400, 5))       # everybody has typical values, but none has to do with the illness

for name, groups in (('rows shuffled', None), ('people kept together', who)):
    f = folds(400, 5, groups)
    scores = [np.mean(nearest(X[f != k], ill[f != k], X[f == k]) == ill[f == k]) for k in range(5)]
    print(f'{name:<21} accuracy {np.mean(scores):.0%}   folds: {np.round(scores, 2)}')
print('the truth: nothing can be learned here, so 50%')"""

CODE_WORK = """import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_breast_cancer(return_X_y=True)
line = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))     # the scaling is learned again in every round
svm = make_pipeline(StandardScaler(), SVC())

folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=0)      # the SAME 20 rounds for both
a, b = cross_val_score(line, X, y, cv=folds), cross_val_score(svm, X, y, cv=folds)
print(f'logistic regression {a.mean():.1%} (spread of the rounds {a.std(ddof=1):.1%})')
print(f'SVM                 {b.mean():.1%} (spread of the rounds {b.std(ddof=1):.1%})')
d = b - a
margin = d.std(ddof=1) * np.sqrt(1 / 20 + 1 / 4)              # corrected, because the training parts overlap
print(f'difference          {d.mean():+.1%} plus or minus {margin:.1%}: a tie')

inner = GridSearchCV(svm, {'svc__C': [0.1, 1, 10, 100], 'svc__gamma': [0.001, 0.01, 0.1]}, cv=StratifiedKFold(5, shuffle=True, random_state=1))
outer = cross_val_score(inner, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=2))
print(f'nested cross-validation of "tune an SVM": {outer.mean():.1%}   the winner boasts of {inner.fit(X, y).best_score_:.1%}')"""

c = Chapter("ml-foundations", "07-cross-validation")
c.after("u-story", callout("u-map", "key-idea", "What this chapter is about", r"""
Every number you report about a model comes out of a procedure like this one. If the procedure is wrong, all the numbers are wrong, and nobody notices until the model goes live. Five parts:

1. **k-fold:** the idea, and a complete round with a pencil.
2. **How to cut:** how many folds, and a fair share for every class.
3. **When the rows know each other:** groups and time.
4. **Comparing and choosing,** without falling for luck.
5. **Reporting honestly:** nested cross-validation.

You need training, validation and test data (B1.2). A good place for a break is after part 3."""))
c.label({"u-def": "Part 1: k-fold cross-validation", "u-k": "Part 2: How many folds?", "u-select": "Part 4: The main use, choosing settings", "u-note-cv-splitters": "Part 3: When the rows know each other"})
c.after("u-we", worked("u-we-full", "A whole cross-validation by hand", [
    ("The data", r"Six days (already shuffled): $2, 8 \;|\; 6, 12 \;|\; 4, 10$. Three folds. The model couldn't be simpler: *it predicts the mean of its training data.*"),
    ("Round 1: hold back 2 and 8", r"Train on $6, 12, 4, 10$: mean $8$. Errors on the held-back days: $(2 - 8)^2 = 36$ and $(8 - 8)^2 = 0$. So $E_1 = 18$."),
    ("Round 2: hold back 6 and 12", r"Train on $2, 8, 4, 10$: mean $6$. Errors $0$ and $36$: $E_2 = 18$."),
    ("Round 3: hold back 4 and 10", r"Train on $2, 8, 6, 12$: mean $7$. Errors $9$ and $9$: $E_3 = 9$."),
    ("The result", r"$\frac{18 + 18 + 9}{3} = 15$."),
    ("Compare with cheating", r"Train and test on all six: mean 7, error $\frac{25 + 1 + 1 + 25 + 9 + 9}{6} = 11.7$. Too good, because each day has helped to predict itself."),
    ("And the final model?", r"Trained on all six days: *always 7*. The three models from the rounds are thrown away.")],
    "Notice that a fresh model was trained in each round. Nothing may be carried over from one round to the next."))
c.after("u-strat", worked("u-we-strat", "How often does it go wrong without stratifying?", [
    ("The situation", r"100 examples, 5 positive, 5 folds of 20."),
    ("What we'd like", r"Exactly one positive in each fold."),
    ("Count", r"Choose 5 places of 100 for the positives: $\binom{100}{5} = 75$ million ways. One in each fold: $20^5 = 3.2$ million ways."),
    ("The probability", r"$\frac{3.2}{75.3} = 4\%$. So in **96%** of all random divisions, at least one fold has no positive at all."),
    ("For regression", r"There are no classes there. But you can sort by the target, and deal out the neighbours to different folds.")],
    "In scikit-learn, classifiers with cv=5 are stratified automatically. But the data isn't shuffled first! If it's sorted, set shuffle=True yourself."))
c.after("u-note-cv-splitters",
    worked("u-we-group", "Three patients, twelve rows", [
        ("The data", r"Anna, Ben and Cem, four measurements each. Anna is ill, Ben and Cem aren't."),
        ("Rows shuffled", r"Row 3 of Anna is held back. In training, there are rows 1, 2 and 4 of Anna: the same age, nearly the same pulse, the same scar in the picture."),
        ("What the model learns", r"Not *\"this is what the illness looks like\"*, but *\"this is what Anna looks like\"*. It still gets the row right."),
        ("By groups", r"Anna completely held back. Now it has to recognize the illness in somebody it has never seen."),
        ("How do you know what the group is?", r"Ask: *what will be new when the model is used?* New patients: group by patient. New hospitals: by hospital. The next measurement of known patients: then even shuffled rows would be all right.")],
        "The cut must imitate the later use. That's the only rule, and all the methods in the list follow from it."),
    compare("u-table-group", "Two experiments, 20 repetitions each: what the estimate says, and what really happens", ["", "Shuffled rows", "The right cut", "Really, on new data"], [
        ["40 patients, 10 rows each: accuracy", pc(GROUP[0]), pc(GROUP[1]) + " (by patient)", pc(GROUP[2])],
        ["300 days with a drifting level: mean error", f"{TIME[0]:.1f}", f"{TIME[1]:.1f} (growing windows)", f"{TIME[2]:.1f}"]]),
    worked("u-we-measured", "Reading the table", [
        ("The patients", rf"Shuffled rows promise ${100 * GROUP[0]:.0f}\%$. For new patients, it's ${100 * GROUP[2]:.0f}\%$. The cut by patient says ${100 * GROUP[1]:.0f}\%$: nearly right."),
        ("The days", rf"With shuffled days, the model knows yesterday *and* tomorrow of each missing day. It only has to fill in a gap: error ${TIME[0]:.1f}$. In the real future, it's ${TIME[2]:.1f}$."),
        ("Growing windows", rf"Train on days 1–150, validate on 151–180. Then 1–180 and 181–210, and so on. The estimate ${TIME[1]:.1f}$ is close to the truth."),
        ("The warning sign", r"If your cross-validation is *surprisingly* good, look for rows that know each other. It's one of the most frequent mistakes in published studies.")],
        "The model is exactly the same in each row. Only the way of measuring is different."))
c.after("u-viz-curve",
    compare("u-table-pair", "Two models on the same five folds (errors)", ["Fold", "1st", "2nd", "3rd", "4th", "5th", "Mean", "Spread"], [
        ["model A"] + [str(v) for v in A] + ["11.0", "2.2"], ["model B"] + [str(v) for v in B] + ["10.2", "1.9"], ["A minus B"] + [str(v) for v in D] + ["0.8", "0.45"]]),
    worked("u-we-pair", "Is B really better than A?", [
        ("At first sight", r"$11.0 \pm 2.2$ against $10.2 \pm 1.9$. The ranges overlap completely. *A tie*, you might think."),
        ("But look at the folds", r"The second one is hard for both, and the third one easy for both. This up and down has nothing to do with the question of who's better."),
        ("So compare fold by fold", r"The differences: $1, 1, 0, 1, 1$. Mean $0.8$, spread $0.45$. B is never worse!"),
        ("The margin", r"$\frac{0.45}{\sqrt 5} = 0.2$. So $0.8 \pm 0.2$: clearly more than 0."),
        ("Be a bit more careful", r"The training parts overlap, so the five differences aren't independent. A common correction replaces $\frac1k$ by $\frac1k + \frac{n_\text{test}}{n_\text{train}}$: $0.45 \cdot \sqrt{0.2 + 0.25} = 0.3$. Still $0.8 \pm 0.3$.")],
        "It's the paired test from A7.4. It only works if both models get exactly the same folds."))
c.after("u-counter",
    callout("u-nested", "definition", "Part 5: Nested cross-validation", r"""
What do you do if there's too little data for a separate test set, but you still have to *choose* settings and *report* an honest number? You put one cross-validation inside another:

- **Outside:** hold back a part. It's only for measuring.
- **Inside:** on the rest, run a complete cross-validation, and choose the best settings. Train with these on the whole rest.
- Measure this model on the part held back. Then the next outer part.

The result answers the question: *how good is my entire procedure, including the choosing?* The chosen settings may be different in each outer round. That's all right, and even informative: if they jump around wildly, your data can't decide the question.

**And the final model?** Run the inner procedure once more on *all* the data."""),
    compare("u-table-nested", "Labels made with a coin: 60 examples, 100 useless settings, 20 repetitions", ["Way of measuring", "Accuracy"], [
        ["the winner's own cross-validation score", pc(NEST[0])], ["nested cross-validation", pc(NEST[1])], ["the truth", "50%"]]),
    worked("u-we-nested", "What has happened there?", [
        ("Each single setting", r"Measured honestly with 5 folds: around 50%, sometimes 42%, sometimes 58%. With only 60 examples, luck makes a spread of more than 6 points."),
        ("The best of 100", rf"Is the *luckiest* one: ${100 * NEST[0]:.0f}\%$. Out of pure chance!"),
        ("Nested", rf"The winner of the inner round has to prove itself on data that had no say in the choice: ${100 * NEST[1]:.0f}\%$. The truth comes out."),
        ("The bill", r"5 outer × 4 inner folds × 100 settings = 2,000 small trainings, plus 5."),
        ("When do you need this?", r"With little data and many settings. With 100,000 examples and 10 settings, the winner's advantage from luck is tiny, and a normal test set is enough.")],
        "The more you try out, and the less data you have, the more your best score lies."))
d = c.block("u-deeper")
if "**Nested cross-validation.**" in d["content"]:
    d["content"] = d["content"][d["content"].index("**A shortcut for leave-one-out.**"):] + r"""

**What does cross-validation estimate at all?** Strictly speaking, not the error of *your* final model, but the average error of models trained in *this way* with this much data. For a single dataset, the two can differ. In practice, that's rarely important, but it explains why the CV error and the test error hardly ever match exactly.

**More data or a better model?** Repeat the cross-validation with 25%, 50% and 100% of the training data. If the error is still falling at the end, collecting more data is worth it (learning curves, B1.3). This is often a more useful result than the comparison of ten models.

**Large models** are never cross-validated. If one training run costs a million dollars, there's one fixed validation set, and it's so large that luck plays no role. Cross-validation is a tool for the world of small and medium-sized data, and that's most of the world."""
    d["title"] = "A shortcut, and what is really estimated"
c.after("r-code-spread", runnable("r-code-hand", "Twins in both parts: how to see a pattern that doesn't exist", CODE_HAND))
c.after("r-code-select", runnable("r-code-work", "The way you'd do it at work: compare fairly, tune, report", CODE_WORK, ("numpy", "scikit-learn")))
c.practices([
    ("calculator", r"Eight values, already shuffled: $1, 5 \;|\; 3, 3 \;|\; 7, 1 \;|\; 5, 7$. Do a 4-fold cross-validation by hand for the model *mean of the training data* (squared error). Then compare it with the error on the training data itself. How large is the standard error of your result?",
     r"""The sum of all is $32$, so the sum of a training part is $32$ minus the fold, divided by 6.

- Fold 1 $(1, 5)$: mean $\frac{26}{6} = 4.33$. Errors $11.11$ and $0.44$: $E_1 = 5.78$.
- Fold 2 $(3, 3)$: $\frac{26}{6} = 4.33$. Errors $1.78, 1.78$: $E_2 = 1.78$.
- Fold 3 $(7, 1)$: $\frac{24}{6} = 4$. Errors $9, 9$: $E_3 = 9$.
- Fold 4 $(5, 7)$: $\frac{20}{6} = 3.33$. Errors $2.78, 13.44$: $E_4 = 8.11$.

**CV:** $\frac{5.78 + 1.78 + 9 + 8.11}{4} = 6.17$.

**On the training data:** the mean of all is 4. Errors $9, 1, 1, 1, 9, 9, 1, 9$: $\frac{40}{8} = 5$. Too optimistic, as expected.

**Standard error:** deviations from $6.17$: $-0.39, -4.39, 2.83, 1.94$. Squared: $0.15, 19.27, 8.01, 3.76$, sum $31.2$. Divided by 3: $10.4$, square root $3.22$. Divided by $\sqrt4$: **1.6**.

So $6.2 \pm 1.6$. With 8 examples, you simply don't know much, and no trick in the world changes this."""),
    ("help", r"**An open problem. There's no recipe this time.** A start-up wants to recognize from a 10-second recording of a cough whether somebody has tuberculosis. The data: 5,200 coughs from 640 people, 210 of them ill. Recorded in 4 clinics with 3 types of telephone. In clinic 1, nearly everybody is ill (it's a specialist clinic), and in clinic 4, hardly anybody. Their result with 10-fold cross-validation: 96%. How do you find out what the model can really do? Design the whole evaluation.",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. Suspect number one: people.** 8 coughs per person. Shuffled rows let the model recognize *voices*. So never cut a person in two.

**2. Suspect number two, much worse: the clinics.** Clinic 1 = ill. The model only needs to recognize the *room*: echo, a fan, the type of telephone. This doesn't disappear with a cut by people! The test for it: cut out the coughs, and train a model only on the *silence* in between. If it gets 85%, then it's clear what the model is really listening to.

**3. So hold back whole clinics.** Train on three, test on the fourth, and repeat this 4 times. These four numbers are the only ones that say something about a *fifth* clinic. They'll be much worse, and will vary a lot. With only 4 clinics, the margin is huge: say so.

**4. Compare within a clinic.** In clinic 1, the few healthy people are precious: can it tell ill and healthy apart *there*? Calculate the AUC for each clinic separately, and never over all of them together: otherwise you reward the recognition of the clinic.

**5. The comparison group must be right.** In reality, nobody asks *\"tuberculosis or healthy?\"*, but *\"tuberculosis or bronchitis, asthma, a smoker's cough?\"* If the healthy people in the data don't cough because of an illness, the task is much too easy.

**6. Accuracy is the wrong number.** Recall at a fixed rate of false alarms, with a margin that's calculated over *people*, not coughs (640, not 5,200). And calculate the precision for the *real* share of ill people: perhaps 1%, and not 33% (B1.6).

**7. Choosing.** All decisions (which features, which network, which threshold) only inside the training part. With 640 people, use nested cross-validation.

**8. The last word belongs to new data.** Before the first patient relies on it: a study at two new clinics, with a laboratory test for everybody, the plan written down *beforehand*.

**What I'd tell the start-up:** \"The 96% are worth nothing yet. That doesn't mean that the idea is bad. You simply don't know yet.\" Point 2 is the one that has embarrassed many real studies, with X-ray pictures too."""),
], keep=3)
c.maths([
    (r"The values $1, 3 \;|\; 5, 7$ in 2 folds. The model predicts the mean of the training part. What's the CV error (squared)?", "17", 0.001, r"Round 1: mean 6, errors 25 and 9."),
    (r"Model A has the fold errors 7, 9, 5, 11, and model B 6, 7, 4, 9. What's the mean difference A − B?", "1.5", 0.001, "Subtract fold by fold."),
    (r"30 patients with 20 rows each, 5 folds by patient. How many rows are in each validation part?", "120", 0.001, "6 whole patients."),
    (r"Growing windows: 200 days, the first training part has 100 days, and each validation part has 20 days. How many rounds are there?", "5", 0.001, r"$\frac{200 - 100}{20}$"),
], keep=5)
c.coding([
    ("Write `group_folds(groups, k)`: give every row the number of its fold (0 to `k − 1`), so that all the rows of a group are in the same fold. Go through the groups from the largest to the smallest (equal sizes: in alphabetical order), and put each one into the fold that has the fewest rows so far (equal: the lowest number).",
     "def group_folds(groups, k):\n    # TODO\n    pass\n\nprint(group_folds(['a', 'b', 'a', 'c', 'a', 'b'], 2))",
     "def group_folds(groups, k):\n    size = {}\n    for g in groups:\n        size[g] = size.get(g, 0) + 1\n    load, fold = [0] * k, {}\n    for g in sorted(size, key=lambda g: (-size[g], g)):\n        f = load.index(min(load))\n        fold[g] = f\n        load[f] += size[g]\n    return [fold[g] for g in groups]\n\nprint(group_folds(['a', 'b', 'a', 'c', 'a', 'b'], 2))",
     "assert group_folds(['a', 'b'], 2) is not None, 'nothing is returned yet'\nassert group_folds(['a', 'b', 'a', 'c', 'a', 'b'], 2) == [0, 1, 0, 1, 0, 1], 'a (3 rows) alone, b and c together'\n_g = list('aaaabbbccdde')\n_f = group_folds(_g, 3)\nassert all(len({f for f, h in zip(_f, _g) if h == g}) == 1 for g in set(_g)), 'a group must not be cut in two'\nassert sorted(_f.count(i) for i in range(3)) == [4, 4, 4]\nassert group_folds(['x', 'x', 'y'], 2) == [0, 0, 1]",
     ["Count the rows of each group first.", "Keep a list with the number of rows per fold. `load.index(min(load))` finds the emptiest one."]),
], keep=2)
s = c.block("u-summary")["data"]["points"]
for p in ("The cut must imitate the later use: whole people for new people, and the future for the future.", "Compare two models fold by fold on the same folds.", "Much choosing with little data needs nested cross-validation."):
    if p not in s:
        s.append(p)
c.save()
