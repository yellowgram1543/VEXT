"""
Deepens B6.4 Imbalanced Data: SMOTE by hand, five tools and two models measured, how many rare examples it takes, prices per case.

Run from the repo root (needs scikit-learn):  python3 scripts/content/deepen/b6_4_imbalanced.py
"""
from deepen_kit import *  # noqa: F403

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss

assert near(100 * 0.03 * 0.97, 2.91) and near(9 * 0.1 / (9 * 0.1 + 0.9), 0.5)
back = lambda q, w: q / (q + (1 - q) * w)
assert near(back(0.5, 9), 0.1)


def data(n, r):
    X = r.normal(size=(n, 8))
    z = -5.6 + 1.3 * X[:, 0] + X[:, 1] * (X[:, 2] > 0) + 1.6 * np.maximum(X[:, 3], 0)
    return X, (r.random(n) < 1 / (1 + np.exp(-z))).astype(int)


def smote(P, m, r, k=5):
    d = ((P[:, None] - P[None]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    near5 = np.argsort(d, axis=1)[:, :k]
    i = r.integers(0, len(P), m)
    j = near5[i, r.integers(0, k, m)]
    return P[i] + r.random((m, 1)) * (P[j] - P[i])


cost = lambda y, alarm: (100 * ((alarm == 0) & (y == 1)).sum() + 5 * ((alarm == 1) & (y == 0)).sum()) / 1000
MODELS = {"logistic regression": lambda b: LogisticRegression(max_iter=1000, class_weight=b), "gradient boosting": lambda b: HistGradientBoostingClassifier(max_iter=100, learning_rate=0.05, class_weight=b, random_state=0)}
RES, BASE = {}, []
for s in range(12):
    r = np.random.default_rng(s)
    (X, y), (T, t) = data(6000, r), data(40000, r)
    p, q = X[y == 1], X[y == 0]
    m, w = len(q) - len(p), len(q) / len(p)
    sets = {"nothing": (X, y), "class weights": (X, y), "undersampling": (np.r_[p, q[:len(p)]], np.r_[np.ones(len(p)), np.zeros(len(p))]),
            "copies": (np.r_[X, p[r.integers(0, len(p), m)]], np.r_[y, np.ones(m)]), "SMOTE": (np.r_[X, smote(p, m, r)], np.r_[y, np.ones(m)])}
    for mn, make in MODELS.items():
        for k, (A, b) in sets.items():
            f = make("balanced" if k == "class weights" else None).fit(A, b).predict_proba(T)[:, 1]
            true = f if k == "nothing" else back(f, w)
            RES.setdefault((mn, k), []).append([average_precision_score(t, f), brier_score_loss(t, f), cost(t, f >= 0.5), cost(t, true >= 5 / 105)])
    BASE.append([t.mean(), t.mean() * (1 - t.mean()), 100 * t.sum() / 1000, len(p)])
RES = {k: np.mean(v, 0) for k, v in RES.items()}
BASE = np.mean(BASE, 0)
print(*[(k, v.round(3)) for k, v in RES.items()], BASE.round(3), sep="\n")
L, H = "logistic regression", "gradient boosting"
assert RES[L, "nothing"][0] >= max(RES[L, k][0] for k in ("class weights", "undersampling", "copies", "SMOTE")) and RES[H, "nothing"][0] >= RES[H, "SMOTE"][0]

MORE = {}
for s in range(12):
    r = np.random.default_rng(s)
    (X, y), (T, t) = data(80000, r), data(30000, r)
    p, q = X[y == 1], X[y == 0]
    for a in (50, 200, 800):
        for b in (2000, 20000):
            f = MODELS[H](None).fit(np.r_[p[:a], q[:b]], np.r_[np.ones(a), np.zeros(b)]).predict_proba(T)[:, 1]
            MORE.setdefault((a, b), []).append(average_precision_score(t, f))
MORE = {k: np.mean(v) for k, v in MORE.items()}
print("more", {k: round(v, 3) for k, v in MORE.items()})

CODE_SMOTE = """import numpy as np
rng = np.random.default_rng(0)

def smote(rare, how_many, k=3):
    d = ((rare[:, None] - rare[None]) ** 2).sum(axis=-1)
    np.fill_diagonal(d, np.inf)
    friends = np.argsort(d, axis=1)[:, :k]                    # the k nearest OTHER rare examples
    i = rng.integers(0, len(rare), how_many)
    j = friends[i, rng.integers(0, k, how_many)]
    step = rng.random((how_many, 1))                          # somewhere on the line between the two
    return rare[i] + step * (rare[j] - rare[i])

frauds = np.array([[1, 1], [2, 1], [1, 2], [9, 9], [8, 9.0]])
print('invented frauds:')
print(smote(frauds, 6).round(1))

honest = rng.normal([5, 5], 1.2, (400, 2))                    # the honest payments lie exactly between the two groups
new = smote(frauds, 1000)
inside = np.mean(((new - 5) ** 2).sum(axis=1) < 1.5 ** 2)
print(f'{inside:.0%} of the invented frauds lie in the middle of the honest payments')"""

CODE_WORK = """import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import FixedThresholdClassifier, TunedThresholdClassifierCV, train_test_split
from sklearn.metrics import make_scorer
rng = np.random.default_rng(1)

n = 30000                                                     # 2.5% fraud
X = rng.normal(size=(n, 8))
z = -5.6 + 1.3 * X[:, 0] + X[:, 1] * (X[:, 2] > 0) + 1.6 * np.maximum(X[:, 3], 0)
y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
X, X_test, y, y_test = train_test_split(X, y, test_size=0.5, stratify=y, random_state=0)

def cost(truth, alarm):                                       # a miss costs 100, a false alarm 5
    return 100 * np.sum((alarm == 0) & (truth == 1)) + 5 * np.sum((alarm == 1) & (truth == 0))

print(f'do nothing at all: {cost(y_test, np.zeros(len(y_test))):>7,}')
base = LogisticRegression(max_iter=1000)
for name, m in (('threshold 0.5', base),
                ('balanced weights, threshold 0.5', LogisticRegression(max_iter=1000, class_weight='balanced')),
                ('threshold from the prices (5 / 105)', FixedThresholdClassifier(base, threshold=5 / 105, response_method='predict_proba')),
                ('threshold tuned by cross-validation', TunedThresholdClassifierCV(base, scoring=make_scorer(cost, greater_is_better=False), cv=5))):
    m.fit(X, y)
    print(f'{name:<37} cost {cost(y_test, m.predict(X_test)):>7,}')
p = base.fit(X, y).predict_proba(X_test)[:, 1]
print(f'average precision {average_precision_score(y_test, p):.2f}, by chance {y_test.mean():.3f}')"""

c = Chapter("practical-ml", "04-imbalanced-data")
c.after("u-story", callout("u-map", "key-idea", "What this chapter is about", r"""
There are hundreds of blog posts with tricks for rare classes. Most of them cure the wrong illness. Five parts:

1. **The real question:** how likely is it, and from when on do I act?
2. **The threshold** from the prices of the two mistakes.
3. **The famous tools:** weights, leaving out, copying, SMOTE. By hand.
4. **An honest comparison:** what do they really bring?
5. **What helps most:** more rare cases, and prices per case.

You need precision, recall and calibration (B1.6). A good place for a break is after part 3."""))
c.label({"u-idea": "Part 1: Why accuracy lies", "u-cost": "Part 2: The threshold comes from the costs", "u-weights": "Part 3: The tools. First: class weights", "u-moving": "Third tool: move the threshold", "u-resample": "Second tool: change the data"})
c.after("u-weights", worked("u-we-weight", "What does a weight do to a probability?", [
    ("The simplest model", r"It has no features, and only learns one number: the share of fraud. Of 100 payments, 10 are fraud. Without weights: $10\%$."),
    ("Give every fraud the weight 9", r"Now 10 frauds count like 90. The model learns $\frac{90}{90 + 90} = 50\%$."),
    ("Nothing has been learned", r"Not a single new piece of information has come in. Only the number is different."),
    ("Calculate back", r"$\frac{0.5}{0.5 + 0.5 \cdot 9} = 0.1$ ✓."),
    ("With features, it's the same", r"In a logistic regression, the weight adds about $\ln 9 = 2.2$ to the intercept. The *slopes* hardly change, so neither does the order of the customers.")],
    "Weights move the zero point of the scale. They don't make the scale more accurate."))
c.after("u-resample",
    worked("u-we-smote", "SMOTE with a pencil", [
        ("Three frauds", r"$A = (1, 2), \; B = (3, 2), \; C = (2, 6)$."),
        ("Choose one, and one of its nearest frauds", r"A, and its neighbour B."),
        ("Roll the dice", r"A number between 0 and 1: $0.25$."),
        ("The new example", r"$A + 0.25 \cdot (B - A) = (1, 2) + 0.25 \cdot (2, 0) = (1.5, \; 2)$. A fraud that never happened."),
        ("What you're claiming", r"*Between two frauds, there's always fraud.* If the frauds form one cloud: plausible. If there are two gangs with completely different methods, the line between them runs right through the honest customers!"),
        ("And with categories?", r"Halfway between *Patna* and *Delhi*? Nonsense. (There's a variant, SMOTE-NC, that takes the most frequent category of the neighbours.)")],
        "With 50 features, 'near' hardly means anything any more (B3.1). Then the invented examples lie almost anywhere."))
c.after("u-correct",
    compare("u-table-tools", "2.8% positives, 6,000 rows, 12 repetitions. Logistic regression", ["What we do", "Average precision", "Brier score", "Cost (thousands), threshold 0.5", "Cost (thousands), calculated threshold"], [[k] + [f"{v[0]:.3f}", f"{v[1]:.3f}", f"{v[2]:.0f}", f"{v[3]:.0f}"] for (m, k), v in RES.items() if m == L]),
    compare("u-table-tools2", "The same with gradient boosting", ["What we do", "Average precision", "Brier score", "Cost (thousands), threshold 0.5", "Cost (thousands), calculated threshold"], [[k] + [f"{v[0]:.3f}", f"{v[1]:.3f}", f"{v[2]:.0f}", f"{v[3]:.0f}"] for (m, k), v in RES.items() if m == H]),
    worked("u-we-tools", "Part 4: Reading the tables", [
        ("The first trap", rf"Look only at the column *threshold 0.5*: doing nothing costs ${RES[L, 'nothing'][2]:.0f}$, and with SMOTE only ${RES[L, 'SMOTE'][2]:.0f}$. *SMOTE works!* That's how it says in many blog posts."),
        ("The last column", rf"With the right threshold, *nothing at all* costs ${RES[L, 'nothing'][3]:.0f}$, so less than any of the tools. All they'd done was to shift the threshold. (With boosting, undersampling is a little ahead: ${RES[H, 'undersampling'][3]:.0f}$ against ${RES[H, 'nothing'][3]:.0f}$. There's no rule without an exception, so measure.)"),
        ("Average precision", r"It doesn't depend on the threshold. In both models, *nothing* is at the top or shares first place. No tool has made the ranking better, and SMOTE and undersampling have even made the boosting worse."),
        ("The Brier score", rf"Always saying the base rate gives ${BASE[1]:.3f}$. After balancing, it's up to ${max(v[1] for v in RES.values()):.3f}$: the probabilities are worthless until you calculate back."),
        ("Is that always so?", r"Nearly always, with models that give decent probabilities. Resampling can help weak models without probabilities, and *undersampling* saves time with millions of rows.")],
        "So the order is: train normally, calculate the threshold from the costs, and only then, if at all, try the tools."),
    callout("u-more", "key-idea", "Part 5: What really helps", r"""
The model doesn't suffer from there being *too many* common cases. It suffers from there being *too few rare ones*. 30 examples of fraud are 30 examples, no matter whether there are 1,000 or a million honest ones next to them.

- **Collect rare cases:** go back further in time, ask other branches, look through the complaints.
- **Look where they're likely:** let people check the 100 most suspicious cases each week. Among them are many more frauds than among 100 random ones (*active learning*).
- **Ask an easier question:** *suspicious* instead of *proven fraud* occurs more often, and is related to it.
- **Better features.** What does a fraud have that nobody else has?"""),
    compare("u-table-more", "What do you need more of? Average precision of a boosting model, 12 repetitions", ["Number of frauds in training", "2,000 honest payments", "20,000 honest payments"], [[str(a), f"{MORE[a, 2000]:.2f}", f"{MORE[a, 20000]:.2f}"] for a in (50, 200, 800)]),
    worked("u-we-price", "Every case has its own price", [
        ("The situation", r"A false alarm costs 5: a phone call. A missed fraud costs the *amount*."),
        ("Payment 1", r"Amount 4,000, probability of fraud $0.5\%$. Expected loss: $0.005 \cdot 4000 = 20$. Expected cost of an alarm: $0.995 \cdot 5 = 5$. **Call.**"),
        ("Payment 2", r"Amount 30, probability $12\%$. Expected loss: $3.6$. Alarm: $0.88 \cdot 5 = 4.4$. **Let it through.**"),
        ("Look at that", r"The payment that's 24 times as suspicious goes through, and the other one is checked."),
        ("What it needs", r"Honest probabilities, even at $0.5\%$. So don't balance, and check the calibration among the small values.")],
        "Sort the cases by expected loss, not by probability. This single change is often worth more than a better model."))
c.after("r-code-same", runnable("r-code-smote", "SMOTE from scratch, and where it goes wrong", CODE_SMOTE))
c.after("r-code-leak", runnable("r-code-work", "The way you'd do it at work: let the threshold follow the costs", CODE_WORK, ("numpy", "scikit-learn")))
c.practices([
    ("calculator", r"Three machines, each with a probability of failing in the next week: A 2%, B 15%, C 40%. A failure costs A 90,000, B 4,000 and C 800. A check costs 500, and prevents the failure for certain. Which ones do you check? A colleague has trained his model with balanced data (the failures made 20 times stronger), and it says 29%, 78% and 93%. What happens if he calculates with these numbers?",
     r"""**Expected loss without a check:**

- A: $0.02 \cdot 90{,}000 = 1{,}800 > 500$: **check**.
- B: $0.15 \cdot 4{,}000 = 600 > 500$: **check**, just about.
- C: $0.40 \cdot 800 = 320 < 500$: **don't check**, although it's the most likely one to fail. (Repairing it afterwards is cheaper.)

Notice that a check always costs 500 here, whether the machine would have failed or not. So the rule is: $p \cdot \text{damage} > 500$.

**With the balanced numbers:**

- A: $0.29 \cdot 90{,}000 = 26{,}100$: check. Still right, by luck.
- B: $0.78 \cdot 4{,}000 = 3{,}120$: check. Right.
- C: $0.93 \cdot 800 = 744 > 500$: check. **Wrong!** Every week, 180 are wasted.

And with a hundred machines, he'd check nearly all of them, because 5% becomes 51%.

**Calculate back** with $p = \frac{q}{q + (1 - q) \cdot 20}$: $0.29 \to \frac{0.29}{0.29 + 14.2} = 0.02$ ✓. $0.78 \to \frac{0.78}{0.78 + 4.4} = 0.15$ ✓. $0.93 \to \frac{0.93}{0.93 + 1.4} = 0.40$ ✓. Then everything is right again.

**The lesson:** a ranking survives the balancing, but a calculation with money doesn't."""),
    ("help", r"**An open problem. There's no recipe this time.** A railway company has cameras on its trains that photograph the track: 20 million pictures per month. In about 1 out of 200,000 pictures, there's a crack in the rail. In the last 5 years, 340 cracks were found and photographed. A missed crack can derail a train. A person can look at about 3,000 pictures a day, and there are 6 of them. Design the system. Where do the examples come from, what's the target for the recall, how do you handle the 20 million, and how do you know what you're missing?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. Do the calculation first.** 20 million pictures, so about 100 cracks per month. The people can look at $6 \cdot 3{,}000 \cdot 22 \approx 400{,}000$ pictures: 2%. So the system must throw away 98% of the pictures and still keep (nearly) all of the cracks. The question isn't *\"crack or no crack?\"*, but *\"which 2% does a human look at?\"* That's much easier!

**2. Several stages.**

- *Cheap and coarse:* a small network that throws away the obviously perfect rails (90%), with a recall above 99.9%.
- *Expensive and exact:* a large network for the rest.
- *Human:* the most suspicious 2%.
- Measurement on site with ultrasound for what the human considers possible.

**3. More from 340 cracks.** Not SMOTE: the mean of two photos isn't a photo. Instead:

- Rotate, mirror, brighten, blur: real variations of real cracks.
- Cut out real cracks and paste them into pictures of healthy rails.
- *The same crack in earlier months!* The train passed there before. Go back in the archive: at what point could it already have been seen? That gives you perhaps 2,000 pictures, and above all *early* cracks, which are the most valuable ones.
- Ask other railway companies.

**4. The healthy pictures.** You don't need 20 million. But not any old ones, either: the *difficult* ones. Shadows, scratches, wet leaves, welding seams. Train, look at the false alarms, take exactly those into the training, train again (*hard negative mining*).

**5. The target.** *\"No missed crack\"* is a wish, not a target. Say it like this: *a crack longer than 5 mm that's been photographed three times is missed in fewer than 1 of 1,000 cases.* The three passes help enormously: if a single picture is missed with 10%, then three (if they were independent) with 0.1%. But they aren't independent: in the same shadow, it's missed three times.

**6. How do you know what you're missing?** Three ways: let people look at 2,000 *random* pictures from the discarded ones every month. (With 1 in 200,000, they'll find nothing there; so you can only say: not many.) Compare with the ultrasound measurements that happen anyway once a year: which cracks found there did the cameras have in the picture? And secretly put known crack pictures into the stream: does the system find them, *and does the tired human?*

**7. The human after 2,999 healthy pictures.** He no longer sees the crack. Mix in known cases, short shifts, two people for the most suspicious ones.

**8. Nothing is switched off.** The old inspections continue for at least a year. The system may find *more*, but it mustn't be a reason for looking less.

Points 1 and 6 decide. If you don't know what you're missing, you don't know anything."""),
], keep=3)
c.maths([
    (r"SMOTE between $(2, 10)$ and $(6, 2)$ with the random number $0.75$. What's the *first* coordinate of the new example?", "5", 0.001, r"$2 + 0.75 \cdot 4$"),
    (r"A fraud over 900 with the probability 2%. What's the expected loss if you let it through?", "18", 0.001, r"$0.02 \cdot 900$"),
    (r"A share of 4% positives. How many positives do you expect among 250 random rows?", "10", 0.001, r"$0.04 \cdot 250$"),
    (r"The frauds were given the weight 20. By how much does the intercept of a logistic regression rise, roughly? (2 decimals)", "3", 0.005, r"$\ln 20$"),
], keep=5)
c.coding([
    ("Write `who_to_call(cases, price, calls)`: `cases` is a list of tuples `(name, probability, amount)`. Calling costs `price` in any case, and prevents the loss. Only call if the expected loss `probability · amount` is larger than `price`. Return the names, the one with the largest expected loss first, and at most `calls` of them.",
     "def who_to_call(cases, price, calls):\n    # TODO\n    pass\n\nprint(who_to_call([('a', 0.5, 20), ('b', 0.01, 4000), ('c', 0.2, 100)], 5, 2))",
     "def who_to_call(cases, price, calls):\n    worth = [(p * amount, name) for name, p, amount in cases if p * amount > price]\n    worth.sort(key=lambda w: -w[0])\n    return [name for _, name in worth[:calls]]\n\nprint(who_to_call([('a', 0.5, 20), ('b', 0.01, 4000), ('c', 0.2, 100)], 5, 2))",
     "_c = [('a', 0.5, 20), ('b', 0.01, 4000), ('c', 0.2, 100)]\nassert who_to_call(_c, 5, 2) is not None, 'nothing is returned yet'\nassert who_to_call(_c, 5, 2) == ['b', 'c'], 'not the most suspicious ones, but the most expensive ones'\nassert who_to_call(_c, 5, 9) == ['b', 'c', 'a']\nassert who_to_call(_c, 15, 9) == ['b', 'c'], 'a is not worth a call any more'\nassert who_to_call(_c, 50, 9) == []",
     ["First calculate the expected loss of each case.", "Filter, sort, cut off."]),
], keep=2)
s = c.block("u-summary")["data"]["points"]
for p in ("SMOTE invents examples between two rare ones. It rarely beats the simple calculated threshold.", "What's missing are rare cases, not balance. Collect them.", "If every case has its own price, sort by expected loss."):
    if p not in s:
        s.append(p)
c.save()
