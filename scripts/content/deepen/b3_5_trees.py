"""
Deepens B3.5 Decision Trees: a whole tree by hand, entropy and regression by hand, pruning, categories, importance.

Run from the repo root (needs scikit-learn):  python3 scripts/content/deepen/b3_5_trees.py
"""
from deepen_kit import *  # noqa: F403

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
ROWS = [(16, 30, "chai"), (18, 60, "chai"), (20, 20, "lassi"), (22, 50, "chai"), (27, 40, "lassi"), (30, 25, "lassi"), (32, 65, "chai"), (35, 35, "lassi")]


def gini(rows):
    return 1 - sum((sum(r[2] == c for r in rows) / len(rows)) ** 2 for c in {r[2] for r in rows})


def gain(rows, f, t):
    a, b = [r for r in rows if r[f] <= t], [r for r in rows if r[f] > t]
    return gini(rows) - (len(a) * gini(a) + len(b) * gini(b)) / len(rows)


def middles(rows, f):
    v = sorted(r[f] for r in rows)
    return [(a + b) / 2 for a, b in zip(v, v[1:])]


AGE = [[f"age ≤ {t:g}", f"{gain(ROWS, 1, t):.3f}"] for t in middles(ROWS, 1)]
TEMP = [[f"temperature ≤ {t:g}", f"{gain(ROWS, 0, t):.3f}"] for t in middles(ROWS, 0)]
assert max(AGE + TEMP, key=lambda r: float(r[1])) == ["age ≤ 45", "0.300"]
YOUNG = [r for r in ROWS if r[1] <= 45]
assert len(YOUNG) == 5 and near(gini(YOUNG), 0.32, 1e-9) and near(gain(YOUNG, 0, 18), 0.32, 1e-9)
H = lambda *p: -sum(q * np.log2(q) for q in p if q)
assert near(H(0.2, 0.8), 0.722, 0.0005) and near(1 - 5 / 8 * H(0.2, 0.8), 0.549, 0.0005)
Y = np.array([2, 2.5, 2, 5, 5.5, 5])
sse = lambda v: float(((v - v.mean()) ** 2).sum())
REG = [[f"after point {k}", f"{Y[:k].mean():.2f} | {Y[k:].mean():.2f}", f"{sse(Y[:k]):.2f} + {sse(Y[k:]):.2f}", f"{sse(Y[:k]) + sse(Y[k:]):.2f}"] for k in range(1, 6)]
print("regression", round(sse(Y), 2), REG)
assert near(sse(Y), 13.83, 0.005) and near(sse(Y[:3]), 1 / 6, 1e-6)
cost = lambda alpha: [11 + 4 * alpha, 11 + 3 * alpha, 20 + 2 * alpha, 40 + alpha]
assert int(np.argmin(cost(5))) == 1 and int(np.argmin(cost(10))) == 2 and int(np.argmin(cost(25))) == 3 and cost(10) == [51, 41, 40, 50]


# ---------------------------------------------------------------------------
# Real experiments
# ---------------------------------------------------------------------------
def world(n, seed):
    """Cold: chai. Otherwise lassi, except for older people. With some chance in it."""
    r = np.random.default_rng(seed)
    X = np.c_[r.uniform(15, 40, n), r.uniform(18, 80, n), r.uniform(10, 90, n)]
    p = np.where(X[:, 0] <= 24, 0.1, np.where(X[:, 1] > 60, 0.2, 0.85))
    return X, (r.random(n) < p).astype(int), np.maximum(p, 1 - p).mean()


tree = lambda **k: DecisionTreeClassifier(random_state=0, **k)
runs, imp = [], []
for s in range(20):
    X, y, _ = world(400, s)
    Xt, yt, best = world(4000, 1000 + s)
    full = tree().fit(X, y)
    depth = GridSearchCV(tree(), {"max_depth": range(1, 11)}, cv=5).fit(X, y).best_estimator_
    alphas = np.unique(full.cost_complexity_pruning_path(X, y).ccp_alphas.clip(0))
    pruned = GridSearchCV(tree(), {"ccp_alpha": alphas}, cv=5).fit(X, y).best_estimator_
    line = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)
    runs.append([v for m in (full, depth, pruned) for v in (m.get_n_leaves(), m.score(X, y), m.score(Xt, yt))] + [line.score(X, y), line.score(Xt, yt), best])
    number = np.random.default_rng(s).permutation(400)
    imp.append([m.fit(np.c_[X, number], y).feature_importances_ for m in (tree(), tree(max_depth=3))])
R = np.mean(runs, axis=0)
IMP = np.mean(imp, axis=0)
print("runs", R.round(3), "\nimportance", IMP.round(2))
pc = lambda v: f"{100 * v:.0f}%"
assert R[1] == 1 and near(R[2], 0.75, 0.01) and near(R[5], 0.85, 0.01) and near(R[8], 0.85, 0.01) and near(R[11], 0.86, 0.01)
assert IMP[0][3] > 0.08 and IMP[1][3] < 0.03

CODE_GROW = """rows = [(16, 30, 'chai'), (18, 60, 'chai'), (20, 20, 'lassi'), (22, 50, 'chai'),
        (27, 40, 'lassi'), (30, 25, 'lassi'), (32, 65, 'chai'), (35, 35, 'lassi')]
names = ['temperature', 'age']

def gini(group):
    share = sum(r[2] == 'chai' for r in group) / len(group)
    return 2 * share * (1 - share)

def grow(group, indent=''):                                   # the function calls itself for both halves
    best = (0, None, None)
    for f in range(2):
        values = sorted(r[f] for r in group)
        for a, b in zip(values, values[1:]):
            t = (a + b) / 2
            left, right = [r for r in group if r[f] <= t], [r for r in group if r[f] > t]
            if left and right:
                after = (len(left) * gini(left) + len(right) * gini(right)) / len(group)
                best = max(best, (round(gini(group) - after, 6), f, t), key=lambda c: c[0])
    gain, f, t = best
    if f is None:                                             # nothing gets purer any more: a leaf
        print(f'{indent}-> {group[0][2]} ({len(group)})')
        return
    print(f'{indent}{names[f]} <= {t:g}?   gain {gain:.3f}')
    grow([r for r in group if r[f] <= t], indent + '    yes ')
    grow([r for r in group if r[f] > t], indent + '    no  ')

grow(rows)"""

CODE_WORK = """import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier, export_text

def world(n, seed):                                           # cold: chai. Otherwise lassi, except for older people
    r = np.random.default_rng(seed)
    X = np.c_[r.uniform(15, 40, n), r.uniform(18, 80, n), r.uniform(10, 90, n)]
    p = np.where(X[:, 0] <= 24, 0.1, np.where(X[:, 1] > 60, 0.2, 0.85))
    return X, (r.random(n) < p).astype(int)
X, y = world(400, 1)
X_new, y_new = world(4000, 99)

full = DecisionTreeClassifier(random_state=0).fit(X, y)
path = full.cost_complexity_pruning_path(X, y)                # all the prices at which a branch falls
print('prices to try:', len(path.ccp_alphas))
search = GridSearchCV(DecisionTreeClassifier(random_state=0), {'ccp_alpha': np.unique(path.ccp_alphas.clip(0))}, cv=5).fit(X, y)
pruned = search.best_estimator_
for name, m in (('no limit', full), ('pruned', pruned)):
    print(f'{name:<9} {m.get_n_leaves():>3} leaves   training {m.score(X, y):.0%}   new customers {m.score(X_new, y_new):.0%}')
print(export_text(pruned, feature_names=['temperature', 'age', 'income'], decimals=0))
print('importance:', dict(zip(['temperature', 'age', 'income'], pruned.feature_importances_.round(2).tolist())))"""

c = Chapter("classification", "05-decision-trees")
c.after("u-story", callout("u-map", "key-idea", "What this chapter is about", r"""
A decision tree is the only model in this course that you can print on a card. In five parts, you'll learn to build one with a pencil, and to stop it from learning nonsense:

1. **The first question:** how mixed is a group, and which question tidies it up best?
2. **A whole tree by hand,** and the same with entropy.
3. **When to stop:** limits, and pruning step by step.
4. **Trees for numbers.**
5. **Real data:** categories, gaps, and which feature matters.

You need shares and probabilities (A5.1) and overfitting (B1.3). A good place for a break is after part 3."""))
c.label({"u-def": "Part 1: Questions, branches, leaves", "u-reg": "Part 4: Trees for numbers", "u-depth": "Part 3: When should it stop asking?", "u-entropy": "Entropy: the same idea in bits"})

c.after("u-fill",
    callout("u-whole", "key-idea", "Part 2: A whole tree, with a pencil", r"""
Up to now, somebody else has chosen the questions for you. Now we do everything ourselves, for eight new customers (temperature, age, drink):

- **Chai:** (16°, 30), (18°, 60), (22°, 50), (32°, 65)
- **Lassi:** (20°, 20), (27°, 40), (30°, 25), (35°, 35)

Four and four, so $G = 0.5$. There are 8 different temperatures, so 7 middles between neighbours, and the same for the age: **14 possible questions**. The computer calculates the gain for every single one. No trick, just diligence."""),
    compare("u-table-gains", "All 14 questions and their gains", ["Question about age", "Gain", "Question about temperature", "Gain "], [a + b for a, b in zip(AGE, TEMP)]),
    worked("u-we-whole", "From the table to the finished tree", [
        ("Check one row yourself", r"Age ≤ 45: on the left 20, 25, 30, 35, 40 years: 1 chai, 4 lassi. $G_L = 1 - 0.2^2 - 0.8^2 = 0.32$. On the right 50, 60, 65: 3 chai, $G_R = 0$. Afterwards $\frac58 \cdot 0.32 + \frac38 \cdot 0 = 0.2$. Gain $0.3$ ✓."),
        ("The first question", r"It's the largest number in the table. So: *age ≤ 45?* On the right, everybody drinks chai: a finished leaf."),
        ("Now forget the right side", r"In the left group, there are 5 people, and the whole search starts again *with only them*: 4 temperatures and 4 ages to try."),
        ("The second question", r"The only chai drinker there was at the stall at 16°, the coldest of the five. *Temperature ≤ 18?* makes both groups pure: gain $0.32$. No other question can do that."),
        ("The tree", r"*Older than 45? Chai. Otherwise: up to 18°? Chai. Otherwise lassi.* All eight are right."),
        ("Look at the 18°", r"The neighbours were 16° and 20°, so 18° is the middle. With so few customers, it could just as well be 17° or 19°. Thresholds from small data look more exact than they are.")],
        "That's the entire training of a decision tree: fill in a table, take the largest number, and start again in both halves."),
    quick("u-qc-count", "A feature has 101 different values in the training data. How many thresholds does the algorithm have to try for it?", "100", r"One between each pair of neighbours: $101 - 1 = 100$."))

c.after("u-viz-imp",
    worked("u-we-entropy", "The same first question, measured in bits", [
        ("Before", r"4 chai, 4 lassi: $-\frac12\log_2\frac12 - \frac12\log_2\frac12 = 1$ bit."),
        ("Left (1 chai, 4 lassi)", r"$-0.2 \cdot \log_2 0.2 - 0.8 \cdot \log_2 0.8 = 0.2 \cdot 2.322 + 0.8 \cdot 0.322 = 0.722$."),
        ("Right (3 chai)", r"Pure: $0$."),
        ("Afterwards", r"$\frac58 \cdot 0.722 + \frac38 \cdot 0 = 0.451$."),
        ("Information gain", r"$1 - 0.451 = 0.549$ bits. With Gini, it was $0.3$. The numbers are different, but the *order* of the questions is nearly always the same, and only the order counts.")],
        "Never compare a Gini gain with an entropy gain: they're two different units, like metres and feet."))

c.after("u-viz-reg",
    compare("u-table-reg", "Six points with the values 2, 2.5, 2, 5, 5.5, 5: where do we cut?", ["Cut", "Mean left | right", "Squared error left + right", "Together"], REG),
    worked("u-we-reg", "One row of this table by hand", [
        ("Without a cut", r"The mean of all six is $\frac{22}{6} = 3.67$. The squared error: $13.83$."),
        ("Cut after point 3, left", r"$2, 2.5, 2$: mean $2.17$. Errors $-0.17, \; 0.33, \; -0.17$. Squared and added: $0.17$."),
        ("Right", r"$5, 5.5, 5$: mean $5.17$, and again $0.17$."),
        ("Together", r"$0.33$ instead of $13.83$. The smallest sum of all the rows, so this is the cut."),
        ("What the tree predicts", r"Up to 3.5: $2.17$. Above: $5.17$. For $x = 100$, too: $5.17$. A tree has no idea of a trend.")],
        "It's the same table as before, only with \"squared error\" instead of \"impurity\". And the difference to the error without a cut is the gain."))

c.after("u-viz-loss",
    callout("u-prune", "definition", "Pruning: every leaf costs money", r"""
Stopping early has a disadvantage: sometimes a weak question is only the preparation for an excellent one (you'll see an example below). So it's often better to let the tree grow completely, and to cut it back *afterwards*.

But which branches have to go? **[[Cost-complexity pruning]]** gives each leaf a price $\alpha$:

$$\text{cost} = \text{mistakes} + \alpha \cdot \text{number of leaves}$$

A branch may stay if it saves more mistakes than its additional leaves cost. For each branch, you can calculate the price at which it falls:

$$\alpha = \frac{\text{mistakes without the branch} - \text{mistakes with it}}{\text{number of leaves that disappear}}$$

You always cut off the branch with the *smallest* $\alpha$ first: the *weakest link*. In this way, you get a short list of trees, from the full one down to a single leaf. Cross-validation chooses among them."""),
    worked("u-we-prune", "Pruning with a pencil", [
        ("The full tree", r"100 customers, 60 chai and 40 lassi. The first question divides them into **L** (45 chai, 5 lassi) and **R** (15 chai, 35 lassi). L is divided again into (30, 0) and (15, 5), and R into (12, 3) and (3, 32). Four leaves."),
        ("Count the mistakes", r"Each leaf predicts its majority: $0 + 5 + 3 + 3 = 11$ mistakes."),
        ("What does the question in L save?", r"Without it, L is one leaf with 5 mistakes. With it: $0 + 5 = 5$. It saves *nothing*: $\alpha = \frac{5 - 5}{1} = 0$. (The groups did get purer, but the prediction is chai in both.) Off it goes, even for free."),
        ("And the question in R?", r"Without it 15 mistakes, with it $3 + 3 = 6$: $\alpha = \frac{15 - 6}{1} = 9$."),
        ("The first question", r"After cutting L, there are 3 leaves with 11 mistakes. A single leaf would have 40: $\alpha = \frac{40 - 11}{2} = 14.5$."),
        ("The weakest link first", r"R falls at $\alpha = 9$, leaving 2 leaves with $5 + 15 = 20$ mistakes. Then the first question at $\frac{40 - 20}{1} = 20$."),
        ("The list", r"Price below 9: 3 leaves. From 9 to 20: 2 leaves. Above 20: only the root. Check for $\alpha = 10$: $11 + 30 = 41$, $\; 20 + 20 = \mathbf{40}$, $\; 40 + 10 = 50$ ✓.")],
        "scikit-learn does the same, but it counts the Gini impurity instead of the mistakes. So its prices are small numbers such as 0.004."),
    compare("u-table-limits", "400 customers with some chance in their choices, 20 repetitions", ["Model", "Leaves (mean)", "Training", "New customers"], [
        ["no limit", f"{R[0]:.0f}", pc(R[1]), pc(R[2])], ["depth by cross-validation", f"{R[3]:.1f}", pc(R[4]), pc(R[5])], ["pruned by cross-validation", f"{R[6]:.1f}", pc(R[7]), pc(R[8])], ["logistic regression", "–", pc(R[9]), pc(R[10])]]),
    worked("u-we-limits", "Reading the table", [
        ("The world", r"Up to 24°: chai. Above: lassi, but people over 60 stay with chai. Nobody keeps to it completely, so even somebody who knows the rule only gets " + pc(R[11]).replace("%", r"\%").join("$$") + "."),
        ("Without a limit", rf"${R[0]:.0f}$ leaves for a rule that needs 3! Perfect in training, and on new customers, ten points are lost."),
        ("With a limit", rf"Both ways get to about ${100 * R[5]:.0f}\%$: nearly as good as knowing the rule."),
        ("Which of the two?", r"Here it makes no difference. Pruning finds the smaller tree. The limit for the depth is easier to explain. Take whichever you like, but take one."),
        ("Logistic regression", rf"Only ${100 * R[10]:.0f}\%$. *Lassi if it's warm AND you're young* isn't a straight line. The tree finds such an \"and\" by itself.")],
        "If the truth really were a straight line, the result would be the other way round. So always try both."))

c.after("u-qc",
    callout("u-real", "definition", "Part 5: Categories, gaps, and important features", r"""
**Categories.** *Which festival is it?* There's no order in it, so \"≤\" makes no sense. The question is then: which festivals go to the left? With $k$ categories, there are $2^{k-1} - 1$ ways to divide them. With 20 cities, that's more than 500,000!

For two classes (or numbers as the target), there's a wonderful shortcut: **sort the categories by their mean target, and then only cut this row.** It's been proven that the best division is always among these $k - 1$ cuts. LightGBM and CatBoost use this idea. scikit-learn's trees can't read categories: there, you need one-hot or target encoding (B6.1).

**Gaps.** What does a tree do with a customer whose age is unknown? It can simply *try out* at each question whether the ones with a gap should go to the left or to the right, and take the better one. So you don't have to fill in anything. Newer versions of scikit-learn, XGBoost and LightGBM do this by themselves.

**Which feature matters?** Add up the gain of all the questions about a feature, each one weighted by the share of examples that reach it. Then scale so that the sum is 1. That's the **[[feature importance]]** of a tree."""),
    worked("u-we-cat", "Four festivals, three cuts", [
        ("The data", r"Share of lassi: Holi 80%, Diwali 20%, Eid 60%, no festival 10%."),
        ("All the divisions", r"$2^{4-1} - 1 = 7$: {Holi} against the rest, {Diwali} against the rest, {Holi, Diwali} against {Eid, none}, ..."),
        ("Sort", r"None 10%, Diwali 20%, Eid 60%, Holi 80%."),
        ("Only cut this row", r"{none} | {Diwali, Eid, Holi}, or {none, Diwali} | {Eid, Holi}, or {none, Diwali, Eid} | {Holi}. Three instead of seven."),
        ("Why is that enough?", r"A division such as {none, Holi} | {Diwali, Eid} mixes the lowest with the highest. Swap Holi and Diwali, and both sides become purer.")],
        "But be careful: a category with only 2 customers has a mean of 0%, 50% or 100% by pure chance, and lands at the edge of the row."),
    worked("u-we-importance", "The importance in our tree of eight customers", [
        ("The first question", r"Age, gain $0.3$. All 8 of 8 customers reach it: $1 \cdot 0.3 = 0.3$."),
        ("The second question", r"Temperature, gain $0.32$. Only 5 of 8 reach it: $\frac58 \cdot 0.32 = 0.2$."),
        ("Together", r"$0.5$. That's exactly the impurity at the beginning, because all the leaves are pure in the end."),
        ("Scale", r"Age $\frac{0.3}{0.5} = 60\%$, temperature $\frac{0.2}{0.5} = 40\%$.")],
        "It says how much this tree has used a feature, and not whether the feature is a cause."),
    compare("u-table-imp", "We secretly add a random customer number. Its importance?", ["", "temperature", "age", "income (useless)", "customer number (useless)"], [
        ["tree without a limit"] + [pc(v) for v in IMP[0]], ["tree with depth 3"] + [pc(v) for v in IMP[1]]]),
    predict("u-prediction-imp", "Look at the first row. Why do two useless columns get so much importance in the tree without a limit?", ["They're secretly useful", "Deep down in the tree, only a few customers are left, and one of many random thresholds always separates them", "The importance is calculated incorrectly", "Because they aren't scaled"], 1,
        "The deep questions learn chance by heart, and each one collects a little gain. In the tree with depth 3, there are hardly any such questions. A more honest measure is the *permutation importance* on new data (B4.1)."))

d = c.block("u-deeper")
i = d["content"].find("Why not simply stop at the first split")
if i > 0:
    d["content"] = d["content"][d["content"].index("**Gini and the squared error.**"):]
d["title"] = "Gini is no accident, and what a tree costs"

c.after("r-code-stump", runnable("r-code-grow", "The complete tree grows by itself", CODE_GROW, ()))
c.after("r-code-unstable", runnable("r-code-work", "The way you'd do it at work: prune, compare, print the rules", CODE_WORK, ("numpy", "scikit-learn")))
c.practices([
    ("calculator", r"A full tree has 4 leaves. The root has 200 customers: 120 stay, 80 leave. The first question gives A (100 stay, 20 leave) and B (20 stay, 60 leave). A is divided into (70, 2) and (30, 18), and B into (15, 10) and (5, 50). Prune it by hand: which question falls at which price, counted in mistakes? Which tree is the cheapest for $\alpha = 7$?",
     r"""**The full tree:** mistakes $2 + 18 + 10 + 5 = 35$ with 4 leaves.

**The question in A:** without it, A predicts *stay* and makes 20 mistakes. With it, $2 + 18 = 20$. Both halves still predict *stay*! $\alpha = 0$. It falls first.

**The question in B:** without it, B predicts *leave* and makes 20 mistakes. With it: the left half (15, 10) predicts *stay*, 10 mistakes, and the right one 5. So $15$. $\alpha = \frac{20 - 15}{1} = 5$.

**The first question** (after both cuts): 2 leaves with $20 + 20 = 40$ mistakes. A single leaf: 80. $\alpha = \frac{80 - 40}{1} = 40$.

**The list:** below 5: 3 leaves (35 mistakes). From 5 to 40: 2 leaves (40 mistakes). Above: 1 leaf (80).

**For $\alpha = 7$:** $35 + 21 = 56$ against $40 + 14 = \mathbf{54}$ against $80 + 7 = 87$. So two leaves: only the first question remains.

**A thought about it:** the question in A is useless for the *yes/no* prediction, but not worthless. In the first half, 3% leave, and in the second one, 38%. If you want to call the 50 customers most at risk, you'd like to keep it! That's why scikit-learn prunes with the impurity and not with the mistakes."""),
    ("help", "**An open problem. There's no recipe this time.** In 60 village health posts, nurses with little training decide every day whether a child with a fever must be taken to hospital (4 hours away) or can be treated at home. You have 8,000 old records with 30 columns, and a doctor's later judgement: *it was serious* (6%) or not. You're to design a card with at most 5 questions. How do you build it? What do you do about the different costs of the two mistakes, about the fact that some measurements aren't available everywhere, and how do you find out whether the card is really better than what the nurses do now?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. Only questions that can really be answered there.** Before any tree: strike out all the columns that need a laboratory, and those that were only filled in *at the hospital* (that's a leak, B1.2). What's left is perhaps: age, days of fever, breaths per minute, drinks or not, cramps, stiff neck.

**2. The mistakes don't cost the same.** A child sent away who is seriously ill may die. A journey for nothing costs a day and money. Decide on a ratio *with the doctors*, for example 1 : 50, and give the serious cases this weight in training (`class_weight`). The question is then not *\"which is more likely?\"* (always *not serious*: 94%!), but *\"is the risk in this leaf above 2%?\"*. Write the risk in each leaf on the card.

**3. A small tree, but not blindly.** Depth 3 or 4, and at least 100 children per leaf, so that the risk in it means something. Trees are unstable: build 50 trees from random samples, and see which first questions keep coming up. Let the doctors choose among equally good ones. *Breathing fast?* is better than *weight ≤ 7.35 kg*.

**4. Round thresholds.** *More than 48.5 breaths* becomes *more than 50*. Check how much that costs: usually nothing.

**5. Compare with the simplest thing.** There are already such cards, for example those of the WHO for childhood illnesses. If yours isn't clearly better than that, take the tested one.

**6. Testing.** Divide by *health posts*, not by children. Count: how many serious cases are missed (this must be close to 0), and how many journeys are for nothing? Then a trial: half of the posts get the card, drawn by lot, half don't yet. And compare with the *nurses' present decisions*, not with a perfect world.

**7. The card isn't the boss.** The most important line stands at the bottom: *If you're worried, send the child, whatever the card says.* And someone has to look at every missed case.

Points 2 and 7 decide. A model with 95% accuracy that never sends anybody to hospital would be the worst card of all."""),
], keep=3)
c.maths([
    (r"A feature has 40 different values. How many thresholds does the algorithm try for it?", "39", 0.001, "The middles between neighbours."),
    (r"A group has 2 chai and 6 lassi. What's its entropy in bits? (3 decimals)", "0.811", 0.001, r"$-0.25\log_2 0.25 - 0.75\log_2 0.75$"),
    (r"Regression: a cut gives the groups $(1, 3)$ and $(10, 10, 13)$. What's the sum of the squared errors around the two means?", "8", 0.001, r"Means 2 and 11: $1 + 1$ and $1 + 1 + 4$."),
    (r"A branch with 4 leaves makes 6 mistakes. As a single leaf, it would make 18. At which price $\alpha$ per leaf is it cut off?", "4", 0.001, r"$\frac{18 - 6}{4 - 1}$"),
], keep=5)
c.coding([
    ("Write `best_cut(x, y)` for a regression tree: `x` is sorted, and all its values are different. Return the pair `(threshold, error)` with the smallest sum of squared errors around the two means. The threshold is the middle between two neighbours. Round the error to 3 decimals.",
     "def best_cut(x, y):\n    # TODO\n    pass\n\nprint(best_cut([1, 2, 3, 4, 5, 6], [2, 2.5, 2, 5, 5.5, 5]))",
     "def error(values):\n    mean = sum(values) / len(values)\n    return sum((v - mean) ** 2 for v in values)\n\ndef best_cut(x, y):\n    options = []\n    for k in range(1, len(x)):\n        options.append((error(y[:k]) + error(y[k:]), (x[k - 1] + x[k]) / 2))\n    smallest, threshold = min(options)\n    return threshold, round(smallest, 3)\n\nprint(best_cut([1, 2, 3, 4, 5, 6], [2, 2.5, 2, 5, 5.5, 5]))",
     "assert best_cut([1, 2], [0, 1]) is not None, 'nothing is returned yet'\nassert best_cut([1, 2, 3, 4, 5, 6], [2, 2.5, 2, 5, 5.5, 5]) == (3.5, 0.333)\nassert best_cut([1, 2], [5, 9]) == (1.5, 0)\nassert best_cut([0, 10, 20, 30], [1, 7, 7, 7]) == (5, 0), 'the groups may have different sizes'\nassert best_cut([1, 2, 4, 8], [1, 3, 10, 14]) == (3, 10)",
     ["Write a helper that gives the squared error of a list around its mean.", "Try each k from 1 to len(x) − 1: the first k values go to the left."]),
], keep=2)
c.glossary(("Cost-complexity pruning", "Growing a full tree and cutting it back: each leaf has a price, and the branch that saves the fewest mistakes per leaf goes first."),
           ("feature importance", "How much all the questions about one feature have lowered the impurity of a tree. The sum over all the features is 1."))
s = c.block("u-summary")["data"]["points"]
s[4] = "Without a limit, a tree learns the training data by heart. Limit the depth, or prune: the branch that saves the least per leaf goes first."
for p in ("For numbers, the tree lowers the squared error, and each leaf predicts the mean.", "Categories: sort them by their mean target, then cut. Gaps: try out which side is better."):
    if p not in s:
        s.insert(5, p)
c.save()
