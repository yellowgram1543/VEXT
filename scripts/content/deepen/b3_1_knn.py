"""
Deepens B3.1 k-Nearest Neighbours: a distance for every kind of data (words, places, time profiles, mixed tables), and the curse measured.

Run from the repo root:  python3 scripts/content/deepen/b3_1_knn.py
"""
from deepen_kit import *  # noqa: F403

import numpy as np

# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------


def edit_table(a, b):
    D = [[i + j if i * j == 0 else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    return D


def haversine(a, b, c, d):
    a, b, c, d = map(math.radians, (a, b, c, d))
    return 2 * 6371 * math.asin(math.sqrt(math.sin((c - a) / 2) ** 2 + math.cos(a) * math.cos(c) * math.sin((d - b) / 2) ** 2))


EDIT = edit_table("lasi", "lassi")
KITTEN = edit_table("masala", "mesla")
assert EDIT[-1][-1] == 1 and KITTEN[-1][-1] == 2 and edit_table("chai", "chia")[-1][-1] == 2
assert near(haversine(0, 10, 0, 11), 111.2, 0.05) and near(haversine(60, 10, 60, 11), 55.6, 0.05) and near(haversine(25.6, 85.1, 12.97, 77.59), 1609, 1) and near(haversine(25.6, 85.1, 28.6, 77.2), 850, 1)
_g = lambda label, value=0, mark=False: {"value": value, "label": str(label), "highlight": mark}
W1, W2 = "masala", "mesla"
PATH = {(0, 0), (1, 1), (2, 2), (3, 3), (4, 3), (5, 4), (6, 5)}
GRID = [[_g(" "), _g(" ")] + [_g(ch) for ch in W2]] + [[_g(W1[i - 1] if i else " ")] + [_g(KITTEN[i][j], 2 if (i, j) in PATH else 0) for j in range(len(W2) + 1)] for i in range(len(W1) + 1)]
assert [KITTEN[i][j] for i, j in sorted(PATH)] == [0, 0, 1, 1, 2, 2, 2]
A, B, C = np.array([6, 0, 0, 0]), np.array([0, 6, 0, 0]), np.array([0, 0, 0, 6])
emd = lambda p, q: np.abs(np.cumsum(p / p.sum() - q / q.sum())).sum()
assert emd(A, B) == 1 and emd(A, C) == 3 and np.linalg.norm(A - B) == np.linalg.norm(A - C)
assert near(emd(np.array([5, 3, 2]), np.array([2, 3, 5])), 0.6)
assert near((10 / 1 + 20 / 2 + 60 / 4) / (1 + 1 / 2 + 1 / 4), 20)
assert near((10 / 60 + 0.5 + 1 + 0) / 4, 0.417, 0.001)


# ---------------------------------------------------------------------------
# Real experiments
# ---------------------------------------------------------------------------
def shops(n, r):
    """12 sales per shop, sorted into the 24 hours of the day. Kind 0: a busy hour around 7, kind 1: around 14. Each shop is shifted a bit."""
    y = r.integers(0, 2, n)
    peak = np.where(y == 0, 7, 14) + r.normal(0, 2, n)
    hours = np.clip(np.round(peak[:, None] + r.normal(0, 0.4, (n, 12))), 0, 23).astype(int)
    return np.array([np.bincount(h, minlength=24) / 12 for h in hours]), y


SHOP = []
for n in (10, 20, 40):
    e, w = [], []
    for s in range(40):
        r = np.random.default_rng(s)
        X, y = shops(n, r)
        Xt, yt = shops(400, r)
        for D, out in ((((Xt[:, None] - X[None]) ** 2).sum(-1), e), (np.abs(Xt.cumsum(1)[:, None] - X.cumsum(1)[None]).sum(-1), w)):
            near3 = np.argsort(D, axis=1, kind="stable")[:, :3]
            out.append(((y[near3].mean(1) > 0.5) == yt).mean())
    SHOP.append([str(n), pc(np.mean(e)), pc(np.mean(w))])
print("shops", SHOP)
r = np.random.default_rng(0)
CURSE = []
for d in (2, 10, 100, 1000):
    q = []
    for _ in range(50):
        D = np.sqrt(((r.random((1000, d)) - r.random(d)) ** 2).sum(1))
        q.append((D.min(), D.mean(), D.max()))
    lo, mid, hi = np.mean(q, 0)
    CURSE.append([f"{d:,}", f"{lo:.2f}", f"{mid:.2f}", f"{hi:.2f}", pc(lo / mid)])
print("curse", CURSE)

CODE_EDIT = """def edit_distance(a, b):
    row = list(range(len(b) + 1))                             # from the empty word: insert every letter
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(row[j] + 1,                        # delete x
                           new[j - 1] + 1,                    # insert y
                           row[j - 1] + (x != y)))            # keep it or replace it
        row = new
    return row[-1]

def by_words(typed, name):                                    # every typed word looks for its best partner
    return sum(min(edit_distance(w, v) for v in name.split()) for w in typed.split())

menu = ['masala chai', 'ginger chai', 'lemon tea', 'mango lassi', 'sweet lassi', 'filter coffee']
print('typed         whole text            word by word')
for typed in ('masla chay', 'mengo lasi', 'cofee', 'tea lemon'):
    a = min(menu, key=lambda name: edit_distance(typed, name))
    b = min(menu, key=lambda name: by_words(typed, name))
    print(f'{typed:<13} {a:<14} ({edit_distance(typed, a)})    {b:<14} ({by_words(typed, b)})')"""

CODE_WORK = """import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import BallTree, KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_digits(return_X_y=True)                           # 1,797 handwritten digits, 64 pixels each
X, X_test, y, y_test = train_test_split(X, y, test_size=0.4, stratify=y, random_state=0)
grid = {'n_neighbors': [1, 3, 5, 9, 15], 'weights': ['uniform', 'distance'], 'metric': ['euclidean', 'manhattan', 'cosine']}
search = GridSearchCV(KNeighborsClassifier(), grid, cv=5).fit(X, y)
print('best settings:', search.best_params_)
print(f'on new digits: {search.score(X_test, y_test):.1%}')
scaled = make_pipeline(StandardScaler(), KNeighborsClassifier(3)).fit(X, y)
print(f'with scaling : {scaled.score(X_test, y_test):.1%}  (all pixels already have the same unit, so scaling does not help here)')

places = {'Patna': (25.59, 85.14), 'Delhi': (28.61, 77.21), 'Kolkata': (22.57, 88.36), 'Mumbai': (19.08, 72.88), 'Bengaluru': (12.97, 77.59), 'Chennai': (13.08, 80.27)}
names = list(places)
tree = BallTree(np.radians(list(places.values())), metric='haversine')
km, who = tree.query(np.radians([places['Bengaluru']]), k=3)
print('nearest to Bengaluru:', [(names[i], round(float(d) * 6371)) for d, i in zip(km[0], who[0])])"""

c = Chapter("classification", "01-k-nearest-neighbors")
c.after("u-story", callout("u-map", "key-idea", "What this chapter is about", r"""
*Tell me who your neighbours are, and I'll tell you who you are.* This is the simplest model there is, and at the same time the heart of modern search engines. Five parts:

1. **The method:** ask the k most similar ones.
2. **What does "similar" mean?** A distance for numbers, words, places, daily rhythms and mixed tables.
3. **How many neighbours?** And do all of them count the same?
4. **Two dangers:** units, and too many features.
5. **When do you take it?**

You need lengths and distances (A2.3). A good place for a break is after part 2."""))
c.label({"u-alg": "Part 1: The method in three steps", "u-dist": "Part 2: What does \"near\" mean?", "u-k": "Part 3: k is the brake", "u-scale": "Part 4: Without scaling, the largest numbers decide"})
c.after("u-we",
    worked("u-we-three", "The same two points, three distances", [
        ("The points", r"$(1, 2)$ and $(4, 6)$. The differences: 3 and 4."),
        ("Manhattan", r"$3 + 4 = 7$. Like a taxi in a city with right-angled streets."),
        ("Euclidean", r"$\sqrt{9 + 16} = 5$. As the crow flies."),
        ("Chebyshev", r"$\max(3, 4) = 4$. Only the largest difference counts. (A king on a chessboard needs 4 moves.)"),
        ("Does it make a difference?", r"Yes! Compare $(5, 0)$ and $(3, 3)$ with the origin. Euclid: $5$ against $4.24$, so $(3, 3)$ is nearer. Manhattan: $5$ against $6$, so $(5, 0)$ is nearer. Another neighbour, another prediction.")],
        "Manhattan forgives one large outlier. Euclid punishes it with its square. With many features, Manhattan is often a bit better."),
    callout("u-edit", "definition", "Words: the edit distance", r"""
How far is *lasi* from *lassi*? There are no numbers to subtract. The **[[edit distance]]** (Levenshtein) counts: how many times must I *insert, delete or replace* one letter until one word becomes the other?

You calculate it with a table. The cell in row $i$ and column $j$ says how much the first $i$ letters of the one word cost to become the first $j$ letters of the other. Each cell looks at its three neighbours, and takes the cheapest way:

$$D_{ij} = \min \begin{cases} D_{i-1,\,j} + 1 & \text{delete} \\ D_{i,\,j-1} + 1 & \text{insert} \\ D_{i-1,\,j-1} + (0 \text{ or } 1) & \text{same letter, or replace} \end{cases}$$

This way of solving a large problem through a table of small ones is called *dynamic programming*. You'll meet it again and again."""),
    viz("u-viz-edit", "From masala to mesla: the coloured way costs 2", "grid", {"rows": 8, "cols": 7, "showLabels": True, "colorScale": {"min": 0, "max": 2, "startColor": "#ffffff", "endColor": "#D9A5E8"}, "cells": GRID}),
    worked("u-we-edit", "Read the table", [
        ("The edge", r"From the empty word to *mes*: insert 3 letters, so 3. That's how the first row and the first column are filled."),
        ("m and m", r"The same letter: take the 0 from diagonally above, and pay nothing."),
        ("a and e", r"Three ways: from above $1 + 1$, from the left $1 + 1$, diagonally $0 + 1$. The cheapest: 1 (*replace a by e*)."),
        ("Bottom right", r"The answer: **2**. Replace the first *a* by *e*, and delete the second one: m**a**s**a**la → mesla."),
        ("Compare fairly", r"2 mistakes in *tea* are a lot, and 2 in *Bhubaneswar* are few. So often you divide by the length of the longer word: $\frac26 = 0.33$.")],
        "Every spell checker, and every comparison of two DNA strands, is based on this table."),
    callout("u-more-dist", "definition", "Places, daily rhythms, and mixed tables", r"""
**Places.** Degrees aren't kilometres! At the equator, one degree of longitude is 111 km, but in Oslo (60° north), only 56 km. The **[[haversine distance]]** measures along the surface of the globe. From Patna to Bengaluru: 1,609 km.

**Daily rhythms, histograms.** Shop A sells everything at 7 o'clock, B at 8, and C at 20 o'clock. For Euclid, B and C are *equally far* from A, because none of the hours overlap. But everybody can see that A and B are nearly the same. The **[[Wasserstein distance]]** asks: imagine each histogram as a heap of sand. *How much sand must I carry how far*, to turn the one heap into the other? From A to B: 1 hour. From A to C: 13 hours.

**Sets** (which products has she bought?): *Jaccard distance* $1 - \frac{\text{in both}}{\text{in at least one}}$ (B7.1).

**Mixed tables** (age, city, yes/no): the *Gower distance*. For each column, a number between 0 and 1: for numbers the difference divided by the range, and for categories 0 if equal, 1 if not. Then take the mean."""),
    worked("u-we-wasser", "Carrying sand, and a mixed customer", [
        ("Two histograms", r"Morning, noon, evening: $P = (0.5, 0.3, 0.2)$ and $Q = (0.2, 0.3, 0.5)$."),
        ("Add up from the left", r"$P$: $0.5, \; 0.8, \; 1$. $\; Q$: $0.2, \; 0.5, \; 1$."),
        ("The differences", r"$0.3 + 0.3 + 0 = 0.6$. That's the Wasserstein distance: $0.3$ of the sand has to be carried two places."),
        ("Why does this work?", r"The difference of the sums after a place is exactly the sand that must be carried *across* the border to the next one."),
        ("Gower: two customers", r"Age 30 and 40 (range 60): $\frac{10}{60} = 0.17$. Income: half of the range apart: $0.5$. Different city: $1$. Both have a card: $0$."),
        ("Together", r"$\frac{0.17 + 0.5 + 1 + 0}{4} = 0.42$.")],
        "kNN needs nothing but a distance. No vectors, no gradients. That's why it works for words, melodies and molecules."),
    compare("u-table-shops", "Early or late shop? 12 sales each, 3 neighbours, 40 repetitions", ["Known shops", "Euclidean distance", "Wasserstein distance"], SHOP),
    worked("u-we-shops", "Reading the table", [
        ("The task", r"Two kinds of shops: a busy hour around 7 or around 14. But each shop is shifted by an hour or two."),
        ("With 10 known shops", rf"Euclid: {SHOP[0][1]}, Wasserstein: {SHOP[0][2]}. If no known shop has sales in exactly the same hours, all are equally far away for Euclid, and it has to guess."),
        ("With 40", rf"{SHOP[2][1]} against {SHOP[2][2]}. With enough data, there's nearly always a shop with the same hours, and the advantage melts away."),
        ("The lesson", r"A good distance is *knowledge*: here, that 7 o'clock lies next to 8. The less data you have, the more this knowledge is worth.")],
        "Before you collect ten times as many examples, think for ten minutes about the distance."),
    compare("u-table-dist", "Which distance for what?", ["Your data", "Distance", "In Python"], [
        ["measurements with units", "Euclidean or Manhattan, after scaling", "metric='euclidean'"], ["embeddings, word counts", "cosine", "metric='cosine'"], ["features that depend on each other", "Mahalanobis (B3.6)", "metric='mahalanobis'"], ["words, codes, DNA", "edit distance", "rapidfuzz"], ["latitude and longitude", "haversine", "metric='haversine' (in radians!)"], ["histograms, daily rhythms", "Wasserstein", "scipy.stats.wasserstein_distance"], ["sets", "Jaccard", "metric='jaccard'"], ["mixed columns", "Gower", "the package gower"]]))
c.after("u-weight", worked("u-we-reg", "kNN for numbers, with and without weights", [
    ("The three neighbours", r"At the distances 1, 2 and 4, with the targets 10, 20 and 60."),
    ("Simple mean", r"$\frac{10 + 20 + 60}{3} = 30$."),
    ("With weights", r"$\frac{10 \cdot 1 + 20 \cdot \frac12 + 60 \cdot \frac14}{1 + \frac12 + \frac14} = \frac{35}{1.75} = 20$. The distant 60 counts less."),
    ("At the edge", r"Beyond the last known example, all the neighbours lie on *one side*. So the prediction is always the mean of the edge. If the values are rising there, it's too low. Weights don't help much against this."),
    ("How sure is it?", r"Look at the spread of the neighbours. $10, 11, 12$ and $1, 11, 21$ both give 11. But only one of the two is worth something.")],
    "Always return the neighbours together with the prediction. No other model explains itself so easily."))
c.after("u-viz-curse",
    compare("u-table-curse", "1,000 random points in a cube. How far away are they from one other point?", ["Number of features", "Nearest", "Mean", "Farthest", "Nearest as a share of the mean"], CURSE),
    worked("u-we-curse", "Reading the table", [
        ("With 2 features", rf"The nearest point is at {CURSE[0][1]}, and the mean at {CURSE[0][2]}. *Near* really means something."),
        ("With 1,000", rf"The nearest one: {CURSE[3][1]}. The farthest one: {CURSE[3][3]}. They're all practically equally far away! The *most similar* customer is hardly more similar than any other."),
        ("Why?", r"The squared distance is a sum of 1,000 small random numbers. By the law of large numbers (A5.8), such a sum is nearly the same for everybody."),
        ("So why does it work with embeddings of 768 numbers?", r"Because they don't fill the space. Real texts and pictures lie on a thin, curved surface in it, with perhaps 10 to 50 real directions. What counts is this *inner* dimension."),
        ("What can you do?", r"Throw out useless features (B7.2), use PCA (B5.3), or learn an embedding in which *similar* really means similar.")],
        "The curse concerns features that contain nothing but noise. Additional features that say the same thing do no harm."))
c.label({"u-note-lazy-learning": "Part 5: Instant to train, slow to predict"})
b = c.block("u-note-lazy-learning")
c.understand.remove(b)
c.after("u-counter", b)
c.after("r-code-k", runnable("r-code-edit", "A menu that forgives typing errors", CODE_EDIT, ()))
c.after("r-code-curse", runnable("r-code-work", "The way you'd do it at work: digits and cities", CODE_WORK, ("numpy", "scikit-learn")))
c.practices([
    ("calculator", r"Fill in the table for the edit distance from *tea* to *late* by hand. Then find the cheapest way. A colleague suggests another distance: *the number of different letters at the same position*. What does it say for *tea/eat* and for *chai/chaai*? Why is it worse for typing errors?",
     r"""**The table** (rows: –, t, e, a; columns: –, l, a, t, e):

- Row *–*: $0, 1, 2, 3, 4$
- Row *t*: $1, 1, 2, 2, 3$
- Row *e*: $2, 2, 2, 3, 2$
- Row *a*: $3, 3, 2, 3, 3$

The distance is **3**. The way: insert *l*, insert *a* (that's *latea*), delete the *a* at the end.

**The colleague's distance** (it's called the *Hamming distance*):

- *tea / eat*: all three positions are different: 3. The edit distance: 2 (delete the t at the front, insert it at the back).
- *chai / chaai*: it isn't even defined, because the lengths are different! If you count the missing position as well: c, h, a are equal, then *i* against *a*, and nothing against *i*: 2. The edit distance: 1.

**Why it's worse:** a single letter that's missing or doubled at the beginning shifts everything after it, and then *every* position is wrong. *assala* and *masala* would have hardly anything in common. The edit distance understands that only one thing went wrong.

For codes with a fixed length (barcodes, DNA positions without gaps), Hamming is right, and much faster."""),
    ("help", r"**An open problem. There's no recipe this time.** An organization helps people who've lost each other in a flood. In 40 camps, volunteers write down on paper: name, age (estimated), village, languages, who's travelling with them, sometimes a photo. 90,000 entries, in three scripts, with many spelling mistakes. Relatives give the same information about the person they're looking for. You're to suggest the 10 most probable entries for each search. Which distance do you build? How do you combine it, and how do you find out whether it's good? And what must never happen?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. One distance per column, not one for everything.**

- *Name:* first bring all three scripts to one form (transliteration). Then not only the edit distance: *Sunita* and *Suneeta* sound the same but differ in 2 letters. Use a phonetic code as well. First names and surnames may have changed places: compare the parts in any order. Nicknames need a list.
- *Age:* estimates are off by 5 to 10 years for adults, but only by 1 to 2 for small children. So divide the difference by the *typical error at that age*.
- *Village:* the name (edit distance) *and* the place (kilometres). A neighbouring village is a good sign.
- *Travelling with:* the best clue of all! If two names from the same family match, that's nearly a proof.

**2. Rare things count for more.** *Kumar* tells you nothing, but a name that occurs only 3 times tells you a lot (IDF, B7.1). The same goes for villages.

**3. Missing is not different.** If the age is missing, this column must not count as *far away*. Take the mean over the columns that both have, and show how many there were.

**4. The weights.** Begin with common sense. After the first 300 families have been found, you've got real pairs: learn the weights with a logistic regression (*same person: yes/no*) from the distances of the columns.

**5. Is it good?** Not accuracy, but: *in how many cases is the right person among the first 10?* Test it with the pairs already found. But be careful: these were the *easy* ones. Also write down searches where a volunteer found the person by hand, although the system hadn't shown them.

**6. Speed.** 90,000 × every search is no problem. Only search by exact village first? Better not: that's exactly the column with the mistakes.

**7. What must never happen.**

- The system says *\"found\"*. It may only *suggest*. A person checks, asks a question that only the real relative can answer, and then calls.
- Showing the whole list to anybody who asks. Somebody may be looking for a child or a woman who's fleeing from them! So show no location. Contact goes through the organization, and only if *the person found* agrees.
- *No match* must not sound like *dead*. New lists arrive every day: search again automatically, and say so.

Point 7 is more important than all the mathematics before it."""),
], keep=3)
c.maths([
    (r"What's the Chebyshev distance between $(2, 9)$ and $(7, 6)$?", "5", 0.001, r"$\max(5, 3)$"),
    (r"What's the edit distance between *coffee* and *cofe*?", "2", 0.001, "Two letters are missing."),
    (r"Two histograms over four hours: $(1, 0, 0, 0)$ and $(0, 0, 0.5, 0.5)$. What's the Wasserstein distance (in hours)?", "2.5", 0.001, r"Half of it 2 hours, half of it 3 hours."),
    (r"Neighbours at the distances 1 and 3 have the targets 8 and 16. What does weighted kNN (weights $\frac1d$) predict?", "10", 0.001, r"$\frac{8 + 16/3}{1 + 1/3}$"),
], keep=5)
c.coding([
    ("Write `wasserstein(p, q)`: the Wasserstein distance between two histograms over the same places (lists of the same length). They may contain counts: first divide each one by its sum. Round to 3 decimals.",
     "def wasserstein(p, q):\n    # TODO\n    pass\n\nprint(wasserstein([5, 3, 2], [2, 3, 5]))",
     "def wasserstein(p, q):\n    carry, total = 0, 0\n    for a, b in zip(p, q):\n        carry += a / sum(p) - b / sum(q)\n        total += abs(carry)\n    return round(total, 3)\n\nprint(wasserstein([5, 3, 2], [2, 3, 5]))",
     "assert wasserstein([1, 0], [1, 0]) is not None, 'nothing is returned yet'\nassert wasserstein([5, 3, 2], [2, 3, 5]) == 0.6\nassert wasserstein([6, 0, 0, 0], [0, 6, 0, 0]) == 1 and wasserstein([6, 0, 0, 0], [0, 0, 0, 6]) == 3, 'further away costs more'\nassert wasserstein([1, 1], [10, 10]) == 0, 'only the shares count'\nassert wasserstein([0, 1, 0], [1, 0, 1]) == 1, 'do not let left and right cancel out'",
     ["Go from left to right, and remember how much sand you're still carrying.", "Add up the absolute value of the load after each place."]),
], keep=2)
c.glossary(("edit distance", "The smallest number of letters to insert, delete or replace to turn one word into another."),
           ("haversine distance", "The distance between two places along the surface of the globe, from latitude and longitude."),
           ("Wasserstein distance", "How much must be carried how far to turn one histogram into another. Also called the earth mover's distance."))
s = c.block("u-summary")["data"]["points"]
p = "There's a suitable distance for every kind of data: edit distance for words, haversine for places, Wasserstein for histograms."
if p not in s:
    s.insert(5, p)
c.save()
