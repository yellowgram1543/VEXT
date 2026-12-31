"""
Deepens B5.1 k-Means: complete rounds in two dimensions, k-means++ by hand, choosing k measured, scaling measured, pictures.

Run from the repo root (needs scikit-learn):  python3 scripts/content/deepen/b5_1_kmeans.py
"""
from deepen_kit import *  # noqa: F403

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

P = np.array([[1, 1], [2, 1], [1, 3], [6, 5], [7, 7], [8, 6]], float)
C, STEP = P[[0, 1]].copy(), []
for _ in range(3):
    D = ((P[:, None] - C[None]) ** 2).sum(-1)
    a = D.argmin(1)
    new = np.array([P[a == i].mean(0) for i in (0, 1)])
    STEP.append((C, D, a, D.min(1).sum(), new))
    C = new
assert STEP[0][3] == 158 and STEP[0][2].tolist() == [0, 1, 0, 1, 1, 1] and STEP[1][2].tolist() == [0, 0, 0, 1, 1, 1] and near(STEP[1][3], 17.375, 1e-9) and near(STEP[2][3], 7.333, 0.001)
FIRST = [[f"{'ABCDEF'[i]} ({p[0]:g}, {p[1]:g})", f"{STEP[0][1][i, 0]:g}", f"{STEP[0][1][i, 1]:g}", ["cart 1", "cart 2"][STEP[0][2][i]], f"{STEP[1][1][i, 0]:.1f}", f"{STEP[1][1][i, 1]:.1f}", ["cart 1", "cart 2"][STEP[1][2][i]]] for i, p in enumerate(P)]
line = np.array([1, 3, 8, 10, 12])
sq = (line - 1) ** 2
assert sq.tolist() == [0, 4, 49, 81, 121] and sq.sum() == 255 and near(121 / 255, 0.475, 0.001)
G = ([1, 2, 4], [10, 11])
sil = lambda x, own, other: (np.mean([abs(x - o) for o in other]) - sum(abs(x - o) for o in own) / (len(own) - 1)) / max(np.mean([abs(x - o) for o in other]), sum(abs(x - o) for o in own) / (len(own) - 1))
SILS = [sil(x, G[0], G[1]) for x in G[0]] + [sil(x, G[1], G[0]) for x in G[1]]
assert near(sil(4, *G), (6.5 - 2.5) / 6.5, 1e-9) and np.allclose(np.round(SILS, 2), [0.79, 0.82, 0.62, 0.87, 0.88])

# ---------------------------------------------------------------------------
# Real experiments
# ---------------------------------------------------------------------------
km = lambda X, k: KMeans(k, n_init=5, random_state=0).fit(X)


def world(kind, r):
    if kind == "none":
        return r.random((200, 2)) * 8
    corners = np.array([[0, 0], [6, 0], [0, 6], [6, 6]], float)
    return np.concatenate([q + (0.8 if kind == "clear" else 1.7) * r.normal(size=(50, 2)) for q in corners])


def gap(X, r, B=10):
    L = np.array([np.log(km(X, k).inertia_) for k in range(1, 8)])
    lo, hi = X.min(0), X.max(0)
    R = np.array([[np.log(km(U, k).inertia_) for k in range(1, 8)] for U in (lo + (hi - lo) * r.random(X.shape) for _ in range(B))])
    g, s = R.mean(0) - L, R.std(0) * np.sqrt(1 + 1 / B)
    return next((i + 1 for i in range(6) if g[i] >= g[i + 1] - s[i + 1]), 7)


CHOICE = {}
for kind in ("clear", "overlap", "none"):
    A, Bs, S = [], [], []
    for s in range(20):
        r = np.random.default_rng(s)
        X = world(kind, r)
        v = [silhouette_score(X, km(X, k).labels_) for k in range(2, 8)]
        A.append(2 + int(np.argmax(v))), S.append(max(v)), Bs.append(gap(X, r))
    CHOICE[kind] = np.bincount(A, minlength=8), np.bincount(Bs, minlength=8), np.mean(S)
    print(kind, *CHOICE[kind])
assert CHOICE["clear"][0][4] == CHOICE["clear"][1][4] == 20 and CHOICE["none"][1][1] == 20 and CHOICE["none"][0][4] >= 10
often = lambda c: ", ".join(f"{k} ({n}×)" for k, n in sorted(enumerate(c), key=lambda t: -t[1])[:2] if n)
SCALE = []
for s in range(20):
    r = np.random.default_rng(s)
    n, g = 100, np.repeat([0, 1, 2], 100)
    age = np.r_[r.normal(25, 4, n), r.normal(45, 6, n), r.normal(68, 5, n)]
    visits = np.r_[r.poisson(4, n), r.poisson(20, n), r.poisson(9, n)]
    spend = np.exp(np.r_[r.normal(8.5, 0.8, n), r.normal(9.5, 0.8, n), r.normal(9.0, 0.8, n)])
    X = np.c_[age, visits, spend]
    Z = (X - X.mean(0)) / X.std(0)
    SCALE.append([adjusted_rand_score(g, km(M, 3).labels_) for M in (X, Z)])
SCALE = np.mean(SCALE, 0)
print("scaling", SCALE.round(2))

CODE_PLUS = """import numpy as np
rng = np.random.default_rng(3)
towns = np.array([[0, 0], [10, 0], [0, 10], [10, 10], [5, 5], [20, 5], [20, 15], [5, 18]])
X = np.concatenate([t + 0.8 * rng.normal(size=(40, 2)) for t in towns])       # eight towns

def far_apart(X, k):                                          # k-means++
    centres = [X[rng.integers(len(X))]]
    while len(centres) < k:
        d = ((X[:, None] - np.array(centres)[None]) ** 2).sum(-1).min(axis=1)
        centres.append(X[rng.choice(len(X), p=d / d.sum())])  # far away: likely. Already looked after: unlikely
    return np.array(centres)

def kmeans(X, centres):
    while True:
        d = ((X[:, None] - centres[None]) ** 2).sum(-1)
        who = d.argmin(axis=1)
        new = np.array([X[who == j].mean(axis=0) if np.any(who == j) else centres[j] for j in range(len(centres))])
        if np.allclose(new, centres):
            return who, d.min(axis=1).sum()
        centres = new

best = kmeans(X, towns.astype(float))[1]
for name, start in (('random start', lambda: X[rng.choice(len(X), 8, replace=False)]), ('k-means++', lambda: far_apart(X, 8))):
    J = np.array([kmeans(X, start())[1] for _ in range(100)])
    print(f'{name:<13} perfect in {np.mean(J < 1.01 * best):>4.0%} of the runs, typical inertia {np.median(J) / best:.1f} times the best')"""

CODE_WORK = """import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
rng = np.random.default_rng(1)

n = 150                                                       # three kinds of customers: age, visits per month, rupees per year
age = np.r_[rng.normal(24, 4, n), rng.normal(45, 6, n), rng.normal(68, 5, n)]
visits = np.r_[rng.poisson(4, n), rng.poisson(20, n), rng.poisson(10, n)]
rupees = np.exp(np.r_[rng.normal(8, 0.6, n), rng.normal(9.6, 0.6, n), rng.normal(9, 0.6, n)])
raw = np.column_stack([age, visits, rupees])
X = StandardScaler().fit_transform(np.column_stack([age, visits, np.log(rupees)]))    # amounts of money: first the logarithm

for k in range(2, 7):
    m = KMeans(k, n_init=10, random_state=0).fit(X)
    half = [KMeans(k, n_init=10, random_state=0).fit(X[rng.random(len(X)) < 0.5]).predict(X) for _ in range(10)]
    stable = np.mean([adjusted_rand_score(half[i], half[i + 1]) for i in range(0, 10, 2)])
    print(f'k = {k}: silhouette {silhouette_score(X, m.labels_):.2f}, two random halves agree to {stable:.2f}')

m = KMeans(3, n_init=10, random_state=0).fit(X)
print('group  customers  age  visits  rupees (median)')
for j in np.argsort([raw[m.labels_ == j, 0].mean() for j in range(3)]):
    g = raw[m.labels_ == j]
    print(f'{j:>5} {len(g):>10} {g[:, 0].mean():>4.0f} {g[:, 1].mean():>7.1f} {np.median(g[:, 2]):>8,.0f}')"""

c = Chapter("unsupervised", "01-k-means")
c.after("u-story", callout("u-map", "key-idea", "What this chapter is about", r"""
k-means is quickly explained and quickly misused. In five parts, you'll learn both to calculate it and to distrust it:

1. **The method:** two steps, again and again, with a pencil.
2. **A good start** is half the battle: k-means++.
3. **How many groups?** Three methods, compared honestly.
4. **What it silently assumes:** round groups and equal units.
5. **What you do with the groups.**

You need distances (A2.3) and the mean (A5.5). A good place for a break is after part 3."""))
c.label({"u-alg": "Part 1: Two steps, again and again", "u-start": "Part 2: The start decides", "u-choose": "Part 3: How many groups?", "u-assume": "Part 4: What k-means silently assumes"})
c.after("u-we",
    compare("u-table-rounds", "Six houses, two carts. Squared distances in the first and the second round", ["House", "1st round: to (1, 1)", "to (2, 1)", "goes to", "2nd round: to (1, 2)", "to (5.75, 4.75)", "goes to "], FIRST),
    worked("u-we-plane", "Now on a map, with two features", [
        ("A bad start", r"Both carts start in the same corner: at A $(1, 1)$ and at B $(2, 1)$."),
        ("Assign", r"C $(1, 3)$ to the first cart: $0^2 + 2^2 = 4$. To the second one: $1^2 + 2^2 = 5$. So cart 1. The three houses on the right are all nearer to cart 2."),
        ("The inertia", r"$0 + 0 + 4 + 32 + 61 + 61 = 158$."),
        ("Move", r"Cart 1 to the mean of A and C: $(1, 2)$. Cart 2 to the mean of B, D, E, F: $(\frac{2+6+7+8}{4}, \frac{1+5+7+6}{4}) = (5.75, 4.75)$."),
        ("Second round", r"B is now much nearer to cart 1 ($2$ instead of $28.1$), and changes over. Inertia: $17.4$."),
        ("Move, and check", r"$(1.33, 1.67)$ and $(7, 6)$. Nobody changes any more. Final inertia: $7.3$.")],
        "158, 17.4, 7.3: it only ever goes down. After three rounds, it's finished, in spite of the terrible start."),
    worked("u-we-mean", "Why exactly the mean?", [
        ("The question", r"Three people at 2, 4 and 9. Where does the cart $c$ stand best, if squared distances count?"),
        ("The sum", r"$f(c) = (2 - c)^2 + (4 - c)^2 + (9 - c)^2$."),
        ("Set the derivative to 0", r"$-2\bigl[(2 - c) + (4 - c) + (9 - c)\bigr] = 0$, so $15 = 3c$ and $c = 5$: the mean."),
        ("And with ordinary distances?", r"$|2 - c| + |4 - c| + |9 - c|$ is smallest at the **median**, $c = 4$. This is called *k-medians*, and it isn't impressed by a single far-off person.")],
        "The step 'move to the mean' is no convention. It's the exact solution for a fixed assignment."))
c.after("u-start", worked("u-we-plus", "k-means++ with a pencil", [
    ("The people", r"At 1, 3, 8, 10 and 12 metres. The first cart is drawn at random: at 1."),
    ("Squared distances to it", r"$0, \; 4, \; 49, \; 81, \; 121$. The sum: $255$."),
    ("The lottery for the second cart", r"Position 12 with the probability $\frac{121}{255} = 47\%$, 10 with $32\%$, 8 with $19\%$, and 3 with only $2\%$."),
    ("Why not simply the farthest one?", r"Because the farthest one is often an *outlier*. The lottery prefers far-off places, but a crowded far-off area has many tickets, and a single outlier only one."),
    ("The third cart", r"Now the distance to the *nearest* of the two carts counts, and so on.")],
    "It costs hardly anything, and saves most of the bad runs. In the code of the next stage, you'll see how much."))
c.after("u-viz-elbow",
    worked("u-we-sil", "The silhouette of a complete clustering", [
        ("The groups", r"$\{1, 2, 4\}$ and $\{10, 11\}$."),
        ("Person at 4", r"To the own group: $a = \frac{3 + 2}{2} = 2.5$. To the other one: $b = \frac{6 + 7}{2} = 6.5$. So $s = \frac{6.5 - 2.5}{6.5} = 0.62$."),
        ("All five", r"$0.79, \; 0.82, \; 0.62, \; 0.87, \; 0.88$."),
        ("The mean", r"$0.80$: a clear separation."),
        ("Look at the single values as well", r"The person at 4 has the lowest one: at the edge of the group. In practice, a list of all the *negative* ones is the most useful part of the result.")],
        "Never judge a clustering only by one mean. A tiny, bad group disappears in it."),
    callout("u-gap", "definition", "The question the silhouette can't ask: are there any groups at all?", r"""
The silhouette starts at $k = 2$. It can never answer *\"one single group\"*. The **[[gap statistic]]** can. Its idea is a comparison with nothing:

1. Calculate the logarithm of the inertia for $k = 1, 2, 3, \dots$ on your data.
2. Scatter just as many points *completely evenly* over the same area, and do the same with them. (Repeat 10 to 50 times, and take the mean.)
3. The **gap** is the difference: how much *more* do your groups bring than pure chance would?
4. Take the smallest $k$ after which the gap doesn't grow clearly any more.

If your data have no groups, the gap is largest right at $k = 1$."""),
    compare("u-table-k", "Which k do the methods choose? Three worlds, 20 repetitions each", ["The world", "Best silhouette", "Silhouette chooses", "Gap statistic chooses"], [
        ["4 clear groups", f"{CHOICE['clear'][2]:.2f}", often(CHOICE["clear"][0]), often(CHOICE["clear"][1])], ["4 groups that overlap a lot", f"{CHOICE['overlap'][2]:.2f}", often(CHOICE["overlap"][0]), often(CHOICE["overlap"][1])], ["no groups at all", f"{CHOICE['none'][2]:.2f}", often(CHOICE["none"][0]), often(CHOICE["none"][1])]]),
    worked("u-we-k", "Reading the table", [
        ("Clear groups", r"Everybody is right. (You'd have seen it with the naked eye, too.)"),
        ("No groups", rf"The silhouette still names a number, with a value of ${CHOICE['none'][2]:.2f}$! Compare it with the row above: overlapping *real* groups only reach ${CHOICE['overlap'][2]:.2f}$. The value alone can't tell the two apart."),
        ("The gap statistic", r"Says *one group* 20 times out of 20. It's the only one that notices that there's nothing there."),
        ("But it's timid", r"With the overlapping groups, it mostly says 1 as well, although there really are 4. It demands strong evidence."),
        ("So what do you do?", r"First ask the gap whether there's anything at all. Then look at the silhouette for the number. And check the *stability*: do two random halves of your customers give the same groups?")],
        "And if you simply need 5 delivery areas, then k is 5, and no statistics in the world has a say in it."))
c.after("u-assume",
    compare("u-table-scale", "Three kinds of customers: age, visits, rupees. Agreement with the truth (1 = perfect, 0 = chance)", ["", "Agreement"], [["raw numbers", f"{SCALE[0]:.2f}"], ["every feature standardized", f"{SCALE[1]:.2f}"]]),
    worked("u-we-scale", "Why the raw numbers fail completely", [
        ("Two customers", r"Anna: 25 years, 4 visits, 5,000 rupees. Ravi: 68 years, 9 visits, 5,200 rupees."),
        ("The squared distance", r"$43^2 + 5^2 + 200^2 = 1849 + 25 + 40{,}000$. The rupees make up 95% of it."),
        ("The result", r"Three groups: *little, medium, much money*. The 43 years between the two have practically no say."),
        ("Standardized", r"Each feature is divided by its own spread. Now 43 years count as about 2.4 spreads, and 200 rupees as almost nothing."),
        ("And one step further", r"Money is usually very skewed: many small amounts, a few huge ones. So take the *logarithm* first, and standardize afterwards.")],
        "Scaling is a decision about content: it says which differences between people count for how much."),
    callout("u-use", "key-idea", "Part 5: From numbers to groups that somebody can use", r"""
The computer gives you *group 0, 1 and 2*. Your work begins here:

- **Describe:** the mean or median of every feature per group, *in the original units*. \"24 years, 4 visits\", not \"−1.2 spreads\".
- **Name:** *the students, the regulars, the pensioners*. If you can't find a name for a group, it's perhaps no group.
- **Check with something that wasn't used:** do the groups also differ in what they drink? That's the best proof that they're real.
- **Use:** different opening hours, different offers. Measure whether it helps (A7.4).

**A completely different use: saving space.** A photo has up to 16 million colours. Cluster all its pixels into 16 groups, and store for each pixel only the number of its group: 4 bits instead of 24. This is called *vector quantization*. In the same way, the vectors in large search engines are compressed (B3.7)."""))
c.after("r-code-luck", runnable("r-code-plus", "k-means++ against pure luck, with eight towns", CODE_PLUS),
        runnable("r-code-work", "The way you'd do it at work: prepare, choose, check, describe", CODE_WORK, ("numpy", "scikit-learn")))
c.practices([
    ("calculator", r"Four houses: $(0, 0), (0, 2), (4, 0), (4, 2)$. Run k-means with $k = 2$ by hand from two different starts: (a) the carts at $(0, 0)$ and $(4, 0)$, (b) the carts at $(0, 0)$ and $(0, 2)$. Compare the two final inertias. What does (b) teach you? Would k-means++ have prevented it (first cart at $(0, 0)$)?",
     r"""**(a)** $(0, 0)$ and $(0, 2)$ go to the first cart (distances 0 and 4, against 16 and 20), and the other two to the second. The carts move to $(0, 1)$ and $(4, 1)$. Nobody changes. Inertia: $4 \cdot 1 = 4$.

**(b)** $(0, 0)$ and $(4, 0)$ go to the cart at $(0, 0)$: $(4, 0)$ is 16 away from it, and $16 + 4 = 20$ from the other one. The upper two go to $(0, 2)$. The carts move to $(2, 0)$ and $(2, 2)$. Check: $(0, 0)$ is $4$ from $(2, 0)$, and $4 + 4 = 8$ from $(2, 2)$. Nobody changes! Inertia: $4 \cdot 4 = 16$.

**What (b) teaches:** both results are *finished*. In (b), no single step makes anything better, and still it's four times as bad. A real local minimum, with only four points.

**k-means++:** squared distances from $(0, 0)$: $0, 4, 16, 20$, sum 40. The bad choice $(0, 2)$ has the probability $\frac{4}{40} = 10\%$. $(4, 0)$ has 40% and $(4, 2)$ 50%. (Check $(4, 2)$: it also leads to the good solution.) So 90% instead of 67%. Not prevented, but much rarer. With 10 starts, the probability that *all* go wrong is $0.1^{10}$."""),
    ("help", r"**An open problem. There's no recipe this time.** A state wants to station 25 new ambulances. For each of 8,000 villages, you know the coordinates, the number of inhabitants, and the emergencies of the last 3 years. There are 14 hospitals. Somebody suggests: *\"k-means with k = 25, and the ambulances go to the centres.\"* What's right about this idea, and what's wrong? How would you do it better, and how would you convince the health minister?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. What's right:** finding places so that nobody is far away. That's the same type of task. As a *first sketch* in five minutes, k-means is excellent.

**2. What's wrong, in the order of importance:**

- *The goal.* k-means minimizes the mean *squared distance*. What counts is the *time until help arrives*, and above all how many people wait longer than, say, 30 minutes. Nobody is helped by a good average if a valley waits for 2 hours.
- *As the crow flies.* A river without a bridge, a mountain, a bad road in the rainy season. Use driving times, separately for dry and rainy months.
- *The centre isn't a place.* The mean of 300 villages may lie in a lake. An ambulance needs a road, a telephone, fuel, and a bed for the driver. So choose from a list of possible places (perhaps 400 health posts).
- *Every village counts the same.* Weight by emergencies. But careful: where no ambulance has ever come, people don't call any more. Few emergencies in the data may mean *no help*, and not *healthy people*. So mix them with the number of inhabitants, births, old people.
- *One at a time.* If the ambulance is on its way, the next caller waits. Busy areas need two in the same place. k-means would never do that.

**3. Better.** Choose 25 of 400 places so that as many people as possible are reached within 30 minutes (this is called *maximum covering*). Greedy: take the place that reaches the most new people, then the next one, and so on. Then try to swap single places as long as it gets better. That runs on a laptop.

**4. Don't forget the hospital.** What counts is the way *to the patient and from there to the hospital*. An ambulance in the middle of nowhere may be useless.

**5. Test it with the past.** Play through the emergencies of the last 3 years: at what time would which ambulance have been free, and when would it have arrived? This simulation shows everything that a formula forgets. Compare: today's stations, the k-means sketch, your plan.

**6. For the minister:** no inertia and no silhouette. One map with two colours, and one sentence: *\"Today, 1.9 million people wait longer than an hour. With these 25 places, it's 400,000, and here's where they live.\"* And be open about who's still left out, and what it would cost to reach them, too.

**7. Fairness is a decision, not a calculation.** The plan that reaches the most people leaves out the thinly populated areas. Perhaps set a rule beforehand: *no village more than 90 minutes away*. Let the politicians decide this, and show them what it costs."""),
], keep=3)
c.maths([
    (r"k-means++: the first centre is at 2. The other people are at 3, 5 and 8. What's the probability that 8 becomes the second centre? (2 decimals)", "0.78", 0.005, r"$\frac{36}{1 + 9 + 36}$"),
    (r"A group has the points $(1, 2), (3, 2), (5, 8)$. What's the second coordinate of its centre?", "4", 0.001, r"$\frac{2 + 2 + 8}{3}$"),
    (r"Three people at 1, 2 and 9. Where does the cart stand best if *ordinary* distances (not squared) count?", "2", 0.001, "The median."),
    (r"A picture has 1 million pixels with 24 bits each. You store 16 colours, and 4 bits per pixel. How many times smaller does it get (ignore the list of colours)?", "6", 0.001, r"$\frac{24}{4}$"),
], keep=5)
c.coding([
    ("Write `lottery(points, centres)`: the probabilities of k-means++ for the next centre. `points` and `centres` are lists of tuples (any number of coordinates). Each point gets its squared distance to the NEAREST centre, divided by the sum of all. Round to 3 decimals.",
     "def lottery(points, centres):\n    # TODO\n    pass\n\nprint(lottery([(1,), (3,), (8,), (10,), (12,)], [(1,)]))",
     "def lottery(points, centres):\n    d = [min(sum((a - b) ** 2 for a, b in zip(p, c)) for c in centres) for p in points]\n    return [round(v / sum(d), 3) for v in d]\n\nprint(lottery([(1,), (3,), (8,), (10,), (12,)], [(1,)]))",
     "assert lottery([(0,), (1,)], [(0,)]) is not None, 'nothing is returned yet'\nassert lottery([(1,), (3,), (8,), (10,), (12,)], [(1,)]) == [0, 0.016, 0.192, 0.318, 0.475]\nassert lottery([(0, 0), (0, 2), (4, 0), (4, 2)], [(0, 0)]) == [0, 0.1, 0.4, 0.5]\nassert lottery([(0,), (4,), (10,)], [(0,), (10,)]) == [0, 1, 0], 'the nearest centre counts'",
     ["For each point, the `min` over all centres.", "Then divide by the sum."]),
], keep=2)
c.glossary(("gap statistic", "Compares the inertia with the one of evenly scattered points. Can also say that there's only one group."))
s = c.block("u-summary")["data"]["points"]
for p in ("The gap statistic also asks whether there are any groups at all. The silhouette can't.", "Describe groups in the original units, name them, and check them with something that wasn't used."):
    if p not in s:
        s.append(p)
c.save()
