"""
Generates B3.7 "Fast Neighbour Search: From KD-Trees to Vector Databases" (in our own words).

Run from the repo root (needs scikit-learn for the experiments):
    python3 scripts/content/classification/b3_7_neighbours.py
Check with scripts/content/verify_chapter.py.
"""
import heapq
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from chapter_kit import *  # noqa: E402,F403

import numpy as np

MODULE, SLUG = "classification", "07-fast-neighbour-search"

# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
P = {"A": (1, 2), "B": (3, 6), "C": (4, 1), "D": (6, 5), "E": (8, 3), "F": (9, 7)}
_d = lambda q: {k: math.dist(q, v) for k, v in P.items()}
assert min(_d((8, 4)), key=_d((8, 4)).get) == "E" and _d((8, 4))["E"] == 1 and min(_d((6.5, 4)), key=_d((6.5, 4)).get) == "D"
assert near(_d((6.5, 4))["D"], 1.12) and near(_d((6.5, 4))["C"], 3.91) and near(_d((6.5, 4))["B"], 4.03)
assert near((5 / 6) ** 4, 0.48) and near(1 - (1 - (5 / 6) ** 4) ** 5, 0.96) and near(0.5 ** 4, 0.0625) and near(1 - (1 - 0.5 ** 4) ** 5, 0.28)
assert 10 ** 8 * 768 * 4 / 1e9 == 307.2 and near(10 ** 8 * 768 / 1e11, 0.77) and 2 ** 17 == 131072

# ---------------------------------------------------------------------------
# Real experiments
# ---------------------------------------------------------------------------
from sklearn.cluster import KMeans


def kd(X, rows, leaf=10):
    if len(rows) <= leaf:
        return rows
    a = int(np.ptp(X[rows], axis=0).argmax())
    rows = rows[np.argsort(X[rows, a], kind="stable")]
    m = len(rows) // 2
    return a, X[rows[m], a], kd(X, rows[:m], leaf), kd(X, rows[m:], leaf)


def visit(X, node, q, state):
    if not isinstance(node, tuple):
        state[0] += len(node)
        state[1] = min(state[1], ((X[node] - q) ** 2).sum(1).min())
        return
    a, b, left, right = node
    one, two = (left, right) if q[a] < b else (right, left)
    visit(X, one, q, state)
    if (q[a] - b) ** 2 <= state[1]:
        visit(X, two, q, state)


DIMS, VISITED, RATIO = (2, 4, 6, 8, 10, 12, 16, 20), [], []
for dim in DIMS:
    r = np.random.default_rng(0)
    X, Q, count = r.random((10000, dim)), r.random((40, dim)), 0
    tree = kd(X, np.arange(10000))
    for q in Q:
        s = [0, np.inf]
        visit(X, tree, q, s)
        count += s[0]
    D = np.sqrt(((X[:, None] - Q[None]) ** 2).sum(-1))
    VISITED.append(round(count / 40 / 100, 1))
    RATIO.append(round(float(np.mean(D.min(0) / D.mean(0))), 2))
print("KD-tree visits", dict(zip(DIMS, VISITED)), "nearest/mean", dict(zip(DIMS, RATIO)))
assert VISITED[0] < 0.5 and VISITED[-1] > 99

r = np.random.default_rng(0)
N, DIM = 10000, 32
centres = r.normal(size=(200, DIM))
X = centres[r.integers(200, size=N)] + 0.6 * r.normal(size=(N, DIM))
Q = centres[r.integers(200, size=100)] + 0.6 * r.normal(size=(100, DIM))
_dist = lambda A, B: (A ** 2).sum(1)[:, None] + (B ** 2).sum(1) - 2 * A @ B.T
TRUE = np.argpartition(_dist(Q, X), 10, 1)[:, :10]
hits = lambda found: 100 * np.mean([len(set(a) & set(b)) / 10 for a, b in zip(found, TRUE)])
best10 = lambda ids, q: ids[np.argsort(((X[ids] - q) ** 2).sum(1))[:10]]
ROWS = [["everything", "–", "100%", "100%"]]


def row(method, knob, found, seen):
    ROWS.append([method, knob, f"{100 * seen / N:.1f}%", f"{hits(found):.0f}%"])


for bits, tables in ((8, 5), (8, 20), (12, 60)):
    planes = r.normal(size=(tables, bits, DIM))
    key = lambda V: [(V @ p.T > 0) @ (1 << np.arange(bits)) for p in planes]
    kx, kq, found, seen = key(X), key(Q), [], 0
    for i, q in enumerate(Q):
        ids = np.unique(np.concatenate([np.flatnonzero(a == b[i]) for a, b in zip(kx, kq)]))
        found.append(best10(ids, q))
        seen += len(ids) / 100
    row("LSH", f"{bits} bits, {tables} tables", found, seen)
km = KMeans(100, n_init=1, random_state=0).fit(X)
for probe in (1, 3, 10):
    found, seen = [], 0
    for q in Q:
        ids = np.flatnonzero(np.isin(km.labels_, np.argsort(((km.cluster_centers_ - q) ** 2).sum(1))[:probe]))
        found.append(best10(ids, q))
        seen += (len(ids) + 100) / 100
    row("Piles", f"open {probe} of 100", found, seen)
_D = _dist(X, X)
np.fill_diagonal(_D, np.inf)
near12 = np.argpartition(_D, 12, 1)[:, :12]
short = [set(a.tolist()) for a in near12]
for i in range(N):
    for j in near12[i]:
        short[j].add(i)
long_ = [set(s) for s in short]
for i in range(N):
    for j in r.integers(N, size=4):
        long_[i].add(int(j))
        long_[j].add(i)


def walk(links, q, ef):
    d0 = ((X[0] - q) ** 2).sum()
    seen, todo, best = {0}, [(d0, 0)], [(-d0, 0)]
    while todo:
        a, i = heapq.heappop(todo)
        if len(best) >= ef and a > -best[0][0]:
            break
        for j in links[i]:
            if j not in seen:
                seen.add(j)
                b = ((X[j] - q) ** 2).sum()
                if len(best) < ef or b < -best[0][0]:
                    heapq.heappush(todo, (b, j))
                    heapq.heappush(best, (-b, j))
                    if len(best) > ef:
                        heapq.heappop(best)
    return [i for _, i in sorted((-a, i) for a, i in best)][:10], len(seen)


for name, links, ef in (("Graph, only near links", short, 100), ("Graph with long links", long_, 40), ("Graph with long links", long_, 100)):
    out = [walk(links, q, ef) for q in Q]
    row(name, f"remember {ef}", [a for a, _ in out], np.mean([c for _, c in out]))
print(*ROWS, sep="\n")

TRACE = """vector = [2, -1]
planes = [[1, 0], [1, 1], [0, 1], [-1, 2]]
sums = [p[0] * vector[0] + p[1] * vector[1] for p in planes]
bits = [1 if s > 0 else 0 for s in sums]
bucket = ''.join(str(b) for b in bits)"""

CODE_KD = """import numpy as np
rng = np.random.default_rng(0)

def build(X, rows, leaf=10):                                  # divide in the middle, again and again
    if len(rows) <= leaf:
        return rows
    axis = np.ptp(X[rows], axis=0).argmax()                   # the direction in which the points are most spread out
    rows = rows[np.argsort(X[rows, axis])]
    m = len(rows) // 2
    return axis, X[rows[m], axis], build(X, rows[:m]), build(X, rows[m:])

def visit(X, node, q, state):                                 # state: [points looked at, best squared distance]
    if not isinstance(node, tuple):
        state[0] += len(node)
        state[1] = min(state[1], ((X[node] - q) ** 2).sum(1).min())
        return
    axis, border, left, right = node
    near, far = (left, right) if q[axis] < border else (right, left)
    visit(X, near, q, state)
    if (q[axis] - border) ** 2 <= state[1]:                   # could something better lie beyond the border?
        visit(X, far, q, state)

print('dimensions   points looked at   nearest compared with the average')
for d in (2, 4, 8, 12, 20):
    X, Q = rng.random((5000, d)), rng.random((20, d))
    tree, total, ratio = build(X, np.arange(5000)), 0, 0
    for q in Q:
        state = [0, np.inf]
        visit(X, tree, q, state)
        total += state[0] / 20
        ratio += np.sqrt(state[1]) / np.linalg.norm(X - q, axis=1).mean() / 20
    print(f'{d:>10} {total / 5000:>18.1%} {ratio:>15.0%}')"""

CODE_LSH = """import numpy as np
rng = np.random.default_rng(0)
X = rng.normal(size=(20000, 20))
q = X[0] + 0.25 * rng.normal(size=20)                         # very similar to the first one
cosine = X @ q / np.linalg.norm(X, axis=1) / np.linalg.norm(q)
angle = np.degrees(np.arccos(cosine))
print('angle to the most similar vector:', angle.min().round(0), 'degrees; typical angle:', np.median(angle).round(0))

print('bits  tables   candidates   found in 100 trials')
for bits, tables in ((4, 1), (8, 1), (8, 5), (12, 5), (12, 20)):
    found, size = 0, 0
    for trial in range(100):
        same = np.zeros(20000 if trial < 3 else 1, bool)      # count the candidates only three times, to save time
        for t in range(tables):
            planes = rng.normal(size=(bits, 20))
            code = planes @ q > 0
            same |= ((X[:len(same)] @ planes.T > 0) == code).all(axis=1)
        found += same[0]
        size += same.sum() / 3 if trial < 3 else 0
    print(f'{bits:>4} {tables:>7} {size / 20000:>12.1%} {found:>12}')"""

CODE_LIB = """import time
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

rng = np.random.default_rng(0)
print('same answers, different speed (2,000 questions, 20,000 points):')
for d in (3, 30):
    X, Q = rng.random((20000, d)), rng.random((2000, d))
    times, answers = {}, {}
    for method in ('brute', 'kd_tree', 'ball_tree'):
        model = NearestNeighbors(n_neighbors=5, algorithm=method).fit(X)
        start = time.perf_counter()
        answers[method] = model.kneighbors(Q[:200 if d > 10 else 2000])[1]
        times[method] = time.perf_counter() - start
    same = all((answers[m] == answers['brute']).all() for m in answers)
    print(f'{d:>3} dimensions: {'a tree is faster ' if min(times, key=times.get) != 'brute' else 'brute force is faster'}   all the same answers: {same}')

X, y = load_digits(return_X_y=True)                            # does an approximate search harm kNN?
exact = cross_val_score(KNeighborsClassifier(5), X, y, cv=5).mean()
planes = rng.normal(size=(64, 64))
bits = ((X - X.mean(0)) @ planes.T > 0).astype(int)            # only 64 bits per picture instead of 64 numbers!
rough = cross_val_score(KNeighborsClassifier(5, metric='hamming'), bits, y, cv=5).mean()
print(f'digits: exact neighbours {exact:.1%}, neighbours from 64 bits {rough:.1%}')"""

UNDERSTAND = [
    story("The Friend of a Friend", r"""Meena's stall now has its own app with a function that everybody loves: *"Customers with a taste like yours also order ..."*. Behind it is a simple kNN: look for the most similar customers.

With 200 customers, the answer came at once. Now there are 2 million in the whole city, and the app takes eight seconds.

"It compares you with *everybody*," explains the niece. "Two million times, for every single question."

"Nonsense," says Meena. "If I need a good plumber, do I ask two million people? I ask Ravi. He doesn't know one, but he knows somebody in the building trade. And *he* knows one. Three questions."

"And what if there's a better plumber whom none of them knows?"

Meena shrugs. "Then I'll have the second-best plumber in the city. But I'll have him *today*." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
In B3.1, you got to know kNN. It has one weakness: it compares the question with *every* example. This chapter shows how to find neighbours without looking at everything. The same methods are the heart of every **vector database**, and so of search engines, recommendations and chatbots that look things up. Five parts:

1. **The bill:** when does brute force become too slow?
2. **KD-trees:** divide the map, and leave out whole regions. Always exact.
3. **The curse:** why this trick fails with many dimensions.
4. **Three ways of being approximately right:** hashing, piles, and friends of friends.
5. **Which one when?** And how to measure how much is lost.

You need kNN (B3.1) and a bit of probability (A5.1). A good place for a break is after part 3."""),
    callout("u-bill", "definition", "Part 1: The bill", r"""
**Brute force** compares the question with all $n$ points. Each comparison costs $d$ steps, one for each number in the vector. Together: $n \cdot d$.

- 10,000 customers with 20 numbers: 200,000 steps. A computer does that in less than a millisecond. *Don't build anything cleverer!*
- 100 million documents with 768 numbers each: 77 billion steps *per question*. Even at 100 billion steps per second, that's nearly a second, for one single user.

And the memory: $100 \text{ million} \cdot 768 \cdot 4 \text{ bytes} \approx 307$ gigabytes.

**A small trick for the last step.** To find the 10 nearest, you don't have to *sort* all the distances. You keep a list of the best 10 so far, and compare each new one only with the worst of them. (In Python: `heapq`, or `np.argpartition`.)"""),

    callout("u-kd", "definition", "Part 2: The KD-tree", r"""
You're looking for the nearest chai stall on a city map. Do you measure the distance to all the stalls in the country? No. You leave out whole cities at once, because they *can't* be nearer.

A **[[KD-tree]]** does exactly this:

**Building:** take the direction in which the points are most spread out. Divide at the median: half of the points to the left, half to the right. Repeat this in both halves until only a few points are left in each box.

**Searching:** go down to the box in which the question lies. Find the best one there. Then on the way back, ask at each border: *could something better lie on the other side?* The border is $b$ away from me, and my best one is $r$ away:

- $b > r$: impossible. Leave out the entire other half!
- $b \le r$: I have to look.

The answer is always *exactly right*. And in two or three dimensions, only about $\log_2 n$ steps are needed instead of $n$: for 100,000 points, about 17 decisions and a few boxes."""),
    viz("u-viz-kd", "Six stalls, and a border at 6 (east)", "geometry", {
        "gridSize": 10, "xAxisLabel": "east", "yAxisLabel": "north",
        "polygons": [{"points": [[5.95, 0], [6.05, 0], [6.05, 9.5], [5.95, 9.5]], "color": DARK}],
        "points": [{"x": x, "y": y, "label": k, "color": BLUE if x < 6 else ORANGE, "radius": 5} for k, (x, y) in P.items()] + [{"x": 8, "y": 4, "label": "Q", "color": PURPLE, "radius": 6}]}),
    worked("u-we-kd", "A search that saves half", [
        ("The tree", r"Six stalls: $A(1, 2), B(3, 6), C(4, 1), D(6, 5), E(8, 3), F(9, 7)$. The border is at $x = 6$: to the left $A, B, C$, to the right $D, E, F$."),
        ("The question", r"I'm standing at $Q = (8, 4)$. So to the right."),
        ("Look there", r"$E$: distance $1$. $D$: $\sqrt{4 + 1} \approx 2.24$. $F$: $\sqrt{1 + 9} \approx 3.16$. Best: $E$ with $1$."),
        ("The question at the border", r"The border is $8 - 6 = 2$ away. My best one is only $1$ away. So nobody on the left can be nearer!"),
        ("The result", r"3 distances instead of 6. With a million points, this saving is repeated at each of the 20 levels.")],
        "For the comparison with the border, you don't have to calculate a single distance. One subtraction, and half of the world is gone."),
    worked("u-we-kd2", "A search that doesn't save anything", [
        ("The question", r"I'm standing at $(6.5, 4)$, just beside the border. To the right again."),
        ("Look there", r"$D$: $\sqrt{0.25 + 1} \approx 1.12$. $E$: $\sqrt{2.25 + 1} \approx 1.80$. Best: $D$ with $1.12$."),
        ("The question at the border", r"The border is only $0.5$ away, and $0.5 < 1.12$. There could be somebody just behind it!"),
        ("So look on the left, too", r"$C$: $3.91$. $B$: $4.03$. $A$: $5.85$. Nobody better."),
        ("The result", r"$D$ is right, but we've looked at all six.")],
        "Close to a border, the tree has to look on both sides. Remember this sentence: in part 3, suddenly EVERY point is close to a border."),
    callout("u-ball", "note", "A relative: the ball tree", r"""
A KD-tree divides with straight borders along the axes. A **ball tree** puts the points into balls instead: a centre and a radius. The question then is: *is even the nearest edge of the ball further away than my best one?* This follows from the triangle inequality, so it works with *every* real distance, even if there are no axes.

It usually lasts a little longer than the KD-tree when the dimensions rise. scikit-learn has both, and chooses by itself with `algorithm='auto'`."""),

    callout("u-curse", "warning", "Part 3: The curse strikes", r"""
You met the curse of dimensionality in B3.1. Here you can *measure* it. We've scattered 10,000 random points in a cube, built a KD-tree, and counted: what share of the points does it have to look at in order to find *one* nearest neighbour?"""),
    viz("u-viz-curse", "Share of the points that the KD-tree looks at (in %)", "distribution", {"labels": [str(d) for d in DIMS], "values": VISITED, "xAxisLabel": "number of dimensions", "yAxisLabel": "% of 10,000 points"}),
    compare("u-table-curse", "Why does this happen?", ["Dimensions"] + [str(d) for d in DIMS if d not in (6, 10)], [["points looked at"] + [f"{v}%" for d, v in zip(DIMS, VISITED) if d not in (6, 10)], ["nearest, compared with the average distance"] + [f"{round(100 * v)}%" for d, v in zip(DIMS, RATIO) if d not in (6, 10)]]),
    worked("u-we-curse", "Reading the table", [
        ("Two dimensions", rf"The nearest neighbour is only {round(100 * RATIO[0])}% as far away as an average point. The circle around me is tiny, and hardly touches a border. {VISITED[0]}% are enough."),
        ("Eight dimensions", rf"The nearest one is already {round(100 * RATIO[3])}% as far away as the average. {VISITED[3]}%."),
        ("Twenty dimensions", rf"{round(100 * RATIO[-1])}%! Even the nearest one is *far away*. The ball around me is so large that it crosses practically every border: {VISITED[-1]}%."),
        ("The bitter bill", r"The tree looks at everything, *and* has the additional work of climbing. It's now slower than brute force."),
        ("But", r"These were completely random points. Real data often lie on a much simpler surface inside the space (B5.3, PCA). Then the *real* number of dimensions counts, and not the number of columns.")],
        "Rule of thumb: up to about 10 dimensions a tree, above that brute force, or else approximate search."),
    quick("u-qc-border", r"You're searching with a KD-tree. Your best distance so far is $3$. The question has the $x$-value $10$, and the border is at $x = 6$. How many units is the border away? (And think about it: do you have to look on the other side?)", "4", r"$10 - 6 = 4$. That's more than 3, so the other side can be left out."),

    callout("u-approx", "definition", "Part 4: Give up a little, gain a lot", r"""
A text is turned into a vector with several hundred numbers (you'll build such *embeddings* in Part D). So trees are of no help. The way out is Meena's: **the second-best plumber, but today.**

This is called **[[approximate nearest neighbour]]** search (ANN). It doesn't guarantee that you find the real neighbours. You measure how good it is with **[[recall@k]]**:

$$\text{recall@}k = \frac{\text{how many of the true } k \text{ neighbours were found?}}{k}$$

At a recall@10 of 95%, on average half a neighbour out of ten is missing, and usually a nearly equally good one takes its place. For recommendations, nobody notices that.

There are three great ideas for it."""),
    callout("u-lsh", "definition", "Idea 1: Similar things into the same drawer", r"""
Normal hash functions (as in a Python dictionary) spread similar keys as far apart as possible. **[[Locality-sensitive hashing]]** (LSH) wants the opposite: *similar vectors shall land in the same drawer.*

The trick for angles: take a random line (in many dimensions: a random plane) through the origin. On which side does the vector lie? That gives one bit. With 8 random planes, you get 8 bits, for example `10110010`. That's the number of the drawer.

Two vectors with the angle $\theta$ between them are separated by a random plane with the probability $\frac{\theta}{180°}$. So they get the same bit with

$$p = 1 - \frac{\theta}{180°}$$

When searching, you only look into the drawer that has the same number as your question."""),
    worked("u-we-lsh", "How often does it work?", [
        ("Two similar vectors", r"Angle $30°$. The same bit with $p = 1 - \frac{30}{180} = \frac56 \approx 0.83$."),
        ("Four bits", r"All four must be the same: $0.83^4 \approx 0.48$. In half of the cases, we'd miss each other!"),
        ("Several cupboards", r"So use 5 cupboards with different planes. *One* match is enough: $1 - (1 - 0.48)^5 \approx 0.96$."),
        ("Two unrelated vectors", r"Angle $90°$: $p = 0.5$, four bits: $0.0625$, five cupboards: $1 - 0.9375^5 \approx 0.28$."),
        ("The two knobs", r"More *bits*: the drawers get smaller, and fewer wrong candidates come. More *cupboards*: fewer good ones are lost. Both together make the difference between 0.96 and 0.28 larger and larger.")],
        "In the end, the real distances are calculated for all the candidates found. The drawers only preselect, and never decide."),
    viz("u-viz-lsh", "A switch made of chance", "function-plot", {
        "x": {"min": 0, "max": 180, "label": "angle between the two vectors (degrees)"}, "y": {"min": 0, "max": 1.02, "label": "probability of being found"},
        "params": [{"name": "k", "min": 1, "max": 16, "step": 1, "value": 4, "label": "bits per cupboard"}, {"name": "m", "min": 1, "max": 60, "step": 1, "value": 5, "label": "cupboards"}],
        "functions": [{"expr": "1-(1-(1-x/180)^k)^m", "label": "found", "color": PURPLE}],
        "points": [{"x": "30", "y": "1-(1-(1-30/180)^k)^m", "label": "similar", "color": ORANGE}, {"x": "90", "y": "1-(1-(1-90/180)^k)^m", "label": "unrelated", "color": BLUE}],
        "instructions": "Try 12 bits and 30 cupboards: the curve becomes a switch. Similar ones are nearly always found, and unrelated ones nearly never. The price: 30 cupboards in the memory."}),
    callout("u-ivf", "definition", "Idea 2: Piles with a representative", r"""
Sort all the vectors into, say, 100 piles in advance, so that similar ones lie together. For each pile, remember its centre. (A method for this is k-means, which you'll build in B5.1.)

**Searching:** compare the question only with the 100 *centres*. Open the nearest 3 piles, and look through them completely.

That's 100 + about 300 comparisons instead of 10,000. In vector databases, this is called an **[[inverted file index]]** (IVF). The knob is the number of piles that you open: 1 is fast, 100 is exact.

It misses a neighbour if this one lies just behind the border of a pile that you didn't open. Again the borders!"""),
    callout("u-graph", "definition", "Idea 3: Friends of friends", r"""
The third idea is Meena's plumber. Connect each vector with about 10 to 20 of its nearest neighbours: a network of friendships. (Building it takes time, but you only do it once.)

**Searching:** begin anywhere. Look at all the friends of this point. Go to the one who's nearest to the question. Again and again. If no friend is nearer than you are, you've arrived.

There are two dangers:

- **Getting stuck.** You're standing in front of a hollow, and none of your friends is nearer, but behind it, it would go on. Remedy: don't only remember *one* place, but the best 40 so far, and look at all of their friends, too.
- **Endless paths.** If everybody only knows their next-door neighbours, it takes for ever to cross the city, or you never leave your own quarter. Remedy: a few *long* friendships. *Ravi knows somebody in the building trade.*"""),
    callout("u-hnsw", "definition", "HNSW: motorway, main road, lane", r"""
The most successful method makes this systematic. **[[HNSW]]** (*hierarchical navigable small world*, Malkov and Yashunin, 2016) builds several floors:

- On the ground floor are *all* the points, each connected with its near neighbours.
- On the first floor, there's only a random selection of about a sixteenth of them. So their connections are automatically longer.
- On the second floor again only a sixteenth of these, and so on.

**Searching:** begin at the very top. Walk as close as you can. Then go down one floor and continue from there. First the motorway, then the main road, and at the end the lane.

With each floor, the remaining distance gets smaller. So the number of steps only grows with about $\log n$: a million or a billion points hardly makes a difference for the *time* (but it does for the memory: all the friendships have to be stored)."""),
    compare("u-table-ann", "10,000 vectors with 32 numbers each: 10 neighbours for 100 questions", ["Method", "Knob", "Looked at", "Recall@10"], ROWS),
    worked("u-we-ann", "What the table shows", [
        ("The knobs", r"For each method: more work, more recall. You buy accuracy with time."),
        ("The network without long links", rf"{ROWS[7][3]} recall! The walk stays trapped in the quarter where it began. The memory for 100 places doesn't help, either."),
        ("Four long friendships per point", rf"{ROWS[8][3]} and {ROWS[9][3]}. *The same points, the same neighbours*, and only a few random acquaintances more."),
        ("The piles", rf"With one single pile, already {ROWS[4][3]}. That's because our vectors really do lie in groups here. That was easy for this method."),
        ("The warning", r"So this table isn't a ranking! With other data, the order changes. In public comparisons with real vectors, graph methods such as HNSW are usually at the front.")],
        "Always measure with YOUR vectors: take 1,000 questions, calculate the true neighbours once by brute force, and turn the knobs."),
    predict("u-prediction-long", "Why is the network with only near links so bad, although each point really knows its 12 nearest neighbours?", ["Because the points are too close together", "Because the distances are calculated wrongly", "Because brute force would be faster", "Because friendships only exist within the groups: from one group, no path leads to another one"], 3,
        "If all your friends live in your own street, and all of their friends do, too, you'll never get out of the street. A few chance acquaintances change everything. Sociologists call this \"small world\": over about six acquaintances, you reach nearly everybody on earth."),

    callout("u-choose", "key-idea", "Part 5: Which one when?", r"""
**A decision that nearly always works:**

1. **Fewer than about 100,000 vectors?** Brute force. On a graphics card even a few million. Always exact, nothing to build, nothing to maintain.
2. **Few dimensions (up to about 10), such as places on a map?** KD-tree or ball tree. Exact and fast.
3. **Many vectors, many dimensions, enough memory?** HNSW.
4. **So many vectors that they don't fit into the memory?** Piles (IVF) with compressed vectors.

**What a [[vector database]] adds:** it's one of these methods, plus everything around it: saving, adding and deleting, access rights, and *filters* ("only documents from 2026"). The filters are the tricky part: if only 1% of the vectors are allowed, the graph walks past forbidden points nearly all the time. Good databases then switch to brute force within this 1%."""),
    counter("u-counter", "Approximate search makes my kNN worse",
        "If the search only finds 95% of the neighbours, my classifier loses 5% of its accuracy.",
        "No. The five neighbours vote. If one of them is replaced by the next-best one, this one usually has the same class, because it lies in the same region. Between 95% and 100% recall, the accuracy of a kNN often changes by a few tenths of a percent, or not at all. In one of our code examples, each picture is boiled down to 64 bits (instead of 64 numbers), and most digits are still recognized. What counts is the accuracy of the final result, and not the recall. So measure both, and stop turning the knob as soon as the result no longer gets better."),
    fill("u-fill", "Your turn: drawers and bills", [
        r"Two vectors have an angle of $45°$. LSH with 2 bits and 2 cupboards.",
        (r"The probability of the same bit: $1 - \frac{45}{180} = \;?$", "0.75"),
        (r"Both bits the same (4 decimals): $\;?$", "0.5625"),
        (r"In at least one of the two cupboards (2 decimals): $1 - (1 - 0.5625)^2 = \;?$", "0.81"),
        r"1 million vectors in 1,000 equally large piles. We open 5 of them.",
        (r"How many comparisons are needed, including those with the centres? $\;?$", "6000")],
        r"$0.75^2 = 0.5625$, $1 - 0.4375^2 \approx 0.81$. And $1{,}000$ centres plus $5 \cdot 1{,}000$ vectors: $6{,}000$ instead of a million."),
    compare("u-table", "Everything at a glance", ["Method", "Exact?", "Good for", "Weakness"], [
        ["Brute force", "yes", "up to about 100,000", "grows with the number"], ["KD-tree, ball tree", "yes", "few dimensions", "above about 10 dimensions useless"], ["LSH", "no", "simple, with a provable chance", "many cupboards, much memory"], ["Piles (IVF)", "no", "huge amounts, little memory", "misses things at the borders"], ["HNSW", "no", "many dimensions, very fast", "memory, slow to build, deleting is hard"]]),
    pitfall("u-pitfall-metric", "I built the index with Euclidean distance. For the search, I'll simply use the cosine.",
        "An index is built for *one* distance. The borders, piles and friendships belong to it. With another one, you'll find other, wrong neighbours, without any error message. The simplest solution: first bring all vectors to length 1. Then $\\lVert a - b \\rVert^2 = 2 - 2 \\cos\\theta$, so both distances give the same order, and nothing can go wrong. But the *question* must have the length 1 as well!"),
    pitfall("u-pitfall-knob", "The example in the documentation uses ef = 40, so I'll do that, too.",
        "The right value depends on your data, the number of vectors and on $k$. If the amount grows from 100,000 to 10 million, the recall falls silently with the same setting. Nobody notices, because *some* answers always come back. So measure the recall with a few hundred questions regularly, just like the accuracy of a model."),
    deeper("u-deeper", "Compressed vectors and the right long links", r"""
**Compressing vectors.** A vector with 768 numbers takes 3,072 bytes. *Product quantization* (Jégou and others, 2011) cuts it into, say, 96 pieces of 8 numbers. For each piece, k-means looks for 256 typical patterns, and you only store the number of the most similar one: 1 byte. So 96 bytes instead of 3,072, *32 times less*. The distance to the question is then 96 look-ups in a table that has been calculated once per question: $\hat d^2 = \sum_{m} \lVert q_m - c_{m, i_m} \rVert^2$. That's how a billion vectors fit onto one machine. At the end, the best 100 are usually checked again with the exact vectors (*re-ranking*).

**How good can LSH be?** If near points have the same bit with $p_1$ and far ones with $p_2$, you choose $k = \frac{\ln n}{\ln (1/p_2)}$ bits (so that about one wrong candidate is left per cupboard), and need $L = n^{\rho}$ cupboards with

$$\rho = \frac{\ln (1/p_1)}{\ln (1/p_2)} < 1.$$

For $30°$ against $90°$: $\rho = \frac{0.182}{0.693} \approx 0.26$. So with a million vectors, $10^{6 \cdot 0.26} \approx 38$ cupboards instead of a million comparisons. It's one of the few methods with a *proof*. In practice, graphs are usually faster nevertheless.

**The right long friendships.** Kleinberg showed in 2000: on a two-dimensional grid with additional random links, a greedy search is only fast (about $(\log n)^2$ steps) if a link of length $r$ occurs with a frequency proportional to $r^{-2}$, so $r^{-d}$ in general. Then there are equally many friendships *on each scale*: street, quarter, city, country. If all of them are too long, you jump back and forth over the goal, and if all are too short, you crawl. The floors of HNSW create exactly this mixture, without anybody having to calculate the lengths.

**Selecting friends cleverly.** HNSW doesn't simply connect a point with its nearest neighbours. A candidate is only accepted if it's nearer to the new point than to all the friends *already chosen*. Thus the friendships point in *different directions* and also lead out of a dense group. In our experiment, this was exactly what was missing."""),
    case_study(r"""**Chatbots that look things up.** If you ask a question about a company's 50,000 documents, the question is first turned into a vector. A vector database looks for the 10 most similar paragraphs, and only these are given to the language model (*RAG*). If the neighbour search fails, even the best model answers nonsense: it hasn't seen the right page. So the recall of the search is one of the first things that you check.

**Spotify** published its library *Annoy* in 2013: a forest of random trees that divide the points again and again with random planes. It was made for music recommendations, and can be used by many processes at the same time from one file.

**Facebook's FAISS** (2017) contains nearly all the methods of this chapter, and showed how to build a neighbour graph for a billion pictures. Many vector databases use FAISS or HNSW internally.

**Finding duplicates.** Whoever wants to remove double texts from billions of web pages can't compare everything with everything. Here, LSH is still the standard (for sets of words with *MinHash*). The training data of large language models are cleaned in this way.

**In an interview:** "How does a vector database work?" You can now draw the graph, explain the long friendships, name the three knobs (friends per point, memory when searching, memory when building), and say when you'd simply use brute force. That's more than most people can."""),
    summary(["Brute force costs number times dimensions. Up to about 100,000 vectors, it's often the best choice.",
             "A KD-tree leaves out a whole region if its border is further away than the best one so far.",
             "With many dimensions, everything is far away, every ball crosses every border, and the tree looks at everything.",
             "Approximate search exchanges a bit of recall for a lot of speed. Measure recall@k with your own data.",
             "LSH: similar vectors land in the same drawer with a high probability. Several cupboards catch the losses.",
             "Piles: compare with the centres first, and then only open the nearest ones.",
             "Graphs: go from friend to friend. Without a few long friendships, the search gets stuck.",
             "HNSW has several floors: first the motorway, then the lane."],
            [r"p = 1 - \tfrac{\theta}{180°}", r"P(\text{found}) = 1 - (1 - p^k)^L", r"\text{recall@}k = \tfrac{\text{found} \,\cap\, \text{true}}{k}"]),
]

REINFORCE = ([
    trace_block("r-trace", "A vector looks for its drawer", TRACE, ["The vector.", "Four random directions (each stands for a plane).", "The dot product with each direction.", "On which side? Positive gives 1, otherwise 0.", "The four bits are the number of the drawer."], [(2, "sums"), (3, "bits"), (4, "bucket")]),
    runnable("r-code-kd", "Build a KD-tree and watch it break down", CODE_KD),
    runnable("r-code-lsh", "Bits and cupboards", CODE_LSH),
    runnable("r-code-lib", "The way you'd do it at work: scikit-learn, exact and rough", CODE_LIB, ("numpy", "scikit-learn")),
    spot("Find the flaw", [r"We search in a KD-tree for the nearest neighbour of $(5, 5)$. The best one so far has a distance of $2$.", r"At the next node, the border is at $x = 6.5$. So it's $1.5$ away.",
        r"Since $1.5 < 2$, nothing better can lie on the other side, and we leave it out.", r"At the next one, the border is at $y = 9$, so $4$ away: we leave this side out."], 2,
        r"The other way round! The border is *nearer* than our best one, so there could be a point just behind it, for example at a distance of 1.6. We have to look. You may only leave out the other side if the border is *further away* than the best one, as in the last line."),
    matching("Which method would you use?", [("Nearest petrol station, 30,000 places", "KD-tree with 2 dimensions"), ("5,000 documents as vectors", "Brute force"), ("20 million product pictures as vectors, enough memory", "HNSW"), ("2 billion vectors that don't fit into the memory", "Piles with compressed vectors"), ("Find nearly identical texts among billions", "LSH")],
        "The number of vectors, the number of dimensions, and the memory: these three questions decide."),
    cards([("When may a KD-tree leave out one side?", "If the border is further away than the best distance so far."), ("Why do trees fail with many dimensions?", "Even the nearest neighbour is far away, so the ball around the question crosses nearly every border."), ("What's recall@10?", "The share of the 10 true neighbours that the approximate search has found."), ("What does one LSH bit say?", "On which side of a random plane the vector lies."),
           ("More bits per cupboard?", "Smaller drawers: fewer wrong candidates, but more good ones are lost."), ("What are long links good for in a graph?", "They lead quickly into distant regions, so the search doesn't get stuck."), ("What are the floors in HNSW?", "Upper ones have few points and long links, and the lowest one has all the points."), ("What do you do with fewer than 100,000 vectors?", "Brute force: exact, simple, and fast enough.")]),
    explain("In 3–5 sentences, explain to a friend how you can find the most similar one among a billion pictures without comparing with all of them.", "Each picture is turned into a list of numbers, and similar pictures have similar lists. In advance, you connect each picture with a few similar ones, and in addition with a few very different ones, like a network of friends. When searching, you begin anywhere, and always go to the friend who's most similar to your picture. Thanks to the long friendships, you get into the right region after a few steps, and there, the near ones lead you to the goal. You don't always find the very best one, but nearly always a very good one, and that after a few thousand comparisons instead of a billion.",
            ["Pictures become vectors", "A network of near and distant friends", "Always go on to the one that's most similar", "The result is approximate, but very fast"]),
], practices([
    ("calculator", r"Build a KD-tree by hand for the points $A(2, 3), B(5, 4), C(9, 6), D(4, 7), E(8, 1), F(7, 2), G(1, 9), H(6, 8)$: first divide by $x$ in the middle, and then each half by $y$. Then look for the nearest neighbour of $(6, 3)$. How many distances did you need?",
     r"""**First division by $x$.** Sorted: $G(1), A(2), D(4), B(5) \mid H(6), F(7), E(8), C(9)$. Border: $x = 6$.

**Left by $y$:** $A(3), B(4) \mid D(7), G(9)$. Border: $y = 7$.

**Right by $y$:** $E(1), F(2) \mid C(6), H(8)$. Border: $y = 6$.

**The search for $(6, 3)$:** $x = 6$ is not smaller than 6, so to the right. $y = 3 < 6$, so to the box $\{E, F\}$.

- $E(8, 1)$: $\sqrt{4 + 4} \approx 2.83$
- $F(7, 2)$: $\sqrt{1 + 1} \approx 1.41$. Best so far.

**Way back.** Border $y = 6$: $3$ away, more than $1.41$. Leave out $\{C, H\}$.

Border $x = 6$: $0$ away! So look to the left. There, $y = 3 < 7$, so the box $\{A, B\}$:

- $A(2, 3)$: $4$
- $B(5, 4)$: $\sqrt{1 + 1} \approx 1.41$. The same distance!

Border $y = 7$: $4$ away. Leave out $\{D, G\}$.

**Result:** $F$ and $B$ are equally near ($\sqrt 2$). Needed: 4 distances instead of 8."""),
    ("calculator", r"LSH with 6 bits. Similar vectors have an angle of $18°$, and irrelevant ones $90°$. How many cupboards do you need so that a similar vector is found with at least 99%? What share of the irrelevant ones do you then have to look at?",
     r"""**One bit:** $1 - \frac{18}{180} = 0.9$. **Six bits:** $0.9^6 \approx 0.531$.

**$L$ cupboards:** $1 - (1 - 0.531)^L \ge 0.99$, so $0.469^L \le 0.01$.

$L \ge \frac{\ln 0.01}{\ln 0.469} = \frac{-4.605}{-0.758} \approx 6.1$. So **7 cupboards**.

**Irrelevant ones:** $0.5^6 = 0.0156$ per cupboard. In at least one of 7: $1 - 0.9844^7 \approx 0.104$.

You still have to look at about **10%** of everything. A tenfold gain, but not more.

**With 12 bits:** $0.9^{12} \approx 0.282$, $L \ge \frac{4.605}{0.332} \approx 13.9$, so 14 cupboards. Irrelevant: $0.5^{12} = 0.00024$, times 14: about $0.34\%$. Twice as much memory, but 30 times less work when searching! For large amounts, many bits *and* many cupboards are worth it."""),
    ("help", "A company has 80,000 help articles as vectors with 384 numbers. A consultant recommends a vector database for 2,000 dollars a month. Calculate roughly what brute force would cost, and write a recommendation. What would have to change for you to decide differently?",
     r"""**The bill:** $80{,}000 \cdot 384 \approx 31$ million multiplications per question. A normal processor core does several billion per second with NumPy: so roughly 5 to 10 milliseconds. Memory: $80{,}000 \cdot 384 \cdot 4 \approx 123$ megabytes. That fits onto any telephone.

At 20 questions per second, that's about 10 to 20% of one core.

**Recommendation:** load the vectors into a NumPy array, one matrix multiplication per question, `argpartition`, finished. Exact, 20 lines of code, no maintenance, no additional system that can fail. If you already have a normal database, an extension for vectors is often enough (for example for PostgreSQL), and you get saving, rights and filters at no extra cost.

**What would change my mind:**

- a hundred times more vectors (8 million): then 0.5 to 1 second per question
- several thousand questions per second
- permanent adding and deleting by many users at once, with access rights per document
- a team that otherwise has to build all of this itself

And even then, I'd first measure what recall and what waiting time are really needed. Technology that you don't need is the most expensive one."""),
    ("help", "Your search with HNSW has a recall@10 of 97%. Then a filter is added: \"only documents that this user may see\". For some users, the recall falls to 30%, and sometimes not even 10 results come back. Explain why, and name three possible solutions with their disadvantages.",
     r"""**Why?** The walk through the graph collects, for example, the best 40 candidates, *and only then* are the forbidden ones thrown out. If a user may only see 2% of the documents, on average less than one of the 40 is left.

**Solution 1: collect more.** Remember 2,000 candidates instead of 40. Simple, but slow, and for users with 0.1%, not enough either.

**Solution 2: filter while walking.** You also walk *over* forbidden points (they're needed as bridges!), but only collect permitted ones. Then the search doesn't stop until there are enough permitted ones. The result is better, but with very strict filters, the walk becomes very long, because it nearly only meets forbidden ones. If you leave out the forbidden ones *as bridges, too*, the network falls apart: that's the "only near links" from our table again.

**Solution 3: filter first, then brute force.** If only a few thousand documents remain, just calculate them all. Exact and fast. For users who may see nearly everything, it's too slow.

**What good systems do:** estimate how many are permitted, and choose: few → solution 3, many → solution 2.

**Alternative:** a separate small index per customer or department, if the groups are clearly divided. Clean and safe, but with many overlapping rights, there will be a lot of them.

**And one more thought:** here, it isn't only about recall, but about *access rights*. A forbidden document must never appear, not even by mistake. So check the rights once more at the very end, whichever solution you choose."""),
    ("help", "**An open problem. There's no recipe this time.** A museum has 3 million photos of artworks, and visitors shall take a picture with their phone and find out in under half a second which work it is. The photos of the visitors are crooked, dark, and partly covered. Every week, 5,000 works are added. Plan the search. How do you get from a picture to a vector? Which index? How do you notice that the *right* one isn't in there at all? How do you measure whether it works?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. The vector is more important than the index.** The best search is of no use if a crooked photo and the original have different vectors. So use a network that's been trained to give similar vectors for the same work under different light and from different angles. Create training pairs yourself: turn, darken, cover, add reflections. (You'll learn how in Part D: contrastive learning.)

**2. The size.** 3 million × 512 numbers × 4 bytes ≈ 6 GB. Fits into the memory. HNSW with 16 to 32 friends per point: a few milliseconds per question. Brute force on a graphics card would even be possible, too (1.5 billion steps, a few milliseconds): exact, and new works are simply appended. Calculate both.

**3. Then check more closely.** The index gives the 50 best candidates. A slower, more precise method compares them in detail (for example, do characteristic points in both pictures match geometrically?). That's the funnel from B7.5.

**4. "Not in the collection."** The search *always* returns something. So you need a limit: is the best one clearly nearer than the second-best *other* work? Below the limit, the app says honestly: "I'm not sure. Is it one of these three?" Set the limit with photos of works that are deliberately *not* in there.

**5. New works.** HNSW can add things while running. 5,000 per week are no problem. Withdrawn works: mark them as deleted, and rebuild the index once a month.

**6. Measuring.** Real visitors' photos, not the clean ones! 500 works, photographed by 20 people with old phones. Recall@1 and recall@50 of the whole path, *separately*: does the vector fail, or the index? For this, compare with brute force: if that finds it and HNSW doesn't, turn the knobs. If brute force doesn't find it either, no index will help.

**7. Half a second** includes the upload! In the museum, the network is bad. So calculate the vector on the phone (2 KB instead of 3 MB are sent).

The separation in point 6 is the most valuable thought: *is it the vector, or the search?* In practice, it's nearly always the vector."""),
]))

PRACTICE = (maths([
    (r"5 million vectors with 200 numbers each. How many *billion* multiplications does brute force need per question?", "1", 0.001, r"Multiply the number of vectors by the dimension $d$, then divide by $10^9$ to express the count in billions."),
    (r"KD-tree: the question has $y = 12$, and the border is at $y = 9$. Up to which best distance may you leave out the other side?", "3", 0.001, r"You can prune the far side only when your current best distance is smaller than the perpendicular distance from the query to the splitting plane."),
    (r"A balanced tree with 1,024 points and one point per box. How many decisions are needed to get to the bottom?", "10", 0.001, r"Each split halves the remaining points, so the tree depth is $\log_2 N$."),
    (r"LSH: the angle is $60°$. With what probability is one bit the same? (3 decimals)", "0.667", 0.001, r"For random-hyperplane LSH, two vectors at angle $\theta$ share the same sign bit with probability $1 - \frac{\theta}{180^\circ}$."),
    (r"The same bit with $p = 0.9$. All 5 bits the same with ...? (2 decimals)", "0.59", 0.006, r"For independent hash bits with match probability $p$, the chance that all $b$ bits match is $p^b$."),
    (r"One cupboard finds the neighbour with 40%. Three independent ones? (3 decimals)", "0.784", 0.001, r"Compute the probability that *none* of the independent tables finds the neighbour ($(1 - p)^L$), then subtract from $1$."),
    (r"The true neighbours: $\{2, 5, 7, 9, 11\}$. Found: $\{2, 5, 8, 9, 30\}$. What's the recall@5?", "0.6", 0.001, r"Recall@$k$ is the fraction of the $k$ true neighbours that appear in the retrieved set: $|\text{true} \cap \text{found}| / k$."),
    (r"1 million vectors in 2,000 equal piles, 8 are opened. How many comparisons including the centres?", "6000", 0.5, r"Add the number of coarse cluster centroids checked to the number of points inside the opened clusters ($n_{\text{probe}} \times N / C$)."),
    (r"Two vectors of length 1 with an angle of $60°$. What's their *squared* Euclidean distance? ($\cos 60° = 0.5$)", "1", 0.001, r"Expand $\|\mathbf{u} - \mathbf{v}\|_2^2 = \|\mathbf{u}\|_2^2 + \|\mathbf{v}\|_2^2 - 2\mathbf{u}\cdot\mathbf{v}$ for unit vectors."),
]), coding([
    ("Write `top_k(distances, k)`: the positions of the `k` smallest distances, the smallest first, *without* sorting the whole list: keep only the best `k` so far. With equal distances, the smaller position comes first. (The tests count comparisons only roughly: a list with at most `k` entries is what matters.)",
     "def top_k(distances, k):\n    # TODO\n    pass\n\nprint(top_k([5, 1, 4, 2, 3], 3))",
     "import bisect\n\ndef top_k(distances, k):\n    best = []\n    for i, d in enumerate(distances):\n        if len(best) < k or (d, i) < best[-1]:\n            bisect.insort(best, (d, i))\n            if len(best) > k:\n                best.pop()\n    return [i for d, i in best]\n\nprint(top_k([5, 1, 4, 2, 3], 3))",
     "assert top_k([5, 1, 4, 2, 3], 3) is not None, 'nothing is returned yet'\nassert top_k([5, 1, 4, 2, 3], 3) == [1, 3, 4]\nassert top_k([2, 1, 1, 2], 3) == [1, 2, 0], 'ties: the smaller position first'\nassert top_k([7], 5) == [0]\nassert top_k([3, 2, 1], 1) == [2]\nimport random\nrandom.seed(0)\n_d = [random.random() for _ in range(3000)]\nassert top_k(_d, 10) == sorted(range(3000), key=lambda i: _d[i])[:10]",
     ["Keep a sorted list of pairs `(distance, position)`.", "`bisect.insort` inserts at the right place, and `pop()` throws out the worst one."]),
    ("Write `buckets(vectors, planes)`: a dictionary from the bit pattern (as text, for example `'101'`) to the list of positions of the vectors with this pattern. The bit is 1 if the dot product with the plane is *greater* than 0.",
     "def buckets(vectors, planes):\n    # TODO\n    pass\n\nprint(buckets([[2, -1], [3, -1], [-1, 2]], [[1, 0], [0, 1]]))",
     "def buckets(vectors, planes):\n    result = {}\n    for i, v in enumerate(vectors):\n        key = ''.join('1' if sum(a * b for a, b in zip(v, p)) > 0 else '0' for p in planes)\n        result.setdefault(key, []).append(i)\n    return result\n\nprint(buckets([[2, -1], [3, -1], [-1, 2]], [[1, 0], [0, 1]]))",
     "_b = buckets([[2, -1], [3, -1], [-1, 2]], [[1, 0], [0, 1]])\nassert _b is not None, 'nothing is returned yet'\nassert _b == {'10': [0, 1], '01': [2]}\nassert buckets([[0, 0]], [[1, 1]]) == {'0': [0]}, 'exactly 0 gives the bit 0'\nassert buckets([[1, 2, 3], [2, 4, 6]], [[1, -1, 0], [0, 1, 0], [1, 1, -1]]) == {'010': [0, 1]}, 'the length plays no role'",
     ["For each plane: `sum(a * b for a, b in zip(v, p))`.", "`result.setdefault(key, []).append(i)` creates the list if it doesn't exist yet."]),
    ("Write `walk(points, friends, start, goal)`: greedy search on a number line. `points[i]` is the position of the point `i`, and `friends[i]` is the list of its friends. Always go to the friend who's nearest to the `goal` (with a tie: the first one in the list), but only if they're *nearer* than you are. Return the path as a list of points, including the start.",
     "def walk(points, friends, start, goal):\n    # TODO\n    pass\n\npoints = [0, 10, 20, 30, 40, 50]\nfriends = {0: [1, 4], 1: [0, 2], 2: [1, 3], 3: [2, 4], 4: [3, 5, 0], 5: [4]}\nprint(walk(points, friends, 0, 48))",
     "def walk(points, friends, start, goal):\n    path = [start]\n    while True:\n        here = path[-1]\n        best = min(friends[here], key=lambda i: abs(points[i] - goal), default=here)\n        if abs(points[best] - goal) >= abs(points[here] - goal):\n            return path\n        path.append(best)\n\npoints = [0, 10, 20, 30, 40, 50]\nfriends = {0: [1, 4], 1: [0, 2], 2: [1, 3], 3: [2, 4], 4: [3, 5, 0], 5: [4]}\nprint(walk(points, friends, 0, 48))",
     "_p = [0, 10, 20, 30, 40, 50]\n_f = {0: [1, 4], 1: [0, 2], 2: [1, 3], 3: [2, 4], 4: [3, 5, 0], 5: [4]}\nassert walk(_p, _f, 0, 48) is not None, 'nothing is returned yet'\nassert walk(_p, _f, 0, 48) == [0, 4, 5], 'the long friendship saves three steps'\nassert walk(_p, _f, 5, 12) == [5, 4, 0, 1], 'a jump past the goal, and one step back'\nassert walk(_p, _f, 2, 21) == [2], 'nobody is nearer'\nassert walk([0, 5, 9], {0: [], 1: [0, 2], 2: [1]}, 0, 9) == [0], 'without friends, you stay'\nassert walk(_p, {i: [j for j in (i - 1, i + 1) if 0 <= j < 6] for i in range(6)}, 0, 50) == [0, 1, 2, 3, 4, 5], 'only near friends: a long way'",
     ["A loop that ends when no friend is nearer.", "`min(friends[here], key=..., default=here)` also works for an empty list."]),
]), concepts([
    ("Why does a KD-tree look at nearly all the points when there are 20 dimensions?", ["Because the tree is built wrongly", "Because sorting takes longer", "Because even the nearest neighbour is far away, so nearly every border is nearer than the best distance", "Because the median can't be calculated in 20 dimensions"], 2, "The ball around the question must be large enough to contain a neighbour. In 20 dimensions, it then sticks out of nearly every box."),
    ("You raise the number of bits per cupboard in LSH from 8 to 16, and change nothing else. What happens?", ["Fewer candidates, but also a lower recall", "More candidates and a higher recall", "The same recall, only faster", "The angles get smaller"], 0, "With 16 bits, all 16 must match. This rarely happens, even for similar vectors. You need more cupboards to make up for it."),
    ("Your approximate search has a recall@10 of 96%. The recommendations are just as good as with an exact search, but twenty times faster. What do you do?", ["Raise the recall to 100%", "Go back to brute force, because mistakes are mistakes", "Reduce the number of dimensions to 2", "Leave it as it is: what counts is the final result"], 3, "The missing neighbours are replaced by nearly equally good ones. Whoever insists on 100% pays twenty times as much for nothing."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which statements are true? Select all.", [0, 2, 4], "LSH may miss neighbours. And brute force is often the best choice for small amounts.", {"options": ["A KD-tree always finds the true nearest neighbour", "LSH guarantees that the nearest neighbour is found", "In a graph search, long links prevent you from staying in one region", "Brute force should never be used", "An index only fits the distance for which it was built"]}),
    ("numerical", "Numerical", r"Two vectors have an angle of $36°$. With what probability do they get the same LSH bit?", "0.8", r"$1 - \frac{36}{180} = 0.8$.", {"tolerance": 0.001}),
    ("true-false", "Theory", "With 500 dimensions and random data, a KD-tree is clearly faster than brute force.", 1, "False: it looks at practically all the points, and climbing around in the tree costs time in addition.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", "One cupboard finds a similar vector with a probability of 50%. With what probability do 4 independent cupboards find it? (4 decimals)", "0.9375", r"$1 - 0.5^4 = 0.9375$.", {"tolerance": 0.0006}),
    ("mcq", "Intuition", "What do the upper floors of HNSW do?", 3, "Few points, long links: like a motorway. Only on the ground floor do you look for the exact house.", {"options": ["They save the vectors that are used most often", "They contain the exact distances", "They reduce the number of dimensions", "They bring you quickly into the right region, in a few long steps"]}),
    ("numerical", "Numerical", "Of the 10 true neighbours, an approximate search finds 9 for the first question, 10 for the second, and 8 for the third. What's the mean recall@10?", "0.9", r"$\frac{0.9 + 1 + 0.8}{3} = 0.9$.", {"tolerance": 0.001}),
    ("debugging", "Coding", "The KD-tree search sometimes returns the wrong neighbour. What's wrong?", 1, "It must go to the other side if the border is *nearer* than the best one: `abs(q[axis] - border) <= best_distance`.", {"code": "search(near)\nif abs(q[axis] - border) > best_distance:\n    search(far)",
        "options": ["`near` must be searched after `far`", "The comparison is the wrong way round: it leaves out exactly the sides that it must look at", "`abs` is superfluous", "The border must be the mean instead of the median"]}),
    ("interpretation", "Practical", "Exact search: the kNN has an accuracy of 91.2%. With HNSW and a recall of 90%: 91.0%. With a recall of 99%: 91.2%, but three times slower. What's a sensible choice?", 2, "0.2 percentage points against three times the time: usually the fast one is good enough. But that's a decision with your costs in mind, and not a law of nature.", {"options": ["Only the exact search is correct", "99%, because recall must always be at least 99%", "Usually the setting with 90%: the final result is nearly the same", "None of them, because the accuracy is below 95%"]}),
    ("ordering", "Practical", "Order the steps for setting up an approximate search.", [1, 3, 0, 2], "First the truth, then the index, then the knobs. And then keep watching.", {"items": ["Turn the knobs until the recall and the time fit", "Calculate the true neighbours for about 1,000 real questions by brute force", "In operation: check the recall regularly, since the amount grows", "Build the index with the right distance"]}),
    ("interview", "Intuition", "An interviewer asks: *\"How does a vector database find similar documents so quickly?\"* Write your answer, then tick the points you covered.",
     ["Approximate instead of exact: with many dimensions, trees fail, and brute force costs n times d", "Explains one method properly, for example HNSW: a graph with near and long links, several floors, greedy search with a memory", "Names the trade-off and its measure: recall@k against time and memory, and that brute force is enough for small amounts"], "A good last sentence: \"And I'd measure the recall with our own questions before I trust any default setting.\"", {}),
])

STARTER = '''import heapq
import numpy as np


def brute(X, q, k):
    # TODO: the numbers of the k nearest rows of X (Euclidean), the nearest first. With a tie: the smaller number first.
    pass


def build(X, rows=None, leaf=5):
    # TODO: rows = the row numbers in this box (None: all of them). If there are at most "leaf" of them, return the array itself.
    # Otherwise: axis = the column with the largest range (max - min). Sort the rows by it (stable), middle = len // 2.
    # Return the tuple (axis, border, left tree, right tree). The border is the value of the row at position "middle",
    # which belongs to the right-hand side.
    pass


def nearest(X, tree, q):
    # TODO: (number of the nearest row, number of rows whose distance was calculated).
    # First visit the side on which q lies (left if q[axis] < border). Visit the other one only if the border
    # isn't further away than the best distance so far.
    pass


def signature(X, planes):
    # TODO: for each row of X (or a single vector) one whole number: bit i is 1 if the dot product with planes[i] is > 0.
    # Bit i counts 2 ** i.
    pass


def lsh_candidates(X, q, tables):
    # TODO: tables is a list of "planes" arrays. All rows that have the same signature as q in at least one of them, sorted.
    pass


def recall(found, truth):
    # TODO: two lists of lists: the mean share of the true neighbours that were found
    pass


def graph_search(X, links, q, k, ef, start=0):
    # TODO: greedy walk with a memory of the "ef" best points so far.
    #   todo: a heap with the points whose friends still have to be looked at (nearest first), at first only the start.
    #   Take the nearest one out of it. If the memory is full, and this point is further away than the worst one in the memory: stop.
    #   Otherwise look at each friend that hasn't been seen yet. If the memory isn't full, or the friend is nearer than the worst one:
    #   put it into both todo and the memory (and throw the worst one out of the memory if there are more than ef).
    # Return (the k best ones, the nearest first; number of points seen)
    pass


# ---- the demo ----
rng = np.random.default_rng(0)
if build(rng.random((20, 2))) is not None and nearest(rng.random((20, 2)), build(rng.random((20, 2))), np.zeros(2)) is not None:
    for d in (2, 5, 10, 20):
        P = rng.random((2000, d))
        tree = build(P)
        print(f"{d:>2} dimensions: the tree looks at {np.mean([nearest(P, tree, q)[1] for q in rng.random((10, d))]) / 2000:.1%} of the points")

centres = rng.normal(size=(40, 16))
X = centres[rng.integers(40, size=2000)] + 0.6 * rng.normal(size=(2000, 16))
Q = centres[rng.integers(40, size=40)] + 0.6 * rng.normal(size=(40, 16))
if brute(X, Q[0], 10) is not None and recall([[1]], [[1]]) is not None:
    truth = [brute(X, q, 10) for q in Q]
    if lsh_candidates(X, Q[0], [rng.normal(size=(4, 16))]) is not None:
        for bits, tables in ((8, 5), (8, 20)):
            planes = [rng.normal(size=(bits, 16)) for _ in range(tables)]
            ids = [lsh_candidates(X, q, planes) for q in Q]
            found = [[c[i] for i in brute(X[c], q, 10)] if c else [] for c, q in zip(ids, Q)]
            print(f"LSH, {bits} bits, {tables:>2} cupboards:  looked at {np.mean([len(c) for c in ids]) / 2000:>5.1%}   recall {recall(found, truth):.0%}")
    D = (X ** 2).sum(1)[:, None] + (X ** 2).sum(1) - 2 * X @ X.T
    near = [set(row[1:9].tolist()) for row in np.argsort(D, axis=1)]
    for i in range(2000):
        for j in list(near[i]):
            near[j].add(i)
    mixed = [s | set(rng.integers(2000, size=6).tolist()) for s in near]
    if graph_search(X, near, Q[0], 10, 30) is not None:
        for name, links in (("only near friends", near), ("plus 6 random ones", mixed)):
            out = [graph_search(X, links, q, 10, 30) for q in Q]
            print(f"graph, {name:<19} looked at {np.mean([n for _, n in out]) / 2000:>5.1%}   recall {recall([f for f, _ in out], truth):.0%}")
'''
M1 = """import numpy as np
_X = np.array([[1.0, 2], [3, 6], [4, 1], [6, 5], [8, 3], [9, 7]])
_b = brute(_X, np.array([8.0, 4]), 3)
assert _b is not None, 'brute returns nothing yet'
assert list(_b) == [4, 3, 5] and list(brute(np.zeros((4, 2)), np.ones(2), 2)) == [0, 1]
_t = build(_X, leaf=3)
assert _t is not None, 'build returns nothing yet'
assert _t[0] == 0 and _t[1] == 6 and sorted(_t[2]) == [0, 1, 2] and sorted(_t[3]) == [3, 4, 5]
assert build(np.array([[0.0, 0], [1, 9], [2, 5], [0, 3]]), leaf=2)[:2] == (1, 5), 'the column with the largest range'
_n = nearest(_X, _t, np.array([8.0, 4]))
assert _n is not None, 'nearest returns nothing yet'
assert tuple(_n) == (4, 3), 'the left half can be left out'
assert tuple(nearest(_X, _t, np.array([6.5, 4]))) == (3, 6), 'near the border, you have to look on both sides'
_r = np.random.default_rng(0)
_P = _r.random((1500, 3))
_tree, _seen = build(_P), []
for _q in _r.random((60, 3)) * 1.2 - 0.1:
    _i, _c = nearest(_P, _tree, _q)
    assert _i == brute(_P, _q, 1)[0], 'the answer must always be exact'
    _seen.append(_c)
assert np.mean(_seen) < 120, 'and it should save most of the work'"""
M2 = """import numpy as np
_s = signature(np.array([[2.0, -1], [-1, 2], [0, 0]]), np.array([[1.0, 0], [1, 1], [0, 1], [-1, 2]]))
assert _s is not None, 'signature returns nothing yet'
assert list(_s) == [3, 14, 0], 'bit 0 counts 1, bit 1 counts 2, bit 2 counts 4, ...; exactly 0 gives no bit'
assert int(np.ravel(signature(np.array([2.0, -1]), np.array([[1.0, 0], [0, 1]])))[0]) == 1, 'a single vector, too'
_X = np.array([[1.0, 0.2], [1, -0.2], [-1, 0.1], [0.2, 1], [3, 0.5]])
_A, _B = np.array([[1.0, 0], [0, 1]]), np.array([[1.0, 1], [1, -1]])
_c = lsh_candidates(_X, np.array([1.0, 0.1]), [_A])
assert _c is not None, 'lsh_candidates returns nothing yet'
assert list(_c) == [0, 3, 4] and list(lsh_candidates(_X, np.array([1.0, 0.1]), [_A, _B])) == [0, 1, 3, 4], 'one cupboard is enough'
_r = np.random.default_rng(0)
_v, _u = np.array([1.0, 0]), np.array([np.cos(np.pi / 6), np.sin(np.pi / 6)])
_p = signature(np.array([_v, _u]), _r.normal(size=(40, 2)))
_e = recall([[1, 2, 3], [4, 5]], [[3, 9, 1], [4, 5]])
assert _e is not None, 'recall returns nothing yet'
assert np.isclose(_e, (2 / 3 + 1) / 2) and recall([[]], [[1, 2]]) == 0 and recall([[1]], [[1, 2]]) == 0.5, 'divide by the number of true neighbours'"""
M3 = """import numpy as np
_X = np.array([[0.0], [10], [20], [30], [40], [50]])
_L = [[1, 4], [0, 2], [1, 3], [2, 4], [3, 5, 0], [4]]
_g = graph_search(_X, _L, np.array([48.0]), 1, 1)
assert _g is not None, 'graph_search returns nothing yet'
assert list(_g[0]) == [5] and _g[1] == 5, '0 sees 1 and 4, 4 sees 3 and 5, and 5 sees nothing new'
_trap = np.array([[0.0], [6], [-3], [9.0]])
_way = [[1, 2], [0], [0, 3], [2]]
assert list(graph_search(np.arange(4.0)[:, None], [[1], [0], [3], [2]], np.array([0.0]), 1, 4, start=3)[0]) == [2], 'begin at the start point: from there, 0 and 1 cannot be reached'
assert list(graph_search(_trap, _way, np.array([10.0]), 1, 1)[0]) == [1], 'with a memory of 1, you get stuck'
assert list(graph_search(_trap, _way, np.array([10.0]), 2, 3)[0]) == [3, 1], 'with a larger one, you find the way around'
_r = np.random.default_rng(0)
_P = _r.normal(size=(400, 4))
_D = ((_P[:, None] - _P[None]) ** 2).sum(-1)
_N = [set(row[1:7].tolist()) | set(_r.integers(400, size=2).tolist()) for row in np.argsort(_D, axis=1)]
_out = [graph_search(_P, _N, _q, 5, 40, 7) for _q in _r.normal(size=(30, 4))]
_r = np.random.default_rng(0)
_r.normal(size=(400, 4))
assert all(len(a) == 5 and len(set(a)) == 5 for a, n in _out) and np.mean([n for a, n in _out]) < 250
_q = _P[3] + 0.01
_f = graph_search(_P, _N, _q, 5, 40, 7)[0]
assert _f[0] == 3 and list(_f) == sorted(_f, key=lambda i: ((_P[i] - _q) ** 2).sum()), 'the nearest first'"""

write_chapter(MODULE, "cl-neighbours", SLUG, "Fast Neighbour Search", [
    ("KD-tree", "Divides the points in the middle, again and again, along one axis at a time. When searching, whole regions can be left out."),
    ("approximate nearest neighbour", "A search that nearly always finds very near neighbours, but doesn't guarantee the nearest ones. Much faster."),
    ("recall@k", "The share of the k true neighbours that the search has found."),
    ("locality-sensitive hashing", "Hashing in which similar vectors land in the same drawer with a high probability.", r"p = 1 - \tfrac{\theta}{180°}"),
    ("inverted file index", "The vectors are sorted into piles, and only the piles nearest to the question are opened."),
    ("HNSW", "A graph with several floors: at the top few points with long links, and at the bottom all of them. Greedy search from top to bottom."),
    ("vector database", "A fast neighbour search, plus everything around it: saving, updating, access rights, filters."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, """
**Build the core of a vector database.** Three ways to find neighbours without looking at everything.

1. `brute`, `build` and `nearest`: the exact answer, first simply, and then with a KD-tree that counts its own work.
2. `signature`, `lsh_candidates` and `recall`: drawers for similar vectors, and a measure for what gets lost.
3. `graph_search`: from friend to friend, with a memory.

Then read the output. From how many dimensions on is the tree no longer worth it? What do 20 cupboards bring compared with 5, and what do they cost? And look at the last two lines: the near friends are identical in both of them. Try 1 and 20 random friends instead of 6. Is more always better?""", STARTER, [
    ("Exact", "Brute force and KD-tree.", M1), ("Drawers", "Bits, cupboards and recall.", M2), ("Friends of friends", "Graph search with a memory.", M3)]))
