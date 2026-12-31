"""
Generates B5.1 "k-Means Clustering" (topics as in ISLP Ch. 12 and Géron Ch. 9, written in our own words).

Run from the repo root:
    python3 scripts/content/unsupervised/b5_1_kmeans.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "unsupervised", "chapters", "01-k-means.json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


_ns = {}
_sol = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "01-k-means.apply.py"), encoding="utf-8").read()
exec(_sol, _ns)

# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
close = lambda a, b, tol=5e-4: abs(a - b) < tol
P5 = np.array([1.0, 3, 8, 10, 12]).reshape(-1, 1)
C = np.array([[1.0], [3.0]])
_lab = _ns["assign"](P5, C)
assert list(_lab) == [0, 1, 1, 1, 1]
C = _ns["move"](P5, _lab, C)
assert C.ravel().tolist() == [1, 8.25] and close(_ns["inertia"](P5, _lab, C), 44.75)
_lab = _ns["assign"](P5, C)
assert list(_lab) == [0, 0, 1, 1, 1]
C = _ns["move"](P5, _lab, C)
assert C.ravel().tolist() == [2, 10] and _ns["inertia"](P5, _lab, C) == 10 and list(_ns["assign"](P5, C)) == list(_lab)
sil = lambda a, b: (b - a) / max(a, b)
assert sil(2, 8) == 0.75 and close(sil(2, 9), 0.778) and sil(3, 12) == 0.75 and sil(2, 10) == 0.8
assert (2 + 4) / 2 == 3 and 1 + 1 == 2 and (4 + 6 + 11) / 3 == 7 and (1 + 3 + 8) / 3 == 4 and 9 + 1 + 16 == 26 and 3**2 + 4**2 == 25


def park(rng, n=60):
    """The same data as in the Apply demo: four groups of customers (visits per month, rupees per visit)."""
    groups = [((4, 30), (1.2, 8)), ((22, 25), (3, 6)), ((20, 90), (3, 12)), ((5, 120), (1.5, 15))]
    return np.vstack([rng.normal(m, s, (n, 2)) for m, s in groups])


_rng = np.random.default_rng(0)
_X = park(_rng)
_Z = (_X - _X.mean(axis=0)) / _X.std(axis=0)
KS = list(range(1, 9))
_fits = [_ns["kmeans"](_Z, k, _rng) for k in KS]
INERTIA = [round(f[2] / _fits[0][2], 3) for f in _fits]
SILH = [round(_ns["silhouette"](_Z, f[1]), 3) for f in _fits[1:]]
print("inertia", INERTIA, "silhouette", SILH)
assert int(np.argmax(SILH)) == 2


def polyline(xs, ys):
    """The straight-line connection of the points as one formula with abs()."""
    slopes = [(b - a) / (q - p) for a, b, p, q in zip(ys, ys[1:], xs, xs[1:])]
    turn = [(t - s) / 2 for s, t in zip(slopes, slopes[1:])]
    slope = (slopes[0] + slopes[-1]) / 2
    f = lambda x, c: c + slope * x + sum(t * abs(x - k) for t, k in zip(turn, xs[1:]))
    c = ys[0] - f(xs[0], 0)
    assert all(abs(f(x, c) - y) < 1e-9 for x, y in zip(xs, ys))
    return f"{c:.6f} + ({slope:.6f})*x" + "".join(f" + ({t:.6f})*abs(x - {k})" for t, k in zip(turn, xs[1:]))


# cost of two carts on a line: for each person, the squared way to the nearest one, written without min()
_near = lambda p: f"(({p}-c)^2 + ({p}-x)^2 - abs(({p}-c)^2 - ({p}-x)^2))/2"
COST = " + ".join(_near(p) for p in (1, 3, 8, 10, 12))
_cost = lambda c, x: eval(COST.replace("^", "**"), {"c": c, "x": x, "abs": abs})
assert _cost(2, 10) == 10 and _cost(10, 2) == 10 and _cost(2, 2) == 202

TRACE_CODE = """people = [1, 3, 8, 10, 12]
carts = [1, 3]
nearest = [min(range(2), key=lambda j: abs(p - carts[j])) for p in people]
left = [p for p, j in zip(people, nearest) if j == 0]
right = [p for p, j in zip(people, nearest) if j == 1]
carts = [sum(left) / len(left), sum(right) / len(right)]
nearest = [min(range(2), key=lambda j: abs(p - carts[j])) for p in people]
left = [p for p, j in zip(people, nearest) if j == 0]
right = [p for p, j in zip(people, nearest) if j == 1]
carts = [sum(left) / len(left), sum(right) / len(right)]"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {x: (list(c) if isinstance(c, list) else c) for x, c in ns.items() if x != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[5]["vars"]["carts"] == [1, 8.25] and TRACE[9]["vars"]["carts"] == [2, 10]
for step, note in zip(TRACE, [
        "Five people along a path. The numbers are metres.",
        "A bad start: both carts are on the left.",
        "Everyone goes to the nearest cart: 0 or 1.",
        "Only one person is with the first cart.",
        "Everybody else is with the second one.",
        "Each cart moves to the middle of its group.",
        "Now the person at 3 changes to the first cart.",
        "The first group has grown...",
        "...and the second one shrunk.",
        "The carts are now at 2 and 10. From here on, nothing changes any more."]):
    step["note"] = note

CODE_LINE = """people = [1, 3, 8, 10, 12]

def kmeans(carts):
    print('start:', carts)
    while True:
        groups = [[] for _ in carts]
        for p in people:                               # 1. everyone goes to the nearest cart
            groups[min(range(len(carts)), key=lambda j: abs(p - carts[j]))].append(p)
        new = [sum(g) / len(g) if g else c for g, c in zip(groups, carts)]      # 2. carts move
        cost = sum((p - c) ** 2 for g, c in zip(groups, new) for p in g)
        print('  groups', groups, ' carts', [round(c, 2) for c in new], ' cost', round(cost, 2))
        if new == carts:
            return
        carts = new

kmeans([1, 3])
kmeans([1, 3, 8])
kmeans([1, 10, 12])"""

CODE_LUCK = """import random
random.seed(4)

middles = [(0, 0), (6, 0), (0, 6), (6, 6), (3, 12)]
people = [(random.gauss(x, 0.7), random.gauss(y, 0.7)) for x, y in middles for _ in range(40)]

def far(p, q):
    return (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2

def run(carts):
    for _ in range(50):
        groups = [[] for _ in carts]
        for p in people:
            groups[min(range(5), key=lambda j: far(p, carts[j]))].append(p)
        carts = [(sum(x for x, _ in g) / len(g), sum(y for _, y in g) / len(g)) if g else c for g, c in zip(groups, carts)]
    return sum(min(far(p, c) for c in carts) for p in people)

def spread_out():                        # k-means++: prefer people who are far from all the carts so far
    carts = [random.choice(people)]
    while len(carts) < 5:
        carts.append(random.choices(people, [min(far(p, c) for c in carts) for p in people])[0])
    return carts

print('ten random starts:   ', sorted(round(run(random.sample(people, 5))) for _ in range(10)))
print('ten k-means++ starts:', sorted(round(run(spread_out())) for _ in range(10)))"""

OUT_LINE, OUT_LUCK = run(CODE_LINE), run(CODE_LUCK)
print(OUT_LINE, OUT_LUCK, sep="\n")

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np


def squared_distances(X, C):
    # TODO: one row per example, one column per centre: the squared Euclidean distance
    pass


def assign(X, C):
    # TODO: for each example, the number of the nearest centre
    pass


def move(X, labels, C):
    # TODO: the new centres: the mean of each group. A centre without any example stays where it is.
    pass


def inertia(X, labels, C):
    # TODO: the sum of the squared distances of all examples to their own centre
    pass


def spread_out_start(X, k, rng):
    # TODO (k-means++): the first centre is a random example. Each further one is a random example too, but the
    # probability is proportional to its squared distance to the nearest centre so far (rng.choice(..., p=...)).
    # Return an array with k rows.
    pass


def lloyd(X, C, max_steps=100):
    # TODO: assign, then repeat: move, assign. Stop when the labels no longer change. Return (centres, labels).
    pass


def kmeans(X, k, rng, restarts=10):
    # TODO: several starts with spread_out_start. Return (centres, labels, inertia) of the best run.
    pass


def silhouette(X, labels):
    # TODO: the mean over all examples of (b - a) / max(a, b).
    # a: mean distance to the OTHER members of its own group. b: mean distance to the nearest other group.
    # An example that is alone in its group counts as 0. (Here you need real distances: take the root.)
    pass


def choose_k(X, ks, rng):
    # TODO: return (the k with the highest silhouette, list of all silhouettes)
    pass


def customers(rng, n=60):
    # visits per month, rupees per visit
    groups = [((4, 30), (1.2, 8)), ((22, 25), (3, 6)), ((20, 90), (3, 12)), ((5, 120), (1.5, 15))]
    return np.vstack([rng.normal(m, s, (n, 2)) for m, s in groups])


rng = np.random.default_rng(0)
X = customers(rng)
mean, std = X.mean(axis=0), X.std(axis=0)
Z = (X - mean) / std                                       # without this, the rupees would decide everything
if squared_distances(Z, Z[:2]) is not None and kmeans(Z, 2, rng) is not None:
    k, scores = choose_k(Z, range(2, 8), rng)
    print("silhouette for k = 2 to 7:", np.round(scores, 2), "-> k =", k)
    C, labels, cost = kmeans(Z, k, rng)
    for j in np.argsort(C[:, 0]):
        visits, rupees = C[j] * std + mean
        print(f"group with {np.sum(labels == j):>3} customers: {visits:>4.1f} visits per month, {rupees:>5.1f} rupees per visit")
'''
M1_TESTS = """import numpy as np
_X, _C = np.array([[1.0, 2.0], [4.0, 6.0], [0.0, 0.0]]), np.array([[1.0, 2.0], [4.0, 5.0], [90.0, 90.0]])
_d = squared_distances(_X, _C)
assert _d is not None, 'squared_distances returns nothing yet'
assert _d.shape == (3, 3) and np.allclose(_d[:, :2], [[0, 18], [25, 1], [5, 41]]), 'rows: examples, columns: centres. No root'
assert assign(_X, _C) is not None, 'assign returns nothing yet'
_l = assign(_X, _C)
assert list(_l) == [0, 1, 0]
_n = move(_X, _l, _C)
assert _n is not None, 'move returns nothing yet'
assert np.allclose(_n, [[0.5, 1], [4, 6], [90, 90]]), 'the mean of each group. An empty group keeps its old centre'
assert abs(move(np.array([[0.0], [0.0], [9.0]]), np.zeros(3, dtype=int), np.array([[5.0]]))[0, 0] - 3) < 1e-12, 'the mean, not the median'
assert inertia(_X, _l, _n) is not None, 'inertia returns nothing yet'
assert abs(inertia(_X, _l, _n) - 2.5) < 1e-12, 'only the distance to the OWN centre counts'"""
M2_TESTS = """import numpy as np
_r = np.random.default_rng(0)
_X = np.vstack([_r.normal(m, 0.1, (30, 2)) for m in ((0, 0), (5, 0), (0, 5), (5, 5), (20, 20))])
_hits = 0
for _ in range(40):
    _C = spread_out_start(_X, 5, _r)
    assert _C is not None, 'spread_out_start returns nothing yet'
    assert _C.shape == (5, 2) and all((_X == c).all(axis=1).any() for c in _C), 'every start centre must be one of the examples'
    _hits += len(np.unique(np.round(_C / 5), axis=0)) == 5
assert _hits >= 36, 'the start centres should lie in different groups. Use the squared distance to the NEAREST centre as weight'
_S = [spread_out_start(np.array([[0.0], [1.0], [3.0]]), 2, _r).ravel() for _ in range(900)]
_S = [c[1] for c in _S if c[0] == 0]
assert 200 < len(_S) < 400, 'the first centre must be drawn at random'
assert 0.82 < np.mean(np.array(_S) == 3) < 0.97, 'after the centre 0, the example 3 has the weight 9 and the example 1 the weight 1: draw with p = 0.9 and 0.1'
_P = np.array([[1.0], [3], [8], [10], [12]])
_o = lloyd(_P, np.array([[1.0], [3.0]]))
assert _o is not None, 'lloyd returns nothing yet'
assert np.allclose(_o[0], [[2], [10]]) and list(_o[1]) == [0, 0, 1, 1, 1], 'repeat until nothing changes any more'
_k = kmeans(_X, 5, _r)
assert _k is not None, 'kmeans returns nothing yet'
assert _k[2] < 5 and abs(_k[2] - inertia(_X, _k[1], _k[0])) < 1e-9 and sorted(np.bincount(_k[1])) == [30] * 5, 'every example belongs to one of five groups'
_g, _starts = kmeans.__globals__, iter([[0.0, 20], [0, 1], [0, 20]])
_old = _g['spread_out_start']
_g['spread_out_start'] = lambda X, k, rng: np.array(next(_starts), dtype=float).reshape(-1, 1)
try:
    _k = kmeans(np.array([[0.0], [1], [9], [10], [20]]), 2, _r, restarts=3)
finally:
    _g['spread_out_start'] = _old
assert abs(_k[2] - 74.5) < 1e-9, 'three starts end at 82, 74.5 and 82: keep the best run, not the last one'"""
M3_TESTS = """import numpy as np
_P = np.array([[1.0], [3], [8], [10], [12]])
_s = silhouette(_P, np.array([0, 0, 1, 1, 1]))
assert _s is not None, 'silhouette returns nothing yet'
_want = [(9 - 2) / 9, (7 - 2) / 7, (6 - 3) / 6, (8 - 2) / 8, (10 - 3) / 10]
assert abs(_s - np.mean(_want)) < 1e-9, 'a: mean distance to the OTHER members, without the example itself. Real distances, not squared ones'
_s = silhouette(np.array([[0.0], [1], [5], [50]]), np.array([0, 0, 1, 2]))
assert abs(_s - (4 / 5 + 3 / 4) / 4) < 1e-9, 'b uses only the NEAREST other group, and an example that is alone counts as 0'
_s = silhouette(_P, np.array([0, 1, 1, 1, 1]))
assert abs(_s - np.mean([0, -5 / 7, (7 - 11 / 3) / 7, (9 - 11 / 3) / 9, 6 / 11])) < 1e-9, 'divide by the LARGER of a and b. A wrongly assigned example gets a negative value'
_r = np.random.default_rng(1)
_X = np.vstack([_r.normal(m, 0.4, (25, 2)) for m in ((0, 0), (4, 0), (2, 4))])
_c = choose_k(_X, [2, 3, 4, 5], _r)
assert _c is not None, 'choose_k returns nothing yet'
assert _c[0] == 3 and len(_c[1]) == 4 and max(_c[1]) == _c[1][1] > 0.7, 'return k itself and all the scores'"""
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, dict(_ns))
_demo = run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("def customers"):])
print(_demo)

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "un-kmeans",
    "slug": "01-k-means",
    "title": "k-Means Clustering",
    "glossary": [
        {"term": "unsupervised learning", "definition": "Learning from data without right answers. The aim is to find structure."},
        {"term": "clustering", "definition": "Dividing examples into groups, so that members of the same group are similar."},
        {"term": "k-means", "definition": "A clustering method with $k$ centres: each example belongs to the nearest one, and each centre is the mean of its group."},
        {"term": "centre", "definition": "The mean of all the examples in a group. Also called *centroid*."},
        {"term": "inertia", "definition": "The sum of the squared distances of all examples to their centres. k-means makes it small."},
        {"term": "k-means++", "definition": "A clever start: choose the first centres so that they lie far apart."},
        {"term": "elbow", "definition": "The place where the inertia curve bends: more groups hardly bring anything from there on."},
        {"term": "silhouette", "definition": "A number from −1 to 1 that says how well an example fits into its own group, compared with the nearest other one."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Where Do the Carts Go?",
                 "content": "On Sunday, half the town is in the big park, and Meena has three tea carts. Where should she put them, so that nobody has to walk far?\n\nThere's no list with the right answers. Nobody has ever solved this problem before. There are only people, scattered over the grass.\n\n\"Just put them anywhere,\" says her niece. \"Everyone will go to the nearest cart. Then look at who's coming to each one, and push the cart into the *middle* of its customers.\"\n\n\"But then some will be closer to another cart!\"\n\n\"Exactly. They change over. And then you push the carts again.\"\n\nThey do it three times, then four times. The fifth time, nobody changes over any more, and the carts stay where they are. Without a map and without a teacher, three places have been found, and at the same time three groups of people.\n\nThat's **k-means**. And it's our first method that learns *without any answers*."},
                {"id": "u-unsup", "type": "callout",
                 "data": {"variant": "definition", "label": "Learning without answers",
                          "body": "Until now, there was always a target: the drink, the price, the class. In **[[unsupervised learning]]**, we have only the features. The question isn't \"what's the answer?\", but \"what structure is in here?\"\n\n**[[clustering]]** looks for groups: customers with similar habits, texts on the same topic, stars of the same type.\n\nThere's one big difference: without right answers, there's **no accuracy**. You can measure how compact the groups are. Whether they're *useful* is something only you can decide."}},
                {"id": "u-alg", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Two steps, again and again",
                          "body": "**[[k-means]]** needs the number of groups $k$. Start with $k$ positions, for example $k$ random examples. Then repeat:\n\n1. **Assign:** each example goes to the nearest [[centre]].\n2. **Move:** each centre goes to the mean of its examples.\n\nStop when nothing changes any more. This is often called *Lloyd's algorithm*.\n\nFor new examples, prediction is simple too: which centre is the nearest?"}},
                {"id": "u-viz-blobs", "type": "visualizer", "title": "Watch the carts move",
                 "data": {"lens": "cluster-animator", "visualizerData": {
                     "algorithm": "kmeans", "k": 3, "dataset": "blobs", "seed": 2, "init": "random", "showInertia": True,
                     "instructions": "Go through the steps one by one. In the first step, the colours change, and in the second, the centres move. Watch the curve: the inertia falls with each step, quickly at first, and then hardly any more. Then start again with other random positions. Do you always get the same result? Finally, set $k$ to 2 and to 5."}}},
                {"id": "u-we", "type": "worked-example", "title": "Five people, two carts",
                 "data": [
                     {"label": "Data", "content": "Five people stand along a path, at 1, 3, 8, 10 and 12 metres. The carts start at 1 and 3."},
                     {"label": "Assign", "content": "Only the first person is closest to cart A. The four others go to cart B."},
                     {"label": "Move", "content": "A stays at 1. B moves to the mean of 3, 8, 10 and 12, so to $8.25$."},
                     {"label": "Assign again", "content": "The person at 3 is now closer to A (2 metres) than to B ($5.25$). She changes over."},
                     {"label": "Move again", "content": "A moves to 2, and B to 10. After that, nobody changes any more. Done."}],
                 "meta": {"insight": "Even with a poor start, two rounds were enough here. But that isn't guaranteed, as you'll see soon."}},
                {"id": "u-inertia", "type": "callout",
                 "data": {"variant": "theorem", "label": "What k-means minimizes",
                          "body": "The goal is a small **[[inertia]]**: the sum of the squared distances of all examples to their centres,\n\n$$J = \\sum_i \\lVert\\mathbf{x}_i - \\boldsymbol\\mu_{c(i)}\\rVert^2.$$\n\nIn our example, at the end: $1 + 1 + 4 + 0 + 4 = 10$.\n\nNeither of the two steps can ever make $J$ larger. So the algorithm must come to a stop at some point.",
                          "proof": "**Assign:** each example takes the nearest centre, so its own term gets smaller or stays the same. **Move:** for a fixed group, the mean is the point with the smallest sum of squared distances (B1.4, B2.1). There are only finitely many ways to divide $N$ examples into $k$ groups, and $J$ never rises, so there has to be an end."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: one group and its cost",
                 "data": {"steps": [
                     {"content": "Three people stand at 2, 4 and 9. The carts are at 1 and 8."},
                     {"blank": True, "prompt": "How many people go to the first cart? $\\;?$", "format": "numeric", "answer": "2"},
                     {"blank": True, "prompt": "The first cart moves to $\\;?$", "format": "numeric", "answer": "3"},
                     {"content": "The second cart moves to 9."},
                     {"blank": True, "prompt": "The inertia is now $\\;?$", "format": "numeric", "answer": "2"}],
                     "explanation": "$(2 - 3)^2 + (4 - 3)^2 + (9 - 9)^2 = 2$."}},
                {"id": "u-start", "type": "callout",
                 "data": {"variant": "key-idea", "label": "The start decides",
                          "body": "k-means always stops, but not always at the *best* solution. It can get stuck in a **local minimum**: two carts share one group of people, while a third cart has to look after two groups. No single step makes it better, so it stays.\n\nTwo remedies, and you should use both:\n\n- **Many starts:** run it 10 times, and keep the result with the smallest inertia. In scikit-learn, set `n_init=10` yourself: with k-means++, the default is only one start.\n- **[[k-means++]]:** the first centre is random. For each further one, prefer examples that are *far away* from all the centres so far (the probability is proportional to the squared distance). This way, the starts spread out. In scikit-learn, it's the default."}},
                {"id": "u-viz-cost", "type": "visualizer", "title": "A landscape with several valleys",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 13, "label": "position of cart B"},
                     "y": {"min": 0, "max": 210, "label": "inertia"},
                     "params": [{"name": "c", "min": 0, "max": 13, "step": 0.5, "value": 2, "label": "position of cart A"},
                                {"name": "b", "min": 0, "max": 13, "step": 0.5, "value": 5, "label": "position of cart B"}],
                     "functions": [{"expr": COST, "label": "total squared distance of the five people", "color": PURPLE}],
                     "points": [{"x": "b", "y": COST.replace("x", "b"), "label": "you", "color": ORANGE}],
                     "instructions": "The five people are at 1, 3, 8, 10 and 12. With cart A at 2, the best place for B is at 10, with the inertia 10. Then put A at 10: now the best place for B is at 2. It's the same solution with swapped names! Now try A at 6: the curve has *two* valleys, one on each side. Where you end up depends on where you start."}}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "You raise $k$ from 3 to 4, then to 5, and so on, up to one cart per person. What happens to the best possible inertia?",
                 "data": {"options": ["It falls up to the right $k$, and then rises", "It always falls, down to 0", "It stays the same", "It rises"],
                          "answer": "It always falls, down to 0.",
                          "explanation": "With one cart per person, every distance is 0. So you can't choose $k$ by the smallest inertia! That's similar to the training error, which always falls with a more flexible model (B1.3)."}},
                {"id": "u-choose", "type": "callout",
                 "data": {"variant": "definition", "label": "How many groups?",
                          "body": "**[[elbow]] method:** draw the inertia for $k = 1, 2, 3, \\dots$ and look for the bend. Before it, each new group helps a lot, and after it hardly at all. It's simple, but often the bend isn't clear.\n\n**[[silhouette]]:** for each example, compute\n\n- $a$: the mean distance to the other members of its *own* group,\n- $b$: the mean distance to the members of the *nearest other* group,\n\n$$s = \\frac{b - a}{\\max(a, b)}.$$\n\nNear 1: it fits perfectly. Near 0: it's between two groups. Negative: it's probably in the wrong one. With $a = 2$ and $b = 8$, we get $s = 0.75$. Take the $k$ with the largest mean.\n\n**And above all: the purpose.** If Meena has three carts, then $k = 3$. No formula knows that."}},
                {"id": "u-viz-elbow", "type": "visualizer", "title": "Elbow and silhouette",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 1, "max": 8, "label": "number of groups k"},
                     "y": {"min": 0, "max": 1.05, "label": "share / silhouette"},
                     "params": [{"name": "k", "min": 2, "max": 8, "step": 1, "value": 2, "label": "k"}],
                     "functions": [{"expr": polyline(KS, INERTIA), "label": "inertia (share of the value for k = 1)", "color": PURPLE},
                                   {"expr": polyline(KS[1:], SILH), "label": "silhouette (from k = 2)", "color": ORANGE}],
                     "points": [{"x": "k", "y": polyline(KS, INERTIA).replace("x", "k"), "label": "inertia", "color": PURPLE},
                                {"x": "k", "y": polyline(KS[1:], SILH).replace("x", "k"), "label": "silhouette", "color": ORANGE}],
                     "instructions": "This is the customer data of the Apply stage, with four real groups. The inertia falls steeply up to 4, and then flattens out: that's the elbow. The silhouette has its peak at the same place. In real data, the two are rarely so clear, and they don't always agree. (For $k = 1$, there's no silhouette, because there's no other group.)"}}},
                {"id": "u-counter", "type": "counterexample", "title": "k-means always finds groups, even where there are none",
                 "meta": {"misconception": "If k-means divides my customers into four groups, then there are four types of customers.",
                          "correction": "k-means *must* deliver $k$ groups. Give it completely evenly scattered points and $k = 4$, and it will happily cut them into four pieces. So the result is no proof that groups exist. Check it: is the silhouette clearly above what you'd get for random points? Do you get the same groups with half of the data? Can you *describe* each group in one sentence? If not, it's only a convenient way of cutting the cake, and sometimes that's all you need."}},
                {"id": "u-viz-moons", "type": "visualizer", "title": "Where k-means fails",
                 "data": {"lens": "cluster-animator", "visualizerData": {
                     "algorithm": "kmeans", "k": 2, "dataset": "moons", "seed": 3, "init": "kmeans++", "showInertia": True,
                     "instructions": "Your eye sees two crescent moons at once. k-means cuts them straight through the middle! It only knows \"near to the centre\", and so it always looks for round groups of similar size, with straight borders between them. More starts don't help here, because the wrong solution really has the smallest inertia."}}},
                {"id": "u-assume", "type": "callout",
                 "data": {"variant": "definition", "label": "What k-means silently assumes",
                          "body": "It works well if the groups are\n\n- roughly **round** (not long or curved),\n- of similar **extent**,\n- and if **all features have a comparable scale**.\n\nThe last point is the most frequent mistake. If you measure visits per month (0 to 30) and rupees per year (0 to 50,000), only the rupees count. So **standardize** first, just like for kNN (B3.1).\n\nOther methods for other shapes: Gaussian mixtures allow elongated groups of different sizes (B5.2). *DBSCAN* follows dense areas of any shape, needs no $k$, and marks lonely points as noise. *Hierarchical clustering* joins the nearest groups step by step, and shows a whole family tree."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "A person stands at 6. The carts are at 2 and at 9. What does this person add to the inertia?",
                          "format": "numeric", "answer": "9", "tolerance": 0.001,
                          "explanation": "The nearest cart is at 9, at a distance of 3. Squared: 9."}},
                {"id": "u-table", "type": "comparison", "title": "Sounds similar, but it isn't",
                 "data": {"headers": ["", "k-means", "k-nearest neighbours"],
                          "items": [["Needs right answers", "no", "yes"],
                                    ["Aim", "find groups", "predict a class or a number"],
                                    ["What k means", "number of groups", "number of neighbours"],
                                    ["Training", "iterative", "only storing"],
                                    ["Result", "k centres", "all the data"]]}},
                {"id": "u-pitfall-mean", "type": "pitfall",
                 "meta": {"misconception": "One extreme customer doesn't matter among a thousand.",
                          "correction": "It does, because the distances are *squared*. A single customer who spends a hundred times as much can pull a centre far away, or even get a group of his own. Look for outliers first (B5.5), use the logarithm for amounts of money, or take *k-medoids*: there, each centre is a real example, and it's far less sensitive."}},
                {"id": "u-pitfall-cat", "type": "pitfall",
                 "meta": {"misconception": "I number my categories (1 = chai, 2 = coffee, 3 = lassi) and put them into k-means.",
                          "correction": "Then coffee would lie exactly between chai and lassi, and the \"mean\" of chai and lassi would be coffee. That's nonsense. k-means needs features for which a mean and a distance make sense. For categories, there's *k-modes*, or you turn them into meaningful numbers first."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "How good is it, really?",
                 "content": "**A hard problem.** Finding the best solution of all is NP-hard: for large data, no fast method is known that always succeeds. Lloyd's algorithm finds *a* good solution quickly. With k-means++, there's even a guarantee (Arthur and Vassilvitskii, 2007): on average, the inertia is at most $8(\\ln k + 2)$ times the best possible one. In practice, it's usually very close to the best.\n\n**Coordinate descent.** The two steps minimize the same function $J$, alternately over the assignments and the centres. The lasso (B2.4) worked in the same way: hold one thing fixed, and improve the other.\n\n**k-means as compression.** Replace each example by its centre, and you only need to store the number of the group. In matrix language, that's $X \\approx ZC$, with exactly one 1 in each row of $Z$. If you allow any numbers instead, you get PCA (B5.3). The two are close relatives.\n\n**Huge data.** *Mini-batch k-means* moves the centres with small random samples, similar to SGD (A6.3). It's much faster, and only slightly worse.\n\n**Comparing with known groups.** If you do know the true groups, for testing, compare *pairs*: were two examples that belong together also put together? The *adjusted Rand index* does that. The numbers of the groups themselves mean nothing: group 1 can be called group 3 in the next run.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**Customer groups.** \"The regulars with a small budget\", \"the rare big spenders\": shops use such groups for different offers. The method delivers the groups, and a human gives them names.\n\n**Fewer colours.** A photo has up to 16 million colours. Run k-means on the pixels with $k = 16$, and replace each pixel by its centre. The picture still looks good, but it needs only 4 bits per pixel instead of 24.\n\n**Searching among billions of vectors.** Vector databases (B3.1) use k-means to divide the space into cells. For a question, only the nearest few cells are searched. With *product quantization*, k-means also compresses the vectors themselves.\n\n**Fewer labels.** Do you have 10,000 texts, but only time to label 100? Make 100 clusters and label the example closest to each centre. This gives you much more variety than 100 random texts.\n\n**A first look.** With new data, ten clusters and five examples from each are a quick way to find out what's in it, including the garbage.\n\n**A feature for other models.** The distances to the $k$ centres can be used as new features."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "Unsupervised learning looks for structure, without right answers.",
                     "k-means repeats two steps: assign to the nearest centre, move the centre to the mean.",
                     "The inertia never rises, so the algorithm always stops, but perhaps in a local minimum.",
                     "Use several starts and k-means++.",
                     "More groups always lower the inertia. Choose k by elbow, silhouette, and above all by purpose.",
                     "It assumes round groups of similar size, and features with comparable scales.",
                     "It always delivers k groups, even if there are none."],
                     "formulas": ["J = \\sum_i \\lVert\\mathbf{x}_i - \\boldsymbol\\mu_{c(i)}\\rVert^2",
                                  "c(i) = \\arg\\min_j \\lVert\\mathbf{x}_i - \\boldsymbol\\mu_j\\rVert",
                                  "\\boldsymbol\\mu_j = \\text{mean of group } j",
                                  "s = \\frac{b - a}{\\max(a, b)}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Push the carts",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 2, "variable": "nearest", "answer": "[0, 1, 1, 1, 1]"},
                                      {"atStep": 6, "variable": "nearest", "answer": "[0, 0, 1, 1, 1]"}]}},
                {"id": "r-code-line", "type": "runnable-code", "title": "Three starts, step by step",
                 "data": {"code": CODE_LINE, "editable": True, "packages": [], "expectedOutput": OUT_LINE}},
                {"id": "r-code-luck", "type": "runnable-code", "title": "Good luck and bad luck at the start",
                 "data": {"code": CODE_LUCK, "editable": True, "packages": [], "expectedOutput": OUT_LUCK}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["We run k-means for $k = 2, 3, \\dots, 20$ on our customers.",
                                    "For each $k$, we note the inertia of the best of 10 runs.",
                                    "The smallest inertia belongs to $k = 20$, so 20 is the right number of groups.",
                                    "We therefore plan 20 different offers."],
                          "errorLine": 2,
                          "explanation": "The inertia falls with every additional group, so the largest $k$ always wins. Look for the elbow or use the silhouette, and ask how many offers make sense at all."}},
                {"id": "r-matching", "type": "matching", "title": "Match the problem to the remedy",
                 "data": {"left": ["Every run gives another result", "Only one feature seems to matter", "The groups are long or curved", "One extreme customer forms a group", "Ten million examples"],
                          "right": ["More starts, k-means++", "Standardize the features", "Gaussian mixture or DBSCAN", "Handle outliers first", "Mini-batch k-means"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "If every run gives another result even with many starts, there may be no clear groups at all."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "The two steps of k-means", "back": "Assign each example to the nearest centre. Move each centre to the mean of its group."},
                     {"front": "What's the inertia?", "back": "The sum of the squared distances to the own centre."},
                     {"front": "Does k-means always find the best solution?", "back": "No, it can get stuck in a local minimum."},
                     {"front": "What does k-means++ do?", "back": "It spreads out the start centres."},
                     {"front": "Why not choose $k$ by the smallest inertia?", "back": "It always falls with more groups, down to 0."},
                     {"front": "Silhouette near 0", "back": "The example lies between two groups."},
                     {"front": "Which shapes does k-means like?", "back": "Round groups of similar extent."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain to Meena why the carts stop moving at some point, and why it can still be the wrong place.",
                          "minChars": 80,
                          "modelAnswer": "Each time the people choose the nearest cart, and each time a cart moves to the middle, the total way gets shorter or stays the same. It can't get shorter forever, so at some point nothing changes. But this only means that no small step helps any more. If two carts happened to start in the same corner, they may share one group, while a third cart serves two groups far apart. So try it several times from different places, and keep the best result.",
                          "rubric": ["Each step shortens the total way or leaves it the same", "It stops when no single step helps", "It can be a local minimum, so try several starts"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "People stand at 0, 1, 9, 10 and 20. Run k-means with $k = 2$ by hand, once from the start 0 and 20, and once from the start 0 and 1. Compare the results.",
                 "solution": "**Start 0 and 20:** 0, 1 and 9 go to the first cart (9 is closer to 0 than to 20). For 10, there's a tie; say it also goes to the first one. Means: 5 and 20. Now 0, 1, 9, 10 are with 5, and 20 is with 20: done. Inertia: $25 + 16 + 16 + 25 + 0 = 82$. **Start 0 and 1:** 0 alone, and the others at the mean of 1, 9, 10, 20, which is 10. Then 0 and 1 go to the first cart: means $0.5$ and 13. No more changes. Inertia: $0.5 + 16 + 9 + 49 = 74.5$. The start that looked worse gave the better result. That's why you should try several."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "A colleague clusters customers by age (18 to 80), visits per month (0 to 30) and yearly spending (0 to 60,000 rupees). \"The groups are only small, medium and large spenders,\" he complains. What has happened? What do you suggest?",
                 "solution": "The spending has by far the largest numbers, so it dominates the squared distances. A difference of 1,000 rupees counts as a million, and 30 years of age only as 900. He should standardize all three features. Because amounts of money are usually very skewed, taking the logarithm first helps as well. Then he should look at the new groups and check whether he can describe them. If one feature is really more important for his purpose, he can deliberately give it a larger weight afterwards."},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "A person stands at 3, in the group {1, 3}. The other group is {8, 10, 12}. Compute the silhouette. Then imagine that this person had been put into the other group by mistake. What would the value be?",
                 "solution": "In the right group: $a = 2$, and $b = \\frac{5 + 7 + 9}{3} = 7$, so $s = \\frac{7 - 2}{7} \\approx 0.71$. In the wrong group: the own group is now {3, 8, 10, 12}, so $a = 7$, and the other group is {1}, with $b = 2$. $s = \\frac{2 - 7}{7} \\approx -0.71$. The negative sign says clearly: this person belongs to the others."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "What's the squared distance between $(4, 6)$ and the centre $(1, 2)$?",
                     "answer": "25", "tolerance": 0.001, "hint": "$3^2 + 4^2$"},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "A group has the examples 1 and 5. What's its inertia (with the best centre)?",
                     "answer": "8", "tolerance": 0.001, "hint": "The centre is 3."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "An example has the mean distance 3 to its own group and 12 to the nearest other group. What's its silhouette?",
                     "answer": "0.75", "tolerance": 0.001, "hint": "$\\frac{12 - 3}{12}$"},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "How many distances does one assignment step compute for 1,000 customers and 5 centres?",
                     "answer": "5000", "tolerance": 0.5, "hint": "Each customer to each centre."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "You choose $k$ equal to the number of examples (all different). What's the best possible inertia?",
                     "answer": "0", "tolerance": 0.001, "hint": "Each example is its own centre."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `one_round(people, carts)` for positions on a line: assign everyone to the nearest cart, and return the new cart positions (the mean of each group, and the old position if nobody came). With a tie, the first cart wins.",
                     "initialCode": "def one_round(people, carts):\n    # TODO\n    pass\n\nprint(one_round([1, 3, 8, 10, 12], [1, 3]))",
                     "solution": "def one_round(people, carts):\n    groups = [[] for _ in carts]\n    for p in people:\n        j = min(range(len(carts)), key=lambda j: abs(p - carts[j]))\n        groups[j].append(p)\n    return [sum(g) / len(g) if g else c for g, c in zip(groups, carts)]\n\nprint(one_round([1, 3, 8, 10, 12], [1, 3]))",
                     "expected": "[1.0, 8.25]",
                     "tests": "assert one_round([1, 3, 8, 10, 12], [1, 3]) == [1, 8.25]\nassert one_round([1, 3, 8, 10, 12], [1, 8.25]) == [2, 10]\nassert one_round([1, 2], [0, 100, 5]) == [1.5, 100, 5], 'carts without customers stay where they are'\nassert one_round([5], [4, 6]) == [5, 6], 'a tie: the first cart'",
                     "hints": ["`min(range(len(carts)), key=...)` gives the number of the nearest cart."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `silhouette_of(i, values, labels)`: the silhouette of example `i` for numbers on a line, rounded to 3 decimals. If it's alone in its group, return 0.",
                     "initialCode": "def silhouette_of(i, values, labels):\n    # TODO\n    pass\n\nprint(silhouette_of(0, [1, 3, 8, 10, 12], [0, 0, 1, 1, 1]))",
                     "solution": "def silhouette_of(i, values, labels):\n    def mean_distance(group):\n        far = [abs(v - values[i]) for j, (v, l) in enumerate(zip(values, labels)) if l == group and j != i]\n        return sum(far) / len(far)\n    if labels.count(labels[i]) == 1:\n        return 0\n    a = mean_distance(labels[i])\n    b = min(mean_distance(g) for g in set(labels) if g != labels[i])\n    return round((b - a) / max(a, b), 3)\n\nprint(silhouette_of(0, [1, 3, 8, 10, 12], [0, 0, 1, 1, 1]))",
                     "expected": "0.778",
                     "tests": "_v, _l = [1, 3, 8, 10, 12], [0, 0, 1, 1, 1]\nassert silhouette_of(0, _v, _l) == 0.778\nassert silhouette_of(1, _v, [0, 1, 1, 1, 1]) == -0.714, 'in the wrong group'\nassert silhouette_of(0, _v, [0, 1, 1, 1, 1]) == 0, 'alone in its group'\nassert silhouette_of(0, [0, 1, 5, 50], [0, 0, 1, 2]) == 0.8, 'only the nearest other group counts'",
                     "hints": ["Don't count the example itself when you compute $a$."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Two runs of k-means on the same data give different groups. Why?",
                     "options": ["The data has changed", "k-means has random weights like a neural network", "They started from different centres and ended in different local minima", "That's impossible"], "correctAnswer": 2,
                     "explanation": "Take several starts, and keep the smallest inertia."},
                    {"id": "pcon-2", "question": "Which dataset suits k-means best?",
                     "options": ["Three round clouds of similar size", "Two rings, one inside the other", "Two long parallel stripes", "One dense small group within a wide thin one"], "correctAnswer": 0,
                     "explanation": "In all the others, \"nearest centre\" doesn't describe the groups."},
                    {"id": "pcon-3", "question": "How do you know whether a clustering is good?",
                     "options": ["By its accuracy", "By an inertia of 0", "By the number of steps until it stops", "It's compact and stable, and the groups are useful for your purpose"], "correctAnswer": 3,
                     "explanation": "Without right answers, there's no accuracy. In the end, the use decides."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements about k-means are true? Select all.",
             "options": ["It doesn't need any labels", "It always finds the best possible groups", "The inertia never rises from step to step", "It finds groups of any shape", "The features should have comparable scales"],
             "correctAnswer": [0, 2, 4],
             "explanation": "It can get stuck in a local minimum, and it prefers round groups."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "A group has the examples 4, 6 and 11. Where does its centre move?",
             "correctAnswer": "7", "tolerance": 0.001,
             "explanation": "$\\frac{21}{3} = 7$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "The $k$ with the smallest inertia is the right number of groups.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: the inertia falls with every additional group, down to 0."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "A group has the examples 1, 3 and 8. What's its inertia (with the best centre)?",
             "correctAnswer": "26", "tolerance": 0.001,
             "explanation": "Centre 4: $9 + 1 + 16 = 26$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "Why do we start k-means several times?",
             "options": ["Because it runs too fast", "To find more groups", "Because the data changes", "Because each start can end in a different local minimum"], "correctAnswer": 3,
             "explanation": "We keep the run with the smallest inertia."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "An example has $a = 2$ (own group) and $b = 10$ (nearest other group). What's its silhouette?",
             "correctAnswer": "0.8", "tolerance": 0.001,
             "explanation": "$\\frac{10 - 2}{10} = 0.8$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "Sometimes this code gives `nan` as a centre. When does that happen?",
             "code": "for j in range(k):\n    C[j] = X[labels == j].mean(axis=0)",
             "options": ["When `k` is odd", "When no example belongs to group `j`: the mean of nothing isn't defined; keep the old centre or choose a new one", "When `X` is standardized", "When two centres are close together"], "correctAnswer": 1,
             "explanation": "`if (labels == j).any():` protects you. This happens above all with bad starts and a large $k$."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "The mean silhouette is $0.11$ for $k = 3$, and similar for all other $k$. What do you conclude?",
             "options": ["$k = 3$ is excellent", "You need more starts", "There are probably no clear, separate groups in this data", "The data must be sorted"], "correctAnswer": 2,
             "explanation": "Values near 0 mean that most examples lie between the groups. Or the features and the distance don't fit the question."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps of a k-means analysis.",
             "items": ["Compare several values of $k$ with elbow and silhouette", "Standardize the features", "Describe and check each group", "Run k-means with several starts for each $k$"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Scale, run, choose, interpret."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"How does k-means work, how do you choose k, and when does it fail?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Alternate between assigning each point to the nearest centre and moving each centre to the mean of its group, until nothing changes; this lowers the sum of squared distances",
                               "Choose k with the elbow, the silhouette and the purpose; use k-means++ and several starts, because it only finds a local minimum",
                               "It fails for groups that aren't round or differ strongly in size, for unscaled features and with outliers"],
             "explanation": "The two steps, the choice of k, the limits."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Which kinds of customers do we have?** Nobody has ever written down the answer. Build k-means from scratch and find out.\n\n1. `squared_distances`, `assign`, `move` and `inertia`: the two steps, and their cost.\n2. `spread_out_start`, `lloyd` and `kmeans`: a clever start, many rounds, several attempts.\n3. `silhouette` and `choose_k`: how many groups are there?\n\nAt the end, you'll see the groups in real units. Give each one a name and an idea for an offer. That's the part that no algorithm can do for you! Then remove the standardization (`Z = X`) and see what changes.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Assign and move", "description": "The two steps and their cost.", "tests": M1_TESTS},
                {"id": "m2", "title": "Until nothing moves", "description": "Good starts and many attempts.", "tests": M2_TESTS},
                {"id": "m3", "title": "How many groups?", "description": "Silhouette and the choice of k.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
_L = lambda s: (lambda C, l: (sorted(C.ravel().tolist()), _ns["inertia"](_q5, l, C)))(*_ns["lloyd"](_q5, np.array(s, dtype=float).reshape(-1, 1)))
_q5 = np.array([0.0, 1, 9, 10, 20]).reshape(-1, 1)
assert _L([0, 20]) == ([5, 20], 82) and _L([0, 1]) == ([0.5, 13], 74.5)
assert close(sil(2, 7), 0.714) and close(sil(7, 2), -0.714)
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], (_q["id"], run(_q["solution"]))

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
