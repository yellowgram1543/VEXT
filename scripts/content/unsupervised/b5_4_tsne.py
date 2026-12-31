"""
Generates B5.4 "t-SNE and UMAP" (topics as in Géron Ch. 8, written in our own words).

Uses the same 200 digits as B5.3 (Alpaydin and Kaynak, UCI Machine Learning Repository, CC BY 4.0).

Run from the repo root:
    python3 scripts/content/unsupervised/b5_4_tsne.py
Check with scripts/content/verify_chapter.py.
"""
import base64
import contextlib
import io
import json
import math
import os
import re
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "unsupervised", "chapters", "04-t-sne-and-umap.json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6"
DIGITS = re.search(r'DIGITS = """(.*?)"""', open(os.path.join(HERE, "b5_3_pca.py"), encoding="utf-8").read(), re.S).group(1)


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


_ns = {}
_sol = open(os.path.join(HERE, "solutions", "04-t-sne-and-umap.apply.py"), encoding="utf-8").read()
exec(_sol, _ns)

# Numbers used in the lesson (all checked)
close = lambda a, b, tol=5e-4: abs(a - b) < tol
t, g = lambda d: 1 / (1 + d * d), lambda d: math.exp(-d * d / 2)
assert (t(1), t(2), t(3)) == (0.5, 0.2, 0.1) and close(g(2), 0.135) and close(g(3), 0.011) and close(g(4), 0.0003, 5e-5) and close(t(4), 0.059)
assert 2**3 == 8 and 2**4 == 16 and close(0.5 / 0.7, 0.714) and close((0.3 + 0.1) / 20, 0.02) and 1000 * 999 // 2 == 499500
assert close(0.4 * math.log(4), 0.555) and close(0.1 * math.log(0.25), -0.139)

# the two maps for the visualizer: the digits 0, 1, 4, 6, 7
PIX = np.frombuffer(zlib.decompress(base64.b64decode(DIGITS)), dtype=np.uint8).reshape(-1, 64).astype(float)
SHOWN = [0, 1, 4, 6, 7]
_rows = np.concatenate([np.arange(c * 20, c * 20 + 20) for c in range(10)])
_C = PIX - PIX.mean(axis=0)
_U, _s, _V = np.linalg.svd(_C, full_matrices=False)
PCA2 = _C @ _V[:2].T
TS = _ns["tsne"](_ns["joint_similarities"](PIX, 15), np.random.default_rng(0))
KEEP = [round(100 * _ns["kept_neighbours"](PIX, M, 10)) for M in (PCA2, TS)]
print("kept neighbours, PCA and t-SNE:", KEEP)
assert KEEP[1] > KEEP[0] + 20
PCA2, TS = 9 * PCA2 / np.abs(PCA2).max(), 9 * TS / np.abs(TS).max()
COLOURS = {0: PURPLE, 1: ORANGE, 4: BLUE, 6: "#10B981", 7: "#1E1B4B"}
MORPH = [{"x": f"(1 - t)*({PCA2[i, 0]:.2f}) + t*({TS[i, 0]:.2f})", "y": f"(1 - t)*({PCA2[i, 1]:.2f}) + t*({TS[i, 1]:.2f})", "label": str(c), "color": COLOURS[c]}
         for c in SHOWN for i in range(c * 20, c * 20 + 20)]

TRACE_CODE = """distances = [1, 2, 3]
weights = [1 / (1 + d * d) for d in distances]
total = round(sum(weights), 2)
q = [round(w / total, 3) for w in weights]
p = [0.9, 0.08, 0.02]
pull = [round(a - b, 3) for a, b in zip(p, q)]"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {x: (list(c) if isinstance(c, list) else c) for x, c in ns.items() if x != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[2]["vars"]["total"] == 0.8 and TRACE[5]["vars"]["pull"][0] == 0.275
for step, note in zip(TRACE, [
        "Three points on the map, at the distances 1, 2 and 3 from our point.",
        "Closeness on the map: large for near points, but never quite 0.",
        "The sum.",
        "The shares: how close are they on the map?",
        "How close they really are, in the original data.",
        "Positive: too far apart on the map, so pull. Negative: too close, so push."]):
    step["note"] = note

CODE_PERP = """import math

far = [1.0, 1.1, 1.3, 2.0, 2.2, 6.0, 7.0, 9.0]          # distances from one customer to eight others

def shares(width):
    w = [math.exp(-d * d / (2 * width * width)) for d in far]
    return [x / sum(w) for x in w]

def perplexity(p):
    return 2 ** -sum(x * math.log2(x) for x in p if x > 0)

for target in [2, 3, 5, 7]:
    low, high = 0.01, 100.0
    for _ in range(60):                                 # halve the interval until the width fits
        middle = (low + high) / 2
        low, high = (middle, high) if perplexity(shares(middle)) < target else (low, middle)
    print(f'perplexity {target}: width {middle:5.2f}   shares', [round(x, 2) for x in shares(middle)])"""

CODE_MINI = """import math, random
random.seed(3)

# three groups on a line: A and B are neighbours (gap 5), C is far away (gap 40)
real = [random.gauss(m, 0.5) for m in (0, 5, 45) for _ in range(10)]
n = len(real)
P = []
for i in range(n):                                      # closeness in the data (one fixed width, for simplicity)
    w = [math.exp(-(real[i] - r) ** 2 / 2) if j != i else 0 for j, r in enumerate(real)]
    P.append([x / sum(w) for x in w])
P = [[(P[i][j] + P[j][i]) / (2 * n) for j in range(n)] for i in range(n)]

Y = [[random.gauss(0, 0.1), random.gauss(0, 0.1)] for _ in range(n)]
for step in range(400):
    W = [[1 / (1 + (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) if a is not b else 0 for b in Y] for a in Y]
    total = sum(map(sum, W))
    force = [[(P[i][j] - W[i][j] / total) * W[i][j] for j in range(n)] for i in range(n)]
    Y = [[y[k] - 10 * 4 * sum(force[i][j] * (y[k] - Y[j][k]) for j in range(n)) for k in (0, 1)] for i, y in enumerate(Y)]

middle = [[sum(y[k] for y in Y[g:g + 10]) / 10 for k in (0, 1)] for g in (0, 10, 20)]
print('                 A to B   B to C   ratio')
print(f'in the data:     {5:>6}   {40:>6}   {40 / 5:>5.1f}')
ab, bc = math.dist(middle[0], middle[1]), math.dist(middle[1], middle[2])
print(f'on the map:      {ab:>6.1f}   {bc:>6.1f}   {bc / ab:>5.1f}')"""

OUT_PERP, OUT_MINI = run(CODE_PERP), run(CODE_MINI)
print(OUT_PERP, OUT_MINI, sep="\n")
assert float(OUT_MINI.split()[-1]) < 3

APPLY_STARTER = '''import base64, zlib
import numpy as np


def squared_distances(X):
    return ((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)


def similarities(d, beta):
    # TODO: exp(-beta * d) for each squared distance in d, divided by the sum.
    # Subtract the smallest d first, so that not everything is rounded to 0.
    pass


def perplexity(p):
    # TODO: 2 to the power of the entropy in bits. Skip the entries that are 0.
    pass


def find_beta(d, target):
    # Given: find the beta for which the perplexity hits the target (halving the interval)
    low, high, beta = 0.0, np.inf, 1.0
    for _ in range(100):
        if perplexity(similarities(d, beta)) > target:
            low, beta = beta, beta * 2 if high == np.inf else (beta + high) / 2
        else:
            high, beta = beta, (low + beta) / 2
    return beta


def joint_similarities(X, target):
    # TODO: for each example i: similarities to all the OTHERS (squared distances, find_beta), 0 for itself.
    # Then make it symmetric: (P + P.T) / (2 n)
    pass


def map_similarities(Y):
    # TODO: W = 1 / (1 + squared distance on the map), with 0 on the diagonal. Return (W / sum of all, W).
    pass


def gradient(P, Y):
    # TODO: for each point i: 4 * sum over j of (P_ij - Q_ij) * W_ij * (y_i - y_j)
    pass


def tsne(P, rng, steps=500, rate=50.0):
    # Given: gradient descent with momentum. In the first 100 steps, the attraction is exaggerated.
    Y = rng.normal(0, 1e-2, (len(P), 2))
    move = np.zeros_like(Y)
    for step in range(steps):
        early = step < 100
        move = (0.5 if early else 0.8) * move - rate * gradient(P * (4 if early else 1), Y)
        Y = Y + move
        Y = Y - Y.mean(axis=0)
    return Y


def kept_neighbours(X, Y, k):
    # TODO: for each example: which share of its k nearest neighbours in X is also among its k nearest in Y?
    # Return the mean. Nobody is their own neighbour.
    pass


# 200 images of handwritten digits with 8 x 8 pixels: 20 of each digit
# (E. Alpaydin, C. Kaynak: Optical Recognition of Handwritten Digits, UCI, CC BY 4.0)
DATA = """''' + DIGITS + '''"""
X = np.frombuffer(zlib.decompress(base64.b64decode(DATA)), dtype=np.uint8).reshape(-1, 64).astype(float)
y = np.repeat(np.arange(10), 20)


def draw(Y, wide=64, high=20):
    Z = (Y - Y.min(axis=0)) / (Y.max(axis=0) - Y.min(axis=0))
    page = [[" "] * wide for _ in range(high)]
    for (a, b), c in zip(Z, y):
        page[int(b * (high - 1))][int(a * (wide - 1))] = str(c)
    print("\\n".join("".join(line) for line in page))


C = X - X.mean(axis=0)
pca = C @ np.linalg.svd(C, full_matrices=False)[2][:2].T
if similarities(np.array([1.0]), 1.0) is not None and joint_similarities(X[:5], 2) is not None and gradient(np.eye(2), np.eye(2)) is not None:
    print("PCA:")
    draw(pca)
    maps = {"PCA": pca}
    for target in (5, 15, 50):
        maps[f"t-SNE, perplexity {target}"] = tsne(joint_similarities(X, target), np.random.default_rng(0))
    print("t-SNE, perplexity 15:")
    draw(maps["t-SNE, perplexity 15"])
    for name, Y in maps.items():
        print(f"{name:<22} keeps {kept_neighbours(X, Y, 10):.0%} of the 10 nearest neighbours")
'''
M1_TESTS = """import numpy as np
_p = similarities(np.array([1.0, 2.0, 5.0]), 0.5)
assert _p is not None, 'similarities returns nothing yet'
_e = np.exp([-0.5, -1.0, -2.5])
assert np.allclose(_p, _e / _e.sum()), 'exp(-beta * squared distance), and then the sum must be 1'
assert np.allclose(similarities(np.array([1e5, 1e5 + 1]), 1.0), [1 / (1 + np.exp(-1)), 1 / (1 + np.exp(1))]), 'subtract the smallest distance first'
assert perplexity(np.array([0.25] * 4)) is not None, 'perplexity returns nothing yet'
assert abs(perplexity(np.array([0.25] * 4 + [0.0])) - 4) < 1e-9 and abs(perplexity(np.array([0.5, 0.25, 0.25])) - 2 ** 1.5) < 1e-9, '2 to the power of the entropy in BITS. Entries with 0 do not count'
_X = np.random.default_rng(0).normal(size=(30, 4))
_P = joint_similarities(_X, 6)
assert _P is not None, 'joint_similarities returns nothing yet'
assert np.allclose(_P, _P.T) and abs(_P.sum() - 1) < 1e-9 and np.allclose(np.diag(_P), 0), 'symmetric, sum 1, and 0 on the diagonal'
_D = squared_distances(_X)
_a, _b = (similarities(np.delete(_D[i], i), find_beta(np.delete(_D[i], i), 6)) for i in (0, 1))
assert abs(_P[0, 1] - (_a[0] + _b[0]) / 60) < 1e-9, 'each example needs its own beta'"""
M2_TESTS = """import numpy as np
_Y = np.array([[0.0, 0], [1, 0], [0, 2]])
_q = map_similarities(_Y)
assert _q is not None, 'map_similarities returns nothing yet'
assert np.allclose(_q[1], [[0, 1 / 2, 1 / 5], [1 / 2, 0, 1 / 6], [1 / 5, 1 / 6, 0]]) and abs(_q[0].sum() - 1) < 1e-12 and np.allclose(_q[0], _q[1] / _q[1].sum()), 'Q is W divided by the sum of ALL entries'
_r = np.random.default_rng(1)
_Y, _P = _r.normal(size=(6, 2)), _r.random((6, 6))
_P = _P + _P.T
np.fill_diagonal(_P, 0)
_P /= _P.sum()
def _kl(Y):
    Q = map_similarities(Y)[0] + np.eye(6)
    return (_P * np.log((_P + np.eye(6)) / Q)).sum()
_G = np.zeros((6, 2))
for _i in range(6):
    for _j in range(2):
        _h = np.zeros((6, 2))
        _h[_i, _j] = 1e-5
        _G[_i, _j] = (_kl(_Y + _h) - _kl(_Y - _h)) / 2e-5
assert gradient(_P, _Y) is not None, 'gradient returns nothing yet'
assert np.allclose(gradient(_P, _Y), _G, atol=1e-6), 'compare with the formula: the sign, the factor 4 and the factor W'"""
M3_TESTS = """import numpy as np
_X = np.arange(6.0).reshape(-1, 1) ** 1.1
assert kept_neighbours(_X, _X * 3, 2) is not None, 'kept_neighbours returns nothing yet'
assert kept_neighbours(_X, _X * 3, 2) == 1
_A, _B = np.array([[0.0], [1], [3], [7]]), np.array([[0.0], [7], [3], [1]])
assert abs(kept_neighbours(_A, _B, 1) - 0) < 1e-12 and abs(kept_neighbours(_A, _B, 2) - 0.5) < 1e-12, 'the share of common neighbours, without the example itself'
_r = np.random.default_rng(0)
_Q = np.vstack([_r.normal(m, 0.3, (15, 5)) for m in (0, 3, 6)])
_Y = tsne(joint_similarities(_Q, 8), _r, 300)
_D = squared_distances(_Y)
np.fill_diagonal(_D, np.inf)
assert (_D.argmin(axis=1) // 15 == np.arange(45) // 15).all(), 'the three groups must be separate on the map'"""
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, dict(_ns))
_demo = run(_sol + "\nimport base64, zlib\n" + APPLY_STARTER[APPLY_STARTER.index('DATA = """'):])
print(_demo)

chapter = {
    "id": "un-manifold",
    "slug": "04-t-sne-and-umap",
    "title": "t-SNE and UMAP",
    "glossary": [
        {"term": "t-SNE", "definition": "A method that draws a map of complicated data. It tries to keep neighbours together."},
        {"term": "UMAP", "definition": "A faster relative of t-SNE that starts from a network of nearest neighbours."},
        {"term": "embedding", "definition": "A position for each example in a space with few dimensions, for example on a map."},
        {"term": "manifold", "definition": "A curved surface in a space with many dimensions, such as a rolled-up sheet of paper."},
        {"term": "perplexity", "definition": "The knob of t-SNE: about how many neighbours each example should pay attention to."},
        {"term": "crowding problem", "definition": "On a flat map, there isn't enough room for all the points that are moderately far away in many dimensions."},
    ],
    "stages": {
        "understand": {"blocks": [
            {"id": "u-story", "type": "story", "title": "The Seating Plan",
             "content": "Meena's niece is getting married, and 200 guests are coming. Someone has to make the seating plan.\n\n\"Each guest has a hundred characteristics,\" sighs the niece. \"Family, village, job, age, taste in music... How am I supposed to press that into a flat hall?\"\n\n\"Forget the characteristics,\" says Meena. \"Ask only one thing about each guest: *who are their closest people?* Those have to sit nearby. Everything else doesn't matter.\"\n\nThey put little cards on the table and begin to push them around. Friends pull each other closer. Strangers who've ended up side by side push each other away. After an hour, there are clear groups.\n\n\"And why is the cricket club sitting so far from the neighbours from the village?\" asks an aunt. \"Do they dislike each other?\"\n\n\"No,\" laughs the niece. \"It just turned out like that. The plan only tells you who sits *together*.\"\n\nRemember this sentence. It's the most important rule for reading a **t-SNE** or **UMAP** map."},
            {"id": "u-why", "type": "callout", "data": {"variant": "key-idea", "label": "When a shadow isn't enough",
             "body": "PCA (B5.3) throws a straight shadow. But many datasets are *curved*: think of a sheet of paper rolled up like a scroll. Such a curved surface is called a **[[manifold]]**. In every shadow, layers that are far apart on the paper fall on top of each other.\n\nThe new idea: give up on keeping all the distances. Keep only the **neighbourhoods**. Each example gets a position on a flat map, its **[[embedding]]**, so that neighbours stay neighbours.\n\nThe two best-known methods are **[[t-SNE]]** (2008) and **[[UMAP]]** (2018)."}},
            {"id": "u-viz-morph", "type": "visualizer", "title": "From the PCA shadow to the t-SNE map",
             "data": {"lens": "function-plot", "visualizerData": {
                 "x": {"min": -10, "max": 10, "label": "map, horizontal"}, "y": {"min": -10, "max": 10, "label": "map, vertical"},
                 "params": [{"name": "t", "min": 0, "max": 1, "step": 0.05, "value": 0, "label": "0 = PCA, 1 = t-SNE"}],
                 "functions": [{"expr": "0*x - 99", "label": "each point is one handwritten digit: 0, 1, 4, 6 or 7 (one colour each)", "color": PURPLE}],
                 "points": MORPH,
                 "instructions": f"These are 100 of the 200 images from the last chapter, with 64 pixels each: 0 is purple, 1 orange, 4 blue, 6 green, and 7 dark. With the slider at 0, you see the PCA shadow. Move the slider to 1: the t-SNE map pulls the same digits into separate islands. Neither method was told which digit is which! PCA keeps {KEEP[0]}% of the ten nearest neighbours, and t-SNE {KEEP[1]}%."}}},
            {"id": "u-sim", "type": "callout", "data": {"variant": "definition", "label": "Step 1: how close are they really?",
             "body": "For each example $i$, t-SNE turns distances into probabilities: \"if $i$ had to choose a neighbour, how probable would $j$ be?\"\n\n$$p_{j \\mid i} \\propto \\exp\\left(-\\frac{\\lVert\\mathbf{x}_i - \\mathbf{x}_j\\rVert^2}{2\\sigma_i^2}\\right).$$\n\nThat's a bell around $i$. The shares add up to 1. The width $\\sigma_i$ is different for each example: narrow in a crowd, and wide in an empty area. So everybody has about the same number of neighbours.\n\nThen both directions are averaged: $p_{ij} = \\frac{p_{j \\mid i} + p_{i \\mid j}}{2N}$."}},
            {"id": "u-perp", "type": "callout", "data": {"variant": "definition", "label": "Perplexity: how many friends?",
             "body": "How wide should the bell be? You choose the **[[perplexity]]**, roughly the number of neighbours that count. It's defined through the entropy (A5) in bits:\n\n$$\\text{perplexity} = 2^{H}.$$\n\nIf eight neighbours are equally probable, the entropy is 3 bits, and the perplexity $2^3 = 8$. For each example, the computer looks for the width that gives your number.\n\nUsual values are between 5 and 50. Small: many tiny islands. Large: more of the overall picture."}},
            {"id": "u-viz-width", "type": "visualizer", "title": "Who counts as a neighbour?",
             "data": {"lens": "function-plot", "visualizerData": {
                 "x": {"min": 0, "max": 10, "label": "distance to our example"}, "y": {"min": 0, "max": 1.05, "label": "how much it counts"},
                 "params": [{"name": "s", "min": 0.3, "max": 6, "step": 0.1, "value": 1, "label": "width of the bell"}],
                 "functions": [{"expr": "exp(0-x^2/(2*s^2))", "label": "bell", "color": PURPLE}],
                 "points": [{"x": v, "y": f"exp(0-{v}^2/(2*s^2))", "label": "neighbour", "color": ORANGE} for v in ("1", "1.4", "2", "2.3", "6", "7", "9")],
                 "instructions": "Four others are close, and three far away. With the width 1, mainly the closest ones count. At about 2, all four near ones do: the perplexity is about 4. Raise the width further, and the distant ones begin to join in too."}}},
            {"id": "u-map", "type": "callout", "data": {"variant": "theorem", "label": "Step 2: a different ruler on the map",
             "body": "On the map, closeness is measured with another curve, the **t-distribution** (that's the \"t\" in the name):\n\n$$q_{ij} \\propto \\frac{1}{1 + \\lVert\\mathbf{y}_i - \\mathbf{y}_j\\rVert^2}.$$\n\nAt the distance 1, 2 and 3, this gives $0.5$, $0.2$ and $0.1$. A bell would already be at $0.011$ at the distance 3.\n\nWhy this heavy tail? In many dimensions, a point can have a huge number of moderately distant neighbours. On a flat map, there's no room for them: the **[[crowding problem]]**. With the slower curve, moderately distant points may move *much further* apart on the map. That makes room, and the groups separate clearly.",
             "proof": "Suppose two examples have the similarity $0.011$. With the bell, the matching distance is 3. With the t-curve, $\\frac{1}{1 + d^2} = 0.011$ gives $d \\approx 9.5$: more than three times as far."}},
            {"id": "u-viz-tail", "type": "visualizer", "title": "The heavy tail makes room",
             "data": {"lens": "function-plot", "visualizerData": {
                 "x": {"min": 0, "max": 10, "label": "distance"}, "y": {"min": 0, "max": 1.05, "label": "closeness"},
                 "params": [{"name": "d", "min": 0.2, "max": 3.2, "step": 0.1, "value": 2, "label": "distance in the data"}],
                 "functions": [{"expr": "exp(0-x^2/2)", "label": "bell (in the data)", "color": GREY, "dashed": True}, {"expr": "1/(1 + x^2)", "label": "t-curve (on the map)", "color": PURPLE}],
                 "points": [{"x": "d", "y": "exp(0-d^2/2)", "label": "in the data", "color": GREY}, {"x": "sqrt(exp(d^2/2) - 1)", "y": "exp(0-d^2/2)", "label": "on the map", "color": ORANGE}],
                 "instructions": "Both points have the same height, so the same closeness. Up to about $1.5$, the distances hardly differ. After that, the point on the map runs away: a distance of 3 in the data becomes more than 9 on the map. So near stays near, and \"a bit far\" becomes \"very far\"."}}},
            {"id": "u-opt", "type": "callout", "data": {"variant": "key-idea", "label": "Step 3: pull and push",
             "body": "Start with random positions. Then use gradient descent to make the map similarities $q$ as similar as possible to the real ones $p$. The loss is the KL divergence (A5):\n\n$$\\sum_{i,j} p_{ij} \\ln\\frac{p_{ij}}{q_{ij}}.$$\n\nThe gradient has a lovely meaning. Between each pair, there's a small spring with the force $(p_{ij} - q_{ij})$:\n\n- $p > q$: too far apart on the map. **Pull!**\n- $p < q$: too close. **Push!**\n\nThe loss isn't symmetric. If real neighbours are torn apart ($p$ large, $q$ small), that's expensive. If strangers end up side by side, it costs little. That's why t-SNE takes care of the *near* things above all."}},
            {"id": "u-we", "type": "worked-example", "title": "Which mistake is worse?",
             "data": [
                 {"label": "Real friends, far apart on the map", "content": "$p = 0.4$ and $q = 0.1$. Contribution: $0.4 \\cdot \\ln\\frac{0.4}{0.1} \\approx 0.55$."},
                 {"label": "Strangers, close together on the map", "content": "$p = 0.1$ and $q = 0.4$. Contribution: $0.1 \\cdot \\ln\\frac{0.1}{0.4} \\approx -0.14$."},
                 {"label": "Compare", "content": "The first mistake raises the loss a lot. The second one even lowers its own term. It only costs something indirectly, because this $q$ is missing elsewhere: all the $q$ add up to 1."}],
             "meta": {"insight": "t-SNE protects neighbourhoods. It hardly promises anything about large distances."}},
            {"id": "u-fill", "type": "fill-step", "title": "Your turn: closeness on the map",
             "data": {"steps": [
                 {"blank": True, "prompt": "Two points on the map have the distance 1. $\\frac{1}{1 + d^2} = \\;?$", "format": "numeric", "answer": "0.5", "tolerance": 0.001},
                 {"blank": True, "prompt": "Another point has the distance 2: $\\;?$", "format": "numeric", "answer": "0.2", "tolerance": 0.001},
                 {"content": "These are the only two. Divide by the sum."},
                 {"blank": True, "prompt": "The share of the nearer point is $\\;?$ (3 decimals)", "format": "numeric", "answer": "0.714", "tolerance": 0.001}],
                 "explanation": "$\\frac{0.5}{0.5 + 0.2} \\approx 0.714$."}},
            {"id": "u-prediction", "type": "prediction-prompt",
             "content": "On a t-SNE map, island A is close to island B, and C is far away on the other side. What can you conclude?",
             "data": {"options": ["A and B are more similar than A and C", "C is an outlier", "Hardly anything about the islands, only that each one holds similar examples", "A and B are the same group"],
                      "answer": "Hardly anything about the islands, only that each one holds similar examples.",
                      "explanation": "The large distances on the map aren't reliable. With another random start, C can end up right next to A. In the code of the next stage, a gap that's 8 times as large looks nearly the same on the map."}},
            {"id": "u-rules", "type": "callout", "data": {"variant": "definition", "label": "How to read such a map",
             "body": "**You may read:** who's together with whom in a small area.\n\n**You may not read:**\n\n- the *distance* between islands,\n- the *size* of an island (t-SNE makes dense groups wider and thin ones narrower),\n- the *axes*: they have no meaning, and the map can be turned or mirrored,\n- islands as *proof* of groups: with a small perplexity, even pure chance shows little clumps.\n\n**So always:** try several perplexities and several random starts. Believe only what stays. And check it in the original data."}},
            {"id": "u-umap", "type": "callout", "data": {"variant": "definition", "label": "UMAP: a network of friends",
             "body": "**[[UMAP]]** follows a similar idea:\n\n1. Connect each example with its nearest neighbours, for example 15. The result is a network with strong and weak connections.\n2. Lay out this network on the map: connected points attract each other, and some randomly chosen others push each other away.\n\nIt's much faster than classic t-SNE on large data, and can place *new* examples on a finished map. The two main knobs:\n\n- `n_neighbors` (default 15): similar to the perplexity. Larger: more of the overall picture.\n- `min_dist` (default $0.1$): how tightly points may be packed.\n\nIt's often said that UMAP keeps the overall arrangement better. A large part of that comes from its better *starting positions*. If you start t-SNE with the PCA coordinates, it does similarly well. The reading rules above apply to both!"}},
            {"id": "u-counter", "type": "counterexample", "title": "Beautiful islands out of nothing",
             "meta": {"misconception": "The map shows seven clear islands, so there are seven groups in my data.",
                      "correction": "Perhaps. But feed t-SNE with purely random points and a perplexity of 3, and you'll see clumps and threads there too. The method *looks for* neighbourhoods, and in every dataset, somebody is the nearest. Also, one real group can be torn into several islands, depending on the start. So use the map to get ideas, and then test them: do the clusters exist in the original data (B5.1)? Do they differ in features that you can name?"}},
            {"id": "u-qc", "type": "quick-check",
             "data": {"question": "The neighbour probabilities of an example have an entropy of 3 bits. What's the perplexity?",
                      "format": "numeric", "answer": "8", "tolerance": 0.001, "explanation": "$2^3 = 8$: as if 8 neighbours were equally probable."}},
            {"id": "u-table", "type": "comparison", "title": "Three ways to draw a map",
             "data": {"headers": ["", "PCA", "t-SNE", "UMAP"],
                      "items": [["Keeps", "large distances", "neighbourhoods", "neighbourhoods"],
                                ["Curved structures", "no", "yes", "yes"],
                                ["Same result every time", "yes", "no", "no"],
                                ["Axes have a meaning", "yes", "no", "no"],
                                ["Place new examples", "yes", "not directly", "yes"],
                                ["Speed with much data", "very fast", "slow", "fast"]]}},
            {"id": "u-pitfall-cluster", "type": "pitfall",
             "meta": {"misconception": "I run k-means on the t-SNE coordinates, because the groups are so nicely separated there.",
                      "correction": "Then you cluster the distortions of the map too: torn groups, wrong distances, artificial gaps. Cluster in the original space or after PCA, and use the map only to *show* the result, with one colour per cluster. If you do it with UMAP, as some people do, use more than two dimensions and check the clusters carefully."}},
            {"id": "u-pitfall-features", "type": "pitfall",
             "meta": {"misconception": "The two t-SNE coordinates are excellent new features for my classifier.",
                      "correction": "t-SNE has no function for new examples: it only gives positions to the points it was started with. You'd have to compute the whole map again, and everything would shift. For features, take PCA, a trained network, or, with care, UMAP."}},
            {"id": "u-deeper", "type": "go-deeper", "title": "Speed, starting positions, and a common root",
             "content": "**Exaggeration.** At the beginning, t-SNE multiplies all $p_{ij}$ by a factor (often 12). The groups then contract strongly and can still pass through each other. Afterwards, the factor is removed, and the details form.\n\n**From $N^2$ to $N\\log N$.** The simple version compares all the pairs. With 100,000 examples, that's five billion. *Barnes-Hut t-SNE* treats distant groups of points as a single one, like astronomers do with distant galaxies. scikit-learn uses this. Even faster versions work with a grid.\n\n**The start matters.** Use the first two PCA coordinates (made very small) as the starting positions instead of random ones. Then the large arrangement is more meaningful and the result repeatable. In scikit-learn, this is the default (`init='pca'`).\n\n**A common root.** Research has shown that t-SNE and UMAP differ mainly in how strongly they push points apart. With more attraction, you get connected, stretched shapes (good for developments over time), and with more repulsion, separate islands.\n\nt-SNE is by Laurens van der Maaten and Geoffrey Hinton, and UMAP by Leland McInnes, John Healy and James Melville.",
             "data": {"level": "advanced"}},
            {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
             "content": "**Cells of the body.** Biologists measure the activity of thousands of genes in single cells. A t-SNE or UMAP map of a hundred thousand cells shows islands of cell types. Today, such a map is in nearly every publication in this field, together with a lively debate on how far it may be interpreted.\n\n**What has the network learned?** Take the vectors from an inner layer for a few thousand images and draw a map. If the classes lie apart, the network has understood them. If a \"dog\" lies in the middle of the cats, look at the picture: often it's a wrong label.\n\n**Exploring collections of texts.** Turn each text into a vector with a language model, and draw the map. You can walk through 50,000 customer comments like through a city, with districts for each topic.\n\n**Finding errors.** Tiny islands far away from everything are often duplicates, broken files or test data that someone forgot.\n\n**The usual recipe:** first PCA to about 50 dimensions, then t-SNE or UMAP, then colours for what you already know."},
            {"id": "u-summary", "type": "summary", "data": {"points": [
                "t-SNE and UMAP draw maps that keep neighbours together.",
                "Distances in the data become probabilities. The perplexity sets how many neighbours count.",
                "On the map, a curve with a heavy tail makes room for separate groups.",
                "Points attract or repel each other until the map fits.",
                "Read only the neighbourhoods, not the distances between islands, their sizes or the axes.",
                "Try several settings and starts, and believe only what stays.",
                "A map is for looking and for ideas. For features and clusters, use other methods."],
                "formulas": ["p_{j \\mid i} \\propto e^{-\\lVert\\mathbf{x}_i - \\mathbf{x}_j\\rVert^2 / 2\\sigma_i^2}",
                             "q_{ij} \\propto \\frac{1}{1 + \\lVert\\mathbf{y}_i - \\mathbf{y}_j\\rVert^2}",
                             "\\sum p_{ij}\\ln\\frac{p_{ij}}{q_{ij}}", "\\text{perplexity} = 2^H"]}},
        ]},
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Pull or push?",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 2, "variable": "total", "answer": "0.8"}, {"atStep": 3, "variable": "q", "answer": "[0.625, 0.25, 0.125]"}]}},
                {"id": "r-code-perp", "type": "runnable-code", "title": "One bell for each number of friends",
                 "data": {"code": CODE_PERP, "editable": True, "packages": [], "expectedOutput": OUT_PERP}},
                {"id": "r-code-mini", "type": "runnable-code", "title": "Eight times as far, and you can't see it",
                 "data": {"code": CODE_MINI, "editable": True, "packages": [], "expectedOutput": OUT_MINI}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["We draw a t-SNE map of our customers with the perplexity 30.",
                                    "There are three islands, and each holds customers with similar habits.",
                                    "Island A is twice as large as island B, so the customers in A differ twice as much from each other.",
                                    "We therefore plan more different offers for group A."],
                          "errorLine": 2,
                          "explanation": "The size of an island says nothing about the variety within it: t-SNE adapts the width of the bell to each region. Measure the spread in the original data."}},
                {"id": "r-matching", "type": "matching", "title": "Match the observation to the explanation",
                 "data": {"left": ["Many tiny islands", "One round cloud without structure", "Every run looks different", "The axes have no unit", "Points still in one narrow ball"],
                          "right": ["Perplexity too small", "Perplexity too large, or there's no structure", "Different random starts", "Only neighbourhoods are optimized", "Stopped too early"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Most strange maps come from the settings, and not from the data."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "What do t-SNE and UMAP preserve?", "back": "Neighbourhoods, not large distances."},
                     {"front": "Perplexity", "back": "About how many neighbours count. $2^H$"},
                     {"front": "Why the t-curve on the map?", "back": "Its heavy tail makes room for moderately distant points."},
                     {"front": "$p > q$ for a pair", "back": "Too far apart on the map: they're pulled together."},
                     {"front": "What does the distance between two islands mean?", "back": "Hardly anything."},
                     {"front": "Main knob of UMAP", "back": "`n_neighbors`"},
                     {"front": "Can t-SNE place new examples?", "back": "Not directly. The map would have to be computed again."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain to the aunt what she may read from the seating plan, and what not.", "minChars": 80,
                          "modelAnswer": "The plan was made with only one aim: people who are close to each other should sit together. So you can believe that the people at one table have something to do with each other. But where a table stands in the hall, and which table is next to it, is mostly chance. With another start, we would have ended up with a different arrangement of the same tables.",
                          "rubric": ["Neighbours on the map really are similar", "Distances between the groups mean little", "Another start gives another arrangement"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "In the data, two examples have the closeness $0.04$. How far apart must they be on the map if their closeness there, $\\frac{1}{1 + d^2}$, should be the same? And at which distance would the bell $e^{-d^2/2}$ have this value?",
                 "solution": "Map: $1 + d^2 = 25$, so $d = \\sqrt{24} \\approx 4.9$. Bell: $d^2 = -2\\ln 0.04 \\approx 6.44$, so $d \\approx 2.54$. On the map, they're nearly twice as far apart. That's the heavy tail at work. (To keep it simple, we've ignored the division by the sums.)"},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "A colleague shows a UMAP picture with nine islands in a presentation: \"We've discovered nine types of customers.\" Which three questions do you ask?",
                 "solution": "For example: (1) Do the same islands appear with other settings (`n_neighbors` 5, 15, 50) and other random starts? (2) Do the nine groups also exist in the original data, for example with a good silhouette in a clustering that doesn't use the map? (3) How do they differ, in features that we can name, and is that useful for anything? A good fourth one: what does the same picture look like for shuffled data? If islands appear there too, be careful."},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "Compute the perplexity for the neighbour probabilities $(0.5, 0.25, 0.25)$ and for $(0.98, 0.01, 0.01)$. How do you interpret them?",
                 "solution": "First: $H = 0.5 \\cdot 1 + 2 \\cdot 0.25 \\cdot 2 = 1.5$ bits, so $2^{1.5} \\approx 2.83$: nearly three equal neighbours. Second: $H = 0.98 \\cdot 0.029 + 2 \\cdot 0.01 \\cdot 6.644 \\approx 0.161$ bits, so $2^{0.161} \\approx 1.12$: practically only one neighbour. The perplexity is an \"effective number\" and needn't be whole."},
            ],
        },
        "practice": {"tabs": {
            "math": {"questions": [
                {"id": "pm-1", "type": "math-numerical", "question": "Two points on the map have the distance 1. What's $\\frac{1}{1 + d^2}$?", "answer": "0.5", "tolerance": 0.001, "hint": "$\\frac12$"},
                {"id": "pm-2", "type": "math-numerical", "question": "Five neighbours are equally probable, and all the others have the probability 0. What's the perplexity?", "answer": "5", "tolerance": 0.001, "hint": "$2^{\\log_2 5}$"},
                {"id": "pm-3", "type": "math-numerical", "question": "Of the 10 nearest neighbours of an example, 7 are also among its 10 nearest on the map. Which share was kept?", "answer": "0.7", "tolerance": 0.001, "hint": "$\\frac{7}{10}$"},
                {"id": "pm-4", "type": "math-numerical", "question": "$N = 10$, $p_{j \\mid i} = 0.3$ and $p_{i \\mid j} = 0.1$. What's $p_{ij}$?", "answer": "0.02", "tolerance": 0.0001, "hint": "$\\frac{0.3 + 0.1}{2 \\cdot 10}$"},
                {"id": "pm-5", "type": "math-numerical", "question": "How many different pairs are there among 1,000 examples?", "answer": "499500", "tolerance": 0.5, "hint": "$\\frac{1000 \\cdot 999}{2}$"},
            ]},
            "coding": {"questions": [
                {"id": "pc-1", "type": "code-completion", "instruction": "Write `perplexity(p)`: $2^H$ with the entropy in bits. Skip probabilities of 0. Round to 3 decimals.",
                 "initialCode": "import math\n\ndef perplexity(p):\n    # TODO\n    pass\n\nprint(perplexity([0.5, 0.25, 0.25]))",
                 "solution": "import math\n\ndef perplexity(p):\n    return round(2 ** -sum(x * math.log2(x) for x in p if x > 0), 3)\n\nprint(perplexity([0.5, 0.25, 0.25]))",
                 "expected": "2.828",
                 "tests": "assert perplexity([0.5, 0.25, 0.25]) == 2.828\nassert perplexity([0.125] * 8) == 8\nassert perplexity([1, 0, 0]) == 1, 'only one neighbour'",
                 "hints": ["`math.log2` gives bits."]},
                {"id": "pc-2", "type": "code-completion", "instruction": "Write `kept(real, on_map)`: both are lists with the names of the nearest neighbours of one person. Return the share of the real ones that are also on the map's list.",
                 "initialCode": "def kept(real, on_map):\n    # TODO\n    pass\n\nprint(kept(['Asha', 'Ravi', 'Dev', 'Sita'], ['Ravi', 'Kiran', 'Asha', 'Dev']))",
                 "solution": "def kept(real, on_map):\n    return len(set(real) & set(on_map)) / len(real)\n\nprint(kept(['Asha', 'Ravi', 'Dev', 'Sita'], ['Ravi', 'Kiran', 'Asha', 'Dev']))",
                 "expected": "0.75",
                 "tests": "assert kept(['Asha', 'Ravi', 'Dev', 'Sita'], ['Ravi', 'Kiran', 'Asha', 'Dev']) == 0.75, 'the order does not matter'\nassert kept(['a', 'b'], ['c', 'd']) == 0\nassert kept(['a', 'b', 'c', 'd'], ['a']) == 0.25",
                 "hints": ["Sets have an intersection: `&`."]},
            ]},
            "concept": {"questions": [
                {"id": "pcon-1", "question": "You want to see whether the test data comes from the same distribution as the training data. You draw one UMAP map of both. What would be a warning sign?",
                 "options": ["The islands are of different sizes", "The axes have no unit", "The test data lies on islands of its own", "The map is turned"], "correctAnswer": 2,
                 "explanation": "Then the test examples are more similar to each other than to the training examples."},
                {"id": "pcon-2", "question": "Which method would you use to compress 500 features to 30 for a classifier?",
                 "options": ["PCA", "t-SNE", "A drawing by hand", "k-means with $k = 2$"], "correctAnswer": 0,
                 "explanation": "It gives a fixed calculation rule for new examples."},
                {"id": "pcon-3", "question": "Why does t-SNE use a different width of the bell for each example?",
                 "options": ["To save time", "So that the map is round", "Because the data is random", "So that examples in crowded and in empty areas have about the same number of neighbours"], "correctAnswer": 3,
                 "explanation": "That's also why the size of an island on the map says nothing about the real density."},
            ]},
        }},
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory", "question": "Which statements about t-SNE maps are true? Select all.",
             "options": ["Close neighbours on the map are usually really similar", "The distance between two islands is reliable", "Another random start can give another arrangement", "A large island means a varied group", "The axes have no meaning of their own"],
             "correctAnswer": [0, 2, 4], "explanation": "Distances between islands and their sizes shouldn't be interpreted."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical", "question": "Two points on the map have the distance 2. What's their closeness $\\frac{1}{1 + d^2}$?", "correctAnswer": "0.2", "tolerance": 0.001, "explanation": "$\\frac15 = 0.2$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory", "question": "If a UMAP map shows clear islands, it's proven that the data consists of separate groups.", "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: such methods can show islands even in random data. Check it in the original space."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical", "question": "The neighbour probabilities have an entropy of 4 bits. What's the perplexity?", "correctAnswer": "16", "tolerance": 0.001, "explanation": "$2^4 = 16$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition", "question": "What does the heavy tail of the t-curve do?",
             "options": ["It makes the computation exact", "It keeps all the distances", "It removes outliers", "It lets moderately distant points move far apart on the map, so that there's enough room"], "correctAnswer": 3, "explanation": "That solves the crowding problem."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical", "question": "Two points on the map have the distance 3. What's their closeness $\\frac{1}{1 + d^2}$?", "correctAnswer": "0.1", "tolerance": 0.001, "explanation": "$\\frac{1}{10} = 0.1$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding", "question": "What's wrong with this plan for new customers?",
             "code": "train_2d = TSNE().fit_transform(X_train)\ntest_2d = TSNE().fit_transform(X_test)\nmodel.fit(train_2d, y_train)\nmodel.predict(test_2d)",
             "options": ["`TSNE` needs the labels", "The two maps have nothing to do with each other: positions from one mean nothing on the other", "`fit_transform` only works once", "The model must be a tree"], "correctAnswer": 1,
             "explanation": "Each run invents its own arrangement. For features, use PCA fitted on the training data."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical", "question": "With the perplexity 5, you see 30 small clumps. With 30, there are three large islands, and with 50, the same three. What do you believe?",
             "options": ["30 groups", "The mean: about 16 groups", "Three groups are a good hypothesis, to be checked in the original data", "Nothing can be learned from this"], "correctAnswer": 2, "explanation": "What stays across several settings deserves trust, but also a check."},
            {"id": "q9", "type": "ordering", "dimension": "Practical", "question": "Order the steps of t-SNE.",
             "items": ["Place the points at random on the map", "Turn the distances in the data into probabilities", "Pull and push until the map fits", "Average the probabilities of both directions"],
             "correctAnswer": [1, 3, 0, 2], "explanation": "Probabilities, symmetry, start, optimize."},
            {"id": "q10", "type": "interview", "dimension": "Intuition", "question": "An interviewer asks: *\"How do t-SNE and UMAP differ from PCA, and what must you watch out for when reading the plots?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["PCA is a linear projection that keeps large variances; t-SNE and UMAP are nonlinear and keep neighbourhoods",
                               "They match neighbour probabilities or a neighbour graph in the data with those on the map; the perplexity or n_neighbors sets the scale",
                               "Don't interpret distances between islands, their sizes or the axes; vary settings and starts, and confirm findings in the original data"],
             "explanation": "The aim, the method, and the reading rules."},
        ]},
        "apply": {
            "instruction": "**Draw a map of the digits.** Build t-SNE from scratch, and let the 200 handwritten digits find their places. The loop is given; you write the parts that contain the ideas.\n\n1. `similarities`, `perplexity` and `joint_similarities`: who's close to whom in the data?\n2. `map_similarities` and `gradient`: who's close on the map, and which way should each point move?\n3. `kept_neighbours`: how honest is the map?\n\nAt the end, both maps are printed as text, with the real digit at each position. Which digits form islands with t-SNE, and which ones overlap with PCA? Then change the random start (`default_rng(1)`) and compare: what stays, and what moves?",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Who's close?", "description": "Neighbour probabilities with a chosen perplexity.", "tests": M1_TESTS},
                {"id": "m2", "title": "Pull and push", "description": "Closeness on the map, and the gradient.", "tests": M2_TESTS},
                {"id": "m3", "title": "Check the map", "description": "How many neighbours stay neighbours?", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
assert close(math.sqrt(24), 4.9, 0.01) and close(math.sqrt(-2 * math.log(0.04)), 2.54, 0.005) and close(math.sqrt(1 / 0.011 - 1), 9.48, 0.01)
assert close(_ns["perplexity"](np.array([0.98, 0.01, 0.01])), 1.12, 0.005)
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], (_q["id"], run(_q["solution"]))

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
