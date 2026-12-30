"""
Generates B3.1 "k-Nearest Neighbors" (topics as in ISLP Ch. 2 and 4, written in our own words).

Run from the repo root:
    python3 scripts/content/classification/b3_1_knn.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "classification", "chapters", "01-k-nearest-neighbors.json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
d = math.dist
new = (3, 3)
assert d(new, (4, 3)) == 1 and d(new, (3, 5)) == 2 and round(d(new, (1, 2)), 2) == 2.24 and d(new, (6, 7)) == 5
assert round(1 / 2 + 1 / d(new, (1, 2)), 2) == 0.95 < 1                       # weighted: coffee wins
assert d((1, 2), (4, 6)) == 5 and 3 / 5 == 0.6 and (10 + 20 + 60) / 3 == 30
assert d((1, 1), (4, 5)) == 5 and 3 + 4 == 7 and d((0, 0), (6, 8)) == 10 and (12 + 15 + 21) / 3 == 16
# scaling: age and income
me, a, b = (25, 50_000), (60, 50_100), (26, 51_000)
assert d(me, a) < 107 and d(me, b) > 999
# curse of dimensionality
edge = lambda v, n: v ** (1 / n)
assert math.isclose(edge(0.01, 2), 0.1) and round(edge(0.01, 10), 2) == 0.63 and round(edge(0.01, 100), 2) == 0.95
shell = lambda n: 1 - 0.9**n
assert round(shell(2), 2) == 0.19 and round(shell(10), 2) == 0.65 and round(shell(50), 3) == 0.995
KS = [1, 3, 5, 9, 15, 25, 51, 101, 199]


def error_curves(rounds=20, n=200, m=500):
    """Average error rates of kNN on the same kind of data as in the code of the Reinforce stage."""
    import numpy as np

    rng = np.random.default_rng(0)

    def sample(size):
        t = rng.integers(0, 2, size)
        a = rng.uniform(0, math.pi, size)
        x = np.where(t == 1, np.cos(a), 1 - np.cos(a)) + rng.normal(0, 0.35, size)
        y = np.where(t == 1, np.sin(a), 0.4 - np.sin(a)) + rng.normal(0, 0.35, size)
        return np.column_stack([x, y]), t

    total = np.zeros((2, len(KS)))
    for _ in range(rounds):
        X, t = sample(n)
        for row, (Q, truth) in enumerate([(X, t), sample(m)]):
            order = np.argsort(((Q[:, None] - X[None]) ** 2).sum(axis=2), axis=1)
            total[row] += [np.mean((t[order[:, :k]].mean(axis=1) > 0.5) != truth) for k in KS]
    return [[round(float(v), 3) for v in r] for r in total / rounds]


TR_K, CV_K = error_curves()
print("curve:", TR_K, CV_K)
assert TR_K[0] == 0 and CV_K[-1] > 0.4 and 0 < CV_K.index(min(CV_K)) < 8

TRACE_CODE = """labels = ['coffee', 'chai', 'chai', 'coffee']
k = 3
nearest = labels[:k]
chai = nearest.count('chai')
coffee = nearest.count('coffee')
probability = round(chai / k, 2)"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {x: (list(c) if isinstance(c, list) else c) for x, c in ns.items() if x != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[3]["vars"]["chai"] == 2 and TRACE[4]["vars"]["coffee"] == 1 and TRACE[5]["vars"]["probability"] == 0.67
for step, note in zip(TRACE, [
        "The known customers, already sorted by their distance to the new one: 1, 2, 2.24 and 5.",
        "We ask three neighbours.",
        "The fourth one is too far away to have a say.",
        "Two votes for chai.",
        "One vote for coffee, although it's the closest of all.",
        "The share of the votes can be used as a rough probability."]):
    step["note"] = note

CODE_K = """import math, random
random.seed(7)

def customers(n):                       # two groups that overlap
    rows = []
    for _ in range(n):
        t = random.randint(0, 1)
        angle = random.uniform(0, math.pi)
        x, y = (math.cos(angle), math.sin(angle)) if t else (1 - math.cos(angle), 0.4 - math.sin(angle))
        rows.append((x + random.gauss(0, 0.35), y + random.gauss(0, 0.35), t))
    return rows

train, new = customers(200), customers(1000)

def predict(x, y, k):
    near = sorted(train, key=lambda r: (r[0] - x) ** 2 + (r[1] - y) ** 2)[:k]
    return int(sum(r[2] for r in near) > k / 2)

print('  k   errors on training data   errors on new customers')
for k in [1, 3, 9, 25, 75, 199]:
    a = sum(predict(x, y, k) != t for x, y, t in train) / len(train)
    b = sum(predict(x, y, k) != t for x, y, t in new) / len(new)
    print(f'{k:>3}   {a:>23.1%}   {b:>23.1%}')"""

CODE_CURSE = """import math, random
random.seed(0)

print('features   nearest   farthest   ratio     accuracy with 1 useful feature')
for d in [1, 2, 10, 100, 500]:
    points = [[random.random() for _ in range(d)] for _ in range(300)]
    me = [random.random() for _ in range(d)]
    dist = [math.dist(me, p) for p in points]

    # only feature 0 decides the class, and all the others are noise
    label = lambda p: p[0] > 0.5
    right = 0
    for i in range(100):
        q = points[i]
        near = sorted((j for j in range(300) if j != i), key=lambda j: math.dist(q, points[j]))[:5]
        right += (sum(label(points[j]) for j in near) > 2) == label(q)
    print(f'{d:>8}   {min(dist):>7.2f}   {max(dist):>8.2f}   {min(dist) / max(dist):>5.2f}   {right:>28}%')"""

OUT_K, OUT_CURSE = run(CODE_K), run(CODE_CURSE)
print(OUT_K, OUT_CURSE, sep="\n")
_k = [[float(v.rstrip("%")) for v in r.split()] for r in OUT_K.split("\n")[1:]]
assert _k[0][1] == 0 and min(_k, key=lambda r: r[2])[0] not in (1, 199)

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np


def distances(A, B):
    # TODO: the Euclidean distance between every row of A and every row of B.
    # Result: one row per row of A, one column per row of B. Try it without a loop:
    # A[:, None, :] - B[None, :, :] gives all the differences.
    pass


def scale_like(train, new):
    # TODO: standardize both with the mean and std of TRAIN (constant column: use 1 as std).
    # Return (scaled train, scaled new).
    pass


def vote(labels):
    # TODO: the most frequent label. The labels are sorted by distance (nearest first).
    # With a tie, the label that appears first wins.
    pass


def predict_class(X_train, y_train, X_new, k):
    # TODO: for each new row, find the k nearest training rows and let them vote. Return an array.
    pass


def predict_value(X_train, y_train, X_new, k, weighted=False):
    # TODO: regression: the mean of the k nearest targets.
    # weighted=True: a weighted mean with the weights 1 / (distance + 1e-9).
    pass


def loo_accuracy(X, y, k):
    # TODO: leave-one-out: predict each row from all the OTHER rows, and return the share of correct ones.
    # Hint: np.fill_diagonal(D, np.inf)
    pass


def best_k(X, y, ks):
    # TODO: return (the k with the highest loo_accuracy, list of all accuracies). With a tie, take the first.
    pass


rng = np.random.default_rng(0)
n = 150
age = np.concatenate([rng.normal(25, 5, n), rng.normal(50, 8, n)])
spend = np.concatenate([rng.normal(900, 300, n), rng.normal(1000, 300, n)])      # rupees per month
X, y = np.column_stack([age, spend]), np.repeat(["coffee", "chai"], n)
order = rng.permutation(2 * n)
train, test = order[:200], order[200:]
if distances(X[:2], X[:2]) is not None:
    raw = predict_class(X[train], y[train], X[test], 5)
    print("without scaling:", np.mean(raw == y[test]))
    A, B = scale_like(X[train], X[test])
    print("with scaling:   ", np.mean(predict_class(A, y[train], B, 5) == y[test]))
    k, scores = best_k(A, y[train], [1, 3, 5, 9, 15, 25, 45, 85, 151])
    print("leave-one-out accuracy:", np.round(scores, 3), "-> best k:", k)
'''
M1_TESTS = """import numpy as np
_A, _B = np.array([[1.0, 2.0], [0.0, 0.0]]), np.array([[4.0, 6.0], [1.0, 2.0], [0.0, 1.0]])
_d = distances(_A, _B)
assert _d is not None, 'distances returns nothing yet'
assert np.allclose(_d, [[5, 0, np.sqrt(2)], [np.sqrt(52), np.sqrt(5), 1]]), 'rows: A, columns: B. Square, sum over the features, and take the root'
_r = np.random.default_rng(0)
_A, _B = _r.normal(size=(6, 4)), _r.normal(size=(3, 4))
assert np.allclose(distances(_A, _B), [[np.linalg.norm(a - b) for b in _B] for a in _A])
_s = scale_like(np.array([[0.0, 5.0], [2.0, 5.0]]), np.array([[3.0, 6.0]]))
assert _s is not None, 'scale_like returns nothing yet'
assert np.allclose(_s[0], [[-1, 0], [1, 0]]) and np.allclose(_s[1], [[2, 1]]), 'use the mean and std of the training data for both'"""
M2_TESTS = """import numpy as np
assert vote(['b', 'a', 'a']) is not None, 'vote returns nothing yet'
assert vote(['b', 'a', 'a']) == 'a' and vote(['b', 'a', 'a', 'b']) == 'b', 'with a tie, the label that appears first wins'
_X = np.array([[4.0, 3.0], [3.0, 5.0], [1.0, 2.0], [6.0, 7.0]])
_y = np.array(['coffee', 'chai', 'chai', 'coffee'])
_q = np.array([[3.0, 3.0], [6.0, 6.0]])
_p = predict_class(_X, _y, _q, 1)
assert _p is not None, 'predict_class returns nothing yet'
assert list(_p) == ['coffee', 'coffee']
assert list(predict_class(_X, _y, _q, 3)) == ['chai', 'coffee'], 'sort by distance, and take only the k nearest'
_v = predict_value(_X, [10, 20, 60, 100], _q, 3)
assert _v is not None, 'predict_value returns nothing yet'
assert np.allclose(_v, [30, 130 / 3]), 'the mean of the k nearest targets'
_w = predict_value(_X, [10, 20, 60, 100], _q, 3, weighted=True)
_a = np.array([1, 1 / 2, 1 / np.sqrt(5)])
assert abs(_w[0] - _a @ [10, 20, 60] / _a.sum()) < 1e-6, 'weights 1 / distance, divided by their sum'
assert abs(predict_value(_X, [10, 20, 60, 100], _X[2:3], 3, weighted=True)[0] - 60) < 1e-5, 'at a known point, its own value must dominate'"""
M3_TESTS = """import numpy as np
_X = np.array([[0.0], [1.0], [2.0], [10.0], [11.0], [12.0]])
_y = np.array([0, 0, 0, 1, 1, 1])
_l = loo_accuracy(_X, _y, 1)
assert _l is not None, 'loo_accuracy returns nothing yet'
assert _l == 1 and loo_accuracy(_X, _y, 5) == 0, 'with k = 5, the 2 friends are outvoted by 3 strangers. A row must not vote for itself'
_r = np.random.default_rng(1)
_N, _z = _r.normal(size=(120, 2)), _r.integers(0, 2, 120)
assert loo_accuracy(_N, _z, 1) < 0.7, 'on random labels, the result must be near 0.5. If it is 1, each row has found itself'
_b = best_k(_X, _y, [5, 3, 1])
assert _b is not None, 'best_k returns nothing yet'
assert _b[0] == 3 and list(_b[1]) == [0, 1, 1], 'with a tie, take the first k in the list. Return k itself, not its position'"""
_ns = {}
_sol = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "01-k-nearest-neighbors.apply.py"), encoding="utf-8").read()
exec(_sol, _ns)
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)
_demo = run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("rng = np.random"):])
print(_demo)
assert float(_demo.split("\n")[1].split()[-1]) > float(_demo.split("\n")[0].split()[-1]) + 0.15

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "cl-knn",
    "slug": "01-k-nearest-neighbors",
    "title": "k-Nearest Neighbors",
    "glossary": [
        {"term": "k-nearest neighbours", "definition": "Predicting from the $k$ most similar known examples: by majority vote, or by their mean. Short: kNN."},
        {"term": "distance", "definition": "A number that says how different two examples are. Small means similar."},
        {"term": "Euclidean distance", "definition": "The straight-line distance: the root of the sum of squared differences."},
        {"term": "majority vote", "definition": "The class that occurs most often among the neighbours wins."},
        {"term": "lazy learning", "definition": "Doing nothing in training except storing the data. All the work happens at prediction time."},
        {"term": "curse of dimensionality", "definition": "With many features, all points are far away from each other, and \"nearest\" loses its meaning."},
        {"term": "non-parametric", "definition": "Without a fixed number of parameters: the model grows with the data."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "You Remind Me of Someone",
                 "content": "A new customer walks in: about thirty, tired eyes, laptop bag. Before he can open his mouth, Meena has the ginger chai ready. He's amazed.\n\n\"How did you know?\" whispers her niece.\n\n\"He reminds me of Arun, of Priya, and of the one from the bank. All three drink ginger chai.\"\n\nNo formula, no weights, no training. Meena looks for the most similar customers she knows and assumes that the new one is like them. That's **k-nearest neighbours**, the simplest of all learning methods. It has no idea *why* people drink ginger chai. And yet, it's often astonishingly good."},
                {"id": "u-alg", "type": "callout",
                 "data": {"variant": "definition", "label": "The method in three steps",
                          "body": "To predict for a new example, **[[k-nearest neighbours]]** does this:\n\n1. Compute the **[[distance]]** to every known example.\n2. Take the $k$ nearest ones.\n3. **Classification:** take a [[majority vote]]. **Regression:** take the mean of their targets.\n\nWhat happens in training? Nothing! The data is only stored. This is called **[[lazy learning]]**: all the work happens at prediction time. The share of the votes also gives a rough probability: 3 of 5 for chai means 60%."}},
                {"id": "u-dist", "type": "callout",
                 "data": {"variant": "definition", "label": "What does \"near\" mean?",
                          "body": "The usual choice is the **[[Euclidean distance]]** (A2.3), the straight line:\n\n$$d(\\mathbf{a}, \\mathbf{b}) = \\sqrt{\\sum_j (a_j - b_j)^2}.$$\n\nFrom $(1, 2)$ to $(4, 6)$, it's $\\sqrt{9 + 16} = 5$.\n\nOther distances suit other data. The *Manhattan distance* $\\sum_j \\lvert a_j - b_j\\rvert$ reacts less to a single large difference. The *cosine* compares only the direction, which is good for texts, where a long and a short article about the same topic should be similar.\n\nThe distance is the only place where the method can use knowledge about your problem. Choosing it well is the real art."}},
                {"id": "u-we", "type": "worked-example", "title": "One neighbour, or three?",
                 "data": [
                     {"label": "Known customers", "content": "$(4, 3)$ drinks coffee, $(3, 5)$ chai, $(1, 2)$ chai, and $(6, 7)$ coffee. The new customer is at $(3, 3)$."},
                     {"label": "Distances", "content": "$1$, $2$, $\\sqrt5 \\approx 2.24$ and $5$."},
                     {"label": "One neighbour", "content": "The nearest one drinks coffee. Prediction: coffee."},
                     {"label": "Three neighbours", "content": "Coffee, chai, chai. Prediction: chai, by 2 votes to 1."}],
                 "meta": {"insight": "The answer depends on k. So k has to be chosen carefully, with validation data."}},
                {"id": "u-viz-moons", "type": "visualizer", "title": "Borders of any shape",
                 "data": {"lens": "boundary-painter", "visualizerData": {
                     "dataset": "moons", "seed": 5, "models": ["knn", "logistic"], "params": {"knn": {"k": 1}}, "allowDrawing": True,
                     "instructions": "Start with $k = 1$: every single point has its own territory, and the training accuracy is 100%. Add one point of the wrong class in the middle of the others: an island appears. Then raise $k$ step by step. The islands vanish, and the border becomes smooth. Compare with the logistic model, which can only draw a straight line."}}},
                {"id": "u-k", "type": "callout",
                 "data": {"variant": "key-idea", "label": "k is the brake",
                          "body": "You know this balance from B1.3:\n\n- **Small $k$:** very flexible. A single wrong label decides. Low bias, high variance.\n- **Large $k$:** smooth and calm, but distant examples also have a say. High bias, low variance.\n- **$k = N$:** everybody votes, always. The model predicts the most frequent class every time.\n\nChoose $k$ by cross-validation. For two classes, take odd numbers so that there are no ties. A common starting point is $k \\approx \\sqrt{N}$, but that's only a rough rule of thumb."}},
                {"id": "u-viz-curve", "type": "visualizer", "title": "Share of errors for growing k",
                 "data": {"lens": "loss", "visualizerData": {
                     "labels": KS, "trainLoss": TR_K, "valLoss": CV_K, "xAxisLabel": "number of neighbours k (200 training examples, average of 20 samples)"}}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "With $k = 1$, you test the model on its own training data (without duplicates). What accuracy do you get?",
                 "data": {"options": ["50%", "As much as on new data", "100%", "It can't be computed"],
                          "answer": "100%.",
                          "explanation": "Every point is its own nearest neighbour, at the distance 0. So it always votes for itself. That says nothing about new data. It's the clearest example of why you must never judge a model on its training data (B1.2)."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: ask the neighbours",
                 "data": {"steps": [
                     {"content": "A new customer is at $(1, 2)$."},
                     {"blank": True, "prompt": "The Euclidean distance to $(4, 6)$ is $\\;?$", "format": "numeric", "answer": "5"},
                     {"blank": True, "prompt": "Of the 5 nearest, 3 drink chai. The estimated probability of chai is $\\;?$", "format": "numeric", "answer": "0.6", "tolerance": 0.001},
                     {"blank": True, "prompt": "The 3 nearest spent 10, 20 and 60 rupees. The predicted amount is $\\;?$", "format": "numeric", "answer": "30"}],
                     "explanation": "The same method for classes and for amounts: a vote or a mean."}},
                {"id": "u-scale", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Without scaling, the largest numbers decide",
                          "body": "You're 25 years old and earn 50,000. Who's more similar to you?\n\n- A: 60 years old, with 50,100. Distance about 106.\n- B: 26 years old, with 51,000. Distance about 1,000.\n\nAccording to the raw numbers, it's the 60-year-old! 35 years count less than 100 rupees, only because income has large numbers.\n\nSo **standardize** every feature first (B2.2), with the mean and the standard deviation of the training data. Then a difference of one standard deviation counts the same everywhere. If you know that a feature is especially important, you can multiply it by a factor afterwards."}},
                {"id": "u-viz-ball", "type": "visualizer", "title": "Who's equally far away?",
                 "data": {"lens": "unit-ball", "visualizerData": {
                     "norms": ["1", "2", "inf"], "pSlider": True, "vector": {"x": 0.7, "y": 0.7, "draggable": True},
                     "instructions": "All points on such a line have the same distance 1 from the centre: the diamond for Manhattan, the circle for Euclid, and the square for the largest single difference. The point $(0.7, 0.7)$ lies inside the circle, but outside the diamond. So another distance can mean other neighbours, and another prediction."}}},
                {"id": "u-weight", "type": "callout",
                 "data": {"variant": "theorem", "label": "Closer neighbours count more",
                          "body": "Instead of giving everybody one vote, you can weight the votes with $\\frac1d$. In the example above:\n\n- Coffee: $\\frac11 = 1$.\n- Chai: $\\frac12 + \\frac{1}{2.24} \\approx 0.95$.\n\nNow coffee wins again, by a hair! The one very close neighbour outweighs the two that are further away.\n\nWith weights, the choice of $k$ matters less, because distant neighbours hardly count. In scikit-learn, it's `weights='distance'`."}},
                {"id": "u-curse", "type": "callout",
                 "data": {"variant": "theorem", "label": "The curse of dimensionality",
                          "body": "Suppose the examples are spread evenly over a cube with side length 1. You want a small cube that contains 1% of them. How long must its sides be?\n\n- 1 feature: $0.01$. Really close by.\n- 2 features: $\\sqrt{0.01} = 0.1$.\n- 10 features: $0.63$.\n- 100 features: $0.95$.\n\nWith 100 features, the \"neighbourhood\" stretches over nearly the whole range of *every* feature! The nearest neighbours aren't near any more. This is the **[[curse of dimensionality]]**.",
                          "proof": "A cube with the side length $s$ in $d$ dimensions has the volume $s^d$. For it to be $0.01$, we need $s = 0.01^{1/d}$. For growing $d$, the exponent goes to 0, and $s$ goes to 1."}},
                {"id": "u-viz-curse", "type": "visualizer", "title": "How far must you reach?",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 1, "max": 100, "label": "number of features d"},
                     "y": {"min": 0, "max": 1.05, "label": "side length"},
                     "params": [{"name": "v", "min": 0.001, "max": 0.2, "step": 0.001, "value": 0.01, "label": "share of the data you want"},
                                {"name": "n", "min": 1, "max": 100, "step": 1, "value": 2, "label": "features"}],
                     "functions": [{"expr": "v^(1/x)", "label": "side length of the neighbourhood", "color": PURPLE},
                                   {"expr": "1 - 0.9^x", "label": "share of points close to the edge", "color": GREY, "dashed": True}],
                     "points": [{"x": "n", "y": "v^(1/n)", "label": "you", "color": ORANGE}],
                     "instructions": "Move the number of features from 2 to 20: the neighbourhood grows from a small spot to nearly everything. Taking a smaller share of the data hardly helps. The dashed curve shows another strange fact: with many features, nearly all points lie close to the edge of the cube (within 5% of the side length), and hardly any in the middle."}}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "What is the Euclidean distance between $(1, 1)$ and $(4, 5)$?",
                          "format": "numeric", "answer": "5", "tolerance": 0.001,
                          "explanation": "$\\sqrt{3^2 + 4^2} = 5$. (The Manhattan distance would be 7.)"}},
                {"id": "u-counter", "type": "counterexample", "title": "More features can make it worse",
                 "meta": {"misconception": "Every additional feature gives the method more information, so it can only get better.",
                          "correction": "Linear regression can give a useless feature a weight near 0. kNN can't: *every* feature enters the distance with full strength. One useful feature among 100 useless ones is drowned out by noise. In the code of the next stage, the accuracy falls from nearly 100% to hardly better than guessing, only because noise features are added. So choose the features carefully for kNN, or first reduce them, for example with PCA (B5.3)."}},
                {"id": "u-table", "type": "comparison", "title": "Strengths and weaknesses",
                 "data": {"headers": ["", "kNN", "Logistic regression"],
                          "items": [["Training", "none, only storing", "gradient descent"],
                                    ["Prediction", "slow: compare with all examples", "very fast"],
                                    ["Memory", "all the data", "a few weights"],
                                    ["Border", "any shape", "a straight line"],
                                    ["Useless features", "do a lot of harm", "get small weights"],
                                    ["Explanation", "\"because of these 5 examples\"", "\"because of these weights\""]]}},
                {"id": "u-pitfall-new", "type": "pitfall",
                 "meta": {"misconception": "kNN has no training, so nothing can leak from the test data.",
                          "correction": "Two things are learned after all: the mean and the standard deviation for scaling, and the number $k$. Both must come from the training or validation data (B1.2). Also watch out for duplicates: if the same customer is in the training and in the test data, kNN finds him with the distance 0, and your score is worthless."}},
                {"id": "u-pitfall-imb", "type": "pitfall",
                 "meta": {"misconception": "A large $k$ is always the safer choice.",
                          "correction": "If one class is rare, a large $k$ makes it disappear. With 5 fraud cases among 1,000 payments and $k = 15$, fraud can *never* win a vote, even if all five are right next to the new example. Use a smaller $k$, weighted votes, or a lower threshold for the share of votes (B1.6)."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "A surprising guarantee, and how to make it fast",
                 "content": "**The factor 2.** With an endless amount of data, the error of the simple 1-nearest-neighbour method is at most **twice** the error of the best possible classifier. Cover and Hart proved this in 1967. The idea: with a lot of data, the nearest neighbour is practically at the same place. So the two labels are like two independent draws from the same distribution, and the prediction is wrong if they differ.\n\nIf $k$ grows with the data (but more slowly than $N$), kNN even reaches the best possible error. However, with many features, \"a lot of data\" means astronomically much.\n\n**Faster search.** Comparing with all $N$ examples costs $N \\cdot d$ operations per prediction. With few features, *k-d trees* and *ball trees* divide the space and skip whole regions. With many features, they hardly help: the curse again.\n\nThen one settles for *approximate* neighbours. Methods such as HNSW build a network of shortcuts between similar points and find, for example, 99% of the true neighbours among millions of points in a millisecond.\n\n**Learned distances.** Instead of comparing raw data, you can train a neural network that gives similar things similar vectors (*embeddings*), and then use kNN on these vectors. The curse is less severe there, because the vectors lie on a structure with far fewer real dimensions.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**Vector databases.** Modern search doesn't compare words, but embeddings: \"find the 10 most similar texts\". That's kNN on a large scale. When a chat assistant looks up documents before it answers, it usually finds them in this way.\n\n**Recommendations.** \"People who are similar to you also liked…\" is kNN among customers or products.\n\n**Face recognition.** A network turns each face into a vector. At the door, the system looks for the nearest stored vector. For a new employee, one photo is enough, and nothing has to be trained again.\n\n**Filling gaps.** Missing values are often replaced by the mean of similar rows (B6.2).\n\n**Finding strange cases.** If even the nearest neighbour is far away, something is unusual (B5.5).\n\n**A quick baseline.** If kNN on good features works well, the features are good. If not, a larger model often won't save you either."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "kNN predicts from the k most similar known examples: a vote for classes, the mean for amounts.",
                     "There's no training. The price is paid at prediction time and in memory.",
                     "Small k: flexible and nervous. Large k: calm and coarse. Choose it by cross-validation.",
                     "Standardize the features, or the largest numbers decide alone.",
                     "The distance is where your knowledge comes in.",
                     "With many features, nothing is near any more. Useless features do real harm.",
                     "On embeddings, kNN is one of the most widely used methods today."],
                     "formulas": ["d(\\mathbf{a}, \\mathbf{b}) = \\sqrt{\\sum_j (a_j - b_j)^2}",
                                  "\\hat p = \\frac{\\text{votes}}{k}",
                                  "\\hat y = \\frac1k \\sum_{i \\in \\text{near}} y_i",
                                  "s = v^{1/d}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Count the votes",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 3, "variable": "chai", "answer": "2"},
                                      {"atStep": 4, "variable": "coffee", "answer": "1"}]}},
                {"id": "r-code-k", "type": "runnable-code", "title": "From nervous to indifferent",
                 "data": {"code": CODE_K, "editable": True, "packages": [], "expectedOutput": OUT_K}},
                {"id": "r-code-curse", "type": "runnable-code", "title": "Watch the neighbourhood dissolve",
                 "data": {"code": CODE_CURSE, "editable": True, "packages": [], "expectedOutput": OUT_CURSE}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["We compare flats by their size in m² (20 to 200) and their price in rupees (2 to 90 million).",
                                    "We use the Euclidean distance on these numbers.",
                                    "Both features enter the formula in the same way, so both are equally important.",
                                    "The nearest neighbours are therefore similar in size and price."],
                          "errorLine": 2,
                          "explanation": "A difference of 100 m² adds 10,000 under the root, and a difference of 1 million rupees adds $10^{12}$. The size has practically no influence. Standardize first."}},
                {"id": "r-matching", "type": "matching", "title": "Match the symptom to the cause",
                 "data": {"left": ["100% in training, 70% on new data", "The model always predicts the same class", "Accuracy falls with every new feature", "Predictions take several seconds", "Neighbours look absurd to a human"],
                          "right": ["$k = 1$: it has learned by heart", "$k$ is close to $N$", "Curse of dimensionality, useless features", "Millions of stored examples", "The features weren't scaled"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "The nice thing about kNN: you can look at the neighbours and check them yourself."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "What does kNN do in training?", "back": "Nothing. It stores the data."},
                     {"front": "kNN for regression", "back": "The mean of the targets of the $k$ nearest examples."},
                     {"front": "Small $k$: bias and variance?", "back": "Low bias, high variance."},
                     {"front": "$k = N$", "back": "Always the most frequent class (or the overall mean)."},
                     {"front": "Why scale the features?", "back": "Otherwise the feature with the largest numbers dominates the distance."},
                     {"front": "Curse of dimensionality", "back": "With many features, even the nearest neighbours are far away."},
                     {"front": "Why odd $k$ for two classes?", "back": "So that there are no ties."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain why Meena's method works well with 3 characteristics of a customer, but would fail with 300.",
                          "minChars": 80,
                          "modelAnswer": "With three characteristics, she easily finds someone who's similar in all of them. With 300, there's always something in which two people differ, so everybody is about equally far away from everybody else. Most of the 300 have nothing to do with drinks, but still count in the comparison. The \"most similar\" customer is then similar only by chance, and his drink says nothing about the new one.",
                          "rubric": ["With few features, really similar examples exist", "With many, all distances become similar", "Useless features count as well and add noise"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Known flats: 50 m² for 20,000 rent, 55 m² for 24,000, 70 m² for 30,000 and 120 m² for 50,000. What rent does kNN predict for 60 m² with $k = 1$, $k = 2$ and $k = 4$? What do you notice?",
                 "solution": "The distances are 10, 5, 10 and 60. $k = 1$: 24,000 (the flat with 55 m²). $k = 2$: a tie between 50 and 70 m², so the result depends on which one is taken first: 22,000 or 27,000. $k = 4$: 31,000, pulled up by the very large flat, which isn't comparable. Weighted votes would soften both problems."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "A colleague uses kNN with 2 million customers in an online shop. Each page view needs a prediction within 20 milliseconds. What are the options?",
                 "solution": "A full comparison is too slow. Options: approximate neighbour search with an index; fewer examples (a sample, or a few typical representatives of each group); fewer features; computing the neighbours in advance at night; or another model that learns from the data once and then is fast, such as logistic regression or boosted trees. If kNN gives the best predictions, it can also serve as a teacher for a faster model."},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "In a cube with $d$ features, how large is the share of the points that lie within 5% of the side length from some face? Compute it for $d = 2$ and $d = 50$. What does this mean for predictions?",
                 "solution": "The inner cube has the side length $0.9$, and so the volume $0.9^d$. The rest is $1 - 0.9^d$: 19% for $d = 2$ and 99.5% for $d = 50$. With many features, nearly every point is extreme in at least one of them. So nearly every prediction is an extrapolation, and not a mean between neighbours on all sides."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "What is the Manhattan distance between $(1, 2)$ and $(4, 6)$?",
                     "answer": "7", "tolerance": 0.001, "hint": "Add the absolute differences."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "The three nearest neighbours have the targets 10, 20 and 60. What does kNN regression with $k = 3$ predict?",
                     "answer": "30", "tolerance": 0.001, "hint": "Their mean."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "Points are spread evenly over a unit square (2 features). How long must the sides of a small square be so that it contains 1% of them?",
                     "answer": "0.1", "tolerance": 0.001, "hint": "$s^2 = 0.01$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "What share of a unit square lies within $0.05$ of its border?",
                     "answer": "0.19", "tolerance": 0.001, "hint": "$1 - 0.9^2$."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "You have 5,000 training examples and want to predict 20 new ones. How many distances does simple kNN compute?",
                     "answer": "100000", "tolerance": 0.5, "hint": "Each new example is compared with all the stored ones."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `knn(points, labels, new, k)`: classify one new point by majority vote. `points` is a list of tuples. With a tie, the class of the nearer neighbour wins.",
                     "initialCode": "import math\n\ndef knn(points, labels, new, k):\n    # TODO\n    pass\n\npoints = [(4, 3), (3, 5), (1, 2), (6, 7)]\nlabels = ['coffee', 'chai', 'chai', 'coffee']\nprint(knn(points, labels, (3, 3), 1), knn(points, labels, (3, 3), 3))",
                     "solution": "import math\n\ndef knn(points, labels, new, k):\n    order = sorted(range(len(points)), key=lambda i: math.dist(points[i], new))\n    votes = [labels[i] for i in order[:k]]\n    return max(votes, key=votes.count)\n\npoints = [(4, 3), (3, 5), (1, 2), (6, 7)]\nlabels = ['coffee', 'chai', 'chai', 'coffee']\nprint(knn(points, labels, (3, 3), 1), knn(points, labels, (3, 3), 3))",
                     "expected": "coffee chai",
                     "tests": "_p, _l = [(4, 3), (3, 5), (1, 2), (6, 7)], ['coffee', 'chai', 'chai', 'coffee']\nassert knn(_p, _l, (3, 3), 1) == 'coffee' and knn(_p, _l, (3, 3), 3) == 'chai'\nassert knn(_p, _l, (3, 3), 2) == 'coffee', 'a tie: the class of the nearer neighbour wins'\nassert knn([(0,), (10,)], ['a', 'b'], (9,), 1) == 'b'",
                     "hints": ["`max(votes, key=votes.count)` returns the first of several equally frequent labels."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `weighted_mean(distances, targets)`: a kNN prediction with the weights $1/d$. If a distance is 0, return the target of that neighbour. Round to 2 decimals.",
                     "initialCode": "def weighted_mean(distances, targets):\n    # TODO\n    pass\n\nprint(weighted_mean([1, 2], [30, 60]))",
                     "solution": "def weighted_mean(distances, targets):\n    if 0 in distances:\n        return targets[distances.index(0)]\n    weights = [1 / d for d in distances]\n    return round(sum(w * t for w, t in zip(weights, targets)) / sum(weights), 2)\n\nprint(weighted_mean([1, 2], [30, 60]))",
                     "expected": "40.0",
                     "tests": "assert weighted_mean([1, 2], [30, 60]) == 40, 'weights 1 and 0.5'\nassert weighted_mean([3, 3, 3], [1, 2, 6]) == 3, 'equal distances: the ordinary mean'\nassert weighted_mean([2, 0, 5], [10, 77, 20]) == 77, 'distance 0: exactly this example is known'\nassert weighted_mean([1, 4], [0, 10]) == 2",
                     "hints": ["Divide the weighted sum by the sum of the weights."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "You raise $k$ from 1 to 50. What usually happens to the border between the classes?",
                     "options": ["It becomes more ragged", "It becomes smoother", "It becomes a straight line exactly", "It doesn't change"], "correctAnswer": 1,
                     "explanation": "Single examples lose their influence."},
                    {"id": "pcon-2", "question": "Which step is the slow one in kNN?",
                     "options": ["Training", "Choosing the learning rate", "Computing the gradient", "Prediction"], "correctAnswer": 3,
                     "explanation": "Each new example is compared with the stored ones. In most other methods, it's the other way round."},
                    {"id": "pcon-3", "question": "You add 50 features of pure random noise. How do kNN and lasso react?",
                     "options": ["kNN gets clearly worse, and the lasso hardly", "Both get better", "The lasso gets clearly worse, and kNN hardly", "Neither changes"], "correctAnswer": 0,
                     "explanation": "The lasso can give the noise features the weight 0. In kNN, all of them count in the distance."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? Select all.",
             "options": ["kNN can learn borders of any shape", "A small $k$ gives a smooth border", "Features should be scaled for kNN", "kNN is fast in prediction and slow in training", "With many features, the nearest neighbours can be far away"],
             "correctAnswer": [0, 2, 4],
             "explanation": "A small $k$ gives a ragged border, and kNN is slow in prediction and has no training."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "What is the Euclidean distance between $(0, 0)$ and $(6, 8)$?",
             "correctAnswer": "10", "tolerance": 0.001,
             "explanation": "$\\sqrt{36 + 64} = 10$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "The 100% accuracy of kNN with $k = 1$ on the training data shows that $k = 1$ is the best choice.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: every example simply finds itself. Only data that wasn't stored can tell you anything about $k$."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "The three nearest neighbours have the targets 12, 15 and 21. What does kNN regression predict?",
             "correctAnswer": "16", "tolerance": 0.001,
             "explanation": "$\\frac{48}{3} = 16$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "Why does kNN have problems with 500 features, even with 10,000 examples?",
             "options": ["The distance can't be computed any more", "There aren't enough classes", "The features are automatically correlated", "The space is so large that hardly any example lies really close to another"], "correctAnswer": 3,
             "explanation": "That's the curse of dimensionality. In addition, most of the 500 features usually only add noise."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "Of the 5 nearest neighbours, 3 belong to class A. What probability does kNN estimate for A?",
             "correctAnswer": "0.6", "tolerance": 0.001,
             "explanation": "$\\frac35 = 0.6$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This leave-one-out test gives 100% for $k = 1$, even with random labels. Why?",
             "code": "D = distances(X, X)\norder = np.argsort(D, axis=1)[:, :1]\naccuracy = np.mean(y[order[:, 0]] == y)",
             "options": ["`argsort` sorts in the wrong direction", "Each row finds itself, at the distance 0; set the diagonal of `D` to infinity first", "`k` must be even", "The labels must be numbers"], "correctAnswer": 1,
             "explanation": "`np.fill_diagonal(D, np.inf)` makes sure that nobody votes for themselves."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "kNN reaches 62% accuracy. After standardizing the features, it's 91%. What was the reason?",
             "options": ["Standardizing adds new information", "The first $k$ was wrong", "Before, one feature with large numbers dominated the distance, and the useful ones were ignored", "The data was in the wrong order"], "correctAnswer": 2,
             "explanation": "The neighbours were chosen almost only by one, perhaps useless, feature."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps of a kNN prediction.",
             "items": ["Take the $k$ smallest distances", "Scale the new example with the training values", "Let the neighbours vote", "Compute the distances to all stored examples"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Scale, measure, choose, vote."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"How does k-nearest neighbours work, how do you choose k, and when would you not use it?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Find the k most similar stored examples with a distance, and take a majority vote or the mean; there's no training phase",
                               "Small k means high variance, and large k means high bias; choose it by cross-validation, after scaling the features",
                               "Not good with many or irrelevant features (curse of dimensionality), nor with huge data and tight time limits, unless you use an approximate index"],
             "explanation": "Method, choice of k, limits."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Who reminds you of whom?** Build kNN from scratch, without a single training step. Two groups of customers differ clearly in age, but their monthly spending has much larger numbers. Will your method notice what matters?\n\n1. `distances` and `scale_like`: all distances at once, and a fair comparison of the features.\n2. `vote`, `predict_class` and `predict_value`: classes and amounts, with or without weights.\n3. `loo_accuracy` and `best_k`: leave-one-out is nearly free for kNN, because there's nothing to train. But make sure that nobody votes for themselves!",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Measure", "description": "All distances, with fair scales.", "tests": M1_TESTS},
                {"id": "m2", "title": "Ask the neighbours", "description": "Votes, means and weights.", "tests": M2_TESTS},
                {"id": "m3", "title": "Choose k", "description": "Leave-one-out without cheating.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
assert (20 + 24 + 30 + 50) / 4 == 31 and (20 + 24) / 2 == 22 and (24 + 30) / 2 == 27
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], _q["id"]

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
