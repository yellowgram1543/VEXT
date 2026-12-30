"""
Generates B2.6 "Softmax: More Than Two Classes" (topics as in ISLP Ch. 4 and Geron Ch. 4, written in our own words).

Run from the repo root:
    python3 scripts/content/linear-models/b2_6_softmax.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "linear-models", "chapters", "06-softmax-multiclass.json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6"

# Fisher's iris data: petal length / petal width in millimetres, 50 flowers per species
IRIS = """14/2 14/2 13/2 15/2 14/2 17/4 14/3 15/2 14/2 15/1 15/2 16/2 14/1 11/1 12/2 15/4 13/4 14/3 17/3 15/3 17/2 15/4 10/2 17/5 19/2 16/2 16/4 15/2 14/2 16/2 16/2 15/4 15/1 14/2 15/2 12/2 13/2 14/1 13/2 15/2 13/3 13/3 13/2 16/6 19/4 14/3 16/2 14/2 15/2 14/2
47/14 45/15 49/15 40/13 46/15 45/13 47/16 33/10 46/13 39/14 35/10 42/15 40/10 47/14 36/13 44/14 45/15 41/10 45/15 39/11 48/18 40/13 49/15 47/12 43/13 44/14 48/14 50/17 45/15 35/10 38/11 37/10 39/12 51/16 45/15 45/16 47/15 44/13 41/13 40/13 44/12 46/14 40/12 33/10 42/13 42/12 42/13 43/13 30/11 41/13
60/25 51/19 59/21 56/18 58/22 66/21 45/17 63/18 58/18 61/25 51/20 53/19 55/21 50/20 51/24 53/23 55/18 67/22 69/23 50/15 57/23 49/20 67/20 49/18 57/21 60/18 48/18 49/18 56/21 58/16 61/19 64/20 56/22 51/15 56/14 61/23 56/24 55/18 48/18 54/21 56/24 51/23 51/19 59/23 57/25 52/23 50/19 52/20 54/23 51/18"""


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def softmax(z, T=1):
    e = [math.exp(v / T) for v in z]
    return [v / sum(e) for v in e]


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
near = lambda a, b: math.isclose(a, b, abs_tol=1e-9)
p = softmax([math.log(6), math.log(3), 0])
assert all(near(a, b) for a, b in zip(p, [0.6, 0.3, 0.1]))
assert [round(v, 2) for v in softmax([2, 1, 0])] == [0.67, 0.24, 0.09]
assert all(near(a, b) for a, b in zip(softmax([2, 1, 0]), softmax([102, 101, 100])))
assert near(softmax([1.7, 0])[0], 1 / (1 + math.exp(-1.7)))
assert [round(v, 2) for v in softmax([2, 1, 0], 0.5)] == [0.87, 0.12, 0.02] and [round(v, 2) for v in softmax([2, 1, 0], 5)] == [0.40, 0.33, 0.27]
assert round(-math.log(0.3), 2) == 1.20 and round(-math.log(0.4), 2) == 0.92 and 5 + 4 + 1 == 10
assert near(0.6 + (0.3 - 1) + 0.1, 0)
assert 1 / (1 + 4 + 5) == 0.1 and 5 / 10 == 0.5 and 3 * (4 + 1) == 15 and 10 * 9 // 2 == 45 and round(-math.log(0.25), 3) == 1.386
assert round(math.log(3), 2) == 1.10 and near((0.3 - 1) * 10, -7)

TRACE_CODE = """exps = [6, 3, 1]
total = sum(exps)
probs = [e / total for e in exps]
guess = probs.index(max(probs))
truth = 1
errors = [round(p - (k == truth), 1) for k, p in enumerate(probs)]"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {a: (list(c) if isinstance(c, list) else c) for a, c in ns.items() if a != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[1]["vars"]["total"] == 10 and TRACE[3]["vars"]["guess"] == 0 and TRACE[5]["vars"]["errors"] == [0.6, -0.7, 0.1]
for step, note in zip(TRACE, [
        "The scores after the exponential function: chai 6, coffee 3, lassi 1.",
        "Their sum.",
        "Divide each by the sum: 60%, 30% and 10%.",
        "The most probable class is number 0: chai.",
        "But the customer ordered coffee (class 1).",
        "The errors p − y: chai was too high, coffee too low, lassi a bit too high. They add up to 0."]):
    step["note"] = note

CODE_TRAIN = """import math, random
random.seed(0)

centres = {0: (0, 0), 1: (3, 0), 2: (1.5, 2.5)}         # chai, coffee, lassi drinkers
data = [((cx + random.gauss(0, 0.8), cy + random.gauss(0, 0.8)), k) for k, (cx, cy) in centres.items() for _ in range(60)]

def softmax(z):
    top = max(z)
    e = [math.exp(v - top) for v in z]
    return [v / sum(e) for v in e]

W = [[0.0, 0.0, 0.0] for _ in range(3)]                 # one row (w1, w2, b) for each class
def scores(x):
    return [w[0] * x[0] + w[1] * x[1] + w[2] for w in W]

for step in range(1501):
    grad = [[0.0] * 3 for _ in range(3)]
    loss = right = 0
    for x, t in data:
        p = softmax(scores(x))
        loss -= math.log(p[t]) / len(data)
        right += p.index(max(p)) == t
        for k in range(3):
            error = p[k] - (k == t)                     # prediction minus truth
            for j, v in enumerate((x[0], x[1], 1)):
                grad[k][j] += error * v / len(data)
    if step in (0, 10, 100, 1500):
        print(f'step {step:>4}: loss {loss:.3f}, {right} of {len(data)} right')
    W = [[w - 0.5 * g for w, g in zip(rw, rg)] for rw, rg in zip(W, grad)]

print('a new customer at (1.5, 1.0):', [round(v, 2) for v in softmax(scores((1.5, 1.0)))])"""

CODE_TEMP = """import math, random
random.seed(1)
words = ['chai', 'coffee', 'lassi', 'water']
scores = [3.0, 2.0, 1.0, 0.0]

def softmax(z, T):
    e = [math.exp(v / T) for v in z]
    return [v / sum(e) for v in e]

print('temperature   ' + '  '.join(f'{w:>6}' for w in words) + '   ten random orders')
for T in [0.2, 1, 5]:
    p = softmax(scores, T)
    orders = random.choices(words, weights=p, k=10)
    print(f'{T:>11}   ' + '  '.join(f'{v:6.3f}' for v in p) + '   ' + ' '.join(w[:2] for w in orders))"""

OUT_TRAIN, OUT_TEMP = run(CODE_TRAIN), run(CODE_TEMP)
print(OUT_TRAIN, OUT_TEMP, sep="\n")

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np

# The famous iris data, measured in the 1930s: petal length / petal width in mm, 50 flowers per species
names = ["setosa", "versicolor", "virginica"]
raw = """''' + IRIS + '''"""
X = np.array([[int(v) for v in pair.split("/")] for line in raw.split("\\n") for pair in line.split()]) / 10
y = np.repeat([0, 1, 2], 50)

# In all functions: Z holds scores, one row per example and one column per class.
# W has one row per feature and one column per class, b one entry per class. y holds class numbers 0, 1, ...


def softmax(Z, T=1.0):
    # TODO: divide by the temperature T, subtract the largest score of each ROW (no overflow!),
    # apply the exponential function, and divide by the sum of the row.
    pass


def cross_entropy(y, Z):
    # TODO: the mean of -log(probability of the true class), computed from the scores:
    # log p = z - max - log(sum of e^(z - max))
    pass


def gradient(W, b, X, y, lam=0.0):
    # TODO: error = probabilities, minus 1 at the true class of each row.
    # Return (X^T error / n + lam * W, column means of error).
    pass


def fit(X, y, K, lr=0.5, steps=2000, lam=0.0):
    # TODO: gradient descent from zeros. Return (W, b).
    pass


def predict(W, b, X):
    # TODO: the number of the class with the largest score, for each row
    pass


def confusion(y, pred, K):
    # TODO: a K x K matrix of counts. Row = true class, column = predicted class.
    pass


def top_k_accuracy(y, P, k):
    # TODO: the share of examples whose true class is among the k most probable ones
    pass


rng = np.random.default_rng(0)
order = rng.permutation(150)
train, test = order[:100], order[100:]
mean, std = X[train].mean(axis=0), X[train].std(axis=0)
Z = (X - mean) / std
result = fit(Z[train], y[train], 3)
if result:
    W, b = result
    print("weights (rows: petal length, petal width):")
    print(np.round(W, 2))
    print("test loss:", cross_entropy(y[test], Z[test] @ W + b), " guessing would give", np.log(3))
    pred = predict(W, b, Z[test])
    print("confusion matrix on 50 new flowers:")
    print(confusion(y[test], pred, 3))
    flower = (np.array([[4.9, 1.7]]) - mean) / std
    print("a flower with 4.9 x 1.7 cm:", dict(zip(names, np.round(softmax(flower @ W + b)[0], 2).tolist())))
'''
M1_TESTS = """import numpy as np
_p = softmax(np.log([[6.0, 3.0, 1.0], [1.0, 1.0, 2.0]]))
assert _p is not None, 'softmax returns nothing yet'
assert np.allclose(_p, [[0.6, 0.3, 0.1], [0.25, 0.25, 0.5]]), 'each ROW must add up to 1'
_p = softmax(np.array([[2.0, 1.0, 0.0]]), T=0.5)
assert np.allclose(_p, softmax(np.array([[4.0, 2.0, 0.0]]))), 'divide the scores by the temperature'
with np.errstate(over='raise', invalid='raise'):
    try:
        _p = softmax(np.array([[1000.0, 999.0], [-1000.0, -1000.0]]))
    except FloatingPointError:
        raise AssertionError('overflow: subtract the largest score of each row first')
assert np.allclose(_p, [[1 / (1 + np.exp(-1)), 1 / (1 + np.exp(1))], [0.5, 0.5]])
_l = cross_entropy(np.array([1, 2]), np.log([[6.0, 3.0, 1.0], [1.0, 1.0, 2.0]]))
assert _l is not None, 'cross_entropy returns nothing yet'
assert abs(_l + (np.log(0.3) + np.log(0.5)) / 2) < 1e-12, 'only the probability of the TRUE class counts'
assert abs(cross_entropy(np.array([0]), np.array([[0.0, 900.0]])) - 900) < 1e-9, 'compute the logarithm from the scores, not from rounded probabilities'"""
M2_TESTS = """import numpy as np
_r = np.random.default_rng(0)
_X, _y = _r.normal(size=(20, 3)), _r.integers(0, 4, 20)
_W, _b = _r.normal(size=(3, 4)), _r.normal(size=4)
_g = gradient(_W, _b, _X, _y, lam=0.3)
assert _g is not None, 'gradient returns nothing yet'
assert np.shape(_g[0]) == (3, 4) and np.shape(_g[1]) == (4,)
_J = lambda W, b: cross_entropy(_y, _X @ W + b) + 0.15 * np.sum(W ** 2)
_n = np.zeros((3, 4))
for _i in range(3):
    for _j in range(4):
        _D = np.zeros((3, 4))
        _D[_i, _j] = 1e-5
        _n[_i, _j] = (_J(_W + _D, _b) - _J(_W - _D, _b)) / 2e-5
assert np.allclose(_g[0], _n, atol=1e-7), 'gradient check failed: error = probabilities, minus 1 at the true class'
_m = [(_J(_W, _b + 1e-5 * e) - _J(_W, _b - 1e-5 * e)) / 2e-5 for e in np.eye(4)]
assert np.allclose(_g[1], _m, atol=1e-7), 'the intercepts are not punished'
_f = fit(np.array([[1.0], [2.0]]), np.array([0, 1]), 2, lr=1.0, steps=1)
assert _f is not None, 'fit returns nothing yet'
assert np.allclose(_f[0], [[-0.25, 0.25]]) and np.allclose(_f[1], [0, 0]), 'one step from zeros: all probabilities are 0.5 at first'
_f = fit(_X, _y, 4, lr=0.5, steps=4000, lam=0.1)
assert max(np.abs(_g).max() for _g in gradient(*_f, _X, _y, lam=0.1)) < 1e-6, 'after 4000 steps, the gradient should have vanished'"""
M3_TESTS = """import numpy as np
_W, _b = np.array([[1.0, 0.0, -1.0], [0.0, 2.0, 0.0]]), np.array([0.0, 0.0, 0.5])
_p = predict(_W, _b, np.array([[3.0, 1.0], [1.0, 1.0], [-2.0, 0.0], [0.2, 0.0]]))
assert _p is not None, 'predict returns nothing yet'
assert list(_p) == [0, 1, 2, 2], 'the class with the largest score W^T x + b wins. Do not forget b'
_c = confusion([0, 0, 1, 2, 2, 2], [0, 1, 1, 0, 2, 2], 4)
assert _c is not None, 'confusion returns nothing yet'
assert np.array_equal(_c, [[1, 1, 0, 0], [0, 1, 0, 0], [1, 0, 2, 0], [0, 0, 0, 0]]), 'rows are the truth, columns the predictions. Classes that never occur get zeros'
_P = np.array([[0.5, 0.3, 0.2], [0.1, 0.2, 0.7], [0.4, 0.35, 0.25]])
_t = top_k_accuracy(np.array([0, 2, 2]), _P, 1)
assert _t is not None, 'top_k_accuracy returns nothing yet'
assert abs(_t - 2 / 3) < 1e-12, 'k = 1 is the ordinary accuracy'
assert abs(top_k_accuracy(np.array([1, 2, 2]), _P, 2) - 2 / 3) < 1e-12 and top_k_accuracy(np.array([1, 2, 2]), _P, 3) == 1"""
_ns = {}
_sol = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "06-softmax-multiclass.apply.py"), encoding="utf-8").read()
exec(_sol, _ns)
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)
_demo = run(APPLY_STARTER[:APPLY_STARTER.index("# In all functions")] + _sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("rng = np.random"):])
print(_demo)

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
_S2, _S3 = "4*(x - 2.5)", "(4*(x - 2.5) + 5*(x - 4.9))"
_D = f"(1 + exp({_S2}) + exp({_S3}))"
_at = lambda e: e.replace("(x ", "(l ")

chapter = {
    "id": "lm-softmax",
    "slug": "06-softmax-multiclass",
    "title": "Softmax: More Than Two Classes",
    "glossary": [
        {"term": "softmax", "definition": "Turns a list of scores into probabilities that add up to 1: exponentiate, and divide by the sum."},
        {"term": "multiclass", "definition": "Each example belongs to exactly one of several classes."},
        {"term": "multilabel", "definition": "Each example can have several labels at once, or none."},
        {"term": "one-vs-rest", "definition": "One yes/no classifier for each class: this class, or any other?"},
        {"term": "logits", "definition": "The scores before the softmax. They can be any numbers."},
        {"term": "cross-entropy", "definition": "The loss $-\\ln p$ of the true class, averaged over the examples."},
        {"term": "one-hot vector", "definition": "A list of zeros with a single 1 at the position of the true class."},
        {"term": "temperature", "definition": "A number $T$ by which the scores are divided before the softmax. Small: decided. Large: undecided."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Chai, Coffee or Lassi?",
                 "content": "Meena wants to start preparing the drink before the customer has even ordered. Her niece has three trained yes/no models by now: chai or not, coffee or not, lassi or not.\n\nA man in a suit approaches. The models report: chai 70%, coffee 60%, lassi 20%. \"That makes 150 percent,\" says Meena. \"Will he drink one and a half cups?\"\n\nThe three models know nothing about each other. But the customer chooses exactly **one** drink. If chai becomes more probable, then coffee and lassi must become less so.\n\nWe need *one* model that distributes 100% among all the options. The tool for this is the **softmax**. It's in nearly every classifier with more than two classes, and at the end of every language model."},
                {"id": "u-kinds", "type": "callout",
                 "data": {"variant": "key-idea", "label": "First question: one answer, or several?",
                          "body": "- **[[multiclass]]:** exactly one of $K$ classes is right. One drink, one digit, one species. The probabilities must add up to 1. → Softmax.\n- **[[multilabel]]:** several labels can be true at once, or none. A photo can show a dog *and* a car. → One independent sigmoid for each label (B2.5).\n\nWhoever mixes these up builds a model that can't give the right answer: with a softmax, \"dog\" and \"car\" would have to compete."}},
                {"id": "u-ovr", "type": "callout",
                 "data": {"variant": "definition", "label": "The simple way: one-vs-rest",
                          "body": "With **[[one-vs-rest]]**, you train $K$ separate yes/no models: \"chai or anything else?\", \"coffee or anything else?\" and so on. In the end, the class with the highest score wins.\n\nThat works with every two-class method and often gives good decisions. It has two drawbacks: the numbers don't form a common probability, and each model sees an unbalanced problem (one class against all the others).\n\nA relative is *one-vs-one*: a model for every pair. With 10 classes, that's already 45 models."}},
                {"id": "u-soft", "type": "callout",
                 "data": {"variant": "definition", "label": "Softmax: a fair distribution",
                          "body": "Give each class its own weights and compute a **score** for each: $z_k = \\mathbf{w}_k^T\\mathbf{x} + b_k$. These scores are called **[[logits]]**. Then the **[[softmax]]** turns them into probabilities:\n\n$$p_k = \\frac{e^{z_k}}{\\sum_{j=1}^{K} e^{z_j}}.$$\n\n1. The exponential function makes every score positive.\n2. Dividing by the sum makes everything add up to 1.\n\nThe name: it's a *soft* version of \"take the maximum\". The largest score gets the largest share, but the others keep something too."}},
                {"id": "u-we", "type": "worked-example", "title": "From scores to shares",
                 "data": [
                     {"label": "Scores", "content": "Chai $\\ln 6 \\approx 1.79$, coffee $\\ln 3 \\approx 1.10$ and lassi $0$."},
                     {"label": "Exponentiate", "content": "$e^{z}$ gives 6, 3 and 1. The sum is 10."},
                     {"label": "Divide", "content": "$p = 0.6$, $0.3$ and $0.1$."},
                     {"label": "Check", "content": "$0.6 + 0.3 + 0.1 = 1$ ✓. Chai has the largest score and the largest probability."}],
                 "meta": {"insight": "If a score rises by 1, the share of this class before dividing grows by the factor e ≈ 2.72."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: apply the softmax",
                 "data": {"steps": [
                     {"content": "After the exponential function, three classes have the values 5, 4 and 1."},
                     {"blank": True, "prompt": "The sum is $\\;?$", "format": "numeric", "answer": "10"},
                     {"blank": True, "prompt": "The probability of the first class is $\\;?$", "format": "numeric", "answer": "0.5", "tolerance": 0.001},
                     {"blank": True, "prompt": "The probability of the second class is $\\;?$", "format": "numeric", "answer": "0.4", "tolerance": 0.001}],
                     "explanation": "The model says class 1, but only with 50%. If class 2 is right, the loss is $-\\ln 0.4 \\approx 0.92$."}},
                {"id": "u-viz-one", "type": "visualizer", "title": "One score rises, and everybody feels it",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -5, "max": 6, "label": "score of chai"},
                     "y": {"min": 0, "max": 1.05, "label": "probability"},
                     "params": [{"name": "c", "min": -3, "max": 4, "step": 0.1, "value": 1, "label": "score of coffee"},
                                {"name": "l", "min": -3, "max": 4, "step": 0.1, "value": 0, "label": "score of lassi"},
                                {"name": "z", "min": -5, "max": 6, "step": 0.1, "value": 2, "label": "score of chai"}],
                     "functions": [{"expr": "exp(x)/(exp(x) + exp(c) + exp(l))", "label": "chai", "color": PURPLE},
                                   {"expr": "exp(c)/(exp(x) + exp(c) + exp(l))", "label": "coffee", "color": ORANGE},
                                   {"expr": "exp(l)/(exp(x) + exp(c) + exp(l))", "label": "lassi", "color": BLUE}],
                     "points": [{"x": "z", "y": "exp(z)/(exp(z) + exp(c) + exp(l))", "color": PURPLE}, {"x": "z", "y": "exp(c)/(exp(z) + exp(c) + exp(l))", "color": ORANGE}, {"x": "z", "y": "exp(l)/(exp(z) + exp(c) + exp(l))", "color": BLUE}],
                     "instructions": "Raise the score of chai. Its probability grows along an S-curve, and the other two shrink, although their own scores haven't changed. The ratio of coffee to lassi always stays the same: it only depends on the difference between *their* scores."}}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "The scores are 2, 1 and 0. You add 100 to each of them: 102, 101 and 100. What happens to the probabilities?",
                 "data": {"options": ["They become 100 times larger", "They stay exactly the same", "All of them become 1/3", "The first one becomes nearly 1"],
                          "answer": "They stay exactly the same.",
                          "explanation": "Every $e^{z}$ is multiplied by $e^{100}$, and this factor cancels in the fraction. Only the *differences* between the scores count. Programs use this: they first subtract the largest score, so that no number can overflow."}},
                {"id": "u-two", "type": "callout",
                 "data": {"variant": "theorem", "label": "The sigmoid is a softmax for two",
                          "body": "With two classes and the scores $z$ and $0$, the softmax gives\n\n$$p_1 = \\frac{e^{z}}{e^{z} + 1} = \\frac{1}{1 + e^{-z}} = \\sigma(z).$$\n\nSo logistic regression (B2.5) is the special case $K = 2$. One of the two scores can be fixed at 0, because only the difference counts.\n\nThe same holds for $K$ classes: you can add the same vector to all $\\mathbf{w}_k$ without changing anything. The single weights therefore have no absolute meaning; only their differences *between* classes do. A small ridge penalty picks one of these many equivalent solutions.",
                          "proof": "Divide numerator and denominator by $e^{z}$. For the second part: if every score grows by $\\mathbf{v}^T\\mathbf{x}$, then every $e^{z_k}$ is multiplied by the same factor, which cancels."}},
                {"id": "u-loss", "type": "callout",
                 "data": {"variant": "definition", "label": "Cross-entropy: only the true class counts",
                          "body": "The loss is, as before, the surprise at the right answer:\n\n$$\\ell = -\\ln p_{\\text{true}}.$$\n\nIn the example, the customer orders coffee: $\\ell = -\\ln 0.3 \\approx 1.20$.\n\nWith a **[[one-hot vector]]** $\\mathbf{y} = (0, 1, 0)$, you can also write it as $-\\sum_k y_k\\ln p_k$, the **[[cross-entropy]]** (A5.11). All the terms except that of the true class are 0.\n\nA useful reference: pure guessing with $K$ classes gives $\\ln K$. For $K = 3$, that's $1.10$. If the loss is above this at the *start* of the training, something is wrong with the initial weights."}},
                {"id": "u-grad", "type": "callout",
                 "data": {"variant": "theorem", "label": "The gradient: once again, error times input",
                          "body": "For each class $k$:\n\n$$\\frac{\\partial \\ell}{\\partial \\mathbf{w}_k} = (p_k - y_k)\\,\\mathbf{x}, \\qquad \\frac{\\partial \\ell}{\\partial b_k} = p_k - y_k.$$\n\nIn the example ($p = 0.6, 0.3, 0.1$, and the truth is coffee), the errors are $0.6$, $-0.7$ and $0.1$. So the score of coffee goes up, and the other two go down, the more strongly, the more wrongly confident they were. The errors always add up to 0.\n\nThe loss is convex, as in logistic regression, so gradient descent finds the global minimum.",
                          "proof": "$\\ell = -z_{\\text{true}} + \\ln\\sum_j e^{z_j}$. The derivative of the second part with respect to $z_k$ is $\\frac{e^{z_k}}{\\sum_j e^{z_j}} = p_k$, and that of the first is $-1$ for the true class and otherwise 0. Together: $p_k - y_k$. The chain rule with $z_k = \\mathbf{w}_k^T\\mathbf{x} + b_k$ gives the rest."}},
                {"id": "u-viz-iris", "type": "visualizer", "title": "Three species along one measurement",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0.5, "max": 7, "label": "petal length in cm"},
                     "y": {"min": 0, "max": 1.05, "label": "probability"},
                     "params": [{"name": "l", "min": 0.5, "max": 7, "step": 0.1, "value": 4.7, "label": "petal length"}],
                     "functions": [{"expr": f"1/{_D}", "label": "setosa", "color": BLUE},
                                   {"expr": f"exp({_S2})/{_D}", "label": "versicolor", "color": ORANGE},
                                   {"expr": f"exp({_S3})/{_D}", "label": "virginica", "color": PURPLE}],
                     "points": [{"x": "l", "y": _at(f"1/{_D}"), "color": BLUE}, {"x": "l", "y": _at(f"exp({_S2})/{_D}"), "color": ORANGE}, {"x": "l", "y": _at(f"exp({_S3})/{_D}"), "color": PURPLE}],
                     "instructions": "A softmax model for the famous iris flowers. Move along the petal length: first setosa is certain, then versicolor, then virginica. The borders lie where two curves cross, at $2.5$ and $4.9$ cm. The middle class rises *and* falls again, although each score is only a straight line in $x$. A single sigmoid couldn't do that."}}},
                {"id": "u-border", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Decision regions: pieces with straight edges",
                          "body": "The model chooses the class with the largest score. The border between the classes $j$ and $k$ is where their scores are equal:\n\n$$(\\mathbf{w}_j - \\mathbf{w}_k)^T\\mathbf{x} + (b_j - b_k) = 0.$$\n\nThat's a straight line again. So the plane is divided into regions with straight edges, like slices of a cake that meet at a point. Every region is convex (A6.5): it can't have dents, and a class can't have two separate regions."}},
                {"id": "u-table", "type": "comparison", "title": "Which output for which task?",
                 "data": {"headers": ["Task", "Output", "Loss"],
                          "items": [["An amount", "the score itself", "squared error"],
                                    ["Yes or no", "one sigmoid", "log-loss"],
                                    ["One of $K$ classes", "softmax over $K$ scores", "cross-entropy"],
                                    ["Several labels at once", "$K$ independent sigmoids", "sum of $K$ log-losses"]]}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "After the exponential function, three classes have the values 1, 4 and 5. What is the probability of the third class?",
                          "format": "numeric", "answer": "0.5", "tolerance": 0.001,
                          "explanation": "$\\frac{5}{1 + 4 + 5} = 0.5$."}},
                {"id": "u-temp", "type": "callout",
                 "data": {"variant": "definition", "label": "Temperature: how decided should it be?",
                          "body": "Divide all scores by a number $T > 0$ before the softmax. This is the **[[temperature]]**. For the scores 2, 1, 0:\n\n- $T = 1$: $0.67$, $0.24$, $0.09$.\n- $T = 0.5$ (cold): $0.87$, $0.12$, $0.02$. The favourite takes nearly everything.\n- $T = 5$ (hot): $0.40$, $0.33$, $0.27$. Nearly equal shares.\n\nThe order never changes. For $T \\to 0$, the softmax becomes \"winner takes all\", and for $T \\to \\infty$, everything becomes equally probable. You may know this knob from language models: a low temperature gives predictable texts, and a high one gives surprising ones."}},
                {"id": "u-viz-temp", "type": "visualizer", "title": "Turn the temperature",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0.1, "max": 6, "label": "temperature T"},
                     "y": {"min": 0, "max": 1.05, "label": "probability"},
                     "params": [{"name": "t", "min": 0.1, "max": 6, "step": 0.1, "value": 1, "label": "temperature"}],
                     "functions": [{"expr": "exp(2/x)/(exp(2/x) + exp(1/x) + 1)", "label": "score 2", "color": PURPLE},
                                   {"expr": "exp(1/x)/(exp(2/x) + exp(1/x) + 1)", "label": "score 1", "color": ORANGE},
                                   {"expr": "1/(exp(2/x) + exp(1/x) + 1)", "label": "score 0", "color": BLUE}],
                     "points": [{"x": "t", "y": "exp(2/t)/(exp(2/t) + exp(1/t) + 1)", "color": PURPLE}, {"x": "t", "y": "exp(1/t)/(exp(2/t) + exp(1/t) + 1)", "color": ORANGE}, {"x": "t", "y": "1/(exp(2/t) + exp(1/t) + 1)", "color": BLUE}],
                     "instructions": "On the far left, the class with the score 2 gets everything. To the right, the three curves approach $\\frac13$. They never cross: the temperature changes how confident the model is, but not its ranking."}}},
                {"id": "u-counter", "type": "counterexample", "title": "Very sure about nonsense",
                 "meta": {"misconception": "If the softmax gives 99% for a class, the model knows what it's seeing.",
                          "correction": "The softmax *must* distribute 100% among the known classes. \"None of these\" isn't an option. Show the iris model a petal that is 20 cm long, and it will say \"virginica, 100%\", although no iris looks like that. The further away from the training data, the larger the scores, and the more certain the answer! High confidence only means: this class fits better than the *other* ones. If unknown things can appear, you need a separate check (B5.5)."}},
                {"id": "u-pitfall-double", "type": "pitfall",
                 "meta": {"misconception": "I apply the softmax in my model, and then I pass the result to PyTorch's `CrossEntropyLoss`.",
                          "correction": "This function expects the raw *scores* and applies the softmax itself. If you do it beforehand, it's applied twice. There's no error message, but the probabilities become much too similar, and the training is slow and gets stuck early. Rule: scores go into the loss, and probabilities are only computed for people to read (C3.4)."}},
                {"id": "u-pitfall-num", "type": "pitfall",
                 "meta": {"misconception": "With `np.exp(z) / np.exp(z).sum()`, my softmax is finished.",
                          "correction": "Two traps. First, $e^{1000}$ overflows, and the result is `nan`. Subtract the largest score of each row first, which changes nothing in the result. Second, `.sum()` without an axis adds up the whole table instead of each row. Use `axis=1, keepdims=True`, and check once that every row adds up to 1."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Why the exponential function?",
                 "content": "There are many ways to turn scores into positive numbers that add up to 1. Three reasons speak for the softmax:\n\n**Odds.** The logarithm of the ratio of two probabilities is a difference of scores: $\\ln\\frac{p_j}{p_k} = z_j - z_k$. So the scores are log-odds again, as in B2.5, but for every pair of classes.\n\n**Maximum entropy.** Among all distributions that agree with certain averages in the training data, the softmax model is the one with the largest entropy (A5.11). In other words, it's the one that claims the least beyond the data. Statisticians know it as *multinomial logistic regression*, and physicists as the Boltzmann distribution. That's also where the word \"temperature\" comes from.\n\n**The simple gradient.** The logarithm in the loss and the exponential in the softmax cancel out, and only $p - y$ remains.\n\n**A property that can disturb you.** The ratio $\\frac{p_j}{p_k}$ doesn't depend on which *other* classes there are. Suppose people choose between car and red bus, half and half. Now a blue bus is added, exactly like the red one. In reality, the bus riders would split up: 50, 25, 25. A softmax with fixed scores says 33, 33, 33. If classes are nearly the same thing, this assumption is wrong.\n\n**Many classes.** Language models have 100,000 or more \"classes\", one for each word piece. The softmax over all of them is one of the expensive parts of the computation.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**The end of nearly every classifier.** An image network computes a few thousand features and then does exactly what you've learned here: a linear layer, softmax, cross-entropy. The famous ImageNet models distribute their 100% over 1,000 classes.\n\n**Language models.** \"What's the next word piece?\" is a multiclass question. The model computes a score for each entry of its vocabulary, applies the softmax with a temperature, and draws one at random. Then it starts again (Part D).\n\n**Attention.** Inside a Transformer, the softmax decides how the attention is distributed over the words of a sentence. There, it doesn't choose a class, but mixes information.\n\n**Reinforcement learning.** The softmax turns the estimated value of each action into a probability of trying it. A high temperature means curiosity.\n\n**Evaluation.** With several classes, look at the $K \\times K$ confusion matrix (B1.6): *which* classes are mixed up tells you more than the accuracy. For many classes, people often use the *top-5 accuracy*: is the right class among the five best guesses?"},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "One of several classes: softmax. Several labels at once: independent sigmoids.",
                     "Softmax: exponentiate the scores, and divide by the sum. Only differences between scores matter.",
                     "The sigmoid is the softmax for two classes.",
                     "The loss is −ln of the probability of the true class. Guessing gives ln K.",
                     "The gradient is (p − y) times the input, for each class.",
                     "The borders between classes are straight.",
                     "The temperature changes the confidence, but not the order. High confidence isn't proof of knowledge."],
                     "formulas": ["p_k = \\frac{e^{z_k}}{\\sum_j e^{z_j}}",
                                  "\\ell = -\\ln p_{\\text{true}}",
                                  "\\frac{\\partial \\ell}{\\partial \\mathbf{w}_k} = (p_k - y_k)\\,\\mathbf{x}",
                                  "p_k = \\frac{e^{z_k/T}}{\\sum_j e^{z_j/T}}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Three drinks, one order",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 1, "variable": "total", "answer": "10"},
                                      {"atStep": 3, "variable": "guess", "answer": "0"}]}},
                {"id": "r-code-train", "type": "runnable-code", "title": "Train a softmax classifier without any library",
                 "data": {"code": CODE_TRAIN, "editable": True, "packages": [], "expectedOutput": OUT_TRAIN}},
                {"id": "r-code-temp", "type": "runnable-code", "title": "Cold and hot orders",
                 "data": {"code": CODE_TEMP, "editable": True, "packages": [], "expectedOutput": OUT_TEMP}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["We want to recognise what's in a photo: people, animals, vehicles.",
                                    "A photo can contain several of them at once.",
                                    "We use a softmax over the three classes, because there are more than two.",
                                    "For a photo with a person and a dog, we expect both probabilities to be close to 1."],
                          "errorLine": 2,
                          "explanation": "With a softmax, the probabilities add up to 1, so they can't both be close to 1. This is a multilabel task: use three independent sigmoids."}},
                {"id": "r-matching", "type": "matching", "title": "Match the task to the output",
                 "data": {"left": ["Which digit is this?", "Which topics does this article cover?", "Will it rain tomorrow?", "How many cups will we sell?", "What's the next word?"],
                          "right": ["Softmax over 10 classes", "One sigmoid per topic", "A single sigmoid", "A linear output", "Softmax over the whole vocabulary"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Ask: how many answers can be right at the same time?"}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Softmax in two steps", "back": "Exponentiate every score, and divide by the sum."},
                     {"front": "What happens if you add 5 to all scores?", "back": "Nothing. Only differences count."},
                     {"front": "The loss if the true class has the probability $p$", "back": "$-\\ln p$."},
                     {"front": "The gradient for the score of class $k$", "back": "$p_k - y_k$."},
                     {"front": "The loss of pure guessing with $K$ classes", "back": "$\\ln K$."},
                     {"front": "Low temperature", "back": "The favourite gets nearly everything."},
                     {"front": "Multilabel: softmax or sigmoid?", "back": "Sigmoid, one for each label."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain to Meena why three separate yes/no models can add up to 150%, and how the softmax prevents that.",
                          "minChars": 80,
                          "modelAnswer": "Each of the three models only answers its own question, such as \"chai, yes or no?\", and doesn't know what the others say. So nothing forces their numbers to fit together. The softmax is one common model: it gives each drink a score and then distributes exactly 100% according to these scores. If one drink becomes more probable, the others automatically get less.",
                          "rubric": ["Separate models don't know each other", "Softmax divides by the sum, so the total is 100%", "The classes compete with each other"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "A softmax model with 4 classes starts with all weights at 0. What does it predict, and what is the loss? After some training, the loss is 3.0. What does that tell you?",
                 "solution": "All scores are 0, so every class gets $\\frac14$. The loss is $\\ln 4 \\approx 1.39$. A loss of 3.0 is much *worse* than guessing: the model is confidently wrong ($e^{-3} \\approx 5\\%$ for the true class on average, in the logarithmic sense). Probably the learning rate is too large, or the labels don't match the examples."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "On 300 test images of cats, dogs and foxes, your model has 90% accuracy. The confusion matrix shows: 25 of the 30 errors are foxes taken for dogs. What do you do?",
                 "solution": "The problem lies in one pair, and not in the whole model. Look at these 25 pictures: is there something they have in common, such as an unusual angle, or wrong labels? Then collect more foxes, especially ones that look like dogs, or give foxes more weight in the loss. Also check how many foxes there were in training. General measures like \"a larger model\" come only after that."},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "Two classes have the probabilities 0.6 and 0.2. What is the difference between their scores? And what do the probabilities 0.6 and 0.2 become at a temperature of 0.5, relative to each other?",
                 "solution": "$z_1 - z_2 = \\ln\\frac{0.6}{0.2} = \\ln 3 \\approx 1.10$. At $T = 0.5$, the difference doubles to $2.20$, so the ratio becomes $e^{2.2} = 9$ instead of 3. In general, the ratio is raised to the power $\\frac1T$."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "After the exponential function, three classes have the values 6, 3 and 1. What is the probability of the first?",
                     "answer": "0.6", "tolerance": 0.001, "hint": "Divide by the sum."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "The true class has the probability $0.25$. What is the cross-entropy loss (to 3 decimals)?",
                     "answer": "1.386", "tolerance": 0.002, "hint": "$-\\ln 0.25 = \\ln 4$."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "A softmax classifier has 4 features and 3 classes, with an intercept for each class. How many parameters does it have?",
                     "answer": "15", "tolerance": 0.001, "hint": "Each class has 4 weights and 1 intercept."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "The model gives a *wrong* class the probability $0.7$. What is the error $p_k - y_k$ for this class?",
                     "answer": "0.7", "tolerance": 0.001, "hint": "For a wrong class, $y_k = 0$."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "How many models does one-vs-one need for 10 classes?",
                     "answer": "45", "tolerance": 0.001, "hint": "The number of pairs: $\\frac{10 \\cdot 9}{2}$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `softmax(scores)` for a list. Subtract the largest score first, so that large scores don't cause an overflow. Round to 3 decimals.",
                     "initialCode": "import math\n\ndef softmax(scores):\n    # TODO\n    pass\n\nprint(softmax([2, 1, 0]))\nprint(softmax([1002, 1001, 1000]))",
                     "solution": "import math\n\ndef softmax(scores):\n    top = max(scores)\n    e = [math.exp(z - top) for z in scores]\n    return [round(v / sum(e), 3) for v in e]\n\nprint(softmax([2, 1, 0]))\nprint(softmax([1002, 1001, 1000]))",
                     "expected": "[0.665, 0.245, 0.09]\n[0.665, 0.245, 0.09]",
                     "tests": "assert softmax([2, 1, 0]) == [0.665, 0.245, 0.09]\nassert softmax([1002, 1001, 1000]) == [0.665, 0.245, 0.09], 'subtract the largest score first'\nassert softmax([5, 5]) == [0.5, 0.5]\nassert softmax([-3]) == [1]\nassert softmax([0, 1000]) == [0, 1]",
                     "hints": ["`math.exp(z - top)` is never larger than 1."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `mixups(truth, pred)`: find the most frequent mistake. Return `(true class, predicted class, count)`. With a tie, take the mistake that appears first in the lists. If there are no mistakes, return `None`.",
                     "initialCode": "def mixups(truth, pred):\n    # TODO\n    pass\n\nprint(mixups(['fox', 'dog', 'fox', 'cat', 'fox'], ['dog', 'dog', 'dog', 'dog', 'fox']))",
                     "solution": "def mixups(truth, pred):\n    wrong = [(t, p) for t, p in zip(truth, pred) if t != p]\n    if not wrong:\n        return None\n    worst = max(wrong, key=wrong.count)\n    return (*worst, wrong.count(worst))\n\nprint(mixups(['fox', 'dog', 'fox', 'cat', 'fox'], ['dog', 'dog', 'dog', 'dog', 'fox']))",
                     "expected": "('fox', 'dog', 2)",
                     "tests": "assert mixups(['fox', 'dog', 'fox', 'cat', 'fox'], ['dog', 'dog', 'dog', 'dog', 'fox']) == ('fox', 'dog', 2)\nassert mixups(['a', 'b'], ['b', 'a']) == ('a', 'b', 1), 'a taken for b is another mistake than b taken for a'\nassert mixups(['a'], ['a']) is None\nassert mixups([1, 2, 2], [1, 3, 3]) == (2, 3, 2)",
                     "hints": ["First collect all pairs with `t != p`, and then count."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Why does the score of one class influence the probabilities of all the others in a softmax?",
                     "options": ["Because all classes share the same weights", "Because all are divided by the same sum", "Because the scores are sorted", "It doesn't influence them"], "correctAnswer": 1,
                     "explanation": "If one term of the sum grows, all the other shares get smaller."},
                    {"id": "pcon-2", "question": "You square all probabilities of a softmax and normalise them again. Which temperature does this correspond to?",
                     "options": ["$T = 2$", "$T = 1$", "$T = 0$", "$T = 0.5$"], "correctAnswer": 3,
                     "explanation": "$(e^{z})^2 = e^{2z} = e^{z/0.5}$. The distribution becomes more decided."},
                    {"id": "pcon-3", "question": "Which shape do the borders between the classes have in softmax regression?",
                     "options": ["Straight lines (or planes)", "Circles", "S-curves", "Any shape"], "correctAnswer": 0,
                     "explanation": "Two linear scores are equal along a straight line."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? Select all.",
             "options": ["The softmax probabilities always add up to 1", "Adding the same number to all scores changes the probabilities", "For two classes, the softmax is equivalent to the sigmoid", "The softmax is the right choice if several labels can be true at once", "The cross-entropy only looks at the probability of the true class"],
             "correctAnswer": [0, 2, 4],
             "explanation": "Only differences between scores count, and for several labels, you need independent sigmoids."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "After the exponential function, three classes have the values 2, 5 and 3. What is the probability of the second class?",
             "correctAnswer": "0.5", "tolerance": 0.001,
             "explanation": "$\\frac{5}{10} = 0.5$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "A softmax probability of 99% proves that the example really belongs to one of the known classes.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: the softmax must distribute 100% among the known classes, even if the example is something completely different."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "Four classes all have the score 7. What probability does each one get?",
             "correctAnswer": "0.25", "tolerance": 0.001,
             "explanation": "Equal scores give equal shares, whatever their value."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "What does a very low temperature do to the output of a softmax?",
             "options": ["All classes become equally probable", "The order of the classes changes", "The probabilities no longer add up to 1", "The class with the highest score gets nearly all of the probability"], "correctAnswer": 3,
             "explanation": "Dividing by a small number enlarges the differences between the scores."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "The true class has the probability $0.3$, and the only feature is $x = 10$. What is the derivative of the loss with respect to the weight of the *true* class?",
             "correctAnswer": "-7", "tolerance": 0.001,
             "explanation": "$(p - y)\\,x = (0.3 - 1) \\cdot 10 = -7$. So this weight goes up."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "The \"probabilities\" of each example add up to less than 1. What's wrong?",
             "code": "def softmax(Z):          # Z: examples x classes\n    E = np.exp(Z - Z.max())\n    return E / E.sum()",
             "options": ["`np.exp` must be replaced by `np.log`", "The maximum and the sum are taken over the whole table; use `axis=1, keepdims=True`", "`Z` must be sorted first", "The scores must be positive"], "correctAnswer": 1,
             "explanation": "Without an axis, *all* examples together add up to 1. Each row needs its own sum."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "A classifier with 10 classes has a training loss of $2.30$ after 1,000 steps. What do you conclude?",
             "options": ["Nearly perfect training", "The model overfits", "It's no better than guessing ($\\ln 10 \\approx 2.30$): look for a mistake in the training", "The loss can't be judged"], "correctAnswer": 2,
             "explanation": "Typical causes: a learning rate that's much too small, labels that don't match the examples, or a gradient that never reaches the weights."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps from an example to its loss.",
             "items": ["Divide by the sum of the row", "Compute one score for each class", "Take $-\\ln$ of the probability of the true class", "Subtract the largest score, and exponentiate"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Scores, exponentiate, normalise, loss."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"What is the softmax, how is it trained, and when should you not use it?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["It turns K scores into probabilities by exponentiating and dividing by the sum; only differences between scores count, and for K = 2 it's the sigmoid",
                               "It's trained with the cross-entropy, $-\\ln p$ of the true class, with the gradient $(p - y)\\mathbf{x}$ for each class",
                               "Not for several labels at once (use sigmoids), and its confidence doesn't mean much for examples that belong to none of the classes"],
             "explanation": "Definition, training, limits."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**The iris flowers.** One of the most famous data sets of all: 150 flowers, three species, measured by hand in the 1930s. You classify them using the length and the width of a petal.\n\n1. `softmax` and `cross_entropy`: for whole tables of scores, with a temperature and without overflow.\n2. `gradient` and `fit`: the same three lines as in B2.5, now with a column for each class.\n3. `predict`, `confusion` and `top_k_accuracy`: judge the result on 50 flowers that the model has never seen.\n\nWhich two species does it mix up? The confusion matrix will tell you.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Fair shares", "description": "Softmax and cross-entropy.", "tests": M1_TESTS},
                {"id": "m2", "title": "Training", "description": "Gradient for all classes, and descent.", "tests": M2_TESTS},
                {"id": "m3", "title": "Judge", "description": "Predictions, confusion matrix, top k.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
assert round(math.exp(-3), 2) == 0.05 and round(math.log(10), 2) == 2.30 and round(math.exp(2 * math.log(3))) == 9 and round(math.log(4), 2) == 1.39
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], _q["id"]

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
