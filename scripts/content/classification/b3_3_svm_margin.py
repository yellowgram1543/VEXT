"""
Generates B3.3 "SVM: The Maximum Margin" (topics as in ISLP Ch. 9 and PRML Ch. 7, written in our own words).

Run from the repo root:
    python3 scripts/content/classification/b3_3_svm_margin.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "classification", "chapters", "03-svm-maximum-margin.json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
PTS = [(3, 3), (5, 2), (1, 1), (0, 1)]
f = lambda p: 0.5 * p[0] + 0.5 * p[1] - 2
assert [f(p) for p in PTS] == [1, 1.5, -1, -1.5]
assert round(2 / math.hypot(0.5, 0.5), 2) == 2.83 == round(math.dist((3, 3), (1, 1)), 2)
assert (0.25 * 3 - 0.25 * 1, 0.25 * 3 - 0.25 * 1) == (0.5, 0.5)
assert (3 * 3 + 4 * 4 - 5) / 5 == 4 and 2 / math.hypot(3, 4) == 0.4 and 2 / math.hypot(0.6, 0.8) == 2
assert (10 + 14) / 2 == 12 and 2 / (14 - 10) == 0.5
assert 2 / math.hypot(5, 12) == 2 / 13 and 2 * 1 - 4 + 3 == 1 and 0.5 * 4 - 0.5 * 2 == 1 and 12 / 1000 == 0.012
assert math.isclose(0.2 * 40 - 7, 1) and math.isclose(0.2 * 30 - 7, -1) and (30 + 36) / 2 == 33

# half height of the street (measured vertically) for the line y = m*x + c, written without min()
_A = "(5 - 8*m - 2*c - abs(1 + 2*m))/2"
_D = "(m + 2*c - 2 - abs(m))/2"
_h = f"(({_A}) + ({_D}) - abs(({_A}) - ({_D})))/2"
HALF = f"(({_h}) + abs({_h}))/2"
half = lambda m, c: eval(HALF, {"m": m, "c": c, "abs": abs})
direct = lambda m, c: max(0, min(3 - 3 * m - c, 2 - 5 * m - c, m + c - 1, c - 1))
assert all(abs(half(m / 10, c / 10) - direct(m / 10, c / 10)) < 1e-9 for m in range(-25, 11) for c in range(0, 70, 3))
width = lambda m, c: 2 * direct(m, c) / math.sqrt(1 + m * m)
best = max((width(m / 20, c / 20), m / 20, c / 20) for m in range(-60, 20) for c in range(0, 160))
assert best[1:] == (-1, 4) and round(best[0], 2) == 2.83 and round(width(-0.3, 2.2), 2) == 1.72

# three perfect borders for the four customers: distance of the closest one
_mar = lambda w, b: round(min(abs(w[0] * x + w[1] * y + b) for x, y in PTS) / math.hypot(*w), 2)
assert (_mar((1, 0), -2), _mar((0, 1), -1.5), _mar((1, 1), -4)) == (1, 0.5, 1.41) and round(3 / 2 ** 0.5, 2) == 2.12
assert 1.8 - 2 < 0 < 1.8 + 3 - 4
# walking to the border: w = (3, 4), b = -5, x = (3, 4)
assert 3 * 3 + 4 * 4 - 5 == 20 and 20 / 25 == 0.8 and abs(math.hypot(3 - 0.6, 4 - 0.8) - 4) < 1e-9 and abs(3 * 0.6 + 4 * 0.8 - 5) < 1e-9
# three supporters: coffee (0,0), (4,0), chai (1,3)
assert round(10 ** 0.5, 2) == 3.16 and abs(0.2 * 1 + 0.6 * 3 - 1 - 1) < 1e-9 and abs(0.2 * 4 - 1 + 0.2) < 1e-9 and 2 / (2 / 3) == 3
assert abs(2 / 9 * 1 - 1 / 18 * 4) < 1e-12 and abs(2 / 9 * 3 - 2 / 3) < 1e-12 and abs(1 / 6 + 1 / 18 - 2 / 9) < 1e-12
# the dual with two examples at the distance d: best alpha = 2 / d^2
assert math.dist((3, 3), (1, 1)) ** 2 - 8 < 1e-9 and 2 / 8 == 0.25 and 2 * 0.25 - 0.5 * 0.25 ** 2 * 8 == 0.25 == 0.5 * (0.5 ** 2 + 0.5 ** 2)
assert 0.25 * (3 * 4 + 3 * 2) - 0.25 * (4 + 2) - 2 == 1 == 0.5 * 4 + 0.5 * 2 - 2
# exercises
assert math.isclose(3 * 0.2 * 4 + 0.2 * 2 - 1.8, 1) and math.isclose(0.6 + 0.2 * 5 - 1.8, -0.2) and math.isclose(4 * 2 / 3 - 5 / 3, 1)
assert all(math.isclose(a, b) for a, b in [(0.6 * 4 + 0.8 * 2 - 3, 1), (0.6 * 5 + 0.8 * 3 - 3, 2.4), (1.4 - 3, -1.6), (0.6 * 2 + 0.8 - 3, -1), (0.8 * 4 + 0.4 * 2 - 3, 1), (0.8 * 2 + 0.4 - 3, -1), (0.8 * 5 + 0.4 * 3 - 3, 2.2), (1.2 - 3, -1.8)])
assert round(2 / math.hypot(0.8, 0.4), 2) == 2.24 and (6 * 3 + 8 * 4 - 10) / 10 == 4 and 2 / 16 == 0.125 and 0.5 * (2 * 3 + 0 * 7) - 1 == 2

TRACE_CODE = """points = [(3, 3), (5, 2), (1, 1), (0, 1)]
labels = [1, 1, -1, -1]
scores = [0.5 * x1 + 0.5 * x2 - 2 for x1, x2 in points]
margins = [y * s for y, s in zip(labels, scores)]
smallest = min(margins)
support = [p for p, m in zip(points, margins) if m == smallest]
length = round((0.5 ** 2 + 0.5 ** 2) ** 0.5, 3)
width = round(2 * smallest / length, 2)"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {x: ([list(e) if isinstance(e, tuple) else e for e in c] if isinstance(c, list) else c)
                                          for x, c in ns.items() if x != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[4]["vars"]["smallest"] == 1 and TRACE[7]["vars"]["width"] == 2.83
for step, note in zip(TRACE, [
        "Two chai drinkers and two coffee drinkers.",
        "Chai is +1, and coffee is -1.",
        "The score w·x + b of each point. Its sign is the prediction.",
        "Label times score: positive means \"on the correct side\".",
        "The closest points decide.",
        "The points on the edges of the street: the support vectors.",
        "The length of w.",
        "The width of the street."]):
    step["note"] = note

CODE_ROTATE = """import math

chai = [(3, 3), (5, 2)]
coffee = [(1, 1), (0, 1)]

def street(degrees):                     # w points in this direction
    u = (math.cos(math.radians(degrees)), math.sin(math.radians(degrees)))
    along = lambda p: u[0] * p[0] + u[1] * p[1]
    return min(map(along, chai)) - max(map(along, coffee))

print('direction   width of the street')
for degrees in range(0, 91, 15):
    width = street(degrees)
    print(f'{degrees:>9}   {width:>6.3f}  ' + '#' * round(12 * max(width, 0)))
best = max((street(d / 10), d / 10) for d in range(900))
print('best direction:', best[1], ' width:', round(best[0], 3))"""

CODE_DELETE = """import math, random
random.seed(3)

chai = [(random.gauss(4, 0.8), random.gauss(4, 0.8)) for _ in range(100)]
coffee = [(random.gauss(0, 0.8), random.gauss(0, 0.8)) for _ in range(100)]

def widest(A, B):
    best = None
    for step in range(3600):             # try 3600 directions
        a = math.radians(step / 10)
        low = min(math.cos(a) * x + math.sin(a) * y for x, y in A)
        high = max(math.cos(a) * x + math.sin(a) * y for x, y in B)
        if best is None or low - high > best[0]:
            best = (low - high, step / 10, low, high)
    return best

def show(name, A, B):
    width, angle, low, high = widest(A, B)
    print(f'{name:<28} {len(A) + len(B):>3} points   direction {angle:>5}   width {width:.3f}')
    return angle, low, high

angle, low, high = show('all customers', chai, coffee)
u = (math.cos(math.radians(angle)), math.sin(math.radians(angle)))
near = lambda p, edge: abs(u[0] * p[0] + u[1] * p[1] - edge) < 0.01
A, B = [p for p in chai if near(p, low)], [p for p in coffee if near(p, high)]
show('only those on the edges', A, B)
show('all, but without those', [p for p in chai if p not in A], [p for p in coffee if p not in B])"""

OUT_ROTATE, OUT_DELETE = run(CODE_ROTATE), run(CODE_DELETE)
print(OUT_ROTATE, OUT_DELETE, sep="\n")
assert OUT_ROTATE.split("\n")[-1] == "best direction: 45.0  width: 2.828"
_d = [r.split("direction")[1].split() for r in OUT_DELETE.split("\n")]
assert _d[0] == _d[1] != _d[2]

CODE_PUSH = """chai, coffee = [(1, 3), (2, 6)], [(0, 0), (4, 0), (2, -3)]
dot = lambda p, q: p[0] * q[0] + p[1] * q[1]
push = {p: 0.0 for p in chai + coffee}                    # nobody pushes yet

def weights():
    return tuple(sum(push[p] * p[k] for p in chai) - sum(push[p] * p[k] for p in coffee) for k in (0, 1))

for round_ in range(200):
    for p in chai:
        for q in coffee:                                  # each pair corrects its forces
            gap = dot(weights(), p) - dot(weights(), q)   # should be at least 2: from -1 to +1
            distance2 = sum((a - b) ** 2 for a, b in zip(p, q))
            change = max((2 - gap) / distance2, -push[p], -push[q])      # no negative forces
            push[p] += change
            push[q] += change                             # both sides push equally hard
    if round_ in (0, 1, 199):
        w = weights()
        print(f'after round {round_ + 1:>3}: w = ({abs(w[0]):.3f}, {w[1]:.3f}), width {2 / dot(w, w) ** 0.5:.3f}')

print('forces:', {p: round(a, 3) for p, a in push.items()})"""
OUT_PUSH = run(CODE_PUSH)
print(OUT_PUSH)

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np


def signed_distances(w, b, X, y):
    # TODO: the distance of each row of X to the border w.x + b = 0:
    # positive on the correct side, negative on the wrong one. y contains +1 and -1.
    pass


def street_width(w):
    # TODO: the width of the street between the scores -1 and +1
    pass


def rescale(w, b, X, y):
    # TODO: divide w and b by the same number, so that the smallest y * (w.x + b) is exactly 1.
    # Return (w, b), or None if the border doesn't separate the classes.
    pass


def fit_svm(X, y, tol=1e-8, max_steps=100000):
    # Find the numbers alpha >= 0, one per example, with sum(alpha * y) = 0.
    # In each step, change the two that violate the rules most (this is the idea of the SMO algorithm).
    K = X @ X.T                      # all dot products
    alpha = np.zeros(len(y))
    E = y.astype(float)              # y minus the score without b
    for _ in range(max_steps):
        up = (y == 1) | (alpha > 0)          # examples that may move in the direction +y
        down = (y == -1) | (alpha > 0)       # examples that may move in the direction -y
        # TODO 1: i = the index of the largest E among "up", j = the index of the smallest E among "down"
        # TODO 2: stop (break) if E[i] - E[j] < tol
        # TODO 3: t = (E[i] - E[j]) / (K[i,i] + K[j,j] - 2 K[i,j])
        #         if y[i] is -1: t may be at most alpha[i].  If y[j] is +1: t may be at most alpha[j].
        # TODO 4: alpha[i] += y[i] * t,  alpha[j] -= y[j] * t,  E -= t * (K[i] - K[j])
        return None                          # remove this line when you're done
    # TODO 5: return alpha and b = (E[i] + E[j]) / 2


def weights(alpha, X, y):
    # TODO: w = the sum of alpha_i * y_i * x_i
    pass


def support(alpha, tol=1e-6):
    # TODO: the indices of the support vectors (alpha larger than tol)
    pass


def predict(X_new, X_sv, y_sv, alpha_sv, b):
    # TODO: +1 or -1 for each new row, only with the support vectors and dot products, without computing w.
    # A score of exactly 0 counts as +1.
    pass


def loo_bound(alpha):
    # TODO: the share of support vectors: a limit for the leave-one-out error
    pass


rng = np.random.default_rng(4)
X = np.vstack([rng.normal([5, 5], 1.0, (60, 2)), rng.normal([0, 0], 1.0, (60, 2))])
y = np.repeat([1, -1], 60)
result = fit_svm(X, y)
if result is not None:
    alpha, b = result
    w, sv = weights(alpha, X, y), support(alpha)
    print("w:", w.round(3), " b:", round(b, 3), " width of the street:", round(street_width(w), 3))
    print("support vectors:", sv, "->", len(sv), "of", len(y))
    print("their distances:", signed_distances(w, b, X[sv], y[sv]).round(3))
    alpha2, b2 = fit_svm(X[sv], y[sv])
    print("trained on these only:", weights(alpha2, X[sv], y[sv]).round(3), round(b2, 3))
    new = np.vstack([rng.normal([5, 5], 1.0, (500, 2)), rng.normal([0, 0], 1.0, (500, 2))])
    guess = predict(new, X[sv], y[sv], alpha[sv], b)
    print("accuracy on 1000 new customers:", np.mean(guess == np.repeat([1, -1], 500)))
    print("limit for the leave-one-out error:", round(loo_bound(alpha), 3))
'''
SETUP = """import numpy as np
_X = np.array([[3.0, 3.0], [5.0, 2.0], [1.0, 1.0], [0.0, 1.0]])
_y = np.array([1, 1, -1, -1])
"""
M1_TESTS = SETUP + """_d = signed_distances(np.array([3.0, 4.0]), -5.0, np.array([[3.0, 4.0], [0.0, 0.0], [3.0, 4.0]]), np.array([1, -1, -1]))
assert _d is not None, 'signed_distances returns nothing yet'
assert np.allclose(_d, [4, 1, -4]), 'y * (w.x + b), divided by the length of w'
assert street_width(np.array([3.0, 4.0])) is not None, 'street_width returns nothing yet'
assert abs(street_width(np.array([3.0, 4.0])) - 0.4) < 1e-12, '2 divided by the length of w'
_r = rescale(np.array([2.0, 2.0]), -8.0, _X, _y)
assert _r is not None, 'rescale returns nothing for a border that does separate'
assert np.allclose(_r[0], [0.5, 0.5]) and abs(_r[1] + 2) < 1e-12, 'the closest point must get the score 1 (times its label)'
assert rescale(np.array([1.0, -1.0]), 0.0, _X, _y) is None and rescale(np.array([1.0, 0.0]), -4.0, _X, _y) is None, 'these borders do not separate the classes'"""
M2_TESTS = SETUP + """_r = fit_svm(_X, _y)
assert _r is not None, 'fit_svm returns nothing yet'
_a, _b = _r
assert np.allclose(_a, [0.25, 0, 0.25, 0], atol=1e-6) and abs(_b + 2) < 1e-6, 'only (3, 3) and (1, 1) are support vectors, both with alpha = 0.25; b = -2'
assert weights(_a, _X, _y) is not None, 'weights returns nothing yet'
assert np.allclose(weights(_a, _X, _y), [0.5, 0.5], atol=1e-6)
_g = np.random.default_rng(0)
for _k in range(12):
    _Q = np.vstack([_g.normal(3, 0.7, (20, 3)), _g.normal(-1, 0.7, (15, 3))])
    _z = np.repeat([1, -1], [20, 15])
    if _k % 2:
        _z = -_z
    _a, _b = fit_svm(_Q, _z)
    _w = weights(_a, _Q, _z)
    assert (_a >= -1e-12).all(), 'no alpha may become negative: limit t'
    assert abs(_a @ _z) < 1e-6 and (_z * (_Q @ _w + _b)).min() > 1 - 1e-5, 'every example must have at least the score 1 on its side'
    assert abs(_w @ _w - _a.sum()) < 1e-4 * _a.sum(), 'at the optimum, the squared length of w is the sum of all alpha'"""
M3_TESTS = SETUP + """_s = support(np.array([0.25, 0, 1e-9, 0.3]))
assert _s is not None, 'support returns nothing yet'
assert list(_s) == [0, 3], 'values such as 1e-9 are only rounding errors'
_p = predict(np.array([[4.0, 4.0], [0.0, 0.0], [2.0, 2.0], [0.0, 3.9]]), _X[[0, 2]], _y[[0, 2]], np.array([0.25, 0.25]), -2.0)
assert _p is not None, 'predict returns nothing yet'
assert list(_p) == [1, -1, 1, -1], 'the sum of alpha_i * y_i * (x_i . x_new), plus b. A score of 0 counts as +1'
assert loo_bound(np.array([0.25, 0, 0.25, 0, 0])) is not None, 'loo_bound returns nothing yet'
assert loo_bound(np.array([0.25, 0, 0.25, 0, 0])) == 0.4"""
_ns = {}
_sol = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "03-svm-maximum-margin.apply.py"), encoding="utf-8").read()
exec(_sol, _ns)
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)
_demo = run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("rng = np.random"):])
print(_demo)

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "cl-svm-margin",
    "slug": "03-svm-maximum-margin",
    "title": "SVM: The Maximum Margin",
    "glossary": [
        {"term": "margin", "definition": "The distance from the border to the closest example. The street between the classes is twice as wide."},
        {"term": "support vector machine", "definition": "A classifier that chooses the border with the largest margin. Short: SVM."},
        {"term": "support vectors", "definition": "The examples on the edges of the street. They alone decide where the border is."},
        {"term": "hard margin", "definition": "The strict version: no example may be inside the street or on the wrong side."},
        {"term": "linearly separable", "definition": "Two classes that can be separated perfectly by a straight line (or a flat plane)."},
        {"term": "dual problem", "definition": "The same optimization problem, written with one number per example instead of one per feature."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Where Does the Rope Go?",
                 "content": "On festival days, two queues form in front of the stall: chai on the left, coffee on the right. Meena wants to stretch a rope between them.\n\n\"Anywhere there's a gap,\" says a helper, and puts the rope right next to the last coffee drinker. The man takes a small step to the side, and he's in the wrong queue.\n\n\"No,\" says her niece. \"Imagine a street between the queues, as wide as possible. The rope goes down the middle. Then everyone can move a little, and nothing happens.\"\n\n\"And whom do I have to look at for that?\"\n\n\"Only the ones who stand at the edge of the street. The people at the back don't matter at all.\"\n\nThat's the whole idea of the **support vector machine**: build the widest street, and let only the people at its edge decide."},
                {"id": "u-map", "type": "callout",
                 "data": {"variant": "key-idea", "label": "One picture, much mathematics",
                          "body": "The picture in this chapter is simple: the widest street. The mathematics behind it is among the most beautiful in this course, but it needs time. Five parts:\n\n1. **Which border?** Three perfect ones, compared with a ruler.\n2. **Measuring:** distance, scale, and the width of the street.\n3. **The problem with its fences:** solved by hand, with two and with three supporters.\n4. **The support vectors and the dual:** where the numbers $\\alpha$ come from.\n5. **Limits:** outliers, units, and probabilities.\n\nHave paper and a pencil ready, and draw the points. Part 4 is the hardest one. If it's too much today, take a break before it: the rest of the chapter can be understood without it."}},
                {"id": "u-many", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Part 1: Many borders are perfect. Which one is best?",
                          "body": "If two classes are **[[linearly separable]]**, there are infinitely many straight lines without a single mistake. On the training data, they're all equally good. On new data, they aren't: a border that nearly touches an example will soon be wrong.\n\nSo we ask for more than \"no mistakes\". The **[[margin]]** is the distance from the border to the closest example. The **[[support vector machine]]** (SVM) takes the border with the **largest margin**.\n\nIn one dimension, it's easy: the oldest coffee drinker is 30 and the youngest chai drinker 40. The best border is exactly in the middle, at 35."}},
                {"id": "u-we-three", "type": "worked-example", "title": "Three perfect borders, one ruler",
                 "data": [
                     {"label": "Four customers", "content": "Chai: $(3, 3)$ and $(5, 2)$. Coffee: $(1, 1)$ and $(0, 1)$. Draw them!"},
                     {"label": "Border A: upright", "content": "$x_1 = 2$. Chai is on the right, coffee on the left: no mistakes. The closest ones are $(3, 3)$ and $(1, 1)$, each at the distance $1$."},
                     {"label": "Border B: flat", "content": "$x_2 = 1.5$. No mistakes either. But both coffee drinkers and $(5, 2)$ are only $0.5$ away."},
                     {"label": "Border C: slanted", "content": "$x_1 + x_2 = 4$. The closest ones are $(3, 3)$ and $(1, 1)$ again, but now at the distance $\\frac{2}{\\sqrt 2} \\approx 1.41$. The other two are $2.12$ away."},
                     {"label": "A small step", "content": "The chai drinker at $(3, 3)$ moves to $(1.8, 3)$. Border A now says \"coffee\", which is wrong. Border C: $1.8 + 3 = 4.8 > 4$, still \"chai\"."}],
                 "meta": {"insight": "All three have the training error 0, so the training error can't choose between them. The distance to the closest example can. It tells you how much may change before the first mistake happens."}},
                {"id": "u-viz-street", "type": "visualizer", "title": "Build the widest street",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -1, "max": 6, "label": "x1"},
                     "y": {"min": -1, "max": 6, "label": "x2"},
                     "params": [{"name": "m", "min": -2.5, "max": 1, "step": 0.05, "value": -0.3, "label": "slope of the border"},
                                {"name": "c", "min": 0, "max": 7, "step": 0.05, "value": 2.2, "label": "height of the border"}],
                     "functions": [{"expr": "m*x + c", "label": "border", "color": PURPLE},
                                   {"expr": f"m*x + c + {HALF}", "label": "edges of the street", "color": GREY, "dashed": True},
                                   {"expr": f"m*x + c - {HALF}", "label": "edges of the street", "color": GREY, "dashed": True}],
                     "points": [{"x": "3", "y": "3", "label": "chai", "color": ORANGE}, {"x": "5", "y": "2", "label": "chai", "color": ORANGE},
                                {"x": "1", "y": "1", "label": "coffee", "color": BLUE}, {"x": "0", "y": "1", "label": "coffee", "color": BLUE}],
                     "instructions": "The street grows until it touches the first example. Move the height until it touches one example on each side. Then turn the border with the slope, and correct the height again. The widest street has the slope $-1$ and the height $4$: it's about $2.83$ wide, and only $(3, 3)$ and $(1, 1)$ stand on its edges. If the street disappears, the border is no longer between the classes."}}},
                {"id": "u-dist", "type": "callout",
                 "data": {"variant": "definition", "label": "Part 2: Score, side and distance",
                          "body": "In this chapter, the labels are $y = +1$ and $y = -1$. The border is $\\mathbf{w}^T\\mathbf{x} + b = 0$, as in logistic regression.\n\n- The **score** is $f(\\mathbf{x}) = \\mathbf{w}^T\\mathbf{x} + b$. Its sign is the prediction.\n- $y \\cdot f(\\mathbf{x})$ is positive if the example is on the correct side.\n- The **distance** to the border is (A2):\n\n$$\\frac{\\lvert\\mathbf{w}^T\\mathbf{x} + b\\rvert}{\\lVert\\mathbf{w}\\rVert}.$$\n\nFor $\\mathbf{w} = (3, 4)$, $b = -5$ and $\\mathbf{x} = (3, 4)$: the score is $9 + 16 - 5 = 20$, and the distance $\\frac{20}{5} = 4$."}},
                {"id": "u-we-walk", "type": "worked-example", "title": "Where does the distance formula come from? Walk to the border!",
                 "data": [
                     {"label": "Start", "content": "The border is $3x_1 + 4x_2 - 5 = 0$, and you stand at $(3, 4)$ with the score $20$."},
                     {"label": "Which direction?", "content": "$\\mathbf{w} = (3, 4)$ is perpendicular to the border. So the shortest way is against $\\mathbf{w}$. After $t$ such steps, you're at $(3 - 3t,\\ 4 - 4t)$."},
                     {"label": "How does the score change?", "content": "One step lowers it by $3 \\cdot 3 + 4 \\cdot 4 = 25$, which is $\\lVert\\mathbf{w}\\rVert^2$. So the score is $20 - 25t$."},
                     {"label": "Arrive", "content": "On the border, the score is 0: $20 - 25t = 0$, so $t = 0.8$. You're at $(0.6,\\ 0.8)$. Check: $3 \\cdot 0.6 + 4 \\cdot 0.8 = 5$ ✓."},
                     {"label": "How far was it?", "content": "$0.8$ steps, each of the length $\\lVert\\mathbf{w}\\rVert = 5$. That's $4$."},
                     {"label": "In general", "content": "$t = \\frac{f}{\\lVert\\mathbf{w}\\rVert^2}$, and the way is $t \\cdot \\lVert\\mathbf{w}\\rVert = \\frac{f}{\\lVert\\mathbf{w}\\rVert}$. That's the formula."}],
                 "meta": {"insight": "The score counts in units that depend on $\\mathbf{w}$. Dividing by the length of $\\mathbf{w}$ turns it into an ordinary distance, which you could measure with a ruler."}},
                {"id": "u-qc-dist", "type": "quick-check",
                 "data": {"question": "The border has $\\mathbf{w} = (6, 8)$, $b = -10$. How far is the point $(3, 4)$ from it?",
                          "format": "numeric", "answer": "4", "tolerance": 0.001, "explanation": "The score is $18 + 32 - 10 = 40$, and $\\lVert\\mathbf{w}\\rVert = 10$. It's the same border as in the example, with all the numbers doubled. So the distance must be the same."}},
                {"id": "u-we-scale", "type": "worked-example", "title": "One border, many descriptions",
                 "data": [
                     {"label": "First description", "content": "$\\mathbf{w} = (1, 1)$, $b = -4$. The closest customers get the scores $3 + 3 - 4 = 2$ and $1 + 1 - 4 = -2$."},
                     {"label": "Second description", "content": "Times 10: $\\mathbf{w} = (10, 10)$, $b = -40$. The scores are $20$ and $-20$. But the border $10x_1 + 10x_2 = 40$ is the same line!"},
                     {"label": "Agree on one", "content": "We want the scores $1$ and $-1$ for the closest ones. So divide the first description by 2: $\\mathbf{w} = (0.5, 0.5)$, $b = -2$."},
                     {"label": "The width", "content": "The distance of the closest is now $\\frac{1}{\\lVert\\mathbf{w}\\rVert} = \\frac{1}{\\sqrt{0.5}} \\approx 1.41$. On both sides: $2.83$."}],
                 "meta": {"insight": "It's like a map: you may choose the scale freely, but you have to agree on one before you compare lengths. After this agreement, the only thing that still tells you the width is the length of $\\mathbf{w}$."}},
                {"id": "u-scale", "type": "callout",
                 "data": {"variant": "theorem", "label": "The width of the street is 2 divided by the length of w",
                          "body": "Multiply $\\mathbf{w}$ and $b$ by 10: the border stays exactly the same, only the scores change. So we're free to choose the scale. We choose it so that the closest examples get the scores $+1$ and $-1$.\n\nThen the edges of the street are the lines with the scores $+1$ and $-1$, and its width is\n\n$$\\frac{2}{\\lVert\\mathbf{w}\\rVert}.$$\n\nA wide street means a **small** $\\mathbf{w}$!",
                          "proof": "An example on the edge has the score $\\pm 1$. By the distance formula, it's $\\frac{1}{\\lVert\\mathbf{w}\\rVert}$ away from the border. The street has two such halves."}},
                {"id": "u-prob", "type": "callout",
                 "data": {"variant": "definition", "label": "Part 3: The hard-margin problem",
                          "body": "Making $\\frac{2}{\\lVert\\mathbf{w}\\rVert}$ as large as possible is the same as making $\\lVert\\mathbf{w}\\rVert^2$ as small as possible:\n\n$$\\min_{\\mathbf{w},\\, b}\\; \\tfrac12\\lVert\\mathbf{w}\\rVert^2 \\quad\\text{with}\\quad y_i(\\mathbf{w}^T\\mathbf{x}_i + b) \\ge 1 \\;\\text{ for all } i.$$\n\nIn words: keep $\\mathbf{w}$ short, but every example must be on its side, and outside the street. This strict version is called the **[[hard margin]]**.\n\nIt's a convex problem (A6.5): a bowl with straight fences. So there's exactly one best street, and no danger of a bad local minimum."}},
                {"id": "u-we-fences", "type": "worked-example", "title": "The fences in one dimension",
                 "data": [
                     {"label": "Data", "content": "Coffee at $10$, chai at $14$ and at $20$. There's one weight $w$ and one number $b$."},
                     {"label": "Write down the fences", "content": "$14w + b \\ge 1$ (chai), $20w + b \\ge 1$ (chai), and $10w + b \\le -1$ (coffee)."},
                     {"label": "Combine two of them", "content": "Subtract the coffee fence from the first one: $4w \\ge 2$, so $w \\ge 0.5$. Smaller isn't allowed."},
                     {"label": "Take the smallest", "content": "$w = 0.5$. Then $14 \\cdot 0.5 + b \\ge 1$ gives $b \\ge -6$, and $10 \\cdot 0.5 + b \\le -1$ gives $b \\le -6$. So $b = -6$: no choice left."},
                     {"label": "The third fence", "content": "$20 \\cdot 0.5 - 6 = 4 \\ge 1$. It's fulfilled, with room to spare. This fence isn't touched."},
                     {"label": "Result", "content": "The border is where $0.5x - 6 = 0$, at $x = 12$. The street is $\\frac{2}{0.5} = 4$ wide."}],
                 "meta": {"insight": "Two fences stopped us, and the third one didn't matter. Remember this, because it's the whole secret of the support vectors: only the fences that you touch decide."}},
                {"id": "u-viz-fences", "type": "visualizer", "title": "The same thing seen from above: all possible w and b",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 1.5, "label": "w"}, "y": {"min": -20, "max": 5, "label": "b"},
                     "params": [{"name": "w", "min": 0, "max": 1.5, "step": 0.05, "value": 1, "label": "your w"}, {"name": "b", "min": -20, "max": 5, "step": 0.5, "value": -12, "label": "your b"}],
                     "functions": [{"expr": "1 - 14*x", "label": "fence of the chai drinker at 14 (stay above)", "color": ORANGE}, {"expr": "0 - 1 - 10*x", "label": "fence of the coffee drinker at 10 (stay below)", "color": BLUE},
                                   {"expr": "1 - 20*x", "label": "fence of the chai drinker at 20 (stay above)", "color": GREY, "dashed": True}],
                     "points": [{"x": "w", "y": "b", "label": "your border", "color": PURPLE}, {"x": "0.5", "y": "0-6", "label": "best", "color": GREY}],
                     "instructions": "Each point in this picture is a complete border. The allowed ones lie above both orange and grey, and below blue: that's the wedge that opens to the right. The start ($w = 1$, $b = -12$) is allowed, but the street is only 2 wide. Move as far to the LEFT as possible, because a small $w$ is a wide street. You end in the tip of the wedge, at $w = 0.5$, $b = -6$. The grey fence never gets in your way."}}},
                {"id": "u-we", "type": "worked-example", "title": "Now with two features: the widest street between four customers",
                 "data": [
                     {"label": "Data", "content": "Chai (+1): $(3, 3)$ and $(5, 2)$. Coffee (−1): $(1, 1)$ and $(0, 1)$."},
                     {"label": "Closest pair", "content": "$(3, 3)$ and $(1, 1)$. So we try the direction between them: $\\mathbf{w} = (a, a)$."},
                     {"label": "Conditions", "content": "$6a + b = 1$ and $2a + b = -1$. The difference gives $4a = 2$. So $a = 0.5$ and $b = -2$."},
                     {"label": "Check the others", "content": "$(5, 2)$ gets $1.5$ and $(0, 1)$ gets $-1.5$. Both are outside the street. Good."},
                     {"label": "Width", "content": "$\\frac{2}{\\sqrt{0.25 + 0.25}} \\approx 2.83$. That's exactly the distance between $(3, 3)$ and $(1, 1)$."}],
                 "meta": {"insight": "A street can't be wider than the distance between two examples of different classes. We've reached this limit, so it's the best one."}},
                {"id": "u-we-triple", "type": "worked-example", "title": "When the closest pair isn't enough",
                 "data": [
                     {"label": "Data", "content": "Coffee: $(0, 0)$ and $(4, 0)$. Chai: $(1, 3)$."},
                     {"label": "Try the closest pair", "content": "$(0, 0)$ and $(1, 3)$, with the distance $\\sqrt{10} \\approx 3.16$. The direction is $\\mathbf{w} = a \\cdot (1, 3)$."},
                     {"label": "Two conditions", "content": "At $(0, 0)$: $b = -1$. At $(1, 3)$: $10a + b = 1$, so $a = 0.2$ and $\\mathbf{w} = (0.2,\\ 0.6)$."},
                     {"label": "Check the third one", "content": "$(4, 0)$ gets $0.8 - 1 = -0.2$. It should be at most $-1$. He's standing in the middle of the street! So this isn't allowed."},
                     {"label": "Use all three fences", "content": "Put all three on the edge: $b = -1$, $4w_1 + b = -1$, and $w_1 + 3w_2 + b = 1$."},
                     {"label": "Solve", "content": "From the second one, $w_1 = 0$. Then $3w_2 = 2$, so $w_2 = \\frac23$. The border is $x_2 = 1.5$: a flat line."},
                     {"label": "Width", "content": "$\\frac{2}{2/3} = 3$. A little narrower than $3.16$, because the third customer has pushed the street round."}],
                 "meta": {"insight": "This is how you solve small problems by hand: start with the closest pair, check all the others, and bring in whoever stands in the street. A computer does the same thing more cleverly, with thousands of examples."}},
                {"id": "u-prediction-triple", "type": "prediction-prompt",
                 "content": "In this last example, the coffee drinker at $(4, 0)$ goes home. What happens to the street?",
                 "data": {"options": ["Nothing, he was only one of three", "It turns, and becomes slightly wider", "It becomes narrower", "There's no solution any more"], "answer": "It turns, and becomes slightly wider.",
                          "explanation": "He was a support vector: his fence was touched. Without him, the first attempt is allowed, with the width 3.16. If you remove a fence that you touch, things can only get better."}},
                {"id": "u-viz-slope", "type": "visualizer", "title": "Why a small w means a wide street",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -4, "max": 4, "label": "one feature x"},
                     "y": {"min": -4.4, "max": 4.4, "label": "score"},
                     "params": [{"name": "w", "min": 0.3, "max": 2, "step": 0.05, "value": 1.5, "label": "w"}],
                     "functions": [{"expr": "w*x", "label": "score w x", "color": PURPLE},
                                   {"expr": "1", "label": "score +1", "color": GREY, "dashed": True},
                                   {"expr": "0-1", "label": "score −1", "color": GREY, "dashed": True}],
                     "points": [{"x": "2", "y": "2*w", "label": "chai", "color": ORANGE}, {"x": "0-2", "y": "0-2*w", "label": "coffee", "color": BLUE},
                                {"x": "1/w", "y": "0", "label": "edge", "color": GREY}, {"x": "0-1/w", "y": "0", "label": "edge", "color": GREY}],
                     "instructions": "The closest examples are at $2$ and $-2$. The street reaches from $-\\frac1w$ to $\\frac1w$. Make $w$ smaller: the line becomes flatter, and the street wider. But the chai point must have at least the score 1. The limit is reached at $w = 0.5$, where the edges of the street touch the examples. Go below it, and both examples lie inside the street."}}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: one feature",
                 "data": {"steps": [
                     {"content": "The largest coffee value is 10, and the smallest chai value is 14."},
                     {"blank": True, "prompt": "The best border is at $\\;?$", "format": "numeric", "answer": "12"},
                     {"blank": True, "prompt": "The width of the street is $\\;?$", "format": "numeric", "answer": "4"},
                     {"blank": True, "prompt": "So $w = \\frac{2}{\\text{width}} = \\;?$", "format": "numeric", "answer": "0.5", "tolerance": 0.001}],
                     "explanation": "All the other customers, with values below 10 or above 14, don't matter."}},
                {"id": "u-sv", "type": "callout",
                 "data": {"variant": "theorem", "label": "Part 4: Only the support vectors count",
                          "body": "The best $\\mathbf{w}$ is always a weighted sum of the examples:\n\n$$\\mathbf{w} = \\sum_i \\alpha_i\\, y_i\\, \\mathbf{x}_i \\quad\\text{with}\\quad \\alpha_i \\ge 0.$$\n\nAnd $\\alpha_i$ is **zero** for every example outside the edges of the street! The remaining ones are the **[[support vectors]]**: they \"carry\" the border.\n\nIn our example, $\\alpha = 0.25$ for $(3, 3)$ and for $(1, 1)$, and 0 for the other two: $0.25 \\cdot (3, 3) - 0.25 \\cdot (1, 1) = (0.5, 0.5)$. Correct!\n\nDelete all the other examples and train again: you get exactly the same border.",
                          "proof": "The Lagrange function (A6.4) is $\\frac12\\lVert\\mathbf{w}\\rVert^2 - \\sum_i \\alpha_i\\,(y_i(\\mathbf{w}^T\\mathbf{x}_i + b) - 1)$. Setting the gradient with respect to $\\mathbf{w}$ to zero gives $\\mathbf{w} = \\sum_i \\alpha_i y_i\\mathbf{x}_i$. The derivative with respect to $b$ gives $\\sum_i \\alpha_i y_i = 0$. A fence that isn't touched doesn't push: if $y_i f(\\mathbf{x}_i) > 1$, then $\\alpha_i = 0$."}},
                {"id": "u-we-push", "type": "worked-example", "title": "What do the numbers mean? People pushing a board",
                 "data": [
                     {"label": "The picture", "content": "Imagine the street as a stiff board. Everyone who touches its edge pushes against it with the force $\\alpha$. Chai pushes from one side, coffee from the other."},
                     {"label": "No sliding", "content": "The board is at rest if both sides push equally hard: $\\sum_i \\alpha_i y_i = 0$. In the example with three customers, chai pushes with $\\frac29$, and the two coffee drinkers with $\\frac16$ and $\\frac1{18}$. Together: $\\frac{3}{18} + \\frac{1}{18} = \\frac{4}{18} = \\frac29$ ✓."},
                     {"label": "Check the weights", "content": "$\\mathbf{w} = \\frac29 \\cdot (1, 3) - \\frac16 \\cdot (0, 0) - \\frac1{18} \\cdot (4, 0)$."},
                     {"label": "First component", "content": "$\\frac29 - \\frac{4}{18} = 0$ ✓."},
                     {"label": "Second component", "content": "$\\frac29 \\cdot 3 = \\frac23$ ✓. The same result as before."},
                     {"label": "Who pushes more?", "content": "The coffee drinker at $(0, 0)$ pushes three times as hard as the one at $(4, 0)$. He stands closer to the chai drinker's place, so he carries more of the load."}],
                 "meta": {"insight": "Someone who doesn't touch the board can't push: $\\alpha = 0$. That's why only the people at the edge count."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "You've trained an SVM with 10,000 customers. 14 of them are support vectors. Now one of the *others* moves further away from the border. What happens to the border?",
                 "data": {"options": ["It moves a little towards him", "Nothing at all", "It turns", "The street gets wider"],
                          "answer": "Nothing at all.",
                          "explanation": "His $\\alpha$ is 0 and stays 0. Compare that with logistic regression: there, *every* example pulls at the border, even if only very weakly."}},
                {"id": "u-viz-dual", "type": "visualizer", "title": "The shortest w behind the fence",
                 "data": {"lens": "constraint-plot", "visualizerData": {
                     "objective": "0.5*x^2 + 0.5*y^2", "constraint": "x + y - 1", "range": {"x": [-1, 2], "y": [-1, 2]}, "showGradients": True,
                     "instructions": "The axes are now the two weights $w_1$ and $w_2$. The scores of $(3, 3)$ and $(1, 1)$ must differ by 2, so $2w_1 + 2w_2 = 2$. That's the fence. The circles show $\\frac12\\lVert\\mathbf{w}\\rVert^2$. Slide along the line to the point where a circle just touches it: $\\mathbf{w} = (0.5, 0.5)$. There, the two arrows line up."}}},
                {"id": "u-dual", "type": "callout",
                 "data": {"variant": "key-idea", "label": "A model made only of dot products: the dual problem",
                          "body": "Insert $\\mathbf{w} = \\sum_i \\alpha_i y_i\\mathbf{x}_i$ into the problem, and you get the **[[dual problem]]** (A6.5):\n\n$$\\max_{\\alpha \\ge 0}\\; \\sum_i \\alpha_i - \\tfrac12\\sum_{i,j}\\alpha_i\\alpha_j\\, y_i y_j\\; \\mathbf{x}_i^T\\mathbf{x}_j \\quad\\text{with}\\quad \\sum_i \\alpha_i y_i = 0.$$\n\nThe prediction, too: $f(\\mathbf{x}) = \\sum_i \\alpha_i y_i\\, \\mathbf{x}_i^T\\mathbf{x} + b$.\n\nLook closely: the examples appear *only* in dot products. A dot product measures similarity. What if you simply put another measure of similarity there? That's the famous kernel trick, and the topic of the next chapter."}},
                {"id": "u-we-dual", "type": "worked-example", "title": "Solve the dual with a pencil",
                 "data": [
                     {"label": "Two customers", "content": "$(3, 3)$ is chai, and $(1, 1)$ is coffee. The balance $\\sum_i \\alpha_i y_i = 0$ says $\\alpha_1 = \\alpha_2$. So there's only one unknown number $\\alpha$."},
                     {"label": "The dot products", "content": "$(3,3) \\cdot (3,3) = 18$, $(1,1) \\cdot (1,1) = 2$ and $(3,3) \\cdot (1,1) = 6$."},
                     {"label": "Put them in", "content": "The double sum is $\\alpha^2(18 + 2 - 6 - 6) = 8\\alpha^2$. (The mixed terms get a minus, because $y_1 y_2 = -1$.) By the way, $8$ is the squared distance of the two."},
                     {"label": "Maximize", "content": "$2\\alpha - \\frac12 \\cdot 8\\alpha^2 = 2\\alpha - 4\\alpha^2$. The derivative is $2 - 8\\alpha = 0$, so $\\alpha = 0.25$."},
                     {"label": "Back to the weights", "content": "$\\mathbf{w} = 0.25 \\cdot (3, 3) - 0.25 \\cdot (1, 1) = (0.5,\\ 0.5)$. The same street as before!"},
                     {"label": "Compare the two values", "content": "Dual: $2 \\cdot 0.25 - 4 \\cdot 0.0625 = 0.25$. Original: $\\frac12(0.25 + 0.25) = 0.25$. Exactly equal."}],
                 "meta": {"insight": "Two completely different problems, one searching for the smallest and one for the largest value, meet in the same number. In the first one, you look for weights (one per feature). In the second, you look for forces (one per example)."}},
                {"id": "u-viz-alpha", "type": "visualizer", "title": "The hill of the dual",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 1.2, "label": "α (the same for both customers)"}, "y": {"min": -1, "max": 1.2, "label": "value of the dual"},
                     "params": [{"name": "d", "min": 1.4, "max": 5, "step": 0.1, "value": 2.8, "label": "distance of the two customers"}, {"name": "a", "min": 0, "max": 1.2, "step": 0.01, "value": 0.1, "label": "your α"}],
                     "functions": [{"expr": "2*x - 0.5*x^2*d^2", "label": "dual value", "color": PURPLE}],
                     "points": [{"x": "a", "y": "2*a - 0.5*a^2*d^2", "label": "you", "color": ORANGE}, {"x": "2/d^2", "y": "2/d^2", "label": "best", "color": GREY}],
                     "instructions": "Climb to the top with your $\\alpha$. For the distance $2.8$, it's near $0.25$, as calculated. Now push the two customers closer together: the best $\\alpha$ gets larger. Customers who stand close to each other have to push hard to hold the narrow street. If they're far apart, a light touch is enough."}}},
                {"id": "u-we-predict", "type": "worked-example", "title": "Predict without ever using w",
                 "data": [
                     {"label": "New customer", "content": "She stands at $(4, 2)$. Chai or coffee?"},
                     {"label": "Compare with the first supporter", "content": "$(3, 3) \\cdot (4, 2) = 12 + 6 = 18$. Times $\\alpha y = 0.25$: $4.5$."},
                     {"label": "Compare with the second one", "content": "$(1, 1) \\cdot (4, 2) = 6$. Times $\\alpha y = -0.25$: $-1.5$."},
                     {"label": "Add up", "content": "$4.5 - 1.5 - 2 = 1$. Chai, exactly on the edge of the street."},
                     {"label": "Check with w", "content": "$0.5 \\cdot 4 + 0.5 \\cdot 2 - 2 = 1$ ✓."}],
                 "meta": {"insight": "The model asks its supporters: \"How similar is she to you?\" Each one answers with a dot product, and votes for its own class. In the next chapter, we only change the way in which similarity is measured, and the border becomes a curve."}},
                {"id": "u-qc-alpha", "type": "quick-check",
                 "data": {"question": "Two customers of different classes are the only ones, and they stand at the distance 2. How large is $\\alpha$ for each of them? (The best value is 2 divided by the squared distance.)",
                          "format": "numeric", "answer": "0.5", "tolerance": 0.001, "explanation": "$\\frac{2}{2^2} = 0.5$."}},
                {"id": "u-viz-out", "type": "visualizer", "title": "Part 5: One newcomer changes everything",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 15, "max": 65, "label": "age"},
                     "y": {"min": -4, "max": 4, "label": "score"},
                     "params": [{"name": "a", "min": 32, "max": 60, "step": 1, "value": 60, "label": "age of the new chai drinker"}],
                     "functions": [{"expr": "(2*x - 30 - (a + 50 - abs(a - 50))/2)/((a + 50 - abs(a - 50))/2 - 30)", "label": "score", "color": PURPLE},
                                   {"expr": "1", "label": "edges: +1 and −1", "color": GREY, "dashed": True},
                                   {"expr": "0-1", "label": "edges: +1 and −1", "color": GREY, "dashed": True}],
                     "points": [{"x": "20", "y": "0", "label": "coffee", "color": BLUE}, {"x": "30", "y": "0", "label": "coffee", "color": BLUE},
                                {"x": "50", "y": "0", "label": "chai", "color": ORANGE}, {"x": "57", "y": "0", "label": "chai", "color": ORANGE},
                                {"x": "a", "y": "0", "label": "new", "color": PURPLE}],
                     "instructions": "The border is where the line crosses the axis. Between 50 and 60, the newcomer changes nothing: he isn't a support vector. Now let him get younger than 50. The border follows him, and the line becomes steeper and steeper: the street shrinks from 20 to 2."}}},
                {"id": "u-counter", "type": "counterexample", "title": "One customer can ruin the street",
                 "meta": {"misconception": "Since only a few examples count, an SVM isn't sensitive to outliers.",
                          "correction": "It depends on *where* the outlier is. Far away behind its own class, it does no harm. But right next to the other class, it becomes a support vector and alone dictates the border. In one dimension: coffee up to 30 and chai from 50 on gives the border 40 and a street with the width 20. A single chai drinker aged 32 moves the border to 31 and leaves a street with the width 2. And if someone stands on the wrong side, the hard margin has no solution at all."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "The best border has $\\mathbf{w} = (3, 4)$, and the closest examples have the scores $+1$ and $-1$. How wide is the street?",
                          "format": "numeric", "answer": "0.4", "tolerance": 0.001,
                          "explanation": "$\\frac{2}{\\sqrt{9 + 16}} = \\frac25 = 0.4$."}},
                {"id": "u-table", "type": "comparison", "title": "The same border, another goal",
                 "data": {"headers": ["", "Hard-margin SVM", "Logistic regression"],
                          "items": [["Goal", "the widest street", "good probabilities"],
                                    ["Which examples count?", "only the support vectors", "all, the close ones most"],
                                    ["Output", "a score", "a probability"],
                                    ["Classes overlap", "no solution", "no problem"],
                                    ["Separable classes", "one clear solution", "weights grow without end, unless you regularize"]]}},
                {"id": "u-pitfall-scale", "type": "pitfall",
                 "meta": {"misconception": "An SVM finds its own weights, so I don't have to scale the features.",
                          "correction": "The margin is a *distance*, and distances depend on the units (B3.1). If you measure a length in millimetres instead of metres, its differences get 1,000 times larger, and the widest street turns in this direction. So standardize the features first."}},
                {"id": "u-pitfall-prob", "type": "pitfall",
                 "meta": {"misconception": "A score of 0.8 means a probability of 80%.",
                          "correction": "The score can be any number, also 7 or −12. It only says on which side the example is, and how far away it is, in units of half the street. If you need probabilities, you have to fit a sigmoid to the scores afterwards, with separate data. This is called *Platt scaling*."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Few supporters, little risk",
                 "content": "**A free guarantee.** Do leave-one-out cross-validation (B1.7) in your head. If you leave out an example that *isn't* a support vector, the border doesn't change, and the example is still on its correct side. So only support vectors can cause mistakes:\n\n$$\\text{leave-one-out error} \\le \\frac{\\text{number of support vectors}}{N}.$$\n\n14 support vectors among 10,000 examples: an estimated error of at most 0.14%, without a single additional training run.\n\n**Two convex hulls.** Put a rubber band around each class. The widest street stands exactly on the shortest connection between the two rubber bands. In our example, this connection goes from $(3, 3)$ to $(1, 1)$. That's the geometric meaning of the dual problem.\n\n**How is it solved?** The dual is a quadratic problem with one variable per example. The *SMO* algorithm by John Platt (1998) always changes only two of the $\\alpha_i$ at once. Two, because with only one, $\\sum\\alpha_i y_i = 0$ would be violated. For two variables, there's an exact formula. You'll build a small version of it in the Apply stage.\n\n**Where it comes from.** Vladimir Vapnik and Alexey Chervonenkis had the idea of the largest margin in the 1960s. It only became famous in the 1990s, together with kernels.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**Small data, many features.** Some datasets have a few hundred examples and thousands of features, for example measurements of gene activity. Many perfect borders exist there, and the widest street is a sensible choice.\n\n**Text.** For classifying documents by their words, linear SVMs were among the best methods for a long time. They're still a strong and very fast baseline (`LinearSVC` in scikit-learn).\n\n**On top of a neural network.** You can take the vectors of a trained network as features and separate them with a linear SVM. This often works with only a few examples per class.\n\n**The margin lives on.** Face recognition networks are trained with losses that demand a margin between people, and not only the right answer. The same goes for models that rank search results.\n\n**A way of thinking.** \"Correct\" isn't enough; \"correct with a safety distance\" is better. You'll find this idea again and again."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "Many borders separate the training data perfectly. The SVM takes the one with the largest margin.",
                     "With the scores +1 and −1 on the edges, the street has the width 2 divided by the length of w.",
                     "Widest street = shortest w, while every example stays outside the street.",
                     "Only the support vectors on the edges decide. The others can be deleted.",
                     "Training and prediction need only dot products between examples.",
                     "The hard margin fails when classes overlap, and suffers from outliers near the border.",
                     "Scale the features, and don't read the scores as probabilities."],
                     "formulas": ["\\text{width} = \\frac{2}{\\lVert\\mathbf{w}\\rVert}",
                                  "\\min \\tfrac12\\lVert\\mathbf{w}\\rVert^2",
                                  "y_i(\\mathbf{w}^T\\mathbf{x}_i + b) \\ge 1",
                                  "\\mathbf{w} = \\sum_i \\alpha_i y_i \\mathbf{x}_i"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Measure the street",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 6, "variable": "length", "answer": "0.707"},
                                      {"atStep": 7, "variable": "width", "answer": "2.83"}]}},
                {"id": "r-code-rotate", "type": "runnable-code", "title": "Turn the street",
                 "data": {"code": CODE_ROTATE, "editable": True, "packages": [], "expectedOutput": OUT_ROTATE}},
                {"id": "r-code-delete", "type": "runnable-code", "title": "Send nearly everybody home",
                 "data": {"code": CODE_DELETE, "editable": True, "packages": [], "expectedOutput": OUT_DELETE}},
                {"id": "r-code-push", "type": "runnable-code", "title": "Let the supporters push until everything is balanced",
                 "data": {"code": CODE_PUSH, "editable": True, "packages": [], "expectedOutput": OUT_PUSH}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["A border separates two classes. We multiply $\\mathbf{w}$ and $b$ by 10.",
                                    "The border $\\mathbf{w}^T\\mathbf{x} + b = 0$ stays the same.",
                                    "All the scores are now 10 times as large, so every example is 10 times as far from the border.",
                                    "In this way, we can make the margin as large as we like."],
                          "errorLine": 2,
                          "explanation": "The *score* grows, but not the *distance*. It's the score divided by $\\lVert\\mathbf{w}\\rVert$, and that has also grown by the factor 10. That's exactly why we have to fix the scale."}},
                {"id": "r-matching", "type": "matching", "title": "Match the expression to its meaning",
                 "data": {"left": ["$y_i f(\\mathbf{x}_i) = 1$", "$y_i f(\\mathbf{x}_i) > 1$", "$0 < y_i f(\\mathbf{x}_i) < 1$", "$y_i f(\\mathbf{x}_i) < 0$", "$f(\\mathbf{x}) = 0$"],
                          "right": ["On the edge: a possible support vector", "Safely outside the street: $\\alpha_i = 0$", "Correct side, but inside the street", "Wrong side", "Exactly on the border"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "The hard margin allows only the first two for the training examples."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "What does an SVM maximize?", "back": "The margin: the distance from the border to the closest examples."},
                     {"front": "Width of the street", "back": "$\\frac{2}{\\lVert\\mathbf{w}\\rVert}$"},
                     {"front": "What are support vectors?", "back": "The examples on the edges of the street, with $\\alpha_i > 0$."},
                     {"front": "What happens if you delete all the other examples?", "back": "Nothing. The border stays the same."},
                     {"front": "When does the hard margin have no solution?", "back": "When the classes aren't linearly separable."},
                     {"front": "Why is there only one best street?", "back": "The problem is convex, and the squared length of $\\mathbf{w}$ has a unique minimum."},
                     {"front": "What do training and prediction need from the examples?", "back": "Only their dot products."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain to Meena why the rope should go in the middle of the widest street, and why she doesn't have to look at most of the people for that.",
                          "minChars": 80,
                          "modelAnswer": "In the middle of the widest street, the rope is as far as possible from the closest people on both sides. So a small step, or a new person who stands a little differently, won't end up in the wrong queue. The width of the street is limited only by the people at its edge. Everybody further back could move or leave, and the street would stay exactly the same.",
                          "rubric": ["The largest distance to both sides", "Small changes and new examples do no harm", "Only the closest people limit the street"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Coffee drinkers are 18, 22 and 30 years old, and chai drinkers 40, 52 and 60. Find the border, the width of the street, $w$, $b$ and the support vectors. What changes if a 36-year-old chai drinker joins?",
                 "solution": "The closest pair is 30 and 40: border 35, width 10, $w = \\frac{2}{10} = 0.2$ and $b = -0.2 \\cdot 35 = -7$. Check: $0.2 \\cdot 40 - 7 = 1$ and $0.2 \\cdot 30 - 7 = -1$. The support vectors are 30 and 40. With the 36-year-old, the pair is 30 and 36: border 33, width 6, $w = \\frac13$ and $b = -11$. Now 30 and 36 are the support vectors, and 40 no longer matters."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "Your hard-margin SVM has 480 support vectors for 500 examples. The training accuracy is 100%. Would you use this model?",
                 "solution": "Rather not. If nearly all the examples are needed to hold the border, the model has learned them more or less by heart. The leave-one-out bound only promises an error of at most 96%, so it says nothing. Typical reasons: far too many features for so few examples, or classes that really overlap. Remedies: a soft margin (next chapter), fewer features, more data. Judge the model with a validation set."},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "Show that the widest street can never be wider than the distance between the two closest examples of different classes. When does it reach this width?",
                 "solution": "One of the two examples is on the one side of the street, the other one on the other. So the straight line between them has to cross the whole street, and is at least as long as the street is wide. Both are equal if the street is perpendicular to the connection, and all the other examples fit outside it. That's the case in our worked example. Otherwise, a third example stands in the way: the street has to turn, and becomes narrower."},
                {"id": "r-p4", "iconName": "calculator",
                 "instruction": "Find the widest street completely by hand. Coffee: $(1, 1)$ and $(1, 5)$. Chai: $(4, 2)$. Start with the closest pair, check the third customer, and correct if necessary. Who are the support vectors, and how wide is the street?",
                 "solution": "**Closest pair:** $(1, 1)$ and $(4, 2)$, with the distance $\\sqrt{10}$. So $\\mathbf{w} = a \\cdot (3, 1)$.\n\n**Conditions:** $(4, 2)$: $14a + b = 1$. $(1, 1)$: $4a + b = -1$. The difference gives $10a = 2$, so $a = 0.2$ and $b = -1.8$.\n\n**Check $(1, 5)$:** $0.6 + 1 - 1.8 = -0.2$. That's inside the street, so it's not allowed.\n\n**All three on the edge:** $w_1 + w_2 + b = -1$ and $w_1 + 5w_2 + b = -1$ give $4w_2 = 0$, so $w_2 = 0$. Then $4w_1 + b = 1$ and $w_1 + b = -1$ give $w_1 = \\frac23$ and $b = -\\frac53$.\n\n**Result:** the border is upright, at $x_1 = 2.5$. The street is $3$ wide, and all three are support vectors."},
                {"id": "r-p5", "iconName": "help",
                 "instruction": "A colleague claims to have found the widest street: $\\mathbf{w} = (0.6,\\ 0.8)$, $b = -3$. The data: chai $(4, 2)$ and $(5, 3)$, coffee $(1, 1)$ and $(2, 1)$. Is his border allowed? How wide is his street? Is it really the widest one?",
                 "solution": "**Allowed?** The scores: $(4, 2)$ gets $2.4 + 1.6 - 3 = 1$, $(5, 3)$ gets $2.4$, $(1, 1)$ gets $-1.6$, and $(2, 1)$ gets $-1$. All the fences are kept, and two customers stand exactly on the edge. It looks perfect.\n\n**Width:** $\\lVert\\mathbf{w}\\rVert = \\sqrt{0.36 + 0.64} = 1$, so $2$.\n\n**The widest?** The closest pair $(4, 2)$ and $(2, 1)$ is $\\sqrt 5 \\approx 2.24$ apart. So there might be a better one. Try the direction $(2, 1)$: $10a + b = 1$ and $5a + b = -1$ give $a = 0.4$, $b = -3$, so $\\mathbf{w} = (0.8,\\ 0.4)$. The others: $(5, 3)$ gets $2.2$ and $(1, 1)$ gets $-1.8$. Allowed! The width is $2.24$. So his street wasn't the widest one. Touching both edges isn't enough: the direction has to be right, too."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "How wide is the street for $\\mathbf{w} = (5, 12)$? (3 decimals)",
                     "answer": "0.154", "tolerance": 0.001, "hint": "The length of $\\mathbf{w}$ is 13."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "$\\mathbf{w} = (2, -1)$ and $b = 3$. What is the score of $\\mathbf{x} = (1, 4)$?",
                     "answer": "1", "tolerance": 0.001, "hint": "$2 \\cdot 1 - 1 \\cdot 4 + 3$"},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "The support vectors are $(4, 1)$ with $y = +1$ and $(2, 1)$ with $y = -1$, both with $\\alpha = 0.5$. What is $w_1$?",
                     "answer": "1", "tolerance": 0.001, "hint": "$w_1 = 0.5 \\cdot 4 - 0.5 \\cdot 2$"},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "One feature, border at 0. The closest examples are at $4$ (class $+1$) and $-4$ (class $-1$). What is the smallest $w$ allowed?",
                     "answer": "0.25", "tolerance": 0.001, "hint": "$w \\cdot 4 \\ge 1$"},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "An SVM has 12 support vectors for 1,000 examples. What is the highest possible leave-one-out error, in percent?",
                     "answer": "1.2", "tolerance": 0.001, "hint": "Only support vectors can cause mistakes."},
                    {"id": "pm-6", "type": "math-numerical",
                     "question": "Someone describes a border with $\\mathbf{w} = (6, 8)$, and the closest examples have the scores $+5$ and $-5$. How wide is the street?",
                     "answer": "1", "tolerance": 0.001, "hint": "The scores aren't $\\pm 1$ here! Each side is $\\frac{5}{\\lVert\\mathbf{w}\\rVert}$ wide."},
                    {"id": "pm-7", "type": "math-numerical",
                     "question": "Coffee at 6, chai at 8. Which $b$ belongs to the widest street? (First find $w$.)",
                     "answer": "-7", "tolerance": 0.001, "hint": "$w = \\frac{2}{8 - 6} = 1$, and $8w + b = 1$."},
                    {"id": "pm-8", "type": "math-numerical",
                     "question": "The only two examples, of different classes, are 4 apart. How large is $\\alpha$ for each of them?",
                     "answer": "0.125", "tolerance": 0.001, "hint": "$\\frac{2}{4^2}$"},
                    {"id": "pm-9", "type": "math-numerical",
                     "question": "The supporters are $(2, 0)$ with $y = +1$ and $(0, 0)$ with $y = -1$, both with $\\alpha = 0.5$, and $b = -1$. What's the score of $(3, 7)$? Use only dot products.",
                     "answer": "2", "tolerance": 0.001, "hint": "$0.5 \\cdot 6 - 0.5 \\cdot 0 - 1$"},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `border_1d(low, high)`: `low` and `high` are lists with the values of two separable classes, and all values in `low` are smaller. Return `(border, width, w)` of the widest street.",
                     "initialCode": "def border_1d(low, high):\n    # TODO\n    pass\n\nprint(border_1d([18, 22, 30], [40, 52, 60]))",
                     "solution": "def border_1d(low, high):\n    a, b = max(low), min(high)\n    return (a + b) / 2, b - a, 2 / (b - a)\n\nprint(border_1d([18, 22, 30], [40, 52, 60]))",
                     "expected": "(35.0, 10, 0.2)",
                     "tests": "assert border_1d([18, 22, 30], [40, 52, 60]) == (35, 10, 0.2)\nassert border_1d([5, -1], [7, 6]) == (5.5, 1, 2), 'the lists need not be sorted'\nassert border_1d([0], [4]) == (2, 4, 0.5)",
                     "hints": ["Only the largest value of `low` and the smallest one of `high` count."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `on_edge(points, labels, w, b)`: the list of all points on the edges of the street, where $y \\cdot (\\mathbf{w}^T\\mathbf{x} + b)$ is 1 (allow a rounding error of $10^{-9}$).",
                     "initialCode": "def on_edge(points, labels, w, b):\n    # TODO\n    pass\n\nprint(on_edge([(3, 3), (5, 2), (1, 1), (0, 1)], [1, 1, -1, -1], (0.5, 0.5), -2))",
                     "solution": "def on_edge(points, labels, w, b):\n    result = []\n    for p, y in zip(points, labels):\n        score = sum(wi * pi for wi, pi in zip(w, p)) + b\n        if abs(y * score - 1) < 1e-9:\n            result.append(p)\n    return result\n\nprint(on_edge([(3, 3), (5, 2), (1, 1), (0, 1)], [1, 1, -1, -1], (0.5, 0.5), -2))",
                     "expected": "[(3, 3), (1, 1)]",
                     "tests": "_p = [(3, 3), (5, 2), (1, 1), (0, 1)]\nassert on_edge(_p, [1, 1, -1, -1], (0.5, 0.5), -2) == [(3, 3), (1, 1)]\nassert on_edge(_p, [-1, 1, -1, -1], (0.5, 0.5), -2) == [(1, 1)], 'the score +1 with the label -1 is on the wrong side'\nassert on_edge([(1, 0, 0)], [1], (0.1, 5, 5), 0.9) == [(1, 0, 0)], 'any number of features, and small rounding errors'",
                     "hints": ["Multiply the score by the label before you compare."]},
                    {"id": "pc-3", "type": "code-completion",
                     "instruction": "Write `street_between(p, q)`: the widest street if there's only one example `p` of the class +1 and one example `q` of the class -1. Return `(w, b)`, where `w` is a list, all rounded to 3 decimals. (The direction is `p - q`, and the scores must be +1 and -1.)",
                     "initialCode": "def street_between(p, q):\n    # TODO\n    pass\n\nprint(street_between((3, 3), (1, 1)))",
                     "solution": "def street_between(p, q):\n    d = [a - b for a, b in zip(p, q)]\n    length2 = sum(v * v for v in d)\n    w = [2 * v / length2 for v in d]\n    b = 1 - sum(wi * pi for wi, pi in zip(w, p))\n    return [round(v, 3) for v in w], round(b, 3)\n\nprint(street_between((3, 3), (1, 1)))",
                     "expected": "([0.5, 0.5], -2.0)",
                     "tests": "_w, _b = street_between((3, 3), (1, 1))\nassert list(_w) == [0.5, 0.5] and _b == -2\n_w, _b = street_between((1, 3), (0, 0))\nassert list(_w) == [0.2, 0.6] and _b == -1, 'the first attempt from the example with three customers'\n_w, _b = street_between((8,), (6,))\nassert list(_w) == [1] and _b == -7, 'one feature must work, too'\n_w, _b = street_between((0, 0, 0), (0, 0, 4))\nassert list(_w) == [0, 0, -0.5] and _b == 1",
                     "hints": ["Set `w = a * (p - q)`. The scores differ by 2, so `a` times the squared length of `p - q` is 2.", "Then find `b` from the score +1 of `p`."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Which training examples influence the border of a hard-margin SVM?",
                     "options": ["All, equally", "All, with a weight that depends on the distance", "Only the ones on the edges of the street", "Only the ones furthest away"], "correctAnswer": 2,
                     "explanation": "All the others have $\\alpha_i = 0$."},
                    {"id": "pcon-2", "question": "Why do we minimize $\\frac12\\lVert\\mathbf{w}\\rVert^2$?",
                     "options": ["Because a short $\\mathbf{w}$ means a wide street", "To make the scores as large as possible", "To remove useless features completely", "Because the training error is then smaller"], "correctAnswer": 0,
                     "explanation": "The width is $\\frac{2}{\\lVert\\mathbf{w}\\rVert}$. The square and the $\\frac12$ only make the derivative nicer."},
                    {"id": "pcon-3", "question": "The two classes overlap a little. What does the hard-margin SVM do?",
                     "options": ["It ignores the examples that are wrong", "It has no solution, because the conditions contradict each other", "It draws a curved border", "It returns the border with the fewest mistakes"], "correctAnswer": 1,
                     "explanation": "No straight line fulfils all the conditions. The soft margin solves this."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements about the hard-margin SVM are true? Select all.",
             "options": ["It chooses the widest street between the classes", "Its score is a probability", "Only the support vectors determine the border", "A long $\\mathbf{w}$ means a wide street", "Its optimization problem is convex"],
             "correctAnswer": [0, 2, 4],
             "explanation": "The score is a distance in units of half the street, and a *short* $\\mathbf{w}$ means a wide street."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "The border is $3x_1 + 4x_2 - 5 = 0$. How far is the point $(3, 4)$ from it?",
             "correctAnswer": "4", "tolerance": 0.001,
             "explanation": "$\\frac{9 + 16 - 5}{5} = 4$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "If you delete an example that isn't a support vector and train again, the border moves a little.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: it stays exactly the same."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "The widest street has $\\mathbf{w} = (0.6, 0.8)$. How wide is it?",
             "correctAnswer": "2", "tolerance": 0.001,
             "explanation": "$\\lVert\\mathbf{w}\\rVert = 1$, so $\\frac21 = 2$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "Two borders both separate the training data perfectly. Why does the SVM prefer the one with the larger margin?",
             "options": ["It needs less memory", "It has the smaller training error", "It uses more examples", "Small deviations in new data are less likely to end up on the wrong side"], "correctAnswer": 3,
             "explanation": "The training error is 0 for both. The safety distance helps with new data."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "One feature: the largest value of class A is 30, and the smallest one of class B is 40. Where is the border of the SVM?",
             "correctAnswer": "35", "tolerance": 0.001,
             "explanation": "Exactly in the middle."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This code should find the support vectors, but it returns nearly all the examples. Why?",
             "code": "alpha, b = fit_svm(X, y)\nsv = np.flatnonzero(alpha != 0)",
             "options": ["`alpha` must be sorted first", "Because of rounding errors, many values are tiny, but not exactly 0; compare with a small limit such as 1e-6", "Support vectors have `alpha == 0`", "`flatnonzero` only works with integers"], "correctAnswer": 1,
             "explanation": "`alpha > 1e-6` instead of `!= 0`. Never compare computed decimal numbers exactly."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "After adding a single new example, the border of your hard-margin SVM has moved a lot, and the street is very narrow. What's the most probable reason?",
             "options": ["The new example is far behind its own class", "There are too many examples now", "The new example is very close to the other class: an outlier, or a wrong label", "The features were scaled"], "correctAnswer": 2,
             "explanation": "It has become a support vector. Look at it, and consider a soft margin."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps with an SVM.",
             "items": ["Keep only the support vectors", "Standardize the features", "Predict with the sign of the score", "Solve the optimization problem for all the $\\alpha_i$"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Scale, solve, throw away what's not needed, predict."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"What does a support vector machine optimize, and what are support vectors?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Among all separating borders, it takes the one with the largest margin: minimize half the squared length of w, with y(w·x + b) ≥ 1 for all examples",
                               "Support vectors are the examples on the edges of the street, with alpha > 0; they alone determine the border",
                               "The hard margin needs separable classes and is sensitive to outliers near the border, which leads to the soft margin"],
             "explanation": "Goal, support vectors, limits."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Who holds the rope?** Train a support vector machine from scratch, and find the few customers who decide everything.\n\n1. `signed_distances`, `street_width` and `rescale`: measure a street.\n2. `fit_svm` and `weights`: find the widest one. The steps of the algorithm are given in the comments: it always changes two of the $\\alpha_i$ together.\n3. `support`, `predict` and `loo_bound`: throw away everybody who isn't needed, and predict with the rest.\n\nThen compare: the program trains a second time, only with the support vectors. Do you get the same border? In your own projects, `SVC(kernel='linear', C=1e6)` from scikit-learn does the same job; its support vectors are in `support_`.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Measure a street", "description": "Distances, width and the right scale.", "tests": M1_TESTS},
                {"id": "m2", "title": "Build the widest street", "description": "Two alphas at a time.", "tests": M2_TESTS},
                {"id": "m3", "title": "Keep only the supporters", "description": "Predict with a handful of examples.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], _q["id"]

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
