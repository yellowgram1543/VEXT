"""
Generates B3.4 "Soft Margin and Kernels" (topics as in ISLP Ch. 9 and PRML Ch. 6-7, written in our own words).

Run from the repo root:
    python3 scripts/content/classification/b3_4_soft_kernels.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "classification", "chapters", "04-soft-margin-and-kernels.json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
close = math.isclose
hinge = lambda m: max(0.0, 1 - m)
assert [round(hinge(m), 9) for m in (1.5, 1, 0.3, -1)] == [0, 0, 0.7, 2]
# worked example: coffee up to 30, chai at 32 (outlier) and from 50
strict, relaxed = lambda C: 0.5 * 1**2, lambda C: 0.5 * 0.1**2 + C * hinge(0.1 * 32 - 4)
assert close(hinge(0.1 * 32 - 4), 1.8) and close(relaxed(0.1), 0.185) and close(relaxed(1), 1.805) and strict(1) == 0.5
assert [0.1 * v - 4 for v in (30, 50)] == [-1, 1] and [v - 31 for v in (30, 32)] == [-1, 1]
assert 0.5 * 21 - 10 == 0.5 and hinge(0.5) == 0.5 and 0.5 * 0.5**2 + 2 * 0.5 == 1.125
phi = lambda x: (x[0] ** 2, math.sqrt(2) * x[0] * x[1], x[1] ** 2)
dot = lambda a, b: sum(p * q for p, q in zip(a, b))
assert dot((1, 2), (3, 1)) ** 2 == 25 and close(dot(phi((1, 2)), phi((3, 1))), 25)
assert close(phi((1, 2))[1] * phi((3, 1))[1], 12)
assert math.comb(103, 3) == 176851
assert round(math.exp(-0.5 * 4), 2) == 0.14 and round(math.exp(-0.5 * 1), 2) == 0.61
assert dot((1, 2), (2, 1)) ** 2 == 16 and round(math.exp(-1), 3) == 0.368 and 0.5 * 2 + 2 * 1.5 == 4
assert (dot((1, 2), (2, 0)) + 1) ** 2 == 9

# four chai drinkers and one street (w = 0.5, b = -10)
assert [(0.5 * a - 10, hinge(0.5 * a - 10)) for a in (26, 22, 21, 17)] == [(3, 0), (1, 0), (0.5, 0.5), (-1.5, 2.5)]
# the best compromise for coffee at 30, chai at 32 and 50: w = 2C between 0.1 and 1
_cost = lambda w, C: 0.5 * w * w + C * hinge(32 * w - 1 - 30 * w)
assert close(_cost(0.5, 0.25), 0.375) and close(_cost(0.1, 0.25), 0.455) and _cost(1, 0.25) == 0.5
assert all(min(range(100, 1001), key=lambda i: _cost(i / 1000, C)) == round(1000 * 2 * C) for C in (0.05, 0.1, 0.25, 0.4, 0.5))
_full = lambda w, b, C: 0.5 * w * w + C * (sum(hinge(-(w * v + b)) for v in (18, 22, 25, 30)) + sum(hinge(w * v + b) for v in (32, 50, 53, 57, 60)))
assert min(_full(w / 100, b / 50, 0.25) for w in range(1, 120) for b in range(-2000, 100)) > 0.375 - 1e-9      # no other border is cheaper
# exercise: coffee at 10, chai at 14 and 30, C = 0.05
_c2 = lambda w: 0.5 * w * w + 0.05 * hinge(4 * w - 1)
assert min(range(100, 501), key=lambda i: _c2(i / 1000)) == 200 and close(_c2(0.2), 0.08) and close(_c2(0.5), 0.125) and close(_c2(0.1), 0.085)
# one step of training with the hinge loss
assert close(1 - (0.4 - 0.5), 1.1) and close(1 - 0.1 * 1.1, 0.89)
# lifting: coffee -1, 0, 1 and chai -2, 2
assert (1 + 4) / 2 == 2.5 and round(2.5 ** 0.5, 2) == 1.58 and close(2 / 3 * 4 - 5 / 3, 1) and close(2 / 3 - 5 / 3, -1)
# four corners with the squared dot product
_C, _Y = [(1, 1), (-1, -1), (1, -1), (-1, 1)], [1, 1, -1, -1]
_K = lambda a, b: dot(a, b) ** 2
_f = lambda x: sum(y * _K(p, x) for p, y in zip(_C, _Y)) / 8
assert [[_K(a, b) for b in _C] for a in _C] == [[4, 4, 0, 0], [4, 4, 0, 0], [0, 0, 4, 4], [0, 0, 4, 4]]
assert [_f(p) for p in _C] == [1, 1, -1, -1] and [_K(p, (2, 1)) for p in _C] == [9, 9, 1, 1] and _f((2, 1)) == 2 and _f((-1, 3)) == -3
# RBF by hand: chai at 1, coffee at 3
_r = lambda x, g_: (math.exp(-g_ * (x - 1) ** 2), math.exp(-g_ * (x - 3) ** 2))
assert [round(v, 2) for v in _r(1.5, 0.5)] == [0.88, 0.32] and round(_r(1.5, 0.5)[0] - _r(1.5, 0.5)[1], 2) == 0.56 and [round(v, 2) for v in _r(1.5, 10)] == [0.08, 0]
assert round(1 + 1 + 1 / 2 + 1 / 6 + 1 / 24, 2) == 2.71 and round(1 - math.exp(-2), 3) == 0.865

# a real grid: moons with a lot of noise, 5-fold cross-validation
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.svm import SVC
_XX, _yy = make_moons(200, noise=0.3, random_state=3)
GRID = {}
for _cc in (0.1, 1, 10, 100):
    for _gg in (0.01, 0.1, 1, 10, 100):
        _cv = cross_validate(SVC(C=_cc, gamma=_gg), _XX, _yy, cv=StratifiedKFold(5, shuffle=True, random_state=0), return_train_score=True)
        GRID[_cc, _gg] = (round(100 * float(np.mean(_cv["train_score"]))), round(100 * float(np.mean(_cv["test_score"]))))
assert GRID[100, 100] == (100, 81) and GRID[1, 1] == GRID[1, 10] == (95, 94) and GRID[0.1, 0.01] == (79, 81) and GRID[1, 100] == (99, 82) and GRID[10, 0.01] == (86, 85)
assert max(v for _, v in GRID.values()) == 94 and GRID[100, 0.1] == (92, 88) and GRID[100, 10] == (98, 86)

TRACE_CODE = """margins = [2.0, 1.0, 0.4, -0.5]
slack = [round(max(0, 1 - m), 1) for m in margins]
total = sum(slack)
wrong = sum(m < 0 for m in margins)
w_squared = 4
C = 1
cost = 0.5 * w_squared + C * total
C = 10
cost = 0.5 * w_squared + C * total"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {x: (list(c) if isinstance(c, list) else c) for x, c in ns.items() if x != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[2]["vars"]["total"] == 2.1 and TRACE[6]["vars"]["cost"] == 4.1 and TRACE[8]["vars"]["cost"] == 23
for step, note in zip(TRACE, [
        "Label times score of four examples: outside, on the edge, inside the street, on the wrong side.",
        "How much is each one missing to reach 1?",
        "The sum of all violations.",
        "Only one of them is really classified wrongly.",
        "The squared length of w.",
        "C is the price of one unit of violation.",
        "Street plus violations.",
        "The same border, but violations are now ten times as expensive.",
        "Now nearly the whole cost comes from the violations. The model will look for another border."]):
    step["note"] = note

CODE_C = """coffee, chai = [18, 22, 25, 30], [32, 50, 53, 57, 60]     # one chai drinker is only 32

def cost(w, border, C):
    slack = sum(max(0, 1 + w * (x - border)) for x in coffee)
    slack += sum(max(0, 1 - w * (x - border)) for x in chai)
    return 0.5 * w * w + C * slack, slack

print('    C   border   width of the street   total violation')
for C in [0.001, 0.01, 0.1, 1, 10]:
    # try all borders and widths: slow, but easy to understand
    best = min((cost(2 / width, border / 2, C) + (border / 2, width)
                for border in range(50, 111) for width in range(1, 61)))
    print(f'{C:>5}   {best[2]:>6}   {best[3]:>19}   {best[1]:>15.2f}')"""

CODE_TRICK = """import math, random
random.seed(0)

def lift(x):                              # all products of two features
    return [a * b for a in x for b in x]

def dot(a, b):
    return sum(p * q for p, q in zip(a, b))

print('features   lifted features   dot product after lifting   (x . z) squared')
for d in [2, 10, 100, 500]:
    x = [random.gauss(0, 1) for _ in range(d)]
    z = [random.gauss(0, 1) for _ in range(d)]
    print(f'{d:>8}   {d * d:>15}   {dot(lift(x), lift(z)):>26.6f}   {dot(x, z) ** 2:>15.6f}')"""

OUT_C, OUT_TRICK = run(CODE_C), run(CODE_TRICK)
print(OUT_C, OUT_TRICK, sep="\n")
_c = [[float(v) for v in r.split()] for r in OUT_C.split("\n")[1:]]
assert [r[2] for r in _c] == sorted((r[2] for r in _c), reverse=True) and _c[-1][1:] == [31, 2, 0]

CODE_CORNERS = """corners = [(1, 1), (-1, -1), (1, -1), (-1, 1)]
labels = [1, 1, -1, -1]                                   # chai, chai, coffee, coffee
dot = lambda p, q: sum(a * b for a, b in zip(p, q))
kernels = {'linear': dot, 'squared': lambda p, q: dot(p, q) ** 2}

for name, K in kernels.items():
    print(name)
    for p in corners:
        print('  ', p, [K(p, q) for q in corners])        # how similar is p to everybody?
    score = lambda x: sum(y * K(p, x) for p, y in zip(corners, labels)) / 8
    print('   scores of the corners:', [score(p) for p in corners])
    print('   score of (2, 1):', score((2, 1)), '  of (-1, 3):', score((-1, 3)))"""
OUT_CORNERS = run(CODE_CORNERS)
print(OUT_CORNERS)

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np


def linear_kernel(A, B):
    # TODO: the dot product of every row of A with every row of B
    pass


def poly_kernel(A, B, degree=3):
    # TODO: (dot product + 1) to the power of degree
    pass


def rbf_kernel(A, B, gamma=1.0):
    # TODO: exp(-gamma * squared distance) for every row of A with every row of B
    pass


def slack(y, scores):
    # TODO: how much each example is missing to reach y * score = 1 (0 if it isn't missing anything)
    pass


def fit_svm(K, y, C, tol=1e-3, max_steps=20000):
    # As in B3.3, but every alpha must stay between 0 and C. K holds the kernel values of the training data.
    alpha = np.zeros(len(y))
    E = y.astype(float)
    tiny = 1e-9 * C
    for _ in range(max_steps):
        room, some = alpha < C - tiny, alpha > tiny      # can alpha still grow? can it shrink?
        up = np.where(y == 1, room, some)
        down = np.where(y == 1, some, room)
        i = np.argmax(np.where(up, E, -np.inf))
        j = np.argmin(np.where(down, E, np.inf))
        if E[i] - E[j] < tol:
            break
        t = (E[i] - E[j]) / max(K[i, i] + K[j, j] - 2 * K[i, j], 1e-12)
        # TODO 1: limit t, because alpha[i] changes by y[i] * t and alpha[j] by -y[j] * t:
        #   y[i] = +1: alpha[i] grows, by at most C - alpha[i].   y[i] = -1: it shrinks, by at most alpha[i].
        #   y[j] = +1: alpha[j] shrinks, by at most alpha[j].     y[j] = -1: it grows, by at most C - alpha[j].
        # TODO 2: change alpha[i] and alpha[j], and then E -= t * (K[i] - K[j])
        return None                                      # remove this line when you're done
    return alpha, (E[i] + E[j]) / 2


def scores(K_new, y, alpha, b):
    # TODO: K_new has one row per new example and one column per training example.
    # score = sum of alpha_i * y_i * kernel value, plus b
    pass


def accuracy(K_new, y, alpha, b, y_new):
    # TODO: the share of new examples with the correct sign (a score of 0 counts as +1)
    pass


def best_setting(X, y, X_val, y_val, gammas, Cs):
    # TODO: train an RBF SVM for every gamma (outer loop) and every C (inner loop).
    # Return (gamma, C, validation accuracy) of the best one. With a tie, take the first.
    pass


def moons(n, rng, noise=0.2):
    a, y = rng.uniform(0, np.pi, n), rng.choice([1, -1], n)
    X = np.where((y == 1)[:, None], np.column_stack([np.cos(a), np.sin(a)]), np.column_stack([1 - np.cos(a), 0.5 - np.sin(a)]))
    return X + rng.normal(0, noise, (n, 2)), y


rng = np.random.default_rng(0)
(X, y), (X_val, y_val), (X_test, y_test) = moons(150, rng), moons(300, rng), moons(1000, rng)
kernels = {"linear": linear_kernel, "polynomial, degree 3": poly_kernel,
           "RBF, gamma 0.01": lambda A, B: rbf_kernel(A, B, 0.01), "RBF, gamma 1": lambda A, B: rbf_kernel(A, B, 1),
           "RBF, gamma 100": lambda A, B: rbf_kernel(A, B, 100)}
if linear_kernel(X, X) is not None and fit_svm(linear_kernel(X, X), y, 1.0) is not None:
    for name, kernel in kernels.items():
        alpha, b = fit_svm(kernel(X, X), y, 1.0)
        train, test = accuracy(kernel(X, X), y, alpha, b, y), accuracy(kernel(X_test, X), y, alpha, b, y_test)
        print(f"{name:<21} training {train:.3f}   test {test:.3f}   support vectors {np.sum(alpha > 1e-6)}")
    g, C, a = best_setting(X, y, X_val, y_val, [0.1, 1, 10], [0.1, 1, 10])
    alpha, b = fit_svm(rbf_kernel(X, X, g), y, C)
    print("best setting: gamma", g, " C", C, " -> test", round(accuracy(rbf_kernel(X_test, X, g), y, alpha, b, y_test), 3))
'''
M1_TESTS = """import numpy as np
_A, _B = np.array([[1.0, 2.0], [0.0, 1.0]]), np.array([[3.0, 1.0], [1.0, 2.0], [0.0, 0.0]])
assert linear_kernel(_A, _B) is not None, 'linear_kernel returns nothing yet'
assert np.allclose(linear_kernel(_A, _B), [[5, 5, 0], [1, 2, 0]]), 'rows: A, columns: B'
assert poly_kernel(_A, _B) is not None, 'poly_kernel returns nothing yet'
assert np.allclose(poly_kernel(_A, _B, 2), [[36, 36, 1], [4, 9, 1]]) and np.allclose(poly_kernel(_A, _B)[0], [216, 216, 1]), 'add 1 first, then take the power'
assert rbf_kernel(_A, _B) is not None, 'rbf_kernel returns nothing yet'
assert np.allclose(rbf_kernel(_A, _B, 0.5), np.exp([[-2.5, 0, -2.5], [-4.5, -1, -0.5]])), 'use the squared distance, without a root'
assert slack(np.array([1, 1, 1, -1, -1]), np.array([1.5, 1, 0.3, 1, -0.4])) is not None, 'slack returns nothing yet'
assert np.allclose(slack(np.array([1, 1, 1, -1, -1]), np.array([1.5, 1, 0.3, 1, -0.4])), [0, 0, 0.7, 2, 0.6])"""
M2_TESTS = """import numpy as np
_x = np.array([[30.0], [20.0], [32.0], [50.0], [57.0]])
_y = np.array([-1, -1, 1, 1, 1])
_r = fit_svm(_x @ _x.T, _y, 1000.0, tol=1e-6)
assert _r is not None, 'fit_svm returns nothing yet'
_a, _b = _r
assert scores(_x @ _x.T, _y, _a, _b) is not None, 'scores returns nothing yet'
assert abs((_a * _y) @ _x[:, 0] - 1) < 1e-3 and abs(_b + 31) < 1e-2, 'with a large C, the border must be at 31, as with a hard margin'
_r = np.random.default_rng(0)
for _k in range(12):
    _X, _z = _r.normal(size=(40, 2)), _r.choice([1, -1], 40)
    _C = [0.3, 2.0, 20.0][_k % 3]
    _K = np.exp(-((_X[:, None] - _X[None]) ** 2).sum(axis=2)) if _k % 2 else _X @ _X.T
    _a, _b = fit_svm(_K, _z, _C, tol=1e-5)
    assert _a.min() > -1e-9 and _a.max() < _C + 1e-9, 'every alpha must stay between 0 and C'
    assert abs(_a @ _z) < 1e-6
    _m = _z * scores(_K, _z, _a, _b)
    assert (_m[_a < _C - 1e-6] > 1 - 1e-3).all(), 'only examples with alpha = C may be inside the street'
    assert (_m[_a > 1e-6] < 1 + 1e-3).all(), 'examples outside the street must have alpha = 0'"""
M3_TESTS = """import numpy as np
_K = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
_t = (np.array([1, -1]), np.array([2.0, 1.0]), -0.5)
assert accuracy(_K, *_t, np.array([1, -1, 1])) is not None, 'accuracy returns nothing yet'
assert accuracy(_K, *_t, np.array([1, -1, 1])) == 1, 'the scores are 1.5, -1.5 and 0. A score of 0 counts as +1'
assert accuracy(_K, *_t, np.array([1, 1, -1])) == 1 / 3
_r = np.random.default_rng(3)
_X, _V = _r.uniform(-2, 2, (80, 2)), _r.uniform(-2, 2, (200, 2))
_f = lambda X: np.where((X ** 2).sum(axis=1) < 1.6, 1, -1)
_b = best_setting(_X, _f(_X), _V, _f(_V), [200, 0.5, 0.001], [0.01, 5])
assert _b is not None, 'best_setting returns nothing yet'
assert _b[:2] == (0.5, 5) and _b[2] > 0.9, 'a circle needs a medium gamma, and here a large C. Judge on the validation data'
assert abs(_b[2] - accuracy(rbf_kernel(_V, _X, 0.5), _f(_X), *fit_svm(rbf_kernel(_X, _X, 0.5), _f(_X), 5), _f(_V))) < 0.011
_u = best_setting(_X, _f(_X), _V[:1] * 0 + 50, np.array([-1]), [200, 100], [1, 2])
assert _u[:2] == (200, 1), 'with a tie, take the first setting'"""
_ns = {}
_sol = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "04-soft-margin-and-kernels.apply.py"), encoding="utf-8").read()
exec(_sol, _ns)
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)
_demo = run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("def moons"):])
print(_demo)

HILLS = "exp(0-g*(x-1)^2) + exp(0-g*(x-2)^2) - exp(0-g*(x-4)^2) - exp(0-g*(x-5)^2) + exp(0-g*(x-7.5)^2)"

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "cl-svm-soft-kernels",
    "slug": "04-soft-margin-and-kernels",
    "title": "Soft Margin and Kernels",
    "glossary": [
        {"term": "soft margin", "definition": "A margin that allows some examples inside the street or on the wrong side, but makes them pay for it."},
        {"term": "slack", "definition": "How much an example is missing to reach the edge of the street on its own side."},
        {"term": "hinge loss", "definition": "$\\max(0, 1 - y f(\\mathbf{x}))$: zero outside the street, and then growing in a straight line."},
        {"term": "C", "definition": "The price of violations. A large value means a strict model, and a small one a relaxed model."},
        {"term": "kernel", "definition": "A function that gives the dot product of two examples after a transformation, without carrying it out."},
        {"term": "RBF kernel", "definition": "A similarity that is 1 for equal examples and falls to 0 with the distance."},
        {"term": "gamma", "definition": "How fast the similarity of the RBF kernel falls. Large: only very close examples count."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "The Rope That Doesn't Fit",
                 "content": "The festival goes on, and Meena's rope has two problems.\n\nFirst problem: an old man drinks chai, but stands with his coffee friends. \"With him, there's no street at all!\" complains the helper.\n\n\"Then let him stand there,\" says Meena. \"One person on the wrong side is cheaper than no street.\"\n\nSecond problem: in the evening, all the coffee drinkers crowd around the fan in the middle of the square. The chai drinkers stand around them. No straight rope can separate a middle from its surroundings.\n\nHer niece thinks for a moment. Then she asks the coffee drinkers to climb onto the small stage in the middle. \"Now they're *higher*. And we can separate high from low with a flat cloth.\"\n\nThe first idea is the **soft margin**. The second is the **kernel trick**. Together, they turned the support vector machine from a nice theory into one of the most successful methods of its time."},
                {"id": "u-map", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Two big ideas, five parts",
                          "body": "This chapter contains two ideas that have nothing to do with each other at first: *allowing mistakes* and *bending the border*. We take them one after the other:\n\n1. **The soft margin:** what does a violation cost, and what's the best compromise?\n2. **The hinge loss:** the same thing seen as a loss, with one training step by hand.\n3. **Lifting:** why another dimension makes a curved border straight.\n4. **The kernel trick:** first with four points and a table, then with the RBF kernel.\n5. **Tuning:** reading a real grid of C and gamma.\n\nYou can make a complete break after part 2. Parts 3 and 4 build on the dot products from B3.3: if they've faded, read \"Predict without ever using w\" there once more."}},
                {"id": "u-soft", "type": "callout",
                 "data": {"variant": "definition", "label": "Part 1: Violations are allowed, but they cost",
                          "body": "The hard margin (B3.3) demands $y_i f(\\mathbf{x}_i) \\ge 1$ from everybody. The **[[soft margin]]** allows exceptions. The **[[slack]]** $\\xi_i$ (\"xi\") says how much an example is missing:\n\n- $\\xi = 0$: outside the street, everything's fine.\n- $0 < \\xi \\le 1$: inside the street, but still on the correct side.\n- $\\xi > 1$: on the wrong side.\n\nThe new problem:\n\n$$\\min\\; \\tfrac12\\lVert\\mathbf{w}\\rVert^2 + C\\sum_i \\xi_i.$$\n\nThe first part wants a wide street, and the second few violations. The number **[[C]]** decides how expensive a violation is."}},
                {"id": "u-we-slack", "type": "worked-example", "title": "Four chai drinkers and their slack",
                 "data": [
                     {"label": "The street", "content": "$w = 0.5$ and $b = -10$. The border is at 20, and the edges are at 18 and 22. Chai belongs to the right, from 22 on."},
                     {"label": "Age 26", "content": "The score is $13 - 10 = 3$. That's more than 1, so nothing is missing: $\\xi = 0$."},
                     {"label": "Age 22", "content": "The score is exactly $1$. He's standing on the edge: $\\xi = 0$."},
                     {"label": "Age 21", "content": "The score is $0.5$. Correct side, but inside the street. He's missing $0.5$, so $\\xi = 0.5$."},
                     {"label": "Age 17", "content": "The score is $-1.5$. Wrong side! He's missing $1 - (-1.5) = 2.5$, so $\\xi = 2.5$."},
                     {"label": "With a ruler", "content": "Half a street is 2 years here. At 21, he's 1 year in front of his edge: half of that. At 17, he's 5 years in front of it: $\\frac52 = 2.5$ halves."}],
                 "meta": {"insight": "Slack is a distance, measured from the *own* edge and counted in half streets. After one half you're on the border, and after two halves on the other edge."}},
                {"id": "u-qc-slack", "type": "quick-check",
                 "data": {"question": "The same street ($w = 0.5$, $b = -10$). A chai drinker is 18. What is his slack?",
                          "format": "numeric", "answer": "2", "tolerance": 0.001, "explanation": "The score is $-1$, so $1 - (-1) = 2$. He stands exactly on the edge of the coffee side: two half streets away from his own edge."}},
                {"id": "u-we", "type": "worked-example", "title": "Is one stubborn customer worth a narrow street?",
                 "data": [
                     {"label": "Data", "content": "Coffee drinkers are up to 30 years old, chai drinkers from 50. But one chai drinker is 32."},
                     {"label": "Strict", "content": "Border 31, width 2, so $w = 1$. No violation. Cost: $\\frac12 \\cdot 1^2 = 0.5$."},
                     {"label": "Relaxed", "content": "Border 40, width 20, so $w = 0.1$ and $b = -4$. The 32-year-old gets the score $-0.8$. His slack is $1.8$. Cost: $0.005 + 1.8\\,C$."},
                     {"label": "Expensive violations", "content": "For $C = 1$, the relaxed border costs $1.805$. The strict one wins."},
                     {"label": "Cheap violations", "content": "For $C = 0.1$, it costs only $0.185$. The wide street wins, and the 32-year-old counts as an exception."}],
                 "meta": {"insight": "C decides how much the model believes a single unusual example. We've only compared two borders here. The best one can also lie between them, as you'll see in the code."}},
                {"id": "u-we-best", "type": "worked-example", "title": "And what's really the best border?",
                 "data": [
                     {"label": "All the borders in between", "content": "The street begins at the coffee drinker aged 30. We let $w$ be anything between $0.1$ (wide) and $1$ (narrow)."},
                     {"label": "Coffee on the edge", "content": "$30w + b = -1$, so $b = -1 - 30w$."},
                     {"label": "The 32-year-old", "content": "His score is $32w + b = 2w - 1$. So his slack is $1 - (2w - 1) = 2 - 2w$."},
                     {"label": "The cost", "content": "$\\frac12 w^2 + C(2 - 2w)$. One unknown number, and a parabola."},
                     {"label": "Find the lowest point", "content": "The derivative is $w - 2C$. It's 0 for $w = 2C$. That's the answer, for every C!"},
                     {"label": "Try C = 0.25", "content": "$w = 0.5$: a street of width 4, with the border at 32. The cost is $0.125 + 0.25 \\cdot 1 = 0.375$. That's cheaper than strict ($0.5$) and relaxed ($0.455$)."}],
                 "meta": {"insight": "C is like a volume knob, and not a switch. From $C = 0.5$ on, the model follows the stubborn customer completely. Below $0.05$, it treats him as an exception. In between, it gives in a little."}},
                {"id": "u-viz-cost", "type": "visualizer", "title": "Turn up the price of a violation",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0.1, "max": 1, "label": "w (left: wide street, right: narrow street)"}, "y": {"min": 0, "max": 1.2, "label": "cost"},
                     "params": [{"name": "c", "min": 0.05, "max": 0.5, "step": 0.01, "value": 0.25, "label": "price C"}, {"name": "w", "min": 0.1, "max": 1, "step": 0.01, "value": 0.2, "label": "your w"}],
                     "functions": [{"expr": "0.5*x^2", "label": "price of a narrow street", "color": BLUE, "dashed": True}, {"expr": "c*(2 - 2*x)", "label": "price of the violation", "color": ORANGE, "dashed": True}, {"expr": "0.5*x^2 + c*(2 - 2*x)", "label": "total", "color": PURPLE}],
                     "points": [{"x": "w", "y": "0.5*w^2 + c*(2 - 2*w)", "label": "you", "color": PURPLE}, {"x": "2*c", "y": "2*c - 2*c^2", "label": "best", "color": GREY}],
                     "instructions": "Blue rises and orange falls: two forces against each other, as with bias and variance (B1.3). Bring your point to the lowest place. Then raise C: the best point moves to the right, and the street becomes narrower. At $C = 0.5$, it reaches the strict border."}}},
                {"id": "u-hinge", "type": "callout",
                 "data": {"variant": "theorem", "label": "Part 2: An SVM is a linear model with another loss",
                          "body": "The slack can be written in one formula, the **[[hinge loss]]**:\n\n$$\\xi = \\max(0,\\; 1 - y f(\\mathbf{x})).$$\n\nSo the whole SVM is: *hinge loss plus an L2 penalty*. Logistic regression with ridge (B2.4, B2.5) is: *cross-entropy plus an L2 penalty*. The two are close relatives!\n\nThe difference: the hinge loss is exactly 0 as soon as an example is safely on its side. That's why only a few examples count. Note that $\\lambda$ and $C$ work in opposite directions: a large $C$ means *little* regularization."}},
                {"id": "u-viz-hinge", "type": "visualizer", "title": "Three ways to punish a mistake",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -3, "max": 3, "label": "label times score"},
                     "y": {"min": 0, "max": 4, "label": "loss"},
                     "params": [{"name": "m", "min": -3, "max": 3, "step": 0.1, "value": 0.3, "label": "one example"}],
                     "functions": [{"expr": "(1 - x + abs(1 - x))/2", "label": "hinge loss (SVM)", "color": PURPLE},
                                   {"expr": "log(1 + exp(0-x))", "label": "logistic regression", "color": ORANGE},
                                   {"expr": "(1 - x/abs(x))/2", "label": "only counting mistakes", "color": GREY, "dashed": True}],
                     "points": [{"x": "m", "y": "(1 - m + abs(1 - m))/2", "label": "hinge", "color": PURPLE}, {"x": "m", "y": "log(1 + exp(0-m))", "label": "logistic", "color": ORANGE}],
                     "instructions": "Move the example. Right of 1, the hinge loss is exactly 0: the example no longer has any influence. The logistic loss never becomes quite 0. Between 0 and 1, the example is correct, but it still costs something, because it's inside the street. To the left, both grow in nearly the same way."}}},
                {"id": "u-we-step", "type": "worked-example", "title": "One training step with the hinge loss",
                 "data": [
                     {"label": "The start", "content": "One feature, $w = 1$, $b = 0$ (which we leave alone), $C = 1$ and the learning rate $0.1$. Three customers."},
                     {"label": "Customer A", "content": "$x = 3$, $y = +1$. The score is $3$, safely outside the street. The loss is 0, and it stays 0 if $w$ changes a little. So he doesn't pull at all."},
                     {"label": "Customer B", "content": "$x = 0.4$, $y = +1$. The score $0.4$ is below 1. Loss: $1 - 0.4w$. He'd like a larger $w$, and pulls with the force $y \\cdot x = 0.4$."},
                     {"label": "Customer C", "content": "$x = 0.5$, $y = -1$. He's on the wrong side: $yf = -0.5$. He pulls with $y \\cdot x = -0.5$, so towards a smaller $w$."},
                     {"label": "The penalty", "content": "$\\frac12 w^2$ has the derivative $w = 1$. It always pulls towards 0."},
                     {"label": "Everything together", "content": "The gradient is $w - C(0.4 - 0.5) = 1 + 0.1 = 1.1$. The step: $1 - 0.1 \\cdot 1.1 = 0.89$."}],
                 "meta": {"insight": "Compare this with logistic regression (B2.5): there, everybody pulls with $p - y$, a little even when they're right. Here, there are only two states: pull with full force, or don't pull at all. That's the reason why most examples don't matter in the end."}},
                {"id": "u-prediction-far", "type": "prediction-prompt",
                 "content": "Customer C moves even further to the wrong side, from the loss 1.5 to the loss 15. How much stronger does he pull through the hinge loss, if his $x$ grows accordingly?",
                 "data": {"options": ["With the square: 100 times", "In proportion to $x$, no more than that", "Not at all, he's now an outlier", "Infinitely"], "answer": "In proportion to $x$, no more than that.",
                          "explanation": "The slope of the hinge loss is always $-1$ on the left side, however large the loss is. With a squared error, the slope would grow, too. That's why the hinge loss is less impressed by outliers. But it doesn't ignore them."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: what does this customer cost?",
                 "data": {"steps": [
                     {"content": "One feature, $w = 0.5$ and $b = -10$. A chai drinker ($y = +1$) is 21 years old."},
                     {"blank": True, "prompt": "His score is $\\;?$", "format": "numeric", "answer": "0.5", "tolerance": 0.001},
                     {"blank": True, "prompt": "His slack is $\\;?$", "format": "numeric", "answer": "0.5", "tolerance": 0.001},
                     {"blank": True, "prompt": "He's the only violation, and $C = 2$. The total cost is $\\;?$", "format": "numeric", "answer": "1.125", "tolerance": 0.001}],
                     "explanation": "$\\frac12 \\cdot 0.25 + 2 \\cdot 0.5 = 1.125$. He's on the correct side, but inside the street."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "You make $C$ much smaller. What happens to the street and to the number of support vectors?",
                 "data": {"options": ["Wider street, fewer support vectors", "Wider street, more support vectors", "Narrower street, fewer support vectors", "Narrower street, more support vectors"],
                          "answer": "Wider street, more support vectors.",
                          "explanation": "Violations become cheap, so the model prefers a wide street. More examples then lie inside it. And *every* example on the edge, inside the street or on the wrong side is a support vector. So more examples share the decision: less variance, more bias."}},
                {"id": "u-lift", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Part 3: If a line doesn't work, add a dimension",
                          "body": "Now the second problem. On one axis, coffee is in the middle, and chai on both sides. No single border can separate them.\n\nBut give every example a second feature: the square, $x \\to (x, x^2)$. The middle stays low, and the outside rises. Suddenly, a straight line is enough!\n\nYou know this from the polynomial features (B2.3): a straight border in the new space is a **curved** border in the old one. The trouble: with many features, there are far too many combinations. For 100 features and all products up to degree 3, it's 176,851 columns."}},
                {"id": "u-viz-lift", "type": "visualizer", "title": "Lift them onto the stage",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -4, "max": 4, "label": "original feature x"},
                     "y": {"min": -1, "max": 12, "label": "new feature"},
                     "params": [{"name": "s", "min": 0, "max": 1, "step": 0.05, "value": 0, "label": "lift"},
                                {"name": "t", "min": 0, "max": 11, "step": 0.1, "value": 3, "label": "height of the border"}],
                     "functions": [{"expr": "s*x^2", "label": "where the examples go", "color": GREY},
                                   {"expr": "t", "label": "a straight border", "color": PURPLE, "dashed": True}],
                     "points": [{"x": x, "y": f"s*({x})^2", "label": "coffee", "color": BLUE} for x in ("0-1", "0-0.3", "0.6", "1.2")]
                               + [{"x": x, "y": f"s*({x})^2", "label": "chai", "color": ORANGE} for x in ("0-3.2", "0-2.4", "2.5", "3.1")],
                     "instructions": "With the lift at 0, all the examples are on one line, and no cut separates the colours. Raise the lift to 1. Now the dashed line at the height 3 separates them perfectly. In the original feature, this means: coffee between $-\\sqrt3$ and $\\sqrt3$, and chai outside."}}},
                {"id": "u-we-lift", "type": "worked-example", "title": "Calculate the border on the stage",
                 "data": [
                     {"label": "Data", "content": "Coffee at $-1, 0, 1$. Chai at $-2$ and $2$. No single cut separates them."},
                     {"label": "Lift", "content": "The new feature is $x^2$. Coffee: $1, 0, 1$. Chai: $4$ and $4$."},
                     {"label": "Now it's easy", "content": "The largest coffee value is 1, and the smallest chai value is 4. The widest street has the width 3, with the border at $2.5$ (B3.3)."},
                     {"label": "The model", "content": "$w = \\frac23$ and $b = -\\frac53$. Check: $\\frac23 \\cdot 4 - \\frac53 = 1$ ✓ and $\\frac23 \\cdot 1 - \\frac53 = -1$ ✓."},
                     {"label": "Back down again", "content": "$x^2 = 2.5$ means $x \\approx \\pm 1.58$. So *one* cut on the stage becomes *two* borders on the ground."}],
                 "meta": {"insight": "The model itself is still a straight line. We haven't changed the method, only the view of the data."}},
                {"id": "u-we-corners", "type": "worked-example", "title": "Four corners that no line can separate",
                 "data": [
                     {"label": "Data", "content": "Chai at $(1, 1)$ and $(-1, -1)$. Coffee at $(1, -1)$ and $(-1, 1)$. Draw them: equal colours stand diagonally."},
                     {"label": "Try a line", "content": "Whatever you do, at least one customer is on the wrong side. This little problem is called XOR, and it will play a big role in Part C."},
                     {"label": "Which new feature helps?", "content": "Try the product $x_1 \\cdot x_2$. Chai: $1 \\cdot 1 = 1$ and $(-1)(-1) = 1$. Coffee: $-1$ and $-1$."},
                     {"label": "Done", "content": "One single new feature, and the border is at 0. The product says: \"Do both have the same sign?\""}],
                 "meta": {"insight": "The difficulty is never the separating, but finding the right new feature. With two features, you can guess it. With a hundred, you can't. So we'd like to have *all* the products, without calculating them. That's what the next step is about."}},
                {"id": "u-trick", "type": "callout",
                 "data": {"variant": "theorem", "label": "Part 4: The kernel trick",
                          "body": "Remember the last chapter: an SVM needs only **dot products** between examples. So we don't need the lifted features themselves. We only need their dot product. And often there's a shortcut!\n\nA **[[kernel]]** $K(\\mathbf{x}, \\mathbf{z})$ is exactly this shortcut. Example with two features: $K(\\mathbf{x}, \\mathbf{z}) = (\\mathbf{x}^T\\mathbf{z})^2$.\n\nFor $\\mathbf{x} = (1, 2)$ and $\\mathbf{z} = (3, 1)$: the dot product is 5, squared 25. Done.\n\nThe long way: lift both to $(x_1^2,\\; \\sqrt2\\,x_1x_2,\\; x_2^2)$, and then multiply: $9 + 12 + 4 = 25$. The same!\n\nWith the shortcut, the model works in a space with thousands of dimensions, and you never have to go there.",
                          "proof": "$(x_1z_1 + x_2z_2)^2 = x_1^2z_1^2 + 2x_1x_2z_1z_2 + x_2^2z_2^2$. That's the dot product of $(x_1^2, \\sqrt2 x_1x_2, x_2^2)$ and $(z_1^2, \\sqrt2 z_1z_2, z_2^2)$."}},
                {"id": "u-we-table", "type": "worked-example", "title": "The four corners again, but only with a table",
                 "data": [
                     {"label": "The kernel", "content": "$K = (\\mathbf{x}^T\\mathbf{z})^2$. We'll never write down a lifted feature."},
                     {"label": "Chai with chai", "content": "$(1, 1)$ with itself: the dot product is 2, squared 4. $(1, 1)$ with $(-1, -1)$: $-2$, squared also 4."},
                     {"label": "Chai with coffee", "content": "$(1, 1)$ with $(1, -1)$: $1 - 1 = 0$. The same for all mixed pairs: 0."},
                     {"label": "Look at the table", "content": "Within a class, the similarity is 4. Between the classes, it's 0. For the kernel, the two groups are perfectly separate!"},
                     {"label": "Find the forces", "content": "Everyone is in the same position, so all the $\\alpha$ are equal. $(1, 1)$ should get the score 1: $\\alpha \\cdot 4 + \\alpha \\cdot 4 - 0 - 0 = 1$. So $\\alpha = \\frac18$, and $b = 0$."},
                     {"label": "A new customer at (2, 1)", "content": "Her similarities: $(2 + 1)^2 = 9$, $(-3)^2 = 9$, $(2 - 1)^2 = 1$ and $(-1)^2 = 1$."},
                     {"label": "Her score", "content": "$\\frac18 (9 + 9 - 1 - 1) = 2$: chai."},
                     {"label": "The surprise", "content": "$x_1 \\cdot x_2 = 2 \\cdot 1 = 2$. Exactly the feature that we had to guess before! The kernel has found it by itself."}],
                 "meta": {"insight": "Read this example twice, because it's the heart of the chapter. We've only calculated similarities between customers, and got the same model as with the clever feature."}},
                {"id": "u-prediction-linear", "type": "prediction-prompt",
                 "content": "What would the *linear* kernel $\\mathbf{x}^T\\mathbf{z}$ give for these four corners, with the same force for everybody?",
                 "data": {"options": ["The same border", "The score 0 everywhere", "A diagonal line", "Two parallel lines"], "answer": "The score 0 everywhere.",
                          "explanation": "$\\mathbf{w} = (1,1) + (-1,-1) - (1,-1) - (-1,1) = (0, 0)$. All the forces cancel out. The linear model sees nothing at all in this data."}},
                {"id": "u-kernels", "type": "callout",
                 "data": {"variant": "definition", "label": "The three kernels you'll meet",
                          "body": "- **Linear:** $\\mathbf{x}^T\\mathbf{z}$. A straight border.\n- **Polynomial:** $(\\mathbf{x}^T\\mathbf{z} + 1)^d$. All products of the features up to the degree $d$.\n- **RBF** (also called Gaussian): $\\exp(-\\gamma\\,\\lVert\\mathbf{x} - \\mathbf{z}\\rVert^2)$.\n\nThe **[[RBF kernel]]** is simply a measure of similarity: 1 for identical examples, and nearly 0 for distant ones. With $\\gamma = 0.5$, the distance 1 gives $0.61$ and the distance 2 only $0.14$.\n\nIt belongs to a space with *infinitely* many dimensions. No computer could store the lifted features. The shortcut is a single exponential function."}},
                {"id": "u-we-rbf", "type": "worked-example", "title": "RBF by hand: two neighbours vote",
                 "data": [
                     {"label": "Supporters", "content": "Chai at $1$ and coffee at $3$, both with $\\alpha = 1$, and $b = 0$. We take $\\gamma = 0.5$."},
                     {"label": "New customer at 1.5", "content": "Distance to chai: $0.5$, squared $0.25$. Similarity: $e^{-0.5 \\cdot 0.25} \\approx 0.88$."},
                     {"label": "And to coffee", "content": "Distance $1.5$, squared $2.25$. Similarity: $e^{-0.5 \\cdot 2.25} \\approx 0.32$."},
                     {"label": "The vote", "content": "$0.88 - 0.32 = 0.56$: chai. The closer one speaks louder, but the other one is heard, too."},
                     {"label": "Exactly in the middle", "content": "At 2, both are equally far away. The votes cancel out: that's the border."},
                     {"label": "Now gamma = 10", "content": "The same customer: $e^{-10 \\cdot 0.25} \\approx 0.08$, and for coffee practically $0$. Nobody really feels responsible any more, although chai is so close."}],
                 "meta": {"insight": "The RBF kernel is a soft version of the nearest neighbours (B3.1). There, exactly $k$ of them have a full vote. Here, everybody has one, and it gets quieter with the distance. Gamma decides how fast."}},
                {"id": "u-viz-gamma", "type": "visualizer", "title": "How far does a voice carry?",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 5, "label": "distance between two examples"}, "y": {"min": 0, "max": 1.05, "label": "similarity"},
                     "params": [{"name": "g", "min": 0.05, "max": 5, "step": 0.05, "value": 0.5, "label": "gamma"}, {"name": "d", "min": 0, "max": 5, "step": 0.1, "value": 1, "label": "your distance"}],
                     "functions": [{"expr": "exp(0 - g*x^2)", "label": "RBF similarity", "color": PURPLE}],
                     "points": [{"x": "d", "y": "exp(0 - g*d^2)", "label": "you", "color": ORANGE}],
                     "instructions": "With $\\gamma = 0.5$: similarity $0.61$ at the distance 1, and $0.14$ at the distance 2. With $\\gamma = 5$, the voice is silent after about one step. With $\\gamma = 0.05$, it still carries a long way. This also shows why you have to standardize: in millimetres instead of metres, each distance would be 1,000 times larger, and everybody would be silent."}}},
                {"id": "u-we-inf", "type": "worked-example", "title": "Where do infinitely many features come from?",
                 "data": [
                     {"label": "Take it apart", "content": "For one feature: $(x - z)^2 = x^2 - 2xz + z^2$. So $e^{-\\gamma(x - z)^2} = e^{-\\gamma x^2} \\cdot e^{-\\gamma z^2} \\cdot e^{2\\gamma xz}$."},
                     {"label": "The first two parts", "content": "One depends only on $x$, and the other only on $z$. They're just factors. The interesting part is the last one."},
                     {"label": "The Taylor series", "content": "$e^t = 1 + t + \\frac{t^2}{2} + \\frac{t^3}{6} + \\dots$ (A4.2), with $t = 2\\gamma xz$."},
                     {"label": "What's in there?", "content": "$1$ is a constant. $t$ contains $xz$: the linear kernel. $t^2$ contains $x^2z^2$: the squares. $t^3$: the cubes. And so on, without end."},
                     {"label": "Check with numbers", "content": "For $t = 1$, the first five parts give $1 + 1 + 0.5 + 0.17 + 0.04 \\approx 2.71$. The exact value is $e \\approx 2.72$."}],
                 "meta": {"insight": "So the RBF kernel is *all* the polynomial kernels at once, and the high powers count less and less. Nobody could write down this list of features. But the sum of the infinite list is one short formula."}},
                {"id": "u-viz-hills", "type": "visualizer", "title": "Every support vector builds a little hill",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -1, "max": 10, "label": "x"},
                     "y": {"min": -2, "max": 2, "label": "score"},
                     "params": [{"name": "g", "min": 0.05, "max": 10, "step": 0.05, "value": 0.5, "label": "gamma"}],
                     "functions": [{"expr": HILLS, "label": "score: above 0 chai, below 0 coffee", "color": PURPLE}],
                     "points": [{"x": v, "y": "0", "label": "chai", "color": ORANGE} for v in ("1", "2", "7.5")]
                               + [{"x": v, "y": "0", "label": "coffee", "color": BLUE} for v in ("4", "5")],
                     "instructions": "Simplified: all the $\\alpha_i$ are 1, and $b = 0$. Every chai example adds a hill, and every coffee example a valley. A small gamma gives wide hills that melt together: a smooth border. With a large gamma, each example has its own needle, and between them the score is 0: the model knows only the training points themselves. That's overfitting."}}},
                {"id": "u-viz-circle", "type": "visualizer", "title": "The fan in the middle of the square",
                 "data": {"lens": "boundary-painter", "visualizerData": {
                     "dataset": "circles", "seed": 3, "models": ["logistic", "svm-rbf"], "params": {"svm-rbf": {"C": 1, "gamma": 1}}, "allowDrawing": True,
                     "instructions": "The logistic model can only draw a straight line: hopeless here. Switch to the RBF SVM: it finds the ring by itself, without any new features from you."}}},
                {"id": "u-gamma", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Part 5: Two knobs, C and gamma",
                          "body": "- **[[gamma]]** decides how far the influence of an example reaches. Large: only very close by, a restless border. Small: far away, a nearly straight border.\n- **C** decides how strictly the training examples are obeyed. Large: strict, risk of overfitting. Small: relaxed.\n\nBoth work together, so tune them *together*, with cross-validation (B1.7). Use steps with a factor of 10, or of 3: $0.01, 0.1, 1, 10, 100$.\n\nA good starting point in scikit-learn is `gamma='scale'` and `C=1`, on standardized features. Without scaling, the distances mean nothing, and no value of gamma can save you."}},
                {"id": "u-grid", "type": "comparison", "title": "A real grid: training / validation accuracy in percent (200 noisy points, two moons)",
                 "data": {"headers": ["", "gamma 0.01", "gamma 0.1", "gamma 1", "gamma 10", "gamma 100"],
                          "items": [[f"C = {c}"] + [f"{GRID[c, gg][0]} / {GRID[c, gg][1]}" for gg in (0.01, 0.1, 1, 10, 100)] for c in (0.1, 1, 10, 100)]}},
                {"id": "u-we-grid", "type": "worked-example", "title": "How to read such a grid",
                 "data": [
                     {"label": "Top left: 79 / 81", "content": "Both numbers are low and close together. Underfitting: the border is nearly straight, and violations are cheap. Too much bias."},
                     {"label": "Bottom right: 100 / 81", "content": "Perfect in training, and 19 points worse on new data. Each example has its own needle. Too much variance."},
                     {"label": "The right column", "content": "With gamma 100, no C can save the model: 74 to 82 in validation. If gamma is wrong, turning C is no use."},
                     {"label": "The middle", "content": "With gamma 1, the validation accuracy is 94 for $C = 1$, $10$ and $100$. A wide plateau. That's a good sign: the result doesn't depend on luck."},
                     {"label": "Which one do you take?", "content": "Several settings reach 94. Take the calmest one: $C = 1$ and gamma 1. In a tie, the simpler model wins."},
                     {"label": "And then?", "content": "Test it once on fresh data. The 94 was the best of 20 tries, so it may contain a little luck (B6.5)."}],
                 "meta": {"insight": "Don't just look for the largest number. Look at the landscape: where's the plateau, and where are the cliffs? A setting on a cliff will disappoint you on new data."}},
                {"id": "u-viz-moons", "type": "visualizer", "title": "Turn both knobs",
                 "data": {"lens": "boundary-painter", "visualizerData": {
                     "dataset": "moons", "seed": 5, "models": ["svm-rbf"], "params": {"svm-rbf": {"C": 1, "gamma": 1}}, "allowDrawing": True,
                     "instructions": "Add three or four points of the wrong class inside one of the moons. Then raise gamma and C to the maximum: the model draws an island around each of them. Now lower both: the islands disappear, and at some point the border is nearly straight. Which setting would you trust with new customers?"}}},
                {"id": "u-counter", "type": "counterexample", "title": "Infinite dimensions, and no overfitting?",
                 "meta": {"misconception": "The RBF kernel works in a space with infinitely many dimensions, so it must overfit terribly.",
                          "correction": "The number of dimensions isn't what counts here, but how freely the model may use them. The penalty $\\lVert\\mathbf{w}\\rVert^2$ keeps it smooth, and the solution is always built from at most $N$ hills, one per example. With a sensible gamma and C, an RBF SVM often generalizes very well. With a huge gamma, though, it does learn by heart: 100% in training, and much worse on new data. So the danger is real, but it sits in gamma and not in infinity."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "An example has the label $+1$ and the score $0.3$. What's its hinge loss?",
                          "format": "numeric", "answer": "0.7", "tolerance": 0.001,
                          "explanation": "$\\max(0, 1 - 0.3) = 0.7$. It's classified correctly, but it's inside the street."}},
                {"id": "u-table", "type": "comparison", "title": "Which kernel for which problem?",
                 "data": {"headers": ["", "Linear", "Polynomial", "RBF"],
                          "items": [["Border", "straight", "curved", "any shape"],
                                    ["Knobs", "C", "C, degree", "C, gamma"],
                                    ["Good for", "many features, text", "known interactions", "few features, unknown shape"],
                                    ["Speed", "fast", "medium", "slow with much data"],
                                    ["Far from the data", "keeps its direction", "can explode", "falls back to b"]]}},
                {"id": "u-pitfall-big", "type": "pitfall",
                 "meta": {"misconception": "An RBF SVM is a good first choice for a million examples.",
                          "correction": "Training needs the similarity between *all pairs* of examples: a million times a million values. The time grows at least with the square of the number of examples. Up to some tens of thousands, it's fine. Beyond that, take a linear SVM, boosted trees (B4), or a neural network."}},
                {"id": "u-pitfall-kernel", "type": "pitfall",
                 "meta": {"misconception": "Any function that measures similarity can be used as a kernel.",
                          "correction": "It must really be the dot product in *some* space. Then the table of all the kernel values is symmetric and has no negative eigenvalues (A3). Otherwise, the optimization problem is no longer convex, and the method can fail. You can safely build new kernels from old ones: sums and products of kernels are kernels again."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "What changes in the dual, and where else the trick works",
                 "content": "**A box for every example.** In the dual problem, the soft margin changes only one thing. Instead of $\\alpha_i \\ge 0$, we now have\n\n$$0 \\le \\alpha_i \\le C.$$\n\nNo single example may pull with more force than $C$. The three cases:\n\n- $\\alpha_i = 0$: outside the street, no influence.\n- $0 < \\alpha_i < C$: exactly on the edge.\n- $\\alpha_i = C$: inside the street or on the wrong side (in rare cases, just on the edge).\n\nThat's why $C$ limits the damage of an outlier.\n\n**The prediction** is a sum over the support vectors: $f(\\mathbf{x}) = \\sum_i \\alpha_i y_i K(\\mathbf{x}_i, \\mathbf{x}) + b$. With the RBF kernel, that's similar to a weighted vote of the neighbours (B3.1). But the SVM *learns* the weights, and most of them are 0.\n\n**Not only for SVMs.** Every method that needs only dot products can be \"kernelized\": ridge regression, PCA, and k-means. Gaussian processes also use kernels, and in addition tell you how uncertain they are.\n\n**A shortcut for large data.** *Random Fourier features* (Rahimi and Recht, 2007) approximate the RBF kernel with, for example, 500 random cosine features. Then a fast linear model is enough.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**The star of the 1990s and 2000s.** SVMs with kernels were among the best methods for recognising handwritten digits, faces and proteins, until deep networks took over around 2012.\n\n**Still useful today.** With a few hundred to some ten thousand examples and well-chosen features, an RBF SVM is hard to beat, and it has only two knobs.\n\n**Kernels for things that aren't numbers.** There are kernels for texts, molecules and graphs. You only need a sensible similarity (that's a valid kernel), and the SVM does the rest. No table with features is needed.\n\n**Hinge loss elsewhere.** Many ranking models and some networks use it: \"the right answer should be better than the wrong one, *by at least 1*\".\n\n**The big idea.** Transform the data until the problem becomes simple. With kernels, a human chooses the transformation. A neural network *learns* it from the data. That's the bridge to Part C."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "The soft margin allows violations, and C is their price.",
                     "Small C: wide street, many support vectors, more bias. Large C: strict, more variance.",
                     "An SVM is a linear model with the hinge loss and an L2 penalty.",
                     "Lifting the data into more dimensions turns curved borders into straight ones.",
                     "A kernel gives the dot product of the lifted examples without lifting them.",
                     "The RBF kernel measures similarity. Gamma decides how far an example's influence reaches.",
                     "Scale the features, and tune C and gamma together."],
                     "formulas": ["\\min \\tfrac12\\lVert\\mathbf{w}\\rVert^2 + C\\sum_i \\xi_i",
                                  "\\xi = \\max(0, 1 - y f(\\mathbf{x}))",
                                  "K = \\exp(-\\gamma\\lVert\\mathbf{x} - \\mathbf{z}\\rVert^2)",
                                  "f = \\sum_i \\alpha_i y_i K(\\mathbf{x}_i, \\mathbf{x}) + b"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "What do the violations cost?",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 2, "variable": "total", "answer": "2.1"},
                                      {"atStep": 6, "variable": "cost", "answer": "4.1"}]}},
                {"id": "r-code-c", "type": "runnable-code", "title": "How much does the model believe the 32-year-old?",
                 "data": {"code": CODE_C, "editable": True, "packages": [], "expectedOutput": OUT_C}},
                {"id": "r-code-trick", "type": "runnable-code", "title": "250,000 dimensions for the price of 500",
                 "data": {"code": CODE_TRICK, "editable": True, "packages": [], "expectedOutput": OUT_TRICK}},
                {"id": "r-code-corners", "type": "runnable-code", "title": "Four corners, two kernels",
                 "data": {"code": CODE_CORNERS, "editable": True, "packages": [], "expectedOutput": OUT_CORNERS}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["An example with $y = -1$ has the score $f = 0.5$.",
                                    "Its slack is $\\max(0, 1 - y f)$.",
                                    "So it's $\\max(0, 1 - 0.5) = 0.5$.",
                                    "The slack is below 1, so the example is on the correct side."],
                          "errorLine": 2,
                          "explanation": "The label was forgotten: $y f = -0.5$, and the slack is $1.5$. That's more than 1, so the example is on the wrong side."}},
                {"id": "r-matching", "type": "matching", "title": "Match the symptom to the remedy",
                 "data": {"left": ["100% in training, 55% on new data, RBF kernel", "The RBF border is nearly straight, and too simple", "One outlier squeezes the street", "One feature has values up to a million", "Two million examples, training never ends"],
                          "right": ["Lower gamma (and perhaps C)", "Raise gamma", "Lower C", "Standardize the features", "Use a linear SVM or another method"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Compare the training and the validation error first. They tell you in which direction to turn."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Hinge loss", "back": "$\\max(0, 1 - y f(\\mathbf{x}))$"},
                     {"front": "What does a large $C$ do?", "back": "Violations are expensive: a strict model with a narrow street."},
                     {"front": "Which examples are support vectors with a soft margin?", "back": "Those on the edge, inside the street, or on the wrong side."},
                     {"front": "What does a kernel compute?", "back": "The dot product of two examples after a transformation, without carrying it out."},
                     {"front": "RBF kernel for two equal examples", "back": "1"},
                     {"front": "Gamma too large", "back": "Each example only influences its immediate surroundings: overfitting."},
                     {"front": "Why do kernels work with SVMs?", "back": "Training and prediction need only dot products."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain the kernel trick to somebody who knows what a dot product is.",
                          "minChars": 80,
                          "modelAnswer": "Data that can't be separated by a straight line often can after a transformation into more dimensions. But computing all the new features can be very expensive. A support vector machine only needs the dot products between the examples, and never the features themselves. A kernel gives exactly this dot product directly from the original data, so we get the curved border without ever computing the transformation.",
                          "rubric": ["More dimensions make the problem separable", "Only dot products are needed", "The kernel gives them without the transformation"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Use the example with the 32-year-old: strict cost $0.5$, relaxed cost $0.005 + 1.8\\,C$. From which $C$ on does the strict border win against this relaxed one? What does that mean in words?",
                 "solution": "$0.005 + 1.8\\,C = 0.5$ gives $C = \\frac{0.495}{1.8} = 0.275$. Above that, the violation of the single customer costs more than the entire loss of width. Below it, the model prefers to treat him as an exception. (There are also borders between the two. The code above looks at all of them.) Note that the value depends on the unit of the feature: another reason to standardize."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "A colleague reports: \"The RBF SVM with gamma = 1000 has 100% training accuracy, and all 800 training examples are support vectors.\" What do you tell her?",
                 "solution": "The gamma is far too large. Each example is similar only to itself, so each one needs its own hill, and all of them become support vectors. The model has learned by heart. For a new customer who isn't practically identical to a known one, all the kernel values are near 0. Then only $b$ decides, and everybody gets the same class. She should standardize the features, try gamma and C on a logarithmic grid, and judge by the validation accuracy."},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "Show that $K(x, z) = (xz + 1)^2$ for one feature is a real kernel: which features does it use? Check it with $x = 2$ and $z = 3$.",
                 "solution": "$(xz + 1)^2 = x^2z^2 + 2xz + 1$. That's the dot product of $(x^2, \\sqrt2\\,x, 1)$ and $(z^2, \\sqrt2\\,z, 1)$. So the features are the square, the value itself, and a constant. Check: $(6 + 1)^2 = 49$, and $4 \\cdot 9 + 2 \\cdot 2 \\cdot 3 + 1 = 36 + 12 + 1 = 49$. The $+1$ inside the bracket makes sure that the lower powers are included too."},
                {"id": "r-p4", "iconName": "calculator",
                 "instruction": "Find the best compromise by hand. Coffee is at 10, and chai at 30. One more chai drinker is at 14. The coffee drinker always stands on the edge of the street, and $w$ may be anything between $0.1$ and $0.5$. Which $w$ is the best for $C = 0.05$? What are the border, the slack of the 14-year-old, and the cost? Compare with the strict and with the fully relaxed street.",
                 "solution": "**Coffee on the edge:** $10w + b = -1$, so $b = -1 - 10w$.\n\n**The one at 14:** the score is $4w - 1$, so the slack is $2 - 4w$.\n\n**Cost:** $\\frac12 w^2 + C(2 - 4w)$, with the derivative $w - 4C$. So the best is $w = 4C = 0.2$.\n\n**Border:** $b = -3$, so it's at $\\frac{3}{0.2} = 15$. The 14-year-old is just on the wrong side, with the slack $2 - 0.8 = 1.2$.\n\n**Costs:** $0.02 + 0.05 \\cdot 1.2 = 0.08$. Strict ($w = 0.5$): $0.125$. Fully relaxed ($w = 0.1$): $0.005 + 0.05 \\cdot 1.6 = 0.085$. The compromise is the cheapest one."},
                {"id": "r-p5", "iconName": "calculator",
                 "instruction": "Use the table from the lesson: chai at $(1, 1)$ and $(-1, -1)$, coffee at $(1, -1)$ and $(-1, 1)$, all with $\\alpha = \\frac18$, $b = 0$, and $K = (\\mathbf{x}^T\\mathbf{z})^2$. What does the model say about $(-1, 3)$? Then use the RBF kernel with $\\gamma = 1$ for the same point: which corner has the loudest voice?",
                 "solution": "**Squared kernel:** the dot products with the four corners are $2, -2, -4, 4$. Squared: $4, 4, 16, 16$. The score is $\\frac18(4 + 4 - 16 - 16) = -3$: coffee. And $x_1x_2 = -3$ ✓.\n\n**RBF:** the squared distances are $(-1-1)^2 + (3-1)^2 = 8$ to $(1, 1)$, $0 + 16 = 16$ to $(-1, -1)$, $4 + 16 = 20$ to $(1, -1)$, and $0 + 4 = 4$ to $(-1, 1)$. So the coffee corner $(-1, 1)$ is the loudest, with $e^{-4} \\approx 0.018$. The next one only has $e^{-8} \\approx 0.0003$. Also coffee, but with a very weak voice: the point is far away from all the training data. The squared kernel is very sure there, and the RBF kernel says honestly that it knows little."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "An example has $y = -1$ and the score $-0.4$. What's its hinge loss?",
                     "answer": "0.6", "tolerance": 0.001, "hint": "$y f = 0.4$"},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "$K(\\mathbf{x}, \\mathbf{z}) = (\\mathbf{x}^T\\mathbf{z})^2$. What is it for $(1, 2)$ and $(2, 1)$?",
                     "answer": "16", "tolerance": 0.001, "hint": "The dot product is 4."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "RBF kernel with $\\gamma = 0.25$. Two examples have the distance 2. What's the kernel value? (3 decimals)",
                     "answer": "0.368", "tolerance": 0.001, "hint": "$e^{-0.25 \\cdot 4}$. Don't forget to square the distance."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "$\\lVert\\mathbf{w}\\rVert^2 = 2$, the slacks add up to $1.5$, and $C = 2$. What's the value of the soft-margin objective?",
                     "answer": "4", "tolerance": 0.001, "hint": "$\\frac12 \\cdot 2 + 2 \\cdot 1.5$"},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "A trained RBF SVM has 100 support vectors. How many kernel values does it need for 1,000 predictions?",
                     "answer": "100000", "tolerance": 0.5, "hint": "Each new example is compared with each support vector."},
                    {"id": "pm-6", "type": "math-numerical",
                     "question": "The street has $w = 0.5$ and $b = -10$. A *coffee* drinker ($y = -1$) is 23 years old. What's his slack?",
                     "answer": "2.5", "tolerance": 0.001, "hint": "His score is $1.5$, so $y f = -1.5$."},
                    {"id": "pm-7", "type": "math-numerical",
                     "question": "The cost of a street is $\\frac12 w^2 + C(2 - 2w)$, with $C = 0.2$. Which $w$ is the best?",
                     "answer": "0.4", "tolerance": 0.001, "hint": "Set the derivative $w - 2C$ to 0."},
                    {"id": "pm-8", "type": "math-numerical",
                     "question": "RBF kernel with $\\gamma = 0.5$ and $b = 0$. A chai supporter ($\\alpha = 1$) stands exactly where the new customer is, and a coffee supporter ($\\alpha = 1$) is 2 away. What's the score? (3 decimals)",
                     "answer": "0.865", "tolerance": 0.001, "hint": "$1 - e^{-0.5 \\cdot 4}$"},
                    {"id": "pm-9", "type": "math-numerical",
                     "question": "Coffee is at $-2, 1$ and chai at $-3, 4$. You lift everything with $x^2$. Where's the best border on the new axis?",
                     "answer": "6.5", "tolerance": 0.001, "hint": "Coffee: 4 and 1. Chai: 9 and 16. The middle between 4 and 9."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `soft_cost(w, b, points, labels, C)`: half the squared length of $\\mathbf{w}$ plus $C$ times the sum of the hinge losses. Round to 3 decimals.",
                     "initialCode": "def soft_cost(w, b, points, labels, C):\n    # TODO\n    pass\n\nprint(soft_cost([0.5], -10, [[21], [25], [14]], [1, 1, -1], 2))",
                     "solution": "def soft_cost(w, b, points, labels, C):\n    total = 0\n    for p, y in zip(points, labels):\n        score = sum(wi * pi for wi, pi in zip(w, p)) + b\n        total += max(0, 1 - y * score)\n    return round(0.5 * sum(wi * wi for wi in w) + C * total, 3)\n\nprint(soft_cost([0.5], -10, [[21], [25], [14]], [1, 1, -1], 2))",
                     "expected": "1.125",
                     "tests": "assert soft_cost([0.5], -10, [[21], [25], [14]], [1, 1, -1], 2) == 1.125\nassert soft_cost([3, 4], 0, [[1, 1]], [1], 5) == 12.5, 'no violation: only half the squared length of w'\nassert soft_cost([1, 0], 0, [[0.5, 9], [0.5, 9]], [1, -1], 10) == 20.5, 'the losses are 0.5 and 1.5'",
                     "hints": ["`max(0, 1 - y * score)` for each example."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `rbf_score(x, supports, gamma, b)`: `supports` is a list of `(point, label, alpha)`. Return the score $\\sum \\alpha_i y_i K(\\mathbf{x}_i, \\mathbf{x}) + b$ with the RBF kernel, rounded to 3 decimals.",
                     "initialCode": "import math\n\ndef rbf_score(x, supports, gamma, b):\n    # TODO\n    pass\n\nprint(rbf_score((0, 0), [((0, 0), 1, 2), ((1, 1), -1, 2)], 0.5, 0.1))",
                     "solution": "import math\n\ndef rbf_score(x, supports, gamma, b):\n    total = b\n    for point, label, alpha in supports:\n        d2 = sum((p - q) ** 2 for p, q in zip(point, x))\n        total += alpha * label * math.exp(-gamma * d2)\n    return round(total, 3)\n\nprint(rbf_score((0, 0), [((0, 0), 1, 2), ((1, 1), -1, 2)], 0.5, 0.1))",
                     "expected": "1.364",
                     "tests": "assert rbf_score((0, 0), [((0, 0), 1, 2), ((1, 1), -1, 2)], 0.5, 0.1) == 1.364\nassert rbf_score((3,), [((1,), 1, 1)], 0.25, 0) == 0.368, 'the squared distance is 4'\nassert rbf_score((100, 100), [((0, 0), 1, 9)], 1, -0.7) == -0.7, 'far away from everything, only b is left'",
                     "hints": ["$\\lVert\\mathbf{x} - \\mathbf{z}\\rVert^2$ is the sum of the squared differences. No root is needed."]},
                    {"id": "pc-3", "type": "code-completion",
                     "instruction": "Write `polynomial_table(points, degree)`: the table with all the kernel values $K = (\\mathbf{x}^T\\mathbf{z} + 1)^{\\text{degree}}$ between the points, as a list of rows.",
                     "initialCode": "def polynomial_table(points, degree):\n    # TODO\n    pass\n\nprint(polynomial_table([(1, 1), (1, -1)], 2))",
                     "solution": "def polynomial_table(points, degree):\n    return [[(sum(a * b for a, b in zip(p, q)) + 1) ** degree for q in points] for p in points]\n\nprint(polynomial_table([(1, 1), (1, -1)], 2))",
                     "expected": "[[9, 1], [1, 9]]",
                     "tests": "assert polynomial_table([(1, 1), (1, -1)], 2) == [[9, 1], [1, 9]]\nassert polynomial_table([(1,), (2,), (3,)], 1) == [[2, 3, 4], [3, 5, 7], [4, 7, 10]], 'any number of points'\nassert polynomial_table([(1, 2, 0), (0, 1, 1)], 3) == [[216, 27], [27, 27]], 'any number of features and any degree'",
                     "hints": ["One row for each point `p`, and in it one value for each point `q`."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "The two classes overlap strongly. What's true for a soft-margin SVM?",
                     "options": ["It has no solution", "It needs a kernel", "It finds a compromise between a wide street and few violations", "It removes the overlapping examples"], "correctAnswer": 2,
                     "explanation": "That's exactly its purpose. A kernel wouldn't help with real overlap; it would only learn the noise by heart."},
                    {"id": "pcon-2", "question": "What does a very small gamma mean in the RBF kernel?",
                     "options": ["Every example influences a wide area, and the border is smooth", "Only the nearest example counts", "Violations are expensive", "The kernel values are all near 0"], "correctAnswer": 0,
                     "explanation": "The hills are wide and melt together."},
                    {"id": "pcon-3", "question": "You have 10,000 texts with 50,000 word features. Which kernel do you try first?",
                     "options": ["RBF with a large gamma", "Polynomial of degree 5", "None, SVMs can't handle text", "The linear one"], "correctAnswer": 3,
                     "explanation": "With so many features, the classes can usually be separated by a flat plane. It's also much faster."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? Select all.",
             "options": ["A small $C$ allows more violations", "The kernel trick computes all the lifted features", "The RBF kernel measures similarity", "A large gamma makes the border smoother", "The hinge loss is 0 for examples safely on their side"],
             "correctAnswer": [0, 2, 4],
             "explanation": "The trick avoids the lifted features, and a large gamma makes the border more restless."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "An example has $y = +1$ and the score $-0.5$. What's its hinge loss?",
             "correctAnswer": "1.5", "tolerance": 0.001,
             "explanation": "$1 - (-0.5) = 1.5$. More than 1: the wrong side."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "Any example with a slack above 0 is classified wrongly.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: with a slack between 0 and 1, it's inside the street, but on the correct side."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "$K(\\mathbf{x}, \\mathbf{z}) = (\\mathbf{x}^T\\mathbf{z} + 1)^2$. What is it for $\\mathbf{x} = (1, 2)$ and $\\mathbf{z} = (2, 0)$?",
             "correctAnswer": "9", "tolerance": 0.001,
             "explanation": "$(2 + 1)^2 = 9$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "Why can an SVM use kernels so easily?",
             "options": ["Because it has no parameters", "Because it's always linear", "Because it gives probabilities", "Because the examples appear only in dot products"], "correctAnswer": 3,
             "explanation": "You replace the dot product by the kernel, and everything else stays the same."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "What is the RBF kernel value of an example with itself?",
             "correctAnswer": "1", "tolerance": 0.001,
             "explanation": "The distance is 0, and $e^0 = 1$, for every gamma."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This RBF kernel gives values above 1. What's wrong?",
             "code": "def rbf(x, z, gamma):\n    return np.exp(gamma * np.sum((x - z) ** 2))",
             "options": ["The root is missing", "The minus sign is missing: it must be exp(-gamma * ...)", "`np.sum` must be `np.mean`", "gamma must be an integer"], "correctAnswer": 1,
             "explanation": "Without the minus sign, the \"similarity\" grows with the distance."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "RBF SVM: training accuracy 99.8%, validation accuracy 71%. What do you try first?",
             "options": ["Raise gamma", "Raise C", "Lower gamma, and also try a smaller C", "Remove the scaling"], "correctAnswer": 2,
             "explanation": "That's overfitting. Both changes make the border smoother."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for an RBF SVM.",
             "items": ["Train again with the best values", "Standardize the features with the training data", "Test once on the untouched test data", "Try pairs of C and gamma with cross-validation"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Scale, search, train, test."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"What does C do in an SVM, and what is the kernel trick?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["C is the price of margin violations: small C means a wide street and more bias, large C a strict model with more variance",
                               "SVMs need only dot products; a kernel gives the dot product in a higher-dimensional space without computing the transformation",
                               "The RBF kernel measures similarity, gamma controls its reach, and C and gamma are tuned together on scaled features"],
             "explanation": "The price, the trick, and how to use both."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Two moons, five kernels.** Two groups of customers lie around each other like two crescent moons. Extend your SVM from the last chapter so that it can handle overlap and curved borders.\n\n1. `linear_kernel`, `poly_kernel`, `rbf_kernel` and `slack`: the building blocks.\n2. `fit_svm` and `scores`: the soft margin. Only the limits of the step $t$ change.\n3. `accuracy` and `best_setting`: compare, and find good values for gamma and C with the validation data.\n\nLook at the table at the end: which kernels underfit and which one overfits? How can you see that in the number of support vectors?",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Measure similarity", "description": "Three kernels and the slack.", "tests": M1_TESTS},
                {"id": "m2", "title": "Allow exceptions", "description": "Every alpha in its box.", "tests": M2_TESTS},
                {"id": "m3", "title": "Turn the knobs", "description": "Choose gamma and C.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
assert close(0.495 / 1.8, 0.275) and (6 + 1) ** 2 == 36 + 12 + 1
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], (_q["id"], run(_q["solution"]))

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
