"""
Generates B5.3 "Principal Component Analysis" (topics as in ISLP Ch. 12, Géron Ch. 8 and MML Ch. 10, written in our own words).

The Apply stage uses 200 small images from "Optical Recognition of Handwritten Digits"
(E. Alpaydin and C. Kaynak, UCI Machine Learning Repository, CC BY 4.0), taken from scikit-learn.

Run from the repo root:
    python3 scripts/content/unsupervised/b5_3_pca.py
Check with scripts/content/verify_chapter.py.
"""
import base64
import contextlib
import io
import json
import math
import os
import zlib

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "unsupervised", "chapters", "03-principal-component-analysis.json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6"

# 200 images with 8 x 8 pixels (values 0 to 16): 20 of each digit, zlib + base64
DIGITS = """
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
"""


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


_ns = {}
_sol = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "03-principal-component-analysis.apply.py"), encoding="utf-8").read()
exec(_sol, _ns)

# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
close = lambda a, b, tol=5e-4: abs(a - b) < tol
DAYS = np.array([[12.0, 11], [8, 9], [11, 12], [9, 8]])
_m, _V, _v = _ns["fit_pca"](DAYS)
assert _m.tolist() == [10, 10] and np.allclose(_v, [4.5, 0.5]) and np.allclose(_V[0], [math.sqrt(0.5)] * 2)
_z = _ns["compress"](DAYS, _m, _V, 1)
assert close(_z[0, 0], 2.121) and np.allclose(_ns["rebuild"](_z, _m, _V)[0], [11.5, 11.5]) and close(_ns["rebuild_error"](DAYS, 1), 0.5)
assert 0.6 * 3 + 0.8 * 4 == 5 and 0.6 * 5 + 0.8 * 10 == 11 and 10 * 1000 + 10 * 64 + 64 == 10704
hm = _ns["how_many"]
assert hm([5, 3, 1, 1], 0.9) == 3 and hm([7, 2, 0.6, 0.4], 0.9) == 2 and 6 / 8 == 0.75 and 8 / 10 == 0.8

# one day on one wall, and four days on three walls
_c4 = np.array([[2.0, 1], [-2, -1], [1, 2], [-1, -2]])
_S = _c4.T @ _c4 / 4
_u = np.array([0.6, 0.8])
assert np.allclose(_c4 @ _u, [2, -2, 2.2, -2.2]) and np.allclose(_c4[0] - 2 * _u, [0.8, -0.6]) and close(_u @ _S @ _u, 4.42) and np.allclose(_S @ _u, [3.1, 3.2]) and close((4 + 4 + 4.84 + 4.84) / 4, 4.42)
assert np.allclose(_S @ [1, 0], [2.5, 2]) and np.allclose(_S @ [1, 1], [4.5, 4.5]) and np.allclose(_S @ [1, -1], [0.5, -0.5])
# power iteration by hand
_p, _path = np.array([1.0, 0]), []
for _ in range(3):
    _p = _S @ _p
    _p = _p / np.linalg.norm(_p)
    _path.append([round(float(v), 2) for v in _p])
assert _path == [[0.78, 0.62], [0.72, 0.7], [0.71, 0.71]] and close(0.5 / 4.5, 0.1111)
# a covariance matrix with unequal variances
_T = np.array([[5.0, 2], [2, 2]])
assert np.allclose(np.linalg.eigvalsh(_T), [1, 6]) and np.allclose(_T @ [2, 1], [12, 6]) and np.allclose(_T @ [1, -2], [1, -2]) and round(6 / 7, 2) == 0.86
_a, _b = np.array([2, 1]) / 5**0.5, np.array([1, -2]) / 5**0.5
assert round(float(_a @ [6, 1]), 2) == 5.81 and np.allclose((_a @ [6, 1]) * _a, [5.2, 2.6]) and round(float(_b @ [6, 1]), 2) == 1.79 and close((_b @ [6, 1]) ** 2, 3.2) and close(0.8**2 + 1.6**2, 3.2)
# SVD of the four days
assert np.allclose(_c4.T @ _c4, [[10, 8], [8, 10]]) and round(18**0.5, 2) == 4.24 == round(float(np.linalg.svd(_c4)[1][0]), 2) and 18 / 4 == 4.5
# units: distance in km or in m, correlation 0.5
assert np.allclose(np.linalg.eigvalsh([[1, 0.5], [0.5, 1]]), [0.5, 1.5]) and np.linalg.eigvalsh([[1e6, 500], [500, 1]])[1] / 1000001 > 0.999999
# exercises
assert np.allclose(np.linalg.eigvalsh([[6, 2], [2, 3]]), [2, 7]) and np.allclose(np.array([[6, 2], [2, 3]]) @ [2, 1], [14, 7]) and close((2 * 4 + 1 * 2) ** 2 / 5, 20)
assert np.allclose(np.linalg.eigvalsh([[3, 1], [1, 3]]), [2, 4]) and 0.6 * 5 + 0.8 * 0 == 3 and close(25 - 9, 16)

PIX = np.frombuffer(zlib.decompress(base64.b64decode(DIGITS)), dtype=np.uint8).reshape(-1, 64).astype(float)
_, _, _dv = _ns["fit_pca"](PIX)
CUM = _ns["explained"](_dv)
K90, K10 = hm(_dv, 0.9), int(round(100 * CUM[9]))
DIGIT_ROWS = [[str(k), f"{100 * CUM[k - 1]:.0f}%", f"{100 * (_dv[k - 1] / _dv.sum()):.1f}%", f"{100 - round(100 * CUM[k - 1])}%"] for k in (1, 2, 5, 10, 20, 40)]
print("digits", DIGIT_ROWS)
print(PIX.shape, "10 components:", CUM[9].round(3), " 90% needs", K90, " 2 components:", CUM[1].round(3))


def polyline(xs, ys):
    """The straight-line connection of the points as one formula with abs()."""
    slopes = [(b - a) / (q - p) for a, b, p, q in zip(ys, ys[1:], xs, xs[1:])]
    turn = [(t - s) / 2 for s, t in zip(slopes, slopes[1:])]
    slope = (slopes[0] + slopes[-1]) / 2
    f = lambda x, c: c + slope * x + sum(t * abs(x - k) for t, k in zip(turn, xs[1:]))
    c = ys[0] - f(xs[0], 0)
    assert all(abs(f(x, c) - y) < 1e-9 for x, y in zip(xs, ys))
    return f"{c:.6f} + ({slope:.6f})*x" + "".join(f" + ({t:.6f})*abs(x - {k})" for t, k in zip(turn, xs[1:]))


CURVE = polyline([0] + [1, 2, 3, 5, 8, 12, 17, 23, 30, 40, 64], [0.0] + [float(CUM[k - 1]) for k in (1, 2, 3, 5, 8, 12, 17, 23, 30, 40, 64)])

TRACE_CODE = """days = [(12, 11), (8, 9), (11, 12), (9, 8)]
centred = [(a - 10, b - 10) for a, b in days]
var_a = sum(a * a for a, b in centred) / 4
var_b = sum(b * b for a, b in centred) / 4
cov = sum(a * b for a, b in centred) / 4
first = var_a + cov
second = var_a - cov
share = first / (first + second)"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {x: ([list(e) for e in c] if isinstance(c, list) else c) for x, c in ns.items() if x != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[4]["vars"]["cov"] == 2 and TRACE[5]["vars"]["first"] == 4.5 and TRACE[7]["vars"]["share"] == 0.9
for step, note in zip(TRACE, [
        "Four days: cups of chai and samosas sold (in tens).",
        "Subtract the mean of each column. It's 10 in both.",
        "The variance of the chai column.",
        "The samosas vary just as much.",
        "Both rise and fall together: a positive covariance.",
        "Because both variances are equal, the first eigenvalue is simply variance + covariance (direction: the diagonal).",
        "The second one is variance - covariance.",
        "One single number per day keeps 90% of the variance."]):
    step["note"] = note

CODE_POWER = """import math

days = [(12, 11), (8, 9), (11, 12), (9, 8)]
n = len(days)
mean = [sum(d[j] for d in days) / n for j in (0, 1)]
rows = [[d[0] - mean[0], d[1] - mean[1]] for d in days]
S = [[sum(r[i] * r[j] for r in rows) / n for j in (0, 1)] for i in (0, 1)]
print('covariance matrix:', S)

u = [1.0, 0.0]                           # any starting direction
for step in range(1, 6):                 # multiply by S again and again: u turns towards the main direction
    v = [S[0][0] * u[0] + S[0][1] * u[1], S[1][0] * u[0] + S[1][1] * u[1]]
    length = math.hypot(*v)
    u = [v[0] / length, v[1] / length]
    spread = sum((r[0] * u[0] + r[1] * u[1]) ** 2 for r in rows) / n
    print(f'step {step}: direction ({u[0]:.4f}, {u[1]:.4f})   variance along it: {spread:.4f}')"""

CODE_HIDDEN = """import math, random
random.seed(0)

# six columns in the notebook, but behind them there are only two real causes: the weather and the holidays
rows = []
for _ in range(400):
    heat, holiday = random.gauss(0, 1), random.gauss(0, 1)
    clean = [heat, -heat, 0.8 * heat, holiday, 0.9 * holiday, 0.6 * heat + 0.6 * holiday]
    rows.append([c + random.gauss(0, 0.2) for c in clean])

d = 6
means = [sum(r[j] for r in rows) / 400 for j in range(d)]
S = [[sum((r[i] - means[i]) * (r[j] - means[j]) for r in rows) / 400 for j in range(d)] for i in range(d)]
total = sum(S[j][j] for j in range(d))

so_far = 0
print('component   variance   share   together')
for k in range(1, d + 1):
    u = [random.gauss(0, 1) for _ in range(d)]
    for _ in range(500):                 # power iteration, as above
        v = [sum(S[i][j] * u[j] for j in range(d)) for i in range(d)]
        length = math.sqrt(sum(x * x for x in v))
        u = [x / length for x in v]
    value = sum(u[i] * S[i][j] * u[j] for i in range(d) for j in range(d))
    S = [[S[i][j] - value * u[i] * u[j] for j in range(d)] for i in range(d)]     # remove what's been found
    so_far += value
    print(f'{k:>9}   {value:>8.3f}   {value / total:>5.1%}   {so_far / total:>8.1%}  ' + '#' * round(40 * value / total))"""

OUT_POWER, OUT_HIDDEN = run(CODE_POWER), run(CODE_HIDDEN)
print(OUT_POWER, OUT_HIDDEN, sep="\n")

CODE_LOST = """import math, random
random.seed(2)
# two types of apples: the size varies a lot, but only the colour tells the types apart
apples = [(random.gauss(0, 3), random.gauss(0.5 if i % 2 else -0.5, 0.15), i % 2) for i in range(400)]

n = len(apples)
ms, mc = sum(a[0] for a in apples) / n, sum(a[1] for a in apples) / n
rows = [(s - ms, c - mc, t) for s, c, t in apples]
vs, vc = sum(r[0] ** 2 for r in rows) / n, sum(r[1] ** 2 for r in rows) / n
cov = sum(r[0] * r[1] for r in rows) / n

big = (vs + vc) / 2 + math.sqrt(((vs - vc) / 2) ** 2 + cov ** 2)       # sum and product, as in the lesson
small = vs + vc - big
length = math.hypot(cov, big - vs)
first = (cov / length, (big - vs) / length)
second = (-first[1], first[0])

for name, u, value in [('first', first, big), ('second', second, small)]:
    z = [r[0] * u[0] + r[1] * u[1] for r in rows]
    right = sum((v > 0) == bool(r[2]) for v, r in zip(z, rows)) / n
    print(f'{name:<6} component keeps {value / (big + small):>5.1%} of the variance and tells the types apart in {max(right, 1 - right):.0%} of the cases')"""
OUT_LOST = run(CODE_LOST)
print(OUT_LOST)

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import base64, zlib
import numpy as np


def fix_signs(V):
    # Given: a direction and its opposite are equally good. We choose the one whose largest entry is positive.
    top = np.abs(V).argmax(axis=1)
    return V * np.sign(V[np.arange(len(V)), top])[:, None]


def fit_pca(X):
    # TODO: 1. subtract the mean of each column  2. covariance matrix (divide by the number of rows)
    #       3. np.linalg.eigh gives eigenvalues (rising!) and eigenvectors (as COLUMNS)
    # Return (mean, V, variances): the largest variance first, the directions as ROWS of V (use fix_signs)
    pass


def fit_pca_svd(X):
    # TODO: the same result, but from np.linalg.svd(centred X, full_matrices=False), without a covariance matrix.
    # The variances are s ** 2 / number of rows.
    pass


def compress(X, mean, V, k):
    # TODO: the coordinates of each row along the first k directions
    pass


def rebuild(Z, mean, V):
    # TODO: back to the original features: the mean plus the directions, weighted with the coordinates in Z
    pass


def explained(variances):
    # TODO: the share of the total variance that the first 1, 2, 3, ... components keep together
    pass


def how_many(variances, share):
    # TODO: the smallest number of components that keep at least this share (allow a rounding error of 1e-12)
    pass


def rebuild_error(X, k):
    # TODO: compress to k numbers, rebuild, and return the mean (over the rows) of the squared distance to the original
    pass


# 200 images of handwritten digits with 8 x 8 pixels: 20 of each digit
# (E. Alpaydin, C. Kaynak: Optical Recognition of Handwritten Digits, UCI, CC BY 4.0)
DATA = """''' + DIGITS + '''"""
X = np.frombuffer(zlib.decompress(base64.b64decode(DATA)), dtype=np.uint8).reshape(-1, 64).astype(float)
y = np.repeat(np.arange(10), 20)


def show(images):
    for row in range(8):
        print("   ".join("".join(" .:*#"[int(np.clip(v / 3.3, 0, 4))] * 2 for v in image[8 * row:8 * row + 8]) for image in images))


def nearest_neighbour(Z):                                  # how often is the most similar OTHER image the same digit?
    D = ((Z[:, None] - Z[None]) ** 2).sum(axis=2)
    np.fill_diagonal(D, np.inf)
    return np.mean(y[D.argmin(axis=1)] == y)


if fit_pca(X) is not None and compress(X, *fit_pca(X)[:2], 2) is not None:
    mean, V, variances = fit_pca(X)
    print("components needed for 50%, 80%, 90%, 95%:", [how_many(variances, s) for s in (0.5, 0.8, 0.9, 0.95)], "of 64")
    print("a 3 with all 64 pixels, and rebuilt from 2, 8 and 20 numbers:")
    show([X[60]] + [rebuild(compress(X[60:61], mean, V, k), mean, V)[0] for k in (2, 8, 20)])
    print("nearest neighbour with all 64 pixels:", nearest_neighbour(X))
    for k in (2, 5, 10, 20):
        print(f"with {k:>2} components: {nearest_neighbour(compress(X, mean, V, k)):.3f}")
'''
M1_TESTS = """import numpy as np
_X = np.array([[12.0, 11], [8, 9], [11, 12], [9, 8]])
_p = fit_pca(_X)
assert _p is not None, 'fit_pca returns nothing yet'
assert np.allclose(_p[0], [10, 10]) and np.allclose(_p[2], [4.5, 0.5]), 'variances 4.5 and 0.5: largest first, divided by the number of rows'
assert np.allclose(_p[1][0], [0.5 ** 0.5] * 2) and abs(_p[1][1] @ _p[1][0]) < 1e-9, 'the first ROW of V is the diagonal, and the second one is perpendicular to it'
_r = np.random.default_rng(0)
_Q = _r.normal(size=(80, 5)) @ _r.normal(size=(5, 5)) + 7
_a, _b = fit_pca(_Q), fit_pca_svd(_Q)
assert _b is not None, 'fit_pca_svd returns nothing yet'
assert np.allclose(_a[1] @ _a[1].T, np.eye(5)) and (np.diff(_a[2]) <= 0).all()
_C = (_Q - _Q.mean(axis=0)) @ _a[1].T
assert np.allclose(_C.var(axis=0), _a[2]), 'each variance must belong to its direction. Are the eigenvectors the columns of the result of eigh?'
assert all(np.allclose(p, q) for p, q in zip(_a, _b)), 'both ways must give the same mean, directions and variances'"""
M2_TESTS = """import numpy as np
_X = np.array([[12.0, 11], [8, 9], [11, 12], [9, 8]])
_m, _V = np.array([10.0, 10]), np.array([[1.0, 1], [1, -1]]) / 2 ** 0.5
_Z = compress(_X, _m, _V, 1)
assert _Z is not None, 'compress returns nothing yet'
assert np.allclose(_Z, np.array([[3.0], [-3], [3], [-3]]) / 2 ** 0.5), 'subtract the mean first. One row per example, k columns'
assert rebuild(_Z, _m, _V) is not None, 'rebuild returns nothing yet'
assert np.allclose(rebuild(_Z, _m, _V), [[11.5, 11.5], [8.5, 8.5], [11.5, 11.5], [8.5, 8.5]]), 'do not forget to add the mean again'
assert np.allclose(rebuild(compress(_X, _m, _V, 2), _m, _V), _X), 'with all the components, nothing is lost'"""
M3_TESTS = """import numpy as np
assert explained(np.array([5.0, 3, 1, 1])) is not None, 'explained returns nothing yet'
assert np.allclose(explained(np.array([5.0, 3, 1, 1])), [0.5, 0.8, 0.9, 1])
assert how_many(np.array([5.0, 3, 1, 1]), 0.9) is not None, 'how_many returns nothing yet'
assert [how_many(np.array([5.0, 3, 1, 1]), s) for s in (0.4, 0.5, 0.81, 0.9, 1.0)] == [1, 1, 3, 3, 4], 'at least this share, counted from 1'
assert how_many(np.full(10, 0.1), 0.8) == 8 and how_many(np.full(10, 0.1), 0.9) == 9, 'allow a tiny rounding error: compare with share - 1e-12'
_r = np.random.default_rng(1)
_Q = _r.normal(size=(60, 4)) * np.array([4.0, 2, 1, 0.5]) + 3
_v = fit_pca(_Q)[2]
assert rebuild_error(_Q, 2) is not None, 'rebuild_error returns nothing yet'
for _k in (1, 2, 3, 4):
    assert abs(rebuild_error(_Q, _k) - _v[_k:].sum()) < 1e-9, 'the error is exactly the sum of the variances that were left out'"""
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, dict(_ns))
_demo = run(_sol + "\n" + "import base64, zlib\n" + APPLY_STARTER[APPLY_STARTER.index('DATA = """'):])
print(_demo)

U, W = "cos(a*3.14159265/180)", "sin(a*3.14159265/180)"
SHADOWS = [{"x": f"({p}*{U} + {q}*{W})*{U}", "y": f"({p}*{U} + {q}*{W})*{W}", "label": "shadow", "color": PURPLE} for p, q in ((2, 1), (0 - 2, 0 - 1), (1, 2), (0 - 1, 0 - 2))]
for _s in SHADOWS:
    for _k in ("x", "y"):
        _s[_k] = _s[_k].replace("-2*", "0 - 2*").replace("-1*", "0 - 1*").replace("(0 - 2*", "((0-2)*").replace("+ 0 - 1*", "+ (0-1)*").replace("(0 - 1*", "((0-1)*").replace("+ 0 - 2*", "+ (0-2)*")

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "un-pca",
    "slug": "03-principal-component-analysis",
    "title": "Principal Component Analysis",
    "glossary": [
        {"term": "principal component analysis", "definition": "A method that describes data with a few new features which keep as much variance as possible. Short: PCA."},
        {"term": "principal component", "definition": "A direction in which the data varies strongly. The first one has the largest variance of all."},
        {"term": "projection", "definition": "The shadow of a point on a line or a plane: the nearest point there."},
        {"term": "explained variance", "definition": "The share of the total variance that a component keeps."},
        {"term": "reconstruction error", "definition": "What's lost: the squared distance between the original and the version rebuilt from a few numbers."},
        {"term": "dimensionality reduction", "definition": "Describing the same examples with fewer features."},
        {"term": "whitening", "definition": "Dividing each PCA coordinate by its standard deviation, so that all have the variance 1."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "The Shadow of the Teapot",
                 "content": "In the evening, the lamp throws the shadow of the teapot onto the wall. Meena's niece turns the pot in her hands.\n\nFrom the front, the shadow is just a round blob. It could be anything: a ball, a melon. Then she turns it to the side. Now there's a handle, a belly, a spout. \"*That's* a teapot!\" shouts a child.\n\nThe pot has three dimensions, the shadow only two. Something always gets lost. But *how much* depends on the direction from which you look.\n\n\"It's the same with my notebook,\" says Meena. \"Twenty columns: chai, samosas, sugar, cups washed, people at the bench. On busy days, all of them go up. On quiet days, all of them go down. Actually, it's only *one* number, written down twenty times.\"\n\n**Principal component analysis** looks for the best direction for the lamp: the shadow in which the data remains as recognisable as possible."},
                {"id": "u-map", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Five parts, from the shadow to the matrix",
                          "body": "PCA connects nearly everything from Part A: projections, covariance, eigenvectors, Lagrange, SVD. So it's a good test of how firmly these are in place, and a good moment to refresh them. Five parts:\n\n1. **The shadow:** four days on three different walls, measured by hand.\n2. **The covariance matrix:** one small table that knows the shadow in *every* direction.\n3. **Eigenvectors:** the special directions, found in three ways.\n4. **Compress and rebuild:** a complete example, real images, and the SVD.\n5. **Traps:** units, lost classes, and curved data.\n\nIf eigenvectors feel far away, read A3.2 again before part 3. A good place for a break is after part 2."}},
                {"id": "u-idea", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Few new features instead of many old ones",
                          "body": "**[[dimensionality reduction]]** describes the same examples with fewer numbers. What's that good for?\n\n- To *see* data with 50 features, you need 2.\n- Many features say nearly the same. That costs time and memory.\n- With many features, distances lose their meaning (B3.1).\n\n**[[principal component analysis]]** (PCA) looks for new features that are mixtures of the old ones: for example $0.7 \\cdot$ chai $+ \\,0.7\\cdot$ samosas. The first one keeps as much variance as possible. The second one is perpendicular to it, and keeps as much as possible of the rest, and so on. These directions are called **[[principal component]]**s."}},
                {"id": "u-viz-shadow", "type": "visualizer", "title": "Part 1: Turn the wall",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -3, "max": 3, "label": "chai (minus the mean)"},
                     "y": {"min": -3, "max": 3, "label": "samosas (minus the mean)"},
                     "params": [{"name": "a", "min": 5, "max": 175, "step": 10, "value": 15, "label": "direction in degrees"}],
                     "functions": [{"expr": f"x*{W}/{U}", "label": "the wall", "color": GREY, "dashed": True}],
                     "points": [{"x": str(p), "y": str(q), "label": "day", "color": ORANGE} for p, q in ((2, 1), ("0-2", "0-1"), (1, 2), ("0-1", "0-2"))] + SHADOWS,
                     "instructions": "The orange points are four days, and the purple ones their shadows on the line. Turn the line. At 45 degrees, the shadows are spread out the most, and lie closest to the orange points. At 135 degrees, they're crowded in the middle: there, all the days look nearly the same."}}},
                {"id": "u-we-shadow", "type": "worked-example", "title": "One day and its shadow",
                 "data": [
                     {"label": "The day", "content": "Compared with the mean, 2 units more chai and 1 unit more samosas: $\\mathbf{x} = (2, 1)$."},
                     {"label": "The wall", "content": "We choose the direction $\\mathbf{u} = (0.6,\\ 0.8)$. Its length is $\\sqrt{0.36 + 0.64} = 1$."},
                     {"label": "Where does the shadow fall?", "content": "$z = 0.6 \\cdot 2 + 0.8 \\cdot 1 = 2$. So it's 2 steps along the wall, at the point $2 \\cdot (0.6, 0.8) = (1.2,\\ 1.6)$."},
                     {"label": "What's lost?", "content": "The way from the shadow back to the day: $(2, 1) - (1.2, 1.6) = (0.8,\\ -0.6)$. Its length is $1$."},
                     {"label": "Pythagoras", "content": "Kept: $2^2 = 4$. Lost: $1^2 = 1$. Together $5$, and that's $2^2 + 1^2$, the squared length of the day itself ✓."}],
                 "meta": {"insight": "The 5 belongs to the day, and no wall can change it. You can only decide how it's divided into kept and lost. More on one side always means less on the other."}},
                {"id": "u-we-walls", "type": "worked-example", "title": "Four days, three walls",
                 "data": [
                     {"label": "The days", "content": "$(2, 1)$, $(-2, -1)$, $(1, 2)$ and $(-1, -2)$. Altogether, there's $5 + 5 + 5 + 5 = 20$ to be divided, so 5 per day."},
                     {"label": "Wall 1: only chai", "content": "Direction $(1, 0)$. The shadows are $2, -2, 1, -1$. The variance is $\\frac{4 + 4 + 1 + 1}{4} = 2.5$. Half is kept."},
                     {"label": "Wall 2: (0.6, 0.8)", "content": "The shadows are $2, -2, 2.2, -2.2$. The variance is $\\frac{4 + 4 + 4.84 + 4.84}{4} = 4.42$. Much better."},
                     {"label": "Wall 3: the diagonal", "content": "The shadows are $2.12, -2.12, 2.12, -2.12$. The variance is $4.5$. Better still, but only a little."},
                     {"label": "What does it look like?", "content": "On wall 3, you can clearly see two busy days and two quiet ones. But $(2, 1)$ and $(1, 2)$ fall on the same place: you can't tell them apart any more."}],
                 "meta": {"insight": "Is there an even better wall? We could go on trying for ever. The next two parts show how to find the best one without trying."}},
                {"id": "u-max", "type": "callout",
                 "data": {"variant": "definition", "label": "Part 2: Largest variance, smallest loss",
                          "body": "Subtract the mean from each feature. The shadow of an example $\\mathbf{x}$ on a direction $\\mathbf{u}$ of length 1 (its **[[projection]]**, A2) is the number $z = \\mathbf{u}^T\\mathbf{x}$.\n\nWe look for the direction with the largest variance of these numbers. If $S$ is the covariance matrix (A5), the variance along $\\mathbf{u}$ is\n\n$$\\mathbf{u}^T S\\, \\mathbf{u}.$$\n\nThere's a second way to say it: look for the line that the points are *closest* to. Both give the same answer! What a point has in the direction of the line, it can't have away from it (Pythagoras). The total stays the same, so more variance means less loss."}},
                {"id": "u-we-cov", "type": "worked-example", "title": "Why the covariance matrix knows every shadow",
                 "data": [
                     {"label": "The matrix", "content": "For the four days: $S = \\begin{pmatrix} 2.5 & 2 \\\\ 2 & 2.5 \\end{pmatrix}$. The variances are on the diagonal, and the covariance is beside it."},
                     {"label": "A new wall", "content": "$\\mathbf{u} = (0.6, 0.8)$. We want the variance of the shadows, but without calculating the four shadows again."},
                     {"label": "Multiply once", "content": "$S\\mathbf{u} = (2.5 \\cdot 0.6 + 2 \\cdot 0.8,\\;\\; 2 \\cdot 0.6 + 2.5 \\cdot 0.8) = (3.1,\\ 3.2)$."},
                     {"label": "Multiply again", "content": "$\\mathbf{u}^T(S\\mathbf{u}) = 0.6 \\cdot 3.1 + 0.8 \\cdot 3.2 = 1.86 + 2.56 = 4.42$. The same as before ✓."},
                     {"label": "Why does it work?", "content": "One squared shadow is $(u_1x_1 + u_2x_2)^2 = u_1^2x_1^2 + 2u_1u_2x_1x_2 + u_2^2x_2^2$. Take the average over all days: $u_1^2 \\cdot 2.5 + 2u_1u_2 \\cdot 2 + u_2^2 \\cdot 2.5$."},
                     {"label": "Look closely", "content": "Only the averages of $x_1^2$, $x_1x_2$ and $x_2^2$ are needed. And exactly these are in the matrix!"}],
                 "meta": {"insight": "It doesn't matter whether there are four days or four million: three numbers are enough for every possible wall. That's why you calculate the matrix once, and then work only with it."}},
                {"id": "u-qc-var", "type": "quick-check",
                 "data": {"question": "The covariance matrix is $S = \\begin{pmatrix} 3 & 1 \\\\ 1 & 3 \\end{pmatrix}$. What's the variance of the shadows along $\\mathbf{u} = (1, 0)$?",
                          "format": "numeric", "answer": "3", "tolerance": 0.001, "explanation": "$S\\mathbf{u} = (3, 1)$, and $\\mathbf{u}^TS\\mathbf{u} = 3$. That's simply the variance of the first feature."}},
                {"id": "u-eig", "type": "callout",
                 "data": {"variant": "theorem", "label": "Part 3: The answer is eigenvectors",
                          "body": "The best directions are the **eigenvectors** of the covariance matrix (A3), and the variances along them are the **eigenvalues**:\n\n$$S\\,\\mathbf{u}_k = \\lambda_k\\,\\mathbf{u}_k, \\qquad \\lambda_1 \\ge \\lambda_2 \\ge \\dots$$\n\nThe recipe:\n\n1. Subtract the mean of each feature.\n2. Compute the covariance matrix $S$.\n3. Find its eigenvalues and eigenvectors.\n4. Keep the $k$ directions with the largest eigenvalues.\n\nSince $S$ is symmetric, the directions are always perpendicular to each other.",
                          "proof": "Maximize $\\mathbf{u}^TS\\mathbf{u}$ with the constraint $\\mathbf{u}^T\\mathbf{u} = 1$. The Lagrange condition (A6.4) is $2S\\mathbf{u} = 2\\lambda\\mathbf{u}$: an eigenvector! And the variance there is $\\mathbf{u}^TS\\mathbf{u} = \\lambda\\mathbf{u}^T\\mathbf{u} = \\lambda$. So take the largest eigenvalue."}},
                {"id": "u-we-turn", "type": "worked-example", "title": "What a matrix does to an arrow",
                 "data": [
                     {"label": "Take any arrow", "content": "$S \\cdot (1, 0) = (2.5,\\ 2)$. The arrow has become longer, and it has *turned* towards the diagonal."},
                     {"label": "Another one", "content": "$S \\cdot (0.6, 0.8) = (3.1,\\ 3.2)$. Turned again, a little closer to the diagonal."},
                     {"label": "The special one", "content": "$S \\cdot (1, 1) = (4.5,\\ 4.5)$. Not turned at all! Only $4.5$ times as long."},
                     {"label": "The second special one", "content": "$S \\cdot (1, -1) = (0.5,\\ -0.5)$. The same direction, half as long."},
                     {"label": "Names", "content": "The directions that aren't turned are the eigenvectors, and the factors $4.5$ and $0.5$ are the eigenvalues."}],
                 "meta": {"insight": "Why should just these be the best walls? At the best wall, a small turn no longer improves anything. If $S\\mathbf{u}$ pointed anywhere else, it would show you in which direction to turn in order to gain more variance. Only when it points along $\\mathbf{u}$ itself is there nothing left to gain."}},
                {"id": "u-viz-turn", "type": "visualizer", "title": "Find the direction that isn't turned",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -6.5, "max": 6.5, "label": "first feature"}, "y": {"min": -4, "max": 6, "label": "second feature"},
                     "params": [{"name": "a", "min": 1, "max": 179, "step": 1, "value": 70, "label": "direction in degrees"}],
                     "functions": [{"expr": "x*sin(a*3.14159265/180)/cos(a*3.14159265/180)", "label": "your direction", "color": ORANGE, "dashed": True},
                                   {"expr": "x*(2*cos(a*3.14159265/180) + 2*sin(a*3.14159265/180))/(5*cos(a*3.14159265/180) + 2*sin(a*3.14159265/180))", "label": "after the matrix", "color": PURPLE}],
                     "points": [{"x": "cos(a*3.14159265/180)", "y": "sin(a*3.14159265/180)", "label": "your arrow (length 1)", "color": ORANGE},
                                {"x": "5*cos(a*3.14159265/180) + 2*sin(a*3.14159265/180)", "y": "2*cos(a*3.14159265/180) + 2*sin(a*3.14159265/180)", "label": "after the matrix", "color": PURPLE}],
                     "instructions": "This time, the matrix is $\\begin{pmatrix} 5 & 2 \\\\ 2 & 2 \\end{pmatrix}$. Turn the orange arrow until both lines lie on top of each other. That happens twice: near 27 degrees, where the purple point is 6 away from the centre, and near 117 degrees, where it's only 1 away. These are the two eigenvectors, and 6 and 1 are the eigenvalues. The next example but one calculates them."}}},
                {"id": "u-we", "type": "worked-example", "title": "Four days, from two numbers to one",
                 "data": [
                     {"label": "Data", "content": "Chai and samosas (in tens): $(12, 11)$, $(8, 9)$, $(11, 12)$, $(9, 8)$. The mean is $(10, 10)$."},
                     {"label": "Centred", "content": "$(2, 1)$, $(-2, -1)$, $(1, 2)$, $(-1, -2)$."},
                     {"label": "Covariance matrix", "content": "Both variances are $\\frac{4 + 4 + 1 + 1}{4} = 2.5$, and the covariance is $\\frac{2 + 2 + 2 + 2}{4} = 2$."},
                     {"label": "Eigenvalues", "content": "$2.5 + 2 = 4.5$ with the direction $\\frac{1}{\\sqrt2}(1, 1)$, and $2.5 - 2 = 0.5$ with $\\frac{1}{\\sqrt2}(1, -1)$."},
                     {"label": "Compress", "content": "The first day becomes the single number $\\frac{2 + 1}{\\sqrt2} \\approx 2.12$."},
                     {"label": "Rebuild", "content": "$(10, 10) + 2.12 \\cdot \\frac{1}{\\sqrt2}(1, 1) = (11.5, 11.5)$ instead of $(12, 11)$."}],
                 "meta": {"insight": "The first component means \"a busy day\". It keeps 4.5 of 5, so 90% of the variance. What's lost is the small difference between chai and samosas."}},
                {"id": "u-we-uneven", "type": "worked-example", "title": "When the variances aren't equal",
                 "data": [
                     {"label": "The matrix", "content": "$S = \\begin{pmatrix} 5 & 2 \\\\ 2 & 2 \\end{pmatrix}$. Chai varies more than samosas. Now the diagonal is no longer the answer, so we have to calculate."},
                     {"label": "Two facts from A3", "content": "The eigenvalues add up to the sum of the diagonal: $5 + 2 = 7$. Their product is the determinant: $5 \\cdot 2 - 2 \\cdot 2 = 6$."},
                     {"label": "Find the numbers", "content": "Which two numbers have the sum 7 and the product 6? $6$ and $1$."},
                     {"label": "The first direction", "content": "$S\\mathbf{u} = 6\\mathbf{u}$. The first line says $5u_1 + 2u_2 = 6u_1$, so $u_1 = 2u_2$. That's $(2, 1)$. Check: $S \\cdot (2, 1) = (12, 6)$ ✓."},
                     {"label": "Length 1", "content": "$\\mathbf{u}_1 = \\frac{1}{\\sqrt5}(2, 1)$."},
                     {"label": "The second one", "content": "Perpendicular to it: $\\frac{1}{\\sqrt5}(1, -2)$. Check: $S \\cdot (1, -2) = (1, -2)$ ✓, so the eigenvalue is 1."},
                     {"label": "Meaning", "content": "The first direction keeps $\\frac67 \\approx 86\\%$. It's still \"a busy day\", but chai counts twice as much as samosas."}],
                 "meta": {"insight": "With two features, this always works with sum and product. With 64 features, nobody does it by hand. Then the computer uses a trick that's even simpler."}},
                {"id": "u-we-power", "type": "worked-example", "title": "The trick: just multiply again and again",
                 "data": [
                     {"label": "The idea", "content": "Each multiplication turns an arrow a little towards the main direction. So let's do it several times!"},
                     {"label": "Start anywhere", "content": "$(1, 0)$, with the matrix of the four days, $\\begin{pmatrix} 2.5 & 2 \\\\ 2 & 2.5 \\end{pmatrix}$."},
                     {"label": "First time", "content": "$(2.5,\\ 2)$. Bring it to the length 1: $(0.78,\\ 0.62)$."},
                     {"label": "Second time", "content": "After multiplying and shortening: $(0.72,\\ 0.70)$."},
                     {"label": "Third time", "content": "$(0.71,\\ 0.71)$. That's the diagonal, to two decimals."},
                     {"label": "Why so fast?", "content": "Each arrow is a mixture of both eigenvectors. One part grows by $4.5$ each time, and the other only by $0.5$. So the wrong part shrinks to a ninth, compared with the right one, in every step."}],
                 "meta": {"insight": "This is called power iteration. If the two largest eigenvalues are nearly equal, it takes much longer, because then neither of them wins clearly. You'll find it as code in the next stage."}},
                {"id": "u-viz-power", "type": "visualizer", "title": "How quickly does the wrong part disappear?",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 30, "label": "number of multiplications"}, "y": {"min": 0, "max": 1.05, "label": "wrong part compared with the right one"},
                     "params": [{"name": "r", "min": 0.02, "max": 0.98, "step": 0.02, "value": 0.12, "label": "second eigenvalue divided by the first"}, {"name": "n", "min": 0, "max": 30, "step": 1, "value": 2, "label": "multiplications"}],
                     "functions": [{"expr": "exp(x*log(r))", "label": "what's still wrong", "color": PURPLE}, {"expr": "0.01", "label": "1%", "color": GREY, "dashed": True}],
                     "points": [{"x": "n", "y": "exp(n*log(r))", "label": "you", "color": ORANGE}],
                     "instructions": "In our example, the ratio is $\\frac{0.5}{4.5} \\approx 0.11$: after three steps, practically nothing is wrong any more. Set the ratio to $0.9$: even after 30 steps, about 4% are left. Google's first ranking of web pages was calculated in this way, too, with a matrix of millions of rows."}}},
                {"id": "u-viz-angle", "type": "visualizer", "title": "Variance for every direction",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 180, "label": "direction in degrees"},
                     "y": {"min": 0, "max": 5.2, "label": "variance"},
                     "params": [{"name": "c", "min": -2.5, "max": 2.5, "step": 0.1, "value": 2, "label": "covariance of the two features"},
                                {"name": "a", "min": 0, "max": 180, "step": 5, "value": 10, "label": "direction"}],
                     "functions": [{"expr": "2.5 + c*sin(2*x*3.14159265/180)", "label": "variance of the shadow (kept)", "color": PURPLE},
                                   {"expr": "2.5 - c*sin(2*x*3.14159265/180)", "label": "mean squared distance (lost)", "color": ORANGE, "dashed": True}],
                     "points": [{"x": "a", "y": "2.5 + c*sin(2*a*3.14159265/180)", "label": "you", "color": PURPLE}],
                     "instructions": "Kept and lost always add up to 5, the total variance. The peak is at 45 degrees with the height $4.5$: the first eigenvalue. The valley at 135 degrees is the second one, $0.5$. Now set the covariance to 0: the curve becomes flat. Then no direction is better than the others, and PCA can't save anything."}}},
                {"id": "u-fill", "type": "fill-step", "title": "Part 4, your turn: how much is kept?",
                 "data": {"steps": [
                     {"content": "Three features have the eigenvalues 6, 3 and 1."},
                     {"blank": True, "prompt": "The first component keeps this share of the variance: $\\;?$", "format": "numeric", "answer": "0.6", "tolerance": 0.001},
                     {"blank": True, "prompt": "The first two together keep $\\;?$", "format": "numeric", "answer": "0.9", "tolerance": 0.001},
                     {"blank": True, "prompt": "With two components, the mean reconstruction error is $\\;?$", "format": "numeric", "answer": "1"}],
                     "explanation": "The error is exactly the sum of the eigenvalues that were left out."}},
                {"id": "u-we-day", "type": "worked-example", "title": "Compress a day, rebuild it, and check the loss",
                 "data": [
                     {"label": "Given", "content": "The mean is $(20, 10)$, and the covariance matrix is the uneven one from part 3, with the first direction $\\frac{1}{\\sqrt5}(2, 1)$. A new day has $26$ chai and $11$ samosas."},
                     {"label": "Subtract the mean", "content": "$(26, 11) - (20, 10) = (6,\\ 1)$. Never forget this step!"},
                     {"label": "Compress", "content": "$z = \\frac{2 \\cdot 6 + 1 \\cdot 1}{\\sqrt5} = \\frac{13}{\\sqrt5} \\approx 5.81$. This one number is all that we store."},
                     {"label": "Rebuild", "content": "$\\frac{13}{\\sqrt5} \\cdot \\frac{1}{\\sqrt5}(2, 1) = \\frac{13}{5}(2, 1) = (5.2,\\ 2.6)$. Plus the mean: $(25.2,\\ 12.6)$."},
                     {"label": "The loss", "content": "$(26, 11) - (25.2, 12.6) = (0.8,\\ -1.6)$. Squared: $0.64 + 2.56 = 3.2$."},
                     {"label": "Where did it go?", "content": "The second coordinate would have been $\\frac{6 - 2}{\\sqrt5} \\approx 1.79$, and its square is $3.2$ ✓. Exactly the part that we threw away."}],
                 "meta": {"insight": "On an average day, the loss is as large as the second eigenvalue, 1. This day loses more, because it's unusual: much chai, but hardly more samosas. In B5.5, such a large loss becomes an alarm signal."}},
                {"id": "u-howmany", "type": "callout",
                 "data": {"variant": "definition", "label": "How many components?",
                          "body": "The **[[explained variance]]** of component $k$ is $\\frac{\\lambda_k}{\\sum_j \\lambda_j}$. Add up the shares from the largest to the smallest:\n\n- **To look at:** 2 or 3, simply because we can't draw more.\n- **To compress:** as many as are needed for, say, 90% or 95%.\n- **As a preparation for a model:** treat the number as a knob, and choose it by cross-validation.\n\nThe **[[reconstruction error]]** with $k$ components is the sum of the remaining eigenvalues. It's the smallest possible loss for any flat subspace with $k$ dimensions."}},
                {"id": "u-viz-digits", "type": "visualizer", "title": "Handwritten digits: 64 pixels, but how much information?",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 64, "label": "number of components"},
                     "y": {"min": 0, "max": 1.05, "label": "explained variance"},
                     "params": [{"name": "k", "min": 1, "max": 64, "step": 1, "value": 2, "label": "components"}],
                     "functions": [{"expr": CURVE, "label": "share of the variance kept", "color": PURPLE}, {"expr": "0.9", "label": "90%", "color": GREY, "dashed": True}],
                     "points": [{"x": "k", "y": CURVE.replace("x", "k"), "label": "you", "color": ORANGE}],
                     "instructions": f"These are the 200 small images of the Apply stage. Two components keep only about {round(100 * CUM[1])}% of the variance, 10 about {K10}%, and {K90} about 90%. The curve rises steeply at first and then flattens out: neighbouring pixels are strongly related, so many of the 64 say nearly the same."}}},
                {"id": "u-digits", "type": "comparison", "title": "The same images in numbers",
                 "data": {"headers": ["Components", "Variance kept", "The last one brings", "Variance lost"], "items": DIGIT_ROWS}},
                {"id": "u-svd", "type": "callout",
                 "data": {"variant": "key-idea", "label": "A second way to compute it: SVD",
                          "body": "You don't need the covariance matrix at all. The singular value decomposition (A3) of the *centred* data gives the same result directly:\n\n$$X = U\\,\\Sigma\\,V^T.$$\n\n- The rows of $V^T$ are the principal components.\n- The variances are $\\lambda_k = \\frac{\\sigma_k^2}{N}$ (many programs divide by $N - 1$).\n- The compressed data is $Z = XV_k = U_k\\Sigma_k$.\n\nThis is more accurate, because squaring the numbers loses digits. The covariance matrix, in turn, is faster if there are many examples and few features. scikit-learn's `PCA` chooses between the two by itself. For huge data, there's a randomized version that computes only the first few components."}},
                {"id": "u-we-svd", "type": "worked-example", "title": "The same four days with the SVD",
                 "data": [
                     {"label": "The data as a matrix", "content": "Four rows: $(2, 1), (-2, -1), (1, 2), (-1, -2)$. Already centred."},
                     {"label": "Without dividing", "content": "$X^TX = \\begin{pmatrix} 10 & 8 \\\\ 8 & 10 \\end{pmatrix}$. That's 4 times the covariance matrix, so the eigenvalues are 4 times as large, too: $18$ and $2$."},
                     {"label": "Singular values", "content": "They're the square roots: $\\sigma_1 = \\sqrt{18} \\approx 4.24$ and $\\sigma_2 = \\sqrt2 \\approx 1.41$."},
                     {"label": "Back to the variance", "content": "$\\frac{\\sigma_1^2}{N} = \\frac{18}{4} = 4.5$ ✓. The directions are the same."},
                     {"label": "A frequent mistake", "content": "The *share* of the variance is $\\frac{18}{18 + 2} = 90\\%$. If you take the singular values without squaring them, you get $\\frac{4.24}{4.24 + 1.41} = 75\\%$, which is wrong."}],
                 "meta": {"insight": "Two ways to the same place: covariance matrix plus eigenvectors, or the SVD directly. In code, the SVD needs one line."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "**Part 5: traps.** You describe people by their height in metres and their yearly income in rupees. You don't standardize. What will the first principal component be?",
                 "data": {"options": ["A mixture of both", "Practically only the income", "Practically only the height", "Their ratio"],
                          "answer": "Practically only the income.",
                          "explanation": "PCA looks for the largest variance. The income varies by many thousands, and the height by a few tenths. The first component would \"explain 99.99% of the variance\", and you'd have learned nothing. So standardize features with different units first."}},
                {"id": "u-viz-scale", "type": "visualizer", "title": "99% explained, and nothing understood",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 1, "max": 10, "label": "how many times larger the second feature varies"},
                     "y": {"min": 0, "max": 1.05, "label": "share of the first component"},
                     "params": [{"name": "r", "min": 0, "max": 0.95, "step": 0.05, "value": 0, "label": "real correlation of the features"},
                                {"name": "s", "min": 1, "max": 10, "step": 0.5, "value": 5, "label": "scale"}],
                     "functions": [{"expr": "0.5 + 0.5*sqrt((1 - x^2)^2 + 4*r^2*x^2)/(1 + x^2)", "label": "explained variance", "color": PURPLE}],
                     "points": [{"x": "s", "y": "0.5 + 0.5*sqrt((1 - s^2)^2 + 4*r^2*s^2)/(1 + s^2)", "label": "you", "color": ORANGE}],
                     "instructions": "With the correlation 0, the two features have nothing to do with each other. Still, the first component explains 96% as soon as one of them varies five times as much. That's only an effect of the units! At the scale 1 (standardized), the share shows the real relationship: 50% without correlation, and more with it."}}},
                {"id": "u-we-units", "type": "worked-example", "title": "Kilometres or metres?",
                 "data": [
                     {"label": "Two features", "content": "The distance to the customer and his order, both with the variance 1 and the correlation $0.5$. $S = \\begin{pmatrix} 1 & 0.5 \\\\ 0.5 & 1 \\end{pmatrix}$."},
                     {"label": "In kilometres", "content": "The eigenvalues are $1.5$ and $0.5$. The first component is the diagonal and keeps 75%. Both features count equally."},
                     {"label": "Now in metres", "content": "All the distances are 1,000 times larger. The variance becomes $1{,}000{,}000$, and the covariance $500$."},
                     {"label": "Again", "content": "The first component is practically $(1, 0)$, only the distance, and \"keeps\" $99.9999\\%$."},
                     {"label": "What has changed?", "content": "Nothing in the world. Only the unit! And still, one result says \"both belong together\", and the other one \"only the distance matters\"."}],
                 "meta": {"insight": "Dividing each feature by its standard deviation removes the units. Then PCA works with the *correlation* matrix. Only leave it out if all the features have the same unit and their different spread really means something, as with pixels."}},
                {"id": "u-counter", "type": "counterexample", "title": "Little variance can be the most important thing",
                 "meta": {"misconception": "The components with a small variance are only noise. I can safely drop them before training a classifier.",
                          "correction": "PCA doesn't know what you want to predict. Suppose two types of apples hardly differ in size, but the size itself varies a lot, and the tiny difference in *colour* tells them apart. PCA keeps the size and throws away the colour. After that, no classifier in the world can help you. So for prediction, always compare: with PCA and without. If you have labels, there are methods that use them, such as *linear discriminant analysis*, or simply a penalty like ridge (B2.4)."}},
                {"id": "u-read", "type": "callout",
                 "data": {"variant": "definition", "label": "Reading the components",
                          "body": "Each component is a list of weights, one per old feature. They tell you what it means:\n\n- $(0.7,\\; 0.7)$: both go up together. \"How busy was the day?\"\n- $(0.7,\\; -0.7)$: one goes up when the other goes down. \"Drinks or snacks?\"\n\nThe **sign is arbitrary**: $(0.7, 0.7)$ and $(-0.7, -0.7)$ are the same direction, and two programs can give opposite signs. Don't interpret \"negative\" as \"bad\".\n\nAnd be modest: often only the first two or three components have a clear meaning. The later ones have to be perpendicular to all the others, whether that makes sense or not."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "A dataset with two features has the eigenvalues 6 and 2. What share of the variance does the first component keep?",
                          "format": "numeric", "answer": "0.75", "tolerance": 0.001,
                          "explanation": "$\\frac{6}{6 + 2} = 0.75$."}},
                {"id": "u-table", "type": "comparison", "title": "PCA or choosing features?",
                 "data": {"headers": ["", "PCA", "Choosing features (e.g. lasso)"],
                          "items": [["New features", "mixtures of all the old ones", "a few of the old ones"],
                                    ["Uses the target", "no", "yes"],
                                    ["Readable", "with effort", "yes"],
                                    ["Must all be measured later?", "yes, every old feature", "no, only the chosen ones"],
                                    ["Related features", "are combined", "one is chosen"]]}},
                {"id": "u-pitfall-leak", "type": "pitfall",
                 "meta": {"misconception": "PCA doesn't use any labels, so I can apply it to all the data before I split it.",
                          "correction": "The mean and the directions are learned from data too. If the test data was involved, your result is a little too good (B1.2). Fit the PCA on the training data only, and apply exactly this mean and these directions to the validation and test data. In scikit-learn, a `Pipeline` does this for you, even within cross-validation (B6.1)."}},
                {"id": "u-pitfall-curve", "type": "pitfall",
                 "meta": {"misconception": "PCA finds every structure in the data.",
                          "correction": "It only knows *straight* directions. If the points lie on a spiral or a rolled-up sheet of paper, no flat shadow can unroll it. For curved structures, there's kernel PCA (with the trick from B3.4), autoencoders (the later part on generative models), and for pictures t-SNE and UMAP (B5.4). A frequent combination: first PCA down to 50 features, then one of these methods."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Four faces of the same idea",
                 "content": "**The best low-rank matrix.** PCA with $k$ components is the best approximation of the centred data by a matrix of rank $k$: $X \\approx Z V_k^T$. That's the theorem of Eckart and Young (A3).\n\n**A linear autoencoder.** Train a network that squeezes the input into $k$ numbers and then has to rebuild it, with the squared error and *without* any activation functions. It learns exactly the subspace of PCA. With activation functions, it can also follow curved structures.\n\n**A probability model.** *Probabilistic PCA* imagines that each example is made from $k$ hidden numbers, plus a little noise. The solution is PCA again, and it can be found with EM (B5.2). This version can deal with missing values, and gives a density.\n\n**k-means in disguise.** k-means also approximates $X$ by a product of two small matrices (B5.1). There, each row may use only one centre. In PCA, each row may mix all the directions.\n\n**[[whitening]].** Divide each coordinate $z_k$ by $\\sqrt{\\lambda_k}$. Then all the directions have the variance 1, and the features are uncorrelated. This helps some methods, but it also makes weak, noisy directions as loud as the strong ones.\n\n**How reliable are the directions?** If two eigenvalues are nearly equal, their directions can turn completely with a slightly different sample. Only the plane that they span together is then meaningful.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**Faces.** In 1991, Turk and Pentland described photos of faces by a few dozen numbers with PCA. The components look like ghostly faces and were called *eigenfaces*. For a decade, this was the starting point for face recognition.\n\n**A map of Europe.** In 2008, researchers applied PCA to genetic data from about 1,400 Europeans, with hundreds of thousands of features each. They drew the first two components, and the picture looked astonishingly like the map of Europe.\n\n**Removing noise.** Small random disturbances are spread over all the directions, but the signal lies in a few. Compress and rebuild, and a large part of the noise is gone.\n\n**Finding what doesn't fit.** If an example can only be rebuilt badly, it doesn't follow the usual pattern. That's a simple alarm for machines and sensors (B5.5).\n\n**Smaller language models.** The method LoRA adapts large models with changes of low rank. The idea that a big matrix can often be described by a few directions is the same as here.\n\n**A quick look inside.** What does a neural network \"think\"? People take the vectors from its inner layers and draw the first two components. That's often the first picture in such studies."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "PCA looks for new, perpendicular directions that keep as much variance as possible.",
                     "The largest variance and the smallest loss give the same directions.",
                     "They're the eigenvectors of the covariance matrix. The eigenvalues are the variances.",
                     "The SVD of the centred data gives the same result, and more accurately.",
                     "The error is the sum of the eigenvalues that you leave out.",
                     "Standardize features with different units, and fit the PCA on the training data only.",
                     "PCA doesn't know your target and can't unroll curved structures."],
                     "formulas": ["z = \\mathbf{u}^T(\\mathbf{x} - \\bar{\\mathbf{x}})",
                                  "S\\mathbf{u}_k = \\lambda_k\\mathbf{u}_k",
                                  "\\frac{\\lambda_1 + \\dots + \\lambda_k}{\\sum_j \\lambda_j}",
                                  "\\hat{\\mathbf{x}} = \\bar{\\mathbf{x}} + \\sum_k z_k\\mathbf{u}_k"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "From two columns to one",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 5, "variable": "first", "answer": "4.5"},
                                      {"atStep": 7, "variable": "share", "answer": "0.9"}]}},
                {"id": "r-code-power", "type": "runnable-code", "title": "Multiply until the direction stands still",
                 "data": {"code": CODE_POWER, "editable": True, "packages": [], "expectedOutput": OUT_POWER}},
                {"id": "r-code-hidden", "type": "runnable-code", "title": "Six columns, two causes",
                 "data": {"code": CODE_HIDDEN, "editable": True, "packages": [], "expectedOutput": OUT_HIDDEN}},
                {"id": "r-code-lost", "type": "runnable-code", "title": "The colour that got lost",
                 "data": {"code": CODE_LOST, "editable": True, "packages": [], "expectedOutput": OUT_LOST}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["The mean of the data is $(10, 10)$, and the first direction is $\\mathbf{u} = (0.6, 0.8)$.",
                                    "The new example is $\\mathbf{x} = (13, 14)$.",
                                    "Its first coordinate is $z = 0.6 \\cdot 13 + 0.8 \\cdot 14 = 19$.",
                                    "Rebuilt: $(10, 10) + 19 \\cdot (0.6, 0.8) = (21.4, 25.2)$."],
                          "errorLine": 2,
                          "explanation": "The mean wasn't subtracted. Correct: $z = 0.6 \\cdot 3 + 0.8 \\cdot 4 = 5$, and rebuilt $(13, 14)$. This example lies exactly on the line."}},
                {"id": "r-matching", "type": "matching", "title": "Match the term to its meaning",
                 "data": {"left": ["Eigenvector of the covariance matrix", "Eigenvalue", "Coordinate $z$", "Sum of the omitted eigenvalues", "Singular value squared, divided by $N$"],
                          "right": ["A direction (principal component)", "The variance along it", "The compressed value of one example", "The reconstruction error", "The variance, computed with SVD"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Direction, spread, position, loss, and a second way to compute the spread."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "What does the first principal component maximize?", "back": "The variance of the projected data."},
                     {"front": "What must you do before PCA?", "back": "Subtract the mean. With different units, also standardize."},
                     {"front": "What are the directions, mathematically?", "back": "Eigenvectors of the covariance matrix."},
                     {"front": "How large is the reconstruction error?", "back": "The sum of the eigenvalues left out."},
                     {"front": "Does PCA use labels?", "back": "No."},
                     {"front": "What does the sign of a component mean?", "back": "Nothing. A direction and its opposite are equally good."},
                     {"front": "What can't PCA do?", "back": "Unroll curved structures."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain with the shadow of the teapot what PCA does, and why something is always lost.",
                          "minChars": 80,
                          "modelAnswer": "A shadow shows a thing with fewer dimensions. Depending on the direction of the light, you recognise it well or not at all. PCA turns the light until the shadow of the data is as spread out as possible, because then the examples can be told apart best. Whatever points towards the lamp can't be seen in the shadow: that's the part that is lost, but PCA makes it as small as possible.",
                          "rubric": ["Fewer dimensions, like a shadow", "The direction with the greatest spread is chosen", "The part perpendicular to the wall is lost"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Two features have the variances 4 and 4 and the covariance $-3$. Find the eigenvalues, the first direction and its share of the variance. What does the first component mean if the features are \"hours at the stall\" and \"hours in the kitchen\"?",
                 "solution": "With equal variances, the directions are the two diagonals: $4 - 3 = 1$ for $(1, 1)$, and $4 + 3 = 7$ for $(1, -1)$. So the first component is $\\frac{1}{\\sqrt2}(1, -1)$ and keeps $\\frac78 = 87.5\\%$. It means \"more at the stall and less in the kitchen\", so how the work is divided. The second one, with only $12.5\\%$, is the total number of hours: it's nearly the same every day."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "A colleague has 40 features, reduces them to 5 components with 85% of the variance, and trains a classifier. The accuracy falls from 91% to 74%. \"But I only threw away 15%!\" he says. What do you explain to him?",
                 "solution": "The 15% are a share of the *variance*, not of the useful information. Precisely the features that separate the classes can vary little. PCA doesn't know the classes, so it couldn't protect them. He should check whether the features were standardized, try the number of components as a knob in cross-validation (10, 20, 40), and compare with a model with a penalty on all 40 features. PCA before a classifier is only a good idea if it helps on the validation data, or if it saves a lot of time."},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "1,000 images with 64 pixels each are compressed with 10 components. How many numbers must be stored in total? What's that as a share of the original?",
                 "solution": "10 coordinates per image: 10,000 numbers. In addition, 10 directions with 64 weights each (640), and the mean image (64). In total, 10,704 instead of 64,000 numbers, about 17%. The directions are stored only once. So the more images there are, the closer you get to $\\frac{10}{64} \\approx 16\\%$. With only 20 images, PCA would hardly be worth it: $200 + 704 = 904$ instead of 1,280."},
                {"id": "r-p4", "iconName": "calculator",
                 "instruction": "Do a complete PCA by hand. The covariance matrix is $\\begin{pmatrix} 6 & 2 \\\\ 2 & 3 \\end{pmatrix}$, and the mean is $(0, 0)$. Find both eigenvalues (with sum and product), the first direction, and its share of the variance. Then compress the example $(4, 2)$ to one number, and rebuild it. How large is the loss, and why?",
                 "solution": "**Eigenvalues:** the sum is $9$ and the product $18 - 4 = 14$. So $7$ and $2$.\n\n**Direction:** $6u_1 + 2u_2 = 7u_1$ gives $u_1 = 2u_2$, so $\\frac{1}{\\sqrt5}(2, 1)$. Check: $S \\cdot (2, 1) = (14, 7)$ ✓.\n\n**Share:** $\\frac79 \\approx 78\\%$.\n\n**Compress:** $z = \\frac{2 \\cdot 4 + 1 \\cdot 2}{\\sqrt5} = \\frac{10}{\\sqrt5} \\approx 4.47$.\n\n**Rebuild:** $\\frac{10}{5}(2, 1) = (4,\\ 2)$. Nothing is lost! The example lies exactly on the first direction. On average, though, an example loses 2, the second eigenvalue."},
                {"id": "r-p5", "iconName": "help",
                 "instruction": "Six features of a shop: number of customers, cups sold, income, temperature, rain (yes or no), and distance of the shop from the station. The first component has the weights $(0.57, 0.58, 0.57, 0.02, -0.08, 0.01)$, and the second one $(0.05, 0.06, 0.03, 0.70, -0.70, 0.02)$. Give both of them a name. What would you like to know before you use them to predict tomorrow's sales?",
                 "solution": "**First component:** customers, cups and income all go up together, and the rest hardly counts: \"how much is going on\". **Second component:** warm and dry on the one side, cool and wet on the other: \"the weather\". The distance from the station appears in neither: it probably never changes, or has nothing to do with the rest.\n\n**Before using them:** Were the features standardized? (Probably yes, otherwise the income would dominate.) How much do the two keep? And above all: the first component contains the *cups sold*, which is what you want to predict! For tomorrow, you don't know that number yet. So this column has to go before the PCA, or you have a leak (B6.1). The weather component would be useful, with the forecast for tomorrow."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "The eigenvalues are 6, 3 and 1. Which share of the variance does the first component keep?",
                     "answer": "0.6", "tolerance": 0.001, "hint": "Divide by the sum."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "The centred example is $(3, 4)$, and the direction $(0.6, 0.8)$. What's its coordinate $z$?",
                     "answer": "5", "tolerance": 0.001, "hint": "The dot product."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "The eigenvalues are $4.5$ and $0.5$. You keep one component. What's the mean squared reconstruction error?",
                     "answer": "0.5", "tolerance": 0.001, "hint": "What's left out?"},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "A singular value of the centred data is 30, and there are 100 examples. What's the variance of this component (divide by $N$)?",
                     "answer": "9", "tolerance": 0.001, "hint": "$\\frac{30^2}{100}$"},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "The eigenvalues are 5, 3, 1 and 1. How many components do you need for at least 90%?",
                     "answer": "3", "tolerance": 0.001, "hint": "50%, 80%, 90%, 100%"},
                    {"id": "pm-6", "type": "math-numerical",
                     "question": "A centred example is $(5, 0)$, and the direction $(0.6, 0.8)$. How much of its squared length is *lost*?",
                     "answer": "16", "tolerance": 0.001, "hint": "$z = 3$. The squared length is 25, and $z^2 = 9$ is kept."},
                    {"id": "pm-7", "type": "math-numerical",
                     "question": "The covariance matrix is $\\begin{pmatrix} 3 & 1 \\\\ 1 & 3 \\end{pmatrix}$. What's its largest eigenvalue?",
                     "answer": "4", "tolerance": 0.001, "hint": "The sum is 6 and the product 8."},
                    {"id": "pm-8", "type": "math-numerical",
                     "question": "The covariance matrix is $\\begin{pmatrix} 5 & 2 \\\\ 2 & 2 \\end{pmatrix}$. What's the variance of the shadows along $\\mathbf{u} = (0.6, 0.8)$?",
                     "answer": "5", "tolerance": 0.001, "hint": "$0.36 \\cdot 5 + 2 \\cdot 0.48 \\cdot 2 + 0.64 \\cdot 2$"},
                    {"id": "pm-9", "type": "math-numerical",
                     "question": "The singular values of the centred data are 4 and 3. What share of the variance does the first component keep?",
                     "answer": "0.64", "tolerance": 0.001, "hint": "Square them first."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `components_needed(eigenvalues, share)`: the smallest number of components that keep at least this share. The list may be unsorted.",
                     "initialCode": "def components_needed(eigenvalues, share):\n    # TODO\n    pass\n\nprint(components_needed([1, 5, 1, 3], 0.9))",
                     "solution": "def components_needed(eigenvalues, share):\n    so_far = 0\n    for k, value in enumerate(sorted(eigenvalues, reverse=True), start=1):\n        so_far += value\n        if so_far >= share * sum(eigenvalues) - 1e-9:\n            return k\n\nprint(components_needed([1, 5, 1, 3], 0.9))",
                     "expected": "3",
                     "tests": "assert components_needed([1, 5, 1, 3], 0.9) == 3\nassert components_needed([5, 3, 1, 1], 0.5) == 1\nassert components_needed([5, 3, 1, 1], 0.81) == 3\nassert components_needed([0.1] * 10, 0.7) == 7, 'allow a tiny rounding error'\nassert components_needed([2, 2], 1) == 2",
                     "hints": ["Sort in descending order, and add up until it's enough."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `rebuild_one(x, mean, u)`: compress one example to a single number along the direction `u` (length 1), and rebuild it. Return the rebuilt example, rounded to 3 decimals.",
                     "initialCode": "def rebuild_one(x, mean, u):\n    # TODO\n    pass\n\nprint(rebuild_one([12, 11], [10, 10], [0.5 ** 0.5, 0.5 ** 0.5]))",
                     "solution": "def rebuild_one(x, mean, u):\n    z = sum((xi - mi) * ui for xi, mi, ui in zip(x, mean, u))\n    return [round(mi + z * ui, 3) for mi, ui in zip(mean, u)]\n\nprint(rebuild_one([12, 11], [10, 10], [0.5 ** 0.5, 0.5 ** 0.5]))",
                     "expected": "[11.5, 11.5]",
                     "tests": "assert rebuild_one([12, 11], [10, 10], [0.5 ** 0.5, 0.5 ** 0.5]) == [11.5, 11.5]\nassert rebuild_one([13, 14], [10, 10], [0.6, 0.8]) == [13, 14], 'this example lies exactly on the line'\nassert rebuild_one([5, 7, 9], [1, 2, 3], [0, 1, 0]) == [1, 7, 3], 'only the second feature survives. The others become the mean'",
                     "hints": ["Subtract the mean, take the dot product, multiply by `u`, and add the mean again."]},
                    {"id": "pc-3", "type": "code-completion",
                     "instruction": "Write `main_direction(S, steps)`: the power iteration. `S` is a covariance matrix as a list of rows. Start with a vector full of ones, multiply by `S` and bring it to the length 1, `steps` times. Return the direction, rounded to 3 decimals.",
                     "initialCode": "import math\n\ndef main_direction(S, steps):\n    # TODO\n    pass\n\nprint(main_direction([[5, 2], [2, 2]], 50))",
                     "solution": "import math\n\ndef main_direction(S, steps):\n    u = [1.0] * len(S)\n    for _ in range(steps):\n        v = [sum(a * b for a, b in zip(row, u)) for row in S]\n        length = math.sqrt(sum(x * x for x in v))\n        u = [x / length for x in v]\n    return [round(x, 3) for x in u]\n\nprint(main_direction([[5, 2], [2, 2]], 50))",
                     "expected": "[0.894, 0.447]",
                     "tests": "assert main_direction([[5, 2], [2, 2]], 50) == [0.894, 0.447], 'the direction (2, 1), with the length 1'\nassert main_direction([[3, 0, 0], [0, 1, 0], [0, 0, 2]], 60) == [1, 0, 0], 'any number of features'\nassert main_direction([[4, 0], [0, 3]], 1) == [0.8, 0.6], 'after a single step, it is only on its way'",
                     "hints": ["Each entry of the new vector is the dot product of one row of `S` with `u`.", "Divide by the length after each multiplication, or the numbers become huge."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Two features are completely uncorrelated and both standardized. What does PCA bring?",
                     "options": ["One component with 100%", "It removes the noise", "Nothing: each direction keeps 50%", "It finds the classes"], "correctAnswer": 2,
                     "explanation": "PCA can only save something if features are related."},
                    {"id": "pcon-2", "question": "Two programs give the first component as $(0.6, 0.8)$ and as $(-0.6, -0.8)$. Who's right?",
                     "options": ["Both: it's the same line", "The first one, because it's positive", "The second one", "Neither"], "correctAnswer": 0,
                     "explanation": "Only the coordinates change their sign. Distances and variances stay the same."},
                    {"id": "pcon-3", "question": "Every example can be rebuilt perfectly from 3 components, although there are 20 features. What does that mean?",
                     "options": ["The PCA is wrong", "There are only 3 examples per class", "The features are independent", "The data lies in a flat space with 3 dimensions, and the other features follow from it"], "correctAnswer": 3,
                     "explanation": "The remaining 17 eigenvalues are 0. (That also happens if there are only 4 examples.)"},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements about PCA are true? Select all.",
             "options": ["The first component has the largest variance", "PCA uses the labels", "The components are perpendicular to each other", "It can unroll a spiral", "The data must be centred first"],
             "correctAnswer": [0, 2, 4],
             "explanation": "PCA is unsupervised and knows only straight directions."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "The eigenvalues are 8 and 2. What share of the variance does the first component keep?",
             "correctAnswer": "0.8", "tolerance": 0.001,
             "explanation": "$\\frac{8}{10} = 0.8$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "Components with a small variance never contain anything important for a prediction.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: PCA doesn't know the target. The decisive difference can lie in a direction with little variance."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "The centred example is $(5, 10)$, and the direction $(0.6, 0.8)$. What's its coordinate along this direction?",
             "correctAnswer": "11", "tolerance": 0.001,
             "explanation": "$3 + 8 = 11$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "Why should features with different units be standardized before PCA?",
             "options": ["Otherwise the eigenvalues are negative", "So that the mean is 1", "Because PCA needs whole numbers", "Otherwise the feature with the largest numbers determines the first component"], "correctAnswer": 3,
             "explanation": "PCA follows the variance, and that depends on the unit."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "The eigenvalues are 7, 2, $0.6$ and $0.4$. How many components do you need to keep at least 90%?",
             "correctAnswer": "2", "tolerance": 0.001,
             "explanation": "$\\frac{7 + 2}{10} = 0.9$. Two are enough."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This PCA gives a first direction that simply points from the origin to the middle of the data. What's missing?",
             "code": "U, s, V = np.linalg.svd(X, full_matrices=False)\nfirst = V[0]",
             "options": ["`full_matrices` must be `True`", "The mean of each feature must be subtracted first: `X - X.mean(axis=0)`", "`V[0]` must be `V[-1]`", "`s` must be squared first"], "correctAnswer": 1,
             "explanation": "Without centring, the largest \"variation\" is the distance of the whole cloud from the origin."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "The first component has the weights: chai $0.5$, samosas $0.5$, sugar $0.5$, washed cups $0.5$. How do you read it?",
             "options": ["The four features are unimportant", "Chai causes the washed cups", "How busy the day was: all four rise and fall together", "There are four groups of days"], "correctAnswer": 2,
             "explanation": "Equal weights with equal signs are typical for a common cause, or a general size."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps of a PCA.",
             "items": ["Choose the number of components by the explained variance", "Standardize or centre the features", "Compute the coordinates of the examples", "Compute the directions and variances with SVD"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Prepare, decompose, choose, project."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"What does PCA do, how is it computed, and what should you watch out for?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["It finds perpendicular directions with the largest variance, which is the same as the smallest reconstruction error, and describes the data with a few of them",
                               "The directions are the eigenvectors of the covariance matrix, or, more accurately, come from the SVD of the centred data; the eigenvalues give the explained variance",
                               "Standardize features with different units, fit only on the training data, and remember that it ignores the target and only finds linear structure"],
             "explanation": "The aim, the computation, and the traps."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**How many numbers does a digit need?** You get 200 real, handwritten digits, each with $8 \\times 8 = 64$ pixels. Build PCA from scratch, and find out how much of that is really needed.\n\n1. `fit_pca` and `fit_pca_svd`: two ways to the same directions.\n2. `compress` and `rebuild`: from 64 numbers to a few, and back again.\n3. `explained`, `how_many` and `rebuild_error`: how much gets lost?\n\nAt the end, a handwritten 3 appears four times: the original, and rebuilt from 2, 8 and 20 numbers. From when on can you recognise it? Then look at the last lines: how many components does the nearest-neighbour method need to be about as good as with all 64 pixels?",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Find the directions", "description": "Eigenvectors and SVD.", "tests": M1_TESTS},
                {"id": "m2", "title": "Compress and rebuild", "description": "A few numbers instead of many.", "tests": M2_TESTS},
                {"id": "m3", "title": "Measure the loss", "description": "Explained variance and reconstruction error.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
assert close(0.5 + 0.5 * 24 / 26, 0.96, 0.002)
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], (_q["id"], run(_q["solution"]))

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
print(SHADOWS[1]["x"])
