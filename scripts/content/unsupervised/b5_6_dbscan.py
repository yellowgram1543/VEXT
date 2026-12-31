"""
Generates B5.6 "DBSCAN & Hierarchical Clustering" (topics as in ISLP Ch. 12 and Géron Ch. 9, in our own words).

Run from the repo root (needs scikit-learn and scipy for the experiments):
    python3 scripts/content/unsupervised/b5_6_dbscan.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os
import warnings

import numpy as np

warnings.simplefilter("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SLUG = "06-dbscan-and-hierarchical-clustering"
OUT = os.path.join(ROOT, "src", "content", "modules", "unsupervised", "chapters", SLUG + ".json")
PURPLE, ORANGE, GREY, BLUE, DARK = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6", "#330C2F"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
near = lambda a, b, t=0.006: abs(a - b) < t


def scan(P, eps, m):
    """DBSCAN, slowly and clearly. Returns the labels, the core points, and one picture per wave."""
    P = np.atleast_2d(np.asarray(P, float).T).T
    N = [np.flatnonzero(np.linalg.norm(P - p, axis=1) <= eps + 1e-12) for p in P]
    core, lab, c, waves = [len(q) >= m for q in N], [-1] * len(P), 0, []
    for i in range(len(P)):
        if core[i] and lab[i] == -1:
            lab[i], front = c, [i]
            waves.append(list(lab))
            while front:
                new = []
                for p in front:
                    for q in N[p] if core[p] else []:
                        if lab[q] == -1:
                            lab[q] = c
                            new.append(q)
                front = new
                if new:
                    waves.append(list(lab))
            c += 1
    return lab, core, waves


ROW = [1, 2, 3, 4, 8, 9, 10, 14]
_l, _c, _ = scan(ROW, 1.5, 3)
assert _l == [0, 0, 0, 0, 1, 1, 1, -1] and [p for p, k in zip(ROW, _c) if k] == [2, 3, 9]
assert scan(ROW, 4, 3)[0] == [0] * 7 + [0] and scan(ROW, 0.9, 3)[0] == [-1] * 8
_kd = lambda P, k: sorted(sorted(abs(p - q) for q in P)[k] for p in P)
assert _kd(ROW, 2) == [1, 1, 1, 2, 2, 2, 2, 5]
_mid = [0, 1, 1.5, 2, 3.5, 5, 5.5, 6, 7]
_l, _c, _ = scan(_mid, 1.5, 4)
assert not _c[4] and _l == [0, 0, 0, 0, 0, 1, 1, 1, 1] and scan(_mid[::-1], 1.5, 4)[0][4] == 0
_dens = [0, 0.1, 0.2, 0.3, 1, 1.1, 1.2, 1.3, 10, 12, 14, 16]
assert scan(_dens, 0.5, 3)[0] == [0] * 4 + [1] * 4 + [-1] * 4 and scan(_dens, 2, 3)[0] == [0] * 8 + [1] * 4


def merges(P, link):
    G, out = [[p] for p in P], []
    f = {"single": min, "complete": max, "average": lambda v: sum(v) / len(v)}[link]
    while len(G) > 1:
        h, i, j = min((f([abs(a - b) for a in G[i] for b in G[j]]), i, j) for i in range(len(G)) for j in range(i + 1, len(G)))
        out.append((h, G[i], G[j]))
        G = [g for k, g in enumerate(G) if k not in (i, j)] + [G[i] + G[j]]
    return out


FIVE = [1, 2, 5, 7, 13]
assert [m[0] for m in merges(FIVE, "single")] == [1, 2, 3, 6] and [m[0] for m in merges(FIVE, "complete")] == [1, 2, 6, 12]
assert [m[0] for m in merges(FIVE, "average")] == [1, 2, 4.5, 9.25]
ward = lambda a, b: len(a) * len(b) / (len(a) + len(b)) * (np.mean(a) - np.mean(b)) ** 2
assert ward([1, 2], [5, 7]) == 20.25 and near(ward([5, 7], [13]), 32.67) and near(ward([1, 2], [13]), 88.17) and ward([1], [2]) == 0.5 and ward([5], [7]) == 2
assert near(ward([1, 2, 5, 7], [13]), 68.45) and near(sum((v - 5.6) ** 2 for v in FIVE), 91.2) and near(0.5 + 2 + 20.25 + 68.45, 91.2)
CHAIN = [0, 1, 2, 3, 4.5, 6, 7.5, 9, 10, 11, 12, 20]
assert [m[0] for m in merges(CHAIN, "single")][-1] == 8 and max(m[0] for m in merges(CHAIN, "single")[:-1]) == 1.5
assert 100000 ** 2 / 2 * 8 / 1e9 == 40

# ---------------------------------------------------------------------------
# Real experiments: 300 people, 20 repetitions
# ---------------------------------------------------------------------------
from scipy.cluster.hierarchy import linkage as sci_linkage
from sklearn.cluster import DBSCAN, HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture


def moons(n, r, noise=0.07):
    y, a = np.arange(n) % 2, r.random(n) * np.pi
    X = np.where(y[:, None] == 0, np.c_[np.cos(a), np.sin(a)], np.c_[1 - np.cos(a), 0.5 - np.sin(a)])
    return X + r.normal(0, noise, (n, 2)), y


def crowd(kind, r, n=300):
    if kind == "round":
        y = np.arange(n) % 3
        return np.array([[0, 0], [4, 0], [2, 3.5]])[y] + r.normal(0, 0.8, (n, 2)), y
    if kind == "wide":
        y = np.arange(n) % 3
        return np.array([[0, 0], [1.2, 0], [6, 0]])[y] + r.normal(0, 1, (n, 2)) * np.array([0.15, 0.15, 1.2])[y][:, None], y
    X, y = moons(n, r)
    if kind == "dust":
        k = n // 10
        X, y = np.r_[X, np.c_[r.uniform(-2, 3, k), r.uniform(-1.5, 2, k)]], np.r_[y, np.full(k, -1)]
    return X, y


def agree(y, l):
    """Adjusted Rand index. Points called noise count as groups of their own, so noise isn't rewarded as a group."""
    m, l = y >= 0, np.array(l)
    l = np.where(l < 0, 1000 + np.arange(len(l)), l)
    return adjusted_rand_score(y[m], l[m])


GRID = (0.05, 0.08, 0.1, 0.13, 0.16, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 1)
METHODS = [("k-means", lambda X, y, k: agree(y, KMeans(k, n_init=10, random_state=0).fit_predict(X))),
           ("Gaussian mixture", lambda X, y, k: agree(y, GaussianMixture(k, n_init=5, random_state=0).fit_predict(X))),
           ("single linkage", lambda X, y, k: agree(y, AgglomerativeClustering(k, linkage="single").fit_predict(X))),
           ("Ward", lambda X, y, k: agree(y, AgglomerativeClustering(k, linkage="ward").fit_predict(X))),
           ("DBSCAN, best radius", lambda X, y, k: max(agree(y, DBSCAN(eps=e, min_samples=5).fit_predict(X)) for e in GRID)),
           ("HDBSCAN", lambda X, y, k: agree(y, HDBSCAN(min_cluster_size=15).fit_predict(X)))]
RESULT = {name: [] for name, _ in METHODS}
for kind, k in (("round", 3), ("moons", 2), ("dust", 2), ("wide", 3)):
    worlds = [crowd(kind, np.random.default_rng(s)) for s in range(20)]
    for name, f in METHODS:
        RESULT[name].append(f"{np.mean([f(X, y, k) for X, y in worlds]):.2f}")
RESULT = [[k] + v for k, v in RESULT.items()]
print(*RESULT, sep="\n")
_X, _y = crowd("dust", np.random.default_rng(0))
SWEEP = []
for e in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.5):
    _l = DBSCAN(eps=e, min_samples=5).fit_predict(_X)
    SWEEP.append([str(e), str(_l.max() + 1), str(int((_l < 0).sum())), f"{agree(_y, _l):.2f}"])
print(SWEEP)
KD = np.sort(np.sort(np.linalg.norm(_X[:, None] - _X[None], axis=2), axis=1)[:, 4])
print("4th neighbour", [round(float(KD[int(q * 329)]), 2) for q in (0, .25, .5, .75, .9, .95, 1)])
_M, _t = moons(300, np.random.default_rng(0))
SIL = [silhouette_score(_M, _t), silhouette_score(_M, KMeans(2, n_init=10, random_state=0).fit_predict(_M))]
print("silhouette, truth and k-means", SIL)
assert [round(v, 2) for v in SIL] == [0.35, 0.52]
_far, _r = [], np.random.default_rng(0)
for d in (2, 10, 100):
    _P = _r.random((500, d))
    _D = np.sqrt(((_P[:, None] - _P[None]) ** 2).sum(2))
    _D[np.diag_indices(500)] = np.nan
    _far.append(round(float(np.nanmean(np.nanmin(_D, 1) / np.nanmax(_D, 1))), 2))
assert _far == [0.02, 0.3, 0.71]
for f, want in ((1, 2), (100, 0)):
    assert DBSCAN(eps=0.2, min_samples=5).fit_predict(_M * [1, f]).max() + 1 == want

# the picture book: DBSCAN spreads through 46 people at the river
_r = np.random.default_rng(3)
_a = np.linspace(0.05, np.pi - 0.05, 21)
RIVER = np.r_[np.c_[np.cos(_a), np.sin(_a)], np.c_[1 - np.cos(_a), 0.45 - np.sin(_a)]] + _r.normal(0, 0.03, (42, 2))
RIVER = np.round(np.r_[RIVER, [[-1.35, -0.6], [2.4, 1.1], [0.5, 1.6], [-0.2, -0.9]]], 2)
_order = np.r_[10, 0:10, 11:21, 31, 21:31, 32:46]
_lab, _core, WAVES = scan(RIVER[_order], 0.32, 3)
assert sorted(set(_lab)) == [-1, 0, 1] and _lab.count(-1) == 4 and _lab.count(0) == _lab.count(1) == 21
WAVES = [[-1] * 46] + WAVES
WAVES = WAVES[:1] + [w for i, w in enumerate(WAVES[1:]) if i % 2 == 0 or i == len(WAVES) - 2]
print("frames", len(WAVES))
_ends = [{"x": float(a), "y": float(b)} for a, b in RIVER[_order]]
FRAMES = [{"range": {"x": [-1.7, 2.7], "y": [-1.7, 2.7]}, "showGrid": False, "xAxisLabel": "along the river", "yAxisLabel": "across",
           "points": [{**p, "color": [PURPLE, ORANGE][c] if c >= 0 else (GREY if i < len(WAVES) - 1 else DARK), "radius": 5} for p, c in zip(_ends, w)]} for i, w in enumerate(WAVES)]

# twelve customers with a dendrogram that is drawn from the real merges
TWELVE = np.array([1, 1.6, 2.1, 3, 7, 7.5, 8.4, 9, 9.3, 15, 15.8, 17.0])


def tree(Z, n):
    """Line segments of a dendrogram. The leaves are already in order, because the values are sorted."""
    pos, top, seg = {i: i + 1.0 for i in range(n)}, {i: 0.0 for i in range(n)}, []
    for k, (a, b, h, _) in enumerate(Z):
        a, b = int(a), int(b)
        seg += [([pos[a], top[a]], [pos[a], h]), ([pos[b], top[b]], [pos[b], h]), ([pos[a], h], [pos[b], h])]
        pos[n + k], top[n + k] = (pos[a] + pos[b]) / 2, h
    return [{"from": [round(float(v), 3) for v in p], "to": [round(float(v), 3) for v in q], "color": PURPLE, "width": 3} for p, q in seg]


_Z12 = sci_linkage(TWELVE[:, None], "average")
H12 = [round(float(h), 2) for h in _Z12[:, 2]]
print("heights", H12)
_z = lambda link: tree(sci_linkage(np.array(FIVE, float)[:, None], link), 5)
LEAVES = [{"x": i + 1, "y": 0, "label": str(v), "color": DARK, "radius": 4} for i, v in enumerate(FIVE)]

TRACE_CODE = """people = [1, 2, 3, 4, 8, 9, 10, 14]
near = [sum(abs(p - q) <= 1.5 for q in people) for p in people]
core = [p for p, k in zip(people, near) if k >= 3]
cores = len(core)
reached = [p for p in people if any(abs(p - c) <= 1.5 for c in core)]
border = len(reached) - cores
noise = len(people) - len(reached)"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {k: (list(v) if isinstance(v, list) else v) for k, v in ns.items() if k != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
for step, note in zip(TRACE, ["Eight people along a path (positions in metres).", "How many people are within 1.5 metres of each one? Everybody counts themselves, too.", "Whoever has at least 3 passes the news on.", "Three core points.", "Who hears it from a core point? (The core points themselves are included.)", "They hear it, but don't pass it on.", "And one person never hears anything."]):
    step["note"] = note
assert TRACE[3]["vars"]["cores"] == 3 and TRACE[5]["vars"]["border"] == 4 and TRACE[6]["vars"]["noise"] == 1

CODE_DBSCAN = """import numpy as np
rng = np.random.default_rng(0)
a = rng.random(150) * np.pi
river = np.r_[np.c_[np.cos(a), np.sin(a)], np.c_[1 - np.cos(a), 0.5 - np.sin(a)]] + rng.normal(0, 0.07, (300, 2))
dust = np.c_[rng.uniform(-2, 3, 30), rng.uniform(-1.5, 2, 30)]
X = np.r_[river, dust]                                   # two curved crowds, and 30 people walking about

def dbscan(X, eps, min_samples):
    near = [np.flatnonzero(np.linalg.norm(X - x, axis=1) <= eps) for x in X]
    labels, cluster = np.full(len(X), -1), 0
    for i in range(len(X)):
        if labels[i] != -1 or len(near[i]) < min_samples:
            continue
        labels[i], todo = cluster, [i]
        while todo:
            p = todo.pop()
            if len(near[p]) >= min_samples:              # only core points pass it on
                for q in near[p]:
                    if labels[q] == -1:
                        labels[q] = cluster
                        todo.append(q)
        cluster += 1
    return labels

for eps in (0.05, 0.1, 0.2, 0.3, 0.6):
    labels = dbscan(X, eps, 5)
    sizes = np.sort(np.bincount(labels[labels >= 0]))[::-1][:4]
    print(f'eps {eps:<4}: {labels.max() + 1:>2} groups, largest {sizes}, noise {(labels < 0).sum()}')"""

CODE_TREE = """people = [1, 2, 5, 7, 13]

def distance(A, B, link):
    pairs = [abs(a - b) for a in A for b in B]
    return {'single': min(pairs), 'complete': max(pairs), 'average': sum(pairs) / len(pairs)}[link]

for link in ('single', 'complete', 'average'):
    groups = [[p] for p in people]
    print(link)
    while len(groups) > 1:
        height, i, j = min((distance(groups[i], groups[j], link), i, j)
                           for i in range(len(groups)) for j in range(i + 1, len(groups)))
        print(f'   height {height:<5} {groups[i]} + {groups[j]}')
        merged = groups[i] + groups[j]
        groups = [g for k, g in enumerate(groups) if k not in (i, j)] + [merged]"""

CODE_LIB = """import numpy as np
from sklearn.cluster import DBSCAN, AgglomerativeClustering
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(1)
minutes = np.r_[rng.normal(5, 1, 60), rng.normal(30, 4, 40), rng.uniform(0, 60, 5)]
rupees  = np.r_[rng.normal(900, 40, 60), rng.normal(300, 60, 40), rng.uniform(0, 1500, 5)]
X = np.c_[minutes, rupees]                               # 60 quick big orders, 40 slow small ones, 5 odd ones

Z = StandardScaler().fit_transform(X)                    # 1. scale
d = np.sort(NearestNeighbors(n_neighbors=5).fit(Z).kneighbors(Z)[0][:, -1])
print('distance to the 4th neighbour:', d[[0, 50, 80, 95, 100, 104]].round(2))    # 2. look for the bend

for name, data, eps in (('scaled, eps 0.3', Z, 0.3), ('NOT scaled, eps 0.3', X, 0.3)):
    labels = DBSCAN(eps=eps, min_samples=5).fit_predict(data)                      # 3. run it
    print(f'{name:<20} groups {np.bincount(labels[labels >= 0])}  noise {(labels < 0).sum()}')

labels = AgglomerativeClustering(n_clusters=2, linkage='ward').fit_predict(Z)
print('Ward, 2 groups      ', np.bincount(labels), '(no noise: everybody has to join in)')"""

OUT_DBSCAN, OUT_TREE, OUT_LIB = run(CODE_DBSCAN), run(CODE_TREE), run(CODE_LIB)
print(OUT_DBSCAN, OUT_TREE, OUT_LIB, sep="\n\n")

APPLY_STARTER = '''import numpy as np


def roles(X, eps, min_samples):
    # TODO: a list with "core", "border" or "noise" for each row of X.
    # A point counts as its own neighbour. "Within eps" includes a distance of exactly eps.
    pass


def k_distances(X, k):
    # TODO: for each point, the distance to its k-th nearest OTHER point. Sort these n numbers.
    pass


def dbscan(X, eps, min_samples):
    # TODO: an array with the group of each point: 0, 1, 2, ... and -1 for noise.
    # Go through the points in order. A core point without a group starts a new group,
    # and the news spreads from core point to core point. Border points hear it, but don't pass it on.
    pass


def agglomerate(X, link, groups):
    # TODO: everybody starts alone. Merge the two closest groups until only `groups` are left.
    # link: "single" (closest pair), "complete" (farthest pair) or "average" (mean over all pairs).
    # Return (labels, heights): the group of each point, numbered 0, 1, ... in order of appearance,
    # and the list with the distance of each merge.
    # Tip: keep a table with the distances between groups. After a merge, only one row and one column change.
    pass


def river(n, seed, dust=0):
    # two curved crowds along the river, and some people who walk about
    rng = np.random.default_rng(seed)
    y, a = np.arange(n) % 2, rng.random(n) * np.pi
    X = np.where(y[:, None] == 0, np.c_[np.cos(a), np.sin(a)], np.c_[1 - np.cos(a), 0.5 - np.sin(a)])
    X = X + rng.normal(0, 0.06, (n, 2))
    return np.r_[X, np.c_[rng.uniform(-2, 3, dust), rng.uniform(-1.5, 2, dust)]], np.r_[y, np.full(dust, -1)]


def pairs_right(y, labels):
    # the share of all pairs (without the dust) that are rightly together or rightly apart
    a, b = y[y >= 0], np.asarray(labels)[y >= 0]
    return np.mean((a[:, None] == a) == ((b[:, None] == b) & (b[:, None] >= 0)))


for dust in (0, 20):
    X, y = river(240, seed=4, dust=dust)
    print(f"{dust} people walk about")
    if k_distances(X, 4) is not None:
        print("   4th neighbour, sorted:", k_distances(X, 4)[[0, 120, 180, 230, len(X) - 1]].round(2))
    for eps in (0.1, 0.2, 0.3, 0.6):
        labels = dbscan(X, eps, 5)
        if labels is not None:
            print(f"   DBSCAN {eps}: {labels.max() + 1} groups, {(labels < 0).sum()} noise, pairs right {pairs_right(y, labels):.2f}")
    for link in ("single", "complete", "average"):
        result = agglomerate(X, link, 2)
        if result is not None:
            print(f"   {link:<9} sizes {np.bincount(result[0])}, last merges {np.round(result[1][-3:], 2)}, pairs right {pairs_right(y, result[0]):.2f}")
'''
M1_TESTS = """import numpy as np
_X = np.array([[1.0], [2], [3], [4], [8], [9], [10], [14]])
_r = roles(_X, 1.5, 3)
assert _r is not None, 'roles returns nothing yet'
assert list(_r) == ['border', 'core', 'core', 'border', 'border', 'core', 'border', 'noise']
assert list(roles(_X, 1.0, 3)) == list(_r), 'a distance of exactly eps still counts'
assert set(roles(_X, 0.9, 1)) == {'core'}, 'everybody is their own neighbour'
assert list(roles(np.array([[0.0, 0], [3, 4], [3, 9]]), 5, 3)) == ['border', 'core', 'border'], 'Euclidean distance in the plane'
assert list(roles(np.array([[0.0], [1], [2], [3]]), 1, 4)) == ['noise'] * 4, 'a neighbour alone is not enough: it must be a CORE point'
_k = k_distances(_X, 2)
assert _k is not None, 'k_distances returns nothing yet'
assert np.allclose(_k, [1, 1, 1, 2, 2, 2, 2, 5]), 'sorted, and the point itself does not count here'
assert np.allclose(k_distances(_X, 1), [1, 1, 1, 1, 1, 1, 1, 4])"""
M2_TESTS = """import numpy as np
_X = np.array([[1.0], [2], [3], [4], [8], [9], [10], [14]])
_l = dbscan(_X, 1.5, 3)
assert _l is not None, 'dbscan returns nothing yet'
assert list(_l) == [0, 0, 0, 0, 1, 1, 1, -1]
assert list(dbscan(_X, 0.5, 2)) == [-1] * 8 and list(dbscan(_X, 4, 3)) == [0] * 8
_m = np.array([[0.0], [1], [1.5], [2], [3.5], [5], [5.5], [6], [7]])
_l = dbscan(_m, 1.5, 4)
assert _l[0] == _l[3] == 0 and _l[5] == _l[8] == 1, 'the border point at 3.5 must not connect the two groups'
assert _l[4] in (0, 1)
_t, _y = river(240, 4)
_l = dbscan(_t, 0.2, 5)
assert _l.max() == 1 and pairs_right(_y, _l) > 0.97
_p = np.random.default_rng(1).permutation(240)
assert (dbscan(_t[_p], 0.2, 5) < 0).sum() == (_l < 0).sum() and dbscan(_t[_p], 0.2, 5).max() == 1, 'the order of the points hardly matters'
_t, _y = river(240, 4, dust=30)
assert (dbscan(_t, 0.2, 5)[_y < 0] < 0).sum() >= 12, 'most of the people who walk about are noise'"""
M3_TESTS = """import numpy as np
_X = np.array([[1.0], [2], [5], [7], [13]])
_r = agglomerate(_X, 'single', 1)
assert _r is not None, 'agglomerate returns nothing yet'
assert list(_r[0]) == [0] * 5 and np.allclose(_r[1], [1, 2, 3, 6])
assert np.allclose(agglomerate(_X, 'complete', 1)[1], [1, 2, 6, 12])
assert np.allclose(agglomerate(_X, 'average', 1)[1], [1, 2, 4.5, 9.25]), 'the mean over ALL pairs'
assert np.allclose(agglomerate(np.array([[0.0], [1], [3], [10]]), 'average', 1)[1], [1, 2.5, 26 / 3]), 'large groups count more than small ones'
_l, _h = agglomerate(_X, 'complete', 3)
assert list(_l) == [0, 0, 1, 1, 2] and len(_h) == 2, 'stop as soon as the right number of groups is left'
_l, _h = agglomerate(_X[[4, 0, 2, 1, 3]], 'single', 3)
assert list(_l) == [0, 1, 2, 1, 2], 'number the groups in the order in which they appear'
_l, _h = agglomerate(_X, 'average', 5)
assert list(_l) == [0, 1, 2, 3, 4] and len(_h) == 0
_t, _y = river(240, 4)
assert pairs_right(_y, agglomerate(_t, 'single', 2)[0]) == 1, 'single linkage follows the river'
assert pairs_right(_y, agglomerate(_t, 'complete', 2)[0]) < 0.9"""
_sol = open(os.path.join(HERE, "solutions", SLUG + ".apply.py"), encoding="utf-8").read()
for _q in (M1_TESTS, M2_TESTS, M3_TESTS):
    run(_sol + "\n" + _q)
print(run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("for dust in"):]))


# ---------------------------------------------------------------------------
# The chapter. Raw strings: LaTeX is written as it is.
# ---------------------------------------------------------------------------
def callout(id, variant, label, body):
    return {"id": id, "type": "callout", "data": {"variant": variant, "label": label, "body": body.strip()}}


def worked(id, title, steps, insight):
    return {"id": id, "type": "worked-example", "title": title, "data": [{"label": a, "content": b} for a, b in steps], "meta": {"insight": insight}}


def compare(id, title, headers, items):
    return {"id": id, "type": "comparison", "title": title, "data": {"headers": headers, "items": items}}


def viz(id, title, lens, data):
    return {"id": id, "type": "visualizer", "title": title, "data": {"lens": lens, "visualizerData": data}}


def predict(id, content, options, answer, explanation):
    return {"id": id, "type": "prediction-prompt", "content": content, "data": {"options": options, "answer": answer, "explanation": explanation}}
row = lambda P, colors, labels=None: [{"x": p, "y": 1, "color": c, "radius": 7, "label": (labels or [str(v) for v in P])[i]} for i, (p, c) in enumerate(zip(P, colors))]

UNDERSTAND = [
    {"id": "u-story", "type": "story", "title": "The News at the River", "content": r"""It's the evening of the boat festival. The river makes a double bend, and the people stand along both banks, close together, in two long curved crowds.

Meena wants to serve each crowd with one tea cart. She does what she learned in the park (B5.1): put the carts anywhere, and push each one into the middle of its customers. It doesn't work. Both carts end up *in the river*, and each one serves half of the left bank and half of the right one.

"The middle of a crowd that's bent like a banana isn't in the crowd," says the niece. "Forget the middle. Let's spread some news instead."

She goes to somebody in the first crowd and whispers: "Free biscuits at the bridge! Tell everybody within arm's reach."

The news runs along the bank, from person to person, round every bend. At the edges of the crowd, it stops: there's nobody else within arm's reach. It never crosses the river.

"Everybody who has heard it belongs to *one* crowd," says the niece. "Now I'll whisper something else to somebody who hasn't."

At the end, there are two messages, so two crowds. And there's a man alone on the hill who hasn't heard anything at all.

"Which crowd does he belong to?" asks Meena.

"None," says the niece. "Why should he?" """.strip()},
    callout("u-map", "key-idea", "What this chapter is about", r"""
k-means and mixtures (B5.1, B5.2) both think in *centres*. You have to tell them how many groups there are, and everybody has to belong to one. Today, you'll meet two families that think differently. Five parts:

1. **DBSCAN:** groups are places where it's crowded. The news spreads.
2. **Two settings:** how long is an arm, and what's "crowded"?
3. **A family tree of groups:** always merge the two closest ones.
4. **What does "close" mean for groups?** Four answers, and very different results.
5. **Which method do I take?** A real test, and the question of how you'd even notice a bad result.

You need distances (A2.3) and k-means (B5.1). A good place for a break is after part 2."""),

    # ----------------------------------------------------------------- part 1
    callout("u-dbscan", "definition", "Part 1: DBSCAN, or how news spreads", r"""
**[[DBSCAN]]** (*density-based spatial clustering of applications with noise*) has two settings:

- $\varepsilon$ (`eps`): how long an arm is. Everybody within this distance is a *neighbour*.
- `min_samples`: how many people have to be within arm's reach so that it counts as *crowded*. Everybody counts themselves, too.

This gives three roles:

- **[[core point]]:** it's crowded around them. They pass the news on to all their neighbours.
- **[[border point]]:** it isn't crowded around them, but they're within reach of a core point. They *hear* the news, but don't pass it on.
- **[[noise point]]:** neither one nor the other. They never hear anything.

A **group** is everybody who gets the same piece of news.

Why don't border points pass it on? Otherwise, two people standing alone between the crowds could form a bridge. The news should only travel where it's really crowded."""),
    worked("u-we-roles", "Eight people along a path", [
        ("The data", r"They stand at $1, 2, 3, 4,\; 8, 9, 10,\; 14$ metres. We take $\varepsilon = 1.5$ and `min_samples` $= 3$."),
        ("Count for the person at 1", r"Within 1.5 metres: herself and 2. That's 2 people. Not crowded."),
        ("At 2", r"1, 2 and 3: three people. **Core.**"),
        ("At 3 and 4", r"3 has 2, 3 and 4: **core**. 4 only has 3 and himself: 2 people."),
        ("At 8, 9 and 10", r"9 has all three: **core**. 8 and 10 each have only two."),
        ("At 14", r"Only himself."),
        ("The roles", r"Core: 2, 3 and 9. Border: 1, 4, 8 and 10 (each of them can reach a core point). Noise: 14.")],
        "The roles don't depend on where you begin. First count, for everybody. Only then does the news start to run."),
    worked("u-we-spread", "Now let the news run", [
        ("Start with the first core point", r"That's 2. She gets group 0, and tells 1 and 3."),
        ("1 is a border point", r"She belongs to group 0 now, but doesn't pass it on."),
        ("3 is a core point", r"He tells his neighbours. 2 already knows, but 4 is new: group 0."),
        ("4 is a border point", r"The news ends here. Nobody else is reached. Group 0: $1, 2, 3, 4$."),
        ("The next core point without a group", r"That's 9: group 1. It tells 8 and 10. Group 1: $8, 9, 10$."),
        ("No core points left", r"Whoever still has no group is noise: 14.")],
        "Nobody said that there are two groups. It simply turned out that way. And nobody was forced to join in."),
    viz("u-viz-path", "The same eight people, with the arms of the core points", "geometry", {
        "range": {"x": [0, 15], "y": [-6.5, 8.5]}, "showGrid": False, "xAxisLabel": "metres", "yAxisLabel": " ",
        "circles": [{"center": [c, 1], "radius": 1.5, "color": col} for c, col in ((2, PURPLE), (3, PURPLE), (9, ORANGE))],
        "points": row(ROW, [PURPLE] * 4 + [ORANGE] * 3 + [GREY])}),
    {"id": "u-qc", "type": "quick-check", "data": {"question": r"People stand at $0, 1, 2, 8, 20$. With $\varepsilon = 1.5$ and `min_samples` $= 3$, how many core points are there?", "format": "numeric", "answer": "1", "tolerance": 0.001, "explanation": r"Only the person at 1 has three people within reach (0, 1, 2). 0 and 2 are border points, and 8 and 20 are noise."}},
    {"id": "u-viz-news", "type": "simulation", "title": "Watch the news run along both banks (46 people)", "data": {"lens": "geometry", "fps": 2, "loop": False, "frames": FRAMES}},
    callout("u-watch", "note", "What you've just seen", r"""
Press *play*, or go through the pictures one by one. This is a real run of DBSCAN, with $\varepsilon = 0.32$ and `min_samples` $= 3$.

- The news starts in the middle of the upper crowd and runs in *both* directions at once, along the curve.
- When it can't get any further, a second message starts in the other crowd.
- In the last picture, four people are dark: they're noise.

Notice that people at the two ends of a crowd belong together, although they're far away from each other. They're even closer to some people of the *other* crowd! What counts isn't the distance between them, but that there's an unbroken chain of crowded places."""),
    predict("u-prediction-border", r"People stand at $0, 1, 1.5, 2,\; 3.5,\; 5, 5.5, 6, 7$. With $\varepsilon = 1.5$ and `min_samples` $= 4$, the person at 3.5 has only two neighbours: 2 and 5. Both of them are core points, but of two different groups. What happens?", ["The two groups become one", "He becomes noise", "He goes to the group that reaches him first", "He gets a group of his own"],
        "He goes to the group that reaches him first.", "He's a border point of *both* groups. He doesn't pass the news on, so the groups stay apart. But which one he joins depends on the order in which the people are visited. That's the only thing in DBSCAN that depends on the order. For the core points and the noise, it makes no difference."),

    # ----------------------------------------------------------------- part 2
    callout("u-settings", "definition", "Part 2: How long is an arm?", r"""
You no longer have to know the number of groups. But you've exchanged this question for another one: what's $\varepsilon$?

- **Too small:** nearly nobody reaches anybody. Many tiny groups, and a lot of noise.
- **Too large:** the news jumps across the river. Everything becomes one group.

For `min_samples`, there's a rule of thumb: about twice the number of features, and at least 4 or 5. With larger values, the groups have to be denser, and more people become noise. It's the less sensitive setting of the two, so fix it first.

For $\varepsilon$, let the data speak: ask everybody how far it is to their $k$-th nearest neighbour, where $k$ is `min_samples` $- 1$. Sort the answers. People inside a crowd give small numbers, and lonely people large ones. Somewhere between them, the curve bends upwards. That's where you find a good $\varepsilon$."""),
    worked("u-we-kdist", "Read the arm length off the data", [
        ("Our eight people", r"`min_samples` $= 3$, so everybody needs *two others* within reach. How far is it to the second nearest one?"),
        ("The person at 1", r"To 2: 1 metre. To 3: 2 metres. So 2."),
        ("Everybody", r"$1 \to 2$, $\;2 \to 1$, $\;3 \to 1$, $\;4 \to 2$, $\;8 \to 2$, $\;9 \to 1$, $\;10 \to 2$, $\;14 \to 5$."),
        ("Sorted", r"$1, 1, 1, 2, 2, 2, 2, \;5$."),
        ("Where's the bend?", r"Between 2 and 5. With $\varepsilon = 2$, everybody except for 14 is a core point. With $\varepsilon = 1.5$, only three of them are, but the groups are the same."),
        ("And with arms of 4 metres?", r"Then 4 reaches 8, and 10 reaches 14: everything becomes one single group. The bend warned us.")],
        "The bend gives you a range, and not an exact number. If the groups stay the same within this range, you can trust them. If each small change gives a different result, be suspicious."),
    compare("u-table-eps", "300 people on two banks, plus 30 who walk about (min_samples = 5)", ["Arm length", "Groups found", "Noise", "Agreement with the truth"], SWEEP),
    worked("u-we-eps", "What the table tells you", [
        ("The last column", r"The *adjusted Rand index*: for all pairs of people, does the result agree with the truth about whether they belong together? 1 is perfect, and 0 is as good as chance. (In real life, you don't have this column!)"),
        ("0.05 and 0.1", r"Ten groups each. The arms are too short, and the crowds fall to pieces."),
        ("0.2 and 0.25", r"Exactly two groups, and everybody is right. 19 of the 30 people who walk about are recognised as noise. The other 11 happen to be standing in a crowd: that isn't a mistake."),
        ("0.3", r"One group. From perfect to useless in one small step! At one single place, a few people stand between the banks, and one bridge is enough."),
        ("What the bend would have said", r"For half of these people, the 4th neighbour is closer than $0.08$, and for 90% closer than $0.15$. Then the curve shoots up to $0.42$ and more. So: look between $0.15$ and $0.4$, and try out several values.")],
        "DBSCAN doesn't get gradually worse, but tips over. That's why you always look at the number of groups for several arm lengths, and never at only one."),
    worked("u-we-density", "Where one arm length isn't enough", [
        ("Three groups", r"Two families stand close together: at $0, 0.1, 0.2, 0.3$ and at $1, 1.1, 1.2, 1.3$. And four people sit on benches, 2 metres apart: $10, 12, 14, 16$. `min_samples` $= 3$."),
        ("Short arms, 0.5 metres", r"The two families are recognised. But on the benches, nobody reaches anybody: four times noise."),
        ("Long arms, 2 metres", r"Now the people on the benches are a group. But the two families are only $0.7$ apart, so they become one."),
        ("In between?", r"The families need $\varepsilon < 0.7$, and the benches need $\varepsilon \ge 2$. There's no number that does both.")],
        "DBSCAN has *one* idea of \"crowded\" for the whole map. If some of your groups are ten times as dense as others, you need a method that adapts: HDBSCAN (at the end of this chapter), or a Gaussian mixture."),
    {"id": "u-pitfall-scale", "type": "pitfall", "meta": {"misconception": "DBSCAN doesn't calculate any means, so I don't have to scale my features.",
        "correction": "It depends on distances, and more so than any other method, because the arm has the *same* length in every direction. We took the river data, where DBSCAN finds both crowds, and only wrote the second feature in centimetres instead of metres. The result: 0 groups, and 300 times noise. So standardize first (B6.1), and only then look for the arm length."}},

    # ----------------------------------------------------------------- part 3
    callout("u-tree", "definition", "Part 3: A family tree of groups", r"""
The second family answers a different question: not "which groups are there?", but "who belongs together *more closely* than others?"

**[[agglomerative clustering]]** is as simple as it can be:

1. Everybody starts as a group of their own.
2. Find the two closest groups, and merge them. Write down how far apart they were: that's the *height* of this merge.
3. Repeat until only one group is left.

With $n$ people, that's always $n - 1$ merges. The whole story is drawn as a tree, the **[[dendrogram]]**. The leaves at the bottom are the people, and each merge is a bridge, drawn at its height.

The best thing about it: you don't decide on the number of groups *beforehand*. You build the tree once. Then you cut it wherever you like."""),
    worked("u-we-tree", "Five people, four merges", [
        ("The start", r"They stand at $1, 2, 5, 7, 13$. Five groups. For the distance between two groups, we take the *closest pair* for now."),
        ("First merge", r"$1$ and $2$ are closest: height $1$. Now: $\{1,2\}, \{5\}, \{7\}, \{13\}$."),
        ("Second merge", r"$5$ and $7$: height $2$. (From $2$ to $5$ would be $3$.)"),
        ("Third merge", r"$\{1,2\}$ and $\{5,7\}$: the closest pair is $2$ and $5$, so height $3$."),
        ("Fourth merge", r"$\{1,2,5,7\}$ and $\{13\}$: from $7$ to $13$, height $6$."),
        ("Finished", r"$5 - 1 = 4$ merges, with the heights $1, 2, 3, 6$.")],
        "The heights only ever go up here. So a high bridge means: these two were really far apart when they had to be merged."),
    viz("u-viz-tree", "The tree of these five people", "geometry", {
        "range": {"x": [0, 6], "y": [-0.8, 7]}, "showGrid": True, "xAxisLabel": "people", "yAxisLabel": "height of the merge",
        "segments": _z("single"), "points": LEAVES, "lines": [{"m": 0, "c": 4.5, "color": ORANGE, "dashed": True, "label": "cut here: 2 groups"}]}),
    callout("u-cut", "key-idea", "How to read the tree, and where to cut it", r"""
Draw a horizontal line through the tree. Each vertical branch that it crosses is one group.

- Cut at $4.5$: two branches, so $\{1,2,5,7\}$ and $\{13\}$.
- Cut at $2.5$: three branches, $\{1,2\}, \{5,7\}, \{13\}$.
- In general: with $n$ people, cutting *after* $m$ merges leaves $n - m$ groups.

**Where's a good place?** Look for the largest *jump* between two heights. From 3 to 6 is the largest one here: after the third merge, you'd have to force together what lies far apart. So stop there, with two groups.

**One warning about reading it:** only the *height* of the bridge matters, and not who stands next to whom at the bottom. You can turn each branch round like a mobile, and it's still the same tree."""),
    viz("u-viz-cut", "Twelve customers: move the cut yourself", "playground", {
        "lens": "geometry", "title": "Average linkage, 12 customers", "controls": [{"id": "cut", "label": "Cut at height", "type": "slider", "min": 0.2, "max": 12, "step": 0.1, "default": 4}],
        "mapping": {"cut": "lines[0].c"},
        "initialData": {"range": {"x": [0, 13], "y": [-0.8, max(H12) + 1.5]}, "showGrid": True, "xAxisLabel": "customers", "yAxisLabel": "height", "segments": tree(_Z12, 12),
                        "points": [{"x": i + 1, "y": 0, "color": DARK, "radius": 3} for i in range(12)], "lines": [{"m": 0, "c": 4, "color": ORANGE, "label": "cut"}]}}),
    callout("u-cut-task", "note", "Your task with this tree", rf"""
Count the vertical branches that the orange line crosses. At 4, there are three groups. How far can you move the line up and down without changing this? From about ${H12[-3]:.1f}$ to ${H12[-2]:.1f}$: that's a wide range, so three groups are a stable answer.

Now go down to $1$. The groups fall apart one after the other, and each small movement changes something. An answer that depends on a hair's breadth isn't worth much."""),
    predict("u-prediction-merges", "You build the tree for 1,000 customers, and then you cut it so that 6 groups remain. How many merges lie below the cut?", ["6", "994", "999", "1,000"], "994.", "Each merge makes one group fewer. From 1,000 groups to 6, that's 994. The whole tree has 999."),

    # ----------------------------------------------------------------- part 4
    callout("u-link", "definition", "Part 4: How far apart are two groups?", r"""
Between two *people*, the distance is clear. Between two *groups*, you have to decide. This rule is called the **[[linkage]]**:

- **Single:** the *closest* pair counts. "Our two families are neighbours if any two of us are."
- **Complete:** the *farthest* pair counts. "We're only close if *everybody* is close to everybody."
- **Average:** the mean over all the pairs. The compromise.
- **[[Ward linkage]]:** by how much does the inertia (B5.1) grow if we merge? This is the k-means way of thinking.

It sounds like a detail. But it decides what kind of groups you find."""),
    worked("u-we-link", "One step, four opinions", [
        ("The situation", r"The groups are $A = \{1, 2\}$ and $B = \{5, 7\}$. All the pairs: $1$–$5$: $4$, $\;1$–$7$: $6$, $\;2$–$5$: $3$, $\;2$–$7$: $5$."),
        ("Single", r"The smallest one: $3$."),
        ("Complete", r"The largest one: $6$."),
        ("Average", r"$\frac{4 + 6 + 3 + 5}{4} = 4.5$."),
        ("Ward", r"The centres are $1.5$ and $6$. The growth of the inertia is $\frac{n_A n_B}{n_A + n_B} \cdot (\text{distance of the centres})^2 = \frac{2 \cdot 2}{4} \cdot 4.5^2 = 20.25$.")],
        "Ward's factor is interesting: with sizes 1 and 1, it's 0.5, and with 100 and 100, it's 50. So merging two large groups is expensive, and small ones are swallowed first. That's why Ward's groups tend to have similar sizes."),
    worked("u-we-ward", "Ward, checked with k-means", [
        ("All four merges", r"$1 + 2$: $\frac12 \cdot 1^2 = 0.5$. Then $5 + 7$: $\frac12 \cdot 2^2 = 2$."),
        ("Third", r"$\{1,2\} + \{5,7\}$: $20.25$. Compare: $\{5,7\} + \{13\}$ would cost $\frac23 \cdot 7^2 \approx 32.7$. So the cheaper one is taken."),
        ("Fourth", r"$\{1,2,5,7\}$ has the centre $3.75$. With $13$: $\frac45 \cdot 9.25^2 \approx 68.45$."),
        ("Add them up", r"$0.5 + 2 + 20.25 + 68.45 = 91.2$."),
        ("Now the inertia of all five together", r"The mean is $5.6$. $(1-5.6)^2 + (2-5.6)^2 + (5-5.6)^2 + (7-5.6)^2 + (13-5.6)^2 = 91.2$ ✓.")],
        "The merges are exactly the inertia, paid in instalments. So Ward is k-means' little brother: the same goal, but with a tree, and without a random start. (scipy and scikit-learn show the root of twice this growth as the height, so other numbers, but the same tree.)"),
    viz("u-viz-two-trees", "The same five people: single linkage (left) and complete linkage (right)", "comparator", {"layout": "horizontal", "insight": "The same order of merges, but other heights: 1, 2, 3, 6 on the left, and 1, 2, 6, 12 on the right. On the right, the largest jump is the last one. Both suggest 2 groups here, but with other data, they can disagree completely.",
        "left": {"lens": "geometry", "title": "Single", "data": {"range": {"x": [0, 6], "y": [-1, 13]}, "showGrid": True, "xAxisLabel": "people", "yAxisLabel": "height", "segments": _z("single"), "points": LEAVES}},
        "right": {"lens": "geometry", "title": "Complete", "data": {"range": {"x": [0, 6], "y": [-1, 13]}, "showGrid": True, "xAxisLabel": "people", "yAxisLabel": "height", "segments": _z("complete"), "points": LEAVES}}}),
    worked("u-we-chain", "The chain effect", [
        ("The data", r"Two groups, $0, 1, 2, 3$ and $9, 10, 11, 12$. Between them, three people are walking, at $4.5$, $6$ and $7.5$. And somebody stands at $20$."),
        ("Single linkage", r"Every gap up to 12 is at most $1.5$. So by the height $1.5$, everybody from 0 to 12 has become *one* group."),
        ("If you want two groups", r"You get $\{0, \dots, 12\}$ and $\{20\}$. One giant, and one lonely person."),
        ("Is that wrong?", r"It depends! At the river, following a chain is exactly what we want. Between two round groups, it's a disaster."),
        ("Complete linkage", r"It never lets such a chain happen, because the *farthest* pair counts. But for the same reason, it cuts long, curved groups into pieces.")],
        "There's no best linkage. Single finds long, thin and curved groups, and is fooled by every bridge. Complete and Ward find compact groups, and are blind to every curve."),
    {"id": "u-counter", "type": "counterexample", "title": "The tree looks convincing", "meta": {
        "misconception": "My dendrogram shows clear branches. So there must be real groups in the data.",
        "correction": "The method always draws a tree, even for pure chance. It has no way of saying that there's nothing to find. The same is true of k-means: it always gives you k groups. So compare. Shuffle every column of your table on its own, which destroys all the relations between the features, and draw the tree again. If it looks just as convincing, your groups are imagined. Real groups show one or two jumps in the heights that are much larger than those of the shuffled data."}},

    # ----------------------------------------------------------------- part 5
    callout("u-test", "key-idea", "Part 5: A fair fight", r"""
We've let six methods loose on four crowds with 300 people each, 20 times. Again, 1 means perfect agreement with the truth, and 0 is no better than chance.

- **Round:** three round groups that touch each other a little.
- **River:** the two curved crowds.
- **River + dust:** the same, plus 30 people who walk about.
- **Wide:** two small, tight groups next to each other, and one that's 8 times as wide.

k-means, the mixture, single linkage and Ward were *told* the right number of groups. For DBSCAN, we took the best of 15 arm lengths, so it was helped, too. Only HDBSCAN had to manage without any hint (apart from "a group has at least 15 people")."""),
    compare("u-table-test", "Who finds which groups?", ["Method", "Round", "River", "River + dust", "Wide"], RESULT),
    worked("u-we-test", "What the table tells you", [
        ("Look at the rows", r"No method is good everywhere. Each of them has a column in which it fails."),
        ("Round", r"k-means and the mixture win. Here, the centre is the right idea. Single linkage gets $0.08$: the groups touch, and one bridge is enough."),
        ("River", r"The other way round: single linkage and DBSCAN are (nearly) perfect, and k-means is hopeless."),
        ("River + dust", r'''Single linkage falls from $1.00$ to $0.00$! With 30 lonely people, its two groups are "one person" and "everybody else". DBSCAN hardly notices the dust. That's what the concept of noise is for.'''),
        ("Wide", r"The mixture and HDBSCAN are ahead, because they allow groups of different width. For DBSCAN, no single arm length is quite right."),
        ("HDBSCAN", r"Never the best, but never bad, and without being told anything. That makes it a good first attempt.")],
        "First ask what your groups might *look like*. Round? Long? Different widths? Dust in between? Then the table tells you where to begin."),
    worked("u-we-silhouette", "Without the truth: a trap", [
        ("In real life", r"Nobody tells you the right groups. In B5.1, you used the *silhouette* to compare results. It asks: is everybody closer to their own group than to the next one?"),
        ("At the river, the right solution", r"Silhouette: $0.35$."),
        ("The wrong solution of k-means", r"Silhouette: $0.52$. Better!"),
        ("How can that be?", r"The silhouette thinks in the same way as k-means: compact groups are good. The people at the two ends of a bank really *are* far away from each other."),
        ("So what do you do?", r"Look at the groups (in a picture, or in a table with the typical values). Check whether they stay the same if you leave out 10% of the data. And ask somebody who knows the subject whether they make sense.")],
        "A measure can only judge what it understands by \"good\". If you compare methods with the silhouette, you've decided beforehand that round groups win."),
    callout("u-size", "warning", "What does it cost?", r"""
**The tree** needs the distances between *all* pairs. With $n = 1{,}000$ people, that's half a million numbers, no problem. With $100{,}000$, it's 5 billion: 40 gigabytes, only for the table. So use it up to a few ten thousand examples, or draw a sample.

**DBSCAN** only needs the *neighbours* of each point. With few features, clever search trees (B3.1) find them quickly, and a million points are possible.

**With many features,** both get into trouble. We scattered 500 points at random and compared the nearest with the farthest neighbour. With 2 features, the nearest one is only 2% as far away as the farthest one. With 10, it's 30%, and with 100 features, 71%. When everybody is about equally far away, there's no "crowded" and no "lonely" any more. It's the curse of dimensionality (B3.1). So reduce the number of features first, for example with PCA (B5.3)."""),
    {"id": "u-fill", "type": "fill-step", "title": "Your turn: both methods, one path", "data": {"steps": [
        {"content": r"Six people stand at $0, 2, 3, 4, 9, 11$."},
        {"blank": True, "prompt": r"DBSCAN with $\varepsilon = 1$ and `min_samples` $= 3$: how many core points?", "format": "numeric", "answer": "1"},
        {"blank": True, "prompt": r"And how many people are noise?", "format": "numeric", "answer": "3"},
        {"content": r"Now a tree with *single* linkage. First, $2$, $3$ and $4$ come together, at the height 1."},
        {"blank": True, "prompt": r"Then $0$ joins them, and $9$ and $11$ come together. Both at the height $\;?$", "format": "numeric", "answer": "2"},
        {"blank": True, "prompt": r"The last merge has the height $\;?$", "format": "numeric", "answer": "5"}],
        "explanation": r"Only 3 has three people within reach (2, 3, 4). 0, 9 and 11 don't reach a core point. In the tree: from 0 to 2 is 2, from 9 to 11 is 2, and from 4 to 9 is 5. The largest jump is before the last merge, so the tree suggests 2 groups, while DBSCAN with these settings sees only one group and a lot of noise."}},
    compare("u-table", "Everything at a glance", ["", "k-means", "Mixture", "DBSCAN", "Tree"], [
        ["You choose", "k", "k", "arm length, min_samples", "linkage, cut"],
        ["Shape", "round", "ellipses", "any", "depends on the linkage"],
        ["Outliers", "pull the centre", "pull the bells", "become noise", "form tiny groups"],
        ["Different widths", "poor", "good", "poor", "medium"],
        ["Large data", "very good", "good", "good, few features", "up to some 10,000"],
        ["New examples", "nearest centre", "probabilities", "not planned", "not planned"]]),
    {"id": "u-pitfall-new", "type": "pitfall", "meta": {"misconception": "I've grouped my customers with DBSCAN. Tomorrow, I'll simply call predict for the new ones.",
        "correction": "There's no such function in scikit-learn's DBSCAN, and that's not an oversight. A new point could connect two groups, and then the answer for the old ones would change as well. There are two honest ways: run everything again from time to time, or use the finished groups as *labels* and train a classifier with them, for example k-nearest neighbours on the core points (B3.1). If you need predictions from the beginning, a mixture is more practical."}},
    {"id": "u-deeper", "type": "go-deeper", "title": "HDBSCAN: a tree of news", "data": {"level": "advanced"}, "content": r"""**Both ideas together.** HDBSCAN (Campello, Moulavi and Sander, 2013) runs DBSCAN for *all* the arm lengths at once, and arranges the results as a tree.

**1. A new distance.** For each point, the *core distance* $c(\mathbf{a})$ is the distance to its $m$-th neighbour. Then two points are regarded as at least as far apart as their core distances: $\;d_m(\mathbf{a}, \mathbf{b}) = \max\big(c(\mathbf{a}),\, c(\mathbf{b}),\, d(\mathbf{a}, \mathbf{b})\big)$. This pushes lonely points away from everybody, so they can no longer form bridges.

**2. Single linkage with this distance.** That's the tree. If you cut it at the height $\varepsilon$, you get practically the groups of DBSCAN with this $\varepsilon$ (without the border points).

**3. Don't cut at one height.** Walk down from the top. If only a handful of points split off, they're treated as points falling out of the group. Only if two *larger* groups emerge is it a real split. For each group, add up how long its points stay in it. The groups with the longest lives are kept, some high up in the tree, and others further down. So each group gets its own arm length.

**Single linkage and the shortest network.** The merges of single linkage are exactly the edges of the *minimum spanning tree*: the shortest network of cables that connects all the points. Kruskal's algorithm from 1956 even goes through them in the same order. That's why single linkage can be calculated much faster than by our loop.

**One formula for all the linkages.** After merging $A$ and $B$, you don't have to go back to the points. Lance and Williams (1967) found that the distance from the new group to any other group $C$ can be calculated from the old ones: for single, $\min(d_{AC}, d_{BC})$, for complete the maximum, and for average $\frac{n_A d_{AC} + n_B d_{BC}}{n_A + n_B}$. You'll use this in the Apply stage.

**An impossibility.** Jon Kleinberg proved in 2002 that no clustering method can fulfil three harmless-sounding wishes at the same time: other units don't change the result, every division into groups is possible in principle, and moving the groups apart while tightening them doesn't change anything. So the question \"which method is the right one?\" has no general answer. It's not our lack of skill, but mathematics.""".replace('\\"', '"')},
    {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning", "content": r"""**A paper with a long life.** DBSCAN was published in 1996 by Martin Ester, Hans-Peter Kriegel, Jörg Sander and Xiaowei Xu. In 2014, it received an award for research that had stood the test of time.

**Where do taxis get their passengers?** The places where people get in lie along bent streets, and in between, there are thousands of single journeys from anywhere. That's the river with dust: DBSCAN finds the hot spots and ignores the rest. Earthquakes along a fault line look similar.

**The tree of life.** Biologists have been drawing dendrograms for longer than there have been computers. If you compare the genes of species, tumours or viruses, the *tree itself* is the result, and nobody wants to cut it.

**Finding topics in texts.** A popular recipe today: turn each text into numbers with a language model, reduce them to a few features (B5.4), and then let HDBSCAN find the groups. Texts that don't belong anywhere become noise, and that's a relief, because every collection is full of them.

**Duplicates.** Is \"M. Sharma, Park Road 5\" the same customer as \"Meena Sharma, 5 Park Rd\"? You calculate how similar the entries are, and merge everything below a small height. Here, there may be 50,000 groups with one or two members, and you'd never want to guess $k$.

**The most honest sentence in a report** about clustering is not \"we found five kinds of customers\", but \"we *divided* our customers into five groups, because it was useful\".""".replace('\\"', '"')},
    {"id": "u-summary", "type": "summary", "data": {"points": [
        "DBSCAN: groups are crowded places that hang together. You choose the arm length ε and min_samples, but not the number of groups.",
        "Core points pass the news on, border points only hear it, and noise points never hear it.",
        "Find ε from the sorted distances to the k-th neighbour, and always try out several values.",
        "One ε for everything: groups with very different densities are a problem.",
        "Agglomerative clustering merges the two closest groups again and again: n − 1 merges, drawn as a dendrogram.",
        "Cut the tree where the largest jump in the heights is.",
        "Single linkage follows chains, complete and Ward look for compact groups, and average lies in between.",
        "Always scale first. And no method, and no measure either, is right for every shape."],
        "formulas": [r"N_\varepsilon(\mathbf{x}) = \{\mathbf{y} : \lVert\mathbf{x} - \mathbf{y}\rVert \le \varepsilon\}", r"d_{\text{single}} = \min_{a, b}\, d(a, b)", r"d_{\text{complete}} = \max_{a, b}\, d(a, b)", r"\Delta_{\text{Ward}} = \tfrac{n_A n_B}{n_A + n_B}\,\lVert\boldsymbol\mu_A - \boldsymbol\mu_B\rVert^2", r"\text{groups} = n - \text{merges}"]}},
]

REINFORCE = {
    "blocks": [
        {"id": "r-trace", "type": "code-trace", "title": "Who hears the news?", "data": {"code": TRACE_CODE, "trace": TRACE, "predict": [{"atStep": 3, "variable": "cores", "answer": "3"}, {"atStep": 5, "variable": "border", "answer": "4"}, {"atStep": 6, "variable": "noise", "answer": "1"}]}},
        {"id": "r-code-dbscan", "type": "runnable-code", "title": "DBSCAN from scratch, at the river", "data": {"code": CODE_DBSCAN, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_DBSCAN}},
        {"id": "r-code-tree", "type": "runnable-code", "title": "Three trees from the same five people", "data": {"code": CODE_TREE, "editable": True, "packages": [], "expectedOutput": OUT_TREE}},
        {"id": "r-code-lib", "type": "runnable-code", "title": "The way you'd do it at work: scikit-learn", "data": {"code": CODE_LIB, "editable": True, "packages": ["numpy", "scikit-learn"], "expectedOutput": OUT_LIB}},
        {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw", "data": {"mode": "math", "lines": [
            r"People stand at $1, 2, 3, 5, 7$. With $\varepsilon = 1$ and `min_samples` $= 3$, only $2$ is a core point.", r"$1$ and $3$ are border points, because they're within reach of $2$.",
            r"With $\varepsilon = 2$, the point $5$ is within reach of $3$, but it stays noise, because it has never been a core point before.", r"In general, a larger $\varepsilon$ can only turn noise into something else, and never the other way round."],
            "errorLine": 2, "explanation": r"With a new $\varepsilon$, everything is counted again. 5 now reaches 3, 5 and 7: three people, so it's even a core point itself. (Line 4 is right: longer arms never lose a neighbour.)"}},
        {"id": "r-matching", "type": "matching", "title": "Which method would you try first?", "data": {
            "left": ["Hot spots of taxi passengers, with many single journeys in between", "Three round groups of customers, and a million rows", "How are 40 species related?", "Groups of very different density, and you know nothing about them", "Which entries in the address list mean the same person?"],
            "right": ["DBSCAN", "k-means", "A dendrogram, without cutting it", "HDBSCAN", "Linkage with a low cut"], "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
            "explanation": "Shape, dust, size of the data, and what you want to do with the result: these four questions nearly always decide."}},
        {"id": "r-cards", "type": "flip-cards", "title": "Quick recall", "data": {"shuffle": True, "cards": [
            {"front": "What's a core point?", "back": "A point with at least min_samples points within ε, itself included."}, {"front": "What does a border point do?", "back": "It belongs to a group, but doesn't pass the news on."},
            {"front": "What does the label −1 mean in scikit-learn's DBSCAN?", "back": "Noise. It's not a group!"}, {"front": "How do you find ε?", "back": "Sort the distances to the k-th neighbour, and look for the bend."},
            {"front": "How many merges does a tree for n points have?", "back": "n − 1."}, {"front": "Where do you cut a dendrogram?", "back": "Where the gap between two merge heights is largest."},
            {"front": "Which linkage is fooled by bridges?", "back": "Single linkage: the closest pair is enough for it."}, {"front": "Which linkage thinks like k-means?", "back": "Ward: it keeps the growth of the inertia small."}]}},
        {"id": "r-explain", "type": "explain-back", "title": "Explain it back", "data": {"prompt": "In 3–5 sentences, explain to a friend how DBSCAN finds two curved crowds without being told that there are two. Use the picture with the news. Also say when it fails.", "minChars": 100,
            "modelAnswer": "You choose how long an arm is and how many people have to be within reach for a place to count as crowded. Then somebody in a crowded place gets a piece of news and passes it on to everybody within reach, and those in crowded places pass it on again. Everybody who hears it belongs to one group, whatever shape the crowd has, and then a new piece of news starts with somebody who hasn't heard anything. Whoever never hears any news is noise. It fails if the crowds are very differently dense, because one arm length has to fit all of them, or if the features weren't scaled.",
            "rubric": ["Neighbours within a fixed distance, and a minimum number", "The news only travels through crowded places", "The number of groups results by itself, and some points stay noise", "Names a weakness: different densities, the choice of ε, or scaling"]}},
    ],
    "practices": [
        {"id": "r-p1", "iconName": "calculator", "instruction": r"Seven people in a park, in metres: $A(0,0)$, $B(1,0)$, $C(0,1)$, $D(1,1)$, $E(2,2)$, $F(6,6)$, $G(6,7)$. Run DBSCAN by hand with $\varepsilon = 1.5$ and `min_samples` $= 4$. Give the role and the group of each person. Then: what changes with `min_samples` $= 2$?",
         "solution": r"""**Neighbours within 1.5** (the diagonal of a square with the side 1 is $1.41$, so it's within reach):

- A: A, B, C, D → 4, **core**. B and C: also A, B, C, D → **core**.
- D: A, B, C, D and E ($\sqrt2 = 1.41$) → 5, **core**.
- E: E and D → 2. Within reach of the core point D: **border**.
- F: F and G → 2, no core point within reach: **noise**. G: also **noise**.

**Groups:** one group $\{A, B, C, D, E\}$, and two noise points.

**With `min_samples` = 2:** everybody has at least two people within reach, so everybody is a core point. F and G become a group of their own: two groups, no noise. With 2, any couple standing together is a "crowd". That's rarely what you want, so 4 or 5 is a better start."""},
        {"id": "r-p2", "iconName": "calculator", "instruction": r"Build the tree for $2, 3, 7, 10, 18$, once with single and once with complete linkage. Write down all the merges with their heights. How many groups does the largest jump suggest in each case?",
         "solution": r"""**Single linkage** (closest pair):

1. $2 + 3$: height $1$.
2. $7 + 10$: height $3$. (From $3$ to $7$ it's $4$.)
3. $\{2,3\} + \{7,10\}$: height $4$.
4. $+\,18$: from $10$, height $8$.

Heights $1, 3, 4, 8$. Jumps: $2, 1, 4$. The largest one comes before the last merge: **2 groups**, $\{2,3,7,10\}$ and $\{18\}$.

**Complete linkage** (farthest pair):

1. $2 + 3$: height $1$.
2. $7 + 10$: height $3$. ($\{2,3\} + 7$ would be $5$.)
3. $\{2,3\} + \{7,10\}$: from $2$ to $10$, so $8$. And $\{7,10\} + 18$: from $7$ to $18$, so $11$. The smaller one: $8$.
4. Everything: from $2$ to $18$, height $16$.

Heights $1, 3, 8, 16$. Jumps: $2, 5, 8$. Again the last one: **2 groups**.

The groups are the same here, but the heights aren't. So never compare heights from different linkages with each other."""},
        {"id": "r-p3", "iconName": "help", "instruction": r'''DBSCAN gives a colleague one single group and no noise. She makes $\varepsilon$ ten times smaller, and now everything is noise. "The method is useless," she says. Her data: age (18 to 90), monthly income (0 to 200,000), number of visits (0 to 30). What went wrong, and what would you do, step by step?'''.replace('\\"', '"'),
         "solution": r"""**What went wrong:** the features aren't scaled. The income has numbers up to 200,000, so it practically decides every distance alone. Age and visits play no role. And with two shots in the dark, she's jumped over the interesting range.

**Step by step:**

1. **Scale.** Income is probably very skewed, so first the logarithm (of income + 1), and then standardize all three features.
2. **Fix `min_samples`:** 3 features, so about 6.
3. **Look for ε:** the distances to the 5th neighbour, sorted, as a curve. Where does it bend?
4. **Try 5 to 10 values around the bend.** For each, write down: how many groups, how much noise, how large is the largest group?
5. **Look for a stable range** in which little changes.
6. **Look at the groups:** the mean age, income and visits of each one. Do they make sense?
7. If no value works, because some groups are dense and others aren't: HDBSCAN.

And if there's still only one group? Then perhaps there *are* no separate groups. Customers often form one large cloud. That's a result, too."""},
        {"id": "r-p4", "iconName": "help", "instruction": "Somebody compares k-means and DBSCAN on the same data. Result: silhouette 0.61 for k-means with 4 groups, and 0.38 for DBSCAN with 3 groups and 12% noise. \"So k-means is better,\" he concludes. Name three reasons why this conclusion is hasty. What would convince you?",
         "solution": r"""**Three reasons:**

1. **The measure takes sides.** The silhouette rewards compact, round groups, and that's exactly what k-means is looking for. At the river, the *wrong* solution had the higher value ($0.52$ against $0.35$).
2. **What happened to the noise?** If the 12% were counted as a "group" with the label $-1$, they pull the silhouette down, since they're scattered everywhere. If they were left out, the two numbers are based on different data. Either way, they can't be compared directly.
3. **The number of groups is different.** And is it clear that k-means was only run with 4? If several values were tried, the best one was picked.

**What would convince me:** a picture of the groups (with two features, or after PCA). Stability: do the same groups appear if I leave out 10% of the data? A comparison with something from outside that wasn't used for the grouping, for example whether the groups buy different things later. And the purpose: if every customer *must* get a letter, 12% noise is no use, no matter how pretty the groups are."""},
        {"id": "r-p5", "iconName": "help", "instruction": "**An open problem. There's no recipe this time.** The town gives you a list with 20,000 broken bicycles that were reported last year: place (coordinates), date, and a short text. The question: *\"Where should we repair the road?\"* The places lie along the streets, many more in the centre than outside, and some reports are certainly wrong. Plan your solution. Which method, with which settings? How do you deal with the different densities? What will you hand in at the end, and how will you check whether it's any good?",
         "solution": r"""There isn't only one right answer. A good plan contains these thoughts:

**1. The question behind the question.** The town doesn't want "clusters", but a list of places, sorted by urgency. A place with many bicycles isn't necessarily a place with many *problems*: in the centre, there are simply more cyclists. So if possible, divide by the traffic: breakdowns per 1,000 rides.

**2. The data first.** Turn the coordinates into metres (a degree of longitude isn't as long as a degree of latitude!). Remove double reports: same place, same day, similar text. Look at the reports that are far outside.

**3. The method.** The spots are long and bent (streets), there's dust, and the number is unknown. That speaks for density. Here, the arm length has a *meaning*: "within 30 metres" is a stretch of road that one team can repair. So DBSCAN with $\varepsilon \approx 30$ metres is justified by the task, and not only by a bend in a curve.

**4. Different densities.** In the centre, everything could grow together into one huge spot. Possibilities: a smaller $\varepsilon$ or a larger `min_samples` there, HDBSCAN, or measuring along the road instead of through the air. Check the *length* of each spot: 800 metres is no longer a "place".

**5. What I hand in.** A map, and a table with the 20 most urgent spots: length, number of reports, reports per ride, typical words from the texts ("pothole", "glass", "rails"). The words also show whether the *road* is to blame. Glass is swept up, and not repaired.

**6. The check.** Find the spots with the data from January to September, and look at whether they also have more breakdowns than others from October to December (B1.2: a split by time). Do the spots remain if I take 20 or 40 metres instead of 30? And finally, go there and look at five of them.

If your plan contains the points 3 and 6, it's good. If you've also thought of the number of cyclists, it's excellent."""},
    ],
}

MATH = [
    (r"People stand at $2, 3, 5, 6, 9$. How many people (including herself) are within $\varepsilon = 1.5$ of the person at $5$?", "2", 0.001, "5 and 6. From 5 to 3, it's 2."),
    (r"Points $1, 2, 3, 4, 8$ with $\varepsilon = 1.5$ and `min_samples` $= 3$. How many core points?", "2", 0.001, "Count for each one, including itself."),
    (r"The same five points and settings. How many are noise?", "1", 0.001, "1 and 4 can each reach a core point."),
    (r"How many merges does the complete tree for 25 examples have?", "24", 0.001, r"$n - 1$"),
    (r"$A = \{1, 4\}$ and $B = \{9, 10\}$. What's their distance with single linkage?", "5", 0.001, "The closest pair."),
    (r"The same groups with complete linkage?", "9", 0.001, "The farthest pair."),
    (r"The same groups with average linkage?", "7", 0.001, r"$\frac{8 + 9 + 5 + 6}{4}$"),
    (r"Two groups have 3 and 6 members, and their centres are $2$ apart. By how much does the inertia grow if they're merged (Ward)?", "8", 0.001, r"$\frac{3 \cdot 6}{3 + 6} \cdot 2^2$"),
    (r"The merges for 6 points have the heights $1, 1, 2, 3, 8$. How many groups do you get if you cut at $4$?", "2", 0.001, "Four merges lie below the cut."),
]

CODING = [
    {"id": "pc-1", "type": "code-completion", "instruction": "Write `role(i, points, eps, min_samples)` for points on a line: `'core'`, `'border'` or `'noise'` for the point number `i`. Each point counts as its own neighbour, and a distance of exactly `eps` still counts.",
     "initialCode": "def role(i, points, eps, min_samples):\n    # TODO\n    pass\n\npeople = [1, 2, 3, 4, 8, 9, 10, 14]\nprint([role(i, people, 1.5, 3) for i in range(8)])",
     "solution": "def role(i, points, eps, min_samples):\n    def is_core(p):\n        return sum(abs(p - q) <= eps for q in points) >= min_samples\n    if is_core(points[i]):\n        return 'core'\n    if any(is_core(q) for q in points if abs(points[i] - q) <= eps):\n        return 'border'\n    return 'noise'\n\npeople = [1, 2, 3, 4, 8, 9, 10, 14]\nprint([role(i, people, 1.5, 3) for i in range(8)])",
     "expected": "['border', 'core', 'core', 'border', 'border', 'core', 'border', 'noise']",
     "tests": "_p = [1, 2, 3, 4, 8, 9, 10, 14]\nassert role(0, _p, 1.5, 3) is not None, 'nothing is returned yet'\nassert [role(i, _p, 1.5, 3) for i in range(8)] == ['border', 'core', 'core', 'border', 'border', 'core', 'border', 'noise']\nassert role(0, [0, 1], 1, 2) == 'core', 'exactly eps counts, and so does the point itself'\nassert [role(i, [0, 1, 2, 3], 1, 4) for i in range(4)] == ['noise'] * 4, 'an ordinary neighbour is not enough'",
     "hints": ["Write a small helper function that says whether a value is a core point.", "Border: not a core point itself, but one of the neighbours is."]},
    {"id": "pc-2", "type": "code-completion", "instruction": "Write `link(A, B, kind)`: the distance between two groups of numbers. `kind` is `'single'`, `'complete'`, `'average'` or `'ward'` (the growth of the inertia). Round to 3 decimals.",
     "initialCode": "def link(A, B, kind):\n    # TODO\n    pass\n\nprint([link([1, 2], [5, 7], k) for k in ('single', 'complete', 'average', 'ward')])",
     "solution": "def link(A, B, kind):\n    pairs = [abs(a - b) for a in A for b in B]\n    if kind == 'single':\n        return round(min(pairs), 3)\n    if kind == 'complete':\n        return round(max(pairs), 3)\n    if kind == 'average':\n        return round(sum(pairs) / len(pairs), 3)\n    way = sum(A) / len(A) - sum(B) / len(B)\n    return round(len(A) * len(B) / (len(A) + len(B)) * way ** 2, 3)\n\nprint([link([1, 2], [5, 7], k) for k in ('single', 'complete', 'average', 'ward')])",
     "expected": "[3, 6, 4.5, 20.25]",
     "tests": "assert link([1, 2], [5, 7], 'single') is not None, 'nothing is returned yet'\nassert [link([1, 2], [5, 7], k) for k in ('single', 'complete', 'average', 'ward')] == [3, 6, 4.5, 20.25]\nassert link([9, 10], [1, 4], 'single') == 5 and link([9, 10], [1, 4], 'complete') == 9, 'the order of the groups must not matter'\nassert link([13], [5, 7], 'ward') == 32.667 and link([0], [2], 'ward') == 2\nassert link([0, 0, 0], [1, 5], 'average') == 3",
     "hints": ["First make a list with the distances of all the pairs.", "Ward: sizes multiplied, divided by the sum of the sizes, times the squared distance of the means."]},
    {"id": "pc-3", "type": "code-completion", "instruction": "Write `suggest_groups(heights)`: `heights` contains the heights of all the merges of a tree, in rising order. Find the largest jump between two consecutive heights and return how many groups are left if you cut there. (With several equally large jumps, take the first one.)",
     "initialCode": "def suggest_groups(heights):\n    # TODO\n    pass\n\nprint(suggest_groups([1, 2, 3, 6]), suggest_groups([1, 1, 2, 9, 11, 12]))",
     "solution": "def suggest_groups(heights):\n    n = len(heights) + 1\n    jumps = [b - a for a, b in zip(heights, heights[1:])]\n    merges_below = jumps.index(max(jumps)) + 1\n    return n - merges_below\n\nprint(suggest_groups([1, 2, 3, 6]), suggest_groups([1, 1, 2, 9, 11, 12]))", "expected": "2 4",
     "tests": "assert suggest_groups([1, 2, 3, 6]) is not None, 'nothing is returned yet'\nassert suggest_groups([1, 2, 3, 6]) == 2\nassert suggest_groups([1, 1, 2, 9, 11, 12]) == 4, '7 points, and 3 merges below the jump'\nassert suggest_groups([1, 8]) == 2\nassert suggest_groups([0.1, 5, 5.1, 5.2]) == 4",
     "hints": ["A tree with m merges has m + 1 points.", "If the largest jump comes after the 3rd merge, 3 merges lie below the cut."]},
]

CONCEPT = [
    {"id": "pcon-1", "question": "Why don't border points pass the news on?", "options": ["They have no neighbours", "To save time", "Otherwise single people between two crowds could connect them", "They're treated as noise"], "correctAnswer": 2, "explanation": "The news should only travel through crowded places. A thin bridge of single points isn't one. (If the bridge itself is crowded, though, DBSCAN crosses it as well.)"},
    {"id": "pcon-2", "question": "You cut the same dendrogram once at the height 3 and once at the height 7. What's always true?", "options": ["Each group from the lower cut lies completely inside one group from the upper cut", "The lower cut gives fewer groups", "The groups have nothing to do with each other", "The upper cut gives groups of equal size"], "correctAnswer": 0, "explanation": "Merges are never undone. So the groups are nested, like districts in towns and towns in countries. With k-means for k = 3 and k = 7, that isn't guaranteed."},
    {"id": "pcon-3", "question": "Single linkage was perfect at the river, and with 30 additional lonely people it got the value 0. Why?", "options": ["It can't handle more than 300 points", "The features weren't scaled", "The river is curved", "The loneliest person is farther away from everybody than the banks are from each other, so \"2 groups\" means: this person, and all the rest"], "correctAnswer": 3, "explanation": "The last merge is the one with the largest gap, and that now belongs to an outlier. A single point is enough to use up a group."},
]

QUIZ = [
    {"id": "q1", "type": "multi-select", "dimension": "Theory", "question": "Which statements are true? Select all.", "options": ["DBSCAN can leave points without a group", "DBSCAN needs the number of groups", "A dendrogram can be cut at different heights without calculating it again", "A border point is a noise point with many neighbours", "A larger ε never turns a core point into a normal one"], "correctAnswer": [0, 2, 4], "explanation": "The number of groups results by itself. And a border point belongs to a group. With longer arms, nobody loses a neighbour, so core points stay core points."},
    {"id": "q2", "type": "numerical", "dimension": "Numerical", "question": "You build a tree for 40 examples and stop as soon as 5 groups are left. How many merges was that?", "correctAnswer": "35", "tolerance": 0.001, "explanation": "Each merge makes one group fewer: $40 - 5 = 35$."},
    {"id": "q3", "type": "true-false", "dimension": "Theory", "question": "If a result has a higher silhouette than another one, its groups are closer to the truth.", "options": ["True", "False"], "correctAnswer": 1, "explanation": "False: the silhouette prefers compact groups. At the river, the wrong solution of k-means had 0.52, and the right one only 0.35."},
    {"id": "q4", "type": "numerical", "dimension": "Numerical", "question": r"Points at $1, 2, 3, 4, 5, 10$, with $\varepsilon = 1$ and `min_samples` $= 3$. How many core points are there?", "correctAnswer": "3", "tolerance": 0.001, "explanation": "2, 3 and 4 each have three points within reach. 1 and 5 are border points, and 10 is noise."},
    {"id": "q5", "type": "mcq", "dimension": "Intuition", "question": "Two long, parallel crowds, a clear gap between them, and 5% scattered points. You don't know how many groups there are. What do you try first?", "options": ["k-means with k = 2", "Single linkage, cut so that 2 groups remain", "Ward", "DBSCAN"], "correctAnswer": 3, "explanation": "Long shapes rule out k-means and Ward, and the scattered points ruin single linkage. DBSCAN copes with both, and doesn't need the number."},
    {"id": "q6", "type": "numerical", "dimension": "Numerical", "question": r"$A = \{2, 6\}$ and $B = \{10, 15\}$. What's their distance with single linkage?", "correctAnswer": "4", "tolerance": 0.001, "explanation": "The closest pair is 6 and 10."},
    {"id": "q7", "type": "debugging", "dimension": "Coding", "question": "This DBSCAN connects groups that should be separate, whenever a few single points lie between them. What's wrong?", "code": "while todo:\n    p = todo.pop()\n    for q in near[p]:\n        if labels[q] == -1:\n            labels[q] = cluster\n            todo.append(q)",
     "options": ["`todo.pop(0)` must be used", "It's not checked whether `p` is a core point: border points pass the news on, too", "`cluster` must be increased inside the loop", "Noise must have the label 0"], "correctAnswer": 1, "explanation": "Before the inner loop, `if len(near[p]) >= min_samples:` is missing. As it is, everybody within reach passes the news on, and that's single linkage with a cut at ε."},
    {"id": "q8", "type": "interpretation", "dimension": "Practical", "question": "DBSCAN on 10,000 customers gives: 1 group with 9,960 customers, and 40 noise points. What's the most sensible next step?", "options": ["Report that all the customers are the same", "Choose a larger ε", "Check the scaling, try smaller values of ε, and look at whether separate groups appear at all", "Delete the 40 customers and use k-means"], "correctAnswer": 2, "explanation": "The arms are probably too long. But if no value gives several stable groups, there may simply be one large cloud. That's a result, too."},
    {"id": "q9", "type": "ordering", "dimension": "Practical", "question": "Order the steps of a careful analysis with DBSCAN.", "items": ["Compare the results for several values of ε around the bend", "Scale the features", "Look at the typical values of each group and ask whether they make sense", "Sort the distances to the k-th neighbour and look for the bend"], "correctAnswer": [1, 3, 0, 2], "explanation": "Without scaling, the distances mean nothing. Without the bend, you're searching in the dark. And at the end, a person has to judge."},
    {"id": "q10", "type": "interview", "dimension": "Intuition", "question": "An interviewer asks: *\"When would you use DBSCAN instead of k-means, and what are its weaknesses?\"* Write your answer, then tick the points you covered.",
     "correctAnswer": ["DBSCAN when the groups have arbitrary shapes, their number is unknown, or there are outliers that shouldn't belong to any group",
                       "It has two settings, eps and min_samples; eps can be chosen with the sorted k-distance curve, and the features have to be scaled",
                       "Weaknesses: groups with different densities (HDBSCAN helps), many features, and no direct prediction for new points"], "explanation": "The strongest answers also mention how you'd check the result, since there are no labels."},
]

chapter = {
    "id": "un-dbscan-hierarchical", "slug": SLUG, "title": "DBSCAN & Hierarchical Clustering",
    "glossary": [
        {"term": "DBSCAN", "definition": "A clustering method for which groups are connected crowded places. It finds the number of groups by itself, and marks lonely points as noise."},
        {"term": "core point", "definition": "A point with at least min_samples points within the distance ε, itself included. It passes its group on to its neighbours."},
        {"term": "border point", "definition": "A point that isn't a core point, but lies within ε of one. It belongs to the group, but doesn't pass it on."},
        {"term": "noise point", "definition": "A point that isn't within reach of any core point. It gets no group (in scikit-learn: the label −1)."},
        {"term": "agglomerative clustering", "definition": "Everybody starts as a group of their own, and the two closest groups are merged again and again."},
        {"term": "dendrogram", "definition": "The family tree of all the merges. The height of a bridge shows how far apart the two groups were."},
        {"term": "linkage", "definition": "The rule for the distance between two groups: closest pair (single), farthest pair (complete), mean of all pairs (average), or growth of the inertia (Ward)."},
        {"term": "Ward linkage", "definition": "Merge the two groups for which the inertia grows least.", "latex": r"\tfrac{n_A n_B}{n_A + n_B}\,\lVert\boldsymbol\mu_A - \boldsymbol\mu_B\rVert^2"},
    ],
    "stages": {
        "understand": {"blocks": UNDERSTAND}, "reinforce": REINFORCE,
        "practice": {"tabs": {
            "math": {"questions": [{"id": f"pm-{i}", "type": "math-numerical", "question": q, "answer": a, "tolerance": t, "hint": h} for i, (q, a, t, h) in enumerate(MATH, 1)]},
            "coding": {"questions": CODING}, "concept": {"questions": CONCEPT}}},
        "quiz": {"questions": QUIZ},
        "apply": {
            "instruction": """**Two banks, no labels.** Build both methods from scratch, and send them to the river.

1. `roles` and `k_distances`: who's standing in a crowd, and how long should an arm be?
2. `dbscan`: let the news run.
3. `agglomerate`: the family tree with three kinds of linkage. Keep a table with the distances between the groups. After a merge, you only have to update one row and one column.

Then compare the two halves of the output. Without dust, single linkage is perfect. What do 20 people who walk about do to it? What do they do to DBSCAN? Look at the last merges in the tree: could you have noticed the problem without knowing the truth? Finally, change the `0.5` in `river` to `0.75`, so that the banks come closer together. Which method gives up first, and why?""",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Who's in a crowd?", "description": "Core, border, noise, and the curve for choosing ε.", "tests": M1_TESTS},
                {"id": "m2", "title": "The news runs", "description": "DBSCAN, without crossing the river.", "tests": M2_TESTS},
                {"id": "m3", "title": "The family tree", "description": "Merge the two closest groups, with three kinds of linkage.", "tests": M3_TESTS}],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS])},
    },
}
for _q in CODING:
    assert run(_q["solution"]) == _q["expected"], (_q["id"], run(_q["solution"]))

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
