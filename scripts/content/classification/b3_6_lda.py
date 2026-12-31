"""
Generates B3.6 "Generative vs. Discriminative Models & LDA" (topics as in ISLP Ch. 4.4 and PRML Ch. 4.2, in our own words).

Run from the repo root (needs scikit-learn for the experiments):
    python3 scripts/content/classification/b3_6_lda.py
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
SLUG = "06-generative-vs-discriminative-lda"
OUT = os.path.join(ROOT, "src", "content", "modules", "classification", "chapters", SLUG + ".json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
near = lambda a, b, t=0.006: abs(a - b) < t
sig = lambda z: 1 / (1 + math.exp(-z))
border = lambda m0, m1, v, p0: (m0 + m1) / 2 + v / (m1 - m0) * math.log(p0 / (1 - p0))
bell = lambda x, m, s: math.exp(-((x - m) ** 2) / (2 * s * s)) / (s * math.sqrt(2 * math.pi))
# one feature: office workers 2, 4, 6 and students 8, 10, 12 (minutes)
assert np.var([2, 4, 6]) * 3 + np.var([8, 10, 12]) * 3 == 16
assert border(4, 10, 4, 0.5) == 7 and near(border(4, 10, 4, 0.8), 7.92)
assert near(bell(8, 4, 2), 0.027, 0.0005) and near(bell(8, 10, 2), 0.121, 0.0005) and near(bell(8, 10, 2) / (bell(8, 4, 2) + bell(8, 10, 2)), 0.82)
assert near(0.8 * bell(8, 4, 2), 0.0216, 0.0001) and near(0.2 * bell(8, 10, 2), 0.0242, 0.0001) and near(0.0242 / 0.0458, 0.53)
assert near(sig(1.5 * (8 - 7)), 0.82) and near(sig(1.5 * 8 - 10.5 + math.log(0.25)), 0.53)
# three groups at x = 8, means 4, 10, 16, variance 4, shares 0.5, 0.3, 0.2
_d = [8 * m / 4 - m * m / 8 + math.log(p) for m, p in ((4, 0.5), (10, 0.3), (16, 0.2))]
_e = np.exp(np.array(_d) - max(_d))
assert np.allclose(np.round(_d, 2), [5.31, 6.30, -1.61]) and np.allclose(np.round(_e / _e.sum(), 2), [0.27, 0.73, 0.00])
# two features: stay and spending
A = np.array([[4, 5], [2, 1], [4, 2], [2, 4.0]])
B = np.array([[8, 4], [4, 2], [6, 3], [6, 3.0]])
SA, SB = [(Q - Q.mean(0)).T @ (Q - Q.mean(0)) for Q in (A, B)]
S = (SA + SB) / 6
assert np.allclose(SA, [[4, 2], [2, 10]]) and np.allclose(SB, [[8, 4], [4, 2]]) and np.allclose(S, [[2, 1], [1, 2]])
W = np.linalg.inv(S) @ (B.mean(0) - A.mean(0))
assert np.allclose(W, [2, -1]) and np.allclose(A @ W - 6, [-3, -3, 0, -6]) and np.allclose(B @ W - 6, [6, 0, 3, 3])
assert near(sig(3), 0.95) and near(sig(-3), 0.05)
maha = lambda v: float(np.array(v) @ np.linalg.inv(S) @ np.array(v))
assert near(maha([2, 2]), 8 / 3) and near(maha([2, -2]), 8) and near(math.exp(-8 / 6), 0.26) and near(math.exp(-4), 0.018, 0.001) and near(-2 * math.log(0.01), 9.21)
# projection
sep = lambda w: float((np.array(w) @ [3, 0]) ** 2 / (np.array(w) @ S @ np.array(w)))
_pc = np.linalg.eigh(np.cov(np.vstack([A, B]).T))[1][:, -1]
assert sep([1, 0]) == 4.5 and sep([0, 1]) == 0 and near(sep([2, -1]), 6) and near(sep(_pc), 3.23) and near(sep([1, 1]), 1.5)
assert np.allclose(np.cov(np.vstack([A, B]).T), [[30 / 7, 6 / 7], [6 / 7, 12 / 7]])
assert (A @ [2, -1]).tolist() == [3, 3, 6, 0] and (B @ [2, -1]).tolist() == [12, 6, 9, 9]
# QDA: same mean 0, spreads 1 and 3
assert near(math.sqrt(math.log(3) * 9 / 4), 1.57) and near(math.sqrt(math.log(9) * 9 / 4), 2.22)
_q = [-math.log(s) - 4 / (2 * s * s) for s in (1, 3)]
assert near(_q[0], -2) and near(_q[1], -1.32) and near(sig(_q[1] - _q[0]), 0.66)
tri = lambda d: d * (d + 1) // 2
assert (tri(2), tri(10), tri(50), tri(784)) == (3, 55, 1275, 307720)
# one extreme customer: 8, 10, 12 and 50 minutes
assert np.mean([8, 10, 12, 50]) == 20 and border(4, 20, 4, 0.5) == 12

# ---------------------------------------------------------------------------
# A real experiment: ten features, 4,000 new examples each time
# ---------------------------------------------------------------------------
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB


def world(n, r, kind, new=False):
    y, Z, m = np.arange(n) % 2, r.normal(size=(n, 10)), np.r_[np.full(4, 1.2), np.zeros(6)]
    X = Z @ (np.eye(10) + 0.5 * np.eye(10, k=1))
    if kind == "own":
        X = np.where(y[:, None] == 1, Z * 2, X)
    X = X + y[:, None] * m
    if kind == "far" and not new:
        X[(y == 1) & (r.random(n) < 0.05)] += 15 * m
    return X, y


MODELS = (LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis, GaussianNB, lambda: LogisticRegression(C=1e6, max_iter=5000))


def table(kind):
    rows = []
    for n in (30, 50, 100, 1000):
        o = []
        for s in range(200 if n < 1000 else 10):
            r = np.random.default_rng(s)
            (X, y), (T, t) = world(n, r, kind), world(4000, r, kind, True)
            o.append([(m().fit(X, y).predict(T) == t).mean() for m in MODELS])
        rows.append([f"{n:,}"] + [f"{100 * v:.0f}%" for v in np.mean(o, 0)])
    return rows


SAME, OWN, FAR = table("same"), table("own"), table("far")
print(SAME, OWN, FAR, sep="\n")
assert SAME[0][1:] == ["74%", "61%", "76%", "72%"] and SAME[1][1:] == ["77%", "68%", "78%", "76%"] and SAME[2][1] == "79%" and SAME[3][1:] == ["82%", "81%", "81%", "82%"]
assert OWN[1][1:] == ["72%", "83%", "89%", "71%"] and OWN[2][2:4] == ["91%", "91%"] and OWN[3][1:] == ["77%", "96%", "92%", "76%"]
assert FAR[2][1:] == ["61%", "66%", "67%", "79%"] and FAR[3][1:] == ["71%", "71%", "64%", "82%"]

TRACE_CODE = """office, students = [2, 4, 6], [8, 10, 12]
m0 = sum(office) // 3
m1 = sum(students) // 3
spread = sum((v - m0) ** 2 for v in office) + sum((v - m1) ** 2 for v in students)
variance = spread // (6 - 2)
border = (m0 + m1) // 2"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {k: (list(v) if isinstance(v, list) else v) for k, v in ns.items() if k != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
for step, note in zip(TRACE, ["Six customers with their minutes.", "First portrait: the centre of the office workers.", "Second portrait: the centre of the students.", "Each customer is compared with the centre of their OWN group.", "Six customers, minus two centres that were calculated from them.", "Equal shares: the border lies in the middle."]):
    step["note"] = note
assert TRACE[4]["vars"]["variance"] == 4 and TRACE[5]["vars"]["border"] == 7

CODE_LDA = """import numpy as np
office   = np.array([[4, 5], [2, 1], [4, 2], [2, 4.0]])      # stay, spending
students = np.array([[8, 4], [4, 2], [6, 3], [6, 3.0]])

m0, m1 = office.mean(axis=0), students.mean(axis=0)
D0, D1 = office - m0, students - m1                          # everybody minus their OWN centre
S = (D0.T @ D0 + D1.T @ D1) / (8 - 2)                        # the common spread
w = np.linalg.solve(S, m1 - m0)
b = -w @ (m0 + m1) / 2 + np.log(0.5 / 0.5)                   # equal shares

print('centres', m0, m1)
print('spread', S.tolist())
print('w =', w.round(3), ' b =', round(float(b), 3))
for name, group in (('office', office), ('students', students)):
    score = group @ w + b
    print(f'{name:<9} scores {score.round(2)}  P(student) {(1 / (1 + np.exp(-score))).round(2)}')"""

CODE_QDA = """import numpy as np
rng = np.random.default_rng(0)

def customers(n):                                  # regulars come at 8:00 sharp, passers-by at any time
    y = np.arange(n) % 2
    return np.where(y == 0, rng.normal(0, 1, n), rng.normal(0, 3, n)), y

def scores(x, mean, var):                          # equal shares, so ln(share) can be left out
    return -0.5 * np.log(var) - (x - mean) ** 2 / (2 * var)

new_x, new_y = customers(20000)
print('customers seen   LDA    QDA')
for n in (10, 100, 1000):
    lda, qda = [], []
    for run in range(200):
        x, y = customers(n)
        a, b = x[y == 0], x[y == 1]
        va, vb = a.var(ddof=1), b.var(ddof=1)
        v = (va + vb) / 2                          # groups of the same size: simply the mean
        lda.append(((scores(new_x, b.mean(), v) > scores(new_x, a.mean(), v)) == new_y).mean())
        qda.append(((scores(new_x, b.mean(), vb) > scores(new_x, a.mean(), va)) == new_y).mean())
    print(f'{n:>14}   {np.mean(lda):.3f}  {np.mean(qda):.3f}')"""

CODE_FAR = """import numpy as np
rng = np.random.default_rng(1)
office, students = rng.normal(4, 2, 50), rng.normal(10, 2, 50)

def lda_border(a, b):
    return (a.mean() + b.mean()) / 2               # groups of the same size

def logistic_border(a, b):
    x, y = np.r_[a, b], np.r_[np.zeros(len(a)), np.ones(len(b))]
    X, w = np.c_[x, np.ones(len(x))], np.zeros(2)
    for step in range(30):                         # Newton's method (A6.5)
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        w += np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + 1e-9 * np.eye(2), X.T @ (y - p))
    return -w[1] / w[0]

print('students who fall asleep   LDA border   logistic border')
for sleepers in (0, 1, 3, 5):
    s = students.copy()
    s[:sleepers] = 90                              # they stay for 90 minutes
    print(f'{sleepers:>24}   {lda_border(office, s):>10.2f}   {logistic_border(office, s):>15.2f}')"""

OUT_LDA, OUT_QDA, OUT_FAR = run(CODE_LDA), run(CODE_QDA), run(CODE_FAR)
print(OUT_LDA, OUT_QDA, OUT_FAR, sep="\n\n")

APPLY_STARTER = '''import numpy as np


def portraits(X, y):
    # TODO: one portrait per class. Return a dictionary with
    #   "classes": the sorted class labels            (K,)
    #   "shares":  how frequent each class is         (K,)
    #   "means":   one centre per row                 (K, d)
    #   "covs":    one covariance matrix per class    (K, d, d), divided by (n_k - 1)
    #   "pooled":  the common covariance matrix       (d, d),    divided by (n - K)
    pass


def lda_scores(model, X):
    # TODO: one row per example, one column per class:
    #   x' S^-1 m_k  -  m_k' S^-1 m_k / 2  +  ln(share_k),   with S = pooled
    pass


def probabilities(scores):
    # TODO: softmax over each row. Subtract the largest score of the row first.
    pass


def qda_scores(model, X, shrink=0.0):
    # TODO: every class has its own matrix, S_k = (1 - shrink) * covs[k] + shrink * pooled.
    #   -ln|S_k| / 2  -  (x - m_k)' S_k^-1 (x - m_k) / 2  +  ln(share_k)
    pass


def best_direction(model):
    # TODO: for exactly two classes: S^-1 (m_1 - m_0), scaled to the length 1
    pass


def strangers(model, X, limit):
    # TODO: True for each example whose squared Mahalanobis distance (with S = pooled)
    # to EVERY centre is larger than the limit
    pass


def customers(n, seed):
    # 0 = office workers, 1 = students, 2 = tourists. Features: stay, spending. Tourists are very different from each other.
    rng = np.random.default_rng(seed)
    y = rng.choice(3, n, p=[0.5, 0.3, 0.2])
    centres = np.array([[3.0, 3.0], [6.0, 3.0], [6.0, 8.0]])
    shapes = np.array([[[1.4, 0.0], [0.7, 1.2]], [[1.4, 0.0], [0.7, 1.2]], [[3.5, 0.0], [-1.5, 2.5]]])
    return centres[y] + np.einsum("nij,nj->ni", shapes[y], rng.normal(size=(n, 2))), y


new_X, new_y = customers(5000, seed=99)
for n in (15, 60, 600):
    model = portraits(*customers(n, seed=4))
    if model is None or lda_scores(model, new_X) is None or qda_scores(model, new_X) is None:
        break
    hit = lambda scores: (model["classes"][scores.argmax(axis=1)] == new_y).mean()
    print(f"{n:>4} customers:  LDA {hit(lda_scores(model, new_X)):.3f}   QDA {hit(qda_scores(model, new_X)):.3f}   QDA, half shrunk {hit(qda_scores(model, new_X, 0.5)):.3f}")
else:
    guest = np.array([[4.5, 2.0], [30.0, 1.0]])
    print("probabilities:", np.round(probabilities(lda_scores(model, guest)), 2).tolist())
    print("a stranger?   ", strangers(model, guest, 9.21))
'''
M1_TESTS = """import numpy as np
_X = np.array([[4, 5], [2, 1], [4, 2], [2, 4], [8, 4], [4, 2], [6, 3], [6, 3.0]])
_y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
_m = portraits(_X, _y)
assert _m is not None, 'portraits returns nothing yet'
assert np.allclose(_m['means'], [[3, 3], [6, 3]]) and np.allclose(_m['shares'], [0.5, 0.5])
assert np.allclose(_m['pooled'], [[2, 1], [1, 2]]), 'compare everybody with the centre of their OWN class, and divide by n - K'
assert np.allclose(_m['covs'][0], [[4 / 3, 2 / 3], [2 / 3, 10 / 3]]) and np.allclose(_m['covs'][1], [[8 / 3, 4 / 3], [4 / 3, 2 / 3]])
_s = lda_scores(_m, _X)
assert _s is not None and _s.shape == (8, 2), 'one row per example, one column per class'
assert np.allclose(_s[:, 1] - _s[:, 0], [-3, -3, 0, -6, 6, 0, 3, 3])
_m = portraits(np.vstack([_X, [[4, 5], [2, 1], [4, 2], [2, 4]]]), np.array(list('bbbbaaaabbbb')))
assert list(_m['classes']) == ['a', 'b'] and np.allclose(_m['shares'], [1 / 3, 2 / 3]), 'the classes can have any names'
_d = np.diff(lda_scores(_m, np.array([[4.5, 3.0]])), axis=1)
assert np.isclose(_d[0, 0], np.log(2)), 'exactly in the middle, only the shares decide'"""
M2_TESTS = """import numpy as np
_p = probabilities(np.array([[1.0, 1.0], [1000.0, 1001.0], [-2000.0, 0.0]]))
assert _p is not None, 'probabilities returns nothing yet'
assert np.allclose(_p, [[0.5, 0.5], [0.268941, 0.731059], [0, 1]]), 'subtract the largest score first'
_m = {'classes': np.array([0, 1]), 'shares': np.array([0.5, 0.5]), 'means': np.zeros((2, 2)),
      'covs': np.array([np.eye(2), 9 * np.eye(2)]), 'pooled': 5 * np.eye(2)}
_q = qda_scores(_m, np.array([[0.0, 0], [2.0, 0], [0, 2.3], [5, 5]]))
assert _q is not None and _q.shape == (4, 2)
assert _q.argmax(axis=1).tolist() == [0, 0, 1, 1], 'inside the circle with the radius 2.22 lies class 0'
assert np.allclose(_q[1] - _q[0], [-2, -2 / 9]) and np.isclose(_q[0, 0] - _q[0, 1], np.log(9))
_t = qda_scores(_m, np.array([[3.0, 1.0]]), shrink=1.0)
assert np.isclose(_t[0, 0], _t[0, 1]), 'fully shrunk, both classes have the same matrix'
_t = qda_scores(_m, np.array([[2.0, 0.0]]), shrink=0.5)
assert np.isclose(_t[0, 0] - _t[0, 1], np.log(7 / 3) - 2 / 3 + 2 / 7)
_m['shares'] = np.array([0.9, 0.1])
_q2 = qda_scores(_m, np.array([[0.0, 0]]))
assert np.isclose(_q2[0, 0] - _q2[0, 1], np.log(81)), 'the shares count here, too'"""
M3_TESTS = """import numpy as np
_X = np.array([[4, 5], [2, 1], [4, 2], [2, 4], [8, 4], [4, 2], [6, 3], [6, 3.0]])
_y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
_m = portraits(_X, _y)
_w = best_direction(_m)
assert _w is not None, 'best_direction returns nothing yet'
assert np.allclose(_w, np.array([2, -1]) / 5 ** 0.5)
_f = lambda w: (w @ (_m['means'][1] - _m['means'][0])) ** 2 / (w @ _m['pooled'] @ w)
assert np.isclose(_f(_w), 6) and all(_f(np.array([np.cos(a), np.sin(a)])) <= 6 + 1e-9 for a in np.linspace(0, np.pi, 50))
_s = strangers(_m, np.array([[3, 3], [5, 5], [5, 1], [8, 5], [12, 3.0]]), 7.9)
assert _s is not None, 'strangers returns nothing yet'
assert [bool(v) for v in _s] == [False, False, False, False, True]
assert [bool(v) for v in strangers(_m, np.array([[5, 1.0], [1, 5.0], [1, 1.0]]), 2.6)] == [False, True, True], 'near ONE of the centres is enough'
_N, _t = customers(5000, 99)
_hit = lambda s: (s.argmax(axis=1) == _t).mean()
_big = portraits(*customers(3000, 1))
assert _hit(qda_scores(_big, _N)) > _hit(lda_scores(_big, _N)) + 0.01, 'with many customers, QDA wins here'"""
_sol = open(os.path.join(HERE, "solutions", SLUG + ".apply.py"), encoding="utf-8").read()
_cust = "\n\n" + APPLY_STARTER[APPLY_STARTER.index("def customers"):APPLY_STARTER.index("new_X, new_y")]
for _q in (M1_TESTS, M2_TESTS, M3_TESTS):
    run(_sol + "\n" + _q)
print(run(_sol + _cust + APPLY_STARTER[APPLY_STARTER.index("new_X, new_y"):]))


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


BELL = lambda m, s: f"{1 / (s * math.sqrt(2 * math.pi)):.5f}*exp(0-(x-({m}))^2/{2 * s * s})"
dots = lambda P, c, l: [{"x": float(a), "y": float(b), "color": c, "radius": 6, **({"label": l} if i == 0 else {})} for i, (a, b) in enumerate(P)]

UNDERSTAND = [
    {"id": "u-story", "type": "story", "title": "The Portrait and the Line", "content": r"""Two people at Meena's stall can tell office workers from students at a glance. Meena wants to know how they do it.

"Easy," says the helper. "I've noticed a line. Whoever stays longer than seven minutes is a student. That's all I know, and that's all I need."

The niece does it differently. "I know what office workers are *like*," she says. "They stay about four minutes, sometimes two, sometimes six. Students stay about ten. When somebody comes, I ask myself: who would rather behave like this?"

"But you both give the same answers," says Meena.

"Today, yes," says the niece. "But wait."

The next week, the office is closed for a holiday. The helper goes on using his line, and is often wrong. The niece says: "Hardly any office workers this week. So if I'm unsure, it's a student." She doesn't have to learn anything new.

And then a man sits down and stays for three hours. "Student!" says the helper, since three hours is more than seven minutes. The niece shakes her head. "I've never seen a student like that. This one is something *else*."

The helper has learned the **line**. The niece has learned the **portraits**. This chapter is about her way."""},
    callout("u-map", "key-idea", "What this chapter is about", r"""
All the classifiers since B2.5 have asked: *where's the border?* Now we ask first: *what does each class look like?* The border then comes out by itself. Five parts:

1. **Two ways of thinking:** portraits or lines.
2. **LDA with one feature:** two bells and the point where they cross.
3. **LDA with several features:** one common shape for everybody, and an old friend at the end.
4. **QDA:** every class gets its own shape. What does this cost?
5. **LDA as a camera**, and an honest test: when do you take which method?

You need Bayes' theorem (A5.2), the bell curve (A5.7), and the covariance matrix (A5.6). A good place for a break is after part 3."""),
    callout("u-two-ways", "definition", "Part 1: Portraits or lines?", r"""
We want to know $P(\text{class} \mid x)$: how probable is each class for this customer? There are two ways to get there.

- A **[[discriminative model]]** learns this probability (or only the border) *directly*. Logistic regression, SVMs and decision trees do it. That's the helper.
- A **[[generative model]]** learns two other things: how frequent each class is, the **[[class prior]]** $\pi_k$, and what the examples of each class look like, $p(x \mid \text{class } k)$. That's the niece.

From the portraits, you get the answer with Bayes' theorem (A5.2):

$$P(k \mid x) = \frac{\pi_k \; p(x \mid k)}{\sum_j \pi_j \; p(x \mid j)}.$$

In words: *how frequent is this class, times how well does it explain what I see?* The class with the largest product wins. The sum below only makes sure that everything adds up to 1.

Why "generative"? Because with a portrait, you can also *generate* new examples: choose a class, and then draw a customer from its portrait. You can't do that with a line."""),
    worked("u-we-bayes", "The niece at work: a customer stays 8 minutes", [
        ("The portraits", r"Office workers: a bell around $4$ minutes with the spread $\sigma = 2$. Students: a bell around $10$, also with $\sigma = 2$."),
        ("How well does each portrait explain 8 minutes?", r"The height of the first bell at 8 is $0.027$ (8 is two spreads away from 4). The height of the second one is $0.121$ (only one spread away from 10)."),
        ("Both groups equally frequent", r"The products are $0.5 \cdot 0.027$ and $0.5 \cdot 0.121$. The $0.5$ cancels: $P(\text{student}) = \frac{0.121}{0.027 + 0.121} \approx 0.82$."),
        ("Now 80% of the customers are office workers", r"$0.8 \cdot 0.027 = 0.0216$ against $0.2 \cdot 0.121 = 0.0242$."),
        ("The answer changes", r"$P(\text{student}) = \frac{0.0242}{0.0458} \approx 0.53$. The same customer, the same portraits, but now it's nearly a coin toss.")],
        "The portraits and the shares are two separate pieces of knowledge. If only the shares change (a holiday, another branch), you replace two numbers and keep the rest."),
    compare("u-table-ways", "The two ways, side by side", ["", "Generative (portraits)", "Discriminative (line)"], [
        ["Learns", "shares and the look of each class", "only the border"],
        ["Examples", "naive Bayes, LDA, QDA", "logistic regression, SVM, trees"],
        ["Strength", "works with little data, if the portraits fit", "doesn't care what the classes look like"],
        ["Weakness", "wrong portraits give a wrong border", "needs more data"],
        ["Extras", "new shares, missing values, \"this is neither\"", "none of these for free"]]),
    predict("u-prediction-nb", "You already know one generative model from B3.2: naive Bayes. How does it draw its portraits?", ["It takes one bell for all the features together", "It draws each feature on its own and multiplies, as if they had nothing to do with each other", "It only remembers the border", "It stores all the examples"],
        "It draws each feature on its own and multiplies.", "That's the *naive* assumption: inside a class, the features are independent. LDA will drop it: it also notices which features go *together*."),

    # ----------------------------------------------------------------- part 2
    callout("u-lda1", "definition", "Part 2: Two bells with the same width", r"""
**[[Linear Discriminant Analysis]]** (LDA) makes two assumptions:

1. The examples of each class follow a **bell curve** with its own centre $\mu_k$.
2. All the classes have the **same spread** $\sigma$.

So learning is only counting and averaging. There's no learning rate, and there are no steps:

- $\pi_k$: the share of class $k$ in the data,
- $\mu_k$: the mean of its examples,
- $\sigma^2$: the common variance.

The place where the two products are equal is the **[[Bayes decision boundary]]**. On one side of it, the first class is more probable, and on the other side the second one."""),
    worked("u-we-fit", "Learn both portraits from six customers", [
        ("The data", r"Office workers: $2, 4, 6$ minutes. Students: $8, 10, 12$ minutes."),
        ("The centres", r"$\mu_0 = 4$ and $\mu_1 = 10$."),
        ("The common spread", r"Compare everybody with the centre of their *own* group. Office: $(-2)^2 + 0^2 + 2^2 = 8$. Students: also $8$. Together $16$."),
        ("Divide by what?", r"Not by 6, but by $6 - 2 = 4$: two centres were calculated from the same data (it's the $n - 1$ from A5.5, once per group). So $\sigma^2 = \frac{16}{4} = 4$, and $\sigma = 2$."),
        ("The shares", r"$\pi_0 = \pi_1 = \frac{3}{6}$.")],
        "That was the whole training. One walk through the data, and you're done. The most frequent mistake: calculating the spread around the *common* mean of 7. That would mix up \"the groups are far apart\" with \"the groups are wide\"."),
    callout("u-border", "theorem", "Where's the border?", r"""
Set both products equal and take the logarithm. The $x^2$ appears on both sides *with the same factor*, because the spreads are equal, so it cancels! What's left is a simple formula:

$$x^* = \underbrace{\frac{\mu_0 + \mu_1}{2}}_{\text{the middle}} + \underbrace{\frac{\sigma^2}{\mu_1 - \mu_0}\,\ln\frac{\pi_0}{\pi_1}}_{\text{the push}}.$$

- With equal shares, $\ln 1 = 0$: the border is exactly in the middle.
- If class 0 is more frequent, it gets more room: the border moves *towards the rarer class*.
- The push is strong if the bells overlap a lot (large $\sigma^2$, centres close together). If the groups are clearly separated, the shares hardly matter."""),
    worked("u-we-border", "The border, and how far a holiday pushes it", [
        ("Equal shares", r"$x^* = \frac{4 + 10}{2} = 7$ minutes. That's the helper's line!"),
        ("80% office workers", r"$\ln\frac{0.8}{0.2} = \ln 4 \approx 1.386$. The push: $\frac{4}{6} \cdot 1.386 \approx 0.92$. So $x^* \approx 7.92$."),
        ("Does that fit our example?", r"The customer with 8 minutes is now only just on the students' side. That's why we got $0.53$."),
        ("Wider bells", r"With $\sigma^2 = 16$ instead of 4, the push would be four times as large: $3.7$ minutes. If the evidence is weak, the previous knowledge counts more.")],
        "The helper's line of 7 minutes was only right for *one* mixture of customers. The niece's formula knows the line for every mixture."),
    viz("u-viz-bells", "Move the shares, and watch the border", "function-plot", {
        "x": {"min": -2, "max": 16, "label": "minutes at the stall"}, "y": {"min": 0, "max": 0.2, "label": "share × bell"},
        "params": [{"name": "p", "min": 0.05, "max": 0.95, "step": 0.05, "value": 0.5, "label": "share of the office workers"}],
        "functions": [{"expr": "p*" + BELL(4, 2), "label": "office workers", "color": BLUE}, {"expr": "(1-p)*" + BELL(10, 2), "label": "students", "color": PURPLE}],
        "points": [{"x": "7+2/3*log(p/(1-p))", "y": "p*0.19947*exp(0-(3+2/3*log(p/(1-p)))^2/8)", "label": "border", "color": ORANGE}],
        "instructions": "Both curves already contain the share: that's exactly the product from Bayes' theorem. The border is where they cross. At 0.5, it's at 7. Go to 0.95: the border moves only to about 9, although there are 19 office workers for every student. The bells are clearly apart, so the minutes still tell you more than the shares."}),
    {"id": "u-qc", "type": "quick-check", "data": {"question": r"Two groups have the centres $\mu_0 = 1$ and $\mu_1 = 7$, the same spread, and equal shares. Where's the border?", "format": "numeric", "answer": "4", "tolerance": 0.001, "explanation": r"In the middle: $\frac{1 + 7}{2} = 4$. The spread doesn't matter here, because the logarithm of equal shares is 0."}},
    callout("u-sigmoid", "key-idea", "Look who's hiding in there: the sigmoid", r"""
Calculate how the probability changes with $x$. Divide the two products and take the logarithm. Again, the $x^2$ disappears, and what's left is a *straight line*:

$$\ln\frac{P(1 \mid x)}{P(0 \mid x)} = w\,x + b, \qquad w = \frac{\mu_1 - \mu_0}{\sigma^2}.$$

But that's exactly the form of logistic regression (B2.5): $P(1 \mid x) = \sigma(wx + b)$, here with the sigmoid function $\sigma(\cdot)$. We never put a sigmoid in. It came out of two bells with the same width.

For our customers: $w = \frac{10 - 4}{4} = 1.5$, and with equal shares $b = -1.5 \cdot 7 = -10.5$. At 8 minutes, that's the score $1.5$, and $\sigma(1.5) \approx 0.82$ ✓.

So LDA and logistic regression draw the *same kind* of line. They only find it in different ways: LDA by averaging, and logistic regression by searching."""),
    viz("u-viz-sigmoid", "The same customers, seen as a probability", "function-plot", {
        "x": {"min": -2, "max": 16, "label": "minutes at the stall"}, "y": {"min": 0, "max": 1, "label": "P(student)"},
        "params": [{"name": "s", "min": 1, "max": 5, "step": 0.25, "value": 2, "label": "common spread"}, {"name": "p", "min": 0.05, "max": 0.95, "step": 0.05, "value": 0.5, "label": "share of the office workers"}],
        "functions": [{"expr": "1/(1+exp(0-(6/s^2*(x-7)-log(p/(1-p)))))", "label": "P(student)", "color": PURPLE}, {"expr": "0.5", "label": "undecided", "color": GREY, "dashed": True}],
        "points": [{"x": "8", "y": "1/(1+exp(0-(6/s^2-log(p/(1-p)))))", "label": "8 minutes", "color": ORANGE}],
        "instructions": "Two sliders with two different jobs. The spread changes the *steepness*: narrow bells give a sharp decision, and wide ones a hesitant one. The share *shifts* the curve sideways without changing its shape. In logistic regression, these are the weight and the bias."}),
    worked("u-we-three", "Three groups at once", [
        ("A third portrait", r"Now tourists come as well. Centres: office $4$, students $10$, tourists $16$. Common $\sigma^2 = 4$. Shares: $0.5$, $0.3$, $0.2$."),
        ("One score per class", r"Leave out everything that's equal for all the classes. What remains is $\delta_k(x) = \frac{x\,\mu_k}{\sigma^2} - \frac{\mu_k^2}{2\sigma^2} + \ln \pi_k$."),
        ("Office, at 8 minutes", r"$\frac{8 \cdot 4}{4} - \frac{16}{8} + \ln 0.5 = 8 - 2 - 0.69 = 5.31$."),
        ("Students", r"$\frac{8 \cdot 10}{4} - \frac{100}{8} + \ln 0.3 = 20 - 12.5 - 1.20 = 6.30$."),
        ("Tourists", r"$\frac{8 \cdot 16}{4} - \frac{256}{8} + \ln 0.2 = 32 - 32 - 1.61 = -1.61$."),
        ("The answer", r"The largest score wins: student. Softmax (B2.6) turns the scores into probabilities: $0.27$, $0.73$ and $0.00$.")],
        "With several classes, nothing changes: one score per class, each of them a straight line in x. You never need \"one against the rest\", because every portrait stands on its own."),

    # ----------------------------------------------------------------- part 3
    callout("u-lda2", "definition", "Part 3: Several features, one common shape", r"""
With several features, a bell becomes a hill, and its contour lines are ellipses (A5.7). The spread is now a *matrix*: how wide the cloud is in each direction, and which features go *together*.

LDA assumes that all the classes have the same matrix: the ellipses have the same size and the same tilt, only their centres are different. It's called the **[[pooled covariance]]** $S$:

$$S = \frac{1}{n - K} \sum_{k} \sum_{i \text{ in class } k} (\mathbf{x}_i - \boldsymbol\mu_k)(\mathbf{x}_i - \boldsymbol\mu_k)^\top.$$

It's the same recipe as before: compare everybody with the centre of their own class, add everything up, and divide by the number of examples minus the number of classes $K$.

For two classes, the border is then a straight line (or a plane) with

$$\mathbf{w} = S^{-1}(\boldsymbol\mu_1 - \boldsymbol\mu_0), \qquad b = -\mathbf{w}^\top\,\frac{\boldsymbol\mu_0 + \boldsymbol\mu_1}{2} - \ln\frac{\pi_0}{\pi_1}.$$

The part in brackets is the way from one centre to the other. $S^{-1}$ corrects this direction. *What* it corrects is the most interesting thing in this chapter."""),
    worked("u-we-pooled", "Eight customers: the common shape", [
        ("The data", r"Two features: how long somebody stays, and how much they spend. Office: $(4,5), (2,1), (4,2), (2,4)$. Students: $(8,4), (4,2), (6,3), (6,3)$."),
        ("The centres", r"Office: $(3, 3)$. Students: $(6, 3)$. On average, both groups spend *the same*."),
        ("Office minus its centre", r"$(1,2), (-1,-2), (1,-1), (-1,1)$. The sums: squares of the first number: $4$. Squares of the second: $10$. Products: $2 + 2 - 1 - 1 = 2$."),
        ("Students minus their centre", r"$(2,1), (-2,-1), (0,0), (0,0)$. The sums: $8$, $2$, and products $2 + 2 = 4$."),
        ("Add up, and divide by 8 − 2", r"$S = \frac16 \begin{pmatrix} 4+8 & 2+4 \\ 2+4 & 10+2 \end{pmatrix} = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}$."),
        ("Read it", r"The 1 outside the diagonal is positive: *within* a group, whoever stays longer usually spends more, too.")],
        "Naive Bayes would set this 1 to 0. In a moment, you'll see what would be lost."),
    worked("u-we-w", "The direction, and a surprise", [
        ("The inverse", r"$S^{-1} = \frac{1}{2 \cdot 2 - 1 \cdot 1}\begin{pmatrix} 2 & -1 \\ -1 & 2 \end{pmatrix} = \frac13\begin{pmatrix} 2 & -1 \\ -1 & 2 \end{pmatrix}$."),
        ("The way between the centres", r"$(6, 3) - (3, 3) = (3, 0)$."),
        ("Multiply", r"$\mathbf{w} = \frac13 (2 \cdot 3,\; -1 \cdot 3) = (2, -1)$."),
        ("The surprise", r"Spending gets the weight $-1$, although both groups spend the same on average! How can a feature without any difference be useful?"),
        ("Think about it", r"Somebody stays for 5. That's between the groups. If they spend a lot, their long stay is *explained* by it: an office worker with a big order. If they spend little and still stay so long, it's a student with a book and one single chai."),
        ("The bias", r"The middle of the centres is $(4.5, 3)$. $b = -(2 \cdot 4.5 - 1 \cdot 3) = -6$, with equal shares.")],
        "A feature can be worthless on its own and valuable together with another one. If you sort features out one by one (\"no difference between the classes, so throw it away\"), you'd have lost this information."),
    worked("u-we-scores", "Check all eight customers", [
        ("The rule", r"Score $= 2 \cdot \text{stay} - \text{spending} - 6$. Positive means student."),
        ("The office workers", r"$(4,5)$: $8 - 5 - 6 = -3$. $(2,1)$: $-3$. $(2,4)$: $-6$. All three are right."),
        ("The students", r"$(8,4)$: $16 - 4 - 6 = 6$. $(6,3)$: $3$, twice. Right."),
        ("And (4, 2)?", r"$8 - 2 - 6 = 0$. Exactly on the border."),
        ("Is that a failure?", r"Look at the data: $(4, 2)$ occurs in *both* groups. One office worker and one student look exactly alike. So 50:50 is the only honest answer."),
        ("As a probability", r"Score 3: $\sigma(3) \approx 0.95$. Score $-3$: $0.05$.")],
        "No method in the world gets both customers at (4, 2) right. What's still wrong with perfect portraits is called the *Bayes error*. It lies in the data, and not in the model."),
    viz("u-viz-plane", "The eight customers and the border", "geometry", {
        "range": {"x": [0, 9], "y": [0, 6]}, "xAxisLabel": "stay", "yAxisLabel": "spending", "showGrid": True,
        "points": dots([(4, 5), (2, 1), (2, 4)], BLUE, "office") + dots([(8, 4), (6, 3)], PURPLE, "student") + [{"x": 4, "y": 2, "color": ORANGE, "radius": 7, "label": "one of each"}, {"x": 3, "y": 3, "color": GREY, "radius": 4, "label": "centre"}],
        "lines": [{"m": 2, "c": -6, "label": "LDA", "color": "#330C2F"}],
        "segments": [{"from": [4.5, 0], "to": [4.5, 6], "color": GREY, "dashed": True}]}),
    callout("u-tilt", "note", "Why is the border tilted?", r"""
The dashed line is what you'd get without $S^{-1}$: straight across between the two centres. It only looks at the stay.

The real border is tilted, because the clouds are tilted as well: they run from the bottom left to the top right. If you go *along* the cloud (stay longer *and* spend more), you hardly leave your group. If you go *across* it, you quickly end up in the other one.

So "far away" depends on the direction. There's a distance that takes this into account: the **[[Mahalanobis distance]]** $D^2 = (\mathbf{x} - \boldsymbol\mu)^\top S^{-1} (\mathbf{x} - \boldsymbol\mu)$. It counts in spreads of the cloud, and not in centimetres on the paper.

With this, LDA can be said in one sentence: **take the class whose centre is closest, measured in the shape of the cloud** (and give frequent classes a small bonus)."""),
    worked("u-we-maha", "Equally far away, and yet not", [
        ("Two steps from the same centre", r"From an office centre $(3, 3)$, one customer is at $(5, 5)$ and another one at $(5, 1)$. On paper, both are $\sqrt{8} \approx 2.8$ away."),
        ("Along the cloud", r"$(2, 2)$: $\frac13(2 \cdot 2^2 - 2 \cdot 2 \cdot 2 + 2 \cdot 2^2) = \frac{8}{3} \approx 2.7$."),
        ("Across the cloud", r"$(2, -2)$: $\frac13(8 + 8 + 8) = 8$. Three times as far!"),
        ("How unusual is this?", r"With two features, the share of a bell that lies further outside than $D^2$ is $e^{-D^2/2}$. So $26\%$ for the first customer, and only $1.8\%$ for the second one.")],
        "The niece's sentence \"I've never seen anybody like that\" now has a number."),
    predict("u-prediction-stranger", "Back to one feature: centres 4 and 10, spread 2. A man stays for 180 minutes. What does the *probability* of LDA say?", ["50:50, because he's unusual", "Practically 100% student", "0% for both", "Practically 100% office worker"],
        "Practically 100% student.", r"The score is $1.5 \cdot (180 - 7) \approx 260$. The formula only compares *these two* portraits, and 10 is a little less impossible than 4. But look at the portrait itself: he's $\frac{180 - 10}{2} = 85$ spreads away from the students! A generative model can notice this, and say *neither*. A pure line can't."),
    callout("u-extras", "key-idea", "Three things that you only get from portraits", r"""
1. **New shares.** If the mixture changes, you replace $\ln \pi_k$, and nothing has to be trained again.
2. **"This is neither."** If $D^2$ is large for *all* the classes, the example doesn't fit any portrait. With two features, for instance, $D^2 = 9.21$ is the limit beyond which only 1% of a class lies. In B5.5, a whole chapter will be about such outliers.
3. **Missing values.** Somebody forgot to write down the spending? Then use only the part of the portrait that belongs to the stay: its centre and its variance. For a bell, you simply cross out the row and the column. A line $2 \cdot \text{stay} - \text{spending} - 6$ can't do anything without the second number."""),

    # ----------------------------------------------------------------- part 4
    callout("u-qda", "definition", "Part 4: QDA, a shape for everybody", r"""
What if the clouds *don't* have the same shape? **[[Quadratic Discriminant Analysis]]** (QDA) gives every class its own matrix $S_k$. The score is then

$$\delta_k(\mathbf{x}) = -\tfrac12 \ln|S_k| \;-\; \tfrac12 D_k^2(\mathbf{x}) \;+\; \ln \pi_k.$$

- $D_k^2$: how far away is the centre, *measured in the shape of this class*?
- $\ln|S_k|$: a fine for wide classes. Whoever explains everything explains nothing particularly well: a wide bell is low.
- $\ln \pi_k$: the share, as before.

Now the squares *don't* cancel any more. So the border is curved: a circle, an ellipse, a parabola, or a hyperbola. That's where the name comes from."""),
    worked("u-we-qda", "The same centre, and still different", [
        ("Two groups at 8 o'clock", r"The regulars arrive at 8:00 sharp, with a spread of 1 minute. Passers-by come at any time, on average also at 8:00, but with a spread of 3. Equal shares."),
        ("What does LDA do?", r"Both centres are 0, so $\mu_1 - \mu_0 = 0$ and $w = 0$. It sees no difference at all, and can only guess."),
        ("QDA: the scores", r"With one feature, $-\frac12\ln|S_k|$ is simply $-\ln \sigma_k$. Regulars: $-\ln 1 - \frac{x^2}{2}$. Passers-by: $-\ln 3 - \frac{x^2}{18}$."),
        ("A customer at 8:02", r"Regulars: $0 - 2 = -2$. Passers-by: $-1.10 - 0.22 = -1.32$. The larger one wins: a passer-by, with $\sigma(-1.32 + 2) \approx 66\%$."),
        ("Where's the border?", r"$\frac{x^2}{2} - \frac{x^2}{18} = \ln 3$, so $\frac49 x^2 = 1.10$ and $x \approx \pm 1.57$."),
        ("Two borders!", r"Between 1.57 minutes before and after 8:00: a regular. Outside, on *both* sides: a passer-by.")],
        "One straight cut could never do this. The information was not in the *place* of the groups, but in their *width*."),
    viz("u-viz-qda", "A narrow and a wide bell with the same centre", "function-plot", {
        "x": {"min": -9, "max": 9, "label": "minutes before or after 8:00"}, "y": {"min": 0, "max": 0.42, "label": "height of the bell"},
        "params": [{"name": "s", "min": 1.1, "max": 5, "step": 0.1, "value": 3, "label": "spread of the passers-by"}],
        "functions": [{"expr": BELL(0, 1), "label": "regulars (spread 1)", "color": BLUE}, {"expr": "0.39894/s*exp(0-x^2/(2*s^2))", "label": "passers-by", "color": PURPLE}],
        "points": [{"x": "sqrt(2*log(s)/(1-1/s^2))", "y": "0.39894*exp(0-log(s)/(1-1/s^2))", "label": "border", "color": ORANGE}, {"x": "0-sqrt(2*log(s)/(1-1/s^2))", "y": "0.39894*exp(0-log(s)/(1-1/s^2))", "label": "border", "color": ORANGE}],
        "instructions": "The curves cross twice, so there are two borders. Make the passers-by wider: their bell gets lower everywhere in the middle (that's the fine), and higher outside. At 1.1, the two groups are nearly the same, and no method can tell them apart."}),
    viz("u-viz-circle", "With two features, the border becomes a circle", "geometry", {
        "range": {"x": [-7, 7], "y": [-6, 6]}, "xAxisLabel": "feature 1", "yAxisLabel": "feature 2", "showGrid": True,
        "circles": [{"center": [0, 0], "radius": 2.22, "color": ORANGE, "label": "QDA border"}],
        "points": dots([(0.4, 0.8), (-0.9, 0.3), (0.2, -1.1), (1.2, -0.4), (-0.6, -0.7), (-0.3, 1.5), (0.9, 1.0)], BLUE, "regular") + dots([(4.2, 1.5), (-3.1, 2.6), (1.0, 4.4), (-4.6, -1.2), (2.3, -3.6), (-1.4, -4.3), (5.1, -2.2), (1.6, 0.4)], PURPLE, "passer-by")}),
    callout("u-price", "warning", "What does the freedom cost?", r"""
A covariance matrix for $d$ features has $\frac{d(d+1)}{2}$ different numbers (it's symmetric). LDA needs it once, and QDA once *per class*. And here's the catch: each class has to estimate its own matrix from its *own* examples only.

With 50 features and 5 classes, LDA learns 1,275 spreads, and QDA 6,375. If a class has only 40 examples, its matrix can't even be inverted: 40 points don't fill a space with 50 dimensions, so in some directions, the spread seems to be exactly 0.

It's the old balance from B1.3. LDA has more *bias* (it insists on one shape), and QDA has more *variance* (it believes every coincidence)."""),
    compare("u-table-count", "How many numbers for the spreads? (3 classes)", ["Features", "Naive Bayes", "LDA", "QDA"], [[str(d) if d < 1000 else f"{d:,}", f"{3 * d:,}", f"{tri(d):,}", f"{3 * tri(d):,}"] for d in (2, 10, 50, 784)]),
    callout("u-shrink", "note", "The middle way: shrinking", r"""
You don't have to choose between "all the same" and "all different". Mix them:

$$S_k(\alpha) = (1 - \alpha)\, S_k + \alpha\, S.$$

With $\alpha = 0$, that's QDA. With $\alpha = 1$, everybody has the same matrix, so it's LDA. In between, each class keeps a bit of its own shape and borrows the rest from the others. You choose $\alpha$ by cross-validation (B1.7).

LDA itself can be shrunk as well, towards a simple round cloud. In scikit-learn: `LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')`. As soon as you have more than about a tenth as many features as examples, always try it. It's the same idea as ridge regression (B2.4): a small bias that saves a lot of variance."""),
    {"id": "u-counter", "type": "counterexample", "title": "More flexible, so better?", "meta": {
        "misconception": "QDA contains LDA as a special case. So it's always at least as good, and I can forget LDA.",
        "correction": "It can represent more, but it also has to learn more. In our test below, all the classes really have the same shape. With 50 examples and 10 features, LDA gets 77% of the new examples right, and QDA only 68%. It sees different shapes where there are only coincidences. With 1,000 examples, the two are practically equal. So QDA doesn't lose because its idea is wrong, but because it can't afford it yet."}},

    # ----------------------------------------------------------------- part 5
    callout("u-camera", "definition", "Part 5: LDA as a camera", r"""
LDA has a second job. Imagine that you have to photograph the two clouds, but the photo has only *one* dimension: everybody becomes a point on a line. From which direction do you take the picture, so that the groups are as clearly separated as possible?

Ronald Fisher asked this in 1936. His answer: don't only look at how far apart the centres are in the photo, but divide it by how wide the groups are in it:

$$J(\mathbf{v}) = \frac{(\text{distance of the centres in the photo})^2}{\text{variance within the groups in the photo}} = \frac{\big(\mathbf{v}^\top(\boldsymbol\mu_1 - \boldsymbol\mu_0)\big)^2}{\mathbf{v}^\top S\, \mathbf{v}}.$$

The best direction is $S^{-1}(\boldsymbol\mu_1 - \boldsymbol\mu_0)$. That's our $\mathbf{w}$! So the same calculation gives you the border *and* the best photo.

With $K$ classes, you get up to $K - 1$ such directions (three centres lie in a plane, so two are enough). That's a way to reduce hundreds of features to a few, *using the labels*."""),
    worked("u-we-photo", "Four photos of the same eight customers", [
        ("Only the stay: direction (1, 0)", r"Distance of the centres: 3. Variance: 2. $J = \frac{9}{2} = 4.5$."),
        ("Only the spending: (0, 1)", r"Distance 0. $J = 0$: both groups lie on top of each other."),
        ("The direction of LDA: (2, −1)", r"Each customer becomes $2 \cdot \text{stay} - \text{spending}$. Office: $3, 3, 6, 0$, mean 3. Students: $12, 6, 9, 9$, mean 9."),
        ("Its value", r"Distance 6. Variance within the groups: $\frac{(0 + 0 + 9 + 9) + (9 + 9 + 0 + 0)}{6} = 6$. $J = \frac{36}{6} = 6$. The best of all."),
        ("The direction with the largest spread", r"If you ignore the groups, all eight customers together spread most along about $(0.96, 0.29)$. There, $J \approx 3.2$. Worse than the stay alone!")],
        "The last direction is the one that PCA would take (B5.3). It looks for a lot of *movement*, and doesn't know the labels. LDA looks for *separation*."),
    viz("u-viz-photo", "Walk around the clouds with the camera", "function-plot", {
        "x": {"min": -90, "max": 90, "label": "direction of the photo (degrees)"}, "y": {"min": 0, "max": 7, "label": "separation J"},
        "params": [{"name": "a", "min": -90, "max": 90, "step": 1, "value": 0, "label": "your direction"}],
        "functions": [{"expr": "9*cos(x*pi/180)^2/(2+sin(2*x*pi/180))", "label": "J for our eight customers", "color": PURPLE}],
        "points": [{"x": "a", "y": "9*cos(a*pi/180)^2/(2+sin(2*a*pi/180))", "label": "you", "color": ORANGE}, {"x": "-26.565", "y": "6", "label": "LDA: (2, −1)", "color": BLUE}, {"x": "16.8", "y": "3.23", "label": "largest spread", "color": GREY}],
        "instructions": "0 degrees means: only the stay counts. 90 degrees: only the spending, and there's nothing to see. Find the best place. It's at about −27 degrees, exactly the direction (2, −1) from our calculation. Notice how flat the top is: a slightly wrong direction does hardly any harm."}),
    callout("u-test", "key-idea", "And now honestly: which one is better?", r"""
We've tested four methods with ten features, and always measured the accuracy on 4,000 *new* examples. Three worlds:

- **World 1:** both classes are bells with the *same* shape. That's exactly what LDA believes.
- **World 2:** both are bells, but with *different* shapes. That's what QDA believes.
- **World 3:** like world 1, but 5% of the training examples of one class are far outside (typing errors, for example).

Look at the tables before you read on. Who wins with little data, and who with a lot?"""),
    compare("u-table-same", "World 1: the same shape", ["Training examples", "LDA", "QDA", "Naive Bayes", "Logistic regression"], SAME),
    compare("u-table-own", "World 2: different shapes", ["Training examples", "LDA", "QDA", "Naive Bayes", "Logistic regression"], OWN),
    compare("u-table-far", "World 3: 5% are far outside", ["Training examples", "LDA", "QDA", "Naive Bayes", "Logistic regression"], FAR),
    worked("u-we-tables", "What the tables tell you", [
        ("World 1, little data", r"LDA is only 1 to 2 points ahead of logistic regression. That's less than many books make you expect. With 1,000 examples, there's no difference left."),
        ("The surprise", r"With 30 and 50 examples, *naive Bayes* is the best, although its assumption is wrong here! It has the fewest numbers to learn. With little data, being simple is worth more than being right."),
        ("World 2", r"LDA and logistic regression stop at about 77%, no matter how much data you give them: a straight line can't do more. QDA becomes the best, but it needs more than 100 examples to overtake naive Bayes."),
        ("World 3", r"With 100 examples, LDA gets only 61%, instead of 79% in world 1. Logistic regression hardly notices anything."),
        ("Why?", r'''A few extreme values pull the mean and blow up the variance, and LDA's line is made *only* of these. Logistic regression asks each example "are you on the right side?". Somebody who's far out on the right side answers "yes", and has no further influence.''')],
        "The portraits are a bet. If they fit, you win with little data. If they don't, you lose, even with a lot of it."),
    worked("u-we-outlier", "One sleeping student is enough", [
        ("Before", r"Office: $2, 4, 6$. Students: $8, 10, 12$. The border is at $7$, and all six are right."),
        ("Somebody falls asleep", r"A fourth student stays for 50 minutes. The students' centre moves from $10$ to $\frac{80}{4} = 20$."),
        ("The new middle", r"$\frac{4 + 20}{2} = 12$ (with equal shares)."),
        ("The damage", r"The students with 8 and 10 minutes are now taken for office workers, and the one with 12 is exactly on the border."),
        ("What helps?", r"Look at the data first. Remove typing errors, take the logarithm of skewed features (B6.1), or use the median. Or take logistic regression.")],
        "The 50-minute student was never in doubt. He's clearly a student. And yet he ruins the result for all the others."),
    {"id": "u-fill", "type": "fill-step", "title": "Your turn: build an LDA by hand", "data": {"steps": [
        {"content": r"Group 0: $1, 3$. Group 1: $6, 8, 10$. One feature. First, the portraits."},
        {"blank": True, "prompt": r"The centre of group 1 is $\;?$", "format": "numeric", "answer": "8"},
        {"blank": True, "prompt": r"The sum of all squared distances, each to its own centre, is $\;?$", "format": "numeric", "answer": "10"},
        {"content": r"There are 5 examples and 2 groups."},
        {"blank": True, "prompt": r"So the sum is divided by $\;?$", "format": "numeric", "answer": "3"},
        {"content": r"That gives $\sigma^2 \approx 3.33$."},
        {"blank": True, "prompt": r"With *equal* shares, the border would be at $\;?$", "format": "numeric", "answer": "5"}],
        "explanation": r"The centres are 2 and 8. The squares: $1 + 1 + 4 + 0 + 4 = 10$, divided by $5 - 2 = 3$. The middle is $\frac{2 + 8}{2} = 5$. With the real shares (2 of 5 and 3 of 5), the border would move a little towards the smaller group: $5 + \frac{3.33}{6}\ln\frac{2}{3} \approx 4.77$."}},
    compare("u-table", "Everything at a glance", ["", "Naive Bayes", "LDA", "QDA", "Logistic regression"], [
        ["Shape of a class", "own, never tilted", "the same for all", "own", "no portrait"],
        ["Border", "curved", "straight", "curved", "straight"],
        ["Training", "averages", "averages", "averages", "search in steps"],
        ["Best with", "very little data", "little data, bells", "enough data per class", "enough data, any shape"],
        ["Afraid of", "features that say the same", "outliers", "many features", "little data"]]),
    {"id": "u-pitfall-normal", "type": "pitfall", "meta": {"misconception": "My features aren't normally distributed, so I'm not allowed to use LDA.",
        "correction": "You may use it for everything. The question is only how good it is. LDA needs the *border* to be about right, and not the portraits themselves. Moderate deviations often do little harm. Fisher's camera doesn't even assume bells: it only uses means and spreads. What really hurts are outliers and strongly skewed features. So look at histograms, transform if necessary, and then compare with logistic regression by cross-validation."}},
    {"id": "u-pitfall-binary", "type": "pitfall", "meta": {"misconception": "I use LDA to reduce my 200 features to 2, then I split the data and test a classifier on them.",
        "correction": "That's a leak (B1.2)! LDA has seen the *labels* of all the examples, including those of the test set. With 200 features and few examples, it finds a direction that separates even pure noise perfectly. So split first, calculate the direction only from the training data, and apply it to the test data. In scikit-learn, a pipeline does this for you (B6.3). It's far more dangerous than with PCA, which doesn't know the labels."}},
    {"id": "u-deeper", "type": "go-deeper", "title": "Where the formulas come from", "data": {"level": "advanced"}, "content": r"""**The score.** The bell in $d$ dimensions is $\frac{1}{(2\pi)^{d/2}|S|^{1/2}} e^{-\frac12 (\mathbf{x}-\boldsymbol\mu_k)^\top S^{-1}(\mathbf{x}-\boldsymbol\mu_k)}$. Multiply by $\pi_k$, take the logarithm, and multiply out:

$$-\tfrac12\mathbf{x}^\top S^{-1}\mathbf{x} + \mathbf{x}^\top S^{-1}\boldsymbol\mu_k - \tfrac12\boldsymbol\mu_k^\top S^{-1}\boldsymbol\mu_k + \ln\pi_k - \tfrac12\ln|S| + \text{const}.$$

With a common $S$, the first and the fifth term are the same for every class, and can be left out. What remains is linear in $\mathbf{x}$: $\delta_k(\mathbf{x}) = \mathbf{x}^\top S^{-1}\boldsymbol\mu_k - \frac12\boldsymbol\mu_k^\top S^{-1}\boldsymbol\mu_k + \ln\pi_k$. With $S_k$ instead of $S$, all of them depend on the class: that's QDA.

**Why averages are the best choice.** Means, shares and covariances are the maximum-likelihood estimates (B1.4) of the *joint* probability $p(\mathbf{x}, k)$. Logistic regression maximizes only the *conditional* probability $P(k \mid \mathbf{x})$. That's the exact difference between "generative" and "discriminative": the same family of borders, but another likelihood.

**Fisher's direction.** Set the derivative of $J(\mathbf{v})$ to 0. You get $S\mathbf{v} \propto \boldsymbol\mu_1 - \boldsymbol\mu_0$, so $\mathbf{v} \propto S^{-1}(\boldsymbol\mu_1 - \boldsymbol\mu_0)$. With several classes, it becomes an eigenvalue problem (A3.2): the eigenvectors of $S^{-1}S_B$, where $S_B$ is the covariance of the class centres.

**Whitening.** You can first transform the data so that $S$ becomes the identity (A3.4). Then all the clouds are round, the Mahalanobis distance is the normal distance, and LDA is simply "the nearest centre".

**How much more data?** Efron (1975) showed: if the bells are really right, logistic regression needs more examples to get equally good, and the more clearly the classes are separated, the larger the factor. Ng and Jordan (2002) compared naive Bayes with logistic regression in the same spirit: the generative model reaches its (worse) limit faster, and the discriminative one overtakes it later. That's exactly the pattern in our tables."""},
    {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning", "content": r"""**The most famous flowers in the world.** Fisher demonstrated his method in 1936 with 150 iris flowers of three species and four measurements each. This small table is still in nearly every machine learning library.

**Will this company go bankrupt?** In 1968, Edward Altman used discriminant analysis on five numbers from balance sheets. His *Z-score* is one weighted sum with a limit, just like our $2 \cdot \text{stay} - \text{spending} - 6$. It's still quoted today.

**Medicine with few patients.** 80 patients and 30 lab values are normal in a study. There, a shrunk LDA is often a hard opponent for much more complicated methods, and it can be explained on one page.

**Recognising faces and voices.** *Fisherfaces* reduce photos to a few numbers that separate *people*, and not the lighting. In speaker recognition, LDA was a standard step for compressing voices for many years.

**The big sisters.** Today, "generative AI" means models that learn what texts or images look like, and then produce new ones. It's the same basic idea: learn the portrait $p(\mathbf{x})$, and not only a border. The portraits have just become unimaginably richer than a bell.

**A trap in job interviews.** The abbreviation LDA has a second meaning: *Latent Dirichlet Allocation*, a method for finding topics in texts. It has nothing to do with this chapter. Ask which one is meant!"""},
    {"id": "u-summary", "type": "summary", "data": {"points": [
        "Discriminative models learn the border. Generative models learn a portrait of each class, and Bayes' theorem turns the portraits into a decision.",
        "LDA: bells with their own centres and one common shape. The border is straight, and training is only averaging.",
        "The common shape is measured around each class's OWN centre, and divided by n − K.",
        "S⁻¹ takes into account which features go together. That's how a feature without any difference in the means can be useful.",
        "LDA has the same form as logistic regression, but another way of finding the weights.",
        "QDA gives every class its own shape: curved borders, but many more numbers to learn. Shrinking is the middle way.",
        "LDA is also a camera: it finds up to K − 1 directions that separate the classes best.",
        "Portraits are a bet: strong with little data, but sensitive to outliers."],
        "formulas": [r"P(k \mid x) \propto \pi_k\, p(x \mid k)", r"x^* = \tfrac{\mu_0 + \mu_1}{2} + \tfrac{\sigma^2}{\mu_1 - \mu_0}\ln\tfrac{\pi_0}{\pi_1}", r"\mathbf{w} = S^{-1}(\boldsymbol\mu_1 - \boldsymbol\mu_0)", r"\delta_k = -\tfrac12\ln|S_k| - \tfrac12 D_k^2 + \ln\pi_k"]}},
]

REINFORCE = {
    "blocks": [
        {"id": "r-trace", "type": "code-trace", "title": "Six customers, two portraits", "data": {"code": TRACE_CODE, "trace": TRACE, "predict": [{"atStep": 3, "variable": "spread", "answer": "16"}, {"atStep": 4, "variable": "variance", "answer": "4"}]}},
        {"id": "r-code-lda", "type": "runnable-code", "title": "LDA in ten lines", "data": {"code": CODE_LDA, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_LDA}},
        {"id": "r-code-qda", "type": "runnable-code", "title": "The same centre: who sees the difference?", "data": {"code": CODE_QDA, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_QDA}},
        {"id": "r-code-far", "type": "runnable-code", "title": "Sleeping students push the border", "data": {"code": CODE_FAR, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_FAR}},
        {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw", "data": {"mode": "math", "lines": [
            r"Group 0 has the values $1, 3$, and group 1 has $9, 11$. The centres are $2$ and $10$.", r"The common mean of all four values is $6$.",
            r"So the common variance is $\frac{(1-6)^2 + (3-6)^2 + (9-6)^2 + (11-6)^2}{4 - 2} = 34$.", r"With equal shares, the border is in the middle, at $6$."],
            "errorLine": 2, "explanation": r"Everybody has to be compared with the centre of their *own* group: $\frac{1 + 1 + 1 + 1}{4 - 2} = 2$. With 34, the two groups would look like one wide cloud, and all the probabilities would be close to 50:50. (The border is right by luck, since the variance doesn't matter with equal shares.)"}},
        {"id": "r-matching", "type": "matching", "title": "Which method fits?", "data": {
            "left": ["60 patients, 5 bell-shaped lab values, similar spreads", "Two groups with the same mean, but different widths, 5,000 examples", "100,000 clicks, only yes/no features", "30 examples and 20 features", "Show 13 measurements of 3 kinds of wine in one 2D picture"],
            "right": ["LDA", "QDA", "Logistic regression", "Naive Bayes, or a strongly shrunk LDA", "LDA as a camera"], "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
            "explanation": "Ask two questions: do the portraits fit, and is there enough data per class to draw them? With 3 classes, the camera gives at most 2 directions, exactly enough for a picture."}},
        {"id": "r-cards", "type": "flip-cards", "title": "Quick recall", "data": {"shuffle": True, "cards": [
            {"front": "What does a generative classifier learn?", "back": "How frequent each class is, and what its examples look like."}, {"front": "The two assumptions of LDA?", "back": "Each class is a bell, and all of them have the same shape."},
            {"front": "Why is the border of LDA straight?", "back": "With a common shape, the quadratic terms are equal for all the classes and cancel."}, {"front": "The pooled covariance: distances to which centre?", "back": "To the centre of the own class. Then divide by n − K."},
            {"front": "What does QDA do differently?", "back": "Every class has its own covariance matrix, so the border is curved."}, {"front": "Class 0 gets more frequent. Where does the border move?", "back": "Towards class 1: the frequent class gets more room."},
            {"front": "What's the difference between LDA and PCA?", "back": "LDA uses the labels and looks for separation. PCA looks for the largest spread."}, {"front": "How many directions does LDA find with K classes?", "back": "At most K − 1."}]}},
        {"id": "r-explain", "type": "explain-back", "title": "Explain it back", "data": {"prompt": "In 3–5 sentences, explain to a friend the difference between the helper (who learned a line) and the niece (who learned portraits). What can she do that he can't, and when is he better off?", "minChars": 100,
            "modelAnswer": "The helper only knows on which side of a line a customer lies. The niece knows what typical customers of each group look like, and asks which group would rather behave like this. So she can take into account that a group has become rarer, and she notices when somebody fits neither group. But if her pictures are wrong, for example because of a few extreme customers, her decisions become wrong, too. The helper doesn't care what the groups look like, as long as his line separates them.",
            "rubric": ["One learns only the border, the other learns what each class looks like", "New shares or strangers are easy with portraits", "Wrong portraits (outliers) lead to wrong decisions", "The line makes no assumption about the shape"]}},
    ],
    "practices": [
        {"id": "r-p1", "iconName": "calculator", "instruction": r"Do a complete LDA by hand. Class 0: $(1, 1), (3, 1), (2, 0), (2, 2)$. Class 1: $(5, 3), (7, 3), (6, 2), (6, 4)$. Calculate the centres, the pooled covariance, $\mathbf{w}$, $b$ (equal shares), and the class of $(4, 1)$. Compare the direction of $\mathbf{w}$ with the way between the centres. Why is it like that here?",
         "solution": r"""**Centres:** $(2, 1)$ and $(6, 3)$.

**Differences:** in both classes, $(-1, 0), (1, 0), (0, -1), (0, 1)$. The sums per class: $2$, $2$, and products $0$.

**Pooled:** $S = \frac{1}{8 - 2}\begin{pmatrix} 4 & 0 \\ 0 & 4 \end{pmatrix} = \begin{pmatrix} \frac23 & 0 \\ 0 & \frac23 \end{pmatrix}$, so $S^{-1} = \begin{pmatrix} 1.5 & 0 \\ 0 & 1.5 \end{pmatrix}$.

**Weights:** $\mathbf{w} = 1.5 \cdot (4, 2) = (6, 3)$. The middle is $(4, 2)$, so $b = -(24 + 6) = -30$.

**The new point:** $6 \cdot 4 + 3 \cdot 1 - 30 = -3$: class 0, with $1 - \sigma(-3) \approx 95\%$.

**The direction:** $\mathbf{w}$ points exactly from one centre to the other. The clouds are round (equal variances, no covariance), so there's nothing to correct. LDA is then simply "the nearest centre"."""},
        {"id": "r-p2", "iconName": "help", "instruction": "Your LDA for detecting a disease was trained in a hospital where 40% of the tested people were ill. Now it's to be used for a general check-up, where only 1% are ill. What exactly has to be changed? What happens to the border if you forget it? And could a logistic regression be repaired in the same way?",
         "solution": r"""**The change:** only the shares, $\pi_{\text{ill}} = 0.01$ and $\pi_{\text{healthy}} = 0.99$. Centres and covariances stay, *if* ill people look the same here as in the hospital. (Be careful: in the hospital, they may be more severely ill!)

**In numbers:** the logarithm of the odds changes from $\ln\frac{0.4}{0.6} \approx -0.41$ to $\ln\frac{0.01}{0.99} \approx -4.60$. So every score falls by about $4.19$.

**If you forget it:** far too many false alarms. Somebody with a score of $0$, so 50:50 in the hospital, really has a probability of only $\sigma(-4.19) \approx 1.5\%$.

**Logistic regression:** yes, by the same amount, if you know both shares: you only change the bias. It's Bayes' theorem in both cases. The difference is that LDA keeps the share as a separate number, while in logistic regression, it's hidden in the bias."""},
        {"id": "r-p3", "iconName": "calculator", "instruction": r"Class A has the mean 0 and the spread 1, class B the mean 3 and the spread 2. Equal shares. Which class does QDA choose at $x = 1$, at $x = 3$, and at $x = -4$? Are you surprised by the last one?",
         "solution": r"""The scores are $-\ln\sigma - \frac{(x - \mu)^2}{2\sigma^2}$.

**At 1:** A: $0 - 0.5 = -0.5$. B: $-0.69 - \frac{4}{8} = -1.19$. **A.**

**At 3:** A: $-4.5$. B: $-0.69 - 0 = -0.69$. **B.**

**At −4:** A: $-8$. B: $-0.69 - \frac{49}{8} = -6.82$. **B!**

$-4$ is far to the left of A, on the side *away* from B, and closer to A's centre. But A is narrow: 4 spreads away is practically impossible there. For B, it's only $3.5$ spreads. So QDA has a second border on the left. Whether this makes sense is another question: at $-4$, both portraits are very unlikely, and "neither" would be the more honest answer."""},
        {"id": "r-p4", "iconName": "help", "instruction": "A colleague has 90 blood samples from 3 groups, with 60 measurements each. He tried QDA, and Python complains about collinear variables. He switches to LDA, and gets 100% on his training data and 45% in cross-validation. What's going on in each case? What do you suggest?",
         "solution": r"""**QDA:** each group has 30 samples, but 60 features. A matrix from 30 points has at most the rank 29, so it can't be inverted. In many directions, the group seems to have no spread at all.

**LDA:** together, there are $90 - 3 = 87$ degrees of freedom for a matrix with $\frac{60 \cdot 61}{2} = 1830$ numbers. It can be inverted, but it's mostly noise. With so many directions, it finds one that separates the 90 training samples perfectly, by coincidence. In cross-validation, this is worth little more than guessing (33%).

**Suggestions,** from simple to expensive:

1. Shrunk LDA (`solver='lsqr', shrinkage='auto'`).
2. Naive Bayes: only 60 spreads per group.
3. Fewer features: with knowledge of the subject, or with PCA, *inside* the cross-validation.
4. Logistic regression with a strong penalty (B2.4).
5. More samples.

And in his report, he should write the 45%, not the 100%."""},
        {"id": "r-p5", "iconName": "help", "instruction": "**An open problem. There's no recipe this time.** Meena opens a second stall at the railway station. She has the notes of 2,000 customers from the old stall, with labels, but only 30 labelled customers from the new one. She thinks: *\"Office workers and students are the same people everywhere. But the mixture is different, and at the station, there may be a third kind of customer that we don't know yet.\"* Plan what you'd do. How can you test whether her assumption is true? How do you find the third kind? How will you show at the end that your solution is better than simply using the old model?",
         "solution": r"""There isn't only one right answer. A good plan contains these thoughts:

**1. Use the portraits, change the shares.** Learn centres and covariance from the 2,000 old customers. Estimate only the shares from the 30 new ones. That's just one number, and 30 customers are enough for a rough value.

**2. Test the assumption.** Compare the 30 new customers with the old portraits, separately for each group: are their means where they should be? With about 15 per group, the mean should be within roughly $\frac{2\sigma}{\sqrt{15}}$ (A5.8). If not, the people are *not* the same, and the centres have to be adjusted as well, for example as a mixture of old and new.

**3. Look for the third kind.** Calculate the Mahalanobis distance to both centres for *all* the customers at the station (you don't need labels for that!). If much more than 1% are beyond the 1% limit, there's somebody new. Look at these customers: if they lie close together, it's a group. If they're scattered, they're more likely mistakes in the notes.

**4. Compare fairly.** The 30 customers have already been used for the shares, so use cross-validation or, better, label another 50 to 100. Compare three versions: the old model unchanged, the old portraits with new shares, and a new model from the 30 only. With 50 test customers, a difference of 5 points can be luck (A5.10), so also give an uncertainty.

**5. Be honest about the limits.** Without labels for the third kind, you can only say "neither", but not what it is.

If your plan contains points 1 and 4, it's good. With 2 and 3, it's excellent."""},
    ],
}

MATH = [
    (r"Two classes with the centres $3$ and $11$, the same spread, and equal shares. Where's the border?", "7", 0.001, "The middle."),
    (r"The same centres $3$ and $11$, $\sigma^2 = 4$, but class 0 has the share $0.8$. Where's the border? (2 decimals)", "7.69", 0.011, r"$7 + \frac{4}{8}\ln\frac{0.8}{0.2}$"),
    (r"Group 0: $1, 3$. Group 1: $4, 6, 8$. What's the pooled variance? (2 decimals)", "3.33", 0.011, r"Each value minus the centre of its own group. Divide by $5 - 2$."),
    (r"$S = \begin{pmatrix} 4 & 0 \\ 0 & 1 \end{pmatrix}$, and the way between the centres is $(4, 2)$. What's the second entry of $\mathbf{w}$?", "2", 0.001, r"$S^{-1}$ divides the entries by $4$ and by $1$."),
    (r"$\mathbf{w} = (1, 2)$, and the middle between the centres is $(3, 1)$. Equal shares. What's $b$?", "-5", 0.001, r"$-(1 \cdot 3 + 2 \cdot 1)$"),
    (r"3 classes and 4 features. How many different numbers does the covariance matrix of LDA have?", "10", 0.001, r"$\frac{4 \cdot 5}{2}$, only once."),
    (r"The same data with QDA: how many numbers do all the covariance matrices have together?", "30", 0.001, "One matrix per class."),
    (r"The score of class 1 is by $2$ larger than that of class 0. How probable is class 1? (2 decimals)", "0.88", 0.006, r"$\sigma(2)$"),
    (r"$S^{-1} = \frac13\begin{pmatrix} 2 & -1 \\ -1 & 2 \end{pmatrix}$. What's the squared Mahalanobis distance for the difference $(3, 0)$?", "6", 0.001, r"$\frac13 \cdot 2 \cdot 3^2$"),
]
assert near(border(3, 11, 4, 0.8), 7.69) and near(sig(2), 0.88) and maha([3, 0]) - 6 < 1e-9

CODING = [
    {"id": "pc-1", "type": "code-completion", "instruction": r"Write `border(m0, m1, var, share0)`: the border of LDA with one feature. `share0` is the share of class 0, and class 1 has the rest. Return it rounded to 3 decimals.",
     "initialCode": "import math\n\ndef border(m0, m1, var, share0):\n    # TODO\n    pass\n\nprint(border(4, 10, 4, 0.5), border(4, 10, 4, 0.8))",
     "solution": "import math\n\ndef border(m0, m1, var, share0):\n    push = var / (m1 - m0) * math.log(share0 / (1 - share0))\n    return round((m0 + m1) / 2 + push, 3)\n\nprint(border(4, 10, 4, 0.5), border(4, 10, 4, 0.8))", "expected": "7.0 7.924",
     "tests": "assert border(4, 10, 4, 0.5) is not None, 'nothing is returned yet'\nassert border(4, 10, 4, 0.5) == 7\nassert border(4, 10, 4, 0.8) == 7.924, 'the frequent class gets more room'\nassert border(4, 10, 16, 0.8) == 10.697, 'wide bells: a larger push'\nassert border(10, 4, 4, 0.2) == 7.924, 'it must also work if class 0 lies on the right'", "hints": ["The middle plus the push.", "`math.log` is the natural logarithm. The other share is `1 - share0`."]},
    {"id": "pc-2", "type": "code-completion", "instruction": r"Write `pooled_variance(groups)`: `groups` is a list of lists with numbers, one list per class. Compare every value with the mean of its own group, and divide by the number of values minus the number of groups. Round to 3 decimals.",
     "initialCode": "def pooled_variance(groups):\n    # TODO\n    pass\n\nprint(pooled_variance([[2, 4, 6], [8, 10, 12]]))",
     "solution": "def pooled_variance(groups):\n    total = 0\n    for g in groups:\n        mean = sum(g) / len(g)\n        total += sum((v - mean) ** 2 for v in g)\n    n = sum(len(g) for g in groups)\n    return round(total / (n - len(groups)), 3)\n\nprint(pooled_variance([[2, 4, 6], [8, 10, 12]]))", "expected": "4.0",
     "tests": "assert pooled_variance([[2, 4, 6], [8, 10, 12]]) is not None, 'nothing is returned yet'\nassert pooled_variance([[2, 4, 6], [8, 10, 12]]) == 4\nassert pooled_variance([[1, 3], [4, 6, 8]]) == 3.333, 'groups of different sizes'\nassert pooled_variance([[0, 2], [100, 102], [50, 52]]) == 2, 'how far apart the groups are must not matter; and with 3 groups, divide by n - 3'", "hints": ["Calculate a new mean for each group.", "Add up all the squares first, and divide only once at the end."]},
    {"id": "pc-3", "type": "code-completion", "instruction": r'''Write `classify(x, portraits, limit)`: QDA with one feature, and with the answer "neither". `portraits` is a dictionary: name → `(mean, spread, share)`. If `x` is more than `limit` spreads away from *every* mean, return `'neither'`. Otherwise, return the name with the largest score $-\ln\sigma - \frac{(x-\mu)^2}{2\sigma^2} + \ln\pi$.''',
     "initialCode": "import math\n\ngroups = {'regular': (0, 1, 0.5), 'passer-by': (0, 3, 0.5)}\n\ndef classify(x, portraits, limit):\n    # TODO\n    pass\n\nprint(classify(1, groups, 3), classify(-2, groups, 3), classify(20, groups, 3))",
     "solution": "import math\n\ngroups = {'regular': (0, 1, 0.5), 'passer-by': (0, 3, 0.5)}\n\ndef classify(x, portraits, limit):\n    if all(abs(x - m) / s > limit for m, s, _ in portraits.values()):\n        return 'neither'\n    def score(name):\n        m, s, share = portraits[name]\n        return -math.log(s) - (x - m) ** 2 / (2 * s * s) + math.log(share)\n    return max(portraits, key=score)\n\nprint(classify(1, groups, 3), classify(-2, groups, 3), classify(20, groups, 3))", "expected": "regular passer-by neither",
     "tests": "_g = {'regular': (0, 1, 0.5), 'passer-by': (0, 3, 0.5)}\nassert classify(1, _g, 3) is not None, 'nothing is returned yet'\nassert classify(1, _g, 3) == 'regular' and classify(-2, _g, 3) == 'passer-by' and classify(1.5, _g, 3) == 'regular' and classify(1.6, _g, 3) == 'passer-by'\nassert classify(20, _g, 3) == 'neither' and classify(8, _g, 3) == 'passer-by', '8 is far away for the regulars, but not for the passers-by'\nassert classify(1.6, {'a': (0, 1, 0.9), 'b': (0, 3, 0.1)}, 3) == 'a', 'the shares count, too'", "hints": ["First check \"neither\" with `all(...)`: the distance divided by the spread.", "Then `max(portraits, key=score)` finds the name with the largest score."]},
]

CONCEPT = [
    {"id": "pcon-1", "question": "Both classes have exactly the same mean in feature 2. LDA nevertheless gives it a weight that isn't 0. How is that possible?", "options": ["It's a rounding error", "The feature has a larger variance in one class", "Feature 2 is correlated with feature 1 inside the classes, so it helps to interpret feature 1", "LDA always uses every feature"], "correctAnswer": 2, "explanation": "That was the case with the spending: whoever stays long because of a big order is an office worker. The information lies in the combination."},
    {"id": "pcon-2", "question": "Why does LDA suffer from a few extreme but correctly labelled examples, while logistic regression hardly does?", "options": ["LDA is built only from means and spreads, and extreme values move both", "Logistic regression removes outliers", "LDA has more parameters", "Logistic regression uses the median"], "correctAnswer": 0, "explanation": "For logistic regression, an example far on the right side is already settled, so it has practically no influence."},
    {"id": "pcon-3", "question": "You have 12 features, 2 classes, and 15 examples per class. QDA is worse than LDA in cross-validation. What's the best explanation?", "options": ["QDA can only draw straight borders", "QDA ignores the shares", "The classes must have the same mean", "Each class has to estimate 78 numbers for its matrix from only 15 examples"], "correctAnswer": 3, "explanation": r"$\frac{12 \cdot 13}{2} = 78$. LDA estimates the same 78 numbers from all the examples together, and only once."},
]

QUIZ = [
    {"id": "q1", "type": "multi-select", "dimension": "Theory", "question": "Which statements are true? Select all.", "options": ["Naive Bayes and LDA are both generative models", "LDA needs a learning rate", "LDA assumes that all the classes have the same covariance matrix", "The border of QDA is always a straight line", "With more frequent class 0, the border moves towards class 1"], "correctAnswer": [0, 2, 4], "explanation": "LDA is trained by averaging, without any steps. And QDA's border is curved, because the quadratic terms no longer cancel."},
    {"id": "q2", "type": "numerical", "dimension": "Numerical", "question": r"LDA with one feature: centres $5$ and $9$, equal shares, $\sigma^2 = 3$. Where's the border?", "correctAnswer": "7", "tolerance": 0.001, "explanation": "With equal shares, it's always the middle. The variance doesn't matter then."},
    {"id": "q3", "type": "true-false", "dimension": "Theory", "question": "QDA contains LDA as a special case. So on new data, it's always at least as good.", "options": ["True", "False"], "correctAnswer": 1, "explanation": "False: it has many more numbers to estimate. With little data per class, it's clearly worse, even if its assumption is right."},
    {"id": "q4", "type": "numerical", "dimension": "Numerical", "question": "QDA with 5 features and 2 classes: how many different numbers do the covariance matrices have together?", "correctAnswer": "30", "tolerance": 0.001, "explanation": r"$\frac{5 \cdot 6}{2} = 15$ per class, times 2."},
    {"id": "q5", "type": "mcq", "dimension": "Intuition", "question": "LDA and logistic regression both give straight borders. What's the essential difference?", "options": ["Only LDA gives probabilities", "Only logistic regression can use several features", "LDA needs no labels", "LDA gets the line from portraits of the classes, and logistic regression searches for it directly"], "correctAnswer": 3, "explanation": "The form is the same, a sigmoid of a weighted sum. But LDA maximizes the probability of features *and* labels, and logistic regression only that of the labels."},
    {"id": "q6", "type": "numerical", "dimension": "Numerical", "question": r"$S = \begin{pmatrix} 2 & 0 \\ 0 & 4 \end{pmatrix}$, and the way from centre 0 to centre 1 is $(6, 4)$. What's the first entry of $\mathbf{w}$?", "correctAnswer": "3", "tolerance": 0.001, "explanation": r"$\mathbf{w} = S^{-1}(6, 4) = (\frac62, \frac44) = (3, 1)$."},
    {"id": "q7", "type": "debugging", "dimension": "Coding", "question": "This code is supposed to calculate the pooled covariance. The probabilities of the finished LDA are all close to 50:50, although the classes are far apart. What's wrong?", "code": "D = X - X.mean(axis=0)\nS = D.T @ D / (len(X) - len(classes))",
     "options": ["`D @ D.T` would be right", "Each example must be compared with the mean of its own class, not with the mean of all", "It must be divided by `len(X)`", "The features must be sorted first"], "correctAnswer": 1, "explanation": "The distance between the classes is counted as spread here. The clouds look huge, and everything seems uncertain."},
    {"id": "q8", "type": "interpretation", "dimension": "Practical", "question": "Your LDA says 99.9% \"cat\" for a photo of a car. (It only knows cats and dogs.) The squared Mahalanobis distance to the cats is 400, and to the dogs 430. What do you conclude?", "options": ["The model was trained badly", "It really could be a cat", "The photo fits neither class; the 99.9% only says that \"cat\" is less impossible than \"dog\"", "The distance to the dogs is wrong"], "correctAnswer": 2, "explanation": "The probabilities only compare the known classes with each other. The distances reveal that the example doesn't belong to any of them."},
    {"id": "q9", "type": "ordering", "dimension": "Practical", "question": "Order the steps for training and using an LDA.", "items": ["Calculate w and b with the inverse of S", "Calculate the mean and the share of each class", "Turn the score of a new example into a probability", "Compare every example with the mean of its class, and form the pooled covariance S"], "correctAnswer": [1, 3, 0, 2], "explanation": "First the centres, since the spread is measured around them. Then the direction, and only then new examples."},
    {"id": "q10", "type": "interview", "dimension": "Intuition", "question": "An interviewer asks: *\"What's the difference between a generative and a discriminative classifier, and when would you use LDA instead of logistic regression?\"* Write your answer, then tick the points you covered.",
     "correctAnswer": ["Generative: models the class shares and what each class looks like, then uses Bayes' theorem. Discriminative: models the class probability or the border directly",
                       "LDA assumes Gaussian classes with one shared covariance; then its log-odds are linear, the same form as in logistic regression",
                       "LDA is attractive with few, roughly bell-shaped examples or when class shares change; logistic regression is safer with outliers, skewed or yes/no features, and enough data"], "explanation": "A strong answer names the assumption *and* says what happens when it's violated."},
]

chapter = {
    "id": "cl-generative-lda", "slug": SLUG, "title": "Generative vs. Discriminative Models & LDA",
    "glossary": [
        {"term": "generative model", "definition": "A model that learns what the examples of each class look like and how frequent each class is. It could also produce new examples."},
        {"term": "discriminative model", "definition": "A model that learns the class probability or the border directly, without describing the classes."},
        {"term": "class prior", "definition": "How frequent a class is, before you have looked at the features.", "latex": r"\pi_k"},
        {"term": "Linear Discriminant Analysis", "definition": "A classifier that describes each class by a bell with its own centre and one common shape. Its border is straight."},
        {"term": "Quadratic Discriminant Analysis", "definition": "Like LDA, but each class has its own covariance matrix. Its border is curved."},
        {"term": "pooled covariance", "definition": "The common spread of all the classes, measured around each class's own mean and divided by n − K.", "latex": "S"},
        {"term": "Mahalanobis distance", "definition": "A distance that is measured in the shape of the cloud: a step along the cloud counts less than one across it.", "latex": r"\sqrt{(\mathbf{x}-\boldsymbol\mu)^\top S^{-1}(\mathbf{x}-\boldsymbol\mu)}"},
        {"term": "Bayes decision boundary", "definition": "The border at which two classes are equally probable. With the true probabilities, no other border makes fewer mistakes."},
    ],
    "stages": {
        "understand": {"blocks": UNDERSTAND}, "reinforce": REINFORCE,
        "practice": {"tabs": {
            "math": {"questions": [{"id": f"pm-{i}", "type": "math-numerical", "question": q, "answer": a, "tolerance": t, "hint": h} for i, (q, a, t, h) in enumerate(MATH, 1)]},
            "coding": {"questions": CODING}, "concept": {"questions": CONCEPT}}},
        "quiz": {"questions": QUIZ},
        "apply": {
            "instruction": """**Build the niece's memory.** Three kinds of customers, two features, and only NumPy.

1. `portraits` and `lda_scores`: learn what each group looks like, and compare.
2. `probabilities` and `qda_scores`: honest percentages, and a shape for every group. With `shrink`, you can choose anything between QDA and "one shape for all".
3. `best_direction` and `strangers`: the best photo of two groups, and the courage to say "I don't know this one".

Then read the table. The tourists are very different from each other, so QDA should win, but does it already do so with 15 customers? What does the shrinking do? Finally, look at the guest who stayed for 30: compare the probabilities with the answer of `strangers`. Then change the shares in `customers`, and find out how much worse a model with the old shares gets.""",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Portraits and LDA", "description": "Centres, shares, spreads, and one score per class.", "tests": M1_TESTS},
                {"id": "m2", "title": "Probabilities and QDA", "description": "Each class gets its own shape, more or less shrunk.", "tests": M2_TESTS},
                {"id": "m3", "title": "The camera and the strangers", "description": "The direction that separates best, and customers who fit nowhere.", "tests": M3_TESTS}],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS])},
    },
}
for _q in CODING:
    assert run(_q["solution"]) == _q["expected"], (_q["id"], run(_q["solution"]))

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
