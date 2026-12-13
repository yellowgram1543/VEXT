"""
Generates A2.3 "Lengths, Distances and Angles" (MML ch. 3.3-3.4, written in our own words).

Run from the repo root:
    python3 scripts/content/analytic-geometry/a2_3_lengths_angles.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "analytic-geometry", "chapters", "03-lengths-distances-angles.json")

PURPLE, DARK, ORANGE, BLUE = "#7B287D", "#330C2F", "#E07A5F", "#3D8BFD"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def cos(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))


def deg(x, y):
    return math.degrees(math.acos(max(-1.0, min(1.0, cos(x, y)))))


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
PRIYA, RAVI, ANU = np.array([2, 1]), np.array([10, 5]), np.array([1, 3])
d_pa, d_pr = np.linalg.norm(PRIYA - ANU), np.linalg.norm(PRIYA - RAVI)
assert np.isclose(d_pa, math.sqrt(5)) and np.isclose(d_pr, math.sqrt(80)) and d_pa < d_pr
assert np.isclose(cos(PRIYA, RAVI), 1.0) and np.isclose(cos(PRIYA, ANU), 1 / math.sqrt(2))
assert round(d_pa, 2) == 2.24 and round(d_pr, 2) == 8.94

A2 = np.array([[2, 1], [1, 2]])
assert np.array([1, 1]) @ A2 @ np.array([1, 1]) == 6 and np.array([1, -1]) @ A2 @ np.array([1, -1]) == 2
assert np.linalg.norm([3, 4]) == 5 and np.linalg.norm(np.array([4, 6]) - [1, 2]) == 5
assert np.linalg.norm(np.array([3, -1, 2]) - [1, 1, 1]) == 3                    # quick check
assert np.isclose(deg([1, 0], [1, 1]), 45)                                      # fill-step
assert np.isclose(deg([1, 2], [2, -1]), 90)

# Cauchy-Schwarz and triangle inequality on random vectors
rng = np.random.default_rng(0)
for _ in range(200):
    x, y = rng.normal(size=4), rng.normal(size=4)
    assert abs(x @ y) <= np.linalg.norm(x) * np.linalg.norm(y) + 1e-12
    assert np.linalg.norm(x + y) <= np.linalg.norm(x) + np.linalg.norm(y) + 1e-12

# Parallelogram law fails for l1
e1, e2 = np.array([1, 0]), np.array([0, 1])
l1 = lambda v: np.abs(v).sum()  # noqa: E731
assert l1(e1 + e2) ** 2 + l1(e1 - e2) ** 2 == 8 and 2 * l1(e1) ** 2 + 2 * l1(e2) ** 2 == 4

# Practice / quiz
assert np.linalg.norm([2, -3, 6]) == 7                                          # pm-1
assert np.linalg.norm(np.array([2, 4, 5, 8]) - [1, 2, 3, 4]) == 5               # pm-2
assert np.isclose(deg([1, 1], [0, 2]), 45)                                      # pm-3
assert np.isclose(cos([3, 4], [4, 3]), 0.96)                                    # pm-4
assert np.linalg.norm([1, -2, 2]) == 3 and np.linalg.norm(np.array([7, 9]) - [1, 1]) == 10   # q2, q3
assert np.isclose(cos([1, 2], [-2, -4]), -1)                                    # q4
assert np.isclose(deg([1, 0], [-1, 1]), 135)                                    # q6
assert np.isclose(cos([2, 0], [0, 7]), 0)

# Code trace: cosine similarity of (3, 4) and (4, 3)
TRACE_CODE = """x = (3, 4)
y = (4, 3)
dot = x[0]*y[0] + x[1]*y[1]
nx = (x[0]**2 + x[1]**2) ** 0.5
ny = (y[0]**2 + y[1]**2) ** 0.5
cos_sim = dot / (nx * ny)"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": {k: (list(v) if isinstance(v, tuple) else v) for k, v in ns.items()}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[2]["vars"]["dot"] == 24 and TRACE[3]["vars"]["nx"] == 5.0 and TRACE[5]["vars"]["cos_sim"] == 0.96
TRACE[2]["note"] = "The inner product: 12 + 12 = 24."
TRACE[3]["note"] = "Its length: √(9 + 16) = 5. A 3-4-5 triangle."
TRACE[5]["note"] = "24 / 25 = 0.96: almost the same direction."

CODE_BASICS = """import numpy as np

x = np.array([1.0, 0.0])
y = np.array([1.0, 1.0])

length_y = np.sqrt(y @ y)                 # same as np.linalg.norm(y)
distance = np.linalg.norm(x - y)
cos_angle = (x @ y) / (np.linalg.norm(x) * np.linalg.norm(y))
angle = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))

print('length of y:', round(length_y, 4))
print('distance x to y:', distance)
print('cos of angle:', round(cos_angle, 4))
print('angle in degrees:', round(angle, 1))"""

CODE_CUSTOMERS = """import numpy as np

# kg bought last month: (tea, snacks)
customers = {'Ravi': np.array([10, 5]), 'Anu': np.array([1, 3])}
priya = np.array([2, 1])

def cosine(a, b):
    return (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))

for name, c in customers.items():
    print(f'{name:5} distance={np.linalg.norm(priya - c):.2f}  cosine={cosine(priya, c):.3f}')

print('closest by distance:', min(customers, key=lambda n: np.linalg.norm(priya - customers[n])))
print('closest by cosine:  ', max(customers, key=lambda n: cosine(priya, customers[n])))"""

OUT_BASICS, OUT_CUST = run(CODE_BASICS), run(CODE_CUSTOMERS)
assert "angle in degrees: 45.0" in OUT_BASICS
assert "closest by distance: Anu" in OUT_CUST and "closest by cosine:   Ravi" in OUT_CUST

# ---------------------------------------------------------------------------
# Apply: rank Meena's menu by cosine similarity
# ---------------------------------------------------------------------------
MENU = ["ginger chai with milk",
        "cold coffee with ice cream",
        "masala chai masala chai masala chai with ginger and cardamom",
        "lemon tea with honey and ginger"]


def ref_vocab(docs):
    return sorted({w for d in docs for w in d.lower().split()})


def ref_bow(text, vocab):
    words = text.lower().split()
    return np.array([words.count(v) for v in vocab], dtype=float)


VOCAB = ref_vocab(MENU)
VECS = [ref_bow(d, VOCAB) for d in MENU]
Q = ref_bow("masala chai", VOCAB)
scores = [cos(Q, v) for v in VECS]
order = sorted(range(len(MENU)), key=lambda i: (-scores[i], i))
assert order == [2, 0, 1, 3], order
dists = [np.linalg.norm(Q - v) for v in VECS]
assert int(np.argmin(dists)) == 0, dists                     # distance prefers the short chai
Q2 = ref_bow("ginger tea", VOCAB)
s2 = [cos(Q2, v) for v in VECS]
assert sorted(range(4), key=lambda i: (-s2[i], i)) == [3, 0, 2, 1], s2

APPLY_STARTER = '''import numpy as np

MENU = [
    "ginger chai with milk",
    "cold coffee with ice cream",
    "masala chai masala chai masala chai with ginger and cardamom",
    "lemon tea with honey and ginger",
]

def build_vocab(docs):
    # Given: every distinct lowercase word, sorted
    return sorted({w for d in docs for w in d.lower().split()})

def norm(x, A=None):
    # TODO: sqrt(<x, x>), with <x, y> = x^T A y (A = None means the dot product)
    pass

def distance(x, y, A=None):
    # TODO: the length of x - y
    pass

def cosine_similarity(x, y):
    # TODO: <x, y> / (|x| |y|); raise ValueError if either vector is zero
    pass

def bag_of_words(text, vocab):
    # TODO: counts of each vocab word in text (lowercase, split on spaces), as a float array
    pass

def rank(query, docs):
    # TODO: indices of docs, most similar (cosine) first; ties keep the original order
    pass

def nearest_by_distance(query, docs):
    # TODO: index of the doc with the smallest Euclidean distance to the query
    pass

print(rank("masala chai", MENU))
'''

M1_TESTS = """import numpy as np
assert np.isclose(norm(np.array([3.0, 4.0])), 5)
assert np.isclose(norm(np.array([1.0, 1.0]), np.array([[2.0, 1], [1, 2]])), np.sqrt(6)), 'length from the inner product x^T A x'
assert np.isclose(distance(np.array([1.0, 2.0]), np.array([4.0, 6.0])), 5)
assert np.isclose(distance(np.array([1.0, 2.0]), np.array([1.0, 3.0]), np.diag([1.0, 4.0])), 2)
assert np.isclose(cosine_similarity(np.array([3.0, 4]), np.array([4.0, 3])), 0.96)
assert np.isclose(cosine_similarity(np.array([1.0, 2]), np.array([-2.0, -4])), -1)
assert np.isclose(cosine_similarity(np.array([2.0, 0]), np.array([0.0, 7])), 0)
assert np.isclose(cosine_similarity(np.array([2.0, 1]), np.array([10.0, 5])), 1), 'length does not matter, only direction'
try:
    cosine_similarity(np.zeros(2), np.array([1.0, 0]))
    raise AssertionError('the zero vector has no direction: raise ValueError')
except ValueError:
    pass"""

M2_TESTS = """import numpy as np
vocab = build_vocab(MENU)
v = bag_of_words("Masala chai masala", vocab)
assert v.shape == (len(vocab),)
assert v[vocab.index('masala')] == 2 and v[vocab.index('chai')] == 1, 'count words, case-insensitive'
assert v.sum() == 3
assert bag_of_words("pizza", vocab).sum() == 0, 'words outside the vocabulary are ignored'"""

M3_TESTS = """import numpy as np
assert list(rank("masala chai", MENU)) == [2, 0, 1, 3], 'the long masala chai description matches best by direction'
assert nearest_by_distance("masala chai", MENU) == 0, 'by raw distance the short chai wins: length gets in the way'
assert list(rank("ginger tea", MENU)) == [3, 0, 2, 1]
assert list(rank("cold coffee", MENU))[0] == 1"""

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "ag-lengths-angles",
    "slug": "03-lengths-distances-angles",
    "title": "Lengths, Distances and Angles",
    "glossary": [
        {"term": "induced norm", "definition": "The length that comes from an inner product: $\\lVert\\mathbf{x}\\rVert = \\sqrt{\\langle\\mathbf{x}, \\mathbf{x}\\rangle}$. The dot product induces the Euclidean ($\\ell_2$) norm.", "latex": "\\lVert\\mathbf{x}\\rVert"},
        {"term": "Cauchy–Schwarz inequality", "definition": "$|\\langle\\mathbf{x}, \\mathbf{y}\\rangle| \\leq \\lVert\\mathbf{x}\\rVert\\,\\lVert\\mathbf{y}\\rVert$ for any inner product and its induced norm, with equality exactly when one vector is a multiple of the other."},
        {"term": "distance", "definition": "$d(\\mathbf{x}, \\mathbf{y}) = \\lVert\\mathbf{x} - \\mathbf{y}\\rVert$: how far apart two points are. With the dot product, the Euclidean distance.", "latex": "d(\\mathbf{x}, \\mathbf{y})"},
        {"term": "metric", "definition": "A distance function that is positive (zero only for equal points), symmetric, and obeys the triangle inequality $d(\\mathbf{x}, \\mathbf{z}) \\leq d(\\mathbf{x}, \\mathbf{y}) + d(\\mathbf{y}, \\mathbf{z})$."},
        {"term": "angle", "definition": "The $\\omega \\in [0, \\pi]$ with $\\cos\\omega = \\dfrac{\\langle\\mathbf{x}, \\mathbf{y}\\rangle}{\\lVert\\mathbf{x}\\rVert\\,\\lVert\\mathbf{y}\\rVert}$, for nonzero $\\mathbf{x}, \\mathbf{y}$.", "latex": "\\omega"},
        {"term": "cosine similarity", "definition": "$\\cos\\omega$ itself, a number from $-1$ (opposite) through $0$ (perpendicular) to $1$ (same direction). It ignores the vectors' lengths."},
        {"term": "orthogonal", "definition": "Two vectors with $\\langle\\mathbf{x}, \\mathbf{y}\\rangle = 0$: at a right angle. Covered fully in the next chapter."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Which Customer Is Most Like Priya?",
                 "content": "Meena wants to recommend teas, so she looks for customers with **similar tastes**. Last month (kg of tea, kg of snacks):\n\n- **Priya** bought $(2, 1)$,\n- **Ravi** bought $(10, 5)$: he runs an office canteen, five times Priya's order with the same mix,\n- **Anu** bought $(1, 3)$: mostly snacks.\n\nMeasured by plain distance, Anu is closest to Priya ($2.24$ vs $8.94$). But Ravi's taste is **identical**, just bigger. The right question is not \"how far apart are the points?\" but \"do the arrows **point the same way**?\". This chapter builds both measurements from the inner product, and shows when to use which."},
                {"id": "u-intro", "type": "text",
                 "content": "In A2.1 you met norms, and in A2.2 inner products. They're connected: **every inner product gives a length**, and from length you get distance. Then a single famous inequality lets you define the **angle** between two vectors, in any dimension, for any inner product."},
                {"id": "u-def-norm", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Length from an inner product)",
                          "body": "An inner product defines the **[[induced norm]]**\n\n$$\\lVert\\mathbf{x}\\rVert = \\sqrt{\\langle\\mathbf{x}, \\mathbf{x}\\rangle}.$$\n\nWith the dot product this is the familiar Euclidean length: $\\lVert(3, 4)\\rVert = \\sqrt{9 + 16} = 5$. With $A = \\begin{bmatrix} 2 & 1 \\\\ 1 & 2 \\end{bmatrix}$ from the last chapter, $\\lVert(1, 1)\\rVert_A = \\sqrt{6}$ but $\\lVert(1, -1)\\rVert_A = \\sqrt{2}$: the same ellipse you saw there, now as a ruler."}},
                {"id": "u-cs", "type": "callout",
                 "data": {"variant": "theorem", "label": "Theorem (Cauchy–Schwarz inequality)",
                          "body": "For any inner product and its induced norm,\n\n$$|\\langle\\mathbf{x}, \\mathbf{y}\\rangle| \\leq \\lVert\\mathbf{x}\\rVert\\,\\lVert\\mathbf{y}\\rVert,$$\n\nwith equality exactly when one vector is a multiple of the other. An inner product can never be bigger than the product of the lengths.",
                          "proof": "If $\\mathbf{y} = \\mathbf{0}$ both sides are 0. Otherwise, for every real $t$, positive definiteness gives $0 \\leq \\langle\\mathbf{x} - t\\mathbf{y}, \\mathbf{x} - t\\mathbf{y}\\rangle = \\lVert\\mathbf{x}\\rVert^2 - 2t\\langle\\mathbf{x}, \\mathbf{y}\\rangle + t^2\\lVert\\mathbf{y}\\rVert^2$. Choose $t = \\langle\\mathbf{x}, \\mathbf{y}\\rangle / \\lVert\\mathbf{y}\\rVert^2$: this becomes $0 \\leq \\lVert\\mathbf{x}\\rVert^2 - \\langle\\mathbf{x}, \\mathbf{y}\\rangle^2 / \\lVert\\mathbf{y}\\rVert^2$, i.e. $\\langle\\mathbf{x}, \\mathbf{y}\\rangle^2 \\leq \\lVert\\mathbf{x}\\rVert^2\\lVert\\mathbf{y}\\rVert^2$. Equality needs $\\mathbf{x} - t\\mathbf{y} = \\mathbf{0}$."}},
                {"id": "u-triangle", "type": "text",
                 "content": "Cauchy–Schwarz immediately gives the **triangle inequality** $\\lVert\\mathbf{x} + \\mathbf{y}\\rVert \\leq \\lVert\\mathbf{x}\\rVert + \\lVert\\mathbf{y}\\rVert$: expand $\\lVert\\mathbf{x} + \\mathbf{y}\\rVert^2 = \\lVert\\mathbf{x}\\rVert^2 + 2\\langle\\mathbf{x}, \\mathbf{y}\\rangle + \\lVert\\mathbf{y}\\rVert^2 \\leq \\lVert\\mathbf{x}\\rVert^2 + 2\\lVert\\mathbf{x}\\rVert\\lVert\\mathbf{y}\\rVert + \\lVert\\mathbf{y}\\rVert^2 = (\\lVert\\mathbf{x}\\rVert + \\lVert\\mathbf{y}\\rVert)^2$. So the induced norm really is a norm, with all the properties from A2.1."},
                {"id": "u-def-dist", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Distance)",
                          "body": "The **[[distance]]** between $\\mathbf{x}$ and $\\mathbf{y}$ is the length of the difference:\n\n$$d(\\mathbf{x}, \\mathbf{y}) = \\lVert\\mathbf{x} - \\mathbf{y}\\rVert = \\sqrt{\\langle\\mathbf{x} - \\mathbf{y}, \\mathbf{x} - \\mathbf{y}\\rangle}.$$\n\nWith the dot product it's the **Euclidean distance**. Any such $d$ is a **[[metric]]**: $d(\\mathbf{x}, \\mathbf{y}) \\geq 0$ with equality only if $\\mathbf{x} = \\mathbf{y}$; $d(\\mathbf{x}, \\mathbf{y}) = d(\\mathbf{y}, \\mathbf{x})$; and $d(\\mathbf{x}, \\mathbf{z}) \\leq d(\\mathbf{x}, \\mathbf{y}) + d(\\mathbf{y}, \\mathbf{z})$ (a detour is never shorter)."}},
                {"id": "u-qc-dist", "type": "quick-check",
                 "data": {"question": "What is the Euclidean distance between $(1, 1, 1)$ and $(3, -1, 2)$?",
                          "format": "numeric", "answer": "3",
                          "explanation": "The difference is $(2, -2, 1)$, and $\\sqrt{4 + 4 + 1} = 3$."}},
                {"id": "u-def-angle", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Angle between vectors)",
                          "body": "For nonzero $\\mathbf{x}, \\mathbf{y}$, Cauchy–Schwarz says $-1 \\leq \\dfrac{\\langle\\mathbf{x}, \\mathbf{y}\\rangle}{\\lVert\\mathbf{x}\\rVert\\,\\lVert\\mathbf{y}\\rVert} \\leq 1$. So there is exactly one **[[angle]]** $\\omega \\in [0, \\pi]$ with\n\n$$\\cos\\omega = \\frac{\\langle\\mathbf{x}, \\mathbf{y}\\rangle}{\\lVert\\mathbf{x}\\rVert\\,\\lVert\\mathbf{y}\\rVert}.$$\n\nIn 2D and 3D this matches the angle you'd measure with a protractor. In 784 dimensions there's no protractor, but the formula still works. That's why Cauchy–Schwarz matters: it's what makes the definition legal."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: find an angle",
                 "data": {"steps": [
                     {"content": "Find the angle between $\\mathbf{x} = (1, 0)$ and $\\mathbf{y} = (1, 1)$ (dot product)."},
                     {"content": "$\\langle\\mathbf{x}, \\mathbf{y}\\rangle = 1$, $\\lVert\\mathbf{x}\\rVert = 1$, $\\lVert\\mathbf{y}\\rVert = \\sqrt{2}$, so $\\cos\\omega = 1/\\sqrt{2} \\approx 0.707$."},
                     {"blank": True, "prompt": "So $\\omega$ in degrees is…", "format": "numeric", "answer": "45"},
                     {"content": "$\\cos 45° = 1/\\sqrt{2}$. Picture it: $(1, 1)$ points exactly halfway between the axes."}],
                     "explanation": "$\\arccos(1/\\sqrt{2}) = 45°$."}},
                {"id": "u-signs", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Reading the cosine",
                          "body": "- $\\cos\\omega = 1$: same direction ($\\mathbf{y}$ is a positive multiple of $\\mathbf{x}$).\n- $\\cos\\omega = 0$: a right angle. Such vectors are **[[orthogonal]]**, written $\\mathbf{x} \\perp \\mathbf{y}$; e.g. $(1, 2) \\cdot (2, -1) = 0$. The next chapter is all about them.\n- $\\cos\\omega = -1$: exactly opposite.\n\nAs with orthogonality in A2.2, angles depend on the inner product you chose."}},
                {"id": "u-def-cos", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Cosine similarity)",
                          "body": "The **[[cosine similarity]]** of nonzero vectors is $\\cos\\omega = \\dfrac{\\mathbf{x}^\\top\\mathbf{y}}{\\lVert\\mathbf{x}\\rVert\\,\\lVert\\mathbf{y}\\rVert}$. Scaling either vector by a positive number doesn't change it, so it compares **direction only**: what something is made of, not how much of it there is."}},
                {"id": "u-viz", "type": "visualizer", "title": "Priya, Ravi and Anu: distance (dashed) vs direction (arrows)",
                 "data": {"lens": "geometry", "visualizerData": {
                     "range": {"x": [-0.5, 11], "y": [-0.5, 6]},
                     "vectors": [{"x": 2, "y": 1, "label": "Priya (2, 1)", "color": PURPLE, "width": 3},
                                 {"x": 10, "y": 5, "label": "Ravi (10, 5)", "color": DARK, "width": 2},
                                 {"x": 1, "y": 3, "label": "Anu (1, 3)", "color": ORANGE, "width": 3}],
                     "segments": [{"from": [2, 1], "to": [1, 3], "color": ORANGE, "dashed": True, "label": "2.24"},
                                  {"from": [2, 1], "to": [10, 5], "color": DARK, "dashed": True, "label": "8.94"}]}}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "Ravi doubles his order to $(20, 10)$. What happens to his cosine similarity with Priya, and to his distance from her?",
                 "data": {"options": ["Both stay the same", "Cosine stays 1; distance grows", "Cosine drops; distance grows", "Both change"],
                          "answer": "Cosine stays 1; distance grows.",
                          "explanation": "Scaling doesn't change direction, so the angle stays 0 and the cosine 1. The point moves further away, so the distance grows (to $\\sqrt{18^2 + 9^2} \\approx 20.1$)."}},
                {"id": "u-compare", "type": "comparison",
                 "data": {"headers": ["Measure", "Formula", "Sensitive to size?", "Good for"],
                          "items": [
                              ["Euclidean distance", "$\\lVert\\mathbf{x} - \\mathbf{y}\\rVert$", "Yes", "positions, measurements in the same units (k-nearest neighbours, clustering)"],
                              ["Cosine similarity", "$\\dfrac{\\mathbf{x}^\\top\\mathbf{y}}{\\lVert\\mathbf{x}\\rVert\\lVert\\mathbf{y}\\rVert}$", "No", "profiles, text, embeddings: \"same kind of thing?\""],
                              ["Dot product", "$\\mathbf{x}^\\top\\mathbf{y}$", "Yes (grows with both lengths)", "scores where size should count (attention, recommendations)"]]}},
                {"id": "u-pitfall", "type": "pitfall",
                 "meta": {"misconception": "A cosine similarity of 0 means the two vectors are opposites.",
                          "correction": "0 means **perpendicular**: no shared direction at all. Opposite is $-1$. With word counts (never negative) the cosine can't go below 0, so 0 is the least similar two documents can be."}},
                {"id": "u-counter", "type": "counterexample", "title": "Not every norm comes from an inner product",
                 "content": "Any induced norm obeys the **parallelogram law** $\\lVert\\mathbf{x} + \\mathbf{y}\\rVert^2 + \\lVert\\mathbf{x} - \\mathbf{y}\\rVert^2 = 2\\lVert\\mathbf{x}\\rVert^2 + 2\\lVert\\mathbf{y}\\rVert^2$ (expand both sides). Try the $\\ell_1$ norm with $\\mathbf{e}_1, \\mathbf{e}_2$: the left side is $2^2 + 2^2 = 8$, the right is $2 + 2 = 4$.",
                 "meta": {"misconception": "Every norm from A2.1 has an inner product behind it, so every norm gives angles.",
                          "correction": "Only norms that satisfy the parallelogram law do. $\\ell_1$ and $\\ell_\\infty$ don't, so there's no \"$\\ell_1$ angle\". The Euclidean $\\ell_2$ norm is special: it comes from the dot product."}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**Semantic search** turns every sentence into an embedding vector and returns the documents with the highest cosine similarity to the query; a long article and a short note on the same topic point the same way. Many systems **normalize** embeddings to length 1 first, so cosine similarity is just a dot product and can be computed at huge scale. **k-nearest neighbours** and **k-means** use Euclidean distance instead, where actual position matters, which is why they need features on similar scales. And Cauchy–Schwarz shows up quietly everywhere, e.g. guaranteeing that correlations lie between $-1$ and $1$."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "Every inner product gives a length $\\lVert\\mathbf{x}\\rVert = \\sqrt{\\langle\\mathbf{x}, \\mathbf{x}\\rangle}$ and a distance $d(\\mathbf{x}, \\mathbf{y}) = \\lVert\\mathbf{x} - \\mathbf{y}\\rVert$.",
                     "Cauchy–Schwarz: $|\\langle\\mathbf{x}, \\mathbf{y}\\rangle| \\leq \\lVert\\mathbf{x}\\rVert\\lVert\\mathbf{y}\\rVert$, with equality for parallel vectors. It implies the triangle inequality.",
                     "The angle is defined by $\\cos\\omega = \\langle\\mathbf{x}, \\mathbf{y}\\rangle / (\\lVert\\mathbf{x}\\rVert\\lVert\\mathbf{y}\\rVert)$, in any dimension.",
                     "Cosine 1 = same direction, 0 = orthogonal, −1 = opposite.",
                     "Cosine similarity ignores size; distance doesn't. Pick the one that matches what \"similar\" should mean.",
                     "Norms that don't satisfy the parallelogram law (like $\\ell_1$) don't come from any inner product."],
                     "formulas": ["\\lVert\\mathbf{x}\\rVert = \\sqrt{\\langle\\mathbf{x}, \\mathbf{x}\\rangle}",
                                  "|\\langle\\mathbf{x}, \\mathbf{y}\\rangle| \\leq \\lVert\\mathbf{x}\\rVert\\,\\lVert\\mathbf{y}\\rVert",
                                  "\\cos\\omega = \\frac{\\langle\\mathbf{x}, \\mathbf{y}\\rangle}{\\lVert\\mathbf{x}\\rVert\\,\\lVert\\mathbf{y}\\rVert}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-we-angle", "type": "worked-example", "title": "Angles under a different inner product",
                 "data": [
                     {"label": "Setup", "content": "$\\mathbf{x} = (1, 0)$, $\\mathbf{y} = (0, 1)$. Under the dot product they're at 90°."},
                     {"label": "Switch inner product", "content": "With $A = \\begin{bmatrix} 2 & 1 \\\\ 1 & 2 \\end{bmatrix}$: $\\langle\\mathbf{x}, \\mathbf{y}\\rangle_A = 1$, $\\lVert\\mathbf{x}\\rVert_A = \\sqrt{2}$, $\\lVert\\mathbf{y}\\rVert_A = \\sqrt{2}$."},
                     {"label": "Angle", "content": "$\\cos\\omega = 1/2$, so $\\omega = 60°$."},
                     {"label": "Moral", "content": "The arrows didn't move, the ruler did. Angles, like lengths, belong to the inner product."}],
                 "meta": {"insight": "When people say \"the angle between two vectors\" without qualification, they mean the dot product."}},
                {"id": "r-code-basics", "type": "runnable-code", "title": "Length, distance and angle in NumPy",
                 "data": {"code": CODE_BASICS, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_BASICS}},
                {"id": "r-trace", "type": "code-trace", "title": "Cosine similarity, step by step",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 2, "variable": "dot", "answer": "24"}]}},
                {"id": "r-code-customers", "type": "runnable-code", "title": "Distance and cosine disagree",
                 "data": {"code": CODE_CUSTOMERS, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_CUST}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["Goal: the angle between $\\mathbf{x} = (3, 4)$ and $\\mathbf{y} = (4, 3)$.",
                                    "$\\mathbf{x}^\\top\\mathbf{y} = 12 + 12 = 24$.",
                                    "So $\\cos\\omega = 24$, and $\\omega = \\arccos(24)$.",
                                    "Since $\\arccos$ isn't defined at 24, the angle doesn't exist."],
                          "errorLine": 2,
                          "explanation": "The inner product must be divided by both lengths: $\\cos\\omega = 24 / (5 \\cdot 5) = 0.96$, so $\\omega \\approx 16.3°$. Cauchy–Schwarz guarantees the ratio is in $[-1, 1]$; the raw dot product isn't."}},
                {"id": "r-matching", "type": "matching", "title": "Match the cosine to the picture",
                 "data": {"left": ["$\\cos\\omega = 1$", "$\\cos\\omega = 0$", "$\\cos\\omega = -1$", "$\\cos\\omega = 1/\\sqrt{2}$", "$\\cos\\omega = 1/2$"],
                          "right": ["Same direction (0°)", "Orthogonal (90°)", "Opposite (180°)", "45°", "60°"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Values to keep in your head: $\\cos 0° = 1$, $\\cos 45° \\approx 0.707$, $\\cos 60° = 0.5$, $\\cos 90° = 0$, $\\cos 180° = -1$."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Induced norm", "back": "$\\lVert\\mathbf{x}\\rVert = \\sqrt{\\langle\\mathbf{x}, \\mathbf{x}\\rangle}$."},
                     {"front": "Distance", "back": "$d(\\mathbf{x}, \\mathbf{y}) = \\lVert\\mathbf{x} - \\mathbf{y}\\rVert$."},
                     {"front": "Cauchy–Schwarz", "back": "$|\\langle\\mathbf{x}, \\mathbf{y}\\rangle| \\leq \\lVert\\mathbf{x}\\rVert\\lVert\\mathbf{y}\\rVert$; equality iff parallel."},
                     {"front": "Angle formula", "back": "$\\cos\\omega = \\langle\\mathbf{x}, \\mathbf{y}\\rangle / (\\lVert\\mathbf{x}\\rVert\\lVert\\mathbf{y}\\rVert)$."},
                     {"front": "Cosine similarity of $\\mathbf{x}$ and $5\\mathbf{x}$", "back": "1: same direction."},
                     {"front": "Cosine 0 means…", "back": "Orthogonal, not opposite."},
                     {"front": "Parallelogram law", "back": "$\\lVert\\mathbf{x}+\\mathbf{y}\\rVert^2 + \\lVert\\mathbf{x}-\\mathbf{y}\\rVert^2 = 2\\lVert\\mathbf{x}\\rVert^2 + 2\\lVert\\mathbf{y}\\rVert^2$; true exactly for norms from inner products."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain why we can talk about the \"angle\" between two vectors in 1000 dimensions.",
                          "minChars": 80,
                          "modelAnswer": "We define the angle through $\\cos\\omega = \\langle\\mathbf{x}, \\mathbf{y}\\rangle / (\\lVert\\mathbf{x}\\rVert\\lVert\\mathbf{y}\\rVert)$, which only needs an inner product, not a picture. The Cauchy–Schwarz inequality guarantees this ratio is between $-1$ and $1$, so there is always exactly one angle in $[0, \\pi]$ with that cosine. In 2D and 3D it agrees with the geometric angle.",
                          "rubric": ["Gives the cosine formula from the inner product and norms", "Cites Cauchy–Schwarz to keep the ratio in [−1, 1]", "Notes it matches ordinary angles in 2D/3D"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Check Cauchy–Schwarz for $\\mathbf{x} = (1, 2, 2)$ and $\\mathbf{y} = (2, 1, 2)$.",
                 "solution": "$\\mathbf{x}^\\top\\mathbf{y} = 2 + 2 + 4 = 8$ and $\\lVert\\mathbf{x}\\rVert\\lVert\\mathbf{y}\\rVert = 3 \\cdot 3 = 9$. Indeed $8 \\leq 9$, and the cosine is $8/9 \\approx 0.89$ (about 27°)."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "When does Cauchy–Schwarz hold with equality, and what is the angle then?",
                 "solution": "Exactly when one vector is a multiple of the other. The angle is 0° (positive multiple) or 180° (negative multiple), so $\\cos\\omega = \\pm 1$."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "Two documents use the same words in the same proportions, but one is 10 times longer. Which is more natural for comparing their topics: distance or cosine similarity?",
                 "solution": "Cosine similarity: their word-count vectors are multiples of each other, so the cosine is 1 (same topic), while the distance is large only because of length."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "Compute the Euclidean length $\\lVert(2, -3, 6)\\rVert$.",
                     "answer": "7", "hint": "$\\sqrt{4 + 9 + 36}$."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "Compute the Euclidean distance between $(1, 2, 3, 4)$ and $(2, 4, 5, 8)$.",
                     "answer": "5", "hint": "The difference is $(1, 2, 2, 4)$."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "What is the angle (in degrees) between $(1, 1)$ and $(0, 2)$?",
                     "answer": "45", "hint": "$\\cos\\omega = 2 / (\\sqrt{2} \\cdot 2)$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "Compute the cosine similarity of $(3, 4)$ and $(4, 3)$.",
                     "answer": "0.96", "hint": "Both have length 5."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "With $\\langle\\mathbf{x}, \\mathbf{y}\\rangle = \\mathbf{x}^\\top\\begin{bmatrix} 2 & 1 \\\\ 1 & 2 \\end{bmatrix}\\mathbf{y}$, what is $\\lVert(1, 1)\\rVert^2$?",
                     "answer": "6", "hint": "$\\lVert\\mathbf{x}\\rVert^2 = \\mathbf{x}^\\top A\\mathbf{x}$; add up all four entries of $A$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `cosine_similarity(x, y)`. Raise `ValueError` if either vector is all zeros (it has no direction).",
                     "initialCode": "import numpy as np\n\ndef cosine_similarity(x, y):\n    # TODO: x . y / (|x| |y|), ValueError for a zero vector\n    pass\n\nprint(round(cosine_similarity(np.array([3, 4]), np.array([4, 3])), 2))",
                     "solution": "import numpy as np\n\ndef cosine_similarity(x, y):\n    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)\n    nx, ny = np.linalg.norm(x), np.linalg.norm(y)\n    if nx == 0 or ny == 0:\n        raise ValueError('cosine similarity is undefined for the zero vector')\n    return float(x @ y / (nx * ny))\n\nprint(round(cosine_similarity(np.array([3, 4]), np.array([4, 3])), 2))",
                     "expected": "0.96",
                     "tests": "import numpy as np\nassert np.isclose(cosine_similarity([3, 4], [4, 3]), 0.96)\nassert np.isclose(cosine_similarity([2, 1], [10, 5]), 1), 'scaling does not change the direction'\nassert np.isclose(cosine_similarity([1, 2], [-2, -4]), -1)\nassert np.isclose(cosine_similarity([1, 2], [2, -1]), 0), 'orthogonal'\ntry:\n    cosine_similarity([0, 0], [1, 2])\n    raise AssertionError('should raise ValueError for a zero vector')\nexcept ValueError:\n    pass",
                     "hints": ["`np.linalg.norm(x)` is the length.", "Check for a zero length before dividing."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `angle_degrees(x, y, A=None)`: the angle between `x` and `y` in degrees, under the inner product $\\mathbf{x}^\\top A\\mathbf{y}$ (the dot product when `A` is `None`). Floating-point rounding can push the cosine slightly past ±1, so clip it with `np.clip` before `np.arccos`.",
                     "initialCode": "import numpy as np\n\ndef angle_degrees(x, y, A=None):\n    # TODO: cos = <x, y> / (|x| |y|), clipped to [-1, 1], then arccos in degrees\n    pass\n\nprint(round(angle_degrees([1, 0], [1, 1]), 1))",
                     "solution": "import numpy as np\n\ndef angle_degrees(x, y, A=None):\n    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)\n    A = np.eye(len(x)) if A is None else np.asarray(A, dtype=float)\n    ip = lambda a, b: a @ A @ b\n    c = ip(x, y) / np.sqrt(ip(x, x) * ip(y, y))\n    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))\n\nprint(round(angle_degrees([1, 0], [1, 1]), 1))",
                     "expected": "45.0",
                     "tests": "import numpy as np\nassert np.isclose(angle_degrees([1, 0], [1, 1]), 45)\nassert np.isclose(angle_degrees([1, 2], [2, -1]), 90)\nassert np.isclose(angle_degrees([1, 0], [-1, 1]), 135)\nassert np.isclose(angle_degrees([1, 0], [0, 1], [[2, 1], [1, 2]]), 60), 'angles depend on the inner product'\nx = np.array([0.1, 0.2, 0.3])\nassert np.isclose(angle_degrees(x, 3 * x), 0, atol=1e-6), 'clip: rounding must not produce nan'",
                     "hints": ["Use `np.eye(len(x))` when `A` is `None`.", "`np.degrees(np.arccos(np.clip(c, -1, 1)))`."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "What does the Cauchy–Schwarz inequality guarantee?",
                     "options": ["$\\langle\\mathbf{x}, \\mathbf{y}\\rangle \\geq 0$", "$\\langle\\mathbf{x}, \\mathbf{y}\\rangle / (\\lVert\\mathbf{x}\\rVert\\lVert\\mathbf{y}\\rVert)$ lies in $[-1, 1]$, so angles are well defined", "$\\lVert\\mathbf{x} + \\mathbf{y}\\rVert = \\lVert\\mathbf{x}\\rVert + \\lVert\\mathbf{y}\\rVert$", "All norms come from inner products"], "correctAnswer": 1,
                     "explanation": "That's exactly what lets us define $\\cos\\omega$."},
                    {"id": "pcon-2", "question": "Which change leaves the cosine similarity of $\\mathbf{x}$ and $\\mathbf{y}$ unchanged?",
                     "options": ["Adding 1 to every entry of $\\mathbf{x}$", "Multiplying $\\mathbf{x}$ by 7", "Multiplying $\\mathbf{x}$ by $-1$", "Swapping two entries of $\\mathbf{x}$ only"], "correctAnswer": 1,
                     "explanation": "Positive scaling keeps the direction. Multiplying by $-1$ flips the sign of the cosine; the others change the direction."},
                    {"id": "pcon-3", "question": "Why can't we define angles with the $\\ell_1$ norm?",
                     "options": ["It's not a norm", "It doesn't come from any inner product (it fails the parallelogram law)", "It's always larger than $\\ell_2$", "It can be negative"], "correctAnswer": 1,
                     "explanation": "Angles need an inner product; $\\ell_1$ has none behind it."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "For a norm induced by an inner product, which always hold? (Select all.)",
             "options": ["$\\lVert\\mathbf{x} + \\mathbf{y}\\rVert \\leq \\lVert\\mathbf{x}\\rVert + \\lVert\\mathbf{y}\\rVert$", "$|\\langle\\mathbf{x}, \\mathbf{y}\\rangle| \\leq \\lVert\\mathbf{x}\\rVert\\,\\lVert\\mathbf{y}\\rVert$", "$\\lVert\\mathbf{x} + \\mathbf{y}\\rVert = \\lVert\\mathbf{x}\\rVert + \\lVert\\mathbf{y}\\rVert$", "$\\lVert\\lambda\\mathbf{x}\\rVert = |\\lambda|\\,\\lVert\\mathbf{x}\\rVert$", "$\\langle\\mathbf{x}, \\mathbf{y}\\rangle \\geq 0$"],
             "correctAnswer": [0, 1, 3],
             "explanation": "Triangle inequality, Cauchy–Schwarz and scaling always hold. Equality in the triangle inequality needs same-direction vectors, and inner products can be negative."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "Compute $\\lVert(1, -2, 2)\\rVert$ (Euclidean).",
             "correctAnswer": "3",
             "explanation": "$\\sqrt{1 + 4 + 4} = 3$."},
            {"id": "q3", "type": "numerical", "dimension": "Numerical",
             "question": "What is the Euclidean distance between $(1, 1)$ and $(7, 9)$?",
             "correctAnswer": "10",
             "explanation": "The difference is $(6, 8)$ and $\\sqrt{36 + 64} = 10$."},
            {"id": "q4", "type": "mcq", "dimension": "Numerical",
             "question": "What is the cosine similarity of $(1, 2)$ and $(-2, -4)$?",
             "options": ["$1$", "$0$", "$-1$", "$-10$"], "correctAnswer": 2,
             "explanation": "$(-2, -4) = -2 \\cdot (1, 2)$: exactly opposite, so $-1$."},
            {"id": "q5", "type": "true-false", "dimension": "Theory",
             "question": "A cosine similarity of 0 means the two vectors point in opposite directions.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: 0 means orthogonal (90°). Opposite is $-1$."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "What is the angle in degrees between $(1, 0)$ and $(-1, 1)$?",
             "correctAnswer": "135",
             "explanation": "$\\cos\\omega = -1 / \\sqrt{2}$, so $\\omega = 135°$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This code prints `nan` for the angle between $(3, 4)$ and $(4, 3)$. What's wrong?",
             "code": "import numpy as np\nx, y = np.array([3, 4]), np.array([4, 3])\nprint(np.degrees(np.arccos(x @ y)))   # nan",
             "options": ["Divide by both lengths first: `np.arccos((x @ y) / (np.linalg.norm(x) * np.linalg.norm(y)))`", "Use `np.arcsin` instead", "Convert to degrees before `arccos`", "Use `x * y` instead of `x @ y`"], "correctAnswer": 0,
             "explanation": "`x @ y` is 24, outside $[-1, 1]$, so `arccos` returns `nan`. The cosine is the inner product **divided by the lengths**: 0.96, about 16.3°."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "A search engine compares word-count vectors of a 50-word query and 5000-word articles using Euclidean distance. Short articles keep winning, even off-topic ones. Why, and what's the fix?",
             "options": ["Distance punishes long articles for their size; use cosine similarity to compare direction (topic) only", "The articles need more words", "Use the dot product, which ignores length", "Distance is always wrong for text"], "correctAnswer": 0,
             "explanation": "Big count vectors are far from a small query even on the same topic. Cosine similarity removes the length. (The raw dot product does the opposite: it favours long documents.)"},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Put the steps for computing the angle between $\\mathbf{x}$ and $\\mathbf{y}$ in order.",
             "items": ["Take $\\arccos$ (after clipping to $[-1, 1]$)", "Compute $\\langle\\mathbf{x}, \\mathbf{y}\\rangle$", "Divide by $\\lVert\\mathbf{x}\\rVert\\,\\lVert\\mathbf{y}\\rVert$", "Compute $\\lVert\\mathbf{x}\\rVert$ and $\\lVert\\mathbf{y}\\rVert$"],
             "correctAnswer": [1, 3, 2, 0],
             "explanation": "Inner product, lengths, divide, arccos."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"When would you use cosine similarity instead of Euclidean distance?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Cosine compares direction only and ignores vector length (scale-invariant)",
                               "Gives an example where length is a nuisance: text/word counts, embeddings, user profiles of different activity levels",
                               "Notes when distance is better: when magnitude/position matters (e.g. kNN on measurements), or that normalized vectors make the two equivalent"],
             "explanation": "What cosine ignores, when that helps, and when it doesn't."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Build a mini search engine for Meena's menu.** Each menu item becomes a word-count vector, and a customer's search is ranked by cosine similarity. Along the way you'll see raw distance get it wrong.\n\n1. `norm(x, A=None)`, `distance(x, y, A=None)` and `cosine_similarity(x, y)`, all from the inner product (raise `ValueError` for a zero vector).\n2. `bag_of_words(text, vocab)`: how often each vocabulary word appears (lowercase, split on spaces).\n3. `rank(query, docs)`: menu indices from most to least similar by cosine (ties keep the original order), and `nearest_by_distance(query, docs)` to compare.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Length, distance, angle", "description": "All three measurements from an inner product.", "tests": M1_TESTS},
                {"id": "m2", "title": "Text to vectors", "description": "Turn a sentence into word counts over the menu's vocabulary.", "tests": M2_TESTS},
                {"id": "m3", "title": "Search", "description": "Rank the menu by cosine similarity, and see distance pick the wrong item.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(chapter, f, indent=2, ensure_ascii=False)
    f.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
