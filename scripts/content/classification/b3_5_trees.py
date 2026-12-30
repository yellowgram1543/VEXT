"""
Generates B3.5 "Decision Trees" (topics as in ISLP Ch. 8 and Géron Ch. 6, written in our own words).

Run from the repo root:
    python3 scripts/content/classification/b3_5_trees.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "classification", "chapters", "05-decision-trees.json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


_ns = {}
_sol = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "05-decision-trees.apply.py"), encoding="utf-8").read()
exec(_sol, _ns)

# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
DATA = [(18, 25, "chai"), (20, 50, "chai"), (22, 35, "chai"), (24, 45, "chai"), (28, 30, "lassi"), (30, 55, "lassi"),
        (31, 22, "lassi"), (33, 38, "lassi"), (35, 48, "lassi"), (34, 70, "chai")]
X10 = np.array([r[:2] for r in DATA], dtype=float)
Y10 = np.array([r[2] for r in DATA])
G = lambda *c: 1 - sum((v / sum(c)) ** 2 for v in c)
H = lambda *c: -sum(v / sum(c) * math.log2(v / sum(c)) for v in c if v)
close = lambda a, b, tol=5e-4: abs(a - b) < tol
assert G(5, 5) == 0.5 and G(4, 0) == 0 and close(G(1, 5), 0.278) and close(0.6 * G(1, 5), 0.167)
assert close(G(2, 3), 0.48) and close(0.5 - 0.48, 0.02)
assert H(5, 5) == 1 and close(H(1, 5), 0.65) and close(1 - 0.6 * H(1, 5), 0.61)
_f, _t, _g = _ns["best_split"](X10, Y10)
assert (_f, _t) == (0, 26) and close(_g, 1 / 3)
TREE = _ns["grow"](X10, Y10, 5)
assert _ns["rules"](TREE, ["temperature", "age"]) == ["temperature <= 26: chai", "temperature > 26 and age <= 62.5: lassi", "temperature > 26 and age > 62.5: chai"]
_l = X10[:, 1] <= 40
assert sorted(Y10[_l]).count("chai") == 2 and sum(_l) == 5
assert G(4, 4) == 0.5 and close(G(1, 4), 0.32) and close(5 / 8 * 0.32, 0.2)
assert close(G(3, 1), 0.375) and close(G(1, 1, 1), 0.667) and (10 * 0 + 30 * 0.4) / 40 == 0.3 and 2**5 == 32
assert close(G(8, 2), 0.32) and close(0.5 - (0.4 + 0.2) / 2, 0.2) and close(G(9, 1), 0.18) and 9 / 12 == 0.75
assert _ns["best_split"](np.array([[0, 0], [1, 1], [0, 1], [1, 0.0]]), np.array([0, 0, 1, 1])) is None        # XOR
assert close(G(70, 30), 0.42)


def customers(n, rng):
    """The same data as in the Apply demo: a rule in two steps, and 15% of the customers ignore it."""
    X = np.column_stack([rng.uniform(15, 40, n), rng.uniform(18, 80, n)])
    y = np.where((X[:, 0] > 27) & (X[:, 1] < 60), "lassi", "chai")
    odd = rng.random(n) < 0.15
    return X, np.where(odd, np.where(y == "chai", "lassi", "chai"), y)


DEPTHS = [1, 2, 3, 4, 5, 6, 8, 10, 12]


def depth_curve(rounds=10):
    rng, total = np.random.default_rng(5), np.zeros((2, len(DEPTHS)))
    for _ in range(rounds):
        (X, y), (V, v) = customers(200, rng), customers(1000, rng)
        for k, d in enumerate(DEPTHS):
            tree = _ns["grow"](X, y, d)
            total[:, k] += [np.mean(_ns["predict"](tree, X) != y), np.mean(_ns["predict"](tree, V) != v)]
    return [[round(float(e), 3) for e in row] for row in total / rounds]


TR_D, CV_D = depth_curve()
print("curve", TR_D, CV_D)
assert TR_D[-1] < 0.04 and DEPTHS[int(np.argmin(CV_D))] in (2, 3) and CV_D[-1] > min(CV_D) + 0.05

# regression tree for the visualizer: the means on both sides of the threshold t, written without if
RX, RY = [1, 2, 3, 4, 5, 6], [2, 2.5, 2, 5, 5.5, 5]
_ind = lambda a, b: f"(1 + ({a} - {b})/abs({a} - {b}))/2"                 # 1 if a > b, else 0
_sum = lambda ys, side: " + ".join(f"{y}*{_ind('t', x) if side == 'L' else _ind(x, 't')}" for x, y in zip(RX, ys))
MEAN_L = f"(({_sum(RY, 'L')})/({_sum([1] * 6, 'L')}))"
MEAN_R = f"(({_sum(RY, 'R')})/({_sum([1] * 6, 'R')}))"
assert close(eval(MEAN_L, {"t": 3.5, "abs": abs}), 6.5 / 3) and close(eval(MEAN_R, {"t": 3.5, "abs": abs}), 15.5 / 3)
assert close(6.5 / 3, 2.17, 0.005) and close(15.5 / 3, 5.17, 0.005)

TRACE_CODE = """left = {'chai': 4, 'lassi': 0}
right = {'chai': 1, 'lassi': 5}
gini_before = 1 - (5 / 10) ** 2 - (5 / 10) ** 2
gini_left = 1 - (4 / 4) ** 2 - (0 / 4) ** 2
gini_right = round(1 - (1 / 6) ** 2 - (5 / 6) ** 2, 3)
gini_after = round(4 / 10 * gini_left + 6 / 10 * gini_right, 3)
gain = round(gini_before - gini_after, 3)"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {x: (dict(c) if isinstance(c, dict) else c) for x, c in ns.items() if x != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[4]["vars"]["gini_right"] == 0.278 and TRACE[6]["vars"]["gain"] == 0.333
for step, note in zip(TRACE, [
        "Up to 26 degrees: four customers, and all drink chai.",
        "Above 26 degrees: one chai, five lassi.",
        "Before the question: 5 chai and 5 lassi, the greatest possible mess.",
        "The left group is pure.",
        "The right group is nearly pure.",
        "The mean of both, weighted by the size of the groups.",
        "So much order has this one question brought."]):
    step["note"] = note

CODE_STUMP = """rows = [(18, 25, 'chai'), (20, 50, 'chai'), (22, 35, 'chai'), (24, 45, 'chai'), (28, 30, 'lassi'),
        (30, 55, 'lassi'), (31, 22, 'lassi'), (33, 38, 'lassi'), (35, 48, 'lassi'), (34, 70, 'chai')]

def gini(group):
    share = sum(r[2] == 'chai' for r in group) / len(group)
    return 1 - share ** 2 - (1 - share) ** 2

print('question              left   right    gain')
for f, name in enumerate(['temperature', 'age']):
    values = sorted(r[f] for r in rows)
    for a, b in zip(values, values[1:]):
        t = (a + b) / 2
        left, right = [r for r in rows if r[f] <= t], [r for r in rows if r[f] > t]
        after = (len(left) * gini(left) + len(right) * gini(right)) / len(rows)
        gain = gini(rows) - after
        print(f'{name:<11} <= {t:<5}   {len(left):>4}   {len(right):>5}   {gain:.3f}', '#' * round(60 * gain))"""

CODE_UNSTABLE = """import random
random.seed(8)

def gini(ys):
    share = sum(ys) / len(ys)
    return 2 * share * (1 - share)

def first_question(rows):                # the best question at the root
    best = (9, None, None)
    for f, name in enumerate(['temperature', 'age', 'income']):
        for t in sorted(r[f] for r in rows)[4:-5]:
            left, right = [r[3] for r in rows if r[f] <= t], [r[3] for r in rows if r[f] > t]
            after = (len(left) * gini(left) + len(right) * gini(right)) / len(rows)
            best = min(best, (after, name, round(t)))
    return best[1:]

def customer():                          # two features matter equally, and income doesn't matter
    temperature, age, income = random.uniform(15, 40), random.uniform(18, 80), random.uniform(10, 90)
    chance = 0.5 + (temperature - 27.5) / 50 - (age - 49) / 124
    return temperature, age, income, int(random.random() < chance)

for day in range(1, 9):
    name, t = first_question([customer() for _ in range(60)])
    print(f'sample {day}: first question: {name} <= {t}?')"""

OUT_STUMP, OUT_UNSTABLE = run(CODE_STUMP), run(CODE_UNSTABLE)
print(OUT_STUMP, OUT_UNSTABLE, sep="\n")
assert "26.0" in max(OUT_STUMP.split("\n")[1:], key=lambda r: r.count("#"))
assert "temperature" in OUT_UNSTABLE and "age" in OUT_UNSTABLE and OUT_UNSTABLE.count("income") == 1

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np


def gini(y):
    # TODO: 1 minus the sum of the squared shares of the classes (any number of classes)
    pass


def best_split(X, y, min_leaf=1):
    # TODO: try every feature, and every threshold in the middle between two neighbouring values.
    # "left" means X[:, feature] <= threshold. Both sides need at least min_leaf examples.
    # Return (feature, threshold, gain) with the largest gain, or None if no split has a gain above 0.
    # With a tie, keep the first one found (demand an improvement of more than 1e-12).
    pass


def majority(y):
    # TODO: the most frequent class (with a tie, the first in sorted order: np.unique helps)
    pass


def grow(X, y, max_depth, min_leaf=1):
    # TODO: a tree as nested dictionaries.
    # Leaf (max_depth is 0, or there's no useful split): {"class": majority, "samples": number of examples}
    # Otherwise: {"feature": f, "threshold": t, "left": subtree, "right": subtree}, with max_depth - 1 for the subtrees
    pass


def predict(tree, X):
    # TODO: walk from the root to a leaf for every row. Return an array of classes.
    pass


def count_leaves(tree):
    # TODO
    pass


def rules(tree, names, so_far=()):
    # TODO: one text per leaf, from left to right, for example
    #   "temperature > 26 and age <= 62.5: lassi"
    # Write thresholds with format(t, "g"). For a tree that is only a leaf: "always: chai"
    pass


def best_depth(X, y, X_val, y_val, depths):
    # TODO: return (the depth with the highest validation accuracy, list of all accuracies). With a tie, the first.
    pass


def customers(n, rng):
    X = np.column_stack([rng.uniform(15, 40, n), rng.uniform(18, 80, n)])
    y = np.where((X[:, 0] > 27) & (X[:, 1] < 60), "lassi", "chai")
    odd = rng.random(n) < 0.15                       # 15% ignore the rule
    return X, np.where(odd, np.where(y == "chai", "lassi", "chai"), y)


rng = np.random.default_rng(2)
(X, y), (X_val, y_val), (X_test, y_test) = customers(200, rng), customers(200, rng), customers(1000, rng)
tree = grow(X, y, 2)
if tree is not None:
    print("depth  leaves  training  validation")
    for d in [1, 2, 3, 5, 8, 15]:
        t = grow(X, y, d)
        print(f"{d:>5}  {count_leaves(t):>6}  {np.mean(predict(t, X) == y):>8.3f}  {np.mean(predict(t, X_val) == y_val):>10.3f}")
    d, scores = best_depth(X, y, X_val, y_val, [1, 2, 3, 4, 5, 6, 8, 10, 15])
    best = grow(X, y, d)
    print("best depth:", d, " test accuracy:", np.mean(predict(best, X_test) == y_test))
    print("\\n".join(rules(best, ["temperature", "age"])))
'''
SETUP = """import numpy as np
_X = np.array([[18, 25], [20, 50], [22, 35], [24, 45], [28, 30], [30, 55], [31, 22], [33, 38], [35, 48], [34, 70]], dtype=float)
_y = np.array(['chai'] * 4 + ['lassi'] * 5 + ['chai'])
"""
M1_TESTS = SETUP + """assert gini(_y) is not None, 'gini returns nothing yet'
assert abs(gini(_y) - 0.5) < 1e-12 and gini(np.array([1, 1])) == 0
assert abs(gini(np.array([0, 1, 2])) - 2 / 3) < 1e-12, 'any number of classes'
_s = best_split(_X, _y)
assert _s is not None, 'best_split returns nothing yet'
assert _s[0] == 0 and _s[1] == 26 and abs(_s[2] - 1 / 3) < 1e-9, 'the best question: is the temperature <= 26? Weight the two sides by their size'
_s = best_split(_X[4:], _y[4:])
assert _s[0] == 1 and _s[1] == 62.5 and abs(_s[2] - 10 / 36) < 1e-9
_s = best_split(_X[4:], _y[4:], min_leaf=2)
assert _s[0] == 0 and _s[1] == 33.5 and abs(_s[2] - 1 / 9) < 1e-9, 'with min_leaf = 2, no side may have only one example'
assert best_split(np.array([[0, 0], [1, 1], [0, 1], [1, 0.0]]), np.array([0, 0, 1, 1])) is None, 'no single question helps here'
assert best_split(np.array([[5.0], [5.0]]), np.array([0, 1])) is None, 'equal values cannot be separated'
_s = best_split(np.array([[1.0, 1], [2, 2], [3, 3], [4, 4]]), np.array([0, 1, 1, 0]))
assert _s[:2] == (0, 1.5), 'with a tie, keep the first split found'"""
M2_TESTS = SETUP + """assert majority(_y) is not None, 'majority returns nothing yet'
assert majority(np.array(['b', 'a', 'b'])) == 'b' and majority(_y[:8]) == 'chai', 'with a tie, the first in sorted order'
_t = grow(_X, _y, 1)
assert _t is not None, 'grow returns nothing yet'
assert _t['feature'] == 0 and _t['threshold'] == 26 and _t['left'] == {'class': 'chai', 'samples': 4} and _t['right'] == {'class': 'lassi', 'samples': 6}, 'depth 1: one question, two leaves'
assert grow(_X, _y, 0) == {'class': 'chai', 'samples': 10}, 'depth 0: only a leaf'
_t = grow(_X, _y, 10)
assert _t['right']['feature'] == 1 and _t['right']['right'] == {'class': 'chai', 'samples': 1} and 'class' in _t['right']['left'], 'stop when a group is pure'
_p = predict(_t, np.array([[26, 99], [26.1, 62.5], [40, 63]]))
assert _p is not None, 'predict returns nothing yet'
assert list(_p) == ['chai', 'lassi', 'chai'], 'a value equal to the threshold goes to the left'
_r = np.random.default_rng(0)
_Q, _z = _r.normal(size=(60, 3)), _r.integers(0, 3, 60)
assert (predict(grow(_Q, _z, 60), _Q) == _z).mean() > 0.95, 'a deep tree learns the training data by heart'
def _sizes(t):
    return [t['samples']] if 'class' in t else _sizes(t['left']) + _sizes(t['right'])
assert min(_sizes(grow(_Q, _z, 60, 7))) >= 7 and sum(_sizes(grow(_Q, _z, 60, 7))) == 60, 'pass min_leaf on to the subtrees'"""
M3_TESTS = SETUP + """_t = grow(_X, _y, 10)
assert count_leaves(_t) is not None, 'count_leaves returns nothing yet'
assert count_leaves(_t) == 3 and count_leaves(grow(_X, _y, 0)) == 1
_u = rules(_t, ['temperature', 'age'])
assert _u is not None, 'rules returns nothing yet'
assert list(_u) == ['temperature <= 26: chai', 'temperature > 26 and age <= 62.5: lassi', 'temperature > 26 and age > 62.5: chai'], 'one rule per leaf, from left to right'
assert list(rules(grow(_X, _y, 0), ['temperature', 'age'])) == ['always: chai']
_V, _v = np.array([[20.0, 30], [30, 30], [30, 80], [30, 90]]), np.array(['chai', 'lassi', 'chai', 'lassi'])
_b = best_depth(_X, _y, _V, _v, [0, 2, 1, 5])
assert _b is not None, 'best_depth returns nothing yet'
assert list(_b[1]) == [0.5, 0.75, 0.75, 0.75] and _b[0] == 2, 'judge on the validation data. With a tie, take the first depth'"""
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, dict(_ns))
_demo = run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("def customers"):])
print(_demo)
_rng = np.random.default_rng(2)
_Xd, _yd = customers(200, _rng)
_rules = _ns["rules"](_ns["grow"](_Xd, _yd, 2, 10), ["temperature", "age"])
print("min_leaf=10:", _rules)


def viewer(node, X, y, names):
    """Turns a tree of the solution into the format of the tree viewer."""
    base = {"samples": len(y), "gini": round(float(_ns["gini"](y)), 3)}
    if "class" in node:
        return {"leaf": True, "class": str(node["class"]), **base}
    left = X[:, node["feature"]] <= node["threshold"]
    return {"feature": names[node["feature"]], "threshold": node["threshold"], **base,
            "left": viewer(node["left"], X[left], y[left], names), "right": viewer(node["right"], X[~left], y[~left], names)}


# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "cl-decision-trees",
    "slug": "05-decision-trees",
    "title": "Decision Trees",
    "glossary": [
        {"term": "decision tree", "definition": "A model that asks one yes/no question after another, and gives an answer at the end of each path."},
        {"term": "split", "definition": "A question such as \"age ≤ 40?\" that divides a group of examples into two."},
        {"term": "leaf", "definition": "The end of a path. All the examples that arrive here get the same prediction."},
        {"term": "Gini impurity", "definition": "How mixed a group is: the probability that two examples drawn at random have different classes."},
        {"term": "entropy", "definition": "Another measure of how mixed a group is, in bits. 0 for a pure group."},
        {"term": "gain", "definition": "How much a question lowers the impurity, compared with the group before."},
        {"term": "greedy", "definition": "Always taking the best next step, without thinking about the ones after it."},
        {"term": "pruning", "definition": "Cutting off branches that don't help with new data."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Two Questions Are Enough",
                 "content": "Meena is ill, and her nephew looks after the stall. He calls every five minutes. \"There's a man at the counter! What should I offer him?\"\n\nMeena sighs. \"Is it hot today?\"\n\n\"Yes.\"\n\n\"Is he older than sixty?\"\n\n\"No.\"\n\n\"Then lassi. If it's cool, always chai. And the old ones want chai even in the greatest heat.\"\n\nThe nephew writes it on a piece of cardboard: two questions, three answers. He doesn't call again all day.\n\nThat piece of cardboard is a **decision tree**. It needs no distances, no probabilities and no weights. Anyone can read it and check it. There's only one question left: how does a computer find the *right* questions, and when should it stop asking?"},
                {"id": "u-def", "type": "callout",
                 "data": {"variant": "definition", "label": "Questions, branches, leaves",
                          "body": "A **[[decision tree]]** sorts an example by simple questions.\n\n- Each inner node asks about **one** feature: \"temperature ≤ 26?\" Yes goes to the left, and no to the right. Such a question is called a **[[split]]**.\n- Each **[[leaf]]** gives an answer: the most frequent class among the training examples that landed there. The share of this class serves as a probability.\n- For regression, a leaf gives the *mean* of its targets.\n\nThe *depth* is the number of questions on the longest path. A tree with a single question is called a *stump*."}},
                {"id": "u-viz-tree", "type": "visualizer", "title": "The nephew's piece of cardboard",
                 "data": {"lens": "tree-viewer", "visualizerData": {
                     "tree": viewer(TREE, X10, Y10, ["temperature", "age"]), "predict": {"temperature": 33, "age": 70},
                     "instructions": "This tree was learned from ten customers. Follow the path of a 70-year-old at 33 degrees with *Trace* or *Step*. Then change the values: what does a 30-year-old get on the same day? Which feature doesn't matter at all when it's cool?"}}},
                {"id": "u-gini", "type": "callout",
                 "data": {"variant": "definition", "label": "How mixed is a group?",
                          "body": "A good question makes the groups *purer*. To measure this, we use the **[[Gini impurity]]**:\n\n$$G = 1 - \\sum_c p_c^2,$$\n\nwhere $p_c$ is the share of class $c$ in the group.\n\n- 4 chai, 0 lassi: $1 - 1^2 = 0$. Pure.\n- 1 chai, 5 lassi: $1 - \\frac{1}{36} - \\frac{25}{36} \\approx 0.278$. Nearly pure.\n- 5 chai, 5 lassi: $1 - 0.25 - 0.25 = 0.5$. The greatest mess for two classes.\n\nThe meaning: draw two examples from the group at random (and put the first one back). $G$ is the probability that they have *different* classes."}},
                {"id": "u-gain", "type": "callout",
                 "data": {"variant": "key-idea", "label": "The best question brings the most order",
                          "body": "The **[[gain]]** of a split is the impurity before, minus the impurity after. The two new groups are weighted by their size:\n\n$$\\text{gain} = G - \\left(\\frac{n_L}{n}\\,G_L + \\frac{n_R}{n}\\,G_R\\right).$$\n\nThe algorithm is astonishingly simple:\n\n1. Try **every** feature and **every** possible threshold. The middle between two neighbouring values is enough.\n2. Take the split with the largest gain.\n3. Do the same in each of the two groups, again and again.\n4. Stop when a group is pure, or when a limit is reached.\n\nThis is **[[greedy]]**: it always takes the best *next* question, and never looks further ahead."}},
                {"id": "u-we", "type": "worked-example", "title": "Ten customers, two possible first questions",
                 "data": [
                     {"label": "Before", "content": "5 chai and 5 lassi: $G = 0.5$."},
                     {"label": "Age ≤ 40?", "content": "Left: 2 chai, 3 lassi, $G = 0.48$. Right: 3 chai, 2 lassi, $G = 0.48$. Gain: $0.5 - 0.48 = 0.02$."},
                     {"label": "Temperature ≤ 26?", "content": "Left: 4 chai, $G = 0$. Right: 1 chai, 5 lassi, $G = 0.278$. After: $\\frac{4}{10} \\cdot 0 + \\frac{6}{10} \\cdot 0.278 \\approx 0.167$. Gain: $0.333$."},
                     {"label": "Decision", "content": "The temperature wins clearly. The left group is finished."},
                     {"label": "Next question", "content": "Only for the right group, where one chai drinker is left. He's 70 years old. So \"age ≤ 62.5?\" makes both groups pure."}],
                 "meta": {"insight": "The age was nearly useless as a first question, and perfect as a second one. A tree can use a feature only where it matters."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: rate a question",
                 "data": {"steps": [
                     {"content": "A group has 4 chai and 4 lassi, so $G = 0.5$. A question gives: left 3 chai and 0 lassi, right 1 chai and 4 lassi."},
                     {"blank": True, "prompt": "The Gini impurity on the right is $\\;?$", "format": "numeric", "answer": "0.32", "tolerance": 0.001},
                     {"blank": True, "prompt": "The weighted impurity after the split is $\\;?$", "format": "numeric", "answer": "0.2", "tolerance": 0.001},
                     {"blank": True, "prompt": "The gain is $\\;?$", "format": "numeric", "answer": "0.3", "tolerance": 0.001}],
                     "explanation": "$1 - 0.04 - 0.64 = 0.32$, then $\\frac58 \\cdot 0.32 = 0.2$, and $0.5 - 0.2 = 0.3$."}},
                {"id": "u-entropy", "type": "callout",
                 "data": {"variant": "theorem", "label": "Entropy: the same idea in bits",
                          "body": "Instead of Gini, you can use the **[[entropy]]** from A5:\n\n$$H = -\\sum_c p_c\\log_2 p_c.$$\n\nIt says roughly how many yes/no questions you need on average to find out the class of an example from the group. 50:50 gives 1 bit, and a pure group 0. For 1 chai and 5 lassi, it's $0.65$.\n\nThe gain is then called the *information gain*. For our temperature question, it's $1 - 0.6 \\cdot 0.65 = 0.61$ bits.\n\nWhich one is better? In practice, the trees are nearly always very similar. Gini is a little faster, because it needs no logarithm. Your time is better spent on the depth."}},
                {"id": "u-viz-imp", "type": "visualizer", "title": "Three ways to measure a mess",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0.001, "max": 0.999, "label": "share of chai in the group"},
                     "y": {"min": 0, "max": 1.1, "label": "impurity"},
                     "params": [{"name": "p", "min": 0.01, "max": 0.99, "step": 0.01, "value": 0.17, "label": "share of chai"}],
                     "functions": [{"expr": "2*x*(1 - x)", "label": "Gini", "color": PURPLE},
                                   {"expr": "(0 - x*log(x) - (1 - x)*log(1 - x))/log(2)", "label": "entropy", "color": ORANGE},
                                   {"expr": "(1 - abs(1 - 2*x))/2", "label": "share of mistakes", "color": GREY, "dashed": True}],
                     "points": [{"x": "p", "y": "2*p*(1 - p)", "label": "Gini", "color": PURPLE}, {"x": "p", "y": "(0 - p*log(p) - (1 - p)*log(1 - p))/log(2)", "label": "entropy", "color": ORANGE}],
                     "instructions": "All three are 0 for a pure group and largest in the middle. But the dashed one consists of straight lines. That's a problem: it often doesn't notice when a question makes a group *purer*, but the majority stays the same. The two curved measures reward every step in the right direction. That's why trees grow with Gini or entropy."}}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "You let a tree grow without any limit, until all the leaves are pure. No two customers have identical features. What's its accuracy on the training data?",
                 "data": {"options": ["About 80%", "The same as on new data", "100%", "It depends on the depth"],
                          "answer": "100%.",
                          "explanation": "In the end, the tree can give every single customer his own leaf. Even with completely random labels! It has learned by heart, like the 1-nearest-neighbour model (B3.1). So an unlimited tree tells you nothing about new customers."}},
                {"id": "u-depth", "type": "callout",
                 "data": {"variant": "key-idea", "label": "When should it stop asking?",
                          "body": "Without a limit, a tree overfits nearly always. There are two ways out:\n\n**Stop early.** Set a limit in advance:\n\n- `max_depth`: at most so many questions in a row.\n- `min_samples_leaf`: at least so many examples in every leaf.\n\n**Cut back.** Grow a large tree first, and then remove the branches that hardly help. This is called **[[pruning]]**. In scikit-learn, the knob is `ccp_alpha`.\n\nChoose the limit by cross-validation (B1.7), as always."}},
                {"id": "u-viz-loss", "type": "visualizer", "title": "Share of errors for growing depth",
                 "data": {"lens": "loss", "visualizerData": {
                     "labels": DEPTHS, "trainLoss": TR_D, "valLoss": CV_D, "xAxisLabel": "maximum depth (200 customers, 15% unpredictable, average of 10 samples)"}}},
                {"id": "u-viz-paint", "type": "visualizer", "title": "A world made of rectangles",
                 "data": {"lens": "boundary-painter", "visualizerData": {
                     "dataset": "moons", "seed": 5, "models": ["tree", "logistic"], "params": {"tree": {"maxDepth": 1}}, "allowDrawing": True,
                     "instructions": "Depth 1: a single cut. Raise the depth, and the tree cuts the plane into more and more rectangles. All the borders are horizontal or vertical, because each question concerns only one feature. Now add a few points of the wrong class and use the largest depth: they get their own little boxes."}}},
                {"id": "u-reg", "type": "callout",
                 "data": {"variant": "definition", "label": "Trees for numbers",
                          "body": "For regression, only two things change:\n\n- A leaf predicts the **mean** of its targets.\n- A split is good if it lowers the **squared error** around the means of the two groups.\n\nSo a regression tree is a staircase: constant within each leaf, with a jump at each threshold. It can imitate any curve with enough steps. But it can never predict a value above the largest mean of a leaf, or below the smallest. If prices keep rising every year, a tree won't follow them."}},
                {"id": "u-viz-reg", "type": "visualizer", "title": "Where should the step be?",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 7, "label": "x"},
                     "y": {"min": 0, "max": 7, "label": "target"},
                     "params": [{"name": "k", "min": 1, "max": 5, "step": 1, "value": 1, "label": "points on the left"}],
                     "functions": [{"expr": f"{MEAN_L} + ({MEAN_R} - {MEAN_L})*(1 + (x - t)/abs(x - t))/2".replace("abs", "ABS").replace("t", "(k + 0.5)").replace("ABS", "abs"), "label": "prediction: the mean on each side", "color": PURPLE}],
                     "points": [{"x": str(a), "y": str(b), "label": "data", "color": ORANGE} for a, b in zip(RX, RY)],
                     "instructions": "Move the slider: the threshold always lies in the middle between two points. The two steps are at the mean of their points. When are the points closest to the line? With three points on the left, so with the threshold $3.5$: the left mean is $2.17$ and the right one $5.17$. The computer simply tries all five positions."}}},
                {"id": "u-counter", "type": "counterexample", "title": "When no first question helps",
                 "meta": {"misconception": "If a feature gives no gain on its own, it's useless for a tree.",
                          "correction": "Suppose tea is ordered by young people in the morning and by old people in the evening. By everyone else, coffee. Now ask only about the age: half tea, half coffee on both sides. Only about the time: the same. The gain is exactly 0 for each question! But both *together* give a perfect answer. A greedy tree doesn't see this. It has to start with a question that looks useless. In real data, small coincidences usually help it to start, but it may need many detours. Remedies: grow deeper and prune afterwards, or build a combined feature yourself."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "A leaf holds 9 chai drinkers and 1 lassi drinker. What's its Gini impurity?",
                          "format": "numeric", "answer": "0.18", "tolerance": 0.001,
                          "explanation": "$1 - 0.81 - 0.01 = 0.18$."}},
                {"id": "u-table", "type": "comparison", "title": "Strengths and weaknesses",
                 "data": {"headers": ["", "Decision tree", "Logistic regression", "kNN"],
                          "items": [["Scaling needed", "no", "yes, with a penalty", "yes, always"],
                                    ["Interactions", "finds them itself", "you must add them", "included"],
                                    ["Useless features", "are mostly ignored", "get small weights", "do a lot of harm"],
                                    ["Diagonal border", "a clumsy staircase", "perfect", "good"],
                                    ["New sample of data", "often a different tree", "similar weights", "similar"],
                                    ["Explanation", "a few readable rules", "weights", "similar examples"]]}},
                {"id": "u-pitfall-stable", "type": "pitfall",
                 "meta": {"misconception": "The tree asks about the temperature first. So temperature is the true cause.",
                          "correction": "Trees are **unstable**. If two features are nearly equally good, a handful of different customers decide which one comes first, and then the entire rest of the tree changes too. In the code of the next stage, eight samples from the same world give quite different first questions. One of them even starts with the income, which has no influence at all. So don't read too much into a single tree. This weakness is also the starting point for the next module: average hundreds of trees, and the randomness disappears (B4.1)."}},
                {"id": "u-pitfall-id", "type": "pitfall",
                 "meta": {"misconception": "The tree picks its features itself, so I can give it every column I have.",
                          "correction": "A column with many different values offers many thresholds, and so many chances to look good by pure luck. A customer number, for example, can separate the training data wonderfully and means nothing. Remove such columns first. For the same reason, be careful with the `feature_importances_` of a tree: they favour columns with many different values."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "How to prune, and why Gini is no accident",
                 "content": "**Paying for leaves.** *Cost-complexity pruning* adds a price for each leaf:\n\n$$\\text{error of the tree} + \\alpha \\cdot \\text{number of leaves}.$$\n\nFor $\\alpha = 0$, the large tree wins. The larger $\\alpha$, the more branches are cut, until only the root is left. That's the same idea as the lasso (B2.4): a penalty for complexity. $\\alpha$ is found by cross-validation.\n\nWhy not simply stop at the first split with a small gain? Because sometimes a weak question makes an excellent one possible afterwards, as in the example with age and time.\n\n**Gini and the squared error.** Write the two classes as 0 and 1. The variance of a group is $p(1-p)$, and the Gini impurity is $2p(1-p)$. So Gini is exactly twice the variance! Classification and regression trees do the same thing.\n\n**Why the gain is never negative.** Gini and entropy are curved downwards (concave). The value for the mixed group is therefore always at least as large as the weighted mean of its parts. That's Jensen's inequality (A6.5).\n\n**How expensive is it?** Sort each feature, and then slide the threshold along while updating the counts. For $N$ examples and $d$ features, this costs about $d \\cdot N\\log N$ per level. A prediction needs only as many steps as the tree is deep.\n\n**Where it comes from.** *CART* by Breiman, Friedman, Olshen and Stone (1984) uses Gini and yes/no questions; scikit-learn builds on it. Ross Quinlan's *ID3* and *C4.5* use entropy.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**When you have to give reasons.** If a loan is refused, somebody will ask why. \"Income below 20,000 and two late payments\" is an answer that people can understand, check, and argue with.\n\n**Rules for people.** A small tree can be printed on a card and used without a computer, just like the nephew's cardboard.\n\n**Understanding a dataset.** Train a tree with depth 3 on new data, and look at the first questions. In five minutes, you see which features matter. If one column alone separates everything perfectly, it's probably a leak (B1.2).\n\n**Tables of all kinds.** Numbers and categories, different scales, outliers in the features: a tree doesn't mind. This is the reason why trees are so popular for business data.\n\n**The building block of the best models for tables.** A single tree is rarely the best model. But hundreds of them together, as random forests or gradient boosting, are among the strongest methods for tabular data. That's the whole of module B4."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "A decision tree asks one yes/no question after another. Each leaf gives an answer.",
                     "The best question is the one that lowers the impurity most.",
                     "Gini and entropy measure how mixed a group is. They nearly always lead to similar trees.",
                     "The algorithm is greedy: it never looks further than one question ahead.",
                     "Without a limit, a tree learns the training data by heart. Limit the depth or prune.",
                     "Trees need no scaling, find interactions by themselves, and can be read by people.",
                     "They're unstable, and draw only horizontal and vertical borders. Many trees together solve this."],
                     "formulas": ["G = 1 - \\sum_c p_c^2",
                                  "H = -\\sum_c p_c \\log_2 p_c",
                                  "\\text{gain} = G - \\frac{n_L}{n}G_L - \\frac{n_R}{n}G_R",
                                  "\\text{error} + \\alpha\\cdot\\text{leaves}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "How much order does one question bring?",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 4, "variable": "gini_right", "answer": "0.278"},
                                      {"atStep": 6, "variable": "gain", "answer": "0.333"}]}},
                {"id": "r-code-stump", "type": "runnable-code", "title": "Try every possible question",
                 "data": {"code": CODE_STUMP, "editable": True, "packages": [], "expectedOutput": OUT_STUMP}},
                {"id": "r-code-unstable", "type": "runnable-code", "title": "Same world, different trees",
                 "data": {"code": CODE_UNSTABLE, "editable": True, "packages": [], "expectedOutput": OUT_UNSTABLE}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["A group of 100 has $G = 0.5$. A question gives a group of 2 with $G_L = 0$, and one of 98 with $G_R \\approx 0.4998$.",
                                    "The gain compares the impurity before and after the question.",
                                    "The mean impurity after it is $\\frac{0 + 0.4998}{2} \\approx 0.25$.",
                                    "So the gain is about $0.25$: an excellent question."],
                          "errorLine": 2,
                          "explanation": "The groups must be weighted by their size: $0.02 \\cdot 0 + 0.98 \\cdot 0.4998 \\approx 0.49$. The real gain is only about $0.01$. The question has only cut off two examples."}},
                {"id": "r-matching", "type": "matching", "title": "Match the idea to its description",
                 "data": {"left": ["Stump", "Pruning", "Greedy", "Pure leaf", "Regression tree"],
                          "right": ["A tree with a single question", "Cutting off branches that don't help", "Only the best next step counts", "All its examples have the same class", "Predicts the mean of a leaf"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Stumps look too simple to be useful. In B4.2, you'll see what hundreds of them can do."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Gini impurity", "back": "$1 - \\sum_c p_c^2$"},
                     {"front": "Gini for 50:50", "back": "0.5"},
                     {"front": "What does the gain compare?", "back": "The impurity before, and the size-weighted impurity after a split."},
                     {"front": "What does a leaf predict?", "back": "The most frequent class, or the mean for regression."},
                     {"front": "Do trees need scaled features?", "back": "No. Only the order of the values matters."},
                     {"front": "Two ways against overfitting", "back": "Stop early (depth, leaf size), or grow and prune."},
                     {"front": "The biggest weakness of a single tree", "back": "It's unstable: slightly different data, a very different tree."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain to the nephew how a computer finds the questions for his piece of cardboard, and why it shouldn't ask as many as it can.",
                          "minChars": 80,
                          "modelAnswer": "The computer looks at past customers and tries every possible question, such as every age and every temperature. It takes the one after which the two groups are least mixed, and then repeats this in each group. If it goes on for too long, it ends up with questions that fit only one single customer from the past. Such rules are coincidence and give wrong answers for new customers, so it should stop after a few questions.",
                          "rubric": ["Tries all questions and takes the one with the purest groups", "Repeats this in each group", "Too many questions learn coincidences by heart"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "A group has 70 loyal customers and 30 who leave. Question A gives (50 loyal, 0 leaving) and (20, 30). Question B gives (60, 10) and (10, 20). Which one has the larger gain? How many mistakes does each make?",
                 "solution": "Before: $G = 1 - 0.49 - 0.09 = 0.42$. **A:** left 0, right $1 - 0.16 - 0.36 = 0.48$, weighted $0.5 \\cdot 0.48 = 0.24$, gain $0.18$. **B:** left $1 - \\frac{36 + 1}{49} \\approx 0.245$, right $1 - \\frac{1 + 4}{9} \\approx 0.444$, weighted $0.7 \\cdot 0.245 + 0.3 \\cdot 0.444 \\approx 0.305$, gain $\\approx 0.115$. A wins, with a perfectly pure group of 50. Both make 20 mistakes! If you only counted mistakes, you couldn't tell them apart. But after A, only one group is left to work on."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "The true border between two classes is the diagonal $x_1 = x_2$. How does a tree deal with it? What can you do to help it?",
                 "solution": "It can only cut horizontally and vertically, so it builds a staircase along the diagonal. For a good fit, it needs many steps, and each step has only few examples. So it becomes deep and unreliable. Help: a new feature $x_1 - x_2$. Then a single question is enough: \"is the difference ≤ 0?\" Other ways are a model that draws slanted lines anyway, or many trees whose staircases average out."},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "You replace the feature \"income\" by its logarithm. Does the tree change? And what would change for logistic regression?",
                 "solution": "The logarithm keeps the order of all the values. A question only asks who's on which side of a threshold. For each split on the income, there's one on the logarithm with exactly the same two groups. So the tree makes the same groups and has the same accuracy on the training data. (On new data, tiny differences are possible, because the middle between two values lies elsewhere.) For logistic regression, the model really changes, because it uses the *size* of the values."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "A group has 3 examples of class A and 1 of class B. What's its Gini impurity?",
                     "answer": "0.375", "tolerance": 0.001, "hint": "$1 - 0.75^2 - 0.25^2$"},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "Three classes are equally frequent in a group. What's the Gini impurity? (3 decimals)",
                     "answer": "0.667", "tolerance": 0.001, "hint": "$1 - 3 \\cdot \\frac19$"},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "A split gives 10 examples with impurity 0 and 30 with impurity $0.4$. What's the weighted impurity?",
                     "answer": "0.3", "tolerance": 0.001, "hint": "$\\frac{10}{40} \\cdot 0 + \\frac{30}{40} \\cdot 0.4$"},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "How many leaves can a tree with yes/no questions have at most, if its depth is 5?",
                     "answer": "32", "tolerance": 0.001, "hint": "It can double at each level."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "A leaf of a regression tree holds the targets 10, 20 and 60. What does it predict?",
                     "answer": "30", "tolerance": 0.001, "hint": "The mean."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `split_gain(left, right)`: the gain in Gini impurity. `left` and `right` are lists with the class labels of the two groups. Round to 3 decimals.",
                     "initialCode": "def split_gain(left, right):\n    # TODO\n    pass\n\nprint(split_gain(['a'] * 3, ['a'] + ['b'] * 4))",
                     "solution": "def gini(group):\n    n = len(group)\n    return 1 - sum((group.count(c) / n) ** 2 for c in set(group))\n\ndef split_gain(left, right):\n    n = len(left) + len(right)\n    after = (len(left) * gini(left) + len(right) * gini(right)) / n\n    return round(gini(left + right) - after, 3)\n\nprint(split_gain(['a'] * 3, ['a'] + ['b'] * 4))",
                     "expected": "0.3",
                     "tests": "assert split_gain(['a'] * 3, ['a'] + ['b'] * 4) == 0.3\nassert split_gain([1, 2], [2, 1]) == 0, 'nothing has become purer'\nassert split_gain([0] * 4, [0] + [1] * 5) == 0.333\nassert split_gain([0], [1, 2]) == 0.333, 'any number of classes'",
                     "hints": ["Write a small function `gini(group)` first, and use it three times."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `walk(tree, x)`: the prediction for one example. An inner node is a tuple `(feature, threshold, left, right)`, and a leaf is a string. `x` is a dictionary. A value ≤ threshold goes to the left.",
                     "initialCode": "def walk(tree, x):\n    # TODO\n    pass\n\ntree = ('temperature', 26, 'chai', ('age', 62.5, 'lassi', 'chai'))\nprint(walk(tree, {'temperature': 33, 'age': 40}), walk(tree, {'temperature': 33, 'age': 70}))",
                     "solution": "def walk(tree, x):\n    while not isinstance(tree, str):\n        feature, threshold, left, right = tree\n        tree = left if x[feature] <= threshold else right\n    return tree\n\ntree = ('temperature', 26, 'chai', ('age', 62.5, 'lassi', 'chai'))\nprint(walk(tree, {'temperature': 33, 'age': 40}), walk(tree, {'temperature': 33, 'age': 70}))",
                     "expected": "lassi chai",
                     "tests": "_t = ('temperature', 26, 'chai', ('age', 62.5, 'lassi', 'chai'))\nassert walk(_t, {'temperature': 33, 'age': 40}) == 'lassi' and walk(_t, {'temperature': 33, 'age': 70}) == 'chai'\nassert walk(_t, {'temperature': 26}) == 'chai', 'equal to the threshold: left. The age is not needed there'\nassert walk('water', {}) == 'water', 'a tree can be a single leaf'",
                     "hints": ["Repeat until `tree` is a string."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "You multiply one feature by 1,000. What happens to the tree?",
                     "options": ["It uses this feature much more often", "It ignores this feature", "It makes the same groups, only with another threshold", "It must be pruned"], "correctAnswer": 2,
                     "explanation": "Only the order of the values matters."},
                    {"id": "pcon-2", "question": "Which change makes a tree *simpler*?",
                     "options": ["A larger `min_samples_leaf`", "A larger `max_depth`", "Entropy instead of Gini", "More features"], "correctAnswer": 0,
                     "explanation": "If every leaf needs more examples, fewer splits are allowed."},
                    {"id": "pcon-3", "question": "House prices keep rising year after year. A regression tree was trained up to 2024. What does it predict for 2030?",
                     "options": ["A price that follows the trend", "Zero", "An error", "About the same as for the latest years in the training data"], "correctAnswer": 3,
                     "explanation": "2030 lands in the same leaf as the latest years. A tree can't extrapolate."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements about decision trees are true? Select all.",
             "options": ["They don't need scaled features", "They find the best possible tree", "Without a limit, they tend to overfit", "Their borders can be slanted lines", "They can also be used for regression"],
             "correctAnswer": [0, 2, 4],
             "explanation": "The greedy search doesn't guarantee the best tree, and all the borders are horizontal or vertical."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "A leaf holds 8 examples of class A and 2 of class B. What's its Gini impurity?",
             "correctAnswer": "0.32", "tolerance": 0.001,
             "explanation": "$1 - 0.64 - 0.04 = 0.32$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "A tree with 100% training accuracy will also be very good on new data.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: a deep enough tree reaches 100% even on random labels."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "Before a split, the impurity is $0.5$. Afterwards, there are two groups of equal size with the impurities $0.4$ and $0.2$. What's the gain?",
             "correctAnswer": "0.2", "tolerance": 0.001,
             "explanation": "$0.5 - 0.3 = 0.2$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "Why is the tree algorithm called \"greedy\"?",
             "options": ["It needs a lot of memory", "It uses all the features at once", "It prefers large leaves", "It takes the best next question, without checking what becomes possible afterwards"], "correctAnswer": 3,
             "explanation": "That's fast, but it can miss a better combination of questions."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "Of the 12 training examples in a leaf, 9 are chai drinkers. What probability of chai does the tree give?",
             "correctAnswer": "0.75", "tolerance": 0.001,
             "explanation": "$\\frac{9}{12} = 0.75$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This function often chooses splits that cut off a single example. Why?",
             "code": "def gain(y, left, right):\n    return gini(y) - (gini(left) + gini(right)) / 2",
             "options": ["`gini` must be replaced by the entropy", "The two groups must be weighted by their size", "The minus sign is wrong", "It must divide by `len(y)` twice"], "correctAnswer": 1,
             "explanation": "A group with one example is always pure. Without the weights, this counts as half of the success."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "Depth 3: training 84%, validation 83%. Depth 15: training 99%, validation 74%. Which tree do you take?",
             "options": ["Depth 15, because of the 99%", "The mean of both", "Depth 3: the deep one has learned coincidences", "Neither; trees don't work here"], "correctAnswer": 2,
             "explanation": "Only the validation accuracy counts. A look at the depths in between is worthwhile too."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for growing a tree.",
             "items": ["Repeat this in both groups", "Try all features and thresholds in the current group", "Turn the group into a leaf when the limit is reached or the group is pure", "Split at the question with the largest gain"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Search, split, repeat, stop."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"How does a decision tree choose its splits, and how do you keep it from overfitting?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["It tries every feature and threshold, and takes the split with the largest drop in impurity (Gini or entropy), weighted by the size of the groups",
                               "It repeats this greedily in each group; without a limit, it reaches 100% on the training data",
                               "Limit the depth or the leaf size, or prune, chosen by cross-validation; or combine many trees, because single trees are unstable"],
             "explanation": "The search, the danger, the remedies."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Write the cardboard yourself.** Build a decision tree from scratch, from the first question to readable rules.\n\n1. `gini` and `best_split`: the decision stump.\n2. `majority`, `grow` and `predict`: from the stump to a whole tree. `grow` calls itself for the two halves.\n3. `count_leaves`, `rules` and `best_depth`: read the tree, and choose its depth.\n\nThe 200 customers follow a hidden rule, but 15% of them simply order what they like. Which depth finds the rule, and what do the deeper trees learn instead? Compare the printed rules with the function `customers`. Some of them look odd: there's probably a rule for a tiny range of temperatures. Then try `grow(X, y, 2, min_leaf=10)`, and read the rules again.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "The best question", "description": "Impurity, and a search over all thresholds.", "tests": M1_TESTS},
                {"id": "m2", "title": "Let it grow", "description": "A function that calls itself.", "tests": M2_TESTS},
                {"id": "m3", "title": "Read it and limit it", "description": "Rules for people, and the right depth.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
assert close(G(20, 30), 0.48) and close(0.42 - 0.24, 0.18) and close(G(60, 10), 0.245) and close(G(10, 20), 0.444)
assert close(0.42 - 0.7 * G(60, 10) - 0.3 * G(10, 20), 0.115, 0.001) and close(0.98 * 0.4998, 0.49, 0.001) and close(G(48, 50), 0.4998)
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], (_q["id"], run(_q["solution"]))

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
