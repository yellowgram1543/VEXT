"""
Generates C1.7 "Backpropagation with Matrices" (topics as in Goodfellow Ch. 6.5 and Géron Ch. 10, written in our own words).

Run from the repo root:
    python3 scripts/content/neural-networks/c1_7_backprop_matrices.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os
import sys
import types
import warnings

import numpy as np

warnings.simplefilter("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "neural-networks", "chapters", "07-backpropagation-with-matrices.json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6"


def run(code):
    """Runs the code in a real __main__ module, as in the browser (pickle needs that for classes)."""
    module, before, buf = types.ModuleType("__main__"), sys.modules["__main__"], io.StringIO()
    sys.modules["__main__"] = module
    try:
        with contextlib.redirect_stdout(buf):
            exec(code, module.__dict__)
    finally:
        sys.modules["__main__"] = before
    return buf.getvalue().rstrip("\n")


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
_eq = lambda a, b: np.array_equal(np.asarray(a), np.asarray(b))
_X, _T = np.array([[2, 1], [0, 2]]), np.array([[10], [5]])
_W, _b, _V, _c = np.array([[1, 1], [2, -1]]), np.array([-1, -1]), np.array([[3, -1]]), np.array([4])
_Z = _X @ _W.T + _b
_H = np.maximum(0, _Z)
_Y = _H @ _V.T + _c
_D2 = _Y - _T
assert _eq(_X @ _W.T, [[3, 3], [2, -2]]) and _eq(_Z, [[2, 2], [1, -3]]) and _eq(_H, [[2, 2], [1, 0]]) and _eq(_Y, [[8], [7]]) and _eq(_D2, [[-2], [2]])
assert _eq(_D2.T @ _H, [[-2, -4]]) and _eq(_D2.sum(0), [0])
_M = _D2 @ _V
_D1 = _M * (_Z > 0)
assert _eq(_M, [[-6, 2], [6, -2]]) and _eq(_D1, [[-6, 2], [6, 0]])
assert _eq(_D1.T @ _X, [[-12, 6], [4, 2]]) and _eq(_D1.sum(0), [0, 2])
# one weight, two evenings (the market weight of the first helper)
_l1, _l2 = lambda w: (3 * w - 5) ** 2 / 2, lambda w: (6 * w - 4) ** 2 / 2
assert _l1(1) == 2 == _l2(1) and round((_l1(1.0001) - _l1(0.9999)) / 0.0002, 5) == -6 and round((_l2(1.0001) - _l2(0.9999)) / 0.0002, 5) == 12
# softmax, two pictures
assert np.allclose((np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]]) - [[1, 0, 0], [0, 1, 0]]) / 2, [[-0.15, 0.1, 0.05], [0.05, -0.35, 0.3]])


def work(sizes, batch):
    pairs = list(zip(sizes, sizes[1:]))
    forward = batch * sum(a * b for a, b in pairs)
    message = batch * sum(a * b for a, b in pairs[1:])
    return sum(a * b + b for a, b in pairs), forward, forward + message


COST = []
for _name, _s, _n in (("64-32-10, batch 50", [64, 32, 10], 50), ("784-256-128-10, batch 64", [784, 256, 128, 10], 64), ("784-2000-2000-10, batch 64", [784, 2000, 2000, 10], 64)):
    q, f, b = work(_s, _n)
    COST.append([_name, f"{q:,}", f"{f:,}", f"{(f + b) / f:.1f}", f"{2 * q:,}"])
print("cost", COST)
assert work([64, 32, 10], 50) == (2410, 118400, 134400) and COST[0][1:] == ["2,410", "118,400", "2.1", "4,820"] and COST[1][1] == "235,146" and COST[2][3] == "2.7"
assert 64 * (784 + 256 + 128 + 10) == 75392

TRACE_CODE = """inputs, hidden, classes, batch = 64, 32, 10, 50
W2 = [classes, hidden]
H = [batch, hidden]
D2 = [batch, classes]
dW2 = [D2[1], H[1]]
message = [D2[0], W2[1]]
dW1 = [message[1], inputs]
first_layer = dW1[0] * dW1[1]"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {x: (list(q) if isinstance(q, list) else q) for x, q in ns.items() if x != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[4]["vars"]["dW2"] == [10, 32] and TRACE[5]["vars"]["message"] == [50, 32] and TRACE[7]["vars"]["first_layer"] == 2048
for step, note in zip(TRACE, ["A network for small images, and 50 images at once.", "Weights of the output layer: one row per class.", "What the hidden layer passed on: one row per image.", "The blame of the output: one row per image, one column per class.", "Slopes: D2 turned, times H. The 50 disappears.", "The message to the hidden layer: D2 times W2. The 32 appears.", "Slopes of the first layer: the message (after the gate) turned, times the images.", "So many weights get their slope here."]):
    step["note"] = note

CODE_TWO = """import numpy as np
X, truth = np.array([[2, 1], [0, 2]]), np.array([[10], [5]])        # two evenings
W, b = np.array([[1, 1], [2, -1]]), np.array([-1, -1])
V, c = np.array([[3, -1]]), np.array([4])

Z = X @ W.T + b                    # forwards
H = np.maximum(0, Z)
Y = H @ V.T + c
D2 = Y - truth                     # backwards: blame of the output
D1 = (D2 @ V) * (Z > 0)            # blame of the hidden layer

n = len(X)
print('blame of the output:', D2.tolist())
print('blame of the hidden layer:', D1.tolist())
print('slopes V:', (D2.T @ H / n).tolist(), ' c:', (D2.sum(axis=0) / n).tolist())
print('slopes W:', (D1.T @ X / n).tolist(), ' b:', (D1.sum(axis=0) / n).tolist())"""

CODE_BUG = """import numpy as np
X = np.array([(a, b) for a in range(3) for b in range(3)], dtype=float)
truth = 5 + 4 * np.maximum(0, X[:, 0] - 1) + 6 * np.maximum(0, X[:, 1] - X[:, 0])       # shape (9,)

def train(T):
    W, b, V, c = np.array([[-1.0, 1], [1, 0]]), np.zeros(2), np.array([[1.0, 1]]), np.array([3.0])
    for step in range(1000):
        Z = X @ W.T + b
        H = np.maximum(0, Z)
        E = (H @ V.T + c) - T                       # what shape is this?
        D2 = E.mean(axis=1, keepdims=True) / 9
        D1 = (D2 @ V) * (Z > 0)
        V, c, W, b = V - 0.02 * D2.T @ H, c - 0.02 * D2.sum(0), W - 0.02 * D1.T @ X, b - 0.02 * D1.sum(0)
    return E.shape, (np.maximum(0, X @ W.T + b) @ V.T + c)[:, 0].round(1).tolist()

print('truth            ', truth.tolist())
for name, T in [('truth as a column', truth[:, None]), ('truth as it was   ', truth)]:
    shape, predictions = train(T)
    print(name, 'errors have the shape', shape)
    print('                 ', predictions)"""

CODE_COST = """def work(sizes, batch):
    layers = list(zip(sizes, sizes[1:]))
    numbers = sum(a * b + b for a, b in layers)
    forward = batch * sum(a * b for a, b in layers)               # X @ W.T in each layer
    slopes = forward                                              # D.T @ H in each layer: the same size
    messages = batch * sum(a * b for a, b in layers[1:])          # D @ W, but not for the first layer
    return numbers, forward, slopes + messages

for sizes in ([64, 32, 10], [784, 256, 128, 10], [784] + [256] * 8 + [10]):
    numbers, there, back = work(sizes, batch=64)
    print(sizes[0], '->', len(sizes) - 2, 'hidden layers ->', sizes[-1])
    print(f'   {numbers:,} numbers to learn')
    print(f'   there and back cost {(there + back) / there:.2f} forward passes, feeling every slope {2 * numbers:,}')"""

OUT_TWO, OUT_BUG, OUT_COST = run(CODE_TWO), run(CODE_BUG), run(CODE_COST)
print(OUT_TWO, OUT_BUG, OUT_COST, sep="\n")

APPLY_STARTER = '''import numpy as np

# A network is a list of layers. Each layer is a pair (W, b), with one ROW of W per neuron.
# ReLU after every hidden layer, no bend after the last one.


def forward(X, net):
    # TODO: return a list with everything that's needed later: [X, H1, H2, ..., scores]
    # So for 3 layers, the list has 4 entries. X has one row per example.
    pass


def layer_back(D, H_in, W):
    # TODO: ONE layer on the way back. D: blame of this layer (examples x neurons), H_in: what came into it.
    # Return three things: slopes of W, slopes of b, and the message for the values in H_in
    pass


def backward(net, X, y):
    # TODO: forwards, then the first blame from first_blame(scores, y), and then layer by layer from back to front.
    # Don't forget the gate before each hidden layer. Return a list of pairs (dW, db), in the SAME order as net.
    pass


def first_blame(S, y):
    # given (C1.5): mean cross-entropy, and its slope with respect to every score. The 1/n is already included!
    T = S - S.max(axis=1, keepdims=True)
    log_p = T - np.log(np.exp(T).sum(axis=1, keepdims=True))
    D = np.exp(log_p)
    D[np.arange(len(y)), y] -= 1
    return float(-log_p[np.arange(len(y)), y].mean()), D / len(y)


def make_net(sizes, seed=0):
    # given: random weights
    rng = np.random.default_rng(seed)
    return [(rng.normal(size=(b, a)) * (2 / a) ** 0.5, rng.normal(size=b) * 0.1) for a, b in zip(sizes, sizes[1:])]


def numeric(net, X, y, e=1e-6):
    # given: feels every single slope. Slow, but honest
    def loss():
        return first_blame(forward(X, net)[-1], y)[0]
    slopes = []
    for layer in net:
        pair = []
        for A in layer:
            G = np.zeros_like(A)
            for i in np.ndindex(*A.shape):
                old = A[i]
                A[i] = old + e
                up = loss()
                A[i] = old - e
                G[i] = (up - loss()) / (2 * e)
                A[i] = old
            pair.append(G)
        slopes.append(tuple(pair))
    return slopes


rng = np.random.default_rng(1)
X, y = rng.normal(size=(7, 5)), rng.integers(0, 3, size=7)
net = make_net([5, 4, 6, 3])
if forward(X, net) is not None:
    print("shapes on the way there:", [H.shape for H in forward(X, net)])
if backward(net, X, y) is not None:
    print("shapes of the slopes:   ", [dW.shape for dW, db in backward(net, X, y)])
    for sizes in ([5, 3], [5, 4, 3], [5, 4, 6, 3], [5, 8, 8, 8, 8, 3]):
        net = make_net(sizes)
        gap = max(np.abs(a - b).max() for g, h in zip(backward(net, X, y), numeric(net, X, y)) for a, b in zip(g, h))
        print(f"{str(sizes):<20} largest difference to the felt slopes: {gap:.0e}")
'''
_GIVEN = APPLY_STARTER[APPLY_STARTER.index("def first_blame"):APPLY_STARTER.index("rng = np.random.default_rng(1)")]
M1_TESTS = """import numpy as np
_net = [(np.array([[1.0, 1], [2, -1]]), np.array([-1.0, -1])), (np.array([[3.0, -1]]), np.array([4.0]))]
_X = np.array([[2.0, 1], [0, 2]])
_h = forward(_X, _net)
assert _h is not None, 'forward returns nothing yet'
assert len(_h) == 3, 'the inputs, one hidden layer, and the scores'
assert np.allclose(_h[0], _X) and np.allclose(_h[1], [[2, 2], [1, 0]]) and np.allclose(_h[2], [[8], [7]])
_net[1] = (np.array([[-3.0, 1]]), np.array([0.0]))
assert np.allclose(forward(_X, _net)[2], [[-4], [-3]]), 'no ReLU after the last layer'
assert [np.shape(q) for q in forward(np.ones((7, 5)), make_net([5, 4, 6, 3]))] == [(7, 5), (7, 4), (7, 6), (7, 3)]"""
M2_TESTS = """import numpy as np
_r = layer_back(np.array([[-2.0], [2]]), np.array([[2.0, 2], [1, 0]]), np.array([[3.0, -1]]))
assert _r is not None, 'layer_back returns nothing yet'
_dW, _db, _m = _r
assert np.shape(_dW) == (1, 2) and np.allclose(_dW, [[-2, -4]]), 'the same shape as W. (Nothing is divided here.)'
assert np.shape(_db) == (1,) and np.allclose(_db, [0]), 'one number per neuron: add up over the examples'
assert np.allclose(_m, [[-6, 2], [6, -2]]), 'the message, still without a gate'
_dW, _db, _m = layer_back(np.array([[-6.0, 2], [6, 0]]), np.array([[2.0, 1], [0, 2]]), np.array([[1.0, 1], [2, -1]]))
assert np.allclose(_dW, [[-12, 6], [4, 2]]) and np.allclose(_db, [0, 2]) and np.allclose(_m, [[-2, -8], [6, 6]])
assert [np.shape(q) for q in layer_back(np.ones((7, 3)), np.ones((7, 4)), np.ones((3, 4)))] == [(3, 4), (3,), (7, 4)]"""
M3_TESTS = """import numpy as np
_rng = np.random.default_rng(3)
_X, _y = _rng.normal(size=(7, 5)), _rng.integers(0, 3, size=7)
_g = backward(make_net([5, 4, 3]), _X, _y)
assert _g is not None, 'backward returns nothing yet'
assert [np.shape(q[0]) for q in _g] == [(4, 5), (3, 4)], 'the same order as in net: first layer first'
for _sizes in ([5, 3], [5, 4, 3], [5, 4, 6, 3], [5, 8, 2, 8, 6, 3]):
    for _s in range(3):
        _net = make_net(_sizes, _s)
        for _a, _b in zip(backward(_net, _X, _y), numeric(_net, _X, _y)):
            assert np.allclose(_a[0], _b[0], atol=1e-6) and np.allclose(_a[1], _b[1], atol=1e-6), f'felt and calculated slopes differ for the layers {_sizes}'
_net = make_net([5, 4, 3])
_one = [backward(_net, _X[i:i + 1], _y[i:i + 1])[0][0] for i in range(7)]
assert np.allclose(sum(_one) / 7, backward(_net, _X, _y)[0][0]), 'the batch must give the mean of the single slopes'"""
_sol = _GIVEN + open(os.path.join(HERE, "solutions", "07-backpropagation-with-matrices.apply.py"), encoding="utf-8").read()
for _q in (M1_TESTS, M2_TESTS, M3_TESTS):
    run("import numpy as np\n" + _sol + "\n" + _q)
print(run("import numpy as np\n" + _sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("rng = np.random.default_rng(1)"):]))

_node = lambda i, x, y, t, c: {"id": i, "x": x, "y": y, "label": t, "type": "circle", "size": 54 if len(t) > 3 else 40, "color": c}
_edge = lambda a, b, w: {"from": a, "to": b, "label": w, "color": PURPLE if not w.startswith("-") else ORANGE, "width": 1 + 0.25 * min(4, abs(float(w))), "opacity": 0.75}

_o = lambda a, b, t: {"from": a, "to": b, "label": t, "color": ORANGE, "width": 1.6, "opacity": 0.8}
_p = lambda a, b, t: {"from": a, "to": b, "label": t, "color": PURPLE, "width": 1.6, "opacity": 0.8}
CHAIN = {"layout": "manual", "viewBox": {"x": 0, "y": 0, "width": 460, "height": 270},
         "nodes": [_node("X", 50, 70, "X", BLUE), _node("H", 230, 70, "H", BLUE), _node("Y", 410, 70, "Y", BLUE), _node("D2", 410, 200, "D2", ORANGE), _node("D1", 230, 200, "D1", ORANGE), _node("end", 50, 200, "end", GREY)],
         "edges": [_p("X", "H", "W, b"), _p("H", "Y", "V, c"), _o("Y", "D2", "- truth"), _o("D2", "D1", "times V"), _o("D1", "end", "")]}
CELL = lambda v, hi=False: {"value": abs(v) / 12, "label": str(v), "highlight": hi}
OUTER = {"rows": 2, "cols": 2, "showLabels": True, "colorScale": {"min": 0, "max": 1, "startColor": "#ffffff", "endColor": "#F1D6FF"}, "cells": [[CELL(-12, True), CELL(-6)], [CELL(4), CELL(2)]]}
chapter = {
    "id": "nn-backprop-matrices",
    "slug": "07-backpropagation-with-matrices",
    "title": "Backpropagation with Matrices",
    "glossary": [
        {"term": "blame table", "definition": "The slopes of the loss with respect to all the scores of a layer: one row per example, one column per neuron. In books, it's usually called delta."},
        {"term": "batch", "definition": "Several examples that go through the network together, one per row."},
        {"term": "shape", "definition": "How many rows and columns a table has. The slopes of a table always have the same shape as the table itself."},
        {"term": "message", "definition": "What a layer passes back to the layer before it: its blame table times its weights."},
        {"term": "outer product", "definition": "A multiplication table of two lists: every number of the first one times every number of the second one."},
        {"term": "broadcasting", "definition": "NumPy stretches a smaller table automatically, so that it fits a larger one. Handy, and a frequent source of silent mistakes."},
    ],
    "stages": {
        "understand": {"blocks": [
            {"id": "u-story", "type": "story", "title": "Fifty Evenings, One Walk",
             "content": "Meena likes her new habit. Every evening, she walks back through the stall and tells everybody what to change. It takes five minutes.\n\nThen the festival comes, and there's no time for it. After fifty evenings, she has a pile of fifty slips on the table. \"Fifty walks of five minutes each,\" she sighs. \"I'll be here until midnight.\"\n\nThe niece takes a large sheet of paper. \"One *row* per evening,\" she says, \"and one *column* per helper.\" She writes down all the mistakes, one below the other. Then she looks at the sheet. \"You do the same thing in every row, don't you? Times three for the first helper, times minus one for the second. Then do it for the whole column at once!\"\n\nMeena walks through the stall once, with the sheet in her hand. To each helper, she only says *one* number at the end: the mean of all his fifty corrections.\n\nIt takes six minutes.\n\n\"The calculation hasn't become smaller,\" says the niece. \"But you only have to *walk* once.\"\n\nThis is exactly how a computer learns. In this chapter, the nine little calculations from yesterday become **two short lines**, and they work for a network of any size."},
            {"id": "u-map", "type": "callout", "data": {"variant": "key-idea", "label": "From numbers to tables",
             "body": "There's *no new idea* in this chapter. Everything is as in C1.6, only written in a way that a computer loves. Five parts:\n\n1. **The way there, as tables:** one row per example.\n2. **The way back, as tables:** two lines for one layer, checked with yesterday's numbers.\n3. **Shapes as a compass:** how to find every formula again without learning it by heart.\n4. **Any number of layers:** one loop, and softmax at the end.\n5. **What does it cost?** And the mistakes that no error message shows.\n\nYou need matrix multiplication (A1.2) and C1.6. A good place for a break is after part 3."}},
            {"id": "u-forward", "type": "callout", "data": {"variant": "definition", "label": "Part 1: The way there, as tables",
             "body": "A **[[batch]]** of $n$ examples is a table $X$: one *row* per example, one *column* per input. A layer calculates all the scores at once (C1.2):\n\n$$Z = X W^\\top + \\mathbf{b}, \\qquad H = f(Z).$$\n\nOur convention, to remember for the rest of the chapter:\n\n- In $X$, $Z$, $H$: **rows are examples**, columns are inputs or neurons.\n- In $W$: **rows are neurons**, columns are what they listen to.\n\nThe $\\top$ turns the weight table on its side (rows become columns), so that the numbers meet that belong together."}},
            {"id": "u-we-forward", "type": "worked-example", "title": "Yesterday's two evenings, at the same time",
             "data": [
                 {"label": "The table of the evenings", "content": "$X = \\begin{pmatrix} 2 & 1 \\\\ 0 & 2 \\end{pmatrix}$. First row: cold 2, market 1. Second row: cold 0, market 2."},
                 {"label": "Times the weights", "content": "$X W^\\top = \\begin{pmatrix} 2 & 1 \\\\ 0 & 2 \\end{pmatrix}\\begin{pmatrix} 1 & 2 \\\\ 1 & -1 \\end{pmatrix} = \\begin{pmatrix} 3 & 3 \\\\ 2 & -2 \\end{pmatrix}$."},
                 {"label": "Plus the biases", "content": "$-1$ and $-1$: $\\;Z = \\begin{pmatrix} 2 & 2 \\\\ 1 & -3 \\end{pmatrix}$."},
                 {"label": "The bend", "content": "$H = \\begin{pmatrix} 2 & 2 \\\\ 1 & 0 \\end{pmatrix}$. The second helper was silent on the second evening."},
                 {"label": "The output layer", "content": "Weights $(3, -1)$, bias $4$: $\\;Y = \\begin{pmatrix} 6 - 2 + 4 \\\\ 3 - 0 + 4 \\end{pmatrix} = \\begin{pmatrix} 8 \\\\ 7 \\end{pmatrix}$."}],
             "meta": {"insight": "Compare with C1.6: the same numbers, 8 and 7. Each row is one evening, and the rows never mix on the way there."}},
            {"id": "u-blame", "type": "callout", "data": {"variant": "definition", "label": "Part 2: The blame becomes a table, too",
             "body": "Every neuron has a blame for every example. So the **[[blame table]]** $\\Delta$ of a layer looks exactly like its scores $Z$: one row per example, one column per neuron.\n\nWith $\\Delta$, the whole way back through one layer is short. Here, $H_{\\text{in}}$ is what came *into* the layer:\n\n$$\\frac{\\partial L}{\\partial W} = \\Delta^\\top H_{\\text{in}}, \\qquad \\frac{\\partial L}{\\partial \\mathbf{b}} = \\text{column sums of } \\Delta, \\qquad M = \\Delta\\, W.$$\n\n$M$ is the **[[message]]** for the layer before. That layer sends it through its own gates, and this gives its blame table:\n\n$$\\Delta_{\\text{before}} = M \\odot f'(Z).$$\n\nThe sign $\\odot$ means: number by number, *no* matrix multiplication. That's all of backpropagation. Now let's see whether it's true."}},
            {"id": "u-we-output", "type": "worked-example", "title": "The output layer, for both evenings",
             "data": [
                 {"label": "Blame", "content": "Prediction minus truth: $\\Delta_2 = \\begin{pmatrix} 8 \\\\ 7 \\end{pmatrix} - \\begin{pmatrix} 10 \\\\ 5 \\end{pmatrix} = \\begin{pmatrix} -2 \\\\ 2 \\end{pmatrix}$."},
                 {"label": "Slopes of the weights", "content": "$\\Delta_2^\\top H = \\begin{pmatrix} -2 & 2 \\end{pmatrix}\\begin{pmatrix} 2 & 2 \\\\ 1 & 0 \\end{pmatrix} = \\begin{pmatrix} -2 & -4 \\end{pmatrix}$."},
                 {"label": "Where's the mean?", "content": "This is the *sum* of the two evenings. Divided by 2: $(-1, -2)$."},
                 {"label": "Slope of the bias", "content": "$\\frac{-2 + 2}{2} = 0$."},
                 {"label": "Compare with C1.6", "content": "There, we calculated the mean of both evenings by hand: $-1$, $-2$ and $0$ ✓."}],
             "meta": {"insight": "The matrix multiplication does two things in one go: *blame times input*, and *adding up over all the evenings*. That's why the number of evenings disappears from the result."}},
            {"id": "u-we-message", "type": "worked-example", "title": "The message and the gates",
             "data": [
                 {"label": "Message", "content": "$M = \\Delta_2 V = \\begin{pmatrix} -2 \\\\ 2 \\end{pmatrix}\\begin{pmatrix} 3 & -1 \\end{pmatrix} = \\begin{pmatrix} -6 & 2 \\\\ 6 & -2 \\end{pmatrix}$."},
                 {"label": "Which gates were open?", "content": "Look at $Z = \\begin{pmatrix} 2 & 2 \\\\ 1 & -3 \\end{pmatrix}$. Three were open, one was shut: $\\begin{pmatrix} 1 & 1 \\\\ 1 & 0 \\end{pmatrix}$."},
                 {"label": "Number by number", "content": "$\\Delta_1 = \\begin{pmatrix} -6 & 2 \\\\ 6 & 0 \\end{pmatrix}$."},
                 {"label": "Read the table", "content": "First row, first evening: $-6$ and $2$. Second row, second evening: $6$ and $0$. Exactly yesterday's blames ✓."}],
             "meta": {"insight": "Here, the example dimension is still there: each evening has its own blame. It only disappears when we calculate the slopes of the weights."}},
            {"id": "u-we-first", "type": "worked-example", "title": "The first layer: six slopes with one multiplication",
             "data": [
                 {"label": "Turn the blame table", "content": "$\\Delta_1^\\top = \\begin{pmatrix} -6 & 6 \\\\ 2 & 0 \\end{pmatrix}$. Now each *row* belongs to a helper."},
                 {"label": "Times what came in", "content": "$\\Delta_1^\\top X = \\begin{pmatrix} -6 & 6 \\\\ 2 & 0 \\end{pmatrix}\\begin{pmatrix} 2 & 1 \\\\ 0 & 2 \\end{pmatrix} = \\begin{pmatrix} -12 & 6 \\\\ 4 & 2 \\end{pmatrix}$."},
                 {"label": "The mean", "content": "$\\begin{pmatrix} -6 & 3 \\\\ 2 & 1 \\end{pmatrix}$."},
                 {"label": "The biases", "content": "Column sums of $\\Delta_1$: $(0, 2)$. Mean: $(0, 1)$."},
                 {"label": "Compare with C1.6", "content": "There, we had $-6, 3$ and $0$ for the first helper, and $2, 1$ and $1$ for the second one ✓."}],
             "meta": {"insight": "All nine numbers are right, and we never had to think about a single evening or a single helper."}},
            {"id": "u-viz-chain", "type": "visualizer", "title": "The round trip: values above, blame below", "data": {"lens": "graph", "visualizerData": CHAIN}},
            {"id": "u-we-inside", "type": "worked-example", "title": "Look inside one single entry",
             "data": [
                 {"label": "Which one?", "content": "The market weight of the first helper: row 1, column 2 of $\\Delta_1^\\top X$."},
                 {"label": "Row times column", "content": "Row 1 of $\\Delta_1^\\top$: the blames of the first helper on all the evenings, $(-6, 6)$. Column 2 of $X$: the market on all the evenings, $(1, 2)$."},
                 {"label": "Multiply and add", "content": "$-6 \\cdot 1 + 6 \\cdot 2 = 6$."},
                 {"label": "In words", "content": "\"On evening 1: blame times market. On evening 2: blame times market. Add it up.\" That's yesterday's rule, for each evening, and then the sum."},
                 {"label": "The general formula", "content": "$\\frac{\\partial L}{\\partial W_{ji}} = \\sum_{\\text{examples } e} \\Delta_{ej} X_{ei}$."}],
             "meta": {"insight": "So the slope is large if the blame and the input are often strong *together*. A weight learns from what coincides."}},
            {"id": "u-viz-mean", "type": "visualizer", "title": "Two evenings pull at the same weight", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": 0.55, "max": 1.9, "label": "market weight of the first helper"}, "y": {"min": -0.5, "max": 8, "label": "loss"},
                "params": [{"name": "w", "min": 0.55, "max": 1.9, "step": 0.01, "value": 1, "label": "the weight"}],
                "functions": [{"expr": "(3*x - 5)^2/2", "label": "evening 1", "color": BLUE, "dashed": True}, {"expr": "(6*x - 4)^2/2", "label": "evening 2", "color": ORANGE, "dashed": True}, {"expr": "((3*x - 5)^2 + (6*x - 4)^2)/4", "label": "mean of both", "color": PURPLE}],
                "points": [{"x": "w", "y": "(3*w - 5)^2/2", "label": "evening 1", "color": BLUE}, {"x": "w", "y": "(6*w - 4)^2/2", "label": "evening 2", "color": ORANGE}, {"x": "w", "y": "((3*w - 5)^2 + (6*w - 4)^2)/4", "label": "mean", "color": PURPLE}],
                "instructions": "At $w = 1$, evening 1 falls with the slope $-6$ (\"more!\"), and evening 2 rises with $12$ (\"less!\"). The mean rises with $3$. Evening 1 would like to have $1.67$, and evening 2 $0.67$. The lowest place of the purple curve is a compromise, at about $0.87$. It lies closer to evening 2, because that one reacts more strongly."}}},
            {"id": "u-prediction-n", "type": "prediction-prompt", "content": "You calculate the slopes with a batch of 10 evenings, and then with the same 10 evenings copied ten times (100 rows). You use the *mean* loss. What happens to the slopes?",
             "data": {"options": ["They're ten times as large", "They stay exactly the same", "They're ten times as small", "They get more accurate"], "answer": "They stay exactly the same.", "explanation": "The sum is ten times as large, but it's divided by a number that's ten times as large. That's the reason for taking the mean: your learning rate doesn't have to change when the batch gets larger. With the *sum*, the steps would be ten times as big."}},
            {"id": "u-shapes", "type": "callout", "data": {"variant": "theorem", "label": "Part 3: Never learn the formulas by heart",
             "body": "Was it $\\Delta^\\top H$ or $H^\\top \\Delta$ or $\\Delta H^\\top$? Nobody can remember this. You don't have to! There's a compass, the **[[shape]]**:\n\n> The slopes of a table have the same shape as the table itself.\n\nOf course: for each weight, there's exactly one slope.\n\nWith this, you can *find* each formula. Write down the shapes of what you have, and put the pieces together so that the right shape comes out. In a matrix product, the inner numbers have to be equal, and they disappear: $(a \\times \\mathbf{n}) \\cdot (\\mathbf{n} \\times b) = (a \\times b)$.\n\nThe batch size $n$ has to disappear when you calculate slopes of weights, and it has to stay in every message.".replace("> The slopes of a table have the same shape as the table itself.", "**The slopes of a table have the same shape as the table itself.**"),
             "proof": "Entry by entry: $Z_{ej} = \\sum_i X_{ei} W_{ji} + b_j$. So $W_{ji}$ influences only column $j$ of $Z$, in every row $e$, each time by $X_{ei}$. The chain rule over all these paths gives $\\frac{\\partial L}{\\partial W_{ji}} = \\sum_e \\Delta_{ej} X_{ei} = (\\Delta^\\top X)_{ji}$. In the same way, $H_{ei}$ influences all the scores of row $e$, by $W_{ji}$ each: $\\frac{\\partial L}{\\partial H_{ei}} = \\sum_j \\Delta_{ej} W_{ji} = (\\Delta W)_{ei}$. And $b_j$ influences column $j$ by 1 in each row: $\\sum_e \\Delta_{ej}$."}},
            {"id": "u-we-compass", "type": "worked-example", "title": "Find the formula with the compass",
             "data": [
                 {"label": "What do we have?", "content": "A network for small images: $64 \\to 32 \\to 10$, with 50 images at once. For the output layer: $\\Delta$ has the shape $50 \\times 10$, $H$ has $50 \\times 32$, and $W$ has $10 \\times 32$."},
                 {"label": "Wanted: slopes of W", "content": "They need the shape $10 \\times 32$. The 50 has to disappear, so it must be in the middle."},
                 {"label": "Try", "content": "$(10 \\times 50) \\cdot (50 \\times 32) = 10 \\times 32$. The first one is $\\Delta$ turned on its side. So: $\\Delta^\\top H$ ✓."},
                 {"label": "Wanted: the message", "content": "It's for the hidden layer, so it needs the shape of $H$: $50 \\times 32$. Now the 10 has to disappear."},
                 {"label": "Try", "content": "$(50 \\times 10) \\cdot (10 \\times 32) = 50 \\times 32$. So: $\\Delta W$, and nothing is turned ✓."},
                 {"label": "Wanted: slopes of b", "content": "10 numbers. From $50 \\times 10$, you get them by adding up all the rows."}],
             "meta": {"insight": "In each case, there was only *one* way to make the shapes fit. The compass doesn't replace understanding, but it finds the transposed sign that you've forgotten."}},
            {"id": "u-viz-back", "type": "visualizer", "title": "50 images on their way back", "data": {"lens": "tensor-shape", "visualizerData": {"steps": [
                {"label": "Blame of the output: 10 classes", "shape": [50, 10]}, {"label": "Message to the hidden layer", "shape": [50, 32]}, {"label": "Slopes of the output weights", "shape": [10, 32]}, {"label": "Slopes of the first weights", "shape": [32, 64]}],
                "instructions": "The first two tables still have 50 rows: every image has its own blame. In the last two, the 50 is gone: the slopes belong to the *weights*, and there's only one set of them, whatever the number of images. Compare their shapes with the weight tables: $10 \\times 32$ and $32 \\times 64$."}}},
            {"id": "u-qc-shape", "type": "quick-check", "data": {"question": "A layer has the blame table $\\Delta$ with the shape $7 \\times 3$ and the weights $W$ with the shape $3 \\times 4$. How many columns does its message $\\Delta W$ have?", "format": "numeric", "answer": "4", "tolerance": 0.001,
             "explanation": "$(7 \\times 3) \\cdot (3 \\times 4) = 7 \\times 4$. The layer before has 4 neurons, and each of the 7 examples gets one message per neuron."}},
            {"id": "u-we-single", "type": "worked-example", "title": "With one single example",
             "data": [
                 {"label": "Only the first evening", "content": "$\\Delta_1 = (-6, 2)$ and $X = (2, 1)$: tables with one row each."},
                 {"label": "Multiply", "content": "$\\Delta_1^\\top X = \\begin{pmatrix} -6 \\\\ 2 \\end{pmatrix}\\begin{pmatrix} 2 & 1 \\end{pmatrix} = \\begin{pmatrix} -12 & -6 \\\\ 4 & 2 \\end{pmatrix}$."},
                 {"label": "A multiplication table!", "content": "Each entry is *blame of the row × input of the column*. This is called an **[[outer product]]**."},
                 {"label": "With many examples", "content": "$\\Delta^\\top X$ is simply the sum of all these little tables, one per example."}],
             "meta": {"insight": "All the rows of such a little table are multiples of each other: a single example can only teach one simple thing (a matrix of rank 1, A1.6). Variety comes from the batch."}},
            {"id": "u-viz-outer", "type": "visualizer", "title": "Evening 1: rows are the helpers (−6 and 2), columns the inputs (2 and 1)", "data": {"lens": "grid", "visualizerData": OUTER}},
            {"id": "u-deep", "type": "callout", "data": {"variant": "key-idea", "label": "Part 4: As many layers as you like",
             "body": "For one layer, you have everything. A deep network is only a *loop*:\n\n**There:** for each layer: scores, bend, and *keep* the result.\n\n**First blame:** at the end, depending on the loss.\n\n**Back:** for each layer, from the last one to the first one:\n\n1. Slopes: $\\Delta^\\top H_{\\text{in}}$, and the column sums.\n2. Message: $M = \\Delta W$.\n3. Through the gates of the layer before: $\\Delta \\leftarrow M \\odot f'(Z)$.\n\nEach layer only needs to know two things: what came in, and the blame that arrives from behind. It doesn't matter to it whether there are 3 or 300 layers. That's why networks can be put together like building blocks, and it's how all the libraries work."}},
            {"id": "u-we-softmax", "type": "worked-example", "title": "The first blame with softmax",
             "data": [
                 {"label": "Two pictures, three classes", "content": "The network says $P = \\begin{pmatrix} 0.7 & 0.2 & 0.1 \\\\ 0.1 & 0.3 & 0.6 \\end{pmatrix}$."},
                 {"label": "The truth as a table", "content": "Picture 1 is class 1, and picture 2 is class 2: $\\begin{pmatrix} 1 & 0 & 0 \\\\ 0 & 1 & 0 \\end{pmatrix}$."},
                 {"label": "Subtract", "content": "$\\Delta = \\begin{pmatrix} -0.3 & 0.2 & 0.1 \\\\ 0.1 & -0.7 & 0.6 \\end{pmatrix}$. (From C1.5: what you said, minus what was right.)"},
                 {"label": "Divide by n, right here", "content": "$\\frac{\\Delta}{2} = \\begin{pmatrix} -0.15 & 0.1 & 0.05 \\\\ 0.05 & -0.35 & 0.3 \\end{pmatrix}$."},
                 {"label": "And from here on?", "content": "Everything as always. The way back doesn't notice which loss stands at the end."}],
             "meta": {"insight": "If you divide the *first* blame by $n$, the mean is already contained in everything that follows. Then you never have to divide again, and you can't forget it in any layer. (Or do it twice.)"}},
            {"id": "u-we-three", "type": "worked-example", "title": "A round trip through three layers, only with shapes",
             "data": [
                 {"label": "The network", "content": "$5 \\to 4 \\to 6 \\to 3$, with 7 examples. Weights: $4 \\times 5$, $6 \\times 4$, $3 \\times 6$."},
                 {"label": "There", "content": "$7 \\times 5 \\;\\to\\; 7 \\times 4 \\;\\to\\; 7 \\times 6 \\;\\to\\; 7 \\times 3$. Keep all four."},
                 {"label": "Layer 3", "content": "$\\Delta_3$: $7 \\times 3$. Slopes: $(3 \\times 7)(7 \\times 6) = 3 \\times 6$ ✓. Message: $(7 \\times 3)(3 \\times 6) = 7 \\times 6$."},
                 {"label": "Layer 2", "content": "$\\Delta_2$: $7 \\times 6$, after the gates. Slopes: $(6 \\times 7)(7 \\times 4) = 6 \\times 4$ ✓. Message: $7 \\times 4$."},
                 {"label": "Layer 1", "content": "$\\Delta_1$: $7 \\times 4$. Slopes: $(4 \\times 7)(7 \\times 5) = 4 \\times 5$ ✓. The message to the *input* isn't needed."}],
             "meta": {"insight": "Try this with your own network on paper before you write any code. It takes two minutes. If the shapes are right on paper, the code usually is, too."}},
            {"id": "u-kept", "type": "callout", "data": {"variant": "note", "label": "What exactly do you have to keep?",
             "body": "For the way back, each layer needs:\n\n- $H_{\\text{in}}$, what came in: for the slopes.\n- Its gates: which scores were positive?\n\nWith ReLU, there's a small trick: a score was positive exactly if the *output* is positive. So it's enough to keep $H$, and to ask later: `H > 0`. With the sigmoid and tanh, the slope can also be calculated from the output ($h(1-h)$ and $1-h^2$). That's why many programs don't store the scores $Z$ at all.\n\n*Predicting* needs none of this. That's why you can run a large model on a computer on which you could never train it."}},
            {"id": "u-cost", "type": "callout", "data": {"variant": "definition", "label": "Part 5: The bill",
             "body": "Nearly all the work is in the matrix multiplications. An $(a \\times b)$ table times a $(b \\times c)$ table needs $a \\cdot b \\cdot c$ multiplications. For a layer with $p$ inputs and $q$ neurons, and a batch of $n$:\n\n- There: $X W^\\top$ needs $n \\cdot p \\cdot q$.\n- Slopes: $\\Delta^\\top H$ needs $q \\cdot n \\cdot p$. The same!\n- Message: $\\Delta W$ needs $n \\cdot q \\cdot p$. The same again! (And the first layer doesn't need it.)\n\nSo there and back together cost **at most three times** as much as only the way there. This holds for a hundred weights and for a hundred billion."}},
            {"id": "u-table-cost", "type": "comparison", "title": "Three networks, and what one step costs (measured in forward passes)", "data": {"headers": ["Network", "Numbers to learn", "Multiplications there", "There and back", "By feeling"], "items": COST}},
            {"id": "u-we-cost", "type": "worked-example", "title": "Check the first row",
             "data": [
                 {"label": "Numbers to learn", "content": "$64 \\cdot 32 + 32 + 32 \\cdot 10 + 10 = 2410$."},
                 {"label": "There", "content": "$50 \\cdot 64 \\cdot 32 + 50 \\cdot 32 \\cdot 10 = 102{,}400 + 16{,}000 = 118{,}400$."},
                 {"label": "Back: slopes", "content": "Again $118{,}400$."},
                 {"label": "Back: message", "content": "Only from the output to the hidden layer: $50 \\cdot 10 \\cdot 32 = 16{,}000$. Together: $134{,}400$."},
                 {"label": "The ratio", "content": "$\\frac{118{,}400 + 134{,}400}{118{,}400} \\approx 2.1$. Feeling all the slopes would cost $2 \\cdot 2410 = 4820$ forward passes."}],
             "meta": {"insight": "In the third row, it's $2.7$ against eleven *million*. If the training takes ten minutes with backpropagation, it would take more than 70 years by feeling."}},
            {"id": "u-viz-cost", "type": "visualizer", "title": "Never more than three", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": 1, "max": 30, "label": "number of equally wide layers"}, "y": {"min": 0, "max": 4, "label": "cost in forward passes"},
                "params": [{"name": "k", "min": 1, "max": 30, "step": 1, "value": 2, "label": "layers"}],
                "functions": [{"expr": "3 - 1/x", "label": "there and back together", "color": PURPLE}, {"expr": "3", "label": "the limit", "color": GREY, "dashed": True}, {"expr": "1", "label": "only there", "color": BLUE}],
                "points": [{"x": "k", "y": "3 - 1/k", "label": "you", "color": ORANGE}],
                "instructions": "With $k$ layers, the way there costs $k$ units, the slopes $k$, and the messages $k - 1$, since the first layer doesn't need to send one. Divided by $k$: $3 - \\frac1k$. With one layer, it's 2, and with 30, nearly 3. Feeling every slope isn't in the picture: it would lie far above your screen, somewhere beyond the clouds."}}},
            {"id": "u-we-memory", "type": "worked-example", "title": "And the memory?",
             "data": [
                 {"label": "The second network", "content": "$784 \\to 256 \\to 128 \\to 10$, with 64 images."},
                 {"label": "Values to keep", "content": "$64 \\cdot (784 + 256 + 128 + 10) = 75{,}392$ numbers."},
                 {"label": "With a double batch", "content": "Twice as many. The number of weights stays the same, but the notes grow with the batch."},
                 {"label": "Out of memory?", "content": "Then make the batch smaller. That's the first thing everybody does, and now you know why it helps."}],
             "meta": {"insight": "If you need a large batch but only have a small memory, calculate the slopes for several small batches, *add them up*, and take one step at the end. Since slopes are sums over the examples, the result is the same (*gradient accumulation*)."}},
            {"id": "u-fast", "type": "callout", "data": {"variant": "note", "label": "Why are tables so much faster?",
             "body": "The number of multiplications is the same as with loops. So why bother?\n\nWith a loop in Python, the computer has to ask for each single number: \"What is this? Can it be multiplied? Where do I put it?\" With a matrix product, it asks *once*, and then millions of numbers rush through a highly optimized program. Several of them are even multiplied at the same time, and the next numbers are already waiting nearby in the memory.\n\nWe've measured it for one small layer (50 images, 64 inputs, 32 neurons): with loops, it took nearly 300 times as long. On a graphics card, which can do thousands of multiplications at once, the difference is larger still.\n\nThat's the second reason why deep learning took off so late: first the algorithm was missing, then the data, and then the hardware."}},
            {"id": "u-we-bug", "type": "worked-example", "title": "The most expensive missing comma",
             "data": [
                 {"label": "Nine evenings", "content": "The predictions have the shape $(9, 1)$: a table with one column. The truth was loaded as a simple list, with the shape $(9,)$."},
                 {"label": "What does NumPy do?", "content": "`Y - truth` should give nine errors. But the shapes don't match exactly, so NumPy stretches both of them (**[[broadcasting]]**) and calculates *every prediction minus every truth*: a table of $9 \\times 9$."},
                 {"label": "Is there an error message?", "content": "No. The mean of 81 numbers is a number as well, and it even gets smaller during the training."},
                 {"label": "What does the network learn?", "content": "Each prediction should fit *all* the truths at once. The best answer is the mean. After 1,000 steps, it says $9.0$ for every evening."},
                 {"label": "And with the right shape?", "content": "$5.0,\\ 11.0,\\ 17.0,\\ 5.1, \\dots$: nearly perfect."}],
             "meta": {"insight": "If a network always gives the same answer, the mean, check the shape of the error first. One line protects you: `assert Y.shape == truth.shape`."}},
            {"id": "u-counter", "type": "counterexample", "title": "Shapes right, everything right?",
             "meta": {"misconception": "If all the shapes fit, my backward pass must be correct. After all, there was only one way to put the pieces together.",
                      "correction": "The compass shows you the direction, but not every mistake. If a layer has as many neurons as inputs, W and its transpose have the same shape, and nobody notices when you mix them up. If you forget the gate, divide by n twice, or use the wrong layer's values with the same size, all the shapes still fit. So test with sizes that are all different (5, 4, 6, 3 and 7 examples), and then compare with felt slopes as in C1.6. Shapes catch the clumsy mistakes. The check catches the sly ones."}},
            {"id": "u-fill", "type": "fill-step", "title": "Your turn: a tiny layer with two examples", "data": {"steps": [
                {"content": "One neuron with two inputs. Its blame table is $\\Delta = \\begin{pmatrix} 1 \\\\ -3 \\end{pmatrix}$, the inputs were $X = \\begin{pmatrix} 2 & 0 \\\\ 1 & 4 \\end{pmatrix}$, and its weights are $W = \\begin{pmatrix} 5 & -2 \\end{pmatrix}$."},
                {"blank": True, "prompt": "The slopes are $\\Delta^\\top X$. The first entry (without dividing) is $\\;?$", "format": "numeric", "answer": "-1"},
                {"blank": True, "prompt": "The second entry is $\\;?$", "format": "numeric", "answer": "-12"},
                {"blank": True, "prompt": "The slope of the bias (without dividing) is $\\;?$", "format": "numeric", "answer": "-2"},
                {"blank": True, "prompt": "The message is $\\Delta W$. Its entry for the second example and the first input is $\\;?$", "format": "numeric", "answer": "-15"}], "explanation": "$1 \\cdot 2 - 3 \\cdot 1 = -1$, $\\;1 \\cdot 0 - 3 \\cdot 4 = -12$, $\\;1 - 3 = -2$, and $-3 \\cdot 5 = -15$."}},
            {"id": "u-table", "type": "comparison", "title": "Everything at a glance: one layer with p inputs and q neurons, n examples", "data": {"headers": ["", "Formula", "Shape", "In words"], "items": [
                ["Scores", "Z = H_in Wᵀ + b", "n × q", "every neuron, every example"], ["Blame", "Δ = M ⊙ f′(Z)", "n × q", "the message, after the gates"], ["Slopes of W", "Δᵀ H_in", "q × p", "blame × input, added over the examples"], ["Slopes of b", "column sums of Δ", "q", "only the blame, added up"], ["Message back", "Δ W", "n × p", "blame × connecting weight"]]}},
            {"id": "u-pitfall-n", "type": "pitfall", "meta": {"misconception": "I divide by n in each layer, because the loss is a mean.",
                "correction": "Then you divide several times! The first layer's blame already contains the $\\frac1n$ if the output's blame does. With 3 layers and 50 examples, the slopes of the first layer would be 2,500 times too small. The loss still falls, only very slowly, because the last layer learns normally. Divide exactly once: either in the very first blame, or at the very end in every slope. We do the first."}},
            {"id": "u-pitfall-other", "type": "pitfall", "meta": {"misconception": "Other books write $\\delta = W^\\top\\delta$ and $\\delta\\, x^\\top$. So one of us must be wrong.",
                "correction": "Both are right. Many books treat *one* example as a *column*. Then the layer is $Wx + b$, the message is $W^\\top\\delta$, and the slopes are $\\delta x^\\top$. Programs put examples into *rows*, and so everything is transposed: $X W^\\top + b$, $\\Delta W$, and $\\Delta^\\top X$. In each case, the slopes have the shape of $W$. Some libraries even store $W$ the other way round. Before you copy a formula, look for one thing: are examples rows or columns there?"}},
            {"id": "u-deeper", "type": "go-deeper", "title": "Jacobians you never build, and layers as building blocks",
             "content": "**What's behind it.** Strictly speaking, the chain rule for vectors multiplies *Jacobian matrices* (A4.5). For a layer that turns 1,000 numbers into 1,000 numbers, that's a table of a million entries, for every example. Nobody builds it. The Jacobian of ReLU, for instance, is a diagonal matrix, so multiplying by it is just *number by number*. Backpropagation only ever needs the product *blame × Jacobian* (a *vector-Jacobian product*), and for each building block, there's a short way to get it directly.\n\n**Building blocks.** That's why libraries define each operation as a pair: `forward` (calculate and keep something) and `backward` (blame in, blame out). Whoever invents a new layer only has to write these two functions. The rest works by itself, for any network, even if it has branches and loops.\n\n**Weights that are used twice.** In convolutional networks and in networks for texts, the same weight table is used at several places. The rule is the same as with a neuron that's heard by two people (C1.6): calculate the slopes at each place, and add them up.\n\n**Slopes per example.** Our formulas give the sum over the batch directly, and the single contributions are never seen. Sometimes you want them, for example to protect private data: there, each example's slope is limited before the sum, and noise is added (*differentially private training*). This costs a lot more memory.\n\n**Why the order matters.** Is $\\Delta W_3 W_2 W_1$ the same, whether you calculate it from the left or from the right? The result, yes. The effort, no: from the left, you always have a thin table with $n$ rows. From the right, you'd multiply large weight tables by each other. Backpropagation is the cheap order. (Finding the best order for an arbitrary chain of matrices is a classic problem in computer science.)",
             "data": {"level": "advanced"}},
            {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
             "content": "**Graphics cards.** They were built for computer games, where millions of points have to be multiplied by the same small matrices. By a happy coincidence, that's exactly what networks need. Today, there are chips that can do practically nothing but matrix multiplication.\n\n**\"CUDA out of memory\".** It's probably the most frequent error message in deep learning. Now you can calculate it: weights, plus slopes, plus the notes of the way there, and these grow with the batch. So: a smaller batch, smaller images, or fewer notes (checkpointing, C1.6).\n\n**Shape comments.** Look into the code of good researchers: at the end of many lines, there's a comment like `# (batch, words, 512)`. This isn't decoration. It's the compass from part 3, written down for the next reader.\n\n**Training on many machines.** Since slopes are sums over examples, you can split a batch among 100 computers. Each one calculates its part, and then all the parts are added up. All the large models are trained like this. It works because of the little word *sum* in $\\sum_e \\Delta_{ej} X_{ei}$.\n\n**The first test in every project.** Give the network random numbers in the right shape and look at what comes out: the right shape? No `nan`? Do all the weights get a slope? This costs a minute and finds a surprising number of mistakes."},
            {"id": "u-summary", "type": "summary", "data": {"points": [
                "With tables, one walk through the network is enough for a whole batch.", "The blame table looks like the scores: one row per example, one column per neuron.", "Slopes of the weights: blame turned, times what came in. Slopes of the biases: the column sums.",
                "Message to the layer before: blame times weights. Then through its gates.", "The slopes of a table have the same shape as the table. With this, you find every formula.", "Divide by the batch size exactly once.",
                "There and back cost at most three forward passes. And check the shapes AND the slopes."],
                "formulas": ["\\frac{\\partial L}{\\partial W} = \\Delta^\\top H_{\\text{in}}", "\\frac{\\partial L}{\\partial \\mathbf{b}} = \\sum_e \\Delta_{e}", "M = \\Delta W", "\\Delta_{\\text{before}} = M \\odot f'(Z)"]}},
        ]},
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Calculate only with shapes", "data": {"code": TRACE_CODE, "trace": TRACE, "predict": [{"atStep": 7, "variable": "first_layer", "answer": "2048"}]}},
                {"id": "r-code-two", "type": "runnable-code", "title": "Both evenings in a few lines", "data": {"code": CODE_TWO, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_TWO}},
                {"id": "r-code-bug", "type": "runnable-code", "title": "The network that always says 9", "data": {"code": CODE_BUG, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_BUG}},
                {"id": "r-code-cost", "type": "runnable-code", "title": "What does one step cost?", "data": {"code": CODE_COST, "editable": True, "packages": [], "expectedOutput": OUT_COST}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw", "data": {"mode": "math", "lines": ["A layer has 3 neurons and 4 inputs, and the batch has 7 examples.", "Its blame table $\\Delta$ has the shape $7 \\times 3$, and the inputs $H$ have the shape $7 \\times 4$.", "The slopes of $W$ are $H^\\top \\Delta$, with the shape $4 \\times 3$.", "So we can subtract them from $W$, which has the shape $3 \\times 4$."],
                    "errorLine": 2, "explanation": "The numbers are right, but the table is turned: we need $\\Delta^\\top H$ with the shape $3 \\times 4$. The compass shows it at once: slopes have the same shape as the weights."}},
                {"id": "r-matching", "type": "matching", "title": "Match the task to the formula", "data": {
                    "left": ["All the scores of a layer", "Slopes of the weights", "Slopes of the biases", "Message to the layer before", "Blame of the layer before"],
                    "right": ["$H W^\\top + \\mathbf{b}$", "$\\Delta^\\top H$", "column sums of $\\Delta$", "$\\Delta W$", "$M \\odot f'(Z)$"], "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]], "explanation": "If you're unsure, write down the shapes. Only one combination fits."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall", "data": {"shuffle": True, "cards": [
                    {"front": "Which shape does a blame table have?", "back": "The same as the scores: examples × neurons."}, {"front": "Which shape do the slopes of W have?", "back": "The same as W."},
                    {"front": "Where does the batch size disappear?", "back": "In $\\Delta^\\top H$: it's in the middle, so it's added up."}, {"front": "What does $\\odot$ mean?", "back": "Number by number. No matrix multiplication."},
                    {"front": "How often do you divide by n?", "back": "Exactly once, best in the first blame."}, {"front": "There and back, in forward passes?", "back": "At most three."},
                    {"front": "What grows with the batch size: the weights or the notes?", "back": "Only the notes (the kept values)."}, {"front": "The network always predicts the mean. First suspicion?", "back": "A shape like $(n,)$ against $(n, 1)$."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back", "data": {"prompt": "In 3–5 sentences, explain why the product $\\Delta^\\top X$ gives the slopes of a whole weight table for a whole batch, and why its shape must be the shape of $W$.", "minChars": 100,
                    "modelAnswer": "For one example, the slope of a weight is the blame of its neuron times the input that came through this weight. For a batch, these products are added up over all the examples. That's just what a matrix product does: a row of the turned blame table contains the blames of one neuron for all the examples, and a column of X contains one input for all the examples. So the entry in row j and column i belongs to the weight from input i to neuron j. Since every weight has exactly one slope, the result must have the same shape as W.",
                    "rubric": ["For one example: blame times input", "The matrix product adds up over the examples", "One slope per weight, so the same shape"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator", "instruction": "A layer with two neurons and two inputs: $W = \\begin{pmatrix} 1 & 2 \\\\ 0 & -1 \\end{pmatrix}$. For three examples, $\\Delta = \\begin{pmatrix} 1 & 0 \\\\ 2 & -1 \\\\ 0 & 3 \\end{pmatrix}$ and $H_{\\text{in}} = \\begin{pmatrix} 1 & 2 \\\\ 0 & 1 \\\\ 3 & 0 \\end{pmatrix}$. Calculate the slopes of $W$ and $\\mathbf{b}$ (as sums) and the message.",
                 "solution": "**Slopes of W:** $\\Delta^\\top H_{\\text{in}} = \\begin{pmatrix} 1 & 2 & 0 \\\\ 0 & -1 & 3 \\end{pmatrix}\\begin{pmatrix} 1 & 2 \\\\ 0 & 1 \\\\ 3 & 0 \\end{pmatrix}$.\n\nRow 1: $1 + 0 + 0 = 1$ and $2 + 2 + 0 = 4$. Row 2: $0 + 0 + 9 = 9$ and $0 - 1 + 0 = -1$. So $\\begin{pmatrix} 1 & 4 \\\\ 9 & -1 \\end{pmatrix}$, the same shape as $W$ ✓.\n\n**Slopes of b:** the column sums: $(3, 2)$.\n\n**Message:** $\\Delta W = \\begin{pmatrix} 1 & 2 \\\\ 2 & 5 \\\\ 0 & -3 \\end{pmatrix}$. For example, row 2: $2 \\cdot 1 + (-1) \\cdot 0 = 2$ and $2 \\cdot 2 + (-1)(-1) = 5$. Three rows, because each example keeps its own message ✓."},
                {"id": "r-p2", "iconName": "calculator", "instruction": "A network has the sizes $20 \\to 15 \\to 8 \\to 1$ and is trained with batches of 32. Write down the shapes of all the weight tables, blame tables, slopes and messages. How many multiplications do the way there and the way back need?",
                 "solution": "**Weights:** $15 \\times 20$, $8 \\times 15$, $1 \\times 8$.\n\n**Kept values:** $32 \\times 20$, $32 \\times 15$, $32 \\times 8$, and the output $32 \\times 1$.\n\n**Blame tables** (from back to front): $32 \\times 1$, $32 \\times 8$, $32 \\times 15$.\n\n**Slopes:** the shapes of the weights: $1 \\times 8$, $8 \\times 15$, $15 \\times 20$.\n\n**Messages:** $32 \\times 8$ and $32 \\times 15$. (The one to the input isn't needed.)\n\n**There:** $32 \\cdot (300 + 120 + 8) = 32 \\cdot 428 = 13{,}696$.\n\n**Back:** slopes again $13{,}696$, and messages $32 \\cdot (120 + 8) = 4{,}096$. Together $17{,}792$.\n\nThere and back: $31{,}488$, so about $2.3$ forward passes."},
                {"id": "r-p3", "iconName": "help", "instruction": "Three colleagues complain about their networks. (a) \"It always predicts 9.0, whatever I put in.\" (b) \"Since I doubled the batch size, the training explodes.\" (c) \"The last layer learns well, the first ones nearly not at all, although I use ReLU and only three layers.\" Which mistake in the matrix code do you suspect in each case?",
                 "solution": "**(a)** The shape mistake: predictions $(n, 1)$ minus truth $(n,)$ gives a table of $n \\times n$. The network learns the mean. Test: print the shape of the error. (Other possibilities: all the hidden neurons are dead, C1.3.)\n\n**(b)** He uses the *sum* of the slopes instead of the mean. With twice as many examples, the steps are twice as large, and that was too much for the learning rate. Remedy: divide the first blame by $n$.\n\n**(c)** He probably divides by $n$ in *every* layer. The last layer is right, the one before it is $n$ times too small, and the first one $n^2$ times. Test: compare with felt slopes. If the ratio is exactly $n$ in one layer and $n^2$ in the next one, you've found it."},
                {"id": "r-p4", "iconName": "calculator", "instruction": "Derive the way back for a layer *without* a bias that calculates $Y = H W^\\top$ and has a second loss: a small penalty $\\frac{\\lambda}{2}\\sum_{ji} W_{ji}^2$ for large weights (B2.4). What do the slopes of $W$ look like in total? Does the message to the layer before change?",
                 "solution": "**Slopes from the predictions:** as always, $\\Delta^\\top H$.\n\n**Slopes from the penalty:** each weight only occurs in its own square. The slope of $\\frac{\\lambda}{2}W_{ji}^2$ is $\\lambda W_{ji}$. As a table: $\\lambda W$.\n\n**Together:** $\\frac{\\partial L}{\\partial W} = \\Delta^\\top H + \\lambda W$. Both parts have the shape of $W$ ✓.\n\n**The message** doesn't change: it's still $\\Delta W$. The penalty depends only on the weights, and not on $H$. So the layer before doesn't have to know anything about it.\n\n**What does a step do?** $W \\leftarrow W - \\eta\\Delta^\\top H - \\eta\\lambda W = (1 - \\eta\\lambda)W - \\eta\\Delta^\\top H$. In each step, all the weights first shrink a little. That's why this is called *weight decay* (C2.4)."},
            ],
        },
        "practice": {"tabs": {
            "math": {"questions": [
                {"id": "pm-1", "type": "math-numerical", "question": "A layer has 12 neurons and 30 inputs. The batch has 16 examples. How many entries does its blame table have?", "answer": "192", "tolerance": 0.001, "hint": "Examples × neurons."},
                {"id": "pm-2", "type": "math-numerical", "question": "The same layer: how many entries does the table with the slopes of $W$ have?", "answer": "360", "tolerance": 0.001, "hint": "The same as $W$."},
                {"id": "pm-3", "type": "math-numerical", "question": "The blames of a neuron for three examples are $(1, -2, 4)$, and one of its inputs was $(3, 1, 0)$. What's the slope of this weight, as a sum?", "answer": "1", "tolerance": 0.001, "hint": r"Take the dot product of the neuron's blames across the batch with that input's values across the batch."},
                {"id": "pm-4", "type": "math-numerical", "question": "What's the slope of this neuron's bias, as a *mean*?", "answer": "1", "tolerance": 0.001, "hint": r"Average the neuron's blames across all examples in the batch."},
                {"id": "pm-5", "type": "math-numerical", "question": "An example has the blames $(2, -1)$ in a layer. The weights from one hidden neuron to these two neurons are $4$ and $3$. Which message does the hidden neuron get?", "answer": "5", "tolerance": 0.001, "hint": r"Sum `downstream_blame × connecting_weight` across the two receiving neurons."},
                {"id": "pm-6", "type": "math-numerical", "question": "How many multiplications does the way there need for a layer with 100 inputs, 50 neurons and 20 examples?", "answer": "100000", "tolerance": 0.001, "hint": r"Matrix multiplication `(B, n_in) @ (n_in, n_out)` performs $B \cdot n_{\text{in}} \cdot n_{\text{out}}$ multiplications."},
                {"id": "pm-7", "type": "math-numerical", "question": "You divide by $n = 10$ in the first blame and, by mistake, again in each of the three layers. By which factor is the *last* layer's slope too small?", "answer": "10", "tolerance": 0.001, "hint": "It's divided once too often there."},
                {"id": "pm-8", "type": "math-numerical", "question": "NumPy calculates an array of the shape $(12, 1)$ minus one of the shape $(12,)$. How many entries does the result have?", "answer": "144", "tolerance": 0.001, "hint": "Everything against everything."},
                {"id": "pm-9", "type": "math-numerical", "question": "A network $50 \\to 20 \\to 5$ runs with a batch of 8. How many values are kept, inputs and outputs included?", "answer": "600", "tolerance": 0.001, "hint": r"Sum the neuron counts across every layer (including input and output), then multiply by the batch size."},
            ]},
            "coding": {"questions": [
                {"id": "pc-1", "type": "code-completion", "instruction": "Write `layer_slopes(D, H)`: the slopes of the weights *and* of the biases of one layer (as sums). Return the pair `(dW, db)`.",
                 "initialCode": "import numpy as np\n\ndef layer_slopes(D, H):\n    # TODO\n    pass\n\nresult = layer_slopes(np.array([[-6, 2], [6, 0]]), np.array([[2, 1], [0, 2]]))\nif result is not None:\n    print(result[0].tolist(), result[1].tolist())",
                 "solution": "import numpy as np\n\ndef layer_slopes(D, H):\n    return D.T @ H, D.sum(axis=0)\n\nresult = layer_slopes(np.array([[-6, 2], [6, 0]]), np.array([[2, 1], [0, 2]]))\nif result is not None:\n    print(result[0].tolist(), result[1].tolist())", "expected": "[[-12, 6], [4, 2]] [0, 2]",
                 "tests": "import numpy as np\n_r = layer_slopes(np.array([[-6, 2], [6, 0]]), np.array([[2, 1], [0, 2]]))\nassert _r is not None, 'nothing is returned yet'\nassert np.array_equal(_r[0], [[-12, 6], [4, 2]]) and np.array_equal(_r[1], [0, 2])\n_r = layer_slopes(np.ones((7, 3)), np.ones((7, 4)))\nassert _r[0].shape == (3, 4) and _r[1].shape == (3,), 'one row per neuron, and one bias slope per neuron'\nassert np.all(_r[0] == 7)", "hints": ["The number of examples has to be in the middle of the product.", "For the biases: add up over the rows, so `axis=0`."]},
                {"id": "pc-2", "type": "code-completion", "instruction": "Write `pass_back(D, W, H_before)`: the blame table of the ReLU layer *before*. `D` is the blame of the current layer, `W` its weights, and `H_before` the output of the layer before (after the bend).",
                 "initialCode": "import numpy as np\n\ndef pass_back(D, W, H_before):\n    # TODO\n    pass\n\nresult = pass_back(np.array([[-2], [2]]), np.array([[3, -1]]), np.array([[2, 2], [1, 0]]))\nif result is not None:\n    print(result.tolist())",
                 "solution": "import numpy as np\n\ndef pass_back(D, W, H_before):\n    return (D @ W) * (H_before > 0)\n\nresult = pass_back(np.array([[-2], [2]]), np.array([[3, -1]]), np.array([[2, 2], [1, 0]]))\nif result is not None:\n    print(result.tolist())", "expected": "[[-6, 2], [6, 0]]",
                 "tests": "import numpy as np\n_r = pass_back(np.array([[-2], [2]]), np.array([[3, -1]]), np.array([[2, 2], [1, 0]]))\nassert _r is not None, 'nothing is returned yet'\nassert np.array_equal(_r, [[-6, 2], [6, 0]]), 'the gate is 1 or 0. Do not multiply by the value itself'\nassert pass_back(np.ones((7, 3)), np.ones((3, 4)), np.ones((7, 4))).shape == (7, 4)\nassert np.array_equal(pass_back(np.array([[1, 2]]), np.array([[1, 0, 5], [0, 1, 5]]), np.array([[9.0, 0.5, 0]])), [[1, 2, 0]])", "hints": ["Two steps: the message `D @ W`, and then the gate.", "With ReLU, the gate was open exactly where the output is larger than 0."]},
                {"id": "pc-3", "type": "code-completion", "instruction": "Write `cost(sizes, batch)`: the multiplications for the way there and for the way back, as a pair. The way back needs the slopes of every layer, and a message for every layer except the first one.",
                 "initialCode": "def cost(sizes, batch):\n    # TODO\n    pass\n\nprint(cost([64, 32, 10], 50))",
                 "solution": "def cost(sizes, batch):\n    layers = [a * b for a, b in zip(sizes, sizes[1:])]\n    there = batch * sum(layers)\n    return there, there + batch * sum(layers[1:])\n\nprint(cost([64, 32, 10], 50))", "expected": "(118400, 134400)",
                 "tests": "assert cost([2, 3], 1) is not None, 'nothing is returned yet'\nassert cost([64, 32, 10], 50) == (118400, 134400)\nassert cost([7, 3], 2) == (42, 42), 'with a single layer, no message is needed'\nassert cost([20, 15, 8, 1], 32) == (13696, 17792)", "hints": ["Each layer costs `batch * inputs * neurons` on the way there, and the same again for its slopes.", "The messages cost the same, but leave out the first layer."]},
            ]},
            "concept": {"questions": [
                {"id": "pcon-1", "question": "Why does the batch size not occur in the shape of the slopes of $W$?", "options": ["Because only the first example counts", "Because it's divided away", "Because the matrix product adds up over all the examples, and there's only one set of weights", "Because each example gets its own weights"], "correctAnswer": 2, "explanation": "Dividing by $n$ changes the values, but not the shape. The shape comes from the product."},
                {"id": "pcon-2", "question": "You run out of memory during training, but predicting works well. Why?", "options": ["For the way back, the values of all the layers have to be kept, and they grow with the batch", "The weights get larger during the training", "The loss needs a lot of memory", "Python never frees any memory"], "correctAnswer": 0, "explanation": "When predicting, you can forget each layer's values as soon as the next one has been calculated."},
                {"id": "pcon-3", "question": "All the shapes in your backward pass fit. What do you do next?", "options": ["Nothing, it's finished", "Make the network larger", "Transpose all the tables to be on the safe side", "Compare the slopes with felt ones on a small network"], "correctAnswer": 3, "explanation": "A forgotten gate or a factor $n$ too many doesn't change any shape."},
            ]},
        }},
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory", "question": "Which statements are true? (Rows are examples in all the tables of values.) Select all.", "options": ["The blame table of a layer has the same shape as its scores", "The slopes of the biases are the row sums of the blame table", "The message to the layer before is blame times weights", "You should divide by the batch size in each layer", "The slopes of W have the same shape as W"], "correctAnswer": [0, 2, 4], "explanation": "The biases need the *column* sums (one per neuron), and you divide exactly once."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical", "question": "The blame table has the shape $50 \\times 10$, and the values that came in have $50 \\times 32$. How many entries does the table with the slopes of the weights have?", "correctAnswer": "320", "tolerance": 0.001, "explanation": "$(10 \\times 50)(50 \\times 32) = 10 \\times 32$, so 320."},
            {"id": "q3", "type": "true-false", "dimension": "Theory", "question": "With matrices, backpropagation needs far fewer multiplications than with loops, and that's why it's faster.", "options": ["True", "False"], "correctAnswer": 1, "explanation": "False: the number is the same. It's faster because the computer can work through the numbers in one go, many at a time."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical", "question": "The blames of a neuron for two examples are $(-6, 6)$, and one of its inputs was $(1, 2)$. What's the slope of this weight for the *mean* loss?", "correctAnswer": "3", "tolerance": 0.001, "explanation": "$\\frac{-6 \\cdot 1 + 6 \\cdot 2}{2} = 3$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition", "question": "How can you quickly find out whether it's $\\Delta W$ or $\\Delta W^\\top$?", "options": ["Try both, and take the one with the smaller loss", "It doesn't matter", "Always transpose the second table", "Write down the shapes: the message must have the shape of the values that came in"], "correctAnswer": 3, "explanation": "$(n \\times q)(q \\times p) = n \\times p$. Only one version fits, unless the layer is square."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical", "question": "A layer has 20 inputs and 5 neurons. How many multiplications does the way there need for a batch of 10?", "correctAnswer": "1000", "tolerance": 0.001, "explanation": "$10 \\cdot 20 \\cdot 5 = 1000$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding", "question": "This hidden layer learns, but the felt slopes don't match. What's wrong?", "code": "D2 = (P - Y) / n\nD1 = D2 @ W2\ndW2 = D2.T @ H1\ndW1 = D1.T @ X",
             "options": ["`D2` must not be divided by `n`", "The gate is missing: `D1` must be multiplied by `(H1 > 0)`", "`dW2` must be `H1.T @ D2`", "`X` and `H1` are mixed up"], "correctAnswer": 1, "explanation": "`D2 @ W2` is only the message. Without the gate, silent neurons get blame, too. All the shapes fit nevertheless!"},
            {"id": "q8", "type": "interpretation", "dimension": "Practical", "question": "A network for prices always predicts the same number: the mean of all the prices. The error table has the shape $(64, 64)$ with a batch of 64. What does that tell you?", "options": ["The network is too small", "The learning rate is too small", "Every prediction was compared with every price: the shapes $(64, 1)$ and $(64,)$ were mixed", "The data is too difficult"], "correctAnswer": 2, "explanation": "The error should have 64 entries, and not 4,096."},
            {"id": "q9", "type": "ordering", "dimension": "Practical", "question": "Order the steps on the way back through one hidden layer.", "items": ["Multiply number by number with the slope of the bend: that's its blame table", "Receive the blame table of the layer after it", "Blame turned, times what came in: the slopes of its weights", "Multiply this by the weights of the layer after it: the message"], "correctAnswer": [1, 3, 0, 2], "explanation": "Message, gate, slopes. Then it goes on to the layer before."},
            {"id": "q10", "type": "interview", "dimension": "Intuition", "question": "An interviewer asks: *\"Write down the backward pass of a dense layer for a batch. What are the shapes, and what does it cost?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["With Δ of the shape (n, neurons) and inputs H of the shape (n, inputs): the slopes of W are ΔᵀH, those of b are the column sums of Δ, and the message is ΔW, then times f′ of the layer before",
                               "Slopes have the same shape as their weights; the batch dimension disappears in the slopes and stays in the messages",
                               "Slopes and message each cost as much as the forward pass, so everything together costs at most three forward passes; the activations must be kept in memory"], "explanation": "Formula, shapes, cost. Bonus point: say where you divide by n."},
        ]},
        "apply": {
            "instruction": "**Backpropagation for a network of any depth, in about fifteen lines.**\n\n1. `forward`: the way there. Keep everything!\n2. `layer_back`: one single layer on the way back: two slopes and a message. Three expressions, nothing more. Test it with the two evenings.\n3. `backward`: put them together in a loop, from back to front. The first blame (softmax with cross-entropy) is given.\n\n`numeric` is given, too, and the tests use it for networks with 1 to 5 layers. If something doesn't match, print the comparison layer by layer: the *last* layer that's wrong shows you the place, because the mistake travels from there to the front.\n\nThis is the engine for the next chapter. There, it will learn to read handwritten digits.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "There, with notes", "description": "All the values, layer by layer.", "tests": M1_TESTS},
                {"id": "m2", "title": "One layer back", "description": "Slopes, bias slopes, message.", "tests": M2_TESTS},
                {"id": "m3", "title": "Any depth", "description": "One loop, checked with tiny steps.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], (_q["id"], run(_q["solution"]))

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
