"""
Generates C1.8 "Training a Network" (topics as in Géron Ch. 10-11 and Goodfellow Ch. 8.1, written in our own words).

Run from the repo root:
    python3 scripts/content/neural-networks/c1_8_training.py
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
OUT = os.path.join(ROOT, "src", "content", "modules", "neural-networks", "chapters", "08-training-a-network.json")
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
# The network from C1.7, and real experiments (digits: 8 x 8 pixels, 1,078 for training, 719 for testing)
# ---------------------------------------------------------------------------
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def fwd(X, net):
    k = [X]
    for i, (W, b) in enumerate(net):
        Z = k[-1] @ W.T + b
        k.append(Z if i == len(net) - 1 else np.maximum(0, Z))
    return k


def first(S, y):
    T = S - S.max(1, keepdims=True)
    lp = T - np.log(np.exp(T).sum(1, keepdims=True))
    D = np.exp(lp)
    D[np.arange(len(y)), y] -= 1
    return float(-lp[np.arange(len(y)), y].mean()), D / len(y)


def back(net, X, y):
    k, g = fwd(X, net), []
    D = first(k[-1], y)[1]
    for i in range(len(net) - 1, -1, -1):
        g.append((D.T @ k[i], D.sum(0)))
        D = (D @ net[i][0]) * (k[i] > 0)
    return g[::-1]


def make(sizes, seed):
    r = np.random.default_rng(seed)
    return [(r.normal(size=(b, a)) * (2 / a) ** 0.5, np.zeros(b)) for a, b in zip(sizes, sizes[1:])]


def fit(net, X, y, epochs, size, rate, seed=0, shuffle=True, summed=False, watch=None):
    r = np.random.default_rng(seed)
    for e in range(1, epochs + 1):
        o = r.permutation(len(X)) if shuffle else np.arange(len(X))
        for i in range(0, len(X), size):
            j = o[i:i + size]
            q = rate * (len(j) if summed else 1)
            net = [(W - q * a, b - q * c) for (W, b), (a, c) in zip(net, back(net, X[j], y[j]))]
        if watch:
            watch(e, net)
    return net


acc = lambda net, X, y: 100 * float(np.mean(fwd(X, net)[-1].argmax(1) == y))
loss = lambda net, X, y: first(fwd(X, net)[-1], y)[0]
_XX, _yy = np.array([[0, 0], [0, 1], [1, 0], [1, 1.0]]), np.array([0, 1, 1, 0])
XOR = [[str(h), f"{sum(acc(fit(make([2, h, 2], s), _XX, _yy, 1000, 4, 0.5), _XX, _yy) == 100 for s in range(100))} of 100"] for h in (2, 3, 4, 8, 16)]
print("xor", XOR)
assert [r[1] for r in XOR] == ["22 of 100", "48 of 100", "66 of 100", "95 of 100", "100 of 100"]
_D, _t = load_digits(return_X_y=True)
A, B, C, D = train_test_split(_D / 16, _t, test_size=0.4, random_state=0, stratify=_t)
assert len(A) == 1078 and len(B) == 719 and 33 * 32 + 22 == 1078
NET = [64, 32, 10]


def table(size, rate, epochs):
    rows = []
    for s in range(3):
        o = []
        fit(make(NET, s), A, C, max(epochs), size, rate, s, watch=lambda e, n: o.append(acc(n, B, D)) if e in epochs else None)
        rows.append(o)
    return np.mean(rows, 0)


BATCH = [[str(size) if size < 1078 else "all 1,078", f"{-(-1078 // size):,}"] + [f"{v:.0f}%" for v in table(size, 0.1, (1, 5, 20))] for size in (1, 10, 32, 128, 1078)]
print("batch", BATCH)
assert BATCH[2] == ["32", "34", "54%", "91%", "96%"] and BATCH[4][2:] == ["12%", "14%", "37%"] and BATCH[0][4] == "97%"
RATE = []
for r in (0.001, 0.01, 0.1, 0.5, 2):
    q = [(loss(n, A, C), acc(n, B, D)) for n in (fit(make(NET, s), A, C, 20, 32, r, s) for s in range(3))]
    RATE.append([str(r)] + [f"{np.mean([v[0] for v in q]):.2f}", f"{np.mean([v[1] for v in q]):.0f}%"])
print("rate", RATE)
assert RATE[3][2] == "97%" and RATE[4] == ["2", "2.32", "10%"]
START = loss(make(NET, 0), A, C)
CURVE = []
fit(make(NET, 0), A, C, 40, 32, 0.1, 0, watch=lambda e, n: CURVE.append((e, round(loss(n, A, C), 3), round(loss(n, B, D), 3), round(acc(n, B, D), 1))) if e in (1, 2, 3, 5, 10, 20, 30, 40) else None)
SMALL = []
fit(make([64, 64, 64, 10], 0), A[:100], C[:100], 200, 10, 0.2, 0, watch=lambda e, n: SMALL.append((e, round(loss(n, A[:100], C[:100]), 3), round(loss(n, B, D), 3), round(acc(n, B, D), 1))) if e in (1, 3, 5, 10, 20, 40, 80, 120, 200) else None)
print("start", START, "curve", CURVE, "small", SMALL)
assert round(START, 2) == 2.34 and CURVE[-1][3] == 97.2 and SMALL[4][2] == 0.374 and SMALL[-1][2] == 0.411
_n = fit(make(NET, 0), A, C, 1, 32, 0.1, 0)
_flat = lambda g: np.concatenate([q.ravel() for p in g for q in p])
_F, _r = _flat(back(_n, A, C)), np.random.default_rng(0)
NOISE = {m: float(np.mean([np.linalg.norm(_flat(back(_n, A[j], C[j])) - _F) for j in (_r.choice(len(A), m) for _ in range(300))]) / np.linalg.norm(_F)) for m in (1, 10, 100)}
print("noise", NOISE)
assert [round(v, 1) for v in NOISE.values()] == [8.7, 2.7, 0.9]


def blunder(change=lambda n: n, scale=1, **k):
    return [f"{np.mean([acc(fit(change(make(NET, s)), k.get('X', A) * scale, k.get('y', C), e, 32, 0.1, s, shuffle=k.get('shuffle', True), summed=k.get('summed', False)), B * scale, D) for s in range(3)]):.0f}%" for e in (5, 20)]


_o = np.argsort(C, kind="stable")
with np.errstate(all="ignore"):
    BLUNDERS = [["Everything right"] + blunder(), ["Sorted: first all zeros, then all ones, ..."] + blunder(X=A[_o], y=C[_o], shuffle=False), ["Starting weights ten times too large"] + blunder(lambda n: [(W * 10, b) for W, b in n]),
                ["All the weights start at 0.1"] + blunder(lambda n: [(W * 0 + 0.1, b) for W, b in n]), ["All the weights start at 0"] + blunder(lambda n: [(W * 0, b) for W, b in n]), ["Sum of the slopes instead of the mean"] + blunder(summed=True), ["Pixels from 0 to 255 instead of 0 to 1"] + blunder(scale=255)]
print("blunders", BLUNDERS)
assert BLUNDERS[0][1:] == ["91%", "96%"] and BLUNDERS[1][1:] == ["31%", "81%"] and BLUNDERS[6][1:] == ["10%", "10%"]
_ten = [int(np.flatnonzero(C == k)[0]) for k in range(10)]
TEN = [round(loss(fit(make(NET, 0), A[_ten], C[_ten], e, 10, 0.1), A[_ten], C[_ten]), 2) for e in (20, 50, 100, 200)]
print("ten", TEN)
assert TEN == [1.32, 0.48, 0.13, 0.04]
_n = fit(make(NET, 0), A, C, 40, 32, 0.1, 0)
_w = fwd(B, _n)[-1].argmax(1)
assert int((_w != D).sum()) == 20 and int(((D == 8) & (_w == 1)).sum()) == 5
# by hand: XOR solved, but not yet sure. h1 = max(0, x1 + x2), h2 = max(0, x1 + x2 - 1), scores (0.5, h1 - 2 h2)
_hand = lambda k: [(np.array([[1.0, 1], [1, 1]]), np.array([0.0, -1])), (np.array([[0.0, 0], [1, -2]]) * k, np.array([0.5, 0]) * k)]
assert acc(_hand(1), _XX, _yy) == 100 and round(loss(_hand(1), _XX, _yy), 3) == 0.474 and round(loss(_hand(10), _XX, _yy), 4) == 0.0067
assert round(1 / (1 + math.exp(-0.5)), 3) == 0.622
_zero = [(np.zeros((2, 2)), np.zeros(2)), (np.zeros((2, 2)), np.zeros(2))]
assert not np.any(_flat(back(_zero, _XX, _yy))) and round(loss(_zero, _XX, _yy), 3) == 0.693
IMAGE = _D[3].reshape(8, 8).astype(int).tolist()
assert _t[3] == 3

TRACE_CODE = """images, batch, epochs = 1078, 32, 20
full = images // batch
rest = images - full * batch
steps = full + (1 if rest > 0 else 0)
total = steps * epochs
seen = images * epochs"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {x: (list(q) if isinstance(q, list) else q) for x, q in ns.items() if x != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[3]["vars"]["steps"] == 34 and TRACE[4]["vars"]["total"] == 680
for step, note in zip(TRACE, ["1,078 images, 32 per step, 20 rounds.", "So many full batches fit in.", "These images are left over.", "The rest is one more, smaller batch.", "So often are the weights changed.", "So many images go through the network altogether."]):
    step["note"] = note

CODE_XOR = """import numpy as np
X, y = np.array([[0, 0], [0, 1], [1, 0], [1, 1.0]]), np.array([0, 1, 1, 0])

def train(hidden, seed, steps=1000, rate=0.5):
    rng = np.random.default_rng(seed)
    W, b = rng.normal(size=(hidden, 2)), np.zeros(hidden)
    V, c = rng.normal(size=(2, hidden)) * (2 / hidden) ** 0.5, np.zeros(2)
    for step in range(steps):
        H = np.maximum(0, X @ W.T + b)                          # 1. forwards
        S = H @ V.T + c
        P = np.exp(S - S.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        D2 = (P - np.eye(2)[y]) / 4                             # 2. blame
        D1 = (D2 @ V) * (H > 0)                                 # 3. backwards
        V, c = V - rate * D2.T @ H, c - rate * D2.sum(axis=0)   # 4. step
        W, b = W - rate * D1.T @ X, b - rate * D1.sum(axis=0)
    return (P.argmax(axis=1) == y).sum(), -np.log(P[np.arange(4), y]).mean()

for hidden in (2, 4, 8):
    results = [train(hidden, seed) for seed in range(20)]
    print(f'{hidden} hidden neurons: solved in {sum(r == 4 for r, _ in results)} of 20 starts,',
          'loss from', f'{min(l for _, l in results):.3f} to {max(l for _, l in results):.3f}')"""

CODE_BATCH = """import numpy as np
rng = np.random.default_rng(0)
X = rng.normal(size=(1000, 20))                                  # 1,000 examples, 20 features
truth = rng.normal(size=20)
y = X @ truth + rng.normal(size=1000)

def train(batch, looks=10000, rate=0.02):                        # every run may look at 10,000 examples
    w, order, steps = np.zeros(20), rng.permutation(1000), 0
    for start in range(0, looks, batch):
        i = [order[k % 1000] for k in range(start, start + batch)]
        w -= rate * X[i].T @ (X[i] @ w - y[i]) / batch
        steps += 1
    return steps, np.mean((X @ w - y) ** 2) / 2

print('batch   steps   loss after the same number of looks')
for batch in (1, 10, 100, 1000):
    steps, loss = train(batch)
    print(f'{batch:>5} {steps:>7}   {loss:.3f}')"""

OUT_XOR, OUT_BATCH = run(CODE_XOR), run(CODE_BATCH)
print(OUT_XOR, OUT_BATCH, sep="\n")

APPLY_STARTER = '''import numpy as np

# A network is a list of pairs (W, b), as in C1.7. Forwards and backwards are given now: you've earned it.


def step(net, slopes, rate):
    # TODO: one step downhill for every W and every b. Return a NEW list of pairs.
    pass


def accuracy(net, X, y):
    # TODO: the share of the examples (0 to 1) for which the largest score belongs to the right class
    pass


def batches(n, size, rng):
    # TODO: shuffle the numbers 0 .. n-1 with rng.permutation(n), and cut them into pieces of the given size.
    # Return a list of index arrays. The last piece may be smaller, but nobody is left out!
    pass


def train(net, X, y, epochs, size, rate, rng):
    # TODO: for each epoch: new batches, and for each batch: backward and step.
    # At the end of each epoch, note the loss over ALL the examples. Return the pair (net, list of losses)
    pass


def forward(X, net):
    kept = [X]
    for i, (W, b) in enumerate(net):
        Z = kept[-1] @ W.T + b
        kept.append(Z if i == len(net) - 1 else np.maximum(0, Z))
    return kept


def first_blame(S, y):
    T = S - S.max(axis=1, keepdims=True)
    log_p = T - np.log(np.exp(T).sum(axis=1, keepdims=True))
    D = np.exp(log_p)
    D[np.arange(len(y)), y] -= 1
    return float(-log_p[np.arange(len(y)), y].mean()), D / len(y)


def loss(net, X, y):
    return first_blame(forward(X, net)[-1], y)[0]


def backward(net, X, y):
    kept = forward(X, net)
    D, slopes = first_blame(kept[-1], y)[1], []
    for i in range(len(net) - 1, -1, -1):
        slopes.append((D.T @ kept[i], D.sum(axis=0)))
        D = (D @ net[i][0]) * (kept[i] > 0)
    return slopes[::-1]


def make_net(sizes, seed=0):
    rng = np.random.default_rng(seed)
    return [(rng.normal(size=(b, a)) * (2 / a) ** 0.5, np.zeros(b)) for a, b in zip(sizes, sizes[1:])]


SIGNS = np.array([[c == "#" for c in s] for s in (
    "..#..,..#..,#####,..#..,..#..".replace(",", ""),       # 0: plus
    "#...#,.#.#.,..#..,.#.#.,#...#".replace(",", ""),       # 1: times
    ".###.,#...#,#...#,#...#,.###.".replace(",", ""),       # 2: ring
    "#....,#....,#....,#....,#####".replace(",", ""))], dtype=float)   # 3: corner


def pictures(n, seed, noise=0.5):
    # n noisy pictures with 5 x 5 pixels, and their right classes
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 4, n)
    return SIGNS[y] + rng.normal(0, noise, (n, 25)), y


X, y = np.array([[0, 0], [0, 1], [1, 0], [1, 1.0]]), np.array([0, 1, 1, 0])
result = train(make_net([2, 8, 2]), X, y, 500, 4, 0.5, np.random.default_rng(0))
if result is not None:
    net, losses = result
    print("XOR: loss", [round(losses[e], 3) for e in (0, 9, 99, 499)], " accuracy", accuracy(net, X, y))
    X, y = pictures(200, seed=0)
    new_X, new_y = pictures(500, seed=1)
    net = make_net([25, 12, 4])
    print("pictures, before: loss", round(loss(net, X, y), 2), " accuracy on new ones", accuracy(net, new_X, new_y))
    for epochs in (1, 3, 10, 30):
        net, losses = train(make_net([25, 12, 4]), X, y, epochs, 20, 0.1, np.random.default_rng(0))
        print(f"   after {epochs:>2} epochs: loss {losses[-1]:.3f}, accuracy on new ones {accuracy(net, new_X, new_y):.3f}")
'''
_GIVEN = APPLY_STARTER[APPLY_STARTER.index("def forward"):APPLY_STARTER.index("X, y = np.array([[0, 0]")]
M1_TESTS = """import numpy as np
_net = [(np.array([[1.0, 2], [3, 4]]), np.array([5.0, 6])), (np.array([[1.0, -1]]), np.array([0.0]))]
_old = [(W.copy(), b.copy()) for W, b in _net]
_new = step(_net, [(np.ones((2, 2)), np.array([1.0, -1])), (np.array([[2.0, 0]]), np.array([10.0]))], 0.1)
assert _new is not None, 'step returns nothing yet'
assert len(_new) == 2 and np.allclose(_new[0][0], [[0.9, 1.9], [2.9, 3.9]]) and np.allclose(_new[0][1], [4.9, 6.1])
assert np.allclose(_new[1][0], [[0.8, -1]]) and np.allclose(_new[1][1], [-1])
assert all(np.array_equal(a, c) and np.array_equal(b, d) for (a, b), (c, d) in zip(_net, _old)), 'the old network must stay as it is'
_id = [(np.eye(3), np.zeros(3))]
_a = accuracy(_id, np.array([[1.0, 0, 0], [0, 2, 1], [0, 1, 5], [3, 2, 1]]), np.array([0, 1, 1, 0]))
assert _a is not None, 'accuracy returns nothing yet'
assert np.isclose(_a, 0.75)"""
M2_TESTS = """import numpy as np
_b = batches(10, 4, np.random.default_rng(0))
assert _b is not None, 'batches returns nothing yet'
assert [len(q) for q in _b] == [4, 4, 2], 'the rest forms one more, smaller batch'
assert sorted(int(q) for p in _b for q in p) == list(range(10)), 'every example exactly once'
_rng = np.random.default_rng(1)
_one, _two = [np.concatenate(batches(50, 7, _rng)).tolist() for _ in range(2)]
assert _one != list(range(50)) and _one != _two, 'a new random order each time'
assert [len(q) for q in batches(6, 3, _rng)] == [3, 3], 'no empty batch at the end'"""
M3_TESTS = """import numpy as np
_X, _y = np.array([[0, 0], [0, 1], [1, 0], [1, 1.0]]), np.array([0, 1, 1, 0])
_r = train(make_net([2, 8, 2]), _X, _y, 500, 4, 0.5, np.random.default_rng(0))
assert _r is not None, 'train returns nothing yet'
_net, _l = _r
assert len(_l) == 500 and accuracy(_net, _X, _y) == 1 and _l[-1] < 0.05 < _l[0]
assert np.isclose(_l[-1], loss(_net, _X, _y)), 'the loss at the END of each epoch, over all the examples'
_net, _l = train(make_net([2, 3, 2]), _X, _y, 1, 4, 0.5, np.random.default_rng(0))
_g = step(make_net([2, 3, 2]), backward(make_net([2, 3, 2]), _X, _y), 0.5)
assert np.allclose(_net[0][0], _g[0][0]), 'one epoch with one batch is exactly one step'
_a, _b = make_net([2, 3, 2]), np.random.default_rng(5)
for _i in batches(4, 1, _b):
    _a = step(_a, backward(_a, _X[_i], _y[_i]), 0.5)
assert np.allclose(train(make_net([2, 3, 2]), _X, _y, 1, 1, 0.5, np.random.default_rng(5))[0][1][0], _a[1][0]), 'each step uses only the examples of its own batch'
_X, _y = pictures(200, 0)
_V, _v = pictures(500, 1)
_few, _ = train(make_net([25, 12, 4]), _X, _y, 3, 200, 0.1, np.random.default_rng(0))
_net, _l = train(make_net([25, 12, 4]), _X, _y, 20, 20, 0.1, np.random.default_rng(0))
assert accuracy(_net, _V, _v) > 0.97 and _l[-1] < 0.1
assert accuracy(_few, _V, _v) < 0.9, 'with a batch size of 200, there is only one step per epoch'"""
_sol = _GIVEN + open(os.path.join(HERE, "solutions", "08-training-a-network.apply.py"), encoding="utf-8").read()
for _q in (M1_TESTS, M2_TESTS, M3_TESTS):
    run("import numpy as np\n" + _sol + "\n" + _q)
print(run("import numpy as np\n" + _sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("X, y = np.array([[0, 0]"):]))

DIGIT = {"rows": 8, "cols": 8, "showLabels": True, "colorScale": {"min": 0, "max": 16, "startColor": "#ffffff", "endColor": "#D9A5E8"}, "cells": [[{"value": v, "label": str(v)} for v in row] for row in IMAGE]}
chapter = {
    "id": "nn-train",
    "slug": "08-training-a-network",
    "title": "Training a Network",
    "glossary": [
        {"term": "training loop", "definition": "Forwards, loss, backwards, step, and again from the start, thousands of times."},
        {"term": "epoch", "definition": "One round in which every training example has been seen once."},
        {"term": "mini-batch", "definition": "A small group of examples (often 32 to 256) from which one step is calculated."},
        {"term": "learning rate", "definition": "How far you go in one step. The most important setting of all."},
        {"term": "learning curve", "definition": "The loss (or accuracy) over time, for the training data and for validation data."},
        {"term": "early stopping", "definition": "Keep the weights from the moment when the validation loss was smallest."},
        {"term": "seed", "definition": "The starting number of the random generator. With the same seed, you get the same start again."},
    ],
    "stages": {
        "understand": {"blocks": [
            {"id": "u-story", "type": "story", "title": "Everything at Once",
             "content": "It's quiet at the stall this evening. The niece has laid out all her slips of paper on the big table.\n\n\"Look,\" she says. \"Here, the helpers add up what they see. Here's the bend. Here's the fine for bad predictions. And here's your walk back through the stall.\" She pushes the slips together until they form a circle. \"Now we just have to walk round it. Again and again.\"\n\n\"How often?\" asks Meena.\n\n\"Until it works.\"\n\nThey begin. After the first round, the network says nonsense. After the tenth, too. Meena wants to go home. But around the fiftieth round, something changes: a prediction is *right*. Then another one.\n\n\"Did you just tell it something?\" asks Meena.\n\n\"No,\" says the niece. \"Nobody told it anything. It only corrected itself, a tiny bit each time.\"\n\nMeena looks at the notes for a while. \"So it's like making chai. Nobody can explain to you how it's done. You make it a thousand times, and each time somebody says: *a little less sugar*.\"\n\nToday, all the pieces from C1 come together. At the end, your own network, without any library, will read handwritten digits."},
            {"id": "u-map", "type": "callout", "data": {"variant": "key-idea", "label": "The last chapter of this module",
             "body": "Everything's there: neurons, bends, a loss, backpropagation. Now we switch it on. Five parts:\n\n1. **The loop:** five lines that train every network in the world.\n2. **Small portions:** why we don't look at all the data before each step.\n3. **XOR:** the riddle from C1.1 is solved, though not always.\n4. **Handwritten digits:** a real training run, with real curves.\n5. **When it doesn't work:** six popular blunders, and a plan for finding them.\n\nAll the numbers in this chapter come from the network that you built in C1.7. A good place for a break is after part 3."}},
            {"id": "u-loop", "type": "callout", "data": {"variant": "definition", "label": "Part 1: The loop",
             "body": "The **[[training loop]]** is surprisingly short:\n\n1. Take some examples.\n2. **Forwards:** calculate the predictions (C1.2).\n3. **Loss:** how bad was it (C1.5)?\n4. **Backwards:** all the slopes (C1.7).\n5. **Step:** each weight goes a little downhill: $W \\leftarrow W - \\eta \\cdot \\frac{\\partial L}{\\partial W}$.\n\nAnd then from the beginning. The Greek letter $\\eta$ (eta) is the **[[learning rate]]**.\n\nA small network for digits and a giant language model differ in many things. But both of them run through these five lines."}},
            {"id": "u-viz-loop", "type": "visualizer", "title": "One round. Then again, thousands of times", "data": {"lens": "pipeline", "visualizerData": {"orientation": "horizontal", "steps": [
                {"id": "f", "label": "Forwards", "type": "model", "status": "active", "description": "Predictions for a few examples. Keep all the values."}, {"id": "l", "label": "Loss", "type": "eval", "status": "active", "description": "One number: how bad was it?"}, {"id": "b", "label": "Backwards", "type": "process", "status": "active", "description": "The slope of every single weight."}, {"id": "s", "label": "Step", "type": "transform", "status": "active", "description": "Every weight goes a little downhill. Then on to the next examples."}]}}},
            {"id": "u-we-words", "type": "worked-example", "title": "Steps, batches, epochs",
             "data": [
                 {"label": "The data", "content": "We have 1,078 images for training. For each step, we take 32 of them: a **[[mini-batch]]**."},
                 {"label": "How many steps for all the images?", "content": "$33 \\cdot 32 = 1056$. There are 22 left, and they form a smaller batch. So 34 steps."},
                 {"label": "This is one epoch", "content": "After 34 steps, every image has been seen once. That's an **[[epoch]]**."},
                 {"label": "Twenty epochs", "content": "$20 \\cdot 34 = 680$ steps, and $20 \\cdot 1078 = 21{,}560$ looks at an image."},
                 {"label": "And between the epochs?", "content": "Shuffle! Otherwise the same 32 images always come together, and the network notices patterns that are only in the order."}],
             "meta": {"insight": "When somebody says \"trained for 20 epochs\", also ask about the batch size. 20 epochs can mean 20 steps or 20,000."}},
            {"id": "u-qc-steps", "type": "quick-check", "data": {"question": "You have 1,000 examples and a batch size of 64. How many steps does one epoch have, if the rest forms a smaller batch?", "format": "numeric", "answer": "16", "tolerance": 0.001,
             "explanation": "$15 \\cdot 64 = 960$. The remaining 40 examples form the 16th batch."}},
            {"id": "u-batch", "type": "callout", "data": {"variant": "definition", "label": "Part 2: Why small portions?",
             "body": "The loss is a mean over *all* the examples. So strictly speaking, you'd have to calculate all of them before you know the right direction. Nobody does that. Why?\n\nImagine that you want to know whether the chai is too sweet. You could ask all your 1,000 customers and then change the recipe. Or you ask 30, change it a little, ask the next 30, change it again, and so on. After 1,000 customers, you've improved the recipe over 30 times, instead of once!\n\nThe opinion of 30 people isn't exact. But for a *small* correction, it's good enough. The next 30 will correct the mistake.\n\nThat's the idea of **stochastic gradient descent** (SGD): many quick, slightly wrong steps beat a few slow, exact ones."}},
            {"id": "u-we-noise", "type": "worked-example", "title": "How wrong is a small sample?",
             "data": [
                 {"label": "One evening", "content": "In C1.7, two evenings gave the slopes $-6$ and $12$ for the same weight. The mean was $3$. If you had only seen the first one, you'd have gone in the *wrong direction*."},
                 {"label": "A real network", "content": "We've measured it with the digits: how far are the slopes of a small batch from the slopes of all the images? (Compared with the length of the true slopes.)"},
                 {"label": "One image", "content": "$8.7$ times as far off as the true slopes are long. That's nearly only noise!"},
                 {"label": "Ten images", "content": "$2.7$ times."},
                 {"label": "A hundred images", "content": "$0.9$ times."},
                 {"label": "Do you see the pattern?", "content": "Ten times as many images make the noise only about *three* times smaller: $\\sqrt{10} \\approx 3.2$."}],
             "meta": {"insight": "This is the square-root law from A5.8. The second half of the images costs as much as the first one, but it brings much less. That's why it isn't worth asking everybody before each step."}},
            {"id": "u-viz-noise", "type": "visualizer", "title": "Ten times the work, a third of the noise", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": 1, "max": 128, "label": "images per batch"}, "y": {"min": 0, "max": 9, "label": "noise (1 = as long as the true slopes)"},
                "params": [{"name": "n", "min": 1, "max": 128, "step": 1, "value": 32, "label": "batch size"}],
                "functions": [{"expr": "8.65/sqrt(x)", "label": "the square-root law", "color": PURPLE}, {"expr": "1", "label": "noise as large as the signal", "color": GREY, "dashed": True}],
                "points": [{"x": "n", "y": "8.65/sqrt(n)", "label": "you", "color": ORANGE}, {"x": "10", "y": "2.67", "label": "measured", "color": BLUE}, {"x": "100", "y": "0.86", "label": "measured", "color": BLUE}],
                "instructions": "The blue points were measured with the digits network. From 1 to 20 images, the noise falls steeply. After that, each additional image brings less and less. With 32 images, the noise is still larger than the signal! And nevertheless the training works, because the noise points in a different direction each time, while the signal always points downhill."}}},
            {"id": "u-table-batch", "type": "comparison", "title": "The same number of looks, different portions: accuracy on new digits (rate 0.1)", "data": {"headers": ["Images per step", "Steps per epoch", "after 1 epoch", "5 epochs", "20 epochs"], "items": BATCH}},
            {"id": "u-we-batch", "type": "worked-example", "title": "What the table tells you",
             "data": [
                 {"label": "Read a column", "content": "After one epoch, every network has seen exactly the same images once. With single images, it already gets 88% right. With all of them at once, 12%: that's guessing."},
                 {"label": "Why such a difference?", "content": "1,078 steps against *one*. A single step can't get you far, even if its direction is perfect."},
                 {"label": "So always a batch size of 1?", "content": "No! In our test, 1,078 single steps took about ten times as long on the clock as 108 steps with 10 images. Matrices are only fast if they're large enough (C1.7)."},
                 {"label": "The usual compromise", "content": "32 to 256 images per step. Fast on the hardware, and still many steps."}],
             "meta": {"insight": "This isn't quite fair to the large batches: with less noise, they'd tolerate a larger learning rate. If you make the batch larger, try to raise the rate as well."}},
            {"id": "u-xor", "type": "callout", "data": {"variant": "key-idea", "label": "Part 3: XOR, the riddle from the beginning",
             "body": "In C1.1, a single neuron failed at four little points: $(0,0)$ and $(1,1)$ belong to class 0, and $(0,1)$ and $(1,0)$ to class 1. No straight line separates them. For decades, this example stood for the limits of neural networks.\n\nIn C1.2, you saw that *two* hidden neurons are enough. But there, the weights were given. The exciting question is: does the network find them **by itself**, starting from random numbers?"}},
            {"id": "u-we-solution", "type": "worked-example", "title": "A solution, and why training goes on after it",
             "data": [
                 {"label": "Hidden neurons", "content": "$h_1 = \\max(0, x_1 + x_2)$ and $h_2 = \\max(0, x_1 + x_2 - 1)$."},
                 {"label": "Two scores", "content": "Class 0 always gets $0.5$, and class 1 gets $h_1 - 2h_2$."},
                 {"label": "All four points", "content": "$h_1 - 2h_2$ is $0,\\ 1,\\ 1$, and $2 - 2 = 0$. The larger score wins: class 0, 1, 1, 0. All right!"},
                 {"label": "And the loss?", "content": "The scores are only $0.5$ apart, so the right class gets $\\sigma(0.5) \\approx 0.62$. The loss is $0.474$. The network is right, but unsure."},
                 {"label": "Ten times the output weights", "content": "Now the scores are 5 apart. Still the same answers, but the loss is only $0.0067$."}],
             "meta": {"insight": "The accuracy can't get any better than 100%, but the loss can. So the weights go on growing, and the network becomes surer and surer. That's typical of cross-entropy (C1.5)."}},
            {"id": "u-table-xor", "type": "comparison", "title": "100 random starts each: how often is XOR solved?", "data": {"headers": ["Hidden neurons", "Solved after 1,000 steps"], "items": XOR}},
            {"id": "u-we-stuck", "type": "worked-example", "title": "Two are enough. So why do 78 of 100 fail?",
             "data": [
                 {"label": "They exist, but ...", "content": "Do you remember the universal approximation theorem (C1.4)? Good weights *exist* with 2 neurons. That doesn't mean that you'll find them."},
                 {"label": "Bad luck at the start", "content": "If a neuron happens to be silent for all four points, it's dead (C1.3). Then only one is left, and one isn't enough."},
                 {"label": "What a stuck network looks like", "content": "In many failed runs, the loss stops at $0.347$. That's exactly half of $\\ln 2$: two points are right, and for the other two, the network guesses 50:50."},
                 {"label": "More steps?", "content": "We gave one of them 5,000 steps instead of 1,000. The loss was still $0.347$."},
                 {"label": "What helps", "content": "More neurons: with 16, all 100 starts succeed. Each neuron is another ticket in the lottery."}],
             "meta": {"insight": "Networks are nearly always larger than would be necessary. This isn't wasted: it makes the *search* easier. After the training, you can often throw many of the neurons away."}},
            {"id": "u-viz-xor", "type": "visualizer", "title": "Watch it learn XOR", "data": {"lens": "nn-playground", "visualizerData": {
                "dataset": "xor", "hiddenLayers": [4], "activation": "tanh", "learningRate": 0.1, "editable": ["hiddenLayers", "activation", "learningRate"], "seed": 1,
                "instructions": "Here, each corner is a whole cloud of points. Train, and watch the background: at first, it's a vague mixture, and then the two diagonals suddenly appear. Now try **relu** with 2 neurons, and start again a few times. Sometimes it works, and sometimes one corner stays wrong for ever. After that, take 8."}}},
            {"id": "u-we-zero", "type": "worked-example", "title": "The worst start of all: only zeros",
             "data": [
                 {"label": "Everything is 0", "content": "All the weights and biases. Then all the hidden values and all the scores are 0, too."},
                 {"label": "Predictions", "content": "50:50 for each point. The loss is $\\ln 2 \\approx 0.693$."},
                 {"label": "Blame of the output", "content": "For class 1: $+0.5$ for the two points of class 0, and $-0.5$ for the two others. The sum is 0. So the bias has the slope 0."},
                 {"label": "Output weights", "content": "Blame times hidden value: everything times 0. So 0."},
                 {"label": "First layer", "content": "The message is blame times output weight: 0 again."}],
             "meta": {"insight": "Every single slope is 0. The network stands perfectly still, and will do so for ever. Randomness at the start isn't a nuisance. It's necessary (C1.6: twins)."}},
            {"id": "u-digits", "type": "callout", "data": {"variant": "definition", "label": "Part 4: Now for real: handwritten digits",
             "body": "The data: 1,797 small images of digits that people wrote by hand. Each one has $8 \\times 8$ pixels, with values from 0 (white) to 16 (dark).\n\n- **Input:** 64 numbers per image, divided by 16, so that they lie between 0 and 1.\n- **Hidden:** one layer with 32 ReLU neurons.\n- **Output:** 10 scores, one per digit, with softmax.\n- **Training:** 1,078 images. The other 719 are kept back: the network *never* sees them during training.\n\nThat makes 2,410 numbers to learn. We choose a batch size of 32 and a learning rate of $0.1$. Then we start."}},
            {"id": "u-viz-digit", "type": "visualizer", "title": "What the network sees: 64 numbers (it's a 3)", "data": {"lens": "grid", "visualizerData": DIGIT}},
            {"id": "u-we-run", "type": "worked-example", "title": "The diary of a training run",
             "data": [
                 {"label": "Before the first step", "content": "The loss is $2.34$. Expected: $\\ln 10 \\approx 2.30$. The network knows nothing, and that's as it should be."},
                 {"label": "After 1 epoch (34 steps)", "content": "Loss $1.64$, and 60% of the *new* images are right. Guessing would be 10%."},
                 {"label": "After 5 epochs", "content": "Loss $0.40$, and 91%."},
                 {"label": "After 20 epochs", "content": "Loss $0.12$, and 95%."},
                 {"label": "After 40 epochs", "content": "Loss $0.07$, and 97%. Of 719 new images, only 20 are wrong."},
                 {"label": "Which ones?", "content": "The most frequent mistake: an 8 that's taken for a 1 (5 times). Such images are really hard, even for people."}],
             "meta": {"insight": "All of this takes less than a second on a normal computer. Nobody told the network what a circle or a line is. It only heard \"a little more\" and \"a little less\", 1,360 times."}},
            {"id": "u-viz-curve", "type": "visualizer", "title": "The learning curve of this run", "data": {"lens": "loss", "visualizerData": {"labels": [str(c[0]) for c in CURVE], "trainLoss": [c[1] for c in CURVE], "valLoss": [c[2] for c in CURVE], "xAxisLabel": "Epoch", "yAxisLabel": "Loss"}}},
            {"id": "u-curve", "type": "callout", "data": {"variant": "key-idea", "label": "Learn to read this picture",
             "body": "A **[[learning curve]]** always shows two lines: the loss on the training data, and the loss on data that the network doesn't learn from.\n\n- **Both fall together:** wonderful. Go on.\n- **Both stay high:** the network isn't learning enough. It's too small, the rate is wrong, or there's a mistake in the code.\n- **The training loss falls, the other one rises:** the network starts to memorize (overfitting, B1.3).\n- **Everything jumps up and down:** the rate is too large.\n- **Suddenly `nan`:** overflow (C1.5).\n\nIn our run, both fall, and the gap between them only grows slowly. We could even go on for a while."}},
            {"id": "u-table-rate", "type": "comparison", "title": "The same network after 20 epochs, with different learning rates", "data": {"headers": ["Learning rate", "Training loss", "New images right"], "items": RATE}},
            {"id": "u-we-rate", "type": "worked-example", "title": "The most important setting",
             "data": [
                 {"label": "0.001", "content": "It's on the right path, but far too slow. After 20 epochs, it's still nearly at the beginning."},
                 {"label": "0.01", "content": "79%. With ten times as many epochs, it would get there, too."},
                 {"label": "0.1 and 0.5", "content": "Both are good. There isn't *one* right value, but a whole range."},
                 {"label": "2", "content": "Finished. The first steps were so large that the network was destroyed: now it gives practically every image the same answer, and gets 10%."},
                 {"label": "How do you find it?", "content": "Try values that are about three to ten times apart: 0.001, 0.01, 0.1, 1. A few epochs each are enough. Then take the largest one with which the loss still falls calmly."}],
             "meta": {"insight": "Notice how close paradise and catastrophe are: 0.5 is excellent, and 2 is the end. If you can only try out *one* setting, take this one."}},
            {"id": "u-prediction-small", "type": "prediction-prompt", "content": "Now we give a larger network only 100 images for training, and let it learn for 200 epochs. What will the loss on *new* images look like?",
             "data": {"options": ["It falls all the time, only more slowly", "It falls at first, and later it slowly rises again", "It stays where it was at the start", "It's always the same as the training loss"], "answer": "It falls at first, and later it slowly rises again.", "explanation": "It reaches its lowest value, 0.37, after about 20 epochs, and climbs to 0.41 by the 200th. In the meantime, the training loss goes to nearly 0: the network knows its 100 images by heart."}},
            {"id": "u-viz-small", "type": "visualizer", "title": "Only 100 images: the two lines part", "data": {"lens": "loss", "visualizerData": {"labels": [str(c[0]) for c in SMALL], "trainLoss": [c[1] for c in SMALL], "valLoss": [c[2] for c in SMALL], "xAxisLabel": "Epoch", "yAxisLabel": "Loss"}}},
            {"id": "u-stop", "type": "callout", "data": {"variant": "note", "label": "When do you stop?",
             "body": "The simplest rule is called **[[early stopping]]**:\n\n1. After each epoch, measure the loss on *validation* data (B1.2).\n2. If it's the best one so far, save a copy of the weights.\n3. If it hasn't got any better for, say, 10 epochs, stop, and take the saved copy.\n\nAn honest look at our 100 images: the validation loss rose from $0.37$ to $0.41$, but the accuracy stayed at 89%. The network didn't make more mistakes, it was only *surer* of them. So whether stopping early is worth it depends on what you need: only the right answers, or honest probabilities as well.\n\nAnd as always: if you use the validation data to choose the moment, you need *other* data, the test set, for the final mark."}},
            {"id": "u-debug", "type": "callout", "data": {"variant": "warning", "label": "Part 5: It doesn't work. And now?",
             "body": "A network with a mistake rarely crashes. It just learns badly, and says nothing. So don't guess, but go through a list, from cheap to expensive:\n\n1. **The start:** is the loss about $\\ln K$?\n2. **Look at the data** just before it goes into the network: the right images with the right labels? The range of values?\n3. **Memorize ten examples:** the loss has to go nearly to 0.\n4. **Check the slopes** if you've written the backward pass yourself (C1.6).\n5. **The learning rate:** ten times smaller, ten times larger.\n6. Only then: more layers, more data, other bends.\n\nThe third test is the best one. Whoever can't learn ten images by heart won't understand a thousand."}},
            {"id": "u-we-ten", "type": "worked-example", "title": "The ten-image test",
             "data": [
                 {"label": "The task", "content": "One image of each digit. A batch of 10, a rate of $0.1$, and always the same ten images."},
                 {"label": "At the start", "content": "The loss is about $2.3$, as expected."},
                 {"label": "After 20 steps", "content": "$1.32$."},
                 {"label": "After 50 and 100 steps", "content": "$0.48$, and then $0.13$."},
                 {"label": "After 200 steps", "content": "$0.04$. Passed! The path from the image to the weights and back is free."},
                 {"label": "And if it stops at 2.3?", "content": "Then there's a mistake somewhere, and you've found out after one second instead of after three days."}],
             "meta": {"insight": "Here, overfitting is the *goal*. You don't want to know whether the network is clever, but whether it's plugged in."}},
            {"id": "u-table-blunders", "type": "comparison", "title": "Seven runs with the same network. Accuracy on new images", "data": {"headers": ["What's different?", "after 5 epochs", "after 20 epochs"], "items": BLUNDERS}},
            {"id": "u-we-blunders", "type": "worked-example", "title": "Recognize them by their symptoms",
             "data": [
                 {"label": "Exactly 10%", "content": "The network always gives the same answer. Either nothing moves (all zeros), or the first steps destroyed everything (the sum instead of the mean, raw pixels)."},
                 {"label": "How do you tell these two apart?", "content": "By the loss in the first steps. If it hardly moves at all, nothing gets through. If it shoots up, the step was too large."},
                 {"label": "Learning, but badly", "content": "Sorted data (81%) and weights that are too large (79%). These are the dangerous ones: you could think \"well, the task is just difficult\"."},
                 {"label": "Why is sorting so bad?", "content": "The network sees only zeros, and learns \"everything is a zero\". Then only ones, and it forgets the zeros again. What it saw last, it remembers best."},
                 {"label": "Why the pixels?", "content": "The slope of a weight is blame × input. If the inputs are 255 times as large, so are the slopes, and the learning rate no longer fits."}],
             "meta": {"insight": "None of these runs stopped with an error message. The only alarm bell was the comparison with a run that works. So always write down what a simple, correct version achieves!"}},
            {"id": "u-counter", "type": "counterexample", "title": "The same code, a different result?",
             "meta": {"misconception": "I ran my training twice and got 96.1% and then 95.4%. So there must be a mistake in the code.",
                      "correction": "No, that's normal. The starting weights are random, and so is the order of the batches. Each run ends at a slightly different place. This has two consequences. First: if you want to repeat a run exactly, fix the seed of the random generator. Second, and more important: if a new idea makes your network better by half a percent, this may simply be luck. Run both versions with several seeds, and compare the means. Many \"improvements\" vanish in this way."}},
            {"id": "u-fill", "type": "fill-step", "title": "Your turn: plan a training run", "data": {"steps": [
                {"content": "You have 2,000 images of 5 kinds of fruit. You use a batch size of 100."},
                {"blank": True, "prompt": "One epoch has $\\;?$ steps.", "format": "numeric", "answer": "20"},
                {"blank": True, "prompt": "You'd like to take 600 steps. That's $\\;?$ epochs.", "format": "numeric", "answer": "30"},
                {"blank": True, "prompt": "At the very start, you expect a loss of about $\\ln 5$, so $\\;?$ (2 decimals)", "format": "numeric", "answer": "1.61"},
                {"blank": True, "prompt": "A weight of $0.40$ has the slope $-0.5$. With the rate $0.1$, it becomes $\\;?$", "format": "numeric", "answer": "0.45"}], "explanation": "$2000 : 100 = 20$, and $600 : 20 = 30$. $\\ln 5 \\approx 1.61$. And $0.40 - 0.1 \\cdot (-0.5) = 0.45$."}},
            {"id": "u-table", "type": "comparison", "title": "Everything at a glance: the settings of a training run", "data": {"headers": ["Setting", "Good starting value", "Too small", "Too large"], "items": [
                ["Learning rate", "0.1 (simple SGD)", "learns very slowly", "loss jumps or explodes"], ["Batch size", "32", "slow on the clock, noisy", "few steps per epoch"], ["Epochs", "until the validation loss stops falling", "not finished yet", "memorizing"], ["Hidden neurons", "a few dozen to a few hundred", "gets stuck", "more memory, may memorize"], ["Starting weights", "random, about √(2 / inputs)", "0: nothing moves", "sure of itself and wrong"]]}},
            {"id": "u-pitfall-test", "type": "pitfall", "meta": {"misconception": "I tried out 30 settings and took the one with the best result on the test images: 98.1%. That's what I'll write in my report.",
                "correction": "Then the test images have helped you to choose, and so they're no longer *new*. Among 30 runs, one is always a bit luckier than the others. Split the data into three parts (B1.2): train with the first, choose settings with the second, and use the third only once, at the very end. In this chapter, we were a little careless ourselves: we've shown the accuracy on the kept-back images again and again. For looking at curves, that's fine. For a final mark, it isn't."}},
            {"id": "u-pitfall-change", "type": "pitfall", "meta": {"misconception": "It doesn't work, so I change the learning rate, add two layers, and switch to another bend. Something will help.",
                "correction": "And if it does help, you don't know what. If it doesn't, you don't know either, because one change may have undone the other. Change *one* thing at a time, and write down the result, even if it's a bad one. A simple table with \"what I changed, loss, accuracy\" is worth more than any trick. And begin with the smallest network that could possibly work. You can always make it larger later."}},
            {"id": "u-deeper", "type": "go-deeper", "title": "What the noise is good for, and other open questions",
             "content": "**Does the noise even help?** Probably, sometimes. A noisy path can shake the network out of flat places and narrow hollows. It's often observed that small batches lead to results that work slightly better on new data. There are plausible explanations (they prefer *wide* valleys, in which small shifts do no harm), but experts still argue about how much of it is true.\n\n**When does SGD arrive for certain?** For convex losses, there's a classic condition (Robbins and Monro, 1951): the rates have to get smaller, slowly enough that their sum is infinite, and quickly enough that the sum of their squares is finite, for example $\\eta_t \\sim \\frac1t$. With a *constant* rate, the weights don't settle, but go on trembling around the goal. That's why the rate is usually lowered towards the end (C2.3).\n\n**And for networks?** There's no guarantee of finding the lowest point. But in wide networks, one hardly ever finds *bad* valleys. Many of the places where the slope is 0 are saddles (A4.8), and there's a way out of them. This is an area of active research.\n\n**With or without replacement?** Strictly speaking, the theory often assumes that each batch is drawn anew from all the data. In practice, you shuffle once per epoch and take everything in turn. This is simpler, and mostly even a little faster, since no example is left out.\n\n**Double descent.** If you make a network larger and larger, its error on new data first falls, then rises, as you'd expect. But if you go on, far beyond the point at which it can memorize everything, the error often falls *again*. The classic picture from B1.3 is only the first half of the story.",
             "data": {"level": "advanced"}},
            {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
             "content": "**1989, a post office.** Yann LeCun and his colleagues trained a network with backpropagation on handwritten postcodes from real letters. In the 1990s, successors of it read a considerable part of all the cheques in the USA. The principle was the one you've used today, with one additional idea: the neurons only looked at small pieces of the image (the later part on computer vision).\n\n**The same loop, much larger.** A large language model runs through the same five steps. Only the numbers differ: billions of weights, thousands of chips, and months instead of a second. Because the data is so huge there, it's often seen only once or a few times.\n\n**A diary.** In real projects, each run is recorded automatically: all the settings, the seed, the curves, the version of the code. Tools like TensorBoard or MLflow do that. Whoever doesn't, has 40 folders after two weeks, called `final`, `final2` and `really_final`.\n\n**Saving in between.** Long runs *will* be interrupted: power cuts, full disks, somebody pulls out a plug. So you save the weights regularly (*checkpoints*), and can go on from there.\n\n**The most honest number.** Before you're happy about 97%, ask what a simple method achieves. With these small digits, looking for the most similar training image (k-NN, B3.1) is excellent, too. A network has to earn its complexity."},
            {"id": "u-summary", "type": "summary", "data": {"points": [
                "Training is a loop: forwards, loss, backwards, step.", "Small batches give many quick, slightly wrong steps. That's much better than a few exact ones.", "Shuffle the data before every epoch.",
                "Two hidden neurons can solve XOR, but only with more neurons is a solution found reliably.", "The learning rate is the most important setting. Try values that are 3 to 10 times apart.", "Always look at two curves: training and validation.",
                "If it doesn't work: check the loss at the start, look at the data, and let it memorize ten examples."],
                "formulas": ["W \\leftarrow W - \\eta \\frac{\\partial L}{\\partial W}", "\\text{steps per epoch} = \\lceil N / B \\rceil", "\\text{noise} \\sim \\tfrac{1}{\\sqrt{B}}", "L_{\\text{start}} \\approx \\ln K"]}},
        ]},
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "How many steps will it be?", "data": {"code": TRACE_CODE, "trace": TRACE, "predict": [{"atStep": 3, "variable": "steps", "answer": "34"}, {"atStep": 4, "variable": "total", "answer": "680"}]}},
                {"id": "r-code-xor", "type": "runnable-code", "title": "XOR, with 20 different starts", "data": {"code": CODE_XOR, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_XOR}},
                {"id": "r-code-batch", "type": "runnable-code", "title": "10,000 looks, spent in four ways", "data": {"code": CODE_BATCH, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_BATCH}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw", "data": {"mode": "math", "lines": ["A batch of 100 examples has a third of the noise of a batch of about 10 examples.", "But each step with 100 examples costs ten times as many calculations.", "So with a fixed number of calculations, the batch of 100 is always better, because its steps are more exact.", "That's why everybody uses the largest batch that fits into the memory, and nothing else."],
                    "errorLine": 2, "explanation": "With the same number of calculations, the small batch takes *ten times as many steps*. In our table, this easily beat the better direction. (Large batches have another advantage: the hardware works through them faster.)"}},
                {"id": "r-matching", "type": "matching", "title": "Match the symptom to the most likely cause", "data": {
                    "left": ["The loss stays at about 2.30 (10 classes)", "The loss jumps to 50 in the second step", "Training loss 0.01, validation loss 1.2", "Both losses stop at a high value", "The network only knows the last class well"],
                    "right": ["All the weights started at 0", "The learning rate is much too large", "Overfitting", "The network is too small, or the rate is too small", "The data wasn't shuffled"], "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]], "explanation": "You find nearly everything by looking at the first ten steps and at the two curves."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall", "data": {"shuffle": True, "cards": [
                    {"front": "The training loop in four words", "back": "Forwards, loss, backwards, step."}, {"front": "What's an epoch?", "back": "One round in which every training example is seen once."},
                    {"front": "Why mini-batches instead of all the data?", "back": "Many more steps for the same number of calculations."}, {"front": "Four times the batch size: how does the noise change?", "back": "It's halved (square-root law)."},
                    {"front": "Why must the starting weights be random?", "back": "With zeros, nothing moves. With equal weights, all the neurons stay twins."}, {"front": "Which setting do you try out first?", "back": "The learning rate."},
                    {"front": "The best quick test of a new network?", "back": "Let it learn ten examples by heart."}, {"front": "What does early stopping do?", "back": "It keeps the weights with the smallest validation loss."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back", "data": {"prompt": "In 3–5 sentences, explain to a friend how a network learns to read digits, although nobody tells it what a circle or a line is. Use the words batch, loss and step.", "minChars": 100,
                    "modelAnswer": "At the beginning, all the weights are random, and the network only guesses. It gets a batch of images, says for each one which digit it might be, and the loss measures how wrong it was. Backpropagation then says for every weight whether it should be a little larger or smaller, and all of them take a small step. After that comes the next batch. After some hundred such steps, the hidden neurons have become useful detectors by themselves, simply because that made the loss smaller.",
                    "rubric": ["It starts with random weights", "A batch goes forwards, and the loss measures the mistake", "Each weight takes a small step downhill", "This is repeated very often"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator", "instruction": "You have 6,000 training images and 1,000 validation images. A step with a batch of 50 takes 4 milliseconds, and one with 500 takes 16 milliseconds. How many steps are there per epoch in each case, and how long does an epoch take? You have two minutes. How many steps can you take with each batch size? What do you conclude?",
                 "solution": "**Batch 50:** $6000 : 50 = 120$ steps, $120 \\cdot 4 = 480$ ms per epoch.\n\n**Batch 500:** $12$ steps, $12 \\cdot 16 = 192$ ms per epoch.\n\n(The validation images aren't used for steps.)\n\n**In two minutes** (120,000 ms): with 50: $30{,}000$ steps, which is 250 epochs. With 500: $7{,}500$ steps, which is 625 epochs.\n\n**Conclusion:** the large batch sees 2.5 times as many images, but the small one takes four times as many steps. Per step, the large one has about $\\sqrt{10} \\approx 3$ times less noise. At the beginning, the small batch will probably be ahead. The large one could catch up with a larger learning rate. Only a test can tell."},
                {"id": "r-p2", "iconName": "help", "instruction": "Four learning curves (training loss / validation loss at the end, and how it got there). Give a diagnosis and *one* next step for each: (a) 1.9 / 1.9, both nearly flat from the start, 10 classes. (b) 0.02 / 0.9, the validation loss was 0.4 in the meantime. (c) 0.3 / 0.31, both still falling. (d) 0.8 / 0.5, the validation loss is *smaller*.",
                 "solution": "**(a)** Hardly anything is being learned (at the start, it was $2.3$). Next step: the ten-image test. If it's passed, raise the learning rate.\n\n**(b)** Overfitting. Next step: take the weights from the moment with 0.4 (early stopping). After that: more data or regularization (C2.4).\n\n**(c)** It simply isn't finished. Next step: go on training.\n\n**(d)** That's strange, but possible. Perhaps the training loss was measured *during* the epoch, when the network was still worse, or with some additional difficulty that's switched off for validation (like dropout, C2.4). But the validation data could also be easier, or contain images from the training data. Next step: measure both losses in the same way, at the same moment."},
                {"id": "r-p3", "iconName": "calculator", "instruction": "Calculate one training step by hand. A tiny network: one input, one hidden ReLU neuron ($w = 1$, $b = 0$), and one output ($v = 2$, $c = 0$). The batch has two examples: $x = 1$ with the truth $3$, and $x = 2$ with the truth $3$. The loss is the mean of half the squared errors, and the rate is $0.1$. Calculate the loss before and after the step.",
                 "solution": "**Forwards:** $h = 1$ and $2$. $y = 2$ and $4$. Errors: $-1$ and $1$. Loss: $\\frac{0.5 + 0.5}{2} = 0.5$.\n\n**Output:** slope of $v$: $\\frac{-1 \\cdot 1 + 1 \\cdot 2}{2} = 0.5$. Slope of $c$: $\\frac{-1 + 1}{2} = 0$.\n\n**Hidden blame:** $-1 \\cdot 2 = -2$ and $1 \\cdot 2 = 2$.\n\n**First layer:** slope of $w$: $\\frac{-2 \\cdot 1 + 2 \\cdot 2}{2} = 1$. Slope of $b$: $\\frac{-2 + 2}{2} = 0$.\n\n**Step:** $v = 2 - 0.05 = 1.95$, $w = 1 - 0.1 = 0.9$, $b = 0$, $c = 0$.\n\n**After it:** $h = 0.9$ and $1.8$. $y = 1.755$ and $3.51$. Errors: $-1.245$ and $0.51$. Loss: $\\frac{0.775 + 0.130}{2} \\approx 0.453$.\n\nThe loss has become smaller, although the *first* example is now worse than before. A step serves the mean, and not every single example."},
                {"id": "r-p4", "iconName": "help", "instruction": "A friend shows you this plan: \"I'll take a network with 10 layers, train it for 500 epochs overnight, and look at the result tomorrow.\" It's his first network for this data. What would you suggest instead? Write down a plan with about six steps, and say for each one what he learns from it.",
                 "solution": "One possible plan:\n\n1. **Look at the data** (20 images with their labels). *Are the labels right? What's the range of values? Are all the classes there?*\n2. **A simple comparison:** always the most frequent class, and a linear model. *Which number do I have to beat?*\n3. **A small network** with one hidden layer. Loss at the start? *Should be about $\\ln K$.*\n4. **Ten examples by heart.** *Is the network plugged in correctly?*\n5. **Three to four learning rates**, a few epochs each. *Which range works?*\n6. **A complete run with both curves.** *Is it too small (both high), or does it memorize (they part)?* Only then decide whether to make it deeper, or to get more data.\n\nAll of this takes perhaps an hour. If he starts with the night run, he'll have one bad number tomorrow, and not the slightest idea why it's bad."},
            ],
        },
        "practice": {"tabs": {
            "math": {"questions": [
                {"id": "pm-1", "type": "math-numerical", "question": "2,500 examples, a batch size of 100. How many steps per epoch?", "answer": "25", "tolerance": 0.001, "hint": r"Divide the total number of training examples by the batch size."},
                {"id": "pm-2", "type": "math-numerical", "question": "The same data with a batch size of 64, and the rest forms a smaller batch. How many steps per epoch?", "answer": "40", "tolerance": 0.001, "hint": r"Divide $N$ by the batch size and round up (`ceil(N / B)`) so the leftover examples form a final mini-batch."},
                {"id": "pm-3", "type": "math-numerical", "question": "A weight is $0.3$, its slope is $1.5$, and the learning rate is $0.02$. What's the new weight?", "answer": "0.27", "tolerance": 0.0001, "hint": r"Apply one gradient-descent update: $w_{\text{new}} = w - \eta \cdot \text{slope}$."},
                {"id": "pm-4", "type": "math-numerical", "question": "By which factor do you have to enlarge the batch to halve the noise?", "answer": "4", "tolerance": 0.001, "hint": "Square-root law."},
                {"id": "pm-5", "type": "math-numerical", "question": "Which loss do you expect from a new network with 4 classes at the start? (2 decimals)", "answer": "1.39", "tolerance": 0.006, "hint": r"An untrained network predicts roughly $1/K$ for each of $K$ classes, giving cross-entropy $\approx \ln K$."},
                {"id": "pm-6", "type": "math-numerical", "question": "A network $64 \\to 20 \\to 10$: how many numbers does it have to learn?", "answer": "1510", "tolerance": 0.001, "hint": r"Add $(n_{\text{in}} + 1) \times n_{\text{out}}$ for each layer."},
                {"id": "pm-7", "type": "math-numerical", "question": "Of 250 validation images, 235 are right. What's the accuracy, as a number between 0 and 1?", "answer": "0.94", "tolerance": 0.0005, "hint": r"Divide the number of correct predictions by the total number of validation images."},
                {"id": "pm-8", "type": "math-numerical", "question": "The validation losses after the epochs 1 to 6 are $0.9, 0.6, 0.5, 0.52, 0.55, 0.6$. From which epoch does early stopping take the weights?", "answer": "3", "tolerance": 0.001, "hint": "The smallest value."},
                {"id": "pm-9", "type": "math-numerical", "question": "By mistake, you use the *sum* of the slopes with a batch of 50. By which factor are your steps too large?", "answer": "50", "tolerance": 0.001, "hint": r"Summing gradients instead of averaging omits dividing by the batch size $B$."},
            ]},
            "coding": {"questions": [
                {"id": "pc-1", "type": "code-completion", "instruction": "Write `steps(n, batch, epochs)`: how many steps does a training run have in total? The rest of each epoch forms a smaller batch.",
                 "initialCode": "def steps(n, batch, epochs):\n    # TODO\n    pass\n\nprint(steps(1078, 32, 20))",
                 "solution": "def steps(n, batch, epochs):\n    return (n + batch - 1) // batch * epochs\n\nprint(steps(1078, 32, 20))", "expected": "680",
                 "tests": "assert steps(10, 5, 1) is not None, 'nothing is returned yet'\nassert steps(1078, 32, 20) == 680\nassert steps(100, 10, 3) == 30, 'no additional empty batch if it divides evenly'\nassert steps(5, 100, 2) == 2", "hints": ["Divide and round *up*: `(n + batch - 1) // batch`.", "Round first, and only then multiply by the epochs."]},
                {"id": "pc-2", "type": "code-completion", "instruction": "Write `stop_epoch(losses, patience)`: go through the validation losses. Stop as soon as there has been no new best value for `patience` epochs in a row. Return the pair (epoch of the best value, epoch in which you stop). Epochs start at 1. If you never stop early, the second number is the last epoch.",
                 "initialCode": "def stop_epoch(losses, patience):\n    # TODO\n    pass\n\nprint(stop_epoch([0.9, 0.6, 0.5, 0.52, 0.55, 0.4], 2))",
                 "solution": "def stop_epoch(losses, patience):\n    best, where = float('inf'), 0\n    for epoch, value in enumerate(losses, start=1):\n        if value < best:\n            best, where = value, epoch\n        elif epoch - where >= patience:\n            return where, epoch\n    return where, len(losses)\n\nprint(stop_epoch([0.9, 0.6, 0.5, 0.52, 0.55, 0.4], 2))", "expected": "(3, 5)",
                 "tests": "assert stop_epoch([1.0], 1) is not None, 'nothing is returned yet'\nassert stop_epoch([0.9, 0.6, 0.5, 0.52, 0.55, 0.4], 2) == (3, 5), 'you stop in epoch 5 and never see the 0.4'\nassert stop_epoch([0.9, 0.6, 0.5, 0.52, 0.55, 0.4], 3) == (6, 6), 'with more patience, the 0.4 is found'\nassert stop_epoch([3, 2, 1], 1) == (3, 3)\nassert stop_epoch([1, 2, 3], 1) == (1, 2)", "hints": ["Remember the best value and its epoch.", "`epoch - where` says how long ago the best value was."]},
                {"id": "pc-3", "type": "code-completion", "instruction": "Write `diagnose(start, train, val, classes)` with the loss at the start and the two losses at the end. Return, in this order of priority: `'check the start'` if the start is more than twice $\\ln(\\text{classes})$; `'not learning'` if `train` is larger than 80% of $\\ln(\\text{classes})$; `'memorizing'` if `val` is more than twice `train`; otherwise `'fine'`.",
                 "initialCode": "import math\n\ndef diagnose(start, train, val, classes):\n    # TODO\n    pass\n\nprint(diagnose(2.3, 0.1, 0.12, 10), '/', diagnose(25, 0.1, 0.1, 10), '/', diagnose(2.3, 2.2, 2.2, 10), '/', diagnose(2.3, 0.01, 0.9, 10))",
                 "solution": "import math\n\ndef diagnose(start, train, val, classes):\n    clueless = math.log(classes)\n    if start > 2 * clueless:\n        return 'check the start'\n    if train > 0.8 * clueless:\n        return 'not learning'\n    if val > 2 * train:\n        return 'memorizing'\n    return 'fine'\n\nprint(diagnose(2.3, 0.1, 0.12, 10), '/', diagnose(25, 0.1, 0.1, 10), '/', diagnose(2.3, 2.2, 2.2, 10), '/', diagnose(2.3, 0.01, 0.9, 10))", "expected": "fine / check the start / not learning / memorizing",
                 "tests": "assert diagnose(2.3, 0.1, 0.12, 10) is not None, 'nothing is returned yet'\nassert diagnose(2.3, 0.1, 0.12, 10) == 'fine' and diagnose(25, 0.1, 0.1, 10) == 'check the start'\nassert diagnose(2.3, 2.2, 2.2, 10) == 'not learning' and diagnose(2.3, 0.01, 0.9, 10) == 'memorizing'\nassert diagnose(0.7, 0.65, 0.66, 2) == 'not learning', 'with 2 classes, 0.65 is still guessing'\nassert diagnose(9, 2.2, 9, 10) == 'check the start', 'keep to the order'", "hints": ["Everything is compared with the loss of a clueless network: `math.log(classes)`.", "Several `if`s in the given order, each one with its own `return`."]},
            ]},
            "concept": {"questions": [
                {"id": "pcon-1", "question": "After one epoch, the network with a batch size of 10 is much better than the one that used all the data at once. Why?", "options": ["It has seen more images", "Its slopes were more exact", "It has taken many more steps with the same number of images", "It has more weights"], "correctAnswer": 2, "explanation": "Its directions were even less exact. But 108 rough steps get you further than a single perfect one."},
                {"id": "pcon-2", "question": "Your new network can't even learn ten images by heart. What does that tell you?", "options": ["There's probably a mistake in the code or in the settings", "You need more data", "It's overfitting", "Ten images are too difficult"], "correctAnswer": 0, "explanation": "Even a small network has far more weights than it needs for ten images. So something is blocked."},
                {"id": "pcon-3", "question": "A new idea improves your accuracy from 95.8% to 96.2% in one run. What do you do?", "options": ["Use it from now on", "Discard it, because the gain is too small", "Double the learning rate", "Repeat both versions with several seeds and compare the means"], "correctAnswer": 3, "explanation": "Random starts and batches alone can easily make a difference of half a percent."},
            ]},
        }},
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory", "question": "Which statements are true? Select all.", "options": ["In one epoch, every training example is seen once", "The slopes of a mini-batch are exactly those of all the data", "The data should be shuffled before each epoch", "If the training loss falls, the validation loss always falls, too", "With all the weights at 0, a ReLU network with a hidden layer can't learn XOR"], "correctAnswer": [0, 2, 4], "explanation": "Mini-batches only give an estimate, and with overfitting, the validation loss rises while the training loss falls."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical", "question": "500 examples, a batch size of 40, and the rest forms a smaller batch. How many steps does one epoch have?", "correctAnswer": "13", "tolerance": 0.001, "explanation": "$12 \\cdot 40 = 480$, and the remaining 20 form the 13th batch."},
            {"id": "q3", "type": "true-false", "dimension": "Theory", "question": "Two hidden ReLU neurons are enough for XOR, so training such a network always finds a solution.", "options": ["True", "False"], "correctAnswer": 1, "explanation": "False: a solution exists, but in our test, only 22 of 100 starts found it. With 16 neurons, all of them did."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical", "question": "A weight is $0.5$, its slope is $-2$, and the learning rate is $0.1$. What's the new weight?", "correctAnswer": "0.7", "tolerance": 0.001, "explanation": "$0.5 - 0.1 \\cdot (-2) = 0.7$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition", "question": "Why do mini-batches work, although their slopes are noisy?", "options": ["Because the noise makes the loss smaller", "Because the network ignores the noise", "Because each example only counts once", "Because the noise points in a different direction each time, while the true slope adds up over many steps"], "correctAnswer": 3, "explanation": "Mistakes cancel out in the long run, and progress accumulates."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical", "question": "You train for 10 epochs with 600 examples and a batch size of 50. How many steps do you take in total?", "correctAnswer": "120", "tolerance": 0.001, "explanation": "12 steps per epoch, times 10."},
            {"id": "q7", "type": "debugging", "dimension": "Coding", "question": "This training only reaches 81% instead of 96%. The data is sorted by class. What's missing?", "code": "for epoch in range(20):\n    for i in range(0, len(X), 32):\n        g = backward(net, X[i:i + 32], y[i:i + 32])\n        net = step(net, g, 0.1)",
             "options": ["The loss must be printed", "A new random order in each epoch: the batches must be mixed", "The step needs a plus sign", "`range` must begin at 1"], "correctAnswer": 1, "explanation": "`order = rng.permutation(len(X))` in each epoch, and then `X[order[i:i + 32]]`. Otherwise the network sees only zeros, then only ones, and forgets in between."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical", "question": "The training loss is 0.001. The validation loss was 0.37 after 20 epochs, and 0.41 after 200. The validation accuracy has been 89% the whole time. What does that tell you?", "options": ["The network hasn't learned anything", "The learning rate was too small", "The network has memorized the training data and becomes surer of its mistakes, without making more of them", "The validation data is wrong"], "correctAnswer": 2, "explanation": "The loss punishes certainty in the wrong cases. If you need honest probabilities, stop earlier."},
            {"id": "q9", "type": "ordering", "dimension": "Practical", "question": "Your network doesn't learn. Order the checks from cheap to expensive.", "items": ["Let it memorize ten examples", "Compare the loss at the start with ln K", "Collect more data and enlarge the network", "Look at some inputs and labels"], "correctAnswer": [1, 3, 0, 2], "explanation": "Seconds, a minute, a few minutes, days."},
            {"id": "q10", "type": "interview", "dimension": "Intuition", "question": "An interviewer asks: *\"Your neural network isn't learning. What do you do?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Check the simple things first: the loss at the start (about ln K), the inputs and their scaling, and whether the labels fit",
                               "Test whether it can memorize a handful of examples; if not, there's a bug (check the slopes if they're self-made)",
                               "Then vary the learning rate over several orders of magnitude, look at training and validation curves, and change only one thing at a time"], "explanation": "Interviewers like an ordered plan much more than a long list of tricks."},
        ]},
        "apply": {
            "instruction": "**Bring your network to life.** Forwards and backwards are given now, because you wrote them yourself in C1.7. What's missing is everything around them:\n\n1. `step` and `accuracy`: one step downhill, and an honest mark.\n2. `batches`: shuffle and cut. Nobody may be forgotten, and nobody may come twice.\n3. `train`: the loop. Then let it run: first XOR, and after that small, noisy pictures of four signs (plus, times, ring, corner).\n\nAt the end, look at the accuracy on *new* pictures: from about 24% (guessing) to more than 99%. Then make it harder: raise `noise` to 1.0. How far does it still get? Try more hidden neurons, and more pictures. What helps more?\n\n**With this, you've built a complete neural network, down to the last line. Congratulations!** In C2, you'll learn how to make it faster and better.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "One step, one mark", "description": "Downhill, and count the right answers.", "tests": M1_TESTS},
                {"id": "m2", "title": "Shuffled portions", "description": "Every example exactly once per epoch.", "tests": M2_TESTS},
                {"id": "m3", "title": "It learns!", "description": "XOR, and noisy pictures it has never seen.", "tests": M3_TESTS},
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
