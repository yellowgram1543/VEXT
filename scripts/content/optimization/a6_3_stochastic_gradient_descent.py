"""
Generates A6.3 "Stochastic Gradient Descent" (MML 7.1.3, written in our own words).

Run from the repo root:
    python3 scripts/content/optimization/a6_3_stochastic_gradient_descent.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "optimization", "chapters", "03-stochastic-gradient-descent.json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def near(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
T = [1, 2, 4, 9]                                   # favourite sugar of four customers
G0 = [2 * (0 - t) for t in T]
assert G0 == [-2, -4, -8, -18] and sum(G0) / 4 == -8 and sum(T) / 4 == 4
assert (G0[0] + G0[1]) / 2 == -3 and (G0[2] + G0[3]) / 2 == -13 and (-3 - 13) / 2 == -8
assert sum(t * t for t in T) / 4 - 16 == 9.5       # average loss = (w-4)^2 + 9.5
assert 2 * (3 - 4) == -2 and 2 * (3 - 1.5) == 3    # at w = 3 the batch {1, 2} disagrees with the full gradient
assert 1000 / 50 == 20 and 1_000_000 / 100 == 10_000 and 2000 / 40 == 50
assert 10 / math.sqrt(4) == 5 and 10 / math.sqrt(16) == 2.5 and 10 / math.sqrt(100) == 1


def floor(alpha, lam, sigma):
    return alpha * sigma**2 / (lam * (2 - alpha * lam))


# the visualizer: x^2 + y^2 (curvature 2), noise 2, learning rates 0.2 and 0.02
assert near(floor(0.2, 2, 2), 0.25) and near(math.sqrt(floor(0.2, 2, 2)), 0.5)
assert round(math.sqrt(floor(0.02, 2, 2)), 2) == 0.14
# practice and quiz
assert math.ceil(1200 / 32) == 38 and 12 / 6 == 2 and (2 + 7 - 3) / 3 == 2 and near(0.6 / (1 + 0.5 * 4), 0.2)
assert 5000 // 50 * 3 == 300 and 8 / 4 == 2 and (2 - 4 + 5 + 9) / 4 == 3

TRACE_CODE = """w = 0
w = w - 1/1 * (w - 8)
w = w - 1/2 * (w - 4)
w = w - 1/3 * (w - 6)
w = w - 1/4 * (w - 2)"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": dict(ns)})
    return trace


TRACE = build_trace(TRACE_CODE)
assert [s["vars"]["w"] for s in TRACE] == [0, 8.0, 6.0, 6.0, 5.0] and (8 + 4 + 6 + 2) / 4 == 5
for step, note in zip(TRACE, [
        "Any start will do. The loss for one customer is half the squared distance, so its slope is w − t.",
        "First customer wants 8. With rate 1 we jump straight there.",
        "Second customer wants 4. With rate 1/2 we go halfway: 6, the mean of 8 and 4.",
        "Third customer wants 6. No correction needed.",
        "Fourth customer wants 2. We end at 5, exactly the mean of 8, 4, 6 and 2."]):
    step["note"] = note

DATA_CODE = """import random
random.seed(1)
N = 1000
xs = [random.uniform(-1, 1) for _ in range(N)]
ys = [3 * x + 2 + random.gauss(0, 0.5) for x in xs]

def grad(w, b, rows):
    errors = [w * xs[i] + b - ys[i] for i in rows]
    gw = 2 * sum(e * xs[i] for e, i in zip(errors, rows)) / len(rows)
    gb = 2 * sum(errors) / len(rows)
    return gw, gb
"""
CODE_RACE = DATA_CODE + """
def train(batch_size, epochs, lr=0.1):
    w = b = 0.0
    rows = list(range(N))
    updates = 0
    for _ in range(epochs):
        random.shuffle(rows)
        for i in range(0, N, batch_size):
            gw, gb = grad(w, b, rows[i:i + batch_size])
            w, b = w - lr * gw, b - lr * gb
            updates += 1
    loss = sum((w * x + b - y) ** 2 for x, y in zip(xs, ys)) / N
    return updates, w, b, loss

print('batch   updates   slope   intercept   loss after 3 epochs')
for size in [1000, 100, 10, 1]:
    updates, w, b, loss = train(size, epochs=3)
    print(f'{size:>5}   {updates:>7}   {w:>5.2f}   {b:>9.2f}   {loss:.3f}')"""

CODE_NOISE = DATA_CODE + """
full, _ = grad(0.0, 0.0, range(N))
print(f'full gradient for the slope: {full:.2f}')

def spread(batch_size, repeats=3000):
    total = 0
    for _ in range(repeats):
        rows = [random.randrange(N) for _ in range(batch_size)]
        total += (grad(0.0, 0.0, rows)[0] - full) ** 2
    return (total / repeats) ** 0.5

one = spread(1)
print('batch   measured noise   one-example noise / sqrt(B)')
for size in [1, 4, 16, 64]:
    print(f'{size:>5}   {spread(size):>14.2f}   {one / size ** 0.5:>27.2f}')"""

OUT_RACE, OUT_NOISE = run(CODE_RACE), run(CODE_NOISE)
print(OUT_RACE, OUT_NOISE, sep="\n")
_r = [r.split() for r in OUT_RACE.split("\n")[1:]]
assert [r[1] for r in _r] == ["3", "30", "300", "3000"]
assert float(_r[0][4]) > 5 * float(_r[2][4]) and float(_r[3][4]) > float(_r[2][4])
for _row in OUT_NOISE.split("\n")[2:]:
    _, _m, _p = map(float, _row.split())
    assert abs(_m - _p) < 0.08 * _p + 0.01

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np

# 1,000 days at the chai stall: two scaled features and a column of ones
rng = np.random.default_rng(0)
n = 1000
X = np.column_stack([rng.normal(size=n), rng.normal(size=n), np.ones(n)])
y = X @ np.array([3.0, -2.0, 5.0]) + rng.normal(size=n)


def grad(w, X, y):
    # TODO: gradient of the MEAN squared error: 2/n * X^T (Xw - y)
    pass


def minibatches(n, batch_size, rng):
    # TODO: shuffle the row numbers 0..n-1 with rng and cut them into batches.
    # Return a list of index arrays. Every row appears exactly once; the last batch may be smaller.
    pass


def sgd(X, y, lr, batch_size, epochs, rng, decay=0.0):
    # TODO: start at w = 0. In epoch 0, 1, 2, ... use the rate lr / (1 + decay * epoch).
    # Shuffle again in every epoch, and take one step per mini-batch.
    # Return (w, losses): the mean squared error on ALL data before training and after every epoch.
    pass


def epochs_to_reach(losses, target):
    # TODO: the first epoch with a loss of at most target, or None if it never happens
    pass


def gradient_noise(w, X, y, batch_size, rng, repeats=2000):
    # TODO: draw `repeats` random batches without replacement. Return the root of the mean
    # squared distance between the mini-batch gradient and the full gradient.
    pass


for size in [1000, 100, 10]:
    result = sgd(X, y, 0.05, size, 20, np.random.default_rng(1))
    if result:
        print("batch", size, "-> epochs until loss 1.1:", epochs_to_reach(result[1], 1.1))
for size in [1, 4, 16, 64]:
    print("batch", size, "-> noise", gradient_noise(np.zeros(3), X, y, size, np.random.default_rng(2)))
'''
DATA_T = """import numpy as np
_r = np.random.default_rng(0)
_X = np.column_stack([_r.normal(size=1000), _r.normal(size=1000), np.ones(1000)])
_y = _X @ np.array([3.0, -2.0, 5.0]) + _r.normal(size=1000)
"""
M1_TESTS = """import numpy as np
_g = grad(np.array([1.0]), np.array([[1.0], [2.0]]), np.array([0.0, 0.0]))
assert _g is not None, 'grad returns nothing yet'
assert np.allclose(_g, [5.0]), 'use the MEAN over the rows, times 2'
_b = minibatches(10, 4, np.random.default_rng(0))
assert _b is not None, 'minibatches returns nothing yet'
assert [len(b) for b in _b] == [4, 4, 2], 'batches of 4, 4 and the remaining 2'
assert sorted(int(i) for b in _b for i in b) == list(range(10)), 'every row exactly once'
_o = [int(i) for b in minibatches(100, 10, np.random.default_rng(1)) for i in b]
assert _o != list(range(100)), 'shuffle the rows before cutting'"""
M2_TESTS = DATA_T + """_res = sgd(_X, _y, 0.1, 1000, 3, np.random.default_rng(0))
assert _res is not None, 'sgd returns nothing yet'
_w, _l = _res
assert len(_l) == 4, 'the loss before training plus one per epoch'
assert abs(_l[0] - np.mean(_y ** 2)) < 1e-9, 'losses[0] belongs to w = 0, on all data'
_v = np.zeros(3)
for _ in range(3):
    _v = _v - 0.1 * 2 / 1000 * _X.T @ (_X @ _v - _y)
assert np.allclose(_w, _v), 'one batch with all rows must give plain gradient descent'
assert abs(_l[-1] - np.mean((_X @ _w - _y) ** 2)) < 1e-9
_w, _l = sgd(_X, _y, 0.1, 1000, 2, np.random.default_rng(0), decay=1.0)
_v = 0.1 * 2 / 1000 * _X.T @ _y
_v = _v - 0.05 * 2 / 1000 * _X.T @ (_X @ _v - _y)
assert np.allclose(_w, _v), 'the first epoch uses lr itself, the second lr / (1 + decay)'
_w, _l = sgd(_X, _y, 0.05, 10, 5, np.random.default_rng(1))
assert np.allclose(_w, [3, -2, 5], atol=0.25), 'small batches should be close to the true weights after 5 epochs'
assert len(_l) == 6, 'record once per epoch, not once per step'
class _Count:
    def __init__(self):
        self.r, self.calls = np.random.default_rng(0), 0
    def __getattr__(self, name):
        self.calls += 1
        return getattr(self.r, name)
_c = _Count()
sgd(_X, _y, 0.05, 100, 4, _c)
assert _c.calls >= 4, 'shuffle again in every epoch'
_fix = np.linalg.lstsq(_X, _y, rcond=None)[0]
_d = [[np.sum((sgd(_X, _y, 0.2, 5, 30, np.random.default_rng(s), decay=k)[0] - _fix) ** 2) for s in range(5)] for k in (0.0, 1.0)]
assert np.mean(_d[1]) < np.mean(_d[0]) / 3, 'a falling rate should end much closer to the best weights'"""
M3_TESTS = DATA_T + """assert epochs_to_reach([9.0, 4.0, 1.0, 2.0], 4.0) is not None, 'epochs_to_reach returns nothing yet'
assert epochs_to_reach([9.0, 4.0, 1.0, 2.0], 4.0) == 1, 'at most target: equal counts'
assert epochs_to_reach([3.0, 1.0], 5.0) == 0
assert epochs_to_reach([9.0, 4.0], 1.0) is None
_n = gradient_noise(np.zeros(3), _X, _y, 4, np.random.default_rng(0))
assert _n is not None, 'gradient_noise returns nothing yet'
assert gradient_noise(np.zeros(3), _X, _y, 1000, np.random.default_rng(0), repeats=3) < 1e-9, 'a batch with all rows has no noise'
_m = gradient_noise(np.zeros(3), _X, _y, 16, np.random.default_rng(0))
assert 1.8 < _n / _m < 2.25, 'four times the batch should halve the noise'
_E = 2 * _X * (0 - _y)[:, None]
_s = np.sqrt(np.sum(_E.var(axis=0)))
assert abs(gradient_noise(np.zeros(3), _X, _y, 1, np.random.default_rng(0), repeats=4000) / _s - 1) < 0.06, 'root of the mean SQUARED distance, over all components'"""
_ns = {}
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "03-stochastic-gradient-descent.apply.py"), encoding="utf-8").read(), _ns)
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)
_demo = APPLY_STARTER[:APPLY_STARTER.index("def grad")] + open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "03-stochastic-gradient-descent.apply.py"), encoding="utf-8").read() + APPLY_STARTER[APPLY_STARTER.index("for size in [1000"):]
print(run(_demo))

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "op-sgd",
    "slug": "03-stochastic-gradient-descent",
    "title": "Stochastic Gradient Descent",
    "glossary": [
        {"term": "full-batch gradient descent", "definition": "Gradient descent that uses all training examples for every single step."},
        {"term": "stochastic gradient descent", "definition": "Gradient descent in which each step uses the gradient of a small random part of the data. Short: SGD."},
        {"term": "mini-batch", "definition": "The small random group of examples used for one step, often 16 to 1,024."},
        {"term": "batch size", "definition": "The number of examples in one mini-batch, written $B$."},
        {"term": "epoch", "definition": "One pass through the whole training set. It contains about $N/B$ steps."},
        {"term": "unbiased estimate", "definition": "An estimate that is right on average, even though each single one is off."},
        {"term": "gradient noise", "definition": "The difference between the mini-batch gradient and the full gradient. Its typical size falls like $1/\\sqrt{B}$."},
        {"term": "noise floor", "definition": "The level around which the loss of SGD keeps jittering if the learning rate stays constant."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Ask Everyone, or Ask Five?",
                 "content": "Meena wants to get the sugar right for all of her 1,000 regular customers. Her first plan is very careful: ask all 1,000, average their answers, and then change the recipe **once**. After a month she has made one single change.\n\nHer niece laughs. \"Ask five people, change the recipe a little, then ask the next five.\" Each group of five is a bit wrong. One is full of sweet lovers, and the next hates sugar. But the mistakes point in different directions, and by the time the careful plan makes its first change, the quick one has made 200.\n\nThat's **stochastic gradient descent**. \"Stochastic\" just means \"random\". Almost every modern neural network is trained with some version of it."},
                {"id": "u-sum", "type": "callout",
                 "data": {"variant": "key-idea", "label": "A training loss is an average",
                          "body": "In machine learning, the loss is nearly always an average over $N$ examples, and so is its gradient:\n\n$$\\nabla L(\\mathbf{w}) = \\frac1N \\sum_{i=1}^{N} \\nabla \\ell_i(\\mathbf{w}).$$\n\n$\\ell_i$ is the loss on example number $i$. With a million examples, **one** step of [[full-batch gradient descent]] needs a million small gradients. But we know from A5.8 and A5.9 that an average can be estimated well from a random sample."}},
                {"id": "u-def", "type": "callout",
                 "data": {"variant": "definition", "label": "Mini-batch SGD",
                          "body": "In every step of **[[stochastic gradient descent]]**, take a random [[mini-batch]] $\\mathcal{B}$ with $B$ examples and use only their average gradient:\n\n$$\\mathbf{g} = \\frac1B \\sum_{i \\in \\mathcal{B}} \\nabla \\ell_i(\\mathbf{w}), \\qquad \\mathbf{w} \\leftarrow \\mathbf{w} - \\alpha\\,\\mathbf{g}.$$\n\nThe usual recipe:\n\n1. Shuffle the data.\n2. Cut it into batches of $B$ examples.\n3. Take one step per batch.\n4. When all the data has been used, one **[[epoch]]** is over. Shuffle again and repeat."}},
                {"id": "u-we", "type": "worked-example", "title": "Four customers, two mini-batches",
                 "data": [
                     {"label": "The losses", "content": "Four customers would like 1, 2, 4 and 9 grams of sugar. The loss for customer $i$ is $(w - t_i)^2$, with the slope $2(w - t_i)$. We start at $w = 0$."},
                     {"label": "Full gradient", "content": "The four slopes are $-2, -4, -8, -18$. Their average is $-8$."},
                     {"label": "Two mini-batches", "content": "Customers 1 and 2 give $\\frac{-2 - 4}{2} = -3$. Customers 3 and 4 give $\\frac{-8 - 18}{2} = -13$. Neither is right, but both say \"more sugar\"."},
                     {"label": "On average", "content": "The average of $-3$ and $-13$ is $-8$: exactly the full gradient."}],
                 "meta": {"insight": "A mini-batch gradient is the full gradient plus noise, and the noise averages out to zero."}},
                {"id": "u-unbiased", "type": "callout",
                 "data": {"variant": "theorem", "label": "Right on average",
                          "body": "If every example is equally likely to be in the batch, then\n\n$$\\mathbb{E}[\\mathbf{g}] = \\nabla L(\\mathbf{w}).$$\n\nThe mini-batch gradient is an **[[unbiased estimate]]** of the full gradient.",
                          "proof": "Pick one random example. Each $i$ has probability $\\frac1N$, so the expected gradient is $\\sum_i \\frac1N \\nabla \\ell_i = \\nabla L$. By linearity (A5.5), the average of $B$ such picks has the same expected value. Linearity doesn't need independence, so it also holds if no example is picked twice."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "You have 1,000,000 examples. Method A uses all of them for each step. Method B uses mini-batches of 100. How many steps does B take while A takes one?",
                 "data": {"options": ["1", "100", "10,000", "1,000,000"],
                          "answer": "10,000.",
                          "explanation": "$1{,}000{,}000 / 100 = 10{,}000$ steps for the same number of example gradients. Each of them is noisier than A's step, but they are so many that B is usually far ahead."}},
                {"id": "u-viz-pull", "type": "visualizer", "title": "Every customer pulls in their own direction",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -1, "max": 10, "label": "sugar w"},
                     "y": {"min": 0, "max": 40, "label": "loss"},
                     "params": [{"name": "w", "min": 0, "max": 9, "step": 0.1, "value": 3, "label": "current w"}],
                     "functions": [{"expr": "(x - 4)^2 + 9.5", "label": "average loss", "color": PURPLE},
                                   {"expr": "((x - 1)^2 + (x - 2)^2)/2", "label": "batch: customers 1 and 2", "color": BLUE},
                                   {"expr": "((x - 4)^2 + (x - 9)^2)/2", "label": "batch: customers 3 and 4", "color": GREY}],
                     "points": [{"x": "w", "y": "(w - 4)^2 + 9.5", "label": "average", "color": ORANGE},
                                {"x": "w", "y": "((w - 1)^2 + (w - 2)^2)/2", "color": BLUE},
                                {"x": "w", "y": "((w - 4)^2 + (w - 9)^2)/2", "color": GREY}],
                     "instructions": "Move $w$ to 0: all three curves fall to the right, so every batch gives a useful step. Now try $w = 3$: the average curve and the grey one still fall, but the blue one already rises, so that batch would send you the wrong way. Far from the minimum the batches agree. Close to it, they start to argue."}}},
                {"id": "u-noise", "type": "callout",
                 "data": {"variant": "theorem", "label": "How noisy? The square-root rule again",
                          "body": "If the gradients of single examples have the standard deviation $\\sigma$, then a mini-batch of size $B$ has the **[[gradient noise]]**\n\n$$\\frac{\\sigma}{\\sqrt{B}}.$$\n\nTo **halve** the noise you need **four times** the [[batch size]], and so four times the work per step.",
                          "proof": "The variance of an average of $B$ independent values is $\\frac{\\sigma^2}{B}$ (A5.6). Take the root. If examples are drawn without repetition, the noise is a little smaller still, and for $B = N$ it's zero."}},
                {"id": "u-viz-b", "type": "visualizer", "title": "Bigger batches bring less and less",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 100, "label": "batch size B"},
                     "y": {"min": 0, "max": 10.5, "label": "gradient noise"},
                     "params": [{"name": "b", "min": 1, "max": 100, "step": 1, "value": 4, "label": "batch size"}],
                     "functions": [{"expr": "10/sqrt(x)", "label": "noise 10/√B", "color": PURPLE}],
                     "points": [{"x": "b", "y": "10/sqrt(b)", "label": "your batch", "color": ORANGE}],
                     "instructions": "One example alone has noise 10. Going from $B = 1$ to $4$ brings the noise down from 10 to 5. The next halving, to 2.5, already takes $B = 16$. And from 25 to 100, you pay for 75 more examples to get from 2 to 1."}}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: count and estimate",
                 "data": {"steps": [
                     {"content": "You have $N = 1000$ examples and the batch size $B = 50$. Single-example gradients have the standard deviation $\\sigma = 10$."},
                     {"blank": True, "prompt": "Steps per epoch: $\\;?$", "format": "numeric", "answer": "20"},
                     {"blank": True, "prompt": "Steps in 5 epochs: $\\;?$", "format": "numeric", "answer": "100"},
                     {"blank": True, "prompt": "Gradient noise if you change to $B = 100$: $\\;?$", "format": "numeric", "answer": "1", "tolerance": 0.001}],
                     "explanation": "With $B = 100$ you'd also have only 10 steps per epoch. Less noise, but fewer steps: that's the trade-off."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "A training set has 2,000 examples, and the batch size is 40. How many steps are there in one epoch?",
                          "format": "numeric", "answer": "50", "tolerance": 0.001,
                          "explanation": "$2000/40 = 50$."}},
                {"id": "u-floor", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Why SGD doesn't settle",
                          "body": "With the full gradient, steps get shorter near the minimum, because the slope goes to 0. With mini-batches, the noise **stays**, even at the minimum. So with a constant learning rate, SGD ends up dancing around the minimum. The loss stops at a **[[noise floor]]**.\n\nThree ways to lower it:\n\n- a **smaller learning rate** (about half the rate gives half the floor)\n- a **larger batch** (twice the batch gives half the floor)\n- best of all, a rate that **falls during training**: large steps to travel, small steps to settle"}},
                {"id": "u-viz-floor", "type": "visualizer", "title": "Travel fast, or settle well?",
                 "data": {"lens": "optimizer-race", "visualizerData": {
                     "expr": "x^2 + y^2", "range": {"x": [-5, 5], "y": [-4, 4]}, "start": [4, 3],
                     "optimizers": [{"type": "gd", "lr": 0.2, "label": "Large rate"}, {"type": "gd", "lr": 0.02, "label": "Small rate"}],
                     "steps": 200, "sgdNoise": 2, "seed": 7, "editable": ["lr", "sgdNoise"],
                     "instructions": "Both paths get noisy gradients. Press play. The large rate is there after a few steps, but then keeps jumping around the minimum. The small rate needs much longer and ends much closer. Set the noise to 0, and both settle completely."}}},
                {"id": "u-table", "type": "comparison", "title": "Choosing the batch size",
                 "data": {"headers": ["Batch", "Steps per epoch", "Noise", "Typical problem"],
                          "items": [["All $N$ examples", "1", "none", "far too few steps, needs a lot of memory"],
                                    ["Mini-batch (16 to 1,024)", "$N/B$", "moderate", "one more number to choose"],
                                    ["One example", "$N$", "large", "jittery, and slow on a GPU"]]}},
                {"id": "u-hardware", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Why not simply use batches of one?",
                          "body": "Per example, a batch of one gives the most steps. But computers are built for matrices. A GPU works on 64 examples in nearly the same time as on one, as long as they fit into its memory. So in **seconds**, a mini-batch usually beats single examples.\n\nBeyond some size, though, time per step grows with $B$ while the noise falls only like $1/\\sqrt{B}$. The best choice lies in between, and 32 to 256 is a common starting point."}},
                {"id": "u-counter", "type": "counterexample", "title": "An epoch isn't a step",
                 "meta": {"misconception": "Ten epochs are ten epochs, so a larger batch can't change how far training gets.",
                          "correction": "An epoch fixes the number of *examples*, not the number of *steps*. With 1,000 examples, ten epochs are 1,000 steps at batch size 10, but only 10 steps at batch size 1,000. If you raise the batch size and change nothing else, you train with fewer steps, and often end with a higher loss."}},
                {"id": "u-pitfall-shuffle", "type": "pitfall",
                 "meta": {"misconception": "The order of the data doesn't matter, because every example is used once per epoch anyway.",
                          "correction": "If the file is sorted, say all cat pictures first and then all dog pictures, the first half of the batches says \"always cat\" and the second half \"always dog\". The batches are no longer random samples, and the model swings back and forth. Shuffle, and shuffle again before every epoch."}},
                {"id": "u-pitfall-lr", "type": "pitfall",
                 "meta": {"misconception": "I can change the batch size and keep the learning rate.",
                          "correction": "It may work, but the two belong together. A larger batch has less noise, so it can often use a larger rate. A common rule of thumb is to multiply both by the same factor. The rule breaks down at some point, because the limit $2/\\lambda_{max}$ from A6.2 still holds. Treat it as a first guess and check the loss curve."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "How high is the noise floor?",
                 "content": "Look at one direction with curvature $\\lambda$, and add noise with variance $\\sigma_B^2 = \\sigma^2/B$ to every gradient. The distance to the minimum follows\n\n$$e \\leftarrow (1 - \\alpha\\lambda)\\,e - \\alpha\\,\\xi,$$\n\nwhere $\\xi$ is the noise. In the long run, the variance $s$ of $e$ no longer changes:\n\n$$s = (1 - \\alpha\\lambda)^2 s + \\alpha^2\\sigma_B^2.$$\n\nSolve for $s$:\n\n$$s = \\frac{\\alpha\\,\\sigma_B^2}{\\lambda\\,(2 - \\alpha\\lambda)} \\approx \\frac{\\alpha\\,\\sigma^2}{2\\lambda B}.$$\n\nSo what counts is the ratio $\\alpha/B$. In the race above ($\\lambda = 2$, noise 2), the typical distance per direction is $0.5$ for $\\alpha = 0.2$ and only $0.14$ for $\\alpha = 0.02$.\n\n**When does SGD really converge?** For a convex loss, it's enough (with some technical conditions) that the rates $\\alpha_k$ satisfy two things:\n\n$$\\sum_k \\alpha_k = \\infty, \\qquad \\sum_k \\alpha_k^2 < \\infty.$$\n\nThe first says: the steps together can reach any point. The second says: the noise fades in the end. $\\alpha_k = 1/k$ satisfies both.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**It makes large data possible.** The cost of one step depends on $B$, not on $N$. Ten million new examples don't make a step any slower.\n\n**The training loop you'll write a hundred times.** For each epoch, for each batch: compute the loss, compute the gradient, take a step. In PyTorch, a `DataLoader` with `shuffle=True` cuts the batches for you (C3).\n\n**Reading noisy curves.** The loss per batch always jitters, so judge a smoothed curve or the loss per epoch. If you lower the learning rate and the curve suddenly drops, you've just lowered the noise floor.\n\n**Noise isn't only bad.** It can push a path off a saddle point, where the full gradient is almost 0. Many people also find that small batches lead to models that do better on new data. How strong this effect is, and why it occurs, is still debated.\n\n**Out of memory?** Compute the gradients of several small batches, average them, and then take one step. This is called gradient accumulation, and it acts like one large batch."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "The training loss is an average, so its gradient can be estimated from a random sample.",
                     "SGD takes one step per mini-batch. An epoch has $N/B$ steps.",
                     "The mini-batch gradient is right on average. Its noise falls like $1/\\sqrt{B}$.",
                     "Many cheap noisy steps usually beat a few exact ones.",
                     "With a constant rate, SGD stops at a noise floor. A falling rate lowers it.",
                     "Shuffle before every epoch.",
                     "If you change the batch size, check the learning rate again."],
                     "formulas": ["\\mathbf{g} = \\frac1B \\sum_{i \\in \\mathcal{B}} \\nabla \\ell_i(\\mathbf{w})",
                                  "\\mathbf{w} \\leftarrow \\mathbf{w} - \\alpha\\,\\mathbf{g}",
                                  "\\mathbb{E}[\\mathbf{g}] = \\nabla L(\\mathbf{w})",
                                  "\\text{noise} = \\frac{\\sigma}{\\sqrt{B}}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "One customer at a time, with the rate 1/k",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 2, "variable": "w", "answer": "6.0"},
                                      {"atStep": 4, "variable": "w", "answer": "5.0"}]}},
                {"id": "r-code-race", "type": "runnable-code", "title": "Same data, same epochs, different batch sizes",
                 "data": {"code": CODE_RACE, "editable": True, "packages": [], "expectedOutput": OUT_RACE}},
                {"id": "r-code-noise", "type": "runnable-code", "title": "Measuring the square-root rule",
                 "data": {"code": CODE_NOISE, "editable": True, "packages": [], "expectedOutput": OUT_NOISE}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["The gradient noise with batch size 32 is 6.",
                                    "The noise falls when the batch grows.",
                                    "So with batch size 64 the noise is 3.",
                                    "Twice the work per step gives half the noise."],
                          "errorLine": 2,
                          "explanation": "The noise falls with the *root* of the batch size: $6/\\sqrt2 \\approx 4.2$. For a noise of 3 you need four times the batch, 128."}},
                {"id": "r-matching", "type": "matching", "title": "Match the term to its meaning",
                 "data": {"left": ["Step", "Epoch", "Batch size", "Noise floor", "Unbiased"],
                          "right": ["One update of the weights", "One pass through all the data", "Examples used for one update", "Level where the loss keeps jittering", "Correct on average"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Steps per epoch = examples / batch size."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "What does \"stochastic\" mean here?", "back": "Each step uses a random part of the data."},
                     {"front": "Steps per epoch", "back": "$N/B$, rounded up if the last batch is smaller."},
                     {"front": "How do you halve the gradient noise?", "back": "Use four times the batch size."},
                     {"front": "Why shuffle?", "back": "So that every batch is a fair random sample of the data."},
                     {"front": "Constant rate: where does SGD end?", "back": "Dancing around the minimum, at the noise floor."},
                     {"front": "How do you get below the noise floor?", "back": "Lower the learning rate during training, or use larger batches."},
                     {"front": "Why not batches of one?", "back": "Very noisy, and they waste the hardware, which is fast with matrices."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain to a friend why it can be smarter to ask five random customers 200 times than to ask all 1,000 customers once.",
                          "minChars": 80,
                          "modelAnswer": "Both ways cost 1,000 questions. If you ask everyone first, you know the direction exactly, but you change the recipe only once. With groups of five, each answer is a bit off, but the groups are right on average, so 200 small changes together lead you most of the way. Near the perfect recipe the groups start to disagree, and then you should make smaller changes.",
                          "rubric": ["Same cost, but many more updates", "Small random groups are right on average", "Mentions the jitter near the minimum or smaller steps at the end"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "You train with $N = 60{,}000$ and $B = 60$ for 10 epochs. A colleague uses $B = 600$, also for 10 epochs. Who takes how many steps, and how do the noise levels compare?",
                 "solution": "You: 1,000 steps per epoch, 10,000 in total. Your colleague: 100 per epoch, 1,000 in total. The colleague's gradient noise is smaller by $\\sqrt{10} \\approx 3.2$. With ten times fewer steps, they'll probably need a larger learning rate or more epochs."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "The training loss fell quickly and has been jittering around 0.30 for ten epochs. What would you try first, and why?",
                 "solution": "Lower the learning rate, for example by a factor of 3 to 10. If the loss drops soon after, it was sitting on the noise floor. If nothing changes, the model itself may not be able to do better, or the path may be on a plateau."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "The data are sorted by date, and business doubled over the years. Someone trains without shuffling and finds that the model always ends up fitting the latest year best. Explain why.",
                 "solution": "The last batches of every epoch contain only recent data, and each step pulls the weights towards the batch it has just seen. After the last steps, the weights are tuned to the latest year. Shuffling mixes all years into every batch. (To *test* a forecast you must still keep the later data apart, see B1.)"},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "$N = 1200$ and $B = 32$. The last, smaller batch is used too. How many steps are there per epoch?",
                     "answer": "38", "tolerance": 0.001, "hint": "$1200/32 = 37.5$. Round up."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "Single-example gradients have the standard deviation 12. How large is the gradient noise for $B = 36$?",
                     "answer": "2", "tolerance": 0.001, "hint": "$\\sigma/\\sqrt{B}$."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "The three examples in a batch have the gradients $2$, $7$ and $-3$. What is the mini-batch gradient?",
                     "answer": "2", "tolerance": 0.001, "hint": "It's the average, not the sum."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "By which factor must you increase the batch size to make the gradient noise 3 times smaller?",
                     "answer": "9", "tolerance": 0.001, "hint": "$\\sqrt{\\text{factor}} = 3$."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "A schedule uses $\\alpha = \\frac{0.6}{1 + 0.5\\,k}$ in epoch $k$. What is the rate in epoch $k = 4$?",
                     "answer": "0.2", "tolerance": 0.001, "hint": "The denominator is 3."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `batches(items, size)`: cut a list into pieces of length `size`. The last piece may be shorter. (Shuffling comes in the Apply stage.)",
                     "initialCode": "def batches(items, size):\n    # TODO\n    pass\n\nprint(batches([1, 2, 3, 4, 5, 6, 7], 3))",
                     "solution": "def batches(items, size):\n    return [items[i:i + size] for i in range(0, len(items), size)]\n\nprint(batches([1, 2, 3, 4, 5, 6, 7], 3))",
                     "expected": "[[1, 2, 3], [4, 5, 6], [7]]",
                     "tests": "assert batches([1, 2, 3, 4, 5, 6, 7], 3) == [[1, 2, 3], [4, 5, 6], [7]], 'keep the shorter last piece'\nassert batches([1, 2, 3, 4], 2) == [[1, 2], [3, 4]], 'no empty piece at the end'\nassert batches([1, 2], 5) == [[1, 2]]\nassert batches([], 3) == []",
                     "hints": ["`range(0, len(items), size)` gives the start of each piece.", "A slice that runs past the end is simply shorter."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Loss curves of SGD jitter. Write `smooth(values, window)`: replace each value by the mean of itself and up to `window - 1` values before it. Round to 2 decimals.",
                     "initialCode": "def smooth(values, window):\n    # TODO\n    pass\n\nprint(smooth([8, 4, 6, 2], 2))",
                     "solution": "def smooth(values, window):\n    out = []\n    for i in range(len(values)):\n        part = values[max(0, i - window + 1):i + 1]\n        out.append(round(sum(part) / len(part), 2))\n    return out\n\nprint(smooth([8, 4, 6, 2], 2))",
                     "expected": "[8.0, 6.0, 5.0, 4.0]",
                     "tests": "assert smooth([8, 4, 6, 2], 2) == [8, 6, 5, 4]\nassert smooth([8, 4, 6, 2], 1) == [8, 4, 6, 2], 'window 1 changes nothing'\nassert smooth([8, 4, 6, 2], 10) == [8, 6, 6, 5], 'at the start, average only the values you have'\nassert smooth([3, 3, 3], 2) == [3, 3, 3]",
                     "hints": ["The start of the slice must not become negative: `max(0, i - window + 1)`."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Your data set grows from 1 million to 10 million examples. What happens to the cost of a single SGD step with $B = 64$?",
                     "options": ["It grows by a factor of 10", "It grows by a factor of $\\sqrt{10}$", "It stays the same", "It becomes smaller"], "correctAnswer": 2,
                     "explanation": "A step only looks at 64 examples. An epoch takes ten times as long, though."},
                    {"id": "pcon-2", "question": "Where do the gradients of different mini-batches disagree most about the direction?",
                     "options": ["Close to the minimum", "Far away from the minimum", "Everywhere equally", "Only in the first epoch"], "correctAnswer": 0,
                     "explanation": "Near the minimum the full gradient is almost 0, so the noise decides the direction."},
                    {"id": "pcon-3", "question": "You double the batch size and keep the number of epochs. What happens to the number of steps?",
                     "options": ["It doubles", "It halves", "It stays the same", "It falls by $\\sqrt2$"], "correctAnswer": 1,
                     "explanation": "Steps per epoch are $N/B$."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? Select all.",
             "options": ["The mini-batch gradient equals the full gradient on average", "One epoch always means one update of the weights", "With a constant learning rate, SGD usually keeps jittering around the minimum", "Doubling the batch size halves the gradient noise", "Data should be shuffled before every epoch"],
             "correctAnswer": [0, 2, 4],
             "explanation": "An epoch has $N/B$ updates, and doubling the batch reduces the noise only by $\\sqrt2$."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "$N = 5000$, $B = 50$, 3 epochs. How many updates of the weights are there in total?",
             "correctAnswer": "300", "tolerance": 0.001,
             "explanation": "$5000/50 = 100$ per epoch, times 3."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "Every single SGD step reduces the loss on the full training set, as long as the learning rate is small enough.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: a mini-batch can point the wrong way, especially near the minimum. Then even a tiny step raises the full loss. SGD goes down on average, not at every step."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "The gradients of single examples have the standard deviation 8. What is the gradient noise for $B = 16$?",
             "correctAnswer": "2", "tolerance": 0.001,
             "explanation": "$8/\\sqrt{16} = 2$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "Why does SGD usually get further than full-batch gradient descent for the same amount of computation?",
             "options": ["Its gradients are more accurate", "It uses a better loss function", "It needs no learning rate", "It takes many more steps, and the errors of the single steps largely average out"], "correctAnswer": 3,
             "explanation": "Each step is less accurate, but there are $N/B$ times as many."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "The four examples in a mini-batch have the gradients $2$, $-4$, $5$ and $9$. Which gradient does SGD use for the step?",
             "correctAnswer": "3", "tolerance": 0.001,
             "explanation": "The average: $\\frac{2 - 4 + 5 + 9}{4} = 3$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "The features and labels are shuffled before each epoch, but the model learns nothing useful. What's wrong?",
             "code": "for epoch in range(epochs):\n    X = X[rng.permutation(n)]\n    y = y[rng.permutation(n)]\n    for i in range(0, n, B):\n        w = w - lr * grad(w, X[i:i+B], y[i:i+B])",
             "options": ["Shuffling should happen only once", "`X` and `y` are shuffled in two different orders, so rows no longer match their labels; draw one permutation and use it for both", "The learning rate must be negative", "`range(0, n, B)` skips the first batch"], "correctAnswer": 1,
             "explanation": "Use `order = rng.permutation(n)`, then `X[order]` and `y[order]`. This bug gives no error message."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "The loss falls quickly, then jitters around 0.4. You divide the learning rate by 10, and within one epoch the loss drops to 0.25. What was going on?",
             "options": ["The model was too small", "The data contained errors", "Training was sitting on the noise floor of the larger learning rate", "The batch size was too large"], "correctAnswer": 2,
             "explanation": "Smaller steps mean less jumping around the minimum. That's why learning rate schedules lower the rate over time."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the parts of one epoch of mini-batch SGD.",
             "items": ["Take a step against the average gradient", "Shuffle the data", "Compute the average gradient on the current batch", "Take the next batch of $B$ examples"],
             "correctAnswer": [1, 3, 2, 0],
             "explanation": "Shuffle once per epoch, then repeat batch, gradient and step until all the data is used."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"How does the batch size affect training?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Small batches give more updates per epoch but noisier gradients; the noise falls like $1/\\sqrt{B}$, so very large batches bring little extra accuracy",
                               "Hardware: a GPU handles many examples in parallel, so moderate batches cost little extra time, up to the memory limit",
                               "It interacts with the learning rate: larger batches often allow a larger rate, and small batches or large rates raise the noise floor"],
             "explanation": "Noise, hardware, and the link to the learning rate."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**SGD against full-batch gradient descent.** You have 1,000 days of data from the chai stall and fit a linear regression. Every method may look at the data equally often. Who gets there first?\n\n1. `grad` and `minibatches`: the mean gradient for any set of rows, and a fair random split of the data.\n2. `sgd`: the training loop, with a learning rate that can fall from epoch to epoch. With one batch that holds all rows, it must be exactly plain gradient descent.\n3. `epochs_to_reach` and `gradient_noise`: compare the batch sizes, and check the square-root rule on your own data.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Gradient and batches", "description": "Mean gradient, shuffled rows.", "tests": M1_TESTS},
                {"id": "m2", "title": "The training loop", "description": "Epochs, steps and a falling rate.", "tests": M2_TESTS},
                {"id": "m3", "title": "Compare", "description": "Epochs needed, and measured noise.", "tests": M3_TESTS},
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
