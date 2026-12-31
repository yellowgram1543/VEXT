"""
Generates C1.4 "Why Hidden Layers Work" (topics as in Goodfellow Ch. 6 and Géron Ch. 10, written in our own words).

Run from the repo root:
    python3 scripts/content/neural-networks/c1_4_why_hidden_layers.py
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
OUT = os.path.join(ROOT, "src", "content", "modules", "neural-networks", "chapters", "04-why-hidden-layers-work.json")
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
relu = lambda z: max(0, z)
sig = lambda z: 1 / (1 + math.exp(-z))
line3 = lambda x: 1 + 2 * relu(x) - 3 * relu(x - 1) + 3 * relu(x - 2)
assert [line3(x) for x in (0, 1, 2, 4)] == [1, 3, 2, 6] and line3(3) == 4
tent = lambda x: relu(x) - 2 * relu(x - 1) + relu(x - 2)
assert [tent(x) for x in (-1, 0, 0.5, 1, 1.5, 2, 5)] == [0, 0, 0.5, 1, 0.5, 0, 0]
block = lambda x: sig(20 * (x - 1)) - sig(20 * (x - 2))
assert [round(block(x), 2) for x in (0, 1, 1.5, 2, 3)] == [0, 0.5, 1, 0.5, 0]
# x^2 with straight pieces: the largest gap is 1 / (4 n^2)
for _n in (1, 2, 4, 10):
    _g, _k = np.linspace(0, 1, 40001), np.linspace(0, 1, _n + 1)
    assert abs(np.abs(np.interp(_g, _k, _k**2) - _g**2).max() - 1 / (4 * _n**2)) < 1e-6
fold = lambda x: 2 * relu(x) - 4 * relu(x - 0.5)
assert [fold(x) for x in (0, 0.25, 0.5, 0.75, 1)] == [0, 0.5, 1, 0.5, 0]
assert [fold(fold(x)) for x in (1 / 8, 3 / 8, 5 / 8, 7 / 8)] == [0.5] * 4 and fold(fold(fold(1 / 8))) == 1
assert 4 + 9 * 6 + 3 == 61 and 3 * 1023 + 1 == 3070 and 2**10 == 1024
_f = lambda x: np.sin(2 * np.pi * x)
_g = np.linspace(0, 1, 2001)
from sklearn.neural_network import MLPClassifier, MLPRegressor
LEARN, _x = [], np.linspace(0, 1, 200)
for _n in (4, 8, 16, 32):
    _k = np.linspace(0, 1, _n + 1)
    _built = np.abs(np.interp(_g, _k, _f(_k)) - _f(_g)).max()
    _e = sorted(np.abs(MLPRegressor(hidden_layer_sizes=(_n,), solver="lbfgs", max_iter=2000, random_state=s, alpha=0).fit(_x[:, None], _f(_x)).predict(_g[:, None]) - _f(_g)).max() for s in range(20))
    LEARN.append([str(_n), f"{_built:.3f}", f"{_e[0]:.2f}", f"{_e[10]:.2f}"])
print("learn", LEARN)
assert [r[1] for r in LEARN] == ["0.211", "0.070", "0.019", "0.005"] and float(LEARN[0][3]) > 0.8 and float(LEARN[3][3]) < 0.1
_r = np.random.default_rng(0)
_board = lambda X: ((np.floor(X[:, 0] * 4) + np.floor(X[:, 1] * 4)) % 2).astype(int)
_A = _r.uniform(size=(4000, 2)); _B = _r.uniform(size=(4000, 2))
_acc = lambda L: 100 * np.mean([MLPClassifier(L, max_iter=150, learning_rate_init=0.005, random_state=s).fit(_A * 2 - 1, _board(_A)).score(_B * 2 - 1, _board(_B)) for s in range(4)])
BOARD = [["about 500 numbers"] + [f"{_acc(L):.0f}%" for L in ((130,), (20, 20), (14, 14, 14), (12,) * 4)], ["about 2,000 numbers"] + [f"{_acc(L):.0f}%" for L in ((520,), (42, 42), (30, 30, 30), (25,) * 4)]]
print("board", BOARD)
assert all(90 <= int(v[:-1]) <= 98 for r in BOARD for v in r[1:])

TRACE_CODE = """x = 0.375
h1 = max(0, x)
h2 = max(0, x - 0.5)
once = 2 * h1 - 4 * h2
h1 = max(0, once)
h2 = max(0, once - 0.5)
twice = 2 * h1 - 4 * h2"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {x: (list(q) if isinstance(q, list) else q) for x, q in ns.items() if x != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[3]["vars"]["once"] == 0.75 and TRACE[6]["vars"]["twice"] == 0.5
for step, note in zip(TRACE, ["A place on the paper strip, left of the middle.", "The first neuron passes x on.", "The second neuron is still silent.", "After the first fold: twice as far.", "The second layer gets this value.", "Now its second neuron speaks: we're past the middle.", "It turns the direction round. So the point is on its way back."]):
    step["note"] = note

CODE_BUILD = """import math

def corner_network(xs, ys):
    slopes = [(y2 - y1) / (x2 - x1) for x1, x2, y1, y2 in zip(xs, xs[1:], ys, ys[1:])]
    changes = [slopes[0]] + [b - a for a, b in zip(slopes, slopes[1:])]     # one neuron per change of direction
    return lambda x: ys[0] + sum(v * max(0, x - start) for v, start in zip(changes, xs))

target = lambda x: math.sin(2 * math.pi * x)
print('neurons   largest error between 0 and 1')
for n in (2, 4, 8, 16, 32, 64):
    xs = [i / n for i in range(n + 1)]
    net = corner_network(xs, [target(x) for x in xs])
    error = max(abs(net(i / 2000) - target(i / 2000)) for i in range(2001))
    print(f'{n:>7}   {error:.4f}')

print('and outside? (64 neurons)')
for x in (1.0, 1.25, 1.5, 2.0):
    print(f'   x = {x:<5} truth {target(x):>5.2f}   network {net(x):>6.2f}')"""

CODE_FOLD = """def fold(x):                                   # two ReLU neurons
    return 2 * max(0, x) - 4 * max(0, x - 0.5)

def pieces(f, steps=4096):                     # how often does the direction change?
    y = [f(i / steps) for i in range(steps + 1)]
    slopes = [b - a for a, b in zip(y, y[1:])]
    return 1 + sum(abs(a - b) > 1e-9 for a, b in zip(slopes, slopes[1:]))

print('folds  neurons  straight pieces  neurons needed with ONE hidden layer')
for k in range(1, 9):
    def deep(x):
        for _ in range(k):
            x = fold(x)
        return x
    p = pieces(deep)
    print(f'{k:>5} {2 * k:>8} {p:>16} {p - 1:>12}')"""

OUT_BUILD, OUT_FOLD = run(CODE_BUILD), run(CODE_FOLD)
print(OUT_BUILD, OUT_FOLD, sep="\n")

APPLY_STARTER = '''import numpy as np


def corner_network(xs, ys):
    # TODO: a hidden layer with one ReLU neuron per straight piece, through all the points. xs is increasing.
    # n + 1 points -> n neurons. All the weights are 1, and neuron i wakes up at xs[i].
    # v: the first slope, and then the CHANGES of the slope. c: the height at the first point.
    # Return W (n x 1), b (n), v (n), c
    pass


def predict(x, net):
    # TODO: x is a 1-D array. Make a column out of it, then: hidden layer with ReLU, and the weighted sum with v and c.
    pass


def neurons_needed(f, lo, hi, tolerance, most=300):
    # TODO: the smallest number of neurons (1, 2, 3, ...), evenly spread corners from lo to hi,
    # so that the largest error on np.linspace(lo, hi, 2001) is at most tolerance. If even `most` isn't enough: None
    pass


def fold_layers(k):
    # TODO: k hidden layers with 2 neurons each, then the output layer: a list of k + 1 pairs (W, b).
    # One fold: 2 * relu(x) - 4 * relu(x - 0.5). The next layer gets the two hidden values, and not x!
    pass


def run_deep(x, layers):
    # TODO: x is a 1-D array. ReLU after every layer except the last one. Return a 1-D array.
    pass


def count_pieces(f, lo=0.0, hi=1.0, steps=4096):
    # TODO: calculate f at steps + 1 places, and count how often the slope changes (by more than 1e-6). Pieces = changes + 1
    pass


target = lambda x: np.sin(2 * np.pi * x)
net = corner_network(np.array([0, 1, 2, 4.0]), np.array([1, 3, 2, 6.0]))
if net is not None and predict(np.array([0.0]), net) is not None:
    print("through the four points:", predict(np.array([0, 1, 2, 3, 4.0]), net), " weights at the end:", net[2])
    if neurons_needed(target, 0, 1, 0.5) is not None:
        for tolerance in (0.1, 0.01, 0.001):
            print(f"error at most {tolerance}: {neurons_needed(target, 0, 1, tolerance)} neurons")
if fold_layers(1) is not None and run_deep(np.array([0.25]), fold_layers(1)) is not None:
    print("folded twice:", run_deep(np.linspace(0, 1, 9), fold_layers(2)))
    if count_pieces(abs) is not None:
        for k in (1, 3, 5, 10):
            print(f"{k:>2} layers, {2 * k:>2} neurons: {count_pieces(lambda x: run_deep(x, fold_layers(k)))} pieces")
'''
M1_TESTS = """import numpy as np
_n = corner_network(np.array([0, 1, 2, 4.0]), np.array([1, 3, 2, 6.0]))
assert _n is not None, 'corner_network returns nothing yet'
_W, _b, _v, _c = _n
assert np.shape(_W) == (3, 1) and np.shape(_b) == (3,) and np.shape(_v) == (3,), '4 points need 3 neurons. W has one row per neuron'
assert np.allclose(_v, [2, -3, 3]), 'the first slope is 2, then come the CHANGES: -1 - 2 = -3 and 2 - (-1) = 3'
assert np.allclose(_b, [0, -1, -2]) and np.isclose(_c, 1)
_p = predict(np.array([0, 0.5, 1, 2, 3, 4.0]), _n)
assert _p is not None, 'predict returns nothing yet'
assert np.shape(_p) == (6,) and np.allclose(_p, [1, 2, 3, 2, 4, 6])
_xs, _ys = np.array([-2, -0.5, 0.25, 3.0]), np.array([4, 1, 1, -3.0])
assert np.allclose(predict(_xs, corner_network(_xs, _ys)), _ys), 'the points do not have to be evenly spread'"""
M2_TESTS = """import numpy as np
_q = lambda x: x ** 2
_n = neurons_needed(_q, 0, 1, 0.0626)
assert _n is not None, 'neurons_needed returns nothing yet'
assert _n == 2, 'with n pieces, the largest error for x^2 is 1 / (4 n^2)'
assert neurons_needed(_q, 0, 1, 0.0101) == 5 and neurons_needed(_q, 0, 1, 0.3) == 1
assert neurons_needed(_q, -1, 3, 0.17) == 5, 'use lo and hi for the corners and for the test places'
assert neurons_needed(_q, 0, 1, 0.0001, most=20) is None and neurons_needed(_q, 0, 1, 0.000626, most=20) == 20"""
M3_TESTS = """import numpy as np
_l = fold_layers(3)
assert _l is not None, 'fold_layers returns nothing yet'
assert [np.shape(W) for W, b in _l] == [(2, 1), (2, 2), (2, 2), (1, 2)], 'three hidden layers and the output layer'
_t = lambda x: 1 - np.abs(2 * x - 1)
_x = np.linspace(0, 1, 33)
_y = run_deep(_x, fold_layers(1))
assert _y is not None, 'run_deep returns nothing yet'
assert np.shape(_y) == (33,) and np.allclose(_y, _t(_x)) and np.allclose(run_deep(_x, _l), _t(_t(_t(_x))))
_two = [(np.array([[1.0], [-1.0]]), np.array([0.0, 0.0])), (np.array([[-1.0, -1.0]]), np.array([2.0]))]
assert np.allclose(run_deep(np.array([-3.0, 1.0]), _two), [-1, 1]), 'no ReLU after the last layer'
_c = count_pieces(lambda x: np.abs(x - 0.5))
assert _c is not None, 'count_pieces returns nothing yet'
assert _c == 2 and count_pieces(lambda x: 3 * x) == 1 and count_pieces(lambda x: np.abs(x), -1, 1) == 2
assert count_pieces(lambda x: run_deep(x, fold_layers(6))) == 64"""
_sol = open(os.path.join(HERE, "solutions", "04-why-hidden-layers-work.apply.py"), encoding="utf-8").read()
for _q in (M1_TESTS, M2_TESTS, M3_TESTS):
    run(_sol + "\n" + _q)
print(run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("target = lambda"):]))

_node = lambda i, x, y, t, c: {"id": i, "x": x, "y": y, "label": t, "type": "circle", "size": 54 if len(t) > 3 else 40, "color": c}
_edge = lambda a, b, w: {"from": a, "to": b, "label": w, "color": PURPLE if not w.startswith("-") else ORANGE, "width": 1 + 0.25 * min(4, abs(float(w))), "opacity": 0.75}

NETWORK = {"layout": "manual", "viewBox": {"x": 0, "y": 0, "width": 460, "height": 270},
           "nodes": [_node("x", 50, 135, "x", BLUE), _node("h1", 230, 45, "from 0", PURPLE), _node("h2", 230, 135, "from 1", PURPLE), _node("h3", 230, 225, "from 2", PURPLE), _node("y", 400, 135, "tent", "#330C2F")],
           "edges": [_edge("x", "h1", "1"), _edge("x", "h2", "1"), _edge("x", "h3", "1"), _edge("h1", "y", "1"), _edge("h2", "y", "-2"), _edge("h3", "y", "1")]}
TENT = lambda m: f"(abs(x - {m - 1}) - 2*abs(x - {m}) + abs(x - {m + 1}))/2"
F1 = "1 - abs(2*x - 1)"
F2 = f"1 - abs(2*({F1}) - 1)"
F3 = f"1 - abs(2*({F2}) - 1)"
P1 = "1 - abs(2*p - 1)"
P2 = f"1 - abs(2*({P1}) - 1)"
P3 = f"1 - abs(2*({P2}) - 1)"
chapter = {
    "id": "nn-universal",
    "slug": "04-why-hidden-layers-work",
    "title": "Why Hidden Layers Work",
    "glossary": [
        {"term": "corner", "definition": "The place where a ReLU neuron wakes up, and the network's curve changes its direction."},
        {"term": "bump", "definition": "A small hill that is 0 everywhere else. Two or three neurons are enough to build one."},
        {"term": "universal approximation theorem", "definition": "One hidden layer with enough neurons can follow any continuous function on a bounded region as closely as you like."},
        {"term": "width", "definition": "How many neurons there are in a layer."},
        {"term": "depth", "definition": "How many layers stand one behind the other."},
        {"term": "folding", "definition": "A layer can lay different places of the input on top of each other. What comes after it then happens at all these places at once."},
    ],
    "stages": {
        "understand": {"blocks": [
            {"id": "u-story", "type": "story", "title": "The Paper Garland",
             "content": "Tomorrow is the festival, and Meena wants a paper garland for the stall, with a beautiful edge: up, down, up, down, 32 points in a row.\n\nThe helper takes a pair of scissors and starts. One cut up, one cut down. Scissors can only cut *straight*, but after a few cuts, there's a zigzag. \"I can cut any edge like this,\" he says proudly. \"Even a round one! I only have to make the cuts short enough.\"\n\nHe's right. But after an hour, he's only at point 19, and his hand hurts.\n\nThe niece takes a second strip. She folds it in the middle, and again, and again, five times in all. Then she cuts *one single* point, and unfolds the paper. There are 32 of them, all the same.\n\n\"That's cheating,\" says the helper.\n\n\"No,\" says the niece. \"You cut 32 points next to each other. I folded five times, *one after the other*.\"\n\nMeena hangs up both garlands. And you've just seen the two reasons why hidden layers work: **many small straight pieces can follow any curve**, and **layers one behind the other can fold**."},
            {"id": "u-map", "type": "callout", "data": {"variant": "key-idea", "label": "The question of this chapter",
             "body": "A neuron can only calculate a weighted sum and bend it once. How can a network of such simple parts recognise faces or translate texts? We'll build the answer by hand, without any training:\n\n1. **One neuron, one corner:** drawing a curve with straight pieces.\n2. **Bumps:** the building blocks for any shape.\n3. **The great theorem:** what a network *can* do, and what the theorem *doesn't* promise.\n4. **Folding:** why several layers can do more than one large one.\n5. **Wide or deep?** What this means for real networks.\n\nYou need ReLU (C1.3) and the hidden layer (C1.2). A good place for a break is after part 3."}},
            {"id": "u-corner", "type": "callout", "data": {"variant": "definition", "label": "Part 1: One neuron, one corner",
             "body": "Take a network with a single input $x$. A hidden ReLU neuron calculates $\\max(0, x - s)$. It sleeps until $x = s$, and from there on, it rises with the slope 1.\n\nThe output multiplies it by a weight $v$. So this neuron says:\n\n\"From the place $s$ on, change the slope by $v$.\"\n\nThat's all it can do: *one* **[[corner]]**, at one place, with one strength. With several neurons, the output is\n\n$$f(x) = c + v_1 \\max(0, x - s_1) + v_2 \\max(0, x - s_2) + \\dots$$\n\nA line that changes its direction at each $s_i$: a zigzag, like the edge that the helper cuts."}},
            {"id": "u-we-road", "type": "worked-example", "title": "Walk along the network",
             "data": [
                 {"label": "The network", "content": "$f(x) = 1 + 2\\max(0, x) - 3\\max(0, x - 1) + 3\\max(0, x - 2)$. Three hidden neurons. They wake up at 0, 1 and 2."},
                 {"label": "From 0 to 1", "content": "Only the first one is awake. The slope is $2$. From the height 1, we climb to $3$."},
                 {"label": "From 1 to 2", "content": "The second one joins in. The slope is now $2 - 3 = -1$. Down to $2$."},
                 {"label": "From 2 on", "content": "All three are awake: $2 - 3 + 3 = 2$. Up again: $f(3) = 4$, and $f(4) = 6$."},
                 {"label": "Check with the formula", "content": "$f(4) = 1 + 2 \\cdot 4 - 3 \\cdot 3 + 3 \\cdot 2 = 1 + 8 - 9 + 6 = 6$ ✓."}],
             "meta": {"insight": "The slope at a place is the *sum of the weights of all the neurons that are awake there*. So read a network from left to right: who wakes up, and what do they change?"}},
            {"id": "u-we-reverse", "type": "worked-example", "title": "Now backwards: from the points to the network",
             "data": [
                 {"label": "The wish", "content": "Meena has counted the queue: 1 person at the start, 3 after one hour, 2 after two hours, and 6 after four. The network should go *exactly* through these four points."},
                 {"label": "The slopes", "content": "$\\frac{3 - 1}{1 - 0} = 2$. Then $\\frac{2 - 3}{2 - 1} = -1$. Then $\\frac{6 - 2}{4 - 2} = 2$."},
                 {"label": "The first weight", "content": "It's simply the first slope: $v_1 = 2$."},
                 {"label": "All the others", "content": "They are the *changes* of the slope: $v_2 = -1 - 2 = -3$, and $v_3 = 2 - (-1) = 3$."},
                 {"label": "The start", "content": "The bias of the output is the first height: $c = 1$."},
                 {"label": "Finished", "content": "It's the network from the last example! And nobody has trained anything."}],
             "meta": {"insight": "Four points, three pieces, three neurons. In general, $n$ neurons are enough to hit $n + 1$ points exactly. That's a first sign of how powerful hidden layers are, and also of how easily they can memorize."}},
            {"id": "u-viz-corners", "type": "visualizer", "title": "Three neurons draw a line", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": -1, "max": 5, "label": "input x"}, "y": {"min": -3, "max": 9, "label": "output of the network"},
                "params": [{"name": "a", "min": -4, "max": 4, "step": 0.5, "value": 2, "label": "weight of neuron 1 (wakes up at 0)"}, {"name": "b", "min": -6, "max": 6, "step": 0.5, "value": -3, "label": "weight of neuron 2 (wakes up at 1)"}, {"name": "c", "min": -6, "max": 6, "step": 0.5, "value": 3, "label": "weight of neuron 3 (wakes up at 2)"}],
                "functions": [{"expr": "1 + a*(x + abs(x))/2 + b*(x - 1 + abs(x - 1))/2 + c*(x - 2 + abs(x - 2))/2", "label": "all three together", "color": PURPLE}, {"expr": "1 + a*(x + abs(x))/2", "label": "only the first neuron", "color": GREY, "dashed": True}],
                "points": [{"x": "0", "y": "1", "label": "at 0", "color": ORANGE}, {"x": "1", "y": "1 + a", "label": "at 1", "color": ORANGE}, {"x": "2", "y": "1 + 2*a + b", "label": "at 2", "color": ORANGE}],
                "instructions": "Set the second weight to 0: the corner at 1 disappears, and that neuron is useless. Then try to make a hill that comes back to the height 1 and *stays* there: with $2$, what must the other two weights be? (Solution: $-4$ and $2$. You'll meet this pattern again in a moment.)"}}},
            {"id": "u-qc-corner", "type": "quick-check", "data": {"question": "Up to $x = 5$, a curve rises with the slope $2$. From there on, it should fall with the slope $-1$. Which output weight does the neuron need that wakes up at 5?", "format": "numeric", "answer": "-3", "tolerance": 0.001,
             "explanation": "It has to *change* the slope from $2$ to $-1$, so by $-3$. The first neuron is still awake and goes on adding its 2."}},
            {"id": "u-bump", "type": "callout", "data": {"variant": "definition", "label": "Part 2: Bumps, the bricks for everything",
             "body": "Corners have one disadvantage: each one changes *everything* to its right. It would be handier to have building blocks that work only at *one* place: a **[[bump]]**, so a little hill that's 0 everywhere else.\n\nWith bumps, drawing is child's play: \"At the place 3, I need the height 5? Then I put a bump with the height 5 there.\" And the neighbours don't notice anything.\n\nHow many neurons does a bump need?\n\n- With **ReLU**: three. Up, down, stop.\n- With the **sigmoid**: two. One switches on, and one switches off again."}},
            {"id": "u-net", "type": "visualizer", "title": "A tent made of three neurons", "data": {"lens": "graph", "visualizerData": NETWORK}},
            {"id": "u-we-tent", "type": "worked-example", "title": "A tent, calculated",
             "data": [
                 {"label": "The network in the picture", "content": "$t(x) = \\max(0, x) - 2\\max(0, x - 1) + \\max(0, x - 2)$. The three neurons wake up at 0, 1 and 2."},
                 {"label": "On the left", "content": "$t(-1) = 0$. Everybody is asleep."},
                 {"label": "Going up", "content": "$t(0.5) = 0.5$, and $t(1) = 1$: the top."},
                 {"label": "Going down", "content": "$t(1.5) = 1.5 - 2 \\cdot 0.5 = 0.5$. The slope is $1 - 2 = -1$."},
                 {"label": "On the right", "content": "$t(2) = 2 - 2 = 0$. And $t(5) = 5 - 8 + 3 = 0$. All three are shouting, but they cancel out."}],
             "meta": {"insight": "The weights $1, -2, 1$ add up to 0. That's why the slope is 0 again at the end. And where the neighbouring tents overlap, they share their corners, so many tents need far fewer than three neurons each."}},
            {"id": "u-we-block", "type": "worked-example", "title": "A block made of two sigmoids",
             "data": [
                 {"label": "A steep step", "content": "$\\sigma(20(x - 1))$ is practically 0 on the left of 1, and practically 1 on the right. The large weight 20 makes the sigmoid steep."},
                 {"label": "A second one, a little later", "content": "$\\sigma(20(x - 2))$ does the same thing at 2."},
                 {"label": "Subtract", "content": "$g(x) = \\sigma(20(x - 1)) - \\sigma(20(x - 2))$."},
                 {"label": "Before, inside, after", "content": "$g(0) \\approx 0 - 0 = 0$. $g(1.5) \\approx 1 - 0 = 1$. $g(3) \\approx 1 - 1 = 0$."},
                 {"label": "At the edges", "content": "$g(1) \\approx 0.5$ and $g(2) \\approx 0.5$. So it isn't perfectly rectangular, but with larger weights, it gets as close as you like."}],
             "meta": {"insight": "Two switches: \"light on\" at 1, and \"light off\" at 2. This also explains why the first proofs of this chapter's great theorem were written for sigmoids."}},
            {"id": "u-viz-block", "type": "visualizer", "title": "Build a block, and make it sharp", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": 0, "max": 5, "label": "input x"}, "y": {"min": -1.2, "max": 2.2, "label": "output"},
                "params": [{"name": "k", "min": 1, "max": 40, "step": 1, "value": 6, "label": "steepness (the hidden weight)"}, {"name": "l", "min": 0, "max": 2.4, "step": 0.1, "value": 1, "label": "on at"}, {"name": "r", "min": 2.5, "max": 5, "step": 0.1, "value": 3, "label": "off at"}, {"name": "h", "min": -1, "max": 2, "step": 0.1, "value": 1.5, "label": "height (the output weight)"}],
                "functions": [{"expr": "h/(1 + exp(0 - k*(x - l))) - h/(1 + exp(0 - k*(x - r)))", "label": "the block", "color": PURPLE}, {"expr": "1/(1 + exp(0 - k*(x - l)))", "label": "switch on", "color": BLUE, "dashed": True}, {"expr": "0 - 1/(1 + exp(0 - k*(x - r)))", "label": "switch off", "color": ORANGE, "dashed": True}],
                "instructions": "Three numbers, three jobs: the hidden weight makes the edges steep, the biases decide *where* the block stands, and the output weight decides *how high* it is. Set the steepness to 1. Now it's no longer a block, but a soft hill, and it isn't even as high as you wanted. Then set it to 40."}}},
            {"id": "u-viz-tents", "type": "visualizer", "title": "Your turn: follow the wave with four tents", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": 0, "max": 5, "label": "input x"}, "y": {"min": -2.6, "max": 2.6, "label": "output"},
                "params": [{"name": "a", "min": -2.5, "max": 2.5, "step": 0.1, "value": 0.5, "label": "tent at 1"}, {"name": "b", "min": -2.5, "max": 2.5, "step": 0.1, "value": 0.5, "label": "tent at 2"}, {"name": "c", "min": -2.5, "max": 2.5, "step": 0.1, "value": 0.5, "label": "tent at 3"}, {"name": "d", "min": -2.5, "max": 2.5, "step": 0.1, "value": 0.5, "label": "tent at 4"}],
                "functions": [{"expr": "2*sin(1.256637*x)", "label": "the curve you want", "color": ORANGE, "dashed": True}, {"expr": f"a*({TENT(1)}) + b*({TENT(2)}) + c*({TENT(3)}) + d*({TENT(4)})", "label": "your network", "color": PURPLE}],
                "instructions": "Each slider lifts only *one* place. Put your line on the wave. (About $1.9$, $1.2$, $-1.2$, $-1.9$.) At the four places, you hit it exactly. Where's the largest gap that remains? Where the wave is *bent* the most, and not where it's steepest. There, you'd need more tents."}}},
            {"id": "u-we-error", "type": "worked-example", "title": "How good does it get, with more neurons?",
             "data": [
                 {"label": "The task", "content": "Follow the curve $x^2$ between 0 and 1 with straight pieces of equal length that start and end on the curve."},
                 {"label": "One piece", "content": "The straight line from $(0, 0)$ to $(1, 1)$. The gap is largest in the middle: $0.5 - 0.25 = 0.25$."},
                 {"label": "Two pieces", "content": "From 0 to $0.5$, the line reaches $0.125$ at $x = 0.25$. The curve is at $0.0625$ there. So the gap is $0.0625$: a quarter of what it was."},
                 {"label": "The pattern", "content": "With $n$ pieces, the gap is $\\frac{1}{4n^2}$. Ten pieces: $0.0025$."},
                 {"label": "In words", "content": "Twice as many neurons make the error *four times* smaller. For a hundredth of the error, you need ten times as many neurons."}],
             "meta": {"insight": "This pattern holds for every smooth curve, not only for $x^2$: if you zoom in far enough, every smooth curve looks like a tiny piece of a parabola."}},
            {"id": "u-theorem", "type": "callout", "data": {"variant": "theorem", "label": "Part 3: The great theorem",
             "body": "The **[[universal approximation theorem]]** says:\n\nTake any continuous function on a bounded region, and any tolerance, no matter how small. Then there's a network with **one** hidden layer that stays within this tolerance *everywhere* in the region, if only the layer is wide enough.\n\nIt holds for any number of inputs, and for practically every bend: the sigmoid, tanh, ReLU (for all that aren't polynomials).\n\nThat's a remarkable sentence. A linear model can only make planes, however much data you have. A network with a hidden layer has *no* shape that's out of its reach in principle.",
             "proof": "For one input, you've practically seen the proof already. A continuous function on a closed interval is *uniformly* continuous: for every tolerance $\\varepsilon$, there's a distance $\\delta$, so that the function changes by less than $\\varepsilon$ over any stretch shorter than $\\delta$. Cut the interval into pieces shorter than $\\delta$, and connect the points on the curve with straight lines. On each piece, both the line and the curve stay within $\\varepsilon$ of the left end, so they're less than $2\\varepsilon$ apart. And this zigzag is a ReLU network with one neuron per piece. For several inputs, one needs more tools, but the idea is the same."}},
            {"id": "u-promise", "type": "callout", "data": {"variant": "warning", "label": "What the theorem does NOT say",
             "body": "It's quoted often, and often wrongly. Read the small print:\n\n- **How many neurons?** \"Enough\" can be ridiculously many.\n- **How do you find the weights?** It only says that they *exist*. It doesn't say that training finds them.\n- **What about new data?** A network that hits all the training points can be wrong in between (overfitting, B1.3).\n- **What about outside?** It only holds *within* the region.\n\nIt's like the sentence \"With enough letters, you can write any novel.\" True! But it doesn't make you a novelist."}},
            {"id": "u-we-outside", "type": "worked-example", "title": "Outside the region, all bets are off",
             "data": [
                 {"label": "The network", "content": "It has 64 hidden neurons, and follows one wave of $\\sin(2\\pi x)$ between 0 and 1. The largest error is $0.0012$. Excellent!"},
                 {"label": "At x = 1.25", "content": "The wave would be at its top again: $1$. The network says $1.57$."},
                 {"label": "At x = 1.5", "content": "The truth is $0$, and the network says $3.14$."},
                 {"label": "At x = 2", "content": "The truth is $0$ again. The network says $6.27$."},
                 {"label": "Why?", "content": "After the last corner, no neuron wakes up any more. So nothing changes the slope, and the line goes straight on for ever."}],
             "meta": {"insight": "Every ReLU network is a straight line far away from the data. It has *no idea* that the wave repeats itself. It has only learned the piece that it was shown."}},
            {"id": "u-table-learn", "type": "comparison", "title": "Existing or found? The largest error for one wave of the sine", "data": {"headers": ["Neurons", "Built by hand", "Trained: best of 20 starts", "Trained: the middle one"], "items": LEARN}},
            {"id": "u-we-learn", "type": "worked-example", "title": "What the table tells you",
             "data": [
                 {"label": "Built by hand", "content": "The corners are evenly spread. With each doubling, the error gets about three to four times smaller."},
                 {"label": "Trained, with 4 neurons", "content": "The best of 20 attempts is even a little better than our construction. It has moved its corners to better places. But the middle attempt has an error of $0.94$: it failed."},
                 {"label": "Trained, with 32 neurons", "content": "Now most of the attempts succeed. But the error is still ten times as large as by hand."},
                 {"label": "So why do we train at all?", "content": "Because we could only build by hand since we *knew* the curve, and since there was just one input. With 784 pixels and an unknown function, nobody can do that."}],
             "meta": {"insight": "Large networks aren't only used because they can represent more. They're also *easier to train*: if some neurons start badly, there are enough others."}},
            {"id": "u-we-two-inputs", "type": "worked-example", "title": "Two inputs: a tower from two strips",
             "data": [
                 {"label": "A tent in one direction", "content": "Put $t(x_1)$ over a map with two directions. Since it ignores $x_2$, it isn't a hill, but a long *ridge* across the whole map."},
                 {"label": "A second ridge, across it", "content": "$t(x_2)$. Add them up. Where they cross, at $(1, 1)$, the height is $1 + 1 = 2$. On the ridges outside the crossing, it's 1."},
                 {"label": "Cut off the ridges", "content": "$\\max(0,\\ t(x_1) + t(x_2) - 1)$. At the crossing: $2 - 1 = 1$. On a ridge: $1 - 1 = 0$. Everywhere else, 0, too."},
                 {"label": "A tower!", "content": "It stands only at one place on the map. And for that, we needed a neuron in a *second* hidden layer: it says \"only if both\"."}],
             "meta": {"insight": "One hidden layer can do this too, but only with many ridges in all directions. A second layer makes it easy. That's a first hint at why depth helps."}},
            {"id": "u-we-curse", "type": "worked-example", "title": "Why bumps alone aren't enough",
             "data": [
                 {"label": "One input", "content": "10 bumps side by side: a good picture of a curve."},
                 {"label": "Two inputs", "content": "10 in each direction: $10 \\cdot 10 = 100$ towers."},
                 {"label": "Ten inputs", "content": "$10^{10}$: ten billion."},
                 {"label": "A tiny image", "content": "$8 \\times 8$ pixels are 64 inputs. $10^{64}$ towers. The whole earth has only about $10^{50}$ atoms."},
                 {"label": "And the data?", "content": "To know how high a tower should be, you need at least one example there. So it's hopeless, even with a gigantic computer."}],
             "meta": {"insight": "This is the curse of dimensionality (B3.1). The theorem promises that a network *exists*. But if it only filled the space with bumps, nobody could ever build it. Real networks have to be cleverer: they have to *reuse* things."}},
            {"id": "u-prediction-fold", "type": "prediction-prompt", "content": "The niece folds a strip five times and cuts one point. How many folds would she need for a garland with 1,024 points?",
             "data": {"options": ["160, because it's 32 times as many", "Exactly 10", "About 100", "1,023"], "answer": "Exactly 10.", "explanation": "Each fold *doubles* the number. $2^5 = 32$, and $2^{10} = 1024$. Five more folds for 992 more points! The helper would have to cut 992 more. (With real paper, it wouldn't work, of course: it would be 1,024 layers thick.)"}},
            {"id": "u-fold", "type": "callout", "data": {"variant": "key-idea", "label": "Part 4: A layer can fold",
             "body": "What's **[[folding]]**, mathematically? Two different places land on the *same* spot. Look at this function between 0 and 1:\n\n$$F(x) = 2\\max(0, x) - 4\\max(0, x - 0.5).$$\n\nOnly two neurons. It goes up from 0 to 1, and at $0.5$ it turns round and goes back to 0. So $0.25$ and $0.75$ both become $0.5$: they now lie on top of each other, like two places on a folded strip.\n\nEverything that a later layer does with $0.5$ happens at *both* places at once. The next layer doesn't have to learn it twice.\n\nAnd if the next layer folds *again*? Then four places lie on top of each other, then eight, and so on."}},
            {"id": "u-we-fold", "type": "worked-example", "title": "Fold twice, and follow the points",
             "data": [
                 {"label": "Four places", "content": "$x = \\frac18,\\ \\frac38,\\ \\frac58,\\ \\frac78$."},
                 {"label": "The first fold", "content": "$F(\\frac18) = \\frac14$ and $F(\\frac38) = \\frac34$. For $\\frac58$: $2 \\cdot \\frac58 - 4 \\cdot \\frac18 = \\frac34$. For $\\frac78$: $\\frac74 - \\frac32 = \\frac14$. Two pairs are left."},
                 {"label": "The second fold", "content": "$F(\\frac14) = \\frac12$, and $F(\\frac34) = \\frac12$. Now all four lie on the same spot!"},
                 {"label": "As a curve", "content": "$F(F(x))$ goes up and down twice: from 0 to 1 at $\\frac14$, back to 0 at $\\frac12$, up to 1 at $\\frac34$, and down again."},
                 {"label": "Count", "content": "One fold: 2 straight pieces. Two folds: 4. Three folds: 8. After $k$ folds, there are $2^k$."}],
             "meta": {"insight": "Each layer costs only 2 more neurons, but *doubles* the number of pieces. Growing by adding against growing by doubling: that's the strength of depth."}},
            {"id": "u-viz-fold", "type": "visualizer", "title": "Three folds, one after the other", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": 0, "max": 1, "label": "place on the strip x"}, "y": {"min": 0, "max": 1.05, "label": "where it lands"},
                "params": [{"name": "p", "min": 0, "max": 1, "step": 0.005, "value": 0.125, "label": "a place on the strip"}],
                "functions": [{"expr": F1, "label": "after 1 layer", "color": GREY}, {"expr": F2, "label": "after 2 layers", "color": BLUE}, {"expr": F3, "label": "after 3 layers", "color": PURPLE}],
                "points": [{"x": "p", "y": P1, "label": "1", "color": GREY}, {"x": "p", "y": P2, "label": "2", "color": BLUE}, {"x": "p", "y": P3, "label": "3", "color": PURPLE}],
                "instructions": "Move the point slowly from left to right. The grey one makes one trip up and down, the blue one two, and the purple one four. All of this with only 6 neurons! Now find all the places where the purple one is at the very top. There are four of them: $0.125$, $0.375$, $0.625$ and $0.875$."}}},
            {"id": "u-we-count", "type": "worked-example", "title": "The bill: one wide layer against ten narrow ones",
             "data": [
                 {"label": "The task", "content": "A zigzag with 1,024 straight pieces."},
                 {"label": "One hidden layer", "content": "Each neuron can make at most one corner. For 1,024 pieces, we need 1,023 corners, so at least 1,023 neurons. Each one has a weight, a bias, and an output weight: $3 \\cdot 1023 + 1 = 3070$ numbers."},
                 {"label": "Ten hidden layers", "content": "$2^{10} = 1024$. Two neurons per layer, so 20 in all."},
                 {"label": "How many numbers?", "content": "The first layer has $2 + 2 = 4$. The nine others have $2 \\cdot 2 + 2 = 6$ each, so 54. The output has $2 + 1 = 3$. Together: $61$."},
                 {"label": "The comparison", "content": "$3070$ against $61$. With 20 layers, it would be more than three million against 121."}],
             "meta": {"insight": "This is a proof that there *are* functions for which depth saves an enormous amount. It isn't a proof that every function is like this."}},
            {"id": "u-counter", "type": "counterexample", "title": "One layer is enough, isn't it?",
             "meta": {"misconception": "The theorem says that one hidden layer can do everything. So deep networks are a waste of time.",
                      "correction": "One layer can do everything in the same way in which you can write every number with tally marks. It works, but nobody writes a million like that. With digits, you need seven characters, because each new position multiplies by ten. Depth is such a system: each layer builds on what the one before it has already found. The theorem tells you what's possible. It doesn't tell you what it costs."}},
            {"id": "u-reuse", "type": "callout", "data": {"variant": "note", "label": "Part 5: What do real networks do with their depth?",
             "body": "Nobody needs a zigzag with 1,024 points. But the principle behind it is everywhere: *find something once, and use it many times*.\n\nIn a network that recognises images, it looks roughly like this:\n\n- The first layers find **edges**.\n- The next ones combine edges into **corners, circles, patterns**.\n- After that come **eyes, wheels, letters**.\n- And at the end, **faces, cars, words**.\n\nThe \"circle\" detector is needed for eyes *and* for wheels, but it only has to be learned once. In a single wide layer, every neuron would have to start from the pixels again.\n\nThe world is built like this, too: letters make words, words make sentences. Deep networks are good at tasks that consist of parts, which consist of parts."}},
            {"id": "u-board", "type": "comparison", "title": "An honest test: learn a chessboard with 4 × 4 squares. Accuracy on new points", "data": {"headers": ["", "1 hidden layer", "2 layers", "3 layers", "4 layers"], "items": BOARD}},
            {"id": "u-we-board", "type": "worked-example", "title": "Surprised? What the table tells you",
             "data": [
                 {"label": "A fair race", "content": "In each row, all the networks have about the same number of parameters. The deeper ones are narrower, for example 130 neurons in one layer against four layers with 12 each."},
                 {"label": "The result", "content": "Two layers are at the front, but only just. The deepest small network is even the *worst*, with 92%."},
                 {"label": "Why doesn't depth win?", "content": "With two inputs and 16 squares, there's little to reuse. And deep, narrow networks are harder to train: some of the starts simply go wrong."},
                 {"label": "Where does it win?", "content": "With images, sound and language: many inputs, and a structure made of parts. And only with the tricks from C2, which make deep networks trainable."}],
             "meta": {"insight": "\"Can represent\" and \"learns well\" are two different things. Folding shows what depth is *able* to do. Whether your problem uses it, only a test can tell."}},
            {"id": "u-rules", "type": "callout", "data": {"variant": "key-idea", "label": "Wide or deep? Rules of thumb",
             "body": "- **Tables** with a few dozen columns: 1 to 3 hidden layers. (And try gradient boosting as well, B4.3.)\n- **Images, sound, text:** deep, but with special layers that fit the data (Parts D and E).\n- **Not sure about the [[width]]?** Rather a bit too wide, and then prevent overfitting (C2.4). Networks that are too narrow are hard to train.\n- **Not sure about the [[depth]]?** Start with two layers. Add one, as long as the validation error gets better.\n- **Never** choose by the training error. It nearly always gets better with more neurons."}},
            {"id": "u-fill", "type": "fill-step", "title": "Your turn: a roof for the stall", "data": {"steps": [
                {"content": "The roof should start at $(0, 2)$, rise to $(2, 6)$, and fall to $(6, 4)$. We build it with ReLU neurons that wake up at 0 and at 2."},
                {"blank": True, "prompt": "The first slope, so $v_1$, is $\\;?$", "format": "numeric", "answer": "2"},
                {"blank": True, "prompt": "The slope of the second piece is $\\;?$", "format": "numeric", "answer": "-0.5"},
                {"blank": True, "prompt": "So $v_2$, the change, is $\\;?$", "format": "numeric", "answer": "-2.5"},
                {"blank": True, "prompt": "The bias $c$ of the output is $\\;?$", "format": "numeric", "answer": "2"}], "explanation": "$\\frac{6-2}{2} = 2$ and $\\frac{4 - 6}{4} = -0.5$. The change is $-0.5 - 2 = -2.5$. Check at 6: $2 + 2 \\cdot 6 - 2.5 \\cdot 4 = 4$ ✓."}},
            {"id": "u-viz-play", "type": "visualizer", "title": "How many lines does it take to fence in a circle?", "data": {"lens": "nn-playground", "visualizerData": {
                "dataset": "circles", "hiddenLayers": [2], "activation": "relu", "learningRate": 0.1, "editable": ["hiddenLayers", "activation", "learningRate"], "seed": 4,
                "instructions": "One group lies inside, and the other one around it. Each hidden neuron can only draw *one* fold line. Train with 2 neurons: the fence stays open on one side. Now take 3: with a bit of luck, you get a triangle. (If it doesn't work, that's the lesson from part 3: it *exists*, but training doesn't always find it.) With 8, it nearly always works, and the fence gets rounder."}}},
            {"id": "u-table", "type": "comparison", "title": "Everything at a glance", "data": {"headers": ["", "One wide layer", "Several layers"], "items": [
                ["Picture", "many cuts next to each other", "folding, then one cut"], ["More neurons bring", "more pieces, by adding", "more pieces, by multiplying (at best)"], ["Can it represent everything?", "yes, if it's wide enough", "yes"], ["Strength", "easy to train", "finds parts, and reuses them"], ["Weakness", "may need enormously many neurons", "harder to train"]]}},
            {"id": "u-pitfall-exact", "type": "pitfall", "meta": {"misconception": "My network is universal. If it's bad, it can only be because of too little training.",
                "correction": "The *theorem* is about networks of unlimited width. Yours has a fixed size, and maybe it's too small for this curve. Or it can represent the solution, but gradient descent gets stuck somewhere else. Or the inputs simply don't contain the information: from the colour of the cup, no network in the world can tell the weather. Look at the training error first: if even that is large, make the network larger or train differently. If only the validation error is large, it's overfitting."}},
            {"id": "u-pitfall-outside", "type": "pitfall", "meta": {"misconception": "The network was excellent on the test data. So I can also use it for values it has never seen, like 45 °C.",
                "correction": "Test data usually comes from the *same* region as the training data, so it says nothing about the outside. A ReLU network just goes on in a straight line there, and it sounds as sure of itself as ever. Check the new inputs: do they lie within the range of the training data? If not, warn the user, or use a model with built-in knowledge, for example one that knows that a year repeats itself."}},
            {"id": "u-deeper", "type": "go-deeper", "title": "What's been proved about width and depth",
             "content": "**Who proved it?** George Cybenko showed the theorem for sigmoids in 1989. Kurt Hornik and his colleagues did so at about the same time, for more general bends. In 1993, Leshno and others found the exact condition: every bend that isn't a polynomial will do.\n\n**The other direction.** What if the width is limited, and the *depth* may grow? This works, too: with ReLU and $d$ inputs, a width of $d + 1$ is enough to approximate any continuous function with one output on a bounded region, and a width of $d$ isn't enough (Hanin and Sellke, 2017).\n\n**Folding as a proof.** The zigzag of this chapter is the core of a well-known proof by Matus Telgarsky (2015, 2016): there are functions that a deep, narrow network represents exactly, while a shallower one needs exponentially many neurons even for a rough approximation.\n\n**Regions.** With several inputs, a ReLU network divides the space into regions, and in each one it's linear. The *possible* number grows exponentially with the depth (Montúfar and others, 2014).\n\n**But do real networks do that?** Hardly. Hanin and Rolnick showed in 2019 that networks with random weights typically have far fewer regions than possible: about as many as the total number of neurons suggests, regardless of the depth. Perfect folding is a precise arrangement that a tiny disturbance destroys. So the practical success of depth isn't explained by the number of pieces alone.\n\n**Without the curse?** Andrew Barron found in 1993 that for a certain class of well-behaved functions, the squared error falls like $\\frac1n$ with the number of neurons, *whatever* the number of inputs is. A network that may move its corners has an advantage over fixed bumps.",
             "data": {"level": "advanced"}},
            {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
             "content": "**Discussions about size.** \"Our problem is complicated, so we need a deep network.\" Now you can ask the right questions. Does the problem consist of parts that occur again and again? Is there enough data? Has anybody tried two layers?\n\n**Small networks in engineering.** In controllers, for example for drones or motors, networks with one or two hidden layers often replace a formula that takes too long to calculate. The region is known exactly, so one can check on a fine grid that the error is small everywhere. That's the theorem at its best.\n\n**Accidents outside the region.** A model learned house prices between 40 and 200 square metres. For a palace with 2,000, it simply continues its last straight line. Good systems notice this and say \"I don't know\".\n\n**Making the inputs richer.** A network has great difficulty with very fast waves. If you give it $\\sin$ and $\\cos$ of the input with several speeds as additional features, it suddenly becomes easy. Transformers often tell their words' positions in this way (Part E).\n\n**Making networks smaller.** Since wide networks are easier to train, but many of their neurons are hardly needed afterwards, one can often cut out a large part of them after the training (*pruning*). The result is nearly as good, and much faster."},
            {"id": "u-summary", "type": "summary", "data": {"points": [
                "One ReLU neuron makes one corner. Its output weight is the change of the slope.", "With $n$ neurons, a curve can go exactly through $n + 1$ points.", "Three ReLU neurons or two sigmoids make a bump. Many bumps can follow any curve.",
                "The theorem: one hidden layer can approximate every continuous function on a bounded region, if it's wide enough.", "It doesn't promise that training finds the weights, and it says nothing about the outside.", "Layers can fold. With only two neurons, a layer can double the number of pieces.",
                "In practice, depth helps if a problem consists of parts that are used again and again."],
                "formulas": ["c + \\sum_i v_i \\max(0, x - s_i)", "v_i = \\text{change of slope}", "\\text{error} \\sim \\tfrac{1}{n^2}", "k \\text{ folds} \\to 2^k \\text{ pieces}"]}},
        ]},
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "One point is folded twice", "data": {"code": TRACE_CODE, "trace": TRACE, "predict": [{"atStep": 3, "variable": "once", "answer": "0.75"}, {"atStep": 6, "variable": "twice", "answer": "0.5"}]}},
                {"id": "r-code-build", "type": "runnable-code", "title": "Build a wave by hand, and look beyond the edge", "data": {"code": CODE_BUILD, "editable": True, "packages": [], "expectedOutput": OUT_BUILD}},
                {"id": "r-code-fold", "type": "runnable-code", "title": "Fold, and count the pieces", "data": {"code": CODE_FOLD, "editable": True, "packages": [], "expectedOutput": OUT_FOLD}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw", "data": {"mode": "math", "lines": ["The universal approximation theorem holds for one hidden layer that's wide enough.", "So for my function, there's a network with one hidden layer and a tiny error.", "Therefore, gradient descent will find such a network if I train for long enough.", "So I never need to try a different start or a different architecture."],
                    "errorLine": 2, "explanation": "The theorem only says that such weights *exist*. Training can get stuck: in our table, half of the networks with 4 neurons had an error of $0.94$ or more, although a hand-built one reaches $0.21$."}},
                {"id": "r-matching", "type": "matching", "title": "Match the part to its job", "data": {
                    "left": ["The bias of a hidden ReLU neuron", "The output weight of a hidden neuron", "The weights 1, −2, 1 at the end", "A neuron in the second layer with \"sum of two ridges − 1\"", "A layer that sends 0.25 and 0.75 to the same value"],
                    "right": ["decides where the corner is", "decides how much the slope changes", "make a tent", "says \"only if both\" and makes a tower", "folds"], "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]], "explanation": "Everything a ReLU network does is put together from such simple jobs."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall", "data": {"shuffle": True, "cards": [
                    {"front": "What does one ReLU neuron add to a curve?", "back": "One corner: from one place on, the slope changes."}, {"front": "How many neurons for a line through 10 points?", "back": "9, one for each piece."},
                    {"front": "Twice as many pieces: what happens to the error of a smooth curve?", "back": "It gets about four times smaller."}, {"front": "What does the universal approximation theorem promise?", "back": "That a network with one wide enough hidden layer *exists* for every continuous function on a bounded region."},
                    {"front": "What doesn't it promise?", "back": "How many neurons it takes, that training finds it, and anything about the outside."}, {"front": "What does a ReLU network do far away from the data?", "back": "It goes on in a straight line."},
                    {"front": "How many pieces after 6 perfect folds?", "back": "$2^6 = 64$"}, {"front": "Why does depth help with images?", "back": "Parts such as edges are found once and used many times."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back", "data": {"prompt": "In 3–5 sentences, use the two paper garlands to explain why one hidden layer is enough in theory, and why people still use several.", "minChars": 100,
                    "modelAnswer": "The helper cuts the edge with many short straight cuts, and in this way he can make any shape, if he makes enough of them. One hidden layer does the same: each neuron adds one corner, and with enough corners, it can follow any curve. But he needs one cut for every piece. The niece folds the paper first, so one cut appears in many places at once. Layers one behind the other can do that as well: what an early layer has found is used again and again by the later ones, so far fewer neurons can be enough.",
                    "rubric": ["One layer: many straight pieces can follow any curve", "But that may need a huge number of neurons", "Several layers reuse what was found before, like folding"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator", "instruction": "A temperature curve goes through the points $(0, 10)$, $(4, 18)$, $(6, 18)$ and $(10, 6)$. Build a ReLU network with one hidden layer that goes exactly through them. Write down the formula, and check it at $x = 8$ and $x = 10$.",
                 "solution": "**Slopes:** $\\frac{8}{4} = 2$, then $0$, then $\\frac{-12}{4} = -3$.\n\n**Weights:** $v_1 = 2$, $v_2 = 0 - 2 = -2$, $v_3 = -3 - 0 = -3$. The neurons wake up at 0, 4 and 6, and $c = 10$.\n\n**Formula:** $f(x) = 10 + 2\\max(0, x) - 2\\max(0, x - 4) - 3\\max(0, x - 6)$.\n\n**Check:** $f(8) = 10 + 16 - 8 - 6 = 12$, exactly halfway between 18 and 6 ✓. $f(10) = 10 + 20 - 12 - 12 = 6$ ✓.\n\nNotice the flat piece: it isn't made by *no* neuron, but by two that cancel out."},
                {"id": "r-p2", "iconName": "help", "instruction": "A colleague has trained a network on the sales of ice cream between 15 °C and 35 °C. The test error is tiny. Now he wants to use it to plan for a heatwave with 44 °C and for a cold spell with 2 °C. What do you tell him? Name two things he could do.",
                 "solution": "**The problem:** his test data also lies between 15 °C and 35 °C. So the small error says nothing about 44 °C or 2 °C. Out there, a ReLU network goes on in a straight line. For 2 °C, this can easily give *negative* sales. For 44 °C, it assumes that more heat always means more sales, but perhaps everybody stays at home.\n\n**What he can do:**\n\n1. Collect data from such days, or use data from hotter and colder towns.\n2. Build in a check: outside of 15 to 35 °C, the system says \"not reliable\".\n3. Build in knowledge, for example that sales can't be negative, and discuss the plan with people who have experienced such days."},
                {"id": "r-p3", "iconName": "calculator", "instruction": "You want to follow $x^2$ between 0 and 1 with an error of at most $0.0001$. How many neurons does one hidden layer need, with evenly spread corners? And how many for $0.000001$?",
                 "solution": "The error is $\\frac{1}{4n^2}$.\n\n**For $0.0001$:** $4n^2 \\ge 10{,}000$, so $n^2 \\ge 2{,}500$, and $n \\ge 50$.\n\n**For $0.000001$:** $4n^2 \\ge 1{,}000{,}000$, so $n \\ge 500$.\n\nTwo more decimal places cost ten times as many neurons. There's a clever trick, by the way: if you add up *folded* zigzags with the weights $\\frac14, \\frac1{16}, \\frac1{64}, \\dots$, you can build $x^2$ as well. There, every additional layer makes the error four times smaller, so for $0.000001$, about 9 layers with a few neurons each are enough."},
                {"id": "r-p4", "iconName": "calculator", "instruction": "Now *three-fold* folding: a layer sends the strip from 0 to 1 up, down and up again, so that three pieces lie on top of each other. (a) Which three slopes does this function have? (b) How many ReLU neurons does it need, and with which output weights? (c) How many pieces are there after 4 such layers, and how many neurons have you used?",
                 "solution": "**(a)** Each piece has the width $\\frac13$ and the height 1. So the slopes are $3$, $-3$ and $3$.\n\n**(b)** Three pieces, three neurons. They wake up at $0$, $\\frac13$ and $\\frac23$. The weights are the changes: $3$, $-6$, $+6$. Check at 1: $3 - 6 \\cdot \\frac23 + 6 \\cdot \\frac13 = 3 - 4 + 2 = 1$ ✓.\n\n**(c)** $3^4 = 81$ pieces, with $4 \\cdot 3 = 12$ neurons.\n\nFor comparison: with folds in half, 12 neurons give 6 layers and $2^6 = 64$ pieces. So a width of 3 is even a little better here. And one single layer with 12 neurons has at most 13 pieces."},
            ],
        },
        "practice": {"tabs": {
            "math": {"questions": [
                {"id": "pm-1", "type": "math-numerical", "question": "A ReLU network with one hidden layer should go exactly through 9 points. How many neurons do you need with our construction?", "answer": "8", "tolerance": 0.001, "hint": "One neuron per straight piece."},
                {"id": "pm-2", "type": "math-numerical", "question": "At a corner, the slope changes from $-2$ to $5$. What's the output weight of this neuron?", "answer": "7", "tolerance": 0.001, "hint": "The new slope minus the old one."},
                {"id": "pm-3", "type": "math-numerical", "question": "The tent $t(x) = \\max(0, x) - 2\\max(0, x - 1) + \\max(0, x - 2)$. What's $t(1.25)$?", "answer": "0.75", "tolerance": 0.001, "hint": r"Evaluate each $\max(0, \cdot)$ term at the given $x$ (dropping negative ones) and combine."},
                {"id": "pm-4", "type": "math-numerical", "question": "You follow $x^2$ between 0 and 1 with 5 straight pieces. What's the largest error?", "answer": "0.01", "tolerance": 0.0001, "hint": "$\\frac{1}{4n^2}$"},
                {"id": "pm-5", "type": "math-numerical", "question": "The error of a smooth curve should become 100 times smaller. How many times as many neurons does one hidden layer need?", "answer": "10", "tolerance": 0.001, "hint": "The error falls with the *square* of the number."},
                {"id": "pm-6", "type": "math-numerical", "question": "The fold is $F(x) = 2\\max(0, x) - 4\\max(0, x - 0.5)$. What's $F(0.9)$?", "answer": "0.2", "tolerance": 0.001, "hint": r"Evaluate the piecewise-linear formula at the given $x$ by checking which ReLU terms are active."},
                {"id": "pm-7", "type": "math-numerical", "question": "How many straight pieces are there after 6 perfect folds?", "answer": "64", "tolerance": 0.001, "hint": r"Each layer doubles the number of folds/regions: compute $2^L$."},
                {"id": "pm-8", "type": "math-numerical", "question": "At least how many neurons would a *single* hidden layer need for these 64 pieces?", "answer": "63", "tolerance": 0.001, "hint": "One neuron per corner."},
                {"id": "pm-9", "type": "math-numerical", "question": "You put bumps into a space with 4 inputs, 10 in each direction. How many bumps are there?", "answer": "10000", "tolerance": 0.001, "hint": r"With $k$ intervals per dimension across $d$ dimensions, a grid needs $k^d$ cells."},
            ]},
            "coding": {"questions": [
                {"id": "pc-1", "type": "code-completion", "instruction": "Write `zigzag(x, c, neurons)`: the output of a network with one input and one hidden ReLU layer. `neurons` is a list of pairs (place where it wakes up, output weight).",
                 "initialCode": "def zigzag(x, c, neurons):\n    # TODO\n    pass\n\nprint([zigzag(x, 1, [(0, 2), (1, -3), (2, 3)]) for x in (0, 1, 2, 3, 4)])",
                 "solution": "def zigzag(x, c, neurons):\n    return c + sum(v * max(0, x - s) for s, v in neurons)\n\nprint([zigzag(x, 1, [(0, 2), (1, -3), (2, 3)]) for x in (0, 1, 2, 3, 4)])", "expected": "[1, 3, 2, 4, 6]",
                 "tests": "assert zigzag(0, 1, [(0, 2)]) is not None, 'nothing is returned yet'\nassert [zigzag(x, 1, [(0, 2), (1, -3), (2, 3)]) for x in (0, 1, 2, 3, 4)] == [1, 3, 2, 4, 6]\nassert zigzag(-5, 7, [(0, 2)]) == 7, 'on the left of all the corners, only the bias is left'\nassert zigzag(3, 7, []) == 7", "hints": ["`max(0, x - s)` for each neuron, times its weight. Then add everything up, and the bias, too."]},
                {"id": "pc-2", "type": "code-completion", "instruction": "Write `output_weights(xs, ys)`: the output weights of the network that goes through all the points. First the first slope, and then the changes of the slope.",
                 "initialCode": "def output_weights(xs, ys):\n    # TODO\n    pass\n\nprint(output_weights([0, 1, 2, 4], [1, 3, 2, 6]))",
                 "solution": "def output_weights(xs, ys):\n    slopes = [(ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]) for i in range(len(xs) - 1)]\n    return [slopes[0]] + [slopes[i + 1] - slopes[i] for i in range(len(slopes) - 1)]\n\nprint(output_weights([0, 1, 2, 4], [1, 3, 2, 6]))", "expected": "[2.0, -3.0, 3.0]",
                 "tests": "assert output_weights([0, 1], [0, 1]) is not None, 'nothing is returned yet'\nassert output_weights([0, 1, 2, 4], [1, 3, 2, 6]) == [2, -3, 3], 'the weights are the changes of the slope, and not the slopes'\nassert output_weights([0, 4, 6, 10], [10, 18, 18, 6]) == [2, -2, -3]\nassert output_weights([1, 3], [5, 1]) == [-2]", "hints": ["First make a list of all the slopes: difference of the heights divided by the difference of the places.", "Then the first one, followed by the differences between neighbours."]},
                {"id": "pc-3", "type": "code-completion", "instruction": "Write `tower(x1, x2)`: a tower at $(1, 1)$, made by two hidden layers. The first one makes two ridges with the tent `t`, and the second one keeps only the place where they cross: $\\max(0, t(x_1) + t(x_2) - 1)$.",
                 "initialCode": "def tower(x1, x2):\n    relu = lambda z: max(0, z)\n    # TODO: the tent t(x) = relu(x) - 2 * relu(x - 1) + relu(x - 2), and then the tower\n    pass\n\nprint(tower(1, 1), tower(1, 5), tower(1, 1.5), tower(0.5, 0.5))",
                 "solution": "def tower(x1, x2):\n    relu = lambda z: max(0, z)\n    t = lambda x: relu(x) - 2 * relu(x - 1) + relu(x - 2)\n    return relu(t(x1) + t(x2) - 1)\n\nprint(tower(1, 1), tower(1, 5), tower(1, 1.5), tower(0.5, 0.5))", "expected": "1 0 0.5 0",
                 "tests": "assert tower(1, 1) is not None, 'nothing is returned yet'\nassert tower(1, 1) == 1\nassert tower(1, 5) == 0 and tower(-3, 1) == 0, 'on the ridges, the tower must be 0'\nassert tower(9, 9) == 0 and tower(1, 1.5) == 0.5 and tower(0.75, 1.25) == 0.5", "hints": ["The second layer sees only the two tents, and no longer `x1` and `x2`.", "The $-1$ is the bias of the neuron that says \"only if both\"."]},
            ]},
            "concept": {"questions": [
                {"id": "pcon-1", "question": "What does the universal approximation theorem guarantee?", "options": ["That gradient descent finds the best network", "That a network generalizes well to new data", "That for every continuous function on a bounded region, a suitable network with one hidden layer exists", "That deeper networks are always better"], "correctAnswer": 2, "explanation": "It's a statement about *existence*. Everything else has to be earned: with data, good training, and tests."},
                {"id": "pcon-2", "question": "Why can a deep network make many more straight pieces than a shallow one with the same number of neurons?", "options": ["Because each layer can work on the folded result of the previous one, so the pieces multiply", "Because its neurons have several corners each", "Because it has no biases", "Because it uses larger weights"], "correctAnswer": 0, "explanation": "One corner in a later layer appears at all the places that lie on top of each other there."},
                {"id": "pcon-3", "question": "A network with one hidden layer has a large error on the *training* data, even after long training with several starts. What do you try first?", "options": ["Fewer neurons", "More dropout", "Only new test data", "More neurons, or a second layer"], "correctAnswer": 3, "explanation": "If it can't even follow the training data, it's probably too small (or the inputs lack information)."},
            ]},
        }},
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory", "question": "Which statements are true? Select all.", "options": ["One hidden ReLU neuron adds one corner to a curve", "The universal approximation theorem also holds outside the training region", "Two steep sigmoids can make a block", "With a single hidden layer, a network can only draw straight lines", "Far away from all the corners, a ReLU network is a straight line"], "correctAnswer": [0, 2, 4], "explanation": "The theorem needs a bounded region, and one hidden layer is already enough for any continuous curve."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical", "question": "The fold is $F(x) = 2\\max(0, x) - 4\\max(0, x - 0.5)$. What's $F(0.7)$?", "correctAnswer": "0.6", "tolerance": 0.001, "explanation": "$1.4 - 4 \\cdot 0.2 = 0.6$. The place $0.3$ lands there as well."},
            {"id": "q3", "type": "true-false", "dimension": "Theory", "question": "Because of the universal approximation theorem, a trained network with one hidden layer always finds the best solution.", "options": ["True", "False"], "correctAnswer": 1, "explanation": "False: it says that a good network exists if the layer is wide enough. It says nothing about training."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical", "question": "A network calculates $f(x) = 2\\max(0, x) - 3\\max(0, x - 1)$. What's $f(2)$?", "correctAnswer": "1", "tolerance": 0.001, "explanation": "$2 \\cdot 2 - 3 \\cdot 1 = 1$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition", "question": "What's the main reason why depth helps with images?", "options": ["Deep networks don't need any data", "A deep network has no corners", "One hidden layer can't represent images at all", "Parts like edges are found once, and later layers use them again and again"], "correctAnswer": 3, "explanation": "In theory, one very wide layer would do. But then everything would have to be learned again for every case."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical", "question": "A deep network folds perfectly 4 times. At least how many neurons would a network with *one* hidden layer need for the same zigzag?", "correctAnswer": "15", "tolerance": 0.001, "explanation": "$2^4 = 16$ pieces have 15 corners between them, and each neuron makes at most one."},
            {"id": "q7", "type": "debugging", "dimension": "Coding", "question": "This network should go through all the points. The first piece is right, but after that, everything is wrong. Why?", "code": "slopes = np.diff(ys) / np.diff(xs)\nv = slopes                          # output weights\nb = -xs[:-1]                        # where each neuron wakes up\ny = np.maximum(0, x[:, None] + b) @ v + ys[0]",
             "options": ["The biases need a plus sign", "The weights must be the changes of the slope, because the earlier neurons stay awake", "There's one neuron too few", "The ReLU is missing"], "correctAnswer": 1, "explanation": "All the slopes add up! After the first one: `np.concatenate([slopes[:1], np.diff(slopes)])`."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical", "question": "A network with 4 hidden neurons is trained 20 times with different starts. One run has an error of 0.18, and ten have more than 0.9. What does that tell you?", "options": ["Four neurons can't represent the curve", "The network is overfitting", "Four neurons can represent it quite well, but training often doesn't find the way there", "The theorem is wrong"], "correctAnswer": 2, "explanation": "The one good run proves that good weights exist. A wider network makes the search easier."},
            {"id": "q9", "type": "ordering", "dimension": "Practical", "question": "You build a network by hand that follows a curve. Order the steps.", "items": ["Calculate how the slope changes at each corner: these are the output weights", "Choose the places for the corners", "Compare with the curve between the corners, and add neurons if necessary", "Read off the heights there, and calculate the slopes"], "correctAnswer": [1, 3, 0, 2], "explanation": "Places, slopes, changes, and then the check."},
            {"id": "q10", "type": "interview", "dimension": "Intuition", "question": "An interviewer asks: *\"If one hidden layer can approximate any function, why do we use deep networks?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["The theorem only says that a wide enough layer exists. It doesn't say how wide it has to be, or that training finds the weights",
                               "Depth can represent some functions with far fewer neurons, because layers build on each other (folding, reuse of parts such as edges)",
                               "It isn't free: deep networks are harder to train, and for small tables, one to three layers are often enough"], "explanation": "Existence, efficiency, and the price: with all three, the answer is complete."},
        ]},
        "apply": {
            "instruction": "**Build networks with your bare hands. No training!**\n\n1. `corner_network` and `predict`: a hidden layer that goes exactly through any points you like.\n2. `neurons_needed`: how many neurons does a given accuracy cost? Compare the three lines at the end: for a tenth of the error, you need about three times as many neurons ($\\sqrt{10} \\approx 3.2$).\n3. `fold_layers`, `run_deep`, `count_pieces`: a deep network that folds. The tricky part is that the next layer gets the two hidden values, and has to calculate the fold and its own weights in *one* step.\n\nAt the end, 20 neurons make 1,024 pieces. When you're done, change one weight of the fifth layer from 2 to $1.9$, and count again. How robust is this masterpiece?",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Through all the points", "description": "One neuron per straight piece.", "tests": M1_TESTS},
                {"id": "m2", "title": "What does accuracy cost?", "description": "Find the smallest sufficient number of neurons.", "tests": M2_TESTS},
                {"id": "m3", "title": "Fold, and count", "description": "Two neurons per layer, and twice as many pieces each time.", "tests": M3_TESTS},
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
