"""
Generates C1.2 "The Multilayer Perceptron" (topics as in Goodfellow Ch. 6 and Géron Ch. 10, written in our own words).

Run from the repo root:
    python3 scripts/content/neural-networks/c1_2_mlp.py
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
OUT = os.path.join(ROOT, "src", "content", "modules", "neural-networks", "chapters", "02-multilayer-perceptron.json")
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
relu = lambda z: np.maximum(0, z)
W1, b1 = np.array([[1.0, 1], [2, -1], [-1, 2]]), np.array([-1.0, -1, 0])
W2, b2 = np.array([[3.0, -1, 5]]), np.array([4.0])
net = lambda X: relu(np.asarray(X) @ W1.T + b1) @ W2.T + b2
assert (W1 @ [2, 1] + b1).tolist() == [2, 2, 0] and net([2, 1]).tolist() == [8]
assert (W1 @ [1, 3] + b1).tolist() == [3, -2, 5] and net([1, 3]).tolist() == [38] and net([0, 0]).tolist() == [4]
assert (W1 @ [3, 0] + b1).tolist() == [2, 5, -3] and net([3, 0]).tolist() == [5]
BATCH = np.array([[2, 1], [1, 3], [3, 0]])
assert (BATCH @ W1.T).tolist() == [[3, 3, 0], [4, -1, 5], [3, 6, -3]] and (BATCH @ W1.T + b1).tolist() == [[2, 2, 0], [3, -2, 5], [2, 5, -3]] and net(BATCH).ravel().tolist() == [8, 38, 5]
# without the bend, two layers are one
assert (W2 @ W1).tolist() == [[-4, 14]] and float((W2 @ b1 + b2)[0]) == 2 and -4 * 2 + 14 * 1 + 2 == 8 and -4 * 1 + 14 * 3 + 2 == 40
# counting: 784 pixels, two hidden layers, 10 digits
P = [784 * 128 + 128, 128 * 64 + 64, 64 * 10 + 10]
assert P == [100480, 8256, 650] and sum(P) == 109386 and round(100 * P[0] / sum(P)) == 92 and 784 * 128 + 128 * 64 + 64 * 10 == 109184
assert 2 * 3 + 3 == 9 and 9 + 4 == 13 and 32 * (128 + 64 + 10) == 6464 and 109386 * 4 == 437544
assert 4 * 8 + 8 + 8 * 1 + 1 == 49 and 10 * 20 + 20 + 20 * 5 + 5 == 325 and (100 * 50 + 50) + (50 * 1 + 1) == 5101 and 3 * 5 + 5 + 5 * 2 + 2 == 32
assert (1000 * 100 + 100) + (100 * 1000 + 1000) == 201100 and 1000 * 1000 + 1000 == 1001000
# twins: another order of the hidden neurons, and moving a factor through a relu neuron
_o = [2, 0, 1]
assert (relu(BATCH @ W1[_o].T + b1[_o]) @ W2[:, _o].T + b2).ravel().tolist() == [8, 38, 5] and math.factorial(3) == 6 and len(str(math.factorial(128))) == 216
# exercise: a 2-2-1 network
_A, _a = np.array([[1.0, -1], [-1, 1]]), np.array([0.0, 0])
assert [float(relu(_A @ np.array(x) + _a) @ [1, 1]) for x in ([5, 2], [2, 5], [3, 3])] == [3, 3, 0]
# the ring network of the Apply stage
RING = [([[1.4, -4.5], [3.1, 3.8], [-4.4, 0.6]], [-0.2, -0.6, 0.3]), ([[-4.6, -4.9, -4.4]], [25.0])]
_z = np.array(RING[0][0]) @ [0, 0] + RING[0][1]
assert _z.tolist() == [-0.2, -0.6, 0.3] and round(float(np.array(RING[1][0][0]) @ relu(_z) + 25), 2) == 23.68

TRACE_CODE = """x = [2, 1]
W1 = [[1, 1], [2, -1], [-1, 2]]
b1 = [-1, -1, 0]
z = [w[0] * x[0] + w[1] * x[1] + b for w, b in zip(W1, b1)]
h = [max(0, v) for v in z]
w2, b2 = [3, -1, 5], 4
y = sum(w * v for w, v in zip(w2, h)) + b2"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {x: (list(q) if isinstance(q, list) else q) for x, q in ns.items() if x != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[3]["vars"]["z"] == [2, 2, 0] and TRACE[6]["vars"]["y"] == 8
for step, note in zip(TRACE, ["One evening: cold (2), and a small market (1).", "Three hidden neurons with two weights each.", "One bias for each of them.", "Three scores: each neuron looks at the same two inputs.", "The bend: negative scores become 0.", "The output neuron has three weights, one per hidden neuron.", "The prediction: 8 more pots."]):
    step["note"] = note

CODE_LOOPS = """import numpy as np

W1, b1 = [[1, 1], [2, -1], [-1, 2]], [-1, -1, 0]
W2, b2 = [[3, -1, 5]], [4]
evenings = [[2, 1], [1, 3], [3, 0], [0, 0]]

def one_layer(W, b, x):                                  # by hand: one neuron after the other
    return [sum(w * v for w, v in zip(row, x)) + bias for row, bias in zip(W, b)]

print('with loops:')
for x in evenings:
    h = [max(0, z) for z in one_layer(W1, b1, x)]
    print('  ', x, '->', h, '->', one_layer(W2, b2, h))

X = np.array(evenings)                                   # with matrices: all evenings at once
H = np.maximum(0, X @ np.array(W1).T + b1)
Y = H @ np.array(W2).T + b2
print('with matrices:', Y.ravel())
print('shapes:', X.shape, '->', H.shape, '->', Y.shape)"""

CODE_COUNT = """def report(sizes):
    total = work = 0
    print(' -> '.join(map(str, sizes)))
    for n_in, n_out in zip(sizes, sizes[1:]):
        weights = n_in * n_out
        total += weights + n_out
        work += weights
        print(f'   layer {n_in:>4} -> {n_out:>4}: {weights:>8,} weights + {n_out:>4} biases')
    print(f'   together {total:,} parameters, {work:,} multiplications per example')

report([784, 128, 64, 10])                    # small images of digits
report([784, 32, 32, 32, 10])                 # narrower, but deeper
report([1000, 1000])                          # one full layer ...
report([1000, 100, 1000])                     # ... or through a narrow waist"""

OUT_LOOPS, OUT_COUNT = run(CODE_LOOPS), run(CODE_COUNT)
print(OUT_LOOPS, OUT_COUNT, sep="\n")

APPLY_STARTER = '''import numpy as np


def relu(z):
    # TODO: negative values become 0, and all the others stay as they are
    pass


def layer(W, b, X):
    # TODO: the scores of a whole layer for a whole batch.
    # W has one ROW per neuron, X one row per example. So: X @ W.T + b
    pass


def forward(network, X):
    # TODO: network is a list of (W, b). Return a list with ALL the values: first X itself,
    # then the output of each layer. relu after each layer, but NOT after the last one.
    pass


def new_network(sizes, rng):
    # TODO: a list of (W, b) for the given layer sizes, for example [2, 3, 1].
    # W: rng.normal(size=(neurons, inputs)), b: zeros. Create the layers from front to back.
    pass


def count_parameters(network):
    # TODO: the number of all weights and biases
    pass


def swap_neurons(network, i, order):
    # TODO: put the neurons of layer i into another order WITHOUT changing what the network calculates.
    # Which two matrices and which bias have to change? Return a new network.
    pass


lesson = [(np.array([[1, 1], [2, -1], [-1, 2]]), np.array([-1, -1, 0])), (np.array([[3, -1, 5]]), np.array([4]))]
evenings = np.array([[2, 1], [1, 3], [3, 0]])
if relu(np.array([1])) is not None and layer(*lesson[0], evenings) is not None and forward(lesson, evenings) is not None:
    for name, values in zip(["input", "hidden", "output"], forward(lesson, evenings)):
        print(f"{name:<7}", values.shape, values.tolist())
    if new_network([2, 3, 1], np.random.default_rng(0)) is not None and count_parameters(lesson) is not None:
        for sizes in ([2, 3, 1], [784, 128, 64, 10]):
            print(sizes, "->", count_parameters(new_network(sizes, np.random.default_rng(0))), "parameters")

    # Somebody has already trained this network: 13 numbers that recognize whether a point lies in the inner disc
    ring = [(np.array([[1.4, -4.5], [3.1, 3.8], [-4.4, 0.6]]), np.array([-0.2, -0.6, 0.3])), (np.array([[-4.6, -4.9, -4.4]]), np.array([25.0]))]
    rng = np.random.default_rng(1)
    inner = rng.integers(0, 2, 2000)
    radius, angle = np.where(inner == 1, rng.normal(0.6, 0.25, 2000), rng.normal(2, 0.25, 2000)), rng.uniform(0, 2 * np.pi, 2000)
    points = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])
    print("accuracy of the finished network:", np.mean((forward(ring, points)[-1][:, 0] > 0) == inner))
    print("what it sees (# = inner disc):")
    for v in np.linspace(2.4, -2.4, 13):
        row = np.column_stack([np.linspace(-2.4, 2.4, 25), np.full(25, v)])
        print("   " + "".join("#" if s > 0 else "." for s in forward(ring, row)[-1][:, 0]))
    if swap_neurons(ring, 0, [2, 0, 1]) is not None:
        print("the same answers after swapping the neurons:", np.allclose(forward(swap_neurons(ring, 0, [2, 0, 1]), points)[-1], forward(ring, points)[-1]))
'''
M1_TESTS = """import numpy as np
_r = relu(np.array([[-2.0, 0.0], [3.0, -0.5]]))
assert _r is not None, 'relu returns nothing yet'
assert np.array_equal(_r, [[0, 0], [3, 0]])
_W, _b = np.array([[1.0, 1], [2, -1], [-1, 2]]), np.array([-1.0, -1, 0])
_z = layer(_W, _b, np.array([[2, 1], [1, 3]]))
assert _z is not None, 'layer returns nothing yet'
assert np.shape(_z) == (2, 3), 'two examples and three neurons: the result must be 2 x 3'
assert np.allclose(_z, [[2, 2, 0], [3, -2, 5]]), 'no relu in here: only the weighted sums and the bias'"""
M2_TESTS = """import numpy as np
_n = [(np.array([[1.0, 1], [2, -1], [-1, 2]]), np.array([-1.0, -1, 0])), (np.array([[3.0, -1, 5]]), np.array([4.0]))]
_v = forward(_n, np.array([[2, 1], [1, 3], [3, 0], [0, 0]]))
assert _v is not None, 'forward returns nothing yet'
assert len(_v) == 3, 'the input, the hidden layer and the output'
assert np.allclose(_v[1], [[2, 2, 0], [3, 0, 5], [2, 5, 0], [0, 0, 0]]), 'relu after the hidden layer'
assert np.allclose(_v[2], [[8], [38], [5], [4]])
_v = forward([(np.array([[-1.0]]), np.array([0.0]))], np.array([[5.0]]))
assert np.allclose(_v[-1], [[-5]]), 'no relu after the last layer: the output may be negative'
_v = forward([(np.array([[1.0]]), np.array([-1.0])), (np.array([[-2.0]]), np.array([5.0])), (np.array([[1.0]]), np.array([0.5]))], np.array([[2.0], [9.0]]))
assert len(_v) == 4 and np.allclose(_v[-1], [[3.5], [0.5]]), 'any number of layers'
_n = new_network([4, 7, 2], np.random.default_rng(0))
assert _n is not None, 'new_network returns nothing yet'
assert [np.shape(_w) for _w, _ in _n] == [(7, 4), (2, 7)] and [np.shape(_b) for _, _b in _n] == [(7,), (2,)], 'W: neurons x inputs'
assert np.allclose(_n[0][0], np.random.default_rng(0).normal(size=(7, 4))) and not np.any(_n[1][1])
_c = count_parameters(_n)
assert _c is not None, 'count_parameters returns nothing yet'
assert _c == 4 * 7 + 7 + 7 * 2 + 2, 'count the biases, too'"""
M3_TESTS = """import numpy as np
_g = np.random.default_rng(5)
_n = [(_g.normal(size=(4, 3)), _g.normal(size=4)), (_g.normal(size=(5, 4)), _g.normal(size=5)), (_g.normal(size=(2, 5)), _g.normal(size=2))]
_X = _g.normal(size=(20, 3))
_before = forward(_n, _X)
for _i, _o in [(0, [2, 0, 3, 1]), (1, [4, 3, 0, 1, 2])]:
    _m = swap_neurons(_n, _i, _o)
    assert _m is not None, 'swap_neurons returns nothing yet'
    _after = forward(_m, _X)
    assert np.allclose(_after[_i + 1], _before[_i + 1][:, _o]), 'the hidden values must really stand in the new order'
    assert np.allclose(_after[-1], _before[-1]), 'the output has changed. The next layer must read its inputs in the new order, too'
assert np.allclose(forward(_n, _X)[1], _before[1]), 'the old network must not change'"""
_sol = open(os.path.join(HERE, "solutions", "02-multilayer-perceptron.apply.py"), encoding="utf-8").read()
for _q in (M1_TESTS, M2_TESTS, M3_TESTS):
    run(_sol + "\n" + _q)
print(run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("lesson = "):]))

_node = lambda i, x, y, t, c: {"id": i, "x": x, "y": y, "label": t, "type": "circle", "size": 54 if len(t) > 3 else 40, "color": c}
_edge = lambda a, b, w: {"from": a, "to": b, "label": w, "color": PURPLE if not w.startswith("-") else ORANGE, "width": 1 + 0.25 * min(4, abs(float(w))), "opacity": 0.75}
NETWORK = {"layout": "manual", "viewBox": {"x": 0, "y": 0, "width": 460, "height": 270},
           "nodes": [_node("x1", 50, 75, "cold", BLUE), _node("x2", 50, 215, "market", BLUE), _node("h1", 230, 45, "h1", PURPLE), _node("h2", 230, 135, "h2", PURPLE), _node("h3", 230, 225, "h3", PURPLE), _node("y", 400, 135, "cups", "#330C2F")],
           "edges": [_edge("x1", "h1", "1"), _edge("x2", "h1", "1"), _edge("x1", "h2", "2"), _edge("x2", "h2", "-1"), _edge("x1", "h3", "-1"), _edge("x2", "h3", "2"), _edge("h1", "y", "3"), _edge("h2", "y", "-1"), _edge("h3", "y", "5")]}
chapter = {
    "id": "nn-mlp",
    "slug": "02-multilayer-perceptron",
    "title": "The Multilayer Perceptron",
    "glossary": [
        {"term": "multilayer perceptron", "definition": "A network of layers in which every neuron sees all the values of the layer before it. Short: MLP."},
        {"term": "layer", "definition": "A group of neurons that all look at the same inputs at the same time."},
        {"term": "hidden layer", "definition": "A layer between the input and the output. Nobody tells it what its values should be."},
        {"term": "forward pass", "definition": "Calculating a prediction: from the input through all the layers to the output."},
        {"term": "activation function", "definition": "The bend after the weighted sum, for example ReLU or the sigmoid."},
        {"term": "ReLU", "definition": "The function max(0, z): negative values become 0, and all the others stay as they are."},
        {"term": "parameters", "definition": "All the weights and biases of a network: the numbers that are learned."},
        {"term": "batch", "definition": "Several examples that go through the network at the same time."},
    ],
    "stages": {
        "understand": {"blocks": [
            {"id": "u-story", "type": "story", "title": "Three Helpers Behind the Stall",
             "content": "The bulb from last time only says yes or no. Now Meena wants to know *how many* cups she'll need.\n\nHer niece hires three helpers. Each one gets the same slip of paper with two numbers: how cold it is, and how large the market is. But each of them looks out for something different.\n\nThe first one calls out a number when it's going to be *busy*. The second one, when it's *cold but quiet*. The third one, when there's *a big market on a mild evening*. If a helper has nothing to report, he says \"zero\".\n\nMeena herself never sees the slip. She only hears the three numbers, and from them she makes one: so many cups.\n\n\"But who told the helpers what to look out for?\" asks a customer.\n\n\"At first, nobody,\" says the niece. \"In the beginning, they all call out nonsense. How they learn is a longer story. Today, we only want to understand how the numbers *travel*: from the slip, through the helpers, to Meena.\"\n\nThis journey is called the **forward pass**. Every answer of every neural network, however large, is exactly this."},
            {"id": "u-map", "type": "callout", "data": {"variant": "key-idea", "label": "Only one direction today",
             "body": "This chapter is about calculating, not about learning. That sounds modest, but whoever is sure of the shapes here will save many hours of searching for mistakes later. Five parts:\n\n1. **From neurons to layers:** names, and one picture.\n2. **By hand:** three evenings go through a network with 13 numbers.\n3. **With matrices:** the same thing in two lines, for a thousand evenings at once.\n4. **Counting:** how many parameters, how much work, how much memory?\n5. **What a network is, and what it isn't:** outputs, twins, and a surprise if you forget the bend.\n\nYou need the matrix product (A1) and the neuron from C1.1. A good place for a break is after part 3."}},
            {"id": "u-layers", "type": "callout", "data": {"variant": "definition", "label": "Part 1: From neurons to layers",
             "body": "A **[[layer]]** is a group of neurons that all look at the *same* inputs. Each one has its own weights and its own bias, so each one notices something different.\n\nIn a **[[multilayer perceptron]]** (MLP), the layers stand one behind the other:\n\n- The **input layer** isn't really a layer: these are just the given numbers.\n- A **[[hidden layer]]** takes the values before it, and passes on new ones.\n- The **output layer** gives the prediction.\n\nEvery neuron is connected to *all* the values of the layer before it. That's why it's also called a *fully connected* or *dense* layer.\n\nAfter the weighted sum comes a bend, the **[[activation function]]**. In C1.1, it was a step. From now on, we use the simplest one with which a network can learn: **[[ReLU]]**, $\\max(0, z)$. Negative becomes 0, and positive stays as it is."}},
            {"id": "u-net", "type": "visualizer", "title": "Two inputs, three hidden neurons, one output", "data": {"lens": "graph", "visualizerData": NETWORK}},
            {"id": "u-we-read", "type": "worked-example", "title": "Read the picture like a map",
             "data": [
                 {"label": "Follow one neuron", "content": "$h_1$ has two incoming lines, both with the weight 1. With its bias $-1$: $z_1 = 1 \\cdot \\text{cold} + 1 \\cdot \\text{market} - 1$. It reports \"busy\"."},
                 {"label": "The second one", "content": "$z_2 = 2 \\cdot \\text{cold} - 1 \\cdot \\text{market} - 1$. A market speaks *against* it: it reports \"cold, but quiet\"."},
                 {"label": "The third one", "content": "$z_3 = -1 \\cdot \\text{cold} + 2 \\cdot \\text{market} + 0$. It reports \"a market on a mild evening\"."},
                 {"label": "The output", "content": "It has three incoming lines, one per hidden neuron: $y = 3h_1 - 1h_2 + 5h_3 + 4$. The 4 is the bias: so many cups always go, whatever happens."},
                 {"label": "What isn't there", "content": "There's no line from the inputs to the output, and none between the hidden neurons. Meena never sees the slip, and the helpers don't talk to each other."}],
             "meta": {"insight": "The biases usually aren't drawn, but they're there. Purple lines speak for something here, and orange ones against it. The thicker the line, the larger the weight."}},
            {"id": "u-we-notation", "type": "worked-example", "title": "Names that you'll meet everywhere",
             "data": [
                 {"label": "Which layer?", "content": "A small number at the top in brackets: $W^{(1)}$ belongs to the first layer with weights (the hidden one), and $W^{(2)}$ to the output layer."},
                 {"label": "Which weight?", "content": "Two small numbers at the bottom: $W^{(1)}_{32}$ belongs to neuron **3** and input **2**. First the neuron, then the input."},
                 {"label": "Before and after the bend", "content": "$z$ is the weighted sum (the *score*), and $h$ is what comes out after the bend."},
                 {"label": "In our network", "content": "$W^{(1)}_{32} = 2$: from the market to the third helper. And $W^{(1)}_{22} = -1$."},
                 {"label": "How many layers?", "content": "Our network is called a *two-layer network*, because two layers have weights. Some people don't count the output, and say \"one hidden layer\". To be on the safe side, always say how many *hidden* layers there are."}],
             "meta": {"insight": "The order \"neuron first, input second\" means that each *row* of $W$ belongs to one neuron. We'll keep to that in all the chapters. PyTorch stores it in the same way."}},
            {"id": "u-we-evening", "type": "worked-example", "title": "Part 2: The first evening goes through the network",
             "data": [
                 {"label": "Input", "content": "Rather cold (2), with a small market (1): $\\mathbf{x} = (2, 1)$."},
                 {"label": "Three scores", "content": "$z_1 = 2 + 1 - 1 = 2$. $z_2 = 4 - 1 - 1 = 2$. $z_3 = -2 + 2 + 0 = 0$."},
                 {"label": "The bend", "content": "$h = (2,\\ 2,\\ 0)$. Nothing was negative, so nothing changes."},
                 {"label": "The output", "content": "$y = 3 \\cdot 2 - 1 \\cdot 2 + 5 \\cdot 0 + 4 = 8$."},
                 {"label": "Who has contributed what?", "content": "\"Busy\" brought $+6$, \"cold but quiet\" $-2$, the third helper nothing, and 4 were there from the start."}],
             "meta": {"insight": "Six numbers for the hidden layer's weights, three biases, three output weights, one bias: with 13 numbers, everything is described. Do this calculation once yourself with a pencil. You'll then have understood 90% of this chapter."}},
            {"id": "u-we-second", "type": "worked-example", "title": "Two more evenings, and the bend goes to work",
             "data": [
                 {"label": "A big market, hardly cold", "content": "$\\mathbf{x} = (1, 3)$. The scores: $z_1 = 3$, $z_2 = 2 - 3 - 1 = -2$, $z_3 = -1 + 6 = 5$."},
                 {"label": "The bend", "content": "$z_2$ is negative, so $h_2 = 0$: the second helper keeps quiet. $h = (3,\\ 0,\\ 5)$."},
                 {"label": "The output", "content": "$y = 9 - 0 + 25 + 4 = 38$. Lots of cups!"},
                 {"label": "Very cold, no market", "content": "$\\mathbf{x} = (3, 0)$. The scores: $2,\\ 5,\\ -3$. After the bend: $(2,\\ 5,\\ 0)$."},
                 {"label": "The output", "content": "$y = 6 - 5 + 0 + 4 = 5$."},
                 {"label": "Compare", "content": "On the first evening, helpers 1 and 2 spoke (and 3 said exactly 0), on the second one 1 and 3, and on the third one again 1 and 2."}],
             "meta": {"insight": "The bend works like a switch: for each evening, another part of the network is active. That's what makes the whole thing more than one large weighted sum. Without the bend, helper 2 would have passed on $-2$, and there would have been 40 cups instead of 38."}},
            {"id": "u-fill", "type": "fill-step", "title": "Your turn: a warm evening without a market", "data": {"steps": [
                {"content": "$\\mathbf{x} = (0, 0)$, with the same network."},
                {"blank": True, "prompt": "The score $z_1$ is $\\;?$", "format": "numeric", "answer": "-1"},
                {"blank": True, "prompt": "After the bend, $h_1$ is $\\;?$", "format": "numeric", "answer": "0"},
                {"blank": True, "prompt": "The output $y$ is $\\;?$", "format": "numeric", "answer": "4"}], "explanation": "The scores are $-1, -1, 0$, so all three helpers say 0. Only the bias of the output remains: 4 cups."}},
            {"id": "u-viz-walk", "type": "visualizer", "title": "Turn the evening, and watch the helpers", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": 0, "max": 4, "label": "size of the market"}, "y": {"min": -5, "max": 45, "label": "value"},
                "params": [{"name": "c", "min": 0, "max": 4, "step": 0.1, "value": 1, "label": "how cold it is"}, {"name": "m", "min": 0, "max": 4, "step": 0.1, "value": 3, "label": "size of the market"}],
                "functions": [{"expr": "3*(c + x - 1 + abs(c + x - 1))/2 - (2*c - x - 1 + abs(2*c - x - 1))/2 + 5*(2*x - c + abs(2*x - c))/2 + 4", "label": "output: cups", "color": PURPLE},
                              {"expr": "(c + x - 1 + abs(c + x - 1))/2", "label": "helper 1: busy", "color": BLUE, "dashed": True}, {"expr": "(2*c - x - 1 + abs(2*c - x - 1))/2", "label": "helper 2: cold, but quiet", "color": GREY, "dashed": True},
                              {"expr": "(2*x - c + abs(2*x - c))/2", "label": "helper 3: market on a mild evening", "color": ORANGE, "dashed": True}],
                "points": [{"x": "m", "y": "3*(c + m - 1 + abs(c + m - 1))/2 - (2*c - m - 1 + abs(2*c - m - 1))/2 + 5*(2*m - c + abs(2*m - c))/2 + 4", "label": "this evening", "color": PURPLE}],
                "instructions": "Each dashed line has a *kink*: up to there, the helper is silent, and from there on, he speaks (or the other way round). The purple output is their weighted sum, so it's made of straight pieces, too, and it has a kink wherever one of the helpers has one. Check the second evening: cold 1, market 3, output 38. Then make it colder, and watch how the kinks move."}}},
            {"id": "u-qc-relu", "type": "quick-check", "data": {"question": "A hidden neuron has the weights $(2, -3)$ and the bias $1$. What does it pass on for the input $(1, 2)$, with ReLU?", "format": "numeric", "answer": "0", "tolerance": 0.001,
             "explanation": "$z = 2 - 6 + 1 = -3$. That's negative, so it passes on $\\max(0, -3) = 0$."}},
            {"id": "u-matrix", "type": "callout", "data": {"variant": "definition", "label": "Part 3: A layer is a matrix product",
             "body": "Write the weights of a layer into a matrix, with **one row per neuron**:\n\n$$W = \\begin{pmatrix} 1 & 1 \\\\ 2 & -1 \\\\ -1 & 2 \\end{pmatrix}, \\qquad \\mathbf{b} = \\begin{pmatrix} -1 \\\\ -1 \\\\ 0 \\end{pmatrix}.$$\n\nThen the whole layer is one line:\n\n$$\\mathbf{h} = \\text{ReLU}(W\\mathbf{x} + \\mathbf{b}).$$\n\nAnd the whole network is two lines, one after the other:\n\n$$\\mathbf{h} = \\text{ReLU}(W^{(1)}\\mathbf{x} + \\mathbf{b}^{(1)}), \\qquad y = W^{(2)}\\mathbf{h} + b^{(2)}.$$\n\n**The shape** tells you everything: $W$ has (number of neurons) rows and (number of inputs) columns. Here: $3 \\times 2$."}},
            {"id": "u-we-batch", "type": "worked-example", "title": "Three evenings at once",
             "data": [
                 {"label": "The batch", "content": "Put the examples below each other, **one row per example**: $X = \\begin{pmatrix} 2 & 1 \\\\ 1 & 3 \\\\ 3 & 0 \\end{pmatrix}$. Shape: $3 \\times 2$."},
                 {"label": "A small problem", "content": "$W$ is $3 \\times 2$, too. $X \\cdot W$ doesn't fit: 2 columns meet 3 rows. So we turn $W$ round: $W^T$ is $2 \\times 3$. Then $XW^T$ is $3 \\times 3$: 3 evenings and 3 neurons."},
                 {"label": "The product", "content": "$XW^T = \\begin{pmatrix} 3 & 3 & 0 \\\\ 4 & -1 & 5 \\\\ 3 & 6 & -3 \\end{pmatrix}$. Row 2, column 3 is the dot product of evening 2 with neuron 3: $-1 + 6 = 5$ ✓."},
                 {"label": "Add the bias", "content": "$\\mathbf{b} = (-1, -1, 0)$ is added to *each row*: $\\begin{pmatrix} 2 & 2 & 0 \\\\ 3 & -2 & 5 \\\\ 2 & 5 & -3 \\end{pmatrix}$."},
                 {"label": "The bend", "content": "Replace every negative number with 0: $H = \\begin{pmatrix} 2 & 2 & 0 \\\\ 3 & 0 & 5 \\\\ 2 & 5 & 0 \\end{pmatrix}$. Each row is an evening that you already know."},
                 {"label": "The output layer", "content": "$H \\cdot (3, -1, 5)^T + 4 = (8,\\ 38,\\ 5)$. All three answers in one go."}],
             "meta": {"insight": "The rows never mix with each other: each evening goes through the network on its own. We only let them travel together because a computer (and even more so a graphics card) is many times faster with one large matrix than with a thousand small calculations."}},
            {"id": "u-table", "type": "comparison", "title": "The shapes, written down once and for all", "data": {"headers": ["What", "Shape", "In our example"], "items": [
                ["Batch X", "examples × inputs", "3 × 2"], ["Weights W of a layer", "neurons × its inputs", "3 × 2, then 1 × 3"], ["Bias b", "neurons", "3, then 1"], ["Values after a layer", "examples × neurons", "3 × 3, then 3 × 1"], ["The calculation", "(N × d) · (d × m) + (m) → N × m", "(3 × 2) · (2 × 3) + (3)"]]}},
            {"id": "u-viz-shapes", "type": "visualizer", "title": "32 small images on their way", "data": {"lens": "tensor-shape", "visualizerData": {"steps": [
                {"label": "Batch: 32 images with 784 pixels", "shape": [32, 784]}, {"label": "Hidden layer 1: 128 neurons", "shape": [32, 128]}, {"label": "Hidden layer 2: 64 neurons", "shape": [32, 64]}, {"label": "Output: 10 digits", "shape": [32, 10]}],
                "instructions": "The first number never changes: 32 images go in, and 32 answers come out. Only the second number changes from layer to layer. It says how many numbers describe *one* image at this point: first 784 pixels, then 128 features, then 64, and in the end one score for each digit."}}},
            {"id": "u-prediction-shape", "type": "prediction-prompt", "content": "A layer has the weight matrix $W$ with the shape $64 \\times 128$. The next one should have 10 neurons. Which shape does its weight matrix need?",
             "data": {"options": ["$128 \\times 10$", "$10 \\times 64$", "$10 \\times 128$", "$64 \\times 10$"], "answer": "$10 \\times 64$.", "explanation": "The first layer has 64 neurons (rows), so it passes on 64 numbers. The next one has 10 neurons (rows) with 64 inputs each (columns). The number of columns must always be the number of rows of the layer before."}},
            {"id": "u-counter", "type": "counterexample", "title": "It runs, so it's right?",
             "meta": {"misconception": "If the shapes were wrong, I'd get an error message.",
                      "correction": "Not always! In our example, the batch and the weights are both 3 × 2, by coincidence with three evenings and three neurons. And the most treacherous case is the bias. Somebody stores it as a column with the shape 3 × 1. NumPy doesn't complain, but adds the first bias to the whole first *evening* instead of the first neuron. The result has the right shape and wrong numbers. So test with a batch whose size appears nowhere else in the network, for example 7. And compare one example with a calculation by hand."}},
            {"id": "u-count", "type": "callout", "data": {"variant": "theorem", "label": "Part 4: How many numbers are there to learn?",
             "body": "The **[[parameters]]** of a network are all its weights and biases. A layer with $d$ inputs and $m$ neurons has\n\n$$d \\cdot m + m = (d + 1) \\cdot m$$\n\nof them. Our network: $(2 + 1) \\cdot 3 + (3 + 1) \\cdot 1 = 13$ ✓.\n\nThe *work* for one example is nearly the same number: each weight is used in exactly one multiplication. So a network with a million weights needs about a million multiplications for each answer.",
             "proof": "Each of the $m$ neurons has one weight for each of the $d$ inputs, and one bias. That's $d + 1$ numbers per neuron. For the forward pass, the product $W\\mathbf{x}$ consists of $m$ dot products with $d$ multiplications each, so $d \\cdot m$. The bias is only an addition."}},
            {"id": "u-we-count", "type": "worked-example", "title": "A network that reads handwritten digits",
             "data": [
                 {"label": "The plan", "content": "Images with $28 \\times 28 = 784$ pixels, two hidden layers with 128 and 64 neurons, and 10 outputs."},
                 {"label": "First layer", "content": "$784 \\cdot 128 + 128 = 100{,}480$."},
                 {"label": "Second layer", "content": "$128 \\cdot 64 + 64 = 8{,}256$."},
                 {"label": "Output layer", "content": "$64 \\cdot 10 + 10 = 650$."},
                 {"label": "Together", "content": "$109{,}386$ parameters. The first layer alone has 92% of them, because it's connected to every single pixel."},
                 {"label": "In memory", "content": "With 4 bytes per number, that's about 0.44 megabytes. Your phone wouldn't even notice it. The largest language models have more than a million times as many."}],
             "meta": {"insight": "For images, this waste in the first layer is a real problem: with a photo of 1,000 × 1,000 pixels, 128 neurons would already need 128 million weights. That's why there are special layers for images, which use the same few weights everywhere (the later part on computer vision)."}},
            {"id": "u-viz-width", "type": "visualizer", "title": "What a wider hidden layer costs", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": 1, "max": 200, "label": "neurons in each hidden layer"}, "y": {"min": 0, "max": 200000, "label": "parameters"},
                "params": [{"name": "d", "min": 10, "max": 800, "step": 10, "value": 100, "label": "number of inputs"}, {"name": "l", "min": 1, "max": 6, "step": 1, "value": 2, "label": "number of hidden layers"}, {"name": "m", "min": 1, "max": 200, "step": 1, "value": 100, "label": "your width"}],
                "functions": [{"expr": "(d + 1)*x + (l - 1)*(x + 1)*x + (x + 1)*10", "label": "parameters (10 outputs)", "color": PURPLE}],
                "points": [{"x": "m", "y": "(d + 1)*m + (l - 1)*(m + 1)*m + (m + 1)*10", "label": "you", "color": ORANGE}],
                "instructions": "With one hidden layer, the number of parameters grows in a straight line with the width. From two hidden layers on, it grows with the *square*, because every neuron is connected to every one in the next layer. So twice as wide costs nearly four times as much. One more layer, however, only adds the same amount again."}}},
            {"id": "u-we-memory", "type": "worked-example", "title": "And what has to be remembered on the way?",
             "data": [
                 {"label": "For a prediction", "content": "Very little: as soon as a layer is finished, the values before it can be forgotten."},
                 {"label": "For learning", "content": "In the next chapters, you'll see that training needs the values of *all* the layers again. So they have to be kept."},
                 {"label": "How many are there?", "content": "For the digit network: $128 + 64 + 10 = 202$ values per image. With a batch of 32: $6{,}464$."},
                 {"label": "Compare", "content": "Here, that's little compared with the 109,386 parameters. But it grows with the size of the batch. In large networks, it's often these values that fill the graphics card, and not the weights."}],
             "meta": {"insight": "If a program stops with \"out of memory\" during training, the quickest remedy is a smaller batch. Now you know why."}},
            {"id": "u-qc-count", "type": "quick-check", "data": {"question": "A network has 4 inputs, one hidden layer with 8 neurons, and 1 output. How many parameters are there, with the biases?", "format": "numeric", "answer": "49", "tolerance": 0.001,
             "explanation": "$(4 + 1) \\cdot 8 + (8 + 1) \\cdot 1 = 40 + 9 = 49$."}},
            {"id": "u-output", "type": "callout", "data": {"variant": "definition", "label": "Part 5: What comes out at the end?",
             "body": "The hidden layers can be the same for every task. Only the last step is different:\n\n- **A number** (cups, prices): one output neuron, *without* a bend. After all, the answer may also be negative or very large.\n- **Yes or no:** one output neuron, and then the sigmoid. Out comes a probability (B2.5).\n- **One of $K$ classes:** $K$ output neurons, and then softmax (B2.6).\n\nLook at the last layer on its own: a weighted sum of $\\mathbf{h}$, and then perhaps a sigmoid. That's a linear or logistic regression! The only difference is that it doesn't work with the raw inputs, but with the features that the hidden layers have made from them.\n\nSo in one sentence, a neural network is: **a simple model on top of features that it has learned itself.**"}},
            {"id": "u-we-collapse", "type": "worked-example", "title": "What happens if you forget the bend?",
             "data": [
                 {"label": "Leave out the ReLU", "content": "Then the helpers also pass on negative numbers, and the network is $y = W^{(2)}(W^{(1)}\\mathbf{x} + \\mathbf{b}^{(1)}) + b^{(2)}$."},
                 {"label": "Multiply out", "content": "$W^{(2)}W^{(1)} = (3, -1, 5)\\begin{pmatrix} 1 & 1 \\\\ 2 & -1 \\\\ -1 & 2 \\end{pmatrix} = (3 - 2 - 5,\\;\\; 3 + 1 + 10) = (-4,\\ 14)$."},
                 {"label": "The constants", "content": "$3 \\cdot (-1) - 1 \\cdot (-1) + 5 \\cdot 0 + 4 = 2$."},
                 {"label": "What's left", "content": "$y = -4 \\cdot \\text{cold} + 14 \\cdot \\text{market} + 2$. Three helpers, 13 numbers, and all of it is a single weighted sum with 3 numbers!"},
                 {"label": "Check", "content": "Evening 1: $-8 + 14 + 2 = 8$ ✓ (nothing was negative there). Evening 2: $-4 + 42 + 2 = 40$ instead of 38."}],
             "meta": {"insight": "This holds for 100 layers, too: a chain of weighted sums is one weighted sum. All the strength of a network lies in the little bends between them. The next chapter is only about these."}},
            {"id": "u-we-twins", "type": "worked-example", "title": "Twins: different numbers, the same network",
             "data": [
                 {"label": "Swap two helpers", "content": "Helper 1 and helper 3 change places. In $W^{(1)}$ and $\\mathbf{b}^{(1)}$, you swap rows 1 and 3."},
                 {"label": "Don't forget Meena", "content": "She must now multiply the first voice by 5 and the third one by 3. So in $W^{(2)}$, you swap *columns* 1 and 3."},
                 {"label": "The result", "content": "Every evening gets exactly the same answer as before. The new network has other matrices, and still it's the same function."},
                 {"label": "How many twins are there?", "content": "Three neurons can stand in $3! = 6$ orders. With 128 neurons, the number of orders has 216 digits."},
                 {"label": "What follows from that", "content": "There isn't *the* best set of weights. For each good solution, there are countless equally good ones. And you can't compare two trained networks weight by weight."}],
             "meta": {"insight": "You've met this before: the numbers of the groups in k-means and in a mixture of bells (B5.2) are arbitrary, too. It also means that the loss of a network can't be a simple bowl with one lowest point, as in logistic regression."}},
            {"id": "u-viz-play", "type": "visualizer", "title": "Look over the shoulder of the hidden neurons", "data": {"lens": "nn-playground", "visualizerData": {
                "dataset": "circles", "hiddenLayers": [3], "activation": "relu", "learningRate": 0.1, "editable": ["hiddenLayers", "learningRate"], "seed": 3,
                "instructions": "Before the training, the weights are random, and so is the answer. Look at the small pictures: each hidden neuron has a straight border, on one side of which it's silent. Train it, and see how the output puts these straight pieces together to make a closed shape. Then add neurons: with more pieces, the shape becomes rounder. In the Apply stage, you'll calculate such a network with three neurons yourself."}}},
            {"id": "u-pitfall-last", "type": "pitfall", "meta": {"misconception": "ReLU belongs after every layer, so also after the last one.",
                "correction": "Then the network can never predict a negative number, and what's worse: if the last score is negative for all the examples, the output is 0 everywhere, and nothing can be learned any more. For numbers, leave the last layer without a bend. For classes, the sigmoid or softmax comes at the end, and many libraries already have it built into the loss (C1.5). So check whether your loss expects scores or probabilities."}},
            {"id": "u-pitfall-deep", "type": "pitfall", "meta": {"misconception": "Hidden neuron 17 stands for \"has a round shape\", as in the pictures in textbooks.",
                "correction": "Our helpers had names because we chose the weights ourselves. In a trained network, nobody gives out names. A neuron often reacts to a colourful mixture of things, and a single idea is often spread over many neurons. Sometimes you find a neuron with a clear meaning, but don't expect it. There's a whole field of research that tries to find out what goes on in there (*interpretability*)."}},
            {"id": "u-deeper", "type": "go-deeper", "title": "More about shapes, speed and twins",
             "content": "**Transposed or not?** Many books write the batch with one *column* per example. Then the layer is $WX + \\mathbf{b}$, without the $T$. Others store $W$ with one row per *input*, and write $XW$. All of this is the same calculation. Before you copy a formula, look for the shapes.\n\n**Counting operations.** Computer scientists count multiplications *and* additions: about $2dm$ for a layer. This is given in FLOPs. A modern graphics card manages more than $10^{13}$ per second, but only if the matrices are large enough. With small ones, it's mostly waiting.\n\n**A second kind of twins.** With ReLU, you can multiply all the incoming weights of a neuron (and its bias) by 2, and divide the outgoing ones by 2. The function doesn't change, because $\\max(0, 2z) = 2\\max(0, z)$. So even the size of a single weight says little. This is one reason why comparing weights with each other can mislead you.\n\n**A narrow waist.** A layer from 1,000 to 1,000 values needs a million weights. If you put a layer with only 100 neurons in between, it's about 200,000. You know this trick: it's a matrix of low rank (A3.6). Large models use it to save weights, or to adapt a finished model with few new numbers (*LoRA*).\n\n**Not only layers in a row.** Values can also take a detour around a layer and be added again later (*residual connections*). Nearly all large networks do this. You'll build it in C2.8.",
             "data": {"level": "advanced"}},
            {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
             "content": "**Inside every large model.** A language model consists of many blocks one after the other, and in each of them there's a small MLP: one hidden layer, one bend, and back again. A large share of all the weights is in exactly these MLPs. You've just calculated one by hand.\n\n**Reading a model description.** \"MLP with 3 layers, hidden size 512, 1.2M parameters\": you can now check such a sentence with a pencil. It's a frequent question in interviews, too.\n\n**Speed.** A prediction is only a forward pass. If you need answers within a few milliseconds, the number of multiplications decides, and you can calculate it before you train anything.\n\n**Most mistakes are shape mistakes.** Ask anyone who works with neural networks. The best habit: write the shape as a comment behind every line, and check it with `assert`.\n\n**Tables.** For ordinary tables, an MLP is worth a try, but often gradient boosting (B4.3) is just as good, with less effort. The great strength of networks shows where the features aren't given: with images, sound and language."},
            {"id": "u-summary", "type": "summary", "data": {"points": [
                "A layer is a group of neurons with the same inputs. Each neuron has its own weights and a bias.", "Forward pass: weighted sum, bend, next layer. The last layer has no ReLU.", "One row of W per neuron, one row of X per example.",
                "The whole batch goes through a layer with one matrix product.", "A layer with d inputs and m neurons has (d + 1) · m parameters.", "Without the bend, all the layers collapse into a single weighted sum.",
                "A network is a simple model on top of features that it has learned itself."],
                "formulas": ["H = \\text{ReLU}(XW^T + \\mathbf{b})", "\\text{parameters} = (d + 1)\\,m", "(N \\times d)(d \\times m) \\to N \\times m"]}},
        ]},
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "One evening, line by line", "data": {"code": TRACE_CODE, "trace": TRACE, "predict": [{"atStep": 3, "variable": "z", "answer": "[2, 2, 0]"}, {"atStep": 6, "variable": "y", "answer": "8"}]}},
                {"id": "r-code-loops", "type": "runnable-code", "title": "Loops and matrices: the same answers", "data": {"code": CODE_LOOPS, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_LOOPS}},
                {"id": "r-code-count", "type": "runnable-code", "title": "Count before you build", "data": {"code": CODE_COUNT, "editable": True, "packages": [], "expectedOutput": OUT_COUNT}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw", "data": {"mode": "math", "lines": ["A batch $X$ has the shape $50 \\times 6$: 50 examples with 6 features.", "The hidden layer has 20 neurons, so $W^{(1)}$ has the shape $20 \\times 6$, and $\\mathbf{b}^{(1)}$ has 20 numbers.", "The hidden values are $H = \\text{ReLU}(XW^{(1)} + \\mathbf{b}^{(1)})$, with the shape $50 \\times 20$.", "The output layer has 3 neurons, so $W^{(2)}$ has the shape $3 \\times 20$."],
                    "errorLine": 2, "explanation": "$X$ is $50 \\times 6$, and $W^{(1)}$ is $20 \\times 6$: 6 columns would meet 20 rows. It must be $X(W^{(1)})^T$: $(50 \\times 6)(6 \\times 20)$. The stated shape of the result was right, and the formula wasn't."}},
                {"id": "r-matching", "type": "matching", "title": "Match the task to the output layer", "data": {
                    "left": ["Predict the price of a house", "Is this payment fraud?", "Which of ten digits is it?", "Predict the temperature for the next 7 days", "Which of these 5 labels fit? (several are possible)"],
                    "right": ["One neuron, no bend", "One neuron, then the sigmoid", "Ten neurons, then softmax", "Seven neurons, no bend", "Five neurons, a sigmoid for each"], "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]], "explanation": "Softmax is only right if exactly *one* class is the correct one. Otherwise, each question gets its own yes or no."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall", "data": {"shuffle": True, "cards": [
                    {"front": "What does a hidden layer do?", "back": "Weighted sums of the values before it, then a bend."}, {"front": "ReLU(z)", "back": "$\\max(0, z)$"},
                    {"front": "Shape of W for a layer with m neurons and d inputs", "back": "$m \\times d$: one row per neuron."}, {"front": "A layer for a whole batch", "back": "$XW^T + \\mathbf{b}$, then the bend."},
                    {"front": "Parameters of a layer", "back": "$(d + 1) \\cdot m$"}, {"front": "What happens without bends?", "back": "The network collapses into a single weighted sum."},
                    {"front": "What's the last layer, on its own?", "back": "A linear, logistic or softmax regression on learned features."}, {"front": "What does swapping hidden neurons change?", "back": "Nothing, if the next layer reads them in the new order."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back", "data": {"prompt": "In 3–5 sentences, explain to Meena how a number of cups comes out of \"cold\" and \"market\", and why the helpers are allowed to say zero.", "minChars": 100,
                    "modelAnswer": "Each helper gets the same two numbers, but he weighs them differently, because he looks out for something special. If his sum is positive, he calls it out, and otherwise he says zero. You only hear the three helpers, multiply what each one says by how important he is to you, and add a few cups that always go. The zero is important: it means that on some evenings, one helper decides, and on others another one. If they always called out everything, even the negative numbers, you could replace all three with one single helper.",
                    "rubric": ["Every helper weighs the same inputs in his own way", "The output only combines the helpers' values", "The zero (the bend) makes the network more than one weighted sum"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator", "instruction": "Calculate by hand. A network has two inputs, two hidden neurons with ReLU, and one output. $W^{(1)} = \\begin{pmatrix} 1 & -1 \\\\ -1 & 1 \\end{pmatrix}$, $\\mathbf{b}^{(1)} = (0, 0)$, $W^{(2)} = (1, 1)$, $b^{(2)} = 0$. Find the outputs for $(5, 2)$, $(2, 5)$ and $(3, 3)$. What does this network calculate? Could a single weighted sum do that?",
                 "solution": "$(5, 2)$: the scores are $3$ and $-3$, after the bend $3$ and $0$. Output $3$.\n\n$(2, 5)$: $-3$ and $3$, after the bend $0$ and $3$. Output $3$.\n\n$(3, 3)$: $0$ and $0$. Output $0$.\n\nIt calculates the *distance* of the two numbers, $\\lvert x_1 - x_2\\rvert$. One neuron is responsible for the case \"the first one is larger\", and the other one for the opposite.\n\nA single weighted sum can't do that: $(5, 2)$ and $(2, 5)$ should both give 3, and their middle $(3.5, 3.5)$ should give 0. But a weighted sum always gives the mean of the two in the middle, so 3."},
                {"id": "r-p2", "iconName": "calculator", "instruction": "You have 10 inputs and 5 outputs, and can afford about 325 parameters. Which width does one hidden layer get? How many parameters does a network without a hidden layer have? And how many does one with two hidden layers of 10 neurons each have?",
                 "solution": "**One hidden layer** with $m$ neurons: $(10 + 1)m + (m + 1) \\cdot 5 = 16m + 5$. For 325, that's $m = 20$: $220 + 105 = 325$ ✓.\n\n**None:** $(10 + 1) \\cdot 5 = 55$. That's simply 5 linear models side by side.\n\n**Two with 10 each:** $11 \\cdot 10 + 11 \\cdot 10 + 11 \\cdot 5 = 110 + 110 + 55 = 275$.\n\nSo with about the same number of parameters, you can choose between wide and deep. Which one is better can't be seen from the count. You'll learn more about it in C1.4."},
                {"id": "r-p3", "iconName": "help", "instruction": "A colleague shows you this: the batch has the shape $(7, 20)$, $W^{(1)}$ is $(50, 20)$, $\\mathbf{b}^{(1)}$ is $(50, 1)$, and $W^{(2)}$ is $(1, 50)$. His line is `H = np.maximum(0, X @ W1.T + b1)`. He gets an error message. Then he tries it with a batch of 50, and it works. \"Problem solved,\" he says. What do you tell him?",
                 "solution": "`X @ W1.T` has the shape $(7, 50)$. The bias $(50, 1)$ doesn't fit that, so the error message was right. With 50 examples, the product is $(50, 50)$, and NumPy stretches $(50, 1)$ over the columns: *each example* gets its own bias, instead of each neuron. The shape is right, but the numbers are wrong, and nobody will notice!\n\nThe repair: the bias must have the shape $(50,)$ or $(1, 50)$. Then it works with every batch size. An error message is a present. The dangerous mistakes are those that don't give one. A good test: a single example alone must give the same answer as in a batch."},
                {"id": "r-p4", "iconName": "calculator", "instruction": "Our network of the lesson has $W^{(1)}$ with the rows $(1, 1)$, $(2, -1)$, $(-1, 2)$, $\\mathbf{b}^{(1)} = (-1, -1, 0)$, and $W^{(2)} = (3, -1, 5)$. Build a twin: swap helpers 1 and 2, and at the same time double everything that helper 3 says, without changing the result. Check it with the evening $(1, 3)$.",
                 "solution": "**Swap 1 and 2:** the rows of $W^{(1)}$ become $(2, -1)$, $(1, 1)$, $(-1, 2)$, the bias becomes $(-1, -1, 0)$ (both were $-1$), and $W^{(2)} = (-1, 3, 5)$.\n\n**Double helper 3:** his row becomes $(-2, 4)$, his bias $0$. So that nothing changes, Meena halves his weight: $5 \\to 2.5$.\n\n**Check $(1, 3)$:** the scores are $2 - 3 - 1 = -2$, $1 + 3 - 1 = 3$ and $-2 + 12 = 10$. After the bend: $(0, 3, 10)$. Output: $0 + 9 + 25 + 4 = 38$ ✓.\n\nThe doubling works because $\\max(0, 2z) = 2\\max(0, z)$. With the sigmoid, it wouldn't."},
            ],
        },
        "practice": {"tabs": {
            "math": {"questions": [
                {"id": "pm-1", "type": "math-numerical", "question": "A neuron has the weights $(1, 2)$ and the bias $-3$. What does it pass on for $(4, 1)$ with ReLU?", "answer": "3", "tolerance": 0.001, "hint": r"Compute the pre-activation $z = \mathbf{w} \cdot \mathbf{x} + b$, then apply $\max(0, z)$."},
                {"id": "pm-2", "type": "math-numerical", "question": "The hidden values are $(2, 0, 1)$, the output weights $(3, 7, -2)$, and the output bias is 1. What's the output?", "answer": "5", "tolerance": 0.001, "hint": r"Take the dot product of the hidden activations with the output weights, then add the output bias."},
                {"id": "pm-3", "type": "math-numerical", "question": "The network of the lesson: what's the output for $(1, 1)$? (Scores: $1$, $0$, $1$.)", "answer": "12", "tolerance": 0.001, "hint": r"Apply ReLU to each hidden score first, then combine with the output weights and bias."},
                {"id": "pm-4", "type": "math-numerical", "question": "A layer has 5 neurons and 3 inputs. How many parameters does it have?", "answer": "20", "tolerance": 0.001, "hint": r"Each neuron has one weight per input plus one bias: $(n_{\text{in}} + 1) \times n_{\text{out}}$."},
                {"id": "pm-5", "type": "math-numerical", "question": "A network goes $3 \\to 5 \\to 2$. How many parameters does it have in total?", "answer": "32", "tolerance": 0.001, "hint": r"Add $(n_{\text{in}} + 1) \times n_{\text{out}}$ across both layers."},
                {"id": "pm-6", "type": "math-numerical", "question": "A batch of 64 examples with 10 features goes through a layer with 30 neurons. How many numbers come out?", "answer": "1920", "tolerance": 0.5, "hint": r"Multiply the batch size by the number of neurons in the layer."},
                {"id": "pm-7", "type": "math-numerical", "question": "Two layers without a bend: $y = 2h + 1$ and $h = 3x - 4$. They're the same as a single layer $y = wx + b$. What's $b$?", "answer": "-7", "tolerance": 0.001, "hint": r"Substitute the expression for $h$ into $y$ and collect the constant term."},
                {"id": "pm-8", "type": "math-numerical", "question": "A network has 100 inputs, a hidden layer with 50 neurons, and one output. How many multiplications does one prediction need?", "answer": "5050", "tolerance": 0.5, "hint": r"Count one multiplication per weight across all layers (biases are additions, not multiplications)."},
                {"id": "pm-9", "type": "math-numerical", "question": "In how many orders can you arrange 4 hidden neurons without changing the function of the network?", "answer": "24", "tolerance": 0.001, "hint": r"Permuting $k$ hidden neurons (along with their incoming and outgoing weights) gives $k!$ equivalent networks."},
            ]},
            "coding": {"questions": [
                {"id": "pc-1", "type": "code-completion", "instruction": "Write `dense(W, b, x)`: the output of one layer with ReLU for a single example, with loops and without NumPy. `W` is a list of rows, one per neuron.",
                 "initialCode": "def dense(W, b, x):\n    # TODO\n    pass\n\nprint(dense([[1, 1], [2, -1], [-1, 2]], [-1, -1, 0], [1, 3]))",
                 "solution": "def dense(W, b, x):\n    return [max(0, sum(w * v for w, v in zip(row, x)) + bias) for row, bias in zip(W, b)]\n\nprint(dense([[1, 1], [2, -1], [-1, 2]], [-1, -1, 0], [1, 3]))", "expected": "[3, 0, 5]",
                 "tests": "_r = dense([[1, 1], [2, -1], [-1, 2]], [-1, -1, 0], [1, 3])\nassert _r is not None, 'nothing is returned yet'\nassert list(_r) == [3, 0, 5], 'the second evening from the lesson'\nassert list(dense([[1, 1], [2, -1], [-1, 2]], [-1, -1, 0], [0, 0])) == [0, 0, 0]\nassert list(dense([[2, 0, 1]], [0.5], [1, 9, 3])) == [5.5], 'any number of inputs'", "hints": ["Two loops: over the neurons (rows with their bias), and over the inputs.", "`max(0, z)` is the bend."]},
                {"id": "pc-2", "type": "code-completion", "instruction": "Write `parameters(sizes)`: the number of weights and biases of an MLP. `sizes` is a list such as `[784, 128, 64, 10]`.",
                 "initialCode": "def parameters(sizes):\n    # TODO\n    pass\n\nprint(parameters([784, 128, 64, 10]))",
                 "solution": "def parameters(sizes):\n    return sum((d + 1) * m for d, m in zip(sizes, sizes[1:]))\n\nprint(parameters([784, 128, 64, 10]))", "expected": "109386",
                 "tests": "assert parameters([784, 128, 64, 10]) == 109386\nassert parameters([2, 3, 1]) == 13, 'the network of the lesson'\nassert parameters([4, 1]) == 5, 'without a hidden layer: a linear model'\nassert parameters([1, 1, 1, 1]) == 6", "hints": ["`zip(sizes, sizes[1:])` gives the pairs (inputs, neurons) of each layer."]},
                {"id": "pc-3", "type": "code-completion", "instruction": "Write `check_shapes(X_shape, W_shapes)`: `X_shape` is `(examples, features)`, and each weight matrix has the shape `(neurons, inputs)`. Return the list of the shapes after each layer. If a layer doesn't fit, return the text `'layer i does not fit'` (counting from 1).",
                 "initialCode": "def check_shapes(X_shape, W_shapes):\n    # TODO\n    pass\n\nprint(check_shapes((32, 784), [(128, 784), (64, 128), (10, 64)]))\nprint(check_shapes((32, 784), [(128, 784), (128, 64), (10, 64)]))",
                 "solution": "def check_shapes(X_shape, W_shapes):\n    n, width = X_shape\n    shapes = []\n    for i, (neurons, inputs) in enumerate(W_shapes, start=1):\n        if inputs != width:\n            return f'layer {i} does not fit'\n        width = neurons\n        shapes.append((n, width))\n    return shapes\n\nprint(check_shapes((32, 784), [(128, 784), (64, 128), (10, 64)]))\nprint(check_shapes((32, 784), [(128, 784), (128, 64), (10, 64)]))", "expected": "[(32, 128), (32, 64), (32, 10)]\nlayer 2 does not fit",
                 "tests": "assert check_shapes((32, 784), [(128, 784), (64, 128), (10, 64)]) == [(32, 128), (32, 64), (32, 10)]\nassert check_shapes((32, 784), [(128, 784), (128, 64), (10, 64)]) == 'layer 2 does not fit', 'somebody has transposed the second matrix'\nassert check_shapes((5, 3), [(3, 5)]) == 'layer 1 does not fit'\nassert check_shapes((7, 2), [(1, 2)]) == [(7, 1)]", "hints": ["Remember how many numbers arrive at each layer. At the beginning, it's the number of features.", "After a layer, that's the number of its neurons."]},
            ]},
            "concept": {"questions": [
                {"id": "pcon-1", "question": "Why is it called a *hidden* layer?", "options": ["Because its weights are secret", "Because it can't be drawn", "Because the data says what goes in and what should come out, but not what the values in between should be", "Because it's only used in training"], "correctAnswer": 2, "explanation": "The network has to find out by itself which intermediate values are useful."},
                {"id": "pcon-2", "question": "Why do we send a whole batch through the network at once?", "options": ["Because one large matrix product is much faster than many small ones", "Because the examples help each other", "Because the result is more accurate", "Because the weights are different for each example"], "correctAnswer": 0, "explanation": "The answers are exactly the same as one by one. It's only about speed."},
                {"id": "pcon-3", "question": "Two networks have completely different weights but give the same answer for every input. How is that possible?", "options": ["It isn't", "Only if both are untrained", "Only without hidden layers", "Their hidden neurons may be in another order, or scaled differently"], "correctAnswer": 3, "explanation": "Such twins exist for every network with a hidden layer."},
            ]},
        }},
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory", "question": "Which statements about an MLP are true? Select all.", "options": ["All the neurons of a layer see the same inputs", "The neurons within a layer exchange their values", "Without activation functions, it's only a linear model", "The batch size changes the number of parameters", "Swapping two hidden neurons can leave the function unchanged"], "correctAnswer": [0, 2, 4], "explanation": "There are no connections within a layer, and the parameters belong to the network and not to the data."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical", "question": "A hidden neuron has the weights $(3, -1)$ and the bias $-2$. What does it pass on for $(2, 1)$ with ReLU?", "correctAnswer": "3", "tolerance": 0.001, "explanation": "$6 - 1 - 2 = 3$, and that's positive."},
            {"id": "q3", "type": "true-false", "dimension": "Theory", "question": "A network with ten layers but without activation functions can learn XOR.", "options": ["True", "False"], "correctAnswer": 1, "explanation": "False: ten weighted sums in a row are one weighted sum, and a single one can't do XOR."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical", "question": "A network has 6 inputs, a hidden layer with 10 neurons, and 2 outputs. How many parameters does it have?", "correctAnswer": "92", "tolerance": 0.5, "explanation": "$(6 + 1) \\cdot 10 + (10 + 1) \\cdot 2 = 70 + 22 = 92$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition", "question": "What is the best description of a neural network for classification?", "options": ["A memory of all the training examples", "A list of rules written by experts", "A decision tree with smooth borders", "A logistic or softmax regression on features that the hidden layers have learned"], "correctAnswer": 3, "explanation": "The last layer is simple. The strength lies in the features before it."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical", "question": "The hidden values are $(3, 0, 2)$, the output weights $(2, -5, 4)$, and the output bias is $-1$. What's the output?", "correctAnswer": "13", "tolerance": 0.001, "explanation": "$6 + 0 + 8 - 1 = 13$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding", "question": "The network should predict temperatures, but in winter it always says 0. Why?", "code": "def forward(X):\n    for W, b in layers:\n        X = np.maximum(0, X @ W.T + b)\n    return X",
             "options": ["`W.T` must be `W`", "ReLU is also applied after the last layer, so the output can't be negative", "The bias is missing", "`X` must not be overwritten"], "correctAnswer": 1, "explanation": "The last layer of a regression must stay without a bend."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical", "question": "Training stops with \"out of memory\", although the network has only a few parameters. What do you try first?", "options": ["More layers", "A different output layer", "A smaller batch, because the values of all the layers are kept for every example", "Fewer training examples"], "correctAnswer": 2, "explanation": "The stored values grow with the batch size, and the parameters don't."},
            {"id": "q9", "type": "ordering", "dimension": "Practical", "question": "Order the steps of the forward pass through a network with one hidden layer.", "items": ["Apply the activation function", "Multiply the inputs by the weights of the hidden layer and add the bias", "Turn the scores into probabilities (for classes)", "Multiply the hidden values by the weights of the output layer and add the bias"], "correctAnswer": [1, 0, 3, 2], "explanation": "Sum, bend, sum, and then the last step for the task."},
            {"id": "q10", "type": "interview", "dimension": "Intuition", "question": "An interviewer asks: *\"Describe the forward pass of an MLP with one hidden layer. Which shapes do the matrices have, and how many parameters are there?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Weighted sums plus bias, an activation function, then again weighted sums plus bias, and at the end nothing, a sigmoid or softmax, depending on the task",
                               "For N examples, d inputs, m hidden neurons and k outputs: X is N×d, W1 is m×d, H is N×m, W2 is k×m, and the output N×k",
                               "(d+1)·m + (m+1)·k parameters; without the activation function, everything would collapse into one linear model"], "explanation": "The steps, the shapes, the count, and why the bend is needed."},
        ]},
        "apply": {
            "instruction": "**Build the forward pass.** In this stage, nothing is learned yet. You build the machine through which everything later will run.\n\n1. `relu` and `layer`: a whole layer for a whole batch.\n2. `forward`, `new_network` and `count_parameters`: any number of layers, with all the values on the way kept (you'll need them for backpropagation).\n3. `swap_neurons`: put the hidden neurons into another order, without the network noticing.\n\nThen comes the reward: a network that somebody has already trained. It has only 13 numbers, and it recognizes with 99.7% whether a point lies in the inner disc. Look at the shape that it draws. How many corners does it have, and how many hidden neurons does the network have?",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "One layer", "description": "Weighted sums for a batch, and the bend.", "tests": M1_TESTS},
                {"id": "m2", "title": "All the layers", "description": "Forward pass, new networks, and counting.", "tests": M2_TESTS},
                {"id": "m3", "title": "Build a twin", "description": "Another order, the same function.", "tests": M3_TESTS},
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
