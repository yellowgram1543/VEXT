"""
Generates C1.3 "Activation Functions" (topics as in Goodfellow Ch. 6.3 and Géron Ch. 11, written in our own words).

Run from the repo root:
    python3 scripts/content/neural-networks/c1_3_activations.py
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
OUT = os.path.join(ROOT, "src", "content", "modules", "neural-networks", "chapters", "03-activation-functions.json")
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
sig = lambda z: 1 / (1 + math.exp(-z))
ds = lambda z: sig(z) * (1 - sig(z))
dt = lambda z: 1 - math.tanh(z) ** 2
gelu = lambda z: z * 0.5 * (1 + math.erf(z / 2**0.5))
assert [round(sig(z), 3) for z in (0, 2, 5)] == [0.5, 0.881, 0.993] and [round(ds(z), 4) for z in (0, 2, 5)] == [0.25, 0.105, 0.0066]
assert round(0.881 * 0.119, 3) == 0.105 and [round(math.tanh(z), 3) for z in (0, 1, 3)] == [0, 0.762, 0.995] and [round(dt(z), 3) for z in (0, 1, 3)] == [1, 0.42, 0.01]
assert abs(math.tanh(1) - (2 * sig(2) - 1)) < 1e-12 and round(1 - 0.762**2, 2) == 0.42
assert 0.25**5 < 0.001 and round(0.25**10 * 1e6, 2) == 0.95 and round(0.105**3, 4) == 0.0012 and round(dt(1) ** 10, 5) == 0.00017
assert [round(gelu(z), 2) for z in (-3, -1, 0, 1, 3)] == [0, -0.16, 0, 0.84, 3.0] and round(sig(1), 2) == 0.73
_g = min((gelu(z / 1000), z / 1000) for z in range(-3000, 0))
assert round(_g[0], 2) == -0.17 and round(_g[1], 2) == -0.75
assert [max(0, -2 * x - 1) for x in (1, 2, 3)] == [0, 0, 0] and 1 - 0.5 * 6 == -2 and 0 - 0.5 * 2 == -1
assert max(abs(z / 100 * sig(1.702 * z / 100) - gelu(z / 100)) for z in range(-500, 501)) < 0.021
# XOR-like shape from two bends
assert [max(0, x) + max(0, -x) for x in (-2, 0, 3)] == [2, 0, 3]
# softplus and step comparison, exercises
assert round(0.25 * 4, 1) == 1 and round(math.log(2), 2) == 0.69 and round(0.5 * 0.5 * 0.25, 4) == 0.0625 and abs(0.01 * -4 + 0.04) < 1e-12

# a signal on its way through 20 layers with 100 neurons (and the slope on its way back), real numbers
def journey(f, df, gain, depth=20, width=100, seed=0):
    rng = np.random.default_rng(seed)
    h, slopes, Ws = rng.normal(size=(200, width)), [], []
    size = [float(h.std())]
    for _ in range(depth):
        W = rng.normal(size=(width, width)) * gain / width**0.5
        z = h @ W.T
        h = f(z)
        slopes.append(df(z))
        Ws.append(W)
        size.append(float(h.std()))
    g = rng.normal(size=h.shape)
    back = [float(np.sqrt(np.mean(g**2)))]
    for W, s in zip(Ws[::-1], slopes[::-1]):
        g = (g * s) @ W
        back.append(float(np.sqrt(np.mean(g**2))))
    return size, [b / back[0] for b in back]


SIG = lambda z: 1 / (1 + np.exp(-z))
J = {"sigmoid": journey(SIG, lambda z: SIG(z) * (1 - SIG(z)), 1.0), "tanh": journey(np.tanh, lambda z: 1 - np.tanh(z) ** 2, 1.0), "ReLU": journey(lambda z: np.maximum(0, z), lambda z: (z > 0) * 1.0, 2**0.5)}
nice = lambda v: f"{v:.2f}" if v >= 0.01 else (f"{v:.4f}" if v >= 0.0001 else f"{v:.0e}".replace("e-0", "e-"))
BACK = [[k] + [nice(v[1][d]) for d in (1, 5, 10, 20)] for k, v in J.items()]
print("back", BACK, "forward", {k: [round(v[0][d], 3) for d in (1, 5, 10, 20)] for k, v in J.items()})

TRACE_CODE = """import math
z = 2
s = 1 / (1 + math.exp(-z))
slope = s * (1 - s)
one_layer = round(slope, 3)
five_layers = round(slope ** 5, 6)
relu_slope = 1 if z > 0 else 0
relu_five = relu_slope ** 5"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {x: (list(q) if isinstance(q, list) else q) for x, q in ns.items() if x not in ("__builtins__", "math")}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[4]["vars"]["one_layer"] == 0.105 and TRACE[5]["vars"]["five_layers"] == 1.3e-05 and TRACE[7]["vars"]["relu_five"] == 1
for step, note in zip(TRACE, ["We need the exponential function.", "The score of a neuron.", "The sigmoid: about 0.88.", "Its slope: s times (1 - s).", "One layer lets about a tenth through.", "Five such layers: practically nothing arrives.", "ReLU, for a positive score: slope 1.", "Five layers, and still everything arrives."]):
    step["note"] = note

CODE_JOURNEY = """import math, random
random.seed(3)

def sigmoid(z): return 1 / (1 + math.exp(-z))
bends = {
    'sigmoid': (sigmoid, lambda z: sigmoid(z) * (1 - sigmoid(z))),
    'tanh':    (math.tanh, lambda z: 1 - math.tanh(z) ** 2),
    'relu':    (lambda z: max(0, z), lambda z: 1 if z > 0 else 0),
}

print('average size of the slope that arrives at the first layer')
print('layers', ''.join(f'{d:>12}' for d in (1, 5, 10, 20)))
for name, (f, slope) in bends.items():
    row = []
    for depth in (1, 5, 10, 20):
        sizes = []
        for _ in range(2000):                       # one neuron per layer, with random weights
            x, total = abs(random.gauss(0, 1)), 1.0
            for _ in range(depth):
                w = abs(random.gauss(0, 1.2))
                total *= w * slope(w * x)           # links of the chain
                x = f(w * x)
            sizes.append(total)
        row.append(sorted(sizes)[1000])             # the middle one of the 2000
    print(f'{name:<7}', ''.join(f'{v:>12.2g}' for v in row))"""

CODE_DEAD = """import random

def train(leak):
    rng = random.Random(5)
    n = 20                                                         # hidden neurons
    w, b = [rng.gauss(0, 1) for _ in range(n)], [rng.uniform(0, 1) for _ in range(n)]
    v, c, rate = [rng.gauss(0, 0.5) for _ in range(n)], 0.0, 0.02
    days = [rng.uniform(0, 1) for _ in range(100)]
    truth = lambda x: 3 * max(0, x - 0.5)

    def learn(x, y):
        nonlocal c
        z = [wi * x + bi for wi, bi in zip(w, b)]
        h = [s if s > 0 else leak * s for s in z]
        error = sum(vi * hi for vi, hi in zip(v, h)) + c - y
        for i in range(n):                                         # you'll derive these lines in C1.6
            back = error * v[i] * (1 if z[i] > 0 else leak)
            v[i], w[i], b[i] = v[i] - rate * error * h[i], w[i] - rate * back * x, b[i] - rate * back
        c -= rate * error

    def report(when):
        dead = sum(all((1 if wi * x + bi > 0 else leak) == 0 for x in days) for wi, bi in zip(w, b))      # no slope at all
        guess = lambda x: sum(vi * (s if s > 0 else leak * s) for vi, s in ((vi, wi * x + bi) for wi, bi, vi in zip(w, b, v))) + c
        loss = sum((guess(x) - truth(x)) ** 2 for x in days) / 100
        print(f'   {when:<32} {dead:>2} of 20 neurons are dead, error {loss:.3f}')

    for step in range(5000):
        learn(days[step % 100], truth(days[step % 100]))
    report('after 5,000 steps')
    learn(0.9, 200)                                                # one typing error: 200 instead of 1.2
    report('right after ONE wrong number')
    for step in range(20000):
        learn(days[step % 100], truth(days[step % 100]))
    report('after 20,000 more normal steps')

for name, leak in [('ReLU', 0.0), ('leaky ReLU with 0.1', 0.1)]:
    print(name)
    train(leak)"""

OUT_JOURNEY, OUT_DEAD = run(CODE_JOURNEY), run(CODE_DEAD)
print(OUT_JOURNEY, OUT_DEAD, sep="\n")

# a real test: handwritten digits (8 x 8 pixels), 32 neurons per hidden layer, 40 epochs, mean of 4 runs, accuracy on new images
import warnings
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
warnings.simplefilter("ignore")
_X, _y = load_digits(return_X_y=True)
_a, _b, _c, _d = train_test_split(_X / 16, _y, test_size=0.4, random_state=0, stratify=_y)
_acc = lambda act, L: 100 * np.mean([MLPClassifier((32,) * L, activation=act, max_iter=40, random_state=s, learning_rate_init=0.003).fit(_a, _c).score(_b, _d) for s in range(4)])
DIGITS = [[name] + [f"{_acc(act, L):.0f}%" for L in (1, 3, 6)] for name, act in (("sigmoid", "logistic"), ("tanh", "tanh"), ("ReLU", "relu"))]
print("digits", DIGITS)
assert DIGITS[0][1:] == ["92%", "74%", "24%"] and DIGITS[1][3] == "97%" and DIGITS[2][3] == "95%"
assert BACK[0][1:] == ["0.23", "0.0007", "5e-7", "3e-13"] and BACK[2][4] == "0.97" and BACK[1][4] == "0.19"

APPLY_STARTER = '''import numpy as np


def sigmoid(z):
    # TODO: 1 / (1 + e^-z) for whole arrays, WITHOUT an overflow for z = -1000.
    # Idea: e = np.exp(-np.abs(z)) is never large. For z >= 0 it's 1 / (1 + e), otherwise e / (1 + e). (np.where)
    pass


def sigmoid_slope(z):
    # TODO: the slope, with the help of sigmoid(z)
    pass


def tanh_slope(z):
    # TODO: np.tanh is already there. What's its slope?
    pass


def leaky(z, a=0.01):
    # TODO: z for positive values, a * z for all the others
    pass


def leaky_slope(z, a=0.01):
    # TODO: 1 for positive values, a for all the others
    pass


def numeric_slope(f, z, h=1e-5):
    # TODO: feel the slope: (f(z + h) - f(z - h)) / (2 * h)
    pass


def chain_slope(f, slope, x, weights):
    # TODO: a network with one neuron per layer: z = w * x, x = f(z), next layer.
    # How strongly does the output react to the FIRST input? Multiply w * slope(z) over all the layers.
    pass


def dead_share(H):
    # TODO: H holds the outputs of a layer (examples x neurons).
    # Which share of the neurons (columns) is 0 for ALL the examples?
    pass


relu, relu_slope = (lambda z: np.maximum(0, z)), (lambda z: (np.asarray(z) > 0) * 1.0)
if sigmoid(np.array([0.0])) is not None and sigmoid_slope(np.array([0.0])) is not None and tanh_slope(0.0) is not None:
    z = np.array([-1000, -2, 0, 2, 1000.0])
    print("sigmoid:", sigmoid(z).round(3), " slope:", sigmoid_slope(z).round(3))
    if numeric_slope(np.tanh, 0.5) is not None:
        z = np.linspace(-3, 3, 7) + 0.1
        print("is the tanh slope right?", np.allclose(tanh_slope(z), numeric_slope(np.tanh, z)))
    if chain_slope(np.tanh, tanh_slope, 1.0, [1.0]) is not None:
        print("how strongly does the output still react to the input? (all weights 1.2, input 1)")
        for name, f, s in [("sigmoid", sigmoid, sigmoid_slope), ("tanh", np.tanh, tanh_slope), ("relu", relu, relu_slope)]:
            print(f"   {name:<8}", [f"{chain_slope(f, s, 1.0, [1.2] * d):.1e}" for d in (1, 5, 10, 20)])
if dead_share(np.zeros((2, 2))) is not None:
    rng = np.random.default_rng(0)
    X, W = rng.normal(size=(500, 10)), rng.normal(size=(100, 10))
    for bias in (0, -3, -6, -9):
        print(f"bias {bias:>3}: {dead_share(relu(X @ W.T + bias)):.0%} of the relu neurons are dead")
'''
M1_TESTS = """import numpy as np
with np.errstate(over='raise', invalid='raise'):
    _s = sigmoid(np.array([-1000.0, -2.0, 0.0, 2.0, 1000.0]))
assert _s is not None, 'sigmoid returns nothing yet'
assert np.allclose(_s, [0, 0.11920292, 0.5, 0.88079708, 1])
_d = sigmoid_slope(np.array([0.0, 2.0, -2.0]))
assert _d is not None, 'sigmoid_slope returns nothing yet'
assert np.allclose(_d, [0.25, 0.10499359, 0.10499359])
_d = tanh_slope(np.array([0.0, 1.0, -1.0]))
assert _d is not None, 'tanh_slope returns nothing yet'
assert np.allclose(_d, [1, 0.41997434, 0.41997434])
_l = leaky(np.array([-3.0, 0.0, 2.0]), 0.1)
assert _l is not None, 'leaky returns nothing yet'
assert np.allclose(_l, [-0.3, 0, 2]) and np.allclose(leaky(np.array([-5.0])), [-0.05])
_l = leaky_slope(np.array([-3.0, 2.0]), 0.1)
assert _l is not None, 'leaky_slope returns nothing yet'
assert np.allclose(_l, [0.1, 1])"""
M2_TESTS = """import numpy as np
_n = numeric_slope(lambda v: v ** 3, np.array([1.0, 2.0]))
assert _n is not None, 'numeric_slope returns nothing yet'
assert np.allclose(_n, [3, 12], atol=1e-6), 'step to both sides: that is much more accurate'
assert abs(numeric_slope(lambda v: v * v * v, 1.0, 0.1) - 3.01) < 1e-9, 'divide by 2 * h, and use the h that is given'
_z = np.array([-2.3, -0.4, 0.7, 1.9])
for _f, _s in [(sigmoid, sigmoid_slope), (np.tanh, tanh_slope), (leaky, leaky_slope)]:
    assert np.allclose(numeric_slope(_f, _z), _s(_z), atol=1e-6)"""
M3_TESTS = """import numpy as np
_f = lambda v: v * v
_c = chain_slope(_f, lambda v: 2 * v, 3.0, [2.0])
assert _c is not None, 'chain_slope returns nothing yet'
assert np.isclose(_c, 24), 'one layer: (2x)^2 = 4x^2 has the slope 8x, so 24 for x = 3'
assert np.isclose(chain_slope(_f, lambda v: 2 * v, 1.0, [1.0, 3.0]), 36), 'two layers: 9 x^4. Pass f(z) on to the next layer, and take the slope at z'
_w = [0.7, -1.3, 0.9, 1.6]
def _net(x):
    for _v in _w:
        x = np.tanh(_v * x)
    return x
assert np.isclose(chain_slope(np.tanh, tanh_slope, 0.4, _w), (_net(0.4 + 1e-6) - _net(0.4 - 1e-6)) / 2e-6)
_d = dead_share(np.array([[0, 1.0, 0, 0], [0, 0, 0, 2.0], [0, 3.0, 0, 0]]))
assert _d is not None, 'dead_share returns nothing yet'
assert np.isclose(_d, 0.5), 'columns 1 and 3 are 0 for every example. A neuron that is only sometimes 0 is not dead'"""
_sol = open(os.path.join(HERE, "solutions", "03-activation-functions.apply.py"), encoding="utf-8").read()
for _q in (M1_TESTS, M2_TESTS, M3_TESTS):
    run(_sol + "\n" + _q)
print(run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("relu, relu_slope = "):]))

S = "1/(1 + exp(0 - x))"
T = "(exp(x) - exp(0 - x))/(exp(x) + exp(0 - x))"
R = "(x + abs(x))/2"
chapter = {
    "id": "nn-activations",
    "slug": "03-activation-functions",
    "title": "Activation Functions",
    "glossary": [
        {"term": "activation function", "definition": "The bend after the weighted sum of a neuron. Without it, a network is only a linear model."},
        {"term": "saturation", "definition": "A neuron is saturated if its score lies where the curve is flat. Then a small change has hardly any effect."},
        {"term": "vanishing gradient", "definition": "The slope gets smaller in every layer, until practically nothing arrives at the first ones."},
        {"term": "dead neuron", "definition": "A ReLU neuron that gives 0 for all the examples. Its slope is 0 everywhere, so it can't learn any more."},
        {"term": "ReLU", "definition": "max(0, z): silent below 0, unchanged above."},
        {"term": "leaky ReLU", "definition": "Like ReLU, but with a small slope below 0, for example 0.01, so that no neuron dies."},
        {"term": "GELU", "definition": "A smooth relative of ReLU, used in most language models."},
    ],
    "stages": {
        "understand": {"blocks": [
            {"id": "u-story", "type": "story", "title": "Twenty Messengers",
             "content": "Meena's aunt lives in a village in the hills. Between them, there are twenty tea stalls, one after the other, and messages travel from stall to stall.\n\nToday, the aunt sends a complaint: \"*Far* too little sugar in the last delivery!\"\n\nThe first messenger is a polite man. He passes it on a little more gently: \"Too little sugar.\" The second one is polite, too: \"Perhaps a bit more sugar.\" The third one: \"The sugar was mentioned.\" When the twentieth messenger arrives at Meena's stall, he drinks a chai, smiles, and says nothing at all.\n\nSo Meena doesn't change anything.\n\n\"The aunt was loud enough,\" says her niece. \"But if each messenger passes on only a quarter, nothing is left after twenty.\"\n\nThe next time, Meena chooses other messengers. They have a simple rule: \"If it's important, I pass it on *exactly* as I heard it. If it isn't, I keep quiet.\" The complaint arrives, as loud as on the first day.\n\nFor about twenty years, this was the riddle of deep neural networks: why do the first layers learn nothing? The answer was hidden in the smallest part of all, the **bend**."},
            {"id": "u-map", "type": "callout", "data": {"variant": "key-idea", "label": "A small curve with great consequences",
             "body": "An activation function is one line of code. But for a long time, the choice of this line decided whether deep networks could be trained at all. Five parts:\n\n1. **What's the bend for?** And what makes a good one?\n2. **Sigmoid and tanh:** values, slopes, and the flat ends.\n3. **The vanishing message:** what happens in a chain of many layers.\n4. **ReLU and its family:** simple, fast, and sometimes dead.\n5. **Which one do I take?** With a real test.\n\nYou need the derivative (A4.1), the chain rule (A4.2), and the forward pass from C1.2. A good place for a break is after part 3."}},
            {"id": "u-why", "type": "callout", "data": {"variant": "definition", "label": "Part 1: What's the bend for?",
             "body": "In C1.2, you saw it: without an **[[activation function]]**, all the layers collapse into one weighted sum. So we need *some* bend. But which one?\n\nA good bend has to do two jobs, in two directions:\n\n- **Forwards** (predicting): it has to be *not a straight line*, so that layers can build something new.\n- **Backwards** (learning): its *slope* has to let the message through that says how the weights should change.\n\nThe step function from C1.1 does the first job perfectly, and the second one not at all: its slope is 0. For everything else in this chapter, remember this one question: **how large is the slope, and where?**"}},
            {"id": "u-we-slope", "type": "worked-example", "title": "Why does the slope decide about learning?",
             "data": [
                 {"label": "One neuron", "content": "Input $x = 2$, weight $w = 0.5$, no bias. The score is $z = 1$, and the output is $h = f(z)$."},
                 {"label": "Turn the weight a little", "content": "$w$ rises by $0.01$. The score rises by $0.01 \\cdot 2 = 0.02$."},
                 {"label": "What does the output do?", "content": "It rises by about *slope times* $0.02$. If the slope of $f$ at the place $z = 1$ is $1$, then by $0.02$. If it's $0.1$, by $0.002$."},
                 {"label": "If the slope is 0", "content": "Then the output doesn't move at all. The network has no way of noticing whether turning this weight was good or bad."},
                 {"label": "In a chain", "content": "The next neuron multiplies by its own weight and its own slope, and so does the next one. So all the slopes on the way are multiplied with each other (the chain rule, A4.2)."}],
             "meta": {"insight": "The slope is a door between a weight and the result. A slope of 1 is an open door, $0.1$ is nearly closed, and 0 is a wall."}},
            {"id": "u-we-two", "type": "worked-example", "title": "What two bends can do together",
             "data": [
                 {"label": "Two neurons", "content": "Both see the same input $x$. The first one calculates $\\max(0, x)$, and the second one $\\max(0, -x)$."},
                 {"label": "Add them up", "content": "$x = 3$: $3 + 0 = 3$. $x = -2$: $0 + 2 = 2$. $x = 0$: $0$."},
                 {"label": "Do you recognize it?", "content": "That's the absolute value $\\lvert x\\rvert$: a V. No straight line can do that."},
                 {"label": "Without the bends", "content": "$x + (-x) = 0$. Nothing at all remains."}],
             "meta": {"insight": "One bend makes a corner, two make a V, and many small corners can follow any curve. How exactly this works is the topic of C1.4."}},
            {"id": "u-sigmoid", "type": "callout", "data": {"variant": "definition", "label": "Part 2: The sigmoid, an old friend",
             "body": "$$\\sigma(z) = \\frac{1}{1 + e^{-z}}, \\qquad \\sigma'(z) = \\sigma(z)\\,(1 - \\sigma(z)).$$\n\nIt squeezes every score between 0 and 1. For a long time, it was *the* activation function, because it looks like a smooth step, and because its values can be read as \"how strongly does the neuron fire?\".\n\nLook at its slope:\n\n- It's largest in the middle, at $z = 0$. And even there, it's only $0.25$.\n- Further out, it quickly gets tiny. The curve is flat there: the neuron is *saturated* (**[[saturation]]**).\n\nSo the sigmoid is one of the polite messengers: at the very best, it passes on a quarter."}},
            {"id": "u-we-sig", "type": "worked-example", "title": "Three places on the sigmoid",
             "data": [
                 {"label": "In the middle: z = 0", "content": "$\\sigma = 0.5$. The slope is $0.5 \\cdot 0.5 = 0.25$. The best case."},
                 {"label": "A little further out: z = 2", "content": "$\\sigma \\approx 0.881$. The slope is $0.881 \\cdot 0.119 \\approx 0.105$. Only a tenth is left."},
                 {"label": "Far out: z = 5", "content": "$\\sigma \\approx 0.993$. The slope is about $0.0066$. The door is practically shut."},
                 {"label": "What does that mean?", "content": "Suppose this neuron is completely wrong: it says $0.993$ and should say 0. Then it would have to learn a lot. But precisely here, almost no message gets through."}],
             "meta": {"insight": "You've seen this in B2.5: that's why the squared error is a bad partner for the sigmoid. At the *output*, the log-loss repairs the problem exactly. In the hidden layers, there's nobody who repairs it."}},
            {"id": "u-tanh", "type": "callout", "data": {"variant": "definition", "label": "Its better brother: tanh",
             "body": "$$\\tanh(z) = \\frac{e^z - e^{-z}}{e^z + e^{-z}}, \\qquad \\tanh'(z) = 1 - \\tanh^2(z).$$\n\nIt has the same shape, only stretched: from $-1$ to $1$ instead of from 0 to 1. In fact, $\\tanh(z) = 2\\sigma(2z) - 1$.\n\nTwo advantages:\n\n- In the middle, the slope is **1**, four times as much as with the sigmoid.\n- The values lie **around 0**, half of them positive and half negative.\n\nBut it's flat on the outside, too: $\\tanh(3) \\approx 0.995$, with a slope of only $0.01$."}},
            {"id": "u-we-zigzag", "type": "worked-example", "title": "Why is it good to lie around 0?",
             "data": [
                 {"label": "A neuron in the second layer", "content": "It gets two values from the first layer, and has the weights $w_1$ and $w_2$. For the correction, you know the rule: *error times input*."},
                 {"label": "With the sigmoid", "content": "The inputs are always positive, for example $0.6$ and $0.7$. If the error is $+1$, both weights go down. If it's $-1$, both go up."},
                 {"label": "The problem", "content": "What if $w_1$ should rise and $w_2$ should fall? In a single step for one example, that's impossible! The network has to go in a zigzag: both up, both down, both up."},
                 {"label": "With tanh", "content": "The inputs can be $0.6$ and $-0.7$. Then one step can raise one weight and lower the other."}],
             "meta": {"insight": "It's the same reason for which you standardize the features (B2.2): learning is easier if the values lie around 0. The hidden values are features as well, only home-made ones."}},
            {"id": "u-viz-two", "type": "visualizer", "title": "The curve, and how much it lets through", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": -6, "max": 6, "label": "score z"}, "y": {"min": -1.1, "max": 1.1, "label": "value / slope"},
                "params": [{"name": "z", "min": -6, "max": 6, "step": 0.1, "value": 2, "label": "your score"}],
                "functions": [{"expr": S, "label": "sigmoid", "color": BLUE}, {"expr": f"({S})*(1 - {S})", "label": "slope of the sigmoid", "color": BLUE, "dashed": True},
                              {"expr": T, "label": "tanh", "color": ORANGE}, {"expr": f"1 - ({T})^2", "label": "slope of tanh", "color": ORANGE, "dashed": True}],
                "points": [{"x": "z", "y": "1/(2 + exp(z) + exp(0 - z))", "label": "sigmoid lets this through", "color": BLUE}, {"x": "z", "y": "4/(2 + exp(2*z) + exp(0 - 2*z))", "label": "tanh lets this through", "color": ORANGE}],
                "instructions": "The dashed curves are the slopes, so the opening of the door. In the middle, tanh opens it completely (1), and the sigmoid only by a quarter. Now go outwards: from about $z = 2$ on, tanh is even *worse* than the sigmoid, because it's saturated earlier. So with tanh, everything depends on the scores staying small."}}},
            {"id": "u-qc-sig", "type": "quick-check", "data": {"question": "A sigmoid neuron gives the value $0.9$. What's its slope at this place? ($\\sigma(1 - \\sigma)$)", "format": "numeric", "answer": "0.09", "tolerance": 0.0001,
             "explanation": "$0.9 \\cdot 0.1 = 0.09$. You don't even need the score: the value is enough. That's practical in code."}},
            {"id": "u-vanish", "type": "callout", "data": {"variant": "theorem", "label": "Part 3: The vanishing message",
             "body": "Take a network with one neuron per layer: $h_1 = f(w_1 x)$, $h_2 = f(w_2 h_1)$, and so on. How strongly does the output react to the very first layer? The chain rule says:\n\n$$\\frac{dh_L}{dx} = \\prod_{l=1}^{L} w_l \\cdot f'(z_l).$$\n\nA *product* with one factor per layer. If the factors are smaller than 1, it shrinks exponentially. This is called the **[[vanishing gradient]]**.\n\nWith the sigmoid, $f' \\le 0.25$. So with weights of about 1, after 10 layers at most $0.25^{10} \\approx 0.000001$ is left: a millionth.\n\nThe opposite exists, too: if the factors are larger than 1, the product *explodes*. Both are the same illness.",
             "proof": "For one layer: $\\frac{dh_l}{dh_{l-1}} = f'(z_l) \\cdot w_l$, because $z_l = w_l h_{l-1}$. The chain rule multiplies the links: $\\frac{dh_L}{dx} = \\frac{dh_L}{dh_{L-1}} \\cdots \\frac{dh_1}{dx}$. For the sigmoid, $\\sigma' = \\sigma(1 - \\sigma)$ is a product of two numbers with the sum 1. It's largest when both are $\\frac12$, so at most $\\frac14$."}},
            {"id": "u-we-chain", "type": "worked-example", "title": "Three layers, by hand",
             "data": [
                 {"label": "The setting", "content": "All the weights are 1, and in each layer the score happens to be $z = 2$."},
                 {"label": "Sigmoid", "content": "The slope is $0.105$ each time. Three layers: $0.105^3 \\approx 0.0012$."},
                 {"label": "Tanh", "content": "The slope at 2 is $1 - 0.964^2 \\approx 0.071$. Three layers: $0.0004$. Even worse!"},
                 {"label": "ReLU", "content": "For a positive score, the slope is exactly 1. Three layers: $1 \\cdot 1 \\cdot 1 = 1$."},
                 {"label": "Consequence", "content": "If the last layer changes its weights by $0.1$, the first one changes them by $0.0001$ with the sigmoid. For it, a thousand steps are like a single one."}],
             "meta": {"insight": "And it's precisely the first layers that matter: everything after them works with their features. A network with frozen first layers is like a house with a painted roof and no foundation."}},
            {"id": "u-viz-chain", "type": "visualizer", "title": "What's left after many layers?", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": 0, "max": 30, "label": "number of layers"}, "y": {"min": 0, "max": 1.6, "label": "what's left of the message"},
                "params": [{"name": "s", "min": 0.05, "max": 1, "step": 0.01, "value": 0.25, "label": "slope of the bend"}, {"name": "w", "min": 0.5, "max": 5, "step": 0.05, "value": 1, "label": "typical weight"}, {"name": "n", "min": 0, "max": 30, "step": 1, "value": 5, "label": "layers"}],
                "functions": [{"expr": "exp(x*log(s*w))", "label": "slope times weight, multiplied per layer", "color": PURPLE}, {"expr": "1", "label": "nothing gets lost", "color": GREY, "dashed": True}],
                "points": [{"x": "n", "y": "exp(n*log(s*w))", "label": "you", "color": ORANGE}],
                "instructions": "With the slope $0.25$ and the weight 1, everything is over after about four layers. Could larger weights help? Set the weight to 4: now $0.25 \\cdot 4 = 1$, and nothing gets lost. But go to $4.2$: after 30 layers, the message is more than four times as loud as at the start. It's like balancing on a knife's edge. Now set the slope to 1 and the weight to 1: that's the calm way, and it's why ReLU is so popular. (In real networks, there's another catch: large weights lead to large scores, and so to saturation.)"}}},
            {"id": "u-table-back", "type": "comparison", "title": "Measured: 100 neurons per layer. How much of the message is left?", "data": {"headers": ["After ... layers", "1", "5", "10", "20"], "items": BACK}},
            {"id": "u-prediction-first", "type": "prediction-prompt", "content": "A network with 10 sigmoid layers is trained for a while. Which layers have changed the most?",
             "data": {"options": ["The first ones, because they see the data", "All of them equally", "The last ones", "The ones in the middle"], "answer": "The last ones.", "explanation": "The message comes from the output and gets weaker from layer to layer on its way to the front. The last layers learn quickly, and the first ones are practically still random. So the last ones try to make the best of random features."}},
            {"id": "u-relu", "type": "callout", "data": {"variant": "definition", "label": "Part 4: ReLU, the simple solution",
             "body": "$$\\text{ReLU}(z) = \\max(0, z), \\qquad \\text{slope} = \\begin{cases} 1 & z > 0 \\\\ 0 & z < 0 \\end{cases}$$\n\nThe **[[ReLU]]** (*rectified linear unit*) was known for a long time, but it was regarded as too crude: it has a corner, and half of it is flat. Around 2010, it turned out that it makes deep networks much easier to train.\n\n- **Open door:** above 0, the slope is exactly 1, in every layer. It never gets saturated there.\n- **Fast:** no $e^z$, only a comparison.\n- **Sparse:** for each example, a part of the neurons is silent. So different examples use different parts of the network.\n\nAnd the corner at 0? There, the slope isn't defined. In practice, one simply takes 0. A score is hardly ever *exactly* 0 anyway."}},
            {"id": "u-we-dead", "type": "worked-example", "title": "How a neuron dies",
             "data": [
                 {"label": "A healthy neuron", "content": "$h = \\max(0, wx + b)$ with $w = 1$ and $b = 0$. The inputs are 1, 2 and 3. It passes on 1, 2 and 3."},
                 {"label": "One huge step", "content": "Somebody has made a typing error in the data, and the learning rate is large. The step is so big that $w$ becomes $-2$, and $b$ becomes $-1$."},
                 {"label": "Now", "content": "The scores are $-3$, $-5$ and $-7$. All negative: the neuron says 0 for every example."},
                 {"label": "Can it recover?", "content": "Its slope is 0 for every example. So for all of them, the message is \"change by 0\". It stays like this for ever: a **[[dead neuron]]**."},
                 {"label": "How bad is that?", "content": "One dead neuron out of 100 hardly matters. But with a learning rate that's too large, half of the network can die, and you only notice that it gets no better."}],
             "meta": {"insight": "A neuron that's silent for *some* examples is healthy: that's its job. It's only dead if it's silent for *all* of them."}},
            {"id": "u-family", "type": "callout", "data": {"variant": "definition", "label": "The family: leaky, smooth, and modern",
             "body": "If the flat half is the problem, then let's open it a crack:\n\n- **[[leaky ReLU]]:** $z$ above 0, and $0.01z$ below. The slope is never 0, so nobody dies.\n- **ELU:** $z$ above 0, and $e^z - 1$ below. It's smooth, and goes down to $-1$, so the values lie closer to 0.\n- **[[GELU]]:** $z \\cdot \\Phi(z)$, where $\\Phi(z)$ is the share of the normal distribution below $z$ (A5.7). It's a ReLU with a round corner. Most language models use it.\n- **SiLU** (also called *Swish*): $z \\cdot \\sigma(z)$. Nearly the same as GELU, and even simpler.\n\nRead the last two like this: \"Pass on $z$, but only with the weight $\\Phi(z)$.\" With a large score, the weight is 1, and with a very negative one 0. In between, it's a gentle transition instead of a hard switch."}},
            {"id": "u-we-gelu", "type": "worked-example", "title": "GELU in a few numbers",
             "data": [
                 {"label": "z = 3", "content": "99.9% of the normal distribution lie below 3. $3 \\cdot 0.999 \\approx 3.0$. Practically ReLU."},
                 {"label": "z = 1", "content": "84% lie below 1. $1 \\cdot 0.84 = 0.84$. A little less than ReLU."},
                 {"label": "z = 0", "content": "$0 \\cdot 0.5 = 0$."},
                 {"label": "z = -1", "content": "16% lie below $-1$. $-1 \\cdot 0.16 = -0.16$. Negative! ReLU would say 0."},
                 {"label": "z = -3", "content": "Only 0.1%. $-3 \\cdot 0.001 \\approx 0$."},
                 {"label": "Strange", "content": "So the curve goes down to $-0.17$ at first (near $z = -0.75$), and then up to 0 again. It's not even monotonic."}],
             "meta": {"insight": "Why should this be better? Nobody has a complete proof. Two things probably help: there's no corner, and slightly negative scores still get a message. In large models, it's a small but measurable gain. In small ones, you usually don't notice any difference."}},
            {"id": "u-viz-family", "type": "visualizer", "title": "The family portrait", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": -4, "max": 3, "label": "score z"}, "y": {"min": -1.1, "max": 3, "label": "output"},
                "params": [{"name": "a", "min": 0, "max": 0.3, "step": 0.01, "value": 0.1, "label": "leak"}, {"name": "z", "min": -4, "max": 3, "step": 0.1, "value": -1, "label": "a score"}],
                "functions": [{"expr": R, "label": "ReLU", "color": GREY}, {"expr": "(x + abs(x))/2 + a*(x - abs(x))/2", "label": "leaky ReLU", "color": BLUE, "dashed": True}, {"expr": "x/(1 + exp(0 - 1.702*x))", "label": "GELU (a close approximation)", "color": PURPLE}, {"expr": "x/(1 + exp(0 - x))", "label": "SiLU", "color": ORANGE, "dashed": True}],
                "points": [{"x": "z", "y": "z/(1 + exp(0 - 1.702*z))", "label": "GELU", "color": PURPLE}, {"x": "z", "y": "(z + abs(z))/2 + a*(z - abs(z))/2", "label": "leaky", "color": BLUE}],
                "instructions": "On the right, all of them are nearly the same: they let the score through. The differences lie on the left. Move the point to $-1$, and compare. Then set the leak to 0: leaky ReLU becomes ReLU. Which of these curves still has a slope at $z = -3$? Only the leaky one."}}},
            {"id": "u-counter", "type": "counterexample", "title": "The corner isn't the problem",
             "meta": {"misconception": "A function with a corner can't be used for gradient descent, because it has no derivative there.",
                      "correction": "It has no derivative at one single point, and for training that's nearly irrelevant. What counts is the slope at the places where the scores really are, and these practically never lie exactly on the corner. If one does, any value between 0 and 1 will do. The step function doesn't fail because of its jump either, but because it's flat everywhere *else*. So don't ask \"is it smooth?\", but \"where is it flat?\"."}},
            {"id": "u-choose", "type": "callout", "data": {"variant": "key-idea", "label": "Part 5: Which one do I take?",
             "body": "**In the hidden layers:**\n\n1. Start with **ReLU**. It's fast, simple, and good nearly everywhere.\n2. If many neurons die: a smaller learning rate, or **leaky ReLU**.\n3. In models like the large language models (transformers): **GELU** or **SiLU**.\n4. **Tanh** and **sigmoid** only for special jobs: tanh in some recurrent networks, and the sigmoid as a *gate* that decides how much may pass (Part D).\n\n**In the output layer**, it's not a matter of taste, but of the task (C1.2):\n\n- a number: no bend\n- yes or no: sigmoid\n- one of several classes: softmax\n\nThese are two different questions! \"Never use the sigmoid\" is only meant for the hidden layers."}},
            {"id": "u-digits", "type": "comparison", "title": "A real test: handwritten digits, accuracy on new images after 40 epochs", "data": {"headers": ["", "1 hidden layer", "3 hidden layers", "6 hidden layers"], "items": DIGITS}},
            {"id": "u-we-digits", "type": "worked-example", "title": "What the table tells you",
             "data": [
                 {"label": "One hidden layer", "content": "All three are close together. In a shallow network, the choice hardly matters."},
                 {"label": "Six layers with the sigmoid", "content": "24%! With ten digits, pure guessing gives 10%. The first layers have learned next to nothing."},
                 {"label": "Would more time help?", "content": "Yes, but very slowly. After 40 epochs, the others are long finished."},
                 {"label": "Tanh", "content": "It keeps up here, even with six layers. The library starts with suitable small weights, so that the scores stay in the steep part. You'll learn this in C2.1."},
                 {"label": "An honest remark", "content": "These small images are easy: even a network *without any bend* gets about 96%. So the table doesn't show how useful a bend is. It shows whether the training gets through at all."}],
             "meta": {"insight": "Deeper isn't automatically better. With the wrong bend, each additional layer made things worse. That's exactly what people experienced in the 1990s, and they concluded that deep networks were a bad idea."}},
            {"id": "u-fill", "type": "fill-step", "title": "Your turn: follow the message back", "data": {"steps": [
                {"content": "Two layers with one neuron each. The weights are $w_1 = 2$ and $w_2 = 3$, and there's no bias. The input is $x = 1$, with ReLU in both layers."},
                {"blank": True, "prompt": "The output of the network is $\\;?$", "format": "numeric", "answer": "6"},
                {"blank": True, "prompt": "Both scores are positive. So the output reacts to the input with the slope $\\;?$", "format": "numeric", "answer": "6"},
                {"content": "Now $w_1 = -2$."},
                {"blank": True, "prompt": "The slope is $\\;?$", "format": "numeric", "answer": "0"}], "explanation": "$2 \\cdot 1 \\cdot 3 \\cdot 1 = 6$: all the weights and slopes multiplied. With $w_1 = -2$, the first score is negative, the door is shut, and nothing gets through any more."}},
            {"id": "u-viz-play", "type": "visualizer", "title": "Race: change the bend yourself", "data": {"lens": "nn-playground", "visualizerData": {
                "dataset": "moons", "hiddenLayers": [6, 6, 6], "activation": "sigmoid", "learningRate": 0.1, "editable": ["hiddenLayers", "activation", "learningRate"], "seed": 1,
                "instructions": "Three hidden layers with the sigmoid. Train for about 200 epochs, and watch the loss: it hardly moves for a long time. Then switch to **tanh**, and after that to **relu** (the network starts from scratch each time). Look at the small pictures of the first layer: with the sigmoid, they stay pale and nearly unchanged."}}},
            {"id": "u-table", "type": "comparison", "title": "Everything at a glance", "data": {"headers": ["", "Range", "Largest slope", "Flat where?", "Use it for"], "items": [
                ["Sigmoid", "0 to 1", "0.25", "both ends", "output (yes/no), gates"], ["Tanh", "−1 to 1", "1", "both ends", "some recurrent networks"], ["ReLU", "0 to ∞", "1", "below 0", "the standard for hidden layers"], ["Leaky ReLU", "−∞ to ∞", "1", "nowhere", "if neurons die"], ["GELU / SiLU", "about −0.2 to ∞", "about 1.1", "far below 0", "transformers"]]}},
            {"id": "u-pitfall-init", "type": "pitfall", "meta": {"misconception": "With ReLU, the vanishing gradient is solved once and for all.",
                "correction": "ReLU only opens the door. But the *weights* are multiplied along the way, too. If they're too small on average, the message fades in spite of ReLU, and if they're too large, it explodes. So three things belong together: a bend with a slope near 1, weights with the right size at the start (C2.1), and layers that keep the values in order (C2.5). Very deep networks also have detours around the layers (Part D)."}},
            {"id": "u-pitfall-last", "type": "pitfall", "meta": {"misconception": "I use the sigmoid at the output, and then a loss that applies the sigmoid itself.",
                "correction": "Then it's applied twice! Many losses in libraries expect the raw *scores* and have the sigmoid or softmax built in (in PyTorch, those with `Logits` in the name, and `CrossEntropyLoss`). The network still learns something, but poorly: a sigmoid of a sigmoid only gives values between 0.5 and 0.73, so it can never be sure. Nobody gives you an error message. Read in the documentation what the loss expects."}},
            {"id": "u-deeper", "type": "go-deeper", "title": "Why just these curves?",
             "content": "**Which bends are allowed?** A network with one hidden layer can approximate any continuous function if the activation is *not a polynomial* (Leshno and others, 1993). So nearly every bend is enough in theory. In practice, how well it can be trained decides.\n\n**Smooth ReLU.** The function $\\ln(1 + e^z)$ is called *softplus*. Its slope is exactly the sigmoid! So the sigmoid is, so to speak, the smooth version of the slope of ReLU.\n\n**Homogeneous.** For ReLU, $f(c z) = c f(z)$ for $c > 0$. That's why you can move factors from one layer to the next (C1.2). It also means that a ReLU network without biases reacts to a brighter image with exactly proportional values.\n\n**A straight piece everywhere.** A ReLU network is a linear function on each region in which the same neurons are active. Its derivative is constant there, and the second derivative is 0. If you need curvature, for example for equations from physics, ReLU is a bad choice, and tanh or a sine are better.\n\n**Learning the bend.** In *PReLU*, the leak is a parameter that's learned. In *maxout*, a neuron takes the maximum of several weighted sums. In the large language models, *gated* variants such as SwiGLU are frequent: one half of the layer decides how much of the other half may pass.\n\n**The neuron as a random switch.** GELU can be read like this: multiply $z$ by 0 or 1 at random, where the 1 is more probable the larger $z$ is. The *average* of this is $z\\,\\Phi(z)$. So it's related to dropout (C2.4).",
             "data": {"level": "advanced"}},
            {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
             "content": "**The spark of 2012.** The network *AlexNet* won a large competition for recognising images by a wide margin. In the paper, the authors point out that it learned several times faster with ReLU than with tanh. Without this, the training would hardly have been feasible in the available time.\n\n**A riddle from 1991.** In his diploma thesis, Sepp Hochreiter analysed why the messages fade in deep and recurrent networks. The solution at that time was a special cell with a \"motorway\" for the message: the LSTM (Part D).\n\n**First aid for a network that doesn't learn.** Look at the hidden values. Are nearly all of them close to 0 or 1 (sigmoid)? Saturated. Are many columns 0 for all the examples (ReLU)? Dead. These are two lines of code, and they save days.\n\n**Saving energy.** Zeros don't have to be multiplied. There are chips and programs that take advantage of the silent ReLU neurons.\n\n**A question of fashion?** Every year, new activation functions appear, and most of them are forgotten again. The gain is often smaller than the difference between two random starts. So first get everything else right, and then try other bends."},
            {"id": "u-summary", "type": "summary", "data": {"points": [
                "Without a bend, a network is only a linear model. The bend needs a slope, so that the network can learn.", "The sigmoid lets at most a quarter through, and hardly anything at the ends.", "Tanh is better, because its slope reaches 1 and its values lie around 0.",
                "In a chain, the slopes are multiplied. That's why the message fades in deep networks.", "ReLU has the slope 1 above 0. Its price: neurons can die.", "Leaky ReLU, GELU and SiLU leave a crack open on the negative side.",
                "Hidden layers: ReLU first. The output layer depends on the task."],
                "formulas": ["\\sigma' = \\sigma(1 - \\sigma) \\le \\tfrac14", "\\tanh' = 1 - \\tanh^2", "\\prod_l w_l f'(z_l)"]}},
        ]},
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "One layer, five layers", "data": {"code": TRACE_CODE, "trace": TRACE, "predict": [{"atStep": 4, "variable": "one_layer", "answer": "0.105"}, {"atStep": 7, "variable": "relu_five", "answer": "1"}]}},
                {"id": "r-code-journey", "type": "runnable-code", "title": "Send a message through 20 layers", "data": {"code": CODE_JOURNEY, "editable": True, "packages": [], "expectedOutput": OUT_JOURNEY}},
                {"id": "r-code-dead", "type": "runnable-code", "title": "One wrong number, and its victims", "data": {"code": CODE_DEAD, "editable": True, "packages": [], "expectedOutput": OUT_DEAD}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw", "data": {"mode": "math", "lines": ["A network has four sigmoid layers with one neuron each, and all the weights are 1.", "The slope of the sigmoid is at most $0.25$.", "So the output reacts to the input with a slope of at most $4 \\cdot 0.25 = 1$.", "Therefore, the vanishing gradient is no problem in this network."],
                    "errorLine": 2, "explanation": "The slopes of the layers are *multiplied*, and not added: $0.25^4 \\approx 0.004$. Not even half a percent of the message is left."}},
                {"id": "r-matching", "type": "matching", "title": "Match the symptom to the cause", "data": {
                    "left": ["The first layers don't change (sigmoid)", "Many columns are 0 for all the examples", "Nearly all the hidden values are −1 or 1", "The network can never predict a negative temperature", "The probabilities all lie between 0.5 and 0.73"],
                    "right": ["Vanishing gradient", "Dead ReLU neurons", "Saturated tanh: the scores are too large", "ReLU after the last layer", "The sigmoid was applied twice"], "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]], "explanation": "All five run without an error message. You only find them if you look at the values."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall", "data": {"shuffle": True, "cards": [
                    {"front": "The largest slope of the sigmoid", "back": "$0.25$, at $z = 0$."}, {"front": "The slope of tanh, from its value h", "back": "$1 - h^2$"},
                    {"front": "What does \"saturated\" mean?", "back": "The score lies where the curve is flat. Hardly any message gets through."}, {"front": "Why does the gradient vanish in deep networks?", "back": "The slopes of the layers are multiplied, and they're smaller than 1."},
                    {"front": "The slope of ReLU", "back": "1 above 0, and 0 below."}, {"front": "When is a ReLU neuron dead?", "back": "If its score is negative for ALL the examples."},
                    {"front": "What does leaky ReLU do differently?", "back": "It has a small slope below 0 as well."}, {"front": "The first choice for hidden layers?", "back": "ReLU."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back", "data": {"prompt": "In 3–5 sentences, explain with the twenty messengers why networks with many sigmoid layers learn so badly, and what ReLU does differently.", "minChars": 100,
                    "modelAnswer": "After a mistake, a message goes from the end of the network to the front, and each layer passes it on. A sigmoid layer passes on at most a quarter of it, like a polite messenger who softens every complaint. After ten or twenty layers, practically nothing is left, so the first layers don't know that they should change. ReLU passes the message on completely if the neuron was active, and otherwise not at all. So it still arrives after many layers. The price is that a neuron that is never active doesn't hear anything any more.",
                    "rubric": ["The message goes from layer to layer", "The sigmoid weakens it each time, and the factors are multiplied", "ReLU passes it on unchanged or not at all"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator", "instruction": "A network with one neuron per layer has three layers with tanh and the weights $1, 1, 1$. The input is $x = 1$. Calculate the values of all the layers, the slopes, and how strongly the output reacts to the input. (Use $\\tanh(1) \\approx 0.762$, $\\tanh(0.762) \\approx 0.642$, $\\tanh(0.642) \\approx 0.566$.)",
                 "solution": "**Forwards:** $h_1 = 0.762$, $h_2 = 0.642$, $h_3 = 0.566$.\n\n**Slopes** ($1 - h^2$): $1 - 0.581 = 0.419$, $1 - 0.412 = 0.588$, $1 - 0.320 = 0.680$.\n\n**Product:** $0.419 \\cdot 0.588 \\cdot 0.680 \\approx 0.168$.\n\nSo about a sixth is left after three layers. Notice two things: the slopes get *larger* from layer to layer, because the values move towards 0, into the steep part. And with the sigmoid, it would have been at most $0.25^3 \\approx 0.016$, ten times less."},
                {"id": "r-p2", "iconName": "help", "instruction": "You inspect a trained network with 200 ReLU neurons. For 1,000 examples, 80 neurons are always 0, 100 are sometimes 0, and 20 are never 0. How do you judge these three groups? What do you do?",
                 "solution": "**100 sometimes 0:** healthy. They tell different examples apart. That's exactly what they're for.\n\n**80 always 0:** dead (at least for this data). 40% of the layer does nothing. Probable causes: a learning rate that's too large, outliers in the data, or a strongly negative bias. Remedy: a smaller learning rate, clean data, leaky ReLU. If the result is good enough, you can also simply remove them: the network gets smaller and gives exactly the same answers.\n\n**20 never 0:** they never use their bend, so for this data they're simply linear. That isn't a mistake, but if *all* of them were like this, the layer would be useless."},
                {"id": "r-p3", "iconName": "calculator", "instruction": "Somebody suggests $f(z) = z^2$ as an activation function. Look at the slope at $z = 0$, $1$ and $10$. What happens forwards in a network with five layers, if the input is 2 and all the weights are 1? What's your verdict?",
                 "solution": "**Slope:** $2z$, so $0$, $2$ and $20$. It grows without end.\n\n**Forwards:** $2 \\to 4 \\to 16 \\to 256 \\to 65{,}536 \\to 4{,}294{,}967{,}296$. After five layers, more than four billion! With an input of $0.5$, on the other hand, it would be practically 0 after five layers.\n\n**Verdict:** the values explode or vanish, and so do the messages. In addition, $z = 3$ and $z = -3$ can't be told apart. And as a polynomial, it's the one kind of bend with which one hidden layer can't approximate everything. For very special, shallow networks it's sometimes used, but not for ordinary ones."},
                {"id": "r-p4", "iconName": "calculator", "instruction": "Prove that $\\tanh(z) = 2\\sigma(2z) - 1$, and use it to explain why the slope of tanh in the middle is exactly four times as large as that of the sigmoid.",
                 "solution": "$2\\sigma(2z) - 1 = \\frac{2}{1 + e^{-2z}} - 1 = \\frac{2 - 1 - e^{-2z}}{1 + e^{-2z}} = \\frac{1 - e^{-2z}}{1 + e^{-2z}}$. Multiply the top and the bottom by $e^z$: $\\frac{e^z - e^{-z}}{e^z + e^{-z}} = \\tanh(z)$ ✓.\n\n**Slope:** with the chain rule, $\\tanh'(z) = 2 \\cdot \\sigma'(2z) \\cdot 2 = 4\\sigma'(2z)$. At $z = 0$, that's $4 \\cdot 0.25 = 1$.\n\nThe one factor 2 comes from the height (from $-1$ to 1 instead of 0 to 1), and the other one from the width (it's squeezed together). That's also why it saturates twice as early."},
            ],
        },
        "practice": {"tabs": {
            "math": {"questions": [
                {"id": "pm-1", "type": "math-numerical", "question": "What's the largest slope of the sigmoid?", "answer": "0.25", "tolerance": 0.001, "hint": "At $z = 0$, where $\\sigma = 0.5$."},
                {"id": "pm-2", "type": "math-numerical", "question": "A tanh neuron has the value $h = 0.8$. What's its slope?", "answer": "0.36", "tolerance": 0.001, "hint": r"Use the tanh derivative identity: $\tanh'(z) = 1 - \tanh^2(z) = 1 - h^2$."},
                {"id": "pm-3", "type": "math-numerical", "question": "Leaky ReLU with the leak $0.01$. What's the output for $z = -5$?", "answer": "-0.05", "tolerance": 0.0001, "hint": r"For negative inputs $z < 0$, Leaky ReLU outputs $\alpha \cdot z$."},
                {"id": "pm-4", "type": "math-numerical", "question": "Two sigmoid layers with the weights 1, both in the middle ($\\sigma = 0.5$). How much of the message is left?", "answer": "0.0625", "tolerance": 0.0001, "hint": r"Multiply the sigmoid derivative $\sigma(1 - \sigma)$ across each layer."},
                {"id": "pm-5", "type": "math-numerical", "question": "The slope of a layer is $0.25$. How large would its weight have to be, so that nothing gets lost?", "answer": "4", "tolerance": 0.001, "hint": "Weight times slope should be 1."},
                {"id": "pm-6", "type": "math-numerical", "question": "Three ReLU layers with the weights $2$, $0.5$ and $3$, all with positive scores. How strongly does the output react to the input?", "answer": "3", "tolerance": 0.001, "hint": "All the slopes are 1, so multiply the weights."},
                {"id": "pm-7", "type": "math-numerical", "question": "A ReLU neuron has $w = 2$ and $b = -5$. For which input $x$ does it start to speak?", "answer": "2.5", "tolerance": 0.001, "hint": r"Find the input $x$ where the pre-activation $wx + b$ crosses $0$."},
                {"id": "pm-8", "type": "math-numerical", "question": "The outputs of 4 neurons for 3 examples: $(0, 2, 0, 1)$, $(0, 0, 0, 3)$, $(0, 5, 0, 0)$. How many neurons are dead (for this data)?", "answer": "2", "tolerance": 0.001, "hint": "Look at the columns."},
                {"id": "pm-9", "type": "math-numerical", "question": "SiLU is $z \\cdot \\sigma(z)$. What's its value at $z = 2$? ($\\sigma(2) \\approx 0.881$; 2 decimals)", "answer": "1.76", "tolerance": 0.006, "hint": r"Multiply $z$ by the given value of $\sigma(z)$."},
            ]},
            "coding": {"questions": [
                {"id": "pc-1", "type": "code-completion", "instruction": "Write `slope_from_value(name, h)`: the slope of an activation function, if you only know its *output* `h`. `name` is `'sigmoid'`, `'tanh'` or `'relu'`.",
                 "initialCode": "def slope_from_value(name, h):\n    # TODO\n    pass\n\nprint(slope_from_value('sigmoid', 0.5), slope_from_value('tanh', 0.5), slope_from_value('relu', 7), slope_from_value('relu', 0))",
                 "solution": "def slope_from_value(name, h):\n    if name == 'sigmoid':\n        return h * (1 - h)\n    if name == 'tanh':\n        return 1 - h ** 2\n    return 1 if h > 0 else 0\n\nprint(slope_from_value('sigmoid', 0.5), slope_from_value('tanh', 0.5), slope_from_value('relu', 7), slope_from_value('relu', 0))", "expected": "0.25 0.75 1 0",
                 "tests": "assert slope_from_value('sigmoid', 0.5) is not None, 'nothing is returned yet'\nassert slope_from_value('sigmoid', 0.5) == 0.25 and slope_from_value('sigmoid', 1) == 0\nassert slope_from_value('tanh', 0.5) == 0.75 and slope_from_value('tanh', -0.5) == 0.75\nassert slope_from_value('relu', 7) == 1 and slope_from_value('relu', 0) == 0, 'the slope of relu is 1 or 0, and not the value itself'", "hints": ["All three slopes can be calculated from the output alone. That's why networks don't have to store the scores."]},
                {"id": "pc-2", "type": "code-completion", "instruction": "Write `gelu(z)`: $z$ times the share of the normal distribution below $z$. The share is `0.5 * (1 + math.erf(z / math.sqrt(2)))`. Round to 3 decimals.",
                 "initialCode": "import math\n\ndef gelu(z):\n    # TODO\n    pass\n\nprint([gelu(z) for z in (-3, -1, 0, 1, 3)])",
                 "solution": "import math\n\ndef gelu(z):\n    return round(z * 0.5 * (1 + math.erf(z / math.sqrt(2))), 3)\n\nprint([gelu(z) for z in (-3, -1, 0, 1, 3)])", "expected": "[-0.004, -0.159, 0.0, 0.841, 2.996]",
                 "tests": "assert gelu(1) is not None, 'nothing is returned yet'\nassert gelu(1) == 0.841 and gelu(-1) == -0.159\nassert gelu(0) == 0 and gelu(10) == 10\nassert gelu(-0.75) == -0.17, 'near its lowest point'", "hints": ["First the share, and then multiply it by `z`."]},
                {"id": "pc-3", "type": "code-completion", "instruction": "Write `left_after(slopes, weights)`: how much of the message is left for *each* layer, seen from the back? The lists hold slope and weight per layer, from front to back. The last layer gets the message 1. The one before it gets 1 × weight × slope of the last layer, and so on. Return the list from front to back.",
                 "initialCode": "def left_after(slopes, weights):\n    # TODO\n    pass\n\nprint(left_after([0.25, 0.25, 0.25], [1, 1, 1]))",
                 "solution": "def left_after(slopes, weights):\n    message, result = 1, []\n    for s, w in zip(reversed(slopes), reversed(weights)):\n        result.append(message)\n        message = message * w * s\n    return result[::-1]\n\nprint(left_after([0.25, 0.25, 0.25], [1, 1, 1]))", "expected": "[0.0625, 0.25, 1]",
                 "tests": "assert left_after([0.25, 0.25, 0.25], [1, 1, 1]) is not None, 'nothing is returned yet'\nassert left_after([0.25, 0.25, 0.25], [1, 1, 1]) == [0.0625, 0.25, 1]\nassert left_after([9, 0.5, 1], [9, 4, 3]) == [6, 3, 1], 'the slope and weight of the first layer are not needed for its own message'\nassert left_after([1, 0, 1], [1, 1, 1]) == [0, 1, 1], 'a closed door: nothing gets through to the front'\nassert left_after([0.5], [2]) == [1]", "hints": ["Go through the layers from back to front, and turn the list round at the end.", "First store the message for this layer, and then multiply."]},
            ]},
            "concept": {"questions": [
                {"id": "pcon-1", "question": "Why does the step function not work for training, although it isn't linear?", "options": ["It has a jump", "It's too slow", "Its slope is 0 nearly everywhere, so no message gets through", "It only gives whole numbers"], "correctAnswer": 2, "explanation": "The jump itself wouldn't be the problem. ReLU has a corner, too, and works very well."},
                {"id": "pcon-2", "question": "After a restart with a learning rate that's ten times larger, your ReLU network always gives the same output, for every input. What has probably happened?", "options": ["All the neurons of a layer have died", "The gradient has vanished because of saturation", "The network has memorized the data", "The output layer is missing"], "correctAnswer": 0, "explanation": "If a whole layer gives 0, only the biases after it are left. They're the same for every input."},
                {"id": "pcon-3", "question": "For which layer is the sigmoid still the right choice?", "options": ["For the first hidden layer", "For all the hidden layers in deep networks", "For none", "For the output of a yes/no question"], "correctAnswer": 3, "explanation": "There, a value between 0 and 1 is exactly what we want, and the log-loss makes up for its flat ends."},
            ]},
        }},
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory", "question": "Which statements are true? Select all.", "options": ["The slope of the sigmoid is never larger than 0.25", "ReLU can't be used, because it has a corner", "In a chain of layers, weights and slopes are multiplied", "A neuron that is 0 for some examples is dead", "Tanh gives values around 0"], "correctAnswer": [0, 2, 4], "explanation": "The corner does no harm, and only a neuron that's silent for *all* the examples is dead."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical", "question": "A sigmoid neuron has the output $0.8$. What's its slope?", "correctAnswer": "0.16", "tolerance": 0.0005, "explanation": "$0.8 \\cdot 0.2 = 0.16$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory", "question": "The sigmoid is out of date and shouldn't be used anywhere in a network any more.", "options": ["True", "False"], "correctAnswer": 1, "explanation": "False: in hidden layers, it's rarely a good choice, but at the output for yes/no questions and in gates, it's exactly right."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical", "question": "Three layers with one neuron each: the weights are $2, 1, 2$ and the slopes $0.5, 0.5, 0.5$. How strongly does the output react to the input?", "correctAnswer": "0.5", "tolerance": 0.001, "explanation": "$(2 \\cdot 0.5)(1 \\cdot 0.5)(2 \\cdot 0.5) = 0.5$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition", "question": "Why do deep networks learn so much better with ReLU than with the sigmoid?", "options": ["Because ReLU is smooth", "Because its values lie between 0 and 1", "Because no neuron can ever be 0", "Because its slope is 1 for active neurons, so the message isn't weakened by the bend"], "correctAnswer": 3, "explanation": "The sigmoid multiplies the message by at most a quarter in every layer."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical", "question": "A leaky ReLU has the leak $0.1$. What's its output for $z = -4$?", "correctAnswer": "-0.4", "tolerance": 0.001, "explanation": "$0.1 \\cdot (-4) = -0.4$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding", "question": "This network trains without an error message, but its probabilities are never above 0.73. Why?", "code": "p = sigmoid(h @ W2.T + b2)\nloss = bce_with_logits(p, y)      # expects raw scores",
             "options": ["`W2.T` must be `W2`", "The sigmoid is applied twice: the loss expects the scores, not the probabilities", "ReLU is missing at the output", "The learning rate is too large"], "correctAnswer": 1, "explanation": "The loss applies the sigmoid to a number between 0 and 1. The result is at most $\\sigma(1) \\approx 0.73$."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical", "question": "In a network with 8 tanh layers, nearly all the values of the third layer are $-0.99$ or $0.99$. What does that tell you?", "options": ["The layer has learned perfectly", "The layer is dead", "The neurons are saturated: the scores are too large, and hardly any message gets through", "The data is unbalanced"], "correctAnswer": 2, "explanation": "At $0.99$, the slope is only about $0.02$. Smaller starting weights or a smaller learning rate help."},
            {"id": "q9", "type": "ordering", "dimension": "Practical", "question": "Order the activation functions by their largest possible slope, from small to large.", "items": ["Tanh (1)", "Step function (0)", "GELU (about 1.1)", "Sigmoid (0.25)"], "correctAnswer": [1, 3, 0, 2], "explanation": "0, then 0.25, then 1, and then about 1.1."},
            {"id": "q10", "type": "interview", "dimension": "Intuition", "question": "An interviewer asks: *\"What is the vanishing gradient problem, and how does the activation function influence it?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Going backwards, the gradient is multiplied by weight times slope in every layer; if these factors are below 1, it shrinks exponentially, and the first layers hardly learn",
                               "The sigmoid has a slope of at most 0.25, and sigmoid and tanh are flat at the ends (saturation)",
                               "ReLU has the slope 1 for active neurons, but neurons can die; leaky ReLU or GELU help, and so do a good initialization and normalization"], "explanation": "The product, the slopes, and the remedies with their price."},
        ]},
        "apply": {
            "instruction": "**Build a toolbox of bends, and test it.**\n\n1. `sigmoid`, `sigmoid_slope`, `tanh_slope`, `leaky`, `leaky_slope`: so carefully that even a score of $-1000$ does no harm.\n2. `numeric_slope`: feel every slope with a tiny step. This little function is the best friend of everybody who calculates derivatives by hand. You'll need it again for backpropagation.\n3. `chain_slope` and `dead_share`: two instruments that show whether a deep network is ill.\n\nThen compare the three rows: after 20 layers with the weight 1.2, practically nothing is left with the sigmoid, and with tanh only a ten-thousandth. And with ReLU? The number *grows*. That's the other illness. Which weight would keep it exactly at 1?",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Curves and slopes", "description": "Five functions, safe for large numbers.", "tests": M1_TESTS},
                {"id": "m2", "title": "Trust, but check", "description": "Measure a slope with a tiny step.", "tests": M2_TESTS},
                {"id": "m3", "title": "Two instruments", "description": "The slope through many layers, and dead neurons.", "tests": M3_TESTS},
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
