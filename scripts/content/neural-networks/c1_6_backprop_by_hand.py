"""
Generates C1.6 "Backpropagation by Hand" (topics as in Goodfellow Ch. 6.5 and Géron Ch. 10, written in our own words).

Run from the repo root:
    python3 scripts/content/neural-networks/c1_6_backprop_by_hand.py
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
OUT = os.path.join(ROOT, "src", "content", "modules", "neural-networks", "chapters", "06-backpropagation-by-hand.json")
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


def _fwd(p, x):
    z = [p[0] * x[0] + p[1] * x[1] + p[2], p[3] * x[0] + p[4] * x[1] + p[5]]
    return z, [relu(q) for q in z], p[6] * relu(z[0]) + p[7] * relu(z[1]) + p[8]


def _back(p, x, t, bug=None):
    z, h, y = _fwd(p, x)
    d = y - t
    g = [1 if q > 0 or bug == "gate" else 0 for q in z]
    a, b = [d * (1 if bug == "weight" else v) * k for v, k in zip(p[6:8], g)]
    return [a * x[0], a * x[1], a, b * x[0], b * x[1], b, d * h[0], d * h[1], d]


# one neuron: x = 2, w = 3, b = -1, truth 3
_L = lambda w, b=-1: (relu(2 * w + b) - 3) ** 2 / 2
assert _L(3) == 2 and round((_L(3.01) - _L(3)) / 0.01, 2) == 4.02 and round((_L(3.01) - _L(2.99)) / 0.02, 6) == 4
# a chain: x = 1, w1 = 2, w2 = 3, truth 5
_C = lambda a, b: (relu(b * relu(a)) - 5) ** 2 / 2
assert _C(2, 3) == 0.5 and round((_C(2.0001, 3) - _C(1.9999, 3)) / 0.0002, 4) == 3 and round((_C(2, 3.0001) - _C(2, 2.9999)) / 0.0002, 4) == 2
# the 2-2-1 network
P0 = [1, 1, -1, 2, -1, -1, 3, -1, 4]
assert _fwd(P0, (2, 1)) == ([2, 2], [2, 2], 8) and _back(P0, (2, 1), 10) == [-12, -6, -6, 4, 2, 2, -4, -4, -2]
assert _fwd(P0, (0, 2)) == ([1, -3], [1, 0], 7) and _back(P0, (0, 2), 5) == [0, 12, 6, 0, 0, 0, 2, 0, 2]
assert [(a + b) / 2 for a, b in zip(_back(P0, (2, 1), 10), _back(P0, (0, 2), 5))] == [-6, 3, 0, 2, 1, 1, -1, -2, 0]


def _numeric(p, x, t, e=1e-5):
    out = []
    for i in range(9):
        u, d = list(p), list(p)
        u[i] += e
        d[i] -= e
        out.append(((_fwd(u, x)[2] - t) ** 2 - (_fwd(d, x)[2] - t) ** 2) / 2 / (2 * e))
    return out


for _x, _t in (((2, 1), 10), ((0, 2), 5)):
    assert np.allclose(_numeric(P0, _x, _t), _back(P0, _x, _t), atol=1e-6)
RATES = []
for _r in (0.001, 0.01, 0.02, 0.03, 0.1):
    _q = [a - _r * g for a, g in zip(P0, _back(P0, (2, 1), 10))]
    _y = _fwd(_q, (2, 1))[2]
    RATES.append([str(_r), f"{_y:.2f}", f"{(_y - 10) ** 2 / 2:.2f}"])
print("rates", RATES)
assert RATES[1] == ["0.01", "9.39", "0.19"] and RATES[4] == ["0.1", "22.76", "81.41"]
_q = [a - 0.01 * g for a, g in zip(P0, _back(P0, (2, 1), 10))]
assert np.allclose(_q, [1.12, 1.06, -0.94, 1.96, -1.02, -1.02, 3.04, -0.96, 4.02]) and np.allclose(_fwd(_q, (2, 1))[0], [2.36, 1.88])
# the last output weight changed before the hidden blame is calculated: v1 = 3.04
assert abs(-2 * 3.04 * 2 + 12.16) < 1e-9
# a value that is used twice
_B = lambda h: ((3 * h - 4) ** 2 + (-2 * h + 2) ** 2) / 2      # h = 2: outputs 2 and -2... errors 2 and -2
assert (3 * 2 - 4, -2 * 2 + 2) == (2, -2) and round((_B(2.0001) - _B(1.9999)) / 0.0002, 4) == 2 * 3 + (-2) * (-2) == 10
assert 64 * 32 + 32 + 32 * 10 + 10 == 2410

TRUE = lambda x: 5 + 4 * relu(x[0] - 1) + 6 * relu(x[1] - x[0])
BUGS = []
for _name, _bug in (("Everything right", None), ("The gate forgotten", "gate"), ("The output weight forgotten", "weight")):
    p, row = [-1, 1, 0, 1, 0, 0, 1, 1, 3], [_name]
    D = [((a, b), TRUE((a, b))) for a in range(3) for b in range(3)]
    for n in range(3001):
        if n in (0, 100, 1000, 3000):
            row.append(f"{sum((_fwd(p, x)[2] - t) ** 2 / 2 for x, t in D) / 9:.2f}")
        g = [sum(c) / 9 for c in zip(*[_back(p, x, t, _bug) for x, t in D])]
        p = [a - 0.02 * s for a, s in zip(p, g)]
    BUGS.append(row)
print("bugs", BUGS)
assert BUGS[0][1:] == ["15.72", "0.39", "0.00", "0.00"] and BUGS[1][4] == "3.25" and BUGS[2][4] == "0.00"

TRACE_CODE = """x, w, b, truth = 2, 3, -1, 3
z = w * x + b
h = max(0, z)
loss = (h - truth) ** 2 / 2
blame_h = h - truth
blame_z = blame_h * (1 if z > 0 else 0)
slope_w = blame_z * x
slope_b = blame_z * 1"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {x: (list(q) if isinstance(q, list) else q) for x, q in ns.items() if x != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[5]["vars"]["blame_z"] == 2 and TRACE[6]["vars"]["slope_w"] == 4 and TRACE[3]["vars"]["loss"] == 2
for step, note in zip(TRACE, ["Input, weight, bias, and what would have been right.", "Forwards: the score.", "Forwards: the bend. 5 is positive, so it passes.", "Forwards: half the squared error.", "Backwards: the prediction is 2 too high.", "Backwards through the bend: the gate is open.", "The weight gets the blame times what came in.", "The bias gets the blame itself."]):
    step["note"] = note

CODE_HAND = """def forward_and_back(x, truth, w, b, v, c):
    # forwards: keep every value
    z = [w[i][0] * x[0] + w[i][1] * x[1] + b[i] for i in range(2)]
    h = [max(0, q) for q in z]
    y = v[0] * h[0] + v[1] * h[1] + c
    print(f'evening {x}, truth {truth}')
    print('   forwards : z =', z, ' h =', h, ' y =', y, ' loss =', (y - truth) ** 2 / 2)
    # backwards: first the output, then the hidden layer
    d = y - truth
    blame = [d * v[i] * (1 if z[i] > 0 else 0) for i in range(2)]
    print('   blame    : output', d, ' hidden', blame)
    print('   slopes v :', [d * q for q in h], ' c:', d)
    for i in range(2):
        print(f'   slopes w{i + 1}:', [blame[i] * q for q in x], f' b{i + 1}:', blame[i])

w, b, v, c = [[1, 1], [2, -1]], [-1, -1], [3, -1], 4
forward_and_back((2, 1), 10, w, b, v, c)
forward_and_back((0, 2), 5, w, b, v, c)"""

CODE_BUGS = """def relu(z): return max(0, z)
truth = lambda cold, market: 5 + 4 * relu(cold - 1) + 6 * relu(market - cold)
evenings = [((a, b), truth(a, b)) for a in range(3) for b in range(3)]

def forward(p, x):
    z1, z2 = p[0] * x[0] + p[1] * x[1] + p[2], p[3] * x[0] + p[4] * x[1] + p[5]
    return z1, z2, p[6] * relu(z1) + p[7] * relu(z2) + p[8]

def slopes(p, x, t, bug):
    z1, z2, y = forward(p, x)
    d = y - t
    gate1, gate2 = (1, 1) if bug == 'no gate' else (z1 > 0, z2 > 0)
    v1, v2 = (1, 1) if bug == 'no output weight' else (p[6], p[7])
    a, b = d * v1 * gate1, d * v2 * gate2
    return [a * x[0], a * x[1], a, b * x[0], b * x[1], b, d * relu(z1), d * relu(z2), d]

def loss(p): return sum((forward(p, x)[2] - t) ** 2 / 2 for x, t in evenings) / 9

for bug in ('nothing wrong', 'no gate', 'no output weight'):
    p, log = [-1, 1, 0, 1, 0, 0, 1, 1, 3], []
    for step in range(1001):
        if step in (0, 100, 1000): log.append(f'{loss(p):.2f}')
        table = [slopes(p, x, t, bug) for x, t in evenings]
        p = [q - 0.02 * sum(column) / 9 for q, column in zip(p, zip(*table))]
    # the check: turn one weight a little, and compare
    p, e = [-1, 1, 0.5, 1, 0, 0, 1.5, 1, 3], 1e-5
    up, down = list(p), list(p)
    up[0] += e; down[0] -= e
    felt = (loss(up) - loss(down)) / (2 * e)
    said = sum(slopes(p, x, t, bug)[0] for x, t in evenings) / 9
    print(f'{bug:<17} loss {log}   slope of w11: felt {felt:.3f}, calculated {said:.3f}')"""

OUT_HAND, OUT_BUGS = run(CODE_HAND), run(CODE_BUGS)
print(OUT_HAND, OUT_BUGS, sep="\n")

APPLY_STARTER = '''# The network: 2 inputs, 2 hidden ReLU neurons, 1 output without a bend.
# All nine numbers are in ONE list:  p = [w11, w12, b1,  w21, w22, b2,  v1, v2, c]
# (w21 belongs to hidden neuron 2 and input 1.)


def forward(p, x):
    # TODO: return the tuple (z1, z2, y): both scores BEFORE the bend, and the prediction
    pass


def loss(p, x, truth):
    # TODO: half the squared error
    pass


def backward(p, x, truth):
    # TODO: all nine slopes, in the same order as in p.
    # 1. forwards  2. blame of the output  3. blame of the hidden neurons  4. blame times input
    pass


def numeric(p, x, truth, e=1e-5):
    # TODO: turn each of the nine numbers a little up and down (in a COPY of p), and feel the slope
    pass


def train(p, examples, rate, steps):
    # TODO: examples is a list of pairs (x, truth). In each step: the mean of all the slopes, then one step downhill.
    # Return the new list. Don't change the old one.
    pass


p = [1, 1, -1, 2, -1, -1, 3, -1, 4]
if forward(p, (2, 1)) is not None and loss(p, (2, 1), 10) is not None:
    print("forwards:", forward(p, (2, 1)), " loss:", loss(p, (2, 1), 10))
    if backward(p, (2, 1), 10) is not None:
        print("calculated:", backward(p, (2, 1), 10))
        if numeric(p, (2, 1), 10) is not None:
            print("felt:      ", [round(s, 4) for s in numeric(p, (2, 1), 10)])
            print("a silent neuron:", backward(p, (0, 2), 5))
examples = [((a, b), 5 + 4 * max(0, a - 1) + 6 * max(0, b - a)) for a in range(3) for b in range(3)]
start = [-1, 1, 0, 1, 0, 0, 1, 1, 3]
if train(start, examples, 0.02, 1) is not None:
    for steps in (0, 100, 1000):
        q = train(start, examples, 0.02, steps)
        print(f"after {steps:>4} steps: mean loss {sum(loss(q, x, t) for x, t in examples) / 9:.3f}")
'''
M1_TESTS = """_p = [1, 1, -1, 2, -1, -1, 3, -1, 4]
_f = forward(_p, (2, 1))
assert _f is not None, 'forward returns nothing yet'
assert tuple(_f) == (2, 2, 8)
assert tuple(forward(_p, (0, 2))) == (1, -3, 7), 'return the scores BEFORE the bend, but use the values AFTER it for the prediction'
assert tuple(forward([2, 3, 5, 7, 11, 13, 17, 19, 23], (1, 2))) == (13, 42, 13 * 17 + 42 * 19 + 23)
assert loss(_p, (2, 1), 10) is not None, 'loss returns nothing yet'
assert loss(_p, (2, 1), 10) == 2 and loss(_p, (0, 2), 5) == 2 and loss(_p, (0, 2), 4) == 4.5"""
M2_TESTS = """_p = [1, 1, -1, 2, -1, -1, 3, -1, 4]
_g = backward(_p, (2, 1), 10)
assert _g is not None, 'backward returns nothing yet'
assert len(_g) == 9 and list(_g) == [-12, -6, -6, 4, 2, 2, -4, -4, -2]
assert list(backward(_p, (0, 2), 5)) == [0, 12, 6, 0, 0, 0, 2, 0, 2], 'neuron 2 is silent here: no blame gets through'
assert not any(backward(_p, (2, 1), 8)), 'no error, no slopes'
_q = [0.5, -1.0, 2.0, 1.5, 0.5, -0.5, -2.0, 3.0, 1.0]
assert [round(s, 6) for s in backward(_q, (3, 2), 4)] == [-54, -36, -18, 81, 54, 27, 13.5, 45, 9]"""
M3_TESTS = """import random as _r
_p = [1, 1, -1, 2, -1, -1, 3, -1, 4]
_n = numeric(_p, (2, 1), 10)
assert _n is not None, 'numeric returns nothing yet'
assert _p == [1, 1, -1, 2, -1, -1, 3, -1, 4], 'work on a copy: p must stay the same'
_r.seed(1)
for _ in range(20):
    _q, _x, _t = [_r.uniform(-2, 2) for _ in range(9)], (_r.uniform(-2, 2), _r.uniform(-2, 2)), _r.uniform(-3, 3)
    assert all(abs(a - b) < 1e-5 for a, b in zip(numeric(_q, _x, _t), backward(_q, _x, _t))), 'felt and calculated slopes differ'
_one = train(_p, [((2, 1), 10)], 0.01, 1)
assert _one is not None, 'train returns nothing yet'
assert [round(v, 6) for v in _one] == [1.12, 1.06, -0.94, 1.96, -1.02, -1.02, 3.04, -0.96, 4.02], 'downhill: minus rate times slope'
assert _p == [1, 1, -1, 2, -1, -1, 3, -1, 4], 'do not change the old list'
_two = train(_p, [((2, 1), 10), ((0, 2), 5)], 0.1, 1)
assert [round(v, 6) for v in _two] == [1.6, 0.7, -1, 1.8, -1.1, -1.1, 3.1, -0.8, 4], 'the MEAN of the slopes of all the examples, and only then one step'
_e = [((a, b), 5 + 4 * max(0, a - 1) + 6 * max(0, b - a)) for a in range(3) for b in range(3)]
_end = train([-1, 1, 0, 1, 0, 0, 1, 1, 3], _e, 0.02, 1000)
assert sum(loss(_end, x, t) for x, t in _e) / 9 < 0.01"""
_sol = open(os.path.join(HERE, "solutions", "06-backpropagation-by-hand.apply.py"), encoding="utf-8").read()
for _q in (M1_TESTS, M2_TESTS, M3_TESTS):
    run(_sol + "\n" + _q)
print(run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("p = [1, 1, -1"):]))

_node = lambda i, x, y, t, c: {"id": i, "x": x, "y": y, "label": t, "type": "circle", "size": 54 if len(t) > 3 else 40, "color": c}
_edge = lambda a, b, w: {"from": a, "to": b, "label": w, "color": PURPLE if not w.startswith("-") else ORANGE, "width": 1 + 0.25 * min(4, abs(float(w))), "opacity": 0.75}

_net = lambda vals: {"layout": "manual", "viewBox": {"x": 0, "y": 0, "width": 460, "height": 270},
                     "nodes": [_node("x1", 50, 65, vals[0], BLUE), _node("x2", 50, 205, vals[1], BLUE), _node("h1", 230, 65, vals[2], PURPLE), _node("h2", 230, 205, vals[3], PURPLE), _node("y", 400, 135, vals[4], "#330C2F")],
                     "edges": []}
FORWARD = _net(["2", "1", "2", "2", "8"])
FORWARD["edges"] = [_edge("x1", "h1", "1"), {**_edge("x2", "h1", "1"), "label": ""}, {**_edge("x1", "h2", "2"), "label": ""}, _edge("x2", "h2", "-1"), _edge("h1", "y", "3"), _edge("h2", "y", "-1")]
BACKWARD = _net(["2", "1", "-6", "2", "-2"])
BACKWARD["edges"] = [{**_edge("y", "h1", "1"), "label": "times 3", "color": ORANGE}, {**_edge("y", "h2", "1"), "label": "times -1", "color": ORANGE}, {**_edge("h1", "x1", "1"), "label": "-12", "color": ORANGE}, {**_edge("h2", "x2", "1"), "label": "2", "color": ORANGE}, {**_edge("h1", "x2", "1"), "label": "", "color": ORANGE}, {**_edge("h2", "x1", "1"), "label": "", "color": ORANGE}]
chapter = {
    "id": "nn-backprop",
    "slug": "06-backpropagation-by-hand",
    "title": "Backpropagation by Hand",
    "glossary": [
        {"term": "backpropagation", "definition": "Calculating all the slopes of a network in one go, from the loss back to the first layer, with the chain rule."},
        {"term": "blame", "definition": "Our word for the slope of the loss with respect to a neuron's score. In books, it's often called delta or the error of the neuron."},
        {"term": "forward pass", "definition": "Calculating the prediction, from the input to the output. All the values on the way are kept."},
        {"term": "backward pass", "definition": "Going back from the loss to the input, and calculating the blame of every neuron."},
        {"term": "gate", "definition": "What ReLU does to the blame: it lets it through unchanged if the neuron was active, and stops it otherwise."},
        {"term": "gradient checking", "definition": "Comparing the calculated slopes with slopes that were felt with tiny steps."},
    ],
    "stages": {
        "understand": {"blocks": [
            {"id": "u-story", "type": "story", "title": "Who Said Ten Cups?",
             "content": "In the evening, Meena counts: eight cups were prepared, and ten were needed. Two too few! Two customers have left without chai.\n\nShe doesn't shout. She walks back, step by step.\n\n\"I made eight,\" she says, \"because I listened to two reports. The first helper said *busy*, and I always take his word times three. The second one said *quiet*, and I subtract that.\"\n\nShe goes to the first helper. \"If you had said just a little more, I would have made three times as much more. So you're the most important one today: *next time, a little more!*\"\n\nTo the second one, she says: \"You talked me down. *Next time, a little less.*\"\n\nThen each helper looks at his own notes. The first one had two reasons for his report: the cold and the market. The cold was strong that day, so he corrects how much he listens to the cold. The market was weaker, so he corrects it only half as much.\n\nAfter five minutes, everybody knows what to change, and by how much. Nobody had to try anything out. Meena only had to walk *once* through the stall, from the back to the front.\n\nThis walk is called **backpropagation**. It's the most important algorithm in deep learning, and today you'll do it yourself, with a pencil."},
            {"id": "u-map", "type": "callout", "data": {"variant": "key-idea", "label": "The last missing piece",
             "body": "You can calculate a prediction (C1.2), and you know how to measure a mistake (C1.5). What's missing is this: *in which direction does each single weight have to move?* Five parts:\n\n1. **One neuron:** the mistake travels back through three stations.\n2. **A chain of two:** why you go backwards, and what you save by it.\n3. **A real network:** nine numbers, nine slopes, everything by hand.\n4. **One step:** does it really get better? And several examples at once.\n5. **Trust, but check:** mistakes that nobody notices.\n\nYou need the chain rule (A4.2). If you know the computation graphs from A4.7: this is the same thing, now with neurons. A good place for a break is after part 3. Take paper and a pencil. Really!"}},
            {"id": "u-idea", "type": "callout", "data": {"variant": "definition", "label": "Part 1: What do we want to know?",
             "body": "For every weight, there's one question: *if I turn it up a tiny bit, how does the loss change?* The answer is a number, the **slope**.\n\n- Slope $4$: the loss rises, four times as fast as the weight. So turn the weight *down*.\n- Slope $-12$: the loss falls quickly. Turn it *up*, this one is important.\n- Slope $0$: this weight doesn't matter at the moment.\n\nYou could try it out for each weight. But a network has thousands or billions of them. **[[backpropagation]]** gives you *all* the slopes in a single walk.\n\nThe trick: a weight never touches the loss directly. It changes a score, the score changes an output, and so on. The mistake travels back along the same path."}},
            {"id": "u-we-neuron", "type": "worked-example", "title": "One neuron: first forwards",
             "data": [
                 {"label": "The neuron", "content": "Input $x = 2$, weight $w = 3$, bias $b = -1$. With ReLU. It should say $3$."},
                 {"label": "The score", "content": "$z = 3 \\cdot 2 - 1 = 5$."},
                 {"label": "The bend", "content": "$h = \\max(0, 5) = 5$."},
                 {"label": "The loss", "content": "Half the squared error: $L = \\frac12(5 - 3)^2 = 2$. (The half is only there so that the slope looks nicer: it's then simply $h - \\text{truth}$.)"},
                 {"label": "Keep everything", "content": "Write down $x = 2$, $z = 5$ and $h = 5$. We'll need them in a moment."}],
             "meta": {"insight": "The forward pass isn't only there for the prediction. It also leaves the notes that the way back depends on. That's why training needs much more memory than predicting."}},
            {"id": "u-we-back", "type": "worked-example", "title": "And now backwards, station by station",
             "data": [
                 {"label": "Station 1: the output", "content": "How does the loss react to $h$? $h - \\text{truth} = 5 - 3 = 2$. \"You're 2 too high.\""},
                 {"label": "Station 2: the bend", "content": "How does $h$ react to $z$? The slope of ReLU at $5$ is $1$. So the message passes unchanged: $2 \\cdot 1 = 2$. This is the **[[blame]]** of the neuron."},
                 {"label": "Station 3: the weight", "content": "How does $z = wx + b$ react to $w$? By $x = 2$. So the slope for the weight is $2 \\cdot 2 = 4$."},
                 {"label": "And the bias", "content": "$z$ reacts to $b$ one to one. Its slope is the blame itself: $2$."},
                 {"label": "In one line", "content": "$\\frac{\\partial L}{\\partial w} = \\underbrace{(h - \\text{truth})}_{2} \\cdot \\underbrace{1}_{\\text{bend}} \\cdot \\underbrace{x}_{2} = 4$. That's the chain rule."}],
             "meta": {"insight": "Remember this sentence, it holds for every weight in every network: **slope of a weight = blame of the neuron × what came in through this weight.**"}},
            {"id": "u-we-nudge", "type": "worked-example", "title": "Is it true? Let's try it out",
             "data": [
                 {"label": "Turn the weight a little", "content": "$w = 3.01$ instead of $3$."},
                 {"label": "Everything again", "content": "$z = 3.01 \\cdot 2 - 1 = 5.02$, so $L = \\frac12 \\cdot 2.02^2 = 2.0402$."},
                 {"label": "The change", "content": "The loss rose by $0.0402$, while the weight rose by $0.01$. The ratio: $4.02$."},
                 {"label": "Compare", "content": "We calculated $4$. The small rest comes from the fact that $0.01$ isn't infinitely small."}],
             "meta": {"insight": "You can check *every* slope in this way, without understanding anything about it. In part 5, this becomes the best safety net you'll ever have."}},
            {"id": "u-viz-neuron", "type": "visualizer", "title": "The way there and the way back", "data": {"lens": "computation-graph", "visualizerData": {
                "nodes": [{"id": "w", "op": "input", "value": 3}, {"id": "x", "op": "input", "value": 2}, {"id": "b", "op": "input", "value": -1}, {"id": "truth", "op": "input", "value": 3}, {"id": "half", "op": "input", "value": 0.5}, {"id": "wx", "op": "mul", "inputs": ["w", "x"]}, {"id": "z", "op": "add", "inputs": ["wx", "b"]}, {"id": "h", "op": "relu", "inputs": ["z"]}, {"id": "error", "op": "sub", "inputs": ["h", "truth"]}, {"id": "sq", "op": "square", "inputs": ["error"]}, {"id": "loss", "op": "mul", "inputs": ["half", "sq"]}],
                "mode": "forward-then-backward"}}},
            {"id": "u-gate", "type": "callout", "data": {"variant": "key-idea", "label": "ReLU on the way back: a gate",
             "body": "On the way there, ReLU cuts off the negative scores. And on the way back? Its slope is 1 or 0, so it's a **[[gate]]**:\n\n- **The neuron was active** ($z > 0$): the gate is open. The blame passes unchanged.\n- **The neuron was silent** ($z < 0$): the gate is shut. No blame, and so all its weights have the slope 0.\n\nThat makes sense! Whoever said nothing had no influence on the result. A tiny change of his weights wouldn't have changed anything: he would still have said nothing.\n\nWith the sigmoid or tanh, it isn't a gate but a *damper*: the blame is multiplied by $h(1 - h)$ or $1 - h^2$ (C1.3)."}},
            {"id": "u-qc-gate", "type": "quick-check", "data": {"question": "A neuron with ReLU has the score $z = -1$. The message that arrives at its output is $-12$. What's the blame of this neuron (behind the gate)?", "format": "numeric", "answer": "0", "tolerance": 0.001,
             "explanation": "The gate is shut, because the score is negative. However loud the message is, nothing gets through."}},
            {"id": "u-chain", "type": "callout", "data": {"variant": "definition", "label": "Part 2: Two neurons, one after the other",
             "body": "Now a second neuron stands behind the first one:\n\n$$x \\;\\to\\; h_1 = \\max(0, w_1 x) \\;\\to\\; h_2 = \\max(0, w_2 h_1) \\;\\to\\; L$$\n\nThe last neuron can be treated as before. But who tells the *first* one what it did wrong? Nobody knows the \"right\" value for $h_1$. It's a hidden neuron!\n\nThe answer: the neuron *after* it tells it. That one knows its own blame, and it knows how strongly it listened to $h_1$: with the weight $w_2$. So it passes back\n\n$$\\text{message for } h_1 = \\text{blame of neuron 2} \\cdot w_2.$$\n\nThe same weight that carried the value forwards carries the blame backwards."}},
            {"id": "u-we-chain", "type": "worked-example", "title": "The chain, with numbers",
             "data": [
                 {"label": "Forwards", "content": "$x = 1$, $w_1 = 2$, $w_2 = 3$, and the truth is $5$. So $h_1 = 2$ and $h_2 = 6$. The error is $1$, and $L = 0.5$."},
                 {"label": "Blame of neuron 2", "content": "$6 - 5 = 1$, and the gate is open: $1$."},
                 {"label": "Slope of w2", "content": "Blame times what came in: $1 \\cdot h_1 = 1 \\cdot 2 = 2$."},
                 {"label": "Blame of neuron 1", "content": "The message: $1 \\cdot w_2 = 3$. The gate is open: $3$."},
                 {"label": "Slope of w1", "content": "Blame times what came in: $3 \\cdot x = 3 \\cdot 1 = 3$."}],
             "meta": {"insight": "Look at the two slopes: both contain the blame of neuron 2. We calculated it *once* and used it twice."}},
            {"id": "u-why-back", "type": "callout", "data": {"variant": "note", "label": "Why backwards, and not forwards?",
             "body": "The chain rule doesn't care about the order. $2 \\cdot 3 \\cdot 4$ is always 24. But the *effort* does.\n\nTake a chain of 10 neurons. For the slope of the first weight, you have to multiply 10 factors, for the second one 9, and so on: $10 + 9 + \\dots + 1 = 55$ factors in all, if you start from scratch each time.\n\nIf you start at the *end*, the product for each neuron is simply the previous one times one more factor. Each neuron only has to do one little step.\n\nThe reason behind it: there are many weights, but only *one* loss. All the paths come together there, so it's worth starting from there. It's like a river: from the mouth, you find all the springs. If you start at the springs, you walk down the same last kilometres again and again."}},
            {"id": "u-net-callout", "type": "callout", "data": {"variant": "key-idea", "label": "Part 3: A real network, with all its nine numbers",
             "body": "Two inputs (cold and market), two hidden helpers with ReLU, one output (cups):\n\n$$\\begin{aligned} z_1 &= 1 \\cdot x_1 + 1 \\cdot x_2 - 1 \\\\ z_2 &= 2 \\cdot x_1 - 1 \\cdot x_2 - 1 \\\\ y &= 3 h_1 - 1 h_2 + 4 \\end{aligned}$$\n\nThat makes nine numbers: four weights and two biases in the first layer, and two weights and a bias in the second one.\n\nThe evening: rather cold (2), with a small market (1). In the end, **10** cups were needed. Cover the next box, and calculate the prediction yourself first!"}},
            {"id": "u-viz-forward", "type": "visualizer", "title": "Forwards: every circle shows its value", "data": {"lens": "graph", "visualizerData": FORWARD}},
            {"id": "u-we-forward", "type": "worked-example", "title": "Step 1: forwards",
             "data": [
                 {"label": "Scores", "content": "$z_1 = 2 + 1 - 1 = 2$, and $z_2 = 4 - 1 - 1 = 2$."},
                 {"label": "Behind the bend", "content": "$h_1 = 2$ and $h_2 = 2$. Both gates are open. Note it down!"},
                 {"label": "Prediction", "content": "$y = 3 \\cdot 2 - 1 \\cdot 2 + 4 = 8$."},
                 {"label": "Loss", "content": "$L = \\frac12(8 - 10)^2 = 2$."}]},
            {"id": "u-we-output", "type": "worked-example", "title": "Step 2: the output layer",
             "data": [
                 {"label": "Blame of the output", "content": "$\\delta = y - \\text{truth} = 8 - 10 = -2$. Negative means: it should have been *more*. (There's no bend after the output, so no gate.)"},
                 {"label": "Slope of v1", "content": "Blame times what came in: $-2 \\cdot h_1 = -2 \\cdot 2 = -4$."},
                 {"label": "Slope of v2", "content": "$-2 \\cdot h_2 = -2 \\cdot 2 = -4$."},
                 {"label": "Slope of the bias c", "content": "The blame itself: $-2$."}],
             "meta": {"insight": "Three of nine are done. The letter $\\delta$ (delta) is the usual name for the blame. You'll find it in every book."}},
            {"id": "u-we-hidden", "type": "worked-example", "title": "Step 3: whose fault was it?",
             "data": [
                 {"label": "First helper", "content": "Meena listened to him with the weight $3$. So: $\\delta_1 = -2 \\cdot 3 \\cdot 1 = -6$. (The last 1 is the open gate.)"},
                 {"label": "Second helper", "content": "She listened to him with the weight $-1$. So: $\\delta_2 = -2 \\cdot (-1) \\cdot 1 = 2$."},
                 {"label": "Read it", "content": "$-6$: \"You should have said more, and it's urgent.\" $+2$: \"You should have said *less*, because you talked me down.\""},
                 {"label": "Where does the sign come from?", "content": "Both of them are responsible for the same mistake (too few cups). But they pull in opposite directions, so they get opposite messages."}],
             "meta": {"insight": "Blame isn't a punishment and isn't divided up like a cake: $-6$ and $2$ don't add up to $-2$. Each number answers its own question: \"What if *this* helper alone had said a little more?\""}},
            {"id": "u-we-weights", "type": "worked-example", "title": "Step 4: the six numbers of the first layer",
             "data": [
                 {"label": "Always the same rule", "content": "Slope = blame of the neuron × what came in."},
                 {"label": "First helper", "content": "Cold: $-6 \\cdot 2 = -12$. Market: $-6 \\cdot 1 = -6$. Bias: $-6$."},
                 {"label": "Second helper", "content": "Cold: $2 \\cdot 2 = 4$. Market: $2 \\cdot 1 = 2$. Bias: $2$."},
                 {"label": "Finished!", "content": "All nine slopes: $(-12, -6, -6)$, $(4, 2, 2)$, and $(-4, -4, -2)$."},
                 {"label": "Which number matters most?", "content": "The weight from the cold to the first helper, with $-12$: a strong input, and a helper to whom Meena listens a lot."}],
             "meta": {"insight": "Count the multiplications: only eight, for nine slopes. And this rule doesn't change when the network has a billion weights."}},
            {"id": "u-viz-backward", "type": "visualizer", "title": "Backwards: every circle on the right shows its blame", "data": {"lens": "graph", "visualizerData": BACKWARD}},
            {"id": "u-recipe", "type": "callout", "data": {"variant": "theorem", "label": "The whole recipe in four lines",
             "body": "1. **Forwards:** calculate all the values, and keep them.\n2. **Blame of the output:** prediction minus truth. (This holds for the half squared error, and also for sigmoid or softmax with cross-entropy, C1.5!)\n3. **Blame of a hidden neuron:** collect the blame of all the neurons after it, each one times the weight that connects them. Add it up. Then multiply by the slope of its own bend.\n4. **Slope of a weight:** blame of the neuron it leads to, times the value it comes from. For a bias: only the blame.\n\nThat's all. The rest is bookkeeping.",
             "proof": "Call $\\delta_j = \\frac{\\partial L}{\\partial z_j}$ the blame of neuron $j$. A hidden neuron $j$ influences the loss only through the scores $z_k = \\sum_j w_{kj} h_j + b_k$ of the next layer. The chain rule for several paths adds them up: $\\frac{\\partial L}{\\partial h_j} = \\sum_k \\delta_k w_{kj}$. With $h_j = f(z_j)$: $\\;\\delta_j = f'(z_j)\\sum_k \\delta_k w_{kj}$. And because $z_j = \\sum_i w_{ji} x_i + b_j$, we get $\\frac{\\partial L}{\\partial w_{ji}} = \\delta_j x_i$ and $\\frac{\\partial L}{\\partial b_j} = \\delta_j$."}},
            {"id": "u-we-silent", "type": "worked-example", "title": "Another evening: the second helper says nothing",
             "data": [
                 {"label": "Forwards", "content": "A mild evening with a big market: $(0, 2)$. $z_1 = 0 + 2 - 1 = 1$, and $z_2 = 0 - 2 - 1 = -3$. So $h = (1, 0)$, and $y = 3 + 0 + 4 = 7$. The truth is $5$."},
                 {"label": "Blame of the output", "content": "$7 - 5 = 2$: too many this time."},
                 {"label": "Output layer", "content": "$v_1$: $2 \\cdot 1 = 2$. $v_2$: $2 \\cdot 0 = 0$. $c$: $2$."},
                 {"label": "Hidden blame", "content": "$\\delta_1 = 2 \\cdot 3 \\cdot 1 = 6$. $\\delta_2 = 2 \\cdot (-1) \\cdot 0 = 0$: the gate is shut."},
                 {"label": "First layer", "content": "First helper: cold $6 \\cdot 0 = 0$, market $6 \\cdot 2 = 12$, bias $6$. Second helper: $0$, $0$, $0$."}],
             "meta": {"insight": "There are two different reasons for a zero. The *cold* weight of the first helper gets 0 because there was no cold that day. The second helper gets nothing because he was silent. Both make sense: they had nothing to do with today's mistake."}},
            {"id": "u-prediction-double", "type": "prediction-prompt", "content": "On the first evening, suppose Meena had listened to the first helper with the weight 6 instead of 3, and still been 2 cups too low. What would his blame be?",
             "data": {"options": ["Still −6, because the mistake is the same", "−12, twice as much", "−3, half as much", "0"], "answer": "−12, twice as much.", "explanation": "$-2 \\cdot 6 = -12$. The more somebody is listened to, the more responsibility he has. (That's also why large weights make the messages explode in deep networks, C1.3.)"}},
            {"id": "u-step", "type": "callout", "data": {"variant": "definition", "label": "Part 4: Now take a step",
             "body": "The slopes point uphill, so we go the other way (B2.1):\n\n$$\\text{new weight} = \\text{old weight} - \\text{rate} \\cdot \\text{slope}.$$\n\n**All nine at the same time!** First calculate all the slopes with the *old* numbers, and only then change anything.\n\nWhy is this important? The blame of the hidden neurons contains the output weights $v_1$ and $v_2$. If you change them first and then calculate the hidden blame with the new values, you mix two different networks. It's a popular mistake, and it's hard to find, because the result is only *slightly* wrong."}},
            {"id": "u-we-step", "type": "worked-example", "title": "One step with the rate 0.01",
             "data": [
                 {"label": "First helper", "content": "$1 + 0.12 = 1.12$, $\\;1 + 0.06 = 1.06$, $\\;-1 + 0.06 = -0.94$."},
                 {"label": "Second helper", "content": "$2 - 0.04 = 1.96$, $\\;-1 - 0.02 = -1.02$, $\\;-1 - 0.02 = -1.02$."},
                 {"label": "Output", "content": "$3 + 0.04 = 3.04$, $\\;-1 + 0.04 = -0.96$, $\\;4 + 0.02 = 4.02$."},
                 {"label": "The same evening again", "content": "$z_1 = 2.24 + 1.06 - 0.94 = 2.36$, and $z_2 = 3.92 - 1.02 - 1.02 = 1.88$."},
                 {"label": "New prediction", "content": "$3.04 \\cdot 2.36 - 0.96 \\cdot 1.88 + 4.02 \\approx 9.39$. It was 8, and 10 is right."},
                 {"label": "The loss", "content": "From $2$ to $0.19$. With a single step!"}],
             "meta": {"insight": "No number changed by more than $0.12$, but together, they moved the prediction by $1.39$. Many small corrections in the right direction: that's how networks learn."}},
            {"id": "u-table-rates", "type": "comparison", "title": "The same step with different learning rates (the truth is 10, the loss was 2)", "data": {"headers": ["Rate", "New prediction", "New loss"], "items": RATES}},
            {"id": "u-viz-rate", "type": "visualizer", "title": "How far should we go?", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": 0, "max": 0.035, "label": "learning rate"}, "y": {"min": 0, "max": 5, "label": "loss after ONE step"},
                "params": [{"name": "r", "min": 0, "max": 0.035, "step": 0.001, "value": 0.01, "label": "your rate"}],
                "functions": [{"expr": "((3 + 4*x)*(2 + 36*x) + (4*x - 1)*(2 - 12*x) + 2*x - 6)^2/2", "label": "loss after the step", "color": PURPLE}, {"expr": "2 - 276*x", "label": "what the slopes promise", "color": GREY, "dashed": True}],
                "points": [{"x": "r", "y": "((3 + 4*r)*(2 + 36*r) + (4*r - 1)*(2 - 12*r) + 2*r - 6)^2/2", "label": "you", "color": ORANGE}],
                "instructions": "The slopes are only right for the place where you stand. For tiny steps, the purple curve follows the dashed line. After that, it bends away. The best rate for this one step is about $0.014$. From about $0.029$ on, the loss is *worse* than before the step, although all nine slopes were perfectly right!"}}},
            {"id": "u-we-two", "type": "worked-example", "title": "Two evenings at once",
             "data": [
                 {"label": "The rule", "content": "The loss of several examples is the mean of the single losses. So the slope is the mean of the single slopes, too."},
                 {"label": "First helper", "content": "Cold: $\\frac{-12 + 0}{2} = -6$. Market: $\\frac{-6 + 12}{2} = 3$. Bias: $\\frac{-6 + 6}{2} = 0$."},
                 {"label": "Second helper", "content": "$\\frac{4 + 0}{2} = 2$, $\\frac{2 + 0}{2} = 1$, $\\frac{2 + 0}{2} = 1$."},
                 {"label": "Output", "content": "$\\frac{-4 + 2}{2} = -1$, $\\frac{-4 + 0}{2} = -2$, $\\frac{-2 + 2}{2} = 0$."},
                 {"label": "What happened to the biases?", "content": "One evening says \"more in general!\", the other one says \"less in general!\". They cancel out. What's left is the useful part: listen more to the cold, and less to the market."}],
             "meta": {"insight": "A single example often shouts something one-sided. Several together say what they have in common. That's why you train with groups of examples (*batches*)."}},
            {"id": "u-we-twice", "type": "worked-example", "title": "What if somebody is heard by two people?",
             "data": [
                 {"label": "The situation", "content": "A hidden neuron with $h = 2$ feeds *two* neurons in the next layer, with the weights $3$ and $-2$. Their blames are $2$ and $-2$."},
                 {"label": "The first path", "content": "$2 \\cdot 3 = 6$."},
                 {"label": "The second path", "content": "$-2 \\cdot (-2) = 4$."},
                 {"label": "Together", "content": "$6 + 4 = 10$. The messages of all the paths are **added**."},
                 {"label": "Why add?", "content": "If $h$ rises a little, *both* neurons notice it. The effect on the loss is the sum of the two effects."}],
             "meta": {"insight": "On the way there, a value is *copied* to everybody who needs it. On the way back, the messages are *added*. Forgetting one of the paths is another classic mistake."}},
            {"id": "u-viz-twice", "type": "visualizer", "title": "Two paths from h to the result (3h + h²)", "data": {"lens": "computation-graph", "visualizerData": {
                "nodes": [{"id": "h", "op": "input", "value": 2}, {"id": "three", "op": "input", "value": 3}, {"id": "left", "op": "mul", "inputs": ["h", "three"]}, {"id": "right", "op": "square", "inputs": ["h"]}, {"id": "out", "op": "add", "inputs": ["left", "right"]}],
                "mode": "forward-then-backward"}}},
            {"id": "u-table-patterns", "type": "comparison", "title": "How each building block treats the message", "data": {"headers": ["Forwards", "Backwards", "Picture"], "items": [
                ["add two values", "both get the full message", "a distributor"], ["multiply two values", "each one gets the message times the OTHER value", "an exchange"], ["ReLU", "passes it on, or stops it", "a gate"], ["sigmoid, tanh", "makes it weaker", "a damper"], ["copy a value to several places", "adds the messages up", "a collecting point"], ["take the maximum", "only the winner gets it", "a switch"]]}},
            {"id": "u-cost", "type": "callout", "data": {"variant": "key-idea", "label": "Part 5: Why not simply try everything out?",
             "body": "You could feel every slope: turn one weight, calculate the whole network again, compare. For nine weights with one step up and one step down each, that's 18 forward passes. Fine.\n\n- A small network for handwritten digits ($64 \\to 32 \\to 10$) has 2,410 numbers: **4,820** forward passes, for *one* training step.\n- With a million weights: two million passes. If one takes a millisecond, one single step takes more than *half an hour*.\n\nBackpropagation needs one way there and one way back. Together, that costs about as much as two or three forward passes, *no matter how many weights there are*.\n\nWithout this algorithm, there would be no image recognition, no translation, and no language models. It isn't a clever detail. It's what makes the whole thing possible."}},
            {"id": "u-check", "type": "callout", "data": {"variant": "warning", "label": "So trying it out is useless? No, it's your safety net!",
             "body": "**[[gradient checking]]** uses the slow way to test the fast one:\n\n1. Take a *small* network and one or two examples.\n2. Calculate all the slopes with backpropagation.\n3. Feel each one: loss with $w + 0.00001$, minus loss with $w - 0.00001$, divided by $0.00002$.\n4. Compare. They should agree to at least four or five digits.\n\nDo this once after writing the code, and then switch it off again.\n\nWatch out near a corner of ReLU: if a score is almost exactly 0, then one step lies on the left of the corner and the other one on the right. In that case, the felt slope is a mixture, and a difference doesn't mean a mistake. Take different numbers."}},
            {"id": "u-table-bugs", "type": "comparison", "title": "Three versions of the backward pass: mean loss over nine evenings", "data": {"headers": ["", "at the start", "after 100 steps", "1,000 steps", "3,000 steps"], "items": BUGS}},
            {"id": "u-we-bugs", "type": "worked-example", "title": "The scary thing about this table",
             "data": [
                 {"label": "Everything right", "content": "The loss falls to 0. The network has found the rule."},
                 {"label": "The gate forgotten", "content": "Silent neurons get blame, too. The loss falls from $15.72$ to about $2$. That looks like learning! But then it stops, and it even rises again."},
                 {"label": "The output weight forgotten", "content": "Here, the hidden neurons get the raw blame of the output, without $v$. It's plainly wrong, and it *still* gets to 0, only more slowly."},
                 {"label": "What's the consequence?", "content": "A falling loss does *not* prove that your backward pass is right. There's no error message. You'd only wonder why your network is a bit worse than others."},
                 {"label": "What helps?", "content": "The check. For the first weight, it feels $-1.917$. The right version says $-1.917$, the second one $-4.750$, and the third one $-1.278$. Caught!"}],
             "meta": {"insight": "Networks are forgiving: they learn as long as the direction is *roughly* right. That's wonderful in everyday life, and terrible when you're looking for mistakes."}},
            {"id": "u-counter", "type": "counterexample", "title": "Does the blame show the culprit?",
             "meta": {"misconception": "The neuron with the largest blame is the one that has made the mistake, and it should be corrected or removed.",
                      "correction": "The blame isn't a verdict. It only says how the loss would react if this neuron said a little more. On our first evening, the first helper had −6, and he had done nothing wrong: he had reported exactly what he saw. He's simply the one with the longest lever. And a neuron with the blame 0 isn't necessarily good. Maybe it was just silent. So read the blame as a request for next time, and not as a judgement about yesterday."}},
            {"id": "u-fill", "type": "fill-step", "title": "Your turn: a complete way back", "data": {"steps": [
                {"content": "The same network: $z_1 = x_1 + x_2 - 1$, $z_2 = 2x_1 - x_2 - 1$, $y = 3h_1 - h_2 + 4$. The evening is $(1, 1)$, and the truth is $5$."},
                {"blank": True, "prompt": "The scores are $z_1 = 1$ and $z_2 = \\;?$", "format": "numeric", "answer": "0"},
                {"content": "We treat a score of 0 as silent."},
                {"blank": True, "prompt": "The prediction is $y = \\;?$", "format": "numeric", "answer": "7"},
                {"blank": True, "prompt": "The blame of the output is $\\;?$", "format": "numeric", "answer": "2"},
                {"blank": True, "prompt": "The blame of the first hidden neuron is $\\;?$", "format": "numeric", "answer": "6"},
                {"blank": True, "prompt": "The slope of its weight for the market ($x_2 = 1$) is $\\;?$", "format": "numeric", "answer": "6"}], "explanation": "$z_2 = 2 - 1 - 1 = 0$, so $h = (1, 0)$, and $y = 3 + 4 = 7$. The blame is $7 - 5 = 2$, then $2 \\cdot 3 = 6$, and then $6 \\cdot 1 = 6$."}},
            {"id": "u-viz-weight", "type": "visualizer", "title": "One weight and its valley", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": -0.5, "max": 2.5, "label": "weight from the cold to the first helper"}, "y": {"min": -2, "max": 34, "label": "loss on the first evening"},
                "params": [{"name": "w", "min": -0.5, "max": 2.5, "step": 0.05, "value": 1, "label": "the weight"}],
                "functions": [{"expr": "(3*(2*x + abs(2*x))/2 - 8)^2/2", "label": "loss", "color": PURPLE}, {"expr": "(3*(2*w + abs(2*w))/2 - 8)^2/2 + (3*(2*w + abs(2*w))/2 - 8)*3*(w + abs(w))/abs(w + 0.0000001)*(x - w)", "label": "slope at this place", "color": ORANGE, "dashed": True}],
                "points": [{"x": "w", "y": "(3*(2*w + abs(2*w))/2 - 8)^2/2", "label": "you", "color": ORANGE}],
                "instructions": "All the other eight numbers stay as they are. At $w = 1$, the orange line falls with the slope $-12$: exactly what we calculated. Go to the bottom of the valley (about $1.33$): the slope is 0. Now go below 0: the curve is completely flat, because the helper is silent there. If a weight is stuck in this plain, no slope shows it the way out."}}},
            {"id": "u-table", "type": "comparison", "title": "Everything at a glance: the first evening", "data": {"headers": ["", "Value (forwards)", "Blame (backwards)", "Slopes of its weights"], "items": [
                ["Output", "8", "8 − 10 = −2", "−4, −4, bias −2"], ["First helper", "2", "−2 · 3 = −6", "−12, −6, bias −6"], ["Second helper", "2", "−2 · (−1) = 2", "4, 2, bias 2"]]}},
            {"id": "u-pitfall-order", "type": "pitfall", "meta": {"misconception": "I can save a line of code by updating each layer as soon as I've calculated its slopes.",
                "correction": "Only if you've already calculated the blame for the layer before it! The hidden blame needs the *old* output weights. With our numbers and the rate 0.01, you'd get $-2 \\cdot 3.04 = -6.08$ instead of $-6$. That's a mistake of one percent, which nobody will ever notice, and with larger rates it grows. The clean way: calculate all the slopes, and then change all the weights."}},
            {"id": "u-pitfall-zero", "type": "pitfall", "meta": {"misconception": "I start with all the weights at 0. That's neutral and fair.",
                "correction": "Then nothing works. The blame travels back through the output weights, and if these are 0, every hidden neuron gets the blame 0. And even if you start all the weights with the same number, for example 1, both helpers calculate the same thing, get the same blame, and change in the same way. They stay twins for ever, and two neurons are worth only one. That's why networks start with small *random* numbers (C2.1)."}},
            {"id": "u-deeper", "type": "go-deeper", "title": "Two directions, and does the brain do this?",
             "content": "**Two directions.** You can also carry slopes *forwards*: \"If this weight rises, how does everything after it change?\" That's *forward mode*. For one input and many outputs, it's the better choice. A network has it the other way round: millions of weights and one loss. So one uses *reverse mode*, and backpropagation is its best-known example (A4.7). The price is the memory: you have to keep all the values from the way there.\n\n**Less memory.** You can throw away part of the values and calculate them again on the way back (*checkpointing*). With $L$ layers, it's enough to keep about $\\sqrt{L}$ of them, for roughly one additional forward pass. Large language models are often trained in this way.\n\n**Who invented it?** Seppo Linnainmaa described the general method in 1970, in his master's thesis. Paul Werbos suggested it for neural networks in the 1970s and 80s. It became famous in 1986 through a short article by David Rumelhart, Geoffrey Hinton and Ronald Williams, which showed that hidden neurons find useful features by themselves in this way.\n\n**Does the brain do that?** Probably not like this. The way back would need the same weights as the way there, and nerve cells pass signals on in one direction only. But remember the third row of the table: even with the *wrong* output weight, the network learned. In 2016, Lillicrap and others showed that networks can often learn even if the blame travels back through fixed *random* weights (*feedback alignment*). In the course of the training, the forward weights adapt to them. On large, difficult tasks, however, this works clearly worse than real backpropagation.\n\n**At the corner.** At exactly $z = 0$, ReLU has no slope. Libraries usually take 0. Mathematically, any number between 0 and 1 would be a *subgradient*. This hardly matters, but it explains small differences between two programs.",
             "data": {"level": "advanced"}},
            {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
             "content": "**Nobody writes it by hand any more.** In PyTorch, the whole chapter is one line: `loss.backward()`. The library notes every calculation on the way there, and then goes back automatically. So why did you learn it? Because of the moments when it *doesn't* work.\n\n**Reading symptoms.** All the slopes of a layer are 0? Then a gate is shut, or somebody has cut the path. They get smaller from layer to layer? The dampers (C1.3). They're enormous? Large weights that are multiplied. Whoever has done the walk on foot knows where to look.\n\n**What does the picture depend on?** If you follow the blame back to the *input*, you learn which pixels would change the decision the most. Such *heat maps* have shown, for example, that an image classifier recognised horses by the photographer's name in the corner of the picture.\n\n**Fooling networks.** If you change each pixel by a tiny amount in the direction of its slope, a panda can become a \"gibbon\" for the network, although nobody can see a difference. This is backpropagation as well, only with the picture instead of the weights.\n\n**The same idea elsewhere.** Weather services have used this method for decades: \"Which measurement of yesterday would I have to correct for today's forecast to be right?\" They call it the *adjoint method*."},
            {"id": "u-summary", "type": "summary", "data": {"points": [
                "Backpropagation answers for each weight: how does the loss change if I turn it up a little?", "First forwards, keeping all the values. Then backwards, from the loss to the input.", "Blame of the output: prediction minus truth.",
                "Blame of a hidden neuron: the blame of the neurons after it, times the connecting weights, added up, and times the slope of the bend.", "Slope of a weight: blame times what came in. For a bias: only the blame.", "First calculate all the slopes, and then change all the weights.",
                "A falling loss doesn't prove that the slopes are right. Check them with tiny steps."],
                "formulas": ["\\delta_{\\text{out}} = y - \\text{truth}", "\\delta_j = f'(z_j)\\sum_k \\delta_k w_{kj}", "\\frac{\\partial L}{\\partial w_{ji}} = \\delta_j \\, x_i", "\\frac{\\partial L}{\\partial b_j} = \\delta_j"]}},
        ]},
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "One neuron, there and back", "data": {"code": TRACE_CODE, "trace": TRACE, "predict": [{"atStep": 5, "variable": "blame_z", "answer": "2"}, {"atStep": 6, "variable": "slope_w", "answer": "4"}]}},
                {"id": "r-code-hand", "type": "runnable-code", "title": "Both evenings, with every number", "data": {"code": CODE_HAND, "editable": True, "packages": [], "expectedOutput": OUT_HAND}},
                {"id": "r-code-bugs", "type": "runnable-code", "title": "Two mistakes, and the check that catches them", "data": {"code": CODE_BUGS, "editable": True, "packages": [], "expectedOutput": OUT_BUGS}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw", "data": {"mode": "math", "lines": ["A hidden ReLU neuron has the score $z = 3$ and the output $h = 3$.", "The neuron after it has the blame $4$ and listens to it with the weight $-2$.", "So the blame of the hidden neuron is $4 \\cdot (-2) \\cdot 3 = -24$, because its output was 3.", "Its input was $x = 5$, so the slope of its weight is $-24 \\cdot 5 = -120$."],
                    "errorLine": 2, "explanation": "On the way back, the *slope* of the bend counts, and not its value. For ReLU, that's 1. So the blame is $-8$, and the slope of the weight is $-40$."}},
                {"id": "r-matching", "type": "matching", "title": "Match the question to the calculation", "data": {
                    "left": ["Blame of the output", "Slope of an output weight", "Message to a hidden neuron", "Blame of a hidden neuron", "Slope of a bias"],
                    "right": ["prediction − truth", "blame of the output × hidden value", "blame of the next neuron × connecting weight", "message × slope of its bend", "the blame of its neuron, nothing else"], "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]], "explanation": "Read from top to bottom, that's the whole way back."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall", "data": {"shuffle": True, "cards": [
                    {"front": "The slope of ANY weight is ...", "back": "... the blame of the neuron it leads to × the value it comes from."}, {"front": "What does ReLU do to the blame?", "back": "A gate: open (×1) if the neuron was active, shut (×0) otherwise."},
                    {"front": "A hidden neuron feeds three others. What do you do with the three messages?", "back": "Add them up."}, {"front": "Why do you go backwards?", "back": "There are many weights, but only one loss. So partial results can be reused."},
                    {"front": "What must be kept from the forward pass?", "back": "The inputs of every layer, and which gates were open."}, {"front": "How much does backpropagation cost?", "back": "About two or three forward passes in total, whatever the number of weights."},
                    {"front": "When do you change the weights?", "back": "Only after ALL the slopes have been calculated."}, {"front": "How do you check a backward pass?", "back": "With tiny steps up and down, on a small network."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back", "data": {"prompt": "In 3–5 sentences, explain with Meena's stall how a hidden neuron finds out what it should change, although nobody tells it the right value.", "minChars": 100,
                    "modelAnswer": "At the end, only one thing is known: two cups were missing. Meena passes this back to the helpers she listened to, multiplied by how much she had listened to each one. So a helper with the weight 3 gets three times the message, and a helper with a negative weight gets the opposite message. If a helper had said nothing, the message stops there. Then each helper multiplies his message by what he had seen himself, and that tells him how to change each of his own weights.",
                    "rubric": ["The mistake is only known at the output", "It's passed back through the same weights", "The gate of a silent neuron stops it", "The neuron's weights: blame times input"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator", "instruction": "Use the network from the lesson ($z_1 = x_1 + x_2 - 1$, $z_2 = 2x_1 - x_2 - 1$, $y = 3h_1 - h_2 + 4$) for the evening $(2, 0)$ with the truth $3$. Calculate all nine slopes.",
                 "solution": "**Forwards:** $z_1 = 2 + 0 - 1 = 1$, and $z_2 = 4 - 0 - 1 = 3$. So $h = (1, 3)$, and $y = 3 - 3 + 4 = 4$. $L = \\frac12 \\cdot 1^2 = 0.5$.\n\n**Output:** $\\delta = 4 - 3 = 1$. Slopes: $v_1$: $1 \\cdot 1 = 1$, $v_2$: $1 \\cdot 3 = 3$, $c$: $1$.\n\n**Hidden blame:** $\\delta_1 = 1 \\cdot 3 = 3$, and $\\delta_2 = 1 \\cdot (-1) = -1$. Both gates are open.\n\n**First layer:** first helper: $3 \\cdot 2 = 6$, $3 \\cdot 0 = 0$, bias $3$. Second helper: $-1 \\cdot 2 = -2$, $-1 \\cdot 0 = 0$, bias $-1$.\n\nBoth market weights get 0, because there was no market. You can't learn anything about the market on a day without one."},
                {"id": "r-p2", "iconName": "calculator", "instruction": "Now with other parts: one input $x = 2$, a hidden neuron with **tanh** ($w = 0.5$, no bias), and an output with the **sigmoid** ($v = 1$, no bias). The truth is 1, and the loss is the cross-entropy. Calculate both slopes. (Use $\\tanh(1) \\approx 0.762$ and $\\sigma(0.762) \\approx 0.682$.)",
                 "solution": "**Forwards:** $z = 0.5 \\cdot 2 = 1$, $h = \\tanh(1) \\approx 0.762$. The score of the output is $0.762$, and $p \\approx 0.682$. The loss is $-\\ln 0.682 \\approx 0.383$.\n\n**Blame of the output:** sigmoid with cross-entropy: $p - 1 = -0.318$. (No additional damper! It's already included, C1.5.)\n\n**Slope of v:** $-0.318 \\cdot 0.762 \\approx -0.242$.\n\n**Blame of the hidden neuron:** the message is $-0.318 \\cdot 1$. The damper of tanh: $1 - 0.762^2 \\approx 0.419$. Together: $\\approx -0.133$.\n\n**Slope of w:** $-0.133 \\cdot 2 \\approx -0.267$.\n\nBoth are negative, so both weights should rise. The structure is exactly the same as with ReLU. Only the factor for the bend is different."},
                {"id": "r-p3", "iconName": "help", "instruction": "Your friend's network learns, but only badly. He shows you his slopes for one example: the output layer matches the felt slopes perfectly. In the hidden layer, some neurons match, and for the others, the felt slope is 0, but his isn't. Where's the mistake? How would you explain it to him?",
                 "solution": "The output layer is right, so the forward pass, the loss, and the blame of the output are right, too. The mistake is on the way *into* the hidden layer.\n\nFor some hidden neurons, everything matches. So the output weights are used correctly. The others should have the slope 0. Which neurons have the slope 0 for a single example? The silent ones!\n\n**Diagnosis:** he has forgotten the gate. For active neurons, the factor is 1, so you don't notice it. For silent ones, it should be 0.\n\n**Explanation:** \"This neuron said nothing in this example. If you turn its weights a tiny bit, it still says nothing. So it can't have any slope.\"\n\n(One more possibility: he uses the gate, but checks it with a wrong value, for example with `z >= 0` after having overwritten `z` with `h`. Then `h = 0` counts as active!)"},
                {"id": "r-p4", "iconName": "calculator", "instruction": "Start our network with *equal* weights: all four weights of the first layer are 1, both hidden biases are 0, $v_1 = v_2 = 1$ and $c = 0$. The evening is $(2, 1)$, and the truth is $4$. Take one step with the rate $0.1$. What do you notice?",
                 "solution": "**Forwards:** $z_1 = z_2 = 3$, $h = (3, 3)$, $y = 6$.\n\n**Output:** $\\delta = 6 - 4 = 2$. Slopes of $v_1$ and $v_2$: $2 \\cdot 3 = 6$ each. $c$: $2$.\n\n**Hidden:** $\\delta_1 = \\delta_2 = 2 \\cdot 1 = 2$. Slopes: cold $4$, market $2$, bias $2$, for *both* neurons.\n\n**After the step:** both neurons have the weights $0.6$ and $0.8$ and the bias $-0.2$. $v_1 = v_2 = 0.4$, and $c = -0.2$.\n\nBoth helpers are still exactly the same! And this will never change, because twins get the same blame every time. The network has two hidden neurons, but it can only do what *one* can do. That's why you need random starting weights: they *break the symmetry*."},
            ],
        },
        "practice": {"tabs": {
            "math": {"questions": [
                {"id": "pm-1", "type": "math-numerical", "question": "A network says 12, and 9 would have been right. What's the blame of the output (half squared error, no bend)?", "answer": "3", "tolerance": 0.001, "hint": "Prediction minus truth."},
                {"id": "pm-2", "type": "math-numerical", "question": "A neuron has the blame $-3$. Through one of its weights came the value $4$. What's the slope of this weight?", "answer": "-12", "tolerance": 0.001, "hint": "Blame times what came in."},
                {"id": "pm-3", "type": "math-numerical", "question": "The output has the blame $5$ and listens to an active hidden ReLU neuron with the weight $-2$. What's the blame of the hidden neuron?", "answer": "-10", "tolerance": 0.001, "hint": r"Multiply the upstream blame by the connecting weight and the active ReLU local slope ($1$)."},
                {"id": "pm-4", "type": "math-numerical", "question": "The same, but the hidden neuron had the score $-0.5$. What's its blame now?", "answer": "0", "tolerance": 0.001, "hint": "Is the gate open?"},
                {"id": "pm-5", "type": "math-numerical", "question": "A hidden tanh neuron has the output $h = 0.5$. The message that arrives is $4$. What's its blame?", "answer": "3", "tolerance": 0.001, "hint": r"Multiply the incoming message by the tanh local derivative $(1 - h^2)$."},
                {"id": "pm-6", "type": "math-numerical", "question": "A hidden neuron feeds three neurons with the weights $1, 2, -1$. Their blames are $3, -1, 2$. What's the sum of the messages?", "answer": "-1", "tolerance": 0.001, "hint": r"When a neuron fans out to multiple downstream neurons, sum `weight × downstream_blame` across all branches."},
                {"id": "pm-7", "type": "math-numerical", "question": "A weight is $0.8$, its slope is $-5$, and the rate is $0.02$. What's the new weight?", "answer": "0.9", "tolerance": 0.0001, "hint": r"Apply one gradient-descent step: $w_{\text{new}} = w - \eta \cdot \text{slope}$."},
                {"id": "pm-8", "type": "math-numerical", "question": "The slopes of a weight for four examples are $6, -2, 0, 4$. What's the slope for the mean loss?", "answer": "2", "tolerance": 0.001, "hint": "The mean."},
                {"id": "pm-9", "type": "math-numerical", "question": "The loss is $0.5201$ for $w + 0.001$ and $0.5197$ for $w - 0.001$. What's the felt slope?", "answer": "0.2", "tolerance": 0.001, "hint": r"Use the centred finite difference: $\frac{L(w + h) - L(w - h)}{2h}$."},
            ]},
            "coding": {"questions": [
                {"id": "pc-1", "type": "code-completion", "instruction": "Write `one_neuron(x, w, b, truth)`: a single ReLU neuron with several inputs (`x` and `w` are lists) and half the squared error. Return the list of the slopes for all the weights, followed by the slope of the bias.",
                 "initialCode": "def one_neuron(x, w, b, truth):\n    # TODO\n    pass\n\nprint(one_neuron([2, 1], [3, 0], -1, 3))",
                 "solution": "def one_neuron(x, w, b, truth):\n    z = sum(q * r for q, r in zip(x, w)) + b\n    blame = z - truth if z > 0 else 0\n    return [blame * q for q in x] + [blame]\n\nprint(one_neuron([2, 1], [3, 0], -1, 3))", "expected": "[4, 2, 2]",
                 "tests": "assert one_neuron([2], [3], -1, 3) is not None, 'nothing is returned yet'\nassert one_neuron([2], [3], -1, 3) == [4, 2], 'the example from the lesson'\nassert one_neuron([2, 1], [3, 0], -1, 3) == [4, 2, 2]\nassert one_neuron([1, 1], [-2, 1], 0, 5) == [0, 0, 0], 'the neuron is silent, so the gate is shut'\nassert one_neuron([1, 2, 3], [1, 1, 1], 0, 8) == [-2, -4, -6, -2]", "hints": ["First forwards: the score. Then the blame: prediction minus truth, but only if the gate is open.", "Blame times input for each weight, and the blame itself for the bias."]},
                {"id": "pc-2", "type": "code-completion", "instruction": "Write `hidden_blame(z, next_blames, W)`: the blames of all the hidden ReLU neurons. `z` holds their scores, `next_blames` the blames of the next layer, and `W[k][j]` is the weight from hidden neuron `j` to the next neuron `k`.",
                 "initialCode": "def hidden_blame(z, next_blames, W):\n    # TODO\n    pass\n\nprint(hidden_blame([2, 2, -1], [2, -2], [[3, -1, 5], [-2, 0, 5]]))",
                 "solution": "def hidden_blame(z, next_blames, W):\n    return [sum(d * row[j] for d, row in zip(next_blames, W)) if z[j] > 0 else 0 for j in range(len(z))]\n\nprint(hidden_blame([2, 2, -1], [2, -2], [[3, -1, 5], [-2, 0, 5]]))", "expected": "[10, -2, 0]",
                 "tests": "assert hidden_blame([1], [1], [[1]]) is not None, 'nothing is returned yet'\nassert hidden_blame([2, 2], [-2], [[3, -1]]) == [-6, 2], 'the first evening from the lesson'\nassert hidden_blame([2, 2, -1], [2, -2], [[3, -1, 5], [-2, 0, 5]]) == [10, -2, 0], 'add the messages of all the paths, and shut the gate for a negative score'\nassert hidden_blame([1, 1], [1, 10], [[1, 2], [3, 4]]) == [31, 42]", "hints": ["For the hidden neuron `j`: go through all the neurons `k` of the next layer, and add up `next_blames[k] * W[k][j]`.", "It's a *column* of `W` that you need here, and no longer a row."]},
                {"id": "pc-3", "type": "code-completion", "instruction": "Write `suspicious(calculated, felt, limit)`: compare two lists of slopes, and return the positions where they don't match. Use the *relative* difference $\\frac{|a - b|}{\\max(|a|, |b|)}$, and treat it as 0 if both are 0.",
                 "initialCode": "def suspicious(calculated, felt, limit=0.0001):\n    # TODO\n    pass\n\nprint(suspicious([4.0, 0.0, 0.002, -6.0], [4.00001, 0.0, 0.004, 6.0]))",
                 "solution": "def suspicious(calculated, felt, limit=0.0001):\n    places = []\n    for i, (a, b) in enumerate(zip(calculated, felt)):\n        size = max(abs(a), abs(b))\n        if size > 0 and abs(a - b) / size > limit:\n            places.append(i)\n    return places\n\nprint(suspicious([4.0, 0.0, 0.002, -6.0], [4.00001, 0.0, 0.004, 6.0]))", "expected": "[2, 3]",
                 "tests": "assert suspicious([1.0], [2.0]) is not None, 'nothing is returned yet'\nassert suspicious([4.0, 0.0, 0.002, -6.0], [4.00001, 0.0, 0.004, 6.0]) == [2, 3], 'the difference 0.002 is tiny, but it is half of the slope'\nassert suspicious([1000.0], [1000.01]) == [], 'large slopes may differ more in absolute terms'\nassert suspicious([0.0, 1.0], [0.5, 1.0]) == [0]\nassert suspicious([1.0], [1.1], limit=0.2) == []", "hints": ["`enumerate(zip(calculated, felt))` gives you the position and both slopes.", "Be careful not to divide by 0."]},
            ]},
            "concept": {"questions": [
                {"id": "pcon-1", "question": "Why does backpropagation begin at the loss, and not at the input?", "options": ["Because the input isn't known", "Because otherwise the result would be wrong", "Because there are many weights but only one loss, so partial results can be reused", "Because the first layers are less important"], "correctAnswer": 2, "explanation": "The chain rule gives the same result in every order. But from the loss, each neuron only needs one more little step."},
                {"id": "pcon-2", "question": "A hidden ReLU neuron was silent for one example. What does this example teach its weights?", "options": ["Nothing: all their slopes are 0 for this example", "They get the full message of the output", "They all get smaller", "Only its bias changes"], "correctAnswer": 0, "explanation": "The gate is shut, for the bias, too. Other examples, for which the neuron is active, can still teach it."},
                {"id": "pcon-3", "question": "Your loss falls nicely from 5.0 to 1.2. What does this say about your handwritten backward pass?", "options": ["It must be right", "It must be wrong", "The learning rate is ideal", "Not much: wrong slopes can also make the loss fall, so check them"], "correctAnswer": 3, "explanation": "In our test, both wrong versions made the loss fall a lot. Only the comparison with felt slopes finds the mistake."},
            ]},
        }},
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory", "question": "Which statements are true? Select all.", "options": ["The slope of a weight is the blame of its neuron times the value that came in", "The blame passes through a ReLU neuron only if its output is larger than 1", "If a neuron feeds several others, their messages are added up", "You should update the output layer before you calculate the hidden blame", "The slope of a bias is the blame of its neuron"], "correctAnswer": [0, 2, 4], "explanation": "The gate is open for every positive score, and all the slopes are calculated with the old weights."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical", "question": "A neuron has the blame $4$, and one of its inputs was $3$. What's the slope of this weight?", "correctAnswer": "12", "tolerance": 0.001, "explanation": "$4 \\cdot 3 = 12$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory", "question": "Backpropagation needs about one forward pass per weight.", "options": ["True", "False"], "correctAnswer": 1, "explanation": "False: that would be *feeling* the slopes. Backpropagation needs one way there and one way back, whatever the number of weights."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical", "question": "The output has the blame $-2$ and listens to an active ReLU neuron with the weight $5$. What's the blame of the hidden neuron?", "correctAnswer": "-10", "tolerance": 0.001, "explanation": "$-2 \\cdot 5 \\cdot 1 = -10$: it should have said more."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition", "question": "How does a hidden neuron find out in which direction it should change?", "options": ["It compares its output with the right hidden value", "It tries both directions", "It always moves towards 0", "The neurons after it pass their blame back, multiplied by the connecting weights"], "correctAnswer": 3, "explanation": "There is no \"right hidden value\" that anybody knows. Only the effect on the loss counts."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical", "question": "An active hidden ReLU neuron feeds two neurons, with the weights $3$ and $4$. Their blames are $2$ and $-1$. What's its blame?", "correctAnswer": "2", "tolerance": 0.001, "explanation": "$2 \\cdot 3 + (-1) \\cdot 4 = 2$. The messages are added, with their signs."},
            {"id": "q7", "type": "debugging", "dimension": "Coding", "question": "This step isn't quite right. What's wrong?", "code": "d = y - truth\nv1 = v1 - rate * d * h1\nd1 = d * v1 * (z1 > 0)\nw11 = w11 - rate * d1 * x1",
             "options": ["`d` should be `truth - y`", "The hidden blame `d1` uses the output weight after it has been changed", "The gate must be `z1 < 0`", "`h1` and `x1` are mixed up"], "correctAnswer": 1, "explanation": "First calculate `d1` with the old `v1`, and only then update. The loss still falls with this mistake, so it's easily overlooked."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical", "question": "You check your slopes. All of them match except for one, where the calculated slope is 3 and the felt one is 1.5. The score of this neuron is 0.000001. What does that tell you?", "options": ["The whole backward pass is wrong", "The learning rate is too large", "Probably nothing bad: the tiny step crosses the corner of ReLU, so test with other numbers", "The neuron is dead"], "correctAnswer": 2, "explanation": "One of the two steps lies on the silent side of the corner. So you feel half of the slope."},
            {"id": "q9", "type": "ordering", "dimension": "Practical", "question": "Order the steps of one training step.", "items": ["Pass the blame back to the hidden neurons, and calculate their slopes", "Forwards: calculate and keep all the values", "Change all the weights at the same time", "Calculate the blame and the slopes of the output layer"], "correctAnswer": [1, 3, 0, 2], "explanation": "There, back, and only then the step."},
            {"id": "q10", "type": "interview", "dimension": "Intuition", "question": "An interviewer asks: *\"Explain backpropagation. Why is it so efficient?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["It's the chain rule, applied from the loss backwards: each neuron gets the blame of the neurons after it, times the connecting weights and the slope of its activation",
                               "The slope of a weight is the blame of its neuron times the input from the forward pass, so these values must be stored",
                               "One backward pass gives all the slopes at the cost of a few forward passes, because partial results are reused; feeling each weight would need passes for every single weight"], "explanation": "The idea, the rule, and the cost. Bonus point: mention gradient checking."},
        ]},
        "apply": {
            "instruction": "**Write backpropagation yourself, without any library.** Not even NumPy!\n\n1. `forward` and `loss`: the way there. All nine numbers are in one list, so that they're easy to turn one by one later.\n2. `backward`: the way back, in the same four steps as on paper. Test it with the two evenings from the lesson.\n3. `numeric`: the safety net. The tests will compare both ways for 20 random networks. Then `train`: the network learns the rule from nine evenings.\n\nAt the end, the mean loss falls from 15.7 to about 0.001. You'll have trained a neural network with nothing but plain Python, and you'll know the meaning of every single number in it.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "The way there", "description": "Scores, prediction, loss.", "tests": M1_TESTS},
                {"id": "m2", "title": "The way back", "description": "Nine slopes, just as on paper.", "tests": M2_TESTS},
                {"id": "m3", "title": "Check it, and train", "description": "Tiny steps as a test, and then learning.", "tests": M3_TESTS},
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
