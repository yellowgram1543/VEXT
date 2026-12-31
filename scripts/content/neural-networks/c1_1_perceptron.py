"""
Generates C1.1 "The Perceptron" (topics as in Goodfellow Ch. 6 and Géron Ch. 10, written in our own words).

Run from the repo root:
    python3 scripts/content/neural-networks/c1_1_perceptron.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import os
import sys
import types
import warnings

import numpy as np

warnings.simplefilter("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "neural-networks", "chapters", "01-perceptron.json")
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
CORNERS = [(0, 0), (0, 1), (1, 0), (1, 1)]
GATES = {"AND": [0, 0, 0, 1], "OR": [0, 1, 1, 1], "NAND": [1, 1, 1, 0], "XOR": [0, 1, 1, 0]}
fire = lambda w, b, x: int(sum(a * v for a, v in zip(w, x)) + b > 0)


def train(points, labels, epochs, w=None, b=0):
    """The perceptron rule. Returns one row per epoch: (weights, b, mistakes), and all single corrections."""
    w, rows, steps = list(w or [0] * len(points[0])), [], []
    for epoch in range(1, epochs + 1):
        wrong = 0
        for x, y in zip(points, labels):
            e = y - fire(w, b, x)
            if e:
                w, b, wrong = [a + e * v for a, v in zip(w, x)], b + e, wrong + 1
                steps.append((epoch, x, e, tuple(w), b))
        rows.append((tuple(w), b, wrong))
        if not wrong:
            break
    return rows, steps


# single neurons by hand
assert [fire((2, 1), -2, x) for x in CORNERS] == [0, 0, 0, 1] and [2 * a + b - 2 for a, b in CORNERS] == [-2, -1, 0, 1]
assert [fire((1, 1), -1.5, x) for x in CORNERS] == GATES["AND"] and [fire((1, 1), -0.5, x) for x in CORNERS] == GATES["OR"] and [fire((-1, -1), 1.5, x) for x in CORNERS] == GATES["NAND"]
assert [fire((-1,), 0.5, (x,)) for x in (0, 1)] == [1, 0]
# OR and AND from zero
_or, _or_steps = train(CORNERS, GATES["OR"], 20)
assert [s[1:] for s in _or_steps] == [((0, 1), 1, (0, 1), 1), ((0, 0), -1, (0, 1), 0), ((1, 0), 1, (1, 1), 1), ((0, 0), -1, (1, 1), 0)] and len(_or) == 4
_and, _and_steps = train(CORNERS, GATES["AND"], 20)
assert _and[-1] == ((2, 1), -2, 0) and len(_and_steps) == 10
AND_ROWS = [[str(i), f"({r[0][0]}, {r[0][1]})", str(r[1]), str(r[2])] for i, r in enumerate(_and, 1)]
print("AND", AND_ROWS)
# one correction moves the score by the squared length plus 1
assert -1 * 1 + 0 == -1 and 2 * 2 + 0 * 1 + 1 == 5 and 5 - (-1) == 2**2 + 1**2 + 1
# the limit for the number of corrections
_gam = min(((2, 2, -1)[0] * a + 2 * b - 1) * (1 if y else -1) / 3 for (a, b), y in zip(CORNERS, GATES["OR"]))
assert abs(_gam - 1 / 3) < 1e-12 and round(3 / _gam**2) == 27
# XOR never ends
_xor, _xs = train(CORNERS, GATES["XOR"], 60)
XOR_ROWS = [[str(i), f"({r[0][0]}, {r[0][1]})", str(r[1]), str(r[2])] for i, r in enumerate(_xor[:7], 1)]
print("XOR", XOR_ROWS, "smallest number of mistakes later:", min(r[2] for r in _xor), "largest weight:", max(max(map(abs, r[0])) for r in _xor))
assert all(r[2] > 0 for r in _xor) and _xor[10] == _xor[20]
# two layers solve it
_h = [(fire((1, 1), -0.5, x), fire((-1, -1), 1.5, x)) for x in CORNERS]
assert _h == [(0, 1), (1, 1), (1, 1), (1, 0)] and [fire((1, 1), -1.5, h) for h in _h] == GATES["XOR"]
# exercises
_e, _es = train([(1, 2), (2, 1), (3, 0)], [1, 0, 0], 20)
print("exercise", _es, _e)

TRACE_CODE = """w, b = [0, -1], 0
x, y = [2, 1], 1
z = w[0] * x[0] + w[1] * x[1] + b
guess = int(z > 0)
error = y - guess
w = [wi + error * xi for wi, xi in zip(w, x)]
b = b + error
z = w[0] * x[0] + w[1] * x[1] + b"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {x: (list(q) if isinstance(q, list) else q) for x, q in ns.items() if x != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[5]["vars"]["w"] == [2, 0] and TRACE[7]["vars"]["z"] == 5
for step, note in zip(TRACE, ["The current weights: only the second input counts, and it counts against.", "An example that should fire (1).", "The score is -1.", "Not above 0, so the neuron stays silent. Wrong!", "Truth minus guess: +1. The score should have been higher.", "Add the example to the weights.", "The bias goes up, too.", "The same example again: now the score is 5. Clearly above 0."]):
    step["note"] = note

CODE_GATES = """corners = [(0, 0), (0, 1), (1, 0), (1, 1)]
tasks = {'OR': [0, 1, 1, 1], 'AND': [0, 0, 0, 1], 'XOR': [0, 1, 1, 0]}

for name, truth in tasks.items():
    w, b = [0, 0], 0
    for epoch in range(1, 1001):
        mistakes = 0
        for x, y in zip(corners, truth):
            guess = int(w[0] * x[0] + w[1] * x[1] + b > 0)
            error = y - guess                              # -1, 0 or +1
            if error:
                w = [w[0] + error * x[0], w[1] + error * x[1]]
                b += error
                mistakes += 1
        if mistakes == 0:
            break
    print(f'{name:<4} stopped after {epoch:>4} epochs with {mistakes} mistakes, w = {w}, b = {b}')"""

CODE_LETTERS = """import random
random.seed(4)
shapes = {1: '#...#.#.#...#...#.#.#...#', 0: '.###.#...##...##...#.###.'}      # an X and an O, 5 x 5 pixels

def picture(kind, noise):                                 # some pixels are flipped by chance
    return [(p == '#') != (random.random() < noise) for p in shapes[kind]]

def make(n, noise):
    kinds = [random.randint(0, 1) for _ in range(n)]
    return [(picture(k, noise), k) for k in kinds]

train, test = make(100, 0.15), make(1000, 0.15)
w, b = [0] * 25, 0
score = lambda x: sum(wi for wi, xi in zip(w, x) if xi) + b
for epoch in range(1, 101):
    mistakes = 0
    for x, y in train:
        error = y - int(score(x) > 0)
        if error:
            w = [wi + error * xi for wi, xi in zip(w, x)]
            b += error
            mistakes += 1
    if mistakes == 0:
        break

right = sum(int(score(x) > 0) == y for x, y in test) / len(test)
print(f'epochs: {epoch}, mistakes in the last one: {mistakes}, accuracy on new pictures: {right:.1%}')
print('a noisy X and what the neuron has learned (+ speaks for X, - for O):')
example = picture(1, 0.15)
for r in range(5):
    print('  ', ''.join('#' if p else '.' for p in example[5 * r:5 * r + 5]), '    ', ''.join('+' if v > 0 else '-' if v < 0 else ' ' for v in w[5 * r:5 * r + 5]))"""

OUT_GATES, OUT_LETTERS = run(CODE_GATES), run(CODE_LETTERS)
print(OUT_GATES, OUT_LETTERS, sep="\n")

APPLY_STARTER = '''import numpy as np


def predict(w, b, X):
    # TODO: 1 where the score X @ w + b is above 0, otherwise 0 (as integers)
    pass


def fit(X, y, epochs):
    # TODO: the perceptron rule. Start with weights full of zeros and b = 0.
    # Go through the examples one by one: error = target - guess, then w = w + error * x and b = b + error.
    # Stop after an epoch without any mistake. Return w, b and the list of mistakes per epoch.
    pass


def fit_average(X, y, epochs):
    # TODO: the same rule, but without stopping early. After EACH example (also the correct ones),
    # add the current w and b to a sum. Return the average w and the average b.
    pass


def two_layers(X, W1, b1, w2, b2):
    # TODO: hidden neurons: one row of W1 and one entry of b1 for each of them (above 0 -> 1).
    # Then one output neuron with w2 and b2 that sees only the hidden ones.
    pass


def xor_network():
    # TODO: return W1 (2 x 2), b1 (2 numbers), w2 (2 numbers) and b2, so that two_layers computes XOR
    pass


corners = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
if fit(corners, np.array([0, 1, 1, 1]), 20) is not None:
    for name, y in [("OR", [0, 1, 1, 1]), ("AND", [0, 0, 0, 1]), ("XOR", [0, 1, 1, 0])]:
        print(f"{name:<4} mistakes per epoch: {fit(corners, np.array(y), 12)[2]}")

rng = np.random.default_rng(1)


def clouds(n, distance):
    y = rng.integers(0, 2, n)
    return rng.normal(size=(n, 2)) + distance * np.column_stack([y, y]), y


(X, y), (X_new, y_new) = clouds(200, 1.5), clouds(5000, 1.5)
if fit(X, y, 50) is not None and predict([1, 1], 0, X) is not None:
    accuracy = lambda w, b: np.mean(predict(w, b, X_new) == y_new)
    print("two clouds that overlap. Accuracy on new points after 1, 2, ... 8 epochs:")
    print("  last weights:   ", [f"{accuracy(*fit(X, y, e)[:2]):.2f}" for e in range(1, 9)])
    if fit_average(X, y, 2) is not None:
        print("  average weights:", [f"{accuracy(*fit_average(X, y, e)):.2f}" for e in range(1, 9)])
if xor_network() is not None and two_layers(corners, *xor_network()) is not None:
    print("XOR with two layers:", two_layers(corners, *xor_network()))
'''
M1_TESTS = """import numpy as np
_p = predict(np.array([1.0, -1.0]), -0.5, np.array([[1, 0], [0, 1], [0.5, 0]]))
assert _p is not None, 'predict returns nothing yet'
assert np.array_equal(_p, [1, 0, 0]), 'a score of exactly 0 is not above 0'
_c = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
_r = fit(_c, np.array([0, 1, 1, 1]), 20)
assert _r is not None, 'fit returns nothing yet'
_w, _b, _h = _r
assert np.allclose(_w, [1, 1]) and _b == 0, 'the example from the lesson: OR ends with w = (1, 1), b = 0'
assert list(_h) == [1, 2, 1, 0], 'mistakes per epoch, and stop after the first epoch without any'
_w, _b, _h = fit(_c, np.array([0, 0, 0, 1]), 20)
assert np.allclose(_w, [2, 1]) and _b == -2 and sum(_h) == 10
_w, _b, _h = fit(_c, np.array([0, 1, 1, 0]), 9)
assert len(_h) == 9 and min(_h) > 0, 'XOR never ends, so stop after the given number of epochs'"""
M2_TESTS = """import numpy as np
_X, _y = np.array([[1.0], [-1.0]]), np.array([1, 0])
_r = fit_average(_X, _y, 1)
assert _r is not None, 'fit_average returns nothing yet'
_w, _b = _r
assert np.allclose(_w, [1]) and np.isclose(_b, 1), 'add up the weights after each example'
_X, _y = np.array([[1.0, 0], [0, 1.0], [2.0, 1.0]]), np.array([1, 0, 1])
_ws, _bs, _w, _b = [], [], np.zeros(2), 0.0
for _ in range(3):
    for _x, _t in zip(_X, _y):
        _e = _t - int(_w @ _x + _b > 0)
        _w, _b = _w + _e * _x, _b + _e
        _ws.append(_w)
        _bs.append(_b)
_gw, _gb = fit_average(_X, _y, 3)
assert np.allclose(_gw, np.mean(_ws, axis=0)) and np.isclose(_gb, np.mean(_bs)), 'the average over ALL examples, also the ones without a correction'"""
M3_TESTS = """import numpy as np
_c = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
_o = two_layers(_c, np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]), np.array([-0.5, -0.5, -1.5]), np.array([1.0, 1.0, 1.0]), -2.5)
assert _o is not None, 'two_layers returns nothing yet'
assert np.array_equal(_o, [0, 0, 0, 1]), 'three hidden neurons, and the output only fires if all of them do'
_o = two_layers(_c, np.array([[1.0, -1.0]]), np.array([-0.5]), np.array([5.0]), -2.0)
assert np.array_equal(_o, [0, 0, 1, 0]), 'each ROW of W1 belongs to one hidden neuron'
_n = xor_network()
assert _n is not None, 'xor_network returns nothing yet'
assert np.shape(_n[0]) == (2, 2) and np.shape(_n[1]) == (2,) and np.shape(_n[2]) == (2,)
assert np.array_equal(two_layers(_c, *_n), [0, 1, 1, 0]), 'the network must fire if exactly one input is 1'"""
_sol = open(os.path.join(HERE, "solutions", "01-perceptron.apply.py"), encoding="utf-8").read()
for _q in (M1_TESTS, M2_TESTS, M3_TESTS):
    run(_sol + "\n" + _q)
print(run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("corners = "):]))

chapter = {
    "id": "nn-perceptron",
    "slug": "01-perceptron",
    "title": "The Perceptron",
    "glossary": [
        {"term": "perceptron", "definition": "The simplest artificial neuron: a weighted sum that fires (1) if it's above 0, and otherwise stays silent (0)."},
        {"term": "bias", "definition": "The number b that is added to the weighted sum. It shifts the point from which the neuron fires. (Not the bias of B1.3.)"},
        {"term": "step function", "definition": "The function that is 0 up to a certain place, and 1 from there on."},
        {"term": "perceptron rule", "definition": "After a mistake, add the example to the weights or subtract it from them. After a correct answer, change nothing."},
        {"term": "epoch", "definition": "One pass through all the training examples."},
        {"term": "linearly separable", "definition": "A straight line (or a plane) can separate the two classes without a mistake."},
        {"term": "XOR", "definition": "\"Exactly one of the two\". The smallest problem that a single neuron can't solve."},
    ],
    "stages": {
        "understand": {"blocks": [
            {"id": "u-story", "type": "story", "title": "The Bulb Over the Second Pot",
             "content": "On some evenings, Meena needs a second pot of chai. She decides in a second: is it cold? Is there a market? When both come together, she lights the second stove.\n\n\"How do you do that?\" asks her niece.\n\n\"I just know. When enough speaks for it, I do it.\"\n\n\"*When enough speaks for it.*\" The niece builds a little box. Each reason sends a current: cold a strong one, market a weaker one. If the sum is large enough, a bulb goes on. If not, it stays dark.\n\nOn the first evening, the bulb is wrong. It's lit, and nobody comes. \"Then the cold isn't so important after all,\" says the niece, and turns the first knob back a little. On the next day, it stays dark although the square is full. She turns up the knob for the market.\n\nAfter two weeks, the bulb is always right. Nobody ever told it a rule. It only heard, now and then: *wrong!*\n\nThis box is a **perceptron**: the first artificial neuron that could learn. Every large neural network of today is built from its descendants."},
            {"id": "u-map", "type": "callout", "data": {"variant": "key-idea", "label": "Welcome to Part C",
             "body": "From here on, we build neural networks, and we build them ourselves, piece by piece, without a ready-made library. This first chapter has five parts:\n\n1. **One neuron:** what it calculates, and which small decisions it can make.\n2. **Learning from mistakes:** a rule with one line, carried out by hand.\n3. **Does it ever end?** Yes, and we can even prove when.\n4. **The wall:** a problem with four points that no single neuron can solve.\n5. **The way out:** two neurons in front of a third one, and why the bulb has to become a dimmer.\n\nYou know a lot of it already: the weighted sum from B2.5 and the border from B3.3. What's new is how the neuron *learns*, and what happens when several work together. A good place for a break is after part 3."}},
            {"id": "u-neuron", "type": "callout", "data": {"variant": "definition", "label": "Part 1: One neuron",
             "body": "A **[[perceptron]]** has inputs $x_1, x_2, \\dots$, a weight $w_i$ for each of them, and a **[[bias]]** $b$. It does two things:\n\n1. Add everything up: $z = w_1x_1 + w_2x_2 + \\dots + b$.\n2. Decide with the **[[step function]]**: the output is $1$ (it \"fires\") if $z > 0$, and otherwise $0$.\n\n- A **positive weight** means: this input speaks *for* it.\n- A **negative weight** means: it speaks *against* it.\n- The **bias** is the mood of the neuron when no input is there. With $b = -2$, reasons worth more than 2 have to come together before it fires."}},
            {"id": "u-we-pot", "type": "worked-example", "title": "The second pot, calculated",
             "data": [
                 {"label": "The inputs", "content": "$x_1 = 1$ if it's cold, and $x_2 = 1$ if there's a market. Otherwise 0."},
                 {"label": "The knobs", "content": "$w_1 = 2$, $w_2 = 1$ and $b = -2$. So $z = 2x_1 + x_2 - 2$."},
                 {"label": "Warm, no market", "content": "$z = 0 + 0 - 2 = -2$. Not above 0: silent."},
                 {"label": "Warm, market", "content": "$z = 0 + 1 - 2 = -1$. Silent."},
                 {"label": "Cold, no market", "content": "$z = 2 + 0 - 2 = 0$. Exactly 0 isn't *above* 0, so: silent. It was close!"},
                 {"label": "Cold and market", "content": "$z = 2 + 1 - 2 = 1$. It fires: second pot!"}],
             "meta": {"insight": "The neuron doesn't know any rule such as \"only if both\". It only adds and compares. The rule lies in the three numbers."}},
            {"id": "u-we-gates", "type": "worked-example", "title": "Three little decision makers",
             "data": [
                 {"label": "AND: only if both", "content": "$w = (1, 1)$, $b = -1.5$. The scores for (0,0), (0,1), (1,0), (1,1) are $-1.5, -0.5, -0.5, 0.5$. It only fires for the last one."},
                 {"label": "OR: at least one", "content": "The same weights, but $b = -0.5$. The scores are $-0.5, 0.5, 0.5, 1.5$. It fires for the last three."},
                 {"label": "What has changed?", "content": "Only the bias! With $-1.5$ the neuron is strict, and with $-0.5$ it's easily convinced."},
                 {"label": "NOT: the opposite", "content": "One input, $w = -1$, $b = 0.5$. For 0, the score is $0.5$: it fires. For 1, it's $-0.5$: silent."},
                 {"label": "NAND: not both", "content": "$w = (-1, -1)$, $b = 1.5$. That's AND with all the signs turned round. It fires for the first three."}],
             "meta": {"insight": "Every computer is built from such small decisions. So in principle, you could build a computer from neurons. In 1943, McCulloch and Pitts started from exactly this thought. But their neurons couldn't *learn*: somebody had to set the weights."}},
            {"id": "u-qc-gate", "type": "quick-check", "data": {"question": "A neuron has $w = (3, -2)$ and $b = -1$. What's its score $z$ for the inputs $(1, 1)$?", "format": "numeric", "answer": "0", "tolerance": 0.001,
             "explanation": "$3 - 2 - 1 = 0$. That isn't above 0, so it stays silent."}},
            {"id": "u-viz-line", "type": "visualizer", "title": "What the neuron sees: one side or the other", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": -0.5, "max": 1.5, "label": "first input"}, "y": {"min": -0.5, "max": 1.5, "label": "second input"},
                "params": [{"name": "w", "min": -3, "max": 3, "step": 0.1, "value": 1, "label": "weight 1"}, {"name": "v", "min": 0.2, "max": 3, "step": 0.1, "value": 1, "label": "weight 2"}, {"name": "b", "min": -4, "max": 2, "step": 0.1, "value": 0.2, "label": "bias b"}],
                "functions": [{"expr": "0 - (w*x + b)/v", "label": "border: score 0", "color": PURPLE}],
                "points": [{"x": "0", "y": "0", "label": "(0, 0)", "color": BLUE}, {"x": "0", "y": "1", "label": "(0, 1)", "color": ORANGE}, {"x": "1", "y": "0", "label": "(1, 0)", "color": ORANGE}, {"x": "1", "y": "1", "label": "(1, 1)", "color": ORANGE}],
                "instructions": "The points *above* the line make the neuron fire. Orange should fire, and blue shouldn't: that's OR. Find a border that separates them (for example with the bias $-0.5$). Then go on to $b = -1.5$: now only (1, 1) is above it, and you have AND. The bias pushes the line without turning it, and the weights turn it. So a neuron with two inputs is nothing but a straight cut through the plane."}}},
            {"id": "u-real", "type": "callout", "data": {"variant": "note", "label": "And the real neurons in our heads?",
             "body": "The idea comes from biology: a nerve cell collects signals from many others through its *dendrites*. If enough of them arrive, it sends a pulse along its *axon*. The contacts, the *synapses*, are of different strength, and they change when we learn.\n\nThat's where the similarity ends. Real nerve cells send whole series of pulses, they have a rhythm, chemistry, and thousands of kinds. An artificial neuron is to a real one roughly what a paper plane is to a bird: the same basic idea, and still something quite different. So be careful with sentences like \"the network thinks like a brain\"."}},
            {"id": "u-rule", "type": "callout", "data": {"variant": "definition", "label": "Part 2: Learning from mistakes",
             "body": "In 1958, Frank Rosenblatt published a rule with which the neuron finds its weights by itself. The **[[perceptron rule]]**:\n\nGo through the examples one by one. Let the neuron guess, and compare. The error is *truth minus guess*:\n\n- **Right:** the error is $0$. Change nothing.\n- **Should have fired, but didn't:** the error is $+1$. *Add* the example to the weights.\n- **Fired, but shouldn't have:** the error is $-1$. *Subtract* the example.\n\nIn one line:\n\n$$\\mathbf{w} \\leftarrow \\mathbf{w} + (y - \\hat y)\\,\\mathbf{x}, \\qquad b \\leftarrow b + (y - \\hat y).$$\n\nOne pass through all the examples is called an **[[epoch]]**. Repeat until a whole epoch passes without a mistake."}},
            {"id": "u-we-or", "type": "worked-example", "title": "A neuron learns OR",
             "data": [
                 {"label": "Start", "content": "It knows nothing: $\\mathbf{w} = (0, 0)$, $b = 0$. The order is always (0,0), (0,1), (1,0), (1,1)."},
                 {"label": "Epoch 1, (0,0)", "content": "The score is 0: silent. Right."},
                 {"label": "Epoch 1, (0,1)", "content": "The score is 0: silent. But it should fire! Error $+1$: $\\mathbf{w} = (0, 1)$, $b = 1$."},
                 {"label": "Epoch 1, the rest", "content": "(1,0) has the score 1 and (1,1) the score 2. Both fire, both right."},
                 {"label": "Epoch 2, (0,0)", "content": "The score is now $b = 1$: it fires, but shouldn't. Error $-1$. The example is $(0, 0)$, so only the bias changes: $b = 0$."},
                 {"label": "Epoch 2, (1,0)", "content": "The score is 0: silent, but wrong. $\\mathbf{w} = (1, 1)$, $b = 1$."},
                 {"label": "Epoch 3, (0,0)", "content": "It fires again by mistake: $b = 0$. The other three are right."},
                 {"label": "Epoch 4", "content": "The scores are $0, 1, 1, 2$. Everything's right. Finished, with $\\mathbf{w} = (1, 1)$ and $b = 0$."}],
             "meta": {"insight": "Four corrections in total. Notice the bias: it went up, down, up, down. One example pulled it upwards, and another one downwards, until the weights had grown large enough to satisfy both."}},
            {"id": "u-we-why", "type": "worked-example", "title": "Why does adding the example help?",
             "data": [
                 {"label": "A mistake", "content": "$\\mathbf{w} = (0, -1)$ and $b = 0$. The example $\\mathbf{x} = (2, 1)$ should fire. Its score is $0 \\cdot 2 - 1 \\cdot 1 = -1$. Silent: wrong."},
                 {"label": "Correct", "content": "Add the example: $\\mathbf{w} = (0 + 2,\\ -1 + 1) = (2, 0)$ and $b = 1$."},
                 {"label": "Try again", "content": "The same example now has the score $2 \\cdot 2 + 0 \\cdot 1 + 1 = 5$. From $-1$ to $5$!"},
                 {"label": "Where does the 6 come from?", "content": "The change is $\\mathbf{x} \\cdot \\mathbf{x} + 1 = 4 + 1 + 1 = 6$. A sum of squares is never negative, so the score *always* moves in the right direction."},
                 {"label": "But careful", "content": "Other examples get a new score, too. What's good for one can harm another."}],
             "meta": {"insight": "In the picture: $\\mathbf{w}$ is an arrow that points to the side where the neuron fires. After a missed example, the arrow turns *towards* it. After a false alarm, it turns *away*."}},
            {"id": "u-viz-turn", "type": "visualizer", "title": "One correction turns the border", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": -4, "max": 4, "label": "first input"}, "y": {"min": -4, "max": 4, "label": "second input"},
                "params": [{"name": "r", "min": 0, "max": 1.5, "step": 0.05, "value": 0, "label": "size of the correction"}],
                "functions": [{"expr": "x/2", "label": "old border", "color": GREY, "dashed": True}, {"expr": "0 - ((0 - 1 + 2*r)*x + r)/(2 + 0.5*r)", "label": "new border", "color": PURPLE}],
                "points": [{"x": "2", "y": "0.5", "label": "missed example (should fire)", "color": ORANGE}, {"x": "0 - 1 + 2*r", "y": "2 + 0.5*r", "label": "tip of the arrow w", "color": PURPLE}, {"x": "0", "y": "0", "label": "origin", "color": GREY}],
                "instructions": "The arrow goes from the origin to the purple point, and the neuron fires on the side to which it points. At first, that's above the grey line, and the orange example lies below it: missed. Raise the correction to 1 (that's the perceptron rule): the arrow swings towards the example, the border turns with it, and the example is now on the right side."}}},
            {"id": "u-fill", "type": "fill-step", "title": "Your turn: one correction", "data": {"steps": [
                {"content": "$\\mathbf{w} = (1, 2)$ and $b = -1$. The example $\\mathbf{x} = (3, 1)$ should *not* fire ($y = 0$)."},
                {"blank": True, "prompt": "Its score is $\\;?$", "format": "numeric", "answer": "4"},
                {"content": "So it fires, and that's wrong. The error is $0 - 1 = -1$: subtract the example."},
                {"blank": True, "prompt": "The new $w_1$ is $\\;?$", "format": "numeric", "answer": "-2"},
                {"blank": True, "prompt": "The new $w_2$ is $\\;?$", "format": "numeric", "answer": "1"},
                {"blank": True, "prompt": "The new $b$ is $\\;?$", "format": "numeric", "answer": "-2"}], "explanation": "$\\mathbf{w} = (1 - 3,\\ 2 - 1) = (-2, 1)$ and $b = -2$. The new score is $-6 + 1 - 2 = -7$: 11 less, and $11 = 9 + 1 + 1$ ✓."}},
            {"id": "u-and-table", "type": "comparison", "title": "The same neuron learns AND (at the end of each epoch)", "data": {"headers": ["Epoch", "w", "b", "Mistakes"], "items": AND_ROWS}},
            {"id": "u-prediction-rate", "type": "prediction-prompt", "content": "You put a learning rate in front, as in B2.2: $\\mathbf{w} \\leftarrow \\mathbf{w} + 0.1\\,(y - \\hat y)\\,\\mathbf{x}$, and the same for $b$. You start with zeros again. What changes?",
             "data": {"options": ["It learns ten times more slowly", "All the numbers are ten times smaller, but the decisions are exactly the same", "It finds a better border", "It doesn't learn any more"], "answer": "All the numbers are ten times smaller, but the decisions are exactly the same.",
                      "explanation": "The neuron only asks whether the score is above 0. If $\\mathbf{w}$ and $b$ are ten times smaller, the score is, too, but its sign stays the same. So the same mistakes happen, in the same order. (If you don't start with zeros, the rate does matter.)"}},
            {"id": "u-theorem", "type": "callout", "data": {"variant": "theorem", "label": "Part 3: It ends, and we know when",
             "body": "If the classes are **[[linearly separable]]**, the perceptron rule stops after a limited number of corrections, no matter in which order the examples come:\n\n$$\\text{corrections} \\le \\left(\\frac{R}{\\gamma}\\right)^2.$$\n\n- $R$ is the length of the longest example (with an additional 1 for the bias).\n- $\\gamma$ is the safety distance of a good border to the closest example: half the street from B3.3.\n\nSo: a wide street means few mistakes, and a narrow one many. The number of examples and the number of features don't appear at all!",
             "proof": "Write the labels as $+1$ and $-1$, and the bias as an additional weight with the input 1. Let $\\mathbf{u}$ be a good border with length 1, so $y\\,\\mathbf{u}^T\\mathbf{x} \\ge \\gamma$ for all examples. **Progress:** each correction adds $y\\mathbf{x}$, so $\\mathbf{u}^T\\mathbf{w}$ grows by at least $\\gamma$. After $k$ corrections: $\\mathbf{u}^T\\mathbf{w} \\ge k\\gamma$. **Length:** $\\lVert\\mathbf{w} + y\\mathbf{x}\\rVert^2 = \\lVert\\mathbf{w}\\rVert^2 + 2y\\mathbf{w}^T\\mathbf{x} + \\lVert\\mathbf{x}\\rVert^2$. The middle part isn't positive, because it was a mistake. So the squared length grows by at most $R^2$, and $\\lVert\\mathbf{w}\\rVert \\le \\sqrt{k}\\,R$. **Together:** $k\\gamma \\le \\mathbf{u}^T\\mathbf{w} \\le \\lVert\\mathbf{w}\\rVert \\le \\sqrt{k}\\,R$, so $\\sqrt{k} \\le \\frac{R}{\\gamma}$."}},
            {"id": "u-we-proof", "type": "worked-example", "title": "The idea of the proof: a race that has to end",
             "data": [
                 {"label": "The runner", "content": "There's a good arrow $\\mathbf{u}$ that we don't know. With each correction, our arrow $\\mathbf{w}$ gets a piece further in its direction: at least $\\gamma$. After $k$ corrections, at least $k \\cdot \\gamma$."},
                 {"label": "The ceiling", "content": "But the whole arrow can't be shorter than this piece. And its length grows slowly, because we only correct where the arrow pointed the wrong way: at most to $\\sqrt{k} \\cdot R$."},
                 {"label": "Numbers for OR", "content": "The longest example is $(1, 1)$ with the additional 1, so $R = \\sqrt3 \\approx 1.73$. The good border $(2, 2, -1)$ divided by its length 3 has the safety distance $\\gamma = \\frac13$."},
                 {"label": "After 4 corrections", "content": "Progress: at least $4 \\cdot \\frac13 \\approx 1.33$. Ceiling: at most $\\sqrt4 \\cdot 1.73 \\approx 3.46$. There's still room."},
                 {"label": "After 28 corrections", "content": "Progress: at least $9.33$. Ceiling: at most $9.17$. Impossible! So it must have stopped before."},
                 {"label": "The limit", "content": "$\\left(\\frac{1.73}{1/3}\\right)^2 = 27$. In reality, 4 corrections were enough. The limit is a guarantee, and not a forecast."}],
             "meta": {"insight": "$k$ grows faster than $\\sqrt{k}$. That's the whole proof. Something that grows steadily must at some point overtake something that grows more and more slowly."}},
            {"id": "u-viz-race", "type": "visualizer", "title": "The runner and the ceiling", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": 0, "max": 60, "label": "number of corrections k"}, "y": {"min": 0, "max": 20, "label": "length"},
                "params": [{"name": "g", "min": 0.1, "max": 1, "step": 0.01, "value": 0.33, "label": "safety distance γ"}, {"name": "r", "min": 1, "max": 3, "step": 0.01, "value": 1.73, "label": "longest example R"}],
                "functions": [{"expr": "g*x", "label": "progress: at least k·γ", "color": ORANGE}, {"expr": "r*sqrt(x)", "label": "ceiling: at most √k·R", "color": PURPLE}],
                "points": [{"x": "(r/g)^2", "y": "r^2/g", "label": "here it must be over", "color": GREY}],
                "instructions": "The straight line starts lower, but it always overtakes the curve. To the right of the crossing, it would have to be higher than the ceiling, and that can't be. Make the street wider (larger $\\gamma$): the crossing moves quickly to the left. With $\\gamma = 0.2$, it's outside the picture: at 75. So half the street means four times as many possible mistakes."}}},
            {"id": "u-qc-bound", "type": "quick-check", "data": {"question": "The longest example has the length $R = 6$, and the safety distance is $\\gamma = 2$. How many corrections can there be at most?", "format": "numeric", "answer": "9", "tolerance": 0.001, "explanation": "$\\left(\\frac62\\right)^2 = 9$, even with a million examples."}},
            {"id": "u-counter", "type": "counterexample", "title": "Right everywhere, and still not good",
             "meta": {"misconception": "When the perceptron has stopped, it has found the best border.",
                      "correction": "It has found *a* border. It stops at the first one without a mistake, even if it nearly touches an example. Look at our result for OR: with $b = 0$, the corner (0, 0) lies exactly on the border! The smallest change, and it's wrong. With another order of the examples, you'd get another border. The support vector machine (B3.3) looks for the widest street instead, and logistic regression (B2.5) goes on pulling even when everything is already right."}},
            {"id": "u-xor", "type": "callout", "data": {"variant": "definition", "label": "Part 4: The wall",
             "body": "On some evenings, there's *either* a market *or* a football match. Then Meena needs a second pot. If neither takes place, nobody comes. If both do, the square is so full that no customer gets through to her.\n\nSo: fire if **exactly one** of the two inputs is 1. This is called **[[XOR]]** (*exclusive or*):\n\n- (0, 0) → 0\n- (0, 1) → 1\n- (1, 0) → 1\n- (1, 1) → 0\n\nFour points, two inputs. It looks harmless. And yet, no perceptron in the world can learn it."}},
            {"id": "u-we-xor", "type": "worked-example", "title": "Why it's impossible",
             "data": [
                 {"label": "Suppose it worked", "content": "Then there would be weights $w_1, w_2$ and a bias $b$ that fulfil four conditions."},
                 {"label": "(0, 0) stays silent", "content": "$b \\le 0$."},
                 {"label": "(0, 1) and (1, 0) fire", "content": "$w_2 + b > 0$ and $w_1 + b > 0$."},
                 {"label": "Add these two", "content": "$w_1 + w_2 + 2b > 0$. So $w_1 + w_2 + b > -b$."},
                 {"label": "Use the first condition", "content": "$b \\le 0$ means that $-b \\ge 0$. So $w_1 + w_2 + b > 0$."},
                 {"label": "(1, 1) should stay silent", "content": "That demands $w_1 + w_2 + b \\le 0$. A contradiction! So there are no such weights."}],
             "meta": {"insight": "In words: if each of the two reasons is enough on its own, then both together are certainly enough. A neuron that only adds can't express \"too much of a good thing\"."}},
            {"id": "u-xor-table", "type": "comparison", "title": "What happens if you try it anyway (the first seven epochs)", "data": {"headers": ["Epoch", "w", "b", "Mistakes"], "items": XOR_ROWS}},
            {"id": "u-prediction-xor", "type": "prediction-prompt", "content": "From the third epoch on, the weights at the end are always the same: $(-1, 0)$ and $b = 1$. So has the neuron stopped learning?",
             "data": {"options": ["Yes, it has found the best solution", "No, it corrects itself four times in each epoch, and always ends up in the same place", "Yes, because the error is 0", "No, it will manage it after 1,000 epochs"], "answer": "No, it corrects itself four times in each epoch, and always ends up in the same place.",
                      "explanation": "Each correction repairs one corner and breaks another one. After four corrections, it's back where it started: it runs in a circle for ever. That's how you recognize in practice that the classes can't be separated: the number of mistakes never reaches 0."}},
            {"id": "u-viz-xor", "type": "visualizer", "title": "Try to separate them with one straight line", "data": {"lens": "boundary-painter", "visualizerData": {
                "dataset": "xor", "seed": 3, "models": ["logistic", "knn", "tree"], "params": {"knn": {"k": 5}, "tree": {"maxDepth": 4}}, "allowDrawing": True,
                "instructions": "The four corners, with some spread. The logistic model is a single neuron with a dimmer (part 5), and its border is a straight line, too. It's helpless: about half of the points are wrong. The other two methods from Part B manage it, because they don't have to draw a straight line."}}},
            {"id": "u-history", "type": "callout", "data": {"variant": "note", "label": "How four points stopped a whole field",
             "body": "Rosenblatt's machine, the *Mark I Perceptron*, had 400 light sensors, and motors that turned its knobs. The newspapers wrote about a computer that would soon walk, talk and be conscious of itself.\n\nIn 1969, Marvin Minsky and Seymour Papert published a careful book in which they proved what a single layer *can't* do. XOR is the best-known example. They knew that several layers could do more. But nobody knew a good way to train them. Money and interest moved elsewhere, and for many years, neural networks were a side issue.\n\nThere are two lessons in this. Don't believe every announcement. And don't write off an idea just because its first version hits a wall."}},
            {"id": "u-we-two", "type": "worked-example", "title": "Part 5: Two neurons in front of a third one",
             "data": [
                 {"label": "The idea", "content": "\"Exactly one\" means: *at least one, but not both*. We already have a neuron for each half of the sentence!"},
                 {"label": "First neuron: OR", "content": "$z = x_1 + x_2 - 0.5$. For the four corners: $0, 1, 1, 1$."},
                 {"label": "Second neuron: NAND", "content": "$z = -x_1 - x_2 + 1.5$. For the four corners: $1, 1, 1, 0$."},
                 {"label": "Third neuron: AND", "content": "It doesn't see the inputs at all, only the answers of the first two: $z = h_1 + h_2 - 1.5$."},
                 {"label": "Check (0, 0)", "content": "OR says 0, NAND says 1. AND: silent ✓."},
                 {"label": "Check (0, 1) and (1, 0)", "content": "OR says 1, NAND says 1. AND: fires ✓✓."},
                 {"label": "Check (1, 1)", "content": "OR says 1, NAND says 0. AND: silent ✓."}],
             "meta": {"insight": "Three neurons solve what a single one can never do. This is the first real neural network in this course: two neurons in a *hidden layer*, and one at the output."}},
            {"id": "u-viz-fold", "type": "visualizer", "title": "What the hidden neurons do to the picture", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": -0.5, "max": 1.6, "label": "first input → answer of OR"}, "y": {"min": -0.5, "max": 1.6, "label": "second input → answer of NAND"},
                "params": [{"name": "t", "min": 0, "max": 1, "step": 0.02, "value": 0, "label": "from the input to the hidden layer"}],
                "functions": [{"expr": "1.5 - x + (1 - t)*9", "label": "border of the output neuron", "color": PURPLE, "dashed": True}],
                "points": [{"x": "0", "y": "t", "label": "(0, 0): silent", "color": BLUE}, {"x": "t", "y": "1", "label": "(0, 1): fire", "color": ORANGE}, {"x": "1", "y": "t", "label": "(1, 0): fire", "color": ORANGE}, {"x": "1", "y": "1 - t", "label": "(1, 1): silent", "color": BLUE}],
                "instructions": "At 0, you see the four corners as before: no straight line separates blue from orange. Move the slider to 1. Each point travels to the place that the two hidden neurons give it. The two orange points land on the *same* spot at the top right, and now one straight cut is enough. So the hidden layer doesn't separate anything. It moves the points until separating becomes easy. (B3.4 did the same with a kernel. Here, the network will find the movement by itself.)"}}},
            {"id": "u-we-stuck", "type": "worked-example", "title": "Then why did it take so long?",
             "data": [
                 {"label": "Setting by hand is easy", "content": "We chose the nine numbers of this network ourselves. But for a task with 1,000 inputs, nobody can do that. The network has to learn them."},
                 {"label": "Try the perceptron rule", "content": "The output is wrong. The rule says: correct! But *which* neuron is to blame? The output neuron, the first hidden one, or the second? Nobody tells the hidden neurons what they should have said."},
                 {"label": "Try gradient descent", "content": "Turn a weight a little and look at the error (A6.1). Change $w_1$ of the OR neuron from $1$ to $1.01$. Its score for $(1, 0)$ goes from $0.5$ to $0.51$. The output: still 1."},
                 {"label": "Nothing happens", "content": "The error hasn't changed at all. The slope is 0. Nearly everywhere on the step function, it's flat, and at the jump there's no slope at all."},
                 {"label": "The way out", "content": "Replace the bulb with a *dimmer*: a smooth curve instead of the jump. Then even a tiny change has a tiny effect at the output, and we can calculate who contributed how much."}],
             "meta": {"insight": "This question, \"who's to blame?\", is called the *credit assignment problem*. The answer is backpropagation, and it needs smooth functions. That's what the next chapters lead up to."}},
            {"id": "u-viz-dimmer", "type": "visualizer", "title": "From the bulb to the dimmer", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": -4, "max": 4, "label": "score z"}, "y": {"min": -0.1, "max": 1.1, "label": "output"},
                "params": [{"name": "k", "min": 0.5, "max": 20, "step": 0.5, "value": 1, "label": "steepness"}, {"name": "z", "min": -4, "max": 4, "step": 0.1, "value": 0.5, "label": "a score"}],
                "functions": [{"expr": "(1 + x/abs(x))/2", "label": "step: on or off", "color": GREY, "dashed": True}, {"expr": "1/(1 + exp(0 - k*x))", "label": "sigmoid: a dimmer", "color": PURPLE}],
                "points": [{"x": "z", "y": "1/(1 + exp(0 - k*z))", "label": "you", "color": ORANGE}],
                "instructions": "The dimmer is an old friend: the sigmoid from logistic regression. Make it steeper and steeper: it comes closer to the bulb, and the flat parts become larger, where nothing can be learned. With a gentle curve, each small change of the score can be seen at the output. A perceptron with a sigmoid *is* a logistic regression."}}},
            {"id": "u-table", "type": "comparison", "title": "Three ways to draw a straight line", "data": {"headers": ["", "Perceptron", "Logistic regression", "SVM"], "items": [
                ["Output", "0 or 1", "a probability", "a score"], ["Correction", "error × input, only after mistakes", "error × input, always a little", "only near the border"], ["Border", "the first one without a mistake", "the most probable one", "the widest street"], ["Classes overlap", "never stops", "no problem", "soft margin"], ["Can be stacked and trained", "no (flat)", "yes", "not usual"]]}},
            {"id": "u-viz-play", "type": "visualizer", "title": "A look ahead: a small network learns XOR by itself", "data": {"lens": "nn-playground", "visualizerData": {
                "dataset": "xor", "hiddenLayers": [4], "activation": "tanh", "learningRate": 0.1, "editable": ["hiddenLayers", "learningRate"], "seed": 2,
                "instructions": "Four hidden neurons with a smooth curve. Press **Train** and watch: the plane is cut and folded until the four corners are right. The little pictures show what each hidden neuron has learned. You don't have to understand yet how it learns. In a few chapters, you'll have built every part of it yourself."}}},
            {"id": "u-pitfall-bias", "type": "pitfall", "meta": {"misconception": "The bias is only a detail. I can leave it out.",
                "correction": "Without a bias, the score at the origin is always 0, and the border has to pass through it. Then even AND can't be learned from the inputs 0 and 1. The bias is what lets the line move freely. A practical trick: give each example one more input that's always 1. Its weight is then the bias, and you don't need an extra rule for it."}},
            {"id": "u-pitfall-wait", "type": "pitfall", "meta": {"misconception": "My perceptron still makes mistakes after 100 epochs. So I'll let it run for 10,000.",
                "correction": "If the classes overlap, it will *never* stop, and the weights after the last example are a matter of luck: the last correction may just have spoiled a good border. Two simple remedies: keep the best weights seen so far (the *pocket* algorithm), or take the *average* of all the weights along the way. You'll build the second one in the Apply stage, and see how much calmer it is."}},
            {"id": "u-deeper", "type": "go-deeper", "title": "Relatives of the perceptron",
             "content": "**A hidden gradient.** The perceptron rule is gradient descent after all, with the loss $\\max(0, -y f(\\mathbf{x}))$ for the labels $\\pm 1$ and one example at a time. Compare it with the hinge loss $\\max(0, 1 - y f(\\mathbf{x}))$ from B3.4: the only difference is the 1, the wish for a safety distance.\n\n**Kernels.** The final weights are a sum of the examples that were corrected: $\\mathbf{w} = \\sum_i c_i\\, y_i\\, \\mathbf{x}_i$, where $c_i$ counts the corrections. So the score needs only dot products, and you can put in a kernel. With $(\\mathbf{x}^T\\mathbf{z} + 1)^2$, even the simple perceptron learns XOR. This idea is from 1964, long before the support vector machine.\n\n**More than two classes.** Give each class its own weights. The class with the highest score wins. After a mistake, add the example to the weights of the right class, and subtract it from those of the wrong winner. It's softmax regression (B2.6) without probabilities.\n\n**Learning from a stream.** The rule needs only one example at a time, and it doesn't have to remember any. The guarantee from part 3 holds for data that arrives without end, even if an opponent chooses the order. This is the beginning of *online learning*.\n\n**How rare is separability?** With $d$ inputs and random labels, you can typically still separate about $2d$ points, but hardly more (Cover, 1965). So with many features, even nonsense can be learned by heart.",
             "data": {"level": "advanced"}},
            {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
             "content": "**The smallest building block.** The largest networks of today have hundreds of billions of weights. But nearly all of their work consists of what you did by hand in part 1: multiply, add up, bend.\n\n**Error times input.** You've now seen this product three times: in linear regression, in logistic regression, and here. In backpropagation, it will appear in every single layer.\n\n**Language.** For a long time, the averaged perceptron was a standard tool for finding out the part of speech of each word (noun, verb, ...). It's tiny and extremely fast, and about as good as much more complicated methods of its time.\n\n**Feedback instead of rules.** Modern language models are also trained by a simple signal, \"this answer was better than that one\". The scale is different, but the thought is Rosenblatt's: don't explain the rule, only report the mistake.\n\n**A warning from history.** \"It will soon be conscious\" was written in 1958 about a machine that couldn't tell *either-or* from *both*. It's worth asking again and again: what can this system *provably* not do?"},
            {"id": "u-summary", "type": "summary", "data": {"points": [
                "A perceptron adds up weighted inputs and fires if the sum is above 0.", "Its border is a straight line. The weights turn it, and the bias moves it.", "It learns only from mistakes: add a missed example, subtract a false alarm.",
                "If the classes can be separated, it always stops, and a wide street makes it faster.", "XOR can't be solved by a single neuron, because reasons can only add up.", "Two hidden neurons move the points so that a third one can separate them.",
                "Nothing can be learned through a step function by gradient descent. So the bulb becomes a dimmer."],
                "formulas": ["z = \\mathbf{w}^T\\mathbf{x} + b", "\\mathbf{w} \\leftarrow \\mathbf{w} + (y - \\hat y)\\,\\mathbf{x}", "k \\le \\left(\\frac{R}{\\gamma}\\right)^2"]}},
        ]},
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "One correction, line by line", "data": {"code": TRACE_CODE, "trace": TRACE, "predict": [{"atStep": 2, "variable": "z", "answer": "-1"}, {"atStep": 5, "variable": "w", "answer": "[2, 0]"}, {"atStep": 7, "variable": "z", "answer": "5"}]}},
                {"id": "r-code-gates", "type": "runnable-code", "title": "Three tasks for one neuron", "data": {"code": CODE_GATES, "editable": True, "packages": [], "expectedOutput": OUT_GATES}},
                {"id": "r-code-letters", "type": "runnable-code", "title": "X or O? A neuron with 25 inputs", "data": {"code": CODE_LETTERS, "editable": True, "packages": [], "expectedOutput": OUT_LETTERS}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw", "data": {"mode": "math", "lines": ["A neuron has $\\mathbf{w} = (1, -1)$ and $b = 0$. The example $\\mathbf{x} = (2, 1)$ has the label $y = 0$.", "The score is $2 - 1 = 1$, so it fires. That's a false alarm.", "The error is $\\hat y - y = 1 - 0 = 1$, so the new weights are $(1 + 2,\\ -1 + 1) = (3, 0)$.", "The new score is $6 + 1 = 7$. In the next epoch, it will be right."],
                    "errorLine": 2, "explanation": "The error is *truth minus guess*: $0 - 1 = -1$. So the example has to be subtracted: $\\mathbf{w} = (-1, -2)$, $b = -1$. The new score is $-2 - 2 - 1 = -5$. With the wrong sign, the neuron makes the same mistake more and more strongly."}},
                {"id": "r-matching", "type": "matching", "title": "Match the neuron to its decision", "data": {
                    "left": ["$w = (1, 1)$, $b = -1.5$", "$w = (1, 1)$, $b = -0.5$", "$w = (-1, -1)$, $b = 1.5$", "$w = (1, 0)$, $b = -0.5$", "$w = (0, 0)$, $b = 1$"],
                    "right": ["Fires only if both inputs are 1", "Fires if at least one is 1", "Fires unless both are 1", "Only listens to the first input", "Always fires"], "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]], "explanation": "If you're not sure, calculate the four scores."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall", "data": {"shuffle": True, "cards": [
                    {"front": "What does a perceptron calculate?", "back": "A weighted sum plus bias, and then: above 0 or not?"}, {"front": "What does it do after a correct answer?", "back": "Nothing."},
                    {"front": "A missed example (it should have fired)?", "back": "Add it to the weights, and 1 to the bias."}, {"front": "A false alarm?", "back": "Subtract the example, and 1 from the bias."},
                    {"front": "What's an epoch?", "back": "One pass through all the training examples."}, {"front": "When does the perceptron stop for certain?", "back": "If a straight line can separate the classes."},
                    {"front": "Why can't it learn XOR?", "back": "If each reason alone is enough, both together are, too."}, {"front": "What does a hidden layer do?", "back": "It moves the points so that a straight cut is enough."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back", "data": {"prompt": "In 3–5 sentences, explain to Meena how the bulb learns, and why it can't handle the evenings with a market *and* a football match.", "minChars": 100,
                    "modelAnswer": "Each reason has a knob that says how much it counts, and the bulb goes on when the sum is large enough. If the bulb stays dark by mistake, we turn up the knobs of the reasons that were there on this evening. If it's on by mistake, we turn them down. When it's right, we don't touch anything. But the bulb can only add up reasons. If the market alone is enough and the match alone is enough, then both together are certainly enough, although on such evenings nobody can get through to us. For that, we'd need a second bulb that notices \"both at once\", and a third one that listens to the first two.",
                    "rubric": ["Knobs are only turned after a mistake, in the right direction", "The reasons are added up", "Two reasons together can't count less than one; more neurons are needed"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator", "instruction": "Let a neuron learn by hand. Three examples in this order: $(1, 2) \\to 1$, $(2, 1) \\to 0$, $(3, 0) \\to 0$. Start with $\\mathbf{w} = (0, 0)$, $b = 0$. Write down every correction until an epoch passes without a mistake. What does the border look like in the end?",
                 "solution": "**Epoch 1.** $(1, 2)$: the score is 0, silent, wrong. $\\mathbf{w} = (1, 2)$, $b = 1$. $(2, 1)$: the score is $2 + 2 + 1 = 5$, fires, wrong. $\\mathbf{w} = (-1, 1)$, $b = 0$. $(3, 0)$: the score is $-3$, silent, right.\n\n**Epoch 2.** $(1, 2)$: $-1 + 2 = 1$, fires, right. $(2, 1)$: $-2 + 1 = -1$, right. $(3, 0)$: $-3$, right. Finished.\n\nThe border is $-x_1 + x_2 = 0$, so $x_2 = x_1$. The neuron fires if the second input is larger than the first one. It has discovered this rule by itself, from only two mistakes."},
                {"id": "r-p2", "iconName": "calculator", "instruction": "Build a neuron with three inputs that fires if *at least two* of them are 1 (a majority). Give the weights and the bias. Then: which bias do you need for \"at least $m$ of $n$\"? And can a single neuron express \"exactly two of three\"?",
                 "solution": "$\\mathbf{w} = (1, 1, 1)$ and $b = -1.5$. One input: $-0.5$, silent. Two: $0.5$, fires. Three: $1.5$, fires.\n\n**In general:** all the weights are 1, and the bias is $-(m - 0.5)$. The score is then the number of ones minus $m$, plus $0.5$.\n\n**Exactly two of three:** no. It's the same problem as with XOR. From one to two ones, the score would have to rise above 0, and from two to three, it would have to fall again. But the third input has only one weight, and it can't count positively on one occasion and negatively on another. With two layers, it works: \"at least two\" AND NOT \"at least three\"."},
                {"id": "r-p3", "iconName": "calculator", "instruction": "A dataset has $R = 10$ and the safety distance $\\gamma = 0.5$. How many corrections are possible at most? You standardize the features. Now $R = 3$ and $\\gamma = 0.3$. What's the limit now? A colleague says: \"I have a million examples, so training will take for ever.\" What do you answer?",
                 "solution": "Before: $\\left(\\frac{10}{0.5}\\right)^2 = 400$. After: $\\left(\\frac{3}{0.3}\\right)^2 = 100$. What counts is the *ratio* of the two, so good scaling helps.\n\nTo the colleague: the number of *corrections* doesn't depend on the number of examples. With a million examples, 100 corrections at most still hold. However, in each epoch he has to look at all the examples, and all of this is only true if the classes can be separated at all. With real data that overlaps, the rule never stops. Then he needs the average, or logistic regression."},
                {"id": "r-p4", "iconName": "help", "instruction": "Build a network for \"(1, 0) fires, and all the others stay silent\", and one for \"equal\" (fires for (0,0) and (1,1)). For which of the two do you need a hidden layer? Give all the weights.",
                 "solution": "**Only (1, 0):** a single neuron is enough: $w = (1, -1)$, $b = -0.5$. The scores for (0,0), (0,1), (1,0), (1,1) are $-0.5, -1.5, 0.5, -0.5$ ✓. In words: \"the first one, but not the second\".\n\n**Equal:** that's the opposite of XOR, so it can't be done by one neuron either. (If one could do it, you'd only have to turn round the signs to get XOR.) With a hidden layer: the first neuron is NOR, \"none of them\", with $w = (-1, -1)$, $b = 0.5$. The second one is AND, with $w = (1, 1)$, $b = -1.5$. The output neuron is an OR: $w = (1, 1)$, $b = -0.5$. Check (0,0): NOR 1, AND 0, OR fires ✓. (0,1): 0 and 0, silent ✓. (1,1): 0 and 1, fires ✓."},
            ],
        },
        "practice": {"tabs": {
            "math": {"questions": [
                {"id": "pm-1", "type": "math-numerical", "question": "$\\mathbf{w} = (2, -1)$ and $b = 1$. What's the score for $\\mathbf{x} = (3, 4)$?", "answer": "3", "tolerance": 0.001, "hint": r"Compute the linear score $z = \mathbf{w} \cdot \mathbf{x} + b$."},
                {"id": "pm-2", "type": "math-numerical", "question": "The same neuron. Does it fire for $\\mathbf{x} = (1, 3)$? (Answer 1 for yes, 0 for no.)", "answer": "0", "tolerance": 0.001, "hint": r"Compute $z = \mathbf{w} \cdot \mathbf{x} + b$ first, then check whether $z > 0$ strictly."},
                {"id": "pm-3", "type": "math-numerical", "question": "$\\mathbf{w} = (1, 0)$. The example $(2, 5)$ should have fired, but didn't. What's the new $w_2$?", "answer": "5", "tolerance": 0.001, "hint": "Add the example."},
                {"id": "pm-4", "type": "math-numerical", "question": "$b = 3$. A false alarm is corrected. What's the new $b$?", "answer": "2", "tolerance": 0.001, "hint": "The error is $-1$."},
                {"id": "pm-5", "type": "math-numerical", "question": "By how much does the score of the example $(2, 3)$ rise when it's added to the weights and 1 to the bias?", "answer": "14", "tolerance": 0.001, "hint": r"Under $\mathbf{w}' = \mathbf{w} + \mathbf{x}$ and $b' = b + 1$, the score increases by $\|\mathbf{x}\|_2^2 + 1$."},
                {"id": "pm-6", "type": "math-numerical", "question": "All five weights of a neuron are 1. It should fire if at least four of the five inputs are 1. The score for exactly four ones should be $0.5$. What's the bias?", "answer": "-3.5", "tolerance": 0.001, "hint": r"Set the sum of the active weights plus $b$ equal to the target score and solve for $b$."},
                {"id": "pm-7", "type": "math-numerical", "question": "$R = 5$ and $\\gamma = 0.5$. How many corrections are there at most?", "answer": "100", "tolerance": 0.5, "hint": r"Apply the perceptron mistake bound: at most $(R / \gamma)^2$ updates."},
                {"id": "pm-8", "type": "math-numerical", "question": "In the XOR network from the lesson, the output neuron calculates $h_1 + h_2 - 1.5$. What's its score for the input $(1, 1)$?", "answer": "-0.5", "tolerance": 0.001, "hint": "OR says 1, and NAND says 0."},
                {"id": "pm-9", "type": "math-numerical", "question": "The border of a neuron is $3x_1 + 4x_2 - 5 = 0$. How far is the point $(3, 4)$ from it?", "answer": "4", "tolerance": 0.001, "hint": r"Signed distance from a hyperplane is $\frac{|\mathbf{w} \cdot \mathbf{x} + b|}{\|\mathbf{w}\|_2}$."},
            ]},
            "coding": {"questions": [
                {"id": "pc-1", "type": "code-completion", "instruction": "Write `neuron(weights, b, inputs)`: 1 if the weighted sum plus `b` is above 0, otherwise 0.",
                 "initialCode": "def neuron(weights, b, inputs):\n    # TODO\n    pass\n\nprint([neuron([1, 1], -1.5, x) for x in [(0, 0), (0, 1), (1, 0), (1, 1)]])",
                 "solution": "def neuron(weights, b, inputs):\n    z = sum(w * x for w, x in zip(weights, inputs)) + b\n    return 1 if z > 0 else 0\n\nprint([neuron([1, 1], -1.5, x) for x in [(0, 0), (0, 1), (1, 0), (1, 1)]])", "expected": "[0, 0, 0, 1]",
                 "tests": "assert neuron([1, 1], -1.5, (1, 1)) == 1, 'nothing is returned yet, or AND is wrong'\nassert neuron([1, 1], -1.5, (1, 0)) == 0\nassert neuron([2, 1], -2, (1, 0)) == 0, 'a score of exactly 0 is not above 0'\nassert neuron([1, 2, 3], 0, (1, 1, -1)) == 0 and neuron([1, 2, 3], 0.5, (1, 1, -1)) == 1, 'any number of inputs'", "hints": ["`sum(w * x for w, x in zip(weights, inputs))`"]},
                {"id": "pc-2", "type": "code-completion", "instruction": "Write `correct(weights, b, x, y)`: let the neuron guess, and carry out the perceptron rule for one example. Return `(weights, b)`. If the guess was right, nothing changes.",
                 "initialCode": "def correct(weights, b, x, y):\n    # TODO\n    pass\n\nprint(correct([0, -1], 0, [2, 1], 1))\nprint(correct([1, 2], -1, [3, 1], 0))",
                 "solution": "def correct(weights, b, x, y):\n    guess = 1 if sum(w * v for w, v in zip(weights, x)) + b > 0 else 0\n    error = y - guess\n    return [w + error * v for w, v in zip(weights, x)], b + error\n\nprint(correct([0, -1], 0, [2, 1], 1))\nprint(correct([1, 2], -1, [3, 1], 0))", "expected": "([2, 0], 1)\n([-2, 1], -2)",
                 "tests": "_r = correct([0, -1], 0, [2, 1], 1)\nassert _r is not None, 'nothing is returned yet'\nassert (list(_r[0]), _r[1]) == ([2, 0], 1), 'a missed example is added'\n_r = correct([1, 2], -1, [3, 1], 0)\nassert (list(_r[0]), _r[1]) == ([-2, 1], -2), 'a false alarm is subtracted'\n_r = correct([1, 2], -1, [3, 1], 1)\nassert (list(_r[0]), _r[1]) == ([1, 2], -1), 'right: change nothing'", "hints": ["`error = y - guess` is already $+1$, $-1$ or 0. So you don't need any cases."]},
                {"id": "pc-3", "type": "code-completion", "instruction": "Write `network(layers, inputs)`: `layers` is a list of layers. Each layer is a list of neurons, and each neuron is a pair `(weights, b)`. The answers of one layer are the inputs of the next one. Return the list of answers of the last layer.",
                 "initialCode": "def network(layers, inputs):\n    # TODO\n    pass\n\nxor = [[([1, 1], -0.5), ([-1, -1], 1.5)], [([1, 1], -1.5)]]\nprint([network(xor, x) for x in [(0, 0), (0, 1), (1, 0), (1, 1)]])",
                 "solution": "def network(layers, inputs):\n    for layer in layers:\n        inputs = [1 if sum(w * x for w, x in zip(weights, inputs)) + b > 0 else 0 for weights, b in layer]\n    return inputs\n\nxor = [[([1, 1], -0.5), ([-1, -1], 1.5)], [([1, 1], -1.5)]]\nprint([network(xor, x) for x in [(0, 0), (0, 1), (1, 0), (1, 1)]])", "expected": "[[0], [1], [1], [0]]",
                 "tests": "_x = [[([1, 1], -0.5), ([-1, -1], 1.5)], [([1, 1], -1.5)]]\nassert network(_x, (0, 1)) is not None, 'nothing is returned yet'\nassert [list(network(_x, c)) for c in [(0, 0), (0, 1), (1, 0), (1, 1)]] == [[0], [1], [1], [0]]\nassert list(network([[([1, 0], -0.5), ([0, 1], -0.5), ([1, 1], -1.5)]], (1, 1))) == [1, 1, 1], 'one layer with three neurons'\nassert list(network([[([-1], 0.5)], [([-1], 0.5)], [([-1], 0.5)]], (1,))) == [0], 'three layers: NOT NOT NOT'", "hints": ["Go through the layers in a loop, and replace `inputs` with the answers each time.", "All the neurons of a layer must see the same old inputs. So build the new list first."]},
            ]},
            "concept": {"questions": [
                {"id": "pcon-1", "question": "What does a negative bias mean?", "options": ["The neuron makes mistakes", "The border is curved", "Some reasons have to come together before the neuron fires", "The inputs must be negative"], "correctAnswer": 2, "explanation": "With all inputs at 0, the score is $b$, so below 0. The inputs first have to make up for it."},
                {"id": "pcon-2", "question": "You train two perceptrons on the same separable data, but in a different order. What do you get?", "options": ["Two borders without mistakes, but probably different ones", "Exactly the same border", "One of them never stops", "Two borders with different training errors"], "correctAnswer": 0, "explanation": "Both stop without a mistake, but each at the first border that it happens to reach."},
                {"id": "pcon-3", "question": "Why isn't gradient descent of any use with the step function?", "options": ["Because the gradient becomes too large", "Because the output can be negative", "Because the data must be normal", "Because the slope is 0 nearly everywhere, so no weight learns whether to go up or down"], "correctAnswer": 3, "explanation": "A tiny change of a weight nearly always changes nothing at all in the output."},
            ]},
        }},
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory", "question": "Which statements about the perceptron are true? Select all.", "options": ["Its border is a straight line or a plane", "It changes its weights after every example", "It stops for certain if the classes can be separated by a line", "It finds the widest street", "Two examples with equal scores get the same answer"], "correctAnswer": [0, 2, 4], "explanation": "It only learns from mistakes, and it stops at the first border without any."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical", "question": "$\\mathbf{w} = (1, 3)$ and $b = -4$. What's the score for $\\mathbf{x} = (2, 1)$?", "correctAnswer": "1", "tolerance": 0.001, "explanation": "$2 + 3 - 4 = 1$. It fires."},
            {"id": "q3", "type": "true-false", "dimension": "Theory", "question": "If you train a single perceptron on XOR for long enough, it will find the solution in the end.", "options": ["True", "False"], "correctAnswer": 1, "explanation": "False: there are no weights that solve it, so it runs in a circle for ever."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical", "question": "$\\mathbf{w} = (4, 1)$. The example $(1, 3)$ fired, although it shouldn't have. What's the new $w_2$?", "correctAnswer": "-2", "tolerance": 0.001, "explanation": "The error is $-1$: $1 - 3 = -2$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition", "question": "What do the two hidden neurons do in the XOR network?", "options": ["They remember the four examples", "They make the output smooth", "They correct the mistakes of the output neuron", "They move the points so that the output neuron can separate them with one straight cut"], "correctAnswer": 3, "explanation": "The two points that should fire land on the same spot."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical", "question": "A dataset has $R = 4$ and the safety distance $\\gamma = 0.5$. How many corrections does the perceptron need at most?", "correctAnswer": "64", "tolerance": 0.5, "explanation": "$\\left(\\frac{4}{0.5}\\right)^2 = 8^2 = 64$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding", "question": "This perceptron gets worse and worse. Why?", "code": "for x, y in zip(X, Y):\n    guess = int(w @ x + b > 0)\n    error = guess - y\n    w = w + error * x\n    b = b + error",
             "options": ["`guess` must be a float", "The sign of the error is wrong: it must be `y - guess`", "`b` must not be changed", "The loop must run backwards"], "correctAnswer": 1, "explanation": "Missed examples are subtracted instead of added, so each mistake becomes even stronger."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical", "question": "The mistakes per epoch are 31, 24, 27, 22, 26, 25, 23, ... and don't get any fewer. What do you conclude?", "options": ["The learning rate is too small", "It needs more epochs", "The classes can't be separated by a straight line; use the average of the weights, logistic regression, or better features", "The weights have to be set to 0 again"], "correctAnswer": 2, "explanation": "If they could be separated, the number would reach 0 at some point."},
            {"id": "q9", "type": "ordering", "dimension": "Practical", "question": "Order the steps of the perceptron rule for one example.", "items": ["Compare the guess with the truth", "Calculate the weighted sum plus bias", "Add error times input to the weights", "Fire or stay silent"], "correctAnswer": [1, 3, 0, 2], "explanation": "Sum, decide, compare, correct."},
            {"id": "q10", "type": "interview", "dimension": "Intuition", "question": "An interviewer asks: *\"What is a perceptron, what can't it do, and how do neural networks get around that?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["A weighted sum with a threshold; it learns by adding or subtracting the examples it got wrong, and is guaranteed to stop if the classes are linearly separable",
                               "It can only draw a straight border, so it can't learn XOR: if each input alone is enough, both together are too",
                               "A hidden layer transforms the inputs so that they become separable; to train it, the step is replaced with a smooth function, so that gradients can flow"], "explanation": "What it does, where it fails, and what follows from it."},
        ]},
        "apply": {
            "instruction": "**Build the first learning neuron.**\n\n1. `predict` and `fit`: the perceptron and its learning rule. Watch the mistakes per epoch for OR, AND and XOR.\n2. `fit_average`: two clouds that overlap, so the rule never stops. Compare the last weights with the average of all the weights.\n3. `two_layers` and `xor_network`: break through the wall with three neurons, whose weights you choose yourself.\n\nLook closely at the two rows of accuracies: the last weights jump up and down, depending on which example came last. The averaged ones become calm and stay there. Where have you seen this idea before? (Think of B1.3 and B4.1.)",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "A neuron that learns", "description": "Predict, and correct after each mistake.", "tests": M1_TESTS},
                {"id": "m2", "title": "Calm down", "description": "The average of all the weights.", "tests": M2_TESTS},
                {"id": "m3", "title": "Through the wall", "description": "XOR with two layers.", "tests": M3_TESTS},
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
