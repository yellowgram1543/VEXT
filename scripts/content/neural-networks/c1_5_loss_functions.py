"""
Generates C1.5 "Loss Functions" (topics as in Goodfellow Ch. 6 and Géron Ch. 10, written in our own words).

Run from the repo root:
    python3 scripts/content/neural-networks/c1_5_loss_functions.py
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
OUT = os.path.join(ROOT, "src", "content", "modules", "neural-networks", "chapters", "05-loss-functions.json")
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
r3 = lambda v: round(float(v), 3)
assert ((-2) ** 2 + 3**2 + 1**2) / 3 == 14 / 3 and (2 + 3 + 1) / 3 == 2
_cups = [10, 11, 12, 13, 54]
assert sum(_cups) / 5 == 20 and sorted(_cups)[2] == 12 and sum(abs(c - 12) for c in _cups) == 46 and sum(abs(c - 20) for c in _cups) == 68
assert [r3(-math.log(p)) for p in (0.9, 0.5, 0.1, 0.01)] == [0.105, 0.693, 2.303, 4.605]
_e = [math.exp(v) for v in (2, 1, 0)]
_p = [v / sum(_e) for v in _e]
assert [r3(v) for v in _e] == [7.389, 2.718, 1] and r3(sum(_e)) == 11.107 and [r3(v) for v in _p] == [0.665, 0.245, 0.09]
assert [round(-math.log(v), 3) for v in _p] == [0.408, 1.408, 2.408] and r3(math.log(sum(_e))) == 2.408
# yes/no product
assert abs(0.8 * 0.7 * 0.9 - 0.504) < 1e-12 and r3(-math.log(0.504)) == 0.685 and r3(-math.log(0.504) / 3) == 0.228
assert [r3(-math.log(v)) for v in (0.8, 0.7, 0.9)] == [0.223, 0.357, 0.105] and 0.5**1100 == 0.0
# slopes at a confidently wrong place: z = 5, truth 0
assert r3(sig(5)) == 0.993 and round(2 * sig(5) ** 2 * (1 - sig(5)), 4) == 0.0132 and round(sig(5) / (2 * sig(5) ** 2 * (1 - sig(5)))) == 75
assert [r3(math.log(k)) for k in (2, 3, 10)] == [0.693, 1.099, 2.303] and r3(math.log(1 + math.exp(-1))) == 0.313
# accuracy against loss
_A, _B = [0.51, 0.51, 0.51], [0.99, 0.99, 0.4]
_L = lambda P: sum(-math.log(v) for v in P) / len(P)
assert r3(_L(_A)) == 0.673 and r3(_L(_B)) == 0.312
# numbers in the exercises
assert [r3(v) for v in (math.exp(1) / (math.exp(1) + 1), -math.log(0.25))] == [0.731, 1.386] and round(-math.log(0.02), 2) == 3.91 and round(-math.log(0.2), 2) == 1.61
_q = [math.exp(v) for v in (1, 3, 0)]
assert [r3(v / sum(_q)) for v in _q] == [0.114, 0.844, 0.042] and r3(-math.log(_q[0] / sum(_q))) == 2.17
assert [r3(v) for v in (0.9 * -math.log(0.9) + 2 * 0.05 * -math.log(0.05),)] == [0.394]

# one neuron that is wrong at the start: how many steps until p < 0.1?
RACE = []
for _z in (0, 2, 4, 6, 8):
    row = [str(_z), f"{sig(_z):.4f}"]
    for kind in ("ce", "mse"):
        z, n = float(_z), 0
        while sig(z) > 0.1:
            p, n = sig(z), n + 1
            z -= 0.5 * (p if kind == "ce" else 2 * p * p * (1 - p))
        row.append(f"{n:,}")
    RACE.append(row)
print("race", RACE)
assert RACE[0][2:] == ["20", "71"] and RACE[4][2:] == ["38", "3,081"]

# handwritten digits, one hidden layer with 32 ReLU neurons, softmax, rate 0.1, batches of 32: accuracy on new images, mean of 5 starts
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
_X, _y = load_digits(return_X_y=True)
_a, _b, _c, _d = train_test_split(_X / 16, _y, test_size=0.4, random_state=0, stratify=_y)


def _digits(kind, seed, epochs=(1, 5, 20, 50)):
    r = np.random.default_rng(seed)
    W1, W2, b1, b2, out = r.normal(size=(32, 64)) * (2 / 64) ** 0.5, r.normal(size=(10, 32)) / 32**0.5, np.zeros(32), np.zeros(10), []
    for e in range(1, max(epochs) + 1):
        o = r.permutation(len(_a))
        for i in range(0, len(_a), 32):
            x, t = _a[o[i:i + 32]], np.eye(10)[_c[o[i:i + 32]]]
            z = x @ W1.T + b1
            h = np.maximum(0, z)
            S = h @ W2.T + b2
            P = np.exp(S - S.max(1, keepdims=True))
            P /= P.sum(1, keepdims=True)
            G = P - t
            if kind == "mse":
                G = P * (2 * G - (2 * G * P).sum(1, keepdims=True))
            G = G / len(x)
            B = (G @ W2) * (z > 0)
            W2, b2, W1, b1 = W2 - 0.1 * G.T @ h, b2 - 0.1 * G.sum(0), W1 - 0.1 * B.T @ x, b1 - 0.1 * B.sum(0)
        if e in epochs:
            out.append(100 * np.mean((np.maximum(0, _b @ W1.T + b1) @ W2.T + b2).argmax(1) == _d))
    return out


DIGITS = [[name] + [f"{v:.0f}%" for v in np.mean([_digits(k, s) for s in range(5)], 0)] for name, k in (("Cross-entropy", "ce"), ("Squared error", "mse"))]
print("digits", DIGITS)
assert DIGITS == [["Cross-entropy", "54%", "91%", "96%", "97%"], ["Squared error", "20%", "53%", "93%", "96%"]]

TRACE_CODE = """import math
scores = [2, 1, 0]
powers = [math.exp(s) for s in scores]
total = sum(powers)
p = [round(q / total, 3) for q in powers]
truth = 0
loss = round(-math.log(powers[truth] / total), 3)
slope = round(p[truth] - 1, 3)"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {x: (list(q) if isinstance(q, list) else q) for x, q in ns.items() if x != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
for _s in TRACE:
    _s["vars"].pop("math", None)
    for _k, _v in list(_s["vars"].items()):
        if isinstance(_v, float): _s["vars"][_k] = round(_v, 3)
        if isinstance(_v, list): _s["vars"][_k] = [round(q, 3) for q in _v]
assert TRACE[6]["vars"]["loss"] == 0.408 and TRACE[7]["vars"]["slope"] == -0.335
for step, note in zip(TRACE, ["We need the exponential function and the logarithm.", "The three scores from the last layer.", "Everything becomes positive.", "The sum: about 11.1.", "Divide: three probabilities with the sum 1.", "The right class is number 0.", "Its surprise: this is the loss.", "p - 1: the score of the right class should still rise."]):
    step["note"] = note

CODE_RACE = """import math
sigmoid = lambda z: 1 / (1 + math.exp(-z))

def steps_needed(z, slope, rate=0.5):          # the truth is 0. When is p below 0.1?
    n = 0
    while sigmoid(z) > 0.1:
        z -= rate * slope(sigmoid(z))
        n += 1
    return n

cross_entropy = lambda p: p                    # slope of -ln(1 - p) with respect to the score
squared_error = lambda p: 2 * p * p * (1 - p)  # slope of p^2 with respect to the score

print('start   p at the start   cross-entropy   squared error')
for z in (0, 2, 4, 6, 8):
    print(f'{z:>5}   {sigmoid(z):>14.4f}   {steps_needed(z, cross_entropy):>13}   {steps_needed(z, squared_error):>13}')"""

CODE_OUTLIER = """cups = [10, 11, 12, 13, 54]                    # one typing error: 54 instead of 14

def best_guess(loss):                          # try all the guesses from 0.0 to 60.0
    return min((sum(loss(g / 10 - c) for c in cups), g / 10) for g in range(601))[1]

def huber(e, d=2):
    return e * e / 2 if abs(e) <= d else d * (abs(e) - d / 2)

print('squared error :', best_guess(lambda e: e * e))
print('absolute error:', best_guess(abs))
print('huber         :', best_guess(huber))
cups[-1] = 14
print('and without the typing error:', best_guess(lambda e: e * e), best_guess(abs), best_guess(huber))"""

CODE_STABLE = """import math

def naive(scores, right):
    powers = [math.exp(s) for s in scores]
    return -math.log(powers[right] / sum(powers))

def careful(scores, right):
    top = max(scores)                                             # 1. subtract the largest score
    log_sum = top + math.log(sum(math.exp(s - top) for s in scores))
    return log_sum - scores[right]                                # 2. never calculate the log of a tiny p

for scores, right in [([2, 1, 0], 0), ([1000, 999, 0], 0), ([0, 800], 0)]:
    print(scores, 'right class', right)
    for f in (naive, careful):
        try:
            print(f'   {f.__name__:<8}', round(f(scores, right), 3))
        except (OverflowError, ValueError, ZeroDivisionError) as problem:
            print(f'   {f.__name__:<8} crashes: {type(problem).__name__}')"""

OUT_RACE, OUT_OUTLIER, OUT_STABLE = run(CODE_RACE), run(CODE_OUTLIER), run(CODE_STABLE)
print(OUT_RACE, OUT_OUTLIER, OUT_STABLE, sep="\n")

APPLY_STARTER = '''import numpy as np


def log_softmax(S):
    # TODO: S holds one row of scores per example. Return the LOGARITHMS of the probabilities, in the same shape.
    # Careful: subtract the largest score of each row first. Then: scores - log(sum of e^scores)
    pass


def cross_entropy(S, y):
    # TODO: y holds the number of the right class for each example.
    # Pick the right log-probability in every row. Mean over all the examples, with a minus.
    pass


def cross_entropy_slope(S, y):
    # TODO: the slope of the mean loss with respect to every score: (p - y as 0/1) / number of examples
    pass


def bce_with_scores(s, y):
    # TODO: yes/no with raw scores: mean of  max(s, 0) - s * y + log(1 + e^(-|s|))
    pass


def huber(prediction, y, d=1.0):
    # TODO: with e = prediction - y: e^2 / 2 if |e| <= d, otherwise d * (|e| - d / 2). Mean.
    pass


def numeric_slopes(f, S, h=1e-5):
    # given: feels the slope for every single number in S
    G = np.zeros_like(S, dtype=float)
    for i in np.ndindex(*S.shape):
        up, down = S.astype(float).copy(), S.astype(float).copy()
        up[i] += h
        down[i] -= h
        G[i] = (f(up) - f(down)) / (2 * h)
    return G


S, y = np.array([[2.0, 1.0, 0.0], [1000.0, 999.0, 0.0]]), np.array([0, 1])
if log_softmax(S) is not None:
    print("probabilities:", np.exp(log_softmax(S)).round(3), sep="\\n")
    if cross_entropy(S, y) is not None:
        print("loss:", round(cross_entropy(S, y), 3))
        print("loss of a clueless network with 10 classes:", round(cross_entropy(np.zeros((4, 10)), np.array([3, 1, 4, 1])), 3))
        if cross_entropy_slope(S, y) is not None:
            print("slopes:", cross_entropy_slope(S, y).round(3), sep="\\n")
            print("the same as felt with tiny steps?", np.allclose(cross_entropy_slope(S, y), numeric_slopes(lambda T: cross_entropy(T, y), S), atol=1e-6))
if bce_with_scores(np.array([0.0]), np.array([1])) is not None:
    print("yes/no, score 800, truth 0:", bce_with_scores(np.array([800.0]), np.array([0])))
if huber(np.array([1.0]), np.array([0.0])) is not None:
    print("huber for the errors 0.5 and 40:", huber(np.array([0.5]), 0), huber(np.array([40.0]), 0))
'''
M1_TESTS = """import numpy as np
_S = np.array([[2.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
_l = log_softmax(_S)
assert _l is not None, 'log_softmax returns nothing yet'
assert np.shape(_l) == (2, 3) and np.allclose(_l[0], [-0.40760596, -1.40760596, -2.40760596]) and np.allclose(_l[1], -np.log(3)), 'each row on its own'
with np.errstate(over='raise', invalid='raise', divide='raise'):
    _l = log_softmax(np.array([[1000.0, 999.0], [-1000.0, -1001.0]]))
assert np.allclose(_l, [[-0.31326169, -1.31326169]] * 2)
assert np.allclose(log_softmax(np.array([[0.0, 800.0]])), [[-800, 0]]), 'do not calculate the softmax first and then its logarithm: a tiny p becomes 0'
_S0 = _S.copy(); log_softmax(_S)
assert np.array_equal(_S, _S0), 'do not change the scores you are given'
_c = cross_entropy(_S, np.array([2, 1]))
assert _c is not None, 'cross_entropy returns nothing yet'
assert np.isclose(_c, (2.40760596 + np.log(3)) / 2), 'the mean over the examples'
assert np.isclose(cross_entropy(np.array([[0.0, 800.0]]), np.array([0])), 800)"""
M2_TESTS = """import numpy as np
_S = np.array([[2.0, 1.0, 0.0], [0.5, -1.0, 3.0], [0.0, 0.0, 0.0], [1.0, 4.0, -2.0]])
_y = np.array([0, 1, 2, 1])
_g = cross_entropy_slope(_S, _y)
assert _g is not None, 'cross_entropy_slope returns nothing yet'
assert np.shape(_g) == (4, 3) and np.allclose(_g[2] * 4, [1/3, 1/3, -2/3]), 'p - y, divided by the number of examples'
assert np.allclose(_g.sum(axis=1), 0)
assert np.allclose(_g, numeric_slopes(lambda T: cross_entropy(T, _y), _S), atol=1e-7)"""
M3_TESTS = """import numpy as np
_b = bce_with_scores(np.array([0.0, 2.0, -3.0]), np.array([1, 1, 0]))
assert _b is not None, 'bce_with_scores returns nothing yet'
assert np.isclose(_b, (np.log(2) + np.log(1 + np.exp(-2)) + np.log(1 + np.exp(-3))) / 3)
with np.errstate(over='raise', invalid='raise', divide='raise'):
    assert np.isclose(bce_with_scores(np.array([800.0, -800.0]), np.array([0, 0])), 400)
assert np.isclose(bce_with_scores(np.array([1.5]), np.array([1])), cross_entropy(np.array([[0.0, 1.5]]), np.array([1]))), 'yes/no is the softmax with the scores 0 and s'
_h = huber(np.array([0.5, -3.0, 2.0]), np.array([0.0, 0.0, 0.0]))
assert _h is not None, 'huber returns nothing yet'
assert np.isclose(_h, (0.125 + 2.5 + 1.5) / 3)
assert np.isclose(huber(np.array([5.0]), np.array([1.0]), d=2.0), 6) and np.isclose(huber(np.array([1.5]), np.array([0.0]), d=2.0), 1.125)"""
_sol = open(os.path.join(HERE, "solutions", "05-loss-functions.apply.py"), encoding="utf-8").read()
for _q in (M1_TESTS, M2_TESTS, M3_TESTS):
    run(APPLY_STARTER[:APPLY_STARTER.index("S, y = np.array")] + _sol + "\n" + _q)
print(run(APPLY_STARTER[:APPLY_STARTER.index("S, y = np.array")] + _sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("S, y = np.array"):]))

chapter = {
    "id": "nn-losses",
    "slug": "05-loss-functions",
    "title": "Loss Functions",
    "glossary": [
        {"term": "loss function", "definition": "Turns the predictions and the truth into one number: how bad was it? Training makes this number smaller."},
        {"term": "mean squared error", "definition": "The average of the squared errors. The usual loss for predicting numbers."},
        {"term": "Huber loss", "definition": "Squared for small errors, and only linear for large ones, so that outliers don't dominate."},
        {"term": "cross-entropy", "definition": "The average surprise: minus the logarithm of the probability that was given to the right answer."},
        {"term": "negative log-likelihood", "definition": "Minus the logarithm of the probability that the model gives to the data. Most losses are of this kind."},
        {"term": "softmax", "definition": "Turns several scores into probabilities that add up to 1."},
        {"term": "logits", "definition": "The raw scores of the last layer, before the sigmoid or softmax."},
    ],
    "stages": {
        "understand": {"blocks": [
            {"id": "u-story", "type": "story", "title": "Two Weather Prophets",
             "content": "Rain is bad for Meena's stall: she needs the big awning, and less milk. So she asks for a forecast every evening. She has two prophets.\n\nThe helper always says it loud and clear: \"Tomorrow: *definitely* sunny! 99 percent!\" The niece is careful: \"60 percent sunny.\"\n\nOn most days, the sun shines, and both of them were right. But on Thursday, it pours. The milk goes sour, and the cushions get wet.\n\n\"You were both wrong,\" says Meena. \"So you'll both pay a fine.\"\n\n\"The same fine?\" asks the niece. \"I *said* that it might rain. He said it was practically impossible!\"\n\nMeena thinks about it, and then she makes a rule. \"The fine depends on how *surprised* you must be. If you thought something was likely and it happens, you pay almost nothing. If you thought it was impossible, you pay a lot.\"\n\nFrom that day on, the helper thinks before he says \"99 percent\".\n\nMeena's rule has a name: **cross-entropy**. Nearly every network that recognises images or writes texts learns with it."},
            {"id": "u-map", "type": "callout", "data": {"variant": "key-idea", "label": "What this chapter is about",
             "body": "A network does exactly what the loss asks of it, and nothing else. So the loss is the only place where you can tell it *what you want*. Five parts:\n\n1. **Losses for numbers:** squared, absolute, and Huber.\n2. **Losses for probabilities:** the price of surprise.\n3. **Softmax and cross-entropy:** the standard for several classes, and its beautiful slope.\n4. **Where do losses come from?** And why the wrong pair learns so slowly.\n5. **In practice:** huge scores, first aid, and which loss you take.\n\nSome of it you know from B2 (log-loss, softmax). Here, it's about what the loss does to a *network*. A good place for a break is after part 3."}},
            {"id": "u-loss", "type": "callout", "data": {"variant": "definition", "label": "Part 1: What does a loss have to be able to do?",
             "body": "A **[[loss function]]** takes a prediction and the truth, and returns *one* number. For many examples, you take the mean.\n\nTwo things matter about it:\n\n- **Its value** says how bad it is: 0 for a perfect prediction, and larger the worse it gets.\n- **Its slope** says *in which direction* the prediction should move, and *how urgently*.\n\nThe second one is easily forgotten, but it's the more important one. Gradient descent never looks at the value. The slope is the message that travels back through the network, as in C1.3. A loss with a flat place sends an empty letter from there.\n\nThat's also why nobody trains with the accuracy directly: if you turn a weight a tiny bit, the number of right answers usually stays the same. The slope is 0 nearly everywhere."}},
            {"id": "u-we-mse", "type": "worked-example", "title": "Three days, two losses",
             "data": [
                 {"label": "The errors", "content": "The network predicted 38, 53 and 31 cups. The truth was 40, 50 and 30. So the errors (prediction minus truth) are $-2$, $3$ and $1$."},
                 {"label": "Squared", "content": "The **[[mean squared error]]** (MSE): $\\frac{4 + 9 + 1}{3} = \\frac{14}{3} \\approx 4.67$."},
                 {"label": "Absolute", "content": "The mean absolute error (MAE): $\\frac{2 + 3 + 1}{3} = 2$. That's easier to read: \"two cups off on average\"."},
                 {"label": "The slopes for the second day", "content": "Squared: $2 \\cdot 3 = 6$. Absolute: $+1$. Both say \"go down\". But the squared error shouts louder the larger the mistake is, and the absolute one always speaks at the same volume."}],
             "meta": {"insight": "Close to the target, the squared error gets quiet: small error, small slope. So gradient descent brakes by itself. With the absolute error, it doesn't, and it hops back and forth around the target."}},
            {"id": "u-we-outlier", "type": "worked-example", "title": "One typing error, two opinions",
             "data": [
                 {"label": "The data", "content": "Cups on five quiet days: 10, 11, 12, 13, and **54**. The last number should have been 14."},
                 {"label": "The question", "content": "Which *single* number is the best prediction for all five days?"},
                 {"label": "With the squared error", "content": "The mean: $\\frac{100}{5} = 20$. No single quiet day ever had so many. The typing error drags the prediction towards itself."},
                 {"label": "With the absolute error", "content": "The median: $12$. The wild number counts only as \"somewhere above\"."},
                 {"label": "Check", "content": "Sum of the absolute errors at 12: $2 + 1 + 0 + 1 + 42 = 46$. At 20: $10 + 9 + 8 + 7 + 34 = 68$."}],
             "meta": {"insight": "So the choice of the loss is a statement about what you want: \"hit the *mean*\" or \"hit the *typical* value\". Neither of them is wrong. If 54 is a real festival day, the mean may even be exactly what you need for your milk order."}},
            {"id": "u-huber", "type": "callout", "data": {"variant": "definition", "label": "The compromise: Huber",
             "body": "The **[[Huber loss]]** takes the best of both. For the error $e$ and a limit $d$:\n\n$$H(e) = \\begin{cases} \\frac12 e^2 & \\text{if } |e| \\le d \\\\ d\\,(|e| - \\frac12 d) & \\text{otherwise} \\end{cases}$$\n\n- Near the target, it's a parabola: it brakes gently.\n- Far out, it's a straight line: the slope is never larger than $d$, so a single wild number can't tear the weights away.\n\nDo you remember the dead neurons from C1.3? One typing error in the data killed a quarter of the layer there. With Huber, the blow would have been much weaker."}},
            {"id": "u-viz-numbers", "type": "visualizer", "title": "Three ways to punish an error", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": -6, "max": 6, "label": "error (prediction minus truth)"}, "y": {"min": 0, "max": 12, "label": "loss"},
                "params": [{"name": "d", "min": 0.2, "max": 5, "step": 0.1, "value": 1.5, "label": "limit of Huber"}, {"name": "q", "min": -6, "max": 6, "step": 0.1, "value": 4, "label": "an error"}],
                "functions": [{"expr": "x^2/2", "label": "half the squared error", "color": BLUE}, {"expr": "abs(x)", "label": "absolute error", "color": GREY, "dashed": True},
                              {"expr": "d*(sqrt(1 + (x/d)^2) - 1)*d", "label": "smooth Huber", "color": PURPLE}],
                "points": [{"x": "q", "y": "q^2/2", "label": "squared", "color": BLUE}, {"x": "q", "y": "d*d*(sqrt(1 + (q/d)^2) - 1)", "label": "Huber", "color": PURPLE}],
                "instructions": "Move the error outwards. The blue point flies out of the picture, and the purple one climbs calmly. Then change the limit: with a large one, Huber is practically the squared error, and with a small one, it has nearly the shape of the absolute error (only flatter). (The picture shows a slightly rounded version of Huber, which is also used in practice.)"}}},
            {"id": "u-surprise", "type": "callout", "data": {"variant": "definition", "label": "Part 2: The price of surprise",
             "body": "Now the network doesn't predict a number, but a probability. Meena's rule was: pay for your *surprise*. In mathematics (A5.11):\n\n$$\\text{surprise} = -\\ln(p),$$\n\nwhere $p$ is the probability that you gave to *what really happened*.\n\n- $p = 1$: \"I knew it.\" $-\\ln 1 = 0$. No fine.\n- $p$ near 0: \"Impossible!\" The fine grows without limit.\n\nThe mean over all the examples is the **[[cross-entropy]]**. For yes/no questions, it's also called *log-loss* or *binary cross-entropy*:\n\n$$L = -\\big(y\\ln p + (1 - y)\\ln(1 - p)\\big).$$\n\nThis looks complicated, but one half is always 0. For $y = 1$, only $-\\ln p$ is left, and for $y = 0$, only $-\\ln(1 - p)$. So it's just a switch that picks out the right probability."}},
            {"id": "u-we-surprise", "type": "worked-example", "title": "The fines for a rainy Thursday",
             "data": [
                 {"label": "The niece", "content": "She said 60% sun, so 40% rain. It rained: $-\\ln 0.4 \\approx 0.92$."},
                 {"label": "The helper", "content": "99% sun, so only 1% rain. $-\\ln 0.01 \\approx 4.61$. Five times as much."},
                 {"label": "On a sunny day", "content": "The niece: $-\\ln 0.6 \\approx 0.51$. The helper: $-\\ln 0.99 \\approx 0.01$. Now he's better off!"},
                 {"label": "Some values to remember", "content": "$0.9 \\to 0.105$. $0.5 \\to 0.693$. $0.1 \\to 2.303$. $0.01 \\to 4.605$. Each further factor of 10 costs another $2.303$."},
                 {"label": "Who wins in the long run?", "content": "The one whose percentages are *honest*. If it rains on one of 10 days, the smallest average fine goes to the person who always says 90% sun, not 99% and not 60%."}],
             "meta": {"insight": "That's a remarkable property: with this loss, lying never pays off, and neither does exaggerating. That's why a network can learn sensible probabilities, although we only ever tell it \"yes\" or \"no\"."}},
            {"id": "u-viz-surprise", "type": "visualizer", "title": "Surprise against the squared error", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": 0.005, "max": 1, "label": "probability given to the right answer"}, "y": {"min": 0, "max": 5, "label": "fine"},
                "params": [{"name": "q", "min": 0.01, "max": 1, "step": 0.01, "value": 0.4, "label": "your probability"}],
                "functions": [{"expr": "0 - log(x)", "label": "cross-entropy: -ln(p)", "color": PURPLE}, {"expr": "(1 - x)^2", "label": "squared error: (1 - p)^2", "color": BLUE, "dashed": True}],
                "points": [{"x": "q", "y": "0 - log(q)", "label": "surprise", "color": PURPLE}, {"x": "q", "y": "(1 - q)^2", "label": "squared", "color": BLUE}],
                "instructions": "Go from $0.4$ to the left. The squared error can never be more than 1: whether you say 5% or 1% makes hardly any difference to it. For the cross-entropy, it's a huge one. On the right, near 1, both are small."}}},
            {"id": "u-softmax", "type": "callout", "data": {"variant": "definition", "label": "Part 3: Several classes: softmax and cross-entropy",
             "body": "Is the picture a cup, a glass, or a plate? The last layer has one neuron per class and gives raw scores $s_1, s_2, s_3$, also called **[[logits]]**. **[[Softmax]]** turns them into probabilities (B2.6):\n\n$$p_k = \\frac{e^{s_k}}{\\sum_j e^{s_j}}.$$\n\nFirst everything becomes positive, and then it's divided by the sum. After that, there's only *one* number that counts, the probability of the right class $c$:\n\n$$L = -\\ln p_c.$$\n\nThe other probabilities don't occur in the formula. They still matter: they all add up to 1, so whatever goes to the wrong classes is missing from the right one.\n\nOne more useful property: if you add the same number to *all* the scores, nothing changes. Only the differences count."}},
            {"id": "u-we-softmax", "type": "worked-example", "title": "One picture, calculated completely",
             "data": [
                 {"label": "Scores", "content": "Cup 2, glass 1, plate 0. It really is a cup."},
                 {"label": "Powers", "content": "$e^2 \\approx 7.389$, $e^1 \\approx 2.718$, $e^0 = 1$. The sum is $11.107$."},
                 {"label": "Probabilities", "content": "$0.665$, $0.245$, $0.090$."},
                 {"label": "The loss", "content": "$-\\ln 0.665 \\approx 0.408$."},
                 {"label": "And if it had been a plate?", "content": "$-\\ln 0.090 \\approx 2.408$. Notice: exactly 2 more. The score of the plate is 2 lower than that of the cup."}],
             "meta": {"insight": "This is no coincidence: $-\\ln p_c = \\ln\\big(\\sum_j e^{s_j}\\big) - s_c$. So the loss is a kind of \"largest score\" minus \"score of the right class\". That's its simplest reading: *how far is the right one behind the best one?*"}},
            {"id": "u-gradient", "type": "callout", "data": {"variant": "theorem", "label": "The most beautiful slope in deep learning",
             "body": "How should the scores change? The slope of the loss with respect to each score is\n\n$$\\frac{\\partial L}{\\partial s_k} = p_k - y_k,$$\n\nwhere $y_k$ is 1 for the right class and 0 for all the others.\n\n*What you said, minus what was right.* No powers, no logarithms, no flat places. It's the same form as with the perceptron, with linear regression, and with logistic regression.\n\n- For the right class: $p_c - 1$, so negative: this score should rise.\n- For the others: $p_k$, so positive: these should fall, each one according to how much probability it has taken.",
             "proof": "Write $L = \\ln\\big(\\sum_j e^{s_j}\\big) - s_c$. The slope of the first part with respect to $s_k$ is $\\frac{e^{s_k}}{\\sum_j e^{s_j}} = p_k$ (the chain rule for the logarithm). The slope of $-s_c$ is $-1$ for $k = c$, and 0 otherwise. Together: $p_k - y_k$. The logarithm in the loss has cancelled the exponential function in the softmax. That's why these two belong together."}},
            {"id": "u-we-slope", "type": "worked-example", "title": "What do the three scores hear?",
             "data": [
                 {"label": "Our picture", "content": "$p = (0.665,\\ 0.245,\\ 0.090)$, and the truth is $(1, 0, 0)$."},
                 {"label": "Subtract", "content": "$(-0.335,\\ 0.245,\\ 0.090)$."},
                 {"label": "Read it", "content": "The cup should rise by a good deal. The glass should fall, because it was the strongest competitor. The plate only a little."},
                 {"label": "Check", "content": "The sum is 0. What one class gains, the others lose together."},
                 {"label": "One step with the rate 1", "content": "New scores: $2.335$, $0.755$, $-0.090$. The cup now has about 77% instead of 66%."}],
             "meta": {"insight": "If the network is already right with 99%, the slope is only $-0.01$: \"fine, leave it\". If it's completely wrong, it's nearly $-1$. The message is always as loud as the mistake is large, and never louder than 1."}},
            {"id": "u-viz-softmax", "type": "visualizer", "title": "Raise the right score", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": -6, "max": 8, "label": "score of the right class"}, "y": {"min": -1.2, "max": 6, "label": "probability / loss / slope"},
                "params": [{"name": "b", "min": -3, "max": 5, "step": 0.1, "value": 1, "label": "score of the second class"}, {"name": "c", "min": -3, "max": 5, "step": 0.1, "value": 0, "label": "score of the third class"}, {"name": "s", "min": -6, "max": 8, "step": 0.1, "value": 2, "label": "score of the right class"}],
                "functions": [{"expr": "log(exp(x) + exp(b) + exp(c)) - x", "label": "loss", "color": PURPLE}, {"expr": "exp(x)/(exp(x) + exp(b) + exp(c))", "label": "probability of the right class", "color": BLUE}, {"expr": "exp(x)/(exp(x) + exp(b) + exp(c)) - 1", "label": "slope of the loss (p - 1)", "color": ORANGE, "dashed": True}],
                "points": [{"x": "s", "y": "log(exp(s) + exp(b) + exp(c)) - s", "label": "loss", "color": PURPLE}, {"x": "s", "y": "exp(s)/(exp(s) + exp(b) + exp(c))", "label": "p", "color": BLUE}],
                "instructions": "Look at the purple curve on the far left: it's a straight ramp with the slope $-1$. However wrong the network is, the ramp never gets flat. On the right, it runs out gently. Now raise the score of the second class: everything moves to the right, because only the *difference* counts."}}},
            {"id": "u-qc-slope", "type": "quick-check", "data": {"question": "A network says: cat $0.7$, dog $0.2$, horse $0.1$. It's a cat. What's the slope of the loss with respect to the score of the *dog*?", "format": "numeric", "answer": "0.2", "tolerance": 0.001,
             "explanation": "$p - y = 0.2 - 0 = 0.2$. Positive: this score should fall. For the cat, it's $0.7 - 1 = -0.3$."}},
            {"id": "u-nll", "type": "callout", "data": {"variant": "key-idea", "label": "Part 4: Where do all these losses come from?",
             "body": "Squares, logarithms, absolute values: is this just a collection of ideas? No. Behind it, there's a *single* principle (B1.4): choose the model under which the data you've seen is as **probable** as possible.\n\nThe probability of many independent examples is a product. Products of small numbers are awkward, so you take the logarithm, and the product becomes a sum. And because we like to go downhill, we put a minus in front of it: the **[[negative log-likelihood]]**.\n\n$$-\\ln(p_1 \\cdot p_2 \\cdot p_3) = -\\ln p_1 - \\ln p_2 - \\ln p_3$$\n\nWhich loss comes out depends only on *what you assume about the data*."}},
            {"id": "u-we-likelihood", "type": "worked-example", "title": "From a product to a loss",
             "data": [
                 {"label": "Three pictures", "content": "The network gives the right classes the probabilities $0.8$, $0.7$ and $0.9$."},
                 {"label": "All three together", "content": "$0.8 \\cdot 0.7 \\cdot 0.9 = 0.504$. That's the likelihood."},
                 {"label": "With logarithms", "content": "$0.223 + 0.357 + 0.105 = 0.685$. And $-\\ln 0.504 \\approx 0.685$ ✓."},
                 {"label": "The mean", "content": "$\\frac{0.685}{3} \\approx 0.228$: precisely the cross-entropy."},
                 {"label": "Why not simply the product?", "content": "With 1,100 examples and $p = 0.5$ each, the computer already calculates $0.5^{1100} = 0$. The number is too small for it. The sum of the logarithms is a harmless $762$."}],
             "meta": {"insight": "Making the cross-entropy small and making the data probable are *the same thing*. A loss of $0.228$ also means: typically, the right class got $e^{-0.228} \\approx 80\\%$."}},
            {"id": "u-we-gauss", "type": "worked-example", "title": "And where does the squared error come from?",
             "data": [
                 {"label": "The assumption", "content": "The true number of cups scatters around the prediction $\\hat y$ like a bell curve (A5.7), always with the same width $\\sigma$."},
                 {"label": "Its height at the truth", "content": "$p(y) = \\frac{1}{\\sigma\\sqrt{2\\pi}}\\; e^{-\\frac{(y - \\hat y)^2}{2\\sigma^2}}$."},
                 {"label": "Take minus the logarithm", "content": "$\\frac{(y - \\hat y)^2}{2\\sigma^2} + \\text{something that doesn't depend on } \\hat y$."},
                 {"label": "What's left?", "content": "The squared error! The logarithm has brought the square down from the exponent."},
                 {"label": "With another assumption", "content": "A curve with a sharp point and thicker ends (the *Laplace distribution*, $e^{-|e|/b}$) gives the absolute error instead. It says: \"large errors do happen now and then.\""}],
             "meta": {"insight": "So using the squared error means believing in the bell curve. It thinks that an outlier is practically impossible, so when one comes, it moves heaven and earth to explain it."}},
            {"id": "u-viz-gauss", "type": "visualizer", "title": "Slide the bell over the truth", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": 0, "max": 10, "label": "number of cups (in tens)"}, "y": {"min": 0, "max": 1.4, "label": "density"},
                "params": [{"name": "m", "min": 0, "max": 10, "step": 0.1, "value": 3, "label": "prediction of the network"}, {"name": "w", "min": 0.3, "max": 3, "step": 0.1, "value": 1, "label": "width of the bell"}],
                "functions": [{"expr": "exp(0 - (x - m)^2/(2*w^2))/(w*2.5066)", "label": "what the model thinks is likely", "color": PURPLE}],
                "points": [{"x": "5", "y": "exp(0 - (5 - m)^2/(2*w^2))/(w*2.5066)", "label": "the truth: 5", "color": ORANGE}],
                "instructions": "The higher the orange point, the smaller the loss. Slide the prediction to 5: that's the best place, whatever the width is. Then put the prediction on 3, and change the width. The best one is 2, exactly as large as the error! Some networks also predict this width: they say how unsure they are."}}},
            {"id": "u-table-nll", "type": "comparison", "title": "One principle, four losses", "data": {"headers": ["What are you predicting?", "Assumption", "Last layer", "Loss"], "items": [
                ["a number", "bell curve around the prediction", "no bend", "squared error"], ["a number, with outliers", "a peak with thick ends", "no bend", "absolute error (or Huber)"], ["yes or no", "a coin with the probability p", "sigmoid", "binary cross-entropy"], ["one of K classes", "a die with K probabilities", "softmax", "cross-entropy"]]}},
            {"id": "u-prediction-slow", "type": "prediction-prompt", "content": "A sigmoid neuron is absolutely sure of itself, and wrong: it says $0.9997$, and the truth is 0. You train it once with the cross-entropy, and once with the squared error, with the same learning rate. Which one corrects the mistake faster?",
             "data": {"options": ["Both take the same time", "The squared error, because it squares the mistake", "The cross-entropy, a little", "The cross-entropy, by far: about 80 times faster"], "answer": "The cross-entropy, by far: about 80 times faster.", "explanation": "38 steps against 3,081. The squared error has to go through the flat end of the sigmoid, and there, its slope is practically 0."}},
            {"id": "u-we-wrong", "type": "worked-example", "title": "Why is it so slow?",
             "data": [
                 {"label": "The situation", "content": "One sigmoid neuron with the score $s = 5$, so $p \\approx 0.993$. The truth is $0$."},
                 {"label": "Squared error", "content": "$L = p^2$. The chain rule: $2p \\cdot p(1 - p)$. The last part is the slope of the sigmoid: $0.0066$."},
                 {"label": "The number", "content": "$2 \\cdot 0.993 \\cdot 0.0066 \\approx 0.0132$."},
                 {"label": "Cross-entropy", "content": "$L = -\\ln(1 - p)$. The slope with respect to the score is simply $p - 0 = 0.993$."},
                 {"label": "The comparison", "content": "The message is 75 times as strong, for exactly the same mistake."}],
             "meta": {"insight": "The sigmoid has a flat end, and the logarithm has a steep one, and they cancel out exactly. With the squared error, the more wrong the neuron is, the *less* it hears. That's as if Meena whispered whenever something terrible happened."}},
            {"id": "u-viz-slopes", "type": "visualizer", "title": "How loud is the message?", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": -8, "max": 8, "label": "score (the truth is 0)"}, "y": {"min": 0, "max": 1.1, "label": "strength of the message"},
                "params": [{"name": "s", "min": -8, "max": 8, "step": 0.1, "value": 5, "label": "your score"}],
                "functions": [{"expr": "1/(1 + exp(0 - x))", "label": "cross-entropy: p", "color": PURPLE}, {"expr": "2*(1/(1 + exp(0 - x)))^2*(1 - 1/(1 + exp(0 - x)))", "label": "squared error: 2p · p(1 - p)", "color": BLUE}],
                "points": [{"x": "s", "y": "1/(1 + exp(0 - s))", "label": "cross-entropy", "color": PURPLE}, {"x": "s", "y": "2*(1/(1 + exp(0 - s)))^2*(1 - 1/(1 + exp(0 - s)))", "label": "squared", "color": BLUE}],
                "instructions": "The right side is the wrong one: here, the neuron says \"yes\", although \"no\" would be right. The purple message gets louder up to 1. The blue one is loudest near $0.7$, and then it falls silent. Every neuron that stands far out on the right is stuck there with the squared error."}}},
            {"id": "u-table-digits", "type": "comparison", "title": "A real network: handwritten digits, accuracy on new images", "data": {"headers": ["Loss", "after 1 epoch", "5 epochs", "20 epochs", "50 epochs"], "items": DIGITS}},
            {"id": "u-we-digits", "type": "worked-example", "title": "Read this table fairly",
             "data": [
                 {"label": "At the beginning", "content": "After five epochs: 91% against 53%. With the cross-entropy, the network has nearly finished, and the other one is only halfway there."},
                 {"label": "At the end", "content": "97% against 96%. So the squared error isn't *wrong*. It arrives as well, only later."},
                 {"label": "Would a larger learning rate help?", "content": "Partly, yes: it makes the quiet messages louder. But then the loud ones may get *too* loud."},
                 {"label": "So why do people care?", "content": "This network trains in seconds. With a model that takes three weeks, \"it arrives later\" is a very expensive sentence."}],
             "meta": {"insight": "Be suspicious of absolute statements such as \"with the squared error, classification doesn't work\". It does. The cross-entropy is just the better-fitting tool, and you get it for free."}},
            {"id": "u-stable", "type": "callout", "data": {"variant": "warning", "label": "Part 5: When the numbers get too large",
             "body": "On paper, softmax is harmless. On the computer, it isn't:\n\n- $e^{1000}$ is larger than anything the computer can store. The result is `inf`, and `inf / inf` gives `nan` (not a number).\n- If $p$ gets so tiny that it's rounded to 0, then $-\\ln 0$ is infinite.\n\nOne single `nan` spreads into all the weights in one step, and the network is destroyed. The rescue has two parts:\n\n1. **Subtract the largest score** from all the others. That doesn't change the probabilities (only the differences count!), and now the largest power is $e^0 = 1$.\n2. **Never calculate $p$ first and then its logarithm.** Calculate directly: $\\;L = \\ln\\big(\\sum_j e^{s_j - m}\\big) + m - s_c$, where $m$ is the largest score.\n\nThat's why libraries want the raw *scores* from you, and not the probabilities."}},
            {"id": "u-we-stable", "type": "worked-example", "title": "Scores of 1000 and 999",
             "data": [
                 {"label": "The naive way", "content": "$e^{1000}$: overflow. The program crashes or gives `nan`."},
                 {"label": "Subtract the maximum", "content": "$1000 - 1000 = 0$, and $999 - 1000 = -1$."},
                 {"label": "Sum of the powers", "content": "$e^0 + e^{-1} \\approx 1.368$. Its logarithm is $0.313$."},
                 {"label": "The loss for the first class", "content": "$0.313 + 1000 - 1000 = 0.313$."},
                 {"label": "For the second class", "content": "$0.313 + 1000 - 999 = 1.313$. Exactly 1 more, as you'd expect."}],
             "meta": {"insight": "This trick is called *log-sum-exp*. You'll meet it again and again: in mixtures (B5.2), in language models, everywhere where probabilities are multiplied."}},
            {"id": "u-we-firstaid", "type": "worked-example", "title": "Three checks that cost ten seconds",
             "data": [
                 {"label": "The loss at the very start", "content": "A new network knows nothing, so it gives each of the $K$ classes about $\\frac1K$. The loss should be about $\\ln K$: $0.69$ for two classes, $2.30$ for ten."},
                 {"label": "If it's much larger", "content": "For example 15 instead of $2.3$: then the network is already *sure of itself* before it has seen anything. The starting weights are too large, or the inputs aren't scaled."},
                 {"label": "Can it memorize ten examples?", "content": "Take only ten examples and train. The loss must go nearly to 0. If it doesn't, there's a mistake in the code."},
                 {"label": "Turn the loss back into a probability", "content": "A loss of $0.105$ means: typically, the right class gets $e^{-0.105} \\approx 90\\%$. With $2.303$, it's 10%."}],
             "meta": {"insight": "These three checks find a large part of all the mistakes in networks. Do them before you start a long training run, and not after it."}},
            {"id": "u-counter", "type": "counterexample", "title": "Better loss, worse accuracy?",
             "meta": {"misconception": "If the loss gets smaller, the accuracy gets better. After all, they measure the same thing.",
                      "correction": "Take three yes/no questions. Model A gives the right answers 51% each time. All three are correct, so its accuracy is 100%, and its loss is 0.673. Model B gives 99%, 99% and 40%. One of them is wrong, so its accuracy is only 67%. But its loss is 0.312, less than half! Accuracy only asks which side of the line you're on. The loss asks how sure you were. So always look at both, and don't be alarmed if they move in different directions for a while."}},
            {"id": "u-choose", "type": "callout", "data": {"variant": "key-idea", "label": "Which loss do I take?",
             "body": "- **A number:** squared error. With outliers that you don't trust: Huber.\n- **Yes or no:** binary cross-entropy on the raw score.\n- **Exactly one of several classes:** softmax + cross-entropy.\n- **Several things can be true at once** (\"cup\" *and* \"spoon\"): one sigmoid per label, and binary cross-entropy for each one. No softmax! With it, the labels would take probability away from each other.\n- **Rare classes:** cross-entropy with a weight per class (B6.4).\n- **Too much and too little cost differently:** punish the two directions differently. If a cup too few costs three times as much as one too many, the network learns to aim a bit higher.\n\nThe last one is the most important idea: the loss should be as close as possible to what a mistake *really* costs you."}},
            {"id": "u-fill", "type": "fill-step", "title": "Your turn: one picture, from the scores to the slope", "data": {"steps": [
                {"content": "Two classes with the scores $1$ and $0$. The *second* class is right. (Use $e^1 \\approx 2.718$.)"},
                {"blank": True, "prompt": "The sum of the powers is $\\;?$ (3 decimals)", "format": "numeric", "answer": "3.718"},
                {"blank": True, "prompt": "The probability of the right class is $\\;?$ (3 decimals)", "format": "numeric", "answer": "0.269"},
                {"blank": True, "prompt": "The loss is $-\\ln$ of this, so $\\;?$ (2 decimals)", "format": "numeric", "answer": "1.31"},
                {"blank": True, "prompt": "The slope for the *first* score is $\\;?$ (3 decimals)", "format": "numeric", "answer": "0.731"}], "explanation": "$\\frac{1}{3.718} \\approx 0.269$, and $-\\ln 0.269 \\approx 1.31$. For the first class, $p - y = 0.731 - 0$: it should fall. It's the same pair as 1000 and 999, only without the large numbers."}},
            {"id": "u-table", "type": "comparison", "title": "Everything at a glance", "data": {"headers": ["Loss", "One example", "Slope", "Remember"], "items": [
                ["Squared error", "error²", "2 · error", "aims at the mean, hates outliers"], ["Absolute error", "|error|", "+1 or −1", "aims at the median"], ["Huber", "squared, then straight", "at most d", "the calm compromise"], ["Binary cross-entropy", "−ln p or −ln(1 − p)", "p − y (for the score)", "with the sigmoid"], ["Cross-entropy", "−ln p of the right class", "p − y (for each score)", "with softmax"]]}},
            {"id": "u-pitfall-twice", "type": "pitfall", "meta": {"misconception": "I put a softmax at the end of my network, and then I use PyTorch's `CrossEntropyLoss`. Better safe than sorry.",
                "correction": "This loss already contains the softmax. So yours is applied twice. The second one gets numbers between 0 and 1 instead of scores. With ten classes, even a perfect network can't get more than about 23% then, so the loss never falls below 1.46, and the messages are weak. The rule is: during training, give raw scores to the loss. You only need the softmax yourself when you want to *show* probabilities to somebody."}},
            {"id": "u-pitfall-compare", "type": "pitfall", "meta": {"misconception": "My model has a loss of 0.3, and my colleague's has 4.7. So mine is better.",
                "correction": "Only if both use the same loss on the same data! A squared error of 4.7 cups is excellent if you sell 500 a day. It even depends on the unit: in \"tens of cups\", the same error would be 0.047. Compare the loss only within one project. For everybody else, give a number that means something: \"on average, we're 2 cups off\" or \"96% of the pictures are right\"."}},
            {"id": "u-deeper", "type": "go-deeper", "title": "Label smoothing, focal loss, and the loss of a language model",
             "content": "**Being sure for ever?** Softmax never quite reaches 1. So the cross-entropy keeps pulling the scores apart, even when everything is right already. The network becomes *too sure of itself* (B2.5: calibration). With **label smoothing**, you therefore ask for $0.9$ instead of 1, for example, and spread the rest over the other classes. Then the scores have a sensible finite goal. But the smallest possible loss is no longer 0: with $0.9, 0.05, 0.05$, it's $0.394$, the entropy of the targets.\n\n**Focal loss.** If 99% of the examples are easy, their many small losses can drown out the few difficult ones. The factor $(1 - p)^2$ in front of $-\\ln p$ makes the easy ones quieter: at $p = 0.9$ by a hundredth, at $p = 0.1$ hardly at all. It was invented for finding objects in images, where nearly everything is background.\n\n**Language models.** They use precisely the loss of this chapter: \"What's the next word?\", with tens of thousands of classes. The loss is often given as *perplexity*, $e^{L}$. A perplexity of 10 means: the model is as unsure as if it had to choose between 10 equally likely words.\n\n**The distance between distributions.** The cross-entropy is $H(q, p) = H(q) + D_{KL}(q \\,\\|\\, p)$ (A5.11). The first part belongs to the data, and no model can change it. So training makes the KL divergence smaller. This view is needed if the targets are probabilities themselves, for example when a small network learns from a large one (*distillation*).\n\n**Predicting quantiles.** The *pinball loss* costs $q \\cdot e$ if you were too low by $e$, and $(1 - q) \\cdot e$ if you were too high. With $q = 0.75$, too few cost three times as much as too many, and the best prediction is the 75% quantile.\n\n**Is the loss surface convex?** For a single neuron with cross-entropy, yes (B2.5). With hidden layers, no more, whichever loss you take. How one still gets down is the topic of the next chapters.",
             "data": {"level": "advanced"}},
            {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
             "content": "**You get what you ask for.** A delivery service trained its forecast with the squared error. It predicted the *mean* delivery time, so a good part of the customers got their food later than announced, and were angry. After changing to the pinball loss with 90%, the app announced longer times, and the complaints went down. The network was the same. Only the question was different. (This example is made up, but the effect is real.)\n\n**Recommendations.** If you only train on clicks, you get headlines that are clicked. Whether people were *happy* afterwards isn't in the loss, so the network can't care about it.\n\n**A `nan` in the third night.** Long training runs often die because of a single overflow. Stable losses are one part of the protection, and limiting the slopes is another one (C2).\n\n**Several goals at once.** A self-driving car's network says where an object is (a number) *and* what it is (a class). Its loss is a sum: $L = L_{\\text{class}} + \\lambda L_{\\text{place}}$. The weight $\\lambda$ is a hyperparameter, and it's surprisingly important, because the two losses have different units.\n\n**The first question in every project.** Before you choose layers and neurons, ask: \"What does a mistake cost, and does it matter in which direction?\" The answer belongs in the loss."},
            {"id": "u-summary", "type": "summary", "data": {"points": [
                "The loss tells the network what you want. For learning, its slope counts.", "Squared error aims at the mean, and absolute error at the median. Huber is a compromise.", "Cross-entropy is the price of surprise: minus the logarithm of the probability of the right answer.",
                "With softmax, the slope is simply what you said minus what was right.", "Most losses are negative log-likelihoods: they make the data as probable as possible.", "With sigmoid or softmax, the squared error whispers when the mistake is largest. So take the cross-entropy.",
                "Calculate with the raw scores, and subtract the largest one first."],
                "formulas": ["L = -\\ln p_c", "\\frac{\\partial L}{\\partial s_k} = p_k - y_k", "\\ln\\sum_j e^{s_j - m} + m - s_c", "L_{\\text{start}} \\approx \\ln K"]}},
        ]},
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "From three scores to a loss", "data": {"code": TRACE_CODE, "trace": TRACE, "predict": [{"atStep": 6, "variable": "loss", "answer": "0.408"}, {"atStep": 7, "variable": "slope", "answer": "-0.335"}]}},
                {"id": "r-code-race", "type": "runnable-code", "title": "The race of the two losses", "data": {"code": CODE_RACE, "editable": True, "packages": [], "expectedOutput": OUT_RACE}},
                {"id": "r-code-outlier", "type": "runnable-code", "title": "What does one typing error do?", "data": {"code": CODE_OUTLIER, "editable": True, "packages": [], "expectedOutput": OUT_OUTLIER}},
                {"id": "r-code-stable", "type": "runnable-code", "title": "Break the softmax, and repair it", "data": {"code": CODE_STABLE, "editable": True, "packages": [], "expectedOutput": OUT_STABLE}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw", "data": {"mode": "math", "lines": ["A network has the scores $(3, 1)$, and the first class is right.", "Adding 10 to both scores changes nothing, because softmax only sees differences.", "In the same way, multiplying both scores by 10 changes nothing.", "So the loss is the same for $(3, 1)$, $(13, 11)$ and $(30, 10)$."],
                    "errorLine": 2, "explanation": "Multiplying changes the differences: from 2 to 20. The network gets much surer of itself, and the loss falls from $0.127$ to practically 0. (Dividing the scores like this is called *temperature*.)"}},
                {"id": "r-matching", "type": "matching", "title": "Match the task to its loss", "data": {
                    "left": ["Predict the temperature tomorrow", "Prices, with some wild typing errors in the data", "Is this message spam?", "Which of the ten digits is it?", "Which of these topics occur in the article? (several possible)"],
                    "right": ["Squared error", "Huber loss", "Sigmoid + binary cross-entropy", "Softmax + cross-entropy", "One sigmoid and one binary cross-entropy per label"], "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]], "explanation": "First ask what's being predicted, and then what a mistake means."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall", "data": {"shuffle": True, "cards": [
                    {"front": "Which part of the loss does gradient descent use?", "back": "Only its slope."}, {"front": "The best constant prediction for the squared error?", "back": "The mean. (For the absolute error: the median.)"},
                    {"front": "The cross-entropy for one example", "back": "$-\\ln p_c$: minus the logarithm of the probability of the right class"}, {"front": "The slope of softmax + cross-entropy", "back": "$p - y$, for each score"},
                    {"front": "The loss of a clueless network with 10 classes?", "back": "$\\ln 10 \\approx 2.30$"}, {"front": "Which assumption is behind the squared error?", "back": "The truth scatters around the prediction like a bell curve."},
                    {"front": "The first step of a stable softmax", "back": "Subtract the largest score."}, {"front": "What does a library's cross-entropy want from you?", "back": "Usually the raw scores (logits), and not the probabilities."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back", "data": {"prompt": "In 3–5 sentences, use the two weather prophets to explain what the cross-entropy punishes, and why a network learns faster with it than with the squared error if it's sure of itself and wrong.", "minChars": 100,
                    "modelAnswer": "The cross-entropy is a fine for surprise. If I gave 40% to what happened, I pay a little, and if I gave it only 1%, I pay a lot. So it doesn't pay to exaggerate, and honest percentages cost the least in the long run. For a network, the message back is simply what it said minus what was right, so a big mistake gives a loud message. With the squared error, the message also has to pass the flat end of the sigmoid, and there, nearly nothing gets through, precisely when the network is most wrong.",
                    "rubric": ["The fine depends on the probability given to what really happened", "Being sure and wrong is the most expensive", "The squared error gets a tiny slope at the flat end of the sigmoid"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator", "instruction": "A network gives the scores $(1, 3, 0)$ for cup, glass and plate. In fact, it's a cup. Calculate the probabilities, the loss, and the slopes for all three scores. What should happen to the scores? (Use $e^1 \\approx 2.718$, $e^3 \\approx 20.086$.)",
                 "solution": "**Powers:** $2.718$, $20.086$, $1$. Sum: $23.804$.\n\n**Probabilities:** $0.114$, $0.844$, $0.042$.\n\n**Loss:** $-\\ln 0.114 \\approx 2.17$. Compare it with a clueless network: $\\ln 3 \\approx 1.10$. So here, the network is *worse than guessing*: it's sure of the wrong thing.\n\n**Slopes** ($p - y$): $-0.886$, $0.844$, $0.042$. The sum is 0 ✓.\n\nThe cup should rise a lot, the glass should fall nearly as much, and the plate has hardly anything to do with it."},
                {"id": "r-p2", "iconName": "help", "instruction": "Four students describe the first line of their training log. What's your diagnosis? (a) 10 classes, loss 2.31. (b) 10 classes, loss 38.7. (c) 2 classes, loss 0.69, and after 50 epochs, it's still 0.69. (d) 3 classes, loss `nan` after the second step.",
                 "solution": "**(a)** Perfectly healthy: $\\ln 10 \\approx 2.30$. The network knows nothing yet, and it admits it.\n\n**(b)** Far too large. The network is extremely sure of itself and wrong, before it has learned anything. Probably the starting weights are too large, or the inputs are unscaled (pixels from 0 to 255?).\n\n**(c)** The start is fine ($\\ln 2$), but nothing is being learned: it's still guessing. Possible reasons: a tiny learning rate, dead or saturated neurons, a mistake in the backward pass, or shuffled labels. Test: can it memorize ten examples?\n\n**(d)** An overflow, or $\\ln 0$. Is the loss calculated from raw scores? Is the learning rate too large? Is there a `nan` or an infinite value in the data itself?"},
                {"id": "r-p3", "iconName": "calculator", "instruction": "For a cup that Meena can't sell, she loses 5 rupees. For a cup that's missing, she loses 15 rupees. On five typical days, 40, 42, 45, 50 and 53 cups were asked for. Compare the predictions 45, 46 and 50: which one costs the least in total? Which quantile is it? What would the squared error predict?",
                 "solution": "**Prediction 45:** too many: $5 + 3 + 0 = 8$ cups, $40$ rupees. Missing: $5 + 8 = 13$ cups, $195$ rupees. Total: $235$.\n\n**Prediction 46** (the mean: $\\frac{230}{5}$): too many: $6 + 4 + 1 = 11$, $55$ rupees. Missing: $4 + 7 = 11$, $165$ rupees. Total: $220$.\n\n**Prediction 50:** too many: $10 + 8 + 5 + 0 = 23$, $115$ rupees. Missing: $3$, $45$ rupees. Total: $160$.\n\nSo 50 is the cheapest of the three. The ratio of the costs is $15 : 5$, and so the best prediction is the $\\frac{15}{15 + 5} = 75\\%$ quantile: three quarters of the days should be covered. (With 5 days, the fourth value is the first to reach it.)\n\nThe squared error would predict 46 and cost 60 rupees more, because it doesn't know that missing cups hurt more."},
                {"id": "r-p4", "iconName": "calculator", "instruction": "Show that softmax with *two* classes is the same as a sigmoid. Start with the scores $s_1$ and $s_2$, and find out which score the sigmoid gets. What does this mean for the number of output neurons in a yes/no question?",
                 "solution": "$p_1 = \\frac{e^{s_1}}{e^{s_1} + e^{s_2}}$. Divide the top and the bottom by $e^{s_1}$: $\\;p_1 = \\frac{1}{1 + e^{s_2 - s_1}} = \\frac{1}{1 + e^{-(s_1 - s_2)}} = \\sigma(s_1 - s_2)$.\n\nSo the sigmoid gets the *difference* of the two scores.\n\n**Consequence:** for a yes/no question, *one* output neuron with a sigmoid is enough. A second one brings nothing new, because only the difference counts. Both variants are used and can learn the same things. But don't mix them: one neuron with softmax always gives 1 (a single class has 100%), and the network learns nothing at all."},
            ],
        },
        "practice": {"tabs": {
            "math": {"questions": [
                {"id": "pm-1", "type": "math-numerical", "question": "The errors are $2$, $-4$ and $0$. What's the mean squared error? (2 decimals)", "answer": "6.67", "tolerance": 0.006, "hint": r"Square each residual $(y_i - \hat{y}_i)$, then average across all examples."},
                {"id": "pm-2", "type": "math-numerical", "question": "A network gives the right class the probability $0.25$. What's the cross-entropy? (2 decimals)", "answer": "1.39", "tolerance": 0.006, "hint": r"For a single correct class with predicted probability $p$, cross-entropy loss is $-\ln p$."},
                {"id": "pm-3", "type": "math-numerical", "question": "Which loss do you expect from a clueless network with 100 classes? (2 decimals)", "answer": "4.61", "tolerance": 0.006, "hint": r"A uniform guess over $K$ classes assigns probability $1/K$ to the right class, so loss is $-\ln(1/K) = \ln K$."},
                {"id": "pm-4", "type": "math-numerical", "question": "The right class has the probability $0.85$. What's the slope of the loss with respect to its score?", "answer": "-0.15", "tolerance": 0.001, "hint": "$p - 1$"},
                {"id": "pm-5", "type": "math-numerical", "question": "The Huber loss with the limit $d = 2$. What's the loss for the error 6?", "answer": "10", "tolerance": 0.001, "hint": r"When $|e| > \delta$, Huber loss switches to the linear tail $\delta(|e| - \delta / 2)$."},
                {"id": "pm-6", "type": "math-numerical", "question": "Which constant prediction has the smallest *absolute* error for 3, 4, 5, 9, 100?", "answer": "5", "tolerance": 0.001, "hint": "The median."},
                {"id": "pm-7", "type": "math-numerical", "question": "The mean cross-entropy is $0.693$. Which probability does the right class typically get?", "answer": "0.5", "tolerance": 0.002, "hint": r"Invert $L = -\ln p$ to get the typical probability $p = e^{-L}$."},
                {"id": "pm-8", "type": "math-numerical", "question": "Softmax with the scores $(7, 7, 7, 7)$. What's the probability of the first class?", "answer": "0.25", "tolerance": 0.001, "hint": "All the scores are equal."},
                {"id": "pm-9", "type": "math-numerical", "question": "A sigmoid neuron says $p = 0.9$, and the truth is 0. What's the slope of the squared error $p^2$ with respect to the *score*?", "answer": "0.162", "tolerance": 0.001, "hint": r"Apply the chain rule: $\frac{d(p^2)}{dz} = \frac{d(p^2)}{dp} \cdot \frac{dp}{dz}$, using $\sigma'(z) = p(1 - p)$."},
            ]},
            "coding": {"questions": [
                {"id": "pc-1", "type": "code-completion", "instruction": "Write `cross_entropy(P, right)`: the mean loss. `P` is a list of rows with probabilities, and `right` holds the number of the right class for each row. Round to 3 decimals.",
                 "initialCode": "import math\n\ndef cross_entropy(P, right):\n    # TODO\n    pass\n\nprint(cross_entropy([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]], [0, 2]))",
                 "solution": "import math\n\ndef cross_entropy(P, right):\n    return round(sum(-math.log(row[c]) for row, c in zip(P, right)) / len(P), 3)\n\nprint(cross_entropy([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]], [0, 2]))", "expected": "0.29",
                 "tests": "assert cross_entropy([[0.5, 0.5]], [0]) is not None, 'nothing is returned yet'\nassert cross_entropy([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]], [0, 2]) == 0.29\nassert cross_entropy([[0.9, 0.1]], [1]) == 2.303, 'take the probability of the RIGHT class, and not the largest one'\nassert cross_entropy([[0.5, 0.5]] * 4, [0, 1, 0, 1]) == 0.693", "hints": ["For each row, only one number counts: `row[c]`.", "Minus the logarithm, then the mean."]},
                {"id": "pc-2", "type": "code-completion", "instruction": "Write `softmax(scores)` for a list of scores, so that it also works for scores around 1000. Round each probability to 3 decimals.",
                 "initialCode": "import math\n\ndef softmax(scores):\n    # TODO\n    pass\n\nprint(softmax([2, 1, 0]), softmax([1000, 999]))",
                 "solution": "import math\n\ndef softmax(scores):\n    top = max(scores)\n    powers = [math.exp(s - top) for s in scores]\n    return [round(q / sum(powers), 3) for q in powers]\n\nprint(softmax([2, 1, 0]), softmax([1000, 999]))", "expected": "[0.665, 0.245, 0.09] [0.731, 0.269]",
                 "tests": "assert softmax([0, 0]) is not None, 'nothing is returned yet'\nassert softmax([2, 1, 0]) == [0.665, 0.245, 0.09]\nassert softmax([1000, 999]) == [0.731, 0.269]\nassert softmax([-1000, -1000]) == [0.5, 0.5]", "hints": ["Subtract the largest score first. That doesn't change the result.", "Then the powers, and divide by their sum."]},
                {"id": "pc-3", "type": "code-completion", "instruction": "Write `pinball(predictions, truths, q)`: if a prediction was too *low* by $e$, it costs $q \\cdot e$, and if it was too *high* by $e$, it costs $(1 - q) \\cdot e$. Return the sum, rounded to 2 decimals.",
                 "initialCode": "def pinball(predictions, truths, q):\n    # TODO\n    pass\n\ndays = [40, 42, 45, 50, 53]\nprint(pinball([46] * 5, days, 0.75), pinball([50] * 5, days, 0.75))",
                 "solution": "def pinball(predictions, truths, q):\n    return round(sum(q * (t - p) if t > p else (1 - q) * (p - t) for p, t in zip(predictions, truths)), 2)\n\ndays = [40, 42, 45, 50, 53]\nprint(pinball([46] * 5, days, 0.75), pinball([50] * 5, days, 0.75))", "expected": "11.0 8.0",
                 "tests": "assert pinball([1], [2], 0.75) is not None, 'nothing is returned yet'\nassert pinball([10], [14], 0.75) == 3, 'too low by 4: 0.75 * 4'\nassert pinball([14], [10], 0.75) == 1, 'too high by 4: 0.25 * 4'\nassert pinball([46] * 5, [40, 42, 45, 50, 53], 0.75) == 11\nassert pinball([3, 5], [4, 4], 0.5) == 1", "hints": ["Two cases: `t > p` (too low) and all the others.", "The loss is never negative."]},
            ]},
            "concept": {"questions": [
                {"id": "pcon-1", "question": "Why don't we train networks directly with the accuracy as the loss?", "options": ["Because the accuracy is too difficult to calculate", "Because the accuracy can't be larger than 1", "Because a tiny change of a weight usually doesn't change it, so its slope is 0", "Because it needs too much memory"], "correctAnswer": 2, "explanation": "Without a slope, there's no message about the direction in which the weights should go."},
                {"id": "pcon-2", "question": "Your validation loss rises, but the validation accuracy stays the same. What's the most likely explanation?", "options": ["The network gets surer and surer of itself, also in the cases where it's wrong", "There's a mistake: this is impossible", "The network has forgotten everything", "The learning rate is 0"], "correctAnswer": 0, "explanation": "The same pictures are wrong as before, but now with 99% instead of 60%. That's often the beginning of overfitting."},
                {"id": "pcon-3", "question": "A picture can show a dog AND a ball at the same time. Which output layer fits?", "options": ["Softmax over all the labels", "One neuron without a bend", "Softmax, and then take the two largest", "One sigmoid per label"], "correctAnswer": 3, "explanation": "With softmax, the ball would have to take probability away from the dog. With sigmoids, both can be at 95%."},
            ]},
        }},
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory", "question": "Which statements are true? Select all.", "options": ["The squared error aims at the mean", "The cross-entropy can never be larger than 1", "Adding 5 to all the scores doesn't change the softmax", "The loss and the accuracy always move together", "Making the cross-entropy small means making the data probable"], "correctAnswer": [0, 2, 4], "explanation": "The cross-entropy has no upper limit, and a model with a better loss can have a worse accuracy."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical", "question": "A network gives the right class the probability $0.2$. What's the cross-entropy? (2 decimals)", "correctAnswer": "1.61", "tolerance": 0.006, "explanation": "$-\\ln 0.2 \\approx 1.61$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory", "question": "With a softmax output, a network can't learn at all with the squared error.", "options": ["True", "False"], "correctAnswer": 1, "explanation": "False: in our test, it reached 96%. But it needed much longer, because its slopes are tiny when the network is sure of itself and wrong."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical", "question": "The errors are $1$, $-3$, $2$ and $0$. What's the mean squared error?", "correctAnswer": "3.5", "tolerance": 0.001, "explanation": "$\\frac{1 + 9 + 4 + 0}{4} = 3.5$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition", "question": "Why do softmax and cross-entropy fit together so well?", "options": ["Because both are always between 0 and 1", "Because the loss is then a straight line", "Because no other loss can be used with softmax", "Because the logarithm cancels the exponential function, so the slope is simply p − y"], "correctAnswer": 3, "explanation": "No flat places are left: the larger the mistake, the louder the message."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical", "question": "The Huber loss with the limit $d = 1$. What's the loss for the error $5$?", "correctAnswer": "4.5", "tolerance": 0.001, "explanation": "$1 \\cdot (5 - 0.5) = 4.5$. Half the squared error would be $12.5$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding", "question": "This loss gives `nan` from time to time. What's the best repair?", "code": "p = np.exp(s) / np.exp(s).sum(axis=1, keepdims=True)\nloss = -np.log(p[np.arange(n), y]).mean()",
             "options": ["Use a larger learning rate", "Subtract the row maximum from `s` first, and calculate log p directly from the scores", "Replace every `nan` by 0", "Use `axis=0`"], "correctAnswer": 1, "explanation": "Large scores overflow in `np.exp`, and tiny probabilities become 0 before the logarithm. Replacing the `nan` would only hide the problem."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical", "question": "A new network for 10 classes shows a loss of 25 in the very first step. What does that tell you?", "options": ["That's normal: ln 10 is about 25", "The network has already overfitted", "Before learning anything, it's very sure of itself and wrong: check the starting weights and the scaling of the inputs", "The loss function has the wrong sign"], "correctAnswer": 2, "explanation": "Without any knowledge, it should be about $\\ln 10 \\approx 2.3$."},
            {"id": "q9", "type": "ordering", "dimension": "Practical", "question": "Order the steps of a stable cross-entropy for one example.", "items": ["Take the logarithm of the sum of the powers", "Find the largest score, and subtract it from all of them", "Subtract the (shifted) score of the right class: that's the loss", "Calculate e to the power of each shifted score, and add them up"], "correctAnswer": [1, 3, 0, 2], "explanation": "The probability itself is never calculated on the way."},
            {"id": "q10", "type": "interview", "dimension": "Intuition", "question": "An interviewer asks: *\"Why do we use cross-entropy instead of the squared error for classification?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Slopes: with sigmoid or softmax, the slope is p − y, while the squared error also contains the slope of the sigmoid and nearly vanishes when the network is sure and wrong",
                               "Meaning: cross-entropy is the negative log-likelihood of yes/no or class labels, whereas the squared error assumes a bell curve around a number",
                               "It punishes confident mistakes strongly and rewards honest probabilities; in practice, it's calculated stably from the raw scores"], "explanation": "The slope, the origin, and the practice. Bonus point: admit that the squared error also works, only more slowly."},
        ]},
        "apply": {
            "instruction": "**Write the loss that every classifier needs, and make it unbreakable.**\n\n1. `log_softmax` and `cross_entropy`: for a whole batch, and with scores of 1000. The secret: never calculate the probability on the way.\n2. `cross_entropy_slope`: the famous $p - y$. The function `numeric_slopes` is given. It feels the slopes with tiny steps, so you can check yourself whether the formula is right.\n3. `bce_with_scores` and `huber`: for yes/no questions, and for numbers with outliers.\n\nYou'll use `cross_entropy_slope` again in the next chapters: it's the very first message that travels back through the network. A question to think about: why does `bce_with_scores` give exactly 800 for the score 800 and the truth 0?",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Stable cross-entropy", "description": "Works with scores of 1000 as well.", "tests": M1_TESTS},
                {"id": "m2", "title": "The message back", "description": "p - y, checked with tiny steps.", "tests": M2_TESTS},
                {"id": "m3", "title": "Two relatives", "description": "Yes/no from raw scores, and Huber.", "tests": M3_TESTS},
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
