"""
Generates B4.2 "Boosting and AdaBoost" (topics as in ISLP Ch. 8 and Géron Ch. 7, written in our own words).

Run from the repo root:
    python3 scripts/content/ensembles/b4_2_adaboost.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "ensembles", "chapters", "02-adaboost-and-boosting.json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


_ns = {}
_sol = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "02-adaboost-and-boosting.apply.py"), encoding="utf-8").read()
exec(_sol, _ns)

# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
close = lambda a, b, tol=5e-4: abs(a - b) < tol
al = lambda e: 0.5 * math.log((1 - e) / e)
assert close(al(0.2), 0.693) and close(al(0.1), 1.099) and al(0.5) == 0 and close(al(0.3), 0.424) and close(al(0.25), 0.549)
assert close(math.exp(al(0.2)), 2) and close(math.exp(al(0.1)), 3) and al(0.7) < 0
# worked example: 10 customers, 2 wrong
_w = np.array([0.1 * 2] * 2 + [0.1 / 2] * 8)
assert close(_w.sum(), 0.8) and close((_w / _w.sum())[0], 0.25) and close((_w / _w.sum())[-1], 0.0625)
bound = lambda e: 2 * math.sqrt(e * (1 - e))
assert close(bound(0.3), 0.917) and close(bound(0.3) ** 100, 0.00016, 1e-5) and bound(0.2) == 0.8
assert close(0.4 + 0.7 - 0.9, 0.2) and close(0.75 * 1 / 3 * 2 / 3, 1 / 6) and close(-1 + 0.6 + 0.7, 0.3)
assert close(0.25 / 3 / (3 * 0.25 / 3 + 0.25), 0.25 / 3 / 0.5)                          # pm-3, see below
_v = np.array([0.25 * math.sqrt(3)] + [0.25 / math.sqrt(3)] * 3)
assert close((_v / _v.sum())[0], 0.5) and close((_v / _v.sum())[1], 0.167)


def square(n, rng, noise=0.1):
    """The same data as in the Apply demo: coffee drinkers (+1) crowd round the fan in the middle."""
    X = rng.uniform(-3, 3, (n, 2))
    y = np.where((X**2).sum(axis=1) < 4, 1, -1)
    return X, np.where(rng.random(n) < noise, -y, y)


ROUNDS = [1, 2, 5, 10, 20, 50, 100, 200, 400]


def curves(noise, rounds=4):
    rng, total = np.random.default_rng(3), np.zeros((2, len(ROUNDS)))
    for _ in range(rounds):
        (X, y), (V, v) = square(150, rng, noise), square(2000, rng, noise)
        model = _ns["adaboost"](X, y, ROUNDS[-1])
        a, b = _ns["staged_errors"](model, X, y), _ns["staged_errors"](model, V, v)
        total += [[a[r - 1] for r in ROUNDS], [b[r - 1] for r in ROUNDS]]
    return [[round(float(e), 3) for e in row] for row in total / rounds]


TR, CV = curves(0.1)
print("curve", TR, CV)
assert ROUNDS[int(np.argmin(CV))] == 20 and CV[-1] > min(CV) + 0.02 and TR[-1] < 0.02

TRACE_CODE = """weights = [0.1] * 10
right = [True] * 8 + [False] * 2
error = round(sum(w for w, r in zip(weights, right) if not r), 1)
factor = ((1 - error) / error) ** 0.5
new = [w / factor if r else w * factor for w, r in zip(weights, right)]
total = round(sum(new), 3)
heavy = round(new[-1] / total, 3)
light = round(new[0] / total, 4)
share_of_wrong = 2 * heavy"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {x: ([round(e, 3) if isinstance(e, float) else e for e in c] if isinstance(c, list) else c)
                                          for x, c in ns.items() if x != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[3]["vars"]["factor"] == 2 and TRACE[6]["vars"]["heavy"] == 0.25 and TRACE[8]["vars"]["share_of_wrong"] == 0.5, TRACE[8]
for step, note in zip(TRACE, [
        "Ten customers, all equally important.",
        "The first stump gets eight right and two wrong.",
        "The weighted error.",
        "The factor for the weights: e to the power of alpha.",
        "Right: lighter. Wrong: heavier.",
        "The new weights no longer add up to 1.",
        "So divide by the sum. Each wrong customer now weighs a quarter...",
        "...and each right one only a sixteenth.",
        "Together, the two wrong ones weigh exactly as much as the eight right ones."]):
    step["note"] = note

CODE_BOOST = """import math

xs = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
ys = [1, 1, 1, -1, -1, -1, -1, 1, 1, 1]        # +1 at both ends: no single cut can do it
w = [1 / len(xs)] * len(xs)
total = [0] * len(xs)

print('round   question      error   say     mistakes of the whole team')
for r in range(1, 6):
    best = (9,)
    for t in [i + 0.5 for i in range(0, 10)]:
        for s in (1, -1):                      # s on the right of the cut, -s on the left
            error = sum(wi for x, y, wi in zip(xs, ys, w) if (s if x > t else -s) != y)
            best = min(best, (round(error, 9), t, s))
    error, t, s = best
    say = 0.5 * math.log((1 - error) / error)
    h = [s if x > t else -s for x in xs]
    total = [f + say * hi for f, hi in zip(total, h)]
    w = [wi * math.exp(-say * y * hi) for wi, y, hi in zip(w, ys, h)]
    w = [wi / sum(w) for wi in w]
    wrong = sum(f * y <= 0 for f, y in zip(total, ys))
    print(f'{r:>5}   x > {t:<4} -> {s:+d}   {error:.3f}   {say:.3f}   {wrong}')"""

CODE_NOISE = """import math

xs = list(range(1, 21))
ys = [-1 if x <= 10 else 1 for x in xs]
ys[2] = 1                                       # the third label is simply wrong
w = [1 / 20] * 20

print('round   error   share of the attention for the wrong label')
for r in range(1, 9):
    best = (9,)
    for t in [i + 0.5 for i in range(0, 20)]:
        for s in (1, -1):
            best = min(best, (sum(wi for x, y, wi in zip(xs, ys, w) if (s if x > t else -s) != y), t, s))
    error, t, s = best
    say = 0.5 * math.log((1 - error) / error)
    w = [wi * math.exp(-say * y * (s if x > t else -s)) for x, y, wi in zip(xs, ys, w)]
    w = [wi / sum(w) for wi in w]
    print(f'{r:>5}   {error:.3f}   {w[2]:>6.1%}  ' + '#' * round(40 * w[2]))"""

OUT_BOOST, OUT_NOISE = run(CODE_BOOST), run(CODE_NOISE)
print(OUT_BOOST, OUT_NOISE, sep="\n")

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np


def stump_predict(stump, X):
    # stump = (feature f, threshold t, sign s)
    # TODO: s for every row with X[:, f] > t, and -s for the others
    pass


def best_stump(X, y, w):
    # TODO: try every feature, every threshold, and both signs (1, then -1).
    # Thresholds: -np.inf (one answer for everybody), then the middle between neighbouring values.
    # The error is the sum of the WEIGHTS of the wrong rows.
    # Return (stump, error). With a tie, keep the first one found.
    pass


def say(error):
    # TODO: alpha = 0.5 * ln((1 - error) / error). Keep error between 1e-10 and 1 - 1e-10 first.
    pass


def reweight(w, alpha, y, h):
    # TODO: multiply each weight by exp(-alpha * y * h), and make the sum 1 again. h = predictions of the stump
    pass


def adaboost(X, y, rounds):
    # TODO: start with equal weights. In each round: find the best stump, compute its say, remember
    # (alpha, stump), and change the weights. Stop if the error isn't below 0.5 (use 0.5 - 1e-9).
    pass


def score(model, X):
    # TODO: the sum of alpha * prediction over all stumps
    pass


def predict(model, X):
    # TODO: the sign of the score, as +1 or -1 (0 counts as +1)
    pass


def staged_errors(model, X, y):
    # TODO: a list: the share of mistakes when using only the first 1, 2, 3, ... stumps
    pass


def square(n, rng):
    X = rng.uniform(-3, 3, (n, 2))                          # positions on the square
    y = np.where((X ** 2).sum(axis=1) < 4, 1, -1)           # +1: coffee drinkers around the fan in the middle
    return X, np.where(rng.random(n) < 0.05, -y, y)         # 5% stand in the wrong place


rng = np.random.default_rng(1)
(X, y), (X_test, y_test) = square(200, rng), square(2000, rng)
model = adaboost(X, y, 100)
if model is not None:
    train, test = staged_errors(model, X, y), staged_errors(model, X_test, y_test)
    print("stumps   training error   test error")
    for r in [1, 2, 5, 10, 25, 50, 100]:
        print(f"{r:>6}   {train[r - 1]:>14.3f}   {test[r - 1]:>10.3f}")
    for alpha, (f, t, s) in model[:4]:
        print(f"say {alpha:.2f}: x{f + 1} > {t:.2f} -> {'coffee' if s == 1 else 'chai'}, else {'chai' if s == 1 else 'coffee'}")
'''
M1_TESTS = """import numpy as np
_X = np.array([[1.0, 5.0], [2.0, 1.0], [3.0, 4.0], [4.0, 2.0]])
assert stump_predict((0, 2.0, 1), _X) is not None, 'stump_predict returns nothing yet'
assert list(stump_predict((0, 2.0, 1), _X)) == [-1, -1, 1, 1] and list(stump_predict((1, 3.0, -1), _X)) == [-1, 1, -1, 1], 's only if the value is larger than t'
_y = np.array([1, 1, -1, 1])
_r = best_stump(_X, _y, np.full(4, 0.25))
assert _r is not None, 'best_stump returns nothing yet'
assert _r[0] == (0, -np.inf, 1) and abs(_r[1] - 0.25) < 1e-12, 'the first of several equally good ones: +1 for everybody'
_r = best_stump(_X, _y, np.array([0.1, 0.1, 0.4, 0.4]))
assert _r[0] == (1, 3.0, -1) and abs(_r[1] - 0.1) < 1e-12, 'add up the weights of the wrong rows, and do not just count them. Try both signs'
_r = best_stump(_X, np.array([-1, 1, 1, 1]), np.full(4, 0.25))
assert _r[0] == (0, 1.5, 1) and _r[1] < 1e-12
assert best_stump(np.zeros((2, 1)), np.array([-1, 1]), np.full(2, 0.5))[0] == (0, -np.inf, 1), 'with a tie, the sign 1 comes first'"""
M2_TESTS = """import numpy as np
assert say(0.2) is not None, 'say returns nothing yet'
assert abs(say(0.2) - np.log(2)) < 1e-12 and abs(say(0.5)) < 1e-12
assert 11 < say(0.0) < 12 and -12 < say(1.0) < -11, 'limit the error first, or you get infinity'
_h, _y = np.array([1, 1, -1, -1, 1]), np.array([1, 1, -1, -1, -1])
_w = reweight(np.full(5, 0.2), say(0.2), _y, _h)
assert _w is not None, 'reweight returns nothing yet'
assert np.allclose(_w, [0.125] * 4 + [0.5]), 'the wrong one must now weigh as much as all the right ones together'
_X = np.arange(1.0, 11).reshape(-1, 1)
_y = np.array([1, 1, 1, -1, -1, -1, -1, 1, 1, 1])
_m = adaboost(_X, _y, 3)
assert _m is not None, 'adaboost returns nothing yet'
assert len(_m) == 3 and abs(_m[0][0] - say(0.3)) < 1e-9, 'the first stump makes 3 mistakes with equal weights'
_w = reweight(np.full(10, 0.1), _m[0][0], _y, stump_predict(_m[0][1], _X))
assert _m[1][1] == best_stump(_X, _y, _w)[0] and abs(_m[1][0] - say(best_stump(_X, _y, _w)[1])) < 1e-9, 'the second stump must use the new weights'
assert adaboost(np.zeros((4, 1)), np.array([1, -1, 1, -1]), 5) == [], 'no stump is better than chance: stop at once'"""
M3_TESTS = """import numpy as np
_m = [(1.0, (0, 0.0, 1)), (0.6, (0, 2.0, -1)), (0.7, (0, -2.0, -1))]
_X = np.array([[-3.0], [-1.0], [1.0], [3.0]])
_s = score(_m, _X)
assert _s is not None, 'score returns nothing yet'
assert np.allclose(_s, [0.3, -1.1, 0.9, -0.3]), 'each stump votes with its alpha'
assert predict(_m, _X) is not None, 'predict returns nothing yet'
assert list(predict(_m, _X)) == [1, -1, 1, -1]
assert list(predict([(1.0, (0, 0.0, 1)), (1.0, (0, 0.0, -1))], _X)) == [1] * 4, 'a score of 0 counts as +1'
_e = staged_errors(_m, _X, np.array([1, -1, 1, 1]))
assert _e is not None, 'staged_errors returns nothing yet'
assert np.allclose(_e, [0.25, 0.25, 0.25]) and np.allclose(staged_errors(_m, _X, np.array([1, -1, 1, -1])), [0.5, 0.5, 0]), 'use the first 1, 2, 3 stumps together'
assert np.allclose(staged_errors([(1.0, (0, 0.0, 1)), (0.6, (0, 0.0, -1)), (0.3, (0, 0.0, -1))], _X, np.array([-1, -1, 1, 1])), [0, 0, 0]), 'use the says here too'
_r = np.random.default_rng(0)
_Q = _r.uniform(-3, 3, (150, 2))
_z = np.where((_Q ** 2).sum(axis=1) < 4, 1, -1)
_e = staged_errors(adaboost(_Q, _z, 40), _Q, _z)
assert _e[0] > 0.25 and _e[-1] < 0.05, 'forty weak stumps must solve together what one cannot'"""
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, dict(_ns))
_demo = run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("def square"):])
print(_demo)

STEP = lambda a, b: f"({a} - {b})/abs({a} - {b})"

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "en-boosting",
    "slug": "02-adaboost-and-boosting",
    "title": "Boosting and AdaBoost",
    "glossary": [
        {"term": "boosting", "definition": "Building models one after another, where each new one concentrates on the mistakes of those before."},
        {"term": "weak learner", "definition": "A simple model that's only a little better than chance."},
        {"term": "decision stump", "definition": "A decision tree with a single question."},
        {"term": "AdaBoost", "definition": "*Adaptive boosting*: after each round, the examples that were classified wrongly get more weight."},
        {"term": "say", "definition": "The number $\\alpha$ that decides how much a model counts in the final vote. Small error, large say."},
        {"term": "exponential loss", "definition": "$e^{-y F(\\mathbf{x})}$: the loss that AdaBoost lowers step by step. It punishes large mistakes extremely hard."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "The Notebook of Mistakes",
                 "content": "A new helper is learning the job. On the first day, Meena gives him one simple rule: \"Old people: chai. Young ones: coffee.\"\n\nIn the evening, they go through the list. Most of it was right. \"And these four were wrong,\" says Meena, and underlines them in red. \"Tomorrow, you look *only at the red ones*. What do they have in common?\"\n\n\"They all came with a school bag,\" says the helper. \"So: school bag, lassi.\"\n\nThe next evening, they underline again. There are fewer mistakes, and different ones. So a third small rule is added, and a fourth.\n\nNone of the rules is good on its own. But together, they cover for each other. And Meena remembers which ones were more reliable: they get more weight when the rules contradict each other.\n\nThis is **boosting**. In the last chapter, many models worked *side by side*. Here, they work *one after another*, and each learns from the mistakes of the others."},
                {"id": "u-idea", "type": "callout",
                 "data": {"variant": "key-idea", "label": "One after another instead of side by side",
                          "body": "A **[[weak learner]]** is a model that's just a little better than chance. The classic one is the **[[decision stump]]**: a tree with a single question.\n\n**[[boosting]]** builds a strong model out of many weak ones:\n\n1. Train a weak model.\n2. See where it's wrong.\n3. Train the next one so that it concentrates on these cases.\n4. In the end, all of them vote, and the better ones count more.\n\nThe difference to the random forest (B4.1) is fundamental. A forest takes complicated trees and removes their *variance*. Boosting takes far too simple models and removes their *bias*."}},
                {"id": "u-viz-team", "type": "visualizer", "title": "Three simple rules become one clever one",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 10, "label": "x"},
                     "y": {"min": -4, "max": 4, "label": "total score"},
                     "params": [{"name": "a", "min": 0, "max": 2, "step": 0.1, "value": 1, "label": "rule 1: left of 3 is chai"},
                                {"name": "b", "min": 0, "max": 2, "step": 0.1, "value": 0, "label": "rule 2: right of 7 is chai"},
                                {"name": "c", "min": 0, "max": 2, "step": 0.1, "value": 0, "label": "rule 3: always chai"}],
                     "functions": [{"expr": f"0 - a*{STEP('x', '3')} + b*{STEP('x', '7')} + c", "label": "above 0: chai, below 0: coffee", "color": PURPLE}],
                     "points": [{"x": v, "y": "0", "label": "chai", "color": ORANGE} for v in ("1", "2", "8", "9")]
                               + [{"x": v, "y": "0", "label": "coffee", "color": BLUE} for v in ("4", "5", "6")],
                     "instructions": "Rule 1 alone gets the two chai drinkers on the right wrong. Each rule makes one cut or none, so none of them can separate a middle from both sides. Now give all three some weight, for example 1, 1 and 1: the line is above 0 at both ends, and below 0 in the middle. All seven are correct. What happens if rule 3 gets too much weight?"}}},
                {"id": "u-ada", "type": "callout",
                 "data": {"variant": "definition", "label": "AdaBoost, step by step",
                          "body": "**[[AdaBoost]]** gives every example a weight $w_i$. At the beginning, all are equal: $\\frac1N$. The labels are $+1$ and $-1$. In each round:\n\n1. Find the stump $h$ with the smallest *weighted* error $\\varepsilon$: the sum of the weights of the wrong examples.\n2. Compute its **[[say]]**: $\\;\\alpha = \\dfrac12 \\ln\\dfrac{1 - \\varepsilon}{\\varepsilon}$.\n3. Change the weights: times $e^{\\alpha}$ for the wrong examples, and times $e^{-\\alpha}$ for the right ones. Then divide by the sum, so that they add up to 1 again.\n\nThe final model is a weighted vote:\n\n$$F(\\mathbf{x}) = \\sum_t \\alpha_t h_t(\\mathbf{x}), \\qquad \\text{prediction} = \\text{sign of } F(\\mathbf{x}).$$"}},
                {"id": "u-we", "type": "worked-example", "title": "One round with ten customers",
                 "data": [
                     {"label": "Start", "content": "Ten customers, each with the weight $0.1$. The best stump gets two of them wrong."},
                     {"label": "Error", "content": "$\\varepsilon = 0.1 + 0.1 = 0.2$."},
                     {"label": "Say", "content": "$\\frac12\\ln\\frac{0.8}{0.2} = \\frac12\\ln 4 \\approx 0.69$. So $e^{\\alpha} = 2$."},
                     {"label": "New weights", "content": "The wrong ones: $0.1 \\cdot 2 = 0.2$. The right ones: $0.1 \\cdot \\frac12 = 0.05$. The sum is $2 \\cdot 0.2 + 8 \\cdot 0.05 = 0.8$."},
                     {"label": "Divide by the sum", "content": "Wrong: $0.25$ each. Right: $0.0625$ each."}],
                 "meta": {"insight": "The two wrong ones now weigh 0.5 together, exactly as much as the eight right ones. It's always like this!"}},
                {"id": "u-say", "type": "callout",
                 "data": {"variant": "theorem", "label": "Why this formula for the say?",
                          "body": "Look at a few values:\n\n- $\\varepsilon = 0.1$: $\\alpha = 1.10$. A reliable adviser.\n- $\\varepsilon = 0.3$: $\\alpha = 0.42$. Worth listening to.\n- $\\varepsilon = 0.5$: $\\alpha = 0$. Pure guessing, no say at all.\n- $\\varepsilon = 0.7$: $\\alpha = -0.42$. Mostly wrong: do the opposite of what it says!\n\nWith this $\\alpha$, the wrong and the right examples weigh exactly the same after the round. For the *old* stump, the new problem is therefore pure guessing (50%). So the next round is forced to find something new.",
                          "proof": "The wrong ones weigh $\\varepsilon$ together, and afterwards $\\varepsilon e^{\\alpha} = \\varepsilon\\sqrt{\\frac{1-\\varepsilon}{\\varepsilon}} = \\sqrt{\\varepsilon(1-\\varepsilon)}$. The right ones weigh $1 - \\varepsilon$, and afterwards $(1-\\varepsilon)e^{-\\alpha} = \\sqrt{\\varepsilon(1-\\varepsilon)}$. The same."}},
                {"id": "u-viz-say", "type": "visualizer", "title": "Who gets a say?",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0.01, "max": 0.99, "label": "weighted error of the stump"},
                     "y": {"min": -2.5, "max": 2.5, "label": "say"},
                     "params": [{"name": "p", "min": 0.02, "max": 0.98, "step": 0.01, "value": 0.2, "label": "error"}],
                     "functions": [{"expr": "0.5*log((1 - x)/x)", "label": "say (alpha)", "color": PURPLE}, {"expr": "0", "label": "no say", "color": GREY, "dashed": True}],
                     "points": [{"x": "p", "y": "0.5*log((1 - p)/p)", "label": "this stump", "color": ORANGE}],
                     "instructions": "Near an error of $0.5$, the say is nearly 0: such stumps hardly count. Towards 0, it grows faster and faster. To the right of $0.5$, it's negative, so the answer is turned around. A stump that's *always* wrong is as valuable as one that's always right."}}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: a better stump",
                 "data": {"steps": [
                     {"content": "Ten customers with equal weights. The stump gets only one wrong, so $\\varepsilon = 0.1$."},
                     {"blank": True, "prompt": "$\\frac{1 - \\varepsilon}{\\varepsilon} = \\;?$", "format": "numeric", "answer": "9", "tolerance": 0.001},
                     {"blank": True, "prompt": "So $e^{\\alpha} = \\sqrt{9} = \\;?$", "format": "numeric", "answer": "3", "tolerance": 0.001},
                     {"blank": True, "prompt": "After dividing by the sum, the one wrong customer has the weight $\\;?$", "format": "numeric", "answer": "0.5", "tolerance": 0.001}],
                     "explanation": "All the wrong ones together always get half of the weight. Here, that's a single customer: half of the attention for one person! Remember this for the part about wrong labels."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "In each round, the stumps have a weighted error of 30%. What happens to the *training* error of the whole team after 100 rounds?",
                 "data": {"options": ["It stays at 30%", "It's about 15%", "It's practically 0", "It rises"],
                          "answer": "It's practically 0.",
                          "explanation": "The training error is at most the product of $2\\sqrt{\\varepsilon(1-\\varepsilon)}$ over all the rounds. For $\\varepsilon = 0.3$, that's $0.917$ per round. And $0.917^{100}$ is less than $0.0002$. Weak, but never quite as bad as guessing: that's enough!"}},
                {"id": "u-viz-loss", "type": "visualizer", "title": "Share of errors for a growing team",
                 "data": {"lens": "loss", "visualizerData": {
                     "labels": ROUNDS, "trainLoss": TR, "valLoss": CV, "xAxisLabel": "number of stumps (150 people round the fan, 10% wrong labels, average of 4 runs)"}}},
                {"id": "u-over", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Can boosting overfit?",
                          "body": "Yes. Look at the curve: the training error falls and falls, but the error on new data reaches its lowest point after about 20 stumps, and then slowly **rises** again. In this data, 10% of the labels are wrong, so nobody can get below 10%.\n\nThat's the big difference to the forest, where more trees never do harm. In boosting, the **number of rounds is a real knob**. Choose it with validation data: stop when the validation error no longer falls (*early stopping*).\n\nWith clean labels, boosting is often surprisingly robust, and hardly gets worse even after hundreds of rounds."}},
                {"id": "u-exp", "type": "callout",
                 "data": {"variant": "definition", "label": "What AdaBoost really minimizes",
                          "body": "Behind the recipe with the weights, there's an ordinary loss function, the **[[exponential loss]]**:\n\n$$L = \\sum_i e^{-y_i F(\\mathbf{x}_i)}.$$\n\n$y F$ is the same quantity as in the SVM (B3.3): positive on the correct side, negative on the wrong one. In each round, AdaBoost adds the stump and the $\\alpha$ that lower this sum the most. And the weight of an example is nothing else than its current loss, divided by the sum!\n\nThis view opens a door: why not take *another* loss? That's **gradient boosting**, the topic of the next chapter."}},
                {"id": "u-viz-exp", "type": "visualizer", "title": "How hard is a mistake punished?",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -3, "max": 3, "label": "label times score"},
                     "y": {"min": 0, "max": 12, "label": "loss"},
                     "params": [{"name": "m", "min": -2.4, "max": 3, "step": 0.1, "value": -1, "label": "one example"}],
                     "functions": [{"expr": "exp(0-x)", "label": "exponential (AdaBoost)", "color": PURPLE},
                                   {"expr": "log(1 + exp(0-x))/log(2)", "label": "logistic regression", "color": ORANGE},
                                   {"expr": "(1 - x + abs(1 - x))/2", "label": "hinge (SVM)", "color": GREY, "dashed": True}],
                     "points": [{"x": "m", "y": "exp(0-m)", "label": "exponential", "color": PURPLE}, {"x": "m", "y": "log(1 + exp(0-m))/log(2)", "label": "logistic", "color": ORANGE}],
                     "instructions": "Move the example to the left, further and further onto the wrong side. The logistic and the hinge loss grow in a nearly straight line, but the exponential loss explodes. At $-2.4$, it's already at 11. So one single stubborn example can demand nearly all the attention."}}},
                {"id": "u-counter", "type": "counterexample", "title": "The teacher who believes in typing errors",
                 "meta": {"misconception": "AdaBoost concentrates on the difficult cases, and that's always good.",
                          "correction": "What if the \"difficult\" case is simply a wrong label? Someone ordered chai, and the helper typed in coffee. No sensible rule gets this customer right. So he's heavy again and again, and many stumps are built mainly for him. In the code of the next stage, one wrong label among 20 takes up to half of the total attention, instead of a twentieth. So clean your labels before boosting, look at the examples with the largest weights (they're often errors!), or use a more patient loss, as in gradient boosting."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "A stump has the weighted error $0.2$. What's its say $\\alpha$? (2 or 3 decimals)",
                          "format": "numeric", "answer": "0.693", "tolerance": 0.005,
                          "explanation": "$\\frac12\\ln\\frac{0.8}{0.2} = \\frac12\\ln 4 \\approx 0.693$."}},
                {"id": "u-table", "type": "comparison", "title": "Forest or boosting?",
                 "data": {"headers": ["", "Random forest", "AdaBoost"],
                          "items": [["The models work", "side by side", "one after another"],
                                    ["Single model", "deep tree", "stump or small tree"],
                                    ["Mainly lowers", "the variance", "the bias"],
                                    ["Each model sees", "a random sample", "all examples, with weights"],
                                    ["Vote", "all equal", "weighted by quality"],
                                    ["Too many models", "no harm", "can overfit"],
                                    ["Wrong labels", "quite robust", "sensitive"]]}},
                {"id": "u-pitfall-deep", "type": "pitfall",
                 "meta": {"misconception": "If stumps work so well, deep trees must work even better in AdaBoost.",
                          "correction": "A tree without a limit has a training error of 0. Then $\\alpha$ would be infinite, and there would be no mistakes left to learn from: the boosting is over after one round. The weak learners should be *weak*: stumps, or trees with a depth of 2 or 3. With depth 1, by the way, each model sees only one feature. If features only matter in combination (B3.5), you need at least depth 2."}},
                {"id": "u-pitfall-prob", "type": "pitfall",
                 "meta": {"misconception": "A high score $F(\\mathbf{x})$ means that the model is right with a high probability.",
                          "correction": "The score keeps growing with each round, even if nothing new is learned. That's why AdaBoost's probabilities are usually distorted. The order is fine: a higher score is more certain than a lower one. For real probabilities, calibrate with separate data, as with the SVM (B3.3)."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Where the weights come from",
                 "content": "**The derivation.** After $t - 1$ rounds, we have $F$. We look for a stump $h$ and a number $\\alpha$ that minimize\n\n$$\\sum_i e^{-y_i (F(\\mathbf{x}_i) + \\alpha h(\\mathbf{x}_i))} = \\sum_i w_i\\, e^{-\\alpha y_i h(\\mathbf{x}_i)}, \\qquad w_i = e^{-y_i F(\\mathbf{x}_i)}.$$\n\nThe weights appear all by themselves! If they add up to 1, the sum is $(1-\\varepsilon)e^{-\\alpha} + \\varepsilon e^{\\alpha}$. The smallest value is at a small $\\varepsilon$: that's step 1. The derivative with respect to $\\alpha$ is zero at $\\alpha = \\frac12\\ln\\frac{1-\\varepsilon}{\\varepsilon}$: that's step 2.\n\n**The bound for the training error.** Insert this $\\alpha$: the sum becomes $2\\sqrt{\\varepsilon(1-\\varepsilon)}$, a factor below 1 for each $\\varepsilon \\ne \\frac12$. The exponential loss is always at least as large as the number of mistakes. So the mistakes must vanish, exponentially fast.\n\n**Why it often keeps improving.** Sometimes the test error still falls when the training error is already 0. One explanation: the *margins* $y F$ keep growing, so the examples move further away from the border. That reminds you of the SVM.\n\n**More than two classes.** The variant *SAMME* adds $\\ln(K - 1)$ to the say, for $K$ classes. Then a stump only has to be better than guessing among $K$. scikit-learn uses it in `AdaBoostClassifier`.\n\nYoav Freund and Robert Schapire published AdaBoost in the mid-1990s. It answered an old question of theory: can weak models *always* be combined into a strong one? They received the Gödel Prize for it in 2003.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**The little square around your face.** In 2001, Paul Viola and Michael Jones used AdaBoost to find faces in images, in real time, on the slow computers of that time. Each stump asked a tiny question such as \"is the region of the eyes darker than the cheeks?\". For many years, this method was in a great many digital cameras.\n\n**The trick with the cascade.** The first two stumps already rule out half of the image regions. Only the promising ones get to the next, more careful questions. Doing cheap tests first is a pattern that you'll meet everywhere, for example in search engines.\n\n**The path to the champions.** AdaBoost itself is rarely the first choice today. But its idea, *learn from the mistakes so far*, lives on in gradient boosting: XGBoost, LightGBM and CatBoost, which are among the best models for tables (B4.3).\n\n**Finding errors in the data.** The examples with the largest weights are either really hard or wrongly labelled. Checking the top 50 by hand is often worth more than a week of tuning.\n\n**Hard examples in deep learning.** Showing a network the difficult cases more often (*hard example mining*) is the same idea, with the same danger: wrong labels."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "Boosting builds weak models one after another. Each concentrates on the mistakes so far.",
                     "AdaBoost does this with weights on the examples: wrong ones get heavier, right ones lighter.",
                     "After each round, the wrong examples carry exactly half of the total weight.",
                     "A stump with a small error gets a large say in the final vote.",
                     "Boosting lowers the bias. A forest lowers the variance.",
                     "Too many rounds can overfit, so choose the number with validation data.",
                     "Wrong labels are dangerous, because AdaBoost pays far too much attention to them."],
                     "formulas": ["\\alpha = \\tfrac12\\ln\\frac{1-\\varepsilon}{\\varepsilon}",
                                  "w_i \\leftarrow w_i\\, e^{-\\alpha y_i h(\\mathbf{x}_i)}",
                                  "F(\\mathbf{x}) = \\sum_t \\alpha_t h_t(\\mathbf{x})",
                                  "L = \\sum_i e^{-y_i F(\\mathbf{x}_i)}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Shift the attention",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 2, "variable": "error", "answer": "0.2"},
                                      {"atStep": 6, "variable": "heavy", "answer": "0.25"}]}},
                {"id": "r-code-boost", "type": "runnable-code", "title": "No single cut can do it, but three can",
                 "data": {"code": CODE_BOOST, "editable": True, "packages": [], "expectedOutput": OUT_BOOST}},
                {"id": "r-code-noise", "type": "runnable-code", "title": "One typing error demands attention",
                 "data": {"code": CODE_NOISE, "editable": True, "packages": [], "expectedOutput": OUT_NOISE}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["Four examples have the weights $0.4$, $0.3$, $0.2$ and $0.1$.",
                                    "The stump gets the first one wrong, and the other three right.",
                                    "One mistake in four examples: the error is $\\varepsilon = 0.25$.",
                                    "So $\\alpha = \\frac12\\ln 3 \\approx 0.55$."],
                          "errorLine": 2,
                          "explanation": "The error is *weighted*: $\\varepsilon = 0.4$. So the say is only $\\frac12\\ln 1.5 \\approx 0.20$. From the second round on, counting is no longer enough."}},
                {"id": "r-matching", "type": "matching", "title": "Match the weighted error to the reaction",
                 "data": {"left": ["$\\varepsilon = 0.01$", "$\\varepsilon = 0.35$", "$\\varepsilon = 0.5$", "$\\varepsilon = 0.9$", "$\\varepsilon = 0$"],
                          "right": ["A very large say", "A small say, but useful", "No say: stop", "A negative say: do the opposite", "The learner is too strong: boosting is over"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "If the search tries both signs of a stump, the error is never above 0.5."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "What's a weak learner?", "back": "A simple model that's a little better than chance, such as a stump."},
                     {"front": "The say of a stump", "back": "$\\frac12\\ln\\frac{1-\\varepsilon}{\\varepsilon}$"},
                     {"front": "What happens to the weights of wrong examples?", "back": "They're multiplied by $e^{\\alpha}$, so they grow."},
                     {"front": "How much do all the wrong ones weigh together after a round?", "back": "Exactly half."},
                     {"front": "What does boosting mainly lower?", "back": "The bias."},
                     {"front": "Biggest danger for AdaBoost", "back": "Wrong labels: they get far too much weight."},
                     {"front": "Which loss does it minimize?", "back": "The exponential loss $e^{-yF}$."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain the difference between a random forest and AdaBoost with the picture of the cousins and the notebook of mistakes.",
                          "minChars": 80,
                          "modelAnswer": "In a random forest, all the cousins write their own detailed rules at the same time, each from different days, and every vote counts the same. Their individual coincidences cancel out. In AdaBoost, there's one notebook: each new simple rule is made for the customers whom the earlier rules got wrong. In the end, all the rules vote too, but the more reliable ones count more.",
                          "rubric": ["Forest: independent, side by side, equal votes", "AdaBoost: one after another, based on the mistakes", "The say depends on the quality"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Three stumps have the says $0.4$, $0.5$ and $1.1$. For a customer, the first two say chai (+1), and the third says coffee (−1). What does AdaBoost say, and what would a simple majority say? What error does the third stump have, roughly?",
                 "solution": "$F = 0.4 + 0.5 - 1.1 = -0.2$: coffee. The simple majority would say chai. The third stump alone outweighs the two others. Its error: $\\frac12\\ln\\frac{1-\\varepsilon}{\\varepsilon} = 1.1$ gives $\\frac{1-\\varepsilon}{\\varepsilon} = e^{2.2} \\approx 9$, so $\\varepsilon \\approx 0.1$."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "After 200 rounds, 5 of your 2,000 training examples hold 40% of the total weight. What do you do?",
                 "solution": "First look at these five by hand. Very often, they're wrong labels, duplicates with different labels, or measurement errors: correct or remove them, and train again. If they're real but strange cases, consider whether they deserve so much attention. You can stop earlier, limit the influence with a small learning rate, or use a loss that grows more slowly, as in gradient boosting. What you shouldn't do: simply add more rounds."},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "Each round has the weighted error $\\varepsilon = 0.4$. After how many rounds is the training error guaranteed to be below 1%? Use the bound $\\left(2\\sqrt{\\varepsilon(1-\\varepsilon)}\\right)^T$.",
                 "solution": "$2\\sqrt{0.4 \\cdot 0.6} \\approx 0.9798$. We need $0.9798^T < 0.01$, so $T > \\frac{\\ln 0.01}{\\ln 0.9798} \\approx \\frac{-4.605}{-0.0204} \\approx 226$. With $\\varepsilon = 0.3$, about 53 rounds are enough. That's only a guarantee for the training data; it says nothing about new customers."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "A stump has the weighted error $0.25$. What's its say? (2 or 3 decimals)",
                     "answer": "0.549", "tolerance": 0.005, "hint": "$\\frac12\\ln 3$"},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "Three stumps have the says $0.4$, $0.7$ and $0.9$. They vote $+1$, $+1$ and $-1$. What's the score $F$?",
                     "answer": "0.2", "tolerance": 0.001, "hint": "$0.4 + 0.7 - 0.9$"},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "Four examples have equal weights. The stump gets one wrong. What's the new weight of each *right* example, after dividing by the sum? (3 decimals)",
                     "answer": "0.167", "tolerance": 0.001, "hint": "The right ones share half of the weight."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "By which factor does the bound for the training error shrink in a round with $\\varepsilon = 0.2$?",
                     "answer": "0.8", "tolerance": 0.001, "hint": "$2\\sqrt{0.2 \\cdot 0.8}$"},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "The weights are $0.1$, $0.2$, $0.3$ and $0.4$. The stump gets the first and the third example wrong. What's the weighted error?",
                     "answer": "0.4", "tolerance": 0.001, "hint": "Add the weights of the wrong ones."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `new_weights(weights, right)`: one AdaBoost update. `right` is a list of booleans. Return the new weights (sum 1), rounded to 3 decimals.",
                     "initialCode": "def new_weights(weights, right):\n    # TODO\n    pass\n\nprint(new_weights([0.2] * 5, [True, True, True, True, False]))",
                     "solution": "def new_weights(weights, right):\n    error = sum(w for w, r in zip(weights, right) if not r)\n    factor = ((1 - error) / error) ** 0.5\n    new = [w / factor if r else w * factor for w, r in zip(weights, right)]\n    return [round(w / sum(new), 3) for w in new]\n\nprint(new_weights([0.2] * 5, [True, True, True, True, False]))",
                     "expected": "[0.125, 0.125, 0.125, 0.125, 0.5]",
                     "tests": "assert new_weights([0.2] * 5, [True, True, True, True, False]) == [0.125, 0.125, 0.125, 0.125, 0.5]\nassert new_weights([0.4, 0.3, 0.2, 0.1], [False, True, True, True]) == [0.5, 0.25, 0.167, 0.083], 'use the weighted error'\nassert new_weights([0.1, 0.1, 0.8], [False, False, True]) == [0.25, 0.25, 0.5]",
                     "hints": ["$e^{\\alpha} = \\sqrt{\\frac{1-\\varepsilon}{\\varepsilon}}$"]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `team_vote(says, votes)`: the final decision, +1 or −1 (a score of 0 counts as +1).",
                     "initialCode": "def team_vote(says, votes):\n    # TODO\n    pass\n\nprint(team_vote([0.4, 0.5, 1.1], [1, 1, -1]))",
                     "solution": "def team_vote(says, votes):\n    score = sum(a * v for a, v in zip(says, votes))\n    return 1 if score >= 0 else -1\n\nprint(team_vote([0.4, 0.5, 1.1], [1, 1, -1]))",
                     "expected": "-1",
                     "tests": "assert team_vote([0.4, 0.5, 1.1], [1, 1, -1]) == -1, 'the majority is overruled by a reliable stump'\nassert team_vote([0.4, 0.8, 1.1], [1, 1, -1]) == 1\nassert team_vote([1, 1], [1, -1]) == 1, 'a score of 0 counts as +1'\nassert team_vote([-0.5], [1]) == -1, 'a negative say turns the vote around'",
                     "hints": ["Multiply each vote by its say, and add."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Why does AdaBoost use such simple models as stumps?",
                     "options": ["Because it needs models that never make mistakes", "Because it lowers the bias step by step, and simple models leave something to correct in each round", "Because stumps have a high variance", "Because trees can't use weights"], "correctAnswer": 1,
                     "explanation": "A model that already gets everything right in training leaves no mistakes to learn from."},
                    {"id": "pcon-2", "question": "Can you train the stumps of AdaBoost on 16 computers at the same time?",
                     "options": ["Yes, like a random forest", "Yes, but only for regression", "Only with 16 features", "No: each round needs the weights from the round before"], "correctAnswer": 3,
                     "explanation": "Only the search *within* a round can be shared, for example one feature per computer."},
                    {"id": "pcon-3", "question": "Your labels come from tired helpers, and about 15% are wrong. What do you try first?",
                     "options": ["A random forest", "AdaBoost with 1,000 stumps", "AdaBoost with deep trees", "A hard-margin SVM"], "correctAnswer": 0,
                     "explanation": "Averaging is robust against single wrong labels. AdaBoost and the hard margin give them far too much power."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements about AdaBoost are true? Select all.",
             "options": ["Wrongly classified examples get more weight", "All the stumps have the same say", "The models are trained one after another", "It's especially robust against wrong labels", "It minimizes the exponential loss"],
             "correctAnswer": [0, 2, 4],
             "explanation": "The say depends on the error, and wrong labels are its greatest weakness."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "The weights are $0.5$, $0.2$, $0.2$ and $0.1$. The stump gets the second and the fourth example wrong. What's the weighted error?",
             "correctAnswer": "0.3", "tolerance": 0.001,
             "explanation": "$0.2 + 0.1 = 0.3$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "As in a random forest, more models can never do harm in boosting.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: with noisy data, boosting can overfit. The number of rounds must be chosen."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "Stumps with the says $1.0$, $0.6$ and $0.7$ vote $-1$, $+1$ and $+1$. What's the score $F$?",
             "correctAnswer": "0.3", "tolerance": 0.001,
             "explanation": "$-1.0 + 0.6 + 0.7 = 0.3$: positive, so $+1$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "A stump has the weighted error 50%. Why does it get no say?",
             "options": ["It's too complicated", "It has overfitted", "Its threshold is wrong", "It's no better than flipping a coin, so its vote contains no information"], "correctAnswer": 3,
             "explanation": "$\\frac12\\ln 1 = 0$."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "A stump had the weighted error $0.2$. After the update, how much do all the wrongly classified examples weigh together?",
             "correctAnswer": "0.5", "tolerance": 0.001,
             "explanation": "Always exactly half, whatever the error was."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "In this AdaBoost, every round finds the same stump. Why?",
             "code": "w = np.full(n, 1 / n)\nfor _ in range(50):\n    stump, error = best_stump(X, y, w)\n    model.append((say(error), stump))",
             "options": ["50 rounds are too few", "The weights are never changed, so each round solves the same problem", "`say` must come before `best_stump`", "`X` must be scaled"], "correctAnswer": 1,
             "explanation": "`w = reweight(w, alpha, y, stump_predict(stump, X))` is missing at the end of the loop."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "The validation error of AdaBoost: 18% after 50 rounds, 14% after 150, 17% after 1,000. The training error is 0 from round 300 on. What do you do?",
             "options": ["Take 1,000 rounds, because the training error is 0", "Use deeper trees", "Stop at about 150 rounds, and check the labels", "Add more features"], "correctAnswer": 2,
             "explanation": "After that, the team learns coincidences and wrong labels."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps of one AdaBoost round.",
             "items": ["Raise the weights of the wrong examples, and lower those of the right ones", "Find the stump with the smallest weighted error", "Divide the weights by their sum", "Compute the say from the error"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Search, rate, reweight, normalize."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"What's the difference between bagging and boosting?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Bagging trains strong, deep models independently on random samples and averages them: mainly less variance",
                               "Boosting trains weak models one after another, each concentrating on the mistakes so far, and weights their votes: mainly less bias",
                               "Boosting can overfit with too many rounds and suffers from wrong labels; bagging is robust and easy to run in parallel"],
             "explanation": "Side by side or one after another, variance or bias, robust or sensitive."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**A team of simple rules.** Do you remember the coffee drinkers around the fan in the middle of the square (B3.4)? There, you needed a kernel. Now solve the same problem with nothing but questions like \"is he standing further to the right than 1.4?\".\n\n1. `stump_predict` and `best_stump`: one question, but with weighted mistakes.\n2. `say`, `reweight` and `adaboost`: learn from the mistakes, round after round.\n3. `score`, `predict` and `staged_errors`: let the team vote, and watch it grow.\n\nLook at the first four stumps in the output. Where do they cut? (`> -inf` means: the same answer for everybody.) 5% of the people stand in the wrong place on purpose. What does the test error say about 100 rounds compared with 25?",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "One question", "description": "The best stump for weighted examples.", "tests": M1_TESTS},
                {"id": "m2", "title": "Learn from mistakes", "description": "Say, new weights, next round.", "tests": M2_TESTS},
                {"id": "m3", "title": "Let the team vote", "description": "Weighted votes, round by round.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
assert close(al(0.4), 0.203) and close(math.exp(2.2), 9.03, 0.01) and close(math.log(0.01) / math.log(bound(0.4)), 225.6, 0.5) and 52 < math.log(0.01) / math.log(bound(0.3)) < 54
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], (_q["id"], run(_q["solution"]))

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
