"""
Generates B2.5 "Logistic Regression" (topics as in ISLP Ch. 4 and Geron Ch. 4, written in our own words).

Run from the repo root:
    python3 scripts/content/linear-models/b2_5_logistic_regression.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "linear-models", "chapters", "05-logistic-regression.json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
sig = lambda z: 1 / (1 + math.exp(-z))
assert sig(0) == 0.5 and round(sig(2), 2) == 0.88 and round(sig(-2), 2) == 0.12 and -4 + 2 * 3 == 2 and round(math.exp(2), 1) == 7.4
assert round(0.88 / 0.12, 1) == 7.3 and round(math.log(4), 2) == 1.39 and abs(0.8 / 0.2 - 4) < 1e-9
assert round(math.log(2), 2) == 0.69 and round(1 * 2 / (1 * 2 + 1), 2) == 0.67 and round(9 * 2 / (9 * 2 + 1), 2) == 0.95
assert round(-math.log(0.9), 2) == 0.11 and round(-math.log(0.5), 2) == 0.69 and round(-math.log(0.1), 2) == 2.30 and round(-math.log(0.01), 1) == 4.6
assert round(-math.log(sig(1)), 2) == 0.31                      # after one step in the worked example
assert 0.75 / 0.25 == 3 and 4 / 5 == 0.8 and 6 - 2 * 1 == 4 and abs((0.8 - 1) * 5 + 1) < 1e-12
assert round(0.99 * 0.01, 2) == 0.01

TRACE_CODE = """w, b, lr = 0.0, 0.0, 2
p1 = 1 / (1 + 2.718281828**(w - b))
p2 = 1 / (1 + 2.718281828**(-w - b))
dw = ((p1 - 0) * (-1) + (p2 - 1) * 1) / 2
db = ((p1 - 0) + (p2 - 1)) / 2
w = w - lr * dw
b = b - lr * db"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": dict(ns)})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[1]["vars"]["p1"] == 0.5 and TRACE[3]["vars"]["dw"] == -0.5 and TRACE[5]["vars"]["w"] == 1.0 and TRACE[6]["vars"]["b"] == 0.0
for step, note in zip(TRACE, [
        "Two customers: x = −1 didn't come back (0), and x = 1 did (1).",
        "Customer 1: the score is 0, so the probability is 0.5. The truth is 0.",
        "Customer 2: also 0.5. The truth is 1.",
        "Error times input, averaged: (0.5 · (−1) + (−0.5) · 1) / 2.",
        "The two errors cancel, so b stays where it is.",
        "w grows: larger x now means a higher probability.",
        "With w = 1, the probabilities are 0.27 and 0.73."]):
    step["note"] = note
assert round(sig(-1), 2) == 0.27 and round(sig(1), 2) == 0.73

CODE_LINE = """import math

visits = [1, 2, 3, 4, 5, 6, 7, 8]           # visits in the first month
stays =  [0, 0, 0, 0, 1, 1, 1, 1]           # still a customer after a year?

def line(x, y):
    n, mx, my = len(x), sum(x) / len(x), sum(y) / len(y)
    w = sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)
    return w, my - w * mx

def logistic(x, y, lam=0.01):
    w = b = 0.0
    m = sum(x) / len(x)                     # centre x, so that training is fast
    for _ in range(20000):
        e = [1 / (1 + math.exp(-(w * (a - m) + b))) - t for a, t in zip(x, y)]
        w -= 0.1 * (sum(v * (a - m) for v, a in zip(e, x)) / len(x) + lam * w)
        b -= 0.1 * sum(e) / len(x)
    return w, b - w * m

for name, x, y in [('8 customers', visits, stays), ('plus one fan with 40 visits', visits + [40], stays + [1])]:
    w, b = line(x, y)
    v, c = logistic(x, y)
    print(name)
    print(f'  straight line: border at {(0.5 - b) / w:5.2f} visits, prediction for 40 visits: {w * 40 + b:5.2f}')
    print(f'  logistic:      border at {-c / v:5.2f} visits, prediction for 40 visits: {1 / (1 + math.exp(-(v * 40 + c))):5.2f}')"""

CODE_SEP = """import math

x = [-3, -2, -1, 1, 2, 3]                   # perfectly separated by 0
y = [0, 0, 0, 1, 1, 1]

def train(steps, lam):
    w = 0.0
    for _ in range(steps):
        p = [1 / (1 + math.exp(-w * a)) for a in x]
        w -= 0.5 * (sum((q - t) * a for q, t, a in zip(p, y, x)) / 6 + lam * w)
    return w

print('   steps   weight without penalty   weight with penalty 0.05   p at x = 0.5')
for steps in [10, 100, 1000, 10000, 100000]:
    a, b = train(steps, 0), train(steps, 0.05)
    print(f'{steps:>8}   {a:>22.2f}   {b:>24.2f}   {1 / (1 + math.exp(-a / 2)):.3f} / {1 / (1 + math.exp(-b / 2)):.3f}')"""

OUT_LINE, OUT_SEP = run(CODE_LINE), run(CODE_SEP)
print(OUT_LINE, OUT_SEP, sep="\n")

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np


def sigmoid(z):
    # TODO: 1 / (1 + e^(-z)) for arrays. It must also work for z = 1000 and z = -1000 without an overflow.
    # Hint: with s = e^(-|z|), the result is 1 / (1 + s) for z >= 0, and s / (1 + s) for z < 0.
    pass


def log_loss(y, z):
    # TODO: the mean log-loss, computed directly from the SCORES z (not from probabilities). For one example:
    #   max(z, 0) - y * z + log(1 + e^(-|z|))
    pass


def gradient(w, b, X, y, lam=0.0):
    # TODO: error = p - y. Return (X^T error / n + lam * w, mean error).
    pass


def fit(X, y, lr=1.0, steps=2000, lam=0.0):
    # TODO: gradient descent from w = 0, b = 0. Return (w, b).
    pass


def predict(w, b, X, threshold=0.5):
    # TODO: 1 where the probability is at least the threshold, otherwise 0
    pass


def boundary(w, b, x1, threshold=0.5):
    # TODO: two features. For given values x1, return the x2 at which the probability is exactly the threshold.
    # There, w1 * x1 + w2 * x2 + b = log(threshold / (1 - threshold)).
    pass


def odds_factor(w, change=1.0):
    # TODO: by which factor do the odds change if this feature grows by `change`?
    pass


rng = np.random.default_rng(1)
n = 300
X = rng.normal(size=(n, 2))                                    # scaled: visits per month, waiting time
y = (rng.random(n) < 1 / (1 + np.exp(-(0.5 + 1.5 * X[:, 0] - 1.0 * X[:, 1])))).astype(float)
result = fit(X, y)
if result:
    w, b = result
    print("weights", np.round(w, 2), "intercept", round(b, 2), " (true: 1.5, -1.0 and 0.5)")
    print("log-loss:", log_loss(y, X @ w + b), " baseline:", log_loss(y, np.full(n, np.log(y.mean() / (1 - y.mean())))))
    print("accuracy:", np.mean(predict(w, b, X) == y))
    print("one more unit of visits multiplies the odds by", odds_factor(w[0]))
    print("one more unit of waiting multiplies the odds by", odds_factor(w[1]))
    print("border for x1 = -1, 0, 1:", boundary(w, b, [-1, 0, 1]))
'''
M1_TESTS = """import numpy as np
_s = sigmoid(np.array([0.0, 2.0, -2.0]))
assert _s is not None, 'sigmoid returns nothing yet'
assert np.allclose(_s, [0.5, 1 / (1 + np.exp(-2)), 1 / (1 + np.exp(2))])
with np.errstate(over='raise', invalid='raise', divide='raise'):
    try:
        _s = sigmoid(np.array([1000.0, -1000.0]))
    except FloatingPointError:
        raise AssertionError('overflow: only compute e to a negative power')
assert _s[0] == 1 and _s[1] == 0
_l = log_loss(np.array([1, 0]), np.array([0.0, 0.0]))
assert _l is not None, 'log_loss returns nothing yet'
assert abs(_l - np.log(2)) < 1e-12
_y, _z = np.array([1, 0, 1, 0]), np.array([1.5, -0.3, -2.0, 4.0])
_p = 1 / (1 + np.exp(-_z))
assert abs(log_loss(_y, _z) + np.mean(_y * np.log(_p) + (1 - _y) * np.log(1 - _p))) < 1e-10
assert abs(log_loss(np.array([0, 1]), np.array([800.0, 800.0])) - 400) < 1e-9, 'a very confident mistake costs 800, not infinity: do not go through the probabilities'"""
M2_TESTS = """import numpy as np
_X, _y = np.array([[-1.0], [1.0]]), np.array([0.0, 1.0])
_g = gradient(np.zeros(1), 0.0, _X, _y)
assert _g is not None, 'gradient returns nothing yet'
assert np.allclose(_g[0], [-0.5]) and abs(_g[1]) < 1e-12, 'error = p - y, and divide by the number of examples'
_r = np.random.default_rng(0)
_X, _w = _r.normal(size=(30, 3)), _r.normal(size=3)
_y = (_r.random(30) < 0.5).astype(float)
_J = lambda w, b: log_loss(_y, _X @ w + b) + 0.35 * np.sum(w ** 2)
_n = [(_J(_w + 1e-5 * e, 0.4) - _J(_w - 1e-5 * e, 0.4)) / 2e-5 for e in np.eye(3)]
_g = gradient(_w, 0.4, _X, _y, lam=0.7)
assert np.allclose(_g[0], _n, atol=1e-7), 'gradient check failed: the penalty is lam / 2 * sum of w^2'
assert abs(_g[1] - (_J(_w, 0.4 + 1e-5) - _J(_w, 0.4 - 1e-5)) / 2e-5) < 1e-7, 'the intercept is not punished'
_y = (_X @ np.array([1.0, -1.0, 0.0]) + _r.logistic(size=30) > 0).astype(float)
_f = fit(_X, _y, lr=1.0, steps=3000, lam=0.05)
assert _f is not None, 'fit returns nothing yet'
_g = gradient(_f[0], _f[1], _X, _y, lam=0.05)
assert np.linalg.norm(_g[0]) < 1e-6 and abs(_g[1]) < 1e-6, 'after 3000 steps, the gradient should have vanished'
_f = fit(np.array([[-1.0], [1.0]]), np.array([0.0, 1.0]), lr=2.0, steps=1)
assert np.allclose(_f[0], [1.0]) and abs(_f[1]) < 1e-12, 'one step from w = 0 and b = 0'"""
M3_TESTS = """import numpy as np
_w, _b = np.array([2.0, 1.0]), -6.0
_p = predict(_w, _b, np.array([[1.0, 4.0], [1.0, 3.9], [3.0, 3.0]]))
assert _p is not None, 'predict returns nothing yet'
assert list(_p) == [1, 0, 1], 'exactly on the border counts as 1'
assert list(predict(_w, _b, np.array([[1.0, 5.0], [1.0, 7.0]]), threshold=0.9)) == [0, 1], 'use the threshold'
_c = boundary(_w, _b, [0.0, 1.0, 3.0])
assert _c is not None, 'boundary returns nothing yet'
assert np.allclose(_c, [6, 4, 0]), 'solve 2 * x1 + x2 - 6 = 0 for x2'
_c = boundary(np.array([1.0, -2.0]), 0.5, [0.0, 2.0], threshold=0.8)
assert np.allclose(sigmoid(np.array([0.0, 2.0]) - 2 * _c + 0.5), 0.8), 'on this line, the probability must be exactly the threshold'
_o = odds_factor(0.0)
assert _o is not None, 'odds_factor returns nothing yet'
assert _o == 1 and abs(odds_factor(np.log(2)) - 2) < 1e-12 and abs(odds_factor(np.log(2), 3) - 8) < 1e-9 and abs(odds_factor(-1.0) - np.exp(-1)) < 1e-12"""
_ns = {}
_sol = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "05-logistic-regression.apply.py"), encoding="utf-8").read()
exec(_sol, _ns)
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)
print(run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("rng = np.random"):]))

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "lm-logistic",
    "slug": "05-logistic-regression",
    "title": "Logistic Regression",
    "glossary": [
        {"term": "logistic regression", "definition": "A linear model for yes/no targets: a weighted sum, turned into a probability by the sigmoid."},
        {"term": "score", "definition": "The weighted sum $z = \\mathbf{w}^T\\mathbf{x} + b$ before the sigmoid. Also called logit or log-odds."},
        {"term": "sigmoid", "definition": "$\\sigma(z) = \\frac{1}{1 + e^{-z}}$: turns any number into a value between 0 and 1."},
        {"term": "odds", "definition": "$\\frac{p}{1 - p}$: how many times more probable \"yes\" is than \"no\"."},
        {"term": "log-loss", "definition": "$-\\ln p$ of the class that really occurred. Confident mistakes are very expensive. Also called binary cross-entropy."},
        {"term": "decision boundary", "definition": "The points at which the model switches from \"no\" to \"yes\". For logistic regression, it's a line or a plane."},
        {"term": "linearly separable", "definition": "There's a line (or plane) with all examples of one class on one side and all of the other class on the other side."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "130 Percent Sure",
                 "content": "Will a new customer become a regular? Meena's niece has data: visits in the first month, and whether the person was still coming after a year. Yes = 1, no = 0.\n\nShe does what she knows best and fits a line. For someone with 12 visits, it says $1.3$. \"I'm 130 percent sure that he'll come back,\" she announces proudly. For someone with a single visit, she's *minus* 20 percent sure.\n\nMeena raises an eyebrow. \"And what does minus 20 percent sure look like?\"\n\nA probability must lie between 0 and 1. A line doesn't know that. We need a small extra part that bends the line gently between 0 and 1. The result is **logistic regression**. In spite of its name, it's a method for *classification*, and the most widely used one of all."},
                {"id": "u-model", "type": "callout",
                 "data": {"variant": "definition", "label": "The model in two steps",
                          "body": "**[[logistic regression]]** works like this:\n\n1. **[[score]]:** a weighted sum, as always: $z = \\mathbf{w}^T\\mathbf{x} + b$. It can be any number.\n2. **[[sigmoid]]:** squeeze it between 0 and 1:\n\n$$p = \\sigma(z) = \\frac{1}{1 + e^{-z}}.$$\n\n$p$ is the probability of class 1.\n\n- $z = 0$ gives $p = 0.5$: undecided.\n- $z = 2$ gives $p \\approx 0.88$, and $z = -2$ gives $0.12$.\n- Large scores come close to 1, and very negative ones close to 0, but they never get there."}},
                {"id": "u-viz-sig", "type": "visualizer", "title": "Shape the curve",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 9, "label": "visits in the first month"},
                     "y": {"min": -0.05, "max": 1.05, "label": "probability of coming back"},
                     "params": [{"name": "w", "min": -3, "max": 5, "step": 0.1, "value": 1, "label": "weight w"},
                                {"name": "m", "min": 1, "max": 8, "step": 0.1, "value": 3, "label": "border −b/w"}],
                     "functions": [{"expr": "1/(1 + exp(-w*(x - m)))", "label": "σ(wx + b)", "color": PURPLE}],
                     "points": [{"x": "1", "y": "0", "color": ORANGE}, {"x": "2", "y": "0", "color": ORANGE}, {"x": "3", "y": "0", "color": ORANGE}, {"x": "4", "y": "0", "color": ORANGE},
                                {"x": "5", "y": "1", "color": BLUE}, {"x": "6", "y": "1", "color": BLUE}, {"x": "7", "y": "1", "color": BLUE}, {"x": "8", "y": "1", "color": BLUE},
                                {"x": "m", "y": "0.5", "label": "border", "color": GREY}],
                     "instructions": "Orange customers stayed away, and blue ones came back. Move the border between them. Then change the weight: a small one gives a gentle slope (\"hard to say\"), a large one a sharp step (\"I'm certain\"), and a negative one turns the curve round. Which weight fits these eight points best? The answer comes further down, and it's surprising."}}},
                {"id": "u-we", "type": "worked-example", "title": "From visits to a probability",
                 "data": [
                     {"label": "The model", "content": "$z = 2x - 4$, where $x$ is the number of visits."},
                     {"label": "Two visits", "content": "$z = 0$, so $p = 0.5$. This is the border."},
                     {"label": "Three visits", "content": "$z = 2$, so $p = \\frac{1}{1 + e^{-2}} \\approx 0.88$."},
                     {"label": "One visit", "content": "$z = -2$, so $p \\approx 0.12$. The curve is symmetric: $\\sigma(-z) = 1 - \\sigma(z)$."}],
                 "meta": {"insight": "The sign of the score decides the class, and its size tells how sure the model is."}},
                {"id": "u-odds", "type": "callout",
                 "data": {"variant": "theorem", "label": "What the weights mean: odds",
                          "body": "The **[[odds]]** compare \"yes\" with \"no\": $\\frac{p}{1 - p}$. For $p = 0.8$, they are $\\frac{0.8}{0.2} = 4$, \"four to one\". In logistic regression,\n\n$$\\ln\\frac{p}{1 - p} = z = \\mathbf{w}^T\\mathbf{x} + b.$$\n\nSo the score is the **logarithm of the odds**. If a feature grows by 1 (and the others stay the same), the odds are multiplied by $e^{w}$.\n\nExample: $w = 0.69$ means $e^{0.69} \\approx 2$, so the odds double. From $p = 0.5$ (1 to 1) you get to $0.67$ (2 to 1). From $p = 0.9$ (9 to 1), you only get to $0.95$ (18 to 1). The same weight changes the *probability* by a different amount each time.",
                          "proof": "From $p = \\frac{1}{1 + e^{-z}}$ it follows that $1 - p = \\frac{e^{-z}}{1 + e^{-z}}$. The ratio is $\\frac{p}{1 - p} = e^{z}$. Take the logarithm. If $x_j$ grows by 1, then $z$ grows by $w_j$, and $e^z$ is multiplied by $e^{w_j}$."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: scores, odds, probabilities",
                 "data": {"steps": [
                     {"content": "A model says $z = x - 3$."},
                     {"blank": True, "prompt": "The score for $x = 3$ is $\\;?$", "format": "numeric", "answer": "0"},
                     {"blank": True, "prompt": "So the probability is $\\;?$", "format": "numeric", "answer": "0.5"},
                     {"blank": True, "prompt": "Another customer has the odds 3 to 1. His probability is $\\frac{3}{3 + 1} = \\;?$", "format": "numeric", "answer": "0.75"}],
                     "explanation": "From odds $o$ to a probability: $p = \\frac{o}{1 + o}$."}},
                {"id": "u-loss", "type": "callout",
                 "data": {"variant": "definition", "label": "The loss: how surprised are you?",
                          "body": "Which weights are the best? Those under which the observed answers are most probable: maximum likelihood (B1.4). The negative logarithm of this is the **[[log-loss]]**:\n\n$$\\ell = \\begin{cases} -\\ln p & \\text{if } y = 1 \\\\ -\\ln(1 - p) & \\text{if } y = 0 \\end{cases}$$\n\nSuppose the customer comes back ($y = 1$). The model had said:\n\n- $p = 0.9$: loss $0.11$. Well done.\n- $p = 0.5$: loss $0.69$. No idea.\n- $p = 0.1$: loss $2.30$. Wrong.\n- $p = 0.01$: loss $4.6$. Very sure and completely wrong: very expensive.\n\nIn one line: $\\ell = -\\big(y\\ln p + (1 - y)\\ln(1 - p)\\big)$. You know it from A5.11 as cross-entropy."}},
                {"id": "u-viz-loss", "type": "visualizer", "title": "What a wrong score costs",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -6, "max": 6, "label": "score z (the truth is \"yes\")"},
                     "y": {"min": 0, "max": 6, "label": "loss"},
                     "params": [{"name": "z", "min": -6, "max": 6, "step": 0.1, "value": -4, "label": "your score"}],
                     "functions": [{"expr": "log(1 + exp(-x))", "label": "log-loss", "color": PURPLE},
                                   {"expr": "(1 - 1/(1 + exp(-x)))^2", "label": "squared error (1 − p)²", "color": GREY, "dashed": True}],
                     "points": [{"x": "z", "y": "log(1 + exp(-z))", "color": PURPLE}, {"x": "z", "y": "(1 - 1/(1 + exp(-z)))^2", "color": GREY}],
                     "instructions": "The truth is \"yes\", so positive scores are good. At $z = -4$, the model is very wrong. Look at the *slope* there: the log-loss pushes hard towards the right. The squared error is nearly flat, so gradient descent would hardly move, precisely where the mistake is worst. The purple curve is also convex, and the grey one isn't."}}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "For linear regression, the gradient was \"(prediction − truth) × input, averaged\". What does it look like for logistic regression with the log-loss?",
                 "data": {"options": ["Much more complicated, with $e^{-z}$ in it", "Exactly the same, with $p$ as the prediction", "It has no gradient, because the target is 0 or 1", "It's the square of the linear one"],
                          "answer": "Exactly the same, with p as the prediction.",
                          "explanation": "$\\frac{\\partial \\ell}{\\partial w_j} = (p - y)\\,x_j$. The slope of the sigmoid cancels against a part of the logarithm. That's no coincidence, but the reason why these two belong together."}},
                {"id": "u-grad", "type": "callout",
                 "data": {"variant": "theorem", "label": "The gradient",
                          "body": "$$\\nabla_{\\mathbf{w}} L = \\frac1N \\sum_i (p_i - y_i)\\,\\mathbf{x}_i, \\qquad \\frac{\\partial L}{\\partial b} = \\frac1N \\sum_i (p_i - y_i).$$\n\nThere's no closed formula for the best weights, because $p_i$ depends on them in a nonlinear way. But the loss is **convex**. So gradient descent (B2.2) reliably finds the only minimum. Standardize the features first, as always.",
                          "proof": "With $y = 1$, $\\ell = \\ln(1 + e^{-z})$, so $\\frac{d\\ell}{dz} = \\frac{-e^{-z}}{1 + e^{-z}} = p - 1$. With $y = 0$, $\\ell = \\ln(1 + e^{z})$, so $\\frac{d\\ell}{dz} = p$. Both are $p - y$. Since $\\frac{\\partial z}{\\partial w_j} = x_j$, the chain rule gives the result. The second derivative with respect to $z$ is $p(1 - p) \\ge 0$, so the loss is convex."}},
                {"id": "u-we-step", "type": "worked-example", "title": "One training step",
                 "data": [
                     {"label": "Data", "content": "Two customers with a scaled feature: $x = -1$ with $y = 0$, and $x = 1$ with $y = 1$. We start at $w = 0$, $b = 0$."},
                     {"label": "Predictions", "content": "Both scores are 0, so both probabilities are $0.5$. The loss is $\\ln 2 \\approx 0.69$."},
                     {"label": "Gradient", "content": "The errors $p - y$ are $0.5$ and $-0.5$. For $w$: $\\frac{0.5 \\cdot (-1) + (-0.5) \\cdot 1}{2} = -0.5$. For $b$: 0."},
                     {"label": "Step", "content": "With the learning rate 2: $w = 1$. The probabilities are now $0.27$ and $0.73$, and the loss is $0.31$."}],
                 "meta": {"insight": "Same recipe as before (error times input), only with a sigmoid in between."}},
                {"id": "u-bound", "type": "callout",
                 "data": {"variant": "key-idea", "label": "The decision boundary is a straight line",
                          "body": "If we say \"yes\" from $p \\ge 0.5$ on, the border lies where $z = 0$:\n\n$$\\mathbf{w}^T\\mathbf{x} + b = 0.$$\n\nWith two features, that's a **line**, and with more, a plane. This is the **[[decision boundary]]**. The vector $\\mathbf{w}$ is perpendicular to it and points towards class 1.\n\nExample: $2x_1 + x_2 - 6 = 0$. For $x_1 = 1$, the border is at $x_2 = 4$.\n\nWith another threshold (B1.6), the line moves parallel to itself. The sigmoid is curved, but the border isn't: logistic regression is a *linear* classifier."}},
                {"id": "u-viz-bound", "type": "visualizer", "title": "Where the line is enough, and where it isn't",
                 "data": {"lens": "boundary-painter", "visualizerData": {
                     "dataset": "blobs", "seed": 3, "models": ["logistic"], "allowDrawing": True,
                     "instructions": "The colour shows the probability: the paler it is, the less sure the model. The dark line marks the border, $p = 0.5$. Click to add points of one class on the wrong side: the border turns a little, and the pale zone around it gets wider. One single point far away on its *own* side changes hardly anything, because the model already had it right."}}},
                {"id": "u-viz-circ", "type": "visualizer", "title": "A ring around a centre: hopeless for a line",
                 "data": {"lens": "boundary-painter", "visualizerData": {
                     "dataset": "circles", "seed": 2, "models": ["logistic", "knn", "tree"], "params": {"knn": {"k": 5}, "tree": {"maxDepth": 5}}, "allowDrawing": True,
                     "instructions": "No straight line can separate the ring from the centre. The logistic model gives up: nearly the whole picture is dark, which means about 50% everywhere. The other models manage it. But remember B2.3: with the additional features $x_1^2$ and $x_2^2$, logistic regression can do it too. In the space of the new features, the border is still flat, and in the picture, it's a circle."}}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "A customer comes back with the probability $p = 0.8$. What are the odds?",
                          "format": "numeric", "answer": "4", "tolerance": 0.001,
                          "explanation": "$\\frac{0.8}{1 - 0.8} = 4$, \"four to one\"."}},
                {"id": "u-counter", "type": "counterexample", "title": "Perfect data breaks the model",
                 "meta": {"misconception": "If a line separates the two classes perfectly, logistic regression has an especially easy time.",
                          "correction": "Then there's *no* best weight! In the first picture, any curve with its border between 4 and 5 visits gets everything right. A steeper one makes the probabilities even more extreme and the loss even smaller. So the weights grow without end, and the model becomes absurdly certain: 100% at 5 visits, 0% at 4. The remedy is a ridge penalty (B2.4), which is why most libraries switch it on by default."}},
                {"id": "u-table", "type": "comparison", "title": "Linear and logistic regression",
                 "data": {"headers": ["", "Linear regression", "Logistic regression"],
                          "items": [["Target", "an amount", "yes or no"],
                                    ["Prediction", "$z$", "$\\sigma(z)$, a probability"],
                                    ["Loss", "squared error", "log-loss"],
                                    ["Assumed noise (B1.4)", "normal", "Bernoulli (a biased coin)"],
                                    ["Gradient", "$2(\\hat y - y)\\,\\mathbf{x}$", "$(p - y)\\,\\mathbf{x}$"],
                                    ["Solution", "a formula", "gradient descent or Newton"],
                                    ["One more unit of $x$", "adds $w$ to the prediction", "multiplies the odds by $e^w$"]]}},
                {"id": "u-pitfall-name", "type": "pitfall",
                 "meta": {"misconception": "I can use linear regression with the targets 0 and 1, and cut off at 0.5. That's the same.",
                          "correction": "It often works roughly, but it has a flaw. A loyal fan with 40 visits is an *easy* case. The line, however, tries to hit exactly 1 there as well. It tilts to reach him, and so shifts the border for all the others. Logistic regression says \"99.99%, fine\" and leaves the border where it is. You can see this in the code of the next stage."}},
                {"id": "u-pitfall-num", "type": "pitfall",
                 "meta": {"misconception": "In code, I compute $p$ with the sigmoid, and then $\\ln p$.",
                          "correction": "For $z = -800$, $e^{800}$ overflows, $p$ becomes 0, and $\\ln 0$ is $-\\infty$. After that, everything is `nan`. Compute the loss directly from the score, with a rearranged formula: $\\max(z, 0) - yz + \\ln(1 + e^{-\\lvert z\\rvert})$. That's what functions with names like `BCEWithLogitsLoss` do. Give them the *scores*, and not the probabilities."}},
                {"id": "u-imb", "type": "callout",
                 "data": {"variant": "note", "label": "Good probabilities, sensible decisions",
                          "body": "Logistic regression is trained to give honest probabilities. With an intercept and without a penalty, the average prediction on the training data is even exactly the share of positives. (That's what $\\sum_i (p_i - y_i) = 0$ says.)\n\nIf only 1% of the cases are positive, then most probabilities are small, and hardly any reaches $0.5$. That's correct! Don't bend the model. Choose the *threshold* by the costs instead (B1.6)."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Newton's method, and where the sigmoid comes from",
                 "content": "**Faster training.** The Hessian of the log-loss is\n\n$$H = \\frac1N X^T D X, \\qquad D = \\text{diag}\\big(p_i(1 - p_i)\\big).$$\n\nWith Newton's method (A6.5), each step solves a *weighted* linear regression, in which uncertain examples ($p$ near $0.5$) count the most. This is called *iteratively reweighted least squares*. It usually needs fewer than 10 steps, but no learning rate. Most libraries use relatives of it for small and medium problems.\n\n**Why the sigmoid, of all functions?** Suppose the features of both classes follow normal distributions with different means and the *same* covariance matrix. Then Bayes' rule gives\n\n$$p(y = 1 \\mid \\mathbf{x}) = \\sigma(\\mathbf{w}^T\\mathbf{x} + b)$$\n\nexactly, with $\\mathbf{w} = \\Sigma^{-1}(\\boldsymbol\\mu_1 - \\boldsymbol\\mu_0)$. So the sigmoid isn't an arbitrary choice; it appears by itself. Logistic regression needs less, though: it models only the border and makes no assumption about how the features themselves are distributed.\n\n**Standard errors.** As in linear regression, the inverse of the Hessian tells how exact the weights are: their variances are approximately on the diagonal of $(X^TDX)^{-1}$.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**The last layer.** A neural network for yes/no questions ends with exactly this: a weighted sum, a sigmoid and the log-loss. Everything before it only serves to find good features for a logistic regression (C1.2).\n\n**One neuron.** Logistic regression *is* a single neuron. If you understand this chapter, you've already understood the smallest neural network and its training.\n\n**Credit scoring.** Banks have used logistic models for decades. Each feature adds or subtracts points, and this can be explained to customers and authorities.\n\n**Medicine.** A sentence like \"this habit multiplies the odds of the illness by 2.5\" usually comes from the weight of a logistic regression. Careful when reading: odds aren't probabilities. Only for rare events are the two nearly the same.\n\n**Advertising.** \"Will this person click?\" is predicted billions of times a day, often by very large logistic models, because they're fast and give usable probabilities.\n\n**The baseline.** For every classification problem on tables, train a logistic regression first. It's surprisingly often hard to beat."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "Logistic regression = weighted sum + sigmoid. The result is a probability.",
                     "The score is the logarithm of the odds. One more unit of a feature multiplies the odds by e^w.",
                     "It's trained with the log-loss: confident mistakes are very expensive.",
                     "The gradient is again \"error times input\", and the loss is convex.",
                     "The decision boundary is a straight line or plane. For curved borders, add features.",
                     "With perfectly separated data, the weights grow without limit. Use a ridge penalty.",
                     "In code, compute the loss from the scores."],
                     "formulas": ["\\sigma(z) = \\frac{1}{1 + e^{-z}}",
                                  "\\ln\\frac{p}{1 - p} = \\mathbf{w}^T\\mathbf{x} + b",
                                  "\\ell = -y\\ln p - (1 - y)\\ln(1 - p)",
                                  "\\nabla_{\\mathbf{w}}\\ell = (p - y)\\,\\mathbf{x}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "One step of training, line by line",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 3, "variable": "dw", "answer": "-0.5"},
                                      {"atStep": 5, "variable": "w", "answer": "1.0"}]}},
                {"id": "r-code-line", "type": "runnable-code", "title": "The fan with 40 visits",
                 "data": {"code": CODE_LINE, "editable": True, "packages": [], "expectedOutput": OUT_LINE}},
                {"id": "r-code-sep", "type": "runnable-code", "title": "When the data is too perfect",
                 "data": {"code": CODE_SEP, "editable": True, "packages": [], "expectedOutput": OUT_SEP}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["In a logistic model, the feature \"loyalty card\" has the weight $0.69$.",
                                    "$e^{0.69} \\approx 2$, so the card doubles the odds.",
                                    "A customer has $p = 0.6$ without a card, so with a card he has $p = 1.2$.",
                                    "The model must be wrong, because probabilities can't be above 1."],
                          "errorLine": 2,
                          "explanation": "The *odds* double, and not the probability. $p = 0.6$ means odds of $1.5$. Doubled, that's 3, so $p = \\frac{3}{4} = 0.75$."}},
                {"id": "r-matching", "type": "matching", "title": "Match the score to its meaning",
                 "data": {"left": ["$z = 0$", "$z = 5$", "$z = -5$", "$w_j > 0$", "$w_j = 0$"],
                          "right": ["Undecided: $p = 0.5$", "Very sure: yes", "Very sure: no", "A larger $x_j$ raises the probability", "This feature has no effect in the model"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "The sign tells the direction, and the size tells the strength."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "What does the sigmoid do?", "back": "It turns any score into a value between 0 and 1."},
                     {"front": "$\\sigma(0)$", "back": "$0.5$."},
                     {"front": "What is the score $z$, in terms of $p$?", "back": "The log-odds: $\\ln\\frac{p}{1 - p}$."},
                     {"front": "What does $e^{w_j}$ tell you?", "back": "The factor for the odds if $x_j$ grows by 1."},
                     {"front": "The gradient for one example", "back": "$(p - y)\\,\\mathbf{x}$."},
                     {"front": "Which shape does the decision boundary have?", "back": "A line, or a plane with more features."},
                     {"front": "Why add a ridge penalty?", "back": "Otherwise the weights grow without limit if the classes can be separated perfectly."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain to Meena's niece why the loyal fan with 40 visits disturbs the straight line, but not the logistic curve.",
                          "minChars": 80,
                          "modelAnswer": "The line would have to predict exactly 1 for him, but if it rises steeply enough for the others, it's far above 1 at 40 visits. The squared error counts that as a big mistake, so the line becomes flatter, and the border for the normal customers moves. The logistic curve simply says \"almost 100 percent\" at 40 visits, and that's right. An example it already gets right hardly has any influence on it.",
                          "rubric": ["The line overshoots 1 and is punished for it", "So it tilts, and the border moves", "The sigmoid saturates near 1, so the fan has hardly any influence"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "A model for \"email is spam\" is $z = -3 + 2 \\cdot \\text{(contains 'free')} + 1.5 \\cdot \\text{(unknown sender)} + 0.5 \\cdot \\text{(number of links)}$. An email contains \"free\", comes from an unknown sender and has 3 links. Compute the score and the class. Which single feature could turn the decision round?",
                 "solution": "$z = -3 + 2 + 1.5 + 1.5 = 2$, so $p \\approx 0.88$: spam. Without \"free\", $z = 0$, exactly on the border. With a known sender, $z = 0.5$, which is still spam. Without links, also $0.5$. So only \"free\" brings it down to the border, and any second change would turn the decision."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "Your logistic regression reports the probabilities 0.0000 or 1.0000 for all training examples, and the weights are in the hundreds. What happened, and what do you do?",
                 "solution": "The classes can be separated perfectly, probably because there are many features and few examples. The weights grow without end. Such probabilities can't be trusted: on new data, some of these \"certain\" cases will be wrong, with a huge loss. Add a ridge penalty, and choose its strength by cross-validation with the log-loss. Also check whether a feature leaks the answer (B1.2)."},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "A newspaper writes: \"The habit doubles the odds of the illness.\" Among people without the habit, 1 in 1,000 falls ill. How many are ill among 1,000 people with the habit? And how many if the illness affected 50% of people without the habit?",
                 "solution": "Rare: the odds are $\\frac{1}{999}$. Doubled, that's $\\frac{2}{999}$, so $p \\approx 0.002$: about 2 in 1,000. For rare events, doubling the odds nearly doubles the probability. Common: the odds are 1. Doubled, 2, so $p = \\frac23$: 667 instead of 500 in 1,000. That's far from twice as many."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "The score is $z = 2x - 4$. What is it for $x = 3$?",
                     "answer": "2", "tolerance": 0.001, "hint": "Put 3 in. No sigmoid yet."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "What are the odds for $p = 0.75$?",
                     "answer": "3", "tolerance": 0.001, "hint": "$\\frac{p}{1 - p}$."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "The odds are 4 to 1. What is the probability?",
                     "answer": "0.8", "tolerance": 0.001, "hint": "$\\frac{4}{4 + 1}$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "The model says $p = 0.5$, and the truth is 1. What is the log-loss (to 3 decimals)?",
                     "answer": "0.693", "tolerance": 0.002, "hint": "$-\\ln 0.5 = \\ln 2$."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "The decision boundary is $2x_1 + x_2 - 6 = 0$. Where does it lie for $x_1 = 1$? ($x_2 = \\;?$)",
                     "answer": "4", "tolerance": 0.001, "hint": "Solve for $x_2$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `probability(weights, b, x)`: the prediction of a logistic regression for one example (two lists of the same length), rounded to 3 decimals.",
                     "initialCode": "import math\n\ndef probability(weights, b, x):\n    # TODO\n    pass\n\nprint(probability([2], -4, [3]), probability([1, -1], 0, [2, 2]))",
                     "solution": "import math\n\ndef probability(weights, b, x):\n    z = sum(w * v for w, v in zip(weights, x)) + b\n    return round(1 / (1 + math.exp(-z)), 3)\n\nprint(probability([2], -4, [3]), probability([1, -1], 0, [2, 2]))",
                     "expected": "0.881 0.5",
                     "tests": "assert probability([2], -4, [3]) == 0.881\nassert probability([2], -4, [1]) == 0.119\nassert probability([1, -1], 0, [2, 2]) == 0.5\nassert probability([0.5, 1.5, 2], -3, [3, 1, 1]) == 0.881",
                     "hints": ["First the weighted sum plus `b`, and then the sigmoid."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `new_probability(p, w)`: a feature with the weight `w` grows by 1. What does the probability `p` become? Go through the odds. Round to 3 decimals.",
                     "initialCode": "import math\n\ndef new_probability(p, w):\n    # TODO\n    pass\n\nprint(new_probability(0.6, math.log(2)))",
                     "solution": "import math\n\ndef new_probability(p, w):\n    odds = p / (1 - p) * math.exp(w)\n    return round(odds / (1 + odds), 3)\n\nprint(new_probability(0.6, math.log(2)))",
                     "expected": "0.75",
                     "tests": "import math\nassert new_probability(0.6, math.log(2)) == 0.75\nassert new_probability(0.5, math.log(2)) == 0.667\nassert new_probability(0.9, math.log(2)) == 0.947\nassert new_probability(0.3, 0) == 0.3, 'weight 0: nothing changes'\nassert new_probability(0.5, -math.log(3)) == 0.25",
                     "hints": ["odds = p / (1 − p), times $e^w$, and back with odds / (1 + odds)."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Why is the log-loss better for training than the share of wrong answers?",
                     "options": ["It's always smaller", "It's smooth and shows how sure the model was, so it has a useful gradient", "It ignores the mistakes", "It needs no probabilities"], "correctAnswer": 1,
                     "explanation": "The share of mistakes changes in jumps. A tiny change of the weights usually doesn't change it at all."},
                    {"id": "pcon-2", "question": "You raise the threshold from 0.5 to 0.8. What happens to the decision boundary?",
                     "options": ["It becomes a curve", "It turns", "It disappears", "It moves parallel to itself, towards class 1"], "correctAnswer": 3,
                     "explanation": "The border is now where $z = \\ln 4$ instead of $z = 0$: a parallel line."},
                    {"id": "pcon-3", "question": "Which data can logistic regression with the features $x_1$ and $x_2$ **not** separate?",
                     "options": ["A ring around a centre", "Two clouds next to each other", "All points above a slanted line", "All points with $x_1 > 3$"], "correctAnswer": 0,
                     "explanation": "This needs a curved border. With $x_1^2$ and $x_2^2$ as additional features, it works."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? Select all.",
             "options": ["The sigmoid turns every score into a value between 0 and 1", "Logistic regression predicts amounts, as its name says", "The log-loss of logistic regression is convex in the weights", "There's a closed formula for the best weights", "A positive weight means that a larger feature raises the probability of class 1"],
             "correctAnswer": [0, 2, 4],
             "explanation": "It's a classifier, and it's trained step by step."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "The score is $z = 2x - 6$. Which probability does the model give for $x = 3$?",
             "correctAnswer": "0.5", "tolerance": 0.001,
             "explanation": "$z = 0$, and $\\sigma(0) = 0.5$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "Because the sigmoid is a curve, the decision boundary of logistic regression is a curve as well.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: the border is where $\\mathbf{w}^T\\mathbf{x} + b$ has a fixed value. That's a straight line or a plane."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "The score is $z = 2x - 8$. At which $x$ is the decision boundary for the threshold $0.5$?",
             "correctAnswer": "4", "tolerance": 0.001,
             "explanation": "$2x - 8 = 0$, so $x = 4$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "Two models are wrong about the same customer. One said 55% and the other 99.9%. How does the log-loss treat them?",
             "options": ["Both get the same loss", "The first one gets the larger loss", "Neither gets a loss, because the loss only counts correct answers", "The second one gets a much larger loss"], "correctAnswer": 3,
             "explanation": "$-\\ln 0.45 \\approx 0.8$ against $-\\ln 0.001 \\approx 6.9$. Being sure and wrong is expensive."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "For one example, $p = 0.8$, $y = 1$ and $x = 5$. What is the derivative of the log-loss with respect to $w$?",
             "correctAnswer": "-1", "tolerance": 0.001,
             "explanation": "$(p - y)\\,x = (-0.2) \\cdot 5 = -1$. Gradient descent makes $w$ larger."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "After some steps, the loss becomes `inf` or `nan`. What's the cleanest solution?",
             "code": "p = 1 / (1 + np.exp(-z))\nloss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))",
             "options": ["Use fewer examples", "Compute the loss directly from the score `z`, for example with `np.logaddexp(0, z) - y * z`", "Replace `np.log` by `np.sqrt`", "Round `p` to whole numbers"], "correctAnswer": 1,
             "explanation": "For large $\\lvert z\\rvert$, `p` is rounded to exactly 0 or 1, and then `log(0)` appears. The rearranged formula avoids this."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "In a logistic model for \"customer leaves\", the feature \"number of complaints\" has the weight $1.1$ ($e^{1.1} \\approx 3$). What does this say?",
             "options": ["Each complaint raises the probability by 3 percentage points", "Three complaints lead to a certain loss", "Each additional complaint multiplies the odds of leaving by about 3, if the other features stay the same", "Complaints cause a third of all departures"], "correctAnswer": 2,
             "explanation": "The effect on the *probability* depends on where you start. And as always, it's a relationship, not a proof of the cause."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps of one training step for logistic regression.",
             "items": ["Subtract the truth: $p - y$", "Compute the scores $z = X\\mathbf{w} + b$", "Multiply by the inputs, average, and take a step", "Apply the sigmoid"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Score, probability, error, step."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"Explain logistic regression. Why not use linear regression for classification?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["A weighted sum goes through the sigmoid and becomes a probability; the score is the log-odds, and the decision boundary is linear",
                               "It's trained by maximum likelihood, that is with the log-loss, which is convex; the gradient is $(p - y)\\mathbf{x}$",
                               "Linear regression gives values below 0 or above 1 and is distorted by extreme but easy examples; with perfectly separable data, logistic regression needs regularization"],
             "explanation": "Model, training, comparison."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Who comes back?** You build a classifier that gives honest probabilities, and make it robust enough for real use.\n\n1. `sigmoid` and `log_loss`: so stable that even a score of 1,000 can't break them.\n2. `gradient` and `fit`: \"error times input\", with a ridge penalty. The test compares your gradient with small differences of the loss.\n3. `predict`, `boundary` and `odds_factor`: decide, find the border, and explain the weights in a language that people understand.\n\nThe data was generated with known weights. How close do you get with 300 customers?",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Stable parts", "description": "Sigmoid and log-loss without overflow.", "tests": M1_TESTS},
                {"id": "m2", "title": "Training", "description": "Gradient with a penalty, and descent.", "tests": M2_TESTS},
                {"id": "m3", "title": "Use and explain", "description": "Decisions, border, odds.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
assert -3 + 2 + 1.5 + 0.5 * 3 == 2 and round(-math.log(0.45), 1) == 0.8 and round(-math.log(0.001), 1) == 6.9 and round(math.exp(1.1)) == 3
assert abs(0.6 / 0.4 - 1.5) < 1e-9 and 3 / 4 == 0.75
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], _q["id"]

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
