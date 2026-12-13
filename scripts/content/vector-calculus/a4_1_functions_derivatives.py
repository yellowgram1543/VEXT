"""
Generates A4.1 "Functions and Derivatives" (school calculus refresher that MML Ch. 5 assumes,
written in our own words).

Run from the repo root:
    python3 scripts/content/vector-calculus/a4_1_functions_derivatives.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "vector-calculus", "chapters", "01-functions-and-derivatives.json")

PURPLE, DARK, ORANGE, BLUE = "#7B287D", "#330C2F", "#E07A5F", "#3D8BFD"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def sig(x):
    return 1 / (1 + math.exp(-x))


def central(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
T = lambda t: 25 + 70 * math.exp(-0.1 * t)  # noqa: E731
dT = lambda t: -7 * math.exp(-0.1 * t)       # noqa: E731
assert T(0) == 95 and math.isclose(central(T, 0), -7, rel_tol=1e-8) and math.isclose(central(T, 10), dT(10), rel_tol=1e-8)
assert round(dT(10), 2) == -2.58 and round((T(10) - T(0)) / 10, 2) == -4.42
# difference quotient of x^2 at 3: 6 + h
for h in (1, 0.5, 0.25, 0.1):
    assert math.isclose(((3 + h) ** 2 - 9) / h, 6 + h)
assert (3.5 ** 2 - 9) / 0.5 == 6.5 and (3.25 ** 2 - 9) / 0.25 == 6.25
# rules
assert 3 * 4 * 1 ** 3 == 12 and 5 * 2 ** 4 == 80 and 6 * 2 - 4 == 8 and 1 / 4 == 0.25
assert math.isclose(central(lambda x: 3 * x ** 4, 1), 12, rel_tol=1e-8)
assert math.isclose(central(math.log, 4), 0.25, rel_tol=1e-8) and math.isclose(central(lambda x: 5 * math.log(x), 5), 1, rel_tol=1e-8)
assert math.isclose(central(math.exp, 0), 1, rel_tol=1e-8)
# sigmoid
for x in (-6, -2, 0, 2, 6):
    assert math.isclose(central(sig, x), sig(x) * (1 - sig(x)), rel_tol=1e-6)
assert sig(0) * (1 - sig(0)) == 0.25 and round(sig(6) * (1 - sig(6)), 4) == 0.0025
assert sig(10) * (1 - sig(10)) < 5e-5
# secant slope of x^2 between 1 and 3
assert (9 - 1) / (3 - 1) == 4
# finite differences on sin at 1
fwd = lambda h: abs((math.sin(1 + h) - math.sin(1)) / h - math.cos(1))          # noqa: E731
cen = lambda h: abs((math.sin(1 + h) - math.sin(1 - h)) / (2 * h) - math.cos(1))  # noqa: E731
assert round(fwd(0.1), 3) == 0.043 and round(cen(0.1), 4) == 0.0009
assert cen(1e-5) < 1e-9 and fwd(1e-13) > 1e-4
# revenue example: R(p) = p (100 - 2p), R'(p) = 100 - 4p, best p = 25
R = lambda p: p * (100 - 2 * p)  # noqa: E731
assert R(25) == 1250 and math.isclose(central(R, 25), 0, abs_tol=1e-6) and R(24) < 1250 and R(26) < 1250

# Code trace: difference quotients of x^2 at 3 (exact in binary)
TRACE_CODE = """x = 3
h = 0.5
slope1 = ((x + h) ** 2 - x ** 2) / h
h = 0.25
slope2 = ((x + h) ** 2 - x ** 2) / h"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": dict(ns)})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[2]["vars"]["slope1"] == 6.5 and TRACE[4]["vars"]["slope2"] == 6.25
TRACE[2]["note"] = "Secant slope with h = 0.5: (12.25 − 9) / 0.5 = 6.5 = 6 + h."
TRACE[4]["note"] = "Halve h and the slope moves to 6.25. As h → 0 it approaches 6 = f′(3)."

CODE_FD = """import math

f, df, x = math.sin, math.cos, 1.0        # we know the exact derivative: cos

for h in [0.1, 0.01, 0.001]:
    forward = (f(x + h) - f(x)) / h
    central = (f(x + h) - f(x - h)) / (2 * h)
    print(f'h = {h:<6} forward error {abs(forward - df(x)):.1e}   central error {abs(central - df(x)):.1e}')

tiny = 1e-13
forward = (f(x + tiny) - f(x)) / tiny
print('h = 1e-13: forward error bigger than 1e-4?', abs(forward - df(x)) > 1e-4)"""

CODE_SIG = """import math

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def sigmoid_grad(x):
    s = sigmoid(x)
    return s * (1 - s)

for x in [-6, -2, 0, 2, 6]:
    print(f'x = {x:>2}: sigmoid = {sigmoid(x):.4f}, slope = {sigmoid_grad(x):.4f}')"""

OUT_FD, OUT_SIG = run(CODE_FD), run(CODE_SIG)
assert "h = 0.1    forward error 4.3e-02   central error 9.0e-04" in OUT_FD and OUT_FD.endswith("True")
assert "x =  0: sigmoid = 0.5000, slope = 0.2500" in OUT_SIG and "x =  6: sigmoid = 0.9975, slope = 0.0025" in OUT_SIG

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import math

def forward_diff(f, x, h=1e-6):
    # TODO: (f(x + h) - f(x)) / h
    pass

def central_diff(f, x, h=1e-5):
    # TODO: (f(x + h) - f(x - h)) / (2h)
    pass

def sigmoid(x):
    # TODO: 1 / (1 + e^(-x))
    pass

def sigmoid_grad(x):
    # TODO: sigmoid(x) * (1 - sigmoid(x))
    pass

def relu(x):
    # TODO: max(0, x)
    pass

def relu_grad(x):
    # TODO: 1 for x > 0, else 0 (the usual convention at exactly 0)
    pass

def ascend(df, x0, lr=0.1, steps=200):
    # TODO: repeat x <- x + lr * df(x) (move uphill), return the final x
    pass

def revenue(price):
    # Given: Meena sells 100 - 2*price cups a day at this price
    return price * (100 - 2 * price)

def best_price():
    # TODO: start at price 5 and climb revenue using central_diff as the derivative
    pass

print(central_diff(math.sin, 1.0), math.cos(1.0))
'''

M1_TESTS = """import math
assert abs(forward_diff(lambda x: x ** 2, 3.0) - 6) < 1e-4
assert abs(central_diff(lambda x: x ** 2, 3.0) - 6) < 1e-8
assert abs(central_diff(math.sin, 1.0) - math.cos(1.0)) < 1e-9
assert abs(central_diff(math.exp, 0.0) - 1) < 1e-9
assert abs(central_diff(math.log, 4.0) - 0.25) < 1e-9
assert abs(central_diff(math.sin, 1.0, 0.1) - math.cos(1.0)) < abs(forward_diff(math.sin, 1.0, 0.1) - math.cos(1.0)), 'central beats forward at the same h'"""

M2_TESTS = """import math
assert sigmoid(0) == 0.5 and abs(sigmoid(2) - 0.8807970779778823) < 1e-12
assert sigmoid_grad(0) == 0.25
for x in (-6.0, -2.0, 0.5, 2.0, 6.0):
    assert abs(sigmoid_grad(x) - central_diff(sigmoid, x)) < 1e-8, 'sigmoid_grad must match the numerical slope'
assert sigmoid_grad(10) < 5e-5, 'a saturated sigmoid barely changes: vanishing gradient'
assert relu(-3) == 0 and relu(2.5) == 2.5
assert relu_grad(-3) == 0 and relu_grad(2.5) == 1 and relu_grad(0) == 0
for x in (-2.0, 1.5):
    assert abs(relu_grad(x) - central_diff(relu, x)) < 1e-8"""

M3_TESTS = """import math
x = ascend(lambda x: -2 * (x - 3), 0.0, lr=0.1, steps=200)
assert abs(x - 3) < 1e-6, 'climbing -(x - 3)^2 ends at its peak, x = 3'
p = best_price()
assert abs(p - 25) < 1e-3, 'revenue p(100 - 2p) peaks at p = 25'
assert abs(revenue(p) - 1250) < 1e-3"""

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "vc-derivatives",
    "slug": "01-functions-and-derivatives",
    "title": "Functions and Derivatives",
    "glossary": [
        {"term": "function", "definition": "A rule $f$ that gives exactly one output $f(x)$ for each input $x$ in its domain. Its graph is the set of points $(x, f(x))$."},
        {"term": "derivative", "definition": "The instantaneous rate of change of $f$ at $x$: $f'(x) = \\lim_{h \\to 0} \\frac{f(x + h) - f(x)}{h}$, the slope of the tangent line.", "latex": "f'(x)"},
        {"term": "difference quotient", "definition": "$\\frac{f(x + h) - f(x)}{h}$: the average rate of change over a step $h$, the slope of a secant line.", "latex": "\\frac{f(x+h) - f(x)}{h}"},
        {"term": "tangent line", "definition": "The straight line that touches the graph at a point and has the same slope as the graph there: $y = f(a) + f'(a)(x - a)$."},
        {"term": "differentiable", "definition": "A function is differentiable at $x$ if the limit defining $f'(x)$ exists: the graph has no corner, jump or vertical tangent there."},
        {"term": "sigmoid", "definition": "$\\sigma(x) = \\frac{1}{1 + e^{-x}}$, an S-shaped function from $\\mathbb{R}$ to $(0, 1)$. Its derivative is $\\sigma(x)(1 - \\sigma(x))$.", "latex": "\\sigma(x)"},
        {"term": "finite difference", "definition": "Approximating a derivative from function values: forward $\\frac{f(x+h) - f(x)}{h}$ (error $\\propto h$) or central $\\frac{f(x+h) - f(x-h)}{2h}$ (error $\\propto h^2$)."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "How Fast Is the Chai Cooling?",
                 "content": "Meena pours a glass of chai at 95 °C. The room is 25 °C, and the chai cools along\n\n$$T(t) = 25 + 70e^{-0.1t} \\quad (t \\text{ in minutes}).$$\n\nAfter 10 minutes it's at about 50.8 °C, so on **average** it lost about 4.4 °C per minute. But that average hides what's happening: right after pouring it drops fast, later slowly. A customer asks a sharper question: *how fast is it cooling right now, at exactly $t = 10$?*\n\nThat \"right now\" rate is what a speedometer shows instead of your average speed for the trip. In maths it's the **derivative**, and it is the single most used tool in machine learning: every model learns by following derivatives downhill."},
                {"id": "u-functions", "type": "text",
                 "content": "A **[[function]]** $f$ takes an input $x$ and returns one output $f(x)$. The ones we'll meet again and again:\n\n- **powers** $x^n$ (lines, parabolas),\n- the **exponential** $e^x$ (growth and decay; $e \\approx 2.718$),\n- the **natural logarithm** $\\ln x$, the inverse of $e^x$ (in NumPy it's `np.log`),\n- the **[[sigmoid]]** $\\sigma(x) = \\frac{1}{1 + e^{-x}}$, which squashes any number into $(0, 1)$: the heart of logistic regression.\n\nThe chai curve combines a constant and an exponential."},
                {"id": "u-secant", "type": "callout",
                 "data": {"variant": "key-idea", "label": "From average rate to instant rate",
                          "body": "The average rate of change of $f$ between $x$ and $x + h$ is the **[[difference quotient]]**\n\n$$\\frac{f(x + h) - f(x)}{h},$$\n\nthe slope of the **secant** line through the two points on the graph. Make the step $h$ smaller and smaller: the secant swings round and settles on the **[[tangent line]]**, the line that just touches the graph. Its slope is the instant rate of change."}},
                {"id": "u-def", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Derivative)",
                          "body": "The **[[derivative]]** of $f$ at $x$ is\n\n$$f'(x) = \\lim_{h \\to 0}\\frac{f(x + h) - f(x)}{h},$$\n\nif this limit exists, in which case $f$ is **[[differentiable]]** at $x$. Other notations: $\\frac{df}{dx}$, $\\frac{d}{dx}f(x)$. \"Limit as $h \\to 0$\" just means: the value the quotient gets as close to as we like by taking $h$ small enough, without ever plugging in $h = 0$ itself (that would be $0/0$)."}},
                {"id": "u-we", "type": "worked-example", "title": "The derivative of x² at x = 3, from the definition",
                 "data": [
                     {"label": "Difference quotient", "content": "$\\frac{(3 + h)^2 - 3^2}{h} = \\frac{9 + 6h + h^2 - 9}{h} = \\frac{6h + h^2}{h}$."},
                     {"label": "Simplify (h ≠ 0)", "content": "$= 6 + h$. With $h = 0.5$ the secant slope is 6.5; with $h = 0.1$ it's 6.1."},
                     {"label": "Let h → 0", "content": "$6 + h \\to 6$. So $f'(3) = 6$: at $x = 3$ the parabola rises 6 units per unit step."},
                     {"label": "Everywhere at once", "content": "The same algebra at a general $x$ gives $\\frac{(x + h)^2 - x^2}{h} = 2x + h \\to 2x$. So $\\frac{d}{dx}x^2 = 2x$."}],
                 "meta": {"insight": "The $h$ cancels before the limit: that's the trick behind every derivative rule."}},
                {"id": "u-viz", "type": "visualizer", "title": "Secant (orange) vs tangent (dashed purple) on y = x². Shrink h and watch them merge",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -1, "max": 5, "label": "x"}, "y": {"min": -2, "max": 22, "label": "y"},
                     "params": [{"name": "a", "min": 0, "max": 4, "step": 0.1, "value": 3, "label": "point a"},
                                {"name": "h", "min": 0.05, "max": 2, "step": 0.05, "value": 1.5, "label": "step h"}],
                     "functions": [{"expr": "x^2", "label": "$f(x) = x^2$", "color": DARK},
                                   {"expr": "(2*a + h)*(x - a) + a^2", "label": "secant, slope $2a + h$", "color": ORANGE},
                                   {"expr": "2*a*(x - a) + a^2", "label": "tangent, slope $2a$", "color": PURPLE, "dashed": True}],
                     "points": [{"x": "a", "y": "a^2", "label": "$(a, a^2)$", "color": PURPLE},
                                {"x": "a + h", "y": "(a + h)^2", "label": "$(a + h, \\cdot)$", "color": ORANGE}],
                     "shadeBetween": None,
                     "instructions": "Drag **h** towards 0: the orange secant turns into the dashed tangent. Drag **a** to see the slope $2a$ change along the curve."}}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: shrink the step",
                 "data": {"steps": [
                     {"content": "For $f(x) = x^2$ at $x = 3$, the secant slope with step $h$ is $6 + h$."},
                     {"content": "With $h = 0.01$ it is $6.01$; with $h = 0.0001$ it is $6.0001$."},
                     {"blank": True, "prompt": "So $f'(3) = \\lim_{h \\to 0}(6 + h) = \\;?$", "format": "numeric", "answer": "6"},
                     {"content": "Check with the rule $\\frac{d}{dx}x^2 = 2x$: $2 \\cdot 3 = 6$ ✓"}],
                     "explanation": "The $h$ part vanishes in the limit."}},
                {"id": "u-rules", "type": "comparison",
                 "data": {"headers": ["Function $f(x)$", "Derivative $f'(x)$", "Remember it as"],
                          "items": [
                              ["$c$ (a constant)", "$0$", "flat lines don't change"],
                              ["$x^n$", "$n\\,x^{n-1}$", "power rule: bring the power down, lower it by one"],
                              ["$e^x$", "$e^x$", "its own slope: grows in proportion to its size"],
                              ["$\\ln x$ ($x > 0$)", "$\\dfrac{1}{x}$", "slows down as $x$ grows"],
                              ["$\\sin x$, $\\cos x$", "$\\cos x$, $-\\sin x$", "(angles in radians)"],
                              ["$a\\,f(x) + b\\,g(x)$", "$a\\,f'(x) + b\\,g'(x)$", "**linearity**: differentiate term by term"]]}},
                {"id": "u-linear", "type": "callout",
                 "data": {"variant": "note", "label": "Differentiation is a linear map",
                          "body": "The last row says $\\frac{d}{dx}$ respects sums and scaling, exactly the definition of a linear map from A1.7 (where differentiation of polynomials even got a matrix). So $\\frac{d}{dx}(5x^3 - 2x + 7) = 15x^2 - 2$: differentiate each term, and the constant 7 disappears."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "What is the derivative of $3x^4$ at $x = 1$?",
                          "format": "numeric", "answer": "12",
                          "explanation": "$\\frac{d}{dx}3x^4 = 3 \\cdot 4x^3 = 12x^3$, which is $12$ at $x = 1$."}},
                {"id": "u-we-chai", "type": "worked-example", "title": "Answering the customer",
                 "data": [
                     {"label": "Differentiate", "content": "$T(t) = 25 + 70e^{-0.1t}$. The constant contributes 0; for $e^{-0.1t}$ the slope is $-0.1e^{-0.1t}$ (why the $-0.1$ comes out front is the chain rule, A4.2). So $T'(t) = -7e^{-0.1t}$ °C per minute."},
                     {"label": "Right after pouring", "content": "$T'(0) = -7$: cooling at 7 °C per minute."},
                     {"label": "At t = 10", "content": "$T'(10) = -7e^{-1} \\approx -2.58$ °C per minute, much slower than the 4.4 °C/min average over the first 10 minutes."},
                     {"label": "Sign", "content": "Negative derivative = decreasing function. The size tells how fast."}],
                 "meta": {"insight": "Average rate over an interval vs instant rate at a point: the same difference a trip's average speed vs the speedometer."}},
                {"id": "u-sigmoid", "type": "callout",
                 "data": {"variant": "theorem", "label": "The sigmoid's slope",
                          "body": "For $\\sigma(x) = \\frac{1}{1 + e^{-x}}$,\n\n$$\\sigma'(x) = \\sigma(x)\\,\\big(1 - \\sigma(x)\\big).$$\n\nIts largest value is $\\sigma'(0) = \\tfrac12 \\cdot \\tfrac12 = \\tfrac14$, and for large $|x|$ it's almost 0: $\\sigma'(6) \\approx 0.0025$. A neuron whose input is far from 0 is **saturated**: its output barely responds, so learning signals through it nearly vanish.",
                          "proof": "Write $\\sigma = (1 + e^{-x})^{-1}$. By the chain rule (A4.2), $\\sigma' = -(1 + e^{-x})^{-2} \\cdot (-e^{-x}) = \\frac{e^{-x}}{(1 + e^{-x})^2} = \\frac{1}{1 + e^{-x}} \\cdot \\frac{e^{-x}}{1 + e^{-x}} = \\sigma(x)\\,(1 - \\sigma(x))$, since $\\frac{e^{-x}}{1 + e^{-x}} = 1 - \\frac{1}{1 + e^{-x}}$."}},
                {"id": "u-viz-sig", "type": "visualizer", "title": "The sigmoid (purple) and its slope σ(1 − σ) (orange): steepest at 0, flat far away",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -8, "max": 8, "label": "x"}, "y": {"min": -0.1, "max": 1.1, "label": "y"},
                     "functions": [{"expr": "1 / (1 + exp(-x))", "label": "$\\sigma(x)$", "color": PURPLE},
                                   {"expr": "exp(-x) / (1 + exp(-x))^2", "label": "$\\sigma'(x)$", "color": ORANGE}],
                     "points": [{"x": 0, "y": 0.5, "label": "$\\sigma(0) = 0.5$", "color": PURPLE},
                                {"x": 0, "y": 0.25, "label": "max slope $0.25$", "color": ORANGE}],
                     "shadeBetween": None}}},
                {"id": "u-numeric", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Derivatives from numbers alone",
                          "body": "If you can evaluate $f$ but don't have a formula for $f'$, use a **[[finite difference]]** with a small $h$:\n\n- forward: $\\frac{f(x + h) - f(x)}{h}$, error roughly proportional to $h$;\n- central: $\\frac{f(x + h) - f(x - h)}{2h}$, error roughly proportional to $h^2$ (much better).\n\nBut $h$ can't be too small: subtracting two almost-equal floating-point numbers wipes out most of their digits. In double precision, $h \\approx 10^{-5}$ is a good choice for central differences. This is how ML engineers **check** gradients (A4.7)."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "You estimate $\\frac{d}{dx}\\sin x$ at $x = 1$ with a forward difference and keep shrinking $h$: $10^{-1}, 10^{-5}, 10^{-9}, 10^{-13}$. What happens to the error?",
                 "data": {"options": ["It keeps shrinking towards 0", "It shrinks at first, then grows again for tiny $h$", "It stays the same", "It's always 0"],
                          "answer": "It shrinks, then grows again.",
                          "explanation": "For moderate $h$ the approximation error dominates and falls with $h$. For tiny $h$, $f(x + h)$ and $f(x)$ agree in almost all digits, and rounding error divided by $h$ explodes: at $h = 10^{-13}$ the error is around $10^{-3}$."}},
                {"id": "u-counter", "type": "counterexample", "title": "Continuous but not differentiable",
                 "content": "$f(x) = |x|$ has no break at $0$, but from the right the slope is $+1$ and from the left $-1$: the difference quotient $\\frac{|h|}{h}$ has no single limit. The graph has a **corner**. The ReLU $\\max(0, x)$, the most popular neural-network activation, has the same corner at 0.",
                 "meta": {"misconception": "If a function has no jumps, it has a derivative everywhere.",
                          "correction": "Corners (and vertical tangents) also break differentiability. In practice, libraries simply pick a value at the corner (ReLU's slope at 0 is set to 0), which works because hitting exactly 0 is rare."}},
                {"id": "u-pitfall", "type": "pitfall",
                 "meta": {"misconception": "$\\frac{d}{dx}e^{2x} = e^{2x}$, because $e^x$ is its own derivative.",
                          "correction": "Only $e^x$ itself is. When the inside is not just $x$, a factor from the inside comes out: $\\frac{d}{dx}e^{2x} = 2e^{2x}$, $\\frac{d}{dx}e^{-0.1t} = -0.1e^{-0.1t}$. That's the chain rule, the main topic of A4.2."}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "Training a model means changing a parameter to make the loss smaller, and the derivative says which way and how much: if $L'(w) > 0$, decreasing $w$ lowers the loss, so **gradient descent** takes the step $w \\leftarrow w - \\eta\\,L'(w)$ (A6). Activation functions are chosen partly for their derivatives: the sigmoid's slope is at most $\\tfrac14$ and nearly 0 when saturated, which made deep sigmoid networks hard to train (**vanishing gradients**); ReLU's slope is exactly 1 for positive inputs, one reason it took over. And finite differences are the standard way to test that a hand-written gradient is correct."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "The difference quotient $\\frac{f(x+h) - f(x)}{h}$ is an average rate (secant slope); its limit as $h \\to 0$ is the derivative (tangent slope).",
                     "Rules: $(x^n)' = nx^{n-1}$, $(e^x)' = e^x$, $(\\ln x)' = 1/x$, $(\\sin x)' = \\cos x$; differentiation is linear.",
                     "Sign of $f'$: increasing or decreasing; size: how fast.",
                     "$\\sigma'(x) = \\sigma(x)(1 - \\sigma(x)) \\leq \\tfrac14$: saturated sigmoids have tiny slopes.",
                     "Corners (like $|x|$ and ReLU at 0) are not differentiable.",
                     "Central differences approximate derivatives well with $h \\approx 10^{-5}$; too small an $h$ is worse."],
                     "formulas": ["f'(x) = \\lim_{h \\to 0}\\frac{f(x+h) - f(x)}{h}",
                                  "\\frac{d}{dx}x^n = n\\,x^{n-1}",
                                  "\\sigma'(x) = \\sigma(x)\\,(1 - \\sigma(x))"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-we-poly", "type": "worked-example", "title": "Term by term",
                 "data": [
                     {"label": "Function", "content": "$g(x) = 4x^3 - 6x^2 + 3x - 5$."},
                     {"label": "Each term", "content": "$12x^2$, $-12x$, $3$, $0$."},
                     {"label": "Result", "content": "$g'(x) = 12x^2 - 12x + 3$. At $x = 1$: $12 - 12 + 3 = 3$, so $g$ is rising there."},
                     {"label": "Where is it flat?", "content": "$g'(x) = 3(4x^2 - 4x + 1) = 3(2x - 1)^2 = 0$ only at $x = \\tfrac12$. Everywhere else $g' > 0$: $g$ never decreases, it just pauses at $x = \\tfrac12$."}],
                 "meta": {"insight": "Points where $f'(x) = 0$ are where a function can turn around: the candidates for minima and maxima (A4.8, A6)."}},
                {"id": "r-code-fd", "type": "runnable-code", "title": "Forward vs central differences",
                 "data": {"code": CODE_FD, "editable": True, "packages": [], "expectedOutput": OUT_FD}},
                {"id": "r-trace", "type": "code-trace", "title": "Secant slopes closing in on the derivative",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 4, "variable": "slope2", "answer": "6.25"}]}},
                {"id": "r-code-sig", "type": "runnable-code", "title": "Where the sigmoid stops learning",
                 "data": {"code": CODE_SIG, "editable": True, "packages": [], "expectedOutput": OUT_SIG}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["Differentiate $f(x) = 5x^3 - 2x + 7$.",
                                    "The derivative of $5x^3$ is $15x^2$.",
                                    "The derivative of $-2x$ is $-2$.",
                                    "The derivative of $7$ is $7$, so $f'(x) = 15x^2 - 2 + 7 = 15x^2 + 5$."],
                          "errorLine": 3,
                          "explanation": "A constant doesn't change, so its derivative is $0$: $f'(x) = 15x^2 - 2$."}},
                {"id": "r-matching", "type": "matching", "title": "Match the function to its derivative",
                 "data": {"left": ["$x^5$", "$e^x$", "$\\ln x$", "$\\sin x$", "$\\sigma(x)$"],
                          "right": ["$5x^4$", "$e^x$", "$1/x$", "$\\cos x$", "$\\sigma(x)(1 - \\sigma(x))$"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "The five derivatives you'll use most in this module."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Definition of $f'(x)$", "back": "$\\lim_{h \\to 0}\\frac{f(x+h) - f(x)}{h}$."},
                     {"front": "Power rule", "back": "$\\frac{d}{dx}x^n = nx^{n-1}$."},
                     {"front": "$\\frac{d}{dx}e^x$ and $\\frac{d}{dx}\\ln x$", "back": "$e^x$ and $1/x$."},
                     {"front": "Secant vs tangent", "back": "Average rate over a step vs instant rate at a point."},
                     {"front": "$\\sigma'(x)$", "back": "$\\sigma(x)(1 - \\sigma(x))$, at most $\\tfrac14$."},
                     {"front": "Is $|x|$ differentiable at 0?", "back": "No: a corner (slopes $-1$ and $+1$)."},
                     {"front": "Best finite difference", "back": "Central, with $h \\approx 10^{-5}$."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain the difference between the average rate of change and the derivative, using the chai example.",
                          "minChars": 80,
                          "modelAnswer": "The average rate is the total change divided by the time taken: over the first 10 minutes the chai lost about 4.4 °C per minute. The derivative is the rate at one instant, the limit of average rates over shorter and shorter intervals: at exactly 10 minutes it is about −2.58 °C per minute. They differ because the chai cools fast at first and slower later.",
                          "rubric": ["Average rate = change / interval (secant slope)", "Derivative = limit as the interval shrinks (tangent slope, instant rate)", "Uses the chai numbers or explains why the two differ"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Find the slope of $f(x) = x^3$ at $x = 2$ from the definition (expand $(2 + h)^3$).",
                 "solution": "$\\frac{(2 + h)^3 - 8}{h} = \\frac{12h + 6h^2 + h^3}{h} = 12 + 6h + h^2 \\to 12$. Power rule check: $3 \\cdot 2^2 = 12$ ✓"},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "At which $x$ does the sigmoid change fastest, and how fast?",
                 "solution": "At $x = 0$, where $\\sigma'(0) = \\tfrac12(1 - \\tfrac12) = \\tfrac14$. Away from 0 the slope falls towards 0 in both directions."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "Meena sells $100 - 2p$ cups a day at price $p$, so her revenue is $R(p) = p(100 - 2p) = 100p - 2p^2$. Where is $R'(p) = 0$, and why does that matter?",
                 "solution": "$R'(p) = 100 - 4p = 0$ at $p = 25$. Below 25 raising the price raises revenue ($R' > 0$), above 25 it lowers it: $p = 25$ gives the maximum revenue, $R(25) = 1250$."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "What is the derivative of $x^5$ at $x = 2$?",
                     "answer": "80", "hint": "$5x^4$ at $x = 2$."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "What is the derivative of $3x^2 - 4x + 1$ at $x = 2$?",
                     "answer": "8", "hint": "$6x - 4$."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "What is the slope of $e^x$ at $x = 0$?",
                     "answer": "1", "hint": "$e^x$ is its own derivative, and $e^0 = 1$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "What is the derivative of $\\ln x$ at $x = 4$?",
                     "answer": "0.25", "hint": "$1/x$."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "What is $\\sigma'(0)$ for the sigmoid?",
                     "answer": "0.25", "hint": "$\\sigma(0) = 0.5$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `central_diff(f, x, h=1e-5)` that approximates $f'(x)$ with a central difference.",
                     "initialCode": "import math\n\ndef central_diff(f, x, h=1e-5):\n    # TODO: (f(x + h) - f(x - h)) / (2h)\n    pass\n\nprint(round(central_diff(lambda x: x ** 2, 3.0), 6))",
                     "solution": "import math\n\ndef central_diff(f, x, h=1e-5):\n    return (f(x + h) - f(x - h)) / (2 * h)\n\nprint(round(central_diff(lambda x: x ** 2, 3.0), 6))",
                     "expected": "6.0",
                     "tests": "import math\nassert abs(central_diff(lambda x: x ** 2, 3.0) - 6) < 1e-8\nassert abs(central_diff(math.sin, 1.0) - math.cos(1.0)) < 1e-9\nassert abs(central_diff(math.exp, 2.0) - math.exp(2.0)) < 1e-7\nassert abs(central_diff(lambda x: x ** 3, 2.0, h=0.1) - 12.01) < 1e-9, 'use h exactly as given: the central error for x^3 is h^2'",
                     "hints": ["Evaluate $f$ on both sides of $x$.", "Divide by $2h$, not $h$."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `sigmoid(x)` and `sigmoid_grad(x)` using $\\sigma'(x) = \\sigma(x)(1 - \\sigma(x))$.",
                     "initialCode": "import math\n\ndef sigmoid(x):\n    # TODO\n    pass\n\ndef sigmoid_grad(x):\n    # TODO: reuse sigmoid\n    pass\n\nprint(sigmoid(0), sigmoid_grad(0))",
                     "solution": "import math\n\ndef sigmoid(x):\n    return 1 / (1 + math.exp(-x))\n\ndef sigmoid_grad(x):\n    s = sigmoid(x)\n    return s * (1 - s)\n\nprint(sigmoid(0), sigmoid_grad(0))",
                     "expected": "0.5 0.25",
                     "tests": "import math\nassert sigmoid(0) == 0.5 and sigmoid_grad(0) == 0.25\nassert abs(sigmoid(2) - 0.8807970779778823) < 1e-12\nfor x in (-4.0, -1.0, 0.7, 3.0):\n    num = (sigmoid(x + 1e-5) - sigmoid(x - 1e-5)) / 2e-5\n    assert abs(sigmoid_grad(x) - num) < 1e-8\nassert sigmoid_grad(8) < 0.001, 'saturated'",
                     "hints": ["`1 / (1 + math.exp(-x))`.", "Compute `s = sigmoid(x)` once, then return `s * (1 - s)`."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "What does $f'(a) < 0$ tell you?",
                     "options": ["$f(a) < 0$", "$f$ is decreasing at $a$", "$f$ has a minimum at $a$", "$f$ is not differentiable at $a$"], "correctAnswer": 1,
                     "explanation": "The sign of the derivative is the direction; the value of $f$ itself can be anything."},
                    {"id": "pcon-2", "question": "Why is the central difference usually more accurate than the forward difference?",
                     "options": ["It uses a bigger $h$", "Its error shrinks like $h^2$ instead of $h$", "It avoids floating point", "It's exact for every function"], "correctAnswer": 1,
                     "explanation": "The first-order error terms cancel when you look symmetrically on both sides."},
                    {"id": "pcon-3", "question": "Why do saturated sigmoid units learn slowly?",
                     "options": ["Their output is 0", "Their slope $\\sigma(1 - \\sigma)$ is almost 0, so changes to their input barely change anything", "They have too many parameters", "They are not differentiable"], "correctAnswer": 1,
                     "explanation": "Gradients pass through the slope; a near-zero slope blocks the learning signal."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? (Select all.)",
             "options": ["The derivative of a sum is the sum of the derivatives", "$\\frac{d}{dx}e^x = e^x$", "Every continuous function is differentiable", "The sigmoid's slope is never more than $\\tfrac14$", "In a finite difference, a smaller $h$ is always more accurate"],
             "correctAnswer": [0, 1, 3],
             "explanation": "$|x|$ is continuous but not differentiable at 0; tiny $h$ brings rounding error."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "What is the derivative of $4x^3$ at $x = 1$?",
             "correctAnswer": "12",
             "explanation": "$12x^2$ at $x = 1$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "$f(x) = |x|$ is differentiable at $x = 0$.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: slope $-1$ from the left, $+1$ from the right."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "What is the derivative of $5\\ln x$ at $x = 5$?",
             "correctAnswer": "1",
             "explanation": "$5 \\cdot \\frac{1}{x} = 1$ at $x = 5$."},
            {"id": "q5", "type": "mcq", "dimension": "Theory",
             "question": "Which finite difference is usually more accurate for the same $h$?",
             "options": ["Forward, $\\frac{f(x+h) - f(x)}{h}$", "Central, $\\frac{f(x+h) - f(x-h)}{2h}$", "They're always identical", "Neither: derivatives can't be approximated"], "correctAnswer": 1,
             "explanation": "Central differences have error proportional to $h^2$."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "What is the slope of the secant line of $f(x) = x^2$ between $x = 1$ and $x = 3$?",
             "correctAnswer": "4",
             "explanation": "$(9 - 1)/(3 - 1) = 4$, the average of the tangent slopes 2 and 6."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This numerical derivative of $\\sin$ at 1 should be about 0.5403, but prints something way off. What's wrong?",
             "code": "import math\nh = 1e-15\nprint((math.sin(1 + h) - math.sin(1)) / h)   # 0.444..., not 0.5403",
             "options": ["$h$ is so small that rounding errors dominate; use a central difference with $h \\approx 10^{-5}$", "`math.sin` uses degrees", "The formula needs $h^2$ in the denominator", "Derivatives can't be computed numerically"], "correctAnswer": 0,
             "explanation": "$1 + 10^{-15}$ can barely be represented, so the numerator is mostly rounding noise, then divided by a tiny $h$."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "A sigmoid neuron in a network receives an input of 10. Its slope there is about $0.00005$. What does that mean for training?",
             "options": ["The neuron is saturated: tiny changes in its input barely change its output, so gradient updates flowing through it are tiny (vanishing gradient)", "It will learn very fast", "The neuron is broken and outputs 0", "Nothing; slopes don't affect training"], "correctAnswer": 0,
             "explanation": "Learning signals are multiplied by this slope, so they nearly vanish. ReLU avoids this for positive inputs."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for finding a derivative from the definition.",
             "items": ["Let $h \\to 0$", "Write the difference quotient $\\frac{f(x+h) - f(x)}{h}$", "Simplify so the $h$ in the denominator cancels", "Expand $f(x + h)$"],
             "correctAnswer": [1, 3, 2, 0],
             "explanation": "Quotient, expand, cancel, limit."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"What is a derivative, and why does machine learning care about it?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["The instant rate of change: the limit of the difference quotient, the slope of the tangent",
                               "It tells which way and how fast a function changes (sign and size)",
                               "In ML: gradient descent uses derivatives of the loss to update parameters; activation slopes (sigmoid vs ReLU) affect learning"],
             "explanation": "Definition, meaning, and the ML connection."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Derivatives as tools.** Build the numerical derivative, the activation functions every neural network uses (with their slopes), and finally let derivatives find Meena's best price.\n\n1. `forward_diff` and `central_diff`.\n2. `sigmoid`, `sigmoid_grad`, `relu`, `relu_grad` (slope 0 at exactly 0, by convention), checked against your numerical derivative.\n3. `ascend(df, x0, lr, steps)`: repeatedly step **uphill**, $x \\leftarrow x + \\text{lr}\\cdot f'(x)$. Then `best_price()`: climb Meena's revenue $R(p) = p(100 - 2p)$ from $p = 5$, using `central_diff` as the slope. (Gradient *descent* is the same idea downhill: A6.)",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Numerical derivatives", "description": "Forward and central differences.", "tests": M1_TESTS},
                {"id": "m2", "title": "Activation slopes", "description": "Sigmoid and ReLU with their derivatives.", "tests": M2_TESTS},
                {"id": "m3", "title": "Follow the slope", "description": "Climb a function to its peak, and find the revenue-maximising price.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(chapter, f, indent=2, ensure_ascii=False)
    f.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
