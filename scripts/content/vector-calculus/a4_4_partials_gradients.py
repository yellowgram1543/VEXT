"""
Generates A4.4 "Partial Derivatives and Gradients" (MML 5.2, written in our own words).

Run from the repo root:
    python3 scripts/content/vector-calculus/a4_4_partials_gradients.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "vector-calculus", "chapters", "04-partial-derivatives-gradients.json")

PURPLE, DARK, ORANGE, BLUE = "#7B287D", "#330C2F", "#E07A5F", "#3D8BFD"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def close(a, b, tol=1e-7):
    return math.isclose(a, b, rel_tol=tol, abs_tol=tol)


def num_grad(f, v, h=1e-5):
    g = []
    for i in range(len(v)):
        up, dn = list(v), list(v)
        up[i] += h
        dn[i] -= h
        g.append((f(up) - f(dn)) / (2 * h))
    return g


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
f1 = lambda v: v[0] ** 2 * v[1] + 3 * v[1]  # noqa: E731
g = num_grad(f1, [1, 2])
assert close(g[0], 4) and close(g[1], 4) and f1([1, 2]) == 8
assert close(num_grad(f1, [2, 1])[1], 7)
bowl = lambda v: v[0] ** 2 + 3 * v[1] ** 2  # noqa: E731
gb = num_grad(bowl, [1.5, 1])
assert close(gb[0], 3) and close(gb[1], 6) and round(math.sqrt(45), 3) == 6.708
gb = num_grad(bowl, [1, 1])
assert close(gb[0], 2) and close(gb[1], 6)
assert round(8 / math.sqrt(2), 3) == 5.657 and round(math.sqrt(40), 3) == 6.325
# perpendicular to (2, 6) is (-6, 2) / |.|: directional derivative 0
assert close((2 * -6 + 6 * 2) / math.sqrt(40), 0)
# hill: h(x, y) = 100 - x^2 - 2 y^2 at (3, 1): grad (-6, -4), |grad| = sqrt 52
hill = lambda v: 100 - v[0] ** 2 - 2 * v[1] ** 2  # noqa: E731
gh = num_grad(hill, [3, 1])
assert close(gh[0], -6) and close(gh[1], -4) and hill([3, 1]) == 89 and round(math.sqrt(52), 2) == 7.21
# one-point regression loss L(w, b) = (w x + b - y)^2 with x = 2, y = 5, w = 1, b = 0
L = lambda v: (v[0] * 2 + v[1] - 5) ** 2  # noqa: E731
gl = num_grad(L, [1, 0])
assert close(gl[0], -12) and close(gl[1], -6) and L([1, 0]) == 9
w1, b1 = 1 - 0.05 * -12, 0 - 0.05 * -6
assert close(w1, 1.6) and close(b1, 0.3) and close(L([w1, b1]), 2.25)
# quiz numbers
assert close(num_grad(lambda v: v[0] ** 3 * v[1] ** 2, [1, 2])[0], 12)
assert math.hypot(3, 4) == 5
# saddle x^2 - y^2: grad 0 at origin
gs = num_grad(lambda v: v[0] ** 2 - v[1] ** 2, [0, 0])
assert close(gs[0], 0) and close(gs[1], 0)
# 3-variable example: f = x y z at (1, 2, 3) -> (6, 3, 2)
g3 = num_grad(lambda v: v[0] * v[1] * v[2], [1, 2, 3])
assert close(g3[0], 6) and close(g3[1], 3) and close(g3[2], 2)
# linear function w . x has gradient x
g4 = num_grad(lambda w: 2 * w[0] - 1 * w[1] + 4 * w[2], [0.3, -1.2, 5])
assert close(g4[0], 2) and close(g4[1], -1) and close(g4[2], 4)
# dataset regression: MSE gradient at w = b = 0 on y = 2x + 1
XS, YS = [0, 1, 2, 3, 4], [1, 3, 5, 7, 9]
mse = lambda v: sum((v[0] * x + v[1] - y) ** 2 for x, y in zip(XS, YS)) / 5  # noqa: E731
gm = num_grad(mse, [0, 0])
assert close(gm[0], -28) and close(gm[1], -10) and mse([0, 0]) == 33

TRACE_CODE = """x, y = 1, 2
f = x ** 2 * y + 3 * y
df_dx = 2 * x * y
df_dy = x ** 2 + 3"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": dict(ns)})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[3]["vars"]["df_dy"] == 4 and TRACE[2]["vars"]["df_dx"] == 4
TRACE[1]["note"] = "f(1, 2) = 1·2 + 6 = 8."
TRACE[2]["note"] = "Hold y fixed (y is just a number, 2): the derivative of x²·2 is 4x, which is 4 at x = 1."
TRACE[3]["note"] = "Hold x fixed: x²y + 3y is (x² + 3)·y, a line in y with slope x² + 3 = 4."

CODE_NUM = """def f(v):
    x, y = v
    return x ** 2 * y + 3 * y

def numerical_gradient(f, v, h=1e-5):
    grad = []
    for i in range(len(v)):
        up, down = list(v), list(v)
        up[i] += h                              # nudge ONE coordinate, keep the rest fixed
        down[i] -= h
        grad.append((f(up) - f(down)) / (2 * h))
    return grad

def analytic_gradient(v):
    x, y = v
    return [2 * x * y, x ** 2 + 3]

for point in [[1, 2], [2, 1], [-1, 0.5]]:
    num = numerical_gradient(f, point)
    print(point, [round(g, 6) for g in num], analytic_gradient(point))"""

CODE_DIR = """import math

grad = [2, 6]                                   # gradient of x² + 3y² at (1, 1)
for name, (ux, uy) in {'east (1, 0)': (1, 0), 'north (0, 1)': (0, 1),
                       'diagonal': (1, 1), 'along the gradient': (2, 6),
                       'along the contour': (-6, 2)}.items():
    norm = math.hypot(ux, uy)
    slope = (grad[0] * ux + grad[1] * uy) / norm   # ∇f · u for a UNIT vector u
    print(f'{name:<20} slope {slope:6.3f}')
print('|∇f| =', round(math.hypot(*grad), 3))"""

OUT_NUM, OUT_DIR = run(CODE_NUM), run(CODE_DIR)
assert "[1, 2] [4.0, 4.0] [4, 4]" in OUT_NUM and "[2, 1] [4.0, 7.0] [4, 7]" in OUT_NUM
assert "along the gradient   slope  6.325" in OUT_DIR and "along the contour    slope  0.000" in OUT_DIR and "|∇f| = 6.325" in OUT_DIR

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import math

def partial(f, v, i, h=1e-5):
    # TODO: central difference in coordinate i only (copy v, nudge v[i] by +-h)
    pass

def numerical_gradient(f, v):
    # TODO: list of partial(f, v, i) for every coordinate i
    pass

def directional(f, v, u):
    # TODO: slope of f at v in direction u: gradient . (u / |u|)
    pass

def steepest_direction(f, v):
    # TODO: the UNIT vector along the gradient (steepest ascent)
    pass

def mse(w, b, xs, ys):
    return sum((w * x + b - y) ** 2 for x, y in zip(xs, ys)) / len(xs)

def mse_grad(w, b, xs, ys):
    # TODO: analytic (dL/dw, dL/db) for the mean squared error above
    pass

def fit(xs, ys, lr=0.05, steps=2000):
    # TODO: start at w = b = 0 and step against the gradient; return (w, b)
    pass

print(numerical_gradient(lambda v: v[0] ** 2 + 3 * v[1] ** 2, [1.0, 1.0]))
'''

M1_TESTS = """import math
f = lambda v: v[0] ** 2 * v[1] + 3 * v[1]
assert abs(partial(f, [1.0, 2.0], 0) - 4) < 1e-7 and abs(partial(f, [2.0, 1.0], 1) - 7) < 1e-7
v = [1.0, 2.0]
partial(f, v, 0)
assert v == [1.0, 2.0], 'partial must not change the caller\\'s point'
g = numerical_gradient(lambda v: v[0] * v[1] * v[2], [1.0, 2.0, 3.0])
assert len(g) == 3 and all(abs(a - b) < 1e-7 for a, b in zip(g, [6, 3, 2]))
g = numerical_gradient(lambda w: 2 * w[0] - w[1] + 4 * w[2], [0.3, -1.2, 5.0])
assert all(abs(a - b) < 1e-7 for a, b in zip(g, [2, -1, 4])), 'the gradient of w . x is x'"""

M2_TESTS = """import math
bowl = lambda v: v[0] ** 2 + 3 * v[1] ** 2
assert abs(directional(bowl, [1.0, 1.0], [1, 0]) - 2) < 1e-6
assert abs(directional(bowl, [1.0, 1.0], [0, 5]) - 6) < 1e-6, 'u is normalised first'
assert abs(directional(bowl, [1.0, 1.0], [1, 1]) - 8 / math.sqrt(2)) < 1e-6
assert abs(directional(bowl, [1.0, 1.0], [-6, 2])) < 1e-6, 'along a contour the slope is 0'
d = steepest_direction(bowl, [1.0, 1.0])
assert abs(math.hypot(*d) - 1) < 1e-9 and abs(d[0] - 2 / math.sqrt(40)) < 1e-6 and abs(d[1] - 6 / math.sqrt(40)) < 1e-6
assert abs(directional(bowl, [1.0, 1.0], d) - math.sqrt(40)) < 1e-6, 'steepest slope = |gradient|'
hill = lambda v: 100 - v[0] ** 2 - 2 * v[1] ** 2
d = steepest_direction(hill, [3.0, 1.0])
assert d[0] < 0 and d[1] < 0, 'uphill on the hill points back towards the summit'"""

M3_TESTS = """import math
xs, ys = [0, 1, 2, 3, 4], [1, 3, 5, 7, 9]
dw, db = mse_grad(0.0, 0.0, xs, ys)
assert abs(dw - (-28)) < 1e-9 and abs(db - (-10)) < 1e-9
for w, b in [(0.5, -1.0), (2.5, 3.0)]:
    num = numerical_gradient(lambda v: mse(v[0], v[1], xs, ys), [w, b])
    ana = mse_grad(w, b, xs, ys)
    assert abs(num[0] - ana[0]) < 1e-6 and abs(num[1] - ana[1]) < 1e-6, 'analytic gradient must match the numerical one'
w, b = fit(xs, ys)
assert abs(w - 2) < 1e-6 and abs(b - 1) < 1e-6, 'gradient descent finds y = 2x + 1'
assert mse(w, b, xs, ys) < 1e-10"""

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "vc-partials-gradients",
    "slug": "04-partial-derivatives-gradients",
    "title": "Partial Derivatives and Gradients",
    "glossary": [
        {"term": "partial derivative", "definition": "The derivative of a function of several variables with respect to one of them, holding all the others fixed: $\\frac{\\partial f}{\\partial x_i}$.", "latex": "\\frac{\\partial f}{\\partial x_i}"},
        {"term": "gradient", "definition": "The collection of all partial derivatives, $\\nabla f = \\big[\\frac{\\partial f}{\\partial x_1}, \\dots, \\frac{\\partial f}{\\partial x_n}\\big]$. It points in the direction of steepest ascent; its length is that steepest slope.", "latex": "\\nabla f"},
        {"term": "directional derivative", "definition": "The slope of $f$ when moving in the direction of a unit vector $u$: $D_u f = \\nabla f \\cdot u$."},
        {"term": "contour", "definition": "A level set: all points where $f$ takes the same value, like a height line on a map. The gradient is perpendicular to it."},
        {"term": "steepest ascent", "definition": "The direction in which a function increases fastest: the direction of the gradient. Its opposite, $-\\nabla f$, is steepest descent."},
        {"term": "critical point", "definition": "A point where the gradient is the zero vector: a minimum, a maximum or a saddle."},
        {"term": "loss surface", "definition": "The graph of a model's loss as a function of its parameters. Training is walking downhill on it."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Lost on a Hill in the Fog",
                 "content": "You're on Nandi Hills in thick fog. You can't see the summit, only the ground at your feet. The height is a function of **two** numbers, your east–west position $x$ and north–south position $y$:\n\n$$h(x, y) = 100 - x^2 - 2y^2.$$\n\nTake one step east: the ground changes at some rate. Take one step north: a different rate. Those two slopes, each with the other direction frozen, are the **partial derivatives**. Put them together and they tell you something remarkable: which way is *steepest* uphill, and how steep.\n\nA neural network's loss is a function of millions of numbers instead of two, but training is exactly this: standing in the fog on the **[[loss surface]]**, feeling the slopes, stepping downhill."},
                {"id": "u-def", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Partial derivative)",
                          "body": "For $f(x_1, \\dots, x_n)$, the **[[partial derivative]]** with respect to $x_i$ is the ordinary derivative in $x_i$ with every other variable held constant:\n\n$$\\frac{\\partial f}{\\partial x_i} = \\lim_{h \\to 0}\\frac{f(x_1, \\dots, x_i + h, \\dots, x_n) - f(x_1, \\dots, x_n)}{h}.$$\n\nThe curly $\\partial$ (\"partial\") is a reminder that other variables exist and are being frozen. All the single-variable rules from A4.1–A4.2 still work: just treat the frozen variables as numbers."}},
                {"id": "u-we", "type": "worked-example", "title": "Partials of f(x, y) = x²y + 3y",
                 "data": [
                     {"label": "∂f/∂x", "content": "Freeze $y$, so $x^2y$ is \"a number times $x^2$\" and $3y$ is a constant: $\\frac{\\partial f}{\\partial x} = 2xy$."},
                     {"label": "∂f/∂y", "content": "Freeze $x$: $f = (x^2 + 3)\\,y$ is a line in $y$ with slope $x^2 + 3$: $\\frac{\\partial f}{\\partial y} = x^2 + 3$."},
                     {"label": "At (1, 2)", "content": "$\\frac{\\partial f}{\\partial x} = 4$ and $\\frac{\\partial f}{\\partial y} = 4$."},
                     {"label": "At (2, 1)", "content": "$\\frac{\\partial f}{\\partial x} = 4$ and $\\frac{\\partial f}{\\partial y} = 7$."}],
                 "meta": {"insight": "A partial derivative is still a function of *all* the variables: $2xy$ depends on $y$ even though $y$ was frozen while differentiating."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "For $f(x, y) = x^2y + 3y$, what is $\\frac{\\partial f}{\\partial y}$ at $(2, 1)$?",
                          "format": "numeric", "answer": "7",
                          "explanation": "$x^2 + 3 = 4 + 3 = 7$."}},
                {"id": "u-grad", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Gradient)",
                          "body": "The **[[gradient]]** collects all the partial derivatives:\n\n$$\\nabla f = \\left[\\frac{\\partial f}{\\partial x_1} \\;\\; \\frac{\\partial f}{\\partial x_2} \\;\\; \\cdots \\;\\; \\frac{\\partial f}{\\partial x_n}\\right].$$\n\nMML writes it as a **row** vector (a $1 \\times n$ matrix); this keeps the chain rule for vector functions tidy (A4.5–A4.6). In code it's usually stored with the same shape as the parameters, so `w - lr * grad` works. For the bowl $f = x^2 + 3y^2$: $\\nabla f = [2x \\;\\; 6y]$, which is $[3 \\;\\; 6]$ at $(1.5, 1)$."}},
                {"id": "u-dir", "type": "callout",
                 "data": {"variant": "theorem", "label": "The gradient points uphill",
                          "body": "Walking in the direction of a unit vector $u$, the slope you feel is the **[[directional derivative]]**\n\n$$D_u f = \\nabla f \\cdot u = \\|\\nabla f\\|\\cos\\theta,$$\n\nwhere $\\theta$ is the angle between $u$ and $\\nabla f$. So:\n\n- the slope is largest, $\\|\\nabla f\\|$, when $u$ points **along** $\\nabla f$: the gradient is the direction of **[[steepest ascent]]**;\n- $-\\nabla f$ is steepest descent (what gradient descent follows);\n- the slope is 0 when $u \\perp \\nabla f$: moving along a **[[contour]]** keeps $f$ constant, so **the gradient is perpendicular to contour lines**.",
                          "proof": "Near a point, $f$ is approximately linear: $f(v + t u) \\approx f(v) + t\\,\\big(\\frac{\\partial f}{\\partial x_1}u_1 + \\dots + \\frac{\\partial f}{\\partial x_n}u_n\\big)$, since moving $t u_i$ in each coordinate changes $f$ by about $\\frac{\\partial f}{\\partial x_i}t u_i$. So the slope in direction $u$ is the dot product $\\nabla f \\cdot u$. By A2.3, $a \\cdot u = \\|a\\|\\|u\\|\\cos\\theta$, and with $\\|u\\| = 1$ this is maximal at $\\theta = 0$ and zero at $\\theta = 90°$."}},
                {"id": "u-viz", "type": "visualizer", "title": "Contours of x² + 3y² with the gradient field. Drag the probe",
                 "data": {"lens": "gradient-field", "visualizerData": {
                     "expr": "x^2 + 3*y^2", "range": {"x": [-3, 3], "y": [-3, 3]},
                     "show": ["contours", "arrows"], "probe": {"x": 1.5, "y": 1, "draggable": True},
                     "instructions": "The purple arrow (∇f) always crosses the contour lines at a right angle and points uphill; the orange one is steepest descent. The readout shows $\\|\\nabla f\\|$: it grows where the contour lines crowd together."}}},
                {"id": "u-we-dir", "type": "worked-example", "title": "Slopes in different directions at (1, 1)",
                 "data": [
                     {"label": "Gradient", "content": "For $f = x^2 + 3y^2$ at $(1, 1)$: $\\nabla f = [2 \\;\\; 6]$, $\\|\\nabla f\\| = \\sqrt{40} \\approx 6.325$."},
                     {"label": "East and north", "content": "$u = (1, 0)$ gives slope $2$; $u = (0, 1)$ gives $6$. These are just the two partials."},
                     {"label": "Diagonal", "content": "$u = \\frac{1}{\\sqrt2}(1, 1)$: $\\frac{2 + 6}{\\sqrt2} \\approx 5.657$."},
                     {"label": "Best and flat", "content": "Along $\\nabla f$ itself the slope is $6.325$, more than any other direction. Along $(-6, 2)$, perpendicular to it, the slope is $0$: that's the contour."}],
                 "meta": {"insight": "No direction beats the gradient's. That's why every optimizer starts from it."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: which way up the hill?",
                 "data": {"steps": [
                     {"content": "Hill $h(x, y) = 100 - x^2 - 2y^2$. You stand at $(3, 1)$, height $89$."},
                     {"content": "$\\frac{\\partial h}{\\partial x} = -2x = -6$ and $\\frac{\\partial h}{\\partial y} = -4y = -4$, so $\\nabla h = [-6 \\;\\; -4]$."},
                     {"blank": True, "prompt": "The steepest uphill slope is $\\|\\nabla h\\| = \\sqrt{36 + 16} \\approx\\;?$ (two decimals)", "format": "numeric", "answer": "7.21"},
                     {"content": "The direction $(-6, -4)$ points back towards the summit at $(0, 0)$ ✓"}],
                     "explanation": "Length of the gradient = steepest slope."}},
                {"id": "u-critical", "type": "callout",
                 "data": {"variant": "note", "label": "Where the gradient vanishes",
                          "body": "At the summit $(0, 0)$ of the hill, $\\nabla h = [0 \\;\\; 0]$: no direction goes up. Such a point is a **[[critical point]]**. But a zero gradient doesn't guarantee a top or bottom: for $f = x^2 - y^2$ the origin is a **saddle** (up along $x$, down along $y$). Telling them apart needs second derivatives, the Hessian (A4.8). In high-dimensional deep-learning losses, saddles are far more common than bad local minima."}},
                {"id": "u-ml", "type": "worked-example", "title": "The gradient of a regression loss",
                 "data": [
                     {"label": "Model", "content": "Predict $\\hat y = wx + b$; for one example $(x, y) = (2, 5)$ the loss is $L(w, b) = (wx + b - y)^2$."},
                     {"label": "Partials (chain rule)", "content": "$\\frac{\\partial L}{\\partial w} = 2(wx + b - y)\\cdot x$ and $\\frac{\\partial L}{\\partial b} = 2(wx + b - y)\\cdot 1$."},
                     {"label": "At w = 1, b = 0", "content": "Prediction $2$, error $-3$, loss $9$. $\\nabla L = [-12 \\;\\; -6]$: the loss falls if $w$ and $b$ *increase*."},
                     {"label": "One descent step", "content": "With learning rate $0.05$: $w \\leftarrow 1 + 0.6 = 1.6$, $b \\leftarrow 0 + 0.3 = 0.3$. New prediction $3.5$, loss $2.25$: four times smaller."}],
                 "meta": {"insight": "$w$ gets the bigger nudge because the error is multiplied by $x = 2$: parameters attached to big inputs feel bigger gradients (one reason to scale features)."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "You stand on a contour line of a loss surface and step exactly along that line, a tiny distance. What happens to the loss, to first order?",
                 "data": {"options": ["It increases as fast as possible", "It stays (almost) the same", "It decreases as fast as possible", "It can't be predicted"],
                          "answer": "It stays the same.",
                          "explanation": "The contour is perpendicular to $\\nabla f$, so $D_u f = \\nabla f \\cdot u = 0$ along it."}},
                {"id": "u-counter", "type": "counterexample", "title": "Each partial alone can mislead",
                 "content": "For the bowl at $(1, 1)$, the partials are $2$ (east) and $6$ (north). If you only stepped downhill along the steeper axis (south) you'd go down at slope $6$, but the true steepest descent direction $-\\frac{(2, 6)}{\\sqrt{40}}$ goes down at $6.325$, and mixing both coordinates is what gets there.",
                 "meta": {"misconception": "The steepest direction is along whichever single axis has the biggest partial derivative.",
                          "correction": "The steepest direction combines all coordinates in proportion to their partials: it's the gradient direction."}},
                {"id": "u-pitfall", "type": "pitfall",
                 "meta": {"misconception": "When taking $\\frac{\\partial}{\\partial x}$ of $x^2y$, $y$ is a variable, so its derivative must appear too.",
                          "correction": "In a partial derivative the other variables are frozen constants: $\\frac{\\partial}{\\partial x}(x^2y) = 2xy$, just as $\\frac{d}{dx}(5x^2) = 10x$. The $y$ only gets differentiated in $\\frac{\\partial}{\\partial y}$."}},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "A partial derivative $\\frac{\\partial f}{\\partial x_i}$ is an ordinary derivative with every other variable frozen.",
                     "The gradient $\\nabla f$ collects them (a row vector in MML).",
                     "Directional derivative $D_u f = \\nabla f \\cdot u$: largest along $\\nabla f$ (steepest ascent, slope $\\|\\nabla f\\|$), zero along contours.",
                     "So the gradient is perpendicular to contour lines; $-\\nabla f$ is steepest descent.",
                     "$\\nabla f = 0$ at critical points: minima, maxima or saddles.",
                     "Training a model = computing $\\nabla L$ with respect to the parameters and stepping against it."],
                     "formulas": ["\\nabla f = \\left[\\frac{\\partial f}{\\partial x_1} \\; \\cdots \\; \\frac{\\partial f}{\\partial x_n}\\right]",
                                  "D_u f = \\nabla f \\cdot u = \\|\\nabla f\\|\\cos\\theta",
                                  "w \\leftarrow w - \\eta\\,\\nabla L(w)"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Freezing one variable at a time",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 3, "variable": "df_dy", "answer": "4"}]}},
                {"id": "r-code-num", "type": "runnable-code", "title": "Numerical gradient vs the formula",
                 "data": {"code": CODE_NUM, "editable": True, "packages": [], "expectedOutput": OUT_NUM}},
                {"id": "r-code-dir", "type": "runnable-code", "title": "Slopes in every direction",
                 "data": {"code": CODE_DIR, "editable": True, "packages": [], "expectedOutput": OUT_DIR}},
                {"id": "r-viz-saddle", "type": "visualizer", "title": "A saddle, x² − y²: the gradient is zero in the middle, but it's no minimum",
                 "data": {"lens": "gradient-field", "visualizerData": {
                     "expr": "x^2 - y^2", "range": {"x": [-2, 2], "y": [-2, 2]},
                     "show": ["contours", "arrows"], "probe": {"x": 0.8, "y": 0.4, "draggable": True},
                     "instructions": "Move the probe towards the centre: the gradient shrinks to zero. Uphill along $x$, downhill along $y$."}}},
                {"id": "r-we-3d", "type": "worked-example", "title": "More variables, same idea",
                 "data": [
                     {"label": "Product", "content": "$f(x, y, z) = xyz$: freeze two, differentiate the third. $\\nabla f = [yz \\;\\; xz \\;\\; xy]$, which is $[6 \\;\\; 3 \\;\\; 2]$ at $(1, 2, 3)$."},
                     {"label": "Linear", "content": "$f(w) = 2w_1 - w_2 + 4w_3 = a \\cdot w$ with $a = (2, -1, 4)$: $\\nabla f = [2 \\;\\; -1 \\;\\; 4]$ everywhere. The gradient of $a \\cdot w$ is $a$."}],
                 "meta": {"insight": "The linear rule is everywhere in ML: the gradient of a weighted sum with respect to the weights is the input."}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["Let $f(x, y) = x^3y^2$. Compute $\\frac{\\partial f}{\\partial x}$ at $(1, 2)$.",
                                    "Freeze $y$: $y^2$ is a constant factor.",
                                    "So $\\frac{\\partial f}{\\partial x} = 3x^2 \\cdot 2y$.",
                                    "At $(1, 2)$: $3 \\cdot 4 = 12$."],
                          "errorLine": 2,
                          "explanation": "$y^2$ is frozen, so it stays as it is: $\\frac{\\partial f}{\\partial x} = 3x^2y^2$. (Writing $2y$ differentiates $y$ too.) The value is $3 \\cdot 1 \\cdot 4 = 12$, which coincides here only because $y^2 = 2y$ at $y = 2$."}},
                {"id": "r-matching", "type": "matching", "title": "Match the function to its gradient",
                 "data": {"left": ["$x^2 + 3y^2$", "$xy$", "$100 - x^2 - 2y^2$", "$x^2 - y^2$", "$2x - y$"],
                          "right": ["$[2x \\;\\; 6y]$", "$[y \\;\\; x]$", "$[-2x \\;\\; -4y]$", "$[2x \\;\\; -2y]$", "$[2 \\;\\; -1]$"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Differentiate in $x$ with $y$ frozen, then in $y$ with $x$ frozen."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "$\\frac{\\partial f}{\\partial x}$ means…", "back": "The derivative in $x$ with all other variables held fixed."},
                     {"front": "$\\nabla f$", "back": "The row of all partial derivatives."},
                     {"front": "Directional derivative along unit $u$", "back": "$\\nabla f \\cdot u$."},
                     {"front": "Direction of steepest ascent", "back": "$\\nabla f$; its slope is $\\|\\nabla f\\|$."},
                     {"front": "Gradient vs contour lines", "back": "Perpendicular."},
                     {"front": "$\\nabla f = 0$ means…", "back": "A critical point: min, max or saddle."},
                     {"front": "Gradient of $a \\cdot w$ w.r.t. $w$", "back": "$a$."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain why the gradient is the direction of steepest ascent and why it is perpendicular to contour lines.",
                          "minChars": 80,
                          "modelAnswer": "Moving in a unit direction u changes f at rate ∇f · u = |∇f| cos θ. This is largest when θ = 0, i.e. when u points along the gradient, so that is the steepest way up, with slope |∇f|. Along a contour f does not change, so the rate is zero, which means cos θ = 0: the contour direction is at a right angle to the gradient.",
                          "rubric": ["Directional derivative = ∇f · u", "Maximised when u is aligned with ∇f (cos θ = 1)", "Zero change along a contour → perpendicular"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Find $\\nabla f$ for $f(x, y) = x^2y + y^3$ at $(1, 1)$.",
                 "solution": "$\\frac{\\partial f}{\\partial x} = 2xy = 2$, $\\frac{\\partial f}{\\partial y} = x^2 + 3y^2 = 4$, so $\\nabla f = [2 \\;\\; 4]$."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "At some point $\\nabla f = [3 \\;\\; 4]$. What's the steepest slope, and what's the slope in the direction $(4, -3)$?",
                 "solution": "Steepest slope $\\|\\nabla f\\| = 5$. $(4, -3)$ is perpendicular to $(3, 4)$ (dot product $12 - 12 = 0$), so the slope there is $0$: it's along the contour."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "For linear regression on the points $(0, 1), (1, 3), (2, 5), (3, 7), (4, 9)$ with $L(w, b) = \\frac15\\sum(wx_i + b - y_i)^2$, compute $\\nabla L$ at $w = b = 0$.",
                 "solution": "All errors are $-y_i$. $\\frac{\\partial L}{\\partial w} = \\frac25\\sum(-y_i)x_i = \\frac25(-70) = -28$; $\\frac{\\partial L}{\\partial b} = \\frac25\\sum(-y_i) = \\frac25(-25) = -10$. Both negative: increase $w$ and $b$."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "For $f(x, y) = x^2y + 3y$, what is $\\frac{\\partial f}{\\partial x}$ at $(1, 2)$?",
                     "answer": "4", "hint": "$2xy$."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "For $f(x, y, z) = xyz$, what is $\\frac{\\partial f}{\\partial y}$ at $(1, 2, 3)$?",
                     "answer": "3", "hint": "$xz$."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "If $\\nabla f = [3 \\;\\; 4]$, what is the steepest slope $\\|\\nabla f\\|$?",
                     "answer": "5", "hint": "$\\sqrt{9 + 16}$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "For $f = x^2 + 3y^2$ at $(1, 1)$, what is the directional derivative in the direction $(0, 1)$?",
                     "answer": "6", "hint": "It's just $\\frac{\\partial f}{\\partial y}$."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "For $L(w, b) = (2w + b - 5)^2$, what is $\\frac{\\partial L}{\\partial w}$ at $w = 1, b = 0$?",
                     "answer": "-12", "hint": "$2(2w + b - 5)\\cdot 2$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `numerical_gradient(f, v, h=1e-5)` for a function of a list `v`, using a central difference in each coordinate.",
                     "initialCode": "def numerical_gradient(f, v, h=1e-5):\n    # TODO\n    pass\n\nprint([round(g, 6) for g in numerical_gradient(lambda v: v[0] ** 2 + 3 * v[1] ** 2, [1.0, 1.0])])",
                     "solution": "def numerical_gradient(f, v, h=1e-5):\n    grad = []\n    for i in range(len(v)):\n        up, down = list(v), list(v)\n        up[i] += h\n        down[i] -= h\n        grad.append((f(up) - f(down)) / (2 * h))\n    return grad\n\nprint([round(g, 6) for g in numerical_gradient(lambda v: v[0] ** 2 + 3 * v[1] ** 2, [1.0, 1.0])])",
                     "expected": "[2.0, 6.0]",
                     "tests": "g = numerical_gradient(lambda v: v[0] * v[1] * v[2], [1.0, 2.0, 3.0])\nassert len(g) == 3 and all(abs(a - b) < 1e-7 for a, b in zip(g, [6, 3, 2]))\nv = [1.0, 1.0]\nnumerical_gradient(lambda v: v[0] + v[1], v)\nassert v == [1.0, 1.0], 'copy v before nudging it'",
                     "hints": ["Copy with `list(v)` so the caller's point isn't changed.", "Nudge only coordinate `i` up and down."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `mse_grad(w, b, xs, ys)` returning `(dL/dw, dL/db)` for $L = \\frac1n\\sum(wx_i + b - y_i)^2$.",
                     "initialCode": "def mse_grad(w, b, xs, ys):\n    # TODO\n    pass\n\nprint(mse_grad(0.0, 0.0, [0, 1, 2, 3, 4], [1, 3, 5, 7, 9]))",
                     "solution": "def mse_grad(w, b, xs, ys):\n    n = len(xs)\n    errs = [w * x + b - y for x, y in zip(xs, ys)]\n    dw = 2 * sum(e * x for e, x in zip(errs, xs)) / n\n    db = 2 * sum(errs) / n\n    return dw, db\n\nprint(mse_grad(0.0, 0.0, [0, 1, 2, 3, 4], [1, 3, 5, 7, 9]))",
                     "expected": "(-28.0, -10.0)",
                     "tests": "dw, db = mse_grad(0.0, 0.0, [0, 1, 2, 3, 4], [1, 3, 5, 7, 9])\nassert abs(dw + 28) < 1e-12 and abs(db + 10) < 1e-12\ndw, db = mse_grad(2.0, 1.0, [0, 1, 2, 3, 4], [1, 3, 5, 7, 9])\nassert abs(dw) < 1e-12 and abs(db) < 1e-12, 'zero gradient at the perfect fit'\ndw, db = mse_grad(1.0, 0.0, [2], [5])\nassert dw == -12 and db == -6",
                     "hints": ["Errors $e_i = wx_i + b - y_i$.", "$\\frac{\\partial L}{\\partial w} = \\frac2n\\sum e_i x_i$, $\\frac{\\partial L}{\\partial b} = \\frac2n\\sum e_i$."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Why does gradient descent step in the direction $-\\nabla L$?",
                     "options": ["It's the only direction we can compute", "It's the direction in which the loss decreases fastest (locally)", "It always lands exactly on the minimum", "It keeps the loss constant"], "correctAnswer": 1,
                     "explanation": "$-\\nabla L$ is steepest descent, by the directional-derivative argument."},
                    {"id": "pcon-2", "question": "On a contour plot, how is the gradient at a point oriented?",
                     "options": ["Along the contour line", "Perpendicular to the contour line, towards higher values", "Towards the origin", "At 45° to the contour"], "correctAnswer": 1,
                     "explanation": "No change along the contour, so the gradient is at right angles to it."},
                    {"id": "pcon-3", "question": "The gradient of a loss is $[0 \\;\\; 0]$ at some point. What can you conclude?",
                     "options": ["It's the global minimum", "It's a critical point: a minimum, maximum or saddle", "The model is perfect", "The loss is zero"], "correctAnswer": 1,
                     "explanation": "A zero gradient only says the surface is flat there to first order."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? (Select all.)",
             "options": ["A partial derivative holds all other variables fixed", "The gradient points in the direction of steepest ascent", "The gradient is parallel to contour lines", "$D_u f = \\nabla f \\cdot u$ for a unit vector $u$", "A zero gradient always means a minimum"],
             "correctAnswer": [0, 1, 3],
             "explanation": "The gradient is perpendicular to contours, and a zero gradient can also be a maximum or saddle."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "For $f(x, y) = x^3y^2$, what is $\\frac{\\partial f}{\\partial x}$ at $(1, 2)$?",
             "correctAnswer": "12",
             "explanation": "$3x^2y^2 = 3 \\cdot 1 \\cdot 4$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "Moving along a contour line, the function value changes as fast as possible.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: along a contour it doesn't change at all; fastest change is perpendicular to it."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "At a point, $\\nabla f = [2 \\;\\; 6]$. What is the slope in the direction $(1, 0)$?",
             "correctAnswer": "2",
             "explanation": "$\\nabla f \\cdot (1, 0) = 2$."},
            {"id": "q5", "type": "mcq", "dimension": "Theory",
             "question": "What is the gradient of $f(w) = a \\cdot w$ with respect to $w$?",
             "options": ["$w$", "$a$", "$a \\cdot w$", "$0$"], "correctAnswer": 1,
             "explanation": "Each partial $\\frac{\\partial}{\\partial w_i}\\sum_j a_jw_j = a_i$."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "If $\\nabla f = [3 \\;\\; 4]$ at a point, what is the largest possible directional derivative there?",
             "correctAnswer": "5",
             "explanation": "$\\|\\nabla f\\| = 5$, along the gradient."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This numerical gradient returns wrong values for every coordinate after the first. What's wrong?",
             "code": "def numerical_gradient(f, v, h=1e-5):\n    grad = []\n    for i in range(len(v)):\n        v[i] += h\n        up = f(v)\n        v[i] -= 2 * h\n        down = f(v)\n        grad.append((up - down) / (2 * h))\n    return grad",
             "options": ["`v[i]` is never restored, so each later coordinate is measured at a shifted point (and the caller's `v` is changed); add `v[i] += h` after, or work on copies", "It should divide by `h`", "Central differences don't work for several variables", "`range(len(v))` skips the last coordinate"], "correctAnswer": 0,
             "explanation": "After the loop body `v[i]` is left at `v[i] - h`. Every partial must be taken at the same point."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "In linear regression one feature is measured in rupees (values ~100,000), another as a fraction (~0.5). The gradient's component for the rupee weight is enormous. Why, and what's the usual fix?",
             "options": ["The partial of the loss w.r.t. a weight is proportional to its input, so large-valued features get huge gradients; scale the features to similar ranges", "The rupee feature is more important", "The loss is wrong", "Use a bigger learning rate"], "correctAnswer": 0,
             "explanation": "$\\frac{\\partial L}{\\partial w} \\propto x$. Feature scaling (A6, B2) evens this out."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps of one gradient-descent update for $L(w, b)$.",
             "items": ["Update $w \\leftarrow w - \\eta\\frac{\\partial L}{\\partial w}$, $b \\leftarrow b - \\eta\\frac{\\partial L}{\\partial b}$", "Compute the prediction errors on the data", "Compute the partials $\\frac{\\partial L}{\\partial w}$ and $\\frac{\\partial L}{\\partial b}$", "Make predictions with the current $w, b$"],
             "correctAnswer": [3, 1, 2, 0],
             "explanation": "Predict, measure errors, take partials, step."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"What is a gradient, and why do we move against it during training?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["The vector of partial derivatives of the loss with respect to every parameter",
                               "It points in the direction of steepest increase, with length equal to that steepest slope ($D_u L = \\nabla L \\cdot u$)",
                               "So $-\\nabla L$ is the locally fastest way to reduce the loss; a small step $w - \\eta\\nabla L$ lowers it"],
             "explanation": "Definition, steepest ascent, descent."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Gradients from scratch.**\n\n1. `partial(f, v, i)` and `numerical_gradient(f, v)` for a function of a list of numbers (don't change the caller's list!).\n2. `directional(f, v, u)` (normalise `u` first) and `steepest_direction(f, v)`, the unit vector along the gradient. Check that the slope along a contour is 0 and along the gradient is $\\|\\nabla f\\|$.\n3. Linear regression: the analytic `mse_grad(w, b, xs, ys)`, checked against your numerical gradient, then `fit` by gradient descent from $w = b = 0$. It should find $y = 2x + 1$ on the given points.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Partials and the gradient", "description": "Numerical partial derivatives in any number of variables.", "tests": M1_TESTS},
                {"id": "m2", "title": "Directions", "description": "Directional derivatives and the steepest direction.", "tests": M2_TESTS},
                {"id": "m3", "title": "Fit a line", "description": "Analytic MSE gradient and gradient descent.", "tests": M3_TESTS},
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
