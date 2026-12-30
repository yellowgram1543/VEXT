"""
Generates A4.8 "The Hessian and Multivariate Taylor Series" (MML 5.7-5.8, written in our own words).

Run from the repo root:
    python3 scripts/content/vector-calculus/a4_8_hessian_taylor.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "vector-calculus", "chapters", "08-hessian-multivariate-taylor.json")

PURPLE, DARK, ORANGE, BLUE = "#7B287D", "#330C2F", "#E07A5F", "#3D8BFD"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def num_hess(f, x, h=1e-4):
    x = np.array(x, dtype=float)
    n = len(x)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            ei, ej = np.eye(n)[i] * h, np.eye(n)[j] * h
            H[i, j] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h * h)
    return H


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
# f = x^3 - 3x + y^2: critical points (1, 0) min, (-1, 0) saddle
F = lambda v: v[0] ** 3 - 3 * v[0] + v[1] ** 2  # noqa: E731
assert np.allclose(num_hess(F, [1, 0]), [[6, 0], [0, 2]], atol=1e-5)
assert np.allclose(num_hess(F, [-1, 0]), [[-6, 0], [0, 2]], atol=1e-5)
assert F([1, 0]) == -2 and F([-1, 0]) == 2
assert round(F([1.1, 0.2]), 3) == -1.929 and round(-2 + 3 * 0.01 + 0.04, 2) == -1.93
# mixed partials: f = x^2 y + y^3 at (1, 1): H = [[2, 2], [2, 6]], det 8
G = lambda v: v[0] ** 2 * v[1] + v[1] ** 3  # noqa: E731
assert np.allclose(num_hess(G, [1, 1]), [[2, 2], [2, 6]], atol=1e-5)
ev = np.linalg.eigvalsh([[2, 2], [2, 6]])
assert np.allclose(ev, [4 - math.sqrt(8), 4 + math.sqrt(8)]) and round(ev[0], 3) == 1.172 and round(ev[1], 3) == 6.828
# x^2 + xy + y^2: H = [[2, 1], [1, 2]], eigenvalues 1 and 3, det 3
assert np.allclose(np.linalg.eigvalsh([[2, 1], [1, 2]]), [1, 3])
# Newton on x^2 + xy + y^2 - 3x from (0, 0): one step to (2, -1)
Hq = np.array([[2.0, 1], [1, 2]])
step = np.linalg.solve(Hq, np.array([-3.0, 0]))
assert np.allclose(step, [-2, 1]) and np.allclose(np.zeros(2) - step, [2, -1])
assert 2 * 2 + (-1) - 3 == 0 and 2 + 2 * (-1) == 0
# GD on x^2 + 10 y^2 with lr 0.09 needs 70 steps to get within 1e-6; lr must be < 2 / 20
x = np.array([1.0, 1.0])
n_gd = 0
while np.linalg.norm(x) > 1e-6:
    x = x - 0.09 * np.array([2 * x[0], 20 * x[1]])
    n_gd += 1
assert n_gd == 70
# 1D: f'' of x^3 at 2 = 12 ; cos'' (0) = -1
# monkey/degenerate: x^4 + y^4 has H = 0 at the origin
assert np.allclose(num_hess(lambda v: v[0] ** 4 + v[1] ** 4, [0, 0]), 0, atol=1e-6)
# Rosenbrock Newton from (-1.2, 1): 6 steps
def rg(v):
    x, y = v
    return np.array([-2 * (1 - x) - 400 * x * (y - x * x), 200 * (y - x * x)])


def rh(v):
    x, y = v
    return np.array([[2 - 400 * (y - 3 * x * x), -400 * x], [-400 * x, 200]])


v = np.array([-1.2, 1.0])
for k in range(6):
    v = v - np.linalg.solve(rh(v), rg(v))
assert np.allclose(v, [1, 1], atol=1e-9)

TRACE_CODE = """x, y = 1, 1
fxx = 2 * y
fxy = 2 * x
fyy = 6 * y
det = fxx * fyy - fxy ** 2"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": dict(ns)})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[4]["vars"]["det"] == 8
TRACE[0]["note"] = "f(x, y) = x²y + y³. First partials: f_x = 2xy, f_y = x² + 3y²."
TRACE[1]["note"] = "Differentiate f_x = 2xy again in x: 2y."
TRACE[2]["note"] = "Differentiate f_x in y (or f_y in x, same answer): 2x."
TRACE[3]["note"] = "Differentiate f_y in y: 6y."
TRACE[4]["note"] = "det H = 2·6 − 2² = 8 > 0 with f_xx > 0: both eigenvalues positive, curving up in every direction here."

CODE_CLASSIFY = """import numpy as np

def f(v):
    x, y = v
    return x ** 3 - 3 * x + y ** 2

def hessian(f, v, h=1e-4):
    v = np.array(v, dtype=float)
    n = len(v)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            ei, ej = np.eye(n)[i] * h, np.eye(n)[j] * h
            H[i, j] = (f(v + ei + ej) - f(v + ei - ej) - f(v - ei + ej) + f(v - ei - ej)) / (4 * h * h)
    return H

for point in [(1, 0), (-1, 0)]:                  # where the gradient (3x² - 3, 2y) is zero
    H = hessian(f, point)
    eig = np.linalg.eigvalsh(H)
    kind = 'minimum' if eig.min() > 0 else 'maximum' if eig.max() < 0 else 'saddle'
    print(point, 'Hessian', np.round(H, 3) + 0.0, 'eigenvalues', np.round(eig, 3) + 0.0, '->', kind)"""

CODE_NEWTON = """import numpy as np

# f(x, y) = x² + 10y²: a long, narrow valley. Hessian = diag(2, 20).
grad = lambda v: np.array([2 * v[0], 20 * v[1]])
H = np.array([[2., 0.], [0., 20.]])

v, steps = np.array([1., 1.]), 0
while np.linalg.norm(v) > 1e-6:
    v = v - 0.09 * grad(v)                       # gradient descent (lr must stay below 2/20)
    steps += 1
print('gradient descent steps:', steps)

v = np.array([1., 1.])
v = v - np.linalg.solve(H, grad(v))              # one Newton step: use the curvature
print('after ONE Newton step:', v + 0.0)

v = np.array([1., 1.])
for _ in range(5):
    v = v - 0.11 * grad(v)                       # just above 2/20
print('lr 0.11 diverges:', np.linalg.norm(v) > 1)"""

OUT_CLASSIFY, OUT_NEWTON = run(CODE_CLASSIFY), run(CODE_NEWTON)
assert "(1, 0)" in OUT_CLASSIFY and "-> minimum" in OUT_CLASSIFY and "-> saddle" in OUT_CLASSIFY and "[2. 6.]" in OUT_CLASSIFY and "[-6.  2.]" in OUT_CLASSIFY
assert "gradient descent steps: 70" in OUT_NEWTON and "after ONE Newton step: [0. 0.]" in OUT_NEWTON and OUT_NEWTON.endswith("True")

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np

def numerical_hessian(f, x, h=1e-4):
    # TODO: n x n matrix of second partials, using
    # (f(x+ei+ej) - f(x+ei-ej) - f(x-ei+ej) + f(x-ei-ej)) / (4 h^2)
    pass

def numerical_gradient(f, x, h=1e-5):
    x = np.array(x, dtype=float)
    return np.array([(f(x + h * e) - f(x - h * e)) / (2 * h) for e in np.eye(len(x))])

def classify(H, tol=1e-6):
    # TODO: 'minimum', 'maximum', 'saddle', or 'inconclusive' from the eigenvalues of H
    pass

def taylor2(f, x0, delta):
    # TODO: second-order Taylor estimate of f(x0 + delta): f + g.d + 0.5 d.H.d
    pass

def newton(grad, hess, x0, steps=10):
    # TODO: repeat x <- x - H^{-1} grad (use np.linalg.solve, never inv); return x
    pass

def max_stable_lr(H):
    # TODO: the largest learning rate for which gradient descent on the quadratic
    # with Hessian H does not diverge: 2 / (largest eigenvalue)
    pass

print(numerical_hessian(lambda v: v[0] ** 2 * v[1] + v[1] ** 3, [1.0, 1.0]))
'''

M1_TESTS = """import numpy as np
H = numerical_hessian(lambda v: v[0] ** 2 * v[1] + v[1] ** 3, [1.0, 1.0])
assert H.shape == (2, 2) and np.allclose(H, [[2, 2], [2, 6]], atol=1e-4)
assert np.allclose(H, H.T, atol=1e-6), 'a Hessian of a smooth function is symmetric'
H3 = numerical_hessian(lambda v: v[0] * v[1] * v[2] + v[0] ** 2, [1.0, 2.0, 3.0])
assert H3.shape == (3, 3) and np.allclose(H3, [[2, 3, 2], [3, 0, 1], [2, 1, 0]], atol=1e-4)
A = np.array([[3., 1.], [1., 2.]])
assert np.allclose(numerical_hessian(lambda v: v @ A @ v, [0.3, -0.7]), 2 * A, atol=1e-4), 'Hessian of x^T A x (A symmetric) is 2A'"""

M2_TESTS = """import numpy as np
f = lambda v: v[0] ** 3 - 3 * v[0] + v[1] ** 2
assert classify(numerical_hessian(f, [1.0, 0.0])) == 'minimum'
assert classify(numerical_hessian(f, [-1.0, 0.0])) == 'saddle'
assert classify(np.array([[-2., 0.], [0., -1.]])) == 'maximum'
assert classify(np.array([[2., 1.], [1., 2.]])) == 'minimum'
assert classify(np.array([[1., 2.], [2., 1.]])) == 'saddle', 'look at the eigenvalues, not the diagonal'
assert classify(np.zeros((2, 2))) == 'inconclusive'
est = taylor2(f, np.array([1.0, 0.0]), np.array([0.1, 0.2]))
assert abs(est - (-1.93)) < 1e-4 and abs(est - f([1.1, 0.2])) < 0.002
g = lambda v: np.exp(v[0]) * np.cos(v[1])
err1 = abs(taylor2(g, np.zeros(2), np.array([0.1, 0.1])) - g([0.1, 0.1]))
err2 = abs(taylor2(g, np.zeros(2), np.array([0.05, 0.05])) - g([0.05, 0.05]))
assert err2 < err1 / 6, 'second-order Taylor error shrinks like |delta|^3'"""

M3_TESTS = """import numpy as np
grad = lambda v: np.array([2 * v[0] + v[1] - 3, v[0] + 2 * v[1]])
hess = lambda v: np.array([[2., 1.], [1., 2.]])
assert np.allclose(newton(grad, hess, np.zeros(2), steps=1), [2, -1]), 'a quadratic is solved in one Newton step'
rg = lambda v: np.array([-2 * (1 - v[0]) - 400 * v[0] * (v[1] - v[0] ** 2), 200 * (v[1] - v[0] ** 2)])
rh = lambda v: np.array([[2 - 400 * (v[1] - 3 * v[0] ** 2), -400 * v[0]], [-400 * v[0], 200]])
assert np.allclose(newton(rg, rh, np.array([-1.2, 1.0]), steps=6), [1, 1], atol=1e-8), 'Rosenbrock in 6 Newton steps'
H = np.array([[2., 0.], [0., 20.]])
lr = max_stable_lr(H)
assert abs(lr - 0.1) < 1e-12
for rate, should_converge in [(0.95 * lr, True), (1.05 * lr, False)]:
    v = np.array([1., 1.])
    for _ in range(300):
        v = v - rate * (H @ v)
    assert (np.linalg.norm(v) < 1e-3) == should_converge"""

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "vc-hessian",
    "slug": "08-hessian-multivariate-taylor",
    "title": "The Hessian and Multivariate Taylor Series",
    "glossary": [
        {"term": "second derivative", "definition": "The derivative of the derivative, $f''$: how fast the slope changes. Positive means curving up (like a cup), negative curving down."},
        {"term": "hessian", "definition": "The $n \\times n$ matrix of second partial derivatives $H_{ij} = \\frac{\\partial^2 f}{\\partial x_i \\partial x_j}$. For smooth functions it is symmetric.", "latex": "H = \\nabla^2 f"},
        {"term": "curvature", "definition": "How much a function bends. Along a unit direction $u$ it is $u^\\top H u$; the Hessian's eigenvalues are the curvatures along its eigenvectors."},
        {"term": "second-order taylor approximation", "definition": "$f(x + \\delta) \\approx f(x) + \\nabla f(x)\\,\\delta + \\tfrac12\\,\\delta^\\top H\\,\\delta$: a quadratic bowl (or saddle) that matches $f$'s value, slope and curvature at $x$."},
        {"term": "saddle point", "definition": "A critical point that is a minimum along some directions and a maximum along others: the Hessian has eigenvalues of both signs."},
        {"term": "newton's method", "definition": "Optimisation step $x \\leftarrow x - H^{-1}\\nabla f$: jump to the minimum of the local quadratic approximation. Very fast near a minimum, but needs (and must invert) the Hessian."},
        {"term": "condition number", "definition": "For a Hessian, the ratio of largest to smallest eigenvalue. Large values mean long, narrow valleys where plain gradient descent zig-zags slowly."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Bowl, Ridge or Saddle?",
                 "content": "Back on the foggy hill from A4.4. You find a spot where the ground is perfectly flat: the gradient is zero. Are you at the bottom of a valley, the top of a peak, or on a **saddle**, like a mountain pass that goes down towards the villages on two sides and up towards peaks on the other two?\n\nThe slope can't tell you: it's zero in every case. What tells you is how the slope **changes** as you move, the **curvature**. In one variable that's the second derivative $f''$; with many variables it's a whole matrix of second derivatives, the **Hessian**.\n\nThe Hessian also upgrades the tangent-plane approximation of A4.4 to a curved, quadratic one. That's what powers Newton's method, explains why some loss surfaces are slow to train on, and sets the largest learning rate gradient descent can survive."},
                {"id": "u-1d", "type": "callout",
                 "data": {"variant": "key-idea", "label": "One variable: the second derivative",
                          "body": "The **[[second derivative]]** $f''(x)$ is the slope of the slope. At a point where $f'(x) = 0$:\n\n- $f''(x) > 0$: the graph curves up, a **minimum** (like $x^2$);\n- $f''(x) < 0$: it curves down, a **maximum** (like $-x^2$);\n- $f''(x) = 0$: the test is **inconclusive** ($x^3$, $x^4$ and $-x^4$ all have $f' = f'' = 0$ at 0, yet behave differently).\n\nAnd A4.2's Taylor polynomial of degree 2, $f(a) + f'(a)(x - a) + \\tfrac12 f''(a)(x - a)^2$, is the parabola that hugs $f$ best at $a$."}},
                {"id": "u-def", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Hessian)",
                          "body": "For $f: \\mathbb{R}^n \\to \\mathbb{R}$, the **[[hessian]]** collects all second partial derivatives:\n\n$$H = \\nabla^2 f = \\begin{bmatrix} \\frac{\\partial^2 f}{\\partial x_1^2} & \\cdots & \\frac{\\partial^2 f}{\\partial x_1\\partial x_n} \\\\ \\vdots & \\ddots & \\vdots \\\\ \\frac{\\partial^2 f}{\\partial x_n\\partial x_1} & \\cdots & \\frac{\\partial^2 f}{\\partial x_n^2} \\end{bmatrix}.$$\n\nFor smooth functions the order of differentiation doesn't matter ($\\frac{\\partial^2 f}{\\partial x\\partial y} = \\frac{\\partial^2 f}{\\partial y\\partial x}$), so **$H$ is symmetric**. It is also the Jacobian of the gradient (A4.5)."}},
                {"id": "u-we", "type": "worked-example", "title": "The Hessian of x²y + y³",
                 "data": [
                     {"label": "First partials", "content": "$f_x = 2xy$, $f_y = x^2 + 3y^2$."},
                     {"label": "Second partials", "content": "$f_{xx} = 2y$, $f_{xy} = 2x$ (from $f_x$ in $y$), $f_{yx} = 2x$ (from $f_y$ in $x$: equal, as promised), $f_{yy} = 6y$."},
                     {"label": "At (1, 1)", "content": "$H = \\begin{bmatrix} 2 & 2 \\\\ 2 & 6 \\end{bmatrix}$, $\\det H = 8$, eigenvalues $4 \\pm \\sqrt8 \\approx 1.17$ and $6.83$."},
                     {"label": "Meaning", "content": "Both eigenvalues positive: $f$ curves up in every direction around $(1, 1)$, though about 6 times more steeply along one eigenvector than the other."}],
                 "meta": {"insight": "Mixed partials say how the slope in $x$ changes as you move in $y$."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "For $f(x, y) = x^2 + 3y^2$, what is the entry $\\frac{\\partial^2 f}{\\partial y^2}$ of the Hessian?",
                          "format": "numeric", "answer": "6",
                          "explanation": "$f_y = 6y$, and its derivative in $y$ is $6$."}},
                {"id": "u-taylor", "type": "callout",
                 "data": {"variant": "theorem", "label": "Multivariate Taylor, to second order",
                          "body": "Near $x$, a smooth function is approximately a quadratic, the **[[second-order taylor approximation]]**:\n\n$$f(x + \\delta) \\approx f(x) + \\nabla f(x)\\,\\delta + \\tfrac12\\,\\delta^\\top H(x)\\,\\delta.$$\n\nThe first two terms are A4.4's tangent plane; the last is the **[[curvature]]** correction, a quadratic form (A4.6). Along a unit direction $u$ the curvature is $u^\\top Hu$, and by A3.4–A3.5 its extremes are the largest and smallest eigenvalues of $H$, along the eigenvectors. MML 5.8 continues the series with third- and higher-order terms (tensors), but ML rarely goes beyond second order."}},
                {"id": "u-test", "type": "callout",
                 "data": {"variant": "theorem", "label": "The second-derivative test",
                          "body": "At a critical point ($\\nabla f = 0$) the linear term vanishes, so $f(x + \\delta) - f(x) \\approx \\tfrac12\\delta^\\top H\\delta$. Look at the eigenvalues of $H$:\n\n- all **positive** ($H$ positive definite): every direction curves up, a **local minimum**;\n- all **negative**: a **local maximum**;\n- **both signs**: a **[[saddle point]]**;\n- some **zero** (and the rest one sign): **inconclusive**, look at higher-order terms.\n\nFor $2 \\times 2$: $\\det H < 0$ means saddle; $\\det H > 0$ with $f_{xx} > 0$ means minimum."}},
                {"id": "u-we-classify", "type": "worked-example", "title": "Classifying the critical points of x³ − 3x + y²",
                 "data": [
                     {"label": "Gradient", "content": "$\\nabla f = [3x^2 - 3 \\;\\; 2y]$, zero at $(1, 0)$ and $(-1, 0)$."},
                     {"label": "Hessian", "content": "$H = \\begin{bmatrix} 6x & 0 \\\\ 0 & 2 \\end{bmatrix}$."},
                     {"label": "At (1, 0)", "content": "$H = \\begin{bmatrix} 6 & 0 \\\\ 0 & 2 \\end{bmatrix}$, eigenvalues $6, 2 > 0$: a **minimum**, value $-2$."},
                     {"label": "At (−1, 0)", "content": "$H = \\begin{bmatrix} -6 & 0 \\\\ 0 & 2 \\end{bmatrix}$, eigenvalues of both signs: a **saddle**, value $2$ (down along $x$, up along $y$)."},
                     {"label": "Taylor check", "content": "Near $(1, 0)$: $f(1 + \\delta_x, \\delta_y) \\approx -2 + 3\\delta_x^2 + \\delta_y^2$. At $\\delta = (0.1, 0.2)$ that gives $-1.93$; the true value is $-1.929$."}],
                 "meta": {"insight": "Same zero gradient, completely different shapes: only the Hessian tells them apart."}},
                {"id": "u-viz", "type": "visualizer", "title": "f = x³ − 3x + y²: a minimum at (1, 0) and a saddle at (−1, 0). Drag the probe to each",
                 "data": {"lens": "gradient-field", "visualizerData": {
                     "expr": "x^3 - 3*x + y^2", "range": {"x": [-2.2, 2.2], "y": [-2, 2]},
                     "show": ["contours", "arrows"], "probe": {"x": 0.3, "y": 1, "draggable": True},
                     "instructions": "Around $(1, 0)$ the contours are closed loops and every arrow points away: a minimum. Around $(-1, 0)$ the contours cross: arrows point in along $x$ and out along $y$, a saddle. At both, $\\|\\nabla f\\| = 0$."}}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: classify with the determinant",
                 "data": {"steps": [
                     {"content": "$f(x, y) = x^2 + xy + y^2$ has a critical point at the origin."},
                     {"content": "$H = \\begin{bmatrix} 2 & 1 \\\\ 1 & 2 \\end{bmatrix}$ everywhere (it's a quadratic)."},
                     {"blank": True, "prompt": "$\\det H = 2 \\cdot 2 - 1 \\cdot 1 = \\;?$", "format": "numeric", "answer": "3"},
                     {"content": "$\\det H > 0$ and $f_{xx} = 2 > 0$: a minimum. (Eigenvalues: 1 and 3.)"}],
                     "explanation": "Positive determinant + positive $f_{xx}$ = minimum."}},
                {"id": "u-newton", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Newton's method: jump to the bottom of the bowl",
                          "body": "Gradient descent uses only the slope, so it must take small, cautious steps. **[[newton's method]]** uses the quadratic approximation: setting the gradient of $f(x) + \\nabla f\\,\\delta + \\tfrac12\\delta^\\top H\\delta$ to zero gives $H\\delta = -\\nabla f^\\top$, so\n\n$$x \\leftarrow x - H^{-1}\\,\\nabla f(x)^\\top.$$\n\nOn a quadratic function this lands on the minimum in **one step**. For $f = x^2 + xy + y^2 - 3x$ from $(0, 0)$: $\\nabla f = [-3 \\;\\; 0]$, and one step reaches the exact minimum $(2, -1)$. Near any well-behaved minimum it converges extremely fast; far away it can head for a saddle or maximum, so practical versions add safeguards."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "Gradient descent on $f = x^2 + 10y^2$ (Hessian $\\text{diag}(2, 20)$) from $(1, 1)$. Which learning rate is the largest that still converges?",
                 "data": {"options": ["Anything below 1", "Anything below $2/2 = 1$", "Anything below $2/20 = 0.1$", "Any learning rate converges on a bowl"],
                          "answer": "Below 0.1.",
                          "explanation": "Along an eigenvector with curvature $\\lambda$, each step multiplies the error by $1 - \\eta\\lambda$; it shrinks only if $|1 - \\eta\\lambda| < 1$, i.e. $\\eta < 2/\\lambda$. The steepest direction ($\\lambda = 20$) sets the limit. With $\\eta = 0.09$ it takes 70 steps; Newton takes 1."}},
                {"id": "u-ml", "type": "case-study", "title": "The Hessian in machine learning",
                 "content": "**Learning rates.** The largest Hessian eigenvalue of the loss bounds the usable learning rate ($\\eta < 2/\\lambda_{\\max}$); the ratio $\\lambda_{\\max}/\\lambda_{\\min}$, the **[[condition number]]**, measures how stretched the valleys are and how slowly plain gradient descent zig-zags through them. Feature scaling, momentum and Adam (A6, C2) all fight bad conditioning.\n\n**Too big to build.** A model with $10^6$ parameters has a Hessian with $10^{12}$ entries, so deep learning never forms it. Instead it uses Hessian–vector products (one extra backward pass, A4.7) or cheap approximations (diagonal, Gauss–Newton, K-FAC).\n\n**Convexity.** If the Hessian is positive semi-definite everywhere, the function is convex and every critical point is a global minimum: true for linear and logistic regression (A6.5, B2). Deep-network losses have huge numbers of saddle points, which is why training uses noisy gradients rather than Newton's method."},
                {"id": "u-counter", "type": "counterexample", "title": "Positive diagonal, still a saddle",
                 "content": "$H = \\begin{bmatrix} 1 & 2 \\\\ 2 & 1 \\end{bmatrix}$ has positive diagonal entries, so the function curves up along both axes. But its eigenvalues are $3$ and $-1$: along $(1, -1)$ it curves **down**. The function $\\tfrac12(x^2 + 4xy + y^2)$ has a saddle at the origin.",
                 "meta": {"misconception": "If all the pure second derivatives $f_{x_ix_i}$ are positive, the point is a minimum.",
                          "correction": "Mixed partials can create downward-curving diagonal directions. Use the eigenvalues (or, for $2 \\times 2$, $\\det H > 0$ together with $f_{xx} > 0$)."}},
                {"id": "u-pitfall", "type": "pitfall",
                 "meta": {"misconception": "A zero gradient and an all-zero (or singular) Hessian means a minimum, since nothing is curving down.",
                          "correction": "It means the second-order test is **inconclusive**: $x^4 + y^4$ (minimum), $-x^4 - y^4$ (maximum) and $x^3$ (neither) all have $H = 0$ at the origin."}},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "The Hessian $H_{ij} = \\partial^2 f/\\partial x_i\\partial x_j$ is symmetric (for smooth $f$) and is the Jacobian of the gradient.",
                     "Second-order Taylor: $f(x + \\delta) \\approx f + \\nabla f\\,\\delta + \\tfrac12\\delta^\\top H\\delta$.",
                     "At a critical point: eigenvalues all $> 0$ minimum, all $< 0$ maximum, mixed signs saddle, zeros inconclusive.",
                     "Newton's method $x \\leftarrow x - H^{-1}\\nabla f$ solves a quadratic in one step.",
                     "Gradient descent needs $\\eta < 2/\\lambda_{\\max}$; a large condition number means slow zig-zagging.",
                     "Deep learning avoids forming $H$, using Hessian–vector products and approximations."],
                     "formulas": ["H = \\nabla^2 f = \\left[\\frac{\\partial^2 f}{\\partial x_i\\partial x_j}\\right]",
                                  "f(x + \\delta) \\approx f(x) + \\nabla f(x)\\,\\delta + \\tfrac12\\delta^\\top H\\delta",
                                  "x \\leftarrow x - H^{-1}\\nabla f(x)^\\top"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Second partials of x²y + y³ at (1, 1)",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 4, "variable": "det", "answer": "8"}]}},
                {"id": "r-code-classify", "type": "runnable-code", "title": "A numerical Hessian classifies the critical points",
                 "data": {"code": CODE_CLASSIFY, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_CLASSIFY}},
                {"id": "r-code-newton", "type": "runnable-code", "title": "Gradient descent vs Newton in a narrow valley",
                 "data": {"code": CODE_NEWTON, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_NEWTON}},
                {"id": "r-viz-valley", "type": "visualizer", "title": "x² + 10y²: a badly conditioned bowl (condition number 10)",
                 "data": {"lens": "gradient-field", "visualizerData": {
                     "expr": "x^2 + 10*y^2", "range": {"x": [-2, 2], "y": [-2, 2]},
                     "show": ["contours", "arrows"], "probe": {"x": 1.5, "y": 0.5, "draggable": True},
                     "instructions": "The steepest-descent arrow (orange) mostly points across the valley, not along it towards the minimum: gradient descent zig-zags. Newton's step uses $H^{-1}$ to point straight at the bottom."}}},
                {"id": "r-viz-taylor1d", "type": "visualizer", "title": "One variable: the order-2 Taylor parabola matches the curvature at the centre",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -3, "max": 3, "label": "x"}, "y": {"min": -4, "max": 4, "label": "y"},
                     "params": [{"name": "a", "min": -2.5, "max": 2.5, "step": 0.1, "value": 1, "label": "centre a"}],
                     "functions": [{"expr": "x^3 - 3*x", "label": "$x^3 - 3x$", "color": DARK}],
                     "points": [{"x": "a", "y": "a^3 - 3*a", "label": "centre", "color": PURPLE}],
                     "taylor": {"expr": "x^3 - 3*x", "at": "a", "maxOrder": 3},
                     "shadeBetween": None,
                     "instructions": "Set the order to 2. At $a = 1$ the parabola opens upwards ($f'' = 6 > 0$, a minimum); at $a = -1$ downwards ($f'' = -6$, a maximum). At $a = 0$, $f'' = 0$."}}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["$f(x, y) = \\tfrac12(x^2 + 4xy + y^2)$ has $\\nabla f = 0$ at the origin.",
                                    "Its Hessian is $H = \\begin{bmatrix} 1 & 2 \\\\ 2 & 1 \\end{bmatrix}$.",
                                    "Both diagonal entries are positive, so $f$ curves up in every direction.",
                                    "Therefore the origin is a local minimum."],
                          "errorLine": 2,
                          "explanation": "The diagonal only covers the $x$- and $y$-axes. The eigenvalues are $3$ and $-1$ ($\\det H = -3 < 0$): along $(1, -1)$ the function curves down. It's a saddle."}},
                {"id": "r-matching", "type": "matching", "title": "Match the Hessian at a critical point to its type",
                 "data": {"left": ["$\\begin{bmatrix} 6 & 0 \\\\ 0 & 2 \\end{bmatrix}$", "$\\begin{bmatrix} -6 & 0 \\\\ 0 & 2 \\end{bmatrix}$", "$\\begin{bmatrix} -2 & 0 \\\\ 0 & -1 \\end{bmatrix}$", "$\\begin{bmatrix} 0 & 0 \\\\ 0 & 0 \\end{bmatrix}$", "$\\begin{bmatrix} 1 & 2 \\\\ 2 & 1 \\end{bmatrix}$"],
                          "right": ["minimum", "saddle (signs differ on the diagonal)", "maximum", "inconclusive", "saddle (hidden: eigenvalues 3, −1)"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Always decide by the eigenvalues."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "$H_{ij}$", "back": "$\\frac{\\partial^2 f}{\\partial x_i\\partial x_j}$; $H$ is symmetric."},
                     {"front": "Second-order Taylor", "back": "$f + \\nabla f\\,\\delta + \\tfrac12\\delta^\\top H\\delta$."},
                     {"front": "All Hessian eigenvalues $> 0$ at a critical point", "back": "Local minimum."},
                     {"front": "Mixed-sign eigenvalues", "back": "Saddle point."},
                     {"front": "Newton step", "back": "$x - H^{-1}\\nabla f$."},
                     {"front": "Largest stable GD learning rate on a quadratic", "back": "$2/\\lambda_{\\max}$."},
                     {"front": "Condition number", "back": "$\\lambda_{\\max}/\\lambda_{\\min}$: large = narrow valleys, slow GD."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain how the Hessian tells a minimum from a saddle at a point where the gradient is zero.",
                          "minChars": 80,
                          "modelAnswer": "With zero gradient, the second-order Taylor expansion says f(x + δ) − f(x) ≈ ½ δᵀHδ, so the change depends only on the curvature in the direction δ. If every eigenvalue of H is positive, this is positive for every direction and the point is a minimum; if the eigenvalues have both signs, some directions go up and others go down, so it is a saddle.",
                          "rubric": ["Zero gradient leaves the quadratic term ½δᵀHδ", "Eigenvalues give curvature along directions", "All positive → min, mixed signs → saddle"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Find and classify the critical points of $f(x, y) = x^2 - 4x + y^3 - 3y$.",
                 "solution": "$\\nabla f = [2x - 4 \\;\\; 3y^2 - 3] = 0$ at $(2, 1)$ and $(2, -1)$. $H = \\begin{bmatrix} 2 & 0 \\\\ 0 & 6y \\end{bmatrix}$: at $(2, 1)$ eigenvalues $2, 6$, a minimum; at $(2, -1)$ eigenvalues $2, -6$, a saddle."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "A loss has Hessian eigenvalues between $0.01$ and $50$ near its minimum. What learning rate limit does that give gradient descent, and why will it be slow?",
                 "solution": "$\\eta < 2/50 = 0.04$. Along the flattest direction each step only shrinks the error by a factor $1 - 0.04 \\times 0.01 = 0.9996$: thousands of steps. Condition number $5000$."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "Why don't we train deep networks with Newton's method?",
                 "solution": "The Hessian has (parameters)² entries ($10^{12}$ for a million parameters): impossible to store or invert. Also, far from a minimum Newton's step can head towards saddles, which are everywhere in deep-network losses. Approximations and Hessian–vector products are used instead."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "What is $f''(2)$ for $f(x) = x^3$?",
                     "answer": "12", "hint": "$f'' = 6x$."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "For $f = x^2y + y^3$, what is $\\frac{\\partial^2 f}{\\partial x\\partial y}$ at $(1, 1)$?",
                     "answer": "2", "hint": "Differentiate $f_x = 2xy$ in $y$."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "What is $\\det H$ for $f = x^2 + xy + y^2$?",
                     "answer": "3", "hint": "$H = \\begin{bmatrix} 2 & 1 \\\\ 1 & 2 \\end{bmatrix}$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "Gradient descent on a quadratic with Hessian eigenvalues 2 and 20. What is the largest learning rate that still converges?",
                     "answer": "0.1", "hint": "$2/\\lambda_{\\max}$."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "Near $(1, 0)$, $x^3 - 3x + y^2 \\approx -2 + 3\\delta_x^2 + \\delta_y^2$. What does this give for $\\delta = (0.1, 0.2)$?",
                     "answer": "-1.93", "hint": "$-2 + 0.03 + 0.04$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `classify(H)` returning `'minimum'`, `'maximum'`, `'saddle'` or `'inconclusive'` from the eigenvalues of the symmetric matrix `H`.",
                     "initialCode": "import numpy as np\n\ndef classify(H, tol=1e-6):\n    # TODO: use np.linalg.eigvalsh\n    pass\n\nprint(classify(np.array([[6., 0.], [0., 2.]])))",
                     "solution": "import numpy as np\n\ndef classify(H, tol=1e-6):\n    eig = np.linalg.eigvalsh(H)\n    if np.any(np.abs(eig) <= tol):\n        return 'saddle' if eig.min() < -tol and eig.max() > tol else 'inconclusive'\n    if np.all(eig > 0):\n        return 'minimum'\n    if np.all(eig < 0):\n        return 'maximum'\n    return 'saddle'\n\nprint(classify(np.array([[6., 0.], [0., 2.]])))",
                     "expected": "minimum",
                     "tests": "import numpy as np\nassert classify(np.array([[-6., 0.], [0., 2.]])) == 'saddle'\nassert classify(np.array([[-2., 0.], [0., -1.]])) == 'maximum'\nassert classify(np.array([[1., 2.], [2., 1.]])) == 'saddle', 'decide by eigenvalues, not the diagonal'\nassert classify(np.zeros((2, 2))) == 'inconclusive'",
                     "hints": ["`np.linalg.eigvalsh` for symmetric matrices.", "Check for (near-)zero eigenvalues first."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `newton_step(grad, H, x)` that returns $x - H^{-1}\\nabla f(x)$ using `np.linalg.solve`.",
                     "initialCode": "import numpy as np\n\ndef newton_step(grad, H, x):\n    # TODO\n    pass\n\ngrad = lambda v: np.array([2 * v[0] + v[1] - 3, v[0] + 2 * v[1]])\nH = np.array([[2., 1.], [1., 2.]])\nprint(np.round(newton_step(grad, H, np.zeros(2)), 6) + 0.0)",
                     "solution": "import numpy as np\n\ndef newton_step(grad, H, x):\n    return x - np.linalg.solve(H, grad(x))\n\ngrad = lambda v: np.array([2 * v[0] + v[1] - 3, v[0] + 2 * v[1]])\nH = np.array([[2., 1.], [1., 2.]])\nprint(np.round(newton_step(grad, H, np.zeros(2)), 6) + 0.0)",
                     "expected": "[ 2. -1.]",
                     "tests": "import numpy as np\ng = lambda v: np.array([2 * v[0], 20 * v[1]])\nassert np.allclose(newton_step(g, np.diag([2., 20.]), np.array([1., 1.])), 0)\nassert np.allclose(newton_step(grad, H, np.array([5., 5.])), [2, -1]), 'one step from anywhere on a quadratic'",
                     "hints": ["Solve $H\\,s = \\nabla f$ for the step $s$.", "Then return `x - s`."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Why is the Hessian of a smooth function symmetric?",
                     "options": ["By definition of matrices", "Mixed partial derivatives don't depend on the order of differentiation", "Because the gradient is symmetric", "It isn't in general"], "correctAnswer": 1,
                     "explanation": "$\\partial^2 f/\\partial x\\partial y = \\partial^2 f/\\partial y\\partial x$ for smooth $f$."},
                    {"id": "pcon-2", "question": "Why does Newton's method solve a quadratic function's minimum in one step?",
                     "options": ["It uses a huge learning rate", "Its quadratic model is the function itself, and it jumps straight to that model's minimum", "It guesses", "Quadratics have no Hessian"], "correctAnswer": 1,
                     "explanation": "For a quadratic, the second-order Taylor expansion is exact."},
                    {"id": "pcon-3", "question": "What does a large condition number of the loss Hessian mean for gradient descent?",
                     "options": ["It converges in one step", "Long, narrow valleys: the stable learning rate is set by the steepest direction, so progress along flat directions is very slow", "The loss is convex", "Nothing"], "correctAnswer": 1,
                     "explanation": "$\\eta < 2/\\lambda_{\\max}$ makes steps tiny along small-$\\lambda$ directions."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? (Select all.)",
             "options": ["The Hessian of a smooth function is symmetric", "At a critical point with mixed-sign Hessian eigenvalues there is a saddle", "Positive diagonal entries of $H$ guarantee a minimum", "Newton's method minimises a quadratic in one step", "Gradient descent on a quadratic needs $\\eta < 2/\\lambda_{\\max}$"],
             "correctAnswer": [0, 1, 3, 4],
             "explanation": "Positive diagonal is not enough: decide by the eigenvalues."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "For $f = x^2y + y^3$ at $(1, 1)$, what is $\\det H$?",
             "correctAnswer": "8",
             "explanation": "$H = \\begin{bmatrix} 2 & 2 \\\\ 2 & 6 \\end{bmatrix}$, $12 - 4$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "If $\\nabla f = 0$ and $H = 0$ at a point, it must be a minimum.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: inconclusive ($x^4$, $-x^4$, $x^3$ all qualify)."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "For $f = x^3 - 3x + y^2$, what is $\\frac{\\partial^2 f}{\\partial x^2}$ at $(-1, 0)$?",
             "correctAnswer": "-6",
             "explanation": "$6x = -6$: curving down in $x$, while $f_{yy} = 2$ curves up: a saddle."},
            {"id": "q5", "type": "mcq", "dimension": "Theory",
             "question": "At a critical point, $H = \\begin{bmatrix} 1 & 2 \\\\ 2 & 1 \\end{bmatrix}$. What is it?",
             "options": ["Minimum", "Maximum", "Saddle", "Inconclusive"], "correctAnswer": 2,
             "explanation": "Eigenvalues $3$ and $-1$ (or $\\det H = -3 < 0$)."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "A quadratic loss has Hessian eigenvalues 0.5 and 8. What is the largest learning rate for which gradient descent converges?",
             "correctAnswer": "0.25",
             "explanation": "$2/\\lambda_{\\max} = 2/8$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This critical-point classifier calls the saddle of $\\tfrac12(x^2 + 4xy + y^2)$ a minimum. What's wrong?",
             "code": "def classify(H):\n    if all(H[i][i] > 0 for i in range(len(H))):\n        return 'minimum'\n    if all(H[i][i] < 0 for i in range(len(H))):\n        return 'maximum'\n    return 'saddle'",
             "options": ["It checks only the diagonal; use the eigenvalues of H (np.linalg.eigvalsh)", "It should check the gradient", "The signs are reversed", "It needs the third derivative"], "correctAnswer": 0,
             "explanation": "Mixed partials can make diagonal directions curve the other way."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "Training loss decreases very slowly; analysis shows Hessian eigenvalues from $10^{-3}$ to $10^{2}$. Raising the learning rate makes training diverge. What's the diagnosis?",
             "options": ["Ill-conditioning: the steepest direction caps the learning rate while flat directions need many steps; feature scaling, momentum or adaptive optimizers help", "Too little data", "A bug in backprop", "The model is at a maximum"], "correctAnswer": 0,
             "explanation": "Condition number $10^5$."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for finding and classifying the critical points of $f(x, y)$.",
             "items": ["Read off min / max / saddle from the signs of the eigenvalues", "Compute the gradient", "Solve $\\nabla f = 0$", "Evaluate the Hessian at each solution and find its eigenvalues"],
             "correctAnswer": [1, 2, 3, 0],
             "explanation": "Gradient, solve, Hessian, eigenvalue signs."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"What is the Hessian, and why don't we use Newton's method to train deep networks?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["The matrix of second partials; it gives the curvature in every direction and the second-order Taylor model $f + \\nabla f\\,\\delta + \\tfrac12\\delta^\\top H\\delta$",
                               "Its eigenvalues classify critical points and set learning-rate limits / conditioning; Newton uses $x - H^{-1}\\nabla f$",
                               "For deep nets $H$ has (parameters)² entries and the loss is full of saddles, so we use first-order methods, Hessian–vector products or approximations"],
             "explanation": "Definition, uses, why not Newton at scale."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Curvature in code.** NumPy is available.\n\n1. `numerical_hessian(f, x)` with the four-point formula; check symmetry and that the Hessian of $x^\\top Ax$ is $2A$.\n2. `classify(H)` by eigenvalues, and `taylor2(f, x0, delta)`, the second-order Taylor estimate (the tests check its error shrinks like $|\\delta|^3$).\n3. `newton(grad, hess, x0, steps)` (it should solve a quadratic in one step and the Rosenbrock function from $(-1.2, 1)$ in six), and `max_stable_lr(H)` $= 2/\\lambda_{\\max}$, tested just below and just above the limit.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Numerical Hessian", "description": "All second partials, in any dimension.", "tests": M1_TESTS},
                {"id": "m2", "title": "Classify and approximate", "description": "The second-derivative test and the quadratic Taylor model.", "tests": M2_TESTS},
                {"id": "m3", "title": "Use the curvature", "description": "Newton's method and the learning-rate limit.", "tests": M3_TESTS},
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
