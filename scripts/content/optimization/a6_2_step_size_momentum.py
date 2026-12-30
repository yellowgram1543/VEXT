"""
Generates A6.2 "Step Size and Momentum" (MML 7.1.1 and 7.1.2, written in our own words).

Run from the repo root:
    python3 scripts/content/optimization/a6_2_step_size_momentum.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "optimization", "chapters", "02-step-size-and-momentum.json")
PURPLE, ORANGE, GREY = "#7B287D", "#E07A5F", "#94A3B8"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def near(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
# f(w) = w^2 has curvature 2: factor 1 - 2*alpha
assert [round(1 - 2 * a, 9) for a in (0.1, 0.5, 0.9, 1, 1.1)] == [0.8, 0, -0.8, -1, -1.2]
assert round(1.2**10, 1) == 6.2 and 38 < 1.2**20 < 38.5
# velocity with beta 0.5: constant gradient 8, alternating gradient 8, -8
v, same = 0, []
for g in (8, 8, 8, 8):
    v = 0.5 * v + g
    same.append(v)
assert same == [8, 12, 14, 15] and 8 / (1 - 0.5) == 16
v, alt = 0, []
for g in (8, -8, 8, -8):
    v = 0.5 * v + g
    alt.append(v)
assert alt == [8, -4, 6, -5] and round(8 / 1.5, 2) == 5.33
# fill step: beta 0.9, gradient 10
assert 0.9 * 10 + 10 == 19 and near(10 / (1 - 0.9), 100) and near(0.01 * 100, 1)
# condition number 100
assert round(99 / 101, 3) == 0.980 and round(9 / 11, 3) == 0.818
assert math.ceil(math.log(0.01) / math.log(99 / 101)) == 231 and math.ceil(math.log(0.01) / math.log(9 / 11)) == 23
# the visualizer: x^2 + 25 y^2, eigenvalues 2 and 50
assert 50 / 2 == 25 and round(2 / 52, 3) == 0.038 and round(4 / (math.sqrt(50) + math.sqrt(2)) ** 2, 3) == 0.056 and round((4 / 6) ** 2, 2) == 0.44
# practice and quiz
assert near(1 - 0.3 * 4, -0.2) and 2 / 5 == 0.4 and near(0.9 * 10 + 3, 12) and near(1 / (1 - 0.95), 20) and near(0.1 * 2 / (1 - 0.9), 2)
assert 0.5 * (0.5 * 4 + 4) + 4 == 7 and near(1 - 0.3 * 5, -0.5) and near(0.01 / (1 - 0.99), 1)
assert near(abs(1 - 0.19 * 10), 0.9) and round(2 / 11, 2) == 0.18 and round(9 / 11, 2) == 0.82
# r-p3: momentum doubles the usable range at beta near 1
assert near(2 * (1 + 0.9) / 10, 0.38)

TRACE_CODE = """beta, lr, g = 0.5, 0.125, 8
v = 0
v = beta * v + g
v = beta * v + g
v = beta * v + g
step = lr * v"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": dict(ns)})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[3]["vars"]["v"] == 12.0 and TRACE[4]["vars"]["v"] == 14.0 and TRACE[5]["vars"]["step"] == 1.75
for step, note in zip(TRACE, [
        "The slope is the same everywhere: 8. Momentum keeps half of the old velocity.",
        "We start at rest.",
        "First step: just the gradient, as in plain gradient descent.",
        "Half of the old velocity plus the new gradient.",
        "It keeps growing, but more slowly. The limit is 8 / (1 − 0.5) = 16.",
        "Plain gradient descent would still move 0.125 · 8 = 1 per step."]):
    step["note"] = note

CODE_LR = """def final(lr, steps=20):
    w = 1.0
    for _ in range(steps):
        w = w - lr * 2 * w                  # f(w) = w^2
    return w

print('learning rate   factor   |w| after 20 steps')
for lr in [0.001, 0.1, 0.4, 0.5, 0.6, 0.9, 1.0, 1.1]:
    print(f'{lr:>13}   {1 - 2 * lr:>6.2f}   {abs(final(lr)):.6f}')"""

CODE_MOM = """def steps_needed(lam, lr, beta):
    # f(x) = 1/2 * sum(lam_i * x_i^2), starting at x_i = 1
    x = [1.0] * len(lam)
    v = [0.0] * len(lam)
    for step in range(1, 100000):
        v = [beta * vi + l * xi for vi, l, xi in zip(v, lam, x)]
        x = [xi - lr * vi for xi, vi in zip(x, v)]
        if max(abs(xi) for xi in x) < 1e-3:
            return step

print('condition number   plain steps   momentum steps')
for kappa in [10, 100, 1000]:
    lam = [1.0, kappa ** 0.5, float(kappa)]
    root = kappa ** 0.5
    plain = steps_needed(lam, 2 / (1 + kappa), 0.0)
    fast = steps_needed(lam, 4 / (1 + root) ** 2, ((root - 1) / (root + 1)) ** 2)
    print(f'{kappa:>16}   {plain:>11}   {fast:>14}')"""

OUT_LR, OUT_MOM = run(CODE_LR), run(CODE_MOM)
print(OUT_LR, OUT_MOM, sep="\n")
_rows = [[int(c) for c in r.split()] for r in OUT_MOM.split("\n")[1:]]
assert _rows[1] == [100, 346, 58] and all(m < p for _, p, m in _rows) and _rows[2][1] > 3000 and _rows[2][2] < 250

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np

# A long valley: f(x, y) = 1/2 (x^2 + 100 y^2), curvatures 1 and 100
CURVATURE = np.array([1.0, 100.0])


def valley(x):
    return 0.5 * np.sum(CURVATURE * x ** 2)


def valley_grad(x):
    return CURVATURE * x


def run(grad, x0, lr, beta, steps):
    # TODO: gradient descent with momentum. Start with v = 0, then repeat:
    #   v = beta * v + grad(x);   x = x - lr * v
    # Return all points as an array, the start included. beta = 0 is plain gradient descent.
    pass


def behaviour(lr, lam):
    # TODO: plain gradient descent along a direction with curvature lam.
    # Return "smooth" (no change of side), "zigzag" (changes sides but converges) or "diverges".
    # Never getting closer (factor exactly -1) counts as "diverges".
    pass


def best_of_sweep(f, grad, x0, lrs, beta, steps):
    # TODO: try every learning rate and return the one with the smallest final f.
    # Runs that end in inf or nan must never win.
    pass


def tuned_momentum(lam_min, lam_max):
    # TODO: return (lr, beta) for the best momentum on a bowl:
    # lr = 4 / (sqrt(lam_max) + sqrt(lam_min))^2
    # beta = ((sqrt(lam_max) - sqrt(lam_min)) / (sqrt(lam_max) + sqrt(lam_min)))^2
    pass


def count_steps(grad, x0, lr, beta, tol=1e-6, max_steps=100000):
    # TODO: how many steps until the gradient is shorter than tol?
    pass


start = [1.0, 1.0]
print("best plain rate:", best_of_sweep(valley, valley_grad, start, [0.0001, 0.001, 0.01, 0.019, 0.1], 0.0, 100))
print("plain steps:", count_steps(valley_grad, start, 2 / 101, 0.0))
tuned = tuned_momentum(1.0, 100.0)
if tuned:
    print("momentum steps:", count_steps(valley_grad, start, *tuned))
'''
M1_TESTS = """import numpy as np
_g = lambda x: np.array([8.0]) + 0 * x
_p = run(_g, [0], 0.125, 0.5, 4)
assert _p is not None, 'run returns nothing yet'
assert np.shape(_p) == (5, 1), 'the start plus one row per step'
assert np.allclose(_p[:, 0], [0, -1, -2.5, -4.25, -6.125]), 'on a constant slope the steps must grow: 1, 1.5, 1.75, 1.875. Keep v from step to step'
_q = lambda x: np.array([2 * x[0], 8 * x[1]])
_p = run(_q, [4, 2], 0.1, 0.0, 2)
assert np.allclose(_p, [[4, 2], [3.2, 0.4], [2.56, 0.08]]), 'with beta = 0 it must be plain gradient descent'
_p = run(_q, [4, 2], 0.1, 0.9, 2)
assert np.allclose(_p[2], [3.2 - 0.1 * (0.9 * 8 + 6.4), 0.4 - 0.1 * (0.9 * 16 + 3.2)]), 'use the gradient at the CURRENT point in every step'
_s = np.array([4.0, 2.0])
run(_q, _s, 0.1, 0.9, 3)
assert np.array_equal(_s, [4, 2]), 'do not change the starting point in place'"""
M2_TESTS = """import numpy as np
_b = behaviour(0.1, 2)
assert _b is not None, 'behaviour returns nothing yet'
assert _b == 'smooth' and behaviour(0.5, 2) == 'smooth', 'factors from 0 to 1 never change sides'
assert behaviour(0.75, 2) == 'zigzag', 'a factor between -1 and 0 changes sides but shrinks'
assert behaviour(1.0, 2) == 'diverges' and behaviour(3, 2) == 'diverges'
_f = lambda x: float(np.sum(x ** 2))
_g = lambda x: 2 * x
_r = best_of_sweep(_f, _g, [1.0], [0.001, 0.1, 0.4, 0.95, 1.5], 0.0, 30)
assert _r is not None, 'best_of_sweep returns nothing yet'
assert _r == 0.4
assert best_of_sweep(_f, _g, [1.0], [1e6, 0.01, 1e9], 0.0, 200) == 0.01, 'inf and nan must not win: nan < x is always False, so test np.isfinite'"""
M3_TESTS = """import numpy as np
_t = tuned_momentum(1.0, 100.0)
assert _t is not None, 'tuned_momentum returns nothing yet: return (lr, beta)'
assert abs(_t[0] - 4 / 121) < 1e-12 and abs(_t[1] - (9 / 11) ** 2) < 1e-12
assert np.allclose(tuned_momentum(3.0, 3.0), (1 / 3, 0)), 'a round bowl needs no momentum'
_c = np.array([1.0, 100.0])
_g = lambda x: _c * x
_n = count_steps(_g, [1.0, 1.0], 2 / 101, 0.0)
assert _n is not None, 'count_steps returns nothing yet'
assert abs(_n - 921) <= 1, 'plain gradient descent should need about 921 steps here'
assert count_steps(_g, [0.0, 0.0], 0.01, 0.0) == 0, 'already there: 0 steps'
_m = count_steps(_g, [1.0, 1.0], *_t)
assert _m < _n / 6, 'tuned momentum should be many times faster on this valley'
assert count_steps(_g, [1.0, 1.0], 1e-9, 0.0, max_steps=50) == 50, 'give up after max_steps'"""
_ns = {}
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "02-step-size-and-momentum.apply.py"), encoding="utf-8").read(), _ns)
import numpy as _np  # noqa: E402
_cv = _np.array([1.0, 100.0])
print("apply step counts:", _ns["count_steps"](lambda x: _cv * x, [1.0, 1.0], 2 / 101, 0.0),
      _ns["count_steps"](lambda x: _cv * x, [1.0, 1.0], *_ns["tuned_momentum"](1.0, 100.0)))
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "op-step-size-momentum",
    "slug": "02-step-size-and-momentum",
    "title": "Step Size and Momentum",
    "glossary": [
        {"term": "divergence", "definition": "When the steps get larger instead of smaller, so that the loss grows without limit, often ending in `inf` or `nan`."},
        {"term": "zigzagging", "definition": "Jumping from one side of a valley to the other because the learning rate is large compared with the curvature."},
        {"term": "learning rate schedule", "definition": "A plan that changes the learning rate during training, for example large at first and smaller later."},
        {"term": "momentum", "definition": "Gradient descent with memory: $\\mathbf{v} \\leftarrow \\beta\\mathbf{v} + \\nabla f(\\mathbf{x})$, then $\\mathbf{x} \\leftarrow \\mathbf{x} - \\alpha\\mathbf{v}$. Repeated directions build up speed, and zigzags cancel."},
        {"term": "velocity", "definition": "The vector $\\mathbf{v}$ in momentum: a sum of all past gradients in which old ones count less and less."},
        {"term": "effective learning rate", "definition": "$\\alpha/(1 - \\beta)$: how far momentum finally moves per unit of gradient if the slope stays the same."},
        {"term": "Nesterov momentum", "definition": "A variant that computes the gradient at the point where the momentum is about to carry you. It brakes earlier."},
        {"term": "learning rate sweep", "definition": "Trying several learning rates, usually spaced by factors such as 3 or 10, and comparing the loss curves."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Too Careful, Too Bold",
                 "content": "Meena adjusts the sugar in her chai, one try per day. In the first week she changes it by a single grain at a time. The chai does get better, but at this pace the perfect cup will take years.\n\nIn the second week she's impatient. Too sweet? She takes out three spoons. Now it's bitter, so she adds five. Then it's syrup. Every correction is bigger than the last mistake.\n\nThe method was the same both times; only the **step size** differed. It is the most important knob in all of machine learning. This chapter shows how to set it, and adds an old idea from physics that makes long valleys much faster: **momentum**."},
                {"id": "u-regimes", "type": "callout",
                 "data": {"variant": "theorem", "label": "One number decides everything",
                          "body": "From A6.1: along a direction with curvature $\\lambda$, every step multiplies the error by $1 - \\alpha\\lambda$. So there are only a few things that can happen:\n\n- $0 < \\alpha < \\frac{1}{\\lambda}$: the factor is between 0 and 1. You approach **smoothly** from one side.\n- $\\alpha = \\frac1\\lambda$: the factor is 0. One perfect jump.\n- $\\frac1\\lambda < \\alpha < \\frac2\\lambda$: the factor is negative. You **zigzag** from side to side, but still get closer.\n- $\\alpha = \\frac2\\lambda$: the factor is $-1$. You jump back and forth forever.\n- $\\alpha > \\frac2\\lambda$: the factor is below $-1$. Every jump is larger than the last: **[[divergence]]**.",
                          "proof": "The slope at distance $e$ from the minimum is $\\lambda e$. One step moves you by $-\\alpha\\lambda e$, so the new distance is $e - \\alpha\\lambda e = (1 - \\alpha\\lambda)\\,e$. Now go through the possible values of the factor."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "$f(w) = w^2$, starting at $w = 1$, with the learning rate $\\alpha = 1.1$. Where are you after 20 steps?",
                 "data": {"options": ["Very close to 0", "Jumping between 1 and −1", "Around 38, and moving further away", "Exactly at 0"],
                          "answer": "Around 38, and moving further away.",
                          "explanation": "The curvature is 2, so the factor is $1 - 2.2 = -1.2$. Each step changes the side and makes the distance 20% larger: $1.2^{20} \\approx 38$."}},
                {"id": "u-viz-regimes", "type": "visualizer", "title": "From crawling to exploding",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -3, "max": 3, "label": "w"},
                     "y": {"min": -0.3, "max": 9, "label": "loss"},
                     "params": [{"name": "a", "min": 0.01, "max": 1.04, "step": 0.01, "value": 0.1, "label": "learning rate"},
                                {"name": "k", "min": 0, "max": 10, "step": 1, "value": 0, "label": "steps taken"}],
                     "functions": [{"expr": "x^2", "label": "loss", "color": PURPLE},
                                   {"expr": "(2*(1 - 2*a)^k)^2 + 2*(2*(1 - 2*a)^k)*(x - 2*(1 - 2*a)^k)", "label": "slope here", "color": GREY, "dashed": True}],
                     "points": [{"x": "2*(1 - 2*a)^k", "y": "(2*(1 - 2*a)^k)^2", "label": "after k steps", "color": ORANGE}],
                     "instructions": "Step through each setting: $0.1$ (smooth), $0.5$ (one jump), $0.9$ (zigzag, still converging), $1.0$ (forever back and forth), $1.04$ (slowly climbing out). The distance between \"fast\" and \"broken\" is small."}}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: read the factor",
                 "data": {"steps": [
                     {"content": "A direction has curvature $\\lambda = 4$. The error starts at $e = 10$."},
                     {"blank": True, "prompt": "The learning rate must stay below the limit $2/\\lambda = \\;?$", "format": "numeric", "answer": "0.5"},
                     {"blank": True, "prompt": "With $\\alpha = 0.3$, the factor $1 - \\alpha\\lambda$ is $\\;?$", "format": "numeric", "answer": "-0.2", "tolerance": 0.001},
                     {"blank": True, "prompt": "So the error after one step is $\\;?$", "format": "numeric", "answer": "-2", "tolerance": 0.01}],
                     "explanation": "The error changes sign, so you've jumped to the other side, but it's 5 times smaller. A zigzag like this is fast, not bad."}},
                {"id": "u-valley", "type": "callout",
                 "data": {"variant": "key-idea", "label": "The dilemma in a valley",
                          "body": "In several dimensions, **one** learning rate has to serve all curvatures. In a long valley with $\\lambda = 1$ along the floor and $\\lambda = 100$ across it:\n\n- Across the valley, anything above $\\alpha = 0.02$ explodes.\n- Along the floor, $\\alpha = 0.02$ gives the factor $0.98$: a crawl.\n\nPlain gradient descent then jumps from wall to wall while it hardly moves forward. The best possible factor is $\\frac{\\kappa - 1}{\\kappa + 1} \\approx 0.980$ for $\\kappa = 100$: about 231 steps for an error below 1%. We need something better."}},
                {"id": "u-viz-lrs", "type": "visualizer", "title": "Three learning rates on the same bowl",
                 "data": {"lens": "optimizer-race", "visualizerData": {
                     "expr": "x^2 + 4*y^2", "range": {"x": [-6, 6], "y": [-4, 4]}, "start": [4, 1.5],
                     "optimizers": [{"type": "gd", "lr": 0.02, "label": "Too small"}, {"type": "gd", "lr": 0.2, "label": "About right"}, {"type": "gd", "lr": 0.255, "label": "Too large"}],
                     "steps": 40, "editable": ["lr"],
                     "instructions": "The limit for this bowl is $2/8 = 0.25$. Press play. The small rate creeps, the middle one zigzags a little and arrives, and the large one first improves and then climbs the walls. Watch the loss curves: an early drop doesn't prove that a learning rate is safe."}}},
                {"id": "u-mom", "type": "callout",
                 "data": {"variant": "definition", "label": "Momentum: a ball instead of a hiker",
                          "body": "A hiker stops after each step and looks again. A heavy ball keeps rolling. **[[momentum]]** gives gradient descent a memory, the **[[velocity]]** $\\mathbf{v}$:\n\n$$\\mathbf{v} \\leftarrow \\beta\\,\\mathbf{v} + \\nabla f(\\mathbf{x}), \\qquad \\mathbf{x} \\leftarrow \\mathbf{x} - \\alpha\\,\\mathbf{v}.$$\n\n$\\beta$ is between 0 and 1, typically $0.9$. It says how much of the old velocity survives each step. With $\\beta = 0$ you're back at plain gradient descent.\n\nThe velocity is a sum of all past gradients, in which older ones count less: $\\nabla_k + \\beta\\nabla_{k-1} + \\beta^2\\nabla_{k-2} + \\dots$"}},
                {"id": "u-we", "type": "worked-example", "title": "What momentum does to a valley",
                 "data": [
                     {"label": "Along the floor", "content": "The gradient keeps pointing the same way: $8, 8, 8, 8$. With $\\beta = 0.5$ the velocity is $8, 12, 14, 15, \\dots$ and approaches 16. **It speeds up.**"},
                     {"label": "Across the valley", "content": "The gradient flips at every step: $8, -8, 8, -8$. The velocity is $8, -4, 6, -5, \\dots$ and settles at about $\\pm 5.3$. **It calms down.**"},
                     {"label": "Together", "content": "The useful direction became twice as strong and the zigzag a third weaker, without knowing which direction was which."}],
                 "meta": {"insight": "Momentum adds up what past gradients agree on and cancels what they disagree on."}},
                {"id": "u-eff", "type": "callout",
                 "data": {"variant": "theorem", "label": "The effective learning rate",
                          "body": "On a constant slope $\\mathbf{g}$, the velocity approaches $\\frac{\\mathbf{g}}{1 - \\beta}$. So momentum finally moves as if the learning rate were\n\n$$\\frac{\\alpha}{1 - \\beta}.$$\n\nThis is the **[[effective learning rate]]**. For $\\beta = 0.9$ it's 10 times $\\alpha$, and for $\\beta = 0.99$ it's 100 times. If you raise $\\beta$, you often have to lower $\\alpha$.",
                          "proof": "After many steps, $\\mathbf{v} = \\mathbf{g}\\,(1 + \\beta + \\beta^2 + \\dots)$. The geometric series has the sum $\\frac{1}{1 - \\beta}$ for $|\\beta| < 1$."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "With $\\beta = 0.9$, how many times larger is the effective learning rate than $\\alpha$ on a constant slope?",
                          "format": "numeric", "answer": "10", "tolerance": 0.01,
                          "explanation": "$\\frac{1}{1 - 0.9} = 10$."}},
                {"id": "u-viz-mom", "type": "visualizer", "title": "Plain gradient descent against momentum",
                 "data": {"lens": "optimizer-race", "visualizerData": {
                     "expr": "x^2 + 25*y^2", "range": {"x": [-5, 5], "y": [-2, 2]}, "start": [4.5, 1],
                     "optimizers": [{"type": "gd", "lr": 0.038, "label": "Plain"}, {"type": "momentum", "lr": 0.038, "beta": 0.6, "label": "Momentum"}],
                     "steps": 60, "editable": ["lr"],
                     "instructions": "Both use the same learning rate, close to the best one for the plain version. Plain gradient descent bounces between the walls. Momentum wobbles at first, then runs down the valley, and may roll past the minimum before it settles. Compare the two loss curves."}}},
                {"id": "u-speed", "type": "callout",
                 "data": {"variant": "key-idea", "label": "How much faster?",
                          "body": "On a bowl with a well-chosen $\\alpha$ and $\\beta$, momentum replaces the condition number $\\kappa$ by its **square root**:\n\n$$\\frac{\\kappa - 1}{\\kappa + 1} \\quad\\longrightarrow\\quad \\frac{\\sqrt{\\kappa} - 1}{\\sqrt{\\kappa} + 1}.$$\n\nFor $\\kappa = 100$, the factor per step falls from $0.980$ to $0.818$ in the long run. The first steps are slower, because the ball must pick up speed. In the code of the next stage, one such run needs 58 steps instead of 346. The narrower the valley, the more momentum helps. On a round bowl it brings nothing."}},
                {"id": "u-counter", "type": "counterexample", "title": "The loss may go up, and that's fine",
                 "meta": {"misconception": "If the loss rises from one step to the next, momentum is broken.",
                          "correction": "Plain gradient descent with a small enough step always goes down. Momentum doesn't promise that: a ball rolls past the lowest point and up the other side before it returns. Judge the *trend* over many steps. Only a loss that keeps growing is a sign of trouble."}},
                {"id": "u-pitfall-small", "type": "pitfall",
                 "meta": {"misconception": "A smaller learning rate is always the safe choice.",
                          "correction": "It avoids explosions, but it can look like a finished training run: the loss falls a little, seems to level off, and you stop far from the minimum. It also gets stuck longer on plateaus. Find the largest rate that is stable, and go a bit below it."}},
                {"id": "u-pitfall-conv", "type": "pitfall",
                 "meta": {"misconception": "Every library means the same thing by \"momentum 0.9\".",
                          "correction": "Some use $\\mathbf{v} \\leftarrow \\beta\\mathbf{v} + \\nabla f$, as here and in PyTorch's SGD. Others use an average, $\\mathbf{v} \\leftarrow \\beta\\mathbf{v} + (1 - \\beta)\\nabla f$, as Adam does. With the average, the steps are $1 - \\beta$ times as long. If you copy a learning rate from one setting to the other, it can be off by a factor of 10."}},
                {"id": "u-find", "type": "callout",
                 "data": {"variant": "key-idea", "label": "How to choose a learning rate in practice",
                          "body": "You don't know the curvature of a real loss, so you try:\n\n1. Do a **[[learning rate sweep]]** with factors of 10, for example $1, 0.1, 0.01, 0.001$, for a short run each.\n2. Throw out those that diverge (a rising loss, `inf` or `nan`).\n3. Take the largest rate that is stable and falls quickly, then refine around it with factors of 2 or 3.\n4. Over a long run, **lower** the rate step by step with a [[learning rate schedule]]: large steps first to cover distance, small steps later to settle (C2.3).\n\nCompare on a **logarithmic** scale. The step from $0.001$ to $0.002$ matters as much as the one from $0.1$ to $0.2$."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Nesterov's look-ahead, and the best settings",
                 "content": "**[[Nesterov momentum]]** computes the gradient not where you are, but where the velocity is about to take you: $\\nabla f(\\mathbf{x} - \\alpha\\beta\\mathbf{v})$. If the ball is about to run up the other wall, it already feels the slope and brakes. For smooth convex functions this version comes with a proof of the fastest possible rate among methods that only use gradients. In deep learning the difference is usually small.\n\n**Optimal values on a bowl.** With curvatures between $\\lambda_{min}$ and $\\lambda_{max}$:\n\n$$\\alpha = \\frac{4}{(\\sqrt{\\lambda_{max}} + \\sqrt{\\lambda_{min}})^2}, \\qquad \\beta = \\left(\\frac{\\sqrt{\\kappa} - 1}{\\sqrt{\\kappa} + 1}\\right)^2.$$\n\n**A wider safe range.** With momentum the limit rises from $\\frac{2}{\\lambda_{max}}$ to $\\frac{2(1 + \\beta)}{\\lambda_{max}}$. So the *stable* rate hardly changes for $\\beta = 0.9$ (almost a factor of 2), although the *effective* one is 10 times larger.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**The first knob to tune.** If you have time to tune only one hyperparameter, tune the learning rate. A wrong value ruins every architecture.\n\n**Reading loss curves.** Loss jumps to `nan` after some steps: the rate is too high. Loss falls in a nearly straight, very gentle line: too low. Loss falls quickly, then jitters at a constant level: lower the rate now.\n\n**Warm-up.** At the start of training, the curvature of a large network can be extreme, so many recipes begin with a tiny rate and raise it over the first few hundred or thousand steps. Transformers in particular are trained like this.\n\n**Momentum everywhere.** SGD with momentum $0.9$ is still a standard choice for image models. Adam (C2.2) combines momentum with a separate step size for every parameter, which attacks the valley problem from a second side.\n\n**Momentum also averages noise.** With small random batches (A6.3) the gradients fluctuate, and the velocity smooths them."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "The factor $1 - \\alpha\\lambda$ decides: smooth, one jump, zigzag or divergence. The limit is $2/\\lambda$.",
                     "In a valley, the steepest direction limits the step and the flattest one crawls.",
                     "Momentum keeps a velocity: shared directions add up, and zigzags cancel.",
                     "On a constant slope, momentum multiplies the learning rate by $\\frac{1}{1 - \\beta}$.",
                     "Well tuned, it replaces $\\kappa$ by $\\sqrt{\\kappa}$.",
                     "With momentum, the loss may rise for a while. Watch the trend.",
                     "Search learning rates on a logarithmic scale and take one a bit below the largest stable value."],
                     "formulas": ["e_{k+1} = (1 - \\alpha\\lambda)\\,e_k",
                                  "\\mathbf{v} \\leftarrow \\beta\\mathbf{v} + \\nabla f(\\mathbf{x})",
                                  "\\mathbf{x} \\leftarrow \\mathbf{x} - \\alpha\\mathbf{v}",
                                  "\\alpha_{eff} = \\frac{\\alpha}{1 - \\beta}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Building up speed on a constant slope",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 3, "variable": "v", "answer": "12.0"},
                                      {"atStep": 4, "variable": "v", "answer": "14.0"}]}},
                {"id": "r-code-lr", "type": "runnable-code", "title": "Eight learning rates, one parabola",
                 "data": {"code": CODE_LR, "editable": True, "packages": [], "expectedOutput": OUT_LR}},
                {"id": "r-code-mom", "type": "runnable-code", "title": "The narrower the valley, the more momentum helps",
                 "data": {"code": CODE_MOM, "editable": True, "packages": [], "expectedOutput": OUT_MOM}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["A bowl has curvatures $\\lambda_{min} = 1$ and $\\lambda_{max} = 10$.",
                                    "Gradient descent converges for $\\alpha < 2/10 = 0.2$.",
                                    "Larger steps are faster, so $\\alpha = 0.19$ is the best choice.",
                                    "The error then shrinks as fast as possible."],
                          "errorLine": 2,
                          "explanation": "Close to the limit, the steep direction zigzags with the factor $1 - 1.9 = -0.9$. The best rate balances both ends: $\\frac{2}{1 + 10} \\approx 0.18$, with the factor $0.82$. \"Largest stable\" and \"fastest\" are close together, but they're not the same."}},
                {"id": "r-matching", "type": "matching", "title": "Match the loss curve to its cause",
                 "data": {"left": ["Falls for a few steps, then explodes to `nan`", "A nearly straight, gentle slope downwards", "Falls overall, with small waves", "Falls fast, then jitters around one level", "Falls quickly and smoothly to its lowest level"],
                          "right": ["Learning rate too high", "Learning rate too low", "Momentum rolling past the minimum", "Time to lower the learning rate", "A good learning rate"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Always plot the loss, best with a logarithmic axis."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Factor between $-1$ and 0", "back": "Zigzag, but it converges."},
                     {"front": "Factor below $-1$", "back": "Divergence."},
                     {"front": "Momentum update", "back": "$\\mathbf{v} \\leftarrow \\beta\\mathbf{v} + \\nabla f$, then $\\mathbf{x} \\leftarrow \\mathbf{x} - \\alpha\\mathbf{v}$."},
                     {"front": "Effective learning rate", "back": "$\\alpha/(1 - \\beta)$."},
                     {"front": "Why does momentum help in a valley?", "back": "Gradients along the floor add up; those across it cancel."},
                     {"front": "What does tuned momentum do to $\\kappa$?", "back": "It replaces it by $\\sqrt{\\kappa}$."},
                     {"front": "How should you space the learning rates in a sweep?", "back": "By factors (logarithmically), such as 10 or 3."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain why a heavy ball reaches the end of a long narrow valley sooner than a hiker who always takes the steepest way down.",
                          "minChars": 80,
                          "modelAnswer": "The steepest way down mostly points across the valley, so the hiker keeps crossing from wall to wall and hardly moves forward. The ball remembers its motion: the pushes from the left and right walls cancel, while the small push along the valley floor is the same every time and adds up. So it gets faster in the direction that matters. The price is that it can roll past the lowest point and has to come back.",
                          "rubric": ["Plain steps zigzag across the valley", "Opposite pushes cancel, and constant ones add up", "Mentions overshooting as the drawback"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Plain gradient descent works well with $\\alpha = 0.1$. You switch on momentum with $\\beta = 0.99$ and keep $\\alpha$. What happens to the effective rate, and what would you try?",
                 "solution": "It becomes $0.1/0.01 = 10$, a hundred times larger. The path will overshoot wildly and swing for a long time. Lower $\\alpha$ (for example to $0.001$ to $0.01$), or start with $\\beta = 0.9$."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "The loss doubled between step 100 and step 200, but it was still falling at step 90. Is it worth waiting?",
                 "solution": "Hardly. A steady rise over 100 steps isn't a momentum wave; it's divergence, perhaps because the path entered a region with more curvature. Go back to an earlier checkpoint and continue with a smaller learning rate."},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "$\\lambda_{max} = 10$. Up to which $\\alpha$ is plain gradient descent stable, and up to which with momentum $\\beta = 0.9$ (limit $\\frac{2(1 + \\beta)}{\\lambda_{max}}$)?",
                 "solution": "Plain: $0.2$. With momentum: $\\frac{2 \\times 1.9}{10} = 0.38$. The stable range nearly doubles, but the effective rate grows tenfold. That's the reason why momentum is so useful along flat directions."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "$\\alpha = 0.3$ and $\\lambda = 4$. What is the factor $1 - \\alpha\\lambda$?",
                     "answer": "-0.2", "tolerance": 0.001, "hint": "It's negative: the path changes sides."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "$\\lambda_{max} = 5$. From which learning rate on does gradient descent no longer converge?",
                     "answer": "0.4", "tolerance": 0.001, "hint": "$2/\\lambda_{max}$."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "$\\beta = 0.9$, the old velocity is 10 and the new gradient is 3. What is the new velocity?",
                     "answer": "12", "tolerance": 0.001, "hint": "$\\beta v + g$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "By which factor does momentum with $\\beta = 0.95$ increase the learning rate on a constant slope?",
                     "answer": "20", "tolerance": 0.01, "hint": "$\\frac{1}{1 - \\beta}$."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "The gradient is constantly 2, with $\\alpha = 0.1$ and $\\beta = 0.9$. How long is each step in the long run?",
                     "answer": "2", "tolerance": 0.01, "hint": "The velocity approaches $\\frac{2}{1 - 0.9} = 20$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `velocities(grads, beta)`: the list of velocities if momentum sees these gradients one after the other. Start with velocity 0.",
                     "initialCode": "def velocities(grads, beta):\n    # TODO: v = beta * v + g for each gradient\n    pass\n\nprint(velocities([8, 8, 8, 8], 0.5))\nprint(velocities([8, -8, 8, -8], 0.5))",
                     "solution": "def velocities(grads, beta):\n    v, out = 0.0, []\n    for g in grads:\n        v = beta * v + g\n        out.append(v)\n    return out\n\nprint(velocities([8, 8, 8, 8], 0.5))\nprint(velocities([8, -8, 8, -8], 0.5))",
                     "expected": "[8.0, 12.0, 14.0, 15.0]\n[8.0, -4.0, 6.0, -5.0]",
                     "tests": "assert list(velocities([8, 8, 8, 8], 0.5)) == [8, 12, 14, 15], 'start with v = 0 and keep it between the gradients'\nassert list(velocities([8, -8, 8, -8], 0.5)) == [8, -4, 6, -5]\nassert list(velocities([3, 1, 2], 0)) == [3, 1, 2], 'beta = 0 means no memory'\nassert abs(velocities([1] * 500, 0.9)[-1] - 10) < 1e-9",
                     "hints": ["Create `v` before the loop, not inside it."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "A training script should notice trouble by itself. Write `diverged(losses)`: `True` if any loss is `nan` or infinite, or if the last loss is larger than the first.",
                     "initialCode": "import math\n\ndef diverged(losses):\n    # TODO\n    pass\n\nprint(diverged([5.0, 3.0, 3.2, 2.0]), diverged([5.0, 9.0, float('nan')]))",
                     "solution": "import math\n\ndef diverged(losses):\n    if any(not math.isfinite(x) for x in losses):\n        return True\n    return losses[-1] > losses[0]\n\nprint(diverged([5.0, 3.0, 3.2, 2.0]), diverged([5.0, 9.0, float('nan')]))",
                     "expected": "False True",
                     "tests": "assert diverged([5.0, 3.0, 3.2, 2.0]) is False or diverged([5.0, 3.0, 3.2, 2.0]) == False, 'a small rise on the way is normal'\nassert diverged([1.0, float('nan')]) == True, 'nan > x is always False, so test for it separately'\nassert diverged([1.0, float('inf'), 0.5]) == True\nassert diverged([1.0, 2.0, 4.0]) == True\nassert diverged([1.0]) == False",
                     "hints": ["`math.isfinite(x)` is `False` for `nan` and for infinity."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Your path jumps from side to side, but the jumps get smaller. What does this tell you about $\\alpha$?",
                     "options": ["It's between $1/\\lambda$ and $2/\\lambda$ for some direction", "It's below $1/\\lambda$ in all directions", "It's above $2/\\lambda$", "Nothing"], "correctAnswer": 0,
                     "explanation": "A factor between $-1$ and 0: a change of sides, but convergence."},
                    {"id": "pcon-2", "question": "Which learning rates form a sensible first sweep?",
                     "options": ["0.1, 0.2, 0.3, 0.4", "0.50, 0.51, 0.52, 0.53", "1, 0.1, 0.01, 0.001", "1, 2, 3, 4"], "correctAnswer": 2,
                     "explanation": "You don't even know the order of magnitude yet, so change it by factors."},
                    {"id": "pcon-3", "question": "On which function does momentum bring the least advantage?",
                     "options": ["A long narrow valley", "A perfectly round bowl", "A valley with $\\kappa = 1000$", "A wide, gently sloping plateau"], "correctAnswer": 1,
                     "explanation": "With $\\kappa = 1$, plain gradient descent reaches the bottom in a single well-chosen step."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? Select all.",
             "options": ["With $\\beta = 0$, momentum is plain gradient descent", "With momentum, the loss falls at every single step", "On a constant slope, momentum speeds up to $\\alpha/(1 - \\beta)$ times the gradient", "The largest stable learning rate is always the fastest", "The steepest direction limits the learning rate"],
             "correctAnswer": [0, 2, 4],
             "explanation": "Momentum can overshoot, and close to the stability limit the zigzag makes progress slow."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "$\\beta = 0.5$, starting from velocity 0. The gradients are 4, 4 and 4. What is the velocity after the third one?",
             "correctAnswer": "7", "tolerance": 0.001,
             "explanation": "$4$, then $0.5 \\times 4 + 4 = 6$, then $0.5 \\times 6 + 4 = 7$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "If the training loss rises for a few steps while you use momentum, the learning rate must be too high.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: short rises are normal, because the path rolls past the minimum. A lasting upward trend is the warning sign."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "A direction has curvature $\\lambda = 5$, and $\\alpha = 0.3$. By which factor (with its sign) is the error multiplied in each step?",
             "correctAnswer": "-0.5", "tolerance": 0.001,
             "explanation": "$1 - 0.3 \\times 5 = -0.5$: the path changes sides and halves the distance."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "Why does momentum reduce the zigzag across a narrow valley?",
             "options": ["It lowers the learning rate automatically", "It ignores the steep directions", "It computes the Hessian", "Gradients that point in opposite directions in successive steps partly cancel in the velocity"], "correctAnswer": 3,
             "explanation": "Only gradients are used. The cancelling happens in the running sum."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "You use $\\alpha = 0.01$ and $\\beta = 0.99$. What is the effective learning rate on a constant slope?",
             "correctAnswer": "1", "tolerance": 0.001,
             "explanation": "$\\frac{0.01}{1 - 0.99} = 1$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This momentum code behaves exactly like plain gradient descent, whatever `beta` is. What's wrong?",
             "code": "for _ in range(steps):\n    v = np.zeros_like(x)\n    v = beta * v + grad(x)\n    x = x - lr * v",
             "options": ["`beta` must be larger than 1", "The velocity is reset to 0 in every step; create it once, before the loop", "It should be `x + lr * v`", "`np.zeros_like` returns random numbers"], "correctAnswer": 1,
             "explanation": "The memory is wiped before it can do anything."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "The loss falls nicely for 50 steps, then shoots up and becomes `nan`. What do you try first?",
             "options": ["Train longer", "Raise the learning rate, to get past the problem", "Lower the learning rate (for example by a factor of 3 to 10) and run again", "Remove half of the data"], "correctAnswer": 2,
             "explanation": "That's divergence: the path reached a region where the step is too long for the curvature. Warm-up and clipping very long gradients help as well."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for finding a good learning rate.",
             "items": ["Refine around the best stable value with factors of 2 or 3", "Run a short training for rates spaced by factors of 10", "Lower the rate towards the end of the long run", "Discard the rates that diverge"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Coarse search, discard, refine, schedule."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"What does momentum do, and why does it help? Can it hurt?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["It keeps a decaying sum of past gradients (velocity) and steps along it; $\\beta$ controls how long the memory lasts",
                               "In narrow valleys, components that change sign cancel and consistent ones add up, so progress depends on $\\sqrt{\\kappa}$ instead of $\\kappa$; it also smooths noisy gradients",
                               "It can overshoot and oscillate, and it raises the effective learning rate by $1/(1 - \\beta)$, so $\\alpha$ may have to be lowered"],
             "explanation": "Mechanism, benefit, and risk."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Race through a long valley.** The loss is $f(x, y) = \\frac12(x^2 + 100y^2)$: gentle along $x$, very steep along $y$. Find out how far plain gradient descent gets, and then beat it.\n\n1. `run`: gradient descent with momentum. With $\\beta = 0$ it must be exactly the plain version.\n2. `behaviour` and `best_of_sweep`: predict smooth, zigzag or divergence from the curvature, and pick the best rate from a list, without being fooled by `inf` and `nan`.\n3. `tuned_momentum` and `count_steps`: use the formulas for the best $\\alpha$ and $\\beta$ on a bowl, and count how many steps you save.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Momentum", "description": "Keep a velocity from step to step.", "tests": M1_TESTS},
                {"id": "m2", "title": "Learning rates", "description": "Predict the behaviour and run a safe sweep.", "tests": M2_TESTS},
                {"id": "m3", "title": "Beat plain gradient descent", "description": "Tuned momentum against the best plain rate.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], _q["id"]

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
