"""
Generates A4.3 "Integrals" (the integration background MML uses in Ch. 6, written in our own words).

Run from the repo root:
    python3 scripts/content/vector-calculus/a4_3_integrals.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "vector-calculus", "chapters", "03-integrals.json")

PURPLE, DARK, ORANGE, BLUE = "#7B287D", "#330C2F", "#E07A5F", "#3D8BFD"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def close(a, b, tol=1e-9):
    return math.isclose(a, b, rel_tol=tol, abs_tol=tol)


def riemann(f, a, b, n, rule):
    w = (b - a) / n
    if rule == "left":
        return w * sum(f(a + i * w) for i in range(n))
    if rule == "right":
        return w * sum(f(a + (i + 1) * w) for i in range(n))
    return w * sum(f(a + (i + 0.5) * w) for i in range(n))


def trapezoid(f, a, b, n):
    w = (b - a) / n
    return w * (f(a) / 2 + sum(f(a + i * w) for i in range(1, n)) + f(b) / 2)


def phi(x):
    return math.exp(-x * x / 2) / math.sqrt(2 * math.pi)


def normal_prob_exact(a, b):
    return 0.5 * (math.erf(b / math.sqrt(2)) - math.erf(a / math.sqrt(2)))


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
sq = lambda x: x * x  # noqa: E731
# tap: r(t) = 10 - 2t on [0, 5] -> 25 litres (a triangle, 1/2 * 5 * 10)
assert close(trapezoid(lambda t: 10 - 2 * t, 0, 5, 7), 25) and 0.5 * 5 * 10 == 25 and 10 * 5 - 5 ** 2 == 25
# x^2 on [0, 2]: exact 8/3
assert riemann(sq, 0, 2, 4, "left") == 1.75 and riemann(sq, 0, 2, 4, "right") == 3.75
assert trapezoid(sq, 0, 2, 4) == 2.75 and riemann(sq, 0, 2, 4, "mid") == 2.625
assert round(8 / 3, 4) == 2.6667
assert trapezoid(sq, 0, 2, 2) == 3
# error rates
e_t4, e_t8 = abs(trapezoid(sq, 0, 2, 4) - 8 / 3), abs(trapezoid(sq, 0, 2, 8) - 8 / 3)
e_l4, e_l8 = abs(riemann(sq, 0, 2, 4, "left") - 8 / 3), abs(riemann(sq, 0, 2, 8, "left") - 8 / 3)
assert close(e_t4 / e_t8, 4, 1e-6) and 1.7 < e_l4 / e_l8 < 2.0
# FTC examples
assert close(trapezoid(math.exp, 0, 1, 20000), math.e - 1, 1e-8) and round(math.e - 1, 4) == 1.7183
assert close(trapezoid(lambda x: 1 / x, 1, math.e, 20000), 1, 1e-8)
assert close(trapezoid(math.sin, 0, math.pi, 20000), 2, 1e-8)
assert close(trapezoid(lambda x: x, -1, 1, 10), 0)
assert close(trapezoid(lambda x: x ** 3, -1, 1, 10), 0)
assert 3 ** 3 / 3 == 9 and 4 ** 2 - 1 ** 2 == 15 and 2 ** 3 == 8
# sin trapezoid
assert round(trapezoid(math.sin, 0, math.pi, 4), 4) == 1.8961
# bell curve
assert close(trapezoid(lambda x: math.exp(-x * x), -6, 6, 1000), math.sqrt(math.pi), 1e-9)
assert round(normal_prob_exact(-1, 1), 4) == 0.6827 and round(normal_prob_exact(-2, 2), 4) == 0.9545
assert round(trapezoid(phi, -1, 1, 1000), 4) == 0.6827
assert round(phi(0), 4) == 0.3989
# ROC AUC with the trapezoid rule
FPR, TPR = [0, 0.1, 0.3, 0.6, 1], [0, 0.5, 0.8, 0.95, 1]
AUC = sum((FPR[i + 1] - FPR[i]) * (TPR[i] + TPR[i + 1]) / 2 for i in range(4))
assert close(AUC, 0.8075)

# Code trace: left, right and trapezoid for x^2 on [0, 2], n = 4 (exact in binary)
TRACE_CODE = """a, b, n = 0, 2, 4
w = (b - a) / n
left = w * (0 ** 2 + 0.5 ** 2 + 1 ** 2 + 1.5 ** 2)
right = w * (0.5 ** 2 + 1 ** 2 + 1.5 ** 2 + 2 ** 2)
trap = (left + right) / 2"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": dict(ns)})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[4]["vars"]["trap"] == 2.75
TRACE[1]["note"] = "Four strips of width 0.5."
TRACE[2]["note"] = "Left endpoints: every rectangle sits under the rising curve, so 1.75 is too small."
TRACE[3]["note"] = "Right endpoints: every rectangle pokes above it, so 3.75 is too big."
TRACE[4]["note"] = "Averaging them is the trapezoid rule: 2.75, close to the exact 8/3 ≈ 2.667."

CODE_RULES = """def f(x):
    return x ** 2

def left(f, a, b, n):
    w = (b - a) / n
    return w * sum(f(a + i * w) for i in range(n))

def midpoint(f, a, b, n):
    w = (b - a) / n
    return w * sum(f(a + (i + 0.5) * w) for i in range(n))

def trapezoid(f, a, b, n):
    w = (b - a) / n
    return w * (f(a) / 2 + sum(f(a + i * w) for i in range(1, n)) + f(b) / 2)

exact = 8 / 3                                     # from the fundamental theorem
for n in [4, 16, 64]:
    errs = [abs(rule(f, 0, 2, n) - exact) for rule in (left, midpoint, trapezoid)]
    print(f'n = {n:>2}: left {errs[0]:.1e}  midpoint {errs[1]:.1e}  trapezoid {errs[2]:.1e}')"""

CODE_BELL = """import math

def phi(x):                                       # the standard normal (bell) curve
    return math.exp(-x * x / 2) / math.sqrt(2 * math.pi)

def trapezoid(f, a, b, n=1000):
    w = (b - a) / n
    return w * (f(a) / 2 + sum(f(a + i * w) for i in range(1, n)) + f(b) / 2)

print('total area     ', round(trapezoid(phi, -8, 8), 6))
for k in [1, 2, 3]:
    exact = math.erf(k / math.sqrt(2))            # the exact value, from a special function
    print(f'area in [-{k}, {k}]', round(trapezoid(phi, -k, k), 4), ' exact', round(exact, 4))"""

OUT_RULES, OUT_BELL = run(CODE_RULES), run(CODE_BELL)
assert "n =  4: left 9.2e-01  midpoint 4.2e-02  trapezoid 8.3e-02" in OUT_RULES
assert "total area      1.0" in OUT_BELL and "area in [-1, 1] 0.6827  exact 0.6827" in OUT_BELL

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import math

def riemann(f, a, b, n, rule='left'):
    # TODO: n strips of width (b - a) / n; rule is 'left', 'right' or 'mid'
    pass

def trapezoid(f, a, b, n):
    # TODO: w * (f(a)/2 + f(x_1) + ... + f(x_{n-1}) + f(b)/2)
    pass

def error_ratio(f, a, b, exact, n):
    # TODO: (trapezoid error with n strips) / (trapezoid error with 2n strips)
    pass

def normal_pdf(x, mu=0.0, sigma=1.0):
    # TODO: exp(-(x - mu)^2 / (2 sigma^2)) / (sigma * sqrt(2 pi))
    pass

def normal_prob(a, b, mu=0.0, sigma=1.0, n=1000):
    # TODO: probability that a normal value lands in [a, b] = area under the pdf
    pass

def auc(xs, ys):
    # TODO: area under a curve given only as points (x sorted), by the trapezoid rule
    pass

print(trapezoid(lambda x: x ** 2, 0, 2, 4))
'''

M1_TESTS = """import math
sq = lambda x: x ** 2
assert riemann(sq, 0, 2, 4, 'left') == 1.75
assert riemann(sq, 0, 2, 4, 'right') == 3.75
assert riemann(sq, 0, 2, 4, 'mid') == 2.625
assert riemann(sq, 0, 2, 4) == 1.75, "the default rule is 'left'"
assert abs(riemann(math.sin, 0, math.pi, 1000, 'mid') - 2) < 1e-5
assert abs(riemann(lambda t: 10 - 2 * t, 0, 5, 1000, 'mid') - 25) < 1e-9, "the closing tap delivers 25 litres\""""

M2_TESTS = """import math
sq = lambda x: x ** 2
assert trapezoid(sq, 0, 2, 4) == 2.75 and trapezoid(sq, 0, 2, 2) == 3
assert abs(trapezoid(math.exp, 0, 1, 2000) - (math.e - 1)) < 1e-6
assert abs(trapezoid(lambda x: x, -1, 1, 7)) < 1e-12, 'signed area cancels'
r = error_ratio(sq, 0, 2, 8 / 3, 4)
assert abs(r - 4) < 1e-6, 'doubling n divides the trapezoid error by 4'
assert abs(error_ratio(math.exp, 0, 1, math.e - 1, 10) - 4) < 0.01"""

M3_TESTS = """import math
assert abs(normal_pdf(0) - 1 / math.sqrt(2 * math.pi)) < 1e-12
assert abs(normal_pdf(5, mu=5, sigma=2) - 1 / (2 * math.sqrt(2 * math.pi))) < 1e-12
assert abs(normal_prob(-1, 1) - math.erf(1 / math.sqrt(2))) < 1e-6
assert abs(normal_prob(-8, 8) - 1) < 1e-6, 'a density has total area 1'
assert abs(normal_prob(160, 180, mu=170, sigma=10) - normal_prob(-1, 1)) < 1e-6, 'one sigma either side, any mu and sigma'
assert abs(auc([0, 0.1, 0.3, 0.6, 1], [0, 0.5, 0.8, 0.95, 1]) - 0.8075) < 1e-12
assert abs(auc([0, 1], [0, 1]) - 0.5) < 1e-12, 'a random classifier has AUC 0.5'"""

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "vc-integrals",
    "slug": "03-integrals",
    "title": "Integrals",
    "glossary": [
        {"term": "integral", "definition": "$\\int_a^b f(x)\\,dx$: the signed area between the graph of $f$ and the $x$-axis from $a$ to $b$; equivalently the total accumulated from a rate $f$.", "latex": "\\int_a^b f(x)\\,dx"},
        {"term": "riemann sum", "definition": "An approximation of an integral by $n$ thin rectangles: $\\sum_i f(x_i)\\,\\Delta x$, with $x_i$ a left, right or middle point of each strip."},
        {"term": "antiderivative", "definition": "A function $F$ with $F' = f$. Antiderivatives of the same $f$ differ only by a constant.", "latex": "F' = f"},
        {"term": "fundamental theorem of calculus", "definition": "Integration undoes differentiation: $\\int_a^b f(x)\\,dx = F(b) - F(a)$ for any antiderivative $F$, and $\\frac{d}{dx}\\int_a^x f(t)\\,dt = f(x)$."},
        {"term": "trapezoid rule", "definition": "Numerical integration by straight-line pieces: $\\Delta x\\,\\big(\\tfrac12 f(x_0) + f(x_1) + \\dots + f(x_{n-1}) + \\tfrac12 f(x_n)\\big)$. Its error falls like $1/n^2$."},
        {"term": "signed area", "definition": "Area above the axis counts positive, area below counts negative, so they can cancel."},
        {"term": "probability density", "definition": "A non-negative function with total area 1; the probability of landing in $[a, b]$ is the area under it from $a$ to $b$ (A5.4)."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "How Much Water Went into the Tank?",
                 "content": "Meena fills the stall's water tank. The tap starts at 10 litres per minute, and she slowly closes it, so the flow is\n\n$$r(t) = 10 - 2t \\text{ litres/min}, \\quad 0 \\leq t \\leq 5.$$\n\nHow much water went in? If the flow were constant you'd multiply rate × time. It isn't, so chop the 5 minutes into tiny slices, treat the rate as constant inside each one, and add up rate × slice. On the graph of $r$, each slice is a thin rectangle, and the total is the **area under the rate curve**: here a triangle, $\\tfrac12 \\cdot 5 \\cdot 10 = 25$ litres.\n\nThat \"add up infinitely many thin slices\" is the **integral**. A4.1 went from an amount to its rate; integrals go back from a rate to the amount. In ML they turn up as probabilities (areas under densities), expected values, and the AUC score of a classifier."},
                {"id": "u-def", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Integral)",
                          "body": "Split $[a, b]$ into $n$ strips of width $\\Delta x = \\frac{b - a}{n}$ and pick a point $x_i$ in each. The **[[riemann sum]]** $\\sum_{i} f(x_i)\\,\\Delta x$ adds up the rectangles. The **[[integral]]** is what these sums approach as the strips get thinner:\n\n$$\\int_a^b f(x)\\,dx = \\lim_{n \\to \\infty}\\sum_{i=1}^{n} f(x_i)\\,\\Delta x.$$\n\nThe $\\int$ is a stretched S for \"sum\", and $dx$ is the infinitely thin width. Parts of the graph below the axis count as negative: it's a **[[signed area]]**."}},
                {"id": "u-viz-riemann", "type": "visualizer", "title": "Left Riemann sum of x² on [0, 2]: more rectangles, closer to the true area",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -0.2, "max": 2.4, "label": "x"}, "y": {"min": -0.3, "max": 4.5, "label": "y"},
                     "params": [{"name": "n", "min": 1, "max": 40, "step": 1, "value": 4, "label": "rectangles n"}],
                     "functions": [{"expr": "x >= 0 and x < 2 ? (floor(x * n / 2) * 2 / n)^2 : NaN", "label": "left rectangles", "color": ORANGE},
                                   {"expr": "x^2", "label": "$f(x) = x^2$", "color": DARK}],
                     "points": [],
                     "shadeBetween": {"f": 0, "from": 0, "to": 2},
                     "instructions": "The shaded area is the Riemann sum. With $n = 4$ it is 1.75; the true area is $8/3 \\approx 2.667$. Drag **n** up and watch the gaps close."}}},
                {"id": "u-we", "type": "worked-example", "title": "Four strips under x² on [0, 2]",
                 "data": [
                     {"label": "Strips", "content": "$\\Delta x = 0.5$; the points are $0, 0.5, 1, 1.5, 2$ with $f$ values $0, 0.25, 1, 2.25, 4$."},
                     {"label": "Left sum", "content": "$0.5\\,(0 + 0.25 + 1 + 2.25) = 1.75$: too small, every rectangle sits under the rising curve."},
                     {"label": "Right sum", "content": "$0.5\\,(0.25 + 1 + 2.25 + 4) = 3.75$: too big."},
                     {"label": "Better rules", "content": "Their average, the **[[trapezoid rule]]**, gives $2.75$; using strip midpoints gives $2.625$. The exact answer (next) is $\\frac83 \\approx 2.667$."}],
                 "meta": {"insight": "Left and right sums trap the answer between them for a rising function; smarter rules land much closer with the same $n$."}},
                {"id": "u-ftc", "type": "callout",
                 "data": {"variant": "theorem", "label": "The fundamental theorem of calculus",
                          "body": "If $F$ is any **[[antiderivative]]** of $f$ (meaning $F' = f$), then\n\n$$\\int_a^b f(x)\\,dx = F(b) - F(a).$$\n\nSo instead of adding infinitely many rectangles, find a function whose derivative is $f$ and subtract its values at the ends. Example: $F(x) = \\frac{x^3}{3}$ has $F' = x^2$, so $\\int_0^2 x^2\\,dx = \\frac{8}{3} - 0$.",
                          "proof": "Let $A(x) = \\int_a^x f(t)\\,dt$ be the area so far. Moving $x$ by a little $h$ adds a thin strip of height about $f(x)$ and width $h$, so $\\frac{A(x + h) - A(x)}{h} \\to f(x)$: $A$ is an antiderivative of $f$. Any two antiderivatives differ by a constant $C$ (their difference has slope 0 everywhere), so $F = A + C$ and $F(b) - F(a) = A(b) - A(a) = A(b) - 0$, the whole area."}},
                {"id": "u-table", "type": "comparison",
                 "data": {"headers": ["$f(x)$", "An antiderivative $F(x)$", "Check: $F' = f$"],
                          "items": [
                              ["$x^n$ ($n \\neq -1$)", "$\\dfrac{x^{n+1}}{n + 1}$", "power rule backwards"],
                              ["$\\dfrac{1}{x}$", "$\\ln|x|$", "the missing $n = -1$ case"],
                              ["$e^x$", "$e^x$", "its own derivative"],
                              ["$\\sin x$", "$-\\cos x$", "$(-\\cos x)' = \\sin x$"],
                              ["$\\cos x$", "$\\sin x$", "$(\\sin x)' = \\cos x$"],
                              ["$a\\,f + b\\,g$", "$a\\,F + b\\,G$", "integrals are linear too"]]}},
                {"id": "u-we-ftc", "type": "worked-example", "title": "Three integrals by the fundamental theorem",
                 "data": [
                     {"label": "The tap", "content": "$\\int_0^5 (10 - 2t)\\,dt = \\big[10t - t^2\\big]_0^5 = 50 - 25 = 25$ litres, the same as the triangle."},
                     {"label": "Exponential", "content": "$\\int_0^1 e^x\\,dx = e^1 - e^0 = e - 1 \\approx 1.7183$."},
                     {"label": "One sine arch", "content": "$\\int_0^\\pi \\sin x\\,dx = (-\\cos\\pi) - (-\\cos 0) = 1 + 1 = 2$."},
                     {"label": "Cancelling", "content": "$\\int_{-1}^{1} x\\,dx = \\frac12 - \\frac12 = 0$: the area below the axis on the left cancels the area above on the right."}],
                 "meta": {"insight": "$\\big[F(x)\\big]_a^b$ is shorthand for $F(b) - F(a)$."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "What is $\\int_0^2 3x^2\\,dx$?",
                          "format": "numeric", "answer": "8",
                          "explanation": "An antiderivative is $x^3$, so $2^3 - 0^3 = 8$."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: area by antiderivative",
                 "data": {"steps": [
                     {"content": "Find $\\int_1^4 2x\\,dx$."},
                     {"content": "An antiderivative of $2x$ is $x^2$ (check: $(x^2)' = 2x$)."},
                     {"blank": True, "prompt": "$4^2 - 1^2 = \\;?$", "format": "numeric", "answer": "15"},
                     {"content": "Geometrically: a trapezoid with parallel sides $f(1) = 2$ and $f(4) = 8$ and width 3, area $3 \\cdot \\frac{2 + 8}{2} = 15$ ✓"}],
                     "explanation": "Antiderivative at the top end minus at the bottom end."}},
                {"id": "u-numeric", "type": "callout",
                 "data": {"variant": "key-idea", "label": "When there is no formula: numerical integration",
                          "body": "Many integrals have no antiderivative you can write down. The bell curve $e^{-x^2}$ is the famous one. Then we add up strips on a computer:\n\n- **left/right sums**: error shrinks like $\\frac1n$ (double $n$, halve the error);\n- **trapezoid** (join the points with straight lines) and **midpoint**: error shrinks like $\\frac{1}{n^2}$ (double $n$, error ÷ 4).\n\nIn NumPy: `np.trapezoid(y, x)`. For functions given only as a table of points (like an ROC curve), the trapezoid rule is the natural choice."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "With the trapezoid rule on 4 strips, the error for $\\int_0^2 x^2\\,dx$ is about $0.083$. You double to 8 strips. Roughly what will the error be?",
                 "data": {"options": ["About $0.083$", "About $0.042$", "About $0.021$", "Exactly 0"],
                          "answer": "About 0.021, a quarter of before.",
                          "explanation": "The trapezoid error falls like $1/n^2$, so doubling $n$ divides it by 4. A left sum would only halve its error."}},
                {"id": "u-bell", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Preview: probability as area",
                          "body": "The standard normal **[[probability density]]** is the bell curve\n\n$$\\varphi(x) = \\frac{1}{\\sqrt{2\\pi}}\\,e^{-x^2/2}.$$\n\nThe $\\frac{1}{\\sqrt{2\\pi}}$ is there so its total area is exactly 1 (it comes from $\\int_{-\\infty}^{\\infty}e^{-x^2}dx = \\sqrt\\pi$). The probability that a normal value lands between $a$ and $b$ is the area $\\int_a^b \\varphi(x)\\,dx$: about $0.6827$ for $[-1, 1]$ and $0.9545$ for $[-2, 2]$. A5.4 builds on exactly this."}},
                {"id": "u-viz-bell", "type": "visualizer", "title": "Probability as area: drag the interval [a, b] under the bell curve",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -4, "max": 4, "label": "x"}, "y": {"min": -0.05, "max": 0.5, "label": "density"},
                     "params": [{"name": "a", "min": -4, "max": 4, "step": 0.1, "value": -1, "label": "a"},
                                {"name": "b", "min": -4, "max": 4, "step": 0.1, "value": 1, "label": "b"}],
                     "functions": [{"expr": "exp(-x^2 / 2) / sqrt(2 * pi)", "label": "$\\varphi(x)$", "color": PURPLE}],
                     "points": [{"x": "a", "y": "exp(-a^2 / 2) / sqrt(2 * pi)", "label": "$a$", "color": ORANGE},
                                {"x": "b", "y": "exp(-b^2 / 2) / sqrt(2 * pi)", "label": "$b$", "color": ORANGE}],
                     "shadeBetween": {"f": 0, "from": "a", "to": "b"},
                     "instructions": "From $-1$ to $1$ the shaded area is about 68% of the total; stretch to $-2$ and $2$ for about 95%. The tails hold very little."}}},
                {"id": "u-counter", "type": "counterexample", "title": "An integral is not always 'the area'",
                 "content": "$\\int_{-1}^{1} x^3\\,dx = \\big[\\tfrac{x^4}{4}\\big]_{-1}^{1} = \\tfrac14 - \\tfrac14 = 0$, yet the graph clearly encloses some area with the axis.",
                 "meta": {"misconception": "An integral is always the (positive) area between the curve and the axis.",
                          "correction": "It is the *signed* area: parts below the axis subtract. For the total geometric area, integrate $|f|$ (here $\\tfrac12$)."}},
                {"id": "u-pitfall", "type": "pitfall",
                 "meta": {"misconception": "$\\int x^2\\,dx = 2x$: integrating is like differentiating.",
                          "correction": "It's the reverse. Ask: *which function has derivative $x^2$?* Answer $\\frac{x^3}{3}$. Always check by differentiating your answer."}},
                {"id": "u-ml", "type": "case-study", "title": "Where integrals show up in ML",
                 "content": "**Probabilities**: for a continuous variable, probabilities are areas under a density, and densities must integrate to 1 (A5). **Expected values**: the average of $g(X)$ is $\\int g(x)\\,p(x)\\,dx$, which is how expected loss, variance and the evidence in Bayesian models are defined; when these integrals are too hard, ML estimates them by averaging samples (Monte Carlo). **Evaluation**: the AUC of a classifier is literally the area under its ROC curve, computed from a table of points by the trapezoid rule (`sklearn.metrics.auc` does exactly this)."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "$\\int_a^b f(x)\\,dx$ is the signed area under $f$, the limit of Riemann sums $\\sum f(x_i)\\Delta x$, and the total accumulated from a rate.",
                     "Fundamental theorem: $\\int_a^b f = F(b) - F(a)$ for any antiderivative $F$ ($F' = f$).",
                     "Antiderivatives: $x^n \\to \\frac{x^{n+1}}{n+1}$, $\\frac1x \\to \\ln|x|$, $e^x \\to e^x$, $\\sin \\to -\\cos$.",
                     "Numerically: left/right sums (error $\\propto 1/n$), trapezoid and midpoint (error $\\propto 1/n^2$).",
                     "A density has total area 1; probability = area under it ($\\approx 68\\%$ within one $\\sigma$ for the normal).",
                     "ML uses integrals for probabilities, expected values and AUC."],
                     "formulas": ["\\int_a^b f(x)\\,dx = \\lim_{n \\to \\infty}\\sum_{i=1}^{n} f(x_i)\\,\\Delta x",
                                  "\\int_a^b f(x)\\,dx = F(b) - F(a), \\quad F' = f",
                                  "P(a \\leq X \\leq b) = \\int_a^b p(x)\\,dx"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Left, right and trapezoid by hand",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 4, "variable": "trap", "answer": "2.75"}]}},
                {"id": "r-code-rules", "type": "runnable-code", "title": "How fast do the rules converge?",
                 "data": {"code": CODE_RULES, "editable": True, "packages": [], "expectedOutput": OUT_RULES}},
                {"id": "r-code-bell", "type": "runnable-code", "title": "Areas under the bell curve",
                 "data": {"code": CODE_BELL, "editable": True, "packages": [], "expectedOutput": OUT_BELL}},
                {"id": "r-we-auc", "type": "worked-example", "title": "AUC of a classifier by the trapezoid rule",
                 "data": [
                     {"label": "ROC points", "content": "False-positive rates $0, 0.1, 0.3, 0.6, 1$ with true-positive rates $0, 0.5, 0.8, 0.95, 1$."},
                     {"label": "Trapezoids", "content": "$0.1 \\cdot \\frac{0 + 0.5}{2} + 0.2 \\cdot \\frac{0.5 + 0.8}{2} + 0.3 \\cdot \\frac{0.8 + 0.95}{2} + 0.4 \\cdot \\frac{0.95 + 1}{2}$."},
                     {"label": "Add", "content": "$0.025 + 0.13 + 0.2625 + 0.39 = 0.8075$."},
                     {"label": "Read it", "content": "AUC = 1 is a perfect ranking; 0.5 is guessing (the diagonal). 0.81 is decent."}],
                 "meta": {"insight": "The widths are uneven here, which the trapezoid rule handles naturally: each piece uses its own width."}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["Compute $\\int_0^3 x^2\\,dx$.",
                                    "An antiderivative of $x^2$ is $\\frac{x^3}{3}$.",
                                    "So the integral is $F(3) + F(0) = 9 + 0$.",
                                    "That equals $9$."],
                          "errorLine": 2,
                          "explanation": "The theorem subtracts: $F(3) - F(0)$. The answer 9 happens to survive only because $F(0) = 0$; with a lower limit of 1 the slip would give $9 + \\tfrac13$ instead of $9 - \\tfrac13$."}},
                {"id": "r-matching", "type": "matching", "title": "Match the function to an antiderivative",
                 "data": {"left": ["$x^3$", "$\\frac1x$", "$e^x$", "$\\sin x$", "$\\cos x$"],
                          "right": ["$\\frac{x^4}{4}$", "$\\ln|x|$", "$e^x$", "$-\\cos x$", "$\\sin x$"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Differentiate each right-hand side to check."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "$\\int_a^b f(x)\\,dx$ means…", "back": "The signed area under $f$ from $a$ to $b$; the total from a rate."},
                     {"front": "Fundamental theorem", "back": "$\\int_a^b f = F(b) - F(a)$ with $F' = f$."},
                     {"front": "Antiderivative of $x^n$", "back": "$\\frac{x^{n+1}}{n+1}$ (for $n \\neq -1$)."},
                     {"front": "Trapezoid error when $n$ doubles", "back": "Divided by about 4."},
                     {"front": "Total area under a density", "back": "1."},
                     {"front": "Normal: probability within $\\pm1\\sigma$", "back": "About 68%."},
                     {"front": "AUC of random guessing", "back": "0.5."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain how the water-tank story connects rates, areas and integrals, and how the fundamental theorem makes the calculation easy.",
                          "minChars": 80,
                          "modelAnswer": "The tap's flow rate changes, so we split the time into thin slices where the rate is almost constant and add rate × time for each: these are rectangles under the rate graph, so the total water is the area under it, the integral. The fundamental theorem says we don't need to add the slices: find a function whose derivative is the rate, 10t − t², and subtract its values at the ends, 50 − 25 = 25 litres.",
                          "rubric": ["Total = sum of rate × small time = area under the rate curve", "The integral is the limit of these sums", "FTC: antiderivative at the ends, F(b) − F(a)"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Compute $\\int_0^1 (3x^2 + 2x)\\,dx$.",
                 "solution": "Antiderivative $x^3 + x^2$, so $(1 + 1) - 0 = 2$."},
                {"id": "r-p2", "iconName": "calculator",
                 "instruction": "Use the trapezoid rule with 2 strips to estimate $\\int_0^2 x^2\\,dx$. Is it too big or too small, and why?",
                 "solution": "$\\Delta x = 1$: $1\\cdot(\\tfrac12\\cdot 0 + 1 + \\tfrac12\\cdot 4) = 3$, too big (exact $2.667$). The parabola curves upward, so straight chords between points lie above it."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "Heights of adults are roughly normal with mean 170 cm and standard deviation 10 cm. About what fraction are between 160 and 180 cm, and why?",
                 "solution": "About 68%: 160–180 is one standard deviation either side of the mean, which is the area of $\\varphi$ from $-1$ to $1$."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "What is $\\int_0^3 x^2\\,dx$?",
                     "answer": "9", "hint": "$\\frac{x^3}{3}$."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "What is $\\int_0^\\pi \\sin x\\,dx$?",
                     "answer": "2", "hint": "$-\\cos x$ from 0 to $\\pi$."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "What is $\\int_{-1}^{1} x^3\\,dx$?",
                     "answer": "0", "hint": "Signed area: the two halves cancel."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "What is $\\int_1^{e} \\frac{1}{x}\\,dx$?",
                     "answer": "1", "hint": "$\\ln e - \\ln 1$."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "The left Riemann sum of $x^2$ on $[0, 2]$ with 4 strips is?",
                     "answer": "1.75", "hint": "$0.5\\,(0 + 0.25 + 1 + 2.25)$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `trapezoid(f, a, b, n)`.",
                     "initialCode": "def trapezoid(f, a, b, n):\n    # TODO: w * (f(a)/2 + inner points + f(b)/2)\n    pass\n\nprint(trapezoid(lambda x: x ** 2, 0, 2, 4))",
                     "solution": "def trapezoid(f, a, b, n):\n    w = (b - a) / n\n    return w * (f(a) / 2 + sum(f(a + i * w) for i in range(1, n)) + f(b) / 2)\n\nprint(trapezoid(lambda x: x ** 2, 0, 2, 4))",
                     "expected": "2.75",
                     "tests": "import math\nassert trapezoid(lambda x: x ** 2, 0, 2, 4) == 2.75\nassert trapezoid(lambda x: x ** 2, 0, 2, 2) == 3\nassert abs(trapezoid(math.exp, 0, 1, 2000) - (math.e - 1)) < 1e-6\nassert abs(trapezoid(lambda x: 3.0, 1, 4, 5) - 9) < 1e-12",
                     "hints": ["`w = (b - a) / n`.", "Inner points are `a + i * w` for `i` in `range(1, n)`."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `auc(xs, ys)`: the area under a curve given as points (sorted `xs`), by trapezoids between neighbours.",
                     "initialCode": "def auc(xs, ys):\n    # TODO\n    pass\n\nprint(auc([0, 1], [0, 1]))",
                     "solution": "def auc(xs, ys):\n    return sum((xs[i + 1] - xs[i]) * (ys[i] + ys[i + 1]) / 2 for i in range(len(xs) - 1))\n\nprint(auc([0, 1], [0, 1]))",
                     "expected": "0.5",
                     "tests": "assert auc([0, 1], [0, 1]) == 0.5\nassert abs(auc([0, 0.1, 0.3, 0.6, 1], [0, 0.5, 0.8, 0.95, 1]) - 0.8075) < 1e-12\nassert auc([0, 0, 1], [0, 1, 1]) == 1, 'a perfect classifier'",
                     "hints": ["Each piece: width `xs[i+1] - xs[i]` times average height.", "Loop over `range(len(xs) - 1)`."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "The fundamental theorem of calculus says…",
                     "options": ["Every function has a formula for its integral", "Integration and differentiation undo each other: $\\int_a^b f = F(b) - F(a)$ when $F' = f$", "Integrals are always positive", "The integral equals the derivative"], "correctAnswer": 1,
                     "explanation": "That is the link that turns areas into subtractions."},
                    {"id": "pcon-2", "question": "Why must a probability density have total area 1?",
                     "options": ["Because its maximum height is 1", "Because the probability of the value landing *somewhere* is 1", "It's only a convention for the normal", "So it can be differentiated"], "correctAnswer": 1,
                     "explanation": "Areas are probabilities, and the whole line is certain."},
                    {"id": "pcon-3", "question": "Why use the trapezoid rule for AUC instead of the fundamental theorem?",
                     "options": ["The ROC curve is only known as a table of points, with no formula to find an antiderivative of", "The fundamental theorem is wrong for ROC curves", "Trapezoids are always exact", "AUC isn't an area"], "correctAnswer": 0,
                     "explanation": "Numerical integration works directly on data points."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? (Select all.)",
             "options": ["$\\int_a^b f(x)\\,dx$ can be negative", "$\\frac{x^3}{3}$ is an antiderivative of $x^2$", "Antiderivatives of the same function can differ by a constant", "The trapezoid error halves when $n$ doubles", "Integrals are linear"],
             "correctAnswer": [0, 1, 2, 4],
             "explanation": "The trapezoid error is divided by about 4 when $n$ doubles."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "What is $\\int_1^4 2x\\,dx$?",
             "correctAnswer": "15",
             "explanation": "$x^2$ from 1 to 4: $16 - 1$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "$\\int_{-1}^{1} x^3\\,dx$ equals the total area between the curve and the axis.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: it is 0 because the signed areas cancel; the geometric area is $\\tfrac12$."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "What is $\\int_0^2 3x^2\\,dx$?",
             "correctAnswer": "8",
             "explanation": "$x^3$ from 0 to 2."},
            {"id": "q5", "type": "mcq", "dimension": "Theory",
             "question": "For a standard normal value, roughly how likely is it to fall in $[-1, 1]$?",
             "options": ["50%", "68%", "95%", "99.7%"], "correctAnswer": 1,
             "explanation": "The area under $\\varphi$ from $-1$ to $1$ is about $0.6827$."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "Estimate $\\int_0^2 x^2\\,dx$ with the trapezoid rule and 4 strips.",
             "correctAnswer": "2.75",
             "explanation": "The average of the left (1.75) and right (3.75) sums."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This trapezoid rule gives $3.75$ instead of $2.75$ for $x^2$ on $[0, 2]$ with $n = 4$. What's wrong?",
             "code": "def trapezoid(f, a, b, n):\n    w = (b - a) / n\n    return w * (f(a) + sum(f(a + i * w) for i in range(1, n)) + f(b))",
             "options": ["The two end values must be halved: `f(a) / 2` and `f(b) / 2`", "`range(1, n)` should be `range(n)`", "`w` should be `(b - a) * n`", "Nothing; 3.75 is right"], "correctAnswer": 0,
             "explanation": "Each end point belongs to only one trapezoid, so it gets weight ½."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "Your classifier's ROC curve gives an AUC of 0.52 on test data. What does it mean?",
             "options": ["It ranks positives above negatives barely better than random guessing (0.5)", "It's 52% accurate", "It's an excellent model", "The integral was computed wrongly"], "correctAnswer": 0,
             "explanation": "AUC is the area under the ROC curve: 0.5 for the diagonal (random), 1 for perfect."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for computing $\\int_a^b f(x)\\,dx$ with the fundamental theorem.",
             "items": ["Subtract: $F(b) - F(a)$", "Find an antiderivative $F$ of $f$", "Check $F' = f$ by differentiating", "Evaluate $F$ at $b$ and at $a$"],
             "correctAnswer": [1, 2, 3, 0],
             "explanation": "Find, check, evaluate, subtract."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"Where do integrals appear in machine learning, and what do you do when you can't solve one?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Probabilities as areas under densities, and expected values $\\int g(x)p(x)dx$",
                               "Model evaluation, e.g. AUC as the area under the ROC curve",
                               "When no formula exists: numerical integration (trapezoid) in low dimensions, or Monte Carlo sampling averages"],
             "explanation": "Where they appear, and how to approximate them."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Integrals by computer.**\n\n1. `riemann(f, a, b, n, rule)` for left, right and midpoint sums; check that the closing tap delivers 25 litres.\n2. `trapezoid(f, a, b, n)`, and `error_ratio(f, a, b, exact, n)`: the error with $n$ strips divided by the error with $2n$. You should see about 4.\n3. Probability and evaluation: `normal_pdf(x, mu, sigma)`, `normal_prob(a, b, mu, sigma)` as an area (compare with `math.erf`), and `auc(xs, ys)` for a classifier's ROC curve.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Riemann sums", "description": "Left, right and midpoint rectangles.", "tests": M1_TESTS},
                {"id": "m2", "title": "Trapezoid rule", "description": "Straight-line pieces, and how fast the error falls.", "tests": M2_TESTS},
                {"id": "m3", "title": "Areas that matter", "description": "Normal probabilities and the AUC of a classifier.", "tests": M3_TESTS},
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
