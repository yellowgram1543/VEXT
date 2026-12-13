"""
Generates A4.2 "Chain Rule and Taylor Series" (MML 5.1-5.1.2, written in our own words).

Run from the repo root:
    python3 scripts/content/vector-calculus/a4_2_chain_rule_taylor.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "vector-calculus", "chapters", "02-chain-rule-and-taylor.json")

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


def close(a, b, tol=1e-7):
    return math.isclose(a, b, rel_tol=tol, abs_tol=tol)


def taylor_exp(x, n):
    return sum(x ** k / math.factorial(k) for k in range(n))


def taylor_sin(x, n):
    return sum((-1) ** k * x ** (2 * k + 1) / math.factorial(2 * k + 1) for k in range(n))


def terms_needed(approx, true, x, tol):
    n = 1
    while abs(approx(x, n) - true(x)) >= tol:
        n += 1
    return n


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
# chai in Fahrenheit: F = 1.8 C + 32, dC/dt at t = 10 is -7/e
assert round(1.8 * -7 * math.exp(-1), 2) == -4.64
assert close(central(lambda t: 1.8 * (25 + 70 * math.exp(-0.1 * t)) + 32, 10), 1.8 * -7 * math.exp(-1))
# gears: 3 x 2 = 6
# product rule: (x^2 e^x)' = (2x + x^2) e^x, 3e at 1
assert close(central(lambda x: x * x * math.exp(x), 1), 3 * math.e) and round(3 * math.e, 2) == 8.15
# quotient rule: (x / (1 + x^2))' = (1 - x^2) / (1 + x^2)^2
q = lambda x: x / (1 + x * x)  # noqa: E731
assert close(central(q, 0), 1) and close(central(q, 2), -0.12) and close(central(q, 1), 0)
# chain: (3x + 1)^5 -> 15 (3x + 1)^4 ; 15 at 0 ; (3x+1)^2 -> 6(3x+1) = 24 at 1
assert close(central(lambda x: (3 * x + 1) ** 5, 0), 15) and close(central(lambda x: (3 * x + 1) ** 2, 1), 24)
# e^{2x} -> 2 at 0 ; e^{-0.1 t} -> -0.1 at 0
assert close(central(lambda x: math.exp(2 * x), 0), 2)
# softplus, log sigmoid, gaussian bump
softplus = lambda x: math.log(1 + math.exp(x))  # noqa: E731
logsig = lambda x: math.log(sig(x))              # noqa: E731
bump = lambda x: math.exp(-x * x)                # noqa: E731
for x in (-3, -1, 0, 0.5, 2):
    assert close(central(softplus, x), sig(x)) and close(central(logsig, x), 1 - sig(x)) and close(central(bump, x), -2 * x * math.exp(-x * x))
assert round(1 - sig(2), 4) == 0.1192 and round(-2 / math.e, 4) == -0.7358 and sig(0) == 0.5
# sqrt(x)' = 1 / (2 sqrt x) ; at 4: 0.25 ; linear approx sqrt(4.1) ~ 2.025, true 2.02485
assert close(central(math.sqrt, 4), 0.25) and round(math.sqrt(4.1), 4) == 2.0248
# sin(x^2)' = 2x cos(x^2) ; at 0 -> 0
# Taylor
assert taylor_exp(1, 2) == 2 and taylor_exp(1, 3) == 2.5 and round(taylor_exp(1, 4), 4) == 2.6667 and round(taylor_exp(1, 6), 4) == 2.7167
assert round(taylor_sin(0.5, 2), 6) == 0.479167 and round(math.sin(0.5), 6) == 0.479426
assert terms_needed(taylor_exp, math.exp, 1, 1e-6) == 10 and terms_needed(taylor_sin, math.sin, 1, 1e-6) == 5
N_EXP3 = terms_needed(taylor_exp, math.exp, 3, 1e-6)
N_SIN3 = terms_needed(taylor_sin, math.sin, 3, 1e-6)
assert N_EXP3 > 10 and N_SIN3 == 8
# second-order Taylor of cos at 0: 1 - x^2/2 ; cos(0.2) ~ 0.98, true 0.980067
assert round(1 - 0.2 ** 2 / 2, 4) == 0.98 and round(math.cos(0.2), 4) == 0.9801
# quick check: derivative of (2x + 1)^3 at x = 0 is 6
assert close(central(lambda x: (2 * x + 1) ** 3, 0), 6)
# practice numbers
assert close(central(lambda x: math.exp(x * x), 1), 2 * math.e)
assert close(central(lambda x: x * math.log(x), 1), 1)
assert close(central(lambda x: (x * x + 1) ** 3, 1), 24)
assert close(central(lambda x: math.log(1 + x * x), 1), 1)
# quiz
assert close(central(lambda x: math.sin(3 * x), 0), 3)
assert close(central(lambda x: (x ** 2 + 3) ** 2, 1), 16)
assert 1 + 0.1 + 0.1 ** 2 / 2 == 1.105

# Code trace: chain rule, forward, on f(x) = (3x + 1)^2 at x = 1
TRACE_CODE = """x = 1
u = 3 * x + 1
f = u ** 2
du_dx = 3
df_du = 2 * u
df_dx = df_du * du_dx"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": dict(ns)})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[5]["vars"]["df_dx"] == 24 and TRACE[4]["vars"]["df_du"] == 8
TRACE[1]["note"] = "The inner function: u = 3x + 1 = 4."
TRACE[2]["note"] = "The outer function: f = u² = 16."
TRACE[4]["note"] = "Outer slope, evaluated at the inner value: 2u = 8."
TRACE[5]["note"] = "Chain rule: multiply the slopes, 8 × 3 = 24. Expanding (3x + 1)² = 9x² + 6x + 1 gives 18x + 6 = 24 at x = 1 ✓"

CODE_CHAIN = """import math

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def num(f, x, h=1e-5):                      # central difference from A4.1
    return (f(x + h) - f(x - h)) / (2 * h)

pairs = {
    'softplus  ln(1 + e^x)': (lambda x: math.log(1 + math.exp(x)), lambda x: sigmoid(x)),
    'log σ(x)':              (lambda x: math.log(sigmoid(x)),      lambda x: 1 - sigmoid(x)),
    'bump  e^(-x²)':         (lambda x: math.exp(-x * x),          lambda x: -2 * x * math.exp(-x * x)),
}
for name, (f, df) in pairs.items():
    worst = max(abs(df(x) - num(f, x)) for x in [-3, -1, 0, 0.5, 2])
    print(f'{name:<22} chain rule matches numbers: {worst < 1e-8}')"""

CODE_TAYLOR = """import math

def taylor_exp(x, n):                       # first n terms: 1 + x + x²/2! + ...
    return sum(x ** k / math.factorial(k) for k in range(n))

for n in [1, 2, 3, 4, 6, 10]:
    approx = taylor_exp(1.0, n)
    print(f'{n:>2} terms: {approx:.6f}   error {abs(approx - math.e):.1e}')"""

OUT_CHAIN, OUT_TAYLOR = run(CODE_CHAIN), run(CODE_TAYLOR)
assert OUT_CHAIN.count("True") == 3
assert " 3 terms: 2.500000" in OUT_TAYLOR and "10 terms: 2.718282   error 3.0e-07" in OUT_TAYLOR

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import math

def central_diff(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def compose_grad(df, g, dg):
    # TODO: return a function of x giving the derivative of f(g(x)) by the chain rule
    pass

def softplus_grad(x):
    # TODO: derivative of ln(1 + e^x)
    pass

def log_sigmoid_grad(x):
    # TODO: derivative of ln(sigmoid(x))
    pass

def bump_grad(x):
    # TODO: derivative of e^(-x^2)
    pass

def taylor_exp(x, n):
    # TODO: sum of the first n terms x^k / k!  (k = 0 .. n-1)
    pass

def taylor_sin(x, n):
    # TODO: sum of the first n NON-ZERO terms: x - x^3/3! + x^5/5! - ...
    pass

def terms_needed(approx, true, x, tol):
    # TODO: smallest n >= 1 with |approx(x, n) - true(x)| < tol
    pass

def error_table(approx, true, x, max_n):
    # TODO: list of the errors |approx(x, n) - true(x)| for n = 1 .. max_n
    pass

print(taylor_exp(1.0, 10), math.e)
'''

M1_TESTS = """import math
d = compose_grad(lambda u: 2 * u, lambda x: 3 * x + 1, lambda x: 3)
assert abs(d(1) - 24) < 1e-12, 'd/dx (3x + 1)^2 at 1 is 24'
d2 = compose_grad(math.cos, lambda x: x * x, lambda x: 2 * x)
assert abs(d2(1.3) - central_diff(lambda x: math.sin(x * x), 1.3)) < 1e-7, 'd/dx sin(x^2)'
for x in (-3.0, -1.0, 0.0, 0.5, 2.0):
    assert abs(softplus_grad(x) - central_diff(lambda t: math.log(1 + math.exp(t)), x)) < 1e-8
    assert abs(log_sigmoid_grad(x) - central_diff(lambda t: math.log(sigmoid(t)), x)) < 1e-8
    assert abs(bump_grad(x) - central_diff(lambda t: math.exp(-t * t), x)) < 1e-8
assert softplus_grad(0) == 0.5"""

M2_TESTS = """import math
assert taylor_exp(1.0, 1) == 1 and taylor_exp(1.0, 3) == 2.5
assert abs(taylor_exp(1.0, 15) - math.e) < 1e-12
assert abs(taylor_exp(-2.0, 25) - math.exp(-2.0)) < 1e-12
assert taylor_sin(0.5, 1) == 0.5 and abs(taylor_sin(0.5, 2) - (0.5 - 0.5 ** 3 / 6)) < 1e-15
assert abs(taylor_sin(2.0, 12) - math.sin(2.0)) < 1e-12"""

M3_TESTS = f"""import math
assert terms_needed(taylor_exp, math.exp, 1.0, 1e-6) == 10
assert terms_needed(taylor_sin, math.sin, 1.0, 1e-6) == 5
assert terms_needed(taylor_exp, math.exp, 3.0, 1e-6) == {N_EXP3}, 'further from the centre needs more terms'
assert terms_needed(taylor_sin, math.sin, 3.0, 1e-6) == {N_SIN3}
errs = error_table(taylor_exp, math.exp, 1.0, 8)
assert len(errs) == 8 and abs(errs[0] - (math.e - 1)) < 1e-12
assert all(errs[i + 1] < errs[i] for i in range(7)), 'more terms, smaller error'"""

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "vc-chain-taylor",
    "slug": "02-chain-rule-and-taylor",
    "title": "Chain Rule and Taylor Series",
    "glossary": [
        {"term": "product rule", "definition": "$(fg)' = f'g + fg'$: the derivative of a product of two functions.", "latex": "(fg)' = f'g + fg'"},
        {"term": "quotient rule", "definition": "$\\left(\\frac{f}{g}\\right)' = \\frac{f'g - fg'}{g^2}$ wherever $g \\neq 0$.", "latex": "\\left(\\frac{f}{g}\\right)'"},
        {"term": "composition", "definition": "Feeding one function into another: $(f \\circ g)(x) = f(g(x))$. $g$ is the inner function, $f$ the outer one."},
        {"term": "chain rule", "definition": "The derivative of a composition is the product of the slopes: $\\frac{d}{dx}f(g(x)) = f'(g(x))\\,g'(x)$. With $u = g(x)$: $\\frac{df}{dx} = \\frac{df}{du}\\frac{du}{dx}$.", "latex": "\\frac{df}{dx} = \\frac{df}{du}\\frac{du}{dx}"},
        {"term": "softplus", "definition": "$\\ln(1 + e^x)$, a smooth version of ReLU. Its derivative is the sigmoid $\\sigma(x)$."},
        {"term": "taylor polynomial", "definition": "The degree-$n$ polynomial that matches $f$ and its first $n$ derivatives at a point $a$: $T_n(x) = \\sum_{k=0}^{n}\\frac{f^{(k)}(a)}{k!}(x - a)^k$.", "latex": "T_n(x)"},
        {"term": "taylor series", "definition": "The Taylor polynomial with infinitely many terms. For $e^x$, $\\sin x$ and $\\cos x$ it equals the function everywhere."},
        {"term": "linear approximation", "definition": "The degree-1 Taylor polynomial $f(a) + f'(a)(x - a)$: the tangent line used as a stand-in for $f$ near $a$."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Gears, and Chai in Fahrenheit",
                 "content": "Three gears in a row: every turn of gear A turns gear B 3 times, and every turn of B turns gear C 2 times. How many times does C turn per turn of A? Obviously $3 \\times 2 = 6$: **rates of change along a chain multiply.**\n\nBack at Meena's stall, a tourist wants the chai's cooling rate in °F. In A4.1 we found that at $t = 10$ minutes the chai cools at $-2.58$ °C per minute. Fahrenheit is $F = 1.8\\,C + 32$, so every °C is 1.8 °F, and the chai is cooling at $1.8 \\times (-2.58) \\approx -4.64$ °F per minute.\n\nThat multiplication is the **chain rule**, and it is the whole engine behind training neural networks: a network is a long chain of functions, and backpropagation (A4.7) is just this rule applied again and again."},
                {"id": "u-rules", "type": "comparison",
                 "data": {"headers": ["Rule", "Formula", "Example"],
                          "items": [
                              ["Sum", "$(f + g)' = f' + g'$", "$(x^3 + e^x)' = 3x^2 + e^x$"],
                              ["[[product rule]]", "$(fg)' = f'g + fg'$", "$(x^2e^x)' = 2xe^x + x^2e^x$"],
                              ["[[quotient rule]]", "$\\left(\\frac{f}{g}\\right)' = \\frac{f'g - fg'}{g^2}$", "$\\left(\\frac{x}{1 + x^2}\\right)' = \\frac{1 - x^2}{(1 + x^2)^2}$"],
                              ["[[chain rule]]", "$\\big(f(g(x))\\big)' = f'(g(x))\\,g'(x)$", "$\\big((3x + 1)^5\\big)' = 5(3x + 1)^4 \\cdot 3$"]]}},
                {"id": "u-product-why", "type": "callout",
                 "data": {"variant": "note", "label": "Why the product rule has two terms",
                          "body": "Think of a rectangle with sides $f$ and $g$. Nudge $x$ a little: one side grows by about $f'\\,h$, the other by $g'\\,h$. The area grows by the two thin strips, $f'h \\cdot g + f \\cdot g'h$, plus a tiny corner $f'g'h^2$ that vanishes after dividing by $h$ and letting $h \\to 0$. So $(fg)' = f'g + fg'$, **not** $f'g'$."}},
                {"id": "u-def", "type": "callout",
                 "data": {"variant": "theorem", "label": "The chain rule",
                          "body": "If $u = g(x)$ and $y = f(u)$, then\n\n$$\\frac{dy}{dx} = \\frac{dy}{du}\\cdot\\frac{du}{dx} = f'(g(x))\\,g'(x).$$\n\nIn words: **slope of the outer function, evaluated at the inner value, times the slope of the inner function.** The [[composition]] can be as long as you like: for $f(g(h(x)))$ you multiply three slopes.",
                          "proof": "Near $x$, the inner function behaves like its tangent: $g(x + h) \\approx g(x) + g'(x)\\,h$. So the input to $f$ moves by about $\\Delta u = g'(x)\\,h$, and $f$ responds with about $f'(u)\\,\\Delta u = f'(g(x))\\,g'(x)\\,h$. Divide by $h$ and let $h \\to 0$. (A careful proof handles the case $g'(x) = 0$ separately, but the idea is exactly this.)"}},
                {"id": "u-we", "type": "worked-example", "title": "Chain rule step by step: (3x + 1)⁵",
                 "data": [
                     {"label": "Name the pieces", "content": "Inner $u = 3x + 1$, outer $f(u) = u^5$."},
                     {"label": "Slopes", "content": "$\\frac{du}{dx} = 3$ and $\\frac{df}{du} = 5u^4$."},
                     {"label": "Multiply", "content": "$\\frac{df}{dx} = 5u^4 \\cdot 3 = 15(3x + 1)^4$."},
                     {"label": "At x = 0", "content": "$15 \\cdot 1^4 = 15$."}],
                 "meta": {"insight": "Never expand $(3x + 1)^5$ to differentiate it: the chain rule is faster and less error-prone."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "What is the derivative of $(2x + 1)^3$ at $x = 0$?",
                          "format": "numeric", "answer": "6",
                          "explanation": "$3(2x + 1)^2 \\cdot 2$, which is $3 \\cdot 1 \\cdot 2 = 6$ at $x = 0$."}},
                {"id": "u-ml-derivs", "type": "worked-example", "title": "Three compositions you'll meet in ML",
                 "data": [
                     {"label": "Softplus", "content": "$\\ln(1 + e^x)$: outer $\\ln u$ (slope $\\frac1u$), inner $1 + e^x$ (slope $e^x$). So the derivative is $\\frac{e^x}{1 + e^x} = \\sigma(x)$. The smooth ReLU's slope is the sigmoid!"},
                     {"label": "Log-sigmoid", "content": "$\\ln\\sigma(x)$ appears in the logistic-regression loss. Outer $\\ln$, inner $\\sigma$: $\\frac{1}{\\sigma}\\cdot\\sigma(1 - \\sigma) = 1 - \\sigma(x)$. At $x = 2$ that's about $0.1192$."},
                     {"label": "Gaussian bump", "content": "$e^{-x^2}$ (the shape of the normal distribution, A5): outer $e^u$, inner $-x^2$: $e^{-x^2}\\cdot(-2x) = -2xe^{-x^2}$. At $x = 1$: $-2/e \\approx -0.7358$."},
                     {"label": "Chai, finished", "content": "A4.1 promised this one: $\\frac{d}{dt}e^{-0.1t} = e^{-0.1t}\\cdot(-0.1)$. The $-0.1$ is the inner slope."}],
                 "meta": {"insight": "Messy-looking ML derivatives often collapse to something simple, like softplus' → σ and (log σ)' → 1 − σ."}},
                {"id": "u-viz-softplus", "type": "visualizer", "title": "Softplus (purple) is a smooth ReLU (dashed); its slope (orange) is exactly the sigmoid",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -5, "max": 5, "label": "x"}, "y": {"min": -0.5, "max": 5, "label": "y"},
                     "params": [{"name": "a", "min": -4, "max": 4, "step": 0.1, "value": 1, "label": "point a"}],
                     "functions": [{"expr": "log(1 + exp(x))", "label": "softplus $\\ln(1 + e^x)$", "color": PURPLE},
                                   {"expr": "max(0, x)", "label": "ReLU", "color": DARK, "dashed": True},
                                   {"expr": "1 / (1 + exp(-x))", "label": "slope $= \\sigma(x)$", "color": ORANGE},
                                   {"expr": "log(1 + exp(a)) + (x - a) / (1 + exp(-a))", "label": "tangent at $a$", "color": BLUE, "dashed": True}],
                     "points": [{"x": "a", "y": "log(1 + exp(a))", "label": "$a$", "color": PURPLE},
                                {"x": "a", "y": "1 / (1 + exp(-a))", "label": "slope at $a$", "color": ORANGE}],
                     "shadeBetween": None,
                     "instructions": "Move **a**: the blue tangent's slope always equals the height of the orange curve at $a$."}}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: chain rule with a code-trace feel",
                 "data": {"steps": [
                     {"content": "$f(x) = (3x + 1)^2$ at $x = 1$. Inner: $u = 3x + 1 = 4$, $\\frac{du}{dx} = 3$."},
                     {"content": "Outer: $f = u^2$, so $\\frac{df}{du} = 2u = 8$."},
                     {"blank": True, "prompt": "$\\frac{df}{dx} = \\frac{df}{du}\\cdot\\frac{du}{dx} = \\;?$", "format": "numeric", "answer": "24"},
                     {"content": "Check by expanding: $9x^2 + 6x + 1$ has derivative $18x + 6 = 24$ at $x = 1$ ✓"}],
                     "explanation": "Outer slope at the inner value, times inner slope."}},
                {"id": "u-taylor-idea", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Taylor: replace a function by a polynomial",
                          "body": "In A4.1 the tangent line $f(a) + f'(a)(x - a)$ was the best straight-line stand-in for $f$ near $a$: the **[[linear approximation]]**. Why stop at a line? Add a parabola term that also matches the curvature ($f''$), then a cubic term matching $f'''$, and so on. The result is the **[[taylor polynomial]]** of degree $n$ around $a$:\n\n$$T_n(x) = f(a) + f'(a)(x - a) + \\frac{f''(a)}{2!}(x - a)^2 + \\dots + \\frac{f^{(n)}(a)}{n!}(x - a)^n.$$\n\nThe $k!$ makes the $k$-th derivative of $T_n$ at $a$ equal to $f^{(k)}(a)$ exactly."}},
                {"id": "u-we-taylor", "type": "worked-example", "title": "Taylor polynomials of eˣ around 0",
                 "data": [
                     {"label": "Derivatives", "content": "Every derivative of $e^x$ is $e^x$, and $e^0 = 1$. So every coefficient is $\\frac{1}{k!}$."},
                     {"label": "Polynomial", "content": "$e^x \\approx 1 + x + \\frac{x^2}{2} + \\frac{x^3}{6} + \\dots + \\frac{x^n}{n!}$."},
                     {"label": "Estimate e", "content": "At $x = 1$: 2 terms give $2$, 3 terms $2.5$, 4 terms $2.6667$, 6 terms $2.7167$. The true value is $e = 2.71828\\ldots$"},
                     {"label": "sin and cos", "content": "Same idea: $\\sin x \\approx x - \\frac{x^3}{3!} + \\frac{x^5}{5!} - \\dots$ and $\\cos x \\approx 1 - \\frac{x^2}{2!} + \\frac{x^4}{4!} - \\dots$ For small $x$, $\\sin 0.5 \\approx 0.5 - 0.0208 = 0.479167$ vs the true $0.479426$."}],
                 "meta": {"insight": "With infinitely many terms (the [[taylor series]]) these are exact for every $x$; in practice a few terms are enough near the centre."}},
                {"id": "u-viz-taylor", "type": "visualizer", "title": "Taylor polynomials of eˣ: raise the order, move the centre a",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -4, "max": 4, "label": "x"}, "y": {"min": -2, "max": 12, "label": "y"},
                     "params": [{"name": "a", "min": -2, "max": 2, "step": 0.1, "value": 0, "label": "centre a"}],
                     "functions": [{"expr": "exp(x)", "label": "$e^x$", "color": DARK}],
                     "points": [{"x": "a", "y": "exp(a)", "label": "centre", "color": PURPLE}],
                     "taylor": {"expr": "exp(x)", "at": "a", "maxOrder": 8},
                     "shadeBetween": None,
                     "instructions": "Each extra order hugs the curve over a wider range. Far from the centre, every finite polynomial eventually drifts away."}}},
                {"id": "u-viz-sin", "type": "visualizer", "title": "Taylor polynomials of sin x around 0: the wiggles are added one term at a time",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": -7, "max": 7, "label": "x"}, "y": {"min": -2.5, "max": 2.5, "label": "y"},
                     "functions": [{"expr": "sin(x)", "label": "$\\sin x$", "color": DARK}],
                     "taylor": {"expr": "sin(x)", "at": 0, "maxOrder": 10},
                     "shadeBetween": None,
                     "instructions": "Orders 1 and 2 give the same line $y = x$ (the $x^2$ coefficient is 0). Watch how far each new order stays accurate."}}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "You approximate $e^x$ with Taylor polynomials around 0, keeping the error below $10^{-6}$. At $x = 1$ you need 10 terms. What about at $x = 3$?",
                 "data": {"options": ["Fewer than 10", "Exactly 10", "More than 10", "No number of terms works"],
                          "answer": f"More: {N_EXP3} terms.",
                          "explanation": f"The terms $\\frac{{x^k}}{{k!}}$ shrink much more slowly when $x$ is larger, so it takes {N_EXP3} terms to get the error below $10^{{-6}}$ at $x = 3$. Taylor polynomials are best near their centre."}},
                {"id": "u-ml-why", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Why ML cares about Taylor",
                          "body": "Gradient descent trusts the **linear** approximation $L(w + \\Delta) \\approx L(w) + L'(w)\\,\\Delta$: it only looks at the slope, so its step must stay small enough for that line to be accurate (the learning rate, A6). Newton's method uses the **quadratic** approximation, adding curvature (the Hessian, A4.8). And libraries compute things like $\\ln(1 + x)$ for tiny $x$ with Taylor-based formulas (`np.log1p`) for accuracy."}},
                {"id": "u-counter", "type": "counterexample", "title": "The product rule is not 'multiply the derivatives'",
                 "content": "Take $f(x) = x$ and $g(x) = x$. Then $fg = x^2$ with derivative $2x$. But $f'g' = 1 \\cdot 1 = 1$. Wrong. The product rule gives $f'g + fg' = x + x = 2x$ ✓",
                 "meta": {"misconception": "$(fg)' = f'\\,g'$.",
                          "correction": "Each factor changes while the other one stays: $(fg)' = f'g + fg'$. Only the chain rule (for compositions, not products) multiplies slopes."}},
                {"id": "u-pitfall", "type": "pitfall",
                 "meta": {"misconception": "$\\frac{d}{dx}\\sin(x^2) = \\cos(x^2)$, or $= \\cos(2x)$.",
                          "correction": "Outer slope **at the inner value**, times the inner slope: $\\cos(x^2)\\cdot 2x$. Forgetting the inner factor (or evaluating the outer derivative at $x$ instead of at $x^2$) are the two classic chain-rule slips."}},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "Product rule $(fg)' = f'g + fg'$; quotient rule $(f/g)' = (f'g - fg')/g^2$.",
                     "Chain rule: $\\frac{df}{dx} = \\frac{df}{du}\\frac{du}{dx}$, slopes along a chain multiply (gears, °C → °F, layers of a network).",
                     "ML derivatives: softplus$' = \\sigma$, $(\\ln\\sigma)' = 1 - \\sigma$, $(e^{-x^2})' = -2xe^{-x^2}$.",
                     "The Taylor polynomial $\\sum_k \\frac{f^{(k)}(a)}{k!}(x - a)^k$ matches $f$'s derivatives at $a$; more terms, wider accuracy.",
                     "Degree 1 is the tangent line (what gradient descent trusts); degree 2 adds curvature (what Newton's method uses)."],
                     "formulas": ["\\frac{d}{dx}f(g(x)) = f'(g(x))\\,g'(x)",
                                  "(fg)' = f'g + fg'",
                                  "f(x) \\approx \\sum_{k=0}^{n}\\frac{f^{(k)}(a)}{k!}(x - a)^k"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-we-quotient", "type": "worked-example", "title": "Quotient rule: x / (1 + x²)",
                 "data": [
                     {"label": "Pieces", "content": "$f = x$, $f' = 1$; $g = 1 + x^2$, $g' = 2x$."},
                     {"label": "Rule", "content": "$\\frac{1\\cdot(1 + x^2) - x\\cdot 2x}{(1 + x^2)^2} = \\frac{1 - x^2}{(1 + x^2)^2}$."},
                     {"label": "Values", "content": "At $x = 0$: $1$. At $x = 1$: $0$ (the peak of the curve). At $x = 2$: $\\frac{-3}{25} = -0.12$."}],
                 "meta": {"insight": "Where the derivative is 0 the curve is flat: here $x = 1$ is the highest point."}},
                {"id": "r-trace", "type": "code-trace", "title": "The chain rule, one value at a time",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 5, "variable": "df_dx", "answer": "24"}]}},
                {"id": "r-code-chain", "type": "runnable-code", "title": "Checking chain-rule derivatives with numbers",
                 "data": {"code": CODE_CHAIN, "editable": True, "packages": [], "expectedOutput": OUT_CHAIN}},
                {"id": "r-code-taylor", "type": "runnable-code", "title": "Estimating e with more and more Taylor terms",
                 "data": {"code": CODE_TAYLOR, "editable": True, "packages": [], "expectedOutput": OUT_TAYLOR}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["Differentiate $h(x) = e^{x^2}$.",
                                    "Inner $u = x^2$ with $\\frac{du}{dx} = 2x$; outer $e^u$.",
                                    "The outer slope is $e^u$, so $h'(x) = e^{x^2}$.",
                                    "At $x = 1$, $h'(1) = e$."],
                          "errorLine": 2,
                          "explanation": "The inner slope was forgotten: $h'(x) = e^{x^2}\\cdot 2x$, so $h'(1) = 2e \\approx 5.44$."}},
                {"id": "r-matching", "type": "matching", "title": "Match the function to its derivative",
                 "data": {"left": ["$\\ln(1 + e^x)$", "$\\ln\\sigma(x)$", "$e^{-x^2}$", "$\\sin(3x)$", "$x\\,e^x$"],
                          "right": ["$\\sigma(x)$", "$1 - \\sigma(x)$", "$-2x\\,e^{-x^2}$", "$3\\cos(3x)$", "$(1 + x)\\,e^x$"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Four chain-rule derivatives and one product rule."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Chain rule", "back": "$\\frac{d}{dx}f(g(x)) = f'(g(x))\\,g'(x)$."},
                     {"front": "Product rule", "back": "$(fg)' = f'g + fg'$."},
                     {"front": "Derivative of softplus", "back": "The sigmoid $\\sigma(x)$."},
                     {"front": "Taylor polynomial around $a$", "back": "$\\sum_{k=0}^{n}\\frac{f^{(k)}(a)}{k!}(x - a)^k$."},
                     {"front": "Taylor series of $e^x$ at 0", "back": "$1 + x + \\frac{x^2}{2!} + \\frac{x^3}{3!} + \\dots$"},
                     {"front": "Degree-1 Taylor polynomial", "back": "The tangent line, the linear approximation."},
                     {"front": "Where is a Taylor polynomial most accurate?", "back": "Near its centre $a$."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain the chain rule to a friend, using the gears or the °C → °F example, and say why neural networks need it.",
                          "minChars": 80,
                          "modelAnswer": "When one quantity drives a second, which drives a third, the rates multiply: if B turns 3 times per turn of A and C turns 2 times per turn of B, C turns 6 times per turn of A. In symbols, df/dx = df/du · du/dx. A neural network is a chain of layers, so the effect of a weight on the loss is the product of the slopes along the chain, which is what backpropagation computes.",
                          "rubric": ["Rates along a chain multiply", "States the rule (outer slope at the inner value times inner slope)", "Connects to networks as chains of functions / backpropagation"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Differentiate $e^{x^2}$ and evaluate it at $x = 1$.",
                 "solution": "$e^{x^2}\\cdot 2x$, so $2e \\approx 5.44$ at $x = 1$."},
                {"id": "r-p2", "iconName": "calculator",
                 "instruction": "Use the linear approximation of $\\sqrt{x}$ around $a = 4$ to estimate $\\sqrt{4.1}$.",
                 "solution": "$(\\sqrt x)' = \\frac{1}{2\\sqrt x} = \\frac14$ at 4, so $\\sqrt{4.1} \\approx 2 + 0.25 \\cdot 0.1 = 2.025$. The true value is $2.02485$: very close, because 4.1 is near the centre."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "Write the degree-2 Taylor polynomial of $\\cos x$ around 0 and use it for $\\cos(0.2)$.",
                 "solution": "$\\cos 0 = 1$, $\\cos'(0) = -\\sin 0 = 0$, $\\cos''(0) = -\\cos 0 = -1$, so $T_2(x) = 1 - \\frac{x^2}{2}$ and $\\cos(0.2) \\approx 1 - 0.02 = 0.98$ (true: $0.98007$)."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "What is the derivative of $(x^2 + 1)^3$ at $x = 1$?",
                     "answer": "24", "hint": "$3(x^2 + 1)^2 \\cdot 2x$."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "What is the derivative of $x\\ln x$ at $x = 1$?",
                     "answer": "1", "hint": "Product rule: $\\ln x + x\\cdot\\frac1x$."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "What is the derivative of $\\ln(1 + x^2)$ at $x = 1$?",
                     "answer": "1", "hint": "$\\frac{2x}{1 + x^2}$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "What is the slope of softplus $\\ln(1 + e^x)$ at $x = 0$?",
                     "answer": "0.5", "hint": "It equals $\\sigma(0)$."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "The degree-2 Taylor polynomial of $e^x$ around 0 is $1 + x + \\frac{x^2}{2}$. What does it give at $x = 0.1$?",
                     "answer": "1.105", "hint": "$1 + 0.1 + 0.005$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `compose_grad(df, g, dg)` that returns a function computing the derivative of $f(g(x))$ by the chain rule.",
                     "initialCode": "import math\n\ndef compose_grad(df, g, dg):\n    # TODO: return a function of x\n    pass\n\nd = compose_grad(lambda u: 2 * u, lambda x: 3 * x + 1, lambda x: 3)\nprint(d(1))",
                     "solution": "import math\n\ndef compose_grad(df, g, dg):\n    return lambda x: df(g(x)) * dg(x)\n\nd = compose_grad(lambda u: 2 * u, lambda x: 3 * x + 1, lambda x: 3)\nprint(d(1))",
                     "expected": "24",
                     "tests": "import math\nd = compose_grad(lambda u: 2 * u, lambda x: 3 * x + 1, lambda x: 3)\nassert d(1) == 24 and d(0) == 6\nd2 = compose_grad(math.exp, lambda x: -x * x, lambda x: -2 * x)\nassert abs(d2(1) - (-2 / math.e)) < 1e-12\nd3 = compose_grad(math.cos, lambda x: x * x, lambda x: 2 * x)\nassert abs(d3(2) - 4 * math.cos(4)) < 1e-12, 'evaluate the outer slope at g(x), not at x'",
                     "hints": ["`return lambda x: ...`", "Outer slope at the inner value: `df(g(x))`, times `dg(x)`."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `taylor_exp(x, n)`, the sum of the first $n$ terms $\\frac{x^k}{k!}$ ($k = 0, \\dots, n-1$).",
                     "initialCode": "import math\n\ndef taylor_exp(x, n):\n    # TODO\n    pass\n\nprint(taylor_exp(1.0, 3))",
                     "solution": "import math\n\ndef taylor_exp(x, n):\n    return sum(x ** k / math.factorial(k) for k in range(n))\n\nprint(taylor_exp(1.0, 3))",
                     "expected": "2.5",
                     "tests": "import math\nassert taylor_exp(1.0, 1) == 1 and taylor_exp(1.0, 3) == 2.5\nassert abs(taylor_exp(1.0, 15) - math.e) < 1e-12\nassert abs(taylor_exp(-1.0, 20) - math.exp(-1)) < 1e-12",
                     "hints": ["`math.factorial(k)`.", "`range(n)` gives $k = 0, \\dots, n-1$."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "In the chain rule $f'(g(x))\\,g'(x)$, where is $f'$ evaluated?",
                     "options": ["At $x$", "At $g(x)$, the inner value", "At $g'(x)$", "At 0"], "correctAnswer": 1,
                     "explanation": "The outer function sees $g(x)$ as its input, so its slope is taken there."},
                    {"id": "pcon-2", "question": "Why does gradient descent need a small step size, from the Taylor point of view?",
                     "options": ["The derivative is only defined for small numbers", "It trusts the linear (degree-1) approximation, which is only accurate near the current point", "Large steps are slower to compute", "Taylor series diverge for large steps"], "correctAnswer": 1,
                     "explanation": "The tangent line describes the loss well only close to where it was taken."},
                    {"id": "pcon-3", "question": "Why does the $k$-th Taylor term divide by $k!$?",
                     "options": ["To keep the numbers small", "So that the polynomial's $k$-th derivative at $a$ equals $f^{(k)}(a)$", "It's a convention with no reason", "To make the series converge for every function"], "correctAnswer": 1,
                     "explanation": "Differentiating $(x - a)^k$ $k$ times gives $k!$, which the division cancels."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? (Select all.)",
             "options": ["$(fg)' = f'g'$", "$\\frac{d}{dx}f(g(x)) = f'(g(x))\\,g'(x)$", "The derivative of softplus is the sigmoid", "A Taylor polynomial is most accurate near its centre", "The degree-1 Taylor polynomial is the tangent line"],
             "correctAnswer": [1, 2, 3, 4],
             "explanation": "The product rule is $f'g + fg'$."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "What is the derivative of $\\sin(3x)$ at $x = 0$?",
             "correctAnswer": "3",
             "explanation": "$3\\cos(3x)$, and $\\cos 0 = 1$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "$\\frac{d}{dx}e^{x^2} = e^{x^2}$.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: the chain rule adds the inner slope, $2xe^{x^2}$."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "What is the derivative of $(x^2 + 3)^2$ at $x = 1$?",
             "correctAnswer": "16",
             "explanation": "$2(x^2 + 3)\\cdot 2x = 2 \\cdot 4 \\cdot 2 = 16$."},
            {"id": "q5", "type": "mcq", "dimension": "Theory",
             "question": "What is the derivative of $\\ln\\sigma(x)$?",
             "options": ["$\\sigma(x)$", "$1 - \\sigma(x)$", "$\\frac{1}{\\sigma(x)}$", "$\\sigma(x)(1 - \\sigma(x))$"], "correctAnswer": 1,
             "explanation": "$\\frac{1}{\\sigma}\\cdot\\sigma(1 - \\sigma) = 1 - \\sigma$."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "The chai cools at $-2.58$ °C per minute. With $F = 1.8\\,C + 32$, how many °F per minute is that? (two decimals)",
             "correctAnswer": "-4.64",
             "explanation": "Chain rule: $\\frac{dF}{dt} = 1.8 \\cdot \\frac{dC}{dt} \\approx -4.64$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This should be the derivative of $\\sin(x^2)$, but it disagrees with a numerical check. What's wrong?",
             "code": "import math\ndef d_sin_sq(x):\n    return math.cos(x) * 2 * x",
             "options": ["The outer derivative must be evaluated at the inner value: `math.cos(x * x) * 2 * x`", "It should be `-math.cos(x)`", "The factor `2 * x` is not needed", "`math.cos` uses degrees"], "correctAnswer": 0,
             "explanation": "Outer slope at $g(x) = x^2$, times the inner slope $2x$."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "A training run uses a big learning rate and the loss jumps up instead of down, even though each step goes against the derivative. What's the Taylor explanation?",
             "options": ["The step is so large that the linear approximation the step relies on is no longer accurate, so the real loss can rise", "The derivative was computed wrongly", "Taylor series don't apply to losses", "The loss has no derivative"], "correctAnswer": 0,
             "explanation": "The slope only predicts the loss near the current point. Far away, curvature takes over (A6)."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for differentiating $f(g(x))$ by the chain rule.",
             "items": ["Multiply the two slopes", "Identify the inner function $g$ and the outer function $f$", "Evaluate $f'$ at the inner value $g(x)$", "Differentiate each one separately"],
             "correctAnswer": [1, 3, 2, 0],
             "explanation": "Name, differentiate, evaluate at the inner value, multiply."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"Why is the chain rule so important for deep learning?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["A network is a composition of layers: loss(layer_n(...layer_1(x)))",
                               "The chain rule says the derivative of a composition is the product of the local slopes",
                               "Backpropagation applies it from the loss backwards, reusing products, to get every weight's gradient efficiently"],
             "explanation": "Composition, product of slopes, backprop."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Chain rule and Taylor, in code.**\n\n1. `compose_grad(df, g, dg)` returns the derivative of $f(g(x))$ as a function; then the three ML derivatives `softplus_grad`, `log_sigmoid_grad`, `bump_grad`, each checked against `central_diff`.\n2. `taylor_exp(x, n)` (first $n$ terms of $e^x$) and `taylor_sin(x, n)` (first $n$ **non-zero** terms of $\\sin x$).\n3. `terms_needed(approx, true, x, tol)`: the fewest terms that get the error below `tol`, and `error_table(approx, true, x, max_n)`: the errors for $n = 1, 2, \\dots$ up to `max_n`. Compare $x = 1$ with $x = 3$: how much does distance from the centre cost?",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Chain rule", "description": "A general chain-rule helper and three ML derivatives.", "tests": M1_TESTS},
                {"id": "m2", "title": "Taylor polynomials", "description": "eˣ and sin x as sums of terms.", "tests": M2_TESTS},
                {"id": "m3", "title": "Error vs terms", "description": "How many terms for a target accuracy, near and far from the centre.", "tests": M3_TESTS},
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
