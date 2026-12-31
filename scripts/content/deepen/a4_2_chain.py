"""
Deepens A4.2 Chain Rule & Taylor: long chains, the logarithm trick, error bounds, small differences, Newton's method.

Run from the repo root:  python3 scripts/content/deepen/a4_2_chain.py
"""
from deepen_kit import *  # noqa: F403

import math

s_ = lambda x: 1 / (1 + math.exp(-x))
assert near(s_(1), 0.731, 0.0005) and near(-(1 - s_(1)) * 2, -0.538, 0.0005)
assert near(math.exp(-0.5) * -1, -0.607, 0.001)
E5 = sum(1 / math.factorial(k) for k in range(5))
assert near(E5, 2.70833, 1e-5) and near(math.e - E5, 0.00995, 1e-5) and near(math.e / 120, 0.02265, 1e-4)
h = [0.4, 0.2, 0.1, 0.05]
ERR = [[f"order {n}"] + [f"{abs(math.exp(v) - sum(v ** k / math.factorial(k) for k in range(n + 1))):.7f}".rstrip("0") for v in h] + [f"{abs(math.exp(0.1) - sum(0.1 ** k / math.factorial(k) for k in range(n + 1))) / abs(math.exp(0.05) - sum(0.05 ** k / math.factorial(k) for k in range(n + 1))):.1f}"] for n in (0, 1, 2, 3)]
print(*ERR, sep="\n")
x, NEWT = 1.0, []
for k in range(5):
    NEWT.append([str(k), f"{x:.10f}", f"{abs(x - 2 ** 0.5):.1e}"])
    x = x - (x * x - 2) / (2 * x)
print(*NEWT, sep="\n")
assert near((1.5 - 1 / 12), 17 / 12, 1e-12)
assert near(3 ** 3 * (math.log(3) + 1), 56.66, 0.005) and near(0.02 ** 2 / 2, 0.0002)

CODE_NEWTON = """import math

def newton(f, slope, x, steps=6):
    for k in range(steps):
        print(f'   {k}   {x:.12f}   f = {f(x):+.1e}')
        x = x - f(x) / slope(x)                               # follow the tangent line down to zero
    return x

print('the square root of 2')
newton(lambda x: x * x - 2, lambda x: 2 * x, 1.0, 5)
print('which interest rate turns 5 yearly payments of 100 into 600?')
total = lambda r: sum(100 * (1 + r) ** k for k in range(5)) - 600
slope = lambda r: sum(100 * k * (1 + r) ** (k - 1) for k in range(1, 5))
r = newton(total, slope, 0.05, 5)
print(f'   {r:.4%} per year')
print('a bad start for arctan(x) = 0')
newton(math.atan, lambda x: 1 / (1 + x * x), 1.5, 5)"""

CODE_WORK = """import math
import numpy as np

print('e to the power of x, minus 1, for tiny x (true: x + x*x/2)')
for x in (1e-5, 1e-10, 1e-15):
    print(f'   x = {x:.0e}   directly {math.exp(x) - 1:.10e}   np.expm1 {np.expm1(x):.10e}')

print('1 minus cosine, for tiny x (true: x*x/2)')
for x in (1e-4, 1e-8):
    print(f'   x = {x:.0e}   directly {1 - math.cos(x):.6e}   rewritten {2 * math.sin(x / 2) ** 2:.6e}')

def slope(f, x, h):                                           # Taylor also tells us how good numerical slopes are
    return (f(x + h) - f(x)) / h, (f(x + h) - f(x - h)) / (2 * h)
print('slope of sin at 1, error of the one-sided and the two-sided way')
for h in (1e-1, 1e-2, 1e-3, 1e-5, 1e-8, 1e-11):
    a, b = slope(math.sin, 1, h)
    print(f'   h = {h:.0e}   {abs(a - math.cos(1)):.1e}   {abs(b - math.cos(1)):.1e}')"""

c = Chapter("vector-calculus", "02-chain-rule-and-taylor")
c.after("u-story", callout("u-map", "key-idea", "What this chapter is about", r"""
The chain rule trains every neural network in the world, and Taylor explains why it works at all. Five parts:

1. **Rules** for sums, products and quotients, and why they're true.
2. **The chain rule,** also for long chains.
3. **A trick with the logarithm.**
4. **Taylor:** replace something complicated by something simple, and know how wrong you are.
5. **Newton's method:** use the tangent to find a zero.

You need slopes (A4.1). A good place for a break is after part 3."""))
c.after("u-product-why", worked("u-we-product", "The product rule with numbers", [
    ("A rectangle", r"The sides at the moment: $f = 5$ and $g = 3$. The area is 15. $f$ grows by 2 per second, $g$ by 1 per second."),
    ("After 0.1 seconds", r"$5.2 \cdot 3.1 = 16.12$. So the area has grown by $1.12$."),
    ("The two strips", r"$0.2 \cdot 3 = 0.6$ and $5 \cdot 0.1 = 0.5$. Together $1.1$."),
    ("The little corner", r"$0.2 \cdot 0.1 = 0.02$. That's what's still missing."),
    ("Why may we forget it?", r"With 0.001 seconds, the strips are 100 times smaller, but the corner is 10,000 times smaller. In the limit, only the strips count: $f'g + fg' = 2 \cdot 3 + 5 \cdot 1 = 11$ per second.")],
    "All the rules of calculus come about like this: do it with a small step, and throw away what shrinks faster."))
c.after("u-we",
    worked("u-we-long", "Four gears in a row", [
        ("The function", r"$L = -\ln\bigl(1 - \sigma(2x)\bigr)$ at $x = 0.5$. (This is the loss of a neuron whose right answer would be 0.)"),
        ("Take it apart, from the inside out", r"$a = 2x = 1$. $\; b = \sigma(a) = 0.731$. $\; c = 1 - b = 0.269$. $\; L = -\ln c = 1.313$."),
        ("The slope of each gear", r"$\frac{dL}{dc} = -\frac1c = -3.718$. $\; \frac{dc}{db} = -1$. $\; \frac{db}{da} = b(1 - b) = 0.197$. $\; \frac{da}{dx} = 2$."),
        ("Multiply", r"$-3.718 \cdot (-1) \cdot 0.197 \cdot 2 = 1.462$."),
        ("Something cancels out", r"$\frac{1}{1 - b} \cdot b(1 - b) = b$. So the slope is simply $2b = 2\sigma(2x) = 1.462$ ✓."),
        ("The recipe", r"Forwards: calculate and write down every intermediate value. Backwards: multiply the slopes. That's *backpropagation* (A4.7). You've just done it.")],
        "Don't differentiate long formulas in one go. Give every step a name, and only ever do one small thing."),
    callout("u-logtrick", "key-idea", "Part 3: Take the logarithm first", r"""
Products of many factors and powers with $x$ in the exponent are unpleasant to differentiate. The logarithm turns them into sums. And because $(\ln f)' = \frac{f'}{f}$, you can always go back:

$$f' = f \cdot (\ln f)'$$

This little formula appears everywhere: in maximum likelihood (B1.4: multiply a thousand probabilities → add a thousand logarithms), in reinforcement learning, and in the score of the diffusion models (A7.8)."""),
    worked("u-we-logtrick", "Two derivatives that look impossible", [
        ("Four factors", r"$f(x) = x^3 \, (x + 1)^2 \, e^{-x} \, (x^2 + 1)$. With the product rule: a page full of terms."),
        ("Take the logarithm", r"$\ln f = 3\ln x + 2 \ln(x + 1) - x + \ln(x^2 + 1)$."),
        ("Now it's easy", r"$(\ln f)' = \frac3x + \frac{2}{x + 1} - 1 + \frac{2x}{x^2 + 1}$. At $x = 1$: $3 + 1 - 1 + 1 = 4$."),
        ("Back again", r"$f(1) = 1 \cdot 4 \cdot e^{-1} \cdot 2 = 2.943$. So $f'(1) = 4 \cdot 2.943 = 11.77$."),
        ("x to the power of x", r"$\ln f = x \ln x$, so $(\ln f)' = \ln x + 1$, and $f' = x^x(\ln x + 1)$. At $3$: $27 \cdot 2.099 = 56.7$.")],
        "(ln f)' is the growth in percent: 'by how many percent does f grow per step?' Often, that's the more interesting question anyway."))
c.after("u-we-taylor",
    callout("u-error", "theorem", "How wrong is a Taylor polynomial?", r"""
The error after the order $n$ looks exactly like the *next* term, only with the derivative at an unknown place $\xi$ between $a$ and $x$:

$$\text{error} = \frac{f^{(n+1)}(\xi)}{(n+1)!}\,(x - a)^{n+1}$$

You don't know $\xi$. But you can ask for the worst case. And you can read off how the error shrinks: **halve the distance, and the error becomes $2^{n+1}$ times smaller.**"""),
    worked("u-we-error", "Estimate e with five terms, and know how good that is", [
        ("The estimate", r"$1 + 1 + \frac12 + \frac16 + \frac{1}{24} = 2.7083$ (order 4)."),
        ("The bound", r"The next term would be $\frac{e^\xi}{120}$ with $\xi$ between 0 and 1. At most $\frac{e}{120} = 0.023$."),
        ("The truth", r"$2.71828 - 2.70833 = 0.00995$. Smaller than the bound ✓."),
        ("The other way round", r"*How many terms do I need for 6 decimals?* As soon as $\frac{3}{(n + 1)!} < 0.0000005$: $n = 10$. So you know it *before* calculating."),
        ("What a computer does", r"It doesn't use the series for $e^{20}$. It first splits off: $e^{20} = (e^{20/32})^{32}$. Close to 0, a few terms are enough.")],
        "An approximation without a statement about its error is just a guess."),
    compare("u-table-error", "The error of the Taylor polynomials of eˣ at small distances", ["Polynomial", "x = 0.4", "x = 0.2", "x = 0.1", "x = 0.05", "Factor when halving"], ERR))
c.after("u-ml-why",
    worked("u-we-descent", "Why a small step downhill really goes downhill", [
        ("Taylor of order 2", r"$L(w + \Delta) = L(w) + L'(w)\,\Delta + \frac12 L''(\xi)\, \Delta^2$."),
        ("Put in the step of gradient descent", r"$\Delta = -\eta L'(w)$. Then $L$ changes by $-\eta L'(w)^2 + \frac12 L'' \eta^2 L'(w)^2 = -\eta L'(w)^2 \bigl(1 - \frac{\eta L''}{2}\bigr)$."),
        ("Read it", r"The first part always goes downhill. The second one goes uphill, but with $\eta^2$: for small $\eta$, it loses."),
        ("The limit", r"It goes downhill as long as $\eta < \frac{2}{L''}$. If the valley is steep ($L''$ large), the steps must be small."),
        ("The best step", r"$\eta = \frac{1}{L''}$. Then $\Delta = -\frac{L'}{L''}$: *Newton's step*, which leads directly to the lowest point of a parabola.")],
        "The famous limit 2 / curvature for the learning rate (A6.1) is nothing but the second Taylor term."),
    callout("u-newton", "definition", "Part 5: Newton's method", r"""
We're looking for a place where $f(x) = 0$. That's difficult for a curve, but easy for a line. So:

1. Lay the tangent at the present place $x$.
2. See where *the tangent* reaches zero: $x_{\text{new}} = x - \frac{f(x)}{f'(x)}$.
3. Do it again from there.

Near the goal, the number of correct digits **doubles** with each step (the error is squared). But far away, it can go wrong: where the slope is nearly 0, the tangent shoots off into the distance."""),
    compare("u-table-newton", "The square root of 2: find the zero of x² − 2, starting from 1", ["Step", "x", "Error"], NEWT),
    worked("u-we-newton", "The first two steps with a pencil", [
        ("The formula", r"$f = x^2 - 2$, $f' = 2x$. So $x - \frac{x^2 - 2}{2x} = \frac12\left(x + \frac2x\right)$."),
        ("Read it", r"The mean of $x$ and $\frac2x$! If $x$ is too large, $\frac2x$ is too small, and the truth lies in between. The Babylonians already knew this."),
        ("Step 1", r"From $1$: $\frac12(1 + 2) = 1.5$."),
        ("Step 2", r"$\frac12\left(1.5 + \frac{2}{1.5}\right) = \frac{17}{12} = 1.41667$."),
        ("Two more", r"$1.4142157$, then $1.41421356237$: more digits than you'll ever need.")],
        "Gradient descent only asks 'which way is down?'. Newton also asks 'how curved is it?', and so knows how far to go."))
c.after("r-code-chain", runnable("r-code-newton", "Newton's method: roots, an interest rate, and a failure", CODE_NEWTON, ()))
c.after("r-code-taylor", runnable("r-code-work", "The way you'd do it at work: tiny numbers, and the best step for a numerical slope", CODE_WORK))
c.practices([
    ("calculator", r"A neuron: $z = wx + b$, $a = \sigma(z)$, $L = -\ln a$ (the right answer is 1), with $x = 2, \; w = 0.5, \; b = -1$. Calculate $\frac{dL}{dw}$ step by step. Then use the *linear approximation* to estimate the loss for $w = 0.6$, and compare it with the exact value. How large is the error, and which sign does it have? Explain the sign with the second derivative.",
     r"""**Forwards:** $z = 1 - 1 = 0$. $a = \sigma(0) = 0.5$. $L = \ln 2 = 0.6931$.

**The gears:** $\frac{dL}{da} = -\frac1a = -2$. $\; \frac{da}{dz} = a(1 - a) = 0.25$. $\; \frac{dz}{dw} = x = 2$.

**Together:** $-2 \cdot 0.25 \cdot 2 = -1$. (In short: $-(1 - a)\,x = -0.5 \cdot 2$.)

**Estimate for $w = 0.6$:** $0.6931 + (-1) \cdot 0.1 = 0.5931$.

**Exact:** $z = 0.2$, $a = 0.5498$, $L = 0.5981$.

**The error:** the estimate is $0.0050$ *too low*.

**Why too low?** The second derivative is $\frac{d^2L}{dw^2} = a(1 - a)\,x^2 = 0.25 \cdot 4 = 1 > 0$. The curve is bent upwards (convex), so it always lies *above* its tangent.

**And how large?** The next Taylor term: $\frac12 \cdot 1 \cdot 0.1^2 = 0.005$ ✓. Exactly the error."""),
    ("help", r"**An open problem. There's no recipe this time.** You're programming a tiny sensor that costs 30 rupees. It can only add and multiply whole numbers (no floating-point numbers, no $e^x$, no division). It measures the resistance of a component, and must turn it into a temperature between −10 and 50 °C. The exact formula contains a logarithm and a reciprocal. You're allowed about 200 bytes of memory. The error should stay below 0.5 °C. How do you do it? Which roads are there, how do you compare them, and what's better than a Taylor polynomial here?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. A Taylor polynomial around 20 °C.** Order 3: only multiplications and additions (Horner: $((d \cdot x + c) \cdot x + b) \cdot x + a$). Excellent near 20, and bad at the edges: the error grows like $(x - a)^4$. At −10, it could be 3 °C. *Taylor is perfect at one place, and doesn't care about the rest.*

**2. Better: spread the error.** Take the same polynomial of order 3, but choose the four numbers so that the *largest error over the whole range* is as small as possible. How? Calculate 1,000 pairs (resistance, exact temperature) on your laptop, and do a least-squares fit (B2.1), preferably at the *Chebyshev points*, which lie closer together at the edges. The error is typically 10 times smaller than Taylor's, with exactly the same effort on the sensor.

**3. Or a table.** 200 bytes are enough for 60 values with 2 bytes each, so one per degree. In between, a straight line. The error of a line between two points at a distance $h$ is at most $\frac{h^2}{8} \max|f''|$ (Taylor again!). For most sensors, 16 points are enough for 0.1 °C. No division is needed if the distance is a power of two: then it's a *shift* of the bits.

**4. The table can lie on the *input*, too:** unevenly spaced points, close together where the curve bends strongly.

**5. Whole numbers.** Calculate in hundredths of a degree. Watch the size: does an intermediate product fit into 16 or 32 bits? And where do you round? The rounding error can be larger than the error of the approximation.

**6. Compare everything with the truth:** go through *all* 1,024 possible readings of the sensor on your laptop, with exactly the whole-number arithmetic of the chip. Largest error, memory, number of steps. With 1,024 cases, you don't need theory: you can check them all.

**7. And then the question that nobody has asked:** how accurate is the component itself? If it's ±1 °C (typical for 30 rupees), an approximation with 0.01 °C is a waste. Better put the effort into a *calibration*: measure each sensor once in ice water (0 °C) and store its offset in one byte. That brings more than any polynomial.

Points 3 and 7 are what an experienced engineer would do. Point 2 is what's taking place behind the `exp` key of your calculator."""),
], keep=3)
c.maths([
    (r"$f = x^2 \cdot g(x)$ with $g(3) = 2$ and $g'(3) = 5$. What's $f'(3)$?", "57", 0.001, r"$2 \cdot 3 \cdot 2 + 9 \cdot 5$"),
    (r"$y = u^2, \; u = 3v, \; v = x + 1$. What's $\frac{dy}{dx}$ at $x = 1$?", "36", 0.001, r"$2u \cdot 3 \cdot 1$ with $u = 6$"),
    (r"A Taylor polynomial of order 3 has the error $0.08$ at a distance of $0.4$. About how large is the error at a distance of $0.2$?", "0.005", 0.0002, r"$2^4 = 16$ times smaller."),
    (r"One step of Newton's method for $f(x) = x^2 - 10$ from $x = 3$. Where do you land? (3 decimals)", "3.167", 0.001, r"$3 + \frac16$"),
], keep=5)
c.coding([
    ("Write `chain_slope(functions, slopes, x)`: `functions` is a list `[f1, f2, ...]`, applied one after the other (f1 first), and `slopes` contains their derivatives. Return the derivative of the whole chain at `x`. Go through the chain only ONCE.",
     "def chain_slope(functions, slopes, x):\n    # TODO\n    pass\n\nprint(chain_slope([lambda x: 3 * x, lambda x: x ** 2], [lambda x: 3, lambda x: 2 * x], 2))",
     "def chain_slope(functions, slopes, x):\n    total = 1\n    for f, df in zip(functions, slopes):\n        total *= df(x)\n        x = f(x)\n    return total\n\nprint(chain_slope([lambda x: 3 * x, lambda x: x ** 2], [lambda x: 3, lambda x: 2 * x], 2))",
     "import math\n_f, _d = [lambda x: 3 * x, lambda x: x ** 2], [lambda x: 3, lambda x: 2 * x]\nassert chain_slope(_f, _d, 2) is not None, 'nothing is returned yet'\nassert chain_slope(_f, _d, 2) == 36, 'the slope of the square belongs to the value 6, not to 2'\nassert chain_slope([], [], 5) == 1\n_g, _e = [lambda x: x + 1, math.sin, math.exp], [lambda x: 1, math.cos, math.exp]\n_n = (math.exp(math.sin(1.3 + 1e-6)) - math.exp(math.sin(1.3 - 1e-6))) / 2e-6\nassert abs(chain_slope(_g, _e, 0.3) - _n) < 1e-6",
     ["Multiply by the slope at the CURRENT value first, and only then go on to the next value.", "Start with a product of 1."]),
], keep=2)
s = c.block("u-summary")["data"]["points"]
for p in ("Products and powers: differentiate the logarithm, then multiply by f.", r"Taylor's error looks like the next term: halve the distance, and it gets $2^{n+1}$ times smaller.", "Newton's method follows the tangent to zero. Near the goal, the number of correct digits doubles."):
    if p not in s:
        s.append(p)
c.save()
