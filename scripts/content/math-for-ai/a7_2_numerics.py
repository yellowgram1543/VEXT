"""
Generates A7.2 "Numerical Stability: When Computers Miscalculate" (in our own words).

Run from the repo root:
    python3 scripts/content/math-for-ai/a7_2_numerics.py
Check with scripts/content/verify_chapter.py.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from chapter_kit import *  # noqa: E402,F403

import numpy as np

np.seterr(all="ignore")
MODULE, SLUG = "math-for-ai", "02-numerical-stability"

# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
f16, f32, f64 = np.float16, np.float32, np.float64
assert 0.1 + 0.2 != 0.3 and f32(16777216) + f32(1) == f32(16777216) == 2 ** 24 and f16(2048) + f16(1) == f16(2048)
assert float(np.finfo(f16).max) == 65504 and near(float(np.finfo(f16).smallest_subnormal), 6e-8, 1e-9) and near(float(np.finfo(f32).max) / 1e38, 3.4, 0.01)
assert np.isinf(f32(np.exp(f32(89)))) and np.isfinite(np.exp(f32(88))) and np.isinf(np.exp(f16(12))) and np.isfinite(np.exp(f16(11)))
S = np.exp([0.0, -1, -2]) / np.exp([0.0, -1, -2]).sum()
assert np.allclose(S, [0.665, 0.245, 0.090], atol=5e-4) and near(np.exp([0.0, -1, -2]).sum(), 1.503, 0.001) and near(1002 + math.log(1.503), 1002.41)
assert near(100 * math.log(0.01), -460.5, 0.05) and 0.01 ** 200 == 0
assert f16(2e-8) == 0 and f16(2e-8 * 1024) != 0 and near(math.log(1 + math.exp(-3)), 0.049, 0.001)
A2 = np.array([[1, 1], [1, 1.01]])
assert np.allclose(np.linalg.solve(A2, [2, 2.01]), [1, 1]) and np.allclose(np.linalg.solve(A2, [2, 2.02]), [0, 2]) and near(np.linalg.cond(A2), 402, 1)
assert near((1e4 + math.sqrt(1e8 - 4)) / 2, 9999.9999, 1e-4) and near(2 / (1e4 + math.sqrt(1e8 - 4)), 1e-4, 1e-9)

# ---------------------------------------------------------------------------
# Real experiments
# ---------------------------------------------------------------------------
VAR = []
_r = np.random.default_rng(0)
for m in (0, 100, 10000, 1000000):
    v = (_r.normal(size=100000) + m).astype(f32)
    VAR.append([f"{m:,}", f"{float((v * v).mean() - v.mean() ** 2):,.3f}".rstrip("0").rstrip("."), f"{float(((v - v.mean()) ** 2).mean()):.3f}"])
print("variance", VAR)
assert VAR[3][1].startswith("-1")

STEP = []
for k in (1, 3, 5, 6, 8, 11, 14):
    h = 10.0 ** -k
    STEP.append([k, abs((math.exp(1 + h) - math.e) / h - math.e), abs((math.exp(1 + h) - math.exp(1 - h)) / (2 * h) - math.e)])
print("step", [(k, f"{a:.0e}", f"{b:.0e}") for k, a, b in STEP])

HILB = []
for n in (3, 5, 7, 9, 11):
    H = 1 / (np.arange(n)[:, None] + np.arange(n) + 1)
    b = H @ np.ones(n)
    HILB.append([str(n), np.linalg.cond(H), np.abs(np.linalg.solve(H, b) - 1).max(), np.abs(np.linalg.solve(H.T @ H, H.T @ b) - 1).max()])
print("hilbert", [(a, *(f"{v:.0e}" for v in r)) for a, *r in HILB])
exp10 = lambda v: rf"$10^{{{math.floor(math.log10(v) + 0.5)}}}$"

g = np.exp(np.random.default_rng(0).normal(math.log(3e-8), 2, 100000))
HALF = [round(100 * float(np.mean((g * s).astype(f16) == 0))) for s in (1, 2 ** 10, 2 ** 16)] + [round(100 * float(np.mean(np.isinf((g * 2 ** 36).astype(f16)))))]
print("half precision: lost gradients in % with scale 1, 1024, 65536; infinite with 2**36", HALF)

TRACE = """scores = [1000, 1001, 1002]
biggest = max(scores)
shifted = [s - biggest for s in scores]
powers = [round(2.71828 ** s, 3) for s in shifted]
total = round(sum(powers), 3)
shares = [round(p / total, 3) for p in powers]"""

CODE_FLOATS = """import numpy as np
print('0.1 + 0.2 == 0.3 ?', 0.1 + 0.2 == 0.3, '  because the sum is', 0.1 + 0.2)
print('float32: 16,777,216 + 1 =', int(np.float32(16777216) + np.float32(1)))

print('\\nformat   safe digits largest number   smallest step after 1')
for t in (np.float16, np.float32, np.float64):
    i = np.finfo(t)
    print(f'{t.__name__:<10} {i.precision:>5} {float(i.max):>16.1e} {float(i.eps):>17.1e}')

print('\\nvariance of 100,000 numbers with a true variance of 1, in float32:')
rng = np.random.default_rng(0)
for mean in (0, 1000, 1000000):
    x = (rng.normal(size=100000) + mean).astype(np.float32)
    textbook = (x * x).mean() - x.mean() ** 2                 # E[x^2] - E[x]^2
    stable = ((x - x.mean()) ** 2).mean()                     # first subtract, then square
    print(f'mean {mean:>9,}: E[x^2] - E[x]^2 = {textbook:>10.2f}    E[(x - mean)^2] = {stable:.2f}')"""

CODE_SOFT = """import numpy as np
np.seterr(all='ignore')                                       # hide the warnings, so that you see the damage

def naive(x):
    return np.exp(x) / np.exp(x).sum()

def stable(x):
    e = np.exp(x - x.max())                                   # the largest one becomes exp(0) = 1
    return e / e.sum()

for x in ([1.0, 2, 3], [100.0, 101, 102], [1000.0, 1001, 1002], [-1000.0, -1001, -1002]):
    print(f'{str(x):<28} naive {naive(np.array(x)).round(3)}   stable {stable(np.array(x)).round(3)}')

p = np.full(200, 0.01)                                        # 200 words, each with the probability 1%
print('\\nproduct of the probabilities:', np.prod(p), '   sum of the logarithms:', np.log(p).sum().round(1))

z = np.array([5.0, 40.0, 800.0])                              # scores for the class 1, but the truth is 0
s = 1 / (1 + np.exp(-z))
print('loss with -log(1 - sigmoid(z)):', -np.log(1 - s))
print('loss directly from the scores: ', np.maximum(z, 0) + np.log1p(np.exp(-np.abs(z))))"""

CODE_LIB = """import numpy as np
from scipy.optimize import check_grad
from scipy.special import expit, log_softmax, logsumexp, xlogy

x = np.array([1000.0, 1001, 1002])
print('logsumexp:', logsumexp(x).round(3), '  log_softmax:', log_softmax(x).round(3))
print('0 * log(0) = 0, as it should be:', xlogy(0.0, 0.0))
print('log(1 + 1e-17):', np.log(1 + 1e-17), '  log1p(1e-17):', np.log1p(1e-17))

# 1. never invert, and ask for the condition number first
n = 8
H = 1 / (np.arange(n)[:, None] + np.arange(n) + 1)            # the famous Hilbert matrix
b = H @ np.ones(n)                                            # so the right answer is 1, 1, 1, ...
print(f'\\ncondition number {np.linalg.cond(H):.0e}: expect to lose about {np.log10(np.linalg.cond(H)):.0f} of 16 digits')
for name, w in (('normal equations', np.linalg.solve(H.T @ H, H.T @ b)), ('lstsq (uses the SVD)', np.linalg.lstsq(H, b, rcond=None)[0]), ('with a bit of ridge', np.linalg.solve(H.T @ H + 1e-10 * np.eye(n), H.T @ b))):
    print(f'{name:<22} largest error {np.abs(w - 1).max():.0e}')

# 2. check your own gradient with finite differences
rng = np.random.default_rng(0)
A, t = rng.normal(size=(30, 4)), rng.integers(0, 2, 30)
loss = lambda w: np.logaddexp(0, A @ w).sum() - t @ (A @ w)   # logistic loss, written in the stable way
right = lambda w: A.T @ (expit(A @ w) - t)
wrong = lambda w: A.T @ (expit(A @ w) - t) / 30
w = rng.normal(size=4)
print(f'\\ngradient check: right {check_grad(loss, right, w):.0e}, with a forgotten factor {check_grad(loss, wrong, w):.0e}')"""

UNDERSTAND = [
    story("The Scale at the Stall", r"""Meena has a large scale for rice sacks. It shows whole kilograms. The helper wants to know how much a pinch of saffron weighs.

He weighs himself without saffron: 72 kg. He weighs himself with saffron: 72 kg. "The saffron weighs nothing!" he announces.

"Take a more precise scale," says Meena.

The more precise one shows 72.4 without saffron, and 72.3 with it. "*Minus* 100 grams," the helper reads, amazed. "Now we'll get rich! The more we put on it, the lighter it gets."

Meena puts the pinch onto the small letter scale. 2 grams.

"You didn't weigh the saffron," she says. "You calculated the difference between two large numbers, and each of them was a bit wrong. What's left at the end isn't the saffron, but the mistake."

The niece looks up from the laptop. "My model has just reported that the variance of the prices is *minus* 131,072." She looks at the two scales. "Oh." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
On paper, two formulas can be equal, and in the computer, one gives the right answer and the other one nonsense. If a network suddenly shows `nan`, it's nearly always because of this. Five parts:

1. **Floating-point numbers:** a computer only knows a limited number of digits.
2. **Cancellation:** the difference between two large numbers.
3. **Too large, too small:** softmax, products of probabilities, and the trick with the maximum.
4. **Conditioning:** when the *task itself* is delicate.
5. **Half precision:** why large models calculate with 16 bits, and how it goes well.

You need the logarithm, softmax only as a formula (we'll explain it), and solving systems of equations (A1.3). A good place for a break is after part 3."""),
    callout("u-float", "definition", "Part 1: Numbers with a limited number of digits", r"""
Imagine that you may only ever write down **three digits**, plus the position of the decimal point: $1.23 \cdot 10^4$ is allowed, $12{,}345$ isn't. That's exactly how a computer stores numbers, only in the binary system. They're called **[[floating-point number]]s**:

- **float64** (double): about 16 decimal digits. Python's and NumPy's standard.
- **float32** (single): about 7 digits. The standard in deep learning for a long time.
- **float16** (half): about 3 digits, and at most 65,504.

After *every* operation, the result is rounded to the nearest number that can be represented. The relative mistake is at most half of the **[[machine epsilon]]** $\varepsilon$: the distance from 1 to the next larger number.

Even simple numbers are affected: $0.1$ has infinitely many digits in the binary system, just like $\frac13$ in the decimal system. So `0.1 + 0.2 == 0.3` is **False**."""),
    compare("u-table-formats", "The three formats", ["Format", "Digits", "Epsilon", "Largest number", "Smallest above 0"], [
        ["float16", "3", "0.001", "65,504", "0.00000006"], ["float32", "7", "0.0000001", "about 3 · 10³⁸", "about 10⁻⁴⁵"], ["float64", "16", "2 · 10⁻¹⁶", "about 2 · 10³⁰⁸", "about 5 · 10⁻³²⁴"]]),
    worked("u-we-round", "Calculating with three digits", [
        ("The rule", r"After each step, only three digits may remain."),
        ("Small plus large", r"$1000 + 4 = 1004 \to 1.00 \cdot 10^3 = 1000$. The 4 has been *swallowed*."),
        ("A hundred times", r"$1000 + 4 + 4 + \dots$ (100 times): it stays at $1000$ for ever. Right would be $1400$!"),
        ("Another order", r"First the small ones: $4 + 4 + \dots = 400$. Then $1000 + 400 = 1400$. Right!"),
        ("In float32", r"exactly the same happens at $16{,}777{,}216 = 2^{24}$: plus 1 gives the same number again.")],
        "In the computer, addition isn't associative: (a + b) + c can be different from a + (b + c). So add small numbers first, or use a function that takes care of it (np.sum does so partly)."),

    callout("u-cancel", "definition", "Part 2: Cancellation, the thief of digits", r"""
Rounding alone is harmless: a mistake in the seventh digit doesn't bother anybody. It becomes dangerous when you **subtract two nearly equal numbers**. The leading digits cancel each other out, and only the last ones are left: exactly those that were rounded.

$$1.23456 - 1.23411 = 0.00045$$

With four digits: $1.235 - 1.234 = 0.001$. More than twice as large as the truth! *All* the digits of the result are wrong, although both inputs were as exact as possible.

This is called **[[catastrophic cancellation]]**. The remedy is nearly always: **rewrite the formula so that the subtraction disappears, or happens earlier.**"""),
    worked("u-we-var", "The variance: one formula, two results", [
        ("On paper", r"$\text{Var}(x) = E[(x - \bar x)^2] = E[x^2] - \bar x^2$ (A5.5). Both are exactly equal."),
        ("Small numbers", r"$x = 1, 2, 3$: $E[x^2] = \frac{14}{3} = 4.67$, $\bar x^2 = 4$. Difference $0.67$. Fine."),
        ("Large numbers, three digits", r"$x = 101, 102, 103$: $E[x^2] = 10404.67 \to 10400$. $\bar x^2 = 10404 \to 10400$. Difference: $0$!"),
        ("The other way", r"First subtract: $-1, 0, 1$. Then square: $1, 0, 1$. Mean: $0.67$. Right."),
        ("The lesson", r"First make it small (subtract the mean), and only then square.")],
        "Subtracting early is harmless, because the inputs are still exact. Subtracting late destroys everything, because rounded numbers meet each other."),
    compare("u-table-var", "100,000 numbers with a true variance of 1, calculated in float32", ["Mean of the numbers", "Mean of the squares minus square of the mean", "First subtract, then square"], VAR),
    callout("u-negative", "warning", "A negative variance", rf"""
Look at the last line: **{VAR[3][1]}**. A variance can't be negative at all! If you now take the square root (for the standard deviation), you get `nan`: *not a number*. And `nan` is contagious: every calculation with it gives `nan` again. After a few steps, the whole network consists of it.

When you see a `nan`, look *backwards* for the first place where it appears. The usual suspects: the root or the logarithm of something negative, $\frac00$, $\infty - \infty$, and $0 \cdot \infty$."""),
    worked("u-we-quad", "Another example: the quadratic formula", [
        ("The equation", r"$x^2 - 10{,}000\,x + 1 = 0$. The solutions: $\frac{10{,}000 \pm \sqrt{10^8 - 4}}{2}$."),
        ("The root", r"$\sqrt{99{,}999{,}996} = 9999.9998$. In float32: $10{,}000$."),
        ("The large solution", r"$\frac{10{,}000 + 10{,}000}{2} = 10{,}000$. Good."),
        ("The small one", r"$\frac{10{,}000 - 10{,}000}{2} = 0$. Wrong! Right would be about $0.0001$."),
        ("Rewritten", r"The product of the two solutions is $1$. So $x_2 = \frac{1}{x_1} = \frac{1}{10{,}000} = 0.0001$. No subtraction, all digits right.")],
        "The same pattern again: on paper, both ways are equal. In the computer, one of them has no more digits."),

    callout("u-overflow", "definition", "Part 3: Too large and too small", r"""
**Overflow:** a result is larger than the largest number. It becomes `inf`. In float32, $e^{89}$ is already too large, and in float16, $e^{12}$.

**Underflow:** a result is smaller than the smallest number. It becomes $0$.

Machine learning is full of powers and products, so both happen all the time:

- The product of 200 probabilities of 0.01 each is $10^{-400}$. Even in float64: **0**. The remedy: add logarithms instead of multiplying (B1.4 will do it all the time). $200 \cdot \ln 0.01 = -921$. No problem.
- **Softmax** turns scores into probabilities: $p_i = \frac{e^{x_i}}{\sum_j e^{x_j}}$. With $x = 1000$, that's $\frac{\infty}{\infty}$ = `nan`."""),
    worked("u-we-soft", "The trick with the maximum", [
        ("The problem", r"Scores $1000, 1001, 1002$. $e^{1000}$ is `inf`."),
        ("The observation", r"If you subtract the same number $m$ from *all* the scores, nothing changes: $\frac{e^{x_i - m}}{\sum_j e^{x_j - m}} = \frac{e^{-m} e^{x_i}}{e^{-m} \sum_j e^{x_j}}$, and $e^{-m}$ cancels out."),
        ("So subtract the maximum", r"$-2, -1, 0$."),
        ("Calculate", r"$e^{-2} = 0.135$, $e^{-1} = 0.368$, $e^0 = 1$. Sum: $1.503$."),
        ("The shares", r"$0.090, \; 0.245, \; 0.665$. Exactly the same as for the scores $1, 2, 3$.")],
        "Now the largest term is always exactly 1. Nothing can overflow, and the sum is never 0. Every library does this. Your own softmax must, too."),
    callout("u-lse", "definition", "Log-sum-exp", r"""
You often need the *logarithm* of a sum of exponentials, for example in the loss. The same trick gives **[[log-sum-exp]]**:

$$\ln \sum_j e^{x_j} = m + \ln \sum_j e^{x_j - m}, \qquad m = \max_j x_j$$

For $1000, 1001, 1002$: $1002 + \ln 1.503 = 1002.41$. Without the trick: `inf`.

**The rule that follows from it:** never calculate `log(softmax(x))` in two steps. If a probability is so small that it becomes 0, the logarithm is $-\infty$. Give the loss function the raw scores (*logits*), and let it do both in one step. That's exactly why the functions in PyTorch are called `cross_entropy` (expects logits) and `binary_cross_entropy_with_logits`."""),
    viz("u-viz-loss", "Two ways to the same loss", "function-plot", {
        "x": {"min": 0, "max": 60, "label": "score z (the truth is 0, so large scores are bad)"}, "y": {"min": 0, "max": 60, "label": "loss"},
        "params": [{"name": "c", "min": 10, "max": 55, "step": 1, "value": 36, "label": "from here on, 1 − p is rounded to 0"}],
        "functions": [{"expr": "log(1+exp(x))", "label": "directly from the score", "color": PURPLE}, {"expr": "(c+x-abs(c-x))/2+log(1+exp(0-x))", "label": "via p, with a limit so that no inf appears", "color": ORANGE, "dashed": True}],
        "points": [{"x": "c", "y": "c", "label": "from here on: flat", "color": ORANGE}],
        "instructions": "Many people avoid the inf by limiting p to 0.999...9. Then the loss becomes flat from a certain point on, so its gradient is 0: precisely the worst mistakes are no longer learned! In float64, this happens at a score of about 36, in float32 already at 17."}),
    quick("u-qc-lse", r"What's $\ln(e^{500} + e^{500})$? ($\ln 2 = 0.69$, 2 decimals)", "500.69", r"$m = 500$: $500 + \ln(1 + 1) = 500 + 0.69$. In float32, $e^{500}$ would be `inf`.", 0.006),

    callout("u-cond", "definition", "Part 4: When the task itself is delicate", r"""
Sometimes, the *method* isn't to blame. Some tasks react to tiny changes in the input with huge changes in the result. How strongly is measured by the **[[condition number]]** $\kappa$:

$$\frac{\text{relative change of the result}}{\text{relative change of the input}} \le \kappa$$

For a system of equations $Ax = b$, $\kappa$ is the ratio of the largest to the smallest singular value of $A$ (A3.5): how strongly does the matrix flatten the space?

**The rule of thumb:** with $\kappa = 10^k$, you lose about $k$ digits. In float64 (16 digits), 6 are left at $\kappa = 10^{10}$. In float32 (7 digits): nothing.

You already met this number in A6.1: there, it decided how slowly gradient descent creeps along the valley. It's the same number."""),
    worked("u-we-cond", "A tiny change", [
        ("The system", r"$x + y = 2$ and $x + 1.01 y = 2.01$. Solution: $x = 1, y = 1$."),
        ("A small measuring error", r"$2.02$ instead of $2.01$, so half a percent."),
        ("The new solution", r"Subtract: $0.01 y = 0.02$, so $y = 2$ and $x = 0$!"),
        ("Why?", r"The two lines are nearly parallel. If you move one of them a little, the point of intersection slides far away."),
        ("The condition number", r"$\kappa \approx 402$. Half a percent can become up to 200%.")],
        "No computer is involved here at all! In data, this happens when two columns say nearly the same thing (temperature in °C and °F)."),
    viz("u-viz-cond", "Two lines, nearly parallel", "function-plot", {
        "x": {"min": -3, "max": 5, "label": "x"}, "y": {"min": -3, "max": 5, "label": "y"},
        "params": [{"name": "c", "min": 1.9, "max": 2.3, "step": 0.01, "value": 2.1, "label": "right-hand side of the second equation"}, {"name": "e", "min": 0.05, "max": 1, "step": 0.05, "value": 0.1, "label": "how different are the lines?"}],
        "functions": [{"expr": "2-x", "label": "x + y = 2", "color": PURPLE}, {"expr": "(c-x)/(1+e)", "label": "x + (1 + e) y = c", "color": ORANGE}],
        "points": [{"x": "2-(c-2)/e", "y": "(c-2)/e", "label": "intersection", "color": DARK}],
        "instructions": "Move the right-hand side by only 0.01 or 0.02 at a time, and watch how far the solution slides. Then make the lines clearly different (0.5 or more): now the solution hardly reacts. The computer is the same, only the task has become kinder."}),
    compare("u-table-hilbert", "A famous nasty matrix (Hilbert), solved in float64. The right answer is always 1", ["Size", "Condition number", "Largest error", "The same with the normal equations"], [[a, exp10(c), exp10(e), exp10(f)] for a, c, e, f in HILB]),
    worked("u-we-hilbert", "Reading the table", [
        ("The first columns", rf"With size 11, the condition number is about {exp10(HILB[4][1])}. Of the 16 digits, only 2 or 3 are left."),
        ("The last column", rf"The *normal equations* $A^\top A\, w = A^\top b$ (A2.5) square the condition number: from {exp10(HILB[2][1])} at size 7 it becomes more than $10^{{17}}$, so more digits are lost than float64 has. The result is nonsense."),
        ("The remedy", r"QR or SVD (A3.3, A3.5) work with $A$ itself. That's why `np.linalg.lstsq` exists."),
        ("Never", r"calculate `np.linalg.inv(A) @ b`. `np.linalg.solve(A, b)` is faster *and* more accurate."),
        ("The other remedy", r"Change the task a little: $A^\top A + \lambda I$. The smallest singular value rises, and $\kappa$ falls. In B2.4, you'll get to know this as ridge regression.")],
        "If your weights are absurdly large, for example +4 million and -4 million for two similar columns, look at the condition number first."),
    worked("u-we-step", "How small should h be?", [
        ("The task", r"Check a gradient numerically: $f'(x) \approx \frac{f(x + h) - f(x)}{h}$ (A4.1). On paper: the smaller $h$, the better."),
        ("In the computer", r"$f(x + h)$ and $f(x)$ are nearly equal: *cancellation*! The rounding error $\varepsilon$ is divided by the tiny $h$."),
        ("Two mistakes", r"The formula's own error: about $h$. The rounding error: about $\frac{\varepsilon}{h}$. The sum is smallest at $h \approx \sqrt\varepsilon \approx 10^{-8}$."),
        ("A better formula", r"$\frac{f(x + h) - f(x - h)}{2h}$ has an error of about $h^2$. Best at $h \approx \sqrt[3]{\varepsilon} \approx 10^{-5}$, and about 100 times more accurate."),
        ("Measured for $e^x$ at 1".replace("$e^x$", "the exponential function"), rf"With $h = 10^{{-5}}$: {exp10(STEP[2][1])} and {exp10(STEP[2][2])}. With $h = 10^{{-14}}$: {exp10(STEP[6][1])}. Smaller is *worse*!")],
        "This gradient check is the most important test for everything that you derive by hand. You'll need it in C1."),
    viz("u-viz-step", "Two mistakes that pull in opposite directions", "function-plot", {
        "x": {"min": 1, "max": 15, "label": "k, with step size h = 10^(−k)"}, "y": {"min": -12, "max": 1, "label": "error (exponent of ten)"},
        "params": [{"name": "p", "min": 1, "max": 2, "step": 1, "value": 1, "label": "1: one-sided, 2: both sides"}],
        "functions": [{"expr": "0-p*x", "label": "error of the formula", "color": BLUE}, {"expr": "x-16", "label": "rounding error", "color": ORANGE}, {"expr": "log10(10^(0-p*x)+10^(x-16))", "label": "both together", "color": PURPLE}],
        "instructions": "On the left, the formula is too rough, and on the right, the digits run out. The best place is where the two lines cross: at k = 8 for the one-sided formula. Switch to 2: now it's between 5 and 6, and the error at the bottom is much smaller."}),

    callout("u-half", "definition", "Part 5: Half precision", r"""
Why do people calculate with float16 at all, if it only has three digits? Because it takes up *half* the memory and can be transported twice as fast, and because graphics cards calculate with it several times as fast. For a model with 70 billion numbers: 280 gigabytes in float32, 140 in 16 bits.

Neural networks forgive a lot of rounding: their gradients are noisy anyway (A6.3). The problem isn't the three digits, but the **range**:

- Everything above 65,504 becomes `inf`.
- Everything below $6 \cdot 10^{-8}$ becomes $0$. And many gradients are *that* small!

**The remedy: [[loss scaling]].** Multiply the loss by, say, 1024 before the backward pass. By the chain rule, *all* the gradients become 1024 times larger, and so land in the safe range. Afterwards, divide by 1024 in float32 again.

**Another remedy: bfloat16.** Also 16 bits, but with the same range as float32, and only 2 to 3 digits. Hardly any scaling needed. Today, it's the standard for large models."""),
    worked("u-we-scale", "Saving the small gradients", [
        ("A gradient", r"$2 \cdot 10^{-8}$. In float16: $0$. This weight never learns anything."),
        ("Multiplied by 1024", r"$2.05 \cdot 10^{-5}$. It can be represented in float16."),
        ("And back", r"In float32: $\frac{2.05 \cdot 10^{-5}}{1024} = 2 \cdot 10^{-8}$. Saved!"),
        ("In our experiment", rf"100,000 typical small gradients: without scaling, {HALF[0]}% became 0. With a scale of 1,024: {HALF[1]}%."),
        ("Too much of a good thing", rf"With a scale of $2^{{36}}$, {HALF[3]}% became `inf`. So the scale is adjusted automatically: if an `inf` appears, leave this step out and halve the scale. If everything went well for 2,000 steps, double it.")],
        "The master copy of the weights stays in float32: a weight of 1 and an update of 0.0001 would be 1 again in float16. The saffron on the rice scale!"),
    predict("u-prediction-batch", "You calculate the mean loss of 100,000 examples in float16 by adding everything up first and dividing at the end. Each loss is about 2. What comes out?", ["About 2", "0", "1.99", "inf, or a sum that stops growing long before the end"], 3,
        "From 4,096 on, the distance between two neighbouring float16 numbers is 4. Adding 2 then gives the same number again (or jumps by rounding). And if you added larger parts at once, it would become `inf` above 65,504. So sums and means are always calculated in float32, even if the network runs in 16 bits."),
    counter("u-counter", "Just use float64",
        "If I calculate everything in float64, I'm rid of all these problems.",
        "Float64 shifts the limits, but doesn't remove them. exp(1000) is inf there, too. Subtracting two equal numbers after a lossy step leaves nothing in any format. And with a condition number of 10 to the power of 17, all 16 digits are gone. Besides, deep learning in float64 is many times slower. A better formula in float32 beats a bad one in float64. That's what this chapter is about."),
    fill("u-fill", "Your turn: a calculator with three digits", [
        r"Always round to three digits after each step.",
        (r"$500 + 0.4 = \;?$", "500"),
        (r"$1.234 \to 1.23$ and $1.226 \to 1.23$. Their difference is then $\;?$", "0"),
        (r"(The true difference is $0.008$.) Now softmax: scores $50$ and $50$. After subtracting the maximum, both are $\;?$", "0"),
        (r"So each probability is $\;?$", "0.5"),
        (r"A condition number of $10^5$ in float32 (7 digits): about how many digits are left? $\;?$", "2")],
        r"$500.4$ is rounded to $500$. The cancellation has removed everything. And $\frac{e^0}{e^0 + e^0} = \frac12$."),
    compare("u-table", "Everything at a glance", ["Dangerous", "Safe", "Why?"], [
        ["log(softmax(x))", "log_softmax(x)", "0 has no logarithm"], ["product of probabilities", "sum of logarithms", "underflow"], ["E[x²] − E[x]²", "E[(x − mean)²]", "cancellation"], ["log(1 + x) for small x", "log1p(x)", "1 + x swallows x"],
        ["exp(x) − 1 for small x", "expm1(x)", "cancellation"], ["inv(A) @ b", "solve(A, b)", "additional rounding"], ["a == b", "np.isclose(a, b)", "the last digits are chance"], ["x / norm", "x / (norm + 1e-8)", "0 / 0"]]),
    pitfall("u-pitfall-eps", "To avoid dividing by 0, I add 1e-8 everywhere. It never does any harm.",
        "In float16, `1e-8` is exactly 0, because the smallest number is about 6e-8! So the protection isn't there at all, and `nan` appears precisely when you switch to half precision. In float32, `1 + 1e-8` equals 1. So the size of the protection must fit the format and the size of the numbers. And with a *root*, the epsilon belongs *inside*: `sqrt(x + eps)`, because the derivative of the root at 0 is infinite."),
    pitfall("u-pitfall-nan", "The loss is nan. So I'll lower the learning rate.",
        "Sometimes that helps, because the numbers then stay smaller. But usually it only hides the mistake for a while. First find the *first* `nan`: check each layer with `np.isfinite`, or switch on the search function of your framework (in PyTorch, `detect_anomaly`). Typical finds: a logarithm of 0, a root of 0 in the backward pass, an empty batch, a `nan` that was already in the *data*. For this last one, no learning rate helps."),
    deeper("u-deeper", "Backward stability and Kahan's trick", r"""
**Forwards or backwards?** An algorithm is called *backward stable* if its result is the *exact* solution of a slightly changed task: $(A + \Delta A)\hat x = b$ with $\lVert \Delta A \rVert \le c\,\varepsilon \lVert A \rVert$. More can't be demanded, because the input is already rounded anyway. This gives the most important formula of numerical mathematics:

$$\text{error of the result} \lesssim \text{condition number of the task} \times \text{backward error of the method}$$

The first factor belongs to the *problem*, and the second one to *you*. Gaussian elimination with pivoting, QR and SVD are backward stable (in practice). The normal equations are not: they turn $\kappa$ into $\kappa^2$.

**Kahan's trick.** When summing, you can catch the lost part. You note in a second variable what has just been swallowed, and add it to the next summand:

$$y = x_i - c, \quad t = s + y, \quad c = (t - s) - y, \quad s = t$$

On paper, $c$ is always 0. In the computer, it's exactly the rounding error! With it, the error no longer grows with $n$. (Careful: a compiler that's allowed to simplify "mathematically" cancels $c$ out. That's what the option `-ffast-math` does.) NumPy uses another way, *pairwise summation*: halves first, then together. The error then grows only with $\log n$ instead of $n$.

**How do $n$ rounding errors add up?** In the worst case, like $n \varepsilon$. If they're random with changing signs, like a random walk (A7.8): $\sqrt n\, \varepsilon$. With *stochastic rounding*, you round up or down with matching probabilities, so that the error is 0 on average. That's one of the reasons why training is possible even with 8 bits.

**The gradient of log-sum-exp** is the softmax: $\frac{\partial}{\partial x_i} \ln \sum_j e^{x_j} = p_i$. So the gradient of the cross-entropy is simply $p - y$, without any division. If you form the derivative from the separate steps instead, a $\frac{1}{p_i}$ appears in between, which explodes and is supposed to be cancelled out by a tiny $p_i$ afterwards. Combining the two isn't only more accurate for the forward pass, but above all for the backward pass."""),
    case_study(r"""**The Patriot missile, 1991.** A defence system counted time in tenths of a second. 0.1 can't be represented exactly in binary, and the clock lost about a ten-millionth per step. After 100 hours without a restart, it was off by a third of a second. An incoming missile was missed, and 28 people died. A rounding error in the seventh digit.

**Ariane 5, 1996.** The rocket's software converted a 64-bit number into a 16-bit whole number. For the old rocket, it was large enough. The new one flew faster, the number overflowed, the computer switched itself off, and 37 seconds after the start, the rocket exploded. The damage: several hundred million dollars.

**In deep learning,** it's less dramatic, but it happens every day. All frameworks have their own functions for `log_softmax`, `logsumexp` and *with logits*. Layer normalization has an epsilon under the root. Adam (C2) has one as well, and with half precision, its size suddenly matters. Anybody who builds their own loss function falls into one of these traps the first time.

**Today, it goes even further down:** language models are stored with 8 or 4 bits per number (*quantization*). That only works because people know exactly *where* precision is needed: in the sums, in the softmax, in the few very large values. That's the applied art of this chapter."""),
    summary(["Computers calculate with a limited number of digits, and round after every step.",
             "Small numbers are swallowed by large ones. So add the small ones first.",
             "Subtracting two nearly equal rounded numbers leaves only the rounding error. Rewrite the formula.",
             "Softmax and log-sum-exp: subtract the maximum first. Give the loss function raw scores.",
             "Add logarithms instead of multiplying probabilities.",
             "The condition number says how many digits the task itself costs. The normal equations square it.",
             "A numerical derivative needs a step that isn't too small: about 10⁻⁵ with the two-sided formula.",
             "In half precision, small gradients become 0. Loss scaling saves them."],
            [r"\ln \sum_j e^{x_j} = m + \ln \sum_j e^{x_j - m}", r"\text{digits lost} \approx \log_{10} \kappa", r"h \approx \sqrt[3]{\varepsilon}"]),
]

REINFORCE = ([
    trace_block("r-trace", "Softmax with huge scores", TRACE, ["e to the power of 1000 would be infinite.", "The largest score.", "Subtract it from all of them: now the largest one is 0.", "The powers are all between 0 and 1.", "Their sum is at least 1, so we never divide by 0.", "The probabilities."], [(2, "shifted"), (4, "total"), (5, "shares")]),
    runnable("r-code-floats", "Swallowed ones and negative variances", CODE_FLOATS),
    runnable("r-code-soft", "Naive against stable", CODE_SOFT),
    runnable("r-code-lib", "The way you'd do it at work: SciPy, condition numbers, gradient check", CODE_LIB, ("numpy", "scipy")),
    spot("Find the flaw", [r"The scores are $800$ and $790$. We subtract the maximum: $0$ and $-10$.", r"The powers are $1$ and $0.000045$, so the probabilities are about $0.99995$ and $0.000045$.",
        r"Now we calculate the loss for the second class as $\ln(\text{sum of } e^{x})$ minus the score, and use $\ln(e^{800} + e^{790})$ for it directly.", r"The result should be about $10$, because the right class lies 10 points behind."], 2,
        r"$e^{800}$ overflows, even in float64 (from about 709 on). The logarithm of the sum needs the same trick: $800 + \ln(1 + e^{-10}) \approx 800.00005$. Then minus $790$: about $10$, as the last line says."),
    matching("What has happened here?", [("The loss is suddenly nan, and it contains log(p)", "p was rounded to 0"), ("The variance is slightly negative", "Cancellation"), ("Weights of +3 million and −3 million for two similar columns", "Large condition number"), ("In float16, some layers no longer learn anything", "Gradients have become 0"), ("The sum stops growing, although something is still being added", "Small numbers are swallowed")],
        "Every one of these symptoms has a formula that removes it. You don't have to guess, but only to recognize the pattern."),
    cards([("What's machine epsilon?", "The distance from 1 to the next larger representable number. It gives the relative precision."), ("What's catastrophic cancellation?", "When you subtract nearly equal numbers, only the rounding errors are left."), ("What's the trick for softmax?", "Subtract the maximum of the scores first."), ("Why log-probabilities?", "Products of many small numbers become 0. Sums of logarithms don't."),
           ("Condition number 10⁶ in float32?", "About 6 of 7 digits are lost: practically nothing is left."), ("Why not use inv(A) @ b?", "solve(A, b) is faster and more accurate."), ("Best step for the two-sided difference in float64?", "About 10⁻⁵ (the cube root of epsilon)."), ("What does loss scaling do?", "It multiplies the loss, so that small gradients don't become 0 in float16, and divides again afterwards.")]),
    explain("In 3–5 sentences, explain to a friend how a variance can become negative in a computer.", "A computer only stores a limited number of digits, and rounds after each step. With the formula \"mean of the squares minus the square of the mean\", you subtract two huge, nearly equal numbers. Their leading digits cancel out, and what's left consists nearly only of rounding errors. These can also be negative. If you subtract the mean from each number first, the numbers are small before you square them, and the result is right.",
            ["Limited number of digits", "Two large, nearly equal numbers are subtracted", "Only the rounding error is left", "Subtract the mean first"]),
], practices([
    ("calculator", r"Calculate with three digits (round after each step): $f(x) = \frac{1 - \cos x}{x^2}$ for $x = 0.05$, with $\cos 0.05 = 0.99875\dots$. The right answer is about $0.5$. Then use the identity $1 - \cos x = 2 \sin^2 \frac x2$ with $\sin 0.025 = 0.0250$. What do you learn from it?",
     r"""**Directly:** $\cos 0.05 = 0.99875 \to 0.999$. $1 - 0.999 = 0.001$. $x^2 = 0.0025$. $\frac{0.001}{0.0025} = 0.4$. Wrong by 20%.

(And with $x = 0.02$: $\cos x = 0.9998 \to 1.00$, so $\frac{0}{0.0004} = 0$. Completely wrong.)

**Rewritten:** $\sin^2 0.025 = 0.000625$. Times 2: $0.00125$. Divided by $0.0025$: $0.5$. All the digits are right!

**What you learn:** the two formulas are *mathematically* identical. In the first one, the information about $x$ is hidden in the fourth digit of the cosine and is lost when rounding. In the second one, there's no subtraction, so nothing can cancel out.

In float64, the same happens at $x = 10^{-8}$: the first formula gives exactly 0, and the second one 0.5."""),
    ("calculator", r"In a language model, the scores for three words are $z = (20, 10, -5)$ in float32, and the right word is the *third* one. Calculate the loss $-\ln p_3$ with log-sum-exp. What would come out if you limited $p$ to at least $10^{-7}$ first? Why is this limit harmful for learning?",
     r"""**With log-sum-exp:** $m = 20$. $\ln(1 + e^{-10} + e^{-25}) \approx 0.000045$. So $\ln \sum = 20.00005$. Loss: $20.00005 - (-5) = 25.00$.

**With the limit:** $p_3 = e^{-25} \approx 1.4 \cdot 10^{-11}$ is raised to $10^{-7}$. Loss: $-\ln 10^{-7} = 16.1$.

**Why it's harmful:** as long as $p_3$ lies below the limit, the loss is *constant*: 16.1, whether the score is $-5$ or $-50$. The derivative of a constant is 0. So the model gets no signal at all precisely for its worst mistake, and never learns this word.

With the right formula, the gradient is $p_3 - 1 \approx -1$: a strong, clean pull upwards.

This is a mistake that causes no error message. The loss even looks *better* (16 instead of 25)."""),
    ("help", "After 3 hours of training, the loss becomes `nan`. You have the weights from ten minutes before. Describe, step by step, how you find the reason. Which five places do you check first?",
     r"""**The procedure:**

1. Load the saved state, and feed in the same batches again (with the same seed). Does it happen again? If so, you have it. If not, it may be the data order or the hardware.

2. In each step, check: are the *inputs* finite? The *outputs of each layer*? The *loss*? The *gradients*? The *weights after the step*? The first `nan` or `inf` names the culprit. (Often, an `inf` comes a few steps before the `nan`.)

3. Isolate this one operation, print its inputs, and look at the minimum and the maximum.

**The five places:**

- *The data:* a missing value, an empty text, a division by the length 0.
- *The loss:* `log(p)` instead of a function with logits.
- *Roots and norms:* `sqrt(0)` is harmless forwards, but the derivative $\frac{1}{2\sqrt 0}$ is infinite.
- *Exploding gradients:* the norm of the gradients has been growing for minutes. Remedy: gradient clipping (C2), smaller learning rate.
- *Half precision:* an attention score or a sum above 65,504. Calculate this part in float32.

**For next time:** log the norm of the gradients and the largest activation value at every step. Then you see the disaster coming twenty minutes earlier."""),
    ("help", "Two colleagues calculate the same regression. One gets weights of $(1.02, 0.98)$, and the other one $(812.4, -810.4)$. Both have nearly the same training error. How is that possible? Which weights would you trust? How do you get an honest answer?",
     r"""**How is it possible?** The two columns are nearly identical, for example with $x_2 \approx x_1$. Then the prediction is $w_1 x_1 + w_2 x_2 \approx (w_1 + w_2)\, x_1$. Only the *sum* counts, and it's $2.00$ in both cases! Along the direction $(1, -1)$, the error hardly changes at all: a flat valley. Where exactly the solution lies in it is decided by the last digits (or by one single row of data).

In numbers: the condition number of $X$ is huge.

**Which ones to trust?** Neither as an *interpretation* ("column 1 has the influence 812" is nonsense). For *predictions*, the first ones are clearly preferable: as soon as $x_1$ and $x_2$ differ a little in a new example, the second model multiplies this difference by about 800.

**An honest answer:**

- Look at `np.linalg.cond(X)` or the smallest singular values.
- Throw out one of the two columns, or replace them by sum and difference.
- Use ridge: it chooses the shortest one of all the nearly equally good solutions, here about $(1, 1)$.
- Report that the influence of the two can't be separated with these data. That's not a weakness of the calculation, but a fact about the data.

Whoever only looks at the training error will never notice the difference."""),
    ("help", "**An open problem. There's no recipe this time.** You're to switch a model whose training runs well in float32 to 16 bits, because the graphics card is too small. Afterwards, the training is unstable. Plan how you proceed. Which parts do you leave in 32 bits? How do you find out *which* calculation is causing the trouble? How do you decide at the end whether the switch was successful?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. Which format?** If the card supports bfloat16: use that. It has the same range as float32, and most of the problems disappear at once. With float16, you need loss scaling.

**2. What stays in 32 bits, from the beginning:** the master copy of the weights and the memory of the optimizer (small updates to large numbers!), all sums and means over many elements (loss, normalization layers), softmax and the loss, everything with exp, log or powers. What goes into 16 bits: the large matrix multiplications. They take up more than 90% of the time anyway.

**3. Finding the culprit.** For a fixed batch, compare each layer in 32 and 16 bits: relative error of the output. It should be around $10^{-3}$. If it jumps up at one layer, it's this one. Also record the minimum, the maximum, and the share of zeros and infs per layer: if 40% of the gradients in a layer are 0, that's underflow.

Then halving: put the first half of the layers back into 32 bits. Is it stable? So you find the place in a few attempts.

**4. Loss scaling, dynamically.** Start with $2^{16}$, halve at `inf`, double after 2,000 good steps. Watch the scale: if it falls lower and lower, somewhere an activation is growing without limit. That's a real problem of the model that was hidden in 32 bits.

**5. Epsilons.** Search for all the `1e-8` and `1e-12` in the code. In float16, they're 0.

**6. When was it successful?** Not "it runs". But: the loss curve lies within the *normal fluctuation* of the 32-bit runs. For this, you need 3 runs with different seeds in 32 bits as a comparison. In addition, the final metric per group, and not only on average. Speed and memory: was it worth it?

**7. The way back.** One switch in the configuration that sets everything to 32 bits again. You'll need it the next time something is strange, in order to rule out this cause in ten minutes.

The most important insight is in point 2: *mixed* precision doesn't mean "everything half", but "large things half, delicate things whole"."""),
]))

PRACTICE = (maths([
    (r"You calculate with three digits. What's $2000 + 3$?", "2000", 0.001, r"Keep only the top 3 significant digits after adding — check whether the small addend survives rounding."),
    (r"The softmax of $(700, 700, 700, 700)$: what's each probability?", "0.25", 0.001, r"Subtract the maximum logit before exponentiating (shift-invariance of softmax), then check the symmetry of identical inputs."),
    (r"$\ln(e^{300} + e^{300} + e^{300})$? ($\ln 3 = 1.0986$, 2 decimals)", "301.1", 0.006, r"Use the log-sum-exp trick: factor out the maximum exponent $m$ via $\ln\sum e^{x_i} = m + \ln\sum e^{x_i - m}$."),
    (r"The condition number is $10^9$. How many of the 16 digits of float64 are left, approximately?", "7", 0.001, r"A condition number of $10^k$ roughly costs $k$ decimal digits of precision."),
    (r"$A$ has the condition number $10^4$. What's the exponent of ten of the condition number of $A^\top A$?", "8", 0.001, r"Recall how forming the normal-equations matrix $A^\top A$ changes the condition number: $\kappa(A^\top A) = \kappa(A)^2$."),
    (r"The singular values of a matrix are $50, 4$ and $0.5$. What's its condition number?", "100", 0.001, r"The 2-norm condition number is the ratio of the largest singular value to the smallest: $\sigma_{\max} / \sigma_{\min}$."),
    (r"What's the sum of the logarithms (base 10) of 300 probabilities of 0.001 each?", "-900", 0.001, r"Using $\log_{10}(\prod p_i) = \sum \log_{10} p_i$, multiply the log of one probability by the number of terms."),
    (r"A model has 7 billion numbers. How many gigabytes does it need in float16? (2 bytes each, 1 GB = $10^9$ bytes)", "14", 0.001, r"Multiply the parameter count by the bytes per float16 value, then divide by $10^9$ to convert to GB."),
    (r"A gradient has the value $3 \cdot 10^{-8}$. By which power of two must you multiply it at least so that it's larger than $6 \cdot 10^{-5}$ (the normal range of float16)? Give the exponent.", "11", 0.001, r"Divide the target normal threshold by the tiny gradient to find the minimum scale factor, then pick the smallest integer $k$ with $2^k$ above it."),
]), coding([
    ("Write `log_sum_exp(x)` for a list of numbers, without NumPy. It must work for `[1000, 1001]` and for `[-1000, -1001]`.",
     "import math\n\ndef log_sum_exp(x):\n    # TODO\n    pass\n\nprint(log_sum_exp([1000, 1001, 1002]))",
     "import math\n\ndef log_sum_exp(x):\n    m = max(x)\n    return m + math.log(sum(math.exp(v - m) for v in x))\n\nprint(log_sum_exp([1000, 1001, 1002]))",
     "import math\nassert log_sum_exp([0]) is not None, 'nothing is returned yet'\nassert math.isclose(log_sum_exp([1, 2, 3]), math.log(math.exp(1) + math.exp(2) + math.exp(3)))\nassert math.isclose(log_sum_exp([1000, 1001, 1002]), 1002.4076059644)\nassert math.isclose(log_sum_exp([-1000, -1001]), -999.686738312)\nassert log_sum_exp([5]) == 5\nassert math.isclose(log_sum_exp([0, -2000]), 0, abs_tol=1e-12)",
     ["First find the maximum `m`.", "`m + log(sum(exp(v - m)))`"]),
    ("Write `roots(b, c)` for $x^2 + bx + c = 0$ with two real solutions. Return the smaller and the larger one, *without* cancellation: first calculate the solution with the larger absolute value, $x_1 = \\frac{-b - \\text{sign}(b) \\sqrt{b^2 - 4c}}{2}$, and then $x_2 = \\frac{c}{x_1}$. (For $b = 0$, take the sign as $+1$.)",
     "import math\n\ndef roots(b, c):\n    # TODO\n    pass\n\nprint(roots(-1e9, 1))",
     "import math\n\ndef roots(b, c):\n    sign = 1 if b >= 0 else -1\n    x1 = (-b - sign * math.sqrt(b * b - 4 * c)) / 2\n    x2 = c / x1\n    return min(x1, x2), max(x1, x2)\n\nprint(roots(-1e9, 1))",
     "import math\nassert roots(-3, 2) is not None, 'nothing is returned yet'\nassert roots(-3, 2) == (1, 2)\n_a, _b = roots(-1e9, 1)\nassert math.isclose(_a, 1e-9, rel_tol=1e-12), 'the small solution must have all its digits'\nassert math.isclose(_b, 1e9)\n_a, _b = roots(1e9, 1)\nassert math.isclose(_a, -1e9) and math.isclose(_b, -1e-9, rel_tol=1e-12)\nassert roots(0, -4) == (-2, 2)",
     ["The sign is chosen so that two numbers with the *same* sign are added.", "The product of the two solutions is `c`."]),
    ("Write `first_bad(steps)`: `steps` is a list of `(name, values)`, in the order in which a network calculated them. Return the name of the first step that contains a `nan` or an infinite value, or `None`.",
     "import math\n\ndef first_bad(steps):\n    # TODO\n    pass\n\nprint(first_bad([('input', [1.0, 2.0]), ('exp', [3.0, float('inf')]), ('softmax', [float('nan'), 0.0])]))",
     "import math\n\ndef first_bad(steps):\n    for name, values in steps:\n        if not all(math.isfinite(v) for v in values):\n            return name\n    return None\n\nprint(first_bad([('input', [1.0, 2.0]), ('exp', [3.0, float('inf')]), ('softmax', [float('nan'), 0.0])]))",
     "_i, _n = float('inf'), float('nan')\nassert first_bad([('a', [1.0]), ('b', [_i]), ('c', [_n])]) == 'b', 'the inf comes before the nan'\nassert first_bad([('a', [_n]), ('b', [1.0])]) == 'a', 'the data themselves can be broken'\nassert first_bad([('a', [1.0, -_i])]) == 'a'\nassert first_bad([('a', [1.0]), ('b', [])]) is None",
     ["`math.isfinite` is False for nan, inf and -inf.", "Stop at the first hit."]),
]), concepts([
    ("Two formulas are mathematically equal. Can their results differ greatly in the computer?", ["No, equal is equal", "Only if there's a programming mistake", "Yes: each rounds in other places, and a late subtraction can destroy all the digits", "Only with whole numbers"], 2, "That's the core of the chapter. Compare the two variance formulas."),
    ("Why should a loss function get the raw scores, and not the probabilities?", ["Because softmax and logarithm together can be calculated without overflow and without log(0)", "Because probabilities are always wrong", "Because it's shorter to write", "Because scores are always positive"], 0, "In one step, a log-sum-exp appears. In two steps, the probability may already have become 0."),
    ("The weights are $1$, and the updates are $10^{-4}$. Why does the training stand still in pure float16?", ["Because the learning rate is too large", "Because float16 doesn't know negative numbers", "Because $10^{-4}$ becomes 0 in float16", "Because the next number after 1 is only 1.001, so the update is swallowed"], 3, "$10^{-4}$ itself can be represented without any problem. But $1 + 10^{-4}$ is rounded back to 1. That's why the master copy stays in float32."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which statements are true? Select all.", [0, 2, 4], "Even in float64, exp(1000) is infinite. And a small residual doesn't guarantee a small error if the condition number is large.", {"options": ["In float32, 16,777,216 + 1 gives the same number again", "In float64, there's no overflow", "Subtracting the maximum doesn't change the softmax", "A smaller step h always gives a better numerical derivative", "The normal equations square the condition number"]}),
    ("numerical", "Numerical", r"What's $\ln(e^{800} + e^{800})$? ($\ln 2 = 0.69$)", "800.69", r"$800 + \ln 2$.", {"tolerance": 0.006}),
    ("true-false", "Theory", "`np.exp(x) / np.exp(x).sum()` is a safe way to calculate the softmax.", 1, "False: from about x = 710 (float64) or 89 (float32) on, it gives nan. Subtract the maximum first.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", "The largest singular value of a matrix is 200, and the smallest one is 0.02. How many decimal digits do you lose approximately when solving the system?", "4", r"$\kappa = 10{,}000 = 10^4$.", {"tolerance": 0.001}),
    ("mcq", "Intuition", "Why does adding up 10 million numbers of 0.1 in float32, one after the other, give a wrong result?", 3, "When the sum is large, each additional 0.1 is rounded noticeably, and all in the same direction for long stretches. NumPy's sum() adds in pairs and is much more accurate.", {"options": ["0.1 is negative in binary", "The sum becomes infinite", "Because of an error in the processor", "The large sum has no digits left for the small summand"]}),
    ("numerical", "Numerical", "Softmax of (500, 500, 500 + ln 2). What's the probability of the third one?", "0.5", r"Relative to 500: $1, 1, 2$. So $\frac24$.", {"tolerance": 0.001}),
    ("debugging", "Coding", "During training, the loss sometimes becomes nan. Which line is the reason?", 1, "`p` can become exactly 0. Use a log_softmax: `z - z.max() - log(sum(exp(z - z.max())))`.", {"code": "p = softmax(z)                 # stable version\nloss = -np.log(p[target])\nloss = loss.mean()",
        "options": ["The softmax", "The logarithm: a probability can be rounded to 0", "The mean", "None of them"]}),
    ("interpretation", "Practical", "A numerical gradient check gives a relative error of 0.5 for one parameter, and 0.00000001 for all the others. What does that mean?", 2, "0.5 isn't a rounding error. (A forgotten factor of 2 or a missing term gives such values.)", {"options": ["Rounding error, ignore it", "All the gradients are wrong", "The derivative for this one parameter is wrong", "The step h was too large"]}),
    ("ordering", "Practical", "The loss is nan. Order the steps.", [2, 0, 3, 1], "First reproduce, then locate, then understand, and then repair the formula, not the symptom.", {"items": ["Find the first layer with nan or inf", "Replace the formula with a stable one, and add a test", "Load the last good state, and repeat the same batches", "Look at the inputs of this operation: 0, negative, or huge?"]}),
    ("interview", "Intuition", "An interviewer asks: *\"Implement a softmax and the cross-entropy. What do you have to watch out for?\"* Write your answer, then tick the points you covered.",
     ["Subtracts the maximum before exponentiating, and explains why the result doesn't change", "Combines logarithm and softmax (log-sum-exp) instead of calculating log(p), and mentions that the gradient is simply p minus y", "Thinks about batches (the right axis, keepdims) and about precision: float16, large scores, testing with extreme values"], "Suggest a test yourself: scores of 1000 and −1000. That shows experience.", {}),
])

STARTER = '''import numpy as np


def log_sum_exp(x):
    # TODO: the logarithm of the sum of exp(x), without overflow. (x is an array with one axis.)
    pass


def softmax(x):
    # TODO: along the LAST axis, for arrays with any number of axes, without overflow
    pass


def bce_with_logits(z, y):
    # TODO: the mean of  -y * log(s) - (1 - y) * log(1 - s)  with s = sigmoid(z), but calculated directly from z:
    # max(z, 0) - z * y + log(1 + exp(-|z|))      (np.log1p helps)
    pass


def kahan_sum(values):
    # TODO: sum in float32, but catch what gets lost. For each value v:
    #   v = float32(v) - lost;   new = total + v;   lost = (new - total) - v;   total = new
    pass


def welford(values):
    # TODO: mean and variance (divided by n) in ONE pass, in float32. For each value:
    #   n += 1;   d = v - mean;   mean += d / n;   squares += d * (v - mean)       (with the NEW mean at the end)
    # Return (mean, squares / n)
    pass


def derivative(f, x):
    # TODO: two-sided difference with the step h = (third root of the machine epsilon) * max(1, |x|)
    pass


def gradient_check(f, grad, x):
    # TODO: a = grad(x), b = numerical derivatives for each component.
    # Return |a - b| / (|a| + |b|) with Euclidean lengths (0.0 if both are 0). x must stay unchanged.
    pass


def scaled_step(gradient, scale, good, patience=100):
    # TODO: multiply the gradient by the scale, and convert it to float16.
    # If something in it isn't finite: return (None, scale / 2, 0): leave out this step.
    # Otherwise good += 1, and the gradient back in float64, divided by the scale. Return (gradient, scale, good),
    # but if "good" has reached the patience, return the doubled scale and 0.
    pass


# ---- the demo ----
np.seterr(all="ignore")
rng = np.random.default_rng(0)
if log_sum_exp(np.array([1.0, 2.0])) is not None and softmax(np.array([1.0, 2.0])) is not None:
    x = np.array([1000.0, 1001, 1002])
    print("naive:", np.log(np.exp(x).sum()), " log_sum_exp:", round(log_sum_exp(x), 3), " softmax:", softmax(x).round(3))
if bce_with_logits(np.array([0.0]), np.array([1.0])) is not None:
    for z in (5.0, 40.0, 800.0):
        s = 1 / (1 + np.exp(-z))
        print(f"score {z:>5}, truth 0:  via the probability {-np.log(1 - s):.3f}   from the score {bce_with_logits(np.array([z]), np.array([0.0])):.3f}")
if kahan_sum([1.0, 2.0]) is not None:
    v = np.full(100000, 0.1, dtype=np.float32)
    naive = np.float32(0)
    for a in v:
        naive += a
    print(f"100,000 times 0.1:  one after the other {naive:.2f}   Kahan {kahan_sum(v):.2f}")
if welford([1.0, 2.0]) is not None:
    v = (rng.normal(size=20000) + 100000).astype(np.float32)
    print(f"variance (true: 1):  textbook {(v * v).mean() - v.mean() ** 2:.2f}   Welford {welford(v)[1]:.2f}")
if gradient_check(np.sum, np.ones_like, np.ones(2)) is not None:
    A = rng.normal(size=(5, 3))
    loss = lambda w: np.sum(np.logaddexp(0, A @ w))
    good = lambda w: A.T @ (1 / (1 + np.exp(-A @ w)))
    print(f"gradient check:  right {gradient_check(loss, good, np.ones(3)):.0e}   factor 2 forgotten {gradient_check(loss, lambda w: good(w) / 2, np.ones(3)):.0e}")
if scaled_step(np.array([1.0]), 1.0, 0) is not None:
    g = np.exp(rng.normal(np.log(3e-8), 2, 10000))
    scale, good_steps = 2.0 ** 40, 0
    tries = 0
    while scaled_step(g, scale, good_steps)[0] is None:
        _, scale, good_steps = scaled_step(g, scale, good_steps)
        tries += 1
    saved = scaled_step(g, scale, good_steps)[0]
    print(f"without scaling {np.mean(g.astype(np.float16) == 0):.0%} of the gradients are lost;  after {tries} halvings the scale is 2^{int(np.log2(scale))}, and {np.mean(saved == 0):.1%} are lost")
'''
M1 = """import numpy as np
_l = log_sum_exp(np.array([1000.0, 1001, 1002]))
assert _l is not None, 'log_sum_exp returns nothing yet'
assert np.isclose(_l, 1002.40760596) and np.isclose(log_sum_exp(np.array([-1000.0, -1001])), -999.68673831) and np.isclose(log_sum_exp(np.array([0.5, 1.5])), np.log(np.exp(0.5) + np.exp(1.5)))
_s = softmax(np.array([1000.0, 1001, 1002]))
assert _s is not None, 'softmax returns nothing yet'
assert np.allclose(_s, [0.09003057, 0.24472847, 0.66524096]) and np.allclose(softmax(np.array([-1000.0, -1000])), 0.5)
_x = np.random.default_rng(0).normal(size=(2, 3, 4)) * 100 + np.array([0, 2000, 0, 0])
_p = softmax(_x)
assert _p.shape == (2, 3, 4) and np.allclose(_p.sum(-1), 1) and np.allclose(_p[1, 2], softmax(_x[1, 2])), 'along the last axis'
_y = np.array([[0.0, 1], [900, 1000]])
assert np.allclose(softmax(_y)[0], [1 / (1 + np.e), np.e / (1 + np.e)]), 'each row has its own maximum'
assert np.array_equal(_y, [[0.0, 1], [900, 1000]]), 'leave the input as it is'
_b = bce_with_logits(np.array([0.0]), np.array([1.0]))
assert _b is not None, 'bce_with_logits returns nothing yet'
assert np.isclose(_b, np.log(2)) and np.isclose(bce_with_logits(np.array([800.0, -800.0]), np.array([0.0, 1.0])), 800) and bce_with_logits(np.array([800.0, -800.0]), np.array([1.0, 0.0])) < 1e-12
_z, _t = np.array([-2.0, 0.3, 1.7]), np.array([1.0, 0.0, 1.0])
_q = 1 / (1 + np.exp(-_z))
assert np.isclose(bce_with_logits(_z, _t), np.mean(-_t * np.log(_q) - (1 - _t) * np.log(1 - _q)))
assert bce_with_logits(np.array([-50.0]), np.array([0.0])) > 0, 'log1p keeps the tiny rest'"""
M2 = """import numpy as np
_v = np.full(100000, 0.1, dtype=np.float32)
_k = kahan_sum(_v)
assert _k is not None, 'kahan_sum returns nothing yet'
assert abs(float(_k) - 10000.0001490116) < 0.002, 'the sum is still losing something'
assert isinstance(_k, np.float32), 'calculate in float32, not in float64'
assert kahan_sum([16777216.0, 1, 1, 1, 1]) == 16777220
_w = welford([1.0, 2.0, 3.0, 6.0])
assert _w is not None, 'welford returns nothing yet'
assert np.isclose(_w[0], 3) and np.isclose(_w[1], 3.5), 'divide by n'
_x = (np.random.default_rng(0).normal(size=5000) + 100000).astype(np.float32)
_m, _s = welford(_x)
assert abs(float(_m) - 100000) < 0.2 and abs(float(_s) - np.var(_x.astype(np.float64))) < 0.05
assert isinstance(_s, np.float32) and welford([5.0])[1] == 0"""
M3 = """import numpy as np
_d = derivative(np.exp, 1.0)
assert _d is not None, 'derivative returns nothing yet'
assert abs(_d - np.e) < 1e-9, 'the step does not fit, or only one side is used'
assert abs(derivative(np.sin, 0.0) - 1) < 1e-9 and abs(derivative(lambda t: t * t, 1e6) / 2e6 - 1) < 1e-8, 'for large x, the step must be larger'
_f = lambda w: w[0] ** 2 * w[1] + np.sin(w[2])
_g = lambda w: np.array([2 * w[0] * w[1], w[0] ** 2, np.cos(w[2])])
_x = np.array([1.5, -2.0, 0.7])
_c = gradient_check(_f, _g, _x)
assert _c is not None, 'gradient_check returns nothing yet'
assert _c < 1e-8 and np.array_equal(_x, [1.5, -2.0, 0.7])
assert np.isclose(gradient_check(_f, lambda w: 2 * _g(w), _x), 1 / 3, atol=1e-6) and np.isclose(gradient_check(_f, lambda w: -_g(w), _x), 1, atol=1e-6)
assert gradient_check(lambda w: 0.0, lambda w: np.zeros(2), np.ones(2)) == 0
_a = scaled_step(np.array([2e-8, -4e-8]), 1024.0, 3)
assert _a is not None, 'scaled_step returns nothing yet'
assert np.allclose(_a[0], [2e-8, -4e-8], rtol=2e-3) and _a[1:] == (1024.0, 4)
assert scaled_step(np.array([2e-8]), 1.0, 0)[0][0] == 0, 'without a scale, it is lost: really go through float16'
_b = scaled_step(np.array([1.0, 100.0]), 1024.0, 50)
assert _b[0] is None and _b[1:] == (512.0, 0), '102,400 is too large for float16'
_e = scaled_step(np.array([0.5]), 8.0, 99)
assert _e[0][0] == 0.5 and _e[1:] == (16.0, 0) and scaled_step(np.array([0.5]), 8.0, 1, 2)[1:] == (16.0, 0)
assert scaled_step(np.array([np.nan]), 8.0, 5)[0] is None"""

write_chapter(MODULE, "ma-numerics", SLUG, "Numerical Stability", [
    ("floating-point number", "A number with a fixed number of digits and a movable point. After every step, the computer rounds to it."),
    ("machine epsilon", "The distance from 1 to the next larger representable number.", r"\varepsilon"),
    ("catastrophic cancellation", "When nearly equal rounded numbers are subtracted, nearly only the rounding error is left."),
    ("log-sum-exp", "The logarithm of a sum of exponentials, calculated without overflow by taking out the maximum.", r"m + \ln \sum_j e^{x_j - m}"),
    ("condition number", "How strongly a task can enlarge small errors in its input. For matrices: largest divided by smallest singular value.", r"\kappa = \tfrac{\sigma_{\max}}{\sigma_{\min}}"),
    ("loss scaling", "Multiply the loss before the backward pass, so that small gradients don't become 0 in half precision. Divide again afterwards."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, """
**A toolbox against nan.** Eight small functions that every framework has inside.

1. `log_sum_exp`, `softmax` and `bce_with_logits`: huge scores without infinity.
2. `kahan_sum` and `welford`: sums and variances that lose nothing, even in float32.
3. `derivative`, `gradient_check` and `scaled_step`: check your own derivatives, and train in half precision.

Then read the output. From which score on does the way via the probability give nonsense? How large is the difference between the two sums? And the last line: how many halvings does the scaler need until everything fits, and how many gradients does it save?""", STARTER, [
    ("Huge scores", "Softmax and loss without overflow.", M1), ("Lose nothing", "Kahan and Welford.", M2), ("Check and scale", "Gradient check and half precision.", M3)]))
