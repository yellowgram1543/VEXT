"""
Generates A7.5 "Complex Numbers: Multiplying Means Turning" (in our own words).

Run from the repo root:
    python3 scripts/content/math-for-ai/a7_5_complex.py
Check with scripts/content/verify_chapter.py.
"""
import cmath
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from chapter_kit import *  # noqa: E402,F403

import numpy as np

MODULE, SLUG = "math-for-ai", "05-complex-numbers"

# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
assert (2 + 3j) * (1 - 1j) == 5 + 1j and (5 + 1j) / (1 - 1j) == 2 + 3j and abs(3 + 4j) == 5 and 1j * (3 + 1j) == -1 + 3j
_z = (3 + 1j) * cmath.exp(1j * math.pi / 3)
assert near(_z.real, 0.634, 0.001) and near(_z.imag, 3.098, 0.001) and near(abs(_z), abs(3 + 1j), 1e-9)
assert abs((1 + 1j) ** 8 - 16) < 1e-9 and near(abs(1 + 1j), 1.414, 0.001)
assert near(1 - 0.5 + 1 / 24 - 1 / 720, 0.5403, 1e-4) and near(1 - 1 / 6 + 1 / 120, 0.8417, 1e-4) and near(math.cos(1), 0.5403, 1e-4) and near(math.sin(1), 0.8415, 1e-4)
assert abs(sum(cmath.exp(2j * math.pi * k / 3) for k in range(3))) < 1e-12
_e = np.linalg.eigvals([[0.9, -0.5], [0.5, 0.9]])
assert near(abs(_e[0]), 1.03, 0.005) and near(math.degrees(abs(cmath.phase(_e[0]))), 29.1, 0.1) and near(1.0296 ** 100, 18.5, 0.3)

# ---------------------------------------------------------------------------
# A real experiment: rotary position embeddings
# ---------------------------------------------------------------------------


def rope(x, positions, base=10000.0):
    z = x[..., 0::2] + 1j * x[..., 1::2]
    z = z * np.exp(1j * np.outer(positions, base ** (-np.arange(0, x.shape[-1], 2) / x.shape[-1])))
    out = np.empty_like(x)
    out[..., 0::2], out[..., 1::2] = z.real, z.imag
    return out


_r = np.random.default_rng(0)
word = _r.normal(size=(200, 64))
word /= np.linalg.norm(word, axis=1, keepdims=True)
ROPE = {}
for start in (0, 1000):
    ROPE[start] = [float(np.mean(np.sum(rope(word, np.full(200, start)) * rope(word, np.full(200, start + d)), axis=1))) for d in (0, 1, 5, 20, 100)]
print("same word, distance 0 1 5 20 100", np.round(ROPE[0], 3), np.round(ROPE[1000], 3))
assert np.allclose(ROPE[0], ROPE[1000]) and near(ROPE[0][0], 1, 1e-9)

TRACE = """z = (3, 1)
turn = (0, 1)
real = z[0] * turn[0] - z[1] * turn[1]
imaginary = z[0] * turn[1] + z[1] * turn[0]
result = (real, imaginary)
length_before = 3 ** 2 + 1 ** 2
length_after = real ** 2 + imaginary ** 2"""

CODE_BASICS = """import cmath
import math
a, b = 2 + 3j, 1 - 1j                                         # Python writes j instead of i
print('a + b =', a + b, '   a * b =', a * b, '   a / b =', a / b)
print('length of 3 + 4j:', abs(3 + 4j), '   mirrored:', (3 + 4j).conjugate())

z = 1 + 1j
r, angle = cmath.polar(z)
print(f'1 + i has the length {r:.3f} and the angle {math.degrees(angle):.0f} degrees')
for n in (1, 2, 4, 8):
    w = z ** n
    print(f'  to the power of {n}: {w.real:6.1f} {w.imag:+6.1f} i   length {abs(w):5.1f}, angle {math.degrees(cmath.phase(w)):6.0f}')

print('\\nEuler: e^(i pi) + 1 =', abs(cmath.exp(1j * math.pi) + 1) < 1e-15, '(so it is 0, apart from rounding)')
six = [cmath.exp(2j * math.pi * k / 6) for k in range(6)]
print('the six sixth roots of 1:', [f'{w.real:.1f}{w.imag:+.1f}i' for w in six], '  sum 0:', abs(sum(six)) < 1e-12)"""

CODE_SPIRAL = """import numpy as np
x0 = np.array([1.0, 0.0])
for name, M in (('A', [[0.9, -0.5], [0.5, 0.9]]), ('B', [[0.8, -0.5], [0.5, 0.8]]), ('C', [[0.0, -1.0], [1.0, 0.0]])):
    M = np.array(M)
    value = np.linalg.eigvals(M)[0]
    x, lengths = x0, []
    for step in range(60):
        x = M @ x
        lengths.append(np.linalg.norm(x))
    print(f'{name}: eigenvalue {value.real:.1f} {value.imag:+.1f}i, length {abs(value):.3f}, turns by {np.degrees(abs(np.angle(value))):.0f} degrees per step')
    print(f'   length after 10 steps {lengths[9]:.2f}, after 60 steps {lengths[59]:.2f}   (predicted: {abs(value) ** 60:.2f})')"""

CODE_LIB = """import numpy as np
rng = np.random.default_rng(0)

def rope(x, positions, base=10000.0):
    d = x.shape[-1]
    z = x[..., 0::2] + 1j * x[..., 1::2]                      # pairs of numbers become complex numbers
    theta = base ** (-np.arange(0, d, 2) / d)                 # fast hands and slow hands
    z = z * np.exp(1j * np.outer(positions, theta))           # turn each pair
    out = np.empty_like(x)
    out[..., 0::2], out[..., 1::2] = z.real, z.imag
    return out

Q, K = rng.normal(size=(6, 16)), rng.normal(size=(6, 16))     # 6 words with 16 numbers each
here = rope(Q, np.arange(6)) @ rope(K, np.arange(6)).T
later = rope(Q, np.arange(6) + 5000) @ rope(K, np.arange(6) + 5000).T
print('lengths unchanged:', np.allclose(np.linalg.norm(rope(Q, np.arange(6)), axis=1), np.linalg.norm(Q, axis=1)))
print('same scores 5,000 words later:', np.allclose(here, later))
print('but the order of the words matters:', not np.allclose(here, Q @ K.T))

same = np.tile(rng.normal(size=16), (50, 1))                  # 50 times the same word
s = rope(same, np.arange(50)) @ rope(same, np.arange(50)).T / (same[0] @ same[0])
print('a word compared with itself at the distance 0, 1, 2, 5, 20:', s[0, [0, 1, 2, 5, 20]].round(2))"""

UNDERSTAND = [
    story("The Two-Step Half-Turn", r"""Meena is teaching the helper to turn a large, hot paratha.

"Half a turn means that the top points to the bottom," she says. "Mathematicians would write *times minus one*."

"Easy."

"And now tell me: what movement do I have to make *twice* in order to end up with half a turn?"

The helper thinks. "A quarter turn."

"So a quarter turn times a quarter turn makes minus one."

The niece drops her pen. At school, she'd been told that *nothing* times itself can be minus one. That such a number was *imaginary*, invented, a trick for examinations.

"Auntie," she says, "you've just explained the square root of minus one with a paratha."

"I've explained how to turn it," says Meena. "What you call it is up to you." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
Complex numbers have a bad reputation, because they're introduced as a trick with a root. In reality, they're the simplest language there is for *turning* and *swinging*. You need it for waves (A7.6), and nearly every modern language model uses it to know where a word stands. Five parts:

1. **The number i:** a quarter turn. Calculating with it is easy.
2. **Length and angle:** the second way of writing the same number.
3. **Multiplying means turning and stretching.** Euler's formula.
4. **Roots of one,** and why some matrices turn.
5. **RoPE:** how a transformer reads the position of a word from an angle.

You need sine and cosine, rotations (A2.6), and eigenvalues (A3.2). A good place for a break is after part 3."""),
    callout("u-i", "definition", "Part 1: A quarter turn", r"""
Take the number line. Multiplying by $-1$ turns the point 3 to $-3$: half a turn around zero.

What is *half* of this movement? A quarter turn. It leads *off* the line, upwards. We call it $i$. Twice a quarter turn is half a turn:

$$i \cdot i = -1$$

There's nothing more to it. A **[[complex number]]** $z = a + bi$ is simply a point in the plane: $a$ to the right (the *real part*), and $b$ upwards (the *imaginary part*).

You calculate with them as usual, and replace $i^2$ with $-1$:

- **Adding:** $(2 + 3i) + (1 - i) = 3 + 2i$. Like vectors (A1.4).
- **Multiplying:** multiply out the brackets.
- **Mirroring:** $\bar z = a - bi$, the **[[conjugate]]**. The point is reflected in the horizontal axis.
- **Length:** $|z| = \sqrt{a^2 + b^2}$, by Pythagoras. And $z \bar z = |z|^2$."""),
    worked("u-we-calc", "Calculating by hand", [
        ("Multiply", r"$(2 + 3i)(1 - i) = 2 - 2i + 3i - 3i^2$."),
        ("Replace i²", r"$-3i^2 = +3$. Together: $5 + i$."),
        ("The length of 3 + 4i", r"$\sqrt{9 + 16} = 5$."),
        ("Divide", r"$\frac{5 + i}{1 - i}$: multiply above and below by the conjugate $1 + i$. Below: $(1 - i)(1 + i) = 2$. Above: $5 + 5i + i + i^2 = 4 + 6i$. Result: $2 + 3i$. The check is right!"),
        ("In Python", r"`(2 + 3j) * (1 - 1j)`. Engineers write $j$, because $i$ was already taken by the electric current.")],
        "The conjugate trick for dividing works because z times its mirror image is always an ordinary, positive number."),
    viz("u-viz-plane", "Times i: the same arrow, a quarter turn further", "geometry", {
        "gridSize": 5, "xAxisLabel": "real part", "yAxisLabel": "imaginary part",
        "vectors": [{"x": 3, "y": 1, "label": "3 + i", "color": PURPLE, "width": 3}, {"x": -1, "y": 3, "label": "times i", "color": ORANGE, "width": 3}, {"x": -3, "y": -1, "label": "times i again", "color": BLUE, "width": 3}]}),

    callout("u-polar", "definition", "Part 2: Length and angle", r"""
You can describe a point in the plane in two ways: *3 to the right and 1 up*, or *3.16 far, at an angle of 18°*. The second one is called the **[[polar form]]**:

$$z = r (\cos\varphi + i \sin\varphi), \qquad r = |z|$$

- From $a, b$ to $r, \varphi$: $r = \sqrt{a^2 + b^2}$, and the angle with `atan2(b, a)`.
- Back again: $a = r\cos\varphi$, $b = r\sin\varphi$.

Adding is easy in the first form, and multiplying in the second one. (Angles are often given in *radians*: one full turn is $2\pi$, so 90° are $\frac\pi2$.)

**A trap:** don't use `atan(b / a)`. It can't tell $1 + i$ from $-1 - i$, because $\frac11 = \frac{-1}{-1}$. `atan2` looks at both signs."""),
    callout("u-euler", "definition", "Part 3: Euler's formula", r"""
**[[Euler's formula]]** is one of the most beautiful ones in mathematics:

$$e^{i\varphi} = \cos\varphi + i\sin\varphi$$

In words: $e^{i\varphi}$ is the point on the circle with the radius 1 at the angle $\varphi$. So every complex number can be written as $z = r\, e^{i\varphi}$.

And with this, you see what **multiplying** does. By the power rule $e^a e^b = e^{a+b}$:

$$r_1 e^{i\varphi_1} \cdot r_2 e^{i\varphi_2} = r_1 r_2\; e^{i(\varphi_1 + \varphi_2)}$$

**The lengths are multiplied, and the angles are added.** Multiplying by a number of length 1 is a pure *rotation*. The 2×2 rotation matrix from A2.6 with its four entries has become a single number."""),
    worked("u-we-euler", "Why is that so?", [
        ("The Taylor series (A4.2)", r"$e^x = 1 + x + \frac{x^2}{2} + \frac{x^3}{6} + \frac{x^4}{24} + \dots$"),
        ("Put in $x = i\\varphi$".replace("$x = i\\varphi$", "an imaginary number"), r"$x = i\varphi$. The powers of $i$ go round in a circle: $i, -1, -i, 1, i, \dots$"),
        ("Without i", r"$1 - \frac{\varphi^2}{2} + \frac{\varphi^4}{24} - \dots$ That's exactly the series of the cosine!"),
        ("With i", r"$\varphi - \frac{\varphi^3}{6} + \frac{\varphi^5}{120} - \dots$ The sine."),
        ("A test with φ = 1", r"$1 - 0.5 + 0.0417 - 0.0014 = 0.5403$ and $\cos 1 = 0.5403$ ✓.")],
        "For half a turn: e to the power of i times pi is -1. Growing and turning are the same movement, only in different directions: along the arrow, or across it."),
    worked("u-we-turn", "Turning a point", [
        ("By 90°", r"$i \cdot (3 + i) = 3i + i^2 = -1 + 3i$. In the picture above, you can see it."),
        ("By 60°", r"$e^{i\pi/3} = 0.5 + 0.866i$. $(3 + i)(0.5 + 0.866i) = 1.5 - 0.866 + (2.598 + 0.5)i = 0.634 + 3.098i$."),
        ("Check the length", r"Before: $\sqrt{10} = 3.162$. After: $\sqrt{0.402 + 9.598} = 3.162$ ✓."),
        ("A high power", r"$(1 + i)^8$: the length is $\sqrt2$, and the angle 45°. To the power of 8: length $\sqrt2^{\,8} = 16$, angle $8 \cdot 45° = 360°$. So simply $16$!"),
        ("Without the polar form", r"you'd have to multiply out brackets seven times.")],
        "Rotating around another centre: subtract the centre, multiply, add the centre again."),
    viz("u-viz-circle", "Around the circle: two shadows", "function-plot", {
        "x": {"min": 0, "max": 12.57, "label": "angle (in radians; one full turn is 6.28)"}, "y": {"min": -1.2, "max": 1.2, "label": "value"},
        "params": [{"name": "a", "min": 0, "max": 12.5, "step": 0.1, "value": 1, "label": "angle now"}, {"name": "f", "min": 0.5, "max": 4, "step": 0.5, "value": 1, "label": "speed"}],
        "functions": [{"expr": "cos(f*x)", "label": "real part: cos", "color": PURPLE}, {"expr": "sin(f*x)", "label": "imaginary part: sin", "color": ORANGE}],
        "points": [{"x": "a", "y": "cos(f*a)", "label": "to the right", "color": PURPLE}, {"x": "a", "y": "sin(f*a)", "label": "upwards", "color": ORANGE}],
        "instructions": "Imagine a light that travels around a circle. Its shadow on the floor is the cosine, and its shadow on the wall is the sine. The complex number is the light itself. That's why it's easier to calculate with it than with its two shadows."}),
    quick("u-qc-angle", r"$z$ has the length 2 and the angle 40°, and $w$ has the length 3 and the angle 70°. What angle does $z \cdot w$ have, in degrees?", "110", r"The angles are added: $40 + 70 = 110$. (And the lengths are multiplied: 6.)"),

    callout("u-roots", "definition", "Part 4: The roots of one", r"""
Which numbers, to the power of 4, give 1? At school: $1$ and $-1$. In the plane, there are four: $1, i, -1, -i$. Each time a quarter turn further, and after four of them, you're back.

In general, there are exactly $n$ of these **[[roots of unity]]**:

$$\omega^k = e^{2\pi i k / n}, \qquad k = 0, 1, \dots, n - 1$$

They sit on the circle like the slices of a cake. Two facts about them carry the whole of the next chapter:

- Their **sum is 0** (for $n > 1$). The arrows pull equally strongly in all directions.
- If you multiply all of them by one of them, you only turn the cake: the same points again."""),
    viz("u-viz-roots", "The eight eighth roots of 1", "geometry", {
        "gridSize": 2, "xAxisLabel": "real part", "yAxisLabel": "imaginary part",
        "circles": [{"center": [0, 0], "radius": 1, "color": GREY}],
        "points": [{"x": round(math.cos(math.pi * k / 4), 3), "y": round(math.sin(math.pi * k / 4), 3), "color": PURPLE if k else ORANGE, "radius": 5} for k in range(8)]}),
    worked("u-we-roots", "The three third roots of 1", [
        ("The angles", r"$0°, 120°, 240°$."),
        ("The numbers", r"$1, \quad -0.5 + 0.866i, \quad -0.5 - 0.866i$."),
        ("The sum", r"$1 - 0.5 - 0.5 = 0$, and $0.866 - 0.866 = 0$ ✓."),
        ("Check one of them", r"$120° \cdot 3 = 360°$, and the length stays $1$. So its third power is 1 ✓."),
        ("Why is the sum always 0?", r"Let $S$ be the sum. If you turn the cake by one slice, it's the same cake: $\omega S = S$. As $\omega \ne 1$, only $S = 0$ remains.")],
        "If you add up a wave over complete periods, you get 0. That's the same fact in other words, and the reason why frequencies can be separated from each other."),
    callout("u-eigen", "note", "Matrices that turn", r"""
A rotation matrix changes the direction of *every* arrow. So it has no real eigenvector (A3.2). But it has *complex* eigenvalues, and they say exactly how it turns. For $\begin{bmatrix} 0.9 & -0.5 \\ 0.5 & 0.9 \end{bmatrix}$: $\lambda = 0.9 \pm 0.5i$.

- **The angle** of $\lambda$: 29°. That's how far it turns per step.
- **The length** of $\lambda$: $\sqrt{0.81 + 0.25} = 1.03$. That's how much it stretches.

If you apply it again and again, a spiral appears. $|\lambda| > 1$: outwards. $|\lambda| < 1$: inwards. $|\lambda| = 1$: a circle for ever. After 100 steps, the 3% have turned into a factor of 18!

This decides whether a recurrent network forgets or explodes (Part D), and whether an optimizer with momentum swings (A6.2)."""),
    predict("u-prediction-spiral", "A matrix has the eigenvalues $0.6 \\pm 0.8i$. What happens to an arrow that you multiply by it 1,000 times?", ["It shrinks to 0", "It grows without limit", "It becomes complex", "It goes on turning, and keeps its size"], 3,
        "$|\\lambda| = \\sqrt{0.36 + 0.64} = 1$. Per step, it turns by about 53°, without growing or shrinking. (If the matrix isn't a pure rotation, the path is an ellipse.)"),

    callout("u-rope", "definition", "Part 5: Where does a word stand?", r"""
A transformer compares words with scalar products (A7.1). But a scalar product doesn't know anything about *order*: "dog bites man" and "man bites dog" would be the same. So the position has to be put into the vectors.

**[[RoPE]]** (*rotary position embedding*, 2021) does it with a turn: the word at position $m$ is **turned by the angle $m\theta$**. To do so, you combine the numbers of the vector in pairs into complex numbers:

$$z_j \;\to\; z_j \cdot e^{i m \theta_j}$$

Now compare a word at the position $m$ with one at the position $n$. In the scalar product, only the *difference* of the angles remains:

$$\text{Re}\left(q\, e^{im\theta} \cdot \overline{k\, e^{in\theta}}\right) = \text{Re}\left(q \bar k\; e^{i(m - n)\theta}\right)$$

**So the score only depends on how far apart the two words are,** and not on whether they're at the beginning or on page 200. That's exactly what we want for language."""),
    worked("u-we-rope", "A small example", [
        ("The setting", r"One pair of numbers per word, turned by $\theta = 30°$ per position. Both words are $1$ (the arrow to the right)."),
        ("Positions 5 and 3", r"Angles $150°$ and $90°$. Difference $60°$. Score: $\cos 60° = 0.5$."),
        ("Positions 105 and 103", r"Angles $3150°$ and $3090°$. Difference: $60°$ again. Score $0.5$. The same!"),
        ("Positions 5 and 5", r"Difference $0$. Score $1$: as if nothing had been turned."),
        ("The length", r"stays the same with every rotation. So the meaning of the word isn't made louder or quieter.")],
        "But with a single angle, distance 12 would look exactly like distance 0 (a full turn). That's why there are many angles, as with the hands of a clock."),
    callout("u-hands", "note", "Fast hands and slow hands", r"""
A clock with only a second hand can't distinguish 3 o'clock from 4 o'clock. So RoPE uses a different speed for each pair of numbers:

$$\theta_j = 10000^{-2j/d}$$

The first pair turns by one radian per word (after about 6 words, it has gone round once), and the last ones nearly don't move at all: they need tens of thousands of words for one turn. The fast hands see the *exact* distance, and the slow ones the *rough* one."""),
    compare("u-table-rope", "A word compared with itself: mean score of 200 random words with 64 numbers", ["Distance", "0", "1", "5", "20", "100"], [[f"at position {p:,}"] + [f"{v:.2f}" for v in ROPE[p]] for p in (0, 1000)]),
    worked("u-we-table", "What the table shows", [
        ("Both rows are the same", r"Only the distance counts. Exactly as calculated."),
        ("The further away, the smaller", rf"From ${ROPE[0][1]:.2f}$ for the neighbour to ${ROPE[0][4]:.2f}$ at the distance 100: nearness is built in, without having been learned."),
        ("But not 0", r"The slow hands have hardly moved. So far-away words remain visible."),
        ("No additional parameters", r"RoPE doesn't learn anything. It's pure geometry.")],
        "If you want to give a model longer texts than in training, you slow down all the hands. That's the core of many 'long context' methods."),
    counter("u-counter", "Imaginary means not real",
        "Complex numbers don't exist in reality. They're only a trick, and in the end, you throw away the imaginary part.",
        "Minus three apples don't exist, either, and yet negative numbers are useful for debts and temperatures. Complex numbers describe things with TWO properties that belong together: strength and phase, length and angle. The imaginary part isn't rubbish. If you throw it away in the middle of a calculation, you lose the phase, so you no longer know where in its swing the wave is. In quantum physics, nature itself even seems to calculate with them."),
    fill("u-fill", "Your turn: calculate and turn", [
        r"$z = 1 + 2i$, $w = 3 - i$.",
        (r"The real part of $z \cdot w$ is $\;?$", "5"),
        (r"Its imaginary part is $\;?$", "5"),
        r"$u$ has the length 2 and the angle 30°.",
        (r"The length of $u^3$ is $\;?$", "8"),
        (r"The angle of $u^3$ is $\;?$ degrees", "90"),
        r"RoPE with $\theta = 20°$, two equal words at the positions 7 and 4.",
        (r"Their score is $\cos \;?$ degrees", "60")],
        r"$3 - i + 6i - 2i^2 = 5 + 5i$. $2^3 = 8$, $3 \cdot 30° = 90°$, so $u^3 = 8i$. And $3 \cdot 20° = 60°$."),
    compare("u-table", "Everything at a glance", ["Operation", "In the plane", "Python"], [
        ["z + w", "put arrows one after the other", "z + w"], ["times a number of length 1", "turn", "z * cmath.exp(1j * angle)"], ["times any number", "turn and stretch", "z * w"], ["conjugate", "reflect in the horizontal axis", "z.conjugate()"], ["length", "distance from 0", "abs(z)"], ["angle", "direction, from −180° to 180°", "cmath.phase(z)"]]),
    pitfall("u-pitfall-conj", "The scalar product of two complex vectors is $\\sum z_j w_j$, as always.",
        "Then the \"length squared\" of $(1, i)$ would be $1 + i^2 = 0$! One side has to be conjugated: $\\sum z_j \\bar w_j$. In NumPy: `np.vdot(w, z)` conjugates its *first* argument, and `@` doesn't conjugate anything. The transpose of a complex matrix also needs this: `A.conj().T`. Without the conjugation, RoPE wouldn't give the *difference* of the positions, but their sum."),
    pitfall("u-pitfall-degree", "`np.exp(1j * 90)` turns by 90 degrees.",
        "All mathematical functions expect *radians*: `np.exp(1j * np.pi / 2)`, or `np.exp(1j * np.radians(90))`. With 90, it turns by 90 radians: a good 14 full turns, and lands at 117°. There's no error message. A quick test: `np.exp(1j * angle)` for a quarter turn must be practically `1j`."),
    deeper("u-deeper", "Complex numbers as matrices, quaternions, and complex derivatives", r"""
**They were matrices all along.** Assign the matrix $\begin{bmatrix} a & -b \\ b & a \end{bmatrix}$ to the number $a + bi$. Then adding and multiplying give exactly the same results. $i$ is the quarter turn $\begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix}$, and its square is really $-I$. The determinant is $|z|^2$, and the transpose is the conjugate. So there's nothing mysterious about it: it's the smallest set of matrices that contains rotations and scalings. And because plane rotations can be done in any order, multiplication is commutative.

**In space, it's no longer that simple.** Rotations in three dimensions don't commute (try it with a book). There, you need four numbers, the *quaternions* $a + bi + cj + dk$ with $i^2 = j^2 = k^2 = ijk = -1$. Every game engine and every phone uses them for its orientation. For the same reason, RoPE for pictures doesn't simply use rotations in space, but separate pairs for height and width.

**Derivatives.** For a *real* loss $L(z)$ with complex weights, you use the *Wirtinger derivative* $\frac{\partial L}{\partial \bar z} = \frac12 \left(\frac{\partial L}{\partial a} + i \frac{\partial L}{\partial b}\right)$. The steepest descent goes along $-\frac{\partial L}{\partial \bar z}$, *with* the conjugate. This is how PyTorch differentiates complex tensors.

**The complex step trick.** For a real, smooth function: $f'(x) \approx \frac{\text{Im}\, f(x + ih)}{h}$. There's no subtraction, so no cancellation (A7.2)! You can choose $h = 10^{-100}$, and get all 16 digits. $f$ only has to be programmed in such a way that it accepts complex numbers.

**Every polynomial has its roots.** In the complex numbers, every polynomial of degree $n$ has exactly $n$ zeros (counted with multiplicity). That's the *fundamental theorem of algebra*, and the reason why every matrix has eigenvalues, even if they're complex. Symmetric real matrices are the happy exception: theirs are always real."""),
    case_study(r"""**RoPE is everywhere.** Llama, Mistral, Qwen, Gemma and many other language models encode positions with rotations. In Meta's published Llama code, there's a function with the name `precompute_freqs_cis`. *cis* stands for "cos + i sin". You now understand every single line of it.

**Electricity.** An alternating voltage of 50 hertz is a turning complex number. Since the 1890s (Charles Steinmetz), engineers have replaced difficult differential equations with ordinary multiplication in this way. Without it, there'd be no power grid as we know it.

**Radio, WLAN and mobile phones** put several bits at once into one complex number: its length *and* its angle. With 256 different points in the plane (*QAM-256*), it's 8 bits per symbol. If you switch on your router, it's calculating with complex numbers, billions of times per second.

**Medical images.** A magnetic resonance scanner measures complex numbers. For a picture, usually only the length is shown. But in the angle, there's information about flowing blood and about temperature. Networks that reconstruct such images calculate with complex weights, or with two channels for real and imaginary part."""),
    summary(["i is a quarter turn. Two of them are half a turn: i² = −1.",
             "A complex number is a point in the plane, with a real part and an imaginary part, or with a length and an angle.",
             "When multiplying, the lengths are multiplied, and the angles are added.",
             "e to the power of iφ is the point on the circle at the angle φ.",
             "The n roots of unity divide the circle evenly, and their sum is 0.",
             "Complex eigenvalues mean turning: the angle says how far, and the length whether it grows.",
             "RoPE turns each word by an angle that belongs to its position. The score then only depends on the distance."],
            [r"i^2 = -1", r"e^{i\varphi} = \cos\varphi + i\sin\varphi", r"r_1 e^{i\alpha} \cdot r_2 e^{i\beta} = r_1 r_2\, e^{i(\alpha + \beta)}"]),
]

REINFORCE = ([
    trace_block("r-trace", "A quarter turn, calculated with ordinary numbers", TRACE, ["The point 3 + i.", "The number i: 0 to the right, 1 upwards.", "Real part: a·c − b·d.", "Imaginary part: a·d + b·c.", "The new point: −1 + 3i.", "The length squared before.", "And after: the same. It was a pure rotation."], [(2, "real"), (3, "imaginary"), (6, "length_after")]),
    runnable("r-code-basics", "Calculating, powers, roots of one", CODE_BASICS),
    runnable("r-code-spiral", "Matrices that turn", CODE_SPIRAL),
    runnable("r-code-lib", "The way you'd do it at work: RoPE", CODE_LIB),
    spot("Find the flaw", [r"$z = 2 e^{i \cdot 50°}$ and $w = 3 e^{i \cdot 20°}$.", r"$z \cdot w$ has the length $6$ and the angle $70°$.",
        r"$z + w$ has the length $5$ and the angle $70°$, too.", r"$z / w$ has the length $\frac23$ and the angle $30°$."], 2,
        r"Adding doesn't work with lengths and angles! For this, you need the first form: $z + w \approx (1.29 + 1.53i) + (2.82 + 1.03i) = 4.11 + 2.56i$, so a length of about $4.84$ and an angle of about $32°$. The sum of the lengths is only reached if both point in the same direction."),
    matching("What does this multiplication do?", [("times i", "A quarter turn to the left"), ("times −1", "Half a turn"), ("times 2", "Twice as long, without turning"), ("times 0.5 + 0.866i", "Turn by 60 degrees"), ("times 1 + i", "Turn by 45 degrees, and stretch by 1.41")],
        "Always ask for the length and the angle of the number that you're multiplying by."),
    cards([("What's i, geometrically?", "A quarter turn to the left."), ("What happens to angles when multiplying?", "They're added. (And the lengths are multiplied.)"), ("What's the conjugate of 3 − 2i?", "3 + 2i: the reflection in the horizontal axis."), ("What does e^(iφ) stand for?", "The point on the unit circle at the angle φ."),
           ("Sum of the n roots of unity (n > 1)?", "0."), ("An eigenvalue has a length below 1 and an angle. What does the path look like?", "A spiral inwards."), ("What does RoPE do with a word at position m?", "It turns its pairs of numbers by the angle m times θ."), ("Why does RoPE need many different speeds?", "With a single one, everything would repeat after a full turn, like a clock with only a second hand.")]),
    explain("In 3–5 sentences, explain to a friend how a language model can read the distance of two words from angles.", "Each word is a list of numbers, and you can regard pairs of these numbers as arrows. Before two words are compared, each arrow is turned, and the further back the word stands, the further it's turned. If you compare two words, only the difference between the two rotations matters. So two words that are three places apart always have the same difference, no matter where in the text they are. There are fast and slow arrows, as with a clock, so that near and far distances can be told apart.",
            ["Numbers of the vector as arrows", "Turn by an angle that depends on the position", "Only the difference of the angles counts", "Several speeds, like the hands of a clock"]),
], practices([
    ("calculator", r"$z = -1 + i\sqrt3$. (a) Write it in polar form. (b) Calculate $z^3$ and $z^6$. (c) Find a number $w$ with $w^2 = z$. Is there a second one? (d) What would `atan(b / a)` give as the angle, and why is that wrong?",
     r"""**(a)** $|z| = \sqrt{1 + 3} = 2$. The point lies on the upper left. Angle: $120°$. So $z = 2 e^{i \cdot 120°}$.

**(b)** $z^3$: length $8$, angle $360°$: $z^3 = 8$. And $z^6 = 64$.

**(c)** Half the angle, and the root of the length: $w = \sqrt2\, e^{i \cdot 60°} = 0.707 + 1.225i$. Check: $w^2$ has the length 2 and the angle $120°$ ✓.

The second one: $-w$, so angle $240°$. Its square has the angle $480° = 120° + 360°$ ✓. Every number (except 0) has exactly two square roots, opposite each other.

**(d)** $\arctan(-\sqrt3) = -60°$. That's the angle of $1 - i\sqrt3$, the opposite point. The quotient $\frac{b}{a}$ is the same for both, and so the information about which side you're on is lost. That's why there's `atan2(b, a)`."""),
    ("calculator", r"The matrix $M = \begin{bmatrix} 0.6 & -0.6 \\ 0.6 & 0.6 \end{bmatrix}$ is applied again and again to the point $(1, 0)$. Which complex number does it correspond to? Where does the point land after 8 steps? After how many steps is it closer than $0.01$ to the origin?",
     r"""**The number:** $\lambda = 0.6 + 0.6i$. Length: $0.6\sqrt2 = 0.8485$. Angle: $45°$.

**After 8 steps:** angle $360°$, so exactly to the right again. Length: $0.8485^8 = (0.72)^4 = 0.2687$. The point: $(0.269, 0)$.

(Without complex numbers, you'd have had to carry out eight matrix multiplications.)

**Closer than 0.01:** $0.8485^n < 0.01$, so $n > \frac{\ln 0.01}{\ln 0.8485} = \frac{-4.605}{-0.1643} = 28.03$. After **29** steps.

The angle after 29 steps: $29 \cdot 45° = 1305° = 3 \cdot 360° + 225°$: at the lower left."""),
    ("help", "A colleague builds RoPE himself, but writes `z_q * z_k` instead of `z_q * conj(z_k)` for the scores. The model trains, but it's strange: it behaves differently at the beginning of a text than at the end. Explain why. What test would have found the mistake at once?",
     r"""**What he calculates:** $q\, e^{im\theta} \cdot k\, e^{in\theta} = qk\; e^{i(m + n)\theta}$. The angles are *added*, instead of subtracted.

So the score depends on the **sum** of the positions: words 3 and 5 look like words 1 and 7 (the same sum 8), but quite different from words 103 and 105 (sum 208). The model has to learn anew for each place in the text what "two words further on" means. Hence the strange behaviour at the beginning and at the end.

In addition, even without any rotation, $qk$ isn't the scalar product: $\text{Re}(qk) = q_1 k_1 - q_2 k_2$, with a minus sign. So the similarity is wrong as well.

**The test:** two lines. Calculate the scores for the positions $0 \dots 5$, and for $1000 \dots 1005$. They must be *equal*:

`np.allclose(scores(Q, K, 0), scores(Q, K, 1000))`

And a second one: with all positions 0, the scores must be the ordinary scalar products $QK^\top$.

Such tests check a *property* instead of a number. You don't have to know the right result in order to write them. That's the best kind of test for mathematical code."""),
    ("help", "Your language model was trained with texts of up to 4,000 words, and uses RoPE with the base 10,000. Now somebody wants to give it texts with 16,000 words, and the quality collapses. Why, although RoPE only knows distances? What could you try, without training again from the beginning?",
     r"""**Why it collapses:** the *distances* between two words are now up to 16,000. The model has never seen differences of angles that belong to 4,000 to 16,000. For the fast hands, that's no problem: they've gone round many times anyway, and all their angles are familiar. But the *slow* ones only covered a small part of their circle in training. Now they point in directions in which they've never pointed. What follows is unpredictable.

**What you can try:**

1. **Squeeze the positions** (*position interpolation*): divide all the positions by 4. Word 16,000 then has the angle of word 4,000. All angles are familiar again. The price: neighbouring words are now only a quarter as far apart, and the fast hands get blurred. With a short additional training, it works well.

2. **Only slow down the slow hands:** choose a larger base than 10,000, so that the fast hands stay nearly as they were, and the slow ones become slower. This is what *NTK-aware scaling* and *YaRN* do.

3. **Avoid the problem:** search for the relevant sections of the text beforehand (B3.7), and give the model only those. Often the best solution, and a cheaper one: attention costs grow with the square of the length.

**And measure honestly:** not only "does it still write fluently?", but: hide a fact at different places in the long text, and ask for it. Models often find the beginning and the end, and miss the middle."""),
    ("help", "**An open problem. There's no recipe this time.** Think up a position encoding for something that isn't a text: (a) pixels in a picture, (b) times of day and weekdays, (c) atoms in a molecule. For each, answer: which kind of distance matters? What must NOT change the result? How would you build it with rotations, or why not?",
     r"""There isn't only one right answer. A good solution contains thoughts like these:

**The general question** is: which movement should make no difference (*invariance*)? For text, it's shifting. This choice then leads to the construction almost by itself.

**(a) Pixels.** Two distances: horizontal and vertical. Shifting the whole picture shouldn't change anything. Construction: divide the pairs of numbers into two halves. One half is turned by $x\theta_j$, and the other one by $y\theta_j$. Then the score depends only on $(\Delta x, \Delta y)$. That's called 2D-RoPE, and it's really used.

A weakness: diagonal distances are only seen indirectly. One could let some of the pairs turn with $x + y$ and $x - y$.

**(b) Times of day.** Here, it's *cyclic*: 23:30 and 0:30 are close to each other! Rotations are perfect for this: one full turn per 24 hours. So $e^{2\pi i h / 24}$, and a second hand with one turn per week. And now $\theta$ is *not* chosen freely, but must divide exactly a whole circle. In addition, a few faster ones (twice, three times per day), so that sharp peaks at midday can be described. (That's exactly the Fourier features from the next chapter.) In contrast to text, the *absolute* time matters, too: 3 at night is different from 3 in the afternoon. So give it as a feature as well, and not only the difference.

**(c) Atoms.** They have three coordinates, and neither shifting *nor turning* the molecule may change its energy. 3D-RoPE along $x, y, z$ would be invariant to shifting, but not to rotation: if you turn the molecule, the scores change. So it's wrong here!

Better: use only the *distances* $|r_i - r_j|$ between pairs of atoms (and angles between triples). These don't change under any movement. Distances alone can't tell a molecule from its mirror image, though, which can be a matter of life and death in medicine. So you additionally need a quantity with a sign, such as a triple product.

**The lesson:** first write down what must *not* matter. Then choose the mathematics that guarantees exactly that. If you build it in, the model doesn't have to learn it from millions of examples."""),
]))

PRACTICE = (maths([
    (r"The real part of $(4 + i)(2 - 3i)$?", "11", 0.001, r"Expand $(a + bi)(c + di) = (ac - bd) + (ad + bc)i$ using $i^2 = -1$ and take only the real part."),
    (r"The length of $5 - 12i$?", "13", 0.001, r"The modulus (length) of $a + bi$ is $\sqrt{a^2 + b^2}$."),
    (r"$(2 + i)(2 - i)$?", "5", 0.001, r"Multiplying a complex number by its conjugate gives its squared modulus: $z \bar{z} = |z|^2 = a^2 + b^2$."),
    (r"What's $i^{10}$? (a real number)", "-1", 0.001, r"Powers of $i$ repeat every 4 steps ($i^4 = 1$): take the exponent modulo 4."),
    (r"The angle of $-3i$ in degrees, between $-180$ and $180$?", "-90", 0.001, r"Locate the point on the complex plane (negative imaginary axis) and measure its angle from the positive real axis."),
    (r"$z$ has the length $2$ and the angle $15°$. What's the angle of $z^6$ in degrees?", "90", 0.001, r"By De Moivre's rule, raising $z$ to the $n$-th power multiplies its angle by $n$."),
    (r"The eigenvalues of a matrix are $0.3 \pm 0.4i$. By which factor does an arrow shrink per step (in the long run)?", "0.5", 0.001, r"For complex conjugate eigenvalues $\lambda = a \pm bi$, the per-step scaling factor is the modulus $|\lambda| = \sqrt{a^2 + b^2}$."),
    (r"What's the sum of all ten tenth roots of unity?", "0", 0.001, r"The $n$-th roots of unity are spaced evenly around the unit circle — think about the symmetry of their vector sum."),
    (r"RoPE with one pair and $\theta = 45°$. Two identical words with the length 1 at the positions 9 and 5. What's their score?", "-1", 0.001, r"RoPE rotates each token by $m\theta$, so the dot product of two identical unit vectors depends only on their relative offset: $\cos\big((m - n)\theta\big)$."),
]), coding([
    ("Write `multiply(a, b)` for complex numbers as pairs `(real, imaginary)`, without Python's complex numbers.",
     "def multiply(a, b):\n    # TODO\n    pass\n\nprint(multiply((2, 3), (1, -1)))",
     "def multiply(a, b):\n    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])\n\nprint(multiply((2, 3), (1, -1)))",
     "assert multiply((2, 3), (1, -1)) is not None, 'nothing is returned yet'\nassert multiply((2, 3), (1, -1)) == (5, 1)\nassert multiply((0, 1), (0, 1)) == (-1, 0), 'i times i'\nassert multiply((3, 4), (3, -4)) == (25, 0)\nassert multiply((5, 0), (2, 7)) == (10, 35)",
     ["Multiply out (a + bi)(c + di), and replace i² with −1.", "Real part: ac − bd. Imaginary part: ad + bc."]),
    ("Write `turn(x, y, degrees, cx=0, cy=0)`: turn the point `(x, y)` around the centre `(cx, cy)`. Use complex numbers. Return a pair, rounded to 3 decimals.",
     "import cmath, math\n\ndef turn(x, y, degrees, cx=0, cy=0):\n    # TODO\n    pass\n\nprint(turn(3, 1, 90))",
     "import cmath, math\n\ndef turn(x, y, degrees, cx=0, cy=0):\n    centre = complex(cx, cy)\n    z = (complex(x, y) - centre) * cmath.exp(1j * math.radians(degrees)) + centre\n    return (round(z.real, 3), round(z.imag, 3))\n\nprint(turn(3, 1, 90))",
     "assert turn(3, 1, 90) is not None, 'nothing is returned yet'\nassert turn(3, 1, 90) == (-1, 3)\nassert turn(3, 1, 60) == (0.634, 3.098)\nassert turn(2, 1, 180, 1, 1) == (0, 1), 'around another centre'\nassert turn(5, 5, 360) == (5, 5)\nassert turn(1, 0, -90) == (0, -1), 'negative angles turn to the right'",
     ["Subtract the centre, multiply, add the centre.", "`math.radians` turns degrees into radians."]),
    ("Write `score(q, k, m, n, theta)`: RoPE for a single pair. `q` and `k` are complex numbers at the positions `m` and `n`, and `theta` is the angle per position in radians. Return the real part of (turned q) times (conjugate of the turned k), rounded to 6 decimals.",
     "import cmath, math\n\ndef score(q, k, m, n, theta):\n    # TODO\n    pass\n\nprint(score(1, 1, 5, 3, math.radians(30)))",
     "import cmath, math\n\ndef score(q, k, m, n, theta):\n    a = q * cmath.exp(1j * m * theta)\n    b = k * cmath.exp(1j * n * theta)\n    return round((a * b.conjugate()).real, 6)\n\nprint(score(1, 1, 5, 3, math.radians(30)))",
     "import math\n_t = math.radians(30)\nassert score(1, 1, 5, 3, _t) is not None, 'nothing is returned yet'\nassert score(1, 1, 5, 3, _t) == 0.5\nassert score(1, 1, 105, 103, _t) == 0.5, 'only the distance may count'\nassert score(2 + 1j, 1 - 3j, 4, 4, 0.7) == -1, 'at the same position: the ordinary scalar product 2 * 1 + 1 * (-3)'\nassert score(1j, 1, 1, 0, math.pi / 2) == -1",
     ["Turning means: times `cmath.exp(1j * position * theta)`.", "`b.conjugate()` turns the sum of the angles into a difference."]),
]), concepts([
    ("Why is multiplication in polar form so easy?", ["Because you can leave out the imaginary part", "Because the angles disappear", "Because the lengths are multiplied and the angles are added", "Because only whole numbers appear"], 2, "That's a consequence of the power rule for $e^{i\\varphi}$."),
    ("A matrix has the eigenvalues $1.1 \\pm 0.2i$. What does the path of a point look like if you apply it again and again?", ["A spiral outwards", "A spiral inwards", "A circle", "A straight line to the origin"], 0, "$|\\lambda| = \\sqrt{1.21 + 0.04} \\approx 1.12 > 1$: it grows, and it turns at the same time."),
    ("What's the greatest advantage of RoPE compared with adding a position number to the vector?", ["It makes the vectors longer", "It needs a lot of additional parameters", "It only works for short texts", "The comparison of two words depends only on their distance, and the length of the vectors stays the same"], 3, "Rotations preserve lengths, and in the scalar product, only the difference of the angles is left."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which statements are true? Select all.", [0, 2, 4], "The lengths are multiplied, not added. And a real matrix can very well have complex eigenvalues: every rotation does.", {"options": ["Multiplying by i is a quarter turn", "When multiplying, the lengths are added", "z times its conjugate is the length squared", "Real matrices always have real eigenvalues", "e to the power of iπ is −1"]}),
    ("numerical", "Numerical", r"The imaginary part of $(1 + 2i)(3 + 4i)$?", "10", r"$1 \cdot 4 + 2 \cdot 3 = 10$.", {"tolerance": 0.001}),
    ("true-false", "Theory", "To rotate by 90 degrees in Python, you write `z * cmath.exp(90j)`.", 1, "False: the function expects radians: `cmath.exp(1j * math.pi / 2)`.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", "z has the length 3 and the angle 100°, and w has the length 2 and the angle 50°. What's the angle of z / w, in degrees?", "50", "When dividing, the angles are subtracted.", {"tolerance": 0.001}),
    ("mcq", "Intuition", "Why does RoPE use many different speeds of rotation?", 3, "The fast ones measure small distances exactly, and the slow ones distinguish large distances.", {"options": ["Because complex numbers come in pairs", "To make the vectors longer", "Because the words have different meanings", "Because a single one would repeat after a full turn"]}),
    ("numerical", "Numerical", r"The eigenvalue is $0.8 + 0.6i$. What's its length?", "1", r"$\sqrt{0.64 + 0.36} = 1$: a pure rotation.", {"tolerance": 0.001}),
    ("debugging", "Coding", "This function should give the length squared of a complex vector. For [1, 1j], it returns 0. Why?", 1, "`np.sum(z * z.conj()).real`, or `np.vdot(z, z).real`.", {"code": "def length_squared(z):\n    return np.sum(z * z)",
        "options": ["`np.sum` can't handle complex numbers", "One factor must be conjugated", "The root is missing", "1j must be written as i"]}),
    ("interpretation", "Practical", "A recurrent model multiplies its state by a matrix at each step. The largest eigenvalue has the length 1.05. What do you expect after 500 steps?", 2, r"$1.05^{500} \approx 4 \cdot 10^{10}$. The angle only decides whether it swings while exploding.", {"options": ["The state stays about the same", "The state goes to 0", "The state explodes", "Nothing, because eigenvalues don't matter for this"]}),
    ("ordering", "Practical", "Order the steps for calculating $z^{20}$ by hand.", [2, 0, 3, 1], "Multiplying twenty times isn't necessary.", {"items": ["Raise the length to the power of 20", "Convert back to a + bi with cosine and sine", "Convert z to length and angle", "Multiply the angle by 20, and take away full turns"]}),
    ("interview", "Intuition", "An interviewer asks: *\"How does a transformer know the order of the words? Explain RoPE.\"* Write your answer, then tick the points you covered.",
     ["Without position information, attention ignores the order, because scalar products don't contain any position", "RoPE turns pairs of numbers of queries and keys by an angle proportional to the position, with different speeds for each pair", "In the scalar product, only the difference of the positions remains. Lengths stay the same, there are no additional parameters, and longer texts are possible by rescaling"], "Draw two arrows, and show that turning both by the same angle doesn't change anything.", {}),
])

STARTER = '''import math
import numpy as np


# ---- part 1: without Python's complex numbers, as pairs (real part, imaginary part) ----
def multiply(a, b):
    # TODO
    pass


def divide(a, b):
    # TODO: multiply above and below by the conjugate of b
    pass


def to_polar(z):
    # TODO: (length, angle in radians between -pi and pi)
    pass


def power(z, n):
    # TODO: z to the power of n via the polar form
    pass


# ---- from here on, you may use complex numbers (1j) ----
def rotate(points, angle, centre=(0.0, 0.0)):
    # TODO: points has one row (x, y) per point. Turn all of them by the angle (radians) around the centre.
    # Return an array with the same shape.
    pass


def roots_of_unity(n):
    # TODO: the n numbers with z ** n = 1, starting with 1, then going round to the left
    pass


def behaviour(M, tolerance=1e-9):
    # TODO: apply M again and again: what happens? Return (kind, turns):
    # kind = "grows", "shrinks" or "stays", depending on the largest length of an eigenvalue (compare with 1),
    # turns = True if an eigenvalue has an imaginary part
    pass


def frequencies(d, base=10000.0):
    # TODO: d / 2 speeds: base ** (-2 * j / d) for j = 0, 1, ..., d / 2 - 1
    pass


def rope(x, positions, base=10000.0):
    # TODO: x has the shape (words, d). The columns 0 and 1 form the first complex number, 2 and 3 the second one, and so on.
    # Turn number j of each word by (position of the word) * (speed j). Return real numbers with the shape of x.
    pass


def scores(queries, keys, start=0):
    # TODO: the words are at the positions start, start + 1, ... Turn both, and return all the scalar products:
    # shape (number of queries, number of keys)
    pass


# ---- the demo ----
if multiply((1, 0), (1, 0)) is not None and divide((1, 0), (1, 0)) is not None and power((1, 0), 2) is not None:
    print("(2 + 3i)(1 - i) =", multiply((2, 3), (1, -1)), "  divided again:", divide((5, 1), (1, -1)), "  (1 + i)^8 =", tuple(round(v, 6) for v in power((1, 1), 8)))
if rotate([[1, 0]], 0) is not None:
    house = [[0, 0], [2, 0], [2, 2], [1, 3], [0, 2]]
    print("a house, turned by 90 degrees around its middle:", rotate(house, np.pi / 2, (1, 1)).round(2).tolist())
if roots_of_unity(3) is not None:
    print("roots of unity:", roots_of_unity(4).round(3), "  sum of 12 of them:", abs(roots_of_unity(12).sum()).round(9))
if behaviour([[1, 0], [0, 1]]) is not None:
    for M in ([[0.9, -0.5], [0.5, 0.9]], [[0.8, -0.5], [0.5, 0.8]], [[0, -1], [1, 0]], [[0.5, 0], [0, 0.9]]):
        print(f"{str(M):<28}", behaviour(M))
rng = np.random.default_rng(0)
Q, K = rng.normal(size=(5, 32)), rng.normal(size=(5, 32))
if frequencies(4) is not None and rope(Q, np.arange(5)) is not None and scores(Q, K) is not None:
    print("a full turn takes", (2 * np.pi / frequencies(32))[[0, 4, 8, 15]].astype(int).tolist(), "words for the pairs 0, 4, 8 and 15")
    print("the same scores 7,000 words later:", np.allclose(scores(Q, K), scores(Q, K, 7000)))
    word = np.tile(rng.normal(size=32), (60, 1))
    s = scores(word, word)[0] / (word[0] @ word[0])
    print("a word compared with itself, distance 0, 1, 3, 10, 50:", s[[0, 1, 3, 10, 50]].round(2))
'''
M1 = """import math
_m = multiply((2, 3), (1, -1))
assert _m is not None, 'multiply returns nothing yet'
assert tuple(_m) == (5, 1) and tuple(multiply((0, 1), (0, 1))) == (-1, 0)
_d = divide((5, 1), (1, -1))
assert _d is not None, 'divide returns nothing yet'
assert math.isclose(_d[0], 2) and math.isclose(_d[1], 3) and math.isclose(divide((1, 0), (0, 2))[1], -0.5)
_p = to_polar((-1, -1))
assert _p is not None, 'to_polar returns nothing yet'
assert math.isclose(_p[0], math.sqrt(2)) and math.isclose(_p[1], -3 * math.pi / 4), 'watch both signs: atan2'
assert math.isclose(to_polar((0, 2))[1], math.pi / 2)
_w = power((1, 1), 8)
assert _w is not None, 'power returns nothing yet'
assert math.isclose(_w[0], 16) and abs(_w[1]) < 1e-9
_v = power((2, -1), 3)
assert math.isclose(_v[0], 2) and math.isclose(_v[1], -11) and math.isclose(power((0, 2), -1)[1], -0.5)"""
M2 = """import numpy as np
_r = rotate([[3, 1], [0, 2]], np.pi / 2)
assert _r is not None, 'rotate returns nothing yet'
assert np.allclose(_r, [[-1, 3], [-2, 0]]) and np.allclose(rotate([[2, 1], [1, 1]], np.pi, (1, 1)), [[0, 1], [1, 1]]) and np.allclose(rotate([[1, 0]], -np.pi / 2), [[0, -1]])
assert not np.iscomplexobj(_r), 'return real coordinates'
_u = roots_of_unity(8)
assert _u is not None, 'roots_of_unity returns nothing yet'
assert len(_u) == 8 and np.allclose(_u ** 8, 1) and np.isclose(_u[0], 1) and np.isclose(_u[2], 1j) and np.allclose(np.abs(_u), 1) and len(set(np.round(_u, 6))) == 8
_b = behaviour([[0.9, -0.5], [0.5, 0.9]])
assert _b is not None, 'behaviour returns nothing yet'
assert tuple(_b) == ('grows', True) and tuple(behaviour([[0.8, -0.5], [0.5, 0.8]])) == ('shrinks', True), 'the length of the eigenvalue decides, not its real part'
assert tuple(behaviour([[0, -1], [1, 0]])) == ('stays', True) and tuple(behaviour([[0.5, 0], [0, 0.9]])) == ('shrinks', False) and tuple(behaviour([[-2, 0], [0, 0.1]])) == ('grows', False)"""
M3 = """import numpy as np
_f = frequencies(8)
assert _f is not None, 'frequencies returns nothing yet'
assert np.allclose(_f, [1, 0.1, 0.01, 0.001]) and np.allclose(frequencies(4, 100), [1, 0.1])
_g = np.random.default_rng(0)
_x, _k = _g.normal(size=(5, 8)), _g.normal(size=(4, 8))
_t = rope(_x, np.array([0, 1, 2, 3, 40]))
assert _t is not None, 'rope returns nothing yet'
assert _t.shape == (5, 8) and np.allclose(_t[0], _x[0]) and not np.iscomplexobj(_t), 'at position 0, nothing is turned'
assert np.allclose(np.linalg.norm(_t, axis=1), np.linalg.norm(_x, axis=1)), 'rotations keep the length'
assert np.allclose(rope(np.array([[1.0, 0, 0, 1]]), np.array([3])), [[np.cos(3), np.sin(3), -np.sin(0.03), np.cos(0.03)]]), 'pairs: columns 0 and 1, then 2 and 3'
_s = scores(_x, _k)
assert _s is not None, 'scores returns nothing yet'
assert _s.shape == (5, 4) and np.allclose(_s, scores(_x, _k, 5000)), 'only the distance may count'
assert np.allclose(np.diag(_s), np.sum(_x[:4] * _k, axis=1)), 'the same position: the ordinary scalar product'
assert not np.allclose(_s, _x @ _k.T), 'and yet the order matters'
_z = (_x[3, 0::2] + 1j * _x[3, 1::2]) * np.conj(_k[1, 0::2] + 1j * _k[1, 1::2]) * np.exp(1j * 2 * _f)
assert np.isclose(_s[3, 1], _z.sum().real)"""

write_chapter(MODULE, "ma-complex", SLUG, "Complex Numbers", [
    ("complex number", "A point in the plane, written as a + bi. The number i is a quarter turn.", r"i^2 = -1"),
    ("conjugate", "The mirror image in the horizontal axis: a − bi.", r"\bar z"),
    ("polar form", "Length and angle instead of real and imaginary part.", r"z = r\,e^{i\varphi}"),
    ("Euler's formula", "Connects powers with rotations: e to the power of iφ is the point on the unit circle at the angle φ.", r"e^{i\varphi} = \cos\varphi + i\sin\varphi"),
    ("roots of unity", "The n points that divide the unit circle evenly. Each of them to the power of n is 1.", r"e^{2\pi i k / n}"),
    ("RoPE", "Rotary position embedding: each word vector is turned by an angle that belongs to its position."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, """
**From the quarter turn to the language model.** You begin with ordinary pairs of numbers, and end with a building block of current language models.

1. `multiply`, `divide`, `to_polar` and `power`: complex numbers without any help from Python.
2. `rotate`, `roots_of_unity` and `behaviour`: turning shapes, dividing circles, and seeing what a matrix does in the long run.
3. `frequencies`, `rope` and `scores`: positions as angles.

Then read the output. How many words does the slowest hand need for one turn? Why is it so important that the scores stay the same 7,000 words later? And replace the base 10,000 with 10: what happens to the scores at the distance 50?""", STARTER, [
    ("Calculate", "Pairs, polar form, powers.", M1), ("Turn", "Shapes, roots, spirals.", M2), ("Positions as angles", "RoPE.", M3)]))
