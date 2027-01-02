"""
Generates A7.6 "The Fourier Transform: Finding the Rhythms" (in our own words).

Run from the repo root:
    python3 scripts/content/math-for-ai/a7_6_fourier.py
Check with scripts/content/verify_chapter.py.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from chapter_kit import *  # noqa: E402,F403

import numpy as np

MODULE, SLUG = "math-for-ai", "06-fourier-transform"

# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
F = np.fft.fft
assert np.allclose(F([5, 1, 5, 1]), [12, 0, 8, 0]) and np.allclose(F([1, 2, 3, 4]), [10, -2 + 2j, -2, -2 - 2j])
assert np.allclose(F([1, 3]), [4, -2]) and np.allclose(F([2, 4]), [6, -2]) and np.allclose(F([3, 1, -1, 1]), [4, 4, 0, 4])
assert np.allclose(np.convolve([1, 2], [3, 4]), [3, 10, 8]) and np.allclose(np.fft.ifft(F([1, 2]) * F([3, 4])).real, [11, 10])
assert np.allclose(np.cos(2 * np.pi * 9 * np.arange(30) / 10), np.cos(2 * np.pi * np.arange(30) / 10))
assert 1024 ** 2 == 1048576 and 1024 * 10 == 10240 and near(1e6 ** 2 / (1e6 * 20), 50000, 1)

# ---------------------------------------------------------------------------
# Real experiments
# ---------------------------------------------------------------------------
r = np.random.default_rng(0)
t = np.arange(364)
CUPS = 100 + 20 * np.cos(2 * np.pi * t / 7) + 10 * np.sin(2 * np.pi * t / 28) + 8 * r.normal(size=364)
SPEC = 2 * np.abs(F(CUPS - CUPS.mean()))[:183] / 364
_top = np.argsort(-SPEC)[:3]
TOP = [[f"{k}", f"{364 / k:.1f} days", f"{SPEC[k]:.1f}"] for k in _top]
print("top", TOP, "median", np.median(SPEC).round(2))
assert _top[:2].tolist() == [52, 13] and SPEC[_top[2]] < 2.5
BARS = [round(float(SPEC[k]), 1) for k in range(1, 61)]

n = 100
LEAK = []
for name, p, w in (("10 waves", 10, np.ones(n)), ("9.5 waves", 9.5, np.ones(n)), ("9.5 waves, with a window", 9.5, 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n))):
    s = 2 * np.abs(np.fft.rfft(w * np.cos(2 * np.pi * np.arange(n) * p / n))) / w.sum()
    LEAK.append([name] + [f"{s[k]:.2f}" for k in (4, 8, 9, 10, 11, 15)])
print(*LEAK, sep="\n")

x = np.linspace(0, 1, 200)
y = np.sign(np.sin(2 * np.pi * 5 * x))
FEAT = []
for K in (0, 2, 5, 20):
    P = np.column_stack([np.ones(200), x] + [f(2 * np.pi * k * x) for k in range(1, K + 1) for f in (np.sin, np.cos)])
    FEAT.append(f"{1 - np.var(y - P @ np.linalg.lstsq(P, y, rcond=None)[0]) / np.var(y):.2f}")
print("features", FEAT)

TRACE = """x = [5, 1, 5, 1]
turns = [1, -1, 1, -1]
parts = [a * b for a, b in zip(x, turns)]
found = sum(parts)
mean = sum(x) / 4
strength = found / 4"""

CODE_FIND = """import numpy as np
rng = np.random.default_rng(0)
t = np.arange(364)                                            # one year at the stall
cups = 100 + 20 * np.cos(2 * np.pi * t / 7) + 10 * np.sin(2 * np.pi * t / 28) + 8 * rng.normal(size=364)

def dft(x):                                                   # compare the signal with every possible rhythm
    n = len(x)
    k, t = np.arange(n)[:, None], np.arange(n)
    return (x * np.exp(-2j * np.pi * k * t / n)).sum(axis=1)

X = dft(cups - cups.mean())
print('the same as NumPy:', np.allclose(X, np.fft.fft(cups - cups.mean())))
strength = 2 * np.abs(X[:183]) / 364
for k in np.argsort(-strength)[:4]:
    print(f'{k:>4} waves per year: one every {364 / k:5.1f} days, strength {strength[k]:5.1f}')

keep = np.zeros(364, complex)                                 # throw away everything except the two rhythms
for k in (13, 52):
    keep[k], keep[-k] = X[k], X[-k]
clean = np.fft.ifft(keep).real + cups.mean()
truth = 100 + 20 * np.cos(2 * np.pi * t / 7) + 10 * np.sin(2 * np.pi * t / 28)
print(f'typical error before cleaning {np.abs(cups - truth).mean():.1f}, afterwards {np.abs(clean - truth).mean():.1f} cups')"""

CODE_FFT = """import numpy as np
import time

def fft(x):                                                   # length: a power of two
    n = len(x)
    if n == 1:
        return x
    even, odd = fft(x[0::2]), fft(x[1::2])                    # two half-sized problems
    turned = np.exp(-2j * np.pi * np.arange(n // 2) / n) * odd
    return np.concatenate([even + turned, even - turned])     # each of them is used twice

rng = np.random.default_rng(0)
x = rng.normal(size=1024).astype(complex)
print('the same as NumPy:', np.allclose(fft(x), np.fft.fft(x)))
print('  length   direct (n * n)   fast (n * log n)')
for n in (16, 1024, 1048576):
    print(f'{n:>8,} {n * n:>16,} {int(n * np.log2(n)):>16,}')

k = np.arange(1024)
start = time.perf_counter(); direct = np.exp(-2j * np.pi * np.outer(k, k) / 1024) @ x; a = time.perf_counter() - start
start = time.perf_counter(); fast = np.fft.fft(x); b = time.perf_counter() - start
print('at length 1,024, NumPy\\'s FFT is more than 20 times faster than the direct way:', a > 20 * b)"""

CODE_LIB = """import numpy as np
from scipy import signal
rng = np.random.default_rng(0)
rate = 200                                                    # 200 measurements per second
t = np.arange(0, 10, 1 / rate)
x = np.sin(2 * np.pi * 7 * t) + 0.5 * np.sin(2 * np.pi * 23.4 * t) + rng.normal(size=len(t))       # a shaking machine

f, power = signal.welch(x, rate, nperseg=512)                 # spectrum from many overlapping pieces, with a window
peaks = f[signal.find_peaks(power, height=5 * np.median(power))[0]]
print('peaks at', peaks.round(1), 'hertz (true: 7 and 23.4)')

low = signal.sosfiltfilt(signal.butter(4, 15, fs=rate, output='sos'), x)      # let everything below 15 hertz through
print(f'similarity with the slow wave: before {np.corrcoef(x, np.sin(2 * np.pi * 7 * t))[0, 1]:.2f}, after the filter {np.corrcoef(low, np.sin(2 * np.pi * 7 * t))[0, 1]:.2f}')

a, b = rng.normal(size=3000), rng.normal(size=500)
print('convolution via FFT gives the same:', np.allclose(signal.fftconvolve(a, b), np.convolve(a, b)))

# Fourier features: teach a straight line to be sharp
u = np.linspace(0, 1, 200)
sharp = np.sign(np.sin(2 * np.pi * 5 * u))
for K in (0, 2, 5, 20):
    P = np.column_stack([np.ones(200), u] + [g(2 * np.pi * k * u) for k in range(1, K + 1) for g in (np.sin, np.cos)])
    fit = P @ np.linalg.lstsq(P, sharp, rcond=None)[0]
    print(f'linear regression with {K:>2} waves as features: R2 = {1 - np.var(sharp - fit) / np.var(sharp):.2f}')"""

UNDERSTAND = [
    story("The Ear and the Recipe", r"""It's early morning. From the street, a jumble of sounds drifts into the stall.

"What do you hear?" asks Meena.

"Noise," says the helper.

"Listen. The deep hum is the generator behind the bank. The *tock, tock* is Ramesh's press. And the high singing is a scooter with a worn belt."

The helper closes his eyes. "How do you do that? It's only *one* sound that arrives at your ear."

"In the same way that I taste a curry. Somebody puts it in front of me, and I tell them: three parts cumin, one part coriander, a trace of cinnamon."

The niece has been sitting for days in front of a curve with a year's worth of sales. It only jumps up and down. "Auntie," she says, "if I give you a *curve*: can you tell me what it's been mixed from?"

"I can't. But two hundred years ago, there was a Frenchman who could." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
Every curve can be mixed from simple waves: a bit of a slow one, a lot of a fast one. The Fourier transform finds the recipe. With it, you discover hidden rhythms, clean up noisy data, compress pictures, and give a neural network sharp eyes. Five parts:

1. **Waves as ingredients:** and how to measure how much of each is in it.
2. **The DFT by hand.**
3. **The FFT:** the same thing, a thousand times faster.
4. **Two traps:** measuring too rarely, and cutting off in the middle.
5. **What it's good for:** filters, convolution, Fourier features.

You need complex numbers and roots of unity (A7.5), and scalar products (A2.2). A good place for a break is after part 3."""),
    callout("u-waves", "definition", "Part 1: Waves as ingredients", r"""
A wave has three properties:

- **[[Frequency]]:** how often does it swing? *52 times per year* is once per week.
- **[[Amplitude]]:** how strongly? *20 cups up and down.*
- **Phase:** when does it begin? Is Monday the peak, or Thursday?

Joseph Fourier claimed in 1807: *every* signal is a sum of such waves. Nobody believed him at first, because how can you build a sharp corner out of smooth waves? But you can, if you take enough of them.

**How do you find out how much of a wave is in a signal?** With the oldest tool in this course: the *scalar product*. Lay the signal next to a test wave, multiply point by point, and add up:

- They swing together: plus times plus, minus times minus. A large sum.
- They have nothing to do with each other: sometimes plus, sometimes minus. Nearly 0."""),
    viz("u-viz-mix", "Mix a signal from three waves", "function-plot", {
        "x": {"min": 0, "max": 28, "label": "day"}, "y": {"min": -35, "max": 35, "label": "cups above or below the mean"},
        "params": [{"name": "a", "min": 0, "max": 20, "step": 1, "value": 10, "label": "slow (every 28 days)"}, {"name": "b", "min": 0, "max": 20, "step": 1, "value": 12, "label": "weekly (every 7 days)"}, {"name": "c", "min": 0, "max": 10, "step": 1, "value": 3, "label": "fast (every 2.3 days)"}],
        "functions": [{"expr": "a*sin(2*pi*x/28)+b*cos(2*pi*x/7)+c*sin(2*pi*x*3/7)", "label": "the mixture", "color": PURPLE}, {"expr": "a*sin(2*pi*x/28)", "label": "only the slow one", "color": ORANGE, "dashed": True}],
        "instructions": "Mix something, and then imagine that somebody only shows you the purple curve. Could you read off the three numbers? That's exactly what the Fourier transform does."}),
    callout("u-dft", "definition", "Part 2: The recipe finder", r"""
A signal has $n$ values $x_0, \dots, x_{n-1}$. The **[[DFT]]** (*discrete Fourier transform*) compares it with $n$ test waves. Number $k$ goes round the circle exactly $k$ times:

$$X_k = \sum_{t=0}^{n-1} x_t \; e^{-2\pi i\, k t / n}$$

You can imagine it like this: **wind the signal around a circle**, with $k$ turns, and look where the centre of gravity is. If the signal has a rhythm with exactly $k$ swings, all its peaks land on the same side, and the centre of gravity moves far away from the middle. Otherwise, everything balances out (the sum of the roots of unity is 0!).

**Reading the result:**

- $X_0$ is simply the sum. Divided by $n$: the mean.
- $\frac{2 |X_k|}{n}$ is the *amplitude* of the wave with $k$ swings.
- The angle of $X_k$ is its *phase*.
- For real signals, the second half is the mirror image of the first one: $X_{n-k} = \overline{X_k}$. So you only look at $k \le \frac n2$.

**Backwards**, it works in the same way, with a plus in the exponent, and divided by $n$. Nothing is lost!"""),
    worked("u-we-dft", "Four values by hand", [
        ("The signal", r"Four days: $5, 1, 5, 1$. For $n = 4$, the test waves go in quarter turns: $1, -i, -1, i$."),
        ("k = 0 (doesn't swing)", r"$5 + 1 + 5 + 1 = 12$. Mean: $\frac{12}{4} = 3$."),
        ("k = 1 (one turn in 4 days)", r"$5 \cdot 1 + 1 \cdot (-i) + 5 \cdot (-1) + 1 \cdot i = 0$. This rhythm isn't in it."),
        ("k = 2 (back and forth every day)", r"$5 \cdot 1 + 1 \cdot (-1) + 5 \cdot 1 + 1 \cdot (-1) = 8$. Found! Divided by 4: $2$."),
        ("The recipe", r"*3, plus 2 back and forth*: $3 + 2, \; 3 - 2, \; 3 + 2, \; 3 - 2$ = $5, 1, 5, 1$ ✓.")],
        "For the fastest wave (k = n/2) and for k = 0, you divide by n, and for all the others by n/2: they have a mirror image that shares the work with them."),
    worked("u-we-dft2", "And now with complex numbers", [
        ("The signal", r"$1, 2, 3, 4$."),
        ("k = 0", r"$10$."),
        ("k = 1", r"$1 + 2(-i) + 3(-1) + 4(i) = -2 + 2i$."),
        ("k = 2", r"$1 - 2 + 3 - 4 = -2$."),
        ("k = 3", r"$1 + 2i - 3 - 4i = -2 - 2i$: the mirror image of $k = 1$ ✓.")],
        "Only sums and quarter turns were needed. With n = 8, there are eighth turns, and so on: the roots of unity from A7.5."),
    viz("u-viz-spec", "One year at the stall, as a spectrum: strength of each rhythm", "distribution", {"labels": [str(k) if k in (13, 26, 39, 52) or k == 1 else "" for k in range(1, 61)], "values": BARS, "xAxisLabel": "swings per year", "yAxisLabel": "cups"}),
    worked("u-we-spec", "Reading the picture", [
        ("The data", r"364 days, invented: a weekly rhythm with 20 cups, one of 28 days with 10 cups, and noise with a spread of 8. In the curve itself, you can hardly see anything."),
        ("The highest peak", rf"At {TOP[0][0]} swings per year: one every {TOP[0][1]}. Strength {TOP[0][2]}. That's the week!"),
        ("The second one", rf"At {TOP[1][0]}: one every {TOP[1][1]}. Strength {TOP[1][2]}. (Salary day?)"),
        ("Everything else", rf"The third-largest one has only {TOP[2][2]}. That's noise: it's spread evenly over *all* frequencies, and so it's low everywhere."),
        ("The lesson", r"A rhythm gathers all its strength in one place. The noise doesn't. That's why the ear hears the generator in the middle of the street noise.")],
        "Such a picture is called a spectrum. For time series (B7.3), it's the second look, right after the autocorrelation."),
    quick("u-qc-period", "You have 120 days of data. The spectrum has a peak at k = 8. How many days does one swing last?", "15", r"8 swings in 120 days: $\frac{120}{8} = 15$ days."),

    callout("u-fft", "definition", "Part 3: The FFT", r"""
The DFT needs $n$ multiplications for each of the $n$ test waves: $n^2$. For one minute of music (2.6 million values), that's 7,000 billion. Hopeless.

The **[[FFT]]** (*fast Fourier transform*) gives *exactly the same* result with about $n \log_2 n$ steps. The idea: separate the values with an even and an odd number.

$$X_k = \underbrace{E_k}_{\text{DFT of the even ones}} + \; e^{-2\pi i k / n} \cdot \underbrace{O_k}_{\text{DFT of the odd ones}}$$

And for the second half, you get the result as a gift, because the wave is exactly half a turn further there: only the sign changes.

$$X_{k + n/2} = E_k - e^{-2\pi i k / n} \cdot O_k$$

So a problem of size $n$ becomes two of size $\frac n2$. These again become two each. After $\log_2 n$ rounds, only single numbers are left."""),
    worked("u-we-fft", "The same four values, quickly", [
        ("Divide", r"$1, 2, 3, 4$. Even positions: $1, 3$. Odd ones: $2, 4$."),
        ("Two small DFTs", r"Of $(1, 3)$: sum $4$, difference $-2$. Of $(2, 4)$: $6$ and $-2$."),
        ("k = 0", r"$4 + 1 \cdot 6 = 10$. And as a gift $k = 2$: $4 - 6 = -2$."),
        ("k = 1", r"The turning factor is $-i$: $-2 + (-i)(-2) = -2 + 2i$. As a gift $k = 3$: $-2 - 2i$."),
        ("Compare", r"$10, \; -2 + 2i, \; -2, \; -2 - 2i$. Exactly as before.")],
        "With 1,024 values, there are 10,240 steps instead of a million, and with a million values, it's 50,000 times faster."),
    counter("u-counter", "The FFT is an approximation",
        "The FFT is faster because it calculates less precisely.",
        "No, it calculates exactly the same sum. It only avoids calculating the same intermediate results again and again. In practice, it's even MORE accurate than the direct way, because fewer rounding errors add up (A7.2). It was already found by Gauss in 1805, forgotten, and discovered again by Cooley and Tukey in 1965. It's regularly counted among the most important algorithms of all: without it, there'd be no mobile phones, no MP3 and no magnetic resonance scanner."),

    callout("u-alias", "warning", "Part 4, trap one: measuring too rarely", r"""
In films, the wheels of a carriage sometimes turn *backwards*. The camera only takes 24 pictures per second. If the wheel turns nearly a full circle between two pictures, it looks as if it had gone a little bit back.

The same thing happens to every signal: with 10 measurements per second, a wave with 9 swings per second gives *exactly the same* numbers as one with 1 swing! This is called **[[aliasing]]**: the fast wave appears under a false name.

**The rule (Nyquist, Shannon):** you must measure more than *twice* as often as the fastest swing contained in the signal. For music up to 20,000 hertz: 44,100 measurements per second. That's the reason for this strange number on CDs.

Afterwards, nothing can be repaired. So filter out fast waves *before* measuring. The same goes for making pictures smaller: first blur, then leave out pixels."""),
    viz("u-viz-alias", "Two waves, the same measurements", "function-plot", {
        "x": {"min": 0, "max": 2, "label": "seconds (measured at 0, 0.1, 0.2, ...)"}, "y": {"min": -1.2, "max": 1.2, "label": "value"},
        "params": [{"name": "f", "min": 1, "max": 19, "step": 1, "value": 9, "label": "true frequency"}, {"name": "m", "min": 0, "max": 20, "step": 1, "value": 3, "label": "measurement number"}],
        "functions": [{"expr": "cos(2*pi*f*x)", "label": "what really happens", "color": GREY}, {"expr": "cos(2*pi*(f-10*round(f/10))*x)", "label": "what you believe you see", "color": PURPLE}],
        "points": [{"x": "m/10", "y": "cos(2*pi*f*m/10)", "label": "measurement", "color": ORANGE}],
        "instructions": "Go through the measurements with the second slider: the orange point always lies on BOTH curves. With 10 measurements per second, nobody can tell them apart. Set the true frequency to 4: now both curves are the same, because 4 is less than half of 10."}),
    callout("u-leak", "warning", "Trap two: cutting off in the middle", r"""
The DFT assumes that your section repeats itself for ever. If a wave fits into it a *whole* number of times, that's true. If it fits 9.5 times, there's a jump at the seam. For the DFT, this jump is part of the signal, and it needs *many* frequencies to describe it. The strength of one wave leaks out into its neighbours: **[[spectral leakage]]**.

**What helps:**

- Choose the section so that known rhythms fit in exactly. *364 days instead of 365*: that's 52 whole weeks.
- Or multiply by a **window** first: a gentle hill that goes to 0 at both ends. Then there's no jump any more."""),
    compare("u-table-leak", "One single wave with strength 1 in 100 values. What does the spectrum show?", ["Signal", "k = 4", "8", "9", "10", "11", "15"], LEAK),
    worked("u-we-leak", "Reading the table", [
        ("10 whole waves", r"Everything at $k = 10$, and nothing anywhere else. Perfect."),
        ("9.5 waves", rf"The strength is divided between 9 and 10 ({LEAK[1][3]} and {LEAK[1][4]}), and even at $k = 15$, there's still {LEAK[1][6]}. A weak true rhythm there would be covered up."),
        ("With a window", rf"The peak becomes a bit wider, but far away, it's quiet: {LEAK[2][6]} at $k = 15$."),
        ("The exchange", r"A window makes the peaks *wider* and the surroundings *cleaner*. If you want to separate two rhythms that lie close together, you need above all a *longer* measurement."),
        ("The rule", r"The distance between two neighbouring frequencies is $\frac{1}{\text{duration of the measurement}}$. Nobody can see a yearly rhythm in three months.")],
        "Short in time means blurred in frequency, and the other way round. In quantum physics, the same mathematical fact is called the uncertainty principle."),

    callout("u-filter", "definition", "Part 5: Filters and convolution", r"""
**Cleaning:** calculate the spectrum, set everything unwanted to 0, and transform back. If you throw away the fast waves, you smooth. If you throw away the slow ones, only the edges are left. If you throw away the *weak* ones, you compress: JPEG and MP3 do essentially this.

**The [[convolution theorem]]:** a convolution slides a small pattern over a signal and calculates a scalar product at each place. (It's the C in CNN, the later part on computer vision.) For long patterns, that's expensive. But:

$$\text{convolution in time} \; = \; \text{ordinary multiplication in frequency}$$

So: transform both, multiply point by point, transform back. $n \log n$ instead of $n^2$.

This also explains what a convolution *does*: it turns each frequency louder or quieter, like the controls of a mixing desk."""),
    worked("u-we-conv", "Multiplying polynomials", [
        ("The task", r"$(1 + 2x)(3 + 4x) = 3 + 10x + 8x^2$. The coefficients are a convolution: $(1, 2) * (3, 4) = (3, 10, 8)$."),
        ("With the FFT, too short", r"Both transformed with length 2: $(3, -1)$ and $(7, -1)$. Product: $(21, 1)$. Back: $(11, 10)$. Wrong!"),
        ("What has happened?", r"$11 = 3 + 8$. The result has 3 numbers, but there are only 2 places. The last one has *wrapped around* to the beginning, because the DFT thinks in circles."),
        ("The remedy", r"Fill up with zeros to at least $2 + 2 - 1 = 3$ places (better 4, a power of two)."),
        ("Now", r"$(1, 2, 0, 0)$ and $(3, 4, 0, 0)$ give $(3, 10, 8, 0)$ ✓.")],
        "Large whole numbers are multiplied in the same way: the digits are the coefficients. That's how computers calculate pi to trillions of digits."),
    callout("u-features", "definition", "Fourier features: sharp eyes for networks", r"""
Neural networks have a weakness: they learn *slow* changes easily, and fast ones only with difficulty (*spectral bias*). If you give a network the coordinates $(x, y)$ of a pixel, and ask for the colour, you get a blurred picture.

The remedy: don't give it the number $x$, but waves of it:

$$x \; \to \; \bigl(\sin 2\pi x, \cos 2\pi x, \sin 4\pi x, \cos 4\pi x, \sin 8\pi x, \dots\bigr)$$

These **[[Fourier features]]** are the reason why NeRF can create sharp 3D scenes from photos, and the positions in the *first* transformer (2017) were encoded in exactly this way. RoPE (A7.5) is their successor.

For ordinary data, too, it's gold: the time of day as $\left(\sin\frac{2\pi h}{24}, \cos\frac{2\pi h}{24}\right)$. Then 23:30 is close to 0:30."""),
    compare("u-table-feat", "Linear regression on a sharp square wave with 5 periods", ["Waves as features", "none", "2", "5", "20"], [["share explained (R²)"] + FEAT]),
    predict("u-prediction-feat", "Look at the table: with 2 waves, hardly anything is explained, and with 5, suddenly most of it. Why does the jump come exactly there?", ["Because 5 is an odd number", "Because linear regression needs at least 10 columns", "Because the signal repeats 5 times, and only the 5th wave has this rhythm", "Pure chance"], 2,
        "The base wave of the signal is $k = 5$. Everything slower than that doesn't help. With 20, the 15th is added (three times as fast), which makes the edges sharper. A square wave consists of the odd multiples: 5, 15, 25, ..."),
    fill("u-fill", "Your turn: find the recipe", [
        r"The signal: $3, 1, -1, 1$.",
        (r"$X_0 = \;?$", "4"),
        (r"So the mean is $\;?$", "1"),
        (r"$X_1 = 3 - 1 \cdot i - (-1) + 1 \cdot i = \;?$", "4"),
        (r"The amplitude of the wave with one swing: $\frac{2 \cdot 4}{4} = \;?$", "2"),
        (r"$X_2 = 3 - 1 - 1 - 1 = \;?$", "0")],
        r"The recipe: $1 + 2\cos\frac{2\pi t}{4}$, so $1 + 2, \; 1 + 0, \; 1 - 2, \; 1 + 0$ = $3, 1, -1, 1$ ✓."),
    compare("u-table", "Everything at a glance", ["Concept", "In words", "In NumPy"], [
        ["DFT / FFT", "how much of each wave is in it?", "np.fft.rfft(x)"], ["Frequencies", "which wave belongs to which place?", "np.fft.rfftfreq(n, d)"], ["Back again", "mix the recipe", "np.fft.irfft(X, n)"], ["Aliasing", "fast waves under a false name", "measure more than twice as fast"], ["Leakage", "a wave is cut off in the middle", "np.hanning(n)"], ["Convolution", "slide and multiply", "scipy.signal.fftconvolve"]]),
    pitfall("u-pitfall-mean", "The spectrum has one gigantic peak at k = 0, and nothing else. So there's no rhythm.",
        "$X_0$ is the *sum* of all the values. With 100 cups per day, it covers everything else on the picture. So always subtract the mean first. A *trend* also has to go: a rising line looks like a jump at the seam to the DFT, and fills up all the low frequencies. (Subtract a fitted line, or look at the differences, B7.3.)"),
    pitfall("u-pitfall-freq", "The peak is at position 40 of the FFT output, so the machine vibrates with 40 hertz.",
        "The position is *swings per section*, not per second. If the section lasts 5 seconds, it's $\\frac{40}{5} = 8$ hertz. In general: frequency $= k \\cdot \\frac{\\text{rate}}{n}$. Let `np.fft.rfftfreq(n, 1 / rate)` do the calculation for you, and label the axis of every spectrum with a unit."),
    deeper("u-deeper", "A change of basis, and waves in networks", r"""
**It's only a change of basis.** The DFT is a matrix: $X = Fx$ with $F_{kt} = \omega^{kt}$, $\omega = e^{-2\pi i/n}$. Its rows are orthogonal to each other (the sum of the roots of unity!), so $F^{-1} = \frac1n \bar F^\top$. Up to the factor, it's a *rotation* of the space (A2.6). That's why the energy is preserved: $\sum |x_t|^2 = \frac1n \sum |X_k|^2$ (*Parseval*). Nothing is lost, only looked at from another direction.

**Why these waves in particular?** Shifting a signal by one step is a linear map $S$. Its eigenvectors are exactly the Fourier waves: if you shift a wave, you get the same wave, multiplied by a number ($\omega^k$). Every convolution is a polynomial in $S$, so it has the same eigenvectors. That's the entire convolution theorem: *in the basis of the eigenvectors, a matrix becomes diagonal* (A3.4). On a graph, there's no shift, but there is a Laplacian. Its eigenvectors play the role of the waves there (A7.7).

**In two dimensions:** first transform all the rows, then all the columns. For pictures, JPEG uses the closely related *cosine transform* on blocks of 8 × 8 pixels, because it has no jump at the edge.

**In the network.** *FNet* (2021) replaced the attention of a transformer with a simple Fourier transform. It lost little quality, and was considerably faster. *Fourier neural operators* learn in the frequency domain, how strongly each wave has to be amplified, and thus solve some flow equations up to a thousand times faster than classical solvers. And the state space models (*S4*, *Mamba*) calculate very long convolutions in training with the FFT.

**Short sections.** Speech changes all the time, so one spectrum for the whole recording is of little use. You take one every 10 milliseconds, from sections of 25: the *spectrogram*, a picture with time to the right and frequency upwards. Speech recognition models such as Whisper look at exactly this picture. *Wavelets* go one step further: short windows for high tones, and long ones for low ones."""),
    case_study(r"""**Speech recognition.** A microphone provides 16,000 numbers per second. No model reads them directly with success if it's small. Instead, each 25 milliseconds are turned into a spectrum with an FFT, and thinned out to 80 bands, similar to the human ear. The result is a *picture*, and pictures are something neural networks are good at.

**MP3 and JPEG** store the strong waves accurately, and throw away the weak ones that neither the ear nor the eye notices anyway. 90% of the data disappear, and hardly anybody hears it.

**Recognizing fakes.** Images from early generators had a tell-tale pattern in their spectrum: regular bright points at high frequencies. It came from enlarging in steps of two, which causes aliasing. To the eye, the pictures were perfect. In the Fourier picture, the forgery was obvious.

**Machines.** A worn ball bearing hums at a frequency that you can calculate from its geometry. If a small peak appears there, you replace it, weeks before it breaks. This is called *predictive maintenance*, and it's one of the most profitable uses of data in industry. And often, the FFT plus a limit is enough, without any neural network at all."""),
    summary(["Every signal is a sum of waves with frequency, amplitude and phase.",
             "The DFT compares the signal with each wave by means of a scalar product.",
             "Rhythms gather in one peak, and noise spreads over everything.",
             "The FFT gives the same result with n log n instead of n² steps.",
             "Measure more than twice as often as the fastest swing, otherwise it appears under a false name.",
             "A cut-off wave leaks into its neighbours. Whole periods or a window help. Subtract the mean and the trend first.",
             "Convolution becomes multiplication. Fill up with zeros, so that nothing wraps around.",
             "Waves as features help models to learn sharp and periodic things."],
            [r"X_k = \sum_t x_t\, e^{-2\pi i k t / n}", r"\text{amplitude} = \tfrac{2 |X_k|}{n}", r"f = k \cdot \tfrac{\text{rate}}{n}"]),
]

REINFORCE = ([
    trace_block("r-trace", "Is there a back-and-forth in it?", TRACE, ["Four days.", "The test wave: up, down, up, down.", "Multiply point by point.", "The sum: 8. They swing together.", "The mean (test wave: all ones).", "The strength of the back-and-forth. Recipe: 3 plus or minus 2."], [(2, "parts"), (3, "found"), (5, "strength")]),
    runnable("r-code-find", "Find the hidden rhythms of a year", CODE_FIND),
    runnable("r-code-fft", "Divide, and calculate only half", CODE_FFT),
    runnable("r-code-lib", "The way you'd do it at work: SciPy, filters, features", CODE_LIB, ("numpy", "scipy")),
    spot("Find the flaw", [r"A sensor measures 100 times per second, for 20 seconds: $n = 2000$ values.", r"The spectrum has its largest peak at $k = 60$. This means 60 swings in 20 seconds, so 3 hertz.",
        r"We rule out that the machine vibrates with 97 hertz, because then we'd see a peak at 97 hertz.", r"To be certain, we could measure once more with 250 measurements per second."], 2,
        r"With 100 measurements per second, you only see up to 50 hertz. A vibration of 97 hertz would appear at $100 - 97 = 3$ hertz: exactly at this peak! Only the last step can decide it: if the peak stays at 3, it's real. If it moves to 97, it was an alias."),
    matching("What do you do?", [("Two peaks blur into one", "Measure for longer"), ("The peak has broad foothills on both sides", "Use a window"), ("Fast vibrations appear as slow ones", "Measure more often"), ("One peak at k = 0 covers everything", "Subtract the mean"), ("Slide a pattern with 5,000 values over a long signal", "Multiply in the frequency domain")],
        "Duration gives a fine resolution, and rate gives a wide range. The two are often mixed up."),
    cards([("What does the DFT calculate for each k?", "The scalar product of the signal with a wave that goes round k times."), ("What's X₀?", "The sum of all the values."), ("How do you get the amplitude from X_k?", "Two times its length, divided by n."), ("Why is the FFT fast?", "It splits into even and odd positions, and uses each intermediate result twice."),
           ("What's aliasing?", "A wave that's too fast for the sampling appears as a slow one."), ("How often do you have to measure at least?", "More than twice as often as the fastest swing."), ("What causes leakage?", "The section doesn't contain a whole number of periods, so there's a jump at the seam."), ("What does the convolution theorem say?", "Convolution in time is multiplication in frequency.")]),
    explain("In 3–5 sentences, explain to a friend how a computer finds a weekly rhythm in noisy sales figures.", "The computer takes a test wave that swings exactly once per week, and lays it next to the sales figures. It multiplies the two day by day, and adds everything up. If the sales swing in the same rhythm, plus meets plus and minus meets minus, and the sum becomes large. If they don't, positive and negative products cancel each other out. It does this for all possible rhythms, and in the end, you see at which of them there's a clear peak.",
            ["A test wave with a certain rhythm", "Multiply day by day, and add up", "The same rhythm gives a large sum", "Repeat for all rhythms, and look for peaks"]),
], practices([
    ("calculator", r"Calculate the DFT of $x = (4, 2, 0, 2)$ by hand. What's the recipe (mean, amplitudes)? Then shift the signal by one place: $(2, 4, 2, 0)$. What changes in the spectrum, and what doesn't?",
     r"""**DFT of $(4, 2, 0, 2)$:**

- $X_0 = 8$. Mean $2$.
- $X_1 = 4 + 2(-i) + 0 + 2(i) = 4$.
- $X_2 = 4 - 2 + 0 - 2 = 0$.
- $X_3 = 4$.

**The recipe:** mean $2$, a wave with one swing and the amplitude $\frac{2 \cdot 4}{4} = 2$. So $2 + 2\cos\frac{2\pi t}{4}$ ✓.

**Shifted, $(2, 4, 2, 0)$:**

- $X_0 = 8$.
- $X_1 = 2 + 4(-i) + 2(-1) + 0 = -4i$.
- $X_2 = 2 - 4 + 2 - 0 = 0$.
- $X_3 = 4i$.

**The same:** all the *lengths*: $8, 4, 0, 4$. The ingredients are the same.

**Different:** the *angle* of $X_1$: from 0° to −90°. One of four places is a quarter of a period, so a quarter turn. In general: shifting by $s$ multiplies $X_k$ by $e^{-2\pi i k s / n}$.

That's why, for recognizing a rhythm, you only look at the length: it doesn't matter when the recording was started. But if you throw away the angle, you can no longer reconstruct the signal."""),
    ("calculator", r"You want to monitor a motor. It vibrates at 48 hertz, and a dangerous second vibration would be at 50.5 hertz. How often must you measure per second at least? How long must a measurement last at least so that you can separate the two? How many values are there then? And how many steps does an FFT need for this (rule of thumb $n \log_2 n$)?",
     r"""**The rate:** more than twice the fastest frequency: $2 \cdot 50.5 = 101$ per second. In practice, one leaves some space, and filters out everything above it beforehand: for example **128 per second** (or more).

**The duration:** the distance between neighbouring frequencies is $\frac{1}{T}$. To separate $2.5$ hertz, you need at least $T = \frac{1}{2.5} = 0.4$ seconds. That's the absolute limit: the two peaks would be direct neighbours. With a window, each peak becomes about twice as wide, so plan for three to five times as long: **2 seconds** (distance $0.5$ hertz).

**Values:** $128 \cdot 2 = 256$. A power of two, how nice.

**Steps:** $256 \cdot 8 = 2{,}048$. A tiny microcontroller for 1 dollar can do this hundreds of times per second.

**Notice:** the *rate* decided how *high* you can see, and the *duration* how *finely*. Measuring more often would not have helped with separating at all!"""),
    ("help", "A colleague looks for rhythms in the number of website visitors: hourly data for exactly 10 days. The spectrum has clear peaks at periods of 24, 12, 8 and 6 hours. \"Four different rhythms!\" he writes in the report. What do you say? What's missing in his data, too?",
     r"""**It's one rhythm, not four.** 24, 12, 8, 6: these are $\frac{24}{1}, \frac{24}{2}, \frac{24}{3}, \frac{24}{4}$. They're *harmonics*. The daily curve of the visitors isn't a clean sine wave: at night flat, in the morning a steep rise, perhaps a dip at lunchtime. In order to mix *this shape*, the DFT needs, besides the basic wave, its multiples as well. Just as a square wave needs 1, 3, 5, ...

There isn't anybody who comes every 8 hours.

**How do you check it?** Lay all the 10 days on top of each other, and take the mean for each hour. If you subtract this mean daily curve, *all four* peaks must disappear together. If one remains, it really is something of its own.

**What's missing:** the weekly rhythm! 10 days are 1.43 weeks. This doesn't fit a whole number of times, so it leaks, and besides, one can't recognize a rhythm that has been seen only one and a half times. He'd need at least 4 to 8 *whole* weeks: 28 or 56 days.

**And in the report:** not the word "rhythms", but a picture of the mean day. Everybody understands that, and it contains the same information as the four peaks."""),
    ("help", "You're training a model that predicts the electricity consumption from the hour (0 to 23), the weekday (0 to 6) and the day of the year (1 to 365). Somebody suggests putting in these three numbers directly. What goes wrong? Which features do you build? How many waves do you take for each, and how do you decide?",
     r"""**What goes wrong:** the numbers have a false *seam*. For the model, 23 and 0 are as far apart as possible, although there's only one hour between them. The same with Sunday (6) and Monday (0), and 31 December and 1 January. A linear model can also only draw a straight line from 0 to 23: nonsense.

(Trees can cope with it better, because they can cut anywhere, but they need many cuts.)

**The features:** for each period $P$: $\sin\frac{2\pi k t}{P}$ and $\cos\frac{2\pi k t}{P}$ for $k = 1, \dots, K$. *Both*, because with the sine alone, 5 o'clock and 7 o'clock would be the same.

**How many waves?**

- *Hour:* the daily curve has two peaks (morning, evening) with steep sides. $K = 3$ to $5$.
- *Weekday:* only 7 values, and there's a sharp jump between Friday and Saturday. Waves are unsuitable here! One column per day (one-hot) is better: 7 columns are cheap. (With $K = 3$, you'd get exactly the same expressive power, by the way: $1 + 2 \cdot 3 = 7$.)
- *Day of the year:* a slow, smooth course: $K = 2$ or $3$. More would learn the coincidences of a single year.

**How to decide:** walk-forward validation (B7.3). Start with 1, and increase it as long as the error falls.

**What's still missing:** the hour works *differently* on Sunday than on Monday. For a linear model, add products (hour waves × weekend). And holidays, and the temperature. The latter alone will explain more than all the waves for the day of the year."""),
    ("help", "**An open problem. There's no recipe this time.** Beekeepers say that they can hear from the humming whether a bee colony is healthy, is about to swarm, or has lost its queen. Build a system that does this with a cheap microphone in the hive. How do you get from sound to numbers? What do you measure, how often, and for how long? Where do labels come from? What disturbs it? Do you need a neural network?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. From sound to numbers.** Bees hum roughly between 100 and 600 hertz. So 4,000 measurements per second are more than enough, with a filter above 1,500 beforehand (aliasing!). Sections of about 1 second give a resolution of 1 hertz: fine enough, since a healthy colony lies around 250 hertz, and before swarming, the pitch shifts by some 10 to 50.

**2. Not everything all the time.** 10 seconds every 15 minutes. Calculate an averaged spectrum on the device, thinned out to about 40 bands. 40 numbers instead of 40,000: they can be sent by radio for years with one battery.

**3. Comparison instead of absolute values.** Each hive, each microphone and each place sounds different. So the most important feature is: *how does the spectrum of today differ from the one of the same hive at the same hour over the last two weeks?* Bees also have a daily rhythm: at noon, when they're out, it's quieter.

**4. Labels** are the bottleneck. The beekeeper looks into the hive every week or two, and enters: queen seen? Queen cells? Brood? Swarmed on ...? So there's one label per 700 recordings, and swarms are rare. Begin with 20 to 50 hives for one season. The recordings of the days *before* a swarm are the valuable ones: so store everything, and evaluate it afterwards.

**5. Disturbances.** Rain on the lid (broadband noise), a road, wind, a tractor (sharp lines with harmonics), temperature. A second microphone *outside* helps: what's equally loud in both doesn't come from the bees.

**6. Do you need a network?** First, no. Try: position of the highest peak, loudness, the ratio of the bands 200–300 to 400–550, each compared with the last two weeks, and then logistic regression. A few hundred labels are enough for that, and you can explain it to the beekeeper. Only with a few thousand labelled days would a small network on spectrograms be worth a try.

**7. Testing.** Divide by *hives*, never by recordings: two recordings from the same hive are nearly identical. And ask: how many *days before the swarm* does the alarm come, and how many false alarms does a beekeeper tolerate per season? Perhaps two.

Points 3 and 4 decide. And one more idea: ask an old beekeeper to listen to 50 recordings. If she can do it, the information is in there. If even she can't, you should first question the microphone."""),
]))

PRACTICE = (maths([
    (r"The signal $(2, 6, 2, 6)$. What's $X_0$?", "16", 0.001, r"The DC component $X_0$ uses the constant wave $e^{0} = 1$, which sums all signal samples."),
    (r"The same signal. What's $X_2$? (test wave $1, -1, 1, -1$)", "-8", 0.001, r"Take the dot product of the signal with the alternating test wave."),
    (r"90 days of data, peak at $k = 6$. How long does one swing last, in days?", "15", 0.001, r"If $k$ complete cycles fit inside a window of length $T$, one cycle has period $T / k$."),
    (r"$n = 200$ and $|X_k| = 50$ (with $0 < k < 100$). What's the amplitude of this wave?", "0.5", 0.001, r"For a real signal, a non-DC, non-Nyquist frequency splits its energy across $+k$ and $-k$, so the real wave's amplitude is $\frac{2|X_k|}{n}$."),
    (r"500 measurements per second. Up to which frequency (in hertz) can you see?", "250", 0.001, r"By the Nyquist–Shannon limit, the highest frequency you can capture without aliasing is half the sampling rate ($f_s / 2$)."),
    (r"100 measurements per second, and a vibration of 88 hertz. At which frequency does it appear?", "12", 0.001, r"A frequency above Nyquist folds back across $f_s / 2$: its aliased frequency is $|f_s - f|$."),
    (r"A measurement lasts 4 seconds. What's the distance between two neighbouring frequencies, in hertz?", "0.25", 0.001, r"Frequency resolution $\Delta f$ is the reciprocal of the total recording duration: $1 / T$."),
    (r"How many steps does an FFT need for $n = 4096$ (rule of thumb $n \log_2 n$)?", "49152", 0.5, r"Find $\log_2 n$ (the power of 2 that gives $n$), then multiply by $n$."),
    (r"You convolve a signal with 100 values and a pattern with 29 values. Up to which length do you have to fill up with zeros at least?", "128", 0.001, r"Linear convolution of lengths $L_1$ and $L_2$ has length $L_1 + L_2 - 1$, so zero-pad at least to that length to avoid circular wrap-around."),
]), coding([
    ("Write `strength(x, k)`: the amplitude of the wave with `k` swings (with `0 < k < n / 2`), with a loop and `cmath`. Round to 3 decimals.",
     "import cmath, math\n\ndef strength(x, k):\n    # TODO\n    pass\n\nprint(strength([3, 1, -1, 1], 1))",
     "import cmath, math\n\ndef strength(x, k):\n    n = len(x)\n    total = sum(v * cmath.exp(-2j * math.pi * k * t / n) for t, v in enumerate(x))\n    return round(2 * abs(total) / n, 3)\n\nprint(strength([3, 1, -1, 1], 1))",
     "import math\nassert strength([3, 1, -1, 1], 1) is not None, 'nothing is returned yet'\nassert strength([3, 1, -1, 1], 1) == 2\n_x = [5 + 3 * math.sin(2 * math.pi * 4 * t / 40) + 0.5 * math.cos(2 * math.pi * 7 * t / 40) for t in range(40)]\nassert strength(_x, 4) == 3 and strength(_x, 7) == 0.5 and strength(_x, 5) == 0\nassert strength([7] * 10, 3) == 0",
     ["Each value times `cmath.exp(-2j * math.pi * k * t / n)`.", "The length of the sum: `abs(...)`. Then times 2, divided by n."]),
    ("Write `hours_to_circle(h)`: turn an hour (0 to 24, also with decimals) into the pair `(cos, sin)` of its angle on a circle with 24 hours, rounded to 3 decimals. And `distance(a, b)`: the straight distance between two hours on this circle, rounded to 3 decimals.",
     "import math\n\ndef hours_to_circle(h):\n    # TODO\n    pass\n\ndef distance(a, b):\n    # TODO\n    pass\n\nprint(hours_to_circle(6), distance(23.5, 0.5), distance(0, 12))",
     "import math\n\ndef hours_to_circle(h):\n    a = 2 * math.pi * h / 24\n    return (round(math.cos(a), 3), round(math.sin(a), 3))\n\ndef distance(a, b):\n    return round(2 * abs(math.sin(math.pi * (a - b) / 24)), 3)\n\nprint(hours_to_circle(6), distance(23.5, 0.5), distance(0, 12))",
     "assert hours_to_circle(6) is not None, 'nothing is returned yet'\nassert hours_to_circle(6) == (0, 1) and hours_to_circle(0) == hours_to_circle(24) == (1, 0)\nassert hours_to_circle(18) == (0, -1)\nassert distance(0, 12) == 2 and distance(3, 3) == 0\nassert abs(distance(23.5, 0.5) - 0.261) < 0.002, 'an hour across midnight'\nassert abs(distance(23.5, 0.5) - distance(11.5, 12.5)) < 0.002, 'is as far as an hour at midday'",
     ["The angle: `2 * pi * h / 24`.", "The distance: Pythagoras with the two points."]),
    ("Write `alias(f, rate)`: a wave with the frequency `f` is measured `rate` times per second. At which frequency between 0 and `rate / 2` does it appear?",
     "def alias(f, rate):\n    # TODO\n    pass\n\nprint(alias(9, 10), alias(3, 10), alias(97, 100))",
     "def alias(f, rate):\n    rest = f % rate\n    return min(rest, rate - rest)\n\nprint(alias(9, 10), alias(3, 10), alias(97, 100))",
     "assert alias(9, 10) is not None, 'nothing is returned yet'\nassert alias(9, 10) == 1\nassert alias(3, 10) == 3, 'slow enough: it stays as it is'\nassert alias(97, 100) == 3\nassert alias(10, 10) == 0, 'it looks as if nothing were moving'\nassert alias(212, 100) == 12\nassert alias(5, 10) == 5",
     ["Whole multiples of the rate are invisible: `f % rate`.", "What lies above half of the rate is reflected: `rate - rest`."]),
]), concepts([
    ("Why does a rhythm stand out in the spectrum, although it can't be seen in the curve?", ["The spectrum removes the noise", "The Fourier transform enlarges everything", "The rhythm collects its whole strength at one frequency, while the noise is spread over all of them", "Because the mean is subtracted"], 2, "The longer you measure, the clearer the peak becomes: it stays the same height, while the noise floor sinks."),
    ("You enlarge a picture that has been made smaller by simply leaving out pixels. In places with a fine pattern (a checked shirt), there are strange wide stripes. What's that?", ["Aliasing: fine patterns have turned into coarse ones", "Leakage", "A defective camera", "Rounding errors"], 0, "In photography, it's called moiré. Blurring before making it smaller would have prevented it."),
    ("Why do you fill up with zeros before a convolution via the FFT?", ["To make the numbers smaller", "Because the FFT can't handle negative numbers", "To save memory", "Because the DFT thinks in circles, and otherwise the end of the result would land on top of its beginning"], 3, "The full result has $n_1 + n_2 - 1$ places. If there are fewer, it wraps around."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which statements are true? Select all.", [0, 2, 4], "The FFT gives exactly the result of the DFT. And measuring for longer improves the resolution, not the highest visible frequency.", {"options": ["X₀ is the sum of all the values", "The FFT is only an approximation of the DFT", "A window reduces leakage", "Measuring for longer lets you see higher frequencies", "Multiplication in the frequency domain corresponds to a convolution"]}),
    ("numerical", "Numerical", "300 days, peak at k = 10. How long is one period in days?", "30", r"$\frac{300}{10} = 30$.", {"tolerance": 0.001}),
    ("true-false", "Theory", "With 50 measurements per second, a vibration of 45 hertz can be measured correctly.", 1, "False: it appears at 5 hertz. You need more than 90 measurements per second.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", r"The signal $(6, 0, 6, 0)$. What's $X_2$?", "12", r"$6 - 0 + 6 - 0 = 12$.", {"tolerance": 0.001}),
    ("mcq", "Intuition", "Two peaks at 50.0 and 50.2 hertz blur into one. What helps?", 3, r"To separate $0.2$ hertz, you need at least $\frac{1}{0.2} = 5$ seconds, and in practice more.", {"options": ["Measuring more often per second", "A stronger window", "A better microphone", "Measuring for longer"]}),
    ("numerical", "Numerical", "The section has n = 1,000 values, measured at 200 per second. Peak at k = 35. What's the frequency in hertz?", "7", r"$35 \cdot \frac{200}{1000} = 7$.", {"tolerance": 0.001}),
    ("debugging", "Coding", "The result of this convolution is wrong at the beginning. What's missing?", 1, "`n = len(a) + len(b) - 1`, and `np.fft.rfft(a, n)` as well as `np.fft.irfft(..., n)`. Otherwise, the end wraps around to the beginning.", {"code": "n = len(a)                       # a is longer than b\nresult = np.fft.irfft(np.fft.rfft(a, n) * np.fft.rfft(b, n), n)",
        "options": ["A window", "Enough zeros: n must be len(a) + len(b) − 1", "The conjugate of the second factor", "Dividing by n"]}),
    ("interpretation", "Practical", "The spectrum of a year of sales has peaks at 52, 104 and 156 swings per year. What does that mean?", 2, "104 and 156 are multiples of 52: the harmonics of a weekly rhythm that isn't a clean sine wave.", {"options": ["Three independent rhythms", "Aliasing", "One weekly rhythm with a shape that isn't a pure wave", "Noise"]}),
    ("ordering", "Practical", "Order the steps for looking for rhythms in a time series.", [1, 3, 0, 2], "Prepare, transform, read, and check.", {"items": ["Calculate the FFT, and convert the positions into periods", "Subtract the mean and the trend", "Check the peaks: harmonics? A whole number of periods? Does it also appear in the second half of the data?", "Choose a section with whole weeks, or multiply by a window"]}),
    ("interview", "Intuition", "An interviewer asks: *\"What does the Fourier transform do, and where does it appear in machine learning?\"* Write your answer, then tick the points you covered.",
     ["It breaks a signal down into waves: for each frequency, a scalar product with a test wave gives strength and phase", "Names applications: spectrograms for speech, fast convolutions, features for periodic quantities, positional encodings or NeRF", "Knows the pitfalls: aliasing (rate), leakage (section, window), and that the FFT is an exact fast algorithm with n log n"], "Begin with the picture: a prism that splits light into colours. Everybody understands that immediately.", {}),
])

STARTER = '''import numpy as np


def dft(x):
    # TODO: X[k] = the sum over t of x[t] * exp(-2 pi i k t / n), for k = 0 ... n - 1 (without np.fft)
    pass


def inverse(X):
    # TODO: back again: a plus in the exponent, and divided by n
    pass


def rhythms(x, count):
    # TODO: the "count" strongest rhythms as a list of (period, amplitude), the strongest first.
    # Subtract the mean first, and only look at 0 < k <= n / 2. Amplitude: 2 * |X[k]| / n (for k = n / 2: |X[k]| / n)
    pass


def fft(x):
    # TODO: the fast way, recursively. Length 1: x itself. An odd length above 1: ValueError.
    # even = fft of the positions 0, 2, 4, ...; odd = fft of 1, 3, 5, ...; turned = exp(-2 pi i k / n) * odd for k < n / 2
    # first half: even + turned, second half: even - turned
    pass


def convolve(a, b):
    # TODO: the full convolution (length len(a) + len(b) - 1) with your fft. Fill up with zeros to a power of two.
    # Trick for the way back: the inverse is conj(fft(conj(X))) / n
    pass


def smooth(x, keep):
    # TODO: keep only the frequencies with at most "keep" swings (and their mirror images at n - k). Return real numbers.
    pass


def apparent(frequency, rate):
    # TODO: at which frequency between 0 and rate / 2 does the wave appear?
    pass


def window(n):
    # TODO: the gentle hill 0.5 - 0.5 * cos(2 pi t / n) for t = 0 ... n - 1
    pass


def fourier_features(x, count):
    # TODO: columns 1, cos(2 pi x), sin(2 pi x), cos(4 pi x), sin(4 pi x), ..., up to "count" swings. Shape (len(x), 1 + 2 * count)
    pass


# ---- the demo ----
rng = np.random.default_rng(0)
t = np.arange(364)
truth = 100 + 20 * np.cos(2 * np.pi * t / 7) + 10 * np.sin(2 * np.pi * t / 28)
cups = truth + 8 * rng.normal(size=364)
if dft([1.0, 2.0]) is not None:
    print("DFT of (1, 2, 3, 4):", dft([1, 2, 3, 4]).round(3))
if rhythms([1.0, 2.0, 1.0, 2.0], 1) is not None:
    print("rhythms of the stall:", [(round(p, 1), round(a, 1)) for p, a in rhythms(cups, 3)])
if fft([1.0, 2.0]) is not None:
    x = rng.normal(size=256)
    print("your FFT agrees with NumPy:", np.allclose(fft(x), np.fft.fft(x)))
if convolve([1.0, 2.0], [3.0, 4.0]) is not None:
    print("(1 + 2x)(3 + 4x) =", convolve([1.0, 2.0], [3.0, 4.0]).round(6))
if smooth([1.0, 2.0, 3.0, 4.0], 1) is not None:
    for keep in (13, 52, 150):
        print(f"keep {keep:>3} swings per year: typical error {np.abs(smooth(cups, keep) - truth).mean():.1f} cups (before: {np.abs(cups - truth).mean():.1f})")
if apparent(9, 10) is not None:
    print("a wheel with 23 turns per second, filmed with 24 pictures:", apparent(23, 24), "turn per second")
if window(8) is not None and dft([1.0]) is not None:
    wave = np.cos(2 * np.pi * 9.5 * np.arange(100) / 100)
    for name, w in (("without a window", np.ones(100)), ("with a window", window(100))):
        s = 2 * np.abs(dft(wave * w)) / w.sum()
        print(f"{name:<17} at k = 9: {s[9]:.2f}, far away at k = 20: {s[20]:.3f}")
if fourier_features(np.array([0.0]), 1) is not None:
    u = np.linspace(0, 1, 200)
    sharp = np.sign(np.sin(2 * np.pi * 3 * u))
    for count in (1, 3, 15):
        P = fourier_features(u, count)
        fit = P @ np.linalg.lstsq(P, sharp, rcond=None)[0]
        print(f"linear regression with {count:>2} waves explains {1 - np.var(sharp - fit) / np.var(sharp):.0%} of a square wave")
'''
M1 = """import numpy as np
_X = dft([1, 2, 3, 4])
assert _X is not None, 'dft returns nothing yet'
assert np.allclose(_X, [10, -2 + 2j, -2, -2 - 2j]), 'a minus belongs in the exponent'
_x = np.random.default_rng(0).normal(size=15)
assert np.allclose(dft(_x), np.fft.fft(_x)), 'any length must work'
_b = inverse(_X)
assert _b is not None, 'inverse returns nothing yet'
assert np.allclose(_b, [1, 2, 3, 4]) and np.allclose(inverse(np.fft.fft(_x)), _x)
_t = np.arange(120)
_r = rhythms(50 + 4 * np.cos(2 * np.pi * _t / 10 + 1) + 7 * np.sin(2 * np.pi * _t / 40), 2)
assert _r is not None, 'rhythms returns nothing yet'
assert np.allclose(_r, [(40, 7), (10, 4)]), 'period and amplitude, the strongest first, without the mean'
assert np.allclose(rhythms([5, 1, 5, 1], 1), [(2, 2)]), 'the fastest wave has no mirror image'"""
M2 = """import numpy as np
_g = np.random.default_rng(1)
_F = fft([1, 2, 3, 4])
assert _F is not None, 'fft returns nothing yet'
assert np.allclose(_F, [10, -2 + 2j, -2, -2 - 2j])
_x = _g.normal(size=64) + 1j * _g.normal(size=64)
assert np.allclose(fft(_x), np.fft.fft(_x)) and np.allclose(fft([7.0]), [7])
try:
    fft([1.0, 2, 3])
    _ok = False
except ValueError:
    _ok = True
assert _ok, 'an odd length must raise a ValueError'
_c = convolve([1.0, 2.0], [3.0, 4.0])
assert _c is not None, 'convolve returns nothing yet'
assert np.allclose(_c, [3, 10, 8]), 'nothing may wrap around'
_a, _b = _g.normal(size=20), _g.normal(size=7)
_v = convolve(_a, _b)
assert len(_v) == 26 and np.allclose(_v, np.convolve(_a, _b)) and not np.iscomplexobj(_v)"""
M3 = """import numpy as np
_t = np.arange(60)
_slow, _fast = 5 + 2 * np.sin(2 * np.pi * 3 * _t / 60 + 0.4), np.cos(2 * np.pi * 12 * _t / 60)
_s = smooth(_slow + _fast, 6)
assert _s is not None, 'smooth returns nothing yet'
assert np.allclose(_s, _slow) and not np.iscomplexobj(_s), 'keep the mirror images as well'
assert np.allclose(smooth(_slow + _fast, 12), _slow + _fast) and np.allclose(smooth(_slow, 0), 5)
_a = apparent(9, 10)
assert _a is not None, 'apparent returns nothing yet'
assert _a == 1 and apparent(3, 10) == 3 and apparent(212, 100) == 12 and apparent(20, 10) == 0
_w = window(8)
assert _w is not None, 'window returns nothing yet'
assert np.isclose(_w[0], 0) and np.isclose(_w[4], 1) and np.isclose(_w[2], 0.5) and np.isclose(_w[1], _w[7])
_f = fourier_features(np.array([0.0, 0.25, 0.1]), 2)
assert _f is not None, 'fourier_features returns nothing yet'
assert _f.shape == (3, 5) and np.allclose(_f[0], [1, 1, 0, 1, 0]) and np.allclose(_f[1], [1, 0, 1, -1, 0])
assert np.allclose(_f[2], [1, np.cos(0.2 * np.pi), np.sin(0.2 * np.pi), np.cos(0.4 * np.pi), np.sin(0.4 * np.pi)])"""

write_chapter(MODULE, "ma-fourier", SLUG, "The Fourier Transform", [
    ("frequency", "How often a wave swings, per second or per section."),
    ("amplitude", "How strongly a wave swings: from the mean to the peak."),
    ("DFT", "Discrete Fourier transform: compares a signal with n test waves, and gives strength and phase of each of them.", r"X_k = \sum_t x_t e^{-2\pi i k t / n}"),
    ("FFT", "Fast Fourier transform: exactly the same result as the DFT, with about n log n instead of n² steps."),
    ("aliasing", "If you measure too rarely, a fast wave looks like a slow one."),
    ("spectral leakage", "If the section doesn't contain whole periods, the strength of a wave spreads to neighbouring frequencies."),
    ("convolution theorem", "A convolution in time is an ordinary multiplication in the frequency domain."),
    ("Fourier features", "Sines and cosines of a number as inputs for a model, so that it can learn periodic and sharp things."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, """
**An ear for data.** Build the most important algorithm of signal processing yourself, and let it listen to a year at the stall.

1. `dft`, `inverse` and `rhythms`: find the recipe, mix it again, and name the rhythms.
2. `fft` and `convolve`: the fast way, and a convolution that doesn't wrap around.
3. `smooth`, `apparent`, `window` and `fourier_features`: clean up, avoid traps, and help a model.

Then read the output. Which rhythms are hidden in the year, and how close are the strengths to the truth (20 and 10)? Why is the error large when you keep only 13 swings, and why does it rise again at 150? Try to smooth with exactly 52: what else is still in there besides the two rhythms?""", STARTER, [
    ("The recipe", "DFT, back again, rhythms.", M1), ("The fast way", "FFT and convolution.", M2), ("In everyday use", "Filter, aliasing, window, features.", M3)]))
