"""
Deepens A6.2 Step Size and Momentum: momentum by hand, too much momentum, measuring the curvature, schedules, clipping.

Run from the repo root:  python3 scripts/content/deepen/a6_2_momentum.py
"""
from deepen_kit import *  # noqa: F403

import cmath
import math

import numpy as np

# by hand: f = (x^2 + 10 y^2) / 2, start (10, 1), rate 0.1, beta 0.5
p, v, path = np.array([10.0, 1.0]), np.zeros(2), []
for _ in range(3):
    v = 0.5 * v + p * [1, 10]
    p = p - 0.1 * v
    path.append((*v.round(3), *p.round(3)))
assert np.allclose(path, [(10, 10, 9, 0), (14, 5, 7.6, -0.5), (14.6, -2.5, 6.14, -0.25)])
assert near(0.9 ** 3 * 10, 7.29)


def factor(lam, alpha, beta):
    s = 1 + beta - alpha * lam
    d = cmath.sqrt(s * s - 4 * beta)
    return max(abs((s + d) / 2), abs((s - d) / 2))


BETA = []
for b, note in ((0, "crawls"), (0.3, "better"), (0.4675, "**just right**"), (0.7, "swings a little"), (0.9, "swings for a long time"), (0.99, "swings nearly forever")):
    f = factor(1, 0.1, b)
    BETA.append([f"{b:.2f}", f"{f:.3f}", f"{math.ceil(math.log(1e-3) / math.log(f)):,}", note])
print(*BETA, sep="\n")
assert near((1 - math.sqrt(0.1)) ** 2, 0.4675, 0.0001)

KAPPA = []
for k in (10, 100, 1000, 10000):
    plain = (k - 1) / (k + 1)
    r = (math.sqrt(k) - 1) / (math.sqrt(k) + 1)
    lam = np.array([1.0, k])

    def steps(alpha, beta):
        x, v = np.ones(2), np.zeros(2)
        for n in range(1, 10 ** 6):
            v = beta * v + lam * x
            x = x - alpha * v
            if np.abs(x).max() < 1e-3:
                return n
    KAPPA.append([f"{k:,}", f"{steps(2 / (1 + k), 0):,}", f"{steps(4 / (1 + math.sqrt(k)) ** 2, r * r):,}", f"{r * r:.2f}"])
print(*KAPPA, sep="\n")

cosine = lambda t: 0.05 * (1 + math.cos(math.pi * t))
assert near(cosine(0.25), 0.0854, 0.0001) and near(cosine(0.75), 0.0146, 0.0001)

CODE_GRID = """import numpy as np
curvatures = np.array([1.0, 100.0])                           # a valley: flat along the floor, steep across

def steps(alpha, beta, limit=2000):
    x, v = np.ones(2), np.zeros(2)
    for n in range(1, limit + 1):
        v = beta * v + curvatures * x
        x = x - alpha * v
        if abs(x).max() < 1e-3: return str(n)
        if abs(x).max() > 1e6: return 'boom'
    return '>2000'

betas = [0, 0.5, 0.8, 0.9, 0.99]
print('steps until the error is below 1/1000')
print('rate    ' + ''.join(f'{"b=" + str(b):>8}' for b in betas))
for alpha in (0.001, 0.003, 0.01, 0.018, 0.03, 0.1):
    print(f'{alpha:<8}' + ''.join(f'{steps(alpha, b):>8}' for b in betas))"""

CODE_WORK = """import numpy as np
rng = np.random.default_rng(0)
rooms, area = rng.integers(1, 6, 300), rng.uniform(30, 200, 300)
price = 20 * rooms + 1.5 * area + rng.normal(0, 10, 300)
y = price - price.mean()

def largest_curvature(grad, w, n=30, h=1e-3):                 # only needs gradients, never the Hessian
    v = rng.normal(size=w.size)
    for _ in range(n):
        v = v / np.linalg.norm(v)
        v = (grad(w + h * v) - grad(w - h * v)) / (2 * h)     # = Hessian times v
    return np.linalg.norm(v)

def train(X, alpha, beta=0.9, limit=100_000):
    w, v = np.zeros(2), np.zeros(2)
    for n in range(1, limit + 1):
        g = X.T @ (X @ w - y) / len(y)
        if np.linalg.norm(g) < 1e-3 * np.linalg.norm(X.T @ y / len(y)): return n
        v = beta * v + g
        w = w - alpha * v
    return None

raw = np.column_stack([rooms - rooms.mean(), area - area.mean()])
for name, X in (('raw features', raw), ('standardised', raw / raw.std(axis=0))):
    grad = lambda w: X.T @ (X @ w - y) / len(y)
    top = largest_curvature(grad, np.zeros(2))
    print(f'{name}: largest curvature {top:8.2f} -> limit for the rate {2 / top:.5f}')
    print(f'    steps with half the limit: {train(X, 1 / top, 0)} without momentum, {train(X, 1 / top, 0.9)} with 0.9')"""

c = Chapter("optimization", "02-step-size-and-momentum")
c.after("u-story", callout("u-map", "key-idea", "What this chapter is about", r"""
If you may only tune *one* number of a neural network, take the learning rate. This chapter shows you why, and how to find it. Five parts:

1. **One direction:** crawl, land, zigzag, explode.
2. **Many directions:** why a valley is so slow.
3. **Momentum:** by hand, and how much of it is too much.
4. **How much faster?** Measured, and where the limit is.
5. **At work:** find the rate, measure the curvature, change the rate during the training, survive sudden cliffs.

You need A6.1. A good place for a break is after part 3."""))
c.after("u-we",
    worked("u-we-hand", "Three steps with momentum, by hand", [
        ("The valley", r"$f = \frac12(x^2 + 10y^2)$, gradient $(x, \; 10y)$. Start $(10, 1)$, $\; \alpha = 0.1, \; \beta = 0.5$."),
        ("Step 1", r"$\mathbf g = (10, 10)$. $\; \mathbf v = (10, 10)$. $\;$ New point: $(10, 1) - 0.1 \cdot (10, 10) = (9, \; 0)$."),
        ("Step 2", r"$\mathbf g = (9, 0)$. $\; \mathbf v = 0.5 \cdot (10, 10) + (9, 0) = (14, 5)$. $\;$ Point: $(7.6, \; -0.5)$."),
        ("Step 3", r"$\mathbf g = (7.6, -5)$. $\; \mathbf v = (7, 2.5) + (7.6, -5) = (14.6, \; -2.5)$. $\;$ Point: $(6.14, \; -0.25)$."),
        ("Without momentum", r"$x$ would be at $7.29$ and $y$ at exactly $0$."),
        ("So what happened?", r"Along the floor ($x$), we're further. Across ($y$), plain gradient descent was already perfect, and momentum *overshot*. The ball doesn't stop just because the ground is level.")],
        "Two lines per step: old velocity times beta plus the gradient, then walk. Momentum gives and takes."),
    compare("u-table-beta", "One direction with curvature 1 and rate 0.1: how much momentum is best?", ["β", "Factor per step", "Steps to 1/1000", "What you see"], BETA),
    callout("u-too-much", "warning", "Too much momentum is slow, too", rf"""
Look at the last two rows: with $\beta = 0.9$, it takes *longer* than with no momentum at all! The ball rolls past the minimum, comes back, rolls past again. After a certain point, the factor per step is simply $\sqrt\beta$, whatever the curvature is.

The best value for *one* direction is $\beta = (1 - \sqrt{{\alpha\lambda}})^2$. Here: $(1 - 0.316)^2 = 0.47$.

Why does everybody use $0.9$ then? Because a real loss has *many* directions, and most of them are extremely flat ($\alpha\lambda$ far below $0.003$). For those, $0.9$ is still too little rather than too much. In the second program below, you'll see both: on badly scaled features, $0.9$ is ten times as fast as nothing, and on well-scaled ones, it's much *slower*.

**A sign to watch for:** if the loss swings up and down in *slow waves* over dozens of steps, there's too much momentum. If it jumps from step to step, the rate is too high (or it's the noise of A6.3)."""))
c.after("u-speed", compare("u-table-kappa", "Steps until the error is 1,000 times smaller, both with the best possible settings", ["Condition number κ", "Plain", "With momentum", "Best β"], KAPPA))
c.after("u-find",
    worked("u-we-range", "Finding the rate in one short run", [
        ("The idea", r"Start with a tiny rate, and multiply it by $1.1$ after *every* step. Write down the loss each time. 120 steps are enough, from $10^{-6}$ to about $0.1$."),
        ("What you see", r"First nothing happens. Then the loss falls. Then faster and faster. Then it turns round and explodes."),
        ("Read it off", r"It explodes at $0.05$. The steepest descent was at about $0.01$."),
        ("Choose", r"Something between a tenth of the exploding rate and the steepest place: here $0.005$ to $0.01$."),
        ("Be careful", r"This only shows what works *at the beginning*. Later the curvature may be different. So confirm it with two or three real, longer runs, a factor of 3 apart.")],
        "This is called a learning rate range test. A few minutes instead of a day of guessing."),
    worked("u-we-measure", "Or measure the curvature directly", [
        ("The limit is known", r"$\alpha < \frac{2}{\lambda_{max}}$. You'd only have to know $\lambda_{max}$."),
        ("Nobody can store the Hessian", r"But you don't need to. $H\mathbf v \approx \frac{\nabla f(\mathbf w + h\mathbf v) - \nabla f(\mathbf w - h\mathbf v)}{2h}$: two gradients."),
        ("Repeat", r"Power iteration (A3.2): start with a random $\mathbf v$, multiply by $H$, make the length 1, again. After 20 to 30 rounds, the length of $H\mathbf v$ is the largest curvature."),
        ("With numbers", r"$\lambda_{max} = 250$: the limit is $0.008$. A rate of $0.01$ can't work here, and now you know *why*."),
        ("In deep learning", r"This has been measured for real networks: during the training, $\lambda_{max}$ often rises until it's close to $\frac2\alpha$, and then stays near there. The training runs at the *edge of stability*.")],
        "If a run explodes, that's no mystery. It's a number that you can measure."),
    callout("u-schedule", "note", "The rate may change: schedules", r"""
At the beginning you want to travel far, at the end you want to land. Three habits, for a largest rate of $0.1$ and 100 steps:

- **Steps:** divide by 10 after 50 and after 75 steps: $0.1, \; 0.01, \; 0.001$. Simple and old.
- **Cosine:** $\alpha_t = \frac{0.1}{2}\left(1 + \cos\frac{\pi t}{100}\right)$. After 25 steps $0.085$, after 50 $0.05$, after 75 $0.015$, at the end 0. Smooth, with only one number to choose.
- **Warmup:** the first 10 steps rise from $0.01$ to $0.1$. At the start, the curvature is often especially large, and one step that's too large can ruin a whole run.

Warmup followed by cosine is the usual choice for large models. The details are in C2."""),
    worked("u-we-clip", "A cliff: clip the gradient", [
        ("What happens", r"Some losses have walls. The gradient is usually around 1, and suddenly $\mathbf g = (30, 40)$."),
        ("Its length", r"$\sqrt{900 + 1600} = 50$. One step, and you're thrown far away."),
        ("Clip to length 5", r"$(30, 40) \cdot \frac{5}{50} = (3, 4)$. The same direction, but shorter."),
        ("Normal gradients", r"Whatever is shorter than 5 isn't touched."),
        ("Not entry by entry!", r"Cutting each entry off at 5 would give $(5, 5)$. That's a different direction."),
        ("How large should the limit be?", r"Write down the lengths during a healthy run, and take a bit more than what's usual. If *every* step is clipped, you've really just built a smaller learning rate.")],
        "One line of code, and it's in nearly every training script for language models."))
c.after("r-code-lr", runnable("r-code-grid", "Rate and momentum together: a map", CODE_GRID, ("numpy",)))
c.after("r-code-mom", runnable("r-code-work", "The way you'd do it at work: measure the limit, then scale the features", CODE_WORK, ("numpy",)))
c.practices([
    ("calculator", r"A valley has the curvatures $1$ and $25$. (a) Which learning rate is best for plain gradient descent, and by which factor does the error then shrink per step? (b) Which $\alpha$ and $\beta$ are best with momentum, and what's the factor? (c) How many steps does each of them need for an error that's 1,000 times smaller? (d) A colleague suggests rescaling the axes first so that both curvatures become 1. What would be left to do?",
     r"""**(a)** The best rate makes both ends equally bad: $\alpha = \frac{2}{\lambda_{min} + \lambda_{max}} = \frac{2}{26} = 0.077$. Factor $\frac{\kappa - 1}{\kappa + 1} = \frac{24}{26} = 0.923$. Check: $1 - 0.077 \cdot 1 = 0.923$ and $1 - 0.077 \cdot 25 = -0.923$ ✓.

**(b)** $\sqrt\kappa = 5$. Factor $\frac{5 - 1}{5 + 1} = \frac23$. $\; \beta = \left(\frac23\right)^2 = 0.44$, $\; \alpha = \frac{4}{(1 + 5)^2} = 0.111$.

Notice that this rate is above $\frac{2}{25} = 0.08$! *Without* momentum, it would explode. With momentum, the limit is $\frac{2(1 + \beta)}{25} = 0.116$.

**(c)** $0.923^n = 0.001$: $n = \frac{\ln 0.001}{\ln 0.923} \approx 86$. With momentum: $\frac{\ln 0.001}{\ln 0.667} \approx 17$. (In practice a few more, because of the swinging.)

**(d)** One single step: with $\kappa = 1$ and $\alpha = 1$, the factor is 0. That's the idea behind standardising features (B2.2), behind Newton's method, and behind optimizers like Adam (C2), which give each direction a rate of its own.

**The order of the tools, then:** first improve the *shape* of the problem, then momentum, then fine-tune the rate."""),
    ("help", r"**An open problem. There's no recipe this time.** You're to train a network. One full run takes 4 hours, and you've got the computer for 24 hours. You have to choose: the learning rate, the momentum, a schedule, perhaps clipping. The first run (rate $0.1$, momentum $0.9$) reported after 200 steps: `loss = nan`. Make a plan for the 24 hours. What do you do in the first hour, what after that, and what do you do if two runs are equally good at the end?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**First: `nan` isn't a result, it's a symptom.** Before turning any knob, look at the loss of the 200 steps. *It grew steadily:* the rate was too high. *It was fine, and suddenly nan:* a cliff, or a broken example in the data, or a logarithm of 0. These have different cures, and only the first is the learning rate.

**Hour 1, don't start any full run!**
1. Can the network learn 20 examples by heart? If not, there's a bug, and everything else is a waste of time. (5 minutes)
2. A range test: rate from $10^{-6}$ upwards, 150 steps. (10 minutes)
3. Write down the length of the gradient at each step. Then you know a sensible limit for clipping, and whether there are cliffs.

**Hours 2 to 5: short runs.** Say the test exploded at $0.03$. Try $0.001, \; 0.003, \; 0.01$ with $10\%$ of the time each (25 minutes). Leave momentum at $0.9$: rate and momentum work together (what counts is $\frac{\alpha}{1 - \beta}$), so changing both at the same time only confuses you. Stop runs that are clearly worse.

**Be careful with short runs:** they prefer high rates, because these are fast at the beginning. Give each short run its *own complete schedule* (cosine down to 0 at the end). Then the comparison is much fairer.

**Hours 6 to 17: at most three full runs.** The best rate from the short runs, with warmup and cosine. Then one at half or double the rate, depending on what the first one shows. Judge by the *validation* loss.

**Leave the last 6 hours free.** Something always goes wrong: a crash, a full disk. Save the state every 15 minutes, so that you can continue.

**If two are equally good:** repeat one with a different random start. If the difference between two *starts* is larger than between two *settings*, you haven't measured anything. Then take the one with the *lower* rate or with less swinging, simply because it's further away from exploding: next month the data will be a bit different.

**And write everything down:** rate, momentum, seed, version of the data, result. The most frequent waste isn't a bad run. It's a run that nobody can remember."""),
], keep=3)
assert near(math.log(1e-3) / math.log(24 / 26), 86.3, 0.1) and near(math.log(1e-3) / math.log(2 / 3), 17.04, 0.05) and near(2 * (1 + 4 / 9) / 25, 0.1156, 0.0001)
c.maths([
    (r"$v = 6, \; \beta = 0.5$, the new gradient is $4$, $\alpha = 0.1$, and you're at $x = 3$. Where are you after this step?", "2.3", 0.001, r"$v = 3 + 4 = 7$, $\; 3 - 0.7$"),
    (r"The curvature is $4$ and $\alpha = 0.04$. Which $\beta$ is best for this direction?", "0.36", 0.001, r"$(1 - \sqrt{0.16})^2$"),
    (r"The gradient $(6, 8)$ is clipped to length $2$. What's the first entry afterwards?", "1.2", 0.001, r"$6 \cdot \frac{2}{10}$"),
    (r"Cosine schedule from $0.2$ to $0$ over 1,000 steps. What's the rate at step 500?", "0.1", 0.001, r"$\frac{0.2}{2}(1 + \cos\frac\pi2)$"),
], keep=5)
c.coding([
    ("Write `rate(step, total, peak, warmup)`: the usual schedule for large models. During the first `warmup` steps (0, 1, ...), it rises linearly: `peak * (step + 1) / warmup`. Afterwards it falls as a cosine from `peak` (at `step = warmup`) to 0 (at `step = total`).",
     "import math\n\ndef rate(step, total, peak, warmup):\n    # TODO\n    pass\n\nprint([rate(s, 100, 0.1, 10) for s in (0, 9, 10, 55, 100)])",
     "import math\n\ndef rate(step, total, peak, warmup):\n    if step < warmup:\n        return peak * (step + 1) / warmup\n    progress = (step - warmup) / (total - warmup)\n    return peak / 2 * (1 + math.cos(math.pi * progress))\n\nprint([rate(s, 100, 0.1, 10) for s in (0, 9, 10, 55, 100)])",
     "import math\nassert rate(0, 100, 0.1, 10) is not None, 'nothing is returned yet'\nassert abs(rate(0, 100, 0.1, 10) - 0.01) < 1e-12, 'the first step is not 0'\nassert abs(rate(9, 100, 0.1, 10) - 0.1) < 1e-12 and abs(rate(10, 100, 0.1, 10) - 0.1) < 1e-12\nassert abs(rate(55, 100, 0.1, 10) - 0.05) < 1e-12, 'half-way down'\nassert abs(rate(100, 100, 0.1, 10)) < 1e-12\nassert abs(rate(25, 100, 0.1, 0) - 0.05 * (1 + math.cos(math.pi / 4))) < 1e-12, 'no warmup at all'",
     ["Two cases: `step < warmup`, and the rest.", "Progress runs from 0 to 1 between `warmup` and `total`."]),
], keep=2)
s = c.block("u-summary")["data"]["points"]
for p in (r"Too much momentum swings and is slow, too: for one direction, $(1 - \sqrt{\alpha\lambda})^2$ is best.", "Find the rate with a range test, or measure the largest curvature with gradients alone.", "Warmup and cosine change the rate during the training, and clipping protects you from cliffs."):
    if p not in s:
        s.append(p)
c.save()
