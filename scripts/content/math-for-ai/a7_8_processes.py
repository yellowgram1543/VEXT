"""
Generates A7.8 "Random Processes: Chance over Time" (in our own words).

Run from the repo root:
    python3 scripts/content/math-for-ai/a7_8_processes.py
Check with scripts/content/verify_chapter.py.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from chapter_kit import *  # noqa: E402,F403

import numpy as np

MODULE, SLUG = "math-for-ai", "08-random-processes"

# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
P = np.array([[0.8, 0.2], [0.4, 0.6]])
assert np.allclose(P @ P, [[0.72, 0.28], [0.56, 0.44]]) and np.allclose(np.linalg.matrix_power(P, 3), [[0.688, 0.312], [0.624, 0.376]])
assert np.allclose([2 / 3, 1 / 3] @ P, [2 / 3, 1 / 3]) and np.allclose(sorted(np.linalg.eigvals(P)), [0.4, 1])
Q = np.array([[0, 1], [0.5, 0.5]])
assert np.allclose([1 / 3, 2 / 3] @ Q, [1 / 3, 2 / 3])
ruin = lambda p, k, n: k / n if p == 0.5 else (1 - ((1 - p) / p) ** k) / (1 - ((1 - p) / p) ** n)
assert near(ruin(0.49, 50, 100), 0.119, 0.001) and near(ruin(18 / 38, 50, 100), 0.005, 0.0005) and near(18 / 38, 0.474, 0.001)
assert np.allclose([0.8 * 2 - 0.6, 0.8 * 0.75], [1.0, 0.6]) and np.allclose(np.cumprod([0.9, 0.8, 0.5]), [0.9, 0.72, 0.36])
TEXT = "the tea is hot . the tea is good . the day is hot . tea is good for the day .".split()
AFTER = {}
for a, b in zip(TEXT, TEXT[1:]):
    AFTER.setdefault(a, {}).setdefault(b, 0)
    AFTER[a][b] += 1
assert AFTER["the"] == {"tea": 2, "day": 2} and AFTER["tea"] == {"is": 3} and AFTER["is"] == {"hot": 2, "good": 2} and AFTER["good"] == {".": 1, "for": 1} and AFTER["day"] == {"is": 1, ".": 1}
assert "day is good" not in " ".join(TEXT)

# ---------------------------------------------------------------------------
# Real experiments
# ---------------------------------------------------------------------------
r = np.random.default_rng(0)
STEPS = [25, 100, 400, 1600]
FAR = []
for n in STEPS:
    s = r.choice([-1, 1], size=(20000, n)).sum(1)
    FAR.append((np.sqrt(np.mean(s ** 2)), np.abs(s).mean(), np.abs(s).mean() / n))
print("far", np.round(FAR, 3))
assert all(near(f[0], n ** 0.5, 0.02 * n ** 0.5) for f, n in zip(FAR, STEPS))

WALK = np.cumsum(np.random.default_rng(3).choice([-1, 1], size=(2, 2000)), axis=1) / 10


def ring_mixing(n):
    M = np.zeros((n, n))
    for i in range(n):
        M[i, i], M[i, (i + 1) % n], M[i, (i - 1) % n] = 0.5, 0.25, 0.25
    p, k = np.eye(n)[0], 0
    while np.abs(p - 1 / n).sum() / 2 > 0.25:
        p, k = p @ M, k + 1
    return k


MIX = [ring_mixing(n) for n in (10, 20, 40, 80)]
print("mixing", MIX)
assert MIX == [10, 38, 152, 608]

BETA = np.linspace(1e-4, 0.02, 1000)
LEFT = np.cumprod(1 - BETA)
r = np.random.default_rng(0)
x0 = np.where(r.random(20000) < 0.7, -2, 2) + 0.3 * r.normal(size=20000)
FORWARD = []
for t in (0, 100, 250, 500, 1000):
    a = LEFT[t - 1] if t else 1.0
    x = np.sqrt(a) * x0 + np.sqrt(1 - a) * r.normal(size=20000)
    FORWARD.append((t, np.sqrt(a), np.sqrt(1 - a), (np.abs(x) < 1).mean()))
print("forward", np.round(FORWARD, 3))


def score(x, a):
    s2, m = a * 0.09 + 1 - a, 2 * np.sqrt(a)
    left, right = 0.7 * np.exp(-(x + m) ** 2 / 2 / s2), 0.3 * np.exp(-(x - m) ** 2 / 2 / s2)
    return (left * (-m - x) + right * (m - x)) / (left + right) / s2


x = r.normal(size=20000)
for t in range(999, -1, -1):
    x = (x + BETA[t] * score(x, LEFT[t])) / np.sqrt(1 - BETA[t]) + (np.sqrt(BETA[t]) * r.normal(size=20000) if t else 0)
BACK = ((x < 0).mean(), x[x < 0].mean(), x[x < 0].std())
print("back", np.round(BACK, 3))
assert near(BACK[0], 0.70, 0.015) and near(BACK[1], -2, 0.02) and near(BACK[2], 0.3, 0.02)

ALONE = r.normal(size=20000)
for t in range(999, -1, -1):
    ALONE = (ALONE + BETA[t] * score(ALONE, LEFT[t])) / np.sqrt(1 - BETA[t])
print("without new noise", ALONE.mean().round(3), ALONE.std().round(4))
assert near(ALONE.mean(), -1.97, 0.01) and ALONE.std() < 0.005

TRACE = """rain = 1.0
rain = round(rain * 0.8 + (1 - rain) * 0.4, 3)
rain = round(rain * 0.8 + (1 - rain) * 0.4, 3)
rain = round(rain * 0.8 + (1 - rain) * 0.4, 3)
always = 2 / 3
gap = round(rain - always, 3)"""

CODE_CHAIN = """import numpy as np
P = np.array([[0.8, 0.2],                                     # after rain : rain, dry
              [0.4, 0.6]])                                    # after dry  : rain, dry
rainy, dry = np.array([1.0, 0.0]), np.array([0.0, 1.0])
print('day   if it rains today   if it is dry today')
for day in range(9):
    if day in (0, 1, 2, 4, 8):
        print(f'{day:>3} {rainy[0]:>16.3f} {dry[0]:>20.3f}')
    rainy, dry = rainy @ P, dry @ P

values, vectors = np.linalg.eig(P.T)                          # the distribution that no longer changes
v = vectors[:, np.argmax(values.real)].real
print('eigenvalues:', np.sort(values)[::-1].round(2), '| stationary:', (v / v.sum()).round(3))

rng = np.random.default_rng(0)                                # and now live through 100,000 days
today, count = 0, 0
for u in rng.random(100_000):
    today = 0 if u < P[today, 0] else 1
    count += today == 0
print(f'share of rainy days in one long life: {count / 100_000:.3f}')"""

CODE_WALK = """import numpy as np
rng = np.random.default_rng(0)
print(' steps   typical distance   square root   distance per step')
for n in (25, 100, 400, 1600):
    end = rng.choice([-1, 1], size=(20_000, n)).sum(axis=1)   # 20,000 people, n coin tosses each
    print(f'{n:>6} {np.sqrt((end ** 2).mean()):>18.1f} {n ** 0.5:>13.1f} {np.abs(end).mean() / n:>19.3f}')

# Gambling: start with 50, win or lose 1 each time, stop at 0 or 100
def reaches_100(p):
    q = (1 - p) / p
    return 0.5 if p == 0.5 else (1 - q ** 50) / (1 - q ** 100)
for name, p in (('a fair coin', 0.5), ('a coin with 49%', 0.49), ('roulette, red', 18 / 38)):
    print(f'{name:<16} chance of doubling the money: {reaches_100(p):.1%}')"""

CODE_LIB = """import numpy as np
rng = np.random.default_rng(0)
betas = np.linspace(1e-4, 0.02, 1000)                         # the schedule of the first diffusion models (DDPM, 2020)
left = np.cumprod(1 - betas)                                  # how much of the original is still there

x0 = np.where(rng.random(5000) < 0.7, -2, 2) + 0.3 * rng.normal(size=5000)       # the 'pictures': 70% near -2, 30% near +2
for t in (1, 100, 250, 500, 1000):
    a = left[t - 1]
    x = np.sqrt(a) * x0 + np.sqrt(1 - a) * rng.normal(size=5000)                  # jump straight to step t
    print(f'step {t:>4}: original x {np.sqrt(a):.2f} + noise x {np.sqrt(1 - a):.2f} | between -1 and 1: {np.mean(np.abs(x) < 1):.0%}')

def score(x, a):                                              # which way does the density rise? (a network learns this)
    s2, m = a * 0.09 + 1 - a, 2 * np.sqrt(a)
    l, r = 0.7 * np.exp(-(x + m) ** 2 / 2 / s2), 0.3 * np.exp(-(x - m) ** 2 / 2 / s2)
    return (l * (-m - x) + r * (m - x)) / (l + r) / s2

x = rng.normal(size=5000)                                     # start with nothing but noise
for t in range(999, -1, -1):
    x = (x + betas[t] * score(x, left[t])) / np.sqrt(1 - betas[t])
    if t > 0:
        x += np.sqrt(betas[t]) * rng.normal(size=5000)
print(f'made out of noise: {np.mean(x < 0):.0%} on the left, their mean {x[x < 0].mean():.2f}, spread {x[x < 0].std():.2f}')
print('the original     : 70% on the left, mean -2.00, spread 0.30')"""

UNDERSTAND = [
    story("The Drop of Milk", r"""The niece lets a drop of milk fall into her glass of black tea. White threads sink, curl, branch out. After a minute, everything is the same light brown.

"Now do it backwards," says the helper.

"That's impossible!"

"Why? Each little drop of milk only gets pushed about by the water. Left, right, up, down. If you pushed each one back in exactly the way it came ..."

"... then the threads would come out again," says the niece slowly. "But you'd have to know for every single one which way it was pushed."

Meena takes the glass and drinks it. "People who have too much time let their tea go cold," she says. 

But the niece goes on thinking about it all day. In the evening, she reads that machines paint pictures today in exactly this way: they learn to stir backwards."""),
    callout("u-map", "key-idea", "What this chapter is about", r"""
Until now, chance happened once: one throw, one sample. Now it happens *again and again*, and each step continues from the last one. This gives rise to walks, weather, texts, and pictures made out of noise. Five parts:

1. **The random walk:** how far do you get if you wander without a goal?
2. **Markov chains:** tomorrow depends on today, and on nothing else.
3. **The long run:** why the beginning is forgotten, and why MCMC works.
4. **A machine that writes.**
5. **Diffusion:** from a picture to noise, and back again.

You need the normal distribution (A5), eigenvectors (A3.2), and sampling (A7.3). A good place for a break is after part 3."""),
    callout("u-walk", "definition", "Part 1: The random walk", r"""
Toss a coin. Heads: one step to the right. Tails: one to the left. Again and again. That's a **[[random walk]]**:

$$S_n = X_1 + X_2 + \dots + X_n, \qquad X_i = \pm 1$$

*Where are you on average?* At 0: left and right balance out.

*How far away are you, typically?* The variances of independent steps add up: $1 + 1 + \dots = n$. So the standard deviation is

$$\boxed{\text{typical distance} = \sqrt n}$$

After 100 steps, about 10. In order to get *twice* as far, you need *four times* as many steps. If you walk with a goal, you get $n$ far. Without one, only $\sqrt n$.

If you make the steps smaller and smaller and more and more frequent, you get **Brownian motion**: a jagged curve without any jumps, in which the change over a time $t$ is normally distributed with the variance $t$. Pollen in water moves like this. In 1905, Einstein used it to show that atoms exist."""),
    viz("u-viz-walk", "2,000 steps of a person without a goal, seen from above (start in the middle)", "geometry", {
        "gridSize": 8, "xAxisLabel": "east", "yAxisLabel": "north",
        "points": [{"x": round(float(a), 1), "y": round(float(b), 1), "color": PURPLE, "radius": 2} for a, b in WALK.T[::6]] + [{"x": 0, "y": 0, "color": ORANGE, "radius": 7}]}),
    compare("u-table-walk", "20,000 people, plus or minus 1 per step", ["Number of steps"] + [f"{n:,}" for n in STEPS], [
        ["typical distance"] + [f"{f[0]:.1f}" for f in FAR], ["the square root"] + [f"{n ** 0.5:.0f}" for n in STEPS], ["mean distance per step"] + [f"{f[2]:.2f}" for f in FAR]]),
    counter("u-counter", "It'll balance out in the end",
        "After many tosses, heads and tails even out, so the walker comes back towards 0.",
        "The SHARE evens out: 0.16 steps of distance per toss after 25 tosses, only 0.02 after 1,600. But the DIFFERENCE grows and grows: 4 at the beginning, 32 later. Nothing pulls the walker back. The coin doesn't know that there have just been ten heads in a row. The later tosses don't correct the early ones, they only drown them."),
    worked("u-we-ruin", "Fifty rupees in the pocket", [
        ("The game", r"You bet 1 each time. You stop with 100, or with nothing."),
        ("A fair coin", r"The chance of reaching $N$ if you start with $k$: $\frac kN = \frac{50}{100} = 50\%$."),
        ("A tiny disadvantage", r"You win with 49% instead of 50%. The chance sinks to $12\%$!"),
        ("Roulette, red", r"$\frac{18}{38} = 47.4\%$ per round. The chance of doubling the money: $0.5\%$."),
        ("All at once", r"If you bet all 50 in a single round instead: $47.4\%$. The many small steps give the disadvantage time to have an effect.")],
        "The chance part grows with the square root, and the disadvantage grows with n. In the long run, the disadvantage always wins. The same is true in the other direction for a small advantage."),

    callout("u-markov", "definition", "Part 2: Markov chains", r"""
A **[[Markov chain]]** jumps between *states*. Where it goes next depends only on where it is *now*, and not on how it got there.

All the probabilities are in a table, the **[[transition matrix]]** $P$. $P_{ij}$: the probability of going from $i$ to $j$. Each row has the sum 1.

Weather, for example (rain, dry):

$$P = \begin{pmatrix} 0.8 & 0.2 \\ 0.4 & 0.6 \end{pmatrix}$$

After a rainy day, it rains again with 80%. After a dry one, with 40%.

If $p$ is today's distribution (as a row), then tomorrow's is $p P$, the day after tomorrow's is $p P^2$, and after $k$ days, it's $p P^k$. It's the counting of walks from A7.7, only with probabilities.

**"Doesn't remember" sounds like a big restriction, but it's a question of the state.** If yesterday matters as well, simply make *(yesterday, today)* your state."""),
    worked("u-we-days", "It's raining today. And in two days?", [
        ("Tomorrow", r"$0.8$ rain, $0.2$ dry."),
        ("The day after tomorrow: rain", r"From rain: $0.8 \cdot 0.8 = 0.64$. From dry: $0.2 \cdot 0.4 = 0.08$. Together $0.72$."),
        ("In three days", r"$0.72 \cdot 0.8 + 0.28 \cdot 0.4 = 0.688$."),
        ("And if it's dry today?", r"$0.4$, then $0.4 \cdot 0.8 + 0.6 \cdot 0.4 = 0.56$, then $0.624$."),
        ("Look at both rows", r"$1, 0.8, 0.72, 0.688$ from above, and $0, 0.4, 0.56, 0.624$ from below. They're heading for the same number.")],
        "Which number, and how fast? That's part 3."),
    quick("u-qc-tomorrow", "Today it rains with a probability of 0.5. What's the probability of rain tomorrow?", "0.6", r"$0.5 \cdot 0.8 + 0.5 \cdot 0.4 = 0.6$."),

    callout("u-stationary", "definition", "Part 3: The long run", r"""
There's a distribution that doesn't change any more with a step:

$$\pi P = \pi$$

It's called the **[[stationary distribution]]**. (Written as a column, it's an eigenvector of $P^\top$ with the eigenvalue 1. PageRank was exactly this!) Every chain goes there, *no matter where it starts*, if two conditions are met:

- From each state, you can get to every other one, eventually (*irreducible*).
- It doesn't jump back and forth in a fixed rhythm (*aperiodic*). It's enough if it can sometimes stay where it is.

Two meanings of $\pi$: the forecast for a day *far* in the future, and the share of time that the chain spends in each state over a long life.

**How fast?** The **[[mixing time]]** is the number of steps until the beginning is as good as forgotten. The *second-largest eigenvalue* decides: with each step, the gap is multiplied by it."""),
    worked("u-we-stationary", "How often does it rain in the long run?", [
        ("The balance", r"In the long run, just as many days change from rain to dry as the other way round: $\pi_R \cdot 0.2 = \pi_D \cdot 0.4$."),
        ("Solve", r"$\pi_R = 2 \pi_D$, and together they make 1: $\pi_R = \frac23, \; \pi_D = \frac13$."),
        ("Check", r"$\frac23 \cdot 0.8 + \frac13 \cdot 0.4 = \frac{1.6 + 0.4}{3} = \frac23$ ✓."),
        ("The speed", r"The second eigenvalue is $0.8 - 0.4 = 0.4$. The gap to $\frac23$ after rain: $0.333, \; 0.133, \; 0.053, \; 0.021$. Times $0.4$ each time ✓."),
        ("In words", r"After about 5 days, today's weather says nothing any more about the forecast.")],
        "For weather forecasts, that's roughly true to life, only a bit too pessimistic: today they reach about 10 days."),
    compare("u-table-mix", "A wanderer on a ring: steps until he can be anywhere", ["Places on the ring", "10", "20", "40", "80"], [["steps until mixed"] + [str(v) for v in MIX]]),
    callout("u-mcmc", "key-idea", "Now you can prove why MCMC works", r"""
In A7.3, you walked with the Metropolis algorithm through a distribution, and the visits had the right frequencies in the end. Why?

It's a Markov chain, and you've *built* it in such a way that the target distribution is stationary. For this, it's enough if the traffic is balanced between *every pair* of states (**[[detailed balance]]**):

$$\pi_i P_{ij} = \pi_j P_{ji}$$

Let's say that $j$ is more likely than $i$. Metropolis always accepts the way uphill, and the way downhill only with the probability $\frac{\pi_i}{\pi_j}$:

$$\underbrace{\pi_i \cdot 1}_{\text{uphill}} = \underbrace{\pi_j \cdot \frac{\pi_i}{\pi_j}}_{\text{downhill}} \; \checkmark$$

That's the entire proof. Add up over all $i$, and you get $\pi P = \pi$. And since there's only *one* stationary distribution, the chain ends up there.

The table above also shows the catch: *how fast* it gets there. Twice as long a ring needs **four times** as many steps: $\sqrt n$ again! That's why Hamiltonian Monte Carlo walks with momentum instead of wandering."""),
    worked("u-we-metropolis", "The smallest Metropolis in the world", [
        ("The target", r"Two states with the weights 1 and 2, so $\pi = (\frac13, \frac23)$. The suggestion is always: go to the other one."),
        ("From 1 to 2 (uphill)", r"Always accepted: $P_{12} = 1$."),
        ("From 2 to 1 (downhill)", r"Accepted with $\frac12$: $P_{21} = \frac12$, otherwise stay."),
        ("The balance", r"$\frac13 \cdot 1 = \frac23 \cdot \frac12 = \frac13$ ✓."),
        ("Notice", r"We never needed the $\frac13$ and $\frac23$, only the *ratio* $\frac12$. That's the reason why MCMC works even when nobody can calculate the total sum.")],
        "Most distributions in Bayesian statistics are only known up to such a factor (A5)."),

    callout("u-text", "definition", "Part 4: A machine that writes", r"""
In 1913, Andrei Markov counted the first 20,000 letters of a Russian novel by hand: how often does a vowel follow a consonant? In 1948, Claude Shannon turned it round, and let chance *write* with such counts.

The state is the last word (or the last two, three, ...). The transition matrix comes from counting: after *the*, there was *tea* 2 times and *day* 2 times. So 50% each. Then roll the dice, append the word, and go on from there.

**A language model does the same thing.** It gets the text so far, gives a probability for each possible next word, and draws one. The only difference is how the probabilities come about:

- *Here:* count in a table. With 50,000 words and a memory of 3 words, the table would have $50{,}000^3 = 125{,}000$ billion rows, and nearly all of them would be empty.
- *In a transformer* (Part D): a network *calculates* the row, for contexts that have never occurred before, and with a memory of many thousands of words."""),
    viz("u-viz-words", "What follows what? (from four short sentences)", "graph", {"layout": "manual", "viewBox": {"x": 0, "y": 0, "width": 600, "height": 270}, "nodes": [
        {"id": i, "x": x, "y": y, "label": i, "type": "circle", "size": 58, "color": c} for i, x, y, c in (("the", 60, 135, PURPLE), ("tea", 190, 60, BLUE), ("day", 190, 210, BLUE), ("is", 320, 135, PURPLE), ("hot", 440, 60, ORANGE), ("good", 440, 210, ORANGE), ("END", 550, 135, GREY))],
        "edges": [{"from": a, "to": b, "label": l, "directed": True} for a, b, l in (("the", "tea", "1/2"), ("the", "day", "1/2"), ("tea", "is", "1"), ("day", "is", "1/2"), ("is", "hot", "1/2"), ("is", "good", "1/2"), ("hot", "END", "1"), ("good", "END", "1/2"))]}),
    worked("u-we-text", "Counting and writing", [
        ("The text", r"*the tea is hot . the tea is good . the day is hot . tea is good for the day .*"),
        ("After \"the\"", r"*tea, tea, day, day*: $\frac12$ and $\frac12$."),
        ("After \"is\"", r"*hot, good, hot, good*: $\frac12$ and $\frac12$."),
        ("After \"good\" and \"day\"", r"*good:* end or *for*, $\frac12$ each. *day:* *is* or end, $\frac12$ each."),
        ("A new sentence", r"*the day is good .* has the probability (given that it begins with *the*) $\frac12 \cdot \frac12 \cdot \frac12 \cdot \frac12 = \frac{1}{16}$. It isn't in the text anywhere! The chain has invented it.")],
        "The longer the memory, the better the sentences sound, and the more often they're simply copied from the original."),
    fill("u-fill", "Your turn: a chain for the helper", [
        r"If he's punctual today, he'll be punctual tomorrow with $0.9$. If he's late, he'll be punctual tomorrow with $0.6$.",
        (r"He's late today. Punctual tomorrow: $\;?$", "0.6"),
        (r"Punctual the day after tomorrow: $0.6 \cdot 0.9 + 0.4 \cdot 0.6 = \;?$", "0.78"),
        (r"In the long run: $\pi_P \cdot 0.1 = \pi_L \cdot 0.6$. So $\pi_P$ is how many times $\pi_L$?", "6"),
        (r"With how many days out of 7 is he late in the long run? $\;?$", "1"),
        (r"The second eigenvalue: $0.9 - 0.6 = \;?$", "0.3")],
        r"One day per week. And the gap shrinks to 30% each day, so the past is quickly forgotten."),

    callout("u-diffusion", "definition", "Part 5: Diffusion", r"""
Now the drop of milk. Take a picture $x_0$. In each step, make it a tiny bit weaker, and add a tiny bit of noise:

$$x_t = \sqrt{1 - \beta_t}\; x_{t-1} + \sqrt{\beta_t}\; \varepsilon, \qquad \varepsilon \sim \mathcal N(0, 1)$$

This is a Markov chain: the **[[forward process]]**. The two square roots are chosen in such a way that the variance stays at 1: $(1 - \beta) \cdot 1 + \beta = 1$. After 1,000 steps, *every* picture has turned into pure noise. The stationary distribution is $\mathcal N(0, 1)$.

**The shortcut.** You don't need to calculate all the steps. Sums of normal distributions are normal again, so you can jump straight to step $t$:

$$x_t = \sqrt{\bar\alpha_t}\; x_0 + \sqrt{1 - \bar\alpha_t}\; \varepsilon, \qquad \bar\alpha_t = \prod_{s \le t} (1 - \beta_s)$$

$\bar\alpha_t$ tells you how much of the original is still there. The list of the $\beta$ values is called the **[[noise schedule]]**.

**Learning is now quite simple:** take a picture, a random $t$, mix in noise, and ask a network: *which noise did I put in?* The loss is the squared error. Nothing else!"""),
    viz("u-viz-diffusion", "The distribution of the pictures while it dissolves", "function-plot", {
        "x": {"min": -4, "max": 4, "label": "value"}, "y": {"min": 0, "max": 1, "label": "density"},
        "params": [{"name": "a", "min": 0, "max": 1, "step": 0.02, "value": 0.9, "label": "how much of the original is left"}],
        "functions": [{"expr": "0.7*exp(-(x+2*sqrt(a))^2/(2*(1-0.91*a)))/sqrt(2*pi*(1-0.91*a))+0.3*exp(-(x-2*sqrt(a))^2/(2*(1-0.91*a)))/sqrt(2*pi*(1-0.91*a))", "label": "now", "color": PURPLE}, {"expr": "exp(-x^2/2)/sqrt(2*pi)", "label": "pure noise", "color": GREY, "dashed": True}],
        "instructions": "Pull the slider from 1 to 0. Two narrow heaps (70% on the left, 30% on the right) become wider, move together, and end up as one bell. Now pull it back again: this is what a diffusion model does."}),
    worked("u-we-noise", "Mixing in and taking out", [
        ("The schedule", r"Two steps with $\beta = 0.2$ and $\beta = 0.25$: $\bar\alpha = 0.8 \cdot 0.75 = 0.6$."),
        ("Mix", r"With $\bar\alpha = 0.64$, $x_0 = 2$ and noise $\varepsilon = -1$: $x = 0.8 \cdot 2 + 0.6 \cdot (-1) = 1$."),
        ("Take out", r"If somebody knows the noise: $x_0 = \frac{1 - 0.6 \cdot (-1)}{0.8} = \frac{1.6}{0.8} = 2$ ✓."),
        ("The catch", r"Nobody knows the noise. The network can only *estimate* it. At $t = 1000$, that's impossible in a single step: too many pictures could have become this noise."),
        ("So in small steps", r"Take out only a tiny bit, look again, estimate again. A thousand times.")],
        "At the beginning, the coarse shape is decided, and at the end, the fine details."),
    callout("u-back", "definition", "The way back", r"""
Is there really a way back? Yes, and that's the astonishing part. If you know in which direction the density rises at each point (the **[[score]]**, $\nabla_x \log p_t(x)$), each step can be reversed:

$$x_{t-1} = \frac{x_t + \beta_t \, \text{score}(x_t)}{\sqrt{1 - \beta_t}} + \sqrt{\beta_t}\; z$$

*A little step towards where there's more, plus a bit of new noise.* It's again a random walk, but one with a compass. (Knowing the noise and knowing the score is the same thing: $\text{score} = -\frac{\varepsilon}{\sqrt{1 - \bar\alpha_t}}$, if you put in the mean estimate for $\varepsilon$.)"""),
    compare("u-table-forward", "20,000 numbers instead of pictures, schedule of the first models (DDPM)", ["Step", "Original times", "Noise times", "Between −1 and 1"], [[f"{t}", f"{a:.2f}", f"{b:.2f}", f"{100 * c:.0f}%"] for t, a, b, c in FORWARD]),
    worked("u-we-back", "Does the way back really work?", [
        ("There", rf"At the beginning, hardly anything lies between −1 and 1 ({100 * FORWARD[0][3]:.0f}%), because the heaps are at −2 and 2. At the end, it's {100 * FORWARD[4][3]:.0f}%: exactly like a normal distribution."),
        ("Back", r"We start with 20,000 *new* random numbers that have nothing to do with the originals, and go 1,000 steps backwards. In this small example, we can calculate the score exactly."),
        ("The result", rf"{100 * BACK[0]:.0f}% on the left (70% would be right), with the mean ${BACK[1]:.2f}$ and the spread ${BACK[2]:.2f}$ (right: $-2$ and $0.3$)."),
        ("Understand what this means", r"These aren't the old numbers. They're *new* ones, from the same distribution. In the case of pictures: a cat that never existed."),
        ("What's missing for real pictures?", r"Only the score. For a million pixels, nobody can write it down, so a neural network learns it.")],
        "So a diffusion model consists of a random process that you know by heart, plus one network for the compass."),
    predict("u-prediction-noise", "In the way back, a bit of NEW noise is added in every step. What happens if you leave it out, with the formula otherwise unchanged?", ["The results become sharper and better", "Nothing, because the noise averages out", "Practically all the results become the same", "The numbers become infinitely large"], 2,
        rf"We tried it: all 20,000 numbers end up at ${ALONE.mean():.2f}$, with a spread of only ${ALONE.std():.3f}$. The compass always points to where there's more. Without the noise, nothing holds against it, and everybody crowds together at one summit. (There are other formulas without noise, such as DDIM, but they take only half a step with the compass.)"),
    compare("u-table", "Everything at a glance", ["Process", "The next step", "In the long run"], [
        ["random walk", "one step in a random direction", "spreads for ever, like the square root of n"], ["Markov chain", "a row of the table", "stationary distribution"], ["MCMC", "suggest, then accept or stay", "exactly the distribution you want"], ["text generator", "draw a word according to its probability", "endless text in the style of the original"], ["diffusion, there", "weaken, and add noise", "pure noise"], ["diffusion, back", "follow the compass, and add noise", "new examples"]]),
    pitfall("u-pitfall-memory", "Our customers are a Markov chain: active, sleeping, gone. So we multiply the monthly matrix 12 times, and get the numbers for next year.",
        "Check whether the memory is really unnecessary. Take the *two-month* transitions from the data, and compare them with $P^2$. With customers, they often don't match: somebody who's only been sleeping for one month comes back much more easily than somebody who's been sleeping for eight. But both are in the state *sleeping*. The remedy: finer states (*sleeping for 1, 2, 3+ months*). And the matrix itself may change over time (drift, B7.6)."),
    pitfall("u-pitfall-start", "The chain has run for 10,000 steps, so I've got 10,000 samples.",
        "No, for two reasons. First, the beginning still comes from your starting point: throw away the first part (*burn-in*), at least a few mixing times. Second, neighbouring steps resemble each other, so they count for less (the *effective* sample size, A7.3). Start several chains at different places, and see whether they all tell the same story. If they don't, none of them has mixed."),
    deeper("u-deeper", "SGD as a random process, and hidden chains", r"""
**The gap shrinks like $\lambda_2^k$.** If you write the starting distribution in the eigenvectors of $P^\top$, you get $pP^k = \pi + c_2 \lambda_2^k v_2 + \dots$, because the largest eigenvalue is 1. All the others are smaller in absolute value and die out, the second-largest one last. The *spectral gap* $1 - |\lambda_2|$ therefore decides on the mixing time (about $\frac{1}{1 - |\lambda_2|}$). On a graph, it's directly related to the second eigenvalue of the Laplacian from A7.7: a bottleneck means slow mixing. That's why MCMC gets stuck between two far-off peaks.

**Hidden Markov models (HMM).** You don't see the state itself, only a trace of it: not *healthy or ill*, but the temperature. The *Viterbi algorithm* finds the most probable hidden sequence, and it does so by dynamic programming in $n \cdot k^2$ steps instead of $k^n$. For decades, this was the heart of speech recognition, and it's still used for finding genes in DNA.

**Markov decision processes.** If you may choose an *action* in each state, and get a reward for it, you're in reinforcement learning. The most important equation there (Bellman) says: *value of a state = reward now + expected value of the next one.*

**Continuous time.** With infinitely small steps, the forward process becomes a *stochastic differential equation*: $dx = -\frac12 \beta x \, dt + \sqrt\beta \, dW$. Pull towards the middle, plus trembling. The theorem behind the way back (Anderson, 1982) is about 40 years older than its most famous application. And there's even an equation *without* noise that has the same distribution at each moment. With this, you need 20 to 50 steps instead of 1,000 (*DDIM*, *flow matching*).

**Stochastic gradient descent** is a random process as well: the gradient of a small batch is the true one plus noise. With a constant learning rate, it doesn't come to rest in the minimum, but trembles around it, in a cloud whose width is proportional to $\sqrt{\text{learning rate}}$. That's why you lower the learning rate towards the end. And if you add exactly the right amount of noise on purpose (*Langevin dynamics*), the training becomes MCMC.

**The schedule.** With the linear schedule, the picture is already ruined after half of the steps ($\bar\alpha_{500} = 0.08$), and the second half learns little. The *cosine schedule* destroys it more evenly ($\bar\alpha_{500} = 0.49$), and gives better pictures with the same effort."""),
    case_study(r"""**Pictures from noise.** Stable Diffusion, DALL-E and Midjourney use the idea of part 5. The description in words is an additional input for the network: *which noise is in here, if this is supposed to be a fox in the snow?* In order to save effort, Stable Diffusion doesn't work with the pixels themselves, but with a compressed version of about 1/48 of the size.

**Proteins.** With *RFdiffusion*, researchers begin with a random cloud of points in space, and go backwards to a protein that has never existed. In 2024, half of the Nobel Prize in Chemistry went to David Baker for designing proteins.

**Prices.** For a hundred years, people have been modelling share prices as a random walk. The simplest forecast for tomorrow is: *the same as today*. If your model can't beat that (B7.3), then it hasn't found anything. The famous Black–Scholes formula for options is calculus with Brownian motion.

**Waiting.** How many counters does a post office need? How many servers does a website need? Customers come at random and are served at random: this is a Markov chain on the numbers 0, 1, 2, ... It shows something that surprises everybody: at 80% load, there are on average 4 people in the shop, and at 95%, it's 19. So a system that's always fully loaded isn't efficient. It's a traffic jam."""),
    summary(["A random walk gets as far as the square root of n. For twice the distance, you need four times as many steps.",
             "A Markov chain only knows the present. All its rules are in one table with row sums of 1.",
             "After k steps: multiply by P k times. In the long run, the start is forgotten.",
             "The second-largest eigenvalue decides how fast. Bottlenecks make it slow.",
             "MCMC works because uphill and downhill traffic are balanced for each pair.",
             "Language models draw word after word, like a Markov chain with a very long memory and a calculated table.",
             "Diffusion: weaken and add noise, with a direct shortcut to each step. The network learns to estimate the noise.",
             "Backwards, you follow the compass (the score) in small steps, and new examples come out."],
            [r"\text{distance} \approx \sqrt n", r"\pi P = \pi", r"x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \varepsilon"]),
]

REINFORCE = ([
    trace_block("r-trace", "Three days of weather", TRACE, ["It's raining today: certain.", "Tomorrow: from rain with 0.8, from dry with 0.4.", "The day after tomorrow. The same rule, starting from 0.8.", "In three days.", "The long run.", "The gap that's still left: 0.4³ of the first one."], [(1, "rain"), (2, "rain"), (3, "rain")]),
    runnable("r-code-walk", "How far do you get without a goal?", CODE_WALK),
    runnable("r-code-chain", "Three ways to the long run", CODE_CHAIN),
    runnable("r-code-lib", "The way you'd do it at work: a complete diffusion model in 20 lines", CODE_LIB),
    spot("Find the flaw", [r"A chain has the matrix $P = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}$. Each row has the sum 1.", r"The distribution $(\frac12, \frac12)$ satisfies $\pi P = \pi$, so it's stationary.",
        r"So after many steps, the chain is in state 1 with a probability of $\frac12$, no matter where it started.", r"In a long life, it spends half of the time in each of the two states."], 2,
        r"This chain jumps back and forth in a fixed rhythm: if you start in 1, you're *certainly* in 1 after each even number of steps. Nothing is ever forgotten, because it's periodic (the second eigenvalue is $-1$). The time share (last step) is right all the same."),
    matching("Which process is it?", [("The position of a grain of pollen in water", "Brownian motion"), ("Active, sleeping, gone: from month to month", "A Markov chain"), ("Accept uphill always, downhill sometimes", "The Metropolis algorithm"), ("Weaken a picture a little, add a little noise", "Forward process of diffusion"), ("Only a fever is visible, not the illness itself", "A hidden Markov model")],
        "They all have the same skeleton: a state, a rule for the next step, and chance."),
    cards([("How far does a random walk get in n steps?", "Typically √n."), ("What does 'Markov' mean?", "The next step depends only on the present state, not on the past."), ("How do you calculate the distribution after k steps?", "Multiply the starting distribution by P k times."), ("What's a stationary distribution?", "One that doesn't change with a step: πP = π."),
           ("What determines the mixing time?", "The second-largest eigenvalue: the gap shrinks by this factor with each step."), ("What's detailed balance?", "For each pair, as much traffic flows there as back. Then π is stationary."), ("What does a diffusion model learn?", "To estimate the noise that was mixed in (or the score, which is the same)."), ("What's ᾱₜ?", "The product of all (1 − β) up to t: how much of the original is still there.")]),
    explain("In 3–5 sentences, explain to a friend how a computer paints a picture that has never existed, starting with noise.", "For training, you take real pictures and mix in more and more noise, step by step, until nothing can be recognized. At each step, a network has to guess which noise has just been added. When it's good at this, you give it nothing but noise. It says what looks like noise in it, you take away a tiny bit of this, and ask again. After many small steps, a picture remains that fits the pictures it has learned from, but that isn't any of them.",
            ["Mix noise into real pictures, step by step", "A network learns to guess the noise", "Start with pure noise and take away a little each time", "The result is new, but from the same distribution"]),
], practices([
    ("calculator", r"A bus: if it's punctual today, it will be tomorrow with $0.9$. If it's late today, it will be punctual tomorrow with $0.5$. (a) It's late today. What's the chance that it's punctual in two days? (b) What share of the days is it late in the long run? (c) How long does a streak of late days last on average?",
     r"""$P = \begin{pmatrix} 0.9 & 0.1 \\ 0.5 & 0.5 \end{pmatrix}$ (punctual, late).

**(a)** Tomorrow: $(0.5, 0.5)$. The day after tomorrow, punctual: $0.5 \cdot 0.9 + 0.5 \cdot 0.5 = 0.45 + 0.25 = 0.70$.

**(b)** Balance: $\pi_P \cdot 0.1 = \pi_L \cdot 0.5$, so $\pi_P = 5\pi_L$. Together 1: $\pi_L = \frac16 \approx 17\%$.

Check: $\frac56 \cdot 0.9 + \frac16 \cdot 0.5 = 0.75 + 0.083 = 0.833 = \frac56$ ✓.

**(c)** On each late day, the streak ends with the probability $0.5$. The mean waiting time is $\frac{1}{0.5} = 2$ days (geometric distribution, A5).

In the same way, a punctual streak lasts $\frac{1}{0.1} = 10$ days. And $\frac{2}{2 + 10} = \frac16$: the same answer as in (b), by a completely different way!

**The interesting thing about it:** if the bus were late with $\frac16$ *independently* every day, a streak would last only $\frac{1}{5/6} = 1.2$ days. The same *share* of late days, but in a chain, they come in clumps. For passengers, this makes a great difference."""),
    ("calculator", r"A schedule with three steps: $\beta = 0.1, \; 0.2, \; 0.5$. Calculate $\bar\alpha_1, \bar\alpha_2, \bar\alpha_3$. Jump with $x_0 = 3$ and $\varepsilon = 1$ straight to step 3. A network estimates the noise as $\hat\varepsilon = 0.8$ instead of 1. What does it take for $x_0$? Why would the same error be more harmful with an even smaller $\bar\alpha$?",
     r"""**The products:** $\bar\alpha_1 = 0.9$. $\bar\alpha_2 = 0.9 \cdot 0.8 = 0.72$. $\bar\alpha_3 = 0.72 \cdot 0.5 = 0.36$.

**The jump:** $x_3 = \sqrt{0.36} \cdot 3 + \sqrt{0.64} \cdot 1 = 1.8 + 0.8 = 2.6$.

**Taking the noise out** with $\hat\varepsilon = 0.8$:

$$\hat x_0 = \frac{2.6 - 0.8 \cdot 0.8}{0.6} = \frac{1.96}{0.6} = 3.27$$

instead of 3. The error in the noise was $0.2$, and in the picture, it's $0.27$.

**In general:** the error is multiplied by $\frac{\sqrt{1 - \bar\alpha}}{\sqrt{\bar\alpha}}$. Here $\frac{0.8}{0.6} = 1.33$. With $\bar\alpha = 0.01$, it would already be $\frac{0.995}{0.1} \approx 10$: an error of $0.2$ becomes 2.

That's why you don't believe the first estimate at high noise. You go one small step in its direction, and ask again. The later estimates correct the earlier ones."""),
    ("help", "Your colleague has built a text generator with a Markov chain from 200 recipes of Meena's. With a memory of 1 word, nonsense comes out. With 5 words, perfect sentences. \"The longer, the better,\" he says. What's really happening? How do you measure which length is right? What's the difference to a transformer with a memory of 8,000 words?",
     r"""**What's really happening:** 200 recipes are perhaps 30,000 words. Nearly every sequence of 5 words occurs in it *exactly once*. So the table has only one possible continuation in each row, with a probability of 100%. The generator doesn't write: it *copies out*. The sentences are perfect because they're Meena's own.

It's pure overfitting. The memory plays the same role as the depth of a tree (B3.5).

**How do you show this to him?** Take the generated text, and look for sequences of 8 words in the original. With a memory of 5, you'll find nearly all of them.

**How do you measure the right length?** Hold back 20 recipes. Calculate the probability the chain gives to these *unknown* texts, for memories of 1, 2, 3, ... (as the mean log probability per word, i.e. cross-entropy, A6.1). With a length of 5, most sequences are unknown: probability 0, log minus infinity. So you need a safety net:

- *Smoothing:* give each word a tiny basic probability.
- *Backing off:* if the 3 words are unknown, look at 2, then at 1.

The best length will probably be 2.

**And the transformer?** In its case, too, almost every context of 8,000 words is unique. But it has no table with rows. It *calculates* the probabilities, and similar contexts give similar results because similar words have similar vectors. If it's seen *stir the lentils until*, it knows something about *stir the beans until*. For the table, these are two rows that have nothing to do with each other.

(But large models, too, copy out if a text occurred very often in the training. The effect is the same, only rarer.)"""),
    ("help", "For an app, you're supposed to shuffle a list of 10,000 songs. A colleague does it like this: choose two neighbouring songs at random, swap them, and repeat this 100,000 times. The users complain: \"Songs from the same album still come one after the other!\" What's the problem, explained with the ideas of this chapter? How do you do it right?",
     r"""**It's a Markov chain.** The state is the entire order. The stationary distribution really is *all orders equally likely*, so the idea isn't wrong. But the chain hasn't *mixed* yet.

**Estimate:** follow a single song. With each swap, it's affected with a probability of about $\frac{2}{10{,}000}$. With 100,000 swaps, it moves about 20 times, each time by one place to the left or right: a random walk with 20 steps. Typical distance: $\sqrt{20} \approx 4.5$ places. In a list with 10,000! So albums stay together, of course.

**How many swaps would be necessary?** The song would have to get about 10,000 places far, so it needs $10{,}000^2 = 10^8$ steps *of its own*, and with every swap, only 2 of 10,000 songs move: so around $5 \cdot 10^{11}$ swaps. Hopeless.

**Do it right (Fisher–Yates):** go from the back to the front. Swap the last song with a *random* one from the whole list, then the last but one with a random one from the rest, and so on. After 9,999 swaps, *exactly* all orders are equally likely. No mixing time, no approximation. In Python: `random.shuffle`.

**The difference:** the first method takes tiny steps, the second one jumps anywhere at once.

**And one more surprise:** even then, users will complain. With genuine chance, two songs by the same artist come one after the other quite often. People expect chance to be *more evenly spread* than it is. That's why music apps today deliberately shuffle in a less random way, and spread the artists out."""),
    ("help", "**An open problem. There's no recipe this time.** An aid organization looks after 400 hand pumps in villages. If a pump breaks, people walk for hours to get water, and on average, it takes 5 weeks until somebody comes to repair it. There are 3 mechanics, and a notebook for each pump: date of the visit, condition, what was replaced. How can you use the ideas of this chapter to plan where the mechanics drive each week? What do you need to know, what do you assume, and how do you find out if it's working?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. The states.** *Good, worn, broken.* From the notebooks: how often does *good* become *worn* within a month, and *worn* become *broken*? This gives a transition matrix. Perhaps: good → worn 6%, worn → broken 25%. With this, you calculate for each pump *how probable it is that it's broken now*, even though nobody has been there for weeks: start with the last visit, and multiply for each month.

**2. Is the memory really unnecessary?** Presumably not. A pump that's 10 years old wears out faster than a new one, sandy water destroys seals, and a pump for 800 people is used more than one for 80. So have several matrices (by age, soil, number of users). With 400 notebooks, no more than 3 or 4 groups, otherwise there's nothing left to count.

**3. The gaps in the data.** You only see the condition at the *visits*. If it was good in January and broken in June, you don't know when it happened. So don't count single steps, but look for the matrix whose *powers* fit the observed pairs best (maximum likelihood, A6.2). And pumps that were visited because somebody complained are broken more often: that's not a random sample.

**4. Where to drive?** Not simply to the pump that's most probably broken. The benefit of a visit = probability that it's broken × number of people × distance to the next source of water. Plus: a *worn* seal for 2 dollars, replaced in time, saves a breakdown. Then combine it into routes: a mechanic who's already in the valley should also look at the three neighbouring pumps. (That's an optimization problem, A6.4.)

**5. The simplest improvement has nothing to do with mathematics.** Give one person per village a phone number, and a small reward for a message: *pump is broken*. Then you no longer need to guess the state! After that, the model is only needed for the *worn* ones. Always ask first: can we *measure* it instead of estimating it?

**6. Is it working?** Measure *days without water × people*, not the number of repairs. Begin in one of two similar districts, and compare over half a year. And ask the mechanics each week: where was the plan nonsense? They know which road is flooded in July.

Point 5 is the one that many forget because the mathematics is so beautiful."""),
]))

PRACTICE = (maths([
    (r"A random walk with steps of $\pm 1$. What's the typical distance (standard deviation) after 900 steps?", "30", 0.001, r"$\sqrt{900}$"),
    (r"After 1 hour, a particle has drifted 2 mm (typically). How many hours does it take until it's 6 mm?", "9", 0.001, r"Three times as far: $3^2$."),
    (r"You start with 20 and stop at 0 or 80. The coin is fair. What's the probability of reaching 80?", "0.25", 0.001, r"$\frac{20}{80}$"),
    (r"$P = \begin{pmatrix} 0.7 & 0.3 \\ 0.5 & 0.5 \end{pmatrix}$, and you start in state 1. What's the probability of being in state 1 after two steps?", "0.64", 0.001, r"$0.7 \cdot 0.7 + 0.3 \cdot 0.5$"),
    (r"The same chain in the long run: what share of the time is it in state 1?", "0.625", 0.001, r"$\pi_1 \cdot 0.3 = \pi_2 \cdot 0.5$, so $\frac58$."),
    (r"The second eigenvalue is $0.5$. The gap is $0.4$ today. How large is it after 3 steps?", "0.05", 0.0005, r"$0.4 \cdot 0.5^3$"),
    (r"In a text, *green* is followed by *tea* 6 times, by *tree* 3 times, and by *door* once. What's the probability of *tea* after *green*?", "0.6", 0.001, r"$\frac{6}{10}$"),
    (r"$\beta_1 = 0.1$ and $\beta_2 = 0.3$. What's $\bar\alpha_2$?", "0.63", 0.001, r"$0.9 \cdot 0.7$"),
    (r"$\bar\alpha = 0.36$, $x_0 = 5$, $\varepsilon = -0.5$. What's $x_t$?", "2.6", 0.001, r"$0.6 \cdot 5 + 0.8 \cdot (-0.5)$"),
]), coding([
    ("Write `tomorrow(p, P)`: today's distribution `p` (a list) and the transition matrix `P` (a list of rows) give the distribution of tomorrow, rounded to 4 decimals.",
     "def tomorrow(p, P):\n    # TODO\n    pass\n\nprint(tomorrow([1, 0], [[0.8, 0.2], [0.4, 0.6]]))",
     "def tomorrow(p, P):\n    return [round(sum(p[i] * P[i][j] for i in range(len(p))), 4) for j in range(len(P[0]))]\n\nprint(tomorrow([1, 0], [[0.8, 0.2], [0.4, 0.6]]))",
     "_P = [[0.8, 0.2], [0.4, 0.6]]\nassert tomorrow([1, 0], _P) is not None, 'nothing is returned yet'\nassert tomorrow([1, 0], _P) == [0.8, 0.2]\nassert tomorrow([0.8, 0.2], _P) == [0.72, 0.28]\n_T = [[0.5, 0.5, 0], [0, 0.5, 0.5], [0.2, 0, 0.8]]\n_r = tomorrow([0.2, 0.3, 0.5], _T)\nassert _r == [0.2, 0.25, 0.55] and abs(sum(_r) - 1) < 1e-9",
     ["For each target state j: add up over all the starting states i.", "`p[i] * P[i][j]`"]),
    ("Write `count_pairs(words)`: a dictionary of dictionaries. `count_pairs(words)[a][b]` is how often the word `b` comes directly after `a`.",
     "def count_pairs(words):\n    # TODO\n    pass\n\nprint(count_pairs('the tea is hot the tea'.split()))",
     "def count_pairs(words):\n    result = {}\n    for a, b in zip(words, words[1:]):\n        row = result.setdefault(a, {})\n        row[b] = row.get(b, 0) + 1\n    return result\n\nprint(count_pairs('the tea is hot the tea'.split()))",
     "_c = count_pairs('the tea is hot the tea'.split())\nassert _c is not None, 'nothing is returned yet'\nassert _c == {'the': {'tea': 2}, 'tea': {'is': 1}, 'is': {'hot': 1}, 'hot': {'the': 1}}\nassert count_pairs(['alone']) == {}\nassert count_pairs(['a', 'a', 'a', 'b']) == {'a': {'a': 2, 'b': 1}}",
     ["`zip(words, words[1:])` gives all the neighbouring pairs.", "`result.setdefault(a, {})` gives the row for a, and creates it if necessary."]),
    ("Write `how_much_left(betas)`: the list of all `ᾱ` values, i.e. the running products of `1 − β`, rounded to 4 decimals.",
     "def how_much_left(betas):\n    # TODO\n    pass\n\nprint(how_much_left([0.1, 0.2, 0.5]))",
     "def how_much_left(betas):\n    result, left = [], 1\n    for beta in betas:\n        left *= 1 - beta\n        result.append(round(left, 4))\n    return result\n\nprint(how_much_left([0.1, 0.2, 0.5]))",
     "assert how_much_left([0.1]) is not None, 'nothing is returned yet'\nassert how_much_left([0.1, 0.2, 0.5]) == [0.9, 0.72, 0.36]\nassert how_much_left([]) == []\nassert how_much_left([0, 1, 0.5]) == [1, 0, 0]",
     ["Start with 1, and multiply by `1 - beta` in each step.", "Append the interim result every time."]),
]), concepts([
    ("Why does a random walk need four times as many steps for twice the distance?", ["It gets tired", "Because it changes direction four times", "The variances of the steps add up, and the distance is their square root", "Because there are four directions"], 2, "Variance $n$, so distance $\\sqrt n$."),
    ("When does a Markov chain forget where it started?", ["If you can get from everywhere to everywhere, and it doesn't jump in a fixed rhythm", "Always", "Only if all the transitions are equally likely", "Never"], 0, "Irreducible and aperiodic. The second-largest eigenvalue is then smaller than 1 in absolute value."),
    ("Why do you add noise in many small steps with diffusion, and not all at once?", ["To save computing time", "Because noise can't be added at once", "So that the network needs fewer parameters", "Because only a small step can be reversed well: there, it's nearly clear what was there before"], 3, "Out of pure noise, a million pictures are possible. From a slightly noisy picture, hardly more than one."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which statements are true? Select all.", [0, 2, 4], "The walker doesn't return because of a 'balance', and a chain with a fixed rhythm doesn't converge.", {"options": ["Each row of a transition matrix has the sum 1", "After many heads in a row, tails becomes more likely", "The gap to the stationary distribution shrinks by the second eigenvalue with each step", "Every Markov chain converges", "With diffusion, you can jump directly from the original to any step t"]}),
    ("numerical", "Numerical", "Steps of ±1. After how many steps is the typical distance 12?", "144", r"$\sqrt n = 12$, so $n = 144$.", {"tolerance": 0.001}),
    ("true-false", "Theory", "If the day before yesterday also matters, you can't use a Markov chain.", 1, "False: make (yesterday, today) the state. Then it's a Markov chain again, with more states.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", r"$P = \begin{pmatrix} 0.9 & 0.1 \\ 0.3 & 0.7 \end{pmatrix}$. What share of the time does the chain spend in state 1 in the long run?", "0.75", r"$\pi_1 \cdot 0.1 = \pi_2 \cdot 0.3$, so $\pi_1 = 3\pi_2 = 0.75$.", {"tolerance": 0.001}),
    ("mcq", "Intuition", "Why does the Metropolis algorithm only need the ratio of two probabilities?", 3, r"Detailed balance only compares $\pi_i$ and $\pi_j$ with each other. A common factor cancels out.", {"options": ["Because all states are equally likely", "Because it only knows two states", "Because it converges faster that way", "Because the unknown total sum cancels out in it"]}),
    ("numerical", "Numerical", r"$\bar\alpha_t = 0.25$. By what factor is the original multiplied at step $t$?", "0.5", r"$\sqrt{0.25} = 0.5$.", {"tolerance": 0.001}),
    ("debugging", "Coding", "After 1,000 steps, the numbers are huge instead of normally distributed. What's wrong?", 1, "Without weakening, the variance grows by β with every step: a random walk. With `np.sqrt(1 - beta) * x`, it stays at 1.", {"code": "for beta in betas:\n    x = x + np.sqrt(beta) * rng.normal(size=x.shape)",
        "options": ["The square root has to go", "x has to be multiplied by sqrt(1 − beta) first", "The noise must always be the same", "The loop has to run backwards"]}),
    ("interpretation", "Practical", "Three MCMC chains with different starting points show the means 2.1, 2.0 and 7.8 after 5,000 steps. What do you conclude?", 2, "They haven't mixed. Probably there are two far-off peaks. An average of the three would be meaningless.", {"options": ["The mean is about 4", "The third chain has a bug and is deleted", "At least one chain is stuck: the results can't be used yet", "2.0 is right, because it's in the majority"]}),
    ("ordering", "Practical", "Order the steps for training a diffusion model.", [1, 3, 0, 2], "Take a picture, make it noisy, let the network guess, improve it.", {"items": ["Let the network estimate the noise from the noisy picture and t", "Draw a picture from the data, and a random step t", "Reduce the squared error between the estimate and the true noise", "Mix the picture with random noise according to ᾱ"]}),
    ("interview", "Intuition", "An interviewer asks: *\"How does a diffusion model work?\"* Write your answer, then tick the points you covered.",
     ["Forward: a fixed Markov chain that weakens the data and adds Gaussian noise until only noise is left; a closed form jumps to each step", "Training: a network predicts the noise (equivalently, the score) for a random step, with squared error", "Sampling: start from noise and go backwards in small steps; mentions the cost and faster samplers such as DDIM"], "If you can also write down the closed form with the two square roots, you've convinced most interviewers.", {}),
])

STARTER = '''import numpy as np


def walks(rng, walkers, steps):
    # TODO: an array (walkers, steps + 1). Column 0 is 0, and in each step, everybody moves by -1 or +1 at random
    pass


def after(P, start, days):
    # TODO: the distribution after "days" steps, if you begin with the distribution "start"
    pass


def stationary(P):
    # TODO: the distribution with pi P = pi and the sum 1.
    # Tip: a system of equations. (P.T - I) pi = 0, plus one row of ones that must give 1. np.linalg.lstsq
    pass


def mixing(P, limit=0.25):
    # TODO: the number of steps until, for EVERY starting state, half of the sum of |p - pi| is at most "limit"
    pass


def learn(words, order=1):
    # TODO: {state: {next word: count}}. A state is a tuple with the last "order" words
    pass


def probability(model, sentence, order=1):
    # TODO: the product of the probabilities of all the words after the first "order" ones. Unknown: 0
    pass


def write(model, start, length, rng, order=1):
    # TODO: begin with the list "start", and append random words (according to the counts) until there are "length" words.
    # Stop earlier if the state is unknown
    pass


def signal_left(betas):
    # TODO: for each step, the product of all (1 - beta) up to there
    pass


def add_noise(x0, left, noise):
    # TODO: sqrt(left) * original + sqrt(1 - left) * noise
    pass


def remove_noise(x, left, noise):
    # TODO: the other way round: calculate x0 from x and the noise
    pass


def backwards(x, betas, score, rng):
    # TODO: from the last step to the first: x = (x + beta * score(x, left)) / sqrt(1 - beta), with left from signal_left.
    # Then add sqrt(beta) * new noise (rng.normal(size=x.shape)), except in the very last step (t = 0)
    pass


# ---- the demo ----
rng = np.random.default_rng(0)
if walks(rng, 1, 1) is not None:
    path = walks(rng, 5000, 400)
    print("typical distance after 25, 100, 400 steps:", [round(float(path[:, n].std()), 1) for n in (25, 100, 400)])
weather = np.array([[0.8, 0.2], [0.4, 0.6]])
if after(weather, [1, 0], 1) is not None and stationary(weather) is not None:
    print("rain after 1, 2, 3 days:", [round(float(after(weather, [1, 0], d)[0]), 3) for d in (1, 2, 3)], "| in the long run:", stationary(weather).round(3))
if mixing(weather) is not None:
    for n in (10, 20, 40):
        ring = 0.5 * np.eye(n) + 0.25 * (np.roll(np.eye(n), 1, axis=1) + np.roll(np.eye(n), -1, axis=1))
        print(f"a ring with {n} places is mixed after {mixing(ring)} steps")
text = ("the tea is hot . the tea is good . the day is hot . the stall is full . tea is good for the day . "
        "the helper makes the tea . the niece reads the book . the book is good for the niece . the milk is hot . "
        "the helper is late . the niece makes the milk hot . the day is good .").split()
if learn(text) is not None and write(learn(text), ["the"], 5, rng) is not None:
    for order in (1, 3):
        model = learn(text, order)
        line = write(model, text[:order], 16, rng, order)
        print(f"memory {order}:", " ".join(line))
if signal_left([0.1]) is not None and backwards(np.zeros(2), np.array([0.1]), lambda x, a: -x, rng) is not None:
    betas = np.linspace(1e-4, 0.02, 1000)
    left = signal_left(betas)
    print("how much of the original is left after 100, 500, 1000 steps:", np.sqrt(left[[99, 499, 999]]).round(2))

    def score(x, a):   # two heaps: 70% at -2, 30% at +2, spread 0.3
        s2, m = a * 0.09 + 1 - a, 2 * np.sqrt(a)
        l, r = 0.7 * np.exp(-(x + m) ** 2 / 2 / s2), 0.3 * np.exp(-(x - m) ** 2 / 2 / s2)
        return (l * (-m - x) + r * (m - x)) / (l + r) / s2

    new = backwards(rng.normal(size=5000), betas, score, rng)
    for low in np.arange(-3, 3, 0.5):
        print(f"{low:>5.1f} {'#' * int(np.mean((new >= low) & (new < low + 0.5)) * 100)}")
'''
M1 = """import numpy as np
_w = walks(np.random.default_rng(0), 4000, 100)
assert _w is not None, 'walks returns nothing yet'
assert _w.shape == (4000, 101) and np.all(_w[:, 0] == 0), 'everybody starts at 0'
assert np.all(np.abs(np.diff(_w, axis=1)) == 1), 'each step is -1 or +1'
assert 9.5 < _w[:, -1].std() < 10.5 and abs(_w[:, -1].mean()) < 0.7
_P = np.array([[0.8, 0.2], [0.4, 0.6]])
_a = after(_P, [1, 0], 2)
assert _a is not None, 'after returns nothing yet'
assert np.allclose(_a, [0.72, 0.28]) and np.allclose(after(_P, [0.5, 0.5], 1), [0.6, 0.4]) and np.allclose(after(_P, [0, 1], 0), [0, 1])
_s = stationary(_P)
assert _s is not None, 'stationary returns nothing yet'
assert np.allclose(_s, [2 / 3, 1 / 3])
_T = np.array([[0.5, 0.5, 0], [0, 0.2, 0.8], [0.6, 0, 0.4]])
assert np.allclose(stationary(_T) @ _T, stationary(_T)) and np.isclose(stationary(_T).sum(), 1)
assert np.allclose(stationary(np.array([[0, 1.0], [1, 0]])), [0.5, 0.5]), 'also for a chain that jumps back and forth'
_m = mixing(_P)
assert _m is not None, 'mixing returns nothing yet'
assert _m == 2 and mixing(_P, 0.01) == 5, 'the worst starting state counts'
_R = 0.5 * np.eye(10) + 0.25 * (np.roll(np.eye(10), 1, axis=1) + np.roll(np.eye(10), -1, axis=1))
assert mixing(_R) == 10"""
M2 = """import numpy as np
_t = 'the tea is hot . the tea is good . the day is hot . tea is good for the day .'.split()
_l = learn(_t)
assert _l is not None, 'learn returns nothing yet'
assert _l[('the',)] == {'tea': 2, 'day': 2} and _l[('good',)] == {'.': 1, 'for': 1} and _l[('tea',)] == {'is': 3}
_2 = learn(_t, 2)
assert _2[('tea', 'is')] == {'hot': 1, 'good': 2} and _2[('.', 'the')] == {'tea': 1, 'day': 1}
_p = probability(_l, ['the', 'day', 'is', 'good', '.'])
assert _p is not None, 'probability returns nothing yet'
assert np.isclose(_p, 1 / 16)
assert probability(_l, ['the', 'hot']) == 0 and probability(_l, ['moon', 'tea']) == 0, 'unknown: 0, and no crash'
assert np.isclose(probability(_2, ['the', 'tea', 'is', 'good', '.'], 2), 1 * 2 / 3 * 1 / 2)
_g = np.random.default_rng(1)
_x = write(_l, ['the'], 12, _g)
assert _x is not None, 'write returns nothing yet'
assert len(_x) == 12 and _x[0] == 'the' and probability(_l, _x) > 0, 'only transitions that occur in the text'
_f = [write({('a',): {'b': 3, 'c': 1}}, ['a'], 2, _g)[1] for _ in range(3000)]
assert 0.71 < _f.count('b') / 3000 < 0.79, 'draw according to the counts'
assert write({('a',): {'b': 1}}, ['a'], 9, _g) == ['a', 'b'], 'stop if the state is unknown'
_y = write(_2, ['the', 'tea'], 4, _g, 2)
assert len(_y) == 4 and probability(_2, _y, 2) > 0 and _y[:2] == ['the', 'tea']
_z = ['the']
write(_l, _z, 5, _g)
assert _z == ['the'], 'do not change the list start'"""
M3 = """import numpy as np
_b = signal_left([0.1, 0.2, 0.5])
assert _b is not None, 'signal_left returns nothing yet'
assert np.allclose(_b, [0.9, 0.72, 0.36])
_x = add_noise(np.array([2.0, 5.0]), 0.64, np.array([-1.0, 0.5]))
assert _x is not None, 'add_noise returns nothing yet'
assert np.allclose(_x, [1.0, 4.3])
_o = remove_noise(_x, 0.64, np.array([-1.0, 0.5]))
assert _o is not None, 'remove_noise returns nothing yet'
assert np.allclose(_o, [2, 5])
_one = backwards(np.array([1.0, -2.0]), np.array([0.19]), lambda x, a: -x * a, np.random.default_rng(0))
assert _one is not None, 'backwards returns nothing yet'
assert np.allclose(_one, np.array([1.0, -2.0]) * (1 - 0.19 * 0.81) / 0.9), 'no new noise in the last step'
_g = np.random.default_rng(0)
_betas = np.linspace(1e-4, 0.05, 300)
_n = backwards(_g.normal(size=6000), _betas, lambda x, a: (3 * np.sqrt(a) - x) / (a * 0.25 + 1 - a), _g)
assert abs(_n.mean() - 3) < 0.04 and abs(_n.std() - 0.5) < 0.03, 'out of pure noise, a bell at 3 with the spread 0.5 must come'
_seen = []
backwards(np.zeros(1), np.array([0.1, 0.2, 0.5]), lambda x, a: _seen.append(round(float(a), 4)) or -x, _g)
assert _seen == [0.36, 0.72, 0.9], 'from the last step to the first'"""

write_chapter(MODULE, "ma-random-processes", SLUG, "Random Processes", [
    ("random walk", "The sum of random steps. Its typical distance from the start grows with the square root of the number of steps.", r"\sqrt n"),
    ("Markov chain", "A process that jumps between states. The next step depends only on the present state."),
    ("transition matrix", "A table: in row i and column j is the probability of going from i to j. Each row has the sum 1."),
    ("stationary distribution", "The distribution that doesn't change with a step of the chain. Most chains end up there, wherever they start.", r"\pi P = \pi"),
    ("mixing time", "The number of steps until a Markov chain has practically forgotten its starting point."),
    ("detailed balance", "Between each pair of states, equally much traffic flows in both directions. The reason why MCMC works.", r"\pi_i P_{ij} = \pi_j P_{ji}"),
    ("forward process", "The fixed first half of a diffusion model: data are weakened step by step and mixed with noise, until only noise is left."),
    ("noise schedule", "The list that says how much noise is added in each step of the diffusion."),
    ("score", "The direction in which the logarithm of the density rises the fastest. The compass for the way back.", r"\nabla_x \log p(x)"),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, """
**Chance over time.** Build three machines that roll the dice again and again: a weather chain, a writer, and a tiny diffusion model.

1. `walks`, `after`, `stationary` and `mixing`: how far, where to, and how fast?
2. `learn`, `probability` and `write`: a generator that invents sentences.
3. `signal_left`, `add_noise`, `remove_noise` and `backwards`: dissolve something in noise, and bring something new back.

Then read the output. What happens to the mixing time when the ring becomes twice as long? Compare the two texts: which one sounds better, and which one consists almost only of copied pieces? And look at the last picture: these 5,000 numbers were made out of pure noise. Are the two heaps in the right place, with 70% and 30%?""", STARTER, [
    ("The long run", "Walks, chains, mixing.", M1), ("The writer", "Learn, judge, write.", M2), ("Out of the noise", "Schedule, there and back.", M3)]))
