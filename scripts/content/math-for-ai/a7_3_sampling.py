"""
Generates A7.3 "Sampling Methods: Answers from Dice" (in our own words).

Run from the repo root:
    python3 scripts/content/math-for-ai/a7_3_sampling.py
Check with scripts/content/verify_chapter.py.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from chapter_kit import *  # noqa: E402,F403

import numpy as np

MODULE, SLUG = "math-for-ai", "03-sampling-methods"

# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------


def soft(x, t):
    e = np.exp(np.array(x) / t)
    return np.round(e / e.sum(), 2).tolist()


assert soft([2, 1, 0], 1) == [0.67, 0.24, 0.09] and soft([2, 1, 0], 0.5) == [0.87, 0.12, 0.02] and soft([2, 1, 0], 2) == [0.51, 0.31, 0.19]
assert np.allclose(np.array([0.5, 0.25, 0.15]) / 0.9, [0.556, 0.278, 0.167], atol=5e-4)
assert near(1 / 6 / 0.5, 0.33) and near(1 / 6 / 0.1, 1.67) and near(0.5 * 6 / 3 + 0.1 * (1 + 2 + 3 + 4 + 5) / 0.6, 3.5)
TAIL = 0.5 * math.erfc(4 / math.sqrt(2))
assert near(TAIL * 1e5, 3.17)
assert near(4 * math.sqrt(math.pi / 4 * (1 - math.pi / 4) / 10000), 0.016, 0.001)
BALL = {d: math.pi ** (d / 2) / math.gamma(d / 2 + 1) / 2 ** d for d in (1, 2, 3, 5, 10, 20)}
assert near(BALL[2], 0.785, 0.001) and near(BALL[10], 0.0025, 0.0001) and BALL[20] < 3e-8

# ---------------------------------------------------------------------------
# Real experiments
# ---------------------------------------------------------------------------
_r = np.random.default_rng(0)
PI = [[f"{n:,}"] + [f"{4 * np.mean((_r.random((n, 2)) ** 2).sum(1) < 1):.3f}" for _ in range(3)] + [f"{4 * math.sqrt(math.pi / 4 * (1 - math.pi / 4) / n):.3f}"] for n in (100, 10000, 1000000)]
print(*PI, sep="\n")

_naive = np.array([np.mean(_r.normal(size=10000) > 4) for _ in range(300)])
_smart = []
for _ in range(300):
    x = _r.normal(4, 1, 10000)
    _smart.append(np.mean((x > 4) * np.exp(8 - 4 * x)))
RARE = [["simply try it", f"{100 * np.mean(_naive == 0):.0f}% say: impossible", f"{100 * _naive.std() / TAIL:.0f}%"], ["importance sampling", "none", f"{100 * np.std(_smart) / TAIL:.0f}%"]]
print(*RARE, sep="\n")

NARROW = []
for s in (0.5, 0.7, 1, 2):
    est, ess = [], []
    for _ in range(300):
        x = _r.normal(0, s, 2000)
        w = s * np.exp(x * x / (2 * s * s) - x * x / 2)
        est.append(np.mean(w * x * x))
        ess.append(w.sum() ** 2 / (w * w).sum())
    NARROW.append([str(s), f"{np.std(est):.2f}", f"{np.mean(ess):.0f} of 2,000"])
print(*NARROW, sep="\n")

log_f = lambda x: np.logaddexp(-0.5 * (x + 3) ** 2, math.log(2) - 0.5 * (x - 3) ** 2)


def metro(step, seed, n=5000, x=-3.0):
    r, out, ok = np.random.default_rng(seed), np.empty(n), 0
    for i in range(n):
        y = x + step * r.normal()
        if np.log(r.random()) < log_f(y) - log_f(x):
            x, ok = y, ok + 1
        out[i] = x
    return out, ok / n


CHAINS = []
for step in (0.2, 1, 3, 8, 50):
    runs = [metro(step, s) for s in range(8)]
    share = [100 * np.mean(o > 0) for o, _ in runs]
    CHAINS.append([str(step), f"{100 * np.mean([a for _, a in runs]):.0f}%", f"{min(share):.0f}% to {max(share):.0f}%"])
print(*CHAINS, sep="\n")

TRACE = """shares = [0.2, 0.5, 0.3]
borders = [0.2, 0.7, 1.0]
dice = 0.64
passed = [b for b in borders if b <= dice]
choice = len(passed)"""

CODE_MC = """import numpy as np
rng = np.random.default_rng(0)

print('pi from random points in a square:')
for n in (100, 10000, 1000000):
    x = rng.random((n, 2))
    hit = (x ** 2).sum(axis=1) < 1                            # inside the quarter circle?
    print(f'{n:>9,} points: {4 * hit.mean():.4f}  +- {4 * hit.std() / np.sqrt(n):.4f}')

print('\\nhow many of 200,000 random points in the cube also lie in the ball?')
for d in (2, 3, 5, 10, 15):
    print(f'{d:>3} dimensions: {np.mean((rng.uniform(-1, 1, (200000, d)) ** 2).sum(axis=1) < 1):.4%}')

print('\\na very rare event: a normal number above 4 (true: 0.0000317)')
x = rng.normal(size=10000)
print('simply trying:      ', np.mean(x > 4))
x = rng.normal(4, 1, 10000)                                   # look where it happens ...
w = np.exp(-x ** 2 / 2) / np.exp(-(x - 4) ** 2 / 2)           # ... and correct for it
print('importance sampling:', np.mean((x > 4) * w).round(7))"""

CODE_METRO = """import numpy as np

def log_f(x):                                                 # two hills: a third on the left, two thirds on the right
    return np.logaddexp(-0.5 * (x + 3) ** 2, np.log(2) - 0.5 * (x - 3) ** 2)

def metropolis(step, seed, n=4000, x=-3.0):
    rng, path, accepted = np.random.default_rng(seed), [], 0
    for _ in range(n):
        y = x + step * rng.normal()                           # suggest a step
        if np.log(rng.random()) < log_f(y) - log_f(x):        # uphill: always; downhill: sometimes
            x, accepted = y, accepted + 1
        path.append(x)                                        # if refused, the old place counts AGAIN
    return np.array(path), accepted / n

print('step   accepted   share on the right in 5 runs (true: 67%)')
for step in (0.2, 1, 4, 50):
    runs = [metropolis(step, s) for s in range(5)]
    print(f'{step:>4} {np.mean([a for _, a in runs]):>9.0%}   ', '  '.join(f'{np.mean(p > 0):>4.0%}' for p, _ in runs))"""

CODE_LLM = """import numpy as np
words = np.array(['chai', 'coffee', 'water', 'lassi', 'soup', 'sand', 'moon', 'Tuesday'])
scores = np.array([4.0, 3.2, 2.5, 2.2, 1.0, -1.0, -1.5, -2.0])            # 'In the morning, I like to drink a cup of ...'

def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()

def keep_top_p(p, limit):
    order = np.argsort(-p)
    before = np.cumsum(p[order]) - p[order]                    # how much did we already have before this word?
    q = np.zeros_like(p)
    q[order[before < limit]] = p[order[before < limit]]
    return q / q.sum()

print('temperature  ' + '  '.join(f'{w:>7}' for w in words))
for t in (0.3, 1.0, 2.0):
    print(f'{t:>8}     ' + '  '.join(f'{v:>7.1%}' for v in softmax(scores / t)))
print('top-p 0.9    ' + '  '.join(f'{v:>7.1%}' for v in keep_top_p(softmax(scores), 0.9)))

rng = np.random.default_rng(1)
for name, p in (('temperature 0.3', softmax(scores / 0.3)), ('temperature 2', softmax(scores / 2)), ('temperature 2 + top-p 0.9', keep_top_p(softmax(scores / 2), 0.9))):
    draws = rng.choice(words, size=1000, p=p)
    print(f'{name:<26} in 1,000 sentences: {len(set(draws))} different words, nonsense {np.isin(draws, words[5:]).mean():.1%}')"""

CODE_LIB = """import numpy as np
from scipy import stats
rng = np.random.default_rng(0)

# 1. ready-made samplers: always with a generator and a seed
print('Poisson:', rng.poisson(3, 5), '  choice with weights:', rng.choice(['a', 'b', 'c'], 5, p=[0.7, 0.2, 0.1]))

# 2. the most useful Monte Carlo of all: how uncertain is ANY number?
sales = rng.lognormal(4, 0.8, 60)
print(f'\\nmedian order: {np.median(sales):.0f} rupees')
again = rng.choice(sales, (5000, 60))                          # draw the same 60 customers again, with repetition
print('95% range from the bootstrap:', np.percentile(np.median(again, axis=1), [2.5, 97.5]).round(0))

# 3. better dice: points that are deliberately spread out evenly
f = lambda u: np.exp(-(u ** 2).sum(axis=1))                    # we want its mean over a cube with 5 dimensions
truth = (0.7468241328124271) ** 5
for name, draw in (('random numbers', lambda s: np.random.default_rng(s).random((1024, 5))), ('Sobol points', lambda s: stats.qmc.Sobol(5, seed=s).random(1024))):
    errors = [abs(f(draw(s)).mean() - truth) for s in range(20)]
    print(f'{name:<15} typical error with 1,024 points: {np.mean(errors):.5f}')"""

UNDERSTAND = [
    story("The Soup Pot", r"""Meena is cooking a large pot of dal for a wedding. 300 people.

"How do you know whether there's enough salt in it?" asks the helper. "You can't eat the whole pot."

She stirs thoroughly, takes one spoon, and tastes. "Too little."

"One spoon out of a hundred litres?"

"If you *stir* well, one spoon is enough. Whether the pot holds ten litres or a thousand makes no difference to the spoon." She pauses. "If you don't stir, a whole ladle won't help you, either."

The niece looks up. She's been sitting for an hour over an integral that nobody can solve. In the background, a chatbot is running, and it gives a different answer each time to the same question.

"Auntie," she says slowly, "I think you've just explained both of them to me." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
Many questions can't be calculated, but they can be *tasted*: you draw random examples, and look. This is how probabilities are estimated, how statistical models are fitted, and how every language model writes its next word. Five parts:

1. **Monte Carlo:** a mean instead of an integral.
2. **Making samples:** from a simple random number to any distribution.
3. **Importance sampling:** looking where it matters.
4. **Metropolis:** a walk that visits each place as often as it deserves.
5. **How a language model rolls its dice:** temperature, top-k, top-p.

You need expected values (A5.5), the law of large numbers (A5.8), and a stable softmax (A7.2). A good place for a break is after part 3."""),
    callout("u-mc", "definition", "Part 1: Monte Carlo", r"""
You want to know the mean of $f(x)$ if $x$ follows a distribution $p$. Exactly, that's an integral (or an endless sum). The **[[Monte Carlo]]** way: draw $n$ examples from $p$, and take the ordinary mean:

$$E[f(x)] = \int f(x)\, p(x)\, dx \;\approx\; \frac1n \sum_{i=1}^{n} f(x_i)$$

(The method was invented in the 1940s for calculations in nuclear physics, and named after the casino.)

**How accurate is that?** From A5.8, you know the standard error: $\frac{\sigma}{\sqrt n}$. This has two consequences:

- *The bad one:* one more decimal place costs 100 times as many examples.
- *The good one:* the number of dimensions doesn't appear in the formula at all! A grid with 10 points per direction needs $10^{100}$ points in 100 dimensions. The spoon doesn't care how big the pot is."""),
    worked("u-we-pi", "Calculating pi with raindrops", [
        ("The idea", r"A square with the side 1, and in it a quarter circle with the radius 1. Its area is $\frac{\pi}{4}$."),
        ("Let it rain", r"$n$ random points in the square. The share in the quarter circle is about $\frac\pi4$. Times 4, and you have $\pi$."),
        ("By hand", r"Four points: $(0.2, 0.5)$: $0.04 + 0.25 < 1$ ✓. $(0.9, 0.8)$: $0.81 + 0.64 > 1$ ✗. $(0.6, 0.6)$ ✓. $(0.1, 0.9)$ ✓. Three of four: $4 \cdot 0.75 = 3$."),
        ("The accuracy", r"With 10,000 points, the standard error is about $0.016$. So $3.14 \pm 0.02$."),
        ("For six decimal places", r"you'd need about a thousand billion points. Nobody calculates $\pi$ like this. But for integrals that can't be solved in any other way, it's unbeatable.")],
        "Any question of the form 'what share of the cases ...?' can be answered in this way, as long as you can simulate the cases."),
    compare("u-table-pi", "Three attempts each, and the expected error", ["Points", "1st", "2nd", "3rd", "Standard error"], PI),

    callout("u-make", "definition", "Part 2: Where do the samples come from?", r"""
A computer has only *one* source: random numbers $u$, evenly spread between 0 and 1. Everything else is made from them.

**Way 1: the wheel of fortune** (*inverse CDF*, A5.4). Three words with the probabilities $0.2, 0.5, 0.3$. Lay them side by side on the line from 0 to 1. The borders: $0.2, 0.7, 1.0$. Where does $u$ land?

- $u = 0.64$: between 0.2 and 0.7, so the second word.

**Way 2: throw and reject** (**[[rejection sampling]]**). You know the *shape* $f(x)$ of the distribution, but you can't sample from it. So put a simple shape over it, a box, for example. Throw darts evenly into the box. Keep those that land *under* the curve. Their $x$-values have exactly the right distribution!"""),
    viz("u-viz-reject", "Darts into the box", "function-plot", {
        "x": {"min": 0, "max": 4, "label": "x"}, "y": {"min": 0, "max": 1.2, "label": "height"},
        "params": [{"name": "s", "min": 0.15, "max": 1.2, "step": 0.05, "value": 0.6, "label": "width of the hill"}],
        "functions": [{"expr": "exp(0-(x-2)^2/(2*s^2))", "label": "shape f(x): keep everything below it", "color": PURPLE}, {"expr": "1+0*x", "label": "lid of the box", "color": GREY, "dashed": True}],
        "points": [{"x": "2", "y": "0.5", "label": "keep", "color": PURPLE}, {"x": "0.5", "y": "0.7", "label": "reject", "color": ORANGE}],
        "instructions": "The share of darts that you may keep is the area under the hill divided by the area of the box. Make the hill narrower: nearly everything is thrown away. That's the weakness of this method."}),
    worked("u-we-reject", "Why it fails with many dimensions", [
        ("The task", r"Random points inside a ball. The box around it: a cube."),
        ("Two dimensions", rf"The circle fills $78.5\%$ of the square. Wonderful."),
        ("Five dimensions", rf"${100 * BALL[5]:.0f}\%$."),
        ("Ten dimensions", r"$0.25\%$. Of 400 darts, only one may stay."),
        ("Twenty dimensions", r"About one in 40 million. You could wait for years.")],
        "In high dimensions, nearly the entire volume of a cube lies in its corners. It's the same curse that breaks nearest neighbours, and you'll meet it again in B3."),
    quick("u-qc-reject", r"Rejection sampling: the area under the curve is $0.6$, and that of the box is $3$. How many darts do you have to throw on average for *one* accepted sample?", "5", r"The share is $\frac{0.6}{3} = 0.2$, so on average every fifth one is accepted."),

    callout("u-is", "definition", "Part 3: Look where it matters", r"""
How likely is it that a normal random number is larger than 4? The answer: $0.0000317$. If you draw 10,000 numbers, you'll most probably see *none*. Then your estimate is 0: *impossible*.

**[[Importance sampling]]** does it differently: draw from *another* distribution $q$ that visits the interesting region often, and correct for it with a **weight**:

$$E_p[f(x)] = E_q\!\left[f(x)\, \frac{p(x)}{q(x)}\right] \approx \frac1n \sum_i w_i\, f(x_i), \qquad w_i = \frac{p(x_i)}{q(x_i)}$$

In words: *I've asked these people ten times too often, so each of their answers only counts a tenth.*"""),
    worked("u-we-is", "A loaded die, corrected", [
        ("The task", r"The mean of a *fair* die ($3.5$). But we only have a loaded one: the 6 comes with $\frac12$, and the others with $0.1$ each."),
        ("The weights", r"For the 6: $\frac{1/6}{1/2} = \frac13$. For the others: $\frac{1/6}{1/10} = 1.67$."),
        ("In the long run", r"$0.5 \cdot \frac13 \cdot 6 + 0.1 \cdot 1.67 \cdot (1 + 2 + 3 + 4 + 5) = 1 + 2.5 = 3.5$. Right!"),
        ("With three throws: 6, 6, 2", r"$\frac{\frac13 \cdot 6 + \frac13 \cdot 6 + 1.67 \cdot 2}{3} = \frac{2 + 2 + 3.33}{3} = 2.44$. A rough estimate, but without a systematic error."),
        ("The condition", r"$q$ must be able to reach everything that $p$ can reach. If the loaded die never shows a 1, no weight can bring it back.")],
        "You already know a relative of this from opinion polls: if too few young people have answered, each of their answers is counted more strongly."),
    compare("u-table-rare", "Estimating 0.0000317 with 10,000 draws, 300 repetitions", ["Method", "Estimate 0", "Typical error"], RARE),
    callout("u-ess", "warning", "When a few examples do all the work", r"""
Importance sampling has a dangerous side. If $q$ is *narrower* than $p$, then somewhere far out, there are places that $q$ hardly ever visits, but that are important for $p$. If a sample does land there, it gets a *huge* weight, and the whole estimate hangs on this single one.

The warning lamp is the **effective sample size**:

$$n_{\text{eff}} = \frac{\left(\sum w_i\right)^2}{\sum w_i^2}$$

If all the weights are equal, it's $n$. If a single one carries everything, it's 1."""),
    viz("u-viz-is", "Does q reach everything that p needs?", "function-plot", {
        "x": {"min": -5, "max": 5, "label": "x"}, "y": {"min": 0, "max": 1, "label": "density, and share of the weight"},
        "params": [{"name": "s", "min": 0.4, "max": 3, "step": 0.1, "value": 0.7, "label": "spread of q"}],
        "functions": [{"expr": "exp(0-x^2/2)/2.507", "label": "p (what we want)", "color": PURPLE}, {"expr": "exp(0-x^2/(2*s^2))/(2.507*s)", "label": "q (where we look)", "color": ORANGE}, {"expr": "s*exp(x^2/(2*s^2)-x^2/2)/10", "label": "weight p/q, divided by 10", "color": BLUE, "dashed": True}],
        "instructions": "With a spread below 1, the weights explode towards the outside: there, p needs something, but q hardly ever looks. With a spread above 1, the weights are small everywhere. Too wide is a waste, but too narrow is a lie."}),
    compare("u-table-narrow", "The task: the mean of x² under a normal distribution with a spread of 1 (true: 1). 2,000 draws", ["Spread of q", "Fluctuation of the estimate", "Effective sample size"], NARROW),
    worked("u-we-narrow", "Reading the table", [
        ("Spread 1", r"$q$ is $p$ itself. All the weights are 1. An ordinary mean."),
        ("Spread 2", rf"Even *better* than with $p$ itself ({NARROW[3][1]} against {NARROW[2][1]})! For $x^2$, the far-out values matter most, and $q$ looks there more often."),
        ("Spread 0.7", rf"The fluctuation is {NARROW[1][1]}."),
        ("Spread 0.5", rf"{NARROW[0][1]}: worthless. In theory, the variance here is even infinite. In a *single* run, you often don't notice it: the estimate looks calm, and is simply too small. Even the effective sample size ({NARROW[0][2]}) sounds halfway harmless, because it can only judge the places that $q$ has *visited*."),
        ("The rule", r"$q$ must have *wider* tails than $p$. When in doubt, choose too wide.")],
        "Always give the effective sample size. An estimate from 2,000 samples with an effective size of 12 is an estimate from 12 samples."),

    callout("u-mcmc", "definition", "Part 4: Metropolis, the wise walker", r"""
Often, you only know a distribution *up to a factor*: "this place is twice as good as that one", but not how good all of them are together. (With Bayes, the denominator is nearly always an unsolvable sum.) And in 100 dimensions, everything we've had so far fails.

The idea of 1953: don't throw darts blindly, but **walk**. From where you're standing, suggest a small random step. Then compare the heights:

- It goes *uphill*: go.
- It goes *downhill*: go with the probability $\frac{f(\text{new})}{f(\text{old})}$. Otherwise, stay, *and count the old place once more*.

This is called the **[[Metropolis algorithm]]**. If you run it for long enough, you visit every place exactly as often as it deserves. Only the *ratio* is needed, so the unknown factor cancels out.

Methods in which each step depends only on the last place are called *Markov chains*. Hence the name **MCMC**: *Markov chain Monte Carlo*. (A7.8 shows why it works.)"""),
    worked("u-we-metro", "Three villages", [
        ("The situation", r"Three villages in a circle. A wants to be visited once, B twice, and C three times as often. $f = 1, 2, 3$."),
        ("The rule", r"Toss a coin: neighbour on the left, or on the right?"),
        ("From A to B", r"$\frac21 = 2 \ge 1$: go in any case."),
        ("From C to A", r"$\frac13$: only go in every third case. Otherwise, stay another day in C, and that day *counts*."),
        ("Is the balance right?", r"In the long run, the walker spends $\frac16, \frac26, \frac36$ of the days there. From A to B, there go $\frac16 \cdot \frac12 \cdot 1 = \frac{1}{12}$ of all the days. From B to A: $\frac26 \cdot \frac12 \cdot \frac12 = \frac{1}{12}$. The same! In and out are balanced.")],
        "This balance between every two places is called detailed balance. It's the whole proof."),
    compare("u-table-chains", "Two hills: a third of the mass on the left, two thirds on the right. 8 walkers, 5,000 steps each, all starting on the left", ["Step size", "Accepted", "Share on the right (true: 67%)"], CHAINS),
    worked("u-we-chains", "The step size decides", [
        ("Tiny steps", rf"{CHAINS[0][1]} are accepted. That sounds good, but it's terrible: some walkers have *never* found the other hill ({CHAINS[0][2]})."),
        ("Medium steps", rf"{CHAINS[2][1]} and {CHAINS[3][1]} accepted. All eight agree. Good."),
        ("Giant steps", rf"Only {CHAINS[4][1]}. Nearly every suggestion lands in the desert, and the walker stands still for ages."),
        ("The rule of thumb", r"An acceptance rate of about 25 to 50% is good. 95% is a warning sign."),
        ("How do you notice it, without knowing the truth?", r"Start *several* walkers at different places. If they don't agree, none of them is finished. Throw away the beginning of each walk (*burn-in*).")],
        "A single walker who has only seen the left hill reports a calm, convincing, and wrong result."),
    callout("u-gibbs", "note", "Gibbs: one after the other", r"""
A relative that never rejects anything: **Gibbs sampling**. If you have several variables, always draw only *one* anew, given the current values of all the others. Then the next one. And so on in a circle.

This is useful when the full distribution is complicated, but each individual question is easy: *what's the weather like, if I know that the stall is full?* and *is the stall full, if I know what the weather is like?* This was used for a long time to find topics in texts."""),

    callout("u-llm", "definition", "Part 5: How a language model rolls its dice", r"""
A language model gives a score to each word of its vocabulary: how well does it fit as the next one? The softmax turns this into probabilities. Then it *rolls the dice*. That's why the same question gets different answers. There are three knobs:

**[[Temperature]] $T$:** divide all the scores by $T$ before the softmax.

$$p_i = \frac{e^{x_i / T}}{\sum_j e^{x_j / T}}$$

$T < 1$: the favourites become stronger. $T \to 0$: always the best word. $T > 1$: everything becomes more equal, and more surprising.

**Top-k:** only the $k$ best words may take part.

**[[Top-p]]** (*nucleus sampling*): take the best words until together they have at least the share $p$ (for example 90%). The rest is cut off. If the model is certain, only 1 or 2 are left, and if it's unsure, 200."""),
    worked("u-we-temp", "Turning up the heat", [
        ("The scores", r"*chai* 2, *coffee* 1, *water* 0."),
        ("T = 1", r"$e^2 = 7.39$, $e^1 = 2.72$, $e^0 = 1$. Sum $11.11$. Shares: $0.67, 0.24, 0.09$."),
        ("T = 0.5", r"The scores become $4, 2, 0$. Shares: $0.87, 0.12, 0.02$. More certain."),
        ("T = 2", r"$1, 0.5, 0$. Shares: $0.51, 0.31, 0.19$. More open."),
        ("What stays the same?", r"The *order*. The temperature never turns a bad word into the best one. It only changes how large the lead is.")],
        "For code and facts, people take low temperatures, and for stories higher ones. At exactly 0, the model isn't creative at all, and easily falls into loops."),
    viz("u-viz-temp", "The knob of every chatbot", "function-plot", {
        "x": {"min": 0.1, "max": 5, "label": "temperature"}, "y": {"min": 0, "max": 1, "label": "probability"},
        "params": [{"name": "d", "min": 0.5, "max": 5, "step": 0.5, "value": 1, "label": "lead from word to word (in points)"}, {"name": "t", "min": 0.1, "max": 5, "step": 0.1, "value": 1, "label": "your temperature"}],
        "functions": [{"expr": "1/(1+exp(0-d/x)+exp(0-2*d/x))", "label": "best word", "color": PURPLE}, {"expr": "exp(0-d/x)/(1+exp(0-d/x)+exp(0-2*d/x))", "label": "second", "color": ORANGE}, {"expr": "exp(0-2*d/x)/(1+exp(0-d/x)+exp(0-2*d/x))", "label": "third", "color": BLUE}],
        "points": [{"x": "t", "y": "1/(1+exp(0-d/t)+exp(0-2*d/t))", "label": "you are here", "color": DARK}],
        "instructions": "On the left (cold), the best word always wins. On the right (hot), all three approach a third. With 50,000 words, that would mean: every nonsense word gets a chance. That's why high temperatures are nearly always combined with top-p."}),
    worked("u-we-topp", "Cutting off the tail", [
        ("The probabilities", r"$0.5, \; 0.25, \; 0.15, \; 0.10$. We choose top-p $= 0.8$."),
        ("Collect", r"$0.5$. Not enough. $0.75$. Not enough. $0.90$: enough! Three words remain."),
        ("Divide again", r"By $0.9$: $0.556, \; 0.278, \; 0.167$."),
        ("Why not simply top-k?", r"With $k = 3$, it would be the same *here*. But if the model is 99% certain, top-3 would let two unsuitable words in, and top-p only one."),
        ("And why cut off at all?", r"In a vocabulary of 50,000 words, 49,000 unsuitable ones with $0.00001$ each make up almost half of the probability together! In a text of 100 words, one of them would come up all the time.")],
        "One slip is enough: the strange word is now part of the text, and the model carries on writing from there."),
    predict("u-prediction-greedy", "Why don't language models simply always take the most probable word?", ["Because it would take longer to calculate", "Because the most probable word is often wrong", "Because then it would always end after one word", "Because the texts become dull, and get stuck in repetitions"], 3,
        "The most probable word at each step doesn't lead to the most natural text: humans often choose something slightly surprising. With the greedy choice, phrases reinforce themselves (\"and then, and then, and then\"). For tasks with exactly one right answer, it's still often the best choice."),
    counter("u-counter", "More samples always help",
        "My estimate is wrong, so I simply draw ten times as many samples.",
        "That only helps against CHANCE. If the pot isn't stirred, more spoons from the same corner don't help. A Metropolis walker with tiny steps can take a million of them and never see the second hill. Importance sampling with a q that's too narrow misses the tail even after a million draws. And a model that has learned the wrong thing gives the wrong answer more and more precisely. Always ask first: can my method reach EVERYTHING that matters?"),
    fill("u-fill", "Your turn: dice and weights", [
        r"The probabilities are $0.1, 0.4, 0.3, 0.2$ (words number 0 to 3).",
        (r"$u = 0.55$. Which word number is it? $\;?$", "2"),
        (r"Top-p with $0.6$: how many words remain? $\;?$", "2"),
        r"In Metropolis, you're standing at a place with $f = 8$. The suggestion has $f = 2$.",
        (r"The probability of going there: $\;?$", "0.25"),
        r"Four weights: $1, 1, 1, 3$.",
        (r"The effective sample size: $\frac{6^2}{12} = \;?$", "3")],
        r"The borders are $0.1, 0.5, 0.8, 1$. The best words: $0.4 + 0.3 = 0.7 \ge 0.6$. And $\frac{2}{8} = 0.25$."),
    compare("u-table", "Everything at a glance", ["Method", "You need", "Good for", "Fails if"], [
        ["Inverse CDF", "all the probabilities", "one variable, next word", "too many possibilities"], ["Rejection", "the shape and a lid", "few dimensions", "nearly everything is rejected"], ["Importance sampling", "both densities", "rare events, reusing old data", "q is too narrow"],
        ["Metropolis", "only ratios", "many dimensions, Bayes", "separate hills, wrong step size"], ["Gibbs", "each variable given the others", "many variables", "strongly connected variables"]]),
    pitfall("u-pitfall-count", "With Metropolis, I only write down the *accepted* steps. The others weren't any, after all.",
        "Staying is an answer, too! If the walker remains at a high place for five days, precisely this expresses how good the place is. Whoever only counts the moves gets a distribution that's too flat: the bad places appear as often as the good ones. In the example with the villages: C is only right if the days of waiting are counted."),
    pitfall("u-pitfall-seed", "I set `np.random.seed(0)` at the top, and get a nice result. Finished.",
        "One seed is *one* spoon. Perhaps you were lucky. Repeat the whole experiment with 10 or 20 seeds, and give the mean *and* the spread. If the ranking of two methods changes with the seed, there's no winner. Use a generator of your own for each repetition: `rng = np.random.default_rng(seed)`. Then nobody interferes with anybody else's dice."),
    deeper("u-deeper", "The Gumbel trick, reparameterization, and Hamiltonian walks", r"""
**Rolling the dice with a maximum.** Add independent Gumbel noise $g_i = -\ln(-\ln u_i)$ to each score, and take the *largest* one. The result has exactly the softmax probabilities! ($P(\arg\max_i (x_i + g_i) = k) = \frac{e^{x_k}}{\sum_j e^{x_j}}$.) No sum, no normalization, and it can be done in parallel. If you take the $k$ largest ones, you get $k$ draws *without replacement*. With a "soft" maximum instead (*Gumbel-softmax*), you can even calculate derivatives through a random choice.

**A gradient through chance.** Suppose that you want to change the parameters of a distribution so that $E_{x \sim \mathcal N(\mu, \sigma^2)}[f(x)]$ becomes smaller. How do you differentiate through "draw"? The *reparameterization trick*: write $x = \mu + \sigma \varepsilon$ with $\varepsilon \sim \mathcal N(0, 1)$. Now the chance is outside, and $\frac{\partial}{\partial \mu} f(\mu + \sigma\varepsilon) = f'(x)$. Variational autoencoders and diffusion models live on it. If $x$ is discrete, only the *score function* remains: $\nabla_\theta E[f] = E[f(x)\, \nabla_\theta \ln p_\theta(x)]$. It always works, but fluctuates strongly. It's the basis of policy gradients in reinforcement learning.

**Walking with momentum.** A random walker needs about $n^2$ steps to cover the distance $n$ (A7.8). *Hamiltonian Monte Carlo* gives him a push, and lets him roll over the landscape $-\ln f$ like a ball, with the help of the *gradient*. So he reaches distant places in one go, and yet nearly every suggestion is accepted, because the energy is conserved. It's the engine inside Stan and PyMC. *Langevin dynamics* is the simple version: $x \leftarrow x + \frac{\eta}{2} \nabla \ln f(x) + \sqrt\eta\, \varepsilon$. A gradient step plus noise. If you look closely, that's what a diffusion model does when it draws a picture.

**Less chance is sometimes better.** *Control variates*, *antithetic pairs* ($u$ and $1 - u$) and *quasi-random points* (Sobol) reduce the variance without more calculations. With smooth functions and few dimensions, the error of Sobol points falls nearly like $\frac1n$ instead of $\frac{1}{\sqrt n}$."""),
    case_study(r"""**Los Alamos, 1946.** While recovering from an illness, Stanisław Ulam was playing patience, and wondered what the chance was that a game would work out. He couldn't calculate it. So he thought: play a hundred times, and count. Together with John von Neumann, he turned this into a method for neutrons. In 1953, the Metropolis algorithm followed, and today, it's regularly counted among the most important algorithms of the twentieth century.

**Every chatbot.** Each word that you read from a language model was rolled with a wheel of fortune. The settings *temperature* and *top_p* in the programming interfaces of all the large providers are exactly part 5 of this chapter. To make an answer more reliable, you can roll several times, and take the most frequent result (*self-consistency*): Monte Carlo again.

**AlphaGo** (2016) beat the best Go player in the world. At its core was a tree search that plays out possible continuations of a game by chance, and looks more often where it's promising: *Monte Carlo tree search*.

**Diffusion models** begin with pure noise and turn it into a picture, step by step, each time with a little new noise. In principle, it's a long walk over the landscape of all possible pictures.

**In everyday work,** the simplest one is the most important: the *bootstrap* (A5.9). Draw your own data again and again with replacement, and see how much your result fluctuates. Three lines of code, and you never have to give a number without an uncertainty again."""),
    summary(["Monte Carlo replaces an integral with a mean. The error falls with the square root of n, independently of the number of dimensions.",
             "The wheel of fortune turns one random number into any choice.",
             "Rejection sampling is simple, but wastes nearly everything in many dimensions.",
             "Importance sampling looks where it matters, and corrects with weights. q must be wider than p.",
             "Metropolis: uphill always, downhill sometimes, and staying counts. Only ratios are needed.",
             "Several walkers with different starting points show whether they've seen everything.",
             "Temperature sharpens or softens, and top-p cuts off the tail. That's how a language model writes.",
             "More samples help against chance, but not against a wrong method."],
            [r"E[f] \approx \tfrac1n \sum f(x_i) \pm \tfrac{\sigma}{\sqrt n}", r"w = \tfrac{p(x)}{q(x)}", r"p_i \propto e^{x_i / T}"]),
]

REINFORCE = ([
    trace_block("r-trace", "The wheel of fortune", TRACE, ["Three words with their probabilities.", "The borders: the running sums.", "The random number.", "Which borders have already been passed?", "One border has been passed, so it's word number 1 (we count from 0)."], [(3, "passed"), (4, "choice")]),
    runnable("r-code-mc", "Raindrops, corners, and rare events", CODE_MC),
    runnable("r-code-metro", "The walker and his step size", CODE_METRO),
    runnable("r-code-llm", "The next word", CODE_LLM),
    runnable("r-code-lib", "The way you'd do it at work: generators, bootstrap, better dice", CODE_LIB, ("numpy", "scipy")),
    spot("Find the flaw", [r"The walker is standing at $x$ with $f(x) = 6$. The suggestion $y$ has $f(y) = 9$.", r"It goes uphill, so he goes to $y$ and writes down $y$.",
        r"The next suggestion $z$ has $f(z) = 3$. He goes there with the probability $\frac{9}{3}$, limited to 1, so certainly.", r"If a suggestion is refused, he writes down his old place once more."], 2,
        r"The ratio is the wrong way round. It's *new divided by old*: $\frac{3}{9} = \frac13$. He goes downhill only in every third case. With the wrong ratio, he'd always go downhill, and end up in the desert."),
    matching("Which method?", [("The probability that a power grid fails (once in a million)", "Importance sampling"), ("The next word of a text", "Wheel of fortune with temperature and top-p"), ("Parameters of a Bayesian model with 50 unknowns", "Metropolis or one of its relatives"), ("Random points in a circle", "Rejection sampling"), ("How uncertain is the median of my 60 customers?", "Bootstrap")],
        "How many dimensions? Can you sample directly? Is the event rare? These three questions decide."),
    cards([("What does the error of a Monte Carlo estimate depend on?", "On the spread and on the square root of the number of samples. Not on the dimensions."), ("Rejection sampling: which darts do you keep?", "Those that land under the curve."), ("What's the weight in importance sampling?", "p(x) divided by q(x)."), ("What does a small effective sample size tell you?", "A few samples with huge weights carry nearly the whole estimate."),
           ("Metropolis: probability of going downhill?", "f(new) divided by f(old)."), ("What happens after a refused step?", "You stay, and the old place counts once more."), ("Temperature close to 0?", "Nearly always the best word."), ("What does top-p = 0.9 do?", "It keeps the best words until together they have at least 90%, and cuts off the rest.")]),
    explain("In 3–5 sentences, explain to a friend what the temperature of a chatbot does.", "The model gives each possible next word a score, and turns the scores into probabilities. Then it rolls the dice. Before that, all the scores are divided by the temperature. With a small temperature, the differences become larger, so nearly always the favourite wins, and the answers are similar and predictable. With a large one, the differences shrink, and rarer words get a chance: more surprising, but also more often nonsense.",
            ["Scores become probabilities", "Then the dice are rolled", "Small temperature: the favourite nearly always wins", "Large temperature: more variety, more nonsense"]),
], practices([
    ("calculator", r"You want to estimate $\int_0^1 x^2\, dx$ (true: $\frac13$) with five random numbers: $0.1, 0.4, 0.5, 0.8, 0.9$. Calculate the estimate and its standard error (with the sample variance, so divide by $n - 1$). How many numbers do you need so that the standard error is at most $0.001$?",
     r"""**Squares:** $0.01, 0.16, 0.25, 0.64, 0.81$. Sum: $1.87$. **Estimate: $0.374$.**

**Deviations:** $-0.364, -0.214, -0.124, 0.266, 0.436$. Squares: $0.1325, 0.0458, 0.0154, 0.0708, 0.1901$. Sum: $0.4546$. Variance: $\frac{0.4546}{4} = 0.1136$. Spread: $0.337$.

**Standard error:** $\frac{0.337}{\sqrt 5} = 0.151$.

So $0.37 \pm 0.15$. The truth, $0.333$, lies well inside.

**For 0.001:** $\sqrt n = \frac{0.337}{0.001} = 337$, so $n \approx 113{,}600$. (With the exact spread of $x^2$, $\sqrt{\frac15 - \frac19} = 0.298$, it's about $89{,}000$.)

In one dimension, that's absurdly expensive: Simpson's rule gives this result exactly with three points. In 50 dimensions, it would be the other way round."""),
    ("calculator", r"The probabilities of the next word are: $0.42, 0.2, 0.15, 0.1, 0.08, 0.05$. (a) Top-k with $k = 2$: what are the new probabilities? (b) Top-p with $0.75$? (c) For the temperature $T = 0.5$, the new probabilities are proportional to the *squares* of the old ones. Why? Calculate them. (d) What would $T = 2$ do?",
     r"""**(a)** $0.42 + 0.2 = 0.62$. New: $0.677$ and $0.323$.

**(b)** $0.42 \to 0.62 \to 0.77$. That's enough: three words. New: $0.545, 0.260, 0.195$.

**(c)** $p_i \propto e^{x_i}$. With $T = 0.5$: $e^{x_i / 0.5} = e^{2 x_i} = (e^{x_i})^2$. In general: $p_i^{1/T}$.

Squares: $0.1764, 0.04, 0.0225, 0.01, 0.0064, 0.0025$. Sum: $0.2578$.

New: $0.684, 0.155, 0.087, 0.039, 0.025, 0.010$.

**(d)** The *square roots*: $0.648, 0.447, 0.387, 0.316, 0.283, 0.224$. Sum $2.305$. New: $0.281, 0.194, 0.168, 0.137, 0.123, 0.097$.

The worst word has gone from 5% to nearly 10%, and the best one from 42% to 28%. With only 6 words, that's harmless. With 50,000, it would be a disaster."""),
    ("help", "A colleague uses Metropolis to estimate the average waiting time in a model. He starts at 0, takes 2,000 steps with an acceptance rate of 97%, and gives the mean of all the values: 4.1 minutes, \"with a standard error of 0.02, calculated from 2,000 values\". Name at least four problems. What would you ask him to do?",
     r"""**1. An acceptance rate of 97%** means tiny steps. He creeps. Presumably he has only explored the neighbourhood of 0.

**2. The start counts.** 0 was chosen arbitrarily. The first few hundred values belong to the way *to* the interesting region, and pull the mean down.

**3. The standard error is wrong.** $\frac{\sigma}{\sqrt n}$ assumes independent values. Neighbours in a chain are very similar. With such small steps, 2,000 values may be worth as much as 10 independent ones. Then the true standard error is $\sqrt{200} \approx 14$ times larger: 0.28.

**4. Only one chain.** If there are two hills, he wouldn't notice.

**5. One seed**, no repetition.

**What I'd ask for:** steps that are 5 to 10 times larger, until about 30 to 40% are accepted. Four chains from very different starting points (0, 2, 10, 50). Throw away the first half of each. Compare: is the spread *between* the chains about as large as *within* them? (That's the idea of $\hat R$.) Draw the path: it should look like a hairy caterpillar, and not like a river. Give the effective sample size, and use it for the standard error.

Only when the four chains agree does the number mean anything."""),
    ("help", "In your company, a chatbot answers customers' questions about invoices. The manager complains: \"It gives different answers to the same question! Set the temperature to 0.\" What do you gain, what do you lose? Is the problem then solved? What else would you suggest?",
     r"""**What you gain:** (nearly) the same answer to the *identical* question. Easier to test, easier to explain. For invoices, creativity isn't wanted anyway. So a low temperature is sensible.

**What you lose:** a bit of naturalness. At 0, there's a tendency towards repetition in long texts.

**Is the problem solved? No:**

- "Where's my invoice?" and "Where is my invoice" (without the question mark) are different inputs, and can still get different answers.
- If an answer was wrong in 30% of the cases before, it's now *always* wrong, or always right, by accident. The temperature removes the variation, not the mistake!
- Even at 0, small differences can occur, because on graphics cards the order of additions varies (A7.2).

**The actual question:** why did the model fluctuate at all? If several answers were similarly probable, it was *unsure*. That's valuable information: use it! Ask the same question five times at $T = 0.7$. If all the answers agree in content, it's probably reliable. If they contradict each other, hand over to a human.

**What I'd suggest:** a low temperature, look up the facts in the database (not in the memory of the model), a fixed form for the figures, and a set of 200 test questions with the right answers that runs every week. Not "does it always say the same?", but "is it right?"."""),
    ("help", "**An open problem. There's no recipe this time.** An insurance company wants to know how likely it is that in one year more than 10% of its 100,000 houses are damaged by floods at the same time. In 30 years of data, this has never happened. Plan a simulation. What do you have to model? Why does \"each house floods independently with a probability of 1%\" give a dangerously wrong answer? How do you estimate something that has never happened? How would you explain your uncertainty to the board?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. Independence is the mistake.** With 100,000 independent houses at 1%, there are on average 1,000 damaged ones, with a spread of about 31. 10,000 would be 290 standard deviations away: practically impossible, for ever. In reality, one river floods *all* the houses along it at once. So the common causes have to be modelled: weather, rivers, dams.

**2. Simulate the cause, not the houses.** First draw a *year*: how many heavy rainfalls, where, how strong? Then the water levels. Then, per region, which houses are affected. The houses are only independent *given* the water level.

**3. Rare years.** If such a year comes once in 500 years, you'd need tens of thousands of simulated years for a stable estimate. That may be affordable. If not: importance sampling. Draw years with heavy rain ten times as often, and weight them with $\frac{p}{q}$. Check the effective sample size.

**4. Where do the tails come from?** The crucial assumption is: how strong can the rain be? 30 years of data say hardly anything about a 500-year event. The normal distribution massively underestimates extremes. There are distributions of their own for this (extreme value theory), and longer records (old flood marks on churches, sediments). Use neighbouring rivers with similar behaviour.

**5. Climate.** The past is no longer a sample from the future. So calculate several scenarios.

**6. For the board.** Not "0.23%", but: "Under these assumptions, between 0.05% and 1.2% per year. What it depends on most is the assumption about how strong the rain can get (factor 8), and hardly at all on the number of simulations (factor 1.1)." More simulation makes the *second* uncertainty smaller, and never the first.

And a sentence that everybody understands: "It has never happened in 30 years. That's also exactly what we'd see if it happens once in 100 years."

The heart of it is point 1. In 2007, banks made the same mistake with home loans: each default on its own was rare, but they didn't come alone."""),
]))

PRACTICE = (maths([
    (r"With 400 samples, the standard error is $0.5$. What is it with 10,000 samples?", "0.1", 0.0005, r"Monte Carlo standard error shrinks as $1 / \sqrt{n}$: find the ratio of sample sizes and take its square root."),
    (r"The probabilities are $0.3, 0.3, 0.4$. The random number is $u = 0.61$. Which word (counted from 0)?", "2", 0.001, r"Build the cumulative probabilities (CDF) first, then find the first bucket whose cumulative total exceeds $u$."),
    (r"Rejection sampling: 2,000 darts, 300 accepted. The box has an area of $4$. What's the estimate for the area under the curve?", "0.6", 0.001, r"Multiply the bounding box's total area by the fraction of darts accepted."),
    (r"$p(x) = 0.1$ and $q(x) = 0.4$ at a place. What's the importance weight?", "0.25", 0.001, r"The importance weight is the ratio of the target density to the proposal density: $w(x) = p(x) / q(x)$."),
    (r"The weights are $4, 0, 0, 0$. What's the effective sample size?", "1", 0.001, r"Use Kish's effective sample size formula: $\text{ESS} = \frac{(\sum w_i)^2}{\sum w_i^2}$."),
    (r"Metropolis: $f(\text{old}) = 10$, $f(\text{new}) = 4$. With what probability does he go?", "0.4", 0.001, r"For a symmetric proposal, Metropolis accepts a proposed move with probability $\min\big(1,\; f(\text{new}) / f(\text{old})\big)$."),
    (r"Two words have the scores $3$ and $1$. With which temperature do the scores become $6$ and $2$?", "0.5", 0.001, r"Temperature scaling divides every logit by $T$: solve $z / T = z_{\text{scaled}}$ for $T$."),
    (r"The probabilities are $0.6, 0.2, 0.1, 0.06, 0.04$. How many words does top-p with $0.85$ keep?", "3", 0.001, r"Sort probabilities from largest to smallest and accumulate until the running sum first reaches or exceeds $p$."),
    (r"Three villages with $f = 2, 3, 5$. What share of the days does the walker spend in the last one in the long run?", "0.5", 0.001, r"The stationary distribution is proportional to $f$: divide the target state's weight by the sum of all weights."),
]), coding([
    ("Write `top_p(probs, limit)`: `probs` is a dictionary word → probability. Keep the most probable words until their sum reaches *at least* the limit, and divide so that the sum is 1 again. Round to 3 decimals.",
     "def top_p(probs, limit):\n    # TODO\n    pass\n\nprint(top_p({'chai': 0.5, 'coffee': 0.25, 'water': 0.15, 'sand': 0.1}, 0.8))",
     "def top_p(probs, limit):\n    kept, total = {}, 0\n    for word in sorted(probs, key=probs.get, reverse=True):\n        kept[word] = probs[word]\n        total += probs[word]\n        if total >= limit:\n            break\n    return {w: round(p / total, 3) for w, p in kept.items()}\n\nprint(top_p({'chai': 0.5, 'coffee': 0.25, 'water': 0.15, 'sand': 0.1}, 0.8))",
     "_p = {'sand': 0.1, 'chai': 0.5, 'water': 0.15, 'coffee': 0.25}\nassert top_p(_p, 0.8) is not None, 'nothing is returned yet'\nassert top_p(_p, 0.8) == {'chai': 0.556, 'coffee': 0.278, 'water': 0.167}\nassert top_p(_p, 0.5) == {'chai': 1.0}, 'exactly reached is enough'\nassert top_p(_p, 0.01) == {'chai': 1.0}, 'at least one word always remains'\nassert len(top_p(_p, 1)) >= 3",
     ["Sort by probability, the largest first.", "Add the word first, and only then check whether the limit has been reached."]),
    ("Write `estimate(f, xs, p, q)`: importance sampling. `xs` are samples from `q`. `p` and `q` are functions that give the probability. Return the estimate of the mean of `f` under `p`: the mean of `f(x) * p(x) / q(x)`.",
     "def estimate(f, xs, p, q):\n    # TODO\n    pass\n\nprint(estimate(lambda x: x, [6, 6, 2], lambda x: 1 / 6, lambda x: 0.5 if x == 6 else 0.1))",
     "def estimate(f, xs, p, q):\n    return sum(f(x) * p(x) / q(x) for x in xs) / len(xs)\n\nprint(estimate(lambda x: x, [6, 6, 2], lambda x: 1 / 6, lambda x: 0.5 if x == 6 else 0.1))",
     "import math\n_p, _q = (lambda x: 1 / 6), (lambda x: 0.5 if x == 6 else 0.1)\nassert estimate(lambda x: x, [6, 6, 2], _p, _q) is not None, 'nothing is returned yet'\nassert math.isclose(estimate(lambda x: x, [6, 6, 2], _p, _q), 22 / 9)\nassert math.isclose(estimate(lambda x: x, [6] * 5 + [1, 2, 3, 4, 5], _p, _q), 3.5), 'with exactly the right shares, the truth comes out'\nassert math.isclose(estimate(lambda x: x * x, [3, 1], _p, _p), 5), 'p = q: an ordinary mean'",
     ["The weight of each sample: `p(x) / q(x)`.", "Divide by the number of samples, not by the sum of the weights."]),
    ("Write `walk(f, start, moves, dice)`: a Metropolis walk on whole numbers. `moves` is a list of suggested steps (for example `+1`, `-1`), and `dice` a list of random numbers between 0 and 1, one per step. Go if `dice < f(new) / f(old)`. Return the list of the places *after each step* (without the start).",
     "def walk(f, start, moves, dice):\n    # TODO\n    pass\n\nprint(walk(lambda x: [1, 2, 3][x % 3], 0, [1, 1, 1, 1], [0.9, 0.9, 0.9, 0.2]))",
     "def walk(f, start, moves, dice):\n    x, path = start, []\n    for move, u in zip(moves, dice):\n        if u < f(x + move) / f(x):\n            x += move\n        path.append(x)\n    return path\n\nprint(walk(lambda x: [1, 2, 3][x % 3], 0, [1, 1, 1, 1], [0.9, 0.9, 0.9, 0.2]))",
     "_f = lambda x: [1, 2, 3][x % 3]\nassert walk(_f, 0, [1, 1, 1, 1], [0.9, 0.9, 0.9, 0.2]) is not None, 'nothing is returned yet'\nassert walk(_f, 0, [1, 1, 1, 1], [0.9, 0.9, 0.9, 0.2]) == [1, 2, 2, 3], 'after a refusal, the old place counts again'\nassert walk(lambda x: 1 if 0 <= x <= 3 else 0, 3, [1, -1], [0.0, 0.5]) == [3, 2], 'never go where f is 0'\nassert walk(_f, 5, [], []) == []",
     ["Calculate the ratio *new divided by old*.", "`path.append(x)` happens in any case, whether he has moved or not."]),
]), concepts([
    ("A Metropolis walker accepts 98% of the suggestions. What does this most probably mean?", ["He works perfectly", "He has already seen everything", "His steps are tiny, so he hardly gets anywhere", "His steps are too large"], 2, "Whoever only takes tiny steps hardly ever goes noticeably downhill, so nearly everything is accepted. Make the steps larger."),
    ("Why does Monte Carlo work even in 1,000 dimensions, when a grid is hopeless there?", ["The error only depends on the spread and on the number of samples", "Because there are more corners", "Because random numbers are more accurate than grids", "It doesn't work there, either"], 0, "A grid with only 2 points per direction would need $2^{1000}$ points. The mean of random samples doesn't know anything about dimensions."),
    ("You set the temperature of a language model from 1 to 0.2. A wrong answer was the most probable one before. What happens?", ["It becomes right", "It disappears from the choices", "Nothing changes", "It now comes up even more often"], 3, "A low temperature strengthens the favourite, whether it's right or wrong. It makes the model more consistent, but not cleverer."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which statements are true? Select all.", [0, 2, 4], "The proposal distribution must be wider than the target, not narrower. And the temperature never changes the order.", {"options": ["Four times as many samples halve the standard error", "In importance sampling, q should have narrower tails than p", "Metropolis only needs the ratio of two values of f", "A high temperature changes the order of the words", "After a refused step, Metropolis counts the old place once more"]}),
    ("numerical", "Numerical", "Metropolis: f(old) = 5, f(new) = 1. With what probability is the step accepted?", "0.2", r"$\frac15$.", {"tolerance": 0.001}),
    ("true-false", "Theory", "If a single Metropolis chain gives a calm and stable mean, you can be sure that it has found all the important regions.", 1, "False: perhaps it's sitting on one hill and has never seen the other one. Start several chains from different places.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", "The weights are 2, 2, 1, 1. What's the effective sample size?", "3.6", r"$\frac{6^2}{4 + 4 + 1 + 1} = 3.6$.", {"tolerance": 0.001}),
    ("mcq", "Intuition", "Why is top-p often better than top-k?", 3, "If the model is certain, only a few words remain, and if it's unsure, many. A fixed k is too large in one case and too small in the other.", {"options": ["It's faster to calculate", "It needs no probabilities", "It always gives the same word", "The number of words kept adapts to how certain the model is"]}),
    ("numerical", "Numerical", "The probabilities are 0.45, 0.25, 0.2, 0.1. Top-p with 0.7. What's the new probability of the best word? (2 decimals)", "0.64", r"$0.45 + 0.25 = 0.7$ is enough: $\frac{0.45}{0.7} = 0.643$.", {"tolerance": 0.006}),
    ("debugging", "Coding", "The distribution of the walk comes out far too flat. What's wrong?", 1, "The path must also be extended if the step is refused: put `path.append(x)` outside the `if`.", {"code": "for _ in range(n):\n    y = x + step * rng.normal()\n    if rng.random() < f(y) / f(x):\n        x = y\n        path.append(x)",
        "options": ["`rng.normal()` must be `rng.random()`", "Refused steps aren't counted", "The ratio is the wrong way round", "`n` is too small"]}),
    ("interpretation", "Practical", "Importance sampling with 100,000 draws gives 0.0042. The effective sample size is 7. What do you do with the result?", 2, "It hangs on a handful of samples. The next run may give 0.02 or 0.0005.", {"options": ["Report it: 100,000 draws are plenty", "Multiply it by 7", "Don't trust it, and choose a wider or better placed q", "Draw 7 more samples"]}),
    ("ordering", "Practical", "Order what happens when a language model produces the next word.", [1, 3, 0, 2], "Scores, temperature, cutting off, rolling the dice.", {"items": ["Cut off everything outside the top-p share, and divide again", "The network gives each word a score", "Roll the dice with the remaining probabilities", "Divide the scores by the temperature, and apply the softmax"]}),
    ("interview", "Intuition", "An interviewer asks: *\"Explain temperature, top-k and top-p. When would you use which setting?\"* Write your answer, then tick the points you covered.",
     ["Temperature: divide the scores before the softmax. Small makes it more certain, large more varied, and the order stays the same", "Top-k: a fixed number of words. Top-p: as many as are needed for the share p, so it adapts to the model's certainty", "Settings: low for facts and code, higher with top-p for creative texts. And a low temperature doesn't make wrong answers right"], "Draw a small distribution with a long tail, and show what each knob cuts off or changes.", {}),
])

STARTER = '''import numpy as np


def pick(p, u):
    # TODO: the wheel of fortune: the number of the first word whose running sum is LARGER than u.
    # (If the sum is a tiny bit below 1 because of rounding, and u lies above it: the last word.)
    pass


def rejection(f, propose, bound, n, rng):
    # TODO: draw x = propose(rng), and keep it if rng.random() * bound < f(x). Until there are n of them.
    # Return (array with the n samples, share of the accepted ones)
    pass


def importance(f, log_p, log_q, x):
    # TODO: x are samples from q. The densities are given as logarithms, and perhaps only up to a factor.
    # Weights: exp(log_p - log_q), safe against overflow (A7.2!), then divided by their sum.
    # Return (weighted mean of f(x), effective sample size)
    pass


def metropolis(log_f, x, step, n, rng):
    # TODO: suggest y = x + step * rng.normal(). Go if log(rng.random()) < log_f(y) - log_f(x).
    # Return (array with the place after each of the n steps, share of the accepted ones)
    pass


def soften(scores, temperature):
    # TODO: softmax of the scores divided by the temperature, without overflow
    pass


def top_k(p, k):
    # TODO: only the k largest probabilities remain (with a tie, the one in front), the others become 0. Sum 1 again.
    pass


def top_p(p, limit):
    # TODO: the largest ones remain until their sum reaches at least the limit. Sum 1 again.
    pass


def next_word(scores, u, temperature=1.0, k=None, limit=1.0):
    # TODO: temperature 0: simply the best word. Otherwise soften, then top_k (if k is given), then top_p, then pick with u.
    pass


# ---- the demo ----
rng = np.random.default_rng(0)
if pick([0.2, 0.5, 0.3], 0.64) is not None:
    print("wheel of fortune:", np.bincount([pick([0.2, 0.5, 0.3], u) for u in rng.random(10000)]) / 10000)
if rejection(lambda x: 1.0, lambda r: r.random(), 1.0, 5, rng) is not None:
    s, share = rejection(lambda x: x * np.exp(-x), lambda r: 10 * r.random(), 0.37, 3000, rng)
    print(f"rejection: mean {s.mean():.2f} (true: 2.00), {share:.0%} accepted")
normal = lambda m, s: (lambda x: -0.5 * ((x - m) / s) ** 2 - np.log(s))
if importance(lambda x: x, normal(0, 1), normal(0, 2), rng.normal(0, 2, 10)) is not None:
    for s in (0.5, 1, 2):
        x = rng.normal(0, s, 5000)
        value, size = importance(lambda x: x ** 2, normal(0, 1), normal(0, s), x)
        print(f"importance sampling with spread {s}: {value:.2f} (true: 1.00), effective size {size:.0f} of 5000")
hills = lambda x: np.logaddexp(-0.5 * (x + 3) ** 2, np.log(2) - 0.5 * (x - 3) ** 2)
if metropolis(hills, 0.0, 1.0, 10, rng) is not None:
    for step in (0.2, 4):
        runs = [metropolis(hills, x0, step, 4000, rng) for x0 in (-3.0, 3.0)]
        print(f"step {step}: accepted {runs[0][1]:.0%}, share on the right (true: 67%): {np.mean(runs[0][0] > 0):.0%} from the left, {np.mean(runs[1][0] > 0):.0%} from the right")
words, scores = ["chai", "coffee", "water", "lassi", "sand", "moon"], np.array([3.0, 2.2, 1.5, 1.0, -1.0, -2.0])
if next_word(scores, 0.5) is not None:
    for setting in (dict(temperature=0), dict(temperature=0.5), dict(temperature=3), dict(temperature=3, limit=0.8)):
        print(f"{str(setting):<36}", " ".join(words[next_word(scores, u, **setting)] for u in rng.random(8)))
'''
M1 = """import numpy as np
_p = pick([0.2, 0.5, 0.3], 0.64)
assert _p is not None, 'pick returns nothing yet'
assert _p == 1 and pick([0.2, 0.5, 0.3], 0.0) == 0 and pick([0.2, 0.5, 0.3], 0.2) == 1 and pick([0.2, 0.5, 0.3], 0.95) == 2
assert pick([0.0, 1.0, 0.0], 0.0) == 1, 'a word with the probability 0 must never come up'
assert pick([0.1] * 10, 0.9999999999999999999) == 9 and pick([0.3, 0.3, 0.3], 0.95) == 2, 'never outside the list'
_r = np.random.default_rng(0)
_s = rejection(lambda x: x, lambda r: r.random(), 1.0, 4000, _r)
assert _s is not None, 'rejection returns nothing yet'
assert len(_s[0]) == 4000 and abs(np.mean(_s[0]) - 2 / 3) < 0.02 and abs(np.mean(_s[0] < 0.5) - 0.25) < 0.03, 'the samples do not have the shape f'
assert abs(_s[1] - 0.5) < 0.03, 'the share of accepted darts'
assert abs(rejection(lambda x: x, lambda r: r.random(), 4.0, 1000, _r)[1] - 0.125) < 0.02, 'a lid that is too high wastes darts'"""
M2 = """import numpy as np
_n = lambda m, s, c=0.0: (lambda x: -0.5 * ((x - m) / s) ** 2 + c)
_i = importance(lambda x: x, _n(0, 1), _n(0, 1, 5.0), np.array([1.0, 2.0, 6.0]))
assert _i is not None, 'importance returns nothing yet'
assert np.isclose(_i[0], 3) and np.isclose(_i[1], 3), 'equal weights: the ordinary mean, and an unknown factor does not matter'
_i = importance(lambda x: x, lambda x: np.log(np.array([1.0, 3.0])) + 2000, lambda x: np.zeros(2) - 3000, np.array([10.0, 20.0]))
assert np.isclose(_i[0], 17.5) and np.isclose(_i[1], 1.6), 'huge logarithms must not overflow'
_r = np.random.default_rng(1)
_v, _e = importance(lambda x: x ** 2, _n(0, 1), _n(0, 2), _r.normal(0, 2, 20000))
assert abs(_v - 1) < 0.05 and 10000 < _e < 17000
_m = metropolis(_n(5, 2), 5.0, 4.0, 20000, np.random.default_rng(0))
assert _m is not None, 'metropolis returns nothing yet'
assert len(_m[0]) == 20000 and abs(np.mean(_m[0]) - 5) < 0.2 and abs(np.std(_m[0]) - 2) < 0.15, 'the walk has the wrong distribution. Do refused steps count, too?'
assert 0.3 < _m[1] < 0.7 and np.isclose(np.mean(np.diff(_m[0]) != 0), _m[1], atol=0.01)
_t = metropolis(lambda x: -x if x > 0 else -np.inf, 1.0, 1.0, 20000, np.random.default_rng(3))
assert _t[0].min() > 0 and abs(np.mean(_t[0]) - 1) < 0.15, 'never go where f is 0'
assert metropolis(_n(0, 1), 0.0, 0.01, 500, np.random.default_rng(0))[1] > 0.95"""
M3 = """import numpy as np
_s = soften([2.0, 1.0, 0.0], 1)
assert _s is not None, 'soften returns nothing yet'
assert np.allclose(_s, [0.66524096, 0.24472847, 0.09003057]) and np.allclose(soften([2.0, 1.0, 0.0], 0.5), [0.86681333, 0.11731043, 0.01587624]) and np.allclose(soften([3000.0, 2999.0], 0.001), [1, 0])
_p = np.array([0.1, 0.5, 0.15, 0.25])
_k = top_k(_p, 2)
assert _k is not None, 'top_k returns nothing yet'
assert np.allclose(_k, [0, 2 / 3, 0, 1 / 3]) and np.allclose(top_k(np.full(4, 0.25), 1), [1, 0, 0, 0]) and np.allclose(top_k(_p, 9), _p)
_t = top_p(_p, 0.8)
assert _t is not None, 'top_p returns nothing yet'
assert np.allclose(_t, [0, 0.5 / 0.9, 0.15 / 0.9, 0.25 / 0.9]) and np.allclose(top_p(_p, 0.5), [0, 1, 0, 0]) and np.allclose(top_p(_p, 0.01), [0, 1, 0, 0]) and np.allclose(top_p(_p, 1.0), _p)
assert np.allclose(_p, [0.1, 0.5, 0.15, 0.25]), 'leave the input as it is'
_x = np.log(_p)
assert next_word(_x, 0.05) is not None, 'next_word returns nothing yet'
assert next_word(_x, 0.05) == 0 and next_word(_x, 0.99) == 3 and next_word(_x, 0.99, temperature=0) == 1
assert next_word(_x, 0.0, k=2) == 1 and next_word(_x, 0.99, k=1) == 1 and next_word(_x, 0.6, limit=0.8) == 2
assert next_word(_x, 0.05, temperature=0.5) == 1 and next_word(_x, 0.12, temperature=4) == 0, 'first the temperature, then the wheel'
assert next_word(np.log(np.array([0.4, 0.3, 0.2, 0.1])), 0.99, k=2, limit=0.55) == 0, 'top_p works with the probabilities AFTER top_k: 0.4 / 0.7 = 0.57 is already enough'"""

write_chapter(MODULE, "ma-sampling", SLUG, "Sampling Methods", [
    ("Monte Carlo", "Estimate a value by drawing random examples and taking their mean.", r"\tfrac1n \sum f(x_i)"),
    ("rejection sampling", "Throw darts into a box, and keep only those that land under the curve."),
    ("importance sampling", "Draw from another distribution that visits the important region often, and correct with weights.", r"w = \tfrac{p(x)}{q(x)}"),
    ("Metropolis algorithm", "A random walk that always goes uphill, and downhill with the probability new divided by old. Every place is visited as often as it deserves."),
    ("temperature", "The number by which the scores are divided before the softmax. Small: more certain. Large: more varied."),
    ("top-p", "Keep the most probable words until together they have at least the share p. Also called nucleus sampling."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, """
**From the raindrop to the chatbot.** Build the most important samplers yourself.

1. `pick` and `rejection`: the wheel of fortune, and darts into the box.
2. `importance` and `metropolis`: weights, and a walk.
3. `soften`, `top_k`, `top_p` and `next_word`: exactly what a language model does for each word.

Then read the output. At which spread does the effective sample size collapse? With small steps, the two walkers who started on the left and on the right don't agree: who's right? And in the last lines: at which setting does the model start to drink sand, and which knob stops it?""", STARTER, [
    ("Dice and darts", "From one random number to any distribution.", M1), ("Weights and walks", "Importance sampling and Metropolis.", M2), ("The next word", "Temperature, top-k, top-p.", M3)]))
