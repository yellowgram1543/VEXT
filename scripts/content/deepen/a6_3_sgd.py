"""
Deepens A6.3 Stochastic gradient descent: all batches by hand, order, decay and averaging, accumulation, several machines, streams.

Run from the repo root:  python3 scripts/content/deepen/a6_3_sgd.py
"""
from deepen_kit import *  # noqa: F403

import itertools

import numpy as np

# the four customers 1, 2, 4, 9 at w = 4: every possible pair
g = [2 * (4 - t) for t in (1, 2, 4, 9)]
pairs = [(a + b) / 2 for a, b in itertools.combinations(g, 2)]
assert g == [6, 4, 0, -10] and pairs == [5, 3, -2, 2, -3, -5] and sum(pairs) == 0
assert near(sum(v * v for v in g) / 4, 38) and near(sum(v * v for v in pairs) / 6, 38 / 2 * 2 / 3)


def problem(seed, n=1000, d=10):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, d))
    y = X @ r.normal(size=d) + r.normal(size=n)
    best = np.linalg.lstsq(X, y, rcond=None)[0]
    H = X.T @ X / n
    return r, X, y, lambda w: float((w - best) @ H @ (w - best)) / 2


HOW = {}
for seed in range(20):
    for name in ("constant 0.1", "constant 0.01", "falling 0.1 → 0", "constant 0.1, averaged"):
        r, X, y, extra = problem(seed)
        w, avg = np.zeros(10), np.zeros(10)
        row = []
        for t in range(2000):
            if t % 100 == 0:
                order = r.permutation(1000)
            b = order[(t % 100) * 10:(t % 100) * 10 + 10]
            a = 0.1 * (1 - t / 2000) if "falling" in name else 0.01 if "0.01" in name else 0.1
            w = w - a * X[b].T @ (X[b] @ w - y[b]) / 10
            avg = 0.99 * avg + 0.01 * w if t else w.copy()
            if t + 1 in (100, 2000):
                row.append(extra(avg if "averaged" in name else w))
        HOW.setdefault(name, []).append(row)
HOW = [[k] + [f"{v:.4f}" if v >= 0.0001 else f"{v:.5f}" for v in np.median(m, 0)] for k, m in HOW.items()]
print(*HOW, sep="\n")

SIZE = []
for B in (1, 8, 64, 512):
    best = None
    for a in (0.003, 0.01, 0.03, 0.1, 0.3, 0.6, 1.0):
        n = []
        for seed in range(9):
            r, X, y, extra = problem(seed, 20000)
            w = np.zeros(10)
            for t in range(1, 4001):
                b = r.integers(0, 20000, B)
                w = w - a * X[b].T @ (X[b] @ w - y[b]) / B
                if not np.isfinite(w).all() or np.abs(w).max() > 1e3:
                    t = 10 ** 6
                    break
                if extra(w) < 0.02:
                    break
            n.append(t if t < 4000 else 10 ** 6)
        m = float(np.median(n))
        if best is None or m < best[0]:
            best = (m, a)
    SIZE.append([str(B), f"{best[1]:g}", f"{best[0]:,.0f}", f"{best[0] * B:,.0f}", f"{best[0] * (1 + 0.01 * B):,.0f} ms"])
print(*SIZE, sep="\n")

CODE_ORDER = """import numpy as np
rng = np.random.default_rng(0)
X = np.column_stack([np.ones(600), rng.normal(size=600)])
y = np.repeat([0.0, 3.0, 9.0], 200) + 2 * X[:, 1] + rng.normal(size=600)       # sorted: three shops, one after another
best = np.linalg.lstsq(X, y, rcond=None)[0]

def train(order, average=False, epochs=20, batch=10, rate=0.1):
    w, mean, ends = np.zeros(2), np.zeros(2), []
    for e in range(epochs):
        idx = {'as in the file': np.arange(600), 'shuffled every epoch': rng.permutation(600)}[order]
        for i in range(0, 600, batch):
            b = idx[i:i + batch]
            w = w - rate * X[b].T @ (X[b] @ w - y[b]) / batch
            mean = 0.98 * mean + 0.02 * w                     # a sliding average of the weights
        ends.append(np.abs((mean if average else w) - best).max())
    return np.mean(ends[-10:])                                # the error at the end of the last 10 epochs

print('best answer:', best.round(2))
for order in ('as in the file', 'shuffled every epoch'):
    print(f'{order:<22} error {train(order):.3f}   with averaged weights {train(order, True):.3f}')"""

CODE_WORK = """import numpy as np, random
random.seed(0)

def stream(n):                                                # a huge sorted file that never fits into memory
    for i in range(n): yield i

def shuffled(source, size):                                   # a shuffle buffer: memory for 'size' examples only
    buffer = []
    for x in source:
        if len(buffer) < size:
            buffer.append(x)
            continue
        k = random.randrange(size)
        yield buffer[k]
        buffer[k] = x
    random.shuffle(buffer)
    yield from buffer

for size in (1, 100, 1000, 5000):
    out = list(shuffled(stream(10_000), size))
    assert sorted(out) == list(range(10_000))                 # nothing lost, nothing twice
    first = out[:100]
    print(f'buffer {size:>5}: the first 100 examples come from places {min(first):>4} to {max(first):>4} of 10,000')

rng = np.random.default_rng(0)                                # accumulation: four small batches = one large one
X, y, w = rng.normal(size=(64, 3)), rng.normal(size=64), np.ones(3)
grad = lambda X, y: X.T @ (X @ w - y) / len(y)
total = np.zeros(3)
for i in range(0, 64, 16):
    total += grad(X[i:i + 16], y[i:i + 16]) / 4               # divide by the number of parts!
print('the same gradient:', np.allclose(total, grad(X, y)))"""

c = Chapter("optimization", "03-stochastic-gradient-descent")
c.after("u-story", callout("u-map", "key-idea", "What this chapter is about", r"""
Nearly every neural network in the world has been trained with the idea of this chapter: *don't look at everything, look at a few, and take a step.* Five parts:

1. **The idea,** by hand, with every possible batch.
2. **How noisy is it?** The square-root rule.
3. **Travelling and landing:** the noise floor, and three ways to get below it.
4. **How large should a batch be?** Steps, examples and time.
5. **At work:** order, too little memory, several machines, files that are too large.

You need A6.1 and A6.2, and the square-root rule (A5.9). A good place for a break is after part 3."""))
c.after("u-unbiased", worked("u-we-all", "Check it: every batch of two that's possible", [
    ("Four slopes", r"The four customers want $1, 2, 4, 9$. At $w = 4$, their slopes are $6, \; 4, \; 0, \; -10$. The full gradient is $0$: we're already at the minimum."),
    ("All six pairs", r"Averages: $5, \; 3, \; -2, \; 2, \; -3, \; -5$."),
    ("Right on average", r"Their sum is $0$. ✓ So the mean over all the batches is the full gradient."),
    ("But not one of them is 0", r"Although we're at the best place, *every* batch pushes us away. That's why SGD never comes to rest."),
    ("How strong is the noise?", r"The variance of a single slope: $\frac{36 + 16 + 0 + 100}{4} = 38$. Of a pair: $\frac{25 + 9 + 4 + 4 + 9 + 25}{6} = 12.7$."),
    ("Shouldn't it be 38 / 2 = 19?", r"That holds if you put the customer back after drawing. Without putting back, it's a bit less: $19 \cdot \frac{N - B}{N - 1} = 19 \cdot \frac23 = 12.7$ ✓. With a million examples, nobody notices the difference.")],
    "Unbiased doesn't mean correct. It means: the mistakes cancel out in the long run."))
c.after("u-floor",
    compare("u-table-how", "1,000 examples, batches of 10: how far is the loss above the best possible one?", ["Learning rate", "After 1 epoch", "After 20 epochs"], HOW),
    callout("u-below", "key-idea", "Three ways below the noise floor", r"""
**1. Let the rate fall.** Large steps for travelling, small ones for landing. There's an old rule for when this surely arrives: the sum of all the rates has to be infinite (so that you can get everywhere), but the sum of their squares finite (so that the noise dies out). $\frac1t$ fulfils this. In practice you use a cosine (A6.2).

**2. Average the weights.** Keep walking with the large rate, but also keep a sliding average of *where you've been*: $\bar{\mathbf w} \leftarrow 0.99\,\bar{\mathbf w} + 0.01\,\mathbf w$. You jump around the minimum, and the average lies in the middle. It costs a second copy of the weights and hardly any time. Many image generators use exactly this copy at the end (*EMA weights*).

**3. Larger batches towards the end.** Four times the batch halves the noise, just as a smaller rate does.

All three have the same goal. What doesn't help is waiting: at a constant rate, 1,000 more epochs change nothing."""),
    worked("u-we-ema", "Averaging, by hand", [
        ("The walk", r"The minimum is at $10$. SGD jumps: $12, \; 8, \; 11, \; 9$."),
        ("Start", r"The average starts at the first value: $12$. We take $0.5$ and $0.5$ here, so that something happens."),
        ("Step by step", r"$\frac{12 + 8}{2} = 10$. $\; \frac{10 + 11}{2} = 10.5$. $\; \frac{10.5 + 9}{2} = 9.75$."),
        ("Compare", r"The last position is off by $1$, the average by $0.25$."),
        ("What to be careful about", r"If you're still *travelling*, the average lags behind. After one epoch, it's worse in the table above, too. So only use it at the end.")],
        "The average forgets slowly: with 0.99, it remembers about the last 100 steps."))
c.after("u-table",
    compare("u-table-size", "20,000 examples: how long until the loss is within 0.02 of the best? (best rate for each batch size)", ["Batch", "Best rate", "Steps", "Examples used", "Time, if a step takes 1 ms + 0.01 ms per example"], SIZE),
    worked("u-we-size", "Three numbers, three different winners", [
        ("Fewest examples", r"The small batches. Each example is used for a step of its own."),
        ("Fewest steps", r"The large batches. But look: from 64 to 512, *eight times* the work per step saves only a few steps."),
        ("Least time", r"Somewhere in the middle, because every step also has fixed costs."),
        ("The rule", r"Make the batch larger as long as the number of steps still falls about as fast as the batch grows. After that, you're paying for accuracy that nobody needs."),
        ("In practice", r"32 to 256 is a good start for most problems. Then test one size above and one below, each with its *own* rate.")],
        "Never compare batch sizes with the same learning rate for all of them. That only tells you which one the rate happened to suit."))
c.after("u-hardware",
    worked("u-we-accumulate", "Part 5: Too little memory? Collect gradients", [
        ("The wish", r"A batch of 64. But the graphics card only has room for 16."),
        ("The trick", r"Calculate the gradients of 4 small batches one after the other, *without* taking a step. Add them up. Then take one step."),
        ("Don't forget to divide", r"Each part is already an average over 16. So the sum has to be divided by 4. Otherwise, your learning rate is 4 times as large as you think."),
        ("If the parts aren't equally large", r"Averages: 4 examples give $2$, and 1 example gives $10$. The mean of the two is $6$. The right answer is $\frac{4 \cdot 2 + 1 \cdot 10}{5} = 3.6$. So weight with the number of examples."),
        ("The price", r"Four times as long per step. The result is the same (except for layers that look at the whole batch, such as batch normalization, C2).")],
        "This is called gradient accumulation. The batch size is no longer limited by the memory."),
    worked("u-we-machines", "Eight machines at once", [
        ("The set-up", r"Each machine has a copy of the weights and gets 32 *different* examples."),
        ("One step", r"Everybody calculates their gradient. Then all of them are averaged, and everybody takes the same step. So the copies stay equal."),
        ("What is it really?", r"One batch of $8 \cdot 32 = 256$."),
        ("The learning rate", r"With 32 examples, $0.1$ was good. A rule of thumb: 8 times the batch, 8 times the rate: $0.8$. With a warmup, because $0.8$ would be dangerous right at the start."),
        ("Where the rule ends", r"At $\frac{2}{\lambda_{max}}$ (A6.2). The noise gets smaller with the batch, but the curvature doesn't. That's why 1,000 machines don't make it 1,000 times faster.")],
        "Data-parallel training is mini-batch SGD, with the batch spread over several machines."),
    callout("u-more", "note", "Order, balance, and files that are too large", r"""
**Shuffle anew every epoch.** This is usually even a bit better than drawing at random each time, because every example comes up exactly once per epoch.

**Too large for the memory?** Then you can't shuffle the whole file. Use a *shuffle buffer*: keep 10,000 examples in memory, give out a random one of them, and put the next one from the file in its place. If the file is sorted, that's not enough. Then first cut it into 1,000 pieces, and read *these* in random order.

**Rare classes.** With $1\%$ fraud and batches of 32, 72% of the batches contain no fraud at all ($0.99^{32} = 0.72$). Then take care that every batch has some, and take this into account in the loss or the threshold (B6.4).

**Repeatable.** Fix the random start, and save it together with the weights. Otherwise you can't continue an interrupted run properly, and you can never find out why a run went wrong.

**Is the noise good for something?** It helps to leave saddle points (A4.8), where the full gradient is exactly 0. Whether it also leads to solutions that work better on new data is still being discussed by researchers. There are signs for it, but also good results with very large batches."""))
assert near(0.99 ** 32, 0.725, 0.001)
c.after("r-code-race", runnable("r-code-order", "Sorted, shuffled, averaged", CODE_ORDER, ("numpy",)))
c.after("r-code-noise", runnable("r-code-work", "The way you'd do it at work: a shuffle buffer and collected gradients", CODE_WORK, ("numpy",)))
c.practices([
    ("calculator", r"$N = 50{,}000$ examples. Your card has room for 32 at a time, but you want batches of 128. (a) How many small batches do you collect per step, and how many steps does one epoch have (without the incomplete last one)? (b) The colleague before you trained with 32 and the rate $0.02$. Which rate do you start with? (c) How does the noise compare with his? (d) After 5 epochs, how many steps has he taken, and how many have you? (e) You've forgotten to divide by the number of parts. What do you notice?",
     r"""**(a)** $\frac{128}{32} = 4$ parts per step. $\frac{50{,}000}{128} = 390.6$, so 390 steps per epoch.

**(b)** 4 times the batch, so 4 times the rate as a starting point: $0.08$. With a short warmup, and then check with half and double.

**(c)** The noise of the *gradient* is half his: $\frac{1}{\sqrt4}$. But your steps are 4 times as long, so *each step* shakes twice as much. He takes 4 steps in the same time, and their random parts add up to $\sqrt4 = 2$. So over the same number of examples, it's the same. That's exactly the reason for the rule in (b)!

**(d)** He: $\lfloor\frac{50{,}000}{32}\rfloor \cdot 5 = 1562 \cdot 5 = 7{,}810$. You: $390 \cdot 5 = 1{,}950$.

**(e)** The gradient is 4 times too large, so the rate is really $0.32$ instead of $0.08$. Perhaps it explodes, perhaps it's only restless. Nothing tells you what's wrong, and that's the nasty thing about it. The test: compare the gradient of 4 collected parts with that of one whole batch, once, on a small network."""),
    ("help", r"**An open problem. There's no recipe this time.** An app has 2 million orders in one file of 30 GB, sorted by date. You're to train a model that predicts how long a delivery takes. Your laptop has 8 GB of memory, and reading the whole file takes 10 minutes. How do you organise the training? Think about: the order, the test data, the batch size, interruptions, and how you notice early that something's wrong.",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. First of all, the test data, and by date!** The model will predict the *future*. So: the last 4 weeks for the test, the 4 weeks before for validation, everything earlier for the training. If you shuffled first and then divided, the model would know the traffic jam of 12 May from other orders of the same day (B1.7).

**2. Do you need everything?** Start with $1\%$ (20,000 orders, 300 MB, fits easily). Then $10\%$. If the error hardly falls from $1\%$ to $10\%$ (learning curve, B1.3), you've saved yourself the whole effort with the 30 GB. That's the cheapest idea in the entire plan.

**3. If you do need everything: rearrange once.** Convert the file into 500 pieces with a compact format and only the columns that you need. Perhaps 3 GB remain of the 30. While doing this, put each order into a *random* piece. Then every piece is a mixture of the whole time, and the sorting is gone for good.

**4. In every epoch:** read the pieces in a new random order, with a shuffle buffer of 20,000 orders on top. One process reads ahead while another calculates. Otherwise, the training mostly waits for the disk.

**5. Batch size:** 256 to start with. The orders are small, so the fixed costs per step dominate, and one of 1,024 is worth trying. The rate gets its own test for each size.

**6. Interruptions.** Every 10 minutes, save: weights, velocity, step number, random state, *and which pieces have already been read*. Without the last one, you start again at the beginning, and the first pieces are seen more often than the rest.

**7. Notice early what's wrong:**
- *Before the training:* the error if you always predict the median. Whoever doesn't beat this has learned nothing.
- *After 1 minute:* can the model learn 100 orders by heart?
- *During the training:* the smoothed training loss, and the validation loss every 1,000 steps (not every epoch, because an epoch is far too long here).
- *Jumps in waves* with the rhythm of the pieces? Then the mixing hasn't worked.

**8. Think of the thing itself.** The orders are from two years. Has a new city been added in the meantime, or a new kind of courier? Then perhaps the last six months alone are better than everything. Try it out: that's one run with a quarter of the data.

Points 1 and 2 are worth more than all the technology in 3 to 6. Beginners start with the buffer, experienced people start with $1\%$."""),
], keep=3)
c.maths([
    (r"The four slopes are $6, 4, 0, -10$. A batch contains the first and the last one. What's its gradient?", "-2", 0.001, r"$\frac{6 - 10}{2}$"),
    (r"You collect 8 parts of 16 examples. Which batch size does this correspond to?", "128", 0.001, r"$8 \cdot 16$"),
    (r"Batch 64 with the rate $0.05$ works well. Which rate do you try first with batch 256, by the rule of thumb?", "0.2", 0.001, r"4 times the batch, 4 times the rate."),
    (r"Average of 30 examples: gradient $2$. Average of 10 further examples: gradient $6$. What's the gradient of all 40?", "3", 0.001, r"$\frac{30 \cdot 2 + 10 \cdot 6}{40}$"),
], keep=5)
c.coding([
    ("Write `sgd_averaged(grads, w, rate, beta)`. `grads` is a list of functions: in step `i`, `grads[i](w)` gives the slope of the batch at the place `w`. Take a normal step each time, and keep a sliding average that starts at the *start value* `w`: `mean = beta * mean + (1 - beta) * w` (with the new `w`). Return `(w, mean)`.",
     "def sgd_averaged(grads, w, rate, beta):\n    # TODO\n    pass\n\npull = lambda t: (lambda w: 2 * (w - t))\nprint(sgd_averaged([pull(1), pull(9), pull(2), pull(4)], 4.0, 0.25, 0.5))",
     "def sgd_averaged(grads, w, rate, beta):\n    mean = w\n    for g in grads:\n        w = w - rate * g(w)\n        mean = beta * mean + (1 - beta) * w\n    return w, mean\n\npull = lambda t: (lambda w: 2 * (w - t))\nprint(sgd_averaged([pull(1), pull(9), pull(2), pull(4)], 4.0, 0.25, 0.5))",
     "_p = lambda t: (lambda w: 2 * (w - t))\n_r = sgd_averaged([_p(1), _p(9), _p(2), _p(4)], 4.0, 0.25, 0.5)\nassert _r is not None, 'nothing is returned yet'\nassert abs(_r[0] - 3.9375) < 1e-12, 'the normal walk must not use the average'\nassert abs(_r[1] - 4.0625) < 1e-12\nassert sgd_averaged([], 3.0, 0.1, 0.9) == (3.0, 3.0), 'no step: nothing changes'\n_w, _m = sgd_averaged([_p(0)], 1.0, 0.5, 0.9)\nassert abs(_w) < 1e-12 and abs(_m - 0.9) < 1e-12, 'the average starts at the start value and uses the NEW w'",
     ["Two variables: `w` walks, `mean` only watches.", "The gradient is always calculated at `w`, never at `mean`."]),
], keep=2)
s = c.block("u-summary")["data"]["points"]
for p in ("Below the noise floor: let the rate fall, average the weights, or make the batches larger.", "A larger batch saves steps only up to a point. Compare sizes with a rate of their own each.", "Too little memory: collect the gradients of several parts, and divide by their number.", "Several machines are simply one large batch."):
    if p not in s:
        s.append(p)
c.save()
