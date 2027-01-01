"""
Generates C2.4 "Learning Rate Schedules" (topics as in Goodfellow Ch. 8.3.1 and Géron Ch. 11, in our own words).

Run from the repo root (needs torch and scikit-learn for the measured tables):
    python3 scripts/content/training-deep-nets/c2_4_schedules.py
Check with scripts/content/verify_chapter.py.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from chapter_kit import *  # noqa: E402,F403
import lab  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

MODULE, SLUG = "training-deep-nets", "04-learning-rate-schedules"
data = lab.digits()
cos = lambda t, T: 0.5 * (1 + math.cos(math.pi * t / T))
step = lambda t, T: 1 if t < T / 2 else 0.1 if t < 3 * T / 4 else 0.01
line = lambda t, T: 1 - t / T
warm = lambda f, w=0.1: lambda t, T: (t + 1) / (w * T) if t < w * T else f(t - w * T, T - w * T)


def final(make, opt, lr, epochs, sched, seeds=5, stop=None):
    L, A = [], []
    for s in range(seeds):
        torch.manual_seed(s)
        net = make()
        f = sched if stop is None else (lambda t, T: sched(t, T * epochs / stop))
        loss, acc = lab.run(net, opt(net.parameters(), lr), data, stop or epochs, sched=f, seed=s)
        L.append(loss[-1])
        A.append(acc[-1])
    return float(np.median(L)), float(np.mean(A))


f3 = lambda v: f"{v:.3f}" if v < 1 else f"{v:.2f}"
KINDS = (("constant", None), ("in steps", step), ("linear", line), ("cosine", cos), ("warmup + cosine", warm(cos)))
FALL = [[name] + [f3(final(lambda: lab.mlp(), lab.MOMENTUM, lr, 10, s)[0]) for lr in (0.03, 0.1, 0.2)] for name, s in KINDS]
print("fall", *FALL, sep="\n")
DEEP = []
for name, s in (KINDS[0], KINDS[3], KINDS[4]):
    row = [name]
    for lr in (0.001, 0.003, 0.01):
        L, A = final(lambda: lab.mlp(depth=10), lab.ADAM, lr, 10, s)
        row.append(f"{f3(L)} · {100 * A:.0f}%")
    DEEP.append(row)
print("deep", *DEEP, sep="\n")
CUT = [["planned for 4 epochs, trained for 4", f3(final(lambda: lab.mlp(), lab.MOMENTUM, 0.1, 4, cos)[0])], ["planned for 12 epochs, stopped after 4", f3(final(lambda: lab.mlp(), lab.MOMENTUM, 0.1, 12, cos, stop=4)[0])], ["planned for 12 epochs, trained for 12", f3(final(lambda: lab.mlp(), lab.MOMENTUM, 0.1, 12, cos)[0])]]
print("cut", *CUT, sep="\n")

# by hand
assert near(1563 * 0.18 / 60 + 2, 6.69, 0.01) and near(540 / 6.69, 80.7, 0.1) and near(540 / (1563 * 0.18 / 60 + 1), 94.9, 0.1)
floor = lambda a: a / (2 - a)
assert near(floor(0.1), 0.0526, 0.0001) and near(floor(0.01), 0.005025, 0.00001) and near(math.sqrt(floor(0.1)), 0.229, 0.001)
assert near(0.5 * (1 + math.cos(math.pi / 4)), 0.8536, 0.0001) and near(0.9 ** 22, 0.0985, 0.0001)
assert near(512 ** -0.5 * 4000 ** -0.5, 0.000699, 0.000001)
assert near(sum(cos(t, 1000) for t in range(1000)) / 1000, 0.5, 0.001)

TRACE = """peak, total, warmup = 0.1, 110, 10
step = 4
early = round(peak * (step + 1) / warmup, 3)
step = 60
progress = (step - warmup) / (total - warmup)
middle = round(peak * (1 - progress), 3)
step = 110
progress = (step - warmup) / (total - warmup)
late = round(peak * (1 - progress), 3)"""

CODE_FLOOR = """import numpy as np
rng = np.random.default_rng(0)
def sgd(schedule, steps=4000):                                # f = x^2 / 2, and every slope has noise of size 1
    x = np.full(500, 10.0)                                    # 500 runs at once
    for t in range(steps):
        x = x - schedule(t / steps) * (x + rng.normal(size=500))
        if t == 50: early = np.abs(x).mean()
    return early, np.abs(x).mean()

print('schedule             distance after 50 steps   at the end')
for name, f in (('always 0.1', lambda p: 0.1), ('always 0.001', lambda p: 0.001), ('0.1 falls linearly', lambda p: 0.1 * (1 - p)),
                ('0.1, cosine', lambda p: 0.05 * (1 + np.cos(np.pi * p))), ('0.1, then 0.01, 0.001', lambda p: 0.1 if p < .5 else 0.01 if p < .75 else 0.001)):
    a, b = sgd(f)
    print(f'{name:<22} {a:>14.2f} {b:>16.3f}')"""

CODE_RANGE = """import numpy as np
from sklearn.datasets import load_digits
X, y = load_digits(return_X_y=True)
X = (X - X.mean()) / X.std()
rng = np.random.default_rng(0)
W1, W2 = (2 / 64) ** 0.5 * rng.normal(size=(64, 64)), (2 / 64) ** 0.5 * rng.normal(size=(64, 10))
V1, V2 = np.zeros_like(W1), np.zeros_like(W2)
rates = 1e-4 * (1e4) ** np.linspace(0, 1, 100)                # from 0.0001 to 1, always by the same factor
losses = []
for rate in rates:
    j = rng.integers(0, 1200, 64)
    H = np.maximum(0, X[j] @ W1)
    S = H @ W2
    P = np.exp(S - S.max(axis=1, keepdims=True)); P /= P.sum(axis=1, keepdims=True)
    losses.append(-np.log(P[np.arange(64), y[j]] + 1e-12).mean())
    if losses[-1] > 4 * min(losses): break
    D = (P - np.eye(10)[y[j]]) / 64
    G2, G1 = H.T @ D, X[j].T @ ((D @ W2.T) * (H > 0))
    V1, V2 = 0.9 * V1 + G1, 0.9 * V2 + G2
    W1, W2 = W1 - rate * V1, W2 - rate * V2
smooth = [np.mean(losses[max(0, i - 7):i + 1]) for i in range(len(losses))]
for i in range(0, len(smooth), 8):
    print(f'rate {rates[i]:.4f}  loss {smooth[i]:.2f}  ' + '#' * round(12 * smooth[i]))
print(f'stopped at {rates[len(losses) - 1]:.2f}, lowest loss at {rates[int(np.argmin(smooth))]:.2f}')"""

CODE_WORK = """import math
def plan(examples, batch, epochs, peak, warmup_share=0.05, low=0.0):
    steps = math.ceil(examples / batch) * epochs
    warmup = max(1, round(steps * warmup_share))
    def rate(t):
        if t < warmup: return peak * (t + 1) / warmup
        p = min(1.0, (t - warmup) / (steps - warmup))
        return low + (peak - low) * 0.5 * (1 + math.cos(math.pi * p))
    return steps, warmup, rate

steps, warmup, rate = plan(examples=50_000, batch=128, epochs=10, peak=0.003)
print(f'{steps} steps, {warmup} of them warmup')
for t in range(0, steps, steps // 12):                        # look at the curve BEFORE you start
    print(f'step {t:>4}  {rate(t):.5f}  ' + '#' * round(rate(t) / 0.003 * 40))
print('the last rate:', f'{rate(steps - 1):.1e}')
print('sum of all rates / peak / steps:', round(sum(rate(t) for t in range(steps)) / 0.003 / steps, 2))

print('the classic mistake: one call per EPOCH instead of per step')
print('   after 10 epochs, the rate is', f'{rate(10):.5f}', 'and not 0')"""

UNDERSTAND = [
    story("The Ferry", r"""
Once a month, Meena takes the ferry across the river to buy tea. This time, the niece is standing next to the ferryman.

At the jetty, he gives the engine only a little gas. "Otherwise I'll tear the ropes off, and the baskets will fall over." Only when the boat is free and lies quietly in the water does he push the lever all the way forward. The bow rises. The middle of the river rushes past.

Long before the other bank, he pulls the lever back. A little, then a little more.

"We're still far away!" says the niece. "We could be there much sooner."

"We could be *at* the bank much sooner," says the ferryman. "But not at the jetty."

For the last few metres, he switches the engine off altogether. Without a sound, the boat glides against the old tyres.

"How do you know when to slow down?"

"I know how wide the river is," he says. "If you don't know that, you can't drive a ferry." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
Gently away from the jetty, full speed in the middle, gently to the other side. Nearly every large network is trained like this. In this chapter, you'll learn why, and how you plan such a journey. Five parts:

1. **Why slow down at the end?** The noise decides how close you get.
2. **The curves:** steps, lines, cosine, and what they have in common.
3. **Why slowly at the beginning?** Warmup.
4. **Finding the highest rate:** the range test.
5. **At work:** how wide is the river? Steps, epochs, and the usual mistakes.

You need A6.3 (noise floor), C2.2 and C2.3. A good place for a break is after part 3."""),
    callout("u-floor", "key-idea", "Part 1: The rate decides how close you get", r"""
In A6.3, you saw that SGD with a constant rate never comes to rest: every batch pushes the weights a little in a random direction. They tremble around the minimum. How strongly?

Take $f = \frac12 x^2$, with the slope $x$ plus noise with the variance 1. After many steps, $x$ has the variance

$$\frac{\alpha}{2 - \alpha} \approx \frac\alpha2.$$

So the distance from the minimum is proportional to the *root* of the rate. Ten times closer needs a rate that's a hundred times smaller.

And the way there? With a small rate, it takes for ever. So: **large at the beginning, in order to travel. Small at the end, in order to land.** A plan for this is called a **[[learning rate schedule]]**."""),
    worked("u-we-floor", "Where does this formula come from?", [
        ("One step", r"$x \leftarrow x - \alpha(x + \xi) = (1 - \alpha)x - \alpha\xi$. Here, $\xi$ is the noise, with mean 0 and variance 1."),
        ("The variance after the step", r"$V \leftarrow (1 - \alpha)^2 V + \alpha^2$. (Independent parts: the variances add up, A5.5.)"),
        ("After a long time, nothing changes any more", r"$V = (1 - \alpha)^2 V + \alpha^2$."),
        ("Solve for V", r"$V = \frac{\alpha^2}{1 - (1 - \alpha)^2} = \frac{\alpha^2}{2\alpha - \alpha^2} = \frac{\alpha}{2 - \alpha}$ ✓."),
        ("With numbers", r"$\alpha = 0.1$: $V = 0.053$, so a typical distance of $0.23$. $\alpha = 0.001$: $V = 0.0005$, so $0.022$."),
        ("The price of the small rate", r"The distance shrinks by only $0.1\%$ per step. From $10$ to $0.1$, that takes $4{,}600$ steps. With $0.1$: $44$.")],
        "In the Reinforce stage, a program checks this with 500 runs at once."),
    compare("u-table-fall", "Training loss after 10 epochs with momentum, for three highest rates (digits, median of 5 runs)", ["Schedule", "0.03", "0.1", "0.2"], FALL),
    worked("u-we-fall", "Read this table carefully. It's honest", [
        ("The first column", r"With the small rate, the constant one is the *best*! It's small enough to land, and every slowing down only costs distance."),
        ("The second column", r"With $0.1$, the constant rate is the worst. All the falling ones are 3 to 20 times better."),
        ("The third column", r"$0.2$ is really too high. Falling rates save the run, more or less. But don't rely on this."),
        ("Compare the best values", r"The best cell of the whole table has a *high* rate that *falls*. That's the actual gain: the schedule allows you a higher rate at the beginning."),
        ("So", r"A schedule without a higher rate brings nothing. If you introduce one, tune the highest rate again.")],
        "The differences between linear, cosine and steps are smaller than those between 'falls' and 'doesn't fall'. Don't spend a week on the shape."),
    worked("u-we-nonoise", "And if there's no noise at all?", [
        ("An observation", r"Sometimes, a constant rate lands perfectly, and a schedule brings nothing. Is the theory wrong?"),
        ("Where does the noise come from?", r"From the *differences* between the batches. At the best place, every example pulls in a different direction, and only the sum is 0."),
        ("A large network on clean, easy data", r"It can learn *every single* example by heart. Then, at the minimum, the slope of each example is 0, and not only the sum. No pull, no noise, no trembling!"),
        ("In real life", r"Some labels are wrong, some pictures are unreadable, and language models never know the next word for certain. There, the examples always contradict each other, and the noise stays."),
        ("You can try this yourself", r"In the Apply stage, 20% of the training labels are wrong. There, the falling rate makes a great difference for new digits. With clean labels, hardly any.")],
        "A schedule fights noise. So first ask whether there is any. In nearly all serious tasks, there is."),
    callout("u-catalogue", "definition", "Part 2: The curves", r"""
$t$ is the step, $T$ the number of all the steps, and $\alpha_0$ the highest rate.

- **In steps:** divide by 10 after $\frac12$ and after $\frac34$ of the time. The classic for image networks. The loss then falls like a staircase.
- **Exponential:** $\alpha_0 \cdot \gamma^t$. In each step, the same share less.
- **Linear:** $\alpha_0 (1 - \frac tT)$. As simple as it gets, and astonishingly good.
- **[[cosine schedule]]:** $\frac{\alpha_0}{2}\left(1 + \cos\frac{\pi t}{T}\right)$. Stays high for long, falls quickly in the middle, and lands gently.
- **One over root:** $\frac{\alpha_0}{\sqrt t}$. You don't need to know $T$ for this. Good if you don't know how long you'll be training.
- **On a [[plateau]]:** wait until the validation loss hasn't improved for a while, then divide by 2, 5 or 10. It reacts, instead of planning."""),
    viz("u-viz-curves", "The curves side by side", "function-plot", {
        "x": {"min": 0, "max": 100, "label": "progress of the training (%)"}, "y": {"min": 0, "max": 1.1, "label": "share of the highest rate"},
        "params": [{"name": "w", "min": 0, "max": 30, "step": 1, "value": 5, "label": "length of the warmup (%)"}],
        "functions": [{"expr": "x < w ? x/max(w,0.01) : 0.5*(1+cos(pi*(x-w)/(100-w)))", "label": "warmup + cosine", "color": PURPLE}, {"expr": "1-x/100", "label": "linear", "color": ORANGE}, {"expr": "x < 50 ? 1 : (x < 75 ? 0.1 : 0.01)", "label": "in steps", "color": BLUE}, {"expr": "0.95^x", "label": "exponential", "color": GREY}],
        "instructions": "Pull the slider for the warmup. Where is the cosine higher than the line, and where is it lower? How much of the time does each curve spend below a tenth of the highest rate?"}),
    worked("u-we-cosine", "Cosine, by hand", [
        ("The plan", r"$\alpha_0 = 0.1$, $T = 200$ steps."),
        ("Step 0", r"$\cos 0 = 1$: $\frac{0.1}{2} \cdot 2 = 0.1$."),
        ("Step 50, a quarter", r"$\cos\frac\pi4 = 0.707$: $0.05 \cdot 1.707 = 0.085$. Hardly any less."),
        ("Step 100, half-way", r"$\cos\frac\pi2 = 0$: $0.05$."),
        ("Step 150", r"$\cos\frac{3\pi}{4} = -0.707$: $0.05 \cdot 0.293 = 0.015$."),
        ("Step 200", r"$\cos\pi = -1$: $0$."),
        ("Not quite to 0?", r"Some let it end at a lowest value, for example $\frac{1}{10}$ of the highest: $\alpha_{min} + \frac{\alpha_0 - \alpha_{min}}{2}(1 + \cos\dots)$.")],
        "On average, the cosine and the line are both at half the highest rate. So they travel equally far. The cosine only divides it up differently."),
    fill("u-fill", "Your turn: in steps and linear", [
        r"The highest rate is $0.2$, and there are 400 steps. In steps: divide by 10 after 200 and after 300.", ("Rate in step 250?", "0.02"), ("And in step 399?", "0.002"), ("Linear: rate in step 100?", "0.15"), ("Linear: in step 300?", "0.05")],
        "In step 250, the linear one is still at 0.075. The steps have already finished travelling by then."),
    callout("u-warmup", "definition", "Part 3: Warmup", r"""
At the beginning, let the rate rise from nearly 0 to its highest value, usually over the first 1% to 10% of the steps. This is called **[[warmup]]**. Three reasons:

1. **The start is steep.** With random weights, the curvature is often especially large, and so the limit $\frac{2}{\lambda_{max}}$ (A6.2) especially low. After a few hundred steps, the network has reached a friendlier area.
2. **Adam's notebooks are empty** (C2.3). $\hat v$ rests on a few numbers, and can be badly wrong. During the warmup, this does little harm.
3. **Large batches need large rates** (A6.3), and those would be dangerous right at the start.

If a run explodes within the first 100 steps and works later with the same rate, a warmup is the right cure. If it explodes *later*, the highest rate is too high."""),
    compare("u-table-deep", "Ten layers, Adam, 10 epochs: training loss · right on new digits (5 runs)", ["Schedule", "0.001", "0.003", "0.01"], DEEP),
    worked("u-we-deep", "What does the warmup bring here?", [
        ("From constant to cosine", "With 0.003 and 0.01, a lot: the loss falls to about a tenth."),
        ("From cosine to warmup + cosine", "A little. In this small network, the start isn't very dangerous."),
        ("Does it do any harm?", "No, nowhere. It costs 10% of the steps, and the result is the same or better."),
        ("Where is it indispensable?", "With transformers without special precautions, and with very large batches. There, the training often doesn't start at all without a warmup."),
        ("So the habit is", "Always a short warmup. It's an insurance policy with a low premium.")],
        "Experiments with small networks show you the mechanism. They don't show how important it is with large ones. Say this honestly when you report on your own experiments."),
    worked("u-we-noam", "A famous formula, taken apart", [
        ("It's in the transformer paper of 2017", r"$\alpha = d^{-0.5} \cdot \min(t^{-0.5}, \; t \cdot w^{-1.5})$, with the width $d = 512$ and the warmup $w = 4000$."),
        ("The min", r"At first, $t \cdot w^{-1.5}$ is the smaller one: a straight line upwards. Later $t^{-0.5}$: one over root."),
        ("Where do they meet?", r"$t^{-0.5} = t \cdot w^{-1.5}$, so $t = w$. Exactly at the end of the warmup."),
        ("The highest rate", r"$512^{-0.5} \cdot 4000^{-0.5} = 0.0442 \cdot 0.0158 = 0.0007$."),
        ("The factor in front", r"The wider the network, the smaller the rate. You know the reason from C2.2: with Adam, the steps are equally long, but in wide layers, the weights are smaller.")],
        "Formulas like this look frightening. Insert two or three numbers, and they turn into a simple curve."),
    callout("u-range", "definition", "Part 4: How high may the highest rate be?", r"""
You already met the **range test** in A6.2. With schedules, it's even more important, because now you're looking for the *highest* rate, and not for one that works all the time.

1. Start at a tiny rate, and multiply it by the same factor after each step, until the loss explodes. 100 to 300 steps.
2. Draw the *smoothed* loss over the rate (with a logarithmic axis).
3. Three places: where it starts to fall, where it falls most steeply, and where it rises again.
4. Take the steepest place as the highest rate. Or: a third to a tenth of the rate at which the loss is lowest.

**The limits:** the test takes place right at the start, at the steepest time. With a warmup, somewhat higher rates are possible. And it uses a few steps per rate, so it's noisy. So afterwards, confirm with two or three short runs."""),
    worked("u-we-range", "Read a range test", [
        ("The result", r"Rates from $0.0001$ to $1$. Until $0.002$, nothing happens (loss $2.9$). At $0.01$, it's falling. Steepest at $0.03$. Lowest at $0.15$. At $0.4$, it explodes."),
        ("The place of the lowest loss isn't the answer", r"At $0.15$, the loss is low because of the steps *before*. The place is already on the edge."),
        ("Steepest place", r"$0.03$: a sensible highest rate with momentum."),
        ("A third to a tenth of 0.15", r"$0.05$ to $0.015$. Both rules point to the same area ✓."),
        ("Confirm", r"Three short runs with $0.015$, $0.03$ and $0.06$, *each with its own complete schedule*.")],
        "The test narrows a range with a factor of 10,000 down to one with a factor of 4. In one minute."),
    quick("u-qc-steps", "You have 6,000 examples, batches of 50, and 20 epochs. How many steps does the whole schedule have?", "2400", r"$120 \cdot 20$."),
    callout("u-width", "key-idea", "Part 5: How wide is the river?", r"""
Apart from *one over root* and *plateau*, every schedule needs to know **how many steps there will be**. So:

- **Decide on the length first**, then plan the schedule.
- **Don't simply cut it off.** A run that was planned for 100 epochs and stopped after 30 has never landed.
- **Don't simply extend it either.** If the rate is already at 0, more steps bring nothing. And if you raise it again, the loss rises first.
- **Comparing two runs of different lengths?** Each needs its own schedule.
- **Early stopping (C2.5) and cosine don't go together well:** the best validation often only comes at the very end, when the rate is small."""),
    worked("u-we-budget", "From the boss's sentence to a schedule", [
        ("The sentence", r"*\"You have the computer for 10 hours.\"*"),
        ("Measure the speed", r"100 steps take 18 seconds, so $0.18$ seconds per step. The examination after each epoch: 2 minutes."),
        ("Steps per epoch", r"200,000 examples, batches of 128: 1,563."),
        ("Time per epoch", r"$1563 \cdot 0.18 = 281$ seconds, plus 120 for the examination: about $6.7$ minutes."),
        ("How many epochs?", r"600 minutes, minus 1 hour of reserve: $\frac{540}{6.7} \approx 80$."),
        ("The schedule", r"$80 \cdot 1563 = 125{,}040$ steps, with a warmup of 2% (2,500)."),
        ("And now go back once more", r"Nearly a third of the time goes into examinations. Every second epoch is enough. Then you have 95 epochs instead of 80, for free.")],
        "Measure, calculate, plan, and only then start. A run that's killed after 10 hours at 85% of its cosine has never landed."),
    compare("u-table-cut", "The same rate, the same network: what does stopping early cost?", ["Plan", "Training loss at the end"], CUT),
    worked("u-we-cut", "The three rows", [
        ("Row 1 and row 2", "Both have trained for 4 epochs, so exactly the same amount of work. The one that was planned for it is clearly better."),
        ("Why?", r"Row 2 stops when the cosine is at $\frac12(1 + \cos\frac\pi3) = 75\%$. In the middle of the river, with the engine running."),
        ("Row 3", "With three times the work, it's ten times better again. So a long journey pays off, but only if you really go to the end."),
        ("What you can learn for short tests", "If you try something out with a tenth of the time, give the short run a *complete* short schedule. Otherwise you're comparing landings with crash landings.")],
        "'I'll just stop it a little earlier' is one of the most expensive sentences in training."),
    pitfall("u-pitfall-epoch", "I call `scheduler.step()` at the end of each epoch, as in the tutorial.", "That depends on what you've told the schedule. If it was created with T = number of all the *steps*, it has to be called after each *step*. Otherwise, after 10 epochs, it's only at step 10 of 4,000: the rate is still in the warmup, and nobody tells you. So print the rate once per epoch, and draw the curve before you start."),
    compare("u-table-which", "Which one when?", ["Situation", "A good choice"], [
        ["The length is fixed, nothing special", "Warmup 5% + cosine or linear to 0"], ["Fine-tuning a finished network", "Very small highest rate, short warmup, linear to 0"], ["The length is unknown", "One over root, or plateau"],
        ["The network runs for months and always gets new data", "A small constant rate"], ["Image networks with SGD, if you want to reproduce an old paper", "In steps, exactly as described there"], ["Several models for an average", "Cosine with restarts: one model per landing"]]),
    callout("u-pytorch", "note", "In PyTorch", r"""
- `schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)`
- `OneCycleLR(optimizer, max_lr=0.01, total_steps=steps)`: warmup included.
- `ReduceLROnPlateau(optimizer, factor=0.5, patience=5)`: here, `schedule.step(loss)` needs the validation loss.
- `LambdaLR(optimizer, lambda t: ...)`: your own function. It gives a *factor* for the rate, and not the rate itself.

**The order:** first `optimizer.step()`, then `schedule.step()`. The other way round, the first rate is skipped, and PyTorch warns you.

`schedule.get_last_lr()` tells you the current rate. Write it into your log, next to the loss. And `schedule.state_dict()` belongs in every saved state (C2.3)."""),
    callout("u-groups", "note", "Different rates for different layers", r"""
When fine-tuning (C3.2), the front layers already know a lot, and the last one knows nothing. So give them different highest rates, for example: last layer $0.001$, and each block before it half as much as the one behind it. The schedule then multiplies all of them by *the same* factor.

And remember (C2.3): with AdamW, the decay per step is $\alpha\lambda$. If the rate falls, the decay falls with it. At the end, hardly anything is pulled any more."""),
    counter("u-counter", "A staircase isn't a proof",
            "After the rate was divided by 10, the loss suddenly fell. So the rate was too high before, and I should have divided it from the beginning.",
            "The sudden fall only shows that the trembling has become smaller. The position in the landscape was good BEFORE, and only hidden by the noise. If you'd started with the small rate, you would hardly have travelled, and you'd have landed in the nearest hollow. The high rate has done the work, and the low one makes it visible. That's why people who reduce the rate too early often get a loss that looks good at once, and a worse result at the end."),
    deeper("u-deeper", "Restarts, one cycle, and training without a plan", r"""
**Cosine with restarts.** Jump back up to the highest rate after each landing, often with longer and longer cycles (*SGDR*). After each landing, you have a finished network, and you can average the predictions of several (B4.5). The jump upwards often leads into a different valley.

**One cycle.** Warmup for a third of the time, to a rate that would be too high for a constant run, and then down far below the starting value, with the momentum doing the opposite. For some networks, this saves a large part of the training time (*super-convergence*).

**Batch instead of rate.** The noise depends on $\frac{\alpha}{B}$. So instead of dividing the rate by 5, you can also multiply the batch by 5. The curve is nearly the same, but there are fewer steps, and they can be spread over many machines.

**Without a plan.** If you average the weights instead of lowering the rate (A6.3), you get a good network *at every moment*. Schedule-free methods do this inside the optimizer. They're useful if you don't know when you'll have to stop.

**Why does a high rate help at the beginning?** Partly because it travels further. But it also avoids narrow valleys: in a valley with the curvature $\lambda$, you can only stay if $\alpha < \frac2\lambda$. A high rate therefore filters out the narrowest ones. Whether wide valleys generalise better is a subject of research, and the question is less settled than many blog posts claim."""),
    summary(["A constant rate trembles around the minimum, with a distance proportional to the root of the rate.", "Travel with a high rate, land with a low one. A schedule only brings something if the highest rate is high.", "Linear, cosine and steps differ little. Falling or not falling is what counts.", "A short warmup protects the start: steep landscape, empty notebooks, large batches.",
             "Decide on the number of steps first. A schedule that's cut off has never landed.", "Draw the curve before you start, and print the rate while it's running."],
            [r"\text{noise floor} \approx \frac\alpha2", r"\frac{\alpha_0}{2}\left(1 + \cos\frac{\pi t}{T}\right)"]),
]

REINFORCE = ([
    trace_block("r-trace", "Warmup and linear: three places", TRACE, ["Highest rate 0.1, 110 steps, 10 of them warmup.", "In the middle of the warmup.", "5 of 10 steps: half the highest rate.", "Later.", "50 of the 100 steps after the warmup.", "Half-way down.", "The last step.", "All 100 steps are over.", "Landed."], [(2, "early"), (5, "middle"), (8, "late")]),
    runnable("r-code-floor", "500 boats, five ferrymen", CODE_FLOOR),
    runnable("r-code-range", "A range test on real digits", CODE_RANGE, ("numpy", "scikit-learn")),
    runnable("r-code-work", "The way you'd do it at work: look at the curve before you start", CODE_WORK, ()),
    spot("Find the flaw", [r"A training with 40,000 examples, batches of 100, and 5 epochs has 2,000 steps.", r"The schedule is a cosine from $0.01$ to $0$ with $T = 2000$.", r"The program calls the schedule once at the end of each epoch.", r"Afterwards, the rate is 0, and the network has landed."], 2,
         r"The schedule counts *steps*, but it's called only 5 times altogether. At the end, it's at step 5 of 2,000, and the rate is still $0.01$. So the network has been trained with a practically constant rate. Either call it after each step, or set $T = 5$."),
    matching("Which curve is it?", [("Half the highest rate exactly in the middle, flat at both ends", "cosine"), ("The same amount less in each step", "linear"), ("The same share less in each step", "exponential"), ("Waits until the validation no longer improves", "plateau"), ("Rises at first", "warmup")],
             "The first three are planned beforehand. The plateau reacts to what happens."),
    cards([("Why should the rate fall?", "So that the trembling gets smaller. The distance from the minimum is proportional to the root of the rate."), ("Why not start with the small one straight away?", "Because you'd hardly get anywhere."), ("Three reasons for a warmup?", "Steep start, empty optimizer memory, large rates for large batches."), ("What do you need to know for a cosine?", "The number of all the steps."),
           ("What's wrong with simply stopping a run earlier?", "The rate is still high: it hasn't landed."), ("The most frequent mistake in code?", "Calling the schedule per epoch, although it counts steps."), ("Which rate do you take from a range test?", "The one where the loss falls most steeply, or a third to a tenth of the lowest place.")]),
    explain("In 3–5 sentences, explain to a friend why the learning rate should be high at first and low at the end.", "Each batch gives only a noisy slope, so the weights tremble around the best place. How strongly depends on the learning rate: with a high rate, they stay far away from the minimum, however long you train. With a low rate, they get very close, but it takes ages to get there. So you take large steps at the beginning in order to travel, and then smaller and smaller ones in order to land. For this, you have to know beforehand how many steps there will be.",
            ["The slopes are noisy, so the weights tremble", "High rate: fast, but it stays far away", "Low rate: close, but slow", "So first travel, then land, with a plan for the number of steps"]),
], practices([
    ("calculator", r"A training has 32,000 examples, batches of 64, and 8 epochs. The highest rate is $0.004$. Warmup: 5% of the steps, then cosine to 0. (a) How many steps are there, and how many of them are warmup? (b) Which rate is used in step 99 (counting starts at 0)? (c) In which step is the rate back at exactly half? (d) Now the batch is doubled, and the number of epochs stays the same. What do you have to change in the plan? Calculate the new values, for Adam.",
     r"""**(a)** $\frac{32{,}000}{64} = 500$ steps per epoch, so 4,000 altogether. Warmup: 200.

**(b)** $0.004 \cdot \frac{100}{200} = 0.002$.

**(c)** The cosine is at half when its progress is $\frac12$: $200 + \frac{3800}{2} = 2100$.

**(d)** Only 250 steps per epoch, so 2,000 altogether, and 100 of them warmup. If you forget this, the cosine is cut off in the middle: the last rate would be $0.002$ and not 0!

The highest rate: for Adam by the root rule, $0.004 \cdot \sqrt2 \approx 0.0057$. (For SGD, double it.)

So whoever writes the numbers of steps *directly* into the program has to change three things. Whoever writes down epochs and shares ("5% warmup") has to change one."""),
    ("help", "A colleague compares two networks. Network A: 20 epochs, cosine from 0.1 to 0 over 20 epochs. Result: 91.2%. Network B is larger, and he was short of time, so he stopped the same training after 12 epochs: 89.5%. His conclusion: *\"The larger network is worse.\"* What do you say? Which single additional run would you ask him for, if there's only time for one?",
     r"""**The comparison isn't fair, and it's B that's at a disadvantage.** After 12 of 20 epochs, the cosine is at $\frac12(1 + \cos(0.6\pi)) = 35\%$ of the highest rate. B is still travelling. At this moment, a large part of its error is just trembling. In the last 8 epochs, networks often gain several percentage points.

**What you can read from the existing data, for free:** how good was *A* after 12 epochs? If A was at 86% then, B with 89.5% is clearly *ahead* at the same point. This comparison is fair as far as the schedule is concerned (both at the same place of the same curve). It's the first thing I'd look at, because it doesn't cost anything.

**The one additional run:** B with a *complete* cosine over 12 epochs. Then the sentence would be: *"With 60% of the epochs, B reaches ..."* Or, if the time allows, B over 20 epochs.

**What else has to be asked:** is a step of B more expensive? If B needs 1.7 times the time per epoch, then 12 epochs of B cost about as much as 20 of A. That's presumably what he meant by *"short of time"*. Then the right question is: *what's the best network for the same **computing time**?* And for this, B with a complete schedule over 12 epochs is exactly the right run.

**And the difference of 1.7 points:** is it larger than the difference between two random starts? One run each isn't much evidence.

**The general rule:** first the budget, then the schedule, and then the comparison."""),
    ("help", "You're training with `ReduceLROnPlateau`: if the validation loss doesn't improve for 3 epochs, the rate is divided by 10. Your curve: the loss falls for 10 epochs, then wobbles. The rate is divided by 10 in epoch 14, 18 and 22. From epoch 22 on, the loss no longer changes at all. A friend with the same network and a cosine gets a better result. What has gone wrong, and how would you set the plateau method better? When is it better than the cosine?",
     r"""**What's gone wrong:** in three blows, the rate has fallen to a *thousandth*. From epoch 22 on, the network practically stands still. That's not "finished", that's frozen.

**Why so quickly?** Look at the distances: 14, 18, 22. Exactly 4 epochs each time. So after each reduction, the method immediately started counting again, and found "no improvement" again. Two reasons are likely:
1. The validation loss is *noisy*. By chance, there was once a very good value, and since then, nothing has beaten this record by enough, although the average goes on getting better.
2. After the reduction, the network moves more slowly. Three epochs are then too few to show any progress.

**Better settings:**
- divide by 2 or 3, and not by 10
- more patience (5 to 10), and a pause after each reduction (`cooldown`)
- smooth the validation loss, or use more data for it
- a lowest rate (`min_lr`), for example a hundredth of the highest one
- and look at the record: must the improvement be at least a certain amount? (`threshold`)

**When is the plateau better than the cosine?** If you don't know beforehand how long it'll take: new data, a new network, no experience. Or if the training is to run until nothing improves any more. The price: it needs validation data, it's sensitive to their noise, and two runs can have completely different schedules. This makes comparisons difficult.

**What many people do:** run once with the plateau method, see from it how long the training takes, and then plan all the following ones with a cosine of this length."""),
    ("help", "**An open problem. There's no recipe this time.** A weather service trains a network on 30 years of data. Such a training takes 6 days on rented computers. They're cheaper if they may be taken away at any time: on average, this happens once a day, and it's then 1 to 5 hours until there's a new one. The price also varies, so sometimes the boss calls after 4 days and says: *\"Stop now.\"* Plan the schedule, the saving, and the comparison of experiments. What do you do so that even after 4 days, a usable network is there?",
     r"""There isn't only one right answer. A good one contains these thoughts:

**1. Separate two things:** interruptions (annoying, but nothing is lost if you save) and *"Stop now"* (changes the width of the river while you're on it).

**2. Interruptions.** Save every 20 to 30 minutes: weights, $m$, $v$, $t$, the *step number of the schedule*, the position in the data, the state of the dice. Keep the last three files, in case the computer disappears in the middle of writing. The schedule counts **steps**, and not hours or dates: otherwise, the rate would fall during the pause. Test: interrupt on purpose, and compare the curves. They have to be the same.

After an interruption, don't start a new warmup if the optimizer's memory is there. If it's been lost: a short one.

**3. "Stop now" after 4 of 6 days.** With a cosine over 6 days, the rate would still be at 25% of the highest. Three ways out:

- *Landing on demand:* train with a constant (or slowly falling) rate, and have a landing of half a day ready that can be started at any time: linear to 0. If the boss calls, you ask for 12 hours. That's my favourite. It costs hardly any quality, and you never have to know the width of the river exactly.
- *A sliding average of the weights* (A6.3), all the time. Then there's a usable network at every moment, a little worse than after a real landing, but without any delay.
- *Cycles:* land after 1, 2 and 4 days (cosine with restarts). There's always the network of the last landing.

I'd combine the first two: the average as an insurance, and the landing as the normal case.

**4. Comparing experiments.** You can't try out much at 6 days per run. So: 5% of the data or of the time, *with its own complete schedule*, and check once whether the order in the small experiment is the same as in the large one. Two or three decisions at most are made on the large scale.

**5. The data.** 30 years in the order of time? Then the last steps (with a small rate) would see only the last years. For weather, that could even be desired, because the climate is changing. But it has to be a *decision*, and not an accident. Otherwise, shuffle across all years. And for the test, always the most recent, complete years.

**6. Is the cheap computer really cheaper?** Once a day 1 to 5 hours of waiting, plus the lost half-hour: 6 days turn into 7. If it costs a third, it's worth it. Do the calculation, and show it to the boss. Then he can decide *beforehand* whether it's 4 days or 6. That would be the best solution of all."""),
]))
assert near(0.5 * (1 + math.cos(0.6 * math.pi)), 0.345, 0.001) and near(0.5 * (1 + math.cos(math.pi * 4 / 6)), 0.25) and near(0.5 * (1 + math.cos(math.pi / 3)), 0.75)

PRACTICE = (maths([
    (r"Linear from $0.08$ to $0$ over 1,000 steps. Which rate is used in step 250?", "0.06", 0.0001, r"$0.08 \cdot 0.75$"),
    (r"Cosine from $0.08$ to $0$ over 1,000 steps. Which rate is used in step 500?", "0.04", 0.0001, "Exactly half-way: half the rate."),
    (r"And in step 750? (4 decimals)", "0.0117", 0.0001, r"$0.04(1 + \cos\frac{3\pi}{4}) = 0.04 \cdot 0.2929$"),
    (r"Warmup over 400 steps to $0.01$, counted from step 0: $\alpha = 0.01 \cdot \frac{t + 1}{400}$. Which rate is used in step 99?", "0.0025", 0.00001, r"$0.01 \cdot \frac{100}{400}$"),
    (r"Exponential with $\gamma = 0.9$ per epoch. After how many epochs is the rate below a tenth for the first time?", "22", 0.001, r"$0.9^{21} = 0.109$, $\; 0.9^{22} = 0.098$"),
    (r"On $f = \frac12x^2$ with noise of variance 1, the rate is $0.02$. Which variance does $x$ have after a long time? (4 decimals)", "0.0101", 0.0001, r"$\frac{0.02}{1.98}$"),
    (r"You want to get 4 times closer to the minimum. By which factor does the rate have to become smaller?", "16", 0.01, "The distance grows with the root of the rate."),
    (r"48,000 examples, batches of 96, 6 epochs, 10% warmup. How many warmup steps are there?", "300", 0.001, r"$500 \cdot 6 = 3000$"),
    (r"A range test goes from $10^{-5}$ to $1$ in 101 steps. By which factor is the rate multiplied each time? (3 decimals)", "1.122", 0.001, r"$(10^5)^{1/100}$"),
]), coding([
    ("Write `cosine_restarts(step, first, grow, peak)`: cosine from `peak` to 0 in `first` steps, then it jumps back up. Each round is `grow` times as long as the one before. Round to 5 decimals.",
     "import math\n\ndef cosine_restarts(step, first, grow, peak):\n    # TODO\n    pass\n\nprint([cosine_restarts(s, 10, 2, 0.1) for s in (0, 5, 10, 20)])",
     "import math\n\ndef cosine_restarts(step, first, grow, peak):\n    length = first\n    while step >= length:\n        step -= length\n        length *= grow\n    return round(peak / 2 * (1 + math.cos(math.pi * step / length)), 5)\n\nprint([cosine_restarts(s, 10, 2, 0.1) for s in (0, 5, 10, 20)])",
     "assert cosine_restarts(0, 10, 2, 0.1) is not None, 'nothing is returned yet'\nassert cosine_restarts(5, 10, 2, 0.1) == 0.05\nassert cosine_restarts(10, 10, 2, 0.1) == 0.1, 'step 10 is the beginning of the second round'\nassert cosine_restarts(20, 10, 2, 0.1) == 0.05, 'the second round has 20 steps'\nassert cosine_restarts(30, 10, 2, 0.1) == 0.1 and cosine_restarts(25, 10, 1, 1) == 0.5",
     ["Subtract complete rounds until the step lies within one.", "The length of the round grows each time."]),
    ("Write `plateau(losses, rate, factor, patience)`: go through the validation losses. If there's been no new best value for *more than* `patience` epochs in a row, the rate is multiplied by `factor`, and the waiting starts again. Return the list of the rates after each epoch.",
     "def plateau(losses, rate, factor, patience):\n    # TODO\n    pass\n\nprint(plateau([5, 4, 4, 4, 4, 3], 1.0, 0.5, 2))",
     "def plateau(losses, rate, factor, patience):\n    best, waiting, rates = float('inf'), 0, []\n    for loss in losses:\n        if loss < best:\n            best, waiting = loss, 0\n        else:\n            waiting += 1\n            if waiting > patience:\n                rate, waiting = rate * factor, 0\n        rates.append(rate)\n    return rates\n\nprint(plateau([5, 4, 4, 4, 4, 3], 1.0, 0.5, 2))",
     "assert plateau([5, 4, 4, 4, 4, 3], 1.0, 0.5, 2) is not None, 'nothing is returned yet'\nassert plateau([5, 4, 4, 4, 4, 3], 1.0, 0.5, 2) == [1.0, 1.0, 1.0, 1.0, 0.5, 0.5]\nassert plateau([3, 2, 1], 1.0, 0.1, 0) == [1.0, 1.0, 1.0]\nassert plateau([1, 1, 1, 1], 8.0, 0.5, 0) == [8.0, 4.0, 2.0, 1.0]\nassert plateau([5, 6, 4, 6, 6], 1.0, 0.5, 1) == [1.0, 1.0, 1.0, 1.0, 0.5], 'a new best value sets the waiting back to 0'",
     ["Three variables: the best value, the waiting time, the rate.", "An equal value isn't an improvement."]),
    ("Write `steepest(rates, losses)`: a range test is given (the losses are already smoothed). Return the rate at which the loss falls most steeply, *measured per factor in the rate*: the drop divided by the difference of the logarithms. The drop from place `i` to `i + 1` belongs to `rates[i]`.",
     "import math\n\ndef steepest(rates, losses):\n    # TODO\n    pass\n\nprint(steepest([0.001, 0.01, 0.1, 1], [3.0, 2.8, 1.0, 9.0]))",
     "import math\n\ndef steepest(rates, losses):\n    falls = [(losses[i] - losses[i + 1]) / (math.log(rates[i + 1]) - math.log(rates[i])) for i in range(len(rates) - 1)]\n    return rates[falls.index(max(falls))]\n\nprint(steepest([0.001, 0.01, 0.1, 1], [3.0, 2.8, 1.0, 9.0]))",
     "assert steepest([0.001, 0.01, 0.1, 1], [3.0, 2.8, 1.0, 9.0]) is not None, 'nothing is returned yet'\nassert steepest([0.001, 0.01, 0.1, 1], [3.0, 2.8, 1.0, 9.0]) == 0.01\nassert steepest([0.01, 0.1, 0.11], [3.0, 2.0, 1.5]) == 0.1, 'divide by the distance on the logarithmic axis'",
     ["For each pair of neighbours: drop divided by the difference of `math.log`.", "Then the place of the largest value."]),
]), concepts([
    ("The loss curve wobbles at 0.3 for a long time. Then the rate is divided by 10, and the loss falls to 0.1 at once. What was the 0.3 mostly made of?", ["A bug in the data", "Trembling: the weights were near a good place, and the steps too long to get closer", "Learning by heart", "Dead neurons"], 1, "The sudden fall shows that the place was already good. Only the noise floor of the high rate hid it."),
    ("Why does a cosine without a higher starting rate often bring nothing?", ["Because the cosine is hard to calculate", "Because it only works with Adam", "If the rate is already small, falling only costs distance. The gain comes from being allowed to start higher", "Because it needs a warmup"], 2, "Look at the first column of the table: with 0.03, the constant rate is the best one."),
    ("A run explodes in step 30. With a warmup over 500 steps, it runs. What was the reason?", ["The steep start, or Adam's empty memory", "Too little data", "The highest rate is much too high", "The cosine was too short"], 0, "If the highest rate were generally too high, it would explode later, too."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "For which of these schedules do you have to know the number of steps beforehand? Select all.", [0, 1], "Plateau reacts to the validation, and one over root simply goes on falling.", {"options": ["Cosine", "Linear to 0", "Plateau", "One over root of t", "A constant rate"]}),
    ("numerical", "Numerical", r"Cosine from $0.4$ to $0$. Which rate is used after three quarters of the time? (2 decimals)", "0.06", r"$0.2(1 - 0.707) = 0.059$.", {"tolerance": 0.003}),
    ("true-false", "Theory", "With a constant learning rate, SGD gets arbitrarily close to the minimum if you only train for long enough.", 1, "False: it trembles around it, at a distance that depends on the rate.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", "10,000 examples, batches of 40, 12 epochs. How many steps does the schedule have?", "3000", r"$250 \cdot 12$.", {"tolerance": 0.001}),
    ("mcq", "Practical", "You want to try out quickly whether an idea is worth it, with a tenth of the epochs. What do you do with the cosine?", 2, "Otherwise the short run never lands, and you compare a landing with a crash landing.", {"options": ["Use the first tenth of the long cosine", "Use a constant rate", "Plan a complete cosine of a tenth of the length", "Start with a tenth of the rate"]}),
    ("numerical", "Numerical", r"Warmup from 0 to $0.006$ over 300 steps. Which rate is used after 50 steps?", "0.001", r"$0.006 \cdot \frac{50}{300}$.", {"tolerance": 0.00003}),
    ("debugging", "Coding", "The network is trained for 10 epochs, but the rate hardly changes. What's wrong?", 3, "T counts steps, but the schedule is only called once per epoch.", {"code": "schedule = Cosine(optimizer, T=10 * len(batches))\nfor epoch in range(10):\n    for X, y in batches:\n        train_step(X, y)\n    schedule.step()", "options": ["T has to be 10 times as large", "The cosine doesn't work with batches", "schedule.step() has to come before the loop", "schedule.step() belongs into the inner loop"]}),
    ("interpretation", "Practical", "A range test: the loss starts falling at 0.001, falls most steeply at 0.02, is lowest at 0.1, and explodes at 0.3. Which highest rate do you try first?", 1, "The steepest place. The lowest one is already close to the edge.", {"options": ["0.001", "0.02", "0.1", "0.3"]}),
    ("ordering", "Practical", "Bring the planning of a training into a sensible order.", [2, 0, 3, 1], "First the budget. Everything else depends on it.", {"items": ["Find the highest rate with a range test", "Train, and print the rate now and then", "Decide on the number of epochs, and so of steps", "Set up warmup and cosine, and look at the curve"]}),
    ("interview", "Intuition", "An interviewer asks: *\"Why do we use warmup and cosine decay? What would happen without them?\"* Write your answer, then tick the points you covered.",
     ["Decay: with a constant rate, gradient noise keeps the weights at a distance that depends on the rate", "High rate for travelling, low rate for landing; the decay allows a higher peak rate", "Warmup: high curvature at initialization, unreliable second-moment estimates in Adam, large-batch training", "The schedule depends on the total number of steps, so truncated or extended runs aren't comparable", "How to choose the peak: range test, then short runs with complete schedules"], "An example from your own experience, for instance a schedule that was called per epoch by mistake, is worth a lot here.", {}),
])

STARTER = '''import math

import numpy as np


def warmup_cosine(step, total, peak, warmup, low=0.0):
    # TODO: steps 0 .. warmup - 1: peak * (step + 1) / warmup.  Then a cosine from peak (at step = warmup) to low (at step = total)
    # After the end (step >= total): low. warmup may also be 0
    pass


def restarts(step, first, grow, peak, low=0.0):
    # TODO: cosine with restarts. The first round has `first` steps, and each following one is `grow` times as long
    pass


class Plateau:
    def __init__(self, rate, factor=0.1, patience=3, margin=0.001, lowest=1e-6):
        self.rate, self.factor, self.patience, self.margin, self.lowest = rate, factor, patience, margin, lowest
        # TODO: what else does it have to remember?

    def update(self, loss):
        # TODO: an improvement is a loss that's smaller than (best - margin).
        # After MORE than `patience` updates in a row without one: rate * factor (but never below lowest), and wait anew
        # Return the current rate
        pass


def range_test(step_with, low, high, n):
    # step_with(rate) takes ONE training step with this rate, and returns the loss.
    # TODO: n rates from low to high, always multiplied by the same factor. Stop as soon as the loss is nan, inf,
    # or more than 4 times the best one so far (this last rate isn't included any more). Return (rates, losses)
    pass


def suggest(rates, losses, width=5, part=3):
    # TODO: smooth the losses (mean of the last `width` values, fewer at the beginning).
    # Find the rate at which the smoothed loss is lowest, and return this rate divided by `part`
    pass


# ---- the demo ----
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
X = (X - X.mean()) / X.std()
_r = np.random.default_rng(7)
WRONG = 0.2                                                   # as in real life: some of the training labels are wrong
known = np.where(_r.random(1200) < WRONG, _r.integers(0, 10, 1200), y[:1200])


class Network:
    """Two layers, momentum 0.9. step(rate) takes one step, and returns the loss before it."""
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.W = [(2 / a) ** 0.5 * self.rng.normal(size=(a, b)) for a, b in ((64, 64), (64, 10))]
        self.V = [np.zeros_like(w) for w in self.W]

    def step(self, rate):
        j = self.rng.integers(0, 1200, 64)
        H = np.maximum(0, X[j] @ self.W[0])
        S = H @ self.W[1]
        P = np.exp(np.clip(S - S.max(axis=1, keepdims=True), -500, 0))
        P /= P.sum(axis=1, keepdims=True)
        D = (P - np.eye(10)[known[j]]) / 64
        G = [X[j].T @ ((D @ self.W[1].T) * (H > 0)), H.T @ D]
        self.V = [0.9 * v + g for v, g in zip(self.V, G)]
        self.W = [w - rate * v for w, v in zip(self.W, self.V)]
        return float(-np.log(P[np.arange(64), known[j]] + 1e-12).mean())

    def right(self):
        return float(((np.maximum(0, X[1200:] @ self.W[0]) @ self.W[1]).argmax(axis=1) == y[1200:]).mean())

    def loss(self):
        S = np.maximum(0, X[:1200] @ self.W[0]) @ self.W[1]
        S = S - S.max(axis=1, keepdims=True)
        return float((np.log(np.exp(S).sum(axis=1)) - S[np.arange(1200), known]).mean())


if warmup_cosine(0, 10, 1, 2) is not None and range_test(lambda r: 1.0, 0.1, 1, 3) is not None and suggest([1, 2, 3], [3, 2, 1]) is not None:
    rates, losses = range_test(Network().step, 0.0001, 2, 120)
    peak = suggest(rates, losses)
    print(f"range test: stopped at {rates[-1]:.2f}, suggestion {peak:.3f}")
    print("highest rate      constant                 warmup + cosine")
    for factor in (0.1, 1, 2, 4):
        cells = []
        for plan in (lambda t: peak * factor, lambda t: warmup_cosine(t, 400, peak * factor, 20)):
            net = Network(1)
            for t in range(400):
                net.step(plan(t))
            cells.append(f"loss {net.loss():.4f}, right {net.right():.0%}")
        print(f"{factor:>4} x suggestion  " + "    ".join(cells))
'''
M1 = """import math
assert warmup_cosine(0, 110, 0.1, 10) is not None, 'warmup_cosine returns nothing yet'
assert abs(warmup_cosine(0, 110, 0.1, 10) - 0.01) < 1e-12 and abs(warmup_cosine(9, 110, 0.1, 10) - 0.1) < 1e-12
assert abs(warmup_cosine(10, 110, 0.1, 10) - 0.1) < 1e-12 and abs(warmup_cosine(60, 110, 0.1, 10) - 0.05) < 1e-12
assert abs(warmup_cosine(110, 110, 0.1, 10)) < 1e-12 and warmup_cosine(500, 110, 0.1, 10, 0.02) == 0.02, 'after the end, the rate stays at low'
assert abs(warmup_cosine(50, 100, 0.1, 0, 0.02) - 0.06) < 1e-12, 'without a warmup, half-way between peak and low'
assert restarts(0, 10, 2, 0.1) is not None, 'restarts returns nothing yet'
for _s, _v in ((0, 0.1), (5, 0.05), (10, 0.1), (20, 0.05), (30, 0.1), (50, 0.05)):
    assert abs(restarts(_s, 10, 2, 0.1) - _v) < 1e-12, f'restarts is wrong in step {_s}: rounds of 10, 20, 40 steps'
assert abs(restarts(7, 4, 1, 1.0, 0.5) - (0.5 + 0.25 * (1 + math.cos(math.pi * 0.75)))) < 1e-12"""
M2 = """_p = Plateau(1.0, factor=0.5, patience=2, margin=0.0)
assert _p.update(5) is not None, 'update returns nothing yet'
assert [_p.update(v) for v in (4, 4, 4, 4, 3)] == [1.0, 1.0, 1.0, 0.5, 0.5]
_p = Plateau(1.0, factor=0.1, patience=0, margin=0.1, lowest=0.05)
assert [round(_p.update(v), 6) for v in (1.0, 0.95, 0.94, 0.5)] == [1.0, 0.1, 0.05, 0.05], 'an improvement has to be larger than the margin, and the rate never falls below lowest'
_p = Plateau(8.0, factor=0.5, patience=1, margin=0)
assert [_p.update(v) for v in (1, 1, 1, 1, 1)] == [8.0, 8.0, 4.0, 4.0, 2.0], 'after a reduction, the waiting starts again'"""
M3 = """import numpy as np
_seen = []
def _f(r):
    _seen.append(r)
    return 3.0 if r < 0.01 else 1.0 if r < 0.5 else float('nan')
_r = range_test(_f, 0.0001, 1, 5)
assert _r is not None, 'range_test returns nothing yet'
assert np.allclose(_seen, [0.0001, 0.001, 0.01, 0.1, 1]), 'always the same factor, from low to high'
assert np.allclose(_r[0], [0.0001, 0.001, 0.01, 0.1]) and list(_r[1]) == [3.0, 3.0, 1.0, 1.0], 'nan: stop, and leave this one out'
_it = iter([2.0, 1.0, 3.9, 4.1, 0.1])
assert len(range_test(lambda r: next(_it), 1, 2, 5)[0]) == 3, 'stop at more than 4 times the best loss so far'
assert suggest([1, 2, 3, 4], [5, 4, 1, 2], width=1, part=1) == 3, 'the rate with the lowest loss'
assert suggest([1, 2, 3, 4], [5, 4, 1, 2], width=1) == 1.0, 'divided by part'
assert suggest([1, 2, 3, 4, 5, 6], [9, 1, 8, 4, 3, 4], width=2, part=1) == 5, 'a single lucky value must not win: smooth first'
assert suggest([2, 4, 6], [3, 3, 0], width=5, part=2) == 3.0, 'at the beginning, there are fewer values to average'"""

write_chapter(MODULE, "td-lr-schedules", SLUG, "Learning Rate Schedules", [
    ("learning rate schedule", "A plan for how the learning rate changes during the training."),
    ("cosine schedule", "The rate falls like half a cosine wave: slowly at first, quickly in the middle, slowly at the end.", r"\frac{\alpha_0}{2}\left(1 + \cos\frac{\pi t}{T}\right)"),
    ("warmup", "A short time at the beginning in which the learning rate rises from nearly 0 to its highest value."),
    ("plateau", "A time in which the validation loss no longer improves. Some schedules then lower the rate."),
    ("noise floor", "How close SGD gets to the minimum with a constant rate. It depends on the rate and the noise.", r"\approx \frac\alpha2"),
    ("range test", "A short run with a growing rate, in order to find the highest usable one."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, """
**Plan a whole journey.** In the end, your program finds the highest rate by itself, plans the curve, and lands.

1. `warmup_cosine` and `restarts`: two plans, with a lowest rate and everything that happens at the edges.
2. `Plateau`: a schedule that doesn't plan, but watches.
3. `range_test` and `suggest`: how high may the rate be?

In the demo, 20% of the training labels are wrong, as it often happens in real life. Read the output: don't only look at the loss, but also at how many *new* digits are right. For which highest rates does the plan bring something, and for which does it only cost distance? Then change the 400 steps to 100, once with a new plan, and once by simply cutting it off.""", STARTER, [
    ("Two plans", "Warmup, cosine, and restarts.", M1), ("The watchful one", "Lower the rate when nothing improves any more.", M2), ("How high?", "Find the highest rate with one short run.", M3)]))
