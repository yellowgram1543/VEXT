"""
Generates C2.6 "Batch Normalization" (topics as in Goodfellow Ch. 8.7.1 and Géron Ch. 11, in our own words).

Run from the repo root (needs torch and scikit-learn for the measured tables):
    python3 scripts/content/training-deep-nets/c2_6_batchnorm.py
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
import torch.nn as nn  # noqa: E402

MODULE, SLUG = "training-deep-nets", "06-batch-normalization"
data = lab.digits()
pct = lambda v: f"{100 * v:.0f}%"
BN = nn.BatchNorm1d

RATES = []
for name, make in (("2 layers", lambda: lab.mlp()), ("2 layers, with batch norm", lambda: lab.mlp(norm=BN)), ("10 layers", lambda: lab.mlp(depth=10)), ("10 layers, with batch norm", lambda: lab.mlp(depth=10, norm=BN)), ("10 layers, bad start", lambda: lab.mlp(depth=10, start=None)), ("10 layers, bad start, with batch norm", lambda: lab.mlp(depth=10, start=None, norm=BN))):
    RATES.append([name] + [pct(lab.race(make, lab.MOMENTUM, data, 5, (lr,))[2][-1]) for lr in (0.01, 0.03, 0.1, 0.3)])
print("rates", *RATES, sep="\n")

SMALL = []
for B in (2, 4, 8, 32, 128):
    row = [str(B)]
    for norm in (None, BN):
        A = []
        for s in range(3):
            torch.manual_seed(s)
            net = lab.mlp(norm=norm)
            A.append(lab.run(net, torch.optim.SGD(net.parameters(), lr=0.05 * B / 32, momentum=0.9), data, 3, batch=B, seed=s)[1][-1])
        row.append(pct(np.mean(A)))
    SMALL.append(row)
print("small", *SMALL, sep="\n")

# by hand
z = np.array([1.0, 3, 5, 7])
assert z.mean() == 4 and z.var() == 5 and np.allclose((z - 4) / 5 ** 0.5, [-1.342, -0.447, 0.447, 1.342], atol=0.001)
assert near(400 - 200 * 1.0 * 0, 400) and near(math.sqrt(2 / 3), 0.816, 0.001) and near(163.3 / 0.8165, 200, 0.1)
assert near(2 * 1.342 + 10, 12.68, 0.005) and near(0.9 ** 22, 0.0985, 0.0001) and near(0.9 * 0 + 0.1 * 4, 0.4)
zh, rt = (z - 4) / 5 ** 0.5, 5 ** 0.5
d = np.array([1.0, 0, 0, 0])
back = (d - d.mean() - zh * (d * zh).mean()) / rt
assert near(back.sum(), 0, 1e-12) and np.allclose(back, [0.134, -0.179, -0.045, 0.089], atol=0.001), back

TRACE = """z = [2.0, 4.0, 6.0, 8.0]
mean = sum(z) / 4
variance = sum((v - mean) ** 2 for v in z) / 4
first = round((z[0] - mean) / variance ** 0.5, 3)
gamma, beta = 2.0, 1.0
passed_on = round(gamma * first + beta, 3)
stored_mean = 0.0
stored_mean = 0.9 * stored_mean + 0.1 * mean"""

CODE_LAYER = """import numpy as np
rng = np.random.default_rng(0)
Z = rng.normal(loc=[5, -300, 0.01], scale=[2, 50, 0.001], size=(64, 3))     # three neurons, completely different

mu, var = Z.mean(axis=0), Z.var(axis=0)
Z_hat = (Z - mu) / np.sqrt(var + 1e-12)
print('before: mean', mu.round(3), ' spread', np.sqrt(var).round(4))
print('after : mean', np.abs(Z_hat.mean(axis=0)).round(3), ' spread', Z_hat.std(axis=0).round(4))

gamma, beta = np.array([3.0, 1.0, 1.0]), np.array([0.0, 2.0, 0.0])            # the network may change this again
out = gamma * Z_hat + beta
print('with gamma and beta: mean', np.abs(out.mean(axis=0)).round(3), ' spread', out.std(axis=0).round(3))

print('multiply the weights by 1000: same output?', np.allclose((1000 * Z - 1000 * mu) / np.sqrt(1000 ** 2 * var + 1e-12), Z_hat))
print('add a bias of 77:             same output?', np.allclose((Z + 77 - (mu + 77)) / np.sqrt(var + 1e-12), Z_hat))

one = Z[:1]
print('a single example in training mode:', ((one - one.mean(axis=0)) / np.sqrt(one.var(axis=0) + 1e-12)).round(3))"""

CODE_MODES = """import numpy as np
rng = np.random.default_rng(0)
mean, var, m = 0.0, 1.0, 0.1                                  # what's stored, and how fast it follows
print('step   stored mean   stored variance     (the truth: 10 and 4)')
for step in range(1, 101):
    z = rng.normal(10, 2, size=32)
    mean, var = (1 - m) * mean + m * z.mean(), (1 - m) * var + m * z.var()
    if step in (1, 5, 20, 50, 100): print(f'{step:>4} {mean:>12.2f} {var:>14.2f}')

print('the same example (z = 12) in different company, in training mode:')
for name, others in (('usual', rng.normal(10, 2, 31)), ('all large', rng.normal(20, 2, 31)), ('all equal to it', np.full(31, 12.0))):
    batch = np.append(others, 12.0)
    print(f'  {name:<16} -> {(12 - batch.mean()) / np.sqrt(batch.var() + 1e-5):+.2f}')
print(f'in examination mode, always -> {(12 - mean) / np.sqrt(var + 1e-5):+.2f}')"""

CODE_WORK = """import numpy as np
from sklearn.datasets import load_digits
X, y = load_digits(return_X_y=True)
X = (X - X.mean()) / X.std()

def train(norm, rate, layers=6, n=64, steps=200):
    rng = np.random.default_rng(0)
    sizes = [64] + [n] * layers + [10]
    W = [rng.normal(size=(a, b)) / (3 * a) ** 0.5 for a, b in zip(sizes, sizes[1:])]       # a bad start on purpose (C2.1)
    G, B = [np.ones(n) for _ in range(layers)], [np.zeros(n) for _ in range(layers)]
    mean, var = [np.zeros(n) for _ in range(layers)], [np.ones(n) for _ in range(layers)]
    def forward(A, training):
        kept = []
        for i in range(layers):
            Z = A @ W[i]
            if norm:
                mu, v = (Z.mean(axis=0), Z.var(axis=0)) if training else (mean[i], var[i])
                if training: mean[i], var[i] = 0.9 * mean[i] + 0.1 * mu, 0.9 * var[i] + 0.1 * v
                root = np.sqrt(v + 1e-5)
                H = (Z - mu) / root
                out = G[i] * H + B[i]
            else: H, root, out = None, None, Z + B[i]
            kept.append((A, H, root, out))
            A = np.maximum(0, out)
        return kept, A, A @ W[-1]
    for _ in range(steps):
        j = rng.integers(0, 1200, 64)
        kept, A, S = forward(X[j], True)
        P = np.exp(S - S.max(axis=1, keepdims=True)); P /= P.sum(axis=1, keepdims=True)
        D = (P - np.eye(10)[y[j]]) / 64
        W[-1], D = W[-1] - rate * A.T @ D, D @ W[-1].T
        for i in range(layers - 1, -1, -1):
            A, H, root, out = kept[i]
            D = D * (out > 0)
            B[i] = B[i] - rate * D.sum(axis=0)
            if norm:
                dg, E = (D * H).sum(axis=0), D * G[i]
                G[i] = G[i] - rate * dg
                D = (E - E.mean(axis=0) - H * (E * H).mean(axis=0)) / root
            W[i], D = W[i] - rate * A.T @ D, D @ W[i].T
    right = lambda training: (forward(X[1200:], training)[2].argmax(axis=1) == y[1200:]).mean()
    return right(False)

for norm in (False, True):
    print(('with batch norm' if norm else 'without        '), {r: f'{train(norm, r):.0%}' for r in (0.01, 0.1, 0.5)})"""

UNDERSTAND = [
    story("The Orchestra", r"""
For the festival, six musicians are playing on the square. At the rehearsal, it sounds terrible.

The drummer is having a good day and plays louder than usual. So the flute player blows harder, otherwise nobody can hear her. Now the singer can't hear herself any more, and sings louder as well. The drummer notices that he's being drowned out.

After ten minutes, they're all playing as loudly as they can, and it's no longer music.

"Stop!" The niece has climbed onto a crate. "You're each listening to the one before you. And he keeps changing!"

The sound technician laughs. He puts a small box between each pair of musicians. "This listens for a moment, how loud it's been *lately*, and turns it up or down, so that the same volume always comes out at the back. Then nobody has to shout."

"And if the flute is supposed to be quiet?" asks the flute player.

"There are two knobs on it. Volume and pitch. *You* set those yourself. But from then on, it stays that way, whatever the drummer does." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
In C2.1, you chose the starting weights in such a way that the signal keeps its size. But from the first step on, the weights change, and the right size is soon gone. **Batch normalization** (Sergey Ioffe and Christian Szegedy, 2015) simply *forces* it: after each layer, the signal is brought back to the right size. Five parts:

1. **The box:** measure, subtract, divide, and two knobs.
2. **On the way back:** the slopes, by hand.
3. **Training and examination** are two different things. Most of the mistakes happen here.
4. **What it brings,** measured. And why it works, about which people are still arguing.
5. **Its weaknesses,** and how to handle it at work.

You need C2.1, C1.7 (matrices) and A4.5 (Jacobians, only for part 2). A good place for a break is after part 3."""),
    callout("u-bn", "definition", "Part 1: The box", r"""
A layer calculates $z$ for each example of the batch. **[[batch normalization]]** looks at *one neuron* across *all the examples of the batch*:

$$\mu = \text{mean of the batch}, \qquad \sigma^2 = \text{variance of the batch}$$

$$\hat z = \frac{z - \mu}{\sqrt{\sigma^2 + \varepsilon}} \qquad\qquad \text{out} = \gamma\,\hat z + \beta$$

After the first line, each neuron has the mean 0 and the spread 1. Then come the two knobs: $\gamma$ (volume) and $\beta$ (pitch). They're *learned*, like weights, with one pair per neuron.

It usually stands between the matrix and the activation: `Linear → BatchNorm → ReLU`. $\varepsilon = 10^{-5}$ protects against dividing by 0."""),
    worked("u-we-bn", "Four examples, one neuron", [
        ("The batch", r"$z = 1, \; 3, \; 5, \; 7$."),
        ("Mean", r"$\mu = 4$."),
        ("Variance", r"$\frac{9 + 1 + 1 + 9}{4} = 5$. The root: $2.24$."),
        ("Normalise", r"$\frac{1 - 4}{2.24} = -1.34$, $\; -0.45$, $\; 0.45$, $\; 1.34$. Mean 0, spread 1 ✓."),
        ("The knobs", r"Say, $\gamma = 2$ and $\beta = 10$: $7.32, \; 9.11, \; 10.89, \; 12.68$."),
        ("What's been achieved?", r"Whatever the layer before it does, whether it delivers values around 4 or around 4,000: here, the mean is always 10, and the spread always 2. Only $\gamma$ and $\beta$ can change that, and they change slowly.")],
        "One column per neuron, one row per example. Normalise down the COLUMN: axis=0."),
    worked("u-we-table", "Three examples, two neurons: read the table in the right direction", [
        ("The outputs of a layer", r"$Z = \begin{pmatrix} 1 & 200 \\ 2 & 400 \\ 3 & 600 \end{pmatrix}$. Each row is an example, and each column is a neuron."),
        ("The first column", r"Mean $2$, variance $\frac23$, spread $0.816$. Normalised: $-1.22, \; 0, \; 1.22$."),
        ("The second column", r"Mean $400$, spread $163.3$. Normalised: $-1.22, \; 0, \; 1.22$."),
        ("Look!", r"Both columns are the same now. The second neuron was 200 times as loud. For the next layer, this difference no longer exists."),
        ("Is that a loss?", r"No. *How loud* a neuron is on average says nothing about an example. Interesting is only: *is this example above or below the average?* That's still there."),
        ("And the next step", r"ReLU lets through what's positive: about half of the examples. So no neuron is always off, and none is always on (C1.3).")],
        "Batch norm asks for each neuron: compared with the others in this batch, is this example high or low?"),
    callout("u-knobs", "key-idea", "Why first take everything away, and then give it back?", r"""
It sounds like nonsense: first force the mean to 0, and then allow any mean again by means of $\beta$. Why not leave it out altogether?

**What can be expressed is the same.** With $\gamma = \sqrt{\sigma^2}$ and $\beta = \mu$, everything would be as before. So the network loses nothing.

**But learning becomes easier.** Without the box, the volume of a neuron depends on *all* the weights of *all* the layers before it. To change it, hundreds of numbers have to work together. With the box, there's *one* knob for it.

**And two things become superfluous:**
- The **bias** of the layer before it: it's subtracted straight away with the mean. So write `Linear(..., bias=False)`.
- The **size of the weights:** if you double $W$, then $z$, $\mu$ and $\sigma$ double, and $\hat z$ stays the same. We'll come back to this in part 4."""),
    fill("u-fill", "Your turn: a batch of two", [
        r"$z = 10$ and $z = 14$, $\varepsilon = 0$.", (r"Mean: $\;?$", "12"), (r"Variance: $\frac{4 + 4}{2} = \;?$", "4"), (r"$\hat z$ of the second one: $\frac{14 - 12}{2} = \;?$", "1"), (r"With $\gamma = 3$ and $\beta = 5$, the second one delivers $\;?$", "8")],
        "With a batch of two, −1 and 1 ALWAYS come out, whatever the numbers were. All the information about 'how large' is lost! Remember this for part 5."),
    callout("u-back", "definition", "Part 2: On the way back", r"""
Here's something new: the output for example 1 also depends on examples 2, 3 and 4, because they're in the mean. So the blame has to be distributed over the whole batch.

Let $d$ be the blame that arrives at the output (one number per example, for a fixed neuron). For the knobs, it's simple:

$$\frac{\partial L}{\partial \gamma} = \sum_i d_i\,\hat z_i, \qquad \frac{\partial L}{\partial\beta} = \sum_i d_i$$

And for the input, with $D = \gamma d$:

$$\boxed{\frac{\partial L}{\partial z_i} = \frac{1}{\sqrt{\sigma^2 + \varepsilon}}\left(D_i - \overline{D} - \hat z_i\,\overline{D\hat z}\right)}$$

The bar means: average over the batch. Three terms: the direct blame, minus the part that runs through the *mean*, minus the part that runs through the *variance*."""),
    worked("u-we-back", "Where do the three terms come from?", [
        ("Write it down", r"$\hat z_j = \frac{z_j - \mu}{s}$ with $s = \sqrt{\sigma^2}$. We're looking for the effect of $z_i$ on *all* the $\hat z_j$."),
        ("The direct path", r"$z_i$ only acts directly on $\hat z_i$: $\frac1s$. This gives $\frac{D_i}{s}$."),
        ("Through the mean", r"$\frac{\partial\mu}{\partial z_i} = \frac1B$, and $\mu$ acts on every $\hat z_j$ with $-\frac1s$. Sum: $-\frac1s \cdot \frac1B\sum_j D_j = -\frac{\overline D}{s}$."),
        ("Through the variance", r"$\frac{\partial s}{\partial z_i} = \frac{z_i - \mu}{B s} = \frac{\hat z_i}{B}$, and $s$ acts on every $\hat z_j$ with $-\frac{\hat z_j}{s}$. Sum: $-\frac{\hat z_i}{s} \cdot \frac1B \sum_j D_j\hat z_j$."),
        ("Add up", r"All three together: the formula in the box ✓."),
        ("Check with numbers", r"$z = 1, 3, 5, 7$, and only the first example gets blame: $D = (1, 0, 0, 0)$. This gives $(0.134, \; -0.179, \; -0.045, \; 0.089)$."),
        ("The sum is 0", r"It has to be: if all four $z$ grow by the same amount, nothing changes at the output.")],
        "The blame has the mean 0, and it's at right angles to ẑ. So the way back says: 'moving everything or stretching everything brings you nothing'."),
    callout("u-modes", "definition", "Part 3: Training and examination", r"""
In the examination, there's often only *one* example. There's no batch whose mean you could take. And even if there were one: the answer for a patient mustn't depend on who else happens to be in the waiting room.

That's why the box keeps a **[[running mean]]** during the training, for each neuron:

$$\mu_{stored} \leftarrow 0.9\,\mu_{stored} + 0.1\,\mu_{batch}, \qquad \text{and the same for the variance.}$$

- **In training mode:** the numbers of the batch are used, and the stored ones are updated.
- **In examination mode:** the stored ones are used, and nothing changes.

The stored numbers aren't weights. They aren't learned with slopes. In PyTorch, they're **buffers** (C3.2)."""),
    worked("u-we-stored", "How quickly does the stored value follow?", [
        ("The start", r"Stored: 0. Every batch has the mean 4."),
        ("After one step", r"$0.9 \cdot 0 + 0.1 \cdot 4 = 0.4$."),
        ("After 22 steps", r"$0.9^{22} = 0.1$: so $90\%$ of 4, that's $3.6$."),
        ("After 50 steps", r"$99.5\%$. Good enough."),
        ("The consequence", r"If you examine after only 5 steps, the stored numbers are still completely wrong, and the network looks terrible, although it's fine."),
        ("Careful with the name", r"PyTorch calls the 0.1 `momentum`: the share of the *new* value. In momentum for SGD, 0.9 is the share of the *old* one. Exactly the other way round!")],
        "With very short trainings or very small data sets, set the 0.1 higher, or calculate the numbers again at the end with the whole training data."),
    worked("u-we-company", "One picture, three kinds of company", [
        ("The picture", r"A neuron delivers $z = 12$ for it. Over the whole training, the mean was $10$ and the spread $2$."),
        ("In usual company", r"The batch has about the same mean: $\frac{12 - 10}{2} = 1$."),
        ("Among louder ones", r"The batch has the mean $20$ and the spread $3$: $\frac{12 - 20}{3} = -2.7$. The *same* picture is now far below the average. Behind the ReLU: 0!"),
        ("All alone", r"Its own mean is $12$: $\frac{0}{0}$, and thanks to $\varepsilon$, 0. Nothing is left of it."),
        ("In examination mode", r"Always $\frac{12 - 10}{2} = 1$, whatever the others are like.")],
        "In the training, the small differences in company are useful noise. In the examination, they'd be injustice."),
    compare("u-table-modes", "Two mistakes, two symptoms", ["What was forgotten", "What you see"], [
        ["`eval()` before the examination", "The answer for a picture depends on the other pictures in the batch. With a single picture: all outputs are equal, or there's an error message"],
        ["`train()` after the examination", "The training uses the old stored numbers. The loss suddenly jumps or explodes"],
        ["Examining with sorted data, in training mode", "All the cats in one batch: the mean is a 'cat mean', and exactly what distinguishes a cat is subtracted"],
        ["Fine-tuning: the frozen part is still in training mode", "The stored numbers slowly drift away towards the new data, although no weight changes"]]),
    quick("u-qc-stored", "The stored mean is 2, and the mean of the new batch is 12. Which value is stored after this step (share of the new one: 0.1)?", "3", r"$0.9 \cdot 2 + 0.1 \cdot 12 = 3$."),
    compare("u-table-rates", "Part 4: Right on new digits after 5 epochs, for four learning rates (momentum, mean of 3 runs)", ["Network", "0.01", "0.03", "0.1", "0.3"], RATES),
    worked("u-we-rates", "What does it bring?", [
        ("Compare rows 1 and 2", "With the best rate, hardly any difference. But without batch norm, the network breaks at 0.3, and with it, it goes on working."),
        ("Rows 3 and 4", "With ten layers, without the box only the smallest rate works, and even that isn't great. With it: every rate up to 0.1."),
        ("Rows 5 and 6", "The bad start from C2.1. Without the box: pure guessing, at any rate. With it: as if nothing had been wrong."),
        ("So the gain is", "Not a better best value, but a much *wider range* in which it works. For somebody who doesn't know the right rate, that's worth a great deal."),
        ("And with 20 layers?", "There, batch norm alone isn't enough any more either. For this, you need the shortcuts from C2.8.")],
        "Batch normalization makes training good-natured. That's why it spread so quickly."),
    callout("u-why", "key-idea", "Why does it work?", r"""
**The original explanation (2015):** each layer has to adapt all the time to the layers before it, because their outputs keep shifting (*internal covariate shift*). The box calms this down. That's the orchestra of our story.

**The objection (2018):** researchers added random shifts *after* the box, so that there was more unrest than without it. The network still learned quickly! So this can't be the main reason.

**What's assumed today:**
- The **landscape becomes smoother:** the slope changes less abruptly, so longer steps are possible. That fits the table.
- The **size of the weights no longer matters.** If a step is too long, the weights become larger. But for larger weights, the same step is *relatively* smaller. So the effective rate regulates itself.
- The **noise of the batches** works like a light regularization.

It happens quite often in deep learning that a method works for years before anybody knows why. Say so honestly if you're asked."""),
    worked("u-we-scale", "How the learning rate regulates itself", [
        ("The output doesn't depend on the size of W", r"$\text{BN}(2W) = \text{BN}(W)$."),
        ("So what about the slope?", r"If $W$ is twice as large, the same change has only half the effect. The slope is *half* as large."),
        ("A step", r"The change, compared with the size of $W$: slope half, size double. So only a *quarter*."),
        ("If a step was too long", r"The slope is at right angles to $W$ (because stretching brings nothing). A step at right angles makes $W$ *longer* (Pythagoras). The next step is then relatively shorter."),
        ("And weight decay?", r"Pulls $W$ back. It doesn't change the output at all! But it makes the steps relatively *longer* again. In networks with batch norm, weight decay is really a control for the learning rate.")],
        "That's why such networks survive rates that are ten times too high."),
    compare("u-table-small", "Part 5: What happens with small batches? Right on new digits after 3 epochs (rate adapted to the batch size)", ["Batch", "Without", "With batch norm"], SMALL),
    callout("u-weak", "warning", "Its weaknesses", r"""
**Small batches.** The mean of 2 or 4 examples is mostly chance. With a batch of two, practically nothing of the size is left. That hits exactly those tasks in which the memory is only enough for small batches: large pictures, videos, medicine.

**The examples influence each other.** That's strange, and sometimes really harmful. In tasks in which the network has to compare the examples of a batch, it can *cheat* by means of the mean.

**Training and examination differ.** If the examination data come from another source (another camera), the stored numbers don't fit any more.

**Sequences.** With texts of different lengths, there's no sensible mean over the batch at place 57.

For all these cases, there's *layer normalization* (C2.7), which normalises over the neurons of *one single* example. All the large language models use it or its relative RMSNorm. Batch normalization has remained the standard for image networks."""),
    worked("u-we-image", "Image layers: who's averaged with whom?", [
        ("The shape", r"(batch, channels, height, width), for example $(32, 64, 28, 28)$."),
        ("One pair of knobs per channel", r"Not per pixel! An image layer looks for the same pattern everywhere. So every place belongs to the same statistics."),
        ("The mean is taken over", r"Batch, height and width: $32 \cdot 28 \cdot 28 = 25{,}088$ numbers per channel."),
        ("A pleasant consequence", r"Even with a batch of 4, that's still 3,136 numbers. They aren't independent, but it's much better than 4. So image layers tolerate small batches better."),
        ("In PyTorch", r"`nn.BatchNorm2d(64)`: 64 pairs of knobs, so 128 numbers to learn, and another 128 that are stored.")],
        "Always ask: for which numbers is the same statistics meant to hold? Average over these."),
    callout("u-pytorch", "note", "In PyTorch", r"""
- `nn.BatchNorm1d(n)` for (batch, n), and `nn.BatchNorm2d(channels)` for pictures.
- `nn.Linear(a, b, bias=False)` in front of it.
- `net.train()` and `net.eval()` switch over (C3.2). When fine-tuning, call `eval()` for the frozen part as well.
- `nn.SyncBatchNorm.convert_sync_batchnorm(net)` for several graphics cards.
- No weight decay for $\gamma$ and $\beta$: they have only one dimension, so they land in the right group by themselves (C2.3).

**With batches of 1** in training mode, PyTorch gives an error message: *Expected more than 1 value per channel when training*. The usual cause: the *last* batch of an epoch consists of a single example. The cure: `drop_last=True` when loading the data (C3.3)."""),
    worked("u-we-debug", "Good in training, bad in the examination: is it the normalization?", [
        ("The test", r"Take a batch of *training* pictures. Calculate the loss once in `train()` and once in `eval()` mode, without changing anything."),
        ("Both about equal?", r"Then the normalization is innocent. Look for overfitting (C2.5)."),
        ("Very different?", r"Then the stored means don't fit. Why?"),
        ("Too few steps", r"After 5 steps, the stored values are still far from the truth. Wait, or increase the share of the new value."),
        ("Too small batches, or dropout in front of it", r"The variance in training is systematically different from the one in the examination."),
        ("The data have changed during the training", r"For example, because the augmentation was switched off at the end. Then calculate the stored values once more at the end, with 100 batches and without changing any weights.")],
        "The same data, two modes. This one comparison separates problems of normalization from all the others."),
    worked("u-we-fuse", "For use: make it disappear", [
        ("In the examination, everything is fixed", r"$\mu, \sigma^2, \gamma, \beta$ are ordinary numbers. Then the box is just a stretch and a shift."),
        ("Put it into the layer before it", r"$\gamma\frac{(\mathbf x W + b) - \mu}{s} + \beta = \mathbf x\left(W\frac\gamma s\right) + \left(\frac{(b - \mu)\gamma}{s} + \beta\right)$."),
        ("So", r"New weights $W\frac{\gamma}{s}$, and a new bias. One layer instead of two, with *exactly* the same result."),
        ("With numbers", r"$w = 3$, $b = 0$, $\mu = 4$, $s = 2$, $\gamma = 6$, $\beta = 1$: new weight $9$, new bias $-12 + 1 = -11$. Check with $x = 2$: before $6 \cdot \frac{6 - 4}{2} + 1 = 7$, after $18 - 11 = 7$ ✓."),
        ("What's it good for?", r"On a phone, the network saves a layer at each place. This is called *fusing*, and every tool for mobile networks does it.")],
        "You'll program this in the Apply stage. Your network then has no batch norm any more, and nobody notices."),
    counter("u-counter", "Larger batches don't always help",
            "Batch norm gets better with larger batches, because the mean is more accurate. So I'll take the largest batch that fits into the memory.",
            "Up to about 32 to 64, that's true. After that, the mean is accurate enough, and something else is lost: the small random differences between the batches, which work like a light regularization. In some trainings with huge batches, people therefore calculate the statistics on purpose over groups of only 64 examples ('ghost batch norm'). It isn't the accuracy that makes the method good."),
    deeper("u-deeper", "Dropout, several machines, and networks without any normalization", r"""
**Dropout before batch norm is a trap.** In training, dropout increases the variance of the values (C2.5), and the box stores this increased variance. In the examination, dropout is switched off, the variance is smaller, but it's still divided by the stored, larger one. Everything becomes a little too quiet. So: dropout only *after* the last batch norm, or not at all.

**Several machines.** Each one only sees its own part of the batch. With 8 machines with 4 examples each, every one normalises over 4. *SyncBatchNorm* exchanges mean and variance between the machines. It costs time, and it's necessary for small parts.

**The start of $\gamma$.** If $\gamma = 0$ in the last box of each residual block (C2.8), the block does nothing at the beginning. That makes very deep networks easier to train.

**Without normalization.** It can be done: with a carefully calculated start and weights that are kept at a fixed size (*weight standardization*), networks reach the same results without any box (*NFNets*). That shows that normalization is a convenient solution for a problem, and not a law of nature.

**Batch renormalization** uses the stored values already in training, with a limited correction. This softens the difference between training and examination. It's rarely used."""),
    summary(["For each neuron, subtract the mean of the batch and divide by its spread. Then γ and β, which are learned.", "In the examination, stored means are used. Forget `eval()`, and the answer depends on the other examples.", "The bias of the layer before it becomes superfluous, and the size of the weights no longer matters.", "It allows higher rates and forgives bad starts. The best value hardly changes.",
             "With batches below about 8, it gets bad. Then use layer normalization.", "For use, it can be calculated into the layer before it."],
            [r"\hat z = \frac{z - \mu}{\sqrt{\sigma^2 + \varepsilon}}", r"\text{out} = \gamma\hat z + \beta", r"\frac{\partial L}{\partial z} = \frac{1}{s}\left(D - \overline D - \hat z\,\overline{D\hat z}\right)"]),
]

REINFORCE = ([
    trace_block("r-trace", "One neuron, four examples", TRACE, ["The outputs of a neuron for four examples.", "20 / 4", "(9 + 1 + 1 + 9) / 4", "−3 divided by the root of 5.", "The knobs.", "2 · (−1.342) + 1", "What's stored for the examination.", "A tenth of the new mean."], [(1, "mean"), (2, "variance"), (7, "stored_mean")]),
    runnable("r-code-layer", "The box: what it changes, and what it makes superfluous", CODE_LAYER),
    runnable("r-code-modes", "In good and in bad company", CODE_MODES),
    runnable("r-code-work", "Six layers with a bad start, with and without the box", CODE_WORK, ("numpy", "scikit-learn")),
    spot("Find the flaw", [r"A layer has 128 neurons, and the batch has 32 examples, so $Z$ has the shape $(32, 128)$.", r"Batch normalization calculates one mean per neuron, so 128 means.", r"For this, it averages along each row: `Z.mean(axis=1)`.", r"Then each column is divided by its spread, and $\gamma$ and $\beta$ are applied."], 2,
         r"`axis=1` averages over the *neurons* of one example, and gives 32 numbers. That would be *layer* normalization (C2.7). Batch norm averages over the *examples*, so `axis=0`: 128 numbers. What's nasty about it: with a square $(128, 128)$, there'd be no error message."),
    matching("What belongs together?", [("Mean and variance of the batch", "used in training mode"), ("Stored mean and variance", "used in examination mode"), ("γ and β", "learned with slopes"), ("The bias of the layer before it", "superfluous"), ("ε", "protects against dividing by 0")],
             "Three kinds of numbers: calculated, stored, and learned. Don't mix them up."),
    cards([("Over what does batch norm average?", "Over the examples of the batch, separately for each neuron (or each channel)."), ("What are γ and β for?", "They give the network back the freedom to choose the volume and the pitch of each neuron."), ("What happens in the examination?", "The stored running means are used, and the batch plays no role."), ("Why bias=False before batch norm?", "The bias is subtracted together with the mean."),
           ("What's its greatest advantage?", "It works for a much wider range of learning rates and starting weights."), ("When is it bad?", "With small batches, with sequences, and if the data in use are different from the training data."), ("What does fusing mean?", "Calculating the fixed batch norm into the layer before it.")]),
    explain("In 3–5 sentences, explain to a friend why a network with batch normalization can give a different answer for the same picture if you forget `net.eval()`.", "In training mode, batch normalization subtracts the mean of the current batch and divides by its spread. So the output for one picture also depends on which other pictures happen to be in the same batch. If the others are brighter, for instance, ours becomes darker in comparison. In examination mode, stored means from the training are used instead, and these are always the same. If you forget net.eval(), the network still works as in training, and the answer changes with the company.",
            ["In training, mean and spread come from the batch", "So the other examples influence the result", "In the examination, the stored means are used", "net.eval() switches over"]),
], practices([
    ("calculator", r"A batch of four examples, one neuron: $z = 0, \; 0, \; 4, \; 4$. $\gamma = 3$, $\beta = -1$, $\varepsilon = 0$. (a) What comes out? (b) The blame at the output is $d = (1, 0, 0, 0)$. Calculate the slopes for $\gamma$ and $\beta$. (c) And the blame for the four $z$. (d) Check that it adds up to 0. What does this mean for the bias of the layer before it?",
     r"""**(a)** $\mu = 2$, $\sigma^2 = 4$, $s = 2$. $\hat z = -1, -1, 1, 1$. Out: $3\hat z - 1 = -4, -4, 2, 2$.

**(b)** $\frac{\partial L}{\partial\gamma} = 1 \cdot (-1) = -1$. $\; \frac{\partial L}{\partial\beta} = 1$.

**(c)** $D = \gamma d = (3, 0, 0, 0)$. $\overline D = 0.75$. $\overline{D\hat z} = \frac{-3}{4} = -0.75$.

For each example: $\frac{1}{2}\left(D_i - 0.75 + 0.75\,\hat z_i\right)$:
- Example 1: $\frac12(3 - 0.75 - 0.75) = 0.75$
- Example 2: $\frac12(0 - 0.75 - 0.75) = -0.75$
- Examples 3 and 4: $\frac12(0 - 0.75 + 0.75) = 0$

**(d)** $0.75 - 0.75 + 0 + 0 = 0$ ✓. The slope for the bias of the layer before it is exactly this sum. So it's always 0: this bias can never learn anything. That's why you leave it out.

*A nice detail:* example 2 gets blame, although it has made no mistake. It's the neighbour of example 1, and the two have the same value."""),
    ("help", "A network for X-ray pictures has batch normalization. In the hospital in which it was trained, it's right 94% of the time. In a second hospital with a different device, only 71%. A colleague discovers by chance: if he leaves the network in *training mode* there, and gives it batches of 64 pictures, it's suddenly right 90% of the time. What's happened? Is that a solution? What would you propose?",
     r"""**What's happened:** the other device gives pictures with a different brightness and a different contrast. So *all* the values in the network are shifted and stretched. In examination mode, the *stored* means are subtracted, and they belong to the first hospital. The result: the signal is shifted in every layer, and the later layers get something they've never seen.

In training mode, the network takes the mean of *these* 64 pictures. That removes exactly the shift that comes from the device. Hence the 90%.

**Is that a solution?** Not like this:
- The diagnosis of a patient then depends on the 63 others. On a day with many serious cases, each of them looks *more normal*. That's unacceptable.
- What about a single picture at night?
- In training mode, the stored values go on changing, and with them the network, without anybody testing it.

**What I'd propose**, and it uses the same effect properly:

1. **Calculate the stored means anew**, once, with a few hundred pictures from the second hospital (without labels!). No weight changes. After that, they're fixed, and the network is in examination mode. This is called *adaptive batch norm*, and it costs an afternoon.
2. **Standardise the inputs per device** before they go into the network. Perhaps this alone is enough.
3. **Then test** with labelled pictures from the second hospital, and get it approved as what it is: a *changed* network.
4. For the future: train with pictures from several devices, so that the network doesn't get used to one of them.

**The most important lesson:** the stored means are an invisible part of the network. They've *learned* which device it was."""),
    ("help", "You inherit a training program. The network has the order `Linear(bias=True) → ReLU → Dropout(0.3) → BatchNorm → Linear ...`. Batch size: 4, because the pictures are large. The validation is clearly worse than the training, and it jumps from epoch to epoch. Name everything that you'd change, and for each thing, say why, and how you'd check that it has helped.",
     r"""**1. Batch size 4 and batch norm.** The mean of four numbers is mostly chance. In training, this means strong noise, and the stored values are only a rough mean. This explains the jumping. Possibilities:
- Another normalization that doesn't need a batch: group or layer normalization (C2.7). That's my first choice.
- Gradient accumulation *doesn't* help here! The means are still calculated over 4 each.
- If these are *image* layers, each channel averages over all the pixels as well. Then it's less bad.

*Check:* the distance between training and validation loss *with the same pictures*: examine the training pictures in `eval()` mode. If the loss is very different from that in training mode, it's the normalization.

**2. Dropout before batch norm.** In training, dropout makes the variance larger. Exactly this variance is stored. In the examination, without dropout, it's then divided by too much. A systematic difference between training and examination. *Repair:* leave dropout out, or only use it before the very last layer.

*Check:* switch dropout off, leave everything else as it is, and compare the same distance as in point 1.

**3. Batch norm after ReLU.** Not wrong, and some people do it on purpose. But the values after ReLU are all ≥ 0 and very lopsided, and the next matrix gets them with the mean 0. The usual order is `Linear → BatchNorm → ReLU`. *Check:* try it, but don't expect much.

**4. `bias=True`.** With the order here, the bias isn't superfluous (there's a ReLU in between). With the usual order, it would be. So only change it together with point 3.

**In which order?** Point 2 first: one line, and presumably a clear effect. Then point 1: the largest effect, but the most work. Point 3 and 4 last.

**And always one thing at a time,** with three random starts. Here, the jumping from run to run is large, so a single comparison wouldn't prove anything."""),
    ("help", "**An open problem. There's no recipe this time.** A company builds cameras that recognise defective parts on a conveyor belt. The network has batch normalization, and it runs on a small chip in the camera: one picture at a time, 30 times per second. The factory has day and night shifts with different lighting, and every few weeks, a new kind of part comes along. So far, the network gets worse after two to three weeks each time, and is then trained again. Could the normalization have something to do with it? What would you measure, and what would you change? Would you let the camera update its stored means by itself?",
     r"""There isn't only one right answer. A good one contains these thoughts:

**Could it have something to do with it? Yes, quite possibly.** The stored means come from the training. If the light changes (a lamp gets older, the night shift, dust on the lens), all the values in the network shift. The network still subtracts the old means. This would fit "slowly worse over weeks".

But there's also a completely different explanation: *new kinds of parts*. No normalization helps with that. So the two have to be separated first.

**What I'd measure:** in the camera, keep the mean and the spread of the signal *before* each normalization (a sliding mean over an hour), and compare it with the stored values. One number per layer, sent once an hour.
- Does it drift slowly, or in the rhythm of the shifts? → light
- Does it jump on the day on which a new part arrives? → new kinds of parts
- And next to it, the quality, checked with 50 parts per day by a human.

**What I'd change, from simple to complicated:**
1. *Before the network:* standardise each picture by itself (subtract its own mean, divide by its own contrast). This removes most of the light, and doesn't need a batch. Perhaps the matter is settled with that.
2. *In the training:* augmentation with brightness and contrast, as strongly as the difference between day and night.
3. *A different normalization* that works with one picture (group norm, C2.7). Then there are no stored means any more that can become out of date. Price: train anew, and it can no longer be fused into the layers, so it's a little slower on the chip.
4. *Two sets of stored means,* one for the day and one for the night. Simple, cheap, and easy to test.

**Should the camera update the means by itself?** Tempting, and dangerous. Imagine that a machine is broken, and for three hours, *every* part is defective. The camera slowly adapts, and the defect becomes the new normal. Exactly when it's needed, it stops giving the alarm.

If at all, then with guard rails: only very slowly, only within narrow limits around the tested values, never while the rate of defects is unusual, and with a report when a limit is reached. I'd rather have the camera *report* the drift, and a human approve new means that have been checked with a fixed set of test parts.

**And the new kinds of parts:** they need labelled examples. An unusually large distance from all the known parts could be used as a signal: *"I don't know this one. Please have a look."*

If you thought of the stored means, you've understood the chapter. If you thought of the broken machine, you've understood why systems that learn by themselves are difficult."""),
]))
_z, _D = np.array([-1.0, -1, 1, 1]), np.array([3.0, 0, 0, 0])
assert np.allclose((_D - _D.mean() - _z * (_D * _z).mean()) / 2, [0.75, -0.75, 0, 0])

PRACTICE = (maths([
    (r"A batch: $2, \; 4, \; 6$. What's $\hat z$ for the 6, with $\varepsilon = 0$? (2 decimals)", "1.22", 0.006, r"Mean $4$, variance $\frac83$: $\frac{2}{1.633}$"),
    (r"$\hat z = -0.5$, $\gamma = 4$, $\beta = 3$. What comes out?", "1", 0.001, r"$-2 + 3$"),
    (r"The stored variance is $10$, the variance of the batch is $20$, and the share of the new one is $0.1$. Which variance is stored afterwards?", "11", 0.001, r"$9 + 2$"),
    (r"All the $z$ of a batch are multiplied by $7$. By which factor does $\hat z$ change? ($\varepsilon = 0$)", "1", 0.001, "It stays the same."),
    (r"`nn.BatchNorm1d(256)`: how many numbers does it learn?", "512", 0.001, r"$\gamma$ and $\beta$ for each of the 256 neurons."),
    (r"And how many does its `state_dict` store in addition (without the counter of the batches)?", "512", 0.001, "Mean and variance per neuron."),
    (r"An image layer: batch 8, 32 channels, $16 \times 16$ pixels. Over how many numbers is the mean of one channel taken?", "2048", 0.001, r"$8 \cdot 16 \cdot 16$"),
    (r"Fusing: $w = 2$, $b = 0$, $\mu = 5$, $s = 4$, $\gamma = 2$, $\beta = 3$. What's the new bias?", "0.5", 0.001, r"$(0 - 5) \cdot \frac24 + 3$"),
    (r"A batch of two with $z = 100$ and $z = 102$. What's $\hat z$ of the larger one? ($\varepsilon = 0$)", "1", 0.001, "With two examples, −1 and 1 always come out."),
]), coding([
    ("Write `batch_norm(Z, gamma, beta)` for the training mode without NumPy: `Z` is a list of rows (one per example), `gamma` and `beta` are lists (one value per neuron). $\\varepsilon = 0$. Round to 3 decimals.",
     "def batch_norm(Z, gamma, beta):\n    # TODO\n    pass\n\nprint(batch_norm([[1, 10], [3, 30]], [1, 2], [0, 5]))",
     "def batch_norm(Z, gamma, beta):\n    B, out = len(Z), [[] for _ in Z]\n    for k, column in enumerate(zip(*Z)):\n        mean = sum(column) / B\n        spread = (sum((v - mean) ** 2 for v in column) / B) ** 0.5\n        for i, v in enumerate(column):\n            out[i].append(round(gamma[k] * (v - mean) / spread + beta[k], 3))\n    return out\n\nprint(batch_norm([[1, 10], [3, 30]], [1, 2], [0, 5]))",
     "assert batch_norm([[1, 10], [3, 30]], [1, 2], [0, 5]) is not None, 'nothing is returned yet'\nassert batch_norm([[1, 10], [3, 30]], [1, 2], [0, 5]) == [[-1.0, 3.0], [1.0, 7.0]]\nassert batch_norm([[1], [3], [5], [7]], [2], [10]) == [[7.317], [9.106], [10.894], [12.683]]\nassert batch_norm([[1000], [3000], [5000], [7000]], [2], [10]) == [[7.317], [9.106], [10.894], [12.683]], 'the size of the inputs must not matter'",
     ["`zip(*Z)` gives the columns.", "Divide by the number of examples, and not by one less."]),
    ("Write `stored(batch_means, share, start=0.0)`: the stored mean after all the batches. Round to 4 decimals. Then `steps_until(share, missing)`: after how many steps is the share of the start value smaller than `missing` for the first time?",
     "def stored(batch_means, share, start=0.0):\n    # TODO\n    pass\n\ndef steps_until(share, missing):\n    # TODO\n    pass\n\nprint(stored([4, 4, 4], 0.1), steps_until(0.1, 0.1))",
     "def stored(batch_means, share, start=0.0):\n    value = start\n    for m in batch_means:\n        value = (1 - share) * value + share * m\n    return round(value, 4)\n\ndef steps_until(share, missing):\n    left, n = 1.0, 0\n    while left >= missing:\n        left *= 1 - share\n        n += 1\n    return n\n\nprint(stored([4, 4, 4], 0.1), steps_until(0.1, 0.1))",
     "assert stored([4, 4, 4], 0.1) is not None and steps_until(0.1, 0.1) is not None, 'nothing is returned yet'\nassert stored([4, 4, 4], 0.1) == 1.084\nassert stored([], 0.1, 7.0) == 7.0 and stored([10], 1.0) == 10.0\nassert steps_until(0.1, 0.1) == 22 and steps_until(0.5, 0.01) == 7",
     ["`value = (1 - share) * value + share * m`", "After n steps, the start value still counts (1 − share)ⁿ."]),
    ("Write `fuse(w, b, mean, var, gamma, beta, eps=0.0)` for one neuron with several inputs (`w` is a list). Return the pair (new weights, new bias), rounded to 4 decimals, so that the layer alone gives the same as the layer with batch norm in examination mode.",
     "def fuse(w, b, mean, var, gamma, beta, eps=0.0):\n    # TODO\n    pass\n\nprint(fuse([3, 1], 0, 4, 4, 6, 1))",
     "def fuse(w, b, mean, var, gamma, beta, eps=0.0):\n    scale = gamma / (var + eps) ** 0.5\n    return [round(v * scale, 4) for v in w], round((b - mean) * scale + beta, 4)\n\nprint(fuse([3, 1], 0, 4, 4, 6, 1))",
     "assert fuse([3, 1], 0, 4, 4, 6, 1) is not None, 'nothing is returned yet'\nassert fuse([3, 1], 0, 4, 4, 6, 1) == ([9.0, 3.0], -11.0)\n_w, _b = fuse([0.5, -2.0], 0.3, 1.5, 9.0, 1.2, -0.4)\nassert abs((2 * _w[0] + 3 * _w[1] + _b) - (1.2 * (2 * 0.5 - 6 + 0.3 - 1.5) / 3 - 0.4)) < 1e-3\nassert fuse([1], 0, 0, 1, 1, 0) == ([1.0], 0.0), 'this box does nothing'",
     ["Put `w·x + b` into the formula, and sort by x.", "Everything in front of x is the new weight."]),
]), concepts([
    ("Why is `bias=False` usual in the layer before batch norm?", ["To save memory for the graphics card", "Because a constant that's added is subtracted again with the mean straight away", "Because β would be too small otherwise", "Because of ε"], 1, "The job of the bias is done by $\\beta$, after the normalization."),
    ("You examine a network with a single picture, and have forgotten `eval()`. What does a batch norm layer give (after a Linear)?", ["The right result", "An especially accurate result", "For each neuron only β: the picture is its own mean, and nothing is left of it", "The stored mean"], 2, "$z - \\mu = 0$. All the information is gone. PyTorch even refuses, with an error message."),
    ("Which effect does batch norm have most clearly in our table?", ["A wider range of learning rates and starts works", "The best accuracy rises from 80% to 97%", "The training gets along without an optimizer", "The network needs fewer layers"], 0, "With the best settings, the difference is small. With bad ones, it's enormous."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which statements about batch normalization are true? Select all.", [0, 2, 3], "The stored means aren't learned with slopes, and it averages over the examples.", {"options": ["γ and β are learned", "It averages over the neurons of one example", "In training, the output for one example depends on the others", "In the examination, stored values are used", "The stored means get slopes"]}),
    ("numerical", "Numerical", r"A batch: $3$ and $7$. $\gamma = 5$, $\beta = 2$, $\varepsilon = 0$. What comes out for the 7?", "7", r"$\hat z = 1$, so $5 + 2$.", {"tolerance": 0.001}),
    ("true-false", "Theory", "If you double all the weights of a layer that's followed by batch norm, its output doubles as well.", 1, "False: mean and spread double too, and $\\hat z$ stays the same.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", "The stored mean is 5, the batch has the mean −5, and the share of the new one is 0.2. Which value is stored afterwards?", "3", r"$4 - 1$.", {"tolerance": 0.001}),
    ("mcq", "Practical", "Because of large pictures, only batches of 2 fit into the memory. What do you do with the normalization?", 2, "With two examples, the mean is practically chance. Accumulating gradients doesn't change the means.", {"options": ["Batch norm as always", "Batch norm, and accumulate the gradients of 16 batches", "A normalization that works within one example", "A smaller ε"]}),
    ("numerical", "Numerical", "`BatchNorm2d(128)`: how many numbers does it learn?", "256", r"$\gamma$ and $\beta$ per channel.", {"tolerance": 0.001}),
    ("debugging", "Coding", "In training, this network is excellent. In the examination, it's only guessing. What's missing?", 1, "`mean` and `var` keep their starting values 0 and 1. They have to be updated in training mode.", {"code": "if training:\n    mu, v = Z.mean(0), Z.var(0)\nelse:\n    mu, v = self.mean, self.var\nreturn self.gamma * (Z - mu) / (v + eps) ** 0.5 + self.beta", "options": ["The axis is wrong", "The stored mean and variance are never updated", "ε should be larger", "γ and β are missing"]}),
    ("interpretation", "Practical", "If you examine the same picture in two different batches, two different answers come out. What's the most likely cause?", 3, "In training mode, the mean of the batch is used.", {"options": ["The weights have changed", "The picture was loaded wrongly", "γ is too large", "The network is still in training mode"]}),
    ("ordering", "Coding", "Bring the steps of batch norm in training mode into the right order.", [2, 0, 3, 1], "Measure, normalise, then the knobs. The stored values can be updated at any time after the measuring.", {"items": ["Subtract the mean, divide by the spread", "Pass the result on to the ReLU", "Calculate mean and variance of the batch", "Multiply by γ and add β"]}),
    ("interview", "Intuition", "An interviewer asks: *\"How does batch normalization work, and what's the difference between training and inference?\"* Write your answer, then tick the points you covered.",
     ["Normalize each feature over the batch, then a learned scale and shift (γ, β)", "Training uses batch statistics and updates running averages; inference uses the running averages", "Benefits: higher learning rates, less sensitivity to initialization, a smoother loss landscape, slight regularization", "Problems: small batches, dependence between examples, sequences, shifted data in production", "Practical points: bias=False, model.eval(), fusing for deployment, layer or group norm as alternatives"], "Mention that 'internal covariate shift' as an explanation is disputed. That shows that you've read beyond the textbook.", {}),
])

STARTER = '''import numpy as np


class BatchNorm:
    def __init__(self, n, momentum=0.1, eps=1e-5):
        self.gamma, self.beta = np.ones(n), np.zeros(n)               # learned
        self.mean, self.var = np.zeros(n), np.ones(n)                 # stored for the examination
        self.momentum, self.eps = momentum, eps

    def forward(self, Z, training):
        # Z has the shape (examples, neurons)
        # TODO: in training: mean and variance of the batch, and update the stored ones (momentum = share of the NEW value)
        #       in the examination: the stored ones, and change nothing
        # In training, keep what backward needs: self.Z_hat and self.root = root of (variance + eps)
        pass

    def backward(self, blame):
        # TODO: return (blame for Z, slope for gamma, slope for beta)
        # With D = blame * gamma: (D - mean of D - Z_hat * mean of (D * Z_hat)) / root     (all the means over the batch)
        pass


def fuse(W, b, norm):
    # TODO: for a layer X @ W + b (W has the shape (inputs, neurons)): new weights and a new bias, so that
    # X @ W_new + b_new gives exactly the same as norm.forward(X @ W + b, training=False)
    pass


# ---- the demo ----
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
X = (X - X.mean()) / X.std()


def train(use_norm, rate, layers=6, steps=200):
    rng = np.random.default_rng(0)
    sizes = [64] + [48] * layers + [10]
    W = [rng.normal(size=(a, b)) / (3 * a) ** 0.5 for a, b in zip(sizes, sizes[1:])]      # the bad start from C2.1
    b = [np.zeros(s) for s in sizes[1:]]
    norms = [BatchNorm(48) for _ in range(layers)] if use_norm else [None] * layers
    for _ in range(steps):
        j = rng.integers(0, 1200, 64)
        A, kept = X[j], []
        for i in range(layers):
            Z = A @ W[i] + b[i]
            Z = norms[i].forward(Z, True) if use_norm else Z
            kept.append((A, Z > 0))
            A = np.maximum(0, Z)
        S = A @ W[-1] + b[-1]
        P = np.exp(S - S.max(axis=1, keepdims=True))
        D = (P / P.sum(axis=1, keepdims=True) - np.eye(10)[y[j]]) / 64
        D, W[-1], b[-1] = D @ W[-1].T, W[-1] - rate * A.T @ D, b[-1] - rate * D.sum(axis=0)
        for i in range(layers - 1, -1, -1):
            A, on = kept[i]
            D = D * on
            if use_norm:
                D, dg, db = norms[i].backward(D)
                norms[i].gamma, norms[i].beta = norms[i].gamma - rate * dg, norms[i].beta - rate * db
            D, W[i], b[i] = D @ W[i].T, W[i] - rate * A.T @ D, b[i] - rate * D.sum(axis=0)
    return W, b, norms


def right(W, b, norms, training=False, batch=None):
    good = 0
    for part in np.array_split(np.arange(1200, len(X)), 1 if batch is None else (len(X) - 1200) // batch):
        A = X[part]
        for i, n in enumerate(norms):
            Z = A @ W[i] + b[i]
            A = np.maximum(0, n.forward(Z, training) if n is not None else Z)
        good += ((A @ W[-1] + b[-1]).argmax(axis=1) == y[part]).sum()
    return good / (len(X) - 1200)


_n = BatchNorm(2)
if _n.forward(np.ones((3, 2)), True) is not None and _n.backward(np.ones((3, 2))) is not None:
    for use in (False, True):
        print(("with the box   " if use else "without the box"), {r: f"{right(*train(use, r)):.0%}" for r in (0.01, 0.1, 0.5)})
    W, b, norms = train(True, 0.1)
    print(f"examined properly: {right(W, b, norms):.0%}")
    if fuse(W[0], b[0], norms[0]) is not None:
        pairs = [fuse(w, c, n) for w, c, n in zip(W, b, norms)]
        print(f"all boxes fused into the layers: {right([p[0] for p in pairs] + [W[-1]], [p[1] for p in pairs] + [b[-1]], [None] * 6):.0%}")
    import copy
    print(f"eval() forgotten, batches of 3: {right(W, b, copy.deepcopy(norms), training=True, batch=3):.0%}")
'''
M1 = """import numpy as np
_n = BatchNorm(2, eps=0.0)
_Z = np.array([[1.0, 10], [3, 30], [5, 50], [7, 70]])
_o = _n.forward(_Z, True)
assert _o is not None, 'forward returns nothing yet'
assert np.allclose(_o, np.array([[-1.34164], [-0.44721], [0.44721], [1.34164]]) * [1, 1], atol=1e-4), 'mean and variance over the EXAMPLES (axis=0), variance divided by B'
assert np.allclose(_n.mean, [0.4, 4.0]) and np.allclose(_n.var, [0.9 + 0.5, 0.9 + 50]), 'stored: 0.9 * old + 0.1 * new'
_n.gamma, _n.beta = np.array([2.0, 1.0]), np.array([10.0, 0.0])
_keep = (_n.mean.copy(), _n.var.copy())
_e = _n.forward(np.array([[0.4, 4.0], [1.4, 4.0]]), False)
assert np.allclose(_e, [[10, 0], [10 + 2 / 1.4 ** 0.5, 0]]), 'in the examination: the stored values, then gamma and beta'
assert np.array_equal(_n.mean, _keep[0]) and np.array_equal(_n.var, _keep[1]), 'the examination must not change anything'
assert np.allclose(_n.forward(_Z[:1], False), _n.forward(_Z, False)[:1]), 'in the examination, the other examples must not matter'"""
M2 = """import numpy as np
_g = np.random.default_rng(0)
_n = BatchNorm(3)
_n.gamma, _n.beta = _g.normal(size=3), _g.normal(size=3)
_Z, _d = _g.normal(size=(6, 3)) * 4 + 2, _g.normal(size=(6, 3))
_n.forward(_Z, True)
_r = _n.backward(_d)
assert _r is not None, 'backward returns nothing yet'
_back, _dg, _db = _r
def _loss(Z, gamma, beta):
    m = BatchNorm(3); m.gamma, m.beta = gamma, beta
    return (m.forward(Z, True) * _d).sum()
_h = 1e-6
_slow = np.zeros_like(_Z)
for _i in range(6):
    for _k in range(3):
        _a, _b = _Z.copy(), _Z.copy(); _a[_i, _k] += _h; _b[_i, _k] -= _h
        _slow[_i, _k] = (_loss(_a, _n.gamma, _n.beta) - _loss(_b, _n.gamma, _n.beta)) / (2 * _h)
assert np.allclose(_dg, [(_loss(_Z, _n.gamma + _h * np.eye(3)[k], _n.beta) - _loss(_Z, _n.gamma - _h * np.eye(3)[k], _n.beta)) / (2 * _h) for k in range(3)], atol=1e-5), 'the slope for gamma'
assert np.allclose(_db, _d.sum(axis=0)), 'the slope for beta'
assert np.allclose(_back, _slow, atol=1e-5), 'the blame for Z does not agree with tiny steps. Do all three terms have a mean over the batch?'
assert np.allclose(_back.sum(axis=0), 0, atol=1e-9), 'for each neuron, it has to add up to 0'"""
M3 = """import numpy as np
_g = np.random.default_rng(1)
_n = BatchNorm(4)
_n.gamma, _n.beta, _n.mean, _n.var = _g.normal(size=4), _g.normal(size=4), _g.normal(size=4), _g.random(4) + 0.1
_W, _b, _X = _g.normal(size=(5, 4)), _g.normal(size=4), _g.normal(size=(7, 5))
_r = fuse(_W, _b, _n)
assert _r is not None, 'fuse returns nothing yet'
assert _r[0].shape == (5, 4) and _r[1].shape == (4,)
assert np.allclose(_X @ _r[0] + _r[1], _n.forward(_X @ _W + _b, False)), 'the result has to be exactly the same. Have you thought of eps?'
_n.var[0] = 0.0
_r = fuse(_W, _b, _n)
assert np.all(np.isfinite(_r[0])) and np.allclose(_X @ _r[0] + _r[1], _n.forward(_X @ _W + _b, False)), 'eps belongs under the root'"""

write_chapter(MODULE, "td-batch-norm", SLUG, "Batch Normalization", [
    ("normalization layer", "A layer that brings the signal back to a fixed mean and spread."),
    ("batch normalization", "For each neuron, subtract the mean of the batch and divide by its spread. Then a learned scale and shift.", r"\gamma\frac{z - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta"),
    ("running mean", "A sliding mean of the batch means, stored during the training and used in the examination."),
    ("scale and shift", "The two learned numbers per neuron with which the network sets volume (γ) and pitch (β) itself."),
    ("fusing", "Calculating a fixed batch normalization into the weights of the layer before it."),
    ("internal covariate shift", "The idea that layers keep having to adapt to changing inputs. As an explanation for batch norm, it's disputed."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, """
**Build the sound technician's box.** With everything that makes batch normalization difficult: two modes, a tricky way back, and in the end, you make it disappear.

1. `BatchNorm.forward`: training and examination, and the stored means.
2. `BatchNorm.backward`: the three terms. The tests compare them with tiny steps.
3. `fuse`: calculate the box into the layer, so that nobody notices.

Then read the output. Six layers, and the bad start from C2.1: what happens without the box? And what does it cost to forget `eval()` if the batches are small? Change the 3 to 30, and look again.""", STARTER, [
    ("Two modes", "Measure, normalise, store.", M1), ("Three terms", "The blame runs through the mean and the variance as well.", M2), ("And gone", "Fuse the box into the layer.", M3)]))
