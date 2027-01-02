"""
Generates C2.8 "Residual Connections" (in our own words).

Run from the repo root (needs torch and scikit-learn for the measured tables):
    python3 scripts/content/training-deep-nets/c2_8_residual.py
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
import torch.nn.functional as F  # noqa: E402

MODULE, SLUG = "training-deep-nets", "08-residual-connections"
data = lab.digits()
pct = lambda v: f"{100 * v:.0f}%"


class Block(nn.Module):
    def __init__(self, n, road, norm):
        super().__init__()
        self.a, self.b, self.road = nn.Linear(n, n), nn.Linear(n, n), road
        self.norm = nn.LayerNorm(n) if norm else nn.Identity()

    def forward(self, x):
        y = self.b(F.relu(self.a(self.norm(x))))
        return x + y if self.road else F.relu(y)


def net(depth, road, norm=False, n=64):
    m = lab.he(nn.Sequential(nn.Linear(64, n), nn.ReLU(), *[Block(n, road, norm) for _ in range(depth)], nn.LayerNorm(n) if norm else nn.Identity(), nn.Linear(n, 10)))
    if road:
        for b in m:
            if isinstance(b, Block):
                nn.init.zeros_(b.b.weight)
    return m


DEPTH = []
for depth in (1, 5, 15, 30):
    row = [f"{depth} ({2 * depth + 2})"]
    for kw in (dict(road=False), dict(road=True), dict(road=True, norm=True)):
        b = lab.race(lambda: net(depth, **kw), lab.ADAM, data, 8, (0.0003, 0.001, 0.003))
        row.append(f"{b[1][-1]:.3f} · {pct(b[2][-1])}")
    DEPTH.append(row)
print("depth", *DEPTH, sep="\n")

LEAVE = []
for name, road in (("without a road", False), ("with a road", True)):
    torch.manual_seed(0)
    m = net(15, road)
    lab.run(m, lab.ADAM(m.parameters(), 0.001), data, 8)
    L = list(m)
    right = lambda parts: (nn.Sequential(*parts)(data[2]).argmax(1) == data[3]).float().mean().item()
    with torch.no_grad():
        out = [right(L[:k] + L[k + 1:]) for k in range(2, 17)]
        LEAVE.append([name, pct(right(L)), pct(min(out)), pct(max(out))])
print("leave", *LEAVE, sep="\n")

# by hand
assert 2 ** 24 == 16777216 and 2 ** 12 == 4096 and near(1 / math.sqrt(24), 0.204, 0.0005)
assert near(0.5 ** 10, 0.000977, 0.000001) and near(1.1 ** 10, 2.594, 0.001) and near(math.comb(4, 2), 6) and 2 ** 54 > 1.8e16
x = np.array([1.0, 2.0])
W1, W2 = np.array([[1.0, -1], [0, 1]]), np.array([[0.5, 0], [0, 1.0]])
h = np.maximum(0, x @ W1)
assert np.allclose(h, [1, 1]) and np.allclose(x + h @ W2, [1.5, 3.0])
d = np.array([1.0, 0.0])
inner = (d @ W2.T) * (h > 0)
assert np.allclose(inner, [0.5, 0]) and np.allclose(d + inner @ W1.T, [1.5, 0.0])

TRACE = """x = 2.0
f1 = 0.5 * x
x = x + f1
f2 = -0.2 * x
x = x + f2
slope_f2 = 1 + -0.2
slope_f1 = 1 + 0.5
slope = slope_f2 * slope_f1
plain = -0.2 * 0.5"""

CODE_BACK = """import numpy as np
rng = np.random.default_rng(0)
n = 64
def blame_at_front(depth, road):                              # how much of the blame gets through to the first block?
    W = [((2 / n) ** 0.5 * rng.normal(size=(n, n)), (1 / n) ** 0.5 * rng.normal(size=(n, n)) * 0.3) for _ in range(depth)]
    X, on = rng.normal(size=(50, n)), []
    for A, B in W:
        H = X @ A
        on.append(H > 0)
        X = (X if road else 0) + np.maximum(0, H) @ B
    D = rng.normal(size=(50, n))
    first = np.sqrt((D ** 2).mean())
    for (A, B), o in zip(W[::-1], on[::-1]):
        D = (D if road else 0) + ((D @ B.T) * o) @ A.T
    return np.sqrt((D ** 2).mean()) / first

print('blocks   without a road   with a road')
for depth in (1, 5, 20, 50):
    print(f'{depth:>6} {blame_at_front(depth, False):>14.1e} {blame_at_front(depth, True):>13.2f}')"""

CODE_PATHS = """from math import comb
depth = 54
total = 2 ** depth
print(f'{depth} blocks give {total:.1e} different paths through the network')
shares = [comb(depth, k) / total for k in range(depth + 1)]
print('most paths have a length of', shares.index(max(shares)), 'blocks')
print(f'paths with 20 to 34 blocks: {sum(shares[20:35]):.0%}')

strength = 0.3                                                # each block passes on 0.3 of the blame, the road all of it
carried = [comb(depth, k) * strength ** k for k in range(depth + 1)]
carried = [c / sum(carried) for c in carried]
mean = sum(k * c for k, c in enumerate(carried))
print(f'but the blame mostly comes through paths with about {mean:.0f} blocks')

print('if one block is removed, this share of the paths is left:', 2 ** (depth - 1) / total)
print('in a network without a road, it is:', 0)"""

CODE_WORK = """import numpy as np
from sklearn.datasets import load_digits
X, y = load_digits(return_X_y=True)
X = (X - X.mean()) / X.std()

def train(depth, road, zero, rate=0.02, n=48, steps=250):
    rng = np.random.default_rng(0)
    W0, E = (2 / 64) ** 0.5 * rng.normal(size=(64, n)), 0.1 * (1 / n) ** 0.5 * rng.normal(size=(n, 10))
    B = [[(2 / n) ** 0.5 * rng.normal(size=(n, n)), np.zeros((n, n)) if zero else (2 / n) ** 0.5 * rng.normal(size=(n, n))] for _ in range(depth)]
    for _ in range(steps):
        j = rng.integers(0, 1200, 64)
        A, kept = X[j] @ W0, []
        for W1, W2 in B:
            H = np.maximum(0, A @ W1)
            kept.append((A, H))
            A = (A if road else 0) + H @ W2
        S = A @ E
        P = np.exp(S - S.max(axis=1, keepdims=True)); P /= P.sum(axis=1, keepdims=True)
        D = (P - np.eye(10)[y[j]]) / 64
        size = np.sqrt((A ** 2).mean())
        if not np.isfinite(size) or size > 1e6: return 'explodes'
        E, D = E - rate * A.T @ D, D @ E.T
        for i in range(depth - 1, -1, -1):
            (W1, W2), (A, H) = B[i], kept[i]
            inner = (D @ W2.T) * (H > 0)
            B[i] = [W1 - rate * A.T @ inner, W2 - rate * H.T @ D]
            D = (D if road else 0) + inner @ W1.T
        W0 = W0 - rate * X[j].T @ D
    A = X[1200:] @ W0
    for W1, W2 in B: A = (A if road else 0) + np.maximum(0, A @ W1) @ W2
    return f'{((A @ E).argmax(axis=1) == y[1200:]).mean():.0%}'

with np.errstate(all='ignore'):
    print('blocks   no road   road   road, blocks start at 0')
    for depth in (2, 8, 20):
        print(f'{depth:>6} {train(depth, False, False):>9} {train(depth, True, False):>9} {train(depth, True, True):>9}')"""

UNDERSTAND = [
    story("The Recipe With the Notes in the Margin", r"""
Meena's recipe book is older than she is. It has passed through seven hands.

The niece compares it with the book of a neighbour, which is just as old. There, each owner has copied out the whole recipe anew. Each one has left something out or misread something. In the seventh copy, it says: *boil the salt for two hours*.

"How did that happen?" she asks.

"Each one only knew what the last one had written," says Meena. "If one of them was tired, it was lost for ever."

In *her* book, it's different. The first recipe is still there, in faded ink, in the middle of the page. Around it, there are notes in seven different handwritings. *A little less sugar. Add cardamom. In winter, longer.*

"Nobody has copied it out," says the niece. "Everybody has only written down what they'd do *differently*."

"And if someone had nothing to say, he wrote nothing," says Meena. "That's all right, too. The recipe was still there." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
Good starting weights, normalization, clever optimizers: with all of this, you can train 10 layers, or perhaps 20. Today's networks have 50, 100, or even 1,000. The last thing that was missing is astonishingly simple: **don't copy out the recipe, only write down the changes.** Five parts:

1. **The riddle:** why does a deeper network become *worse*?
2. **The road:** $x + f(x)$, and what it does on the way back.
3. **Many short networks:** a second way of seeing it, with a strange experiment.
4. **How to build it:** the start, different sizes, and the order within a block.
5. **Beyond that:** where you'll find this everywhere.

You need C2.1, C2.7 and A4.7. A good place for a break is after part 3."""),
    callout("u-riddle", "key-idea", "Part 1: The riddle", r"""
In 2015, Kaiming He and his team trained two networks for images, one with 20 layers and one with 56. The deeper one was worse. That alone wouldn't be surprising: more weights, so more learning by heart (C2.5).

But it was worse *on the training data as well*.

That mustn't be! The deeper network could do everything that the shallower one can: take the 20 good layers, and let the other 36 simply **pass their input on, unchanged**. Then both would be equally good. So the good solution *exists*. Gradient descent just doesn't find it.

And it wasn't due to vanishing slopes, either: they'd used batch norm.

The conclusion: it's difficult for layers with random weights to *do nothing*. "Output = input" is a very special solution for a matrix and a ReLU, and it's far away from every normal start. This is called the **[[degradation problem]]**."""),
    compare("u-table-depth", "The riddle, with digits: training loss · right on new digits (Adam, best of three rates, 8 epochs, mean of 3 runs)", ["Blocks (layers)", "No road", "With a road", "Road + layer norm"], DEPTH),
    worked("u-we-depth", "Read the table", [
        ("The column 'no road'", "The deeper, the worse, and the *training loss* as well. With 30 blocks, the network gets not even half of the digits right. The riddle of 2015, on your own computer."),
        ("The column 'with a road'", "The depth does no harm any more. Each network is at least about as good as the shallow one."),
        ("Is it better with more depth?", "Hardly, here. For these tiny pictures, one block is enough. That's honest: depth helps if the task is difficult enough."),
        ("Road + layer norm", "Another little bit more stable."),
        ("What has been changed?", "One single character in the program: `x = f(x)` became `x = x + f(x)`.")],
        "Seldom has so small a change had such a large effect."),
    callout("u-road", "definition", "Part 2: The road", r"""
A **[[residual block]]** calculates

$$\text{out} = x + f(x).$$

$f$ is a small network, for example `Linear → ReLU → Linear`. The $x$ next to it, which passes by $f$, is called the **[[skip connection]]**, or *shortcut*, or (as in our C2.7) the *road*.

**Why "residual"?** Suppose the block should deliver $h(x)$. Then $f$ only has to learn the *rest*: $f(x) = h(x) - x$. What's to be *different*.

**And doing nothing has become easy.** $f(x) = 0$: simply all the weights small. That's the state in which the network starts anyway, and to which weight decay pulls it back. From "I have to rebuild the whole signal" it has become "I may add something if I have something to say"."""),
    worked("u-we-block", "A block, there and back, by hand", [
        ("The block", r"$x = (1, 2)$, $W_1 = \begin{pmatrix} 1 & -1 \\ 0 & 1 \end{pmatrix}$, ReLU, $W_2 = \begin{pmatrix} 0.5 & 0 \\ 0 & 1 \end{pmatrix}$."),
        ("The side street", r"$xW_1 = (1, \; 1)$, ReLU changes nothing. Times $W_2$: $f(x) = (0.5, \; 1)$."),
        ("Add", r"$x + f(x) = (1.5, \; 3)$."),
        ("Now back", r"The blame $(1, 0)$ arrives. At the plus sign, it's **copied**: once onto the road, and once into the side street."),
        ("The side street", r"$(1, 0)W_2^\top = (0.5, \; 0)$. Through the ReLU: the same. Times $W_1^\top$: $(0.5, \; 0)$."),
        ("Together", r"$(1, 0) + (0.5, 0) = (1.5, \; 0)$. The road has delivered the blame *unchanged*, and the side street has added something.")],
        "Forwards, the plus adds up. Backwards, it copies. That's the whole secret."),
    worked("u-we-nothing", "How hard is it to do nothing?", [
        ("The task", r"A layer is to pass on $x = (2, -1)$ unchanged."),
        ("Without a road: one matrix", r"It has to become exactly $W = \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}$. With 512 features, those are 262,144 numbers, each of which has to have the right value."),
        ("And then the ReLU", r"$\text{ReLU}(2, -1) = (2, 0)$. The second number is lost anyway!"),
        ("A way out with two matrices", r"Store $x$ and $-x$: $\text{ReLU}(2, -1, -2, 1) = (2, 0, 0, 1)$. The second matrix then calculates $2 - 0$ and $0 - 1$. It's possible, but the network has to come up with this by itself."),
        ("With a road", r"$f(x) = 0$. It's enough if *one* of the two matrices is zero."),
        ("Nearly nothing", r"If $W_2$ isn't exactly 0 but only small, the output is *nearly* $x$. Without a road, small weights mean: nearly nothing gets through.")],
        "The same small weights mean 'I destroy everything' without a road, and 'I don't interfere' with one."),
    callout("u-plus", "key-idea", "Why the plus changes everything", r"""
**Without a road**, the blame after $L$ blocks is a *product*: $f_L' \cdot f_{L-1}' \cdots f_1'$. If each factor is $0.5$, $0.001$ is left after 10 blocks.

**With a road**, it's $(1 + f_L') \cdot (1 + f_{L-1}') \cdots (1 + f_1')$. Multiply it out, and the very first term is

$$1.$$

*Whatever the blocks do, one part of the blame reaches the first block completely unchanged.* It no longer has to pass through any matrix or any ReLU.

Could it explode instead? If each $f'$ is $0.1$: $1.1^{10} = 2.6$. Harmless. If each is $1$: $2^{10} = 1{,}024$. So the blocks have to start *small*. More about this in part 4."""),
    viz("u-viz-chain", "What's left of the blame after many blocks?", "function-plot", {
        "x": {"min": 0, "max": 50, "label": "number of blocks"}, "y": {"min": -8, "max": 8, "label": "blame at the front, as a power of 10"},
        "params": [{"name": "s", "min": -0.5, "max": 1, "step": 0.02, "value": 0.1, "label": "slope of one side street"}],
        "functions": [{"expr": "x*log10(abs(s)+0.000001)", "label": "without a road", "color": ORANGE}, {"expr": "x*log10(abs(1+s))", "label": "with a road", "color": PURPLE}, {"expr": "0", "label": "unchanged", "color": GREY, "dashed": True}],
        "instructions": "Without a road, the line is only flat if the slope is exactly 1. With a road, it's flat if the side street does nearly nothing, and that's easy to achieve. What happens with a road at s = 1?"}),
    quick("u-qc-slope", "Three blocks with a road. The slopes of the side streets are 0.5, 0 and −0.5. By which factor is the blame multiplied altogether?", "0.75", r"$1.5 \cdot 1 \cdot 0.5$. Without a road, it would be 0: the middle block alone would have cut the connection."),
    callout("u-many", "definition", "Part 3: Many short networks", r"""
Multiply out the *forward* direction too, with two blocks:

$$x + f_1(x) + f_2\big(x + f_1(x)\big)$$

There are 4 paths from the input to the output: through no block, only through the first, only through the second, or through both. With $L$ blocks, there are $2^L$ paths. A residual network with 54 blocks is like a *crowd of 18 quadrillion* networks of different lengths that share their weights (Andreas Veit and others, 2016).

Most of them pass through about half of the blocks. But the long ones hardly pass on any blame, because each side street makes it smaller. **So what really learns are mostly the short paths**, in the original network with 10 to 34 layers.

Seen this way, the trick isn't "now one can train very deep networks", but "a very deep network now contains many shallow ones"."""),
    compare("u-table-leave", "A strange experiment: after the training, remove one block (15 blocks, digits)", ["Network", "Complete", "Worst case without one block", "Best case without one block"], LEAVE),
    worked("u-we-leave", "What the experiment shows", [
        ("Without a road", "Remove any block, and the network is broken. Of course: block 8 expects exactly what block 7 delivers."),
        ("With a road", "Hardly any effect, *whichever* block is missing. No block is indispensable."),
        ("Why?", r"If one of 15 blocks is removed, half of the paths are left: $\frac{2^{14}}{2^{15}}$. Without a road, there was only *one* path, and it's cut."),
        ("The recipe book again", "Tear out one note in the margin, and the recipe is still usable. Tear out a page from a chain of copies, and it's over."),
        ("People make use of this", "In *stochastic depth*, blocks are left out at random in the training, as in dropout. And large language models are made smaller by throwing out whole blocks.")],
        "A chain is as strong as its weakest link. A road with side streets isn't a chain."),
    fill("u-fill", "Count the paths through 4 blocks", [
        (r"How many paths are there altogether? $2^4 = \;?$", "16"), ("How many of them pass through no block at all?", "1"), ("How many through exactly one?", "4"), (r"How many through exactly two? $\binom42 = \;?$", "6"), ("If one block is removed: how many of the 16 are left?", "8")],
        "1, 4, 6, 4, 1: that's Pascal's triangle. Most of the paths are of medium length."),
    callout("u-start", "definition", "Part 4: How do you start?", r"""
With a road, a new question arises. Each block *adds* something. If $f(x)$ is as large as $x$, the variance doubles in each block: after 10 blocks, the signal is $\sqrt{2^{10}} = 32$ times as loud. Three cures:

1. **Zero at the end of the side street.** The last weights of each block (or the last $\gamma$ of its normalization) start at 0. Then each block does *nothing* at the beginning, and the network is effectively shallow. It gets deeper by itself during the training.
2. **$\frac{1}{\sqrt L}$.** Make the last weights of each of the $L$ blocks smaller by this factor. Then all of them together add the variance 1 (C2.1).
3. **Normalization before the block** (C2.7). Then $f$ gets an input of size 1 each time, and the signal only grows with $\sqrt L$.

In practice, usually the third one together with one of the first two.

**Doesn't the zero cause the twins from C2.1?** No. $W_2 = 0$, but $W_1$ is random. The slope for $W_2$ is (input of $W_2$) times blame, so it's different for each weight. Only $W_1$ has to wait for one step."""),
    worked("u-we-zero", "Zero start: the first two steps", [
        ("Step 1, forwards", r"$W_2 = 0$, so $f(x) = 0$, and out comes $x$."),
        ("Step 1, backwards", r"The slope for $W_2$: $h^\top \cdot \text{blame}$. $h$ isn't 0, so there's a slope ✓. The slope for $W_1$: the blame passes through $W_2 = 0$, so it's 0."),
        ("After step 1", r"$W_2$ has changed a little. $W_1$ is still as it was."),
        ("Step 2", r"Now $W_2 \ne 0$, and the blame reaches $W_1$. From here on, everything learns."),
        ("And if BOTH were 0?", r"Then $h = 0$ and $W_2 = 0$: no slope for anybody, for ever. So never both!")],
        "The last one zero, and the rest random. In the order of the side street: the last matrix before the plus."),
    worked("u-we-size", "If the sizes don't match", [
        ("The problem", r"$x$ has 64 features, and $f(x)$ has 128. You can't add them."),
        ("Solution 1: fill up with zeros", r"$x$ gets 64 zeros. Costs nothing, but half of the road is empty."),
        ("Solution 2: a matrix on the road", r"$xP + f(x)$ with $P$ of the shape $(64, 128)$. Called a *projection*. It's learned."),
        ("But that's a toll station!", r"Yes. So only use it where the size changes. In an image network with 50 layers, that's 4 places, and not 50."),
        ("With pictures", r"If the height and width are halved as well, the road has to do the same: a $1 \times 1$ filter with step size 2 (the later part on computer vision)."),
        ("In transformers", r"This question doesn't arise. All the blocks have the same width from the first to the last. That's one reason for it.")],
        "Keep the width the same for as long as possible. Every change costs a piece of the free road."),
    worked("u-we-loud", "How loud does it get on the road?", [
        ("The start", r"The signal has the variance 1. There are 24 blocks, and each one adds a part that has nothing to do with the signal so far."),
        ("Parts as large as the signal itself", r"Each part has the same variance as what's on the road: $1, 2, 4, 8, \dots$ After 24 blocks: $2^{24} \approx 16.8$ million. The signal is 4,096 times as loud."),
        ("With a norm before each block", r"Now each part has the variance 1, no matter how loud it is on the road: $1 + 24 = 25$. The signal is 5 times as loud."),
        ("With a factor as well", r"Multiplied by $\frac{1}{\sqrt{24}} = 0.204$: each part has the variance $\frac{1}{24}$. Together: $1 + 1 = 2$, so 1.41 times as loud."),
        ("A side effect of the norm", r"In the last block, the road is 5 times as loud as a new part. So late blocks change the *direction* less than early ones.")],
        "Doubling 24 times or adding 24 times: that's the difference between an explosion and a gentle growth."),
    callout("u-order", "note", "What belongs in the side street?", r"""
The original form (2015) had a ReLU *after* the plus: $\text{ReLU}(x + f(x))$. A year later, the same team showed: it's better to keep the road completely free. Today, a block looks like this:

`x + Linear(ReLU(Linear(Norm(x))))`

- **Norm at the front** (pre-norm, C2.7).
- **No activation at the end of the side street.** Otherwise the block could only *add* something positive, and never take anything away. The signal would grow and grow.
- **Dropout,** if at all, in the side street, and not on the road.
- **At the very end of the network** one last norm.

And the side street should have at least *two* layers with an activation in between. With only one matrix, $x + xW = x(I + W)$ would be an ordinary layer with a different start."""),
    worked("u-we-rate", "What the road doesn't protect you from", [
        ("The experiment", "20 blocks with a road and a zero start, without any normalization, trained with plain SGD on the digits. You'll build exactly this in Apply."),
        ("Learning rate 0.02", "Runs calmly, and gets about 92% of the new digits right. One block alone: 89%."),
        ("Blocks left out", "With 12 blocks, every second one was removed after the training. Still 90%! For digits, a few blocks are enough. Don't expect this from a large language model."),
        ("Learning rate 0.05", "After a few steps, the numbers explode."),
        ("Why?", "In each step, *all* 20 blocks change, and their changes add up. So the deeper the network, the smaller the rate has to be."),
        ("With a random start", "Here, 12 blocks already explode, even with a rate of 0.003."),
        ("The way out", "Layer norm before each block, and a warm-up (C2.4). This is why a modern block has both: the road *and* the norm.")],
        "The road solves the problem of the vanishing blame. It doesn't solve the problem of a step that's too large."),
    pitfall("u-pitfall-inplace", "I write `x += f(x)`. That's the same as `x = x + f(x)`, only shorter.", "For the result, yes. But `+=` overwrites the old x in the memory (C3.1). If the way back still needs the old values, PyTorch reports an error, and your own NumPy program doesn't: it silently calculates wrong slopes. And if the caller passed you this x, his data have changed as well. So with the road, always write `x = x + f(x)`."),
    compare("u-table-where", "Part 5: You'll meet the road everywhere", ["Where", "In what form"], [
        ["Image networks (ResNet, ConvNeXt)", "A plus every two to three layers"], ["Transformers", "Two per block: one around the attention, and one around the small network (E1.5)"], ["U-Net, for cutting out objects and for image generators", "Long roads from the front to the back. There, the parts are often put next to each other, and not added"],
        ["DenseNet", "Each layer gets the outputs of *all* the ones before it"], ["LSTM (D2.4)", "A road through *time*: the cell state. Invented as early as 1997"], ["Gradient boosting (B4.3)", "Each tree only learns the residual of those before it. The same idea, without slopes"]]),
    worked("u-we-transformer", "Count the roads in a language model", [
        ("One block", r"`x = x + attention(norm1(x))` and then `x = x + mlp(norm2(x))`. So two side streets, and two plus signs."),
        ("A small model with 12 blocks", r"$12 \cdot 2 = 24$ side streets in a row on *one* road."),
        ("The factor at the start", r"The last matrix of each side street is made smaller by $\frac{1}{\sqrt{24}} = 0.204$. GPT-2 did exactly this: $\frac{1}{\sqrt{2 \cdot \text{blocks}}}$."),
        ("What's on the road?", r"768 numbers for each word. At the very front, they only say which word it is and where it stands."),
        ("And at the very end?", r"The same 768 places, but now they say which word comes *next*. Each of the 24 side streets has added its share."),
        ("How many paths?", r"$2^{24}$, about 17 million.")],
        "If somebody draws a transformer for you, look for the line that runs through from the bottom to the top. That's the road."),
    worked("u-we-time", "A road is also a journey in small steps", [
        ("Look at it once more", r"$x_{t+1} = x_t + f_t(x_t)$."),
        ("Where have you seen this?", r"Gradient descent: $w \leftarrow w - \alpha\nabla L$. A position, plus a small change. Each block is *one step*."),
        ("Many small steps", r"Make the steps smaller and smaller and their number larger and larger. Then you get a *curve*: $\frac{dx}{dt} = f(x, t)$, a differential equation."),
        ("What's that good for?", r"Image generators (diffusion, E3) take random noise and move it step by step along such a curve until it's a picture."),
        ("And for understanding", r"A network with a road doesn't turn a picture into an answer in one jump. It *shifts* it a little in each block, until at the end, the classes lie far apart.")],
        "You can look at the signal after every block, and try to read an answer from it. In language models, you can watch the answer slowly emerging."),
    counter("u-counter", "Deeper isn't automatically better",
            "With residual connections, I can use any depth. So I'll take 100 blocks instead of 5, and it can only get better.",
            "It no longer gets WORSE in training, and that's the achievement. But whether it gets better depends on the task. In our table, one block is as good as thirty, and thirty cost thirty times the time. More depth pays off if there's something to be put together step by step: edges into shapes, shapes into objects, letters into words into meaning. If you have 1,000 rows of a table, two layers are enough. First increase the width and the depth a little, and measure."),
    deeper("u-deeper", "Shattered slopes, reversible networks, and how much a road forgets", r"""
**Shattered slopes.** In deep networks without a road, the slopes of two nearly identical inputs have practically nothing to do with each other: with 50 layers, they look like *white noise*. Then a step that's right for one picture tells you nothing about a neighbouring one. With a road, neighbouring inputs also have similar slopes. This explains the riddle better than vanishing slopes do: the blame does arrive, but it's contradictory.

**The landscape.** If you draw a cross-section through the loss of a deep network without a road, you see a wild mountain range. With a road, you see a smooth bowl. These pictures (Hao Li and others, 2018) are famous, but they only show two of several million directions.

**Reversible networks.** Divide $x$ into two halves: $a' = a + f(b)$, $b' = b + g(a')$. From $(a', b')$, you can calculate $(a, b)$ back exactly. So you don't have to store any intermediate values for the way back: memory doesn't grow with the depth any more (compare the checkpoints in A4.7).

**A gate on the road.** *Highway networks* (2015, a few months before ResNet) had $x(1 - t) + f(x)t$ with a learned gate $t$. The simpler version without a gate won. Recently, more refined roads have been tried out, such as several parallel ones that exchange with each other.

**The road as a shared notebook.** In a language model, the road is often seen as a notebook of fixed width: each block reads from it and writes something into it. There's only room for about as many independent notes as the width allows. Part of the research into *what goes on inside* a language model consists in deciphering these notes."""),
    summary(["Without a road, deeper networks become worse, even on the training data. Doing nothing is hard for a layer to learn.", "With x + f(x), a block only has to learn the change. Doing nothing now means: f = 0.", "The plus copies the blame. So one part always reaches the front unchanged.", "A network with a road is like many networks of different lengths. No single block is indispensable.",
             "Start the last matrix of each side street at 0 (or small). The norm comes first, and nothing belongs on the road.", "Depth does no harm any more. Whether it helps depends on the task."],
            [r"\text{out} = x + f(x)", r"\frac{\partial\,\text{out}}{\partial x} = 1 + f'(x)", r"2^L \text{ paths}"]),
]

REINFORCE = ([
    trace_block("r-trace", "Two blocks with a road, there and back", TRACE, ["The input.", "The side street of the first block: half of x.", "2 + 1", "The side street of the second block takes something away.", "3 − 0.6", "Blame through block 2: the road, plus the side street.", "Blame through block 1.", "All together: 1.2. Check: 2.4 / 2 = 1.2 ✓", "Without a road, only this would be left."], [(2, "x"), (4, "x"), (7, "slope")]),
    runnable("r-code-back", "How much of the blame reaches the front?", CODE_BACK),
    runnable("r-code-paths", "18 quadrillion paths", CODE_PATHS, ()),
    runnable("r-code-work", "The way you'd do it at work: no road, a road, and a road with a zero start", CODE_WORK, ("numpy", "scikit-learn")),
    spot("Find the flaw", [r"A residual block calculates $x + f(x)$, with $f(x) = W_2\,\text{ReLU}(W_1x)$.", r"So that it does nothing at the beginning, $W_2$ is started at 0.", r"To be on the safe side, $W_1$ is also started at 0.", r"On the way back, the blame passes the block on the road."], 2,
         r"If both are 0, then $\text{ReLU}(W_1x) = 0$, so the slope for $W_2$ is 0. And the blame for $W_1$ passes through $W_2 = 0$, so that's 0 as well. The block stays dead for ever. The network still learns (thanks to the road!), but as if this block didn't exist. That's why nobody notices it."),
    matching("What belongs together?", [("x + f(x)", "residual block"), ("The x that passes by f", "skip connection"), ("Deeper, and worse even on the training data", "degradation problem"), ("A matrix on the road because the sizes differ", "projection"), ("Leave out blocks at random in the training", "stochastic depth")],
             "The first two are the solution, the third is the problem, and the last two come up when building."),
    cards([("What does a residual block have to learn?", "Only what's to be different: f(x) = h(x) − x."), ("What does the plus do on the way back?", "It copies the blame: once onto the road, once into the side street."), ("How does a block do nothing?", "f(x) = 0. So: small weights."), ("How many paths do L blocks have?", "2 to the power of L."),
           ("Which matrix starts at 0?", "The last one in the side street. Never both."), ("What belongs on the road?", "Nothing. No norm, no activation, no dropout."), ("What happens if you remove one block after the training?", "With a road: hardly anything. Without one: the network is broken.")]),
    explain("In 3–5 sentences, explain to a friend why `x + f(x)` instead of `f(x)` makes very deep networks trainable.", "Without the x, each layer has to rebuild the whole signal, and if only one of them does it badly, everything behind it gets rubbish. With x + f(x), the signal always passes through unchanged, and each block only adds a correction. A block that has nothing to contribute simply leaves its weights close to 0. On the way back, the plus copies the blame, so one part of it reaches the first layers without passing through any matrix. So nothing vanishes, and additional layers do no harm.",
            ["Each block only learns a correction", "Doing nothing is easy: f = 0", "On the way back, the blame is passed on unchanged along the road", "So the depth does no harm any more"]),
], practices([
    ("calculator", r"Four blocks, and the slopes of the side streets are $0.2, \; -0.4, \; 0.1, \; 0.5$. (a) By which factor does the blame arrive at the front, with a road and without? (b) The third block dies: its slope becomes 0. What changes in both cases? (c) How many of the 16 paths pass through the second block? (d) Each side street adds a part with the variance 1 to the signal, which starts with the variance 1. How loud is the signal after 99 blocks? And if each of them starts smaller by the factor $\frac{1}{\sqrt{99}}$?",
     r"""**(a)** With a road: $1.2 \cdot 0.6 \cdot 1.1 \cdot 1.5 = 1.188$. Without: $0.2 \cdot (-0.4) \cdot 0.1 \cdot 0.5 = -0.004$.

**(b)** With a road: $1.2 \cdot 0.6 \cdot 1 \cdot 1.5 = 1.08$. Hardly any change. Without: $0$. The first two blocks never learn anything again.

**(c)** Half of them: 8. For each path, the block is either in it or not.

**(d)** Variance $1 + 99 = 100$, so the signal is 10 times as loud. With $\frac{1}{\sqrt{99}}$: each block adds the variance $\frac{1}{99}$, together 1. So the variance is 2, and the signal $1.41$ times as loud. That's harmless, and it's so *independently of the depth*."""),
    ("help", "A student has rebuilt a network with 40 layers, *with* skip connections. But it learns just as badly as the one without. His block: `h = relu(bn(linear1(x))); h = relu(bn(linear2(h))); return relu(bn(x + h))`. What's unfavourable about it? Rewrite the block, and give a reason for each change. How would you check within one minute whether the road is really free?",
     r"""**What's unfavourable:**

1. **`bn(x + h)` on the road.** After each block, the whole signal is normalised, so the road has a toll station (C2.7). With 20 blocks, 20 divisions.
2. **`relu(...)` on the road.** Everything negative is cut off after each block. On the way back, the blame for these places is 0. Half of the road is closed!
3. **`relu` at the end of the side street.** $h$ is never negative. So a block can only *add* something, and never correct anything downwards. The signal grows from block to block.

All in all: in fact, there isn't any road here. It's called a skip connection, but every block goes over the whole signal again.

**Rewritten:**

```
def forward(x):
    h = linear1(relu(bn1(x)))
    h = linear2(relu(bn2(h)))
    return x + h
```

- Normalization and activation *before* the matrices, in the side street.
- After `linear2`, nothing more: positive and negative corrections are possible.
- On the road: only the plus.
- In addition: `linear2` starts at 0, and there's one last `relu(bn(x))` after all the blocks.

**The check in one minute:** set all the `linear2` to 0. Then *exactly the input* of the first block has to come out at the last one: `torch.equal(x_in, x_out)`. With the old block, this is not the case. With the new one, it is.

And backwards: the slope at the input of the first block has to be exactly equal to the one at the output of the last block."""),
    ("help", "A company has a language model with 32 blocks, which is too slow for a phone. Somebody proposes: *\"Thanks to the skip connections, no block is indispensable. Let's just throw out every second one.\"* What's right about that, and what isn't? How would you proceed if you were to make it faster by a third?",
     r"""**What's right:** if you remove *one* block, the others still get a sensible signal. Half of the paths remain. That's the experiment from part 3.

**What isn't:** *one* is not *sixteen*. If you remove 16 of 32 blocks, only $\frac{1}{2^{16}}$ of the paths are left: one in 65,000. And these are the shortest ones. In experiments, the error grows steadily with each block that's removed, and at some point rapidly. In addition, the blocks aren't equally important: in language models, the first few and the very last are often much more important than those in between.

**How I'd proceed:**

1. **Measure which ones hardly matter.** For each block $k$: how much does $x$ change through it? (Size of $f_k$, divided by the size of $x$.) And: how does the loss on 1,000 texts change if I skip *only it*? That's 32 short measurements.
2. **Remove the least important ones,** not every second one, until a third is gone. I expect that many of them lie in the rear half, but not at the very end.
3. **Measure again after each one or two blocks.** The importance changes when neighbours are missing.
4. **Then train a little further.** The remaining blocks have to get used to the gaps. This usually brings back a large part of the loss, and is *much* cheaper than training a new model.
5. **Compare with the alternatives:** half the precision (numbers with 4 or 8 bits), which often makes a model 2 to 4 times smaller with hardly any loss, and no block has to go. Or train a small model with the large one as a teacher. I'd actually try the precision *first*.

**And measure the right thing:** not only the loss, but the tasks for which it's used. It often happens that the average hardly changes, but a certain ability (calculating, a rare language) disappears completely."""),
    ("help", "**An open problem. There's no recipe this time.** You're to design a network that improves old photographs of a city archive: remove scratches, sharpen faces, and refresh faded colours. Input and output are pictures of the same size. Where would you use the idea from this chapter, in the large and in the small? What should your network do with a photo that's already perfect? Which dangers do you see with pictures of real people, and how would you recognise them?",
     r"""There isn't only one right answer. A good one contains these thoughts:

**1. In the large: the whole network is *one* residual block.** Output = input + network(input). The network doesn't have to paint the whole photo, but only the *change*: here a scratch away, there a bit more contrast. For 95% of the pixels, the right answer is "nothing". That's far easier than drawing a face from scratch. If the last layer starts at 0, the network returns the original photo on the first day, and can only improve it from there.

**2. In the small:** blocks with a road inside. And long roads from the front to the back (as in a U-Net): in the middle, the network looks at the picture in a reduced size, in order to understand *what* it is. For the fine details, it needs the original size. These details travel along a long road past the middle.

**3. A perfect photo** has to come out unchanged. That's a wonderful test! And with a road, the network can really do it. So: put perfect photos into the training, with themselves as the target. If it *always* improves something, it's learned a style, and not a repair.

**4. The training data.** Pairs are needed: damaged and whole. Nobody has those for old photos. So take good photos, and damage them artificially: scratches, fading, blur, paper structure. The more similar these are to the real damage, the better. I'd look at 200 real photos with the archivist, and make a list of the kinds of damage.

**5. The danger: it invents things.** When sharpening a blurred face, the network doesn't know who it is. It puts in what was *typical* in the training data. What comes out may be a convincing face of a person who never existed. In an archive, that's a falsification of history. If most of the training faces had a light skin, it might make people lighter. Text on a shop sign becomes other text.

**How do I recognise it?**
- *Show the difference picture* (output − input). Here, the architecture helps: it's simply $f(x)$! Where the correction is large, a human has to look.
- Limit the size of the correction. Scratches may be replaced, and faces only changed a little.
- Take photos of known people, damage them, restore them, and ask people who know them: *\"Is that her?\"* Separately by age, sex, skin colour.

**6. My rules for the archive:** the original is always kept, and always shown next to it. The restored version carries a visible note. Faces are only sharpened if somebody has explicitly asked for it. And the archivist has a slider: from 0 (original) to 1 (all corrections), $x + s \cdot f(x)$.

This slider is free, by the way. With a road, you simply multiply the side street.

If you had the idea that the whole network is a correction, you've understood the chapter. If you drew the boundary at the faces, you've understood your responsibility."""),
]))
assert near(1.2 * 0.6 * 1.1 * 1.5, 1.188, 0.0001) and near(1.2 * 0.6 * 1.5, 1.08, 0.0001)

PRACTICE = (maths([
    (r"$x = 3$ and $f(x) = -0.5x$. What does the residual block deliver?", "1.5", 0.001, r"$3 - 1.5$"),
    (r"And by which factor is the blame multiplied in this block?", "0.5", 0.001, r"$1 - 0.5$"),
    (r"10 blocks, and each side street has the slope $0.05$. By which factor does the blame arrive at the front? (2 decimals)", "1.63", 0.006, r"$1.05^{10}$"),
    (r"How many paths does a network with 10 blocks have?", "1024", 0.001, r"$2^{10}$"),
    (r"How many of them pass through exactly 3 blocks?", "120", 0.001, r"$\binom{10}{3}$"),
    (r"A network has 12 blocks, each with two matrices, and one layer each at the beginning and the end. How many layers with weights does it have?", "26", 0.001, r"$24 + 2$"),
    (r"You have 64 blocks. By which factor do you make the last weights of each one smaller, so that all of them together add the variance 1?", "0.125", 0.0001, r"$\frac{1}{\sqrt{64}}$"),
    (r"A block goes from width 100 to width 300, with a matrix on the road (no bias). How many additional numbers does this cost?", "30000", 0.001, r"$100 \cdot 300$"),
    (r"The block should deliver $h(x) = 1.1x$. What does $f$ have to learn for $x = 20$?", "2", 0.001, r"$22 - 20$"),
]), coding([
    ("Write `residual(x, blocks, skip=())`: `blocks` is a list of functions. Each block adds its result to `x`. Blocks whose number is in `skip` are left out. `x` is a list of numbers, and mustn't be changed.",
     "def residual(x, blocks, skip=()):\n    # TODO\n    pass\n\ndouble = lambda x: [2 * v for v in x]\nprint(residual([1, 2], [double, double]))",
     "def residual(x, blocks, skip=()):\n    x = list(x)\n    for i, f in enumerate(blocks):\n        if i not in skip:\n            x = [a + b for a, b in zip(x, f(x))]\n    return x\n\ndouble = lambda x: [2 * v for v in x]\nprint(residual([1, 2], [double, double]))",
     "_d = lambda x: [2 * v for v in x]\n_z = lambda x: [0 for v in x]\nassert residual([1, 2], [_d, _d]) is not None, 'nothing is returned yet'\nassert residual([1, 2], [_d, _d]) == [9, 18]\nassert residual([5, 7], [_z] * 50) == [5, 7], '50 blocks that do nothing: the input comes through'\nassert residual([1, 2], [_d, _z, _d], skip={0, 2}) == [1, 2]\n_x = [1, 2]; residual(_x, [_d]); assert _x == [1, 2], 'the input must not be changed'",
     ["Add element by element with `zip`.", "Work with a new list in each step."]),
    ("Write `path_lengths(depth)`: a list with the number of paths through 0, 1, 2, ... blocks. Then `mean_length(depth, strength)`: if each side street passes on the share `strength` of the blame, how many blocks does the blame pass through on average? (Weight each path with `strength` to the power of its length.) Round to 2 decimals.",
     "def path_lengths(depth):\n    # TODO\n    pass\n\ndef mean_length(depth, strength):\n    # TODO\n    pass\n\nprint(path_lengths(4), mean_length(4, 1))",
     "def path_lengths(depth):\n    row = [1]\n    for _ in range(depth):\n        row = [a + b for a, b in zip([0] + row, row + [0])]\n    return row\n\ndef mean_length(depth, strength):\n    weights = [n * strength ** k for k, n in enumerate(path_lengths(depth))]\n    return round(sum(k * w for k, w in enumerate(weights)) / sum(weights), 2)\n\nprint(path_lengths(4), mean_length(4, 1))",
     "assert path_lengths(4) is not None and mean_length(4, 1) is not None, 'nothing is returned yet'\nassert path_lengths(4) == [1, 4, 6, 4, 1] and path_lengths(0) == [1]\nassert mean_length(4, 1) == 2.0, 'without a loss, on average half of the blocks'\nassert mean_length(50, 0.25) == 10.0, 'the long paths hardly count'",
     ["Pascal's triangle: each row comes from the one before it.", "Weighted mean: the sum of k times weight, divided by the sum of the weights."]),
    ("Write `blame(slopes, road)`: the list of the slopes of all the side streets. Return a list: how large is the blame *in front of* each block (starting with the first block), if it's 1 at the end? With `road=True`, the road is there. Round to 4 decimals.",
     "def blame(slopes, road):\n    # TODO\n    pass\n\nprint(blame([0.5, 0.0, -0.5], True))",
     "def blame(slopes, road):\n    out, d = [], 1.0\n    for s in reversed(slopes):\n        d = d * s + (d if road else 0)\n        out.append(round(d, 4))\n    return out[::-1]\n\nprint(blame([0.5, 0.0, -0.5], True))",
     "assert blame([0.5, 0.0, -0.5], True) is not None, 'nothing is returned yet'\nassert blame([0.5, 0.0, -0.5], True) == [0.75, 0.5, 0.5]\nassert blame([0.5, 0.0, 0.5], False) == [0.0, 0.0, 0.5], 'without a road, a dead block cuts everything in front of it off'\nassert blame([], True) == []\nassert blame([0.1] * 10, True)[0] == 2.5937",
     ["Go from back to front.", "With a road: `d * s + d`. Turn the list round at the end."]),
]), concepts([
    ("What was surprising about the experiment with 20 and 56 layers?", ["The deeper one was slower", "The deeper one needed more memory", "The deeper one was worse even on the training data, although it could do everything that the shallower one can", "Both were equally good"], 2, "So it isn't learning by heart. The good solution exists, but it isn't found."),
    ("Why shouldn't there be a ReLU at the end of the side street?", ["Because it would be too slow", "Because then the block could only ever add something positive", "Because the slope would explode", "Because ReLU doesn't work with a plus"], 1, "Corrections have to be possible in both directions. Otherwise the signal grows with each block."),
    ("After the training, you remove one of 15 residual blocks, and the accuracy falls from 97% to 96%. Why so little?", ["Half of all the paths are still there, and the other blocks still get a similar signal", "The block was broken", "The network has learned by heart", "Because of the normalization"], 0, "Without a road, there's only one single path, and it would be interrupted."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "What does a residual connection achieve? Select all.", [0, 2, 3], "It doesn't reduce the number of weights.", {"options": ["A block only has to learn the change", "The network has fewer weights", "One part of the blame reaches the front without passing through a matrix", "A block can easily do nothing", "There's no need for a learning rate"]}),
    ("numerical", "Numerical", r"$x = 10$, $f(x) = -3$. What comes out of the block?", "7", r"$10 - 3$.", {"tolerance": 0.001}),
    ("true-false", "Theory", "With residual connections, a network with 100 blocks is always better than one with 10.", 1, "False: it just doesn't get worse in training any more. Whether the depth helps depends on the task.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", r"The slopes of three side streets are $1, \; 1, \; 1$. By which factor does the blame grow with a road?", "8", r"$2^3$. That's why the blocks should start small.", {"tolerance": 0.001}),
    ("mcq", "Practical", "How do you start the weights of a residual block `x + W2·relu(W1·x)`?", 1, "Then the block does nothing at the beginning, but $W_2$ gets a slope at once.", {"options": ["Both at 0", "W1 random (He), W2 at 0", "W1 at 0, W2 random", "Both at 1"]}),
    ("numerical", "Numerical", "6 blocks with a road. How many paths pass through block 4?", "32", r"Half of $2^6 = 64$.", {"tolerance": 0.001}),
    ("debugging", "Coding", "In this network, the depth still does harm. What's wrong?", 3, "The ReLU stands on the road. It cuts off everything negative after each block, in both directions.", {"code": "def block(x):\n    h = W2 @ relu(W1 @ norm(x))\n    return relu(x + h)", "options": ["The norm is in the wrong place", "W1 and W2 are the wrong way round", "The x has to be normalised as well", "The relu after the addition"]}),
    ("interpretation", "Practical", "In a trained network with 40 residual blocks, the side streets of blocks 28 to 38 change the signal by less than 0.1%. What does this tell you?", 2, "They've learned to do nothing. That's allowed, and it's a hint for making the network smaller.", {"options": ["The network is broken", "The training has to be repeated", "These blocks contribute hardly anything, and could be tried without", "The learning rate was too high"]}),
    ("ordering", "Coding", "Bring the parts of a modern block into the right order.", [2, 0, 3, 1], "Norm, two matrices with an activation in between, and at the end, the plus.", {"items": ["First matrix and ReLU", "Add to the unchanged x", "Normalise (a copy of x)", "Second matrix, no activation afterwards"]}),
    ("interview", "Intuition", "An interviewer asks: *\"Why do residual connections help, and how would you implement a residual block?\"* Write your answer, then tick the points you covered.",
     ["Degradation problem: deeper plain networks have a higher TRAINING error, so it isn't overfitting", "The block learns a residual; the identity is easy to represent (f = 0)", "Gradient: 1 + f', so an unobstructed path to the early layers", "Implementation: pre-norm, no activation on the path, last layer of the branch initialised to zero or scaled by 1/√L, projection when shapes change", "Ensemble view: many paths of different lengths; removing a block hardly hurts"], "If you can also name where it appears in a transformer (twice per block), you've linked it to what most teams work with today.", {}),
])

STARTER = '''import numpy as np


class Block:
    """X + relu(X @ W1) @ W2"""
    def __init__(self, rng, n, zero=True):
        # TODO: self.W1: normal random numbers with the variance 2 / n, shape (n, n)
        #       self.W2: zeros, or (if zero is False) random with the variance 1 / n
        pass

    def forward(self, X):
        # TODO: keep what backward needs. X itself must not be changed
        pass

    def backward(self, blame):
        # TODO: calculate the slopes self.d1 and self.d2 (for W1 and W2), and return the blame for X.
        # The plus COPIES the blame: once onto the road, and once into the side street
        pass


class ResNet:
    def __init__(self, rng, inputs, n, depth, classes, zero=True):
        self.start = (2 / inputs) ** 0.5 * rng.normal(size=(inputs, n))
        self.blocks = [Block(rng, n, zero) for _ in range(depth)]
        self.end = 0.1 * (1 / n) ** 0.5 * rng.normal(size=(n, classes))

    def forward(self, X, skip=()):
        # TODO: X @ start, then all the blocks (except those whose number is in skip), then @ end. Return the scores
        pass

    def step(self, X, y, rate):
        # TODO: one step of gradient descent with softmax and cross-entropy for ALL the weights. Return the loss before the step
        pass


def paths(depth):
    # TODO: a list: how many paths pass through 0, 1, 2, ..., depth blocks?
    pass


# ---- the demo ----
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
X = (X - X.mean()) / X.std()


def train(depth, zero=True, steps=250, rate=0.02):
    net, rng = ResNet(np.random.default_rng(0), 64, 48, depth, 10, zero), np.random.default_rng(1)
    with np.errstate(all="ignore"):
        for _ in range(steps):
            j = rng.integers(0, 1200, 64)
            loss = net.step(X[j], y[j], rate)
            if loss is None or not np.isfinite(loss):
                return net, None
    return net, loss


right = lambda net, skip=(): (net.forward(X[1200:], skip).argmax(axis=1) == y[1200:]).mean()
_net, _loss = train(1, steps=1)
if _loss is not None:
    for depth in (1, 5, 20):
        cells = []
        for zero in (False, True):
            net, loss = train(depth, zero)
            cells.append("explodes" if loss is None else f"{right(net):.0%}")
        print(f"{depth:>2} blocks:  random start {cells[0]:>8}   zero start {cells[1]:>5}")
    net, _ = train(12)
    print(f"12 blocks, complete: {right(net):.0%}")
    print("one block left out  :", " ".join(f"{right(net, {k}):.0%}" for k in range(12)))
    print(f"six left out        : {right(net, set(range(0, 12, 2))):.0%}")
'''
M1 = """import numpy as np
_g = np.random.default_rng(0)
_b = Block(_g, 200)
assert hasattr(_b, 'W1') and hasattr(_b, 'W2'), 'Block needs W1 and W2'
assert abs(_b.W1.std() / 0.1 - 1) < 0.03 and not _b.W2.any(), 'W1 with the variance 2 / n, and W2 all zeros'
assert abs(Block(_g, 200, zero=False).W2.std() / (1 / 200) ** 0.5 - 1) < 0.03
_X = _g.normal(size=(3, 200))
_o = _b.forward(_X)
assert _o is not None, 'forward returns nothing yet'
assert np.array_equal(_o, _X), 'with a zero start, the block does nothing'
_b = Block(_g, 2)
_b.W1, _b.W2 = np.array([[1.0, -1], [0, 1]]), np.array([[0.5, 0], [0, 1.0]])
_x = np.array([[1.0, 2.0]])
assert np.allclose(_b.forward(_x), [[1.5, 3.0]]) and np.allclose(_x, [[1, 2]]), 'the example from the chapter'
_r = _b.backward(np.array([[1.0, 0.0]]))
assert _r is not None, 'backward returns nothing yet'
assert np.allclose(_r, [[1.5, 0.0]]), 'the road passes the blame on unchanged, and the side street adds its part'
assert np.allclose(_b.d2, [[1, 0], [1, 0]]) and np.allclose(_b.d1, [[0.5, 0], [1.0, 0]]), 'the slopes of W2 and W1'"""
M2 = """import numpy as np
_g = np.random.default_rng(3)
_X, _y = _g.normal(size=(6, 5)), np.array([0, 1, 2, 0, 1, 2])
def _loss(n):
    S = n.forward(_X); S = S - S.max(axis=1, keepdims=True)
    return float((np.log(np.exp(S).sum(axis=1)) - S[np.arange(6), _y]).mean())
_n = ResNet(np.random.default_rng(0), 5, 7, 3, 3, zero=False)
_s = _n.forward(_X)
assert _s is not None, 'forward returns nothing yet'
assert _s.shape == (6, 3)
_m = ResNet(np.random.default_rng(0), 5, 7, 3, 3, zero=False)
_m.blocks = [_m.blocks[1]]
assert np.allclose(_n.forward(_X, skip={0, 2}), _m.forward(_X)), 'skip: these blocks are left out'
_before = _loss(_n)
_old = [_n.start.copy(), _n.end.copy()] + [w.copy() for b in _n.blocks for w in (b.W1, b.W2)]
_r = _n.step(_X, _y, 1e-3)
assert _r is not None, 'step returns nothing yet'
assert abs(_r - _before) < 1e-6, 'step returns the loss BEFORE the step'
_new = [_n.start, _n.end] + [w for b in _n.blocks for w in (b.W1, b.W2)]
def _put(n, ws):
    n.start, n.end = ws[0], ws[1]
    for k, b in enumerate(n.blocks): b.W1, b.W2 = ws[2 + 2 * k], ws[3 + 2 * k]
_h = 1e-5
for _k, _name in enumerate(['start', 'end'] + [f'block {b}, W{w}' for b in range(3) for w in (1, 2)]):
    _c = [w.copy() for w in _old]; _c[_k][1, 1] += _h; _put(_m2 := ResNet(np.random.default_rng(0), 5, 7, 3, 3, zero=False), _c); _p = _loss(_m2)
    _c[_k][1, 1] -= 2 * _h; _q = _loss(_m2)
    assert abs((_old[_k][1, 1] - _new[_k][1, 1]) / 1e-3 - (_p - _q) / (2 * _h)) < 1e-4, f'the slope for {_name} is not right'"""
M3 = """import numpy as np
assert paths(4) is not None, 'paths returns nothing yet'
assert list(paths(4)) == [1, 4, 6, 4, 1] and list(paths(0)) == [1]
assert sum(paths(20)) == 2 ** 20
_g = np.random.default_rng(1)
_X = _g.normal(size=(90, 8)); _y = (_X[:, 0] > 0).astype(int) + (_X[:, 1] > 0).astype(int)
_n = ResNet(np.random.default_rng(0), 8, 32, 30, 3)
_l = [_n.step(_X, _y, 0.02) for _ in range(150)]
assert abs(_l[0] - np.log(3)) < 0.15, 'with a zero start, the first loss should be close to ln 3'
assert _l[-1] < 0.35 * _l[0], 'a network with 30 blocks should learn this task without any trouble'"""

write_chapter(MODULE, "td-residual", SLUG, "Residual Connections", [
    ("residual block", "A part of a network that adds something to its input instead of replacing it.", r"x + f(x)"),
    ("skip connection", "The path on which x passes by the block unchanged. Also called a shortcut."),
    ("degradation problem", "Deeper networks without skip connections become worse, even on the training data."),
    ("zero initialization", "The last matrix of each side street starts at 0, so that a block does nothing at the beginning."),
    ("projection", "A matrix on the skip connection, for when input and output have different sizes."),
    ("stochastic depth", "Leaving out whole blocks at random during the training."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, """
**A network with 20 blocks, built by hand,** and it learns. Without normalization and without a clever optimizer, only with the road and the right start.

1. `Block`: there and back. Remember: the plus copies the blame.
2. `ResNet`: many blocks, and one step of training. The tests check every kind of weight with tiny steps.
3. `paths`: how many ways lead through your network? And then it has to learn with 30 blocks.

Then read the output. What does the start at zero bring? And what happens if you pull out one block, or six? Then build in a ReLU after the plus, and watch what becomes of the 20 blocks.""", STARTER, [
    ("Only the change", "One block, forwards and backwards.", M1), ("Twenty of them", "The whole network, and a training step.", M2), ("Many paths", "Count the paths, and train 30 blocks.", M3)]))
