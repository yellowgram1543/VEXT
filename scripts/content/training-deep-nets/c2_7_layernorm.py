"""
Generates C2.7 "Layer Norm and RMSNorm" (in our own words).

Run from the repo root (needs torch and scikit-learn for the measured tables):
    python3 scripts/content/training-deep-nets/c2_7_layernorm.py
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

MODULE, SLUG = "training-deep-nets", "07-layer-norm-and-rmsnorm"
data = lab.digits()
pct = lambda v: f"{100 * v:.0f}%"


class RMS(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.g = nn.Parameter(torch.ones(n))

    def forward(self, x):
        return self.g * x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()


class Block(nn.Module):
    def __init__(self, n, norm, place):
        super().__init__()
        self.a, self.b, self.place = nn.Linear(n, n), nn.Linear(n, n), place
        self.norm = norm(n) if norm else nn.Identity()

    def forward(self, x):
        f = lambda z: self.b(F.relu(self.a(z)))
        return self.norm(x + f(x)) if self.place == "post" else x + f(self.norm(x))


def blocks(depth, norm, place, n=64):
    return nn.Sequential(nn.Linear(64, n), *[Block(n, norm, place) for _ in range(depth)], norm(n) if norm and place == "pre" else nn.Identity(), nn.Linear(n, 10))


STACK = []
for name, norm in (("nothing", None), ("batch norm", nn.BatchNorm1d), ("layer norm", nn.LayerNorm), ("RMSNorm", RMS)):
    STACK.append([name] + [pct(lab.race(lambda: lab.mlp(depth=10, norm=norm), lab.MOMENTUM, data, 5, (lr,))[2][-1]) for lr in (0.01, 0.03, 0.1)])
print("stack", *STACK, sep="\n")
PLACE = []
for name, norm, place in (("nothing", None, "pre"), ("layer norm afterwards (post)", nn.LayerNorm, "post"), ("layer norm before (pre)", nn.LayerNorm, "pre"), ("RMSNorm before (pre)", RMS, "pre")):
    PLACE.append([name] + [pct(lab.race(lambda: blocks(20, norm, place), lab.ADAM, data, 5, (lr,))[2][-1]) for lr in (0.001, 0.003, 0.01, 0.03)])
print("place", *PLACE, sep="\n")

# by hand
assert near(0.7071 ** 12, 0.0156, 0.0001) and near(1 / math.sqrt(13), 0.277, 0.001)
x = np.array([1.0, 3, 5, 7])
assert near((x ** 2).mean(), 21) and near(21 ** 0.5, 4.583, 0.001) and np.allclose(x / 21 ** 0.5, [0.218, 0.655, 1.091, 1.528], atol=0.001)
y = np.array([3.0, 4.0])
r = math.sqrt(12.5)
D = np.array([1.0, 0.0])
back = (D - y * (y * D).mean() / r ** 2) / r
assert near(r, 3.536, 0.001) and np.allclose(back, [0.181, -0.136], atol=0.001) and near(back @ y, 0, 1e-9)

TRACE = """x = [3.0, 4.0, 0.0, 0.0]
mean = sum(x) / 4
variance = sum((v - mean) ** 2 for v in x) / 4
layer = round((x[1] - mean) / variance ** 0.5, 3)
mean_square = sum(v * v for v in x) / 4
rms = round(x[1] / mean_square ** 0.5, 3)
zero_layer = round((x[2] - mean) / variance ** 0.5, 3)
zero_rms = x[2] / mean_square ** 0.5"""

CODE_AXES = """import numpy as np
rng = np.random.default_rng(0)
X = rng.normal(size=(4, 6)) * np.array([[1], [1], [1], [100]]) + 5          # 4 examples, 6 features. The last one is very loud
norm = lambda X, axis: (X - X.mean(axis=axis, keepdims=True)) / np.sqrt(X.var(axis=axis, keepdims=True) + 1e-5)

print('spread per example, before    :', X.std(axis=1).round(1))
print('batch norm, per example       :', norm(X, 0).std(axis=1).round(1))
print('layer norm, per example       :', norm(X, 1).std(axis=1).round(1))

print('remove the loud example. Do the others change?')
print('   batch norm:', not np.allclose(norm(X, 0)[:3], norm(X[:3], 0)), '  layer norm:', not np.allclose(norm(X, 1)[:3], norm(X[:3], 1)))

T = rng.normal(size=(2, 3, 8))                                # 2 sentences, 3 words, 8 features
for name, axis, meant in (('batch norm', (0, 1), 'one mean per feature'), ('layer norm', -1, 'one mean per WORD'), ('wrong      ', (1, 2), 'one mean per sentence: words influence each other')):
    print(f'{name:<11} over axis {str(axis):<7} -> {T.mean(axis=axis).size:>2} means: {meant}')"""

CODE_ROAD = """import numpy as np
rng = np.random.default_rng(0)
n, depth = 64, 60
blocks = [(rng.normal(size=(n, n)) * (2 / n) ** 0.5, rng.normal(size=(n, n)) * (1 / n) ** 0.5) for _ in range(depth)]
rms = lambda X: X / np.sqrt((X ** 2).mean(axis=1, keepdims=True) + 1e-6)
size = lambda X: np.sqrt((X ** 2).mean())

def go(place):                                                # the signal there, and the blame back
    X, kept = rng.normal(size=(200, n)), []
    sizes = [size(X)]
    for W1, W2 in blocks:
        Z = rms(X) if place == 'pre' else X
        H = Z @ W1
        out = X + np.maximum(0, H) @ W2
        kept.append((X, Z, H > 0, out))
        X = rms(out) if place == 'post' else out
        sizes.append(size(X))
    D = rng.normal(size=(200, n))
    first = size(D)
    def back(D, A):                                           # back through rms: remove the part along A, divide by its size
        r = np.sqrt((A ** 2).mean(axis=1, keepdims=True) + 1e-6)
        return (D - A * (A * D).mean(axis=1, keepdims=True) / r ** 2) / r
    for (X, Z, on, out), (W1, W2) in zip(kept[::-1], blocks[::-1]):
        if place == 'post': D = back(D, out)
        inner = ((D @ W2.T) * on) @ W1.T
        D = D + (back(inner, X) if place == 'pre' else inner)
    return sizes, size(D) / first

print('60 blocks           signal after block 1, 20, 60          blame at the front / at the end')
for place in ('none', 'post', 'pre'):
    s, b = go(place)
    print(f'{place:<16} {s[1]:>10.2g} {s[20]:>10.2g} {s[60]:>10.2g} {b:>24.2g}')"""

CODE_WORK = """import numpy as np
rng = np.random.default_rng(0)
# sentences of different lengths, filled up with zeros. Each word has 8 features
lengths = [7, 3, 5]
X = np.zeros((3, 7, 8))
for i, n in enumerate(lengths): X[i, :n] = rng.normal(2, 1, size=(n, 8))

layer = lambda X: (X - X.mean(-1, keepdims=True)) / np.sqrt(X.var(-1, keepdims=True) + 1e-5)
batch = lambda X: (X - X.mean((0, 1))) / np.sqrt(X.var((0, 1)) + 1e-5)

longer = np.concatenate([X, np.zeros((3, 20, 8))], axis=1)    # the same sentences, filled up to 27 places
for name, f in (('layer norm', layer), ('batch norm', batch)):
    print(f'{name}: does the first word change if more empty places are added?', not np.allclose(f(X)[0, 0], f(longer)[0, 0]))

print('one word at a time, as when writing a text: same result with layer norm?', np.allclose(layer(X)[0, 2], layer(X[0:1, 2:3])[0, 0]))

half = np.float16
x = np.array([0.0003, -0.0002, 0.0001, 0.0002], dtype=half)   # small numbers with half precision
print('squares with float16:', (x * x)[:3], '-> rounded to 0 or nearly so')
for eps in (1e-5, 1e-8):
    print(f'eps {eps}: as float16 it is {half(eps)}', '-> division by nearly 0!' if half(eps) == 0 else '')"""

UNDERSTAND = [
    story("Every Musician for Himself", r"""
The orchestra is back. This time, they're playing in six different courtyards, and each musician is alone.

"My boxes don't work any more," says the sound technician. "They listen to how loud the *others* are. But there aren't any others."

"Then let each one listen to himself," says the niece.

"Listen to himself? For what?"

"The flute player has six holes, and the drummer has five drums. Within *one* player, something's always louder and something's quieter. He can see to it himself that altogether, he plays at a medium volume. He doesn't need anybody for that."

The technician thinks about it. "Then it doesn't matter how many are playing."

"And it doesn't matter whether it's the rehearsal or the performance."

He turns one of his boxes around, so that the microphone no longer points to the neighbour but at the player himself. "The same box," he murmurs. "Only turned by ninety degrees." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
Batch normalization needs a batch. Language models often have only one sentence, and when writing, even only *one word*. So the box is turned: it averages over the neurons of a single example. That's **layer normalization** (Jimmy Ba and others, 2016). Every large language model uses it or its slimmer sister **RMSNorm**. Five parts:

1. **Turned by ninety degrees:** who's averaged with whom?
2. **Layer norm,** by hand, and what it can't do.
3. **RMSNorm:** leave out half, and hardly lose anything.
4. **Where does it belong?** Before or after the block. This question decides whether 100 layers can be trained.
5. **Which one when,** and the traps at work.

You need C2.6. The shortcuts ($x + f(x)$) appear in part 4, and C2.8 is devoted to them. A good place for a break is after part 3."""),
    callout("u-axes", "definition", "Part 1: Turned by ninety degrees", r"""
Imagine the table of a layer: a row for each example, and a column for each feature (neuron).

- **Batch norm** goes *down the column*: one feature, all the examples.
- **Layer norm** goes *along the row*: one example, all its features.

The formula is exactly the same: subtract the mean, divide by the spread, then $\gamma$ and $\beta$. Only *what the mean is taken over* is different.

$$\mu_i = \frac1n\sum_{k=1}^{n} x_{ik}, \qquad \sigma_i^2 = \frac1n\sum_{k=1}^{n}(x_{ik} - \mu_i)^2, \qquad \text{out}_{ik} = \gamma_k\frac{x_{ik} - \mu_i}{\sqrt{\sigma_i^2 + \varepsilon}} + \beta_k$$

Notice: one mean per *example* $i$, but still one pair of knobs per *feature* $k$."""),
    worked("u-we-axes", "One table, two directions", [
        ("The table", r"Two examples, three features: $\begin{pmatrix} 1 & 2 & 3 \\ 10 & 20 & 30 \end{pmatrix}$."),
        ("Batch norm, down the columns", r"Column 1: mean $5.5$, spread $4.5$: $-1$ and $1$. The other columns: also $-1$ and $1$. Result: $\begin{pmatrix} -1 & -1 & -1 \\ 1 & 1 & 1 \end{pmatrix}$."),
        ("What's visible now?", r"*The second example is louder than the first one.* That the features within an example differ has disappeared."),
        ("Layer norm, along the rows", r"Row 1: mean $2$, spread $0.816$. Row 2: mean $20$, spread $8.16$. Result: $\begin{pmatrix} -1.22 & 0 & 1.22 \\ -1.22 & 0 & 1.22 \end{pmatrix}$."),
        ("What's visible now?", r"*Within each example, the third feature is the largest.* That the second example is ten times as loud has disappeared."),
        ("So which one is right?", r"Neither. They throw away different things. Ask: what may be lost in my task?")],
        "Batch norm compares examples with each other. Layer norm compares the features of one example with each other."),
    callout("u-layer", "definition", "Part 2: What you gain", r"""
**No other examples.** The result for one sentence only depends on that sentence. So:

- It works with a batch of 1.
- **Training and examination are exactly the same.** No stored means, no `eval()` that you could forget. Half of the previous chapter disappears!
- With texts, each *word* is normalised by itself. Different lengths don't matter.
- When writing word by word, the same thing comes out as when reading the whole text at once.

**What you lose:**

- The overall volume of an example is gone. If this is important (brightness of a picture, total amount of an invoice), the network has to get it in another way.
- It assumes that the features are *comparable* with each other. In the hidden layers, that's the case. For raw columns of a table, such as age, income and postcode, a common mean is nonsense.
- The slight regularization by the noise of the batches is missing."""),
    worked("u-we-layer", "Layer norm, by hand", [
        ("One word with four features", r"$(1, \; 3, \; 5, \; 7)$."),
        ("Mean and variance", r"$4$ and $5$. (You've seen these numbers in C2.6. But there, they were *four examples*. Here they're *four features of one*.)"),
        ("Normalised", r"$-1.34, \; -0.45, \; 0.45, \; 1.34$."),
        ("The knobs", r"Each feature has its own: $\gamma = (1, 1, 2, 1)$, $\beta = (0, 0, 0, 3)$ gives $-1.34, \; -0.45, \; 0.89, \; 4.34$."),
        ("The way back", r"The same formula as for batch norm, only that the bars now mean: average over the *features*.")],
        "You don't have to learn anything new. You only have to exchange axis=0 for axis=-1."),
    worked("u-we-write", "Reading a text and writing a text: why both have to agree", [
        ("In the training", r"The network sees the whole sentence *\"Meena pours the chai\"* at once: 4 words, each with 512 features."),
        ("When writing", r"It gets *Meena* first, alone. Then *pours*. And so on. At the second word, the third one doesn't exist yet."),
        ("Layer norm", r"*pours* is normalised with its own 512 features. Whether *the chai* stands behind it or not makes no difference. So: exactly the same numbers as in the training ✓."),
        ("If one had averaged over the words", r"In the training, the mean would also have contained *the chai*, so something about the future! The network would learn to rely on it. When writing, this information is missing."),
        ("How do you notice this?", r"Not by an error message, and not by the training loss, which would even look *better*. Only the written texts are strange."),
        ("The test", r"Calculate a sentence once as a whole, and once word by word. All the numbers have to be the same.")],
        "Every layer in a language model has to pass this test. Layer norm passes it without any effort."),
    quick("u-qc-layer", "A text model: 8 sentences, 100 words each, 512 features per word. How many means does layer norm calculate?", "800", r"One per word: $8 \cdot 100$."),
    compare("u-table-who", "Four relatives. The shape is (batch, channels, height, width)", ["Name", "Averages over", "Typical use"], [
        ["Batch norm", "batch, height, width", "Image networks with batches of 16 or more"], ["Layer norm", "everything in one example, or only the last dimension", "Texts, transformers, recurrent networks"],
        ["Group norm", "height, width, and a group of channels", "Images with small batches: detection, medicine, image generators"], ["Instance norm", "height, width (each channel by itself)", "Style of pictures: removes the contrast"]]),
    worked("u-we-group", "Group norm: the middle way", [
        ("The idea", r"Some channels belong together (edges, for example), and others don't (colours). So neither all in one pot, nor each one alone."),
        ("With numbers", r"8 features, 2 groups of 4 each: $(1, 3, 5, 7 \mid 100, 300, 500, 700)$."),
        ("Layer norm", r"One mean for all 8: $202$. The first four would all be at about $-0.8$, practically without any difference."),
        ("Group norm", r"Each group by itself: twice $(-1.34, -0.45, 0.45, 1.34)$."),
        ("The two extremes", r"One group: layer norm. As many groups as channels: instance norm."),
        ("In practice", r"32 groups are usual. No batch is needed, and no stored means.")],
        "If batch norm fails for image layers because the batches are too small, take group norm."),
    callout("u-rms", "definition", "Part 3: RMSNorm", r"""
Biao Zhang and Rico Sennrich asked in 2019: do we need to subtract the mean at all? Their answer: hardly ever.

$$\text{out}_k = \gamma_k\,\frac{x_k}{\sqrt{\frac1n\sum_j x_j^2 + \varepsilon}}$$

**[[RMSNorm]]** only divides by the *root of the mean square*. No mean, no $\beta$. Every example is brought to the same *length* $\sqrt n$, and its direction stays exactly the same.

**Advantages:** fewer calculations, half as many knobs, and a simpler way back. On large machines with special programs, this saves a noticeable amount of time.

Llama, Mistral, Qwen, Gemma and most of the other open language models use it."""),
    worked("u-we-rms", "RMSNorm, by hand", [
        ("The same word", r"$(1, \; 3, \; 5, \; 7)$."),
        ("Mean square", r"$\frac{1 + 9 + 25 + 49}{4} = 21$. Root: $4.58$."),
        ("Divide", r"$0.22, \; 0.65, \; 1.09, \; 1.53$."),
        ("Compare with layer norm", r"There, the mean was 0, and two features were negative. Here, everything stays positive. *The sign and the zero are kept.*"),
        ("If the mean is close to 0 anyway", r"Then both give nearly the same. In wide layers, this is usually so."),
        ("The length", r"$\sqrt{0.22^2 + 0.65^2 + 1.09^2 + 1.53^2} = 2 = \sqrt4$ ✓. All the words now lie on a sphere with the radius $\sqrt n$.")],
        "RMSNorm removes the volume and leaves everything else. Layer norm removes the volume and the average."),
    fill("u-fill", "Your turn: RMSNorm for (6, 8)", [
        (r"Mean square: $\frac{36 + 64}{2} = \;?$", "50"), (r"Its root (2 decimals): $\;?$", "7.07"), (r"First entry: $\frac{6}{7.07} = \;?$ (2 decimals)", "0.85"), ("And for (600, 800)? The first entry again (2 decimals):", "0.85")],
        "A hundred times as loud, and the same result. Only the direction counts."),
    worked("u-we-sphere", "Two words on a sphere", [
        ("Two words with two features", r"$\mathbf a = (3, 4)$ and $\mathbf b = (30, 40)$. Ten times as loud, but the same direction."),
        ("After RMSNorm", r"Both: $\frac{(3, 4)}{3.54} = (0.85, \; 1.13)$. Exactly the same point."),
        ("A third one", r"$\mathbf c = (4, 3)$: $(1.13, \; 0.85)$. Close by, but different."),
        ("And layer norm?", r"$\mathbf a \to (-1, 1)$, and $\mathbf c \to (1, -1)$. Exactly opposite!"),
        ("Why so extreme?", r"With only *two* features, hardly anything is left after subtracting the mean and dividing: only $(-1, 1)$ or $(1, -1)$ is possible. With 512 features, 510 free directions remain."),
        ("So", r"These methods are for *wide* layers. In a layer with 2 or 4 features, they destroy more than they help.")],
        "Small examples are good for calculating, but they exaggerate. Always ask what it looks like with 512 features."),
    worked("u-we-back", "The way back through RMSNorm", [
        ("The question", r"$\text{out} = \frac{\mathbf x}{r}$ with $r = \sqrt{\overline{x^2}}$. The blame $\mathbf D$ arrives at the output."),
        ("The direct path", r"$\frac{D_k}{r}$."),
        ("Through the root", r"$\frac{\partial r}{\partial x_k} = \frac{x_k}{n r}$, and $r$ acts on every output with $-\frac{x_j}{r^2}$. Together: $-\frac{x_k}{r^3} \cdot \frac1n\sum_j x_j D_j$."),
        ("Together", r"$\frac1r\left(D_k - x_k\,\frac{\overline{xD}}{r^2}\right)$."),
        ("With numbers", r"$\mathbf x = (3, 4)$, $r = 3.54$, $\mathbf D = (1, 0)$: $\overline{xD} = 1.5$. Result: $(0.181, \; -0.136)$."),
        ("Check", r"Multiplied by $\mathbf x$: $3 \cdot 0.181 - 4 \cdot 0.136 = 0$ ✓. The blame is at right angles to $\mathbf x$.")],
        "Once again: 'getting louder brings you nothing' means that the way back has no part in the direction of x."),
    callout("u-place", "key-idea", "Part 4: Before or after?", r"""
In modern networks, a block doesn't *replace* its input. It *adds* something to it: $x + f(x)$ (C2.8). Then there are two places for the normalization:

**Afterwards ([[post-norm]]):** $x \leftarrow \text{norm}(x + f(x))$. That's how the first transformer did it in 2017.

**Before ([[pre-norm]]):** $x \leftarrow x + f(\text{norm}(x))$. That's how nearly all of them do it today.

The difference looks small, and it's enormous. With *before*, there's an **open road** from the first to the last layer: $x$ is only ever added to, and nothing divides it. On the way back, the blame flows along this road without any obstacle.

With *afterwards*, there's a toll station on the road after each block. With 60 blocks, the blame has to pass through 60 divisions.

The price of *before*: $x$ grows from block to block. So you need **one last norm** at the very end, in front of the output layer. People like to forget this one."""),
    compare("u-table-place", "20 blocks with shortcuts, Adam, 5 epochs: right on new digits (mean of 3 runs)", ["Normalization", "0.001", "0.003", "0.01", "0.03"], PLACE),
    worked("u-we-place", "Read the table", [
        ("With a small rate", "All of them work. With shortcuts and 20 blocks, even without any normalization."),
        ("With a higher rate", "*Afterwards* is the first one to collapse, even earlier than no normalization at all."),
        ("*Before*", "Works everywhere, up to the highest rate. Layer norm and RMSNorm hardly differ."),
        ("Why is there anybody who still uses it afterwards?", "Because it can be slightly better at the end, if the training succeeds. For that, it needs a long and careful warmup (C2.4). That's exactly why the famous transformer formula had one!"),
        ("Newer variants", "Some models put one norm before *and* one after $f$, but never on the road itself.")],
        "Rule: never put anything on the road. Everything that divides or cuts off belongs in the side street f."),
    worked("u-we-toll", "Why a toll station costs so much", [
        ("The road with post-norm", r"After each block: divide by $r$, the size of $x + f(x)$."),
        ("How large is r?", r"If $x$ has the size 1 and $f(x)$ as well: $r = \sqrt{1 + 1} = 1.41$."),
        ("What's left of the input after one block?", r"$\frac{1}{1.41} = 71\%$."),
        ("After 12 blocks", r"$0.71^{12} = 1.6\%$. The input has practically been forgotten."),
        ("With pre-norm", r"The input is still there *completely* after 12 blocks. It's only joined by 12 additions. Its share of the whole: $\frac{1}{\sqrt{13}} = 28\%$."),
        ("And the blame?", r"Runs along the same road backwards. What the signal loses, the blame loses too.")],
        "71% sounds like a lot. But whatever is multiplied 12 times in a row has to be very close to 1."),
    viz("u-viz-road", "How loud does the road get?", "function-plot", {
        "x": {"min": 0, "max": 100, "label": "block"}, "y": {"min": 0, "max": 12, "label": "size of x"},
        "params": [{"name": "s", "min": 0.1, "max": 1.5, "step": 0.05, "value": 1, "label": "size of what each block adds"}],
        "functions": [{"expr": "sqrt(1+s^2*x)", "label": "norm before (pre)", "color": PURPLE}, {"expr": "1", "label": "norm afterwards (post)", "color": ORANGE}],
        "instructions": "With the norm before, each block adds a part of about the same size. The variances add up, so the signal grows with the root of the depth: slowly, but steadily. What happens if each block starts with 1/10? That's why the last weights of a block are made smaller (C2.1)."}),
    compare("u-table-stack", "An honest comparison: 10 simple layers WITHOUT shortcuts (momentum, 5 epochs)", ["Normalization", "0.01", "0.03", "0.1"], STACK),
    worked("u-we-stack", "So layer norm isn't always the better one", [
        ("In this old type of network", "Batch norm is clearly ahead. Layer norm and RMSNorm only help a little against high rates."),
        ("Why?", "Layer norm fixes the volume of each *example*. But single *neurons* may still be always on or always off. Batch norm sees to it that each neuron is active for about half of the examples."),
        ("Why doesn't this matter in transformers?", "There are shortcuts there, other activations without a hard zero, and large batches of very different words."),
        ("What you should take from this", "A method belongs to an architecture. 'Language models use RMSNorm' doesn't mean: 'RMSNorm is the best for everything'.")],
        "If you read somewhere that A is better than B, ask: in which network?"),
    callout("u-which", "key-idea", "Part 5: Which one do you take?", r"""
- **Image network with layers of filters, batch ≥ 16:** batch norm.
- **Image network, small batch:** group norm.
- **Transformer, whether text, pictures or sound:** RMSNorm or layer norm, *before* the block, and one at the end.
- **Recurrent networks:** layer norm.
- **Small network with 2 or 3 layers, standardised inputs:** none at all. Don't make it complicated.
- **Fine-tuning:** whatever's in there already. Never exchange it!"""),
    callout("u-pytorch", "note", "In PyTorch", r"""
- `nn.LayerNorm(512)` normalises over the last dimension. `nn.LayerNorm(512, bias=False)` leaves $\beta$ out.
- `nn.RMSNorm(512)` has been part of PyTorch since version 2.4. Before that, everybody wrote these five lines themselves.
- `nn.GroupNorm(32, channels)`: first the number of groups, and then the channels.
- `nn.TransformerEncoderLayer(..., norm_first=True)`: pre-norm. **The default is `False`, so post-norm!** This is a trap that has cost many people days.

None of these layers has a buffer. Their `state_dict` only contains $\gamma$ and $\beta$."""),
    callout("u-traps", "warning", "Traps at work", r"""
**The wrong axis.** `nn.LayerNorm(512)` normalises over the *last* dimension. If your data have the shape (batch, 512, words), it averages over the words, and if there happen to be 512 of them, without an error message.

**$\varepsilon$ with half precision (C3.6).** In `float16`, $10^{-8}$ is rounded to 0. Then you're dividing by 0 if all the features are 0. So use $10^{-5}$ or $10^{-6}$, or calculate the normalization with `float32`.

**When loading foreign weights, $\varepsilon$ has to be right, too.** $10^{-5}$ or $10^{-6}$: a tiny difference that adds up over 80 layers.

**Weight decay:** not for $\gamma$ and $\beta$ (C2.3).

**Empty places** in filled-up sentences are normalised as well: $(0, 0, \dots)$ becomes $\beta$, and not 0. So they have to be masked out separately later on (C3.1, Practice 1)."""),
    counter("u-counter", "Normalising doesn't make everything equal",
            "After layer norm, all the examples have the same mean and the same spread. So they can't be told apart any more, and information gets lost.",
            "Only two of 512 numbers are lost per example: its mean and its volume. The DIRECTION in a space with 512 dimensions remains, and that's where practically all of the information is. Two words with completely different meanings point in different directions, even if they're equally long. That's why cosine similarity (A2.2) works so well for comparing texts: it also only looks at the direction."),
    deeper("u-deeper", "Spheres, attention, and networks without normalization", r"""
**Geometry.** Layer norm is two projections, one after the other: first onto the plane on which the sum is 0 (that removes the mean), and then onto a sphere. RMSNorm only does the second one. So the hidden states of a language model live on a sphere with the radius $\sqrt n$, stretched by $\gamma$.

**In attention** (E1.2), some new models also normalise the queries and keys before the dot products (*QK-norm*). Otherwise, single products can become so large that the softmax only looks at a single word.

**DeepNorm** makes post-norm usable for 1,000 layers by scaling up the road by a fixed factor, and starting the side streets smaller.

**Is it possible without any?** With a carefully chosen start (*Fixup*, *ReZero*: a learned factor in front of each block that starts at 0) even deep transformers can be trained without normalization. In 2025, it was shown that a simple $\tanh(\alpha x)$ per feature with a learned $\alpha$ can replace the norm in some transformers (*Dynamic Tanh*). So normalization is a means to an end. The end is: keep the signal at a sensible size.

**What does the norm do in use?** In an already trained network, you can sometimes replace the divisor by a fixed number with hardly any loss. That makes the network easier to analyse, because then the road is completely linear."""),
    summary(["Layer norm averages over the features of one example, and batch norm over the examples for one feature.", "So it needs no batch and no stored means, and training and examination are the same.", "RMSNorm only divides by the root of the mean square. Simpler, and for transformers about equally good.", "Put the norm BEFORE the block, and never on the road. And one at the very end.",
             "In simple networks without shortcuts, batch norm is often better. The method belongs to the architecture.", "Watch the axis, and the ε with half precision."],
            [r"\text{layer: } \gamma\frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta", r"\text{RMS: } \gamma\frac{x}{\sqrt{\overline{x^2} + \varepsilon}}", r"x \leftarrow x + f(\text{norm}(x))"]),
]

REINFORCE = ([
    trace_block("r-trace", "One word with four features: layer norm and RMSNorm", TRACE, ["Two features are exactly 0.", "7 / 4", "The mean squared distance from it.", "The second feature after layer norm.", "(9 + 16) / 4", "The second feature after RMSNorm: 4 / 2.5", "A 0 doesn't stay 0 with layer norm!", "With RMSNorm, it does."], [(1, "mean"), (4, "mean_square"), (7, "zero_rms")]),
    runnable("r-code-axes", "Who influences whom?", CODE_AXES),
    runnable("r-code-road", "60 blocks: the open road and the toll stations", CODE_ROAD),
    runnable("r-code-work", "The way you'd do it at work: empty places, single words, half precision", CODE_WORK),
    spot("Find the flaw", [r"In a transformer, $X$ has the shape (sentences, words, features), for example $(4, 100, 512)$.", r"Layer norm normalises each word by itself, so over the last dimension.", r"So there's one mean per feature, which makes 512 means altogether.", r"$\gamma$ and $\beta$ have 512 entries each."], 2,
         r"If it averages over the 512 features, *one* mean is left per word: $4 \cdot 100 = 400$ means. One mean per feature would be batch norm. The last line is right, though: the knobs belong to the features, and they're the same for all the words."),
    matching("Which normalization is it?", [("Needs stored means for the examination", "Batch norm"), ("One mean per example, over all the features", "Layer norm"), ("Doesn't subtract a mean", "RMSNorm"), ("32 groups of channels", "Group norm"), ("Removes the contrast of each channel in a single picture", "Instance norm")],
             "Only the first one needs other examples."),
    cards([("Over what does layer norm average?", "Over the features of one single example (or one single word)."), ("Why is there no difference between training and examination?", "No other examples are involved, so nothing has to be stored."), ("What does RMSNorm leave out?", "Subtracting the mean, and the shift β."), ("Pre-norm or post-norm?", "Pre: x + f(norm(x)). The road stays free. Plus a last norm at the end."),
           ("When do you take group norm?", "For image layers with small batches."), ("What's lost with layer norm?", "The overall volume and the mean of an example."), ("What do you have to watch with float16?", "ε must not be rounded to 0.")]),
    explain("In 3–5 sentences, explain to a friend why language models use layer norm or RMSNorm instead of batch norm.", "Batch norm needs the mean over many examples, and it has to store this mean for the examination. With texts, that's difficult: sentences have different lengths, batches are often small, and when writing, there's only one single word at a time. Layer norm averages over the features of one word, so the other words and sentences don't matter. That's why it gives the same result in training, when reading, and when writing. RMSNorm leaves out subtracting the mean, which is simpler and practically just as good.",
            ["Batch norm depends on other examples and on stored means", "Texts: different lengths, small batches, one word at a time", "Layer norm only uses the features of one word", "The same in training and in use"]),
], practices([
    ("calculator", r"A word has the features $(2, \; -2, \; 4, \; 0)$. (a) Calculate layer norm and RMSNorm (with $\varepsilon = 0$, $\gamma = 1$, $\beta = 0$). (b) Now all the features are $+10$. What changes in which of the two? (c) Now they're all multiplied by $-3$ instead. (d) In a network with post-norm, a block has added $(0.1, 0, 0, 0)$ to the normalised $x$, and in one with pre-norm to an $x$ of size 20. Where does the block have more influence? What follows from this for the last blocks of a deep pre-norm network?",
     r"""**(a)** Mean $1$. Deviations $1, -3, 3, -1$. Variance $\frac{1 + 9 + 9 + 1}{4} = 5$, root $2.236$. Layer norm: $0.45, \; -1.34, \; 1.34, \; -0.45$.

Mean square $\frac{4 + 4 + 16 + 0}{4} = 6$, root $2.449$. RMSNorm: $0.82, \; -0.82, \; 1.63, \; 0$.

**(b)** Layer norm: *nothing*. The mean is subtracted. RMSNorm: a lot. $(12, 8, 14, 10)$, mean square $126$, root $11.2$: $1.07, \; 0.71, \; 1.25, \; 0.89$. All positive, and quite similar to each other. So RMSNorm is sensitive to a common shift.

**(c)** Both only change their signs. The factor 3 disappears.

**(d)** With post-norm, $x$ has the size 1, and $0.1$ is 10% of it. With pre-norm, it's only 0.5%. The later a block comes in a pre-norm network, the louder the road already is, and the less it can change. People have found that in some deep language models, the last third of the blocks can be left out with hardly any loss. That's the price of the open road."""),
    ("help", "A colleague has built a transformer with 48 blocks, with *post-norm* as in the famous paper. The training explodes after 200 steps. He asks you: *\"Shall I halve the learning rate?\"* What do you advise, in which order? And what does he have to change *in addition* if he switches over to pre-norm?",
     r"""**Halving the rate** may prevent the explosion, but it doesn't solve the problem, and it makes the training more expensive. With 48 blocks and post-norm, there are 48 divisions on the road. That's the construction that's known to be difficult.

**My order:**
1. *Is there a warmup?* The original paper had 4,000 steps of it. If it's missing, the explosion after 200 steps is no surprise. This is the cheapest attempt.
2. *Switch over to pre-norm.* With 48 blocks, I'd do it in any case. The training becomes much less sensitive, and the warmup may be short.
3. Only then look at the rate.

**What has to be changed in addition with pre-norm:**
- *One last norm* after the 48th block, in front of the output layer. Otherwise the output layer gets a signal that's about $\sqrt{48} \approx 7$ times as loud as intended. The first loss is then far above $\ln(\text{vocabulary})$ (C2.1).
- *Start the last weights of each side street smaller,* by $\frac{1}{\sqrt{2 \cdot 48}}$ (each block has two side streets, attention and the small network), so that the road doesn't get so loud.
- *Old saved weights no longer fit.* A network that was trained with post-norm can't simply be continued with pre-norm, although all the shapes are the same and no error message appears!

**A test before the next long run:** one batch through, and print the size of $x$ after each block. It should grow slowly. And then the slopes: the first block and the last one should be of a similar size."""),
    ("help", "You're given a table with data about customers: age, income in rupees, number of purchases, days since the last purchase. Somebody has put `nn.LayerNorm(4)` at the very front of the network, *\"so that the inputs are normalised\"*. The network learns badly. Explain why with a small example. What belongs there instead? Is layer norm fine in the second layer?",
     r"""**An example.** Customer A: $(30, \; 50{,}000, \; 5, \; 10)$. Customer B: $(60, \; 55{,}000, \; 50, \; 300)$.

Layer norm calculates the mean over the four columns: for A, $12{,}511$. That's the average of an age, an income, a number and a number of days. It doesn't mean anything!

After the normalization, A is about $(-0.58, \; 1.73, \; -0.58, \; -0.58)$, and B is *practically the same*: $(-0.58, \; 1.73, \; -0.58, \; -0.57)$. The income drowns out everything. The age, the purchases, the days: all gone. And even the income itself is gone, because it always comes out as $1.73$. Two completely different customers look the same.

**What belongs there:** standardise *per column*: mean and spread over the *training data*, fixed once, and stored in the network as a buffer (B6.1, C3.2). That's the direction of batch norm, but with the values of the whole training set. Perhaps take the logarithm of the income before that.

**In the second layer, layer norm is fine.** There, the features are no longer age and income, but mixtures that the network has made itself, all of a similar kind and size. There, a mean over them makes sense.

**The rule:** layer norm presupposes that the features are *comparable*. At the input of a table, they never are."""),
    ("help", "**An open problem. There's no recipe this time.** You're to design a network that recognises from a patient's sleep data (heart rate, breathing, movement, oxygen; one value per second, 8 hours) whether there are pauses in breathing. The recordings have different lengths, the devices come from three manufacturers with different scales, the batches are small because the recordings are long, and in the end, the network is to run *live* at the bedside, second by second. Decide for each place in the network which normalization belongs there, and explain why. Which ones would be downright dangerous? How would you test this?",
     r"""There isn't only one right answer. A good one goes through the requirements:

**1. The requirements decide.** *Small batches* and *different lengths* speak against batch norm. *Live* means: at second $t$, the network mustn't know anything about the seconds after $t$. That's the strictest condition, and the one that's most easily overlooked.

**2. The input.** Four signals with different units, and three manufacturers. Layer norm over the four would be nonsense (breathing and oxygen aren't comparable). So per signal. But how?
- *With fixed values per manufacturer*, measured from the training data. Works live, and is easy to test. But you have to know the device, and a fourth manufacturer would need new values.
- *Per patient, over the whole night*: would be ideal, because people differ. But live, the night isn't over yet!
- *Per patient, over the past*: a sliding mean over the last 10 minutes, say. Works live. But **dangerous**: if the oxygen falls slowly over an hour, the sliding mean falls with it, and the decline becomes invisible. Precisely what you're looking for!

So: fixed values per manufacturer, and in addition a feature *"deviation from this patient's first quarter of an hour"*. And for the oxygen, the *absolute* value must be kept in any case: 85% is dangerous, whatever the patient's average is.

**3. Inside the network.** Layer norm or RMSNorm over the features *of one second*. No batch, no future, no stored values. If there are blocks with shortcuts: before the block, and one at the end.

**4. Downright dangerous:**
- Normalising over *time* (instance norm over the whole recording, or group norm over the time axis). In training, it works wonderfully. But it uses the future. Live, something completely different comes out, and nobody notices, because there's no error message.
- Batch norm in training mode at the bedside: a batch of one.
- Everything that normalises the height of the oxygen away.

**5. The test.** First: the same recording once as a whole and once second by second. The outputs have to be *the same* to several decimals. This test finds every cheating with the future. Second: cut off the end of a recording. The results before it mustn't change. Third: the same night with the scales of manufacturer A and B. Fourth: train with two manufacturers, and test with the third one.

**6. And the most important number** isn't the accuracy, but: how many dangerous pauses are missed, and how many false alarms are there per night? After the tenth false alarm, the nurse switches the device off.

If you chose layer norm over the features, you've understood the chapter. If you noticed that a normalization can secretly look into the future, you've understood something that many projects fail because of."""),
]))

PRACTICE = (maths([
    (r"RMSNorm for $(3, \; 4, \; 0, \; 0)$, $\varepsilon = 0$. What's the first entry?", "1.2", 0.001, r"Root of $\frac{25}{4}$ is $2.5$."),
    (r"Layer norm for $(0, \; 10)$, $\varepsilon = 0$. What's the second entry?", "1", 0.001, r"Mean $5$, spread $5$."),
    (r"A text model with 6 sentences of 50 words with 256 features. How many numbers does `nn.LayerNorm(256)` learn?", "512", 0.001, r"$\gamma$ and $\beta$ for each feature. Sentences and words play no role."),
    (r"And an RMSNorm of the same width?", "256", 0.001, r"Only $\gamma$."),
    (r"A word has 64 features. How long is the vector after RMSNorm (with $\gamma = 1$)?", "8", 0.001, r"$\sqrt{64}$"),
    (r"Group norm with 32 groups for 256 channels. How many channels are in a group?", "8", 0.001, r"$\frac{256}{32}$"),
    (r"Pre-norm, and each block adds something with the variance 1. At the start, the variance is 1. How large is the signal (root of the variance) after 24 blocks?", "5", 0.001, r"$\sqrt{1 + 24}$"),
    (r"All the features of a word are increased by 5. By how much does the result of layer norm change?", "0", 0.001, "The mean is subtracted."),
    (r"RMSNorm for $(1, 7)$: the first entry? (1 decimal)", "0.2", 0.001, r"$\frac{1}{\sqrt{25}}$"),
]), coding([
    ("Write `layer_norm(x)` and `rms_norm(x)` for a list of numbers, without NumPy, with $\\varepsilon = 0$. Round to 3 decimals. If you'd have to divide by 0, return a list of zeros.",
     "def layer_norm(x):\n    # TODO\n    pass\n\ndef rms_norm(x):\n    # TODO\n    pass\n\nprint(layer_norm([1, 3, 5, 7]), rms_norm([3, 4, 0, 0]))",
     "def scale(x):\n    r = (sum(v * v for v in x) / len(x)) ** 0.5\n    return [round(v / r, 3) if r else 0.0 for v in x]\n\ndef layer_norm(x):\n    mean = sum(x) / len(x)\n    return scale([v - mean for v in x])\n\ndef rms_norm(x):\n    return scale(x)\n\nprint(layer_norm([1, 3, 5, 7]), rms_norm([3, 4, 0, 0]))",
     "assert layer_norm([1, 3, 5, 7]) is not None and rms_norm([3, 4, 0, 0]) is not None, 'nothing is returned yet'\nassert layer_norm([1, 3, 5, 7]) == [-1.342, -0.447, 0.447, 1.342]\nassert rms_norm([3, 4, 0, 0]) == [1.2, 1.6, 0.0, 0.0]\nassert layer_norm([5, 5]) == [0.0, 0.0] and rms_norm([5, 5]) == [1.0, 1.0], 'all equal: layer norm leaves nothing, RMSNorm does'\nassert rms_norm([0, 0]) == [0.0, 0.0]\nassert layer_norm([101, 103, 105, 107]) == layer_norm([1, 3, 5, 7])",
     ["Layer norm is: subtract the mean, and then RMSNorm.", "So one helper function is enough for both."]),
    ("Write `who_matters(kind)`: for an entry with the position (example `i`, word `t`, feature `k`), return the set of the letters whose *other* values influence its result. `kind` is `'batch'` (batch norm over examples and words), `'layer'` or `'time'` (normalising over the words of one sentence). Then `is_causal(kind)`: may it be used when writing, where later words aren't known yet?",
     "def who_matters(kind):\n    # TODO: for example {'i', 't'}\n    pass\n\ndef is_causal(kind):\n    # TODO\n    pass\n\nprint(who_matters('layer'), is_causal('layer'))",
     "def who_matters(kind):\n    return {'batch': {'i', 't'}, 'layer': {'k'}, 'time': {'t'}}[kind]\n\ndef is_causal(kind):\n    return 't' not in who_matters(kind)\n\nprint(who_matters('layer'), is_causal('layer'))",
     "assert who_matters('layer') is not None and is_causal('layer') is not None, 'nothing is returned yet'\nassert who_matters('batch') == {'i', 't'}\nassert who_matters('layer') == {'k'}, 'only the other features of the same word'\nassert who_matters('time') == {'t'}\nassert is_causal('layer') is True and is_causal('time') is False and is_causal('batch') is False",
     ["Over what is the mean taken? These values influence the result.", "As soon as other words matter, later ones are among them."]),
    ("Write `road(start, added, place)`: how large is the signal after each block? `added` is a list with the size of what each block adds (independent, so the *squares* add up). With `'pre'`, the signal is never divided, and with `'post'`, it's brought back to 1 after each block. Return the list, rounded to 3 decimals.",
     "def road(start, added, place):\n    # TODO\n    pass\n\nprint(road(1.0, [1, 1, 1], 'pre'))",
     "def road(start, added, place):\n    sizes, x = [], start\n    for a in added:\n        x = (x * x + a * a) ** 0.5\n        if place == 'post':\n            x = 1.0\n        sizes.append(round(x, 3))\n    return sizes\n\nprint(road(1.0, [1, 1, 1], 'pre'))",
     "assert road(1.0, [1, 1, 1], 'pre') is not None, 'nothing is returned yet'\nassert road(1.0, [1, 1, 1], 'pre') == [1.414, 1.732, 2.0]\nassert road(3.0, [4, 0], 'pre') == [5.0, 5.0]\nassert road(3.0, [4, 12], 'post') == [1.0, 1.0]",
     ["New size: the root of (old² + added²).", "With `'post'`, it's simply 1 afterwards."]),
]), concepts([
    ("Why doesn't layer norm need a `net.eval()`?", ["Because it has no knobs", "Because it only uses numbers of the example itself, so it does the same thing in training and in use", "Because it's faster", "Because it stores the means"], 1, "There's no batch whose mean would have to be replaced by a stored one."),
    ("You see `x = norm(x + f(x))` in a network with 60 blocks. What do you think?", ["That's the modern way", "The bias is missing", "Post-norm: it needs a long warmup and is sensitive. Pre-norm would be easier", "It can't work at all"], 2, "On the road, there are 60 divisions. It can be done, but it's difficult."),
    ("A table with age and income goes into a network. What do you put at the front?", ["Standardising per column, with values from the training data", "Layer norm", "RMSNorm", "Nothing"], 0, "The mean of an age and an income doesn't mean anything. So per column, and not per customer."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which statements about layer norm are true? Select all.", [0, 1, 3], "It has no stored means, and the features of an example influence each other.", {"options": ["It works with a batch of 1", "It does the same in training and examination", "It stores a running mean", "γ and β are learned per feature", "Each feature is normalised independently of the others"]}),
    ("numerical", "Numerical", r"RMSNorm for $(5, \; 5, \; 5, \; 5)$ with $\gamma = 1$, $\varepsilon = 0$. What's each entry?", "1", r"The mean square is $25$.", {"tolerance": 0.001}),
    ("true-false", "Theory", "If you multiply all the features of a word by 10, the result of RMSNorm is also multiplied by 10.", 1, "False: the root of the mean square also grows by the factor 10, and it cancels out.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", r"A tensor (16 sentences, 20 words, 128 features). How many means does layer norm calculate?", "320", r"$16 \cdot 20$: one per word.", {"tolerance": 0.001}),
    ("mcq", "Practical", "An image network has to be trained with batches of 2. Which normalization do you choose for the image layers?", 2, "It doesn't need a batch, and it suits channels.", {"options": ["Batch norm", "Batch norm with a smaller ε", "Group norm", "None, and a higher rate"]}),
    ("numerical", "Numerical", r"Layer norm for $(2, \; 6)$, $\gamma = (3, 3)$, $\beta = (1, 1)$, $\varepsilon = 0$. What's the second entry?", "4", r"$\hat x = 1$, so $3 + 1$.", {"tolerance": 0.001}),
    ("debugging", "Coding", "This transformer with pre-norm has a first loss that's far too high. What's missing?", 1, "After 24 blocks without a division on the road, x is too loud for the output layer.", {"code": "for block in self.blocks:      # 24 of them\n    x = x + block(self.norms[i](x))\nreturn self.out(x)", "options": ["The norm has to come after the addition", "A last norm before self.out", "The bias in self.out", "A ReLU after each block"]}),
    ("interpretation", "Practical", "A model for live data gives excellent results when tested with whole recordings, and bad ones live. It contains a normalization over the time axis. What's the matter?", 3, "In the test, it used the mean over the whole recording, and so the future as well.", {"options": ["The learning rate", "ε is too small", "The live data are broken", "In the test, the normalization could look into the future"]}),
    ("ordering", "Practical", "Bring one pre-norm block and the end of the network into the right order.", [1, 3, 0, 2], "Normalise, calculate in the side street, add to the road, and a last norm at the very end.", {"items": ["Add the result to the unchanged x", "Normalise a copy of x", "After the last block: normalise once more, then the output layer", "Send the normalised copy through f"]}),
    ("interview", "Intuition", "An interviewer asks: *\"Batch norm versus layer norm: what's the difference, and why do transformers use layer norm or RMSNorm?\"* Write your answer, then tick the points you covered.",
     ["Batch norm: statistics per feature across the batch. Layer norm: per example across features", "Layer norm has no dependence on batch size and no train/inference gap", "Variable-length sequences and autoregressive decoding make batch statistics impractical", "RMSNorm drops mean subtraction and bias: cheaper, with similar quality", "Pre-norm keeps the residual path free, which makes deep models trainable, with a final norm at the end"], "Draw the table with rows and columns while you explain. Nobody mixes up the axes then.", {}),
])

STARTER = '''import numpy as np


def layer_norm(X, gamma, beta, eps=1e-5):
    # TODO: normalise over the LAST dimension (X may have any number of dimensions), eps under the root
    pass


def group_norm(X, groups, gamma, beta, eps=1e-5):
    # X has the shape (examples, features). TODO: divide the features into `groups` neighbouring groups of equal size,
    # normalise each group of each example by itself, and then apply gamma and beta per feature
    pass


class RMSNorm:
    def __init__(self, n, eps=1e-6):
        self.gamma, self.eps = np.ones(n), eps

    def forward(self, X):
        # TODO: gamma * X / root of (mean square over the last dimension + eps). Keep what backward needs
        pass

    def backward(self, blame):
        # TODO: return (blame for X, slope for gamma).   With D = blame * gamma and r = the root:
        # (D - X * mean of (X * D) / r^2) / r,  the mean over the last dimension
        # The slope for gamma adds up over ALL the examples (and words)
        pass


def stack(X, blocks, place):
    # blocks is a list of pairs (W1, W2), and f(Z) = max(0, Z @ W1) @ W2.   norm(Z) = Z / root of (mean square per row + 1e-6)
    # TODO: "pre":  X = X + f(norm(X)),  and one last norm at the very end
    #       "post": X = norm(X + f(X))
    #       "none": X = X + f(X)
    # Return (the result, a list with the size of X after each block, before the last norm). Size: root of the mean square
    pass


# ---- the demo ----
rng = np.random.default_rng(0)
n = 64
deep = [(rng.normal(size=(n, n)) * (2 / n) ** 0.5, rng.normal(size=(n, n)) * (1 / n) ** 0.5) for _ in range(48)]
X = rng.normal(size=(100, n))
if stack(X, deep[:1], "pre") is not None:
    print("48 blocks   size of the signal after block 1, 12, 48")
    for place in ("none", "post", "pre"):
        _, s = stack(X, deep, place)
        print(f"{place:<8} {s[0]:>12.2f} {s[11]:>12.2f} {s[47]:>12.4g}")
    print("leave out one block: how much does the result change?")
    for place in ("post", "pre"):
        whole, _ = stack(X, deep, place)
        change = [np.sqrt(((stack(X, deep[:k] + deep[k + 1:], place)[0] - whole) ** 2).mean()) for k in (0, 46)]
        print(f"{place:<8} without block 1: {change[0]:.2f}   without block 47: {change[1]:.2f}")
if layer_norm(X, 1, 0) is not None and group_norm(X, 4, 1, 0) is not None:
    x = np.concatenate([rng.normal(size=32), 100 * rng.normal(size=32)])[None]
    print("a quiet and a loud half. Size of the quiet half after layer norm:", round(float(layer_norm(x, 1, 0)[0, :32].std()), 3),
          " after group norm with 2 groups:", round(float(group_norm(x, 2, 1, 0)[0, :32].std()), 3))
'''
M1 = """import numpy as np
_X = np.array([[1.0, 3, 5, 7], [10, 30, 50, 70]])
_r = layer_norm(_X, np.array([1.0, 1, 2, 1]), np.array([0.0, 0, 0, 3]), 0.0)
assert _r is not None, 'layer_norm returns nothing yet'
assert np.allclose(_r, [[-1.34164, -0.44721, 0.89443, 4.34164]] * 2, atol=1e-4), 'over the features of each example, and both rows give the same'
_T = np.random.default_rng(0).normal(size=(2, 5, 8))
assert np.allclose(layer_norm(_T, 1, 0)[1, 3], layer_norm(_T[1, 3][None], 1, 0)[0]), 'with 3 dimensions: each word by itself'
_G = np.array([[1.0, 3, 5, 7, 100, 300, 500, 700]])
_r = group_norm(_G, 2, 1, 0, 0.0)
assert _r is not None, 'group_norm returns nothing yet'
assert np.allclose(_r, [[-1.34164, -0.44721, 0.44721, 1.34164] * 2], atol=1e-4)
assert np.allclose(group_norm(_X, 1, 1, 0), layer_norm(_X, 1, 0)), 'one group is layer norm'
assert np.allclose(group_norm(_G, 2, np.arange(8.0), 1.0, 0.0)[0, 7], 7 * 1.34164 + 1, atol=1e-3), 'gamma and beta belong to the single features'"""
M2 = """import numpy as np
_g = np.random.default_rng(0)
_n = RMSNorm(4)
_r = _n.forward(np.array([[3.0, 4, 0, 0]]))
assert _r is not None, 'forward returns nothing yet'
assert np.allclose(_r, [[1.2, 1.6, 0, 0]], atol=1e-5)
_n.gamma = _g.normal(size=4)
_X, _d = _g.normal(size=(2, 3, 4)), _g.normal(size=(2, 3, 4))
_n.forward(_X)
_b = _n.backward(_d)
assert _b is not None, 'backward returns nothing yet'
def _loss(X, gamma):
    m = RMSNorm(4); m.gamma = gamma
    return (m.forward(X) * _d).sum()
_h, _slow = 1e-6, np.zeros_like(_X)
for _i in np.ndindex(_X.shape):
    _p, _q = _X.copy(), _X.copy(); _p[_i] += _h; _q[_i] -= _h
    _slow[_i] = (_loss(_p, _n.gamma) - _loss(_q, _n.gamma)) / (2 * _h)
assert np.allclose(_b[0], _slow, atol=1e-5), 'the blame for X does not agree with tiny steps'
assert _b[1].shape == (4,) and np.allclose(_b[1], [(_loss(_X, _n.gamma + _h * e) - _loss(_X, _n.gamma - _h * e)) / (2 * _h) for e in np.eye(4)], atol=1e-5), 'the slope for gamma: one number per feature'
assert np.allclose((_b[0] * _X).sum(axis=-1), 0, atol=1e-5), 'the blame has to be at right angles to X'"""
M3 = """import numpy as np
_g = np.random.default_rng(2)
_B = [(_g.normal(size=(6, 6)) * 0.5, _g.normal(size=(6, 6)) * 0.5) for _ in range(3)]
_X = _g.normal(size=(5, 6)) * 3
_nrm = lambda Z: Z / np.sqrt((Z ** 2).mean(axis=1, keepdims=True) + 1e-6)
_f = lambda Z, k: np.maximum(0, Z @ _B[k][0]) @ _B[k][1]
_keep = _X.copy()
_r = stack(_X, _B[:1], 'pre')
assert _r is not None, 'stack returns nothing yet'
_y = _X + _f(_nrm(_X), 0)
assert np.allclose(_r[0], _nrm(_y)), 'pre: X + f(norm(X)), and a last norm at the very end'
assert np.allclose(_r[1], [np.sqrt((_y ** 2).mean())]), 'the size is measured before the last norm'
_o, _s = stack(_X, _B, 'post')
_y = _X
for _k in range(3):
    _y = _nrm(_y + _f(_y, _k))
assert np.allclose(_o, _y) and len(_s) == 3 and np.allclose(_s, 1, atol=1e-5), 'post: norm(X + f(X)), so the size is always 1'
_y = _X
for _k in range(3):
    _y = _y + _f(_y, _k)
assert np.allclose(stack(_X, _B, 'none')[0], _y), 'none: no norm anywhere'
assert np.array_equal(_X, _keep), 'X itself must not change'"""

write_chapter(MODULE, "td-layer-norm", SLUG, "Layer Norm and RMSNorm", [
    ("layer normalization", "For each example, subtract the mean over its features and divide by their spread. Needs no batch.", r"\gamma\frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta"),
    ("RMSNorm", "Divide each example by the root of the mean square of its features. No mean is subtracted.", r"\gamma\frac{x}{\sqrt{\overline{x^2} + \varepsilon}}"),
    ("group normalization", "Layer norm over groups of channels. For image layers with small batches."),
    ("pre-norm", "The normalization sits before the block, in the side street: the road stays free.", r"x + f(\text{norm}(x))"),
    ("post-norm", "The normalization sits after the addition, so on the road itself.", r"\text{norm}(x + f(x))"),
    ("residual path", "The road on which x runs through the whole network, while each block only adds something to it."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, """
**Turn the box by ninety degrees,** and then put it in the right place. At the end, you'll send a signal through 48 blocks.

1. `layer_norm` and `group_norm`: everybody listens to himself.
2. `RMSNorm`, there and back. The tests compare with tiny steps.
3. `stack`: before, after, or not at all.

Then read the output. How loud does the road get? And what happens if you leave out a whole block, at the front or at the back? Think about what this tells you about the last blocks of a very deep network.""", STARTER, [
    ("Everybody for himself", "Layer norm and group norm.", M1), ("Half is enough", "RMSNorm, with its way back.", M2), ("The open road", "48 blocks with the norm in three different places.", M3)]))
