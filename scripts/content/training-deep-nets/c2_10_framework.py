"""
Generates C2.10 "Build Your Own Framework" (in our own words).

Run from the repo root (needs scikit-learn for the measured table):
    python3 scripts/content/training-deep-nets/c2_10_framework.py
Check with scripts/content/verify_chapter.py.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from chapter_kit import *  # noqa: E402,F403
import numpy as np  # noqa: E402
from sklearn.datasets import load_digits  # noqa: E402

MODULE, SLUG = "training-deep-nets", "10-build-your-own-framework"
SOLUTION = open(os.path.join(HERE, "solutions", SLUG + ".apply.py")).read()
lib = {}
exec(SOLUTION, lib)
Linear, ReLU, Dropout, LayerNorm, Sequential, Residual, AdamW, fit, evaluate = (lib[k] for k in "Linear ReLU Dropout LayerNorm Sequential Residual AdamW fit evaluate".split())

X, y = load_digits(return_X_y=True)
X = (X - X.mean()) / X.std()
mix = np.random.default_rng(0).permutation(len(y))
X, y = X[mix], y[mix]
TRAIN, VAL, TEST = (X[:1000], y[:1000]), (X[1000:1300], y[1000:1300]), (X[1300:], y[1300:])


def block(r, n, p=0.0):
    return Residual(Sequential(LayerNorm(n), Linear(r, n, 2 * n), ReLU(), Dropout(r, p), Linear(r, 2 * n, n, 0.0)))


cosine = lambda q: min(1, q / 0.1) * 0.5 * (1 + math.cos(math.pi * q))
MODELS = [
    ("Linear only", lambda r: Sequential(Linear(r, 64, 10, 0.1)), None),
    ("One hidden layer", lambda r: Sequential(Linear(r, 64, 64), ReLU(), Linear(r, 64, 10, 0.1)), None),
    ("13 hidden layers, no road", lambda r: Sequential(*[q for _ in range(13) for q in (Linear(r, 64, 64), ReLU())], Linear(r, 64, 10, 0.1)), None),
    ("6 residual blocks", lambda r: Sequential(Linear(r, 64, 64), *[block(r, 64) for _ in range(6)], LayerNorm(64), Linear(r, 64, 10, 0.1)), None),
    ("6 blocks + dropout + schedule", lambda r: Sequential(Linear(r, 64, 64), *[block(r, 64, 0.3) for _ in range(6)], LayerNorm(64), Linear(r, 64, 10, 0.1)), cosine),
]
RESULTS = []
for name, make, schedule in MODELS:
    got = []
    for seed in range(5):
        r = np.random.default_rng(seed)
        net = make(r)
        h = fit(net, AdamW(net.params(), 0.003), TRAIN, VAL, 15, schedule=schedule, patience=5, seed=seed)
        got.append((h[-1][0], *evaluate(net, *TEST)))
    got = np.array(got)
    RESULTS.append([name, f"{sum(p.value.size for p in net.params()):,}", f"{got[:, 0].mean():.3f}", f"{got[:, 1].mean():.3f}", f"{100 * got[:, 2].mean():.1f}%"])
print("models", *RESULTS, sep="\n")
COUNT = sum(p.value.size for p in net.params())

# by hand
assert 64 * 128 + 128 == 8320 and 128 * 64 + 64 == 8256 and 128 + 8320 + 8256 == 16704 and 4160 + 6 * 16704 + 128 + 650 == 105162 == COUNT
p = lib["Param"](np.array([2.0]))
o = AdamW([p], 0.01, 0.1)
p.slope[...] = 0.5
o.step()
assert near(p.value[0], 1.988, 1e-6)
assert -(-1000 // 64) == 16 and 15 * 16 == 240
two = Sequential(Linear(np.random.default_rng(0), 1, 1), ReLU(), Linear(np.random.default_rng(0), 1, 1))
a, _, b = two.layers
a.W.value[...], a.b.value[...], b.W.value[...], b.b.value[...] = 3, 1, 2, 0
assert two.forward(np.array([[2.0]]))[0, 0] == 14 and two.backward(np.array([[1.0]]))[0, 0] == 6
assert b.W.slope[0, 0] == 7 and a.W.slope[0, 0] == 4 and a.b.slope[0] == 2

TRACE = """x = 2.0
h1 = 3.0 * x + 1.0
h2 = max(0.0, h1)
out = 2.0 * h2
d = 1.0
slope_w2 = h2 * d
d = d * 2.0
slope_w1 = x * d
d = d * 3.0
with_road = 1.0 + d"""

CODE_MINI = """import numpy as np
class Linear:
    def __init__(self, rng, a, b): self.W, self.b = (2 / a) ** 0.5 * rng.normal(size=(a, b)), np.zeros(b)
    def forward(self, X): self.X = X; return X @ self.W + self.b
    def backward(self, D): self.dW, self.db = self.X.T @ D, D.sum(axis=0); return D @ self.W.T
    def step(self, rate): self.W -= rate * self.dW; self.b -= rate * self.db

class ReLU:
    def forward(self, X): self.on = X > 0; return X * self.on
    def backward(self, D): return D * self.on
    def step(self, rate): pass

class Sequential:
    def __init__(self, *layers): self.layers = layers
    def forward(self, X):
        for l in self.layers: X = l.forward(X)
        return X
    def backward(self, D):
        for l in self.layers[::-1]: D = l.backward(D)
        return D
    def step(self, rate):
        for l in self.layers: l.step(rate)

rng = np.random.default_rng(0)
angle = rng.uniform(0.5, 9, 400)                               # two spirals, wound into each other
side = np.repeat([0, np.pi], 200)
X = np.c_[angle * np.cos(angle + side), angle * np.sin(angle + side)] / 5
t = (side > 0) * 1.0

for name, net in (('only linear', Sequential(Linear(rng, 2, 1))),
                  ('one box inside another', Sequential(Sequential(Linear(rng, 2, 64), ReLU()), Sequential(Linear(rng, 64, 64), ReLU()), Linear(rng, 64, 1)))):
    for _ in range(1500):
        p = 1 / (1 + np.exp(-net.forward(X)[:, 0]))
        net.backward(((p - t) / 400)[:, None])
        net.step(0.3)
    print(f'{name:23} {np.mean((p > 0.5) == t):.0%} right')"""

CODE_ADD = """import numpy as np
rng = np.random.default_rng(0)
X, t, w = rng.normal(size=(64, 3)), rng.normal(size=64), rng.normal(size=3)
slope = lambda A, b: 2 * A.T @ (A @ w - b) / len(b)

whole = slope(X, t)
total = np.zeros(3)
for a in range(0, 64, 16):
    total += slope(X[a:a + 16], t[a:a + 16]) / 4               # four small portions, each one counts a quarter
print('one batch of 64      :', whole.round(6))
print('4 portions of 16     :', total.round(6))
print('the same?            :', np.allclose(whole, total))

total = np.zeros(3)
for a in range(0, 64, 16): total += slope(X[a:a + 16], t[a:a + 16])
print('without the quarter  :', (total / whole).round(2), 'times too large')"""

CODE_WORK = """import io
import numpy as np
from sklearn.datasets import load_digits
X, y = load_digits(return_X_y=True)
X = (X - X.mean()) / X.std()

class Training:                                                # a small model, and everything that belongs to its state
    def __init__(self):
        r = np.random.default_rng(0)
        self.w = {'W1': 0.17 * r.normal(size=(64, 48)), 'W2': 0.02 * r.normal(size=(48, 10))}
        self.m, self.v = ({k: np.zeros_like(a) for k, a in self.w.items()} for _ in range(2))
        self.t, self.place = 0, 0                              # the counter of Adam, and the place in the data
    def step(self):
        j = np.random.default_rng(self.place).integers(0, 1200, 64)
        self.t, self.place = self.t + 1, self.place + 1
        H = np.maximum(0, X[j] @ self.w['W1'])
        S = H @ self.w['W2']
        P = np.exp(S - S.max(axis=1, keepdims=True)); P /= P.sum(axis=1, keepdims=True)
        loss = -np.log(P[np.arange(64), y[j]]).mean()
        D = (P - np.eye(10)[y[j]]) / 64
        g = {'W2': H.T @ D, 'W1': X[j].T @ ((D @ self.w['W2'].T) * (H > 0))}
        for k in self.w:
            self.m[k] = 0.9 * self.m[k] + 0.1 * g[k]
            self.v[k] = 0.999 * self.v[k] + 0.001 * g[k] ** 2
            self.w[k] = self.w[k] - 0.003 * self.m[k] / (1 - 0.9 ** self.t) / (np.sqrt(self.v[k] / (1 - 0.999 ** self.t)) + 1e-8)
        return loss
    def save(self):
        f = io.BytesIO()
        np.savez(f, t=self.t, place=self.place, **{f'{part}_{k}': a for part in 'wmv' for k, a in getattr(self, part).items()})
        return f.getvalue()
    def load(self, data, everything=True):
        with np.load(io.BytesIO(data)) as f:
            for part in ('wmv' if everything else 'w'): setattr(self, part, {k: f[f'{part}_{k}'] for k in self.w})
            self.place = int(f['place'])
            if everything: self.t = int(f['t'])

a = Training()
for _ in range(600): a.step()
saved = a.save()                                               # here the electricity goes off
through = [a.step() for _ in range(100)]

b = Training(); b.load(saved)
c = Training(); c.load(saved, everything=False)                # only the weights, as many people do
all_of_it, only_w = [b.step() for _ in range(100)], [c.step() for _ in range(100)]
print('file size:', len(saved) // 1024, 'KB')
print('everything saved  : exactly the same as without a break?', through == all_of_it)
print('only the weights  : exactly the same as without a break?', through == only_w)
for n in (1, 5, 10, 50):
    print(f'step {600 + n}: without a break {np.mean(through[max(0, n - 5):n]):.3f}   only the weights {np.mean(only_w[max(0, n - 5):n]):.3f}')"""

UNDERSTAND = [
    story("The Tiffin Carrier", r"""
At noon, hundreds of lunch boxes travel through the city. Meena looks after twenty of them.

Each carrier consists of round steel boxes that are stacked on top of each other. Rice at the bottom, dal above it, then vegetables, and a sweet at the top. A clamp holds everything together.

"Who decided what goes into which box?" asks the niece.

"Nobody," says Meena. "That's just it. Each box has the same edge. So each one fits onto every other one. Mrs Rao wants two boxes, and her son wants five. The man who carries them doesn't need to know what's inside. He only needs the handle."

The niece turns a box in her hand. In the edge, there's a small groove. That's all.

"And if somebody invents a new dish?"

"Then he puts it into a box with this edge," says Meena, "and it fits." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
You've built all the parts: layers, activations, starts, optimizers, schedules, dropout, norms, roads. But each time anew, each time a bit differently, and each time in one long function.

Now you'll give them all *the same edge*. What comes out is a small library of about 150 lines, with which you can build any network in this course so far. And you'll recognise PyTorch in it, because that's exactly how it's built inside. Five parts:

1. **The edge:** what a layer has to be able to do.
2. **Boxes inside boxes:** whole networks as one layer.
3. **The optimizer,** which knows nothing about layers.
4. **The loop:** training, measuring, stopping, saving.
5. **Your library and PyTorch:** what's the same, and what's missing.

You need the whole of C2. A good place for a break is after part 3."""),
    callout("u-edge", "definition", "Part 1: The edge", r"""
Every [[layer]] has to be able to do exactly two things, and a third one if it has weights:

- **`forward(X)`**: calculate the output, and *remember* what's needed for the way back.
- **`backward(D)`**: gets the blame for its output. It calculates the slopes of its own weights, and returns the blame for its *input*.
- **`params()`**: a list of its weights.

That's all. A layer doesn't know what comes before it, what comes after it, which loss is used, or who changes its weights.

Such an agreement is called an **[[interface]]**. It has a big advantage: ten layers, three containers and five optimizers give you *thousands* of networks, and not ten."""),
    worked("u-we-hand", "Once there and once back, through three boxes", [
        ("The boxes", r"`Linear` with $w = 3, b = 1$. `ReLU`. `Linear` with $w = 2, b = 0$. The input: $x = 2$."),
        ("Forwards", r"$3 \cdot 2 + 1 = 7$. Then $7$ (positive, so it passes). Then $2 \cdot 7 = 14$."),
        ("Who has remembered what?", r"Box 1: the 2. Box 2: *switched on*. Box 3: the 7."),
        ("Backwards, with the blame 1", r"Box 3: slope of $w$ is $7 \cdot 1$, and it passes on $1 \cdot 2 = 2$. Box 2: on, so it passes on the 2."),
        ("Box 1", r"Slope of $w$: $2 \cdot 2 = 4$. Slope of $b$: $2$. It passes on: $2 \cdot 3 = 6$."),
        ("Check", r"Move $x$ from 2 to 2.01: $3 \cdot 2.01 + 1 = 7.03$, times 2 is $14.06$. So $0.06$ for $0.01$: slope 6 ✓.")],
        "No box has ever looked into another one, and yet the result is right."),
    callout("u-param", "definition", "A weight is more than a number", r"""
Layers and the optimizer have to talk to each other, without knowing each other. For this, there's a small object, the **[[parameter]]**:

- `value`: the numbers themselves,
- `slope`: the slope, in the same shape,
- `decay`: should weight decay pull on it? (Yes for matrices, no for $b$, $\gamma$ and $\beta$, C2.5.)

The layer writes into `slope`. The optimizer reads `slope` and changes `value`. In PyTorch, the same object is called `nn.Parameter`, with `.data` and `.grad`.

**An important detail: the layer *adds* its slope** (`+=`) and doesn't overwrite it. Why?"""),
    worked("u-we-add", "Why the slopes are added up", [
        ("Reason 1: a weight that's used twice", r"Then it gets blame from two places. By the chain rule, they're added (A4.7). With `=`, the second one would erase the first."),
        ("Where does this happen?", r"In language models, the table for reading the words and the one for choosing the next word are often *the same* matrix (E1.7)."),
        ("Reason 2: the memory is too small", r"You want a batch of 64, but only 16 fit. So calculate four times with 16, and let the slopes add up. Then take *one* step."),
        ("Be careful with the mean", r"Each portion gives a mean over 16. Example: the slopes $3, 5, 2, 6$. Added up: 16. Right is the mean: 4."),
        ("So", r"Multiply each portion by $\frac14$. Otherwise, the slope is four times too large."),
        ("The price", r"Before each new step, somebody has to set the slopes to 0. That's `zero_grad()`, and forgetting it was a patient in C2.9.")],
        "Adding up is more work for the one who uses it, but it makes two things possible that wouldn't work otherwise."),
    worked("u-we-tied", "One weight in two places", [
        ("The network", r"$w = 2$ is used twice: $h = w \cdot x$ and $y = w \cdot h$. The input: $x = 3$."),
        ("Forwards", r"$h = 6$, $y = 12$."),
        ("Backwards, second place", r"The blame 1 arrives. Slope: $h \cdot 1 = 6$. Passed on: $2$."),
        ("Backwards, first place", r"Slope: $x \cdot 2 = 6$."),
        ("Added up", r"$6 + 6 = 12$."),
        ("Check", r"$y = w^2x = 3w^2$, and its derivative is $6w = 12$ ✓. With `=` instead of `+=`, it would have been 6: half as much, and without any error message.")],
        "Whether a weight is used once, twice or a thousand times: adding up is always right."),
    quick("u-qc-back", "A `Linear` layer has the input 5 and the weight 3. The blame 0.5 arrives from behind. Which blame does it pass on to the front?", "1.5", r"$0.5 \cdot 3$. And the slope of its own weight is $0.5 \cdot 5 = 2.5$. Input and weight swap their roles."),
    callout("u-boxes", "key-idea", "Part 2: Boxes inside boxes", r"""
What about several layers, one after the other? That's a **[[container]]**:

```
class Sequential(Layer):
    def forward(self, X):
        for layer in self.layers: X = layer.forward(X)
        return X
    def backward(self, D):
        for layer in reversed(self.layers): D = layer.backward(D)
        return D
    def params(self):
        return [p for layer in self.layers for p in layer.params()]
```

Do you notice something? A container has `forward`, `backward` and `params`. So **it's itself a layer!** It can be put into another container, and that one into another one.

And the residual connection from C2.8 becomes *four lines*: a box that contains another box and adds its input to the output. What's inside is none of its business."""),
    worked("u-we-calls", "Who calls whom?", [
        ("The network", r"`Sequential(A, Residual(Sequential(B, C)), E)`. Somebody calls `net.forward(X)`."),
        ("Forwards", r"The outer box calls A. Then it calls the Residual. This one calls its inner Sequential, which calls B and then C. Then the Residual adds X. Then the outer box calls E."),
        ("The order of the layers", r"A, B, C, *plus*, E."),
        ("Backwards", r"The outer box goes through its list from behind: E, then the Residual, and then A. Inside the Residual: C and then B."),
        ("The order on the way back", r"E, *copy*, C, B, *add up*, A. Exactly the mirror image, and nobody has written it down anywhere."),
        ("What did the outer box know?", r"That it has three children. It doesn't even know that the one in the middle consists of two layers.")],
        "Each box only reverses its own small list. Together, they reverse the whole network."),
    worked("u-we-count", "A block, built and counted", [
        ("The block", r"`Residual(Sequential(LayerNorm(64), Linear(64, 128), ReLU(), Dropout(0.3), Linear(128, 64)))`"),
        ("LayerNorm", r"$\gamma$ and $\beta$: $2 \cdot 64 = 128$."),
        ("The two Linear layers", r"$64 \cdot 128 + 128 = 8{,}320$ and $128 \cdot 64 + 64 = 8{,}256$."),
        ("ReLU, Dropout, Residual", r"0. They have nothing to learn."),
        ("One block", r"$16{,}704$."),
        ("The whole network", r"Input layer $4{,}160$, six blocks $100{,}224$, last norm $128$, output $650$. Together $105{,}162$."),
        ("How does the program know that?", r"`sum(p.value.size for p in net.params())`. The question goes down through all the boxes, and the answers come back up.")],
        "Nobody has a list of all the weights. Each box only asks the boxes inside it."),
    worked("u-we-error", "An error message that helps", [
        ("The mistake", r"`Sequential(Linear(64, 32), ReLU(), Linear(64, 10))`. The last box expects 64 numbers, but gets 32."),
        ("What NumPy says", r"*matmul: Input operand 1 has a mismatch in its core dimension 0 (size 64 is different from 32)*. Where? In which layer? In a network with 50 layers, the search begins."),
        ("What it could say", r"*Box 2 (Linear) expects 64 numbers, but gets 32 from box 1 (ReLU).*"),
        ("How much work is that?", r"Two lines in `Sequential.forward`: catch the error, and raise it again with the number of the box."),
        ("Nested", r"If each container adds its own number, the message becomes a path: `2 → inner → 0`. You'll write such a check in Practice."),
        ("The saving", r"Two lines once, against five minutes of searching, every week, for everybody who uses the library.")],
        "An error message is a letter to somebody who's stuck at the moment. Usually, that's you."),
    viz("u-viz-size", "How fast does such a network grow?", "function-plot", {
        "x": {"min": 16, "max": 512, "label": "width n"}, "y": {"min": 0, "max": 5, "label": "weights, in millions"},
        "params": [{"name": "d", "min": 1, "max": 24, "step": 1, "value": 6, "label": "number of blocks"}, {"name": "k", "min": 1, "max": 4, "step": 1, "value": 2, "label": "how many times wider inside the block"}],
        "functions": [{"expr": "d*2*k*x^2/1000000", "label": "all the blocks", "color": PURPLE}, {"expr": "105162/1000000", "label": "our network", "color": GREY, "dashed": True}],
        "instructions": "Twice the number of blocks: twice the weights. Twice the width: four times the weights! With the same number of weights, would you rather build deep or wide? Look for two settings with 2 million each."}),
    callout("u-mode", "note", "Two states: training and testing", r"""
Dropout and batch norm behave differently in training and in testing (C2.5, C2.6). Each layer therefore has a switch, `training`.

But the switch has to reach *every* box, even the innermost one. So each container passes it on to its children:

```
def train(self, on=True):
    self.training = on
    for child in self.children(): child.train(on)
```

In PyTorch, it's exactly the same: `model.train()` and `model.eval()`. And if you've put your layers into an ordinary Python list, PyTorch doesn't know that they're children. Then the switch doesn't reach them, and neither do the optimizer and `.to("cuda")`. That's why there's `nn.ModuleList`."""),
    callout("u-opt", "definition", "Part 3: The optimizer knows nothing about layers", r"""
It gets a flat list of parameters, and that's its whole world:

- `zero()`: all the slopes to 0.
- `step()`: change each `value` with the help of its `slope`.

Whether a parameter belongs to a layer norm or an attention, it doesn't know. That's why *every* optimizer works with *every* network.

For AdamW, it keeps two more arrays for each parameter, $m$ and $v$, and *one* counter $t$ for all of them (C2.3). This means: with Adam, a training run needs *three times* the memory of the weights, plus the slopes."""),
    worked("u-we-adamw", "The first step of AdamW, for one weight", [
        ("Given", r"`value` $= 2$, `slope` $= 0.5$, rate $0.01$, weight decay $0.1$."),
        ("Averages", r"$m = 0.1 \cdot 0.5 = 0.05$ and $v = 0.001 \cdot 0.25 = 0.00025$."),
        ("Corrected for the start", r"$\hat m = \frac{0.05}{0.1} = 0.5$ and $\hat v = \frac{0.00025}{0.001} = 0.25$."),
        ("Weight decay, separately", r"$2 - 0.01 \cdot 0.1 \cdot 2 = 1.998$."),
        ("The step", r"$1.998 - 0.01 \cdot \frac{0.5}{\sqrt{0.25}} = 1.988$."),
        ("And if it were a bias?", r"`decay` is `False`, so without the 0.002: $1.99$."),
        ("A good test", r"In the first step, each weight moves by exactly the learning rate, whatever its slope is. This is how you find most of the mistakes in your own Adam.")],
        "Look for cases in which you know the result beforehand. They're the best tests."),
    callout("u-loop", "key-idea", "Part 4: The loop", r"""
```
for epoch in range(epochs):
    shuffle
    for each batch:
        opt.rate = top * schedule(t / steps)        # C2.4
        opt.zero()
        loss, D = cross_entropy(net.forward(X), y)
        net.backward(D)
        opt.step()
    new = evaluate(net, validation)                 # switched to testing!
    better than ever?  ->  keep a COPY of the weights
    not better for a long time?  ->  stop
put the best weights back
```

About twenty lines, and nearly every training run in the world looks like this. Six places where it goes wrong:

1. `zero()` forgotten. 2. Not shuffled. 3. Validated in training mode. 4. Forgot to switch *back*. 5. Kept the weights without copying them, so that they keep on changing. 6. Used the *last* weights and not the best ones."""),
    worked("u-we-steps", "How many steps are there?", [
        ("The data", r"1,000 digits, batch 64: $\frac{1000}{64} = 15.6$. So 16 batches, and the last one only has 40 examples."),
        ("15 epochs", r"$15 \cdot 16 = 240$ steps."),
        ("The schedule", r"10% warm-up: 24 steps. That's one and a half epochs. So a schedule counts *steps*, and not epochs."),
        ("The mean loss of an epoch", r"The last batch is smaller. So weight it: $\frac{15 \cdot 64 \cdot \ell + 40 \cdot \ell_{16}}{1000}$, and don't simply average 16 numbers."),
        ("If it's stopped early", r"Then the schedule hasn't arrived at 0 yet. Early stopping and a cosine schedule don't go together very well. With a schedule, people usually train to the end.")],
        "Write down the number of steps before you start. Most of the settings depend on it."),
    fill("u-fill", "Early stopping with a patience of 3", [
        ("The validation losses are 0.50, 0.30, 0.25, 0.27, 0.26, 0.28, 0.20. In which epoch is the best value up to the sixth one? (Count from 1)", "3"), ("How many epochs without an improvement are there after epoch 5?", "2"), ("After which epoch is the training stopped?", "6"), ("Which validation loss do the weights that are put back have?", "0.25"), ("Which value would have come with more patience?", "0.20")],
        "Patience is a bet. Too little, and you miss the 0.20. Too much, and you wait for nothing."),
    worked("u-we-save", "What has to be saved?", [
        ("In order to use the network", r"The weights. For us, $105{,}162 \cdot 4$ bytes $= 0.42$ MB. And how the network is built, as well as the mean and the standard deviation of the data!"),
        ("In order to continue the training", r"Also $m$ and $v$: three times as much, $1.26$ MB. The counter $t$. The place in the schedule. The state of the random numbers."),
        ("What happens without m and v?", r"Adam starts from scratch: small averages, and the correction for the start. In our experiment in Reinforce, the loss rises from 0.010 to 0.016, and after 50 steps, that's over. With a small network, it's harmless. If the *schedule* also starts anew, it isn't."),
        ("And without t?", r"If $m$ and $v$ are there but $t = 0$, the correction divides by $0.1$ although there's nothing to correct. $\hat m$ becomes 10 times too large, and $\sqrt{\hat v}$ about 32 times. So the first steps are only a third as large as they should be. No disaster, but not the same training run any more."),
        ("The test", r"Train 200 steps in one go. Then 100 steps, save, load, 100 steps. *Exactly* the same numbers have to come out.")],
        "You'll carry out this test in Reinforce. With large models, which train for months, everything depends on it."),
    compare("u-table-models", "The same library, five networks (1,000 digits for training, 497 for testing, mean of 5 random starts)", ["Network", "Weights", "Loss in training", "Loss on new digits", "Right on new digits"], RESULTS),
    worked("u-we-models", "Read the table with everything from C2", [
        ("What was needed for five networks?", "Five different lines. The library, the optimizer and the loop stayed the same."),
        ("13 layers without a road", "More than ten times as many weights as with one hidden layer, and yet *worse*. That's the degradation problem from C2.8."),
        ("6 residual blocks", "13 matrices in the blocks and the input layer, so just as deep. Now the depth does no harm any more."),
        ("Is 98% really better than 97.6%?", "By half a per cent, with 497 images. Chance alone makes up about 0.6%. So we *can't* say that from this table. The loss on new digits is a little more sensitive, and it does look better there."),
        ("The honest conclusion", "For these tiny pictures, one hidden layer is enough. It has 4,810 weights and trains twenty times as fast. We'd deliver *this one*.")],
        "A library lets you ask such questions in minutes. Answering them honestly is still up to you."),
    callout("u-test", "note", "How do you test a library?", r"""
Whoever builds on a library trusts it. So each part gets a test with a *known* answer:

- **Each layer:** a gradient check (C2.9), for the weights *and* for the input.
- **Each container:** compare with the same calculation written by hand.
- **Residual with a zero start:** the output has to be exactly the input.
- **Dropout in test mode:** the output has to be exactly the input.
- **Optimizer:** the first step, calculated on paper.
- **The whole:** 20 examples to a loss of 0.
- **Saving:** with and without a break, exactly the same.

With such tests, you can rebuild something two months later without being afraid."""),
    compare("u-table-torch", "Part 5: Your library and PyTorch", ["Yours", "PyTorch", "What's different there?"], [
        ["`Param`", "`nn.Parameter`", "`.grad` is `None` at first, and not 0"], ["`Layer`", "`nn.Module`", "Finds its children and weights by itself"], ["`Sequential`, `Residual`", "`nn.Sequential`; write `x + f(x)` yourself", "No `backward` necessary"], ["`train(False)`", "`model.eval()`", "Plus `torch.no_grad()`, so that nothing is remembered"],
        ["`cross_entropy` returns loss and blame", "`F.cross_entropy`, then `loss.backward()`", "The blame comes from autograd"], ["`AdamW`", "`torch.optim.AdamW`", "Different settings by *parameter groups*, and not with `decay`"], ["`fit`", "doesn't exist!", "You write it yourself, or use Lightning or the Hugging Face Trainer"]]),
    callout("u-missing", "key-idea", "What's still missing", r"""
**Autograd.** In your library, somebody has to write a `backward` for each layer. PyTorch writes down each calculation while it's running, and walks back through this list by itself (A4.7, C3.1). So you only need `forward`. For your library, that would be about 100 additional lines: each operation (`+`, `@`, `max`) gets its own small `backward`.

**The graphics card.** NumPy only calculates on the CPU. With large matrices, a GPU is 10 to 100 times faster (C3.5).

**Everything else:** several machines, half precision, hundreds of layers, and ten years in which others have found the mistakes.

So you won't *use* your library in everyday life. But from now on, no line in PyTorch is magic any more: behind each one, there's something that you've built yourself once."""),
    pitfall("u-pitfall-share", "A weight is used twice? Then I'll simply put the same layer into the list twice.", "With your library, that goes wrong: the layer remembers *one* input. In the second pass, it overwrites the first one, and on the way back, both slopes are calculated with the second input. No error message! Two ways out: two layers that share the same `Param` object (each one remembers its own input, and the slopes are added). Or the layer keeps a *stack* of inputs. PyTorch doesn't have this problem, because it notes down the inputs for each operation and not for each layer. So there, the same layer may appear twice."),
    counter("u-counter", "More layers in the library, or a better loop?",
            "My library gets better if I build in as many kinds of layers as possible.",
            "That's what most people think, and it's why there are so many abandoned libraries with 40 layers. What decides whether people like to work with it are the boring things: clear error messages if the shapes don't match; a loop that saves and can be continued; the same result with the same random start; tests. When PyTorch won out against older libraries, it wasn't because of more layers, but because you could simply set a breakpoint in it and look inside. Build few parts, but those so well that you never have to think about them again."),
    deeper("u-deeper", "Recording, tying, lazy layers, and how the large ones do it", r"""
**Define-by-run and define-and-run.** PyTorch writes down the calculation *while* it's running. So an `if` or a loop may look different in each pass. Older libraries first built the whole plan, and then executed it: harder to debug, but easier to speed up. Today, both are combined: you write freely, and `torch.compile` makes a fast plan out of it. JAX works with *functions* instead of objects: `grad(loss)` is itself a function (C3.7).

**Why are backward functions so short?** Each one only needs "blame times derivative", and never the whole derivative matrix. For a layer with 1,000 inputs and outputs and a batch of 64, the complete matrix would have four billion entries.

**Parameter groups.** In practice, one finds for example: matrices with weight decay, norms and biases without; the last layer with a ten times higher rate than the pre-trained part. Each group is a list of parameters with its own settings.

**Checkpointing (recalculating).** `forward` remembers a lot. Instead of this, one can only save the input of each block and calculate the rest *once more* on the way back. About 30% more time, and far less memory. With your interface, that's a container of 8 lines: in `backward`, it first calls `forward` once again. But watch out for dropout: the second time, it needs the *same* random numbers.

**Hooks.** A way to look inside without changing the layer: a list of functions that are called after each `forward`. This is how you measure dead units or update ratios in someone else's network.

**Names.** When saving, each weight needs a name, such as `layers.3.inner.0.W`. It arises by itself from the path through the boxes. And it's the reason why an old file no longer fits if you've built in an additional container."""),
    summary(["Every layer has the same edge: forward remembers, backward calculates its own slopes and passes the blame on, and params lists the weights.", "A container is itself a layer. So you can nest as deeply as you like.", "Slopes are added up. This makes shared weights and small memory possible, but it needs zero().",
             "The optimizer only sees a list of parameters, and the layers know nothing about the optimizer.", "The loop: shuffle, schedule, zero, there, back, step, validate in test mode, keep a copy of the best weights.", "To continue a training run, you need more than the weights: m, v, t, the schedule and the random numbers.", "PyTorch is built in the same way. What's added is autograd, the graphics card, and a lot of experience."],
            [r"D_{\text{in}} = D\,W^\top", r"\nabla W \mathrel{+}= X^\top D", r"D_{\text{in}} = D + D_f"]),
]

REINFORCE = ([
    trace_block("r-trace", "Once there and once back, through three boxes", TRACE, ["The input. Box 1 remembers it.", "Box 1: Linear with w = 3 and b = 1.", "Box 2: ReLU. It remembers: switched on.", "Box 3: Linear with w = 2. It has remembered the 7.", "The blame arrives at the end.", "Box 3: its own slope is the input times the blame.", "Box 3 passes on: blame times weight.", "Box 1: its own slope. (The ReLU was on, so the blame came through unchanged.)", "Box 1 passes on: blame times weight.", "If the whole thing were inside a Residual, the road would add another 1."], [(3, "out"), (5, "slope_w2"), (7, "slope_w1"), (9, "with_road")]),
    runnable("r-code-mini", "A whole library in 20 lines: two spirals", CODE_MINI),
    runnable("r-code-add", "A large batch in small portions", CODE_ADD),
    runnable("r-code-work", "The way you'd do it at work: the electricity goes off in the middle of the training", CODE_WORK, ("numpy", "scikit-learn")),
    spot("Find the flaw", ["A layer remembers its input in `forward`, because it needs it in `backward`.", "It adds its slope to what's already there, because a weight might be used twice.", "For early stopping, we note `best = net.params()` in the best epoch.", "At the end, the best weights are put back."], 2,
         "`net.params()` returns the *same* objects that the optimizer goes on changing. So at the end, `best` contains the last weights, and not the best ones. You need a copy: `[p.value.copy() for p in net.params()]`. In PyTorch, people fall into the same trap with `model.state_dict()`: there, you need `copy.deepcopy`."),
    matching("Who's responsible for what?", [("Remembers the input, and calculates the slope", "layer"), ("Passes forward, backward and the switch on to others", "container"), ("Changes the values, and keeps m and v", "optimizer"), ("Shuffles, validates and stops", "training loop"), ("Provides the first blame", "loss function")],
             "If one of them has to know something about another one's inside, the edge isn't clean."),
    cards([("The three functions of a layer?", "forward, backward, params."), ("Why does backward add with +=?", "Shared weights, and large batches in small portions."), ("Why is a container itself a layer?", "It has the same three functions."), ("What does the optimizer see?", "A flat list of parameters. Nothing else."),
           ("What's missing if you only save the weights?", "m, v, t, the place in the schedule, and the state of the random numbers."), ("What does PyTorch have that your library doesn't?", "Autograd and the graphics card."), ("The best test for a container?", "A gradient check through the whole.")]),
    explain("In 3–5 sentences, explain to a friend why it pays to give all the layers of a network the same three functions.", "If every layer can do forward, backward and params, then the layers can be combined in any order, without knowing each other. A container with several layers has the same three functions, so it can be used like a single layer, and even be nested. The optimizer only needs the list of weights, so every optimizer works with every network. If I invent a new layer, I only write these functions, and everything else, such as the training loop, saving and testing, keeps on working.",
            ["Layers can be combined freely, without knowing each other", "A container is itself a layer, so nesting is possible", "The optimizer and the loop work with every network", "Something new only has to keep to the edge"]),
], practices([
    ("calculator", r"`Sequential(Linear(w=2, b=1), ReLU(), Linear(w=-3, b=0))`, input $x = 4$. (a) Calculate forwards. (b) Calculate backwards with the blame 1: both slopes of each `Linear`, and the blame for $x$. (c) Now put the whole thing into a `Residual`. What comes out forwards, and which blame for $x$? (d) The loop calls `backward` twice without `zero()` in between. Which slope does the first $w$ have now?",
     r"""**(a)** $2 \cdot 4 + 1 = 9$, ReLU: $9$, $-3 \cdot 9 = -27$.

**(b)** Last layer: slope of $w$ is $9$, and of $b$ it's $1$. Blame passed on: $-3$. ReLU: on, so $-3$. First layer: slope of $w$ is $4 \cdot (-3) = -12$, and of $b$ it's $-3$. Blame for $x$: $-3 \cdot 2 = -6$.

**(c)** $4 + (-27) = -23$. Blame: $1 + (-6) = -5$. The slopes of the weights are the same as before.

**(d)** $-24$. This is right if you *wanted* to add two portions, and a mistake otherwise."""),
    ("help", r"You want to add a new layer to your library: `Scale`, which multiplies everything by *one* learned number $g$. Write `forward`, `backward` and `params` in words or in code. What does $g$ start at if the layer should do nothing at the beginning? Should weight decay pull on it? And name three tests for the layer, each with the expected result.",
     r"""```
class Scale(Layer):
    def __init__(self):
        self.g = Param(np.ones(1), decay=False)
    def params(self):
        return [self.g]
    def forward(self, X):
        self.X = X
        return X * self.g.value
    def backward(self, D):
        self.g.slope += (D * self.X).sum()
        return D * self.g.value
```

**Why `.sum()`?** The same number $g$ is used for *every* example and *every* feature. So its blame comes from everywhere, and it's added up.

**Start:** $g = 1$. (But if it stands at the end of a side street, as in C2.8: $g = 0$. Then the block does nothing.)

**Weight decay:** no. It would pull $g$ towards 0, so it would make the whole layer quieter and quieter. That's not "simpler", but a different function. The same as with $\gamma$ in a norm.

**Three tests:**
1. At the start, `forward(X)` is exactly `X`.
2. $X = (1, 2)$, $g = 3$, blame $(10, 20)$: forwards $(3, 6)$. Slope of $g$: $10 + 40 = 50$. Blame for $X$: $(30, 60)$.
3. Gradient check within a `Sequential`, for $g$ and for the input. And call `backward` twice: then the slope has to be 100.

**Popular mistake:** forgetting `+=`, or a slope with the wrong shape, such as $(64, 10)$ instead of $(1,)$. Then broadcasting turns $g$ into a matrix without any error message (C2.9)."""),
    ("help", "A team trains for five days on a rented computer. After three days, the provider switches it off. They load the saved weights and continue. The loss jumps from 0.31 to 0.55, and after two more days it's at 0.33, higher than before. What did they probably forget? Explain for each item what goes wrong without it. What would a complete saved state look like, how often would you save, and how do you test that it works?",
     r"""**What was probably forgotten:**

1. **$m$ and $v$ of Adam.** Without them, the optimizer doesn't know any more which weights need small steps. In the first steps, it relies on a single batch.
2. **The counter $t$.** It controls the correction for the start, so with a wrong $t$ the first steps have the wrong size.
3. **The place in the schedule.** This is probably the main reason here! If the schedule starts anew, then after the restart comes a warm-up up to the *highest* rate. After three days, the rate had long been small. The large steps throw the network out of its valley. That would explain why even two days later, it isn't better than before.
4. **The random numbers, and the place in the data.** If the order of the data starts from scratch, the network sees the first part again, and never sees the last part. With a language model that only reads everything once, that's a real loss.
5. **If batch norm is involved:** the stored averages.

**A complete state:** weights, $m$, $v$, $t$, step number, place in the data, random state, best validation loss, and the settings (`config`) plus the version of the program.

**How often?** As often as you can afford to lose. If an hour of computer time costs 30 euros, then every 30 minutes. Always save under a *new* name and only rename it afterwards, so that a power failure *while saving* doesn't destroy the only file. Keep the last three states, because the newest one could be from just after an explosion.

**The test:** 200 steps in one go, compared with 100 steps + save + **start a new process** + load + 100 steps. The losses have to be *exactly* the same, down to the last digit. If they only match roughly, something's missing. This test takes two minutes, and belongs *before* the five days.

**What I'd recommend to the team now:** go back to the last state before the switch-off, set the schedule by hand to day 3, and start $m$ and $v$ with a short warm-up up to the *current* rate. That's better than continuing with the damaged run."""),
    ("help", "**An open problem. There's no recipe this time.** A school wants to use your library to teach 15-year-olds how neural networks work. They don't want to hide anything, but they also don't want to overwhelm anyone. What would you leave out, what would you add, and what would you rename? Design the first lesson (45 minutes). How would you notice whether the pupils have really understood it, and not only copied it?",
     r"""There isn't only one right answer. A good one contains these thoughts:

**1. What is the *one* thing that they should take away?** Mine would be: *a network is a chain of simple boxes, and it learns because the mistake is handed back through the chain.* Everything that doesn't serve this has to go at first.

**2. Leave out:** AdamW, schedules, layer norm, dropout, batches, weight decay. Matrices as well, in the first lesson! One box with *one* weight is enough to show everything: forwards, backwards, step.

**3. Add:** things that *show* what's happening. A `print` in each box: *"I got 7, remembered 7, and pass on 14."* A drawing on which the numbers run back and forth. And error messages that help: not `shapes (64,) (32,) not aligned`, but *"Box 2 expects 32 numbers, but got 64 from box 1."*

**4. Rename:** `backward` → `hand_back_blame`. `slope` is good, `gradient` can come later. But I'd always mention the real names, so that they recognise them in PyTorch one day.

**5. The first lesson, without a computer:**
- *10 minutes:* four pupils stand in a row, and each one is a box. The first one always multiplies by 3, the second one adds 1, and so on. A number on a piece of paper walks through. Each one notes down what he got.
- *10 minutes:* the target was 20, and 14 came out. What now? Who's to blame? The mistake walks *back*, and each one works out: if *I* had been a bit larger, how much would it have changed at the end?
- *15 minutes:* each one changes his number a little. Again from the beginning. Is it closer to 20? Three or four rounds. They see it learning, and *they* were the network.
- *10 minutes:* now look at the program with the two functions. They recognise themselves in it.

**6. Have they understood it?** Not by having them explain `backward`. Give them something *new*:
- *"Invent a box of your own. What does it have to do on the way back?"* Whoever can do this has understood it.
- *"I've built in a mistake: box 2 doesn't pass any blame on. What will happen to box 1, and what to box 3?"* Let them guess *first*, and then run it.
- *"Why does each box have to remember its input?"*

If they only change numbers until it works, I've explained it badly.

**7. What I'd be honest about:** that our version is slow, and that the real ones don't work any differently, only faster. And that nobody knows exactly why it works so well. 15-year-olds are allowed to know that there are still open questions.

**How would I check my own plan?** Try it out with three pupils before I do it with thirty, and say nothing while they're puzzling. Where they get stuck, my design is bad, and not the pupils.

If you left out more than you added, you've understood what a good interface is."""),
]))

PRACTICE = (maths([
    (r"A `Linear` with $W = 4$, $b = 2$ gets $x = 3$, and from behind the blame $0.5$. What's the slope of $W$?", "1.5", 0.001, r"$3 \cdot 0.5$"),
    (r"Which blame does it pass on to the front?", "2", 0.001, r"$0.5 \cdot 4$"),
    (r"Now it's inside a `Residual`. Which blame goes to the front now?", "2.5", 0.001, r"$0.5 + 2$"),
    (r"How many weights does `Sequential(Linear(10, 20), LayerNorm(20), ReLU(), Linear(20, 3))` have?", "323", 0.001, r"$220 + 40 + 63$"),
    (r"2,500 examples, batch 32. How many steps does one epoch have, if the last small batch counts as well?", "79", 0.001, r"$78.1$, rounded up"),
    (r"You want a batch of 256, but only 32 fit into the memory. By which factor do you multiply each portion?", "0.125", 0.00001, r"$\frac{32}{256}$"),
    (r"A network has 5 million weights with 4 bytes each. How many MB does a saved state with weights, $m$ and $v$ need?", "60", 0.001, r"$5 \cdot 4 \cdot 3$"),
    (r"AdamW, first step: value 1, slope $-3$, rate $0.01$, no weight decay. What's the new value?", "1.01", 0.0001, r"In the first step, it's always exactly the rate, against the slope."),
    (r"The same, but with weight decay $0.5$.", "1.005", 0.0001, r"$1 - 0.01 \cdot 0.5 \cdot 1 + 0.01$"),
]), coding([
    ("Write `output_width(layers, n)`: `layers` is a list of `('linear', a, b)`, `('relu',)`, `('sequential', [...])` and `('residual', [...])`. The input has width `n`. Return the output width, and raise a `ValueError` if something doesn't fit: a `linear` with the wrong input, or a `residual` whose inside changes the width.",
     "def output_width(layers, n):\n    # TODO\n    pass\n\nprint(output_width([('linear', 4, 8), ('relu',), ('linear', 8, 2)], 4))",
     "def output_width(layers, n):\n    for i, layer in enumerate(layers):\n        kind = layer[0]\n        if kind == 'linear':\n            if layer[1] != n:\n                raise ValueError(f'box {i} expects {layer[1]} numbers, but gets {n}')\n            n = layer[2]\n        elif kind in ('sequential', 'residual'):\n            inside = output_width(layer[1], n)\n            if kind == 'residual' and inside != n:\n                raise ValueError(f'box {i}: the road has {n} numbers, the side street {inside}')\n            n = inside\n    return n\n\nprint(output_width([('linear', 4, 8), ('relu',), ('linear', 8, 2)], 4))",
     "assert output_width([('relu',)], 4) is not None, 'nothing is returned yet'\nassert output_width([('linear', 4, 8), ('relu',), ('linear', 8, 2)], 4) == 2\nassert output_width([('linear', 4, 8), ('residual', [('linear', 8, 16), ('relu',), ('linear', 16, 8)]), ('sequential', [('linear', 8, 3)])], 4) == 3\ndef _fails(l, n):\n    try: output_width(l, n)\n    except ValueError: return True\n    return False\nassert _fails([('linear', 4, 8), ('linear', 4, 2)], 4), 'the second linear does not fit'\nassert _fails([('residual', [('linear', 4, 5)])], 4), 'a residual must not change the width'\nassert _fails([('sequential', [('sequential', [('linear', 3, 3)])])], 4), 'look inside the containers as well'",
     ["Go through the list and always carry the current width along.", "For containers, the function calls itself."]),
    ("Write `early_stop(losses, patience)`: return two numbers: after which epoch the training is stopped, and in which epoch the best value was (both counted from 1). If the patience is never used up, it ends with the last epoch.",
     "def early_stop(losses, patience):\n    # TODO\n    pass\n\nprint(early_stop([0.5, 0.3, 0.25, 0.27, 0.26, 0.28, 0.2], 3))",
     "def early_stop(losses, patience):\n    best, where, bad = float('inf'), 0, 0\n    for epoch, loss in enumerate(losses, 1):\n        if loss < best:\n            best, where, bad = loss, epoch, 0\n        else:\n            bad += 1\n            if bad == patience:\n                return epoch, where\n    return len(losses), where\n\nprint(early_stop([0.5, 0.3, 0.25, 0.27, 0.26, 0.28, 0.2], 3))",
     "assert early_stop([1.0], 1) is not None, 'nothing is returned yet'\nassert tuple(early_stop([0.5, 0.3, 0.25, 0.27, 0.26, 0.28, 0.2], 3)) == (6, 3)\nassert tuple(early_stop([0.5, 0.3, 0.25, 0.27, 0.26, 0.28, 0.2], 4)) == (7, 7), 'with more patience, 0.2 is found'\nassert tuple(early_stop([0.3, 0.3, 0.3], 2)) == (3, 1), 'the same value is no improvement'\nassert tuple(early_stop([3, 2, 1], 1)) == (3, 3)",
     ["Three variables: the best value, where it was, and how many have been worse since then."]),
    ("Write `names(box, path='')`: a box is a dictionary. `weights` (a list of names) and `children` (a list of boxes) may be missing. Return the full names of all the weights in order: first its own, and then those of the children, with the number of the child in the path, such as `'1.0.W'`.",
     "def names(box, path=''):\n    # TODO\n    pass\n\nprint(names({'children': [{'weights': ['W', 'b']}, {'children': [{'weights': ['W']}]}]}))",
     "def names(box, path=''):\n    out = [path + w for w in box.get('weights', [])]\n    for i, child in enumerate(box.get('children', [])):\n        out += names(child, f'{path}{i}.')\n    return out\n\nprint(names({'children': [{'weights': ['W', 'b']}, {'children': [{'weights': ['W']}]}]}))",
     "assert names({'weights': ['W']}) is not None, 'nothing is returned yet'\nassert names({'weights': ['W']}) == ['W'] and names({}) == []\nassert names({'children': [{'weights': ['W', 'b']}, {'children': [{'weights': ['W']}]}]}) == ['0.W', '0.b', '1.0.W']\nassert names({'weights': ['g'], 'children': [{}, {'weights': ['b']}]}) == ['g', '1.b'], 'boxes without weights count in the numbering as well'",
     ["The function calls itself for each child, with a longer path.", "`box.get('children', [])` also works if there are none."]),
]), concepts([
    ("Why doesn't an optimizer have to know anything about layers?", ["Because it calculates the slopes itself", "Because all the layers are equal", "Because it only changes values using their slopes, and both are in the parameter object", "Because the layers call it"], 2, "The parameter is the meeting point: the layer writes the slope, and the optimizer reads it."),
    ("The same `Linear` object stands in a `Sequential` twice. What goes wrong in our library?", ["Nothing, the slopes are added", "The second forward overwrites the input that it remembered, so one slope is calculated with the wrong input", "The optimizer would change it twice", "The shapes don't match"], 1, "Adding up would be right. But both times, it's calculated with the input of the second pass."),
    ("After loading a saved state, validation is exactly as good as before, but the training loss jumps up at once when you continue. What's most probably missing?", ["The weights", "The validation data", "The layer norm", "The state of the optimizer or of the schedule"], 3, "The weights are right, otherwise validation would be worse. So it's due to how the steps are taken."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "What does `backward(D)` of a layer have to do? Select all.", [0, 2], "Changing the weights is the job of the optimizer.", {"options": ["Calculate the slopes of its own weights", "Change its own weights", "Return the blame for its input", "Calculate the loss"]}),
    ("numerical", "Numerical", "`Residual(inner)`: the blame 2 arrives, and `inner.backward(2)` returns −0.5. What does `Residual.backward` return?", "1.5", r"$2 + (-0.5)$. The road copies the blame.", {"tolerance": 0.001}),
    ("true-false", "Theory", "To continue a training run with Adam exactly where it stopped, the weights alone are enough.", 1, "False: m, v, the counter, the schedule and the random numbers also belong to it.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", "How many weights does `Residual(Sequential(Linear(8, 8), ReLU(), Linear(8, 8)))` have?", "144", r"$2 \cdot (64 + 8)$.", {"tolerance": 0.001}),
    ("mcq", "Coding", "Why does `backward` write `self.W.slope += ...` and not `= ...`?", 2, "The blame from several places, or from several portions, has to be added.", {"options": ["Because += is faster", "So that the slope never becomes 0", "So that weights that are used several times, and batches in portions, work", "Because the optimizer wants it that way"]}),
    ("numerical", "Numerical", "960 examples, batch 64, 20 epochs, 10% warm-up. How many steps does the warm-up last?", "30", r"$15 \cdot 20 = 300$ steps, of which 10%.", {"tolerance": 0.001}),
    ("debugging", "Coding", "Early stopping doesn't bring back the best weights. What's wrong?", 1, "`p.value` is still the same array, which the optimizer changes in place. A `.copy()` is missing.", {"code": "if new < best:\n    best = new\n    kept = [p.value for p in net.params()]\n...\nfor p, v in zip(net.params(), kept):\n    p.value[...] = v", "options": ["The comparison has to be >", "The values aren't copied", "p.value[...] doesn't work", "zip is in the wrong order"]}),
    ("interpretation", "Practical", "In your training loop, the validation result is different each time you calculate it for the same weights. What's the probable reason?", 0, "Without the switch, dropout keeps on deleting at random.", {"options": ["Validation runs in training mode, with dropout switched on", "The validation data are too small", "The optimizer has the wrong rate", "The weights weren't saved"]}),
    ("ordering", "Coding", "Bring one training step into the right order.", [3, 1, 0, 2], "First clear, then there, then back, then change.", {"items": ["net.backward(D)", "Forward pass and loss", "opt.step()", "Set all the slopes to 0"]}),
    ("interview", "Intuition", "An interviewer asks: *\"How would you design a minimal deep learning library?\"* Write your answer, then tick the points you covered.",
     ["A common interface: forward (caches), backward (accumulates gradients, returns the gradient of the input), parameters", "Containers are layers themselves, so they can be nested", "Parameter objects with value and gradient decouple layers from optimizers", "Training loop with zero, forward, backward, step, evaluation mode, early stopping, checkpoints of the complete state", "How you'd test it: gradient checks, overfitting one batch, resuming exactly; and what autograd would add"], "Whoever has built something like this once answers from experience. You can say: *I've done that.*", {}),
])

GIVEN = {name: SOLUTION[SOLUTION.index(f"class {name}"):].split("\n\n\n")[0] for name in ("Param", "Layer", "ReLU", "Dropout", "LayerNorm")}
LOSS = SOLUTION[SOLUTION.index("def cross_entropy"):].split("\n\n\n")[0]
STARTER = f'''import numpy as np

# Given: the parts that you've already built in C2.5, C2.7 and C1.5

{GIVEN["Param"]}


{GIVEN["Layer"]}


{GIVEN["ReLU"]}


{GIVEN["Dropout"]}


{GIVEN["LayerNorm"]}


{LOSS}


''' + '''# Your part

class Linear(Layer):
    """X @ W + b"""
    def __init__(self, rng, a, b, scale=1.0):
        self.W = Param(scale * (2 / a) ** 0.5 * rng.normal(size=(a, b)))
        self.b = Param(np.zeros(b), decay=False)

    def params(self):
        return [self.W, self.b]

    def forward(self, X):
        # TODO
        pass

    def backward(self, D):
        # TODO: ADD to self.W.slope and self.b.slope, and return the blame for X
        pass


class Sequential(Layer):
    def __init__(self, *layers):
        self.layers = list(layers)

    # TODO: children, params, forward, backward


class Residual(Layer):
    """X + inner(X)"""
    def __init__(self, inner):
        self.inner = inner

    # TODO: children, params, forward, backward


class AdamW:
    def __init__(self, params, rate=0.001, decay=0.01, b1=0.9, b2=0.999, eps=1e-8):
        self.params, self.rate = list(params), rate
        # TODO: remember the rest; m and v for each parameter; the counter t

    def zero(self):
        # TODO: all the slopes to 0
        pass

    def step(self):
        # TODO: as in C2.3. Weight decay (rate * decay * value) first, and only where p.decay is True
        pass


def evaluate(net, X, y):
    # TODO: switch to testing, calculate, switch back to training. Return (loss, share that's right)
    pass


def fit(net, opt, train, val, epochs=10, batch=64, schedule=None, patience=3, seed=0):
    """train and val: pairs (X, y). Returns a list with (training loss, validation loss, validation share right) per epoch"""
    # TODO: rng = np.random.default_rng(seed); in each epoch a new order with rng.permutation
    #   Before each step, if there is a schedule: opt.rate = top * schedule(t / steps).
    #     top: the rate at the beginning, t: steps done so far, steps: epochs * batches per epoch (the last small batch counts)
    #   The training loss of an epoch is the mean over all the EXAMPLES
    #   After each epoch: evaluate. New lowest validation loss? Keep a COPY of the weights
    #   `patience` epochs in a row without a new lowest value: stop
    #   At the end: put the best weights back, and set opt.rate to top again
    pass


# ---- the demo ----
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
X = (X - X.mean()) / X.std()
order = np.random.default_rng(0).permutation(len(y))
X, y = X[order], y[order]
train, val, test = (X[:1000], y[:1000]), (X[1000:1300], y[1000:1300]), (X[1300:], y[1300:])


def block(r, n, p=0.0):
    return Residual(Sequential(LayerNorm(n), Linear(r, n, 2 * n), ReLU(), Dropout(r, p), Linear(r, 2 * n, n, 0.0)))


cosine = lambda q: min(1, q / 0.1) * 0.5 * (1 + np.cos(np.pi * q))
r = np.random.default_rng(0)
networks = {
    "linear only": (Sequential(Linear(r, 64, 10, 0.1)), None),
    "one hidden layer": (Sequential(Linear(r, 64, 64), ReLU(), Linear(r, 64, 10, 0.1)), None),
    "13 hidden layers": (Sequential(*[q for _ in range(13) for q in (Linear(r, 64, 64), ReLU())], Linear(r, 64, 10, 0.1)), None),
    "4 residual blocks": (Sequential(Linear(r, 64, 64), *[block(r, 64, 0.3) for _ in range(4)], LayerNorm(64), Linear(r, 64, 10, 0.1)), cosine),
}
if fit(networks["linear only"][0], AdamW([]), train, val, 1) is not None:
    for name, (net, schedule) in networks.items():
        h = fit(net, AdamW(net.params(), 0.003), train, val, 12, schedule=schedule, patience=5)
        loss, right = evaluate(net, *test)
        print(f"{name:18} {sum(p.value.size for p in net.params()):>6} weights, {len(h):>2} epochs: training {h[-1][0]:.3f}, new digits {loss:.3f} and {right:.1%} right")
'''
M1 = """import numpy as np
_r = np.random.default_rng(0)
_l = Linear(_r, 2, 1); _l.W.value[...] = [[3.0], [1.0]]; _l.b.value[...] = 1.0
_o = _l.forward(np.array([[2.0, 0.0]]))
assert _o is not None, 'Linear.forward returns nothing yet'
assert np.allclose(_o, [[7.0]])
_d = _l.backward(np.array([[2.0]]))
assert _d is not None and np.allclose(_d, [[6.0, 2.0]]), 'Linear.backward returns the blame for X'
assert np.allclose(_l.W.slope, [[4.0], [0.0]]) and np.allclose(_l.b.slope, [2.0])
_l.backward(np.array([[2.0]]))
assert np.allclose(_l.W.slope, [[8.0], [0.0]]), 'slopes are added up (+=)'
_net = Sequential(Linear(_r, 3, 5), ReLU(), Residual(Sequential(LayerNorm(5), Linear(_r, 5, 7), ReLU(), Linear(_r, 7, 5))), Linear(_r, 5, 2))
assert len(_net.params()) == 10, 'params asks all the boxes, including the inner ones'
assert len(_net.children()) == 4 and len(_net.layers[2].children()) == 1, 'children is needed for the switch'
for _p in _net.params(): _p.value += 0.1 * _r.normal(size=_p.value.shape)
_X, _y = _r.normal(size=(6, 3)), np.array([0, 1, 0, 1, 1, 0])
_s = _net.forward(_X)
assert _s is not None and _s.shape == (6, 2), 'Sequential.forward: through all the layers'
_dx = _net.backward(cross_entropy(_s, _y)[1])
assert _dx is not None and _dx.shape == (6, 3), 'backward also returns the blame for the input'
for _k, _p in enumerate(_net.params()):
    _i = tuple(0 for _ in _p.value.shape); _v = _p.value[_i]
    _p.value[_i] = _v + 1e-5; _a = cross_entropy(_net.forward(_X), _y)[0]
    _p.value[_i] = _v - 1e-5; _b = cross_entropy(_net.forward(_X), _y)[0]
    _p.value[_i] = _v
    assert abs((_a - _b) / 2e-5 - _p.slope[_i]) < 1e-6, f'the slope of parameter {_k} is not right'"""
M2 = """import numpy as np
_p, _q = Param(np.array([2.0, -1.0])), Param(np.array([2.0]), decay=False)
_o = AdamW([_p, _q], rate=0.01, decay=0.1)
_p.slope[...] = [0.5, -300.0]; _q.slope[...] = 4.0
_o.step()
assert np.allclose(_p.value, [1.988, -0.989], atol=1e-6), 'first step: weight decay, and then exactly the rate'
assert np.allclose(_q.value, [1.99], atol=1e-6), 'no weight decay where decay is False'
_o.zero()
assert not _p.slope.any() and not _q.slope.any(), 'zero sets all the slopes to 0'
_o.step()
assert abs(_q.value[0] - 1.99 + 0.01 * (0.36 / 0.19) / np.sqrt(0.015984 / 0.001999)) < 1e-6, 'second step: m and v remember the first one, and t counts on'
_r = np.random.default_rng(0)
_n = Sequential(Linear(_r, 4, 4), Residual(Sequential(Dropout(_r, 0.5), Linear(_r, 4, 4))))
_X = _r.normal(size=(50, 4))
assert not np.allclose(_n.forward(_X), _n.forward(_X)), 'dropout is random in training mode'
_e = evaluate(_n, _X, np.zeros(50, int))
assert _e is not None, 'evaluate returns nothing yet'
assert tuple(evaluate(_n, _X, np.zeros(50, int))) == tuple(_e), 'evaluate has to switch off the dropout in the innermost box as well'
_n.train(False); _s = _n.forward(_X); _n.train(True)
assert abs(_e[1] - (_s.argmax(axis=1) == 0).mean()) < 1e-9 and abs(_e[0] - cross_entropy(_s, np.zeros(50, int))[0]) < 1e-9
evaluate(_n, _X, np.zeros(50, int))
assert not np.allclose(_n.forward(_X), _n.forward(_X)), 'switch back to training afterwards'"""
M3 = """import numpy as np
_r = np.random.default_rng(0)
_X = _r.normal(size=(150, 4)); _y = (_X[:, 0] > 0).astype(int) + (_X[:, 1] > 0).astype(int)
_make = lambda: Sequential(Linear(np.random.default_rng(1), 4, 32), ReLU(), Linear(np.random.default_rng(2), 32, 3, 0.1))
_n = _make(); _o = AdamW(_n.params(), 0.01)
_h = fit(_n, _o, (_X[:100], _y[:100]), (_X[100:], _y[100:]), epochs=20, batch=32, patience=20)
assert _h is not None, 'fit returns nothing yet'
assert len(_h) == 20 and len(_h[0]) == 3, 'one entry with three numbers per epoch'
assert _h[-1][0] < 0.5 * _h[0][0] and _h[-1][2] > 0.8, 'it should learn this task'
assert abs(evaluate(_n, _X[100:], _y[100:])[0] - min(v[1] for v in _h)) < 1e-9, 'put the best weights back (and copy them beforehand)'
_wrong = _r.integers(0, 3, 50)
_n = _make(); _h = fit(_n, AdamW(_n.params(), 0.01), (_X[:100], _y[:100]), (_X[100:], _wrong), epochs=60, batch=32, patience=4)
_v = [h[1] for h in _h]
assert len(_h) < 60 and len(_h) - 1 - int(np.argmin(_v)) == 4, 'stop after `patience` epochs without a new lowest value'
assert abs(evaluate(_n, _X[100:], _wrong)[0] - min(_v)) < 1e-9
_seen = []
_n = _make(); _w = [p.value.copy() for p in _n.params()]; _o = AdamW(_n.params(), 0.01)
fit(_n, _o, (_X[:100], _y[:100]), (_X[100:], _y[100:]), epochs=2, batch=32, schedule=lambda q: _seen.append(q) or 0.0)
assert np.allclose(_seen, np.arange(8) / 8), 'the schedule gets t / steps before each step: 2 epochs with 4 batches each'
assert all(np.array_equal(a, p.value) for a, p in zip(_w, _n.params())), 'with the rate 0, nothing may move'
assert _o.rate == 0.01, 'afterwards, opt.rate is the same as before'"""

write_chapter(MODULE, "td-framework", SLUG, "Build Your Own Framework", [
    ("interface", "An agreement on which functions something has. Whoever keeps to it can be exchanged for others."),
    ("layer", "A part of a network with forward, backward and params."),
    ("parameter", "An object with the values of a weight and their slopes. The meeting point of layer and optimizer."),
    ("container", "A layer that consists of other layers, such as Sequential or Residual."),
    ("gradient accumulation", "Adding up the slopes of several small portions, and then taking one step."),
    ("checkpoint", "A saved state with everything that's needed to continue the training exactly."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, """
**The final project of C2: your own library.** With it, you can build every network that has appeared so far, and train it with a real loop.

1. `Linear`, `Sequential`, `Residual`: three boxes with the same edge. The test nests them and measures *every* weight.
2. `AdamW` and `evaluate`: the optimizer that only sees a list, and the switch that reaches the innermost box.
3. `fit`: shuffling, schedule, validating, stopping, and putting back the best weights.

The rest is given: you built it in the chapters before. Then compare the four networks in the output. And then build a fifth one that appears nowhere in this course. You only need one line for it.""", STARTER, [
    ("Three boxes", "Linear, Sequential and Residual, nested.", M1), ("Optimizer and switch", "AdamW, and testing without dropout.", M2), ("The loop", "fit with a schedule and early stopping.", M3)]))
