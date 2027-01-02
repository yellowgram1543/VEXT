"""
Generates C2.1 "Weight Initialization" (topics as in Goodfellow Ch. 8.4 and Géron Ch. 11, in our own words).

Run from the repo root (needs scikit-learn):
    python3 scripts/content/training-deep-nets/c2_1_initialization.py
Check with scripts/content/verify_chapter.py.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from chapter_kit import *  # noqa: E402,F403

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

MODULE, SLUG = "training-deep-nets", "01-weight-initialization"
np.seterr(all="ignore")
relu = lambda v: np.maximum(0, v)
short = lambda v: f"{v:.2f}" if 0.01 <= v < 100 else "10" + "".join("⁰¹²³⁴⁵⁶⁷⁸⁹⁻"["0123456789-".index(ch)] for ch in str(round(math.log10(v))))

# ---------------------------------------------------------------------------
# Real experiments
# ---------------------------------------------------------------------------


def through(scale, act, n=256, layers=30, seeds=10):
    rows = []
    for s in range(seeds):
        r = np.random.default_rng(s)
        a, row = r.normal(size=(200, n)), []
        for k in range(1, layers + 1):
            a = act(a @ (scale / n ** 0.5 * r.normal(size=(n, n))).T)
            if k in (1, 5, 15, 30):
                row.append(np.sqrt((a ** 2).mean()))
        rows.append(row)
    return np.array(rows)


SIGNAL = [[name] + [short(v) for v in np.median(through(s, a), 0)] for name, s, a in (
    ("always 1", 16, relu), ("always 0.01", 0.16, relu), (r"$\frac{1}{\sqrt n}$, ReLU", 1, relu), (r"$\frac{\sqrt2}{\sqrt n}$, ReLU", 2 ** 0.5, relu), (r"$\frac{1}{\sqrt n}$, tanh", 1, np.tanh))]
print(*SIGNAL, sep="\n")
LUCK = {n: np.sort(through(2 ** 0.5, relu, n=n, seeds=100)[:, 3]) for n in (16, 64, 256)}
LUCK = [[str(n), short(v[10]), short(v[50]), short(v[89])] for n, v in LUCK.items()]
print("luck", LUCK)

D, t = load_digits(return_X_y=True)
A, B, C, E = train_test_split(D / 16, t, test_size=0.4, random_state=0, stratify=t)
A, B = (A - A.mean()) / A.std(), (B - A.mean()) / A.std()


def fwd(X, net):
    k = [X]
    for i, (W, b) in enumerate(net):
        Z = k[-1] @ W.T + b
        k.append(Z if i == len(net) - 1 else relu(Z))
    return k


def soft(S):
    P = np.exp(S - S.max(1, keepdims=True))
    return P / P.sum(1, keepdims=True)


def train(net, X, y, epochs, rate, seed):
    r = np.random.default_rng(seed)
    for _ in range(epochs):
        p = r.permutation(len(X))
        for i in range(0, len(X), 32):
            j = p[i:i + 32]
            k, new = fwd(X[j], net), []
            d = soft(k[-1])
            d[np.arange(len(j)), y[j]] -= 1
            d /= len(j)
            for q in range(len(net) - 1, -1, -1):
                W, b = net[q]
                new.append((W - rate * d.T @ k[q], b - rate * d.sum(0)))
                d = (d @ W) * (k[q] > 0)
            net = new[::-1]
    return net


KINDS = (("always 0.01", lambda a, b: 0.01), (r"PyTorch's default, $\frac{1}{\sqrt{3n}}$", lambda a, b: (3 * a) ** -0.5), ("Xavier", lambda a, b: (2 / (a + b)) ** 0.5), ("He", lambda a, b: (2 / a) ** 0.5), ("twice He", lambda a, b: 2 * (2 / a) ** 0.5))
RACE = []
for name, sc in KINDS:
    row = [name]
    for depth in (2, 10):
        sizes = [64] + [64] * depth + [10]
        res = []
        for s in range(3):
            r = np.random.default_rng(s)
            net = [(sc(a, b) * r.normal(size=(b, a)), np.zeros(b)) for a, b in zip(sizes, sizes[1:])]
            res.append((float(-np.log(soft(fwd(A, net)[-1])[np.arange(len(C)), C] + 1e-300).mean()), float((fwd(B, train(net, A, C, 20, 0.05, s))[-1].argmax(1) == E).mean())))
        m = np.mean(res, 0)
        row += ([f"{m[0]:.1f}"] if depth == 10 else []) + [f"{100 * m[1]:.0f}%"]
    RACE.append([row[0], row[1], row[2], row[3]])
print(*RACE, sep="\n")

# slopes on the way back: ten hidden layers, one batch of digits
def slope_sizes(net, X, y):
    k, out = fwd(X, net), []
    d = soft(k[-1])
    d[np.arange(len(X)), y] -= 1
    d /= len(X)
    for q in range(len(net) - 1, -1, -1):
        out.append(np.sqrt(((d.T @ k[q]) ** 2).mean()))
        d = (d @ net[q][0]) * (k[q] > 0)
    return out[::-1]


SIZES = [64] + [64] * 10 + [10]
draw = lambda sc, s: [(sc(a, b) * np.random.default_rng([s, i]).normal(size=(b, a)), np.zeros(b)) for i, (a, b) in enumerate(zip(SIZES, SIZES[1:]))]
BACK = []
for name, sc in KINDS[1:]:
    m = np.median([slope_sizes(draw(sc, s), A[:256], C[:256]) for s in range(20)], 0)
    BACK.append([name] + [short(m[i]) for i in (0, 4, 9, 10)])
print("slopes", *BACK, sep="\n")


def steady(gain, act, n=256, layers=30):
    return float(np.median(through(gain, act, n=n, layers=layers)[:, 3]))


GAIN = [["none", "1", short(steady(1, lambda v: v))], ["ReLU", r"$\sqrt2 \approx 1.41$", short(steady(2 ** 0.5, relu))], ["leaky ReLU (slope 0.2)", r"$\sqrt{\frac{2}{1 + 0.04}} \approx 1.39$", short(steady((2 / 1.04) ** 0.5, lambda v: np.where(v > 0, v, 0.2 * v)))], ["tanh", "1 (Xavier)", short(steady(1, np.tanh))], ["tanh", r"$\frac53 \approx 1.67$", short(steady(5 / 3, np.tanh))]]
print("gain", *GAIN, sep="\n")

# repairing a broken network, one change at a time. 0 to 255 is how pictures come out of a file
RAW, RAWB = train_test_split(D / 16 * 255, test_size=0.4, random_state=0, stratify=t)
REPAIR = []
for name, scaled, sc, last in (("As found: raw pixels, spread 0.5", False, lambda a, b: 0.5, 1), ("+ inputs standardised", True, lambda a, b: 0.5, 1), ("+ He initialization", True, KINDS[3][1], 1), ("+ last layer 10 times smaller", True, KINDS[3][1], 0.1)):
    got = []
    for s in range(3):
        X, V = (A, B) if scaled else (RAW, RAWB)
        net = draw(sc, s)
        net[-1] = (net[-1][0] * last, net[-1][1])
        S = fwd(X, net)[-1]
        S = S - S.max(1, keepdims=True)
        first = float(-(S - np.log(np.exp(S).sum(1, keepdims=True)))[np.arange(len(C)), C].mean())
        got.append((first, float((fwd(V, train(net, X, C, 5, 0.05, s))[-1].argmax(1) == E).mean())))
    m = np.mean(got, 0)
    REPAIR.append([name, f"{m[0]:,.2f}" if m[0] < 1000 else short(m[0]), f"{100 * m[1]:.0f}%"])
print("repair", *REPAIR, sep="\n")

# three layers by hand
M = np.array([[0.5, -0.5], [0.5, 0.5]])
for f in (1, 2):
    a, seen = np.array([2.0, 1.0]), []
    for _ in range(3):
        a = relu(f * M @ a)
        seen.append(a)
    assert np.allclose(seen, np.array([[0.5, 1.5], [0, 1], [0, 0.5]]) * np.array([[f], [f ** 2], [f ** 3]]))
d, path = np.array([1.0, 1.0]), []
for on in ([0, 1], [0, 1], [1, 1]):
    path.append(d * on)
    d = M.T @ (d * on)
assert np.allclose(path, [[0, 1], [0, 0.5], [0.25, 0.25]]) and np.allclose(np.outer(path[-1], [2, 1]), [[0.5, 0.25], [0.5, 0.25]])
Z4 = np.array([6.0, -2, 2, -6])
assert near(Z4.std(), 20 ** 0.5) and np.allclose((Z4 / Z4.std()).round(2), [1.34, -0.45, 0.45, -1.34])
assert near((2 / 576) ** 0.5, 0.059, 0.0005) and near((2 / 64) ** 0.5, 0.177, 0.0005) and near((1 / 40) ** 0.5, 0.158, 0.0005)

# numbers by hand
assert near(5 ** 10 / 9765625, 1) and near(6 ** -0.5, 0.408, 0.001) and near(6 ** -5, 0.000129, 1e-6)
assert near((2 / 500) ** 0.5, 0.0632, 0.0001) and near((6 / 24) ** 0.5, 0.5)
assert near(math.log(0.02 / 0.98), -3.892, 0.001)
H2 = -0.02 * math.log(0.02) - 0.98 * math.log(0.98)
assert near(H2, 0.098, 0.001) and near(1.5 * 2 ** -0.5, 1.061, 0.001)
x, w, v = np.array([1.0, 2.0]), np.array([[0.5, 0.5], [0.5, 0.5]]), np.array([1.0, 1.0])
h = w @ x
blame = v @ h - 1
assert blame == 2 and np.allclose(blame * h, 3) and np.allclose(np.outer(blame * v, x), [[2, 4], [2, 4]])

TRACE = """n = 200
want = 2 / n
spread = round(want ** 0.5, 3)
too_much = 0.2
per_layer = round((n * too_much ** 2 / 2) ** 0.5, 3)
after_10 = round(per_layer ** 10)"""

CODE_DEPTH = """import numpy as np
def through(spread, act, n=256, layers=30):                   # what's left of the signal after each layer?
    rng = np.random.default_rng(0)
    a = rng.normal(size=(200, n))
    sizes = []
    for _ in range(layers):
        W = spread * rng.normal(size=(n, n))
        a = act(a @ W.T)
        sizes.append(np.sqrt((a ** 2).mean()))
    return sizes

relu = lambda z: np.maximum(0, z)
n = 256
print('starting weights          layer 1   layer 10   layer 30')
for name, spread, act in (('ReLU, spread 0.01', 0.01, relu), ('ReLU, 1 / root of n', n ** -0.5, relu),
                          ('ReLU, He', (2 / n) ** 0.5, relu), ('ReLU, He + 10%', 1.1 * (2 / n) ** 0.5, relu),
                          ('tanh, Xavier', n ** -0.5, np.tanh), ('tanh, spread 1', 1.0, np.tanh)):
    s = through(spread, act)
    print(f'{name:<22} {s[0]:>10.2g} {s[9]:>10.2g} {s[29]:>10.2g}')"""

CODE_BIAS = """import numpy as np
rng = np.random.default_rng(0)
X = rng.normal(size=(5000, 5))
y = (X[:, 0] + X[:, 1] + rng.normal(size=5000) > 3.6).astype(float)      # a rare event
share = y.mean()
print(f'share of the rare class: {share:.3f}')

def losses(bias, steps=200, rate=0.5):
    w, b, out = np.zeros(5), bias, []
    for _ in range(steps + 1):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        out.append(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
        w -= rate * X.T @ (p - y) / len(y)
        b -= rate * np.mean(p - y)
    return out

a, c = losses(0.0), losses(np.log(share / (1 - share)))
print('step    bias 0   bias = log of the odds')
for s in (0, 10, 50, 200):
    print(f'{s:>4} {a[s]:>9.3f} {c[s]:>12.3f}')"""

CODE_WORK = """import numpy as np
from sklearn.datasets import load_digits
X, y = load_digits(return_X_y=True)
X = (X - X.mean()) / X.std()
sizes = [64] + [64] * 10 + [10]                               # ten hidden layers
relu = lambda z: np.maximum(0, z)

def check(net):                                               # look BEFORE you train: it takes a second
    a, report = X[:256], []
    for W in net[:-1]:
        a = relu(a @ W.T)
        report.append((np.sqrt((a ** 2).mean()), (a > 0).mean()))
    S = a @ net[-1].T
    P = np.exp(S - S.max(axis=1, keepdims=True))
    P /= P.sum(axis=1, keepdims=True)
    return report, -np.log(P[np.arange(256), y[:256]] + 1e-300).mean()

for name, factor in (('PyTorch default', (1 / 3) ** 0.5), ('He', 2 ** 0.5), ('twice He', 2 * 2 ** 0.5)):
    rng = np.random.default_rng(0)
    net = [factor / a ** 0.5 * rng.normal(size=(b, a)) for a, b in zip(sizes, sizes[1:])]
    report, loss = check(net)
    first, last = report[0], report[-1]
    print(f'{name:<16} signal: layer 1 {first[0]:.2g}, layer 10 {last[0]:.2g} | active in layer 10: {last[1]:.0%} | first loss {loss:.2f}')
print(f'what the first loss should be: {np.log(10):.2f}')"""

CODE_BACK = """import numpy as np
relu = lambda z: np.maximum(0, z)

def slopes(factor, layers=10, n=64):                          # typical slope of each layer's weights
    rng = np.random.default_rng(0)
    net = [factor / n ** 0.5 * rng.normal(size=(n, n)) for _ in range(layers)]
    kept = [rng.normal(size=(500, n))]
    for W in net:
        kept.append(relu(kept[-1] @ W.T))
    blame, sizes = rng.normal(size=(500, n)), []              # what the loss reports at the end
    for W, a, out in zip(net[::-1], kept[-2::-1], kept[:0:-1]):
        blame = blame * (out > 0)                             # silent neurons pass nothing on
        sizes.append(np.sqrt(((blame.T @ a / 500) ** 2).mean()))
        blame = blame @ W
    return sizes[::-1]

print('factor          layer 1    layer 5   layer 10')
for name, f in (('0.58 (PyTorch)', 3 ** -0.5), ('1.00 (Xavier)', 1.0), ('1.41 (He)', 2 ** 0.5), ('2.00', 2.0)):
    s = slopes(f)
    print(f'{name:<14} {s[0]:>9.2g}  {s[4]:>9.2g}  {s[9]:>9.2g}')"""

UNDERSTAND = [
    story("The Whisper Along the Row", r"""
On the day of the festival, the queue is so long that Meena can't see its end. So she has thirty children stand in a row, from the stall to the well. "Water!" is to be passed along from ear to ear.

The first time, each child whispers a little more quietly than the one before. After ten children, nobody can hear anything. The last one shrugs his shoulders.

"Louder!" calls Meena. Now everybody passes it on a little louder than they've heard it. After ten children, they're shouting. After twenty, they're holding their ears, and the last one only hears a roar.

The niece laughs so much that she has to sit down. "It's nobody's fault," she says. "Each one does it only *a little* wrong. But thirty times one after another."

"Then tell them how loud they should be."

"Exactly as loud as what they've heard," says the niece. "Not a bit more, not a bit less. *Then* the row can be as long as you like." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
In C1.8, you trained a network with two layers. Today you'll put ten or thirty on top of each other, and at first, *nothing* works any more. The reason is the row of children. The cure is a single formula, and you'll derive it yourself. Five parts:

1. **Why not simply zero?** Twins in the network.
2. **The row of children:** what happens to a signal in 30 layers.
3. **The formula:** Xavier and He, derived in five lines.
4. **Does it matter?** A race with real digits.
5. **At work:** the last layer, other recipes, and a check that takes a second.

You need C1.8 (training), C1.3 (activations) and variances (A5.5). A good place for a break is after part 3."""),
    callout("u-symmetry", "definition", "Part 1: Why the weights mustn't all be equal", r"""
Training starts *somewhere*. The numbers that you begin with are called the **[[initialization]]**.

The simplest idea: all weights 0. Then every hidden neuron gives 0, every slope for the weights is 0, and nothing ever moves.

The second idea: all weights $0.5$. Now something does move. But look at two neurons in the same layer: the same inputs, the same weights, so the same output. Going backwards: the same blame, so the same change. After the step, they're *still* equal. And after a million steps, too.

A layer with 100 such neurons can do no more than a layer with one. It's as if a hundred helpers all looked at the same thing, and nobody at anything else. This is called **[[symmetry]]**, and only one thing breaks it: *chance*. Every weight gets its own random number."""),
    worked("u-we-twins", "Twins stay twins", [
        ("The network", r"Input $(1, 2)$. Two hidden neurons (ReLU), all weights $0.5$. The output adds them up with the weights $1$ and $1$. The target is $1$, and the loss is $\frac12(\hat y - y)^2$."),
        ("Forwards", r"Both neurons: $0.5 \cdot 1 + 0.5 \cdot 2 = 1.5$. Output: $3$. That's $2$ too much."),
        ("Blame for the output weights", r"$2 \cdot 1.5 = 3$ for both."),
        ("Blame for the hidden weights", r"$2 \cdot 1 \cdot (1, 2) = (2, 4)$. For *both* neurons."),
        ("One step with the rate 0.1", r"Output weights: $0.7$ and $0.7$. Hidden: $(0.3, \; 0.1)$ and $(0.3, \; 0.1)$."),
        ("Still twins", r"You can calculate on for as long as you like. Nothing in the rules knows which of the two is the first one.")],
        "What about the bias? It may start at 0 without any harm: the random weights already make each neuron different."),
    quick("u-qc-twins", "A layer has 64 hidden neurons, and all of them start with exactly the same weights. How many really different neurons does it have after 1,000 steps?", "1", "They get the same slopes in every step, so they stay equal forever. (Unless something else random is added, such as dropout.)"),
    callout("u-row", "definition", "Part 2: The row of children", r"""
So: random numbers. But how *large*?

A layer calculates $z = w_1 x_1 + w_2 x_2 + \dots + w_n x_n$. If the weights are large, $z$ is larger than the $x$. Then the next layer makes it larger again, and the next one again. If they're small, everything shrinks. It's always the same factor, layer after layer.

After 30 layers, a factor of $1.2$ has turned into $1.2^{30} = 237$, and $0.8$ into $0.001$.

The same thing happens on the way *back*. The blame also goes through all the layers (A4.7), and it, too, is multiplied each time. So with weights that are too small, the blame never reaches the first layers. This is called a **[[vanishing gradient]]**. With weights that are too large, it's an **[[exploding gradient]]**."""),
    worked("u-we-hand", "Follow one signal through three layers, there and back", [
        ("The network", r"Three layers with two neurons each, ReLU, no bias. So that you can follow it, all three have the same weights: $W = \begin{pmatrix} 0.5 & -0.5 \\ 0.5 & 0.5 \end{pmatrix}$. The input is $(2, 1)$."),
        ("Layer 1", r"$0.5 \cdot 2 - 0.5 \cdot 1 = 0.5$ and $0.5 \cdot 2 + 0.5 \cdot 1 = 1.5$. Out come $(0.5, \; 1.5)$."),
        ("Layer 2", r"$0.25 - 0.75 = -0.5$, and ReLU makes $0$ out of it. $0.25 + 0.75 = 1$. Out come $(0, \; 1)$."),
        ("Layer 3", r"$-0.5 \to 0$, and $0.5$. Out come $(0, \; 0.5)$. Length of the signal: $2.24 \to 1.58 \to 1 \to 0.5$."),
        ("Now back: layer 3", r"The loss reports the blame $(1, 1)$. The first neuron was silent, so it passes nothing on: $(0, 1)$."),
        ("Layer 2", r"Each input collects blame through its column: $(0.5, \; 0.5)$. The first neuron was silent here, too: $(0, \; 0.5)$."),
        ("Layer 1", r"$(0.25, \; 0.25)$. Both were awake. The slopes for the first weights: blame times input, so $(0.5, \; 0.25)$ in each row."),
        ("Everything twice as large", r"If all the weights are doubled, each layer doubles the signal *in addition*: at the end, $(0, 4)$ instead of $(0, 0.5)$, so 8 times as much. And the blame in the first layer is $4$ times as large, because it has passed through two layers.")],
        "Two things shrink the signal: weights that are too small, and the neurons that are silent. He's formula takes both into account."),
    predict("u-prediction", "30 layers with 256 neurons each, and all weights are random numbers with the spread 0.01. How large is the signal after the last layer, if it was 1 at the beginning?", ["About 0.3", "About 0.01", "About a billionth", "Far less than a billionth of a billionth"], 3,
            "Measured: 10⁻²⁸. Each layer divides the signal by about 9, and it does this 30 times. The network's answer no longer has anything to do with the picture that you've put in."),
    compare("u-table-signal", "Size of the signal after ... layers (256 neurons, input 1)", ["Spread of the weights", "1", "5", "15", "30"], SIGNAL),
    worked("u-we-read", "Read the table", [
        ("Weights with spread 1", r"\"Normal random numbers\", the first thing you'd try. After 30 layers, the signal is a number with more than 30 digits."),
        ("0.01, 'small random numbers'", r"This is what books used to recommend. It's fine for two layers, and hopeless for thirty."),
        ("The fourth row", r"The signal stays as large as it was. Only the factor $\sqrt2$ is different from the third row, and it decides between *alive* and *dead*!"),
        ("Tanh", r"Tanh squeezes a bit in every layer, even with good weights. So it slowly gets quieter: $0.13$ after 30 layers. That's not beautiful, but it's not dead either. (In the first program below, tanh with the spread 1 keeps a size of $0.97$. That looks perfect, but it's a trap: nearly all the neurons sit at the flat ends of the curve, where the slope is close to 0. So always look at the slopes, too.)")],
        "It isn't enough if the weights are 'about right'. In 30 layers, every small mistake counts 30 times."),
    compare("u-table-back", "The way back: typical size of the slopes in a network with 10 hidden layers (digits)", ["Start", "Layer 1", "Layer 5", "Layer 10", "Last layer"], BACK),
    worked("u-we-back", "Read the second table, from right to left", [
        ("The blame starts at the end", r"The last layer is closest to the loss. From there, the blame walks to the left, and each layer multiplies it again."),
        ("PyTorch's default", r"The slopes are tiny *everywhere*, also in the last layer! A slope is blame times signal. At the front, the blame has vanished, and at the back, the signal has."),
        ("Xavier with ReLU", r"The same pattern, only weaker: tens of times too small."),
        ("He", r"Large enough that a step changes something, in every layer."),
        ("Twice He", r"Enormous. One step with the rate $0.05$, and the weights are gone.")],
        "Did you notice that each row is nearly the same in all the layers? In a ReLU network without biases, a small signal at the back and a small blame at the front have the same effect on the product. So don't only compare the layers with each other. Compare the slopes with the size of the weights, too: a healthy step changes a weight by about a thousandth of its size. (With sigmoid, it's different: there, the signal doesn't vanish, only the blame. Then really only the first layers stand still.)"),
    viz("u-viz-row", "Turn the spread until the line is flat", "function-plot", {
        "x": {"min": 0, "max": 30, "label": "layer"}, "y": {"min": -12, "max": 12, "label": "size of the signal, as a power of 10"},
        "params": [{"name": "s", "min": 0.02, "max": 0.3, "step": 0.002, "value": 0.05, "label": "spread of the weights"}, {"name": "n", "min": 16, "max": 512, "step": 16, "value": 256, "label": "neurons per layer"}],
        "functions": [{"expr": "x*log10(s*sqrt(n/2))", "label": "ReLU network", "color": PURPLE}, {"expr": "0", "label": "stays as it is", "color": GREY, "dashed": True}],
        "instructions": "Start with 256 neurons. At which spread is the line flat? (About 0.088.) Now take 64 neurons: the same spread is suddenly far too small. The right spread depends on the width of the layer. Which formula fits?"}),
    callout("u-formula", "theorem", "Part 3: The formula, in five lines", r"""
Let all the weights be random, independent, with the mean 0 and the variance $\sigma^2$. The inputs $x$ have the mean square $q$ (that is, $\mathbb E[x^2] = q$).

1. One product: $\mathbb E[(w x)^2] = \sigma^2 q$.
2. The sum of $n$ of them: the variances add up (A5.5), so $\mathbb E[z^2] = n\,\sigma^2 q$.
3. ReLU cuts off the negative half. $z$ is symmetrical around 0, so exactly half of the mean square is left: $\frac12 n \sigma^2 q$.
4. It should stay as it was: $\frac12 n\sigma^2 q = q$.
5. So $$\boxed{\sigma^2 = \frac{2}{n}}$$

That's **[[He initialization]]** (Kaiming He and others, 2015). $n$ is the number of *inputs* of the layer, the *fan-in*.

Without step 3, for tanh or no activation at all, it's $\sigma^2 = \frac1n$."""),
    worked("u-we-both", "And on the way back?", [
        ("The blame goes the other way", r"On the way back, each input collects blame from all the $n_{out}$ outputs. So there, you'd need $\sigma^2 = \frac{1}{n_{out}}$ (without ReLU)."),
        ("A conflict", r"A layer from 100 to 400: forwards $\frac{1}{100}$, backwards $\frac{1}{400}$. You can't have both."),
        ("The compromise", r"Xavier Glorot and Yoshua Bengio (2010) take $\sigma^2 = \frac{2}{n_{in} + n_{out}}$. Here $\frac{2}{500} = 0.004$, so a spread of $0.063$."),
        ("And with ReLU?", r"He takes only $n_{in}$. Why is this enough? On the way back, the factors $\frac{n_{out}}{n_{in}}$ of neighbouring layers cancel out: $\frac{400}{100} \cdot \frac{200}{400} \cdot \dots$. In the end, only the ratio of the last and the first width is left. That's one harmless number, and not a power of 30."),
        ("Normal or uniform?", r"Only the variance counts. A uniform number between $-a$ and $a$ has the variance $\frac{a^2}{3}$. So for He: $a = \sqrt{\frac6n}$. With $n = 24$, that's $\pm 0.5$.")],
        "Remember: tanh or sigmoid → Xavier. ReLU and its relatives → He. In between, the difference is only a factor of about 1.4, but it's raised to the power of the depth."),
    callout("u-gain", "definition", "One formula for all: the gain", r"""
Different activations need different factors. Libraries write it like this:

$$\text{spread} = \frac{\text{gain}}{\sqrt{n_{in}}}$$

The **[[gain]]** makes up for what the activation takes away. Without an activation, it's 1. ReLU takes away half of the mean square, so its gain is $\sqrt2$.

Tanh is a special case. Close to 0, it changes nothing, so the gain is 1. But larger values are squeezed, and after 30 layers, you can see that. With a gain of $\frac53$, the squeezing is made up for: the signal settles at a fixed size, and stays there."""),
    compare("u-table-gain", "The gain, and what's left after 30 layers (256 neurons, input 1)", ["Activation", "Gain", "Signal after 30 layers"], GAIN),
    worked("u-we-tanh", "Xavier with tanh, worked through", [
        ("The layer", r"40 inputs, 60 neurons, tanh. Each input has the mean square 1."),
        ("Only forwards", r"$\sigma^2 = \frac{1}{40} = 0.025$, so the spread is $0.158$. Then $\mathbb E[z^2] = 40 \cdot 0.025 \cdot 1 = 1$ ✓."),
        ("Only backwards", r"$\sigma^2 = \frac{1}{60} = 0.0167$."),
        ("Xavier", r"$\sigma^2 = \frac{2}{40 + 60} = 0.02$. Forwards: $40 \cdot 0.02 = 0.8$. Backwards: $60 \cdot 0.02 = 1.2$. A bit too little in one direction, a bit too much in the other."),
        ("As uniform numbers", r"$a = \sqrt{3 \cdot 0.02} = 0.245$. So between $-0.245$ and $0.245$."),
        ("Why not simply He?", r"$\frac{2}{40} = 0.05$ gives $\mathbb E[z^2] = 2$ per layer. Tanh would be pushed into its flat ends, where the slopes are close to 0.")],
        "First ask which activation comes after the layer. Only then choose the formula."),
    fill("u-fill", "Your turn: a layer with 50 inputs and 200 neurons, ReLU", [
        "He looks only at the inputs: $n = 50$.", ("The variance $\\frac2n = \\;?$", "0.04"), ("The spread $\\sqrt{0.04} = \\;?$", "0.2"),
        "A colleague uses $0.4$ instead.", ("The mean square per layer then changes by the factor $\\frac12 \\cdot 50 \\cdot 0.4^2 = \\;?$", "4"), ("So the signal itself, by the factor $\\sqrt4 = \\;?$", "2")],
        r"Twice the spread means twice the signal, per layer. After 10 layers: $2^{10} = 1024$ times as large."),
    pitfall("u-pitfall-inputs", "With He initialization, I no longer need to scale my inputs.", r"The formula *preserves* the size of the signal. It doesn't create it. If pixels go in with 0 to 255, then numbers of that size run through *every* layer, and the first scores are in the hundreds. So first standardise the inputs (B6.1), then initialise."),
    compare("u-table-race", "Part 4: Digits, 20 epochs, learning rate 0.05 (64 neurons per layer, mean of 3 runs)", ["Start", "Accuracy with 2 hidden layers", "First loss with 10 hidden layers", "Accuracy with 10 hidden layers"], RACE),
    worked("u-we-race", "What the race shows", [
        ("Two hidden layers", r"All but the smallest start work. That's why you never noticed anything in C1.8!"),
        ("Ten layers, too small", r"$10\%$ is pure guessing. The first loss is $2.3 = \ln 10$, and it *stays* there. No error message, nothing. The network simply gives the same answer for every picture."),
        ("Ten layers, too large", r"The first loss is in the hundreds. The first slopes throw all the weights far away, the neurons die (C1.3), and here, too, it ends with guessing."),
        ("He against Xavier", r"Both arrive. He gets there sooner: Xavier starts with a signal that's 30 times quieter, and has to make it louder first."),
        ("The surprise", r"PyTorch's default start fails here! It has been chosen for historical reasons, and shrinks a ReLU signal to $\frac{1}{\sqrt6} = 0.41$ per layer. With 2 or 3 layers, nobody notices. For deep networks, set the start yourself.")],
        "In practice, two other tools make deep networks far less sensitive: normalization (C2.6, C2.7) and shortcuts (C2.8). But they don't replace a sensible start."),
    compare("u-table-repair", "Repairing a broken network, one change at a time (10 hidden layers, after 5 epochs)", ["What's been changed", "First loss", "Right on new digits"], REPAIR),
    worked("u-we-repair", "How you'd go about it", [
        ("The report", r"*\"I've built a deep network for the digits. It guesses.\"* You don't look at the learning rate first. You send one batch through."),
        ("First loss", r"A number with many digits, instead of $\ln 10 = 2.3$. So the signal explodes. Where does it come from?"),
        ("Look at the input", r"The pixels go from 0 to 255. Standardise them. The first loss becomes much smaller, but it's still absurd, and the network still guesses."),
        ("Look at the weights", r"Spread $0.5$ with 64 neurons: the factor per layer is $\sqrt{\frac12 \cdot 64 \cdot 0.25} = 2.8$. After ten layers: $2.8^{10} \approx 32{,}000$. He would be $0.177$."),
        ("With He", r"The first loss is close to $2.3$, and the network learns."),
        ("The last layer smaller", r"Now the first loss is exactly where it should be, and from now on, you can *see* at once if something's wrong at the start. But look at the accuracy: it's even a bit lower after 5 epochs! Small output weights also pass on less blame at first. So this step makes the run easier to read, and not always faster.")],
        "One change at a time, and a number for each. If you change three things at once, you never find out which one it was."),
    quick("u-qc-factor", "ReLU, 200 neurons per layer, spread of the weights 0.2. By which factor does the signal grow in each layer?", "2", r"$\sqrt{\frac12 \cdot 200 \cdot 0.04} = \sqrt4 = 2$."),
    counter("u-counter", "A good start is not a guarantee",
            "With He initialization, the signal is always right, however deep and narrow the network is.",
            f"It's right ON AVERAGE. In narrow layers, chance has a large effect. We've started 100 networks with 30 layers each. With 256 neurons, the signal after the last layer was between {LUCK[2][1]} and {LUCK[2][3]} in 80 of them. With 16 neurons, it was between {LUCK[0][1]} and {LUCK[0][3]}: some of them were practically dead from the start. The rule of thumb: the fluctuations grow with depth divided by width."),
    callout("u-last", "key-idea", "Part 5: The last layer is special", r"""
What does a network say *before* it has learned anything? It should say: *I don't know.*

**First loss = ln K.** With $K$ classes and equal probabilities, the loss is $\ln K$ (C1.5): $2.30$ for 10 classes, $6.91$ for 1,000. If your first loss is clearly higher, the network is already *sure* of something at the start, and wrong. Then the first hundred steps are spent on unlearning this. A simple cure: make the weights of the *last* layer 10 times smaller.

**The bias for rare classes.** If only $2\%$ of all cases are positive, then "50:50" is a bad guess, too. Set the bias of the last layer to the logarithm of the odds:

$$b = \ln\frac{0.02}{0.98} = -3.89$$

Now the network says $2\%$ at the start, for everybody. The loss begins at $0.098$ instead of $0.693$, and the training can start straight away with the interesting question: *who* are the $2\%$? With several classes: $b_k = \ln(\text{share of class } k)$."""),
    viz("u-viz-bias", "What does the first loss cost you?", "function-plot", {
        "x": {"min": -8, "max": 4, "label": "bias of the last layer"}, "y": {"min": 0, "max": 1.5, "label": "first loss"},
        "params": [{"name": "p", "min": 0.01, "max": 0.5, "step": 0.01, "value": 0.02, "label": "share of the positive class"}],
        "functions": [{"expr": "p*log(1+exp(-x))+(1-p)*log(1+exp(x))", "label": "loss before the training", "color": PURPLE}],
        "points": [{"x": "log(p/(1-p))", "y": "0-p*log(p)-(1-p)*log(1-p)", "label": "best bias", "color": ORANGE}, {"x": "0", "y": "0.693", "label": "bias 0", "color": GREY}],
        "instructions": "With 2%, the best bias is far to the left. Pull the slider to 0.5: now 0 is the right choice, and the curve sits exactly at ln 2. The lowest point is the entropy of the class shares (A5.11)."}),
    compare("u-table-recipes", "Other recipes that you'll meet", ["Recipe", "What it does", "Where"], [
        ["Orthogonal", "The matrix only turns, and stretches nothing: all singular values are equal (A3.5)", "Recurrent networks, reinforcement learning"],
        ["From the data", "Send one batch through, measure the spread of each layer, divide the weights by it", "If the layers are unusual and no formula fits"],
        ["Small fixed spread, 0.02", "Works because normalization follows after it", "Many language models"],
        ["Shortcuts with 1 / √(number of blocks)", "Many blocks are added up, so each one starts more quietly", "GPT-2 and its successors"],
        ["Zero for the last layer of a block", "At the start, each block does nothing, and the network is effectively shallow", "Very deep residual networks"],
        ["Weights from a finished model", "The best start of all: don't start from scratch", "Fine-tuning (E2.2)"]]),
    worked("u-we-data", "Let the data decide, by hand", [
        ("The idea", r"No formula. Send a batch through, *measure* the spread of each layer, and correct it. This also works for strange layers that no formula exists for."),
        ("Measure", r"Four examples, one neuron: $z = 6, \; -2, \; 2, \; -6$. Mean 0, variance $\frac{36 + 4 + 4 + 36}{4} = 20$, spread $4.47$."),
        ("Correct", r"Divide all the weights of this layer by $4.47$. Now $z = 1.34, \; -0.45, \; 0.45, \; -1.34$. Spread 1 ✓."),
        ("Then the next layer", r"Only now. It has to be measured with the *corrected* numbers, otherwise you're correcting the wrong thing."),
        ("What does it cost?", r"One pass through the network. That's as much as half a training step."),
        ("What can go wrong?", r"If the batch isn't typical (only zeros, only one class), you adjust to the wrong thing. So take a mixed batch.")],
        "You'll program exactly this in the Apply stage. Together with orthogonal weights, it's known as LSUV."),
    worked("u-we-special", "Three layers that need some thought", [
        ("An image layer (computer vision, later)", r"64 input channels, a window of $3 \times 3$. Each neuron sees $64 \cdot 9 = 576$ numbers. So $n_{in} = 576$, and not 64. Spread: $\sqrt{\frac{2}{576}} = 0.059$."),
        ("If you get it wrong", r"With $n = 64$: $0.177$, three times too large. In every layer."),
        ("Shortcuts (C2.8)", r"Each block *adds* something to the signal: $x + f(x)$. If each of 24 blocks adds the variance 1, the variance at the end is $1 + 24 = 25$. So the signal is 5 times as large."),
        ("The cure", r"Make the last weights of each block smaller by $\frac{1}{\sqrt{24}}$. Then all the blocks together add $24 \cdot \frac{1}{24} = 1$. At the end: $\sqrt2$ instead of 5."),
        ("A table of word vectors (D1.4)", r"Here, nothing is added up. A row is simply looked up. So $n_{in}$ plays no role, and a small fixed spread such as $0.02$ is usual.")],
        "Always ask the same question: how many numbers are added up here? That's your n."),
    callout("u-check", "note", "The check that takes a second", r"""
Before each long training run, send *one* batch through and look at three things:

1. **The first loss.** Close to $\ln K$ (or to the entropy of the class shares)?
2. **The spread in each layer.** About the same everywhere? It may differ by a factor of 2 or 3, but it mustn't keep growing or shrinking.
3. **The share of active neurons.** About half with ReLU. If it's $0\%$ or $100\%$ in one layer, that layer is useless.

And do the same for the *slopes* after the first backward pass.

In PyTorch, the start is one line per layer: `nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')`, and `nn.init.zeros_(layer.bias)`. You'll use it in C3.2."""),
    deeper("u-deeper", "Why sigmoid networks were so hopeless", r"""
The slope of the sigmoid is at most $\frac14$ (at 0). So on the way back, each layer multiplies the blame by *at most* $\frac14$, times the weights. In order to compensate for this, the weights would have to be 4 times as large. But then the $z$ get large, too, and the sigmoid ends up in its flat ends, where the slope is nearly 0. *There's no spread that works both forwards and backwards.*

In addition, the sigmoid only gives positive numbers. Its mean is $0.5$, and this mean is passed on from layer to layer: $\mathbb E[z^2]$ consists of a random part and a part that's the same for all the inputs. The more layers, the more all inputs look *alike*.

For tanh, there's a precise theory about this: for a weight variance of $\frac{1}{n}$ exactly, two different inputs neither run together nor drift apart chaotically. This is called the *edge of chaos*. Close to it, researchers have trained networks with thousands of layers, without normalization and without shortcuts (with orthogonal weights). For ReLU, this point is precisely He's $\frac2n$."""),
    summary(["Equal weights stay equal. Only chance breaks the symmetry. The bias may start at 0.", "Each layer multiplies the signal, forwards and backwards. After 30 layers, small mistakes are enormous.",
             "ReLU: variance 2 / inputs (He). Tanh: 2 / (inputs + outputs) (Xavier).", "Ask how many numbers are added up: that is n. For an image layer, it is channels times window.", "The first loss should be ln K. For rare classes, set the last bias to the logarithm of the odds.", "Look at one batch before you train: first loss, spread per layer, share of active neurons."],
            [r"\text{He: } \sigma^2 = \frac{2}{n_{in}}", r"\text{Xavier: } \sigma^2 = \frac{2}{n_{in} + n_{out}}", r"b = \ln\frac{p}{1 - p}"]),
]

REINFORCE = ([
    trace_block("r-trace", "The right spread, and one that's too large", TRACE, ["200 inputs, ReLU.", "He's variance.", "The spread is the square root.", "And if somebody takes 0.2 instead?", "The signal grows by this factor in each layer: the root of n · variance / 2.", "After ten layers."], [(1, "want"), (4, "per_layer"), (5, "after_10")]),
    runnable("r-code-depth", "Thirty layers, six kinds of starting weights", CODE_DEPTH),
    runnable("r-code-back", "The same on the way back: the slopes of each layer", CODE_BACK),
    runnable("r-code-bias", "A rare class: with and without the right bias", CODE_BIAS),
    runnable("r-code-work", "The way you'd do it at work: look at one batch before you train", CODE_WORK, ("numpy", "scikit-learn")),
    spot("Find the flaw", [r"A layer has 300 inputs and 100 neurons, with ReLU.", r"He's formula uses the number of inputs, so $n = 300$.", r"So the weights get the spread $\frac{2}{300} \approx 0.0067$.", r"The biases start at 0, and that's fine."], 2,
         r"$\frac{2}{300}$ is the *variance*. The spread (standard deviation) is its square root: $\sqrt{0.0067} = 0.082$, so twelve times as large. With $0.0067$, the signal would shrink to a twelfth in every layer. This is one of the most frequent mistakes in hand-written networks."),
    matching("What does the symptom tell you?", [("First loss 2.30 with 10 classes, and it falls", "Everything as it should be"), ("First loss 2.30, and it stays there for hours", "The signal vanishes: weights too small for this depth"), ("First loss 480", "The signal explodes, or the inputs aren't scaled"), ("All neurons of a layer give the same output", "They've been started with equal weights"), ("With 2% positives, the loss falls from 0.69 to 0.10 and then stays for long", "The network first had to learn how rare the class is")],
             "You can recognise all five of them within the first minute of a run."),
    cards([("Why not start all weights at 0?", "All neurons of a layer stay equal, and the slopes of the weights are 0."), ("He initialization?", "Variance 2 / number of inputs. For ReLU."), ("Xavier initialization?", "Variance 2 / (inputs + outputs). For tanh and sigmoid."), ("Where does the 2 in He's formula come from?", "ReLU throws away half of the mean square."),
           ("What should the first loss be?", "ln K, for K classes that are equally frequent."), ("Which bias for a rare class?", "ln(p / (1 − p)), in the last layer.")]),
    explain("In 3–5 sentences, explain to a friend why a deep network needs carefully chosen random starting weights, although all of them are changed during the training anyway.", "The weights must be random because equal neurons would get equal corrections and stay equal forever. The size of the random numbers matters because each layer multiplies the signal by about the same factor, and with 30 layers, even a factor of 0.8 makes it vanish. The same happens to the corrections on the way back, so the network would hardly learn anything. That's why you choose the spread so that the signal keeps its size: variance 2 / n for ReLU. The training can only change what it gets a slope for.",
            ["Equal weights stay equal (symmetry)", "Each layer multiplies the signal, so errors grow with the depth", "On the way back, the blame vanishes or explodes in the same way", "The spread is chosen so that the size stays the same"]),
], practices([
    ("calculator", r"A ReLU network has 20 hidden layers with 128 neurons each. The weights were drawn with the spread $0.1$. (a) By which factor does the signal change per layer? (b) And after 20 layers? (c) Which spread would be right? (d) Somebody suggests: *\"Then let's leave the weights as they are, and use 200 neurons per layer.\"* Is he right?",
     r"""**(a)** The mean square changes by $\frac12 n\sigma^2 = \frac12 \cdot 128 \cdot 0.01 = 0.64$. The signal itself by $\sqrt{0.64} = 0.8$.

**(b)** $0.8^{20} = 0.0115$. So about 1% is left. Not dead yet, but the slopes are about 100 times smaller than they should be, so the network learns far too slowly.

**(c)** $\sqrt{\frac{2}{128}} = 0.125$.

**(d)** Yes! $\frac12 \cdot 200 \cdot 0.01 = 1$. With 200 neurons, $0.1$ is exactly right. The spread and the width belong together. That's also the reason why a start that worked well can suddenly fail when somebody only changes the width of the layers."""),
    ("calculator", r"Derive the formula for *leaky ReLU*, which lets negative values through with the factor $a$: $f(z) = z$ for $z > 0$, and $a z$ otherwise. What do you get for $a = 0$ and for $a = 1$? And what does PyTorch's default start (variance $\frac{1}{3n}$) do to a signal in a network with ordinary ReLU?",
     r"""**The mean square after the activation.** $z$ is symmetrical around 0. The positive half contributes $\frac12 \mathbb E[z^2]$, the negative one $\frac{a^2}{2}\mathbb E[z^2]$. Together: $\frac{1 + a^2}{2}\mathbb E[z^2]$.

**It should stay the same:** $\frac{1 + a^2}{2} \cdot n\sigma^2 = 1$, so

$$\sigma^2 = \frac{2}{(1 + a^2)\,n}.$$

**Check:** $a = 0$ is ReLU: $\frac2n$ ✓. $a = 1$ is no activation at all: $\frac1n$ ✓.

**PyTorch's default:** $\frac12 n \cdot \frac{1}{3n} = \frac16$ for the mean square, so $\frac{1}{\sqrt6} = 0.41$ for the signal. After 5 layers $0.01$, after 10 layers $0.0001$.

(You get PyTorch's $\frac{1}{3n}$ from the formula above if you insert $a = \sqrt5$. This is really how it's written in the source code: `a=math.sqrt(5)`. It's not a deep idea. It reproduces an old habit.)"""),
    ("help", "A colleague shows you his log: 10 classes, equally frequent. `step 0: loss 14.2`, `step 100: loss 3.1`, `step 500: loss 2.3`, `step 5000: loss 2.3`. He says: *\"It learned very well at first, from 14 to 2.3, and then it got stuck. I need a better optimizer.\"* What do you answer?",
     r"""**It hasn't learned anything at all.** $\ln 10 = 2.30$ is the loss of a network that gives each class $10\%$. That's *pure guessing*. So the way from 14.2 to 2.3 was only the way from *"sure and wrong"* to *"I don't know"*.

**What presumably happened:** the first loss of 14.2 shows that the start was far too large (or the inputs aren't scaled). Huge scores, huge slopes, and in the first steps, the weights jumped so far that most of the ReLU neurons gave 0 for *every* input. They're dead (C1.3). Then only the bias of the last layer can learn, and the best it can do is to state the class shares: exactly $2.30$.

**How to check this in two minutes:**
1. Count the active neurons per layer after step 500. If it's $0\%$ somewhere, the case is clear.
2. Look at the predictions for ten different pictures. All the same? Then nothing gets through from the input.
3. Mean and spread of the inputs. 0 to 255?

**What to do:** standardise the inputs, He initialization, last layer 10 times smaller. Then the first loss has to be around 2.3, *and fall from there*.

**A better optimizer** wouldn't help: a slope of 0 stays 0 with every optimizer.

A good habit: write $\ln K$ as a line into every loss diagram. Everything above it is worse than guessing."""),
    ("help", "**An open problem. There's no recipe this time.** A hospital wants to recognise a rare disturbance of the heart rhythm from ECG curves (5,000 measured values each). It occurs in 0.5% of the recordings. The network has 34 layers. The first run: the loss drops from 0.69 to 0.03 within an hour, and everybody is happy. But the network doesn't find a single case. Plan what you'll check, in which order, and what you'd change about the start. How do you find out whether your changes have really helped?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. Understand the 0.03 first.** If the network says $0.5\%$ for *everybody*, the loss is the entropy of the class shares: $-0.005\ln 0.005 - 0.995 \ln 0.995 = 0.031$. So the success is an illusion: the network has learned in one hour *how rare* the disturbance is, and nothing else. This number belongs into the diagram as a line, from the beginning.

**2. Give it this knowledge for free.** Bias of the last layer: $\ln\frac{0.005}{0.995} = -5.3$. Now the training starts at $0.031$, and *every* improvement is a real one. You see after minutes, and not after an hour, whether it's learning.

**3. Does the input reach the output at all?** With 34 layers, that's the main suspect. Send one batch through: the spread per layer, the share of active neurons. Then the same for the slopes. If the output is the same for two different patients, the signal has died on the way.

**4. The inputs.** ECG devices measure in millivolts (0.001 ...) or in raw numbers (−2048 ... 2047). Are both in the data? Standardise *each recording*. And look for a baseline that drifts, because this can be much larger than the heartbeat itself.

**5. The start.** He initialization in the hidden layers, and small weights in the last one. For 34 layers, I'd also want normalization and shortcuts (C2.6 to C2.8). A good start alone makes a network trainable, but it stays delicate.

**6. Can it learn at all?** Take 20 recordings, 10 of them with the disturbance. Can the network learn them by heart? If it can't, there's a bug, and you don't need to think about anything else.

**7. The rare class** is a problem of its own, and no start solves it: batches with enough positive cases (B6.4), and a threshold that comes from the costs. A missed patient is worse than a second look by a doctor.

**8. How do you know that it has helped?** Not by the loss, because it's tiny everywhere. Precision and recall for the 0.5% on *other patients* (never the same person in training and test!). And change *one* thing at a time, with three different random starts each. If the difference between two starts is larger than between two ideas, you haven't shown anything.

**Before a doctor uses it:** let it run alongside for some months without anybody acting on it, and compare. The most important point here is the first one, though: *a falling loss isn't yet learning.*"""),
]))
assert near(0.8 ** 20, 0.0115, 0.0001) and near(-0.005 * math.log(0.005) - 0.995 * math.log(0.995), 0.0315, 0.0002) and near(math.log(0.005 / 0.995), -5.293, 0.001)

PRACTICE = (maths([
    (r"A ReLU layer has 800 inputs. Which *variance* does He initialization use?", "0.0025", 0.00001, r"$\frac{2}{800}$"),
    (r"And which spread (standard deviation)?", "0.05", 0.0001, r"$\sqrt{0.0025}$"),
    (r"Xavier for a layer with 30 inputs and 20 outputs: which variance?", "0.04", 0.0001, r"$\frac{2}{30 + 20}$"),
    (r"No activation function, 50 inputs with the mean square 1, weights with the variance $0.08$. What's the mean square of $z$?", "4", 0.001, r"$n \sigma^2 q = 50 \cdot 0.08$"),
    (r"The signal is multiplied by $0.5$ in each layer. What's left of 1 after 6 layers? (4 decimals)", "0.0156", 0.0001, r"$0.5^6 = \frac{1}{64}$"),
    (r"He, but with uniform numbers between $-a$ and $a$. The layer has 150 inputs. What's $a$?", "0.2", 0.001, r"$\sqrt{\frac{6}{150}}$"),
    (r"100 classes, all equally frequent. What should the first loss be? (2 decimals)", "4.61", 0.006, r"$\ln 100$"),
    (r"$10\%$ of the examples are positive. Which bias does the last layer (sigmoid) get at the start? (2 decimals)", "-2.2", 0.006, r"$\ln\frac{0.1}{0.9}$"),
    (r"ReLU, 32 neurons per layer, weights with the spread $0.5$. By which factor does the signal grow per layer?", "2", 0.001, r"$\sqrt{\frac12 \cdot 32 \cdot 0.25}$"),
]), coding([
    ("Write `he_spread(n_in, slope=0)`: the standard deviation for a layer with leaky ReLU, whose slope for negative values is `slope`. The variance is `2 / ((1 + slope²) · n_in)`. Round to 4 decimals.",
     "def he_spread(n_in, slope=0):\n    # TODO\n    pass\n\nprint(he_spread(800), he_spread(100, 1))",
     "def he_spread(n_in, slope=0):\n    return round((2 / ((1 + slope ** 2) * n_in)) ** 0.5, 4)\n\nprint(he_spread(800), he_spread(100, 1))",
     "assert he_spread(800) is not None, 'nothing is returned yet'\nassert he_spread(800) == 0.05\nassert he_spread(100, 1) == 0.1, 'slope 1: no activation, so 1 / n'\nassert he_spread(200) == 0.1\nassert he_spread(75, 5 ** 0.5) == round((1 / 225) ** 0.5, 4)",
     ["The formula gives the variance.", "The spread is the square root of it."]),
    ("Write `layers_until_dead(n, spread, limit)`: a ReLU network with `n` neurons per layer and weights with this spread. The signal starts at 1. After how many layers is it below `limit` for the first time? Return `None` if it never gets smaller.",
     "def layers_until_dead(n, spread, limit):\n    # TODO\n    pass\n\nprint(layers_until_dead(128, 0.1, 0.01))",
     "def layers_until_dead(n, spread, limit):\n    factor = (n * spread ** 2 / 2) ** 0.5\n    if factor >= 1:\n        return None\n    signal, layers = 1.0, 0\n    while signal >= limit:\n        signal *= factor\n        layers += 1\n    return layers\n\nprint(layers_until_dead(128, 0.1, 0.01))",
     "assert layers_until_dead(128, 0.1, 0.01) != None, 'nothing is returned yet'\nassert layers_until_dead(128, 0.1, 0.01) == 21\nassert layers_until_dead(8, 0.25, 0.1) == 4, 'the factor is 0.5'\nassert layers_until_dead(8, 1, 0.1) is None, 'it grows'",
     ["The factor per layer: the root of n · spread² / 2.", "Check first whether the factor is at least 1. Otherwise your loop never ends."]),
    ("Write `first_bias(labels, classes)`: a list with the bias for each class, `ln(share)`, rounded to 3 decimals. So that no class gets the logarithm of 0, add 1 to *each* count before you calculate the shares.",
     "import math\n\ndef first_bias(labels, classes):\n    # TODO\n    pass\n\nprint(first_bias([0, 0, 0, 1], 2))",
     "import math\n\ndef first_bias(labels, classes):\n    counts = [labels.count(k) + 1 for k in range(classes)]\n    return [round(math.log(c / sum(counts)), 3) for c in counts]\n\nprint(first_bias([0, 0, 0, 1], 2))",
     "import math\nassert first_bias([0, 0, 0, 1], 2) is not None, 'nothing is returned yet'\nassert first_bias([0, 0, 0, 1], 2) == [round(math.log(4 / 6), 3), round(math.log(2 / 6), 3)]\nassert first_bias([], 4) == [round(math.log(0.25), 3)] * 4, 'no labels: all equally likely'\nassert first_bias([2, 2], 3) == [round(math.log(0.2), 3), round(math.log(0.2), 3), round(math.log(0.6), 3)]",
     ["`labels.count(k)` counts one class.", "Divide by the sum of the *increased* counts."]),
]), concepts([
    ("Why does He's formula contain a 2, and the one for tanh doesn't?", ["ReLU has two parts", "Because the bias counts, too", "ReLU removes half of the mean square, and the weights have to make up for it", "So that it learns twice as fast"], 2, "The negative half becomes 0. In order that the signal keeps its size, the variance of the weights has to be twice as large."),
    ("You double the width of all the layers, and leave the spread of the weights as it is. What happens?", ["The signal grows in each layer by √2 compared with before", "Nothing, because the spread is the same", "The network gets twice as deep", "The symmetry comes back"], 0, "The variance of the sum grows with the number of summands. That's why the spread has to depend on n."),
    ("The first loss of a network with 1,000 classes is 6.9. What do you think?", ["Far too high, the weights explode", "It has already learned something", "The learning rate is too large", "As it should be: ln 1000"], 3, "$\\ln 1000 = 6.91$. The network knows nothing yet, and says so honestly."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which statements are true? Select all.", [0, 2, 3], "The biases may all start at 0. The right spread depends on the width of the layer.", {"options": ["Neurons that start equal stay equal", "The biases have to be random, too", "The blame on the way back can vanish just like the signal", "Only the variance of the random numbers matters, not whether they're normal or uniform", "0.01 is a good spread for every layer"]}),
    ("numerical", "Numerical", "A ReLU layer has 50 inputs. Which spread (standard deviation) does He initialization use?", "0.2", r"$\sqrt{\frac{2}{50}} = 0.2$.", {"tolerance": 0.001}),
    ("true-false", "Theory", "If the first loss is exactly ln K and then never changes, the network is learning, only slowly.", 1, "False: ln K is guessing. If it stays there, no information gets from the input to the output.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", r"Each layer passes on only $90\%$ of the signal. What share is left after 22 layers? (1 decimal)", "0.1", r"$0.9^{22} = 0.098$.", {"tolerance": 0.006}),
    ("mcq", "Intuition", "Why do you make the weights of the last layer especially small?", 2, "Then all the scores are close to 0, and the network starts undecided, with a loss of ln K.", {"options": ["So that it learns more slowly", "Because it has the most inputs", "So that the network isn't already sure of something at the start", "To save memory"]}),
    ("numerical", "Numerical", "Xavier for a layer from 100 to 100: which variance?", "0.01", r"$\frac{2}{200} = 0.01$.", {"tolerance": 0.0001}),
    ("debugging", "Coding", "The signal in this ReLU network vanishes. What's wrong?", 1, "`2 / n_in` is the variance, but `normal(0, s)` expects the standard deviation.", {"code": "W = rng.normal(0, 2 / n_in, size=(n_out, n_in))\nb = np.zeros(n_out)", "options": ["The bias has to be random", "The square root is missing: np.sqrt(2 / n_in)", "It has to be n_out instead of n_in", "The shape is the wrong way round"]}),
    ("interpretation", "Practical", "In a deep ReLU network, the share of active neurons is 50% in layer 1, 48% in layer 5 and 0% in layer 9. What follows from this?", 3, "Nothing gets through layer 9, neither forwards nor backwards. All the layers before it get no slope any more.", {"options": ["That's normal, the last layers are always quieter", "Layer 9 is especially sure", "Only layer 9 can't learn any more", "No layer up to layer 9 learns anything any more"]}),
    ("ordering", "Practical", "Bring the steps for a new deep network into a sensible order.", [2, 0, 3, 1], "First the inputs, then the weights, then a look at one batch, and only then the training.", {"items": ["Start the weights with He, the last layer smaller", "Start the long training run", "Standardise the inputs", "Send one batch through: first loss, spreads, active neurons"]}),
    ("interview", "Intuition", "An interviewer asks: *\"Why does weight initialization matter, and how would you choose it?\"* Write your answer, then tick the points you covered.",
     ["Symmetry: identical weights get identical gradients, so the weights must be random", "Variance: each layer multiplies the signal and the gradient, so depth turns small errors into vanishing or exploding ones", "He (2 / fan-in) for ReLU, Xavier (2 / (fan-in + fan-out)) for tanh, with the reason for the factor 2", "The last layer: small weights, bias from the class frequencies, first loss about ln K", "Normalization and residual connections reduce the sensitivity, and pretrained weights are the best start"], "Mention how you'd check it: one batch, spread per layer, first loss. That shows that you've really done it.", {}),
])

STARTER = '''import numpy as np


def start(rng, n_in, n_out, kind):
    # TODO: random weights with the shape (n_out, n_in).
    # "he": normal, variance 2 / n_in.  "xavier": normal, variance 2 / (n_in + n_out)
    # "torch": uniform between -1 / root(n_in) and +1 / root(n_in)
    pass


def forward(X, net):
    # given: all the layers, as in C1.7 (ReLU everywhere except at the end)
    kept = [X]
    for i, (W, b) in enumerate(net):
        Z = kept[-1] @ W.T + b
        kept.append(Z if i == len(net) - 1 else np.maximum(0, Z))
    return kept


def spreads(X, net):
    # TODO: a list with one number per HIDDEN layer: the root of the mean square of its outputs
    pass


def last_bias(y, classes):
    # TODO: ln(share of each class). Add 1 to each count first, so that nobody gets the logarithm of 0
    pass


def make_net(rng, sizes, kind, y):
    # TODO: a list of pairs (W, b), from the first layer to the last. All the biases are 0.
    # Then the last layer: its weights times 0.1, and its bias from last_bias
    pass


def orthogonal(rng, n):
    # TODO: a random n x n matrix that only turns: np.linalg.qr of normal random numbers gives Q and R.
    # Multiply each column of Q by the sign of the matching diagonal entry of R (then no direction is preferred)
    pass


def calibrate(net, X):
    # TODO: go through the layers with the batch X. In each HIDDEN layer, calculate Z, and divide W, b and Z by Z.std().
    # The last layer stays as it is. Return a NEW list
    pass


# ---- the demo ----
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
X = (X - X.mean()) / X.std()


def first_loss(net):
    S = forward(X, net)[-1]
    S = S - S.max(axis=1, keepdims=True)
    return float(-(S - np.log(np.exp(S).sum(axis=1, keepdims=True)))[np.arange(len(y)), y].mean())


def train(net, epochs=8, rate=0.05):
    rng = np.random.default_rng(0)
    for _ in range(epochs):
        order = rng.permutation(1200)
        for i in range(0, 1200, 32):
            j = order[i:i + 32]
            kept = forward(X[j], net)
            P = np.exp(kept[-1] - kept[-1].max(axis=1, keepdims=True))
            D = (P / P.sum(axis=1, keepdims=True) - np.eye(10)[y[j]]) / len(j)
            new = []
            for k in range(len(net) - 1, -1, -1):
                W, b = net[k]
                new.append((W - rate * D.T @ kept[k], b - rate * D.sum(axis=0)))
                D = (D @ W) * (kept[k] > 0)
            net = new[::-1]
    return float((forward(X[1200:], net)[-1].argmax(axis=1) == y[1200:]).mean())


sizes = [64] + [64] * 10 + [10]
if start(np.random.default_rng(0), 2, 2, "he") is not None and make_net(np.random.default_rng(0), [2, 2], "he", y) is not None:
    for kind in ("torch", "xavier", "he"):
        net = make_net(np.random.default_rng(0), sizes, kind, y)
        s = spreads(X, net)
        print(f"{kind:<7} layer 1: {s[0]:.2f}, layer 10: {s[-1]:.4f} | first loss {first_loss(net):.2f} | right after 8 epochs: {train(net):.0%}")
        if kind == "torch" and calibrate(net, X[:200]) is not None:
            net = calibrate(net, X[:200])
            s = spreads(X, net)
            print(f"   the same one, calibrated: layer 1: {s[0]:.2f}, layer 10: {s[-1]:.4f} | first loss {first_loss(net):.2f} | right after 8 epochs: {train(net):.0%}")
if orthogonal(np.random.default_rng(0), 2) is not None:
    v = np.ones(64)
    for _ in range(1000):
        v = orthogonal(np.random.default_rng(_), 64) @ v
    print("length of a vector after 1,000 orthogonal layers without ReLU:", round(float(np.linalg.norm(v)), 6), "(before: 8.0)")
'''
M1 = """import numpy as np
_g = np.random.default_rng(0)
_w = start(_g, 400, 300, 'he')
assert _w is not None, 'start returns nothing yet'
assert _w.shape == (300, 400), 'the shape is (n_out, n_in)'
assert abs(_w.std() / (2 / 400) ** 0.5 - 1) < 0.02 and abs(_w.mean()) < 0.001, 'he: variance 2 / n_in'
_w = start(_g, 400, 100, 'xavier')
assert abs(_w.std() / (2 / 500) ** 0.5 - 1) < 0.03, 'xavier: variance 2 / (n_in + n_out)'
_w = start(_g, 400, 300, 'torch')
assert np.abs(_w).max() <= 0.05 and np.abs(_w).max() > 0.0499 and abs(_w.std() / (0.05 / 3 ** 0.5) - 1) < 0.02, 'torch: uniform between -1 / root(n_in) and 1 / root(n_in)'
_n = [(np.eye(2), np.zeros(2)), (2 * np.eye(2), np.zeros(2)), (np.ones((1, 2)), np.zeros(1))]
_s = spreads(np.array([[3.0, -1], [1, 1]]), _n)
assert _s is not None, 'spreads returns nothing yet'
assert len(_s) == 2, 'one number per hidden layer, without the input and without the last layer'
assert np.allclose(_s, [(11 / 4) ** 0.5, 2 * (11 / 4) ** 0.5]), 'the root of the mean square, after ReLU'"""
M2 = """import numpy as np
_b = last_bias(np.array([0, 0, 0, 0, 2]), 3)
assert _b is not None, 'last_bias returns nothing yet'
assert np.allclose(_b, np.log(np.array([5, 1, 2]) / 8)), 'add 1 to each count, also for a class that never occurs'
_y = np.array([0] * 90 + [1] * 10)
_net = make_net(np.random.default_rng(0), [20, 500, 300, 2], 'he', _y)
assert _net is not None, 'make_net returns nothing yet'
assert [W.shape for W, _ in _net] == [(500, 20), (300, 500), (2, 300)]
assert all(np.all(b == 0) for _, b in _net[:-1]) and np.allclose(_net[-1][1], last_bias(_y, 2))
assert abs(_net[0][0].std() / 0.1 ** 0.5 - 1) < 0.03 and abs(_net[1][0].std() / (2 / 500) ** 0.5 - 1) < 0.03
assert abs(_net[-1][0].std() / (0.1 * (2 / 300) ** 0.5) - 1) < 0.12, 'only the last layer is made 10 times smaller'
_X = np.random.default_rng(1).normal(size=(200, 20))
_S = forward(_X, _net)[-1]
_P = np.exp(_S) / np.exp(_S).sum(axis=1, keepdims=True)
assert abs(_P[:, 1].mean() - 0.11) < 0.03, 'before the training, everybody should get about the class shares'"""
M3 = """import numpy as np
_q = orthogonal(np.random.default_rng(0), 40)
assert _q is not None, 'orthogonal returns nothing yet'
assert _q.shape == (40, 40) and np.allclose(_q @ _q.T, np.eye(40)), 'it must not stretch anything'
_Z = np.random.default_rng(3).normal(size=(40, 40))
assert np.allclose(np.diag(orthogonal(np.random.default_rng(3), 40).T @ _Z) > 0, True), 'the signs of the diagonal of R are missing'
_g = np.random.default_rng(0)
_X = _g.normal(size=(300, 30))
_net = [(0.01 * _g.normal(size=(30, 30)), 0.001 * np.ones(30)) for _ in range(12)] + [(_g.normal(size=(4, 30)), np.arange(4.0))]
_old = [(W.copy(), b.copy()) for W, b in _net]
_new = calibrate(_net, _X)
assert _new is not None, 'calibrate returns nothing yet'
assert all(np.array_equal(a, c) and np.array_equal(b, d) for (a, b), (c, d) in zip(_net, _old)), 'the old network must stay as it is'
assert np.array_equal(_new[-1][0], _old[-1][0]) and np.array_equal(_new[-1][1], _old[-1][1]), 'the last layer stays'
_A = _X
for _W, _b in _new[:-1]:
    _z = _A @ _W.T + _b
    assert abs(_z.std() - 1) < 1e-6, 'in every hidden layer, Z must have the spread 1, measured with the NEW layers before it'
    _A = np.maximum(0, _z)
assert np.allclose(_new[0][0] / _new[0][0][0, 0], _old[0][0] / _old[0][0][0, 0]), 'only one number per layer changes'"""

write_chapter(MODULE, "td-initialization", SLUG, "Weight Initialization", [
    ("initialization", "The choice of the numbers with which the weights start before the training."),
    ("symmetry", "Neurons with the same weights get the same corrections, so they stay the same forever. Random weights break it."),
    ("vanishing gradient", "On the way back through many layers, the slopes get smaller and smaller, until the first layers no longer learn."),
    ("exploding gradient", "The slopes get larger and larger from layer to layer, and a single step ruins the weights."),
    ("fan-in", "The number of inputs of a neuron, so the number of terms in its sum.", r"n_{in}"),
    ("gain", "The factor in the spread gain / root of the inputs. It makes up for what the activation takes away.", r"\sigma = \frac{g}{\sqrt{n_{in}}}"),
    ("He initialization", "Random weights with the variance 2 / fan-in. Keeps the size of the signal in ReLU networks.", r"\sigma^2 = \frac{2}{n_{in}}"),
    ("Xavier initialization", "Random weights with the variance 2 / (fan-in + fan-out). For tanh and sigmoid.", r"\sigma^2 = \frac{2}{n_{in} + n_{out}}"),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, """
**Get a deep network going.** Ten hidden layers, real digits. Whether anything is learned at all depends only on what you write here.

1. `start` and `spreads`: three kinds of random weights, and a look into the row of children.
2. `last_bias` and `make_net`: a complete network that honestly says at the start that it doesn't know anything yet.
3. `orthogonal` and `calibrate`: a matrix that only turns, and a start that adjusts itself to the data.

Then read the output. Which start never gets beyond guessing? And what does calibrating make of *exactly the same* random numbers? Now change the depth in `sizes` from 10 to 3. What do you notice about the differences?""", STARTER, [
    ("How loud should it be?", "Three kinds of starting weights, and the size of the signal in each layer.", M1), ("An honest start", "The bias from the class shares, and a whole network.", M2), ("Turn and adjust", "Orthogonal matrices, and a start that measures itself.", M3)]))
