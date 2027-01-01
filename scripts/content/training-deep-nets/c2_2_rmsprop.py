"""
Generates C2.2 "Momentum, AdaGrad and RMSProp" (topics as in Goodfellow Ch. 8.3 and 8.5, in our own words).

Run from the repo root (needs torch and scikit-learn for the measured tables):
    python3 scripts/content/training-deep-nets/c2_2_rmsprop.py
Check with scripts/content/verify_chapter.py.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from chapter_kit import *  # noqa: E402,F403
import lab  # noqa: E402
import numpy as np  # noqa: E402

MODULE, SLUG = "training-deep-nets", "02-momentum-and-rmsprop"
data = lab.digits()
pct = lambda v: f"{100 * v:.0f}%"

OPTS = (("SGD", lab.SGD, (0.003, 0.01, 0.03, 0.1, 0.3)), ("Momentum 0.9", lab.MOMENTUM, (0.003, 0.01, 0.03, 0.1)), ("AdaGrad", lab.ADAGRAD, (0.003, 0.01, 0.03, 0.1)), ("RMSProp", lab.RMSPROP, (0.0003, 0.001, 0.003, 0.01)))
RACE = []
for name, opt, rates in OPTS:
    a = lab.race(lambda: lab.mlp(), opt, data, 5, rates)
    b = lab.race(lambda: lab.mlp(depth=10, start=None), opt, data, 10, rates)
    RACE.append([name, f"{a[0]:g}", f"{a[1][0]:.2f} → {a[1][-1]:.3f}", f"{b[0]:g}", f"{b[1][0]:.2f} → {b[1][-1]:.2f}", pct(b[2][-1])])
print(*RACE, sep="\n")
RATES = [[name] + [pct(lab.race(lambda: lab.mlp(), opt, data, 5, (lr,))[2][-1]) for lr in (1e-4, 1e-3, 1e-2, 1e-1, 1)] for name, opt in (("Momentum 0.9", lab.MOMENTUM), ("RMSProp", lab.RMSPROP))]
print(*RATES, sep="\n")

# a rare word and a frequent one: both are worth exactly 1


def words(kind, lr, steps=3000, seed=0):
    r = np.random.default_rng(seed)
    w, s = np.zeros(2), np.zeros(2)
    for _ in range(steps):
        x = (r.random(2) < (0.5, 0.005)).astype(float)
        g = (w @ x - x.sum() - 0.3 * r.normal()) * x
        s = s + g * g if kind == "ada" else np.ones(2)
        w = w - lr * g / (np.sqrt(s) + 1e-8)
    return w


RARE = [[name] + [f"{v:.2f}" for v in np.mean([words(k, lr, seed=s) for s in range(50)], 0)] for name, k, lr in (("SGD, rate 0.01", "sgd", 0.01), ("SGD, rate 0.1", "sgd", 0.1), ("AdaGrad, rate 0.5", "ada", 0.5))]
print(*RARE, sep="\n")

# by hand
assert near(0.9 ** 50, 0.00515, 0.0001) and near(1 / math.sqrt(0.9 * 0.00515 + 0.1), 3.09, 0.01) and near(math.sqrt(2 / 64), 0.177, 0.001) and near(math.sqrt(2 / 10000), 0.0141, 0.0001)
assert near(math.log(0.02) / math.log(1 - 0.0019), 2057, 1)
assert near(4 / math.sqrt(16), 1) and near(3 / math.sqrt(25), 0.6) and near(0.03 / math.sqrt(0.0025), 0.6)
s1, s2 = 0.1 * 16, 0.9 * 1.6 + 0.1 * 9
assert near(s1, 1.6) and near(s2, 2.34) and near(4 / math.sqrt(s1), 3.16, 0.005) and near(3 / math.sqrt(s2), 1.96, 0.005)
assert near(1 - 0.1 * (0.9 * 5 + 1), 0.45) and near(1 - 0.1 * (0.9 * 5 + 0.55), 0.495)
assert near(math.sqrt(0.1 / 1.9), 0.229, 0.001)

TRACE = """rate, rho = 0.1, 0.5
w, s = 1.0, 0.0
g = 4.0
s = rho * s + (1 - rho) * g * g
step = round(rate * g / s ** 0.5, 3)
w = round(w - step, 3)
g = 2.0
s = rho * s + (1 - rho) * g * g
step = round(rate * g / s ** 0.5, 3)
w = round(w - step, 3)"""

CODE_RACE = """import numpy as np
curvature = np.array([1.0, 1000.0])                           # one very flat and one very steep direction

def steps_needed(kind, lr, beta=0.9, rho=0.9, limit=5000):
    x, v, s = np.array([1.0, 1.0]), np.zeros(2), np.zeros(2)
    for n in range(1, limit + 1):
        g = curvature * x
        if kind == 'sgd':        x = x - lr * g
        elif kind == 'momentum': v = beta * v + g; x = x - lr * v
        elif kind == 'adagrad':  s = s + g * g; x = x - lr * g / (np.sqrt(s) + 1e-8)
        elif kind == 'rmsprop':  s = rho * s + (1 - rho) * g * g; x = x - lr * g / (np.sqrt(s) + 1e-8)
        if abs(x).max() > 1e6: return 'explodes'
        if abs(x).max() < 0.02: return n
    return 'over 5000'

for kind, rates in (('sgd', (0.0005, 0.0019, 0.003)), ('momentum', (0.0005, 0.0019, 0.003)),
                    ('adagrad', (0.01, 0.1, 1.0)), ('rmsprop', (0.001, 0.01, 0.03))):
    print(f'{kind:<9}', {lr: steps_needed(kind, lr) for lr in rates})"""

CODE_SCALE = """import numpy as np
def path(kind, factor, lr, steps=3):                          # the loss is factor * (w - 3)^2
    w, s, out = 0.0, 0.0, []
    for _ in range(steps):
        g = factor * 2 * (w - 3)
        s = 0.9 * s + 0.1 * g * g
        w = w - lr * (g if kind == 'sgd' else g / (s ** 0.5 + 1e-8))
        out.append(round(w, 3))
    return out

for factor in (1, 1000, 0.001):
    print(f'loss times {factor:<6} SGD {str(path("sgd", factor, 0.1)):<32} RMSProp {path("rmsprop", factor, 0.1)}')

print('eps, if all the slopes are tiny (one millionth):')
for eps in (1e-8, 1e-6, 1e-3):
    g = 1e-6
    print(f'  eps {eps:<6} step = {g / (g + eps):.3f} times the rate')"""

CODE_WORK = """import numpy as np
from sklearn.datasets import load_digits
X, y = load_digits(return_X_y=True)
X = (X - X.mean()) / X.std()
sizes = [64] + [64] * 6 + [10]                                # six hidden layers, started far too small on purpose

def start():
    rng = np.random.default_rng(0)
    return [p for a, b in zip(sizes, sizes[1:]) for p in (rng.normal(size=(a, b)) / (3 * a) ** 0.5, np.zeros(b))]

def slopes(params, X, y):
    kept = [X]
    for i in range(0, len(params), 2):
        Z = kept[-1] @ params[i] + params[i + 1]
        kept.append(Z if i == len(params) - 2 else np.maximum(0, Z))
    P = np.exp(kept[-1] - kept[-1].max(axis=1, keepdims=True)); P /= P.sum(axis=1, keepdims=True)
    loss = -np.log(P[np.arange(len(y)), y] + 1e-12).mean()
    P[np.arange(len(y)), y] -= 1
    D, out = P / len(y), []
    for i in range(len(params) - 2, -1, -2):
        a = kept[i // 2]
        out[:0] = [a.T @ D, D.sum(axis=0)]
        D = (D @ params[i].T) * (a > 0)
    return loss, out

def train(kind, lr, steps=300):
    params, rng = start(), np.random.default_rng(1)
    memory = [np.zeros_like(p) for p in params]
    for t in range(steps):
        j = rng.integers(0, 1200, 64)
        loss, grads = slopes(params, X[j], y[j])
        if t == 0: first = [np.abs(g).mean() for g in grads[::2]]
        for i, g in enumerate(grads):
            if kind == 'momentum':
                memory[i] = 0.9 * memory[i] + g; step = memory[i]
            else:
                memory[i] = 0.99 * memory[i] + 0.01 * g * g; step = g / (np.sqrt(memory[i]) + 1e-8)
            params[i] = params[i] - lr * step
    return first, slopes(params, X[:1200], y[:1200])[0]

first, _ = train('momentum', 0.01, 1)
print('typical slope at the start, first and last layer:', f'{first[0]:.0e}', f'{first[-1]:.0e}')
for kind, lr in (('momentum', 0.01), ('momentum', 0.1), ('rmsprop', 0.001), ('rmsprop', 0.003)):
    print(f'{kind:<9} rate {lr:<6} loss after 300 steps: {train(kind, lr)[1]:.1f}')"""

UNDERSTAND = [
    story("One Spoon for Everything", r"""
The new helper has learned one thing by heart: *if the chai is too weak, one spoon more.* He does this with everything.

One spoon more milk: nobody notices. One spoon more sugar: that's good. One spoon more salt in the samosas: on that day, all forty samosas go to the crows.

"But you said one spoon!" he defends himself.

"For the *sugar*," says Meena. She puts the jars in a row and takes four spoons of different sizes out of the drawer. The ladle goes into the milk. The pinch spoon goes into the salt.

"And how do I know which spoon belongs to which jar?"

The niece thinks about it. "Write down how much you've had to correct with each jar so far. Where you always have to correct a lot, take a small spoon. Where there's hardly ever anything to do, a large one."

"And if it changes? In summer, the milk is thinner."

"Then cross out the old notes from time to time," says Meena. """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
So far, all the weights of a network share *one* learning rate. That's the helper with his spoon. In this chapter, each weight gets a rate of its own, and it finds this rate by itself. Five parts:

1. **Two different problems:** noise, and directions that don't fit together.
2. **Momentum** against the noise. A short look back, and two things that are new.
3. **AdaGrad:** a spoon for each jar.
4. **RMSProp:** and forget what was long ago.
5. **A race, and the work:** when which one is worth it.

You need A6.2 (momentum), A6.3 (SGD) and C2.1. In C2.3, both ideas come together in Adam. A good place for a break is after part 3."""),
    callout("u-two", "key-idea", "Part 1: Two different problems", r"""
A step in SGD is *rate times slope*. Two things can be wrong with the slope:

**It's noisy.** Every mini-batch says something a little different. You'd like to have the *mean* of the last few slopes. That's what momentum is for.

**It has the wrong size.** In one layer, the slopes are around $0.1$, and in another, around $0.00001$ (C2.1). A rate that suits the first one is ten thousand times too small for the second. Here, momentum helps only a little. You'd like to have *a rate of its own for each weight.*

Keep these two apart. Most questions about optimizers become easy if you first ask: *is it noise, or is it size?*"""),
    worked("u-we-two", "One rate for two weights", [
        ("The task", r"Predict the price of a flat from the area in square metres (around $100$) and the number of rooms (around $3$)."),
        ("The slopes", r"The slope for a weight is *error times input*. With an error of $0.5$: $50$ for the area, $1.5$ for the rooms."),
        ("In both directions", r"Not only is the slope of the area about 33 times as large. The curvature is even $33^2 \approx 1{,}100$ times as large."),
        ("The limit", r"The steep direction decides (A6.2): the rate has to be smaller than $\frac{2}{100^2} = 0.0002$."),
        ("The price", r"With this rate, the weight of the rooms changes by about $0.0002 \cdot 9 = 0.2\%$ of its error per step. So it needs thousands of steps."),
        ("The cure that you know", r"Standardise the inputs (B6.1). But what about layer 7 of a network? Its inputs change during the training. There, you can't simply standardise once at the beginning.")],
        "Standardising solves the problem for the inputs. For the layers inside, you need either normalization (C2.6) or a rate for each weight."),
    callout("u-momentum", "definition", "Part 2: Momentum, seen as an average", r"""
In A6.2, momentum was a ball that rolls. Here's the second way to see it: **the velocity is a sliding mean of the slopes.**

$$v \leftarrow \beta v + g, \qquad w \leftarrow w - \alpha v$$

With $\beta = 0.9$, the last slope counts fully, the one before it $0.9$, then $0.81$, and so on. Together $1 + 0.9 + 0.81 + \dots = 10$. So:

- If all the slopes point in the same direction, the step is **10 times as long**. In general $\frac{1}{1 - \beta}$.
- If they point in different directions, they **cancel out**.

Many books write $v \leftarrow \beta v + (1 - \beta) g$ instead. Then it's a real mean, without the factor 10. Both are the same if you adapt the rate. **But watch out when you copy settings:** rate $0.1$ in one form is $0.01$ in the other! PyTorch uses the first form."""),
    worked("u-we-noise", "How momentum calms the noise", [
        ("Four batches", r"The true slope is $1$. The batches report $4, \; -2, \; 4, \; -2$. The mean is right, but every single one is far off."),
        ("SGD", r"Steps forwards and backwards: $4, -2, 4, -2$."),
        ("The sliding mean with β = 0.5", r"$v = 0.5v + 0.5g$: $\;2, \; 0, \; 2, \; 0$. The same mean, but it only swings by 1, and not by 3."),
        ("With β = 0.9", r"For noise that's different each time, the swings shrink by the factor $\sqrt{\frac{1 - \beta}{1 + \beta}} = \sqrt{\frac{0.1}{1.9}} = 0.23$."),
        ("Like a larger batch?", r"Nearly! The mean over about 10 batches. But these slopes come from *different places*. If the weights move quickly, the old slopes are out of date.")],
        "Momentum replaces a larger batch a little, without any extra work."),
    worked("u-we-nesterov", "Nesterov: first look where you'll end up", [
        ("The idea", r"The velocity will carry you further in any case. So calculate the slope *there*, and not where you are now."),
        ("With numbers", r"$f = \frac12 x^2$, so the slope is $x$. You're at $x = 1$, with $v = 5$, $\alpha = 0.1$, $\beta = 0.9$."),
        ("Ordinary momentum", r"$v = 4.5 + 1 = 5.5$. New place: $1 - 0.55 = 0.45$."),
        ("Nesterov", r"Where does the old velocity carry me? To $1 - 0.1 \cdot 4.5 = 0.55$. The slope there is $0.55$. $v = 4.5 + 0.55 = 5.05$. New place: $0.495$."),
        ("What's the difference?", r"It notices *earlier* that the valley floor is near, and brakes. So it swings less."),
        ("In PyTorch", r"`SGD(..., momentum=0.9, nesterov=True)`. It costs nothing, and is usually a little better. It's no miracle.")],
        "Ordinary momentum: first look, then run. Nesterov: first run, then look."),
    worked("u-we-steep", "What momentum does for the valley, and what it doesn't", [
        ("The valley", r"Curvatures $1$ and $1000$. Error along the floor and across, both $1$ at first."),
        ("SGD", r"The rate has to be below $\frac{2}{1000}$. With $0.0019$, the floor shrinks by $0.19\%$ per step. Until $2\%$ is left, it takes about 2,060 steps."),
        ("Momentum 0.9", r"On the floor, all the slopes point the same way, so the steps are 10 times as long: about 170 steps."),
        ("An adaptive method", r"Divides the steep direction by about 1000, and the flat one by about 1. Now both are equally fast. It only depends on how long a step is."),
        ("So is momentum useless here?", r"No. But it only fights against the *symptom* (slow progress). Dividing fights against the *cause* (the different sizes)."),
        ("And with 50 layers?", r"There, the sizes differ by more than a factor of 1,000. Momentum's factor of 10 isn't enough any more.")],
        "You'll find exactly these numbers in the first program of the Reinforce stage."),
    callout("u-adagrad", "definition", "Part 3: AdaGrad, a spoon for each jar", r"""
For each weight, write down the sum of all its *squared* slopes so far. Then divide the step by the root of it:

$$s \leftarrow s + g^2, \qquad w \leftarrow w - \frac{\alpha}{\sqrt s + \varepsilon}\, g$$

(John Duchi and others, 2011.) Everything happens *for each weight separately*.

- A weight with large slopes gets a large $s$, and so a small rate.
- A weight with small or rare slopes gets a large rate.

**Why the square?** So that plus and minus don't cancel out. And the root brings it back to the size of a slope.

$\varepsilon$ is a tiny number such as $10^{-8}$, so that you never divide by 0. This is called an **[[adaptive learning rate]]**."""),
    worked("u-we-adagrad", "AdaGrad, by hand", [
        ("Two weights", r"The slopes of the first one: $4$, then $3$. The second one's are 100 times smaller: $0.04$, then $0.03$. Rate $\alpha$."),
        ("Step 1, first weight", r"$s = 16$. Step: $\alpha \cdot \frac{4}{4} = \alpha$."),
        ("Step 1, second weight", r"$s = 0.0016$. Step: $\alpha \cdot \frac{0.04}{0.04} = \alpha$. The same!"),
        ("Step 2, first weight", r"$s = 16 + 9 = 25$. Step: $\alpha \cdot \frac35 = 0.6\,\alpha$."),
        ("Step 2, second weight", r"$s = 0.0025$. Step: $\alpha \cdot \frac{0.03}{0.05} = 0.6\,\alpha$. The same again."),
        ("What have you seen?", r"The *size* of the slopes cancels out completely. What's left is the sign, and whether the slope is large or small *compared with its own past*.")],
        "With AdaGrad, α is no longer a factor for the slope. It's about the length of the step itself. So the usual values are different: 0.01 is a typical start."),
    quick("u-qc-adagrad", "A weight has had the slopes 6 and 8 so far. Now AdaGrad's $s$ is 100. The third slope is 0. How long is the step, divided by the rate?", "0", r"The step is $\frac{g}{\sqrt s}$, and $g = 0$. AdaGrad has no memory of the direction, only of the size."),
    compare("u-table-rare", "Two words, both worth exactly 1. One is in every second text, and the other in one of 200 (after 3,000 texts)", ["Optimizer", "The frequent word", "The rare word"], RARE),
    worked("u-we-rare", "Where AdaGrad is unbeatable", [
        ("The rare word", r"It appears about 15 times in 3,000 texts. In all the other steps, its slope is exactly 0."),
        ("SGD", r"Rate $0.01$: after 15 small corrections, it's still close to 0. Rate $0.1$: better, but still not there, and the frequent word is now jumping around."),
        ("AdaGrad", r"The rare word's $s$ hardly grows. So its rate stays large, and each of the 15 chances is used."),
        ("Where does this happen?", r"Everywhere with many rare things: words, products, users, cities. So in advertisements, search, and recommendations."),
        ("Sparse", r"Slopes that are mostly exactly 0 are called *sparse*. This is what AdaGrad was invented for.")],
        "Whoever speaks rarely is listened to more carefully."),
    callout("u-stall", "warning", "AdaGrad gets tired", r"""
$s$ can only grow. If the slopes stay about the same size, $s$ after $t$ steps is about $t g^2$, so the step is $\frac{\alpha}{\sqrt t}$. After 10,000 steps, it's only a hundredth of what it was at the beginning.

For a simple valley, that's good: the rate falls by itself. But a deep network first wanders over hills, and *then* finds a valley. By then, AdaGrad has used up its strength. And one single huge slope at the start makes a weight slow *for ever*."""),
    viz("u-viz-stall", "How long is one step, if the slopes stay the same?", "function-plot", {
        "x": {"min": 1, "max": 200, "label": "step"}, "y": {"min": 0, "max": 3.5, "label": "length of the step, divided by the rate"},
        "params": [{"name": "r", "min": 0.5, "max": 0.99, "step": 0.01, "value": 0.9, "label": "RMSProp: how much is remembered (ρ)"}],
        "functions": [{"expr": "1/sqrt(x)", "label": "AdaGrad", "color": ORANGE}, {"expr": "1/sqrt(1-r^x)", "label": "RMSProp", "color": PURPLE}],
        "instructions": "AdaGrad gets slower and slower. RMSProp settles at 1, so at exactly the rate. But look at its beginning: the first steps are too long! With 0.99, the very first one is 10 times too long. Remember this. Adam repairs it in C2.3."}),
    callout("u-rmsprop", "definition", "Part 4: RMSProp, and forget what was long ago", r"""
The cure is one you already know: a *sliding mean* instead of a sum.

$$s \leftarrow \rho s + (1 - \rho) g^2, \qquad w \leftarrow w - \frac{\alpha}{\sqrt s + \varepsilon}\, g$$

$\sqrt s$ is now the typical size of the last slopes: the *root of the mean square*, RMS. Hence the name. Geoffrey Hinton showed it in an online course in 2012. There's no paper about it to this day.

- $\rho = 0.9$ remembers about the last 10 steps, $0.99$ about the last 100. (PyTorch calls it `alpha`, with $0.99$ as the default.)
- A usual rate is $0.001$.

**What the step means now:** if a weight always gets about the same slope, then $\frac{g}{\sqrt s} \approx \pm 1$. So each step is about as long as the rate, *however large the slope is*."""),
    worked("u-we-rms", "RMSProp, by hand", [
        ("The start", r"$\rho = 0.9$, $s = 0$. The slopes: $4$, then $3$."),
        ("Step 1", r"$s = 0.9 \cdot 0 + 0.1 \cdot 16 = 1.6$. Step: $\alpha \cdot \frac{4}{\sqrt{1.6}} = 3.16\,\alpha$."),
        ("Why so long?", r"$s$ starts at 0, and has only taken in a tenth of the first slope. So it's far too small, and the step is too long, by the factor $\frac{1}{\sqrt{0.1}} = 3.16$."),
        ("Step 2", r"$s = 0.9 \cdot 1.6 + 0.1 \cdot 9 = 2.34$. Step: $\alpha \cdot \frac{3}{1.53} = 1.96\,\alpha$."),
        ("After many steps with the slope 3", r"$s \to 9$. Step: $\alpha \cdot \frac33 = \alpha$."),
        ("With the slopes 400 and 300", r"$s$ would be 10,000 times as large, its root 100 times, and the steps *exactly the same*.")],
        "If you multiply the loss by 1,000, nothing at all changes for RMSProp. SGD would explode."),
    fill("u-fill", "Your turn: RMSProp with ρ = 0.5", [
        r"$s = 0$, and the slope is $2$.", (r"$s = 0.5 \cdot 0 + 0.5 \cdot 4 = \;?$", "2"), (r"The next slope is $4$: $s = 0.5 \cdot 2 + 0.5 \cdot 16 = \;?$", "9"), (r"Length of this step, divided by the rate: $\frac{4}{\sqrt 9} = \;?$ (2 decimals)", "1.33")],
        "Larger than 1, because this slope is larger than usual. A slope that's smaller than usual would give a step that's shorter than the rate."),
    viz("u-viz-race", "A narrow valley: three ways down", "optimizer-race", {
        "expr": "x^2 + 25*y^2", "range": {"x": [-5, 5], "y": [-2, 2]}, "start": [4.5, 1],
        "optimizers": [{"type": "gd", "lr": 0.038, "label": "SGD"}, {"type": "momentum", "lr": 0.02, "beta": 0.8, "label": "Momentum"}, {"type": "adam", "lr": 0.1, "beta1": 0, "beta2": 0.9, "label": "RMSProp"}],
        "steps": 80, "editable": ["lr"], "instructions": "SGD bounces between the steep walls. Momentum swings through the valley. RMSProp goes down both directions at the same speed at first, so diagonally, as if the valley were round. Look at its end: it trembles around the minimum. Why does it do this?"}),
    worked("u-we-break", "A trap: RMSProp and things that are rare", [
        ("A rare word", r"It had the slope $1$ for a while, so $s = 1$. Then it doesn't appear for 50 steps. $\rho = 0.9$."),
        ("What happens to s?", r"In each step, $s \leftarrow 0.9\,s + 0.1 \cdot 0$. After 50 steps: $0.9^{50} = 0.005$."),
        ("Now it's back", r"Slope $1$ again. $s = 0.9 \cdot 0.005 + 0.1 = 0.105$. Step: $\alpha \cdot \frac{1}{0.32} = 3.1\,\alpha$."),
        ("Three times too long", r"Just because the word had been away. The memory has mistaken *\"wasn't there\"* for *\"has become small\"*."),
        ("With AdaGrad", r"$s$ would still be $1$ or more, and the step at most $0.7\,\alpha$."),
        ("The way out", r"Only update $s$ for the weights that really had a slope in this batch. PyTorch's `SparseAdam` does this for tables of words.")],
        "A method that forgets also forgets what it should have remembered."),
    worked("u-we-ratio", "Is the step healthy? The ratio of step to weight", [
        ("The question", r"Whether a rate is right depends on how large the *weights* are. So compare the step with the weight."),
        ("Measure", r"For each layer: typical size of the step, divided by the typical size of the weights."),
        ("A rule of thumb", r"About $\frac{1}{1000}$ is healthy. At $\frac{1}{10}$, the layer forgets in ten steps everything that it knew. At $\frac{1}{100{,}000}$, it stands still."),
        ("Example: RMSProp", r"64 inputs, He start: the weights are around $0.18$. With the rate $0.001$, a step is about $0.001$. Ratio: $\frac{1}{180}$. Brisk, but fine at the beginning."),
        ("Example: a wide layer", r"10,000 inputs: the weights are around $0.014$. The same rate $0.001$ gives $\frac{1}{14}$. Far too much! So wide layers need a smaller rate with adaptive methods."),
        ("And with SGD?", r"There, the step depends on the slope. So you have to measure it. You can't see it from the rate.")],
        "One line of code per layer, printed every 100 steps, tells you more about your learning rate than the loss curve does."),
    callout("u-tremble", "key-idea", "Why it never comes to rest", r"""
SGD brakes by itself: near the minimum, the slopes get small, and so do the steps. RMSProp *divides* by the size of the slope. So it takes steps of about the length $\alpha$ even close to the minimum, and jumps back and forth around it.

That's why adaptive methods *need* a falling learning rate (C2.4) even more than SGD does.

And $\varepsilon$ has a second job here. If the slopes are much smaller than $\varepsilon$, the step gets short again. Then RMSProp behaves like SGD with the rate $\frac{\alpha}{\varepsilon}$. Some people use a large $\varepsilon$ such as $0.001$ on purpose, to calm it down."""),
    pitfall("u-pitfall-rate", "With SGD, I used the rate 0.1. Now I'm switching to RMSProp, and leave everything else as it is.", r"This usually goes wrong. With SGD, $0.1$ is a factor for the slope. With RMSProp, it's the *length of the step*: each weight changes by about $0.1$ in each step, and most weights are only about that large themselves! Start with $0.001$, and then try $0.0003$ and $0.003$."),
    compare("u-table-race", "Part 5: A race on real digits. For each optimizer, the best of several rates (mean of 3 runs)", ["Optimizer", "Best rate", "2 layers, good start: loss", "Best rate ", "10 layers, bad start: loss", "Right"], RACE),
    worked("u-we-race", "What the race shows", [
        ("The easy network", r"All four arrive at about the same place. If the start is good, the inputs are standardised, and the rate has been tuned, the optimizer hardly matters!"),
        ("The difficult network", r"Ten layers with PyTorch's default start. You know from C2.1 that the slopes are around $10^{-6}$ there. SGD and momentum don't leave the place, whatever the rate."),
        ("AdaGrad and RMSProp", r"They divide by the size of the slope. Whether it's $10^{-6}$ or $1$ doesn't matter to them. So they get going."),
        ("But not as well as with a good start", r"With He initialization, a plain SGD reached 97% in the same network in C2.1. The optimizer makes up for a mistake. It doesn't undo it."),
        ("What follows from this?", r"Adaptive methods forgive a lot. That's their real strength: less tuning, and not a better result.")],
        "First repair the start and the inputs. Then choose the optimizer. In the wrong order, the optimizer hides the mistake."),
    compare("u-table-rates", "How sensitive is the learning rate? Right on new digits after 5 epochs", ["Rate", "0.0001", "0.001", "0.01", "0.1", "1"], RATES),
    counter("u-counter", "Adaptive doesn't mean automatic",
            "An adaptive optimizer finds its learning rate by itself, so I don't have to tune it any more.",
            "It finds the RATIO between the weights by itself. The common factor in front is still yours, and in the table above, RMSProp is at least as sensitive to it as momentum: a factor of 10 too much, and the result gets clearly worse. What you gain is something else: the same 0.001 works as a start for very different networks. With SGD, the right rate may be 0.5 in one network and 0.0005 in the next."),
    compare("u-table-choose", "Which one when?", ["Situation", "A good first choice", "Why"], [
        ["Image networks, a lot of time for tuning", "SGD with momentum (Nesterov)", "Often a slightly better result at the end"],
        ["Many rare things (words, products)", "AdaGrad, or Adam for sparse slopes", "Rare weights get large steps"],
        ["Recurrent networks, reinforcement learning", "RMSProp or Adam", "The size of the slopes changes all the time"],
        ["Language models, and when in doubt", "AdamW (C2.3)", "RMSProp plus momentum, with a repaired beginning"]]),
    callout("u-pytorch", "note", "The same thing in PyTorch", r"""
- `torch.optim.SGD(params, lr=0.05, momentum=0.9, nesterov=True)`
- `torch.optim.Adagrad(params, lr=0.01)`
- `torch.optim.RMSprop(params, lr=0.001, alpha=0.99, eps=1e-08, momentum=0)`

Notice `momentum` in RMSProp: you may use both at once. First, the slope is divided by $\sqrt s$, and then the result goes into a velocity. In this way, people trained many networks before Adam came along.

And the **order** with gradient clipping (A6.2): first `backward()`, then clip, then `step()`. With RMSProp, clipping has less effect than with SGD, because the size is divided out anyway. But it still protects $s$ from a single huge slope."""),
    callout("u-memory", "note", "What it costs", r"""
Momentum remembers one number per weight, RMSProp as well. Both together (Adam): two. In a network with 7 billion weights and `float32`, each of these costs 28 GB. So for very large networks, the optimizer needs *more memory than the network itself*. That's why there are variants that save: Adafactor, for example, only remembers one number per row and per column of a matrix."""),
    deeper("u-deeper", "Where do the roots come from?", r"""
**A rough Newton's method.** Newton divides the slope by the curvature (A6.2, A4.5). With a million weights, the Hessian is impossible, and even its diagonal is expensive. The mean of the squared slopes is a cheap hint: for the log-likelihood, the *expected* squared slope is the diagonal of the Fisher information, and close to the optimum, this is the expected curvature. By this logic, you'd divide by $s$ and not by $\sqrt s$.

**Why the root, then?** With $s$, the units wouldn't fit: if you double the loss, the steps would be *halved*. With the root, they stay the same. In addition, the root is careful: it underestimates the differences between the directions, which is safer with noisy slopes. In theory, AdaGrad comes from a different consideration: it minimises an upper bound for the total loss compared with the best fixed answer (*regret*), and there, the root comes out by itself.

**Whole matrices.** AdaGrad was originally meant with a complete matrix: $G^{-1/2}\mathbf g$ with $G = \sum \mathbf g \mathbf g^\top$. This also takes into account that directions belong together. Newer methods such as Shampoo, SOAP and Muon do this layer by layer, with smaller matrices, and are used for training some large language models.

**The sign alone.** If you take the thought to its end, only the sign of the slope is left: *signSGD*, and its successor Lion. They need hardly any memory."""),
    summary(["Noise or size? Momentum averages against the noise. AdaGrad and RMSProp give each weight its own rate.", "AdaGrad adds up all the squared slopes: excellent for rare things, but it gets slower and slower.", "RMSProp uses a sliding mean, so it forgets. The step is about as long as the rate, however large the slope is.",
             "So the usual rates are different: 0.001 for RMSProp, and not 0.1.", "Adaptive methods tremble at the end. They need a falling rate.", "They forgive a bad start, but they don't replace a good one."],
            [r"v \leftarrow \beta v + g", r"s \leftarrow \rho s + (1 - \rho) g^2", r"w \leftarrow w - \frac{\alpha}{\sqrt s + \varepsilon}\, g"]),
]

REINFORCE = ([
    trace_block("r-trace", "RMSProp, two steps", TRACE, ["Rate 0.1, and half of the old value is kept.", "The weight, and its memory.", "The first slope.", "0.5 · 0 + 0.5 · 16", "0.1 · 4 / root of 8: longer than the rate.", "Down the slope.", "The second slope is only half as large.", "0.5 · 8 + 0.5 · 4", "0.1 · 2 / root of 6: shorter than the rate.", "The new weight."], [(3, "s"), (7, "s"), (9, "w")]),
    runnable("r-code-race", "A valley that's 1,000 times as steep in one direction", CODE_RACE),
    runnable("r-code-scale", "Multiply the loss by 1,000: who notices?", CODE_SCALE),
    runnable("r-code-work", "The way you'd do it at work: look at the slopes first, then choose", CODE_WORK, ("numpy", "scikit-learn")),
    spot("Find the flaw", [r"RMSProp keeps a sliding mean of the squared slopes, $s$.", r"The step is $\frac{\alpha}{\sqrt s + \varepsilon}\,g$.", r"So a weight with large slopes takes longer steps than a weight with small ones.", r"That's why it needs a falling learning rate at the end."], 2,
         r"It's exactly the other way round: the size cancels out. A weight whose slopes are always around 100 and one whose slopes are always around 0.01 both take steps of about the length $\alpha$. That's the whole point of the method. The last line is right, but for this very reason: even close to the minimum, the steps don't get shorter by themselves."),
    matching("Which method is it?", [("v ← βv + g", "Momentum"), ("The slope is measured where the velocity will carry you", "Nesterov"), ("s ← s + g²", "AdaGrad"), ("s ← ρs + (1 − ρ)g²", "RMSProp"), ("The step is the rate times the slope", "SGD")],
             "Momentum collects slopes, with their sign. AdaGrad and RMSProp collect squares, so only the size."),
    cards([("Which two problems can a slope have?", "Noise (it changes from batch to batch), and the wrong size (different for each weight)."), ("What does momentum with β = 0.9 do to a constant slope?", "It makes the steps 10 times as long: 1 / (1 − β)."), ("Why does AdaGrad get tired?", "The sum of the squares only grows, so the steps shrink like 1 / root of t."),
           ("What's RMSProp's answer to this?", "A sliding mean. Old slopes are forgotten."), ("How long is a typical RMSProp step?", "About as long as the learning rate."), ("What's a good first rate for RMSProp?", "0.001"), ("What's ε for?", "So that you never divide by 0. A larger ε calms the method down.")]),
    explain("In 3–5 sentences, explain to a friend why RMSProp can train a network whose slopes are a millionth of the usual size, although plain gradient descent can't.", "In plain gradient descent, a step is the rate times the slope. If the slopes are a millionth of the usual size, the steps are, too, and the weights practically don't move. RMSProp keeps a sliding mean of the squared slopes for each weight, and divides by its root. So the size of the slope cancels out, and only its sign and its size compared with the recent past are left. Each step is about as long as the learning rate, whether the slopes are tiny or huge. This helps the network get going, but it doesn't replace a good start.",
            ["In SGD, the step is proportional to the slope", "RMSProp divides by the root of the mean squared slope", "So the size cancels out, and steps are about as long as the rate", "This is done for each weight separately"]),
], practices([
    ("calculator", r"One weight gets the slopes $3, \; 4, \; 0, \; 12$, one after the other. The rate is $0.1$, and $\varepsilon = 0$. (a) Calculate the four steps of AdaGrad. (b) And the four values of $s$ for RMSProp with $\rho = 0.5$, and the last step. (c) All the slopes are now 10 times as large. What changes? (d) The fourth slope is an outlier. Which of the two methods remembers it for longer?",
     r"""**(a)** $s$: $9, \; 25, \; 25, \; 169$. Steps: $0.1 \cdot \frac33 = 0.1$. $\; 0.1 \cdot \frac45 = 0.08$. $\; 0$. $\; 0.1 \cdot \frac{12}{13} = 0.092$.

**(b)** $s$: $4.5$, $\; 2.25 + 8 = 10.25$, $\; 5.125$, $\; 2.5625 + 72 = 74.56$. Last step: $0.1 \cdot \frac{12}{8.635} = 0.139$.

Longer than the rate: the slope is much larger than usual, and $s$ has only half adapted to it.

**(c)** Nothing at all. $s$ gets 100 times as large, its root 10 times, the slope 10 times. (With $\varepsilon = 0$ exactly, and otherwise practically.)

**(d)** AdaGrad, for ever: $s$ will never fall below $169$ again. All the later steps of this weight will be smaller because of this one outlier. For RMSProp, half of it is gone after one step, and after ten steps it's less than a thousandth."""),
    ("help", "A team trains a network with 12 layers. With SGD, nothing happens, at any rate. They switch to RMSProp, and it learns: 88% right. The head of the team writes in the report: *\"RMSProp is the better optimizer for our problem.\"* What do you want to know before you sign this? Which two experiments would you propose?",
     r"""**What the observation really shows:** that SGD's slopes are far too small. RMSProp doesn't care about the size of the slopes. So *something in the network makes the slopes tiny*, and that's a fault, not a property of the problem.

**What I'd want to see:** the typical size of the slopes *per layer* at the beginning, and the spread of the signal per layer (C2.1). I'd bet on PyTorch's default start: with 12 ReLU layers, $0.41^{12} \approx 0.00002$ of the signal is left.

**Experiment 1:** He initialization, inputs standardised, and then SGD with momentum and three rates. If this suddenly learns as well, the sentence in the report is wrong. It should say: *\"Our start was wrong.\"*

**Experiment 2:** He initialization *and* RMSProp with three rates. Perhaps this gives 95% instead of 88%. Then the team has been giving away 7 percentage points all along, without noticing it, because the optimizer hid the mistake.

**How to compare fairly:** the same number of tried rates for each optimizer, three seeds each, and the decision on the validation data.

**What I'd sign:** *\"With our original start, only an adaptive optimizer got the network going. With a corrected start, the two are equally good / RMSProp is better by x ± y.\"* That's less catchy, and it's true."""),
    ("help", "A colleague copies the settings from a famous paper: *momentum 0.9, learning rate 0.1*. In the paper, the formula is $v \\leftarrow 0.9v + 0.1g$. He uses PyTorch's `SGD(lr=0.1, momentum=0.9)`. His loss explodes after a few steps. What's happened? What should he set, and how could he have noticed this beforehand?",
     r"""**What's happened:** there are two ways of writing momentum.

- Paper: $v \leftarrow 0.9v + 0.1g$. That's a real *mean*. With a constant slope, $v = g$, so the step is $0.1\,g$.
- PyTorch: $v \leftarrow 0.9v + g$. That's a *sum*. With a constant slope, $v = 10g$, so the step is $0.1 \cdot 10g = 1 \cdot g$.

So he trains with a rate that's in effect **10 times** as large as in the paper.

**What he should set:** `lr=0.01`. (Or `dampening=0.9`: PyTorch then multiplies the new slope by $1 - 0.9$. But hardly anybody uses this, and it confuses everybody who reads the code.)

**How he could have noticed:** with a tiny test. One weight, the constant slope 1, 50 steps. By how much does the weight change per step at the end? By $0.1$ or by $1$? That takes two minutes, and it's worth it for *every* setting that you copy from somewhere.

**The same trap in other places:** weight decay (with or without the factor $\frac12$, multiplied by the rate or not), the meaning of `alpha` in RMSProp, the number of steps or epochs in a schedule, the *mean* or the *sum* of the loss over the batch. A number without its formula is only half a piece of information."""),
    ("help", "**An open problem. There's no recipe this time.** A shop recommends products. The model has a table with 200,000 products, 32 numbers each, and behind it a small network with three layers. 1% of the products make up 80% of the sales. 30% of the products were sold fewer than five times. Plan the optimizer: the same for the table and for the network? What happens to the rare products with SGD, with RMSProp, with AdaGrad? What could go wrong with your solution, and how would you measure whether it's good for the *rare* products?",
     r"""There isn't only one right answer. A good one contains these thoughts:

**1. Two worlds.** In the network, every weight gets a slope in every step. In the table, a batch with 256 sales touches at most 256 of the 200,000 rows. All the others have the slope 0. So: two groups with different settings, perhaps even two optimizers.

**2. What happens to a product with 4 sales?**
- *SGD:* four small corrections. Its row stays practically at the random start, and its recommendations are noise.
- *RMSProp:* dangerous! While the product isn't sold, its slopes are 0, and $s$ sinks towards 0. If it's then sold again, $\frac{g}{\sqrt s}$ becomes huge: one single sale throws the row far away. (A way out: only update $s$ for the rows that appear in the batch.)
- *AdaGrad:* $s$ remembers only the few slopes that there were. The steps are large at first, then smaller. Exactly what's wanted. So AdaGrad for the table.

**3. But large steps with little data mean: learned by heart.** Four sales can't determine 32 numbers. The large rate makes the rare rows *louder*, and not wiser. So something has to hold them back: weight decay only on the rows that are used, or better, a start that makes sense.

**4. The best help for rare products doesn't come from the optimizer at all.** Give the network something that it can share: category, price, brand, text of the description. Then a new tea starts as *"a green tea of the middle price range"* and not as a random number. I'd do this before I spent one day on the optimizer.

**5. For the network:** AdamW or RMSProp with $0.001$, and a falling rate.

**6. Measure separately.** The overall accuracy is made by the 1% of bestsellers, and won't show anything. So: group the products by the number of their sales (0–5, 6–50, 51–500, more), and give the quality for each group. Compare each with the simplest rule, for example *"the most popular one in the same category"*. I'd expect that for the lowest group, hardly any model beats this rule at the beginning.

**7. Test over time:** train until June, test in July. And check whether rare products are now recommended *too often*: if a single sale makes a row loud, you'll see strange things on the front page.

If you've noticed that RMSProp forgets during the long breaks, you've really understood the formula. If you thought of the category, you've understood the problem."""),
]))
_s = [4.5, 10.25, 5.125, 74.5625]
assert near(0.1 * 12 / 74.5625 ** 0.5, 0.139, 0.0005) and near(0.1 * 12 / 13, 0.0923, 0.0001) and near(0.408 ** 12, 0.00002, 0.000003)

PRACTICE = (maths([
    (r"Momentum (PyTorch's form) with $\beta = 0.8$, and the slope is always 1. Which value does $v$ approach?", "5", 0.001, r"$\frac{1}{1 - 0.8}$"),
    (r"AdaGrad: the slopes so far were $5$ and $12$, and $12$ was the last one. How long was the last step, divided by the rate? (2 decimals)", "0.92", 0.006, r"$\frac{12}{\sqrt{25 + 144}}$"),
    (r"RMSProp with $\rho = 0.9$: $s = 4$, and the new slope is $4$. What's the new $s$?", "5.2", 0.001, r"$0.9 \cdot 4 + 0.1 \cdot 16$"),
    (r"RMSProp, after very many steps with the constant slope $-50$. The rate is $0.001$. By how much does the weight change per step?", "0.001", 0.00001, r"$-\alpha\frac{-50}{50}$"),
    (r"RMSProp with $\rho = 0.99$ and $s = 0$. By which factor is the very first step longer than the rate?", "10", 0.01, r"$\frac{1}{\sqrt{1 - 0.99}}$"),
    (r"AdaGrad with a constant slope. After 400 steps, what share of the first step is the length of a step?", "0.05", 0.0001, r"$\frac{1}{\sqrt{400}}$"),
    (r"Nesterov: $x = 2$, $v = 10$, $\alpha = 0.1$, $\beta = 0.5$. At which place is the slope measured?", "1.5", 0.001, r"$2 - 0.1 \cdot 0.5 \cdot 10$"),
    (r"A paper uses $v \leftarrow 0.95v + 0.05g$ with the rate $0.2$. Which rate do you set in PyTorch, with momentum $0.95$?", "0.01", 0.0001, r"$0.2 \cdot 0.05$"),
    (r"A network has 3 million weights (`float32`). How many megabytes does RMSProp need for its memory $s$?", "12", 0.001, r"One number with 4 bytes per weight."),
]), coding([
    ("Write `rmsprop(grads, rate, rho, eps=0)`: a list of slopes for one weight that starts at 0. Return the list of the places after each step, rounded to 4 decimals.",
     "def rmsprop(grads, rate, rho, eps=0):\n    # TODO\n    pass\n\nprint(rmsprop([4, 3], 0.1, 0.9))",
     "def rmsprop(grads, rate, rho, eps=0):\n    w, s, places = 0.0, 0.0, []\n    for g in grads:\n        s = rho * s + (1 - rho) * g * g\n        w -= rate * g / (s ** 0.5 + eps)\n        places.append(round(w, 4))\n    return places\n\nprint(rmsprop([4, 3], 0.1, 0.9))",
     "assert rmsprop([4, 3], 0.1, 0.9) is not None, 'nothing is returned yet'\nassert rmsprop([4, 3], 0.1, 0.9) == [-0.3162, -0.5123]\nassert rmsprop([4000, 3000], 0.1, 0.9) == [-0.3162, -0.5123], 'the size of the slopes must not matter'\nassert rmsprop([-1], 1, 0.75) == [2.0]\nassert rmsprop([1], 1, 0.75, 0.5) == [-1.0], 'eps is added to the root'",
     ["First the new `s`, and then the step with the NEW `s`.", "`s ** 0.5 + eps` stands below the line."]),
    ("Write `rare_update(w, s, rows, grads, rate)`: AdaGrad for a table, in which only some rows get a slope. `w` and `s` are lists of numbers (one per row), `rows` is the list of the rows that appear in the batch, and `grads` their slopes. Change `w` and `s` only there, and return both as new lists. A row may appear twice: then its slopes are added up *first*.",
     "def rare_update(w, s, rows, grads, rate):\n    # TODO\n    pass\n\nprint(rare_update([0.0, 0.0, 0.0], [0.0, 9.0, 0.0], [1, 2, 2], [4.0, 1.0, 2.0], 1.0))",
     "def rare_update(w, s, rows, grads, rate):\n    w, s, total = list(w), list(s), {}\n    for r, g in zip(rows, grads):\n        total[r] = total.get(r, 0.0) + g\n    for r, g in total.items():\n        s[r] += g * g\n        if s[r] > 0:\n            w[r] -= rate * g / s[r] ** 0.5\n    return w, s\n\nprint(rare_update([0.0, 0.0, 0.0], [0.0, 9.0, 0.0], [1, 2, 2], [4.0, 1.0, 2.0], 1.0))",
     "_w, _s = [0.0, 0.0, 0.0], [0.0, 9.0, 0.0]\n_r = rare_update(_w, _s, [1, 2, 2], [4.0, 1.0, 2.0], 1.0)\nassert _r is not None, 'nothing is returned yet'\nassert _r[1] == [0.0, 25.0, 9.0], 'row 2 appears twice: first add up, then square'\nassert all(abs(a - b) < 1e-9 for a, b in zip(_r[0], [0.0, -0.8, -1.0]))\nassert _w == [0.0, 0.0, 0.0] and _s == [0.0, 9.0, 0.0], 'the old lists must stay as they are'\nassert rare_update([1.0], [0.0], [0], [0.0], 1.0) == ([1.0], [0.0]), 'slope 0: no division by 0'",
     ["Collect the slopes per row in a dictionary first.", "Work with copies: `list(w)`."]),
    ("Write `calm(beta)`: by which factor does momentum reduce the swings of pure noise? The answer is $\\sqrt{\\frac{1 - \\beta}{1 + \\beta}}$. Then write `same_as_batches(beta)`: over how many independent batches would you have to average for the same effect? Return both rounded to 3 decimals.",
     "def calm(beta):\n    # TODO\n    pass\n\ndef same_as_batches(beta):\n    # TODO\n    pass\n\nprint(calm(0.9), same_as_batches(0.9))",
     "def calm(beta):\n    return round(((1 - beta) / (1 + beta)) ** 0.5, 3)\n\ndef same_as_batches(beta):\n    return round((1 + beta) / (1 - beta), 3)\n\nprint(calm(0.9), same_as_batches(0.9))",
     "assert calm(0.9) is not None and same_as_batches(0.9) is not None, 'nothing is returned yet'\nassert calm(0.9) == 0.229 and same_as_batches(0.9) == 19.0\nassert calm(0) == 1 and same_as_batches(0) == 1, 'without momentum, nothing changes'\nassert same_as_batches(0.99) == 199.0",
     ["Averaging over n batches reduces the swings by 1 / root of n (A5.9).", "So n is 1 divided by the square of the factor."]),
]), concepts([
    ("Your inputs are perfectly standardised, and there's only one layer. What does RMSProp bring you compared with SGD?", ["Hardly anything, because all directions are already of a similar size", "It's always much faster", "It can't work here", "A better minimum"], 0, "Adaptive rates solve the problem of different sizes. If it isn't there, there's nothing to solve."),
    ("Why does RMSProp take the square of the slope, and not the slope itself?", ["Because it's faster to calculate", "So that plus and minus don't cancel out: it's about the size, not about the direction", "So that the steps get longer", "Because of ε"], 1, "The mean of +5 and −5 would be 0, and then you'd divide by 0, although the slopes are large."),
    ("A weight hasn't had any slope for 1,000 steps (ρ = 0.9), and now it gets one again. What happens with RMSProp?", ["A very small step", "No step", "A step that's several times as long as the rate, because s has shrunk to practically 0", "An error message"], 2, "$s$ has been forgotten. The first step is $\\frac{1}{\\sqrt{1 - \\rho}}$ times as long as the rate, as at the very beginning."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which statements about RMSProp are true? Select all.", [0, 2, 3], "It remembers only the size (not the direction), and the learning rate still has to be chosen.", {"options": ["Each weight gets a rate of its own", "It remembers the direction of the last slopes", "If you double the loss, the steps stay the same", "It forgets old slopes, unlike AdaGrad", "It needs no learning rate any more"]}),
    ("numerical", "Numerical", r"AdaGrad. The slopes are $8$, then $6$. How long is the second step, divided by the rate?", "0.6", r"$\frac{6}{\sqrt{64 + 36}}$.", {"tolerance": 0.001}),
    ("true-false", "Theory", "Momentum solves the problem that the slopes in different layers have very different sizes.", 1, "False: momentum averages over time, but each weight still gets a step that's proportional to its slope.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", r"RMSProp: $\rho = 0.5$, $s = 0$. The slope is $6$. What's the new $s$?", "18", r"$0.5 \cdot 36$.", {"tolerance": 0.001}),
    ("mcq", "Practical", "You switch from SGD with the rate 0.1 to RMSProp. Which rate do you try first?", 2, "With RMSProp, the rate is about the length of a step. 0.1 would be enormous for most weights.", {"options": ["0.1, as before", "1", "0.001", "It doesn't need one"]}),
    ("numerical", "Numerical", r"By which factor are the steps longer with momentum $0.95$ (PyTorch's form), if the slope is always the same?", "20", r"$\frac{1}{1 - 0.95}$.", {"tolerance": 0.01}),
    ("debugging", "Coding", "This RMSProp gets slower and slower. What's wrong?", 1, "The squares are added up without forgetting anything. That's AdaGrad. It should be `s = rho * s + (1 - rho) * g * g`.", {"code": "s = 0\nfor g in slopes:\n    s = s + (1 - rho) * g * g\n    w = w - rate * g / (s ** 0.5 + eps)", "options": ["ε has to be larger", "The old s isn't multiplied by rho", "The root is missing", "The sign of the step"]}),
    ("interpretation", "Practical", "With RMSProp, the loss falls quickly to 0.05, and then swings between 0.04 and 0.12 for a long time. What do you do first?", 3, "It trembles around the minimum because the steps don't get shorter by themselves.", {"options": ["A larger network", "Switch off ρ", "Train for longer", "Let the learning rate fall"]}),
    ("ordering", "Practical", "A deep network doesn't learn. Bring the steps into a sensible order.", [1, 3, 0, 2], "First measure, then repair the cause, then tune, and only then compare optimizers.", {"items": ["Try three learning rates", "Look at signal and slopes per layer", "Compare different optimizers", "Repair inputs and starting weights"]}),
    ("interview", "Intuition", "An interviewer asks: *\"Explain the difference between momentum and RMSProp.\"* Write your answer, then tick the points you covered.",
     ["Momentum: an exponential moving average of the gradients, which smooths noise and speeds up consistent directions", "RMSProp: an exponential moving average of the squared gradients, which gives each parameter its own step size", "So step sizes no longer depend on the scale of the gradient, and the usual learning rates differ", "AdaGrad accumulates without forgetting: good for sparse features, but the steps shrink to 0", "Both can be combined, and that's Adam"], "A small example with numbers (slopes of 4 and 0.04) convinces more than any formula.", {}),
])

STARTER = '''import numpy as np


class SGD:
    def __init__(self, lr, beta=0.0, nesterov=False):
        self.lr, self.beta, self.nesterov, self.v = lr, beta, nesterov, None

    def step(self, params, grads):
        # params and grads are lists of arrays. Return a NEW list of arrays; don't change the old ones
        # TODO: at the first call, v is a list of zeros. Then v = beta * v + g
        # without nesterov, the step is lr * v.  With nesterov, it is lr * (g + beta * v)  (as PyTorch does it)
        pass


class AdaGrad:
    def __init__(self, lr, eps=1e-8):
        self.lr, self.eps, self.s = lr, eps, None

    def step(self, params, grads):
        # TODO: s = s + g^2, and the step is lr * g / (root of s + eps)
        pass


class RMSProp:
    def __init__(self, lr, rho=0.9, eps=1e-8):
        self.lr, self.rho, self.eps, self.s = lr, rho, eps, None

    def step(self, params, grads):
        # TODO: s = rho * s + (1 - rho) * g^2
        pass


def best_rate(make, rates, run):
    # make(rate) gives a fresh optimizer, run(optimizer) trains with it and returns the final loss.
    # TODO: return the pair (best rate, its loss). Runs that end with nan or inf don't count
    # If none is usable: (None, inf)
    pass


# ---- the demo ----
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
X = (X - X.mean()) / X.std()


def slopes(params, X, y):
    kept = [X]
    for i in range(0, len(params), 2):
        Z = kept[-1] @ params[i] + params[i + 1]
        kept.append(Z if i == len(params) - 2 else np.maximum(0, Z))
    P = np.exp(np.clip(kept[-1] - kept[-1].max(axis=1, keepdims=True), -500, 0))
    P /= P.sum(axis=1, keepdims=True)
    loss = -np.log(P[np.arange(len(y)), y] + 1e-12).mean()
    P[np.arange(len(y)), y] -= 1
    D, out = P / len(y), []
    for i in range(len(params) - 2, -1, -2):
        out[:0] = [kept[i // 2].T @ D, D.sum(axis=0)]
        D = (D @ params[i].T) * (kept[i // 2] > 0)
    return loss, out


def run_network(spread, steps=150):
    def run(optimizer):
        rng = np.random.default_rng(0)
        sizes = [64, 48, 48, 48, 48, 10]
        params = [p for a, b in zip(sizes, sizes[1:]) for p in (spread * rng.normal(size=(a, b)) / a ** 0.5, np.zeros(b))]
        for _ in range(steps):
            j = rng.integers(0, 1200, 64)
            with np.errstate(all="ignore"):
                loss, grads = slopes(params, X[j], y[j])
            if not np.isfinite(loss):
                return float("inf")
            params = optimizer.step(params, grads)
        return slopes(params, X[:1200], y[:1200])[0]
    return run


_p = [np.ones(2)]
if all(o.step(_p, _p) is not None for o in (SGD(0.1), AdaGrad(0.1), RMSProp(0.1))) and best_rate(SGD, [1], lambda o: 1.0) is not None:
    for title, spread in (("good start (He)", 2 ** 0.5), ("start far too small", 0.5)):
        print(title)
        for name, make, rates in (("SGD", SGD, (0.01, 0.1, 0.5)), ("Momentum", lambda r: SGD(r, 0.9), (0.01, 0.05, 0.2)),
                                  ("AdaGrad", AdaGrad, (0.003, 0.01, 0.03)), ("RMSProp", RMSProp, (0.0003, 0.001, 0.003))):
            rate, loss = best_rate(make, rates, run_network(spread))
            print(f"   {name:<9} best rate {rate}, loss {loss:.2f}")
'''
M1 = """import numpy as np
_p = [np.array([1.0, 2.0]), np.array([[3.0]])]
_g = [np.array([1.0, -1.0]), np.array([[2.0]])]
_o = SGD(0.1, beta=0.5)
_a = _o.step(_p, _g)
assert _a is not None, 'step returns nothing yet'
assert np.allclose(_a[0], [0.9, 2.1]) and np.allclose(_a[1], [[2.8]]), 'the first step is an ordinary one'
assert np.allclose(_p[0], [1.0, 2.0]), 'the old weights must stay as they are'
_b = _o.step(_a, _g)
assert np.allclose(_b[0], [0.75, 2.25]), 'second step: v = 0.5 * 1 + 1 = 1.5'
assert np.allclose(SGD(0.1).step(_b, _g)[0], [0.65, 2.35]), 'beta = 0: plain SGD'
_n = SGD(0.1, 0.5, nesterov=True)
_c = _n.step(_p, _g)
assert np.allclose(_c[0], [0.85, 2.15]), 'nesterov, first step: g + beta * v = 1.5'
assert np.allclose(_n.step(_c, _g)[0], [0.675, 2.325]), 'nesterov, second step: 1 + 0.5 * 1.5 = 1.75'"""
M2 = """import numpy as np
_o = AdaGrad(0.1, eps=0)
_p = _o.step([np.array([0.0, 0.0])], [np.array([4.0, 0.04])])
assert _p is not None, 'AdaGrad.step returns nothing yet'
assert np.allclose(_p[0], [-0.1, -0.1]), 'the first step is as long as the rate, for both'
assert np.allclose(_o.step(_p, [np.array([3.0, 0.03])])[0], [-0.16, -0.16]), 'second step: 0.1 * 3 / 5'
_o = RMSProp(0.1, rho=0.9, eps=0)
_p = _o.step([np.array([0.0, 0.0])], [np.array([4.0, -400.0])])
assert _p is not None, 'RMSProp.step returns nothing yet'
assert np.allclose(_p[0], [-0.316228, 0.316228]), 'first step: 0.1 * 4 / root of 1.6'
assert np.allclose(_o.step(_p, [np.array([3.0, -300.0])])[0], [-0.512344, 0.512344]), 'second step: 0.1 * 3 / root of 2.34'
assert np.all(np.isfinite(RMSProp(0.1).step([np.zeros(2)], [np.zeros(2)])[0])), 'slope 0 must not give nan: eps'"""
M3 = """import numpy as np
_seen = []
def _run(o):
    _seen.append(o)
    w = [np.array([1.0, 1.0])]
    with np.errstate(all='ignore'):
        for _ in range(300):
            w = o.step(w, [np.array([1.0, 100.0]) * w[0]])
        return float(np.array([0.5, 50.0]) @ w[0] ** 2)
_r = best_rate(SGD, [0.001, 0.015, 0.05], _run)
assert _r is not None, 'best_rate returns nothing yet'
assert _r[0] == 0.015, 'the smallest usable loss wins; 0.05 explodes and must not count'
assert len(_seen) == 3 and len({id(o) for o in _seen}) == 3, 'a fresh optimizer for each rate'
assert best_rate(SGD, [1, 2], lambda o: float('nan')) == (None, float('inf')), 'if none is usable: (None, inf)'
assert best_rate(SGD, [1, 2, 3], lambda o: {1: 5.0, 2: float('-inf'), 3: 4.0}[o.lr]) == (3, 4.0)
_m = best_rate(lambda r: SGD(r, 0.9), [0.001, 0.01, 0.03], _run)
assert _m[1] < _r[1], 'with momentum, this valley should go better'"""

write_chapter(MODULE, "td-optimizers-1", SLUG, "Momentum, AdaGrad and RMSProp", [
    ("optimizer", "The rule that turns slopes into steps, for example SGD, momentum, RMSProp or Adam."),
    ("adaptive learning rate", "Each weight gets a step size of its own, calculated from its previous slopes."),
    ("Nesterov momentum", "Momentum in which the slope is measured at the place where the velocity will carry you."),
    ("AdaGrad", "Divides the step by the root of the sum of all squared slopes so far. Good for rare features.", r"\frac{\alpha}{\sqrt{\sum g^2}}\, g"),
    ("RMSProp", "Divides the step by the root of a sliding mean of the squared slopes.", r"\frac{\alpha}{\sqrt s + \varepsilon}\, g"),
    ("sparse gradient", "A slope that is exactly 0 for most of the weights, because most features don't appear in a batch."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, """
**Your own collection of optimizers.** All of them get a list of weights and a list of slopes, and give back new weights. This way, you can exchange one for another without changing anything else. That's exactly how `torch.optim` is built.

1. `SGD`, with momentum and Nesterov.
2. `AdaGrad` and `RMSProp`: a rate for each weight.
3. `best_rate`: a fair race. Each optimizer gets its best rate, and runs that explode don't count.

Then read the output. With a good start, who wins, and by how much? And what happens to SGD when the start is far too small? Think about what you'd write in a report if you'd *only* seen the second race.""", STARTER, [
    ("The ball", "SGD with momentum, and with Nesterov's look ahead.", M1), ("A spoon for each jar", "AdaGrad and RMSProp, with a memory for each weight.", M2), ("A fair race", "The best rate for each optimizer, and no explosions.", M3)]))
