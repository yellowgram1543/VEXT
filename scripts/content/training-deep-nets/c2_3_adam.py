"""
Generates C2.3 "Adam and AdamW" (topics as in Goodfellow Ch. 8.5, plus decoupled weight decay, in our own words).

Run from the repo root (needs torch and scikit-learn for the measured tables):
    python3 scripts/content/training-deep-nets/c2_3_adam.py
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

MODULE, SLUG = "training-deep-nets", "03-adam-and-adamw"
data, few = lab.digits(), lab.digits(300)
pct = lambda v: f"{100 * v:.0f}%"

RACE = []
for name, opt, rates in (("Momentum 0.9", lab.MOMENTUM, (0.003, 0.01, 0.03, 0.1)), ("RMSProp", lab.RMSPROP, (0.0003, 0.001, 0.003, 0.01)), ("Adam", lab.ADAM, (0.0003, 0.001, 0.003, 0.01))):
    a = lab.race(lambda: lab.mlp(), opt, data, 5, rates)
    b = lab.race(lambda: lab.mlp(depth=10), opt, data, 10, rates)
    c = lab.race(lambda: lab.mlp(depth=10, start=None), opt, data, 10, rates)
    RACE.append([name, f"{a[1][-1]:.3f} ({a[0]:g})", f"{b[1][-1]:.3f} ({b[0]:g})", f"{c[1][-1]:.2f} ({c[0]:g})"])
print(*RACE, sep="\n")


class Uncorrected(torch.optim.Optimizer):
    def __init__(self, p, lr):
        super().__init__(p, dict(lr=lr))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                s = self.state[p]
                if not s:
                    s["m"], s["v"] = torch.zeros_like(p), torch.zeros_like(p)
                s["m"].mul_(0.9).add_(p.grad, alpha=0.1)
                s["v"].mul_(0.999).add_(p.grad ** 2, alpha=0.001)
                p -= group["lr"] * s["m"] / (s["v"].sqrt() + 1e-8)


START = [[name] + [f"{lab.race(lambda: lab.mlp(), opt, data, 5, (lr,))[1][k]:.2f}" for lr in (0.001, 0.01, 0.03) for k in (0, -1)] for name, opt in (("with correction", lab.ADAM), ("without", Uncorrected))]
print(*START, sep="\n")

DECAY = []
for wd in (0, 0.01, 0.1, 1.0):
    row = [f"{wd:g}"]
    for make in (lambda p: torch.optim.Adam(p, lr=0.001, weight_decay=wd), lambda p: torch.optim.AdamW(p, lr=0.001, weight_decay=wd)):
        acc, size = [], []
        for s in range(5):
            torch.manual_seed(s)
            net = lab.mlp(width=128)
            L, A = lab.run(net, make(net.parameters()), few, 60, seed=s)
            acc.append(A[-1])
            size.append(sum((p ** 2).sum().item() for p in net.parameters() if p.dim() == 2) ** 0.5)
        row += [f"{100 * np.mean(acc):.1f}%", f"{np.mean(size):.1f}"]
    DECAY.append(row)
print(*DECAY, sep="\n")

# by hand: slopes 2 then 1, rate 0.1
assert near(0.99999 ** 600, 0.994, 0.001) and near(0.999 ** 600, 0.549, 0.001) and near(0.1 / math.sqrt(0.05), 0.447, 0.001)
m1, v1 = 0.1 * 2, 0.001 * 4
m2, v2 = 0.9 * m1 + 0.1, 0.999 * v1 + 0.001
assert near(m2, 0.28) and near(v2, 0.004996, 1e-7) and near(m2 / 0.19, 1.4737, 0.0001) and near(v2 / (1 - 0.999 ** 2), 2.49925, 0.0001)
assert near(1.4737 / 2.49925 ** 0.5, 0.932, 0.001)
blow = [(1 - 0.9 ** t) / math.sqrt(1 - 0.999 ** t) for t in range(1, 400)]
assert near(blow[0], 3.162, 0.001) and near(max(blow), 6.57, 0.02) and blow.index(max(blow)) + 1 in range(11, 15), (max(blow), blow.index(max(blow)))
osc = [abs(v) for v in (0.1 / 1.9,)]
assert near(osc[0], 0.0526, 0.0001)

TRACE = """b1, b2, rate = 0.5, 0.75, 0.1
m, v, t = 0.0, 0.0, 0
g = 4.0
t = t + 1
m = b1 * m + (1 - b1) * g
v = b2 * v + (1 - b2) * g * g
m_hat = m / (1 - b1 ** t)
v_hat = v / (1 - b2 ** t)
step = rate * m_hat / v_hat ** 0.5"""

CODE_ADAM = """import numpy as np
def adam(slopes, rate=0.1, b1=0.9, b2=0.999, correct=True):
    w, m, v, out = 0.0, 0.0, 0.0, []
    for t, g in enumerate(slopes, 1):
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        mh, vh = (m / (1 - b1 ** t), v / (1 - b2 ** t)) if correct else (m, v)
        step = rate * mh / (vh ** 0.5 + 1e-8)
        w -= step
        out.append(round(step / rate, 2))
    return out

print('length of each step, divided by the rate')
print('always 5            ', adam([5] * 6))
print('the same, no correction', adam([5] * 6, correct=False))
print('5 and -5 in turn    ', adam([5, -5] * 3))
print('100 times smaller   ', adam([0.05] * 6))
print('one outlier: 1 1 50 1 1 1', adam([1, 1, 50, 1, 1, 1]))
rng = np.random.default_rng(0)
for noise in (0, 1, 3, 10):
    s = adam(1 + noise * rng.normal(size=3000))
    print(f'slope 1 with noise {noise:>2}: mean step {np.mean(s[500:]):.2f}')"""

CODE_DECAY = """import numpy as np
def train(kind, slope_size, lam=0.1, rate=0.01, steps=400):   # a weight whose slopes are pure noise: nobody needs it
    rng = np.random.default_rng(0)
    w, m, v = 1.0, 0.0, 0.0
    for t in range(1, steps + 1):
        g = slope_size * rng.normal()
        if kind == 'L2 in the slope': g = g + lam * w
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
        step = m / (1 - 0.9 ** t) / ((v / (1 - 0.999 ** t)) ** 0.5 + 1e-8)
        if kind == 'AdamW': w = w - rate * lam * w
        w = w - rate * step
    return w

print('a useless weight starts at 1. What is left of it after 400 steps?  (mean of its pull towards 0)')
for size in (0.01, 1, 100):
    row = []
    for kind in ('no decay', 'L2 in the slope', 'AdamW'):
        row.append(train(kind, size))
    print(f'slopes around {size:<5} L2 pulled it by {row[1] - row[0]:+.2f}   AdamW pulled it by {row[2] - row[0]:+.2f}')
print('what we wanted: 1 - 0.999 ** 400 =', round(1 - 0.999 ** 400, 2))"""

CODE_WORK = """import numpy as np
from sklearn.datasets import load_digits
X, y = load_digits(return_X_y=True)
X = (X - X.mean()) / X.std()
rng = np.random.default_rng(0)
params = [p for a, b in ((64, 64), (64, 64), (64, 10)) for p in ((2 / a) ** 0.5 * rng.normal(size=(a, b)), np.zeros(b))]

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
        out[:0] = [kept[i // 2].T @ D, D.sum(axis=0)]
        D = (D @ params[i].T) * (kept[i // 2] > 0)
    return loss, out

def adamw(params, state, grads, rate=0.001, b1=0.9, b2=0.999, decay=0.01):
    state['t'] += 1
    t, new = state['t'], []
    for i, (p, g) in enumerate(zip(params, grads)):
        state['m'][i] = b1 * state['m'][i] + (1 - b1) * g
        state['v'][i] = b2 * state['v'][i] + (1 - b2) * g * g
        if p.ndim == 2: p = p * (1 - rate * decay)            # only the weights, not the biases
        new.append(p - rate * state['m'][i] / (1 - b1 ** t) / (np.sqrt(state['v'][i] / (1 - b2 ** t)) + 1e-8))
    return new

state = {'t': 0, 'm': [np.zeros_like(p) for p in params], 'v': [np.zeros_like(p) for p in params]}
print('step   loss    step / weight, per layer')
for t in range(301):
    j = rng.integers(0, 1200, 64)
    loss, grads = slopes(params, X[j], y[j])
    old, params = params, adamw(params, state, grads)
    if t in (0, 30, 100, 300):
        ratio = [np.abs(b - a).mean() / np.abs(a).mean() for a, b in zip(old[::2], params[::2])]
        print(f'{t:>4}  {loss:.2f}   ' + '  '.join(f'{r:.4f}' for r in ratio))
scores = X[1200:]
for i in range(0, 6, 2): scores = scores @ params[i] + params[i + 1]; scores = scores if i == 4 else np.maximum(0, scores)
print(f'right on new digits: {(scores.argmax(axis=1) == y[1200:]).mean():.0%}')"""

UNDERSTAND = [
    story("Two Notebooks", r"""
Meena's sister runs a stall on the other side of the city. She does everything by feeling, and it's always good.

"How do you do it?" asks the niece.

"I don't do it by feeling." The sister pulls out two small notebooks from under the counter. "In the first one, I write down *in which direction* I've been correcting lately. More ginger, more ginger, more ginger: then I know that it isn't chance, and I take a good portion. More, less, more, less: then it's only the customers' moods, and I leave it alone."

"And the second one?"

"*How strongly* I've been correcting. With ginger, it's always spoonfuls. With saffron, it's always threads. So I know how large 'a little' is for each one."

The niece turns the pages back to the beginning. The first page of each notebook says in red: *Careful! There's hardly anything in here yet.*

"On the first day, the notebooks are nearly empty," says the sister. "If you believe them then, you'll make great mistakes." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
Open the source code of any large language model, and look for the optimizer. You'll nearly always find the same word: **AdamW**. In this chapter, you build it yourself, line by line, from things you already know. Five parts:

1. **Two notebooks:** momentum plus RMSProp.
2. **The red page:** why the beginning has to be corrected.
3. **What Adam's steps are like:** short with noise, long with agreement.
4. **Weight decay done right:** from Adam to AdamW.
5. **At work:** the settings, their traps, and what comes after Adam.

You need C2.2. A good place for a break is after part 3."""),
    callout("u-adam", "definition", "Part 1: Adam", r"""
**[[Adam]]** (Diederik Kingma and Jimmy Ba, 2014) keeps two sliding means for each weight:

$$m \leftarrow \beta_1 m + (1 - \beta_1)\, g \qquad \text{(the direction)}$$

$$v \leftarrow \beta_2 v + (1 - \beta_2)\, g^2 \qquad \text{(the size)}$$

Then the step, nearly as in RMSProp, but with $m$ instead of $g$:

$$w \leftarrow w - \alpha\, \frac{\hat m}{\sqrt{\hat v} + \varepsilon}$$

The little hats belong to part 2. The usual settings: $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\alpha = 0.001$, $\varepsilon = 10^{-8}$.

So the direction is the mean of about the last **10** steps, and the size that of about the last **1,000**. Why so different? The direction has to follow quickly when the valley turns. The size should be steady, because you divide by it, and a number below the line that wobbles makes the whole step wobble."""),
    callout("u-hat", "key-idea", "Part 2: The red page", r"""
Both notebooks start at 0. After the first step, $m = 0.1\,g$, although the best guess for the mean slope would be $g$. And $v = 0.001\,g^2$: a thousandth of what it should be.

The repair is simple. After $t$ steps, the weights of all the slopes in the mean only add up to $1 - \beta^t$, and not to 1. So divide by it:

$$\hat m = \frac{m}{1 - \beta_1^t}, \qquad \hat v = \frac{v}{1 - \beta_2^t}$$

This is called **[[bias correction]]**. After the first step, $\hat m = g$ and $\hat v = g^2$ exactly. After many steps, $\beta^t \approx 0$, and the correction disappears by itself."""),
    worked("u-we-adam", "Two steps of Adam, by hand", [
        ("The start", r"Slopes $2$, then $1$. Rate $0.1$. $m = v = 0$."),
        ("Step 1, the notebooks", r"$m = 0.1 \cdot 2 = 0.2$. $\; v = 0.001 \cdot 4 = 0.004$."),
        ("Step 1, corrected", r"$\hat m = \frac{0.2}{1 - 0.9} = 2$. $\; \hat v = \frac{0.004}{1 - 0.999} = 4$. Step: $0.1 \cdot \frac{2}{\sqrt4} = 0.1$."),
        ("The first step is always as long as the rate", r"Whatever the slope is, $\frac{g}{\sqrt{g^2}} = \pm 1$."),
        ("Step 2, the notebooks", r"$m = 0.9 \cdot 0.2 + 0.1 \cdot 1 = 0.28$. $\; v = 0.999 \cdot 0.004 + 0.001 \cdot 1 = 0.004996$."),
        ("Step 2, corrected", r"$1 - 0.9^2 = 0.19$, so $\hat m = 1.47$. $\; 1 - 0.999^2 = 0.002$, so $\hat v = 2.5$."),
        ("Step 2", r"$0.1 \cdot \frac{1.47}{1.58} = 0.093$. A little shorter: the slope has become smaller, and the two notebooks don't quite agree any more.")],
        "Six lines of calculation per weight, and that's all of Adam."),
    worked("u-we-nohat", "What happens without the hats?", [
        ("The first step", r"$\frac{m}{\sqrt v} = \frac{0.1\,g}{\sqrt{0.001}\,g} = \frac{0.1}{0.0316} = 3.16$. So three times as long as the rate."),
        ("It gets worse at first", r"$m$ fills up quickly (10 steps), and $v$ slowly (1,000 steps). After about 12 steps, the steps are **6.6 times** too long."),
        ("And then better", r"After 1,000 steps, it's still $1.26$ times, and then it fades away."),
        ("Is this bad?", r"These are exactly the first steps, in which the network is still at its random start, and the slopes are the largest. With a rate that's already at the upper limit, the run explodes."),
        ("Is it always bad?", r"No. If your rate was too small, longer first steps even help, as you'll see in the next table.")],
        "The correction isn't about beauty. It makes the rate mean the same thing in step 1 as in step 10,000."),
    compare("u-table-start", "Training loss with and without the correction (digits, mean of 3 runs)", ["Adam", "Rate 0.001: epoch 1", "epoch 5", "Rate 0.01: epoch 1", "epoch 5", "Rate 0.03: epoch 1", "epoch 5"], START),
    viz("u-viz-start", "How much too long are the steps without the correction?", "function-plot", {
        "x": {"min": 1, "max": 200, "label": "step"}, "y": {"min": 0, "max": 8, "label": "times the right length"},
        "params": [{"name": "a", "min": 0.5, "max": 0.99, "step": 0.01, "value": 0.9, "label": "β₁ (direction)"}, {"name": "b", "min": 0.9, "max": 0.999, "step": 0.001, "value": 0.999, "label": "β₂ (size)"}],
        "functions": [{"expr": "(1-a^x)/sqrt(1-b^x)", "label": "without correction", "color": ORANGE}, {"expr": "1", "label": "with correction", "color": PURPLE, "dashed": True}],
        "instructions": "The peak is at about step 12. Pull β₂ down to 0.95: the peak becomes smaller and disappears faster. This is one reason why many language models are trained with β₂ = 0.95 and not with 0.999."}),
    quick("u-qc-hat", "$\\beta_1 = 0.9$. After the first step, $m = 0.5$. What's $\\hat m$?", "5", r"$\frac{0.5}{1 - 0.9} = 5$: exactly the first slope."),
    callout("u-snr", "key-idea", "Part 3: What does the size of an Adam step tell you?", r"""
$\frac{\hat m}{\sqrt{\hat v}}$ is *mean* divided by *typical size*. Both are in the same unit, so it cancels out. What's left is a number between about $-1$ and $1$:

- **All the slopes agree:** mean and size are the same. The step is as long as the rate.
- **The slopes contradict each other:** the mean is close to 0, and the size isn't. The step is short.

So it's a kind of *certainty*. Adam takes long steps where the batches agree, and short ones where they argue. And **no step is much longer than the rate** (with the usual settings, never more than about 3 times). That's the quality that makes it so good-natured: one wild batch can't throw the network far away."""),
    worked("u-we-snr", "Agreement and quarrel", [
        ("Agreement", r"The slope is always $5$. $\hat m = 5$, $\sqrt{\hat v} = 5$. Step: $1 \cdot \alpha$."),
        ("Quarrel", r"$+5, -5, +5, -5$. $\sqrt{\hat v} = 5$ again. But $m$ only swings around 0, by about $\pm 5 \cdot \frac{0.1}{1.9} = \pm 0.26$. Step: about $0.05\,\alpha$."),
        ("RMSProp in the same situation", r"$\frac{\pm 5}{5}$: full steps, back and forth. It has no first notebook."),
        ("Much noise", r"The true slope is $1$, and the noise $10$. $\sqrt{\hat v} \approx 10$. On average, the step is about $\frac{1}{10}\alpha$: in the right direction, but careful."),
        ("An outlier", r"Late in the training, slopes around $1$, and suddenly $50$. $m$ jumps to $0.9 + 5 = 5.9$, and $\sqrt{\hat v}$ to $\sqrt{1 + 2.5} = 1.9$. Step: about $3\,\alpha$. SGD would take a step that's 50 times as long as usual.")],
        "You'll see these cases with numbers in the first program of the Reinforce stage."),
    worked("u-we-bound", "How long can a step be at most?", [
        ("The quiet case", r"For a long time, the slopes were practically 0. So $m = 0$ and $v = 0$. Now a slope $g$ comes. $t$ is large, so the corrections are gone."),
        ("The notebooks", r"$m = 0.1\,g$ and $v = 0.001\,g^2$."),
        ("The step", r"$\alpha \cdot \frac{0.1}{\sqrt{0.001}} = 3.16\,\alpha$."),
        ("In general", r"$\frac{1 - \beta_1}{\sqrt{1 - \beta_2}}$. It can't get much longer than this, however large $g$ is."),
        ("Where does this happen?", r"With rare words, or with weights behind a neuron that wakes up again after a long time. After that, $v$ remembers the slope for about 1,000 steps, and the steps become short."),
        ("With $\beta_2 = 0.95$", r"$\frac{0.1}{\sqrt{0.05}} = 0.45$. Here, a single surprise can't even cause a full step. One more reason for this setting in language models.")],
        "With SGD, the length of a step depends on the data. With Adam, you've decided it yourself, apart from a small factor. That's why it's so predictable."),
    viz("u-viz-race", "Around the corner: three optimizers in a bent valley", "optimizer-race", {
        "surface": "rosenbrock", "start": [-1.5, 2],
        "optimizers": [{"type": "gd", "lr": 0.001, "label": "SGD"}, {"type": "momentum", "lr": 0.0005, "beta": 0.9, "label": "Momentum"}, {"type": "adam", "lr": 0.05, "label": "Adam"}],
        "steps": 400, "editable": ["lr"], "instructions": "The valley has the shape of a banana, and its floor is nearly flat. The minimum is at (1, 1). Look at the loss curves: who gets down quickly, and who still creeps along the floor at the end? Then change the rate of Adam to 0.5 and to 0.005."}),
    callout("u-l2", "definition", "Part 4: Weight decay, and how Adam breaks it", r"""
Large weights are often a sign that the network is learning by heart. So you pull them gently towards 0 (B2.4). There are two ways to write this down:

**As part of the loss (L2):** loss $+ \frac\lambda2 w^2$. Then $\lambda w$ is added to the slope: $g \leftarrow g + \lambda w$.

**As part of the step (**[[decoupled weight decay]]**):** $w \leftarrow w - \alpha\lambda w$, independent of the slope.

With SGD, both are *exactly the same*: $w - \alpha(g + \lambda w) = w - \alpha g - \alpha\lambda w$.

**With Adam, they aren't.** If $\lambda w$ sits in the slope, it's also divided by $\sqrt{\hat v}$. So a weight with large slopes is hardly pulled at all, and one with small slopes very strongly. Nobody wanted that.

**[[AdamW]]** (Ilya Loshchilov and Frank Hutter, 2017) takes the decay out of the slope, and applies it separately:

$$w \leftarrow w - \alpha\lambda w - \alpha\frac{\hat m}{\sqrt{\hat v} + \varepsilon}$$"""),
    worked("u-we-l2", "The same weight decay, two weights", [
        ("The plan", r"Two weights, both $1$. $\alpha = 0.01$, $\lambda = 0.1$. Each should be pulled by $0.01 \cdot 0.1 \cdot 1 = 0.001$ per step."),
        ("The first one has large slopes", r"Around $10$, so $\sqrt{\hat v} \approx 10$. With L2, the pull is $0.01 \cdot \frac{0.1}{10} = 0.0001$. Ten times too little."),
        ("The second one has small slopes", r"Around $0.01$, and $\sqrt{\hat v}$ is then mostly made up of the $0.1$ of the decay itself. The pull is about $0.01 \cdot \frac{0.1}{0.1} = 0.01$. Ten times too much!"),
        ("AdamW", r"$0.001$ for both, as planned."),
        ("Why does this matter?", r"The weights with large slopes are the ones that the network is working on at the moment. Those, of all weights, are left alone by L2.")],
        "In PyTorch: Adam(weight_decay=...) is the L2 version, AdamW(weight_decay=...) the right one. One letter!"),
    compare("u-table-decay", "Weight decay with only 300 training pictures (60 epochs, rate 0.001, mean of 5 runs)", ["λ", "Adam + L2: right", "size of the weights", "AdamW: right", "size of the weights "], DECAY),
    worked("u-we-decay", "Read the table", [
        ("Without decay", "Both are the same method. Of course the numbers are the same."),
        ("Adam + L2", "With 0.1, the weights are already crushed, and the accuracy falls. With 1, the network has forgotten everything: pure guessing."),
        ("AdamW", "With 0.1, hardly anything happens. With 1, the weights are clearly smaller, and the accuracy is a little better than without."),
        ("So λ means something completely different!", "A λ that somebody has found for one of them is useless for the other one. Don't copy it without looking at the letter W."),
        ("Is the gain large?", "No, about one percentage point. That's honest: weight decay is one of several tools against learning by heart (C2.5), and rarely the strongest one.")],
        "The usual values for AdamW are between 0.01 and 0.1, and for small data sets even more. PyTorch's default is 0.01."),
    worked("u-we-lambda", "How strong is a λ really?", [
        ("One step", r"$\alpha = 0.001$, $\lambda = 0.01$. Each weight shrinks by the share $0.00001$. That sounds like nothing."),
        ("The whole training", r"60 epochs with 300 pictures and batches of 32: 600 steps. What's left: $0.99999^{600} = 99.4\%$. It really *is* nothing. Hence the second row of the table."),
        ("With λ = 1", r"$0.999^{600} = 55\%$. Now you can see it."),
        ("In a large training", r"100,000 steps with $\alpha = 0.0003$ and $\lambda = 0.1$: $(1 - 0.00003)^{100{,}000} = e^{-3} = 5\%$. A weight that nobody needs has practically disappeared at the end."),
        ("The rule", r"Calculate $\alpha \cdot \lambda \cdot \text{steps}$. Far below 1: no effect. Between 1 and 5: a healthy strength. So a short training needs a larger $\lambda$.")],
        "A λ without the rate and the number of steps means nothing. That's why copied values so often have no effect, or a devastating one."),
    fill("u-fill", "AdamW by hand: one step", [
        r"$w = 2$, the slope is $-3$, it's the very first step. $\alpha = 0.1$, $\lambda = 0.5$.", (r"The decay: $w \leftarrow 2 - 0.1 \cdot 0.5 \cdot 2 = \;?$", "1.9"), (r"$\hat m = -3$ and $\sqrt{\hat v} = \;?$", "3"), (r"The step: $-0.1 \cdot \frac{-3}{3} = \;?$", "0.1"), (r"The new weight: $\;?$", "2")],
        "The slope wants to go up, and the decay wants to go down. Here, they happen to cancel out exactly."),
    callout("u-who", "note", "Who gets weight decay?", r"""
Usually only the *matrices*: weights with two or more dimensions. Not the biases, and not the scales of normalization layers (C2.7). You built exactly these two groups in C3.2, or you'll build them there.

And the **product** counts: in each step, the weight shrinks by $\alpha\lambda$. If you halve the rate, you also halve the decay. With a schedule (C2.4), both fall together. That's usually what you want, but you should know it."""),
    compare("u-table-settings", "Part 5: The settings, and when you touch them", ["Setting", "Usual", "When to change it"], [
        ["rate α", "0.001 for small networks, 0.0003 as a careful start, 0.00001 to 0.0001 for fine-tuning", "Always. It's the most important one"],
        ["β₁", "0.9", "Hardly ever. Lower (0.5) for very unsteady training, such as GANs"],
        ["β₂", "0.999", "0.95 to 0.98 for transformers: it adapts faster if the slopes change their size"],
        ["ε", "1e-8", "1e-6 or larger with half precision (C3.6), or if single weights jump"],
        ["λ", "0.01 to 0.1", "More with little data. 0 for fine-tuning with a very small rate"]]),
    compare("u-table-race", "Training loss at the end, with the best rate in brackets (digits, mean of 3 runs)", ["Optimizer", "2 layers", "10 layers, He start", "10 layers, PyTorch's default start"], RACE),
    callout("u-honest", "warning", "Is Adam better, then?", r"""
Look at the table: on the easy network, all three are about equally good. With ten layers and only ten epochs, Adam is ahead, and with the bad start, momentum doesn't get going at all. What's true in general?

- **Adam gets going faster, with less tuning.** That's its strength, and the reason why it's the first choice.
- **SGD with momentum is often just as good or even a little better at the end** for image networks, if somebody has taken a lot of time for the rate and the schedule.
- **For transformers, Adam is clearly better.** The reason is still being investigated. Presumably, it has to do with slopes that differ greatly in size between the layers and with rare words.

If somebody claims that one optimizer is "the best", ask: *on which task, and how many rates were tried for the other one?*"""),
    worked("u-we-tune", "Tuning with little effort: a plan", [
        ("Fix everything except the rate", r"$\beta = (0.9, 0.999)$, $\lambda = 0.01$, clipping at 1, warmup and a falling rate (C2.4)."),
        ("A short range test", r"Three to five rates with a factor of 3 between them: $0.0001, \; 0.0003, \; 0.001, \; 0.003$. Each one with a tenth of the time, but with its own complete schedule."),
        ("Take the largest one that runs quietly", r"Not the one that's best by a hair. If $0.003$ wins narrowly and $0.01$ explodes, take $0.001$."),
        ("Look at step / weight", r"About $\frac{1}{1000}$ in the middle of the training? Then you're in the right region."),
        ("Only then λ", r"Only if the gap between training and validation is large. Values: $0.01, \; 0.1, \; 1$."),
        ("And β, ε?", r"Leave them, unless you have a concrete reason.")],
        "Five short runs, and not a hundred. Nine tenths of the gain are in the rate."),
    callout("u-pytorch", "note", "In PyTorch", r"""
`optimizer = torch.optim.AdamW(groups, lr=3e-4, betas=(0.9, 0.95), eps=1e-8)`

`groups` is the list with the two groups: weights with decay, and the others without (C3.2).

The order in each step: `loss.backward()`, then `clip_grad_norm_`, then `optimizer.step()`, then the schedule, then `zero_grad()`.

On a graphics card, `fused=True` makes the step itself faster. It calculates the same thing."""),
    worked("u-we-resume", "The trap when continuing", [
        ("The situation", r"The training is interrupted after 50,000 steps. You've saved the weights. You load them, create a new `AdamW`, and go on."),
        ("What's missing?", r"$m$, $v$ and $t$. Both notebooks are empty."),
        ("What happens?", r"$t = 1$ again. So the first step is *full length* for every single weight, also for those that had long come to rest: $\frac{\hat m}{\sqrt{\hat v}} = \pm 1$."),
        ("What you see", r"The loss jumps up, and needs hundreds of steps to get back. With a bit of bad luck, it doesn't get back at all."),
        ("The cure", r"Also save `optimizer.state_dict()`. And the step number of the schedule. (C3.5)")],
        "The memory of the optimizer is part of the training. It's twice as large as the network, and that's why people like to forget it."),
    callout("u-after", "note", "What comes after Adam?", r"""
- **Adafactor:** keeps only one number per row and column instead of the whole $v$. Saves a lot of memory.
- **Lion:** uses only the *sign* of $m$. Half the memory. It was found by a search program, and not by a person.
- **Muon:** treats each matrix as a whole, and makes the step nearly orthogonal (A3.5). It's been used for some large language models since 2025, usually together with AdamW for the rest.
- **Schedule-free AdamW:** replaces the falling rate by averaging the weights (A6.3).

All of them are interesting. But a new one should only replace AdamW for you if it wins in *your* task, with the *same* effort for tuning."""),
    counter("u-counter", "Adam can also be wrong",
            "Adam always finds the minimum if you give it enough time. After all, it's been proved.",
            "The proof in the original paper contained a mistake. In 2018, a very small example was found in which Adam runs in exactly the wrong direction: rare large slopes point to the left, and frequent small ones to the right. On average, left is right. But by the time a large slope is used, it has been divided by its own size, and so it counts no more than a small one. With a large β₂, this hardly ever plays a role in practice. But it shows what the price is: Adam follows the direction that MOST batches vote for, and not the one that counts the most."),
    deeper("u-deeper", "AMSGrad, the sign, and the warmup", r"""
**The counterexample.** Slopes $4, -1, -1, 4, -1, -1, \dots$. The mean is $+\frac23$, so $w$ should fall. But with $\beta_1 = 0$ and a small $\beta_2$, each slope is divided by its own size: $+1, -1, -1$. On average $-\frac13$, so $w$ rises. *AMSGrad* repairs this by using the largest $\hat v$ so far: then the large slope isn't forgotten. In practice, it rarely brings anything, which tells you that the counterexample is rare as well.

**Adam as a smoothed sign.** With a large batch, there's little noise, and then $\frac{\hat m}{\sqrt{\hat v}} \approx \pm 1$: Adam becomes a method that only uses the *sign*. With small batches, it's closer to SGD. This explains why the rate for Adam doesn't grow in proportion to the batch size. A rule of thumb is the *root*: 4 times the batch, 2 times the rate.

**Why warmup?** $\hat v$ is *unbiased* after the correction, but in the first steps, it's the mean of only a few numbers, and so it's very uncertain. If it happens to come out far too small, that weight takes a huge step. *RAdam* calculates when $\hat v$ can be trusted. A simple warmup of a few hundred steps (C2.4) has nearly the same effect.

**Where ε stands** makes a difference: $\sqrt{\hat v} + \varepsilon$ (PyTorch) and $\sqrt{\hat v + \varepsilon}$ (some other libraries) are different for small slopes. $\sqrt{10^{-8}} = 10^{-4}$! When comparing two programs, look here first."""),
    summary(["Adam keeps two sliding means per weight: of the slopes (direction) and of their squares (size).", "Both start at 0, so they're divided by 1 − βᵗ. Without this, the first steps would be up to 6.6 times too long.", "The step is about the rate times 'how much the batches agree', and hardly ever longer than the rate.",
             "AdamW applies weight decay separately from the slope. λ in Adam and in AdamW mean different things.", "A good start: AdamW, rate 0.001 or 0.0003, λ 0.01, then tune the rate.", "When you continue a training, you also need m, v and t."],
            [r"m \leftarrow \beta_1 m + (1 - \beta_1) g", r"v \leftarrow \beta_2 v + (1 - \beta_2) g^2", r"w \leftarrow w - \alpha\lambda w - \alpha\frac{\hat m}{\sqrt{\hat v} + \varepsilon}"]),
]

REINFORCE = ([
    trace_block("r-trace", "One step of Adam, line by line", TRACE, ["Easy numbers instead of 0.9 and 0.999.", "Both notebooks are empty.", "The first slope.", "Step number 1.", "Half of 4.", "A quarter of 16.", "Divided by 1 − 0.5: the slope itself.", "Divided by 1 − 0.75: its square.", "0.1 · 4 / 4. The first step is always the rate."], [(4, "m"), (6, "m_hat"), (8, "step")]),
    runnable("r-code-adam", "How long are Adam's steps?", CODE_ADAM),
    runnable("r-code-decay", "Weight decay: in the slope, or separately?", CODE_DECAY),
    runnable("r-code-work", "The way you'd do it at work: AdamW with a look at step / weight", CODE_WORK, ("numpy", "scikit-learn")),
    spot("Find the flaw", [r"Adam keeps $m$ (mean of the slopes) and $v$ (mean of their squares).", r"After $t$ steps, $m$ is divided by $1 - \beta_1^t$, and $v$ by $1 - \beta_2^t$.", r"Since $\beta_2^t$ gets smaller and smaller, the correction gets stronger and stronger during the training.", r"The step is $\alpha\frac{\hat m}{\sqrt{\hat v} + \varepsilon}$."], 2,
         r"It's the other way round. If $\beta_2^t \to 0$, then $1 - \beta_2^t \to 1$, and dividing by 1 changes nothing. The correction is strongest in the first step (division by 0.001), and fades away by itself."),
    matching("Which part of AdamW does this?", [("Calms the noise between the batches", "m, the first sliding mean"), ("Makes the steps equally long for large and small slopes", "v, the second sliding mean"), ("Prevents steps that are too long at the beginning", "dividing by 1 − βᵗ"), ("Pulls weights towards 0", "the term α λ w"), ("Prevents a division by 0", "ε")],
             "If you can assign these five, you can write AdamW from memory."),
    cards([("What's in the two notebooks?", "m: sliding mean of the slopes. v: sliding mean of their squares."), ("The usual settings?", "β₁ = 0.9, β₂ = 0.999, rate 0.001, ε = 1e-8."), ("How long is the very first step?", "Exactly as long as the rate, for every weight."), ("Adam or AdamW: what's the difference?", "In AdamW, the weight decay isn't divided by √v. It's applied separately."),
           ("When is an Adam step short?", "When the slopes contradict each other: the mean is small, the size isn't."), ("What do you have to save in order to continue?", "Weights, m, v, t, and the step of the schedule."), ("How much memory?", "Two additional numbers per weight.")]),
    explain("In 3–5 sentences, explain to a friend why `Adam(weight_decay=0.1)` and `AdamW(weight_decay=0.1)` do different things, although both are called weight decay.", "In Adam, the decay is added to the slope as an L2 term. Then the whole slope is divided by the root of the mean square, and the decay with it. So weights with large slopes are hardly pulled towards 0, and weights with small slopes far too strongly. In AdamW, the decay is applied to the weight directly, and isn't divided by anything. So every weight shrinks by the same share in each step. For plain SGD, the two would be the same, and that's why the mistake wasn't noticed for a long time.",
            ["In Adam, the decay is part of the slope (L2)", "It's divided by √v, so the pull depends on the size of the slopes", "AdamW applies it directly to the weight: the same share for all", "With SGD, both are identical"]),
], practices([
    ("calculator", r"$\beta_1 = 0.5$, $\beta_2 = 0.5$, $\alpha = 1$, $\varepsilon = 0$. The slopes are $3$, then $-1$. (a) Calculate both steps of Adam with the correction. (b) And without it. (c) What would RMSProp (with $\rho = 0.5$, without correction) do in the second step? (d) Which of the three still goes in the old direction in the second step, and why?",
     r"""**(a)** Step 1: $m = 1.5$, $v = 4.5$. Corrected (divided by $0.5$): $\hat m = 3$, $\hat v = 9$. Step $\frac33 = 1$.

Step 2: $m = 0.75 - 0.5 = 0.25$. $v = 2.25 + 0.5 = 2.75$. Correction: $1 - 0.25 = 0.75$. $\hat m = 0.333$, $\hat v = 3.667$. Step: $\frac{0.333}{1.915} = 0.174$.

**(b)** Step 1: $\frac{1.5}{\sqrt{4.5}} = 0.707$. Step 2: $\frac{0.25}{\sqrt{2.75}} = 0.151$.

Here, the steps without the correction are *shorter*, and not longer! For $\beta_1 = \beta_2$, $\frac{1 - \beta}{\sqrt{1 - \beta}} = \sqrt{1 - \beta} < 1$. They only become too long if $\beta_2$ is much closer to 1 than $\beta_1$, as with the usual settings.

**(c)** $\frac{-1}{\sqrt{2.75}} = -0.603$: backwards.

**(d)** Adam, with and without the correction. Its first notebook still remembers the 3. RMSProp has no memory of the direction, and follows the last slope alone."""),
    ("help", "A team continues its training after a break. They load the weights, and create a new `AdamW` with the same rate as before. The loss was 0.31 before the break. After the break, it's 0.31 in the first step, 0.58 after 20 steps, and back at 0.31 after 900 steps. The head of the team says: *\"So nothing bad has happened.\"* Explain what's going on. What has it cost? And what would have happened with plain SGD without momentum?",
     r"""**What's going on.** The weights are right: in the first step, the loss is still 0.31. But both notebooks are empty, and $t$ starts at 1 again. So in the first step, *every* weight moves by the full rate, in the direction that one single batch says. Also weights that had long come to rest, where the batches only contradict each other. In the following steps, too, $\hat m$ and $\hat v$ rest on only a few numbers. Thousands of small jumps in random directions: the loss rises to 0.58.

After about a thousand steps, $v$ is filled again, and the network has found its way back.

**What it has cost:** 900 steps, so 900 steps of computing time without any progress. In a large training, that can be a whole day on hundreds of graphics cards. And it's by no means certain that it finds its way back to *the same* valley.

*"Nothing bad"* is also wrong for another reason: if the team interrupts once a day, it loses this every day.

**With SGD without momentum:** nothing at all would have happened. It has no memory. With momentum, a little: the velocity is rebuilt after about 10 steps.

**The repair:** save `optimizer.state_dict()` as well, and the state of the schedule. If that's no longer possible this time: a short warmup (the rate from 0 to its value within 500 steps). Then the notebooks fill up while the steps are still tiny.

**The test for the future:** train 200 steps. Save after 100, load, and train the last 100 again. The losses have to be *exactly* the same (with the same batches)."""),
    ("help", "In a code review, you find this: `optimizer = torch.optim.Adam(model.parameters(), lr=3e-4, weight_decay=0.1)`. The comment next to it says: *\"weight decay as in the paper\"*. The paper used AdamW with $\\lambda = 0.1$. What do you write in your review? What do you expect to see if it's corrected? And what else would you ask about this line?",
     r"""**My comment:** *`Adam` with `weight_decay` is not what the paper does. It adds $\lambda w$ to the gradient, where it's divided by $\sqrt{\hat v}$. Please use `torch.optim.AdamW`. With `Adam`, 0.1 is a very strong decay for weights with small gradients: our measurements with digits went from 94% to 90% with it.*

**What I expect after the correction:** the weights become *larger* (because most of them had been pulled far too strongly), the training loss falls lower, and the validation is probably better. But: the other settings (rate, perhaps dropout) have been tuned for the wrong version. So try two or three rates again, before you judge.

**What else I'd ask about this line:**

1. *All the parameters in one group?* The paper presumably excludes biases and normalization scales. So two groups.
2. *A fixed rate?* Does the paper have warmup and a falling rate? `3e-4` is then only the *highest* value.
3. *The same batch size as in the paper?* If ours is 16 times smaller, the rate has to be smaller as well (for Adam about by the root: 4 times).
4. *β₂?* If it's a transformer, perhaps `betas=(0.9, 0.95)`.

**And how to say it:** not *"this is wrong"*, but *"this trap catches nearly everybody, me too"*. That's true: the two lines differ by one letter, and there's no error message."""),
    ("help", "**An open problem. There's no recipe this time.** You're to choose the optimizer for a new project: a network that recognises from the sound of a machine whether it's about to break. There are 40 hours of recordings, 12 failures in them, and the network will be retrained every week, automatically, without anybody looking. Somebody has heard of a new optimizer that's \"2 times as fast as AdamW\". How do you decide? Which settings would you fix, and which would you let the system search for by itself every week? How would it notice by itself that a training has gone wrong?",
     r"""There isn't only one right answer. A good one contains these thoughts:

**1. What matters here?** Not speed. 40 hours of sound is a small data set, and a training will take minutes. What matters is *reliability*: every week, without supervision, a usable network. So: a method that forgives a lot. AdamW.

**2. The new optimizer.** "2 times as fast" on which task? Presumably on a language model with thousands of graphics cards. I'd try it for an afternoon if it's available: three seeds, the same number of rates for both. But even if it wins, I'd hesitate: AdamW has been tested by thousands of people for years, and its failures are known. A new method is a risk, and here it brings nothing that we need.

**3. Fix:** AdamW, $\beta_1 = 0.9$, $\beta_2 = 0.999$, clipping at 1, warmup, and then a falling rate. He initialization, standardised inputs.

**4. Let the system search every week:** at most the rate (three values around the usual one) and *when to stop*. Every additional setting is chosen with very few failures as evidence, so mostly by chance (B1.7). With 12 failures, you can't tune five settings!

**5. That's the real problem anyway:** 12 failures. No optimizer helps with that. More can be gained from: learning what *normal* sounds like, and reporting deviations (B5.5). Creating additional examples (noise, other speeds). Carefully separating by *machine*, so that the test doesn't contain the same machine as the training.

**6. How does it notice that something's gone wrong?** Hard rules that run after every training:
- First loss about as expected? (Entropy of the class shares, C2.1)
- Loss at the end lower than last week's + a margin?
- Step / weight per layer between $10^{-5}$ and $10^{-2}$?
- No `nan`, no dead layers.
- On a *fixed* test set that never changes: not worse than the network that's running now.

If one of them fails, the old network stays in service, and a human gets a message. **The most important line in the whole system is this one: when in doubt, don't exchange.**

**7. And every new network runs alongside for a week** before its alarms are believed.

If you chose AdamW because it's robust, that's good. If you noticed that the optimizer is the smallest problem here, that's better."""),
]))
_m, _v = 0.25 / 0.75, 2.75 / 0.75
assert near(_m / _v ** 0.5, 0.174, 0.0005) and near(0.25 / 2.75 ** 0.5, 0.151, 0.0005) and near(1 / 2.75 ** 0.5, 0.603, 0.0005)

PRACTICE = (maths([
    (r"$\beta_1 = 0.9$, $m = 2$, and the new slope is $12$. What's the new $m$?", "3", 0.001, r"$0.9 \cdot 2 + 0.1 \cdot 12$"),
    (r"$\beta_2 = 0.9$. After step 2, $v = 1.9$. What's $\hat v$?", "10", 0.001, r"$\frac{1.9}{1 - 0.81}$"),
    (r"$\hat m = 0.6$, $\hat v = 9$, $\alpha = 0.01$. How long is the step?", "0.002", 0.00001, r"$0.01 \cdot \frac{0.6}{3}$"),
    (r"The very first step, slope $-0.0004$, rate $0.001$. By how much does the weight change (with its sign)?", "0.001", 0.00001, r"$-\alpha\cdot(-1)$: it goes up, by exactly the rate."),
    (r"AdamW: $w = 4$, $\alpha = 0.01$, $\lambda = 0.5$. By how much does the decay alone make the weight smaller in one step?", "0.02", 0.0001, r"$\alpha\lambda w$"),
    (r"Without the correction, $\beta_1 = 0.9$, $\beta_2 = 0.99$: by which factor is the first step too long?", "1", 0.001, r"$\frac{0.1}{\sqrt{0.01}}$"),
    (r"A network with 50 million weights, everything in `float32`. How many megabytes do the weights, $m$ and $v$ need together?", "600", 0.001, r"$3 \cdot 50 \cdot 4$"),
    (r"Adam with batch 64 and the rate $0.001$ works well. Which rate do you try with batch 1,024, by the root rule?", "0.004", 0.0001, r"16 times the batch, $\sqrt{16} = 4$ times the rate."),
    (r"After how many steps has $1 - 0.9^t$ passed $0.9$ for the first time?", "22", 0.001, r"$0.9^{22} = 0.098$"),
]), coding([
    ("Write `adam(grads, rate=0.1, b1=0.9, b2=0.999, eps=0)`: one weight that starts at 0. Return the list of the *places* after each step, rounded to 4 decimals. With the correction!",
     "def adam(grads, rate=0.1, b1=0.9, b2=0.999, eps=0):\n    # TODO\n    pass\n\nprint(adam([2, 1]))",
     "def adam(grads, rate=0.1, b1=0.9, b2=0.999, eps=0):\n    w = m = v = 0.0\n    places = []\n    for t, g in enumerate(grads, 1):\n        m = b1 * m + (1 - b1) * g\n        v = b2 * v + (1 - b2) * g * g\n        w -= rate * (m / (1 - b1 ** t)) / ((v / (1 - b2 ** t)) ** 0.5 + eps)\n        places.append(round(w, 4))\n    return places\n\nprint(adam([2, 1]))",
     "assert adam([2, 1]) is not None, 'nothing is returned yet'\nassert adam([2, 1]) == [-0.1, -0.1932]\nassert adam([2000, 1000]) == [-0.1, -0.1932], 'the size of the slopes must not matter'\nassert adam([-7]) == [0.1], 'the first step is always as long as the rate'\nassert adam([3, -1], 1, 0.5, 0.5) == [-1.0, -1.1741]",
     ["`enumerate(grads, 1)` counts from 1.", "Keep `m` and `v` uncorrected. Only the step uses the corrected values."]),
    ("Write `decay_steps(w, rate, lam, share)`: AdamW, and the slope is always 0. After how many steps is the weight smaller than `share` times its start value for the first time?",
     "def decay_steps(w, rate, lam, share):\n    # TODO\n    pass\n\nprint(decay_steps(1.0, 0.01, 0.1, 0.5))",
     "def decay_steps(w, rate, lam, share):\n    start, n = abs(w), 0\n    while abs(w) >= share * start:\n        w -= rate * lam * w\n        n += 1\n    return n\n\nprint(decay_steps(1.0, 0.01, 0.1, 0.5))",
     "assert decay_steps(1.0, 0.01, 0.1, 0.5) is not None, 'nothing is returned yet'\nassert decay_steps(1.0, 0.01, 0.1, 0.5) == 693\nassert decay_steps(-8.0, 0.01, 0.1, 0.5) == 693, 'the sign and the start value do not matter'\nassert decay_steps(1.0, 0.5, 1, 0.3) == 2",
     ["In each step: `w -= rate * lam * w`.", "Compare the absolute values."]),
    ("Write `two_groups(shapes, lam)`: `shapes` is a dictionary *name → shape* (a tuple). Return a list with two dictionaries: `{'names': [...], 'decay': lam}` for everything with two or more dimensions, and `{'names': [...], 'decay': 0.0}` for the rest. Names that contain `'norm'` or `'embed'` always belong to the second group.",
     "def two_groups(shapes, lam):\n    # TODO\n    pass\n\nprint(two_groups({'a.weight': (3, 4), 'a.bias': (3,)}, 0.1))",
     "def two_groups(shapes, lam):\n    yes, no = [], []\n    for name, shape in shapes.items():\n        special = 'norm' in name or 'embed' in name\n        (yes if len(shape) >= 2 and not special else no).append(name)\n    return [{'names': yes, 'decay': lam}, {'names': no, 'decay': 0.0}]\n\nprint(two_groups({'a.weight': (3, 4), 'a.bias': (3,)}, 0.1))",
     "_g = two_groups({'a.weight': (3, 4), 'a.bias': (3,)}, 0.1)\nassert _g is not None, 'nothing is returned yet'\nassert _g == [{'names': ['a.weight'], 'decay': 0.1}, {'names': ['a.bias'], 'decay': 0.0}]\n_g = two_groups({'embed.weight': (10, 4), 'x.weight': (4, 3, 3, 3), 'norm.weight': (4,), 'norm2.scale': (4, 4)}, 1)\nassert _g[0]['names'] == ['x.weight'] and _g[1]['names'] == ['embed.weight', 'norm.weight', 'norm2.scale']",
     ["`len(shape)` is the number of dimensions.", "Check the name first, and then the shape."]),
]), concepts([
    ("The batches contradict each other all the time for one weight: +3, −3, +3, −3. What does Adam do?", ["Full steps back and forth", "Very short steps, because the mean is close to 0 and the size isn't", "An error, because it divides by 0", "It doubles the rate"], 1, "$m$ swings around 0, and $\\sqrt v$ stays at 3. The quotient is small: *I'm not sure, so I'm careful.*"),
    ("Why is β₂ usually much closer to 1 than β₁?", ["So that it's faster", "Because squares are larger", "Because you divide by √v: it should be steady, while the direction has to follow quickly", "That's only a tradition"], 2, "A number below the line that wobbles makes the whole step wobble. So it's averaged over about 1,000 steps."),
    ("You halve the learning rate of AdamW and leave λ as it is. What happens to the decay per step?", ["It's halved as well, because it's the product α·λ", "It stays the same", "It doubles", "It disappears"], 0, "In each step, the weight shrinks by the share $\\alpha\\lambda$."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which statements about Adam are true? Select all.", [0, 1, 3], "The correction matters at the beginning, and not at the end.", {"options": ["It keeps two numbers per weight", "The first step is exactly as long as the rate", "The bias correction is strongest at the end of the training", "If all the slopes are 100 times as large, the steps stay the same", "It needs no learning rate"]}),
    ("numerical", "Numerical", r"$\beta_1 = 0.9$, $m = 1$, new slope $-9$. What's the new $m$?", "0", r"$0.9 - 0.9 = 0$. The direction is undecided, and so Adam doesn't take a step.", {"tolerance": 0.001}),
    ("true-false", "Theory", "With plain SGD, L2 regularization and decoupled weight decay lead to different results.", 1, "False: with SGD, both are exactly the same. They only differ with adaptive methods.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", r"$\hat m = 2$, $\hat v = 16$, $\alpha = 0.1$. How long is the step?", "0.05", r"$0.1 \cdot \frac{2}{4}$.", {"tolerance": 0.0001}),
    ("mcq", "Practical", "After a break, the weights are loaded, but the optimizer is created anew. What do you see?", 2, "$m$, $v$ and $t$ are missing. In the first steps, each weight moves by the full rate.", {"options": ["An error message", "Nothing, because the weights are right", "The loss jumps up, and comes back after some time", "The training is twice as fast"]}),
    ("numerical", "Numerical", r"AdamW, $\alpha = 0.001$, $\lambda = 0.1$, slope 0. By what percentage does a weight shrink in one step?", "0.01", r"$0.001 \cdot 0.1 = 0.0001 = 0.01\%$.", {"tolerance": 0.0001}),
    ("debugging", "Coding", "The first few steps of this Adam are far too long. What's missing?", 1, "`m` and `v` start at 0, and have to be divided by `1 - b1 ** t` and `1 - b2 ** t`.", {"code": "m = b1 * m + (1 - b1) * g\nv = b2 * v + (1 - b2) * g ** 2\nw = w - rate * m / (v ** 0.5 + eps)", "options": ["The sign of the step", "The bias correction", "The root in v", "Weight decay"]}),
    ("interpretation", "Practical", "Step / weight is about 0.2 in the last layer, and 0.001 in the others. What does this tell you?", 3, "In five steps, the last layer changes completely. It can't keep anything that it has learned.", {"options": ["Everything's fine, the last layer learns fastest", "The first layers are dead", "The weights are too large", "The rate is far too large for the last layer"]}),
    ("ordering", "Coding", "Bring one step of AdamW into the right order.", [3, 0, 2, 1], "Count, update the means, correct them, and then change the weight.", {"items": ["Update m and v with the new slope", "Change the weight: decay and step", "Divide m and v by 1 − βᵗ", "t = t + 1"]}),
    ("interview", "Intuition", "An interviewer asks: *\"Explain Adam, and why everybody uses AdamW today.\"* Write your answer, then tick the points you covered.",
     ["Two exponential moving averages: of the gradients (momentum) and of the squared gradients (RMSProp)", "Bias correction, because both start at 0", "The update is roughly bounded by the learning rate and independent of the gradient's scale", "L2 in the gradient is divided by √v, so the regularization depends on the gradient size; AdamW decouples it", "When SGD with momentum may still be better, and that the learning rate still has to be tuned"], "Say one sentence about when you would NOT use it. That shows judgement.", {}),
])

STARTER = '''import numpy as np


class AdamW:
    def __init__(self, lr=0.001, betas=(0.9, 0.999), eps=1e-8, decay=0.0):
        self.lr, self.betas, self.eps, self.decay = lr, betas, eps, decay
        self.t, self.m, self.v = 0, None, None

    def step(self, params, grads):
        # TODO: one step for a list of arrays. Return a NEW list.
        # 1. t + 1, then update m and v   2. correct both   3. for arrays with 2 or more dimensions: p * (1 - lr * decay)
        # 4. p - lr * m_hat / (root of v_hat + eps)
        pass

    def state(self):
        # TODO: everything that's needed to continue later: {"t": ..., "m": ..., "v": ...}, as real copies
        pass

    def load(self, state):
        # TODO: the opposite. Again with copies, so that the saved state stays as it is
        pass


def update_ratio(old, new):
    # TODO: for each pair of arrays with 2 or more dimensions:
    # root of the mean square of the change, divided by the root of the mean square of the old weights
    pass


def diagnose(ratios):
    # TODO: look at the LARGEST ratio: above 0.05 -> "too large", below 0.00001 -> "too small", otherwise "fine"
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


def go_on(params, optimizer, steps, seed):
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(steps):
        j = rng.integers(0, 1200, 64)
        loss, grads = slopes(params, X[j], y[j])
        old, params = params, optimizer.step(params, grads)
        losses.append(loss)
        if len(losses) == 5:
            ratio = update_ratio(old, params)
    return params, np.array(losses), ratio


if AdamW().step([np.ones((2, 2))], [np.ones((2, 2))]) is not None and update_ratio([np.ones((2, 2))], [np.ones((2, 2))]) is not None and AdamW().state() is not None:
    def start():
        rng = np.random.default_rng(0)
        return [p for a, b in ((64, 64), (64, 64), (64, 10)) for p in ((2 / a) ** 0.5 * rng.normal(size=(a, b)), np.zeros(b))]

    for lr in (0.000001, 0.001, 0.1):
        _, losses, ratio = go_on(start(), AdamW(lr, decay=0.01), 200, 1)
        print(f"rate {lr:<8} loss {losses[0]:.2f} -> {losses[-5:].mean():.2f}   step / weight at the start {max(ratio):.0e}: {diagnose(ratio)}")

    params, _, _ = go_on(start(), first := AdamW(0.003, decay=0.01), 400, 1)
    print("loss before the break:", round(slopes(params, X[:1200], y[:1200])[0], 4))
    continued, fresh = AdamW(0.003, decay=0.01), AdamW(0.003, decay=0.01)
    continued.load(first.state())
    for name, optimizer in (("with its memory ", continued), ("memory forgotten", fresh)):
        after, _, _ = go_on(params, optimizer, 10, 2)
        print(f"{name}: loss after 10 more steps {slopes(after, X[:1200], y[:1200])[0]:.4f}")
'''
M1 = """import numpy as np
_o = AdamW(0.1, eps=0)
_p0 = [np.array([[0.0, 0.0]]), np.array([5.0])]
_p1 = _o.step(_p0, [np.array([[2.0, -200.0]]), np.array([2.0])])
assert _p1 is not None, 'step returns nothing yet'
assert np.allclose(_p1[0], [[-0.1, 0.1]]) and np.allclose(_p1[1], [4.9]), 'the first step is as long as the rate, for every weight'
_p2 = _o.step(_p1, [np.array([[1.0, -100.0]]), np.array([1.0])])
assert np.allclose(_p2[0], [[-0.19321763, 0.19321763]]), 'second step: are m and v kept uncorrected, and is t counted?'
assert np.allclose(_p0[0], 0) and np.allclose(_p0[1], 5), 'the old weights must stay as they are'
_q = AdamW(0.1, decay=0.5).step([np.array([[2.0]]), np.array([2.0])], [np.array([[0.0]]), np.array([0.0])])
assert np.allclose(_q[0], [[1.9]]), 'decay: 2 * (1 - 0.1 * 0.5)'
assert np.allclose(_q[1], [2.0]), 'no decay for arrays with one dimension'
_q = AdamW(0.1, decay=0.5).step([np.array([[2.0]])], [np.array([[-3.0]])])
assert np.allclose(_q[0], [[2.0]], atol=1e-6), 'the decay must not go through the root: 1.9 + 0.1'"""
M2 = """import numpy as np
_rng = np.random.default_rng(0)
_gs = [[_rng.normal(size=(3, 2)), _rng.normal(size=2)] for _ in range(20)]
_start = [np.ones((3, 2)), np.ones(2)]
_a, _p = AdamW(0.01, decay=0.1), _start
for _g in _gs[:10]:
    _p = _a.step(_p, _g)
_s = _a.state()
assert _s is not None, 'state returns nothing yet'
assert set(_s) == {'t', 'm', 'v'} and _s['t'] == 10
_before = [x.copy() for x in _s['m']]
_mid, _q = _p, _p
for _g in _gs[10:]:
    _p = _a.step(_p, _g)
assert all(np.array_equal(x, z) for x, z in zip(_s['m'], _before)), 'the saved state changed afterwards: you need real copies'
_b = AdamW(0.01, decay=0.1)
_b.load(_s)
for _g in _gs[10:]:
    _q = _b.step(_q, _g)
assert all(np.array_equal(x, z) for x, z in zip(_p, _q)), 'after loading, it has to go on EXACTLY as without the break'
assert all(np.array_equal(x, z) for x, z in zip(_s['m'], _before)), 'load must copy as well'
assert AdamW().state()['t'] == 0, 'state must also work before the first step'"""
M3 = """import numpy as np
_r = update_ratio([np.full((2, 2), 2.0), np.ones(3)], [np.full((2, 2), 2.02), np.zeros(3)])
assert _r is not None, 'update_ratio returns nothing yet'
assert len(_r) == 1, 'only arrays with 2 or more dimensions'
assert abs(_r[0] - 0.01) < 1e-9
assert abs(update_ratio([np.array([[3.0, 4.0]])], [np.array([[3.0, 9.0]])])[0] - 1.0) < 1e-9, 'root of the mean square, not the mean'
assert diagnose([0.001]) is not None, 'diagnose returns nothing yet'
assert diagnose([0.001, 0.2]) == 'too large', 'one layer is enough'
assert diagnose([1e-7, 1e-6]) == 'too small' and diagnose([1e-7, 0.001]) == 'fine'
assert np.isfinite(update_ratio([np.zeros((2, 2))], [np.ones((2, 2))])[0]), 'weights that are all 0 must not give inf'"""

write_chapter(MODULE, "td-optimizers-2", SLUG, "Adam and AdamW", [
    ("Adam", "An optimizer with two sliding means per weight: of the slopes (direction) and of their squares (size).", r"\alpha\frac{\hat m}{\sqrt{\hat v} + \varepsilon}"),
    ("bias correction", "Dividing a sliding mean that started at 0 by 1 − βᵗ, so that it isn't too small at the beginning.", r"\hat m = \frac{m}{1 - \beta^t}"),
    ("decoupled weight decay", "Shrinking each weight by a fixed share per step, independently of its slope.", r"w \leftarrow w - \alpha\lambda w"),
    ("AdamW", "Adam with decoupled weight decay. The usual optimizer for language models."),
    ("optimizer state", "What an optimizer remembers between steps (for Adam: m, v and t). Needed to continue a training."),
    ("update ratio", "The size of a step divided by the size of the weights. About 1/1000 is healthy."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, """
**Build AdamW, as it's used for language models.** With everything that belongs to it in real life: a break in the middle, and a look at whether the rate is healthy.

1. `AdamW.step`: both notebooks, the correction, and the decay in the right place.
2. `state` and `load`: interrupt the training and continue, *exactly* as if nothing had happened.
3. `update_ratio` and `diagnose`: is the rate too large, too small, or fine?

Then read the output. What does it cost to forget the memory of the optimizer? Then change the break: what happens after 100 more steps instead of 10?""", STARTER, [
    ("Two notebooks", "One step of AdamW, for a whole list of arrays.", M1), ("After the break", "Save the optimizer's memory, and continue exactly.", M2), ("Is the rate healthy?", "Step divided by weight, and what it tells you.", M3)]))
