"""
Generates C2.9 "Debugging a Training Run" (in our own words).

Run from the repo root (needs scikit-learn for the measured tables):
    python3 scripts/content/training-deep-nets/c2_9_debugging.py
Check with scripts/content/verify_chapter.py.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from chapter_kit import *  # noqa: E402,F403
import numpy as np  # noqa: E402
from sklearn.datasets import load_digits  # noqa: E402

MODULE, SLUG = "training-deep-nets", "09-debugging-training"
RAW, LABELS = load_digits(return_X_y=True)
X = (RAW - RAW.mean()) / RAW.std()
pct = lambda v: f"{100 * v:.0f}%"


def sick(bug="", rate=0.1, steps=400, few=None, x=X, first=None):
    """A network with two hidden layers and one built-in mistake. Returns the losses and the accuracy on new digits."""
    g = np.random.default_rng(0)
    A, b = x[:1200], LABELS[:1200].copy()
    if bug == "labels":
        b = g.permutation(b)
    if few:
        A, b = A[:few], b[:few]
    dims = [64, 64, 64, 10]
    W = [(first or (2 / a) ** 0.5) * (0.1 if c == 10 and not first else 1) * g.normal(size=(a, c)) for a, c in zip(dims, dims[1:])]
    B, G, L = [np.zeros(c) for c in dims[1:]], [0, 0, 0], []

    def forward(h):
        H = [h]
        for k in range(3):
            z = H[-1] @ W[k] + B[k]
            H.append(z if k == 2 else np.maximum(0, z))
        return H

    def softmax(S):
        P = np.exp(S - S.max(axis=1, keepdims=True))
        return P / P.sum(axis=1, keepdims=True)
    with np.errstate(all="ignore"):
        for _ in range(steps):
            j = np.arange(few) if few else g.integers(0, 1200, 64)
            H = forward(A[j])
            S = softmax(H[3]) if bug == "twice" else H[3]
            P = softmax(S)
            L.append(-np.log(P[np.arange(len(j)), b[j]] + 1e-12).mean())
            D = (P - np.eye(10)[b[j]]) / len(j)
            if bug == "twice":
                D = S * (D - (D * S).sum(axis=1, keepdims=True))
            if bug == "sign":
                D = -D
            for k in (2, 1, 0):
                d, e = H[k].T @ D, D.sum(axis=0)
                D = (D @ W[k].T) * ((H[k] > 0) if k else 1)
                if bug == "add":
                    G[k] = d = G[k] + d
                if not (bug == "frozen" and k == 0):
                    W[k], B[k] = W[k] - rate * d, B[k] - rate * e
        return L, (forward(x[1200:])[3].argmax(axis=1) == LABELS[1200:]).mean()


show = lambda v: "nan" if not np.isfinite(v) else f"{v:.2f}"
PATIENTS = []
for name, kw in (("Healthy", {}), ("Learning rate 100 times too small", dict(rate=0.001)), ("Learning rate 30 times too large", dict(rate=3)), ("Wrong sign in the update", dict(bug="sign")), ("`zero_grad` forgotten", dict(bug="add")), ("Softmax twice", dict(bug="twice")),
                 ("Labels mixed up", dict(bug="labels")), ("Inputs not scaled (0 to 255)", dict(x=RAW * 16)), ("Start too large (std 1)", dict(first=1.0)), ("First layer doesn't learn", dict(bug="frozen"))):
    L, new = sick(**kw)
    one = sick(few=20, steps=300, **kw)[0][-1]
    PATIENTS.append([name, show(L[0]), show(np.mean(L[-20:])), pct(new), show(one)])
print("patients", *PATIENTS, sep="\n")

# by hand
assert near(math.log(10), 2.3026, 0.0001) and near(math.log(50000), 10.82, 0.001) and near(-math.log(0.05) * 0.05 - math.log(0.95) * 0.95, 0.1985, 0.0001)
assert near(math.log(1 + 9 / math.e), 1.4612, 0.0001) and near(math.sqrt(0.96 * 0.04 / 500), 0.00876, 0.00001)
assert near((2.01 ** 3 - 1.99 ** 3) / 0.02, 12.0001, 1e-6) and near((2.01 ** 3 - 8) / 0.01, 12.0601, 1e-6)
p = np.array([[1.0], [2], [3]])
t = np.array([1.0, 2, 3])
assert (p - t).shape == (3, 3) and near(((p - t) ** 2).mean(), 4 / 3, 1e-9) and near(((2 - t) ** 2).mean(), 2 / 3, 1e-9)

TRACE = """w = 3.0
h = 0.1
up = (w + h) ** 2
down = (w - h) ** 2
measured = (up - down) / (2 * h)
by_hand = 2 * w
wrong = w
difference = abs(measured - by_hand)
suspicious = abs(measured - wrong)"""

CODE_ONE = """import numpy as np
rng = np.random.default_rng(0)
X, y = rng.normal(size=(20, 30)), rng.integers(0, 10, 20)            # only 20 examples, and even random labels

def softmax(S):
    P = np.exp(S - S.max(axis=1, keepdims=True))
    return P / P.sum(axis=1, keepdims=True)

def last_loss(bug):
    g = np.random.default_rng(1)
    W1, W2 = 0.25 * g.normal(size=(30, 64)), 0.02 * g.normal(size=(64, 10))
    total1, total2 = 0, 0
    for _ in range(400):
        H = np.maximum(0, X @ W1)
        S = H @ W2
        Q = softmax(S) if bug == 'softmax twice' else S
        P = softmax(Q)
        loss = -np.log(P[np.arange(20), y] + 1e-12).mean()
        D = (P - np.eye(10)[y]) / 20
        if bug == 'softmax twice': D = Q * (D - (D * Q).sum(axis=1, keepdims=True))
        d2, d1 = H.T @ D, X.T @ ((D @ W2.T) * (H > 0))
        if bug == 'no zero_grad': total1, total2 = d1, d2 = total1 + d1, total2 + d2
        if bug == 'minus forgotten': d1, d2 = -d1, -d2
        W1, W2 = W1 - 0.3 * d1, W2 - 0.3 * d2
    return loss

with np.errstate(all='ignore'):
    for bug in ('none', 'softmax twice', 'no zero_grad', 'minus forgotten'):
        print(f'{bug:16} loss on 20 examples after 400 steps: {abs(last_loss(bug)):.3f}')
print('\\nthe lowest loss that is possible with two softmaxes:', round(np.log(1 + 9 / np.e), 3))
print('a forgotten zero_grad slips through here: it works like momentum without any friction (C2.2)')"""

CODE_CHECK = """import numpy as np
rng = np.random.default_rng(0)
X, t = rng.normal(size=(8, 4)), rng.normal(size=8)
W, v = rng.normal(size=(4, 5)), rng.normal(size=5)

def loss(): return ((np.maximum(0, X @ W) @ v - t) ** 2).mean()

H = np.maximum(0, X @ W)
blame = 2 * (H @ v - t) / 8
right = X.T @ (np.outer(blame, v) * (H > 0))
no_relu = X.T @ np.outer(blame, v)                          # ReLU forgotten on the way back
half = right / 2                                            # factor 2 forgotten

def check(slope, h=1e-5):
    worst = 0
    for i in np.ndindex(W.shape):
        old = W[i]
        W[i] = old + h; up = loss()
        W[i] = old - h; down = loss()
        W[i] = old
        m = (up - down) / (2 * h)
        worst = max(worst, abs(m - slope[i]) / max(abs(m) + abs(slope[i]), 1e-8))
    return worst

for name, slope in (('right', right), ('ReLU forgotten', no_relu), ('factor 2 forgotten', half)):
    print(f'{name:20} largest relative error {check(slope):.1e}')
print('\\nhow large should h be? (error of the right slope)')
for h in (1e-1, 1e-3, 1e-5, 1e-9, 1e-13): print(f'h = {h:.0e}: {check(right, h):.1e}')"""

CODE_WORK = """import numpy as np, warnings
from sklearn.datasets import load_digits
from sklearn.model_selection import cross_val_predict
from sklearn.neural_network import MLPClassifier
warnings.filterwarnings('ignore')
X, y = load_digits(return_X_y=True)
X = X / 16

rng = np.random.default_rng(0)                                # someone made 40 typing mistakes in the labels
bad = rng.choice(len(y), 40, replace=False)
labels = y.copy()
labels[bad] = (labels[bad] + rng.integers(1, 10, 40)) % 10

model = MLPClassifier((64,), max_iter=40, random_state=0)     # each digit is judged by a model that hasn't seen it
P = cross_val_predict(model, X, labels, cv=5, method='predict_proba')
loss = -np.log(P[np.arange(len(y)), labels] + 1e-12)
worst = np.argsort(-loss)
print('the five examples with the highest loss:')
for i in worst[:5]:
    print(f'  number {i:>4}: the label says {labels[i]}, the model says {P[i].argmax()} ({P[i].max():.0%} sure), the truth is {y[i]}')
for k in (10, 40, 80):
    print(f'look at the worst {k}: {np.isin(worst[:k], bad).sum()} of the 40 typing mistakes found')
print(f'at random, you would find {80 * 40 / len(y):.1f} among 80')"""

UNDERSTAND = [
    story("The Chai That Tasted of Nothing", r"""
On Monday, the chai tastes of nothing. The guests are polite. They leave half a glass.

The helper is ambitious. He immediately takes more ginger, a different tea, less water, a new pot, and boils it twice as long. Now it tastes *bad*. "And which of them was it?" asks Meena. He doesn't know.

She pours everything away. "We'll begin with what can't go wrong," she says, and boils water. Only water. She tastes it. "All right." Then water with tea. "All right." Then sugar. She tastes it, and holds out the spoon to him.

"Salty," he says, astonished.

Somebody has filled the sugar tin with salt, and because there was so much ginger in it, nobody noticed.

"The chai never says what's wrong with it," says Meena. "It doesn't shout. It only tastes a bit worse. That's why you need an order in which you look." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
An ordinary program with a mistake crashes, or it gives a wrong number. A network with a mistake **learns anyway, only worse.** No error message, no crash. You get 89% instead of 92%, and never find out that 92% would have been possible.

That's why good people in this profession have a fixed order in which they look. This chapter shows it to you, in five parts:

1. **Before the training:** four checks that take five minutes altogether.
2. **Ten sick networks:** which mistake shows itself in what way?
3. **During the training:** read the curves, and take the pulse.
4. **The data:** let the network find mistakes in the labels.
5. **The procedure:** from simple to complex, and only one thing at a time.

You need C2.1 to C2.8 and A4.7. A good place for a break is after part 2."""),
    callout("u-four", "key-idea", "Part 1: Four checks before the training", r"""
**1. Look at the data *in the form in which the network gets it*.** Not the files on the disk, but the array directly in front of the first layer. Print out the shape, smallest and largest value, mean. Draw five examples with their labels. Most of the mistakes are here.

**2. The first loss.** Before the first step, the network knows nothing. So with $K$ classes, the loss has to be about $\ln K$: with 10 classes, $2.30$.

**3. [[overfit one batch]].** Take 20 examples, always the same ones, and train until the loss is near 0. *Every* healthy network can learn 20 examples by heart. If it can't do that, there's a mistake, and no larger computer will help.

**4. The [[gradient check]].** Only if you've calculated the slopes yourself: compare them with a measured slope. With PyTorch, this isn't necessary for ordinary layers."""),
    worked("u-we-first", "What should the first loss be?", [
        ("10 digits", r"Each one equally probable: $-\ln\frac{1}{10} = 2.30$."),
        ("Yes or no", r"$\ln 2 = 0.69$."),
        ("A language model with 50,000 words", r"$\ln 50{,}000 = 10.8$."),
        ("Fraud: 5% yes, 95% no", r"At first also $0.69$. But someone who *always* says 5% already gets $-0.05\ln 0.05 - 0.95\ln 0.95 = 0.20$. So a loss of $0.20$ means here: nothing learned yet!"),
        ("Predict a price (squared error)", r"The mean is the simplest guess. Its loss is the *variance* of the prices. If you've standardised them: 1."),
        ("And if it says 23 instead of 2.3?", r"The network is *sure and wrong* at the start. The last layer is too loud, or the inputs aren't scaled.")],
        "Two numbers belong on a sheet of paper before every training: the loss of someone who knows nothing, and that of someone who only knows the frequencies."),
    worked("u-we-check", "A gradient check by hand", [
        ("The function", r"$L(w) = w^3$ at $w = 2$. By hand: $3w^2 = 12$."),
        ("Measured, on one side", r"$\frac{2.01^3 - 2^3}{0.01} = 12.0601$. Error: $0.06$."),
        ("Measured, on both sides", r"$\frac{2.01^3 - 1.99^3}{0.02} = 12.0001$. Error: $0.0001$. So always take both sides!"),
        ("Judge it", r"Relative error: $\frac{|a - b|}{|a| + |b|}$. Below $10^{-6}$: right. Above $10^{-2}$: wrong. In between: look more closely."),
        ("How large is the step?", r"$h = 10^{-5}$ with 64-bit numbers. If it's too small, the rounding errors take over."),
        ("Where are false alarms to be expected?", r"At the kink of the ReLU: if a value jumps over 0 because of $h$, the two sides don't match. Then look at other weights.")],
        "Measuring is slow (two forward passes for each weight) but hard to get wrong. That's just right for a check."),
    quick("u-qc-loss", "A network sorts pictures into 100 classes. Which loss do you expect before the first step? (2 decimals)", "4.61", r"$\ln 100 = 4.605$. If you see 12, don't start the training, but look for the reason."),
    callout("u-sick", "note", "Part 2: Ten sick networks", r"""
We've built the same small network for digits ten times: once healthy, and nine times with *one* mistake. Each of these mistakes happens to professionals as well.

Cover the first column with your hand, and try to guess the illness from the numbers. *One batch* means: the loss after 300 steps with the same 20 examples."""),
    compare("u-table-sick", "The same network with one mistake each (digits, 400 steps)", ["What's wrong?", "First loss", "Last loss", "Right on new digits", "Loss on one batch"], PATIENTS),
    worked("u-we-sick", "What you can learn from the table", [
        ("The one-batch test finds six of the nine", "Learning rate far too small or too large, wrong sign, `zero_grad`, double softmax, unscaled inputs: none of them gets near 0. But be careful: in a smaller network, a forgotten `zero_grad` can slip through. You'll see that in Reinforce."),
        ("The first loss finds the two that are too loud", "Unscaled inputs, and a start that's too large. Both start far above 2.30."),
        ("Mixed-up labels pass BOTH tests", "20 wrong labels can be learned by heart just as well as 20 right ones! Only on new digits does it become apparent. So this test checks the *program*, and not the data."),
        ("The nastiest one: the first layer doesn't learn", "Every test is passed, and the result is nearly as good as the healthy one. You only see it if you look at the individual layers (part 3)."),
        ("Softmax twice", "It learns! 89%. Without the healthy network next to it, you'd be satisfied with it."),
        ("Four times about 10%", "As good as guessing. The network always says the same, or `nan`.")],
        "No single test finds everything. That's why you do all four, and always in the same order."),
    worked("u-we-twice", "Why the double softmax gets stuck at 1.46", [
        ("The mistake", r"The network already ends in a softmax. But `cross_entropy` in PyTorch does *one more* (C3.2)."),
        ("What goes into the second one?", r"No longer arbitrary numbers, but probabilities between 0 and 1."),
        ("The best possible case", r"1 for the right class, and 0 for the nine others. So: completely sure, and right."),
        ("The second softmax", r"$\frac{e^1}{e^1 + 9e^0} = \frac{2.718}{11.718} = 0.232$."),
        ("The loss", r"$-\ln 0.232 = 1.46$. It can't get any lower, *even if the network is perfect*."),
        ("How you recognise it", r"The loss stops at a strange value, and yet the accuracy is good. With 10 classes, 1.46 is a fingerprint.")],
        "If a loss refuses to go below a certain number, calculate which mistake would give exactly this number."),
    worked("u-we-shape", "The mistake with the shapes", [
        ("The network delivers", r"Three predictions, in the shape $(3, 1)$: $1, 2, 3$. The targets have the shape $(3,)$: $1, 2, 3$. Everything's perfect!"),
        ("The loss", r"`((p - t) ** 2).mean()` should be 0. What comes out is $1.33$."),
        ("What happened?", r"$(3, 1)$ minus $(3,)$ becomes $(3, 3)$: *each* prediction minus *each* target (broadcasting, A7.1)."),
        ("What does the network learn?", r"Each prediction is to suit *all* the targets. The best answer: always the mean, 2. Then the loss is $0.67$."),
        ("What it looks like", r"The loss falls nicely and then stops. All the predictions are about the same."),
        ("The protection", r"One line in front of the loss: `assert p.shape == t.shape`.")],
        "Are all the predictions the same? Then first look at the shapes, and only then at the learning rate."),
    callout("u-curves", "definition", "Part 3: Read the curves", r"""
Draw two curves into one picture: the loss on the training data, and on the validation data.

- **Both stay up at the top:** it doesn't learn. Learning rate, or a mistake in the program.
- **Both fall, and stop early, close together:** *too little* ability ([[underfitting]]). Larger network, train longer, less regularization.
- **Training falls, validation rises again:** learning by heart (C2.5). More data, augmentation, early stopping.
- **Both are still falling at the end:** simply not finished yet.
- **Jagged:** batches too small, or the rate too large. Smooth the curve before you judge it.
- **Validation *below* training:** often harmless! Dropout is only switched on in the training, and the training loss is the mean over the whole epoch, in which the network was still worse. But it may also be a *leak* (B1.2).
- **A sudden jump upwards, then it continues:** one bad batch. Clip the slopes (C2.4).
- **Suddenly `nan`:** see below."""),
    viz("u-viz-curves", "Which illness is it?", "function-plot", {
        "x": {"min": 0, "max": 50, "label": "epoch"}, "y": {"min": 0, "max": 2.5, "label": "loss"},
        "params": [{"name": "r", "min": 0.005, "max": 0.3, "step": 0.005, "value": 0.15, "label": "how fast it learns"}, {"name": "f", "min": 0, "max": 1.5, "step": 0.05, "value": 0.1, "label": "where it stops"}, {"name": "h", "min": 0, "max": 1.5, "step": 0.05, "value": 0.6, "label": "how much is learned by heart"}],
        "functions": [{"expr": "f+(2.3-f)*exp(-r*x)", "label": "training", "color": PURPLE}, {"expr": "f+0.05+(2.3-f)*exp(-r*x)+h*(x/50)^2", "label": "validation", "color": ORANGE}, {"expr": "2.3", "label": "guessing", "color": GREY, "dashed": True}],
        "instructions": "Set the controls so that you see the following pictures one after the other: healthy, not finished, underfitting, overfitting. What would you do next in each case?"}),
    worked("u-we-curves", "Four training runs, read in numbers", [
        ("A human gets", "a loss of about 0.10 on this task. The first loss is 2.30."),
        ("Run A: training 0.95, validation 0.98", "Both far away from 0.10, and close together: underfitting. Enlarge the network, or train for longer. *No* dropout!"),
        ("Run B: training 0.02, validation 0.60", "A gap of 0.58: learning by heart. More data, augmentation, weight decay."),
        ("Run C: training 0.12, validation 0.15", "Hardly any gap, and close to the human. There's not much left to gain. Now look at the individual mistakes."),
        ("Run D: training 0.50, validation 0.90", "Both at once! First remove the first problem (larger network), and then the second one."),
        ("The rule", "*Training minus human* is what the network can't do yet. *Validation minus training* is what it has learned by heart. Work on the larger of the two.")],
        "With three numbers, human, training and validation, you already know in which direction to go."),
    callout("u-pulse", "definition", "Take the pulse, layer by layer", r"""
The loss is *one* number for millions of weights. If you want to know *where* it's stuck, look at each layer separately:

**[[update ratio]]:**
$$\frac{\text{size of one step}}{\text{size of the weights}} = \frac{\alpha \cdot \text{rms}(\nabla W)}{\text{rms}(W)}$$

A rule of thumb for SGD: about $10^{-3}$ in the middle of the training.

- $10^{-1}$ or more: the layer is thrown about. Smaller rate.
- $10^{-6}$: it stands still. The blame doesn't arrive, or the rate is too small.
- Exactly $0$: it's frozen, or it isn't even known to the optimizer.

**Also useful:** the share of dead units per layer (always 0 after the ReLU, C2.1), and the size of the whole gradient. In PyTorch, `clip_grad_norm_` returns it to you for free."""),
    worked("u-we-ratio", "Four layers, one patient", [
        ("Measured, with a rate of 0.1", r"rms of the slopes: $0.00000002, \; 0.00003, \; 0.002, \; 0.03$ from the front to the back. rms of the weights: $0.1$ everywhere."),
        ("Update ratios", r"$2 \cdot 10^{-8}, \; 3 \cdot 10^{-5}, \; 2 \cdot 10^{-3}, \; 3 \cdot 10^{-2}$."),
        ("Findings", r"The third layer is healthy. The first one stands still. The blame becomes smaller by a factor of 15 to 1,500 with each layer towards the front."),
        ("Diagnosis", r"Vanishing slopes (C2.1). *Not*: the learning rate is too small!"),
        ("Why not simply a larger rate?", r"Then the last layer would explode long before the first one got moving."),
        ("The cure", r"A better start, ReLU instead of sigmoid, a norm (C2.6, C2.7), a road (C2.8). Adam also helps, because it works with a separate rate for each weight.")],
        "With one number for the whole network, you'd have diagnosed 'learns slowly'. With four numbers, you know why."),
    callout("u-pytorch", "note", "In PyTorch: five lines that belong in every training", r"""
```
loss.backward()
size = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # also returns the size before the clipping
for name, p in model.named_parameters():
    if p.grad is None: print("no slope:", name)                  # forgotten or frozen?
    else: log(name, lr * p.grad.std() / p.std())                 # update ratio (for SGD)
```

With Adam, the step isn't `lr * grad`. Then save the weights before `step()`, and measure by how much they've really changed.

The second check: `sum(p.numel() for g in optimizer.param_groups for p in g["params"])` has to be the same number as for the model. Otherwise, the optimizer doesn't know some of the weights."""),
    worked("u-we-nan", "Where does the nan come from?", [
        ("What is nan?", r"*Not a number*: the result of $\frac00$, $\infty - \infty$, $0 \cdot \infty$, or the logarithm of a negative number. One `nan` infects everything that it touches: after one step, all the weights are `nan`."),
        ("Suspect 1: the rate", r"The loss first rises *steeply*, then comes `inf`, and then `nan`. Most frequent case."),
        ("Suspect 2: log(0)", r"The network is completely sure and wrong. Use `cross_entropy` with the raw scores, and don't calculate the logarithm yourself."),
        ("Suspect 3: dividing by 0", r"A feature with a standard deviation of 0, or an empty batch. Add a small $\varepsilon$."),
        ("Suspect 4: the slope of the square root at 0", r"$\frac{1}{2\sqrt0} = \infty$. The *forward pass* looks perfectly normal! Write $\sqrt{x + \varepsilon}$."),
        ("Suspect 5: the data", r"An empty field in the table. Then the very first loss is `nan`."),
        ("Find the place", r"After each layer: `assert torch.isfinite(h).all()`. Or switch on `torch.autograd.set_detect_anomaly(True)`, which is slow but names the line.")],
        "When did it start? At step 0: data. After a steep rise: rate. Out of a clear sky: logarithm, root or division."),
    callout("u-data", "key-idea", "Part 4: Let the network look for mistakes in the data", r"""
No larger data set is free from wrong labels. Even in the most famous test sets in the world, a few per cent are wrong.

A simple trick: **sort the examples by their loss, and look at the worst 50.** You'll find three groups there:

1. **Wrong labels.** The network is right, and the human was wrong.
2. **Impossible ones.** An empty picture, or two objects in one picture.
3. **Really difficult ones.** From these you learn what the network lacks.

It's important that each example is judged by a network that has *not* seen it (cross-validation, B1.7). Otherwise, it's already learned the wrong label by heart.

You'll try this out in Reinforce: 40 typing mistakes, hidden among 1,797 digits."""),
    fill("u-fill", "How much work does sorting save?", [
        ("There are 1,797 digits, and 40 of them have a wrong label. How many per cent is that? (1 decimal)", "2.2"), ("You look at 40 digits at random. How many wrong ones do you expect? (1 decimal)", "0.9"), ("Sorted by the loss, you find 36 wrong ones among the worst 40. What share of the 40 mistakes is that, in per cent?", "90"), ("One look takes 5 seconds. How many minutes does it take to check 1,797 digits? (round to a whole number)", "150"), ("And how many for the worst 48?", "4")],
        "Four minutes instead of two and a half hours, and you find nearly everything. And then train again with the corrected labels."),
    callout("u-order", "key-idea", "Part 5: The procedure", r"""
1. **Get to know the data.** One hour with your own eyes, without any network.
2. **Build the whole chain with the simplest model.** Logistic regression or a tiny network: load, train, measure, save. Fix the random numbers.
3. **The four checks** from part 1.
4. **First overfit.** Make the network larger until it can do the *training* data well. Without any regularization.
5. **Then regularize** (C2.5), until validation is good as well.
6. **Then tune:** the learning rate first, and everything else later.
7. **At the very end**, squeeze out the rest: train longer, several models together.

And in every step: **change only one thing, write it down, and compare.** If you change five things and it gets better, you know nothing. Two of them may have done harm.

**If something worked yesterday and doesn't today:** halve the difference. Of 64 changes, test the state after 32. Is it broken already? Then it's in the first half. After 6 tests, you've found the culprit. `git bisect` does this for you."""),
    worked("u-we-noise", "Is this really an improvement?", [
        ("The finding", r"500 test images. Yesterday 96.0% right, today 96.6%. That's 3 images more."),
        ("How much does chance do?", r"$\sqrt{\frac{0.96 \cdot 0.04}{500}} = 0.9\%$ (A5.5). So 96.0% and 96.6% are practically the same."),
        ("And the start?", r"Another random start alone often changes the result by 0.5%."),
        ("What to do", r"Train both versions with 3 to 5 random starts. Compare the mean, and the spread."),
        ("Look at the same images", r"Better still: on how many images do the two disagree? If the new one wins 9 and loses 6, that's nothing."),
        ("And be careful", r"Anyone who tries out 20 versions and takes the best one has probably found the *luckiest* one (B1.7).")],
        "Before you celebrate an improvement, train the OLD version once more with another random start."),
    pitfall("u-pitfall-more", "My network reaches 89%. I'll add more layers and train for longer, and then it will get better.", "Perhaps. But in our table, the 'softmax twice' network also stood at 89%. It wasn't too small. It was broken, and a broken network stays broken when you enlarge it. Before you make anything larger, make sure that what you have works. Is the first loss right? Does it get to 0 with 20 examples? Does every layer learn? That takes five minutes. Training a larger network for a night, only to find out in the morning that it also stands at 89%, takes one night. Every time."),
    counter("u-counter", "It doesn't always have to be a mistake",
            "My loss stops at 0.4, so there has to be a mistake in my program.",
            "Maybe. Or the task doesn't give more. If two doctors only agree on 85% of the X-ray pictures, no network can reach 99%. So ask beforehand: how good is a human? How good is a simple model? How good are others on the same data? If your network lies far below that, look for a mistake. If it's about there, then better data help more than a better program. Without such a comparison, you can't know whether 0.4 is bad or excellent."),
    compare("u-table-first", "First aid", ["What you see", "Look here first"], [
        ["First loss far above ln K", "Scaling of the inputs; start of the last layer"], ["The loss doesn't move at all", "Learning rate; is the optimizer given the right weights? Does something cut the slopes off (`detach`, `.item()`)?"], ["One batch doesn't get to 0", "Loss function, sign, `zero_grad`, shapes, double softmax"], ["Training good, validation like guessing", "Labels mixed up; validation data prepared differently; `model.eval()` forgotten"],
        ["All the predictions are the same", "Shapes; very unequal classes; dead units"], ["Good here, bad for the customer", "The data there look different (B7.6)"], ["Different result each time", "Fix the random numbers; the differences are normal, so measure them"]]),
    deeper("u-deeper", "Finding the learning rate, comparing with a reference, and what large teams log", r"""
**The same network, twice.** If you rebuild a model from a paper, the surest way is: load the finished weights into your version and into the original, give both the *same* input, and compare the output after *each* layer. The first place where the numbers differ contains the mistake. And if all the outputs are the same: compare the slopes.

**Invented tasks.** A test that's hardly known: train on data for which you know the answer. For example, a language model that only has to repeat its input. If it can't do that, there's no need to start with the real texts.

**Test the dependence.** Does the third word really only depend on the first three? Set the loss to the sum of the third output, calculate the slopes *with respect to the input*, and look where they're not 0. If the fourth word has a slope, the network looks into the future. In the same way, you find out whether examples in a batch influence each other, although they shouldn't.

**What large teams log,** in every step: loss, size of the gradient, learning rate, update ratio per layer, examples per second, and the memory. With tools such as TensorBoard or Weights & Biases. And once every few hours, a few *real outputs* to read, always for the same inputs. Nothing shows you faster that something is going wrong than a text that you read yourself.

**Loss spikes.** In training runs over months, the loss sometimes jumps up without any warning. Then people go back to the last saved state, skip the batches concerned, and continue. So: save often, and together with the position in the data.

**A mistake that helps.** Sometimes you repair a bug, and the result gets worse. Then a second setting was adapted to the bug (usually the learning rate). Keep the repair, and tune again."""),
    summary(["A network with a mistake learns anyway, only worse. That's why you need a fixed order.", "Before the training: look at the data, first loss about ln K, 20 examples to a loss of 0, and a gradient check for slopes you've written yourself.", "The one-batch test checks the program, and not the data: it learns mixed-up labels as well.",
             "Two curves show whether it's too little ability, learning by heart, or impatience. The update ratio shows which layer is stuck.", "Sort by loss, and look at the worst examples. That's where the wrong labels are.", "First simple, then complex. Change only one thing at a time, and check whether the improvement is larger than chance."],
            [r"L_0 \approx \ln K", r"\frac{L(w + h) - L(w - h)}{2h}", r"\frac{\alpha\,\text{rms}(\nabla W)}{\text{rms}(W)} \approx 10^{-3}"]),
]

REINFORCE = ([
    trace_block("r-trace", "One gradient check", TRACE, ["The weight. The loss is w squared.", "A small step. (In practice, much smaller.)", "3.1 squared", "2.9 squared", "1.2 / 0.2", "The rule: 2 · w.", "Somebody has forgotten the 2.", "Practically 0: the slope is right.", "Far too large. That's how the check finds the mistake."], [(2, "up"), (4, "measured"), (8, "suspicious")]),
    runnable("r-code-one", "Learn 20 examples by heart, with four different mistakes", CODE_ONE),
    runnable("r-code-check", "The gradient check finds what nobody sees", CODE_CHECK),
    runnable("r-code-work", "The way you'd do it at work: let the network find the wrong labels", CODE_WORK, ("numpy", "scikit-learn")),
    spot("Find the flaw", ["A network for 10 classes starts with a loss of 2.31. That's as expected.", "With 20 examples, the loss falls to 0.003. So the program can learn.", "This also proves that the labels are right.", "On new data, it only reaches 11%, so something is still wrong."], 2,
         "20 examples with wrong labels can be learned by heart just as well. The one-batch test only checks whether the forward pass, loss, slopes and optimizer fit together. 11% on new data with a good training loss points to mixed-up labels, or to validation data that were prepared differently."),
    matching("What does this finding point to?", [("First loss 23 with 10 classes", "inputs not scaled, or a start that's too large"), ("The loss stops at 1.46 with 10 classes", "softmax twice"), ("All the predictions are about the mean", "shapes (n, 1) and (n,)"), ("The first loss is already nan", "missing values in the data"), ("Training falls, validation rises", "learning by heart")],
             "Each of these illnesses has its own fingerprint. Collect your own!"),
    cards([("What's the first loss with K classes?", "About ln K."), ("What does the one-batch test check?", "Whether the program can learn at all. Not whether the data are right."), ("The best formula for measuring a slope?", "On both sides: (L(w+h) − L(w−h)) / 2h."), ("What update ratio is healthy with SGD?", "About one thousandth."),
           ("Where do you look for wrong labels?", "Among the examples with the highest loss."), ("Loss good on training, 10% on validation?", "Labels, preparation of the validation data, or eval() forgotten."), ("How many things do you change at a time?", "One.")]),
    explain("In 3–5 sentences, explain to a friend why you should make a network learn 20 examples by heart before you train it on all the data.", "A network with a mistake doesn't crash, it only learns worse, so you need a test with a clear answer. Every healthy network is large enough to learn 20 examples by heart, so the loss has to go to nearly 0. If it doesn't, there's a mistake in the forward pass, the loss, the slopes or the optimizer. This takes a few seconds, while a whole training run may take a night. But it doesn't tell you whether the labels are right, because wrong ones can be learned by heart as well.",
            ["A network with a mistake doesn't report an error", "Every healthy network can learn 20 examples by heart: loss near 0", "If not, the mistake is in the program", "Takes seconds; but doesn't check the data"]),
], practices([
    ("calculator", r"(a) A network sorts e-mails into 4 folders. Which first loss do you expect? (b) The folders are filled very unequally: 70%, 10%, 10%, 10%. Which loss does someone reach who only knows these shares? (c) In a layer, rms of the weights is $0.2$ and rms of the slopes $0.004$. Which learning rate gives an update ratio of $10^{-3}$? (d) Four classes, and the softmax is there twice. Below which value can the loss not fall?",
     r"""**(a)** $\ln 4 = 1.386$.

**(b)** $-0.7\ln 0.7 - 3 \cdot 0.1\ln 0.1 = 0.250 + 0.691 = 0.940$. As long as the loss isn't *below* 0.94, the network has learned nothing from the texts.

**(c)** $\frac{\alpha \cdot 0.004}{0.2} = 0.001$, so $\alpha = 0.05$.

**(d)** The best case: $\frac{e}{e + 3} = 0.475$, so $-\ln 0.475 = 0.744$. This time, it isn't noticeable at all: 0.744 is *below* 0.94, so you'd think that everything is going well."""),
    ("help", "A colleague sends you this report: *\"10 classes. First loss 2.30. After 20 epochs: training loss 0.02, validation loss 4.1, validation accuracy 9%. I've already tried dropout 0.5, weight decay, and a smaller network. Nothing helps.\"* Why is this not ordinary learning by heart? Name four suspects, and for each of them one check that takes less than two minutes.",
     r"""**Why it isn't ordinary learning by heart:** with ordinary overfitting, validation is *worse* than training, but far better than guessing. 9% with 10 classes *is* guessing. So between training and validation, there's no connection at all. Regularization can't help here.

**Suspect 1: the validation labels don't belong to the pictures.** For example, the pictures were shuffled, and the labels weren't.
*Check:* draw 10 validation pictures with their labels. 30 seconds.

**Suspect 2: the training labels are mixed up** (and the validation ones aren't). Then the network has learned nonsense by heart. That fits with 0.02!
*Check:* draw 10 *training* pictures with their labels, right from the array directly in front of the network.

**Suspect 3: validation is prepared differently.** Training is divided by 255, and validation isn't. Or the colours are in a different order.
*Check:* print `min`, `max`, `mean`, `std` and `shape` of one batch from each of the two.

**Suspect 4: `model.eval()` is missing or does harm.** With batch norm and very small batches, the stored averages may be useless (C2.6).
*Check:* run the *training* data through the same validation function. If 9% comes out there as well, the mistake is in this function and not in the data.

**I'd do the last check first,** because it halves the problem: are the training data also bad in the validation function? Then it's due to the function or `eval()`. Are they good? Then it's due to the validation data.

**What I'd tell the colleague:** the first number that's completely impossible is more valuable than ten experiments. 9% is such a number."""),
    ("help", "You take over a project. The network has been trained for 3 days, reaches 88%, and everybody is satisfied. You take the pulse and find: update ratios `0, 0, 2e-3, 1e-3, 4e-3` from the front to the back. What might be behind the two zeros, if it's *not* a mistake? What if it *is* one? How do you distinguish between the two, and how do you tell the team?",
     r"""**If it's intentional:** the first two layers were taken over from a finished model and *frozen*, because there are only few data of your own (the later part on computer vision). Then 0 is exactly right.

**If it's a mistake,** there are several possibilities:
- The optimizer never got these weights. For example, the layers are in an ordinary Python list instead of in `nn.ModuleList` (C3.2).
- The optimizer was created *before* the layers were replaced.
- Something cuts off the blame: `detach()`, `.data`, or a detour via NumPy.
- All the units behind them are dead (C2.1).

**How I distinguish between them:**
1. Look in the program for `requires_grad = False`. If it's there with a comment: intentional.
2. Count: how many weights does the model have, and how many does the optimizer have?
3. Is `grad` equal to `None` (never calculated), or all zeros (calculated, but the blame was 0)? The former points to freezing or cutting off, and the latter to dead units.
4. Compare the weights of these layers with the values at the start. If they're *exactly* random, they've never learned anything.

**And then:** in the table in this chapter, a network with a frozen first layer was nearly as good as the healthy one. So 88% proves nothing. I'd repair it, and train both versions with the same random starts.

**How I tell the team:** not "You've made a mistake", but: *\"I've found two layers that don't change. Was that intended? If not, we may have a few per cent in reserve.\"* With the four measurements attached. This kind of mistake happens to everyone, because nothing and nobody reports it. So I'd propose that we build in the update ratio as a fixed part of every training, with a warning at 0."""),
    ("help", "**An open problem. There's no recipe this time.** A hospital uses a network that recognises pneumonia on X-ray pictures. In the development: 94% right. In another hospital: 61%. Nobody has changed the program. Write a plan for the first three days: what do you look at, in which order, and why in this one? When would you recommend switching the system off? And how could the development team have noticed it earlier?",
     r"""There isn't only one right answer. A good one contains these thoughts:

**Before anything else: the patients.** 61% is hardly better than guessing. I'd recommend *on the first morning* that nobody relies on it at the second hospital until the cause is clear. That's not the end of the system, but a pause. The doctors have to be told openly, and the cases already judged have to be looked at once more.

**Day 1: look, don't calculate.**
- 50 pictures from each hospital next to each other, *in the form in which the network gets them*. Are they inverted (black and white swapped)? Cut differently? Different contrast, different size?
- The numbers: smallest, largest, mean, standard deviation.
- How often does pneumonia occur? With 50% here and 5% there, "percentage right" isn't comparable at all. I'd look at how many sick people are found and how many healthy ones are wrongly alarmed, separately.
- Does the same picture give the same result in both installations? If not, it's due to the software.

**Day 2: where exactly does it go wrong?**
- Sort by the loss, and look at the 50 worst ones *together with a radiologist*.
- Split up: by device, lying or standing, age, ward. If everything from one device is wrong, that's the lead.
- What does the network look at? Cover parts of the picture, and see whether the answer changes. There's a real, well-known case: a network had learned to recognise the *hospital* from a metal marker at the edge of the picture. One of the hospitals had many more serious cases, so this was a good guess. It had never learned anything about lungs.

**Day 3: test the strongest suspicion** with *one* change: adapt the contrast, or cut off the edge. Does 61% rise? Then a plan for a new training with pictures from both.

**When to switch off?** Immediately, if sick people are overlooked more often than without the system. And permanently, if the network looks at the wrong things, even if the percentage is good.

**How they could have noticed it earlier:**
- Split by *patient* and by *hospital*, and not by picture. Test on a hospital that never appeared in the training.
- Look at the worst mistakes before it was delivered.
- Compare with a stupid model: how well can one guess the illness *only* from the hospital and the device? If that gives 85%, all alarm bells should ring.
- Measure after the delivery as well, every week (B7.6).

If you began with the patients and then with your own eyes, and not with a new training, you think the way this profession should."""),
]))
assert near(-0.7 * math.log(0.7) - 0.3 * math.log(0.1), 0.940, 0.001) and near(-math.log(math.e / (math.e + 3)), 0.744, 0.001)

PRACTICE = (maths([
    (r"A network sorts animals into 7 kinds. Which first loss do you expect? (2 decimals)", "1.95", 0.01, r"$\ln 7$"),
    (r"The first loss is $6.9$, and that's as it should be. About how many classes are there?", "900..1100", 1, r"$e^{6.9}$"),
    (r"$L(w) = w^2$, $w = 5$, $h = 0.1$. What does the measurement on both sides give?", "10", 0.001, r"$\frac{26.01 - 24.01}{0.2}$"),
    (r"And the one on one side (only upwards)?", "10.1", 0.001, r"$\frac{26.01 - 25}{0.1}$"),
    (r"Learning rate $0.01$, rms of the slopes $0.05$, rms of the weights $0.25$. What's the update ratio?", "0.002", 0.00001, r"$\frac{0.0005}{0.25}$"),
    (r"Among 1,024 changes in the program, there's one with the mistake. How many tests do you need at most if you always halve?", "10", 0.001, r"$2^{10}$"),
    (r"Measured slope $3.0$, calculated slope $1.5$. How large is the relative error $\frac{|a - b|}{|a| + |b|}$? (2 decimals)", "0.33", 0.005, r"$\frac{1.5}{4.5}$. Exactly $\frac13$ points to a forgotten factor 2!"),
    (r"400 test examples, 90% right. How large is the spread due to chance, in percentage points? (1 decimal)", "1.5", 0.05, r"$\sqrt{\frac{0.9 \cdot 0.1}{400}}$"),
    (r"A prediction of the shape $(64, 1)$ minus a target of the shape $(64,)$. How many numbers does the result have?", "4096", 0.001, r"$64 \cdot 64$"),
]), coding([
    ("Write `expected_loss(counts)`: `counts` is the number of examples per class. Return two numbers, rounded to 4 decimals: the loss of someone who knows nothing (ln K), and the loss of someone who only knows the frequencies. Classes with 0 examples count towards K, but contribute nothing to the second number.",
     "from math import log\n\ndef expected_loss(counts):\n    # TODO\n    pass\n\nprint(expected_loss([95, 5]))",
     "from math import log\n\ndef expected_loss(counts):\n    n = sum(counts)\n    return round(log(len(counts)), 4), round(-sum(c / n * log(c / n) for c in counts if c), 4)\n\nprint(expected_loss([95, 5]))",
     "assert expected_loss([95, 5]) is not None, 'nothing is returned yet'\nassert tuple(expected_loss([95, 5])) == (0.6931, 0.1985)\nassert tuple(expected_loss([10] * 10)) == (2.3026, 2.3026), 'if all the classes are equally frequent, both are the same'\nassert expected_loss([5, 5, 0])[1] == 0.6931, 'the logarithm of 0 must not be calculated'",
     ["Share p = c / n, and then the sum of −p · ln p.", "Leave out the classes with 0."]),
    ("Write `first_nan(layers, x)`: `layers` is a list of functions that are applied one after the other to the number `x`. Return the number of the first layer whose result isn't an ordinary number (`nan` or `inf`), or -1 if everything's fine.",
     "from math import isfinite, inf\n\ndef first_nan(layers, x):\n    # TODO\n    pass\n\nprint(first_nan([lambda v: v + 1, lambda v: v * inf, lambda v: v - v], 1.0))",
     "from math import isfinite, inf\n\ndef first_nan(layers, x):\n    for i, f in enumerate(layers):\n        x = f(x)\n        if not isfinite(x):\n            return i\n    return -1\n\nprint(first_nan([lambda v: v + 1, lambda v: v * inf, lambda v: v - v], 1.0))",
     "from math import inf, nan\nassert first_nan([lambda v: v], 1.0) is not None, 'nothing is returned yet'\nassert first_nan([lambda v: v + 1, lambda v: v * inf, lambda v: v - v], 1.0) == 1, 'inf counts as well: the nan only comes later'\nassert first_nan([lambda v: v * 2] * 5, 1.0) == -1\nassert first_nan([lambda v: nan, lambda v: 1.0], 1.0) == 0\nassert first_nan([], 1.0) == -1",
     ["Apply one layer after the other, and check after each one.", "`isfinite` is False for both inf and nan."]),
    ("Write `find_culprit(broken, n)`: there are versions 0 to n. Version 0 works, and version n is broken. `broken(k)` tells you whether version k is broken. Once it's broken, it stays so. Return the first broken version, and call `broken` as seldom as possible.",
     "def find_culprit(broken, n):\n    # TODO\n    pass\n\nprint(find_culprit(lambda k: k >= 37, 64))",
     "def find_culprit(broken, n):\n    good, bad = 0, n\n    while bad - good > 1:\n        middle = (good + bad) // 2\n        if broken(middle):\n            bad = middle\n        else:\n            good = middle\n    return bad\n\nprint(find_culprit(lambda k: k >= 37, 64))",
     "assert find_culprit(lambda k: k >= 37, 64) is not None, 'nothing is returned yet'\nassert find_culprit(lambda k: k >= 37, 64) == 37\nassert all(find_culprit(lambda k: k >= c, 20) == c for c in range(1, 21))\n_calls = []\nfind_culprit(lambda k: _calls.append(k) or k >= 700, 1024)\nassert len(_calls) <= 10, f'{len(_calls)} calls are too many: always halve'",
     ["Remember one good and one bad version. Test the one in the middle.", "Finished when they're next to each other."]),
]), concepts([
    ("A network learns 20 examples by heart without any problem, but on all the data, the loss stays near ln K. What's the most sensible next suspicion?", ["The sign in the update is wrong", "The softmax is there twice", "The labels don't belong to the inputs", "zero_grad is missing"], 2, "The program can learn, otherwise the small test would have failed. But from mixed-up labels, there's nothing general to be learned."),
    ("The validation loss is a little lower than the training loss, and the network has dropout. What's the most probable reason?", ["Dropout is only switched on in the training, so the training loss is measured under more difficult conditions", "The validation data are wrong", "The network is overfitting", "The learning rate is too high"], 0, "To be sure, calculate the training loss once more in eval mode. Then the difference should disappear."),
    ("You change the learning rate, the batch size and the dropout at the same time, and the result improves from 90% to 92%. What do you know now?", ["That all three were good", "That the learning rate was decisive", "That this combination was better here. Not which of the three it was due to, or whether one of them did harm", "That you should change more at a time"], 2, "And with a small test set, not even that is certain. Change one thing at a time, and repeat it with several random starts."),
]))

QUIZ = quiz([
    ("multi-select", "Practical", "Which of these mistakes does the one-batch test find? Select all.", [0, 1, 3], "Mixed-up labels can be learned by heart just as well as right ones.", {"options": ["Wrong sign in the update", "Inputs so badly scaled that the units die", "Labels mixed up", "Softmax twice", "Validation data prepared differently"]}),
    ("numerical", "Numerical", "A network with 1,000 classes. Which first loss do you expect? (1 decimal)", "6.9", r"$\ln 1000 = 6.908$.", {"tolerance": 0.05}),
    ("true-false", "Theory", "If the loss falls during the training, there's no mistake in the program.", 1, "False: with a double softmax, or with a frozen layer, the loss also falls. Just not as far as it could.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", r"$L(3.01) = 9.0601$ and $L(2.99) = 8.9401$. What's the measured slope at $w = 3$?", "6", r"$\frac{0.12}{0.02}$.", {"tolerance": 0.001}),
    ("mcq", "Practical", "Training and validation loss stop early, close together, and far above what a human can do. What do you try first?", 2, "Both bad and close together: too little ability, not learning by heart.", {"options": ["More dropout", "Early stopping", "A larger network, or a longer training", "More weight decay"]}),
    ("numerical", "Numerical", "Learning rate 0.1, rms of the slopes 0.0003, rms of the weights 0.03. What's the update ratio?", "0.001", r"$\frac{0.00003}{0.03}$. Healthy.", {"tolerance": 0.00001}),
    ("debugging", "Coding", "All the predictions of this price model are about the same. What's wrong?", 1, "(64, 1) minus (64,) becomes (64, 64): each prediction is compared with each price, and the best answer is the mean.", {"code": "p = model(x)            # shape (64, 1)\nt = prices              # shape (64,)\nloss = ((p - t) ** 2).mean()\nloss.backward()", "options": ["The square is missing", "The shapes don't match, and broadcasting hides it", "mean() has to be sum()", "The model needs a softmax"]}),
    ("interpretation", "Practical", "The loss falls for 900 steps, then rises within 5 steps from 0.8 to 60, and then it's nan. What's the first suspicion?", 0, "A steep rise before the nan points to steps that are too large. Smaller rate, warm-up, or clipping the slopes.", {"options": ["The steps were too large", "A missing value in the data", "The labels are mixed up", "Too much dropout"]}),
    ("ordering", "Coding", "Bring the procedure into a sensible order.", [1, 3, 0, 2], "First the data, then a check of the program, then enough ability, and then generalising.", {"items": ["Make the network larger until the training data are learned well", "Look at the data with your own eyes", "Regularize until the validation is good as well", "Learn 20 examples by heart"]}),
    ("interview", "Intuition", "An interviewer asks: *\"Your model isn't learning. What do you do?\"* Write your answer, then tick the points you covered.",
     ["Look at the actual inputs and labels right in front of the model", "Check the initial loss against ln K", "Overfit a single small batch; if it fails, suspect the loss, the gradients, zero_grad or shapes", "Look at the learning rate, and at gradient / update ratios per layer", "Change one thing at a time, and compare with a simple baseline"], "Interviewers love this question, because you can't learn the answer by heart: it shows whether you've done it before. An order with reasons is worth more than a list of 20 tricks.", {}),
])

STARTER = '''import numpy as np


def gradient_check(loss, W, slope, count=10, h=1e-5, seed=0):
    """loss() calculates the loss with the current W. Returns the largest relative error between slope and measurement"""
    # TODO: choose `count` random places in W. For each one: measure the slope on both sides (change W in place,
    #       and afterwards put back the OLD value exactly), and compare it with slope at this place:
    #       |measured - slope| / max(|measured| + |slope|, 1e-6)
    pass


def one_batch(step, steps=200):
    """step() trains one step on always the same batch, and returns the loss"""
    # TODO: "explodes" if any loss isn't finite, or the last one is more than 3 times the first
    #       "learns" if the last one is below a tenth of the first, otherwise "stuck"
    pass


def vitals(weights, slopes, rate):
    # TODO: for each layer: rate * rms(slope) / rms(weights), as a list
    pass


def diagnose(train, new, expected):
    """train and new: lists with the loss after each epoch. expected: the first loss that it should have"""
    # TODO: check in THIS order, and return the first one that applies:
    #   "explodes"       something in train isn't finite, or the last value is more than twice the first
    #   "wrong start"    train[0] differs from expected by more than half of expected
    #   "doesn't learn"  the last training loss is above 0.9 times the first
    #   "overfits"       the last value of new is more than 1.2 times its smallest
    #   "not finished"   in the last quarter of the epochs, the training loss still fell by more than 0.05 * expected
    #                    (compare the last value with train[-1 - len(train) // 4])
    #   "healthy"        otherwise
    pass


# ---- the demo ----
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
RAW, X = X * 16, (X - X.mean()) / X.std()


class Patient:
    """Seven networks for digits. Six of them have a mistake. Which one?"""
    def __init__(self, k):
        g = np.random.default_rng(0)
        self.k, self.rate, self.g = k, 0.003 if k == 1 else 0.1, g
        self.X, self.y = (RAW if k == 2 else X), y.copy()
        if k == 3: self.y[:1200] = g.permutation(self.y[:1200])
        self.W = [(2 / a) ** 0.5 * s * g.normal(size=(a, b)) for a, b, s in ((64, 48, 1), (48, 48, 1), (48, 10, 0.1))]
        self.total = [0, 0, 0]

    def loss(self, j, slopes=False):
        H = [self.X[j]]
        for i, W in enumerate(self.W):
            z = H[-1] @ W
            H.append(np.maximum(0, z) if i < 2 else z)
        S = H[3] - H[3].max(axis=1, keepdims=True)
        P = np.exp(S) / np.exp(S).sum(axis=1, keepdims=True)
        loss = float(-np.log(P[np.arange(len(j)), self.y[j]] + 1e-12).mean())
        if not slopes: return loss
        D, out = (P - np.eye(10)[self.y[j]]) / len(j), [0, 0, 0]
        for i in (2, 1, 0):
            out[i] = H[i].T @ D
            D = D @ self.W[i].T * (1 if self.k == 4 else H[i] > 0)
        return loss, out

    def right(self):
        H = X[1200:] if self.k != 2 else RAW[1200:]
        for i, W in enumerate(self.W): H = H @ W if i == 2 else np.maximum(0, H @ W)
        return (H.argmax(axis=1) == y[1200:]).mean()

    def step(self, j):
        loss, d = self.loss(j, True)
        for i in range(3):
            if self.k == 5: self.total[i] = d[i] = self.total[i] + d[i]
            if not (self.k == 6 and i == 0): self.W[i] = self.W[i] - self.rate * d[i]
        return loss


ready = diagnose([1.0], [1.0], 1.0) and one_batch(lambda: 1.0) and vitals([np.ones(1)], [np.ones(1)], 1)
with np.errstate(all="ignore"):
    for k in range(7 if ready else 0):
        few, p = np.arange(20), Patient(k)
        error = gradient_check(lambda: p.loss(few), p.W[0], p.loss(few, True)[1][0])
        batch = one_batch(lambda: p.step(few))
        p, train, new, rng = Patient(k), [], [], np.random.default_rng(1)
        for epoch in range(25):
            train.append(p.loss(np.arange(1200))); new.append(p.loss(np.arange(1200, 1797)))
            if epoch == 6:
                before = [w.copy() for w in p.W]
                p.step(rng.integers(0, 1200, 64))
                pulse = vitals(before, [(a - b) / p.rate for a, b in zip(before, p.W)], p.rate)
            for _ in range(19): p.step(rng.integers(0, 1200, 64))
        print(f"patient {k}: first loss {train[0]:>6.2f} | gradient check {error:.0e} | one batch {batch:<8} | {diagnose(train, new, np.log(10)):<13} | pulse", " ".join(f"{v:.0e}" for v in pulse), f"| new digits {p.right():.0%}")
'''
M1 = """import numpy as np
_W = np.array([[1.0, -2.0], [3.0, 0.5]])
_loss = lambda: float((_W ** 3).sum())
_keep = _W.copy()
_r = gradient_check(_loss, _W, 3 * _W ** 2)
assert _r is not None, 'gradient_check returns nothing yet'
assert _r < 1e-6, 'the right slope should pass'
assert np.array_equal(_W, _keep), 'the weights have to be exactly as before afterwards'
assert abs(gradient_check(_loss, _W, 1.5 * _W ** 2) - 1 / 3) < 1e-6, 'a forgotten factor 2 gives a relative error of 1/3'
_s = 3 * _W ** 2; _s[1, 0] = 0
assert gradient_check(_loss, _W, _s, count=40) > 0.99, 'return the LARGEST error, and look at different places'
assert gradient_check(lambda: 7.0, _W, np.zeros((2, 2))) == 0, 'if both are 0, there is no error'"""
M2 = """import numpy as np
def _steps(f):
    n = [0]
    def step():
        n[0] += 1
        return f(n[0] - 1)
    step.n = n
    return step
assert one_batch(_steps(lambda t: 2.3 * 0.9 ** t)) is not None, 'one_batch returns nothing yet'
assert one_batch(_steps(lambda t: 2.3 * 0.9 ** t)) == 'learns'
assert one_batch(_steps(lambda t: 1.46 + 0.9 * 0.9 ** t)) == 'stuck'
assert one_batch(_steps(lambda t: 2.3 * 1.1 ** t)) == 'explodes'
assert one_batch(_steps(lambda t: np.nan if t == 50 else 0.0001 + 1 / (t + 1) ** 3)) == 'explodes', 'a nan in between counts as well'
_s = _steps(lambda t: 1.0); one_batch(_s, steps=17); assert _s.n[0] == 17, 'exactly `steps` steps'
_v = vitals([np.full((3, 4), 0.1), np.array([[3.0, 4.0]])], [np.full((3, 4), -0.002), np.zeros((1, 2))], 0.1)
assert _v is not None, 'vitals returns nothing yet'
assert np.allclose(_v, [0.002, 0]), 'rate * rms(slope) / rms(weights), for each layer'"""
M3 = """import numpy as np
_e = float(np.log(10))
_d = lambda t, n=None, e=_e: diagnose(list(t), list(n if n is not None else t), e)
_h = [2.3, 1.0, 0.5, 0.35, 0.3, 0.29, 0.285, 0.284]
assert _d(_h) is not None, 'diagnose returns nothing yet'
assert _d(_h) == 'healthy'
assert _d([2.3, 9.0, 80.0, float('nan')]) == 'explodes' and _d([2.3, 3.0, 5.0]) == 'explodes'
assert _d([23.0, 2.4, 0.9, 0.8, 0.8]) == 'wrong start'
assert _d([2.3, 2.3, 2.29, 2.28]) == "doesn't learn"
assert _d([2.3, 1.0, 0.4, 0.1, 0.02], [2.3, 1.2, 0.8, 0.9, 1.3]) == 'overfits'
assert _d([2.3, 2.1, 1.9, 1.7, 1.5, 1.3, 1.1, 0.9]) == 'not finished'
assert _d([23.0, 60.0]) == 'explodes', 'keep to the order'
assert _d([0.69, 0.5, 0.42, 0.41, 0.41], e=0.69) == 'healthy', 'use `expected`, and not always ln 10'"""

write_chapter(MODULE, "td-debugging", SLUG, "Debugging a Training Run", [
    ("overfit one batch", "Train on about 20 examples until the loss is near 0. If that fails, there's a mistake in the program."),
    ("gradient check", "Compare a calculated slope with one measured by tiny steps on both sides.", r"\frac{L(w + h) - L(w - h)}{2h}"),
    ("update ratio", "The size of one step divided by the size of the weights. About one thousandth is healthy.", r"\frac{\alpha\,\text{rms}(\nabla W)}{\text{rms}(W)}"),
    ("underfitting", "Even the training data aren't learned well: too little ability or too little training."),
    ("baseline", "A simple comparison (always the mean, a linear model, a human) that tells you whether a result is good."),
    ("bisection", "Find a mistake by always halving the changes in question."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, """
**Build a doctor's bag for networks.** You'll need it in every project.

1. `gradient_check`: measure, compare, and leave the weights exactly as they were.
2. `one_batch` and `vitals`: can it learn at all, and does every layer move?
3. `diagnose`: read two curves, and say what's wrong.

Then seven patients come into your surgery. One is healthy, and six have one mistake each. Only the output is visible. Write down a diagnosis for each of them *before* you look at the code of `Patient`. Three of them get the verdict *healthy* from `diagnose`, although they aren't. What gives each of them away?

(With one patient, the gradient check raises a false alarm: its slopes are right. The loss is so large there that the `1e-12` in the logarithm cuts it off, and then the measurement no longer sees any slope.)""", STARTER, [
    ("Measure the slope", "Gradient check with a clean return.", M1), ("One batch and the pulse", "Can it learn, and does every layer move?", M2), ("The diagnosis", "From two curves to a finding.", M3)]))
