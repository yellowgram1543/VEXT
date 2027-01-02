"""
Generates C2.5 "Regularization" (topics as in Goodfellow Ch. 7 and Géron Ch. 11, in our own words).

Run from the repo root (needs torch and scikit-learn for the measured tables):
    python3 scripts/content/training-deep-nets/c2_5_regularization.py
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
import torch.nn.functional as F  # noqa: E402

MODULE, SLUG = "training-deep-nets", "05-regularization"
pct = lambda v: f"{100 * v:.0f}%"


def fit(n=200, width=256, drop=0.0, decay=0.0, shift=False, noise=0.0, smooth=0.0, mix=0.0, wrong=0.0, epochs=60, seeds=8, stop=False):
    """Returns (right on the training data, right on new digits). With stop: the best moment, chosen on OTHER digits than those it's tested on."""
    X, y, Xt, yt = lab.digits(n)
    half = len(yt) // 2
    out = []
    for s in range(seeds):
        torch.manual_seed(s)
        net = lab.mlp(width=width, drop=drop)
        opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=decay)
        labels = y.clone()
        if wrong:
            m = torch.rand(len(y)) < wrong
            labels[m] = torch.randint(0, 10, (int(m.sum()),))
        best = (-1, 0)
        for _ in range(epochs):
            net.train()
            for j in torch.randperm(len(X)).split(32):
                x, t = X[j], F.one_hot(labels[j], 10).float()
                if shift:
                    dx, dy = torch.randint(-1, 2, (2,)).tolist()
                    x = torch.roll(x.reshape(-1, 8, 8), (dx, dy), (1, 2)).reshape(-1, 64)
                if noise:
                    x = x + noise * torch.randn_like(x)
                if mix:
                    lam = torch.distributions.Beta(mix, mix).sample()
                    p = torch.randperm(len(j))
                    x, t = lam * x + (1 - lam) * x[p], lam * t + (1 - lam) * t[p]
                loss = F.cross_entropy(net(x), t, label_smoothing=smooth)
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                ok = (net(Xt).argmax(1) == yt).float()
                best = max(best, (ok[:half].mean().item(), ok[half:].mean().item()))
        with torch.no_grad():
            out.append(((net(X).argmax(1) == labels).float().mean().item(), best[1] if stop else ok[half:].mean().item()))
    return np.mean(out, 0)


WAYS = (("nothing", {}), ("early stopping", dict(stop=True)), ("weight decay (λ = 5)", dict(decay=5)), ("dropout 0.5", dict(drop=0.5)), ("noise on the pictures", dict(noise=0.3)), ("shifting by one pixel", dict(shift=True)), ("label smoothing 0.1", dict(smooth=0.1)), ("mixup", dict(mix=0.4)), ("a small network (16 neurons)", dict(width=16)))
TABLE = []
for name, kw in WAYS:
    a, b = fit(**kw), fit(wrong=0.3, **kw)
    TABLE.append([name, pct(a[1]), pct(b[0]), pct(b[1])])
print("ways", *TABLE, sep="\n")
DROPS = [[f"{p:g}"] + [pct(v) for v in fit(drop=p, wrong=0.3)] for p in (0, 0.2, 0.5, 0.8)]
print("drops", *DROPS, sep="\n")
MORE = []
for n in (100, 200, 400, 1200):
    a, b = fit(n=n, wrong=0.3, epochs=40, seeds=5), fit(n=n, wrong=0.3, drop=0.5, epochs=40, seeds=5)
    MORE.append([f"{n:,}", pct(a[1]), pct(b[1])])
print("more", *MORE, sep="\n")
HEART = fit(wrong=1.0, epochs=100, seeds=3)
print("random labels", HEART)

assert 64 * 256 + 256 * 256 + 2560 == 84480 and near(200 * math.log2(10), 664, 1)
assert near((2 * 0.5 + 0) / 1, 1.0) and near(0.5 ** 10, 0.000977, 0.000001) and near(0.9 + 0.1 / 5, 0.92)
assert near(0.7 * 2 + 0.3 * 10, 4.4)

TRACE = """losses = [0.9, 0.7, 0.6, 0.65, 0.62, 0.66]
patience = 3
best, kept, waiting = 9.9, 0, 0
best, kept, waiting = 0.9, 1, 0
best, kept, waiting = 0.7, 2, 0
best, kept, waiting = 0.6, 3, 0
waiting = waiting + 1
waiting = waiting + 1
waiting = waiting + 1
stop = waiting >= patience"""

CODE_DROP = """import numpy as np
rng = np.random.default_rng(0)
A = np.array([2.0, 4.0, 1.0, 3.0])                            # the outputs of a layer
p = 0.5                                                       # share that's switched off
for _ in range(3):
    mask = (rng.random(4) >= p) / (1 - p)
    print('mask', mask, '-> passed on', A * mask, '  sum', (A * mask).sum())
many = [(A * (rng.random(4) >= p) / (1 - p)).sum() for _ in range(100_000)]
print(f'mean of the sum over 100,000 masks: {np.mean(many):.1f}   without dropout: {A.sum()}')

print('how unsteady does it get?')
for p in (0.1, 0.5, 0.9):
    s = [(A * (rng.random(4) >= p) / (1 - p)).sum() for _ in range(100_000)]
    print(f'  p = {p}: spread of the sum {np.std(s):.1f}')"""

CODE_HEART = """import numpy as np
from sklearn.datasets import load_digits
X, y = load_digits(return_X_y=True)
X = (X - X.mean()) / X.std()
rng = np.random.default_rng(0)
tosses = rng.integers(0, 10, 150)                             # labels by rolling dice: there's NOTHING to learn here

def train(labels, steps=400, rate=0.1):
    W1, W2 = (2 / 64) ** 0.5 * rng.normal(size=(64, 200)), (2 / 200) ** 0.5 * rng.normal(size=(200, 10))
    for t in range(steps):
        H = np.maximum(0, X[:150] @ W1)
        S = H @ W2
        P = np.exp(S - S.max(axis=1, keepdims=True)); P /= P.sum(axis=1, keepdims=True)
        D = (P - np.eye(10)[labels]) / 150
        W1, W2 = W1 - rate * X[:150].T @ ((D @ W2.T) * (H > 0)), W2 - rate * H.T @ D
    answer = lambda Z: (np.maximum(0, Z @ W1) @ W2).argmax(axis=1)
    return (answer(X[:150]) == labels).mean(), (answer(X[500:]) == y[500:]).mean()

for name, labels in (('real labels', y[:150]), ('labels by dice', tosses)):
    a, b = train(labels)
    print(f'{name:<15} right on the 150 training pictures: {a:.0%}   right on new ones: {b:.0%}')"""

CODE_WORK = """import numpy as np
from sklearn.datasets import load_digits
X, y = load_digits(return_X_y=True)
X = (X - X.mean()) / X.std()
rng = np.random.default_rng(1)
train, val, test = np.arange(200), np.arange(200, 500), np.arange(500, 1797)
known = np.where(rng.random(200) < 0.3, rng.integers(0, 10, 200), y[:200])      # 30% of the labels are wrong

def run(drop=0.0, decay=0.0, epochs=40, rate=0.05):
    rng = np.random.default_rng(0)
    W = [(2 / a) ** 0.5 * rng.normal(size=(a, b)) for a, b in ((64, 200), (200, 200), (200, 10))]
    V, history, best = [0 * w for w in W], [], (9, None, 0)
    score = lambda W, Z: np.maximum(0, np.maximum(0, Z @ W[0]) @ W[1]) @ W[2]
    def loss(W, Z, t):
        S = score(W, Z); S = S - S.max(axis=1, keepdims=True)
        return (np.log(np.exp(S).sum(axis=1)) - S[np.arange(len(t)), t]).mean()
    for epoch in range(1, epochs + 1):
        for j in np.array_split(rng.permutation(200), 6):
            A1 = np.maximum(0, X[j] @ W[0]); m1 = (rng.random(A1.shape) >= drop) / (1 - drop); A1 = A1 * m1
            A2 = np.maximum(0, A1 @ W[1]);   m2 = (rng.random(A2.shape) >= drop) / (1 - drop); A2 = A2 * m2
            S = A2 @ W[2]
            P = np.exp(S - S.max(axis=1, keepdims=True)); P /= P.sum(axis=1, keepdims=True)
            D3 = (P - np.eye(10)[known[j]]) / len(j)
            D2 = (D3 @ W[2].T) * m2 * (A2 > 0)
            D1 = (D2 @ W[1].T) * m1 * (A1 > 0)
            V = [0.9 * v + g for v, g in zip(V, (X[j].T @ D1, A1.T @ D2, A2.T @ D3))]
            W = [w * (1 - rate * decay) - rate * v for w, v in zip(W, V)]
        history.append(loss(W, X[val], y[val]))
        if history[-1] < best[0]: best = (history[-1], [w.copy() for w in W], epoch)
    right = lambda W: (score(W, X[test]).argmax(axis=1) == y[test]).mean()
    return right(W), right(best[1]), best[2]

print('                      at the end   at the best moment (by the validation loss)')
for name, kw in (('nothing', {}), ('dropout 0.5', dict(drop=0.5)), ('weight decay', dict(decay=0.02)), ('both', dict(drop=0.5, decay=0.01))):
    end, stopped, when = run(**kw)
    print(f'{name:<22} {end:>6.0%} {stopped:>10.0%}   (epoch {when})')"""

UNDERSTAND = [
    story("The Parrot", r"""
The helper has a parrot. For three weeks, he's been teaching it prices. "Masala chai!" he says, and the parrot screeches: "Fifteen!" "Ginger chai!" – "Eighteen!"

All forty dishes, without a single mistake. The helper is very proud.

Then a customer comes who wants *ginger chai without sugar*. The parrot is silent. It tilts its head. Then it calls out: "Fifteen! Eighteen! Good morning!"

"It knows everything by heart," says the niece, "and it doesn't understand anything."

"How was I supposed to notice that?" asks the helper. "It always got everything right!"

"Because you always asked it the same forty questions."

Meena wipes the counter. "With *you*, I did it differently. I sometimes took the list away. I covered up a word. I asked you in the middle of all the noise, and sometimes I said something wrong on purpose." She smiles. "You complained every time. But you never learned anything by heart." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
In the last four chapters, you learned how to make a network *learn*. Now comes the opposite problem: it learns too well. It remembers each example, with all its mistakes. Everything that works against this is called **[[regularization]]**. Six parts:

1. **The parrot:** how a network learns by heart, and how you notice.
2. **Early stopping:** the cheapest method of all.
3. **Weight decay:** hold the weights back.
4. **Dropout:** switch neurons off at random.
5. **Change the data:** more out of the same pictures.
6. **What helps most?** Measured, with surprises.

You need B1.3 (overfitting), C2.3 (AdamW) and C1.8. A good place for a break is after part 3."""),
    callout("u-gap", "key-idea", "Part 1: The parrot", r"""
A network with 256 neurons per layer has over 80,000 weights. If you give it 200 pictures, it has 400 numbers for each of them. It can simply remember them.

**The sign is the gap:** very good on the training data, and clearly worse on new data. This is called **[[overfitting]]** (B1.3).

**An experiment that frightened many people in 2017:** take pictures, and give them labels *by rolling dice*. There's nothing to be learned. And yet a large network gets 100% right on the training data. It's learned pure chance by heart.

From this follows a sentence that you should never forget: **a low training loss proves nothing at all.**

The strange thing is the other half: *the same* network, trained on *real* labels, also gets new pictures right. It could have learned them by heart, and it still found a rule. Regularization means: nudging it gently towards the rule."""),
    predict("u-prediction", "A network with 200 training pictures gets labels by rolling dice. How many of its training pictures will it get right after 100 epochs?", ["About 10%, because there's nothing to learn", "About 30%", "About 60%", "Practically all of them"], 3, rf"Measured: {pct(HEART[0])} on the training pictures, and {pct(HEART[1])} on new ones, so pure guessing. It can learn anything by heart."),
    worked("u-we-gap", "Read the curves", [
        ("Training falls, validation falls", "Everything's fine. Go on training."),
        ("Training falls, validation rises", "It's starting to learn by heart. From here on, regularization helps."),
        ("Both stay high", "It's not learning enough. Here, regularization would be *exactly the wrong thing*! A larger network, a better rate, longer training."),
        ("Validation is better than training", "No reason to panic. Dropout and augmentation make the training harder, and they're switched off in the examination."),
        ("The validation loss rises, but the accuracy does too", "The network gets more and more certain, also when it's wrong. A few very sure mistakes push the loss up. Look at both, and decide by what you need in the end.")],
        "First find out WHICH problem you have. Half of all the dropout layers in the world are in networks that weren't learning enough in the first place."),
    worked("u-we-room", "How much room is there for learning by heart?", [
        ("The network", r"64 inputs, two layers with 256 neurons, 10 outputs."),
        ("Count the weights", r"$64 \cdot 256 + 256 \cdot 256 + 256 \cdot 10 = 84{,}480$."),
        ("What has to be remembered?", r"200 labels, each of them one of 10. With a clever code, that's $200 \cdot \log_2 10 \approx 660$ bits."),
        ("The comparison", r"84,480 numbers with 32 bits each, for 660 bits. It's as if you had a whole library for one page of notes."),
        ("So why does it find a rule at all?", r"Because it starts from small random weights, and only changes as much as necessary. A rule that explains 50 pictures at once needs *less* change than 50 separate notes. The rule is found first, and the notes come later."),
        ("And that's why early stopping works", r"At the moment when the rule is there and the notes aren't yet.")],
        "Counting weights tells you what a network COULD do. What it does depends on the training."),
    quick("u-qc-wrong", "500 training pictures, and 20% of the labels are wrong. A network gets 100% of the *given* labels right. How many wrong labels has it learned by heart?", "100", r"$500 \cdot 0.2$. It's reproduced all the mistakes as well. Here, 100% is a bad sign!"),
    callout("u-early", "definition", "Part 2: Early stopping", r"""
At first, a network learns what many examples have in common. Only later does it get round to the peculiarities of single ones. So: **stop in between.**

**[[early stopping]]:** after each epoch, measure the validation loss. If it's the best so far, save a copy of the weights. If nothing has improved for `patience` epochs, stop, and go back to the saved weights.

It costs nothing, needs no changes to the network, and even saves time.

**Three conditions:**
- The validation data mustn't be the test data. You've *chosen* the moment with them, so their result is too good (B1.7).
- Copy the weights, and not just the reference to them (C3.2).
- Be careful together with a cosine schedule: the best moment is often only at the very end (C2.4)."""),
    worked("u-we-early", "Patience, by hand", [
        ("The validation losses", r"$0.90, \; 0.70, \; 0.60, \; 0.65, \; 0.62, \; 0.66$. Patience: 3."),
        ("Epochs 1 to 3", r"A new record each time. Save, and the waiting time is 0."),
        ("Epoch 4", r"$0.65$ isn't a record. Waiting: 1."),
        ("Epoch 5", r"$0.62$ is better than $0.65$, but not better than the *record* $0.60$. Waiting: 2."),
        ("Epoch 6", r"Waiting: 3. Stop. Go back to the weights of epoch **3**."),
        ("And if the patience had been 1?", r"We'd have stopped after epoch 4. Fine here. But with a wobbly curve such as $0.9, 0.7, 0.72, 0.5$, we'd have missed the best part.")],
        "Patience is an exchange: computing time against the risk of stopping too early. 5 to 20 epochs are usual."),
    callout("u-decay", "definition", "Part 3: Weight decay", r"""
You know it from ridge regression (B2.4) and from AdamW (C2.3): in each step, every weight shrinks by the share $\alpha\lambda$. A weight only stays large if the data ask for it again and again.

**Why does that help?** A network that wants to remember a single strange picture has to make a few weights very large, so that it can react to tiny differences. Small weights mean: *similar inputs, similar answers.* The function becomes smoother.

**How strongly?** Look at the product $\alpha \cdot \lambda \cdot \text{steps}$ (C2.3). With a short training, $\lambda = 0.01$ does practically nothing.

**In networks with normalization** (C2.6), weight decay has a different effect: there, the size of the weights doesn't change the output at all. It then works like a higher learning rate."""),
    worked("u-we-decay", "Why large weights are suspicious", [
        ("Two inputs that are nearly the same", r"$x_1$ and $x_2$ are the same measurement from two devices, with tiny differences. The target is $x_1$."),
        ("Solution A", r"$0.5 \cdot x_1 + 0.5 \cdot x_2$. Right, up to the small errors of measurement."),
        ("Solution B", r"$100 \cdot x_1 - 99 \cdot x_2$. Also right, as long as the two are equal."),
        ("New data: a small difference of 0.1", r"A is off by $0.05$. B is off by $9.9$!"),
        ("What does weight decay say?", r"Sum of the squares: $0.5$ for A, $19{,}801$ for B. So A wins by far.")],
        "With training data alone, you can't distinguish A from B. Weight decay brings in the additional opinion: 'when in doubt, the calmer solution'."),
    callout("u-dropout", "definition", "Part 4: Dropout", r"""
In each training step, switch off each neuron of a layer with the probability $p$: its output becomes 0. For each example and each step, the dice are rolled anew. This is called **[[dropout]]** (Geoffrey Hinton and others, 2012).

**Why does this help?** No neuron can rely on a certain other one being there. A conspiracy such as *"I recognise exactly this one picture, and you correct my mistake"* falls apart. Each one has to be useful *by itself*.

**A second way of looking at it:** with 100 neurons, there are $2^{100}$ different networks that arise when neurons are switched off. In each step, you train one of them, and all of them share their weights. At the end, you take the average of all of them: a *random forest* made of networks (B4.1).

**In the examination, dropout is switched off.** All the neurons are there."""),
    worked("u-we-drop", "Dropout, by hand", [
        ("The outputs of a layer", r"$(2, \; 4, \; 1, \; 3)$, and $p = 0.5$."),
        ("The dice", r"The second and third are switched off: $(2, \; 0, \; 0, \; 3)$."),
        ("Make up for it", r"Divide by $1 - p = 0.5$: $(4, \; 0, \; 0, \; 6)$."),
        ("Why?", r"*On average*, each neuron should deliver the same as without dropout. With the probability $\frac12$, it delivers $2 \cdot 2 = 4$, and otherwise 0. Mean: $2$ ✓."),
        ("On the way back", r"The same mask, with the same factor. Whoever was switched off gets no blame, and learns nothing in this step."),
        ("With $p = 0.1$", r"The factor is only $\frac{1}{0.9} = 1.11$, and it stays much calmer.")],
        "Divide during the TRAINING. Then you don't have to do anything in the examination. This is called inverted dropout, and everybody does it this way."),
    compare("u-table-drop", "How much dropout? (200 pictures, 30% of the labels wrong)", ["p", "Right on the training labels", "Right on new digits"], DROPS),
    worked("u-we-drop-table", "What does the table say about p?", [
        ("p = 0", "All the training labels are reproduced, including the wrong ones."),
        ("p = 0.2", "The same. Such a wide network easily makes up for this. Too little."),
        ("p = 0.5", "For the first time, it no longer manages to learn everything by heart. And exactly here, it's best on new digits."),
        ("p = 0.8", "Only a fifth of the neurons are there. Now it also learns the *right* things badly."),
        ("How do you find p?", "With three values: 0.1, 0.3, 0.5. And look at the training accuracy, too. It shows you from which side you're approaching the best value.")],
        "As with every method in this chapter: too little does nothing, and too much does harm. The best value depends on the amount and the quality of the data."),
    fill("u-fill", "Your turn: p = 0.2", [
        "A neuron delivers $8$.", (r"By which number is it divided if it stays on? $1 - 0.2 = \;?$", "0.8"), (r"So it delivers $\frac{8}{0.8} = \;?$", "10"), (r"On average: $0.8 \cdot 10 + 0.2 \cdot 0 = \;?$", "8")],
        "The mean is right again. But the single values jump between 0 and 10. That's the noise that prevents learning by heart."),
    pitfall("u-pitfall-drop", "More dropout is safer. I'll put 0.5 after every layer.", "Dropout also takes away from the network what it needs for learning. If the training loss itself is still high, dropout makes everything worse. And directly before the last layer or in narrow layers, 0.5 is often too much. Usual: 0.1 to 0.3, and 0.5 only for very wide layers with little data. In large language models with a huge amount of text, it's often 0."),
    callout("u-data", "definition", "Part 5: Change the data", r"""
The best medicine against learning by heart is more data. And if there aren't any more, make new ones out of the old ones. This is called **[[data augmentation]]**.

- **Pictures:** shift, turn a little, cut out, mirror, change the brightness.
- **Sound:** faster, slower, background noise.
- **Text:** leave words out, translate there and back.
- **Tables:** a little noise on the numbers. Otherwise difficult.

Each time the network sees a picture, it looks a little different. So there's nothing to learn by heart.

**The golden rule: the label has to remain right.** A mirrored cat is a cat. A mirrored *b* is a *d*. A 6 turned by 180° is a 9. And an X-ray picture that's been mirrored shows a heart on the wrong side.

**The second rule: the change has to occur in real life.** More about this in part 6."""),
    worked("u-we-mix", "Two tricks with the labels", [
        ("Label smoothing", r"Instead of $(0, 1, 0, 0, 0)$, you demand $(0.02, \; 0.92, \; 0.02, \; 0.02, \; 0.02)$: 10% is spread over all 5 classes. $0.9 + \frac{0.1}{5} = 0.92$."),
        ("What's that good for?", r"With a hard label, the scores would have to become infinitely large (A5.11). Now the network may be satisfied with 92%."),
        ("Mixup", r"Mix two examples: $0.7 \cdot \text{picture A} + 0.3 \cdot \text{picture B}$. And the labels as well: 70% *three*, 30% *eight*."),
        ("An example with one number", r"Values $2$ and $10$: $0.7 \cdot 2 + 0.3 \cdot 10 = 4.4$."),
        ("Does this make sense?", r"To a human, the picture looks strange. But the network learns to change its answer *smoothly* between two examples, and not to jump."),
        ("The share", r"Is drawn anew for each batch, from a beta distribution (A5.9). Usually close to 0 or 1, so that most pictures are hardly changed.")],
        "Both say the same thing to the network: don't be too sure."),
    viz("u-viz-beta", "How strongly does mixup mix?", "function-plot", {
        "x": {"min": 0.01, "max": 0.99, "label": "share of the first picture"}, "y": {"min": 0, "max": 4, "label": "how often (not normalised)"},
        "params": [{"name": "a", "min": 0.1, "max": 3, "step": 0.1, "value": 0.4, "label": "setting a"}],
        "functions": [{"expr": "(x*(1-x))^(a-1)*0.5", "label": "beta distribution", "color": PURPLE}],
        "instructions": "With a = 0.4, most pictures are nearly unmixed, and a few are half and half. What happens at a = 1, and what at a = 3? Most people use values between 0.2 and 0.4."}),
    compare("u-table-ways", "Part 6: What really helps? (200 training pictures, 60 epochs, mean of 8 runs)", ["Method", "Labels right: new digits", "30% wrong labels: training", "30% wrong labels: new digits"], TABLE),
    worked("u-we-ways", "Read this table like a detective", [
        ("With clean labels", r"Hardly any difference. The network learns everything by heart, and is *still* good on new digits. Learning by heart isn't bad in itself."),
        ("With 30% wrong labels", r"Now it matters. Without regularization, it learns the wrong labels by heart as well, and pays for it. Early stopping, dropout and strong weight decay help by several percentage points."),
        ("The training column", r"The methods that help are those that *don't* reach 100% there. About 73% would be ideal: all the right ones (and the wrong ones that are right by chance)."),
        ("Shifting makes it worse for clean labels!", r"All the digits in this data set are neatly in the middle. Shifted digits never occur in the test. So the network learns something that nobody asks for, with a picture of only 8 × 8 pixels."),
        ("The small network", r"Learns less by heart, and is still worst with clean labels. Making the network small is the clumsiest of all the methods."),
        ("Mixup and label smoothing", r"Don't help here. With large picture collections, they often do.")],
        "A method isn't good or bad. It fits a task, or it doesn't. So measure, with several random starts."),
    compare("u-table-more", "And simply more data? (30% wrong labels, 40 epochs)", ["Training pictures", "Without dropout", "With dropout 0.5"], MORE),
    worked("u-we-more", "What more data are worth", [
        ("Look at the first column", "With dirty labels and without dropout, it needs 1,200 pictures to get to where dropout gets with 200."),
        ("And at the rows", "Dropout helps in every row, by about 7 to 10 points. So it doesn't *replace* data. It makes better use of it."),
        ("Why do more data help against wrong labels?", "If 30% of all the threes are labelled wrongly, 70% still say *three*. With 120 threes, this majority is clear. With 10 threes, it's chance."),
        ("What would cleaning up cost?", "Checking 200 labels by hand: perhaps half an hour. With clean labels, the same network reaches over 90%, without any trick.")],
        "Before you spend three days on tuning, spend half an hour on the labels."),
    callout("u-pytorch", "note", "In PyTorch", r"""
- `nn.Dropout(0.3)` as a layer, and `net.train()` / `net.eval()` in the right places (C3.2).
- `torch.optim.AdamW(groups, weight_decay=0.1)`
- `F.cross_entropy(scores, y, label_smoothing=0.1)`
- `torchvision.transforms.v2`: `RandomCrop`, `RandomHorizontalFlip`, `ColorJitter` and many more, and `MixUp` and `CutMix` for whole batches.
- There's no early stopping. You write these eight lines yourself, or you take them from a library on top of PyTorch.

Augmentation takes place *while loading* the data, anew in each epoch (C3.3). Never for the validation and test data."""),
    callout("u-order", "key-idea", "In which order do you proceed?", r"""
1. **Get it to learn by heart first.** If the network can't even do that, something else is wrong (C2.9).
2. **Look at the data.** Wrong labels? Duplicates? Cleaning up often brings more than any method.
3. **More data,** if it's possible in any way.
4. **Augmentation** that fits the task.
5. **Early stopping,** because it's free.
6. **Weight decay and a little dropout.** Tune these two together, because they partly do the same thing.
7. Only at the very end: a smaller network.

Every method makes the training harder. So they *add up*: if you use all of them at once, you end up with a network that no longer learns anything."""),
    counter("u-counter", "Large networks don't have to be feared",
            "With 80,000 weights and 200 examples, the network MUST overfit. So I have to take a smaller one.",
            "That's what the textbooks used to say, and the table contradicts it: with clean labels, the large network is clearly better than the small one, although it knows every example by heart. Gradient descent prefers simple solutions among the many that fit, all by itself. In some experiments, the error on new data first rises with the size of the network and then falls again, below the old best value (double descent). Today's rule: take a network that's large enough, and then hold it back."),
    deeper("u-deeper", "Dropout as weight decay, certainty, and other ways to disturb", r"""
**Dropout in a linear model** can be calculated exactly. On average over all the masks, the squared error becomes: ordinary error $+ \frac{p}{1 - p}\sum_j w_j^2 \overline{x_j^2}$. That's ridge regression, in which each weight is punished according to the size of its input. So dropout adapts its strength to the data.

**How certain is the network?** If you leave dropout switched on in the examination and ask the same question 50 times, you get 50 answers. If they agree, the network is certain. This is called *Monte Carlo dropout*. It's a cheap hint, and not a proof.

**Why is dropout rare in image layers?** Neighbouring pixels are so similar that a switched-off value can simply be read off from its neighbours. There, whole regions or channels are switched off (*DropBlock*, `Dropout2d`). In very deep networks, whole layers are left out at random (*stochastic depth*).

**Dropout and batch normalization** (C2.6) don't go together well: dropout changes the variance in the training but not in the examination, and the normalization has stored the wrong one.

**SGD regularizes, too.** The noise of small batches, a high rate at the beginning, and stopping after a limited time all have an effect similar to that of the methods in this chapter. That's why the same network can generalise differently with a different optimizer."""),
    summary(["A large network can learn anything by heart, even pure chance. A low training loss proves nothing.", "First check which problem you have. If it isn't learning enough, regularization does harm.", "Early stopping: keep the weights of the best validation moment. Free, and often surprisingly good.", "Dropout: switch off randomly, divide by 1 − p. Only in training.",
             "Augmentation: the label has to stay right, and the change has to occur in real life.", "With dirty labels, regularization is worth a lot. With clean ones, often little. Measure."],
            [r"\text{dropout: } \frac{a \cdot m}{1 - p}, \; m \in \{0, 1\}", r"\text{smoothing: } (1 - s)\,t + \frac sK", r"\text{mixup: } \lambda x_1 + (1 - \lambda) x_2"]),
]

REINFORCE = ([
    trace_block("r-trace", "Early stopping, epoch by epoch", TRACE, ["The validation losses of six epochs.", "Three epochs without a record, and that's it.", "Before the start.", "Epoch 1: a record.", "Epoch 2: a record.", "Epoch 3: a record. These weights are kept.", "Epoch 4: 0.65 isn't better than 0.6.", "Epoch 5: 0.62 isn't either.", "Epoch 6.", "Stop, and back to epoch 3."], [(5, "kept"), (7, "waiting"), (8, "waiting")]),
    runnable("r-code-drop", "Dropout: right on average, unsteady in each step", CODE_DROP),
    runnable("r-code-heart", "Learn dice by heart", CODE_HEART, ("numpy", "scikit-learn")),
    runnable("r-code-work", "The way you'd do it at work: compare, with separate validation and test data", CODE_WORK, ("numpy", "scikit-learn")),
    spot("Find the flaw", [r"The network gets 99% right on the training data and 81% on the validation data.", r"After each epoch, the validation loss is measured, and the best weights are kept.", r"The best validation accuracy of 84% is written into the report as the quality to be expected.", r"The training is stopped after 10 epochs without improvement."], 2,
         r"The moment was *chosen* because the validation data looked especially good there. So the 84% is partly luck. With 100 epochs, you've taken the best of 100 attempts. The honest value comes from a third data set that hasn't decided anything: the test data. Often it's 1 to 3 points lower."),
    matching("Which method is it?", [("Neurons are switched off at random", "Dropout"), ("Each weight shrinks a little in each step", "Weight decay"), ("The pictures are shifted and mirrored", "Augmentation"), ("Two examples become one", "Mixup"), ("Demand 92% instead of 100%", "Label smoothing"), ("Go back to the best weights", "Early stopping")],
             "All of them make it harder for the network to believe a single example too much."),
    cards([("How do you recognise overfitting?", "A large gap between training and validation."), ("What do you do if the training loss itself is high?", "No regularization! A larger network, a better rate, longer training."), ("Dropout with p = 0.2: what happens to the values that stay?", "They're divided by 0.8, so that the mean stays the same."), ("What happens to dropout in the examination?", "It's switched off. No correction is necessary."),
           ("Two rules for augmentation?", "The label stays right, and the change occurs in real life."), ("Why isn't the best validation value an honest result?", "Because you chose the moment with it."), ("What helps most against overfitting?", "More and cleaner data.")]),
    explain("In 3–5 sentences, explain to a friend why it helps to switch off half of the neurons at random during the training.", "Without dropout, neurons can specialise together: a group learns to recognise one single training picture, and each one relies on the others. If in each step, a different half is missing, this no longer works. Each neuron has to find something that's useful by itself, whoever else is there. You can also see it as training very many small networks that share their weights, and whose average you use at the end. In the examination, all the neurons are there, and because the remaining values were divided by 1 − p in the training, the size of the numbers is right.",
            ["Neurons can't rely on certain others", "Each has to learn something useful by itself", "Like the average of many networks", "Switched off in the examination, corrected by 1 / (1 − p) in the training"]),
], practices([
    ("calculator", r"A layer gives $(3, \; 0, \; 6, \; 1, \; 2)$. Dropout with $p = 0.4$ switches off the third and the fifth. (a) What's passed on? (b) What would be passed on in the examination? (c) What's the mean and the variance of what the third neuron passes on, over many steps? (d) The next layer adds up all five with the weight 1. How large is the spread of this sum, if each is switched off independently?",
     r"""**(a)** Divide by $0.6$: $(5, \; 0, \; 0, \; 1.67, \; 0)$.

**(b)** $(3, 0, 6, 1, 2)$, unchanged.

**(c)** With the probability $0.6$: $\frac{6}{0.6} = 10$, otherwise 0. Mean $6$ ✓. Variance: $0.6 \cdot 100 - 36 = 24$. In general, $a^2 \cdot \frac{p}{1 - p} = 36 \cdot \frac{0.4}{0.6} = 24$ ✓.

**(d)** The variances add up: $\frac{0.4}{0.6} \cdot (9 + 0 + 36 + 1 + 4) = \frac23 \cdot 50 = 33.3$. Spread: $5.8$. And the sum without dropout is 12!

So the next layer gets a signal that's off by nearly half in each step. One sees: with only 5 neurons, this dropout would be much too strong. With 500 neurons, the sum would be 100 times as large, but its spread only 10 times."""),
    ("help", "A team is building a network that recognises whether a mole on the skin is dangerous. They use strong augmentation: turning by any angle, mirroring, changing the colours (hue up to ±30%), and cutting out a random quarter of the picture. The validation is good at 91%. But the doctors complain: in practice, it misses things. Which of the four changes do you find suspicious? What's the matter with the validation? What would you propose?",
     r"""**Turning and mirroring:** fine. A mole has no top and bottom, and it's just as dangerous when it's mirrored.

**Changing the colours by ±30%:** very suspicious! Colour is one of the most important signs: several colours next to each other, bluish or very dark places. If the hue is changed at random, the network learns that *colour doesn't matter*. The label doesn't remain right. At most, small changes in *brightness*, as they occur with different lamps.

**Cutting out a quarter:** suspicious as well. Two important signs are the irregular *edge* and the asymmetry. If only a quarter is visible, they may be missing, and the picture still says "dangerous". The network then learns to guess from healthy skin. Milder: cut out at least 80%, and always with the mole in it.

**What's the matter with the validation?** 91% is good *on pictures from the same source*. Possible reasons for the difference:
- The same patient (or the same mole, photographed twice) is in the training and in the validation.
- In practice, other cameras, other lamps, other skin colours.
- 91% of *what*? If 9% are dangerous, then "always harmless" is also right 91% of the time! For this task, one needs the **recall** for the dangerous ones.

**My proposal:**
1. First the numbers: recall and precision on dangerous moles, separately by camera and skin colour.
2. Collect the cases that were missed, and look at them with a doctor. What do they have in common?
3. Divide into training and validation by *patient*.
4. Show the doctors 50 augmented pictures: *\"Would you still give the same diagnosis?\"* Whatever they say no to is thrown out.

The fourth point takes an hour, and it's the best test for augmentation that I know."""),
    ("help", "Your network has 88% on the training data and 86% on the validation data. Your colleague says: *\"Overfitting! There's a gap. Let's increase dropout from 0.2 to 0.5, and weight decay as well.\"* What do you think? What would you do, and how would you find out who's right?",
     r"""**I'd do the opposite.** The gap is only 2 points. That's small. The real problem is the 88%: the network doesn't even get its *own training data* right. More regularization makes it even harder for it. Presumably, both numbers would fall.

**But be careful:** the 88% was presumably measured *with* dropout switched on. So the first thing: measure the training accuracy in examination mode. Perhaps it's 95%, and then the colleague has a point after all.

**What's the highest that's possible?** If human beings agree with each other in only 90% of the cases, then 86% is already close to the limit. So ask: how good is a human? This tells you how much there is to gain.

- Human 99%, training 88%: a gap of 11 points. *Not learning enough.* A larger network, less dropout, longer, a better rate.
- Training 88%, validation 86%: a gap of 2 points. *Learning by heart.* Little to gain here.

**How to find out who's right:** two runs. One with dropout 0 and without weight decay, and one with his proposal. If in the first one the training rises to 97% and the validation to 90%, the matter is settled. If the training rises to 97% and the validation falls to 84%, he was right: then there's the place where regularization is needed.

**In general:** first remove the larger of the two gaps. And it's normal that after this, the other one becomes the larger one. The work on a network is a constant back and forth between these two."""),
    ("help", "**An open problem. There's no recipe this time.** A farmers' cooperative wants to recognise plant diseases from mobile phone photos. There are 900 photos with 6 diseases, all of them taken by two experts, in the morning, in the same field. The network will be used by 2,000 farmers, with old phones, at noon, in the rain, in other regions. In the validation, it reaches 97%. Why don't you believe this number? Plan what you do with the data, with the network, and with the test, with a budget of two weeks.",
     r"""There isn't only one right answer. A good one contains these thoughts:

**1. Why I don't believe the 97%.** The validation photos are from the same two people, the same morning and the same field. So it answers the question: *"Does it also recognise further photos of this field?"* Nobody has asked that. Perhaps it doesn't even look at the disease: if disease C was photographed mainly in the left part of the field, where the soil is redder, then it recognises the *soil*.

A quick test: cover the leaf in the photos. If the network still gets 70% right, it's been looking at the background.

**2. The most important thing comes first: real test data (days 1 to 5).** Ask 20 farmers from different regions for 10 photos each, with their own phones, at any time of day. 200 photos, labelled by the experts. This set is *never* used for training. It'll presumably say 50 to 60%. That's depressing, and it's the first true number in the project.

**3. Augmentation that imitates this difference, and not just any.** Look at the farmers' photos: what's different? Brightness and hard shadows (noon), blur and JPEG errors (old phones), drops and reflections (rain), other distances. So exactly these. Turning and mirroring as well: a leaf has no fixed direction. *Careful with the colour:* yellow spots are a symptom. Change the brightness, and the white balance only slightly.

**4. The network.** With 900 photos, never from scratch. Take one that's been trained on millions of pictures, exchange the last layer, freeze the rest, and later release a few layers (C3.2, and the later part on computer vision). That's a stronger regularization than everything in this chapter put together. In addition, a little dropout before the last layer, and early stopping. For this, use validation data from *other* fields.

**5. Use the second week for more data, and not for more methods.** Another 400 photos from the farmers, this time for the training. I'd expect that this brings more than all the augmentation. A learning curve (with 100, 200, 400 of them) shows whether it's worth asking for more.

**6. What does the app do when it isn't sure?** *"I'm not sure. Please take a picture from closer up."* Or send it to an expert. A wrong diagnosis may cost a harvest, or lead to somebody spraying poison for nothing. And what about a leaf with a seventh disease, or a healthy one? Are there healthy leaves in the data at all? That's a question for day 1.

**7. Afterwards:** each photo that an expert corrects is a new training example, and just the kind that's missing.

If you thought of suitable augmentation, you've understood this chapter. If you went and got real test photos *first*, you've understood the job."""),
]))
assert near(0.6 * 100 - 36, 24) and near(2 / 3 * 50, 33.33, 0.01)

PRACTICE = (maths([
    (r"Dropout with $p = 0.75$. A neuron delivers $2$ and stays on. What's passed on in the training?", "8", 0.001, r"$\frac{2}{0.25}$"),
    (r"The same neuron in the examination?", "2", 0.001, "Dropout is switched off, and nothing is corrected."),
    (r"A layer with 200 neurons, $p = 0.3$. How many are switched off on average?", "60", 0.001, r"$200 \cdot 0.3$"),
    (r"Label smoothing with $0.2$ and 4 classes. Which target does the *right* class get?", "0.85", 0.001, r"$0.8 + \frac{0.2}{4}$"),
    (r"And a wrong one?", "0.05", 0.001, r"$\frac{0.2}{4}$"),
    (r"Mixup with $\lambda = 0.6$: a pixel is $5$ in the first picture and $10$ in the second one. What's its value?", "7", 0.001, r"$3 + 4$"),
    (r"Validation losses: $0.8, 0.5, 0.55, 0.45, 0.5, 0.6, 0.48$, patience 3. The weights of which epoch are kept?", "4", 0.001, r"$0.45$ is the record. Epochs 5, 6, 7 bring nothing better."),
    (r"3 neurons, $p = 0.5$. With which probability are all three switched off at once? (3 decimals)", "0.125", 0.0005, r"$0.5^3$"),
    (r"40% of the labels are replaced by a random one of 10 classes. What share of the labels is still right? (2 decimals)", "0.64", 0.001, r"$0.6 + 0.4 \cdot \frac{1}{10}$"),
]), coding([
    ("Write `patience_stop(losses, patience)`: go through the validation losses. Return the pair `(epoch whose weights are kept, epoch after which the training stops)`. The epochs count from 1. If it never stops early, the second number is the last epoch.",
     "def patience_stop(losses, patience):\n    # TODO\n    pass\n\nprint(patience_stop([0.9, 0.7, 0.6, 0.65, 0.62, 0.66, 0.1], 3))",
     "def patience_stop(losses, patience):\n    best, kept = float('inf'), 0\n    for epoch, loss in enumerate(losses, 1):\n        if loss < best:\n            best, kept = loss, epoch\n        elif epoch - kept >= patience:\n            return kept, epoch\n    return kept, len(losses)\n\nprint(patience_stop([0.9, 0.7, 0.6, 0.65, 0.62, 0.66, 0.1], 3))",
     "assert patience_stop([0.9, 0.7, 0.6, 0.65, 0.62, 0.66, 0.1], 3) is not None, 'nothing is returned yet'\nassert patience_stop([0.9, 0.7, 0.6, 0.65, 0.62, 0.66, 0.1], 3) == (3, 6)\nassert patience_stop([3, 2, 1], 1) == (3, 3)\nassert patience_stop([1, 1, 1], 2) == (1, 3), 'equal is not a record'\nassert patience_stop([5, 6, 4, 6, 6], 2) == (3, 5)",
     ["Keep the record and its epoch.", "The waiting time is `epoch - kept`."]),
    ("Write `shift(image, dx, dy)`: shift a picture (a list of rows) by `dx` to the right and `dy` down. What's pushed out is lost, and the gaps become 0. (Unlike `np.roll`, which brings it back in on the other side: that would be a picture that doesn't exist in real life.)",
     "def shift(image, dx, dy):\n    # TODO\n    pass\n\nprint(shift([[1, 2], [3, 4]], 1, 0))",
     "def shift(image, dx, dy):\n    h, w = len(image), len(image[0])\n    return [[image[r - dy][c - dx] if 0 <= r - dy < h and 0 <= c - dx < w else 0 for c in range(w)] for r in range(h)]\n\nprint(shift([[1, 2], [3, 4]], 1, 0))",
     "assert shift([[1, 2], [3, 4]], 1, 0) is not None, 'nothing is returned yet'\nassert shift([[1, 2], [3, 4]], 1, 0) == [[0, 1], [0, 3]]\nassert shift([[1, 2], [3, 4]], 0, 1) == [[0, 0], [1, 2]]\nassert shift([[1, 2], [3, 4]], -1, -1) == [[4, 0], [0, 0]], 'negative: to the left and up'\nassert shift([[1, 2, 3]], 5, 0) == [[0, 0, 0]]",
     ["At the place `(r, c)` stands what used to be at `(r - dy, c - dx)`.", "Check whether that's still inside the picture. Negative positions are allowed in Python, and they'd give the wrong number."]),
    ("Write `diagnose(human, train, val)`: three accuracies between 0 and 1. If the gap human − training is larger than the gap training − validation: `'learns too little'`. If it's the other way round: `'learns by heart'`. If both gaps are at most 0.02: `'fine'`.",
     "def diagnose(human, train, val):\n    # TODO\n    pass\n\nprint(diagnose(0.99, 0.88, 0.86))",
     "def diagnose(human, train, val):\n    bias, variance = round(human - train, 6), round(train - val, 6)\n    if bias <= 0.02 and variance <= 0.02:\n        return 'fine'\n    return 'learns too little' if bias > variance else 'learns by heart'\n\nprint(diagnose(0.99, 0.88, 0.86))",
     "assert diagnose(0.99, 0.88, 0.86) is not None, 'nothing is returned yet'\nassert diagnose(0.99, 0.88, 0.86) == 'learns too little'\nassert diagnose(0.99, 0.98, 0.80) == 'learns by heart'\nassert diagnose(0.90, 0.89, 0.88) == 'fine', 'close to what is possible'\nassert diagnose(0.90, 1.0, 0.85) == 'learns by heart'",
     ["Calculate both gaps first.", "Check for `'fine'` first."]),
]), concepts([
    ("Why is dropout switched off in the examination?", ["Because it's faster", "So that the answer doesn't depend on chance, and all the neurons help", "Because there are no slopes", "So that the weights get smaller"], 1, "In the examination, you want the best and always the same answer. The average of all the small networks is approximated by the complete one."),
    ("Photos of traffic signs are to be classified. Which augmentation is dangerous?", ["A little brighter or darker", "A little blurred", "Mirroring", "Shifting by a few pixels"], 2, "'Turn left' becomes 'turn right', but the label stays the same."),
    ("With clean labels, the network learns everything by heart, and is good on new data all the same. What follows from this?", ["A training accuracy of 100% isn't a problem in itself. Look at the validation", "The test data must be wrong", "The network is too small", "Dropout would certainly make it much better"], 0, "Gradient descent prefers simple solutions. What matters is only how good it is on new data."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Training 99%, validation 82%. What can help? Select all.", [0, 1, 3], "A larger rate or a longer training don't reduce the gap.", {"options": ["More training data", "Dropout", "Train for twice as long", "Early stopping", "A tenth of the weight decay"]}),
    ("numerical", "Numerical", r"Dropout with $p = 0.6$, and a neuron that delivers $4$ stays on. What's passed on in the training?", "10", r"$\frac{4}{0.4}$.", {"tolerance": 0.001}),
    ("true-false", "Theory", "If a large network gets 100% right on the training data, it's bound to be bad on new data.", 1, "False: on clean data, such networks are often excellent. Only the comparison with validation data tells you.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", "Label smoothing with 0.1 and 10 classes. Which target does a wrong class get? (2 decimals)", "0.01", r"$\frac{0.1}{10}$.", {"tolerance": 0.0001}),
    ("mcq", "Practical", "Training 71%, validation 70%, and a human gets 98%. What do you do?", 2, "It isn't even learning the training data. Regularization would make it worse.", {"options": ["Increase dropout", "Stop earlier", "A larger network, less regularization, a better rate", "More weight decay"]}),
    ("numerical", "Numerical", "Validation losses: 0.5, 0.4, 0.42, 0.41, 0.39, 0.45, 0.44. Patience 2. After which epoch does the training stop?", "4", "The record is in epoch 2. Epochs 3 and 4 bring nothing better. So the 0.39 is never seen.", {"tolerance": 0.001}),
    ("debugging", "Coding", "With this dropout, the network is worse in the examination than in the training. What's wrong?", 1, "In the training, the values are too small by the factor 1 − p on average. Divide by `1 - p`.", {"code": "def dropout(A, p, training):\n    if not training:\n        return A\n    return A * (rng.random(A.shape) >= p)", "options": ["It should also be on in the examination", "The division by 1 - p is missing", "It should be < p", "The mask has to be the same for all the examples"]}),
    ("interpretation", "Practical", "The validation loss has been rising since epoch 12, but the validation accuracy is still rising slowly. What's happening?", 3, "A few very sure mistakes push the loss up, while more examples are just about right.", {"options": ["A bug: that can't happen", "The data are mixed up", "The network is learning too little", "The network is getting too sure, also in its mistakes"]}),
    ("ordering", "Practical", "A new project with few pictures. Bring the steps into a sensible order.", [1, 3, 0, 2], "First honest test data and clean labels, then a network that can learn at all, and only then the fine-tuning.", {"items": ["Check whether the network can learn the training data", "Set aside test data and check the labels", "Fine-tune dropout and weight decay", "Choose a (pretrained) network"]}),
    ("interview", "Intuition", "An interviewer asks: *\"Your model has 99% training accuracy and 80% validation accuracy. What do you do?\"* Write your answer, then tick the points you covered.",
     ["Check the split first: leakage, duplicates, and whether both come from the same distribution", "More or cleaner data, and augmentations that keep the label valid", "Early stopping, weight decay, dropout, and how they work", "Transfer learning from a pretrained model when data is scarce", "Change one thing at a time, several seeds, and a separate test set for the final number"], "Ask back: how good is a human on this task? That shows that you know what the 80% is to be compared with.", {}),
])

STARTER = '''import numpy as np


def dropout(A, p, rng, training=True):
    # TODO: in training: switch each entry off with the probability p, and divide the others by 1 - p
    # Return the pair (result, mask). The mask already contains the factor 1 / (1 - p).
    # If not training (or p = 0): A unchanged, and a mask of ones
    pass


def dropout_back(blame, mask):
    # TODO: the way back. Who was switched off gets no blame
    pass


class EarlyStop:
    def __init__(self, patience=5, margin=0.0):
        self.patience, self.margin = patience, margin
        self.best, self.kept, self.when = float("inf"), None, None      # best loss, its weights, its number (from 1)
        # TODO: what else?

    def update(self, loss, params):
        # params is a list of arrays. An improvement is a loss smaller than best - margin. Then keep real COPIES of the weights
        # TODO: return True if the training should stop now: `patience` updates in a row without an improvement
        pass


def smooth_targets(y, classes, share):
    # TODO: a table (examples, classes): share / classes everywhere, and in addition 1 - share for the right class
    pass


def mixup(X, T, rng, a=0.2):
    # TODO: lam = rng.beta(a, a), and then other = rng.permutation(len(X))  (in this order!)
    # Return the mixed inputs and the mixed targets: lam * (this one) + (1 - lam) * (the other one)
    pass


# ---- the demo ----
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
X = (X - X.mean()) / X.std()
_r = np.random.default_rng(3)
known = np.where(_r.random(200) < 0.3, _r.integers(0, 10, 200), y[:200])      # 200 training pictures, 30% wrong labels


def scores(W, Z):
    return np.maximum(0, np.maximum(0, Z @ W[0]) @ W[1]) @ W[2]


def validation(W):
    S = scores(W, X[200:500])
    S = S - S.max(axis=1, keepdims=True)
    return float((np.log(np.exp(S).sum(axis=1)) - S[np.arange(300), y[200:500]]).mean())


def train(p=0.0, smooth=0.0, mix=False, stop=None, epochs=40, rate=0.05):
    rng = np.random.default_rng(0)
    W = [(2 / a) ** 0.5 * rng.normal(size=(a, b)) for a, b in ((64, 200), (200, 200), (200, 10))]
    V = [0 * w for w in W]
    for _ in range(epochs):
        for j in np.array_split(rng.permutation(200), 6):
            x, t = X[j], smooth_targets(known[j], 10, smooth)
            if mix:
                x, t = mixup(x, t, rng)
            A1, m1 = dropout(np.maximum(0, x @ W[0]), p, rng)
            A2, m2 = dropout(np.maximum(0, A1 @ W[1]), p, rng)
            S = A2 @ W[2]
            P = np.exp(S - S.max(axis=1, keepdims=True))
            D3 = (P / P.sum(axis=1, keepdims=True) - t) / len(j)
            D2 = dropout_back(D3 @ W[2].T, m2) * (A2 > 0)
            D1 = dropout_back(D2 @ W[1].T, m1) * (A1 > 0)
            V = [0.9 * v + g for v, g in zip(V, (x.T @ D1, A1.T @ D2, A2.T @ D3))]
            W = [w - rate * v for w, v in zip(W, V)]
        if stop is not None and stop.update(validation(W), W):
            break
    if stop is not None:
        W = stop.kept
    return float((scores(W, X[500:]).argmax(axis=1) == y[500:]).mean())


_ready = dropout(np.ones(2), 0.5, np.random.default_rng(0)) is not None and EarlyStop().update(1.0, [np.ones(1)]) is not None
if _ready and smooth_targets(np.array([0]), 2, 0.1) is not None and mixup(np.ones((2, 1)), np.ones((2, 2)), np.random.default_rng(0)) is not None:
    print(f"nothing             {train():.0%} right on new digits")
    print(f"dropout 0.5         {train(p=0.5):.0%}")
    stop = EarlyStop(patience=5)
    print(f"early stopping      {train(stop=stop):.0%}   (weights of epoch {stop.when})")
    print(f"label smoothing     {train(smooth=0.2):.0%}")
    print(f"mixup               {train(mix=True):.0%}")
    print(f"dropout + stopping  {train(p=0.5, stop=EarlyStop(patience=10)):.0%}")
'''
M1 = """import numpy as np
_g = np.random.default_rng(0)
_A = np.full((1000, 50), 3.0)
_r = dropout(_A, 0.25, _g)
assert _r is not None, 'dropout returns nothing yet'
_B, _m = _r
assert set(np.unique(_B)) == {0.0, 4.0}, 'either 0, or 3 / 0.75 = 4'
assert abs((_B == 0).mean() - 0.25) < 0.01 and abs(_B.mean() - 3) < 0.03, 'a quarter is switched off, and the mean stays the same'
assert np.array_equal(_A * _m, _B), 'the mask contains the factor 1 / (1 - p)'
assert np.all(_A == 3), 'A itself must not change'
assert len({tuple(r) for r in (_m[:20] > 0)}) == 20, 'each example gets its own dice'
_C, _n = dropout(_A, 0.25, _g, training=False)
assert np.array_equal(_C, _A) and np.all(_n == 1), 'in the examination, nothing happens'
assert dropout_back(_A, _m) is not None, 'dropout_back returns nothing yet'
assert np.array_equal(dropout_back(np.ones_like(_A), _m), _m)"""
M2 = """import numpy as np
_w = [np.array([1.0])]
_s = EarlyStop(patience=2)
_out = []
for _l in (0.9, 0.5, 0.6, 0.55):
    _w[0] += 1
    _out.append(_s.update(_l, _w))
assert _out[0] is not None, 'update returns nothing yet'
assert _out == [False, False, False, True], 'two updates in a row without an improvement: stop'
assert _s.best == 0.5 and _s.when == 2, 'the record was in update number 2'
assert _s.kept[0][0] == 3.0, 'the kept weights changed afterwards: you need copies'
_s = EarlyStop(patience=1, margin=0.1)
assert [_s.update(v, _w) for v in (1.0, 0.95)] == [False, True], 'an improvement has to be larger than the margin'
_s = EarlyStop(patience=2)
assert [_s.update(v, _w) for v in (3, 4, 2, 4, 1, 5, 5)] == [False] * 6 + [True], 'a record sets the waiting back to 0'"""
M3 = """import numpy as np
_t = smooth_targets(np.array([1, 0]), 4, 0.2)
assert _t is not None, 'smooth_targets returns nothing yet'
assert np.allclose(_t, [[0.05, 0.85, 0.05, 0.05], [0.85, 0.05, 0.05, 0.05]])
assert np.array_equal(smooth_targets(np.array([2]), 3, 0.0), [[0, 0, 1]])
_X, _T = np.arange(12.0).reshape(4, 3), np.eye(4)
_r = mixup(_X, _T, np.random.default_rng(5), 0.4)
assert _r is not None, 'mixup returns nothing yet'
_g = np.random.default_rng(5)
_l, _o = _g.beta(0.4, 0.4), _g.permutation(4)
assert np.allclose(_r[0], _l * _X + (1 - _l) * _X[_o]) and np.allclose(_r[1], _l * _T + (1 - _l) * _T[_o]), 'the same share and the same partner for inputs and targets'
assert np.allclose(_r[1].sum(axis=1), 1)"""

write_chapter(MODULE, "td-regularization", SLUG, "Regularization", [
    ("regularization", "Everything that keeps a model from learning the training data by heart."),
    ("overfitting", "Good on the training data, clearly worse on new data."),
    ("early stopping", "Keep the weights from the moment with the best validation loss, and stop if nothing improves any more."),
    ("dropout", "In each training step, switch off neurons at random, and divide the others by 1 − p.", r"\frac{a \cdot m}{1 - p}"),
    ("data augmentation", "Make new training examples by changing old ones in such a way that the label stays right."),
    ("label smoothing", "Demand a little less than 100% for the right class, so that the network doesn't get too sure.", r"(1 - s)\,t + \frac sK"),
    ("mixup", "Mix two examples and their labels in the same proportion."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, """
**Teach the parrot to think.** You have only 200 pictures, and nearly a third of the labels are wrong. A large network will learn all of them by heart, mistakes included, unless you do something about it.

1. `dropout` and `dropout_back`: switch off at random, there and back.
2. `EarlyStop`: remember the best moment.
3. `smooth_targets` and `mixup`: don't be too sure.

Then read the output. Which method helps most here? Then set the share of wrong labels (`0.3`) to `0`, and run it again. What's left of the differences? Write down what you'd tell somebody who says *\"dropout always helps\"*.""", STARTER, [
    ("Switch off", "Dropout, forwards and backwards.", M1), ("The best moment", "Early stopping with real copies.", M2), ("Not too sure", "Label smoothing and mixup.", M3)]))
