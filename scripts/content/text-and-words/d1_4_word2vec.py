"""
Generates D1.4 "Word2vec" (in our own words).

Run from the repo root (needs gensim and scipy, and the internet once, for the measured tables; takes about three minutes):
    python3 scripts/content/text-and-words/d1_4_word2vec.py
Check with scripts/content/verify_chapter.py.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from chapter_kit import *  # noqa: E402,F403
import lab  # noqa: E402
import numpy as np  # noqa: E402

MODULE, SLUG = "text-and-words", "04-word2vec"
REF = {}
exec(open(os.path.join(HERE, "solutions", SLUG + ".apply.py"), encoding="utf-8").read(), REF)
sig = lambda x: 1 / (1 + math.exp(-x))

# ---------- by hand ----------
assert len(REF["pairs"]("we drink hot masala chai".split(), 2)) == 14 and len(REF["pairs"]("we drink hot masala chai".split(), 1)) == 8
W, C = np.array([[1.0, 2.0]]), np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
L0 = REF["step"](W, C, 0, 0, [1, 2], 0.5)
assert near(sig(1), 0.731, 0.0005) and near(sig(2), 0.881, 0.0005) and near(sig(-1), 0.269, 0.0005) and near(L0, 2.75, 0.005)
assert np.allclose(W, [[1.269, 1.560]], atol=0.001) and np.allclose(C, [[1.134, 0.269], [-0.440, 0.119], [-1.134, -0.269]], atol=0.001)
S1 = C @ W[0]
L1 = -math.log(sig(S1[0])) - math.log(1 - sig(S1[1])) - math.log(1 - sig(S1[2]))
assert near(S1[0], 1.86, 0.005) and near(S1[1], -0.37, 0.005) and near(S1[2], -1.86, 0.005) and near(L1, 0.81, 0.005)
assert near(math.log(0.01 / (0.05 * 0.04)), 1.61, 0.005) and near(math.log(5), 1.61, 0.005)
assert near(10000 ** 0.75, 1000, 1e-6) and near(16 ** 0.75, 8, 1e-9) and near(math.sqrt(0.001 / 0.04), 0.158, 0.0005)
assert 50000 * 300 == 15_000_000 and 6 * 300 == 1800 and round(15_000_000 / 1800, -2) == 8300
assert near((0.6 * 0.8 + 0.8 * 0.6), 0.96, 1e-9)

chai, coffee, samosa = (np.array(v, float) for v in ((6, 3, 0, 1), (4, 2, 0, 0), (1, 0, 5, 4)))
cosine = lambda a, b: a @ b / np.linalg.norm(a) / np.linalg.norm(b)
assert chai @ coffee == 30 and chai @ samosa == 10 and near(cosine(chai, coffee), 0.99, 0.002) and near(cosine(chai, samosa), 0.23, 0.005)
soft = np.exp([3.0, 1.0, 0.0])
assert near(soft.sum(), 23.8, 0.01) and np.allclose(soft / soft.sum(), [0.844, 0.114, 0.042], atol=0.0005) and near(-math.log(0.844), 0.17, 0.005)

# ---------- measured ----------
NARROW, WIDE, COUNT, AGAIN = lab.word2vec(2), lab.word2vec(10), lab.counted(), lab.word2vec(2, 2)
TOKENS, VOCAB = sum(map(len, lab.books())), len(NARROW[0])
NEAR = [[f"*{w}*", ", ".join(lab.neighbours(NARROW, w, 5)), ", ".join(lab.neighbours(WIDE, w, 5))] for w in ("tea", "happy", "ship", "bank")]
AN = {k: lab.analogies(m) for k, m in (("n", NARROW), ("w", WIDE), ("c", COUNT))}
p0 = lambda v: f"{100 * v:.0f}%"
ANALOGY = [[f"*{kind}*", *[p0(v) for v in AN["n"][kind]]] for kind in lab.ANALOGIES]
METHOD = [[name, *[p0(AN[k][kind][0]) for kind in lab.ANALOGIES]] for name, k in (("Word2vec, window 2", "n"), ("Word2vec, window 10", "w"), ("Counted: shifted PMI + SVD", "c"))]
STABLE = lab.stable(NARROW, AGAIN)
words, V = NARROW
q = V @ (V[words.index("king")] - V[words.index("man")] + V[words.index("woman")])
for w in ("king", "man", "woman"):
    q[words.index(w)] = -9
ROYAL = [words[i] for i in np.argsort(-q)[:3]]
print(*NEAR, *ANALOGY, *METHOD, STABLE, ROYAL, TOKENS, VOCAB, sep="\n")
assert TOKENS == 2115378 and VOCAB == 6394 and "queen" not in ROYAL and 0.66 < STABLE < 0.74
assert "miserable" in lab.neighbours(NARROW, "happy", 2) and all(AN["n"][k][2] >= 0.6 for k in AN["n"]) and all(AN["c"][k][0] < AN["n"][k][0] for k in AN["n"])
assert AN["w"]["man : woman"][0] > AN["n"]["man : woman"][0] and AN["w"]["day : days"][0] < AN["n"]["day : days"][0]

MAP = {"food": (["tea", "breakfast", "dinner", "supper"], ORANGE), "days": (["monday", "tuesday", "saturday", "sunday"], BLUE), "sea": (["ship", "boat", "sail", "whale"], DARK), "family": (["sister", "brother", "father", "mother"], PURPLE)}
chosen = [w for ws, _ in MAP.values() for w in ws]
X = V[[words.index(w) for w in chosen]]
X = X - X.mean(axis=0)
U, S, Vt = np.linalg.svd(X, full_matrices=False)
XY = X @ Vt[:2].T
KEPT = float((S[:2] ** 2).sum() / (S ** 2).sum())
pos = dict(zip(chosen, XY.astype(float).round(3).tolist()))
# only the lowest point of each group carries a label, with all the names of the group. Otherwise, the names lie on top of each other
POINTS = [{"x": pos[w][0], "y": pos[w][1], "color": c, "radius": 5, **({"label": ", ".join(ws)} if w == min(ws, key=lambda v: pos[v][1]) else {})} for ws, c in MAP.values() for w in ws]
print("PCA keeps", KEPT, pos)

# ---------- code ----------
TRACE = """words = "we drink hot chai".split()
i = 2
center = words[i]
left = words[max(0, i - 2):i]
right = words[i + 1:i + 3]
pairs = [(center, w) for w in left + right]
n_pairs = len(pairs)
all_pairs = sum(min(4, j + 3) - max(0, j - 2) - 1 for j in range(4))"""

CODE_COUNT = """import numpy as np
from collections import Counter

text = ('asha drinks hot chai . ravi drinks hot coffee . dev eats one samosa . asha eats one biscuit . ravi drinks sweet chai . '
        'dev drinks sweet coffee . asha eats one pakora . ravi eats fresh samosa . dev eats fresh biscuit . chitra eats fresh pakora').split(' . ')
pairs = Counter()
for s in text:
    w = s.split()
    for i, a in enumerate(w):
        for b in w[max(0, i - 2):i] + w[i + 1:i + 3]:
            pairs[a, b] += 1

words = sorted({a for a, _ in pairs})
M = np.array([[pairs[a, b] for b in words] for a in words], float)      # each row: the company a word keeps
unit = M / np.linalg.norm(M, axis=1, keepdims=True)
S = unit @ unit.T
for w, other in (('chai', 'biscuit'), ('samosa', 'coffee'), ('drinks', 'eats')):
    order = [words[i] for i in np.argsort(-S[words.index(w)], kind='stable') if words[i] != w]
    print(f'{w:<8} most similar: {order[0]:<8} {S[words.index(w), words.index(order[0])]:.2f}    compared with {other}: {S[words.index(w), words.index(other)]:.2f}')
print('numbers per word:', len(words), ' of which are 0:', f'{(M == 0).mean():.0%}')"""

CODE_STEP = """import numpy as np
sigmoid = lambda x: 1 / (1 + np.exp(-x))

center = np.array([1.0, 2.0])
right = np.array([1.0, 0.0])                                 # a word that really stood next to it
wrong = np.array([[0.0, 1.0], [-1.0, 0.0]])                  # two words drawn at random
loss = lambda w, r, n: -np.log(sigmoid(r @ w)) - np.log(sigmoid(-(n @ w))).sum()

rate = 0.5
for step in range(4):
    print(f'step {step}: loss {loss(center, right, wrong):.3f}   right one {sigmoid(right @ center):.2f}   wrong ones {sigmoid(wrong @ center).round(2)}')
    e_right, e_wrong = sigmoid(right @ center) - 1, sigmoid(wrong @ center)       # prediction minus truth
    slope = e_right * right + e_wrong @ wrong
    right, wrong = right - rate * e_right * center, wrong - rate * np.outer(e_wrong, center)
    center = center - rate * slope

# check the slope with tiny steps, at a random place
rng = np.random.default_rng(0)
w, r, n = rng.normal(size=5), rng.normal(size=5), rng.normal(size=(3, 5))
exact = (sigmoid(r @ w) - 1) * r + sigmoid(n @ w) @ n
slow = np.array([(loss(w + 1e-5 * e, r, n) - loss(w - 1e-5 * e, r, n)) / 2e-5 for e in np.eye(5)])
print('slope right?', np.allclose(exact, slow))"""

CODE_WORK = """import numpy as np

# six vectors that somebody has given you. Check them before you build on them
words = ['chai', 'coffee', 'tea', 'samosa', 'cold', 'hot']
V = np.array([[2.0, 1.9, 0.1], [1.8, 2.1, 0.0], [6.1, 6.0, 0.4], [0.2, 0.3, 2.0], [1.0, -0.8, 0.9], [1.1, -0.7, 0.8]])
index = {w: i for i, w in enumerate(words)}

print('lengths:', dict(zip(words, np.linalg.norm(V, axis=1).round(1).tolist())))
U = V / np.linalg.norm(V, axis=1, keepdims=True)             # afterwards, the dot product is the cosine

def near(w, X):
    s = X @ X[index[w]]
    return [(words[i], round(float(s[i]), 2)) for i in np.argsort(-s) if words[i] != w][:2]

print('coffee, by dot product:', near('coffee', V))
print('coffee, by cosine:     ', near('coffee', U))
print('hot, by cosine:        ', near('hot', U), '<- opposites keep the same company!')

def vector(w):                                               # never let an unknown word crash the program
    return U[index[w]] if w in index else None

message = 'hot chai pls'.split()
known = [vector(w) for w in message if vector(w) is not None]
print(f'known words: {len(known)} of {len(message)}, mean vector of the message:', np.mean(known, axis=0).round(2))"""

UNDERSTAND = [
    story("The New Word on the Board", r"""
On Thursday, there's a word on the board that nobody knows. *Kahwa*, Meena has written, in white chalk.

"What's that?" asks Firoz.

"You'll find out," says Meena, and turns back to the stove.

Firoz sits down and listens. *"One hot kahwa, please,"* says somebody at the counter. A little later: *"Is there saffron in the kahwa?"* Then: *"My kahwa has gone cold,"* and a second person orders a kahwa *without sugar*.

"It's a drink," says Firoz to the niece. "You have it hot. It's something like chai, but finer. You can have it with sugar."

"Did Meena tell you?"

"Nobody told me. I only listened to what was said *around* it."

The niece puts down her pencil. "If I gave you all the sentences that people say here in a year," she says slowly, "and cut out one word each time..."

"Then I'd still know what it means," says Firoz. "Roughly. And now I'd like to try one." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
So far, each word was a column of its own, and *tea* was as far from *coffee* as from *Thursday* (D1.2). In this chapter, every word gets a list of numbers, a **vector**, and words with a similar meaning end up close together. Nobody has to explain the meaning to the computer. It comes from the company that a word keeps. There are five parts:

1. **From counting to predicting:** where does the meaning come from?
2. **Skip-gram:** a tiny network whose weights are the vectors, and why it's too expensive at first.
3. **Negative sampling:** the trick that makes it possible, with the gradient by hand.
4. **What makes the difference:** frequent words, the window, and what you find in the end.
5. **Judging:** neighbours, the famous sums with words, and a surprise about what's really happening.

You need the dot product and cosine similarity (A2.3), logistic regression (B2.5), and a little backpropagation (C1.6). A good place for a break is after part 3."""),

    callout("u-company", "definition", "Part 1: Words and their company", r"""
The linguist John Rupert Firth put it like this in 1957: *"You shall know a word by the company it keeps."* This is called the **[[distributional hypothesis]]**: words that occur in similar surroundings have similar meanings.

You can use this immediately. For each word, count which words stand close to it, say up to two places to the left or right. This range is the **[[context window]]**. The row of counts is already a vector! *chai* and *coffee* both stand next to *hot*, *drinks*, *sweet* and *cup*, so their rows are similar, and the cosine between them is high. And that's although *chai* and *coffee* perhaps never stand next to each other at all.

But these rows have three weaknesses:

- **They're long.** With 50,000 words, each vector has 50,000 numbers.
- **They're nearly empty.** Most words never meet.
- **Frequent words drown out everything.** *the* stands next to everybody, and tells you nothing.

**[[Word2vec]]** (Tomáš Mikolov and others, 2013) turns the question around. Don't count what stood next to a word, but *learn to predict* it, with only 100 to 300 numbers per word. Whoever can predict the company has understood something about the word."""),
    worked("u-we-count", "Who keeps the same company?", [
        ("*chai* and *coffee*: the dot product", r"$6 \cdot 4 + 3 \cdot 2 + 0 \cdot 0 + 1 \cdot 0 = 30$."),
        ("The lengths", r"*chai*: $\sqrt{36 + 9 + 0 + 1} = 6.78$. *coffee*: $\sqrt{16 + 4} = 4.47$."),
        ("The cosine", r"$\frac{30}{6.78 \cdot 4.47} = 0.99$. Nearly the same direction, although *chai* was counted more often."),
        ("*chai* and *samosa*", r"Dot product: $6 \cdot 1 + 1 \cdot 4 = 10$. The length of *samosa* is $\sqrt{1 + 25 + 16} = 6.48$. Cosine: $\frac{10}{6.78 \cdot 6.48} = 0.23$."),
        ("What was needed for this?", "Only counting. Nobody has said that two of them are drinks.")],
        "The cosine compares the mixture, and not the amount. That's why a rare word can be similar to a frequent one.",
        "How often did these words stand next to *hot*, *cup*, *crisp* and *plate*? *chai*: $(6, 3, 0, 1)$, *coffee*: $(4, 2, 0, 0)$, *samosa*: $(1, 0, 5, 4)$. Which two are similar?"),
    worked("u-we-window", "Which pairs does a sentence give?", [
        ("*we*, place 1", "To the right: *drink*, *hot*. That's 2 pairs: (we, drink), (we, hot)."),
        ("*drink*, place 2", "*we* | *hot*, *masala*: 3 pairs."),
        ("*hot*, in the middle", "*we*, *drink* | *masala*, *chai*: 4 pairs."),
        ("*masala* and *chai*", "3 and 2 pairs."),
        ("Together", r"$2 + 3 + 4 + 3 + 2 = 14$ pairs out of one short sentence, without anybody having written a single label.")],
        "The text provides the questions and the answers by itself. This is called self-supervised learning, and the largest language models learn in the same way.",
        "The sentence is *we drink hot masala chai*, and the window reaches two places in each direction. Each word is the centre once. How many pairs (centre, neighbour) does this give?"),
    quick("u-qc-pairs", "How many pairs (centre, neighbour) does *hot chai please* give with a window of 2?", "6", "Each of the three words sees both of the others."),

    callout("u-skipgram", "definition", "Part 2: Skip-gram", r"""
The task: you're given the word in the centre, and you have to guess a neighbour. For this, each word gets **two** vectors:

- $\mathbf{w}$, if it's the **centre**. These are the vectors we want in the end.
- $\mathbf{c}$, if it's a **neighbour**.

The dot product $\mathbf c \cdot \mathbf w$ is the score: how well do these two fit together? A softmax (B2.6) makes probabilities out of it:

$$P(\text{neighbour } c \mid \text{centre } w) = \frac{e^{\mathbf c \cdot \mathbf w}}{\sum_{v} e^{\mathbf v \cdot \mathbf w}}$$

This model is called **[[skip-gram]]**. It's a network with a single hidden layer and without any bend: the input is the number of a word, and the hidden layer is simply its row in a table (`nn.Embedding`, C3.2).

**Why do *chai* and *coffee* move close together?** Both have to give a high score to *hot*, *cup* and *drinks*. The easiest way to do this is to point in the same direction.

**Why two vectors per word?** A word hardly ever stands next to itself: *chai chai* is rare. With only one vector, the score of a word with itself would be $\|\mathbf w\|^2$, so always high.

The opposite direction exists as well: **[[CBOW]]** takes the *mean* of all the neighbours and predicts the centre. It's faster, and skip-gram is usually better for rare words."""),
    worked("u-we-softmax", "From two vectors to a probability", [
        ("The scores", r"*hot*: $1 \cdot 1 + 2 \cdot 1 = 3$. *plate*: $1 \cdot 1 + 2 \cdot 0 = 1$. *Monday*: $0$."),
        ("To the power of e", r"$e^3 = 20.09$, $\; e^1 = 2.72$, $\; e^0 = 1$. The sum is $23.80$."),
        ("Probabilities", r"*hot* $0.844$, *plate* $0.114$, *Monday* $0.042$."),
        ("If *hot* really stood there", r"The loss is $-\ln 0.844 = 0.17$. Small, because the model expected it."),
        ("What would training change?", "It turns the vector of *chai* a little towards *hot*, and away from the other two, in proportion to their probabilities.")],
        "For three words, this is quick. Now imagine the sum with 50,000 words.",
        r"The centre *chai* has the vector $(1, 2)$. As neighbours, *hot* has $(1, 1)$, *plate* $(1, 0)$, and *Monday* $(0, 0)$. How probable is each of them, if there are only these three?"),
    worked("u-we-cost", "Why nobody trains it like this", [
        ("One pair", r"For the sum in the denominator, you need the score of the centre with *all* the 50,000 words."),
        ("One dot product", r"300 multiplications."),
        ("Together", r"$50{,}000 \cdot 300 = 15$ million multiplications, for a single pair. And the way back costs about as much again."),
        ("How many pairs are there?", "With a billion words of text and a window of 5, about ten billion pairs."),
        ("The idea that helps", r"Don't ask: *which of the 50,000 words is it?* Ask only: *is this one real, or made up?* With one real neighbour and 5 made-up ones, that's $6 \cdot 300 = 1{,}800$ multiplications. More than 8,000 times fewer!")],
        "The softmax over the whole vocabulary is the most expensive part. Exchanging the question is a trick that you'll meet again in D4.5.",
        "The vocabulary has 50,000 words, and each vector has 300 numbers. What does the softmax cost for a single pair (centre, neighbour)?"),

    callout("u-negative", "definition", "Part 3: Negative sampling", r"""
For each real pair, draw $k$ words at random. These are the **[[negative samples]]**: they probably did *not* stand there. Then the model only has to solve yes-or-no questions, and that's logistic regression:

$$L = -\ln \sigma(\mathbf c \cdot \mathbf w) - \sum_{i=1}^{k} \ln \sigma(-\mathbf n_i \cdot \mathbf w)$$

The first part wants the real pair to get a high score, and the second part wants low scores for the invented ones.

**The gradient** is what you know from logistic regression: *prediction minus truth*, times the other vector. With $e_c = \sigma(\mathbf c \cdot \mathbf w) - 1$ and $e_i = \sigma(\mathbf n_i \cdot \mathbf w)$:

$$\frac{\partial L}{\partial \mathbf w} = e_c\,\mathbf c + \sum_i e_i\,\mathbf n_i, \qquad \frac{\partial L}{\partial \mathbf c} = e_c\,\mathbf w, \qquad \frac{\partial L}{\partial \mathbf n_i} = e_i\,\mathbf w$$

In each step, only $k + 2$ rows of the tables move, and all the others stay where they are. For small amounts of text, people take $k$ from 5 to 20, and for very large ones, 2 to 5 are enough."""),
    worked("u-we-step", "One step, all the numbers", [
        ("The scores", r"$\mathbf c \cdot \mathbf w = 1$, $\; \mathbf n_1 \cdot \mathbf w = 2$, $\; \mathbf n_2 \cdot \mathbf w = -1$."),
        ("As probabilities", r"$\sigma(1) = 0.731$, $\; \sigma(2) = 0.881$, $\; \sigma(-1) = 0.269$. So the model considers the invented $\mathbf n_1$ more real than the real neighbour!"),
        ("The loss", r"$-\ln 0.731 - \ln(1 - 0.881) - \ln(1 - 0.269) = 0.31 + 2.13 + 0.31 = 2.75$."),
        ("The errors", r"$e_c = 0.731 - 1 = -0.269$, $\; e_1 = 0.881$, $\; e_2 = 0.269$."),
        ("The slope for the centre", r"$-0.269\,(1, 0) + 0.881\,(0, 1) + 0.269\,(-1, 0) = (-0.538, \; 0.881)$."),
        ("One step with the rate 0.5", r"$\mathbf w = (1, 2) - 0.5\,(-0.538, 0.881) = (1.269, \; 1.560)$. In the same way: $\mathbf c = (1.134, 0.269)$, $\mathbf n_1 = (-0.440, 0.119)$, $\mathbf n_2 = (-1.134, -0.269)$."),
        ("Better?", r"The new scores are $1.86$, $-0.37$ and $-1.86$, and the loss is $0.81$ ✓.")],
        "Look at the movement: the centre has turned towards the real neighbour and away from n₁. Nothing else ever happens, billions of times.",
        r"The centre has $\mathbf w = (1, 2)$, the real neighbour $\mathbf c = (1, 0)$, and two words were drawn: $\mathbf n_1 = (0, 1)$ and $\mathbf n_2 = (-1, 0)$. Calculate the loss and one step with the learning rate 0.5."),
    viz("u-viz-loss", "The price of a score: for a real pair, and for an invented one", "function-plot", {
        "x": {"min": -5, "max": 5, "label": "score (dot product)"}, "y": {"min": 0, "max": 5, "label": "loss"},
        "functions": [{"expr": "log(1+exp(-x))", "label": "real neighbour", "color": PURPLE}, {"expr": "log(1+exp(x))", "label": "drawn at random", "color": ORANGE}],
        "params": [{"name": "s", "min": -4, "max": 4, "step": 0.1, "value": 1, "label": "score s"}],
        "points": [{"x": "s", "y": "log(1+exp(-s))", "label": "real"}, {"x": "s", "y": "log(1+exp(s))", "label": "random"}],
        "instructions": "Move the score. A real pair gets cheaper to the right, and an invented one to the left. Where do both cost the same?"}),
    fill("u-fill", "Your turn: one real pair, one invented one", [
        r"$\mathbf w = (2, 1)$, the real neighbour $\mathbf c = (0, 1)$, and one word that was drawn: $\mathbf n = (1, -2)$.", (r"Score of the real one: $\mathbf c \cdot \mathbf w = \;?$", "1"), (r"Score of the drawn one: $\mathbf n \cdot \mathbf w = \;?$", "0"), (r"Its error $e = \sigma(0) = \;?$", "0.5"), (r"First entry of the slope for $\mathbf n$: $e \cdot w_1 = \;?$", "1")],
        r"So $\mathbf n$ moves away from $\mathbf w$. With a score of 0, the model hasn't yet got an opinion: 50 to 50."),

    callout("u-tricks", "definition", "Part 4: Two small tricks with a large effect", r"""
**Which words are drawn?** If you drew them by frequency, you'd nearly always get *the* and *of*. If you drew all the words equally often, rare words would come up far too often. The authors tried it out and took the middle way: frequency to the power of $\frac34$.

$$P_\text{draw}(v) \propto \text{count}(v)^{0.75}$$

**Frequent words are partly skipped.** The pair (*the*, *chai*) says practically nothing, and it comes up all the time. So before the pairs are formed, each word in the text is thrown away with a certain probability. It's *kept* with

$$P_\text{keep}(v) = \min\left(1, \; \sqrt{\frac{t}{f(v)}}\right), \qquad t \approx 10^{-3} \text{ to } 10^{-5},$$

where $f(v)$ is the share of the word in the text. This is called **[[subsampling]]**. It makes the training faster and the vectors better. And since the words disappear *before* the window is laid over them, words that were further apart move into the same window."""),
    worked("u-we-tricks", "*the* and *saffron*", [
        ("Drawn by frequency", r"*the* would come up $\frac{10{,}000}{16} = 625$ times as often as *saffron*."),
        ("To the power of 0.75", r"$10{,}000^{0.75} = 1{,}000$ and $16^{0.75} = 8$."),
        ("The new ratio", r"$\frac{1{,}000}{8} = 125$. So *the* still comes up more often, but *saffron* gets a five times better chance."),
        ("And skipping?", r"*the* makes up 4% of the text, and $t = 0.001$: it's kept with the probability $\sqrt{\frac{0.001}{0.04}} = 0.158$. So about 84% of them disappear."),
        ("And *saffron*?", r"Its share is $0.00006$, which is less than $t$. It's always kept.")],
        "Both tricks say the same thing: the differences between frequent and rare words are so enormous that they have to be dampened.",
        "In a text, *the* occurs 10,000 times and *saffron* 16 times. How often are they drawn as negative samples, compared with each other? And how much of them is skipped?"),
    compare("u-table-near", "18 old books, 2.1 million words: the nearest neighbours with a narrow and with a wide window", ["Word", "Window 2", "Window 10"], NEAR),
    worked("u-we-near", "Look at the neighbours closely", [
        ("*tea*", "Meals. Nobody has ever told the model that one can eat and drink."),
        ("Narrow or wide?", "With a narrow window, you get words that could stand *in the same place*: *tea, breakfast, dinner, supper*. With a wide one, more often words from *the same scene*: *tea, cards*. The effect is small here, but it's well known."),
        ("*happy*", "Right next to it: *miserable* and *unhappy*! Opposites keep the same company. *I'm so happy* and *I'm so miserable* look the same from outside."),
        ("*ship*", "*pequod*. That's the name of the ship in *Moby Dick*, one of the 18 books. The vectors don't know the world. They know *these books*."),
        ("*bank*", "Meadow and slope: the bank of a river. There's no money in sight. In newspaper articles, it would be the other way round, and if both occur, they share one vector (D1.5).")],
        "Before you use any vectors, look up 20 words from your own field and read their neighbours. It takes five minutes, and you'll know more than from any number.",
        "Here are vectors that really were trained on old books. What have they learned, and what haven't they?"),
    viz("u-viz-map", f"16 words, pressed flat from 100 dimensions to 2 with PCA (only {100 * KEPT:.0f}% of the variance is left)", "geometry", {
        "range": {"x": [-0.9, 0.9], "y": [-0.9, 0.9]}, "showGrid": True, "points": POINTS}),

    callout("u-analogy", "definition", "Part 5: Sums with words", r"""
In 2013, one example travelled around the world: $\mathbf{king} - \mathbf{man} + \mathbf{woman}$ should give a point close to $\mathbf{queen}$. The idea is that the step from *man* to *woman* is an arrow, and that the same arrow leads from *king* to *queen*. Such a task is called an **[[analogy]]**: *man is to woman as king is to ...?*

It's calculated like this: normalise all the vectors to length 1, calculate $\mathbf b - \mathbf a + \mathbf c$, and look for the word with the highest cosine.

And then there's a small rule that's often only mentioned in passing: **the three given words aren't allowed as an answer.** We've tried out what happens without this rule."""),
    compare("u-table-analogy", "Analogies with our vectors (window 2), 310 tasks", ["Kind", "Right, with the rule", "Right, WITHOUT the rule", "Third word itself wins"], ANALOGY),
    worked("u-we-analogy", "What's left of the magic?", [
        ("With the rule", f"{ANALOGY[0][1]} to {ANALOGY[2][1]} are right, out of 6,394 possible words. That's far more than chance. So there really is something in the vectors."),
        ("Without the rule", f"For *day : days*, {ANALOGY[1][2]} are right. In {ANALOGY[1][3]} of the cases, the nearest word is the one you started from."),
        ("What does this mean?", r"The arrow $\mathbf b - \mathbf a$ is short. Whoever starts at *horse* and takes a tiny step is still at *horse*. The rule forbids this answer, and then the second nearest is often *horses*, which was already its neighbour."),
        ("And the king?", "With our books, *king − man + woman* gives: " + ", ".join(f"*{w}*" for w in ROYAL) + ". No *queen*, even with the rule. With billions of words from the news, it works."),
        ("So", "Analogies are a pretty demonstration, but a poor way to judge vectors.")],
        "A famous example has been chosen because it works. Always ask how often it works, and what was left out.",
        "Our vectors have solved 310 analogy tasks. How impressive is this really?"),
    worked("u-we-pmi", "The surprise: word2vec counts after all", [
        ("How surprising is a pair?", r"*tea* makes up 5% of the pairs as the centre, and *hot* 4% as the neighbour. If they had nothing to do with each other, they'd meet in $0.05 \cdot 0.04 = 0.2\%$ of the pairs. In fact, it's 1%."),
        ("The PMI", r"The **[[pointwise mutual information]]** is the logarithm of this ratio: $\ln\frac{0.01}{0.002} = \ln 5 = 1.61$. Above 0 means: more often than by chance."),
        ("What does the best score look like?", r"Omer Levy and Yoav Goldberg worked it out in 2014. If the vectors are long enough, and if negative words are drawn by plain frequency, then at the minimum: $\;\mathbf c \cdot \mathbf w = \text{PMI}(w, c) - \ln k$."),
        ("With numbers", r"For $k = 5$: $1.61 - 1.61 = 0$. The model is undecided for this pair, because five invented pairs are set against each real one."),
        ("So", r"All the scores together are a table $\mathbf W \mathbf C^\top$, and it approximates the table of the PMI values with only 100 numbers per word. That's a *low-rank approximation*, as in A3.6!")],
        "The neural network and the counting with a matrix decomposition are looking for the same thing. They only weight the mistakes differently.",
        "Of 1,000 pairs, 50 have the centre *tea*, 40 have the neighbour *hot*, and 10 have both. What does the finished word2vec model give as the score for this pair, with $k = 5$?"),
    compare("u-table-method", "Is it true? The same books, trained and counted (analogies, with the rule)", ["Method", *[f"*{k}*" for k in lab.ANALOGIES]], METHOD),
    callout("u-method", "note", "Theory and practice", r"""
With our books, the counted vectors are clearly behind, although the formula says that both are looking for the same thing. Why? The formula holds for the *exact* minimum and for long vectors. With 100 numbers, something has to be left out, and the two methods choose differently: word2vec takes care of the frequent pairs above all, while the decomposition treats every cell alike. In addition, the small settings (window, weighting, skipping) differ. People have shown that with careful settings, the gap becomes small, and it sometimes even turns around.

In the next chapter, you'll meet GloVe, which combines both ideas."""),
    pitfall("u-pitfall-seed", "The nearest neighbours of a word are a property of the language. So I can rely on them.",
            f"They also depend on chance. We've trained the same model twice on the same books, and only the random start was different. Of the 10 nearest neighbours of a word, the two models share just {10 * STABLE:.0f} on average. So never build an argument on a single list of neighbours. Train several times, and only believe what comes up again and again."),
    counter("u-counter-similar", "Similar isn't the same as interchangeable",
            "A high cosine means that two words mean the same. So I can replace one by the other, in a search, for example.",
            "A high cosine only means: the two occur in similar surroundings. This includes synonyms, but also opposites (happy and miserable), members of the same group (Monday and Tuesday), and causes and effects. If somebody searches for *hot drinks* and finds *cold drinks*, they won't be pleased. For Monday and Tuesday, mixing them up can even be expensive."),
    callout("u-traps", "warning", "Traps at work", r"""
**The same tokens as in the training.** If the vectors were trained with small letters, *Chai* is unknown (D1.1). Count how many of your words have a vector at all. Below about 90%, something's wrong.

**The dot product instead of the cosine.** The length of a vector also depends on how frequent the word is. For neighbours, normalise first.

**Too little text.** With a few thousand sentences of your own, the vectors will mostly be noise. Take ready-made ones, or train them further.

**Rare words have bad vectors.** They've only been moved a few times, and they're still close to where they started. Leave out words that occur fewer than 5 to 20 times.

**Mixing two models.** The axes have no meaning, and they're different in each training. The vector of *chai* from model A and that of *tea* from model B can't be compared, even if both have 300 numbers.

**Old texts, old views.** Our books are from the years around 1600 to 1920. What they say about women, servants and foreign countries is in the vectors. More about this in D1.5."""),
    deeper("u-deeper", "The other trick, sentences of music, and what the two tables are good for", r"""
**Hierarchical softmax.** Instead of drawing negative samples, the words can be sorted into a binary tree, with the frequent ones near the top. A word is then a path of yes-or-no decisions, and with 50,000 words, that's about 16 steps. The probabilities add up exactly to 1. Today, negative sampling is used nearly everywhere, because it's simpler.

**Noise-contrastive estimation.** Negative sampling is a simplified version of a statistical method (Gutmann and Hyvärinen, 2010) with which you can learn a real probability model without ever calculating the denominator. Word2vec leaves out a correction term. So its scores aren't probabilities any more, but for good vectors, this doesn't matter.

**Not only words.** All you need is a sequence in which neighbours have something to do with each other. Songs in a playlist, products in a shopping basket, places that are visited one after the other, or nodes on a random walk through a graph (A7.7, *node2vec*): each time, you get vectors in which similar things are close together. Many recommendations in shops began in this way.

**The second table.** After the training, most people throw the neighbour vectors $\mathbf C$ away. But they're useful: $\mathbf w_\text{chai} \cdot \mathbf c_\text{hot}$ asks *does it stand next to it?*, while $\mathbf w_\text{chai} \cdot \mathbf w_\text{coffee}$ asks *is it similar?* Some people add both tables.

**A sentence as the mean of its words** is a surprisingly strong baseline, above all if you first subtract the direction that all sentences have in common, and give frequent words a smaller weight. But *dog bites man* and *man bites dog* then have exactly the same vector."""),
    case_study(r"""
**It changed the field.** Before 2013, people designed features for each task by hand: endings, lists of words, dictionaries. Afterwards, nearly every model for texts began with a layer of ready-made word vectors, which had learned from billions of words, for free. Transfer learning (C3.2) had arrived in language.

**In each large language model,** the first layer is still such a table: one vector for each token. It's only no longer trained separately, but together with everything else. And the last layer does what skip-gram does: a dot product with each vector in the vocabulary, and then a softmax.

**Recommendations.** *Customers who looked at this also looked at ...* can be calculated as word2vec: a visit is a sentence, and a product is a word. This works for products that have never been bought together.

**Searching by meaning** (D4.4) is the same idea for whole paragraphs. And the contrastive training with real and invented pairs comes back there almost unchanged (D4.5).

**When are fixed word vectors still a good choice today?** If it has to be fast, run on a small device, and only needs a rough similarity: grouping search terms, finding related products, or a first version by this evening."""),
    summary(["Words that keep similar company get similar vectors. Nobody has to explain the meaning.", "Skip-gram predicts the neighbours from the centre, with two vectors per word. The full softmax is far too expensive.", "Negative sampling asks: real or invented? That's logistic regression, and the gradient is prediction minus truth, times the other vector.", "Neighbours include opposites and depend on the texts, the window, and the random start.",
             "Analogies only look so good because the given words are forbidden as an answer.", "At the minimum, the score is the PMI minus ln k: word2vec is a hidden low-rank approximation of a table of counts."],
            [r"L = -\ln \sigma(\mathbf c \cdot \mathbf w) - \sum_i \ln \sigma(-\mathbf n_i \cdot \mathbf w)", r"\frac{\partial L}{\partial \mathbf w} = (\sigma(\mathbf c \cdot \mathbf w) - 1)\,\mathbf c + \sum_i \sigma(\mathbf n_i \cdot \mathbf w)\,\mathbf n_i", r"\mathbf c \cdot \mathbf w \approx \text{PMI}(w, c) - \ln k"]),
]

# ---------- Reinforce ----------
assert near(-math.log(sig(0)) * 2, 1.386, 0.001) and near(math.log(0.02 / (0.1 * 0.05)), 1.386, 0.001) and near(math.log(4) - math.log(4), 0)
REINFORCE = ([
    trace_block("r-trace", "Which neighbours does a word have?", TRACE, ["Four words.", "The third place (counting begins at 0).", "The word in the centre.", "Up to two words to the left.", "Up to two to the right. Here, there's only one.", "The pairs for this centre.", "How many are they?", "And for all four centres together?"], [(2, "center"), (6, "n_pairs"), (7, "all_pairs")]),
    runnable("r-code-count", "Only counting: similar company, without any training", CODE_COUNT),
    runnable("r-code-step", "Four steps with negative sampling, and a check of the slope", CODE_STEP),
    runnable("r-code-work", "The way you'd do it at work: check vectors before you use them", CODE_WORK),
    spot("Find the flaw", [r"For a real pair, the loss contains $-\ln \sigma(\mathbf c \cdot \mathbf w)$.", r"For an invented pair, it contains $-\ln \sigma(-\mathbf n \cdot \mathbf w)$.", r"The slope with respect to $\mathbf n$ is $(\sigma(\mathbf n \cdot \mathbf w) - 1)\,\mathbf w$, because the truth is subtracted from the prediction.", r"In each step, only the centre, the neighbour and the drawn words move."], 2,
         r"Prediction minus truth is right, but for an invented pair, the truth is **0** and not 1. So the slope is $\sigma(\mathbf n \cdot \mathbf w)\,\mathbf w$. With the wrong sign, the model would pull invented pairs together."),
    matching("What is what?", [("The centre predicts its neighbours", "Skip-gram"), ("The mean of the neighbours predicts the centre", "CBOW"), ("Real or invented? instead of a softmax", "Negative sampling"), ("Throwing away many of the frequent words", "Subsampling"), ("How much more often than by chance do two words meet?", "PMI")],
             "The first two are models, the next two are tricks for the training, and the last one is the connection with counting."),
    cards([("Why do *chai* and *coffee* get similar vectors?", "They have to predict the same neighbours."), ("Why does each word have two vectors?", "One for its role as the centre, one as a neighbour. A word hardly ever stands next to itself."), ("What does the full softmax cost?", "A dot product with every word of the vocabulary, for each single pair."), ("What's the gradient for a drawn word?", r"$\sigma(\mathbf n \cdot \mathbf w)\,\mathbf w$: it moves away from the centre."),
           ("Why are *happy* and *miserable* close together?", "Opposites keep the same company."), ("Which answer is forbidden with analogies?", "The three given words. Without this rule, the third word itself mostly wins."), ("What do the axes of the vectors mean?", "Nothing. Each training has its own, so never mix two models."), ("What's word2vec secretly calculating?", "A low-rank approximation of the PMI table, shifted by ln k.")]),
    explain("In 3–5 sentences, explain to a friend how a computer can find out that *chai* and *coffee* are related, although nobody has told it.", "It reads a lot of text and looks at the words that stand around each word. Chai and coffee both stand next to hot, cup, drink and sugar. The model gives each word a list of numbers and adjusts them until they can predict these neighbours. Since both words have to predict nearly the same neighbours, they end up with nearly the same numbers. But the same happens with opposites such as hot and cold, because they're used in the same places, too.",
            ["The surroundings of the words are compared", "Each word has a vector that predicts its neighbours", "The same neighbours lead to similar vectors", "A limit, such as opposites"]),
], practices([
    ("calculator", r"(a) At the start, all the neighbour vectors are 0. What's the loss for one real pair and $k$ invented ones? Calculate it for $k = 1$ and $k = 5$. (b) The centre is $\mathbf w = (1, 1)$, the real neighbour $\mathbf c = (0, 0)$, and the only drawn word $\mathbf n = (0, 0)$. Calculate one step with the rate $1$, for all three vectors. (c) In which direction does $\mathbf w$ move in the *second* step? (d) *chai* makes up 10% of the centres, *cup* 5% of the neighbours, and the pair 2% of all the pairs. What score does the finished model give, with $k = 4$?",
     r"""**(a)** All the scores are 0, and $\sigma(0) = 0.5$. So each of the $k + 1$ questions costs $\ln 2 = 0.693$. For $k = 1$: $1.386$. For $k = 5$: $4.16$. If your program begins with a different value, something's wrong (C2.9)!

**(b)** $e_c = 0.5 - 1 = -0.5$ and $e_n = 0.5$.

- Slope for $\mathbf w$: $-0.5\,(0, 0) + 0.5\,(0, 0) = (0, 0)$. The centre doesn't move.
- $\mathbf c = (0, 0) + 0.5\,(1, 1) = (0.5, 0.5)$
- $\mathbf n = (0, 0) - 0.5\,(1, 1) = (-0.5, -0.5)$

**(c)** Now the scores are $1$ and $-1$. $e_c = -0.269$ and $e_n = 0.269$. Slope: $-0.269\,(0.5, 0.5) + 0.269\,(-0.5, -0.5) = (-0.269, -0.269)$. So $\mathbf w$ moves in the direction $(1, 1)$: towards the real neighbour and away from the invented one.

If *both* tables were 0 at the start, nothing would ever move. That's why one of them has to begin with random numbers (C2.1).

**(d)** $\text{PMI} = \ln\frac{0.02}{0.1 \cdot 0.05} = \ln 4 = 1.386$. Minus $\ln 4$: $0$."""),
    ("search", r"A shop for spices has trained word vectors on its 8,000 product descriptions. For *cardamom*, the nearest neighbours are: *cinnamon, clove, 100g, organic, cardamon, bestseller*. For *vegan*: *meat, contains, milk, free*. The team wants to use them to suggest similar products. Go through the neighbours one by one. What has the model learned, what's the danger, and what would you change?",
     r"""**cardamom**
- *cinnamon, clove*: very good. Spices that are described in the same way.
- *100g, organic, bestseller*: words of the shop, and not of the spice. They stand in nearly every description. They'd have to be skipped more strongly, or removed before the training.
- *cardamon*: a misspelling. Nice that the model notices it! Correct it in the data (D1.1), and use this trick to find other misspellings.

**vegan**
- *meat, contains, milk, free*: these are the surroundings of *vegan* itself: *contains no meat, free from milk*. The model doesn't know that *vegan* means the *opposite*.

**The danger.** If *similar to vegan* leads to products with meat or milk, this isn't only embarrassing. For somebody with an allergy, it can be dangerous. Whatever concerns ingredients must never be decided by similarity, but by a field in the database.

**What I'd change**
1. Don't train on descriptions, but on *visits*: which products did people look at one after the other? Then a product is a word, and a visit is a sentence. This answers the real question.
2. 8,000 descriptions are very little text. Ready-made vectors, trained further with the shop's texts, would be better.
3. Train three times with different random starts, and only keep neighbours that come up each time.
4. Judge it: for 50 products, let somebody from the shop mark good and bad suggestions, and compare with a simple rule (*same category, similar price*). Perhaps the rule is enough."""),
    ("help", r"A colleague writes his own word2vec. The loss falls nicely, but in the end, *all* words are similar to each other: nearly every cosine is above 0.95. Think about which mistakes could lead to this. Name at least three, and say how you'd check each one.",
     r"""If everything is similar, all the vectors point in the same direction. Nothing is pushing them apart.

**1. The negative samples are missing, or have the wrong sign.** With only real pairs, the cheapest solution is: give everybody the same long vector, and all the scores are high. *Check:* print the mean score of the invented pairs. It should fall below 0 during the training.

**2. The same negative samples every time.** If the random generator is started again in each step, it always draws the same five words. *Check:* count how often each word was drawn. This should fit the frequency to the power of 0.75.

**3. Frequent words aren't skipped.** Then nearly all the pairs contain *the*, *of* and *and*, and every centre has to predict the same neighbours. *Check:* which are the 20 most frequent neighbours in the pairs?

**4. He's comparing the wrong table,** or the start was $+$ random numbers between 0 and 1. Then all the vectors begin in the same corner. *Check:* the mean of the whole table at the start should be about 0.

**5. Too little training,** and a common direction that all words share. This happens even in good models. *Check:* subtract the mean vector from all the vectors, and look at the cosines again. If the neighbours are sensible now, everything was all right.

**The quickest test of all:** a tiny made-up language, in which you *know* who belongs together, as in the Apply part of this chapter. If it doesn't work there, it's the program. If it does, it's the data."""),
    ("help", "**An open problem. There's no recipe this time.** A historian has 200 years of letters and newspapers from one city, about 30 million words, and wants to know how the meaning of words has changed: *computer* was once a person who calculates, and *awful* once meant full of awe. How would you use word vectors for this? What has to be done so that two periods can be compared at all? How do you tell a real change from chance?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. One model per period.** Say, 20 years each. That's about 3 million words per model, a little more than in this chapter. Words that occur fewer than 50 times in a period aren't judged.

**2. The vectors can't be compared directly.** The axes are different in each training. Two ways out:
- *Turn one space onto the other.* Look for the rotation (A2.6) that brings as many words as possible on top of each other, calculated from words that hardly change, such as numbers, days and family members. Then measure the cosine between *awful* (1820) and *awful* (1920).
- *Compare the neighbours,* and not the vectors. Which 20 words stand around *awful* in each period? This needs no rotation, and a historian can read it straight away.

**3. Chance.** Our two models with a different random start shared only 7 of 10 neighbours, *on the same text*. So train each period five times. A change only counts if it's clearly larger than the differences within one period.

**4. Test with something you know.** Mix up the sentences of all the periods at random, and run everything again. Now there mustn't be any change! Whatever still *changes* is a mistake of the method. And check 10 words whose history is known.

**5. It isn't always the meaning.** Perhaps the sources have changed: letters in 1820, and newspapers in 1920. Then *everything* seems to shift. Compare letters with letters. Spelling has changed, too, and old scans have reading errors.

**6. Several meanings.** *Cell* in 1820 is a room, and in 1960 also something in biology and in a battery. The single vector moves *in between* them. So don't only look at the number, but read 30 sentences from each period.

**7. What the computer delivers** is a list of 50 suspicious words. What has happened to them, and why, is what the historian finds out."""),
]))

# ---------- Practice ----------
assert len(REF["pairs"](list("abcdef"), 1)) == 10 and near(81 ** 0.75, 27, 1e-9) and near(math.sqrt(0.0001 / 0.01), 0.1, 1e-9)
assert near(-math.log(sig(2)), 0.127, 0.0005) and near(math.log(8) - math.log(2), 1.386, 0.001)
PRACTICE = (maths([
    (r"A sentence has 6 words, and the window reaches 1 place in each direction. How many pairs (centre, neighbour) are there?", "10", 0.001, "The words at the two edges have fewer neighbours than the others."),
    (r"The vocabulary has 20,000 words, and each vector has 100 numbers. How many *million* numbers does word2vec learn, with both tables?", "4", 0.001, "Each word has one row in the table for the centre, and one in the table for the neighbours."),
    (r"$\mathbf w = (1, 3)$ and $\mathbf c = (2, -1)$. What's the score?", "-1", 0.001, "The score is the dot product."),
    (r"A real pair has the score $2$. What does it add to the loss? (3 decimals)", "0.127", 0.001, r"$-\ln \sigma(s)$"),
    (r"An invented pair has the score $0$. What's its error, prediction minus truth?", "0.5", 0.001, "What does the sigmoid give for 0, and what's the truth for an invented pair?"),
    (r"At the start, all the scores are 0, and $k = 3$. What's the loss for one real pair with its negative samples? (2 decimals)", "2.77", 0.01, r"Each yes-or-no question costs the same when the model is undecided. How many questions are there?"),
    (r"*chai* occurs 81 times and *kahwa* once. How many times as often is *chai* drawn as a negative sample, with the power $0.75$?", "27", 0.001, "Raise the ratio of the two counts to the power."),
    (r"A word makes up 1% of the text, and $t = 0.0001$. With what probability is each occurrence kept?", "0.1", 0.001, r"$\sqrt{\frac{t}{f}}$"),
    (r"Two words meet 8 times as often as chance would expect, and $k = 2$. What score does the finished model give, according to Levy and Goldberg? (2 decimals)", "1.39", 0.005, r"The PMI is the logarithm of the ratio. Then subtract $\ln k$."),
]), coding([
    ("Write `company(text, word, window)`: count which words stand at most `window` places to the left or right of each occurrence of `word`. Return a dictionary from the neighbour to its count. Split the text at the spaces.",
     "def company(text, word, window):\n    # TODO\n    pass\n\nprint(company('hot chai and sweet chai', 'chai', 1))",
     "def company(text, word, window):\n    w = text.split()\n    count = {}\n    for i, x in enumerate(w):\n        if x == word:\n            for y in w[max(0, i - window):i] + w[i + 1:i + 1 + window]:\n                count[y] = count.get(y, 0) + 1\n    return count\n\nprint(company('hot chai and sweet chai', 'chai', 1))",
     "_r = company('hot chai and sweet chai', 'chai', 1)\nassert _r is not None, 'nothing is returned yet'\nassert dict(_r) == {'hot': 1, 'and': 1, 'sweet': 1}\nassert dict(company('hot chai and sweet chai', 'chai', 2)) == {'hot': 1, 'and': 2, 'sweet': 2}, 'is the window cut off correctly at the edges? A negative index would begin at the end of the list'\nassert dict(company('chai chai', 'chai', 1)) == {'chai': 2}, 'the second chai is a neighbour of the first one'\nassert dict(company('tea', 'chai', 3)) == {}",
     ["`max(0, i - window)` prevents negative places.", "A slice that goes beyond the end is simply shorter."]),
    ("Write `loss(w, c, negatives)` with NumPy: the loss of negative sampling for the centre `w`, the real neighbour `c` (both are vectors), and a table `negatives` with one vector per row. Round to 4 decimals.",
     "import numpy as np\n\ndef loss(w, c, negatives):\n    # TODO\n    pass\n\nprint(loss(np.array([1.0, 2.0]), np.array([1.0, 0.0]), np.array([[0.0, 1.0], [-1.0, 0.0]])))",
     "import numpy as np\n\ndef loss(w, c, negatives):\n    good = np.logaddexp(0, -(c @ w))\n    bad = np.logaddexp(0, negatives @ w).sum()\n    return round(float(good + bad), 4)\n\nprint(loss(np.array([1.0, 2.0]), np.array([1.0, 0.0]), np.array([[0.0, 1.0], [-1.0, 0.0]])))",
     "import numpy as np\n_w, _c, _n = np.array([1.0, 2.0]), np.array([1.0, 0.0]), np.array([[0.0, 1.0], [-1.0, 0.0]])\nassert loss(_w, _c, _n) is not None, 'nothing is returned yet'\nassert abs(loss(_w, _c, _n) - 2.7535) < 2e-3, 'this is the worked example'\nassert abs(loss(np.zeros(3), np.ones(3), np.ones((5, 3))) - 4.1589) < 2e-3, 'all the scores are 0: six times ln 2'\n_r = loss(np.array([1000.0]), np.array([-1.0]), np.array([[-1.0]]))\nassert abs(_r - 1000) < 1e-6, 'for extreme scores, the sigmoid becomes 0 and its logarithm infinite. Use np.logaddexp(0, x)'",
     [r"$-\ln \sigma(s) = \ln(1 + e^{-s})$", "`np.logaddexp(0, x)` calculates $\\ln(1 + e^x)$ without overflow (A7.2)."]),
    ("Write `pmi(pairs)`: `pairs` is a list of pairs (centre, neighbour). Return a dictionary from each pair that occurs to its PMI (natural logarithm), rounded to 3 decimals.",
     "import math\n\ndef pmi(pairs):\n    # TODO\n    pass\n\nprint(pmi([('tea', 'hot'), ('tea', 'hot'), ('ice', 'cold'), ('ice', 'cold')]))",
     "import math\nfrom collections import Counter\n\ndef pmi(pairs):\n    n, both = len(pairs), Counter(pairs)\n    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)\n    return {(a, b): round(math.log(c * n / (left[a] * right[b])), 3) for (a, b), c in both.items()}\n\nprint(pmi([('tea', 'hot'), ('tea', 'hot'), ('ice', 'cold'), ('ice', 'cold')]))",
     "_r = pmi([('tea', 'hot'), ('tea', 'hot'), ('ice', 'cold'), ('ice', 'cold')])\nassert _r is not None, 'nothing is returned yet'\nassert abs(_r['tea', 'hot'] - 0.693) < 2e-3, 'they meet twice as often as by chance: ln 2'\n_r = pmi([('a', 'x'), ('a', 'y'), ('b', 'x'), ('b', 'y')])\nassert all(abs(v) < 1e-9 for v in _r.values()), 'no connection at all: 0'\n_r = pmi([('a', 'x')] * 3 + [('a', 'y')] + [('b', 'y')] * 4)\nassert abs(_r['a', 'x'] - 0.693) < 2e-3 and abs(_r['a', 'y'] + 0.916) < 2e-3, 'less often than by chance is negative'",
     ["Count three things: the pairs, the left words and the right words.", r"$\ln\frac{c(a, b) \cdot n}{c(a) \cdot c(b)}$"]),
    ("Write `analogy(vectors, a, b, c, forbid)`: `vectors` is a dictionary from the word to a NumPy vector. Normalise all of them to length 1, calculate `b - a + c`, and return the word with the highest cosine. If `forbid` is `True`, `a`, `b` and `c` aren't allowed as an answer.",
     "import numpy as np\n\ndef analogy(vectors, a, b, c, forbid=True):\n    # TODO\n    pass\n\nV = {'day': np.array([1.0, 0.0]), 'days': np.array([1.0, 0.2]), 'cup': np.array([0.0, 1.0]), 'cups': np.array([-0.2, 1.0])}\nprint(analogy(V, 'day', 'days', 'cup'), analogy(V, 'day', 'days', 'cup', False))",
     "import numpy as np\n\ndef analogy(vectors, a, b, c, forbid=True):\n    unit = {w: v / np.linalg.norm(v) for w, v in vectors.items()}\n    target = unit[b] - unit[a] + unit[c]\n    allowed = [w for w in unit if not (forbid and w in (a, b, c))]\n    return max(allowed, key=lambda w: unit[w] @ target)\n\nV = {'day': np.array([1.0, 0.0]), 'days': np.array([1.0, 0.2]), 'cup': np.array([0.0, 1.0]), 'cups': np.array([-0.2, 1.0])}\nprint(analogy(V, 'day', 'days', 'cup'), analogy(V, 'day', 'days', 'cup', False))",
     "import numpy as np\n_V = {'day': np.array([1.0, 0.0]), 'days': np.array([1.0, 0.2]), 'cup': np.array([0.0, 1.0]), 'cups': np.array([-0.2, 1.0])}\nassert analogy(_V, 'day', 'days', 'cup') is not None, 'nothing is returned yet'\nassert analogy(_V, 'day', 'days', 'cup') == 'cups'\nassert analogy(_V, 'day', 'days', 'cup', False) == 'cup', 'without the rule, the third word itself wins'\n_U = {'man': np.array([2.0, 0, 0]), 'woman': np.array([0, 3.0, 0]), 'king': np.array([5.0, 0, 5]), 'queen': np.array([0, 1.0, 1]), 'loud': np.array([90.0, 90, 1])}\nassert analogy(_U, 'man', 'woman', 'king') == 'queen', 'long vectors must not have an advantage: normalise first'",
     ["Divide each vector by its length.", "The length of the target doesn't matter for which word comes first."]),
    ("Write `cbow_score(W, C, context, center)`: for CBOW, the score is the dot product of the *mean* of the context vectors (rows of `C`, whose numbers are in the list `context`) and the vector of the centre (row `center` of `W`). Return it, rounded to 4 decimals. An empty context gives 0.0.",
     "import numpy as np\n\ndef cbow_score(W, C, context, center):\n    # TODO\n    pass\n\nprint(cbow_score(np.array([[1.0, 2.0]]), np.array([[1.0, 0.0], [0.0, 1.0]]), [0, 1], 0))",
     "import numpy as np\n\ndef cbow_score(W, C, context, center):\n    if not context:\n        return 0.0\n    return round(float(C[context].mean(axis=0) @ W[center]), 4)\n\nprint(cbow_score(np.array([[1.0, 2.0]]), np.array([[1.0, 0.0], [0.0, 1.0]]), [0, 1], 0))",
     "import numpy as np\n_W, _C = np.array([[1.0, 2.0], [0.0, -1.0]]), np.array([[1.0, 0.0], [0.0, 1.0], [4.0, 4.0]])\nassert cbow_score(_W, _C, [0, 1], 0) is not None, 'nothing is returned yet'\nassert cbow_score(_W, _C, [0, 1], 0) == 1.5, 'the mean, and not the sum'\nassert cbow_score(_W, _C, [2, 2, 0], 1) == -2.6667, 'a word that occurs twice in the context counts twice'\nassert cbow_score(_W, _C, [], 0) == 0.0",
     ["`C[context]` picks several rows at once.", "`mean(axis=0)` averages over the words, and not over the features."]),
]), concepts([
    ("In your vectors, *cheap* and *expensive* have a cosine of 0.8. Is the model broken?", ["Yes, opposites must have a negative cosine", "No: both stand next to the same words, such as *very*, *too* and *price*", "Yes, the training was too short", "Only if the window was too wide"], 1, "The model compares surroundings, and not meanings. Opposites are used in the same places."),
    ("You have vectors with 300 numbers from two different trainings. Can you take *chai* from the first and *coffee* from the second one, and calculate the cosine?", ["Yes, both have 300 numbers", "Yes, if both are normalised", "No: each training has its own axes, so the numbers don't belong together", "Only if the vocabulary is the same"], 2, "You could turn the whole space round without changing any dot product. So the axes are arbitrary."),
    ("Why does negative sampling work, although the invented neighbours are sometimes real ones?", ["With thousands of words, a random word hardly ever fits, and mistakes cancel out over billions of steps", "They're checked by a person", "The sigmoid removes them", "It doesn't work in this case"], 0, "For a pair that's really frequent, the many real examples outweigh the few wrong negative ones. This is exactly what the PMI expresses."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which statements about word2vec are true? Select all.", [0, 2, 3], "It needs no labels. And a single vector per word can't keep two meanings apart.", {"options": ["It learns from plain text, without labels", "It gives *bank* one vector for money and one for a river", "Words with similar neighbours get similar vectors", "Each word has one vector as the centre and one as a neighbour", "The first number of a vector always stands for the gender"]}),
    ("numerical", "Numerical", "The sentence has 4 words, and the window reaches 1 place in each direction. How many pairs (centre, neighbour) are there?", "6", "The two at the edges have 1 neighbour each, and the two in the middle have 2 each.", {"tolerance": 0.001}),
    ("true-false", "Theory", "If you train the same model twice on the same text with a different random start, each word has exactly the same nearest neighbours.", 1, "False. In our measurement, only about 7 of 10 neighbours were the same.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", r"An invented pair has the score $0$, and the centre is $\mathbf w = (4, 2)$. What's the first entry of the slope for the invented neighbour?", "2", r"$\sigma(0) \cdot 4$", {"tolerance": 0.001}),
    ("mcq", "Theory", "Why is negative sampling so much faster than the softmax?", 2, "For one pair, only k + 1 dot products are needed, and only k + 2 rows are changed.", {"options": ["It uses shorter vectors", "It reads less text", "It only compares with a few drawn words instead of the whole vocabulary", "It needs no gradient"]}),
    ("numerical", "Numerical", "Two words meet exactly as often as chance would expect. What's their PMI?", "0", r"$\ln 1$", {"tolerance": 0.001}),
    ("debugging", "Coding", "After this step, invented pairs become more and more similar. What's wrong?", 1, "For an invented pair, the truth is 0, so the error is the prediction itself.", {"code": "p = sigmoid(n @ w)\nerror = p - 1\nn = n - lr * error * w", "options": ["The learning rate has to be negative", "For a negative sample, the error has to be `p`, and not `p - 1`", "`n` and `w` have to be swapped", "The sigmoid is missing its derivative"]}),
    ("interpretation", "Practical", "For vectors trained on your company's emails, the nearest neighbours of *Friday* are *regards, holiday, Anil*. What do you conclude?", 3, "The vectors reflect these texts. Anil probably often writes on Fridays.", {"options": ["The program has a mistake", "Friday has no meaning", "The cosine was calculated wrongly", "The vectors describe these emails, and not the language in general"]}),
    ("ordering", "Practical", "Bring the steps for one training example with negative sampling into the right order.", [2, 0, 3, 1], "Choose, draw, calculate, and move.", {"items": ["Draw k words by frequency to the power of 0.75", "Move the centre, the neighbour and the drawn words", "Choose a centre and a real neighbour from its window", "Calculate the scores, and the errors: prediction minus truth"]}),
    ("interview", "Theory", "An interviewer asks: *\"Explain word2vec. Why negative sampling, and what are its limits?\"* Write your answer, then tick the points you covered.",
     ["Distributional hypothesis: similar contexts lead to similar vectors, learned self-supervised", "Skip-gram predicts context from the centre word; CBOW does the reverse", "The full softmax costs a pass over the vocabulary for each pair; negative sampling turns it into a few binary classifications", "Implicitly factorises a shifted PMI matrix", "One static vector per word: no word senses, no unknown words", "Neighbours mix synonyms, antonyms and related words, and the vectors carry the biases of the corpus"], "Write the loss on the board and say one sentence about each part. That's more convincing than the example with the king.", {}),
])

STARTER = '''from collections import Counter

import numpy as np


def pairs(sentence, window):
    # TODO: a list of all (centre, neighbour), with at most "window" places between them. The centres from left to right,
    # and for each one, the neighbours from left to right
    pass


def noise(counts):
    # TODO: an array with the probability of being drawn for each word: count to the power of 0.75, with the sum 1
    pass


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def step(W, C, w, c, negatives, lr):
    # W: centre vectors, C: neighbour vectors (one row per word). w and c are the numbers of the centre and the real neighbour,
    # negatives is a list with the numbers of the drawn words (the same one may occur twice: then it counts twice).
    # TODO: one step of gradient descent, which changes W and C directly. Calculate ALL the slopes with the OLD vectors.
    # Return the loss before the step
    pass


def train(sentences, dim, window, k, lr, epochs, rng):
    # TODO: 1. vocab: all the words, sorted. counts -> noise
    #       2. W = rng.normal(0, 0.1, (words, dim)),  C = zeros
    #       3. in each epoch: all the pairs of all the sentences in random order (rng.permutation), k drawn words for each (rng.choice)
    # Return (vocab, W, a list with the mean loss of each epoch)
    pass


def nearest(vocab, W, word, n=3):
    # TODO: the n words with the highest cosine to "word", without the word itself
    pass


# ---- the demo ----
# A tiny language that we've made up. So we know who belongs together
@@CORPUS@@

rng = np.random.default_rng(0)
if pairs(["a", "b"], 1) is not None and noise([1, 1]) is not None and train([["a", "b"]], 2, 1, 1, 0.1, 1, rng) is not None:
    for n in (60, 600):
        rng = np.random.default_rng(0)
        vocab, W, losses = train(stories(n, rng), 16, 2, 5, 0.05, 5, rng)
        print(f"{n} sentences. Mean loss per epoch:", [round(l, 2) for l in losses])
        if nearest(vocab, W, vocab[0]) is not None:
            right = [x in group for group in GROUPS.values() for w in group for x in nearest(vocab, W, w)]
            print(f"   neighbours from the same group: {sum(right)} of {len(right)}")
            for w in ("chai", "samosa", "monday", "asha"):
                print(f"   {w:<8}->", ", ".join(nearest(vocab, W, w)))
'''.replace("@@CORPUS@@", '''GROUPS = {"PERSON": ["asha", "ravi", "dev", "chitra"], "DRINK": ["chai", "coffee", "lassi", "milk"], "FOOD": ["samosa", "pakora", "biscuit", "sandwich"], "DAY": ["monday", "tuesday", "friday", "sunday"]}
PATTERNS = ["PERSON drinks hot DRINK on DAY", "PERSON eats a fresh FOOD on DAY", "please pour DRINK into my glass", "the FOOD is crisp and salty", "one cup of DRINK for PERSON", "PERSON comes every DAY", "a plate with one FOOD for PERSON", "the DRINK is sweet and hot"]


def stories(n, rng):
    fill = lambda w: str(rng.choice(GROUPS[w])) if w in GROUPS else w
    return [[fill(w) for w in str(rng.choice(PATTERNS)).split()] for _ in range(n)]''')
M1 = r"""assert pairs(['a', 'b'], 1) is not None, 'pairs returns nothing yet'
assert [tuple(p) for p in pairs(['we', 'drink', 'chai'], 1)] == [('we', 'drink'), ('drink', 'we'), ('drink', 'chai'), ('chai', 'drink')]
assert len(pairs('we drink hot masala chai'.split(), 2)) == 14, 'this is the worked example'
assert [tuple(p) for p in pairs(['a', 'a'], 3)] == [('a', 'a'), ('a', 'a')], 'the same word in a different place is a neighbour, too'
assert pairs(['alone'], 2) == []
import numpy as np
_p = noise([10000, 16, 0])
assert _p is not None, 'noise returns nothing yet'
assert np.allclose(_p, [1000 / 1008, 8 / 1008, 0]), 'to the power of 0.75, and then divided by the sum'"""
M2 = r"""import numpy as np
_W, _C = np.array([[9.0, 9], [1, 2]]), np.array([[1.0, 0], [0, 1], [-1, 0], [7, 7]])
_l = step(_W, _C, 1, 0, [1, 2], 0.5)
assert _l is not None, 'step returns nothing yet'
assert abs(_l - 2.7535) < 1e-3, 'the loss BEFORE the step (worked example)'
assert np.allclose(_W[1], [1.26894, 1.55960], atol=1e-4), 'the centre: the slope is the sum of error times neighbour vector'
assert np.allclose(_C[:3], [[1.13447, 0.26894], [-0.44040, 0.11920], [-1.13447, -0.26894]], atol=1e-4), 'the neighbours have to be moved with the OLD centre vector'
assert np.allclose(_W[0], 9) and np.allclose(_C[3], 7), 'all the other rows stay where they are'
_W, _C = np.array([[1.0, 0]]), np.zeros((2, 2))
step(_W, _C, 0, 0, [1, 1], 1.0)
assert np.allclose(_C, [[0.5, 0], [-1.0, 0]]), 'a word that was drawn twice counts twice. C[ids] -= ... only counts it once: use np.add.at or a loop'
_g = np.random.default_rng(0)
_W, _C = _g.normal(size=(3, 4)), _g.normal(size=(5, 4))
def _loss(w):
    return -np.log(sigmoid(_C[2] @ w)) - np.log(sigmoid(-(_C[[0, 4, 3]] @ w))).sum()
_slow = np.array([(_loss(_W[1] + 1e-5 * e) - _loss(_W[1] - 1e-5 * e)) / 2e-5 for e in np.eye(4)])
_a, _b = _W.copy(), _C.copy()
step(_a, _b, 1, 2, [0, 4, 3], 1e-3)
assert np.allclose((_W[1] - _a[1]) / 1e-3, _slow, atol=1e-4), 'the slope does not agree with tiny steps'"""
M3 = r"""import numpy as np
_v, _X = ['a', 'b', 'c', 'd'], np.array([[1.0, 0], [0.5, 0.1], [50, 50], [-1, 0]])
assert nearest(_v, _X, 'a', 2) is not None, 'nearest returns nothing yet'
assert list(nearest(_v, _X, 'a', 2)) == ['b', 'c'], 'the cosine, and not the dot product: long vectors have no advantage'
_g = np.random.default_rng(3)
_D, _F = ['chai', 'coffee', 'milk'], ['samosa', 'biscuit', 'pakora']
_S = [['we', 'drink', 'hot', str(_g.choice(_D)), 'now'] if _g.random() < 0.5 else ['they', 'eat', 'one', str(_g.choice(_F)), 'today'] for _ in range(500)]
_r = train(_S, 10, 2, 5, 0.05, 5, np.random.default_rng(1))
assert _r is not None, 'train returns nothing yet'
_v, _W, _L = _r
assert list(_v) == sorted({w for s in _S for w in s}) and np.shape(_W) == (len(_v), 10) and len(_L) == 5
assert 2 < _L[0] < 4.2, f'the first mean loss is {_L[0]:.2f}. At the very beginning, it should be 6 ln 2 = 4.16, and then fall'
assert _L[-1] < _L[0] - 0.2, 'the loss does not fall'
for _group in (_D, _F):
    for _w in _group:
        assert set(nearest(_v, _W, _w, 2)) == set(_group) - {_w}, f'the neighbours of {_w} are {nearest(_v, _W, _w, 2)}'"""

write_chapter(MODULE, "tw-word2vec", SLUG, "Word2vec", [
    ("distributional hypothesis", "Words that occur in similar surroundings have similar meanings."),
    ("context window", "How many places to the left and right still count as neighbours."),
    ("word2vec", "Learns a vector for each word by predicting which words stand close to each other."),
    ("skip-gram", "The word in the centre predicts its neighbours.", r"P(c \mid w) \propto e^{\mathbf c \cdot \mathbf w}"),
    ("CBOW", "Continuous bag of words: the mean of the neighbours predicts the centre."),
    ("negative samples", "Words drawn at random that serve as invented neighbours. The model learns to tell real pairs from invented ones."),
    ("subsampling", "Throwing away a part of the very frequent words before the pairs are formed.", r"\min\left(1, \sqrt{t / f}\right)"),
    ("analogy", "A task such as: man is to woman as king is to ...? Solved with the vector b − a + c."),
    ("pointwise mutual information", "PMI: the logarithm of how many times as often two words meet as chance would expect.", r"\ln \frac{P(w, c)}{P(w)\,P(c)}"),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, r"""
**Do what Firoz did:** find out what belongs together, only from the company the words keep. You'll write word2vec from scratch, with skip-gram and negative sampling.

1. `pairs` and `noise`: which questions does a text ask, and which wrong answers are drawn?
2. `step`: the heart of it. The tests compare your slope with tiny steps.
3. `train` and `nearest`: many steps, and then look at the neighbours.

We've made up the language for this, with drinks, food, days and people, so we know what should come out. Read the output: how many neighbours are right with 60 sentences, and how many with 600? Nobody has told the program that there are four groups. Where does it know them from? And try this afterwards: what happens with a window of 1, or without negative samples? (Training takes a few seconds in the browser.)""", STARTER, [
    ("Questions and wrong answers", "Pairs, and the probabilities for drawing.", M1), ("The heart", "One step with negative sampling.", M2), ("Who belongs together?", "Train, and look for neighbours.", M3)]))
