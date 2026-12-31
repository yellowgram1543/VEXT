"""
Deepens A5.11 Entropy: codes, softmax loss by hand, label smoothing, temperature, KL of bells, both directions, drift.

Run from the repo root:  /tmp/ci/bin/python scripts/content/deepen/a5_11_entropy.py   (needs scipy)
"""
from deepen_kit import *  # noqa: F403

import math

import numpy as np
from scipy.optimize import minimize

H = lambda p, base=math.e: -sum(v * math.log(v, base) for v in p if v)
KL = lambda p, q: sum(a * math.log(a / b) for a, b in zip(p, q) if a)
assert near(H([0.4, 0.2, 0.2, 0.1, 0.1], 2), 2.122, 0.001)
soft = lambda z, t=1: [math.exp(v / t) / sum(math.exp(u / t) for u in z) for v in z]
q = soft([2, 1, 0])
assert [round(v, 3) for v in q] == [0.665, 0.245, 0.09] and near(-math.log(q[1]), 1.408, 0.001)
TEMP = [[str(t)] + [f"{v:.2f}" for v in soft([2, 1, 0], t)] + [f"{H(soft([2, 1, 0], t), 2):.2f}"] for t in (0.25, 0.5, 1, 2, 10)]
target = [0.925, 0.025, 0.025, 0.025]
floor = H(target)
sure = [0.9997, 0.0001, 0.0001, 0.0001]
sure_loss = -sum(a * math.log(b) for a, b in zip(target, sure))
print(TEMP, f"smooth floor {floor:.3f}, sure {sure_loss:.3f}")
kl_gauss = lambda m1, s1, m2, s2: math.log(s2 / s1) + (s1 ** 2 + (m1 - m2) ** 2) / (2 * s2 ** 2) - 0.5
assert near(kl_gauss(1, 1, 0, 1), 0.5) and near(kl_gauss(0, 0.5, 0, 1), 0.318, 0.001) and near(kl_gauss(0, 1, 0, 0.5), 0.807, 0.001)
A, B, P = (0.6, 0.3, 0.1), (0.4, 0.3, 0.3), (0.5, 0.3, 0.2)
print("practice", [round(v, 4) for v in (KL(P, A), KL(P, B), KL(A, P), KL(B, P))])

# one bell for two hills, in both directions
x = np.linspace(-15, 15, 6001)
bell = lambda m, s: np.exp(-0.5 * ((x - m) / s) ** 2) / s / math.sqrt(2 * math.pi)
two = 0.6 * bell(-3, 1) + 0.4 * bell(3, 1)
dx = x[1] - x[0]
kl = lambda a, b: float(np.sum(a * np.log((a + 1e-300) / (b + 1e-300))) * dx)
fwd = minimize(lambda t: kl(two, bell(t[0], math.exp(t[1]))), [1, 0.5], method="Nelder-Mead").x
bwd = minimize(lambda t: kl(bell(t[0], math.exp(t[1])), two), [-1, 0], method="Nelder-Mead").x
FIT = [["$D_{KL}(p \\| q)$: cover everything", f"{fwd[0]:.1f}".replace("-", "−"), f"{math.exp(fwd[1]):.1f}", "wide, and highest where hardly anything is"], ["$D_{KL}(q \\| p)$: be right where you are", f"{bwd[0]:.1f}".replace("-", "−"), f"{math.exp(bwd[1]):.1f}", "exactly one hill, and the other is ignored"]]
print(FIT)

r = np.random.default_rng(0)
FEW = []
for n in (5, 10, 50, 1000):
    e = [H(np.bincount(r.integers(0, 8, n), minlength=8) / n, 2) for _ in range(2000)]
    FEW.append([f"{n:,}", f"{np.mean(e):.2f}"])
print(FEW)

CODE_HUFF = """import heapq, math

def codes(freq):                                              # Huffman: always join the two rarest
    heap = [(f, i, {name: ''}) for i, (name, f) in enumerate(freq.items())]
    heapq.heapify(heap)
    n = len(heap)
    while len(heap) > 1:
        fa, _, a = heapq.heappop(heap)
        fb, _, b = heapq.heappop(heap)
        joined = {k: '0' + v for k, v in a.items()} | {k: '1' + v for k, v in b.items()}
        heapq.heappush(heap, (fa + fb, n, joined))
        n += 1
    return heap[0][2]

text = 'one masala chai and one ginger chai and one samosa please'
freq = {ch: text.count(ch) / len(text) for ch in sorted(set(text))}
code = codes(freq)
entropy = -sum(f * math.log2(f) for f in freq.values())
average = sum(freq[ch] * len(code[ch]) for ch in freq)
for ch in sorted(freq, key=freq.get, reverse=True)[:4] + ['t', 'r']:
    if ch in freq:
        print(repr(ch), f'{freq[ch]:.3f}  surprise {-math.log2(freq[ch]):.2f} bits   code {code[ch]}')
print(f'entropy {entropy:.3f} <= average code length {average:.3f} < {entropy + 1:.3f} bits per letter')
print(f'{len(text)} letters: {8 * len(text)} bits as usual, {sum(len(code[ch]) for ch in text)} with the code')"""

CODE_DRIFT = """import numpy as np
rng = np.random.default_rng(0)

def shares(values, edges):
    counts = np.histogram(np.clip(values, edges[0], edges[-1]), edges)[0]
    return (counts + 0.5) / (counts.sum() + 0.5 * len(counts))            # never exactly 0!

def psi(old, new, bins=10):                                   # population stability index
    edges = np.quantile(old, np.linspace(0, 1, bins + 1))     # ten equally full bins of the OLD data
    p, q = shares(old, edges), shares(new, edges)
    return float(np.sum((p - q) * np.log(p / q)))             # = KL(p||q) + KL(q||p)

training = rng.normal(50, 10, 5000)                           # the feature when the model was trained
weeks = {'week 1: nothing new': rng.normal(50, 10, 1000), 'week 2: a bit higher': rng.normal(52, 10, 1000),
         'week 3: much higher': rng.normal(58, 10, 1000), 'week 4: a broken sensor': np.where(rng.random(1000) < 0.3, 0.0, rng.normal(50, 10, 1000)),
         'only 30 values, nothing new': rng.normal(50, 10, 30)}
for name, values in weeks.items():
    v = psi(training, values)
    print(f'{name:<28} {v:.3f}  ' + ('look at it!' if v > 0.25 else 'keep an eye on it' if v > 0.1 else 'fine'))"""

c = Chapter("probability", "11-entropy-cross-entropy-kl")
c.after("u-story", callout("u-map", "key-idea", "What this chapter is about", r"""
You'll meet the number from this chapter every day, as soon as you train networks: it's *the loss* that's shown on the screen. Five parts:

1. **Surprise and entropy:** how much news is in a message?
2. **Cross-entropy and KL:** what does a wrong belief cost?
3. **The loss of a classifier,** calculated by hand, with its gradient.
4. **KL has a direction:** bells, two hills, and what this means for generative models.
5. **At work:** temperature, label smoothing, mutual information, watching for drift.

You need logarithms and expected values (A5.5). A good place for a break is after part 3."""))
c.after("u-entropy",
    worked("u-we-code", "Build the best code yourself", [
        ("Five signs", r"With the probabilities $0.4, \; 0.2, \; 0.2, \; 0.1, \; 0.1$. We're looking for codes of 0 and 1 that are as short as possible on average."),
        ("The rule (Huffman, 1952)", r"Join the two rarest again and again, until only one is left."),
        ("Do it", r"$0.1 + 0.1 = 0.2$. Then $0.2 + 0.2 = 0.4$. Then $0.2 + 0.4 = 0.6$. Then $0.6 + 0.4 = 1$."),
        ("The average length", r"Each joining costs everybody below it one more sign. So simply add up the sums: $0.2 + 0.4 + 0.6 + 1 = 2.2$."),
        ("Compare with the entropy", r"$H = 2.12$ bits. The code needs $2.2$. A little more, because lengths have to be whole numbers."),
        ("No code can do it better than H", r"That's Shannon's theorem of 1948. The entropy is the limit for *every* compression program.")],
        "Entropy is no strange formula. It's the answer to the question: how short can it get?"),
    compare("u-table-few", "Eight equally probable outcomes (true entropy: 3 bits), estimated from a sample", ["Number of observations", "Estimated entropy, on average"], FEW),
    pitfall("u-pitfall-few", "I count the outcomes, put the shares into the formula, and get the entropy.", rf"With few observations, the result is **always too low** on average: {FEW[0][1]} instead of 3 bits with 5 observations. Outcomes that simply haven't come up yet are missing. The same happens to mutual information in the other direction: it comes out *too high*, and you find connections that don't exist. A decision tree that splits by the customer number falls into exactly this trap (B3.5)."))
c.after("u-loss", worked("u-we-softmax", "One example through the loss, there and back", [
    ("The scores of the network", r"Cat $2$, dog $1$, bird $0$. The picture shows a **dog**."),
    ("Softmax", r"$e^2 = 7.39, \; e^1 = 2.72, \; e^0 = 1$. Sum $11.11$. Probabilities: $0.665, \; 0.245, \; 0.090$."),
    ("The loss", r"$-\ln 0.245 = 1.41$. Only the entry of the right class counts."),
    ("The gradient for the scores", r"$q - p = (0.665, \; 0.245 - 1, \; 0.090) = (0.665, \; -0.755, \; 0.090)$. Sum: 0."),
    ("What does it say?", r"Lower the cat a lot, raise the dog a lot, lower the bird a bit. Although the loss only looks at the dog, all three learn something."),
    ("For comparison", r"By guessing, the loss would be $\ln 3 = 1.10$. So this network is *worse* than guessing here: sure, and wrong.")],
    "Compare the first loss of every training run with ln K. If it's far above, something's wrong with the start."))
c.after("u-counter",
    worked("u-we-gauss", "KL between two bell curves", [
        ("The formula", r"For $p = \mathcal N(\mu_1, \sigma_1^2)$ and $q = \mathcal N(\mu_2, \sigma_2^2)$: $\; D_{KL}(p\|q) = \ln\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac12$."),
        ("Same width, shifted by 1", r"$0 + \frac{1 + 1}{2} - \frac12 = 0.5$. In general, half the squared distance."),
        ("Same centre, p half as wide", r"$\ln 2 + \frac{0.25}{2} - \frac12 = 0.32$."),
        ("Turn it round: q half as wide", r"$\ln 0.5 + \frac{1}{2 \cdot 0.25} - \frac12 = 0.81$. Much more expensive!"),
        ("Why?", r"A belief that's too narrow is caught out again and again by values that it had thought practically impossible. Too wide only costs a bit of sharpness."),
        ("Where you'll need this", r"This formula (with $\mu_2 = 0, \sigma_2 = 1$) is one half of the loss of every variational autoencoder.")],
        "Being too sure costs more than being too careful."),
    compare("u-table-fit", "One bell q has to describe two hills p (at −3 with 60%, at 3 with 40%)", ["What's minimised", "Centre", "Spread", "Result"], FIT),
    callout("u-direction", "key-idea", "Which direction do you want?", r"""
**$D_{KL}(p\|q)$, averaged over the *truth*:** wherever something really happens, $q$ mustn't be near 0. So $q$ spreads over everything. That's what you minimise when you train with the cross-entropy, so for classifiers and language models. The danger: something in between that doesn't exist at all.

**$D_{KL}(q\|p)$, averaged over your *own belief*:** wherever *you* put something, it has to be true. So $q$ settles on one hill and leaves the rest out. The danger: missing variety (*mode collapse*).

For a language model that suggests *one good answer*, the second behaviour can be exactly right. For one that's supposed to show *everything that's possible*, it's wrong. The same symbol, turned round, is a different goal.

If you need something symmetric, take the mean of both (or the Jensen–Shannon divergence, which compares each one with the average of the two, and never becomes infinite)."""))
c.after("u-we-mi",
    compare("u-table-temp", "Scores 2, 1, 0, divided by a temperature T before the softmax", ["T", "First", "Second", "Third", "Entropy (bits)"], TEMP),
    callout("u-knobs", "note", "Part 5: Four tools that you'll meet at work", rf"""
**Temperature.** $T < 1$ makes the distribution sharper, $T > 1$ flatter. The order never changes. You know this from chatbots: a low temperature for facts, a higher one for ideas. The same knob repairs probabilities that are too sure (B1.6), and it makes a large model's answers softer when a small one is to learn from them (*distillation*: the loss is a KL between the two).

**Label smoothing.** Instead of $(1, 0, 0, 0)$, you train with $(0.925, \; 0.025, \; 0.025, \; 0.025)$. A network that's $99.97\%$ sure now pays *more* ({sure_loss:.2f}) than one that says $92.5\%$ ({floor:.2f}). So it no longer pays to make the scores endlessly large. But careful: the loss can't fall to 0 any more, only to {floor:.2f}. Don't compare it with a run without smoothing!

**The entropy of the prediction** tells you how undecided a model is. You can send the 100 most undecided cases to a human first. That's called *active learning*, and it can save a lot of labelling.

**Drift.** Compare each feature today with the training data: KL in both directions, added up (the *population stability index*, PSI). A common rule of thumb: above $0.1$, keep an eye on it. Above $0.25$, look at it. The second program below does this, and also shows its weak point: with only 30 new values, it raises a false alarm, because small samples *always* look different."""))
c.after("r-code-id", runnable("r-code-huffman", "Entropy is the limit: build a real compression", CODE_HUFF, ()))
c.after("r-code-loss", runnable("r-code-drift", "The way you'd do it at work: has the data changed since the training?", CODE_DRIFT, ("numpy",)))
c.practices([
    ("calculator", r"In truth, three outcomes have the probabilities $p = (0.5, \; 0.3, \; 0.2)$. Model A says $(0.6, \; 0.3, \; 0.1)$ and model B says $(0.4, \; 0.3, \; 0.3)$. Both are wrong by $0.1$ twice. Which one gets the lower loss, and by how much? (Natural logarithm.) Does the answer change if you turn the KL divergence round? Explain the difference in one sentence that a shopkeeper would understand.",
     r"""**$D_{KL}(p\|q)$:**

- A: $0.5 \ln\frac{0.5}{0.6} + 0 + 0.2\ln\frac{0.2}{0.1} = -0.091 + 0.139 = 0.047$.
- B: $0.5 \ln\frac{0.5}{0.4} + 0 + 0.2\ln\frac{0.2}{0.3} = 0.112 - 0.081 = 0.030$.

B is better, by $0.017$. (The cross-entropies are both higher by $H(p)$. The difference is the same.)

**Turned round, $D_{KL}(q\|p)$:** A $0.6\ln 1.2 + 0.1 \ln 0.5 = 0.109 - 0.069 = 0.040$. B $0.4 \ln 0.8 + 0.3 \ln 1.5 = -0.089 + 0.122 = 0.032$. B is still better, but the gap is much smaller.

**Why?** What counts is the *ratio*, not the difference. From $0.2$ to $0.1$ is half. From $0.5$ to $0.6$ is only a fifth more.

**For the shopkeeper:** *\"Being wrong by ten customers hurts more if you'd expected twenty than if you'd expected fifty, and it's worst if you hadn't expected them at all.\"*

**In practice**, this means: classifiers are punished most for rare classes that they nearly rule out."""),
    ("help", r"**An open problem. There's no recipe this time.** A tea shop has 40 kinds of tea. A chatbot is supposed to find the right one for a customer with as few questions as possible. You have the list of the teas with properties (colour, with caffeine, sweet, price, country ...) and 5,000 old sales. How many yes/no questions are needed at least? Which question should come first, and how would you find it out? And why will the *mathematically best* first question perhaps not be the best one for the shop?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. The limit.** If all the teas were equally popular: $\log_2 40 \approx 5.3$ bits, so 5 to 6 yes/no questions. But they aren't. Calculate the entropy of the 5,000 sales. If five kinds make up most of it, it's perhaps 3.5 bits. So 3 to 4 good questions *on average*, and more for the rare ones.

**2. Which question first?** The one that lowers the entropy the most, so with the largest *information gain*: a question whose answers are as close to 50:50 as possible, *weighted with the sales* and not with the number of the kinds. For each question, group the sales by the answer, calculate the entropy within the groups, average them. That's one line of pandas, and exactly what a decision tree does (B3.5).

**3. Questions with three or four answers** can bring more than one bit ($\log_2 3 \approx 1.6$). *"Green, black or herbal?"* is one question for the customer, and worth more than one yes/no question.

**4. Why the best question isn't always the best one:**
- *The customer has to be able to answer it.* "Has it been fermented for more than 40%?" may split perfectly. Nobody knows.
- *People make mistakes.* If $10\%$ answer wrongly, a yes/no question brings only $1 - H(0.1) = 0.53$ bits instead of 1. And never throw kinds out completely: make them less probable instead (Bayes, A5.2, never use 0).
- *It has to feel natural.* First "For whom is it?" and not first the price.
- *The goal isn't to know the tea.* Often the customer doesn't know it himself. Three suggestions after three questions are better than one after six.

**5. The trap in the data.** The 5,000 sales show what people bought *so far*, with the shelf as it is. A tea that's standing at the bottom behind the door sells badly, so your bot will never recommend it, so it sells even worse. Therefore: show something unexpected from time to time.

**6. How do you know whether it's good?** Test with old customers first: how many questions until the tea they bought is among the first three? Then half of the customers with the bot and half without (A5.10). What counts is: do they buy, and do they come back? Not the bits.

If you've found the $5.3$ and the idea of the 50:50 question, you've understood the chapter. If you also wondered whether the customer can answer, you've understood the job."""),
], keep=3)
c.maths([
    (r"Huffman for the probabilities $0.5, \; 0.3, \; 0.1, \; 0.1$. What's the average code length?", "1.7", 0.001, r"Joinings: $0.2 + 0.5 + 1$."),
    (r"The softmax gives $(0.7, 0.2, 0.1)$ and the third class is right. What's the gradient for the third score?", "-0.9", 0.001, r"$q - p = 0.1 - 1$"),
    (r"$D_{KL}$ between $\mathcal N(3, 1)$ and $\mathcal N(0, 1)$?", "4.5", 0.001, r"Half the squared distance."),
    (r"The average loss of a language model is $3$ nats per token. What's the perplexity? (Round to a whole number.)", "20", 0.5, r"$e^3 = 20.1$"),
], keep=5)
c.coding([
    ("Write `cross_entropy_and_grad(scores, right)`: the softmax cross-entropy for one example (a list of scores and the index of the right class), and the gradient for the scores as a list. It mustn't break for scores like `[1000, 0]`.",
     "import math\n\ndef cross_entropy_and_grad(scores, right):\n    # TODO: return loss, gradient\n    pass\n\nprint(cross_entropy_and_grad([2, 1, 0], 1))",
     "import math\n\ndef cross_entropy_and_grad(scores, right):\n    top = max(scores)\n    weights = [math.exp(s - top) for s in scores]\n    total = sum(weights)\n    loss = math.log(total) - (scores[right] - top)\n    grad = [w / total for w in weights]\n    grad[right] -= 1\n    return loss, grad\n\nprint(cross_entropy_and_grad([2, 1, 0], 1))",
     "import math\n_r = cross_entropy_and_grad([2, 1, 0], 1)\nassert _r is not None, 'nothing is returned yet'\nassert abs(_r[0] - 1.407606) < 1e-5\nassert all(abs(a - b) < 1e-4 for a, b in zip(_r[1], [0.66524, -0.75527, 0.09003]))\nassert abs(cross_entropy_and_grad([0, 0, 0, 0], 2)[0] - math.log(4)) < 1e-12\n_l, _g = cross_entropy_and_grad([1000, 0], 1)\nassert abs(_l - 1000) < 1e-6, 'take the logarithm of the sum, and not of a probability that was rounded to 0'\nassert abs(_g[0] - 1) < 1e-9 and abs(_g[1] + 1) < 1e-9",
     ["Subtract the largest score first.", "The loss is `log(sum) - (scores[right] - top)`, without a division."]),
], keep=2)
s = c.block("u-summary")["data"]["points"]
for p in (r"No code can beat the entropy, and too few observations make it look too small.", r"The gradient of the softmax loss is $q - p$: the right class goes up, all the others go down.", r"$D_{KL}(p\|q)$ covers everything, $D_{KL}(q\|p)$ settles on one hill.", "Temperature, label smoothing and drift checks are everyday uses of these formulas."):
    if p not in s:
        s.append(p)
c.save()
