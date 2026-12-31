"""
Deepens A4.7 Backpropagation: a larger graph as a table, dual numbers, an engine in 40 lines, kinks, memory, slopes of slopes.

Run from the repo root:  python3 scripts/content/deepen/a4_7_backprop.py
"""
from deepen_kit import *  # noqa: F403

import numpy as np

# L = (relu(x*w1 + b1) * w2 - 1)^2 + 0.1 * w1^2 at x=2, w1=1, b1=1, w2=0.5
x, w1, b1, w2 = 2, 1, 1, 0.5
z = x * w1 + b1
h = max(0, z)
e = h * w2 - 1
L = e ** 2 + 0.1 * w1 ** 2
de = 2 * e
dh, dw2 = de * w2, de * h
dw1 = dh * x + 0.2 * w1
assert (z, h, e) == (3, 3, 0.5) and near(L, 0.35) and (de, dh, dw2, dh * x) == (1.0, 0.5, 3.0, 1.0) and near(dw1, 1.2)
f = lambda x: x * x * x + 2 * x
assert f(3) == 33 and 3 * 9 + 2 == 29

r = np.random.default_rng(0)
DEPTH = []
for name, g, dg, scale in (("sigmoid, small weights", lambda v: 1 / (1 + np.exp(-v)), lambda a: a * (1 - a), 0.1), ("tanh, spread 1 / √n", np.tanh, lambda a: 1 - a * a, 1.0), ("ReLU, spread √2 / √n", lambda v: np.maximum(v, 0), lambda a: (a > 0) * 1.0, 2 ** 0.5), ("ReLU, twice as large", lambda v: np.maximum(v, 0), lambda a: (a > 0) * 1.0, 2 * 2 ** 0.5)):
    out = []
    for _ in range(20):
        W = [scale * r.normal(size=(100, 100)) / 10 for _ in range(30)]
        a, S = r.normal(size=100), []
        for M in W:
            a = g(M @ a)
            S.append(dg(a))
        d = r.normal(size=100)
        n, row = np.linalg.norm(d), []
        for k, (M, s) in enumerate(zip(W[::-1], S[::-1]), 1):
            d = M.T @ (s * d)
            if k in (5, 15, 30):
                row.append(np.linalg.norm(d) / n)
        out.append(row)
    DEPTH.append([name] + [f"{v:,.0f}" if v > 100 else f"{v:.2g}" if v > 1e-3 else f"{v:.0e}" for v in np.median(out, 0)])
print(*DEPTH, sep="\n")

CODE_ENGINE = """import math

class Value:                                                  # a number that remembers where it came from
    def __init__(self, data, parents=(), slopes=()):
        self.data, self.grad, self.parents, self.slopes = data, 0.0, parents, slopes
    def __add__(self, o):
        o = o if isinstance(o, Value) else Value(o)
        return Value(self.data + o.data, (self, o), (1.0, 1.0))
    def __mul__(self, o):
        o = o if isinstance(o, Value) else Value(o)
        return Value(self.data * o.data, (self, o), (o.data, self.data))
    __radd__, __rmul__ = __add__, __mul__
    def tanh(self):
        t = math.tanh(self.data)
        return Value(t, (self,), (1 - t * t,))
    def backward(self):
        order, seen = [], set()
        def visit(v):                                         # parents first: a topological order
            if v not in seen:
                seen.add(v)
                for p in v.parents: visit(p)
                order.append(v)
        visit(self)
        self.grad = 1.0
        for v in reversed(order):                             # from the loss back to the inputs
            for p, slope in zip(v.parents, v.slopes):
                p.grad += slope * v.grad                      # += because several paths may arrive here

w = [Value(v) for v in (0.9, 0.8, -0.7, -0.6, 0.8, 0.9)]
points = [(-1, -1, -1), (-1, 1, 1), (1, -1, 1), (1, 1, -1)]   # XOR with -1 and 1
bias = [Value(0.3), Value(0.4), Value(0.1)]

def loss():
    total = Value(0.0)
    for x1, x2, y in points:
        a = (w[0] * x1 + w[1] * x2 + bias[0]).tanh()
        b = (w[2] * x1 + w[3] * x2 + bias[1]).tanh()
        out = (w[4] * a + w[5] * b + bias[2]).tanh()
        total = total + (out + -y) * (out + -y)
    return total

for step in range(401):
    L = loss()
    for p in w + bias: p.grad = 0.0
    L.backward()
    if step % 100 == 0:
        print(f'step {step:>3}: loss {L.data:.4f}')
    for p in w + bias: p.data -= 0.2 * p.grad"""

CODE_DUAL = """import math

class Dual:                                                   # value + slope, calculated together
    def __init__(self, v, d=0.0): self.v, self.d = v, d
    def __add__(self, o):
        o = o if isinstance(o, Dual) else Dual(o)
        return Dual(self.v + o.v, self.d + o.d)
    def __mul__(self, o):
        o = o if isinstance(o, Dual) else Dual(o)
        return Dual(self.v * o.v, self.d * o.v + self.v * o.d)               # the product rule
    __radd__, __rmul__ = __add__, __mul__
def sin(x): return Dual(math.sin(x.v), math.cos(x.v) * x.d)

f = lambda x, y: sin(x * y) + x
a = f(Dual(2.0, 1.0), Dual(3.0))                              # one run per input: first x ...
b = f(Dual(2.0), Dual(3.0, 1.0))                              # ... then y
print(f'value {a.v:.4f}, slope for x {a.d:.4f}, slope for y {b.d:.4f}')

def root(a):                                                  # it even goes through loops!
    x = Dual(1.0)
    for _ in range(6):                                        # Newton's method for the square root
        inverse = Dual(1 / x.v, -x.d / x.v ** 2)
        x = 0.5 * (x + a * inverse)
    return x
r = root(Dual(9.0, 1.0))
print(f'root of 9: {r.v:.6f}, its slope {r.d:.6f}   (by the formula: {1 / (2 * 3):.6f})')"""

c = Chapter("vector-calculus", "07-backpropagation-autodiff")
c.after("u-story", callout("u-map", "key-idea", "What this chapter is about", r"""
Behind `loss.backward()` stands an algorithm that you can do with a pencil, and program in 40 lines. Five parts:

1. **The graph:** every calculation is a network of small steps.
2. **Backwards** through it, by hand.
3. **Two directions:** backwards, or forwards with dual numbers.
4. **What's difficult in practice:** depth, memory, and functions with kinks.
5. **Checking it,** and slopes of slopes.

You need the chain rule (A4.2) and Jacobians (A4.5). A good place for a break is after part 3."""))
c.after("u-we-neuron", worked("u-we-table", "A small network with a penalty, as a table", [
    ("The formula", r"$L = (\text{relu}(w_1 x + b)\, w_2 - 1)^2 + 0.1\, w_1^2$ with $x = 2, \; w_1 = 1, \; b = 1, \; w_2 = 0.5$."),
    ("Forwards", r"$z = 3$. $\; h = \text{relu}(3) = 3$. $\; e = 3 \cdot 0.5 - 1 = 0.5$. $\; L = 0.25 + 0.1 = 0.35$."),
    ("Backwards: e", r"$\bar e = 2e = 1$."),
    ("h and the second weight", r"$\bar h = \bar e \cdot w_2 = 0.5$. $\; \bar w_2 = \bar e \cdot h = 3$."),
    ("Through the ReLU", r"$z = 3 > 0$, so its slope is 1: $\bar z = 0.5$. (If $z$ were negative, everything would stop here: 0.)"),
    ("The first weight has two paths", r"Through the network: $\bar z \cdot x = 1$. Through the penalty: $0.2 \cdot w_1 = 0.2$. **Add them:** $\bar w_1 = 1.2$. And $\bar b = \bar z = 0.5$."),
    ("One step", r"With the learning rate $0.1$: $w_1 = 0.88, \; b = 0.95, \; w_2 = 0.2$. Calculate the new loss: $0.29$. Lower ✓.")],
    "For every node: 'blame of the one after me' times 'my local slope'. If several come after me: add them up."))
assert near((max(0, 2 * 0.88 + 0.95) * 0.2 - 1) ** 2 + 0.1 * 0.88 ** 2, 0.2874, 0.0005)
c.after("u-modes",
    callout("u-dual", "definition", "Forward mode with dual numbers", r"""
Here's a beautiful idea. Calculate with pairs *(value, slope)* instead of numbers. You write them as $v + d\,\varepsilon$, with the strange rule $\varepsilon^2 = 0$. (As with the little corner of the rectangle in A4.2: too small to count.)

- Addition: $(a + b\varepsilon) + (c + d\varepsilon) = (a + c) + (b + d)\varepsilon$.
- Multiplication: $(a + b\varepsilon)(c + d\varepsilon) = ac + (ad + bc)\,\varepsilon$. That's the product rule, all by itself!

Start with $x + 1\varepsilon$, calculate as usual, and at the end, the slope stands beside the $\varepsilon$. *Exact, without a formula and without a small $h$.*"""),
    worked("u-we-dual", "The slope of x³ + 2x at 3, without differentiating", [
        ("The start", r"$x = 3 + \varepsilon$."),
        ("The square", r"$(3 + \varepsilon)^2 = 9 + 6\varepsilon + \varepsilon^2 = 9 + 6\varepsilon$."),
        ("The cube", r"$(9 + 6\varepsilon)(3 + \varepsilon) = 27 + 9\varepsilon + 18\varepsilon = 27 + 27\varepsilon$."),
        ("Plus 2x", r"$27 + 27\varepsilon + 6 + 2\varepsilon = 33 + 29\varepsilon$."),
        ("The answer", r"Value $33$, slope $29$. By the formula: $3 \cdot 9 + 2 = 29$ ✓."),
        ("The price", r"One run per *input*. For 1 input and 1,000 outputs: wonderful. For a million weights and one loss: a million runs. So backwards there.")],
        "Forward mode needs no memory, because it doesn't have to remember anything. That's its great advantage."))
c.after("u-depth",
    compare("u-table-depth", "30 layers with 100 neurons: what's left of the gradient on its way back? (1 = unchanged)", ["Network", "after 5 layers", "after 15", "after 30"], DEPTH),
    worked("u-we-depth", "Reading the table", [
        ("Sigmoid", r"After 30 layers, practically nothing is left. The first layers learn nothing at all. For 20 years, that was the reason why nobody could train deep networks."),
        ("ReLU with a suitable spread", r"The gradient arrives with about its original size. The spread $\frac{\sqrt2}{\sqrt n}$ has been chosen for exactly this purpose (He initialization, C2)."),
        ("Twice as large", rf"Twice as large weights mean twice as much *per layer*: $2^{{30}}$ is a billion. Measured: {DEPTH[3][3]}. The gradient explodes."),
        ("The narrow path", r"The product of 30 factors stays near 1 only if each single one is near 1. The whole of module C2 is about how to achieve this.")],
        "Nothing about the algorithm is wrong in the bad rows. Backpropagation calculates the right answer: it's just tiny, or huge."))
c.after("u-memory",
    worked("u-we-memory", "Less memory for a bit more time", [
        ("The problem", r"100 layers, 200 MB of intermediate values each: 20 GB. The graphics card has 8."),
        ("The idea", r"Only keep every 10th layer: 10 checkpoints, 2 GB. The rest is thrown away on the way there."),
        ("On the way back", r"For layers 91 to 100: start at checkpoint 90, calculate these 10 layers *once more*, and keep them for a moment (2 GB). Go backwards through them, throw them away. Next block."),
        ("The bill", r"Memory: $10 + 10 = 20$ instead of 100 units: 4 GB. Time: one additional forward pass, so about a third more."),
        ("In general", r"With $\sqrt n$ checkpoints, $2\sqrt n$ instead of $n$. This is called *gradient checkpointing*, and it's used for nearly every large language model.")],
        "Remember or calculate again: this exchange appears everywhere in computer science."),
    callout("u-kinks", "warning", "Kinks, comparisons and dice", r"""
**Kinks.** ReLU has no slope at exactly 0. Libraries simply take 0 there. This happens so rarely that it doesn't matter.

**if and max.** Only the branch that was actually taken gets a gradient. $\max(a, b)$ passes everything on to the winner, and the loser gets 0.

**Rounding and choosing** (*the most frequent class*, `argmax`, `round`): the slope is 0 nearly everywhere. The gradient dies without an error message! A trick: round on the way there, and pretend on the way back that nothing had been rounded (*straight-through estimator*).

**Dice.** You can't differentiate \"draw a number from $\mathcal N(\mu, \sigma^2)$\". But you can rewrite it: draw $\varepsilon \sim \mathcal N(0, 1)$, and calculate $\mu + \sigma\varepsilon$. Now $\mu$ and $\sigma$ are ordinary inputs (*reparameterization trick*). Without it, there'd be no VAE and no diffusion models."""))
c.after("u-counter", worked("u-we-hvp", "Part 5: Slopes of slopes, without the giant table", [
    ("The wish", r"The Hessian $H$ tells you how curved the valley is (A4.8). With a million weights, it has $10^{12}$ entries. Impossible."),
    ("What you usually need", r"Only $H\mathbf v$: *how does the gradient change if I walk in the direction $\mathbf v$?*"),
    ("The simple way", r"$H\mathbf v \approx \frac{\nabla L(\mathbf w + h\mathbf v) - \nabla L(\mathbf w - h \mathbf v)}{2h}$. Two gradients, done."),
    ("The exact way", r"The gradient is itself a calculation. So it has a graph, too. Calculate the number $\nabla L(\mathbf w) \cdot \mathbf v$, and send *it* backwards."),
    ("With numbers", r"$L = w_1^2 w_2$ at $(3, 2)$, $\mathbf v = (1, 0)$. $\nabla L = (2w_1w_2, \; w_1^2)$. Times $\mathbf v$: $2w_1w_2$. Its gradient: $(2w_2, \; 2w_1) = (4, 6)$. That's the first column of $H$ ✓."),
    ("What for?", r"With power iteration (A3.2), you get the largest curvature, and so the largest learning rate that still works.")],
    "Backpropagation can be applied to itself. The price: about twice as much as a gradient, and not a million times."))
c.after("r-code-manual", runnable("r-code-engine", "Your own autodiff engine learns XOR", CODE_ENGINE, ()))
c.after("r-code-depth", runnable("r-code-dual", "Dual numbers: slopes that calculate themselves, even through loops", CODE_DUAL, ()))
c.edit("u-deeper-local-upstream", r"$$\text{downstream gradient} = \underbrace{\text{upstream gradient}}_{\text{how much } L \text{ cares about my output}} \times \underbrace{\text{local derivative}}_{\text{how much my output cares about my input}}.$$",
       r"$$\text{downstream} = \underbrace{\text{upstream}}_{L \text{ to my output}} \times \underbrace{\text{local slope}}_{\text{output to input}}$$")   # it was too wide for the page
c.practices([
    ("calculator", r"$L = \max(ab, \; a + b) \cdot a$ with $a = 3$ and $b = 2$. Draw the graph, calculate forwards and backwards with a pencil. Check $\bar a$ with a central difference ($h = 0.01$). Then do the same for $a = 1, \; b = 2$. What has changed, and what would happen at a place where both arguments of the maximum are equal?",
     r"""**Forwards for $(3, 2)$:** $p = ab = 6$, $\; s = a + b = 5$, $\; m = \max(6, 5) = 6$, $\; L = m \cdot a = 18$.

**Backwards:** $\bar L = 1$. $\bar m = a = 3$. One path to $a$: $m = 6$. The maximum passes on everything to the winner $p$: $\bar p = 3$, $\bar s = 0$. $\bar a = 6 + \bar p \cdot b = 6 + 6 = 12$. $\bar b = \bar p \cdot a = 9$.

**Check:** near $(3, 2)$, $L = a^2 b$. $\frac{3.01^2 \cdot 2 - 2.99^2 \cdot 2}{0.02} = \frac{18.1202 - 17.8802}{0.02} = 12$ ✓.

**For $(1, 2)$:** $p = 2$, $\; s = 3$, $\; m = 3$, $\; L = 3$. Now the sum wins: $\bar m = 1$, $\bar s = 1$, $\bar p = 0$. $\bar a = 3 + 1 = 4$, $\; \bar b = 1$. (Here, $L = a^2 + ab$, so $2a + b = 4$ ✓.)

**What has changed:** the *graph* is the same, but the gradient flows through the other branch.

**Where both are equal** ($ab = a + b$, for example $a = b = 2$): from the one side, the slope is that of the product, from the other side that of the sum. A kink. A library takes one of the two (or divides it equally between them). The central difference gives the mean of both. So if your gradient check fails *at exactly such a place*, that's no bug. Test at a random other point."""),
    ("help", r"**An open problem. There's no recipe this time.** A model for flooding calculates, from the shape of a valley (10,000 heights) and the rain, how high the water stands in 200 villages after 48 hours. It calculates 5,000 small time steps. The question: *where would we have to raise a dam by one metre so that the villages are helped most?* How do you use what you've learned in this chapter? What's difficult about it, and how do you know that you can trust the answer?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. Turn the question into a loss.** For example: *sum of (water level above the doorstep) × (number of inhabitants) over all the villages.* One number at the end, 10,000 inputs (the heights). That's exactly the case for going **backwards**: one simulation there, one back, and you know for *all* 10,000 places how much one centimetre more would help. By trying out, it would be 10,000 simulations.

(This is an old idea: in weather forecasting and aircraft construction, it's called the *adjoint method*, and it's older than its use in neural networks.)

**2. The memory.** For the way back, you need the state at each of the 5,000 time steps: 10,000 numbers × 5,000 × 8 bytes = 400 MB. That's possible. With a finer model with a million cells, 40 GB: then checkpoints every 70 steps, and calculate the pieces in between again.

**3. The kinks.** A cell is *dry or wet*, a dam *holds or is flooded*. Shortly before it's flooded, one centimetre makes an enormous difference, and shortly after, none. So the gradient is only valid for *small* changes. It says *\"1 cm here helps the most\"*, but not what a whole metre does.

**4. So use the gradient as a signpost,** and not as an answer: take the 30 places with the largest values, and run the real simulation with one metre more for each. 30 simulations instead of 10,000.

**5. Do you trust the gradient?** Gradient check: for 10 random places, raise the height by 1 cm and by 1 mm, simulate, compare. If they agree there, the program is right.

**6. Do you trust the model?** That's the more important question! Compare it with the last three real floods: were the villages flooded that it says? And calculate the gradient for *several* rains, not only for one. A dam that's perfect for the flood of 2019 may be useless for the next one.

**7. What the loss forgets.** Every dam that protects one village sends the water to another. The sum over all the villages takes this into account, but perhaps *one* village gets it much worse so that nine have it better. Look at the list of the losers. And raising is only one measure: *lowering* (a meadow that's allowed to be flooded) shows itself as a negative gradient, and is often cheaper.

Points 3 and 7 are the ones where beginners stumble. The mathematics gives a direction, and people have to decide whether they may go there."""),
], keep=3)
c.maths([
    (r"Dual numbers: $(2 + 3\varepsilon)(5 + \varepsilon)$. What stands beside the $\varepsilon$?", "17", 0.001, r"$2 \cdot 1 + 3 \cdot 5$"),
    (r"$L = (wx)^2 + w$ with $w = 2$ and $x = 3$. What's $\bar w$?", "37", 0.001, r"Two paths: $2 \cdot 6 \cdot 3$ and $1$."),
    (r"$L = \max(a, b) \cdot c$ with $a = 4, \; b = 7, \; c = 2$. What's $\bar b$?", "2", 0.001, r"$b$ is the winner and gets everything."),
    (r"400 layers, and you keep only every 20th one. How many layers have to be in memory at the same time at most (checkpoints plus one block)?", "40", 0.5, r"$20 + 20$"),
], keep=5)
c.coding([
    ("Write `backward(nodes)`: `nodes` is a list in the order of the calculation. Each node is a pair `(parents, slopes)`: the numbers of its parents, and the local slope for each of them. The last node is the loss. Return the list of all the gradients. A parent can also appear twice in the same node.",
     "def backward(nodes):\n    # TODO\n    pass\n\n# x = 2, y = 3, m = x * y, s = m + x\nprint(backward([([], []), ([], []), ([0, 1], [3, 2]), ([2, 0], [1, 1])]))",
     "def backward(nodes):\n    grad = [0] * len(nodes)\n    grad[-1] = 1\n    for i in range(len(nodes) - 1, -1, -1):\n        for parent, slope in zip(*nodes[i]):\n            grad[parent] += slope * grad[i]\n    return grad\n\n# x = 2, y = 3, m = x * y, s = m + x\nprint(backward([([], []), ([], []), ([0, 1], [3, 2]), ([2, 0], [1, 1])]))",
     "_n = [([], []), ([], []), ([0, 1], [3, 2]), ([2, 0], [1, 1])]\nassert backward(_n) is not None, 'nothing is returned yet'\nassert backward(_n) == [4, 2, 1, 1], 'x has two paths: add them'\nassert backward([([], []), ([0, 0], [5, 5])]) == [10, 1], 'x * x: the same parent twice'\nassert backward([([], []), ([], []), ([0], [7])]) == [7, 0, 1], 'a node that is not used gets 0'\nassert backward([([], []), ([0], [2]), ([1], [3]), ([2, 1], [1, 10])]) == [26, 13, 1, 1]",
     ["Start with a list of zeros, and 1 for the last node.", "From back to front: `grad[parent] += slope * grad[i]`."]),
], keep=2)
s = c.block("u-summary")["data"]["points"]
for p in (r"Forward mode with dual numbers: calculate with (value, slope), one run per input.", "Save memory: keep only a few checkpoints, and calculate the rest again.", "Kinks are harmless, but rounding and argmax stop the gradient without a warning."):
    if p not in s:
        s.append(p)
c.save()
