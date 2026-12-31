"""
Deepens A2.1 Norms: which centre belongs to which norm, bounds, the triangle inequality proved, matrix norms, clipping, many dimensions.

Run from the repo root:  python3 scripts/content/deepen/a2_1_norms.py
"""
from deepen_kit import *  # noqa: F403

import numpy as np

V = [2, 4, 9]
grid = np.linspace(0, 12, 12001)
best = lambda f: grid[np.argmin([f(np.array(V) - c) for c in grid])]
assert near(best(lambda e: np.abs(e).sum()), 4, 0.002) and near(best(lambda e: (e ** 2).sum()), 5, 0.002) and near(best(lambda e: np.abs(e).max()), 5.5, 0.002)
M = np.array([[3, 0], [4, 5]])
assert near(np.linalg.norm(M), 50 ** 0.5, 1e-9) and near(np.linalg.norm(M, 2), 45 ** 0.5, 1e-9) and near(np.linalg.norm(M @ [1, 1] / 2 ** 0.5), 45 ** 0.5, 1e-9)
assert near(np.linalg.norm([6, 8]), 10) and np.allclose(np.array([6, 8]) * 2 / 10, [1.2, 1.6])
r = np.random.default_rng(0)
DIM = []
for n in (2, 100, 10000):
    X = r.normal(size=(2000 if n < 10000 else 300, n))
    L = np.linalg.norm(X, axis=1)
    DIM.append([f"{n:,}", f"{np.abs(X).max(1).mean():.1f}", f"{L.mean():.1f}", f"{np.abs(X).sum(1).mean():,.0f}", f"{100 * L.std() / L.mean():.1f}%"])
print(DIM)

TRACE = """x = [3, -4, 0]
sizes = [abs(v) for v in x]
l1 = sum(sizes)
l2 = sum(v * v for v in x) ** 0.5
largest = max(sizes)
unit = [round(v / l2, 1) for v in x]"""

CODE_CENTRE = """import numpy as np
errors = {'sum of the distances (L1)': lambda e: np.abs(e).sum(), 'sum of the squares (L2)': lambda e: (e ** 2).sum(), 'largest distance (L-infinity)': lambda e: np.abs(e).max()}
places = np.linspace(0, 1000, 100001)
for people in ([2, 4, 9], [2, 4, 900]):
    people = np.array(people)
    print('people at', people, '| mean', people.mean().round(1), '| median', np.median(people), '| middle of the extremes', (people.min() + people.max()) / 2)
    for name, f in errors.items():
        cost = [f(people - c) for c in places]
        print(f'   {name:<30} best place: {places[int(np.argmin(cost))]:.1f}')"""

CODE_CLIP = """import numpy as np
rng = np.random.default_rng(0)

def clip(g, limit):                                           # keep the direction, and shorten the length if necessary
    length = np.linalg.norm(g)
    return g if length <= limit else g * limit / length

# a valley with one steep cliff: gradient descent with and without clipping
grad = lambda w: np.array([0.2 * w[0], 0.2 * w[1]]) + (np.array([400.0, 0]) if abs(w[0] - 3) < 0.4 else 0)
for limit in (np.inf, 1.0):
    w = np.array([6.0, 2.0])
    worst = 0
    for _ in range(300):
        w = w - 0.3 * clip(grad(w), limit)
        worst = max(worst, np.linalg.norm(w))
    print(f'limit {limit}: farthest away {worst:>6.1f}, at the end {np.linalg.norm(w):.3f} from the goal')"""

CODE_WORK = """import numpy as np
x = np.array([3.0, -4.0, 12.0])
print('L1', np.linalg.norm(x, 1), '| L2', np.linalg.norm(x), '| L-infinity', np.linalg.norm(x, np.inf))

X = np.array([[3.0, 4.0], [6.0, 8.0], [0.0, 2.0]])            # one row per example
print('length of each row:', np.linalg.norm(X, axis=1))       # without axis, you'd get ONE number for the whole table!
print('rows with length 1:'); print(X / np.linalg.norm(X, axis=1, keepdims=True))

A = np.array([[3.0, 0.0], [4.0, 5.0]])
print('Frobenius', np.linalg.norm(A).round(3), '| spectral', np.linalg.norm(A, 2).round(3))
rng = np.random.default_rng(0)
d = rng.normal(size=(2, 100000))
print('largest stretching over 100,000 random directions:', (np.linalg.norm(A @ d, axis=0) / np.linalg.norm(d, axis=0)).max().round(3))"""

c = Chapter("analytic-geometry", "01-norms")
c.after("story-two-distances", callout("u-map", "key-idea", "What this chapter is about", r"""
*How large is this?* For a number, that's easy. For a list of a million numbers, it's a decision. Five parts:

1. **The three rulers:** L1, L2 and L-infinity.
2. **What each of them cares about:** mean, median, or the extremes.
3. **Rules and proofs:** why a detour is never shorter.
4. **The size of a matrix.**
5. **In machine learning:** length 1, shortening gradients, and many dimensions.

You need vectors (A1.4). A good place for a break is after part 3."""))
c.after("worked-example-3d",
    callout("u-centre", "key-idea", "Part 2: Every ruler has its own idea of the middle", r"""
Three people stand along a path, at 2, 4 and 9. Where should the cart $c$ stand, so that it's *as near as possible to everybody*? This depends on how you add up the three distances:

- **L1:** the smallest *sum* of the distances. The answer is the **median**.
- **L2:** the smallest sum of the *squares*. The answer is the **mean**.
- **L-infinity:** the smallest *largest* distance. The answer is the **middle between the two extremes**.

So when you choose a norm for the errors of a model, you're deciding which kind of middle it predicts, whether you know it or not."""),
    worked("u-we-centre", "Three middles for 2, 4 and 9", [
        ("L1, cart at 4", r"$2 + 0 + 5 = 7$. At 5, it would be $3 + 1 + 4 = 8$: one step to the right brings one person nearer, and takes two further away."),
        ("L2, cart at 5", r"$9 + 1 + 16 = 26$. At 4: $4 + 0 + 25 = 29$. The mean $\frac{2 + 4 + 9}{3} = 5$ is best."),
        ("L-infinity, cart at 5.5", r"The farthest person is $3.5$ away, on the left as well as on the right. Any other place makes one of the two sides longer."),
        ("Now the last person walks to 900", r"Median: still 4. Mean: 302. Middle of the extremes: 451."),
        ("The consequence", r"L1 ignores a single far-off value, L2 is pulled along, and L-infinity only listens to the extremes.")],
        "With typing errors in the data: L1. With honest, normal noise: L2. If the worst case must not be bad: L-infinity."),
    quick("u-qc-centre", "Five people stand at 1, 2, 3, 10 and 14. Where is the sum of the (ordinary) distances smallest?", "3", r"At the median: the middle one of the five."))
c.after("counterexample-l0",
    worked("u-we-proof", "Part 3: Why is a detour never shorter? The proof for L2", [
        ("What we want to show", r"$\|\mathbf x + \mathbf y\| \le \|\mathbf x\| + \|\mathbf y\|$."),
        ("Square the left side", r"$\|\mathbf x + \mathbf y\|^2 = \|\mathbf x\|^2 + 2\,\mathbf x^\top \mathbf y + \|\mathbf y\|^2$."),
        ("The middle term", r"The dot product is never larger than the product of the lengths: $\mathbf x^\top \mathbf y \le \|\mathbf x\| \, \|\mathbf y\|$. (This is the Cauchy–Schwarz inequality. You'll see in A2.3 why: a cosine is never larger than 1.)"),
        ("Put it in", r"$\|\mathbf x + \mathbf y\|^2 \le \|\mathbf x\|^2 + 2 \|\mathbf x\|\,\|\mathbf y\| + \|\mathbf y\|^2 = (\|\mathbf x\| + \|\mathbf y\|)^2$. Take the root ✓."),
        ("When are they equal?", r"If both point in exactly the same direction. Then there's no detour."),
        ("For L1, it's even easier", r"$|x_i + y_i| \le |x_i| + |y_i|$ for each component. Add them all up ✓.")],
        "Whoever invents a new 'distance' for data should check exactly this. Without it, many search methods (B3.7) give wrong answers."),
    worked("u-we-bounds", "How far apart can the three norms be?", [
        ("Always", r"$\|\mathbf x\|_\infty \le \|\mathbf x\|_2 \le \|\mathbf x\|_1$."),
        ("And upwards", r"$\|\mathbf x\|_1 \le \sqrt n \, \|\mathbf x\|_2$ and $\|\mathbf x\|_2 \le \sqrt n \, \|\mathbf x\|_\infty$."),
        ("One extreme", r"$(5, 0, 0, 0)$: $5, 5, 5$. All the size is in one place, and the norms agree."),
        ("The other one", r"$(5, 5, 5, 5)$: $\|\cdot\|_\infty = 5, \; \|\cdot\|_2 = 10, \; \|\cdot\|_1 = 20$. Twice as large each time, because $\sqrt 4 = 2$."),
        ("What it's good for", r"The ratio $\frac{\|\mathbf x\|_1}{\|\mathbf x\|_2}$ tells you how *spread out* a vector is: near 1, a single component dominates. Near $\sqrt n$, all are equally large.")],
        "For a given L2 length, L1 is smallest on the axes. That's another way of seeing why the lasso likes zeros."),
    callout("u-matrix-norm", "definition", "Part 4: How large is a matrix?", r"""
There are two natural answers.

**[[Frobenius norm]]:** treat the matrix as one long list of numbers, and take the L2 norm.

$$\|A\|_F = \sqrt{\sum_{i,j} A_{ij}^2}$$

**[[Spectral norm]]:** ask what the matrix *does*. By how much can it stretch a vector at most?

$$\|A\|_2 = \max_{\mathbf x \ne 0} \frac{\|A\mathbf x\|}{\|\mathbf x\|}$$

The first one is quick to calculate. The second one says something about consequences: if the input changes by a length of $0.01$, the output changes by at most $0.01 \cdot \|A\|_2$. (It's the largest *singular value*, A3.5.)"""),
    worked("u-we-matrix", "Both norms for one matrix", [
        ("The matrix", r"$A = \begin{pmatrix} 3 & 0 \\ 4 & 5 \end{pmatrix}$."),
        ("Frobenius", r"$\sqrt{9 + 0 + 16 + 25} = \sqrt{50} = 7.07$."),
        ("Try some directions", r"$(1, 0) \to (3, 4)$: stretched by $5$. $\; (0, 1) \to (0, 5)$: also by $5$."),
        ("Diagonally", r"$(1, 1) \to (3, 9)$: length $\sqrt{90}$, before $\sqrt2$. Stretched by $\sqrt{45} = 6.71$. That's the most there is."),
        ("Compare", r"$6.71 \le 7.07$. The spectral norm is never larger than the Frobenius norm.")],
        "In a network with 50 layers, the stretchings multiply. 1.1 per layer makes 117, and 0.9 makes 0.005. That's the problem of exploding and vanishing gradients (C1.3)."))
c.after("think-aloud-choosing",
    worked("u-we-clip", "Part 5: Shorten a gradient without turning it", [
        ("The problem", r"In training, the gradient is suddenly huge: $\mathbf g = (6, 8)$, although it's usually around 1. One such step can ruin everything."),
        ("Its length", r"$\sqrt{36 + 64} = 10$. Our limit: $2$."),
        ("Shorten", r"$\mathbf g \cdot \frac{2}{10} = (1.2, \; 1.6)$. Length 2 ✓. The *direction* is the same."),
        ("The other way", r"Cut off every component at 2: $(2, 2)$. That points in a different direction! Before 4 to 3, now 1 to 1."),
        ("In practice", r"*Gradient clipping by norm* is part of the training of nearly every language model, usually with the limit 1.")],
        "Multiplying by a number changes the length, and never the direction. That's what homogeneity is good for."),
    worked("u-we-unit", "Everything to the length 1", [
        ("Why?", r"Two texts on the same topic, one short and one long: the word counts are $(1, 2)$ and $(10, 20)$. Their distance is large, although they say the same thing."),
        ("Divide by the length", r"$\frac{(1, 2)}{\sqrt5} = (0.45, 0.89)$ and $\frac{(10, 20)}{\sqrt{500}} = (0.45, 0.89)$. The same!"),
        ("What remains", r"Only the direction. Nearly all search engines with embeddings store vectors with the length 1."),
        ("Careful", r"The zero vector has no direction. Dividing by 0 gives `nan`. So add a tiny number below, or treat it separately.")],
        "Normalizing throws the size away. Do it only if the size really doesn't matter."),
    compare("u-table-dim", "Random vectors with components around ±1: what the norms measure", ["Number of components", "L-infinity", "L2", "L1", "How much L2 varies from vector to vector"], DIM),
    worked("u-we-dim", "What happens in many dimensions?", [
        ("L2 grows with the root", rf"With 100 components, about $\sqrt{{100}} = 10$. With 10,000, about $100$. So lengths from different numbers of dimensions can't be compared. Divide by $\sqrt n$ first."),
        ("L-infinity hardly grows", rf"From ${DIM[0][1]}$ to only ${DIM[2][1]}$."),
        ("And the strangest thing", rf"All random vectors have practically the *same* length: with 10,000 components, it varies by only {DIM[2][4].replace('%', '')} percent. They all lie on a thin shell."),
        ("Where it matters", r"When you initialize the weights of a network (C2) and when you judge distances between embeddings (B3.1).")],
        "Our feeling for lengths comes from 3 dimensions. In 1,000 dimensions, it's wrong more often than right."))
c.understand.append(summary(["A norm assigns every vector a size. It must follow three rules: scaling, no shorter detours, and only the zero vector has size 0.", "L1 adds up, L2 is Pythagoras, and L-infinity takes the largest one.", "L1 belongs to the median, L2 to the mean, and L-infinity to the middle of the extremes.", "The squared L2 norm and the number of non-zeros are useful, but they aren't norms.",
    "Frobenius: a matrix as a list. Spectral norm: by how much it can stretch at most.", "Scaling changes the length and keeps the direction: unit vectors, gradient clipping.", "In many dimensions, L2 grows like the square root of the number of components."],
    [r"\|\mathbf x\|_1 = \sum |x_i|", r"\|\mathbf x\|_2 = \sqrt{\sum x_i^2}", r"\|\mathbf x\|_\infty = \max |x_i|"])) if not any(b["id"] == "u-summary" for b in c.understand) else None
c.after("r-worked-negative",
    trace_block("r-trace", "Five sizes of one vector", TRACE, ["The vector.", "All components without their sign.", "L1: add them up.", "L2: square, add, take the root.", "L-infinity: the largest one.", "Divided by its length: the unit vector. Its L2 norm is 1."], [(2, "l1"), (3, "l2"), (5, "unit")]),
    runnable("r-code-centre", "Which middle belongs to which norm?", CODE_CENTRE),
    runnable("r-code-clip", "A cliff in the valley, with and without clipping", CODE_CLIP),
    runnable("r-code-work", "The way you'd do it at work: NumPy, rows and matrices", CODE_WORK),
    spot("Find the flaw", [r"We compare $\mathbf a = (3, 4)$ and $\mathbf b = (0, 6)$.", r"$\|\mathbf a\|_2 = 5$ and $\|\mathbf b\|_2 = 6$, so for L2, $\mathbf b$ is larger.",
        r"If $\mathbf b$ is larger than $\mathbf a$ in one norm, then it's larger in every norm.", r"For the L1 norm, we get $7$ for $\mathbf a$."], 2,
        r"The *order* can change: in L1, $\mathbf a$ has $7$ and $\mathbf b$ only $6$. The norms agree roughly (up to a factor of $\sqrt n$), but not on who's larger."),
    matching("Which norm do you take?", [("A few typing errors in the data, and they shouldn't matter", "L1 norm of the errors"), ("Normal noise, and an easy derivative", "Squared L2 norm of the errors"), ("No single part may be off by more than 0.1 mm", "L-infinity norm of the errors"), ("How much can this layer amplify a disturbance?", "Spectral norm"), ("How large are all the weights of this layer together?", "Frobenius norm")],
        "First ask what 'large' should mean for your problem. Then the norm is clear."),
    cards([("L1 norm", "Sum of the absolute values"), ("L2 norm", "Square, add, take the root"), ("L-infinity norm", "The largest absolute value"), ("Which middle does L1 give?", "The median"), ("Which middle does L2 give?", "The mean"),
           ("Why isn't the squared L2 norm a norm?", "Doubling the vector makes it four times as large."), ("What does the spectral norm measure?", "By how much a matrix can stretch a vector at most."), ("How do you shorten a vector to the length c?", "Multiply it by c / length. The direction stays.")]),
    explain("In 3–5 sentences, explain to a friend why there isn't just one right way of measuring the size of a list of numbers. Use an example with a rickshaw and a drone.", "A drone flies straight to the goal, and a rickshaw has to follow the streets. Both cover the same two differences, for example 3 blocks east and 4 blocks north, but the drone needs 5 and the rickshaw 7. Neither is wrong, because they answer different questions. If I add up errors, every small one counts. If I square them first, the large ones dominate, and if I take the largest one, only the worst case counts. So I first have to decide what matters to me.",
            ["The same differences, two different lengths", "Each way of measuring answers another question", "L1 adds, L2 emphasizes large values, L-infinity takes the worst"]))
c.practices([
    ("calculator", r"$\mathbf x = (1, -2, 2)$ and $\mathbf y = (2, 1, -2)$. Calculate all three norms of $\mathbf x$, of $\mathbf y$ and of $\mathbf x + \mathbf y$, and check the triangle inequality for each norm. Then find a vector with four components that has the L1 norm 4 and the *smallest* possible L2 norm, and one with the *largest* possible.",
     r"""**The norms:**

- $\mathbf x$: $\|\cdot\|_1 = 5, \; \|\cdot\|_2 = 3, \; \|\cdot\|_\infty = 2$.
- $\mathbf y$: $5, \; 3, \; 2$.
- $\mathbf x + \mathbf y = (3, -1, 0)$: $4, \; \sqrt{10} = 3.16, \; 3$.

**Triangle inequality:** $4 \le 10$ ✓, $\; 3.16 \le 6$ ✓, $\; 3 \le 4$ ✓. (For L1, the sum is even *shorter* than each of the two, because some parts cancel each other out.)

**Smallest L2 with L1 = 4:** spread it evenly: $(1, 1, 1, 1)$, L2 $= 2$. That's the bound $\|\mathbf x\|_1 \le \sqrt4 \, \|\mathbf x\|_2$, with equality.

**Largest L2:** everything in one place: $(4, 0, 0, 0)$, L2 $= 4$.

**What this means for models:** if you have a fixed *budget* of L1, L2 is smallest when all weights are equal. So a penalty on the squares likes to spread the weight, and a penalty on the absolute values doesn't care: both vectors cost it the same, 4."""),
    ("help", r"**An open problem. There's no recipe this time.** A health centre weighs and measures children. Each child gets a vector of deviations from the normal growth curves: (weight, height, arm circumference, head circumference, haemoglobin), each in *standard deviations*. A child with $(-1, -1, -1, -1, -1)$ and a child with $(0, 0, -3, 0, 0)$: which one needs help more urgently? The centre wants *one number* per child, so that the nurses know whom to visit first. Which norm (or which combination) do you suggest? What does every norm overlook here?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. The three norms give three different answers.**

- L1: $5$ against $3$. The first child is first.
- L2: $2.24$ against $3$. The second child.
- L-infinity: $1$ against $3$. The second one, clearly.

So the choice of the norm *is* the medical decision. It mustn't be made by the programmer.

**2. What do the doctors say?** An arm circumference of $-3$ is a sign of severe acute malnutrition: an emergency, today. Five times $-1$ is a child that's small and light on the whole: perhaps chronically undernourished, perhaps simply small parents. Also important, but not today. That speaks for L-infinity: *the worst single value counts.*

**3. What every norm overlooks: the sign.** $+3$ in weight and $-3$ in weight have the same norm! For malnutrition, only negative deviations count. So first replace every positive value by 0 (for other questions, such as overweight, a separate number).

**4. All the components count the same.** But haemoglobin at $-2$ and height at $-2$ don't mean the same danger. So weights, or better, a *separate limit* for each value, as the WHO uses them. A weighted norm is still a norm, as long as all weights are positive.

**5. The values belong together.** Low weight *with* normal height is a different (more acute) picture from low weight with low height. No norm sees this. It would need the ratio *weight for height* as an additional component, or the Mahalanobis distance (A5.7).

**6. The course is missing.** A child that fell from $0$ to $-1.5$ within two months is more worrying than one that's always been at $-2$. Take the change as a further component.

**My suggestion:** two steps instead of one number. *Step 1:* does any single value exceed its red limit? Then today. *Step 2:* sort all the others by the weighted sum of the negative deviations. Both can be explained to a nurse in one minute, and she can check them by hand.

**And test it:** take 200 old files, and let two experienced doctors sort them by urgency without seeing your number. Where do you differ? These cases teach you the most."""),
], keep=3)
c.maths([
    (r"People stand at 0, 1, 2, 3 and 14. Where's the *sum of the squared* distances smallest?", "4", 0.001, "The mean."),
    (r"What's the Frobenius norm of $\begin{pmatrix} 1 & 2 \\ 2 & 4 \end{pmatrix}$?", "5", 0.001, r"$\sqrt{1 + 4 + 4 + 16}$"),
    (r"A gradient $(3, 0, -4)$ is shortened to the length 1. What's its first component then?", "0.6", 0.001, r"$\frac35$"),
    (r"A vector with 25 components has the L-infinity norm 2. How large can its L2 norm be at most?", "10", 0.001, r"$\sqrt{25} \cdot 2$"),
], keep=4)
c.coding([
    ("Write `clip_all(gradients, limit)`: `gradients` is a list of lists (one per layer). Calculate ONE common L2 length over all the numbers of all the layers. If it's larger than `limit`, multiply every number by `limit / length`. Return the new lists, rounded to 3 decimals.",
     "def clip_all(gradients, limit):\n    # TODO\n    pass\n\nprint(clip_all([[3, 0], [4]], 1))",
     "def clip_all(gradients, limit):\n    length = sum(v * v for layer in gradients for v in layer) ** 0.5\n    factor = limit / length if length > limit else 1\n    return [[round(v * factor, 3) for v in layer] for layer in gradients]\n\nprint(clip_all([[3, 0], [4]], 1))",
     "assert clip_all([[1]], 5) is not None, 'nothing is returned yet'\nassert clip_all([[3, 0], [4]], 1) == [[0.6, 0], [0.8]], 'one common length for all layers'\nassert clip_all([[0.3], [0.4]], 1) == [[0.3], [0.4]], 'already short enough'\nassert clip_all([[0, 0]], 1) == [[0, 0]], 'do not divide by zero'\nassert clip_all([[-6, 8]], 5) == [[-3, 4]]",
     ["Add up the squares over all layers first, then take the root.", "One factor for everything keeps the direction."]),
], keep=2)
c.glossary(("Frobenius norm", "The L2 norm of all the entries of a matrix.", r"\sqrt{\sum_{ij} A_{ij}^2}"), ("Spectral norm", "By how much a matrix can stretch a vector at most.", r"\max \frac{\|A\mathbf x\|}{\|\mathbf x\|}"))
c.save()
