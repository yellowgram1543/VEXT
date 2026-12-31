"""
Deepens A3.5 SVD: a matrix as a sum of simple layers, reading a table of customers, noise and small singular values, a fast randomized SVD.

Run from the repo root (needs scikit-learn only for the last code block):  python3 scripts/content/deepen/a3_5_svd.py
"""
from deepen_kit import *  # noqa: F403

import numpy as np

A = np.array([[2, 2], [-1, 1.0]])
L1 = 8 ** 0.5 * np.outer([1, 0], [2 ** -0.5, 2 ** -0.5])
L2 = 2 ** 0.5 * np.outer([0, 1], [-(2 ** -0.5), 2 ** -0.5])
assert np.allclose(L1, [[2, 2], [0, 0]]) and np.allclose(L2, [[0, 0], [-1, 1]]) and np.allclose(L1 + L2, A)
CUPS = np.array([[8, 7, 1, 0], [9, 8, 0, 1], [1, 0, 7, 9], [0, 1, 6, 8], [5, 4, 4, 5.0]])
U, S, V = np.linalg.svd(CUPS, full_matrices=False)
sg = np.sign(U[0, :2])
U2, V2 = U[:, :2] * sg, V[:2] * sg[:, None]
print("cups", S.round(2), U2.round(2), V2.round(2), (S ** 2 / (S ** 2).sum()).round(3), sep="\n")
SHARE = (S[:2] ** 2).sum() / (S ** 2).sum()
assert SHARE > 0.98
B = (U[:, :2] * S[:2]) @ V[:2]

r = np.random.default_rng(0)
Q1, Q2 = np.linalg.qr(r.normal(size=(20, 20)))[0], np.linalg.qr(r.normal(size=(20, 20)))[0]
NOISE = []
for kappa in (10, 1e3, 1e6):
    s = np.logspace(0, -np.log10(kappa), 20)
    M = Q1 * s @ Q2.T
    e = []
    for _ in range(200):
        x = Q2[:, :8] @ r.normal(size=8)                      # the truth lives in the strong directions
        b = M @ x + 0.001 * r.normal(size=20)
        c = Q1.T @ b
        cut = s > 0.01
        e.append([np.linalg.norm(Q2 @ f - x) / np.linalg.norm(x) for f in (c / s, np.where(cut, c / s, 0), c * s / (s ** 2 + 1e-4))])
    NOISE.append([f"{kappa:,.0f}"] + [f"{100 * v:,.1f}%" if v < 10 else f"{100 * v:,.0f}%" for v in np.mean(e, 0)])
print("noise", *NOISE, sep="\n")

CODE_LAYERS = """import numpy as np
cups = np.array([[8, 7, 1, 0], [9, 8, 0, 1], [1, 0, 7, 9], [0, 1, 6, 8], [5, 4, 4, 5.0]])
items = ['chai', 'ginger chai', 'lassi', 'ice coffee']
who = ['Anna', 'Ben', 'Cem', 'Dora', 'Emil']
U, s, Vt = np.linalg.svd(cups, full_matrices=False)

print('singular values:', s.round(1))
print('share of the whole table:', (s ** 2 / (s ** 2).sum()).round(3))
for k in range(2):
    sign = np.sign(U[0, k])                                   # both signs may be flipped together
    print(f'layer {k + 1}: items ', dict(zip(items, (sign * Vt[k]).round(2).tolist())))
    print(f'         people', dict(zip(who, (sign * U[:, k]).round(2).tolist())))
rebuilt = np.zeros((5, 4))
for k in range(4):
    rebuilt += s[k] * np.outer(U[:, k], Vt[k])                # add one layer after the other
    print(f'after {k + 1} layers, the largest error is {np.abs(cups - rebuilt).max():.2f} cups')"""

CODE_FAST = """import numpy as np
import time
rng = np.random.default_rng(0)

m, n, true_rank = 800, 500, 15                              # a large table with 15 hidden patterns, plus noise
A = rng.normal(size=(m, true_rank)) @ rng.normal(size=(true_rank, n)) + 0.5 * rng.normal(size=(m, n))

def fast_svd(A, k, extra=10, rounds=2):
    Y = A @ rng.normal(size=(A.shape[1], k + extra))          # 1. where does A send a few random arrows?
    for _ in range(rounds):                                   #    power iteration makes the strong directions stronger
        Y = A @ (A.T @ np.linalg.qr(Y)[0])
    Q = np.linalg.qr(Y)[0]                                    # 2. a tidy basis for this small room
    U, s, Vt = np.linalg.svd(Q.T @ A, full_matrices=False)    # 3. an exact SVD of a tiny matrix (25 x 500)
    return (Q @ U)[:, :k], s[:k], Vt[:k]

start = time.perf_counter(); s = np.linalg.svd(A, compute_uv=True, full_matrices=False)[1]; slow = time.perf_counter() - start
start = time.perf_counter(); f = fast_svd(A, 15)[1]; fast = time.perf_counter() - start
print('exact, the first 5 :', s[:5].round(2))
print('random, the first 5:', f[:5].round(2))
print('all 15 right to within a millionth:', np.allclose(f, s[:15], rtol=1e-6))
print('faster than the exact way:', slow > fast)"""

c = Chapter("matrix-decompositions", "05-singular-value-decomposition")
c.after("u-story", callout("u-map", "key-idea", "What this chapter is about", r"""
If you could take only one tool from linear algebra with you, it should be this one. Five parts:

1. **The idea:** every matrix rotates, stretches, and rotates again.
2. **Calculating it** by hand.
3. **Layers:** a table as a sum of simple patterns.
4. **What the numbers reveal:** rank, stretching, and how sensitive a problem is.
5. **Solving what can't be solved:** the pseudo-inverse, and what to do with tiny singular values.

You need eigenvalues of symmetric matrices (A3.2) and orthogonal matrices (A2.4). A good place for a break is after part 3."""))
c.after("u-fill",
    callout("u-layers", "key-idea", "Part 3: A matrix is a sum of simple layers", r"""
Multiply $U\Sigma V^\top$ out in another way, column by column:

$$A = \sigma_1\, \mathbf u_1 \mathbf v_1^\top + \sigma_2\, \mathbf u_2 \mathbf v_2^\top + \dots$$

Each term is a complete table of the same size as $A$, but an extremely simple one: *one* pattern for the rows times *one* pattern for the columns (rank 1). $\sigma_i$ says how strong this layer is.

The layers are sorted: the first one explains as much as a single layer can explain at all, the second one as much as possible of the rest, and so on. If you stop after a few layers, you've got the best short description of the table (more about it in A3.6)."""),
    worked("u-we-layers", "Take [[2, 2], [−1, 1]] apart into two layers", [
        ("What we already know", r"$\sigma_1 = 2\sqrt2, \; \mathbf u_1 = (1, 0), \; \mathbf v_1 = \frac{1}{\sqrt2}(1, 1)$. And $\sigma_2 = \sqrt2, \; \mathbf u_2 = (0, 1), \; \mathbf v_2 = \frac{1}{\sqrt2}(-1, 1)$."),
        ("Layer 1", r"$2\sqrt2 \cdot \frac{1}{\sqrt2} \begin{pmatrix} 1 \\ 0 \end{pmatrix} (1 \;\; 1) = \begin{pmatrix} 2&2\\0&0 \end{pmatrix}$."),
        ("Layer 2", r"$\sqrt2 \cdot \frac{1}{\sqrt2} \begin{pmatrix} 0 \\ 1 \end{pmatrix} (-1 \;\; 1) = \begin{pmatrix} 0&0\\-1&1 \end{pmatrix}$."),
        ("Together", r"$\begin{pmatrix} 2&2\\-1&1 \end{pmatrix}$ ✓."),
        ("How much is in each layer?", r"The squares: $8$ and $2$. Together 10, and that's also the sum of all the squared entries: $4 + 4 + 1 + 1$. So layer 1 contains 80%.")],
        "The sum of the squared singular values is the sum of all the squared entries. That's why one speaks of 'shares of the whole'."),
    compare("u-table-cups", "Five customers, four drinks: cups per month, and in brackets what two layers make of it", ["", "chai", "ginger chai", "lassi", "ice coffee"], [[w] + [f"{a:g} ({b:.1f})" for a, b in zip(x, y)] for w, x, y in zip(("Anna", "Ben", "Cem", "Dora", "Emil"), CUPS, B)]),
    worked("u-we-cups", "Read the two layers", [
        ("The strengths", rf"$\sigma = {S[0]:.1f}, \; {S[1]:.1f}, \; {S[2]:.1f}, \; {S[3]:.1f}$. The first two contain ${100 * SHARE:.0f}\%$ of the table."),
        ("Layer 1", rf"The drinks: all with the same sign (${', '.join(f'{v:.2f}' for v in V2[0])}$). This is *how much somebody drinks at all*, and an average mixture."),
        ("Layer 2", rf"The drinks: ${', '.join(f'{v:.2f}' for v in V2[1])}$. Plus for hot, minus for cold! Nobody has told the computer that there are hot and cold drinks."),
        ("The people in layer 2", rf"Anna ${U2[0, 1]:.2f}$, Ben ${U2[1, 1]:.2f}$, Cem ${U2[2, 1]:.2f}$, Dora ${U2[3, 1]:.2f}$, Emil ${U2[4, 1]:.2f}$. Anna and Ben like it hot, Cem and Dora like it cold, and Emil has no preference."),
        ("Instead of four numbers per person", r"two: *how much?* and *hot or cold?* With 10,000 customers and 500 products, it's perhaps 20 instead of 500.")],
        "Recommendation systems, search engines and PCA are based on exactly this observation: tables about people contain few real patterns."))
c.after("u-we-pinv",
    compare("u-table-noise", "20 unknowns, noise of one thousandth on the right side. Error of the solution", ["Condition number κ", "Simply solving", "Leave out σ below 0.01", "Damp (ridge, λ = 0.0001)"], NOISE),
    worked("u-we-noise", "What do tiny singular values do?", [
        ("Solving means dividing", r"In the direction $\mathbf v_i$, the solution is $\frac{\mathbf u_i^\top \mathbf b}{\sigma_i}$. If $\sigma_i = 0.000001$, you multiply the noise there by a million!"),
        ("The first column", rf"With $\kappa = 10$, everything is all right. With a million, the error is {NOISE[2][1].replace('%', ' percent')}: the solution consists of nothing but amplified noise."),
        ("Leave out", r"Throw away all the directions with a tiny $\sigma$ (*truncated SVD*). You know nothing about them anyway, because the noise is larger than the signal there."),
        ("Damp", r"Replace $\frac1\sigma$ by $\frac{\sigma}{\sigma^2 + \lambda}$. For a large $\sigma$, that's nearly the same. For a tiny one, it goes towards 0 instead of infinity. This is exactly **ridge regression** (B2.4)!"),
        ("With numbers", r"$\lambda = 0.0001$. For $\sigma = 1$: $0.9999$ instead of $1$. For $\sigma = 0.0001$: $1$ instead of $10{,}000$.")],
        "The SVD shows you which questions your data can answer. Regularization means: don't invent an answer to the others."))
c.after("r-code-svd", runnable("r-code-layers", "Who likes it hot? Two layers of a table", CODE_LAYERS))
c.after("r-code-cond", runnable("r-code-fast", "The way you'd do it at work: a randomized SVD for large tables", CODE_FAST))
c.practices([
    ("calculator", r"$A = \begin{pmatrix} 3 & 0 \\ 4 & 5 \end{pmatrix}$. Calculate $A^\top A$, both singular values, $\mathbf v_1$ and $\mathbf u_1$ by hand. Write down the first layer $\sigma_1 \mathbf u_1 \mathbf v_1^\top$. How many percent of the table does it contain, and how large is the condition number? Check with the determinant.",
     r"""**$A^\top A$** $= \begin{pmatrix} 9 + 16 & 20 \\ 20 & 25 \end{pmatrix} = \begin{pmatrix} 25 & 20 \\ 20 & 25 \end{pmatrix}$.

**Eigenvalues:** $25 \pm 20$, so $45$ and $5$. $\sigma_1 = \sqrt{45} = 6.71$, $\; \sigma_2 = \sqrt5 = 2.24$.

**$\mathbf v_1$** $= \frac{1}{\sqrt2}(1, 1)$.

**$\mathbf u_1$** $= \frac{A \mathbf v_1}{\sigma_1} = \frac{1}{\sqrt2 \cdot \sqrt{45}}(3, 9) = \frac{(3, 9)}{\sqrt{90}} = \frac{1}{\sqrt{10}}(1, 3)$.

**The first layer:** $\sigma_1 \mathbf u_1 \mathbf v_1^\top = \frac{\sqrt{45}}{\sqrt{10}\sqrt2} \begin{pmatrix} 1&1\\3&3 \end{pmatrix} = 1.5 \begin{pmatrix} 1&1\\3&3 \end{pmatrix} = \begin{pmatrix} 1.5&1.5\\4.5&4.5 \end{pmatrix}$.

The rest: $A$ minus this layer $= \begin{pmatrix} 1.5&-1.5\\-0.5&0.5 \end{pmatrix}$. That's the second layer (also of rank 1 ✓).

**Share:** $\frac{45}{45 + 5} = 90\%$. (Sum of the squared entries: $9 + 0 + 16 + 25 = 50$ ✓.)

**Condition number:** $\frac{6.71}{2.24} = 3$. Harmless.

**The determinant:** $15$. And $\sigma_1 \sigma_2 = \sqrt{45 \cdot 5} = \sqrt{225} = 15$ ✓. (The product of the singular values is always the absolute value of the determinant.)"""),
    ("help", r"**An open problem. There's no recipe this time.** 900 teachers have rated 60 pieces of teaching material with 1 to 5 stars. Many boxes are empty: on average, each teacher has rated 12. Somebody fills the gaps with 0, calculates the SVD, and announces: *\"The first pattern explains 71%, so there's basically only one kind of taste among teachers.\"* What's wrong with it? How would you do it better, and what could the school authority really do with the result?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. Zero isn't a rating.** A 0 says *\"far worse than the worst\"*. 80% of the table now consists of such invented zeros. The first pattern then mostly describes *who has rated much, and what has been rated often*. That's popularity, not taste.

**2. The 71%.** Even without the zeros, the first layer would be large, because all the ratings are positive (mostly 3 to 5). It simply contains the *average*. So first take away the mean of each piece of material (and of each teacher: some always give 5). Only the *differences* contain taste. After that, the first layer will perhaps explain 15%.

**3. Fill the gaps better.**

- *Simple:* put 0 into the gaps **after** subtracting the means. Then 0 means *\"as expected\"*. That's acceptable.
- *Better:* iterate. Fill, calculate the SVD with 3 layers, replace the gaps with the new values, and again, until nothing changes.
- *Usual:* only calculate the error over the boxes that are really filled, with a penalty for large numbers (matrix factorization).

**4. How many patterns?** Hide 10% of the ratings that exist. How well are they predicted with 1, 2, 3, 5 layers? Take the number with the smallest error, and not the share explained.

**5. The gaps aren't random.** Teachers rate what they've used, and they use what they like. Really bad material perhaps has few ratings, all of them mediocre. The table can't know that. Perhaps ask 50 teachers to rate 10 *randomly drawn* pieces each.

**6. What for?** Not to rank the teachers! But for example:

- *Recommend:* \"Colleagues with a similar taste liked this.\"
- *See the gaps:* if pattern 2 is *much group work ↔ much individual work*, and there's hardly any material on one side, then let somebody write it.
- *Divide the budget:* don't buy the 10 pieces with the best mean. They may all serve the same half of the teachers. Better: choose so that everybody finds something.

**7. And how do you know what a pattern means?** Look at the three pieces with the largest and the three with the smallest numbers, and ask teachers what the difference is. Give it a name only after that. If nobody finds one, it's perhaps noise.

Points 1 and 2 are the most frequent mistakes with this method."""),
], keep=3)
c.maths([
    (r"The singular values are 6, 3 and 2. How many percent of the table does the first layer contain? (1 decimal)", "73.5", 0.05, r"$\frac{36}{36 + 9 + 4}$"),
    (r"The first layer of a $2 \times 2$ matrix is $\sigma_1 = 10$ times $\mathbf u_1 = (0.6, 0.8)$ times $\mathbf v_1 = (1, 0)$. What stands at the bottom left?", "8", 0.001, r"$10 \cdot 0.8 \cdot 1$"),
    (r"Damping with $\lambda = 1$: by what do you multiply in a direction with $\sigma = 0.5$, instead of by $\frac1\sigma = 2$?", "0.4", 0.001, r"$\frac{0.5}{0.25 + 1}$"),
    (r"A $2 \times 2$ matrix has the determinant $-12$ and $\sigma_1 = 6$. What's $\sigma_2$?", "2", 0.001, r"$\sigma_1 \sigma_2 = |\det A|$"),
], keep=5)
c.coding([
    ("Write `calm_solve(A, b, lam)`: solve $A\\mathbf x = \\mathbf b$ with the SVD, but replace $\\frac{1}{\\sigma}$ by $\\frac{\\sigma}{\\sigma^2 + \\text{lam}}$. For `lam = 0`, a singular value below `1e-12` must give 0 instead of an error. Return a NumPy array.",
     "import numpy as np\n\ndef calm_solve(A, b, lam):\n    # TODO\n    pass\n\nprint(calm_solve(np.array([[2.0, 0], [0, 4]]), np.array([2.0, 4]), 0))",
     "import numpy as np\n\ndef calm_solve(A, b, lam):\n    U, s, Vt = np.linalg.svd(np.asarray(A, float), full_matrices=False)\n    factor = np.where(s < 1e-12, 0, s / np.where(s < 1e-12, 1, s ** 2 + lam))\n    return Vt.T @ (factor * (U.T @ b))\n\nprint(calm_solve(np.array([[2.0, 0], [0, 4]]), np.array([2.0, 4]), 0))",
     "import numpy as np\n_a, _b = np.array([[2.0, 0], [0, 4]]), np.array([2.0, 4])\nassert calm_solve(_a, _b, 0) is not None, 'nothing is returned yet'\nassert np.allclose(calm_solve(_a, _b, 0), [1, 1])\nassert np.allclose(calm_solve(_a, _b, 4), [0.5, 0.8]), 'weak directions are damped more'\n_g = np.random.default_rng(0)\n_X, _y = _g.normal(size=(12, 3)), _g.normal(size=12)\nassert np.allclose(calm_solve(_X, _y, 2), np.linalg.solve(_X.T @ _X + 2 * np.eye(3), _X.T @ _y)), 'this is ridge regression'\nassert np.allclose(calm_solve(np.ones((2, 2)), np.array([2.0, 2]), 0), [1, 1]), 'a singular matrix must not crash'",
     ["`U, s, Vt = np.linalg.svd(A, full_matrices=False)`", "The solution: `Vt.T @ (factor * (U.T @ b))`."]),
], keep=2)
s = c.block("u-summary")["data"]["points"]
for p in ("A matrix is a sum of layers, each one pattern for the rows times one for the columns. The first ones explain the most.", "Tiny singular values amplify noise. Leave them out, or damp them: that's ridge regression."):
    if p not in s:
        s.append(p)
c.save()
