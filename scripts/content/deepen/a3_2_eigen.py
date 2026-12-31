"""
Deepens A3.2 Eigenvalues: a 3 x 3 example, why symmetric matrices are special, power iteration by hand with speed and deflation, signs and valleys.

Run from the repo root:  python3 scripts/content/deepen/a3_2_eigen.py
"""
from deepen_kit import *  # noqa: F403

import numpy as np

T = np.array([[2, 1, 0], [1, 2, 1], [0, 1, 2.0]])
assert np.allclose(np.linalg.eigvalsh(T), [2 - 2 ** 0.5, 2, 2 + 2 ** 0.5]) and np.allclose(T @ [1, 2 ** 0.5, 1], (2 + 2 ** 0.5) * np.array([1, 2 ** 0.5, 1]))
A = np.array([[2, 1], [1, 2.0]])
x, ROWS = np.array([1, 0.0]), []
for k in range(5):
    y = A @ x
    ROWS.append([str(k), f"({x[0]:.3f}, {x[1]:.3f})", f"({y[0]:.3f}, {y[1]:.3f})", f"{x @ y / (x @ x):.3f}"])
    x = y / np.abs(y).max()
print(*ROWS, sep="\n")
assert ROWS[2][3] == "2.976" and np.allclose(A - 3 * np.full((2, 2), 0.5), [[0.5, -0.5], [-0.5, 0.5]])
LES = np.array([[0, 4], [0.25, 0.5]])
print("trees", np.linalg.eigvals(LES))
assert np.allclose(sorted(np.linalg.eigvals(LES)), [0.25 - (0.0625 + 1) ** 0.5, 0.25 + (0.0625 + 1) ** 0.5])

r = np.random.default_rng(0)
SPEED = []
for ratio in (0.5, 0.9, 0.99):
    Q = np.linalg.qr(r.normal(size=(50, 50)))[0]
    M = Q * np.r_[1, ratio, np.linspace(0.4, 0, 48)] @ Q.T
    n = []
    for _ in range(30):
        x, k = r.normal(size=50), 0
        while abs(abs(x @ Q[:, 0]) / np.linalg.norm(x) - 1) > 1e-4:
            x, k = M @ x, k + 1
        n.append(k)
    SPEED.append([f"{ratio}", f"{np.mean(n):.0f}"])
print("speed", SPEED)
W = r.normal(size=(50, 50))
W /= np.abs(np.linalg.eigvals(W)).max()
GROW = []
for rho in (0.9, 1.0, 1.1):
    v = np.array([np.linalg.norm(np.linalg.matrix_power(rho * W, k) @ u) / np.linalg.norm(u) for u in r.normal(size=(20, 50)) for k in (10, 50, 100)]).reshape(20, 3).mean(0)
    GROW.append([f"{rho}"] + [f"{q:.2g}" if q < 100 else f"{q:,.0f}" for q in v])
print("grow", GROW)

CODE_DEFLATE = """import numpy as np
rng = np.random.default_rng(0)

def largest(A, steps=500):                                    # power iteration
    x = rng.normal(size=len(A))
    for _ in range(steps):
        x = A @ x
        x /= np.linalg.norm(x)
    return x @ A @ x, x                                       # eigenvalue (Rayleigh quotient) and eigenvector

data = rng.normal(size=(300, 5)) @ rng.normal(size=(5, 5))    # a symmetric matrix, as in PCA
A = np.cov(data.T)
found, rest = [], A.copy()
for k in range(5):
    value, vector = largest(rest)
    found.append(value)
    rest = rest - value * np.outer(vector, vector)            # take away what has been found, and search again
print('found one after the other:', np.round(found, 3))
print('NumPy                    :', np.linalg.eigvalsh(A)[::-1].round(3))
print('what is left over        :', np.abs(rest).max().round(6))"""

CODE_WORK = """import numpy as np
from scipy.sparse import random as sparse_random
from scipy.sparse.linalg import eigsh
rng = np.random.default_rng(0)

A = np.array([[2.0, 1.0], [1.0, 2.0]])
values, vectors = np.linalg.eigh(A)                           # for symmetric matrices: eigh. Sorted, real, perpendicular
print('eigh:', values, '| perpendicular:', np.allclose(vectors.T @ vectors, np.eye(2)))

R = np.array([[0.0, -1.0], [1.0, 0.0]])                       # a quarter turn
print('eig :', np.linalg.eigvals(R), '-> complex: no direction stays where it is')

for name, M in (('bowl', [[2, 0.5], [0.5, 1]]), ('saddle', [[2, 0], [0, -1]]), ('valley', [[1, 1], [1, 1]])):
    v = np.linalg.eigvalsh(np.array(M, float))
    print(f'{name:<7} eigenvalues {v.round(2)}')

S = sparse_random(20000, 20000, density=0.0002, random_state=0)
S = S + S.T                                                   # 400 million cells, only 160,000 of them filled
top = eigsh(S, k=3, which='LA', return_eigenvectors=False)    # only the three largest, without ever building the full table
print('three largest of a 20,000 x 20,000 matrix:', np.sort(top)[::-1].round(2))"""

c = Chapter("matrix-decompositions", "02-eigenvalues-eigenvectors")
c.after("u-story", callout("u-map", "key-idea", "What this chapter is about", r"""
This is the chapter that most of the later ones refer to: PCA, PageRank, stability of networks, valleys and saddles. Take your time. Five parts:

1. **The idea:** directions that aren't turned.
2. **Calculating them** by hand, also for 3 × 3.
3. **Symmetric matrices:** why everything is nice there.
4. **Power iteration:** how the computer finds them, and how fast.
5. **What eigenvalues tell you:** growing, fading, bowls and saddles.

You need determinants (A3.1) and null spaces (A1.6). A good place for a break is after part 3."""))
c.after("u-charpoly", worked("u-we-why", "Why does the determinant have to be 0?", [
    ("Bring everything to one side", r"$A\mathbf x = \lambda \mathbf x$ means $A\mathbf x - \lambda \mathbf x = 0$, so $(A - \lambda I)\,\mathbf x = 0$."),
    ("One solution is boring", r"$\mathbf x = 0$ always works. We want another one."),
    ("When is there another one?", r"Only if $A - \lambda I$ crushes some direction to 0. So it can't be invertible (A1.6)."),
    ("And that means", r"$\det(A - \lambda I) = 0$. The determinant is just the test for *is something crushed here?* (A3.1)."),
    ("The recipe", r"First find the $\lambda$ for which it happens. Then ask for each one: *which* direction is crushed?")],
    "The formula isn't a rule to be learned by heart. It's the question 'for which λ does A − λI lose a dimension?'"))
c.after("u-fill", worked("u-we-three", "Three dimensions by hand", [
    ("The matrix", r"$A = \begin{pmatrix} 2&1&0\\1&2&1\\0&1&2 \end{pmatrix}$."),
    ("The determinant", r"Along the first row: $(2 - \lambda)\bigl[(2 - \lambda)^2 - 1\bigr] - 1 \cdot (2 - \lambda) = (2 - \lambda)\bigl[(2 - \lambda)^2 - 2\bigr]$."),
    ("Don't multiply out!", r"One factor is already standing there. Either $2 - \lambda = 0$, or $(2 - \lambda)^2 = 2$."),
    ("The eigenvalues", r"$2, \; 2 + \sqrt2 = 3.41, \; 2 - \sqrt2 = 0.59$. Sum: $6$, the trace ✓."),
    ("The eigenvector for 2", r"$A - 2I = \begin{pmatrix} 0&1&0\\1&0&1\\0&1&0 \end{pmatrix}$. The first row says $x_2 = 0$, and the second one $x_1 = -x_3$. So $(1, 0, -1)$."),
    ("For the largest one", r"$(1, \sqrt2, 1)$. Check the first row: $2 + \sqrt2 = (2 + \sqrt2) \cdot 1$ ✓.")],
    "From 5 × 5 on, there's no formula any more. That's proven. All computers use iterations like the one in part 4."))
c.after("u-eigenspace",
    callout("u-sym", "theorem", "Part 3: Symmetric matrices are the good ones", r"""
If $A = A^\top$ (covariances, Hessians, kernels, undirected graphs), three things are guaranteed:

1. All the eigenvalues are **real**. No complex ones.
2. Eigenvectors for different eigenvalues are **perpendicular** to each other.
3. There are always enough of them for a complete basis.

So a symmetric matrix does nothing but stretch along perpendicular axes. A circle becomes an ellipse, and the eigenvectors are its axes."""),
    worked("u-we-sym", "Why are they perpendicular? The proof has three lines", [
        ("Two eigenvectors", r"$A\mathbf x = \lambda \mathbf x$ and $A\mathbf y = \mu \mathbf y$, with $\lambda \ne \mu$."),
        ("Calculate one number in two ways", r"$\mathbf y^\top A \mathbf x = \lambda \, \mathbf y^\top \mathbf x$. And because $A$ is symmetric, also $\mathbf y^\top A \mathbf x = (A\mathbf y)^\top \mathbf x = \mu \, \mathbf y^\top \mathbf x$."),
        ("Subtract", r"$(\lambda - \mu)\, \mathbf y^\top \mathbf x = 0$."),
        ("The conclusion", r"$\lambda - \mu$ isn't 0. So $\mathbf y^\top \mathbf x = 0$: perpendicular ✓."),
        ("Test it", r"From above: $(1, 0, -1) \cdot (1, \sqrt2, 1) = 1 - 1 = 0$ ✓.")],
        "In PCA, the main directions are perpendicular for exactly this reason: a covariance matrix is symmetric."))
c.after("u-viz-power",
    compare("u-table-power", "Part 4: Power iteration on [[2, 1], [1, 2]], step by step", ["Step", "x", "A x", "Estimate of the eigenvalue"], ROWS),
    worked("u-we-power", "Read the table, and get the speed", [
        ("The recipe", r"Multiply by $A$, and divide by the largest component, so that the numbers don't explode. Again and again."),
        ("The direction", r"$(1, 0)$, $(1, 0.5)$, $(1, 0.8)$, $(1, 0.93)$, ... towards $(1, 1)$."),
        ("The eigenvalue", r"$\frac{\mathbf x^\top A \mathbf x}{\mathbf x^\top \mathbf x}$, the *Rayleigh quotient*. It's already at $2.976$ after 2 steps, although the direction is still clearly wrong. (Its error shrinks with the *square*.)"),
        ("How fast?", r"In each step, the wrong part shrinks by the factor $\left|\frac{\lambda_2}{\lambda_1}\right| = \frac13$. That's fast."),
        ("The second eigenvector", r"Take away what's been found: $A - 3 \cdot \mathbf v \mathbf v^\top = \begin{pmatrix} 0.5&-0.5\\-0.5&0.5 \end{pmatrix}$ with $\mathbf v = \frac{1}{\sqrt2}(1, 1)$. Its largest eigenvalue is now $1$, with $(1, -1)$ ✓. This is called *deflation*.")],
        "It needs only multiplications by A. That's why it works even for a matrix with a trillion cells, if nearly all of them are 0."),
    compare("u-table-speed", "How many steps until the direction is right (50 × 50, 30 starts)?", ["Second eigenvalue as a share of the first", "Steps"], SPEED),
    worked("u-we-fail", "When does power iteration fail?", [
        ("Two of nearly the same size", rf"With $0.99$, it takes {SPEED[2][1]} steps instead of {SPEED[0][1]}. If they're exactly equal, it stops somewhere in the plane of the two."),
        ("Equal, but with opposite signs", r"$\begin{pmatrix} 0&1\\1&0 \end{pmatrix}$ has the eigenvalues $1$ and $-1$. The vector $(1, 0)$ jumps back and forth for ever: $(0, 1), (1, 0), (0, 1), \dots$"),
        ("Complex ones", r"A rotation turns every arrow, and never settles."),
        ("An unlucky start", r"If the start contains *nothing* of the largest direction, it can't be amplified. In practice, rounding errors help: they always contain a tiny bit of it.")],
        "Good libraries use refined versions (Lanczos, QR algorithm). But the idea is the same: multiply, and watch what survives."))
c.after("u-prediction",
    callout("u-tells", "key-idea", "Part 5: What eigenvalues tell you", r"""
**Repeated multiplication** ($\mathbf x \to A \mathbf x \to A^2 \mathbf x \to \dots$): the largest $|\lambda|$ decides, the *spectral radius*.

- Smaller than 1: everything fades away.
- Larger than 1: it explodes.
- Exactly 1: it settles (Markov chains, PageRank).

**Valleys and hills** ($f(\mathbf x) = \mathbf x^\top A \mathbf x$ with symmetric $A$): the signs decide.

- All positive: a bowl with a lowest point. $A$ is called **[[positive definite]]**.
- All negative: a hill.
- Mixed: a **saddle**: up in one direction, down in the other.
- One of them 0: a flat valley floor. There are many equally good solutions."""),
    compare("u-table-grow", "A random 50 × 50 matrix, multiplied again and again: length compared with the start", ["Largest |λ|", "after 10 times", "after 50 times", "after 100 times"], GROW),
    worked("u-we-forest", "Will the forest survive?", [
        ("The model", r"Young trees $j$ and old trees $a$. Per decade: every old tree gives 4 young ones, 25% of the young ones become old, and 50% of the old ones survive."),
        ("As a matrix", r"$\begin{pmatrix} j \\ a \end{pmatrix}_{\text{new}} = \begin{pmatrix} 0 & 4 \\ 0.25 & 0.5 \end{pmatrix} \begin{pmatrix} j \\ a \end{pmatrix}$."),
        ("The eigenvalues", r"$\lambda^2 - 0.5\lambda - 1 = 0$, so $\lambda = 0.25 \pm 1.03$: $1.28$ and $-0.78$."),
        ("The answer", r"$1.28 > 1$: in the long run, the forest grows by 28% per decade, *no matter how it looks today*."),
        ("And if somebody cuts down half of the old trees each decade?", r"The survival falls to $0.25$: $\lambda^2 - 0.25\lambda - 1 = 0$, so $1.13$. It still grows, but more slowly.")],
        "A single number answers the question 'growing or dying out?'. Ecologists calculate the fate of whole species in this way."))
c.after("r-code-eig", runnable("r-code-deflate", "All the eigenvalues, one after the other", CODE_DEFLATE))
c.after("r-code-markov", runnable("r-code-work", "The way you'd do it at work: eigh, signs, and huge sparse matrices", CODE_WORK, ("numpy", "scipy")))
c.practices([
    ("calculator", r"$A = \begin{pmatrix} 5 & 2 \\ 2 & 2 \end{pmatrix}$. Find both eigenvalues and eigenvectors by hand, and check that they're perpendicular. Then do two steps of power iteration from $(1, 0)$, and calculate the Rayleigh quotient afterwards. By which factor does the error in the direction shrink per step? Is $f(x, y) = 5x^2 + 4xy + 2y^2$ a bowl or a saddle?",
     r"""**Eigenvalues:** trace 7, determinant $10 - 4 = 6$: $\lambda^2 - 7\lambda + 6 = 0$, so $6$ and $1$.

**Eigenvectors:**

- $\lambda = 6$: $\begin{pmatrix} -1&2\\2&-4 \end{pmatrix}$: $x = 2y$, so $(2, 1)$.
- $\lambda = 1$: $\begin{pmatrix} 4&2\\2&1 \end{pmatrix}$: $y = -2x$, so $(1, -2)$.

Dot product: $2 - 2 = 0$ ✓.

**Power iteration:** $(1, 0) \to (5, 2) \to (29, 14)$. As a ratio $\frac yx$: $0, \; 0.4, \; 0.483$. The goal is $0.5$.

**Rayleigh quotient** for $(29, 14)$: $A\mathbf x = (173, 86)$. $\frac{29 \cdot 173 + 14 \cdot 86}{29^2 + 14^2} = \frac{6221}{1037} = 5.999$. After only two steps!

**The factor:** $\frac{1}{6}$. (Check: the error in the ratio went from $0.1$ to $0.017$ ✓.)

**Bowl or saddle?** $f = \mathbf x^\top A \mathbf x$ with exactly this $A$ (the $4xy$ is divided into $2 + 2$). Both eigenvalues are positive: a bowl. It's six times as steep in the direction $(2, 1)$ as in the direction $(1, -2)$."""),
    ("help", r"**An open problem. There's no recipe this time.** A city library has 60,000 books. Each book is either on the shelf, lent out, being repaired, or lost. Every month, some move from one state to another. The director asks: *\"If we go on like this, how many books will we have on the shelves in 10 years? And what's worth more: buying 200 new books a month, or reminding people better so that fewer get lost?\"* What do you need to know, how do you set up the matrix, which eigenvalues do you expect, and where does this model lie?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. The matrix.** 4 states, and for each one the monthly probabilities of where a book goes. From the library's computer: take all the books on 1 May and on 1 June, and count. For example, from *lent out*: 60% back on the shelf, 36% still lent, 3% repair, 1% lost. *Lost* mostly stays *lost*.

**2. The eigenvalues.** If nothing comes in from outside: the largest one is 1, and its eigenvector is *(0, 0, 0, everything lost)*! In the very long run, all the books are lost, because it's the only state nobody leaves. That's mathematically correct and useless for 10 years.

The interesting one is the **second-largest**, for example $0.997$: every month, the usable stock shrinks by 0.3%. In 120 months: $0.997^{120} = 0.70$. So 30% are gone in 10 years.

**3. With new books:** $\mathbf x_{t+1} = P \mathbf x_t + \mathbf b$ with $\mathbf b$ = 200 on the shelf. Now there's an equilibrium with usable books: about $\frac{200}{0.003} \approx 67{,}000$. That's the most elegant answer for the director: *with 200 a month, the stock will neither shrink nor grow much.*

**4. The comparison.** Halve the losses: the shrinking falls from 0.3% to 0.15% a month. With 60,000 books, that's 90 books a month that aren't lost. So better reminders are worth as much as 90 new books a month. Now only the prices are missing: a book costs 400, and a reminder by text message nearly nothing. The answer is clear.

**5. Where the model lies.**

- *It has no memory.* But a book that's been lent out for 8 months is lost with a much higher probability than one that's been out for a week. Remedy: finer states (*overdue 1, 2, 3+ months*).
- *All the books are treated the same.* The popular ones circulate and wear out, and 20,000 never leave the shelf. Two matrices are better than one.
- *The probabilities change:* fewer people read paper books.
- *\"Books on the shelf\" isn't the goal.* 45,000 books that nobody wants are worse than 25,000 good ones. Ask the director what she really wants to achieve.

**6. Test it:** start with the numbers from 5 years ago, and calculate up to today. Is it right to within 5%? Only then talk about the next 10 years.

Point 4 is the answer the director needs. Points 2 and 5 are the ones you should mention honestly."""),
], keep=3)
c.maths([
    (r"$A = \begin{pmatrix} 7 & 2 \\ 2 & 4 \end{pmatrix}$. What's the *smaller* eigenvalue?", "3", 0.001, r"Trace 11, determinant 24."),
    (r"The two largest eigenvalues (in absolute value) are 5 and 4. By which factor does the error shrink per step of power iteration?", "0.8", 0.001, r"$\frac45$"),
    (r"What's the Rayleigh quotient of $\begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}$ for $\mathbf x = (1, 2)$?", "2.8", 0.001, r"$\frac{1 \cdot 4 + 2 \cdot 5}{5}$"),
    (r"A symmetric $3 \times 3$ matrix has the eigenvalues $4$ and $-1$ and the trace $5$. What's the third eigenvalue?", "2", 0.001, "The sum is the trace."),
], keep=5)
c.coding([
    ("Write `shape(a, b, c)`: is $f(x, y) = ax^2 + 2bxy + cy^2$ a `'bowl'`, a `'hill'`, a `'saddle'` or a `'valley'` (one eigenvalue is 0, the other one isn't)? Use the eigenvalues of $\\begin{pmatrix} a & b \\\\ b & c \\end{pmatrix}$. Treat values with an absolute value below `1e-9` as 0.",
     "import numpy as np\n\ndef shape(a, b, c):\n    # TODO\n    pass\n\nprint(shape(2, 0.5, 1), shape(1, 2, 1))",
     "import numpy as np\n\ndef shape(a, b, c):\n    low, high = np.linalg.eigvalsh(np.array([[a, b], [b, c]], float))\n    if abs(low) < 1e-9 or abs(high) < 1e-9:\n        return 'valley'\n    if low > 0:\n        return 'bowl'\n    return 'hill' if high < 0 else 'saddle'\n\nprint(shape(2, 0.5, 1), shape(1, 2, 1))",
     "assert shape(2, 0.5, 1) is not None, 'nothing is returned yet'\nassert shape(2, 0.5, 1) == 'bowl'\nassert shape(1, 2, 1) == 'saddle', 'both a and c are positive, but b is too strong'\nassert shape(-1, 0, -3) == 'hill'\nassert shape(1, 1, 1) == 'valley'\nassert shape(0, 1, 0) == 'saddle'",
     ["`np.linalg.eigvalsh` gives the eigenvalues of a symmetric matrix, the smallest one first.", "Two positive: bowl. Two negative: hill. One of each: saddle."]),
], keep=2)
c.glossary(("positive definite", "A symmetric matrix with only positive eigenvalues. Its quadratic form is a bowl.", r"\mathbf x^\top A \mathbf x > 0"))
s = c.block("u-summary")["data"]["points"]
for p in ("Symmetric matrices have real eigenvalues and perpendicular eigenvectors.", r"Power iteration: multiply again and again. The error shrinks by $|\lambda_2 / \lambda_1|$ per step.", r"The size of $\lambda$ decides about growing or fading, and the signs about bowl, hill or saddle."):
    if p not in s:
        s.append(p)
c.save()
