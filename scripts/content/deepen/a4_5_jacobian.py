"""
Deepens A4.5 Jacobians: chaining, softmax, how errors travel, Newton for two unknowns, densities under a map.

Run from the repo root:  python3 scripts/content/deepen/a4_5_jacobian.py
"""
from deepen_kit import *  # noqa: F403

import numpy as np

# chain: g(x, y) = (x*y, x + y), f(u, v) = (u**2, u - v) at (2, 3)
Jg, Jf = np.array([[3, 2], [1, 1]]), np.array([[12, 0], [1, -1]])
assert (Jf @ Jg).tolist() == [[36, 24], [2, 1]]
p = np.array([0.7, 0.2, 0.1])
JS = np.diag(p) - np.outer(p, p)
assert np.allclose(JS, [[0.21, -0.14, -0.07], [-0.14, 0.16, -0.02], [-0.07, -0.02, 0.09]])
# error propagation: x = r cos t, y = r sin t at r = 10, t = 30 degrees
t = np.pi / 6
J = np.array([[np.cos(t), -10 * np.sin(t)], [np.sin(t), 10 * np.cos(t)]])
S = J @ np.diag([0.1 ** 2, 0.02 ** 2]) @ J.T
r = np.random.default_rng(0)
R, A = 10 + 0.1 * r.normal(size=400000), t + 0.02 * r.normal(size=400000)
SIM = np.cov(R * np.cos(A), R * np.sin(A))
print("propagation", S.round(5), SIM.round(5), np.sqrt(np.diag(S)).round(3))
assert np.allclose(S, SIM, atol=3e-4)
v, NEWT = np.array([2.0, 1.0]), []
for k in range(5):
    F = np.array([v[0] ** 2 + v[1] ** 2 - 4, v[0] * v[1] - 1])
    NEWT.append([str(k), f"({v[0]:.6f}, {v[1]:.6f})", f"({F[0]:.1e}, {F[1]:.1e})"])
    v = v - np.linalg.solve([[2 * v[0], 2 * v[1]], [v[1], v[0]]], F)
print(*NEWT, sep="\n")
assert NEWT[1][1] == "(2.000000, 0.500000)"
COST = {"left": 1 * 1000 * 1000 * 3 + 1000 * 1000, "right": 0}

CODE_NEWTON = """import numpy as np

towers = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])     # three radio towers (km)
truth = np.array([3.0, 4.0])
measured = np.linalg.norm(truth - towers, axis=1) + np.array([0.02, -0.01, 0.01])      # distances with small errors

place = np.array([8.0, 9.0])                                  # a bad first guess
for k in range(6):
    away = place - towers
    d = np.linalg.norm(away, axis=1)
    miss = measured - d
    print(f'{k}: ({place[0]:.4f}, {place[1]:.4f})   sum of the squared errors {miss @ miss:.6f}')
    J = away / d[:, None]                                     # row i: how does distance i change if I walk east or north?
    place = place + np.linalg.lstsq(J, miss, rcond=None)[0]   # Gauss-Newton: solve the linearized problem

J = (place - towers) / np.linalg.norm(place - towers, axis=1)[:, None]
spread = np.sqrt(np.diag(np.linalg.inv(J.T @ J))) * 0.015
print('the position is exact to about', (1000 * spread).round(0), 'metres (east, north)')"""

CODE_JVP = """import numpy as np
rng = np.random.default_rng(0)
W1, W2, W3 = rng.normal(size=(300, 1000)), rng.normal(size=(200, 300)), rng.normal(size=(1, 200))

def forward(x):
    a = np.tanh(W1 @ x); b = np.tanh(W2 @ a)
    return a, b, (W3 @ b)[0]

x = rng.normal(size=1000) / 30
a, b, y = forward(x)
J1, J2, J3 = (1 - a ** 2)[:, None] * W1, (1 - b ** 2)[:, None] * W2, W3       # three Jacobians: 300x1000, 200x300, 1x200

cost = lambda *shapes: sum(m * k * n for (m, k), (_, n) in shapes)
print('multiply from the back  :', f"{cost(((1, 200), (200, 300)), ((1, 300), (300, 1000))):>12,} multiplications")
print('multiply from the front :', f"{cost(((200, 300), (300, 1000)), ((1, 200), (200, 1000))):>12,} multiplications")
back = (J3 @ J2) @ J1
front = J3 @ (J2 @ J1)
print('the same result:', np.allclose(back, front))

v = rng.normal(size=1000)                                     # J times v without ever building J: just walk a tiny step
h = 1e-6
print('J v from a tiny step:', round((forward(x + h * v)[2] - forward(x - h * v)[2]) / (2 * h), 2), '| exactly:', round(float((back @ v)[0]), 2))"""

c = Chapter("vector-calculus", "05-gradients-of-vector-functions")
c.after("u-story", callout("u-map", "key-idea", "What this chapter is about", r"""
A function with many inputs *and* many outputs has a whole table of slopes. With this table, you can work as with an ordinary slope. Five parts:

1. **The table:** which output reacts to which input?
2. **Chains:** Jacobians are multiplied. In which order?
3. **Areas:** the determinant.
4. **How errors travel** through a calculation.
5. **Solving equations** with several unknowns.

You need gradients (A4.4) and matrix multiplication (A1.2). A good place for a break is after part 3."""))
c.after("u-qc",
    callout("u-chain", "theorem", "Part 2: The chain rule for tables", r"""
First $\mathbf u = g(\mathbf x)$, then $\mathbf y = f(\mathbf u)$. Then the Jacobian of the whole chain is the *product* of the two:

$$J_{f \circ g}(\mathbf x) = J_f(\mathbf u) \cdot J_g(\mathbf x)$$

The last function stands on the left. As with an ordinary chain rule: *outer slope at the inner place, times inner slope.* Only now, they're matrices, so the order matters."""),
    worked("u-we-chain", "A chain with two tables", [
        ("The functions", r"$g(x, y) = (xy, \; x + y)$, then $f(u, v) = (u^2, \; u - v)$. At $(x, y) = (2, 3)$."),
        ("The place in the middle", r"$u = 6, \; v = 5$."),
        ("Both Jacobians", r"$J_g = \begin{pmatrix} y & x \\ 1 & 1 \end{pmatrix} = \begin{pmatrix} 3&2\\1&1 \end{pmatrix}$, $\; J_f = \begin{pmatrix} 2u & 0 \\ 1 & -1 \end{pmatrix} = \begin{pmatrix} 12&0\\1&-1 \end{pmatrix}$."),
        ("Multiply", r"$\begin{pmatrix} 12&0\\1&-1 \end{pmatrix}\begin{pmatrix} 3&2\\1&1 \end{pmatrix} = \begin{pmatrix} 36&24\\2&1 \end{pmatrix}$."),
        ("Check directly", r"The first output is $(xy)^2$. Its slope with respect to $x$: $2xy \cdot y = 36$ ✓. The second one is $xy - x - y$: $y - 1 = 2$ ✓.")],
        "Each entry adds up all the paths: from x through u to the output, plus from x through v to the output."),
    worked("u-we-order", "From the back or from the front? A question of money", [
        ("A small network", r"1,000 inputs → 300 → 200 → 1 loss. Three Jacobians: $J_3$ (1 × 200), $J_2$ (200 × 300), $J_1$ (300 × 1000)."),
        ("From the back", r"$(J_3 J_2)$: $1 \cdot 200 \cdot 300 = 60{,}000$. Times $J_1$: $1 \cdot 300 \cdot 1000 = 300{,}000$. Together **360,000**."),
        ("From the front", r"$(J_2 J_1)$: $200 \cdot 300 \cdot 1000 = 60$ million. Then $200{,}000$. Together **60.2 million**."),
        ("Why?", r"From the back, there's always only *one row* on the way. That's backpropagation (A4.7)."),
        ("When is the front better?", r"With *one* input and many outputs: *how does the whole picture change if I turn this one knob?*")],
        "The result is the same. The price differs by a factor of 167. All of deep learning lives on this difference."))
c.after("u-prediction", worked("u-we-softmax", "The most frequent Jacobian that isn't diagonal: softmax", [
    ("The situation", r"Three scores become probabilities $p = (0.7, \; 0.2, \; 0.1)$. They depend on *each other*, because they must add up to 1."),
    ("The formula", r"$\frac{\partial p_i}{\partial z_i} = p_i(1 - p_i)$, and for $i \ne j$: $\frac{\partial p_i}{\partial z_j} = -p_i p_j$. In one line: $J = \text{diag}(p) - p p^\top$."),
    ("The table", r"$J = \begin{pmatrix} 0.21&-0.14&-0.07\\-0.14&0.16&-0.02\\-0.07&-0.02&0.09 \end{pmatrix}$."),
    ("Read the first column", r"If I raise the first score by a little: the first probability rises ($0.21$), and the other two pay for it ($-0.14$ and $-0.07$)."),
    ("Every column adds up to 0", r"Of course: the sum of the probabilities always stays 1."),
    ("And if one is nearly certain?", r"$p = (0.99, 0.01, 0)$: all entries are below $0.01$. Hardly anything reacts any more: *saturated*.")],
    "Behind it stands the cross-entropy, and together they become p − y again (A4.6). That's why the two are always used together."))
c.after("u-fill",
    callout("u-errors", "key-idea", "Part 4: How errors travel through a calculation", r"""
You measure two numbers, each with a small uncertainty, and calculate a third one from them. How uncertain is the result?

Near the measured point, the function is nearly linear: $f(\mathbf x + \boldsymbol\delta) \approx f(\mathbf x) + J\boldsymbol\delta$. And for linear maps, we know how a covariance changes (A5.7):

$$\Sigma_{\text{output}} \approx J \; \Sigma_{\text{input}} \; J^\top$$

Engineers call this *propagation of uncertainty*. Robots, GPS receivers and self-driving cars calculate it many times per second."""),
    worked("u-we-errors", "Where's the boat?", [
        ("The measurement", r"A radar measures the distance $r = 10 \pm 0.1$ km and the angle $\theta = 30° \pm 1.15°$ (that's $0.02$ in radians)."),
        ("The map", r"$x = r\cos\theta = 8.66, \; y = r \sin\theta = 5$. The Jacobian from above: $\begin{pmatrix} 0.866 & -5 \\ 0.5 & 8.66 \end{pmatrix}$."),
        ("The variance of x", r"$0.866^2 \cdot 0.01 + 5^2 \cdot 0.0004 = 0.0075 + 0.01 = 0.0175$. So $\pm 0.13$ km."),
        ("The variance of y", r"$0.5^2 \cdot 0.01 + 8.66^2 \cdot 0.0004 = 0.0025 + 0.03 = 0.0325$. So $\pm 0.18$ km."),
        ("What dominates?", r"The angle! At 10 km, one degree already makes 175 metres to the side. A better distance measurement would bring almost nothing."),
        ("Checked", r"With 400,000 simulated measurements, the same variances come out: $0.0175$ and $0.0325$ ✓.")],
        "The Jacobian shows which measurement you should improve first."))
c.after("u-ml",
    callout("u-newton", "definition", "Part 5: Several equations, several unknowns", r"""
In A4.2, you followed the tangent to the zero. With several unknowns, the Jacobian takes the place of the slope. We're looking for $F(\mathbf x) = \mathbf 0$:

$$\mathbf x_{\text{new}} = \mathbf x - J^{-1} F(\mathbf x)$$

(In the computer, never invert: solve $J \boldsymbol\delta = -F(\mathbf x)$, and add $\boldsymbol\delta$.)

If there are *more equations than unknowns* (10 measurements, 2 coordinates), there's usually no exact solution. Then solve each linearized step with least squares: the **Gauss–Newton method**. This is how a GPS receiver finds your position."""),
    compare("u-table-newton", "The point on the circle x² + y² = 4 with x·y = 1, starting at (2, 1)", ["Step", "(x, y)", "What's missing from zero"], NEWT),
    worked("u-we-newton2", "The first step by hand", [
        ("What's missing", r"$F(2, 1) = (4 + 1 - 4, \; 2 - 1) = (1, 1)$."),
        ("The Jacobian", r"$\begin{pmatrix} 2x & 2y \\ y & x \end{pmatrix} = \begin{pmatrix} 4 & 2 \\ 1 & 2 \end{pmatrix}$, determinant $6$."),
        ("Solve", r"$4a + 2b = -1$ and $a + 2b = -1$. Subtract: $3a = 0$, so $a = 0$ and $b = -0.5$."),
        ("The new place", r"$(2, 0.5)$. Check: $4.25$ instead of 4, and $1$ ✓. Much closer already."),
        ("After four steps", r"All digits are right. As with one unknown, their number doubles each time.")],
        "Near the goal, unbeatable. For a network with a million weights, the Jacobian (or Hessian) would be far too large: that's why we stay with gradient descent there."))
c.after("r-code-num", runnable("r-code-jvp", "Three Jacobians in a row: what does the order cost?", CODE_JVP))
c.after("r-code-area", runnable("r-code-newton", "The way you'd do it at work: find your position from three towers", CODE_NEWTON))
c.practices([
    ("calculator", r"You measure the two sides of a rectangular field: $a = 40 \pm 0.5$ m and $b = 100 \pm 0.5$ m. Calculate the uncertainty of the area and of the perimeter. Which side should you measure more exactly, if only the area counts? Then: a colleague says that the errors of area and perimeter are independent of each other. Is he right?",
     r"""**The function:** $(A, P) = (ab, \; 2a + 2b)$. The Jacobian: $J = \begin{pmatrix} b & a \\ 2 & 2 \end{pmatrix} = \begin{pmatrix} 100 & 40 \\ 2 & 2 \end{pmatrix}$.

**The input:** variances $0.25$ and $0.25$.

**The area:** $100^2 \cdot 0.25 + 40^2 \cdot 0.25 = 2500 + 400 = 2900$. So $4000 \pm 54$ m².

**The perimeter:** $4 \cdot 0.25 + 4 \cdot 0.25 = 2$. So $280 \pm 1.4$ m.

**Which side?** The *short* one! Its error is multiplied by 100, that of the long one only by 40. $2500$ of the $2900$ come from it. (Many people intuitively say the long side.)

**Independent?** The entry beside the diagonal of $J \Sigma J^\top$: $100 \cdot 2 \cdot 0.25 + 40 \cdot 2 \cdot 0.25 = 50 + 20 = 70$. Not 0. The correlation: $\frac{70}{\sqrt{2900 \cdot 2}} = 0.92$. They're nearly the same error! Of course: if $a$ was measured too long, *both* results become too large. So the colleague is wrong."""),
    ("help", r"**An open problem. There's no recipe this time.** A cheap robot arm with 5 joints is to pick strawberries. For every position of the joints, you can calculate where the hand is (a formula with many sines and cosines). A camera says where the strawberry is, to within 5 mm. The motors have play: each joint is only accurate to 0.5 degrees. How does the arm find the joint angles for a given strawberry? What does the Jacobian tell you about where the arm is accurate and where it isn't? And what do you do at the places where it fails?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. Finding the angles.** We have $\text{hand} = f(\text{angles})$, 3 equations (x, y, z) and 5 unknowns. There's no formula for the way back, but there's Gauss–Newton: *How far is the hand from the strawberry? Which small change of the angles would bring it closer?* Solve $J \boldsymbol\delta = \text{difference}$, turn a bit, calculate again. A few dozen steps take less than a millisecond.

**2. More unknowns than equations.** There are infinitely many solutions. Use this freedom: take the *smallest* movement (the pseudo-inverse gives you exactly this, A3.5), or the one that stays furthest away from the ends of the joints and from the leaves.

**3. How accurate is the hand?** $\Sigma_{\text{hand}} = J \Sigma_{\text{joints}} J^\top$. With the arm stretched out by 60 cm, half a degree at the shoulder makes about 5 mm at the hand, and half a degree at the wrist only 1 mm. So: *the shoulder needs the good motor.* That's an answer worth money.

**4. Places where it fails.** If the arm is completely stretched, no joint can bring the hand *further out*. The Jacobian loses rank there: a *singular position*. Shortly before it, tiny movements of the hand demand huge turns of the joints ($\frac1\sigma$ with a tiny $\sigma$). The arm flails about.

- Damp: $J^\top(JJ^\top + \lambda I)^{-1}$ instead of the pseudo-inverse. A little inexact, but calm.
- Better: avoid such places. Calculate the smallest singular value for the whole working area, and place the robot so that the strawberries hang in the good zone.

**5. Together: camera 5 mm, joints perhaps 6 mm.** A strawberry is 30 mm wide, the gripper opens 40 mm. That's just enough. But don't rely on the formula alone: put a second small camera on the hand, and correct during the last 10 cm (*visual servoing*). Then the errors of the model hardly matter any more, because it looks while it moves.

**6. Test:** 200 strawberries at all heights. Draw a map: where does it miss? Compare it with the map that the Jacobian predicts. If they agree, you've understood your robot. If not, there's play somewhere that you don't know about.

**7. And the plant?** Leaves hide the fruit, and the stem swings. This will cost you ten times as much time as the mathematics. Ask the pickers how they do it: they lift the leaf with the left hand."""),
], keep=3)
c.maths([
    (r"$J_f = \begin{pmatrix} 2 & 1 \end{pmatrix}$ and $J_g = \begin{pmatrix} 1 & 4 \\ 3 & 0 \end{pmatrix}$. What's the *first* entry of $J_{f \circ g}$?", "5", 0.001, r"$2 \cdot 1 + 1 \cdot 3$"),
    (r"Softmax gives $p = (0.6, 0.4)$. By how much does the *second* probability change per unit of the *first* score?", "-0.24", 0.001, r"$-p_1 p_2$"),
    (r"$z = 3x - 4y$, with $x$ and $y$ each uncertain by $\pm 0.1$ (independent). How uncertain is $z$?", "0.5", 0.001, r"$\sqrt{9 \cdot 0.01 + 16 \cdot 0.01}$"),
    (r"A chain with the Jacobians $1 \times 50$, $50 \times 100$, $100 \times 10$. How many multiplications does it take from the back (from the left)?", "6000", 0.5, r"$1 \cdot 50 \cdot 100 + 1 \cdot 100 \cdot 10$"),
], keep=5)
c.coding([
    ("Write `softmax_jacobian(z)`: the matrix $\\text{diag}(p) - pp^\\top$ for the scores `z` (a list), as a list of rows, rounded to 4 decimals. Subtract the largest score first, so that huge scores don't cause an overflow.",
     "import math\n\ndef softmax_jacobian(z):\n    # TODO\n    pass\n\nprint(softmax_jacobian([0, 0]))",
     "import math\n\ndef softmax_jacobian(z):\n    e = [math.exp(v - max(z)) for v in z]\n    p = [v / sum(e) for v in e]\n    n = len(p)\n    return [[round(p[i] * ((i == j) - p[j]), 4) + 0 for j in range(n)] for i in range(n)]\n\nprint(softmax_jacobian([0, 0]))",
     "import math\nassert softmax_jacobian([0, 0]) is not None, 'nothing is returned yet'\nassert softmax_jacobian([0, 0]) == [[0.25, -0.25], [-0.25, 0.25]]\n_j = softmax_jacobian([math.log(7), math.log(2), 0])\nassert _j == [[0.21, -0.14, -0.07], [-0.14, 0.16, -0.02], [-0.07, -0.02, 0.09]]\nassert softmax_jacobian([1000, 1000]) == [[0.25, -0.25], [-0.25, 0.25]], 'huge scores must not crash'",
     ["First the probabilities p.", "On the diagonal p_i (1 − p_i), otherwise −p_i p_j."]),
], keep=2)
s = c.block("u-summary")["data"]["points"]
for p_ in ("Chains: multiply the Jacobians, the last function on the left. From the back, it's far cheaper if there's only one output.", r"Uncertainties travel with $J \Sigma J^\top$.", "Newton with several unknowns: solve a linear system with the Jacobian in each step."):
    if p_ not in s:
        s.append(p_)
c.save()
