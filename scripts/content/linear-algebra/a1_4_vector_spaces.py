"""
Generates A1.4 "Vector Spaces" (MML ch. 2.4, written in our own words).

This chapter has NO Apply stage on purpose: it is conceptual, and it ends at the Test.
It needs the optional-Apply platform change (docs/OPTIONAL_APPLY.md) to validate and render.

Run from the repo root:
    python3 scripts/content/linear-algebra/a1_4_vector_spaces.py
Check with scripts/content/verify_chapter.py.
"""
import json
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "linear-algebra", "chapters", "04-vector-spaces.json")

PURPLE, DARK, ORANGE, BLUE, GREEN = "#7B287D", "#330C2F", "#E07A5F", "#3D8BFD", "#2A9D8F"


def lstsq_in_span(vectors, b):
    A = np.column_stack(vectors).astype(float)
    x, *_ = np.linalg.lstsq(A, np.asarray(b, float), rcond=None)
    return bool(np.allclose(A @ x, b)), x


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
# Orders as vectors (chai, samosa, vada): adding two orders, doubling one
assert np.array_equal(np.array([2, 1, 0]) + np.array([1, 3, 2]), [3, 4, 2])

# Positive quadrant fails scaling by -1
assert (np.array([1, 2]) * -1 < 0).all()

# Line y = 2x: closure; line y = x + 1: not closed
u, v = np.array([1, 2]), np.array([3, 6])
assert np.array_equal(u + v, [4, 8]) and (u + v)[1] == 2 * (u + v)[0]
p, q = np.array([0, 1]), np.array([1, 2])          # both on y = x + 1
assert (p + q)[1] != (p + q)[0] + 1                  # (1, 3) is off the line

# Union of the two axes: contains 0 but not closed under addition
assert not ((np.array([1, 0]) + np.array([0, 1])) == 0).any()

# Degree-exactly-2 polynomials are not closed: (x^2 + 1) + (-x^2 + x) = x + 1
P1, P2 = np.poly1d([1, 0, 1]), np.poly1d([-1, 1, 0])
assert (P1 + P2).order == 1 and list((P1 + P2).coeffs) == [1, 1]

# Determinant-zero matrices are not closed: diag(1, 0) + diag(0, 1) = I
assert np.linalg.det(np.diag([1, 0])) == 0 and np.linalg.det(np.diag([0, 1])) == 0
assert np.linalg.det(np.eye(2)) == 1

# Quick check: (5, 4) = 3 (1, 1) + 1 (2, 1)
ok, x = lstsq_in_span([[1, 1], [2, 1]], [5, 4])
assert ok and np.allclose(x, [3, 1])

# Worked example: is (1, 2, 3) in span{(1, 0, 1), (0, 1, 1)}? yes; (1, 2, 4)? no
SPAN_V = [[1, 0, 1], [0, 1, 1]]
ok, x = lstsq_in_span(SPAN_V, [1, 2, 3]); assert ok and np.allclose(x, [1, 2])
ok, _ = lstsq_in_span(SPAN_V, [1, 2, 4]); assert not ok

# Plane x1 + x2 + x3 = 0 (reinforce)
rng = np.random.default_rng(0)
n = np.ones(3)
for _ in range(100):
    a, b = rng.normal(size=2)
    s, t = rng.normal(size=3), rng.normal(size=3)
    s -= s.mean(); t -= t.mean()                      # project onto the plane
    assert abs(n @ (a * s + b * t)) < 1e-9

# Practice / quiz answers
ok, x = lstsq_in_span([[1, 1], [3, 1]], [7, 5]); assert ok and np.allclose(x, [4, 1])            # pm-1
assert 2 * 1 + 3 == 5                                                                              # pm-2: c = 3
ok, x = lstsq_in_span([[1, 0, 2], [0, 1, 1]], [4, 1, 9]); assert ok and np.allclose(x, [4, 1])   # pm-4
ok, _ = lstsq_in_span([[1, 0, 2], [0, 1, 1]], [4, 1, 7]); assert not ok
ok, x = lstsq_in_span([[1, 3]], [2, 6]); assert ok and np.allclose(x, [2])                        # q4: c = 6
ok, x = lstsq_in_span([[1, 1], [1, -1]], [5, 1]); assert ok and np.allclose(x, [3, 2])            # q5

# Debugging question: np.linalg.solve refuses a 3 x 2 matrix
try:
    np.linalg.solve(np.column_stack(SPAN_V).astype(float), np.array([1, 2, 3.0]))
    raise SystemExit("expected LinAlgError")
except np.linalg.LinAlgError as e:
    assert "square" in str(e)


def multiples(vec, ts, color):
    return [{"x": round(t * vec[0], 6), "y": round(t * vec[1], 6), "color": color, "radius": 3} for t in ts]


# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "la-vector-spaces",
    "slug": "04-vector-spaces",
    "title": "Vector Spaces",
    "glossary": [
        {"term": "vector space", "definition": "A set of objects (vectors) that can be added together and multiplied by numbers, following eight rules such as $\\mathbf{u} + \\mathbf{v} = \\mathbf{v} + \\mathbf{u}$ and $\\lambda(\\mathbf{u} + \\mathbf{v}) = \\lambda\\mathbf{u} + \\lambda\\mathbf{v}$."},
        {"term": "scalar", "definition": "A plain number (here, a real number) used to scale vectors."},
        {"term": "zero vector", "definition": "The vector $\\mathbf{0}$ with $\\mathbf{v} + \\mathbf{0} = \\mathbf{v}$ for every $\\mathbf{v}$. Every vector space has exactly one.", "latex": "\\mathbf{0}"},
        {"term": "subspace", "definition": "A subset of a vector space that contains $\\mathbf{0}$ and is closed under addition and scaling, so it is a vector space in its own right."},
        {"term": "linear combination", "definition": "A sum of scaled vectors, $\\lambda_1\\mathbf{v}_1 + \\dots + \\lambda_k\\mathbf{v}_k$."},
        {"term": "span", "definition": "The set of all linear combinations of some vectors. It is always a subspace.", "latex": "\\operatorname{span}"},
        {"term": "null space", "definition": "The set of all solutions of $A\\mathbf{x} = \\mathbf{0}$. It is a subspace.", "latex": "\\ker A"},
        {"term": "column space", "definition": "The span of the columns of $A$: exactly the vectors $\\mathbf{b}$ for which $A\\mathbf{x} = \\mathbf{b}$ has a solution."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Things You Can Add and Scale",
                 "content": "Ravi writes every order as three numbers (chai, samosa, vada). Two orders added together, $(2, 1, 0) + (1, 3, 2) = (3, 4, 2)$, is the combined order. A double order is $2 \\cdot (1, 3, 2)$.\n\nMeena, meanwhile, is editing a photo for the stall's menu. A grayscale photo is a grid of brightness numbers; *blending* two photos means adding them, and *dimming* one means scaling it. And her cousin is mixing two masala recipes, a bit of one plus a bit of another.\n\nOrders, photos and recipes look nothing alike, but they share one skill: you can **add** two of them and **scale** one by a number, and the result is the same kind of thing. Mathematicians give everything with that skill one name, a **vector space**, and prove facts about all of them at once."},
                {"id": "u-why", "type": "text",
                 "content": "**Why bother with an abstract definition?** Because in ML, \"vectors\" are everywhere and they are rarely arrows: a house is a vector of features, a word is a vector of 300 numbers, an image is a vector of 784 pixels, and the weights of a network form a vector with millions of entries. Everything we prove about vector spaces (for example, that the solutions of $A\\mathbf{x} = \\mathbf{0}$ form one) works for all of them, with no extra effort."},
                {"id": "u-def-space", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Vector space)",
                          "body": "A **[[vector space]]** over $\\mathbb{R}$ is a set $V$ with two operations, **addition** $\\mathbf{u} + \\mathbf{v}$ and **scaling** $\\lambda\\mathbf{v}$ by a [[scalar]] $\\lambda \\in \\mathbb{R}$, such that both results stay in $V$ and, for all $\\mathbf{u}, \\mathbf{v}, \\mathbf{w} \\in V$ and $\\lambda, \\psi \\in \\mathbb{R}$:\n\n**Addition rules**\n1. $(\\mathbf{u} + \\mathbf{v}) + \\mathbf{w} = \\mathbf{u} + (\\mathbf{v} + \\mathbf{w})$\n2. $\\mathbf{u} + \\mathbf{v} = \\mathbf{v} + \\mathbf{u}$\n3. there is a **[[zero vector]]** $\\mathbf{0}$ with $\\mathbf{v} + \\mathbf{0} = \\mathbf{v}$\n4. every $\\mathbf{v}$ has a **negative** $-\\mathbf{v}$ with $\\mathbf{v} + (-\\mathbf{v}) = \\mathbf{0}$\n\n**Scaling rules**\n5. $\\lambda(\\mathbf{u} + \\mathbf{v}) = \\lambda\\mathbf{u} + \\lambda\\mathbf{v}$\n6. $(\\lambda + \\psi)\\mathbf{v} = \\lambda\\mathbf{v} + \\psi\\mathbf{v}$\n7. $\\lambda(\\psi\\mathbf{v}) = (\\lambda\\psi)\\mathbf{v}$\n8. $1\\mathbf{v} = \\mathbf{v}$\n\nThe elements of $V$ are called **vectors**, whatever they actually are."}},
                {"id": "u-axioms-intuition", "type": "mental-model",
                 "meta": {"anchor": "Closed, and behaves like ordinary arithmetic"},
                 "content": "Don't memorize eight rules. Remember two ideas: (1) **closure**: adding or scaling never takes you outside the set; (2) **it behaves like ordinary arithmetic**: order and grouping don't matter, there is a zero, and you can undo addition. For familiar sets with the usual operations, rules 1–2 and 5–8 hold automatically. The ones that actually fail in practice are **closure**, **zero** and **negatives**."},
                {"id": "u-examples", "type": "comparison",
                 "data": {"headers": ["Vector space", "A \"vector\" is…", "Addition", "Zero vector"],
                          "items": [
                              ["$\\mathbb{R}^n$", "a list of $n$ numbers", "entry by entry", "$(0, \\dots, 0)$"],
                              ["$\\mathbb{R}^{m \\times n}$", "an $m \\times n$ matrix (e.g. a grayscale photo)", "entry by entry", "the all-zero matrix"],
                              ["polynomials of degree $\\le 2$", "$a + bx + cx^2$", "add matching coefficients", "the polynomial $0$"],
                              ["functions $\\mathbb{R} \\to \\mathbb{R}$", "a whole function $f$", "$(f + g)(x) = f(x) + g(x)$", "the function that is always $0$"]]}},
                {"id": "u-qc-which", "type": "quick-check",
                 "data": {"question": "With the usual addition and scaling, which of these are vector spaces? Select all that apply.",
                          "format": "multi",
                          "options": ["All vectors in $\\mathbb{R}^3$", "All $2 \\times 2$ matrices", "All vectors in $\\mathbb{R}^2$ with both entries positive", "All polynomials of degree **exactly** 2"],
                          "answer": [0, 1],
                          "explanation": "Positive vectors fail scaling: $-1 \\cdot (1, 2) = (-1, -2)$ is not positive, and there's no zero vector either. Degree-exactly-2 polynomials fail addition: $(x^2 + 1) + (-x^2 + x) = x + 1$ has degree 1, and $0$ isn't in the set."}},
                {"id": "u-counterexample", "type": "counterexample", "title": "The positive quadrant is not a vector space",
                 "content": "$V = \\{(x, y) : x > 0,\\, y > 0\\}$. Adding two positive vectors stays positive, so addition is fine. But $-1 \\cdot (1, 2) = (-1, -2) \\notin V$, and $(0, 0) \\notin V$ either.",
                 "meta": {"misconception": "If adding two members always gives a member, the set is a vector space.",
                          "correction": "Scaling by **every** real number (including negative numbers and 0) must stay inside too. That forces a vector space to contain $\\mathbf{0} = 0 \\cdot \\mathbf{v}$ and every $-\\mathbf{v}$."}},
                {"id": "u-subspace-intro", "type": "text",
                 "content": "**Spaces inside spaces.** In practice we rarely invent new vector spaces from scratch. Instead we look at a piece of a familiar one (a line or plane inside $\\mathbb{R}^3$, say) and ask whether that piece is a vector space **on its own**, using the same addition and scaling. Since the arithmetic rules are inherited from the big space, only three things need checking."},
                {"id": "u-def-subspace", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Subspace)",
                          "body": "A subset $U$ of a vector space $V$ is a **[[subspace]]** if:\n\n1. $\\mathbf{0} \\in U$,\n2. $\\mathbf{u}, \\mathbf{v} \\in U \\Rightarrow \\mathbf{u} + \\mathbf{v} \\in U$ (closed under addition),\n3. $\\mathbf{u} \\in U,\\; \\lambda \\in \\mathbb{R} \\Rightarrow \\lambda\\mathbf{u} \\in U$ (closed under scaling).\n\nThen $U$ is itself a vector space, because all other rules are inherited from $V$.",
                          "proof": "Rules 1–2 and 5–8 hold in $V$, so they hold for the vectors of $U$ too. Rule 3 (zero) is condition 1. Rule 4 (negatives): for $\\mathbf{u} \\in U$, condition 3 with $\\lambda = -1$ gives $-\\mathbf{u} \\in U$. Closure is conditions 2 and 3."}},
                {"id": "u-viz-lines", "type": "comparator",
                 "data": {"layout": "horizontal",
                          "left": {"lens": "geometry", "title": "y = 2x: a subspace",
                                   "data": {"range": {"x": [-1, 5], "y": [-1, 9]},
                                            "lines": [{"m": 2, "c": 0, "color": PURPLE}],
                                            "points": [{"x": 1, "y": 2, "label": "u = (1, 2)", "color": PURPLE, "radius": 4},
                                                       {"x": 3, "y": 6, "label": "v = (3, 6)", "color": PURPLE, "radius": 4},
                                                       {"x": 4, "y": 8, "label": "u + v = (4, 8): still on the line", "color": DARK, "radius": 5},
                                                       {"x": 0, "y": 0, "label": "0", "color": DARK, "radius": 4}]}},
                          "right": {"lens": "geometry", "title": "y = x + 1: not a subspace",
                                    "data": {"range": {"x": [-1, 5], "y": [-1, 9]},
                                             "lines": [{"m": 1, "c": 1, "color": ORANGE}],
                                             "points": [{"x": 0, "y": 1, "label": "p = (0, 1)", "color": ORANGE, "radius": 4},
                                                        {"x": 1, "y": 2, "label": "q = (1, 2)", "color": ORANGE, "radius": 4},
                                                        {"x": 1, "y": 3, "label": "p + q = (1, 3): off the line", "color": DARK, "radius": 5}]}},
                          "insight": "A line through the origin is closed: adding or scaling points on it keeps you on it. A shifted line misses the origin, and sums of its points fall off it."}},
                {"id": "u-fill-closure", "type": "fill-step", "title": "Your turn: check closure on y = 2x",
                 "data": {"steps": [
                     {"content": "Take any two points on the line: $\\mathbf{u} = (a, 2a)$ and $\\mathbf{v} = (b, 2b)$."},
                     {"content": "Their sum is $\\mathbf{u} + \\mathbf{v} = (a + b,\\; 2a + 2b) = (a + b,\\; 2(a + b))$, so its $y$ is twice its $x$: it's on the line ✓"},
                     {"content": "Numerically: $(1, 2) + (3, 6) = (4, \\,?\\,)$."},
                     {"blank": True, "prompt": "Second entry of $(1, 2) + (3, 6)$:", "format": "numeric", "answer": "8"},
                     {"content": "And scaling: $\\lambda(a, 2a) = (\\lambda a, 2\\lambda a)$ is on the line too ✓. With $\\mathbf{0} = (0, 0)$ on the line, all three conditions hold."}],
                     "explanation": "$2 + 6 = 8 = 2 \\cdot 4$. The general argument above is what makes it a proof; the numbers just confirm it."}},
                {"id": "u-subspaces-list", "type": "callout",
                 "data": {"variant": "key-idea", "label": "All subspaces of ℝ² and ℝ³",
                          "body": "- In $\\mathbb{R}^2$: the origin $\\{\\mathbf{0}\\}$ alone, every **line through the origin**, and $\\mathbb{R}^2$ itself.\n- In $\\mathbb{R}^3$: $\\{\\mathbf{0}\\}$, every line through the origin, every **plane through the origin**, and $\\mathbb{R}^3$ itself.\n\nThe pattern: subspaces are flat, contain the origin, and extend forever. Anything curved, bounded or shifted away from the origin is not a subspace."}},
                {"id": "u-pitfall", "type": "pitfall",
                 "meta": {"misconception": "If a subset contains the zero vector, it is a subspace.",
                          "correction": "Containing $\\mathbf{0}$ is necessary, not enough. The union of the two axes, $\\{(x, y) : xy = 0\\}$, contains $\\mathbf{0}$, but $(1, 0) + (0, 1) = (1, 1)$ is on neither axis. Always check closure too."}},
                {"id": "u-qc-subspace", "type": "quick-check",
                 "data": {"question": "Which subset of $\\mathbb{R}^2$ is a subspace?",
                          "format": "choice",
                          "options": ["$\\{(x, y) : y = 3x\\}$", "$\\{(x, y) : y = 3x + 1\\}$", "$\\{(x, y) : x \\ge 0\\}$", "$\\{(x, y) : xy = 0\\}$"],
                          "answer": 0,
                          "explanation": "$y = 3x$ is a line through the origin. The shifted line misses $\\mathbf{0}$; the right half-plane isn't closed under scaling by $-1$; the two axes aren't closed under addition."}},
                {"id": "u-prediction-null", "type": "prediction-prompt",
                 "content": "In chapter 3 you wrote every solution as \"particular + homogeneous\". Predict: is the set of **all** solutions of $A\\mathbf{x} = \\mathbf{b}$ a subspace?",
                 "data": {"options": ["Yes, always", "Only when $\\mathbf{b} = \\mathbf{0}$"],
                          "answer": "Only when b = 0.",
                          "explanation": "If $\\mathbf{b} \\neq \\mathbf{0}$, then $\\mathbf{x} = \\mathbf{0}$ is not a solution ($A\\mathbf{0} = \\mathbf{0} \\neq \\mathbf{b}$), so the solution set misses the zero vector. When $\\mathbf{b} = \\mathbf{0}$ it is a subspace: see the theorem below."}},
                {"id": "u-thm-null", "type": "callout",
                 "data": {"variant": "theorem", "label": "Theorem (The null space is a subspace)",
                          "body": "For any $A \\in \\mathbb{R}^{m \\times n}$, the set of solutions of the homogeneous system,\n\n$$\\ker A = \\{\\mathbf{x} \\in \\mathbb{R}^n : A\\mathbf{x} = \\mathbf{0}\\},$$\n\nis a subspace of $\\mathbb{R}^n$, called the **[[null space]]** (or kernel) of $A$.",
                          "proof": "Zero: $A\\mathbf{0} = \\mathbf{0}$ ✓. Addition: if $A\\mathbf{x} = \\mathbf{0}$ and $A\\mathbf{y} = \\mathbf{0}$, then $A(\\mathbf{x} + \\mathbf{y}) = A\\mathbf{x} + A\\mathbf{y} = \\mathbf{0}$ ✓. Scaling: $A(\\lambda\\mathbf{x}) = \\lambda A\\mathbf{x} = \\mathbf{0}$ ✓. Only linearity of the matrix product was used."}},
                {"id": "u-span", "type": "text",
                 "content": "**Building subspaces: span.** Pick some vectors $\\mathbf{v}_1, \\dots, \\mathbf{v}_k$. A **[[linear combination]]** of them is any $\\lambda_1\\mathbf{v}_1 + \\dots + \\lambda_k\\mathbf{v}_k$. The set of **all** linear combinations is their **[[span]]**:\n\n$$\\operatorname{span}\\{\\mathbf{v}_1, \\dots, \\mathbf{v}_k\\} = \\{\\lambda_1\\mathbf{v}_1 + \\dots + \\lambda_k\\mathbf{v}_k : \\lambda_i \\in \\mathbb{R}\\}.$$\n\nA span is always a subspace (a sum of combinations is a combination, and so is a scaled one), and it is the **smallest** subspace containing the $\\mathbf{v}_i$.\n\n- One nonzero vector spans a line through the origin.\n- Two non-parallel vectors in $\\mathbb{R}^2$ span all of $\\mathbb{R}^2$.\n- Two non-parallel vectors in $\\mathbb{R}^3$ span a plane through the origin."},
                {"id": "u-viz-span", "type": "visualizer", "title": "Span of v1 = (2, 1) is the dashed line; adding v2 = (1, 2) reaches every point",
                 "data": {"lens": "geometry", "visualizerData": {
                     "range": {"x": [-3, 5], "y": [-3, 5]},
                     "vectors": [{"x": 2, "y": 1, "label": "v1", "color": PURPLE, "width": 3},
                                 {"x": 1, "y": 2, "label": "v2", "color": ORANGE, "width": 3}],
                     "lines": [{"m": 0.5, "c": 0, "color": PURPLE, "dashed": True}],
                     "points": multiples([2, 1], [-1.5, -1, -0.5, 0.5, 1.5, 2, 2.5], PURPLE)
                               + [{"x": 3, "y": 3, "label": "v1 + v2", "color": DARK, "radius": 5},
                                  {"x": -1, "y": 1, "label": "v2 − v1", "color": DARK, "radius": 5}]}}},
                {"id": "u-column-space", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Solving Ax = b is a span question",
                          "body": "By the column picture, $A\\mathbf{x} = x_1\\mathbf{a}_1 + \\dots + x_n\\mathbf{a}_n$ is a linear combination of the columns of $A$. So\n\n$$A\\mathbf{x} = \\mathbf{b} \\text{ has a solution} \\iff \\mathbf{b} \\in \\operatorname{span}\\{\\mathbf{a}_1, \\dots, \\mathbf{a}_n\\}.$$\n\nThat span is the **[[column space]]** of $A$. The two subspaces of this chapter split the solving question cleanly: the **column space** decides *whether* a solution exists, and the **null space** decides *how many* there are."}},
                {"id": "u-qc-combo", "type": "quick-check",
                 "data": {"question": "Write $\\begin{bmatrix} 5 \\\\ 4 \\end{bmatrix}$ as $\\lambda_1\\begin{bmatrix} 1 \\\\ 1 \\end{bmatrix} + \\lambda_2\\begin{bmatrix} 2 \\\\ 1 \\end{bmatrix}$. Enter $(\\lambda_1, \\lambda_2)$ as a column.",
                          "format": "matrix", "rows": 2, "cols": 1, "answer": [[3], [1]],
                          "explanation": "Solve $\\lambda_1 + 2\\lambda_2 = 5$, $\\lambda_1 + \\lambda_2 = 4$: subtracting gives $\\lambda_2 = 1$, so $\\lambda_1 = 3$. Check: $3(1, 1) + (2, 1) = (5, 4)$ ✓"}},
                {"id": "u-we-span", "type": "worked-example", "title": "Is a vector in the span?",
                 "data": [
                     {"label": "Question", "content": "Is $\\mathbf{b} = (1, 2, 3)$ in $\\operatorname{span}\\{(1, 0, 1), (0, 1, 1)\\}$? And $\\mathbf{c} = (1, 2, 4)$?"},
                     {"label": "Turn it into a system", "content": "We need $\\lambda_1(1, 0, 1) + \\lambda_2(0, 1, 1) = (\\lambda_1,\\; \\lambda_2,\\; \\lambda_1 + \\lambda_2)$ to equal $\\mathbf{b}$."},
                     {"label": "Solve for b", "content": "The first two entries force $\\lambda_1 = 1$, $\\lambda_2 = 2$. The third needs $\\lambda_1 + \\lambda_2 = 3$ ✓. So $\\mathbf{b} = 1(1, 0, 1) + 2(0, 1, 1)$ is in the span."},
                     {"label": "Solve for c", "content": "Again $\\lambda_1 = 1$, $\\lambda_2 = 2$, but now the third entry needs $\\lambda_1 + \\lambda_2 = 4$. Contradiction: $\\mathbf{c}$ is **not** in the span."}],
                 "meta": {"insight": "The two vectors span a plane through the origin in $\\mathbb{R}^3$: the plane where the third coordinate equals the sum of the first two. $\\mathbf{b}$ lies on it; $\\mathbf{c}$ sits just above it."}},
                {"id": "u-deeper-groups", "type": "go-deeper", "title": "Groups: the structure underneath",
                 "content": "Strip a vector space down to just its addition and you get a **group**: a set with an operation $\\otimes$ that is closed, associative, has a neutral element and has inverses. $(\\mathbb{Z}, +)$ is a group (neutral 0, inverse $-n$). So is $(\\mathbb{R}^n, +)$. So are the **invertible** $n \\times n$ matrices under multiplication (neutral $I$, inverse $A^{-1}$), the *general linear group* $GL(n)$, but that group is not commutative, since $AB \\neq BA$. A vector space is then a commutative group plus a compatible way of scaling by numbers.",
                 "data": {"level": "optional"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "Word embeddings place each word in a vector space $\\mathbb{R}^{300}$, and meaning shows up as arithmetic: $\\textit{king} - \\textit{man} + \\textit{woman}$ lands near $\\textit{queen}$. Adding and scaling make sense *because* it's a vector space. Linear regression gives another view: the predictions $X\\mathbf{w}$ are linear combinations of the feature columns, so **every possible prediction vector lies in the column space of $X$**. If the true targets $\\mathbf{y}$ aren't in that subspace (and with noisy data they never are), the best a linear model can do is the point of the column space closest to $\\mathbf{y}$. That is exactly what least squares finds (Analytic Geometry, chapter 5)."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "A vector space is any set where you can add and scale and stay inside, with arithmetic that behaves normally. Lists of numbers, matrices, polynomials and functions all qualify.",
                     "A subspace is a subset that contains $\\mathbf{0}$ and is closed under addition and scaling.",
                     "Subspaces of $\\mathbb{R}^2$ and $\\mathbb{R}^3$: the origin, lines and planes through the origin, and the whole space.",
                     "The solutions of $A\\mathbf{x} = \\mathbf{0}$ (the null space) form a subspace; the solutions of $A\\mathbf{x} = \\mathbf{b}$ with $\\mathbf{b} \\neq \\mathbf{0}$ do not.",
                     "The span of some vectors is the set of all their linear combinations, always a subspace.",
                     "$A\\mathbf{x} = \\mathbf{b}$ is solvable exactly when $\\mathbf{b}$ is in the column space of $A$."],
                     "formulas": ["\\operatorname{span}\\{\\mathbf{v}_1, \\dots, \\mathbf{v}_k\\} = \\{\\textstyle\\sum_i \\lambda_i\\mathbf{v}_i : \\lambda_i \\in \\mathbb{R}\\}",
                                  "\\ker A = \\{\\mathbf{x} : A\\mathbf{x} = \\mathbf{0}\\}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-we-plane", "type": "worked-example", "title": "Proving a plane is a subspace",
                 "data": [
                     {"label": "Claim", "content": "$U = \\{(x_1, x_2, x_3) : x_1 + x_2 + x_3 = 0\\}$ is a subspace of $\\mathbb{R}^3$."},
                     {"label": "Zero", "content": "$0 + 0 + 0 = 0$, so $\\mathbf{0} \\in U$ ✓"},
                     {"label": "Addition", "content": "If $\\mathbf{u}, \\mathbf{v} \\in U$, then $(u_1 + v_1) + (u_2 + v_2) + (u_3 + v_3) = (u_1 + u_2 + u_3) + (v_1 + v_2 + v_3) = 0 + 0 = 0$, so $\\mathbf{u} + \\mathbf{v} \\in U$ ✓"},
                     {"label": "Scaling", "content": "$\\lambda u_1 + \\lambda u_2 + \\lambda u_3 = \\lambda(u_1 + u_2 + u_3) = \\lambda \\cdot 0 = 0$, so $\\lambda\\mathbf{u} \\in U$ ✓"},
                     {"label": "Shortcut", "content": "$U$ is the null space of the $1 \\times 3$ matrix $[\\,1 \\;\\; 1 \\;\\; 1\\,]$, so the theorem already guarantees it."}],
                 "meta": {"insight": "The plane $x_1 + x_2 + x_3 = 1$ fails at the first step: $0 + 0 + 0 \\neq 1$. Checking the zero vector first is the fastest way to rule a set out."}},
                {"id": "r-we-poly", "type": "worked-example", "title": "A non-example with polynomials",
                 "data": [
                     {"label": "Set", "content": "$W$ = polynomials of degree **exactly** 2, like $x^2 + 1$ or $-x^2 + x$."},
                     {"label": "Try addition", "content": "$(x^2 + 1) + (-x^2 + x) = x + 1$, which has degree 1, so it's not in $W$ ✗"},
                     {"label": "Repair", "content": "Polynomials of degree **at most** 2, $\\{a + bx + cx^2\\}$, *are* a vector space: sums and multiples never raise the degree, and the zero polynomial is included. It behaves exactly like $\\mathbb{R}^3$ via $(a, b, c)$."}],
                 "meta": {"insight": "\"At most\" conditions tend to give subspaces; \"exactly\" and \"at least\" conditions usually don't."}},
                {"id": "r-code-closure", "type": "runnable-code", "title": "Stress-test a set with random vectors",
                 "data": {"code": "import numpy as np\nrng = np.random.default_rng(0)\n\ndef on_plane(v, offset):\n    return abs(v.sum() - offset) < 1e-9          # x1 + x2 + x3 = offset\n\ndef random_point(offset):\n    v = rng.normal(size=3)\n    return v - (v.sum() - offset) / 3             # nudge it onto the plane\n\nfor offset in (0, 1):\n    ok = on_plane(np.zeros(3), offset)\n    for _ in range(1000):\n        u, w = random_point(offset), random_point(offset)\n        lam = rng.normal()\n        ok = ok and on_plane(u + w, offset) and on_plane(lam * u, offset)\n    print(f'x1 + x2 + x3 = {offset}: looks like a subspace? {ok}')",
                          "editable": True, "packages": ["numpy"],
                          "expectedOutput": "x1 + x2 + x3 = 0: looks like a subspace? True\nx1 + x2 + x3 = 1: looks like a subspace? False"}},
                {"id": "r-code-span", "type": "runnable-code", "title": "Is b in the span? Let NumPy decide",
                 "data": {"code": "import numpy as np\n\nA = np.column_stack([[1, 0, 1], [0, 1, 1]]).astype(float)   # columns = the spanning vectors\n\nfor b in ([1, 2, 3], [1, 2, 4]):\n    b = np.array(b, dtype=float)\n    lam, *_ = np.linalg.lstsq(A, b, rcond=None)   # best combination (works for non-square A)\n    print(b, 'in span:', np.allclose(A @ lam, b), ' coefficients:', np.round(lam, 3))",
                          "editable": True, "packages": ["numpy"],
                          "expectedOutput": "[1. 2. 3.] in span: True  coefficients: [1. 2.]\n[1. 2. 4.] in span: False  coefficients: [1.333 2.333]"}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw in this \"proof\"",
                 "data": {"mode": "math",
                          "lines": ["Claim: the line $L = \\{(x, y) : y = x + 1\\}$ is a subspace.",
                                    "Take $\\mathbf{p} = (a, a + 1)$ and $\\mathbf{q} = (b, b + 1)$ in $L$.",
                                    "Then $\\mathbf{p} + \\mathbf{q} = (a + b,\\; a + b + 1)$, which is in $L$.",
                                    "And $\\lambda\\mathbf{p} = (\\lambda a, \\lambda a + \\lambda)$, which is in $L$ when $\\lambda = 1$.",
                                    "So $L$ is a subspace."],
                          "errorLine": 2,
                          "explanation": "$(a, a+1) + (b, b+1) = (a + b,\\; a + b + 2)$, not $+1$. The second coordinate is 2 more than the first, so the sum is off the line. (Line 4 is also wrong: closure must hold for **every** $\\lambda$, not just 1.) And $\\mathbf{0} \\notin L$ settles it immediately."}},
                {"id": "r-order", "type": "drag-order", "title": "Order the subspace test",
                 "data": {"items": ["Check that $\\mathbf{0} \\in U$ (if not, stop: not a subspace)",
                                    "Take arbitrary $\\mathbf{u}, \\mathbf{v} \\in U$",
                                    "Show $\\mathbf{u} + \\mathbf{v} \\in U$ using the rule that defines $U$",
                                    "Take an arbitrary $\\mathbf{u} \\in U$ and $\\lambda \\in \\mathbb{R}$",
                                    "Show $\\lambda\\mathbf{u} \\in U$",
                                    "Conclude $U$ is a subspace"],
                          "correctOrder": [0, 1, 2, 3, 4, 5],
                          "explanation": "Zero first (it's the quickest way to rule a set out), then the two closure checks with *arbitrary* vectors and scalars, never specific numbers."}},
                {"id": "r-matching", "type": "matching", "title": "Subspace or not, and why?",
                 "data": {"left": ["$\\{(x, y) : y = 5x\\}$", "$\\{(x, y) : y = 5x + 2\\}$", "$\\{(x, y) : x \\ge 0,\\, y \\ge 0\\}$", "$\\{(x, y) : xy = 0\\}$", "$\\{\\mathbf{x} : A\\mathbf{x} = \\mathbf{0}\\}$"],
                          "right": ["Subspace: a line through the origin", "Not: misses the zero vector", "Not: not closed under scaling by $-1$", "Not: not closed under addition", "Subspace: the null space of $A$"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Each non-example fails a different condition, so it's worth knowing all three checks."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Three conditions for a subspace", "back": "Contains $\\mathbf{0}$; closed under addition; closed under scaling."},
                     {"front": "Subspaces of $\\mathbb{R}^2$", "back": "$\\{\\mathbf{0}\\}$, lines through the origin, and $\\mathbb{R}^2$."},
                     {"front": "Span of $\\mathbf{v}_1, \\dots, \\mathbf{v}_k$", "back": "All linear combinations $\\sum \\lambda_i\\mathbf{v}_i$. Always a subspace."},
                     {"front": "Null space of $A$", "back": "$\\{\\mathbf{x} : A\\mathbf{x} = \\mathbf{0}\\}$, a subspace."},
                     {"front": "When does $A\\mathbf{x} = \\mathbf{b}$ have a solution?", "back": "Exactly when $\\mathbf{b}$ is in the column space (the span of $A$'s columns)."},
                     {"front": "Fastest way to show a set is **not** a subspace", "back": "Check whether it contains $\\mathbf{0}$."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain why every subspace must contain the zero vector.",
                          "minChars": 80,
                          "modelAnswer": "A subspace is closed under scaling by every real number, including 0. Take any vector $\\mathbf{u}$ in the subspace: then $0 \\cdot \\mathbf{u} = \\mathbf{0}$ must also be in it. So a set that misses the zero vector cannot be closed under scaling, and can't be a subspace.",
                          "rubric": ["Uses closure under scaling", "Scales a member by 0 to get the zero vector", "Concludes that missing 0 means it isn't a subspace"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "help",
                 "instruction": "Is the set of all $2 \\times 2$ **symmetric** matrices a subspace of $\\mathbb{R}^{2 \\times 2}$?",
                 "solution": "Yes. The zero matrix is symmetric; if $A = A^\\top$ and $B = B^\\top$ then $(A + B)^\\top = A^\\top + B^\\top = A + B$; and $(\\lambda A)^\\top = \\lambda A^\\top = \\lambda A$."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "Describe $\\operatorname{span}\\{(1, 2), (2, 4)\\}$ in words.",
                 "solution": "The line $y = 2x$ through the origin. The second vector is twice the first, so it adds nothing new; the span is the same as the span of $(1, 2)$ alone."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "Show that a **circle** $\\{(x, y) : x^2 + y^2 = 1\\}$ is not a subspace, in one line.",
                 "solution": "$(0, 0)$ isn't on it (and $2 \\cdot (1, 0) = (2, 0)$ isn't either)."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-matrix",
                     "question": "Write $\\begin{bmatrix} 7 \\\\ 5 \\end{bmatrix} = \\lambda_1\\begin{bmatrix} 1 \\\\ 1 \\end{bmatrix} + \\lambda_2\\begin{bmatrix} 3 \\\\ 1 \\end{bmatrix}$. Enter $(\\lambda_1, \\lambda_2)$ as a column.",
                     "rows": 2, "cols": 1, "answer": [[4], [1]],
                     "hint": "Subtract the two equations to find $\\lambda_2$."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "For which $c$ is $(1, c, 5)$ in $\\operatorname{span}\\{(1, 0, 2), (0, 1, 1)\\}$?",
                     "answer": "3", "hint": "The combination $\\lambda_1(1, 0, 2) + \\lambda_2(0, 1, 1)$ equals $(\\lambda_1,\\; \\lambda_2,\\; 2\\lambda_1 + \\lambda_2)$."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "For which value of $k$ is $\\{(x, y) : y = 2x + k\\}$ a subspace of $\\mathbb{R}^2$?",
                     "answer": "0", "hint": "A subspace must contain $(0, 0)$."},
                    {"id": "pm-4", "type": "math-matrix",
                     "question": "Write $(4, 1, 9)$ as $\\lambda_1(1, 0, 2) + \\lambda_2(0, 1, 1)$. Enter $(\\lambda_1, \\lambda_2)$ as a column.",
                     "rows": 2, "cols": 1, "answer": [[4], [1]],
                     "hint": "The first two entries give $\\lambda_1$ and $\\lambda_2$ directly; then check the third."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `in_span(vectors, b)` that returns `True` if `b` is a linear combination of the given vectors. Stack the vectors as **columns** of a matrix and use `np.linalg.lstsq` (it works for any shape) to find the best coefficients; then check whether they reproduce `b`.",
                     "initialCode": "import numpy as np\n\ndef in_span(vectors, b):\n    # TODO 1: A = matrix whose columns are the vectors (np.column_stack), as floats\n    # TODO 2: lam = best coefficients from np.linalg.lstsq(A, b, rcond=None)[0]\n    # TODO 3: return True if A @ lam is (almost) equal to b\n    pass\n\nprint(in_span([[1, 0, 1], [0, 1, 1]], [1, 2, 3]), in_span([[1, 0, 1], [0, 1, 1]], [1, 2, 4]))",
                     "solution": "import numpy as np\n\ndef in_span(vectors, b):\n    A = np.column_stack(vectors).astype(float)\n    b = np.asarray(b, dtype=float)\n    lam = np.linalg.lstsq(A, b, rcond=None)[0]\n    return bool(np.allclose(A @ lam, b))\n\nprint(in_span([[1, 0, 1], [0, 1, 1]], [1, 2, 3]), in_span([[1, 0, 1], [0, 1, 1]], [1, 2, 4]))",
                     "expected": "True False",
                     "tests": "assert in_span([[1, 0, 1], [0, 1, 1]], [1, 2, 3]) is True\nassert in_span([[1, 0, 1], [0, 1, 1]], [1, 2, 4]) is False\nassert in_span([[1, 2]], [3, 6]) is True, '(3, 6) is 3 times (1, 2)'\nassert in_span([[1, 2]], [3, 5]) is False\nassert in_span([[1, 2], [2, 4]], [1, 3]) is False, 'two parallel vectors still only span a line'\nassert in_span([[2, 1], [1, 2]], [-7, 4]) is True, 'two non-parallel vectors span all of R^2'\nassert in_span([[1, 0, 0], [0, 1, 0]], [0, 0, 0]) is True, 'the zero vector is in every span'",
                     "hints": ["`np.column_stack(vectors)` puts each vector in a column.", "`np.linalg.lstsq(A, b, rcond=None)[0]` gives the coefficients.", "Return `bool(np.allclose(A @ lam, b))`."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `looks_like_subspace(member, sample, dim, trials=500)`, a randomized subspace test. `member(v)` says whether `v` is in the set; `sample()` returns a random member. Return `False` if the zero vector (length `dim`) isn't a member, or if any of `trials` random checks of $\\mathbf{u} + \\mathbf{v}$ and $\\lambda\\mathbf{u}$ (with random $\\lambda$, including negative ones) fails; otherwise `True`.",
                     "initialCode": "import numpy as np\nrng = np.random.default_rng(0)\n\ndef looks_like_subspace(member, sample, dim, trials=500):\n    # TODO 1: if the zero vector of length dim is not a member -> False\n    # TODO 2: repeat `trials` times: u, v = sample(), sample(); lam = rng.normal() * 5\n    #         if u + v or lam * u is not a member -> False\n    return True\n\nplane = lambda v: abs(v.sum()) < 1e-9\nplane_sample = lambda: (lambda w: w - w.mean())(rng.normal(size=3))\nprint(looks_like_subspace(plane, plane_sample, 3))",
                     "solution": "import numpy as np\nrng = np.random.default_rng(0)\n\ndef looks_like_subspace(member, sample, dim, trials=500):\n    if not member(np.zeros(dim)):\n        return False\n    for _ in range(trials):\n        u, v = sample(), sample()\n        lam = rng.normal() * 5\n        if not member(u + v) or not member(lam * u):\n            return False\n    return True\n\nplane = lambda v: abs(v.sum()) < 1e-9\nplane_sample = lambda: (lambda w: w - w.mean())(rng.normal(size=3))\nprint(looks_like_subspace(plane, plane_sample, 3))",
                     "expected": "True",
                     "tests": "import numpy as np\nr = np.random.default_rng(42)\nplane = lambda v: abs(v.sum()) < 1e-9\nplane_sample = lambda: (lambda w: w - w.mean())(r.normal(size=3))\nassert looks_like_subspace(plane, plane_sample, 3) is True, 'x1 + x2 + x3 = 0 is a subspace'\nshifted = lambda v: abs(v.sum() - 1) < 1e-9\nshifted_sample = lambda: (lambda w: w - w.mean() + 1 / 3)(r.normal(size=3))\nassert looks_like_subspace(shifted, shifted_sample, 3) is False, 'x1 + x2 + x3 = 1 misses the zero vector'\nquadrant = lambda v: (v >= 0).all()\nquadrant_sample = lambda: np.abs(r.normal(size=2))\nassert looks_like_subspace(quadrant, quadrant_sample, 2) is False, 'the quadrant fails scaling by negative numbers'\naxes = lambda v: abs(v[0] * v[1]) < 1e-12\naxes_sample = lambda: np.array([r.normal(), 0.0]) if r.random() < 0.5 else np.array([0.0, r.normal()])\nassert looks_like_subspace(axes, axes_sample, 2) is False, 'the union of the axes fails addition'\nline = lambda v: abs(v[1] - 2 * v[0]) < 1e-9\nline_sample = lambda: (lambda t: np.array([t, 2 * t]))(r.normal())\nassert looks_like_subspace(line, line_sample, 2) is True",
                     "hints": ["Start with `if not member(np.zeros(dim)): return False`.", "Use a negative-capable scale like `rng.normal() * 5`.", "A random test can show a set is *not* a subspace for sure; passing only makes it *likely* (the real proof is the algebra)."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Which subset of $\\mathbb{R}^3$ is a subspace?",
                     "options": ["The plane $x + y + z = 1$", "The plane $x - 2y + 3z = 0$", "The sphere $x^2 + y^2 + z^2 = 1$", "The first octant ($x, y, z \\ge 0$)"], "correctAnswer": 1,
                     "explanation": "A plane through the origin is the null space of $[\\,1 \\;\\; -2 \\;\\; 3\\,]$. The others miss $\\mathbf{0}$ or aren't closed under scaling."},
                    {"id": "pcon-2", "question": "You have two vectors in $\\mathbb{R}^3$ that are not parallel. What is their span?",
                     "options": ["A line through the origin", "A plane through the origin", "All of $\\mathbb{R}^3$", "Just the two vectors"], "correctAnswer": 1,
                     "explanation": "All combinations $\\lambda_1\\mathbf{v}_1 + \\lambda_2\\mathbf{v}_2$ fill a flat plane through the origin. Reaching all of $\\mathbb{R}^3$ needs a third direction."},
                    {"id": "pcon-3", "question": "$A\\mathbf{x} = \\mathbf{b}$ has **no** solution. What does that say about $\\mathbf{b}$?",
                     "options": ["$\\mathbf{b} = \\mathbf{0}$", "$\\mathbf{b}$ is not in the span of the columns of $A$", "$\\mathbf{b}$ is in the null space of $A$", "$A$ must be square"], "correctAnswer": 1,
                     "explanation": "$A\\mathbf{x}$ ranges exactly over the column space, so no solution means $\\mathbf{b}$ is outside it."},
                    {"id": "pcon-4", "question": "Which vector space could hold a $28 \\times 28$ grayscale image?",
                     "options": ["$\\mathbb{R}^{28}$", "$\\mathbb{R}^{28 \\times 28}$ (or equivalently $\\mathbb{R}^{784}$)", "Only $\\mathbb{R}^2$", "Images aren't vectors"], "correctAnswer": 1,
                     "explanation": "Each image is a $28 \\times 28$ matrix of brightness values, which can be flattened to 784 numbers. Adding images and scaling brightness are the vector operations."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which of these are subspaces of $\\mathbb{R}^3$? (Select all.)",
             "options": ["The plane $x + y + z = 0$", "The plane $x + y + z = 1$", "The set $\\{\\mathbf{0}\\}$", "The line through the origin in direction $(1, 2, 3)$", "All vectors with $x \\ge 0$"],
             "correctAnswer": [0, 2, 3],
             "explanation": "The shifted plane misses $\\mathbf{0}$, and the half-space isn't closed under scaling by negative numbers. $\\{\\mathbf{0}\\}$ is the smallest subspace of all."},
            {"id": "q2", "type": "true-false", "dimension": "Theory",
             "question": "Every subspace contains the zero vector.",
             "options": ["True", "False"], "correctAnswer": 0,
             "explanation": "True: scale any member by $0$."},
            {"id": "q3", "type": "mcq", "dimension": "Theory",
             "question": "For $\\mathbf{b} \\neq \\mathbf{0}$, the set of solutions of $A\\mathbf{x} = \\mathbf{b}$ is…",
             "options": ["always a subspace", "never a subspace", "a subspace only when $A$ is square", "a subspace only when there are infinitely many solutions"], "correctAnswer": 1,
             "explanation": "$\\mathbf{x} = \\mathbf{0}$ gives $A\\mathbf{0} = \\mathbf{0} \\neq \\mathbf{b}$, so the zero vector is never a solution. (It's a *shifted* subspace, an affine space: chapter 8.)"},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "For which $c$ is $(2, c)$ in $\\operatorname{span}\\{(1, 3)\\}$?",
             "correctAnswer": "6",
             "explanation": "The span is all multiples $\\lambda(1, 3)$. First entry 2 means $\\lambda = 2$, so $c = 6$."},
            {"id": "q5", "type": "matrix", "dimension": "Numerical", "rows": 2, "cols": 1,
             "question": "Write $(5, 1) = \\lambda_1(1, 1) + \\lambda_2(1, -1)$. Enter $(\\lambda_1, \\lambda_2)$ as a column.",
             "correctAnswer": [[3], [2]],
             "explanation": "$\\lambda_1 + \\lambda_2 = 5$ and $\\lambda_1 - \\lambda_2 = 1$ give $\\lambda_1 = 3$, $\\lambda_2 = 2$."},
            {"id": "q6", "type": "debugging", "dimension": "Coding",
             "question": "This code should check whether `b` is in the span of two vectors in $\\mathbb{R}^3$, but it crashes. Why?",
             "code": "import numpy as np\nA = np.column_stack([[1, 0, 1], [0, 1, 1]])   # 3 x 2\nb = np.array([1, 2, 3])\nx = np.linalg.solve(A, b)\n# LinAlgError: Last 2 dimensions of the array must be square",
             "options": ["`np.column_stack` should be `np.row_stack`", "`np.linalg.solve` only works for square matrices; use `np.linalg.lstsq` and check `A @ x` against `b`", "`b` must be a column vector of shape (3, 1)", "Two vectors can never span anything in $\\mathbb{R}^3$"], "correctAnswer": 1,
             "explanation": "A $3 \\times 2$ system has more equations than unknowns. `lstsq` finds the best coefficients for any shape; $\\mathbf{b}$ is in the span exactly when they reproduce it."},
            {"id": "q7", "type": "mcq", "dimension": "Theory",
             "question": "Is the set of all $2 \\times 2$ matrices with determinant $0$ (i.e. $ad - bc = 0$) a subspace?",
             "options": ["Yes: it contains the zero matrix", "No: $\\begin{bmatrix} 1 & 0 \\\\ 0 & 0 \\end{bmatrix} + \\begin{bmatrix} 0 & 0 \\\\ 0 & 1 \\end{bmatrix} = I$, which has determinant 1", "Yes: it's closed under scaling", "No: it doesn't contain the zero matrix"], "correctAnswer": 1,
             "explanation": "It contains the zero matrix and is closed under scaling, but not under addition, and one failure is enough."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "A linear regression model predicts $X\\mathbf{w}$ for a data matrix $X$. Where must every prediction vector lie, whatever weights $\\mathbf{w}$ you choose?",
             "options": ["In the null space of $X$", "In the column space of $X$ (the span of its feature columns)", "Exactly at the true targets $\\mathbf{y}$", "Anywhere in $\\mathbb{R}^n$"], "correctAnswer": 1,
             "explanation": "$X\\mathbf{w} = w_1\\mathbf{x}_1 + \\dots + w_d\\mathbf{x}_d$ is a combination of the feature columns. A linear model can only output vectors in that subspace."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Put the steps of the subspace test in order.",
             "items": ["Show $\\lambda\\mathbf{u} \\in U$", "Check that $\\mathbf{0} \\in U$", "Show $\\mathbf{u} + \\mathbf{v} \\in U$", "Take arbitrary $\\mathbf{u}, \\mathbf{v} \\in U$", "Take arbitrary $\\mathbf{u} \\in U$ and $\\lambda \\in \\mathbb{R}$"],
             "correctAnswer": [1, 3, 2, 4, 0],
             "explanation": "Zero, then closure under addition, then closure under scaling, always with arbitrary vectors and scalars."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"Is the line $y = x + 1$ a subspace of $\\mathbb{R}^2$? Explain.\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Says no, because it doesn't contain the origin $(0, 0)$",
                               "Gives a closure failure too, e.g. $(0, 1) + (1, 2) = (1, 3)$ is off the line",
                               "Mentions that lines through the origin *are* subspaces (it's a shifted subspace)"],
             "explanation": "Missing the zero vector already rules it out; a concrete closure failure makes the answer airtight; recognizing it as a shifted line shows understanding."},
        ]},
        # No "apply": conceptual chapter, ends at the Test (docs/OPTIONAL_APPLY.md).
    },
}

assert "apply" not in chapter["stages"]
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(chapter, f, indent=2, ensure_ascii=False)
    f.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
