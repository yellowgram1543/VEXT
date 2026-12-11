"""
Generates A1.7 "Linear Mappings" (MML ch. 2.7, written in our own words).

Run from the repo root:
    python3 scripts/content/linear-algebra/a1_7_linear_mappings.py
Check with scripts/content/verify_chapter.py.
"""
import json
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "linear-algebra", "chapters", "07-linear-mappings.json")

PURPLE, DARK, ORANGE, BLUE = "#7B287D", "#330C2F", "#E07A5F", "#3D8BFD"
M = lambda rows: np.array(rows, dtype=float)  # noqa: E731


def mstr(a):
    return " \\\\ ".join(" & ".join(f"{v:g}" for v in row) for row in np.atleast_2d(a))


def is_linear(f, dim, trials=200, seed=0):
    rng = np.random.default_rng(seed)
    if not np.allclose(f(np.zeros(dim)), 0):
        return False
    for _ in range(trials):
        x, y, lam = rng.normal(size=dim), rng.normal(size=dim), rng.normal()
        if not (np.allclose(f(x + y), f(x) + f(y)) and np.allclose(f(lam * x), lam * f(x))):
            return False
    return True


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
# Quick check: which maps are linear
assert is_linear(lambda v: np.array([2 * v[0], v[0] + v[1]]), 2)
assert not is_linear(lambda v: np.array([v[0] + 1, v[1]]), 2)
assert not is_linear(lambda v: np.array([v[0] ** 2, v[1]]), 2)
assert is_linear(lambda v: np.array([v[1], v[0]]), 2)
assert not is_linear(lambda v: np.array([v[0] * v[1], 0.0]), 2)

# Standard transformations, built from images of e1, e2
ROT90 = M([[0, -1], [1, 0]])
REFL_DIAG = M([[0, 1], [1, 0]])
STRETCH_X = M([[2, 0], [0, 1]])
SHEAR = M([[1, 1], [0, 1]])
PROJ_X = M([[1, 0], [0, 0]])
assert np.allclose(ROT90 @ [1, 0], [0, 1]) and np.allclose(ROT90 @ [0, 1], [-1, 0])
assert np.allclose(REFL_DIAG @ REFL_DIAG, np.eye(2))

# Fill-step: Phi(e1) = (3, 1), Phi(e2) = (-1, 2): Phi((2, 1)) = (5, 4)
PHI = np.column_stack([[3, 1], [-1, 2]])
assert np.allclose(PHI @ [2, 1], [5, 4])

# Change of basis: A = [[2, 1], [1, 2]] in basis (1, 1), (1, -1) becomes diag(3, 1)
A_SYM = M([[2, 1], [1, 2]])
S = M([[1, 1], [1, -1]])
assert np.allclose(np.linalg.inv(S) @ A_SYM @ S, np.diag([3, 1]))
assert np.allclose(A_SYM @ [1, 1], [3, 3]) and np.allclose(A_SYM @ [1, -1], [1, -1])

# Derivative on polynomials of degree <= 2 in basis (1, x, x^2)
DERIV = M([[0, 1, 0], [0, 0, 2], [0, 0, 0]])
p = np.array([5, 3, 4])              # 5 + 3x + 4x^2  ->  3 + 8x
assert np.allclose(DERIV @ p, [3, 8, 0]) and np.linalg.matrix_rank(DERIV) == 2

# Deep linear network collapses: W3 W2 W1 is one matrix
rng = np.random.default_rng(1)
W1, W2, W3 = rng.normal(size=(4, 2)), rng.normal(size=(4, 4)), rng.normal(size=(1, 4))
x0 = rng.normal(size=2)
assert np.allclose(W3 @ (W2 @ (W1 @ x0)), (W3 @ W2 @ W1) @ x0)

# Practice / quiz
assert np.allclose(np.column_stack([[2, 0], [1, 3]]), [[2, 1], [0, 3]])                  # pm-1
assert np.allclose(M([[2, 1], [0, 3]]) @ [1, -1], [1, -3])                                # pm-2
assert 4 - 2 == 2                                                                         # pm-3
REFL_X = M([[1, 0], [0, -1]])
assert np.allclose(REFL_X @ ROT90, [[0, -1], [-1, 0]])                                    # pm-5
assert np.allclose(np.column_stack([[1, 2, 0], [0, 1, 1]]), [[1, 0], [2, 1], [0, 1]])      # q2
assert np.allclose(ROT90 @ STRETCH_X, [[0, -1], [2, 0]])                                  # q6
# q7: pts @ R rotates the wrong way; pts @ R.T is right
pts = M([[1, 0], [0, 1]])
assert np.allclose(pts @ ROT90.T, [[0, 1], [-1, 0]]) and np.allclose(pts @ ROT90, [[0, -1], [1, 0]])

# Code trace
TRACE_CODE = """phi_e1 = (3, 1)
phi_e2 = (-1, 2)
x1, x2 = 2, 1
out1 = x1*phi_e1[0] + x2*phi_e2[0]
out2 = x1*phi_e1[1] + x2*phi_e2[1]"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": {k: (list(v) if isinstance(v, tuple) else v) for k, v in ns.items()}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[3]["vars"]["out1"] == 5 and TRACE[4]["vars"]["out2"] == 4
TRACE[0]["note"] = "Where the map sends e1: the first column of its matrix."
TRACE[2]["note"] = "x = (2, 1) = 2·e1 + 1·e2."
TRACE[4]["note"] = "Φ(x) = 2·Φ(e1) + 1·Φ(e2) = (5, 4). That's exactly A @ x."

# Apply: a small arrow-shaped logo, its area, and transforms
LOGO = [(0, 0), (2, 0), (2, -1), (4, 1), (2, 3), (2, 2), (0, 2)]


def shoelace(poly):
    a = 0.0
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        a += x1 * y2 - x2 * y1
    return abs(a) / 2


assert shoelace(LOGO) == 8.0
assert np.isclose(shoelace([tuple(SHEAR @ p_) for p_ in LOGO]), 8.0)
assert np.isclose(shoelace([tuple(M([[2, 0], [0, 3]]) @ p_) for p_ in LOGO]), 48.0)


# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "la-linear-mappings",
    "slug": "07-linear-mappings",
    "title": "Linear Mappings",
    "glossary": [
        {"term": "linear mapping", "definition": "A function $\\Phi$ between vector spaces with $\\Phi(\\mathbf{x} + \\mathbf{y}) = \\Phi(\\mathbf{x}) + \\Phi(\\mathbf{y})$ and $\\Phi(\\lambda\\mathbf{x}) = \\lambda\\Phi(\\mathbf{x})$. Also called a linear map or linear transformation.", "latex": "\\Phi"},
        {"term": "transformation matrix", "definition": "The matrix of a linear map in chosen bases: its columns are the images of the basis vectors."},
        {"term": "kernel", "definition": "All vectors a linear map sends to $\\mathbf{0}$. For $\\mathbf{x} \\mapsto A\\mathbf{x}$ it is the null space of $A$.", "latex": "\\ker\\Phi"},
        {"term": "image", "definition": "All outputs of a linear map. For $\\mathbf{x} \\mapsto A\\mathbf{x}$ it is the column space of $A$.", "latex": "\\operatorname{Im}\\Phi"},
        {"term": "injective", "definition": "A map that never sends two different inputs to the same output. A linear map is injective exactly when its kernel is $\\{\\mathbf{0}\\}$."},
        {"term": "surjective", "definition": "A map whose image is the whole target space: every output is reached."},
        {"term": "isomorphism", "definition": "A linear map that is both injective and surjective, so it can be undone. Two finite-dimensional spaces are isomorphic exactly when they have the same dimension."},
        {"term": "similar matrices", "definition": "Matrices $A$ and $\\tilde A = S^{-1}AS$ that describe the same linear map in two different bases."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Meena Edits the Stall's Logo",
                 "content": "Meena is designing a logo for the stall: a little arrow. In her editor she **rotates** it, **stretches** it wider, **flips** it, **slants** it. Each tool is a rule that moves every point of the picture somewhere new.\n\nSome tools behave especially nicely: straight lines stay straight, parallel lines stay parallel, the grid stays evenly spaced, and the centre point $(0, 0)$ stays put. Those tools are **linear mappings**. Every one of them turns out to be a matrix, and a matrix is completely decided by just **two arrows**: where it sends $(1, 0)$ and where it sends $(0, 1)$."},
                {"id": "u-intro", "type": "text",
                 "content": "A **mapping** (function) $\\Phi: V \\to W$ takes each vector of a space $V$ to a vector of a space $W$. Vector spaces have two operations, adding and scaling, and the maps that matter in linear algebra are the ones that **respect both**: it doesn't matter whether you add (or scale) before or after applying the map."},
                {"id": "u-def", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Linear mapping)",
                          "body": "A map $\\Phi: V \\to W$ between vector spaces is a **[[linear mapping]]** if, for all $\\mathbf{x}, \\mathbf{y} \\in V$ and $\\lambda \\in \\mathbb{R}$,\n\n$$\\Phi(\\mathbf{x} + \\mathbf{y}) = \\Phi(\\mathbf{x}) + \\Phi(\\mathbf{y}) \\qquad \\text{and} \\qquad \\Phi(\\lambda\\mathbf{x}) = \\lambda\\,\\Phi(\\mathbf{x}).$$\n\nTogether: $\\Phi$ sends linear combinations to linear combinations, $\\Phi(\\lambda\\mathbf{x} + \\psi\\mathbf{y}) = \\lambda\\Phi(\\mathbf{x}) + \\psi\\Phi(\\mathbf{y})$."}},
                {"id": "u-zero", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Quick test: does it fix the origin?",
                          "body": "Every linear map sends $\\mathbf{0}$ to $\\mathbf{0}$, since $\\Phi(\\mathbf{0}) = \\Phi(0 \\cdot \\mathbf{0}) = 0 \\cdot \\Phi(\\mathbf{0}) = \\mathbf{0}$. So if a map moves the origin, it is **not** linear. (The converse is false: fixing the origin doesn't prove linearity.)"}},
                {"id": "u-qc-which", "type": "quick-check",
                 "data": {"question": "Which maps $\\mathbb{R}^2 \\to \\mathbb{R}^2$ are linear? Select all that apply.",
                          "format": "multi",
                          "options": ["$(x, y) \\mapsto (2x,\\; x + y)$", "$(x, y) \\mapsto (x + 1,\\; y)$", "$(x, y) \\mapsto (x^2,\\; y)$", "$(x, y) \\mapsto (y,\\; x)$", "$(x, y) \\mapsto (xy,\\; 0)$"],
                          "answer": [0, 3],
                          "explanation": "The \"+1\" moves the origin. Squaring breaks scaling: doubling $x$ quadruples $x^2$. $xy$ breaks scaling too. The other two only use \"number × variable, then add\"."}},
                {"id": "u-thm-matrix", "type": "callout",
                 "data": {"variant": "theorem", "label": "Theorem (Matrices are linear maps, and vice versa)",
                          "body": "For any $A \\in \\mathbb{R}^{m \\times n}$, the map $\\mathbf{x} \\mapsto A\\mathbf{x}$ is linear from $\\mathbb{R}^n$ to $\\mathbb{R}^m$. And **every** linear map $\\Phi: \\mathbb{R}^n \\to \\mathbb{R}^m$ is of this form, with\n\n$$A = \\big[\\; \\Phi(\\mathbf{e}_1) \\;\\; \\Phi(\\mathbf{e}_2) \\;\\; \\cdots \\;\\; \\Phi(\\mathbf{e}_n) \\;\\big]:$$\n\nthe columns of $A$ are the images of the standard basis vectors.",
                          "proof": "Linearity of $A\\mathbf{x}$ is distributivity: $A(\\mathbf{x} + \\mathbf{y}) = A\\mathbf{x} + A\\mathbf{y}$ and $A(\\lambda\\mathbf{x}) = \\lambda A\\mathbf{x}$. Conversely, write $\\mathbf{x} = x_1\\mathbf{e}_1 + \\dots + x_n\\mathbf{e}_n$. Linearity gives $\\Phi(\\mathbf{x}) = x_1\\Phi(\\mathbf{e}_1) + \\dots + x_n\\Phi(\\mathbf{e}_n)$, which by the column picture is exactly $A\\mathbf{x}$ for the matrix with columns $\\Phi(\\mathbf{e}_i)$."}},
                {"id": "u-columns", "type": "text",
                 "content": "That theorem is the most practical fact in this chapter: **to find the matrix of a linear map, just ask where the basis vectors go, and write the answers as columns.** The map is then known everywhere, because every vector is a combination of basis vectors, and linearity carries the combination through.\n\nThe matrix of a map in chosen bases is called its **[[transformation matrix]]**."},
                {"id": "u-we-build", "type": "worked-example", "title": "Building transformation matrices from two arrows",
                 "data": [
                     {"label": "Rotate 90° anticlockwise", "content": "$\\mathbf{e}_1 = (1, 0) \\mapsto (0, 1)$ and $\\mathbf{e}_2 = (0, 1) \\mapsto (-1, 0)$, so $R = \\begin{bmatrix} " + mstr(ROT90) + " \\end{bmatrix}$."},
                     {"label": "Reflect in the line $y = x$", "content": "$\\mathbf{e}_1 \\mapsto (0, 1)$ and $\\mathbf{e}_2 \\mapsto (1, 0)$ (the axes swap), so $F = \\begin{bmatrix} " + mstr(REFL_DIAG) + " \\end{bmatrix}$."},
                     {"label": "Stretch horizontally by 2", "content": "$\\mathbf{e}_1 \\mapsto (2, 0)$ and $\\mathbf{e}_2 \\mapsto (0, 1)$, so $D = \\begin{bmatrix} " + mstr(STRETCH_X) + " \\end{bmatrix}$."},
                     {"label": "Project onto the $x$-axis", "content": "$\\mathbf{e}_1 \\mapsto (1, 0)$ and $\\mathbf{e}_2 \\mapsto (0, 0)$, so $P = \\begin{bmatrix} " + mstr(PROJ_X) + " \\end{bmatrix}$. This one flattens the whole plane onto a line."}],
                 "meta": {"insight": "No formulas memorized: just picture where the two unit arrows land."}},
                {"id": "u-viz", "type": "visualizer", "title": "Try the classic linear maps",
                 "data": {"lens": "matrix-transform", "visualizerData": {
                     "matrix": ROT90.astype(int).tolist(), "editable": True, "animate": True,
                     "show": ["grid", "basis", "unit-square", "determinant"],
                     "presets": [
                         {"label": "Rotate 90°", "matrix": ROT90.astype(int).tolist()},
                         {"label": "Reflect in y = x", "matrix": REFL_DIAG.astype(int).tolist()},
                         {"label": "Stretch x by 2", "matrix": STRETCH_X.astype(int).tolist()},
                         {"label": "Shear", "matrix": SHEAR.astype(int).tolist()},
                         {"label": "Project onto x-axis", "matrix": PROJ_X.astype(int).tolist()}]}}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: use the images of e1 and e2",
                 "data": {"steps": [
                     {"content": "A linear map sends $\\mathbf{e}_1 \\mapsto (3, 1)$ and $\\mathbf{e}_2 \\mapsto (-1, 2)$. Where does it send $\\mathbf{x} = (2, 1)$?"},
                     {"content": "$\\mathbf{x} = 2\\mathbf{e}_1 + 1\\mathbf{e}_2$, so by linearity $\\Phi(\\mathbf{x}) = 2\\,(3, 1) + 1\\,(-1, 2)$."},
                     {"blank": True, "prompt": "First entry: $2 \\cdot 3 + 1 \\cdot (-1) = \\;?$", "format": "numeric", "answer": "5"},
                     {"content": "Second entry: $2 \\cdot 1 + 1 \\cdot 2 = 4$. So $\\Phi(2, 1) = (5, 4)$: the same as $\\begin{bmatrix} 3 & -1 \\\\ 1 & 2 \\end{bmatrix}\\begin{bmatrix} 2 \\\\ 1 \\end{bmatrix}$."}],
                     "explanation": "$6 - 1 = 5$. Knowing two arrows was enough to compute the map anywhere."}},
                {"id": "u-qc-rot", "type": "quick-check",
                 "data": {"question": "Write the matrix of the linear map that **rotates by 90° clockwise**.",
                          "format": "matrix", "rows": 2, "cols": 2, "answer": [[0, 1], [-1, 0]],
                          "explanation": "Clockwise sends $\\mathbf{e}_1 = (1, 0) \\mapsto (0, -1)$ and $\\mathbf{e}_2 = (0, 1) \\mapsto (1, 0)$; those are the columns. It's $R^{-1} = R^\\top$ for the anticlockwise $R$."}},
                {"id": "u-compose", "type": "text",
                 "content": "**Doing one map after another.** If $\\Phi$ has matrix $A$ and $\\Psi$ has matrix $B$, then \"first $\\Phi$, then $\\Psi$\" is $\\mathbf{x} \\mapsto B(A\\mathbf{x}) = (BA)\\mathbf{x}$. **Composition is matrix multiplication**, read right to left, which is why chapter 2 found that order matters: rotating then shearing is a different map from shearing then rotating. And if $\\Phi$ can be undone, its inverse map has matrix $A^{-1}$."},
                {"id": "u-def-ker-im", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Kernel and image)",
                          "body": "For a linear map $\\Phi: V \\to W$:\n\n- the **[[kernel]]** $\\ker\\Phi = \\{\\mathbf{v} \\in V : \\Phi(\\mathbf{v}) = \\mathbf{0}\\}$ is everything that gets crushed to zero;\n- the **[[image]]** $\\operatorname{Im}\\Phi = \\{\\Phi(\\mathbf{v}) : \\mathbf{v} \\in V\\}$ is everything the map can reach.\n\nFor $\\Phi(\\mathbf{x}) = A\\mathbf{x}$ these are exactly the **null space** and the **column space** of $A$ from chapters 4 and 6, and rank–nullity becomes\n\n$$\\dim(\\ker\\Phi) + \\dim(\\operatorname{Im}\\Phi) = \\dim V.$$\n\nInformation lost (kernel) plus information kept (image) adds up to what came in."}},
                {"id": "u-types", "type": "comparison",
                 "data": {"headers": ["Property", "Meaning", "Test for $A \\in \\mathbb{R}^{m \\times n}$", "Example in $\\mathbb{R}^2$"],
                          "items": [
                              ["**[[injective]]**", "different inputs give different outputs", "$\\ker = \\{\\mathbf{0}\\}$, i.e. $\\operatorname{rk}(A) = n$", "rotation ✓, projection onto $x$-axis ✗"],
                              ["**[[surjective]]**", "every output is reached", "$\\operatorname{rk}(A) = m$", "stretch ✓, projection ✗ (only reaches the $x$-axis)"],
                              ["**bijective** (an **[[isomorphism]]**)", "both: the map can be undone", "square and full rank (invertible)", "rotation, reflection, shear, stretch ✓"]]}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "The projection $P(x, y) = (x, 0)$ onto the $x$-axis: is it injective?",
                 "data": {"options": ["Yes", "No"],
                          "answer": "No.",
                          "explanation": "$(3, 1)$ and $(3, 5)$ both land on $(3, 0)$. Its kernel is the whole $y$-axis: every $(0, y)$ is crushed to $\\mathbf{0}$. Lost information can't be recovered, so $P$ has no inverse."}},
                {"id": "u-iso", "type": "callout",
                 "data": {"variant": "theorem", "label": "Theorem (Same dimension, same space)",
                          "body": "Two finite-dimensional vector spaces are isomorphic (there is a bijective linear map between them) **exactly when they have the same dimension**.\n\nSo every $n$-dimensional space is, for all linear-algebra purposes, just $\\mathbb{R}^n$ in disguise. The polynomials $a + bx + cx^2$ from chapter 4 are $\\mathbb{R}^3$ via $a + bx + cx^2 \\leftrightarrow (a, b, c)$; a $28 \\times 28$ image is a vector in $\\mathbb{R}^{784}$. That's why everything you learn about $\\mathbb{R}^n$ applies to all of them."}},
                {"id": "u-basis-change", "type": "text",
                 "content": "**Same map, different matrix.** A transformation matrix depends on the basis you describe vectors in. If you switch to a new basis $\\mathbf{b}_1, \\dots, \\mathbf{b}_n$ (the columns of an invertible matrix $S$), the same map $\\mathbf{x} \\mapsto A\\mathbf{x}$ of $\\mathbb{R}^n$ to itself gets the new matrix\n\n$$\\tilde A = S^{-1} A S.$$\n\nRead it right to left: convert new coordinates to standard ones ($S$), apply the map ($A$), convert back ($S^{-1}$). Matrices related like this are called **[[similar matrices]]**: different descriptions of one map. (For maps between two different spaces, with new bases $S$ in the domain and $T$ in the target, the formula is $\\tilde A = T^{-1}AS$.) Picking a clever basis can make the matrix dramatically simpler."},
                {"id": "u-we-basis", "type": "worked-example", "title": "A basis that makes a map simple",
                 "data": [
                     {"label": "The map", "content": "$A = \\begin{bmatrix} " + mstr(A_SYM) + " \\end{bmatrix}$ mixes $x$ and $y$ together. What does it actually do?"},
                     {"label": "Try the basis $\\mathbf{b}_1 = (1, 1)$, $\\mathbf{b}_2 = (1, -1)$", "content": "$A\\mathbf{b}_1 = (3, 3) = 3\\mathbf{b}_1$ and $A\\mathbf{b}_2 = (1, -1) = 1\\mathbf{b}_2$."},
                     {"label": "Write the new matrix", "content": "With $S = \\begin{bmatrix} " + mstr(S) + " \\end{bmatrix}$: $\\tilde A = S^{-1}AS = \\begin{bmatrix} 3 & 0 \\\\ 0 & 1 \\end{bmatrix}$."},
                     {"label": "Interpret", "content": "In this basis the map just **stretches along $(1, 1)$ by 3** and leaves the $(1, -1)$ direction alone. All the \"mixing\" was an artefact of describing it in the standard basis."}],
                 "meta": {"insight": "Directions that a map only stretches are called eigenvectors. Finding them is the main topic of Matrix Decompositions (A3), and it's the heart of PCA."}},
                {"id": "u-viz-eigen", "type": "visualizer", "title": "See it: (1, 1) is stretched by 3, (1, −1) stays the same",
                 "data": {"lens": "matrix-transform", "visualizerData": {
                     "matrix": A_SYM.astype(int).tolist(), "editable": False, "animate": True,
                     "show": ["grid", "unit-square"],
                     "vectors": [{"x": 1, "y": 1, "label": "b1", "color": PURPLE}, {"x": 1, "y": -1, "label": "b2", "color": ORANGE}]}}},
                {"id": "u-pitfall", "type": "pitfall",
                 "meta": {"misconception": "Moving every point by a fixed vector, $\\mathbf{x} \\mapsto \\mathbf{x} + \\mathbf{b}$, is a linear map; so is $f(x) = 2x + 3$ from school.",
                          "correction": "Both move the origin: $\\mathbf{0} \\mapsto \\mathbf{b} \\neq \\mathbf{0}$, and $f(0) = 3$. In linear algebra, \"linear\" means no constant term. Maps of the form $\\mathbf{x} \\mapsto A\\mathbf{x} + \\mathbf{b}$ are called **affine**, the topic of the next chapter."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Linear maps that aren't geometry: differentiation",
                 "content": "Differentiation is linear: $(f + g)' = f' + g'$ and $(\\lambda f)' = \\lambda f'$. On polynomials of degree at most 2, with basis $(1, x, x^2)$, it sends $1 \\mapsto 0$, $x \\mapsto 1$, $x^2 \\mapsto 2x$. Write those images as columns:\n\n$$D = \\begin{bmatrix} 0 & 1 & 0 \\\\ 0 & 0 & 2 \\\\ 0 & 0 & 0 \\end{bmatrix}.$$\n\nCheck: $5 + 3x + 4x^2$ is $(5, 3, 4)$, and $D(5, 3, 4) = (3, 8, 0)$, which is $3 + 8x$ ✓. Its kernel is the constant polynomials (rank 2, nullity 1), which is why integration needs \"$+\\,C$\".",
                 "data": {"level": "optional"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "A neural-network layer computes $\\sigma(W\\mathbf{x} + \\mathbf{b})$: a linear map $W$, a shift $\\mathbf{b}$, then a non-linear function $\\sigma$. Why the $\\sigma$? Because **composing linear maps gives a linear map**: without it, a 100-layer network $W_{100} \\cdots W_2 W_1\\mathbf{x}$ is just one matrix, no more powerful than a single layer, and it can never learn a curved decision boundary. Linear maps also show up as **data augmentation** (rotating and flipping training images), as **embedding projections** in transformers (each attention head starts with three linear maps of every token), and as dimensionality reduction (projecting 784-pixel images down to a few dimensions)."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "A linear map preserves addition and scaling. It always fixes the origin.",
                     "Every matrix gives a linear map $\\mathbf{x} \\mapsto A\\mathbf{x}$, and every linear map $\\mathbb{R}^n \\to \\mathbb{R}^m$ is a matrix.",
                     "The columns of the matrix are the images of the basis vectors.",
                     "Composition of maps = product of matrices (right to left); inverse map = inverse matrix.",
                     "Kernel = null space, image = column space; $\\dim\\ker + \\dim\\operatorname{Im} = \\dim V$.",
                     "Injective ⟺ rank $= n$; surjective ⟺ rank $= m$; isomorphism ⟺ invertible. Same dimension ⟺ isomorphic.",
                     "Changing basis changes the matrix: $\\tilde A = S^{-1}AS$ (similar matrices)."],
                     "formulas": ["\\Phi(\\lambda\\mathbf{x} + \\psi\\mathbf{y}) = \\lambda\\Phi(\\mathbf{x}) + \\psi\\Phi(\\mathbf{y})",
                                  "A = [\\,\\Phi(\\mathbf{e}_1) \\; \\cdots \\; \\Phi(\\mathbf{e}_n)\\,]",
                                  "\\tilde A = S^{-1}AS"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-we-reflect", "type": "worked-example", "title": "Reflect twice and you're back",
                 "data": [
                     {"label": "The reflection", "content": "$F = \\begin{bmatrix} 0 & 1 \\\\ 1 & 0 \\end{bmatrix}$ swaps $x$ and $y$ (mirror in $y = x$)."},
                     {"label": "Compose with itself", "content": "$F F = \\begin{bmatrix} 0 \\cdot 0 + 1 \\cdot 1 & 0 \\cdot 1 + 1 \\cdot 0 \\\\ 1 \\cdot 0 + 0 \\cdot 1 & 1 \\cdot 1 + 0 \\cdot 0 \\end{bmatrix} = I$"},
                     {"label": "Conclusion", "content": "$F^{-1} = F$: a reflection is its own inverse, as you'd expect from a mirror."}],
                 "meta": {"insight": "Matrix identities often have obvious geometric meanings. Use the picture to check the algebra, and the algebra to check the picture."}},
                {"id": "r-trace", "type": "code-trace", "title": "Computing a map from where e1 and e2 go",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 3, "variable": "out1", "answer": "5"}]}},
                {"id": "r-code-shape", "type": "runnable-code", "title": "Transform a shape",
                 "data": {"code": "import numpy as np\n\n# A small arrow logo: one (x, y) point per row\nlogo = np.array([[0, 0], [2, 0], [2, -1], [4, 1], [2, 3], [2, 2], [0, 2]])\n\nR = np.array([[0, -1], [1, 0]])   # rotate 90 degrees anticlockwise\nH = np.array([[1, 1], [0, 1]])    # shear\n\n# Points are ROWS, so apply A as  points @ A.T  (same as (A @ points.T).T)\nprint('rotated:', (logo @ R.T).tolist())\nprint('rotate then shear == (H @ R):', np.array_equal(logo @ R.T @ H.T, logo @ (H @ R).T))\nprint('order matters:', not np.array_equal(H @ R, R @ H))",
                          "editable": True, "packages": ["numpy"],
                          "expectedOutput": "rotated: [[0, 0], [0, 2], [1, 2], [-1, 4], [-3, 2], [-2, 2], [-2, 0]]\nrotate then shear == (H @ R): True\norder matters: True"}},
                {"id": "r-code-linear", "type": "runnable-code", "title": "Test linearity numerically",
                 "data": {"code": "import numpy as np\nrng = np.random.default_rng(0)\n\nmaps = {\n    'x -> (2x, x+y)': lambda v: np.array([2 * v[0], v[0] + v[1]]),\n    'x -> (x+1, y)':  lambda v: np.array([v[0] + 1, v[1]]),\n    'x -> (x^2, y)':  lambda v: np.array([v[0] ** 2, v[1]]),\n}\n\nfor name, f in maps.items():\n    x, y, lam = rng.normal(size=2), rng.normal(size=2), rng.normal()\n    additive = np.allclose(f(x + y), f(x) + f(y))\n    homogeneous = np.allclose(f(lam * x), lam * f(x))\n    print(f'{name:16} additive={additive}  homogeneous={homogeneous}')",
                          "editable": True, "packages": ["numpy"],
                          "expectedOutput": "x -> (2x, x+y)   additive=True  homogeneous=True\nx -> (x+1, y)    additive=False  homogeneous=False\nx -> (x^2, y)    additive=False  homogeneous=False"}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["Claim: $T(\\mathbf{x}) = \\mathbf{x} + (1, 2)$ is linear.",
                                    "Additivity: $T(\\mathbf{x} + \\mathbf{y}) = \\mathbf{x} + \\mathbf{y} + (1, 2)$.",
                                    "And $T(\\mathbf{x}) + T(\\mathbf{y}) = \\mathbf{x} + (1, 2) + \\mathbf{y} + (1, 2) = \\mathbf{x} + \\mathbf{y} + (1, 2)$.",
                                    "The two sides match, so $T$ is additive, and it's clearly linear."],
                          "errorLine": 2,
                          "explanation": "$(1, 2) + (1, 2) = (2, 4)$, not $(1, 2)$. The two sides differ, so $T$ is not additive. Faster: $T(\\mathbf{0}) = (1, 2) \\neq \\mathbf{0}$. A translation is affine, not linear."}},
                {"id": "r-matching", "type": "matching", "title": "Match the map to its matrix",
                 "data": {"left": ["Rotate 90° anticlockwise", "Reflect in the $x$-axis", "Project onto the $y$-axis", "Scale everything by 3", "Shear: push $x$ by $y$"],
                          "right": ["$\\begin{bmatrix} 0 & -1 \\\\ 1 & 0 \\end{bmatrix}$", "$\\begin{bmatrix} 1 & 0 \\\\ 0 & -1 \\end{bmatrix}$", "$\\begin{bmatrix} 0 & 0 \\\\ 0 & 1 \\end{bmatrix}$", "$\\begin{bmatrix} 3 & 0 \\\\ 0 & 3 \\end{bmatrix}$", "$\\begin{bmatrix} 1 & 1 \\\\ 0 & 1 \\end{bmatrix}$"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "For each map, ask where $(1, 0)$ and $(0, 1)$ go and read the columns."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Linear map", "back": "$\\Phi(\\mathbf{x} + \\mathbf{y}) = \\Phi(\\mathbf{x}) + \\Phi(\\mathbf{y})$ and $\\Phi(\\lambda\\mathbf{x}) = \\lambda\\Phi(\\mathbf{x})$."},
                     {"front": "Columns of the transformation matrix", "back": "The images of the basis vectors."},
                     {"front": "Composition of linear maps", "back": "Matrix product, right to left: first $A$ then $B$ is $BA$."},
                     {"front": "Kernel / image of $\\mathbf{x} \\mapsto A\\mathbf{x}$", "back": "Null space / column space of $A$."},
                     {"front": "Injective ⟺", "back": "kernel $= \\{\\mathbf{0}\\}$ ⟺ rank $= n$."},
                     {"front": "Change of basis", "back": "$\\tilde A = S^{-1}AS$ (similar matrices)."},
                     {"front": "Is $x \\mapsto x + 5$ linear?", "back": "No: it moves the origin (it's affine)."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain why knowing where a linear map sends $\\mathbf{e}_1, \\dots, \\mathbf{e}_n$ tells you where it sends every vector.",
                          "minChars": 80,
                          "modelAnswer": "Every vector is a combination of the basis vectors, $\\mathbf{x} = x_1\\mathbf{e}_1 + \\dots + x_n\\mathbf{e}_n$. A linear map preserves combinations, so $\\Phi(\\mathbf{x}) = x_1\\Phi(\\mathbf{e}_1) + \\dots + x_n\\Phi(\\mathbf{e}_n)$. So the images of the basis vectors, placed as the columns of a matrix, determine the map everywhere.",
                          "rubric": ["Writes $\\mathbf{x}$ as a combination of the basis vectors", "Uses linearity to pass the combination through $\\Phi$", "Connects this to the columns of the matrix"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "help",
                 "instruction": "Is $\\Phi(x, y) = (x - y,\\; 3y)$ linear? If so, give its matrix.",
                 "solution": "Yes: only \"number × variable, then add\". $\\mathbf{e}_1 \\mapsto (1, 0)$, $\\mathbf{e}_2 \\mapsto (-1, 3)$, so $A = \\begin{bmatrix} 1 & -1 \\\\ 0 & 3 \\end{bmatrix}$."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "A linear map $\\mathbb{R}^3 \\to \\mathbb{R}^2$ can never be injective. Why?",
                 "solution": "Its matrix is $2 \\times 3$, so rank ≤ 2 < 3 = number of columns. By rank–nullity the kernel has dimension at least 1: some nonzero vector is sent to $\\mathbf{0}$."},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "Find the matrix that first reflects in the $x$-axis and then rotates 90° anticlockwise.",
                 "solution": "Reflect $F = \\begin{bmatrix} 1 & 0 \\\\ 0 & -1 \\end{bmatrix}$, rotate $R = \\begin{bmatrix} 0 & -1 \\\\ 1 & 0 \\end{bmatrix}$. \"First $F$, then $R$\" is $RF = \\begin{bmatrix} 0 & 1 \\\\ 1 & 0 \\end{bmatrix}$: a reflection in $y = x$!"},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-matrix",
                     "question": "A linear map sends $\\mathbf{e}_1 \\mapsto (2, 0)$ and $\\mathbf{e}_2 \\mapsto (1, 3)$. Write its matrix.",
                     "rows": 2, "cols": 2, "answer": [[2, 1], [0, 3]],
                     "hint": "The images are the **columns**."},
                    {"id": "pm-2", "type": "math-matrix",
                     "question": "Using that map, compute $\\Phi(1, -1)$. Enter it as a column.",
                     "rows": 2, "cols": 1, "answer": [[1], [-3]],
                     "hint": "$\\Phi(1, -1) = 1 \\cdot \\Phi(\\mathbf{e}_1) - 1 \\cdot \\Phi(\\mathbf{e}_2)$."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "A linear map $\\mathbb{R}^4 \\to \\mathbb{R}^2$ has a 2-dimensional image. What is the dimension of its kernel?",
                     "answer": "2", "hint": "$\\dim\\ker + \\dim\\operatorname{Im} = \\dim$ of the domain."},
                    {"id": "pm-4", "type": "math-matrix",
                     "question": "Write the matrix of the reflection in the $x$-axis, $(x, y) \\mapsto (x, -y)$.",
                     "rows": 2, "cols": 2, "answer": [[1, 0], [0, -1]],
                     "hint": "Where do $(1, 0)$ and $(0, 1)$ go?"},
                    {"id": "pm-5", "type": "math-matrix",
                     "question": "Write the matrix of \"first rotate 90° anticlockwise, then reflect in the $x$-axis\".",
                     "rows": 2, "cols": 2, "answer": [[0, -1], [-1, 0]],
                     "hint": "First $R$, then $F$: the product is $FR$ (right to left)."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `matrix_from_images(images)` that takes the images of $\\mathbf{e}_1, \\dots, \\mathbf{e}_n$ (a list of vectors) and returns the transformation matrix as a NumPy array.",
                     "initialCode": "import numpy as np\n\ndef matrix_from_images(images):\n    # TODO: the images are the COLUMNS of the matrix\n    pass\n\nA = matrix_from_images([[3, 1], [-1, 2]])\nprint(A @ np.array([2, 1]))",
                     "solution": "import numpy as np\n\ndef matrix_from_images(images):\n    return np.column_stack(images)\n\nA = matrix_from_images([[3, 1], [-1, 2]])\nprint(A @ np.array([2, 1]))",
                     "expected": "[5 4]",
                     "tests": "import numpy as np\nA = matrix_from_images([[3, 1], [-1, 2]])\nassert np.array_equal(A, [[3, -1], [1, 2]]), 'images go in the columns, not the rows'\nassert np.array_equal(A @ np.array([2, 1]), [5, 4])\nassert np.array_equal(matrix_from_images([[0, 1], [-1, 0]]), [[0, -1], [1, 0]]), 'rotation by 90 degrees'\nB = matrix_from_images([[1, 2, 0], [0, 1, 1]])\nassert B.shape == (3, 2), 'R^2 -> R^3 gives a 3 x 2 matrix'",
                     "hints": ["`np.column_stack(images)` places each image in a column.", "`np.array(images)` would put them in rows. Try it and see the test fail."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `rotation(theta)` returning the $2 \\times 2$ matrix that rotates anticlockwise by `theta` radians. Use the columns idea: $\\mathbf{e}_1 \\mapsto (\\cos\\theta, \\sin\\theta)$ and $\\mathbf{e}_2 \\mapsto (-\\sin\\theta, \\cos\\theta)$. The tests check that rotating by $a$ then $b$ equals rotating by $a + b$.",
                     "initialCode": "import numpy as np\n\ndef rotation(theta):\n    # TODO: columns are the images of e1 and e2\n    pass\n\nprint(np.round(rotation(np.pi / 2), 3))",
                     "solution": "import numpy as np\n\ndef rotation(theta):\n    c, s = np.cos(theta), np.sin(theta)\n    return np.array([[c, -s], [s, c]])\n\nprint(np.round(rotation(np.pi / 2), 3))",
                     "expected": "[[ 0. -1.]\n [ 1.  0.]]",
                     "tests": "import numpy as np\nassert np.allclose(rotation(np.pi / 2), [[0, -1], [1, 0]])\nassert np.allclose(rotation(0), np.eye(2))\nfor a, b in [(0.3, 1.1), (2.0, -0.5), (np.pi, np.pi)]:\n    assert np.allclose(rotation(b) @ rotation(a), rotation(a + b)), 'rotating by a then b is rotating by a + b'\nassert np.allclose(rotation(0.7).T @ rotation(0.7), np.eye(2)), 'the inverse of a rotation is its transpose'\nassert np.allclose(rotation(np.pi / 4) @ np.array([1.0, 0.0]), [np.sqrt(0.5), np.sqrt(0.5)])",
                     "hints": ["`np.cos` and `np.sin` work in radians.", "First column `(c, s)`, second column `(-s, c)`."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Which property does every linear map have?",
                     "options": ["It sends $\\mathbf{0}$ to $\\mathbf{0}$", "It is invertible", "It preserves lengths", "It maps $\\mathbb{R}^n$ to $\\mathbb{R}^n$"], "correctAnswer": 0,
                     "explanation": "$\\Phi(\\mathbf{0}) = \\Phi(0 \\cdot \\mathbf{0}) = 0 \\cdot \\Phi(\\mathbf{0}) = \\mathbf{0}$. Many linear maps aren't invertible (projections), don't preserve length (stretches), or change dimension."},
                    {"id": "pcon-2", "question": "A linear map $\\Phi: \\mathbb{R}^3 \\to \\mathbb{R}^3$ has a 1-dimensional kernel. What can you say about its image?",
                     "options": ["It is all of $\\mathbb{R}^3$", "It is a plane through the origin (dimension 2)", "It is a line", "It is just $\\{\\mathbf{0}\\}$"], "correctAnswer": 1,
                     "explanation": "$\\dim\\operatorname{Im} = 3 - 1 = 2$."},
                    {"id": "pcon-3", "question": "$A$ and $S^{-1}AS$ (with $S$ invertible) are…",
                     "options": ["always equal", "the same linear map described in two different bases", "inverses of each other", "unrelated"], "correctAnswer": 1,
                     "explanation": "They're similar matrices: one map, two coordinate systems."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which maps are linear? (Select all.)",
             "options": ["$(x, y) \\mapsto (3x - y,\\; 0)$", "$(x, y) \\mapsto (x,\\; y + 2)$", "$(x, y, z) \\mapsto x + y + z$", "$(x, y) \\mapsto (|x|,\\; y)$", "$(x, y) \\mapsto (y,\\; -x)$"],
             "correctAnswer": [0, 2, 4],
             "explanation": "\"+2\" moves the origin; $|x|$ breaks scaling by negative numbers ($|-x| \\neq -|x|$). The others are matrix maps."},
            {"id": "q2", "type": "matrix", "dimension": "Numerical", "rows": 3, "cols": 2,
             "question": "A linear map $\\mathbb{R}^2 \\to \\mathbb{R}^3$ sends $\\mathbf{e}_1 \\mapsto (1, 2, 0)$ and $\\mathbf{e}_2 \\mapsto (0, 1, 1)$. Write its matrix.",
             "correctAnswer": [[1, 0], [2, 1], [0, 1]],
             "explanation": "The images are the columns, giving a $3 \\times 2$ matrix."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "Every linear map sends the zero vector to the zero vector.",
             "options": ["True", "False"], "correctAnswer": 0,
             "explanation": "True: $\\Phi(\\mathbf{0}) = 0 \\cdot \\Phi(\\mathbf{0}) = \\mathbf{0}$."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "The map $\\mathbf{x} \\mapsto A\\mathbf{x}$ with $A \\in \\mathbb{R}^{3 \\times 5}$ has a kernel of dimension 3. What is the dimension of its image?",
             "correctAnswer": "2",
             "explanation": "$\\dim\\operatorname{Im} = 5 - 3 = 2$ (the domain is $\\mathbb{R}^5$)."},
            {"id": "q5", "type": "mcq", "dimension": "Theory",
             "question": "When is the map $\\mathbf{x} \\mapsto A\\mathbf{x}$, $A \\in \\mathbb{R}^{m \\times n}$, injective?",
             "options": ["When $\\operatorname{rk}(A) = m$", "When $\\operatorname{rk}(A) = n$", "When $A$ is square", "Always"], "correctAnswer": 1,
             "explanation": "Injective ⟺ kernel $= \\{\\mathbf{0}\\}$ ⟺ no free variables ⟺ rank equals the number of columns."},
            {"id": "q6", "type": "matrix", "dimension": "Numerical", "rows": 2, "cols": 2,
             "question": "Write the matrix of \"first stretch $x$ by 2, then rotate 90° anticlockwise\".",
             "correctAnswer": [[0, -1], [2, 0]],
             "explanation": "Stretch $D = \\begin{bmatrix} 2 & 0 \\\\ 0 & 1 \\end{bmatrix}$, rotate $R = \\begin{bmatrix} 0 & -1 \\\\ 1 & 0 \\end{bmatrix}$; first $D$ then $R$ is $RD$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "`pts` stores one point per **row**. This code should rotate them 90° anticlockwise, but $(1, 0)$ ends up at $(0, -1)$. What's the fix?",
             "code": "import numpy as np\npts = np.array([[1, 0], [0, 1]])\nR = np.array([[0, -1], [1, 0]])\nprint(pts @ R)   # [[ 0 -1] [ 1  0]]  (rotated the wrong way!)",
             "options": ["Use `pts @ R.T` (or `(R @ pts.T).T`), since the points are rows", "Use `R @ pts`", "Use `pts * R`", "Swap the signs inside `R`"], "correctAnswer": 0,
             "explanation": "$R$ acts on column vectors. For row vectors, $(R\\mathbf{p})^\\top = \\mathbf{p}^\\top R^\\top$, so multiply by $R^\\top$ on the right. `pts @ R` applies $R^\\top$, the opposite rotation. (Swapping signs \"fixes\" this one case but hides the real bug.)"},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "A colleague builds a 10-layer neural network but forgets the activation functions, so each layer is just $\\mathbf{x} \\mapsto W_i\\mathbf{x}$. What happens?",
             "options": ["It works like a deep network, only slower", "The whole network equals one matrix $W_{10}\\cdots W_1$, so it can only learn linear functions", "It can't be trained at all", "It becomes non-linear automatically"], "correctAnswer": 1,
             "explanation": "Composition of linear maps is linear: ten layers collapse to a single matrix. The non-linear activations are what make depth useful."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Put the steps for finding the matrix of a linear map $\\mathbb{R}^n \\to \\mathbb{R}^m$ in order.",
             "items": ["Place the images as the columns of an $m \\times n$ matrix", "Take the standard basis $\\mathbf{e}_1, \\dots, \\mathbf{e}_n$", "Check it on one more vector, e.g. $\\Phi(\\mathbf{e}_1 + \\mathbf{e}_2)$", "Compute $\\Phi(\\mathbf{e}_1), \\dots, \\Phi(\\mathbf{e}_n)$"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Basis, images, columns, check."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"What is a linear transformation, and how is it related to a matrix?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["States the two rules: it preserves addition and scaling (so it fixes the origin)",
                               "Explains that the matrix's columns are the images of the basis vectors, so every linear map $\\mathbb{R}^n \\to \\mathbb{R}^m$ is a matrix",
                               "Mentions composition = matrix multiplication (or kernel/image = null/column space)"],
             "explanation": "Definition, the columns fact, and one consequence: that's a complete answer."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Build a mini logo editor.** The stall's arrow logo is a polygon, a list of $(x, y)$ corners. Write the tools a design app uses, all as linear maps:\n\n1. `matrix_from_images(img_e1, img_e2)` and `transform(points, A)`, which applies $A$ to every corner (points are **rows**!).\n2. `rotation(deg)`, `scaling(sx, sy)`, `shear(k)` (pushes $x$ by $k \\cdot y$), and `compose(*mats)`, which combines maps **in the order given**: `compose(A, B)` means \"first $A$, then $B$\".\n3. `area(points)` (the shoelace formula, given below) and `undo(A)`, which returns the matrix that reverses $A$, or raises `ValueError` if the map squashes the plane (it can't be undone). Then check: a map multiplies every area by $|ad - bc|$.",
            "initialCode": "import numpy as np\n\nLOGO = [(0, 0), (2, 0), (2, -1), (4, 1), (2, 3), (2, 2), (0, 2)]\n\ndef matrix_from_images(img_e1, img_e2):\n    # TODO: images of e1 and e2 are the columns\n    pass\n\ndef transform(points, A):\n    # TODO: apply A to every point (each point is a row) and return a list of (x, y) tuples\n    pass\n\ndef rotation(deg):\n    # TODO: anticlockwise rotation by deg degrees\n    pass\n\ndef scaling(sx, sy):\n    pass\n\ndef shear(k):\n    # TODO: (x, y) -> (x + k*y, y)\n    pass\n\ndef compose(*mats):\n    # TODO: compose(A, B, C) = first A, then B, then C\n    pass\n\ndef area(points):\n    # Shoelace formula (given)\n    s = 0.0\n    for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]):\n        s += x1 * y2 - x2 * y1\n    return abs(s) / 2\n\ndef undo(A):\n    # TODO: inverse matrix, or raise ValueError if |ad - bc| is (almost) 0\n    pass\n\nprint(area(LOGO), transform(LOGO, rotation(90))[:2])",
            "milestones": [
                {"id": "m1", "title": "Matrices from arrows", "description": "`matrix_from_images` and `transform` move every corner of the logo correctly.",
                 "tests": "import numpy as np\nA = matrix_from_images((3, 1), (-1, 2))\nassert np.allclose(A, [[3, -1], [1, 2]]), 'images are columns'\nout = transform(LOGO, matrix_from_images((0, 1), (-1, 0)))\nassert np.allclose(out, [(0, 0), (0, 2), (1, 2), (-1, 4), (-3, 2), (-2, 2), (-2, 0)]), 'rotating the logo by 90 degrees'\nassert len(out) == len(LOGO)\nassert np.allclose(transform([(1, 0), (0, 1)], np.array([[1, 1], [0, 1]])), [(1, 0), (1, 1)]), 'points are rows: apply A to each one'"},
                {"id": "m2", "title": "Tools and composition", "description": "Rotation, scaling and shear are correct, and `compose` applies maps in the order given.",
                 "tests": "import numpy as np\nassert np.allclose(rotation(90), [[0, -1], [1, 0]])\nassert np.allclose(rotation(180), -np.eye(2))\nassert np.allclose(scaling(2, 3), [[2, 0], [0, 3]])\nassert np.allclose(shear(1), [[1, 1], [0, 1]])\nassert np.allclose(compose(scaling(2, 1), rotation(90)), [[0, -1], [2, 0]]), 'first stretch x, THEN rotate'\nassert np.allclose(compose(rotation(90), scaling(2, 1)), [[0, -2], [1, 0]]), 'order matters'\nassert np.allclose(compose(rotation(30), rotation(60)), rotation(90))\nassert np.allclose(compose(shear(2)), shear(2))"},
                {"id": "m3", "title": "Areas and undo", "description": "Areas scale by $|ad - bc|$, and `undo` reverses any map that doesn't squash the plane.",
                 "tests": "import numpy as np\nassert np.isclose(area(LOGO), 8.0)\nassert np.isclose(area(transform(LOGO, shear(1))), 8.0), 'a shear keeps areas'\nassert np.isclose(area(transform(LOGO, scaling(2, 3))), 48.0), 'scaling by 2 and 3 multiplies area by 6'\nassert np.isclose(area(transform(LOGO, rotation(37))), 8.0), 'rotations keep areas'\nA = compose(rotation(30), scaling(2, 1), shear(0.5))\nback = transform(transform(LOGO, A), undo(A))\nassert np.allclose(back, LOGO), 'undo(A) must reverse A'\ntry:\n    undo(np.array([[1.0, 0.0], [0.0, 0.0]]))\n    raise AssertionError('a projection squashes the plane and cannot be undone')\nexcept ValueError:\n    pass"},
            ],
            "tests": "",
        },
    },
}

chapter["stages"]["apply"]["tests"] = "\n".join(m["tests"] for m in chapter["stages"]["apply"]["milestones"])

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(chapter, f, indent=2, ensure_ascii=False)
    f.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
