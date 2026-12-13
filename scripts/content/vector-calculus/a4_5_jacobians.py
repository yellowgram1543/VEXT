"""
Generates A4.5 "Gradients of Vector-Valued Functions" (Jacobians; MML 5.3, written in our own words).

Run from the repo root:
    python3 scripts/content/vector-calculus/a4_5_jacobians.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "vector-calculus", "chapters", "05-gradients-of-vector-functions.json")

PURPLE, DARK, ORANGE, BLUE = "#7B287D", "#330C2F", "#E07A5F", "#3D8BFD"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def close(a, b, tol=1e-7):
    return math.isclose(a, b, rel_tol=tol, abs_tol=tol)


def num_jac(f, v, h=1e-5):
    cols = []
    for j in range(len(v)):
        up, dn = list(v), list(v)
        up[j] += h
        dn[j] -= h
        fu, fd = f(up), f(dn)
        cols.append([(a - b) / (2 * h) for a, b in zip(fu, fd)])
    return [[cols[j][i] for j in range(len(v))] for i in range(len(cols[0]))]


def mat_close(A, B, tol=1e-6):
    return all(close(a, b, tol) for ra, rb in zip(A, B) for a, b in zip(ra, rb)) and len(A) == len(B)


def det2(J):
    return J[0][0] * J[1][1] - J[0][1] * J[1][0]


def shoelace(P):
    return abs(sum(P[i][0] * P[(i + 1) % len(P)][1] - P[(i + 1) % len(P)][0] * P[i][1] for i in range(len(P)))) / 2


def sig(z):
    return 1 / (1 + math.exp(-z))


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
fA = lambda v: [v[0] ** 2 * v[1], 5 * v[0] + math.sin(v[1])]  # noqa: E731
assert mat_close(num_jac(fA, [1, 0]), [[0, 1], [5, 1]]) and det2([[0, 1], [5, 1]]) == -5
lin = lambda v: [2 * v[0] + v[1], 3 * v[1]]  # noqa: E731
assert mat_close(num_jac(lin, [0.7, -2]), [[2, 1], [0, 3]]) and det2([[2, 1], [0, 3]]) == 6
qc = lambda v: [3 * v[0] + 2 * v[1], v[0] - v[1]]  # noqa: E731
assert mat_close(num_jac(qc, [1, 1]), [[3, 2], [1, -1]]) and det2([[3, 2], [1, -1]]) == -5
# squaring map F(x, y) = (x^2 - y^2, 2xy), J = [[2x, -2y], [2y, 2x]], det = 4(x^2 + y^2)
SQ = lambda v: [v[0] ** 2 - v[1] ** 2, 2 * v[0] * v[1]]  # noqa: E731
assert mat_close(num_jac(SQ, [1, 0.5]), [[2, -1], [1, 2]]) and det2([[2, -1], [1, 2]]) == 5
# image of the square [0.8, 1.2] x [0.3, 0.7] (area 0.16)
CORN = [(0.8, 0.3), (1.2, 0.3), (1.2, 0.7), (0.8, 0.7)]
EDGE = []
for i in range(4):
    a, b = CORN[i], CORN[(i + 1) % 4]
    EDGE += [(a[0] + (b[0] - a[0]) * t / 16, a[1] + (b[1] - a[1]) * t / 16) for t in range(16)]
IMG = [SQ(p) for p in EDGE]
IMG_AREA = shoelace(IMG)
assert round(IMG_AREA, 3) == 0.817 and round(shoelace(CORN), 2) == 0.16 and round(5 * 0.16, 2) == 0.8
JP = [SQ([1, 0.5])[0] + 2 * dx - 1 * dy for dx, dy in [(-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2)]]
JPY = [SQ([1, 0.5])[1] + 1 * dx + 2 * dy for dx, dy in [(-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2)]]
PARA = [[round(x, 4), round(y, 4)] for x, y in zip(JP, JPY)]
assert close(shoelace(PARA), 0.8)
# polar: (r, t) -> (r cos t, r sin t), det = r
pol = lambda v: [v[0] * math.cos(v[1]), v[0] * math.sin(v[1])]  # noqa: E731
for r, t in [(2, 0), (2, 1.1), (0.5, 3)]:
    assert close(det2(num_jac(pol, [r, t])), r)
assert mat_close(num_jac(pol, [2, 0]), [[1, 0], [0, 2]])
# elementwise sigmoid Jacobian is diagonal
sj = num_jac(lambda z: [sig(z[0]), sig(z[1])], [0, 2])
assert close(sj[0][0], 0.25) and close(sj[1][1], sig(2) * (1 - sig(2))) and close(sj[0][1], 0) and round(sig(2) * (1 - sig(2)), 4) == 0.105
# shapes
assert len(num_jac(lambda v: [v[0] * v[1], v[2] - v[0]], [1, 2, 3])) == 2 and len(num_jac(lambda v: [v[0] * v[1], v[2] - v[0]], [1, 2, 3])[0]) == 3
# practice: f(x, y) = (x y, x + 2 y) at (3, 4): J = [[4, 3], [1, 2]], det 5
assert mat_close(num_jac(lambda v: [v[0] * v[1], v[0] + 2 * v[1]], [3, 4]), [[4, 3], [1, 2]]) and det2([[4, 3], [1, 2]]) == 5
# 1D flow: y = 2x + 1 halves the density
# disk area via polar: int_0^R int_0^{2pi} r = pi R^2
assert close(2 * math.pi * 3 ** 2 / 2, math.pi * 9)
# quiz: f(x, y) = (e^x, x y) at (0, 3): J = [[1, 0], [3, 0]] ; J of x -> (sin x, x^2) at 0
assert mat_close(num_jac(lambda v: [math.exp(v[0]), v[0] * v[1]], [0, 3]), [[1, 0], [3, 0]])

TRACE_CODE = """x, y = 3, 4
df1_dx = y
df1_dy = x
df2_dx = 1
df2_dy = 2
det = df1_dx * df2_dy - df1_dy * df2_dx"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": dict(ns)})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[5]["vars"]["det"] == 5
TRACE[0]["note"] = "f(x, y) = (xy, x + 2y) at the point (3, 4)."
TRACE[2]["note"] = "Row 1 of J is the gradient of f₁ = xy: [y, x] = [4, 3]."
TRACE[4]["note"] = "Row 2 is the gradient of f₂ = x + 2y: [1, 2]."
TRACE[5]["note"] = "det J = 4·2 − 3·1 = 5: near (3, 4), f stretches small areas 5 times."

CODE_NUM = """import math

def f(v):                                       # R² -> R²
    x, y = v
    return [x ** 2 * y, 5 * x + math.sin(y)]

def numerical_jacobian(f, v, h=1e-5):
    m, n = len(f(v)), len(v)
    J = [[0.0] * n for _ in range(m)]
    for j in range(n):                          # one input at a time -> one COLUMN
        up, down = list(v), list(v)
        up[j] += h
        down[j] -= h
        fu, fd = f(up), f(down)
        for i in range(m):
            J[i][j] = (fu[i] - fd[i]) / (2 * h)
    return J

for point in [[1.0, 0.0], [2.0, 1.0]]:
    J = numerical_jacobian(f, point)
    print(point, [[round(a, 4) for a in row] for row in J])"""

CODE_AREA = """def F(v):                                       # the 'squaring' map
    x, y = v
    return [x * x - y * y, 2 * x * y]

def shoelace(P):                                # area of a polygon from its corners
    return abs(sum(P[i][0] * P[i - 1][1] - P[i - 1][0] * P[i][1] for i in range(len(P)))) / 2

for size in [0.4, 0.1, 0.01]:
    lo_x, lo_y = 1 - size / 2, 0.5 - size / 2  # a square centred on (1, 0.5)
    edge = []
    for t in range(40):                         # walk around the square's edge
        s = size * (t % 10) / 10
        side = t // 10
        edge.append([(lo_x + s, lo_y), (lo_x + size, lo_y + s),
                     (lo_x + size - s, lo_y + size), (lo_x, lo_y + size - s)][side])
    ratio = shoelace([F(p) for p in edge]) / size ** 2
    print(f'square of side {size}: area grows x{ratio:.4f}')
print('det J at (1, 0.5) = 4(x² + y²) =', 4 * (1 + 0.25))"""

OUT_NUM, OUT_AREA = run(CODE_NUM), run(CODE_AREA)
assert "[1.0, 0.0] [[0.0, 1.0], [5.0, 1.0]]" in OUT_NUM
assert "square of side 0.01: area grows x5.0001" in OUT_AREA and OUT_AREA.endswith("= 5.0")
assert "square of side 0.4: area grows x5.1056" in OUT_AREA

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import math

def numerical_jacobian(f, v, h=1e-5):
    # TODO: f maps a list of n numbers to a list of m numbers.
    # Return the m x n matrix (list of rows) with J[i][j] = d f_i / d v_j.
    pass

def det2(J):
    # TODO: determinant of a 2 x 2 matrix
    pass

def area_scale(f, v):
    # TODO: how much f stretches tiny areas near v: |det J|
    pass

def polygon_area(points):
    # TODO: shoelace formula for a polygon given as a list of (x, y) corners
    pass

def sigmoid(z):
    return 1 / (1 + math.exp(-z))

def sigmoid_layer_jacobian(z):
    # TODO: Jacobian of z -> [sigmoid(z_1), ..., sigmoid(z_n)]  (it's diagonal!)
    pass

def transformed_density(p_x, a, b):
    # TODO: if y = a*x + b and x has density p_x, return the density of y as a function
    pass

print(numerical_jacobian(lambda v: [v[0] * v[1], v[0] + 2 * v[1]], [3.0, 4.0]))
'''

M1_TESTS = """import math
def close(A, B):
    return len(A) == len(B) and all(len(r) == len(s) and all(abs(a - b) < 1e-6 for a, b in zip(r, s)) for r, s in zip(A, B))
J = numerical_jacobian(lambda v: [v[0] * v[1], v[0] + 2 * v[1]], [3.0, 4.0])
assert close(J, [[4, 3], [1, 2]])
assert close(numerical_jacobian(lambda v: [v[0] ** 2 * v[1], 5 * v[0] + math.sin(v[1])], [1.0, 0.0]), [[0, 1], [5, 1]])
assert close(numerical_jacobian(lambda v: [2 * v[0] + v[1], 3 * v[1]], [0.7, -2.0]), [[2, 1], [0, 3]]), 'the Jacobian of x -> Ax is A'
J = numerical_jacobian(lambda v: [v[0] * v[1], v[2] - v[0]], [1.0, 2.0, 3.0])
assert len(J) == 2 and len(J[0]) == 3, 'R^3 -> R^2 gives a 2 x 3 Jacobian'
v = [3.0, 4.0]
numerical_jacobian(lambda v: [v[0], v[1]], v)
assert v == [3.0, 4.0], "don't change the caller's point\""""

M2_TESTS = """import math
assert det2([[4, 3], [1, 2]]) == 5 and det2([[0, 1], [5, 1]]) == -5
sq = lambda v: [v[0] ** 2 - v[1] ** 2, 2 * v[0] * v[1]]
assert abs(area_scale(sq, [1.0, 0.5]) - 5) < 1e-6
polar = lambda v: [v[0] * math.cos(v[1]), v[0] * math.sin(v[1])]
for r, t in [(2.0, 0.0), (2.0, 1.1), (0.5, 3.0)]:
    assert abs(area_scale(polar, [r, t]) - r) < 1e-6, 'polar coordinates stretch area by r'
assert abs(area_scale(lambda v: [v[1], v[0]], [1.0, 1.0]) - 1) < 1e-9, 'a swap flips orientation (det -1) but keeps area'
assert polygon_area([(0, 0), (2, 0), (2, 3), (0, 3)]) == 6 and polygon_area([(0, 0), (0, 3), (2, 3), (2, 0)]) == 6
c, s = 1.0, 0.5
sqr = [(c - 0.005, s - 0.005), (c + 0.005, s - 0.005), (c + 0.005, s + 0.005), (c - 0.005, s + 0.005)]
edge = []
for i in range(4):
    a, b = sqr[i], sqr[(i + 1) % 4]
    edge += [(a[0] + (b[0] - a[0]) * t / 10, a[1] + (b[1] - a[1]) * t / 10) for t in range(10)]
ratio = polygon_area([sq(p) for p in edge]) / polygon_area(sqr)
assert abs(ratio - 5) < 1e-3, 'a tiny square really is stretched by |det J|'"""

M3_TESTS = """import math
J = sigmoid_layer_jacobian([0.0, 2.0, -1.0])
assert len(J) == 3 and all(len(r) == 3 for r in J)
assert J[0][0] == 0.25 and abs(J[1][1] - sigmoid(2) * (1 - sigmoid(2))) < 1e-12
assert all(J[i][j] == 0 for i in range(3) for j in range(3) if i != j), 'each output depends only on its own input'
N = numerical_jacobian(lambda z: [sigmoid(t) for t in z], [0.0, 2.0, -1.0])
assert all(abs(J[i][j] - N[i][j]) < 1e-8 for i in range(3) for j in range(3))
p_x = lambda x: math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
p_y = transformed_density(p_x, 2.0, 1.0)
assert abs(p_y(1.0) - p_x(0.0) / 2) < 1e-12, 'stretching by 2 halves the density'
w = 0.001
assert abs(sum(p_y(-15 + i * w) * w for i in range(30000)) - 1) < 1e-6, 'the new density still integrates to 1'
p_neg = transformed_density(p_x, -3.0, 0.0)
assert abs(p_neg(3.0) - p_x(-1.0) / 3) < 1e-12, 'use |a|: densities are never negative'"""

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "vc-jacobians",
    "slug": "05-gradients-of-vector-functions",
    "title": "Gradients of Vector-Valued Functions",
    "glossary": [
        {"term": "vector-valued function", "definition": "A function $f: \\mathbb{R}^n \\to \\mathbb{R}^m$ with several outputs, $f(x) = (f_1(x), \\dots, f_m(x))$. A neural-network layer is one."},
        {"term": "jacobian", "definition": "The $m \\times n$ matrix of all first partial derivatives of $f: \\mathbb{R}^n \\to \\mathbb{R}^m$: $J_{ij} = \\frac{\\partial f_i}{\\partial x_j}$. Row $i$ is the gradient of output $f_i$.", "latex": "J = \\frac{\\partial f}{\\partial x}"},
        {"term": "local linear approximation", "definition": "$f(x + \\delta) \\approx f(x) + J\\,\\delta$: near a point, any smooth map acts like the linear map given by its Jacobian."},
        {"term": "jacobian determinant", "definition": "$\\det J$ for a map $\\mathbb{R}^n \\to \\mathbb{R}^n$: the factor by which it scales small areas (volumes) near a point; its sign says whether orientation flips.", "latex": "|\\det J|"},
        {"term": "change of variables", "definition": "Rewriting an integral or a density in new coordinates, with the factor $|\\det J|$ accounting for stretching: e.g. $dx\\,dy = r\\,dr\\,d\\theta$ in polar coordinates."},
        {"term": "polar coordinates", "definition": "Describing a point by distance $r$ from the origin and angle $\\theta$: $x = r\\cos\\theta$, $y = r\\sin\\theta$. Its Jacobian determinant is $r$."},
        {"term": "normalizing flow", "definition": "A generative model that turns simple noise into data by a chain of invertible maps, tracking the density with $\\log|\\det J|$ terms."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "One Knob, Many Dials",
                 "content": "Meena's new chai machine has two knobs: water temperature $x$ and brewing time $y$. It reports two things about each cup: strength and sweetness-perception. So the machine is a function with **two inputs and two outputs**.\n\nShe wants to know: if I nudge the temperature a little, how do *both* readings move? And if I nudge the time? That's four rates of change, one for every (output, input) pair. Arranged in a grid, they form the **Jacobian matrix**.\n\nEvery layer of a neural network is a machine like this, with hundreds of inputs and outputs. Backpropagation (A4.7) passes gradients through the network by multiplying these grids together."},
                {"id": "u-def", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Jacobian)",
                          "body": "For a **[[vector-valued function]]** $f: \\mathbb{R}^n \\to \\mathbb{R}^m$ with outputs $f_1, \\dots, f_m$, the **[[jacobian]]** is the $m \\times n$ matrix\n\n$$J = \\frac{\\partial f}{\\partial x} = \\begin{bmatrix} \\frac{\\partial f_1}{\\partial x_1} & \\cdots & \\frac{\\partial f_1}{\\partial x_n} \\\\ \\vdots & & \\vdots \\\\ \\frac{\\partial f_m}{\\partial x_1} & \\cdots & \\frac{\\partial f_m}{\\partial x_n} \\end{bmatrix}.$$\n\n**Rows = outputs, columns = inputs.** Row $i$ is the gradient of $f_i$ (a row vector, as in A4.4), and column $j$ says how all outputs respond to input $x_j$. For $m = 1$ the Jacobian *is* the gradient."}},
                {"id": "u-we", "type": "worked-example", "title": "A Jacobian, entry by entry",
                 "data": [
                     {"label": "Function", "content": "$f(x, y) = \\big(x^2y,\\; 5x + \\sin y\\big)$, from $\\mathbb{R}^2$ to $\\mathbb{R}^2$."},
                     {"label": "Row 1: gradient of x²y", "content": "$\\big[2xy \\;\\; x^2\\big]$."},
                     {"label": "Row 2: gradient of 5x + sin y", "content": "$\\big[5 \\;\\; \\cos y\\big]$."},
                     {"label": "At (1, 0)", "content": "$J = \\begin{bmatrix} 0 & 1 \\\\ 5 & 1 \\end{bmatrix}$. Column 1 says: nudging $x$ leaves $f_1$ unchanged (for now) and moves $f_2$ 5 times as much."}],
                 "meta": {"insight": "To build a Jacobian, take the gradient of each output and stack them as rows."}},
                {"id": "u-linear", "type": "callout",
                 "data": {"variant": "key-idea", "label": "The Jacobian is the best local linear map",
                          "body": "A4.2's tangent line said $f(x + h) \\approx f(x) + f'(x)\\,h$. With many inputs and outputs it becomes the **[[local linear approximation]]**\n\n$$f(x + \\delta) \\approx f(x) + J\\,\\delta,$$\n\na matrix times the small step $\\delta$. So zoomed in near a point, every smooth map looks like a linear map (A1.7), with matrix $J$. In particular, for a linear map $f(x) = Ax$ (or affine $Ax + b$) the Jacobian is just $A$, everywhere."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "For $f(x, y) = (3x + 2y,\\; x - y)$, what is $\\det J$?",
                          "format": "numeric", "answer": "-5",
                          "explanation": "$J = \\begin{bmatrix} 3 & 2 \\\\ 1 & -1 \\end{bmatrix}$ (it's linear, so $J$ is its matrix), $\\det J = -3 - 2 = -5$."}},
                {"id": "u-det", "type": "callout",
                 "data": {"variant": "theorem", "label": "The Jacobian determinant scales area",
                          "body": "In A3.1, $|\\det A|$ was how much the linear map $A$ scales areas. Since $f$ looks like $J$ near a point, **$|\\det J|$ is how much $f$ stretches tiny areas there** (volumes in higher dimensions), and the sign of $\\det J$ says whether $f$ flips orientation. Unlike for a linear map, this factor changes from point to point."}},
                {"id": "u-viz", "type": "visualizer", "title": f"The squaring map F(x, y) = (x² − y², 2xy): the square (purple, area 0.16) becomes a curved patch (orange, area {IMG_AREA:.3f}), close to J's parallelogram (dashed, area 0.8)",
                 "data": {"lens": "geometry", "visualizerData": {
                     "range": {"x": [-0.2, 1.7], "y": [-0.1, 1.9]},
                     "polygons": [
                         {"points": [list(p) for p in CORN], "color": PURPLE, "fill": "rgba(123, 40, 125, 0.18)"},
                         {"points": [[round(x, 4), round(y, 4)] for x, y in IMG], "color": ORANGE, "fill": "rgba(224, 122, 95, 0.18)"}],
                     "segments": [{"from": PARA[i], "to": PARA[(i + 1) % 4], "color": DARK, "dashed": True} for i in range(4)],
                     "points": [{"x": 1, "y": 0.5, "label": "(1, 0.5)", "color": PURPLE, "radius": 4},
                                {"x": 0.75, "y": 1.0, "label": "F(1, 0.5)", "color": ORANGE, "radius": 4}]}}},
                {"id": "u-we-sq", "type": "worked-example", "title": "Reading the picture",
                 "data": [
                     {"label": "Jacobian", "content": "$F(x, y) = (x^2 - y^2, 2xy)$ has $J = \\begin{bmatrix} 2x & -2y \\\\ 2y & 2x \\end{bmatrix}$, so $\\det J = 4x^2 + 4y^2$."},
                     {"label": "At (1, 0.5)", "content": "$J = \\begin{bmatrix} 2 & -1 \\\\ 1 & 2 \\end{bmatrix}$, $\\det J = 5$: areas near here grow about 5×."},
                     {"label": "Check", "content": f"The square of side 0.4 (area 0.16) maps to a patch of area {IMG_AREA:.3f}; the linear prediction is $5 \\times 0.16 = 0.8$. Shrink the square and the ratio tends to exactly 5."},
                     {"label": "Elsewhere", "content": "At $(0.5, 0)$ the factor is only 1; at the origin it is 0 (the map squashes everything there)."}],
                 "meta": {"insight": "The bigger the patch, the more the curving matters; for tiny patches the Jacobian is exact."}},
                {"id": "u-polar", "type": "worked-example", "title": "Polar coordinates: where r dr dθ comes from",
                 "data": [
                     {"label": "Map", "content": "$(r, \\theta) \\mapsto (x, y) = (r\\cos\\theta,\\; r\\sin\\theta)$."},
                     {"label": "Jacobian", "content": "$J = \\begin{bmatrix} \\cos\\theta & -r\\sin\\theta \\\\ \\sin\\theta & r\\cos\\theta \\end{bmatrix}$, $\\det J = r\\cos^2\\theta + r\\sin^2\\theta = r$."},
                     {"label": "Meaning", "content": "A small $dr \\times d\\theta$ box becomes a little curved patch of area about $r\\,dr\\,d\\theta$: further out, the same angle sweeps more area."},
                     {"label": "Payoff", "content": "The **[[change of variables]]** $dx\\,dy = r\\,dr\\,d\\theta$ makes round regions easy: a disk's area is $\\int_0^R\\!\\int_0^{2\\pi} r\\,d\\theta\\,dr = \\pi R^2$. The same trick proves $\\int e^{-x^2}dx = \\sqrt\\pi$ for the bell curve of A4.3."}],
                 "meta": {"insight": "[[polar coordinates]] are the classic change of variables."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: Jacobian and determinant",
                 "data": {"steps": [
                     {"content": "$f(x, y) = (xy,\\; x + 2y)$ at $(3, 4)$."},
                     {"content": "Row 1, gradient of $xy$: $[y \\;\\; x] = [4 \\;\\; 3]$. Row 2, gradient of $x + 2y$: $[1 \\;\\; 2]$."},
                     {"blank": True, "prompt": "$\\det J = 4 \\cdot 2 - 3 \\cdot 1 = \\;?$", "format": "numeric", "answer": "5"},
                     {"content": "Near $(3, 4)$, $f$ stretches small areas about 5 times, without flipping (positive)."}],
                     "explanation": "Stack the gradients as rows, then $ad - bc$."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "A layer applies the sigmoid to each of its 3 inputs separately: $(z_1, z_2, z_3) \\mapsto (\\sigma(z_1), \\sigma(z_2), \\sigma(z_3))$. What does its $3 \\times 3$ Jacobian look like?",
                 "data": {"options": ["Full of non-zero numbers", "Diagonal: $\\sigma'(z_i)$ on the diagonal, 0 elsewhere", "The identity matrix", "All entries equal"],
                          "answer": "Diagonal.",
                          "explanation": "Output $i$ depends only on input $i$, so $\\frac{\\partial \\sigma(z_i)}{\\partial z_j} = 0$ for $j \\neq i$. Libraries exploit this: they never build the matrix, they just multiply elementwise by $\\sigma'(z)$."}},
                {"id": "u-ml", "type": "case-study", "title": "Jacobians in machine learning",
                 "content": "**Layers.** A dense layer $z = Wx + b$ has Jacobian $W$ with respect to $x$; an elementwise activation has a diagonal Jacobian. Backprop (A4.7) multiplies these, layer after layer, which is the chain rule for vector functions: $J_{g \\circ f} = J_g\\,J_f$.\n\n**Densities.** If $y = g(x)$ is invertible and $x$ has density $p_x$, then $p_y(y) = p_x(x)\\,/\\,|\\det J_g(x)|$: stretching spreads probability thinner. **[[normalizing flow]]** models generate images this way, keeping a running sum of $\\log|\\det J|$; they're designed so that $\\det J$ is cheap (triangular Jacobians).\n\n**Robustness.** A large Jacobian of a classifier's output with respect to the input pixels means a tiny change to the image can swing the prediction: the idea behind adversarial examples."},
                {"id": "u-counter", "type": "counterexample", "title": "Rows and columns are not interchangeable",
                 "content": "$f(x, y, z) = (xy,\\; z - x)$ goes from $\\mathbb{R}^3$ to $\\mathbb{R}^2$. Its Jacobian is $2 \\times 3$: $\\begin{bmatrix} y & x & 0 \\\\ -1 & 0 & 1 \\end{bmatrix}$. Writing it $3 \\times 2$ would make $J\\,\\delta$ impossible for a step $\\delta \\in \\mathbb{R}^3$.",
                 "meta": {"misconception": "The Jacobian of $f: \\mathbb{R}^n \\to \\mathbb{R}^m$ is $n \\times m$.",
                          "correction": "It is $m \\times n$ (outputs × inputs), so that $J\\delta$ takes an input-sized step to an output-sized change. Some books and libraries use the transposed (denominator) layout, A4.6, so always check the shape."}},
                {"id": "u-pitfall", "type": "pitfall",
                 "meta": {"misconception": "$\\det J$ only makes sense for linear maps.",
                          "correction": "For a nonlinear map the determinant is taken of the Jacobian *at each point*, and describes the local stretching there; it varies from point to point (for the squaring map, $4(x^2 + y^2)$). It is only defined when $m = n$ (square Jacobian)."}},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "For $f: \\mathbb{R}^n \\to \\mathbb{R}^m$ the Jacobian $J_{ij} = \\frac{\\partial f_i}{\\partial x_j}$ is $m \\times n$: rows are output gradients.",
                     "Near a point $f(x + \\delta) \\approx f(x) + J\\delta$; the Jacobian of $Ax + b$ is $A$.",
                     "$|\\det J|$ is the local area/volume scaling (sign = orientation); it varies from point to point.",
                     "Polar coordinates: $\\det J = r$, so $dx\\,dy = r\\,dr\\,d\\theta$.",
                     "Elementwise activations have diagonal Jacobians; densities transform with $1/|\\det J|$.",
                     "Chain rule for vector functions: Jacobians multiply (A4.7)."],
                     "formulas": ["J = \\left[\\frac{\\partial f_i}{\\partial x_j}\\right] \\in \\mathbb{R}^{m \\times n}",
                                  "f(x + \\delta) \\approx f(x) + J\\,\\delta",
                                  "p_y(y) = \\frac{p_x(x)}{|\\det J_g(x)|}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "A 2 × 2 Jacobian and its determinant",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 5, "variable": "det", "answer": "5"}]}},
                {"id": "r-code-num", "type": "runnable-code", "title": "A numerical Jacobian, one column per input",
                 "data": {"code": CODE_NUM, "editable": True, "packages": [], "expectedOutput": OUT_NUM}},
                {"id": "r-code-area", "type": "runnable-code", "title": "Watch |det J| appear as squares shrink",
                 "data": {"code": CODE_AREA, "editable": True, "packages": [], "expectedOutput": OUT_AREA}},
                {"id": "r-viz-mt", "type": "visualizer", "title": "Jacobians at different points act as different linear maps",
                 "data": {"lens": "matrix-transform", "visualizerData": {
                     "matrix": [[2, -1], [1, 2]], "editable": True, "animate": True,
                     "show": ["grid", "basis", "unit-square", "determinant"],
                     "presets": [{"label": "Squaring map at (1, 0.5): det 5", "matrix": [[2, -1], [1, 2]]},
                                 {"label": "Squaring map at (0.5, 0): det 1", "matrix": [[1, 0], [0, 1]]},
                                 {"label": "Polar at r = 2, θ = 0: det 2", "matrix": [[1, 0], [0, 2]]},
                                 {"label": "(x²y, 5x + sin y) at (1, 0): det −5", "matrix": [[0, 1], [5, 1]]}]}}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["Let $f(x, y, z) = (xy,\\; z - x)$, from $\\mathbb{R}^3$ to $\\mathbb{R}^2$.",
                                    "The gradient of $f_1 = xy$ is $[y \\;\\; x \\;\\; 0]$; of $f_2 = z - x$ it is $[-1 \\;\\; 0 \\;\\; 1]$.",
                                    "Stacking them as columns gives the $3 \\times 2$ Jacobian $\\begin{bmatrix} y & -1 \\\\ x & 0 \\\\ 0 & 1 \\end{bmatrix}$.",
                                    "So a small step $\\delta \\in \\mathbb{R}^3$ changes $f$ by about $J\\delta$."],
                          "errorLine": 2,
                          "explanation": "Output gradients are stacked as **rows**: $J$ is $2 \\times 3$. The $3 \\times 2$ version can't multiply a step in $\\mathbb{R}^3$."}},
                {"id": "r-matching", "type": "matching", "title": "Match the map to its Jacobian",
                 "data": {"left": ["$x \\mapsto Ax + b$", "$(r, \\theta) \\mapsto (r\\cos\\theta, r\\sin\\theta)$", "$z \\mapsto \\sigma(z)$ elementwise", "$f: \\mathbb{R}^n \\to \\mathbb{R}$", "$(x, y) \\mapsto (xy, x + 2y)$"],
                          "right": ["$A$", "determinant $r$", "diagonal, entries $\\sigma'(z_i)$", "a $1 \\times n$ row: the gradient", "$\\begin{bmatrix} y & x \\\\ 1 & 2 \\end{bmatrix}$"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Five Jacobians worth recognising on sight."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Shape of the Jacobian of $f: \\mathbb{R}^n \\to \\mathbb{R}^m$", "back": "$m \\times n$ (outputs × inputs)."},
                     {"front": "$J_{ij}$", "back": "$\\frac{\\partial f_i}{\\partial x_j}$."},
                     {"front": "Jacobian of $Ax + b$", "back": "$A$."},
                     {"front": "Meaning of $|\\det J|$", "back": "Local area/volume scaling factor."},
                     {"front": "Polar $\\det J$", "back": "$r$, so $dx\\,dy = r\\,dr\\,d\\theta$."},
                     {"front": "Jacobian of an elementwise activation", "back": "Diagonal."},
                     {"front": "Density after an invertible map", "back": "$p_y = p_x / |\\det J|$."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain what the Jacobian of a map is and what its determinant tells you, using the squaring map or polar coordinates as your example.",
                          "minChars": 80,
                          "modelAnswer": "The Jacobian is the matrix of partial derivatives of every output with respect to every input; near a point it is the linear map that best approximates the function. Its determinant tells how much the map stretches small areas there: for polar coordinates det J = r, so a tiny dr × dθ box becomes a patch of area r dr dθ, bigger further from the origin.",
                          "rubric": ["Matrix of partials, rows = outputs, columns = inputs", "Best local linear approximation f(x + δ) ≈ f(x) + Jδ", "|det J| = local area scaling, with an example"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Find the Jacobian of $f(x, y) = (e^x,\\; xy)$ at $(0, 3)$ and its determinant.",
                 "solution": "$J = \\begin{bmatrix} e^x & 0 \\\\ y & x \\end{bmatrix} = \\begin{bmatrix} 1 & 0 \\\\ 3 & 0 \\end{bmatrix}$, $\\det J = 0$: at this point the map squashes areas flat."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "A layer maps $\\mathbb{R}^{784}$ (pixels) to $\\mathbb{R}^{128}$. What is the shape of its Jacobian, and why can't you take its determinant?",
                 "solution": "$128 \\times 784$. Determinants are only defined for square matrices: the map changes dimension, so there's no 'area scaling' in the same space."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "$x$ is standard normal and $y = 2x + 1$. What is the density of $y$ at $y = 1$, in terms of $p_x$?",
                 "solution": "$x = (y - 1)/2 = 0$ and $|\\det J| = 2$, so $p_y(1) = p_x(0)/2 \\approx 0.3989/2 \\approx 0.1995$: stretching by 2 spreads the probability over twice the width, halving the height."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "$f: \\mathbb{R}^4 \\to \\mathbb{R}^3$. How many entries does its Jacobian have?",
                     "answer": "12", "hint": "$m \\times n$."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "For $f(x, y) = (2x + y,\\; 3y)$, what is $\\det J$?",
                     "answer": "6", "hint": "$J = \\begin{bmatrix} 2 & 1 \\\\ 0 & 3 \\end{bmatrix}$."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "For the squaring map $F(x, y) = (x^2 - y^2, 2xy)$, what is $\\det J$ at $(1, 0.5)$?",
                     "answer": "5", "hint": "$4(x^2 + y^2)$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "In polar coordinates, by what factor is a tiny $dr \\times d\\theta$ box stretched at $r = 3$?",
                     "answer": "3", "hint": "$\\det J = r$."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "For $f(x, y) = (x^2y,\\; 5x + \\sin y)$, what is the entry $\\frac{\\partial f_2}{\\partial x}$ of $J$ at $(1, 0)$?",
                     "answer": "5", "hint": "Row 2, column 1."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `numerical_jacobian(f, v, h=1e-5)` returning the $m \\times n$ Jacobian as a list of rows.",
                     "initialCode": "def numerical_jacobian(f, v, h=1e-5):\n    # TODO\n    pass\n\nJ = numerical_jacobian(lambda v: [v[0] * v[1], v[0] + 2 * v[1]], [3.0, 4.0])\nprint([[round(a, 6) for a in row] for row in J])",
                     "solution": "def numerical_jacobian(f, v, h=1e-5):\n    m, n = len(f(v)), len(v)\n    J = [[0.0] * n for _ in range(m)]\n    for j in range(n):\n        up, down = list(v), list(v)\n        up[j] += h\n        down[j] -= h\n        fu, fd = f(up), f(down)\n        for i in range(m):\n            J[i][j] = (fu[i] - fd[i]) / (2 * h)\n    return J\n\nJ = numerical_jacobian(lambda v: [v[0] * v[1], v[0] + 2 * v[1]], [3.0, 4.0])\nprint([[round(a, 6) for a in row] for row in J])",
                     "expected": "[[4.0, 3.0], [1.0, 2.0]]",
                     "tests": "J = numerical_jacobian(lambda v: [v[0] * v[1], v[2] - v[0]], [1.0, 2.0, 3.0])\nassert len(J) == 2 and len(J[0]) == 3, 'outputs x inputs'\nassert abs(J[0][0] - 2) < 1e-7 and abs(J[0][1] - 1) < 1e-7 and abs(J[1][0] + 1) < 1e-7 and abs(J[1][2] - 1) < 1e-7",
                     "hints": ["Nudging input $j$ gives column $j$.", "Build `J` as `m` rows of `n` zeros, then fill `J[i][j]`."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `sigmoid_layer_jacobian(z)`, the diagonal Jacobian of the elementwise sigmoid, as a list of rows.",
                     "initialCode": "import math\n\ndef sigmoid(t):\n    return 1 / (1 + math.exp(-t))\n\ndef sigmoid_layer_jacobian(z):\n    # TODO\n    pass\n\nprint(sigmoid_layer_jacobian([0.0, 0.0]))",
                     "solution": "import math\n\ndef sigmoid(t):\n    return 1 / (1 + math.exp(-t))\n\ndef sigmoid_layer_jacobian(z):\n    n = len(z)\n    J = [[0.0] * n for _ in range(n)]\n    for i in range(n):\n        s = sigmoid(z[i])\n        J[i][i] = s * (1 - s)\n    return J\n\nprint(sigmoid_layer_jacobian([0.0, 0.0]))",
                     "expected": "[[0.25, 0.0], [0.0, 0.25]]",
                     "tests": "J = sigmoid_layer_jacobian([0.0, 2.0, -1.0])\nassert len(J) == 3 and J[0][0] == 0.25 and J[0][1] == 0 and J[2][0] == 0\nassert abs(J[1][1] - sigmoid(2) * (1 - sigmoid(2))) < 1e-12",
                     "hints": ["Start from an $n \\times n$ matrix of zeros.", "Only the diagonal gets $\\sigma(z_i)(1 - \\sigma(z_i))$."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "What does row $i$ of the Jacobian contain?",
                     "options": ["The gradient of output $f_i$", "The values of input $x_i$", "How output $i$ responds to input $i$ only", "The second derivatives"], "correctAnswer": 0,
                     "explanation": "Row $i$ = all partials of $f_i$; column $j$ = all outputs' responses to $x_j$."},
                    {"id": "pcon-2", "question": "Why is the Jacobian of a dense layer $Wx + b$ (w.r.t. $x$) equal to $W$?",
                     "options": ["Because $b$ is zero", "Because an affine map is already linear-plus-constant, so its best linear approximation is itself", "Because $W$ is square", "It isn't; it's $W^\\top$"], "correctAnswer": 1,
                     "explanation": "$\\frac{\\partial}{\\partial x_j}\\sum_k W_{ik}x_k = W_{ij}$."},
                    {"id": "pcon-3", "question": "A map has $\\det J = 0$ at a point. What happens to small areas there?",
                     "options": ["They're unchanged", "They're squashed flat (to zero area)", "They double", "They're rotated"], "correctAnswer": 1,
                     "explanation": "Locally the map collapses a dimension, like a singular matrix (A3.1)."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? (Select all.)",
             "options": ["The Jacobian of $f: \\mathbb{R}^n \\to \\mathbb{R}^m$ is $m \\times n$", "For $m = 1$ the Jacobian is the gradient", "$|\\det J|$ is the local area scaling factor", "The Jacobian of a nonlinear map is the same at every point", "An elementwise activation has a diagonal Jacobian"],
             "correctAnswer": [0, 1, 2, 4],
             "explanation": "A nonlinear map's Jacobian changes from point to point."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "For $f(x, y) = (xy,\\; x + 2y)$, what is $\\det J$ at $(3, 4)$?",
             "correctAnswer": "5",
             "explanation": "$J = \\begin{bmatrix} 4 & 3 \\\\ 1 & 2 \\end{bmatrix}$, $8 - 3 = 5$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "The Jacobian of $f: \\mathbb{R}^3 \\to \\mathbb{R}^2$ is a $3 \\times 2$ matrix.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: $2 \\times 3$, outputs × inputs."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "Polar coordinates $(r, \\theta) \\mapsto (r\\cos\\theta, r\\sin\\theta)$: what is $\\det J$ at $r = 2$, $\\theta = 1.1$?",
             "correctAnswer": "2",
             "explanation": "$\\det J = r$, whatever the angle."},
            {"id": "q5", "type": "mcq", "dimension": "Theory",
             "question": "What is the Jacobian of $x \\mapsto Ax + b$?",
             "options": ["$b$", "$A$", "$A^\\top$", "$Ax$"], "correctAnswer": 1,
             "explanation": "An affine map's best linear approximation is its own matrix."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "$f: \\mathbb{R}^4 \\to \\mathbb{R}^3$. How many entries does its Jacobian have?",
             "correctAnswer": "12",
             "explanation": "$3 \\times 4$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This numerical Jacobian of $f: \\mathbb{R}^3 \\to \\mathbb{R}^2$ comes out $3 \\times 2$. What's wrong?",
             "code": "def numerical_jacobian(f, v, h=1e-5):\n    J = []\n    for j in range(len(v)):\n        up, down = list(v), list(v)\n        up[j] += h\n        down[j] -= h\n        J.append([(a - b) / (2 * h) for a, b in zip(f(up), f(down))])\n    return J",
             "options": ["Each nudge of input $j$ gives a *column*, but the code appends it as a row; transpose the result", "It should nudge outputs, not inputs", "The step `h` is too small", "`zip` drops one output"], "correctAnswer": 0,
             "explanation": "Input $j$'s effect on all outputs is column $j$ of $J$."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "A normalizing-flow layer has $|\\det J| = 4$ at a point. What happens to the probability density there?",
             "options": ["It is divided by 4: the probability is spread over a 4× larger area", "It is multiplied by 4", "It doesn't change", "It becomes negative"], "correctAnswer": 0,
             "explanation": "$p_y = p_x / |\\det J|$: total probability is conserved, so stretching thins it out."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps to find how much $f: \\mathbb{R}^2 \\to \\mathbb{R}^2$ stretches area near a point.",
             "items": ["Take the absolute value of the determinant", "Compute the gradient of each output", "Evaluate the Jacobian at the point", "Stack the gradients as the rows of $J$"],
             "correctAnswer": [1, 3, 2, 0],
             "explanation": "Gradients, stack, evaluate, $|\\det|$."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"What's a Jacobian, and where does it show up in deep learning?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["The matrix of partials $\\partial f_i / \\partial x_j$ of a vector-valued function ($m \\times n$), its best local linear approximation",
                               "Backprop multiplies layer Jacobians (dense layer: $W$; elementwise activation: diagonal) by the chain rule",
                               "Its determinant measures volume change: used in change of variables / normalizing flows ($p_y = p_x/|\\det J|$)"],
             "explanation": "Definition, backprop, determinant."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Jacobians in code.**\n\n1. `numerical_jacobian(f, v)`: the $m \\times n$ matrix for a function from a list of $n$ numbers to a list of $m$ numbers.\n2. `det2(J)`, `area_scale(f, v)` $= |\\det J|$, and `polygon_area(points)` (shoelace). The tests check that a tiny square near $(1, 0.5)$ really is stretched 5× by the squaring map, and that polar coordinates stretch by $r$.\n3. ML: `sigmoid_layer_jacobian(z)` (diagonal) and `transformed_density(p_x, a, b)`, the density of $y = ax + b$. Mind the $|a|$.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Numerical Jacobian", "description": "Partials of every output w.r.t. every input.", "tests": M1_TESTS},
                {"id": "m2", "title": "Area scaling", "description": "|det J| matches how areas actually stretch.", "tests": M2_TESTS},
                {"id": "m3", "title": "Layers and densities", "description": "A diagonal activation Jacobian and a change of variables for densities.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(chapter, f, indent=2, ensure_ascii=False)
    f.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
