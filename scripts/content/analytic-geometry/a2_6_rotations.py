"""
Generates A2.6 "Rotations" (MML ch. 3.9, plus 3.7 in brief, written in our own words).

Run from the repo root:
    python3 scripts/content/analytic-geometry/a2_6_rotations.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "analytic-geometry", "chapters", "06-rotations.json")

PURPLE, DARK, ORANGE, BLUE = "#7B287D", "#330C2F", "#E07A5F", "#3D8BFD"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def R(deg):
    t = math.radians(deg)
    return np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])


def Rz(deg):
    t = math.radians(deg)
    return np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])


def Rx(deg):
    t = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])


def is_rotation(M):
    M = np.asarray(M, float)
    return np.allclose(M.T @ M, np.eye(len(M))) and np.isclose(np.linalg.det(M), 1)


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
assert np.allclose(R(90), [[0, -1], [1, 0]]) and np.allclose(R(180), -np.eye(2)) and np.allclose(R(-90), [[0, 1], [-1, 0]])
assert np.allclose(R(90) @ [2, 1], [-1, 2])                                       # worked example, pm-1
C, S = 0.8, 0.6                                                                   # a 3-4-5 angle (~36.87 deg)
R345 = np.array([[C, -S], [S, C]])
assert is_rotation(R345) and np.allclose(R345 @ [5, 0], [4, 3]) and np.allclose(R345 @ [0, 5], [-3, 4])
assert np.allclose(R(25) @ R(35), R(60)) and np.allclose(R(40) @ R(-70), R(-30))
assert np.allclose(np.linalg.inv(R(33)), R(-33)) and np.allclose(R(33).T, R(-33))
# Quiz: which are rotations
QM = [[[0, -1], [1, 0]], [[1, 0], [0, -1]], [[-1, 0], [0, -1]], [[0.8, -0.6], [0.6, 0.8]], [[2, 0], [0, 2]]]
assert [is_rotation(m) for m in QM] == [True, False, True, True, False]
# 3D
assert np.allclose(Rz(90) @ [1, 0, 5], [0, 1, 5])
assert not np.allclose(Rx(90) @ Rz(90), Rz(90) @ Rx(90))
assert np.allclose(Rx(90) @ Rz(90) @ [1, 0, 0], [0, 0, 1]) and np.allclose(Rz(90) @ Rx(90) @ [1, 0, 0], [0, 1, 0])
# Distances preserved
P1, P2 = np.array([1, 2.0]), np.array([4, 6.0])
assert np.isclose(np.linalg.norm(P1 - P2), 5) and np.isclose(np.linalg.norm(R(73) @ P1 - R(73) @ P2), 5)
# RoPE: dot product after rotating by positions m, n depends only on m - n
q, k = np.array([1.0, 2.0]), np.array([3.0, 1.0])
step = 10
d1 = (R(3 * step) @ q) @ (R(1 * step) @ k)
d2 = (R(7 * step) @ q) @ (R(5 * step) @ k)
assert np.isclose(d1, d2) and np.isclose(d1, q @ R(-2 * step) @ k * 0 + (R(2 * step) @ q) @ k)
assert np.isclose((R(37) @ q) @ (R(37) @ k), q @ k)
# Inner product of functions: sin and cos orthogonal on [-pi, pi]
xs = np.linspace(-math.pi, math.pi, 200001)
assert abs(np.trapezoid(np.sin(xs) * np.cos(xs), xs)) < 1e-9
assert abs(np.trapezoid(np.sin(xs) * np.sin(2 * xs), xs)) < 1e-9
assert abs(np.trapezoid(np.sin(xs) ** 2, xs) - math.pi) < 1e-6
# Angle from a matrix
assert np.isclose(math.degrees(math.atan2(0.6, 0.8)), 36.8699, atol=1e-4)

# Code trace
TRACE_CODE = """x, y = 2, 1
c, s = 0, 1
x_new = c*x - s*y
y_new = s*x + c*y"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": dict(ns)})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[2]["vars"]["x_new"] == -1 and TRACE[3]["vars"]["y_new"] == 2
TRACE[1]["note"] = "cos 90° = 0 and sin 90° = 1, written exactly to avoid rounding."
TRACE[2]["note"] = "First row of R: (cos, −sin) · (x, y)."
TRACE[3]["note"] = "Second row: (sin, cos) · (x, y). So (2, 1) → (−1, 2)."

CODE_CLOUD = """import numpy as np

def rotation(deg):
    t = np.radians(deg)                       # NumPy's cos/sin use radians
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])

rng = np.random.default_rng(0)
cloud = rng.normal(size=(50, 2))              # 50 points, one per row
turned = cloud @ rotation(40).T               # rows: multiply by R^T

def pairwise(P):
    return np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)

print('all distances unchanged:', np.allclose(pairwise(cloud), pairwise(turned)))
print('det:', round(np.linalg.det(rotation(40)), 10))
print('R(25) R(35) == R(60):', np.allclose(rotation(25) @ rotation(35), rotation(60)))
print('inverse == transpose:', np.allclose(np.linalg.inv(rotation(40)), rotation(40).T))"""

CODE_3D = """import numpy as np

def Rx(deg):
    t = np.radians(deg); c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

def Rz(deg):
    t = np.radians(deg); c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

e1 = np.array([1, 0, 0])
print('first Rz(90), then Rx(90):', np.round(Rx(90) @ Rz(90) @ e1, 6).tolist())
print('first Rx(90), then Rz(90):', np.round(Rz(90) @ Rx(90) @ e1, 6).tolist())
print('Rz(90) keeps the z-axis:', np.round(Rz(90) @ np.array([1, 0, 5]), 6).tolist())"""

OUT_CLOUD, OUT_3D = run(CODE_CLOUD), run(CODE_3D)
assert "all distances unchanged: True" in OUT_CLOUD and "det: 1.0" in OUT_CLOUD
assert "first Rz(90), then Rx(90): [0.0, 0.0, 1.0]" in OUT_3D and "first Rx(90), then Rz(90): [0.0, 1.0, 0.0]" in OUT_3D

# ---------------------------------------------------------------------------
# Apply: straighten a tilted photo of Meena's menu board
# ---------------------------------------------------------------------------
MENU = np.array([[0, 0], [4, 0], [4, 3], [0, 3], [1, 1], [3, 1], [2, 2.5]], dtype=float)


def ref_rotate(points, deg, center=None):
    P = np.asarray(points, float)
    c = np.zeros(2) if center is None else np.asarray(center, float)
    return (P - c) @ R(deg).T + c


def ref_estimate(src, dst):
    a = src - src.mean(axis=0)
    b = dst - dst.mean(axis=0)
    cross = np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    dot = np.sum(a * b)
    return math.degrees(math.atan2(cross, dot))


photo = ref_rotate(MENU, 12, center=MENU.mean(axis=0)) + np.array([5, -2]) + np.random.default_rng(3).normal(0, 0.01, MENU.shape)
est = ref_estimate(MENU, photo)
assert abs(est - 12) < 0.5, est

APPLY_STARTER = '''import numpy as np

MENU = np.array([[0, 0], [4, 0], [4, 3], [0, 3], [1, 1], [3, 1], [2, 2.5]], dtype=float)  # corners and dishes

def rotation_2d(deg):
    # TODO: anticlockwise rotation by deg DEGREES
    pass

def rotate(points, deg, center=None):
    # TODO: rotate each row of points by deg about center (default: the origin)
    pass

def pairwise_distances(points):
    # TODO: matrix D with D[i, j] = distance between point i and point j
    pass

def rotation_3d(axis, deg):
    # TODO: rotation about the 'x', 'y' or 'z' axis by deg degrees (anticlockwise looking down the axis)
    pass

def estimate_rotation(src, dst):
    # TODO: the angle (degrees) that best rotates src onto dst after centring both:
    # atan2( sum of (a_x b_y - a_y b_x), sum of (a . b) ) for centred points a, b
    pass

def straighten(photo, reference):
    # TODO: rotate photo back by the estimated angle, about the photo's centroid
    pass

print(rotate(MENU, 90)[:2])
'''

M1_TESTS = """import numpy as np
assert np.allclose(rotation_2d(90), [[0, -1], [1, 0]]), 'degrees, not radians'
assert np.allclose(rotation_2d(180), -np.eye(2))
assert np.allclose(rotate(np.array([[2.0, 1]]), 90), [[-1, 2]])
assert np.allclose(rotate(np.array([[5.0, 0], [0, 5]]), np.degrees(np.arctan2(0.6, 0.8))), [[4, 3], [-3, 4]])
c = MENU.mean(axis=0)
assert np.allclose(rotate(MENU, 90, center=c).mean(axis=0), c), 'rotating about the centre keeps the centre fixed'
assert np.allclose(rotate(rotate(MENU, 30), -30), MENU)"""

M2_TESTS = """import numpy as np
D = pairwise_distances(np.array([[1.0, 2], [4, 6], [1, 2]]))
assert D.shape == (3, 3) and np.isclose(D[0, 1], 5) and np.isclose(D[0, 2], 0) and np.allclose(D, D.T)
assert np.allclose(pairwise_distances(MENU), pairwise_distances(rotate(MENU, 73, center=[1, 1]))), 'rotations preserve every distance'
for ax in 'xyz':
    M = rotation_3d(ax, 37)
    assert np.allclose(M.T @ M, np.eye(3)) and np.isclose(np.linalg.det(M), 1), 'a rotation is orthogonal with det +1'
assert np.allclose(rotation_3d('z', 90) @ np.array([1, 0, 5]), [0, 1, 5]), 'rotating about z keeps z'
assert np.allclose(rotation_3d('x', 90) @ np.array([0, 1, 0]), [0, 0, 1])
assert np.allclose(rotation_3d('y', 90) @ np.array([0, 0, 1]), [1, 0, 0])
assert not np.allclose(rotation_3d('x', 90) @ rotation_3d('z', 90), rotation_3d('z', 90) @ rotation_3d('x', 90)), '3D rotations do not commute'"""

M3_TESTS = """import numpy as np
c = MENU.mean(axis=0)
exact = rotate(MENU, 12, center=c)
assert np.isclose(estimate_rotation(MENU, exact), 12), 'recover the exact angle'
assert np.isclose(estimate_rotation(MENU, rotate(MENU, -100, center=[3, -1])), -100)
rng = np.random.default_rng(3)
photo = rotate(MENU, 12, center=c) + np.array([5, -2]) + rng.normal(0, 0.01, MENU.shape)
assert abs(estimate_rotation(MENU, photo) - 12) < 0.5, 'robust to a shift and a little noise'
fixed = straighten(photo, MENU)
fixed_c = fixed - fixed.mean(axis=0); menu_c = MENU - c
assert np.allclose(fixed_c, menu_c, atol=0.05), 'after straightening, the shape lines up with the menu again'"""

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
R90L = [[0, -1], [1, 0]]
chapter = {
    "id": "ag-rotations",
    "slug": "06-rotations",
    "title": "Rotations",
    "glossary": [
        {"term": "rotation", "definition": "A linear map that preserves lengths and angles **and** orientation: an orthogonal matrix with determinant $+1$."},
        {"term": "rotation matrix", "definition": "In 2D, $R(\\theta) = \\begin{bmatrix} \\cos\\theta & -\\sin\\theta \\\\ \\sin\\theta & \\cos\\theta \\end{bmatrix}$ rotates anticlockwise by $\\theta$.", "latex": "R(\\theta)"},
        {"term": "special orthogonal group", "definition": "$SO(n)$: all $n \\times n$ rotation matrices (orthogonal, determinant $+1$). Products and inverses of rotations are rotations.", "latex": "SO(n)"},
        {"term": "Givens rotation", "definition": "A rotation of $\\mathbb{R}^n$ that turns only the plane of two coordinates $i, j$ and leaves all others fixed. Every rotation is a product of Givens rotations."},
        {"term": "rotary position embedding", "definition": "RoPE: a way to tell attention where tokens are by rotating each pair of query/key coordinates by an angle proportional to the token's position. The attention score then depends only on the relative position."},
        {"term": "orientation", "definition": "Handedness. Rotations keep it (anticlockwise stays anticlockwise, $\\det = +1$); reflections flip it ($\\det = -1$)."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Straightening the Menu Photo",
                 "content": "Meena photographs her menu board for the stall's online page, but the phone was tilted and the board comes out crooked by about 12°. Her editing app has a \"straighten\" slider. Every point of the picture moves, yet the board keeps its shape: no letter gets stretched, no corner changes its angle, and the text still reads left to right (it isn't mirrored).\n\nThat combination (lengths kept, angles kept, handedness kept) is exactly what a **rotation** is. You've met rotation matrices already; this chapter collects their properties, goes to 3D, and ends with a trick inside every modern language model."},
                {"id": "u-def", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Rotation)",
                          "body": "A **[[rotation]]** is a linear map that preserves lengths and angles (so it is an orthogonal matrix, A2.4) and also preserves **[[orientation]]**: $\\det R = +1$. Orthogonal matrices with $\\det = -1$ are reflections or a rotation combined with a reflection. All $n \\times n$ rotations form the **[[special orthogonal group]]** $SO(n)$."}},
                {"id": "u-derive", "type": "worked-example", "title": "Building the 2D rotation matrix from two arrows",
                 "data": [
                     {"label": "Where e₁ goes", "content": "Turning $\\mathbf{e}_1 = (1, 0)$ anticlockwise by $\\theta$ lands on the unit circle at $(\\cos\\theta, \\sin\\theta)$."},
                     {"label": "Where e₂ goes", "content": "$\\mathbf{e}_2 = (0, 1)$ starts 90° ahead, so it lands at $(\\cos(\\theta + 90°), \\sin(\\theta + 90°)) = (-\\sin\\theta, \\cos\\theta)$."},
                     {"label": "Columns = images (A1.7)", "content": "$$R(\\theta) = \\begin{bmatrix} \\cos\\theta & -\\sin\\theta \\\\ \\sin\\theta & \\cos\\theta \\end{bmatrix}.$$"},
                     {"label": "Check", "content": "$R(90°) = \\begin{bmatrix} 0 & -1 \\\\ 1 & 0 \\end{bmatrix}$ sends $(2, 1)$ to $(-1, 2)$. The columns are orthonormal and $\\det R(\\theta) = \\cos^2\\theta + \\sin^2\\theta = 1$ ✓"}],
                 "meta": {"insight": "No formula to memorise: picture where the two unit arrows go."}},
                {"id": "u-viz", "type": "visualizer", "title": "Rotations turn the unit square without stretching it (determinant 1)",
                 "data": {"lens": "matrix-transform", "visualizerData": {
                     "matrix": R90L, "editable": True, "animate": True,
                     "show": ["grid", "basis", "unit-square", "determinant"],
                     "presets": [
                         {"label": "Rotate 30°", "matrix": np.round(R(30), 4).tolist()},
                         {"label": "Rotate 45°", "matrix": np.round(R(45), 4).tolist()},
                         {"label": "Rotate 90°", "matrix": R90L},
                         {"label": "Rotate 180°", "matrix": [[-1, 0], [0, -1]]},
                         {"label": "Reflect (det −1)", "matrix": [[1, 0], [0, -1]]}]}}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: a 3-4-5 rotation",
                 "data": {"steps": [
                     {"content": "Some angle $\\theta$ (about 36.87°) has $\\cos\\theta = 0.8$ and $\\sin\\theta = 0.6$. Rotate $\\mathbf{x} = (5, 0)$ by $\\theta$."},
                     {"content": "$R\\mathbf{x} = (0.8 \\cdot 5 - 0.6 \\cdot 0,\\; 0.6 \\cdot 5 + 0.8 \\cdot 0)$. First entry: $4$."},
                     {"blank": True, "prompt": "Second entry: $0.6 \\cdot 5 = \\;?$", "format": "numeric", "answer": "3"},
                     {"content": "$(4, 3)$ still has length $\\sqrt{16 + 9} = 5$ ✓"}],
                     "explanation": "$0.6 \\times 5 = 3$."}},
                {"id": "u-props", "type": "callout",
                 "data": {"variant": "theorem", "label": "Theorem (Properties of 2D rotations)",
                          "body": "1. **Lengths, distances and angles are preserved**, because $R$ is orthogonal.\n2. **Angles add:** $R(\\alpha)R(\\beta) = R(\\alpha + \\beta)$. So in 2D, rotations **commute**.\n3. **Undoing is rotating back:** $R(\\theta)^{-1} = R(-\\theta) = R(\\theta)^\\top$.\n4. $\\det R(\\theta) = 1$; a rotation has no real eigenvectors unless $\\theta$ is a multiple of 180°: it moves every direction.",
                          "proof": "Multiply out $R(\\alpha)R(\\beta)$: the top-left entry is $\\cos\\alpha\\cos\\beta - \\sin\\alpha\\sin\\beta = \\cos(\\alpha + \\beta)$, and the other entries follow the same angle-addition formulas. Property 3 then follows from $R(\\theta)R(-\\theta) = R(0) = I$, and $\\cos(-\\theta) = \\cos\\theta$, $\\sin(-\\theta) = -\\sin\\theta$ make $R(-\\theta) = R(\\theta)^\\top$."}},
                {"id": "u-qc-180", "type": "quick-check",
                 "data": {"question": "Write the matrix that rotates by 180°.",
                          "format": "matrix", "rows": 2, "cols": 2, "answer": [[-1, 0], [0, -1]],
                          "explanation": "$\\cos 180° = -1$, $\\sin 180° = 0$: it's $-I$, sending every $\\mathbf{x}$ to $-\\mathbf{x}$. It's also $R(90°)R(90°)$."}},
                {"id": "u-counter", "type": "counterexample", "title": "An orthogonal matrix that isn't a rotation",
                 "content": "$F = \\begin{bmatrix} 1 & 0 \\\\ 0 & -1 \\end{bmatrix}$ is orthogonal ($F^\\top F = I$) and keeps every length, but $\\det F = -1$: it mirrors the plane in the $x$-axis, so text in a picture would come out back to front.",
                 "meta": {"misconception": "Every orthogonal matrix is a rotation.",
                          "correction": "Orthogonal matrices are rotations ($\\det = +1$) **or** reflections and rotation-plus-reflections ($\\det = -1$). Check the determinant."}},
                {"id": "u-compare", "type": "comparison",
                 "data": {"headers": ["Map", "Keeps lengths?", "Keeps orientation?", "$\\det$"],
                          "items": [
                              ["Rotation", "Yes", "Yes", "$+1$"],
                              ["Reflection", "Yes", "No (mirrors)", "$-1$"],
                              ["Scaling by $k$", "No (unless $|k| = 1$)", "Yes if $k > 0$", "$k^2$ in 2D"],
                              ["Shear", "No", "Yes", "$+1$ (area kept, shape not)"]]}},
                {"id": "u-3d", "type": "text",
                 "content": "**Rotations in 3D.** The simplest ones turn about a coordinate axis, leaving that axis fixed and rotating the plane of the other two:\n\n$$R_x(\\theta) = \\begin{bmatrix} 1 & 0 & 0 \\\\ 0 & \\cos\\theta & -\\sin\\theta \\\\ 0 & \\sin\\theta & \\cos\\theta \\end{bmatrix}, \\quad R_y(\\theta) = \\begin{bmatrix} \\cos\\theta & 0 & \\sin\\theta \\\\ 0 & 1 & 0 \\\\ -\\sin\\theta & 0 & \\cos\\theta \\end{bmatrix}, \\quad R_z(\\theta) = \\begin{bmatrix} \\cos\\theta & -\\sin\\theta & 0 \\\\ \\sin\\theta & \\cos\\theta & 0 \\\\ 0 & 0 & 1 \\end{bmatrix}.$$\n\nFor example, $R_z(90°)$ sends $(1, 0, 5)$ to $(0, 1, 5)$: the height is untouched. (The signs in $R_y$ look flipped because \"anticlockwise\" is judged looking down the $y$-axis towards the origin.) In $\\mathbb{R}^n$ the same idea gives **[[Givens rotation]]s**, which turn one coordinate plane at a time; every rotation is a product of them."},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "Take $\\mathbf{e}_1 = (1, 0, 0)$. Path A: rotate 90° about $z$, then 90° about $x$. Path B: the same two rotations in the opposite order. Do they end in the same place?",
                 "data": {"options": ["Yes, rotations commute", "No: A ends at $(0, 0, 1)$, B at $(0, 1, 0)$"],
                          "answer": "No.",
                          "explanation": "Path A: $R_z$ takes $\\mathbf{e}_1$ to $(0, 1, 0)$, then $R_x$ tips that up to $(0, 0, 1)$. Path B: $R_x$ leaves $\\mathbf{e}_1$ alone (it's the axis), then $R_z$ gives $(0, 1, 0)$. In 3D, rotation order matters. Try it with a book on your desk."}},
                {"id": "u-pitfall", "type": "pitfall",
                 "meta": {"misconception": "`np.cos(90)` is the cosine of 90°, and points stored as rows can be rotated with `points @ R`.",
                          "correction": "NumPy's trig functions use **radians**: `np.cos(90)` ≈ −0.448. Convert with `np.radians(deg)`. And for points stored one per row, rotate with `points @ R.T`; `points @ R` rotates the wrong way (A1.7)."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Inner products of functions",
                 "content": "As promised in A2.2, inner products also work for **functions**. On $[-\\pi, \\pi]$,\n\n$$\\langle f, g\\rangle = \\int_{-\\pi}^{\\pi} f(x)\\,g(x)\\,dx$$\n\nis an inner product, with length $\\lVert f\\rVert = \\sqrt{\\langle f, f\\rangle}$. Under it, $\\sin x$ and $\\cos x$ are **orthogonal** ($\\int \\sin x\\cos x\\,dx = 0$), and so are $\\sin x$ and $\\sin 2x$. In fact $1, \\cos x, \\sin x, \\cos 2x, \\sin 2x, \\dots$ form an orthogonal set, and writing a function in that basis is the **Fourier series**: the coordinates are found by inner products, exactly like in an orthonormal basis (A2.4). Audio compression, image filtering and the positional encodings of the original Transformer all build on this. (You'll compute such integrals in A4.3.)",
                 "data": {"level": "optional"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**[[rotary position embedding]]s (RoPE)**, used in LLaMA, Mistral and most recent LLMs, tell attention *where* each token is by rotating its query and key vectors: each pair of coordinates is turned by an angle proportional to the token's position $m$. Because rotations preserve dot products, $(R(m\\theta)\\mathbf{q})^\\top(R(n\\theta)\\mathbf{k}) = \\mathbf{q}^\\top R((n - m)\\theta)\\mathbf{k}$: the attention score depends only on the **relative** distance $n - m$, not on absolute positions. Rotations also appear as **data augmentation** (randomly rotating training images so a model learns that a tilted cat is still a cat), in **3D vision and robotics** (camera and object poses are rotations plus translations), and in **PCA**, whose orthonormal components are a rotation of the original axes."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "A rotation is orthogonal with $\\det = +1$: it keeps lengths, angles and orientation. $\\det = -1$ means a reflection is involved.",
                     "2D: $R(\\theta) = \\begin{bmatrix} \\cos\\theta & -\\sin\\theta \\\\ \\sin\\theta & \\cos\\theta \\end{bmatrix}$, built from where $\\mathbf{e}_1$ and $\\mathbf{e}_2$ go.",
                     "2D rotations add angles and commute; $R(\\theta)^{-1} = R(-\\theta) = R(\\theta)^\\top$.",
                     "3D: rotations about the axes ($R_x, R_y, R_z$) fix their axis; 3D rotations do **not** commute.",
                     "In $\\mathbb{R}^n$, every rotation is a product of Givens rotations (one coordinate plane at a time).",
                     "Rotations preserve dot products, which is what makes RoPE encode relative positions."],
                     "formulas": ["R(\\theta) = \\begin{bmatrix} \\cos\\theta & -\\sin\\theta \\\\ \\sin\\theta & \\cos\\theta \\end{bmatrix}",
                                  "R(\\alpha)R(\\beta) = R(\\alpha + \\beta)",
                                  "R^\\top R = I, \\;\\; \\det R = 1"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-we-rope", "type": "worked-example", "title": "Why rotating queries and keys encodes relative position",
                 "data": [
                     {"label": "Setup", "content": "A query $\\mathbf{q} = (1, 2)$ at position $m$ and a key $\\mathbf{k} = (3, 1)$ at position $n$. RoPE replaces them by $R(m\\theta)\\mathbf{q}$ and $R(n\\theta)\\mathbf{k}$."},
                     {"label": "The score", "content": "$(R(m\\theta)\\mathbf{q})^\\top(R(n\\theta)\\mathbf{k}) = \\mathbf{q}^\\top R(m\\theta)^\\top R(n\\theta)\\mathbf{k} = \\mathbf{q}^\\top R(-m\\theta)R(n\\theta)\\mathbf{k} = \\mathbf{q}^\\top R((n - m)\\theta)\\mathbf{k}$."},
                     {"label": "Consequence", "content": "Positions $(m, n) = (3, 1)$ and $(7, 5)$ give the **same** score: only $n - m = -2$ matters. With $\\theta = 10°$ both equal $\\mathbf{q}^\\top R(-20°)\\mathbf{k}$."},
                     {"label": "Sanity check", "content": "Rotating both by the same angle ($m = n$) gives $\\mathbf{q}^\\top\\mathbf{k}$: rotations preserve dot products."}],
                 "meta": {"insight": "Every step used only two facts from this chapter: $R^\\top = R(-\\theta)$ and angles add."}},
                {"id": "r-code-cloud", "type": "runnable-code", "title": "Rotate a point cloud: every distance survives",
                 "data": {"code": CODE_CLOUD, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_CLOUD}},
                {"id": "r-trace", "type": "code-trace", "title": "Rotating (2, 1) by 90° by hand",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 2, "variable": "x_new", "answer": "-1"}]}},
                {"id": "r-code-3d", "type": "runnable-code", "title": "Order matters in 3D",
                 "data": {"code": CODE_3D, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_3D}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["Goal: rotate $(1, 0)$ by 90° **anticlockwise**.",
                                    "Use $R(\\theta) = \\begin{bmatrix} \\cos\\theta & \\sin\\theta \\\\ -\\sin\\theta & \\cos\\theta \\end{bmatrix}$.",
                                    "So $R(90°) = \\begin{bmatrix} 0 & 1 \\\\ -1 & 0 \\end{bmatrix}$.",
                                    "The rotated vector is $R(90°)(1, 0) = (0, -1)$."],
                          "errorLine": 1,
                          "explanation": "That's the transpose, $R(-\\theta)$, which rotates **clockwise**: $(1, 0)$ ends up pointing down. The anticlockwise matrix has $-\\sin\\theta$ in the top-right: $(1, 0) \\mapsto (\\cos\\theta, \\sin\\theta)$, the first column."}},
                {"id": "r-matching", "type": "matching", "title": "Match the matrix to the map",
                 "data": {"left": ["$\\begin{bmatrix} 0 & -1 \\\\ 1 & 0 \\end{bmatrix}$", "$\\begin{bmatrix} 0 & 1 \\\\ -1 & 0 \\end{bmatrix}$", "$\\begin{bmatrix} -1 & 0 \\\\ 0 & -1 \\end{bmatrix}$", "$\\begin{bmatrix} 1 & 0 \\\\ 0 & -1 \\end{bmatrix}$", "$\\begin{bmatrix} 0 & -1 & 0 \\\\ 1 & 0 & 0 \\\\ 0 & 0 & 1 \\end{bmatrix}$"],
                          "right": ["Rotate 90° anticlockwise", "Rotate 90° clockwise", "Rotate 180°", "Reflect in the $x$-axis (not a rotation)", "Rotate 90° about the $z$-axis"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Read the columns: they're where the basis vectors go."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "2D rotation matrix", "back": "$\\begin{bmatrix} \\cos\\theta & -\\sin\\theta \\\\ \\sin\\theta & \\cos\\theta \\end{bmatrix}$."},
                     {"front": "Rotation vs reflection", "back": "Both orthogonal; rotation $\\det = +1$, reflection $\\det = -1$."},
                     {"front": "$R(\\alpha)R(\\beta)$", "back": "$R(\\alpha + \\beta)$ (2D)."},
                     {"front": "Inverse of $R(\\theta)$", "back": "$R(-\\theta) = R(\\theta)^\\top$."},
                     {"front": "Do 3D rotations commute?", "back": "No."},
                     {"front": "`np.cos(90)`", "back": "Cosine of 90 **radians**. Use `np.radians`."},
                     {"front": "RoPE in one line", "back": "Rotate q and k by position-dependent angles; the score depends only on relative position."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain why rotating a point cloud doesn't change any distance between its points.",
                          "minChars": 80,
                          "modelAnswer": "The distance between points $\\mathbf{p}$ and $\\mathbf{q}$ is $\\lVert\\mathbf{p} - \\mathbf{q}\\rVert$. After rotating, it's $\\lVert R\\mathbf{p} - R\\mathbf{q}\\rVert = \\lVert R(\\mathbf{p} - \\mathbf{q})\\rVert$ by linearity. A rotation is orthogonal, so $\\lVert R\\mathbf{v}\\rVert^2 = \\mathbf{v}^\\top R^\\top R\\mathbf{v} = \\lVert\\mathbf{v}\\rVert^2$, and the distance is unchanged.",
                          "rubric": ["Writes the new distance as $\\lVert R(\\mathbf{p} - \\mathbf{q})\\rVert$ using linearity", "Uses $R^\\top R = I$ (orthogonality)", "Concludes every pairwise distance is preserved"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Show that $R(90°)$ applied four times gives $I$.",
                 "solution": "$R(90°)^4 = R(360°) = I$ by angle addition. Or directly: $R(90°)^2 = -I$, so $R(90°)^4 = (-I)^2 = I$."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "Why does a 2D rotation by 30° have no (real) eigenvector?",
                 "solution": "An eigenvector is a direction the map only stretches. A 30° rotation turns **every** nonzero vector by 30°, so no direction stays on its own line. (Only 0° and 180° rotations have real eigenvectors.)"},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "To rotate a shape about its own centre $\\mathbf{c}$ instead of the origin, what do you do?",
                 "solution": "Shift so the centre is at the origin, rotate, shift back: $\\mathbf{x} \\mapsto \\mathbf{c} + R(\\mathbf{x} - \\mathbf{c})$. That's an affine map (A1.8), not a linear one."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-matrix",
                     "question": "Rotate $(2, 1)$ by 90° anticlockwise. Enter the result as a column.",
                     "rows": 2, "cols": 1, "answer": [[-1], [2]],
                     "hint": "$R(90°) = \\begin{bmatrix} 0 & -1 \\\\ 1 & 0 \\end{bmatrix}$."},
                    {"id": "pm-2", "type": "math-matrix",
                     "question": "Write the rotation matrix for 180°.",
                     "rows": 2, "cols": 2, "answer": [[-1, 0], [0, -1]],
                     "hint": "$\\cos 180° = -1$, $\\sin 180° = 0$."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "What is the determinant of any rotation matrix?",
                     "answer": "1", "hint": "$\\cos^2\\theta + \\sin^2\\theta$."},
                    {"id": "pm-4", "type": "math-matrix",
                     "question": "With $\\cos\\theta = 0.8$, $\\sin\\theta = 0.6$, rotate $(0, 5)$ by $\\theta$. Enter the result as a column.",
                     "rows": 2, "cols": 1, "answer": [[-3], [4]],
                     "hint": "$(0.8 \\cdot 0 - 0.6 \\cdot 5,\\; 0.6 \\cdot 0 + 0.8 \\cdot 5)$."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "$R(25°)R(35°) = R(\\alpha)$. What is $\\alpha$ in degrees?",
                     "answer": "60", "hint": "In 2D, angles add."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `rotation_matrix(deg)` (anticlockwise, in **degrees**) and `rotate_points(points, deg)` for points stored one per row.",
                     "initialCode": "import numpy as np\n\ndef rotation_matrix(deg):\n    # TODO: convert degrees to radians first\n    pass\n\ndef rotate_points(points, deg):\n    # TODO: rows are points -> multiply by R^T\n    pass\n\nprint(np.round(rotate_points(np.array([[2.0, 1.0]]), 90), 6))",
                     "solution": "import numpy as np\n\ndef rotation_matrix(deg):\n    t = np.radians(deg)\n    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])\n\ndef rotate_points(points, deg):\n    return np.asarray(points, dtype=float) @ rotation_matrix(deg).T\n\nprint(np.round(rotate_points(np.array([[2.0, 1.0]]), 90), 6))",
                     "expected": "[[-1.  2.]]",
                     "tests": "import numpy as np\nassert np.allclose(rotation_matrix(90), [[0, -1], [1, 0]]), 'degrees, not radians'\nassert np.allclose(rotate_points([[2, 1]], 90), [[-1, 2]])\nassert np.allclose(rotate_points([[1, 0], [0, 1]], 180), [[-1, 0], [0, -1]])\nP = np.random.default_rng(0).normal(size=(20, 2))\nQ = rotate_points(P, 57)\nassert np.allclose(np.linalg.norm(Q, axis=1), np.linalg.norm(P, axis=1)), 'lengths preserved'\nassert np.allclose(rotate_points(Q, -57), P), 'rotating back undoes it'",
                     "hints": ["`t = np.radians(deg)`.", "For row-stored points: `points @ R.T`."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `rotation_angle(R)` that reads the angle (in degrees, between −180 and 180) back out of a 2D rotation matrix. Use `np.arctan2` with the first column $(\\cos\\theta, \\sin\\theta)$; it handles every quadrant, unlike `np.arccos`.",
                     "initialCode": "import numpy as np\n\ndef rotation_angle(R):\n    # TODO: the first column is (cos, sin)\n    pass\n\nprint(round(rotation_angle(np.array([[0.8, -0.6], [0.6, 0.8]])), 4))",
                     "solution": "import numpy as np\n\ndef rotation_angle(R):\n    R = np.asarray(R, dtype=float)\n    return float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))\n\nprint(round(rotation_angle(np.array([[0.8, -0.6], [0.6, 0.8]])), 4))",
                     "expected": "36.8699",
                     "tests": "import numpy as np\ndef Rm(d):\n    t = np.radians(d); return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])\nfor d in [0, 30, 90, 135, -45, -150, 179]:\n    assert np.isclose(rotation_angle(Rm(d)), d), f'angle {d}'\nassert np.isclose(rotation_angle(Rm(40) @ Rm(-70)), -30)\nassert np.isclose(abs(rotation_angle(Rm(180))), 180)",
                     "hints": ["`np.arctan2(sin, cos)` = `np.arctan2(R[1, 0], R[0, 0])`.", "Convert with `np.degrees`."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "What distinguishes a rotation from a reflection?",
                     "options": ["Rotations keep lengths, reflections don't", "Both are orthogonal; rotations have $\\det = +1$, reflections $\\det = -1$", "Reflections are linear, rotations aren't", "Nothing"], "correctAnswer": 1,
                     "explanation": "Both preserve lengths and angles; only the orientation (determinant sign) differs."},
                    {"id": "pcon-2", "question": "Which statement about rotations is true?",
                     "options": ["All rotations commute", "2D rotations commute; 3D rotations generally don't", "No rotations commute", "Only 90° rotations commute"], "correctAnswer": 1,
                     "explanation": "In 2D, $R(\\alpha)R(\\beta) = R(\\alpha + \\beta) = R(\\beta)R(\\alpha)$. In 3D the axis order changes the result."},
                    {"id": "pcon-3", "question": "Why does RoPE make attention scores depend only on relative position?",
                     "options": ["Rotations change vector lengths", "$R(m\\theta)^\\top R(n\\theta) = R((n - m)\\theta)$, so the score is $\\mathbf{q}^\\top R((n - m)\\theta)\\mathbf{k}$", "It adds the positions to the vectors", "It sorts the tokens"], "correctAnswer": 1,
                     "explanation": "Transpose = rotate back, and angles add: only $n - m$ survives."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which matrices are rotations? (Select all.)",
             "options": ["$\\begin{bmatrix} 0 & -1 \\\\ 1 & 0 \\end{bmatrix}$", "$\\begin{bmatrix} 1 & 0 \\\\ 0 & -1 \\end{bmatrix}$", "$\\begin{bmatrix} -1 & 0 \\\\ 0 & -1 \\end{bmatrix}$", "$\\begin{bmatrix} 0.8 & -0.6 \\\\ 0.6 & 0.8 \\end{bmatrix}$", "$\\begin{bmatrix} 2 & 0 \\\\ 0 & 2 \\end{bmatrix}$"],
             "correctAnswer": [0, 2, 3],
             "explanation": "Orthogonal with $\\det = +1$: 90°, 180° and the 3-4-5 rotation. The reflection has $\\det = -1$; the scaling isn't orthogonal."},
            {"id": "q2", "type": "matrix", "dimension": "Numerical", "rows": 2, "cols": 2,
             "question": "Write the matrix that rotates by 90° **clockwise** (i.e. $-90°$).",
             "correctAnswer": [[0, 1], [-1, 0]],
             "explanation": "$R(-90°) = R(90°)^\\top$: $(1, 0) \\mapsto (0, -1)$ and $(0, 1) \\mapsto (1, 0)$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "In 3D, the order of two rotations never matters.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: $R_x(90°)R_z(90°)\\mathbf{e}_1 = (0, 0, 1)$ but $R_z(90°)R_x(90°)\\mathbf{e}_1 = (0, 1, 0)$."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "$R(40°)R(-70°) = R(\\alpha)$. What is $\\alpha$ in degrees?",
             "correctAnswer": "-30",
             "explanation": "Angles add: $40 - 70 = -30$."},
            {"id": "q5", "type": "mcq", "dimension": "Theory",
             "question": "What is $R(\\theta)^{-1}$?",
             "options": ["$R(\\theta)$", "$R(-\\theta) = R(\\theta)^\\top$", "$-R(\\theta)$", "$\\frac{1}{\\theta}R(\\theta)$"], "correctAnswer": 1,
             "explanation": "Rotating back undoes the rotation, and for orthogonal matrices the inverse is the transpose."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "Points $(1, 2)$ and $(4, 6)$ are both rotated by 73° about the origin. What is the distance between the rotated points?",
             "correctAnswer": "5",
             "explanation": "Rotations preserve distances, and $\\lVert(3, 4)\\rVert = 5$. No trigonometry needed."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This should rotate $(1, 0)$ by 90° to $(0, 1)$ but prints something like `[-0.448, 0.894]`. What's wrong?",
             "code": "import numpy as np\ntheta = 90\nR = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])\nprint(R @ np.array([1, 0]))",
             "options": ["`np.cos`/`np.sin` take radians: use `theta = np.radians(90)`", "The matrix should be transposed", "Use `R * x` instead of `R @ x`", "90° rotations need a special formula"], "correctAnswer": 0,
             "explanation": "It rotated by 90 **radians** (about 5157°). Convert degrees with `np.radians`."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "A language model with RoPE gives the same attention score between \"chai\" and \"masala\" whether the pair appears at positions (3, 5) or (103, 105). Why is that useful?",
             "options": ["The model learns patterns about **relative** word order that work anywhere in a long text", "It makes the model ignore word order entirely", "It shortens the context window", "It changes the vectors' lengths so scores are normalised"], "correctAnswer": 0,
             "explanation": "Only the offset (2 positions) enters the score, so a pattern like \"adjective right before noun\" transfers across positions and generalises to longer contexts."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps to rotate a shape by $\\theta$ about its own centre.",
             "items": ["Rotate: multiply the points by $R(\\theta)^\\top$ (rows)", "Compute the centre $\\mathbf{c}$ (mean of the points)", "Add $\\mathbf{c}$ back", "Subtract $\\mathbf{c}$ from every point"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Centre, shift to the origin, rotate, shift back."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"What is a rotation matrix, and what properties does it have?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Defines it: orthogonal ($R^\\top R = I$) with $\\det R = +1$; gives the 2D form with cos/sin",
                               "Properties: preserves lengths, angles and dot products; inverse is the transpose; angles add in 2D",
                               "Notes a subtlety or use: 3D rotations don't commute, reflections have det −1, or RoPE / augmentation / pose"],
             "explanation": "Definition, properties, and a subtlety or application."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Straighten the menu photo.** The stall's menu board (its corners and a few dish labels) was photographed tilted and shifted. Build the rotation toolkit, prove that rotations keep the board's shape, then estimate the tilt and undo it.\n\n1. `rotation_2d(deg)` and `rotate(points, deg, center=None)`: rotate about any centre (shift, rotate, shift back).\n2. `pairwise_distances(points)` (check that rotations keep them) and `rotation_3d(axis, deg)` for `'x'`, `'y'`, `'z'`.\n3. `estimate_rotation(src, dst)`: centre both shapes, then $\\theta = \\operatorname{atan2}\\big(\\sum_i (a_x b_y - a_y b_x),\\; \\sum_i \\mathbf{a}_i \\cdot \\mathbf{b}_i\\big)$, the angle that best lines them up. Then `straighten(photo, reference)`.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Rotate about any point", "description": "Degrees in, rotated points out, about the origin or a chosen centre.", "tests": M1_TESTS},
                {"id": "m2", "title": "Distances and 3D", "description": "Rotations keep every pairwise distance; build the three axis rotations.", "tests": M2_TESTS},
                {"id": "m3", "title": "Find the tilt and undo it", "description": "Estimate the rotation between two point sets, even with a shift and noise, and straighten the photo.", "tests": M3_TESTS},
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
