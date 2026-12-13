"""
Generates A3.6 "Matrix Approximation" (MML ch. 4.6-4.7, written in our own words).

Run from the repo root:
    python3 scripts/content/matrix-decompositions/a3_6_matrix_approximation.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "matrix-decompositions", "chapters", "06-matrix-approximation.json")

PURPLE, DARK, ORANGE, BLUE = "#7B287D", "#330C2F", "#E07A5F", "#3D8BFD"

SIGN_SRC = '''def make_sign(n=32):
    # A synthetic "stall sign": gradient, banner, round cup, diagonal steam, wavy border
    y, x = np.mgrid[0:n, 0:n] / (n - 1)
    img = 0.3 + 0.4 * x
    img[(y > 0.18) & (y < 0.32) & (x > 0.1) & (x < 0.9)] = 1.0
    img[(x - 0.3) ** 2 + (y - 0.62) ** 2 < 0.03] = 0.05
    img[np.abs((x - 0.55) - (y - 0.45)) < 0.06] = 0.85
    img[(y > 0.88)] += 0.15 * np.sin(6 * np.pi * x[(y > 0.88)])
    return img
'''
ns = {"np": np}
exec(SIGN_SRC, ns)
make_sign = ns["make_sign"]


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def rank_k(A, k):
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    return U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
N_DEMO = 12
IMG = make_sign(N_DEMO)
s20 = np.linalg.svd(IMG, compute_uv=False)
tot = (s20 ** 2).sum()
relerr = [float(np.sqrt((s20[k:] ** 2).sum() / tot)) for k in range(N_DEMO + 1)]
assert np.linalg.matrix_rank(IMG) == N_DEMO
assert round(relerr[1], 2) == 0.27 and round(relerr[2], 2) == 0.17 and round(relerr[5], 2) == 0.09
for k in (1, 3, 5):
    Ak = rank_k(IMG, k)
    assert np.linalg.matrix_rank(Ak) == k
    assert np.isclose(np.linalg.norm(IMG - Ak, 2), s20[k])
    assert np.isclose(np.linalg.norm(IMG - Ak, 'fro'), np.sqrt((s20[k:] ** 2).sum()))
assert 3 * (12 + 12 + 1) == 75 and 5 * 25 == 125 and 6 * 25 == 150 > 144
# A3.5 example
A = np.array([[2.0, 2], [-1, 1]])
A1 = rank_k(A, 1)
assert np.allclose(A1, [[2, 2], [0, 0]]) and np.allclose(A - A1, [[0, 0], [-1, 1]])
assert np.isclose(np.linalg.norm(A - A1, 2), math.sqrt(2)) and np.isclose(np.linalg.norm(A - A1, 'fro'), math.sqrt(2))
# Storage
assert 50 * (1000 + 800 + 1) == 90050 and round(90050 / 800000 * 100, 1) == 11.3
assert 5 * (100 + 200 + 1) == 1505
# sigma = (10, 4, 2, 1)
s = np.array([10.0, 4, 2, 1])
assert s[1] == 4 and np.isclose((s[2:] ** 2).sum(), 5) and np.isclose(math.sqrt((s[1:] ** 2).sum()), math.sqrt(21))
# sigma = (8, 3, 1)
assert (3 ** 2 + 1 ** 2) == 10
# energy for (3, 1)
assert 9 / 10 == 0.9
# rank-1 checks
QC = [[[1, 2], [2, 4]], [[1, 0], [0, 1]], np.outer([1, 2, 3], [4, 5]), [[2, 2], [-1, 1]], [[0, 0], [0, 0]]]
assert [int(np.linalg.matrix_rank(np.array(m, float))) for m in QC] == [1, 2, 1, 2, 0]
# counterexample: keeping the largest entries is not the best low-rank approximation
C = np.array([[5.0, 4], [4, 5]])
assert np.allclose(np.linalg.svd(C, compute_uv=False), [9, 1])
assert np.isclose(np.linalg.norm(C - np.diag([5, 5]), 'fro'), math.sqrt(32)) and np.isclose(np.linalg.norm(C - rank_k(C, 1), 'fro'), 1)
assert np.allclose(rank_k(C, 1), [[4.5, 4.5], [4.5, 4.5]])
# diag(5, 2)
assert np.allclose(rank_k(np.diag([5.0, 2]), 1), [[5, 0], [0, 0]])
# LoRA counts
d = 4096
assert d * d == 16777216 and 8 * (d + d) == 65536 and round(65536 / 16777216 * 100, 2) == 0.39

# Visuals
LO, HI = -0.1, 1.15
C0, C1 = (0x1C, 0x0B, 0x19), (0xFF, 0xF4, 0xE0)


def shade(v):
    t = min(1.0, max(0.0, (float(v) - LO) / (HI - LO)))
    return "#" + "".join(f"{round(a + t * (b - a)):02X}" for a, b in zip(C0, C1))


def GRID(M):
    return {"rows": int(M.shape[0]), "cols": int(M.shape[1]), "showLabels": False,
            "cells": [[{"value": round(float(v), 3), "color": shade(v)} for v in row] for row in M]}


assert shade(LO) == "#1C0B19" and shade(HI) == "#FFF4E0"
VIZ_ORIG = GRID(IMG)
VIZ_R1 = GRID(rank_k(IMG, 1))
VIZ_R3 = GRID(rank_k(IMG, 3))
VIZ_R5 = GRID(rank_k(IMG, 5))
KMAX = N_DEMO
CURVE_PTS = [{"x": k, "y": round(relerr[k], 3), "color": ORANGE if k else DARK, "radius": 4} for k in range(KMAX + 1)]
for p in CURVE_PTS:
    if p["x"] in (1, 2, 5, 9):
        p["label"] = f"k={p['x']}: {round(100 * p['y'])}%"
CURVE_SEGS = [{"from": [k, round(relerr[k], 3)], "to": [k + 1, round(relerr[k + 1], 3)], "color": ORANGE} for k in range(KMAX)]

# Code trace
TRACE_CODE = """m, n = 1000, 800
k = 50
full = m * n
stored = k * (m + n + 1)
percent = round(100 * stored / full, 1)"""


def build_trace(code):
    nsx, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, nsx)
        trace.append({"line": i, "vars": dict(nsx)})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[3]["vars"]["stored"] == 90050 and TRACE[4]["vars"]["percent"] == 11.3
TRACE[2]["note"] = "Storing every pixel: 800,000 numbers."
TRACE[3]["note"] = "Rank 50: 50 columns of U (1000 each), 50 rows of Vᵀ (800 each) and 50 singular values."
TRACE[4]["note"] = "About 11% of the original size."

CODE_COMPRESS = "import numpy as np\n\n" + SIGN_SRC + """
img = make_sign(32)
U, s, Vt = np.linalg.svd(img, full_matrices=False)
m, n = img.shape

for k in [1, 2, 5, 10, 20]:
    approx = U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]
    err = np.linalg.norm(img - approx) / np.linalg.norm(img)       # Frobenius norm
    stored = k * (m + n + 1)
    print(f'rank {k:2}: {100 * stored / (m * n):5.1f}% of the numbers, relative error {100 * err:4.1f}%')

k = 5
approx = U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]
print('Eckart-Young, spectral:', np.isclose(np.linalg.norm(img - approx, 2), s[k]))
print('Eckart-Young, Frobenius:', np.isclose(np.linalg.norm(img - approx), np.sqrt(np.sum(s[k:] ** 2))))"""

CODE_ENERGY = """import numpy as np

u = np.array([1.0, 2.0, 3.0]); v = np.array([4.0, 5.0])
R1 = np.outer(u, v)                       # a rank-1 matrix: every row is a multiple of v
print(R1.astype(int).tolist(), ' rank', np.linalg.matrix_rank(R1))

s = np.array([10.0, 4.0, 2.0, 1.0])       # singular values of some matrix
energy = np.cumsum(s ** 2) / np.sum(s ** 2)
for k, e in enumerate(energy, start=1):
    print(f'rank {k}: keeps {100 * e:.1f}% of the energy, spectral error {s[k] if k < len(s) else 0.0}')"""

OUT_COMPRESS, OUT_ENERGY = run(CODE_COMPRESS), run(CODE_ENERGY)
assert "rank  1:" in OUT_COMPRESS and "False" not in OUT_COMPRESS
assert "rank 1: keeps 82.6% of the energy, spectral error 4.0" in OUT_ENERGY

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = "import numpy as np\n\n" + SIGN_SRC + '''
def rank_k(A, k):
    # TODO: best rank-k approximation from the thin SVD (keep the k largest singular values)
    pass

def storage(m, n, k):
    # TODO: how many numbers a rank-k approximation of an m x n matrix needs to store
    pass

def choose_k(s, energy=0.99):
    # TODO: the smallest k whose singular values keep at least `energy` of sum(s**2)
    pass

def compress(img, energy=0.99):
    # TODO: return (approximation, k, fraction of numbers stored compared with the full image)
    pass

def error_curve(A):
    # TODO: list of relative Frobenius errors |A - A_k| / |A| for k = 0, 1, ..., rank(A)
    # (use the singular values: Eckart-Young gives the error without building A_k)
    pass

def denoise(noisy, k):
    # TODO: keep only the k strongest patterns of a noisy matrix
    pass

img = make_sign(32)
print(storage(*img.shape, 5), choose_k(np.linalg.svd(img, compute_uv=False)))
'''

M1_TESTS = """import numpy as np
A = np.array([[2.0, 2], [-1, 1]])
assert np.allclose(rank_k(A, 1), [[2, 2], [0, 0]])
img = make_sign(32)
s = np.linalg.svd(img, compute_uv=False)
for k in (1, 3, 8):
    Ak = rank_k(img, k)
    assert Ak.shape == img.shape and np.linalg.matrix_rank(Ak) == k
    assert np.isclose(np.linalg.norm(img - Ak, 2), s[k]), 'Eckart-Young: spectral error = next singular value'
    assert np.isclose(np.linalg.norm(img - Ak), np.sqrt(np.sum(s[k:] ** 2))), 'Eckart-Young: Frobenius error'
assert storage(1000, 800, 50) == 90050 and storage(100, 200, 5) == 1505"""

M2_TESTS = """import numpy as np
assert choose_k(np.array([10.0, 4, 2, 1]), 0.8) == 1
assert choose_k(np.array([10.0, 4, 2, 1]), 0.95) == 2
assert choose_k(np.array([10.0, 4, 2, 1]), 1.0) == 4
img = make_sign(32)
approx, k, frac = compress(img, 0.99)
assert approx.shape == img.shape and 1 <= k < 32
s = np.linalg.svd(img, compute_uv=False)
assert np.sum(s[:k] ** 2) / np.sum(s ** 2) >= 0.99 > np.sum(s[:k - 1] ** 2) / np.sum(s ** 2), 'smallest k that keeps 99%'
assert np.isclose(frac, k * (32 + 32 + 1) / (32 * 32)), 'fraction of numbers stored'
assert frac < 0.6, 'the compressed version needs far fewer numbers'"""

M3_TESTS = """import numpy as np
img = make_sign(32)
curve = error_curve(img)
assert len(curve) == np.linalg.matrix_rank(img) + 1
assert np.isclose(curve[0], 1) and np.isclose(curve[-1], 0, atol=1e-9)
assert all(a >= b - 1e-12 for a, b in zip(curve, curve[1:])), 'more rank never hurts'
assert np.isclose(curve[3], np.linalg.norm(img - rank_k(img, 3)) / np.linalg.norm(img))
rng = np.random.default_rng(0)
clean = np.outer(np.linspace(1, 2, 40), np.linspace(0, 1, 30)) + np.outer(np.sin(np.arange(40)), np.cos(np.arange(30)))
noisy = clean + 0.2 * rng.standard_normal(clean.shape)
fixed = denoise(noisy, 2)
assert np.linalg.norm(fixed - clean) < 0.5 * np.linalg.norm(noisy - clean), 'keeping 2 patterns removes most of the noise'"""

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "md-approximation",
    "slug": "06-matrix-approximation",
    "title": "Matrix Approximation",
    "glossary": [
        {"term": "rank-1 matrix", "definition": "An outer product $\\mathbf{u}\\mathbf{v}^\\top$: every row is a multiple of $\\mathbf{v}^\\top$ and every column a multiple of $\\mathbf{u}$. It needs only $m + n$ numbers."},
        {"term": "low-rank approximation", "definition": "Replacing a matrix by a nearby matrix of rank $k$, which can be stored as $k$ rank-1 pieces using $k(m + n + 1)$ numbers instead of $mn$."},
        {"term": "truncated SVD", "definition": "$A_k = \\sum_{i=1}^{k}\\sigma_i\\mathbf{u}_i\\mathbf{v}_i^\\top$: the SVD with only the $k$ largest singular values kept.", "latex": "A_k"},
        {"term": "Eckart–Young theorem", "definition": "The truncated SVD $A_k$ is the best rank-$k$ approximation of $A$, with error $\\lVert A - A_k\\rVert_2 = \\sigma_{k+1}$ and $\\lVert A - A_k\\rVert_F = \\sqrt{\\sigma_{k+1}^2 + \\dots + \\sigma_r^2}$."},
        {"term": "Frobenius norm", "definition": "$\\lVert A\\rVert_F = \\sqrt{\\sum_{i,j} a_{ij}^2} = \\sqrt{\\sum_i\\sigma_i^2}$: treat the matrix as one long vector and take its length.", "latex": "\\lVert A\\rVert_F"},
        {"term": "energy", "definition": "The fraction $\\sum_{i \\leq k}\\sigma_i^2 / \\sum_i\\sigma_i^2$ of $\\lVert A\\rVert_F^2$ kept by a rank-$k$ approximation; in PCA, the explained variance."},
        {"term": "LoRA", "definition": "Low-Rank Adaptation: fine-tuning a large model by learning a low-rank update $\\Delta W = BA$ to each weight matrix instead of changing every entry."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Sending the Sign Over a Slow Connection",
                 "content": "Meena wants to send a photo of her new stall sign to a printer over a patchy phone connection. A greyscale photo is just a matrix of brightness values: 1000 × 800 pixels is 800,000 numbers. But a sign isn't random noise: big areas share the same colour, the banner is one long stripe, the background is a smooth gradient. Most of those 800,000 numbers are predictable from a few patterns.\n\nThe SVD from A3.5 finds those patterns and ranks them by importance. Keep the strongest few, throw away the rest, and you get a picture that's almost the same at a fraction of the size. This chapter shows that this simple recipe is not just good but **provably the best possible**, and that the same idea compresses data, removes noise, and fine-tunes today's large language models."},
                {"id": "u-rank1", "type": "callout",
                 "data": {"variant": "definition", "label": "Definition (Rank-1 matrix)",
                          "body": "An outer product $\\mathbf{u}\\mathbf{v}^\\top$ of a column $\\mathbf{u} \\in \\mathbb{R}^m$ and a row $\\mathbf{v}^\\top \\in \\mathbb{R}^{1 \\times n}$ is a **[[rank-1 matrix]]**: every row is a multiple of $\\mathbf{v}^\\top$, every column a multiple of $\\mathbf{u}$. For example $\\begin{bmatrix} 1 \\\\ 2 \\\\ 3 \\end{bmatrix}\\begin{bmatrix} 4 & 5 \\end{bmatrix} = \\begin{bmatrix} 4 & 5 \\\\ 8 & 10 \\\\ 12 & 15 \\end{bmatrix}$. It has $mn$ entries but needs only $m + n$ numbers. Meena's \"cups bought\" table is nearly rank 1 if each customer's appetite simply scales the same popularity profile."}},
                {"id": "u-qc-rank1", "type": "quick-check",
                 "data": {"question": "Which matrices have rank exactly 1? Select all that apply.",
                          "format": "multi",
                          "options": ["$\\begin{bmatrix} 1 & 2 \\\\ 2 & 4 \\end{bmatrix}$", "$\\begin{bmatrix} 1 & 0 \\\\ 0 & 1 \\end{bmatrix}$", "$\\begin{bmatrix} 4 & 5 \\\\ 8 & 10 \\\\ 12 & 15 \\end{bmatrix}$", "$\\begin{bmatrix} 2 & 2 \\\\ -1 & 1 \\end{bmatrix}$", "$\\begin{bmatrix} 0 & 0 \\\\ 0 & 0 \\end{bmatrix}$"],
                          "answer": [0, 2],
                          "explanation": "The first is $(1, 2)(1, 2)^\\top$; the third is $(1, 2, 3)(4, 5)^\\top$. The identity and $\\begin{bmatrix} 2 & 2 \\\\ -1 & 1 \\end{bmatrix}$ have rank 2; the zero matrix has rank 0."}},
                {"id": "u-trunc", "type": "callout",
                 "data": {"variant": "key-idea", "label": "The SVD is a sum of rank-1 layers, ordered by importance",
                          "body": "From A3.5, $A = \\sigma_1\\mathbf{u}_1\\mathbf{v}_1^\\top + \\sigma_2\\mathbf{u}_2\\mathbf{v}_2^\\top + \\dots + \\sigma_r\\mathbf{u}_r\\mathbf{v}_r^\\top$, with $\\sigma_1 \\geq \\sigma_2 \\geq \\dots$. Each layer is a rank-1 pattern, weighted by its singular value. Keeping the first $k$ layers gives the **[[truncated SVD]]**\n\n$$A_k = \\sum_{i=1}^{k}\\sigma_i\\mathbf{u}_i\\mathbf{v}_i^\\top,$$\n\na **[[low-rank approximation]]** that needs $k(m + n + 1)$ numbers: $k$ columns of $U$, $k$ rows of $V^\\top$ and $k$ singular values."}},
                {"id": "u-ey", "type": "callout",
                 "data": {"variant": "theorem", "label": "Theorem (Eckart–Young)",
                          "body": "Among **all** matrices $B$ of rank at most $k$, the truncated SVD is the closest to $A$:\n\n$$\\lVert A - A_k\\rVert_2 = \\sigma_{k+1} \\leq \\lVert A - B\\rVert_2, \\qquad \\lVert A - A_k\\rVert_F = \\sqrt{\\sigma_{k+1}^2 + \\dots + \\sigma_r^2} \\leq \\lVert A - B\\rVert_F.$$\n\nHere $\\lVert\\cdot\\rVert_F$ is the **[[Frobenius norm]]**, the square root of the sum of all squared entries (which equals $\\sqrt{\\sum_i\\sigma_i^2}$). So the errors can be read straight off the singular values you **dropped**.",
                          "proof": "(Idea for the spectral norm.) $A - A_k = \\sum_{i > k}\\sigma_i\\mathbf{u}_i\\mathbf{v}_i^\\top$, whose largest singular value is $\\sigma_{k+1}$. For any $B$ of rank $\\leq k$, its null space has dimension $\\geq n - k$, so it meets the $(k+1)$-dimensional span of $\\mathbf{v}_1, \\dots, \\mathbf{v}_{k+1}$ in some unit vector $\\mathbf{w}$. Then $\\lVert(A - B)\\mathbf{w}\\rVert = \\lVert A\\mathbf{w}\\rVert \\geq \\sigma_{k+1}$, because $A$ stretches every vector in that span by at least $\\sigma_{k+1}$."}},
                {"id": "u-we", "type": "worked-example", "title": "The best rank-1 approximation of A3.5's matrix",
                 "data": [
                     {"label": "SVD (A3.5)", "content": "$\\sigma_1 = 2\\sqrt2$, $\\mathbf{u}_1 = (1, 0)$, $\\mathbf{v}_1 = \\tfrac{1}{\\sqrt2}(1, 1)$; $\\sigma_2 = \\sqrt2$."},
                     {"label": "Keep one layer", "content": "$A_1 = \\sigma_1\\mathbf{u}_1\\mathbf{v}_1^\\top = 2\\sqrt2 \\cdot \\begin{bmatrix} 1 \\\\ 0 \\end{bmatrix}\\tfrac{1}{\\sqrt2}\\begin{bmatrix} 1 & 1 \\end{bmatrix} = \\begin{bmatrix} 2 & 2 \\\\ 0 & 0 \\end{bmatrix}$."},
                     {"label": "Error", "content": "$A - A_1 = \\begin{bmatrix} 0 & 0 \\\\ -1 & 1 \\end{bmatrix}$, with spectral and Frobenius norm both $\\sqrt2 = \\sigma_2$ ✓ (only one singular value was dropped)."},
                     {"label": "Interpretation", "content": "The dominant pattern is \"first row, both columns equal\"; the second row is what the first layer couldn't explain."}],
                 "meta": {"insight": "No rank-1 matrix gets closer than $\\sqrt2$, and you know that without searching: it's the singular value you dropped."}},
                {"id": "u-viz-compare", "type": "comparator", "title": "A 12 × 12 \"stall sign\" and its rank-3 approximation",
                 "data": {"layout": "vertical",
                          "left": {"lens": "grid", "title": "Original (144 numbers)", "data": VIZ_ORIG},
                          "right": {"lens": "grid", "title": "Rank 3 (3 × 25 = 75 numbers)", "data": VIZ_R3},
                          "insight": f"Three rank-1 layers already capture the gradient, the banner and roughly where the cup is (relative error about {round(100 * relerr[3])}%), using about half the numbers. The diagonal steam and the cup's round edge are the hardest parts: straight rows and columns are cheap, diagonals and curves need many layers."}},
                {"id": "u-viz-compare2", "type": "comparator", "title": "Rank 1 versus rank 5",
                 "data": {"layout": "vertical",
                          "left": {"lens": "grid", "title": "Rank 1: one outer product (25 numbers)", "data": VIZ_R1},
                          "right": {"lens": "grid", "title": "Rank 5: close to the original (125 numbers)", "data": VIZ_R5},
                          "insight": f"Rank 1 can only be \"a row profile times a column profile\": a blurry plaid (error about {round(100 * relerr[1])}%). Rank 5 brings the error down to about {round(100 * relerr[5])}% while still storing fewer numbers than the 144 pixels."}},
                {"id": "u-energy", "type": "callout",
                 "data": {"variant": "key-idea", "label": "How many layers to keep?",
                          "body": "Look at the singular values. The **[[energy]]** kept by rank $k$ is\n\n$$\\frac{\\sigma_1^2 + \\dots + \\sigma_k^2}{\\sigma_1^2 + \\dots + \\sigma_r^2},$$\n\nand the relative Frobenius error is the square root of what's left. A common rule: keep the smallest $k$ that reaches 90%, 95% or 99% energy. Often the singular values drop sharply and then flatten into a long tail: the drop marks the real structure, the tail is noise. (In PCA, energy is called *explained variance*.)"}},
                {"id": "u-viz-curve", "type": "visualizer", "title": "Relative error of the 12 × 12 sign's rank-k approximation, k = 0 … 12 (it reaches 0 at full rank)",
                 "data": {"lens": "geometry", "visualizerData": {
                     "range": {"x": [-0.5, 12.8], "y": [-0.05, 1.08]},
                     "points": CURVE_PTS, "segments": CURVE_SEGS}}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: how much do we save?",
                 "data": {"steps": [
                     {"content": "Meena's photo is $1000 \\times 800$: 800,000 numbers. We keep rank $k = 50$."},
                     {"content": "Stored: $k(m + n + 1) = 50 \\times (1000 + 800 + 1)$."},
                     {"blank": True, "prompt": "That's how many numbers?", "format": "numeric", "answer": "90050"},
                     {"content": "$90{,}050 / 800{,}000 \\approx 11.3\\%$ of the original size."}],
                     "explanation": "$50 \\times 1801 = 90{,}050$."}},
                {"id": "u-qc-err", "type": "quick-check",
                 "data": {"question": "A matrix has singular values $10, 4, 2, 1$. What is $\\lVert A - A_1\\rVert_2$, the spectral error of its best rank-1 approximation?",
                          "format": "numeric", "answer": "4",
                          "explanation": "Eckart–Young: the first dropped singular value, $\\sigma_2 = 4$. (The Frobenius error would be $\\sqrt{16 + 4 + 1} = \\sqrt{21}$.)"}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "You add random noise to a picture that is genuinely rank 3, then look at the singular values of the noisy picture. What do you expect?",
                 "data": {"options": ["All singular values become roughly equal", "Three large singular values, then a long, flat tail of small ones", "Exactly three nonzero singular values", "The singular values all double"],
                          "answer": "Three large ones, then a flat tail.",
                          "explanation": "The noise spreads a little energy over every direction (the tail), but the three real patterns stand out. Keeping only the first three layers throws most of the noise away: low-rank **denoising**, which you'll do in the Apply stage."}},
                {"id": "u-counter", "type": "counterexample", "title": "Keeping the biggest entries is not the best compression",
                 "content": "$A = \\begin{bmatrix} 5 & 4 \\\\ 4 & 5 \\end{bmatrix}$ has singular values 9 and 1. Keeping only its largest entries gives $\\begin{bmatrix} 5 & 0 \\\\ 0 & 5 \\end{bmatrix}$ (rank 2!) with Frobenius error $\\sqrt{32} \\approx 5.7$. The best rank-1 approximation is $\\begin{bmatrix} 4.5 & 4.5 \\\\ 4.5 & 4.5 \\end{bmatrix}$, with error just $\\sigma_2 = 1$.",
                 "meta": {"misconception": "To compress a matrix, keep its largest entries and zero out the small ones.",
                          "correction": "Large-scale structure lives in patterns (singular vectors), not in individual entries. Eckart–Young says the truncated SVD beats every other low-rank choice."}},
                {"id": "u-pitfall", "type": "pitfall",
                 "meta": {"misconception": "Low rank always saves space: just keep $k$ layers.",
                          "correction": "A rank-$k$ approximation stores $k(m + n + 1)$ numbers, which only beats $mn$ when $k < mn/(m + n + 1)$, roughly half the smaller dimension for square matrices. For the $12 \\times 12$ sign above, rank 6 ($6 \\times 25 = 150$ numbers) already costs more than its 144 pixels. Choose $k$ from the singular values and the storage budget together."}},
                {"id": "u-family", "type": "comparison",
                 "data": {"headers": ["Decomposition (chapter)", "Form", "Exists for", "Typical use"],
                          "items": [
                              ["LU (A3.3)", "$PA = LU$", "square invertible", "solving systems, determinants"],
                              ["Cholesky (A3.3)", "$A = LL^\\top$", "symmetric positive definite", "covariances, sampling, PD test"],
                              ["QR (A2.4, A3.3)", "$A = QR$", "independent columns", "least squares, stability"],
                              ["Eigendecomposition (A3.4)", "$A = PDP^{-1}$", "diagonalisable square", "powers, dynamics, Markov chains"],
                              ["Spectral (A3.4)", "$S = Q\\Lambda Q^\\top$", "symmetric", "PCA on covariances, PD via eigenvalues"],
                              ["SVD (A3.5–A3.6)", "$A = U\\Sigma V^\\top$", "every matrix", "rank, conditioning, pseudo-inverse, low-rank approximation"]]}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Matrix completion: the Netflix Prize",
                 "content": "In a recommender, the user × movie rating matrix is mostly **missing**: each person rates a few films. The bet is that tastes are low-rank (a handful of hidden factors like \"likes action\", \"likes old films\"), so the full matrix is close to $UV^\\top$ with thin $U$ and $V$. Fitting those factors to the known entries only, then reading predictions off the product, is **matrix completion**. Variants of this idea won the Netflix Prize in 2009 and still underlie embedding-based recommenders today.",
                 "data": {"level": "optional"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**PCA** keeps the top $k$ singular directions of centred data: Eckart–Young is exactly why that's the best $k$-dimensional summary. **[[LoRA]]** fine-tunes large language models by learning a low-rank update $\\Delta W = BA$ for each weight matrix: for a $4096 \\times 4096$ layer, rank 8 trains $8 \\times (4096 + 4096) = 65{,}536$ numbers instead of 16.8 million (0.4%). Low-rank factorisation also **compresses** trained networks and embedding tables, **denoises** signals, powers **recommendations** (matrix completion), and inspires efficient attention variants that approximate the attention matrix with low rank."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "A rank-1 matrix is an outer product $\\mathbf{u}\\mathbf{v}^\\top$; the SVD writes $A$ as a sum of rank-1 layers ordered by $\\sigma_i$.",
                     "The truncated SVD $A_k$ keeps $k$ layers and needs $k(m + n + 1)$ numbers.",
                     "Eckart–Young: $A_k$ is the best rank-$k$ approximation; $\\lVert A - A_k\\rVert_2 = \\sigma_{k+1}$, $\\lVert A - A_k\\rVert_F = \\sqrt{\\sum_{i>k}\\sigma_i^2}$.",
                     "Choose $k$ by energy ($\\sum_{i \\leq k}\\sigma_i^2 / \\sum\\sigma_i^2$) and by storage; a sharp drop then a flat tail separates structure from noise.",
                     "Keeping the largest entries is not the best compression; patterns are.",
                     "Uses: image compression, PCA, denoising, recommenders, LoRA."],
                     "formulas": ["A_k = \\sum_{i=1}^{k}\\sigma_i\\,\\mathbf{u}_i\\mathbf{v}_i^\\top",
                                  "\\lVert A - A_k\\rVert_2 = \\sigma_{k+1}",
                                  "\\lVert A - A_k\\rVert_F = \\sqrt{\\sigma_{k+1}^2 + \\dots + \\sigma_r^2}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-we-lora", "type": "worked-example", "title": "Counting LoRA's savings",
                 "data": [
                     {"label": "Full fine-tuning", "content": "A $4096 \\times 4096$ weight matrix has $4096^2 = 16{,}777{,}216$ entries to update."},
                     {"label": "Rank-8 update", "content": "$\\Delta W = BA$ with $B$: $4096 \\times 8$ and $A$: $8 \\times 4096$. That's $8 \\times (4096 + 4096) = 65{,}536$ trainable numbers."},
                     {"label": "Ratio", "content": "$65{,}536 / 16{,}777{,}216 \\approx 0.39\\%$, per layer, for every layer of the model."},
                     {"label": "Why it works", "content": "Fine-tuning updates turn out to have quickly decaying singular values: most of the useful change lives in a few directions, exactly the situation where Eckart–Young says low rank loses little."}],
                 "meta": {"insight": "The same $k(m + n)$ counting rule as image compression, applied to a neural network's weights."}},
                {"id": "r-code-compress", "type": "runnable-code", "title": "Compressing the sign at different ranks",
                 "data": {"code": CODE_COMPRESS, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_COMPRESS}},
                {"id": "r-trace", "type": "code-trace", "title": "Storage arithmetic",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 3, "variable": "stored", "answer": "90050"}]}},
                {"id": "r-code-energy", "type": "runnable-code", "title": "Rank-1 matrices and energy",
                 "data": {"code": CODE_ENERGY, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_ENERGY}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["$A$ has singular values $10, 4, 2, 1$.",
                                    "Its best rank-1 approximation is $A_1 = 10\\,\\mathbf{u}_1\\mathbf{v}_1^\\top$.",
                                    "By Eckart–Young, the Frobenius error $\\lVert A - A_1\\rVert_F$ is $\\sigma_2 = 4$.",
                                    "So $A_1$ keeps $1 - 4/10 = 60\\%$ of $A$."],
                          "errorLine": 2,
                          "explanation": "$\\sigma_2$ is the **spectral** error. The Frobenius error adds up everything dropped: $\\sqrt{4^2 + 2^2 + 1^2} = \\sqrt{21} \\approx 4.58$. (The last line is wrong too: the energy kept is $100/121 \\approx 83\\%$.)"}},
                {"id": "r-matching", "type": "matching", "title": "Match the job to the decomposition",
                 "data": {"left": ["Compress an image or summarise data with $k$ patterns", "Solve many systems with the same square matrix", "Sample from a multivariate Gaussian", "Compute $A^{100}$ for a Markov chain", "Least squares with a tall matrix, stably"],
                          "right": ["Truncated SVD", "LU", "Cholesky", "Eigendecomposition", "QR"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "The whole A3 module in one table."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Rank-1 matrix", "back": "An outer product $\\mathbf{u}\\mathbf{v}^\\top$; $m + n$ numbers."},
                     {"front": "Truncated SVD", "back": "$A_k = \\sum_{i \\leq k}\\sigma_i\\mathbf{u}_i\\mathbf{v}_i^\\top$."},
                     {"front": "Eckart–Young, spectral error", "back": "$\\sigma_{k+1}$."},
                     {"front": "Eckart–Young, Frobenius error", "back": "$\\sqrt{\\sigma_{k+1}^2 + \\dots + \\sigma_r^2}$."},
                     {"front": "Storage of a rank-$k$ approximation", "back": "$k(m + n + 1)$ numbers."},
                     {"front": "Energy kept by rank $k$", "back": "$\\sum_{i \\leq k}\\sigma_i^2 / \\sum_i\\sigma_i^2$."},
                     {"front": "LoRA", "back": "Fine-tune with a low-rank update $\\Delta W = BA$."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain why keeping the top $k$ singular values gives a good compressed image, and how you'd choose $k$.",
                          "minChars": 80,
                          "modelAnswer": "The SVD writes the image as a sum of rank-1 patterns weighted by singular values, largest first. Eckart–Young guarantees that keeping the first $k$ gives the closest possible rank-$k$ matrix, with error determined by the dropped singular values. I'd choose the smallest $k$ that keeps, say, 99% of the energy, while checking that $k(m + n + 1)$ is well below $mn$.",
                          "rubric": ["Describes the SVD as a sum of rank-1 patterns ordered by importance", "Cites Eckart–Young (best rank-$k$, error from dropped $\\sigma$'s)", "Gives a rule for $k$: energy threshold, elbow in the spectrum, or storage budget"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "A matrix has singular values $8, 3, 1$. Give the spectral and Frobenius errors of its best rank-1 and rank-2 approximations.",
                 "solution": "Rank 1: spectral $\\sigma_2 = 3$, Frobenius $\\sqrt{9 + 1} = \\sqrt{10}$. Rank 2: spectral $\\sigma_3 = 1$, Frobenius $1$."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "For a $20 \\times 20$ image, from which rank $k$ does a low-rank version stop saving space?",
                 "solution": "Need $k \\cdot 41 < 400$, so $k \\leq 9$ saves space and $k = 10$ (410 numbers) already costs more than the raw pixels."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "Why do straight horizontal and vertical stripes compress well with the SVD, but a diagonal line doesn't?",
                 "solution": "A horizontal or vertical stripe is a rank-1 pattern (a column profile times a row profile). A diagonal line has a different column pattern in every row, so it needs many rank-1 layers to build up."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "$A$ has singular values $10, 4, 2, 1$. What is $\\lVert A - A_1\\rVert_2$?",
                     "answer": "4", "hint": "The first dropped singular value."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "Same $A$. What is $\\lVert A - A_2\\rVert_F^2$?",
                     "answer": "5", "hint": "$\\sigma_3^2 + \\sigma_4^2$."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "How many numbers does a rank-5 approximation of a $100 \\times 200$ matrix need?",
                     "answer": "1505", "hint": "$k(m + n + 1)$."},
                    {"id": "pm-4", "type": "math-matrix",
                     "question": "Give the best rank-1 approximation of $\\begin{bmatrix} 2 & 2 \\\\ -1 & 1 \\end{bmatrix}$ (use $\\sigma_1 = 2\\sqrt2$, $\\mathbf{u}_1 = (1, 0)$, $\\mathbf{v}_1 = \\tfrac{1}{\\sqrt2}(1, 1)$).",
                     "rows": 2, "cols": 2, "answer": [[2, 2], [0, 0]],
                     "hint": "$\\sigma_1\\mathbf{u}_1\\mathbf{v}_1^\\top$."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "A matrix has singular values $3$ and $1$. What fraction of the energy does its rank-1 approximation keep? (Give a decimal.)",
                     "answer": "0.9", "hint": "$9 / (9 + 1)$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `rank_k(A, k)`: the best rank-$k$ approximation from `np.linalg.svd(A, full_matrices=False)`.",
                     "initialCode": "import numpy as np\n\ndef rank_k(A, k):\n    # TODO: U[:, :k] @ diag(s[:k]) @ Vt[:k, :]\n    pass\n\nprint(np.round(rank_k(np.array([[2.0, 2.0], [-1.0, 1.0]]), 1), 6) + 0.0)",
                     "solution": "import numpy as np\n\ndef rank_k(A, k):\n    U, s, Vt = np.linalg.svd(np.asarray(A, dtype=float), full_matrices=False)\n    return U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]\n\nprint(np.round(rank_k(np.array([[2.0, 2.0], [-1.0, 1.0]]), 1), 6) + 0.0)",
                     "expected": "[[2. 2.]\n [0. 0.]]",
                     "tests": "import numpy as np\nassert np.allclose(rank_k([[2, 2], [-1, 1]], 1), [[2, 2], [0, 0]])\nassert np.allclose(rank_k([[5, 4], [4, 5]], 1), [[4.5, 4.5], [4.5, 4.5]])\nT = np.random.default_rng(0).normal(size=(8, 5))\nassert np.allclose(rank_k(T, 5), T), 'full rank reproduces the matrix'\nassert np.linalg.matrix_rank(rank_k(T, 2)) == 2\ns = np.linalg.svd(T, compute_uv=False)\nassert np.isclose(np.linalg.norm(T - rank_k(T, 2), 2), s[2])",
                     "hints": ["`U, s, Vt = np.linalg.svd(A, full_matrices=False)`.", "Rows of `Vt`, columns of `U`: `Vt[:k, :]`, `U[:, :k]`."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `choose_k(s, energy)`: the smallest $k$ such that the first $k$ singular values keep at least `energy` of $\\sum\\sigma_i^2$.",
                     "initialCode": "import numpy as np\n\ndef choose_k(s, energy=0.99):\n    # TODO: cumulative sum of s**2, divided by the total\n    pass\n\nprint(choose_k(np.array([10.0, 4.0, 2.0, 1.0]), 0.95))",
                     "solution": "import numpy as np\n\ndef choose_k(s, energy=0.99):\n    s = np.asarray(s, dtype=float)\n    frac = np.cumsum(s ** 2) / np.sum(s ** 2)\n    return int(np.searchsorted(frac, energy - 1e-12) + 1)\n\nprint(choose_k(np.array([10.0, 4.0, 2.0, 1.0]), 0.95))",
                     "expected": "2",
                     "tests": "import numpy as np\ns = np.array([10.0, 4, 2, 1])\nassert choose_k(s, 0.8) == 1 and choose_k(s, 0.95) == 2 and choose_k(s, 0.99) == 3 and choose_k(s, 1.0) == 4\nassert choose_k(np.array([3.0, 1.0]), 0.9) == 1, 'exactly 90% counts as reaching 90%'\nassert isinstance(choose_k(s, 0.9), int)",
                     "hints": ["`frac = np.cumsum(s**2) / np.sum(s**2)`.", "Find the first index where `frac >= energy` and add 1 (watch out for exact ties with floats)."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Why is the truncated SVD the right way to compress a matrix to rank $k$?",
                     "options": ["It's the fastest", "Eckart–Young: no other rank-$k$ matrix is closer in the spectral or Frobenius norm", "It keeps the largest entries", "It keeps the matrix square"], "correctAnswer": 1,
                     "explanation": "It's provably optimal, and its error is known from the dropped singular values."},
                    {"id": "pcon-2", "question": "The singular values of a dataset are $50, 30, 20, 0.4, 0.3, 0.3, 0.2, \\dots$ What does that suggest?",
                     "options": ["The data is essentially 3-dimensional plus small noise", "The data is random", "Keep every component", "The data has rank 1"], "correctAnswer": 0,
                     "explanation": "A sharp drop after 3 large values, then a flat tail: three real patterns and noise."},
                    {"id": "pcon-3", "question": "What makes LoRA cheap?",
                     "options": ["It trains a rank-$r$ update $BA$ with $r(d + k)$ numbers instead of all $dk$ weights", "It deletes layers", "It uses smaller learning rates", "It only works for images"], "correctAnswer": 0,
                     "explanation": "The same $k(m + n)$ counting as image compression."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? (Select all.)",
             "options": ["The truncated SVD $A_k$ is the best rank-$k$ approximation in the Frobenius norm", "$\\lVert A - A_k\\rVert_2 = \\sigma_{k+1}$", "The best rank-$k$ approximation keeps the $k$ largest entries of $A$", "Every rank-1 matrix is an outer product $\\mathbf{u}\\mathbf{v}^\\top$", "Keeping more singular values can make the approximation worse"],
             "correctAnswer": [0, 1, 3],
             "explanation": "Entries aren't patterns, and the error never grows with $k$."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "A matrix has singular values $8, 3, 1$. What is $\\lVert A - A_1\\rVert_2$?",
             "correctAnswer": "3",
             "explanation": "The first dropped singular value, $\\sigma_2$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "A rank-$k$ approximation of an $m \\times n$ matrix can be stored with $k(m + n + 1)$ numbers.",
             "options": ["True", "False"], "correctAnswer": 0,
             "explanation": "True: $k$ columns of $U$, $k$ rows of $V^\\top$, $k$ singular values."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "Singular values $8, 3, 1$. What is $\\lVert A - A_1\\rVert_F^2$?",
             "correctAnswer": "10",
             "explanation": "$3^2 + 1^2 = 10$."},
            {"id": "q5", "type": "mcq", "dimension": "Practical",
             "question": "What is the core idea of LoRA for fine-tuning large models?",
             "options": ["Learn a low-rank update $\\Delta W = BA$ instead of changing every weight", "Remove the smallest weights", "Train on fewer examples", "Replace attention with convolutions"], "correctAnswer": 0,
             "explanation": "A rank-$r$ update needs $r(d + k)$ numbers, a tiny fraction of $dk$."},
            {"id": "q6", "type": "matrix", "dimension": "Numerical", "rows": 2, "cols": 2,
             "question": "Give the best rank-1 approximation of $\\begin{bmatrix} 5 & 0 \\\\ 0 & 2 \\end{bmatrix}$.",
             "correctAnswer": [[5, 0], [0, 0]],
             "explanation": "Its SVD is itself: keep $\\sigma_1 = 5$ with $\\mathbf{u}_1 = \\mathbf{v}_1 = \\mathbf{e}_1$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This rank-$k$ reconstruction raises a shape error (or gives nonsense for square matrices). What's the bug?",
             "code": "import numpy as np\nU, s, Vt = np.linalg.svd(A, full_matrices=False)\nAk = U[:, :k] @ np.diag(s[:k]) @ Vt[:, :k]",
             "options": ["The right singular vectors are the **rows** of `Vt`: use `Vt[:k, :]`", "Use `s[k:]`", "Use `U[:k, :]`", "Use `full_matrices=True`"], "correctAnswer": 0,
             "explanation": "`Vt` holds $\\mathbf{v}_i^\\top$ as rows, so the first $k$ of them are `Vt[:k, :]`."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "The singular values of a sensor dataset drop from 120, 85, 60 to a long flat tail around 0.5. Before training a model, what might you do?",
             "options": ["Project the data onto the top 3 singular directions (PCA): keep the structure, drop the noise", "Keep all directions; small ones are the most informative", "Delete the 3 largest components", "Nothing; singular values say nothing about data"], "correctAnswer": 0,
             "explanation": "Three strong patterns plus noise: a rank-3 summary keeps nearly all the signal."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for compressing an image with the SVD.",
             "items": ["Store $U_k$, $\\boldsymbol{\\sigma}_k$, $V_k^\\top$ and rebuild $A_k$ when needed", "Choose $k$ from the energy curve (e.g. 99%)", "Compute the thin SVD of the pixel matrix", "Check that $k(m + n + 1) < mn$"],
             "correctAnswer": [2, 1, 3, 0],
             "explanation": "SVD, choose $k$, check the budget, store."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"What is a low-rank approximation, and why is the SVD the right tool for it?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Approximating a matrix by a sum of $k$ rank-1 patterns, needing $k(m + n + 1)$ numbers",
                               "Eckart–Young: the truncated SVD is optimal, with error given by the dropped singular values",
                               "A use: compression, PCA, denoising, recommenders / matrix completion, or LoRA"],
             "explanation": "Definition, optimality, and an application."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Compress the stall sign.** The sign is generated by `make_sign()` (a 32 × 32 brightness matrix, given). Build the tools a compression app needs, then use the same idea to clean up noisy data.\n\n1. `rank_k(A, k)` and `storage(m, n, k)`, checked against Eckart–Young.\n2. `choose_k(s, energy)` and `compress(img, energy)`: the smallest rank keeping 99% of the energy, and how much space it saves.\n3. `error_curve(A)` from the singular values alone (this is the data you'd plot), and `denoise(noisy, k)`: recover a rank-2 signal from noise.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Best rank-k approximation", "description": "Truncated SVD with exactly the errors Eckart–Young predicts.", "tests": M1_TESTS},
                {"id": "m2", "title": "Choose the rank", "description": "Pick $k$ by energy and report the storage saved.", "tests": M2_TESTS},
                {"id": "m3", "title": "Error curve and denoising", "description": "The whole error-vs-$k$ curve from singular values, and low-rank denoising.", "tests": M3_TESTS},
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
