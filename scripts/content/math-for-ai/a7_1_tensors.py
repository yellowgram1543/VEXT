"""
Generates A7.1 "Tensors, Broadcasting and Einsum" (in our own words).

Run from the repo root:
    python3 scripts/content/math-for-ai/a7_1_tensors.py
Check with scripts/content/verify_chapter.py.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from chapter_kit import *  # noqa: E402,F403

import numpy as np

MODULE, SLUG = "math-for-ai", "01-tensors-and-einsum"

# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
assert 32 * 3 * 224 * 224 == 4816896 and near(4816896 * 4 / 1e6, 19.3, 0.05)
assert np.arange(24).reshape(2, 3, 4)[1, 2, 3] == 23 == 1 * 12 + 2 * 4 + 3
M = np.array([[1, 2, 3], [4, 5, 6]])
assert M.T.tolist() == [[1, 4], [2, 5], [3, 6]] and M.reshape(3, 2).tolist() == [[1, 2], [3, 4], [5, 6]]
assert (np.array([[10], [20]]) + np.array([1, 2, 3])).tolist() == [[11, 12, 13], [21, 22, 23]]
_p, _y = np.array([[1.0], [2], [3]]), np.array([1.0, 2, 3])
assert (_p - _y).shape == (3, 3) and near(((_p - _y) ** 2).mean(), 1.33)
assert np.einsum("ij,j->i", [[1, 2], [3, 4]], [5, 6]).tolist() == [17, 39] and np.einsum("i,j->ij", [1, 2], [3, 4]).tolist() == [[3, 4], [6, 8]]
assert 10 * 1000 * 5 + 10 * 5 * 500 == 75000 and 1000 * 5 * 500 + 10 * 1000 * 500 == 7500000
assert 8 * 128 * 128 * 64 == 8388608

# ---------------------------------------------------------------------------
# A real experiment: the silent (n, 1) - (n,) bug
# ---------------------------------------------------------------------------


def train(wrong, seed, n=200, steps=300):
    r = np.random.default_rng(seed)
    X = np.c_[np.ones(n), r.normal(size=(n, 3))]
    y = X @ [2.0, 1.5, -1.0, 0.5] + 0.5 * r.normal(size=n)
    w = np.zeros((4, 1))
    for _ in range(steps):
        pred = X @ w                                             # shape (n, 1)
        error = pred - y if wrong else pred - y[:, None]         # (n, n) or (n, 1)
        w -= 0.1 * 2 * X.T @ error.mean(axis=1, keepdims=True) / n     # the gradient of the mean of error ** 2
    clean = y - (X @ w)[:, 0]
    return 1 - clean.var() / y.var(), w[:, 0], (error ** 2).mean()


BUG = {k: [np.round(np.mean([train(k, s)[0] for s in range(10)]), 2), np.round(train(k, 0)[1], 2)] for k in (False, True)}
print("R2 right and wrong", BUG)
assert BUG[False][0] > 0.9 and abs(BUG[True][0]) < 0.01 and np.abs(BUG[True][1][1:]).max() < 0.01

TRACE = """shape = (2, 3, 4)
strides = (3 * 4, 4, 1)
index = (1, 2, 3)
parts = [i * s for i, s in zip(index, strides)]
place = sum(parts)"""

CODE_SHAPES = """import numpy as np
A = np.arange(6).reshape(2, 3)
print('A:'); print(A)
print('transpose (rows become columns):'); print(A.T)
print('reshape(3, 2) (only cut differently):'); print(A.reshape(3, 2))

print('\\nbroadcasting:')
for a, b in (((4, 3), (3,)), ((4, 1), (1, 3)), ((5, 1), (5,)), ((8, 1, 6), (7, 1)), ((4, 3), (4,))):
    try:
        print(f'{str(a):<10} + {str(b):<7} -> {(np.zeros(a) + np.zeros(b)).shape}')
    except ValueError:
        print(f'{str(a):<10} + {str(b):<7} -> does not fit')"""

CODE_BUG = """import numpy as np
rng = np.random.default_rng(0)
X = np.c_[np.ones(200), rng.normal(size=(200, 2))]
y = X @ np.array([2.0, 1.5, -1.0]) + 0.3 * rng.normal(size=200)       # shape (200,)

for name, target in (('y with shape (200,)  ', y), ('y with shape (200, 1)', y[:, None])):
    w = np.zeros((3, 1))
    for step in range(200):
        prediction = X @ w                                            # shape (200, 1)
        error = prediction - target                                   # which shape does this get?
        w -= 0.1 * 2 * X.T @ error.mean(axis=1, keepdims=True) / 200
    print(f'{name}: error has the shape {str(error.shape):<10}  weights {w[:, 0].round(2)}')
print('true weights:', [2.0, 1.5, -1.0], '  mean of y:', y.mean().round(2))"""

CODE_EINSUM = """import numpy as np
rng = np.random.default_rng(0)
A, B, v = rng.integers(0, 5, (2, 3)), rng.integers(0, 5, (3, 4)), np.array([1, 2, 3])

checks = {
    'ij->ji      transpose': (np.einsum('ij->ji', A), A.T),
    'ij->        sum of everything': (np.einsum('ij->', A), A.sum()),
    'ij->j       sum of each column': (np.einsum('ij->j', A), A.sum(axis=0)),
    'ij,j->i     matrix times vector': (np.einsum('ij,j->i', A, v), A @ v),
    'ij,jk->ik   matrix times matrix': (np.einsum('ij,jk->ik', A, B), A @ B),
    'i,j->ij     every product': (np.einsum('i,j->ij', v, v), np.outer(v, v)),
    'ij,ij->i    row by row': (np.einsum('ij,ij->i', A, A), (A * A).sum(axis=1)),
}
for name, (a, b) in checks.items():
    print(f'{name:<34} the same as the usual way: {np.array_equal(a, b)}')

# the heart of a transformer: how well does each of 5 questions fit each of 7 keys, for a batch of 2 texts?
Q, K = rng.normal(size=(2, 5, 8)), rng.normal(size=(2, 7, 8))
print('bqd,bkd->bqk gives the shape', np.einsum('bqd,bkd->bqk', Q, K).shape)"""

CODE_LIB = """import time
import numpy as np
rng = np.random.default_rng(0)

# 1. the order decides: the same product, calculated in two ways
A, B, C = rng.random((10, 2000)), rng.random((2000, 5)), rng.random((5, 2000))
t = {}
for name, f in (('(AB)C', lambda: (A @ B) @ C), ('A(BC)', lambda: A @ (B @ C))):
    start = time.perf_counter()
    for _ in range(3):
        result = f()
    t[name] = time.perf_counter() - start
print('(AB)C is at least 10 times faster than A(BC):', t['(AB)C'] * 10 < t['A(BC)'])

# 2. let NumPy look for the order
path, report = np.einsum_path('ij,jk,kl->il', A, B, C, optimize='optimal')
print('best order:', path[1:], '  (first the arrays 0 and 1, then the rest)')

# 3. names for the axes and a check at the entrance: the cheapest insurance there is
def attention(queries, keys, values):
    b, q, d = queries.shape
    b2, k, d2 = keys.shape
    assert (b, d) == (b2, d2) and values.shape[:2] == (b, k), f'{queries.shape} {keys.shape} {values.shape}'
    scores = np.einsum('bqd,bkd->bqk', queries, keys) / np.sqrt(d)
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)                        # keepdims: (b, q, 1) fits (b, q, k)
    return np.einsum('bqk,bkv->bqv', weights, values)

out = attention(rng.normal(size=(2, 5, 8)), rng.normal(size=(2, 7, 8)), rng.normal(size=(2, 7, 3)))
print('attention gives the shape', out.shape)
try:
    attention(rng.normal(size=(2, 5, 8)), rng.normal(size=(2, 7, 6)), rng.normal(size=(2, 7, 3)))
except AssertionError as error:
    print('caught immediately:', error)"""

_g = lambda label, value=0, mark=False: {"value": value, "label": str(label), "highlight": mark}
BROAD = [[_g("+")] + [_g(v, 1) for v in (1, 2, 3)], [_g(10, 1)] + [_g(v, 2) for v in (11, 12, 13)], [_g(20, 1)] + [_g(v, 2) for v in (21, 22, 23)]]
ERR = [[_g("p − y")] + [_g(f"y={v}", 1) for v in (1, 2, 3)]] + [[_g(f"p={a}", 1)] + [_g(a - b, 2 if a == b else 0, a == b) for b in (1, 2, 3)] for a in (1, 2, 3)]

UNDERSTAND = [
    story("The Egg Boxes", r"""The helper is learning how to stack egg boxes. "One egg," says Meena, "is an egg. Six in a row are a row. Five rows are a tray. Ten trays are a box. And twenty boxes are a delivery."

"And where's the egg that broke yesterday?"

"Box 3, tray 7, row 2, place 5." She doesn't even look up. "Four numbers. Always in the same order."

In the evening, the helper sits at the laptop. His first program for a neural network runs without any error message. But it always predicts the same value, whatever goes in. He's been looking for the mistake for four hours.

The niece looks over his shoulder. She prints two lines: `(200, 1)` and `(200,)`.

"There's your broken egg," she says. "You've subtracted 200 rows with one egg each from *one* row with 200 eggs. The computer was too polite to complain. It simply subtracted *every* egg from *every* egg." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
Neural networks calculate with tables that have three, four or five directions. Whoever can handle their shapes writes in one line what others need a page for, and finds mistakes in minutes instead of hours. Five parts:

1. **Axes and shapes:** from a number to a tensor.
2. **How a tensor lies in the memory,** and why `reshape` isn't a transpose.
3. **Broadcasting:** calculating with shapes that don't match. Practical, and dangerous.
4. **Einsum:** one notation for every product in this course.
5. **What does it cost?** The same result, 100 times faster.

You need matrix multiplication (A1.2), and a bit of gradient descent (A6.1) for the example with the mistake. A good place for a break is after part 3."""),
    callout("u-tensor", "definition", "Part 1: Axes", r"""
A **[[tensor]]** is a table of numbers with any number of directions. Each direction is called an **[[axis]]**. The **[[shape]]** says how long each axis is:

- One number: shape `()`, no axis. *One egg.*
- A vector: shape `(6,)`, one axis. *A row.*
- A matrix: shape `(5, 6)`, two axes. *A tray with 5 rows of 6.*
- Three axes: `(10, 5, 6)`. *A box with 10 trays.*

You read a shape from the outside to the inside: 10 trays, *each* with 5 rows, *each* with 6 eggs. The number of eggs is the product: $10 \cdot 5 \cdot 6 = 300$.

(In physics, "tensor" means more than that: there, it also matters how the numbers change when you turn the axes. In machine learning, it's simply the word for a table with several axes.)"""),
    worked("u-we-shapes", "Reading the shapes of real data", [
        ("A colour picture", r"`(3, 224, 224)`: three colours, each with 224 rows and 224 columns."),
        ("A batch of pictures", r"Networks calculate with many examples at once: `(32, 3, 224, 224)`. That's $32 \cdot 3 \cdot 224 \cdot 224 \approx 4.8$ million numbers, about 19 megabytes with 4 bytes each."),
        ("Texts", r"`(8, 128, 512)`: 8 texts, 128 words each, 512 numbers for each word."),
        ("What does position [2, 5] mean?", r"In the text tensor: text number 2, word number 5. What's left is an axis with 512 numbers: the vector of this word."),
        ("The most important habit", r"Write the *names* of the axes beside them: *(batch, word, feature)*. The numbers alone tell you nothing.")],
        "When something goes wrong in a neural network, the first line you write is print(x.shape). Professionals do exactly the same."),
    viz("u-viz-flow", "Texts on their way through a small network", "tensor-shape", {"steps": [
        {"label": "Word numbers: (text, word)", "shape": [8, 128]}, {"label": "Word vectors: (text, word, feature)", "shape": [8, 128, 512]},
        {"label": "Mean over the words: (text, feature)", "shape": [8, 512]}, {"label": "Scores: (text, class)", "shape": [8, 5]}],
        "instructions": "Watch which axis appears and which one disappears. When you take a mean or a sum over an axis, exactly this axis is gone. The batch axis (8 texts) stays until the end: each text gets its own answer."}),
    quick("u-qc-shape", "A tensor has the shape (4, 5, 6). You take the sum over the *middle* axis. How many numbers does the result have?", "24", r"The axis with the length 5 disappears: the shape is $(4, 6)$, so $4 \cdot 6 = 24$ numbers."),

    callout("u-memory", "definition", "Part 2: In the memory, everything is one long line", r"""
The computer's memory has only one direction. So a tensor lies there as *one long row*: first everything from box 0, then everything from box 1. Within a box, tray by tray, and within a tray, row by row. The *last* axis runs fastest.

To find a number, you need the **[[strides]]**: how many places do I have to go on if I take one step along an axis? For the shape $(2, 3, 4)$:

- one step along the last axis: $1$ place
- one step along the middle one: $4$ places (a whole row)
- one step along the first one: $3 \cdot 4 = 12$ places (a whole tray)

$$\text{place} = i_0 \cdot 12 + i_1 \cdot 4 + i_2 \cdot 1$$"""),
    worked("u-we-stride", "Where does the number lie?", [
        ("The shape", r"$(2, 3, 4)$. The strides: $(12, 4, 1)$."),
        ("Position [1, 2, 3]", r"$1 \cdot 12 + 2 \cdot 4 + 3 \cdot 1 = 23$. That's the last one of 24 numbers (we count from 0). Right!"),
        ("Position [0, 1, 0]", r"$0 + 4 + 0 = 4$. The first number of the second row."),
        ("The other way round: place 17", r"$17 = 1 \cdot 12 + 5$, and $5 = 1 \cdot 4 + 1$. So position $[1, 1, 1]$."),
        ("Why should I care?", r"Because `reshape` and `transpose` usually don't move any number at all. They only change shape and strides. That's why they cost practically nothing.")],
        "This also explains why it's faster to go through a matrix row by row: neighbours in the row are neighbours in the memory."),
    callout("u-reshape", "warning", "Reshape isn't a transpose", r"""
Take $\begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix}$ with the shape $(2, 3)$. You need $(3, 2)$. There are two ways, and they give *different* results:

- **Transpose:** rows become columns. $\begin{bmatrix} 1 & 4 \\ 2 & 5 \\ 3 & 6 \end{bmatrix}$
- **Reshape:** the long line $1, 2, 3, 4, 5, 6$ is only cut differently. $\begin{bmatrix} 1 & 2 \\ 3 & 4 \\ 5 & 6 \end{bmatrix}$

Both have the "right" shape, so there's no error message. If the rows were customers and the columns features, then after the wrong reshape, customer 0's feature stands next to customer 1's. The model trains on mixed-up data, and only learns badly.

**The rule:** `reshape` is only for *splitting* or *joining* neighbouring axes: $(8, 128, 512) \to (1024, 512)$, "all words one below the other". To *swap* axes, use `transpose`."""),

    callout("u-broadcast", "definition", "Part 3: Broadcasting", r"""
You want to subtract the mean of each column from a matrix $(100, 3)$. The means have the shape $(3,)$. Strictly speaking, they don't fit. NumPy and PyTorch help: they *imagine* the smaller one repeated as often as necessary. That's called **[[broadcasting]]**. The rules:

1. Write the two shapes one below the other, *flush right*.
2. If axes are missing on the left, add ones.
3. Compare column by column: both the same → fine. One of them is 1 → it's stretched. Otherwise → error.

```
(100, 3)         (4, 1)         (4, 3)
(     3)         (1, 3)         (   4)
--------         ------         ------
(100, 3)         (4, 3)         error: 3 and 4
```"""),
    viz("u-viz-broad", "Shape (2, 1) plus shape (3,): both are stretched", "grid", {"rows": 3, "cols": 4, "showLabels": True, "colorScale": {"min": 0, "max": 2, "startColor": "#ffffff", "endColor": "#D9A5E8"}, "cells": BROAD}),
    worked("u-we-broadcast", "Three cases, step by step", [
        ("(5, 4) and (4,)", r"Flush right: 4 and 4 are the same. On the left, a 1 is added and stretched to 5. Result: $(5, 4)$. The vector is applied to *each row*."),
        ("(5, 4) and (5,)", r"Flush right: 4 and 5. Error! Do you want to apply it to each *column*? Then make $(5, 1)$ out of it: `v[:, None]`."),
        ("(8, 1, 6) and (7, 1)", r"Becomes $(1, 7, 1)$. Column by column: 8 and 1 → 8, 1 and 7 → 7, 6 and 1 → 6. Result: $(8, 7, 6)$."),
        ("Adding an axis", r"`v[:, None]` adds an axis of length 1. No number is copied, it only changes how the vector is standing."),
        ("Keeping an axis", r"`x.sum(axis=1)` turns $(5, 4)$ into $(5,)$. With `keepdims=True`, it stays $(5, 1)$, and dividing by it fits immediately.")],
        "A (5,) is neither standing nor lying. In broadcasting, it always counts as LYING, as a row. That's the source of the most famous bug of all."),
    callout("u-bug", "warning", "The most expensive polite gesture", r"""
The model returns predictions with the shape $(n, 1)$. The true values have the shape $(n,)$. You calculate `error = p - y`, and then `(error ** 2).mean()`.

By the rules: $(n, 1)$ and $(1, n)$ become $(n, n)$. *Every* prediction is subtracted from *every* true value. No error message. A number comes out. It even falls during training!"""),
    viz("u-viz-bug", "Perfect predictions p = 1, 2, 3. Only the diagonal should count", "grid", {"rows": 4, "cols": 4, "showLabels": True, "colorScale": {"min": 0, "max": 2, "startColor": "#ffffff", "endColor": "#D9A5E8"}, "cells": ERR}),
    worked("u-we-bug", "What does the model learn from it?", [
        ("Three examples", r"The predictions are perfect: $1, 2, 3$. The truth: $1, 2, 3$. The error should be $0$."),
        ("What's calculated", r"The mean of the squares of all 9 differences: $\frac{0 + 1 + 4 + 1 + 0 + 1 + 4 + 1 + 0}{9} \approx 1.33$."),
        ("What would the best prediction be?", r"Each prediction is compared with *all* the true values. So the best one is always the mean of all of them: $2$. For everybody!"),
        ("Our experiment", rf"Linear regression, 200 examples. With the right shapes: $R^2 = {BUG[False][0]}$. With the mistake: $R^2 = {abs(BUG[True][0]):.0f}$. The weights of all the features are 0, and only the intercept is left."),
        ("The remedy", r"`p[:, 0] - y` or `p - y[:, None]`. And before every loss function: `assert p.shape == y.shape`.")],
        "If a model always predicts the same value, check the shapes first. In a surprisingly large number of cases, that's it."),
    predict("u-prediction-none", "You have a matrix $X$ with the shape (100, 3), and want to divide each ROW by its own sum. What do you write?", ["`X / X.sum(axis=1)`", "`X / X.sum(axis=0)`", "`X / X.sum()`", "`X / X.sum(axis=1, keepdims=True)`"], 3,
        "`X.sum(axis=1)` has the shape (100,), and this doesn't fit (100, 3): 3 and 100 collide. With `keepdims=True`, it's (100, 1), and each row gets its own divisor. Be careful with square matrices: with (3, 3) and (3,), the first version would run without an error, and divide the *columns*!"),

    callout("u-einsum", "definition", "Part 4: Einsum, one language for everything", r"""
Matrix times vector, trace, scalar product, attention: for each of them, there's a function of its own, and with each one, you have to think about which axis goes where. **[[Einsum]]** says it with letters. Every axis gets a letter:

$$C_{ik} = \sum_j A_{ij} B_{jk} \qquad \longrightarrow \qquad \texttt{einsum('ij,jk->ik', A, B)}$$

Three rules are enough:

1. **Before the arrow:** a letter for each axis of each input.
2. **The same letter means:** go along these axes *together*, and multiply.
3. **Whatever is missing after the arrow is summed up.**

Albert Einstein was tired of writing sum signs, and simply left them out in 1916: if an index appears twice, it's summed. Hence the name."""),
    worked("u-we-einsum", "The first einsum by hand", [
        ("The task", r"`'ij,j->i'` with $A = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$ and $v = (5, 6)$."),
        ("Read it", r"$i$ stays, so there's one result per row. $j$ is missing on the right, so it's summed."),
        ("For i = 0", r"$j = 0$: $1 \cdot 5$. $j = 1$: $2 \cdot 6$. Sum: $17$."),
        ("For i = 1", r"$3 \cdot 5 + 4 \cdot 6 = 39$."),
        ("The result", r"$(17, 39)$: matrix times vector. And what would `'ij,j->ij'` be? The same products *without* summing: $\begin{bmatrix} 5 & 12 \\ 15 & 24 \end{bmatrix}$.")],
        "Imagine one for loop per letter. Inside the innermost loop: multiply, and add to the place that's on the right of the arrow. Einsum is nothing else."),
    compare("u-table-einsum", "A small dictionary", ["Formula", "What it does", "The usual way"], [
        ["ij->ji", "transpose", "A.T"], ["ii->", "trace (A3.1)", "np.trace(A)"], ["i,i->", "scalar product (A2.2)", "a @ b"], ["i,j->ij", "every product with every other", "np.outer(a, b)"],
        ["ij,jk->ik", "matrix product", "A @ B"], ["ij,ij->i", "scalar product row by row", "(A * B).sum(1)"], ["bij,bjk->bik", "the same for each example of a batch", "A @ B"], ["i,ij,j->", "quadratic form", "x @ A @ x"]]),
    worked("u-we-attention", "The heart of a transformer in one line", [
        ("The situation", r"8 texts. In each of them, there are 128 *questions* and 128 *keys*, each a vector with 64 numbers. We want to know: how well does each question fit each key *of the same text*?"),
        ("Give names", r"Questions: $(b, q, d)$. Keys: $(b, k, d)$. Wanted: $(b, q, k)$."),
        ("Write it down", r"`einsum('bqd,bkd->bqk', Q, K)`. Finished."),
        ("Check it", r"$b$ appears everywhere: text by text. $d$ disappears: it's a scalar product. $q$ and $k$ stay: every question with every key."),
        ("The alternative", r"`Q @ K.transpose(0, 2, 1)`. It does the same, but you have to think for a moment about whether 1 and 2 are the right numbers.")],
        "You'll meet exactly this line again in Part D. You already understand it now."),

    callout("u-cost", "definition", "Part 5: What does it cost?", r"""
The price of an einsum with two inputs is easy to read: **multiply the lengths of all the *different* letters.** There's one loop per letter!

- `ij,jk->ik` with $(10, 1000)$ and $(1000, 5)$: $10 \cdot 1000 \cdot 5 = 50{,}000$ multiplications.
- `bqd,bkd->bqk` with $b = 8$, $q = k = 128$, $d = 64$: $8 \cdot 128 \cdot 128 \cdot 64 \approx 8.4$ million.

Notice the $q \cdot k$: a text that's twice as long costs *four times* as much. That's the famous weakness of transformers with long texts, and you can see it in the formula.

With *three or more* inputs, the order decides, too."""),
    worked("u-we-order", "The same result, 100 times cheaper", [
        ("The task", r"$A \cdot B \cdot C$ with the shapes $(10, 1000)$, $(1000, 5)$, $(5, 500)$. The result is $(10, 500)$."),
        ("First (AB)", r"$10 \cdot 1000 \cdot 5 = 50{,}000$, result $(10, 5)$. Then times $C$: $10 \cdot 5 \cdot 500 = 25{,}000$. Together: $75{,}000$."),
        ("First (BC)", r"$1000 \cdot 5 \cdot 500 = 2.5$ million, result $(1000, 500)$. Then: $10 \cdot 1000 \cdot 500 = 5$ million. Together: $7.5$ million."),
        ("Compare", r"The same numbers come out (matrix multiplication is associative, A1.2), but one way is $100$ times as expensive."),
        ("The rule of thumb", r"Do whatever makes the intermediate result *small* first. If there's a vector at the end, always calculate from there: $A(Bv)$, never $(AB)v$.")],
        "That's also why backpropagation goes backwards (A4.7): at the end, there's a single number, so all the intermediate results remain small vectors."),
    viz("u-viz-order", "The bottleneck decides", "function-plot", {
        "x": {"min": 1, "max": 200, "label": "width of the bottleneck between B and C"}, "y": {"min": 0, "max": 120, "label": "million multiplications"},
        "params": [{"name": "n", "min": 100, "max": 450, "step": 10, "value": 300, "label": "size of the outer axes"}],
        "functions": [{"expr": "2*n*n*x/1000000", "label": "first A·B, then C", "color": PURPLE}, {"expr": "(n*n*x+n^3)/1000000", "label": "first B·C, then A", "color": ORANGE}],
        "points": [{"x": "8", "y": "2*n*n*8/1000000", "label": "width 8", "color": PURPLE}],
        "instructions": "We calculate A·B·C: A is square (n × n), B is narrow (n × r), and C is flat (r × n). As long as r is small, it's much cheaper to go through the bottleneck. LoRA uses exactly this when large language models are adapted: instead of a large matrix, two narrow ones."}),
    counter("u-counter", "No error message, so the shapes are right",
        "My program runs, and the result has the shape that I expected. So the calculation is right.",
        "The shape can be right by accident. A reshape instead of a transpose gives the right shape with mixed-up numbers. With square matrices, every mistake with an axis goes unnoticed. And a batch size of 1 hides broadcasting bugs, because 1 fits everything. So test with sizes that are all DIFFERENT, for example a batch of 2, 3 words, 5 features. Then a mistake nearly always leads to an error message. And calculate one single number by hand."),
    fill("u-fill", "Your turn: shapes and letters", [
        r"$X$ has the shape $(6, 1, 4)$, and $Y$ has $(5, 1)$.",
        (r"$X + Y$ has the shape $(6, \;?, 4)$", "5"),
        r"A tensor with the shape $(3, 4, 5)$ lies in the memory.",
        (r"The stride of the first axis is $\;?$", "20"),
        (r"Position $[1, 2, 3]$ lies at place $\;?$", "33"),
        r"`einsum('ij,jk->ik')` with the shapes $(4, 7)$ and $(7, 2)$.",
        (r"How many multiplications? $\;?$", "56")],
        r"$(5, 1)$ becomes $(1, 5, 1)$. The strides are $(20, 5, 1)$: $20 + 10 + 3 = 33$. And $4 \cdot 7 \cdot 2 = 56$."),
    compare("u-table", "Everything at a glance", ["Tool", "What for", "Danger"], [
        ["reshape", "split or join neighbouring axes", "isn't a transpose"], ["transpose", "swap axes", "the strides are no longer in order: afterwards sometimes slower"], ["None, keepdims", "add or keep an axis of length 1", "forgetting it"], ["broadcasting", "calculate with shapes that nearly fit", "(n, 1) minus (n,)"], ["einsum", "every product and every sum", "wrong order with three or more inputs"]]),
    pitfall("u-pitfall-axis", "`X.mean(axis=0)` gives me the mean of row 0.",
        "`axis=0` doesn't mean \"take row 0\", but \"make axis 0 *disappear*\". With the shape (100, 3), the 100 disappears, and three numbers are left: the mean of each *column*. So always ask: which axis should be gone afterwards? In einsum, you see it immediately: `'ij->j'`."),
    pitfall("u-pitfall-squeeze", "I always write `squeeze()` so that the ones disappear, and everything fits.",
        "`squeeze()` removes *all* axes of length 1, including the batch axis, if there happens to be only one example in it! For months, everything works, and then the last batch of an evening has size 1, and the program crashes or, worse, goes on calculating wrongly. Always say which axis: `x.squeeze(-1)` or `x[:, 0]`."),
    deeper("u-deeper", "Views, gradients of an einsum, and the best order", r"""
**A view, not a copy.** `transpose`, slices and (usually) `reshape` give you a new description of *the same* memory: shape, strides and a starting point. So `B = A.T; B[0, 0] = 99` also changes `A`. Even broadcasting is only a trick with strides: an axis with the stride 0 reads the same number again and again. (`np.broadcast_to` shows this.) After a transpose, the numbers no longer lie in order. A reshape then has to copy, and PyTorch's `view` refuses with an error message: that's the famous "call .contiguous()".

**The gradient of an einsum** is an einsum again. Let $L$ be the loss and $\bar C = \frac{\partial L}{\partial C}$. For $C_{ik} = \sum_j A_{ij} B_{jk}$:

$$\bar A_{ij} = \sum_k \bar C_{ik}\, B_{jk} \qquad \texttt{'ik,jk->ij'}$$

The recipe for each input: swap its letters with those of the output. In matrix notation, that's $\bar A = \bar C B^\top$, exactly the rule from A4.6, only this time without having to remember where the transpose sign goes. If a letter only occurs in this input (it was summed there), the gradient is repeated along this axis: broadcasting. That's why the two are *opposites*: **the gradient of a broadcast is a sum, and the gradient of a sum is a broadcast.** Every framework relies on this when it brings the gradients back to the right shape.

**The best order.** For a chain of matrices, dynamic programming finds the optimum in $O(n^3)$: $m_{ij} = \min_k\, (m_{ik} + m_{k+1,j} + d_i d_{k+1} d_{j+1})$. You'll build that in the Apply stage. For *general* networks of tensors, the problem is NP-hard. Libraries such as `opt_einsum` then use greedy heuristics. In the simulation of quantum computers, finding the order is often half of the work: a good one saves a factor of millions.

**Why the letters are more than convenience.** With a transformation of the basis, some axes change with $P$, and others with $P^{-1}$. In physics, one kind of index is written at the top and the other at the bottom, and only *one of each* may be summed. Then the result doesn't depend on the basis: that's the actual definition of a tensor. In machine learning, this is nearly always ignored, and nearly always, no harm is done."""),
    case_study(r"""**Attention.** In a transformer, words are turned into tensors with the shape (batch, heads, words, features). In nearly every implementation, there's a `reshape` directly followed by a `transpose`, in order to divide the features among the *heads*. If you swap the two, the program runs, and learns, only noticeably worse. Whoever understands part 2 of this chapter sees the mistake in the code.

**Named axes.** Because so many mistakes come from numbers such as "axis 1", libraries like *einops* write the names down: `rearrange(x, 'b (h d) w -> b h w d')`. It's the einsum idea, applied to reshaping. Many research groups now write nearly all of their models in this way.

**LoRA.** To adapt a language model with matrices of $4096 \times 4096$ (16.8 million numbers each), people don't learn a change to the entire matrix, but two narrow matrices of $4096 \times 8$ and $8 \times 4096$: 65,536 numbers, 256 times fewer. When calculating, you take care to go *through the bottleneck*: the order from part 5.

**In an interview,** a popular warm-up is: "Write the multi-head attention, and say the shape after each line." Whoever writes the letters beside it has already won half of the battle."""),
    summary(["A tensor is a table with several axes. The shape is read from the outside to the inside.",
             "In the memory, everything is one long line. The strides say how far one step along an axis goes.",
             "Reshape only cuts the line differently. Transpose swaps axes.",
             "Broadcasting: flush right, the same or 1. An axis of length 1 is stretched.",
             "(n, 1) minus (n,) becomes (n, n). Then the model only learns the mean.",
             "Einsum: the same letters go together, and what's missing on the right is summed.",
             "Costs: multiply the lengths of all the different letters. With several inputs, the order decides.",
             "Test with sizes that are all different, and compare the shapes before every loss."],
            [r"\text{place} = \sum_a i_a \cdot \text{stride}_a", r"C_{ik} = \textstyle\sum_j A_{ij} B_{jk}", r"(n, 1) - (n,) \to (n, n)"]),
]

REINFORCE = ([
    trace_block("r-trace", "From the position to the place in the memory", TRACE, ["2 boxes, 3 rows, 4 places.", "One step along the first axis skips 12 numbers.", "We're looking for box 1, row 2, place 3.", "Each step count times its stride.", "The sum: the last one of the 24 numbers."], [(3, "parts"), (4, "place")]),
    runnable("r-code-shapes", "Transpose, reshape, broadcast", CODE_SHAPES),
    runnable("r-code-bug", "The polite mistake, live", CODE_BUG),
    runnable("r-code-einsum", "The einsum dictionary, checked", CODE_EINSUM),
    runnable("r-code-lib", "The way you'd do it at work: order, checks, attention", CODE_LIB),
    spot("Find the flaw", [r"`X` has the shape $(100, 3)$. We calculate `m = X.mean(axis=0)` with the shape $(3,)$.", r"`X - m` has the shape $(100, 3)$: the mean of each column is subtracted.",
        r"To make each row have the length 1, we divide by `np.linalg.norm(X, axis=1)` with the shape $(100,)$, which is broadcast over the rows.", r"At the end, we check with `assert` that the shape is still $(100, 3)$."], 2,
        r"$(100, 3)$ and $(100,)$ don't fit: flush right, 3 and 100 collide, so there's an error message (fortunately!). You need $(100, 1)$, with `keepdims=True` or `[:, None]`. In line 2, it works, because $(3,)$ fits the *last* axis."),
    matching("What does the einsum calculate?", [("ij,ij->", "The sum of all the products at the same position"), ("ij->i", "The sum of each row"), ("bij,bj->bi", "Matrix times vector, for each example of the batch"), ("i,j->ij", "All the products of two vectors as a matrix"), ("ij,kj->ik", "A times the transpose of B")],
        "Which letters are on the left but not on the right? They're summed. That usually gives the answer away."),
    cards([("Shape (32, 10, 64): what does [3] have?", "The shape (10, 64): example number 3."), ("What are strides?", "How many places in the memory one step along each axis skips."), ("reshape or transpose for swapping two axes?", "transpose. reshape only cuts the long line differently."), ("(6, 1) plus (4,) gives ...?", "(6, 4)."),
           ("Why is (n, 1) minus (n,) dangerous?", "It becomes (n, n), without an error message, and the model learns only the mean."), ("What happens in einsum to a letter that's missing on the right?", "It's summed."), ("Costs of 'ij,jk->ik'?", "i times j times k multiplications."), ("What does keepdims=True do?", "The axis that was summed stays with the length 1, so that broadcasting fits.")]),
    explain("In 3–5 sentences, explain to a friend why a program with a wrong shape often runs without an error message.", "NumPy and PyTorch are helpful: if two shapes don't quite fit, they imagine the smaller one repeated. That's called broadcasting. If one of them has the shape (n, 1) and the other one (n,), each element of one is calculated with each element of the other, and a large square table is the result. The program doesn't know that you didn't want this, and the mean of the table is a normal number. That's why you should compare the shapes before every loss and test with sizes that are all different.",
            ["Broadcasting stretches shapes automatically", "(n, 1) and (n,) give (n, n)", "The result looks like a normal number", "Check shapes, and test with different sizes"]),
], practices([
    ("calculator", r"A tensor $T$ has the shape $(3, 4, 2)$ and contains the numbers $0, 1, \dots, 23$ in order. (a) Which number is at position $[2, 1, 0]$? (b) At which position is the number $13$? (c) You reshape to $(4, 6)$. At which position is the 13 now? (d) And after swapping the first two axes of $T$ (shape $(4, 3, 2)$)?",
     r"""**The strides** of $(3, 4, 2)$: $(8, 2, 1)$.

**(a)** $2 \cdot 8 + 1 \cdot 2 + 0 = 18$.

**(b)** $13 = 1 \cdot 8 + 5$, $5 = 2 \cdot 2 + 1$: position $[1, 2, 1]$.

**(c)** Strides of $(4, 6)$: $(6, 1)$. $13 = 2 \cdot 6 + 1$: position $[2, 1]$. The *place* in the memory hasn't changed.

**(d)** The first two positions are swapped: $[2, 1, 1]$. Here, the *name* changes, and no number moves: the strides are now $(2, 8, 1)$, and $2 \cdot 2 + 1 \cdot 8 + 1 = 13$ ✓.

If after (d) you looked at the numbers in the new order, you'd read $0, 1, 8, 9, 16, 17, 2, 3, \dots$: no longer one after the other. A following reshape would have to copy."""),
    ("calculator", r"Write these as an einsum, and give the number of multiplications: (a) for 50 customers with 20 features each, all the scalar products between the customers; (b) for a batch of 16 pictures $(16, 3, 32, 32)$, the mean of each colour per picture (without the division); (c) $x^\top A y$ with 1000 features each, for a whole batch of 64 pairs $(x, y)$ and *one* matrix $A$. For (c), also look for the cheaper order.",
     r"""**(a)** `'if,jf->ij'` with $X$ twice. $50 \cdot 50 \cdot 20 = 50{,}000$.

**(b)** `'bchw->bc'`. No multiplications, only $16 \cdot 3 \cdot 32 \cdot 32 = 49{,}152$ additions. Then divide by $1024$.

**(c)** `'bi,ij,bj->b'`. All at once: $64 \cdot 1000 \cdot 1000 = 64$ million places, with 2 multiplications each.

**Step by step:** first `'bi,ij->bj'`: $64 \cdot 1000 \cdot 1000 = 64$ million. Then `'bj,bj->b'`: $64 \cdot 1000 = 64{,}000$. Together: about $64$ million, so half of it. Nothing more can be gained here, because the matrix $A$ has to be read completely for each pair.

**The trap:** the order "first $x$ and $y$" gives `'bi,bj->bij'` with $64$ million *numbers in the memory*, half a gigabyte with 8 bytes each. The costs aren't only multiplications!"""),
    ("help", "A colleague shows you this code: `logits` has the shape (32, 10), `labels` has the shape (32, 1), and the accuracy is calculated with `(logits.argmax(axis=1) == labels).mean()`. The result is always about 0.1, although the loss is falling nicely. What's happening? How would you have found it in one minute?",
     r"""**What happens:** `argmax(axis=1)` gives the shape $(32,)$. `labels` has $(32, 1)$. The comparison is broadcast to $(32, 32)$: *every* prediction is compared with *every* label. With 10 equally frequent classes, two random ones are the same in about 10% of the cases. That's exactly the 0.1.

The model may be excellent. Only the *measurement* is broken.

**Found in one minute:** `print((logits.argmax(axis=1) == labels).shape)`. You expect 32 and see (32, 32).

Even without printing: 0.1 is the chance level with 10 classes. If the loss falls but the accuracy stays *exactly* at chance, the calculation of the accuracy is the first suspect.

**The remedy:** `labels[:, 0]`, and an assert. Best of all, once, in the function that loads the data: labels always leave it with the shape $(n,)$. Then no one has to think about it any more.

**A general trick:** test every metric with a case that you know. If you put in the labels themselves as the prediction, the accuracy must be 1.0. Here, it would have been about 0.1."""),
    ("help", "In a transformer, `x` has the shape (batch, words, 512) and is to be divided into 8 heads with 64 features each. Two suggestions: (1) `x.reshape(b, w, 8, 64).transpose(0, 2, 1, 3)`, (2) `x.reshape(b, 8, w, 64)`. Both give the shape (b, 8, w, 64). Which one is right, and what does the other one do?",
     r"""**(1) is right.** The last axis (512) is *split* into 8 × 64. That's allowed: a neighbouring axis is divided, and each word keeps its own numbers. Then the axes *words* and *heads* are swapped with a transpose.

**(2) cuts the long line differently.** Take $w = 128$. In the memory, 512 numbers of word 0 come first, then 512 of word 1, and so on. The first axis after the batch, "head 0", gets the first $w \cdot 64 = 8{,}192$ numbers. These are *all* 512 numbers of the first 16 words. So "head 0, word 0" contains the features 0–63 of word 0, "head 0, word 1" contains the features 64–127 *also of word 0*, and so on. Head 0 only sees the first 16 words, and head 1 only the next 16.

**The mean thing:** nothing crashes. During training, the network even learns *something*, because the linear layers before and after it can make up for part of the mess. It's only worse, and you'd look for the reason in the learning rate.

**How to test it:** `x = np.arange(...)` with small, different sizes, for example $b = 1, w = 3$, 2 heads, 2 features each. Then look at whether head 0 contains the numbers $0, 1, 4, 5, 8, 9$ (the first half of each word). Two minutes, and you're certain for ever."""),
    ("help", "**An open problem. There's no recipe this time.** You inherit a project with 3,000 lines of code for a neural network. Nobody has written down any shapes, there are `reshape(-1, 64)` and `squeeze()` everywhere, and the results are slightly worse than in the paper. You suspect a mistake with an axis somewhere. You have two days. How do you proceed? How do you find mistakes that don't cause any error message? And what do you change so that it doesn't happen again?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. Make the shapes visible (two hours).** Send one small batch through, and print name and shape at each layer. With sizes that are *all different and unusual*: batch 2, 7 words, vocabulary 11. Many silent mistakes now become loud, because nothing fits by accident any more.

**2. Tests that find silent mistakes (half a day).**

- *Batch independence:* the result for example 0 mustn't change if you replace example 1. If it does, axes are being mixed. This single test finds most of these mistakes.
- *Gradient test:* calculate the derivative of the output of example 0 with respect to all the inputs. It must be exactly 0 for the other examples. For a language model as well: word 5 mustn't depend on word 6.
- *Batch of size 1 against batch of size 4:* the same example must give the same result.
- *Exchange:* if you permute the examples, the outputs must be permuted in the same way.
- *Overfitting:* a batch with 8 examples must be learnable to 100%. If it isn't, something fundamental is broken.

**3. Suspects first.** Search for `squeeze()` without an argument, `reshape` with a `-1` in the middle, `transpose` directly before or after `reshape`, loss functions (compare the shapes), `mean()` without an axis, and masks that are broadcast.

**4. Compare with the original (if there is one).** The same weights, the same input, and compare layer by layer. The first layer that's different is it.

**5. So that it doesn't happen again.** Write the axes as a comment on every line that changes them. Einsum or named axes instead of numbers. An `assert` at the entrance of each large function. And the tests from step 2 run automatically with every change.

**What I wouldn't do:** rewrite everything. In two days, you'd produce new mistakes, and then nobody knows any more which ones are the old ones.

The batch-independence test is the pearl of this list: five lines, and it works with every network."""),
]))

PRACTICE = (maths([
    (r"How many numbers does a tensor with the shape $(5, 2, 3, 4)$ have?", "120", 0.001, r"The total number of elements in a tensor is the product of all its axis lengths."),
    (r"Shape $(4, 5, 6)$. What's the stride of the first axis?", "30", 0.001, r"In row-major (C-order) memory, an axis's stride is the product of all axis sizes to its right."),
    (r"The same shape. At which place in the memory is position $[1, 2, 3]$?", "45", 0.001, r"Compute the flat memory index as the dot product of the coordinates with the tensor's strides."),
    (r"The shapes $(7, 1)$ and $(1, 9)$ are added. How many numbers does the result have?", "63", 0.001, r"Apply NumPy broadcasting rules axis by axis (size 1 stretches to match the other), then multiply the resulting shape dimensions."),
    (r"The shapes $(3, 1, 5)$ and $(4, 1)$ are added. How long is the *middle* axis of the result?", "4", 0.001, r"Align shapes from the right (left-padding the shorter shape with 1s), then take the maximum size along each axis."),
    (r"`einsum('i,i->', a, b)` with $a = (1, 2, 3)$ and $b = (4, 0, 2)$?", "10", 0.001, r"An index repeated in both inputs and absent from the output (`i,i->`) is a dot product: multiply matching entries and sum."),
    (r"`einsum('ij->', A)` with $A = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$?", "10", 0.001, r"When the output after `->` is empty, every axis in the input is summed out into a single scalar."),
    (r"How many multiplications does `einsum('bqd,bkd->bqk')` need for $b = 2$, $q = 10$, $k = 20$, $d = 5$?", "2000", 0.001, r"For a single einsum contraction, the multiplication count is the product of all distinct index sizes appearing in the equation."),
    (r"$(20, 100) \cdot (100, 2) \cdot (2, 50)$: how many multiplications does the *cheaper* order need?", "6000", 0.001, r"Compare the total multiply count $(m \cdot n \cdot p + m \cdot p \cdot q)$ for grouping `(AB)C` versus `A(BC)` and pick the smaller one."),
]), coding([
    ("Write `broadcast(a, b)` for two shapes (tuples): return the shape of the result, or `None` if they don't fit.",
     "def broadcast(a, b):\n    # TODO\n    pass\n\nprint(broadcast((8, 1, 6), (7, 1)))",
     "def broadcast(a, b):\n    n = max(len(a), len(b))\n    a, b = (1,) * (n - len(a)) + tuple(a), (1,) * (n - len(b)) + tuple(b)\n    result = []\n    for x, y in zip(a, b):\n        if x != y and x != 1 and y != 1:\n            return None\n        result.append(y if x == 1 else x)\n    return tuple(result)\n\nprint(broadcast((8, 1, 6), (7, 1)))",
     "assert broadcast((4, 3), (3,)) == (4, 3)\nassert broadcast((8, 1, 6), (7, 1)) == (8, 7, 6)\nassert broadcast((5, 1), (5,)) == (5, 5), 'the famous one'\nassert broadcast((4, 3), (4,)) is None\nassert broadcast((), (2, 3)) == (2, 3)\nassert broadcast((3, 1), (3, 0)) == (3, 0), 'a length of 0 wins against 1'",
     ["First bring both to the same length: ones on the left.", "Then compare pair by pair."]),
    ("Write `pairs(Q, K)` with NumPy: `Q` has the shape (batch, q, d), and `K` has (batch, k, d). Return the scalar products with the shape (batch, q, k).",
     "import numpy as np\n\ndef pairs(Q, K):\n    # TODO: one line is enough\n    pass\n\nQ, K = np.ones((2, 3, 4)), np.ones((2, 5, 4))\nr = pairs(Q, K)\nprint(None if r is None else r.shape)",
     "import numpy as np\n\ndef pairs(Q, K):\n    return np.einsum('bqd,bkd->bqk', Q, K)\n\nQ, K = np.ones((2, 3, 4)), np.ones((2, 5, 4))\nr = pairs(Q, K)\nprint(None if r is None else r.shape)",
     "import numpy as np\n_r = np.random.default_rng(0)\n_Q, _K = _r.normal(size=(2, 3, 4)), _r.normal(size=(2, 5, 4))\n_o = pairs(_Q, _K)\nassert _o is not None, 'nothing is returned yet'\nassert _o.shape == (2, 3, 5)\nassert np.isclose(_o[1, 2, 4], _Q[1, 2] @ _K[1, 4])\nassert np.allclose(pairs(_Q, _Q), np.transpose(pairs(_Q, _Q), (0, 2, 1))), 'with itself, it is symmetric'",
     ["Give each axis a letter: b, q, k, d.", "d is missing on the right, so it's summed."]),
    ("Write `safe_mse(p, y)` with NumPy: the mean squared error. If the shapes of `p` and `y` aren't exactly the same, raise a `ValueError` whose text contains both shapes.",
     "import numpy as np\n\ndef safe_mse(p, y):\n    # TODO\n    pass\n\nprint(safe_mse(np.array([1.0, 2]), np.array([1.0, 4])))",
     "import numpy as np\n\ndef safe_mse(p, y):\n    if p.shape != y.shape:\n        raise ValueError(f'prediction {p.shape} and truth {y.shape} have different shapes')\n    return ((p - y) ** 2).mean()\n\nprint(safe_mse(np.array([1.0, 2]), np.array([1.0, 4])))",
     "import numpy as np\nassert safe_mse(np.array([1.0, 2]), np.array([1.0, 4])) is not None, 'nothing is returned yet'\nassert safe_mse(np.array([1.0, 2]), np.array([1.0, 4])) == 2\ntry:\n    safe_mse(np.ones((3, 1)), np.ones(3))\n    _t = ''\nexcept ValueError as e:\n    _t = str(e)\nassert '(3, 1)' in _t and '(3,)' in _t, 'the message must help'\nassert safe_mse(np.zeros((2, 2)), np.ones((2, 2))) == 1",
     ["`p.shape != y.shape` compares the tuples.", "An f-string with both shapes makes a helpful message."]),
]), concepts([
    ("What does `x.reshape(3, 2)` do with a matrix of the shape (2, 3)?", ["It swaps rows and columns", "It throws an error", "It cuts the same long line of numbers into rows of 2", "It fills up with zeros"], 2, "The order in the memory stays the same. To swap rows and columns, you need `transpose`."),
    ("Your model always predicts the mean of the training values. What do you check first?", ["Whether prediction and truth have exactly the same shape", "Whether the learning rate is small enough", "Whether there are enough layers", "Whether the data were shuffled"], 0, "(n, 1) minus (n,) becomes (n, n), and then the best answer for everybody is the mean."),
    ("Why should you test with a batch of 2, 3 words and 5 features instead of 4, 4 and 4?", ["Because 4 is a power of two", "Because it's faster", "Because primes are more accurate", "Because swapped axes then lead to an error message instead of a wrong result"], 3, "If all the axes have the same length, every mix-up fits perfectly."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which statements are true? Select all.", [0, 2, 4], "(4, 3) and (4,) don't fit: flush right, 3 and 4 collide. And reshape never changes the order of the numbers.", {"options": ["(4, 1) plus (3,) gives the shape (4, 3)", "(4, 3) plus (4,) gives the shape (4, 3)", "In einsum, a letter that's missing after the arrow is summed", "reshape swaps two axes", "transpose usually changes only the strides, and moves no numbers"]}),
    ("numerical", "Numerical", "A tensor has the shape (3, 5, 7). At which place in the memory (counted from 0) is position [2, 0, 4]?", "74", r"Strides $(35, 7, 1)$: $70 + 0 + 4 = 74$.", {"tolerance": 0.001}),
    ("true-false", "Theory", "If a program with NumPy runs without an error, all the shapes were as intended.", 1, "False: broadcasting makes many mistakes invisible.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", r"`einsum('ij,j->i', A, v)` with $A = \begin{bmatrix} 2 & 1 \\ 0 & 3 \end{bmatrix}$ and $v = (4, 5)$. What's the *second* number of the result?", "15", r"$0 \cdot 4 + 3 \cdot 5 = 15$.", {"tolerance": 0.001}),
    ("mcq", "Intuition", "Which einsum calculates the length squared of each row of a matrix?", 3, "Row by row, so i stays. The columns are summed, so j is missing on the right.", {"options": ["'ij,ij->'", "'ij,ij->j'", "'ij,jk->ik'", "'ij,ij->i'"]}),
    ("numerical", "Numerical", "The matrices have the shapes (50, 200), (200, 3) and (3, 100). How many multiplications does the cheaper order need?", "45000", r"$50 \cdot 200 \cdot 3 + 50 \cdot 3 \cdot 100 = 30{,}000 + 15{,}000$.", {"tolerance": 0.5}),
    ("debugging", "Coding", "The loss falls, but the model only ever predicts one value. What's wrong?", 1, "`model(X)` has the shape (n, 1), and `y` has (n,). The difference is (n, n). Remedy: `model(X)[:, 0] - y`.", {"code": "pred = model(X)          # shape (n, 1)\nloss = ((pred - y) ** 2).mean()   # y has the shape (n,)",
        "options": ["The mean should be a sum", "Broadcasting turns the difference into an (n, n) table", "The square is missing", "`y` must be a text"]}),
    ("interpretation", "Practical", "A layer gets (16, 100, 256) and returns (16, 256). What has it probably done?", 2, "The axis with 100 has disappeared, for example through a mean, a maximum, or by taking the last word.", {"options": ["Transposed", "Thrown away 100 examples", "Summarized over the 100 words", "Added 156 features"]}),
    ("ordering", "Practical", "Order the steps of broadcasting.", [1, 3, 0, 2], "Flush right, fill up, compare, stretch.", {"items": ["Compare axis by axis: the same, or one of them is 1?", "Write the shapes one below the other, flush right", "Stretch the axes of length 1", "Add ones on the left where axes are missing"]}),
    ("interview", "Intuition", "An interviewer asks: *\"Your network trains, but the results are bad. How do you find a mistake in the tensor shapes that causes no error message?\"* Write your answer, then tick the points you covered.",
     ["Prints or asserts the shapes at each step, and above all compares prediction and target before the loss", "Tests with small sizes that are all different, and with a batch-independence test: changing example 1 mustn't change the output of example 0", "Knows the usual suspects: (n, 1) against (n,), reshape instead of transpose, squeeze without an axis, wrong axis in softmax or mean"], "The batch-independence test is a sentence that interviewers remember.", {}),
])

STARTER = '''import itertools
import numpy as np


def strides(shape):
    # TODO: how many places does one step along each axis skip? Example: (2, 3, 4) -> (12, 4, 1). The empty shape gives ().
    pass


def flat_index(index, shape):
    # TODO: the place in the memory of this position
    pass


def broadcast_shape(a, b):
    # TODO: the shape of the result, or a ValueError if the two don't fit
    pass


def sizes(formula, arrays):
    # TODO: dictionary letter -> length for a formula such as 'ij,jk->ik'.
    # ValueError if an array has the wrong number of axes, or if a letter gets two different lengths.
    pass


def my_einsum(formula, *arrays):
    # TODO: one loop per letter (itertools.product makes it easy). In the innermost one: multiply the numbers of all
    # the inputs at their positions, and add the product to the position in the result that the letters after the arrow give.
    pass


def cost(formula, *shapes):
    # TODO: the product of the lengths of all the DIFFERENT letters
    pass


def best_chain(dims):
    # TODO: the matrices M0, M1, ... have the shapes (dims[0], dims[1]), (dims[1], dims[2]), ...
    # What's the smallest number of multiplications for the product of all of them?
    # best[i, j] = the minimum over k of  best[i, k] + best[k + 1, j] + dims[i] * dims[k + 1] * dims[j + 1]
    pass


# ---- the demo ----
rng = np.random.default_rng(0)
if strides((2, 3, 4)) is not None and flat_index((1, 2, 3), (2, 3, 4)) is not None:
    T = np.arange(24).reshape(2, 3, 4)
    print("strides", strides(T.shape), "  NumPy says", tuple(s // T.itemsize for s in T.strides), "  place of [1, 2, 3]:", flat_index((1, 2, 3), T.shape), "  number there:", T[1, 2, 3])
if broadcast_shape((4, 1), (3,)) is not None:
    for a, b in (((100, 3), (3,)), ((200, 1), (200,)), ((8, 1, 6), (7, 1))):
        print(f"{a} and {b} -> {broadcast_shape(a, b)}")
A, B = rng.normal(size=(3, 4)), rng.normal(size=(4, 2))
if sizes("ij,jk->ik", (A, B)) is not None and my_einsum("ij,jk->ik", A, B) is not None:
    Q, K = rng.normal(size=(2, 3, 4)), rng.normal(size=(2, 5, 4))
    for f, arrays in (("ij,jk->ik", (A, B)), ("ij->j", (A,)), ("i,ij,j->", (A[:, 0], A, B[:, 0])), ("bqd,bkd->bqk", (Q, K))):
        print(f"{f:<14} same as NumPy: {np.allclose(my_einsum(f, *arrays), np.einsum(f, *arrays))}")
if cost("ij,jk->ik", (1, 1), (1, 1)) is not None:
    for n in (512, 1024, 2048):
        print(f"attention with {n:>4} words: {cost('bqd,bkd->bqk', (8, n, 64), (8, n, 64)):>13,} multiplications")
if best_chain([1, 2, 3]) is not None:
    dims = [10, 1000, 5, 500]
    print(f"chain {dims}: best {best_chain(dims):,}, from the right {1000 * 5 * 500 + 10 * 1000 * 500:,}")
'''
M1 = """import numpy as np
_s = strides((2, 3, 4))
assert _s is not None, 'strides returns nothing yet'
assert tuple(_s) == (12, 4, 1) and tuple(strides((5,))) == (1,) and tuple(strides(())) == () and tuple(strides((2, 1, 6, 3))) == (18, 18, 3, 1)
_f = flat_index((1, 2, 3), (2, 3, 4))
assert _f is not None, 'flat_index returns nothing yet'
_T = np.arange(120).reshape(2, 3, 4, 5)
assert _f == 23 and all(flat_index(_i, _T.shape) == _T[_i] for _i in np.ndindex(_T.shape))
_b = broadcast_shape((8, 1, 6), (7, 1))
assert _b is not None, 'broadcast_shape returns nothing yet'
assert tuple(_b) == (8, 7, 6) and tuple(broadcast_shape((3,), (4, 3))) == (4, 3) and tuple(broadcast_shape((5, 1), (5,))) == (5, 5) and tuple(broadcast_shape((), (2,))) == (2,)
for _x, _y in (((4, 3), (4,)), ((2, 3), (3, 2))):
    try:
        broadcast_shape(_x, _y)
        _ok = False
    except ValueError:
        _ok = True
    assert _ok, f'{_x} and {_y} do not fit'"""
M2 = """import numpy as np
_r = np.random.default_rng(1)
_A, _B, _v = _r.normal(size=(3, 4)), _r.normal(size=(4, 2)), _r.normal(size=4)
_z = sizes('ij,jk->ik', (_A, _B))
assert _z is not None, 'sizes returns nothing yet'
assert _z == {'i': 3, 'j': 4, 'k': 2}
for _f, _x in (('ij,jk->ik', (_A, _A)), ('ijk->i', (_A,)), ('ii->', (_A,))):
    try:
        sizes(_f, _x)
        _ok = False
    except ValueError:
        _ok = True
    assert _ok, 'this formula does not fit the arrays: ' + _f
_e = my_einsum('ij,jk->ik', _A, _B)
assert _e is not None, 'my_einsum returns nothing yet'
assert np.allclose(_e, _A @ _B)
_S, _Q, _K = _r.normal(size=(3, 3)), _r.normal(size=(2, 3, 4)), _r.normal(size=(2, 5, 4))
for _f, _x in (('ij->ji', (_A,)), ('ij->', (_A,)), ('ii->', (_S,)), ('ii->i', (_S,)), ('ij,j->ij', (_A, _v)), ('i,j->ji', (_v, _v)), ('bqd,bkd->bqk', (_Q, _K)), ('i,ij,jk->k', (_A[:, 0], _A, _B))):
    assert np.allclose(my_einsum(_f, *_x), np.einsum(_f, *_x)), _f"""
M3 = """_c = cost('ij,jk->ik', (10, 1000), (1000, 5))
assert _c is not None, 'cost returns nothing yet'
assert _c == 50000 and cost('bqd,bkd->bqk', (2, 10, 5), (2, 20, 5)) == 2000 and cost('ii->', (7, 7)) == 7, 'each letter only once'
_m = best_chain([10, 1000, 5, 500])
assert _m is not None, 'best_chain returns nothing yet'
assert _m == 75000 and best_chain([3, 4]) == 0 and best_chain([2, 3, 4]) == 24 and best_chain([500, 5, 1000, 10]) == 75000
assert best_chain([30, 35, 15, 5, 10, 20, 25]) == 15125 and best_chain([5, 10, 3, 12, 5, 50, 6]) == 2010
import itertools as _it
def _all(d):
    return 0 if len(d) < 3 else min(d[0] * d[k] * d[-1] + _all(d[:k + 1]) + _all(d[k:]) for k in range(1, len(d) - 1))
assert all(best_chain(list(d)) == _all(d) for d in _it.product((1, 4, 9), repeat=5))"""

write_chapter(MODULE, "ma-tensors", SLUG, "Tensors, Broadcasting and Einsum", [
    ("tensor", "A table of numbers with any number of axes."),
    ("axis", "One direction of a tensor. A matrix has two axes: rows and columns."),
    ("shape", "The lengths of all the axes, from the outside to the inside."),
    ("strides", "How many places in the memory does one step along each axis skip?"),
    ("broadcasting", "Shapes that nearly fit are stretched automatically: missing axes and axes of length 1 are repeated."),
    ("einsum", "Notation for products and sums of tensors. The same letters go together, and what's missing after the arrow is summed.", r"C_{ik} = \sum_j A_{ij} B_{jk}"),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, """
**Build the engine room of NumPy.** In small, but with the real rules.

1. `strides`, `flat_index` and `broadcast_shape`: how tensors lie in the memory, and when two shapes fit.
2. `sizes` and `my_einsum`: an einsum for *any* formula, with one loop per letter.
3. `cost` and `best_chain`: what does it cost, and in which order is it cheapest?

Then read the output. Compare your strides with those of NumPy. How does the price of attention grow when the text becomes twice as long? And try `best_chain` with five matrices of your choice: can you find one in which the best order is neither from the left nor from the right?""", STARTER, [
    ("Memory and shapes", "Strides and broadcasting.", M1), ("One loop per letter", "Your own einsum.", M2), ("The price", "Costs and the best order.", M3)]))
