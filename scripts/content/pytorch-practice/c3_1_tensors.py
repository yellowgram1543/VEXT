"""
Generates C3.1 "Tensors and Autograd" and its notebook notebooks/c3-1-tensors-and-autograd.ipynb (in our own words).

Run from the repo root (needs torch and numpy):
    python3 scripts/content/pytorch-practice/c3_1_tensors.py
Check with scripts/content/verify_chapter.py (this doesn't need torch).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from chapter_kit import *  # noqa: E402,F403
from notebook_kit import Notebook, number_apply  # noqa: E402

import torch

MODULE, SLUG = "pytorch-practice", "01-tensors-and-autograd"
torch.set_num_threads(1)

nb = Notebook("c3-1-tensors-and-autograd", "C3.1 Tensors and Autograd", r"""
This notebook belongs to the VEXT chapter *Tensors and Autograd*. It has three parts:

1. **Lesson cells:** the programs from the page. Guess first, then run.
2. **Practice:** two problems with tests.
3. **Apply:** three milestones. Together, they train a network.

Click on a cell and press **Shift + Enter** to run it. Run the first cell below before anything else. Your changes are only kept if you choose *File → Save a copy in Drive*.
""", "import math\n\nimport numpy as np\nimport torch\n\nprint('PyTorch', torch.__version__.split('+')[0], '| graphics card:', torch.cuda.is_available())")

nb.text("## Part 1: The lesson")
C_FIRST = nb.code("u-nb-first", "Your first tensors", """a = torch.tensor([1, 2, 3])
b = torch.tensor([1.0, 2.0, 3.0])
c = torch.zeros(2, 3)
print(a.dtype, b.dtype, c.shape)
print(b * 2 + 1)
print(torch.arange(6).reshape(2, 3))
print('numpy:', np.zeros(3).dtype, '| torch:', torch.zeros(3).dtype)""", "What kinds of numbers are in `a` and in `b`?")
C_SHARE = nb.code("u-nb-share", "One memory, two names", """x = np.array([1.0, 2.0, 3.0])
shared = torch.from_numpy(x)                # looks at the SAME memory
copy = torch.tensor(x)                      # makes a copy
x[0] = 99
print('shared:', shared)
print('copy  :', copy)
row = shared.view(3, 1)                     # a view is only another way of looking at it
row[2] = -1
print('numpy :', x)""", "`x[0]` is changed afterwards. Which of the two tensors notices it?")
C_VIEW = nb.code("u-nb-view", "Reshape is not transpose", """t = torch.arange(6).reshape(2, 3)
print(t)
print('transposed, 3 x 2:')
print(t.T)
print('reshaped, 3 x 2:')
print(t.reshape(3, 2))
picture = torch.zeros(28, 32, 3)            # height, width, colour, as in most picture files
print(picture.permute(2, 0, 1).shape)       # colour first, as PyTorch wants it""", "Both turn 2 × 3 into 3 × 2. Do they give the same table?")
C_BUG = nb.code("u-nb-bug", "Two shapes that nearly match", """target = torch.tensor([1.0, 2.0, 3.0])                # shape (3,)
output = torch.tensor([[1.0], [2.0], [3.0]])          # shape (3, 1), as a network gives it
print('the difference has the shape', (output - target).shape)
print('loss:', ((output - target) ** 2).mean())
print('right:', ((output.squeeze(1) - target) ** 2).mean())""", "The prediction is perfect. So what should the loss be, and what will it be?")
C_BACK = nb.code("u-nb-back", "Slopes without a pencil", """x = torch.tensor(2.0)
w = torch.tensor(3.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)
loss = (w * x + b - 10) ** 2
print('loss:', loss)
loss.backward()
print('slope for w:', w.grad, '| slope for b:', b.grad)
print('x has none:', x.grad)""", "Calculate it by hand first: $L = (wx + b - 10)^2$ with $w = 3, x = 2, b = 1$. What are the slopes for $w$ and $b$?")
C_ACC = nb.code("u-nb-acc", "The slopes add up", """w = torch.tensor(3.0, requires_grad=True)
for step in range(3):
    loss = w ** 2
    loss.backward()
    print('step', step, 'slope:', w.grad.item())
w.grad = None                               # this is what optimizer.zero_grad() does
(w ** 2).backward()
print('after clearing:', w.grad.item())""", "`w` never changes, so the slope of $w^2$ is always $6$. What does the program print?")
C_FIT = nb.code("u-nb-fit", "A complete training, by hand", """torch.manual_seed(0)
X = torch.randn(200, 2)
y = X @ torch.tensor([2.0, -1.0]) + 0.5 + 0.1 * torch.randn(200)
w = torch.zeros(2, requires_grad=True)
b = torch.zeros(1, requires_grad=True)

for step in range(101):
    loss = ((X @ w + b - y) ** 2).mean()    # 1. forwards
    loss.backward()                         # 2. backwards
    with torch.no_grad():                   # 3. step, without recording it
        w -= 0.1 * w.grad
        b -= 0.1 * b.grad
    w.grad, b.grad = None, None             # 4. clear the slopes
    if step in (0, 10, 100):
        print(f'step {step:>3}: loss {loss.item():.3f}')
print('found: w =', [round(v, 2) for v in w.tolist()], ' b =', round(b.item(), 2))""", "The data come from $y = 2x_1 - x_2 + 0.5$ plus a little noise. Which numbers should come out at the end?")
C_ERR = nb.code("u-nb-err", "Five messages that you'll see again", """def attempt(name, f):
    try:
        f()
    except RuntimeError as e:
        print(f'{name}: {str(e).splitlines()[0][:88]}')

w = torch.ones(3, requires_grad=True)
attempt('1', lambda: torch.ones(2, 3) @ torch.ones(2, 3))
attempt('2', lambda: (w * 2).backward())
attempt('3', lambda: w.add_(1))
attempt('4', lambda: torch.ones(3).sum().backward())
loss = (w ** 2).sum()
loss.backward()
attempt('5', loss.backward)""", "Read the five attempts. Can you say for each one what's wrong with it?")
C_WORK = nb.code("r-nb-work", "The way you'd do it at work: the same code with and without a graphics card", """device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(0)
X = torch.randn(1000, 20, device=device)                    # create it there, instead of moving it later
W = torch.zeros(20, 3, device=device, requires_grad=True)
y = (X[:, :3] * 2).argmax(dim=1)                            # is on the same device automatically
total = 0.0
for step in range(50):
    scores = X @ W
    loss = -(scores - scores.logsumexp(dim=1, keepdim=True))[torch.arange(len(y)), y].mean()
    slope, = torch.autograd.grad(loss, W)                   # gives the slope back, and leaves W.grad alone
    with torch.no_grad():
        W -= 1.0 * slope
    total += loss.item()                                    # .item(): a plain number, without the graph
with torch.no_grad():                                       # only predicting: no graph, less memory
    right = ((X @ W).argmax(dim=1) == y).float().mean()
print(f'mean loss {total / 50:.2f}, right: {right.item():.0%}')
print('numbers:', W.numel(), '| memory:', W.numel() * W.element_size(), 'bytes')""", "A softmax classifier with 3 classes. Before training, it would be right about a third of the time. And after 50 steps?")
C_CHECK = nb.code("r-nb-check", "Your own function with its own slope, and a test for it", """class Square(torch.autograd.Function):                      # forwards and backwards, written by yourself
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)                            # remember what the way back needs
        return x * x

    @staticmethod
    def backward(ctx, blame):
        x, = ctx.saved_tensors
        return blame * 2 * x                                # blame from above, times the local slope

x = torch.tensor([1.0, -3.0], dtype=torch.float64, requires_grad=True)
Square.apply(x).sum().backward()
print('slopes:', x.grad)
print('compared with tiny steps:', torch.autograd.gradcheck(Square.apply, (x,)))

y = torch.tensor(2.0, requires_grad=True)
first, = torch.autograd.grad(y ** 3, y, create_graph=True)  # the slope is a calculation, too ...
second, = torch.autograd.grad(first, y)                     # ... so it has a slope of its own
print('y^3 at 2: slope', first.item(), '| slope of the slope', second.item())""", "What are the slopes of $x^2$ at $1$ and at $-3$?")

# ---------------------------------------------------------------------------
# Problems in the notebook. Their inputs are fixed numbers, so that the check numbers are the same everywhere
# ---------------------------------------------------------------------------
nb.text("## Part 2: Practice\n\nWrite your solution where it says `TODO`, run the cell, and then run the check cell under it. Type the check number on the page, in the *Practice* stage.")
P1 = nb.problem("Practice 1: The mean of the real words", """
Sentences have different lengths. So that they fit into one tensor, the short ones are filled up with empty places. `X` has the shape (sentences, places, numbers per word), and `mask` has the shape (sentences, places): 1 for a real word, 0 for an empty place.

Write `masked_mean(X, mask)`: for each sentence, the mean of its *real* words. Shape: (sentences, numbers per word). No loops. A sentence without any real word gives zeros, and not `nan`.
""", "def masked_mean(X, mask):\n    # TODO\n    pass", """def masked_mean(X, mask):
    m = mask.unsqueeze(-1).to(X.dtype)
    return (X * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)""", """def check():
    X = torch.arange(24.0).reshape(2, 4, 3)
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]])
    out = masked_mean(X, mask)
    assert out is not None, "masked_mean returns nothing yet"
    assert out.shape == (2, 3), f"the shape should be (2, 3), and it's {tuple(out.shape)}"
    assert torch.allclose(out, torch.tensor([[1.5, 2.5, 3.5], [16.5, 17.5, 18.5]])), "the empty places must not count, neither in the sum nor in the number"
    empty = masked_mean(X, torch.zeros(2, 4))
    assert torch.equal(empty, torch.zeros(2, 3)), "a sentence without words should give zeros"
    big = (torch.arange(120.0).reshape(4, 5, 6) * 7) % 11
    m = (torch.arange(20).reshape(4, 5) % 3 != 0)
    return int((masked_mean(big, m).sum() * 100).round())""")
P2 = nb.problem("Practice 2: Roll down any hill", """
Write `minimise(f, start, rate, steps)`: gradient descent for *any* function. `f` takes a tensor and returns a tensor with one number. `start` is a tensor. Return the place after `steps` steps.

Two conditions: `start` mustn't be changed, and the result mustn't be connected to any graph (`requires_grad` is `False`).
""", "def minimise(f, start, rate, steps):\n    # TODO\n    pass", """def minimise(f, start, rate, steps):
    x = start.clone().detach().requires_grad_(True)
    for _ in range(steps):
        slope, = torch.autograd.grad(f(x), x)
        with torch.no_grad():
            x -= rate * slope
    return x.detach()""", """def check():
    start = torch.tensor([4.0, 1.0], dtype=torch.float64)
    bowl = lambda p: (p[0] - 1) ** 2 + 3 * p[1] ** 2
    out = minimise(bowl, start, 0.1, 1)
    assert out is not None, "minimise returns nothing yet"
    assert torch.allclose(out, torch.tensor([3.4, 0.4], dtype=torch.float64)), "one step is wrong. Do the slopes add up?"
    assert torch.equal(start, torch.tensor([4.0, 1.0], dtype=torch.float64)), "start was changed: work with a copy"
    assert torch.allclose(minimise(bowl, start, 0.1, 100), torch.tensor([1.0, 0.0], dtype=torch.float64), atol=1e-6), "after 100 steps, it should be at the lowest point. Do you clear the slopes?"
    assert not out.requires_grad, "the result is still connected to a graph: use detach()"
    wavy = lambda p: torch.sin(p).sum() + 0.1 * (p ** 2).sum()
    return int((minimise(wavy, start, 0.2, 7).sum() * 1000).round())""")

nb.text("## Part 3: Apply\n\nThree milestones, and at the end, a network with two layers sorts points into a ring and its middle. Type the three check numbers on the page, in the *Apply* stage.")
A1 = nb.problem("Milestone 1: Think in shapes", """
Without loops:

- `standardise(X)`: subtract the mean of each column and divide by its standard deviation (`unbiased=False`). A column that's the same everywhere is divided by 1.
- `distances(A, B)`: `A` has the shape (n, d), `B` has the shape (m, d). The result has the shape (n, m): the ordinary distance from each point in `A` to each point in `B`.
- `accuracy(scores, y)`: the share of the rows whose largest score belongs to the right class, as a plain Python number.
""", """def standardise(X):
    # TODO
    pass


def distances(A, B):
    # TODO: broadcasting: (n, 1, d) - (1, m, d)
    pass


def accuracy(scores, y):
    # TODO
    pass""", """def standardise(X):
    spread = X.std(dim=0, unbiased=False)
    return (X - X.mean(dim=0)) / torch.where(spread == 0, torch.ones_like(spread), spread)


def distances(A, B):
    return ((A.unsqueeze(1) - B.unsqueeze(0)) ** 2).sum(dim=-1).sqrt()


def accuracy(scores, y):
    return (scores.argmax(dim=1) == y).double().mean().item()""", """def check():
    X = torch.tensor([[1.0, 5, 2], [3, 5, 4], [5, 5, 12]], dtype=torch.float64)
    S = standardise(X)
    assert S is not None, "standardise returns nothing yet"
    assert S.shape == (3, 3) and torch.allclose(S.mean(dim=0), torch.zeros(3, dtype=torch.float64), atol=1e-12), "each COLUMN should have the mean 0 (dim=0)"
    assert torch.equal(S[:, 1], torch.zeros(3, dtype=torch.float64)), "a constant column should become 0, and not nan"
    assert torch.allclose(S[:, 0].std(unbiased=False), torch.tensor(1.0, dtype=torch.float64)), "use unbiased=False"
    A, B = torch.tensor([[0.0, 0], [3, 4]]), torch.tensor([[0.0, 0], [6, 8], [3, 0]])
    D = distances(A, B)
    assert D is not None, "distances returns nothing yet"
    assert D.shape == (2, 3) and torch.allclose(D, torch.tensor([[0.0, 10, 3], [5, 5, 4]])), "one row per point in A, one column per point in B"
    a = accuracy(torch.tensor([[1.0, 2], [3, 0], [0, 1], [5, 4]]), torch.tensor([1, 0, 0, 0]))
    assert a is not None, "accuracy returns nothing yet"
    assert isinstance(a, float) and a == 0.75, "a plain number: .item()"
    P = ((torch.arange(40, dtype=torch.float64) * 17) % 23).reshape(10, 4)
    return int((distances(standardise(P), standardise(P)).sum() * 10).round())""")
A2 = nb.problem("Milestone 2: A network and its slopes", """
A network is a list of pairs `(W, b)`, as in C1.7, but with the shape **(inputs, outputs)** for `W`, so that a layer is simply `X @ W + b`.

- `forward(net, X)`: ReLU after each layer except the last one. Returns the scores.
- `loss(net, X, y)`: the mean cross-entropy. Use `logsumexp`, so that large scores don't explode.
- `slopes(net, X, y)`: a list of pairs with the slopes, in the same order. *You don't need to calculate anything yourself:* `torch.autograd.grad`. The weights in `net` don't have `requires_grad`, and they mustn't be changed.
""", """def forward(net, X):
    # TODO
    pass


def loss(net, X, y):
    # TODO
    pass


def slopes(net, X, y):
    # TODO
    pass""", """def forward(net, X):
    for i, (W, b) in enumerate(net):
        X = X @ W + b
        if i < len(net) - 1:
            X = X.clamp(min=0)
    return X


def loss(net, X, y):
    S = forward(net, X)
    return (S.logsumexp(dim=1) - S[torch.arange(len(y)), y]).mean()


def slopes(net, X, y):
    copy = [(W.clone().detach().requires_grad_(True), b.clone().detach().requires_grad_(True)) for W, b in net]
    flat = torch.autograd.grad(loss(copy, X, y), [p for pair in copy for p in pair])
    return list(zip(flat[::2], flat[1::2]))""", """def check():
    T = lambda v: torch.tensor(v, dtype=torch.float64)
    net = [(T([[1.0, -1], [2, 1]]), T([0.0, 1])), (T([[1.0, 0], [0, 2]]), T([0.0, 0]))]
    X, y = T([[1.0, 1], [2, -2]]), torch.tensor([0, 1])
    S = forward(net, X)
    assert S is not None, "forward returns nothing yet"
    assert torch.allclose(S, T([[3.0, 2], [0, 0]])), "ReLU after the first layer, and none after the last one"
    L = loss(net, X, y)
    assert L is not None, "loss returns nothing yet"
    assert abs(L.item() - (math.log(1 + math.exp(-1)) + math.log(2)) / 2) < 1e-9, "the mean of -log(softmax) of the right class"
    assert abs(loss(net, X * 1000, y).item() - math.log(2) / 2) < 1.0, "large scores give nan or inf: use logsumexp"
    G = slopes(net, X, y)
    assert G is not None, "slopes returns nothing yet"
    assert len(G) == 2 and all(g.shape == w.shape for a, c in zip(G, net) for g, w in zip(a, c)), "the same shapes as the weights"
    W, h = net[1][0], 1e-6
    more, less = W.clone(), W.clone()
    more[0, 0] += h
    less[0, 0] -= h
    slow = (loss([net[0], (more, net[1][1])], X, y) - loss([net[0], (less, net[1][1])], X, y)) / (2 * h)
    assert abs(slow - G[1][0][0, 0]) < 1e-6, "the slopes don't agree with tiny steps"
    assert not net[0][0].requires_grad, "net itself must stay as it was: work with a copy"
    return int((sum((g.abs().sum() for pair in G for g in pair)) * 10000).round())""")
A3 = nb.problem("Milestone 3: Train it", """
- `make_net(sizes, seed)`: He initialization (C2.1) with `torch.manual_seed(seed)` and `torch.randn`, biases 0, dtype `torch.float64`. Remember: `W` has the shape (inputs, outputs).
- `train(net, X, y, steps, rate)`: gradient descent with *all* the examples in each step. Returns the new network and a list with the loss *before* each step (plain numbers!). The old network stays as it is.
""", """def make_net(sizes, seed):
    # TODO
    pass


def train(net, X, y, steps, rate):
    # TODO
    pass""", """def make_net(sizes, seed):
    torch.manual_seed(seed)
    return [(torch.randn(a, b, dtype=torch.float64) * math.sqrt(2 / a), torch.zeros(b, dtype=torch.float64)) for a, b in zip(sizes, sizes[1:])]


def train(net, X, y, steps, rate):
    losses = []
    for _ in range(steps):
        losses.append(loss(net, X, y).item())
        net = [(W - rate * dW, b - rate * db) for (W, b), (dW, db) in zip(net, slopes(net, X, y))]
    return net, losses""", """def rings(n=200):
    t = torch.arange(n, dtype=torch.float64)
    r = torch.where(t % 2 == 0, 0.6, 1.4) + 0.25 * torch.sin(t * 5.3)          # inside or outside, a bit wobbly
    return torch.stack([r * torch.cos(t * 2.4), r * torch.sin(t * 2.4)], dim=1), (t % 2).long()


def check():
    net = make_net([400, 300, 2], 0)
    assert net is not None, "make_net returns nothing yet"
    assert [tuple(W.shape) for W, _ in net] == [(400, 300), (300, 2)] and all(bool((b == 0).all()) for _, b in net)
    assert net[0][0].dtype == torch.float64 and abs(net[0][0].std().item() / math.sqrt(2 / 400) - 1) < 0.02, "He: variance 2 / inputs, dtype float64"
    X, y = rings()
    fixed = [(torch.sin(torch.arange(32, dtype=torch.float64) * 1.7).reshape(2, 16), torch.zeros(16, dtype=torch.float64)),
             (0.5 * torch.cos(torch.arange(32, dtype=torch.float64) * 2.9).reshape(16, 2), torch.zeros(2, dtype=torch.float64))]
    result = train(fixed, X, y, 5, 0.5)
    assert result is not None, "train returns nothing yet"
    new, losses = result
    assert len(losses) == 5 and all(isinstance(v, float) for v in losses), "a list of plain numbers: .item()"
    assert abs(losses[0] - loss(fixed, X, y).item()) < 1e-9, "the first loss is the one BEFORE the first step"
    number = int(round(loss(new, X, y).item() * 100000))
    net, losses = train(make_net([2, 16, 2], 0), X, y, 1500, 0.5)
    share = accuracy(forward(net, X), y)
    print(f"the ring: loss {losses[0]:.2f} -> {losses[-1]:.3f}, right: {share:.1%}")
    assert share > 0.97, "the network doesn't learn the ring"
    return number""")
nb.text("## Finished?\n\nType the three numbers on the page. If you like, go on playing: what happens with `make_net([2, 3, 2], 0)`? With the rate `5`? And with 5 layers?")
nb.save()
print("numbers", P1, P2, A1, A2, A3)

import numpy as np  # noqa: E402

TRACE = """batch, height, width = 32, 28, 28
picture = (batch, 1, height, width)
row = 1 * height * width
flat = (batch, row)
weights = (row, 10)
scores = (flat[0], weights[1])
memory = batch * row * 4"""

SHAPES = """def broadcast(a, b):                                          # which shape comes out of a + b?
    a, b, out = list(a), list(b), []
    while a or b:                                             # from the RIGHT
        x = a.pop() if a else 1                               # a missing place counts as 1
        y = b.pop() if b else 1
        if x != y and 1 not in (x, y):
            return f'error: {x} does not go with {y}'
        out.insert(0, max(x, y))
    return tuple(out)

for a, b in (((32, 10), (10,)), ((32, 10), (32,)), ((32, 10), (32, 1)), ((3, 1), (3,)), ((8, 1, 5), (7, 1)), ((64, 3, 28, 28), (3, 1, 1))):
    print(f'{str(a):<16} + {str(b):<10} -> {broadcast(a, b)}')"""

UNDERSTAND = [
    story("The Same Kitchen, With Machines", r"""
"Today you may leave the mortar in the cupboard," says Meena. On the table stands something under a cloth.

For months, the niece has crushed the spices by hand. She knows how fine the cardamom has to be, how it smells if it's gone too far, and that the ginger comes last. Now Meena pulls the cloth away: an electric mill.

"And *now* you give it to me?" cries the niece. "After all this time?"

"If I'd given it to you in the first week, you'd have pressed the button, and something would have come out. Sometimes good, sometimes bitter. And you'd never have known *why*." She plugs it in. "Now you can hear from the sound whether something's wrong."

The niece puts in the cardamom, presses, listens. After four seconds, she takes her finger off.

"Too early?" asks the helper.

"Just right," says the niece."""),
    callout("u-map", "key-idea", "What this chapter is about", r"""
You've built backpropagation with a pencil (C1.6), with matrices (C1.7), and as an engine with 40 lines (A4.7). **PyTorch** is the electric mill: tensors like in NumPy, a graphics card if you have one, and slopes at the push of a button. Five parts:

1. **Tensors:** what's the same as in NumPy, and what isn't.
2. **Shapes:** view, transpose, and the most expensive bug in deep learning.
3. **Autograd:** the slopes come by themselves.
4. **A complete training** in ten lines.
5. **At work:** error messages, the graphics card, your own functions.

You need A7.1 (tensors), C1.7, and C1.8. A good place for a break is after part 2."""),
    callout("u-how", "note", "How the PyTorch chapters work", r"""
PyTorch is too large for the browser. So from here on, the code runs in a **notebook**: a page with cells of code, on a computer that Google (Colab) or Kaggle lends you for free. You only need an account there.

- Every program on this page has the button **Open in Colab**. All of them are in *one* notebook, in the same order.
- Under each program, there's a question. **Decide first.** Then open the output, or run it yourself.
- In *Practice* and *Apply*, you write code in the notebook. Tests are waiting there. If everything's right, they print a **check number**, and you type it here.

Everything else (cards, questions, quiz) stays on this page."""),
    callout("u-tensor", "definition", "Part 1: Tensors", r"""
A **[[tensor]]** is a block of numbers with a shape, exactly like an array in NumPy. Nearly everything has the same name: `zeros`, `arange`, `reshape`, `sum`, `@`. Three things are new:

- **[[dtype]]:** the kind of number. The usual one is `float32`: 4 bytes and about 7 digits. NumPy takes `float64` with 16 digits. Networks don't need that many, and half the memory means twice the speed.
- **[[device]]:** where it's stored: `cpu`, or `cuda` for a graphics card. Two tensors can only be used together if they're on the same device.
- **requires_grad:** should PyTorch calculate slopes for it? More about this in part 3.

And one difference in the names: NumPy says `axis=0`, PyTorch says `dim=0`. (`axis` usually works, too.)"""),
    C_FIRST,
    worked("u-we-dtype", "The kind of number, and what can go wrong", [
        ("Without a point", r"`torch.tensor([1, 2, 3])` contains whole numbers (`int64`). There are no slopes for them, and a mean gives an error message."),
        ("With a point", r"`[1.0, 2.0, 3.0]` gives `float32`."),
        ("From NumPy", r"`torch.from_numpy(np.zeros(3))` brings `float64` along. If your weights are `float32`, then `@` complains: *expected ... to have the same dtype*. The cure: `.float()`."),
        ("Class numbers", r"They have to be `int64` (`.long()`), because they're used as positions in a list."),
        ("How much memory?", r"One million weights: 4 MB with `float32`, 8 MB with `float64`, 2 MB with the halved `bfloat16` (C3.6).")],
        "If something strange happens, print three things first: x.shape, x.dtype, x.device. This solves half of all the problems."),
    C_SHARE,
    callout("u-view", "definition", "Part 2: A view isn't a copy", r"""
In the memory, a tensor is always *one long row* of numbers. The shape only says how you look at it. `view`, `transpose`, `permute` and cutting out with `x[0]` move *nothing*. They only change the way of looking (the *strides*, A7.1). That's called a **[[view]]**. It's extremely fast, but if you change a view, you change the original, too.

If you want a copy of your own: `.clone()`.

**Sometimes `view` refuses.** After a transpose, the neighbours are no longer next to each other in the memory. Then `view` reports an error. `reshape` doesn't: if necessary, it makes a copy without telling you. A good habit is to use `reshape`, unless you *want* to know whether something's copied."""),
    C_VIEW,
    pitfall("u-pitfall-reshape", "I have (3, 28, 28), and I need (28, 28, 3). So: reshape(28, 28, 3).", "That runs without an error message, and turns every picture into noise. `reshape` reads the row of numbers in the old order and cuts it into pieces anew. If the *meaning* of the places changes, you need `permute(1, 2, 0)`. A rule of thumb: `reshape` is for joining or splitting neighbouring dimensions, and `permute` for changing their order."),
    worked("u-we-broadcast", "Broadcasting: line them up on the right", [
        ("The rule", r"Write both shapes one below the other, *aligned on the right*. In each place, the numbers have to be equal, or one of them has to be 1. A missing place counts as 1."),
        ("(32, 10) and (10)", r"$10 = 10$, and $32$ meets nothing. Result $(32, 10)$. The 10 numbers are added to each row: exactly what a bias does."),
        ("(32, 10) and (32)", r"$10$ meets $32$: an error message. Good!"),
        ("(32, 1) and (32)", r"$1$ meets $32$: fine. $32$ meets nothing: fine. Result $(32, 32)$. *Bad!* No error message, and it's nonsense."),
        ("How do you add a place?", r"`x.unsqueeze(1)` turns $(32)$ into $(32, 1)$. `x.squeeze(1)` takes it away again."),
        ("What's keepdim?", r"`X.sum(dim=1)` turns $(32, 10)$ into $(32)$. With `keepdim=True`, it's $(32, 1)$, and then you can divide `X` by it, row by row.")],
        "Broadcasting saves you nearly every loop. And it hides nearly every mistake with shapes."),
    C_BUG,
    callout("u-bug", "warning", "Why this bug costs days", r"""
The network gives $(3, 1)$, the targets are $(3)$, and the difference is a $3 \times 3$ table: *every* prediction is compared with *every* target.

The training runs anyway! The loss even falls. But the best the network can do now is to give the *mean* of all the targets every time. So it looks like a network that learns badly, and you search in the learning rate, in the data, in the layers.

**Protection:** one line before each loss, `assert output.shape == target.shape`. Nobody has ever regretted it."""),
    quick("u-qc-shape", "`A` has the shape (8, 1) and `b` has the shape (8,). How many numbers does `A - b` contain?", "64", r"$(8, 1)$ and $(8)$ give $(8, 8)$: 64 numbers instead of 8."),
    callout("u-autograd", "definition", "Part 3: Autograd", r"""
If a tensor has `requires_grad=True`, PyTorch writes down every calculation that it's used in. Out of this comes a graph, as in A4.7. This is called **[[autograd]]**.

- `loss.backward()` walks backwards through the graph, and puts the slope for each weight into `weight.grad`.
- `loss` has to be *one* number.
- After that, the graph is thrown away. The next forward pass builds a new one.

The graph is made *while* calculating. So `if`, `for`, and everything else in Python is allowed. A network may do something different for every input."""),
    C_BACK,
    worked("u-we-back", "Check it by hand", [
        ("Forwards", r"$3 \cdot 2 + 1 - 10 = -3$, and $(-3)^2 = 9$."),
        ("The outer part", r"$2 \cdot (-3) = -6$."),
        ("For w and b", r"$-6 \cdot x = -12$ and $-6 \cdot 1 = -6$ ✓."),
        ("Why does x have none?", r"Nobody asked for it: `x` has no `requires_grad`. For the data, you don't usually need a slope, and it'd cost memory."),
        ("What else does the output show?", r"`grad_fn=<PowBackward0>`: the loss remembers that a power was the last thing. That's the end of the thread that `backward()` will follow.")],
        "It's the same calculation as in C1.6. Only faster, and without slips."),
    predict("u-prediction", "In the next program, `w` stays at 3 all the time, and the slope of w² is 6. The program calls `backward()` three times without clearing anything. What's in `w.grad` afterwards?", ["6", "18", "0", "An error message"], 1, "PyTorch *adds* new slopes to the old ones: 6, 12, 18. If you forget to clear them, you walk with the sum of all the slopes so far."),
    C_ACC,
    callout("u-acc", "key-idea", "Why does it add them up at all?", r"""
It looks like a trap, but there are two good reasons:

1. **A weight can be used several times** (several paths, A4.7). Then the contributions *have* to be added up.
2. **Gradient accumulation** (A6.3): four small batches, four times `backward()`, and only then a step. This is free here.

The price: *you* have to clear them. In each step. This is the first thing to check when a training "somehow doesn't work"."""),
    worked("u-we-nograd", "Three ways to say: don't write this down", [
        ("with torch.no_grad():", r"Nothing in this block gets a graph. For the *step* (changing the weights isn't part of the network) and for predictions. It saves a lot of memory."),
        ("x.detach()", r"The same numbers, but cut off from the graph. For a value that's to be treated as a fixed number."),
        ("x.item()", r"Makes a plain Python number out of a tensor with one entry. For printing and adding up."),
        ("The classic memory leak", r"`total += loss` keeps the whole graph of *every* step alive. After a few hundred steps, the memory is full. `total += loss.item()` doesn't."),
        ("And in-place?", r"`x += 1` or `x.add_(1)` overwrites numbers that the way back may still need. PyTorch notices this and complains. With weights, it's only allowed inside `no_grad`.")],
        "In short: no_grad for blocks, detach for tensors, item for numbers."),
    callout("u-train", "key-idea", "Part 4: The four beats", r"""
Every training in PyTorch has the same four beats:

1. **Forwards:** calculate the loss.
2. **Backwards:** `loss.backward()`.
3. **Step:** change the weights, inside `no_grad`.
4. **Clear** the slopes.

You know the beats from C1.8. What's gone is the 20 lines for the way back. In C3.2, layers and an optimizer will be added, and then the step is one line, too."""),
    C_FIT,
    C_ERR,
    compare("u-table-err", "Part 5: What the messages mean", ["No.", "What it says", "What's behind it", "What to do"], [
        ["1", "shapes cannot be multiplied", "The inner numbers don't match: 3 and 2", "Print both shapes. Often a `.T` is missing"],
        ["2", "grad can be implicitly created only for scalar outputs", "`backward()` on more than one number", "`.mean()` or `.sum()` first"],
        ["3", "a leaf Variable that requires grad is being used in an in-place operation", "You're changing a weight while it's being recorded", "`with torch.no_grad():`"],
        ["4", "does not require grad and does not have a grad_fn", "Nothing in this calculation has `requires_grad`", "Set it for the weights. Or did a `.detach()` or `.item()` slip in?"],
        ["5", "backward through the graph a second time", "The graph has already been thrown away", "Calculate the loss anew. Often something from the last step was kept"]]),
    counter("u-counter", "The graphics card isn't always faster",
            "If I move everything to the graphics card, my program will be faster.",
            "Only if there's a lot to calculate at once. Each command has to be sent there, and this takes a few microseconds, no matter how small it is. For two vectors with 100 numbers, the ordinary processor has long finished by then. And moving data back and forth is slow: a program that calls .item() or .cpu() in every step spends its time waiting. The card pays off for large matrices and large batches."),
    deeper("u-deeper", "What happens inside `backward()`", r"""
Each result knows its `grad_fn`, and each `grad_fn` knows its predecessors (`next_functions`). `backward()` starts with the blame 1, sorts the graph topologically, and calls the way back for each operation: *blame from above times the local Jacobian* (A4.5). The Jacobian itself is never written down.

**A vector as a start.** `y.backward(v)` also works if `y` has several entries: this calculates $\mathbf v^\top J$. With a loss, $v$ is simply 1.

**Leaves.** Only tensors that you've created yourself (leaves) keep their `.grad`. For an intermediate result, you have to call `.retain_grad()` first. That's useful when debugging.

**Functions instead of loops.** `torch.func.vmap` makes a function for a whole batch out of a function for one example. `torch.func.grad`, `jacrev` and `jacfwd` give slopes and Jacobians as functions. This is the style of JAX (C3.7).

**Kinks.** PyTorch takes 0 for the slope of ReLU at exactly 0. A more dangerous place is the root: the slope of $\sqrt x$ at $0$ is infinite, and `0 * inf` gives `nan`. That's why you often see `(d2 + 1e-12).sqrt()`."""),
    summary(["A tensor is an array with a dtype, a device, and (if you want) slopes. Print the shape, dtype and device first when something's wrong.", "Views share their memory. `reshape` joins and splits, `permute` changes the order.",
             "(n, 1) minus (n) gives (n, n), without an error message. Compare the shapes before each loss.", "`backward()` adds the slopes to the old ones. So clear them in each step.", "Forwards, backwards, step in `no_grad`, clear. For adding up: `loss.item()`."],
            [r"(n, 1) - (n) \to (n, n)", r"\texttt{w.grad} \mathrel{+}= \frac{\partial L}{\partial w}"]),
]

REINFORCE = ([
    trace_block("r-trace", "Follow the shapes through a small network", TRACE, ["32 pictures with 28 × 28 pixels.", "PyTorch wants (batch, colours, height, width).", "All the pixels of a picture in one row.", "This is what picture.reshape(32, -1) gives.", "One weight for each pixel and each of the 10 classes.", "(32, 784) @ (784, 10): the inner numbers cancel out.", "float32 needs 4 bytes per number."], [(2, "row"), (6, "memory")]),
    runnable("r-code-shapes", "Broadcasting as a program (this one runs here in the browser)", SHAPES, ()),
    C_WORK,
    C_CHECK,
    spot("Find the flaw", [r"In each step, the program calculates `loss = ((X @ w - y) ** 2).mean()`.", r"Then it calls `loss.backward()`.", r"Then, inside `torch.no_grad()`, it calculates `w -= 0.1 * w.grad`, and goes straight on to the next step.", r"After 100 steps, it prints `loss.item()`."], 2,
         r"The slopes are never cleared. In step 2, `w.grad` contains the sum of the first two slopes, in step 100, of all hundred. The steps get longer and longer, and the loss swings or explodes. It works like momentum with $\beta = 1$ (A6.2): a ball without any friction. Add `w.grad = None`."),
    matching("Which command?", [("(32, 1) → (32)", "squeeze(1)"), ("(32) → (32, 1)", "unsqueeze(1)"), ("(28, 28, 3) → (3, 28, 28)", "permute(2, 0, 1)"), ("(32, 1, 28, 28) → (32, 784)", "reshape(32, -1)"), ("tensor(0.25) → 0.25", "item()")],
             "The −1 in reshape means: calculate this place yourself."),
    cards([("What are the three things you print first when something goes wrong?", "shape, dtype, device."), ("view or copy: from_numpy, tensor, permute, clone?", "View, copy, view, copy."), ("Why do you call zero_grad()?", "Because backward() adds the new slopes to the old ones."),
           ("What's no_grad for?", "For the step and for predictions: nothing is recorded."), ("Why total += loss.item() and not total += loss?", "Otherwise the graph of every step stays in the memory."), ("(n, 1) minus (n)?", "(n, n). No error message, but nonsense.")]),
    explain("In 3–5 sentences, explain to a friend what `loss.backward()` does, and what it does NOT do.", "While the loss is being calculated, PyTorch records every operation in a graph. loss.backward() walks through this graph from the end to the beginning and uses the chain rule to calculate the slope of the loss for each weight that has requires_grad. It adds these slopes to weight.grad. It doesn't change any weight: that's the job of the step afterwards. It also doesn't clear old slopes, so you have to do that yourself in each step.",
            ["The operations are recorded in a graph on the way there", "Backwards through the graph with the chain rule", "The slopes are ADDED to .grad", "It changes no weights and clears nothing"]),
], practices([
    ("calculator", r"`A` has the shape $(16, 1, 64)$, `B` has $(8, 64)$, `c` has $(64)$, `d` has $(16)$. Which shape do these give, or do they fail? (a) `A + B` (b) `A * c` (c) `A + d` (d) `B @ c` (e) `A.squeeze(1) @ B.T` (f) What do you have to do with `d` in order to multiply each of the 16 blocks of `A` by its own number?",
     r"""**(a)** Aligned on the right: $(16, 1, 64)$ and $(8, 64)$. $64 = 64$ ✓, $1$ meets $8$ → $8$, $16$ meets nothing. Result $(16, 8, 64)$: each of the 16 with each of the 8.

**(b)** $(16, 1, 64)$.

**(c)** $64$ meets $16$: an error. You wanted the 16 in *front*, but broadcasting aligns on the right.

**(d)** Matrix times vector: $(8)$.

**(e)** $(16, 64)$ times $(64, 8)$ gives $(16, 8)$: all the dot products between two groups of vectors. This is the shape of *attention* (D3).

**(f)** `d` needs the shape $(16, 1, 1)$: `d.reshape(16, 1, 1)`, or `d[:, None, None]`."""),
    ("help", "A colleague trains a network for house prices. The loss falls from 9.1 to 4.0 and then stays there. He's tried three learning rates and a larger network. He shows you this: `pred = net(X)` with the shape `(256, 1)`, `y` with the shape `(256,)`, `loss = ((pred - y) ** 2).mean()`. All the predictions are around 5.2. What's happened, and how do you prove it to him?",
     r"""**The shapes.** `pred - y` is $(256, 1) - (256)$, so $(256, 256)$. Every prediction is compared with *all* the prices.

**Why exactly 4.0 and 5.2?** For each house, the loss now demands: *be as close as possible to all 256 prices at once.* The best answer is their mean, for every house the same. So $5.2$ is the mean of the prices, and what's left ($4.0$) is their variance. A larger network can't change that, because the *task* is wrong.

**The proof, in two lines:** print `(pred - y).shape`. And calculate `y.mean()` and `y.var()`: if they're $5.2$ and $4.0$, the case is closed.

**The repair:** `pred.squeeze(1)`, or `y.unsqueeze(1)`. And for the future, `assert pred.shape == y.shape`.

**A good habit for every new model:** calculate the loss of the simplest possible answer first (here the mean, with classes $\ln K$). If the training stops *exactly there*, the network isn't too weak. It isn't learning anything from the input."""),
    ("help", "This program becomes slower and slower, and after 20 minutes, it stops with *out of memory*: `history = []`, and then in every step: `loss = f(batch); loss.backward(); step(); history.append(loss)`. At the end, a curve is to be drawn from `history`. What's the matter? Name two more places in a training program where the same thing can happen.",
     r"""**What's the matter:** `loss` isn't just a number. It's the end of a thread on which its whole graph hangs. `backward()` does free most of the saved intermediate values, but the tensor itself and the nodes of the graph stay alive as long as the list holds them. On a graphics card, each of them also occupies a piece of memory there.

**The repair:** `history.append(loss.item())`. (Or `loss.detach()`, if you don't want to wait for the card in every step.)

**Two more places:**

1. *The validation without `no_grad`.* The predictions for 10,000 examples are collected in a list, each with its complete graph, and nobody ever calls `backward()`. This fills the memory much faster than the example above.

2. *A state that's passed on*, for example in recurrent networks, or a sliding mean of the weights: `mean = 0.99 * mean + 0.01 * w` hangs one more link on the chain in every step. The cure: `w.detach()`.

**How do you find something like this?** Print the memory used every 100 steps (`torch.cuda.memory_allocated()`). In a healthy program, the number stays the same after the first few steps. If it rises steadily, something's being kept."""),
    ("help", "**An open problem. There's no recipe this time.** Your team has a program in NumPy that has been calculating the prices for a delivery service for years: 800 lines, with 30 hand-tuned constants (price per km, extra charge for rain, discount for regular customers ...). Somebody says: *\"Let's rewrite this in PyTorch. Then `backward()` can find the best constants.\"* Is this a good idea? What would have to be true for it to work? How would you go about it, and how would you notice that it's gone wrong?",
     r"""There isn't only one right answer. A good one weighs up these thoughts:

**The idea is better than it sounds.** A program in which the constants are the "weights" is just a very small network with a strange structure. With 30 numbers instead of millions, it needs little data, and afterwards you can *read* every one of them. This is called differentiable programming.

**But first: best in what sense?** `backward()` needs *one* number that's to become smaller. The difference from the old prices? Then the old constants come out. The profit? Then you'd have to know how customers *react* to prices, and this isn't in the program. This question is the real work, and PyTorch doesn't help with it.

**Where are there slopes at all?** Look for places where the thread breaks:
- *Conditions:* `if distance > 5`. For the extra charge, there's a slope, but *none* for the limit 5. If that's to be learned as well: replace the hard step with a soft one (sigmoid).
- *Rounding* to whole rupees: the slope is 0. Leave it out while tuning, and round at the very end.
- *Counting, sorting, looking up in a table* by a key: no slope for the choice.

**How I'd go about it:**
1. Don't rewrite everything. Only the core, perhaps 100 lines.
2. Compare: old and new program on 10,000 real orders. They have to agree to the last cent *before* anything's tuned. (Take `float64`!)
3. Check the slopes for three constants with tiny steps.
4. Start from the *old* constants, not from random numbers, and set limits: no negative price per kilometre.
5. Keep the last two months for testing.

**The alternative:** with 30 constants, you can also do without any slopes: try things out, for example with random search or Bayesian optimization (B6.5). It needs more runs, but works with the old program *as it is*. If one run takes a second, I'd try this first!

**How do you notice that it's gone wrong?** The loss gets better, but a constant has a value that no human can explain: *discount for regular customers: −14%*. Then two constants are balancing each other out, or the data are missing something. So show the 30 numbers to somebody who knows the business. And before it goes live: on a small share of the orders first, with an upper limit for each price.

If you've found the steps and rounding, you've understood autograd. If you began with "best in what sense?", you've understood the job."""),
]))

PRACTICE = (maths([
    (r"**In the notebook: Practice 1** (the mean of the real words). Which check number does it print?", P1, 0.001, "Open the notebook with one of the buttons in the Understand stage. The problem is under *Part 2: Practice*."),
    (r"**In the notebook: Practice 2** (roll down any hill). Which check number does it print?", P2, 0.001, "If one step is right but 100 steps are wrong, the slopes are probably adding up."),
    (r"`X` has the shape $(64, 3, 32, 32)$. How many columns does `X.reshape(64, -1)` have?", "3072", 0.001, r"$3 \cdot 32 \cdot 32$"),
    (r"How many bytes does a `float32` tensor with the shape $(100, 250)$ need?", "100000", 0.001, r"$25{,}000 \cdot 4$"),
    (r"$(5, 1, 4)$ plus $(3, 1)$: how many numbers does the result contain?", "60", 0.001, r"Aligned on the right: $(5, 3, 4)$."),
    (r"`w = 2`, `loss = (3 * w - 1) ** 2`. What's in `w.grad` after `loss.backward()`?", "30", 0.001, r"$2 \cdot 5 \cdot 3$"),
    (r"The same program calls this twice (the loss is calculated anew each time), without clearing. What's in `w.grad` now?", "60", 0.001, "The slopes add up."),
    (r"`x = torch.arange(6).reshape(2, 3)`. What's `x.T[2, 1]`?", "5", 0.001, r"The same as `x[1, 2]`."),
    (r"`x = torch.arange(6).reshape(2, 3)`. What's `x.reshape(3, 2)[2, 0]`?", "4", 0.001, r"The rows are $(0, 1), (2, 3), (4, 5)$."),
]), coding([
    ("This one runs here in the browser. Write `broadcast(a, b)`: two shapes (tuples) give the shape of the result, or `None` if they don't fit together.",
     "def broadcast(a, b):\n    # TODO\n    return ()\n\nprint(broadcast((32, 1), (32,)))",
     "def broadcast(a, b):\n    n = max(len(a), len(b))\n    a, b = (1,) * (n - len(a)) + tuple(a), (1,) * (n - len(b)) + tuple(b)\n    if any(x != y and 1 not in (x, y) for x, y in zip(a, b)):\n        return None\n    return tuple(max(x, y) for x, y in zip(a, b))\n\nprint(broadcast((32, 1), (32,)))",
     "assert broadcast((32, 1), (32,)) != (), 'nothing is calculated yet'\nassert broadcast((32, 1), (32,)) == (32, 32)\nassert broadcast((32, 10), (10,)) == (32, 10)\nassert broadcast((32, 10), (32,)) is None, 'aligned on the right: 10 meets 32'\nassert broadcast((16, 1, 64), (8, 64)) == (16, 8, 64)\nassert broadcast((), (3,)) == (3,), 'a single number fits everything'",
     ["Fill the shorter shape with ones on the LEFT.", "Each pair: equal, or one of them is 1."]),
    ("Write `place(index, shape)`: at which position in the long row of the memory is the entry `index`? Example: in a tensor `(2, 3)`, the entry `(1, 2)` is at position 5. (That's how a view works.)",
     "def place(index, shape):\n    # TODO\n    pass\n\nprint(place((1, 2), (2, 3)))",
     "def place(index, shape):\n    position = 0\n    for i, n in zip(index, shape):\n        position = position * n + i\n    return position\n\nprint(place((1, 2), (2, 3)))",
     "assert place((1, 2), (2, 3)) is not None, 'nothing is returned yet'\nassert place((1, 2), (2, 3)) == 5\nassert place((0, 0, 0), (4, 5, 6)) == 0\nassert place((3, 4, 5), (4, 5, 6)) == 119\nassert place((2, 0, 1), (3, 4, 5)) == 41",
     ["The last place counts single steps, the one before it whole rows.", "From the left: `position = position * n + i`."]),
    ("Write `resolve(shape, wanted)`: what `reshape` does with a `-1`. `wanted` may contain one `-1`. Return the finished shape as a tuple, or `None` if the numbers don't work out.",
     "def resolve(shape, wanted):\n    # TODO\n    return ()\n\nprint(resolve((64, 3, 32, 32), (64, -1)))",
     "import math\n\ndef resolve(shape, wanted):\n    total = math.prod(shape)\n    known = math.prod(n for n in wanted if n != -1)\n    if -1 not in wanted:\n        return tuple(wanted) if known == total else None\n    if known == 0 or total % known:\n        return None\n    return tuple(total // known if n == -1 else n for n in wanted)\n\nprint(resolve((64, 3, 32, 32), (64, -1)))",
     "assert resolve((64, 3, 32, 32), (64, -1)) != (), 'nothing is calculated yet'\nassert resolve((64, 3, 32, 32), (64, -1)) == (64, 3072)\nassert resolve((2, 6), (3, 4)) == (3, 4)\nassert resolve((2, 6), (5, 2)) is None\nassert resolve((2, 6), (5, -1)) is None, '12 is not divisible by 5'\nassert resolve((2, 6), (-1,)) == (12,)",
     ["The number of entries has to stay the same.", "The -1 is the total divided by the product of the others, if it divides evenly."]),
]), concepts([
    ("Why does the graph belong to one forward pass, and not to the network?", ["To save electricity", "It's recorded while calculating, so each pass can look different (with if and for)", "Because networks have no graph", "Because it's stored on the graphics card"], 1, "The graph is built anew each time, and thrown away after `backward()`. That's why ordinary Python code is allowed in a network."),
    ("Which of these should NOT be inside `torch.no_grad()`?", ["The calculation of the training loss", "The step", "The accuracy on the validation data", "A prediction for a customer"], 0, "The training loss needs its graph. Without it, `backward()` has nothing to walk through (message no. 4)."),
    ("`x.reshape(3, 28, 28)` for a picture that was stored as (28, 28, 3). What do you get?", ["The right picture", "An error message", "A tensor with the right shape and mixed-up pixels", "A black picture"], 2, "The number of entries is right, so there's no error message. But the order of the numbers hasn't been changed. You need `permute(2, 0, 1)`."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which statements are true? Select all.", [0, 2, 3], "`backward()` changes no weights. `from_numpy` shares its memory with the array.", {"options": ["`permute` doesn't copy any numbers", "`loss.backward()` changes the weights", "The usual dtype for weights is `float32`", "Slopes are added to the old ones", "`torch.from_numpy(x)` always makes a copy"]}),
    ("numerical", "Numerical", "`P` has the shape (10, 1) and `y` has the shape (10,). How many numbers does `P - y` contain?", "100", r"$(10, 1) - (10) \to (10, 10)$.", {"tolerance": 0.001}),
    ("true-false", "Theory", "`reshape(28, 28, 3)` and `permute(1, 2, 0)` do the same with a tensor of the shape (3, 28, 28).", 1, "False: they give the same shape, but `reshape` mixes up the pixels.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", "`a = 2`, `b = 5`, both with `requires_grad`. `loss = a * b + a ** 2`. What's in `a.grad` after `backward()`?", "9", r"$b + 2a = 5 + 4$. Two paths are added up.", {"tolerance": 0.001}),
    ("mcq", "Intuition", "Why does the step belong inside `torch.no_grad()`?", 3, "Changing the weights isn't part of the network's calculation. Without `no_grad`, PyTorch refuses to overwrite a weight that's being recorded.", {"options": ["Because it's faster on the graphics card", "Because the slopes would be deleted otherwise", "So that the loss gets smaller", "Because the change of the weights shouldn't be recorded in the graph"]}),
    ("numerical", "Numerical", "How many megabytes (1 MB = 1,000,000 bytes) do 5 million weights need with `float32`?", "20", r"$5{,}000{,}000 \cdot 4$ bytes.", {"tolerance": 0.001}),
    ("debugging", "Coding", "After a few hundred steps, the memory is full. Which line is to blame?", 2, "`total` holds on to the graph of every step. `loss.item()` is only a number.", {"code": "total = 0\nfor X, y in batches:\n    loss = f(X, y)\n    loss.backward()\n    step()\n    total += loss", "options": ["loss = f(X, y)", "loss.backward()", "total += loss", "total = 0"]}),
    ("interpretation", "Practical", "`RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn`. What's the most likely cause?", 1, "The thread from the loss to the weights has been cut, or was never there.", {"options": ["The graphics card is full", "The loss isn't connected to any weight with `requires_grad`: perhaps it was calculated inside `no_grad`, or after `detach()`", "The learning rate is too large", "The shapes don't match"]}),
    ("ordering", "Practical", "Bring the four beats of the training into the right order (starting with the loss).", [2, 0, 3, 1], "Forwards, backwards, step, clear.", {"items": ["loss.backward()", "Set the slopes to None", "Calculate the loss", "Change the weights inside no_grad"]}),
    ("interview", "Intuition", "An interviewer asks: *\"What happens when you call `loss.backward()`, and what are typical mistakes around it?\"* Write your answer, then tick the points you covered.",
     ["A dynamic graph is recorded during the forward pass; backward applies the chain rule in reverse topological order", "The gradients are accumulated in .grad of the leaf tensors, so they have to be cleared every step", "The graph is freed afterwards; a second backward needs a new forward pass (or retain_graph)", "Update and evaluation run under no_grad; use item() or detach() for logging, otherwise memory leaks", "Silent broadcasting, e.g. (n, 1) against (n,), gives a wrong loss without an error"], "Give an example of a mistake that you've made yourself. That's more convincing than a perfect list.", {}),
])

APPLY, SOLUTION = number_apply(r"""
**Your C1.7 network, this time with the electric mill.** You write everything in the notebook. The tests are waiting there, too. When a milestone is right, its check cell prints a **check number**. Type the three numbers into the editor here, and run the tests.

[Open the notebook in Colab](https://colab.research.google.com/github/yellowgram1543/VEXT/blob/master/notebooks/c3-1-tensors-and-autograd.ipynb) (the milestones are under *Part 3: Apply*).

1. `standardise`, `distances`, `accuracy`: think in shapes, without a single loop.
2. `forward`, `loss`, `slopes`: a network, and `autograd` does the way back.
3. `make_net`, `train`: He initialization, and a network that separates a ring from its middle.

Then compare with your solution from C1.7: which lines have disappeared? And try a few things out: 3 hidden neurons instead of 16, a rate of 5, five layers.""", [A1, A2, A3], [
    ("Think in shapes", "Standardise, all distances at once, and the accuracy."), ("A network and its slopes", "Forwards, a stable loss, and the slopes from autograd."), ("Train it", "He initialization, the four beats, and a ring of points.")], nb.file)
open(os.path.join(HERE, "solutions", SLUG + ".apply.py"), "w", encoding="utf-8").write("# The check numbers that the notebook prints. The solutions of the milestones are in ../c3_1_tensors.py\n" + SOLUTION)

write_chapter(MODULE, "pt-tensors", SLUG, "Tensors and Autograd", [
    ("tensor", "A block of numbers with a shape, a kind of number (dtype) and a place (device)."),
    ("dtype", "The kind of number in a tensor. Usual for weights: float32, with 4 bytes and about 7 digits."),
    ("device", "Where a tensor is stored: cpu (ordinary memory) or cuda (graphics card)."),
    ("view", "Another way of looking at the same numbers in memory. If you change the view, you change the original."),
    ("broadcasting", "Shapes are aligned on the right, and places with a 1 are repeated until they fit."),
    ("autograd", "PyTorch's record of all calculations, from which it works out the slopes backwards."),
    ("leaf", "A tensor that you've created yourself, such as a weight. Only leaves keep their slope in .grad."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, APPLY)
