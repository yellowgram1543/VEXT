"""
Generates C3.2 "nn.Module" and its notebook notebooks/c3-2-nn-module.ipynb (in our own words).

Run from the repo root (needs torch, numpy and scikit-learn):
    python3 scripts/content/pytorch-practice/c3_2_modules.py
Check with scripts/content/verify_chapter.py (this doesn't need torch).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from chapter_kit import *  # noqa: E402,F403
from notebook_kit import Notebook, output_apply, output_question  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

MODULE, SLUG = "pytorch-practice", "02-nn-module"
torch.set_num_threads(1)

nb = Notebook("c3-2-nn-module", "C3.2 nn.Module", r"""
This notebook belongs to the VEXT chapter *nn.Module*. It has three parts:

1. **Lesson cells:** the programs from the page. Guess first, then run.
2. **Practice:** two problems with tests.
3. **Apply:** three milestones. At the end, your own network reads a house number.

Run the first cell below before anything else. Your changes are only kept if you choose *File → Save a copy in Drive*.
""", """import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits


def digits():
    \"\"\"1,797 small pictures of digits: 1,200 for training, the rest for testing.\"\"\"
    X, y = load_digits(return_X_y=True)
    X, y = torch.tensor((X - X.mean()) / X.std(), dtype=torch.float32), torch.tensor(y)
    order = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
    return X[order[:1200]], y[order[:1200]], X[order[1200:]], y[order[1200:]]


print('PyTorch', torch.__version__.split('+')[0])""")

nb.text("## Part 1: The lesson")
C_FIRST = nb.code("u-nb-first", "Your first module", """class Net(nn.Module):
    def __init__(self):
        super().__init__()                  # always the first line
        self.first = nn.Linear(64, 32)      # 64 numbers in, 32 out
        self.second = nn.Linear(32, 10)

    def forward(self, x):
        return self.second(F.relu(self.first(x)))

net = Net()
batch = torch.zeros(5, 64)                  # five pictures
print(net)
print('shape of the output:', tuple(net(batch).shape))
print('numbers to learn:', sum(p.numel() for p in net.parameters()))""", "How many numbers does this network have to learn? Calculate: weights and biases of both layers.")
C_NAMES = nb.code("u-nb-names", "Every weight has a name", """net = nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 2))
for name, p in net.named_parameters():
    print(f'{name:<10} {tuple(p.shape)}  learns: {p.requires_grad}')
print('the middle part has', len(list(net[1].parameters())), 'weights')
print('one of them:', net[2].bias.shape, '| its module:', net.get_submodule('2'))""", "A `Linear(4, 3)` has 4 inputs and 3 outputs. Which shape does its weight have: (4, 3) or (3, 4)?")
C_MOVE = nb.code("u-nb-move", "From your list of pairs to a module", """torch.manual_seed(0)
pairs = [(torch.randn(4, 3), torch.zeros(3)), (torch.randn(3, 2), torch.zeros(2))]     # as in C3.1: W is (in, out)

def old(x):
    for i, (W, b) in enumerate(pairs):
        x = x @ W + b
        if i < len(pairs) - 1: x = F.relu(x)
    return x

class New(nn.Module):
    def __init__(self, pairs):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(*W.shape) for W, b in pairs)
        with torch.no_grad():
            for layer, (W, b) in zip(self.layers, pairs):
                layer.weight.copy_(W.T)     # the other way round!
                layer.bias.copy_(b)

    def forward(self, x):
        *front, last = self.layers
        for layer in front: x = F.relu(layer(x))
        return last(x)

x = torch.randn(5, 4)
new = New(pairs)
print('the same result:', torch.allclose(old(x), new(x)))
print([n for n, _ in new.named_parameters()])""", "The weights of the old network are copied into the new one. What has to be done to `W` first?")
C_LINEAR = nb.code("u-nb-linear", "Look inside nn.Linear", """torch.manual_seed(0)
layer = nn.Linear(100, 50)
x = torch.randn(8, 100)
by_hand = x @ layer.weight.T + layer.bias
print('the same as by hand:', torch.allclose(layer(x), by_hand))
print('largest weight:', round(layer.weight.abs().max().item(), 3), '| 1 / root of 100 =', 0.1)
nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')     # the _ at the end: changes it in place
nn.init.zeros_(layer.bias)
print('spread after He:', round(layer.weight.std().item(), 3), '| root of 2/100 =', round(math.sqrt(2 / 100), 3))""", "Does `nn.Linear` calculate $X W$ or $X W^T$?")
C_LIST = nb.code("u-nb-list", "The layers that nobody saw", """class Deep(nn.Module):
    def __init__(self, registered):
        super().__init__()
        layers = [nn.Linear(32, 32) for _ in range(3)]
        self.hidden = nn.ModuleList(layers) if registered else layers
        self.out = nn.Linear(32, 10)

    def forward(self, x):
        for layer in self.hidden:
            x = F.relu(layer(x))
        return self.out(x)

for registered in (False, True):
    net = Deep(registered)
    print('ModuleList' if registered else 'plain list', '->', tuple(net(torch.zeros(1, 32)).shape), sum(p.numel() for p in net.parameters()), 'numbers to learn')""", "Both networks calculate the same. Do they also have the same number of weights to learn?")
C_BUFFER = nb.code("u-nb-buffer", "Three kinds of numbers", """class Scale(nn.Module):
    def __init__(self):
        super().__init__()
        self.factor = nn.Parameter(torch.ones(2))              # is learned
        self.register_buffer('mean', torch.tensor([5.0, 7.0]))  # belongs to it, but isn't learned
        self.loose = torch.tensor([1.0, 1.0])                   # nobody knows about this one

    def forward(self, x):
        return (x - self.mean) * self.factor

m = Scale()
print('learned:', [n for n, _ in m.named_parameters()])
print('saved  :', list(m.state_dict()))
m.to(torch.float64)                                             # works the same way with .to('cuda')
print('after .to():', m.factor.dtype, m.mean.dtype, m.loose.dtype)""", "Three tensors: `factor`, `mean` and `loose`. Which of them move along when you call `m.to(...)`?")
C_LOSS = nb.code("u-nb-loss", "The loss wants scores, not probabilities", """scores = torch.tensor([[2.0, 1.0, 0.0]])
right = torch.tensor([0])
print('probabilities :', [round(v, 3) for v in scores.softmax(1)[0].tolist()])
print('by hand       :', round(-math.log(scores.softmax(1)[0, 0].item()), 4))
print('cross_entropy :', round(F.cross_entropy(scores, right).item(), 4))
print('with softmax first (wrong!):', round(F.cross_entropy(scores.softmax(1), right).item(), 4))
perfect = torch.tensor([[1.0, 0.0, 0.0]])
print('even a perfect answer gets :', round(F.cross_entropy(perfect, right).item(), 4))
yes_no = torch.tensor([0.5, -1.0])
t = torch.tensor([1.0, 0.0])
print('yes/no:', round(F.binary_cross_entropy_with_logits(yes_no, t).item(), 4), '=', round(F.binary_cross_entropy(yes_no.sigmoid(), t).item(), 4))""", "`F.cross_entropy` already contains the softmax. What happens to the loss if you put one in front of it as well?")
C_HEADS = nb.code("u-nb-heads", "Two inputs, two outputs, one trunk", """class Parcel(nn.Module):
    def __init__(self, cities=12):
        super().__init__()
        self.city = nn.Embedding(cities, 4)                     # a city becomes 4 numbers
        self.trunk = nn.Sequential(nn.Linear(6 + 4, 16), nn.ReLU())
        self.heads = nn.ModuleDict({'hours': nn.Linear(16, 1), 'late': nn.Linear(16, 1)})

    def forward(self, numbers, city):
        h = self.trunk(torch.cat([numbers, self.city(city)], dim=1))
        return {name: head(h).squeeze(1) for name, head in self.heads.items()}

torch.manual_seed(0)
net = Parcel()
numbers, city = torch.randn(8, 6), torch.randint(0, 12, (8,))
out = net(numbers, city)
print({k: tuple(v.shape) for k, v in out.items()})
hours, late = torch.rand(8) * 48, torch.randint(0, 2, (8,)).float()
loss = F.mse_loss(out['hours'], hours / 48) + 0.5 * F.binary_cross_entropy_with_logits(out['late'], late)
loss.backward()
print('the trunk learns from both tasks:', net.trunk[0].weight.grad.abs().sum().item() > 0)
print('cities with a slope:', int((net.city.weight.grad.abs().sum(1) > 0).sum()), 'of 12 | different cities in the batch:', len(city.unique()))""", "The network gets 6 numbers and a city, and says two things: how many hours, and whether it'll be late. Which cities get a slope?")
C_OPT = nb.code("u-nb-opt", "What an optimizer does", """w = nn.Parameter(torch.tensor(3.0))
optimizer = torch.optim.SGD([w], lr=0.1, momentum=0.9)
by_hand, v = 3.0, 0.0
for step in range(3):
    optimizer.zero_grad()                   # clear the old slopes
    loss = w ** 2
    loss.backward()                         # new slopes
    optimizer.step()                        # change the weights
    v = 0.9 * v + 2 * by_hand               # the formula from A6.2
    by_hand -= 0.1 * v
    print(f'step {step + 1}: optimizer {w.item():.4f}   by hand {by_hand:.4f}')""", "The loss is $w^2$, the start is 3, the rate 0.1, momentum 0.9. Where is `w` after the first step, and after the second?")
C_MODE = nb.code("u-nb-mode", "Training and examination are two modes", """torch.manual_seed(0)
net = nn.Sequential(nn.Linear(4, 1000), nn.Dropout(0.5))
x = torch.ones(1, 4)
net.train()
a, b = net(x), net(x)
print('training: twice the same?', torch.equal(a, b), '| zeros:', round((a == 0).float().mean().item(), 1))
net.eval()
c, d = net(x), net(x)
print('examination: twice the same?', torch.equal(c, d), '| zeros:', (c == 0).float().mean().item())
kept = a != 0
print('what was kept is larger by the factor', round((a[kept] / c[kept]).mean().item(), 2))
print('does eval() switch off the slopes?', not c.requires_grad)""", "With dropout 0.5, half of the numbers become 0 during the training. What happens to the other half?")
C_TRAIN = nb.code("u-nb-train", "The whole training", """Xtr, ytr, Xte, yte = digits()
torch.manual_seed(0)
net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 10))
optimizer = torch.optim.SGD(net.parameters(), lr=0.05, momentum=0.9)

@torch.no_grad()                            # no graph in this whole function
def accuracy(net, X, y):
    net.eval()
    right = (net(X).argmax(dim=1) == y).float().mean().item()
    net.train()
    return right

print(f'before: {accuracy(net, Xte, yte):.0%}')
for epoch in range(1, 9):
    for batch in torch.randperm(len(Xtr)).split(32):
        loss = F.cross_entropy(net(Xtr[batch]), ytr[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    if epoch in (1, 2, 8):
        print(f'epoch {epoch}: {accuracy(net, Xte, yte):.0%} right on new pictures')""", "Ten digits, so pure guessing is right 10% of the time. What do you expect after one epoch, and after eight?")
C_HOOK = nb.code("u-nb-hook", "Look into every layer, without changing the network", """torch.manual_seed(0)
net = nn.Sequential(*[part for _ in range(10) for part in (nn.Linear(64, 64), nn.ReLU())])
x = torch.randn(200, 64)
spreads = []
def note(module, inputs, output):           # is called after each ReLU
    spreads.append(round(output.pow(2).mean().sqrt().item(), 4))
hooks = [m.register_forward_hook(note) for m in net if isinstance(m, nn.ReLU)]

net(x)
print('default start: layers 1, 5, 10:', spreads[0], spreads[4], spreads[9])

@torch.no_grad()
def he(module):                             # apply() calls this for every part of the network
    if isinstance(module, nn.Linear):
        nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
        nn.init.zeros_(module.bias)
net.apply(he)
spreads.clear()
net(x)
print('He start     : layers 1, 5, 10:', spreads[0], spreads[4], spreads[9])
for h in hooks: h.remove()                  # tidy up
spreads.clear(); net(x)
print('after removing the hooks:', spreads)""", "Ten layers with PyTorch's default start. You know from C2.1 what happens to the signal. Will the hook see it?")
C_STATE = nb.code("u-nb-state", "All the weights in one dictionary", """torch.manual_seed(0)
a = nn.Sequential(nn.Linear(3, 2), nn.ReLU(), nn.Linear(2, 1))
b = nn.Sequential(nn.Linear(3, 2), nn.ReLU(), nn.Linear(2, 1))
x = torch.ones(1, 3)
print('keys:', list(a.state_dict()))
print('equal before:', torch.equal(a(x), b(x)))
b.load_state_dict(a.state_dict())
print('equal after :', torch.equal(a(x), b(x)))
with torch.no_grad(): a[0].weight.zero_()
print('b still has its own numbers:', bool(b[0].weight.abs().sum() > 0))
best = a.state_dict()                       # careful: this is only a VIEW of the weights
kept = copy.deepcopy(a.state_dict())        # and this is a real copy
with torch.no_grad(): a[2].bias.fill_(99)
print('best:', best['2.bias'].tolist(), '| kept changed too:', kept['2.bias'].item() == 99)
wrong = nn.Sequential(nn.Linear(3, 5))
try:
    wrong.load_state_dict(a.state_dict())
except RuntimeError as e:
    print('\\n'.join(line.strip()[:90] for line in str(e).splitlines()[:3]))""", "`best = a.state_dict()`, and then `a` is trained further. Does `best` still contain the old weights?")
C_FREEZE = nb.code("u-nb-freeze", "Keep the front, exchange the end", """torch.manual_seed(0)
net = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))      # imagine: trained on ten digits
for p in net.parameters():
    p.requires_grad_(False)                 # freeze everything
net[2] = nn.Linear(32, 2)                   # a new last layer: 'even' or 'odd'. It isn't frozen
learn = [p for p in net.parameters() if p.requires_grad]
print('numbers altogether:', sum(p.numel() for p in net.parameters()), '| learning:', sum(p.numel() for p in learn))
optimizer = torch.optim.SGD(learn, lr=0.1)
front, end = net[0].weight.clone(), net[2].weight.clone()
loss = F.cross_entropy(net(torch.randn(8, 64)), torch.randint(0, 2, (8,)))
loss.backward()
optimizer.step()
print('front changed:', not torch.equal(front, net[0].weight), '| end changed:', not torch.equal(end, net[2].weight))
print('slope of the front:', net[0].weight.grad)""", "Only the new last layer may learn: 32 inputs, 2 outputs. How many numbers is that?")
C_WORK = nb.code("r-nb-work", "The way you'd do it at work: a network from a few settings", """from dataclasses import dataclass

@dataclass
class Settings:
    inputs: int = 64
    width: int = 48
    blocks: int = 3
    classes: int = 10
    dropout: float = 0.1

class Block(nn.Module):                     # calculates something and ADDS it to what came in
    def __init__(self, s):
        super().__init__()
        self.inner = nn.Sequential(nn.Linear(s.width, s.width), nn.ReLU(), nn.Dropout(s.dropout), nn.Linear(s.width, s.width))
        nn.init.zeros_(self.inner[-1].weight)                   # so at the start, a block changes nothing (C2.1)
        nn.init.zeros_(self.inner[-1].bias)

    def forward(self, x):
        return x + self.inner(x)

class Model(nn.Module):
    def __init__(self, s):
        super().__init__()
        self.settings = s
        self.start = nn.Linear(s.inputs, s.width)
        self.blocks = nn.Sequential(*[Block(s) for _ in range(s.blocks)])
        self.end = nn.Linear(s.width, s.classes)

    def forward(self, x):
        assert x.shape[1:] == (self.settings.inputs,), f'expected (batch, {self.settings.inputs}), got {tuple(x.shape)}'
        return self.end(self.blocks(F.relu(self.start(x))))

X, y, Xte, yte = digits()
torch.manual_seed(0)
model = Model(Settings())
for name, part in model.named_children():
    print(f'{name:<7} {sum(p.numel() for p in part.parameters()):>6} numbers')
print(f'first loss {F.cross_entropy(model(X[:256]), y[:256]).item():.2f} (ln 10 = {math.log(10):.2f})')
silent = [n for n, p in model.named_parameters() if p.grad is None]
F.cross_entropy(model(X[:256]), y[:256]).backward()
print('without a slope before backward():', len(silent), '| after:', sum(p.grad is None for p in model.parameters()))
optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
for _ in range(60):                         # can it learn 32 pictures by heart?
    loss = F.cross_entropy(model(X[:32]), y[:32]); optimizer.zero_grad(); loss.backward(); optimizer.step()
print('32 pictures by heart:', 'yes' if loss.item() < 0.1 else 'no')""", "Before the first long training, four checks: sizes, first loss, slopes, and 32 pictures by heart. What should the first loss be?")
C_TIED = nb.code("r-nb-tied", "One weight in two places", """class Shared(nn.Module):
    def __init__(self, shared):
        super().__init__()
        self.words = nn.Embedding(1000, 16)                     # a table: one row with 16 numbers per word
        self.out = nn.Linear(16, 1000, bias=False)
        if shared:
            self.out.weight = self.words.weight                 # the same object, not a copy

    def forward(self, ids):
        return self.out(self.words(ids))

for shared in (False, True):
    net = Shared(shared)
    print('shared' if shared else 'two   ', sum(p.numel() for p in net.parameters()), 'numbers |', len(list(net.parameters())), 'tensor(s) | names when saving:', list(net.state_dict()))
net(torch.tensor([3, 7])).sum().backward()
print('words 3 and 7 and all the others get a slope:', bool((net.words.weight.grad.abs().sum(1) > 0).all()))
print('what Embedding does:', torch.equal(net.words(torch.tensor([3])), net.words.weight[3:4]))""", "A language model with 1,000 words uses the same table for reading and for writing. How many numbers does that save?")

# ---------------------------------------------------------------------------
# Practice and Apply in the notebook
# ---------------------------------------------------------------------------
nb.text("## Part 2: Practice\n\nWrite your solution, run the cell, and then run the check cell under it. When the tests pass, it prints an output. Paste it on the page, in the *Practice* stage.")
P1 = nb.problem("Practice 1: A table of contents for any network", """
Write `contents(model)`: a list with one line for each parameter, in the usual order: `(name, shape as a tuple, number of entries, does it learn?)`. At the end, one more line: `("total", (), all the entries together, all the entries that learn)`.
""", "def contents(model):\n    # TODO\n    pass", """def contents(model):
    rows = [(n, tuple(p.shape), p.numel(), p.requires_grad) for n, p in model.named_parameters()]
    return rows + [("total", (), sum(r[2] for r in rows), sum(r[2] for r in rows if r[3]))]""", """def check():
    small = nn.Sequential(nn.Linear(3, 2), nn.ReLU(), nn.Linear(2, 1, bias=False))
    small[0].bias.requires_grad_(False)
    out = contents(small)
    assert out is not None, "contents returns nothing yet"
    assert out[:3] == [("0.weight", (2, 3), 6, True), ("0.bias", (2,), 2, False), ("2.weight", (1, 2), 2, True)], f"the lines are not right: {out[:3]}"
    assert out[3] == ("total", (), 10, 8), "the last line: everything together, and everything that learns"
    # And now for real: what's inside a layer of a language model?
    layer = nn.TransformerEncoderLayer(d_model=32, nhead=4, dim_feedforward=64)
    for p in layer.linear1.parameters():
        p.requires_grad_(False)
    rows = contents(layer)
    largest = max(rows[:-1], key=lambda r: r[2])
    return f"{len(rows) - 1} tensors, {rows[-1][2]} numbers, {rows[-1][3]} of them learn\\nthe largest: {largest[0]} with the shape {largest[1]}\\nfrozen: " + ", ".join(r[0] for r in rows if not r[3])""")
P2 = nb.problem("Practice 2: Repair a module", """
This module runs without any error message, and still contains **three mistakes**. Somebody has trained it for a whole night, and it learned badly, couldn't be saved properly, and failed on the graphics card. Repair it. The names of the attributes (`mean`, `hidden`, `out`) have to stay.
""", """class Reader(nn.Module):
    def __init__(self, width, depth, classes, mean):
        super().__init__()
        self.mean = mean
        self.hidden = [nn.Linear(width, width) for _ in range(depth)]
        self.out = nn.Linear(width, classes)

    def forward(self, x):
        x = x - self.mean
        for layer in self.hidden:
            x = F.relu(layer(x))
        return self.out(x).softmax(dim=1)       # the scores for F.cross_entropy""", """class Reader(nn.Module):
    def __init__(self, width, depth, classes, mean):
        super().__init__()
        self.register_buffer("mean", mean)
        self.hidden = nn.ModuleList([nn.Linear(width, width) for _ in range(depth)])
        self.out = nn.Linear(width, classes)

    def forward(self, x):
        x = x - self.mean
        for layer in self.hidden:
            x = F.relu(layer(x))
        return self.out(x)""", """def check():
    torch.manual_seed(0)
    net = Reader(6, 2, 3, torch.arange(6.0))
    assert sum(p.numel() for p in net.parameters()) == 105, "some layers are invisible: parameters() doesn't find them"
    assert "mean" in net.state_dict(), "mean isn't saved with the network, and doesn't move along with .to()"
    assert "mean" not in dict(net.named_parameters()), "mean should not be learned"
    x = torch.randn(4, 6) * 5
    assert not torch.allclose(net(x).sum(dim=1), torch.ones(4)), "F.cross_entropy wants scores, and these are already probabilities"
    by_hand = x - torch.arange(6.0)
    for layer in net.hidden:
        by_hand = F.relu(by_hand @ layer.weight.T + layer.bias)
    assert torch.allclose(net(x), by_hand @ net.out.weight.T + net.out.bias, atol=1e-5), "the calculation itself should stay as it was"
    # And now for real: what is saved now?
    return "saved: " + ", ".join(sorted(net.state_dict())) + f"\\nlearning: {len(list(net.parameters()))} tensors\\nafter .to(float64), mean is {net.to(torch.float64).mean.dtype}""" + '"""')

nb.text("## Part 3: Apply\n\nYou build your own small library: a layer, a network with blocks, and a training. At the end, it reads a house number. Paste the three outputs on the page, in the *Apply* stage.")
A1 = nb.problem("Milestone 1: Your own layer", """
Don't use `nn.Linear` here. Build it yourself.

- `Dense(n_in, n_out)`: a module with the parameters `weight`, shape (n_out, n_in), He start with `torch.randn`, and `bias`, all zeros. It calculates $X W^T + b$.
- `Net(sizes)`: a module for a list such as `[64, 32, 10]`. The layers are in `self.layers` (a `ModuleList` of `Dense`). ReLU after each one except the last.
""", """class Dense(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        # TODO

    def forward(self, x):
        # TODO
        pass


class Net(nn.Module):
    def __init__(self, sizes):
        super().__init__()
        # TODO

    def forward(self, x):
        # TODO
        pass""", """class Dense(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_out, n_in) * math.sqrt(2 / n_in))
        self.bias = nn.Parameter(torch.zeros(n_out))

    def forward(self, x):
        return x @ self.weight.T + self.bias


class Net(nn.Module):
    def __init__(self, sizes):
        super().__init__()
        self.layers = nn.ModuleList([Dense(a, b) for a, b in zip(sizes, sizes[1:])])

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.relu(x)
        return x""", """def check():
    torch.manual_seed(0)
    d = Dense(400, 300)
    names = dict(d.named_parameters())
    assert set(names) == {"weight", "bias"}, f"Dense should have exactly the parameters weight and bias, and it has {sorted(names)}"
    assert tuple(d.weight.shape) == (300, 400), "weight has the shape (n_out, n_in), as in nn.Linear"
    assert d.weight.is_leaf, "wrap the finished numbers in nn.Parameter, and calculate nothing with it afterwards"
    assert abs(d.weight.std().item() / math.sqrt(2 / 400) - 1) < 0.02 and bool((d.bias == 0).all()), "He: variance 2 / n_in. The bias starts at 0"
    x = torch.randn(7, 400)
    with torch.no_grad():
        d.bias += 1
    assert d(x) is not None, "forward returns nothing yet"
    assert torch.allclose(d(x), F.linear(x, d.weight, d.bias), atol=1e-4), "x @ weight.T + bias"
    net = Net([5, 4, 3, 2])
    assert len(list(net.parameters())) == 6, "three layers with two parameters each. Are they in a ModuleList?"
    x = torch.randn(9, 5)
    a = F.relu(net.layers[0](x))
    a = F.relu(net.layers[1](a))
    assert torch.allclose(net(x), net.layers[2](a)), "ReLU after each layer except the last one"
    # And now for real: an identity card for a network
    net = Net([64, 48, 32, 10])
    lines = [f"{n}: {' x '.join(map(str, p.shape))}" for n, p in net.named_parameters() if p.dim() == 2]
    return "\\n".join(lines) + f"\\nnumbers to learn: {sum(p.numel() for p in net.parameters())}"""+'"""')
A2 = nb.problem("Milestone 2: Blocks and groups", """
- `Block(width, dropout)`: two of your `Dense` layers, `first` and `second`, both from width to width. It returns `x + second(dropout(relu(first(x))))`. The weights of `second` start at **zero**, so that the block changes nothing at the beginning.
- `Model(inputs, width, blocks, classes, dropout)`: `start` (Dense), then ReLU, then `blocks` (a `ModuleList`), then `end` (Dense).
- `groups(model, decay)`: two groups for an optimizer. All the parameters with two dimensions get `weight_decay=decay`, all the others (the biases) get `0.0`. Return a list of two dictionaries with the keys `params` and `weight_decay`.
""", """class Block(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        # TODO

    def forward(self, x):
        # TODO
        pass


class Model(nn.Module):
    def __init__(self, inputs, width, blocks, classes, dropout):
        super().__init__()
        # TODO

    def forward(self, x):
        # TODO
        pass


def groups(model, decay):
    # TODO
    pass""", """class Block(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.first, self.second = Dense(width, width), Dense(width, width)
        self.dropout = nn.Dropout(dropout)
        nn.init.zeros_(self.second.weight)

    def forward(self, x):
        return x + self.second(self.dropout(F.relu(self.first(x))))


class Model(nn.Module):
    def __init__(self, inputs, width, blocks, classes, dropout):
        super().__init__()
        self.start = Dense(inputs, width)
        self.blocks = nn.ModuleList([Block(width, dropout) for _ in range(blocks)])
        self.end = Dense(width, classes)

    def forward(self, x):
        x = F.relu(self.start(x))
        for block in self.blocks:
            x = block(x)
        return self.end(x)


def groups(model, decay):
    matrices = [p for p in model.parameters() if p.dim() == 2]
    others = [p for p in model.parameters() if p.dim() != 2]
    return [{"params": matrices, "weight_decay": decay}, {"params": others, "weight_decay": 0.0}]""", """def check():
    torch.manual_seed(0)
    b = Block(16, 0.5)
    x = torch.randn(10, 16)
    assert b(x) is not None, "Block returns nothing yet"
    assert torch.equal(b(x), x), "at the start, a block should give back exactly what came in: the weights of second are 0"
    with torch.no_grad():
        b.second.weight.copy_(torch.eye(16))
    assert not torch.equal(b(x), b(x)), "in training mode, dropout should make a difference"
    b.eval()
    assert torch.allclose(b(x), x + F.relu(b.first(x))), "x + second(dropout(relu(first(x))))"
    m = Model(64, 24, 3, 10, 0.1)
    out = m(torch.randn(5, 64))
    assert out is not None and tuple(out.shape) == (5, 10), "the model should give (batch, classes)"
    assert len(list(m.parameters())) == 16, "start, 3 blocks with 2 layers each, end: 8 layers, 16 parameters"
    g = groups(m, 0.01)
    assert g is not None, "groups returns nothing yet"
    assert [d["weight_decay"] for d in g] == [0.01, 0.0] and [len(d["params"]) for d in g] == [8, 8]
    # And now for real: what does weight decay do in one step, if there are no other slopes?
    opt = torch.optim.SGD(g, lr=1.0)
    with torch.no_grad():
        for p in m.parameters():
            p.fill_(2.0)
    for p in m.parameters():
        p.grad = torch.zeros_like(p)
    opt.step()
    sizes = [sum(p.numel() for p in d["params"]) for d in g]
    return f"{sizes[0]} weights shrink from 2 to {m.start.weight[0, 0].item():.2f}\\n{sizes[1]} biases stay at {m.start.bias[0].item():.2f}\\nthe third block is called blocks.{[n for n, _ in m.blocks.named_children()][2]}"""+'"""')
CHOICE = {}


def find_digits():
    """Which test pictures does nearly every network read correctly, with a large margin? Only they go into the house number."""
    names = dict(nb.names) | nb.solved
    Xtr, ytr, Xte, yte = names["digits"]()
    margin = torch.full((len(yte),), 99.0)
    for seed in range(6):
        torch.manual_seed(seed)
        m = names["Model"](64, 48, 2, 10, 0.1)
        opt = torch.optim.SGD(names["groups"](m, 1e-4), lr=0.05, momentum=0.9)
        for _ in range(6):
            for j in torch.randperm(1200).split(32):
                opt.zero_grad()
                F.cross_entropy(m(Xtr[j]), ytr[j]).backward()
                opt.step()
        m.eval()
        with torch.no_grad():
            S = m(Xte)
        own = S[torch.arange(len(yte)), yte]
        S[torch.arange(len(yte)), yte] = -99
        margin = torch.minimum(margin, own - S.max(1).values)
    for d in range(10):
        ok = torch.where(yte == d)[0]
        CHOICE[d] = ok[margin[ok].argsort(descending=True)[:3]].tolist()
    print("margins", {d: [round(margin[i].item(), 1) for i in v] for d, v in CHOICE.items()})


find_digits()
HOUSE = [CHOICE[2][0], CHOICE[7][0], CHOICE[1][0], CHOICE[8][0], CHOICE[2][1]]
A3 = nb.problem("Milestone 3: Train it, and read", """
- `train(model, X, y, epochs, rate)`: SGD with momentum 0.9 and your `groups` (decay `1e-4`), batches of 32, shuffled anew in every epoch. Returns a list with the mean loss of each epoch (plain numbers). The model itself is changed.
- `predict(model, X)`: the predicted classes. In examination mode, without a graph. Afterwards, the model has to be **in the same mode as before**, whichever that was.
- `best_of(model, X, y, Xval, yval, rounds, rate)`: trains one epoch at a time, `rounds` times, and remembers the weights with the best accuracy on `Xval`. At the end, the model has *these* weights. Returns the best accuracy.
""", """def train(model, X, y, epochs, rate):
    # TODO
    pass


def predict(model, X):
    # TODO
    pass


def best_of(model, X, y, Xval, yval, rounds, rate):
    # TODO
    pass""", """def train(model, X, y, epochs, rate):
    optimizer = torch.optim.SGD(groups(model, 1e-4), lr=rate, momentum=0.9)
    model.train()
    history = []
    for _ in range(epochs):
        total = 0.0
        for j in torch.randperm(len(X)).split(32):
            loss = F.cross_entropy(model(X[j]), y[j])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(j)
        history.append(total / len(X))
    return history


@torch.no_grad()
def predict(model, X):
    before = model.training
    model.eval()
    out = model(X).argmax(dim=1)
    model.train(before)
    return out


def best_of(model, X, y, Xval, yval, rounds, rate):
    best, kept = -1.0, None
    for _ in range(rounds):
        train(model, X, y, 1, rate)
        right = (predict(model, Xval) == yval).float().mean().item()
        if right > best:
            best, kept = right, copy.deepcopy(model.state_dict())
    model.load_state_dict(kept)
    return best""", f"""def check():
    X, y, Xte, yte = digits()
    torch.manual_seed(0)
    m = Model(64, 48, 2, 10, 0.1)
    history = train(m, X, y, 3, 0.05)
    assert history is not None, "train returns nothing yet"
    assert len(history) == 3 and all(isinstance(v, float) for v in history), "one plain number per epoch"
    assert history[-1] < 0.5 * history[0], f"the loss hardly falls: {{history}}"
    for mode in (True, False):
        m.train(mode)
        p = predict(m, Xte)
        assert p is not None, "predict returns nothing yet"
        assert p.shape == yte.shape and not p.is_floating_point(), "one class number per picture"
        assert m.training == mode, "predict has to give the model back in the mode in which it was"
    m.train()
    assert torch.equal(predict(m, Xte), predict(m, Xte)), "two predictions differ: dropout is still switched on"
    m = Model(64, 48, 2, 10, 0.1)
    best = best_of(m, X[:1000], y[:1000], X[1000:], y[1000:], 6, 0.05)
    assert best is not None, "best_of returns nothing yet"
    now = (predict(m, X[1000:]) == y[1000:]).float().mean().item()
    assert abs(now - best) < 1e-6, "the model doesn't have its best weights at the end. Did you forget the deepcopy?"
    assert (predict(m, Xte) == yte).float().mean() > 0.9, "less than 90% right on new pictures"
    # And now for real: five photographs from a house wall that your network has never seen
    wall = Xte[{HOUSE}]
    shades = " .+#"
    rows = [" | ".join("".join(shades[min(3, int((v + 0.9) * 1.6))] for v in p.reshape(8, 8)[r]) for p in wall) for r in range(8)]
    print("\\n".join(rows) + "\\n")
    return "your network reads: " + " ".join(str(int(d)) for d in predict(m, wall))""")
nb.text("## Finished?\n\nPaste the three outputs on the page. If you like, go on playing: what happens with 20 blocks? And if `second` doesn't start at zero? Which digits does your network get wrong? Look at `Xte[predict(m, Xte) != yte]`.")
nb.save()

# ---------------------------------------------------------------------------
# The table on the page: two mistakes that give no error message, measured
# ---------------------------------------------------------------------------
Xtr, ytr, Xte, yte = nb.names["digits"]()


class Stack(nn.Module):
    def __init__(self, registered):
        super().__init__()
        self.inp, hidden, self.out = nn.Linear(64, 32), [nn.Linear(32, 32) for _ in range(3)], nn.Linear(32, 10)
        self.hidden = nn.ModuleList(hidden) if registered else hidden

    def forward(self, x):
        x = F.relu(self.inp(x))
        for layer in self.hidden:
            x = F.relu(layer(x))
        return self.out(x)


def race(make, loss):
    out = []
    for seed in range(3):
        torch.manual_seed(seed)
        net, row = make(), []
        opt = torch.optim.SGD(net.parameters(), lr=0.05)
        for epoch in range(1, 41):
            for j in torch.randperm(1200).split(32):
                opt.zero_grad()
                loss(net(Xtr[j]), ytr[j]).backward()
                opt.step()
            if epoch in (10, 40):
                with torch.no_grad():
                    S = net(Xte)
                    row += [(S.argmax(1) == yte).float().mean().item()]
        with torch.no_grad():
            row.append(loss(net(Xte), yte).item())
        out.append(row)
    return np.mean(out, 0)


plain = lambda: nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
RACE = []
for name, make, loss in (("Scores into the loss (right)", plain, F.cross_entropy), ("Softmax first, then the loss", plain, lambda s, t: F.cross_entropy(s.softmax(1), t)), ("3 more layers in a `ModuleList` (right)", lambda: Stack(True), F.cross_entropy), ("3 more layers in a plain list", lambda: Stack(False), F.cross_entropy)):
    v = race(make, loss)
    RACE.append([name, f"{100 * v[0]:.0f}%", f"{100 * v[1]:.0f}%", f"{v[2]:.2f}"])
print(*RACE, sep="\n")
assert 64 * 32 + 32 + 32 * 10 + 10 == 2410 and near(-math.log(math.e / (math.e + 9)), 1.461, 0.001)

TRACE = """sizes = [64, 32, 10]
first = sizes[0] * sizes[1] + sizes[1]
second = sizes[1] * sizes[2] + sizes[2]
total = first + second
memory = total * 4
with_momentum = total * 3
tensors = 2 * (len(sizes) - 1)"""

CODE_MINI = """class Module:                                                 # nn.Module in 30 lines. Runs here in the browser
    def __init__(self):
        self.__dict__['_parameters'], self.__dict__['_modules'] = {}, {}

    def __setattr__(self, name, value):                       # is called for every self.something = ...
        if isinstance(value, Parameter): self._parameters[name] = value
        elif isinstance(value, Module): self._modules[name] = value
        self.__dict__[name] = value

    def named_parameters(self, before=''):
        for name, p in self._parameters.items():
            yield before + name, p
        for name, m in self._modules.items():
            yield from m.named_parameters(before + name + '.')    # and the same for the children

    def __call__(self, x): return self.forward(x)

class Parameter:
    def __init__(self, values): self.values = values

class Line(Module):
    def __init__(self, slope, start):
        super().__init__()
        self.weight, self.bias = Parameter(slope), Parameter(start)
    def forward(self, x): return self.weight.values * x + self.bias.values

class Two(Module):
    def __init__(self):
        super().__init__()
        self.first = Line(2, 1)
        self.second = Line(-1, 5)
        self.hidden = [Line(7, 7)]                            # a plain list: __setattr__ doesn't look inside
    def forward(self, x): return self.second(self.first(x))

net = Two()
print('net(3) =', net(3))
for name, p in net.named_parameters(): print(name, '=', p.values)"""

UNDERSTAND = [
    story("The Drawers", r"""
The new kitchen has a cupboard with forty drawers. On the first evening, the helper puts everything away. On the second morning, nobody can find anything.

"Where's the cardamom?"

"In one of the drawers," says the helper.

Meena takes a pen and writes a small label for each drawer: *spices / green / cardamom*. In the drawer for the spices, there are smaller boxes, and in these, even smaller ones. Each one has a name. At the front of the cupboard hangs a list.

"What's the list for?" asks the niece. "You can see the labels."

"When we move house, somebody goes through the list and packs everything. What's on it comes along. What isn't on it stays behind, and nobody notices until it's missing."

In the evening, the niece finds a jar of saffron on the windowsill. It has no label, and it isn't on the list. She used it in every dish today, and didn't think anything of it.

"*That's* the dangerous kind," says Meena. "The one that works." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
In C3.1, your network was a list of pairs, `[(W, b), (W, b)]`. This works for two layers. A real network has hundreds of tensors, some of which learn and some of which don't. They have to move to the graphics card, be saved, and be found again. For this, PyTorch has one single idea: **`nn.Module`**, a cupboard that knows what's in its drawers. Six parts:

1. **The cupboard:** what a module is, and how it knows its weights.
2. **What isn't on the list:** the mistake that gives no error message.
3. **Ready-made parts:** layers and losses, and what they expect from you.
4. **The optimizer,** and the whole training.
5. **Two modes:** training and examination.
6. **At work:** look inside, copy, freeze, and build with blocks.

You need C3.1, C2.1 (starting weights) and A6.2 (momentum). A good place for a break is after part 3."""),
    callout("u-module", "definition", "Part 1: The cupboard", r"""
A **[[module]]** is a part of a network: a layer, a block of layers, or the whole thing. You write two functions:

- `__init__`: which parts are there? Here you create layers and weights, and give them names with `self.name = ...`.
- `forward`: what happens with the input?

**Modules can contain modules.** A network contains blocks, a block contains layers, a layer contains weights. That's why one idea is enough for everything.

Two things that everybody gets wrong once:

- `super().__init__()` has to come *before* you put in any layers or weights. It builds the empty cupboard. Make it the first line, and you can't go wrong. Without it: *cannot assign module before Module.\_\_init\_\_() call*.
- You call `net(x)`, and not `net.forward(x)`. The call also takes care of a few extras (hooks, part 6), and then calls `forward` for you."""),
    C_FIRST,
    worked("u-we-count", "Count the weights", [
        ("The first layer", r"64 inputs, 32 neurons. Each neuron has a weight for each input: $64 \cdot 32 = 2048$."),
        ("And its biases", r"One per neuron: $32$. Together $2080$."),
        ("The second layer", r"$32 \cdot 10 + 10 = 330$."),
        ("Altogether", r"$2080 + 330 = 2410$ ✓."),
        ("And the ReLU?", r"Has nothing to learn: $0$."),
        ("What does this cost in memory?", r"$2410 \cdot 4$ bytes is about 10 KB. During the training, more: the slopes need just as much again, and momentum once more. So about 3 times as much, plus the intermediate results.")],
        "You should be able to work this out in your head. If the number of weights surprises you, something in the network isn't as you think."),
    worked("u-we-forward", "What happens in net(x), step by step", [
        ("The input", r"`batch` has the shape $(5, 64)$: five pictures with 64 pixels each."),
        ("The call", r"`net(batch)` calls `Net.forward(batch)` by a detour."),
        ("The first layer", r"$(5, 64) \to (5, 32)$. *Each* picture is calculated separately. The 5 is only carried along."),
        ("ReLU", r"Changes values, but never the shape: $(5, 32)$."),
        ("The second layer", r"$(5, 32) \to (5, 10)$: ten scores per picture."),
        ("If one number doesn't match", r"For pictures with 784 pixels, there'd be an error message: *mat1 and mat2 shapes cannot be multiplied (5x784 and 64x32)*. Read it like this: *my data have 784, the layer wants 64*.")],
        "Write the shape as a comment at the end of each line in forward. This is the cheapest documentation there is."),
    callout("u-register", "key-idea", "How does it know its weights?", r"""
You only write `self.first = nn.Linear(64, 32)`. And yet `net.parameters()` finds all the weights. How?

Python calls a hidden function for each `self.name = value`. `nn.Module` has replaced it with its own, and this one has a look at the value:

- Is it a **[[parameter]]** (`nn.Parameter`)? Onto the list of parameters.
- Is it a module? Onto the list of children.
- Anything else? It's stored normally, and *isn't* on any list.

`named_parameters()` then goes through the children, the children's children, and so on, and puts the names together: `blocks.2.first.weight`. In the Reinforce stage, you'll see all of this in 30 lines of ordinary Python."""),
    C_NAMES,
    C_MOVE,
    callout("u-param", "definition", "Part 2: Three kinds of numbers", r"""**Parameter** (`nn.Parameter`): is learned. The optimizer gets it, it's saved, it moves along with `.to(device)`.

**[[buffer]]** (`self.register_buffer(name, tensor)`): belongs to the network, but *isn't* learned. For example, the mean and spread of the training data, or the sliding averages in batch normalization (C2.6). It's saved, and moves along. If you can calculate it again at any time (for example, a table of positions), add `persistent=False`: then it still moves along, but isn't saved.

**An ordinary tensor** (`self.x = torch.tensor(...)`): is *nothing* of the kind. It isn't learned, isn't saved, and stays behind when everything else moves to the graphics card.

The question is always the same: *should it learn? If not: does it belong to the network?*"""),
    C_BUFFER,
    predict("u-prediction", "In the next program, there are two networks that calculate exactly the same. One has its hidden layers in a plain Python list, and the other one in an `nn.ModuleList`. What will you notice about the one with the plain list?", ["An error message when it's created", "An error message when it's called", "Nothing at all: it runs, and even learns a little", "It's faster"], 2,
            "It runs, the loss falls, and nobody complains. But the optimizer never hears about the hidden layers, so they stay as random as they were on the first day. This is the saffron on the windowsill."),
    C_LIST,
    compare("u-table-race", "Two mistakes without an error message (digits, learning rate 0.05, mean of 3 runs)", ["The network", "Right after 10 epochs", "Right after 40 epochs", "Loss at the end"], RACE),
    worked("u-we-race", "What the table teaches", [
        ("The plain list", rf"After 40 epochs, it's right {RACE[3][2]} of the time, instead of {RACE[2][2]}. It *learns*, because the first and the last layer adapt to the random middle. So you'd think of anything, but not of this. (That the right version also needs so long is due to PyTorch's default start, C2.1.)"),
        ("Softmax twice", rf"{RACE[1][1]} instead of {RACE[0][1]} after 10 epochs. It catches up slowly. With a little patience, you'd say: a difficult task."),
        ("Why does the loss get stuck?", r"After the first softmax, the numbers are between 0 and 1. Even a *perfect* answer $(1, 0, \dots, 0)$ is only $\frac{e}{e + 9} = 23\%$ after the second one. So the loss can't get below $-\ln 0.23 = 1.46$."),
        ("How do you find the first mistake?", r"Count: `sum(p.numel() for p in net.parameters())`, and compare it with your calculation by hand."),
        ("And the second one?", r"Can the network learn 32 examples by heart? The loss has to go to *0*. If it stops at 1.46, you know everything.")],
        "The dangerous mistakes are those after which it still learns something. Two checks of ten seconds each find both of these."),
    callout("u-containers", "note", "Four cupboards", r"""
- **`nn.Sequential(a, b, c)`:** one after the other. You don't need your own `forward`. Good for straight lines.
- **`nn.ModuleList([...])`:** a list that's on the list. You decide in `forward` what happens with it.
- **`nn.ModuleDict({...})`:** the same with names, for example one output per language.
- **`nn.ParameterList`:** for bare parameters without a module around them.

A rule of thumb: `Sequential` for the simple pieces, a class of your own for everything in which something branches, is added up, or is used twice."""),
    callout("u-layers", "definition", "Part 3: Ready-made parts", r"""
You could build every layer yourself, and in the Apply stage you will. These are the ones you'll use most often:

- `nn.Linear(in, out)`: weights and bias.
- `nn.ReLU()`, `nn.GELU()`, `nn.Tanh()`: activations. There's also `F.relu(x)` as a simple function. Both do the same. Rule: whatever has something to *remember* (weights, a mode) is a module, and for the rest, take what reads better.
- `nn.Dropout(p)`: sets a share `p` to 0, in training only (part 5).
- `nn.Flatten()`: turns (batch, 1, 28, 28) into (batch, 784).
- `nn.Embedding(words, width)`: a table. You give it the number of a word, and get its row. (D1.4)

All of them expect **the batch in front**: (batch, ...). If you have one single example, make a batch of one out of it: `x.unsqueeze(0)`."""),
    C_LINEAR,
    worked("u-we-linear", "Why the weight is the 'wrong' way round", [
        ("The shape", r"`nn.Linear(4, 3)` has a weight with the shape $(3, 4)$: *out* first, then *in*."),
        ("Where does this come from?", r"From mathematics: $\mathbf y = W\mathbf x$ with $\mathbf x$ as a column. Each row of $W$ is a neuron."),
        ("With a batch in rows", r"$Y = X W^\top + b$: $(8, 4) \cdot (4, 3) = (8, 3)$ ✓. That's what the layer calculates."),
        ("When does it matter to you?", r"When you look at a single neuron: `layer.weight[2]` is the third neuron with its 4 weights. And when you copy weights from another program, where they're often the other way round."),
        ("The start", r"Uniform between $-\frac{1}{\sqrt{n}}$ and $\frac{1}{\sqrt{n}}$, also for the bias. You know from C2.1: that's too small for deep ReLU networks. So set it yourself.")],
        "Linear(in, out), but weight (out, in). Say it aloud three times, and it'll save you an hour some day."),
    worked("u-we-drop", "Dropout, by hand", [
        ("The numbers", r"A layer gives $(2, \; 4, \; 1, \; 3)$. Dropout with $p = 0.5$."),
        ("Throw the dice", r"Each number is set to 0 with the probability $0.5$. Say that the second and the third are hit: $(2, \; 0, \; 0, \; 3)$."),
        ("The sum is too small now", r"$5$ instead of $10$. The next layer has to get along with this in the training, but after the training, suddenly everything is there again."),
        ("Make up for it", r"Divide what's left by $1 - p = 0.5$: $(4, \; 0, \; 0, \; 6)$. Sum $10$. This doesn't always come out so exactly, but it's right *on average*."),
        ("In examination mode", r"$(2, 4, 1, 3)$, unchanged. Nothing to throw, nothing to make up for."),
        ("What's it good for?", r"No neuron can rely on a certain other one being there. More about this in C2.5.")],
        "The correction happens in the training. That's why a finished network calculates without any extra work."),
    callout("u-losses", "definition", "What the losses expect", r"""
**Several classes, one is right:** `F.cross_entropy(scores, classes)`.
- `scores`: (batch, classes), *raw scores* (**[[logits]]**), no softmax.
- `classes`: (batch), whole numbers (`long`) from 0 to K − 1. Not one-hot.

**Yes or no, or several labels at once:** `F.binary_cross_entropy_with_logits(scores, targets)`.
- Both have the *same* shape. The targets are `float` (0.0 or 1.0).

**A number:** `F.mse_loss(output, target)`. The same shape! Remember C3.1: $(n, 1)$ against $(n)$.

**Why raw scores?** Because softmax and logarithm together can be calculated safely (log-sum-exp, A5.2). One after the other, large scores give $\ln 0 = -\infty$.

If you need probabilities for *people*, calculate the softmax outside, after the prediction."""),
    C_LOSS,
    worked("u-we-bce", "Yes or no: the other loss, by hand", [
        ("The question", r"Two messages. Is it spam? Scores $0.5$ and $-1$. The truth: yes ($1$), no ($0$)."),
        ("Probabilities", r"Sigmoid: $\sigma(0.5) = 0.622$ and $\sigma(-1) = 0.269$."),
        ("The loss of each one", r"$-\ln 0.622 = 0.474$. For the second one, *no* is right, so $-\ln(1 - 0.269) = 0.313$."),
        ("The mean", r"$\frac{0.474 + 0.313}{2} = 0.394$ ✓, as in the program."),
        ("When do you take which loss?", r"*One* of several is right (cat, dog, bird): `cross_entropy`. *Each* can be right or wrong on its own (a film is funny, exciting, suitable for children): `binary_cross_entropy_with_logits`, with one score per question."),
        ("Rare cases", r"`pos_weight=torch.tensor(20.0)` makes each missed yes 20 times as expensive (B6.4).")],
        "Choose the loss by the question, and not by the number of outputs."),
    callout("u-heads", "note", "forward is ordinary Python", r"""
`forward` may take several inputs, and return a tuple or a dictionary. `if`, loops, and printing are all allowed. This is useful whenever a network gets different kinds of things, or is to answer several questions at once.

With **several outputs**, you add up the losses, often with weights. The shared part then learns from all the tasks. It's important that the losses are of a similar size. Otherwise, the largest one decides everything. That's why the hours are divided by 48 here."""),
    C_HEADS,
    quick("u-qc-params", "How many numbers does `nn.Linear(20, 5)` have to learn?", "105", r"$20 \cdot 5 + 5 = 105$."),
    callout("u-optimizer", "definition", "Part 4: The optimizer", r"""
An **optimizer** gets the list of the weights, and does the step for you.

- `optimizer = torch.optim.SGD(net.parameters(), lr=0.05, momentum=0.9)`
- `optimizer.zero_grad()`: clears the slopes of *these* weights.
- `optimizer.step()`: changes them, by its formula.

It remembers things between the steps, one velocity per weight, for example. So create it *once*, before the loop. If you create a new one in each epoch, it forgets its momentum.

It knows exactly the weights that it got *at the beginning*. If you exchange a layer afterwards, it goes on working with the old one. So first build the network, then move it to the device, and only then create the optimizer.

Different rates for different parts? Give it several groups: `[{'params': front, 'lr': 0.001}, {'params': end, 'lr': 0.1}]`."""),
    C_OPT,
    fill("u-fill", "Check the output by hand: momentum, two steps", [
        r"Loss $w^2$, start $w = 3$, rate $0.1$, momentum $0.9$.", (r"Slope: $2 \cdot 3 = \;?$", "6"), (r"Velocity $6$, so $w = 3 - 0.6 = \;?$", "2.4"),
        (r"Second step. Slope: $2 \cdot 2.4 = \;?$", "4.8"), (r"Velocity: $0.9 \cdot 6 + 4.8 = \;?$", "10.2"), (r"$w = 2.4 - 1.02 = \;?$", "1.38")],
        "Exactly what the program prints. An optimizer is no magic: it's the two lines from A6.2, for all the weights at once."),
    worked("u-we-groups", "Two groups: weight decay, but not for everybody", [
        ("The idea", r"Weight decay pulls each weight a little towards 0 in every step, so that none gets larger than necessary (ridge regression, B2.4). With SGD, `weight_decay=0.01` simply adds $0.01 \cdot w$ to the slope. AdamW shrinks the weight separately (C2.3)."),
        ("The formula", r"SGD adds $\lambda w$ to the slope. With $\lambda = 0.01$, $w = 2$, rate $1$, and no other slope: $w = 2 - 1 \cdot 0.01 \cdot 2 = 1.98$."),
        ("Why not for the biases?", r"A bias only shifts. It doesn't make the network wilder. Pulling it to 0 does more harm than good. The same goes for the scales in normalization layers."),
        ("How do you separate them?", r"By the number of dimensions: weights have two (or more), biases have one. `p.dim() >= 2`."),
        ("Write it down", r"`[{'params': weights, 'weight_decay': 0.01}, {'params': others, 'weight_decay': 0.0}]`. You give this list to the optimizer instead of `net.parameters()`.")],
        "You'll find these two groups in nearly every training script for language models. You'll write them yourself in the Apply stage."),
    viz("u-viz-loop", "One round of the training, as in every PyTorch program", "pipeline", {"orientation": "horizontal", "steps": [
        {"id": "f", "label": "net(X)", "type": "model", "status": "active", "description": "Forwards. The graph is recorded."}, {"id": "l", "label": "loss", "type": "eval", "status": "active", "description": "Raw scores and class numbers go in, and one number comes out."},
        {"id": "z", "label": "zero_grad()", "type": "transform", "status": "active", "description": "Clear the slopes of the last round."}, {"id": "b", "label": "backward()", "type": "process", "status": "active", "description": "New slopes, for each weight."},
        {"id": "s", "label": "step()", "type": "transform", "status": "active", "description": "The optimizer changes the weights."}]}),
    C_TRAIN,
    callout("u-mode", "key-idea", "Part 5: Two modes", r"""
Some layers behave differently in training than afterwards:

- **Dropout** sets random numbers to 0, but only in training.
- **Batch normalization** uses the mean of the batch in training, and a stored mean afterwards (C2.6).

`net.train()` and `net.eval()` switch *the whole network*, with all its children. A new network is in training mode.

**`eval()` and `no_grad()` are two different things:**
- `eval()` changes *what's calculated*. Forget it, and your predictions are a matter of luck.
- `no_grad()` changes *what's recorded*. Forget it, and it only costs memory and time.

When examining, you normally want both. (You leave out `no_grad()` only if you need slopes during the examination, for example to find out which pixels mattered.) For pure prediction, there's also `torch.inference_mode()`: stricter than `no_grad()`, and a little faster. And afterwards, go back to `train()`. Otherwise you're training without dropout from the second epoch on, and nobody tells you."""),
    C_MODE,
    pitfall("u-pitfall-eval", "My network gives a different answer each time for the same picture. So there's a bug in my data.", "Look at `net.training`. If it's `True`, dropout is still at work. With `net.eval()`, dropout is off, and the same picture gets the same answer (on a graphics card, sometimes with tiny differences in the last digits). The opposite is just as common: after the examination, nobody calls `net.train()`, and the rest of the training runs in the wrong mode."),
    callout("u-inside", "definition", "Part 6: Look inside", r"""
**Hooks.** A **[[hook]]** is a function that's called whenever a certain module has finished calculating. You can use it to look at every layer, without changing one line of the network: spread, share of active neurons, `nan`. Exactly the check from C2.1. Remove it afterwards, otherwise it runs for ever, and if it keeps tensors, the memory fills up.

**`apply(f)`.** Calls `f` for every module in the network. That's how you set the starting weights: *if it's a Linear, then He.*"""),
    C_HOOK,
    worked("u-we-hook", "Read the output", [
        ("Default start", r"The signal shrinks by about $0.4$ per layer. In C2.1, you calculated $\frac{1}{\sqrt6} = 0.41$."),
        ("It doesn't shrink as far as it did there", r"Here, the biases start at random numbers too, and they keep adding a little. So the signal levels off at a small value. But what's left at the end is mostly the *bias*, and hardly depends on the picture any more."),
        ("He start", r"The signal stays about the same size in all ten layers."),
        ("Removing", r"After `h.remove()`, the list stays empty. The network is as before.")],
        "With a hook, you examine any network, even one that somebody else has written."),
    callout("u-state", "definition", "All the weights in one dictionary", r"""
`net.state_dict()` gives a dictionary: *name → tensor*, for all parameters and buffers. `load_state_dict` copies such a dictionary into a network with the same structure. With these two, you copy, save and exchange networks. (Saving to a file is in C3.5.)

**What's not in it:** the *structure*. Whoever wants to load the weights needs the code of the class as well.

**Two traps:**
- `best = net.state_dict()` is no copy. The tensors in it are the *same* ones as in the network, and the training changes them. So: `copy.deepcopy(net.state_dict())`.
- If names don't match, you get a list of *missing* and *unexpected* keys. Read it! Usually there's only a small word in front, such as `model.` or `module.`. With `strict=False`, the message disappears, but the layers stay random."""),
    C_STATE,
    C_FREEZE,
    worked("u-we-freeze", "Fine-tuning in four moves", [
        ("The situation", r"Somebody has trained a large network on millions of pictures. You have 200 pictures of your own, with two classes."),
        ("Load and freeze", r"`p.requires_grad_(False)` for all the weights. No slopes are calculated for them any more, which also saves time."),
        ("Exchange the last layer", r"`net[2] = nn.Linear(32, 2)`. New layers have `requires_grad=True`, so it's the only one that learns. Here: $32 \cdot 2 + 2 = 66$ numbers."),
        ("A new optimizer", r"With exactly these 66 numbers."),
        ("Later, perhaps, thaw", r"If that works, release the last block as well, with a rate that's 10 to 100 times smaller."),
        ("A trap", r"Frozen doesn't mean *in examination mode*. Dropout and batch normalization go on changing in the frozen part. So also call `eval()` for it.")],
        "With 200 pictures, you can't train 11 million weights. But you can train 66. More about this in the later part on computer vision."),
    compare("u-table-err", "Messages that you'll meet", ["What it says", "What's behind it", "What to do"], [
        ["cannot assign module before Module.__init__() call", "`super().__init__()` is missing, or stands too far down", "Make it the first line"],
        ["mat1 and mat2 shapes cannot be multiplied (5x784 and 64x32)", "The data don't fit the layer", "The first pair is your data, the second one is the layer (in × out)"],
        ["optimizer got an empty parameter list", "No weight is registered", "A plain list, or nn.Parameter forgotten"],
        ["Expected all tensors to be on the same device", "Something has stayed behind", "An ordinary tensor in the module: make it a buffer"],
        ["expected target dtype to be Long or Byte, but got Float", "The class numbers are decimal numbers", "`y.long()`"],
        ["Missing key(s) in state_dict", "The names don't match", "Compare the names. Don't just use `strict=False`"]]),
    worked("u-we-read", "Read a network that somebody else has written", [
        ("First the list of contents", r"`print(net)`, and then `named_children()`: which large parts are there? Usually three: start, blocks, end."),
        ("Where are the weights?", r"Count the numbers per part. In most cases, one or two parts contain nearly everything."),
        ("Now forward", r"Only now read the code, beginning with `forward` of the *outermost* class. Ignore everything that you don't understand at first."),
        ("Follow one example", r"Send a batch through, with a hook that prints the name and shape of each output. This is worth more than any drawing."),
        ("Ask questions with experiments", r"*Is this part important?* Set its weights to 0, and see how the accuracy changes.")],
        "From the outside to the inside, and always with a real batch. This way, even a network with 200 layers loses its terror."),
    counter("u-counter", "The same number of weights, but not the same network",
            "My network has the right number of parameters and the right output shape. So it's built correctly.",
            "Both can be right, and the forward function can still forget a layer. nn.Module doesn't check whether you USE what you've created. A layer that exists and is never called gets no slope: its .grad stays None. So after the first backward(), ask: for which parameters is p.grad None? If the answer isn't 'none', something has been forgotten, or frozen on purpose."),
    deeper("u-deeper", "Functions without state, shared weights, and a few finer points", r"""
**The same weight in two places.** `self.out.weight = self.words.weight` makes both names point to *one* parameter. `parameters()` counts it once, its slopes from both places are added up, and both names are in the `state_dict`. Many language models do this, because the table for reading words and the one for writing them are the largest parts.

**A module as a pure function.** `torch.func.functional_call(net, params, (x,))` calculates `net(x)` with *other* weights, without changing the network. Together with `torch.func.grad` and `vmap`, this gives you the slope for *each single example* of a batch, or a whole group of networks at once. That's the way of thinking in JAX (C3.7).

**Rules for weights.** `torch.nn.utils.parametrize` puts a function in front of a weight, so that it always stays symmetric, orthogonal or positive, for example. The optimizer then changes the free numbers behind it.

**Slopes that arrive at a module.** `register_full_backward_hook` looks at the way back. With it, you find out in which layer a `nan` appears for the first time.

**Why not simply save the whole object?** `torch.save(net)` stores the class by its name and place in your files. If you rename a file, nobody can load it any more. And loading such a file can run foreign code. So save the `state_dict`, and load with `weights_only=True` (the default since PyTorch 2.6)."""),
    summary(["A module knows everything that you assign to it with `self.name`: parameters, buffers, and other modules. It doesn't look into plain lists.", "Parameter: learned. Buffer: belongs to it. An ordinary tensor: gets lost when moving and saving.",
             "`cross_entropy` wants raw scores and class numbers. Never put a softmax in front of it.", "Network → device → optimizer, in this order. Then: loss, zero_grad, backward, step.", "`eval()` changes the calculation, `no_grad()` only the recording. You need both, and afterwards `train()`.",
             "Check every new network: count the weights, first loss ln K, no `grad` is `None`, 32 examples by heart."],
            [r"\text{Linear: } n \cdot m + m", r"Y = X W^\top + b"]),
]
REINFORCE = ([
    trace_block("r-trace", "The numbers behind a small network", TRACE, ["64 inputs, 32 hidden neurons, 10 classes.", "Weights and biases of the first layer.", "And of the second one.", "Everything that's learned.", "float32: 4 bytes each.", "In the training: weights, slopes, and one velocity each.", "A weight and a bias per layer."], [(2, "second"), (3, "total"), (6, "tensors")]),
    runnable("r-code-mini", "What's behind nn.Module: 30 lines of ordinary Python", CODE_MINI, ()),
    C_WORK,
    C_TIED,
    spot("Find the flaw", [r"The network is created: `net = Net()`.", r"Then the optimizer: `optimizer = torch.optim.SGD(net.parameters(), lr=0.05)`.", r"For the new task, the last layer is exchanged: `net.out = nn.Linear(32, 2)`.", r"Then the training starts, with `zero_grad`, `backward` and `step` in the right order."], 2,
         r"The optimizer got its list *before* the exchange. It still holds the old layer, which nobody uses any more. The new one gets slopes, but never a step, so it stays random. So exchange first, and then create the optimizer."),
    matching("What do you use for this?", [("A weight that's learned", "nn.Parameter"), ("The mean of the training data", "register_buffer"), ("Twelve equal layers", "nn.ModuleList"), ("Predict without dropout", "net.eval()"), ("Look at each layer's output", "register_forward_hook")],
             "If you don't know which one: should it learn? If not: should it be saved and move along?"),
    cards([("What are the two functions of a module?", "__init__ (which parts are there?) and forward (what happens with the input?)."), ("Parameter or buffer?", "Both are saved and move along. Only the parameter is learned."), ("What does cross_entropy expect?", "Raw scores (batch, K) and whole class numbers (batch)."),
           ("eval() and no_grad(): what's the difference?", "eval changes the behaviour of dropout and batch norm. no_grad switches off the recording."), ("The shape of the weight in Linear(4, 3)?", "(3, 4): out first."), ("How do you keep the best weights?", "copy.deepcopy(net.state_dict())"), ("Which weights never get a slope?", "Those that are frozen, and those that forward doesn't use.")]),
    explain("In 3–5 sentences, explain to a friend why a network whose layers are in an ordinary Python list runs without an error message, and still learns badly.", "nn.Module only notices what you assign directly with self.name: parameters and other modules. If you assign a plain list, it doesn't look inside, so the layers in it aren't registered. The forward function still uses them, so the calculation works and the shapes are right. But net.parameters() doesn't return them, so the optimizer never changes them, and they're missing in the state_dict, too. The network only learns with its remaining layers. With nn.ModuleList, the layers are registered.",
            ["Only parameters and modules that are assigned directly are registered", "forward still works, so there's no error", "parameters() doesn't return them, so the optimizer never changes them", "Use nn.ModuleList, and count the parameters"]),
], practices([
    ("calculator", r"A network for pictures of 28 × 28 pixels: `Flatten`, `Linear(784, 128)`, `ReLU`, `Dropout(0.2)`, `Linear(128, 64)`, `ReLU`, `Linear(64, 10)`. (a) How many numbers are learned? (b) Which share of them is in the first layer? (c) How much memory do weights, slopes and momentum need together with `float32`? (d) How many entries does `state_dict()` have? (e) You replace the last layer by one with 2 classes, and freeze the rest. How many numbers still learn?",
     r"""**(a)** $784 \cdot 128 + 128 = 100{,}480$. $\; 128 \cdot 64 + 64 = 8{,}256$. $\; 64 \cdot 10 + 10 = 650$. Together $109{,}386$.

**(b)** $\frac{100{,}480}{109{,}386} = 92\%$. That's typical: whenever a large picture meets a `Linear`, nearly everything is there. One more reason for the image layers in the later part on computer vision.

**(c)** Three times $109{,}386 \cdot 4$ bytes: $1{,}312{,}632$ bytes, so about 1.3 MB.

**(d)** 6: weight and bias for each of the three `Linear`. Flatten, ReLU and Dropout have nothing to save.

**(e)** $64 \cdot 2 + 2 = 130$."""),
    ("help", "A colleague shows you his training. The accuracy on the validation data jumps: epoch 1: 84%, epoch 2: 91%, epoch 3: 88%, epoch 4: 93%. If he examines *the same* weights twice, he gets 92.1% and 92.8%. And in the training, the loss suddenly falls faster from the second epoch on. He's called `net.eval()` somewhere, he says. What do you suspect, and how do you prove it?",
     r"""**The strongest clue is the second one:** the same weights, the same data, and different results. So there's chance in the prediction. That's dropout, and the network is in training mode while it's being examined.

**But he calls `eval()`!** Then it's presumably in the wrong place. The third clue fits: *from the second epoch on*, the training behaves differently. A likely picture:

```
for epoch in ...:
    train one epoch
    accuracy = examine(net)    # dropout is on here
    net.eval()                 # too late!
```

After the first epoch, `eval()` is called *after* the examination. From then on, the network trains without dropout: the loss falls faster, because nothing is switched off any more. Somewhere at the beginning of the examination, there may be another `net.train()`, which would explain why it still varies.

**The proof:** print `net.training` in two places: in the first line of the examination (should be `False`) and in the first line of the training loop (should be `True`).

**The repair:** both calls belong right where they're needed: `net.train()` at the beginning of *each* training epoch, and `net.eval()` at the beginning of *each* examination. Then no place relies on another.

**A test that always catches this:** examine twice in a row, and demand that the results are exactly equal."""),
    ("help", "You've got a file with the weights of a large network from another team. `load_state_dict` reports: *Missing key(s): \"encoder.0.weight\", \"encoder.0.bias\", ... Unexpected key(s): \"module.encoder.0.weight\", \"module.encoder.0.bias\", ...* On the internet, somebody advises: *\"Just use `strict=False`, then the error goes away.\"* What do you do, and why is this advice dangerous?",
     r"""**What's happened:** the names differ by the small word `module.` in front. It appears if the network was trained on several graphics cards: a wrapper was put around it, and it became a drawer of its own. The weights themselves are all there.

**The repair:** take the word away.

`state = {k.removeprefix("module."): v for k, v in state.items()}`

Then load with `strict=True`. If that works without a message, you know that *every* weight has found its place.

**Why `strict=False` is dangerous:** it doesn't solve the problem, it only switches off the message. Here, *not one single* name matches. So nothing at all would be loaded. The network would run, with random weights, and give random answers. In the best case, you'd notice it at once. In the worst case, you'd fine-tune it for a week and wonder why the "pretrained" model is no better than a fresh one.

**When is `strict=False` right?** If you *know* what's missing. For example, because you've exchanged the last layer. But even then, look at the answer: `missing, unexpected = net.load_state_dict(state, strict=False)`, and check that there's exactly in it what you expect.

**A last check in any case:** one example for which the other team knows the right output. If yours is the same up to rounding, everything's in place."""),
    ("help", "**An open problem. There's no recipe this time.** A company has shops in 12 countries. So far, it has trained 12 separate networks that predict from 80 numbers how many parcels arrive tomorrow. In India, there are 2 million examples, and in the smallest country, 3,000. Somebody proposes *one* network for all of them. How would you build it as an `nn.Module`? Which parts are shared, and which aren't? What belongs in a buffer? How do you train it, and how do you find out whether it's really better for the small countries?",
     r"""There isn't only one right answer. A good one contains these thoughts:

**The idea.** Much is the same everywhere: weekends, holidays, the effect of discounts. The small countries could learn that from the large ones. Other things are different. So: a shared trunk, and a small part of its own for each country.

**Three ways of building it:**
1. *A shared trunk, 12 heads:* `self.trunk = nn.Sequential(...)` and `self.heads = nn.ModuleDict({"IN": nn.Linear(64, 1), ...})`. Each country has $65$ numbers of its own.
2. *The country as an input:* `nn.Embedding(12, 8)`, and these 8 numbers are attached to the 80. Then similar countries can also *lie close together*. More elegant, and a new country only needs one new row.
3. *Both.*

I'd start with 2, because the forward function stays simple there (no sorting by country within a batch).

**What belongs in a buffer:** mean and spread of the 80 inputs, *per country* (a table of 12 × 80). 1,000 parcels are a lot in one country and nothing in another. If that's in the network, nobody can use the wrong numbers later. And the same for the target: predict the *relative* amount (divided by the country's mean), otherwise India alone determines the loss.

**Training.** If you shuffle everything, India makes up nearly the whole of every batch, and the small countries hardly appear. Possible solutions: draw the country first and then the example (perhaps with the root of the size as its weight). But careful: then the 3,000 examples are seen hundreds of times each, and their own part will learn them by heart. So keep that part small, and add weight decay.

**Afterwards, perhaps:** freeze the trunk, and fine-tune only the embedding or the head for a small country.

**Is it better?** Compare *per country*, never only the mean over everything: India would hide it all. For each country: error of the old network, of the new one, and of the simplest rule ("as many as a week ago"). Test on the *last* weeks, not on random days (B7.3). With 3,000 examples, chance is large, so train with several seeds and look at the spread.

**What could go against it, even if the numbers are better?** One network for all means: one bug for all. If something changes in one country, everything has to be tested again. And perhaps data from one country aren't allowed to leave it. Ask this *first*, and not after three weeks.

If you've found the shared trunk, you've understood modules. If you also asked how the loss is distributed among the countries, you've understood training."""),
]))
assert 784 * 128 + 128 + 128 * 64 + 64 + 650 == 109386 and 109386 * 12 == 1312632

PRACTICE = (maths([
    (r"How many numbers does `nn.Linear(100, 30)` learn?", "3030", 0.001, r"$100 \cdot 30 + 30$"),
    (r"And `nn.Linear(100, 30, bias=False)`?", "3000", 0.001, r"Without the 30 biases."),
    (r"`nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 5))`: how many numbers altogether?", "325", 0.001, r"$220 + 105$"),
    (r"How many entries does the `state_dict` of this network have?", "4", 0.001, "Weight and bias for each of the two `Linear`. ReLU has nothing."),
    (r"A module has 3 parameters with 50 numbers each and 2 buffers with 10 numbers each. How many numbers does the optimizer change?", "150", 0.001, "Buffers aren't learned."),
    (r"The scores are $(0, 0, 0, 0)$, and class 2 is right. What does `F.cross_entropy` give? (2 decimals)", "1.39", 0.006, r"$\ln 4$"),
    (r"`nn.Dropout(0.2)` in training: by which factor are the numbers multiplied that are kept?", "1.25", 0.001, r"$\frac{1}{1 - 0.2}$: so that the mean stays the same."),
    (r"SGD with momentum $0.5$ and rate $0.1$. The loss is $3w$, so the slope is always 3. Start at $w = 1$. Where is $w$ after 2 steps?", "0.25", 0.001, r"$v = 3$, then $4.5$. $\; 1 - 0.3 - 0.45$"),
    (r"`nn.Embedding(5000, 64)`: how many numbers does it learn?", "320000", 0.001, r"A table with 5,000 rows."),
]), coding([
    ("This one runs here in the browser. Write `names(tree)`: a network is given as a nested dictionary. A number stands for a parameter with that many entries, and a dictionary for a module. Return a dictionary *full name → number*, with points between the names, as `named_parameters` does.",
     "def names(tree):\n    # TODO\n    pass\n\nprint(names({'first': {'weight': 12, 'bias': 3}, 'scale': 1}))",
     "def names(tree, before=''):\n    out = {}\n    for name, value in tree.items():\n        if isinstance(value, dict):\n            out |= names(value, before + name + '.')\n        else:\n            out[before + name] = value\n    return out\n\nprint(names({'first': {'weight': 12, 'bias': 3}, 'scale': 1}))",
     "assert names({'first': {'weight': 12, 'bias': 3}, 'scale': 1}) is not None, 'nothing is returned yet'\nassert names({'first': {'weight': 12, 'bias': 3}, 'scale': 1}) == {'first.weight': 12, 'first.bias': 3, 'scale': 1}\nassert names({}) == {}\nassert names({'blocks': {'0': {'a': {'w': 5}}, '1': {'a': {'w': 6}}}}) == {'blocks.0.a.w': 5, 'blocks.1.a.w': 6}",
     ["The function can call itself for a dictionary inside.", "Pass on what stands in front of the name: `before + name + '.'`."]),
    ("Write `compare_keys(wanted, given)`: two lists of names. Return a pair of sorted lists, `(missing, unexpected)`, as `load_state_dict` does. If *all* the given names begin with `module.` and none of the wanted ones do, remove this word from the given ones first.",
     "def compare_keys(wanted, given):\n    # TODO\n    return None, None\n\nprint(compare_keys(['a.weight', 'a.bias'], ['module.a.weight', 'module.b.bias']))",
     "def compare_keys(wanted, given):\n    word = 'module.'\n    if given and all(k.startswith(word) for k in given) and not any(k.startswith(word) for k in wanted):\n        given = [k.removeprefix(word) for k in given]\n    return sorted(set(wanted) - set(given)), sorted(set(given) - set(wanted))\n\nprint(compare_keys(['a.weight', 'a.bias'], ['module.a.weight', 'module.b.bias']))",
     "assert compare_keys(['a'], ['a']) != (None, None), 'nothing is calculated yet'\nassert compare_keys(['a.weight', 'a.bias'], ['module.a.weight', 'module.b.bias']) == (['a.bias'], ['b.bias'])\nassert compare_keys(['x', 'y'], ['y', 'z']) == (['x'], ['z'])\nassert compare_keys(['module.x'], ['module.x']) == ([], []), 'here the word belongs to the name'\nassert compare_keys(['x'], ['module.x', 'x']) == ([], ['module.x']), 'not all of them begin with it'\nassert compare_keys(['x'], []) == (['x'], [])",
     ["Sets can be subtracted.", "`'module.a'.removeprefix('module.')` gives `'a'`."]),
    ("Write `momentum_steps(slope, w, rate, beta, steps)`: what `torch.optim.SGD` does with one weight. `slope` is a function. Each step: $v \\leftarrow \\beta v + \\text{slope}(w)$, then $w \\leftarrow w - \\text{rate} \\cdot v$. Return the list of all the places, without the start.",
     "def momentum_steps(slope, w, rate, beta, steps):\n    # TODO\n    pass\n\nprint(momentum_steps(lambda w: 2 * w, 3.0, 0.1, 0.9, 3))",
     "def momentum_steps(slope, w, rate, beta, steps):\n    v, places = 0.0, []\n    for _ in range(steps):\n        v = beta * v + slope(w)\n        w = w - rate * v\n        places.append(w)\n    return places\n\nprint(momentum_steps(lambda w: 2 * w, 3.0, 0.1, 0.9, 3))",
     "_p = momentum_steps(lambda w: 2 * w, 3.0, 0.1, 0.9, 3)\nassert _p is not None, 'nothing is returned yet'\nassert len(_p) == 3 and abs(_p[0] - 2.4) < 1e-9 and abs(_p[1] - 1.38) < 1e-9 and abs(_p[2] - 0.186) < 1e-9\nassert momentum_steps(lambda w: 1, 0.0, 1, 0, 3) == [-1, -2, -3], 'without momentum: ordinary steps'\nassert momentum_steps(lambda w: 1, 0.0, 1, 1, 3) == [-1, -3, -6], 'with beta = 1, it gets faster and faster'",
     ["Two variables: `v` starts at 0.", "First the new velocity, then the step with the NEW velocity."]),
    output_question("**In the notebook: Practice 1, *A table of contents for any network*.** Write `contents` there (the button *Open in Colab* is in the Understand stage, the problem is under *Part 2*). When the tests pass, your function examines a layer of a language model. Paste this output here.", P1, "Practice 1",
                    ["`model.named_parameters()` gives pairs of name and parameter.", "`tuple(p.shape)`, `p.numel()`, `p.requires_grad`."]),
    output_question("**In the notebook: Practice 2, *Repair a module*.** It contains three mistakes, and none of them gives an error message. When the tests pass, the module reports what's being saved. Paste this output here.", P2, "Practice 2",
                    ["Go through `__init__` line by line: is this learned? If not: does it belong to the network?", "And what does `F.cross_entropy` expect?"]),
]), concepts([
    ("You call `net.eval()`, but not `torch.no_grad()`. What happens when you predict?", ["Wrong predictions", "Right predictions, but it needs more memory, because the graph is recorded", "An error message", "The weights are changed"], 1, "`eval()` takes care of the right calculation. `no_grad()` only saves the work of recording."),
    ("Where does a fixed table with the distances between 50 cities belong, which the network uses for its calculation?", ["In an nn.Parameter", "In a global variable", "In a buffer", "In the optimizer"], 2, "It isn't to be learned, but it has to be saved and to move along to the graphics card."),
    ("Why do you create the optimizer after `net.to(device)` and after all changes to the layers?", ["It holds on to exactly the parameters that it gets when it's created", "Otherwise it's slower", "Because it needs the data", "The order doesn't matter"], 0, "If a layer is exchanged later, the optimizer goes on changing the old one, and the new one never learns."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which of these does `net.parameters()` find? Select all.", [0, 3], "Plain lists aren't searched, buffers aren't parameters, and an ordinary tensor is just an attribute.", {"options": ["self.a = nn.Linear(3, 2)", "self.b = [nn.Linear(3, 2)]", "self.register_buffer('c', torch.ones(3))", "self.d = nn.Parameter(torch.ones(3))", "self.e = torch.ones(3)"]}),
    ("numerical", "Numerical", "How many numbers does `nn.Sequential(nn.Linear(8, 4), nn.ReLU(), nn.Linear(4, 1))` learn?", "41", r"$8 \cdot 4 + 4 + 4 + 1 = 41$.", {"tolerance": 0.001}),
    ("true-false", "Theory", "`net.eval()` switches off the calculation of slopes.", 1, "False: it only changes the mode of layers such as dropout. For the slopes, you need `torch.no_grad()`.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", "20 classes, and the network is built correctly and hasn't been trained yet. Which loss do you expect from `F.cross_entropy`? (1 decimal)", "3.0", r"$\ln 20 = 3.0$.", {"tolerance": 0.06}),
    ("mcq", "Practical", "With 10 classes, the training loss falls to 1.5 and then doesn't move, although the network is large and only has to learn 32 examples by heart. What's the most likely cause?", 2, "After a softmax, even a perfect answer only reaches a loss of 1.46.", {"options": ["The learning rate is too small", "There isn't enough data", "There's a softmax in front of `F.cross_entropy`", "The optimizer has no momentum"]}),
    ("numerical", "Numerical", "`nn.Linear(6, 9)`: how many rows does its weight have?", "9", r"The shape is (out, in) = (9, 6).", {"tolerance": 0.001}),
    ("debugging", "Coding", "At the end, the network is supposed to get its best weights back. But it always has the last ones. Which line is to blame?", 1, "`state_dict()` gives views of the weights. The training goes on changing them. `copy.deepcopy(net.state_dict())` is needed.", {"code": "if accuracy > best:\n    best, kept = accuracy, net.state_dict()\n# ... after the training:\nnet.load_state_dict(kept)", "options": ["if accuracy > best:", "best, kept = accuracy, net.state_dict()", "net.load_state_dict(kept)", "All of them are right"]}),
    ("interpretation", "Practical", "After the first `backward()`, `p.grad is None` holds for the two parameters of `self.norm`. What does this mean?", 3, "It was created but never used in `forward`, or the thread was cut behind it.", {"options": ["Its slopes are exactly 0", "It has already learned everything", "The learning rate is 0", "`forward` doesn't use this layer, or its result doesn't reach the loss"]}),
    ("ordering", "Practical", "Bring these steps into the right order.", [1, 3, 0, 2], "First the network, then to the device, then the optimizer, and then the training.", {"items": ["Create the optimizer with net.parameters()", "Create the network and exchange layers", "Training loop", "net.to(device)"]}),
    ("interview", "Intuition", "An interviewer asks: *\"Your PyTorch model trains without errors, but the accuracy is poor. How do you check that the model itself is built correctly?\"* Write your answer, then tick the points you covered.",
     ["Count the parameters and compare with a calculation by hand (unregistered layers in a plain list)", "First loss about ln K, and raw scores into cross_entropy (no second softmax)", "After one backward: no parameter with grad None, and the slopes are neither 0 nor nan", "Overfit one small batch: the loss has to go to 0", "Modes: train() and eval() in the right places, and no_grad() for the evaluation"], "Name the order as well: from the cheapest check to the most expensive one. This shows that you've done it before.", {}),
])

APPLY, SOLUTION = output_apply(r"""
**Your own small library.** You write everything in the notebook. The tests are waiting there, too, and tell you what's still wrong.

When a milestone is right, your code is used for something real, and prints an **output**: the identity card of a network, a report about weight decay, and a house number that your network reads from photographs. Copy the three outputs, paste them into the editor here, and run the tests. (Spaces and line breaks don't matter.)

[Open the notebook in Colab](https://colab.research.google.com/github/yellowgram1543/VEXT/blob/master/notebooks/c3-2-nn-module.ipynb) (the milestones are under *Part 3: Apply*).

1. `Dense` and `Net`: your own `nn.Linear`, and a network for any list of sizes.
2. `Block`, `Model` and `groups`: blocks that add something, and two groups for the optimizer.
3. `train`, `predict` and `best_of`: the training, an honest examination, and the best weights at the end.

Before you start: what would you check first if milestone 3 didn't learn? Write it into your plan.""", [A1, A2, A3], [
    ("Your own layer", "Parameters, registration, and a network from a list of sizes. Output: its identity card."), ("Blocks and groups", "Shortcuts, dropout, and weight decay only for the weights. Output: a short report."), ("Train it, and read", "The training loop, two modes, and the best weights. Output: a house number.")])
open(os.path.join(HERE, "solutions", SLUG + ".apply.py"), "w", encoding="utf-8").write("# The outputs that the notebook prints. The solutions of the milestones are in ../c3_2_modules.py\n" + SOLUTION)

write_chapter(MODULE, "pt-modules", SLUG, "nn.Module", [
    ("module", "A part of a network (a layer, a block, or the whole) that knows its weights and its children."),
    ("parameter", "A tensor that belongs to a module and is learned. The optimizer changes it."),
    ("buffer", "A tensor that belongs to a module and is saved with it, but isn't learned."),
    ("logits", "The raw scores of a network, before the softmax."),
    ("state_dict", "A dictionary with all the parameters and buffers of a module: name to tensor."),
    ("hook", "A function that's called whenever a certain module has finished calculating."),
    ("fine-tuning", "Training a network that has already been trained a little further, for a new task."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, APPLY)
