"""
Generates C3.6 "Faster Training" and its notebook notebooks/c3-6-faster-training.ipynb (in our own words).

Run from the repo root (needs torch, numpy and scikit-learn; loads Fashion-MNIST once; no graphics card needed):
    python3 scripts/content/pytorch-practice/c3_6_faster.py
Check with scripts/content/verify_chapter.py (this doesn't need torch).
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from chapter_kit import *  # noqa: E402,F403
from fashion import LOAD  # noqa: E402
from notebook_kit import Notebook, output_apply, output_question  # noqa: E402

import torch  # noqa: E402

MODULE, SLUG = "pytorch-practice", "06-faster-training"
torch.set_num_threads(2)

nb = Notebook("c3-6-faster-training", "C3.6 Faster Training", r"""
This notebook belongs to the VEXT chapter *Faster Training*. It has three parts:

1. **Lesson cells:** the programs from the page. Guess first, then run.
2. **Practice:** two problems with tests.
3. **Apply:** three milestones. At the end, you train with half-size numbers, and with your own protection against vanishing slopes.

Everything works without a graphics card. With one (*Runtime → Change runtime type → T4 GPU*), you can also measure real times.

We use real photos from an online shop (Fashion-MNIST by Zalando Research, MIT licence). Your changes are only kept if you choose *File → Save a copy in Drive*.
""", LOAD + """import logging

logging.getLogger('torch._dynamo').setLevel(logging.ERROR)


def make_net(width=128, drop=0.0, classes=10):
    return nn.Sequential(nn.Linear(784, width), nn.ReLU(), nn.Dropout(drop), nn.Linear(width, classes))


def accuracy(net, data):
    net.eval()
    with torch.no_grad():
        return (net(data[0]).argmax(1) == data[1]).float().mean().item()


train, val, test = fashion()
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('PyTorch', torch.__version__.split('+')[0], '| your device:', device)""")

nb.text("## Part 1: The lesson")
C_TIME = nb.code("u-nb-time", "Measure first", """def seconds(f, times=20):
    \"\"\"The middle value of many measurements. The first ones are thrown away: there, a lot is still being prepared.\"\"\"
    wait = torch.cuda.synchronize if torch.cuda.is_available() else lambda: None
    out = []
    for _ in range(times + 3):
        wait(); start = time.perf_counter()
        f()
        wait(); out.append(time.perf_counter() - start)
    return sorted(out[3:])[times // 2]

def load():
    time.sleep(0.03)                        # as if 64 photos had to be opened and made smaller
net = make_net(256)
optimizer = torch.optim.AdamW(net.parameters())
x, t = train[0][:64], train[1][:64]
def step():
    loss = F.cross_entropy(net(x), t); optimizer.zero_grad(); loss.backward(); optimizer.step()

a, b = seconds(load), seconds(step)
print('preparing the data takes longer than learning:', a > b)
print('a step that is 10 times as fast would save less than half of the time:', (a + b) / (a + b / 10) < 2)""", "Preparing a batch takes 30 ms, and a step of this small network less. What's worth speeding up first?")
C_LOOP = nb.code("u-nb-loop", "No loops over single numbers", """X = train[0][:200]
def slow(X):                                # brightness and contrast for each photo, number by number
    out = X.clone()
    for i in range(len(X)):
        mean = sum(X[i].tolist()) / 784
        for p in range(784):
            out[i, p] = (X[i, p] - mean) * 1.5
    return out

def fast(X):
    return (X - X.mean(1, keepdim=True)) * 1.5

start = time.perf_counter(); a = slow(X); t_slow = time.perf_counter() - start
start = time.perf_counter(); b = fast(X); t_fast = time.perf_counter() - start
print('the same result:', torch.allclose(a, b, atol=1e-4))
print('more than 100 times as fast:', t_slow > 100 * t_fast)""", "The same calculation, once with Python loops, and once with one line for all the photos. How large is the difference?")
C_FORMATS = nb.code("u-nb-formats", "Three kinds of decimal numbers", """for kind in (torch.float32, torch.float16, torch.bfloat16):
    i = torch.finfo(kind)
    print(f'{str(kind)[6:]:<9} {i.bits} bits | largest {i.max:.0e} | smallest ordinary {i.tiny:.0e} | next number after 1: 1 + {i.eps:.4f}')
half, brain = torch.float16, torch.bfloat16
print('70000 as float16 :', torch.tensor(70000.0).to(half).item(), '| as bfloat16:', torch.tensor(70000.0).to(brain).item())
print('1e-8 as float16  :', torch.tensor(1e-8).to(half).item(), '| as bfloat16:', f'{torch.tensor(1e-8).to(brain).item():.1e}')
print('3.14159 as float16:', round(torch.tensor(3.14159).to(half).item(), 5), '| as bfloat16:', round(torch.tensor(3.14159).to(brain).item(), 5))""", "Both small formats have 16 bits. One of them can store very large and very small numbers, and the other one is more precise. What becomes of 70,000, and what of 0.00000001?")
C_LOST = nb.code("u-nb-lost", "Small steps disappear", """for kind in (torch.float32, torch.bfloat16, torch.float16):
    w = torch.tensor(1.0, dtype=kind)
    for _ in range(1000):
        w = w + torch.tensor(1e-4, dtype=kind)              # 1,000 small steps: from 1.0 to 1.1
    print(f'{str(kind)[6:]:<9} after 1,000 steps of 0.0001: {w.item():.3f}')
w, step = torch.tensor(1.0), torch.tensor(1e-4, dtype=torch.bfloat16)
for _ in range(1000): w = w + step          # the WEIGHT in 32 bits, and only the step in 16
print(f'mixed     after 1,000 steps of 0.0001: {w.item():.3f}')""", "A weight of 1.0 is to grow by 0.0001, a thousand times. Where does it arrive with 16 bits?")
C_AUTOCAST = nb.code("u-nb-autocast", "Each calculation in the right format", """torch.manual_seed(0)
net = make_net()
x, t = train[0][:64], train[1][:64]
with torch.autocast('cpu', dtype=torch.bfloat16):           # with a graphics card: 'cuda'
    out = net(x)
    loss = F.cross_entropy(out, t)
loss.backward()                             # outside!
short = lambda t: str(t.dtype)[6:]
print('weights:', short(net[0].weight), '| matrix product:', short(out), '| loss:', short(loss), '| slopes:', short(net[0].weight.grad))

def learn(mixed):
    torch.manual_seed(0)
    net = make_net()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001)
    for _ in range(5):
        for j in torch.randperm(len(train[0])).split(64):
            with torch.autocast('cpu', dtype=torch.bfloat16, enabled=mixed):
                loss = F.cross_entropy(net(train[0][j]), train[1][j])
            optimizer.zero_grad(); loss.backward(); optimizer.step()
    return accuracy(net, val)
print(f'right with 32 bits: {learn(False):.0%} | mixed: {learn(True):.0%}')""", "Inside `autocast`: which results are calculated with 16 bits? And does the network get worse through this?")
C_SCALE = nb.code("u-nb-scale", "Saving tiny slopes", """slope = torch.tensor([3e-8, 2e-9, 5e-10])   # the true slopes of a deep network
print('as float16                :', slope.to(torch.float16).tolist())
factor = 65536                              # multiply the LOSS. Then all the slopes become larger by the same factor
saved = (slope * factor).to(torch.float16)
print('multiplied, then float16  :', [f'{v:.1e}' for v in saved.tolist()])
print('and divided again (32 bit):', [f'{v:.1e}' for v in (saved.float() / factor).tolist()])
print('factor too large          :', (torch.tensor([3.0]) * factor).to(torch.float16).tolist(), '-> skip this step, and halve the factor')""", "float16 turns everything below about 0.00000003 into 0. How can you save the slopes without changing the formats?")
C_ACCUM = nb.code("u-nb-accum", "A large batch in small portions", """torch.manual_seed(0)
net = make_net()
X, y = train[0][:256], train[1][:256]
def slopes(parts, divide):
    net.zero_grad()
    for x, t in zip(X.chunk(parts), y.chunk(parts)):
        loss = F.cross_entropy(net(x), t)
        (loss / parts if divide else loss).backward()       # the slopes are added up
    return net[0].weight.grad.clone()
whole = slopes(1, True)
print('4 portions of 64, divided by 4:', torch.allclose(whole, slopes(4, True), atol=1e-6))
print('without dividing              :', f'{(slopes(4, False).norm() / whole.norm()).item():.1f} times too large')
norm = nn.Sequential(nn.Linear(784, 8), nn.BatchNorm1d(8))
with torch.no_grad(): a, b = norm(X), torch.cat([norm(x) for x in X.chunk(4)])
print('with batch norm it is no longer the same:', not torch.allclose(a, b, atol=1e-3))""", "The memory is only enough for 64 photos, but you want to take a step with 256. What do you have to divide by?")
C_CHECKPOINT = nb.code("u-nb-checkpoint", "Calculate twice, and keep less", """from torch.utils.checkpoint import checkpoint
torch.manual_seed(0)
blocks = nn.ModuleList([nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU()) for _ in range(8)])
x = torch.randn(512, 256)

def run(again):
    kept = [0]                              # count what's kept for the way back (without the weights)
    weights = {id(p) for p in blocks.parameters()}
    def note(t):
        if id(t) not in weights and t.shape[0] == 512: kept[0] += t.numel() * 4
        return t
    for p in blocks.parameters(): p.grad = None
    with torch.autograd.graph.saved_tensors_hooks(note, lambda t: t):
        h = x
        for b in blocks:
            h = checkpoint(b, h, use_reentrant=False) if again else b(h)
    size = kept[0]
    h.sum().backward()
    return size / 1e6, blocks[0][0].weight.grad.clone()

(a, ga), (b, gb) = run(False), run(True)
print(f'kept for the way back: {a:.1f} MB | with checkpoint: {b:.1f} MB')
print('the same slopes:', torch.allclose(ga, gb))""", "With `checkpoint`, a block throws its intermediate results away, and calculates them again on the way back. Do the same slopes come out?")
C_COMPILE = nb.code("u-nb-compile", "When does it have to translate again?", """count = [0]
def spy(graph, examples):                   # our own 'translator': it only counts how often it's called
    count[0] += 1
    return graph.forward

def times(f, *inputs, dynamic=None):        # None is what PyTorch does by itself
    torch.compiler.reset()
    count[0] = 0
    g = torch.compile(f, backend=spy, dynamic=dynamic)
    for x in inputs: g(x)
    return count[0]

def simple(x): return (x * 2).sin().sum()
def nosy(x):
    y = x * 2
    if y.sum().item() > 0:                  # Python wants to know a value: the plan has to be interrupted here
        y = y + 1
    return y.sin()

print('10 times the same shape  :', times(simple, *[torch.ones(8)] * 10), 'translation(s)')
shapes = [torch.ones(n) for n in range(8, 14)]
print('6 different shapes       :', times(simple, *shapes))
print('6 shapes, dynamic=False  :', times(simple, *shapes, dynamic=False))
print('with a look at a value   :', times(nosy, *[torch.ones(8)] * 10), 'pieces instead of one')""", "`torch.compile` translates your function into faster code. When does it have to do this again?")
C_BATCH = nb.code("u-nb-batch", "Larger batches, fewer steps", """def learn(batch, rate):
    torch.manual_seed(0)
    net = make_net()
    optimizer = torch.optim.SGD(net.parameters(), lr=rate, momentum=0.9)
    steps = 0
    for _ in range(5):
        for j in torch.randperm(len(train[0])).split(batch):
            loss = F.cross_entropy(net(train[0][j]), train[1][j]); optimizer.zero_grad(); loss.backward(); optimizer.step(); steps += 1
    return steps, accuracy(net, val)
for batch, rate in ((32, 0.01), (512, 0.01), (512, 0.1)):
    steps, right = learn(batch, rate)
    print(f'batch {batch:>3}, rate {rate}: {steps:>3} steps, {right:.0%} right')""", "Five epochs each. With batches that are 16 times as large, there are 16 times fewer steps. What does that do to the result, if the rate stays the same?")
C_WORK = nb.code("r-nb-work", "The way you'd do it at work: one step with everything", """torch.manual_seed(0)
kind = 'cuda' if torch.cuda.is_available() else 'cpu'
brain = kind == 'cpu' or torch.cuda.is_bf16_supported(including_emulation=False)
half = torch.bfloat16 if brain else torch.float16           # an older card (T4) doesn't know bfloat16
net = make_net(256, 0.1).to(kind)
fast = net                                  # on a large network: fast = torch.compile(net)
optimizer = torch.optim.AdamW(net.parameters(), lr=0.002)
scaler = torch.amp.GradScaler(kind, enabled=half == torch.float16)      # with bfloat16, it does nothing
X, y = train[0].to(kind), train[1].to(kind)                 # small enough: everything onto the card
parts = 2                                   # two portions of 64 make one step
losses = []
for epoch in range(5):
    net.train()
    total = torch.zeros((), device=kind)    # add up on the card, and only ask once per epoch
    for j in torch.randperm(len(X), device=kind).split(64 * parts):
        optimizer.zero_grad(set_to_none=True)
        for k in j.chunk(parts):
            with torch.autocast(kind, dtype=half):
                loss = F.cross_entropy(fast(X[k]), y[k], reduction='sum') / len(j)
            scaler.scale(loss).backward()
            total += loss.detach() * len(j)
        scaler.unscale_(optimizer)          # back to the real size, before the clipping
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(optimizer)              # skips the step if there's an inf
        scaler.update()
    losses.append(total.item() / len(X))
print('loss falls:', losses[0] > losses[-1], f'| from {losses[0]:.1f} to {losses[-1]:.1f}')
print(f'{accuracy(net.cpu(), val):.0%} right')""", "Half-size numbers, two portions per step, clipping, and only one look at the loss per epoch. In which order?")
C_PROFILE = nb.code("r-nb-profile", "Where does the time go?", """from torch.profiler import ProfilerActivity, profile, record_function
net = make_net(512)
optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
x, t = train[0][:256], train[1][:256]
with profile(activities=[ProfilerActivity.CPU]) as p:
    for _ in range(10):
        with record_function('MY: prepare'): batch = torch.stack([row for row in x])        # clumsy: taken apart, and put together again
        with record_function('MY: forward'): loss = F.cross_entropy(net(batch), t)
        with record_function('MY: backward'): optimizer.zero_grad(); loss.backward()
        with record_function('MY: step'): optimizer.step()
mine = {e.key: e.cpu_time_total for e in p.key_averages() if e.key.startswith('MY')}
print('parts:', sorted(k[4:] for k in mine))
print('the profiler has seen', 'more than 20' if len(p.key_averages()) > 20 else 'few', 'different operations')
print('matrix products are among them:', any('mm' in e.key for e in p.key_averages()))
# print(p.key_averages().table(sort_by='cpu_time_total', row_limit=8))      # take away the # to see the whole table""", "The profiler writes down how long each operation takes. With `record_function`, you give names to the parts of your own program.")

# ---------------------------------------------------------------------------
# Practice and Apply in the notebook
# ---------------------------------------------------------------------------
nb.text("## Part 2: Practice\n\nWrite your solution, run the cell, and then run the check cell under it. When the tests pass, it prints an output. Paste it on the page, in the *Practice* stage.")
P1 = nb.problem("Practice 1: Without a single loop", """
Three functions, each for a whole batch of photos with the shape (n, 28, 28). They must not contain **any loop** over photos or pixels. The check counts, and measures.

- `brighten(P, factors)`: multiplies photo `i` by `factors[i]` (shape (n,)).
- `cut_out(P, rows, cols, size)`: in photo `i`, sets the square with the upper left corner (`rows[i]`, `cols[i]`) and the side `size` to 0. (This is called *cutout*, and protects against learning by heart.) The original stays unchanged.
- `shift(P, down)`: moves photo `i` down by `down[i]` rows (0 to 27). What leaves at the bottom comes in again at the top.
""", """def brighten(P, factors):
    # TODO
    pass


def cut_out(P, rows, cols, size):
    # TODO
    pass


def shift(P, down):
    # TODO
    pass""", """def brighten(P, factors):
    return P * factors[:, None, None]


def cut_out(P, rows, cols, size):
    place = torch.arange(28)
    r = (place >= rows[:, None]) & (place < rows[:, None] + size)
    c = (place >= cols[:, None]) & (place < cols[:, None] + size)
    return P.masked_fill(r[:, :, None] & c[:, None, :], 0)


def shift(P, down):
    source = (torch.arange(28) - down[:, None]) % 28
    return P.gather(1, source[:, :, None].expand(-1, -1, 28))""", '''def check():
    import inspect
    P = torch.arange(3 * 784.0).reshape(3, 28, 28) + 1
    keep = P.clone()
    a = brighten(P, torch.tensor([1.0, 2.0, 0.5]))
    assert a is not None, "brighten returns nothing yet"
    assert torch.equal(a, torch.stack([P[0], P[1] * 2, P[2] * 0.5])), "photo i times factors[i]: give factors two more dimensions"
    rows, cols = torch.tensor([0, 10, 25]), torch.tensor([3, 20, 0])
    b, want = cut_out(P, rows, cols, 5), P.clone()
    for i in range(3):
        want[i, rows[i]:rows[i] + 5, cols[i]:cols[i] + 5] = 0
    assert b is not None, "cut_out returns nothing yet"
    assert torch.equal(P, keep), "the original has been changed"
    assert torch.equal(b, want), "cut_out: the square isn't in the right place, or doesn't have the right size (at the edge, it's simply cut off)"
    c = shift(P, torch.tensor([0, 1, 27]))
    assert c is not None, "shift returns nothing yet"
    assert torch.equal(c, torch.stack([P[0], torch.roll(P[1], 1, 0), torch.roll(P[2], 27, 0)])), "shift: row r of the result comes from row r - down"
    for f in (brighten, cut_out, shift):
        try:
            code = " ".join(line.split("#")[0] for line in inspect.getsource(f).splitlines())
        except OSError:
            code = ""
        assert " for " not in code and "while " not in code, f"{f.__name__} still contains a loop"
    # And now for real: one photo, treated four times
    photo = train[0][0].reshape(1, 28, 28).repeat(4, 1, 1)
    photo = photo - photo.min()
    out = shift(cut_out(brighten(photo, torch.tensor([1.0, 1.0, 1.0, 1.0])), torch.tensor([0, 10, 0, 14]), torch.tensor([0, 4, 0, 14]), 8), torch.tensor([0, 0, 10, 6]))
    small = F.avg_pool2d(out[:, None], 4)[:, 0]
    small = small / small.max()
    rows = [" | ".join("".join(" .:+#"[min(4, int(v * 5))] for v in small[i, r]) for i in range(4)).rstrip() for r in range(7)]
    return "the boot: original, cut out, shifted, both\\n" + "\\n".join(rows)''')
P2 = nb.problem("Practice 2: The slow training", """
This training gives the right result, but it wastes time in many places. Make it faster, **without changing the result**: the weights at the end have to be the same (up to rounding), and so does the returned history (a list with the mean loss of each epoch, ordinary numbers).

The check doesn't measure seconds. It counts how often your program asks for a single number (`.item()`, `.tolist()`, `float(...)`), how many photos are fetched one by one, and how much unnecessary work is done.
""", """def training(net, X, y, orders, rate):
    # orders: for each epoch, a tensor with the order of the photos
    optimizer = torch.optim.SGD(net.parameters(), lr=rate)
    history = []
    for order in orders:
        total = 0.0
        for a in range(0, len(order), 50):
            x = torch.stack([X[i] for i in order[a:a + 50]])
            t = torch.tensor([y[i].item() for i in order[a:a + 50]])
            loss = F.cross_entropy(net(x), t)
            right = (net(x).argmax(1) == t).float().mean().item()       # nobody ever uses this
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(t)
        history.append(total / len(order))
    return history""", """def training(net, X, y, orders, rate):
    optimizer = torch.optim.SGD(net.parameters(), lr=rate)
    history = []
    for order in orders:
        total = torch.zeros(())
        for j in order.split(50):
            loss = F.cross_entropy(net(X[j]), y[j])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(j)
        history.append(total.item() / len(order))
    return history""", '''def check():
    X, y = train[0][:220], train[1][:220]
    orders = [torch.randperm(220, generator=torch.Generator().manual_seed(s)) for s in range(3)]
    torch.manual_seed(0)
    start = make_net(32)
    def reference():
        net = copy.deepcopy(start)
        opt, out = torch.optim.SGD(net.parameters(), lr=0.1), []
        for order in orders:
            total = 0.0
            for j in order.split(50):
                loss = F.cross_entropy(net(X[j]), y[j]); opt.zero_grad(); loss.backward(); opt.step()
                total += loss.item() * len(j)
            out.append(total / 220)
        return net, out
    good, wanted = reference()
    net, asked, passes, stacks = copy.deepcopy(start), [0], [0], [0]
    net.register_forward_hook(lambda m, i, o: passes.__setitem__(0, passes[0] + 1))
    old = {n: getattr(torch.Tensor, n) for n in ("item", "tolist", "__float__", "__iter__")}
    stack = torch.stack
    def spy(name):
        def f(self, *a, **k):
            asked[0] += 1
            return old[name](self, *a, **k)
        return f
    def counted(*a, **k):
        stacks[0] += 1
        return stack(*a, **k)
    for n in old:
        setattr(torch.Tensor, n, spy(n))
    torch.stack = counted
    try:
        history = training(net, X, y, orders, 0.1)
    finally:
        for n, f in old.items():
            setattr(torch.Tensor, n, f)
        torch.stack = stack
    assert history is not None and len(history) == 3 and all(isinstance(v, float) for v in history), "return a list with one ordinary number per epoch"
    assert all(abs(a - b) < 1e-4 for a, b in zip(history, wanted)), f"the history has changed: {history} instead of {wanted}"
    assert all(torch.allclose(a, b, atol=1e-4) for a, b in zip(net.parameters(), good.parameters())), "the weights at the end are different"
    assert passes[0] == 15, f"the network was called {passes[0]} times for 15 steps. What's the second time for?"
    assert stacks[0] == 0, "the photos are still fetched one by one. X[j] with a whole tensor of numbers fetches them all at once"
    assert asked[0] <= 3, f"your program asked {asked[0]} times for single numbers. Three times is enough: once per epoch. Add up the losses as a tensor (with detach)"
    return f"before: {220 + 5 + 5} questions per epoch\\nnow: {asked[0] // 3} per epoch, {passes[0]} passes for 15 steps\\nhistory unchanged: " + ", ".join(f"{v:.2f}" for v in history)''')

nb.text("## Part 3: Apply\n\nYou find the bottleneck of a training, and then train with half-size numbers, with your own tools. Paste the three outputs on the page, in the *Apply* stage.")
A1 = nb.problem("Milestone 1: The stopwatch", """
Write the class `Stopwatch(now=time.perf_counter)`. `now` is a function that returns the time in seconds. (The check uses a pretend clock.)

- `with watch.part("load"): ...` measures a part. The same name may come as often as you like, and the times are added up. It has to work even if an error occurs inside.
- `watch.report()`: a list with `(name, seconds altogether, share of the total)`, the largest first.
- `watch.best_case(name, factor)`: by which factor does the *whole* become faster if this part becomes `factor` times as fast? (`factor` may also be `math.inf`.)

Tip: `contextlib.contextmanager` turns a function with `yield` into something for `with`.
""", """import contextlib


class Stopwatch:
    def __init__(self, now=time.perf_counter):
        # TODO
        self.now = now

    @contextlib.contextmanager
    def part(self, name):
        # TODO
        yield

    def report(self):
        # TODO
        pass

    def best_case(self, name, factor):
        # TODO
        pass""", """import contextlib


class Stopwatch:
    def __init__(self, now=time.perf_counter):
        self.now, self.times = now, {}

    @contextlib.contextmanager
    def part(self, name):
        start = self.now()
        try:
            yield
        finally:
            self.times[name] = self.times.get(name, 0.0) + self.now() - start

    def report(self):
        total = sum(self.times.values())
        return sorted(((n, s, s / total) for n, s in self.times.items()), key=lambda r: -r[1])

    def best_case(self, name, factor):
        total = sum(self.times.values())
        return total / (total - self.times[name] + self.times[name] / factor)""", '''def check():
    clock = [100.0]
    def work(s):
        clock[0] += s
    w = Stopwatch(lambda: clock[0])
    for _ in range(3):
        with w.part("load"):
            work(2.0)
        work(50.0)
        with w.part("learn"):
            work(1.0)
    r = w.report()
    assert r is not None, "report returns nothing yet"
    assert [x[0] for x in r] == ["load", "learn"], "the largest part comes first"
    assert abs(r[0][1] - 6) < 1e-9 and abs(r[1][1] - 3) < 1e-9, "add up the times of the same name. What happens between the parts doesn't count"
    assert abs(r[0][2] - 2 / 3) < 1e-9, "the share: this part divided by all the parts together"
    try:
        with w.part("learn"):
            work(3.0)
            raise ValueError("oops")
    except ValueError:
        pass
    assert abs(dict((a, b) for a, b, _ in w.report())["learn"] - 6) < 1e-9, "the time also counts if an error occurs inside (try / finally)"
    assert w.best_case("load", 2) is not None, "best_case returns nothing yet"
    assert abs(w.best_case("load", 2) - 12 / 9) < 1e-9, "12 seconds altogether, 6 of them become 3: 12 / 9"
    assert abs(w.best_case("load", math.inf) - 2) < 1e-9
    # And now for real: the log of a training with large photos. What's worth it?
    w = Stopwatch(lambda: clock[0])
    for step in range(1000):
        for name, s in (("open photos", 0.120), ("to the card", 0.008), ("forward", 0.030), ("backward", 0.055), ("step", 0.007)):
            with w.part(name):
                work(s)
    lines = [f"{n}: {100 * p:.0f} of 100 seconds" for n, s, p in w.report()]
    return "\\n".join(lines) + f"\\na card that is twice as fast: {1 / (1 - 0.5 * sum(p for n, _, p in w.report() if n in ('forward', 'backward', 'step'))):.2f} times as fast\\nopening photos 6 times as fast: {w.best_case('open photos', 6):.2f} times as fast"''')
A2 = nb.problem("Milestone 2: The protector", """
With float16, small slopes become 0, and large ones `inf`. Write the class `Scaler(factor=65536.0, every=3)`, a small version of PyTorch's `GradScaler`:

- `scale(loss)`: returns the loss multiplied by the current factor.
- `step(optimizer)`: first divides the slopes of all the parameters of the optimizer by the factor (parameters without a slope are left out).
  - Are they all finite? Then `optimizer.step()`, and count this step as a success. After `every` successes in a row, the factor is doubled, and the counting starts again. Return `True`.
  - Is there an `inf` or `nan` anywhere? Then **no** step. The factor is halved, the counting starts again, and `False` is returned.

You find the parameters in `optimizer.param_groups`: a list of dictionaries with the key `"params"`.
""", """class Scaler:
    def __init__(self, factor=65536.0, every=3):
        # TODO
        self.factor = factor

    def scale(self, loss):
        # TODO
        return loss

    def step(self, optimizer):
        # TODO
        pass""", """class Scaler:
    def __init__(self, factor=65536.0, every=3):
        self.factor, self.every, self.good = factor, every, 0

    def scale(self, loss):
        return loss * self.factor

    def step(self, optimizer):
        slopes = [p.grad for g in optimizer.param_groups for p in g["params"] if p.grad is not None]
        for s in slopes:
            s /= self.factor
        if not all(torch.isfinite(s).all() for s in slopes):
            self.factor, self.good = self.factor / 2, 0
            return False
        optimizer.step()
        self.good += 1
        if self.good == self.every:
            self.factor, self.good = self.factor * 2, 0
        return True""", '''def check():
    w, unused, v = (nn.Parameter(torch.tensor([float(k)])) for k in (1, 5, 2))
    opt = torch.optim.SGD([{"params": [w, unused]}, {"params": [v]}], lr=1.0)
    s = Scaler(8.0, every=2)
    assert s.scale(torch.tensor(2.0)).item() == 16, "scale: the loss times the factor"
    def go(slope):
        opt.zero_grad()
        w.grad, v.grad = torch.tensor([slope * s.factor]), torch.tensor([1.0 * s.factor])
        return s.step(opt)
    answer = go(0.25)
    assert answer is not None, "step returns nothing yet"
    assert answer is True and abs(w.item() - 0.75) < 1e-6, f"the slope 0.25 with the rate 1 leads from 1 to 0.75, and not to {w.item()}. First divide by the factor again"
    assert abs(v.item() - 1.0) < 1e-6, "the second group of parameters has been forgotten"
    assert s.factor == 8 and go(0.25) is True and s.factor == 16, "after `every` successes in a row, the factor is doubled"
    before = w.item()
    go(0.0)
    assert go(math.inf) is False and w.item() == before and not math.isnan(v.item()), "with an inf, no step may be taken at all, for any of the parameters"
    assert s.factor == 8, "after an inf, the factor is halved"
    go(0.0)
    assert s.factor == 8, "the counting of the successes has to start again after an inf"
    assert go(math.nan) is False, "nan isn't finite, either"
    # And now for real: the diary of a factor that is far too large at the beginning
    torch.manual_seed(0)
    net, lines = make_net(32), []
    opt, s = torch.optim.SGD(net.parameters(), lr=0.05), Scaler(2.0 ** 24, every=40)
    for p in net.parameters():
        p.register_hook(lambda g: g.to(torch.float16).float())
    skipped, loss = 0, None
    for i in range(200):
        j = torch.randint(0, 6000, (64,), generator=torch.Generator().manual_seed(i))
        loss = F.cross_entropy(net(train[0][j]), train[1][j])
        opt.zero_grad()
        s.scale(loss).backward()
        skipped += not s.step(opt)
    return f"steps skipped at the beginning or later: {'some' if skipped else 'none'}\\nthe factor has settled far below its start: {s.factor < 2.0 ** 22}\\nright after 200 steps: {accuracy(net, val):.0%}"''')
A3 = nb.problem("Milestone 3: Training with half-size slopes", """
Write `train_fast(net, data, orders, rate, parts, scaler, clip)`:

- SGD with momentum 0.9 and the learning rate `rate`. `orders` contains for each epoch a tensor with the order of the photos. One step uses 128 photos (the last one has fewer).
- Each step is calculated in `parts` portions (`chunk`). The forward pass and the loss are calculated inside `torch.autocast("cpu", dtype=torch.bfloat16)`. The slopes have to be exactly those of the *mean over the whole step*, even if the portions aren't equally large.
- Use `scaler.scale(...)` for `backward`, and `scaler.step(optimizer)` at the end.
- **Clipping:** the *true* slopes (without the factor) are to be limited to `clip`. Tip: the slopes are still multiplied by `scaler.factor` at this point. So is their size.
- Return the mean loss of the last epoch (over all the photos) as an ordinary number. Ask for a number **once per epoch** at most.
""", """def train_fast(net, data, orders, rate, parts, scaler, clip):
    # TODO
    pass""", """def train_fast(net, data, orders, rate, parts, scaler, clip):
    X, y = data
    optimizer = torch.optim.SGD(net.parameters(), lr=rate, momentum=0.9)
    net.train()
    for order in orders:
        total = torch.zeros(())
        for j in order.split(128):
            optimizer.zero_grad()
            for k in j.chunk(parts):
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    loss = F.cross_entropy(net(X[k]), y[k], reduction="sum")
                scaler.scale(loss / len(j)).backward()
                total += loss.detach()
            torch.nn.utils.clip_grad_norm_(net.parameters(), clip * scaler.factor)
            scaler.step(optimizer)
    return total.item() / len(orders[-1])""", '''def check():
    X, y = train[0][:300], train[1][:300]
    order = torch.randperm(300, generator=torch.Generator().manual_seed(3))
    torch.manual_seed(0)
    start = make_net(32)
    def run(parts, factor, clip=1e9, rate=0.05, half=False):
        net = copy.deepcopy(start)
        seen = []
        net[0].register_forward_hook(lambda m, i, o: seen.append((len(i[0]), o.dtype)))
        if half:
            for p in net.parameters():
                p.register_hook(lambda g: g.to(torch.float16).float())
        return net, train_fast(net, (X, y), [order], rate, parts, Scaler(factor, 1000), clip), seen
    a, loss, seen = run(1, 1.0)
    assert loss is not None, "train_fast returns nothing yet"
    assert isinstance(loss, float) and [s[0] for s in seen] == [128, 128, 44], "three steps: 128, 128 and 44 photos"
    assert all(s[1] == torch.bfloat16 for s in seen), "the forward pass belongs inside autocast with bfloat16"
    b, other, seen = run(3, 1.0)
    assert len(seen) == 9, "with parts=3, each step consists of three portions"
    same = lambda a, b, tol=2e-3: all(torch.allclose(p, q, atol=tol) for p, q in zip(a.parameters(), b.parameters()))
    assert abs(other - loss) < 0.02, "the loss has to be the mean over all the photos, however large the portions are"
    assert same(a, b), "three portions have to give the same as one large one. The last portion is smaller: use the sum, and divide by the size of the whole step"
    c, _, _ = run(1, 4096.0)
    assert same(a, c, 1e-4), "the factor must not change the result"
    d, e = run(1, 1.0, 0.01)[0], run(1, 4096.0, 0.01)[0]
    assert not same(d, a, 1e-4), "clip has no effect"
    assert same(d, e, 1e-4), "with a factor, the clipping limits something different. Compare the size with clip times the factor"
    # And now for real: slopes so small that float16 only sees zeros
    orders = [torch.randperm(6000, generator=torch.Generator().manual_seed(s)) for s in range(6)]
    result = []
    for factor in (1.0, 2.0 ** 20):
        torch.manual_seed(1)
        net = make_net(128)
        for p in net.parameters():
            p.register_hook(lambda g: (g * 1e-7).to(torch.float16).float() * 1e7)
        train_fast(net, train, orders, 0.05, 2, Scaler(factor, 10 ** 9), 1.0)
        result.append(accuracy(net, val))
    assert result[1] > 0.8, f"only {result[1]:.0%} right with the protector"
    return f"tiny slopes in float16, without a protector: {'learns badly or not at all' if result[0] < 0.75 else 'learns'}\\nwith your protector: {result[1]:.0%} right\\ntwo portions per step, 16 bits, and the same network"''')
nb.text("## Finished?\n\nPaste the three outputs on the page. If you like, go on: switch on a graphics card, make the network 20 times as wide, and measure with your `Stopwatch` (don't forget `torch.cuda.synchronize()`). From which width on is the card faster than the processor?")
nb.save()

# ---------------------------------------------------------------------------
# Measured once (1 January 2027) on a computer with two processor cores and without a graphics card, PyTorch 2.16.
# They're written down here so that the page doesn't change with every run.
# ---------------------------------------------------------------------------
SPEED = [["1", "1.1 ms", "930"], ["16", "1.9 ms", "8,700"], ["64", "3.4 ms", "19,000"], ["256", "9.6 ms", "27,000"], ["1,024", "34 ms", "30,000"]]
TRICKS = [["Nothing special", "13.4 ms", "1"], ["`autocast` with bfloat16", "6.5 ms", "2.0"], ["`torch.compile` (after 2.6 seconds for the first step)", "13.5 ms", "1.0"]]
assert near(13.36 / 6.52, 2.05, 0.01) and near(1 / (0.55 / 6 + 0.45), 1.85, 0.01)
assert near(100 / (100 - 20 + 2), 1.22, 0.005) and near(100 / 20, 5, 1e-9) and near(2 ** -24, 5.96e-8, 1e-10) and 200 * 1000 / 60000 > 3

TRACE = """load = 120.0
learn = 92.0
move = 8.0
total = load + learn + move
faster_card = load + learn / 2 + move
gain_card = total / faster_card
faster_load = load / 6 + learn + move
gain_load = total / faster_load
both = load / 6 + learn / 2 + move
gain_both = total / both"""

CODE_HALF = """import numpy as np
def train(weight, slope, factor=1.0):
    '''Learns w = 1.5 with tiny slopes. weight and slope: in which format are they stored?'''
    w = np.array(1.0, dtype=weight)
    for _ in range(3000):
        true = 2e-8 * (float(w) - 1.5)                  # the slope of a very small loss
        g = np.array(true * factor, dtype=slope)        # calculated with the multiplied loss, and stored
        step = 1e5 * float(g) / factor                  # divide again, in 64 bits
        w = np.array(float(w) - step, dtype=weight)
    return float(w)

f16, f32 = np.float16, np.float32
print('everything in 32 bits             :', round(train(f32, f32), 3))
print('slopes in 16 bits                 :', round(train(f32, f16), 3))
print('slopes in 16 bits, loss * 65536   :', round(train(f32, f16, 65536.0), 3))
print('weights in 16 bits as well        :', round(train(f16, f16, 65536.0), 3))
print('the smallest number in 16 bits    :', np.finfo(f16).smallest_subnormal)"""

UNDERSTAND = [
    story("The Fastest Knife in Town", r"""
The helper has bought a new knife. It cost a whole week's wages. "With this, I can cut onions twice as fast," he says.

The next day, the guests wait just as long as before.

"That can't be," he says. He cuts so fast that you can hardly see his hand.

Meena gives the niece a piece of chalk and the kitchen clock. "Write down what he's doing. Every minute."

After an hour, the blackboard says: *onions, 6 minutes. Waiting for the oil to get hot, 21 minutes. Going to the cellar, 18 minutes. Looking for the lid, 9 minutes. Cooking, 6 minutes.*

The helper looks at the blackboard for a long time.

"If you could cut onions infinitely fast," says Meena, "we'd save six minutes of sixty."

"And if we put the oil on first thing in the morning ..."

"And the sacks next to the stove. And the lid on a hook." She hands him the chalk. "You can still keep the knife. It's beautiful." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
A training that takes one hour instead of ten isn't only cheaper. You can try out ten ideas instead of one. That's why speed in this field is nearly as important as a good idea. But most people speed up the wrong thing. Six parts:

1. **Measuring:** where does the time go, and what's the most that you can gain?
2. **Simple things first:** no loops, few questions, large portions.
3. **Smaller numbers:** 16 instead of 32 bits, and what gets lost.
4. **Less memory:** small portions, and calculating twice.
5. **Translating:** `torch.compile`.
6. **Larger batches:** faster isn't always better.

You need C3.4 (the loop), C3.5 (memory, graphics card) and A7.2 (rounding). A good place for a break is after part 3. Most of it also works without a graphics card."""),
    callout("u-measure", "key-idea", "Part 1: Measure first", r"""
Before you change anything, write down how long each part takes: preparing the data, moving them, forward, backward, the optimizer, the rest.

Three rules for measuring:

1. **Throw the first few away.** At the beginning, memory is reserved, files are read, and programs are translated.
2. **Take the middle of many values,** and not the mean: one single interruption would spoil it.
3. **With a graphics card, wait:** `torch.cuda.synchronize()` before each look at the clock (C3.5).

And a quick test that always works: **train on one and the same batch that's already on the card.** If this is much faster than the real training, your problem is the data, and not the network."""),
    C_TIME,
    worked("u-we-amdahl", "What's the most that you can gain?", [
        ("The measurement", r"Of 100 seconds, 55 go to opening photos, 42 to calculating, and 3 to the rest."),
        ("A card that is twice as fast", r"$55 + 21 + 3 = 79$ seconds. So $\frac{100}{79} = 1.27$ times as fast. For a lot of money."),
        ("A card that is infinitely fast", r"$55 + 0 + 3 = 58$. Never more than $1.72$ times."),
        ("Opening photos 6 times as fast", r"$9.2 + 42 + 3 = 54.2$. That's $1.85$ times as fast, with a few lines of code (C3.3)."),
        ("The rule", r"If a part makes up the share $p$, then making it infinitely fast gives you at most $\frac{1}{1 - p}$. This is called **[[Amdahl's law]]**."),
        ("And afterwards?", r"Measure again! Now calculating is the largest part, and only *now* is a faster card worth it.")],
        "Always work on the largest part, and stop when it's no longer the largest."),
    quick("u-qc-amdahl", "The optimizer step takes up 20% of the time. By which factor does the training become faster at most if this step takes no time at all?", "1.25", r"$\frac{1}{1 - 0.2}$. Not worth a week of work."),
    callout("u-simple", "definition", "Part 2: Simple things first", r"""
**No Python loops over numbers, pixels or examples.** Each line of Python costs about as much time as thousands of multiplications in a matrix. So say with *one* command what should happen to *all* of them ([[vectorization]], A7.1).

**Ask rarely.** `loss.item()`, `print(loss)`, `if loss > 3:` all force the graphics card to finish everything first, and the processor to wait. Add up the losses as a *tensor* (`total += loss.detach()`), and only ask once per epoch.

**Large portions.** Each order to the card costs the same, whether it's about 10 numbers or 10 million.

**Everything onto the card** if the data fit: then nothing has to be moved at all.

**No slopes where none are needed:** `torch.inference_mode()` when using the network."""),
    C_LOOP,
    worked("u-we-vector", "From the loop to a single line", [
        ("The task", r"Multiply each of 64 photos by a brightness of its own. `P` has the shape $(64, 28, 28)$, and `f` has $(64,)$."),
        ("First thought", r"`for i in range(64): out[i] = P[i] * f[i]`. 64 orders."),
        ("Simply `P * f`?", r"Error: $28$ and $64$ don't fit. The shapes are compared from the right (A7.1)."),
        ("Give `f` two more dimensions", r"`f[:, None, None]` has the shape $(64, 1, 1)$. The ones are stretched to $28 \cdot 28$."),
        ("One line", r"`P * f[:, None, None]`. One order."),
        ("And something with *if*?", r"*Make a square black* becomes a table of yes and no: row between $r$ and $r + 5$ **and** column between $c$ and $c + 5$. Two small lists per photo, connected with `&`. You'll do this in Practice.")],
        "Don't ask 'what do I do with photo i?', but 'what shape does the answer have, and what do I have to stretch?'."),
    compare("u-table-speed", "Large portions (one training step of a network with 1.9 million weights, measured on a computer with two processor cores)", ["Photos per batch", "Time per step", "Photos per second"], SPEED),
    worked("u-we-speed", "Read the table", [
        ("From 1 to 16 photos", r"The step takes $1.7$ times as long, but does 16 times as much. One photo alone hardly uses the processor at all."),
        ("From 256 to 1,024", r"4 times as much work, and 3.5 times as much time. Now it's busy, and there's hardly anything left to gain."),
        ("On a graphics card", r"The same picture, but the point at which it's busy comes much later. That's why you often see batches with hundreds or thousands there."),
        ("So always the largest batch?", r"For *using* the network: yes, until the memory is full. For *training*: be careful, see part 6."),
        ("Typical mistake", r"A program that asks the network separately for each of 10,000 photos. In batches of 256, it's nearly 30 times as fast, with the same answers.")],
        "Photos per second is the number you should write into your diary. Seconds per step says nothing without the batch size."),
    callout("u-formats", "definition", "Part 3: Smaller numbers", r"""
Ordinary numbers have 32 bits. With 16 bits, each number needs half the memory, moves twice as fast, and modern cards calculate with them several times as fast. What gets lost? The bits are divided differently:

| | range | exactness |
|---|---|---|
| **float32** | $10^{-38}$ to $10^{38}$ | about 7 digits |
| **float16** | $6 \cdot 10^{-8}$ to $65{,}504$ | about 3 digits |
| **[[bfloat16]]** | as float32 | about 2 digits |

float16 is more exact, but its range is small: slopes become 0, and large values `inf`. bfloat16 is coarse, but has the full range. **If your card knows bfloat16, take it.** Then you normally don't need the protector from the next section. (A learning rate that's too large still gives you `nan`, in every format.) The free T4 in Colab is an older card, and only calculates quickly with float16."""),
    C_FORMATS,
    C_LOST,
    worked("u-we-lost", "Why does the weight stay at 1.0?", [
        ("The neighbours of 1", r"In bfloat16, the next number after $1$ is $1.0078$. There's nothing in between."),
        ("The step", r"$1 + 0.0001 = 1.0001$. The nearest number that exists is $1$. So nothing happens, a thousand times in a row."),
        ("The trick", r"The *weights* and the addition stay in 32 bits. Only the expensive matrix products are calculated with 16."),
        ("Why is this enough?", r"A slope with 2 correct digits is good enough: it's only an estimate from one batch anyway (A6.3). But the weights *collect* thousands of small steps. There, rounding is deadly."),
        ("That's why it's called", r"**[[mixed precision]]**.")],
        "Calculate coarsely, and collect exactly."),
    callout("u-autocast", "definition", "How you use it", r"""
```
with torch.autocast("cuda", dtype=torch.bfloat16):
    loss = loss_function(net(x), t)
loss.backward()                 # outside
optimizer.step()
```

Inside `autocast`, PyTorch chooses a format for each operation: matrix products with 16 bits, and sensitive things such as the loss with 32. The weights stay in 32 bits, and you don't change anything in the network.

**Two lines, and often twice as fast.** It's the best bargain in this chapter."""),
    C_AUTOCAST,
    callout("u-scaler", "definition", "With float16, you need a protector", r"""
Slopes in deep networks are often smaller than $10^{-7}$. In float16, they become 0, and the network stops learning, without any error message.

The solution is called **[[loss scaling]]**: multiply the *loss* by a large factor such as $65{,}536$. By the chain rule, *all* the slopes become larger by this factor, and are saved. Before the step, divide them again, in 32 bits.

Which factor? As large as possible, but not so large that something becomes `inf`. So it's found automatically: if an `inf` appears, skip this step and halve the factor. If everything goes well for a long time, double it.

`torch.amp.GradScaler` does this for you. In Apply, you'll build it yourself."""),
    C_SCALE,
    worked("u-we-scaler", "In the right order", [
        ("Forwards, inside autocast", r"`loss = ...`"),
        ("Backwards, with the multiplied loss", r"`scaler.scale(loss).backward()`. Now all the slopes are $65{,}536$ times too large."),
        ("Want to clip?", r"First `scaler.unscale_(optimizer)`, and then `clip_grad_norm_`. Otherwise you compare the limit 1.0 with slopes that are $65{,}536$ times too large, and *everything* is clipped to practically nothing."),
        ("The step", r"`scaler.step(optimizer)`. It divides (if that hasn't been done yet), looks for `inf`, and skips the step if necessary."),
        ("Adapt the factor", r"`scaler.update()`."),
        ("In the first few steps", r"it's quite normal that some of them are skipped. The factor is only just finding its size.")],
        "With bfloat16, you can leave out all of this. That's its great advantage."),
    callout("u-less", "key-idea", "Part 4: Less memory", r"""
**[[gradient accumulation]]:** you want a batch of 256, but only 64 fit. Calculate four times with 64, let the slopes add up, and only then take one step. Divide each loss by 4. The slope is the same if the portions are equally large and nothing depends on the batch or on chance (batch norm, dropout). Clip and step only once, at the end. And it's *not faster*.

**[[gradient checkpointing]]:** throw the intermediate results away, and calculate them once more on the way back. More calculating, and far less memory. How much more depends on which blocks you choose: from a few per cent to nearly twice the forward pass. Useful when the memory is the limit: with it, a batch that's twice as large may fit.

Both of them solve a *memory* problem. If the memory isn't full, they only make you slower."""),
    C_ACCUM,
    worked("u-we-accum", "Why do you divide by the number of portions?", [
        ("The large batch", r"Four examples with the slopes $2, 4, 6, 8$. The mean is $5$."),
        ("Two portions", r"$(2, 4)$ has the mean $3$, and $(6, 8)$ has the mean $7$."),
        ("Added up by PyTorch", r"$3 + 7 = 10$. Twice as large as it should be."),
        ("Each loss divided by 2", r"$1.5 + 3.5 = 5$ ✓."),
        ("Portions of different sizes", r"$(2, 4, 6)$ and $(8)$: $\frac{4 + 8}{2} = 6$. Wrong! Better: take the *sum* of the losses in each portion, and divide by the size of the whole step: $\frac{2 + 4 + 6}{4} + \frac84 = 5$ ✓."),
        ("Where does this happen?", r"At the end of each epoch, and always with texts of different lengths: there, the portions contain different numbers of real words. This mistake was in a widely used library for a long time.")],
        "Sum, and divide by everything. This is right for every way of dividing up."),
    C_CHECKPOINT,
    fill("u-fill", "A large batch in small portions", [
        ("You want a batch of 512, and 64 fit into the memory. How many portions are there?", "8"), ("By which number do you divide the mean loss of each portion?", "8"), ("One portion takes 50 ms. How long does a whole step take, in ms (without the optimizer)?", "400"), ("50,000 photos: how many steps does an epoch have, without the last incomplete one?", "97"), ("What's 8 times as large if you forget to divide?", "the slope")],
        "With SGD, a slope that's 8 times as large is a learning rate that's 8 times as large. With Adam, you'd hardly notice the mistake, until you clip."),
    callout("u-compile", "definition", "Part 5: Translating", r"""
Python works off your network line by line, and gives the card one order after the other. **`torch.compile(net)`** looks at the whole plan beforehand, puts several steps together into one, and translates this into faster code.

- **The first step is slow:** seconds to minutes. It's only worth it for long trainings.
- **A new shape may mean a new translation.** The second time, PyTorch notices that the size changes, and makes a more flexible version by itself (`dynamic=None`). That usually solves the problem, but the flexible version can be a little slower. Fixed sizes are still the simplest: `drop_last=True` in training, and padding to a few fixed lengths.
- **A look at a value interrupts the plan** (*graph break*): `.item()`, `print`, or `if x.sum() > 0`. Then there are several small pieces instead of one large one.

How much does it bring? That depends. With large networks on new cards, often 1.3 to 2 times. With our small one on a processor: nothing. So measure it."""),
    C_COMPILE,
    worked("u-we-compile", "Read the output", [
        ("The same shape 10 times", "One translation. Nine times, the finished one is used again."),
        ("Six different shapes", "Only two translations! The first one is for exactly this size. With the second size, PyTorch notices that it changes, and makes a flexible version. This one fits all the others."),
        ("With `dynamic=False`", "Six translations, one for each size. With 300 different lengths, that would be a disaster: after a few attempts, PyTorch gives up, and goes on without a translation."),
        ("With a look at a value", "`if y.sum().item() > 0`: the plan can't know beforehand which way it goes. So it's cut into two pieces, and Python decides in between."),
        ("How do you get rid of it?", "`torch.where(y.sum() > 0, y + 1, y)`: calculate both, and choose. Without a question to Python, it's one piece again."),
        ("Finding such places", "`torch.compile(net, fullgraph=True)` reports an error at each interruption, with the line.")],
        "Inside the network: no print, no .item(), no if about values. This also makes it faster without compile."),
    compare("u-table-tricks", "Two tricks on our small computer (one step with 256 photos, 1.9 million weights, no graphics card)", ["What we changed", "Time per step", "Times as fast"], TRICKS),
    worked("u-we-tricks", "Read the table honestly", [
        ("`autocast`", "Twice as fast, for two lines. This processor can calculate with bfloat16. On an older one, it can even become *slower*."),
        ("`torch.compile`", "No gain at all. Our network consists of a few large matrix products, and these were already fast. There's nothing to put together."),
        ("And the 2.6 seconds", "would only be a loss here. In a training with 200 steps, that's as long as the training itself."),
        ("Does that mean that it's useless?", "No. In networks with many small operations (norms, activations, attention), there's a lot to put together."),
        ("What we learn from this", "Tables from the internet were measured on *other* computers with *other* networks. They tell you what you should try out, and not what will happen.")],
        "Change one thing, measure, keep it or take it out again. The same rule as with the quality (C3.4)."),
    callout("u-large", "key-idea", "Part 6: Larger batches, fewer steps", r"""
A batch that's 16 times as large means 16 times fewer steps per epoch. If each step stays the same size, the network gets less far.

**Rule of thumb for SGD:** if you make the batch $k$ times as large, make the learning rate $k$ times as large as well, and add a longer warm-up. For Adam, rather $\sqrt k$ times. Both are only a place to *start* looking, and no law: try a few values around it.

This works up to a certain point. Beyond it, the slope is already so exact that more examples don't make it any better. Then you only calculate more, and don't learn faster.

**So what counts isn't photos per second,** but: *how long until the network is good enough?*"""),
    C_BATCH,
    worked("u-we-batch", "Three trainings, five epochs each", [
        ("Batch 32, rate 0.01", "940 steps, 82%."),
        ("Batch 512, same rate", "60 steps, 77%. Each step is more exact, but not longer. So it's simply got less far."),
        ("Batch 512, rate 0.1", "60 steps, 83%. As good as the first one, with a sixteenth of the steps."),
        ("Why not a rate of 0.16, as the rule says?", "16 times would be 0.16. The rule is only a beginning: at some point, steps that are too large overshoot the valley. So try out a few values around it."),
        ("What did we gain?", "On our processor: according to the speed table, about half of the time. On a graphics card with a large network: far more.")],
        "If you change the batch size and not the learning rate, you've changed two things at once."),
    pitfall("u-pitfall-item", "My training loop is fast. I only print the loss in every step so that I can see what's happening.", "With a graphics card, that can cost half of the time. In order to print the number, the program has to wait until the card has worked off everything. Without printing, the processor could already prepare the next five steps in the meantime. So print every 100 steps, or add up the losses as a tensor on the card, and only ask at the end of the epoch. By the way, progress bars that show the loss do the same thing. So does `if torch.isnan(loss)` in every step."),
    counter("u-counter", "When does speeding up not pay?",
            "Faster is always better. I'll build in every trick right from the beginning.",
            "Each trick makes the program more difficult to understand, and is a place where mistakes can hide. If your training takes 3 minutes, then the clumsy version is the right one: an hour of your work costs more than all the computer time that it will ever need. The order is: first correct, then clear, then fast. And keep the slow, clear version: it's the test for the fast one. If both don't give the same result (up to rounding), the fast one is wrong, however fast it is."),
    compare("u-table-first", "What helps with what?", ["What you measure", "What you try first"], [
        ["The card jumps between 0% and 100%", "The data: more workers, smaller files, everything onto the card (C3.3)"], ["The card is at 30% all the time", "Larger batches, fewer questions, `torch.compile`"], ["The card is at 100%", "Mixed precision, and then a faster card, or several"], ["The memory is full", "Mixed precision, accumulation, checkpointing"],
        ["The first step takes a minute, and the others are fast", "Normal with `torch.compile`"], ["Every few steps, one takes very long", "A new translation because of new shapes"], ["Loss `nan` with float16 only", "bfloat16, or `GradScaler`"]]),
    deeper("u-deeper", "Several cards, attention, memory order, and the limits of speed", r"""
**Several cards.** With `DistributedDataParallel`, each card has a copy of the network, and gets a different part of the batch. After `backward`, the slopes are averaged. With 8 cards, that's nearly 8 times as fast, if the batch may be 8 times as large. If even *one* copy no longer fits on a card, the weights themselves are divided up (FSDP).

**Attention.** In transformers, `F.scaled_dot_product_attention` is often the greatest gain of all: it calculates the same thing without storing the huge table in between (*Flash Attention*, E3.3).

**Fused optimizers.** `AdamW(..., fused=True)` updates all the weights in a few large operations instead of hundreds of small ones. One word, a few per cent.

**Why do matrix products run so fast, and everything else doesn't?** Because nowadays, calculating is cheap, and *moving* numbers is expensive. In a large matrix product, each number that's fetched is used thousands of times. In an addition, only once: there, the card mostly waits for its memory. That's why networks with the same number of multiplications can differ in speed by a factor of 5. So count the time, and not the multiplications.

**Even smaller numbers.** 8 bits for training are already being used in the largest models, and 4 bits for using them (quantization). Each time, the same idea: calculate coarsely, collect exactly, and keep the range under control with factors.

**And the last resort:** a smaller network. Whether it's good enough, you only know when you've tried it. Surprisingly often, it is."""),
    summary(["Measure first. A part with the share p can make the whole at most 1 / (1 − p) times as fast.", "No Python loops over numbers, few questions to the card, large portions.", "float16 is exact but has a small range, and bfloat16 is the other way round. Weights stay in 32 bits.", "With autocast, you calculate coarsely and collect exactly. With float16, you also need a GradScaler, and unscale_ before the clipping.",
             "Accumulation and checkpointing save memory, and not time.", "torch.compile is worth it for long trainings with fixed shapes. Measure whether it helps you.", "With larger batches, adapt the learning rate. What counts is the time until the network is good enough."],
            [r"\text{gain} \le \frac{1}{1 - p}", r"\nabla(c L) = c\,\nabla L"]),
]

REINFORCE = ([
    trace_block("r-trace", "Which investment is worth it?", TRACE, ["Milliseconds per step for opening photos.", "Forward, backward and optimizer.", "On the way to the card.", "One step.", "A card that is twice as fast.", "1.26 times as fast, for a lot of money.", "Six helpers open photos.", "1.83 times as fast, for one line of code.", "Both together.", "Nearly three times. Together, they bring more than one after the other alone."], [(3, "total"), (4, "faster_card"), (6, "faster_load")]),
    runnable("r-code-half", "Learning with half-size numbers (runs here)", CODE_HALF),
    C_WORK,
    C_PROFILE,
    spot("Find the flaw", ["We calculate the forward pass and the loss inside autocast with float16.", "We call scaler.scale(loss).backward().", "To be safe, we limit the slopes to the size 1.0 with clip_grad_norm_.", "Then we call scaler.step(optimizer) and scaler.update()."], 2,
         "At this point, the slopes are still multiplied by the factor, for example 65,536. So their size is far above 1.0 every time, and after dividing, nearly nothing is left of them. The network hardly learns. `scaler.unscale_(optimizer)` belongs in front of the clipping."),
    matching("What does it save?", [("bfloat16 with autocast", "time and memory, without a protector"), ("gradient accumulation", "memory, but not time"), ("gradient checkpointing", "memory, and it costs time"), ("adding up losses with detach()", "waiting for the card"), ("torch.compile", "the many small orders from Python")],
             "Before you choose something, ask: is it the time that's missing, or the memory?"),
    cards([("What do you do first?", "Measure where the time goes."), ("A part makes up 50%. What's the most you can gain from it?", "Twice as fast."), ("Why should you avoid .item() in every step?", "The processor has to wait for the card."), ("float16 or bfloat16: which one has the larger range?", "bfloat16."),
           ("What stays in 32 bits?", "The weights."), ("What does GradScaler do when there's an inf?", "Skips the step, and halves the factor."), ("What comes before clipping with a GradScaler?", "unscale_."), ("Batch 8 times as large with SGD. What about the rate?", "About 8 times as large, with a warm-up.")]),
    explain("In 3–5 sentences, explain to a friend why you can calculate a network with 16 bits, but have to keep the weights in 32.", "The slopes are only an estimate from one batch anyway, so two or three correct digits are enough for them. This makes the matrix products much faster and halves the memory. But a weight collects thousands of tiny steps. With 16 bits, the next number after 1 is 1.008, so a step of 0.0001 is simply rounded away, and the weight never moves. That's why the calculation is done coarsely, and the adding up is done exactly.",
            ["Slopes are only an estimate, so coarse numbers are enough", "16 bits: faster, and half the memory", "Small steps are rounded away with 16 bits", "So: calculate coarsely, and collect exactly in the weights"]),
], practices([
    ("calculator", r"One step takes 400 ms: 100 ms waiting for data, 180 ms forward and backward, 80 ms for `loss.item()`, progress bar and other questions, 40 ms optimizer. (a) How many times as fast does it become if you remove the questions completely? (b) Mixed precision makes forward and backward 2.5 times as fast. What does that bring on its own? (c) Both together, and the data are prepared by helpers without any waiting? (d) What's then the largest part?",
     r"""**(a)** $\frac{400}{320} = 1.25$.

**(b)** $180 \to 72$ ms. $\frac{400}{292} = 1.37$.

**(c)** $72 + 40 = 112$ ms. $\frac{400}{112} = 3.57$.

**(d)** Forward and backward with $72$ of $112$ ms, so 64%. Now a faster card would really be worth it: twice as fast would bring $\frac{112}{112 - 56} = 2$ (the optimizer also runs on the card). At the beginning, it would only have brought $\frac{400}{400 - 110} = 1.38$."""),
    ("help", "A friend says: *\"I've read that mixed precision makes training 3 times as fast. I've switched it on, and nothing has changed. And since then, the loss is `nan` after 200 steps.\"* His card is a T4, and he uses `dtype=torch.float16` without anything else. Explain both observations, and say what he should do, step by step.",
     r"""**Why nothing is faster:** mixed precision only speeds up the matrix products on the card. If the card was waiting for something else before, it's now only waiting longer. Probably the data, or a `.item()` in every step. The "3 times" from the internet is for a network that keeps the card fully busy.

*Test:* train on one fixed batch that's already on the card. Is *this* faster now? Then the trick works, and the brake is somewhere else.

**Why `nan`:** float16 ends at 65,504. A large intermediate result becomes `inf`, and `inf - inf` or `inf · 0` becomes `nan`. Without a protector, this goes into the weights with the next step, and then everything is lost. Before that, by the way, small slopes probably became 0 as well, which he didn't notice.

**What he should do:**

1. Put in `scaler = torch.amp.GradScaler("cuda")`: `scaler.scale(loss).backward()`, `scaler.step(optimizer)`, `scaler.update()`.
2. If he clips: `scaler.unscale_(optimizer)` in front of it.
3. `backward()` *outside* of `autocast`, and the loss inside.
4. If there's still a `nan`: find the place with `torch.isfinite` after each layer. Calculate this part with 32 bits: `with torch.autocast("cuda", enabled=False)`, and the input with `.float()`.
5. On a newer card: simply `torch.bfloat16`. Then there's no need for steps 1 and 2.

**And then measure** in which part of a step the time goes. Only after that, try the next trick. At the end, compare: does the network still reach the same accuracy as with 32 bits? If it's 2 points worse, something's wrong, even if it's fast."""),
    ("help", "You can choose: (A) batch 64, 20 epochs, 2 hours; (B) batch 1,024, 20 epochs, 25 minutes; (C) batch 1,024, 60 epochs, 75 minutes. Your first attempt with B gets 88%, and A had 92%. Your colleague concludes: *\"Large batches are worse.\"* What do you think of this? Plan a fair comparison, and say in which cases you'd choose B, even if it remains a little worse.",
     r"""**What's wrong with the conclusion:** two things were changed at the same time. With batch 1,024, B only takes one sixteenth of the steps. If the learning rate stayed the same, B has simply not got as far. It's been compared how *far* somebody walks who takes 16 times fewer steps of the same size.

**A fair comparison:**
1. For B, look for a learning rate of its own (the finder from C3.4). Expectation: clearly higher, with SGD up to 16 times, with Adam about 4 times. With a longer warm-up.
2. Compare with the same *time*, and not with the same number of epochs: A for 75 minutes against C for 75 minutes. That's what we really pay for.
3. Draw the validation loss against the *minutes*. Then you can see who's in front at each moment.
4. Three random starts each.

**What I expect:** with an adapted rate, C reaches about the same as A, in a little more than half of the time. With very large batches, a small gap may remain. Then a little more regularization often helps.

**When I'd choose B, even if it's 0.5 points worse:**
- While *trying things out*: in 2 hours, I can test nearly five ideas instead of one. That brings more than 0.5 points.
- If the training is repeated every night with new data.
- If it has to be finished before a fixed time.

And then once, at the very end: the best idea with A, for the final version.

**What I'd tell my colleague:** *"You're right that our B was worse. But we've tested large batches with the learning rate of small ones. Let me repeat it with a suitable rate. It takes 25 minutes."*"""),
    ("help", "**An open problem. There's no recipe this time.** A small foundation trains a network that recognises illnesses on photos of leaves, for farmers. Each training takes 40 hours on a rented card, and costs 60 euros. They can afford ten trainings per year, and come to you with the question: *\"Should we rent a card that's twice as fast, and costs three times as much?\"* Prepare the conversation. What do you ask, what do you measure, in which order do you proceed, and what might be your recommendation in the end?",
     r"""There isn't only one right answer. A good one contains these thoughts:

**First, the calculation that they're asking for:** twice as fast at three times the price: 20 hours for 90 euros instead of 40 for 60. That only pays if *time* is what's missing, and not money. With ten trainings per year, money is what's missing. So the answer to their question is probably no. But the question behind it is a different one: *how can we try out more with our money?*

**What I'd ask:**
1. What do you need the trainings for? Ten new versions, or ten attempts to make it better?
2. How good is it now, and how good does it have to be for a farmer to be able to do something with it?
3. How many photos, how large, where are they stored?
4. Has anyone ever measured what the card is doing during the 40 hours?

**What I'd measure,** in one hour, for 1.50 euros:
- How busy is the card? I'm nearly sure that it's waiting: large photos from a telephone that are opened and made smaller anew *in each epoch*.
- 100 steps with the real data, and 100 steps with one fixed batch. The difference is what we can gain.

**In this order:**
1. *Make the photos smaller once, and save them.* Half a day of work, no risk. I guess: 40 hours become 15.
2. *Mixed precision.* Two lines. 15 become 9.
3. *Look at the curves:* does it have to be 90 epochs? If nothing happens after epoch 40, early stopping saves another half.
4. *Build on a finished network* instead of starting from scratch (C3.5). With photos of leaves, this is probably the greatest gain of all, both for the time and for the quality.
5. *Try ideas out on a fifth of the data.* Only the winners are trained completely.

After each step: does the quality still hold? If not, take it back.

**What might come out:** 3 to 5 hours per training instead of 40, so 5 to 8 euros. With the same money, more than a hundred attempts per year instead of ten. Without a more expensive card.

**My recommendation:** *"Keep the card. Give me two days. If I'm wrong, you've lost 30 euros, and then we'll talk about the faster one."*

**And one more thought that has nothing to do with speed:** with a hundred attempts instead of ten, they might spend the whole year improving the network from 91% to 92%. Perhaps the farmers would be helped more if it also ran on an old telephone without an internet connection. Or if it said *\"I don't know this leaf\"*. I'd ask the farmers before I start to optimise.

If you measured before you recommended something, and asked what the time is needed for, you've understood the chapter."""),
]))
assert near(400 / 292, 1.37, 0.001) and near(400 / 112, 3.571, 0.001) and near(400 / 290, 1.379, 0.001)

PRACTICE = (maths([
    (r"A part takes up 75% of the time. By which factor does the whole become faster at most if this part takes no time at all?", "4", 0.001, r"$\frac{1}{1 - 0.75}$"),
    (r"Of 200 ms, 80 ms go to loading. Loading becomes 4 times as fast. How many ms does a step take now?", "140", 0.001, r"$120 + 20$"),
    (r"And by which factor is the whole faster? (2 decimals)", "1.43", 0.006, r"$\frac{200}{140}$"),
    (r"A batch of 128 photos takes 40 ms. How many photos per second is that?", "3200", 0.001, r"$\frac{128}{0.04}$"),
    (r"You want a batch of 2,048, and 256 fit. How many portions do you accumulate?", "8", 0.001, r"$\frac{2048}{256}$"),
    (r"A slope is $4 \cdot 10^{-9}$, and the factor is $65{,}536$. How large is the slope that's stored? Give it as a multiple of $10^{-4}$. (1 decimal)", "2.6", 0.05, r"$4 \cdot 10^{-9} \cdot 65{,}536 = 2.6 \cdot 10^{-4}$"),
    (r"The factor starts at $65{,}536$. Three steps in a row contain an `inf`. What's the factor now?", "8192", 0.001, r"Halved three times."),
    (r"1,000 million numbers of a network are stored with 32 bits. How many GB does `bfloat16` save?", "2", 0.001, r"$4 - 2$"),
    (r"SGD with batch 32 and rate $0.02$. You take batch 256. What rate does the rule of thumb suggest?", "0.16", 0.0001, r"8 times as large"),
]), coding([
    ("This one runs here in the browser. Write `plan(times, wishes)`: `times` is a dictionary *part → milliseconds*, and `wishes` is a dictionary *part → by which factor it becomes faster*. Return `(new time, gain)`, both rounded to 2 decimals. Parts without a wish stay as they are.",
     "def plan(times, wishes):\n    # TODO\n    return None, None\n\nprint(plan({'load': 120, 'learn': 92, 'move': 8}, {'load': 6}))",
     "def plan(times, wishes):\n    new = sum(t / wishes.get(part, 1) for part, t in times.items())\n    return round(new, 2), round(sum(times.values()) / new, 2)\n\nprint(plan({'load': 120, 'learn': 92, 'move': 8}, {'load': 6}))",
     "assert plan({'a': 10}, {}) != (None, None), 'nothing is calculated yet'\nassert tuple(plan({'load': 120, 'learn': 92, 'move': 8}, {'load': 6})) == (120.0, 1.83)\nassert tuple(plan({'a': 10, 'b': 30}, {'b': 3, 'a': 2})) == (15.0, 2.67)\nassert tuple(plan({'a': 5}, {})) == (5.0, 1.0)",
     ["`wishes.get(part, 1)` gives 1 if there's no wish.", "Gain: the old time divided by the new one."]),
    ("Write `accumulate(slopes, sizes)`: `slopes` contains for each portion the *mean* slope (a number), and `sizes` the number of examples in it. Return the mean slope over all the examples.",
     "def accumulate(slopes, sizes):\n    # TODO\n    pass\n\nprint(accumulate([1.0, 4.0], [3, 1]))",
     "def accumulate(slopes, sizes):\n    return sum(s * n for s, n in zip(slopes, sizes)) / sum(sizes)\n\nprint(accumulate([1.0, 4.0], [3, 1]))",
     "assert accumulate([1.0], [5]) is not None, 'nothing is returned yet'\nassert accumulate([1.0, 4.0], [3, 1]) == 1.75, 'the portions are not equally large'\nassert accumulate([2.0, 2.0, 2.0], [10, 20, 1]) == 2.0\nassert accumulate([0.0, 1.0], [1, 1]) == 0.5",
     ["Weight each portion with its number of examples."]),
    ("Write `store(x, digits, smallest, largest)`: a pretend number format. Round `x` to `digits` significant digits. If the absolute value is larger than `largest`, return `inf` with the right sign. If it's smaller than `smallest`, return `0.0`.",
     "from math import inf\n\ndef store(x, digits, smallest, largest):\n    # TODO\n    pass\n\nprint(store(3.14159, 3, 1e-7, 65504), store(70000, 3, 1e-7, 65504))",
     "from math import inf\n\ndef store(x, digits, smallest, largest):\n    if abs(x) > largest:\n        return inf if x > 0 else -inf\n    if abs(x) < smallest:\n        return 0.0\n    return float(f'{x:.{digits - 1}e}')\n\nprint(store(3.14159, 3, 1e-7, 65504), store(70000, 3, 1e-7, 65504))",
     "from math import inf\nassert store(3.14159, 3, 1e-7, 65504) is not None, 'nothing is returned yet'\nassert store(3.14159, 3, 1e-7, 65504) == 3.14 and store(1234.5, 2, 1e-7, 65504) == 1200.0\nassert store(70000, 3, 1e-7, 65504) == inf and store(-70000, 3, 1e-7, 65504) == -inf, 'the sign stays'\nassert store(2e-9, 3, 1e-7, 65504) == 0.0 and store(-2e-9, 3, 1e-7, 65504) == 0\nassert store(1.0001, 3, 1e-7, 65504) == 1.0, 'small steps are rounded away'",
     ["`f'{x:.2e}'` writes a number with 3 significant digits.", "Check the limits first."]),
    output_question("**In the notebook: Practice 1, *Without a single loop*.** Write `brighten`, `cut_out` and `shift` there (the button *Open in Colab* is in the Understand stage, the problem is under *Part 2*). When the tests pass, you see a boot that's been treated four times. Paste this output here.", P1, "Practice 1",
                    ["`factors[:, None, None]` makes (n, 1, 1) out of (n,).", "For the square: one yes/no list for the rows, and one for the columns. Then connect them with `&`."]),
    output_question("**In the notebook: Practice 2, *The slow training*.** Make it faster without changing the result. When the tests pass, it reports what you've saved. Paste this output here.", P2, "Practice 2",
                    ["`order.split(50)` gives you tensors with numbers, and `X[j]` fetches all of them at once.", "What's `right` needed for? And how often do you really need `.item()`?"]),
]), concepts([
    ("You calculate with `bfloat16`. Do you need a `GradScaler`?", ["Yes, always with 16 bits", "Only for image networks", "No, its range is as large as that of float32", "Only on the processor"], 2, "The protector is there so that small slopes don't become 0. In bfloat16, numbers of 10⁻³⁸ still exist."),
    ("The card is 100% busy, and there's still plenty of free memory. What won't make the training any faster?", ["Mixed precision", "Gradient checkpointing", "A faster card", "torch.compile"], 1, "Checkpointing saves memory, and costs time. Without a lack of memory, it only makes you slower."),
    ("Why should you keep the slow, clear version of a function?", ["As a test: the fast one has to give the same results", "Because it's nicer", "For older computers", "You shouldn't keep it"], 0, "Fast and wrong is worse than slow. Compare both on a few examples."),
]))

QUIZ = quiz([
    ("multi-select", "Practical", "What forces the processor to wait for the graphics card? Select all.", [0, 2, 3], "`detach()` only cuts the thread, and doesn't look at the value.", {"options": ["loss.item()", "loss.detach()", "print(loss)", "if loss > 5:"]}),
    ("numerical", "Numerical", "Loading takes 30 ms, and learning 60 ms. Learning becomes 3 times as fast. By which factor is a whole step faster? (1 decimal)", "1.8", r"$\frac{90}{50}$.", {"tolerance": 0.001}),
    ("true-false", "Theory", "Gradient accumulation makes the training faster.", 1, "False: the same amount is calculated. It saves memory, so that larger batches become possible.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", "A network with 800 million weights is used with bfloat16. How many GB do the weights need? (1 decimal)", "1.6", r"$0.8 \cdot 2$.", {"tolerance": 0.001}),
    ("mcq", "Practical", "With `torch.compile`, every 50th step takes several seconds. What's the most likely cause?", 1, "A new shape leads to a new translation, for example the small last batch of each epoch.", {"options": ["The card is getting too hot", "The last, smaller batch has a different shape", "The learning rate is too high", "The optimizer is tidying up"]}),
    ("numerical", "Numerical", "The factor of the GradScaler is 1,024, and the stored slope 2.56. How large is the true slope?", "0.0025", r"$\frac{2.56}{1024}$.", {"tolerance": 0.00001}),
    ("debugging", "Coding", "Since switching to float16, the network hardly learns any more. Which line is to blame?", 2, "The slopes are still multiplied by the factor. `scaler.unscale_(optimizer)` is missing in front of the clipping.", {"code": "with torch.autocast('cuda', dtype=torch.float16):\n    loss = F.cross_entropy(net(x), t)\nscaler.scale(loss).backward()\nclip_grad_norm_(net.parameters(), 1.0)\nscaler.step(optimizer)\nscaler.update()", "options": ["The loss inside autocast", "scaler.scale(loss).backward()", "The clipping", "scaler.update()"]}),
    ("interpretation", "Practical", "On one fixed batch, your network manages 4,000 photos per second, and in the real training, 600. What does this tell you?", 0, "The network itself is fast. In the real training, it's waiting for something, most probably for the data.", {"options": ["Loading and preparing the data is the bottleneck", "The network is too large", "The card is broken", "The batch is too large"]}),
    ("ordering", "Practical", "Bring this procedure into a sensible order.", [2, 0, 3, 1], "First measure, then work on the largest part, check, and then measure again.", {"items": ["Speed up the largest part", "Measure again, and look for the new largest part", "Measure how long each part takes", "Check that the result is still the same"]}),
    ("interview", "Practical", "An interviewer asks: *\"How would you make this training run twice as fast?\"* Write your answer, then tick the points you covered.",
     ["Profile first: data, transfer, forward/backward, optimizer, synchronisation", "Fix the input pipeline if the GPU is waiting", "Mixed precision (bfloat16; float16 with GradScaler)", "Larger batch with an adapted learning rate, torch.compile, fused optimizer, fewer .item() calls", "Check that quality stays the same, and compare time-to-accuracy, not only examples per second"], "Begin with a question: *what does the profile say?* Anyone who begins with a list of tricks is guessing.", {}),
])

APPLY, SOLUTION = output_apply(r"""
**Find the brake, and train with half-size numbers.** You write everything in the notebook. The tests are waiting there, too, and tell you what's still wrong. You don't need a graphics card.

When a milestone is right, your code is used for something real, and prints an **output**: the analysis of a slow training, the diary of your protector, and a training with slopes that would all be zero without you. Copy the three outputs, paste them into the editor here, and run the tests. (Spaces and line breaks don't matter.)

[Open the notebook in Colab](https://colab.research.google.com/github/yellowgram1543/VEXT/blob/master/notebooks/c3-6-faster-training.ipynb) (the milestones are under *Part 3: Apply*).

1. `Stopwatch`: where does the time go, and what would be the most that you can gain?
2. `Scaler`: your own protector against slopes that vanish in 16 bits.
3. `train_fast`: 16 bits, small portions, clipping and your protector, all in the right order.

Before you start: in which order do dividing by the factor, clipping and the step belong? Write it down, and give a reason.""", [A1, A2, A3], [
    ("The stopwatch", "Measure the parts, and calculate the best case. Output: an analysis."), ("The protector", "Your own GradScaler. Output: its diary."), ("Half-size slopes", "Autocast, portions, clipping, protector. Output: the comparison.")], allow={2: {0: (70, 88)}, 3: {0: (80, 90)}})
open(os.path.join(HERE, "solutions", SLUG + ".apply.py"), "w", encoding="utf-8").write("# The outputs that the notebook prints. The solutions of the milestones are in ../c3_6_faster.py\n" + SOLUTION)

write_chapter(MODULE, "pt-faster", SLUG, "Faster Training", [
    ("Amdahl's law", "If a part makes up the share p of the time, the whole can become at most 1 / (1 − p) times as fast through it.", r"\frac{1}{1 - p}"),
    ("vectorization", "Saying with one command what should happen to all the numbers, instead of using a loop."),
    ("mixed precision", "Matrix products with 16 bits, and weights and sensitive calculations with 32."),
    ("bfloat16", "A 16-bit format with the range of float32, but only about 2 exact digits."),
    ("loss scaling", "Multiplying the loss by a large factor so that small slopes don't become 0 in float16."),
    ("gradient accumulation", "Adding up the slopes of several small portions before one step."),
    ("gradient checkpointing", "Throwing intermediate results away, and calculating them again on the way back."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, APPLY)
