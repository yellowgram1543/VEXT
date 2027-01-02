"""
Generates C3.5 "GPU, Saving and Loading" and its notebook notebooks/c3-5-gpu-saving-loading.ipynb (in our own words).

Run from the repo root (needs torch, numpy and scikit-learn; loads Fashion-MNIST once; no graphics card needed):
    python3 scripts/content/pytorch-practice/c3_5_gpu.py
Check with scripts/content/verify_chapter.py (this doesn't need torch).
"""
import copy
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from chapter_kit import *  # noqa: E402,F403
from fashion import LOAD  # noqa: E402
from notebook_kit import Notebook, output_apply, output_question  # noqa: E402

import torch  # noqa: E402

MODULE, SLUG = "pytorch-practice", "05-gpu-saving-loading"
torch.set_num_threads(2)

nb = Notebook("c3-5-gpu-saving-loading", "C3.5 GPU, Saving and Loading", r"""
This notebook belongs to the VEXT chapter *GPU, Saving and Loading*. It has three parts:

1. **Lesson cells:** the programs from the page. Guess first, then run.
2. **Practice:** two problems with tests.
3. **Apply:** three milestones. At the end, your training survives a power failure.

**A graphics card for free:** in Colab, choose *Runtime → Change runtime type → T4 GPU*, and then run the first cell. Everything here also works without one.

We use real photos from an online shop (Fashion-MNIST by Zalando Research, MIT licence). Your changes are only kept if you choose *File → Save a copy in Drive*.
""", LOAD + """import io
import os


def make_net(width=128, drop=0.0, classes=10):
    return nn.Sequential(nn.Linear(784, width), nn.ReLU(), nn.Dropout(drop), nn.Linear(width, classes))


def accuracy(net, data):
    net.eval()
    with torch.no_grad():
        return (net(data[0]).argmax(1) == data[1]).float().mean().item()


def raw_photos(part, n):
    # the photos as they are in the file: whole numbers from 0 to 255. part: 'train' or 't10k'
    data = gzip.decompress((Path(tempfile.gettempdir()) / f'{part}-images-idx3-ubyte.gz').read_bytes())
    return torch.from_numpy(np.frombuffer(data, np.uint8, offset=16)[:n * 784].copy()).reshape(n, 784)


train, val, test = fashion()
folder = Path(tempfile.mkdtemp())
device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
print('PyTorch', torch.__version__.split('+')[0], '| your device:', device)""")

nb.text("## Part 1: The lesson")
C_DEVICE = nb.code("u-nb-device", "One program for every computer", """device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
torch.manual_seed(0)
net = make_net().to(device)                 # 1. the network, before you create the optimizer
optimizer = torch.optim.AdamW(net.parameters(), lr=0.001)
X, y = train
for j in torch.randperm(len(X)).split(64):
    x, t = X[j].to(device), y[j].to(device)                 # 2. each batch
    loss = F.cross_entropy(net(x), t)
    optimizer.zero_grad(); loss.backward(); optimizer.step()
net.eval()
with torch.no_grad():
    guess = net(val[0].to(device)).argmax(1).cpu()          # 3. results back to the ordinary memory
print('weights, batch and loss on the same device:', net[0].weight.device == x.device == loss.device)
print('the data themselves have stayed on the CPU:', X.device.type == 'cpu')
print(f'{(guess == val[1]).float().mean():.0%} right after one epoch')""", "Which three things have to be moved, and in which places of the loop?")
C_MIX = nb.code("u-nb-mix", "The most famous error message", """# 'meta' is a pretend device without any memory. With it, we can show the message on every computer
net, x = nn.Linear(4, 2, device='meta'), torch.randn(3, 4)
try:
    net(x)
except RuntimeError as e:
    print('error:', str(e).split('!')[0][:70])
t = torch.ones(3)
t.to('meta')                                # the result is thrown away!
print('tensor after t.to(...)     :', t.device)
t = t.to('meta')
print('tensor after t = t.to(...) :', t.device)
net = nn.Linear(2, 2)
net.to('meta')                              # a module, on the other hand, is moved itself
print('module after net.to(...)   :', net.weight.device)""", "`t.to(device)` and `net.to(device)`: for one of the two, you have to write `t = ...` in front of it. For which one?")
C_MEMORY = nb.code("u-nb-memory", "What takes up the memory?", """def megabytes(tensors):
    return sum(t.numel() * t.element_size() for t in tensors) / 1e6

net = nn.Sequential(*[part for _ in range(8) for part in (nn.Linear(1024, 1024), nn.ReLU())])
optimizer = torch.optim.AdamW(net.parameters())
kept = []
hooks = [m.register_forward_hook(lambda m, i, o: kept.append(o)) for m in net]
for batch in (32, 2048):
    kept.clear(); optimizer.zero_grad()
    net(torch.randn(batch, 1024)).sum().backward()
    optimizer.step()
    states = [v for s in optimizer.state.values() for v in s.values() if v.dim() > 0]
    print(f'batch {batch:>4}: weights {megabytes(net.parameters()):.0f} MB, slopes {megabytes(p.grad for p in net.parameters()):.0f} MB, '
          f'Adam {megabytes(states):.0f} MB, intermediate results {megabytes(kept):.0f} MB')
for h in hooks: h.remove()""", "Eight layers with 1,024 · 1,024 weights. Which of the four parts grows if the batch becomes 64 times as large?")
C_SAVE = nb.code("u-nb-save", "Save the weights, and load them again", """torch.manual_seed(0)
net = make_net()
path = folder / 'net.pt'
torch.save(net.state_dict(), path)          # a dictionary: name -> tensor
numbers = sum(p.numel() for p in net.parameters())
print(f'{numbers:,} numbers with 4 bytes: {numbers * 4 / 1e6:.2f} MB, file: {path.stat().st_size / 1e6:.2f} MB')

other = make_net()                          # build the same network again ...
print('the same before loading:', torch.equal(net[0].weight, other[0].weight))
other.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))      # ... and fill in the weights
print('the same after loading :', torch.equal(net[0].weight, other[0].weight))
x = val[0][:5]
print('same answers:', torch.equal(net.eval()(x), other.eval()(x)))""", "The file only contains the weights. What else do you need in order to use the network again?")
C_PICKLE = nb.code("u-nb-pickle", "A file that runs a program", """class Surprise:                             # looks like a harmless model file
    def __reduce__(self):
        return (print, ('   >>> this line was printed by the FILE, while it was being loaded',))

path = folder / 'model-from-the-internet.pt'
torch.save({'weights': Surprise()}, path)
print('weights_only=False:')
torch.load(path, weights_only=False)
print('weights_only=True:')
try:
    torch.load(path, weights_only=True)
except Exception as e:
    print('   refused:', type(e).__name__)""", "Can merely *loading* a model file start a program on your computer?")
C_RESUME = nb.code("u-nb-resume", "Interrupted, and continued", """def start():
    torch.manual_seed(0)
    net = make_net(64, drop=0.2)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=6 * 94)
    return net, optimizer, schedule

def epochs(net, optimizer, schedule, n):
    losses = []
    for _ in range(n):
        net.train()
        for j in torch.randperm(len(train[0])).split(64):
            loss = F.cross_entropy(net(train[0][j]), train[1][j])
            optimizer.zero_grad(); loss.backward(); optimizer.step(); schedule.step()
            losses.append(loss.item())
    return losses

parts = start()
epochs(*parts, 3)
torch.save({'net': parts[0].state_dict(), 'optimizer': parts[1].state_dict(), 'schedule': parts[2].state_dict(), 'dice': torch.get_rng_state()}, folder / 'half.pt')
through = epochs(*parts, 3)                 # without a break

def go_on(what):
    saved = torch.load(folder / 'half.pt', weights_only=True)
    fresh = dict(zip(('net', 'optimizer', 'schedule'), start()))
    for name in what: fresh[name].load_state_dict(saved[name]) if name != 'dice' else torch.set_rng_state(saved[name])
    return epochs(*fresh.values(), 3)

mean = lambda l: sum(l[:94]) / 94
print(f'without a break : loss of the next epoch {mean(through):.3f}')
for what in (['net', 'optimizer', 'schedule', 'dice'], ['net', 'optimizer', 'dice'], ['net']):
    l = go_on(what)
    print(f"{' + '.join(what):<32}: {mean(l):.3f} | exactly the same: {l == through}")""", "What do you have to save so that the training continues *exactly* as if nothing had happened?")
C_SEED = nb.code("u-nb-seed", "The same dice", """torch.manual_seed(7)
a = torch.randn(3)
state = torch.get_rng_state()               # where are the dice at the moment?
b = torch.randn(3)
torch.manual_seed(7)
print('the same seed, the same numbers:', torch.equal(a, torch.randn(3)))
torch.set_rng_state(state)
print('set the state back, and go on  :', torch.equal(b, torch.randn(3)))
own = torch.Generator().manual_seed(7)      # dice of its own, for one single purpose
torch.randn(1000)                           # somebody else rolls the dice ...
print('a generator of its own is not disturbed:', torch.equal(a, torch.randn(3, generator=own)))""", "Somewhere in the program, a single additional random number is drawn. What does that do to all the ones after it?")
C_TRANSFER = nb.code("u-nb-transfer", "The second shop", """mirror = lambda X: X.reshape(-1, 28, 28).flip(2).reshape(-1, 784)       # the second shop photographs everything the other way round
def learn(net, X, y, steps, rate):
    optimizer = torch.optim.AdamW(net.parameters(), lr=rate)
    for _ in range(steps):
        j = torch.randint(0, len(X), (64,))
        loss = F.cross_entropy(net(X[j]), y[j]); optimizer.zero_grad(); loss.backward(); optimizer.step()

torch.manual_seed(0)
first = make_net(256)
learn(first, *train, 800, 0.001)
torch.save(first.state_dict(), folder / 'first-shop.pt')
new_val = (mirror(val[0]), val[1])
print(f'first shop: {accuracy(first, val):.0%} | the same network in the second shop: {accuracy(first, new_val):.0%}')

few = torch.cat([torch.where(train[1] == k)[0][:10] for k in range(10)])        # only 10 photos per class from the second shop
for name in ('from scratch', 'built on the first shop'):
    got = []
    for seed in range(3):
        torch.manual_seed(seed)
        net = make_net(256)
        if name != 'from scratch': net.load_state_dict(torch.load(folder / 'first-shop.pt', weights_only=True))
        learn(net, mirror(train[0][few]), train[1][few], 200, 0.0005)
        got.append(accuracy(net, new_val))
    print(f'{name:<23}: {sum(got) / 3:.0%}')

four = make_net(256, classes=4)             # and if the new task has other classes? Then the last layer doesn't fit
weights = {k: v for k, v in torch.load(folder / 'first-shop.pt', weights_only=True).items() if not k.startswith('3.')}
print('not loaded:', four.load_state_dict(weights, strict=False).missing_keys)""", "A second shop photographs its things mirrored, and only 100 photos have been labelled. Start from scratch, or build on the network of the first shop?")
C_ATOMIC = nb.code("u-nb-atomic", "The power failure while saving", """good, path = {'step': 100}, folder / 'last.pt'
torch.save(good, path)

def cut(path):                              # the electricity goes off in the middle of writing
    path.write_bytes(path.read_bytes()[:200])

careless = folder / 'careless.pt'
torch.save({'step': 200}, careless); cut(careless)          # written directly over the only file
try:
    torch.load(careless, weights_only=True)
except Exception as e:
    print('careless: the only file is broken:', type(e).__name__)

draft = path.with_suffix('.tmp')
torch.save({'step': 200}, draft); cut(draft)                # first under another name
print('careful : the old state is still there, step', torch.load(path, weights_only=True)['step'])
torch.save({'step': 200}, draft)
os.replace(draft, path)                     # renaming happens all at once, or not at all
print('and once it has worked: step', torch.load(path, weights_only=True)['step'])""", "The computer is switched off while the file is being written. What's left of the old file, if you were overwriting it?")
C_WORK = nb.code("r-nb-work", "The way you'd do it at work: one file that contains everything", """# --- on your computer: after the training
torch.manual_seed(0)
settings = {'width': 64, 'drop': 0.2, 'classes': 10}
net = make_net(**settings)
optimizer = torch.optim.AdamW(net.parameters(), lr=0.002)
for _ in range(6):
    for j in torch.randperm(len(train[0])).split(64):
        loss = F.cross_entropy(net(train[0][j]), train[1][j]); optimizer.zero_grad(); loss.backward(); optimizer.step()
photos = raw_photos('train', 6000).float()                    # with which numbers were the photos prepared?
mean, std = photos.mean().item(), photos.std().item()
torch.save({'format': 1, 'settings': settings, 'weights': net.half().state_dict(), 'mean': mean, 'std': std, 'names': NAMES,
            'note': 'trained on 6,000 photos, 28 x 28, white on black', 'accuracy': round(accuracy(net.float(), val), 2)}, folder / 'shop.pt')

# --- months later, on another computer: nobody remembers anything
class Reader:
    def __init__(self, path):
        d = torch.load(path, map_location='cpu', weights_only=True)
        assert d['format'] == 1, f"unknown format {d['format']}"
        self.net = make_net(**d['settings'])
        self.net.load_state_dict(d['weights'])
        self.net.float().eval()
        self.d = d

    @torch.no_grad()
    def __call__(self, photo):              # the raw photo, with numbers from 0 to 255
        p = self.net((photo.float().reshape(1, -1) - self.d['mean']) / self.d['std']).softmax(1)[0]
        return self.d['names'][p.argmax()]

reader = Reader(folder / 'shop.pt')
print('note:', reader.d['note'], '| settings:', reader.d['settings'])
raw = raw_photos('t10k', 5)
print('answers:', [reader(raw[i]) for i in range(5)])
print('truth  :', [NAMES[k] for k in test[1][:5]])
print('file size with 2 bytes per number:', round((folder / 'shop.pt').stat().st_size / 1e3, -1), 'KB')""", "A model file that still works in half a year, on somebody else's computer. What has to be in it, apart from the weights?")
C_KEEP = nb.code("r-nb-keep", "The best, the last, and not a thousand", """class Shelf:
    def __init__(self, folder, keep):
        self.folder, self.keep, self.best = Path(folder), keep, math.inf
        self.folder.mkdir(exist_ok=True)

    def put(self, step, state, value):
        self._write(self.folder / f'step_{step:06d}.pt', state)
        if value < self.best:
            self.best = value
            self._write(self.folder / 'best.pt', state)
        for old in sorted(self.folder.glob('step_*.pt'))[:-self.keep]:
            old.unlink()                    # only the newest ones stay

    def _write(self, path, state):
        draft = path.with_suffix('.tmp')
        torch.save(state, draft)
        os.replace(draft, path)

shelf = Shelf(folder / 'shelf', keep=2)
for step, value in ((100, 0.9), (200, 0.6), (300, 0.5), (400, 0.7), (1000, 0.65)):
    shelf.put(step, {'step': step}, value)
print(sorted(p.name for p in (folder / 'shelf').iterdir()))
print('best.pt is from step', torch.load(folder / 'shelf' / 'best.pt', weights_only=True)['step'])
print('without zeros in front, the sorting would be wrong:', sorted(['step_400', 'step_1000']))""", "A training saves every 100 steps. Which files do you really need at the end?")

# ---------------------------------------------------------------------------
# Practice and Apply in the notebook
# ---------------------------------------------------------------------------
nb.text("## Part 2: Practice\n\nWrite your solution, run the cell, and then run the check cell under it. When the tests pass, it prints an output. Paste it on the page, in the *Practice* stage.")
P1 = nb.problem("Practice 1: Move everything", """
A batch is rarely just one tensor. Write `to_device(thing, device)`, which moves *everything* inside:

- a tensor: moved,
- a dictionary, a list or a tuple: a new one of the same kind, and everything inside it is moved as well, as deep as you like,
- anything else (a text, a number, `None`): stays as it is.

The original must not be changed.
""", """def to_device(thing, device):
    # TODO
    pass""", """def to_device(thing, device):
    if isinstance(thing, torch.Tensor):
        return thing.to(device)
    if isinstance(thing, dict):
        return {k: to_device(v, device) for k, v in thing.items()}
    if isinstance(thing, (list, tuple)):
        return type(thing)(to_device(v, device) for v in thing)
    return thing""", '''def check():
    a = torch.ones(2)
    assert to_device(a, "meta") is not None, "to_device returns nothing yet"
    assert to_device(a, "meta").device.type == "meta" and a.device.type == "cpu", "return a new tensor, and leave the old one where it is"
    thing = {"photo": a, "labels": [a, (a, "shirt")], "name": "order 17", "count": 3, "extra": None}
    out = to_device(thing, "meta")
    assert out is not thing and type(out) is dict and out["photo"].device.type == "meta", "the tensors in a dictionary haven't been moved"
    assert type(out["labels"]) is list and type(out["labels"][1]) is tuple, "a list stays a list, and a tuple stays a tuple"
    assert out["labels"][1][0].device.type == "meta", "look inside more deeply: a tuple in a list in a dictionary"
    assert out["name"] == "order 17" and out["count"] == 3 and out["extra"] is None and out["labels"][1][1] == "shirt", "everything else stays as it is"
    assert thing["labels"][1][0].device.type == "cpu", "the original has been changed"
    # And now for real: an order from the shop goes on a journey
    order = {"photos": train[0][:3], "what": [NAMES[k] for k in train[1][:3]], "sizes": {"label": train[1][:3], "checked": (True, None)}}
    def describe(t, before=""):
        lines = []
        for k, v in t.items():
            lines += describe(v, before + k + ".") if isinstance(v, dict) else [f"{before}{k}: " + (f"{tuple(v.shape)} on {v.device}" if isinstance(v, torch.Tensor) else str(v))]
        return lines
    return "\\n".join(describe(to_device(order, "meta")))''')
P2 = nb.problem("Practice 2: The checkpoint that forgets", """
`save` and `load` should make it possible to continue a training **exactly** where it was interrupted. They don't. We're not telling you how much is missing. Repair both. The names and arguments have to stay.

The training has a network with dropout, AdamW, a timetable, and mixes its data with PyTorch's ordinary dice. `load` returns the number of the epoch, and must leave the network in training mode. It must also work if the file was written on a graphics card, and it must never run a program from the file.
""", """def save(path, net, optimizer, schedule, epoch):
    torch.save({"net": net.state_dict(), "epoch": epoch}, path)


def load(path, net, optimizer, schedule):
    data = torch.load(path, weights_only=False)
    net.load_state_dict(data["net"])
    net.eval()
    return data["epoch"]""", """def save(path, net, optimizer, schedule, epoch):
    torch.save({"net": net.state_dict(), "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
                "dice": torch.get_rng_state(), "epoch": epoch}, path)


def load(path, net, optimizer, schedule):
    data = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict(data["net"])
    optimizer.load_state_dict(data["optimizer"])
    schedule.load_state_dict(data["schedule"])
    torch.set_rng_state(data["dice"])
    net.train()
    return data["epoch"]""", '''def check():
    def start(seed):
        torch.manual_seed(seed)
        net = make_net(32, 0.3)
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)
        return net, optimizer, torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60)
    def go(net, optimizer, schedule, n):
        out = []
        for j in [b for _ in range(n) for b in torch.randperm(640).split(64)]:
            loss = F.cross_entropy(net(train[0][j]), train[1][j])
            optimizer.zero_grad(); loss.backward(); optimizer.step(); schedule.step()
            out.append(loss.item())
        return out
    path, real = folder / "practice.pt", torch.load
    a = start(0)
    go(*a, 3)
    save(path, *a, 3)
    plan, moments = a[2].get_last_lr()[0], [s["exp_avg"].clone() for s in a[1].state.values()]
    first = go(*a, 3)
    b, asked = start(99), {}
    def watched(*args, **settings):
        asked.update(settings)
        return real(*args, **settings)
    torch.load = watched
    try:
        epoch = load(path, *b)
    finally:
        torch.load = real
    assert epoch == 3, "load should return the number of the epoch"
    assert asked.get("weights_only") is not False, "weights_only=False: the file could run a program"
    assert "map_location" in asked, "a file from a graphics card can't be opened on a computer without one. What tells torch.load where the tensors should go?"
    assert b[0].training, "after loading, the training goes on. So the network has to be in training mode"
    assert b[1].state, "the optimizer has forgotten its averages"
    assert all(torch.equal(m, s["exp_avg"]) for m, s in zip(moments, b[1].state.values())), "the averages of the optimizer aren't the ones that were saved"
    assert abs(b[2].get_last_lr()[0] - plan) < 1e-12, "the timetable starts again from the beginning"
    second = go(*b, 3)
    assert first == second, "nearly! But the losses are still a little different. Who rolls the dice for the order and for dropout?"
    # And now for real
    return f"{len(first)} steps after the break: all the losses are identical\\nthe file contains: " + ", ".join(sorted(real(path, weights_only=True)))''')

nb.text("## Part 3: Apply\n\nYou build a training that can be interrupted at any time. Paste the three outputs on the page, in the *Apply* stage.")
A1 = nb.problem("Milestone 1: Does it fit?", """
Before you rent an expensive graphics card, calculate. Write `memory(net, example, batch, optimizer="adam")`, where `example` is a *single* example without a batch dimension. Return a dictionary with whole numbers of **bytes**:

- `weights`: all the parameters and buffers (`numel() * element_size()`),
- `slopes`: as much as the parameters that learn (`requires_grad`),
- `states`: with `"adam"` twice as much as the slopes, with `"momentum"` once, with `"sgd"` 0,
- `results`: the outputs of all the layers *without children* in one forward pass with the whole batch. Calculate this from a pass with a **single** example (in examination mode, without slopes), times `batch`. Afterwards, remove the hooks, and give the network back in the same mode,
- `total`: the sum.
""", """def memory(net, example, batch, optimizer="adam"):
    # TODO
    pass""", """def memory(net, example, batch, optimizer="adam"):
    size = lambda t: t.numel() * t.element_size()
    sizes = []
    hooks = [m.register_forward_hook(lambda m, i, o: sizes.append(size(o))) for m in net.modules() if not list(m.children())]
    before = net.training
    net.eval()
    with torch.no_grad():
        net(example[None])
    net.train(before)
    for h in hooks:
        h.remove()
    out = {"weights": sum(map(size, net.parameters())) + sum(map(size, net.buffers())),
           "slopes": sum(size(p) for p in net.parameters() if p.requires_grad)}
    out["states"] = {"adam": 2, "momentum": 1, "sgd": 0}[optimizer] * out["slopes"]
    out["results"] = sum(sizes) * batch
    return out | {"total": sum(out.values())}""", '''def check():
    net = nn.Sequential(nn.Linear(10, 20), nn.Sequential(nn.ReLU(), nn.BatchNorm1d(20)), nn.Linear(20, 5))
    net.train()
    m = memory(net, torch.randn(10), 100)
    assert m is not None, "memory returns nothing yet"
    assert m["weights"] == (200 + 20 + 40 + 100 + 5) * 4 + 40 * 4 + 8, f"weights: {m['weights']} bytes. Parameters AND buffers, each with its own element_size()"
    assert m["slopes"] == 365 * 4 and m["states"] == 2 * 365 * 4, "slopes: 4 bytes for each parameter that learns. Adam: twice as much"
    assert m["results"] != (20 + 20 + 20 + 20 + 5) * 4 * 100, "only layers without children: otherwise some results are counted twice"
    assert m["results"] == (20 + 20 + 20 + 5) * 4 * 100, f"results: {m['results']} bytes. The output of each layer, times the batch"
    assert m["total"] == m["weights"] + m["slopes"] + m["states"] + m["results"]
    assert net.training and not any(len(l._forward_hooks) for l in net.modules()), "tidy up: remove the hooks, and give back the mode"
    for p in net[0].parameters():
        p.requires_grad_(False)
    f = memory(net, torch.randn(10), 1, "sgd")
    assert f["slopes"] == 145 * 4 and f["states"] == 0, "frozen layers need no slopes"
    # And now for real: how large may the batch be on a card with 16 GB?
    block = [nn.Linear(2048, 8192), nn.GELU(), nn.Linear(8192, 2048), nn.LayerNorm(2048)]
    big = nn.Sequential(*[l for _ in range(12) for l in copy.deepcopy(block)])
    one = memory(big, torch.randn(2048), 1)
    fixed = one["total"] - one["results"]
    fits = (16 * 10 ** 9 - fixed) // one["results"]
    return f"{sum(p.numel() for p in big.parameters()) / 1e6:.0f} million weights\\nneeded without any data: {fixed / 1e9:.1f} GB\\nper example: {one['results'] / 1e6:.2f} MB\\nlargest batch on a card with 16 GB: about {round(fits, -2)}"''')
A2 = nb.problem("Milestone 2: The safe", """
Write the class `Safe(folder, keep)`:

- `put(step, state)`: saves `state` as `step_000120.pt` (six digits). First under a different name that ends in `.tmp`, and then renamed with `os.replace`. Afterwards, only the `keep` newest files stay. The folder is created if it doesn't exist.
- `latest()`: returns a pair `(step, state)` with the newest state that can be **opened**. If a file is broken, it takes the one before it. If there's none, it returns `(None, None)`. Load with `weights_only=True` and `map_location="cpu"`.
""", """class Safe:
    def __init__(self, folder, keep):
        # TODO
        pass

    def put(self, step, state):
        # TODO
        pass

    def latest(self):
        # TODO
        pass""", """class Safe:
    def __init__(self, folder, keep):
        self.folder, self.keep = Path(folder), keep
        self.folder.mkdir(parents=True, exist_ok=True)

    def files(self):
        return sorted(self.folder.glob("step_*.pt"))

    def put(self, step, state):
        path = self.folder / f"step_{step:06d}.pt"
        draft = path.with_suffix(".tmp")
        torch.save(state, draft)
        os.replace(draft, path)
        for old in self.files()[:-self.keep]:
            old.unlink()

    def latest(self):
        for path in reversed(self.files()):
            try:
                return int(path.stem.split("_")[1]), torch.load(path, map_location="cpu", weights_only=True)
            except Exception:
                print(path.name, "is broken, so I'm taking the one before it")
        return None, None""", '''def check():
    place = Path(tempfile.mkdtemp()) / "new" / "safe"
    safe = Safe(place, 2)
    assert safe.latest() is not None, "latest returns nothing yet"
    assert tuple(safe.latest()) == (None, None), "an empty safe: (None, None)"
    written, real, renamed = [], torch.save, []
    def watched(state, path, *a, **k):
        written.append(str(path))
        return real(state, path, *a, **k)
    old = os.replace
    def rename(a, b):
        renamed.append((str(a), str(b)))
        return old(a, b)
    torch.save, os.replace = watched, rename
    try:
        for step in (5, 90, 1000):
            safe.put(step, {"step": step, "w": torch.full((3,), float(step))})
    finally:
        torch.save, os.replace = real, old
    assert written, "put saves nothing yet"
    assert all(p.endswith(".tmp") for p in written) and len(renamed) == 3, "first write a file that ends in .tmp, and then rename it with os.replace"
    names = sorted(p.name for p in place.iterdir())
    assert names == ["step_000090.pt", "step_001000.pt"], f"only the two newest should stay, and here are {names}"
    step, state = safe.latest()
    assert step == 1000 and state["w"].tolist() == [1000.0] * 3
    (place / "step_001000.pt").write_bytes((place / "step_001000.pt").read_bytes()[:150])
    (place / "step_002000.tmp").write_bytes(b"half finished")
    step, state = safe.latest()
    assert step == 90, "the newest file is broken, so the one before it should be taken"
    assert Safe(place, 2).latest()[0] == 90, "a new Safe on the same folder has to find the old files"
    # And now for real: a diary of an unlucky week
    place = Path(tempfile.mkdtemp()) / "week"
    lines, safe = [], Safe(place, 3)
    for day, accident in (("monday", ""), ("tuesday", ""), ("wednesday", "power failure while saving"), ("thursday", "disk error")):
        done = (safe.latest()[0] or 0) + 100
        if accident != "power failure while saving":
            safe.put(done, {"day": day})
        else:
            (place / f"step_{done:06d}.tmp").write_bytes(b"half")
        if accident == "disk error":
            (place / f"step_{done:06d}.pt").write_bytes(b"?")
        lines.append(f"{day}: {accident or 'all quiet'}, saved up to step {safe.latest()[0]}")
    return "\\n".join(lines)''')
A3 = nb.problem("Milestone 3: The training that survives everything", """
Write `train_safely(folder, epochs, crash=None)`. It trains on `train`, can be interrupted at any time, and when it's called again, it goes on by itself.

- **Start:** `torch.manual_seed(0)`, then `net = make_net(128, 0.2)`, AdamW with `lr=0.002`, and `CosineAnnealingLR(optimizer, T_max=epochs * 94)`.
- Then look into `Safe(folder, 2)`. Is there a saved state? Then take over everything from it, and go on after this epoch.
- **Each epoch:** training mode, batches of 64 with `torch.randperm(len(train[0]))`, and `schedule.step()` after each step. At the end of the epoch, `put` the complete state, with the number of finished epochs as the step.
- **crash:** if `crash` is a number, raise `RuntimeError("power failure")` in the middle of the epoch with this number (counted from 1): after 40 batches.
- Return `(net, history)`. `history` is a list with the mean loss of *each* epoch, including those before a crash. So it also belongs in the saved state.
""", """def train_safely(folder, epochs, crash=None):
    # TODO
    pass""", """def train_safely(folder, epochs, crash=None):
    torch.manual_seed(0)
    net = make_net(128, 0.2)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * 94)
    safe, history = Safe(folder, 2), []
    done, state = safe.latest()
    if state is not None:
        net.load_state_dict(state["net"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        torch.set_rng_state(state["dice"])
        history = state["history"]
    X, y = train
    for epoch in range((done or 0) + 1, epochs + 1):
        net.train()
        total = 0.0
        for i, j in enumerate(torch.randperm(len(X)).split(64)):
            if epoch == crash and i == 40:
                raise RuntimeError("power failure")
            loss = F.cross_entropy(net(X[j]), y[j])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item() * len(j)
        history.append(total / len(X))
        safe.put(epoch, {"net": net.state_dict(), "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
                         "dice": torch.get_rng_state(), "history": history})
    return net, history""", '''def check():
    fresh = lambda: Path(tempfile.mkdtemp())
    out = train_safely(fresh(), 6)
    assert out is not None, "train_safely returns nothing yet"
    calm, wanted = out
    assert len(wanted) == 6 and wanted[-1] < wanted[0], "one mean loss per epoch, and it should fall"
    place, accidents = fresh(), 0
    for crash in (2, 5, None):
        try:
            net, history = train_safely(place, 6, crash)
        except RuntimeError as e:
            assert "power failure" in str(e), e
            accidents += 1
            torch.manual_seed(1234)
            torch.randn(7)
    assert accidents == 2, "crash=2 should stop in the middle of epoch 2, and crash=5 in the middle of epoch 5"
    assert len(history) == 6, f"the history should contain all 6 epochs, including those before the crash, and it has {len(history)}"
    wrong = [i + 1 for i, (a, b) in enumerate(zip(wanted, history)) if a != b]
    assert not wrong, f"epoch {wrong[0]} runs differently from the training without a power failure. What's missing in the saved state? If it's only a tiny difference, think of the dice"
    assert all(torch.equal(a, b) for a, b in zip(calm.state_dict().values(), net.state_dict().values())), "the weights at the end aren't the same"
    again, same = train_safely(place, 6)
    assert same == history, "if everything is finished, calling it again shouldn't change anything"
    # And now for real
    return f"two power failures, 6 epochs, and not a single number is different\\nloss of the last epoch: {history[-1]:.2f}\\nright on validation photos: {accuracy(net, val):.0%}"''')
nb.text("## Finished?\n\nPaste the three outputs on the page. If you like, go on: mount your Google Drive (`from google.colab import drive; drive.mount('/content/drive')`), and let your `Safe` write there. Then close the browser in the middle of a training, and continue it tomorrow.")
nb.save()

# ---------------------------------------------------------------------------
# The table on the page: when does a finished network help, and when doesn't it?
# ---------------------------------------------------------------------------
F, nn, make_net, fashion = (nb.names[k] for k in ("F", "nn", "make_net", "fashion"))
(Xa, ya), (Xv, yv), _ = fashion(20000, 4000)
SHOPS = {"Shop 2: mirrored": 0, "Shop 3: mirrored, shifted and blurry with noise": 1}


def photos(X, shop, seed):
    P = X.reshape(-1, 28, 28).flip(2)
    if shop:
        P = torch.roll(P, 3, 1) + 0.7 * torch.randn(P.shape, generator=torch.Generator().manual_seed(seed))
    return P.reshape(-1, 784)


def learn(net, X, y, steps, rate):
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=rate)
    for _ in range(steps):
        j = torch.randint(0, len(X), (64,))
        opt.zero_grad()
        F.cross_entropy(net(X[j]), y[j]).backward()
        opt.step()


right = lambda net, X: (net(X).argmax(1) == yv).float().mean().item()
torch.manual_seed(0)
base = make_net(256)
learn(base, Xa[:17000], ya[:17000], 2000, 0.001)
TRANSFER = []
for name, shop in SHOPS.items():
    Xn, yn, Xnv = photos(Xa[17000:], shop, 2), ya[17000:], photos(Xv, shop, 1)
    print(name, "without learning anything new:", round(right(base, Xnv), 3))
    for n in (3, 10, 50, 200):
        row = []
        for start in ("scratch", "frozen", "free"):
            got = []
            for seed in range(3):
                torch.manual_seed(seed)
                net = make_net(256)
                if start != "scratch":
                    net.load_state_dict(base.state_dict())
                net[0].requires_grad_(start != "frozen")
                few = torch.cat([torch.where(yn == k)[0][torch.randperm(200)[:n]] for k in range(10)])
                learn(net, Xn[few], yn[few], 200, 0.0005 if start == "free" else 0.001)
                got.append(right(net, Xnv))
            row.append(f"{100 * sum(got) / 3:.0f}%")
        TRANSFER.append([name, str(n), *row])
print("transfer", *TRANSFER, sep="\n")
assert 784 * 128 + 128 + 1290 == 101770 and 8 * (1024 * 1024 + 1024) * 4 == 33587200 and near(16e9 / (7e9 * 2), 1.14, 0.01)
assert 2048 * 16 * 1024 * 4 == 134217728 and 32 * 16 * 1024 * 4 == 2097152

TRACE = """weights = 7000000000
adam = 3
bytes_each = 4
gb = weights * bytes_each / 1000000000
slopes = gb
states = gb * 2
training = gb + slopes + states
half = weights * 2 / 1000000000
quarter = weights * 0.5 / 1000000000"""

CODE_DICE = """import random
def training(steps, saved=None, crash=None):
    '''A tiny 'training': a number that is moved by momentum and dice.'''
    w, v, done = 10.0, 0.0, 0
    random.seed(0)
    if saved:
        w, v, done = saved['w'], saved.get('v', 0.0), saved['done']
        if 'dice' in saved: random.setstate(saved['dice'])
    for step in range(done, steps):
        if step == crash:
            return {'w': w, 'v': v, 'done': step, 'dice': random.getstate()}
        v = 0.9 * v + 0.2 * w + random.gauss(0, 1)
        w -= 0.1 * v
    return w

wanted = training(50)
state = training(50, crash=20)
print(f'without a break          : {wanted:.6f}')
print(f'everything saved         : {training(50, state):.6f}')
for forgotten in ('v', 'dice'):
    part = {k: x for k, x in state.items() if k != forgotten}
    print(f'forgotten: {forgotten:<14}: {training(50, part):.6f}')"""

UNDERSTAND = [
    story("The Power Cut", r"""
It's Friday, nine in the evening. There are two hundred sweets on the tray, and the last batch is in the pan. Then the light goes out.

It comes back after an hour. Meena stands in front of the stove, and the helper asks: "Where were we?"

Nobody knows. Had the sugar already been added? For how long had it been boiling? They taste, and guess. At midnight, they throw everything away, and start from the beginning.

On Saturday, a slate hangs next to the stove. After each step, Meena makes a mark on it: *milk reduced. Sugar in. Flame: small. Stirred until: thick.*

"The list of ingredients wouldn't have been enough," says the niece.

"The ingredients were still in the pan. We had *them*." Meena puts the chalk away. "What we'd lost was everything that wasn't in the pan."

A week later, the light goes out again. When it comes back, she looks at the slate, lights the small flame, and goes on stirring. Nobody tastes the difference. """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
Until now, your trainings took seconds, and everything was lost when you closed the window. Real trainings take hours or weeks. They run on a **graphics card**, which may belong to somebody else. In Colab, the connection can break off at any time. And at the end, somebody else wants to *use* your network. Six parts:

1. **Two places:** the processor and the graphics card.
2. **Does it fit?** What takes up the memory.
3. **Saving the weights,** and why some files are dangerous.
4. **Continuing exactly** where you stopped.
5. **Building on something finished.**
6. **Handing it over:** one file that still works in a year.

You need C3.2 (`state_dict`), C3.4 (the loop) and C2.3 (the averages of Adam). Everything also runs without a graphics card. A good place for a break is after part 3."""),
    callout("u-gpu", "definition", "Part 1: Two places", r"""
A computer with a graphics card has **two separate memories**. The processor (CPU) calculates in one of them, and the graphics card (**[[GPU]]**) in the other.

- The CPU has a few fast, clever cores.
- The GPU has thousands of simple ones that all do the same thing at the same time. For large matrices, this is exactly right: often 10 to 100 times faster. For small ones, it's *slower*, because each order to the card takes time.

Every tensor lives in one of the two, its **[[device]]**: `'cpu'`, `'cuda'` (NVIDIA), or `'mps'` (Apple). **Only tensors in the same memory can be calculated with each other.**

So three things have to be moved: the network (once), each batch (in the loop), and the results back (if you want to print or save them). The whole data set stays in the ordinary memory. Only the current batch travels."""),
    C_DEVICE,
    worked("u-we-order", "In which order?", [
        ("First the network", "`net = make_net().to(device)`."),
        ("Then the optimizer", "It holds on to the weights that it's given. If you exchange them afterwards, it goes on changing the old ones."),
        ("In the loop: each batch", "`x, t = x.to(device), t.to(device)`. Both of them! If you forget `t`, the error only comes in the loss."),
        ("Tensors that you create yourself", "`torch.arange(n)` lies on the CPU. Inside a network, write `torch.arange(n, device=x.device)`. Then it's always in the right place."),
        ("Fixed numbers of a network", "As a *buffer* (C3.2). Then they move along with `net.to(device)`."),
        ("Back again", "`loss.item()` and `out.cpu()`. With each one, the program waits until the card has finished. So do it rarely (C3.6).")],
        "Write `device` once, at the very top, and nowhere else the word 'cuda'. Then the same program runs on every computer."),
    C_MIX,
    callout("u-wait", "note", "The card works on its own", r"""
The program doesn't calculate on the card. It only writes *orders* on a list: *multiply these two*. And immediately goes on to the next line. The card works off the list.

This has two consequences:

- **Measuring time is a trap.** `time.time()` before and after a line only measures how long it takes to write the order. Call `torch.cuda.synchronize()` before each measurement.
- **Error messages come too late,** and point to the wrong line. If you see *device-side assert triggered*, run the same program on the CPU. There, the message is clear: usually, a label is larger than the number of classes."""),
    callout("u-memory", "key-idea", "Part 2: Does it fit?", r"""
In training, four things lie in the memory of the card:

1. **The weights:** 4 bytes per number.
2. **The slopes:** the same again.
3. **The averages of the optimizer:** with Adam, twice as much again.
4. **The intermediate results** of the forward pass, because `backward` needs them.

The first three are fixed: *16 bytes per weight* with Adam and ordinary 32-bit numbers. (That's an estimate: PyTorch and the card need a little room of their own, too.) The fourth one grows with the **batch**, with the depth, and with the size of the pictures.

When *using* the network, slopes and averages aren't needed at all, and each intermediate result can be thrown away as soon as the next layer has used it. What remains are the weights and the largest few results. (With a huge batch, that can still be too much.)

**How full is the card?** `torch.cuda.max_memory_allocated()` tells you the highest use so far. `memory_reserved()` is larger: PyTorch keeps freed memory for the next time. That's why `nvidia-smi` shows more than you'd expect. `empty_cache()` only gives back this unused part, and no tensor that you're still holding on to. That's why you can *use* networks on your laptop that you could never train there."""),
    C_MEMORY,
    worked("u-we-memory", "Read the numbers", [
        ("The weights", r"8 layers with $1024 \cdot 1024 + 1024$ numbers, 4 bytes each: $33.6$ MB."),
        ("Weights + slopes + Adam", r"$4 \cdot 33.6 = 134$ MB, no matter how large the batch is."),
        ("Intermediate results, batch 32", r"16 outputs (8 layers, 8 ReLUs) with $32 \cdot 1024$ numbers: $2.1$ MB."),
        ("Batch 2,048", r"64 times as much: $134$ MB. Now they make up half."),
        ("With pictures", r"An image network has few weights, but huge intermediate results: each layer keeps a whole stack of pictures. There, nearly everything is caused by the batch."),
        ("*CUDA out of memory*: what now?", r"Smaller batch first. Then accumulate slopes (C2.10), use half precision (C3.6), or calculate intermediate results twice instead of keeping them (C2.10).")],
        "If the memory is full in the FIRST step, the batch is too large. If it's only full after an hour, somebody is holding on to losses (C3.4)."),
    quick("u-qc-memory", "A network has 50 million weights with 4 bytes each, and is trained with Adam. How many MB are needed for weights, slopes and averages together?", "800", r"$50 \cdot 4 \cdot 4$: the weights, the slopes, and two averages."),
    worked("u-we-llm", "Can you train a language model on a card with 16 GB?", [
        ("A model with 7 billion weights", r"$7 \cdot 10^9 \cdot 4$ bytes $= 28$ GB. Not even the weights fit."),
        ("With 2 bytes per number", r"$14$ GB. Now it fits, but only for *using* it. And it's tight."),
        ("With half a byte (4 bits)", r"$3.5$ GB. That's how such models run on laptops."),
        ("Training with Adam", r"$4 \cdot 28 = 112$ GB, plus the intermediate results."),
        ("So how do people do it?", r"They only train small additional matrices, less than 1% of the weights. Then there are hardly any slopes and averages (LoRA, E2.2)."),
        ("Or", r"They share the weights among many cards.")],
        "Number of weights times 16 bytes: you should be able to do this calculation in your head before every training."),
    worked("u-we-wait", "Is a graphics card worth it?", [
        ("Given", r"A batch of 64 photos with $784$ numbers each: $64 \cdot 784 \cdot 4$ bytes $= 0.2$ MB."),
        ("The way to the card", r"The connection moves about 10 GB per second. So $0.02$ ms. Plus a fixed time for each order, perhaps $0.01$ ms. And a step consists of about 100 orders: $1$ ms."),
        ("Our small network", r"$64 \cdot 100{,}000$ multiplications, three times (there, back, step): about 20 million. A processor does that in less than $1$ ms. So the card is *no* faster here!"),
        ("A large one", r"50 million weights: $64 \cdot 50$ million $\cdot 3 \approx 10$ billion. The processor needs about $100$ ms, and the card about $2$ ms. Now it's 50 times as fast."),
        ("The rule", r"The card needs *large* portions. If you have a small network, make the batch larger, or stay on the processor.")],
        "These are rough numbers, and every computer is different. So measure: 100 steps here, 100 steps there."),
    callout("u-save", "definition", "Part 3: Saving the weights", r"""
```
torch.save(net.state_dict(), "net.pt")
net.load_state_dict(torch.load("net.pt", map_location="cpu", weights_only=True))
```

Save the `state_dict` (names and numbers), and **not the whole network** with `torch.save(net, ...)`. The whole network is saved together with the *place of your program*. If you rename a file or a class, it can't be opened any more.

**`map_location="cpu"`**: a file from a graphics card remembers where its tensors were. Without this, loading fails on a computer without a card.

**`weights_only=True`**: see below. Since PyTorch 2.6, it's the default. Write it anyway."""),
    C_SAVE,
    C_PICKLE,
    worked("u-we-pickle", "Why can a file start a program?", [
        ("How Python saves", "The old format (*pickle*) doesn't only contain data, but instructions on how to rebuild an object: *call this function with these arguments.*"),
        ("The problem", "*Any* function. Ours only printed a line. Another one could read your passwords."),
        ("When does it happen?", "While loading. You don't even have to use the network."),
        ("`weights_only=True`", "Only allows tensors, numbers, texts, lists and dictionaries. Anything else is refused."),
        ("Even better for handing over", "The format `safetensors`: it only contains numbers and names, and no instructions at all. On Hugging Face, it's the usual format today."),
        ("The rule", "Treat a `.pt` or `.pkl` file from a stranger like a program from a stranger.")],
        "If a tutorial tells you to set weights_only=False because of an error message, ask first who made the file."),
    callout("u-resume", "key-idea", "Part 4: Continuing exactly", r"""
A **[[checkpoint]]** is everything that you need so that the training goes on *as if nothing had happened*:

1. **The weights** and buffers of the network.
2. **The optimizer:** its averages and its counter.
3. **The timetable:** at which step are we?
4. **The dice:** the state of the random numbers.
5. **Your own notes:** epoch, best result so far, patience, history.

You save the first three with `state_dict()`, and the dice with `torch.get_rng_state()`. **Each kind of dice has its own state.** The cell below runs on the processor, so one is enough. In a training with a card, save all those that you use:

```
'dice': torch.get_rng_state(),
'dice_gpu': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
```

Plus those of NumPy and Python, and of every `torch.Generator` of your own. And if you save in the middle of an epoch: the place in the data."""),
    C_RESUME,
    worked("u-we-resume", "What did each part cost?", [
        ("Everything saved", r"$0.396$, and *each* of the 282 losses is exactly the same, down to the last digit."),
        ("Without the timetable", r"$0.402$. The rate starts again at the top, although it should already have been halved. Here, this hardly shows, and in a longer training, it can throw the network out of its valley."),
        ("Only the weights", r"$0.457$. Averages gone, high rate, different dice."),
        ("Is that bad?", r"For a small training: no, it recovers. For one that takes weeks and is interrupted ten times: yes."),
        ("But the real value is a different one", r"*Exactly the same* can be **tested**. \"About the same\" can't. If a single part is missing, the test notices it at once.")],
        "Write this test before the first long training: with and without a break, exactly the same numbers."),
    C_SEED,
    callout("u-same", "note", "How much \"exactly the same\" can you have?", r"""
With the same random start, on the same computer, with the same version: on the CPU, usually exactly the same.

On a graphics card, not automatically. Thousands of cores add up in a different order each time, and with rounded numbers, $a + (b + c)$ isn't exactly $(a + b) + c$ (A7.2). `torch.use_deterministic_algorithms(True)` forces a fixed order, but it's slower.

Between different computers or versions, there's no guarantee at all. That's why your results in Colab may differ a little from those on this page, and why the page accepts a range.

**Don't confuse two goals:** *repeating* a training exactly helps you in looking for mistakes. Whether a result is *reliable* is shown by the opposite: several *different* random starts (C3.4)."""),
    C_ATOMIC,
    worked("u-we-atomic", "Three stages of caution", [
        ("Overwriting", "`torch.save(state, 'last.pt')`. While it's writing, for perhaps 30 seconds, there's *no* whole file. If the crash comes just then, everything is gone. And crashes like to come then, because the disk is full."),
        ("Write, then rename", "Write to `last.tmp`, and then `os.replace`. Renaming happens all at once. At every moment, there's one whole file."),
        ("Several generations", "Keep the last three. Why, if each one is whole? Because the *contents* may be bad: if the loss became `nan` an hour ago, the newest file is whole and worthless."),
        ("In another place", "If the computer itself disappears (Colab!), the best file on its disk is no use. So copy it to Drive or into some other storage."),
        ("And test it", "Load what you've saved. A backup that has never been tried out is only a hope.")],
        "Each stage protects you against a different accident: crash, bad contents, loss of the computer."),
    fill("u-fill", "How often should you save?", [
        ("A training lasts 20 hours. Saving takes 30 seconds. You save every 30 minutes. How many times altogether?", "40"), ("How many minutes are spent on saving?", "20"), ("If the computer crashes: how many minutes of work are lost on average?", "15"), ("One state has 1.2 GB. You keep the 3 newest ones and the best one. How many GB is that?", "4.8"), ("And if you kept all of them?", "48")],
        "20 minutes of 20 hours are less than 2%. A cheap insurance."),
    callout("u-transfer", "key-idea", "Part 5: Building on something finished", r"""
Most networks in real life don't begin from scratch. You take one that has learned something *similar* with a lot of data, and adapt it: **[[transfer learning]]**.

1. Load the weights. The features of a *large* network (edges, shapes, parts of words) are useful for many tasks.
2. If your classes are different: put a *new* last layer on it.
3. Either **freeze** the front part (`requires_grad_(False)`), and only train the new layer. Or train everything with a *small* rate (**fine-tuning**).

With `load_state_dict(weights, strict=False)`, you may load only a part. But **look at the answer**: it lists which names were missing and which ones were left over. If you don't look, perhaps *nothing* was loaded, and nobody tells you.

**Careful:** `strict=False` only forgives *names*. If a name matches but the shape doesn't (10 classes before, 4 now), there's an error anyway. So first throw out whatever doesn't fit:

```
own = net.state_dict()
weights = {k: v for k, v in weights.items() if k in own and v.shape == own[k].shape}
```

**And frozen isn't quite frozen:** `requires_grad_(False)` stops the learning. But in training mode, batch norm goes on changing its stored averages. So put the frozen part into `eval()` as well, after every `net.train()`."""),
    C_TRANSFER,
    compare("u-table-transfer", "Does the network of the first shop help? (mean of 3 runs)", ["New photos", "Labelled photos per class", "From scratch", "First shop, front part frozen", "First shop, everything learns"], TRANSFER),
    worked("u-we-transfer", "When does it help, and when doesn't it?", [
        ("Shop 2, without learning anything new", "63%. A shoe that points to the right instead of the left is already a strange thing for the network."),
        ("Shop 2, with few photos", "Building on it is clearly better. With 3 photos per class, it's more than 10 points."),
        ("Shop 2, with 200 per class", "The advantage becomes smaller, and the frozen one is hardly better than starting from scratch: its front part would like to adapt, but isn't allowed to."),
        ("Shop 3", "Here, the old network even does harm! The photos are too different, and the old habits are in the way. Starting from scratch is better in every row."),
        ("A failed attempt of ours", "We first tried a network that had learned *other kinds of clothes*. It didn't help at all. A small network simply doesn't learn general features from 6,000 photos."),
        ("And in real life?", "Large networks that have learned from millions of varied pictures have seen nearly everything. They help nearly always. You'll do that in the later part on computer vision.")],
        "Never simply believe that building on something helps. Training once from scratch as a comparison takes ten minutes."),
    callout("u-handover", "definition", "Part 6: Handing it over", r"""
Whoever wants to *use* your network needs more than the weights. In one file, or in one folder:

- **The plan:** the settings with which the network is built.
- **The preparation:** mean, standard deviation, size of the pictures, order of the columns. Most mistakes after the handover happen here!
- **The meaning of the answers:** is class 3 a dress or a sandal?
- **A note:** trained on what, when, how good, and *what it isn't made for*.
- **One example** with input and expected output, as a test.

In the Reinforce stage, you'll find such a file, together with the small class that reads it."""),
    pitfall("u-pitfall-eval", "I load the weights, and then use the network. The answers are a little different every time.", "After building, a network is always in *training* mode, also after loading the weights. So dropout is still deleting, and batch norm is calculating with your single photo. Write `net.eval()` directly after loading. It's best to build a function or a class that does both, so that nobody can forget it. And save one example with its answer: if the loaded network doesn't give exactly this answer, something is wrong."),
    counter("u-counter", "Do I need a graphics card of my own?",
            "For deep learning, you need an expensive graphics card.",
            "To learn it: no. Everything in this course runs on a free Colab computer, and most of it even on an ordinary processor. Write and test your program on the CPU with 100 examples, until it's free of mistakes. Only then rent a card, for a few hours. This is how professionals do it, too, because the meter is running. And measure first whether a card helps at all: for a table with 5,000 rows and a small network, the processor is often faster, because moving the data takes longer than the calculation."),
    compare("u-table-first", "First aid", ["What you see", "Look here first"], [
        ["*Expected all tensors to be on the same device*", "`x` or `t` not moved, or a tensor created in `forward` without `device=`"], ["*CUDA out of memory* in the first step", "Smaller batch"], ["*CUDA out of memory* after an hour", "Losses or outputs kept without `.item()`"], ["*Missing key(s)* or *Unexpected key(s)*", "A different network, or the word `module.` in front of the names (C3.2)"],
        ["*Attempting to deserialize object on a CUDA device*", "`map_location=\"cpu\"`"], ["After loading, the answers are worse", "`eval()`, or the preparation is different"], ["After continuing, the loss jumps up", "Optimizer or timetable not loaded"], ["Memory still full although the cell has finished", "Variables in the notebook hold on to tensors: restart it"]]),
    deeper("u-deeper", "Saving huge models, ONNX, several cards, and what a run leaves behind", r"""
**Too large for one file.** With hundreds of gigabytes, each card saves its own part (*sharded checkpoints*), at the same time and in the background, while the calculation goes on. If the training is to be continued with a different number of cards, the parts have to be put together differently. `torch.distributed.checkpoint` takes care of this.

**Using it without Python.** `torch.export` and **ONNX** write down the *calculation* itself, and not only the weights. Then the network runs in a browser, in a telephone app, or in a program written in C++. Check with 100 examples whether the same answers come out: small differences (0.0001) are normal, and large ones aren't.

**Names as an interface.** Whoever publishes a model promises that its names will stay the same. That's why you often see small translation tables in programs: `{"encoder.layer.0": "blocks.0"}`.

**Half the size for free.** To *use* a network, 2 bytes per number are nearly always enough. For training, keep the 4-byte version: the small steps would otherwise be lost in the rounding (C3.6).

**Averages of several states.** If you take the mean of the weights of the last five saved states, the result is often a little better than each of them. (Only if they come from the *same* run! The mean of two networks from different starts is rubbish, because their neurons are in a different order.)

**What you should keep for ever.** For each published result: the git commit, the settings, the list of packages with their versions, a fingerprint of the data, and the final weights. The states in between can be deleted after a week."""),
    summary(["Network, inputs and labels have to be in the same memory. First move the network, and then create the optimizer.", "In training with Adam, you need 16 bytes per weight, plus the intermediate results, which grow with the batch.", "Save the state_dict, and not the whole network. Load with map_location and weights_only=True.",
             "To continue exactly, you need the network, optimizer, timetable, dice and notes. This can be tested.", "Write first under another name, and then rename. Keep the newest few, and the best.", "With few data, build on a finished network if its task was similar, compare with training from scratch, and check what was really loaded.", "Hand over the plan, the preparation and the names of the classes together with the weights."],
            [r"\text{memory} \approx 16\,n + B \cdot m"]),
]

REINFORCE = ([
    trace_block("r-trace", "How much memory does a model with 7 billion weights need?", TRACE, ["Seven billion.", "With Adam: one slope and two averages for each weight.", "32-bit numbers.", "Only the weights, in GB.", "The slopes: the same again.", "The two averages.", "All together, without any data yet.", "With 16 bits, only for using it.", "With 4 bits."], [(3, "gb"), (6, "training"), (8, "quarter")]),
    runnable("r-code-dice", "What happens if you forget one part? (runs here)", CODE_DICE, ()),
    C_WORK,
    C_KEEP,
    spot("Find the flaw", ["We move the network to the graphics card, and then create the optimizer.", "After each epoch, we save the weights, the optimizer, the timetable and the dice.", "To save space, we always write to the same file, `last.pt`.", "After a crash, we load this file with `weights_only=True`, and go on."], 2,
         "If the computer crashes *while writing*, the old state is already destroyed, and the new one isn't finished. And the longer writing takes, the more probable this is. So write to `last.tmp`, and then rename it, and keep the last two or three."),
    matching("What does each one do?", [("map_location=\"cpu\"", "opens a file from a graphics card on any computer"), ("weights_only=True", "refuses files that want to run a program"), ("strict=False", "loads only the names that match"), ("os.replace", "exchanges a file all at once"), ("torch.get_rng_state()", "remembers where the dice are")],
             "Each of these five has already saved somebody a whole week."),
    cards([("What has to be on the same device?", "The network, the input and the labels."), ("t.to(device) or t = t.to(device)?", "With a tensor, always with `t =`. A module is moved itself."), ("How many bytes per weight for training with Adam?", "16."), ("Which part of the memory grows with the batch?", "The intermediate results."),
           ("What belongs in a checkpoint?", "Network, optimizer, timetable, dice, and your notes."), ("Why not save the whole network?", "It depends on the names and places of your program."), ("What comes directly after loading?", "net.eval(), if you want to use it."), ("What do you look at after strict=False?", "The list of the missing and the unexpected names.")]),
    explain("In 3–5 sentences, explain to a friend why it isn't enough to save the weights if you want to continue a training.", "The weights are only the result so far. The optimizer also has a memory: for each weight, Adam keeps averages of the past slopes, and without them, its first steps are wrong. The timetable has to know how far it has got, or else the learning rate starts again at the top. And the dice decide the order of the data and the dropout. If all of this is saved, the training goes on exactly as if it had never been interrupted, and you can even test that.",
            ["The optimizer has averages of its own", "The timetable has to go on at the right step", "The random numbers decide order and dropout", "With everything saved: exactly the same numbers, and this can be tested"]),
], practices([
    ("calculator", r"A network has 120 million weights (4 bytes each). One example produces 18 MB of intermediate results. The card has 16 GB, of which 1 GB is already taken. (a) How much do weights, slopes and the averages of Adam need? (b) How large can the batch be at most? (c) And if 100 million of the weights are frozen? (d) And for *using* it, where only about 1 MB per example is needed?",
     r"""**(a)** $120 \cdot 16 = 1{,}920$ MB, so $1.92$ GB.

**(b)** $15 - 1.92 = 13.08$ GB. $\frac{13{,}080}{18} = 726$. In practice, you'd take 512 and leave some room.

**(c)** All the weights: $480$ MB. Slopes and averages only for 20 million: $20 \cdot 12 = 240$ MB. Together $0.72$ GB. So $\frac{14{,}280}{18} = 793$. That's hardly more: here, the examples take up the space, and not the weights. (Frozen layers at the *front* also save their intermediate results. Then it's a lot more.)

**(d)** Weights $0.48$ GB, the rest is free: $\frac{14{,}520}{1} = 14{,}520$ examples at once."""),
    ("help", "You download a network from the internet: a file `model.pt` and a page with the text *\"ResNet, trained on X-ray pictures, 95% accuracy\"*. Write down, step by step, what you do before you trust it. What could go wrong at each step, and how would you notice it?",
     r"""**1. Who is it from, and may I use it?** Author, date, licence. If there's nothing about it, I don't use it in a product.

**2. Open it safely.** `torch.load(..., weights_only=True)`. If that's refused, the file contains more than numbers. Then I don't simply switch the protection off, but ask for a `safetensors` version, or open it in an isolated environment without any access to my data.

**3. Does the plan match?** Which ResNet, with how many layers? I build it, and load with `strict=True`. Missing or unexpected names show me that it's a different network. With `strict=False`, a wrong one would also be loaded *silently*.

**4. How were the pictures prepared?** Size, grey or colour, values from 0 to 1 or 0 to 255, which mean? If that isn't written there, I have to try it out, and that's guesswork. Typical sign of wrong preparation: all the pictures get the same answer.

**5. What do the outputs mean?** Is number 0 healthy or ill? If it's swapped, I get 5% instead of 95%. I'd notice that. With five illnesses in the wrong order, I might not.

**6. `net.eval()`**, and then the example that's enclosed, if there is one.

**7. Test it on *my* pictures,** with known diagnoses, at least 200. "95%" was measured on *their* data: perhaps with half healthy and half ill, and perhaps with the same patients in training and test (C3.3). In my hospital, it may be 70%.

**8. Each group separately:** children, old people, both types of device.

**In one sentence:** the file tells me how to begin. Whether I can trust it, only my own test tells me."""),
    ("help", "In Colab, the connection is cut after at most 12 hours, and sometimes after 2. You have a training that needs 30 hours. Design how you'd do it. Where do you save, what, how often, and how does the training start again? Which mistake would be the most expensive, and how do you test your plan in 10 minutes?",
     r"""**Where:** not on the Colab computer, because it's deleted when the connection is cut! So on Google Drive, or in some other storage that remains.

**What:** the complete state (network, optimizer, timetable, dice, history, best result). And the settings, so that nobody continues with different ones by accident.

**How often:** every 20 to 30 minutes, and not only at the end of an epoch: if an epoch takes 3 hours, and the connection is cut after 2, I'd never make any progress at all! So I save in the middle of an epoch, too. For this, I also need the *place in the data*. The simplest way: the order of each epoch comes from its own generator with `seed = epoch`, and I skip the batches that are already done.

**How:** write first under a different name on Colab itself (fast), then copy to Drive, and rename there. Keep the last three.

**Starting again:** the *same* cell each time. It looks: is there a state? Then go on. If not, start from the beginning. So I don't have to think when I start it again at 6 in the morning.

**Before loading,** compare the settings: if the saved ones and the current ones aren't the same, stop with a clear message.

**The most expensive mistake:** that saving *doesn't work at all*, and I only notice it after 12 hours. For example, because the Drive is full or not connected. So after the first time saving, load it at once, and compare.

**The test in 10 minutes:** the same training with 2% of the data, and saving every 20 seconds. I run it once in one go. Then again, and press *Stop* three times at random moments, and once I restart the whole computer. At the end, the losses have to be exactly the same. Only then do I start the 30 hours.

**And I'd ask one more question:** does it have to be 30 hours? With half precision (C3.6) and faster loading of the data, it may be 12."""),
    ("help", "**An open problem. There's no recipe this time.** Your team has trained a network that reads handwritten prescriptions for pharmacies. It's to be installed in 400 pharmacies. In a year, there will be a second version, and then a third one. What exactly do you hand over? How do you make sure that version 2 isn't worse than version 1, and what happens if it turns out after a week that it is?",
     r"""There isn't only one right answer. A good one contains these thoughts:

**1. What's handed over: a package, and not just weights.**
- Weights (as `safetensors`), plan, preparation, the list of medicines with their *numbers*, version number, fingerprint of the file.
- 50 example prescriptions with the expected answers. They're checked automatically at each installation. If the 50 don't match *exactly*, it isn't switched on.
- A note of one page: trained with prescriptions from which regions, how good, what it can't do (for example: prescriptions for children, other languages, handwriting in pencil).

**2. The most important thing isn't in the network:** what happens when it's unsure? A confused medicine can kill somebody. So the network never decides alone. It *suggests*, shows the original next to it, and the pharmacist confirms. If it's below a certain limit, it says nothing at all. For dangerous pairs (similar names, different effects) it always asks.

**3. Version 2 against version 1.**
- On the same, fixed test prescriptions, which were never trained on.
- Not only the average! Each medicine, each region, each type of handwriting. Version 2 mustn't be worse *anywhere important*, even if it's better on average.
- The list of prescriptions that version 1 read correctly and version 2 doesn't. Each one is looked at by a human. That's the most valuable list of all.
- Then **in the shadow**: for two weeks, version 2 runs along in 10 pharmacies without anybody seeing its suggestions. Afterwards, we compare them with what the pharmacist really dispensed.
- Then 10 pharmacies, then 50, then all of them.

**4. If it's worse after a week:** the way back has to exist *before* we go forward. Version 1 remains installed on every computer. One switch, and it's active again, without a new download and without us. And I practise this switch beforehand, in one pharmacy.

**5. How do we notice it at all?** If pharmacists correct more often than before. So each correction is counted (without the patient's name), by version and by pharmacy. If the rate rises from 3% to 5%, a person gets a message.

**6. The corrections are also the training data for version 3.** But careful: only what was confirmed by a human. And no patient data leave the pharmacy without permission. The names are blacked out *on the spot*.

**7. In a year, nobody will remember anything.** So for each version, we keep: the program, settings, data version, test results, and who approved it. If somebody asks in two years why a prescription was read wrongly on 3 March, we have to be able to answer: it was version 2.1, and here's the same input again.

If you planned the way back before the way forward, and didn't leave the decision to the network, I'd like to have you on my team."""),
]))
assert near(13080 / 18, 726, 1) and near(14280 / 18, 793, 1)

PRACTICE = (maths([
    (r"A network has 2 million weights with 4 bytes each. How many MB does the file with its `state_dict` have?", "8", 0.001, r"$2 \cdot 4$"),
    (r"How many MB are needed for weights, slopes and the two averages of Adam?", "32", 0.001, r"$4 \cdot 8$"),
    (r"And with SGD and momentum?", "24", 0.001, r"Weights, slopes, and one average."),
    (r"One example produces 5 MB of intermediate results. How many GB is that with a batch of 256?", "1.28", 0.001, r"$\frac{1280}{1000}$"),
    (r"12 GB are free, 2 GB of them go to weights, slopes and averages. One example needs 40 MB. How large can the batch be at most?", "250", 0.001, r"$\frac{10{,}000}{40}$"),
    (r"A model with 3 billion weights is saved with 2 bytes per number. How many GB does the file have?", "6", 0.001, r"$3 \cdot 2$"),
    (r"A training saves every 15 minutes. How many minutes of work does a crash cost on average?", "7.5", 0.001, "Half of the distance."),
    (r"The front part has 90,000 weights and is frozen. The new last layer is `nn.Linear(300, 4)`. How many numbers learn?", "1204", 0.001, r"$300 \cdot 4 + 4$"),
    (r"A step takes 0.25 s, and saving 10 s. You save every 200 steps. What share of the whole time is spent on saving, in per cent? (round to a whole number)", "17", 0.5, r"$\frac{10}{50 + 10}$. Too often!"),
]), coding([
    ("This one runs here in the browser. Write `newest(names)`: `names` is a list of file names such as `'step_400.pt'`, this time *without* zeros in front. Other files (`'best.pt'`, `'step_500.tmp'`) are to be ignored. Return the name with the largest number, or `None`.",
     "def newest(names):\n    # TODO\n    pass\n\nprint(newest(['step_900.pt', 'step_1000.pt', 'best.pt']))",
     "def newest(names):\n    steps = [(int(n[5:-3]), n) for n in names if n.startswith('step_') and n.endswith('.pt') and n[5:-3].isdigit()]\n    return max(steps)[1] if steps else None\n\nprint(newest(['step_900.pt', 'step_1000.pt', 'best.pt']))",
     "assert newest(['step_5.pt']) is not None, 'nothing is returned yet'\nassert newest(['step_900.pt', 'step_1000.pt', 'best.pt']) == 'step_1000.pt', 'compare the numbers, and not the texts'\nassert newest(['step_7.pt', 'step_80.tmp']) == 'step_7.pt', 'a .tmp file is only half written'\nassert newest(['best.pt']) is None and newest([]) is None",
     ["First filter, then turn the number into an `int`.", "`max` over pairs compares the first entry."]),
    ("Write `plan_memory(weights, learning, per_example, free, adam=True)`: all in bytes except `weights` and `learning` (numbers of weights, 4 bytes each). Return the largest batch that fits, or 0 if not even the fixed part fits. Fixed part: all the weights, plus slopes and averages for the learning ones.",
     "def plan_memory(weights, learning, per_example, free, adam=True):\n    # TODO\n    pass\n\nprint(plan_memory(1000, 1000, 100, 20000))",
     "def plan_memory(weights, learning, per_example, free, adam=True):\n    fixed = 4 * weights + 4 * learning * (3 if adam else 1)\n    return max(0, (free - fixed) // per_example)\n\nprint(plan_memory(1000, 1000, 100, 20000))",
     "assert plan_memory(1000, 1000, 100, 20000) is not None, 'nothing is returned yet'\nassert plan_memory(1000, 1000, 100, 20000) == 40\nassert plan_memory(1000, 1000, 100, 20000, adam=False) == 120, 'without averages: weights and slopes'\nassert plan_memory(1000, 0, 100, 20000) == 160, 'frozen weights need no slopes and no averages'\nassert plan_memory(10000, 10000, 100, 20000) == 0, 'not a negative number'",
     ["With Adam, each learning weight needs a slope and two averages.", "Divide without a remainder: `//`."]),
    ("Write `merge(wanted, given)`: two dictionaries *name → shape*. Return a triple of sorted lists: names that can be loaded (same name and same shape), names that are missing in `given`, and names whose shape is different.",
     "def merge(wanted, given):\n    # TODO\n    return None, None, None\n\nprint(merge({'a': (2, 3), 'b': (4,)}, {'a': (2, 3), 'b': (5,), 'c': (1,)}))",
     "def merge(wanted, given):\n    load = sorted(k for k in wanted if k in given and given[k] == wanted[k])\n    missing = sorted(k for k in wanted if k not in given)\n    other = sorted(k for k in wanted if k in given and given[k] != wanted[k])\n    return load, missing, other\n\nprint(merge({'a': (2, 3), 'b': (4,)}, {'a': (2, 3), 'b': (5,), 'c': (1,)}))",
     "assert merge({'a': (1,)}, {'a': (1,)}) != (None, None, None), 'nothing is calculated yet'\nassert tuple(merge({'a': (2, 3), 'b': (4,)}, {'a': (2, 3), 'b': (5,), 'c': (1,)})) == (['a'], [], ['b'])\nassert tuple(merge({'z': (1,), 'y': (1,)}, {})) == ([], ['y', 'z'], [])",
     ["Go through the wanted names, and sort each one into one of three boxes."]),
    output_question("**In the notebook: Practice 1, *Move everything*.** Write `to_device` there (the button *Open in Colab* is in the Understand stage, the problem is under *Part 2*). When the tests pass, an order from the shop goes on a journey. Paste this output here.", P1, "Practice 1",
                    ["The function calls itself for everything inside.", "`type(thing)(...)` builds a list or a tuple, depending on what it was."]),
    output_question("**In the notebook: Practice 2, *The checkpoint that forgets*.** Repair `save` and `load`. When the tests pass, the training goes on exactly as if nothing had happened. Paste this output here.", P2, "Practice 2",
                    ["Go through the five points from part 4 of the Understand stage.", "`torch.get_rng_state()` and `torch.set_rng_state(...)`."]),
]), concepts([
    ("Why do you create the optimizer only after `net.to(device)`?", ["It would be slower otherwise", "So that it holds on to the weights that are really used in the calculation", "Because the optimizer doesn't work on the CPU", "Because of the random numbers"], 1, "It remembers the parameters that it's given. Anything that's exchanged afterwards, it doesn't see."),
    ("You want to know how long a layer takes on the graphics card, and measure 0.00002 seconds for a gigantic matrix. What's wrong?", ["The card is broken", "The matrix is too small", "The time must be measured in minutes", "You've only measured how long it takes to place the order"], 3, "The card works on its own. Call `torch.cuda.synchronize()` before both measurements."),
    ("You have 40 photos of a rare plant disease. What's the best way to begin?", ["With a network that has learned from millions of other photos, and a new last layer", "With a very deep network from scratch", "With 1,000 epochs", "With a larger graphics card"], 0, "The front part already knows edges, shapes and surfaces. You only have to learn the last step."),
]))

QUIZ = quiz([
    ("multi-select", "Practical", "What belongs in a checkpoint from which the training is to be continued exactly? Select all.", [0, 1, 3], "The training data themselves stay where they are. It's enough to know which ones they were.", {"options": ["The averages of the optimizer", "The state of the random numbers", "A copy of all the training photos", "The step of the timetable"]}),
    ("numerical", "Numerical", "A network has 25 million weights with 4 bytes each. How many MB do weights, slopes and the averages of Adam need together?", "400", r"$25 \cdot 16$.", {"tolerance": 0.001}),
    ("true-false", "Coding", "After `x.to('cuda')`, the tensor `x` is on the graphics card.", 1, "False: a copy is on the card, and it's thrown away. You have to write `x = x.to('cuda')`.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", "10 GB are free for intermediate results, and each example needs 50 MB. How large can the batch be at most?", "200", r"$\frac{10{,}000}{50}$.", {"tolerance": 0.001}),
    ("mcq", "Practical", "A stranger sends you a `.pt` file, and `torch.load` reports that it can't be loaded with `weights_only=True`. What do you do?", 2, "The file contains more than numbers, and could run a program when it's loaded.", {"options": ["Set weights_only=False", "Use an older version of PyTorch", "Don't load it, and ask for a file that only contains weights (safetensors)", "Load it with map_location"]}),
    ("numerical", "Numerical", "You save every 20 minutes, and each time it takes 1 minute. How many per cent of the whole time is spent on saving? (round to a whole number)", "5", r"$\frac{1}{21} = 4.8\%$.", {"tolerance": 0.3}),
    ("debugging", "Coding", "The network is loaded for use, and gives slightly different answers each time for the same photo. What's missing?", 1, "After building, a network is in training mode, and dropout is active.", {"code": "net = Model(**settings)\nnet.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))\nwith torch.no_grad():\n    print(net(photo).argmax(1))", "options": ["map_location='cuda'", "net.eval()", "strict=False", "torch.manual_seed(0)"]}),
    ("interpretation", "Practical", "After continuing a training, the loss jumps from 0.20 to 0.45, and slowly falls again. The validation directly after loading was the same as before. What's the most likely cause?", 0, "The weights are right, otherwise validation would be worse. So the steps are wrong.", {"options": ["The optimizer or the timetable wasn't loaded", "The weights weren't loaded", "The validation data were mixed up", "The file was broken"]}),
    ("ordering", "Practical", "Bring the safe way of saving into the right order.", [1, 3, 0, 2], "The old file is only replaced when the new one is finished.", {"items": ["Rename it with os.replace", "Collect the complete state in a dictionary", "Delete files that are too old", "Write it under another name"]}),
    ("interview", "Practical", "An interviewer asks: *\"Your training job runs for a week on machines that can be taken away at any time. How do you make it robust?\"* Write your answer, then tick the points you covered.",
     ["Regular checkpoints with the complete state: model, optimizer, scheduler, RNG, position in the data", "Atomic writing (temporary file, rename), on storage that outlives the machine, several generations", "Automatic resume: the same command finds the newest valid state", "A test: an interrupted run gives exactly the same losses as an uninterrupted one", "Frequency chosen from the cost of saving versus the work lost; settings compared on loading"], "Mention the test. Many people describe how they save. Few can say how they know that it works.", {}),
])

APPLY, SOLUTION = output_apply(r"""
**A training that survives every power failure.** You write everything in the notebook. The tests are waiting there, too, and tell you what's still wrong. You don't need a graphics card.

When a milestone is right, your code is used for something real, and prints an **output**: a calculation for a large network, the diary of an unlucky week, and the report of a training that was interrupted twice. Copy the three outputs, paste them into the editor here, and run the tests. (Spaces and line breaks don't matter.)

[Open the notebook in Colab](https://colab.research.google.com/github/yellowgram1543/VEXT/blob/master/notebooks/c3-5-gpu-saving-loading.ipynb) (the milestones are under *Part 3: Apply*).

1. `memory`: work out whether a network fits on a card *before* you rent it.
2. `Safe`: saves without risk, tidies up, and finds the newest file that isn't broken.
3. `train_safely`: interrupted twice, and not a single number is different at the end.

Before you start: list everything that changes during a training. Which of these things would you have forgotten?""", [A1, A2, A3], [
    ("Does it fit?", "Weights, slopes, averages, intermediate results. Output: a plan."), ("The safe", "Save without risk, and find the newest good file. Output: a diary."), ("The training that survives", "Interrupted twice, and exactly the same. Output: a report.")], allow={3: {0: (0.28, 0.38), 1: (80, 89)}})
open(os.path.join(HERE, "solutions", SLUG + ".apply.py"), "w", encoding="utf-8").write("# The outputs that the notebook prints. The solutions of the milestones are in ../c3_5_gpu.py\n" + SOLUTION)

write_chapter(MODULE, "pt-gpu-saving", SLUG, "GPU, Saving and Loading", [
    ("GPU", "A graphics card: thousands of simple cores that all do the same thing at the same time."),
    ("device", "The place where a tensor lives: the processor (cpu) or a graphics card (cuda, mps)."),
    ("checkpoint", "A saved state with everything that's needed to continue a training exactly."),
    ("transfer learning", "Building on a network that has already learned something similar."),
    ("fine-tuning", "Training a finished network a little further with a small learning rate, for a new task."),
    ("safetensors", "A file format that only contains names and numbers, and can't run any program."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, APPLY)
