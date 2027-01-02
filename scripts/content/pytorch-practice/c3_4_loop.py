"""
Generates C3.4 "The Training Loop" and its notebook notebooks/c3-4-the-training-loop.ipynb (in our own words).

Run from the repo root (needs torch, numpy and scikit-learn; loads Fashion-MNIST once):
    python3 scripts/content/pytorch-practice/c3_4_loop.py
Check with scripts/content/verify_chapter.py (this doesn't need torch).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from chapter_kit import *  # noqa: E402,F403
from fashion import LOAD  # noqa: E402
from notebook_kit import Notebook, output_apply, output_question  # noqa: E402

import torch  # noqa: E402

MODULE, SLUG = "pytorch-practice", "04-the-training-loop"
torch.set_num_threads(2)

nb = Notebook("c3-4-the-training-loop", "C3.4 The Training Loop", r"""
This notebook belongs to the VEXT chapter *The Training Loop*. It has three parts:

1. **Lesson cells:** the programs from the page. Guess first, then run.
2. **Practice:** two problems with tests.
3. **Apply:** three milestones. At the end, your own training has to beat a simple model.

From here on, we work with **real data**: photos from an online shop (Fashion-MNIST by Zalando Research, MIT licence). The first cell loads them, about 30 MB.

Run the first cell below before anything else. Your changes are only kept if you choose *File → Save a copy in Drive*.
""", LOAD + """
def make_net(width=128, drop=0.0):
    return nn.Sequential(nn.Linear(784, width), nn.ReLU(), nn.Dropout(drop), nn.Linear(width, 10))


train, val, test = fashion()
print('PyTorch', torch.__version__.split('+')[0], '|', len(train[0]), 'photos for training,', len(val[0]), 'for validation,', len(test[0]), 'for testing')""")

nb.text("## Part 1: The lesson")
C_DATA = nb.code("u-nb-data", "Real photos from a shop", """X, y = train
print('one photo:', tuple(X[0].shape), '| label:', y[0].item(), '=', NAMES[y[0]])
print(sketch(X[0]))
print({NAMES[k]: n for k, n in sorted(Counter(y.tolist()).items())})
middle = torch.stack([X[y == k].mean(0) for k in range(10)])        # the average photo of each class
guess = torch.cdist(val[0], middle).argmin(1)
print(f'simplest method, the most similar average photo: {(guess == val[1]).float().mean():.0%} right')""", "Before any network, a very simple method: compare each new photo with the ten average photos. How good is that, if guessing is 10%?")
C_STEP = nb.code("u-nb-step", "One step, and what it does", """torch.manual_seed(0)
net = make_net()
optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
x, t = train[0][:64], train[1][:64]
before = net[0].weight.clone()

loss = F.cross_entropy(net(x), t)           # 1. forward
optimizer.zero_grad()                       # 2. clear the old slopes
loss.backward()                             # 3. backward
print('after backward, weights changed:', not torch.equal(before, net[0].weight))
optimizer.step()                            # 4. change the weights
print('after step,     weights changed:', not torch.equal(before, net[0].weight))
print(f'loss on these 64 photos: before {loss.item():.2f}, after {F.cross_entropy(net(x), t).item():.2f}')""", "Four lines make up one step. After which of them are the weights different?")
C_FUNCTIONS = nb.code("u-nb-functions", "Two functions that you'll write all your life", """def train_epoch(net, data, optimizer, batch=64):
    net.train()
    X, y = data
    total = 0.0
    for j in torch.randperm(len(X)).split(batch):
        loss = F.cross_entropy(net(X[j]), y[j])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(j)       # .item(): an ordinary number. Times the size of the batch!
    return total / len(X)

@torch.no_grad()
def evaluate(net, data, batch=1000):
    net.eval()
    X, y = data
    total, right = 0.0, 0
    for a in range(0, len(X), batch):
        S = net(X[a:a + batch])
        total += F.cross_entropy(S, y[a:a + batch], reduction='sum').item()
        right += (S.argmax(1) == y[a:a + batch]).sum().item()
    return total / len(X), right / len(X)

torch.manual_seed(0)
net = make_net()
optimizer = torch.optim.AdamW(net.parameters(), lr=0.001)
print(f'before:  validation {evaluate(net, val)[0]:.2f} (ln 10 = {math.log(10):.2f})')
for epoch in range(1, 9):
    loss = train_epoch(net, train, optimizer)
    v, right = evaluate(net, val)
    if epoch in (1, 2, 4, 8): print(f'epoch {epoch}: training {loss:.2f}, validation {v:.2f}, {right:.0%} right')""", "The simple method got about two thirds right. What does a small network reach after one epoch, and after eight?")
C_ITEM = nb.code("u-nb-item", "A number, or a number with a tail?", """torch.manual_seed(0)
net = make_net()
x, t = train[0][:64], train[1][:64]
with_tail, number = 0, 0.0
for _ in range(3):
    loss = F.cross_entropy(net(x), t)
    with_tail = with_tail + loss            # keeps the whole calculation behind it!
    number = number + loss.item()
print('with_tail:', type(with_tail).__name__, '| needs slopes:', with_tail.requires_grad)
print('number   :', type(number).__name__)

def length(node):                           # how many calculation steps hang on it?
    seen, todo = set(), [node]
    while todo:
        n = todo.pop()
        if n is not None and n not in seen:
            seen.add(n); todo += [m for m, _ in n.next_functions]
    return len(seen)
print('steps that are kept in memory:', length(loss.grad_fn), 'for one loss,', length(with_tail.grad_fn), 'for the sum of three')""", "For the average, you add up the losses. What's the difference between `total + loss` and `total + loss.item()`?")
C_MODE = nb.code("u-nb-mode", "An examination in the wrong mode", """torch.manual_seed(0)
net = make_net(drop=0.5)
optimizer = torch.optim.AdamW(net.parameters(), lr=0.001)
for _ in range(6):
    for j in torch.randperm(len(train[0])).split(64):
        loss = F.cross_entropy(net(train[0][j]), train[1][j]); optimizer.zero_grad(); loss.backward(); optimizer.step()

def right(net):
    with torch.no_grad(): return (net(val[0]).argmax(1) == val[1]).float().mean().item()
net.train(); wrong_mode = [right(net) for _ in range(3)]
net.eval(); right_mode = [right(net) for _ in range(3)]
print('forgotten eval(): three different results?', len(set(wrong_mode)) > 1)
print('with eval()     : always the same?', len(set(right_mode)) == 1)
print('with eval() it is better:', right_mode[0] > max(wrong_mode), f'(by about {100 * (right_mode[0] - sum(wrong_mode) / 3):.0f} points)')""", "A network with dropout 0.5 is examined three times, without `net.eval()`. What do you notice?")
C_CONFUSION = nb.code("u-nb-confusion", "Who is mistaken for whom?", """torch.manual_seed(0)
net = make_net()
optimizer = torch.optim.AdamW(net.parameters(), lr=0.001)
for _ in range(8):
    for j in torch.randperm(len(train[0])).split(64):
        loss = F.cross_entropy(net(train[0][j]), train[1][j]); optimizer.zero_grad(); loss.backward(); optimizer.step()
guess, y = net(val[0]).argmax(1), val[1]
table = torch.zeros(10, 10, dtype=torch.long)
table.index_put_((y, guess), torch.tensor(1), accumulate=True)      # rows: the truth, columns: the answer
found = table.diagonal() / table.sum(1)                             # recall (B1.6)
order = found.argsort()
print('hardest:', NAMES[order[0]], f'{found[order[0]]:.0%} found | easiest:', NAMES[order[-1]], f'{found[order[-1]]:.0%} found')
print('a shirt is taken for:', {NAMES[k]: n for k, n in enumerate(table[6].tolist()) if n >= 10})
print(f'all together: {table.diagonal().sum() / table.sum():.0%}')""", "All together, about 85% are right. Is it 85% for each of the ten classes?")
C_SCHEDULE = nb.code("u-nb-schedule", "The learning rate has a timetable", """steps_per_epoch, epochs = 94, 5
steps = steps_per_epoch * epochs

def factor(step):                           # warm-up, then cosine (C2.4)
    warm = 47
    if step < warm: return (step + 1) / warm
    return 0.5 * (1 + math.cos(math.pi * (step - warm) / (steps - warm)))

def rates(per_batch):
    optimizer = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=0.1)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    out = []
    for epoch in range(epochs):
        for _ in range(steps_per_epoch):
            optimizer.step()
            if per_batch: schedule.step()   # right: after every step
        if not per_batch: schedule.step()   # the frequent mistake
        out.append(round(schedule.get_last_lr()[0], 4))
    return out
print('after each epoch, step() per batch:', rates(True))
print('after each epoch, step() per epoch:', rates(False))""", "The timetable counts in *steps*. What happens to the learning rate if you call `schedule.step()` only once per epoch?")
C_CLIP = nb.code("u-nb-clip", "A seat belt, and a measuring device", """torch.manual_seed(0)
net = make_net()
x, t = train[0][:64], train[1][:64]
def slope(x):
    net.zero_grad()
    F.cross_entropy(net(x), t).backward()
    before = torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)       # returns the size BEFORE the clipping
    after = math.sqrt(sum(p.grad.pow(2).sum().item() for p in net.parameters()))
    return before.item(), after
for name, batch in (('ordinary batch', x), ('one photo is 1000 times too bright', torch.cat([x[:3], x[3:4] * 1000, x[4:]]))):
    before, after = slope(batch)
    print(f'{name}: size of the slope {before:.0f}, after the clipping {after:.0f}')""", "One broken photo is in the batch. What does it do to the slope, and what does clipping do about it?")
C_STOP = nb.code("u-nb-stop", "Stop at the right time, and go back to the best", """torch.manual_seed(0)
small = (train[0][:500], train[1][:500])    # very few photos: here, it will learn by heart
net = make_net()
optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)
best, kept, bad = math.inf, None, 0
for epoch in range(1, 101):
    for j in torch.randperm(500).split(50):
        loss = F.cross_entropy(net(small[0][j]), small[1][j]); optimizer.zero_grad(); loss.backward(); optimizer.step()
    net.eval()                              # nothing to switch off here, but make it a habit
    with torch.no_grad(): v = F.cross_entropy(net(val[0]), val[1]).item()
    net.train()
    if v < best:
        best, kept, bad = v, copy.deepcopy(net.state_dict()), 0      # a real copy
    else:
        bad += 1
        if bad == 5: break
last = v
net.load_state_dict(kept)
with torch.no_grad(): now = F.cross_entropy(net(val[0]), val[1]).item()
print('stopped long before epoch 100:', epoch < 40)
print('the last weights were worse than the best ones:', last > best)
print('the network has its best weights back:', abs(now - best) < 1e-5)""", "Only 500 photos, and up to 100 epochs. When does the validation loss start to rise again?")
C_FINDER = nb.code("u-nb-finder", "Look for the learning rate in one minute", """torch.manual_seed(0)
net = make_net()
optimizer = torch.optim.SGD(net.parameters(), lr=1e-4)
rates, losses, smooth = [], [], None
for step in range(200):
    rate = 1e-4 * (1e5 ** (step / 199))     # from 0.0001 to 10, multiplied by the same factor each time
    for group in optimizer.param_groups: group['lr'] = rate
    j = torch.randint(0, len(train[0]), (64,))
    loss = F.cross_entropy(net(train[0][j]), train[1][j])
    optimizer.zero_grad(); loss.backward(); optimizer.step()
    smooth = loss.item() if smooth is None else 0.9 * smooth + 0.1 * loss.item()
    rates.append(rate); losses.append(smooth)
    if smooth > 4 * min(losses): break
lowest = rates[losses.index(min(losses))]
for r in (0.001, 0.01, 0.1, lowest):
    i = min(range(len(rates)), key=lambda k: abs(rates[k] - r))
    print(f'rate {rates[i]:.3f}: loss {losses[i]:.1f}')
print(f'a good start is about a tenth of the lowest point: between 0.01 and 0.2: {0.01 < lowest / 10 < 0.2}')""", "The rate grows with every step, from far too small to far too large. What does the curve of the loss look like?")
C_WORK = nb.code("r-nb-work", "The way you'd do it at work: a training with a diary", """import json
from dataclasses import asdict, dataclass

@dataclass
class Config:
    width: int = 256
    drop: float = 0.2
    rate: float = 0.002
    decay: float = 0.01
    batch: int = 64
    epochs: int = 8
    seed: int = 0

def run(c, diary):
    torch.manual_seed(c.seed)
    net = make_net(c.width, c.drop)
    optimizer = torch.optim.AdamW(net.parameters(), lr=c.rate, weight_decay=c.decay)
    steps = c.epochs * math.ceil(len(train[0]) / c.batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=c.rate, total_steps=steps, pct_start=0.1)
    with open(diary, 'w') as f:
        f.write(json.dumps({'config': asdict(c)}) + '\\n')
        for epoch in range(1, c.epochs + 1):
            net.train()
            total, largest = 0.0, 0.0
            for j in torch.randperm(len(train[0])).split(c.batch):
                loss = F.cross_entropy(net(train[0][j]), train[1][j])
                assert torch.isfinite(loss), f'loss is {loss.item()} in epoch {epoch}'
                optimizer.zero_grad(); loss.backward()
                largest = max(largest, torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0).item())
                optimizer.step(); schedule.step()
                total += loss.item() * len(j)
            net.eval()
            with torch.no_grad(): S = net(val[0])
            f.write(json.dumps({'epoch': epoch, 'train': total / len(train[0]), 'val': F.cross_entropy(S, val[1]).item(),
                                'right': (S.argmax(1) == val[1]).float().mean().item(), 'largest_slope': largest, 'rate': schedule.get_last_lr()[0]}) + '\\n')
    return net

diary = Path(tempfile.gettempdir()) / 'run-1.jsonl'
net = run(Config(), diary)
lines = [json.loads(line) for line in diary.read_text().splitlines()]      # a week later: what was that again?
print('settings:', lines[0]['config'])
for l in (lines[1], lines[4], lines[-1]):
    print(f"epoch {l['epoch']}: training {l['train']:.1f}, validation {l['val']:.1f}, {l['right']:.0%} right")""", "Everything is written into a file: the settings, and one line per epoch. What will you be grateful for in a week?")
C_WORST = nb.code("r-nb-worst", "Look at the worst mistakes", """torch.manual_seed(0)
net = make_net()
optimizer = torch.optim.AdamW(net.parameters(), lr=0.001)
for _ in range(8):
    for j in torch.randperm(len(train[0])).split(64):
        loss = F.cross_entropy(net(train[0][j]), train[1][j]); optimizer.zero_grad(); loss.backward(); optimizer.step()
with torch.no_grad():
    S = net(val[0])
    each = F.cross_entropy(S, val[1], reduction='none')             # one loss per photo
worst = each.argsort(descending=True)
i = worst[0].item()
print(f'photo {i}: the label says {NAMES[val[1][i]]}, the network says {NAMES[S[i].argmax()]}, and is {S[i].softmax(0).max():.0%} sure')
print(sketch(val[0][i]))
print('the 100 worst photos (5%) cause', f'{each[worst[:100]].sum() / each.sum():.0%} of the whole loss')""", "The photo with the largest loss. Who's right, the label or the network? Decide for yourself when you see it.")

# ---------------------------------------------------------------------------
# Practice and Apply in the notebook
# ---------------------------------------------------------------------------
nb.text("## Part 2: Practice\n\nWrite your solution, run the cell, and then run the check cell under it. When the tests pass, it prints an output. Paste it on the page, in the *Practice* stage.")
P1 = nb.problem("Practice 1: Who is mistaken for whom?", """
- `confusion(y, guess, classes)`: a table with whole numbers and the shape (classes, classes). In row `t`, column `g` stands how often something that's really `t` was taken for `g`.
- `scores(table)`: a pair `(recall, precision)`, each one a tensor with one number per class. Recall: of all the real shirts, how many were found? Precision: of everything that was called a shirt, how much really is one? If a class never appears, or is never guessed, the number should be 0, and not `nan`.
""", """def confusion(y, guess, classes):
    # TODO
    pass


def scores(table):
    # TODO
    pass""", """def confusion(y, guess, classes):
    return torch.bincount(y * classes + guess, minlength=classes ** 2).reshape(classes, classes)


def scores(table):
    hits = table.diagonal().float()
    return hits / table.sum(1).clamp(min=1), hits / table.sum(0).clamp(min=1)""", '''def check():
    y, g = torch.tensor([0, 0, 1, 1, 1, 3]), torch.tensor([0, 1, 1, 1, 0, 1])
    t = confusion(y, g, 4)
    assert t is not None, "confusion returns nothing yet"
    assert tuple(t.shape) == (4, 4) and not t.is_floating_point(), "a table with whole numbers, (classes, classes)"
    assert t.tolist() != [[1, 1, 0, 0], [1, 2, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0]], "rows and columns are swapped: the truth belongs in the rows"
    assert t.tolist() == [[1, 1, 0, 0], [1, 2, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0]], f"this table isn't right: {t.tolist()}"
    out = scores(t)
    assert out is not None, "scores returns nothing yet"
    assert not torch.isnan(torch.stack(out)).any(), "0 divided by 0 gives nan. Classes that never appear should get 0"
    assert torch.allclose(out[0], torch.tensor([1 / 2, 2 / 3, 0, 0])), "recall: divide by the sum of the ROW"
    assert torch.allclose(out[1], torch.tensor([1 / 2, 1 / 2, 0, 0])), "precision: divide by the sum of the COLUMN"
    # And now for real: what mistakes does the simplest method make in the shop?
    middle = torch.stack([train[0][train[1] == k].mean(0) for k in range(10)])
    guess = torch.cdist(val[0], middle).argmin(1)
    t = confusion(val[1], guess, 10)
    recall, precision = scores(t)
    wrong = t.clone().fill_diagonal_(0)
    a, b = divmod(wrong.argmax().item(), 10)
    return f"most frequent mistake: {NAMES[a]} taken for {NAMES[b]} ({wrong[a, b].item()} times)\\nhardest to find: {NAMES[recall.argmin()]} ({recall.min():.0%} found)\\nmost reliable answer: {NAMES[precision.argmax()]} ({precision.max():.0%} right)"''')
P2 = nb.problem("Practice 2: The training that nobody trusts", """
This training runs without any error message. But it learns badly, its numbers are strange, and at the end it doesn't return the best network. We're not telling you how many mistakes it contains. Repair it. What should come out:

- It trains with SGD and batches of 64, in a **new random order in each epoch**.
- It returns a list with one pair per epoch: `(mean training loss, validation loss)`, both ordinary numbers. The mean is taken over all the photos.
- At the end, the network has the weights with the lowest validation loss.
""", """def training(net, train, val, epochs, rate):
    optimizer = torch.optim.SGD(net.parameters(), lr=rate)
    history, best, kept = [], math.inf, None
    for epoch in range(epochs):
        total = 0
        for j in torch.arange(len(train[0])).split(64):
            loss = F.cross_entropy(net(train[0][j]), train[1][j])
            loss.backward()
            optimizer.step()
            total = total + loss
        net.eval()
        v = F.cross_entropy(net(val[0]), val[1])
        if v < best:
            best, kept = v, net.state_dict()
        history.append((total / len(train[0]), v))
    net.load_state_dict(kept)
    return history""", """def training(net, train, val, epochs, rate):
    optimizer = torch.optim.SGD(net.parameters(), lr=rate)
    history, best, kept = [], math.inf, None
    for epoch in range(epochs):
        total = 0.0
        net.train()
        for j in torch.randperm(len(train[0])).split(64):
            loss = F.cross_entropy(net(train[0][j]), train[1][j])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(j)
        net.eval()
        with torch.no_grad():
            v = F.cross_entropy(net(val[0]), val[1]).item()
        if v < best:
            best, kept = v, copy.deepcopy(net.state_dict())
        history.append((total / len(train[0]), v))
    net.load_state_dict(kept)
    return history""", '''def check():
    a, b = (train[0][:150], train[1][:150]), (val[0][:100], val[1][:100])
    torch.manual_seed(0)
    net = make_net(16)
    h = training(net, a, b, 2, 0.0)
    assert all(isinstance(v, float) for pair in h for v in pair), "the losses in the history aren't ordinary numbers. A whole calculation hangs on each of them"
    with torch.no_grad():
        true = F.cross_entropy(net(a[0]), a[1]).item()
    assert abs(h[0][0] - true) < 1e-4, f"with the rate 0, nothing changes, so the mean training loss has to be {true:.3f}, and not {h[0][0]:.3f}. How many photos are in each batch?"
    seen = []
    hook = net.register_forward_hook(lambda m, i, o: seen.append((i[0][:, :].sum(1).tolist(), m.training, o.requires_grad)))
    training(net, a, b, 2, 0.0)
    hook.remove()
    lessons = [s for s in seen if s[2]]
    assert len(lessons) == 6, "the validation also records a calculation for the slopes. That costs memory"
    assert lessons[0][0] != lessons[3][0], "the same order in every epoch"
    assert all(s[1] for s in lessons), "from the second epoch on, the network is no longer in training mode"
    assert not any(s[1] for s in seen if not s[2]), "validate in examination mode"
    torch.manual_seed(1)
    net = make_net(16)
    other = copy.deepcopy(net)
    one = (train[0][:64], train[1][:64])
    training(net, one, b, 2, 0.01)
    for _ in range(2):
        other.zero_grad()
        F.cross_entropy(other(one[0]), one[1]).backward()
        with torch.no_grad():
            for p in other.parameters():
                p -= 0.01 * p.grad
    assert torch.allclose(net[0].weight, other[0].weight, atol=1e-5), "the second step is too large: the slopes of the first one are still in it"
    torch.manual_seed(0)
    net = make_net(64)
    h = training(net, (train[0][:200], train[1][:200]), b, 40, 0.3)
    net.eval()
    with torch.no_grad():
        now = F.cross_entropy(net(b[0]), b[1]).item()
    assert abs(now - min(v for _, v in h)) < 1e-4, "at the end, the network doesn't have its best weights. Did they go on changing?"
    # And now for real
    torch.manual_seed(0)
    net = make_net(128, 0.2)
    h = training(net, train, val, 8, 0.1)
    with torch.no_grad():
        right = (net(val[0]).argmax(1) == val[1]).float().mean().item()
    return f"repaired: the training loss falls from {h[0][0]:.1f} to {h[-1][0]:.1f}\\nright on validation photos: {right:.0%}"''')

nb.text("## Part 3: Apply\n\nYou build a complete training, as you'll use it again and again. Paste the three outputs on the page, in the *Apply* stage.")
A1 = nb.problem("Milestone 1: One epoch, one examination", """
- `train_epoch(net, data, optimizer, batch, schedule=None, clip=None)`: one epoch in random order, in training mode. If `clip` is a number, limit the size of the whole slope to it. If there's a `schedule`, call `schedule.step()` after each step. Returns the mean loss over all the examples.
- `evaluate(net, data, batch=1000)`: in examination mode, without recording, in portions (the last one may be smaller). Returns a dictionary: `loss` (mean), `right` (share), and `found`: a list with the recall of each class, `0.0` for classes that don't appear. The number of classes is the width of the output. Afterwards, the network is in the same mode as before.
""", """def train_epoch(net, data, optimizer, batch, schedule=None, clip=None):
    # TODO
    pass


def evaluate(net, data, batch=1000):
    # TODO
    pass""", """def train_epoch(net, data, optimizer, batch, schedule=None, clip=None):
    X, y = data
    net.train()
    total = 0.0
    for j in torch.randperm(len(X)).split(batch):
        loss = F.cross_entropy(net(X[j]), y[j])
        optimizer.zero_grad()
        loss.backward()
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
        optimizer.step()
        if schedule is not None:
            schedule.step()
        total += loss.item() * len(j)
    return total / len(X)


@torch.no_grad()
def evaluate(net, data, batch=1000):
    X, y = data
    before = net.training
    net.eval()
    S = torch.cat([net(x) for x in X.split(batch)])
    net.train(before)
    guess = S.argmax(1)
    found = [(guess[y == k] == k).float().mean().item() if (y == k).any() else 0.0 for k in range(S.shape[1])]
    return {"loss": F.cross_entropy(S, y).item(), "right": (guess == y).float().mean().item(), "found": found}""", '''def check():
    torch.manual_seed(0)
    net, data = make_net(16, 0.5), (train[0][:130], train[1][:130])
    still = torch.optim.SGD(net.parameters(), lr=0.0)
    net.eval()
    sizes, modes = [], []
    def note(m, i, o):
        sizes.append(len(o))
        modes.append(m.training)
    hook = net.register_forward_hook(note)
    loss = train_epoch(net, data, still, 50)
    assert loss is not None, "train_epoch returns nothing yet"
    assert sizes == [50, 50, 30] and all(modes), "batches of 50, 50 and 30, in training mode"
    sizes.clear(); modes.clear()
    for mode in (True, False):
        net.train(mode)
        e = evaluate(net, data, 60)
        assert e is not None, "evaluate returns nothing yet"
        assert net.training == mode, "give the network back in the mode in which it was"
    assert sizes[:3] == [60, 60, 10] and not any(modes), "portions of 60, 60 and 10, in examination mode"
    hook.remove()
    net.eval()
    with torch.no_grad():
        S = net(data[0])
    assert abs(e["loss"] - F.cross_entropy(S, data[1]).item()) < 1e-4, "the mean loss isn't right. The last portion is smaller"
    assert abs(e["right"] - (S.argmax(1) == data[1]).float().mean().item()) < 1e-6
    shoes = data[1] >= 7
    f = evaluate(net, (data[0][shoes], data[1][shoes]))["found"]
    assert len(f) == 10 and all(isinstance(v, float) and v == v for v in f) and f[0] == 0.0, "found: ten ordinary numbers, and 0.0 for classes that don't appear"
    assert abs(f[9] - (S.argmax(1)[data[1] == 9] == 9).float().mean().item()) < 1e-6, "recall: of all the real boots, how many were found?"
    line = nn.Sequential(nn.Linear(784, 10))
    opt = torch.optim.SGD(line.parameters(), lr=1.0)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1 / (s + 1))
    start = [p.detach().clone() for p in line.parameters()]
    train_epoch(line, (data[0][:64], data[1][:64]), opt, 64, plan, 0.01)
    moved = math.sqrt(sum((a - b).pow(2).sum().item() for a, b in zip(line.parameters(), start)))
    assert abs(moved - 0.01) < 1e-4, f"with clip=0.01 and rate 1, one step has the length 0.01, and not {moved:.3f}"
    assert abs(plan.get_last_lr()[0] - 0.5) < 1e-6, "call schedule.step() after each step"
    ordinary = make_net(16)
    a, b = train_epoch(ordinary, data, torch.optim.SGD(ordinary.parameters(), lr=0.0), 50), evaluate(ordinary, data)["loss"]
    assert abs(a - b) < 1e-4, "with the rate 0, train_epoch and evaluate have to give the same loss. Is the small last batch counted correctly?"
    # And now for real: the simple model that you'll have to beat later
    torch.manual_seed(0)
    line = nn.Sequential(nn.Linear(784, 10))
    opt = torch.optim.AdamW(line.parameters(), lr=0.001)
    for _ in range(5):
        train_epoch(line, train, opt, 64)
    e = evaluate(line, val)
    worst = min(range(10), key=lambda k: e["found"][k])
    return f"a network without a hidden layer: {e['right']:.0%} right\\nhardest: {NAMES[worst]}, only {e['found'][worst]:.0%} found"''')
A2 = nb.problem("Milestone 2: Timetable and patience", """
- `timetable(step, steps, warm)`: the factor for the learning rate. In the steps `0 ... warm-1`, it rises in a straight line: `(step + 1) / warm`. Then it follows half a cosine from 1 down to 0, so that it would be exactly 0 at `step = steps`.
- `EarlyStopping(patience)` with two functions:
  - `update(value, net)`: is called after each epoch with the validation loss. A new lowest value: remember a **copy** of the weights. Returns `True` if there have now been `patience` epochs in a row without a new lowest value, and otherwise `False`.
  - `restore(net)`: gives the network the best weights back.
""", """def timetable(step, steps, warm):
    # TODO
    pass


class EarlyStopping:
    def __init__(self, patience):
        # TODO
        pass

    def update(self, value, net):
        # TODO
        pass

    def restore(self, net):
        # TODO
        pass""", """def timetable(step, steps, warm):
    if step < warm:
        return (step + 1) / warm
    return 0.5 * (1 + math.cos(math.pi * (step - warm) / (steps - warm)))


class EarlyStopping:
    def __init__(self, patience):
        self.patience, self.best, self.kept, self.bad = patience, math.inf, None, 0

    def update(self, value, net):
        if value < self.best:
            self.best, self.kept, self.bad = value, copy.deepcopy(net.state_dict()), 0
        else:
            self.bad += 1
        return self.bad >= self.patience

    def restore(self, net):
        net.load_state_dict(self.kept)""", '''def check():
    f = [timetable(s, 110, 10) for s in range(111)]
    assert f[0] is not None, "timetable returns nothing yet"
    assert abs(f[0] - 0.1) < 1e-9 and abs(f[9] - 1) < 1e-9, "warm-up: the first factor is 1/10, and the tenth one is 1"
    assert abs(f[10] - 1) < 1e-9 and abs(f[60] - 0.5) < 1e-9 and abs(f[110]) < 1e-9, "after the warm-up: half a cosine, in the middle 0.5, and 0 at the end"
    net, stop = nn.Linear(1, 1, bias=False), EarlyStopping(3)
    answers = []
    for value, weight in zip([5.0, 4.0, 4.5, 3.0, 3.5, 3.0, 3.2, 1.0], range(8)):
        with torch.no_grad():
            net.weight.fill_(float(weight))
        answers.append(stop.update(value, net))
        if answers[-1]:
            break
    assert answers[0] is not None, "update returns nothing yet"
    assert answers != [False, False, False, False, False, False, False, False], "three epochs in a row without an improvement: stop. The same value again is no improvement"
    assert answers == [False] * 6 + [True], f"these answers aren't right: {answers}. After a new lowest value, the patience begins anew"
    stop.restore(net)
    assert net.weight.item() != 6.0, "the remembered weights have gone on changing: make a copy"
    assert net.weight.item() == 3.0, "restore should bring back the weights with the lowest value"
    # And now for real: the timetable as a picture
    f = [timetable(s, 240, 24) for s in range(0, 240, 6)]
    rows = ["".join("#" if v * 6 > level + 0.5 else " " for v in f).rstrip() for level in range(5, -1, -1)]
    return "the learning rate over 240 steps:\\n" + "\\n".join(rows) + f"\\nhighest at step {max(range(240), key=lambda s: timetable(s, 240, 24))}, half at step {next(s for s in range(24, 240) if timetable(s, 240, 24) <= 0.5)}"''')
A3 = nb.problem("Milestone 3: Beat the simple model", """
- `fit(net, train, val, epochs, batch, rate)`: the whole training with your parts. AdamW (weight decay 0.01), your `timetable` with 10% of the steps as warm-up (at least 1), slopes limited to 1.0, and your `EarlyStopping` with patience 5. Returns a list with one pair per epoch: `(training loss, validation loss)`. At the end, the network has its best weights.
- `my_network()`: **your own idea.** Return a pair: a network (784 numbers in, 10 scores out), and a dictionary with the settings `epochs`, `batch` and `rate`.

For this, you get more photos: 20,000 for training, and 5,000 for validation. With these, the simple model without a hidden layer gets about 84% on the 10,000 test photos. Yours has to get **at least 86%**, with at most 1,000,000 weights. The test photos are only looked at *once*, at the very end. So try things out with `more_val`. (Careful: the small `val` from the first cell is now part of `more_train`. It can't judge anything any more!) (The check trains both models, and takes about a minute.)
""", """more_train, more_val, _ = fashion(20000, 5000)


def fit(net, train, val, epochs, batch, rate):
    # TODO
    pass


def my_network():
    # TODO: your own network, and your own settings
    return nn.Sequential(nn.Linear(784, 10)), {"epochs": 1, "batch": 64, "rate": 0.001}""", """more_train, more_val, _ = fashion(20000, 5000)


def fit(net, train, val, epochs, batch, rate):
    optimizer = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=0.01)
    steps = epochs * math.ceil(len(train[0]) / batch)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: timetable(s, steps, max(1, steps // 10)))
    stop, history = EarlyStopping(5), []
    for _ in range(epochs):
        loss = train_epoch(net, train, optimizer, batch, schedule, 1.0)
        history.append((loss, evaluate(net, val)["loss"]))
        if stop.update(history[-1][1], net):
            break
    stop.restore(net)
    return history


def my_network():
    net = nn.Sequential(nn.Linear(784, 512), nn.LayerNorm(512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 10))
    return net, {"epochs": 15, "batch": 64, "rate": 0.001}""", '''def check():
    torch.manual_seed(0)
    small, few = make_net(32), (train[0][:300], train[1][:300])
    h = fit(small, few, val, 60, 50, 0.01)
    assert h is not None, "fit returns nothing yet"
    assert len(h) < 60, "with only 300 photos, early stopping should have ended the training"
    assert len(h[0]) == 2 and h[-1][0] < h[0][0], "one pair per epoch, and the training loss should fall"
    lowest = min(v for _, v in h)
    assert abs(evaluate(small, val)["loss"] - lowest) < 1e-5, "at the end, the network doesn't have its best weights"
    assert len(h) - 1 - [v for _, v in h].index(lowest) == 5, "patience 5: stop after five epochs without a new lowest value"
    torch.manual_seed(0)
    net, settings = my_network()
    weights = sum(p.numel() for p in net.parameters())
    assert weights <= 1_000_000, f"{weights:,} weights are too many"
    fit(net, more_train, more_val, **settings)
    on_val = evaluate(net, more_val)["right"]
    assert on_val >= 0.86, f"{on_val:.1%} on the validation photos. That won't be enough for 86% in the test. Try more width, more epochs, dropout, or another learning rate"
    e = evaluate(net, test)
    assert e["right"] >= 0.86, f"{e['right']:.1%} on the test photos: not quite 86% yet"
    line = nn.Sequential(nn.Linear(784, 10))
    fit(line, more_train, more_val, 10, 64, 0.001)
    simple = evaluate(line, test)["right"]
    worst = min(range(10), key=lambda k: e["found"][k])
    return f"simple model: {simple:.0%}\\nyour network: {e['right']:.0%} right on 10,000 photos it has never seen\\nstill the hardest: {NAMES[worst]}"''')
nb.text("## Finished?\n\nPaste the three outputs on the page. If you like, go on: look at the worst mistakes of *your* network (lesson cell 12). And train with more photos: `fashion(50000, 10000)`. What brings more, a better network, or more data?")
nb.save()

# ---------------------------------------------------------------------------
# The table on the page: what does one mistake cost?
# ---------------------------------------------------------------------------
F, nn, make_net, (Xa, ya), (Xv, yv) = (nb.names[k] for k in ("F", "nn", "make_net", "train", "val"))


def one_mistake(bug="", drop=0.0, epochs=8):
    out = []
    for seed in range(3):
        torch.manual_seed(seed)
        net = make_net(128, drop)
        opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9)
        steps = epochs * 94
        plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / 75 if s < 75 else 0.5 * (1 + math.cos(math.pi * (s - 75) / (steps - 75))))
        for _ in range(epochs):
            net.train()
            for j in torch.randperm(6000).split(64):
                if bug == "step first" and net[0].weight.grad is not None:
                    opt.step()
                loss = F.cross_entropy(net(Xa[j]), ya[j])
                if bug != "no zero":
                    opt.zero_grad()
                loss.backward()
                if bug != "step first":
                    opt.step()
                if bug != "per epoch":
                    plan.step()
            if bug == "per epoch":
                plan.step()
        net.train(bug == "no eval")
        with torch.no_grad():
            out.append((net(Xv).argmax(1) == yv).float().mean().item())
    return f"{100 * sum(out) / 3:.0f}%"


COST = [["Everything right", one_mistake()], ["`zero_grad` forgotten", one_mistake("no zero")], ["`schedule.step()` once per epoch instead of once per step", one_mistake("per epoch")],
        ["Dropout 0.5, and examined with `eval()`", one_mistake(drop=0.5)], ["Dropout 0.5, and `eval()` forgotten", one_mistake("no eval", 0.5)]]
print("cost", *COST, sep="\n")
assert math.ceil(6000 / 64) == 94 and near((94 * 5 - 47) / 2, 211.5, 0.01) and near(math.sqrt(0.85 * 0.15 / 2000), 0.008, 0.0001) and near(math.sqrt(0.85 * 0.15 / 10000), 0.00357, 0.0001)
assert near(0.1 * 6 / 47, 0.0128, 0.0001)

TRACE = """examples = 6000
batch = 64
steps = examples // batch + 1
epochs = 8
total = steps * epochs
warm = total // 10
half = warm + (total - warm) // 2
last = examples - 93 * 64
mean = (93 * 64 * 0.5 + last * 0.8) / examples"""

CODE_MEAN = """import random
random.seed(1)
# A rare illness: 2,000 people, 1 in 20 is ill. A test finds 80% of the ill ones, and wrongly alarms 5% of the healthy ones
people = [random.random() < 0.05 for _ in range(2000)]
alarm = [random.random() < (0.8 if ill else 0.05) for ill in people]

def precision(t, g):                                       # of all the alarms: how many were right?
    alarms = sum(g)
    return sum(a and b for a, b in zip(t, g)) / alarms if alarms else 0.0

def accuracy(t, g): return sum(a == b for a, b in zip(t, g)) / len(t)

for name, f in (('accuracy ', accuracy), ('precision', precision)):
    parts = [f(people[a:a + 20], alarm[a:a + 20]) for a in range(0, 2000, 20)]
    print(f'{name}: all at once {f(people, alarm):.3f}   mean of 100 batches {sum(parts) / 100:.3f}')
print('So: collect the counts, and only divide at the very end.')"""

UNDERSTAND = [
    story("The Same Order, Every Evening", r"""
Every evening after closing time, Meena does the same thing. She tastes what's left in the pot. She writes a number between one and ten in a small book. Then she changes *one* thing for the next day, writes that down as well, and washes the spoon.

"Can't you remember that?" asks the niece.

"On Tuesday, yes," says Meena. "On Friday, I no longer know whether the good one was Tuesday or Wednesday."

The niece leafs through the book. In March, there's a nine. Since then, only sevens and eights.

"So March was better than today?"

"It was. And because it says here what I did in March, I can make it again tomorrow." She dries the spoon. "Most people get better for a while, and then worse, and they don't notice, because every day they only remember the day before."

"And why do you wash the spoon every time?"

"Because otherwise, I'd be tasting yesterday." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
You know all the parts: the network (C3.2), the data (C3.3), the optimizer, the timetable, the norm. This chapter is about the loop that holds them together. It's short, perhaps 30 lines. But nearly every training that goes wrong goes wrong *here*, and nearly always without an error message.

And from now on, we work with **real data**: photos from the catalogue of an online shop, called *Fashion-MNIST*. Ten kinds of clothes, 28 · 28 pixels. Six parts:

1. **One step:** four lines, and their order.
2. **One epoch and one examination:** two functions for life.
3. **What you measure:** more than one number.
4. **The additions:** timetable, seat belt, patience.
5. **The diary:** so that you know in a week what you did today.
6. **Judging honestly:** is it better than something simple?

You need C3.2, C3.3, C2.4 (timetables), C2.5 (early stopping) and B1.6 (recall and precision). A good place for a break is after part 3."""),
    C_DATA,
    worked("u-we-baseline", "First of all, something simple", [
        ("Guessing", "Ten classes, all about equally frequent: 10%."),
        ("The simplest method", "Calculate the average photo of each class. A new photo gets the class of the most similar average. 67%! No network, no training, three lines."),
        ("Without a hidden layer", "A single `Linear` layer gets about 82%. You'll measure that in Apply."),
        ("What does this tell you?", "A network that gets 70% here isn't a success. It would be worse than one single layer."),
        ("And at the top?", "Good networks with convolutions (the later part on computer vision) reach about 95% on these data. People about 84%! Shirts, pullovers and coats are hard to tell apart in 28 · 28 pixels."),
        ("So", "The interesting part lies between 82% and 95%. Every result only gets a meaning through such a scale.")],
        "Measure the simplest method FIRST. It takes five minutes, and without it you can't judge anything that comes later."),
    callout("u-step", "definition", "Part 1: One step", r"""
```
loss = loss_function(net(x), t)     # 1. forward: how wrong is it?
optimizer.zero_grad()               # 2. clear the old slopes
loss.backward()                     # 3. backward: who's to blame?
optimizer.step()                    # 4. change the weights
```

You may put line 2 anywhere, as long as it comes *after* the last `step()` and *before* `backward()`. Many people write it as the first line.

Who knows what? `loss` knows the calculation from which it was made. `backward()` walks back along it, and writes `.grad` into each weight. `optimizer` holds on to the same weights, and reads `.grad`. **The loss and the optimizer don't know each other.** The weights are where they meet."""),
    C_STEP,
    callout("u-two", "key-idea", "Part 2: Two functions for life", r"""
A training has two halves that differ in *everything*:

| | Training | Examination |
|---|---|---|
| Mode | `net.train()` | `net.eval()` |
| Slopes | yes | `torch.no_grad()` |
| Order | mixed | doesn't matter |
| Last small batch | may be dropped | never |
| Batch size | part of the learning | as large as fits |
| Weights | change | stay as they are |

So write two functions: `train_epoch` and `evaluate`. Each one sets *its own* mode in its first line. Then nobody can forget it.

**And where's the `DataLoader` from C3.3?** Our 6,000 photos are already in the memory, so `torch.randperm(len(X)).split(64)` is enough: it mixes and cuts. With files on the disk, you'd write `for x, t in loader:` instead. Everything inside the loop stays the same."""),
    C_FUNCTIONS,
    worked("u-we-curve", "Read the output", [
        ("Before the training", r"$2.33$, close to $\ln 10 = 2.30$ ✓ (C2.9)."),
        ("Epoch 1", r"Training $0.73$, validation $0.56$. Validation is *better*? The $0.73$ is the mean over the whole epoch, and at its beginning, the network knew nothing yet. The $0.56$ is measured at the end."),
        ("Epoch 4", r"$0.38$ and $0.45$. Now the order is the usual one."),
        ("Epoch 8", r"$0.29$ and $0.46$. Training goes on falling, and validation no longer does: learning by heart is beginning."),
        ("But the accuracy stays at 84%!", r"The loss also sees *how sure* the network is. It's getting surer, even where it's wrong. That costs a lot of loss, but hardly changes the number of mistakes."),
        ("Which one decides?", r"Stop by the loss: it notices it earlier, and is less jumpy. Report the accuracy, because people understand it.")],
        "Two numbers per epoch are the minimum. Three are better: training loss, validation loss, and the number that the customer cares about."),
    C_ITEM,
    worked("u-we-item", "Why does the memory fill up?", [
        ("A loss isn't an ordinary number", r"It's a tensor on which the whole calculation hangs, so that `backward()` can find its way: 11 steps here, and thousands in a large network."),
        ("`total = total + loss`", r"`total` is then the result of a calculation, too. It holds on to the first loss, the second one, the third one ... and to everything that hangs on them."),
        ("After 1,000 batches", r"1,000 calculations are kept. On a graphics card, this usually ends after a few minutes with *CUDA out of memory*, and nobody understands why, because the first 300 steps went well."),
        ("`loss.item()`", r"Takes out the bare number. The rest can be thrown away."),
        ("The same with lists", r"`history.append(loss)` has the same mistake. So does `outputs.append(net(x))` without `no_grad`."),
        ("And the price of `.item()`?", r"On a graphics card, the program has to wait for it until the card has finished calculating. So once per batch is fine, but not ten times (C3.6).")],
        "Memory that grows slowly with every step nearly always means: somebody is holding on to a loss."),
    quick("u-qc-mean", "Three batches with 64, 64 and 32 examples have the mean losses 0.5, 0.7 and 1.0. What's the mean loss over all the examples?", "0.68", r"$\frac{64 \cdot 0.5 + 64 \cdot 0.7 + 32 \cdot 1.0}{160} = \frac{108.8}{160}$. The simple mean would be 0.73."),
    C_MODE,
    compare("u-table-cost", "What does one single mistake cost? (real photos, 8 epochs, mean of 3 runs)", ["The training", "Right on validation photos"], COST),
    worked("u-we-cost", "Read the table", [
        ("None of the rows gave an error message", "Each of these programs runs through, and prints nice numbers."),
        ("`zero_grad` forgotten", "The slopes of all the steps so far add up. Together with momentum, the steps become gigantic. 13% is hardly better than guessing."),
        ("The timetable in the wrong place", "It thinks there are only 8 steps, and stays in the warm-up. So the learning rate remains at about a tenth, and the network simply learns more slowly. That's why so little is lost here. In a longer training, it would be more."),
        ("`eval()` forgotten", "The network is just as good as the one in the row above it. Only the *examination* is wrong. That's treacherous: you might throw away a good model."),
        ("How would you notice it?", "The first one at once. The other two only by measuring: with the learning rate per step, with a second examination of the same data, and with the size of the slopes.")],
        "The mistake that costs 70 points is harmless: somebody will look for it at once. The one that costs 2 points stays in the program for years."),
    callout("u-metrics", "key-idea", "Part 3: What do you measure?", r"""
"84% right" hides more than it shows. Always look at each class separately:

- The **[[confusion matrix]]**: rows are the truth, columns are the answer. On the diagonal stands what's right.
- **Recall**, row by row: of all the real shirts, how many were found?
- **Precision**, column by column: when it says "shirt", how often is that true?

**Count first, divide later.** Accuracy can be averaged over batches (weighted by size). Precision, recall and F1 *can't*! A batch without a single shirt has no precision for shirts at all. So collect the counts over the whole epoch, and only divide at the very end. You'll try this out in Reinforce."""),
    C_CONFUSION,
    worked("u-we-shirt", "The shirt problem", [
        ("All together", "84%. That sounds all right."),
        ("Boots", "98% found."),
        ("Shirts", "54% found. Nearly every second one is missed! Most of them are taken for T-shirts (44), coats (30) and pullovers (19)."),
        ("Is that bad?", "It depends. In a shop where customers search for shirts, yes. If the goal is only *upper body or shoes*, not at all: nearly all the mistakes stay within the upper body."),
        ("What can be done?", "Larger photos, more shirts in the training, or a network that recognises small shapes such as collars and buttons (the later part on computer vision). Training for longer doesn't help."),
        ("And maybe", "ask whether a human could tell them apart in this size. If not, the limit isn't in the network.")],
        "Ask after every training: which class is the worst, and what is it mistaken for? The answer usually tells you the next step."),
    callout("u-extras", "definition", "Part 4: Timetable, seat belt, patience", r"""
Three additions, and for each one it matters *where* it stands:

```
loss.backward()
size = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)    # after backward, before step
optimizer.step()
schedule.step()                                                 # after step, once per BATCH
```

**[[gradient clipping]]** limits the size of the whole slope. The direction stays, and only the length becomes smaller (C2.4). It's a seat belt: usually, you don't notice it. And it returns the size *before* the clipping, so it's also a measuring device.

**The timetable** usually counts steps. Exceptions are timetables that wait for the validation loss (`ReduceLROnPlateau`): these are called once per *epoch*, with the loss as an argument."""),
    C_SCHEDULE,
    worked("u-we-schedule", "Work out the timetable", [
        ("The plan", r"$6{,}000$ photos, batch 64: $94$ steps per epoch. Five epochs: $470$ steps. Warm-up: $47$ steps, highest rate $0.1$."),
        ("After epoch 1", r"Step $94$. Since the warm-up, $47$ of $423$ steps have passed: $0.1 \cdot \frac{1 + \cos(\pi \cdot 0.111)}{2} = 0.097$ ✓."),
        ("At the end", r"$0$ ✓."),
        ("And with the mistake?", r"`schedule.step()` is called only 5 times. So at the end, it's at step 5: $0.1 \cdot \frac{6}{47} = 0.0128$. The network has never seen the real rate."),
        ("How do you find this?", r"Write `schedule.get_last_lr()[0]` into the diary, once per epoch. One look is enough."),
        ("A test without training", r"Run through the whole plan with an optimizer that only holds one single number, as in the cell above. Takes a hundredth of a second.")],
        "Draw every timetable before you use it. Most mistakes can be seen at once in the picture."),
    C_CLIP,
    C_STOP,
    worked("u-we-clip", "What exactly does the clipping do?", [
        ("Two weights", r"The slopes are $3$ and $4$. The size of both together: $\sqrt{9 + 16} = 5$."),
        ("The limit is 1", r"Factor $\frac15$. New slopes: $0.6$ and $0.8$. Size: $1$ ✓."),
        ("The direction", r"$3 : 4$ before, and $0.6 : 0.8$ afterwards. The same."),
        ("Our broken photo", r"Size $203$ instead of $2$. Without a belt, this single step would be 100 times as long as usual, and the work of many epochs would be lost."),
        ("And if the size is always above the limit?", r"Then *every* step has the same length, and the belt has become the brake. Look at the usual size for an epoch, and choose the limit a little above it."),
        ("With Adam", r"Adam divides by the usual size anyway (C2.3). Clipping still helps there, because a giant slope would spoil the averages for a long time.")],
        "Clip by the size of everything together, and not each number separately. Otherwise the direction changes."),
    callout("u-finder", "note", "Which learning rate?", r"""
It's the most important setting of all, and there's a trick to find it in one minute: train for a few hundred steps, and make the rate a little larger *with every step*, from far too small to far too large. Draw the loss.

- At first, nothing happens.
- Then it falls steeply: this is where the network likes it.
- Then it stops falling, and finally it explodes.

*Begin* with about a tenth of the value at the lowest point, and also try a third of it and three times as much. The tenth is only a rule of thumb: the best rate depends on the network, the optimizer, the batch size and the timetable. This is called the *learning rate finder*. It isn't perfect, but it's far better than guessing. Afterwards, create the network *and the optimizer* anew: the network is broken after the test, and the optimizer still remembers the wild slopes."""),
    C_FINDER,
    callout("u-diary", "key-idea", "Part 5: The diary", r"""
After three days, you have twelve trainings, and a good result. Which settings was that with? Write down for each training, *automatically*:

1. **All the settings,** including the random start.
2. **The state of the program** (the git commit) and of the data.
3. **One line per epoch:** both losses, the accuracy, the learning rate, the largest slope, the time.
4. **The best weights,** with a name that belongs to the diary.

A text file with one line per epoch is enough to start with. Tools such as TensorBoard, MLflow or Weights & Biases draw the curves for you and compare trainings.

And one sentence that no tool writes for you: **why did you try this?** *"Run 7: more dropout, because in run 6 validation rose from epoch 5."*"""),
    callout("u-honest", "key-idea", "Part 6: Judging honestly", r"""
**Three kinds of data, three tasks:**

- *Training:* the network learns from it.
- *Validation:* **you** learn from it: when to stop, which settings, which network.
- *Test:* nobody learns from it. It's used once, at the very end.

Every time you choose something with the help of the validation data, you fit yourself to it a little. After a hundred attempts, the best validation result is *too good*. That's what the test data are for. And if you look at the test data ten times, they've become validation data, too.

**Then compare** with the simple model, with the same data and the same test. If your network is better by 0.5 points and costs 100 times as much, the simple model has won."""),
    worked("u-we-inside", "94%, and nobody cheated", [
        ("A true story", "It happened while this chapter was being written. We trained with 20,000 photos, and examined the network with the 2,000 validation photos from the beginning."),
        ("The result", "94%! On the test photos, the same network got 87.6%."),
        ("What was wrong?", "The 2,000 photos had been numbers 6,000 to 8,000. In the *larger* training set, numbers 0 to 20,000, they were included. The network had seen them."),
        ("Why did nobody notice?", "No error message, and a wonderful number. Only the comparison with the test gave it away: 6 points of difference is far more than chance."),
        ("The protection", "Whenever you change the training data, cut the validation data anew as well. Or keep lists of numbers, and check: `assert not set(a) & set(b)`."),
        ("In Apply", "You'll be given exactly this situation: `val` and `more_val`. Take the right one.")],
        "If a result is better than you expected, look for the leak first. Experienced people do this automatically."),
    worked("u-we-noise", "How exact is 84%?", [
        ("2,000 validation photos", r"The standard error: $\sqrt{\frac{0.85 \cdot 0.15}{2000}} = 0.8$ points (A5.9). The true value lies with about 95% certainty within *twice* this: $85\% \pm 1.6$ points."),
        ("So", r"84% and 85% can't be told apart with these data. For a fair comparison, you'd need a difference of about 2 points."),
        ("10,000 test photos", r"$0.36$ points. Much more exact."),
        ("And the random start?", r"Our network for Apply, with five different starts: between $87.5\%$ and $87.9\%$."),
        ("The simple model", r"Between $83.8\%$ and $84.0\%$. The distance of nearly 4 points is ten times larger than both kinds of chance. *This* is a real improvement.")],
        "Write a result as 87.6% ± 0.7% (95% range), and not as 87.62%. And remember: this range doesn't know that you may have chosen the best of many attempts."),
    fill("u-fill", "Plan a training", [
        ("20,000 photos, batch size 64. How many steps does one epoch have (the small batch at the end counts)?", "313"), ("15 epochs: how many steps altogether?", "4695"), ("10% of them for the warm-up (round down).", "469"), ("One step takes 2 ms. How many seconds does the whole training take? (1 decimal)", "9.4"), ("You want to try 20 settings with 3 random starts each. How many minutes is that? (round to a whole number)", "9")],
        "Always calculate the last line before you start. With a large network, the 9 minutes become 9 weeks, and then you plan differently."),
    pitfall("u-pitfall-best", "My validation accuracy was 86.1% in epoch 7 and 85.2% at the end. In the report, I'll write 86.1%.", "Only if you also *deliver* the network from epoch 7. That's what the copy of the best weights is for. And even then, 86.1% is a little too good: you chose the epoch *because* its number was the highest, and part of that was luck. So deliver the network from epoch 7, examine it once on the test data, and write down this number. It will usually be a little lower. That isn't a failure, but the truth."),
    counter("u-counter", "Do you have to write the loop yourself?",
            "There are finished trainers such as PyTorch Lightning or the Hugging Face Trainer. Writing your own loop is a waste of time.",
            "For a standard task, they're a good choice: multiple graphics cards, saving, half precision, all of it is built in and tested. But they hide exactly the lines in which the mistakes happen. If something goes wrong, you have to know what happens inside. And as soon as your task is unusual (two networks that learn against each other, a loss with its own rules), you fight against the tool. Most experts can do both: they write a loop in ten minutes, and use a trainer when it fits. In job interviews, by the way, you'll be asked to write the loop on a whiteboard."),
    compare("u-table-first", "First aid", ["What you see", "Look here first"], [
        ["The memory grows with each step", "`total += loss` without `.item()`; lists with outputs"], ["Validation different each time", "`eval()` forgotten"], ["Good at first, then worse from epoch 2 on", "After the examination, `net.train()` is missing"], ["The loss falls, and suddenly jumps up", "One bad batch: clip the slopes, and look at this batch"],
        ["Learns, but much too slowly", "Look at the learning rate: is the timetable called per step?"], ["`nan`", "Rate too large, or `nan` in the data (C2.9)"], ["Good on validation, bad in the test", "Chosen too often with the same validation data, or a different origin"]]),
    deeper("u-deeper", "Averaged weights, seeds, and comparing settings fairly", r"""
**Averaging the weights.** Instead of the last weights, take a sliding average over the last steps: $\bar w \leftarrow 0.999\,\bar w + 0.001\,w$. This *exponential moving average* (EMA) is often a little better and much calmer than the weights themselves, and it costs only a second copy. Image generators nearly always use it. In PyTorch: `torch.optim.swa_utils.AveragedModel`.

**Searching for settings.** Trying them out on a grid wastes a lot: if only the learning rate matters, a grid with 3 · 3 points only tests three different rates. Nine *random* points test nine. Draw the rate on a logarithmic scale: $10^{u}$ with $u$ between $-4$ and $-1$. Better still: start many, and stop the bad ones early (*successive halving*).

**Fair comparison.** If you've tried 50 settings for your method, and only the default ones for the old one, you haven't compared two methods, but two amounts of work. Both get the same number of attempts.

**Evaluating with an average over several starts.** Report the mean and the spread over at least three random starts. In many papers, the spread is larger than the claimed improvement.

**Several networks together.** Train five with different starts, and average their probabilities. That's nearly always 1 to 2 points better, and it also tells you something: where the five disagree, you shouldn't trust any of them.

**Closures, and optimizers that look twice.** `LBFGS` needs the loss several times per step. That's why `optimizer.step(closure)` can take a function. You'll rarely need it, but now you know why the argument exists."""),
    summary(["One step: forward, zero_grad, backward, step. The loss and the optimizer only meet in the weights.", "Training and examination are two functions. Each one sets its own mode.", "Add up loss.item() times the size of the batch. Never hold on to the loss itself.", "Look at each class separately. Collect counts, and divide at the end.",
             "Clipping comes between backward and step, and the timetable after each step.", "Keep a copy of the best weights, and a diary with all the settings.", "Measure a simple model first. The test data are used once, at the very end."],
            [r"\bar L = \frac{1}{n}\sum_b n_b L_b", r"\sigma = \sqrt{\tfrac{p(1 - p)}{n}}"]),
]

REINFORCE = ([
    trace_block("r-trace", "The numbers of a training", TRACE, ["The training photos.", "The batch size.", "93 full ones, and a small one.", "Eight epochs.", "All the steps.", "10% warm-up.", "At this step, the cosine is at one half.", "The size of the small batch.", "Loss 0.5 in the full batches, and 0.8 in the small one: it hardly counts."], [(2, "steps"), (4, "total"), (7, "last")]),
    runnable("r-code-mean", "What can you average over batches, and what not? (runs here)", CODE_MEAN, ()),
    C_WORK,
    C_WORST,
    spot("Find the flaw", ["We split off 2,000 photos for validation, and never train on them.", "After each epoch, we keep a copy of the weights if the validation loss is lower than ever.", "We try 60 different settings, and report the best validation accuracy, 91.3%, as the result on new photos.", "The settings of all 60 attempts are written down in a diary."], 2,
         "91.3% is the best of 60 attempts on the same 2,000 photos. Part of it is luck. Choosing like this is fine, but for the report you need photos that weren't used for choosing: the test data, exactly once."),
    matching("Where does it belong?", [("net.train()", "the first line of the training epoch"), ("clip_grad_norm_", "between backward and step"), ("schedule.step()", "after every optimizer step"), ("copy.deepcopy(state_dict)", "after the examination, if it was the best so far"), ("the test data", "once, after everything else")],
             "If you know this order by heart, you can write a training loop on any whiteboard."),
    cards([("The four lines of a step?", "forward, zero_grad, backward, step."), ("Why .item()?", "Otherwise you hold on to the whole calculation, and the memory fills up."), ("What do you get from clip_grad_norm_?", "The size of the slope before the clipping."), ("How often do you call schedule.step()?", "Usually once per batch."),
           ("Can precision be averaged over batches?", "No. Collect the counts, and divide at the end."), ("What are validation data for?", "For you: when to stop, and which settings."), ("And test data?", "For a single, final judgement."), ("What do you measure before the first network?", "The simplest method.")]),
    explain("In 3–5 sentences, explain to a friend why training and examination need two different functions.", "During the training, the network should be made to work hard: dropout is switched on, the order is mixed, and after each batch, the weights are changed. In the examination, we want to know how good it really is. So dropout has to be off, the weights mustn't change, and no slopes have to be recorded, which saves memory. All the examples have to be counted, including the last small batch. If you mix the two up, there's no error message, but the results are wrong or differ each time.",
            ["Dropout and norms behave differently (train/eval)", "In the examination, the weights don't change, and no slopes are needed", "Every example counts exactly once", "Mixing them up gives wrong results without an error message"]),
], practices([
    ("calculator", r"A training has 48,000 examples, batch size 128, 20 epochs, 5% warm-up, highest rate 0.004. (a) How many steps are there altogether? (b) How large is the rate in the 100th step (number 99, counted from 0)? (c) And exactly in the middle between the end of the warm-up and the end of the training? (d) Somebody calls `schedule.step()` only once per epoch. What's the highest rate that's ever reached?",
     r"""**(a)** $48{,}000 / 128 = 375$ steps per epoch, $7{,}500$ altogether.

**(b)** The warm-up lasts $375$ steps. Step number 99: $0.004 \cdot \frac{100}{375} = 0.00107$.

**(c)** Half a cosine in the middle: factor $0.5$, so $0.002$.

**(d)** After 20 calls, the timetable is at step 20. The last epoch is trained with step number 19: $0.004 \cdot \frac{20}{375} = 0.00021$. That's 19 times too small. The network learns, but terribly slowly, and everyone believes that the data are difficult."""),
    ("help", "A colleague asks you to look at this loop. It runs, but the results are bad, and after an hour the memory is full. Find everything that's wrong, explain what each mistake causes, and write the loop correctly.\n\n```\nbest = 0\nfor epoch in range(50):\n    for x, y in train_loader:\n        out = net(x)\n        loss = loss_fn(out, y)\n        loss.backward()\n        optimizer.step()\n        losses.append(loss)\n    net.eval()\n    for x, y in test_loader:\n        acc = (net(x).argmax(1) == y).float().mean()\n    if acc > best:\n        best = acc\n        best_weights = net.state_dict()\n    schedule.step()\n```",
     r"""**What's wrong:**

1. **`optimizer.zero_grad()` is missing.** The slopes of all the batches add up, and the steps become larger and larger in the wrong direction.
2. **`losses.append(loss)`** holds on to the calculation of each batch. → The full memory. `loss.item()`.
3. **`net.train()` is missing** at the beginning of the epoch. From the second epoch on, the network is in examination mode: dropout is off.
4. **`torch.no_grad()` is missing** in the examination: slow, and needs more memory.
5. **`acc` is overwritten in each batch.** At the end, only the accuracy of the *last* batch remains, perhaps of 16 examples! This is the worst mistake, because it decides which weights are kept.
6. **`best_weights = net.state_dict()`** is no copy. At the end, they're the last weights.
7. **The choice is made with the test data.** For this, there should be separate validation data.
8. **`schedule.step()`** per epoch may be right or wrong, depending on the timetable. I'd ask.

**Correct:**

```
best = float("inf")
for epoch in range(50):
    net.train()
    total = 0.0
    for x, y in train_loader:
        loss = loss_fn(net(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        total += loss.item() * len(x)
    net.eval()
    val, right, n = 0.0, 0, 0
    with torch.no_grad():
        for x, y in val_loader:
            out = net(x)
            val += loss_fn(out, y).item() * len(x)
            right += (out.argmax(1) == y).sum().item()
            n += len(x)
    if val / n < best:
        best, best_weights = val / n, copy.deepcopy(net.state_dict())
net.load_state_dict(best_weights)
```

And then once, at the very end: the test data."""),
    ("help", "Your network for shop photos gets 88% in the test. The boss asks: *\"Is that good?\"* Prepare an answer: which four comparisons or numbers would you bring, and why is 88% alone no answer? What would you suggest for shirts, of which only 65% are found?",
     r"""**Why 88% alone says nothing:** with two equally frequent classes, it would be mediocre, and with ten, it's quite good. If 88% of all the photos showed T-shirts, it would be worthless.

**My four comparisons:**

1. **Against the simplest method.** Guessing 10%, the most similar average photo 67%, one single layer 84%. So the network brings 4 points, and avoids a quarter of the remaining mistakes ($16\% \to 12\%$). That's honest: a large part of the work is done by the simple model.
2. **Against humans.** Let two colleagues label 200 photos in the same size. If they get 84%, the network is already better, and the limit lies in the small photos.
3. **Each class separately.** Boots 97%, shirts 65%. An average hides the one class that will lead to complaints.
4. **What does a mistake cost?** If a shirt is found under "T-shirts", that's hardly bad. A bag under "sandals" is embarrassing. I'd count both kinds separately.

**For the shirts, in this order:**

- *Look at it:* 50 wrongly sorted shirts. Are the labels right at all? What do they have in common?
- *Larger photos.* In 28 · 28 pixels, you can hardly see a collar. The shop surely has the originals.
- *Ask the customer differently:* if the network isn't sure (say, shirt 48%, T-shirt 45%), put the photo into both categories, or show it to a human. If the 10% least certain photos are checked by hand, the accuracy of the rest is usually far above 90%.
- *Only then* a larger network, one with convolutions.

**One sentence for the boss:** *"For shoes, bags and trousers, it can run on its own. For upper body clothes, somebody should look at the uncertain ones for now, that's about 300 photos a day. With larger photos, I expect we can get rid of that, too."*

That's an answer with which he can decide something. 88% isn't."""),
    ("help", "**An open problem. There's no recipe this time.** Your team has a computer with one graphics card for a week, 168 hours. One training takes 2 hours. You have 12 ideas that might improve the network. How do you spend the week? Which decisions do you make on the first day, and how do you avoid fooling yourselves at the end?",
     r"""There isn't only one right answer. A good one contains these thoughts:

**The calculation:** 168 hours are 84 trainings. 12 ideas with 3 random starts each are already 36, *without* any combination, and without tuning. So it isn't enough to simply try out everything.

**Day 1: make it cheaper before you start.**
- Can an idea also be judged with a *tenth* of the data, or after 15 minutes? I'd test this: two trainings that I know to be good and bad. Is the order already the right one after 15 minutes? If so, I have 600 small trainings instead of 84 large ones.
- The basis three times with different random starts. Now I know how large chance is. Without this number, I can't judge anything else. Suppose ±0.4 points.
- Write down what "better" means *before* we look at results: for example, *at least 0.8 points, in the mean of 3 starts.*
- Lock away the test data. Somebody who isn't involved keeps the key.

**Days 2 to 4: the ideas.**
- Order them by *expected benefit per hour*, and not by how interesting they are. First, whatever concerns the data: more, cleaner, better augmentation. Then the learning rate. Then the architecture.
- Small trainings for all 12. Cut the worst half. The rest with more data. Again cut half.
- Always *one* idea against the basis. Write down the reason in the diary, and the expectation: *"I expect +1, because ..."* You learn the most when you were wrong.

**Day 5: combine.** The two or three winners together. Often, 1 + 1 isn't 2: both may cure the same illness. And adapt the learning rate once more, because what's best has probably shifted.

**Day 6:** the final version and the *basis*, both three times, full length. Both with the same effort for tuning!

**Day 7: stop.** Open the test data. Once. Write the report, also with what did *not* work: that will save the next team a week.

**How we don't fool ourselves:**
- With 12 ideas and 600 trainings, something will look good by chance. That's why the last comparison is made with fresh random starts, and then with the test data.
- If the result in the test is 1 point lower than in the validation: that's normal, and is written down like that.
- If it turns out that the basis was just as good: that's a result, too. Then we deliver the basis. It's simpler.

**And leave room:** I'd only plan 120 of the 168 hours. Something always goes wrong: the computer restarts, or a mistake is found in the program on day 3, and everything before it has to be done again.

If you measured chance first, and wrote down the rule before you saw the results, you've understood more than most people who work with such computers every day."""),
]))

PRACTICE = (maths([
    (r"12,000 examples, batch size 100, 25 epochs. How many steps are there altogether?", "3000", 0.001, r"$120 \cdot 25$"),
    (r"The losses of two batches are $0.4$ (100 examples) and $0.9$ (25 examples). What's the mean over all the examples?", "0.5", 0.001, r"$\frac{40 + 22.5}{125}$"),
    (r"The slope has the size 8, and `max_norm` is 2. By which factor is each slope multiplied?", "0.25", 0.0001, r"$\frac28$: the direction stays"),
    (r"Of 50 real coats, 40 are called a coat, and altogether the network says *coat* 64 times. What's the precision?", "0.625", 0.0001, r"$\frac{40}{64}$"),
    (r"And the recall?", "0.8", 0.0001, r"$\frac{40}{50}$"),
    (r"1,000 steps, 100 of them warm-up, highest rate $0.01$. What's the rate at step 550?", "0.005", 0.00001, r"Exactly in the middle of the cosine: one half."),
    (r"The validation losses are $0.9, 0.7, 0.6, 0.65, 0.62, 0.58, 0.6, 0.61, 0.59$. With patience 3, after which epoch does the training stop? (count from 1)", "9", 0.001, "The lowest value is in epoch 6. Epochs 7, 8 and 9 don't beat it."),
    (r"2,500 test examples, 90% right. How large is the spread due to chance, in percentage points?", "0.6", 0.001, r"$\sqrt{\frac{0.9 \cdot 0.1}{2500}}$"),
    (r"The simple model makes 16% mistakes, and your network 12%. What share of the mistakes of the simple model is avoided, in per cent?", "25", 0.001, r"$\frac{16 - 12}{16}$"),
]), coding([
    ("This one runs here in the browser. Write the class `Mean` for losses: `add(value, n)` notes the mean `value` of a batch with `n` examples. `result()` returns the mean over all the examples so far (0.0 if there are none). `reset()` starts again from the beginning.",
     "class Mean:\n    def __init__(self):\n        # TODO\n        pass\n\n    def add(self, value, n):\n        # TODO\n        pass\n\n    def result(self):\n        # TODO\n        pass\n\n    def reset(self):\n        # TODO\n        pass\n\nm = Mean()\nm.add(0.4, 100)\nm.add(0.9, 25)\nprint(m.result())",
     "class Mean:\n    def __init__(self):\n        self.reset()\n\n    def add(self, value, n):\n        self.total += value * n\n        self.count += n\n\n    def result(self):\n        return self.total / self.count if self.count else 0.0\n\n    def reset(self):\n        self.total, self.count = 0.0, 0\n\nm = Mean()\nm.add(0.4, 100)\nm.add(0.9, 25)\nprint(m.result())",
     "_m = Mean()\nassert _m.result() is not None, 'result returns nothing yet'\nassert _m.result() == 0.0\n_m.add(0.4, 100); _m.add(0.9, 25)\nassert abs(_m.result() - 0.5) < 1e-9, 'weight each batch with its size'\n_m.reset(); _m.add(2, 3)\nassert _m.result() == 2, 'after reset, the old values must be forgotten'\n_a, _b = Mean(), Mean(); _a.add(1, 1)\nassert _b.result() == 0.0, 'two objects must not share their numbers'",
     ["Two numbers are enough: the sum of value times n, and the number of examples."]),
    ("Write `clip(slopes, limit)`: `slopes` is a list of lists (one per weight tensor). Calculate the size of *all* of them together. If it's larger than `limit`, multiply all of them by the same factor, so that the size is exactly `limit`. Return `(size before, new slopes)`.",
     "def clip(slopes, limit):\n    # TODO\n    return None, None\n\nprint(clip([[3.0], [4.0]], 1.0))",
     "def clip(slopes, limit):\n    size = sum(v * v for s in slopes for v in s) ** 0.5\n    factor = limit / size if size > limit else 1.0\n    return size, [[v * factor for v in s] for s in slopes]\n\nprint(clip([[3.0], [4.0]], 1.0))",
     "_s, _n = clip([[3.0], [4.0]], 1.0)\nassert _s is not None, 'nothing is calculated yet'\nassert abs(_s - 5) < 1e-9 and abs(_n[0][0] - 0.6) < 1e-9 and abs(_n[1][0] - 0.8) < 1e-9, 'one size for all of them together, and not one per list'\nassert clip([[0.3, 0.4]], 1.0)[1] == [[0.3, 0.4]], 'small slopes stay as they are'\nassert clip([[0.0]], 1.0) == (0.0, [[0.0]])",
     ["Root of the sum of all the squares, across all the lists.", "The factor is `limit / size`, but only if the size is larger than the limit."]),
    ("Write `best_run(diary)`: `diary` is a list of dictionaries with `name`, `epoch` and `val` (a loss). Return a pair: the name of the run with the lowest `val` of all, and in which epoch it was. Lines whose `val` is `nan` are to be ignored. If there's nothing left, return `(None, None)`.",
     "def best_run(diary):\n    # TODO\n    pass\n\nprint(best_run([{'name': 'a', 'epoch': 1, 'val': 0.9}, {'name': 'b', 'epoch': 1, 'val': 0.7}]))",
     "def best_run(diary):\n    good = [d for d in diary if d['val'] == d['val']]\n    if not good:\n        return None, None\n    top = min(good, key=lambda d: d['val'])\n    return top['name'], top['epoch']\n\nprint(best_run([{'name': 'a', 'epoch': 1, 'val': 0.9}, {'name': 'b', 'epoch': 1, 'val': 0.7}]))",
     "_n = float('nan')\nassert best_run([{'name': 'a', 'epoch': 1, 'val': 0.9}]) is not None, 'nothing is returned yet'\nassert tuple(best_run([{'name': 'a', 'epoch': 1, 'val': 0.9}, {'name': 'a', 'epoch': 2, 'val': 0.5}, {'name': 'b', 'epoch': 1, 'val': 0.7}])) == ('a', 2)\nassert tuple(best_run([{'name': 'x', 'epoch': 1, 'val': _n}, {'name': 'y', 'epoch': 3, 'val': 0.4}])) == ('y', 3), 'nan is neither larger nor smaller than anything: leave these lines out first'\nassert tuple(best_run([{'name': 'x', 'epoch': 1, 'val': _n}])) == (None, None)",
     ["`nan` is the only number that isn't equal to itself.", "`min(list, key=...)`"]),
    output_question("**In the notebook: Practice 1, *Who is mistaken for whom?*** Write `confusion` and `scores` there (the button *Open in Colab* is in the Understand stage, the problem is under *Part 2*). When the tests pass, they examine the simplest method on real photos. Paste this output here.", P1, "Practice 1",
                    ["`y * classes + guess` gives each pair its own number. Then count with `torch.bincount`.", "`clamp(min=1)` protects against dividing by 0."]),
    output_question("**In the notebook: Practice 2, *The training that nobody trusts*.** It contains several mistakes, and none of them gives an error message. Repair it. When the tests pass, it trains on the real photos. Paste this output here.", P2, "Practice 2",
                    ["Go through the loop line by line with the first-aid table from the Understand stage.", "What is mixed? What is cleared? What is copied? Which mode?"], allow={2: (82, 87)}),
]), concepts([
    ("Why is the training loss of the first epoch often higher than the validation loss?", ["Because the validation data are easier", "It's the mean over the epoch, at whose beginning the network knew nothing yet", "Because of a mistake", "Because the validation has more examples"], 1, "The validation is measured at the end of the epoch, when the network is already better. Dropout makes the difference even larger."),
    ("The validation loss rises from epoch 5, but the accuracy stays the same. What's happening?", ["The network is broken", "The learning rate is too small", "The labels are wrong", "The network is getting surer and surer, even where it's wrong"], 3, "The loss punishes sure mistakes heavily. The accuracy only counts right and wrong."),
    ("Which number belongs in the report to the customer?", ["The result on the test data, measured once, for the network that's delivered", "The best validation accuracy of all the attempts", "The training accuracy", "The result after the last epoch on the validation data"], 0, "All the other numbers were used in some way for choosing or for learning."),
]))

QUIZ = quiz([
    ("multi-select", "Coding", "What belongs in the function for the examination? Select all.", [0, 2, 3], "The weights must not change in the examination.", {"options": ["net.eval()", "optimizer.step()", "torch.no_grad()", "Counting the last, smaller batch correctly"]}),
    ("numerical", "Numerical", "9,000 examples, batch size 60, 10 epochs, 10% warm-up. How many steps does the warm-up last?", "150", r"$150 \cdot 10 = 1500$ steps, of which 10%.", {"tolerance": 0.001}),
    ("true-false", "Theory", "You can calculate the precision for each batch, and average these values at the end.", 1, "False: in a batch without any alarm, there is no precision. Collect the counts, and divide at the end.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", "The slopes of all the weights together have the size 20, and `max_norm=5`. One single slope is 4. How large is it after the clipping?", "1", r"$4 \cdot \frac{5}{20}$.", {"tolerance": 0.001}),
    ("mcq", "Practical", "The training is fine, but after about 400 steps the message *out of memory* appears each time. What's the first suspicion?", 2, "Then the calculation of each batch is kept, and the memory grows with every step.", {"options": ["The network is too large", "The batch is too large", "Losses or outputs are collected without .item() or no_grad", "The learning rate is too large"]}),
    ("numerical", "Numerical", "Of 80 real bags, 76 are found. What's the recall, in per cent?", "95", r"$\frac{76}{80}$.", {"tolerance": 0.001}),
    ("debugging", "Coding", "The validation accuracy jumps wildly from epoch to epoch. What's the mistake?", 1, "`right` is overwritten in every batch, so only the last batch counts.", {"code": "net.eval()\nwith torch.no_grad():\n    for x, y in val_loader:\n        right = (net(x).argmax(1) == y).float().mean().item()\nprint(epoch, right)", "options": ["net.eval() is in the wrong place", "Only the result of the last batch is left at the end", "argmax(1) has to be argmax(0)", "no_grad falsifies the predictions"]}),
    ("interpretation", "Practical", "Someone reports: *best of 200 settings: 90.4% on validation, 88.1% in the test*. What do you think of this?", 0, "With 200 attempts on the same data, the best one is always partly lucky. The test shows the truth.", {"options": ["Quite normal: the validation result was chosen, and the test result counts", "The test data are broken", "The network has to be trained for longer", "The 90.4% are the right result"]}),
    ("ordering", "Coding", "Bring the lines of a training step into the right order.", [2, 0, 3, 1], "Clip after backward and before step. The timetable comes at the end.", {"items": ["loss.backward()", "schedule.step()", "loss = ...; optimizer.zero_grad()", "clip_grad_norm_(...); optimizer.step()"]}),
    ("interview", "Coding", "An interviewer asks: *\"Write a PyTorch training loop on the whiteboard, and tell me what can go wrong.\"* Write it down, then tick the points you covered.",
     ["train() / eval() and no_grad() in the right places", "zero_grad, backward, step in the right order; loss.item()", "Loss and metrics weighted by batch size over the whole set", "Best weights as a deepcopy, chosen on validation; test data only at the end", "Extras: schedule per step, clipping between backward and step, seeds and logging"], "Speak while you write. For each line, name the mistake that happens without it. That shows more than a perfect loop learned by heart.", {}),
])

APPLY, SOLUTION = output_apply(r"""
**A complete training, and it has to beat something.** You write everything in the notebook, with real photos from an online shop. The tests are waiting there, too, and tell you what's still wrong.

When a milestone is right, your code is used for something real, and prints an **output**: the result of a simple model, a picture of your timetable, and the duel between the simple model and *your own* network. Copy the three outputs, paste them into the editor here, and run the tests. (Spaces and line breaks don't matter, and the percentages may be a little different for you.)

[Open the notebook in Colab](https://colab.research.google.com/github/yellowgram1543/VEXT/blob/master/notebooks/c3-4-the-training-loop.ipynb) (the milestones are under *Part 3: Apply*).

1. `train_epoch` and `evaluate`: two functions that you can take with you into every project.
2. `timetable` and `EarlyStopping`: the learning rate and the patience.
3. `fit` and `my_network`: **your own design** has to get at least 86% in the test. The simple model gets about 84%.

Before you start: what will you try first in milestone 3, and what do you expect from it? Write it into your plan, and compare afterwards.""", [A1, A2, A3], [
    ("One epoch, one examination", "The two halves of every training. Output: the simple model."), ("Timetable and patience", "Warm-up, cosine, and the best weights. Output: a picture."), ("Beat the simple model", "The whole training, with a network of your own. Output: the duel.")], allow={1: {0: (79, 85), 1: (30, 65)}, 3: {0: (82, 86), 1: (86, 100)}})
open(os.path.join(HERE, "solutions", SLUG + ".apply.py"), "w", encoding="utf-8").write("# The outputs that the notebook prints. The solutions of the milestones are in ../c3_4_loop.py\n" + SOLUTION)

write_chapter(MODULE, "pt-training-loop", SLUG, "The Training Loop", [
    ("epoch", "One pass through all the training examples."),
    ("baseline", "A simple method whose result you have to beat."),
    ("confusion matrix", "A table that shows how often each class is taken for each other one."),
    ("gradient clipping", "Limiting the size of the whole slope before the step."),
    ("early stopping", "Stopping when the validation loss hasn't improved for some time, and taking the best weights."),
    ("learning rate finder", "A short test in which the learning rate grows with every step, in order to find a good one."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, APPLY)
