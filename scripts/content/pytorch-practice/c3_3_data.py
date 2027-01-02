"""
Generates C3.3 "Datasets and DataLoaders" and its notebook notebooks/c3-3-datasets-and-dataloaders.ipynb (in our own words).

Run from the repo root (needs torch, numpy and scikit-learn):
    python3 scripts/content/pytorch-practice/c3_3_data.py
Check with scripts/content/verify_chapter.py (this doesn't need torch).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from chapter_kit import *  # noqa: E402,F403
from notebook_kit import Notebook, output_apply, output_question  # noqa: E402

import torch  # noqa: E402

MODULE, SLUG = "pytorch-practice", "03-datasets-and-dataloaders"
torch.set_num_threads(1)

nb = Notebook("c3-3-datasets-and-dataloaders", "C3.3 Datasets and DataLoaders", r"""
This notebook belongs to the VEXT chapter *Datasets and DataLoaders*. It has three parts:

1. **Lesson cells:** the programs from the page. Guess first, then run.
2. **Practice:** two problems with tests.
3. **Apply:** three milestones. At the end, your own pipeline feeds a network, from files on the disk to the finished result.

Run the first cell below before anything else. Your changes are only kept if you choose *File → Save a copy in Drive*.
""", """import math
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from torch.utils.data import DataLoader, Dataset, IterableDataset, Subset, TensorDataset, WeightedRandomSampler, get_worker_info


def make_folder():
    \"\"\"Writes 1,797 small pictures of digits to the disk, as you'd get them in real life: one folder per writer,
    the right answer in the file name (0123_7.npy is picture 123, a seven), and a few broken files among them.\"\"\"
    root = Path(tempfile.mkdtemp())
    X, y = load_digits(return_X_y=True)
    for i, (x, t) in enumerate(zip(X, y)):
        folder = root / f'writer_{i // 60:02d}'
        folder.mkdir(exist_ok=True)
        np.save(folder / f'{i:04d}_{t}.npy', x.reshape(8, 8).astype(np.uint8))
    for number in (200, 700, 1234):
        next(root.glob(f'writer_*/{number:04d}_*.npy')).write_bytes(b'')
    (root / 'notes.txt').write_text('scanned by the intern')
    return root


print('PyTorch', torch.__version__.split('+')[0])""")

nb.text("## Part 1: The lesson")
C_FIRST = nb.code("u-nb-first", "A dataset is two questions", """class Orders(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):                      # question 1: how many are there?
        return len(self.rows)

    def __getitem__(self, i):               # question 2: what does number i look like?
        km, price, late = self.rows[i]
        return torch.tensor([km, price]), torch.tensor(late)

data = Orders([(2.5, 120.0, 0), (7.1, 340.0, 1), (1.2, 80.0, 0), (9.8, 210.0, 1), (4.4, 150.0, 0)])
print('how many:', len(data))
x, t = data[1]
print('number 1:', [round(v, 1) for v in x.tolist()], '->', t.item())
print('shapes  :', tuple(x.shape), tuple(t.shape))""", "`data[1]` calls `__getitem__(1)`. Does it return a batch, or a single example?")
C_LOADER = nb.code("u-nb-loader", "From single examples to batches", """X = torch.arange(20.0).reshape(10, 2)
t = torch.arange(10)
data = TensorDataset(X, t)                  # the ready-made dataset for tensors
for x, y in DataLoader(data, batch_size=4):
    print(tuple(x.shape), y.tolist())
loader = DataLoader(data, batch_size=4, drop_last=True)
print('with drop_last:', len(loader), 'batches,', sum(len(y) for _, y in loader), 'examples')""", "Ten examples in batches of four. How many batches are there, and how large is the last one?")
C_SHUFFLE = nb.code("u-nb-shuffle", "A new order in every epoch", """data = TensorDataset(torch.arange(8))
loader = DataLoader(data, batch_size=8, shuffle=True, generator=torch.Generator().manual_seed(0))
for epoch in range(3):
    for (numbers,) in loader:
        print('epoch', epoch, numbers.tolist(), '| sum', numbers.sum().item())
again = DataLoader(data, batch_size=8, shuffle=True, generator=torch.Generator().manual_seed(0))
first = next(iter(again))[0].tolist()
print('the same seed gives the same first epoch:', first == next(iter(DataLoader(data, batch_size=8, shuffle=True, generator=torch.Generator().manual_seed(0))))[0].tolist())""", "With `shuffle=True`: is each example drawn exactly once per epoch, or can one come twice?")
C_SORTED = nb.code("u-nb-sorted", "What happens if you forget to shuffle", """X, t = load_digits(return_X_y=True)
X, t = torch.tensor(X / 16, dtype=torch.float32), torch.tensor(t)
train, test = TensorDataset(X[:1200], t[:1200]), (X[1200:], t[1200:])
order = t[:1200].argsort()                  # the file is sorted: first all the zeros, then all the ones ...
by_digit = Subset(train, order.tolist())

def run(data, shuffle):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
    for epoch in range(10):
        for x, y in DataLoader(data, batch_size=32, shuffle=shuffle):
            loss = F.cross_entropy(net(x), y); optimizer.zero_grad(); loss.backward(); optimizer.step()
    guess = net(test[0]).argmax(1)
    return f'{(guess == test[1]).float().mean():.0%} right, says "9" {(guess == 9).float().mean():.0%} of the time'

print('sorted, not shuffled:', run(by_digit, False))
print('sorted, but shuffled:', run(by_digit, True))""", "The training data are sorted by digit, and the last batches only contain nines. What will the network say at the end?")
C_FILES = nb.code("u-nb-files", "Files that are only opened when they're needed", """opened = []

class Pictures(Dataset):
    def __init__(self, root):
        self.paths = sorted(Path(root).glob('writer_*/*.npy'))    # only the NAMES, no picture yet
        self.paths = [p for p in self.paths if p.stat().st_size > 0]     # leave out the empty files

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        path = self.paths[i]
        opened.append(path.name)
        x = torch.from_numpy(np.load(path)).float() / 16          # open it now
        return x, int(path.stem.split('_')[1])                    # 0123_7 -> 7

root = make_folder()
data = Pictures(root)
print('pictures:', len(data), '| files opened so far:', len(opened))
x, t = data[7]
print('number 7:', data.paths[7].name, tuple(x.shape), 'label', t, '| files opened:', len(opened))
x, t = next(iter(DataLoader(data, batch_size=64)))
print('one batch:', tuple(x.shape), t.dtype, '| files opened:', len(opened))""", "1,797 files, of which 3 are empty. How many pictures have been opened after creating the dataset? And after one batch of 64?")
C_TRANSFORM = nb.code("u-nb-transform", "Preparing and varying", """class Prepared(Dataset):
    def __init__(self, X, t, mean, std, shift=0):
        self.X, self.t, self.mean, self.std, self.shift = X, t, mean, std, shift

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = (self.X[i] - self.mean) / self.std                    # the same for everybody
        if self.shift:                                            # only for the training: a random shift
            dy, dx = torch.randint(-self.shift, self.shift + 1, (2,)).tolist()
            x = torch.roll(x, (dy, dx), dims=(0, 1))
        return x, self.t[i]

X, t = load_digits(return_X_y=True)
X, t = torch.tensor(X, dtype=torch.float32).reshape(-1, 8, 8), torch.tensor(t)
mean, std = X[:1200].mean(), X[:1200].std()                       # ONLY from the training data
train, test = Prepared(X[:1200], t[:1200], mean, std, shift=1), Prepared(X[1200:], t[1200:], mean, std)
print(f'mean {mean:.2f}, spread {std:.2f}')
print('training, 200 times number 0:', len({tuple(train[0][0].flatten().tolist()) for _ in range(200)}), 'different pictures')
print('test,     200 times number 0:', len({tuple(test[0][0].flatten().tolist()) for _ in range(200)}), 'picture')""", "A shift by −1, 0 or 1 in both directions. How many different versions of the same picture can there be?")
C_LEAK = nb.code("u-nb-leak", "The same person in both halves", """torch.manual_seed(0)
people, each = 100, 10                      # 100 people, 10 recordings of each
voice = torch.randn(people, 20)             # every person has a voice ...
ill = torch.randint(0, 2, (people,))        # ... and is ill or not. Here, the two have NOTHING to do with each other
X = (voice[:, None] + 0.3 * torch.randn(people, each, 20)).reshape(-1, 20)
t, person = ill.repeat_interleave(each), torch.arange(people).repeat_interleave(each)

def score(test):                            # says the same as the most similar recording in the training data
    near = torch.cdist(X[test], X[~test]).argmin(1)
    return (t[~test][near] == t[test]).float().mean().item()

by_recording = torch.rand(len(X)) < 0.2
by_person = torch.isin(person, torch.randperm(people)[:20])
print(f'split by recording: {score(by_recording):.0%} right')
print(f'split by person   : {score(by_person):.0%} right')""", "In these data, there's nothing to be found out: the voice says nothing about the illness. Which accuracy should come out?")
C_COLLATE = nb.code("u-nb-collate", "Sentences of different lengths", """from torch.nn.utils.rnn import pad_sequence
words = {'<pad>': 0, 'one': 1, 'chai': 2, 'please': 3, 'without': 4, 'sugar': 5}
sentences = ['one chai please', 'chai', 'one chai without sugar please']
data = [torch.tensor([words[w] for w in s.split()]) for s in sentences]      # a list is a dataset, too!
try:
    next(iter(DataLoader(data, batch_size=3)))
except RuntimeError as e:
    print('without help:', str(e)[:52], '...')

def collate(batch):                         # gets a LIST of examples, and makes one batch out of it
    lengths = torch.tensor([len(x) for x in batch])
    ids = pad_sequence(batch, batch_first=True, padding_value=0)
    mask = torch.arange(ids.shape[1]) < lengths[:, None]
    return ids, mask

ids, mask = next(iter(DataLoader(data, batch_size=3, collate_fn=collate)))
print(ids)
print('real words:', mask.sum().item(), 'of', mask.numel(), 'places')""", "Three sentences with 3, 1 and 5 words are to become one table. Which shape does it have, and how many places are empty?")
C_MASK = nb.code("u-nb-mask", "Empty places mustn't count", """ids = torch.tensor([[1, 2, 3, 0, 0], [2, 0, 0, 0, 0]])
mask = ids != 0
values = torch.tensor([[1.0, 2.0, 3.0, 9.0, 9.0], [4.0, 9.0, 9.0, 9.0, 9.0]])      # the 9s stand in empty places
print('ordinary mean:', values.mean(1).tolist())
print('with the mask:', ((values * mask).sum(1) / mask.sum(1)).tolist())
scores, target = torch.zeros(2, 5, 6), ids
print('loss over all the places :', round(F.cross_entropy(scores.flatten(0, 1), target.flatten(), reduction='sum').item(), 2))
print('loss, without empty ones :', round(F.cross_entropy(scores.flatten(0, 1), target.flatten(), reduction='sum', ignore_index=0).item(), 2))""", "The second sentence consists of a single word with the value 4. What's its mean, if you take all five places?")
C_SAMPLER = nb.code("u-nb-sampler", "Rare things, drawn more often", """torch.manual_seed(0)
t = torch.zeros(10_000, dtype=torch.long)
t[:200] = 1                                 # 2% fraud
data = TensorDataset(torch.arange(10_000), t)
ordinary = next(iter(DataLoader(data, batch_size=1000, shuffle=True)))[1]
weights = 1 / torch.bincount(t)[t].float()  # each class gets the same total weight
sampler = WeightedRandomSampler(weights, num_samples=10_000, replacement=True)
seen, frauds = [], 0
for i, y in DataLoader(data, batch_size=1000, sampler=sampler):
    seen += i.tolist(); frauds += y.sum().item()
print('ordinary batch: about', round(ordinary.float().mean().item(), 2), 'fraud')
print('with sampler  : about', round(frauds / 10_000, 1), 'fraud')
print('each fraud was seen about', round(frauds / 200), 'times')
print('normal cases that were never seen: about', round(1 - len({i for i in seen if i >= 200}) / 9800, 1))""", "2% of the payments are fraud. The sampler makes half of them out of this. How often does each single case of fraud appear per epoch, then?")
C_WORKERS = nb.code("u-nb-workers", "Helpers in the kitchen", """class Slow(Dataset):
    def __len__(self): return 64
    def __getitem__(self, i):
        time.sleep(0.02)                    # as if a large photo had to be opened
        return i

def seconds(**settings):
    start = time.perf_counter()
    order = [i for batch in DataLoader(Slow(), batch_size=8, **settings) for i in batch.tolist()]
    return time.perf_counter() - start, order == list(range(64))

alone, a = seconds()
helped, b = seconds(num_workers=4)
print('alone: at least 1.2 seconds?', alone > 1.2)
print('with 4 helpers: less than two thirds of the time?', helped < alone * 2 / 3)
print('the order is still right:', a and b)""", "64 pictures, 0.02 seconds each. How long does it take alone? And does the order get mixed up with four helpers?")
C_STREAM = nb.code("u-nb-stream", "A stream, and everybody reads all of it", """class Stream(IterableDataset):              # there's no number i here, only 'the next one, please'
    def __init__(self, n, share):
        self.n, self.share = n, share

    def __iter__(self):
        me = get_worker_info()              # None, if there are no helpers
        for i in range(self.n):
            if self.share and me is not None and i % me.num_workers != me.id:
                continue                    # this one belongs to another helper
            yield i

for share in (False, True):
    got = sorted(i for batch in DataLoader(Stream(6, share), batch_size=2, num_workers=2) for i in batch.tolist())
    print('shared out   ' if share else 'not shared out', got)""", "Two helpers read the same stream with six numbers. What arrives if nobody has told them how to share the work?")
C_TWINS = nb.code("u-nb-twins", "Helpers who roll the same dice", """class Noisy(Dataset):
    def __init__(self, own):
        self.rng, self.own = np.random.default_rng(0), own

    def __len__(self): return 8

    def __getitem__(self, i):
        if self.own:
            return torch.randint(0, 1000, ()).item()              # PyTorch's dice: different for each helper
        return int(self.rng.integers(0, 1000))                    # created once, and then COPIED to each helper

torch.manual_seed(0)
for own in (False, True):
    numbers = [v for batch in DataLoader(Noisy(own), batch_size=1, num_workers=4) for v in batch.tolist()]
    print('torch dice ' if own else 'copied dice', '->', len(set(numbers)), 'different numbers among', len(numbers))""", "Four helpers each get a copy of the same random generator. How many different numbers do you expect among the eight?")
C_MEMMAP = nb.code("u-nb-memmap", "A file larger than the memory", """path = Path(tempfile.mkdtemp()) / 'book.bin'
text = ('chai is ready. ' * 70_000).encode()
np.frombuffer(text, dtype=np.uint8).tofile(path)                  # one letter = one byte

class Windows(Dataset):
    def __init__(self, path, length):
        self.data, self.length = np.memmap(path, dtype=np.uint8, mode='r'), length     # opens the file, but doesn't read it

    def __len__(self):
        return len(self.data) - self.length

    def __getitem__(self, i):
        piece = torch.from_numpy(self.data[i:i + self.length + 1].astype(np.int64))     # only these few bytes are read
        return piece[:-1], piece[1:]        # the text, and the same text one place further on

data = Windows(path, 8)
x, y = data[5]
show = lambda v: repr(bytes(v.tolist()).decode())
print(f'{len(data):,} windows from a file of {path.stat().st_size / 1e6:.2f} MB')
print('read   :', show(x))
print('predict:', show(y))
xs, ys = next(iter(DataLoader(data, batch_size=32, sampler=torch.randint(0, len(data), (1000,)).tolist())))
print('one batch:', tuple(xs.shape), tuple(ys.shape))""", "A language model always has to predict the next letter. The file has 1,050,000 letters. How many windows of length 8 does it contain?")
C_WORK = nb.code("r-nb-work", "The way you'd do it at work: a check-up before the training", """def check_up(loader, classes, names=('inputs', 'labels')):
    seen, count, total, square, low, high, labels = 0, 0, 0.0, 0.0, math.inf, -math.inf, Counter()
    for x, y in loader:
        assert not torch.isnan(x).any(), 'there are nans in the data'
        seen += len(x); count += x.numel()
        total += x.sum(dtype=torch.float64).item(); square += x.pow(2).sum(dtype=torch.float64).item()
        low, high = min(low, x.min().item()), max(high, x.max().item())
        labels.update(y.tolist())
    mean = total / count
    print(f'{names[0]}: last batch {tuple(x.shape)}, {x.dtype}, from {low:.1f} to {high:.1f}')
    print(f'mean {mean:.3f}, spread {math.sqrt(square / count - mean ** 2):.3f}')
    print(f'{names[1]}: {y.dtype},', dict(sorted(labels.items())))
    missing = set(range(classes)) - set(labels)
    strange = set(labels) - set(range(classes))
    print('examples:', seen, '| missing classes:', missing or 'none', '| unknown classes:', strange or 'none')
    print('always guessing the most frequent one:', f'{max(labels.values()) / seen:.0%} right')

class Folder(Dataset):
    def __init__(self, root):
        self.paths = [p for p in sorted(root.glob('writer_*/*.npy')) if p.stat().st_size]
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        return torch.from_numpy(np.load(self.paths[i])).float(), int(self.paths[i].stem[-1])

data = Folder(make_folder())
check_up(DataLoader(data, batch_size=256), 10)
x, y = data[0]
print('\\n'.join(''.join(' .+#'[min(3, int(v / 4.1))] for v in row) for row in x), '\\nlabel:', y)""", "Before every training: run through all the data once, and have a look at one example. Which things would you check?")
C_BUCKET = nb.code("r-nb-bucket", "Less emptiness through sorting", """torch.manual_seed(0)
lengths = (torch.randn(6400) * 0.8 + 3).exp().clamp(1, 400).long()           # many short texts, and a few very long ones

def empty(batches):                         # the share of the places that are only filled up
    places = sum(len(b) * lengths[b].max().item() for b in batches)
    return 1 - lengths.sum().item() / places

mixed = torch.randperm(6400)
buckets = []
for part in mixed.split(1600):              # roughly sorted: take 1,600, sort them, and cut them into batches
    buckets += part[lengths[part].argsort()].split(32)
buckets = [buckets[i] for i in torch.randperm(len(buckets))]                 # and mix the batches
print(f'completely mixed : {empty(mixed.split(32)):.0%} empty')
print(f'roughly sorted   : {empty(buckets):.0%} empty')
print('every text exactly once:', torch.cat(buckets).sort().values.equal(torch.arange(6400)))
loader = DataLoader(TensorDataset(lengths), batch_sampler=[b.tolist() for b in buckets])     # finished lists of numbers
print('batches:', len(loader), '| lengths in the first one: from', min(next(iter(loader))[0]).item(), 'to', max(next(iter(loader))[0]).item())""", "In each batch, all the texts are filled up to the longest one. What share of the table is empty if short and long ones are mixed at random?")

# ---------------------------------------------------------------------------
# Practice and Apply in the notebook
# ---------------------------------------------------------------------------
nb.text("## Part 2: Practice\n\nWrite your solution, run the cell, and then run the check cell under it. When the tests pass, it prints an output. Paste it on the page, in the *Practice* stage.")
P1 = nb.problem("Practice 1: Windows over a row of numbers", """
Meena has written down for each day how many glasses of chai she sold. You want to predict a day from the days before it. Write the dataset `Days(values, past, ahead)`:

- `values` is a tensor with one number per day.
- Example `i` is a pair: the `past` days starting at day `i`, and as the target the day that lies `ahead` days after the last one of them. With `past=3, ahead=1`, example 0 is: days 0, 1, 2, and the target is day 3.
- `len` counts only the examples that fit in completely.
""", """class Days(Dataset):
    def __init__(self, values, past, ahead):
        # TODO
        pass

    def __len__(self):
        # TODO
        return 0

    def __getitem__(self, i):
        # TODO
        pass""", """class Days(Dataset):
    def __init__(self, values, past, ahead):
        self.values, self.past, self.ahead = values, past, ahead

    def __len__(self):
        return max(0, len(self.values) - self.past - self.ahead + 1)

    def __getitem__(self, i):
        return self.values[i:i + self.past], self.values[i + self.past + self.ahead - 1]""", '''def check():
    d = Days(torch.arange(10.0), 3, 1)
    assert len(d) == 7, f"10 days, 3 in the past and 1 ahead: 7 examples fit in, and not {len(d)}"
    assert d[0] is not None, "__getitem__ returns nothing yet"
    assert d[0][0].tolist() == [0, 1, 2] and d[0][1].item() == 3 and d[6][1].item() == 9
    e = Days(torch.arange(10.0), 2, 4)
    assert len(e) == 5 and e[0][1].item() == 5, "ahead=4: the fourth day after the last known one"
    assert len(Days(torch.arange(3.0), 3, 1)) == 0, "too short: no example, and not a negative number"
    # And now for real: 20 weeks. What predicts tomorrow better: today, or the same weekday last week?
    week = torch.tensor([80.0, 85, 90, 95, 120, 160, 40])
    glasses = week.repeat(20) + torch.arange(140) // 7
    x, y = next(iter(DataLoader(Days(glasses, 7, 1), batch_size=1000)))
    today, last_week = (x[:, -1] - y).abs().mean().item(), (x[:, 0] - y).abs().mean().item()
    return f"{len(x)} examples of 7 days each\\nlike today: wrong by {today:.1f} glasses\\nlike the same weekday last week: wrong by {last_week:.1f} glasses"''')
P2 = nb.problem("Practice 2: One batch out of sentences", """
Write `collate(batch)`: `batch` is a list of pairs `(ids, label)`. `ids` is a tensor of whole numbers, and each one has a different length. Return a dictionary:

- `ids`: a table with the shape (batch, longest length), filled up with 0 at the end,
- `mask`: the same shape, `True` where a real word stands. (Careful: the number 0 may also occur as a real word!)
- `labels`: a tensor with whole numbers.
""", """def collate(batch):
    # TODO
    pass""", """def collate(batch):
    ids, labels = zip(*batch)
    lengths = torch.tensor([len(x) for x in ids])
    table = torch.zeros(len(ids), int(lengths.max()), dtype=torch.long)
    for row, x in zip(table, ids):
        row[:len(x)] = x
    return {"ids": table, "mask": torch.arange(table.shape[1]) < lengths[:, None], "labels": torch.tensor(labels)}""", '''def check():
    b = collate([(torch.tensor([5, 0, 6]), 1), (torch.tensor([7]), 0)])
    assert b is not None, "collate returns nothing yet"
    assert b["ids"].tolist() == [[5, 0, 6], [7, 0, 0]], "fill up at the end, with 0"
    assert b["mask"].tolist() == [[True, True, True], [True, False, False]], "the 0 in the first sentence is a real word. So count the lengths, and don't ask whether it's 0"
    assert b["labels"].tolist() == [1, 0] and not b["labels"].is_floating_point()
    # And now for real: reviews of different lengths on their way through a loader
    letters = " abcdefghijklmnopqrstuvwxyz"
    reviews = [("the chai is wonderful", 1), ("cold", 0), ("never again", 0), ("best cardamom in town", 1)]
    data = [(torch.tensor([letters.index(c) for c in text]), good) for text, good in reviews]
    lines = []
    for b in DataLoader(data, batch_size=2, collate_fn=collate):
        lines.append(f"table {tuple(b['ids'].shape)}, empty places: {(~b['mask']).sum().item()}")
        for ids, mask, good in zip(b["ids"], b["mask"], b["labels"]):
            lines.append(("good: " if good else "bad: ") + "".join(letters[i] for i in ids[mask]))
    return "\\n".join(lines)''')

nb.text("## Part 3: Apply\n\nYou build a pipeline from the files on the disk to the finished batch, without `DataLoader`. Paste the three outputs on the page, in the *Apply* stage.")
A1 = nb.problem("Milestone 1: The folder", """
`make_folder()` (from the first cell) writes 1,797 pictures to the disk: `writer_03/0192_7.npy` is picture 192, a seven, written by writer 3. Three of the files are empty. Write the dataset `DigitFolder(root)`:

- `self.paths`: all the files `writer_*/*.npy`, sorted, without the empty ones. No picture is opened here!
- `self.writers`: a list of the same length with the folder name of each picture, such as `"writer_03"`.
- Example `i`: a pair of a float tensor with the shape **(1, 8, 8)**, divided by 16, and the label as an ordinary whole number.
""", """class DigitFolder(Dataset):
    def __init__(self, root):
        # TODO
        self.paths, self.writers = [], []

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        # TODO
        pass""", """class DigitFolder(Dataset):
    def __init__(self, root):
        self.paths = [p for p in sorted(Path(root).glob("writer_*/*.npy")) if p.stat().st_size > 0]
        self.writers = [p.parent.name for p in self.paths]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = torch.from_numpy(np.load(self.paths[i])).float() / 16
        return x[None], int(self.paths[i].stem.split("_")[1])""", '''def check():
    root = make_folder()
    count, real = [0], np.load
    def counting(*a, **k):
        count[0] += 1
        return real(*a, **k)
    np.load = counting
    try:
        data = DigitFolder(root)
        assert len(data) > 0, "no files found yet"
        assert len(data) == 1794, f"{len(data)} pictures: 1,797 minus the three empty files would be right"
        assert count[0] == 0, "don't open any pictures in __init__"
        x, t = data[0]
        assert count[0] == 1, "__getitem__ should open exactly one picture"
    finally:
        np.load = real
    assert tuple(x.shape) == (1, 8, 8) and x.dtype == torch.float32, f"expected (1, 8, 8) and float32, got {tuple(x.shape)} and {x.dtype}"
    assert 0 <= x.min() and 0.5 < x.max() <= 1, "divide by 16"
    assert type(t) is int and t == 0
    assert [Path(p).name[:4] for p in data.paths] == sorted(Path(p).name[:4] for p in data.paths), "sort the files"
    assert len(data.writers) == 1794 and data.writers[0] == "writer_00" and data.writers[-1] == "writer_29"
    # And now for real: an inventory
    labels = Counter(data[i][1] for i in range(len(data)))
    small = Counter(data.writers).most_common()
    shades = " .+#"
    i = 1000
    picture = "\\n".join("".join(shades[min(3, int(v * 3.9))] for v in row).rstrip() for row in data[i][0][0])
    print(picture + "\\n")
    return f"{len(data)} pictures by {len(set(data.writers))} writers\\nmost frequent digit: {labels.most_common(1)[0][0]} ({labels.most_common(1)[0][1]} times)\\nsmallest folder: {small[-1][1]} pictures\\npicture {i} is a {data[i][1]} by {data.writers[i]}"''')
A2 = nb.problem("Milestone 2: Your own DataLoader", """
Write `Loader(data, batch_size, shuffle=False, drop_last=False, collate=None, seed=0)`, without using `DataLoader`:

- `len(loader)`: the number of batches.
- `for batch in loader`: goes through all the examples once. With `shuffle=True` in a **new** order each time. But two loaders with the same seed give the same orders.
- Each batch is a list of examples that goes through `collate`. If `collate` is `None`, use `default_collate` (it's already imported in the cell).
- Examples are only fetched when their batch is due, and not all at the beginning.
""", """from torch.utils.data import default_collate


class Loader:
    def __init__(self, data, batch_size, shuffle=False, drop_last=False, collate=None, seed=0):
        # TODO
        pass

    def __len__(self):
        # TODO
        return 0

    def __iter__(self):
        # TODO: `yield` one batch after the other
        return iter([])""", """from torch.utils.data import default_collate


class Loader:
    def __init__(self, data, batch_size, shuffle=False, drop_last=False, collate=None, seed=0):
        self.data, self.batch_size, self.shuffle, self.drop_last = data, batch_size, shuffle, drop_last
        self.collate, self.dice = collate or default_collate, torch.Generator().manual_seed(seed)

    def __len__(self):
        full, rest = divmod(len(self.data), self.batch_size)
        return full + (rest > 0 and not self.drop_last)

    def __iter__(self):
        n = len(self.data)
        order = torch.randperm(n, generator=self.dice).tolist() if self.shuffle else list(range(n))
        for b in range(len(self)):
            yield self.collate([self.data[i] for i in order[b * self.batch_size:(b + 1) * self.batch_size]])""", '''def check():
    fetched = []
    class Ten(Dataset):
        def __len__(self): return 10
        def __getitem__(self, i):
            fetched.append(i)
            return torch.tensor([i, i]), i
    got = list(Loader(Ten(), 4))
    assert got, "no batches yet"
    assert [y.tolist() for _, y in got] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]] and tuple(got[0][0].shape) == (4, 2)
    assert len(Loader(Ten(), 4)) == 3 and len(Loader(Ten(), 4, drop_last=True)) == 2 and len(Loader(Ten(), 5)) == 2
    assert len(list(Loader(Ten(), 4, drop_last=True))) == 2, "drop_last: leave out the small batch at the end"
    fetched.clear()
    next(iter(Loader(Ten(), 3)))
    assert len(fetched) == 3, f"for one batch of 3, {len(fetched)} examples were fetched"
    numbers = lambda l: [i for _, y in l for i in y.tolist()]
    a, b = Loader(Ten(), 4, shuffle=True, seed=5), Loader(Ten(), 4, shuffle=True, seed=5)
    one, two = numbers(a), numbers(a)
    assert sorted(one) == sorted(two) == list(range(10)), "each example exactly once per epoch"
    assert one != two, "a new order in each epoch"
    assert one == numbers(b), "the same seed has to give the same order"
    assert one != list(range(10)) and numbers(Loader(Ten(), 4, shuffle=True, seed=6)) != one
    assert list(Loader([3, 1, 2], 2, collate=sum)) == [4, 2], "use collate, if there is one"
    # And now for real: a torn picture comes in mixed pieces
    picture = ["   ( ( (    ", "    ) ) )   ", " .--------. ", " |  CHAI  |]", " |        | ", " '--------' "]
    pieces = [(row, col, ord(c)) for row, line in enumerate(picture) for col, c in enumerate(line)]
    wall = [[" "] * 12 for _ in range(6)]
    batches = 0
    for rows, cols, codes in Loader(pieces, 7, shuffle=True, seed=1):
        batches += 1
        for r, c, v in zip(rows.tolist(), cols.tolist(), codes.tolist()):
            wall[r][c] = chr(v)
    return f"{batches} batches delivered {len(pieces)} pieces:\\n" + "\\n".join("".join(w).rstrip() for w in wall)''')
A3 = nb.problem("Milestone 3: The whole pipeline", """
- `split_by_writer(data, share, seed)`: two lists of numbers, `(train, test)`. Nobody may be in both! Take the writers' names once each, sorted. Mix them with `torch.randperm(how_many, generator=torch.Generator().manual_seed(seed))`. The first `round(share * how_many)` of them are for testing. Both lists are in ascending order.
- `statistics(loader)`: mean and standard deviation of *all* the input numbers, as two ordinary numbers, in a single pass. **The last batch is smaller**, so don't simply average the means of the batches. (Divide by the number, and not by the number minus 1.)
- `Prepared(data, numbers, mean, std, shift=0)`: a dataset that only contains the examples in `numbers`. It subtracts the mean and divides by the std. If `shift > 0`, it also shifts the picture by a random number of places between `-shift` and `shift`, down and to the right, with `torch.roll(x, (dy, dx), dims=(-2, -1))`.
""", """def split_by_writer(data, share, seed):
    # TODO
    pass


def statistics(loader):
    # TODO
    pass


class Prepared(Dataset):
    def __init__(self, data, numbers, mean, std, shift=0):
        # TODO
        pass

    def __len__(self):
        # TODO
        return 0

    def __getitem__(self, i):
        # TODO
        pass""", """def split_by_writer(data, share, seed):
    writers = sorted(set(data.writers))
    order = torch.randperm(len(writers), generator=torch.Generator().manual_seed(seed)).tolist()
    held_out = {writers[i] for i in order[:round(share * len(writers))]}
    train = [i for i, w in enumerate(data.writers) if w not in held_out]
    test = [i for i, w in enumerate(data.writers) if w in held_out]
    return train, test


def statistics(loader):
    count, total, square = 0, 0.0, 0.0
    for x, _ in loader:
        x = x.double()
        count, total, square = count + x.numel(), total + x.sum().item(), square + (x ** 2).sum().item()
    mean = total / count
    return mean, math.sqrt(square / count - mean ** 2)


class Prepared(Dataset):
    def __init__(self, data, numbers, mean, std, shift=0):
        self.data, self.numbers, self.mean, self.std, self.shift = data, numbers, mean, std, shift

    def __len__(self):
        return len(self.numbers)

    def __getitem__(self, i):
        x, t = self.data[self.numbers[i]]
        x = (x - self.mean) / self.std
        if self.shift:
            dy, dx = torch.randint(-self.shift, self.shift + 1, (2,)).tolist()
            x = torch.roll(x, (dy, dx), dims=(-2, -1))
        return x, t""", '''def check():
    data = DigitFolder(make_folder())
    parts = split_by_writer(data, 0.2, 0)
    assert parts is not None, "split_by_writer returns nothing yet"
    train, test = parts
    assert sorted(train + test) == list(range(len(data))) and train == sorted(train), "every picture exactly once, in ascending order"
    a, b = {data.writers[i] for i in train}, {data.writers[i] for i in test}
    assert not a & b, "some writers are in both halves"
    assert len(b) == 6, "20% of the 30 WRITERS, and not of the pictures"
    assert split_by_writer(data, 0.2, 1)[1] != test, "another seed, another split"
    odd = [(torch.tensor([[1.0, 2.0]]), 0), (torch.tensor([[3.0, 4.0]]), 0), (torch.tensor([[11.0, 15.0]]), 0)]
    s = statistics(Loader(odd, 2))
    assert s is not None, "statistics returns nothing yet"
    assert abs(s[0] - 6) < 1e-5, f"the mean of 1, 2, 3, 4, 11, 15 is 6, and not {s[0]:.2f}. Is the small last batch counted correctly?"
    assert abs(s[1] - math.sqrt(160 / 6)) < 1e-5, "the standard deviation isn't right"
    mean, std = statistics(Loader(Subset(data, train), 64))
    still, moving = Prepared(data, train, mean, std), Prepared(data, train, mean, std, shift=1)
    assert len(still) == len(train) and still[5] is not None
    assert torch.allclose(still[5][0], (data[train[5]][0] - mean) / std, atol=1e-5) and still[5][1] == data[train[5]][1], "number i of numbers, and not picture i"
    seen = {tuple(moving[5][0].flatten().tolist()) for _ in range(200)}
    assert len(seen) == 9, f"with shift=1 there are 9 different versions, and here {len(seen)} came out"
    # And now for real: your pipeline feeds a network
    torch.manual_seed(0)
    net = nn.Sequential(nn.Flatten(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)
    loader = Loader(moving, 32, shuffle=True)
    for epoch in range(20):
        for x, t in loader:
            loss = F.cross_entropy(net(x), t)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
    x, t = next(iter(Loader(Prepared(data, test, mean, std), 1000)))
    with torch.no_grad():
        right = (net(x).argmax(1) == t).float().mean().item()
    assert right > 0.8, f"only {right:.0%} right on new writers. Something in the pipeline isn't right yet"
    return f"{len(train)} pictures for training, {len(test)} for testing\\nmean {mean:.3f}, spread {std:.3f}\\nright on writers it has never seen: {right:.0%}"''')
nb.text("## Finished?\n\nPaste the three outputs on the page. If you like, go on playing: does the shift really help? Compare `shift=0`, `1` and `2`. And put a seven with a wrong name into the folder: which of your checks would notice it?")
nb.save()

# ---------------------------------------------------------------------------
# The table on the page: how well does it have to be mixed?
# ---------------------------------------------------------------------------
F, nn, load_digits = nb.names["F"], nb.names["nn"], nb.names["load_digits"]
X_, t_ = load_digits(return_X_y=True)
X_, t_ = torch.tensor(X_ / 16, dtype=torch.float32), torch.tensor(t_)
by_digit = t_[:1200].argsort()


def buffered(order, size, dice):
    """What a stream can do: keep `size` examples, and hand out one of them at random each time."""
    shelf, out = [], []
    for i in order:
        shelf.append(i)
        if len(shelf) == size:
            out.append(shelf.pop(int(torch.randint(len(shelf), (), generator=dice))))
    return out + [shelf[i] for i in torch.randperm(len(shelf), generator=dice).tolist()]


def mixed_race(order_of):
    out = []
    for seed in range(5):
        torch.manual_seed(seed)
        dice = torch.Generator().manual_seed(seed)
        net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
        opt = torch.optim.SGD(net.parameters(), lr=0.1)
        once = by_digit[torch.randperm(1200, generator=dice)]
        for _ in range(10):
            for j in torch.as_tensor(order_of(dice, once)).split(32):
                opt.zero_grad()
                F.cross_entropy(net(X_[j]), t_[j]).backward()
                opt.step()
        out.append((net(X_[1200:]).argmax(1) == t_[1200:]).float().mean().item())
    return f"{100 * sum(out) / 5:.0f}%"


MIXED = [["Not at all (sorted by digit)", mixed_race(lambda g, o: by_digit)], ["A shelf with 100 examples", mixed_race(lambda g, o: buffered(by_digit.tolist(), 100, g))], ["A shelf with 600 examples", mixed_race(lambda g, o: buffered(by_digit.tolist(), 600, g))],
         ["Mixed once, and then always the same order", mixed_race(lambda g, o: o)], ["Mixed anew in every epoch", mixed_race(lambda g, o: by_digit[torch.randperm(1200, generator=g)])]]
print("mixed", *MIXED, sep="\n")
assert near(math.exp(-10000 / 19600), 0.6, 0.01) and 60000 // 128 == 468 and near(1 - 0.99 ** 32, 0.275, 0.001)
assert near((4 * 3 + 1 * 8) / 5, 4, 1e-9) and near((3 + 8) / 2, 5.5, 1e-9)

TRACE = """n = 1797
batch = 64
full = n // batch
rest = n % batch
batches = full + 1
steps = batches * 10
numbers = 64 * 28 * 28
megabytes = numbers * 4 / 1000000"""

CODE_SHELF = """import random
random.seed(0)
stream = ['zero'] * 300 + ['one'] * 300 + ['two'] * 300        # sorted, and too large to mix completely

def shelf(stream, size):                                       # keep `size` of them, and hand out a random one each time
    kept = []
    for item in stream:
        kept.append(item)
        if len(kept) == size:
            yield kept.pop(random.randrange(size))
    random.shuffle(kept)
    yield from kept

for size in (1, 50, 400, 900):
    out = list(shelf(stream, size))
    first = out[:100]
    print(f'shelf {size:>3}: in the first 100:', {k: first.count(k) for k in ('zero', 'one', 'two')})
print('nothing lost:', sorted(out) == sorted(stream))"""

UNDERSTAND = [
    story("The Man at the Back Door", r"""
On Sundays, Meena cooks for two hundred people. She stands at the stove and doesn't move from it.

Next to her, there's always a tray with exactly eight portions: washed, cut, weighed. When she's used it up, the next one is already there.

"Where do they come from?" asks the niece.

Meena points to the back door with her spoon. A man is sitting there, with a list on his knees. He fetches one sack from the cellar, and never the whole cellar. He throws away what's rotten. He cuts everything to the same size. Two boys help him. While Meena is cooking one tray, they're already filling the next.

"He doesn't know what I'm cooking," says Meena, "and I don't know which sack it came from. We only agreed on the tray."

"And what if he's ill?"

"Then I stand here with a hot stove and wait." She turns down the flame. "Most kitchens aren't slow because of the cook." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
So far, your data have been finished tensors: `X`, `y`, and `X[batch]`. In real life, they're 200,000 photos in folders, a table with gaps, sentences of different lengths, or a file that's larger than your memory. Somebody has to make batches out of this, and fast enough so that the graphics card doesn't have to wait.

PyTorch divides this work between two things. The **Dataset** knows *one* example. The **DataLoader** makes batches out of it. Six parts:

1. **Two questions:** what a dataset has to be able to do.
2. **The tray:** batches, mixing, and the last small batch.
3. **Preparing:** numbers from the training data only, and random variations.
4. **Splitting honestly:** the mistake that makes results look too good.
5. **When it doesn't fit:** different lengths, rare cases, huge files.
6. **Speed:** helpers, and two traps that nobody warns you about.

You need C3.1, C3.2 and B1.2 (validation). A good place for a break is after part 3."""),
    callout("u-dataset", "definition", "Part 1: Two questions", r"""
A **[[dataset]]** is a class that answers two questions:

- `__len__()`: *How many examples are there?*
- `__getitem__(i)`: *What does example number `i` look like?*

That's all. Where the examples come from is its own business: from memory, from files, from a database.

It returns **one** example, without a batch dimension. Usually a pair: input and right answer.

Python has its own names for these functions. `len(data)` calls `__len__`, and `data[3]` calls `__getitem__(3)`. That's why an ordinary list is a perfectly good dataset, too.

If all your data are already tensors in the memory, you don't have to write anything at all: `TensorDataset(X, y)`."""),
    C_FIRST,
    worked("u-we-where", "What belongs where?", [
        ("The task", r"50,000 photos on the disk, with a table of the right answers."),
        ("In `__init__`, once", r"Read the table. Make the list of *paths*. Throw out broken files. This takes one second, and very little memory."),
        ("In `__getitem__`, 50,000 times per epoch", r"Open *one* photo, make it the right size, turn it into a tensor."),
        ("What if you opened all the photos in `__init__`?", r"$50{,}000 \cdot 3 \cdot 224 \cdot 224$ numbers with 4 bytes each: $30$ GB. The computer would run out of memory."),
        ("When is it still right to load everything at once?", r"If it's small. The digits take up $1{,}797 \cdot 64 \cdot 4$ bytes $= 0.5$ MB. Then loading everything is simpler and much faster."),
        ("The rule", r"`__init__` is for the list of contents, and `__getitem__` is for the contents.")],
        "Calculate the size in memory before you decide. It's one multiplication."),
    C_FILES,
    callout("u-loader", "definition", "Part 2: The tray", r"""
The **[[DataLoader]]** asks the dataset for examples, and makes batches out of them:

```
loader = DataLoader(data, batch_size=32, shuffle=True)
for x, y in loader:                 # one epoch
    ...
```

For each batch, three things happen:

1. The **[[sampler]]** decides *which numbers* are next: `[17, 4, 250, ...]`.
2. The dataset is asked for each of these numbers. The result is a *list* of 32 pairs.
3. The **[[collate function]]** turns the list into a batch: all the inputs become *one* tensor with the shape $(32, \dots)$, and all the answers become another one.

Ordinary whole numbers become a tensor by themselves. So `y` has the type `int64`, exactly as `cross_entropy` wants it."""),
    C_LOADER,
    worked("u-we-batch", "How one batch comes into being", [
        ("The loop asks for the next batch", r"`batch_size=3`. The sampler says: $[4, 0, 2]$."),
        ("Three questions to the dataset", r"`data[4]`, `data[0]`, `data[2]`. Each one returns a pair: `(x, y)` with `x` of the shape $(2,)$, and `y` as a number."),
        ("Now it's a list", r"$[(x_4, 1), \; (x_0, 0), \; (x_2, 0)]$. That's what the collate function gets."),
        ("Turn it round", r"Three pairs become two groups: all the inputs $(x_4, x_0, x_2)$, and all the answers $(1, 0, 0)$."),
        ("Stack", r"`torch.stack` turns three times $(2,)$ into *one* tensor $(3, 2)$. The new dimension is at the front."),
        ("And the answers", r"Three whole numbers become a tensor of the shape $(3,)$ with the type `int64`."),
        ("What about dictionaries?", r"They work as well: if each example is `{'image': ..., 'age': ...}`, a dictionary of batches comes out.")],
        "If a shape isn't right, look at ONE example first: `data[0]`. The mistake is nearly always there, and not in the loader."),
    worked("u-we-last", "The last small batch", [
        ("How many steps?", r"$1{,}797$ pictures, batches of 64: $28$ full ones and a rest of $5$. `len(loader)` is $29$."),
        ("Why can a rest of 5 be a problem?", r"Its slope is an average over only 5 examples, so it's very noisy. But it changes the weights just as much as a full batch does."),
        ("And with batch norm?", r"With a rest of *one* example, you even get an error message (C2.6)."),
        ("In training", r"`drop_last=True`. Nothing is lost, because in the next epoch, it's a different five."),
        ("In testing", r"**Never** `drop_last`! Otherwise you don't test some of the examples, and nobody tells you."),
        ("When averaging", r"Batches of 4 and 1 with the mean losses 3 and 8. Wrong: $\frac{3 + 8}{2} = 5.5$. Right: $\frac{4 \cdot 3 + 1 \cdot 8}{5} = 4$.")],
        "Whenever you average over batches, multiply each one by its size first."),
    quick("u-qc-steps", "50,000 examples, batch size 128, `drop_last=True`. How many steps does one epoch have?", "390", r"$50{,}000 / 128 = 390.6$. Without `drop_last`, it would be 391."),
    C_SHUFFLE,
    callout("u-shuffle", "key-idea", "Why mixing is so important", r"""
A batch is meant to be a small *sample* of all the data. Only then does its slope point roughly in the right direction (A6.3).

But files are rarely in a random order. First all the cats, and then all the dogs. First January, and then February. If you read them in this order, the network learns cats for an hour, and then forgets them again while it's learning dogs.

- **Training:** `shuffle=True`.
- **Testing:** `shuffle=False`. Here, nothing is learned, so the order doesn't matter. And it's practical if prediction number 17 belongs to example number 17."""),
    C_SORTED,
    compare("u-table-mixed", "How well does it have to be mixed? (digits sorted by class, 10 epochs, mean of 5 runs)", ["Mixing", "Right on new digits"], MIXED),
    worked("u-we-mixed", "Read the table", [
        ("Not at all", "Every epoch ends with the nines, so the network has nearly forgotten the small digits."),
        ("A shelf?", "If the data come as a stream, you can't mix them completely. So you keep a few on a shelf, and hand out a random one each time. This is called a *shuffle buffer*."),
        ("100 on the shelf", "There are about 120 pictures of each digit. So there are hardly more than two different digits on the shelf at the same time. That helps much less than you'd think."),
        ("600 on the shelf", "Half of all the data. Now it's just as good as real mixing."),
        ("Once or in every epoch?", "No difference can be seen here. In long trainings, mixing anew is usually a little better, and it costs nothing."),
        ("What to do with huge files", "Mix them *once* while writing them to the disk. Then a small shelf is enough.")],
        "A shelf has to be much larger than the longest stretch of examples that are alike."),
    callout("u-prepare", "key-idea", "Part 3: Preparing and varying", r"""
Two very different things happen to an example before the network sees it:

**Preparing:** the same for *everybody*. Same size, turned into numbers, minus the mean, divided by the standard deviation. Training, testing and later the customer: all exactly the same.

**Varying ([[augmentation]], C2.5):** *only* in the training, and at random. A little shift, a flip, a different brightness. Since `__getitem__` is called anew in every epoch, the network sees a slightly different picture each time. And nothing additional has to be saved.

The question to ask for each variation: *would a human still give the same answer?* A cat that's flipped is a cat. But a 6 that's turned upside down is a 9, and a flipped X-ray picture has its heart on the wrong side.

For photos, there's a finished toolbox: `torchvision.transforms.v2`. But each of them is only a function: picture in, picture out."""),
    C_TRANSFORM,
    worked("u-we-stats", "Mean and standard deviation in one pass", [
        ("The task", r"The data don't fit into the memory. They arrive in batches: $(1, 2)$, $(3, 4)$, and a last one, $(11)$."),
        ("Keep three numbers", r"How many, the sum, and the sum of the squares."),
        ("After the first batch", r"$2, \; 3, \; 1 + 4 = 5$."),
        ("After the second one", r"$4, \; 10, \; 5 + 9 + 16 = 30$."),
        ("After the third one", r"$5, \; 21, \; 30 + 121 = 151$."),
        ("The mean", r"$\frac{21}{5} = 4.2$."),
        ("The standard deviation", r"$\sqrt{\frac{151}{5} - 4.2^2} = \sqrt{30.2 - 17.64} = 3.54$ (A5.5)."),
        ("The popular mistake", r"The mean of the batch means: $\frac{1.5 + 3.5 + 11}{3} = 5.33$. The small batch counts far too much.")],
        "You'll need exactly these three numbers in Apply. Use 64-bit numbers for the sums: with millions of values, rounding errors add up."),
    callout("u-roll", "warning", "What leaves on the right comes in again on the left", r"""
`torch.roll` moves the picture in a *circle*. With our small digits and a shift of 1, that hardly matters. With real photos, a piece of the sky would suddenly appear at the bottom!

There, you fill the gap with a background instead:

```
def move(x, dy, dx, s, fill=0.0):           # s: the largest possible shift
    big = F.pad(x, (s, s, s, s), value=fill)
    return big[..., s - dy:s - dy + x.shape[-2], s - dx:s - dx + x.shape[-1]]
```

Or you take the finished tool: `torchvision.transforms.v2.RandomAffine(degrees=0, translate=(0.1, 0.1), fill=0)`."""),
    callout("u-three", "definition", "Three parts, and not two", r"""
- **Training** (for example 70%): the network learns from it.
- **Validation** (15%): *you* learn from it: which settings, when to stop.
- **Test** (15%): used once, at the very end.

The percentages aren't a law. With a million examples, 1% for the test is plenty.

**If a class is rare,** chance may put nearly all of its examples into one part. Then split *each class separately* in the same ratio. That's called **stratified**: `train_test_split(..., stratify=y)` in scikit-learn.

`torch.utils.data.random_split` only mixes single examples. It knows nothing about classes, and nothing about who belongs together. And that's the next problem."""),
    callout("u-leak", "key-idea", "Part 4: Splitting honestly", r"""
**Only the training data may help with the preparation.** If you calculate the mean from *all* the data, the test set has already given something away. With a mean, that's usually harmless. With "choose the 20 best features" it isn't (B7.2).

Much worse, and very frequent: **examples that belong together are in both halves.**

- 10 photos of the same patient, 8 in the training and 2 in the test.
- Neighbouring frames of the same film.
- The same customer in March and in April.
- The same text twice in the collection.

Then the network recognises the *patient*, and not the illness. In the test, it looks brilliant. In the next hospital, it fails.

**The rule:** split by what will be *new* later. New patients? Split by patient. New months? Split by time: train on the past, and test on the future."""),
    C_LEAK,
    worked("u-we-leak", "100% right about nothing", [
        ("How were the data made?", "Whether someone is ill was rolled with dice, independently of the voice. So nobody in the world can do better than 50%."),
        ("Split by recording", "100% right! Of ten recordings of a person, about eight are in the training. The most similar recording is from the same person, and so the answer is known."),
        ("Split by person", "49%. That's the truth."),
        ("What would have happened?", "A paper, a press release, an app. And then a great disappointment. This has really happened several times, with voices, with X-ray pictures, and with movement data."),
        ("How do you notice it?", "If a result is surprisingly good, don't celebrate. First ask: *what do the training and the test have in common that they won't have in common later?*"),
        ("How do you protect yourself?", "Note the origin of each example in the dataset (patient, writer, day). And check before every training: `assert not set(train_patients) & set(test_patients)`.")],
        "A leak doesn't give an error message. It gives a prize."),
    callout("u-collate", "definition", "Part 5: When it doesn't fit: different lengths", r"""
Three pictures of the same size can be stacked. Three sentences with 3, 1 and 5 words can't.

The solution is called **[[padding]]**: fill up the short ones at the end with a special number until all of them are as long as the longest one *in this batch*. This is done by your own `collate_fn`, which gets a list of examples and returns a batch.

But now there are numbers in the table that don't mean anything. So a **[[mask]]** always belongs to it: a table of the same shape with `True` where something real stands. Everything that calculates an average, a maximum or a loss has to look at the mask."""),
    C_COLLATE,
    C_MASK,
    worked("u-we-mask", "Calculate with the mask", [
        ("The batch", r"Two sentences, filled up to 5 places: 3 real words and 1 real word. So 4 of 10 places are real."),
        ("A network that knows nothing", r"6 words to choose from, all equally probable. So each place costs $\ln 6 = 1.79$."),
        ("Loss over all the places", r"$10 \cdot 1.79 = 17.92$. In this, 6 places are guesses about *nothing*."),
        ("Only the real ones", r"$4 \cdot 1.79 = 7.17$ ✓. `ignore_index=0` does exactly this."),
        ("What happens without it?", r"The network quickly learns: *after the end comes an empty place.* That's easy, so the loss falls nicely. 60% of the praise is for nothing."),
        ("Divide by what?", r"By the number of *real* words, 4, and neither by 10 nor by 2. With `reduction='mean'` and `ignore_index`, PyTorch does this by itself.")],
        "If a loss looks surprisingly good with texts, first count how many empty places are in it."),
    fill("u-fill", "A batch of four sentences with 7, 2, 12 and 3 words", [
        ("How many columns does the table have?", "12"), ("How many places does it have altogether?", "48"), ("How many of them are real words?", "24"), ("What share is empty, in per cent?", "50"), ("Sorted into two batches, (7, 12) and (2, 3): how many places do the two tables have together?", "30")],
        "From 24 empty places to only 6. That's why similar lengths are put into the same batch. More about this in Reinforce."),
    callout("u-rare", "note", "When something is rare", r"""
Of 10,000 payments, 200 are fraud. In a batch of 32, there's often not a single one. What now?

1. **Draw the rare ones more often:** `WeightedRandomSampler`. Each class gets the same total weight.
2. **Or** draw normally, and let their mistakes count for more in the loss: `F.cross_entropy(..., weight=...)`.
3. **Or** do nothing at all, and choose the threshold well at the end (B6.4). Surprisingly often, that's enough.

Start with *one* of them. If you do 1 and 2 together, the rare cases count twice, and that's usually too much. And with 1, be careful: the same 200 cases come 25 times per epoch, so they're easily learned by heart. And the network now believes that half of all payments are fraud. So its probabilities are no longer right, and have to be corrected (B6.4) before anyone uses them.

**The test set always stays as it is in real life.**"""),
    C_SAMPLER,
    worked("u-we-weights", "Where do the weights come from?", [
        ("The data", r"$9{,}800$ normal payments, and $200$ cases of fraud."),
        ("One divided by the size of the class", r"Each normal one gets the weight $\frac{1}{9800}$, and each fraud $\frac{1}{200}$."),
        ("All of them together", r"Normal: $9800 \cdot \frac{1}{9800} = 1$. Fraud: $200 \cdot \frac{1}{200} = 1$. So both classes are equally heavy, and each one makes up half."),
        ("How often does one fraud come?", r"Of $10{,}000$ draws, $5{,}000$ are fraud. Divided among 200: $25$ times each."),
        ("And a normal one?", r"$\frac{5000}{9800} = 0.51$ times on average."),
        ("How many of them never appear?", r"For each one: $(1 - \frac{1}{19600})^{10000} \approx e^{-0.51} = 60\%$ (A5.3). That's the 0.6 in the output.")],
        "If half and half is too strong for you, take the root of the weights. Then it's something between the two."),
    callout("u-stream", "definition", "When it's too large", r"""
**A file larger than the memory, with fixed places:** `np.memmap`. It looks like an array, but only reads from the disk what you ask for. This is how many language models are trained: *one* huge file with word numbers, and from it random windows.

**A stream without numbers:** sometimes, there isn't any "example number 17", for example if the data arrive over the network, or are packed in large archives. Then you use an **`IterableDataset`**. It only has one function, `__iter__`, which means: *the next one, please.*

What you give up with this: no numbers, so no sampler, and no complete mixing. You can only mix with a shelf, or mix the source files beforehand. And `len` only exists if you know the length, and write it yourself. So the ordinary dataset with numbers is the first choice, for as long as it's possible."""),
    C_MEMMAP,
    worked("u-we-windows", "One file, a million examples", [
        ("The file", r"A text with $1{,}050{,}000$ letters, one byte each. No examples, no labels."),
        ("An example", r"Begin anywhere, and take 9 letters: `is ready.`"),
        ("Input and target", r"The first 8 letters are the input. The *last* 8 are the target. So at every place stands the letter that comes next."),
        ("How many questions are in it?", r"Eight! After `i` comes `s`, after `is` comes a space, and so on. One window of length 8 trains 8 predictions at the same time."),
        ("How many windows?", r"$1{,}050{,}000 - 8 = 1{,}049{,}992$. They overlap, and that's fine."),
        ("And the labels?", r"Nobody has written any. The text itself is the answer. That's why language models can be trained with so much text.")],
        "You'll meet this dataset again in E2.7: with longer windows, and with pieces of words instead of letters."),
    callout("u-workers", "key-idea", "Part 6: Helpers", r"""
`DataLoader(data, batch_size=32, num_workers=4)` starts four separate programs that prepare batches *in advance*. While the network is calculating, the next ones are already being made.

**How many?** Calculate: one example takes 10 ms, a batch has 64, so *one* helper needs 640 ms per batch. If the network needs 100 ms per batch, you need *about* 7 helpers. That's only an estimate: helpers get in each other's way, and the disk has its limits. Start with the number of processor cores (on Colab, usually 2). If the helpers mostly *wait* for files, a few more can help. So try 2, 4 and 8, and measure.

**Where's the bottleneck?** Look at how busy the graphics card is (`nvidia-smi`). If it jumps back and forth between 100% and 0%, it's waiting for data. Then a faster card won't help at all, but helpers will.

Further switches: `pin_memory=True` (faster on the way to the graphics card, C3.5), `persistent_workers=True` (don't start the helpers anew in every epoch), `prefetch_factor=2` (how many batches each helper keeps ready).

**Start with `num_workers=0`.** Error messages are much clearer then. And on Windows and macOS, a script with helpers needs `if __name__ == "__main__":`."""),
    C_WORKERS,
    worked("u-we-workers", "Who's waiting for whom?", [
        ("Measured", r"Preparing one batch: $240$ ms. The network needs $60$ ms per batch."),
        ("Without helpers", r"One after the other: $300$ ms per step. The expensive graphics card is working only $\frac{60}{300} = 20\%$ of the time."),
        ("With 2 helpers", r"Every $120$ ms, a batch is ready. So a step takes $120$ ms, and the card is $50\%$ busy."),
        ("With 4 helpers", r"Every $60$ ms. Now they're equally fast: $100\%$ busy, and $5$ times as fast as at the beginning."),
        ("With 8 helpers", r"Also $60$ ms per step. More helpers don't bring anything more, but need more memory."),
        ("A different way", r"Make the photos smaller *once* and save them. If preparing takes only $30$ ms afterwards, one helper is enough.")],
        "The slower one of the two always decides. Measure both before you change anything."),
    callout("u-copies", "warning", "Two traps with helpers", r"""
Each helper gets a **copy** of your dataset. Two unpleasant things follow from this:

**1. With a stream, each helper reads *everything*.** With two helpers, each example arrives twice. The helpers have to share the work: `get_worker_info()` tells each one its own number.

**2. A random generator that you created in `__init__` is copied, too.** Then all the helpers roll *exactly the same* numbers, and your variations repeat themselves. Use `torch.randint` and `torch.rand` in `__getitem__`: PyTorch gives each helper its own start for these.

Neither of the two gives an error message. The training only gets a little worse."""),
    C_STREAM,
    C_TWINS,
    pitfall("u-pitfall-test", "I've built my dataset with random shifts, and use the same one for training and testing.", "Then your test result is different each time, and usually worse than it should be. Random variations belong in the training only. So you need two objects: one with variation, and one without. Careful with `random_split`: both halves share the *same* dataset underneath, so if you switch the variation off for one, it's off for both. The simplest way: create the dataset twice, once with `shift=1` and once with `shift=0`, and use the same lists of numbers for both as before."),
    counter("u-counter", "Is more preparation always better?",
            "The DataLoader can do everything at the moment when it's needed, so I'll put all the preparation into `__getitem__`.",
            "Everything that's *always the same* is done again in each epoch: with 100 epochs, a hundred times. Reading a 12-megapixel photo and making it smaller takes perhaps 50 ms, and the result never changes. So do it once beforehand, and save it. In `__getitem__`, only what's random should remain. On the other hand: if you save too early, you have to start all over again when you change the size. So first experiment with few data and everything in `__getitem__`, and then freeze what has proved itself."),
    compare("u-table-first", "First aid", ["What you see", "Look here first"], [
        ["*stack expects each tensor to be equal size*", "Different sizes: `collate_fn` with padding, or a fixed size"], ["*expected scalar type Long but found Float*", "The labels have to be whole numbers (`int64`)"], ["Very good in the test, bad in real life", "Examples that belong together in both halves"],
        ["The graphics card is often at 0%", "`num_workers`, or smaller files"], ["Test result different each time", "Random variation or dropout in the test"], ["Error only with helpers, and hard to read", "Set `num_workers=0`, and then look at the message"], ["The memory fills up with helpers", "Huge Python lists are copied. Use tensors or NumPy arrays"], ["Loss jumps regularly, once per epoch", "Not mixed, or a tiny last batch"]]),
    deeper("u-deeper", "How many examples were used? Duplicates, versions, and several graphics cards", r"""
**Finding duplicates.** Calculate a *fingerprint* (hash) of each file, and look for the same ones. This takes minutes, and finds exact copies. For nearly the same ones (a photo that was saved twice with different quality), compare the outputs of a finished network. With texts: the share of common groups of words.

**A split that stays.** If new data are added every week, a new random split would mix old test examples into the training. Better: let a fingerprint of the patient number decide. `hash(patient) % 100 < 20` is in the test, and *stays* there for ever. (In Python, use `hashlib` for this. The ordinary `hash` gives different results for texts each time the program is started.)

**Several graphics cards.** Each card runs its own copy of the program, and mustn't see the same examples. `DistributedSampler` shares them out. But you have to call `sampler.set_epoch(epoch)`, or the order is the same in every epoch. This is forgotten extremely often.

**Archives.** 10 million small files are torture for a disk, and even more so for a network drive. So people pack thousands of them into one archive (WebDataset, TFRecord, Parquet) and read them as a stream: mix the archives, and then a shelf within them.

**Which data was it?** Half a year later, somebody asks which data a model was trained with. Save a list of the file names with their fingerprints together with each model. For large collections, there are tools such as DVC.

**Weights and effective number.** If each example is drawn with a weight, fewer different ones are seen. In our fraud example, an epoch has 10,000 draws, and about 60% of the normal payments don't appear at all. That's not bad, as they come in the next epoch."""),
    summary(["A dataset answers two questions: how many, and what does number i look like? It returns one example.", "The DataLoader chooses numbers, fetches the examples, and makes a batch out of them.", "Mix in training, and never use drop_last in testing. Weight the last small batch correctly when averaging.",
             "Numbers for the preparation come only from the training data. Random variations belong only in the training.", "Split by what will be new later: by patient, by writer, by time.", "Different lengths: fill up, and always carry a mask along.", "Helpers save time, but each one has its own copy. Streams have to be shared out, and random numbers should come from torch."],
            [r"\text{steps} = \lceil n / B \rceil", r"\bar x = \frac{\sum_b n_b\,\bar x_b}{\sum_b n_b}", r"\sigma = \sqrt{\tfrac{1}{n}\textstyle\sum x^2 - \bar x^2}"]),
]
assert near(10 * math.log(6), 17.92, 0.005) and near(4 * math.log(6), 7.17, 0.005) and len('is ready.') == 9
assert near(math.sqrt(151 / 5 - 4.2 ** 2), 3.54, 0.005) and 50000 * 3 * 224 * 224 * 4 // 10 ** 9 == 30

REINFORCE = ([
    trace_block("r-trace", "Plan one epoch", TRACE, ["All the digits.", "The batch size.", "Full batches.", "And how many are left over?", "With the small one at the end.", "Ten epochs.", "One batch of pictures with 28 · 28 pixels.", "With 4 bytes per number: 0.2 MB. So it isn't the batches that fill up the memory, but the intermediate results."], [(2, "full"), (3, "rest"), (5, "steps")]),
    runnable("r-code-shelf", "Mix a stream with a shelf (runs here)", CODE_SHELF, ()),
    C_WORK,
    C_BUCKET,
    spot("Find the flaw", ["A hospital has 4,000 X-ray pictures of 900 patients.", "We calculate mean and spread from the training pictures only.", "We mix all the pictures, and take 800 of them at random for testing.", "We use random brightness in the training, but not in the test."], 2,
         "With about four pictures per patient, most of the patients in the test also appear in the training. The network can recognise them by their bones. So split the 900 *patients*, and not the 4,000 pictures. The result will look worse, but it will be true."),
    matching("Who does what?", [("Opens one file, and returns one example", "Dataset"), ("Decides which numbers come next", "sampler"), ("Makes a batch out of a list of examples", "collate function"), ("Prepares batches in advance, in a program of its own", "worker"), ("Says which places in a table are real", "mask")],
             "Each of these parts can be exchanged on its own. That's why there's hardly anything you can't load with them."),
    cards([("Which two functions does a dataset need?", "`__len__` and `__getitem__`."), ("When is a file opened?", "In `__getitem__`, and not in `__init__`."), ("Where do you use drop_last?", "Only in the training."), ("From which data do mean and spread come?", "Only from the training data."), ("How do you split pictures of patients?", "By patient."),
           ("What belongs to padding?", "A mask."), ("What does each helper have?", "Its own copy of the dataset, including any random generator in it."), ("The first step when a helper reports an error?", "num_workers=0.")]),
    explain("In 3–5 sentences, explain to a friend why a split by pictures instead of by patients gives results that are too good.", "If a patient has several pictures, a random split puts some of them into the training and some into the test. The pictures of one person are very similar, for example in their bones. So the network can recognise the person and remember his diagnosis, without having learned anything about the illness. In the test, this looks like an excellent result. But in real life, only new patients come, and then this knowledge is useless. That's why whole patients have to be either in the training or in the test.",
            ["Several pictures of one patient land in both halves", "The network recognises the person, and not the illness", "In real life, the patients are new, so the result is worse there", "Solution: split whole patients"]),
], practices([
    ("calculator", r"100,000 photos, batch size 256, and preparing one photo takes 8 ms. The graphics card needs 200 ms per batch. (a) How many steps does an epoch have, with and without `drop_last`? (b) How long does one helper need for a batch? (c) How many helpers do you need at least so that the card doesn't have to wait? (d) How long does an epoch take then, and how long without any helpers?",
     r"""**(a)** $100{,}000 / 256 = 390.6$. With `drop_last`: $390$. Without: $391$, and the last batch has $160$ photos.

**(b)** $256 \cdot 8$ ms $= 2{,}048$ ms, so about 2 seconds.

**(c)** $\frac{2048}{200} = 10.2$, so $11$. If the computer only has 8 cores, that isn't possible. Then the preparation has to become cheaper: save smaller photos beforehand.

**(d)** With 11 helpers: $391 \cdot 0.2$ s $= 78$ s. Without: $391 \cdot (2.048 + 0.2)$ s $= 879$ s, nearly 15 minutes. So more than ten times as long, with exactly the same graphics card."""),
    ("help", "A colleague has written this dataset. It works, but it's slow, it fills up the memory, and the results look suspicious. Find four problems, and say how you'd change each one.\n\n```\nclass Photos(Dataset):\n    def __init__(self, paths, labels):\n        self.pictures = [load(p) for p in paths]\n        self.mean = stack(self.pictures).mean()\n        self.rng = np.random.default_rng(0)\n        self.labels = labels\n    def __getitem__(self, i):\n        x = self.pictures[i] - self.mean\n        if self.rng.random() < 0.5: x = flip(x)\n        return x, self.labels[i]\n\ndata = Photos(all_paths, all_labels)\ntrain, test = random_split(data, [0.8, 0.2])\n```",
     r"""**1. All the photos are loaded in `__init__`.** That fills up the memory, and the start takes ages. With helpers, there may even be a copy per helper. → Only remember the *paths*, and open the photo in `__getitem__`.

**2. The mean comes from all the photos,** including the test ones. → Split first. Then calculate the mean from the training part only, and hand it over as an argument: `Photos(paths, labels, mean, flip=True)`.

**3. The flipping also happens in the test,** because both halves use the same object. So the test result is different each time. → Two objects: one with `flip=True` for the training, and one with `flip=False` for the test.

**4. The random generator is created in `__init__`.** With four helpers, all four get the same copy, and roll the same numbers. → `torch.rand(())` in `__getitem__`.

**And two more that one can find:** `__len__` is missing (the `DataLoader` needs it in order to mix). And `random_split` splits by photos: if several photos show the same person or the same place, that's a leak.

**In which order would I repair them?** First 2, 3 and the question about the leak, because they make the *result* wrong. Then 1 and 4. A slow program that's right is better than a fast one that's wrong."""),
    ("help", "You're to predict tomorrow's electricity consumption of a city, from hourly values of the past three years. How do you build the dataset, and how do you split? Why is mixing allowed in the training, although it's a row in time? And why is a random split into training and test particularly wrong here?",
     r"""**The dataset.** One long tensor with $3 \cdot 365 \cdot 24 = 26{,}280$ values, plus temperature, weekday and hour. Example `i` is a window: the last 7 days (168 hours) as the input, and the next 24 hours as the target. So there are $26{,}280 - 168 - 24 + 1 = 26{,}089$ examples. They overlap, and that's fine *within* the training. Nothing is copied: `__getitem__` only cuts out a piece.

**The split: by time.** For example, the first 30 months for training, the next 3 for choosing (validation), and the last 3 for the final test. And between the parts, I leave out a gap of 8 days, so that no window reaches from one part into the other.

**Why is mixing allowed?** Because *within* each window, the order is kept. The batch is only a collection of windows, and the network doesn't know or care whether window 500 comes before or after window 20. Without mixing, it would only see winter for weeks, and then only summer.

**Why would a random split be wrong?** Window 1,000 and window 1,001 have 167 of 168 input values in common, and 23 of 24 targets. If one of them is in the training and the other in the test, the network practically already knows the answer. The result would look fantastic. And in real life, it never knows the hour *after* tomorrow. It only has the past.

**One more trap:** the temperature. In the past, I have the *measured* one. But tomorrow, I only have the forecast. If I train with the measured one, the network relies on something that it won't have later. So use the old *forecasts*, if they were saved.

**And a comparison** that costs nothing: *tomorrow will be like the same weekday last week.* Practice 1 in the notebook shows how good this simple rule is. If the network can't beat it, we don't need the network."""),
    ("help", "**An open problem. There's no recipe this time.** An organisation wants to recognise endangered birds by their calls. It has 30,000 recordings from volunteers: between 2 seconds and 20 minutes long, recorded with hundreds of different telephones, in 14 countries. 60% of the recordings are of the five most frequent birds. Of the rarest ones, there are only 8 each. Some labels are certainly wrong. Design the path from the folder to the batch, and the split. Which three questions would you ask the organisation *before* you write a single line?",
     r"""There isn't only one right answer. A good one contains these thoughts:

**My three questions:**
1. **Where will it be used?** On the telephones of volunteers, or with fixed microphones in the forest? This decides what "new" means, and with it the split.
2. **What's worse: overlooking a rare bird, or reporting a false one?** If a person checks every report, I can be generous. If a road is being built or not because of it, I can't.
3. **How do the labels come about?** Does one person decide, or several? Is there an expert who'd check 500 recordings for us?

**The path:**
- `__init__`: only a table: path, length, bird, person, place, date, telephone. Recordings that can't be opened are thrown out, *and written to a list*, so that nobody is surprised.
- Beforehand, once: bring all of them to the same sampling rate and volume, and turn them into a picture of the pitches (spectrogram). This is always the same, so it's saved.
- `__getitem__`: cut out a random piece of 5 seconds. Shorter ones are filled up, with a mask. So a recording of 20 minutes gives a different piece in each epoch.
- **Trap:** in 20 minutes, the bird perhaps only calls three times. Then many pieces only contain wind, with the label "kingfisher". So look for the loud places first.
- Variation: mix in other background noise, a little louder or quieter, slightly shifted in time. But change the pitch only very little: that's how birds are told apart!

**The split.** By *person and place*, and not by recording. Otherwise, the network recognises the telephone, or the stream in the background. If the system is to be used in new countries: hold back a whole country.

**The rare ones.** With 8 recordings, perhaps from 2 people, a fair test is hardly possible. I'd say so openly. For these species: draw them more often with a sampler, but with an upper limit, perhaps 5 times, so that they aren't learned by heart. And judge the result *for each species separately*. An average of 95% can mean that all the rare ones are never recognised, and it's about them!

**Wrong labels.** Sort by the loss, and have the worst 300 checked (C2.9). The test set I'd have *completely* checked by two experts. Mistakes in the training are a nuisance, but mistakes in the test make every result doubtful.

**What I'd say at the end of the first week:** not "the model has 91%", but a table with the number of recordings, people and countries for each species. It often shows that the next step isn't a better network, but a request to the volunteers: *please record these six species.*

If you asked before you started building, and split by people and places, you've understood the heart of this chapter."""),
]))
assert 26280 - 168 - 24 + 1 == 26089

PRACTICE = (maths([
    (r"1,000 examples, batch size 48. How many steps does an epoch have without `drop_last`?", "21", 0.001, r"$20.8$, rounded up"),
    (r"And how many examples does the last batch have?", "40", 0.001, r"$1000 - 20 \cdot 48$"),
    (r"Three batches with 32, 32 and 16 examples have the mean losses $0.5, \; 0.7, \; 1.0$. What's the mean loss of the epoch?", "0.68", 0.001, r"$\frac{16 + 22.4 + 16}{80}$"),
    (r"100 values have the sum 300, and the sum of their squares is 1,300. What's the standard deviation?", "2", 0.001, r"$\sqrt{13 - 9}$"),
    (r"A batch contains sentences with 4, 10, 6 and 4 words. How many places in the table are empty?", "16", 0.001, r"$40 - 24$"),
    (r"A row in time has 500 values. Windows with 20 in the past, and the target is the next value. How many examples are there?", "480", 0.001, r"$500 - 20$"),
    (r"1% of the examples are rare. What's the probability that there's at least one of them in a batch of 32? (2 decimals)", "0.28", 0.006, r"$1 - 0.99^{32}$"),
    (r"A sampler draws 6,000 examples per epoch, and half of them from a class with 150 examples. How often is each of them drawn on average?", "20", 0.001, r"$\frac{3000}{150}$"),
    (r"Preparing a batch takes 300 ms, and the network needs 50 ms. How many helpers do you need at least so that it doesn't have to wait?", "6", 0.001, r"$\frac{300}{50}$"),
]), coding([
    ("This one runs here in the browser. Write `split_by_group(groups, held_out)`: `groups` is a list with the patient of each example, and `held_out` is a collection of patients for the test. Return two lists of numbers, `(train, test)`, in ascending order. If a patient in `held_out` doesn't appear in the data at all, raise a `ValueError`.",
     "def split_by_group(groups, held_out):\n    # TODO\n    return None, None\n\nprint(split_by_group(['a', 'b', 'a', 'c'], {'a'}))",
     "def split_by_group(groups, held_out):\n    unknown = set(held_out) - set(groups)\n    if unknown:\n        raise ValueError(f'not in the data: {sorted(unknown)}')\n    train = [i for i, g in enumerate(groups) if g not in held_out]\n    test = [i for i, g in enumerate(groups) if g in held_out]\n    return train, test\n\nprint(split_by_group(['a', 'b', 'a', 'c'], {'a'}))",
     "assert split_by_group(['a', 'b'], ['a']) != (None, None), 'nothing is calculated yet'\nassert split_by_group(['a', 'b', 'a', 'c'], {'a'}) == ([1, 3], [0, 2])\nassert split_by_group([3, 3, 4], [4]) == ([0, 1], [2])\nassert split_by_group(['x'], []) == ([0], [])\ntry:\n    split_by_group(['a'], ['z'])\n    _ok = False\nexcept ValueError:\n    _ok = True\nassert _ok, 'an unknown patient should give a ValueError'",
     ["`enumerate(groups)` gives the number and the patient.", "Compare the sets first."]),
    ("Write `running(batches)`: `batches` is a list of lists of numbers, of different lengths. Return `(mean, standard deviation)` of *all* the numbers, rounded to 4 decimals, without ever putting them all into one list. Divide by n.",
     "def running(batches):\n    # TODO\n    pass\n\nprint(running([[1, 2], [3, 4], [11]]))",
     "def running(batches):\n    n, total, square = 0, 0.0, 0.0\n    for b in batches:\n        n += len(b)\n        total += sum(b)\n        square += sum(v * v for v in b)\n    mean = total / n\n    return round(mean, 4), round(max(0.0, square / n - mean ** 2) ** 0.5, 4)\n\nprint(running([[1, 2], [3, 4], [11]]))",
     "assert running([[1, 2], [3]]) is not None, 'nothing is returned yet'\nassert tuple(running([[1, 2], [3, 4], [11]])) == (4.2, 3.544)\nassert tuple(running([[5, 5], [5]])) == (5.0, 0.0)\nassert tuple(running([[0.0] * 99, [100.0]]))[0] == 1.0, 'the small last batch must not count more than it should'",
     ["Three sums: the number, the values, and the squares.", "Mean of the squares minus the square of the mean."]),
    ("Write `buckets(lengths, batch_size)`: sort the numbers of the texts by length (for equal lengths, the smaller number first), and cut them into batches. Return the list of batches, and the number of empty places altogether.",
     "def buckets(lengths, batch_size):\n    # TODO\n    return None, None\n\nprint(buckets([7, 2, 12, 3], 2))",
     "def buckets(lengths, batch_size):\n    order = sorted(range(len(lengths)), key=lambda i: lengths[i])\n    out = [order[a:a + batch_size] for a in range(0, len(order), batch_size)]\n    empty = sum(len(b) * max(lengths[i] for i in b) - sum(lengths[i] for i in b) for b in out)\n    return out, empty\n\nprint(buckets([7, 2, 12, 3], 2))",
     "assert buckets([1], 1) != (None, None), 'nothing is calculated yet'\nassert tuple(buckets([7, 2, 12, 3], 2)) == ([[1, 3], [0, 2]], 6)\nassert tuple(buckets([5, 5, 5], 2)) == ([[0, 1], [2]], 0)\nassert tuple(buckets([1, 9], 2)) == ([[0, 1]], 8)\nassert tuple(buckets([], 4)) == ([], 0)",
     ["`sorted(range(n), key=...)` sorts the numbers, and keeps the order for equal ones.", "Places in a batch: number of texts times the longest one."]),
    output_question("**In the notebook: Practice 1, *Windows over a row of numbers*.** Write the dataset `Days` there (the button *Open in Colab* is in the Understand stage, the problem is under *Part 2*). When the tests pass, it compares two simple forecasts for Meena's shop. Paste this output here.", P1, "Practice 1",
                    ["The target lies at `i + past + ahead - 1`.", "For the length: how large may `i` be so that the target still exists?"]),
    output_question("**In the notebook: Practice 2, *One batch out of sentences*.** Write `collate` there. When the tests pass, four reviews travel through a loader. Paste this output here.", P2, "Practice 2",
                    ["`ids, labels = zip(*batch)` separates the pairs.", "The mask comes from the lengths, and not from the numbers in the table."]),
]), concepts([
    ("Why does `__getitem__` return a single example, and not a batch?", ["Because batches are slower", "Because PyTorch can't do it any other way", "Because then mixing, batch size and padding can be changed without touching the dataset", "Because of the memory"], 2, "The dataset knows the examples, and the loader makes up the batches. Each of them can be exchanged on its own."),
    ("You train with four helpers on an `IterableDataset`, and an epoch suddenly has four times as many steps. Why?", ["Each helper reads the whole stream, so each example comes four times", "The helpers are too slow", "The batch size was divided by four", "That's how it's supposed to be"], 0, "Each helper has its own copy, and doesn't know about the others. Share the work out with `get_worker_info()`."),
    ("For the test, you've forgotten `shuffle=False`. What follows for the accuracy?", ["It's wrong", "It's always higher", "It's lower", "Nothing: only the order of the predictions changes"], 3, "The same examples are judged, only in a different order. It becomes a problem if you want to match the predictions with the files."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "What belongs in `__init__` of a dataset with 500,000 photos? Select all.", [0, 2], "The photos themselves are only opened when they're needed.", {"options": ["The list of the file paths", "Opening all the photos", "Leaving out files that are known to be broken", "The random flipping"]}),
    ("numerical", "Numerical", "2,000 examples, batch size 300, `drop_last=True`. How many examples aren't seen in an epoch?", "200", r"$2000 - 6 \cdot 300$.", {"tolerance": 0.001}),
    ("true-false", "Theory", "You should use `drop_last=True` in the test, so that all the batches have the same size.", 1, "False: then some of the examples wouldn't be tested, without anybody noticing.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", "Sentences with 5, 8 and 2 words are made into one batch. How many entries of the mask are `True`?", "15", r"All the real words: $5 + 8 + 2$.", {"tolerance": 0.001}),
    ("mcq", "Practical", "Your model gets 97% in the test, and 71% with the customer. Each customer has sent in about 50 pictures, and you split at random. What's the first suspicion?", 1, "The pictures of a customer were in both halves. Split by customer.", {"options": ["The network is too small", "Pictures of the same customers are in the training and in the test", "The learning rate was too high", "The batch was too large"]}),
    ("numerical", "Numerical", "One example takes 5 ms to prepare, and the batch size is 40. The network needs 50 ms per batch. How many helpers do you need at least so that it never waits?", "4", r"$\frac{40 \cdot 5}{50}$.", {"tolerance": 0.001}),
    ("debugging", "Coding", "The dataset works, but with four helpers, the random shifts repeat themselves. What's the reason?", 0, "The generator is created once, and is then copied to each helper together with the dataset. So all four roll the same numbers.", {"code": "def __init__(self, X):\n    self.X = X\n    self.rng = np.random.default_rng(0)\n\ndef __getitem__(self, i):\n    d = self.rng.integers(-2, 3)\n    return torch.roll(self.X[i], int(d), 0)", "options": ["The random generator in __init__ is copied to each helper", "torch.roll isn't random", "The labels are missing", "integers(-2, 3) doesn't contain 0"]}),
    ("interpretation", "Practical", "During the training, the load on the graphics card jumps back and forth between 100% and 0%. What does that tell you?", 2, "It works off a batch, and then waits for the next one. Preparing the data is the bottleneck.", {"options": ["It's broken", "The model is too large", "It's waiting for data again and again", "The learning rate is jumping"]}),
    ("ordering", "Practical", "Bring these steps into the right order.", [2, 0, 3, 1], "First split, then calculate the numbers from the training part, then prepare both, and then make batches.", {"items": ["Calculate mean and spread from the training part", "Create the DataLoaders", "Split by patient", "Prepare both parts with the same mean and spread"]}),
    ("interview", "Intuition", "An interviewer asks: *\"Your GPU utilization is at 30% during training. What do you do?\"* Write your answer, then tick the points you covered.",
     ["Measure: how long does a batch take to load, and how long does a step take? (for example, train on one batch that stays in memory)", "More workers, pin_memory, persistent_workers, prefetching", "Do expensive, always identical work once in advance (resize, decode, pack into larger files)", "Check where the data are: a slow network drive, millions of small files", "Keep only random augmentation in __getitem__, or move it to the GPU"], "Start with measuring. Anyone who begins with \"more workers\" has often guessed right, but hasn't shown how they'd know.", {}),
])

APPLY, SOLUTION = output_apply(r"""
**From the folder to the batch, all by yourself.** You write everything in the notebook, without using `DataLoader`. The tests are waiting there, too, and tell you what's still wrong.

When a milestone is right, your code is used for something real, and prints an **output**: the inventory of a folder, a picture that was delivered in mixed pieces, and the result of a network that was fed by your pipeline. Copy the three outputs, paste them into the editor here, and run the tests. (Spaces and line breaks don't matter, and the last percentage may be a little different for you.)

[Open the notebook in Colab](https://colab.research.google.com/github/yellowgram1543/VEXT/blob/master/notebooks/c3-3-datasets-and-dataloaders.ipynb) (the milestones are under *Part 3: Apply*).

1. `DigitFolder`: 1,797 files, three of them empty, and no picture is opened too early.
2. `Loader`: your own `DataLoader`, which mixes, cuts and collects.
3. `split_by_writer`, `statistics`, `Prepared`: an honest split, the right numbers, and random shifts.

Before you start: what could go wrong in this pipeline *without* an error message? Write three things into your plan.""", [A1, A2, A3], [
    ("The folder", "A dataset that only opens what's needed. Output: an inventory."), ("Your own DataLoader", "Mixing, batches, and the last small one. Output: a picture."), ("The whole pipeline", "Split by writer, mean and spread, and variation. Output: the result on new writers.")], allow={3: {2: (80, 100)}})
open(os.path.join(HERE, "solutions", SLUG + ".apply.py"), "w", encoding="utf-8").write("# The outputs that the notebook prints. The solutions of the milestones are in ../c3_3_data.py\n" + SOLUTION)

write_chapter(MODULE, "pt-data", SLUG, "Datasets and DataLoaders", [
    ("dataset", "An object that knows how many examples there are, and what number i looks like."),
    ("DataLoader", "Fetches examples from a dataset and makes batches out of them, mixed if you like, and with helpers."),
    ("sampler", "Decides in which order the numbers of the examples are drawn."),
    ("collate function", "Turns a list of examples into one batch."),
    ("augmentation", "Random variations of the training examples that don't change the right answer."),
    ("padding", "Filling up short examples so that all of them in a batch have the same length."),
    ("mask", "A table of True and False that says which places are real, and which were only filled up."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, APPLY)
