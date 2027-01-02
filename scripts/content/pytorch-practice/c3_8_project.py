"""
Generates C3.8 "Final Project: Whom Should the Bank Call First?" and its notebook notebooks/c3-8-final-project.ipynb (in our own words).

Data: Bank Marketing (S. Moro, P. Cortez, P. Rita 2014, UCI Machine Learning Repository, CC BY 4.0).

Run from the repo root (needs torch, pandas and scikit-learn; loads the data, 6 MB):
    python3 scripts/content/pytorch-practice/c3_8_project.py
Check with scripts/content/verify_chapter.py (this doesn't need torch).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from chapter_kit import *  # noqa: E402,F403
from notebook_kit import Notebook, output_apply, output_question  # noqa: E402

import torch  # noqa: E402

MODULE, SLUG = "pytorch-practice", "08-final-project"
torch.set_num_threads(2)

nb = Notebook("c3-8-final-project", "C3.8 Final Project: Whom Should the Bank Call First?", r"""
This notebook belongs to the VEXT chapter *Final Project*. It has three parts:

1. **Lesson cells:** the project, step by step. Guess first, then run.
2. **Practice:** two detective problems.
3. **Apply:** three milestones, and your own solution.

**The data are real:** 41,188 phone calls of a Portuguese bank, in order of time, from May 2008 to November 2010. The bank wanted to sell a savings product. (*Bank Marketing*, S. Moro, P. Cortez and P. Rita, 2014, UCI Machine Learning Repository, licence CC BY 4.0.)

Run the first cell below before anything else. Your changes are only kept if you choose *File → Save a copy in Drive*.
""", """import copy
import json
import math
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')
ADDRESS = 'https://raw.githubusercontent.com/selva86/datasets/c943fa8851270387c44d26efb0f9c0aac1559e11/bank-additional-full.csv'
file = Path(tempfile.gettempdir()) / 'bank.csv'
if not file.exists():
    pd.read_csv(ADDRESS, sep=';').to_csv(file, index=False)
raw = pd.read_csv(file)                                     # exactly as it comes from the bank
raw['y'] = (raw.y == 'yes').astype(int)

TEXT = ['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'day_of_week', 'poutcome']
NUMBERS = ['age', 'campaign', 'pdays', 'previous']
table = raw.drop_duplicates().reset_index(drop=True)        # the first step of cleaning is already done here
START, BLOCK = 28000, 1000                                  # from call number 28,000 on, we test, 1,000 calls at a time
WORDS = {c: sorted(table[c][:START].unique()) for c in TEXT}      # only words that were already known in the PAST


def simple_features(t):
    \"\"\"An ordinary table of numbers for simple models: one column for each word, and a few numbers.\"\"\"
    parts = [np.stack([(t[c] == w).to_numpy(np.float32) for w in WORDS[c]], 1) for c in TEXT]
    known = (t.pdays != 999).to_numpy(np.float32)
    parts.append(np.stack([t.age / 50 - 0.8, np.log1p(t.campaign), np.log1p(t.previous), known, known * t.pdays / 10], 1))
    return np.concatenate(parts, 1).astype(np.float32)


def yes_count(score, y, share=0.3):
    \"\"\"In each block of 1,000 calls, the bank can only make 300. How many people say yes, altogether?\"\"\"
    score, y, total = np.asarray(score, float), np.asarray(y), 0
    for a in range(0, len(y), BLOCK):
        best = np.argsort(-score[a:a + BLOCK], kind='stable')[:int(share * len(y[a:a + BLOCK]))]
        total += int(y[a:a + BLOCK][best].sum())
    return total


def by_rule(rule, y):
    \"\"\"The same for a simple rule. People with the same value are drawn by lot, and the mean of 20 draws is taken.\"\"\"
    dice = np.random.default_rng(0)
    return round(np.mean([yes_count(np.asarray(rule, float) + 1e-6 * dice.random(len(y)), y) for _ in range(20)]))


print(f'{len(raw):,} calls, {raw.shape[1]} columns')""")

nb.text("## Part 1: The project")
C_LOOK = nb.code("u-nb-look", "Look at it first", """print(raw.iloc[20000].to_dict())
print(f'said yes: {raw.y.mean():.1%}')
print('most frequent jobs:', raw.job.value_counts().head(4).to_dict())
print('age: from', raw.age.min(), 'to', raw.age.max(), '| calls to the same person: up to', raw.campaign.max())
print('always saying no would be right in', f'{1 - raw.y.mean():.1%} of the cases')""", "One line is one phone call. Of 100 people who are called, how many say yes to a savings product?")
C_DETECTIVE = nb.code("u-nb-detective", "What's wrong with this table?", """print('empty fields      :', int(raw.isna().sum().sum()), '(!)')
print('the word "unknown":', {c: int(n) for c, n in (raw == 'unknown').sum().items() if n})
print('exact duplicates  :', int(raw.duplicated().sum()))
print('pdays, days since the last contact:', raw.pdays.value_counts().head(3).to_dict())
never = raw.pdays == 999                                    # 999 = was never contacted before?
print('999, but contacted in an earlier campaign:', int((never & (raw.previous > 0)).sum()))
print('calls with a duration of 0 seconds:', int((raw.duration == 0).sum()), '| of them said yes:', int(raw.y[raw.duration == 0].sum()))""", "Not a single field is empty. Is the table therefore complete?")
C_LEAK = nb.code("u-nb-leak", "A column that's too good", """for c in ('duration', 'age', 'campaign', 'previous'):
    a = roc_auc_score(raw.y, raw[c])
    print(f'{c:<9} alone: {max(a, 1 - a):.2f}')              # 0.5 = worthless, 1.0 = perfect (B1.6)
long, short = raw.duration > 600, raw.duration < 60
print(f'calls longer than 10 minutes: {raw.y[long].mean():.0%} yes | shorter than 1 minute: {raw.y[short].mean():.2%} yes')""", "One single column sorts the calls nearly perfectly. Which one, and why must you not use it?")
C_TIME = nb.code("u-nb-time", "The world doesn't stand still", """for a in range(0, 41000, 5000):
    part = raw.iloc[a:a + 5000]
    print(f'calls {a:>6,} to {a + len(part):>6,}: {part.y.mean():>4.0%} yes | interest rate {part.euribor3m.mean():.1f}% | successful before: {(part.poutcome == "success").mean():.0%}')""", "The calls are in order of time. Is the share of yes the same at the beginning and at the end?")
C_SPLIT = nb.code("u-nb-split", "Three examinations, three grades", """X = simple_features(table)
y = table.y.to_numpy()
with_duration = np.concatenate([X, np.log1p(table.duration.to_numpy(np.float32))[:, None]], 1)

def grade(X, train, test):
    model = LogisticRegression(max_iter=500, C=0.1).fit(X[train], y[train])
    return roc_auc_score(y[test], model.predict_proba(X[test])[:, 1])
n = len(y)
mixed = np.random.default_rng(0).permutation(n)
print(f'mixed at random, with the duration : {grade(with_duration, mixed[:START], mixed[START:]):.2f}')
print(f'mixed at random, without it        : {grade(X, mixed[:START], mixed[START:]):.2f}')
inside = np.mean([roc_auc_score(y[a:a + BLOCK], LogisticRegression(max_iter=500, C=0.1).fit(X[:START], y[:START]).predict_proba(X[a:a + BLOCK])[:, 1]) for a in range(START, n, BLOCK)])
print(f'trained on the past, tested on the future, within each 1,000 calls: {inside:.2f}')""", "The same model, three ways of examining it. Which of the three grades would you show to the bank?")
C_RULE = nb.code("u-nb-rule", "First of all, a rule without any learning", """future = table.iloc[START:].reset_index(drop=True)
y = future.y.to_numpy()
rule = 2.0 * (future.poutcome == 'success') + 1.0 * (future.contact == 'cellular')      # said yes last time? Has a mobile phone?
best = sum(min(300, int(y[a:a + BLOCK].sum())) for a in range(0, len(y), BLOCK))
print(f'{len(future):,} calls in the future, {y.sum():,} of them would say yes. The bank can only make 30% of the calls')
print('called at random    :', by_rule(np.zeros(len(y)), y), 'yes')
print('called by the rule  :', by_rule(rule, y), 'yes')
print('if you knew it all  :', best, 'yes')""", "*Call first whoever said yes last time.* How much better is this one sentence than chance?")
C_EMBED = nb.code("u-nb-embed", "Words become numbers that can be learned", """torch.manual_seed(0)
past = table.iloc[:START]
words = sorted(past.job.unique())
number = {w: i + 1 for i, w in enumerate(words)}            # 0 stays free for words that are not known
codes = torch.tensor([number.get(w, 0) for w in ['student', 'retired', 'astronaut']])
print('codes:', codes.tolist())
job = nn.Embedding(len(words) + 1, 4)                       # a table: one row with 4 numbers per job
print('each job becomes', tuple(job(codes).shape[1:]), 'numbers, and they are learned')
print('as one column per word:', len(words) + 1, 'columns for the job alone')
print('all the text columns together:', sum(past[c].nunique() for c in TEXT), 'words')""", "Student, retired, astronaut. How does a network calculate with jobs, and what happens with one that it has never seen?")
C_NET = nb.code("u-nb-net", "A network, trained once and then used for a year and a half", """X = torch.tensor(simple_features(table))
y = torch.tensor(table.y.to_numpy(), dtype=torch.float32)
future = table.y.to_numpy()[START:]

def train_net(now, seed=0, epochs=6):
    torch.manual_seed(seed)
    cut = int(0.9 * now)                                    # the last tenth of the past: for stopping at the right time
    net = nn.Sequential(nn.Linear(X.shape[1], 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    best, kept = math.inf, None
    for _ in range(epochs):
        net.train()
        for j in torch.randperm(cut).split(256):
            loss = F.binary_cross_entropy_with_logits(net(X[j])[:, 0], y[j])
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        net.eval()
        with torch.no_grad(): v = F.binary_cross_entropy_with_logits(net(X[cut:now])[:, 0], y[cut:now]).item()
        if v < best: best, kept = v, copy.deepcopy(net.state_dict())
    net.load_state_dict(kept)
    return net.eval()

ask = lambda net, x: net(x)[:, 0].detach().numpy()
once = np.mean([yes_count(ask(train_net(START, s), X[START:]), future) for s in range(3)])
parts = [ask(train_net(a), X[a:a + BLOCK]) for a in range(START, len(y), BLOCK)]       # before each new block: learn again from EVERYTHING up to now
again = yes_count(np.concatenate(parts), future)
chance = by_rule(np.zeros(len(future)), future)
print('trained once         : better than chance by', f'{once / chance - 1:.0%}')
print('trained again and again: better than chance by', f'{again / chance - 1:.0%}')""", "First: train once, and use the network for a year and a half. Then: train again after every 1,000 calls. What does it bring?")
C_CALIBRATION = nb.code("u-nb-calibration", "Does 20% mean 20%?", """X, y = simple_features(table), table.y.to_numpy()
def learn(train): return LogisticRegression(max_iter=500, C=0.1).fit(X[train], y[train])
old = learn(np.arange(START))
for name, a in (('shortly after the training', 28000), ('at the end', 40000)):
    block = np.arange(a, min(a + 1000, len(y)))
    fresh = learn(np.arange(a - 4000, a))                   # only the last 4,000 calls
    print(f'{name:<27}: old model says {old.predict_proba(X[block])[:, 1].mean():.0%} | fresh model {fresh.predict_proba(X[block])[:, 1].mean():.0%} | really {y[block].mean():.0%}')""", "On average, the model says: 7 of 100 will say yes. Is that still true a year and a half later?")
C_GROUPS = nb.code("u-nb-groups", "Whom does the model pass over?", """X, y = simple_features(table), table.y.to_numpy()
score = np.zeros(len(y))
for a in range(START, len(y), 2000):
    score[a:a + 2000] = LogisticRegression(max_iter=300, C=0.1).fit(X[:a], y[:a]).predict_proba(X[a:a + 2000])[:, 1]
future = table.iloc[START:].assign(score=score[START:])
future['called'] = future.groupby(np.arange(len(future)) // BLOCK).score.rank(ascending=False, method='first') <= 300
future['group'] = pd.cut(future.age, [0, 30, 45, 60, 120], labels=['up to 30', '31 to 45', '46 to 60', 'over 60'])
for g, part in future.groupby('group', observed=True):
    print(f'{g:<9} {len(part):>5} people | called: {part.called.mean():>4.0%} | would say yes: {part.y.mean():>4.0%} | found: {part.called[part.y == 1].mean():>4.0%} of those')""", "The bank may only call 30% of the people. Is every age group called equally often, and is that right?")
C_WORK = nb.code("r-nb-work", "The way you'd do it at work: a report that somebody can decide with", """card = {
    'name': 'who-to-call 1.0',
    'question': 'Which 30% of the people on the list should be called first?',
    'data': {'source': 'Bank Marketing, Moro, Cortez, Rita 2014, CC BY 4.0', 'calls': len(table), 'period': 'May 2008 to November 2010', 'duplicates removed': len(raw) - len(table)},
    'not used': {'duration': 'only known after the call', 'month and interest rates': 'the same for everybody on one day, so they do not help to choose'},
    'examination': 'trained on the past, tested on the next 1,000 calls, 14 times',
    'known weaknesses': ['the share of yes rose from 3% to 50% during the period: probabilities are wrong, only the order is used', 'one bank, one country, one product'],
    'do not use for': ['credit decisions', 'refusing somebody a product'],
    'learn again': 'after every 1,000 calls, or if the result is no better than the simple rule for two blocks in a row',
}
path = Path(tempfile.gettempdir()) / 'who-to-call.json'
path.write_text(json.dumps(card, indent=2))
for k, v in json.loads(path.read_text()).items():
    print(f'{k}:', v if isinstance(v, str) else '; '.join(f'{a}: {b}' for a, b in v.items()) if isinstance(v, dict) else '; '.join(v))""", "A model without a description is worthless in a year. What has to be in it so that a stranger can decide whether he may use it?")
C_MONEY = nb.code("r-nb-money", "How many calls are worth it?", """X, y = simple_features(table), table.y.to_numpy()
a = 36000
p = LogisticRegression(max_iter=500, C=0.1).fit(X[a - 4000:a], y[a - 4000:a]).predict_proba(X[a:a + 1000])[:, 1]
order, really = np.argsort(-p), y[a:a + 1000]
cost, gain = 6, 20                                          # euros: one call, and one yes
profit = np.cumsum(gain * really[order] - cost)
print(f'a call is worth it from a probability of {cost / gain:.0%} on')
for k in (100, 300, 1000):
    print(f'the best {k:>4} calls: {really[order[:k]].mean():.0%} yes, profit {"positive" if profit[k - 1] > 0 else "negative"}, {profit[k - 1] / k:+.1f} euros per call')
print('the first 300 earn more per call than all 1,000 together:', profit[299] / 300 > profit[-1] / 1000)""", "A call costs 6 euros, and a yes brings in 20. From which probability on should the bank call?")

# ---------------------------------------------------------------------------
# Practice and Apply in the notebook
# ---------------------------------------------------------------------------
nb.text("## Part 2: Practice\n\nWrite your solution, run the cell, and then run the check cell under it. When the tests pass, it prints an output. Paste it on the page, in the *Practice* stage.")
P1 = nb.problem("Practice 1: The data detective", """
Write `inspect(t, answer)`, a tool that you can use for *any* table. `t` is a pandas table, and `answer` is the name of the column with 0 and 1. Return a dictionary:

- `duplicates`: how many lines are an exact repetition of an earlier one.
- `unknown`: a dictionary *column → how many*: only text columns in which the words `unknown`, `?`, `na` or an empty text appear (capital letters and spaces at the edge don't matter). Columns without any are left out.
- `codes`: a dictionary *column → value*: numeric columns (without the answer) whose **largest** value looks like a code for "missing": it consists only of nines (at least two of them, such as 99 or 999), **and** it's more than 5 times as large as the largest one of the other values.
- `too_good`: a sorted list of the numeric columns (without the answer) that alone reach an AUC of 0.8 or more (or 0.2 or less) with `roc_auc_score`.
""", """def inspect(t, answer):
    # TODO
    pass""", """def inspect(t, answer):
    out = {"duplicates": int(t.duplicated().sum()), "unknown": {}, "codes": {}, "too_good": []}
    for c in t.columns:
        if c == answer:
            continue
        if not pd.api.types.is_numeric_dtype(t[c]):
            n = int(t[c].astype(str).str.strip().str.lower().isin(["unknown", "?", "na", ""]).sum())
            if n:
                out["unknown"][c] = n
            continue
        top = t[c].max()
        rest = t[c][t[c] != top]
        digits = str(int(top)) if top == int(top) else ""
        if len(digits) >= 2 and set(digits) == {"9"} and len(rest) and top > 5 * rest.max():
            out["codes"][c] = int(top)
        a = roc_auc_score(t[answer], t[c])
        if max(a, 1 - a) >= 0.8:
            out["too_good"].append(c)
    out["too_good"].sort()
    return out""", '''def check():
    rng = np.random.default_rng(0)
    n = 200
    bought = rng.integers(0, 2, n)
    t = pd.DataFrame({"city": ["Patna"] * n, "phone": rng.integers(10, 60, n), "wait": rng.integers(0, 12, n), "score": rng.integers(0, 99, n), "after": bought * 5.0 + rng.normal(size=n), "minus": -bought * 5.0 + rng.normal(size=n), "bought": bought})
    t.loc[:4, "city"], t.loc[5, "city"], t.loc[6, "city"] = " Unknown", "?", ""
    t.loc[10:19, "wait"], t.loc[20, "score"] = 99, 99
    t = pd.concat([t, t.iloc[[30, 31, 31]]], ignore_index=True)
    out = inspect(t, "bought")
    assert out is not None, "inspect returns nothing yet"
    assert out["duplicates"] == 3, f"3 lines are repetitions, and not {out['duplicates']}"
    assert out["unknown"] == {"city": 7}, f"unknown: {out['unknown']}. Spaces and capital letters don't matter, and an empty text counts as well"
    assert "score" not in out["codes"], "score goes up to 98 anyway. There, 99 is an ordinary value"
    assert out["codes"] == {"wait": 99}, f"codes: {out['codes']}. In `wait`, all the others are below 12, and then suddenly comes 99"
    assert out["too_good"] == ["after", "minus"], f"too_good: {out['too_good']}. A column can also be too good the other way round, and the answer itself doesn't count"
    # And now for real
    found = inspect(raw, "y")
    lines = [f"duplicates: {found['duplicates']}", "unknown: " + ", ".join(f"{k} {v}" for k, v in sorted(found["unknown"].items(), key=lambda x: -x[1]))]
    return "\\n".join(lines + [f"codes: {found['codes']}", f"too good to be true: {', '.join(found['too_good'])}"])''')
P2 = nb.problem("Practice 2: The grade that was too good", """
Somebody has written this preparation, and proudly reports 0.86. Repair it so that the grade becomes honest. We're not telling you how many mistakes it contains. `prepare(t)` gets the raw table, and returns `(Xtr, ytr, Xte, yte)`:

- Only the columns in `NUMBERS`, plus **one** more at the end: `1.0` if the person had already been contacted, and otherwise `0.0`. For people who were never contacted (999), `pdays` becomes 0.
- Training: the first 70% of the calls. Testing: the rest. (`int(0.7 * n)`, after the duplicates have been removed.)
- Each column: minus the mean, divided by the standard deviation (`.std()` of NumPy).
""", """def prepare(t):
    t = t.sample(frac=1, random_state=0)
    X = t[["duration"] + NUMBERS].to_numpy(float)
    X = (X - X.mean(0)) / X.std(0)
    y = t.y.to_numpy()
    cut = int(0.7 * len(t))
    return X[:cut], y[:cut], X[cut:], y[cut:]""", """def prepare(t):
    t = t.drop_duplicates()
    known = (t.pdays != 999).to_numpy(float)
    X = t[NUMBERS].assign(pdays=t.pdays * known).to_numpy(float)
    X = np.concatenate([X, known[:, None]], 1)
    y = t.y.to_numpy()
    cut = int(0.7 * len(t))
    mean, std = X[:cut].mean(0), X[:cut].std(0)
    X = (X - mean) / std
    return X[:cut], y[:cut], X[cut:], y[cut:]""", '''def check():
    keep = raw.copy()
    out = prepare(raw)
    assert out is not None, "prepare returns nothing yet"
    Xtr, ytr, Xte, yte = out
    assert raw.equals(keep), "the raw table has been changed"
    assert len(Xtr) + len(Xte) == 41176, "the 12 duplicates are still in it, and can be in the training and in the test at the same time"
    assert ytr.mean() < 0.06 < 0.2 < yte.mean(), "the calls have been mixed. Train on the past, and test on the future"
    alone = [max(a, 1 - a) for a in (roc_auc_score(ytr, Xtr[:, i]) for i in range(Xtr.shape[1]))]
    assert max(alone) < 0.8, "one column is still too good to be true. Is it known BEFORE the call?"
    assert Xtr.shape[1] == 5, f"4 numbers and one column for 'already contacted': 5 columns, and not {Xtr.shape[1]}"
    assert len(np.unique(Xtr[:, 4])) == 2, "the last column should only contain two different values"
    clean = raw.drop_duplicates()
    never = (clean.pdays == 999).to_numpy()
    both = np.concatenate([Xtr[:, 2], Xte[:, 2]])
    assert both[never].max() <= both[~never].min() + 1e-9, "999 is still being treated as an ordinary number of days"
    assert np.allclose(Xtr.mean(0), 0, atol=1e-9) and np.allclose(Xtr.std(0), 1, atol=1e-9), "mean and standard deviation: only from the training part"
    # And now for real
    def grade(Xtr, ytr, Xte, yte):
        return roc_auc_score(yte, LogisticRegression(max_iter=500).fit(Xtr, ytr).predict_proba(Xte)[:, 1])
    t = raw.sample(frac=1, random_state=0)
    X = t[["duration"] + NUMBERS].to_numpy(float)
    X, y, cut = (X - X.mean(0)) / X.std(0), t.y.to_numpy(), int(0.7 * len(t))
    return f"before: {grade(X[:cut], y[:cut], X[cut:], y[cut:]):.2f}\\nhonest: {grade(*out):.2f}\\nshare of yes: {ytr.mean():.0%} in the training, {yte.mean():.0%} in the test"''')

nb.text("## Part 3: Apply\n\nYour own solution. Paste the three outputs on the page, in the *Apply* stage.")
A1 = nb.problem("Milestone 1: The preparation", """
Write the class `Preparation`. It learns everything that it needs *only* from the past.

- `fit(t)`: remembers for each column in `TEXT` its words (sorted), and for the numbers their mean and standard deviation. Returns `self`.
- `codes(t)`: a tensor with whole numbers, shape (n, 9): for each text column (in the order of `TEXT`) the number of the word, counted from **1** in the sorted order. Words that didn't occur in `fit` get **0**.
- `numbers(t)`: a float32 tensor, shape (n, 5): `age`, `log1p(campaign)`, `pdays` (0 for 999), `log1p(previous)`, and *already contacted* (1 or 0). Each column minus the mean and divided by the standard deviation **from `fit`** (plus `1e-6`).
- `sizes`: after `fit`, a list with the number of possible codes for each text column (so the number of words + 1).
""", """class Preparation:
    def fit(self, t):
        # TODO
        return self

    def codes(self, t):
        # TODO
        pass

    def numbers(self, t):
        # TODO
        pass""", """class Preparation:
    def fit(self, t):
        self.words = {c: {w: i + 1 for i, w in enumerate(sorted(t[c].unique()))} for c in TEXT}
        self.sizes = [len(w) + 1 for w in self.words.values()]
        X = self._plain(t)
        self.mean, self.std = X.mean(0), X.std(0)
        return self

    def _plain(self, t):
        known = (t.pdays != 999).to_numpy(float)
        return np.stack([t.age, np.log1p(t.campaign), t.pdays * known, np.log1p(t.previous), known], 1)

    def codes(self, t):
        return torch.tensor(np.stack([t[c].map(self.words[c]).fillna(0).to_numpy(np.int64) for c in TEXT], 1))

    def numbers(self, t):
        return torch.tensor((self._plain(t) - self.mean) / (self.std + 1e-6), dtype=torch.float32)""", '''def check():
    past, later = table.iloc[:3000].copy(), table.iloc[30000:30500].copy()
    p = Preparation().fit(past)
    c = p.codes(later)
    assert c is not None, "codes returns nothing yet"
    assert tuple(c.shape) == (500, 9) and c.dtype == torch.int64, "codes: (n, 9), whole numbers"
    words = sorted(past.job.unique())
    want = [words.index(w) + 1 if w in words else 0 for w in later.job]
    assert c[:, 0].tolist() == want, "the codes of the jobs aren't right: count the sorted words of the PAST, starting from 1"
    strange = later.copy()
    strange["job"] = "astronaut"
    assert p.codes(strange)[:, 0].eq(0).all(), "a word that didn't occur in fit has to get 0"
    assert p.sizes == [past[col].nunique() + 1 for col in TEXT], "sizes: number of words + 1"
    x = p.numbers(past)
    assert x is not None, "numbers returns nothing yet"
    assert tuple(x.shape) == (3000, 5) and x.dtype == torch.float32, "numbers: (n, 5), float32"
    assert abs(x[:, :2].mean()) < 1e-3 and abs(x[:, 1].std() - 1) < 1e-2, "on the past itself: mean 0, and standard deviation 1"
    a = p.numbers(later)
    assert abs(a[0, 0].item() - (later.age.iloc[0] - past.age.mean()) / (past.age.std(ddof=0) + 1e-6)) < 1e-3, "use mean and standard deviation from fit, and don't calculate them anew"
    q = Preparation().fit(table.iloc[:30000])
    k = q.numbers(table.iloc[30000:])
    contacted = (table.pdays.iloc[30000:] != 999).to_numpy()
    assert k[~contacted, 2].unique().numel() == 1 and k[contacted, 4].min() > k[~contacted, 4].max(), "999 isn't a number of days: pdays = 0, and the last column = 0"
    # And now for real
    p = Preparation().fit(table.iloc[:START])
    code = p.codes(table.iloc[START:])
    return f"{START:,} calls from the past\\ncodes per column: {p.sizes}\\nnew words in the future: {int((code == 0).sum())}\\nalready contacted: {(table.pdays[:START] != 999).mean():.1%} in the past, {(table.pdays[START:] != 999).mean():.1%} in the future"''')
A2 = nb.problem("Milestone 2: The network and the judgement", """
- `CallNet(sizes, numbers, width, drop)`: a module. For each text column an `nn.Embedding` with `min(8, (size + 1) // 2)` numbers. All of them together with the numbers → `Linear` to `width`, ReLU, dropout → `Linear` to 1. `forward(x, c)` gets the numbers and the codes, and returns **scores** with the shape (n,), without a sigmoid. For the codes, start the embeddings in `self.tables` (a `ModuleList`).
- `auc(score, y)`: the probability that a randomly chosen *yes* has a higher score than a randomly chosen *no*. Equal scores count half. Without scikit-learn, and without a loop over all the pairs in Python. `score` and `y` are NumPy arrays.
- `best_share(score, y, share)`: how large is the share of yes among the best `int(share * n)` calls? For equal scores, the earlier one comes first (`kind="stable"`).
""", """class CallNet(nn.Module):
    def __init__(self, sizes, numbers, width, drop):
        super().__init__()
        # TODO

    def forward(self, x, c):
        # TODO
        pass


def auc(score, y):
    # TODO
    pass


def best_share(score, y, share):
    # TODO
    pass""", """class CallNet(nn.Module):
    def __init__(self, sizes, numbers, width, drop):
        super().__init__()
        self.tables = nn.ModuleList([nn.Embedding(s, min(8, (s + 1) // 2)) for s in sizes])
        total = numbers + sum(t.embedding_dim for t in self.tables)
        self.rest = nn.Sequential(nn.Linear(total, width), nn.ReLU(), nn.Dropout(drop), nn.Linear(width, 1))

    def forward(self, x, c):
        parts = [x] + [t(c[:, i]) for i, t in enumerate(self.tables)]
        return self.rest(torch.cat(parts, 1)).squeeze(1)


def auc(score, y):
    yes, no = np.sort(score[y == 1]), np.sort(score[y == 0])
    below = np.searchsorted(no, yes, side="left")
    upto = np.searchsorted(no, yes, side="right")
    return float((below + upto).sum() / 2 / (len(yes) * len(no)))


def best_share(score, y, share):
    best = np.argsort(-score, kind="stable")[:int(share * len(y))]
    return float(y[best].mean())""", '''def check():
    torch.manual_seed(0)
    net = CallNet([5, 20, 3], 4, 16, 0.5)
    x, c = torch.randn(6, 4), torch.tensor([[0, 19, 2]] * 6)
    out = net(x, c)
    assert out is not None, "CallNet returns nothing yet"
    assert tuple(out.shape) == (6,), f"one score per call, shape (6,), and not {tuple(out.shape)}"
    assert [tuple(t.weight.shape) for t in net.tables] == [(5, 3), (20, 8), (3, 2)], "embeddings with min(8, (size + 1) // 2) numbers"
    assert sum(p.numel() for p in net.parameters()) == 15 + 160 + 6 + (4 + 13) * 16 + 16 + 17, "the number of weights isn't right"
    net.eval()
    with torch.no_grad():
        before = net(x, c)
        net.tables[1].weight[19] += 5
        assert not torch.allclose(before, net(x, c)), "the codes have no influence on the score"
    a = auc(np.array([0.9, 0.8, 0.3, 0.1]), np.array([1, 0, 1, 0]))
    assert a is not None, "auc returns nothing yet"
    assert abs(a - 0.75) < 1e-9, "3 of the 4 pairs (yes, no) are in the right order"
    assert abs(auc(np.zeros(10), np.array([1, 0] * 5)) - 0.5) < 1e-9, "equal scores count half"
    rng = np.random.default_rng(0)
    s, y = rng.integers(0, 50, 20000) / 7, rng.integers(0, 2, 20000)
    assert abs(auc(s, y) - roc_auc_score(y, s)) < 1e-9
    b = best_share(np.array([1.0, 3.0, 3.0, 2.0]), np.array([1, 0, 1, 1]), 0.5)
    assert b is not None and abs(b - 0.5) < 1e-9, "the best two are numbers 1 and 2"
    assert best_share(np.array([3.0, 3.0]), np.array([1, 0]), 0.5) == 1.0, "for equal scores, the earlier one comes first"
    # And now for real: does the network agree with a simple idea?
    p = Preparation().fit(table.iloc[:START])
    part = table.iloc[START:]
    y = part.y.to_numpy()
    rule = (part.poutcome == "success").to_numpy(float)
    net = CallNet(p.sizes, 5, 64, 0.3).eval()
    with torch.no_grad():
        s = net(p.numbers(part), p.codes(part)).numpy()
    return f"weights: {sum(q.numel() for q in net.parameters())}\\nthe rule 'said yes last time', over the whole future: auc {auc(rule, y):.2f}\\namong its best 10%: {best_share(rule, y, 0.1):.0%} yes, and altogether {y.mean():.0%}\\nthe network knows nothing yet: {abs(auc(s, y) - 0.5) < 0.2}"''')
A3_TEXT = """
- `walk(t, make_scores, start, block)`: goes through the future block by block. Before each block, `make_scores(past, now)` is called: `past` is the table of **all** the calls before this block, and `now` is the table of the block **without the column `y`** (and with a fresh index for both, `reset_index(drop=True)`). It returns one score per call. Return all the scores together, as one NumPy array.
- `my_scores(past, now)`: **your own solution.** Any model is allowed: your `CallNet`, several of them, something linear, a rule, or a mixture. Only columns that are known before the call (not `duration`).

The examination: 13,176 calls in the future, in blocks of 1,000. In each block, the best 30% are called. Calling at random gives about 950 yes, and the simple rule about 1,250. Yours has to find **at least 1,300**. (The check takes one to three minutes.)
"""
A3_SOLUTION = """def walk(t, make_scores, start, block):
    out = []
    for a in range(start, len(t), block):
        past = t.iloc[:a].reset_index(drop=True)
        now = t.iloc[a:a + block].drop(columns="y").reset_index(drop=True)
        out.append(np.asarray(make_scores(past, now), float))
    return np.concatenate(out)


def my_scores(past, now):
    p = Preparation().fit(past)
    x, c, y = p.numbers(past), p.codes(past), torch.tensor(past.y.to_numpy(), dtype=torch.float32)
    xn, cn = p.numbers(now), p.codes(now)
    total = np.zeros(len(now))
    for seed in range(3):
        torch.manual_seed(seed)
        net = CallNet(p.sizes, 5, 32, 0.3)
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.05)
        for _ in range(4):
            net.train()
            for j in torch.randperm(len(y)).split(512):
                loss = F.binary_cross_entropy_with_logits(net(x[j], c[j]), y[j])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        net.eval()
        with torch.no_grad():
            total += torch.sigmoid(net(xn, cn)).numpy()
    return total"""
A3 = nb.problem("Milestone 3: Your solution, examined as in real life", A3_TEXT, """def walk(t, make_scores, start, block):
    # TODO
    pass


def my_scores(past, now):
    # TODO: your own solution
    return np.zeros(len(now))""", A3_SOLUTION, '''def check():
    small, seen = table.iloc[:250].reset_index(drop=True), []
    def spy(past, now):
        seen.append((len(past), len(now), "y" in past.columns, "y" in now.columns, past.index[0], now.index[0]))
        return np.full(len(now), float(len(past)))
    out = walk(small, spy, 100, 60)
    assert out is not None, "walk returns nothing yet"
    assert [s[:2] for s in seen] == [(100, 60), (160, 60), (220, 30)], f"past and block: {[s[:2] for s in seen]}. Before each block, everything before it is the past"
    assert all(s[2] for s in seen) and not any(s[3] for s in seen), "the model mustn't see the answers of the block, but it needs those of the past"
    assert all(s[4] == 0 and s[5] == 0 for s in seen), "a fresh index for both tables"
    assert isinstance(out, np.ndarray) and out.shape == (150,) and out[0] == 100 and out[-1] == 220
    hidden = table.copy()
    used = set()
    class Spy(pd.DataFrame):
        @property
        def _constructor(self): return Spy
        def __getitem__(self, k):
            used.update([k] if isinstance(k, str) else k if isinstance(k, list) else [])
            return super().__getitem__(k)
        def __getattr__(self, k):
            if k == "duration": used.add(k)
            return super().__getattr__(k)
    my_scores(Spy(table.iloc[:2000]), Spy(table.iloc[2000:2100].drop(columns="y").reset_index(drop=True)))
    assert "duration" not in used, "duration is only known after the call"
    y = table.y.to_numpy()[START:]
    got = yes_count(walk(table, my_scores, START, BLOCK), y)
    assert got >= 1300, f"{got} yes. The simple rule finds about 1,250. Train on all of the past, and keep the network small. Averaging several networks also helps"
    future = table.iloc[START:]
    chance = by_rule(np.zeros(len(y)), y)
    rule = by_rule(2.0 * (future.poutcome == "success") + (future.contact == "cellular"), y)
    line = yes_count(walk(table, lambda past, now: LogisticRegression(max_iter=300, C=0.1).fit(simple_features(past), past.y).predict_proba(simple_features(now))[:, 1], START, BLOCK), y)
    print(f"by chance {chance}, simple rule {rule}, logistic regression {line}, YOU {got}. Write these numbers into your report!")
    return f"13,176 calls, 14 blocks, each time trained only on the past\\nbetter than the simple rule: {got > rule}\\nyes among the calls made: {got / 3952:.0%}, and by chance {chance / 3952:.0%}"''')
nb.text("""## Finished?

Paste the three outputs on the page. And then write your **report**, one page, for the head of the call centre: the question, the data, how you examined it, the result (with chance, the simple rule and logistic regression next to it), what the model can't do, and your recommendation. Put the notebook and the report on GitHub. This is a project that you can show in a job interview.""")
nb.save()

# ---------------------------------------------------------------------------
# The table on the page: who finds how many?
# ---------------------------------------------------------------------------
N = dict(nb.names) | nb.solved
np, table, START, BLOCK, yes_count, by_rule, simple_features, LogisticRegression = (N[k] for k in ("np", "table", "START", "BLOCK", "yes_count", "by_rule", "simple_features", "LogisticRegression"))
future, past = table.iloc[START:], table.iloc[:START].reset_index(drop=True)
truth = future.y.to_numpy()
linear = lambda p, n: LogisticRegression(max_iter=300, C=0.1).fit(simple_features(p), p.y).predict_proba(simple_features(n))[:, 1]
cell = "".join(c["source"] if isinstance(c["source"], str) else "".join(c["source"]) for c in nb.cells if c["cell_type"] == "code" and "def train_net(now" in "".join(c["source"]))
exec(cell.split("ask = lambda")[0], N)
ask = lambda net, x: net(x)[:, 0].detach().numpy()


def call_net(seed):
    """The solution of milestone 3, but with one single network."""
    code = A3_SOLUTION.replace("range(3)", f"({seed},)")
    names = dict(N)
    exec(code, names)
    return names["my_scores"]


SIMPLE_ONCE = [yes_count(ask(N["train_net"](START, s), N["X"][START:]), truth) for s in range(8)]
SIMPLE_AGAIN = [yes_count(np.concatenate([ask(N["train_net"](a, s), N["X"][a:a + BLOCK]) for a in range(START, len(table), BLOCK)]), truth) for s in range(3)]
CALL_ONCE = [yes_count(call_net(s)(past, future.drop(columns="y").reset_index(drop=True)), truth) for s in range(8)]
CALL_AGAIN = [yes_count(N["walk"](table, call_net(s), START, BLOCK), truth) for s in range(3)]
FOUND = [("By chance", [by_rule(np.zeros(len(truth)), truth)]), ("Simple rule, without any learning", [by_rule(2.0 * (future.poutcome == "success") + (future.contact == "cellular"), truth)]),
         ("Simple network, trained once (8 random starts)", SIMPLE_ONCE), ("Network with embeddings, trained once (8 random starts)", CALL_ONCE), ("Logistic regression, trained once", [yes_count(linear(past, future), truth)]),
         ("Simple network, trained again before each block (3 starts)", SIMPLE_AGAIN), ("Network with embeddings, trained again (3 starts)", CALL_AGAIN), ("Logistic regression, trained again", [yes_count(N["walk"](table, linear, START, BLOCK), truth)])]
print("found", *FOUND, sep="\n")
CALLS = sum(int(0.3 * len(truth[a:a + BLOCK])) for a in range(0, len(truth), BLOCK))
ROWS = [[k, f"{round(np.mean(v)):,}", f"{min(v):,} to {max(v):,}" if len(v) > 1 else "–", f"{100 * np.mean(v) / CALLS:.0f}%"] for k, v in FOUND]
chance, rule, s1, c1, l1, s2, c2, l2 = (np.mean(v) for _, v in FOUND)
assert chance < s1 < rule < c1 < c2 < l2 and rule < l1 < l2 and s1 < s2, (chance, rule, s1, c1, l1, s2, c2, l2)
assert max(SIMPLE_AGAIN + CALL_AGAIN) - min(SIMPLE_AGAIN + CALL_AGAIN) < 60 < 200 < max(SIMPLE_ONCE + CALL_ONCE) - min(SIMPLE_ONCE + CALL_ONCE)
assert round(l2) == 1369 and round(chance) == 947 and round(rule) == 1254 and int((past.pdays != 999).sum()) == 40
assert near((3 * 1 + 0) / 4, 0.75, 1e-9) and near(6 / 20, 0.3, 1e-9) and CALLS == 3952

TRACE = """calls = 3952
by_chance = 947
by_model = 1369
extra = by_model - by_chance
earned = extra * 20
per_call = by_model / calls
without = calls * 6
profit_model = by_model * 20 - without
profit_chance = by_chance * 20 - without"""

CODE_DRIFT = """import numpy as np
rng = np.random.default_rng(0)
# 10,000 customers in order of time. What people like changes slowly
n = 10_000
time = np.arange(n) / n
x = rng.normal(size=(n, 2))
taste = np.stack([1 - 2 * time, 2 * time - 0.5], 1)           # column 0 becomes unimportant, and column 1 important
y = (rng.random(n) < 1 / (1 + np.exp(-2 * (x * taste).sum(1)))).astype(float)

def learn(X, y, steps=200):
    w = np.zeros(X.shape[1])
    for _ in range(steps): w -= 0.5 * X.T @ (1 / (1 + np.exp(-X @ w)) - y) / len(y)
    return w
right = lambda w, i: ((x[i] @ w > 0) == y[i]).mean()

mixed = rng.permutation(n)
print(f'mixed at random           : {right(learn(x[mixed[:7000]], y[mixed[:7000]]), mixed[7000:]):.0%} right')
old = learn(x[:7000], y[:7000])
print(f'past -> future, once      : {right(old, np.arange(7000, n)):.0%} right')
blocks = [np.arange(a, a + 500) for a in range(7000, n, 500)]
print(f'again, from everything    : {np.mean([right(learn(x[:b[0]], y[:b[0]]), b) for b in blocks]):.0%} right')
print(f'again, from the last 1,500: {np.mean([right(learn(x[b[0] - 1500:b[0]], y[b[0] - 1500:b[0]]), b) for b in blocks]):.0%} right')"""

UNDERSTAND = [
    story("The Order From the Bank", r"""
A man in a grey suit drinks his chai standing up. He works at the bank across the street. He looks tired.

"We call people," he says. "All day long. Of a hundred, eleven say yes. The others are annoyed."

The niece has been learning for a year. She puts her notebook on the counter. "I could find out whom you should call first."

"Somebody has already done that for us. It was right in 94 of 100 cases. In the examination."

"And then?"

"Then we used it." He turns his glass. "You could just as well have rolled the dice."

Meena dries her hands. She doesn't understand anything about computers. But she asks: "Did it know beforehand how long the people would stay on the phone?"

The man looks at her. Then he takes out his telephone, and scrolls for a long time.

"How do you know that?" he says finally.

"Somebody who stays for ten minutes wants to buy something," says Meena. "I don't need a machine for that. But you only know it *afterwards*."

The niece opens a new page, and writes at the top: *What do we know BEFORE we call?* """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
This is the last chapter of Part C, and it's different from the others: **one single project, from the raw table to the recommendation.** With real data: 41,188 phone calls of a Portuguese bank, in order of time, from 2008 to 2010. In the middle of them lies the financial crisis.

There isn't much new theory. What's new is that nobody tells you what the next step is. Seven stages, as in every real project:

1. **The question:** what is to be decided?
2. **Look,** and distrust.
3. **The examination:** as in real life.
4. **The simple solution** as a yardstick.
5. **The model.**
6. **The judgement:** for whom is it good, and for whom isn't it?
7. **The report.**

You need B1 (judging models), C3.3 (honest splits), C3.4 (the loop) and C3.5 (saving). Take your time: two or three evenings are normal. A good place for a break is after stage 4."""),
    callout("u-question", "key-idea", "Stage 1: What is to be decided?", r"""
*"Predict who says yes"* isn't a question yet. Ask: **who does what differently with the answer?**

The bank has a list of 1,000 people for the week, and time for 300 calls. So the question is: *which 300?* From this, a lot follows:

- We don't need a yes or no, but an **order**.
- We don't need the accuracy. *Always no* would be right 89% of the time, and wouldn't sell anything.
- Our measure is: **how many people say yes among the 300?** The head of the call centre understands this without any explanation.
- And the most important sentence of the whole project: **we have to know it *before* the call.**

Write these four sentences down before you open the table. Later, when you have 20 columns in front of you, they'll tell you what's allowed."""),
    C_LOOK,
    callout("u-detective", "key-idea", "Stage 2: Look, and distrust", r"""
Real tables lie. Not out of malice, but because somebody was in a hurry, or because a program couldn't leave a field empty. So go through each column, and ask:

1. **What does it mean,** and who entered it?
2. **When was it known?** Before the decision, or only afterwards?
3. **What does "missing" look like here?** An empty field, `unknown`, `-1`, `999`, or the 1st of January 1900?
4. **Which values are impossible?** Age 200, a duration of 0 seconds.
5. **Is a column too good?** One that decides the question on its own has nearly always seen the answer."""),
    C_DETECTIVE,
    worked("u-we-detective", "Four finds", [
        ("No empty fields", "That sounds good, and means nothing. 8,597 people have `unknown` under *default* (have they ever not paid back a loan?). That's one in five!"),
        ("Is `unknown` worthless?", "No! Whoever doesn't want to answer this question tells you something, too. So keep it as a word of its own, and don't delete the line."),
        ("`pdays = 999`", "Days since the last contact. 999 means: *never*. A model that calculates with it believes that it was nearly three years ago. So: a column of its own, *already contacted: yes or no*, and 0 for the days."),
        ("999, but contacted in an earlier campaign?", "4,110 people! A contradiction in the data. Probably, the last contact was so long ago that it wasn't written down. We can't find out any more. But we write it in the report."),
        ("12 duplicates", "Hardly any. But if one of them is in the training and its twin in the test, that's a small leak. So out with them, *before* splitting."),
        ("How long does this take?", "In real projects, more than half of the time. Nobody will praise you for it. But nearly all the serious mistakes happen here.")],
        "Write down each find, and what you've decided. In a year, somebody will ask why 12 lines are missing."),
    C_LEAK,
    worked("u-we-leak", "The column that knows the answer", [
        ("`duration`", "How long the call lasted. On its own, it reaches an AUC of 0.82. No other column comes anywhere near."),
        ("Why is it so good?", "Somebody who's interested asks questions, and listens to the offer. Somebody who isn't hangs up. Of the calls under one minute, practically nobody said yes."),
        ("Why must we not use it?", "Because it only exists *after* the call. On Monday morning, when the list is being put in order, this column is empty."),
        ("How do you notice such a thing?", "Not from the numbers! The model only gets better. You notice it from the question: *when was this known?*"),
        ("And still", "On the internet, you'll find hundreds of solutions to this data set with 0.94. Nearly all of them use the duration. In the description of the data, by the way, there's a warning about it.")],
        "This is called a *leak from the future*. Ask about each column: could I have filled it in this morning?"),
    compare("u-table-when", "When is each column known?", ["Column", "Known before the call?", "So"], [
        ["`age`, `job`, `education`, `marital`", "Yes, from the customer file", "Use it"], ["`poutcome`, `previous`, `pdays`", "Yes, from earlier campaigns", "Use it, but turn 999 into *never*"], ["`campaign`", "Yes, if it's counted *before* dialling: this is the third attempt", "Use it. Ask the bank how it's counted"],
        ["`contact`, `day_of_week`", "Yes, we choose them ourselves", "Use it"], ["`month`, interest rates", "Yes, but the same for everybody on one day", "Doesn't help to choose"], ["`duration`", "**No.** Only after the call", "Throw it out"]]),
    callout("u-who", "note", "A call isn't a person", r"""
One line is one *call*. The bank may have called the same person again in another year. We can't check that: for data protection, there are no customer numbers in the table.

With your own data, you'd ask: are there people who appear in the past *and* in the future? For a bank that calls old customers again, that's allowed, and even realistic. But then it has to be in the report."""),
    callout("u-exam", "key-idea", "Stage 3: An examination like real life", r"""
In real life, the model learns from the *past*, and is used in the *future*. So the examination has to do the same.

If you mix the calls at random, the model learns from calls in October how it has to judge calls in September. In this table, that's a big help, because the times were very different."""),
    C_TIME,
    C_SPLIT,
    worked("u-we-time", "What happened there?", [
        ("At the beginning, 3% say yes, and at the end 51%", "In autumn 2008 came the financial crisis. The interest rate fell from 5% to under 1%. And the bank changed *whom* it called: at the end, mostly people who had already bought once."),
        ("Mixed at random, with the duration: 0.90", "The grade with which the man in the grey suit was sold his model."),
        ("Without the duration: 0.73", "Already more honest. But the model still knows the future."),
        ("Past → future: 0.63", "That's what it can really do. 0.5 would be chance."),
        ("Is 0.63 bad?", "It's far less than hoped for, and far more than nothing. Whether it's *enough* depends on what it brings in money. We'll come to that."),
        ("The name for it", "If the world changes after the training, this is called **[[drift]]** (B7.6).")],
        "Of the three grades, only the last one is a promise that you can keep."),
    callout("u-walk", "definition", "Walking forward", r"""
A single split into *before* and *after* isn't quite like real life, either. Nobody trains a model once, and then uses it unchanged for a year and a half.

**[[walk-forward validation]]:** learn from calls 1 to 28,000, and judge the next 1,000. Then learn from calls 1 to 29,000, and judge the next 1,000. And so on, 14 times. Each call is judged exactly once, always by a model that knows only its past.

In the same way, we choose in each block the best 300 of 1,000, and count the yes."""),
    worked("u-we-auc", "What does a grade of 0.63 mean?", [
        ("The question behind the AUC", r"Draw one person who says yes, and one who says no. How often does the model give the *yes* the higher score?"),
        ("An example", r"Scores of the yes: $0.9$ and $0.3$. Scores of the no: $0.8$ and $0.1$."),
        ("All four pairs", r"$0.9 > 0.8$ ✓, $0.9 > 0.1$ ✓, $0.3 > 0.8$ ✗, $0.3 > 0.1$ ✓."),
        ("The AUC", r"$\frac34 = 0.75$."),
        ("So 0.63", r"means: in 63 of 100 pairs, the order is right. With dice, it would be 50."),
        ("And what about the 300 calls?", r"The AUC judges the *whole* list, and we only need its top. That's why we also count the yes among the best 300.")],
        "The AUC compares models with each other. The number of yes tells you what it's worth."),
    worked("u-we-walk", "One walk, step by step", [
        ("Block 1", "Learn from calls 1 to 28,000. Judge calls 28,001 to 29,000. Call the best 300, and count the yes."),
        ("Block 2", "Now the results of block 1 are known. Learn from calls 1 to 29,000. Judge the next 1,000."),
        ("And so on", "14 blocks. The last one only has 176 calls, so 52 are made there."),
        ("How many calls are made altogether?", r"$13 \cdot 300 + 52 = 3{,}952$."),
        ("What's calculated anew in each block?", "*Everything* that comes from data: the list of words, mean and standard deviation, the weights. If only one of these knew the future, the examination would be worthless."),
        ("A small mistake remains", "In real life, you only know on the next day whether somebody said yes. And some only call back a week later. So one would leave a gap of a few days.")],
        "Play through the calendar in your head: it's Monday, 8 o'clock. What's on my computer?"),
    callout("u-simple", "key-idea", "Stage 4: First, a simple solution", r"""
Before you train anything, ask somebody who knows the work: *"Whom would you call first?"* The answer is usually one sentence: *"Whoever bought something from us last time. And rather people with a mobile phone."*

That's a rule with two columns. No training, nobody has to explain it, and it still works tomorrow. **Every model has to beat this rule.** If it can't, the rule is the solution, and you've saved the bank a lot of money."""),
    C_RULE,
    quick("u-qc-chance", "In one block of 1,000 people, 240 would say yes. The bank calls 300 of them at random. How many yes do you expect?", "72", r"$300 \cdot \frac{240}{1000}$. So each model starts from here, and not from 0."),
    callout("u-model", "definition", "Stage 5: The model", r"""
Two kinds of columns have to go into the network:

**Numbers** (age, number of calls): logarithm where a few values are huge (`campaign` goes up to 56), and then mean 0 and standard deviation 1, *calculated only from the past*.

**Words** (job, education): each word gets a number, and each number gets a row in a table, an **[[embedding]]** (C3.2). The network learns what the jobs have in common. Number **0** stays free for words that it has never seen. In the future, there will always be some!

Then a small network: one hidden layer, dropout, one score at the end. With 40,000 lines and nine text columns, a large one would only learn by heart."""),
    C_EMBED,
    C_NET,
    compare("u-table-found", f"The result: {CALLS:,} calls in 14 blocks, always the best 30% of each block", ["Who chooses?", "People who said yes", "Lowest and highest", "Share of the calls"], ROWS),
    worked("u-we-found", "Read this table twice", [
        ("Trained once: a gamble", "Between 1,066 and 1,345, depending on the design of the network and on the random start! The simple network stays below the rule every time, and the one with embeddings is sometimes above it, and sometimes below."),
        ("Why so uncertain?", "Among the 28,000 calls of the past, there are only 40 people who had already been contacted before. In the future, they make up 11%, and they're the most important ones. So what the network thinks of them is decided by 40 examples, and by chance."),
        ("And the rule?", "It comes from a human who knew it. It doesn't need any examples."),
        ("Trained again before each block", "Better, and above all *reliable*: now, all the networks lie between 1,315 and 1,360. The world goes on, and the model goes along."),
        ("The network or logistic regression?", "1,369 for the linear model, so it's even slightly in front. It needs seconds, and can be explained in one sentence. After a whole course about deep learning, that's the honest result."),
        ("Does that surprise you?", "With tables of ordinary columns, simple models and trees (B4) are often just as good as networks. Networks win with pictures, sound and language. You know that now, and you can prove it.")],
        "The best solution isn't the one with the most layers, but the simplest one that's good enough. And one single run tells you nothing."),
    worked("u-we-lift", "Three names that you should know", [
        ("Precision among those called", r"Logistic regression, trained again: $\frac{1369}{3952} = 35\%$ of the calls are successful. With a fixed number of places, this is called *precision at k*."),
        ("Lift", r"Compared with chance: $\frac{1369}{947} = 1.45$. So each call is worth nearly one and a half. This is the number for the head of the call centre."),
        ("Recall", r"Of all $3{,}168$ people who would have said yes, we found $\frac{1369}{3168} = 43\%$. With so few calls, at most $2{,}509$ would be possible, so $79\%$."),
        ("How certain is 1,369?", r"$\sqrt{3952 \cdot 0.35 \cdot 0.65} = 30$. So about $\pm 60$ (95% range)."),
        ("What follows from this?", r"1,369 and 1,343 can't be told apart. 1,369 and the 947 of chance can, by far. The rule with 1,254 lies about 115 below: that's probably a real difference, but not a huge one.")],
        "Name the measure that fits the decision, and say how exact it is. Then nobody will argue about 20 yes."),
    callout("u-judge", "key-idea", "Stage 6: Judge it from all sides", r"""
One number for everything isn't enough. Ask at least three more questions:

1. **Do the probabilities mean anything?** Or only the order?
2. **For whom does it work worse?** Look at groups: age, job, region.
3. **What does a mistake cost,** and whom does it hit?

The groups differ in size, so their numbers differ in certainty: 868 people over 60 say less than 6,596 between 31 and 45. And different numbers aren't proof of unfairness, just as equal ones aren't proof of fairness. They tell you where to look more closely."""),
    C_CALIBRATION,
    worked("u-we-calibration", "The order is right, and the numbers aren't", [
        ("The old model at the end", "It says 8%, and really it's 51%. It has never seen a time in which every second person says yes."),
        ("And the fresh one", "45%. Much better, but still behind: it learns from the past 4,000 calls, and in the meantime, the world has gone on."),
        ("Is that bad for us?", "For choosing *the best 300*: no. There, only the order counts."),
        ("When would it be bad?", "If the bank said: *call everybody with more than 30%*. With the old model, practically nobody would be called in the end, although half of them would buy."),
        ("So in the report", "*The model puts people in an order. Its percentages must not be used.*")],
        "Always say what a number may be used for. Otherwise somebody will use it for everything."),
    C_GROUPS,
    worked("u-we-groups", "Is that fair?", [
        ("What the table says", "People up to 30 and over 60 are called more often. Those from 46 to 60 the least, although 26% of them would say yes."),
        ("Found", "Of the older ones who would say yes, half are found. Of those between 46 and 60, only 38%."),
        ("Is it a problem here?", "It's an *offer*. Whoever isn't called loses little, and may even be glad. So: watch it, and write it down."),
        ("And if it were about a loan?", "Then it would be a completely different matter. Whoever is passed over doesn't get an apartment. In many countries, age, sex or origin mustn't play any part there, by law."),
        ("Could you simply leave the age out?", "That alone often doesn't help: *student* and *retired* give it away as well. Judge the *result* for each group, and not only the list of the columns."),
        ("Who decides?", "Not you alone, and certainly not the model. You make it visible, and people who are responsible decide.")],
        "The same model can be harmless in one place, and wrong in another. What counts is what's done with it."),
    fill("u-fill", "Translate it into money", [
        ("A call costs 6 euros, and a yes brings in 20. From what probability on is a call worth it, in per cent?", "30"), ("By chance, 24 of 100 calls are successful. What do 100 calls bring in, minus the costs, in euros?", "-120"), ("With the model, it's 34 of 100. And now?", "80"), ("How many euros does the model bring per 100 calls, compared with chance?", "200"), ("The bank makes 300 calls a week. How many euros is that per week?", "600")],
        "From a loss to a profit. This sentence belongs at the top of your report, and not the AUC."),
    callout("u-report", "definition", "Stage 7: The report", r"""
One page. Whoever reads it has five minutes, and then has to decide.

1. **The recommendation,** in one sentence, with a number in euros or people.
2. **How it was examined,** and why you can believe it.
3. **A table** with chance, simple rule, and model.
4. **What it can't do,** and for what it mustn't be used.
5. **What has to happen next:** who trains it again, how often, and how do you notice that it's no longer any good? And a new version only replaces the old one if it does better on the *latest* calls.

And an appendix for the technical people: data, version, settings, finds.

**Write the recommendation that you'd give if it were your own money.** Here, that might be: *"Take the logistic regression, and train it again every week. And if that's too much trouble for you, take the rule. It brings nine tenths of it, and costs nothing."*"""),
    pitfall("u-pitfall-tune", "My network only finds 1,310. I'll try another 200 settings, and take the best one.", "With 200 attempts on the same 13,176 calls, one of them will look good by chance. Then you've adapted to the examination, and not to the world. If you want to try out many things, set aside calls 20,000 to 28,000 for it, walk forward through *them*, and choose there. The last 13,176 you look at once, at the very end. And look at the spread: our own network gave between 1,315 and 1,360 with different random starts. So a difference of 20 yes means nothing."),
    counter("u-counter", "Was deep learning the wrong tool?",
            "If logistic regression is just as good, I wouldn't have needed this whole part of the course.",
            "For *this* table: that's right. And you could only find that out because you can do both. Somebody who only knows networks would have sold the bank a network, and somebody who doesn't know them would always wonder whether they'd be better. But change the question a little: the bank has recordings of the calls, and wants to know what people complain about. Or it has 10 million calls with free text notes. There, the linear model has no chance, and everything from Part C comes into its own. Your job isn't to apply networks. It's to find the right solution for a question, and to be able to show that it is."),
    compare("u-table-check", "The checklist for every project", ["Stage", "The question that you have to be able to answer"], [
        ["Question", "Who does what differently because of it, and what do they know at this moment?"], ["Data", "What does \"missing\" look like? Which columns only came into being afterwards?"], ["Examination", "Is the test as strange to the model as real life will be?"], ["Simple solution", "What would an experienced person do without a computer?"],
        ["Model", "Is it better than the simple solution by more than chance?"], ["Judgement", "For whom is it worse, and what may the numbers be used for?"], ["Report", "Could somebody decide with it after five minutes?"], ["Afterwards", "How do we notice that it's no longer any good, and who does something about it?"]]),
    deeper("u-deeper", "Cause and effect, exploring, and what the table can't know", r"""
**Who would have bought anyway?** Our model finds people who say yes. But perhaps some of them would have come to the bank on their own. What really counts is: for whom does the *call* change something? To find this out, you need an experiment: of the chosen people, a randomly drawn part is *not* called (A5, and the electives). This is called *uplift modelling*.

**The model influences its own data.** If only the people whom the model likes are called from now on, you'll never learn anything about the others again. If there was a group that it wrongly passed over, this mistake can never be noticed. That's why one always leaves a small part to chance: for example, 30 of the 300 calls. This costs a little, and is the price of continuing to learn (*exploration*).

**How much past?** From everything, or only from the last 8,000 calls? Everything gives more examples, and the last ones are closer to today. With our data, both were about the same. One can also give older examples a smaller weight.

**An alarm.** In practice, you'd watch two things: has the *distribution of the inputs* changed (for example, far more people who were already contacted)? You notice this at once. And has the *result* become worse? You only notice this when the answers are there. For both, a limit, and a person who gets a message.

**The data and the people.** Behind each line is a person whom somebody has phoned. They agreed to a sale, and not necessarily to your project. This data set was released for research, without names. With your own data, the first question is a different one: *may I do this at all?*"""),
    summary(["A project begins with a decision, and not with a table. What's known at the time of the decision?", "Look for hidden missing values, duplicates, contradictions, and columns that are too good.", "Examine as in real life: learn from the past, and test on the future, block by block.", "First a simple rule. Then a simple model. Then a network.",
             "When the world changes, learning again regularly is worth more than a larger model.", "Look at groups, at the probabilities, and at the costs of mistakes.", "The result is a page with which somebody can decide. That also includes what the model can't do."],
            [r"\text{worth it if } p > \frac{\text{cost}}{\text{gain}}"]),
]

REINFORCE = ([
    trace_block("r-trace", "What is the model worth to the bank?", TRACE, ["In 14 blocks, always 30%.", "Yes by chance.", "Yes with the model.", "So many more satisfied customers.", "Each one brings in 20 euros.", "A good third of the calls are successful.", "All the calls cost the same, whoever chooses.", "With the model: a profit.", "By chance: a loss."], [(3, "extra"), (5, "per_call"), (7, "profit_model")]),
    runnable("r-code-drift", "When people's taste changes (runs here)", CODE_DRIFT),
    C_WORK,
    C_MONEY,
    spot("Find the flaw", ["We remove the 12 duplicates before we split.", "We train on calls 1 to 28,000, and test on the later ones.", "Mean and standard deviation come from the whole table, so that they're as exact as possible.", "We compare the network with a simple rule and with logistic regression."], 2,
         "The whole table also contains the future. The means have changed considerably over time (for example, the share of people who were already contacted rose from 0.1% to 11%). On the day of the training, nobody could have known these numbers. So: everything that's *calculated* from data belongs to learning, and may only see the past."),
    matching("What's hidden behind it?", [("pdays = 999", "missing, disguised as a number"), ("duration", "only known after the decision"), ("3% yes at the beginning, 51% at the end", "drift"), ("a job that never appeared in the past", "code 0 in the embedding"), ("200 settings on the same test", "a result that's good by luck")],
             "Each of these five has already cost a real company a lot of money."),
    cards([("The first question in every project?", "Who decides what with it, and what do they know at that moment?"), ("How do you recognise a leak from the future?", "Ask when the column was filled in. It usually looks too good."), ("What is walk-forward validation?", "Learn from everything up to today, judge the next block, and move on."), ("What has to be beaten first?", "A simple rule by somebody who knows the work."),
           ("Code 0 in an embedding?", "For words that didn't occur in the training."), ("What's often worth more than a larger model?", "Learning again with fresh data."), ("From which probability on is an action worth it?", "Cost divided by gain."), ("What does a report begin with?", "The recommendation, in one sentence.")]),
    explain("In 3–5 sentences, explain to the head of the call centre why the first model had a grade of 0.90 and was still useless.", "The first model was allowed to see how long each call had lasted. Whoever talks for a long time is usually interested, so this nearly gives the answer away. But when you put your list in order in the morning, you don't know this yet. Besides, it was tested on calls from the same weeks that it had learned from, and in the meantime, your customers have changed. We've now tested as you'll use it: learn from the past, judge the next week, and with only what you know before the call.",
            ["The duration is only known after the call", "So the model was nearly given the answer", "It was tested on a mixture of past and future", "The new examination is like real use: past → next week"]),
], practices([
    ("calculator", r"A shop wants to send vouchers by post. One letter costs 1.50 euros, and a customer who comes because of it brings in 12 euros. There are 10,000 addresses, and money for 2,000 letters. By chance, 8% come. (a) From which probability on is a letter worth it? (b) What do 2,000 letters bring by chance? (c) Your model finds 2,000 people of whom 19% come. What does that bring? (d) Your rule (*whoever was here in the last month*) gets 17%. The model costs 300 euros a month to run, and there's one mailing per month. What do you recommend?",
     r"""**(a)** $\frac{1.5}{12} = 12.5\%$.

**(b)** $2000 \cdot 0.08 \cdot 12 - 3000 = 1920 - 3000 = -1080$ euros. A loss.

**(c)** $2000 \cdot 0.19 \cdot 12 - 3000 = 4560 - 3000 = +1560$ euros.

**(d)** The rule: $2000 \cdot 0.17 \cdot 12 - 3000 = +1080$ euros. The model brings $480$ euros more, minus $300$ euros of costs: $180$ euros per month.

So *slightly* better, if the 19% are right. But is the difference certain? The spread with 2,000 letters is $\sqrt{\frac{0.18 \cdot 0.82}{2000}} = 0.9$ points. So 2 points are only just above chance.

I'd recommend the rule, and say so openly: *"The model is probably worth 180 euros a month. That doesn't pay for the trouble. If you send 20,000 letters one day, ask me again."*"""),
    ("help", "For your portfolio, you want to put this project on GitHub. An employer will look at it for two minutes. What does he see first? Design the front page (README): which headings, which one picture or table, and which sentence comes at the very top? And what do you leave out, although it was a lot of work?",
     r"""**The first sentence** (not "This is a project with PyTorch"):

*"Which 30% of its customers should a bank call first? An honest test with 41,000 real calls shows: a model that's trained again regularly finds 45% more buyers than chance, and a simple linear model is as good as a neural network."*

In it are: the question, the data, the result, and a surprise. Anyone who stops reading here already knows that I can think.

**The one table:** chance, simple rule, trained once, trained again. Six lines. Nobody else has a table in which the simple rule beats their own network. *That's* what's remembered.

**The headings:**
1. The question (3 sentences)
2. The result (the table)
3. Why the usual 0.94 is wrong (the duration, the time). This is the part that shows experience.
4. How it was examined (one small drawing: past → block → past → block)
5. What it can't do
6. How to run it (`pip install ...`, one command, 3 minutes)

**What I leave out:** the 20 attempts that brought nothing (at most one sentence about them), pictures of every column, the explanation of what an embedding is, and the program in the README itself. The employer can find that in the notebook.

**And I check:** does it run on a computer that isn't mine? I ask a friend to try it. If the first command gives an error message, everything else was in vain.

**What I'd prepare for the conversation:** *"What would you do differently today?"* A good answer: *"I'd ask for an experiment in which 30 of the 300 calls are made at random. Otherwise, we'll never know whom we pass over."*"""),
    ("help", "Three months after the start, the head of the call centre calls: *\"The thing is no longer any good. Yesterday, it chose 300 people, and only 41 said yes. At the beginning, it was 100.\"* What do you ask, and what do you check, in which order? Which explanations are there in which the model *isn't* to blame?",
     r"""**First, don't defend anything, and don't promise anything.** *"Thank you for telling me. Give me two hours."*

**My first question to him:** *"How many would say yes among 300 who were chosen at random?"* If that's 15 now instead of 70, then 41 is excellent! The model finds nearly three times as many as chance. Then *the world* has become worse, and not the model. (That's why some of the calls should always be made at random. If they don't do that, we can't answer the most important question.)

**Explanations in which the model isn't to blame:**
- The product: does the bank offer 0.5% less interest since Monday?
- The season, a holiday, a competitor with a better offer, a report in the newspaper.
- New people in the call centre who have only just been trained.
- The list: the best ones have already been called in the past months. Only the difficult ones are left.
- One bad day: with 41 instead of 50, it could be chance. One day says little. I look at the last 20.

**What I check, in this order:**
1. *Is it running at all?* When was it last trained? Perhaps the weekly training has been failing for five weeks, and nobody got a message.
2. *The inputs:* compare this week's table with that of three months ago. Is a column suddenly empty? Is `cellular` now called `mobile`? Then all of them have code 0, and the model is blind. That's the most frequent cause of all.
3. *The new words:* how many codes are 0?
4. *The simple rule* on the same days: is it also worse?
5. *Each group:* is it bad everywhere, or only in one region?

**What I'd do then:** if it's a mistake in the data, repair it, and for today, switch to the simple rule. It's already there, and works. If it's the world: train again with the last weeks.

**And afterwards,** so that he doesn't have to call me next time: every evening, an automatic line with three numbers: yes with the model, yes by chance, share of unknown words. And if the first is no longer better than the second for five days: a message to *me*."""),
    ("help", "**An open problem. There's no recipe this time.** Now choose a project of your own: a question from your surroundings that somebody would really decide differently because of your answer. Write the plan, one page, before you look for any data: who decides what? What's known at that moment? What would an experienced person do without a computer? How would you examine it honestly? What could go wrong for other people? And when would you stop, and say: *it isn't worth it*?",
     r"""There isn't only one right answer, and this time, it's *your* project. Here's an example of how a good plan can look:

**The question.** *The canteen of our college throws away food every day. The cook decides at 7 in the morning how many portions of rice he prepares for lunch. Could I tell him a better number?*

**Who decides what?** The cook, one number, every morning at 7.

**What's known at that moment?** Weekday, menu, holidays, timetable of the lectures, examinations, weather *forecast* (not the real weather!), and the last days. *Not* known: how many people have signed in by 11.

**What does an experienced person do?** I asked him. *"Like last week on the same day. And if it's raining, fifty more, because nobody goes out."* That's my simple rule. Two sentences, 20 years of experience.

**The data.** I don't have any yet. So for four weeks, I'll write down every day: how many portions were prepared, how many were left over, when were they finished. Careful: if everything was eaten, I don't know how many *more* would have been wanted. I have to mark these days.

**The honest examination.** Walk forward, day by day. My measure isn't the average error, because the mistakes cost differently: one portion too many costs 20 rupees, and one too few means a hungry student. I'd ask the cook how he'd weigh the two. I guess: one too few is as bad as four too many.

**What could go wrong for others?** If my number is too low, and he trusts it, people stand in front of empty pots. So at the beginning, I only *show* my number next to his, for four weeks, and he decides. Nobody's data are collected, only portions.

**When do I stop?** If after six weeks I don't beat his rule by at least 10% in the weighted costs. Then I'll tell him: *"Your rule is better than my model. May I write it up on the wall, so that your successor knows it, too?"* That would also be a good result.

**The first step,** tomorrow: a notebook next to the pots. Not a single line of code.

---

Check your own plan with these questions:
- Is there *a person* who decides something differently? Do you know their name?
- Have you written down what's known *at that moment*?
- Is there a simple rule, from somebody who knows the work?
- Could somebody be harmed, and what are you doing about it?
- Do you know beforehand when you'd stop?

If you can answer all five, you've planned better than most projects in companies. And if the first step has nothing to do with a computer, that's usually a good sign. **Now go and ask somebody.**"""),
]))
assert near(1369 / 947 - 1, 0.446, 0.001) and near(1254 / 1369, 0.916, 0.001) and 2000 * 0.19 * 12 - 3000 == 1560

PRACTICE = (maths([
    (r"One call costs 4 euros, and a yes brings in 50. From which probability on is a call worth it, in per cent?", "8", 0.001, r"$\frac{4}{50}$"),
    (r"In a block of 500 people, 90 would say yes. 100 of them are called at random. How many yes do you expect?", "18", 0.001, r"$100 \cdot \frac{90}{500}$"),
    (r"The model finds 45 among these 100. By which factor is it better than chance?", "2.5", 0.001, r"$\frac{45}{18}$"),
    (r"Scores: yes has $0.9, 0.4$, and no has $0.6, 0.2, 0.1$. How large is the AUC? (2 decimals)", "0.83", 0.005, r"5 of the 6 pairs are in the right order."),
    (r"Walk-forward: 10,000 examples, start at 6,000, blocks of 500. How many times is the model trained?", "8", 0.001, r"$\frac{4000}{500}$"),
    (r"A text column has 30 different words in the past. How many rows does its embedding need?", "31", 0.001, "One more, for words that are still unknown."),
    (r"And with $\min(8, \frac{\text{rows} + 1}{2})$ numbers per word: how many weights does this table have?", "248", 0.001, r"$31 \cdot 8$"),
    (r"The simple rule finds 310 yes, the model 340, with 1,000 calls each. A yes brings in 30 euros. The model costs 500 euros. What's left over, in euros?", "400", 0.001, r"$30 \cdot 30 - 500$"),
    (r"Of 1,000 people, 97% say no. What accuracy does a model reach that always says no, in per cent?", "97", 0.001, "And it's completely useless."),
]), coding([
    ("This one runs here in the browser. Write `walk_forward(n, start, block)`: return a list of pairs `(past, now)`, each one a `range`. `past` is always everything before the block. The last block may be smaller.",
     "def walk_forward(n, start, block):\n    # TODO\n    pass\n\nprint(walk_forward(10, 4, 3))",
     "def walk_forward(n, start, block):\n    return [(range(0, a), range(a, min(a + block, n))) for a in range(start, n, block)]\n\nprint(walk_forward(10, 4, 3))",
     "assert walk_forward(10, 4, 3) is not None, 'nothing is returned yet'\nassert walk_forward(10, 4, 3) == [(range(0, 4), range(4, 7)), (range(0, 7), range(7, 10))]\nassert walk_forward(10, 4, 4)[-1] == (range(0, 8), range(8, 10)), 'the last block may be smaller'\nassert all(max(p) < min(t) for p, t in walk_forward(100, 10, 7)), 'the past must never contain anything from the block'\nassert walk_forward(5, 5, 2) == []",
     ["`range(start, n, block)` gives the beginnings of the blocks."]),
    ("Write `auc(score, y)` with ordinary lists: the share of all the pairs *(yes, no)* in which the yes has the higher score. Equal scores count half.",
     "def auc(score, y):\n    # TODO\n    pass\n\nprint(auc([0.9, 0.8, 0.3, 0.1], [1, 0, 1, 0]))",
     "def auc(score, y):\n    yes = [s for s, t in zip(score, y) if t == 1]\n    no = [s for s, t in zip(score, y) if t == 0]\n    good = sum((a > b) + 0.5 * (a == b) for a in yes for b in no)\n    return good / (len(yes) * len(no))\n\nprint(auc([0.9, 0.8, 0.3, 0.1], [1, 0, 1, 0]))",
     "assert auc([1, 0], [1, 0]) is not None, 'nothing is returned yet'\nassert auc([0.9, 0.8, 0.3, 0.1], [1, 0, 1, 0]) == 0.75\nassert auc([1, 1, 1], [1, 0, 0]) == 0.5, 'equal scores count half'\nassert auc([1, 2, 3], [1, 0, 0]) == 0.0, 'exactly the wrong way round'\nassert auc([5, 2, 9, 7], [0, 0, 1, 1]) == 1.0",
     ["Two lists: the scores of the yes, and those of the no.", "`True` counts as 1, and `False` as 0."]),
    ("Write `compare(results, y, k)`: `results` is a dictionary *name → list of scores*. For each one, count how many yes are among the `k` highest scores (for equal scores, the earlier one first). Return a list of pairs `(name, count)`, the best first. If two have the same count, sort them by name.",
     "def compare(results, y, k):\n    # TODO\n    pass\n\nprint(compare({'rule': [1, 0, 1, 0], 'model': [0.2, 0.9, 0.8, 0.1]}, [0, 1, 1, 0], 2))",
     "def compare(results, y, k):\n    out = []\n    for name, score in results.items():\n        best = sorted(range(len(y)), key=lambda i: -score[i])[:k]\n        out.append((name, sum(y[i] for i in best)))\n    return sorted(out, key=lambda p: (-p[1], p[0]))\n\nprint(compare({'rule': [1, 0, 1, 0], 'model': [0.2, 0.9, 0.8, 0.1]}, [0, 1, 1, 0], 2))",
     "assert compare({'a': [1]}, [1], 1) is not None, 'nothing is returned yet'\nassert compare({'rule': [1, 0, 1, 0], 'model': [0.2, 0.9, 0.8, 0.1]}, [0, 1, 1, 0], 2) == [('model', 2), ('rule', 1)]\nassert compare({'b': [0, 0], 'a': [0, 0]}, [1, 0], 1) == [('a', 1), ('b', 1)], 'equal scores: the earlier one first. Equal counts: by name'\nassert compare({}, [1], 1) == []",
     ["`sorted` keeps the order for equal values.", "Sort by two things: `key=lambda p: (-p[1], p[0])`."]),
    output_question("**In the notebook: Practice 1, *The data detective*.** Write `inspect` there, a tool that you can use for any table (the button *Open in Colab* is in the Understand stage, the problem is under *Part 2*). When the tests pass, it examines the bank's table. Paste this output here.", P1, "Practice 1",
                    ["`t[c].astype(str).str.strip().str.lower().isin([...])`", "For the codes: compare the largest value with the largest of *all the others*."]),
    output_question("**In the notebook: Practice 2, *The grade that was too good*.** Repair the preparation. When the tests pass, you see both grades next to each other. Paste this output here.", P2, "Practice 2",
                    ["Ask about each line: would this have been possible on the morning before the call?", "Mixing, duration, duplicates, 999, mean and standard deviation: go through all of them."]),
]), concepts([
    ("Why is the AUC not enough for the head of the call centre?", ["He can't calculate it", "It doesn't tell him how many people will say yes among his 300 calls", "It's always too high", "It doesn't work with networks"], 1, "The AUC judges the whole order. He only calls the top, and wants to know what that brings him."),
    ("Trained only once, the simple network found fewer buyers than a rule with two columns. What was the main reason?", ["Too few layers", "A learning rate that was too small", "The times changed, and something important hardly occurred in the past", "PyTorch calculates less exactly"], 2, "People who had already bought once made up 0.1% of the past, and 11% of the future."),
    ("Why should the bank make 30 of its 300 calls at random?", ["So that one can see how good chance is now, and learn about people whom the model passes over", "Because it's fairer to the employees", "Because the model is broken", "To save costs"], 0, "Without this comparison, nobody knows after a year whether the model is still any good."),
]))

QUIZ = quiz([
    ("multi-select", "Practical", "It's Monday morning, and the list for the week is being put in order. Which columns may the model use? Select all.", [0, 3], "The duration and the result of this week's call only come into being afterwards.", {"options": ["The person's job", "The duration of this week's call", "How many minutes the person talked this week", "Whether the person bought something in last year's campaign"]}),
    ("numerical", "Numerical", "An action costs 3 euros, and a success brings in 15. From which probability on is it worth it, in per cent?", "20", r"$\frac{3}{15}$.", {"tolerance": 0.001}),
    ("true-false", "Theory", "If a table has no empty fields, no data are missing.", 1, "False: `unknown`, `999` or `-1` are missing values in disguise.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", "By chance, the bank would get 60 yes, with the rule 84, and with the model 90. By how many per cent is the model better than chance?", "50", r"$\frac{90}{60} - 1$. And better than the rule by only 7%.", {"tolerance": 0.001}),
    ("mcq", "Practical", "Your model reaches an AUC of 0.97 on the first attempt, on a question that experts consider difficult. What do you do first?", 2, "Such results are nearly always due to a leak. Look at which column decides everything, and when it was known.", {"options": ["Write the report", "Build a larger network", "Look for a column that has seen the answer", "Collect more data"]}),
    ("numerical", "Numerical", "20,000 examples in order of time. Start at 15,000, blocks of 1,000. How many times do you train in walk-forward validation?", "5", r"$\frac{5000}{1000}$.", {"tolerance": 0.001}),
    ("debugging", "Coding", "The preparation is used for training and for new data. Where's the mistake?", 1, "For a new block, mean and standard deviation are calculated anew. So the same age gets a different number each time. Remember the values from the training.", {"code": "def prepare(t):\n    X = t[NUMBERS].to_numpy(float)\n    return (X - X.mean(0)) / X.std(0)\n\nmodel.fit(prepare(past), y_past)\nscore = model.predict(prepare(new_block))", "options": ["The logarithm is missing", "The new data are scaled with their own numbers, and not with those from the training", "fit and predict are the wrong way round", "to_numpy loses the names"]}),
    ("interpretation", "Practical", "The model says 8% on average, and really 51% say yes. But the 300 highest scores contain far more yes than 300 random people. What do you conclude?", 0, "The order is still useful, and the percentages aren't.", {"options": ["Use the order, and not the percentages, and train again", "The model is useless", "The model is perfect", "The data are wrong"]}),
    ("ordering", "Practical", "Bring the stages of a project into the right order.", [3, 1, 0, 2], "First the decision, then the data, then the yardstick, and only then the model.", {"items": ["Measure a simple rule", "Look at the data, and find out when each column was known", "Train a model, and compare it", "Find out who decides what with it"]}),
    ("interview", "Practical", "An interviewer asks: *\"Tell me about a machine learning project that you've done.\"* Prepare your answer about this project, then tick the points you covered.",
     ["The question and the decision, in one sentence, before any technology", "What I found in the data: the leak (duration), hidden missing values, drift", "How I examined it honestly (walk-forward), and why random splits were misleading", "Comparison with chance, a simple rule and a linear model, and an honest result", "Limits, groups, and how one would run and monitor it"], "Two minutes, and no longer. Tell them about the moment when the simple rule beat your network. Nobody forgets that, and it shows that you can be trusted.", {}),
])

APPLY, SOLUTION = output_apply(r"""
**Your project.** You write everything in the notebook, with the real data of a bank. The tests are waiting there, too, and tell you what's still wrong.

When a milestone is right, your code is used for something real, and prints an **output**: a look at how the past and the future differ, the judgement of a simple rule, and the result of *your own solution*, examined as in real life. Copy the three outputs, paste them into the editor here, and run the tests. (Spaces and line breaks don't matter, and the last percentages may be a little different for you.)

[Open the notebook in Colab](https://colab.research.google.com/github/yellowgram1543/VEXT/blob/master/notebooks/c3-8-final-project.ipynb) (the milestones are under *Part 3: Apply*).

1. `Preparation`: learns only from the past, and isn't surprised by unknown words.
2. `CallNet`, `auc`, `best_share`: a network for words and numbers, and two honest judges.
3. `walk` and `my_scores`: **your own solution** has to find at least 1,300 buyers. The simple rule finds about 1,250.

And then the most important part, which no test can check: write your **one-page report** for the head of the call centre, and put the project on GitHub. In the reflection, write down your recommendation in one sentence.""", [A1, A2, A3], [
    ("The preparation", "Words, numbers, and 999. Output: past and future compared."), ("The network and the judgement", "Embeddings, your own AUC, the best share. Output: how good is a rule?"), ("Your solution", "Walk forward through 13,176 calls. Output: the result.")], allow={3: {0: (32, 45)}})
open(os.path.join(HERE, "solutions", SLUG + ".apply.py"), "w", encoding="utf-8").write("# The outputs that the notebook prints. The solutions of the milestones are in ../c3_8_project.py\n" + SOLUTION)

write_chapter(MODULE, "pt-project", SLUG, "Final Project: Whom Should the Bank Call First?", [
    ("walk-forward validation", "Learn from everything up to today, judge the next block, and then move on by one block."),
    ("drift", "The world changes after the training, so that what was learned is no longer right."),
    ("target leak", "A column that contains the answer, or that only comes into being after the decision."),
    ("embedding", "A table with one row of learned numbers for each word."),
    ("calibration", "Whether a stated probability is right: of 100 cases with 20%, about 20 should happen."),
    ("model card", "A short description that belongs to a model: what for, with which data, how good, and what it can't do."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, APPLY)
