"""
Generates D1.8 "Project: A Filter for Meena's Messages" and its notebook notebooks/d1-8-project-text-classifier.ipynb (in our own words).

Data: SMS Spam Collection (Tiago A. Almeida, José María Gómez Hidalgo 2011, UCI Machine Learning Repository, CC BY 4.0).

Run from the repo root (needs scikit-learn and scipy, and the internet once; takes about five minutes):
    python3 scripts/content/text-and-words/d1_8_project.py
Check with scripts/content/verify_chapter.py.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from chapter_kit import *  # noqa: E402,F403
from notebook_kit import Notebook, output_apply, output_question  # noqa: E402

MODULE, SLUG = "text-and-words", "08-project-text-classifier"
LINK = "[Open the notebook in Colab](https://colab.research.google.com/github/yellowgram1543/VEXT/blob/master/notebooks/d1-8-project-text-classifier.ipynb)"

nb = Notebook("d1-8-project-text-classifier", "D1.8 Project: A Filter for Meena's Messages", r"""
This notebook belongs to the VEXT chapter *Project: A Filter for Meena's Messages*. It has three parts:

1. **Lesson cells:** the project, step by step. Guess first, then run.
2. **Practice:** two detective problems.
3. **Apply:** three milestones, and your own filter.

**The data are real:** 5,574 text messages (SMS) in English, collected until 2011, 747 of them spam. (*SMS Spam Collection*, Tiago A. Almeida and José María Gómez Hidalgo, UCI Machine Learning Repository, licence CC BY 4.0.) The good messages mostly come from students in Singapore, and the spam from a British website where people complained about it. Some of the spam is obscene. Our cells skip these messages when they print something. The word vectors in cell 7 are GloVe vectors (Stanford, public domain).

Run the first cell below before anything else. Your changes are only kept if you choose *File → Save a copy in Drive*.
""", r"""import gzip
import html
import math
import re
import tempfile
import urllib.request
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

warnings.simplefilter('ignore')


def download(url, name):
    path = Path(tempfile.gettempdir()) / name
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    return path


lines = download('https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/5339710562cc46c4a32a369d63f1e8751a18a54e/data/sms.tsv', 'vext-sms.tsv').read_text(encoding='utf-8').splitlines()
raw = np.array([html.unescape(line.split('\t', 1)[1]) for line in lines], object)      # the messages, exactly as they were collected
raw_y = np.array([line.startswith('spam') for line in lines]).astype(int)               # 1 = spam


def long_number(t):
    # the simplest rule: are there five digits in a row? (Spaces and dashes between digits don't count)
    return bool(re.search(r'\d{5}', re.sub(r'(?<=\d)[ -](?=\d)', '', t)))


def campaigns(texts):
    # Messages get the same number if at least half of their groups of three words agree, or if they name the same phone number
    words = [re.findall('[a-z#]+', re.sub(r'\d', '#', t.lower())) for t in texts]
    B = CountVectorizer(analyzer=lambda w: set(zip(w, w[1:], w[2:])) or {tuple(w)}).fit_transform(words)
    n, S = np.asarray(B.sum(axis=1)).ravel(), (B @ B.T).tocoo()
    parent = list(range(len(texts)))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for i, j, both in zip(S.row, S.col, S.data):
        if i < j and both / (n[i] + n[j] - both) >= 0.5:
            parent[find(int(i))] = find(int(j))
    seen = {}
    for i, t in enumerate(texts):
        for number in re.findall(r'\d{8,}', re.sub(r'(?<=\d)[ -](?=\d)', '', t)):
            parent[find(i)] = find(seen.setdefault(number, i))
    return np.array([find(i) for i in range(len(texts))])


def digits(t):
    return re.sub(r'\d', '0', t.lower())                      # every digit becomes 0: 0808 and 0906 are the same word now


def logistic(**how):
    return make_pipeline(TfidfVectorizer(sublinear_tf=True, **how), LogisticRegression(C=30, max_iter=3000))


TOKENS = r"\w+(?:'\w+)*|[^\w\s]"                              # words AND punctuation marks (D1.1)
def good_model():
    return logistic(preprocessor=digits, token_pattern=TOKENS, ngram_range=(1, 2))


def out_of_fold(model, texts, y, seed=0):
    # each message gets its probability from a model that has never seen it
    return cross_val_predict(model, texts, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed), method='predict_proba')[:, 1]


PRICE = 10                                                    # a good message that gets lost is as bad as 10 spam messages
def cost(y, blocked, price=PRICE):
    return int(price * (blocked & (y == 0)).sum() + (~blocked & (y == 1)).sum())


def polite(t):
    return not re.search(r'(?i)sex|xx|babe|horny|nude|naked|fuck|shit|girls|adult|dirty|naughty|knickers|posh|darling|dating|chat|flirt|date|filth|nasty|kiss|strip|lover|hunk|drunk', t)


# ---- what we find in cells 2 and 3, already carried out: one message per campaign, and seven labels corrected ----
WRONG = ('Bought one ringtone', '0A$NETWORKS allow', "Hi ya babe x u 4goten", 'thesmszone.com lets', 'Money i have won wining', 'dating:i have had two', 'ASKED 3MOBILE')
campaign = campaigns(raw)
first = np.sort(np.unique(campaign, return_index=True)[1])
texts = raw[first]
y = np.array([0 if t.startswith(WRONG) else k for t, k in zip(texts, raw_y[first])])
dev, test = train_test_split(np.arange(len(texts)), test_size=0.2, stratify=y, random_state=0)   # test: only for the very last cell
print(f'{len(raw):,} messages, {raw_y.sum()} of them spam')""")

nb.text("## Part 1: The project")
C_LOOK = nb.code("u-nb-look", "Look at it first", """for name, k in (('good', 0), ('spam', 1)):
    some = [t for t in raw[raw_y == k][(100, 300)[k]:] if polite(t) and (30, 90)[k] < len(t) < 135][:3]
    print(f'{name}: {(raw_y == k).sum():,} messages, {np.mean([len(t) for t in raw[raw_y == k]]):.0f} characters on average')
    for t in some:
        print('   ', digits(t) if k else t)
print(f'never blocking anything would be right in {1 - raw_y.mean():.0%} of the cases')""", "How does spam differ from ordinary messages at first sight? Think of three things.")
C_TWINS = nb.code("u-nb-twins", "How many different messages are there really?", """print('exact repetitions:', len(raw) - len(set(raw)))
print('most frequent:', Counter(raw).most_common(2))
for name, k in (('good', 0), ('spam', 1)):
    size = Counter(campaign[raw_y == k])
    print(f'{name}: {(raw_y == k).sum():,} messages, but only {len(size):,} campaigns. The largest one has {max(size.values())} messages')
group = next(g for g, n in Counter(campaign[raw_y == 1]).most_common() if all(polite(t) for t in raw[campaign == g]))
print('one campaign:')
for t in raw[campaign == group][:3]:
    print('   ', digits(t)[:120])""", "Spam is sent in large numbers, with small changes. How many of the 747 spam messages are really different from each other?")
C_LABELS = nb.code("u-nb-labels", "Are the labels right?", """some, labels = raw[first], raw_y[first]
p = out_of_fold(good_model(), some, labels)
print('The label says SPAM, and the model says: certainly not')
doubt = [i for i in np.argsort(p) if labels[i] == 1 and polite(some[i])][:16]
for i in doubt:
    print(f'  {p[i]:.2f}  {digits(some[i])[:125]}')""", "We let the model point at messages where it disagrees most with the label. Read them slowly. For which ones is the *label* wrong, and not the model?")
C_MASK = nb.code("u-nb-mask", "A strange sign", """has = np.array(['<#>' in t for t in raw])
print('messages with <#>:', has.sum(), '| of them spam:', raw_y[has].sum())
for t in [t for t in raw[has] if len(t) < 75][2:5]:
    print('   ', t)
number = np.array([long_number(t) for t in raw])
print(f'five digits in a row: {number[raw_y == 1].mean():.0%} of the spam, {number[raw_y == 0].mean():.1%} of the good messages')""", "`<#>` appears in many messages. What could it stand for? And what does it mean for a filter that looks for numbers?")
C_EXAM = nb.code("u-nb-exam", "Three examinations, three grades", """def missed(texts, y):
    p = out_of_fold(make_pipeline(TfidfVectorizer(sublinear_tf=True), LogisticRegression(C=10, max_iter=3000)), texts, y)
    return (p[y == 1] <= 0.5).mean()

print(f'all the messages as they come  : {missed(raw, raw_y):.0%} of the spam gets through')
once = np.sort(np.unique(raw.astype(str), return_index=True)[1])
print(f'without exact repetitions      : {missed(raw[once], raw_y[once]):.0%}')
print(f'each campaign only once        : {missed(raw[first], raw_y[first]):.0%}')""", "The same model, and the same kind of examination. Only the table is different. Which of the three numbers holds for a campaign that starts tomorrow?")
C_RULE = nb.code("u-nb-rule", "First of all, a rule without any learning", """t, k = texts[dev], y[dev]
print(f'{len(dev):,} messages to work with, {k.sum()} of them spam')
rules = {'block nothing': lambda s: False, 'contains "free"': lambda s: 'free' in s.lower(), 'contains "call"': lambda s: 'call' in s.lower(),
         'contains £': lambda s: '£' in s, 'five digits in a row': long_number}
print('rule                    good ones blocked   spam let through   cost')
for name, rule in rules.items():
    b = np.array([rule(s) for s in t])
    print(f'{name:<24}{(b & (k == 0)).sum():>17}{(~b & (k == 1)).sum():>19}{cost(k, b):>7}')""", "A lost message costs as much as 10 spam messages that get through. Which of these rules is the best one?")
C_MODELS = nb.code("u-nb-models", "Five models against one line", """vectors = {}
with gzip.open(download('https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-50/glove-wiki-gigaword-50.gz', 'glove-50.gz'), 'rt', encoding='utf-8') as f:
    next(f)
    for _ in range(60000):
        w, *numbers = f.readline().rstrip().split(' ')
        vectors[w] = np.array(numbers, float)
V = np.array([np.mean([vectors[w] for w in re.findall(r"[a-z]+|\\d+|[^\\w\\s]", s.lower()) if w in vectors] or [np.zeros(50)], axis=0) for s in texts])

t, k = texts[dev], y[dev]
def line(name, p):
    grid = np.arange(0.05, 1, 0.05)
    limit = min(grid, key=lambda g: cost(k, p > g))            # the threshold with the lowest cost
    b = p > limit
    print(f'{name:<32}{(b & (k == 0)).sum():>10}{(~b & (k == 1)).sum():>10}{cost(k, b):>8}')
print('                                   blocked   through    cost')
line('RULE: five digits in a row', np.array([0.5 * long_number(s) for s in t]))
line('mean of GloVe vectors', out_of_fold(LogisticRegression(C=10, max_iter=3000), V[dev], k))
line('naive Bayes, words', out_of_fold(make_pipeline(CountVectorizer(), MultinomialNB()), t, k))
line('logistic regression, words', out_of_fold(logistic(), t, k))
line('the same + digits and marks', out_of_fold(good_model(), t, k))
line('pieces of 2 to 5 characters', out_of_fold(logistic(preprocessor=digits, analyzer='char_wb', ngram_range=(2, 5)), t, k))""", "Does a model with thousands of weights beat the rule from the last cell? Put the five of them in order before you run it. (*blocked* = good messages lost, *through* = spam let through.)")
C_THRESHOLD = nb.code("u-nb-threshold", "When do we block?", """t, k = texts[dev], y[dev]
p = out_of_fold(good_model(), t, k)
print('block above   good ones blocked   spam let through   cost (1 : 10)   cost (1 : 1)')
for limit in (0.1, 0.3, 0.5, 0.7, 0.9):
    b = p > limit
    print(f'{limit:>8}{(b & (k == 0)).sum():>18}{(~b & (k == 1)).sum():>19}{cost(k, b):>16}{cost(k, b, 1):>15}')
middle = (p > 0.5) & (p <= 0.9)
print(f'between 0.5 and 0.9, the model says {p[middle].mean():.0%} on average. Really spam: {k[middle].mean():.0%}')""", "The same model, with five different limits. Where is the cheapest one if a lost message costs 10 times as much? And where if both mistakes cost the same?")
C_WEIGHTS = nb.code("u-nb-weights", "What has it learned?", """model = good_model().fit(texts[dev], y[dev])
words, w = model[0].get_feature_names_out(), model[1].coef_[0]
order = np.argsort(w)
print('spam:', '  '.join(f'[{words[i]}] {w[i]:.1f}' for i in order[::-1][:12]))
print('good:', '  '.join(f'[{words[i]}] {w[i]:.1f}' for i in order[:12]))
for t in ('Call me when you reach', 'Call 98350 12345 when you reach', 'FREE call 98350 12345 now!'):
    print(f'{model.predict_proba([t])[0, 1]:.2f}  {t}')""", "Which signs speak most strongly for spam, and which ones against it? (Each digit has become a 0.)")
C_FEW = nb.code("u-nb-few", "How many labels do we need?", """print('labelled messages   of them spam   spam found (at most 1 of 200 good ones blocked)')
t, k = texts[dev], y[dev]
for n in (100, 300, 1000, 3000):
    found, spam = [], []
    for seed in range(5):
        order = np.random.default_rng(seed).permutation(len(dev))
        train, rest = order[:n], order[3000:]
        p = good_model().fit(t[train], k[train]).predict_proba(t[rest])[:, 1]
        good = np.sort(p[k[rest] == 0])
        found.append((p[k[rest] == 1] > good[-1 - len(good) // 200]).mean())
        spam.append(k[train].sum())
    print(f'{n:>17}{np.mean(spam):>15.0f}{np.mean(found):>13.0%}')""", "Labelling is work. How much does it bring to label 3,000 messages instead of 300?")
C_TEST = nb.code("u-nb-test", "The examination. Once.", """p = out_of_fold(good_model(), texts[dev], y[dev])
limit = min(np.arange(0.05, 1, 0.05), key=lambda g: cost(y[dev], p > g))          # chosen with the working part only
a = good_model().fit(texts[dev], y[dev]).predict_proba(texts[test])[:, 1] > limit
b, k = np.array([long_number(s) for s in texts[test]]), y[test]

def span(hits, n, z=1.96):                                    # the range of a share (Wilson, A7.1)
    m, half = hits / n + z * z / (2 * n), z * math.sqrt(hits / n * (1 - hits / n) / n + z * z / (4 * n * n))
    return f'{hits} of {n} = {hits / n:.0%} (from {(m - half) / (1 + z * z / n):.0%} to {(m + half) / (1 + z * z / n):.0%})'

print(f'{len(test)} messages that nobody has looked at. Limit: {limit:.2f}')
for name, x in (('rule', b), ('model', a)):
    print(f'{name:<6} spam found: {span((x & (k == 1)).sum(), k.sum())}   good ones blocked: {(x & (k == 0)).sum()} of {(k == 0).sum()}   cost {cost(k, x)}')
rng = np.random.default_rng(0)
draws = [rng.integers(len(k), size=len(k)) for _ in range(2000)]
cheaper = np.mean([cost(k[d], a[d]) < cost(k[d], b[d]) for d in draws])
print(f'if the test is drawn again 2,000 times, the model is cheaper in {cheaper:.0%} of the cases')""", "Now the part that we put aside at the beginning. Is the model really better than the rule? And how certain is that with 83 spam messages?")
C_TODAY = nb.code("u-nb-today", "And on Meena's phone, today?", """today = {1: ['Dear customer, your KYC is pending. Your account will be blocked today. Click bit.ly/kyc-upd8',
             'Your electricity will be disconnected tonight at 9.30 pm. Contact the officer at once',
             'You are selected for a part time job, earn Rs 5000 daily from home. WhatsApp now',
             'Your parcel is on hold. Update your address and pay Rs 25 here: post-help.top',
             'Hi mum, my phone is broken, this is my new number. Can you send me some money?',
             'Instant loan up to Rs 5,00,000 without documents. Apply now'],
         0: ['Your OTP is 482913. Do not share it with anyone',
             'Rs 250.00 debited from a/c XX1234 on 02-01. Not you? Call 1800 000 000',
             'Your train 12393 leaves from platform 3 at 19:25',
             'Didi, 20 chai for the school at 11 please',
             'Gas cylinder booking confirmed. Delivery tomorrow',
             'Hi Meena, my new number is 98350 12345. Firoz']}
model = good_model().fit(texts, y)                             # now with everything that we have
for k in (1, 0):
    print('SPAM' if k else 'GOOD')
    for t in today[k]:
        p = model.predict_proba([t])[0, 1]
        print(f'  {p:.2f} {"blocked" if p > 0.7 else "       "} {t[:78]}')""", "We've written these twelve messages ourselves, in the style of what arrives on phones in India today. Six are spam. How many of them will a filter find that found 89% in the examination?")
C_ERRORS = nb.code("r-nb-errors", "Read the mistakes", """t, k = texts[dev], y[dev]
p = out_of_fold(good_model(), t, k)
print('good, but blocked:')
for i in np.argsort(-p):
    if k[i] == 0 and p[i] > 0.5 and polite(t[i]):
        print(f'   {p[i]:.2f}  {t[i][:110]}')
through = np.array([i for i in np.flatnonzero((k == 1) & (p <= 0.7))])
caught = np.array([i for i in np.flatnonzero((k == 1) & (p > 0.7))])
print(f'spam: {len(caught)} caught, {len(through)} let through')
for name, sign in (('a long number', long_number), ('£', lambda s: '£' in s), ('shorter than 80 characters', lambda s: len(s) < 80)):
    print(f'   {name:<28} caught {np.mean([sign(t[i]) for i in caught]):>4.0%}   let through {np.mean([sign(t[i]) for i in through]):>4.0%}')""", "Which kind of spam gets through? And which good messages get lost? Before you improve the model, sort its mistakes.")
C_TRICKS = nb.code("r-nb-tricks", "The other side reads along", """NAMES = 'zero one two three four five six seven eight nine'.split()
def dots(s):                                                  # free -> f.ree
    return re.sub(r'(?i)\\b(free|win|won|prize|cash|claim|call|txt|text|urgent|reply|mobile|offer)\\b', lambda m: m[0][0] + '.' + m[0][1:], s)
def spelled(s):                                               # 12345 -> one two three four five
    return re.sub(r'\\d{5,}', lambda m: ' '.join(NAMES[int(c)] for c in m[0]), s)

t, k = texts[dev], y[dev]
tricks = {'as it was': lambda s: s, 'f.ree instead of free': dots, 'numbers written as words': spelled, 'both': lambda s: dots(spelled(s))}
found = {name: [] for name in tricks}
for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(t, k):
    model = good_model().fit(t[a], k[a])
    for name, trick in tricks.items():
        spam = np.array([trick(s) for s in t[b][k[b] == 1]], object)
        found[name].append([(model.predict_proba(spam)[:, 1] > 0.7).sum(), sum(map(long_number, spam))])
print('                            model    rule')
for name, n in found.items():
    print(f'{name:<26}{np.sum(n, axis=0)[0] / k.sum():>7.0%}{np.sum(n, axis=0)[1] / k.sum():>8.0%}')""", "A sender notices that his messages don't arrive any more, and changes them a little. How much spam do the model and the rule still find?")

nb.text("## Part 2: Practice\n\nWrite your solution, run the cell, and then run the check cell under it. When the tests pass, it prints an output. Paste it on the page, in the *Practice* stage.")
P1 = nb.problem("Practice 1: The busiest phone numbers", """
Senders change their texts, but not so often their phone number. Write `busiest(messages, n)`. It finds all the phone numbers, and returns the `n` numbers that occur in the most **different** messages, as a list of pairs `(number, count)`, the most frequent one first. In a tie, the smaller number (as a text) comes first.

- A phone number is a run of **at least 8 digits**. Between two digits, there may be **one** space or **one** dash: `0808 145-4742` is the number `08081454742`.
- The same message sent twice counts once. And so does a number that's in the same message twice.
""", """def busiest(messages, n):
    # TODO
    pass""", """def busiest(messages, n):
    count = Counter()
    for t in set(messages):
        count.update(set(re.findall(r'\\d{8,}', re.sub(r'(?<=\\d)[ -](?=\\d)', '', t))))
    return sorted(count.items(), key=lambda p: (-p[1], p[0]))[:n]""", """def check():
    r = busiest(['call 0808 145-4742', 'ring 08081454742 or 0808 145 4742 now', 'x 12345678', 'x 12345678', '1234567 and 99  88 77 66'], 5)
    assert r is not None, 'nothing is returned yet'
    r = [tuple(p) for p in r]
    assert dict(r).get('08081454742') == 2, f'0808 145-4742 occurs in two different messages: {r}'
    assert dict(r).get('12345678') == 1, 'the same message twice counts once'
    assert r == [('08081454742', 2), ('12345678', 1)], f'two spaces end a number, and 7 digits are too few: {r}'
    assert [p[0] for p in busiest(['a 22222222', 'b 11111111'], 1)] == ['11111111'], 'in a tie, the smaller number comes first'
    top = busiest(raw[raw_y == 1], 3)
    return chr(10).join(f'...{number[-4:]}: in {count} different spam messages' for number, count in top) + chr(10) + f'numbers that occur in good messages, too: {len(set(dict(busiest(raw[raw_y == 1], 10 ** 6))) & set(dict(busiest(raw[raw_y == 0], 10 ** 6))))}'""")
P2 = nb.problem("Practice 2: The grade that was too good", """
Somebody has written this examination, and proudly reports: *100% of the spam found.* Repair it. We don't tell you how many mistakes it contains. `examine(messages, labels)` returns `(train, test, limit)`: the positions of the training messages, the positions of the test messages, and the limit for blocking.

- Use only **one** message from each campaign (the first one), as `campaigns(messages)` finds them.
- 75% of them for training, the rest for the test, divided with `train_test_split(..., test_size=0.25, stratify=..., random_state=0)`.
- The limit is the value in `GRID` with the lowest `cost`. (In a tie, the smallest value.)
- Model: `good_model()`. For probabilities of messages that the model hasn't seen, there's `out_of_fold`.
""", """GRID = np.arange(0.05, 1, 0.05)

def examine(messages, labels):
    train, test = train_test_split(np.arange(len(messages)), test_size=0.25, stratify=labels, random_state=0)
    p = good_model().fit(messages, labels).predict_proba(messages[test])[:, 1]
    limit = min(GRID, key=lambda g: cost(labels[test], p > g))
    return train, test, limit""", """GRID = np.arange(0.05, 1, 0.05)

def examine(messages, labels):
    one = np.sort(np.unique(campaigns(messages), return_index=True)[1])
    train, test = train_test_split(one, test_size=0.25, stratify=labels[one], random_state=0)
    p = out_of_fold(good_model(), messages[train], labels[train])
    limit = min(GRID, key=lambda g: cost(labels[train], p > g))
    return train, test, limit""", """def check():
    out = examine(raw, raw_y)
    assert out is not None, 'nothing is returned yet'
    train, test, limit = out
    assert not set(campaign[train]) & set(campaign[test]), 'messages of the same campaign are in the training AND in the test'
    assert len(set(campaign[train])) == len(train) and len(train) + len(test) == len(first), 'take exactly one message from each campaign'
    assert set(train) | set(test) == set(first), 'of each campaign, take the FIRST message. Return positions in the whole list'
    assert abs(len(test) / len(first) - 0.25) < 0.001 and abs(raw_y[test].mean() - raw_y[train].mean()) < 0.005, 'a quarter for the test, with the same share of spam (stratify)'
    other = raw_y.copy()
    swap = np.random.default_rng(0).permutation(test)
    other[test] = raw_y[swap]                                   # other labels in the test, the same number of each kind
    seen = []
    def spy(a, b, *more):
        seen.append(len(a))
        return real(a, b, *more)
    real = globals()['cost']
    globals()['cost'] = spy
    try:
        again = examine(raw, raw_y)
    finally:
        globals()['cost'] = real
    assert seen and len(test) not in seen, 'the limit was chosen with the test part. Choose it with the training part'
    assert set(seen) == {len(train)}, 'use the cost function with the whole training part'
    p = out_of_fold(good_model(), raw[train], raw_y[train])
    best = min(cost(raw_y[train], p > g) for g in GRID)
    assert cost(raw_y[train], p > limit) == best, 'these probabilities come from a model that already knows the answers. Use out_of_fold'
    a, b = train_test_split(np.arange(len(raw)), test_size=0.25, stratify=raw_y, random_state=0)
    before = good_model().fit(raw, raw_y).predict_proba(raw[b])[:, 1]
    g = min(GRID, key=lambda g: cost(raw_y[b], before > g))
    after = good_model().fit(raw[train], raw_y[train]).predict_proba(raw[test])[:, 1]
    found = lambda p, k, g: (p[k == 1] > g).mean()
    return f'before: {found(before, raw_y[b], g):.0%} of the spam found' + chr(10) + f'honest: {found(after, raw_y[test], limit):.0%} of the spam found'""")
nb.text("""## Part 3: Apply

Your own filter. Paste the three outputs on the page, in the *Apply* stage.

We've already looked at the test part of the lesson, so it's used up. Here, all the messages are divided into five parts, and each part is judged by a filter that was built from the other four, **including its limit**. That way, each message is an examination question exactly once.""")
A1 = nb.problem("Milestone 1: Decide, and say how sure you are", """
Write two functions:

- `choose(k, p, price)`: `k` are the labels (1 = spam), and `p` the probabilities. Try out the limits 0.05, 0.10, ..., 0.95 (`np.arange(0.05, 1, 0.05)`). A message is blocked if its probability is **greater than** the limit. Return the limit with the lowest cost: `price` for each blocked good message, and 1 for each spam message that gets through. In a tie, return the **largest** limit, because we'd rather block too little than too much.
- `compare(k, a, b, price, tries, rng)`: `a` and `b` are the decisions of two filters (arrays of True and False). Draw the messages again `tries` times with `rng.integers(len(k), size=len(k))`, always the same draw for both filters. Return the share of the draws in which `a` is really cheaper than `b`.
""", """def choose(k, p, price):
    # TODO
    pass


def compare(k, a, b, price, tries, rng):
    # TODO
    pass""", """def choose(k, p, price):
    grid = np.arange(0.05, 1, 0.05)
    costs = np.array([cost(k, p > g, price) for g in grid])
    return float(grid[np.flatnonzero(costs == costs.min())[-1]])


def compare(k, a, b, price, tries, rng):
    wins = 0
    for _ in range(tries):
        d = rng.integers(len(k), size=len(k))
        wins += cost(k[d], a[d], price) < cost(k[d], b[d], price)
    return wins / tries""", """def check():
    k, p = np.array([0, 0, 0, 1, 1, 1]), np.array([0.02, 0.32, 0.62, 0.42, 0.72, 0.97])
    assert choose(k, p, 10) is not None, 'choose returns nothing yet'
    assert abs(choose(k, p, 10) - 0.7) < 1e-9, f'with the price 10, the limits 0.65 and 0.70 both cost 1. The largest one wins, and not {choose(k, p, 10)}'
    assert abs(choose(k, p, 0.5) - 0.4) < 1e-9, f'with the price 0.5, a blocked good message is cheaper: 0.35 and 0.40 cost 0.5, and not {choose(k, p, 0.5)}'
    k = np.array([1] * 40 + [0] * 160)
    a, b = k == 1, np.zeros(200, bool)
    assert compare(k, a, b, 10, 50, np.random.default_rng(0)) is not None, 'compare returns nothing yet'
    assert compare(k, a, b, 10, 50, np.random.default_rng(0)) == 1, 'a finds everything and b nothing: a is always cheaper'
    assert compare(k, a, a, 10, 50, np.random.default_rng(0)) == 0, 'the same filter twice: never REALLY cheaper'
    c = a.copy(); c[:12] = False; c[60] = True
    d = a.copy(); d[:20] = False
    r = compare(k, c, d, 10, 500, np.random.default_rng(0))
    assert 0.25 < r < 0.5, f'12 missed and 1 blocked (22) against 20 missed (20): about 40% of the draws, and not {r:.0%}'
    t, k = texts[dev], y[dev]
    p = out_of_fold(good_model(), t, k)
    rule = np.array([long_number(s) for s in t])
    lines = [f'price {price:>2}: block above {choose(k, p, price):.2f}' for price in (1, 10)]
    share = compare(k, p > choose(k, p, 10), rule, 10, 1000, np.random.default_rng(0))
    assert share > 0.9
    return chr(10).join(lines + [f'on {len(k)} messages, the model is cheaper than the rule in {share:.0%} of the draws'])""")
A2 = nb.problem("Milestone 2: Your filter", """
Write `build()`. It returns a new, **untrained** model with `fit(texts, labels)` and `predict_proba(texts)`, for example a scikit-learn pipeline. `texts` is an array of ordinary messages. `good_model()` is allowed as a beginning, but not as a solution: **change something** and find out whether it helps.

Ideas: pieces of characters and words together (`make_union`), other values of `C`, a column for the length, a column for the rule. Try them out with the working part (`dev`), as in cell 7.

The check examines your filter and the rule on all the messages in five parts. Your filter passes if its cost per 1,000 messages is **clearly below** the rule (at least 15% cheaper). This takes up to two minutes.
""", """from sklearn.pipeline import make_union

def build():
    # TODO
    return logistic()""", """from sklearn.pipeline import make_union

def build():
    both = make_union(TfidfVectorizer(sublinear_tf=True, preprocessor=digits, token_pattern=TOKENS, ngram_range=(1, 2)),
                      TfidfVectorizer(sublinear_tf=True, preprocessor=digits, analyzer='char_wb', ngram_range=(2, 5)))
    return make_pipeline(both, LogisticRegression(C=30, max_iter=3000))""", """def decide(build):                                             # also used by milestone 3
    blocked, score = np.zeros(len(texts), bool), np.zeros(len(texts))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=1).split(texts, y):
        inside = cross_val_predict(build(), texts[a], y[a], cv=StratifiedKFold(4, shuffle=True, random_state=2), method='predict_proba')[:, 1]
        score[b] = build().fit(texts[a], y[a]).predict_proba(texts[b])[:, 1]
        blocked[b] = score[b] > choose(y[a], inside, PRICE)
    return blocked, score


def check():
    m = build()
    assert m is not None, 'build returns nothing yet'
    assert hasattr(m, 'fit') and hasattr(m, 'predict_proba'), 'the model needs fit and predict_proba'
    assert build() is not m, 'build has to return a NEW model each time'
    try:
        m.predict_proba(texts[:2])
        trained = True
    except Exception:
        trained = False
    assert not trained, 'the model is already trained. Otherwise, it has seen the examination'
    blocked, _ = decide(build)
    rule = np.array([long_number(s) for s in texts])
    mine, his = 1000 * cost(y, blocked) / len(y), 1000 * cost(y, rule) / len(y)
    assert mine < 0.85 * his, f'{mine:.1f} is not clearly below the rule with {his:.1f}'
    blocked2, _ = decide(good_model)
    print(f'(good_model() from the lesson reaches {1000 * cost(y, blocked2) / len(y):.1f})')
    return f'five parts, each judged by a filter that has never seen it' + chr(10) + f'cost per 1,000 messages: rule {his:.1f}, my filter {mine:.1f}'""")
A3 = nb.problem("Milestone 3: The report", """
Write `report(k, blocked, rule, today_y, today_blocked)`. It returns a text with exactly four lines, and nothing is left out:

1. `spam found: 89% (81% to 94%)`: the share of the spam that was blocked, with the Wilson range (`z = 1.96`, as in cell 11)
2. `good messages lost: 1 of 892`
3. `cheaper than the rule in 66% of 1,000 draws`: with your `compare`, price `PRICE`, 1,000 tries and `np.random.default_rng(0)`
4. `today's spam found: 0 of 6, good messages lost: 2 of 6`

All the percentages without decimals (`:.0%`). The check then fills in the numbers of *your* filter from milestone 2.
""", """def report(k, blocked, rule, today_y, today_blocked):
    # TODO
    pass""", """def report(k, blocked, rule, today_y, today_blocked):
    hits, n, z = (blocked & (k == 1)).sum(), (k == 1).sum(), 1.96
    share = hits / n
    middle, half = share + z * z / (2 * n), z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n))
    low, high = (middle - half) / (1 + z * z / n), (middle + half) / (1 + z * z / n)
    wins = compare(k, blocked, rule, PRICE, 1000, np.random.default_rng(0))
    return chr(10).join([f'spam found: {share:.0%} ({low:.0%} to {high:.0%})',
                         f'good messages lost: {(blocked & (k == 0)).sum()} of {(k == 0).sum()}',
                         f'cheaper than the rule in {wins:.0%} of 1,000 draws',
                         f"today's spam found: {(today_blocked & (today_y == 1)).sum()} of {(today_y == 1).sum()}, good messages lost: {(today_blocked & (today_y == 0)).sum()} of {(today_y == 0).sum()}"])""", """TODAY = ['Dear customer, your KYC is pending. Your account will be blocked today. Click bit.ly/kyc-upd8', 'Your electricity will be disconnected tonight at 9.30 pm. Contact the officer at once',
         'You are selected for a part time job, earn Rs 5000 daily from home. WhatsApp now', 'Your parcel is on hold. Update your address and pay Rs 25 here: post-help.top',
         'Hi mum, my phone is broken, this is my new number. Can you send me some money?', 'Instant loan up to Rs 5,00,000 without documents. Apply now',
         'Your OTP is 482913. Do not share it with anyone', 'Rs 250.00 debited from a/c XX1234 on 02-01. Not you? Call 1800 000 000', 'Your train 12393 leaves from platform 3 at 19:25',
         'Didi, 20 chai for the school at 11 please', 'Gas cylinder booking confirmed. Delivery tomorrow', 'Hi Meena, my new number is 98350 12345. Firoz']


def check():
    k = np.array([1] * 83 + [0] * 892)
    a, b = np.zeros(975, bool), np.zeros(975, bool)
    a[:74], a[100], b[:60] = True, True, True
    ty, tb = np.array([1] * 6 + [0] * 6), np.array([False] * 7 + [True, True] + [False] * 3)
    r = report(k, a, b, ty, tb)
    assert r is not None, 'nothing is returned yet'
    rows = str(r).strip().split(chr(10))
    assert len(rows) == 4, f'four lines, and not {len(rows)}'
    assert rows[0] == 'spam found: 89% (81% to 94%)', f'line 1: {rows[0]}'
    assert rows[1] == 'good messages lost: 1 of 892', f'line 2: {rows[1]}'
    assert re.fullmatch(r'cheaper than the rule in \\d+% of 1,000 draws', rows[2]), f'line 3: {rows[2]}'
    assert 50 <= int(re.search(r'(\\d+)%', rows[2])[1]) <= 85, f'line 3: about two thirds of the draws: {rows[2]}'
    assert rows[3] == "today's spam found: 0 of 6, good messages lost: 2 of 6", f'line 4: {rows[3]}'
    blocked, _ = decide(build)
    rule = np.array([long_number(s) for s in texts])
    now = build().fit(texts, y).predict_proba(np.array(TODAY, object))[:, 1] > 0.7
    print(report(y, blocked, rule, ty, now))                    # your real report. Read it!
    share = (blocked & (y == 1)).sum() / y.sum()
    found = int((now & (ty == 1)).sum())
    return f'in the examination, my filter finds {share:.0%} of the spam' + chr(10) + f'and {found / 6:.0%} of the spam in the style of today'""")
nb.text("## Finished?\n\nPaste the outputs on the page. If you'd like to go on: collect 200 messages from your own phone (only yours, and delete names and numbers), label them, and examine your filter with them. That's the first examination that counts for *you*.")
nb.save()

# ---------- the numbers that the text uses ----------
def told(cell, *parts):
    for part in parts:
        assert part in cell["data"]["output"], (cell["id"], part)


told(C_TWINS, "exact repetitions: 403", "747 messages, but only 423 campaigns", "4,452 campaigns")
told(C_MASK, "messages with <#>: 214 | of them spam: 0", "81% of the spam, 0.1% of the good")
told(C_EXAM, ": 11% of", ": 12%", ": 21%")
told(C_RULE, "3,900 messages", "333 of them")
for cell, row in ((C_RULE, "five digits in a row 4 93 133"), (C_RULE, "contains £ 3 223 253"), (C_MODELS, "mean of GloVe vectors 12 263 383"), (C_MODELS, "naive Bayes, words 2 77 97"), (C_MODELS, "logistic regression, words 1 145 155"),
                  (C_MODELS, "the same + digits and marks 2 54 74"), (C_MODELS, "pieces of 2 to 5 characters 4 44 84"), (C_THRESHOLD, "0.5 8 38 118 46"), (C_THRESHOLD, "0.3 11 24 134 35"), (C_THRESHOLD, "0.7 2 54 74 56"), (C_THRESHOLD, "0.9 0 96 96 96"), (C_TRICKS, "both 40% 3%"), (C_TRICKS, "as it was 84% 72%"), (C_TRICKS, "numbers written as words 64% 3%")):
    assert row in re.sub(" +", " ", cell["data"]["output"]), (cell["id"], row)
told(C_THRESHOLD, "says 75% on average. Really spam: 88%")
told(C_TEST, "60 of 83 = 72% (from 62% to 81%)", "74 of 83 = 89% (from 81% to 94%)", "cost 23", "cost 19", "cheaper in 66%", "1 of 892")
told(C_WEIGHTS, "0.64  Call 98350", "0.00  Call me")
told(C_FEW, "78%", "87%", "94%")
assert [len(re.findall(r"\d\.\d\d blocked", part)) for part in C_TODAY["data"]["output"].split("GOOD")] == [0, 2]

# ---------- by hand ----------
assert near((60 * 0.97 + 40 * 0.79) / 100, 0.898, 1e-9) and near(4 * 10 + 93, 133, 1e-9) and near(10 / 11, 0.909, 0.0005)
assert near(38 / 423, 0.09, 0.0005) and near(31 / 416, 0.0745, 0.0005)
assert near(1 / (1 + math.exp(-0.9)), 0.71, 0.001) and near(1 / (1 + math.exp(2.1)), 0.109, 0.0005)
assert near(3 / 892, 0.0034, 0.0001) and near(3000 * 3 / 892, 10.1, 0.05) and near(60 * 0.89, 53.4, 1e-9)

# ---------- code for the page ----------
TRACE = """spam, good = 83, 892
found, lost = 74, 1
price = 10
recall = found / spam
passed = spam - found
cost = price * lost + passed
rule_cost = price * 0 + (83 - 60)
saved = rule_cost - cost"""

CODE_RANGE = """import numpy as np
rng = np.random.default_rng(0)

# the rule really finds 72% of the spam, and the model really finds 89%. How often does a test show this clearly?
for spam in (20, 83, 300, 1000):
    rule, model = rng.binomial(spam, 0.72, 5000) / spam, rng.binomial(spam, 0.89, 5000) / spam
    low, high = np.percentile(model, [2.5, 97.5])
    print(f'{spam:>5} spam messages in the test: the model gets a grade between {low:.0%} and {high:.0%}, and the rule looks at least as good in {np.mean(rule >= model):.1%} of the tests')"""

CODE_WORK = """import numpy as np
rng = np.random.default_rng(0)

# one month: 3,000 good messages and 300 spam, with the probabilities that a filter gives them
p = np.r_[rng.beta(0.3, 6, 3000), rng.beta(5, 1.2, 300)]
spam = np.r_[np.zeros(3000, bool), np.ones(300, bool)]

LOST, PASSED, LOOK = 10, 1, 0.3                              # costs: a lost message, spam in the inbox, one look into the folder 'doubtful'
def month(low, high):
    blocked, inbox = p > high, p <= low
    folder = ~blocked & ~inbox
    return LOST * (blocked & ~spam).sum() + PASSED * (inbox & spam).sum() + LOOK * folder.sum(), blocked, folder

grid = np.arange(0.05, 1.0, 0.05)
one = min(grid, key=lambda g: month(g, g)[0])
two = min(((a, b) for a in grid for b in grid if a <= b), key=lambda ab: month(*ab)[0])
for name, (a, b) in (('one limit', (one, one)), ('two limits, with a folder', two)):
    c, blocked, folder = month(a, b)
    print(f'{name:<26} inbox up to {a:.2f}, blocked above {b:.2f}: cost {c:.0f}, {(blocked & ~spam).sum()} good messages lost, {folder.sum()} to look at')
print('A person decides about the doubtful ones. And each of these decisions is a new label!')"""

UNDERSTAND = [
    story("Two Hundred Samosas", r"""
The phone number of the tea stall is painted on the wall, in large letters. That was a good idea, and it was a bad one. Orders come in on this number. So do lotteries, loans, and a bank that Meena has never heard of.

"Yesterday there were sixty," says Meena. "I delete them in the evening, when I'm tired."

"How do you delete them?" asks the niece.

"Quickly."

Firoz clears his throat. He has written something down. *Order of the school, 200 samosas, sent on Monday at 18:40.* Nobody has seen this message.

It's quiet for a while. Then the niece says: "I can build something that sorts out the bad ones."

"And if it sorts out the school?" asks Meena.

The niece opens her notebook. At the top of the first page, she writes this sentence, and not the name of a model. """),
    callout("u-map", "key-idea", "What this project is about", r"""
You'll build a **text classifier** with real messages: a filter for spam. The technique is known: TF-IDF (B7.1) and logistic regression (B2.5). What's new is everything around it, and that decides whether the result is worth anything:

1. **The question:** what does each mistake cost?
2. **The data:** repetitions, wrong labels, and traces of the collectors.
3. **The examination:** which grade holds for tomorrow?
4. **The simplest rule,** and five models that have to beat it.
5. **The examination, once,** with its uncertainty. And then the messages of today.

All the cells run in the **notebook**: """ + LINK + r""". Guess before you open an output! A good place for a break is after part 3.

**One thing in advance:** the best part of this project isn't that the model wins. It's how *narrowly* it wins, and where it fails completely."""),

    callout("u-question", "definition", "Part 1: The question", r"""
Write down four things before you load any data:

- **What's decided?** Each message is either shown or blocked.
- **What's spam?** *An advertisement or a fraud that the receiver didn't ask for.* This sentence sounds obvious. We'll need it in part 2, when we argue about labels.
- **What does each mistake cost?** Spam in the inbox is annoying: 1 point. A lost order is bad: **10 points**. This number doesn't come from the data. It comes from Meena.
- **What happens today, without a filter?** Meena reads everything. So *block nothing* is our first opponent.

With this **[[cost of errors]]**, every filter can be judged with a single number:

$$\text{cost} = 10 \cdot (\text{good messages blocked}) + 1 \cdot (\text{spam let through})$$"""),
    C_LOOK,
    worked("u-we-cost", "Why not simply the accuracy?", [
        ("*Block nothing*", r"Right in $\frac{900}{1000} = 90\%$ of the cases. Cost: $100 \cdot 1 = 100$."),
        ("Filter A", r"Blocks 90 of the spam messages, but also 15 good ones. Mistakes: $10 + 15 = 25$, so $97.5\%$ right. Cost: $10 \cdot 15 + 10 = 160$."),
        ("Filter B", r"Blocks only 60 of the spam messages and 1 good one. Mistakes: $41$, so $95.9\%$. Cost: $10 + 40 = 50$."),
        ("The order", "By accuracy: A, B, nothing. By cost: B, nothing, A. Filter A is *worse than no filter at all*.")],
        "The accuracy treats all the mistakes as equal. Meena doesn't.",
        "1,000 messages arrive, 100 of them spam. Filter A finds 90 of them, but also blocks 15 good messages. Filter B finds 60, and blocks 1 good one. Which one should Meena take?"),

    callout("u-data", "definition", "Part 2: Look for what's wrong with the data", r"""
Real texts nearly always have the same three illnesses:

**1. Repetitions.** Spam is sent in large numbers, with small changes: another name, another prize. Such **[[near-duplicates]]** aren't found by comparing whole texts. Our tool `campaigns` puts two messages in the same group if at least half of their groups of three words agree, or if they name the same phone number. We call such a group a **campaign**.

**2. Wrong labels.** Somebody labelled thousands of messages, and got tired. How do you find the wrong ones without reading everything again? Let a model point at them: **[[out-of-fold predictions]]** show what a model thinks of a message that it *hasn't* seen (B1.5). Where it disagrees strongly with the label, you read.

**3. Traces of the collectors.** Where do the texts come from? If spam and good messages come from different sources, a model can learn the *source* instead of the matter. We've seen something like this in D1.7, with *applause*."""),
    C_TWINS,
    worked("u-we-twins", "How do repetitions make a grade too good?", [
        ("Spam with a sibling in the training", r"The model knows the text nearly by heart, and finds $97\%$: $60 \cdot 0.97 = 58.2$."),
        ("Spam of a new campaign", r"Here it has to have understood something: $79\%$, so $40 \cdot 0.79 = 31.6$."),
        ("The grade", r"$\frac{58.2 + 31.6}{100} = 89.8\%$."),
        ("What holds for tomorrow?", "Tomorrow's campaign doesn't exist yet. So $79\\%$ is the honest number, and $89.8\\%$ mostly says how many siblings the collection contains."),
        ("The remedy", "One message per campaign. Or: keep the repetitions, but put each campaign completely into *one* of the two parts.")],
        "Duplicates are cheating that nobody intended: the examination contains questions whose answers were in the textbook.",
        "Of 100 spam messages in a test, 60 have a sibling of the same campaign in the training part. The model finds 97% of these, and 79% of the others. What's its grade, and what's wrong with it?"),
    C_LABELS,
    worked("u-we-labels", "Whose mistake is it?", [
        ("*money i have won wining number 000 wot do i do next*", "Somebody asks for help after receiving spam. By our definition, this is **not** spam."),
        ("*thesmszone.com lets you send ... do you see the potential for abuse*", "A warning. Not spam either."),
        ("*sorry i missed your call let's talk when you have the time. i'm on 00000000000*", "This sounds like a friend. But it's a trap: whoever calls back pays a lot. The label is **right**, and the model is wrong."),
        ("*do you realize that in about 00 years ... tattoos?*", "A joke from a service that sends jokes for money. Here you can argue. So we leave the label as it is."),
        ("How did this happen?", "The spam comes from a website where people *complained* about spam. Some of the complaints were collected along with it."),
        ("What we do", "We correct seven labels where the matter is clear by our definition, and write down which ones.")],
        "The model points, and a person decides. Never delete messages just because the model finds them difficult: they're often the most important ones.",
        "The list shows messages with the label *spam* that the model considers harmless. For which ones do you change the label?"),
    worked("u-we-flatter", "The grade rises. Has the model become better?", [
        ("Before", r"$423$ spam messages, $38$ of them not found: $9.0\%$ missed."),
        ("After", r"Seven of these missed messages are no longer called spam. $416$ spam messages, $31$ not found: $7.5\%$."),
        ("What has changed?", "Not the model. Only the yardstick."),
        ("And why only in one direction?", "We've only read messages where the model *disagreed* with the label. Wrong labels with which it *agrees* stay hidden, and they'd make the grade worse."),
        ("So", "Write down both numbers. And if it really matters, draw 200 messages at random, and have two people label them again (D1.3).")],
        "Correcting labels with the help of a model is useful, but it always flatters this model a little.",
        "A model misses 38 of 423 spam messages. We read these, and correct 7 labels, because they weren't spam. How much better does the model look now?"),
    C_MASK,
    callout("u-mask-result", "warning", "An unpleasant discovery", r"""
`<#>` stands for a **number that somebody removed**, to protect the students who gave away their messages. It occurs in 214 good messages, and in not a single spam message. In the spam, all the numbers are still there.

So *five digits in a row* is a sign for spam for two reasons:
- Spam really wants you to call somewhere. That's real.
- In the good messages, the numbers were **crossed out**. That's a trace of the collectors, a **[[leak]]** (C3.8).

We can't separate the two, because nobody knows which numbers stood there. So we write it down in the report: *in real life, the filter will block more good messages than in our examination.* Remember this sentence for part 5."""),

    callout("u-part3", "definition", "Part 3: An honest examination", r"""
The question is always: **on what will the filter be used?** The examination has to look like that.

- New campaigns will come. So no campaign may be in the training *and* in the test.
- If you know the **author**: each author belongs to only one part. Otherwise, the model learns people's style.
- If you know the **time**: train on the past, and test on the future (C3.8).

Our collection contains neither senders nor dates. That's a real gap, and it belongs in the report. The campaigns are the best that we can do.

**The order matters as well:** first find the campaigns, then divide. And the test part stays closed until the very end. Everything that you *choose* (the model, the limit, the words) is chosen with the rest."""),
    C_EXAM,
    quick("u-qc-double", "With all the messages as they come, 11% of the spam gets through, and with each campaign only once, it's 21%. How many points too good was the first number?", "10", r"$21 - 11 = 10$ points. In other words: nearly twice as much spam gets through as the first examination promised."),

    callout("u-part4", "definition", "Part 4: First the rule, then the models", r"""
Before you train anything, write a **rule in one line**. It has three tasks:

1. It's the opponent. A model that doesn't beat it isn't needed.
2. It shows you how difficult the problem is.
3. It's the emergency plan, if the model fails one day.

Then come the models, from simple to complicated, and all of them with the *same* examination. Change only one thing at a time. Otherwise, you don't know what helped."""),
    C_RULE,
    worked("u-we-rule", "What does a rule cost?", [
        ("*Five digits in a row*", r"$10 \cdot 4 + 93 = 133$."),
        ("*Contains £*", r"$10 \cdot 3 + 223 = 253$. Very careful, but it finds little."),
        ("*Block nothing*", r"$10 \cdot 0 + 333 = 333$."),
        ("*Contains \"call\"*", r"$10 \cdot 173 + 217 = 1{,}947$. Everybody writes *call me*."),
        ("The best one", r"A single line of code lowers the cost from $333$ to $133$, so by $60\%$.")],
        "Good rules come from looking at the data. This one doesn't describe the words of the spam, but what it *wants*: that you call a number.",
        "On 3,900 messages (333 of them spam), the rule *five digits in a row* blocks 4 good messages and lets 93 spam messages through. What does it cost, and is that good?"),
    C_MODELS,
    worked("u-we-models", "What do we learn from this table?", [
        ("Logistic regression with words: 155", "It's **worse than the rule** (133)! Thousands of weights lose against one line."),
        ("Why?", "The usual tool for taking texts apart throws away punctuation marks, and each phone number is a new word that never comes again. The best sign was thrown away during cleaning (D1.1)."),
        ("The same model, with digits turned into 0, and with punctuation: 74", "Not the model made the difference, but how the text was prepared."),
        ("Mean of GloVe vectors: 383", "Worse than blocking nothing (333). The mean blurs everything, and *u*, *txt* and *£1000* hardly mean anything to these vectors."),
        ("Pieces of characters: 84", "Just as good, within the uncertainty. It copes better with misspellings.")],
        "The simple model is hard to beat, and the simple *rule* even more so. Whoever doesn't measure the rule doesn't notice that his model is useless.",
        "Here's the table with the costs of the rule and of five models. What do you tell Meena?"),
    C_THRESHOLD,
    worked("u-we-limit", "When should a message be blocked?", [
        ("If we block", r"The expected damage is $10 \cdot (1 - p)$: perhaps it was a good one."),
        ("If we let it through", r"The expected damage is $1 \cdot p$."),
        ("Block if", r"$p > 10 \cdot (1 - p)$, so $11 p > 10$, so $p > \frac{10}{11} = 0.91$."),
        ("But the best limit in the table is 0.7. Why?", r"The calculation is right if $p$ is honest. Our model is too timid, though: for messages to which it gives $75\%$ on average, $88\%$ are really spam (calibration, B1.6)."),
        ("In practice", "Calculate the limit first, as a check. Then choose it with out-of-fold predictions, and *never* with the test part.")],
        "The model supplies a probability. Where to cut is decided by the costs, and not by the number 0.5.",
        r"A lost message costs 10 points, and spam in the inbox costs 1. From which probability $p$ on should a message be blocked?"),
    C_WEIGHTS,
    worked("u-we-weights", "Calculate one message", [
        ("Only *call* and the basic value", r"$-3.5 + 1.4 = -2.1$, and $\sigma(-2.1) = 11\%$."),
        ("With the phone number", r"$-2.1 + 3.0 = 0.9$, and $\sigma(0.9) = 71\%$. Just over the limit of $0.7$!"),
        ("With a friendly word", r"*Call me on ...*: $me$ counts $-0.8$. So $0.1$, and $52\%$. Not blocked."),
        ("What does this show?", "A single sign can turn the decision. In the notebook, the same thing happens: *Call me when you reach* has 0%, and with a phone number instead of *me*, it's 64%."),
        ("The good thing about it", "You can explain each decision. If Meena asks why a message was blocked, there's an answer that she understands.")],
        "A linear model is a list with points for and against. You can read it, and you should do so before you trust it.",
        r"In a small filter, the basic value is $-3.5$, and the values (weight times TF-IDF) are: *call* $1.4$, a phone number $3.0$, and *me* $-0.8$. How does it judge *call*, *call + number*, and *call me + number*, with the limit 0.7?"),
    C_FEW,
    callout("u-few-result", "note", "What's the next hour of work worth?", r"""
With 100 labelled messages, and only about 9 of them spam, the filter already finds 78%. With 1,000, it's 94%, and with 3,000, it's still 94%.

So more labels of *this* kind hardly help any more. What would help: labels of a **different** kind, for example messages from this year. A curve like this one is the best argument when somebody asks whether the next 500 euros should go into labelling or into something else."""),

    callout("u-part5", "definition", "Part 5: The examination, and reality", r"""
Now the test part is opened. **Once.** The model and the limit are fixed. Whatever comes out is written in the report, even if it hurts. If you change something afterwards and look again, it's no longer an examination.

And a grade without its **range** isn't a grade. 83 spam messages aren't many: one message more or less already makes 1.2 points. So we show the Wilson range (A7.1), and we compare the two filters with the **[[paired bootstrap]]**: draw the test messages again and again, and count how often the model is cheaper than the rule *on the same draw*."""),
    C_TEST,
    worked("u-we-test", "Has the model won?", [
        ("The costs", r"Rule: $0 \cdot 10 + 23 = 23$. Model: $1 \cdot 10 + 9 = 19$."),
        ("Is that a proof?", "If the test is drawn again, the model is cheaper in 66% of the cases. That's hardly more than a tendency. A single good message more in the filter, and the rule would have won."),
        ("With the working part", r"There it was $74$ against $133$, on four times as many messages. So we do have good reasons to believe in the model. But we had also *chosen* it there."),
        ("*1 of 892* lost. So 0.1%?", r"The rule of thumb for zero cases: with $0$ of $892$, up to $\frac{3}{892} = 0.34\%$ would still be possible. With 3,000 messages a month, that's up to 10 lost ones."),
        ("The honest sentence", "*The model finds clearly more spam than the rule (89% against 72%). Whether it's also cheaper in total can't be decided with this test.*")],
        "Don't say *the model is better*. Say by how much, how sure it is, and what it costs.",
        "On the test, the rule blocks 0 good messages and lets 23 spam messages through. The model blocks 1, and lets 9 through. What do you write in the report?"),
    C_TODAY,
    callout("u-today-result", "warning", "What has happened here?", r"""
Of six fraud messages in today's style, the filter finds **none**. And it blocks the message from the bank and the one about the train.

Nothing is broken. The filter does exactly what it has learned: *British spam before 2011* against *students in Singapore*. It doesn't know KYC, WhatsApp or electricity bills. And useful messages from a bank or the railway hardly occurred among the good ones. A message with many digits was always spam there, also because the other numbers had been crossed out.

This is called **[[distribution shift]]**: the world in which the model is used isn't the world from which its data come. An examination with a part of the *same* collection can never show this. Twelve messages that we wrote in ten minutes have shown it.

(Twelve are far too few for a percentage. But they're enough to say: not like this.)"""),
    pitfall("u-pitfall", "Our filter finds 89% of the spam. The number comes from an honest test, so that's what Meena will experience.",
            "The number holds for *new campaigns of the same kind*: British spam from the years before 2011. It was honestly measured, but it answers a different question. Before you promise anything, take 200 messages from the place where the filter will really work, label them, and examine it with them. If you can't do that, write into the report, in the first line, what the number holds for."),
    callout("u-report", "definition", "The report", r"""
**To Meena. One page.**

**What we wanted:** block spam without losing orders. A lost message counts as much as 10 spam messages.

**What we did:** 5,574 public messages, from which 4,875 remained after removing repetitions. Seven labels corrected (the list is attached).

**Result in the examination:** the model finds 89% of the spam from new campaigns (81% to 94%), and lost 1 of 892 good messages. A rule with a single line finds 72% and lost none. In total, the model is probably cheaper, but that isn't certain.

**Why you shouldn't switch it on yet:** the messages are old, and come from Britain and Singapore. In a small trial with twelve messages of today's kind, it found none of the six fraud messages, and blocked two useful ones.

**What we suggest:** for four weeks, the filter only *marks* messages, and doesn't block anything. You press *right* or *wrong*. With these labels, we'll train it again, and then decide.

**What we don't know:** who sent the messages and when. And in the good messages, numbers had been crossed out, so the filter will probably make more mistakes with phone numbers than in the examination."""),
    callout("u-traps", "warning", "Traps in text projects", r"""
**Dividing first, and then looking for repetitions.** Then there are siblings in both parts. First the groups, then the division.

**TF-IDF before the division.** If the vocabulary and the IDF values are calculated with all the texts, the test has already had a say. Put everything into a *pipeline* (B6.3).

**Cleaning away the best sign.** Capital letters, punctuation, digits, links: for spam, that's half of the information. Try out each step of cleaning, and measure.

**Choosing the limit with the test.** It seems harmless, because it's only *one* number. It isn't.

**Labels from different sources.** All the spam from one website, all the good ones from another: then look for signs of the *source* (spelling, special characters, length).

**Nobody feels responsible afterwards.** A filter ages. Somebody has to look at 50 blocked messages every week, or else you won't notice when the school's orders disappear again."""),
    counter("u-counter", "A bigger model isn't the next step",
            "The filter fails with today's messages, so we need a stronger model.",
            "The model isn't the weak point here, but the data. A large language model would indeed recognise *KYC* and *electricity*, because it has read more recent texts (Part F). But without 200 labelled messages from Meena's phone, you wouldn't know *how well* it does so, either, nor how many orders it swallows. The next step is the same for every model: collect messages from the place where it's used. After that, you may compare."),
    deeper("u-deeper", "Opponents, private data, and doubtful cases", r"""
**An opponent who reads along.** With most problems, the world doesn't care about your model. Spam is different: whoever sends it notices that nothing arrives any more, and changes the text. In the notebook (stage *Reinforce*), we do this ourselves: with two small tricks, the share of spam that's found falls from 84% to 40%, and for the rule from 72% to 3%. That's why real filters don't only look at the text. They also look at what's expensive to change: who's sending, how many messages per minute, where a link leads, and how many people have pressed *spam*.

**Concept drift.** You can only notice ageing if you measure. Useful signals without any labels: the share of blocked messages per day, the share of words that the model doesn't know, and the distribution of the probabilities. If one of them jumps, somebody looks.

**Private data.** Messages are among the most private things there are. Train on the phone itself if possible, and don't collect texts, but at most counts. With *federated learning*, the phones learn separately, and only changes to the weights are sent, and never the messages. And a model can remember parts of its training texts. With TF-IDF, that's easy to see: a rare name is simply in the vocabulary. So remove words that occur in fewer than, say, 5 messages from different people.

**Active learning.** Which messages should Meena label? Not any 200, but mainly those about which the model is most uncertain, plus a few drawn at random. That often saves half of the work. But careful: the *examination* needs random messages, because the uncertain ones are more difficult than everyday life.

**Two limits instead of one.** Between *show* and *block*, there's a third possibility: a folder called *doubtful*. You'll calculate this in Reinforce."""),
    case_study(r"""
**Email.** Filters with naive Bayes became famous around 2002, when the programmer Paul Graham described how well simple word counts work. The large providers use many signals at the same time today, but the questions are still those of this chapter: what does a lost message cost, and who tells us about it?

**Support.** *Which department gets this letter?* is the same project with more classes. There, too, TF-IDF with a linear model is a strong opponent: it answers in a fraction of a millisecond, costs nearly nothing, and can explain itself. Many teams build it first, and only replace it if something better is *measurably* worth its price.

**Hospitals.** A well-known case: a model for X-ray pictures seemed to recognise pneumonia, but it had partly learned which hospital a picture came from. In one of them, there were more sick people. That's our `<#>`, only more dangerous.

**Authorities and banks.** They warn about fraud messages, and their warnings contain exactly the words of the fraud. A filter that only counts words blocks the warning, too. Our list of mistakes contains such a message."""),
    summary(["First the question and the costs, and then the data. In the formulas, $c$ is the price of a good message that gets blocked ($FP$), and spam that gets through ($FN$) costs 1.", "Look for near-duplicates, and keep each campaign in one part. Otherwise, the grade is too good: 11% missed instead of 21%.", "Let a model point at doubtful labels, and decide yourself. Write down what you've changed.", "A rule with one line is the opponent. Logistic regression with plain words lost to it, and only won with digits and punctuation.",
             "Open the test once, and give the range. 19 against 23 is not a proof.", "An honest grade only holds for data of the same kind. With today's messages, the filter failed."],
            [r"\text{cost} = c \cdot FP + FN", r"\text{block if } p > \frac{c}{c + 1}"]),
]

# ---------- Reinforce ----------
REINFORCE = ([
    trace_block("r-trace", "Calculate the examination again", TRACE, ["The test part.", "What the model did.", "A lost message counts tenfold.", "The share of the spam that was found.", "How many got through?", "The cost of the model.", "The rule: nobody lost, but 23 got through.", "The difference: 4 points, on 975 messages."], [(4, "passed"), (5, "cost"), (7, "saved")]),
    runnable("r-code-range", "How large does a test have to be?", CODE_RANGE),
    C_ERRORS,
    C_TRICKS,
    runnable("r-code-work", "The way you'd do it at work: a folder for doubtful cases", CODE_WORK),
    spot("Find the flaw", ["We found the campaigns first, and kept one message from each.", "We divided the messages into a working part and a test part.", "We tried out 19 limits on the test part, and took the one with the lowest cost.", "We reported the cost on the test part, with its range."], 2,
         "The limit has to be chosen with the working part, with out-of-fold predictions. If you choose it with the test part, the reported cost is the best of 19 attempts, and so it's too good."),
    matching("What does it help against?", [("Put each campaign into only one part", "Grades that are too good because of repetitions"), ("Out-of-fold predictions", "Wrong labels, and a limit chosen too optimistically"), ("A rule in one line", "A model that nobody needs"), ("200 messages from the place of use", "Distribution shift that nobody notices"), ("A range for each share", "Conclusions from too small a test")],
             "Each of these steps costs less than an hour. Leaving them out can cost the whole project."),
    cards([("What do you write down before you load the data?", "What's decided, what the classes mean, what each mistake costs, and what happens today."), ("Why are near-duplicates dangerous?", "They end up in the training and in the test. Then the model is asked what it already knows."), ("How do you find wrong labels quickly?", "With out-of-fold predictions. Read where the model disagrees strongly with the label."), ("Why does correcting labels like this flatter the model?", "You only find the wrong labels with which it disagrees."),
           ("From which probability on do you block if a lost message costs 10?", r"From $\frac{10}{11} \approx 0.91$ on, if the probabilities are honest."), ("What did `<#>` stand for?", "For numbers that had been crossed out, and only in the good messages: a trace of the collectors."), ("Why did logistic regression lose to the rule at first?", "Cleaning had thrown away the punctuation, and each number was a new word."), ("What doesn't an honest test show?", "How the model does with data from a different time or place.")]),
    explain("In 3–5 sentences, explain to Meena why a filter that finds 89% in the examination found none of the six fraud messages in today's style.", "The filter learned from messages that are more than 15 years old and come from Britain and Singapore. The examination used other messages from the same collection, so it only shows how well the filter does with new spam of the old kind. Today's fraud uses other words, for example KYC or WhatsApp, and the filter has never seen them. So the grade wasn't wrong, but it answered a different question. To find out how good it is for you, we need messages from your own phone.",
            ["The data are old and come from somewhere else", "The test comes from the same collection", "New words that the filter doesn't know", "Messages from the place of use are needed"]),
], practices([
    ("calculator", r"A school receives 2,000 messages a month, 300 of them spam. A lost message from parents costs 30 points, and spam in the inbox costs 1. Filter A finds 270 spam messages, and blocks 8 good ones. Filter B finds 200, and blocks 1. (a) Calculate the recall, the precision and the cost of both. (b) At which price for a lost message are the two equally good? (c) From which probability on should be blocked? (d) Filter B blocked 1 of 1,700. What's a careful upper limit for the coming month?",
     r"""**(a)** Filter A: recall $\frac{270}{300} = 90\%$, precision $\frac{270}{278} = 97.1\%$, cost $30 \cdot 8 + 30 = 270$.

Filter B: recall $66.7\%$, precision $\frac{200}{201} = 99.5\%$, cost $30 \cdot 1 + 100 = 130$.

And *block nothing* would cost $300$.

**(b)** $8c + 30 = c + 100$, so $7c = 70$, and $c = 10$. If a lost message costs less than 10 points, A is better, and otherwise B.

**(c)** $\frac{30}{31} = 0.97$. Assuming that the probabilities are honest. Close to 1, they often aren't, so check with out-of-fold predictions.

**(d)** With only 1 case, the Wilson range for $\frac{1}{1700}$ goes up to about $0.33\%$. That's up to 6 lost messages a month. Nobody can promise *at most one* after this test. And for a school, even 6 may be too many: then the filter should only *mark*, and not block."""),
    ("search", r"A company reports: *\"Our new classifier recognises angry customer emails with 97% accuracy. Trained on 50,000 emails from 2019 to 2023, tested on 10% of them, drawn at random. The labels come from our ticket system: whatever was forwarded to the complaints department counts as angry.\"* Find as many weak points as possible. What would you check first, and what would you ask for?",
     r"""**The number**
1. How many emails are angry? If it's 3%, then *nobody is angry* also has 97%. I'd ask for recall and precision, and for the result of a simple rule (exclamation marks, capital letters, *refund*).
2. There's no range, and no cost: what does a missed angry customer cost, and what does a wrong alarm cost?

**The division**
3. Drawn at random: the same customer writes five times about the same matter, with the old email quoted below. So there are siblings in both parts. Divide by customer or by case.
4. Trained and tested on the same years. The model will be used *now*. So: train up to 2022, test on 2023.

**The labels**
5. *Forwarded to the complaints department* isn't *angry*. Perhaps an employee forwards everything that contains the word *lawyer*. The model then learns the habits of employees.
6. What does the department write into the email when forwarding it? A note such as *FW: complaint* would be a leak!
7. Friendly complaints and angry praise: what do the labels say about them?

**Check first:** number 6, because it takes five minutes: look at the 20 words with the largest weights. Then number 3: divide by customer, and examine again.

**Ask for:** 300 emails from last month, drawn at random, and labelled by two people with a written definition. That's one day of work, and it's worth more than all the 50,000 old labels together."""),
    ("help", r"Meena agrees: for four weeks, the filter only marks messages, and she presses *right* or *wrong*. But she doesn't have much time: at most 5 minutes a day, so about 20 messages. How do you choose these 20? How do you find out after four weeks whether you may switch on the blocking? And what do you do with messages that contain private things?",
     r"""**The 20 messages a day, in two groups**
- **10 drawn at random** from all the messages. They're the *examination*. Never train with them. After 28 days, there are 280, and perhaps 40 of them are spam.
- **10 about which the filter is most uncertain,** or which it would block. They're for *learning*. Not from the same campaign twice.

Mix the two, and don't show Meena what the filter thinks. Otherwise, she tends to agree with it.

**After four weeks**
1. Train again with the old data plus the 280 messages for learning. Give the new ones more weight, because they're the right world.
2. Examine with the random ones. 40 spam messages give a wide range: with 32 found, it's 80%, from 65% to 90%. That's enough for *better than nothing*, and not for a fine comparison.
3. For lost messages, 240 good ones aren't enough to prove anything small: with 0 lost, up to 1.2% are still possible. So in addition, Meena looks at **everything** that would have been blocked. That's a short list, and here every mistake counts.

**My condition for switching on:** not a single order among the would-be blocked messages of four weeks, and clearly cheaper than the rule. And even then, blocked messages go to a folder that's kept for 30 days, and aren't deleted. Numbers in the address book are never blocked. This rule is worth more than any model.

**Private things:** the messages stay on her phone. I don't get a copy, but only the words and their counts, without names and numbers. People who write to Meena didn't agree to appear in a collection. What I need as an example, we make up ourselves."""),
    ("help", "**An open problem. There's no recipe this time.** Choose a text classifier that would really help in your own surroundings: in your hostel, at your college, in a family WhatsApp group, in a shop. Plan the project completely, on one page: the question, the costs, the data, the examination, the simplest rule, and the report. Then answer the hardest question: under which circumstances would you *not* build it?",
     r"""There isn't only one right answer. Here's one plan as an example: **notices at a college**. Every day, 30 messages arrive in the class group, and the two that matter get lost.

**1. The question.** *Does this message contain something that I have to do by a certain date?* Two people label 50 messages with this definition. If they often disagree, the definition isn't good enough yet.

**2. Costs.** Missing an examination date: 50 points. An unimportant message among the important ones: 1 point. So mark generously. It's the other way round than with spam!

**3. Data.** The group of the last two terms, with everybody's agreement, without names. Look for repetitions: the same notice is forwarded five times, with *Fwd:* and a smiley. Each notice is one campaign.

**4. Examination.** Train on the older term, and test on the newer one. Otherwise, the model knows the name of the examination already.

**5. The simplest rule.** Contains a date, or one of the words *deadline, last date, submit, exam, tomorrow*. I suspect that it finds 80%.

**6. Models.** TF-IDF with logistic regression, with digits as 0 and with punctuation. The messages mix Hindi and English in Latin letters, so pieces of characters will probably help.

**7. The report.** Found dates with their range, compared with the rule. Plus a list of *all* the missed ones, because there are only a few, and each one counts.

**When would I not build it?**
- If the rule is good enough. Then the project is finished after one afternoon, and that's a success.
- If a better *habit* solves the problem: a second group in which only the class representative may write.
- If people rely on it, and nobody looks at the group any more. Then one single missed message is worse than today's mess.
- If I can't get the agreement of those whose messages I need.
- If nobody will look after it next term.

If your plan contains a sentence like *then I'd rather not build it*, you've understood more than somebody who only knows how to train."""),
]))

# ---------- Practice ----------
assert near(20 / 21, 0.952, 0.0005) and near(0.5 * 0.98 + 0.5 * 0.7, 0.84, 1e-9) and near(45 / 50, 0.9, 1e-9) and near(30 * 0.05, 1.5, 1e-9)
assert near(1 / (1 + math.exp(-1.5)), 0.82, 0.005)
PRACTICE = (maths([
    ("A filter blocks 3 good messages and lets 40 spam messages through. A lost message costs 10 points, and spam in the inbox costs 1. What's the cost?", "70", 0.001, "Multiply each kind of mistake by its price, and add."),
    ("A lost message costs 20 points, and spam in the inbox costs 1. From which probability on should a message be blocked, if the probabilities are honest? (2 decimals)", "0.95", 0.005, "Compare the expected damage of blocking with that of letting through, and solve for the probability."),
    ("In a test, half of the spam messages have a sibling in the training. The model finds 98% of these and 70% of the others. What recall does the test show, in percent?", "84", 0.05, "Take the weighted mean of the two groups."),
    ("And how many percentage points too good is this compared with new campaigns?", "14", 0.05, "Compare with the group that the model can't know."),
    ("1,000 messages, 60 of them spam. What accuracy, in percent, does a filter have that never blocks anything?", "94", 0.05, "It's right for each good message."),
    ("In a text filter, the basic value is $-2$, and the message contains signs with the values $+2.5$, $+1.8$ and $-0.8$. What probability does the model give? (2 decimals)", "0.82", 0.005, "Add everything, and then put it into the sigmoid function."),
    ("A model blocks 50 messages, and 45 of them are spam. There were 60 spam messages altogether. What's the precision, in percent?", "90", 0.05, "Precision looks at the blocked messages only."),
    ("A model misses 30 of 300 spam messages. Afterwards, 10 of the missed ones turn out to be no spam at all. What's the recall now, in percent? (1 decimal)", "93.1", 0.06, "Both numbers change: the missed ones, and all the spam messages."),
    ("Filter A loses 5 good messages and lets 20 spam messages through. Filter B loses 1, and lets 60 through. At which price for a lost message do both cost the same?", "10", 0.001, "Write down both costs with an unknown price, and set them equal."),
]), coding([
    ("Write `same_campaign(a, b, limit=0.5)`. Turn both messages into small letters, replace each digit by `#`, and split them at spaces. Form the set of all **pairs** of neighbouring words. Return True if the number of common pairs, divided by the number of different pairs altogether (Jaccard), is at least `limit`. If a message has fewer than two words, only an exactly equal list of words counts.",
     "def same_campaign(a, b, limit=0.5):\n    # TODO\n    pass\n\nprint(same_campaign('You won 1000 pounds call now', 'you won 5000 pounds call us now'))",
     "def same_campaign(a, b, limit=0.5):\n    words = [''.join('#' if c.isdigit() else c for c in t.lower()).split() for t in (a, b)]\n    if min(len(w) for w in words) < 2:\n        return words[0] == words[1]\n    A, B = (set(zip(w, w[1:])) for w in words)\n    return len(A & B) / len(A | B) >= limit\n\nprint(same_campaign('You won 1000 pounds call now', 'you won 5000 pounds call us now'))",
     "assert same_campaign('You won 1000 pounds call now', 'you won 5000 pounds call us now') is not None, 'nothing is returned yet'\nassert same_campaign('You won 1000 pounds call now', 'you won 5000 pounds call us now') == True, '4 common pairs of 7'\nassert same_campaign('You won 1000 pounds call now', 'you won 5000 pounds call us now', 0.6) == False, '4 of 7 is less than 0.6'\nassert same_campaign('call me now', 'now call me', 0.5) == False, '1 common pair of 3: the order counts'\nassert same_campaign('ok', 'OK') == True and same_campaign('ok', 'yes') == False, 'messages with one word'\nassert same_campaign('ok', 'ok then') == False\nassert same_campaign('code 12', 'code 99') == True and same_campaign('code 12', 'code 123') == False, 'each digit becomes one #'",
     ["`zip(words, words[1:])` gives the pairs.", "`A & B` contains the common ones, and `A | B` all of them."]),
    ("Write `best_limit(labels, p, price)`. `labels` contains 1 for spam, and `p` the probabilities. A message is blocked if its probability is **at least** the limit. As limits, try out every value that occurs in `p`, and also `1.01` (block nothing). Return the pair `(limit, cost)` with the lowest cost: `price` for each blocked good message, and 1 for each spam message that gets through. In a tie, take the largest limit.",
     "def best_limit(labels, p, price):\n    # TODO\n    pass\n\nprint(best_limit([1, 0, 1, 0], [0.9, 0.7, 0.6, 0.1], 10))",
     "def best_limit(labels, p, price):\n    best = None\n    for limit in sorted(set(p) | {1.01}, reverse=True):\n        lost = sum(y == 0 and q >= limit for y, q in zip(labels, p))\n        through = sum(y == 1 and q < limit for y, q in zip(labels, p))\n        c = price * lost + through\n        if best is None or c < best[1]:\n            best = (limit, c)\n    return best\n\nprint(best_limit([1, 0, 1, 0], [0.9, 0.7, 0.6, 0.1], 10))",
     "assert best_limit([1, 0, 1, 0], [0.9, 0.7, 0.6, 0.1], 10) is not None, 'nothing is returned yet'\nassert tuple(best_limit([1, 0, 1, 0], [0.9, 0.7, 0.6, 0.1], 10)) == (0.9, 1)\nassert tuple(best_limit([1, 0, 1, 0], [0.9, 0.7, 0.6, 0.1], 0.5)) == (0.6, 0.5), 'if a lost message is cheap, block more'\nassert tuple(best_limit([0, 0, 1], [0.9, 0.8, 0.2], 10)) == (1.01, 1), 'sometimes, blocking nothing is the best'\nassert tuple(best_limit([1, 0], [0.9, 0.5], 0)) == (0.9, 0), 'in a tie, the largest limit'\nassert tuple(best_limit([1, 1, 0], [0.5, 0.5, 0.5], 1)) == (0.5, 1), 'equal probabilities are blocked together'",
     ["Go through the limits from the largest to the smallest.", "Only replace the best one if the new cost is really lower."]),
    ("Write `split_by_group(groups, share)`. `groups[i]` is the campaign of message `i`. Return two sorted lists of positions, `(train, test)`, so that no campaign is in both. Go through the campaigns in the order in which they first occur, and put each one **completely** into the test, as long as the test doesn't become larger than `share * len(groups)` by doing so. All the others go into the training.",
     "def split_by_group(groups, share):\n    # TODO\n    pass\n\nprint(split_by_group(['a', 'b', 'a', 'c', 'd'], 0.4))",
     "def split_by_group(groups, share):\n    members = {}\n    for i, g in enumerate(groups):\n        members.setdefault(g, []).append(i)\n    train, test = [], []\n    for m in members.values():\n        (test if len(test) + len(m) <= share * len(groups) else train).extend(m)\n    return sorted(train), sorted(test)\n\nprint(split_by_group(['a', 'b', 'a', 'c', 'd'], 0.4))",
     "assert split_by_group(['a', 'b', 'a', 'c', 'd'], 0.4) is not None, 'nothing is returned yet'\n_f = lambda g, s: tuple(list(x) for x in split_by_group(g, s))\nassert _f(['a', 'b', 'a', 'c', 'd'], 0.4) == ([1, 3, 4], [0, 2])\nassert _f(['a', 'a', 'a', 'b', 'c', 'a'], 0.4) == ([0, 1, 2, 5], [3, 4]), 'a is too large for the test, but b and c still fit in'\nassert _f([1, 2, 3, 4], 0.5) == ([2, 3], [0, 1])\nassert _f([1, 1], 0.5) == ([0, 1], []), 'rather no test than a divided campaign'\nassert _f(['x', 'y', 'x', 'y', 'z'], 0.6) == ([1, 3], [0, 2, 4]), 'x fits in, y does not, and z does'",
     ["First collect the positions of each campaign in a dictionary. It keeps the order.", "Check before adding whether the whole campaign still fits in."]),
    output_question("**In the notebook: Practice 1, *The busiest phone numbers*.** Write `busiest` there (the button *Open in Colab* is in the Understand stage, the problem is under *Part 2*). When the tests pass, the check prints an output. Paste it here.", P1, "Practice 1", ["`re.sub(r'(?<=\\d)[ -](?=\\d)', '', t)` removes a single space or dash between two digits.", "Turn the messages into a set first, and then the numbers in each message, too."]),
    output_question("**In the notebook: Practice 2, *The grade that was too good*.** Repair the examination that finds 100% of the spam. Paste the output here.", P2, "Practice 2", ["Ask of each line: does the test have a say in it?", "The order is: one message per campaign, divide, out-of-fold predictions in the training part, limit."], allow={0: (97, 100), 1: (70, 83)}),
]), concepts([
    ("Logistic regression with plain words costs 155 points, and the rule *five digits in a row* 133. What's the best next step?", ["Use a larger neural network", "Report the accuracy, because it looks better there", "Find out what the rule sees and the model doesn't, and change the preparation of the text", "Remove the rule from the comparison"], 2, "The rule saw digits, and the model only saw number-words that never came again. With digits as 0 and with punctuation, the cost fell to 74."),
    ("In the good messages, all the phone numbers were crossed out before publication, and in the spam, they weren't. What follows for a filter that looks for numbers?", ["It looks better in the examination than it will be in real life", "It looks worse in the examination than it will be in real life", "Nothing, since this affects training and test in the same way", "It can't be trained"], 0, "Precisely because it affects training and test in the same way, the examination doesn't show it."),
    ("The test shows a cost of 19 for the model and 23 for the rule, and the model is cheaper in 66% of the bootstrap draws. What may you write?", ["The model is significantly better", "Both are equally good", "The rule is better, because it's simpler", "The model found more spam. Whether it's cheaper in total isn't certain after this test"], 3, "66% is a tendency. *Not proven* doesn't mean *equally good*, either."),
]))

QUIZ = quiz([
    ("multi-select", "Practical", "What makes the grade of a text classifier look too good? Select all.", [0, 2, 3], "A range doesn't change the grade, and a simple rule makes the comparison more honest.", {"options": ["Siblings of test messages in the training part", "Giving the range of the grade", "Choosing the limit with the test part", "Traces of the source, such as numbers crossed out in only one class", "Comparing with a simple rule"]}),
    ("numerical", "Numerical", "A filter blocks 2 good messages, and lets 54 spam messages through. A lost message costs 10 points, and spam in the inbox costs 1. What's the cost?", "74", r"$10 \cdot 2 + 54$", {"tolerance": 0.001}),
    ("true-false", "Theory", "If the test messages were never used for training or for choosing anything, the grade shows how well the filter will do on Meena's phone today.", 1, "False. It only holds for messages of the same kind. Ours were old, and came from other countries.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", "A lost message costs 4 points, and spam in the inbox costs 1. From which probability on should a message be blocked, if the probabilities are honest?", "0.8", r"$p > 4(1 - p)$, so $p > \frac{4}{5}$", {"tolerance": 0.001}),
    ("mcq", "Practical", "How do you find wrong labels among 5,000 messages in one hour?", 1, "A model that hasn't seen the message points at the suspicious ones, and you decide by reading.", {"options": ["Delete all the messages on which the model makes a mistake", "Read the messages where the out-of-fold prediction disagrees most strongly with the label", "Read the first 200 messages", "Train on everything, and look at where the training error is high"]}),
    ("numerical", "Numerical", "Of 423 campaigns of spam, a model misses 21% if each campaign occurs only once. How many campaigns are that? (Round to a whole number.)", "89", r"$423 \cdot 0.21 = 88.8$", {"tolerance": 0.5}),
    ("debugging", "Coding", "What's wrong with this examination?", 2, "The vocabulary and the IDF values come from all the messages, including the test ones. The vectorizer belongs in the pipeline.", {"code": "X = TfidfVectorizer().fit_transform(texts)\nX_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y)\nmodel = LogisticRegression().fit(X_tr, y_tr)\nprint(cost(y_te, model.predict_proba(X_te)[:, 1] > 0.7))", "options": ["`stratify=y` isn't allowed for texts", "The limit has to be 0.5", "TF-IDF was calculated before the division, so the test has already had a say", "Logistic regression can't be used with TF-IDF"]}),
    ("interpretation", "Practical", "With 1,000 labelled messages, a filter finds 94% of the spam, and with 3,000, it also finds 94%. In real use, it finds hardly any. What should the next labels be?", 0, "More of the same doesn't help any more. What's missing is the world in which the filter is used.", {"options": ["Messages from the place where the filter is used", "3,000 more messages from the same collection", "Only messages that are longer than 100 characters", "None, a larger model solves the problem"]}),
    ("ordering", "Practical", "Bring the steps of an honest text project into the right order.", [3, 1, 4, 0, 2], "Question, data, division, choosing, examining.", {"items": ["Compare the rule and the models with the working part, and choose the limit", "Find near-duplicates and wrong labels", "Open the test part once, and give the range", "Write down the question and the costs", "Divide the data, each campaign completely into one part"]}),
    ("interview", "Practical", "An interviewer asks: *\"You have 100,000 labelled customer messages, and should build a classifier. What does your first week look like?\"* Write your answer, then tick the points you covered.",
     ["Clarify the decision, the definition of the classes, and the costs of each kind of error", "Look at the data: sources, near-duplicates, leaks, label quality (agreement of two people)", "Split honestly: by customer or campaign, and by time; lock away the test set", "Start with a simple rule, then TF-IDF with a linear model as a strong baseline", "Choose the threshold by cost on out-of-fold predictions; analyse the errors by groups", "Report with uncertainty, test on fresh data from production, and plan monitoring"], "Don't begin with the model. Interviewers listen for whether you ask about the costs and the source of the labels first.", {}),
])

APPLY, SOLUTION = output_apply(r"""
**Your own filter, examined honestly.** You solve the three milestones in the notebook (under *Part 3: Apply*), and paste the outputs here.

1. `choose` and `compare`: the limit that suits the costs, and the answer to *could this be chance?*
2. `build`: your own filter. It has to be at least 15% cheaper than the rule, on messages that it has never seen. Perhaps you'll notice that your clever ideas bring little compared with the model from the lesson. That's not a failure, but the most important result of this project: write it down.
3. `report`: four lines that hide nothing. The check also prints your complete report with real numbers. Read it as if you were Meena: would you switch on this filter?

""" + LINK, [A1, A2, A3], [
    ("Decide, and say how sure you are", "Limit by cost, and a paired bootstrap."), ("Your filter", "At least 15% cheaper than the rule."), ("The report", "Ranges, comparison, and today's messages.")],
    allow={1: {0: (0.2, 0.4), 1: (0.6, 0.8), 2: (95, 100)}, 2: {0: (31.9, 32.1), 1: (5, 27.3)}, 3: {0: (70, 99), 1: (0, 100)}})
os.makedirs(os.path.join(HERE, "solutions"), exist_ok=True)
with open(os.path.join(HERE, "solutions", SLUG + ".apply.py"), "w", encoding="utf-8") as f:
    f.write("# The outputs that the notebook prints. The solutions of the milestones are in ../d1_8_project.py\n" + SOLUTION)

write_chapter(MODULE, "tw-project", SLUG, "Project: A Filter for Meena's Messages", [
    ("cost of errors", "A price for each kind of mistake. It comes from the people who have to live with the mistakes, and not from the data.", r"c \cdot FP + FN"),
    ("near-duplicates", "Texts that are nearly the same, such as messages of one campaign. They belong in the same part of a split."),
    ("out-of-fold predictions", "Each text is judged by a model that wasn't trained with it. Useful for choosing limits and for finding wrong labels."),
    ("leak", "Information in the data that won't be there in real use, or that comes from how the data were collected."),
    ("paired bootstrap", "Draw the test cases again many times, and compare two models on the same draw each time."),
    ("distribution shift", "The data in use are different from the training data: another time, another place, other people."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, APPLY)
