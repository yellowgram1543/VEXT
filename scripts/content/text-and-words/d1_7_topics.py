"""
Generates D1.7 "Topic Models" and its notebook notebooks/d1-7-topic-models.ipynb (in our own words).

Run from the repo root (needs scikit-learn and scipy, and the internet once; takes about two minutes):
    python3 scripts/content/text-and-words/d1_7_topics.py
Check with scripts/content/verify_chapter.py.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from chapter_kit import *  # noqa: E402,F403
from notebook_kit import Notebook, output_question  # noqa: E402
import numpy as np  # noqa: E402

MODULE, SLUG = "text-and-words", "07-topic-models"
REF = {}
exec(open(os.path.join(HERE, "solutions", SLUG + ".apply.py"), encoding="utf-8").read(), REF)
LINK = "[Open the notebook in Colab](https://colab.research.google.com/github/yellowgram1543/VEXT/blob/master/notebooks/d1-7-topic-models.ipynb)"

# ---------- the notebook ----------
nb = Notebook("d1-7-topic-models", "D1.7 Topic Models", r"""
This notebook belongs to the VEXT chapter *Topic Models*. It has two parts:

1. **Lesson cells:** the programs from the page, with real speeches. Guess first, then run.
2. **Practice:** two problems with tests.

The texts are the *State of the Union* addresses, which the presidents of the USA gave to their parliament between 1945 and 2006 (collected by Kathleen Ahrens from C-SPAN, public domain). We've chosen them because they cover 60 years and many subjects. The word vectors in cell 5 are GloVe vectors (Stanford, public domain).

Run the first cell below before anything else. Your changes are only kept if you choose *File → Save a copy in Drive*.
""", """import gzip
import re
import tempfile
import urllib.request
import warnings
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.decomposition import NMF, PCA, LatentDirichletAllocation
from sklearn.feature_extraction.text import TfidfTransformer

warnings.simplefilter('ignore')
SOURCE = 'https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/'


def download(url, name):
    path = Path(tempfile.gettempdir()) / name
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    return path


speeches, lists = (zipfile.ZipFile(download(SOURCE + n + '.zip', f'vext-{n}.zip')) for n in ('state_union', 'stopwords'))
chunks, years = [], []                                         # each speech is cut into pieces of 120 words
for name in sorted(n for n in speeches.namelist() if n.endswith('.txt')):
    words = re.findall('[a-z]+', speeches.read(name).decode('latin-1').lower().replace("'s", ' '))
    for i in range(0, len(words) - 60, 120):
        chunks.append(words[i:i + 120])
        years.append(int(re.search(r'\\d{4}', name)[0]))
years = np.array(years)
stop = set(lists.read('stopwords/english').decode().split())
df = Counter(w for c in chunks for w in set(c))                # in how many pieces does a word occur?
vocab = sorted(w for w, n in df.items() if 10 <= n <= 0.2 * len(chunks) and w not in stop and len(w) > 2)
index = {w: i for i, w in enumerate(vocab)}
X = np.zeros((len(chunks), len(vocab)))                        # the table of counts (B7.1)
for i, c in enumerate(chunks):
    for w in c:
        if w in index:
            X[i, index[w]] += 1


def top(row, n=8):
    return [vocab[i] for i in np.argsort(-row, kind='stable')[:n]]


def coherence(words, X):
    # mean NPMI of all the pairs: do these words really occur in the same pieces?
    B = X[:, [index[w] for w in words]] > 0
    values = []
    for i in range(len(words)):
        for j in range(i):
            both = (B[:, i] & B[:, j]).mean()
            values.append(-1 if both == 0 else np.log(both / (B[:, i].mean() * B[:, j].mean())) / -np.log(both))
    return float(np.mean(values))


def lda(X, K, seed=0):
    return LatentDirichletAllocation(K, random_state=seed, max_iter=30, doc_topic_prior=0.1, topic_word_prior=0.01).fit(X)""")
nb.text("## Part 1: The lesson")
C_LDA = nb.code("u-nb-lda", "Twelve topics from 60 years of speeches", """print(len(chunks), 'pieces,', len(vocab), 'different words')
model = lda(X, 12)
for k, row in enumerate(model.components_):
    print(f'{k:>2}  coherence {coherence(top(row), X):5.2f}   {" ".join(top(row))}')
share = model.transform(X[:1])[0]
print('the first piece of 1945 consists of:', {int(k): round(float(share[k]), 2) for k in np.argsort(-share)[:3]})""", "Nobody tells the program what the speeches are about. Which topics would you expect? And will it be easy to give each list a name?")
C_NMF = nb.code("u-nb-nmf", "The same with a matrix decomposition", """T = TfidfTransformer(sublinear_tf=True).fit_transform(X)
model = NMF(12, init='nndsvda', random_state=0, max_iter=400)
share = model.fit_transform(T)
for k, row in enumerate(model.components_):
    print(f'{k:>2}  coherence {coherence(top(row), X):5.2f}   {" ".join(top(row))}')""", "NMF takes the TF-IDF table apart into two smaller ones. Are the lists easier to read than those of LDA?")
C_MANY = nb.code("u-nb-many", "How many topics are there?", """from scipy.optimize import linear_sum_assignment

def overlap(A, B):                                            # match the topics of two runs, and compare the top 10 words
    S = np.array([[len(set(top(a, 10)) & set(top(b, 10))) / 10 for b in B] for a in A])
    return S[linear_sum_assignment(-S)].mean()

T = TfidfTransformer(sublinear_tf=True).fit_transform(X)
mean = lambda rows: np.mean([coherence(top(r), X) for r in rows])
print(' K   coherence LDA   coherence NMF   two runs of LDA share')
for K in (3, 6, 12, 24):
    a, b = lda(X, K, 0).components_, lda(X, K, 1).components_
    c = NMF(K, init='nndsvda', random_state=0, max_iter=400).fit(T).components_
    print(f'{K:>2} {mean(a):>12.2f} {mean(c):>15.2f} {overlap(a, b):>18.0%} of the words')""", "With which number of topics is the coherence the highest? And if you train LDA twice with a different random start, do you get the same topics?")
C_MODERN = nb.code("u-nb-modern", "The modern way: embed, shrink, group, name", """from sklearn.cluster import HDBSCAN, KMeans

vectors = {}
with gzip.open(download('https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-50/glove-wiki-gigaword-50.gz', 'glove-50.gz'), 'rt', encoding='utf-8') as f:
    next(f)
    for _ in range(60000):
        w, *numbers = f.readline().rstrip().split(' ')
        vectors[w] = np.array(numbers, float)
idf = np.log(len(X) / (X > 0).sum(axis=0))
E = (X * idf) @ np.array([vectors.get(w, np.zeros(50)) for w in vocab])             # 1. one vector per piece
P = PCA(10, random_state=0).fit_transform(E / np.linalg.norm(E, axis=1, keepdims=True))   # 2. fewer dimensions
group = KMeans(12, n_init=10, random_state=0).fit_predict(P)                        # 3. groups

def names(group):                                                                   # 4. words that are typical of a group
    C = np.array([X[group == k].sum(axis=0) for k in range(group.max() + 1)])
    return C / C.sum(axis=1, keepdims=True) * np.log(1 + C.sum() / len(C) / (C.sum(axis=0) + 1e-9))

for k, row in enumerate(names(group)):
    print(f'{k:>2}  {(group == k).sum():>4} pieces   {" ".join(top(row))}')
print('HDBSCAN:', dict(Counter(HDBSCAN(min_cluster_size=25).fit_predict(P).tolist())), ' (-1 means: belongs to no group)')""", "Now each piece gets a vector, and the pieces are grouped. HDBSCAN (B5.6) looks for the number of groups by itself. How many will it find?")
C_TIME = nb.code("u-nb-time", "Which topics rise and fall?", """T = TfidfTransformer(sublinear_tf=True).fit_transform(X)
model = NMF(12, init='nndsvda', random_state=0, max_iter=400)
share = model.fit_transform(T)
share /= share.sum(axis=1, keepdims=True) + 1e-12
decades = range(1940, 2010, 10)
print(' ' * 31, '  '.join(f'{d}s' for d in decades))
for k, row in enumerate(model.components_):
    print(f'{" ".join(top(row, 3)):<31}', '  '.join(f'{share[years // 10 * 10 == d, k].mean():5.0%}' for d in decades))
print('pieces that contain the word applause:', {d: sum('applause' in c for c, y in zip(chunks, years) if y // 10 * 10 == d) for d in decades})""", "What share does each topic have in each decade? One of them rises steeply at the end. Before you explain it with world history, look at the last line.")
C_NOISE = nb.code("u-nb-noise", "Topics in a text without any meaning", """rng = np.random.default_rng(0)
tokens = np.repeat(np.tile(np.arange(len(vocab)), len(X)), X.astype(int).ravel())
rng.shuffle(tokens)                                           # all the words of all the speeches, mixed up
mixed, place = np.zeros_like(X), 0
for i, n in enumerate(X.sum(axis=1).astype(int)):             # each piece keeps its length
    np.add.at(mixed[i], tokens[place:place + n], 1)
    place += n

real, fake = lda(X, 12).components_, lda(mixed, 12).components_
for row in fake[:5]:
    print(' '.join(top(row)))
print(f'mean coherence: {np.mean([coherence(top(r), X) for r in real]):.2f} for the speeches, {np.mean([coherence(top(r), mixed) for r in fake]):.2f} for the mixture')""", "We mix up all the words, so that there are no topics any more. What does LDA do now? Does it refuse, or does it still print twelve lists?")
nb.text("## Part 2: Practice\n\nWrite your solution, run the cell, and then run the check cell under it. When the tests pass, it prints an output. Paste it on the page, in the *Practice* stage.")
P1 = nb.problem("Practice 1: What's typical of a decade?", """
Write `typical(counts, n)`: `counts` is a table with one row per group and one column per word. For each group, return the `n` words with the highest class TF-IDF, as a list of lists:

$$\\frac{\\text{count of the word in the group}}{\\text{all the words in the group}} \\cdot \\ln\\left(1 + \\frac{\\text{mean number of words per group}}{\\text{count of the word in all the groups}}\\right)$$

Use `top(row, n)` for the names. The check then groups the speeches by decade.
""", """def typical(counts, n):
    # TODO
    pass""", """def typical(counts, n):
    counts = np.asarray(counts, float)
    tf = counts / counts.sum(axis=1, keepdims=True)
    weight = np.log(1 + counts.sum() / len(counts) / counts.sum(axis=0))
    return [top(row, n) for row in tf * weight]""", """def check():
    small = np.ones((2, len(vocab)))
    small[0, index['farm']] = 9
    small[1, index['tax']] = 9
    r = typical(small, 1)
    assert r is not None, 'nothing is returned yet'
    assert r == [['farm'], ['tax']], f'got {r}'
    big = small.copy()
    big[:, index['peace']] = 30
    big[0, index['farm']] = 29
    assert typical(big, 1)[0] == ['farm'], 'a word that is frequent in ALL the groups should get a smaller weight'
    counts = np.array([X[years // 10 * 10 == d].sum(axis=0) for d in range(1940, 2010, 10)])
    return chr(10).join(f'{d}s: {" ".join(w)}' for d, w in zip(range(1940, 2010, 10), typical(counts, 4)))""")
P2 = nb.problem("Practice 2: Look for artefacts", """
Before you believe a trend, look for words that suddenly appear. Write `newcomers(first_year, least, n)`: among all the words in `vocab` that occur in at least `least` pieces, find the `n` words with the **highest share of pieces from `first_year` or later**. Return a list of pairs (word, share), the highest share first. In a tie, the word that comes first in the alphabet wins.

Use `X > 0` and `years`.
""", """def newcomers(first_year, least, n):
    # TODO
    pass""", """def newcomers(first_year, least, n):
    B = X > 0
    total, late = B.sum(axis=0), B[years >= first_year].sum(axis=0)
    found = [(w, float(late[i] / total[i])) for i, w in enumerate(vocab) if total[i] >= least]
    return sorted(found, key=lambda p: (-p[1], p[0]))[:n]""", """def check():
    r = newcomers(2001, 60, 5)
    assert r is not None, 'nothing is returned yet'
    assert len(r) == 5 and all(0 <= s <= 1 for _, s in r) and [s for _, s in r] == sorted((s for _, s in r), reverse=True), 'five pairs (word, share), the highest share first'
    for w, s in r:
        inside = [y for c, y in zip(chunks, years) if w in c]
        assert len(inside) >= 60, f'{w} occurs in only {len(inside)} pieces'
        assert abs(s - np.mean([y >= 2001 for y in inside])) < 1e-9, f'{w}: count pieces, and not occurrences'
    assert newcomers(1900, 60, 2)[0][1] == 1 and newcomers(1900, 60, 2)[0][0] == min(w for w in vocab if (X[:, index[w]] > 0).sum() >= 60), 'in a tie, the alphabet decides'
    return chr(10).join(f'{w}: {s:.0%} of its pieces are from 2001 or later' for w, s in r)""")
nb.text("## Finished?\n\nPaste the outputs on the page. The Apply stage of this chapter runs on the page itself. If you like, go on here: add `applause` to the set `stop` in the first cell, run everything again, and look at how the topics change.")
nb.save()

out = C_TIME["data"]["output"]
APPLAUSE = [int(x) for x in re.findall(r"\d+(?=%)", next(l for l in out.split("\n") if l.startswith("applause")))]
assert APPLAUSE[0] <= 1 and APPLAUSE[-1] == 33 and re.search(r"HDBSCAN: \{-1: 2913\}", C_MODERN["data"]["output"])
NOISE = [float(x) for x in re.findall(r"-?\d\.\d\d", C_NOISE["data"]["output"])]
MANY = [[float(x) for x in re.findall(r"\d\.\d\d|\d+(?=%)", l)] for l in C_MANY["data"]["output"].split("\n")[1:]]
print(APPLAUSE, NOISE, MANY)
assert NOISE[0] > 0.1 and abs(NOISE[1]) < 0.02 and all(m[1] > m[0] for m in MANY) and max(m[2] for m in MANY) <= 55 and max(range(4), key=lambda i: MANY[i][1]) == 2

# ---------- by hand ----------
p = REF["chances"](np.array([2.0, 1.0]), np.array([3.0, 0.0]), np.array([9.0, 8.0]), 0.5, 0.5, 4)
assert near(2.5 * 3.5 / 11, 0.795, 0.0005) and near(1.5 * 0.5 / 10, 0.075, 1e-9) and np.allclose(p, [0.914, 0.086], atol=0.0005)
assert near(0.7 * 0.3 + 0.3 * 0.1, 0.24, 1e-9) and near(0.21 / 0.24, 0.875, 1e-9)
assert near(math.log(2) / -math.log(0.1), 0.30, 0.002) and near(11 / 5, 2.2, 1e-9) and near(2.2 * 2, 4.4, 1e-9)
assert near(0.08 * math.log(1 + 100 / 10), 0.192, 0.0005) and near(0.1 * math.log(1 + 100 / 300), 0.029, 0.0005)

assert near(7.5 / 11, 0.68, 0.003) and near(12.1 / 42, 0.288, 0.0005) and near(0.1 / 42, 0.0024, 0.0001)

# ---------- code for the page ----------
TRACE = """docs = [["chai", "milk"], ["milk", "sugar"], ["roof", "leak"], ["chai", "sugar"]]
n = len(docs)
p_chai = sum("chai" in d for d in docs) / n
p_milk = sum("milk" in d for d in docs) / n
both = sum("chai" in d and "milk" in d for d in docs) / n
expected = p_chai * p_milk
ratio = both / expected
roof_too = sum("chai" in d and "roof" in d for d in docs)"""

CODE_STORY = """import numpy as np
rng = np.random.default_rng(3)                               # change the number, and get new notes

topics = {'drinks':  {'chai': 0.4, 'milk': 0.3, 'ginger': 0.2, 'sugar': 0.1},
          'repairs': {'roof': 0.4, 'leak': 0.3, 'ladder': 0.2, 'nail': 0.1}}
for alpha in (0.1, 1, 20):
    print(f'alpha = {alpha}')
    for _ in range(3):
        mix = rng.dirichlet([alpha, alpha])                  # 1. how much of each topic?
        words = []
        for _ in range(8):
            t = str(rng.choice(list(topics), p=mix))         # 2. for each word: draw a topic,
            words.append(str(rng.choice(list(topics[t]), p=list(topics[t].values()))))      # 3. and then a word from it
        print(f'   {mix[0]:4.0%} drinks:', ' '.join(words))"""

CODE_GIBBS = """import numpy as np
rng = np.random.default_rng(1)

docs = [d.split() for d in ('chai milk chai sugar', 'milk sugar chai', 'roof leak nail roof', 'leak roof rain', 'chai milk roof leak', 'sugar milk chai milk', 'nail rain leak')]
vocab = sorted({w for d in docs for w in d})
K, a, b = 2, 0.3, 0.1
z = [[int(rng.integers(K)) for _ in d] for d in docs]        # at first, each word gets any topic

def tables():
    N, M = np.zeros((len(docs), K)), np.zeros((K, len(vocab)))
    for d, doc in enumerate(docs):
        for w, k in zip(doc, z[d]):
            N[d, k] += 1; M[k, vocab.index(w)] += 1
    return N, M

for round_ in range(21):
    if round_ in (0, 1, 5, 20):
        print(f'round {round_:>2}:', '  |  '.join(' '.join(f'{w}{k}' for w, k in zip(doc, z[d])) for d, doc in enumerate(docs[:5])))
    for d, doc in enumerate(docs):
        for i, w in enumerate(doc):
            z[d][i] = -1                                     # take the word out
            N, M = np.zeros(K), np.zeros((K, 2))
            for e, other in enumerate(docs):
                for v, k in zip(other, z[e]):
                    if k >= 0:
                        N[k] += e == d; M[k] += (v == w, 1)
            p = (N + a) * (M[:, 0] + b) / (M[:, 1] + b * len(vocab))
            z[d][i] = int(rng.choice(K, p=p / p.sum()))      # and give it a new topic

N, M = tables()
for k in range(K):
    print(f'topic {k}:', [vocab[i] for i in np.argsort(-M[k], kind='stable')[:4]])"""

CODE_NMF = """import numpy as np
rng = np.random.default_rng(0)
words = ['chai', 'milk', 'sugar', 'roof', 'leak', 'nail']
X = np.array([[4, 2, 1, 0, 0, 0], [2, 1, 1, 0, 0, 0], [0, 0, 0, 3, 2, 1], [0, 0, 0, 1, 1, 0], [2, 1, 0, 3, 2, 1]], float)    # 5 notes

W, H = rng.random((5, 2)) + 0.1, rng.random((2, 6)) + 0.1
for step in range(201):
    if step in (0, 1, 10, 200):
        print(f'step {step:>3}: error {((X - W @ H) ** 2).sum():.3f}')
    H *= (W.T @ X) / (W.T @ W @ H + 1e-12)                   # only multiply: whatever is positive stays positive
    W *= (X @ H.T) / (W @ H @ H.T + 1e-12)

size = H.sum(axis=1)
print('topics (shares of the words):')
for k in np.argsort(-H[:, 0]):
    print('  ', {w: round(float(v), 2) for w, v in zip(words, H[k] / size[k]) if v / size[k] > 0.01})
print('the last note contains:', (W[4] * size).round(1)[np.argsort(-H[:, 0])], 'words of each topic')"""

CODE_WORK = """from collections import Counter

# three topics, as a model has returned them: (words, share in January, share in February), and typical notes
topics = [(['delivery', 'late', 'van', 'morning'], 0.12, 0.31, ['the van came late again', 'no delivery this morning', 'late delivery, cold food']),
          (['regards', 'sent', 'iphone', 'from'], 0.10, 0.22, ['sent from my iphone', 'kind regards, sent from my phone', 'regards']),
          (['good', 'nice', 'very', 'really'], 0.30, 0.29, ['very good', 'really nice place', 'good, very good'])]
n_jan, n_feb = 400, 420                                      # how many notes there were

for words, p, q, notes in topics:
    both = (p * n_jan + q * n_feb) / (n_jan + n_feb)
    error = (both * (1 - both) * (1 / n_jan + 1 / n_feb)) ** 0.5
    z = (q - p) / error                                      # is the change larger than chance? (A7.4)
    inside = sum(any(w in n for w in words) for n in notes) / len(notes)
    print(f'{" ".join(words):<28} {p:.0%} -> {q:.0%}   z = {z:4.1f}   {"real change" if abs(z) > 3 else "could be chance"}')
    print(f'   read before you report it: {notes[0]!r}')
print('Two topics have grown. Only one of them is news: the other one is a signature under the message.')"""

UNDERSTAND = [
    story("The Chest in the Back Room", r"""
In the back room, there's a chest that nobody has opened for years. Inside are all the notes that Meena has ever written down: orders, bills, complaints, recipes, things to remember. Nobody has ever sorted them.

"How do I tidy something up if I don't know what's in it?" asks the niece.

"Just begin," says Meena.

So she begins, without a plan. She throws each note onto one of four piles, at random. Then she takes them up again, one after the other, and asks each time: on which pile are there already words like these? *Roof, ladder, rain*: over there. *Milk, sugar, ginger*: here. In the first round, hardly anything fits. In the third one, the piles begin to look like something. In the tenth round, hardly a note moves any more.

"Repairs," she says, and points. "Drinks. Money. And this one..." She leafs through the fourth pile. *Regards, Monday, please, thank you.* "This one is nothing at all."

"It's a pile," says Firoz.

"Yes," says the niece. "But only because I wanted four." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
You have 50,000 messages, nobody has labelled them, and somebody asks: *what are they about?* A **topic model** sorts texts by their words, without any labels. It's useful, and it's easy to misread. There are five parts:

1. **LDA:** a story of how texts come into being, and why it helps.
2. **Gibbs sampling:** turn the story round and find the topics, word by word, with a pencil.
3. **NMF:** the same aim with a matrix decomposition.
4. **How many topics, and are they any good?** Coherence, stability, and your own eyes.
5. **The modern way** with vectors and groups, and how topics turn out to be an illusion.

The ideas are calculated on this page, and the real speeches from 60 years are in the **notebook**: """ + LINK + r""". You need the bag of words (B7.1), Gibbs sampling (A7.3), and matrix approximation (A3.6). A good place for a break is after part 3."""),

    callout("u-lda", "definition", "Part 1: A story of how texts come into being", r"""
**[[Latent Dirichlet allocation]]** (**LDA**, David Blei, Andrew Ng and Michael Jordan, 2003) begins with a story. It's made up, and that's all right. Imagine that each text was written like this:

1. Roll the dice for the text's **mixture of topics** $\boldsymbol\theta$. For example: 70% drinks, 30% repairs.
2. For each word in the text:
   - draw a **topic** from this mixture,
   - and then draw a **word** from this topic's list of words $\boldsymbol\phi$.

A **[[topic]]** is nothing but a distribution over all the words: *chai* 40%, *milk* 30%, *ginger* 20%, and so on. A text is a mixture of topics. That's the difference from clustering (B5.1), where each text belongs to exactly *one* group.

Of course nobody writes like this. The order of the words plays no role, as in the bag of words. But now we can ask the question the other way round: *we only see the words. Which topics and which mixtures make these words the most probable?*

The two kinds of dice are **Dirichlet distributions**, hence the name. They have one knob each: $\alpha$ for the mixtures, and $\beta$ for the lists of words. Small values mean: few topics per text, and few words per topic."""),
    runnable("u-code-story", "Let the story write: what does alpha do?", CODE_STORY),
    worked("u-we-story", "How probable is a word?", [
        ("The way via *drinks*", r"Draw the topic *drinks* ($0.7$), and then the word *milk* from it ($0.3$): $0.7 \cdot 0.3 = 0.21$."),
        ("The way via *repairs*", r"$0.3 \cdot 0.1 = 0.03$. (Perhaps somebody spilled milk while repairing something.)"),
        ("Together", r"$P(\text{milk}) = 0.21 + 0.03 = 0.24$."),
        ("Turned round", r"If *milk* stands there, from which topic did it come? $\frac{0.21}{0.24} = 87.5\%$ from *drinks*. That's Bayes again (A5.2)."),
        ("What's missing?", "We knew the mixture and the lists. In reality, we only see the words, and have to find *both* at the same time.")],
        "The story adds up over all the topics. So the same word may belong to several topics, and that's right: a bank in money matters and a bank by the river.",
        r"A note has the mixture 70% *drinks* and 30% *repairs*. In *drinks*, the word *milk* has the probability $0.3$, and in *repairs* $0.1$. How probable is *milk* in this note, and where did it come from?"),
    viz("u-viz-alpha", "Two topics: which mixtures does alpha prefer?", "function-plot", {
        "x": {"min": 0.01, "max": 0.99, "label": "share of the first topic"}, "y": {"min": 0, "max": 5, "label": "how often (not normalised)"},
        "params": [{"name": "a", "min": 0.2, "max": 5, "step": 0.1, "value": 0.5, "label": "alpha"}],
        "functions": [{"expr": "(4*x*(1-x))^(a-1)", "label": "prefers", "color": PURPLE}],
        "instructions": "Below 1, nearly all the texts are about a single topic: the curve is high at both edges. At 1, all the mixtures are equally frequent. Above 1, most texts are half and half. Which value fits short messages?"}),

    callout("u-gibbs", "definition", "Part 2: Finding topics by Gibbs sampling", r"""
The niece has done it right: begin anyhow, and then improve again and again. Here, each single *word* gets a topic, and not each note.

**[[Collapsed Gibbs sampling]]** (Griffiths and Steyvers, 2004):
1. Give each word in each text a random topic.
2. Take one word, and remove its topic.
3. Calculate for each topic how well it fits, given *all the other* words (the formula is below).
4. **Draw** a new topic with these probabilities.
5. Go on with the next word. Repeat this for many rounds.

This is the formula for step 3:

$$P(\text{topic } k) \propto \underbrace{(n_{d,k} + \alpha)}_{\text{how much of } k \text{ is in this text?}} \cdot \underbrace{\frac{n_{k,w} + \beta}{n_k + \beta V}}_{\text{how typical is the word of } k?}$$

$n_{d,k}$ is how many words of the text $d$ have the topic $k$, $n_{k,w}$ is how often the word $w$ has the topic $k$ in all the texts, and $V$ is the size of the vocabulary.

Both factors look like smoothed shares (D1.2), and that's what they are. *Collapsed* means that the unknown mixtures and lists have been integrated out, so that only counting is left. And in the end, you read off the topics from the counts."""),
    worked("u-we-gibbs", "One word looks for its topic", [
        ("How much of each topic is in the note?", r"Topic 1: $2 + 0.5 = 2.5$. Topic 2: $1 + 0.5 = 1.5$."),
        ("How typical is *milk*?", r"Topic 1: $\frac{3 + 0.5}{9 + 0.5 \cdot 4} = \frac{3.5}{11} = 0.318$. Topic 2: $\frac{0 + 0.5}{8 + 2} = 0.05$."),
        ("Multiply", r"Topic 1: $2.5 \cdot 0.318 = 0.795$. Topic 2: $1.5 \cdot 0.05 = 0.075$."),
        ("As probabilities", r"$\frac{0.795}{0.870} = 91\%$ and $9\%$."),
        ("And now?", "Roll the dice! It will probably be topic 1, but not certainly. That's what keeps the search from getting stuck too early.")],
        "Two questions, multiplied: what is this text about, and where does this word feel at home? That's the whole algorithm.",
        r"Without the word *milk*, its note has 2 words from topic 1 and 1 word from topic 2. In all the notes, *milk* has topic 1 three times and topic 2 never. The topics have 9 and 8 words altogether. $V = 4$, $\alpha = \beta = 0.5$. Which topic does *milk* get?"),
    runnable("u-code-gibbs", "Seven notes, two topics: watch the words move", CODE_GIBBS),
    worked("u-we-readoff", "From the counts to the topics", [
        ("The mixture of the note", r"$\frac{7 + 0.5}{10 + 2 \cdot 0.5} = \frac{7.5}{11} = 68\%$ *drinks*, and $\frac{3.5}{11} = 32\%$ *repairs*."),
        ("*milk* in the topic *drinks*", r"$\frac{12 + 0.1}{40 + 20 \cdot 0.1} = \frac{12.1}{42} = 28.8\%$."),
        ("*roof* in the topic *drinks*", r"It never occurred there: $\frac{0.1}{42} = 0.24\%$. Small, but not zero. That's what the smoothing is for (D1.2)."),
        ("The list", "Calculate this for all the words, and sort. The first ten are what people look at when they talk about *a topic*."),
        ("More than one round", "The last round is only one draw. It's better to take the mean over several late rounds, as always with Gibbs sampling (A7.3).")],
        "After the sampling, two tables of counts contain everything: one gives the mixture of each text, and the other one the word list of each topic.",
        r"After many rounds, 7 of the 10 words in a note have the topic *drinks*, and 3 have *repairs*. In all the notes, 40 words have the topic *drinks*, and 12 of them are *milk*. None is *roof*. $\alpha = 0.5$, $\beta = 0.1$, $V = 20$. What are the note's mixture and the topic's word list?"),
    C_LDA,
    worked("u-we-read", "How do you read such a list?", [
        ("Some are clear", "*defense, military, forces, nuclear, weapons*. *health, insurance, medical*. Everybody would give these the same name."),
        ("Some are mixtures", "Two subjects in one list, because we only allowed 12 topics."),
        ("Some are nothing", "*great, freedom, human, free, life*. That's how people speak at the end of a speech. It's a *way of speaking*, and not a subject."),
        ("Some are about the format", "*president, state, union, members, house*: the greeting. And *applause*? We'll come back to this one."),
        ("The names come from you", "The model only says: these words like to stand together. Whoever writes *Defence* above the list adds something. So always show the words as well.")],
        "Not every topic is a theme. In nearly every model, a part of them is style, format, or rubbish. That's normal, and you should say so.",
        "The model has returned 12 lists of words. What do you do with them?"),

    callout("u-nmf", "definition", "Part 3: The same with matrices", r"""
You can also write it as a matrix. $X$ is the table of counts or TF-IDF values: one row per text, one column per word. We're looking for

$$X \approx W H, \qquad W \ge 0, \; H \ge 0$$

- $W$ (texts × topics): how much of each topic is in each text?
- $H$ (topics × words): which words belong to each topic?

This is a low-rank approximation as in A3.6, with one additional condition: **nothing may be negative**. So it's called **[[non-negative matrix factorization]]** (**NMF**, made popular by Daniel Lee and Sebastian Seung in 1999).

Why does this condition make such a difference? With the SVD, a text may consist of *3 times topic A minus 2 times topic B*. This describes the table better, but what's *minus sport* supposed to mean? If everything is only *added*, the topics turn into parts that one can recognise.

**Learning** is surprisingly simple. Start with random positive numbers, and multiply again and again:

$$H \leftarrow H \cdot \frac{W^\top X}{W^\top W H}, \qquad W \leftarrow W \cdot \frac{X H^\top}{W H H^\top}$$

(element by element). If the prediction is too small somewhere, the fraction is above 1, and the value grows. The error never rises in any step."""),
    worked("u-we-nmf", "One number in NMF", [
        ("The prediction", r"$1 \cdot (2, 1) = (2, 1)$. Much too small."),
        ("The top of the fraction", r"How well does the note fit the topic? $2 \cdot 4 + 1 \cdot 3 = 11$."),
        ("The bottom", r"What does the prediction give? $2 \cdot 2 + 1 \cdot 1 = 5$."),
        ("The new weight", r"$1 \cdot \frac{11}{5} = 2.2$."),
        ("The new prediction", r"$(4.4, \; 2.2)$, against the truth $(4, 3)$. The errors were $2$ and $2$, and now they're $0.4$ and $0.8$ ✓."),
        ("Do you recognise it?", r"$\frac{\mathbf t \cdot \mathbf x}{\mathbf t \cdot \mathbf t}$ is the projection onto a line (A2.5). With a single topic, one step already gives the best solution.")],
        "Multiplying instead of subtracting: this is how NMF manages to keep everything positive without any extra rule.",
        r"A topic has the word weights $\mathbf t = (2, 1)$ for *chai* and *milk*. A note contains the counts $\mathbf x = (4, 3)$. At the moment, its weight for this topic is $1$. What is it after one step?"),
    C_NMF,
    compare("u-table-two", "LDA or NMF?", ["", "LDA", "NMF"], [
        ["Idea", "A story with probabilities", "A matrix made of two smaller ones"], ["Input", "Counts", "Usually TF-IDF"], ["Result", "True shares: each text adds up to 1", "Weights, which you can normalise"],
        ["With our speeches", "Lists with more general words", "Clearer lists, higher coherence"], ["Speed", "Slower", "Faster"], ["Well suited", "Long texts, if you need honest shares", "Short texts, and a first quick look"]]),

    callout("u-good", "definition", "Part 4: How many topics, and are they any good?", r"""
You have to choose the number $K$ yourself. And then comes the unpleasant question: how do you judge a result if there are no labels?

**[[Topic coherence]]** asks: do the top words of a topic really occur in the same texts? For two words, the normalised PMI (**[[NPMI]]**) measures this:

$$\text{NPMI}(a, b) = \frac{\ln \frac{P(a, b)}{P(a)\,P(b)}}{-\ln P(a, b)}$$

It lies between $-1$ (they never meet) and $1$ (always together), and $0$ means chance. The coherence of a topic is the mean over all the pairs of its top words.

**Stability:** do you find the same topics with a different random start?

**Your own eyes:** the *intruder test*. Take five top words, smuggle in a wrong one, and ask somebody to find it. If people can't do it, the topic has no meaning that they could recognise.

Earlier, people often used the *perplexity* (D1.2) on new texts. But in 2009, Jonathan Chang and others showed that models with a better perplexity sometimes had topics that people understood *less* well."""),
    worked("u-we-npmi", "Do *chai* and *milk* belong together?", [
        ("The shares", r"$P(\text{chai}) = 0.2$, $P(\text{milk}) = 0.25$, together $P = 0.1$."),
        ("By chance", r"$0.2 \cdot 0.25 = 0.05$. So they meet twice as often as by chance."),
        ("The PMI", r"$\ln 2 = 0.693$."),
        ("Normalise", r"$-\ln 0.1 = 2.303$. So $\text{NPMI} = \frac{0.693}{2.303} = 0.30$."),
        ("Is that a lot?", r"In our speeches, the average of a good topic lies between $0.2$ and $0.35$, and the average over all of them around $0.1$ to $0.25$.")],
        "A single number doesn't tell you much. What counts is the comparison: between topics, between models, and above all with chance.",
        "Of 100 notes, 20 contain *chai*, 25 contain *milk*, and 10 contain both. What's their NPMI?"),
    quick("u-qc-npmi", "Two words each occur in 30% of the texts, and both together in 9%. What's their NPMI?", "0", r"$0.3 \cdot 0.3 = 0.09$: exactly as often as by chance, so $\ln 1 = 0$."),
    C_MANY,
    worked("u-we-many", "What the measurement says", [
        ("The coherence", f"For NMF, it's highest at $K = 12$ with {MANY[2][1]:.2f}. But the curve is flat: with 6 or 24 topics, it's nearly as good."),
        ("LDA against NMF", "NMF is ahead for every $K$."),
        ("The stability", f"Two runs of LDA with a different start share only {min(m[2] for m in MANY):.0f}% to {max(m[2] for m in MANY):.0f}% of the top words. So about half of each list depends on chance!"),
        ("So how many topics are *there*?", "The question has no answer. *Money matters* can be one topic, or *taxes, budget, debts*. It depends on how closely you want to look."),
        ("In practice", "Try out three or four values, look at the lists, and take the one that helps the people who have to work with it. Then train several times, and only report topics that come up again and again.")],
        "The number of topics is a decision, like the scale of a map. There's no right scale, only one that suits the journey.",
        "We've tried out 3, 6, 12 and 24 topics, and trained each LDA twice. Which number is the right one?"),

    callout("u-modern", "definition", "Part 5: The modern way", r"""
LDA and NMF only know the words as they're written. *Doctor* and *physician* are strangers to them, and in short messages, there are hardly any words in common. So today, people often do it in four steps, for example with the program *BERTopic* (Maarten Grootendorst, 2022):

1. **Embed:** a vector for each text, so that similar meanings are close together (D1.5, and better: D4.1).
2. **Shrink:** fewer dimensions, with PCA or UMAP (B5.3, B5.4).
3. **Group:** k-means or HDBSCAN (B5.1, B5.6).
4. **Name:** look for words that are typical of each group.

For step 4, there's **[[class TF-IDF]]**: put all the texts of a group together as if they were a single one, and give each word the weight

$$\frac{\text{count in the group}}{\text{words in the group}} \cdot \ln\left(1 + \frac{\text{mean number of words per group}}{\text{count in all the groups}}\right)$$

Or you show ten texts of each group to a language model and ask it for a name. That's convenient, but it also finds a beautiful name for rubbish.

**The price:** each text now belongs to exactly one group. For long texts with several subjects, cut them into paragraphs first."""),
    worked("u-we-ctfidf", "Which word gives the group its name?", [
        ("*samosa* in the group", r"$\frac{8}{100} = 0.08$."),
        ("How special is it?", r"$\ln(1 + \frac{100}{10}) = \ln 11 = 2.40$."),
        ("Its weight", r"$0.08 \cdot 2.40 = 0.19$."),
        ("*please*", r"$\frac{10}{100} \cdot \ln(1 + \frac{100}{300}) = 0.1 \cdot 0.29 = 0.029$."),
        ("The name", "*samosa* wins clearly, although *please* occurs more often in the group.")],
        "The same idea as TF-IDF, one level higher: not what's typical of a text, but what's typical of a group of texts.",
        "A group contains 100 words: *samosa* 8 times and *please* 10 times. In all the groups together, *samosa* occurs 10 times and *please* 300 times. On average, a group has 100 words. Which word describes the group better?"),
    C_MODERN,
    callout("u-modern-result", "note", "An honest result", r"""
With our speeches, the modern way isn't better than NMF. And HDBSCAN, which is supposed to find the number of groups by itself, calls **all** the 2,913 pieces noise.

Why? HDBSCAN looks for dense islands with empty space between them (B5.6). But speeches pass smoothly from one subject to the next, and the mean of word vectors makes everything even more similar. There are no islands here.

With short messages that are clearly about one thing each, and with vectors that understand whole sentences (D4.1), it looks quite different. So the method has to suit the texts, and newer isn't always better."""),
    C_TIME,
    worked("u-we-applause", "The topic that rose from 1% to 33%", [
        ("What you see", f"The topic *applause, terrorists, terror* makes up {APPLAUSE[0]}% in the 1940s and {APPLAUSE[-1]}% in the 2000s."),
        ("The tempting explanation", "*After 2001, everything was about terror.* There's some truth in this. But why is *applause* in first place?"),
        ("Look at the texts", "In the newer transcripts, somebody has noted where the audience clapped: *(Applause.)* The older ones don't have this."),
        ("What has happened?", "The topic model has found a real difference between the texts. Only, it isn't about politics, but about *how people typed*."),
        ("The repair", "Remove the word, train again, and look at whether the trend is still there. And before that: read 20 texts from each decade.")],
        "A topic model finds every regularity: signatures, forms, languages, typing habits. So check before each conclusion that it isn't simply the format that has changed.",
        "Over 60 years, one topic in the speeches rises steeply. What would you write about it in a report?"),
    C_NOISE,
    pitfall("u-pitfall-noise", "The program has found 12 topics, so there are 12 topics in the texts.",
            f"It *always* finds as many as you ask for. We've mixed up all the words, so that there are no topics any more, and LDA still returned 12 lists: *one, peace, national, together, children*. They look like something, because our brain finds a story for any five words. Only the coherence gives it away: {NOISE[1]:.2f} instead of {NOISE[0]:.2f}. So always do this test with your own data: mix up the words, train, and compare."),
    callout("u-traps", "warning", "Traps at work", r"""
**Forgetting to clean.** Signatures, greetings, menus from web pages and standard sentences become topics. Look for texts that share long passages, and remove these first (D1.1).

**Topics used as facts.** *"23% of our customers complain about the delivery"* isn't what a topic share says. If you need such a number, label 200 messages by hand (D1.3), and use the topics only to find out which labels you need.

**Topic 3 today isn't topic 3 tomorrow.** The numbers are arbitrary, and after a new training, everything is in a different place. For comparisons over time, keep *one* model and only apply it to the new texts.

**Very short texts.** With ten words per message, LDA has nothing to count. Put together messages from the same person or the same day, or take the modern way.

**Too many frequent words.** If *people* and *today* are in every list, remove words that occur in more than 20% of the texts."""),
    counter("u-counter-k", "More topics aren't more insight",
            "With 200 topics, we see more details than with 10, so the analysis is more precise.",
            "With 200 topics, many lists are nearly the same, others consist of a single text, and nobody reads them all. Precision doesn't come from the number of topics, but from whether somebody can act on them. If Meena wants to know where to begin on Monday, five good piles with names that everybody understands are worth more than 200 numbered ones. Start small, and only split a topic further if somebody needs it."),
    deeper("u-deeper", "Variational inference, topics that change, and guided topics", r"""
**Two ways of calculating LDA.** Gibbs sampling draws, and in the long run, it's exact (A7.8). *Variational inference* replaces the complicated distribution with a simpler one, and adjusts this until it fits as well as possible. That's an optimization problem with a loss, similar to EM (B5.2). It's faster and can work in small batches, and scikit-learn does it this way. The same trick is behind variational autoencoders.

**How is the formula for Gibbs sampling derived?** The Dirichlet distribution is *conjugate* to drawing from a list: if you start with a Dirichlet prior and count something, the result is again a Dirichlet distribution, with the counts added to $\alpha$ (the same as with Beta and the coin in A5.9). That's why the unknown mixtures can be integrated out exactly, and only counts are left.

**NMF and LDA are related.** If you measure the error of NMF with the KL divergence (A5.11) instead of with squares, you get a model called *pLSA* (Thomas Hofmann, 1999). LDA is pLSA plus a prior, which prevents each text from getting its own strange mixture.

**Extensions:** *Dynamic topic models* let the word lists change slowly over the years. *Hierarchical Dirichlet processes* also estimate the number of topics. With *guided* models, you give a few words for each topic (*roof, leak*), and the model builds on them. This is often the most useful version at work, because people usually know half of what they're looking for.

**Language models as sorters.** Today, you can also ask a large language model to suggest topics for 200 texts, tidy up the list, and then assign all the texts. This gives better names. But all the questions of this chapter remain: does it give the same answer twice? Are the texts really about this? What was forgotten? And labels by hand are still the yardstick."""),
    case_study(r"""
**Science about science.** Topic models have sorted whole archives of journals, and shown how subjects arise and disappear over a century. Historians do the same with newspapers that nobody can read completely any more.

**Customer service.** The first question after a bad week is: *what's new?* A topic model over the messages of this week and last week shows it in an hour. Then people read 20 messages of each suspicious topic, and only after that is anybody informed.

**Cleaning training data.** Before a language model is trained on billions of pages, it helps to know what's in them. Groups of similar pages show at once: there are 4% online casinos in here, and 2% error messages. That's how whole mountains of rubbish are found.

**Research with interviews.** Social scientists often use topics as a second opinion: people sort the interviews first, and then the model does. Where the two disagree, it gets interesting.

**What it isn't good for:** decisions about single people. That somebody's messages belong 40% to topic 7 is no basis for anything."""),
    summary(["A topic is a distribution over words, and a text is a mixture of topics.", "Gibbs sampling gives each word a topic again and again: how much of it is in this text, times how typical the word is of it.", "NMF takes the table apart into two positive ones. It's fast, and its lists are often clearer.", "You choose the number of topics yourself. Check coherence and stability, and read the texts.",
             "The modern way: embed, shrink, group, name. It isn't better with every kind of text.", "A topic model always finds something, even in noise. Before you report a trend, rule out that only the format has changed."],
            [r"P(k) \propto (n_{d,k} + \alpha)\,\frac{n_{k,w} + \beta}{n_k + \beta V}", r"X \approx WH, \; W, H \ge 0", r"\text{NPMI} = \frac{\ln \frac{P(a,b)}{P(a)P(b)}}{-\ln P(a,b)}"]),
]

# ---------- Reinforce ----------
REINFORCE = ([
    trace_block("r-trace", "Do two words belong together?", TRACE, ["Four short notes.", "How many are there?", "In which share of them does chai occur?", "And milk?", "And both together?", "What would chance give?", "Here: exactly chance. With so few notes, you can't say anything yet.", "chai and roof never meet."], [(4, "both"), (5, "expected"), (6, "ratio")]),
    runnable("r-code-nmf", "NMF on five notes: only multiplying", CODE_NMF),
    runnable("r-code-work", "The way you'd do it at work: is the change real, and is it news?", CODE_WORK, ()),
    spot("Find the flaw", ["In LDA, each text is a mixture of topics.", "In Gibbs sampling, one word after the other gets a new topic.", "The word always gets the topic with the highest probability.", "In the end, the topics are read off from the counts."], 2,
         "The new topic is *drawn* with these probabilities, and the most probable one isn't simply taken. Otherwise, the first random distribution would decide far too much, and the search would get stuck in a bad solution."),
    matching("What does it do?", [("Draws a topic for each word again and again", "Gibbs sampling for LDA"), ("Takes a table apart into two positive ones", "NMF"), ("Measures whether the top words occur together", "Coherence"), ("Finds words that are typical of a group of texts", "Class TF-IDF"), ("Calls texts without a dense neighbourhood noise", "HDBSCAN")],
             "The first two find topics, the third one judges them, and the last two belong to the modern way."),
    cards([("What's a topic in LDA?", "A distribution over all the words."), ("What's the difference from clustering?", "A text may contain several topics at the same time."), ("Which two questions does Gibbs sampling multiply?", "How much of the topic is in this text? How typical is this word of the topic?"), ("Why must nothing be negative in NMF?", "Then topics can only be added, and they turn into parts that one can recognise."),
           ("What does NPMI = 0 mean?", "The two words meet exactly as often as by chance."), ("What does LDA do with mixed-up words?", "It still returns as many lists as you've asked for."), ("How do you find the right number of topics?", "There's no right one. Try several, and choose the one that's useful and stable."), ("What do you do before you report a trend?", "Read texts, and check whether only the format or the source has changed.")]),
    explain("In 3–5 sentences, explain to a friend why a topic model that returns 10 clear-looking topics doesn't prove that the texts are about 10 topics.", "The model always returns exactly as many topics as you've asked for, even if you mix up all the words. People are good at finding a story for any five words, so the lists look sensible. In addition, a part of the topics describes the style or the format, such as greetings. So you have to check whether the words really occur together, whether the same topics come up in a second run, and whether the texts are really about them. And with a mixed-up version of the texts, you can see what chance alone would look like.",
            ["The number is chosen by the user", "It also finds topics in noise", "People see sense in any list", "Check coherence, stability and the texts themselves"]),
], practices([
    ("calculator", r"(a) In a note (without the word being looked at), 4 words have topic 1, and none has topic 2. The word *tap* has topic 1 once and topic 2 six times in all the notes. Both topics have 20 words altogether, $V = 10$, $\alpha = 1$, $\beta = 0.1$. What are the probabilities? (b) What wins here, the note or the word? (c) The same with $\alpha = 0.01$. What changes, and why? (d) Two words each occur in 10 of 100 texts, always together. Calculate the NPMI.",
     r"""**(a)** Topic 1: $(4 + 1) \cdot \frac{1 + 0.1}{20 + 1} = 5 \cdot 0.0524 = 0.262$. Topic 2: $(0 + 1) \cdot \frac{6 + 0.1}{21} = 0.290$.

Together $0.552$. So $47\%$ and $53\%$.

**(b)** Nearly a draw. The note says: *I'm about topic 1.* The word says: *I belong to topic 2.* A *tap* can be a water tap in a note about repairs, or something at the bar. That's why it's decided by drawing.

**(c)** Topic 1: $4.01 \cdot 0.0524 = 0.210$. Topic 2: $0.01 \cdot 0.290 = 0.0029$. Now topic 1 wins with 98.6%. A small $\alpha$ says: *a note is about one thing.* A second topic hardly gets a chance. For short messages, this is sensible. For long reports, it isn't.

**(d)** $P(a) = P(b) = P(a, b) = 0.1$. $\ln\frac{0.1}{0.01} = \ln 10 = 2.303$. Divided by $-\ln 0.1 = 2.303$: exactly $1$. That's the highest possible value."""),
    ("search", r"A newspaper has sorted 100,000 readers' letters with a topic model. In the report, it says: *\"Topic 7 (water, prices, government, people, angry) has doubled since March. Our readers are getting angrier about the water prices.\"* Which questions do you ask? What would you check, in which order, and what would you accept as proof?",
     r"""**Questions about the topic**
1. Who gave it the name? The list only says: *water, prices, government, people, angry*. Perhaps half of it is about prices in general, and the other half about a flood.
2. How high is the coherence? And does the topic come up in five other runs, too?
3. Show me 20 letters with a high share of topic 7, drawn at random. What are they really about?

**Questions about the increase**
4. Was *one* model used for the whole time, or a new one for each month? In the second case, *topic 7* in March isn't the same as in June.
5. From what to what? From 1% to 2% is also a doubling. How many letters is that, and how large is the uncertainty?
6. Have the sources changed? Perhaps there's a new online form since March, or a campaign has sent 300 identical letters. Look for letters that are nearly the same!
7. Has the format changed? A new signature, a new greeting?

**Questions about the sentence**
8. *Our readers* aren't all the readers, but only those who write letters.
9. *Angrier* is an opinion (D1.3), and the topic model knows nothing about opinions. The word *angry* in the list isn't enough.

**What I'd accept:** two people read 200 letters from February and 200 from June, without knowing from which month they are. They mark: is it about water prices? Is the person angry? They agree well (kappa), and the share has risen by clearly more than the uncertainty. The topic model was then useful after all: it showed where it's worth looking."""),
    ("help", r"You have 800 short answers to the question *\"What should we improve?\"* from a survey in a hospital, on average 9 words long. The management wants *the five most important topics* by Friday. Which method do you choose, and how exactly do you proceed? When would you advise against a topic model?",
     r"""**To be honest: with 800 answers of 9 words each, I'd advise against a topic model as the main method.** 7,200 words are an evening's reading. LDA has hardly anything to count with such short texts, and the result would change with every run.

**My plan until Friday:**
1. *Read 150 answers,* drawn at random, and write down what each is about (1 hour). From this, form a list of about 8 categories, with one sentence of explanation for each one.
2. *A second person* labels 60 of them with this list. Calculate kappa, and make the list clearer (1 hour).
3. *Label the rest by hand.* Two people, 2 to 3 hours. Several categories per answer are allowed.
4. *Count,* with the uncertainty: if 140 of 800 mention the waiting time, that's 17.5%, give or take 1.3 points.

**What I'd use the machine for:** NMF with TF-IDF and 6 to 10 topics at the beginning, in five minutes, to check that we haven't overlooked a category. Or vectors for whole sentences, so that similar answers are next to each other on the list. Then labelling goes twice as fast.

**What I'd tell the management:** *most frequent* isn't *most important*. Perhaps only 6 people write that a handrail is missing in the shower. That has to be on the list, no matter how small the topic is. So there'd be a second list: single comments that somebody should see today.

**When would I use a topic model after all?** If there are 80,000 answers, if they come every month, and if it's about seeing what's *new*."""),
    ("help", "**An open problem. There's no recipe this time.** A radio station has transcripts of 40 years of phone-in programmes: 60,000 calls, in Kannada, English and mixtures, written down by many different people, and since 2015 by a speech recognition program. It wants to know what moved people over the decades. How do you proceed? What could look like a change in people's worries, and is really something else?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. What looks like a change, and isn't one?** I'd write this list *before* the analysis:
- From 2015 on, a machine writes. It makes different mistakes and knows other words. This alone produces new *topics*.
- Different typists: some note laughter and pauses, or translate into English while typing.
- The programme has changed: a new presenter, a new time of day, a given subject each week.
- Who calls? In 1985, a telephone was something for the better-off.
- Language: if more people speak English, a *language topic* grows.

**2. Separate the languages first.** Otherwise, the first topic is *Kannada* and the second one *English*. Either a model for each language, or vectors that understand both (D4.9), and then a check of whether the groups are really mixed.

**3. Check the break in 2015.** Let the machine also transcribe 200 *older* calls if the recordings still exist. Then there's the same call in two versions. If they end up in different topics, the comparison over this border isn't possible without a correction.

**4. One model for the whole time,** trained with equally many calls from each decade. Otherwise, the decade with the most text decides what's a topic.

**5. Short calls, clear subjects:** the modern way with vectors probably fits well. NMF as a second opinion. I'd only report topics that *both* find.

**6. People.** For each topic, somebody who knows the region and its history reads 20 calls per decade. Only after that does it get a name. And for the three most important results, 300 calls are labelled by hand.

**7. What gets lost.** The rare calls: somebody tells in 1992 what nobody else dares to say. No topic model will find this. So I'd also look for calls that fit into *no* topic, and listen to them.

**8. The callers.** They spoke on the radio, but not for a database. Remove names and places before the results are published, and ask the station what was promised to people.

If you wrote the list in point 1 before doing anything else, you've understood the most important part of this chapter."""),
]))

# ---------- Practice ----------
assert near(5 * 1.1 / 21, 0.262, 0.0005) and near(6.1 / 21, 0.290, 0.0006) and near(4.01 * 1.1 / 21, 0.210, 0.0005) and near(0.210 / 0.2129, 0.986, 0.001)
assert near(0.6 * 0.2 + 0.4 * 0.05, 0.14, 1e-9) and near(0.12 / 0.14, 0.857, 0.0005) and near(math.log(4) / -math.log(0.04), 0.43, 0.005)
q1, q2 = 4 * 3 / 10, 2 * 1 / 10
assert near(q1, 1.2, 1e-9) and near(q1 / (q1 + q2), 0.857, 0.0005) and near((3 * 2 + 1 * 1) / 10, 0.7, 1e-9)
PRACTICE = (maths([
    (r"A text has the mixture 60% topic A and 40% topic B. The word *tax* has the probability $0.2$ in A and $0.05$ in B. How probable is *tax* in this text?", "0.14", 0.0005, "Add up over both topics: share of the topic times probability of the word in it."),
    (r"In the same text, there's the word *tax*. With what probability does it come from topic A? (2 decimals)", "0.86", 0.005, "Bayes: the part from A, divided by the total probability."),
    (r"Gibbs sampling: a text has 3 words of topic 1 (without the current word), and $\alpha = 1$. In topic 1, the word occurs 2 times, $\beta = 1$, the topic has 5 words altogether, and $V = 5$. What's the value (not normalised) for topic 1?", "1.2", 0.001, r"$(n_{d,k} + \alpha) \cdot \frac{n_{k,w} + \beta}{n_k + \beta V}$"),
    (r"For topic 2, the value is $0.2$. With what probability is topic 1 drawn? (2 decimals)", "0.86", 0.005, "Divide the value by the sum of the two."),
    (r"Two words occur in 10% of the texts each, and together in 4%. What's their NPMI? (2 decimals)", "0.43", 0.005, r"First the ratio to chance, then its logarithm, and then divide by $-\ln P(a, b)$."),
    (r"1,000 texts, 5,000 words, 20 topics. How many numbers does NMF learn altogether, in $W$ and $H$?", "120000", 0.5, "$W$ has one row per text, $H$ one column per word, and the number of topics is the other side of both."),
    (r"A topic has the word weights $(3, 1)$, and a text has the counts $(2, 1)$. With a single topic, what's the best weight for this text?", "0.7", 0.001, r"$\frac{\mathbf t \cdot \mathbf x}{\mathbf t \cdot \mathbf t}$"),
    (r"How many pairs are compared for the coherence of a topic with 10 top words?", "45", 0.001, "Each pair counts once."),
    (r"Two runs find the top words *tax, budget, money, cut, jobs* and *tax, money, debt, jobs, work*. What share of the words do they have in common?", "0.6", 0.001, "Count the words that are in both lists, and divide by the length of a list."),
]), coding([
    ("Write `word_chance(word, mixture, topics)`: `mixture` is a dictionary `{topic: share}`, and `topics` a dictionary `{topic: {word: probability}}`. Return a pair: the probability of the word in this text, and the topic it most probably comes from. Round the probability to 4 decimals. If the word occurs in no topic, return `(0.0, None)`.",
     "def word_chance(word, mixture, topics):\n    # TODO\n    pass\n\nT = {'drinks': {'milk': 0.3, 'chai': 0.5}, 'repairs': {'milk': 0.1, 'roof': 0.6}}\nprint(word_chance('milk', {'drinks': 0.7, 'repairs': 0.3}, T))",
     "def word_chance(word, mixture, topics):\n    parts = {t: s * topics[t].get(word, 0) for t, s in mixture.items()}\n    total = sum(parts.values())\n    return (round(total, 4), max(parts, key=parts.get)) if total > 0 else (0.0, None)\n\nT = {'drinks': {'milk': 0.3, 'chai': 0.5}, 'repairs': {'milk': 0.1, 'roof': 0.6}}\nprint(word_chance('milk', {'drinks': 0.7, 'repairs': 0.3}, T))",
     "_T = {'drinks': {'milk': 0.3, 'chai': 0.5}, 'repairs': {'milk': 0.1, 'roof': 0.6}}\n_r = word_chance('milk', {'drinks': 0.7, 'repairs': 0.3}, _T)\nassert _r is not None, 'nothing is returned yet'\nassert tuple(_r) == (0.24, 'drinks')\nassert tuple(word_chance('milk', {'drinks': 0.1, 'repairs': 0.9}, _T)) == (0.12, 'repairs'), 'the mixture of the text decides, too'\nassert tuple(word_chance('chai', {'drinks': 0.2, 'repairs': 0.8}, _T)) == (0.1, 'drinks')\nassert tuple(word_chance('exam', {'drinks': 0.5, 'repairs': 0.5}, _T)) == (0.0, None)",
     ["For each topic: share of the topic times probability of the word.", "`.get(word, 0)` returns 0 if the word is missing."]),
    ("Write `stability(A, B)`: `A` and `B` are lists of topics from two runs, and each topic is a list of top words. The topics are in a different order. Match them one to one so that as many words as possible agree, and return the mean share of common words, rounded to 3 decimals. Both runs have the same number of topics (at most 7), and all the lists have the same length.",
     "def stability(A, B):\n    # TODO\n    pass\n\nprint(stability([['tax', 'money'], ['war', 'peace']], [['peace', 'war'], ['tax', 'jobs']]))",
     "from itertools import permutations\n\ndef stability(A, B):\n    share = lambda a, b: len(set(a) & set(b)) / len(a)\n    best = max(sum(share(a, B[j]) for a, j in zip(A, order)) for order in permutations(range(len(B))))\n    return round(best / len(A), 3)\n\nprint(stability([['tax', 'money'], ['war', 'peace']], [['peace', 'war'], ['tax', 'jobs']]))",
     "assert stability([['a']], [['a']]) is not None, 'nothing is returned yet'\nassert stability([['tax', 'money'], ['war', 'peace']], [['peace', 'war'], ['tax', 'jobs']]) == 0.75, 'the order of the topics and of the words must not matter'\nassert stability([['a', 'b']], [['c', 'd']]) == 0\n_A = [['a', 'b', 'c'], ['a', 'b', 'x']]\n_B = [['a', 'b', 'x'], ['c', 'a', 'q']]\nassert stability(_A, _B) == 0.833, 'try out all the matchings, and use each topic only once: here 2 + 3 common words of 6 are possible'\nassert stability([['a', 'b'], ['a', 'b']], [['a', 'b'], ['c', 'd']]) == 0.5, 'each topic may only be used once'",
     ["`itertools.permutations(range(n))` gives all the possible orders.", "For each order, add up the shares, and take the best one."]),
    ("Write `intruder(words, docs)`: one of the words doesn't belong to the others. For each word, count in how many documents (sets of words) it occurs together with each of the others, and add this up. Return the word with the lowest sum, divided by the number of documents in which it occurs. (A word that occurs nowhere is the intruder.)",
     "def intruder(words, docs):\n    # TODO\n    pass\n\nD = [{'chai', 'milk', 'sugar'}, {'chai', 'milk'}, {'roof', 'leak'}, {'milk', 'sugar'}]\nprint(intruder(['chai', 'milk', 'roof', 'sugar'], D))",
     "def intruder(words, docs):\n    def company(w):\n        mine = [d for d in docs if w in d]\n        if not mine:\n            return -1\n        return sum(v in d for d in mine for v in words if v != w) / len(mine)\n    return min(words, key=company)\n\nD = [{'chai', 'milk', 'sugar'}, {'chai', 'milk'}, {'roof', 'leak'}, {'milk', 'sugar'}]\nprint(intruder(['chai', 'milk', 'roof', 'sugar'], D))",
     "_D = [{'chai', 'milk', 'sugar'}, {'chai', 'milk'}, {'roof', 'leak'}, {'milk', 'sugar'}]\nassert intruder(['chai', 'milk', 'roof', 'sugar'], _D) is not None, 'nothing is returned yet'\nassert intruder(['chai', 'milk', 'roof', 'sugar'], _D) == 'roof'\nassert intruder(['chai', 'milk', 'exam'], _D) == 'exam', 'a word that occurs nowhere'\n_E = [{'a', 'b'}, {'a', 'b'}, {'a', 'c'}] + [{'c'}] * 7 + [{'c', 'b'}] * 2\nassert intruder(['a', 'b', 'c'], _E) == 'c', 'c meets the others 3 times, but it occurs in 10 documents: divide by this number'",
     ["First collect the documents in which the word occurs.", "`min(words, key=...)` returns the word with the smallest value."]),
    output_question("**In the notebook: Practice 1, *What's typical of a decade?*** Write `typical` there (the button *Open in Colab* is in the Understand stage, the problem is under *Part 2*). When the tests pass, the check prints an output. Paste it here.", P1, "Practice 1", ["`counts.sum(axis=1, keepdims=True)` is the number of words per group.", "The second factor only depends on the word, and not on the group."]),
    output_question("**In the notebook: Practice 2, *Look for artefacts*.** Find the words that suddenly appear in the speeches. Paste the output here. Which of them is about politics, and which one isn't?", P2, "Practice 2", ["`(X > 0)[years >= first_year].sum(axis=0)` counts the later pieces for each word.", "Sort by `(-share, word)`: then the alphabet decides in a tie."]),
]), concepts([
    ("You train LDA twice on the same texts, with a different random start. Half of the top words are different. What do you do?", ["Take the run with the nicer lists", "Train several times, and only report topics that come up again and again", "Increase the number of topics until the lists are the same", "Nothing, the differences are a mistake in the program"], 1, "Choosing the nicer one means choosing what you wanted to see. Stability is a test, and not a nuisance."),
    ("In a topic model of emails, the clearest topic is *unsubscribe, click, here, privacy, newsletter*. What does this tell you?", ["Customers are interested in privacy", "The model needs more topics", "The texts weren't cleaned: these are standard sentences at the end of newsletters", "The coherence was calculated wrongly"], 2, "Such words have an excellent coherence, because they always occur together. But they're about the format."),
    ("For which task is a topic model the right tool?", ["Counting exactly how many customers complain about prices", "Deciding whether a single message is urgent", "Judging whether somebody suits a job", "Getting a first overview of what 50,000 unread messages are about"], 3, "It shows where it's worth looking. For exact numbers and single decisions, you need labels."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which statements about LDA are true? Select all.", [0, 1, 3], "The number of topics is given by you, and the order of the words is ignored.", {"options": ["A text can contain several topics", "A topic is a distribution over words", "It finds the right number of topics by itself", "The same word may belong to several topics", "It takes the order of the words into account"]}),
    ("numerical", "Numerical", r"Two words occur in 20% of the texts each, and together in 4%. What's their NPMI?", "0", r"$0.2 \cdot 0.2 = 0.04$: exactly chance.", {"tolerance": 0.001}),
    ("true-false", "Theory", "If all the words of a collection of texts are mixed up at random, LDA with 10 topics reports that there are no topics.", 1, "False. It returns 10 lists all the same. Only the coherence shows that there's nothing behind them.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", r"Gibbs sampling: the values (not normalised) for three topics are $0.3$, $0.1$ and $0.1$. With what probability is the first topic drawn?", "0.6", r"$\frac{0.3}{0.5}$", {"tolerance": 0.001}),
    ("mcq", "Practical", "For which texts is clustering with sentence vectors usually better than LDA?", 2, "Short texts share hardly any words, but their vectors can still be close together.", {"options": ["Long reports with several subjects each", "Texts for which you need the exact shares of several topics", "Short messages that are about one thing each", "Tables with numbers"]}),
    ("numerical", "Numerical", "NMF takes a table with 200 texts and 1,000 words apart, with 5 topics. How many numbers does the matrix $H$ (topics × words) have?", "5000", r"$5 \cdot 1{,}000$", {"tolerance": 0.001}),
    ("debugging", "Coding", "This Gibbs sampler gets stuck after the first round, and the topics are bad. What's the mistake?", 1, "It always takes the most probable topic. That's greedy, and no longer sampling.", {"code": "p = (N[d] + a) * (M[:, w] + b) / (M.sum(axis=1) + b * V)\ntopic[d][i] = int(np.argmax(p))", "options": ["`p` has to be divided by its sum first", "The topic has to be drawn with the probabilities `p`, and not chosen with `argmax`", "`a` and `b` have to be swapped", "`V` has to be the number of texts"]}),
    ("interpretation", "Practical", "In a model of 60 years of speeches, a topic with the top word *applause* rises from 1% to 33%. What's the most probable reason?", 3, "The reaction of the audience was only written down in the newer transcripts.", {"options": ["The speeches got better", "People clapped more often", "The number of topics was too large", "The way of writing down the speeches has changed"]}),
    ("ordering", "Practical", "Bring the steps of the modern way into the right order.", [2, 0, 3, 1], "Embed, shrink, group, name.", {"items": ["Reduce the number of dimensions", "Look for words that are typical of each group", "Calculate a vector for each text", "Group the texts"]}),
    ("interview", "Practical", "An interviewer asks: *\"We have 200,000 support tickets without labels. How would you find out what they're about, and how would you know that your result is right?\"* Write your answer, then tick the points you covered.",
     ["Read a random sample first, and clean out signatures, templates and duplicates", "Choose a method to fit the texts: LDA or NMF for long ones, sentence vectors plus clustering for short ones", "Try several numbers of topics; judge by coherence, stability across seeds, and usefulness", "Validate by people: read samples from each topic, intruder test, name the topics together with experts", "Compare with a shuffled baseline to see what chance looks like", "For exact shares, label a sample by hand; check trends for changes in format or source"], "End with the question of what will be done with the result. It decides how finely the topics have to be cut.", {}),
])

STARTER = '''import math

import numpy as np


def chances(doc_row, word_col, totals, a, b, V):
    # doc_row: how many words of this text have each topic. word_col: how often this word has each topic (in all the texts).
    # totals: how many words each topic has altogether. All three without the current word.
    # TODO: (doc_row + a) * (word_col + b) / (totals + b * V), divided by its sum
    pass


def lda(docs, K, rounds, a, b, rng):
    # docs: a list of lists of words. TODO:
    # 1. vocab: all the words, sorted. Give each word a random topic (rng.integers(K)), and fill two tables of counts:
    #    N (texts x topics) and M (topics x words)
    # 2. In each round, for each word of each text: take it out of both tables, calculate the chances,
    #    draw a new topic (rng.choice(K, p=...)), and put it back in
    # Return (vocab, N, M)
    pass


def top(vocab, row, n):
    # TODO: the n words with the largest values in the row, the largest one first
    pass


def npmi(a, b, docs):
    # TODO: ln(P(a, b) / (P(a) P(b))) / -ln P(a, b), where P is the share of texts that contain the words.
    # If the two never meet: -1.0. If both occur in every text: 1.0
    pass


def coherence(words, docs):
    # TODO: the mean NPMI over all the pairs of words
    pass


def nmf(X, K, rounds, rng):
    # TODO: W = rng.random((texts, K)) + 0.1, H = rng.random((K, words)) + 0.1.  In each round:
    #   H = H * (W^T X) / (W^T W H + 1e-12),   and then   W = W * (X H^T) / (W H H^T + 1e-12)
    #   and note the sum of the squared errors of X - W H
    # Return (W, H, list of the errors)
    pass


# ---- the demo ----
# Notes from the chest, written by the story of LDA. So we know the true topics
TRUE = {"drinks": ["chai", "milk", "ginger", "sugar", "cup", "hot"], "repairs": ["roof", "leak", "nail", "ladder", "hammer", "rain"], "school": ["exam", "teacher", "book", "homework", "lesson", "pencil"]}


def notes(rng, n=60, length=20):
    docs = []
    for _ in range(n):
        mixture = rng.dirichlet([0.3] * 3)
        docs.append([str(rng.choice(TRUE[list(TRUE)[k]])) for k in rng.choice(3, size=length, p=mixture)])
    return docs


rng = np.random.default_rng(0)
docs = notes(rng)
words = [w for d in docs for w in d]
mixed = [[words[i] for i in row] for row in rng.permutation(len(words)).reshape(len(docs), -1)]      # the same words, without any topics
if chances(np.ones(2), np.ones(2), np.ones(2), 1, 1, 1) is not None and lda([["a"]], 1, 1, 1, 1, rng) is not None and top(["a"], [1], 1) is not None:
    for name, D in (("real notes", docs), ("mixed up", mixed)):
        vocab, N, M = lda(D, 3, 30, 0.3, 0.1, np.random.default_rng(1))
        print(name)
        for row in M:
            best = top(vocab, row, 6)
            value = coherence(best, D)
            print("  ", " ".join(f"{w:<9}" for w in best), "" if value is None else f"coherence {value:5.2f}")
if nmf(np.ones((2, 2)), 1, 1, rng) is not None and top(["a"], [1], 1) is not None:
    vocab = sorted(set(words))
    X = np.array([[d.count(w) for w in vocab] for d in docs], float)
    W, H, errors = nmf(X, 3, 200, np.random.default_rng(1))
    print(f"NMF, error {errors[0]:.0f} -> {errors[-1]:.0f}")
    for row in H:
        print("  ", " ".join(f"{w:<9}" for w in top(vocab, row, 6)))
'''
M1 = r"""import numpy as np
_r = chances(np.array([2.0, 1.0]), np.array([3.0, 0.0]), np.array([9.0, 8.0]), 0.5, 0.5, 4)
assert _r is not None, 'chances returns nothing yet'
assert np.allclose(_r, [0.913838, 0.086162], atol=1e-5), 'this is the worked example: 91% and 9%'
_g = np.random.default_rng(0)
_docs = [['a', 'b', 'a', 'b', 'a'], ['x', 'y', 'x', 'y']] * 12 + [['a', 'x']]
_r = lda(_docs, 2, 20, 0.1, 0.1, _g)
assert _r is not None, 'lda returns nothing yet'
_v, _N, _M = _r
assert list(_v) == ['a', 'b', 'x', 'y'] and np.shape(_N) == (25, 2) and np.shape(_M) == (2, 4)
assert np.allclose(np.sum(_N, axis=1), [len(d) for d in _docs]), 'each word has exactly one topic. Do you take it out before, and put it back in afterwards?'
assert np.allclose(np.sum(_M, axis=0), [37, 24, 25, 24]), 'the table of words has to contain each word once'
assert np.min(_M) >= 0 and np.allclose(np.sum(_M, axis=1), np.sum(_N, axis=0)), 'the two tables do not fit together'
_best = max(_M[0][0] + _M[0][1] + _M[1][2] + _M[1][3], _M[1][0] + _M[1][1] + _M[0][2] + _M[0][3]) / 110
assert _best > 0.9, f'a and b belong to one topic, x and y to the other. Only {_best:.0%} of the words are in the right place'"""
M2 = r"""import math as _math, numpy as np
assert top(['a', 'b', 'c'], np.array([1, 5, 3]), 2) is not None, 'top returns nothing yet'
assert list(top(['a', 'b', 'c'], np.array([1, 5, 3]), 2)) == ['b', 'c']
_d = [['chai', 'milk', 'chai']] * 10 + [['chai']] * 10 + [['milk']] * 15 + [['roof']] * 65
assert npmi('chai', 'milk', _d) is not None, 'npmi returns nothing yet'
assert abs(npmi('chai', 'milk', _d) - _math.log(2) / _math.log(10)) < 1e-9, 'this is the worked example: 0.30. Count texts, and not occurrences'
assert npmi('chai', 'roof', _d) == -1, 'they never meet'
assert abs(npmi('x', 'y', [['x', 'y'], ['z'], ['x', 'y'], ['z']]) - 1) < 1e-9, 'always together: 1'
assert npmi('x', 'y', [['x', 'y']] * 3) == 1, 'in every text: -ln 1 = 0, so do not divide by it'
assert coherence(['chai', 'milk'], _d) is not None, 'coherence returns nothing yet'
assert abs(coherence(['chai', 'milk', 'roof'], _d) - (_math.log(2) / _math.log(10) - 2) / 3) < 1e-9, 'the mean over the three pairs'"""
M3 = r"""import numpy as np
_g = np.random.default_rng(1)
_A, _B = _g.random((12, 2)), _g.random((2, 7))
_X = _A @ _B
_keep = _X.copy()
_r = nmf(_X, 2, 400, np.random.default_rng(0))
assert _r is not None, 'nmf returns nothing yet'
_W, _H, _E = _r
assert np.shape(_W) == (12, 2) and np.shape(_H) == (2, 7) and len(_E) == 400
assert np.min(_W) >= 0 and np.min(_H) >= 0, 'nothing may become negative'
assert all(b <= a + 1e-9 for a, b in zip(_E, _E[1:])), 'the error must never rise. Do you use the NEW H for the step of W?'
assert abs(_E[-1] - ((_X - _W @ _H) ** 2).sum()) < 1e-9, 'note the error at the end of each round'
assert _E[-1] < 0.01, f'this table really consists of 2 topics, so the error should nearly disappear, but it is {_E[-1]:.3f}'
assert np.array_equal(_X, _keep), 'X itself must not change'
_Z = np.array([[3.0, 0, 0], [0, 2.0, 4.0]])
_W, _H, _E = nmf(_Z, 2, 300, np.random.default_rng(3))
assert np.isfinite(_W).all() and np.isfinite(_H).all() and _E[-1] < 0.05, 'zeros in the table must not cause any trouble'"""

write_chapter(MODULE, "tw-topics", SLUG, "Topic Models", [
    ("topic", "A distribution over words: which words like to occur together. Its name is given by people."),
    ("latent Dirichlet allocation", "LDA: each text is a mixture of topics, and each word is drawn from one of them.", r"P(w) = \sum_k \theta_k \phi_{k,w}"),
    ("collapsed Gibbs sampling", "One word after the other gets a new topic, drawn according to the counts of all the other words.", r"(n_{d,k} + \alpha)\frac{n_{k,w} + \beta}{n_k + \beta V}"),
    ("non-negative matrix factorization", "NMF: takes a table apart into two smaller ones without negative numbers.", r"X \approx WH"),
    ("topic coherence", "How often the top words of a topic really occur in the same texts, compared with chance."),
    ("NPMI", "Normalised pointwise mutual information: −1 means never together, 0 means chance, 1 means always together.", r"\frac{\ln \frac{P(a,b)}{P(a)P(b)}}{-\ln P(a,b)}"),
    ("class TF-IDF", "TF-IDF for groups of texts: finds words that are typical of a group."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, r"""
**Sort the chest in the back room.** You'll build two topic models from scratch, and a measure that tells you whether you may believe them.

1. `chances` and `lda`: word by word, with Gibbs sampling.
2. `top`, `npmi` and `coherence`: do the words really belong together?
3. `nmf`: the same aim, only with multiplying.

The notes were written by the story of LDA itself, with three topics that we know. In addition, there's a second collection with exactly the same words, but all mixed up. Read the output: does LDA find the three true topics? What does it return for the mixture, and what gives it away? And then change the 3 in the line with `lda(D, 3, ...)` to 5. What happens to the topics if you ask for more than there are?""", STARTER, [
    ("Word by word", "LDA with Gibbs sampling.", M1), ("May you believe it?", "NPMI and coherence.", M2), ("Only multiplying", "NMF, without negative numbers.", M3)]))
