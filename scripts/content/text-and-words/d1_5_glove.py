"""
Generates D1.5 "GloVe, fastText and Bias" and its notebook notebooks/d1-5-glove-fasttext-and-bias.ipynb (in our own words).

Run from the repo root (needs gensim, scikit-learn, and the internet once: 69 MB of GloVe vectors; takes about three minutes):
    python3 scripts/content/text-and-words/d1_5_glove.py
Check with scripts/content/verify_chapter.py (this needs none of these).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from chapter_kit import *  # noqa: E402,F403
from notebook_kit import Notebook, output_question  # noqa: E402
import lab  # noqa: E402
import numpy as np  # noqa: E402

MODULE, SLUG = "text-and-words", "05-glove-fasttext-and-bias"
REF = {}
exec(open(os.path.join(HERE, "solutions", SLUG + ".apply.py"), encoding="utf-8").read(), REF)
LINK = "[Open the notebook in Colab](https://colab.research.google.com/github/yellowgram1543/VEXT/blob/master/notebooks/d1-5-glove-fasttext-and-bias.ipynb)"

# ---------- the notebook ----------
nb = Notebook("d1-5-glove-fasttext-and-bias", "D1.5 GloVe, fastText and Bias", r"""
This notebook belongs to the VEXT chapter *GloVe, fastText and Bias*. It has two parts:

1. **Lesson cells:** the programs from the page, with real word vectors. Guess first, then run.
2. **Practice:** two problems with tests.

The vectors are GloVe vectors by Pennington, Socher and Manning (Stanford), trained on Wikipedia and news, 6 billion words, public domain (PDDL). The reviews are the Sentence Polarity Dataset by Bo Pang and Lillian Lee (CC BY 4.0).

Run the first cell below before anything else. It downloads 69 MB, which takes less than a minute. Your changes are only kept if you choose *File → Save a copy in Drive*.
""", """import gzip
import hashlib
import io
import re
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np


def download(url, name, sha256=None):
    path = Path(tempfile.gettempdir()) / name
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    assert sha256 is None or hashlib.sha256(path.read_bytes()).hexdigest() == sha256, 'The file is damaged. Delete it, and run the cell again'
    return path


def glove(n=60000):
    # the n most frequent words, and a table with 50 numbers for each of them
    path = download('https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-50/glove-wiki-gigaword-50.gz',
                    'glove-50.gz', '5c55f98957aa9fed8d2ac5fb1dcff57af3b23c5a3ee7af3f7945f8d49198eb24')
    words, rows = [], []
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        next(f)
        for _ in range(n):
            w, *numbers = f.readline().rstrip().split(' ')
            words.append(w)
            rows.append(np.array(numbers, np.float64))
    return words, np.array(rows)


def reviews():
    # 10,662 sentences from film reviews, 1 = positive
    path = download('https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/sentence_polarity.zip', 'polarity.zip')
    read = lambda s: zipfile.ZipFile(path).read(f'sentence_polarity/rt-polarity.{s}').decode('utf-8').strip().split('\\n')
    pos, neg = read('pos'), read('neg')
    return pos + neg, np.array([1] * len(pos) + [0] * len(neg))


WORDS, V = glove()
index = {w: i for i, w in enumerate(WORDS)}
U = V / np.linalg.norm(V, axis=1, keepdims=True)              # length 1: the dot product is the cosine


def near(target, n=6, without=()):
    order = np.argsort(-(U @ target), kind='stable')
    return [WORDS[i] for i in order[:n + len(without) + 1] if WORDS[i] not in without][:n]""")
nb.text("## Part 1: The lesson")

C_NEAR = nb.code("u-nb-near", "Real vectors, and their neighbours", """print('table:', V.shape)
for w in ('tea', 'cardamom', 'happy', 'bank', 'apple', 'chai'):
    print(f'{w:<9}->', ', '.join(near(U[index[w]], 5, (w,))))
print('samosa' in index, 'kahwa' in index)""", "These vectors have read 6 billion words, mostly news and Wikipedia. Which neighbours do you expect for *apple* and for *chai*?")

C_ANALOGY = nb.code("u-nb-analogy", "Is there a queen this time?", """def analogy(a, b, c, forbid=True):
    return near(U[index[b]] - U[index[a]] + U[index[c]], 3, (a, b, c) if forbid else ())

for a, b, c in (('man', 'woman', 'king'), ('india', 'delhi', 'japan'), ('good', 'better', 'bad'), ('man', 'woman', 'doctor')):
    print(f'{a} : {b} = {c} : ?', analogy(a, b, c), '  with everything allowed:', analogy(a, b, c, False)[:2])""", "In D1.4, *king − man + woman* failed with 18 old books. And what will come out for *doctor*?")

C_GENDER = nb.code("u-nb-gender", "A direction for he and she", """pairs = [('he', 'she'), ('his', 'her'), ('man', 'woman'), ('himself', 'herself'), ('father', 'mother'), ('son', 'daughter'), ('brother', 'sister'), ('boy', 'girl'), ('male', 'female')]
D = np.array([U[index[a]] - U[index[b]] for a, b in pairs])
_, s, Vt = np.linalg.svd(D, full_matrices=False)
g = Vt[0] * np.sign(Vt[0] @ D[0])                             # the direction that all the pairs have in common
print('share of the first direction:', (s ** 2 / (s ** 2).sum())[:3].round(2))
jobs = 'receptionist nurse nanny dancer librarian teacher doctor pilot mechanic programmer lawyer engineer secretary captain'.split()
for j in sorted(jobs, key=lambda j: U[index[j]] @ g):
    v = U[index[j]] @ g
    print(f'{j:<13} {v:+.2f} ', '#' * round(abs(v) * 50))""", "No job is male or female by itself. Where will *nurse* and *engineer* stand? And *secretary*? (Plus means: on the side of *he*.)")

C_WEAT = nb.code("u-nb-weat", "A test with two groups of words", """def side(w, A, B):
    return (U[[index[a] for a in A]] @ U[index[w]]).mean() - (U[[index[b] for b in B]] @ U[index[w]]).mean()

def weat(X, Y, A, B, tries=20000):
    s = np.array([side(w, A, B) for w in X + Y])
    gap = lambda s: s[:len(X)].mean() - s[len(X):].mean()
    rng = np.random.default_rng(0)
    p = np.mean([gap(rng.permutation(s)) >= gap(s) - 1e-12 for _ in range(tries)])
    return gap(s) / s.std(ddof=1), p

flowers, insects = 'rose tulip lily daisy orchid violet poppy'.split(), 'ant spider flea moth wasp mosquito cockroach'.split()
nice, nasty = 'love peace joy happy pleasure friend wonderful laughter'.split(), 'hatred war agony horrible terrible evil failure nasty'.split()
he, she = 'he him his man boy son brother father'.split(), 'she her hers woman girl daughter sister mother'.split()
career, family = 'career office salary business professional management executive corporation'.split(), 'home parents children family cousins marriage wedding relatives'.split()
science, art = 'science physics chemistry technology engineering mathematics astronomy experiment'.split(), 'poetry art dance literature novel drama sculpture painting'.split()
for name, groups in (('flowers / insects, nice / nasty', (flowers, insects, nice, nasty)), ('he / she, career / family', (he, she, career, family)), ('he / she, science / art', (he, she, science, art))):
    d, p = weat(*groups)
    print(f'{name:<33} effect {d:.1f}   {"p below 0.05" if p < 0.05 else "could be chance"}')""", "The first line is a harmless check: do flowers stand closer to nice words than insects do? The other two lines ask the same about *he* and *she*.")

C_REMOVE = nb.code("u-nb-remove", "Remove the direction. Is it gone?", """from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC

D = np.array([U[index[a]] - U[index[b]] for a, b in (('he', 'she'), ('his', 'her'), ('man', 'woman'), ('father', 'mother'), ('boy', 'girl'), ('male', 'female'))])
g = np.linalg.svd(D, full_matrices=False)[2][0]
clean = U - np.outer(U @ g, g)                                # every word loses its part along g
clean /= np.linalg.norm(clean, axis=1, keepdims=True)

lean = np.abs(U[:20000] @ g)
order = np.argsort(U[:20000] @ g, kind='stable')
both = np.r_[order[:500], order[-500:]]                       # the 500 words that leaned most to each side, BEFORE
side = np.r_[np.zeros(500), np.ones(500)]
for name, X in (('before', U), ('after ', clean)):
    right = cross_val_score(SVC(), X[both], side, cv=5).mean()
    print(f'{name}: largest part along the direction {np.abs(X[both] @ g).max():.2f}   a classifier finds the old side for {right:.0%} of the words')""", "After the removal, each word is exactly at 0 along this direction. Can a classifier still find out on which side a word used to stand? 50% would be guessing.")

C_TASK = nb.code("u-nb-task", "A real task: who needs fewer examples?", """from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

texts, y = reviews()
split = lambda t: re.findall(r'\\w+', t)
mean_vector = lambda t: np.mean([V[index[w]] for w in split(t) if w in index] or [np.zeros(50)], axis=0)
X = np.array([mean_vector(t) for t in texts])
order = np.random.default_rng(0).permutation(len(texts))
pool, test = order[:8000], order[8000:]
pick = lambda idx: [texts[i] for i in idx]
print('examples   TF-IDF   mean of GloVe vectors')
for n in (50, 200, 1000, 8000):
    a, b = [], []
    for seed in range(10 if n < 8000 else 1):
        train = np.random.default_rng(seed).permutation(pool)[:n]
        a.append(make_pipeline(TfidfVectorizer(sublinear_tf=True), LogisticRegression(C=3, max_iter=2000)).fit(pick(train), y[train]).score(pick(test), y[test]))
        b.append(LogisticRegression(max_iter=2000).fit(X[train], y[train]).score(X[test], y[test]))
    print(f'{n:>8} {np.mean(a):>8.0%} {np.mean(b):>12.0%}')""", "Film reviews again, positive or negative. Once with TF-IDF, which starts from zero, and once with the mean of ready-made vectors. Who wins with 50 examples, and who with 8,000?")

nb.text("## Part 2: Practice\n\nWrite your solution, run the cell, and then run the check cell under it. When the tests pass, it prints an output. Paste it on the page, in the *Practice* stage.")
P1 = nb.problem("Practice 1: The word that doesn't belong", """
Write `odd_one_out(words)`: four words are given, and one of them doesn't fit. Calculate the mean of the vectors of all the words (use `U`, so with length 1), and return the word with the **lowest cosine** to this mean.

Ignore words that aren't in `index`. Then look at the output: one of the answers shows you which *meaning* of a word these vectors know.
""", """def odd_one_out(words):
    # TODO
    pass""", """def odd_one_out(words):
    known = [w for w in words if w in index]
    X = U[[index[w] for w in known]]
    mean = X.mean(axis=0)
    return known[int(np.argmin(X @ mean))]""", """def check():
    assert odd_one_out(['monday', 'friday', 'sunday', 'cup']) is not None, 'nothing is returned yet'
    assert odd_one_out(['monday', 'friday', 'sunday', 'cup']) == 'cup'
    assert odd_one_out(['cinnamon', 'kahwa', 'pepper', 'bicycle', 'cumin']) == 'bicycle', 'kahwa is not in the table. Leave it out'
    assert odd_one_out(['bicycle', 'cumin', 'pepper', 'cinnamon']) == 'bicycle', 'the order must not matter'
    lines = []
    for group in ('tea coffee milk chai', 'apple banana mango microsoft', 'apple google microsoft banana', 'delhi mumbai kolkata paris', 'run walk jump blue', 'nurse doctor surgeon engineer'):
        lines.append(f"{group}: {odd_one_out(group.split())}")
    return chr(10).join(lines)""")
P2 = nb.problem("Practice 2: Is the vector good for anything?", """
A search for *cheap phone* should also find *affordable smartphone*, although no word is the same. Write two functions:

1. `sentence(text)`: small letters, split with `re.findall(r'\\w+', ...)`, and the mean of the vectors from `U` of all the known words, brought back to length 1. If no word is known, return 50 zeros.
2. `search(question, texts)`: the texts, sorted by the cosine to the question, the best one first.
""", """def sentence(text):
    # TODO
    pass


def search(question, texts):
    # TODO
    pass""", """def sentence(text):
    known = [U[index[w]] for w in re.findall(r'\\w+', text.lower()) if w in index]
    if not known:
        return np.zeros(50)
    mean = np.mean(known, axis=0)
    return mean / np.linalg.norm(mean)


def search(question, texts):
    q = sentence(question)
    return sorted(texts, key=lambda t: -(sentence(t) @ q))""", """def check():
    assert sentence('tea') is not None, 'sentence returns nothing yet'
    assert np.allclose(sentence('Tea'), U[index['tea']]), 'capital letters must not matter'
    assert np.allclose(sentence('kahwa, xyzzyq!'), 0) and sentence('kahwa').shape == (50,), 'no known word: 50 zeros'
    assert abs(np.linalg.norm(sentence('hot tea please')) - 1) < 1e-9, 'bring the mean back to length 1'
    offers = ['affordable smartphone', 'fresh vegetables every morning', 'guitar lessons for children', 'repair of old bicycles', 'quiet room near the university']
    assert search('cheap phone', offers) is not None, 'search returns nothing yet'
    assert sorted(search('cheap phone', offers)) == sorted(offers), 'all the texts, in a new order'
    lines = []
    for q in ('cheap phone', 'where can I buy tomatoes', 'my bike is broken', 'somewhere to live for a student', 'my son wants to learn an instrument'):
        lines.append(f'{q}: {search(q, offers)[0]}')
    return chr(10).join(lines)""")
nb.text("## Finished?\n\nPaste the outputs on the page. The Apply stage of this chapter runs on the page itself. If you like, go on here: choose two groups of words that interest you, and look at them with `weat`. Write down *before* you run it what you expect.")
nb.save()

# ---------- by hand ----------
f = lambda x: float(REF["weight"](x))
assert [round(f(x), 2) for x in (1, 10, 100, 5000)] == [0.03, 0.18, 1.0, 1.0] and near(f(20), 0.299, 0.0005)
w0, c0 = np.array([1.0, 2.0]), np.array([1.0, 0.5])
err = w0 @ c0 + 0.3 + 0.2 - math.log(20)
assert near(w0 @ c0, 2, 1e-12) and near(math.log(20), 3.0, 0.005) and near(err, -0.5, 0.005) and near(f(20) * err ** 2, 0.073, 0.0008)
w1 = w0 - 0.5 * 2 * f(20) * err * c0
assert np.allclose(w1, [1.148, 2.074], atol=0.001) and near(w1 @ c0, 2.185, 0.001)
assert REF["pieces"]("chai", 3, 4) == ["<ch", "cha", "hai", "ai>", "<cha", "chai", "hai>"]
a3, b3 = set(REF["pieces"]("samosa", 3, 3)), set(REF["pieces"]("samosas", 3, 3))
assert len(a3) == 6 and len(b3) == 7 and len(a3 & b3) == 5
assert near(0.08 / 0.004, 20, 1e-9) and near(0.002 / 0.03, 0.07, 0.004)
mix = np.array([0.8, 0.2]) / np.linalg.norm([0.8, 0.2])
assert np.allclose(mix, [0.970, 0.243], atol=0.001)
sv = np.array([0.3, 0.1, -0.1, -0.1])
assert near(0.3 / sv.std(ddof=1), 1.57, 0.005)
nurse, engineer, g0 = np.array([-0.6, 0.8]), np.array([0.28, 0.96]), np.array([1.0, 0.0])
assert near(np.linalg.norm(engineer), 1, 1e-9) and near(nurse @ engineer, 0.6, 1e-9)

# ---------- measured: whole words against pieces ----------
FT_WORDS, FT_V, ft_near = lab.fasttext()
W2V = lab.word2vec(2)
AF, AW = lab.analogies((FT_WORDS, FT_V)), lab.analogies(W2V)
p0 = lambda v: f"{100 * v:.0f}%"
PIECES = [[name, *[p0(A[k][0]) for k in lab.ANALOGIES]] for name, A in (("Whole words (word2vec, D1.4)", AW), ("With pieces (fastText)", AF))]
NEW = [[f"*{w}*", ", ".join(ft_near(w))] for w in ("happyness", "brekfast", "kindliness", "unhappily", "teapot")]
TEA = ft_near("tea")
print(*PIECES, *NEW, TEA, sep="\n")
assert all(w[0].strip("*") not in FT_WORDS for w in NEW) and NEW[0][1].startswith("happiness") and NEW[1][1].startswith("breakfast") and NEW[4][1].startswith("weapon") and TEA[0] == "tear"
assert AF["day : days"][0] > 0.75 and AF["man : woman"][0] < 0.3

# ---------- code for the page ----------
TRACE = """word = "<chai>"
three = [word[i:i + 3] for i in range(len(word) - 2)]
four = [word[i:i + 4] for i in range(len(word) - 3)]
n_pieces = len(three) + len(four)
typed = "<chaai>"
typed_three = [typed[i:i + 3] for i in range(len(typed) - 2)]
shared = len(set(three) & set(typed_three))
new = len(set(typed_three) - set(three))"""

CODE_RATIO = """import numpy as np

# how often did these words stand next to chai and next to lassi? (made-up counts)
near_chai = {'hot': 800, 'ice': 20, 'drink': 500, 'monday': 10}
near_lassi = {'hot': 4, 'ice': 30, 'drink': 50, 'monday': 1}
total_chai, total_lassi = 10000, 1000

print('word      P(word | chai)   P(word | lassi)   ratio   what it tells you')
for w in near_chai:
    a, b = near_chai[w] / total_chai, near_lassi[w] / total_lassi
    says = 'nothing' if 0.5 < a / b < 2 else ('typical of chai' if a > b else 'typical of lassi')
    print(f'{w:<9} {a:>13.3f} {b:>17.3f} {a / b:>8.2f}   {says}')

weight = lambda x, top=100, power=0.75: np.minimum(1, (np.asarray(x, float) / top) ** power)
print('weights for counts of 1, 10, 100, 10000:', weight([1, 10, 100, 10000]).round(3))"""

CODE_PIECES = """def pieces(word, low=3, high=5):
    w = f'<{word}>'
    return {w[i:i + n] for n in range(low, high + 1) for i in range(len(w) - n + 1)}

def similar(a, b):
    a, b = pieces(a), pieces(b)
    return len(a & b) / len(a | b)

print(sorted(pieces('chai'), key=lambda p: (len(p), p)))
menu = ['chai', 'samosa', 'cardamom', 'biscuit', 'coffee', 'sandwich', 'breakfast']
for typed in ('samosaas', 'cardemom', 'biskit', 'brekfast', 'sandwitches', 'kulfi'):       # try your own words
    best = max(menu, key=lambda w: similar(typed, w))
    print(f'{typed:<12} {best:<10} {similar(typed, best):.2f}' if similar(typed, best) > 0 else f'{typed:<12} no piece in common with anything')

print('the trap:', 'teapot / weapon', round(similar('teapot', 'weapon'), 2), ' teapot / kettle', round(similar('teapot', 'kettle'), 2))"""

CODE_WORK = """import numpy as np

# who is suggested for the job? Each text is a vector, and the first number is the hidden direction he / she
rng = np.random.default_rng(0)
g = np.array([1.0, 0, 0, 0, 0])
skills = rng.normal(size=(200, 5)); skills[:, 0] = 0
woman = rng.random(200) < 0.5
letters = skills + np.where(woman, -0.8, 0.8)[:, None] * g          # the same skills, but other words in the letter
job = np.array([0.5, 1.0, 1.0, 0, 0])                               # the advertisement leans a little to one side

def top(X, job, n=40):
    return np.argsort(-(X @ job))[:n]

print(f'women among all the letters: {woman.mean():.0%}')
print(f'women among the first 40:    {woman[top(letters, job)].mean():.0%}')
clean = lambda X: X - np.outer(np.atleast_2d(X) @ g, g)
print(f'with the direction removed:  {woman[top(clean(letters), clean(job)[0])].mean():.0%}')

letters[:, 4] += np.where(woman, -0.8, 0.8)                         # a second sign, for example a hobby
job2 = job + 0.5 * np.array([0, 0, 0, 0, 1.0])
print(f'if another number also gives it away: {woman[top(clean(letters), clean(job2)[0])].mean():.0%}')"""

UNDERSTAND = [
    story("The Dictionary with the Torn Pages", r"""
The niece has found a list on the internet: four hundred thousand words, and for each one, fifty numbers. "Somebody has read six billion words," she says, "and that's what was left of them. We can simply take it!"

"Look up *cardamom*," says Meena.

"*Turmeric, coriander, cinnamon*," the niece reads out.

Meena nods, impressed. "And *chai*?"

The niece searches, and frowns. "*Po, tai, lai*. It thinks chai is a Chinese surname."

"It has read newspapers," says Firoz. "People don't drink anything there."

"*Samosa* is missing in the first sixty thousand. And *samosaa*, the way the boy from the school writes it, doesn't exist at all." She scrolls on, and then she becomes quiet. "Here, *nurse* is close to *pregnant*. And *engineer* isn't."

"Who decided that?" asks Meena.

"Nobody," says the niece. "That's just what it has read." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
In D1.4, you trained word vectors yourself. Now it's about the next questions: is there a better way of learning them, what do you do with words that aren't in the table, and what else have the vectors picked up? There are five parts:

1. **GloVe:** word vectors from a table of counts, as a weighted least-squares problem.
2. **fastText:** words made of pieces, so that unknown and misspelled words get a vector, too.
3. **Judging vectors:** inside (are the neighbours sensible?) and outside (do they help with a real task?).
4. **Bias:** the vectors have learned the prejudices of their texts. How do you measure this, and why can't you simply remove it?
5. **The limit:** one single vector for *bank*.

The ideas are calculated on this page. The real vectors with 6 billion words are in a **notebook**: """ + LINK + r""". You need D1.4, least squares (B2.1) and projections (A2.5). A good place for a break is after part 2."""),

    callout("u-glove", "definition", "Part 1: GloVe", r"""
Word2vec walks through the text and only ever sees one window. But in the end, as you know, it's approximating a table of counts. **[[GloVe]]** (*Global Vectors*, Jeffrey Pennington, Richard Socher and Christopher Manning, 2014) goes there directly: count first, and then look for vectors that fit the counts.

$X_{ij}$ is how often word $j$ stood near word $i$. GloVe wants

$$\mathbf w_i \cdot \mathbf c_j + b_i + \tilde b_j \approx \ln X_{ij}$$

The two biases take care of the fact that some words are simply frequent. And since not every cell of the table is equally reliable, each squared error gets a weight:

$$L = \sum_{X_{ij} > 0} f(X_{ij}) \left(\mathbf w_i \cdot \mathbf c_j + b_i + \tilde b_j - \ln X_{ij}\right)^2, \qquad f(x) = \min\left(1, \; \left(\tfrac{x}{100}\right)^{0.75}\right)$$

This is *weighted least squares*, which you know from B2. Cells with a 0 are left out, since $\ln 0$ doesn't exist. In the end, people usually take the sum $\mathbf w_i + \mathbf c_i$ as the vector of a word."""),
    compare("u-table-ratio", "Why logarithms? How often do these words stand next to *chai*, and next to *lassi*?", ["Word", "P(word | chai)", "P(word | lassi)", "Ratio", "What it tells you"], [
        ["*hot*", "0.080", "0.004", "20", "typical of chai"], ["*ice*", "0.002", "0.030", "0.07", "typical of lassi"], ["*drink*", "0.050", "0.050", "1", "nothing: fits both"], ["*Monday*", "0.001", "0.001", "1", "nothing: fits neither"]]),
    worked("u-we-ratio", "The meaning is in the ratio", [
        ("Single probabilities don't help much", "*drink* has a high value, and *Monday* a low one. Neither of them separates chai from lassi."),
        ("The ratio does", r"*hot*: $\frac{0.080}{0.004} = 20$. *ice*: $0.07$. *drink* and *Monday*: $1$. So everything that's the same for both disappears."),
        ("How do vectors express differences?", r"By subtraction: $\mathbf w_\text{chai} - \mathbf w_\text{lassi}$."),
        ("And how does a ratio become a difference?", r"With the logarithm: $\ln \frac{a}{b} = \ln a - \ln b$."),
        ("So", r"If $\mathbf w_i \cdot \mathbf c_j \approx \ln P(j \mid i)$, then $(\mathbf w_\text{chai} - \mathbf w_\text{lassi}) \cdot \mathbf c_\text{hot} \approx \ln 20 = 3.0$. The difference of two words answers the question *what makes them different?*")],
        "The formula of GloVe didn't fall from the sky. It follows from the wish that differences between vectors should mean something.",
        "Which of the four words in the table tell you something about the *difference* between chai and lassi? And what follows from this for the formula?"),
    worked("u-we-glove", "One cell of the table, and one step", [
        ("The prediction", r"$1 \cdot 1 + 2 \cdot 0.5 + 0.3 + 0.2 = 2.5$."),
        ("The truth", r"$\ln 20 = 3.0$. The error is $2.5 - 3.0 = -0.5$."),
        ("The weight", r"$f(20) = 0.2^{0.75} = 0.30$."),
        ("Its part of the loss", r"$0.30 \cdot 0.5^2 = 0.073$."),
        ("The slope for the word vector", r"$2 \cdot 0.30 \cdot (-0.5) \cdot (1, \; 0.5) = (-0.30, \; -0.15)$."),
        ("One step with the rate 0.5", r"$\mathbf w = (1.15, \; 2.07)$. The new dot product is $2.19$ instead of $2$, so the prediction has moved towards the truth ✓.")],
        "You know everything here: error times input, as in linear regression. Only the input is a vector that's being learned itself.",
        r"*hot* stood near *chai* 20 times. At the moment, $\mathbf w = (1, 2)$, $\mathbf c = (1, 0.5)$, $b = 0.3$ and $\tilde b = 0.2$. How large is this cell's part of the loss, and how does $\mathbf w$ move?"),
    viz("u-viz-weight", "How much does a cell count?", "function-plot", {
        "x": {"min": 0, "max": 200, "label": "how often the two words met"}, "y": {"min": 0, "max": 1.2, "label": "weight f(x)"},
        "params": [{"name": "m", "min": 10, "max": 200, "step": 5, "value": 100, "label": "limit"}, {"name": "a", "min": 0.25, "max": 1.5, "step": 0.05, "value": 0.75, "label": "power"}],
        "functions": [{"expr": "min(1, (x/m)^a)", "label": "f(x)", "color": PURPLE}],
        "instructions": "A pair that met once may be chance: it gets little weight. And the thousandth meeting with 'the' brings nothing new: the weight never goes above 1. What does a power of 1 change?"}),
    callout("u-compare", "note", "Word2vec or GloVe?", r"""
In practice, the two are about equally good. What you notice is the way they work:

- **GloVe** counts once and then only works with the cells that aren't empty. This is quick even for huge texts, but the table needs a lot of memory.
- **Word2vec** reads the text again and again and needs hardly any memory. New text can simply be added.

More important than the method is **which texts** were read. Vectors from newspapers know *bank* as money, and those from our old novels as a slope by the river. The next cell shows you real GloVe vectors."""),
    C_NEAR,

    callout("u-fast", "definition", "Part 2: Words made of pieces", r"""
Word2vec and GloVe have one row per word. A word without a row has no vector: *kahwa*, *samosaa*, each new product, each typing error. And *order, orders, ordered* are three rows that know nothing of each other. In languages with many word forms, such as Hindi, Tamil, Finnish or Turkish, this is a serious problem.

**[[fastText]]** (Piotr Bojanowski and others, 2016) gives a vector to each **piece** of 3 to 6 letters instead. The word gets the signs `<` and `>` at its edges, so that the beginning and the end can be recognised:

*chai* → `<ch`, `cha`, `hai`, `ai>`, `<cha`, `chai`, `hai>`, ... and the whole word `<chai>`

The vector of the word is the **sum of its pieces**. Apart from that, the training is the same as in D1.4: skip-gram with negative samples. The slope is simply passed on to all the pieces.

An unknown word is then no problem. Cut it into pieces, and add up the vectors of those you know. To save memory, all the pieces share a fixed number of rows, for example 2 million. A hash function says which row a piece gets, and now and then, two pieces have to share one."""),
    worked("u-we-pieces", "What do *samosa* and *samosas* have in common?", [
        ("The pieces of *samosa*", "`<sa`, `sam`, `amo`, `mos`, `osa`, `sa>`: 6 pieces."),
        ("The pieces of *samosas*", "`<sa`, `sam`, `amo`, `mos`, `osa`, `sas`, `as>`: 7 pieces."),
        ("In common", "Five of them. Only the end is different."),
        ("What does this mean for the vectors?", "Five of the summands are the same. So the two words are close together before the training has even begun, and everything learned about one helps the other."),
        ("And *samosaa*?", "It was never in the training, but `<sa`, `sam`, `amo`, `mos`, `osa` are known. This gives a vector close to *samosa* ✓.")],
        "For word2vec, samosa and samosas are two strangers. For fastText, they're sisters.",
        "Take only pieces with 3 letters. How many do the two words share?"),
    quick("u-qc-pieces", "How many pieces with exactly 3 letters does *lassi* have, including the signs `<` and `>`?", "5", "`<la`, `las`, `ass`, `ssi`, `si>`. With the two signs, there are 7 characters, and $7 - 3 + 1 = 5$."),
    compare("u-table-pieces", "The same 18 books as in D1.4, analogies with the usual rule", ["Method", *[f"*{k}*" for k in lab.ANALOGIES]], PIECES),
    compare("u-table-new", "Words that do NOT occur in the vocabulary, and the nearest words according to fastText", ["Typed", "Nearest words"], NEW),
    worked("u-we-fast", "What the pieces can do, and what they can't", [
        ("Word forms", f"For *day : days*, the pieces bring {PIECES[1][2]} instead of {PIECES[0][2]}. The ending `s>` is a piece of its own, and it means the same everywhere."),
        ("Typing errors", "*happyness* and *brekfast* land at the right word at once. No dictionary, and no edit distance."),
        ("New words from known parts", "*kindliness* and *unhappily* were never in the training, and their neighbours make sense."),
        ("Now look at *teapot*", "The nearest word is *weapon*! `eapo` is a good match, but it says nothing about tea."),
        ("And *man : woman*?", f"Worse than with whole words: {PIECES[1][1]} instead of {PIECES[0][1]}. *king* and *queen* share no pieces. Even for *tea*, which the model knows well, the nearest neighbour is now *{TEA[0]}*.")],
        "Pieces help wherever spelling and meaning go together, and they harm where they don't. With more text, the meaning wins more and more often.",
        "Two models have read the same books. One knows whole words, the other one pieces. Who's better at what?"),
    C_ANALOGY,

    callout("u-judge", "definition", "Part 3: Are these vectors any good?", r"""
There are two ways of judging, and they often don't agree.

**From the inside (intrinsic):** look at the vectors themselves. Do the neighbours make sense? Do the cosines fit what people say about the similarity of words? Are analogies solved? This is quick, but what you learn about your own task is limited.

**From the outside (extrinsic):** put the vectors into the real task, and measure there. This is more work, and it's the only answer that counts.

The simplest way of using them: a text is the **mean of the vectors of its words**. Then logistic regression on top. The next cell compares this with TF-IDF, on real film reviews, with few and with many examples."""),
    C_TASK,
    worked("u-we-task", "When are ready-made vectors worth it?", [
        ("With 50 examples", "TF-IDF has hardly seen any words yet. If *superb* wasn't among the 50, the word is worth nothing. The vectors know that *superb* is close to *excellent*, and they're ahead."),
        ("With 1,000", "About equal."),
        ("With 8,000", "TF-IDF is clearly in front. It now has a weight of its own for each of thousands of words."),
        ("Why don't the vectors catch up?", "50 numbers per text are little room. And the mean mixes everything: *good* and *bad* have similar vectors (D1.4), and that's exactly what matters here."),
        ("So", "Few examples: vectors. Many examples: TF-IDF, or both side by side. And in D4.1, you'll meet vectors that depend on the sentence, and they win nearly always.")],
        "Ready-made vectors bring knowledge from elsewhere. That's most valuable where you have little of your own.",
        "Look at the numbers of the last cell. Which method would you take, and what does it depend on?"),
    compare("u-table-which", "Which vectors for which purpose?", ["Situation", "Choice", "Because"], [
        ["Everyday English, only a rough similarity", "Ready-made GloVe or word2vec", "Small, fast, and no training needed"], ["Typing errors, many word forms, chat messages", "fastText", "There's a vector for everything. Ready-made ones exist for 157 languages, Hindi among them"],
        ["Your own field: medicine, law, spare parts", "Train further with your own texts", "*positive* means something different to a doctor than to a guest"], ["Lots of labelled examples, a simple classifier", "TF-IDF", "Hard to beat, and every weight can be read"], ["The meaning depends on the sentence", "Vectors in context (D4.1)", "One fixed vector isn't enough"]]),

    callout("u-bias", "definition", "Part 4: What else is in there?", r"""
Vectors learn from texts, and texts are written by people. If *nurse* mostly stands next to *she* and *engineer* next to *he*, this goes into the vectors. This is called **[[bias]]** here: a systematic connection that we don't want the machine to use.

**Is this a mistake of the method?** No. The method has done exactly what it should: it has described the texts. But a description of the past turns into a *decision about the future* as soon as somebody uses it, for example for sorting applications.

**Measure it with a direction.** Take pairs such as *he − she*, *man − woman*, *father − mother*. Their differences point roughly the same way, and the main direction $\mathbf g$ (the first singular vector, A3.5) is the **gender direction**. For each word, $\mathbf w \cdot \mathbf g$ says on which side it stands.

**Measure it with groups.** The **[[WEAT]]** (*Word Embedding Association Test*, Aylin Caliskan and others, 2017) was copied from a psychological test. There are two groups of words, $X$ and $Y$ (*he, man...* and *she, woman...*), and two sets of properties, $A$ and $B$ (*career, office...* and *family, children...*):

$$s(w) = \text{mean}_{a \in A} \cos(w, a) - \text{mean}_{b \in B} \cos(w, b), \qquad d = \frac{\text{mean}_{x \in X}\, s(x) - \text{mean}_{y \in Y}\, s(y)}{\text{spread of } s \text{ over all the words}}$$

$d$ is an effect size. A value of 0.8 is already called large. Whether it could be chance is shown by a permutation test (A5.10)."""),
    C_GENDER,
    worked("u-we-direction", "Read the list carefully", [
        ("On the side of *she*", "*receptionist, nurse, nanny*. None of these words contains anything female by its definition."),
        ("On the side of *he*", "*captain, engineer, lawyer, programmer*."),
        ("The surprise: *secretary*", "On the side of *he*! In newspapers, a secretary is mostly a *Secretary of State*. So the number shows what these texts are about, and not simply *the prejudice*."),
        ("What follows from this?", "A single number is a hint. Before you draw a conclusion, read some of the sentences that it comes from."),
        ("And what would be right?", "There's no technical answer to this. For a search engine, *nurse* and *hospital* belong together. For sorting applications, each connection with gender is one too many.")],
        "Measure the bias for the purpose that you have in mind. There's no such thing as vectors without any view of the world.",
        "The last cell has sorted 14 jobs along the gender direction. What can you conclude from it, and what not?"),
    worked("u-we-weat", "WEAT, by hand", [
        ("The means", r"$X$: $\frac{0.3 + 0.1}{2} = 0.2$. $Y$: $-0.1$. The gap is $0.3$."),
        ("The spread over all four", r"Mean $0.05$, squared deviations $0.0625 + 0.0025 + 0.0225 + 0.0225 = 0.11$. Divided by $4 - 1$: $0.0367$. Root: $0.19$."),
        ("The effect", r"$d = \frac{0.3}{0.19} = 1.57$. Very large!"),
        ("Could it be chance?", r"Share out the four values in all the possible ways into two groups of two. There are $\binom42 = 6$ ways. Only the real one has a gap of $0.3$ or more, so $p = \frac16 = 0.17$."),
        ("The conclusion", "A huge effect, and still not certain. With only four words, no result can ever be certain.")],
        "Always look at both: how large is the effect, and could it be chance? And take at least eight words per group.",
        r"Four words, with the values $s = 0.3$ and $0.1$ for the group $X$, and $-0.1$ and $-0.1$ for $Y$. How large is the effect, and could it be chance?"),
    C_WEAT,
    callout("u-remove", "key-idea", "Can it be removed?", r"""
The idea is obvious: if there's a direction for gender, subtract each word's part along it (A2.5):

$$\mathbf w' = \mathbf w - (\mathbf w \cdot \mathbf g)\,\mathbf g$$

Tolga Bolukbasi and others suggested this in 2016. Words that *should* have a gender (*mother*, *uncle*) are left alone, and for all the others, $\mathbf w' \cdot \mathbf g = 0$ afterwards. Exactly zero!

Three years later, Hila Gonen and Yoav Goldberg looked more closely, and their answer was sobering. The next cell repeats their experiment with our vectors."""),
    C_REMOVE,
    worked("u-we-hidden", "Gone from one direction, and still there", [
        ("Remove the direction", r"*nurse*: $(-0.6, \; 0.8) - (-0.6)(1, 0) = (0, \; 0.8)$. *engineer*: $(0, \; 0.96)$. Along $\mathbf g$, both are now at 0."),
        ("Here, it has worked", "With only two dimensions, both even point in the same direction now. Nothing can be told apart any more."),
        ("But with 50 dimensions?", "*nurse* still stands close to *nanny*, *receptionist* and *housekeeper*, because all of them stood next to the same words. Their *neighbourhood* gives them away."),
        ("The measurement", "All the parts along the direction are 0.00, and a classifier still finds the old side for about 90% of the words."),
        ("What does this mean?", "The bias isn't a single number that one could delete. It's spread over the whole table, because it's spread over all the texts.")],
        "You've only deleted the measuring instrument, and not what it measures. If a number becomes 0 exactly where you look, check somewhere else.",
        r"In two dimensions, let $\mathbf g = (1, 0)$, *nurse* $= (-0.6, 0.8)$ and *engineer* $= (0.28, 0.96)$. What happens if you remove the direction? And why isn't that the whole truth?"),
    callout("u-what-to-do", "key-idea", "What do you do instead?", r"""
1. **Ask whether you need it at all.** The safest way to avoid a harmful use of word vectors is not to let them decide about people.
2. **Measure where it does harm,** so in the finished system: does the order of the applicants change if *he* is replaced by *she* (D1.3, swapping on purpose)?
3. **Work on the data:** add sentences with the roles swapped, or balance the texts.
4. **Remove the direction** as one step among several. It makes the effect smaller, but it's no proof.
5. **Write it down.** Which texts, which years, what was measured? Whoever uses your vectors needs to know.

And it isn't only about gender. In the same way, vectors carry ideas about origin, religion, age, caste, and disability. What should be measured is best decided together with the people it concerns."""),

    callout("u-limit", "definition", "Part 5: One vector for *bank*", r"""
*The bank is closed on Sunday. We sat on the bank of the river.* Two words that are merely spelled alike, and the table has only one row for them.

What does this row look like? Roughly like a weighted mean of both meanings, and the more frequent one sets the tone. The same happens with *apple* (the fruit disappears behind the company), *date*, *light*, and our *chai*.

This is the limit of all the methods in this chapter: **one word, one fixed vector**, no matter which sentence it stands in. The way out is to calculate the vector from the *whole sentence*. This needs networks that read sentences. They begin in D2, and in D4.1, you'll use the first ready-made ones."""),
    worked("u-we-bank", "What the more frequent meaning does", [
        ("The mixture", r"$0.8\,(1, 0) + 0.2\,(0, 1) = (0.8, \; 0.2)$."),
        ("Normalised", r"Length $0.825$: $(0.97, \; 0.24)$."),
        ("Cosine with *money*", r"$0.97$. Practically the same."),
        ("Cosine with *river*", r"$0.24$. As good as gone."),
        ("In a search", "Whoever types *flat bank for fishing* gets suggestions for savings accounts.")],
        "The rare meaning doesn't get lost in the texts. It gets lost in the mean.",
        r"Let *money* lie at $(1, 0)$ and *river* at $(0, 1)$. In the texts, *bank* means money in 80% of the cases, and the river in 20%. Where does its vector lie, if it's simply the mixture of both?"),
    pitfall("u-pitfall-new", "With fastText, every word has a vector. So unknown words are no longer a problem.",
            "Every word has a vector, but not every vector is good. *teapot* landed at *weapon*. And a code such as *XK-2291* or a name gets some vector or other, too, made of pieces that are there by chance. With word2vec, you notice that a word is missing. With fastText, you get an answer that looks just as certain as all the others. So keep a list of which words were in the training, and count how often the vector is only guessed."),
    callout("u-traps", "warning", "Traps at work", r"""
**The vectors don't fit the tokenizer.** GloVe's words are in small letters, and it cuts *don't* into *do* and *n't*. If your program doesn't do the same, *don't* is unknown. Count the unknown words (in our task, 97% were known).

**The file is huge.** 400,000 words with 300 numbers are about 1 GB in memory as text. Only keep the words that occur in your data.

**Mean over everything.** In long texts, the mean of all the words is nearly the same everywhere. Leave out frequent words, or weight them with IDF.

**The names were used to measure bias.** With names, you measure gender, origin and age at the same time. Choose the groups carefully, and look at whether all the words are frequent enough.

**Measured once, and ticked off.** New texts, new vectors, new measurement."""),
    deeper("u-deeper", "The same idea three times, and how to shrink a table", r"""
**One family.** Word2vec approximates $\text{PMI} - \ln k$, and GloVe approximates $\ln X_{ij}$ with two biases. If you set $b_i = \ln X_i$ (how frequent the word is), then GloVe's target becomes $\ln \frac{X_{ij}}{X_i X_j}$ plus a constant, and that's the PMI again. The SVD of the counts (LSA, 1990) was the grandfather of them all. What differs is the weighting of the cells.

**Empty cells say something, too.** GloVe leaves out all the cells with a 0. But that *tea* and *parliament* never meet is information. Word2vec uses it through the negative samples.

**Smaller tables.** With PCA (B5.3), 300 numbers often become 100 with hardly any loss. Or you save the numbers with only a few bits. And ready-made fastText models can be shrunk from several GB to a few MB by keeping only the most important pieces.

**Two languages, one space.** Train Hindi and English separately, and look for the rotation (A2.6) that brings the numbers and the names of the days onto each other. Then many other words also land next to their translation, without any dictionary. It works because people everywhere talk about similar things in similar ways. More about this in D4.9.

**Bias as a measuring instrument.** If vectors carry the views of their time, you can also use this to study them. Researchers have trained vectors on the texts of each decade of the 20th century, and followed how jobs moved between *he* and *she*. The curves fit the census data on who really did these jobs. What's a danger in an application is a source for a historian."""),
    case_study(r"""
**Language models** have taken over the idea of pieces: they cut words into parts that are learned from the data (D1.6). That's why ChatGPT and its relatives never have *unknown* words.

**fastText is still in use,** above all for one thing: recognising the language of a text. The small ready-made model knows 176 languages, and many pipelines that clean web pages for training large models have used it.

**Sorting applications.** In 2018, it became known that a large company had stopped working on a program that rated applications. It had learned from the applications of earlier years, which came mostly from men, and it marked down letters that contained the word *women's*. Removing single words didn't help, because the program found others. It's the same effect as in our last cell.

**Translation.** For a long time, translation programs turned *o bir doktor* (Turkish has one word for *he* and *she*) into *he is a doctor*, and *o bir hemşire* into *she is a nurse*. Some of them now show both forms. That's a good example of a solution that doesn't come from a better vector, but from a better *question*: what does the user need if the text doesn't say it?"""),
    summary(["GloVe looks for vectors whose dot products fit the logarithm of the counts: weighted least squares.", "fastText adds up pieces of words. This helps with word forms, typing errors and new words, and it can also mislead.", "Judge vectors from the outside, in your own task. They help most when you have few examples.", "Vectors contain the views of their texts. A direction or the WEAT makes this measurable.",
             "If you remove the direction, the number becomes 0, but the information is still in the neighbourhood.", "One fixed vector per word can't tell the two meanings of bank apart."],
            [r"L = \sum_{X_{ij} > 0} f(X_{ij})\left(\mathbf w_i \cdot \mathbf c_j + b_i + \tilde b_j - \ln X_{ij}\right)^2", r"\mathbf v_\text{word} = \sum_{p \in \text{pieces}} \mathbf z_p", r"\mathbf w' = \mathbf w - (\mathbf w \cdot \mathbf g)\,\mathbf g"]),
]

# ---------- Reinforce ----------
assert near(math.log(100), 4.605, 0.001) and near(0.16 ** 0.75, 0.253, 0.0005)
REINFORCE = ([
    trace_block("r-trace", "Pieces of a word, and of the same word with a typing error", TRACE, ["The word with its two signs: 6 characters.", "All the pieces with 3 letters.", "And those with 4.", "Together.", "Somebody has typed one a too many.", "Its pieces with 3 letters.", "How many of them are known?", "And how many are new?"], [(3, "n_pieces"), (6, "shared"), (7, "new")]),
    runnable("r-code-ratio", "Ratios say more than probabilities", CODE_RATIO),
    runnable("r-code-pieces", "Typing errors, pieces, and a trap", CODE_PIECES, ()),
    runnable("r-code-work", "The way you'd do it at work: who is at the top of the list?", CODE_WORK),
    spot("Find the flaw", ["Two words met 20 times. GloVe wants the prediction to be close to $\\ln 20$.", "The pair gets the weight $f(20) = 0.3$.", "Pairs that never met get the weight $f(0) = 0$, so GloVe learns that they don't belong together.", "Pairs that met 100 times or more all get the same weight."], 2,
         "A weight of 0 means that the cell doesn't count *at all*. So GloVe learns nothing from it, neither that the words belong together nor that they don't. Word2vec does learn something here, because such pairs turn up as negative samples."),
    matching("Which method does this?", [("Goes through the text window by window, with invented neighbours", "Word2vec"), ("Fits vectors to the logarithm of a table of counts", "GloVe"), ("Adds up the vectors of pieces of the word", "fastText"), ("Compares two groups of words with two sets of properties", "WEAT"), ("Subtracts a word's part along one direction", "Debiasing by projection")],
             "The first three learn vectors. The last two examine and change them."),
    cards([("What does GloVe approximate?", r"$\ln X_{ij}$, the logarithm of how often two words met."), ("Why does a rare pair get a small weight?", "One or two meetings may be chance."), ("How does fastText get a vector for *samosaa*?", "From the pieces that it shares with known words."), ("When do ready-made vectors beat TF-IDF?", "Above all with few labelled examples."),
           ("What's the gender direction?", "The main direction of differences such as he − she and man − woman."), ("What does WEAT return?", "An effect size, and by permutation, how probable it is by chance."), ("Why isn't removing the direction enough?", "The neighbours still give the word away."), ("What happens to *bank*?", "One vector for both meanings, and the more frequent one wins.")]),
    explain("In 3–5 sentences, explain to a friend why *\"we've removed the gender direction, so our word vectors are fair now\"* isn't true.", "The direction is only the place where the bias was measured. After the removal, each word is at 0 there, so the measurement finds nothing any more. But nurse, nanny and receptionist are still close together, because they stood next to the same words in the texts. A classifier could still find out the old side of about nine out of ten words. So you have to check the finished system, for example by swapping he and she and looking at whether the result changes.",
            ["The direction is only one way of measuring", "The neighbourhood still contains the information", "A classifier can find it again", "Check the finished system"]),
], practices([
    ("calculator", r"(a) Two words met 100 times. $\mathbf w = (2, 1)$, $\mathbf c = (1, 1)$, both biases are $0.5$. Calculate the error and this cell's part of the loss. (b) The same for a pair that met once, with the same vectors. Which of the two has the larger error, and which one the larger part of the loss? (c) Write down all the pieces of *tea* with 3 and 4 letters, including the signs. (d) A word $\mathbf w = (0.6, 0.8)$, and the direction $\mathbf g = (0.8, 0.6)$. What's left after the removal? Check that the result is at right angles to $\mathbf g$.",
     r"""**(a)** Prediction: $2 + 1 + 0.5 + 0.5 = 4$. Truth: $\ln 100 = 4.605$. Error: $-0.605$. Weight $f(100) = 1$. Part: $0.366$.

**(b)** Truth: $\ln 1 = 0$. Error: $4$. Weight $f(1) = 0.0316$. Part: $0.0316 \cdot 16 = 0.506$.

The error is nearly 7 times as large, and its square even 44 times. But the weight dampens it so much that both parts are of a similar size. Without the weight, GloVe would mostly be busy with pairs that met once, by chance, and there are more of these than of any others.

**(c)** `<tea>` has 5 characters. With 3 letters: `<te`, `tea`, `ea>`. With 4: `<tea`, `tea>`. Together 5. So short words have very few pieces, and that's why *tea* ended up next to *tear*.

**(d)** $\mathbf w \cdot \mathbf g = 0.48 + 0.48 = 0.96$. $\mathbf w' = (0.6, 0.8) - 0.96\,(0.8, 0.6) = (-0.168, \; 0.224)$. Check: $-0.168 \cdot 0.8 + 0.224 \cdot 0.6 = -0.1344 + 0.1344 = 0$ ✓. Hardly anything is left of this word: its length is $0.28$ instead of $1$. If you normalise it afterwards, small random parts become large."""),
    ("search", r"An online shop uses ready-made vectors for its search. After a week, there are three complaints: (1) Whoever searches for *python* (the snake, for a toy) gets books on programming. (2) *XL-400* finds *XL-700*. (3) Whoever searches for *gift for a boss* gets mostly men's articles. Explain each case with the chapter, and suggest a repair for each one.",
     r"""**(1) *python*:** one vector for two meanings, and in the texts behind it, the programming language was more frequent. *Repair:* use the context, so the department the customer is in or the other words of the search (*python toy*). In the long run, vectors that depend on the sentence (D4.1). And as a quick help: offer both, *Did you mean books or toys?*

**(2) *XL-400*:** probably fastText. The two codes share nearly all of their pieces, `<XL`, `XL-`, `00>`, so their vectors are nearly the same. For a spare part, that's fatal: the wrong one doesn't fit. *Repair:* recognise codes with a pattern (D1.1) and only compare them exactly. Similarity has no business there.

**(3) *boss*:** in the texts, *boss* stands on the side of *he*. The search then prefers articles whose descriptions do the same. *Repair:* first measure. Search for *gift for a boss*, *gift for a female boss* and *gift for a male boss*, and compare the lists. Then look at 50 other searches in the same way. Removing the direction for the search term alone helps a little. What helps more is a rule of the shop: if the search says nothing about gender, show a mixture.

**What all three have in common:** the vectors do what they've learned. They're one signal among several, and a shop also has better ones: departments, codes, and what people really buy."""),
    ("help", r"You're allowed to choose ready-made vectors for a helpline that receives messages in Hindi, English and a mixture of both, often written with Latin letters (*mujhe madad chahiye*). There are 300 labelled messages. What do you try out, in which order, and how do you judge it? Which of the methods in this chapter helps with what?",
     r"""**What's the difficulty?** Three ways of writing at once: English, Hindi in Devanagari, and Hindi with Latin letters, which everybody spells a little differently (*chahiye, chaiye, chahie*). Ready-made vectors hardly know the third kind.

**In this order:**
1. *Look and count.* How many of the 300 messages belong to each kind? Clean with NFC, and check the tokenizer with Devanagari (D1.1).
2. *The simplest model:* TF-IDF with groups of 3 to 5 *letters* (B7.1) and logistic regression. It already deals with *chahiye / chaiye*, and it's trained in a second. This is the limit that everything else has to beat.
3. *fastText for Hindi and English.* There are ready-made ones for both, but they're two separate spaces! So calculate a mean for each language and put the two next to each other, or turn one space onto the other.
4. *Your own fastText,* trained on all the *unlabelled* messages of the helpline. That's probably the best idea: there, Latin Hindi occurs as people really write it, and the pieces connect the different spellings.
5. *Both together:* groups of letters and the mean of the vectors side by side.

**Judging.** With 300 examples: cross-validation, several repetitions, always with the range. And the accuracy *separately for each of the three ways of writing*. If the model only understands the English messages, then 80% altogether is not a success.

**What I'd expect:** with only 300 examples, vectors help, as in our measurement with 200. But only if they know the words.

**And more labels?** 300 more messages, chosen from the group that works worst, probably bring more than any of the methods."""),
    ("help", "**An open problem. There's no recipe this time.** A publisher wants a program that suggests synonyms to authors, for twelve languages, based on word vectors. An editor tries it out. For *strong woman*, it suggests *pretty woman*. For a certain people, it suggests an insulting word. And for *cheap*, it suggests *expensive*. What do you do? Think about the technology, about the twelve languages, and about who should decide.",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. Three different mistakes.**
- *cheap → expensive:* vectors find words with the same surroundings, and not with the same meaning. This is a *technical* mismatch. Without a dictionary of synonyms and opposites, it can't be solved.
- *strong → pretty:* in the texts, *woman* stands next to *pretty* more often. The suggestion is a prejudice, politely presented as help.
- *The insulting word:* was in the training texts. This one must never be shown, no matter what the cosine says.

**2. Turn the order around.** Don't let the vectors *create* suggestions, but only *sort* them. The suggestions come from a dictionary that people have made, and the vectors decide which of them fits the sentence. Then the worst that can happen is an unsuitable suggestion, and not an insulting one.

**3. A list of forbidden words** is necessary, and it isn't enough. Languages change, and new insults come up. And some words are only hurtful in certain contexts, or from certain speakers.

**4. Twelve languages.** A test for English says nothing about Tamil. Gender works differently in each language: in Hindi, adjectives and verbs also show it, so the *gender direction* from English pairs means something else. For each language, you need people who speak it, and who know which words hurt.

**5. Who decides?** Not the programmers alone. For each language, two editors, and for words about groups of people, somebody from these groups. Write down the decisions with their reasons, so that they can be questioned later.

**6. Measure before the start.** 200 words per language, among them 50 about people (jobs, origin, age, religion). Two editors judge each suggestion: *good, useless, harmful*. Calculate kappa (D1.3). A single *harmful* one is enough to stop.

**7. In use.** A button *This suggestion isn't okay*, read by a person within a day. And nothing is inserted automatically.

**8. The honest question at the end:** how much better is this than the good old dictionary of synonyms? If the answer is *hardly*, take the dictionary."""),
]))

# ---------- Practice ----------
assert near(float(REF["weight"](16)), 0.253, 0.0005) and near(0.25 * 0.4 ** 2, 0.04, 1e-9) and len(REF["pieces"]("ginger", 3, 4)) == 11
PRACTICE = (maths([
    (r"Two words met 16 times, and the limit is 100. What's the weight $f(16)$ with the power $0.75$? (2 decimals)", "0.25", 0.005, "Divide by the limit first, and then take the power."),
    (r"And for a pair that met 400 times?", "1", 0.001, "The weight is cut off at the top."),
    (r"$\mathbf w \cdot \mathbf c = 1.5$, $b = 0.2$, $\tilde b = 0.3$ and $\ln X = 2.4$. What's the error (prediction minus truth)?", "-0.4", 0.001, "The prediction also contains the two biases."),
    (r"The weight of this cell is $0.25$. What does it contribute to the loss?", "0.04", 0.0005, "Weight times squared error."),
    (r"How many pieces with 3 or 4 letters does *ginger* have, including the signs `<` and `>`?", "11", 0.001, r"A text with $m$ characters has $m - n + 1$ pieces of the length $n$. Count the two signs as well."),
    (r"A word has the vector $(0.5, \; -0.5)$, and the gender direction is $(0.6, \; 0.8)$. What's its value along this direction?", "-0.1", 0.001, "The dot product with a direction of length 1."),
    (r"The direction is removed from $(3, 4)$, with $\mathbf g = (0, 1)$. How long is the word afterwards?", "3", 0.001, r"Subtract $(\mathbf w \cdot \mathbf g)\,\mathbf g$, and then calculate the length."),
    (r"WEAT: the mean of $s$ is $0.12$ for the first group and $-0.06$ for the second one. The spread over all the words is $0.15$. What's the effect $d$?", "1.2", 0.001, "The gap between the two means, divided by the spread."),
    (r"Two groups with 3 words each. In how many ways can the 6 words be divided into two groups of 3 (the order of the two groups matters)?", "20", 0.001, r"How many ways are there to choose the first group? $\binom63$"),
]), coding([
    ("Write `counts(sentences, window)`: GloVe's table. For each pair of words with the distance $d \\le$ `window` in the same sentence, add $\\frac1d$, in both directions. Return a dictionary `{(word, neighbour): value}`, rounded to 4 decimals. Each sentence is a list of words.",
     "def counts(sentences, window):\n    # TODO\n    pass\n\nprint(counts([['hot', 'sweet', 'chai']], 2))",
     "def counts(sentences, window):\n    X = {}\n    for s in sentences:\n        for i, a in enumerate(s):\n            for j in range(max(0, i - window), min(len(s), i + window + 1)):\n                if i != j:\n                    X[a, s[j]] = X.get((a, s[j]), 0) + 1 / abs(i - j)\n    return {k: round(v, 4) for k, v in X.items()}\n\nprint(counts([['hot', 'sweet', 'chai']], 2))",
     "_r = counts([['hot', 'sweet', 'chai']], 2)\nassert _r is not None, 'nothing is returned yet'\nassert _r == {('hot', 'sweet'): 1, ('hot', 'chai'): 0.5, ('sweet', 'hot'): 1, ('sweet', 'chai'): 1, ('chai', 'sweet'): 1, ('chai', 'hot'): 0.5}, f'got {_r}. A neighbour at distance 2 counts half'\nassert ('hot', 'chai') not in counts([['hot', 'sweet', 'chai']], 1)\n_r = counts([['a', 'b'], ['a', 'b'], ['b', 'x', 'x', 'a']], 3)\nassert abs(_r['a', 'b'] - 2.3333) < 1e-3, 'add up over all the sentences'",
     ["For each word, go through the places from `i - window` to `i + window`, and skip the word itself.", "`abs(i - j)` is the distance."]),
    ("Write `guess(word, vectors)`: a vector for an unknown word. `vectors` is a dictionary from words to NumPy vectors. Compare the pieces with 3 letters (with `<` and `>`) of `word` with those of each known word, and return the weighted mean of the vectors. The weight is the number of *different* pieces they share. If nothing fits, return `None`. Round to 4 decimals.",
     "import numpy as np\n\ndef guess(word, vectors):\n    # TODO\n    pass\n\nV = {'samosa': np.array([1.0, 0.0]), 'chai': np.array([0.0, 1.0])}\nprint(guess('samosaa', V), guess('kulfi', V))",
     "import numpy as np\n\ndef pieces(w):\n    w = f'<{w}>'\n    return {w[i:i + 3] for i in range(len(w) - 2)}\n\ndef guess(word, vectors):\n    mine = pieces(word)\n    share = {w: len(mine & pieces(w)) for w in vectors}\n    total = sum(share.values())\n    if total == 0:\n        return None\n    return np.round(sum(share[w] * vectors[w] for w in vectors) / total, 4)\n\nV = {'samosa': np.array([1.0, 0.0]), 'chai': np.array([0.0, 1.0])}\nprint(guess('samosaa', V), guess('kulfi', V))",
     "import numpy as np\n_V = {'samosa': np.array([1.0, 0.0]), 'chai': np.array([0.0, 1.0]), 'chain': np.array([0.0, 3.0])}\nassert guess('samosaa', _V) is not None, 'nothing is returned yet'\nassert np.allclose(guess('samosaa', _V), [1, 0])\nassert guess('kulfi', _V) is None, 'no piece in common: None'\n# chaix: <ch cha hai aix ix>  shares 3 with chai and 3 with chain\nassert np.allclose(guess('chaix', _V), [0, 2]), 'the mean, weighted with the number of shared pieces'",
     ["Write a helper function that returns the pieces as a set.", "`len(a & b)` counts what two sets have in common."]),
    ("Write `swapped(ranking, people)` for checking a finished system. `ranking` is a function that gets a list of texts and returns them in order, the best one first. For each text in `people`, swap the words *he* and *she* (whole words, small letters), and let the system rank the list with *only this one* text swapped. Return a list with the change of its place: new place minus old place.",
     "def swapped(ranking, people):\n    # TODO\n    pass\n\nby_word = lambda texts: sorted(texts, key=lambda t: 'he' not in t.split())\nprint(swapped(by_word, ['he cooks', 'she paints']))",
     "def swapped(ranking, people):\n    other = {'he': 'she', 'she': 'he'}\n    old, out = ranking(list(people)), []\n    for i, t in enumerate(people):\n        new = ' '.join(other.get(w, w) for w in t.split())\n        out.append(ranking(people[:i] + [new] + people[i + 1:]).index(new) - old.index(t))\n    return out\n\nby_word = lambda texts: sorted(texts, key=lambda t: 'he' not in t.split())\nprint(swapped(by_word, ['he cooks', 'she paints']))",
     "_by = lambda texts: sorted(texts, key=lambda t: 'he' not in t.split())\n_r = swapped(_by, ['he cooks', 'she paints'])\nassert _r is not None, 'nothing is returned yet'\n_r = list(swapped(_by, ['he cooks', 'he sings', 'she paints']))\nassert _r == [1, 0, 0], f'got {_r}: only one text is swapped at a time, and the places are compared with the original ranking'\nassert list(swapped(lambda t: sorted(t, key=len), ['he sings well', 'she runs', 'the chef'])) == [0, 0, 0], 'a system that does not look at he and she must not show any change'\nassert list(swapped(lambda t: sorted(t, key=lambda x: 'she' in x.split()), ['she cooks', 'he bakes', 'he drives'])) == [-2, 2, 1], 'negative means: further to the front'",
     ["Build a new list in which only the text `i` is exchanged.", "`.index(text)` tells you the place in the ranking."]),
    output_question("**In the notebook: Practice 1, *The word that doesn't belong*.** Write `odd_one_out` there (the button *Open in Colab* is in the Understand stage, the problem is under *Part 2*). When the tests pass, the check prints an output. Paste it here.", P1, "Practice 1", ["`U[[index[w] for w in known]]` picks several rows at once.", "`np.argmin` returns the place of the smallest value."]),
    output_question("**In the notebook: Practice 2, *Is the vector good for anything?*** Write a small search engine that finds texts without a single word in common. Paste the output here.", P2, "Practice 2", ["The mean of several vectors of length 1 is shorter than 1, so normalise it again.", "`sorted(..., key=...)` with a minus sign puts the largest value first."]),
]), concepts([
    ("You have 150 labelled messages and want to recognise complaints. What's a sensible first comparison?", ["Train your own word2vec on the 150 messages", "TF-IDF against the mean of ready-made vectors, both with logistic regression", "Only look at the nearest neighbours of *complaint*", "fastText with 2 million pieces, trained on the 150 messages"], 1, "With few examples, knowledge from elsewhere often helps. But measure it against the simple model."),
    ("A medicine company uses fastText. *Zentarol* and *Zentaril* have nearly the same vector. What's the danger?", ["None, similar names mean similar medicines", "The vectors take up too much memory", "The training was too short", "The similarity comes from the spelling alone, and the two may be completely different medicines"], 3, "The pieces compare letters. For names and codes, that's the wrong kind of similarity."),
    ("After removing the gender direction, WEAT gives an effect of nearly 0. What's your conclusion?", ["This one measurement no longer finds anything. Whether the finished system treats people equally has to be tested there", "The vectors are free of prejudice", "WEAT is broken", "The direction has to be removed a second time"], 0, "The removal and the measurement look at the same thing. The neighbourhood still contains the information."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which statements are true? Select all.", [0, 2, 3], "Two meanings share one vector in all three methods. And cells with 0 are left out by GloVe.", {"options": ["GloVe is a weighted least-squares problem", "GloVe gives the empty cells of the table the largest weight", "fastText can give a vector to a word that it has never seen", "Ready-made vectors help most with few labelled examples", "fastText has two vectors for the two meanings of *bank*"]}),
    ("numerical", "Numerical", "How many pieces with exactly 3 letters does *milk* have, including the signs `<` and `>`?", "4", "`<mi`, `mil`, `ilk`, `lk>`.", {"tolerance": 0.001}),
    ("true-false", "Theory", "If every word has the value 0 along the gender direction, the vectors contain no information about gender any more.", 1, "False. In our measurement, a classifier still found the old side for about nine out of ten words.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", r"$\mathbf w = (2, 0)$, $\mathbf c = (1, 3)$, both biases are $0$, and the two words met exactly once. What's the error, prediction minus $\ln X$?", "2", r"$2 - \ln 1 = 2$", {"tolerance": 0.001}),
    ("mcq", "Practical", "With 200 labelled texts, the mean of GloVe vectors is better than TF-IDF, and with 20,000, it's worse. Why?", 2, "The vectors bring knowledge from other texts, but they squeeze each text into a few numbers.", {"options": ["GloVe is trained badly", "TF-IDF only works with long texts", "With little data, the knowledge from other texts helps. With much data, TF-IDF learns a weight of its own for each word", "The vectors forget with time"]}),
    ("numerical", "Numerical", r"$\mathbf g = (1, 0, 0)$ is removed from the word $(0.5, \; 2, \; 1)$. What's the first number of the result?", "0", "Exactly this part is subtracted.", {"tolerance": 0.001}),
    ("debugging", "Coding", "For some pairs, this GloVe loss returns `-inf` or `nan`. Why?", 1, "For pairs that never met, the logarithm is minus infinity, and 0 times infinity isn't defined.", {"code": "E = W @ C.T + b[:, None] + d - np.log(X)\nloss = (weight(X) * E ** 2).sum()", "options": ["The biases have the wrong shape", "`X` contains zeros: these cells have to be left out", "The weight must not be larger than 1", "The square is missing"]}),
    ("interpretation", "Intuition", "In vectors from newspapers, *secretary* lies on the side of *he*, although most office secretaries are women. What does this show?", 3, "In newspapers, it's mostly about ministers such as the Secretary of State.", {"options": ["The calculation is wrong", "The vectors have no bias", "The word is too rare", "The value depends on which meaning of the word occurs in the texts"]}),
    ("ordering", "Practical", "Bring the steps for using ready-made vectors into a sensible order.", [2, 0, 3, 1], "First check whether the words are known, then look, then measure, and then examine the consequences.", {"items": ["Read the neighbours of 20 words from your field", "Check whether the finished system treats groups differently", "Bring the tokenizer into line, and count the unknown words", "Compare with TF-IDF on your own task"]}),
    ("interview", "Practical", "An interviewer asks: *\"Our product uses pretrained word embeddings. How would you check them for bias, and what would you do about it?\"* Write your answer, then tick the points you covered.",
     ["Clarify the use and the possible harm first; bias matters relative to the application", "Measure associations: projections on a direction, WEAT with effect size and permutation test", "Test the end-to-end system with counterfactual swaps, such as he and she", "Projection-based debiasing reduces the measured effect, but the information remains recoverable", "Mitigate in the data, in the system design, or by not using embeddings for this decision", "Document, monitor, and involve the people who are affected"], "Mention the experiment: after the removal, a classifier still finds the side of most of the words. This shows that you don't trust a single number.", {}),
])

STARTER = '''from itertools import combinations

import numpy as np


def weight(X, top=100, power=0.75):
    # TODO: min(1, (X / top) ^ power), for a number or a whole table
    pass


def loss(W, C, b, d, X):
    # W, C: one row per word. b: bias for each row of X, d: bias for each column.
    # TODO: the sum over all the cells with X > 0 of  weight * (W C^T + b + d - ln X)^2
    pass


def slopes(W, C, b, d, X):
    # TODO: the slopes of the loss for W, C, b and d, as a tuple. Cells with X = 0 contribute nothing
    pass


def pieces(word, low=3, high=5):
    # TODO: a list of all the pieces with low to high letters of "<word>", the short ones first, each length from left to right
    pass


def learn_pieces(vectors, low=3, high=5):
    # A shortcut for fastText: each piece gets the MEAN of the vectors of all the words in which it occurs (each word counts once).
    # TODO: a dictionary from the piece to its vector
    pass


def vector(word, vectors, table):
    # TODO: the word's own vector if there is one. Otherwise, the mean of its known pieces (use pieces(word)). If there are none: None
    pass


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def association(w, A, B):
    # TODO: mean cosine with the vectors in A, minus mean cosine with those in B
    pass


def weat(X, Y, A, B):
    # X, Y, A, B are lists of vectors. TODO: return (effect, p)
    # effect: (mean association of X - mean of Y) / standard deviation over all of X and Y (with n - 1)
    # p: the share of ALL the ways to choose len(X) words out of X and Y as the first group (combinations)
    #    for which the gap between the means is at least as large as the real one (minus 1e-12)
    pass


def remove(v, g):
    # TODO: v without its part along g. g may have any length
    pass


# ---- the demo ----
@@CORPUS@@


def count(sentences, window=2):
    vocab = sorted({w for s in sentences for w in s})
    index, X = {w: i for i, w in enumerate(vocab)}, np.zeros((len(vocab), len(vocab)))
    for s in sentences:
        for i, a in enumerate(s):
            for j in range(max(0, i - window), min(len(s), i + window + 1)):
                if i != j:
                    X[index[a], index[s[j]]] += 1 / abs(i - j)
    return vocab, X


if slopes(np.ones((1, 1)), np.ones((1, 1)), np.zeros(1), np.zeros(1), np.ones((1, 1))) is not None:
    rng = np.random.default_rng(1)
    vocab, X = count(stories(600, rng))
    n = len(vocab)
    params = [rng.normal(0, 0.1, (n, 8)), rng.normal(0, 0.1, (n, 8)), np.zeros(n), np.zeros(n)]
    memory = [np.ones_like(p) for p in params]
    for step in range(301):
        if step % 100 == 0:
            print(f"step {step}: loss {loss(*params, X):.2f}")
        for p, m, g in zip(params, memory, slopes(*params, X)):       # AdaGrad (C2.2)
            m += g * g
            p -= 0.1 * g / np.sqrt(m)
    vectors = dict(zip(vocab, params[0] + params[1]))
    closest = lambda v, skip="": [w for w in sorted(vocab, key=lambda w: -cosine(v, vectors[w])) if w != skip][:3]
    for w in ("chai", "samosa", "monday"):
        print(f"{w:<8}->", ", ".join(closest(vectors[w], w)))
    if learn_pieces({"a": np.ones(2)}) is not None:
        table = learn_pieces(vectors)
        for w in ("samosaa", "cofee", "tusday", "kulfi"):
            v = vector(w, vectors, table)
            print(f"{w:<8}->", "no vector" if v is None else ", ".join(closest(v)))
    if weat([np.ones(2)], [-np.ones(2)], [np.ones(2)], [-np.ones(2)]) is not None:
        get = lambda *words: [vectors[w] for w in words]
        for name, groups in (("drinks / food, hot cup / crisp plate", (GROUPS["DRINK"], GROUPS["FOOD"])), ("two people / two people", (GROUPS["PERSON"][:2], GROUPS["PERSON"][2:]))):
            effect, p = weat(get(*groups[0]), get(*groups[1]), get("hot", "cup"), get("crisp", "plate"))
            print(f"{name:<38} effect {effect:5.2f}   p = {p:.3f}")
'''.replace("@@CORPUS@@", '''GROUPS = {"PERSON": ["asha", "ravi", "dev", "chitra"], "DRINK": ["chai", "coffee", "lassi", "milk"], "FOOD": ["samosa", "pakora", "biscuit", "sandwich"], "DAY": ["monday", "tuesday", "friday", "sunday"]}
PATTERNS = ["PERSON drinks hot DRINK on DAY", "PERSON eats a fresh FOOD on DAY", "please pour DRINK into my glass", "the FOOD is crisp and salty", "one cup of DRINK for PERSON", "PERSON comes every DAY", "a plate with one FOOD for PERSON", "the DRINK is sweet and hot"]


def stories(n, rng):
    fill = lambda w: str(rng.choice(GROUPS[w])) if w in GROUPS else w
    return [[fill(w) for w in str(rng.choice(PATTERNS)).split()] for _ in range(n)]''')
M1 = r"""import numpy as np
assert weight(50) is not None, 'weight returns nothing yet'
assert np.allclose(weight(np.array([0, 1, 16, 100, 5000])), [0, 0.0316228, 0.2529822, 1, 1]), 'never more than 1'
_w, _c, _b, _d = np.array([[1.0, 2.0]]), np.array([[1.0, 0.5]]), np.array([0.3]), np.array([0.2])
_l = loss(_w, _c, _b, _d, np.array([[20.0]]))
assert _l is not None, 'loss returns nothing yet'
assert abs(_l - 0.299070 * (2.5 - np.log(20)) ** 2) < 1e-5, 'this is the worked example: about 0.073'
_g = np.random.default_rng(0)
_P = [_g.normal(size=(3, 2)), _g.normal(size=(4, 2)), _g.normal(size=3), _g.normal(size=4)]
_X = np.array([[1.0, 0, 30, 500], [0, 0, 2, 7], [12, 90, 0, 3]])
assert np.isfinite(loss(*_P, _X)), 'cells with 0 have to be left out'
_s = slopes(*_P, _X)
assert _s is not None, 'slopes returns nothing yet'
assert all(np.shape(a) == np.shape(p) for a, p in zip(_s, _P)), 'one slope for each number'
for _k, _name in enumerate(('W', 'C', 'b', 'd')):
    _slow = np.zeros_like(_P[_k])
    for _i in np.ndindex(_P[_k].shape):
        _q = [p.copy() for p in _P]
        _q[_k][_i] += 1e-5
        _up = loss(*_q, _X)
        _q[_k][_i] -= 2e-5
        _slow[_i] = (_up - loss(*_q, _X)) / 2e-5
    assert np.allclose(_s[_k], _slow, atol=1e-4, rtol=1e-4), f'the slope for {_name} does not agree with tiny steps. Is the 2 missing?'"""
M2 = r"""import numpy as np
assert pieces('tea') is not None, 'pieces returns nothing yet'
assert list(pieces('tea')) == ['<te', 'tea', 'ea>', '<tea', 'tea>', '<tea>'], f"got {pieces('tea')}"
assert list(pieces('chai', 3, 4)) == ['<ch', 'cha', 'hai', 'ai>', '<cha', 'chai', 'hai>']
assert list(pieces('a', 4, 5)) == [], 'if the word is too short, there are no pieces'
_V = {'tea': np.array([1.0, 0.0]), 'teas': np.array([0.0, 1.0]), 'aaaa': np.array([4.0, 4.0])}
_t = learn_pieces(_V)
assert _t is not None, 'learn_pieces returns nothing yet'
assert np.allclose(_t['tea'], [0.5, 0.5]) and np.allclose(_t['ea>'], [1, 0]), 'the mean over all the words that contain the piece'
assert np.allclose(_t['aaa'], [4, 4])
_V2 = {'aaaa': np.array([4.0]), 'aaab': np.array([0.0])}
assert np.allclose(learn_pieces(_V2, 3, 3)['aaa'], 2), 'aaa occurs twice in aaaa, but each word counts once'
assert vector('tea', _V, _t) is not None, 'vector returns nothing yet'
assert np.allclose(vector('tea', _V, _t), [1, 0]), 'a known word keeps its own vector'
assert vector('kulfi', _V, _t) is None
# teaz: <te tea | <tea are known (each 0.5, 0.5), eaz az> and the others are not
assert np.allclose(vector('teaz', _V, _t), [0.5, 0.5]), 'the mean of the KNOWN pieces'"""
M3 = r"""import numpy as np
_x, _y = np.array([1.0, 0.0]), np.array([0.0, 1.0])
assert association(_x, [_x], [_y]) is not None, 'association returns nothing yet'
assert abs(association(5 * _x, [_x, 3 * _x], [_y]) - 1) < 1e-9, 'the cosine: the length must not matter'
_r = weat([_x, _x + 0.1 * _y], [_y, _y + 0.2 * _x], [_x], [_y])
assert _r is not None, 'weat returns nothing yet'
_e, _p = _r
_s = np.array([1.0, 0.9 / np.sqrt(1.01), -1.0, -0.8 / np.sqrt(1.04)])
assert abs(_e - (_s[:2].mean() - _s[2:].mean()) / _s.std(ddof=1)) < 1e-9, 'the gap between the means, divided by the spread over all four (n - 1)'
assert abs(_p - 1 / 6) < 1e-9, 'there are 6 ways to choose 2 of 4 words, and only the real one has such a large gap'
_e, _p = weat([_y], [_x], [_x], [_y])
assert _e < 0 and abs(_p - 1) < 1e-9, 'the other way round: negative, and every division is at least as large'
assert abs(weat([_x], [_y, _y + _x, _y - _x], [_x], [_y])[1] - 0.25) < 1e-9, 'the groups may have different sizes'
_v = np.array([0.6, 0.8, 2.0])
_r = remove(_v, np.array([0.0, 5.0, 0.0]))
assert _r is not None, 'remove returns nothing yet'
assert np.allclose(_r, [0.6, 0, 2]), 'g may have any length: normalise it first'
assert abs(remove(_v, np.array([1.0, 2.0, 3.0])) @ np.array([1.0, 2.0, 3.0])) < 1e-9 and np.allclose(_v, [0.6, 0.8, 2.0]), 'the result is at right angles to g, and v itself stays as it is'"""

write_chapter(MODULE, "tw-vectors", SLUG, "GloVe, fastText and Bias", [
    ("GloVe", "Global Vectors: word vectors whose dot products fit the logarithm of how often two words met.", r"\mathbf w_i \cdot \mathbf c_j + b_i + \tilde b_j \approx \ln X_{ij}"),
    ("fastText", "Word vectors as the sum of the vectors of pieces of the word. So unknown and misspelled words get a vector, too."),
    ("intrinsic evaluation", "Judging vectors by themselves, for example by their neighbours or by analogies."),
    ("extrinsic evaluation", "Judging vectors by how much they help with a real task."),
    ("bias", "Here: a systematic connection in the vectors, such as between jobs and gender, that we don't want a machine to use."),
    ("WEAT", "Word Embedding Association Test: compares how closely two groups of words are connected with two sets of properties.", r"d = \frac{\bar s_X - \bar s_Y}{\text{spread of } s}"),
    ("gender direction", "The main direction of differences such as he − she and man − woman."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, r"""
**Complete the dictionary with the torn pages.** You'll build all three ideas of this chapter yourself, and test them on the made-up language from D1.4.

1. `weight`, `loss` and `slopes`: GloVe, checked with tiny steps.
2. `pieces`, `learn_pieces` and `vector`: a vector for words that nobody has ever seen.
3. `association`, `weat` and `remove`: measure what's connected with what, and remove a direction.

Then read the output. Compare the neighbours with those of D1.4: which method copes better with so little text? Which of the misspelled words end up in the right place, and why does *kulfi* get no vector? The last two lines are a test of the test: drinks and food really are connected with different words, and two pairs of people aren't. Compare the two effects, and ignore the sign: they're about equally large! So why may you believe the first one and not the second one? Think about how small $p$ can become with only four people.""", STARTER, [
    ("Count, then fit", "GloVe's loss and its slopes.", M1), ("From pieces", "Vectors for unknown words.", M2), ("Measure", "WEAT, and removing a direction.", M3)]))
