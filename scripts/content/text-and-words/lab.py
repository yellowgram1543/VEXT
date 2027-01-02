"""
The measurements behind the tables of D1. Needs the internet (once), scikit-learn and nltk, and gensim and scipy for D1.4.

Data: Sentence Polarity Dataset v1.0 (Bo Pang and Lillian Lee, 2005), 10,662 sentences from film reviews, CC BY 4.0.
      Three novels by Jane Austen (1811 to 1817) from Project Gutenberg. Their copyright has expired.
"""
import collections
import functools
import io
import math
import os
import re
import tempfile
import urllib.request
import zipfile

import numpy as np

COMMIT = "550b6625bcef1f2abff2ff770a5a0d272c9c6b2a"
BASE = f"https://raw.githubusercontent.com/nltk/nltk_data/{COMMIT}/packages/corpora/"


def corpus(name):
    """Downloads a corpus in a fixed version, and keeps it in the temporary folder."""
    path = os.path.join(tempfile.gettempdir(), f"vext-{COMMIT[:8]}-{name}.zip")
    if not os.path.exists(path):
        with urllib.request.urlopen(BASE + name + ".zip") as r, open(path, "wb") as f:
            f.write(r.read())
    return zipfile.ZipFile(io.BytesIO(open(path, "rb").read()))


def reviews():
    z = corpus("sentence_polarity")
    read = lambda s: z.read(f"sentence_polarity/rt-polarity.{s}").decode("utf-8").strip().split("\n")
    pos, neg = read("pos"), read("neg")
    return pos + neg, np.array([1] * len(pos) + [0] * len(neg))


@functools.lru_cache(maxsize=None)
def cleaning():
    """Logistic regression on TF-IDF after different ways of cleaning: {name: (accuracy per repetition, number of columns)}."""
    from nltk.stem import PorterStemmer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline

    texts, y = reviews()
    stop = set(corpus("stopwords").read("stopwords/english").decode().split())
    porter = functools.lru_cache(maxsize=None)(PorterStemmer(mode="ORIGINAL_ALGORITHM").stem)
    words = lambda t: re.findall(r"\w+(?:'\w+)*", t)
    marks = lambda t: re.findall(r"\w+(?:'\w+)*|[^\w\s]", t)
    ways = {
        "words only": words,
        "words and punctuation": marks,
        "stemmed": lambda t: [porter(w) for w in words(t)],
        "without stop words": lambda t: [w for w in words(t) if w not in stop],
        "stemmed, without stop words": lambda t: [porter(w) for w in words(t) if w not in stop],
    }
    out = {}
    for pairs in (1, 2):
        for name, f in ways.items():
            pipe = make_pipeline(TfidfVectorizer(tokenizer=f, token_pattern=None, lowercase=False, ngram_range=(1, pairs), sublinear_tf=True), LogisticRegression(C=3, max_iter=1000))
            scores = cross_val_score(pipe, texts, y, cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=0))
            out[name, pairs] = (scores.reshape(3, 5).mean(axis=1), len(pipe.fit(texts, y)[0].vocabulary_))
    return out


# ---------- D1.2: n-gram models ----------
def novel(name):
    """A novel as a list of sentences, each one a list of small-letter words and punctuation."""
    text = corpus("gutenberg").read(f"gutenberg/austen-{name}.txt").decode("latin-1").lower()
    parts = re.split(r"(?<=[.!?])[\"')]*\s+", re.sub(r"[_*\[\]]", " ", text))
    return [t for t in (re.findall(r"\w+(?:'\w+)*|[^\w\s]", p) for p in parts) if t]


def prepare(train, *others, least=2):
    """Words that occur fewer than `least` times in the training become <unk>. Returns the texts and the vocabulary."""
    count = collections.Counter(w for s in train for w in s)
    known = {w for w, c in count.items() if c >= least}
    return [[[w if w in known else "<unk>" for w in s] + ["</s>"] for s in t] for t in (train, *others)], known | {"<unk>", "</s>"}


class NGram:
    """kind: laplace (add k) | mix (fixed weights, `k` is the weight of the longer context) | discount | kn"""

    def __init__(self, sentences, vocab, n, kind, k=1.0):
        self.n, self.kind, self.k, self.V = n, kind, k, len(vocab)
        raw = [collections.Counter() for _ in range(n + 1)]
        for s in sentences:
            s = ["<s>"] * (n - 1) + s
            for i in range(n - 1, len(s)):
                for m in range(1, n + 1):
                    raw[m][tuple(s[i - m + 1:i + 1])] += 1
        self.c = raw
        if kind == "kn":  # shorter orders count in how many different contexts something occurs
            for m in range(1, n):
                self.c[m] = collections.Counter(g[1:] for g in raw[m + 1])
        self.total, self.kinds = [None], [None]
        for m in range(1, n + 1):
            t, d = collections.Counter(), collections.Counter()
            for g, c in self.c[m].items():
                t[g[:-1]] += c
                d[g[:-1]] += 1
            self.total.append(t)
            self.kinds.append(d)

    def p(self, h, w):
        if self.kind == "laplace":
            return (self.c[self.n][h + (w,)] + self.k) / (self.total[self.n][h] + self.k * self.V)
        t = self.total[len(h) + 1][h]
        below = self.p(h[1:], w) if h else 1 / self.V
        if t == 0:
            return below
        c = self.c[len(h) + 1][h + (w,)]
        if self.kind == "mix":
            return self.k * c / t + (1 - self.k) * below
        return max(c - self.k, 0) / t + self.k * self.kinds[len(h) + 1][h] / t * below

    def perplexity(self, sentences):
        loss = n = 0
        for s in sentences:
            s = ["<s>"] * (self.n - 1) + s
            for i in range(self.n - 1, len(s)):
                loss -= math.log(self.p(tuple(s[i - self.n + 1:i]), s[i]))
                n += 1
        return math.exp(loss / n)


@functools.lru_cache(maxsize=None)
def novels():
    """Train on Emma and Sense and Sensibility. Persuasion: the first half for choosing, the second half for the test."""
    train, last = novel("emma") + novel("sense"), novel("persuasion")
    return train, last[:len(last) // 2], last[len(last) // 2:]


GRID = {"laplace": (1.0, 0.1, 0.01, 0.001), "mix": (0.3, 0.5, 0.7), "discount": (0.5, 0.7, 0.8, 0.9), "kn": (0.5, 0.7, 0.8, 0.9)}


@functools.lru_cache(maxsize=None)
def ngram_table():
    """{(kind, n): (best k on the validation half, perplexity on the test half)}, plus Laplace with exactly 1."""
    (train, valid, test), vocab = prepare(*novels())
    out = {}
    for n in (1, 2, 3, 4):
        for kind, ks in GRID.items():
            best = min(ks, key=lambda k: NGram(train, vocab, n, kind, k).perplexity(valid))
            out[kind, n] = (best, NGram(train, vocab, n, kind, best).perplexity(test))
        out["one", n] = (1.0, NGram(train, vocab, n, "laplace", 1.0).perplexity(test))
    return out


@functools.lru_cache(maxsize=None)
def ngram_facts():
    """Sizes, the share of unseen n-grams in the test, and the perplexity for other vocabularies and amounts of data."""
    (train, valid, test), vocab = prepare(*novels())
    words = lambda t: sum(map(len, t))
    f = {"train": words(train), "test": words(test), "vocab": len(vocab), "unk": sum(w == "<unk>" for s in test for w in s) / words(test), "new": {}, "least": {}, "size": {}}
    for n in (1, 2, 3, 4):
        grams = lambda t: [tuple((["<s>"] * (n - 1) + s)[i:i + n]) for s in t for i in range(len(s))]
        seen = set(grams(train))
        f["new"][n] = float(np.mean([g not in seen for g in grams(test)]))
    for least in (2, 5, 20, 100):
        (a, _, b), v = prepare(*novels(), least=least)
        f["least"][least] = (len(v), sum(w == "<unk>" for s in b for w in s) / words(b), NGram(a, v, 3, "kn", 0.8).perplexity(b))
    for part in (16, 4, 1):
        f["size"][part] = (words(train) // part, [NGram(train[::part], vocab, n, "kn", 0.8).perplexity(test) for n in (1, 2, 3, 4)])
    return f


# ---------- D1.3: opinions, wrong labels, shortcuts ----------
NEGATION = re.compile(r"^(not|no|never|nothing|nobody|neither|nor|without|cannot|hardly|.*n't)$")
pieces = lambda t: re.findall(r"\w+(?:'\w+)*|[^\w\s]", t)


def marked(text):
    """Every word after a negation gets _NOT, up to the next punctuation mark or "but"."""
    out, on = [], False
    for w in pieces(text):
        if w in ".,;:!?" or w == "but":
            on = False
            out.append(w)
            continue
        out.append(w + "_NOT" if on else w)
        on = on or bool(NEGATION.match(w))
    return out


def _bag(split, pairs=1):
    from sklearn.feature_extraction.text import CountVectorizer
    return CountVectorizer(tokenizer=split, token_pattern=None, lowercase=False, ngram_range=(1, pairs), binary=True)


@functools.lru_cache(maxsize=None)
def opinions():
    """{(model, features): {group: accuracy}} and the size of each group. 5-fold cross-validation, 3 times."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import make_pipeline

    texts, y = reviews()
    neg = np.array([any(NEGATION.match(w) for w in pieces(t)) for t in texts])
    but = np.array(["but" in pieces(t) for t in texts])
    groups = {"all": np.ones(len(y), bool), "plain": ~neg & ~but, "negation": neg, "but": but}
    out = {}
    for model, make in (("nb", MultinomialNB), ("lr", lambda: LogisticRegression(C=0.3, max_iter=2000))):
        for feature, split, pairs in (("words", pieces, 1), ("marked", marked, 1), ("pairs", pieces, 2)):
            hit = np.mean([cross_val_predict(make_pipeline(_bag(split, pairs), make()), texts, y, cv=StratifiedKFold(5, shuffle=True, random_state=s)) == y for s in range(3)], axis=0)
            out[model, feature] = {g: float(hit[m].mean()) for g, m in groups.items()}
    return out, {g: int(m.sum()) for g, m in groups.items()}


@functools.lru_cache(maxsize=None)
def bad_labels():
    """(noise: {share: (accuracy on true labels, on equally noisy labels)}, shortcut: {share: (test, negatives without, with the tag)})"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import make_pipeline

    texts, y = reviews()
    texts = np.array(texts, dtype=object)
    order = np.random.default_rng(0).permutation(len(y))
    train, test = order[:8000], order[8000:]
    noise, shortcut = {}, {}
    for q in (0.0, 0.1, 0.2, 0.3, 0.4):
        rows = []
        for seed in range(5):
            wrong = np.where(np.random.default_rng(seed).random(len(y)) < q, 1 - y, y)
            guess = make_pipeline(_bag(pieces), MultinomialNB()).fit(texts[train], wrong[train]).predict(texts[test])
            rows.append([(guess == y[test]).mean(), (guess == wrong[test]).mean()])
        noise[q] = tuple(np.mean(rows, axis=0))
    bad = test[y[test] == 0]
    for share in (0.0, 0.02, 0.1, 0.3):
        hit = (np.random.default_rng(1).random(len(y)) < share) & (y == 1)
        tagged = np.array([t + " kollam" if h else t for t, h in zip(texts, hit)], dtype=object)
        m = make_pipeline(_bag(pieces), LogisticRegression(C=1, max_iter=2000)).fit(tagged[train], y[train])
        shortcut[share] = (float((m.predict(tagged[test]) == y[test]).mean()), float((m.predict(texts[bad]) == 0).mean()), float((m.predict([t + " kollam" for t in texts[bad]]) == 0).mean()))
    return noise, shortcut


# ---------- D1.4: word vectors ----------
ANALOGIES = {
    "man : woman": [("man", "woman"), ("king", "queen"), ("brother", "sister"), ("father", "mother"), ("son", "daughter"), ("husband", "wife"), ("boy", "girl"), ("he", "she"), ("uncle", "aunt"), ("gentleman", "lady"), ("his", "her")],
    "day : days": [("day", "days"), ("year", "years"), ("horse", "horses"), ("eye", "eyes"), ("tree", "trees"), ("friend", "friends"), ("ship", "ships"), ("word", "words"), ("hand", "hands"), ("king", "kings"), ("river", "rivers")],
    "go : went": [("go", "went"), ("see", "saw"), ("come", "came"), ("take", "took"), ("give", "gave"), ("know", "knew"), ("speak", "spoke"), ("stand", "stood"), ("think", "thought"), ("make", "made")],
}


@functools.lru_cache(maxsize=None)
def books():
    """All 18 books of the Gutenberg selection, as sentences of small-letter words."""
    z, out = corpus("gutenberg"), []
    for name in z.namelist():
        if name.endswith(".txt"):
            text = z.read(name).decode("latin-1").lower()
            out += [w for w in (re.findall(r"[a-z]+(?:'[a-z]+)?", p) for p in re.split(r"(?<=[.!?;])\s+", text)) if len(w) > 1]
    return out


@functools.lru_cache(maxsize=None)
def word2vec(window=2, seed=1):
    """(words, unit vectors), trained with gensim: skip-gram, 5 negative words, 100 numbers per word."""
    from gensim.models import Word2Vec
    kv = Word2Vec(books(), vector_size=100, window=window, min_count=20, sg=1, negative=5, sample=1e-3, epochs=10, seed=seed, workers=1).wv
    return kv.index_to_key, kv.get_normed_vectors()


@functools.lru_cache(maxsize=None)
def counted(window=2, k=5, size=100):
    """(words, unit vectors) without any training: shifted PMI from the counts, then the SVD (A3.6)."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import svds
    words = word2vec()[0]
    ix = {w: i for i, w in enumerate(words)}
    C = collections.Counter()
    for s in books():
        s = [ix[w] for w in s if w in ix]
        for i, a in enumerate(s):
            for b in s[max(0, i - window):i] + s[i + 1:i + 1 + window]:
                C[a, b] += 1
    (r, c), v = np.array(list(C)).T, np.array(list(C.values()), float)
    row = np.bincount(r, v, len(words))
    col = np.bincount(c, v, len(words)) ** 0.75
    pmi = np.log(v * col.sum() / (row[r] * col[c])) - math.log(k)
    keep = pmi > 0
    U, S, _ = svds(csr_matrix((pmi[keep], (r[keep], c[keep])), shape=(len(words),) * 2), k=size, random_state=0)
    X = U * np.sqrt(S)
    return words, X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def neighbours(model, word, n=6):
    words, V = model
    s = V @ V[words.index(word)]
    return [words[i] for i in np.argsort(-s)[1:n + 1]]


def analogies(model):
    """{kind: (share right, share right if the three given words are allowed, share in which the third word itself wins)}"""
    words, V = model
    ix, out = {w: i for i, w in enumerate(words)}, {}
    for kind, pairs in ANALOGIES.items():
        rows = []
        for a, b in pairs:
            for c, d in pairs:
                if len({a, b, c, d}) == 4:
                    s = V @ (V[ix[b]] - V[ix[a]] + V[ix[c]])
                    free = words[int(s.argmax())]
                    s[[ix[a], ix[b], ix[c]]] = -9
                    rows.append((words[int(s.argmax())] == d, free == d, free == c))
        out[kind] = tuple(float(x) for x in np.mean(rows, axis=0))
    return out


def stable(a, b, n=10, top=2000):
    """How many of the n nearest neighbours do two models share, on average over the most frequent words?"""
    near = []
    for words, V in (a, b):
        S = V[:top] @ V[:top].T
        np.fill_diagonal(S, -9)
        near.append(np.argsort(-S, axis=1)[:, :n])
    return float(np.mean([len(set(x) & set(y)) / n for x, y in zip(*near)]))


# ---------- D1.5: words from pieces ----------
@functools.lru_cache(maxsize=None)
def fasttext():
    """Like word2vec(2), but with pieces of 3 to 6 letters. Returns (words, unit vectors, neighbours of any string)."""
    from gensim.models import FastText
    kv = FastText(books(), vector_size=100, window=2, min_count=20, sg=1, negative=5, sample=1e-3, epochs=10, seed=1, workers=1, min_n=3, max_n=6, bucket=200000).wv
    return kv.index_to_key, kv.get_normed_vectors(), lambda w, n=4: [a for a, _ in kv.most_similar(w, topn=n)]


if __name__ == "__main__":
    for k, (s, n) in cleaning().items():
        print(k, s.round(4), round(s.mean(), 4), n)
    texts, y = reviews()
    stop = set(corpus("stopwords").read("stopwords/english").decode().split())
    print(len(texts), sorted(w for w in stop if "n't" in w or w in ("not", "no", "nor", "but", "very", "too")))
