"""
The measurements behind the tables of D1. Needs the internet (once), scikit-learn and nltk.

Data: Sentence Polarity Dataset v1.0 (Bo Pang and Lillian Lee, 2005), 10,662 sentences from film reviews, CC BY 4.0.
"""
import functools
import io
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


if __name__ == "__main__":
    for k, (s, n) in cleaning().items():
        print(k, s.round(4), round(s.mean(), 4), n)
    texts, y = reviews()
    stop = set(corpus("stopwords").read("stopwords/english").decode().split())
    print(len(texts), sorted(w for w in stop if "n't" in w or w in ("not", "no", "nor", "but", "very", "too")))
