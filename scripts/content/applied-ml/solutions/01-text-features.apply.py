# Reference solution for the B7.1 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import re

import numpy as np


def tokens(text, n=1):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [" ".join(words[i:i + size]) for size in range(1, n + 1) for i in range(len(words) - size + 1)]


def vocabulary(texts, n=1, min_df=1):
    df = {}
    for text in texts:
        for t in set(tokens(text, n)):
            df[t] = df.get(t, 0) + 1
    return {t: i for i, t in enumerate(sorted(t for t, k in df.items() if k >= min_df))}


def count_table(texts, vocab, n=1):
    X = np.zeros((len(texts), len(vocab)))
    for i, text in enumerate(texts):
        for t in tokens(text, n):
            if t in vocab:
                X[i, vocab[t]] += 1
    return X


def idf_weights(X):
    return np.log((1 + len(X)) / (1 + (X > 0).sum(axis=0))) + 1


def tfidf(X, idf):
    T = X * idf
    length = np.linalg.norm(T, axis=1, keepdims=True)
    return T / np.where(length == 0, 1, length)


def search(query, texts, k=3):
    vocab = vocabulary(texts)
    X = count_table(texts, vocab)
    idf = idf_weights(X)
    scores = tfidf(X, idf) @ tfidf(count_table([query], vocab), idf)[0]
    best = np.argsort(-scores, kind="stable")[:k]
    return [(int(i), float(scores[i])) for i in best if scores[i] > 0]


def fit_centres(T, y):
    classes = np.unique(y)
    return classes, tfidf(np.array([T[y == c].mean(axis=0) for c in classes]), 1)


def classify(T, model):
    classes, C = model
    return classes[(T @ C.T).argmax(axis=1)]
