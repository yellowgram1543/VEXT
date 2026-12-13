# Reference solution for the A2.3 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np

MENU = [
    "ginger chai with milk",
    "cold coffee with ice cream",
    "masala chai masala chai masala chai with ginger and cardamom",
    "lemon tea with honey and ginger",
]


def build_vocab(docs):
    return sorted({w for d in docs for w in d.lower().split()})


def _ip(x, y, A=None):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return float(x @ y) if A is None else float(x @ np.asarray(A, dtype=float) @ y)


def norm(x, A=None):
    return float(np.sqrt(_ip(x, x, A)))


def distance(x, y, A=None):
    return norm(np.asarray(x, dtype=float) - np.asarray(y, dtype=float), A)


def cosine_similarity(x, y):
    nx, ny = norm(x), norm(y)
    if nx == 0 or ny == 0:
        raise ValueError('cosine similarity is undefined for the zero vector')
    return _ip(x, y) / (nx * ny)


def bag_of_words(text, vocab):
    words = text.lower().split()
    return np.array([words.count(v) for v in vocab], dtype=float)


def rank(query, docs):
    vocab = build_vocab(docs)
    q = bag_of_words(query, vocab)
    scores = [cosine_similarity(q, bag_of_words(d, vocab)) for d in docs]
    return sorted(range(len(docs)), key=lambda i: (-scores[i], i))


def nearest_by_distance(query, docs):
    vocab = build_vocab(docs)
    q = bag_of_words(query, vocab)
    return int(np.argmin([distance(q, bag_of_words(d, vocab)) for d in docs]))
