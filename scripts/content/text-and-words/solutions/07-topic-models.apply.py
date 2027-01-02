import math

import numpy as np


def chances(doc_row, word_col, totals, a, b, V):
    p = (doc_row + a) * (word_col + b) / (totals + b * V)
    return p / p.sum()


def lda(docs, K, rounds, a, b, rng):
    vocab = sorted({w for d in docs for w in d})
    index = {w: i for i, w in enumerate(vocab)}
    N, M = np.zeros((len(docs), K)), np.zeros((K, len(vocab)))
    topic = [list(rng.integers(K, size=len(d))) for d in docs]
    for d, doc in enumerate(docs):
        for w, k in zip(doc, topic[d]):
            N[d, k] += 1
            M[k, index[w]] += 1
    for _ in range(rounds):
        for d, doc in enumerate(docs):
            for i, w in enumerate(doc):
                k, v = topic[d][i], index[w]
                N[d, k] -= 1
                M[k, v] -= 1
                k = rng.choice(K, p=chances(N[d], M[:, v], M.sum(axis=1), a, b, len(vocab)))
                topic[d][i] = k
                N[d, k] += 1
                M[k, v] += 1
    return vocab, N, M


def top(vocab, row, n):
    return [vocab[i] for i in np.argsort(-np.asarray(row), kind="stable")[:n]]


def npmi(a, b, docs):
    n = len(docs)
    pa, pb = sum(a in d for d in docs) / n, sum(b in d for d in docs) / n
    both = sum(a in d and b in d for d in docs) / n
    if both == 0:
        return -1.0
    if both == 1:
        return 1.0
    return math.log(both / (pa * pb)) / -math.log(both)


def coherence(words, docs):
    pairs = [(a, b) for i, a in enumerate(words) for b in words[:i]]
    return sum(npmi(a, b, docs) for a, b in pairs) / len(pairs)


def nmf(X, K, rounds, rng):
    W, H = rng.random((X.shape[0], K)) + 0.1, rng.random((K, X.shape[1])) + 0.1
    errors = []
    for _ in range(rounds):
        H *= (W.T @ X) / (W.T @ W @ H + 1e-12)
        W *= (X @ H.T) / (W @ H @ H.T + 1e-12)
        errors.append(float(((X - W @ H) ** 2).sum()))
    return W, H, errors
