from collections import Counter

import numpy as np


def pairs(sentence, window):
    return [(w, sentence[j]) for i, w in enumerate(sentence) for j in range(max(0, i - window), min(len(sentence), i + window + 1)) if j != i]


def noise(counts):
    p = np.asarray(counts, float) ** 0.75
    return p / p.sum()


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def step(W, C, w, c, negatives, lr):
    ids = np.array([c, *negatives])
    truth = np.zeros(len(ids))
    truth[0] = 1
    p = sigmoid(C[ids] @ W[w])
    loss = -np.log(p[0]) - np.log(1 - p[1:]).sum()
    wrong = p - truth
    back = wrong @ C[ids]
    np.add.at(C, ids, -lr * np.outer(wrong, W[w]))
    W[w] -= lr * back
    return float(loss)


def train(sentences, dim, window, k, lr, epochs, rng):
    counts = Counter(w for s in sentences for w in s)
    vocab = sorted(counts)
    ix = {w: i for i, w in enumerate(vocab)}
    p = noise([counts[w] for w in vocab])
    W, C = rng.normal(0, 0.1, (len(vocab), dim)), np.zeros((len(vocab), dim))
    todo = [(ix[a], ix[b]) for s in sentences for a, b in pairs(s, window)]
    losses = []
    for _ in range(epochs):
        draws = rng.choice(len(vocab), size=(len(todo), k), p=p)
        losses.append(float(np.mean([step(W, C, *todo[i], draws[i], lr) for i in rng.permutation(len(todo))])))
    return vocab, W, losses


def nearest(vocab, W, word, n=3):
    V = W / np.linalg.norm(W, axis=1, keepdims=True)
    s = V @ V[vocab.index(word)]
    return [vocab[i] for i in np.argsort(-s) if vocab[i] != word][:n]
