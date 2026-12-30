# Reference solution for the B3.2 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import math
import re
from collections import Counter


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def train(messages, labels, alpha=1.0):
    classes = sorted(set(labels))
    counts = {c: Counter() for c in classes}
    for text, c in zip(messages, labels):
        counts[c].update(tokenize(text))
    vocab = sorted(set().union(*counts.values()))
    model = {"classes": classes, "vocab": vocab, "log_prior": {}, "log_word": {}}
    for c in classes:
        model["log_prior"][c] = math.log(labels.count(c) / len(labels))
        total = sum(counts[c].values()) + alpha * len(vocab)
        model["log_word"][c] = {w: math.log((counts[c][w] + alpha) / total) for w in vocab}
    return model


def log_scores(model, text):
    words = tokenize(text)
    return {c: model["log_prior"][c] + sum(model["log_word"][c].get(w, 0.0) for w in words)
            for c in model["classes"]}


def probabilities(model, text):
    s = log_scores(model, text)
    top = max(s.values())
    e = {c: math.exp(v - top) for c, v in s.items()}
    return {c: v / sum(e.values()) for c, v in e.items()}


def classify(model, text):
    s = log_scores(model, text)
    return max(s, key=s.get)


def telling_words(model, a, b, k):
    A, B = model["log_word"][a], model["log_word"][b]
    return sorted(model["vocab"], key=lambda w: (round(B[w] - A[w], 9), w))[:k]


def precision_recall(model, messages, labels, threshold):
    flagged = [probabilities(model, m)["spam"] >= threshold for m in messages]
    hits = sum(f and l == "spam" for f, l in zip(flagged, labels))
    precision = hits / sum(flagged) if any(flagged) else 0.0
    return precision, hits / labels.count("spam")
