# Reference solution for the A5.11 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def entropy(p):
    return cross_entropy(p, p)


def cross_entropy(p, q):
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    used = p > 0
    if np.any(q[used] == 0):
        return float("inf")
    return float(-np.sum(p[used] * np.log2(q[used])) + 0.0)


def kl(p, q):
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    used = p > 0
    if np.any(q[used] == 0):
        return float("inf")
    return float(np.sum(p[used] * np.log2(p[used] / q[used])))


def cross_entropy_loss(logits, labels):
    logits = np.asarray(logits, dtype=float)
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_q = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return float(-log_q[np.arange(len(labels)), labels].mean())


def information_gain(xs, ys):
    xs, ys = list(xs), list(ys)
    values, classes = sorted(set(xs)), sorted(set(ys))
    joint = np.array([[sum(x == v and y == c for x, y in zip(xs, ys)) for c in classes] for v in values]) / len(xs)
    return kl(joint, np.outer(joint.sum(axis=1), joint.sum(axis=0)))
