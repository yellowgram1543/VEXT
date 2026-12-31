# Reference solution for the A7.8 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def walks(rng, walkers, steps):
    jumps = rng.choice([-1, 1], size=(walkers, steps))
    return np.concatenate([np.zeros((walkers, 1)), np.cumsum(jumps, axis=1)], axis=1)


def after(P, start, days):
    p = np.asarray(start, dtype=float)
    for _ in range(days):
        p = p @ P
    return p


def stationary(P):
    n = len(P)
    equations = np.vstack([P.T - np.eye(n), np.ones(n)])
    return np.linalg.lstsq(equations, np.r_[np.zeros(n), 1], rcond=None)[0]


def mixing(P, limit=0.25):
    goal = stationary(P)
    now, days = np.eye(len(P)), 0
    while np.abs(now - goal).sum(axis=1).max() / 2 > limit:
        now, days = now @ P, days + 1
    return days


def learn(words, order=1):
    model = {}
    for i in range(len(words) - order):
        state, following = tuple(words[i:i + order]), words[i + order]
        counts = model.setdefault(state, {})
        counts[following] = counts.get(following, 0) + 1
    return model


def probability(model, sentence, order=1):
    p = 1.0
    for i in range(len(sentence) - order):
        counts = model.get(tuple(sentence[i:i + order]), {})
        p *= counts.get(sentence[i + order], 0) / max(sum(counts.values()), 1)
    return p


def write(model, start, length, rng, order=1):
    text = list(start)
    while len(text) < length:
        counts = model.get(tuple(text[-order:]))
        if not counts:
            break
        weights = np.array(list(counts.values()), dtype=float)
        text.append(list(counts)[rng.choice(len(weights), p=weights / weights.sum())])
    return text


def signal_left(betas):
    return np.cumprod(1 - np.asarray(betas))


def add_noise(x0, left, noise):
    return np.sqrt(left) * x0 + np.sqrt(1 - left) * noise


def remove_noise(x, left, noise):
    return (x - np.sqrt(1 - left) * noise) / np.sqrt(left)


def backwards(x, betas, score, rng):
    left = signal_left(betas)
    for t in range(len(betas) - 1, -1, -1):
        x = (x + betas[t] * score(x, left[t])) / np.sqrt(1 - betas[t])
        if t > 0:
            x = x + np.sqrt(betas[t]) * rng.normal(size=x.shape)
    return x
