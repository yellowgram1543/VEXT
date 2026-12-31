# Reference solution for the C1.8 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def step(net, slopes, rate):
    return [(W - rate * dW, b - rate * db) for (W, b), (dW, db) in zip(net, slopes)]


def accuracy(net, X, y):
    return float(np.mean(forward(X, net)[-1].argmax(axis=1) == y))


def batches(n, size, rng):
    order = rng.permutation(n)
    return [order[i:i + size] for i in range(0, n, size)]


def train(net, X, y, epochs, size, rate, rng):
    losses = []
    for _ in range(epochs):
        for i in batches(len(X), size, rng):
            net = step(net, backward(net, X[i], y[i]), rate)
        losses.append(loss(net, X, y))
    return net, losses


def forward(X, net):
    kept = [X]
    for i, (W, b) in enumerate(net):
        Z = kept[-1] @ W.T + b
        kept.append(Z if i == len(net) - 1 else np.maximum(0, Z))
    return kept


def first_blame(S, y):
    T = S - S.max(axis=1, keepdims=True)
    log_p = T - np.log(np.exp(T).sum(axis=1, keepdims=True))
    D = np.exp(log_p)
    D[np.arange(len(y)), y] -= 1
    return float(-log_p[np.arange(len(y)), y].mean()), D / len(y)


def loss(net, X, y):
    return first_blame(forward(X, net)[-1], y)[0]


def backward(net, X, y):
    kept = forward(X, net)
    D, slopes = first_blame(kept[-1], y)[1], []
    for i in range(len(net) - 1, -1, -1):
        slopes.append((D.T @ kept[i], D.sum(axis=0)))
        D = (D @ net[i][0]) * (kept[i] > 0)
    return slopes[::-1]


def make_net(sizes, seed=0):
    rng = np.random.default_rng(seed)
    return [(rng.normal(size=(b, a)) * (2 / a) ** 0.5, np.zeros(b)) for a, b in zip(sizes, sizes[1:])]


SIGNS = np.array([[c == "#" for c in s] for s in (
    "..#..,..#..,#####,..#..,..#..".replace(",", ""),       # 0: plus
    "#...#,.#.#.,..#..,.#.#.,#...#".replace(",", ""),       # 1: times
    ".###.,#...#,#...#,#...#,.###.".replace(",", ""),       # 2: ring
    "#....,#....,#....,#....,#####".replace(",", ""))], dtype=float)   # 3: corner


def pictures(n, seed, noise=0.5):
    # n noisy pictures with 5 x 5 pixels, and their right classes
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 4, n)
    return SIGNS[y] + rng.normal(0, noise, (n, 25)), y
