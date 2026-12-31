# Reference solution for the C1.7 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def forward(X, net):
    kept = [X]
    for i, (W, b) in enumerate(net):
        Z = kept[-1] @ W.T + b
        kept.append(Z if i == len(net) - 1 else np.maximum(0, Z))
    return kept


def layer_back(D, H_in, W):
    return D.T @ H_in, D.sum(axis=0), D @ W


def backward(net, X, y):
    kept = forward(X, net)
    D = first_blame(kept[-1], y)[1]
    slopes = []
    for i in range(len(net) - 1, -1, -1):
        dW, db, message = layer_back(D, kept[i], net[i][0])
        slopes.append((dW, db))
        D = message * (kept[i] > 0)
    return slopes[::-1]


def first_blame(S, y):
    # given (C1.5): mean cross-entropy, and its slope with respect to every score. The 1/n is already included!
    T = S - S.max(axis=1, keepdims=True)
    log_p = T - np.log(np.exp(T).sum(axis=1, keepdims=True))
    D = np.exp(log_p)
    D[np.arange(len(y)), y] -= 1
    return float(-log_p[np.arange(len(y)), y].mean()), D / len(y)


def make_net(sizes, seed=0):
    # given: random weights
    rng = np.random.default_rng(seed)
    return [(rng.normal(size=(b, a)) * (2 / a) ** 0.5, rng.normal(size=b) * 0.1) for a, b in zip(sizes, sizes[1:])]


def numeric(net, X, y, e=1e-6):
    # given: feels every single slope. Slow, but honest
    def loss():
        return first_blame(forward(X, net)[-1], y)[0]
    slopes = []
    for layer in net:
        pair = []
        for A in layer:
            G = np.zeros_like(A)
            for i in np.ndindex(*A.shape):
                old = A[i]
                A[i] = old + e
                up = loss()
                A[i] = old - e
                G[i] = (up - loss()) / (2 * e)
                A[i] = old
            pair.append(G)
        slopes.append(tuple(pair))
    return slopes
