import numpy as np


def start(rng, n_in, n_out, kind):
    if kind == "torch":
        limit = n_in ** -0.5
        return rng.uniform(-limit, limit, size=(n_out, n_in))
    variance = {"he": 2 / n_in, "xavier": 2 / (n_in + n_out)}[kind]
    return np.sqrt(variance) * rng.normal(size=(n_out, n_in))


def forward(X, net):
    kept = [X]
    for i, (W, b) in enumerate(net):
        Z = kept[-1] @ W.T + b
        kept.append(Z if i == len(net) - 1 else np.maximum(0, Z))
    return kept


def spreads(X, net):
    return [float(np.sqrt((A ** 2).mean())) for A in forward(X, net)[1:-1]]


def last_bias(y, classes):
    counts = np.bincount(y, minlength=classes) + 1
    return np.log(counts / counts.sum())


def make_net(rng, sizes, kind, y):
    net = [(start(rng, a, b, kind), np.zeros(b)) for a, b in zip(sizes, sizes[1:])]
    net[-1] = (0.1 * net[-1][0], last_bias(y, sizes[-1]))
    return net


def orthogonal(rng, n):
    Q, R = np.linalg.qr(rng.normal(size=(n, n)))
    return Q * np.sign(np.diag(R))


def calibrate(net, X):
    result, A = [], X
    for i, (W, b) in enumerate(net):
        Z = A @ W.T + b
        if i < len(net) - 1:
            scale = Z.std()
            W, b, Z = W / scale, b / scale, Z / scale
        result.append((W, b))
        A = np.maximum(0, Z)
    return result
