import numpy as np


def layer_norm(X, gamma, beta, eps=1e-5):
    mu, var = X.mean(axis=-1, keepdims=True), X.var(axis=-1, keepdims=True)
    return gamma * (X - mu) / np.sqrt(var + eps) + beta


def group_norm(X, groups, gamma, beta, eps=1e-5):
    B, n = X.shape
    G = X.reshape(B, groups, n // groups)
    G = (G - G.mean(axis=-1, keepdims=True)) / np.sqrt(G.var(axis=-1, keepdims=True) + eps)
    return gamma * G.reshape(B, n) + beta


class RMSNorm:
    def __init__(self, n, eps=1e-6):
        self.gamma, self.eps = np.ones(n), eps

    def forward(self, X):
        self.X = X
        self.r = np.sqrt((X ** 2).mean(axis=-1, keepdims=True) + self.eps)
        return self.gamma * X / self.r

    def backward(self, blame):
        X, r = self.X, self.r
        d_gamma = (blame * X / r).reshape(-1, X.shape[-1]).sum(axis=0)
        D = blame * self.gamma
        back = (D - X * (X * D).mean(axis=-1, keepdims=True) / r ** 2) / r
        return back, d_gamma


def rms(X):
    X = np.asarray(X)
    return X / np.sqrt((X ** 2).mean(axis=-1, keepdims=True) + 1e-6)


def stack(X, blocks, place):
    sizes = []
    for W1, W2 in blocks:
        f = lambda Z: np.maximum(0, Z @ W1) @ W2
        if place == "pre":
            X = X + f(rms(X))
        elif place == "post":
            X = rms(X + f(X))
        else:
            X = X + f(X)
        sizes.append(float(np.sqrt((X ** 2).mean())))
    return (rms(X) if place == "pre" else X), sizes
