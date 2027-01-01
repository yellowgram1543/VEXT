import numpy as np


class Block:
    def __init__(self, rng, n, zero=True):
        self.W1 = (2 / n) ** 0.5 * rng.normal(size=(n, n))
        self.W2 = np.zeros((n, n)) if zero else (1 / n) ** 0.5 * rng.normal(size=(n, n))

    def forward(self, X):
        self.X = X
        self.H = np.maximum(0, X @ self.W1)
        return X + self.H @ self.W2

    def backward(self, blame):
        self.d2 = self.H.T @ blame
        inner = (blame @ self.W2.T) * (self.H > 0)
        self.d1 = self.X.T @ inner
        return blame + inner @ self.W1.T


class ResNet:
    def __init__(self, rng, inputs, n, depth, classes, zero=True):
        self.start = (2 / inputs) ** 0.5 * rng.normal(size=(inputs, n))
        self.blocks = [Block(rng, n, zero) for _ in range(depth)]
        self.end = 0.1 * (1 / n) ** 0.5 * rng.normal(size=(n, classes))

    def forward(self, X, skip=()):
        self.X = X
        A = X @ self.start
        for i, block in enumerate(self.blocks):
            if i not in skip:
                A = block.forward(A)
        self.A = A
        return A @ self.end

    def step(self, X, y, rate):
        S = self.forward(X)
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        loss = float(-np.log(P[np.arange(len(y)), y] + 1e-12).mean())
        P[np.arange(len(y)), y] -= 1
        D = P / len(y)
        d_end = self.A.T @ D
        D = D @ self.end.T
        for block in self.blocks[::-1]:
            D = block.backward(D)
        self.end = self.end - rate * d_end
        for block in self.blocks:
            block.W1, block.W2 = block.W1 - rate * block.d1, block.W2 - rate * block.d2
        self.start = self.start - rate * self.X.T @ D
        return loss


def paths(depth):
    row = [1]
    for _ in range(depth):
        row = [a + b for a, b in zip([0] + row, row + [0])]
    return row
