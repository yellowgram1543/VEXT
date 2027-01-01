import numpy as np


class Param:
    def __init__(self, value, decay=True):
        self.value, self.slope, self.decay = np.array(value, float), np.zeros(np.shape(value)), decay


class Layer:
    training = True

    def params(self):
        return []

    def children(self):
        return []

    def train(self, on=True):
        self.training = on
        for c in self.children():
            c.train(on)


class Linear(Layer):
    def __init__(self, rng, a, b, scale=1.0):
        self.W = Param(scale * (2 / a) ** 0.5 * rng.normal(size=(a, b)))
        self.b = Param(np.zeros(b), decay=False)

    def params(self):
        return [self.W, self.b]

    def forward(self, X):
        self.X = X
        return X @ self.W.value + self.b.value

    def backward(self, D):
        self.W.slope += self.X.T @ D
        self.b.slope += D.sum(axis=0)
        return D @ self.W.value.T


class ReLU(Layer):
    def forward(self, X):
        self.on = X > 0
        return X * self.on

    def backward(self, D):
        return D * self.on


class Dropout(Layer):
    def __init__(self, rng, p):
        self.rng, self.p = rng, p

    def forward(self, X):
        self.mask = (self.rng.random(X.shape) >= self.p) / (1 - self.p) if self.training else 1.0
        return X * self.mask

    def backward(self, D):
        return D * self.mask


class LayerNorm(Layer):
    def __init__(self, n):
        self.g, self.b = Param(np.ones(n), decay=False), Param(np.zeros(n), decay=False)

    def params(self):
        return [self.g, self.b]

    def forward(self, X):
        C = X - X.mean(axis=1, keepdims=True)
        self.s = np.sqrt((C ** 2).mean(axis=1, keepdims=True) + 1e-5)
        self.Z = C / self.s
        return self.Z * self.g.value + self.b.value

    def backward(self, D):
        self.g.slope += (D * self.Z).sum(axis=0)
        self.b.slope += D.sum(axis=0)
        D = D * self.g.value
        return (D - D.mean(axis=1, keepdims=True) - self.Z * (D * self.Z).mean(axis=1, keepdims=True)) / self.s


class Sequential(Layer):
    def __init__(self, *layers):
        self.layers = list(layers)

    def children(self):
        return self.layers

    def params(self):
        return [p for l in self.layers for p in l.params()]

    def forward(self, X):
        for l in self.layers:
            X = l.forward(X)
        return X

    def backward(self, D):
        for l in reversed(self.layers):
            D = l.backward(D)
        return D


class Residual(Layer):
    def __init__(self, inner):
        self.inner = inner

    def children(self):
        return [self.inner]

    def params(self):
        return self.inner.params()

    def forward(self, X):
        return X + self.inner.forward(X)

    def backward(self, D):
        return D + self.inner.backward(D)


def cross_entropy(S, y):
    S = S - S.max(axis=1, keepdims=True)
    P = np.exp(S)
    P /= P.sum(axis=1, keepdims=True)
    loss = float(-np.log(P[np.arange(len(y)), y] + 1e-12).mean())
    P[np.arange(len(y)), y] -= 1
    return loss, P / len(y)


class AdamW:
    def __init__(self, params, rate=0.001, decay=0.01, b1=0.9, b2=0.999, eps=1e-8):
        self.params, self.rate, self.decay, self.b1, self.b2, self.eps, self.t = list(params), rate, decay, b1, b2, eps, 0
        self.m = [np.zeros_like(p.value) for p in self.params]
        self.v = [np.zeros_like(p.value) for p in self.params]

    def zero(self):
        for p in self.params:
            p.slope[...] = 0

    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * p.slope
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * p.slope ** 2
            m, v = self.m[i] / (1 - self.b1 ** self.t), self.v[i] / (1 - self.b2 ** self.t)
            if p.decay:
                p.value -= self.rate * self.decay * p.value
            p.value -= self.rate * m / (np.sqrt(v) + self.eps)


def evaluate(net, X, y):
    net.train(False)
    S = net.forward(X)
    net.train(True)
    return cross_entropy(S, y)[0], float((S.argmax(axis=1) == y).mean())


def fit(net, opt, train, val, epochs=10, batch=64, schedule=None, patience=3, seed=0):
    (X, y), rng, history = train, np.random.default_rng(seed), []
    steps, top, t = epochs * -(-len(y) // batch), opt.rate, 0
    best, kept, bad = np.inf, [p.value.copy() for p in net.params()], 0
    for epoch in range(epochs):
        order, total = rng.permutation(len(y)), 0.0
        for a in range(0, len(y), batch):
            j = order[a:a + batch]
            if schedule:
                opt.rate = top * schedule(t / steps)
            opt.zero()
            loss, D = cross_entropy(net.forward(X[j]), y[j])
            net.backward(D)
            opt.step()
            total, t = total + loss * len(j), t + 1
        new, right = evaluate(net, *val)
        history.append((total / len(y), new, right))
        if new < best:
            best, kept, bad = new, [p.value.copy() for p in net.params()], 0
        else:
            bad += 1
            if bad >= patience:
                break
    for p, v in zip(net.params(), kept):
        p.value[...] = v
    opt.rate = top
    return history
