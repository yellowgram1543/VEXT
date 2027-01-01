import numpy as np


class SGD:
    def __init__(self, lr, beta=0.0, nesterov=False):
        self.lr, self.beta, self.nesterov, self.v = lr, beta, nesterov, None

    def step(self, params, grads):
        if self.v is None:
            self.v = [np.zeros_like(p) for p in params]
        new = []
        for i, (p, g) in enumerate(zip(params, grads)):
            self.v[i] = self.beta * self.v[i] + g
            move = g + self.beta * self.v[i] if self.nesterov else self.v[i]
            new.append(p - self.lr * move)
        return new


class AdaGrad:
    def __init__(self, lr, eps=1e-8):
        self.lr, self.eps, self.s = lr, eps, None

    def step(self, params, grads):
        if self.s is None:
            self.s = [np.zeros_like(p) for p in params]
        self.s = [s + g ** 2 for s, g in zip(self.s, grads)]
        return [p - self.lr * g / (np.sqrt(s) + self.eps) for p, g, s in zip(params, grads, self.s)]


class RMSProp:
    def __init__(self, lr, rho=0.9, eps=1e-8):
        self.lr, self.rho, self.eps, self.s = lr, rho, eps, None

    def step(self, params, grads):
        if self.s is None:
            self.s = [np.zeros_like(p) for p in params]
        self.s = [self.rho * s + (1 - self.rho) * g ** 2 for s, g in zip(self.s, grads)]
        return [p - self.lr * g / (np.sqrt(s) + self.eps) for p, g, s in zip(params, grads, self.s)]


def best_rate(make, rates, run):
    best = (None, float("inf"))
    for lr in rates:
        loss = run(make(lr))
        if np.isfinite(loss) and loss < best[1]:
            best = (lr, loss)
    return best
