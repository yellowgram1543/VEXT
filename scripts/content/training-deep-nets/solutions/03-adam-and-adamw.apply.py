import numpy as np


class AdamW:
    def __init__(self, lr=0.001, betas=(0.9, 0.999), eps=1e-8, decay=0.0):
        self.lr, self.betas, self.eps, self.decay = lr, betas, eps, decay
        self.t, self.m, self.v = 0, None, None

    def step(self, params, grads):
        b1, b2 = self.betas
        if self.m is None:
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]
        self.t += 1
        self.m = [b1 * m + (1 - b1) * g for m, g in zip(self.m, grads)]
        self.v = [b2 * v + (1 - b2) * g * g for v, g in zip(self.v, grads)]
        new = []
        for p, m, v in zip(params, self.m, self.v):
            if p.ndim >= 2:
                p = p * (1 - self.lr * self.decay)
            m_hat, v_hat = m / (1 - b1 ** self.t), v / (1 - b2 ** self.t)
            new.append(p - self.lr * m_hat / (np.sqrt(v_hat) + self.eps))
        return new

    def state(self):
        copy = lambda values: None if values is None else [a.copy() for a in values]
        return {"t": self.t, "m": copy(self.m), "v": copy(self.v)}

    def load(self, state):
        copy = lambda values: None if values is None else [a.copy() for a in values]
        self.t, self.m, self.v = state["t"], copy(state["m"]), copy(state["v"])


def update_ratio(old, new):
    return [float(np.sqrt(((b - a) ** 2).mean()) / (np.sqrt((a ** 2).mean()) + 1e-12)) for a, b in zip(old, new) if a.ndim >= 2]


def diagnose(ratios):
    worst = max(ratios)
    if worst > 0.05:
        return "too large"
    if worst < 0.00001:
        return "too small"
    return "fine"
