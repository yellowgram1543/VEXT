import numpy as np


class BatchNorm:
    def __init__(self, n, momentum=0.1, eps=1e-5):
        self.gamma, self.beta = np.ones(n), np.zeros(n)
        self.mean, self.var = np.zeros(n), np.ones(n)
        self.momentum, self.eps = momentum, eps

    def forward(self, Z, training):
        if not training:
            return self.gamma * (Z - self.mean) / np.sqrt(self.var + self.eps) + self.beta
        mu, var = Z.mean(axis=0), Z.var(axis=0)
        m = self.momentum
        self.mean = (1 - m) * self.mean + m * mu
        self.var = (1 - m) * self.var + m * var
        self.root = np.sqrt(var + self.eps)
        self.Z_hat = (Z - mu) / self.root
        return self.gamma * self.Z_hat + self.beta

    def backward(self, blame):
        d_gamma, d_beta = (blame * self.Z_hat).sum(axis=0), blame.sum(axis=0)
        D = blame * self.gamma
        back = (D - D.mean(axis=0) - self.Z_hat * (D * self.Z_hat).mean(axis=0)) / self.root
        return back, d_gamma, d_beta


def fuse(W, b, norm):
    scale = norm.gamma / np.sqrt(norm.var + norm.eps)
    return W * scale, (b - norm.mean) * scale + norm.beta
