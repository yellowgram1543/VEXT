"""
A small laboratory for the measured tables in module C2 (needs torch and scikit-learn).
The chapters' own code is NumPy and runs in the browser. This file is only used to produce the numbers in the tables.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)


def digits(n=1200):
    """Small pictures of digits: n for training, 597 for testing."""
    from sklearn.datasets import load_digits

    X, y = load_digits(return_X_y=True)
    X, y = torch.tensor((X - X.mean()) / X.std(), dtype=torch.float32), torch.tensor(y)
    p = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
    return X[p[:n]], y[p[:n]], X[p[1200:]], y[p[1200:]]


def he(net):
    for m in net.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)
    return net


def mlp(width=64, depth=2, start="he", act=nn.ReLU, norm=None, drop=0.0, inputs=64, classes=10):
    parts, a = [], inputs
    for _ in range(depth):
        parts.append(nn.Linear(a, width))
        if norm:
            parts.append(norm(width))
        parts.append(act())
        if drop:
            parts.append(nn.Dropout(drop))
        a = width
    net = nn.Sequential(*parts, nn.Linear(a, classes))
    return he(net) if start == "he" else net


def run(net, opt, data, epochs, batch=32, sched=None, clip=None, seed=0):
    """Trains and returns (training loss per epoch, accuracy on new pictures per epoch). sched(step, all steps) -> factor."""
    X, y, Xt, yt = data
    torch.manual_seed(1000 + seed)
    base = [g["lr"] for g in opt.param_groups]
    steps, t, L, A = epochs * math.ceil(len(X) / batch), 0, [], []
    for _ in range(epochs):
        total = 0.0
        net.train()
        for j in torch.randperm(len(X)).split(batch):
            if sched:
                for g, b in zip(opt.param_groups, base):
                    g["lr"] = b * sched(t, steps)
            loss = F.cross_entropy(net(X[j]), y[j])
            if not torch.isfinite(loss) or loss > 1e4:
                return [float("inf")] * epochs, [0.1] * epochs
            opt.zero_grad()
            loss.backward()
            if clip:
                nn.utils.clip_grad_norm_(net.parameters(), clip)
            opt.step()
            total += loss.item() * len(j)
            t += 1
        net.eval()
        with torch.no_grad():
            A.append((net(Xt).argmax(1) == yt).float().mean().item())
        L.append(total / len(X))
    return L, A


def race(make, opt, data, epochs, rates, seeds=3, **kw):
    """The best learning rate (by the training loss at the end), with its mean curves."""
    best = None
    for lr in rates:
        out = []
        for s in range(seeds):
            torch.manual_seed(s)
            net = make()
            out.append(run(net, opt(net.parameters(), lr), data, epochs, seed=s, **kw))
        L, A = np.mean([o[0] for o in out], 0), np.mean([o[1] for o in out], 0)
        if best is None or L[-1] < best[1][-1]:
            best = (lr, L, A)
    return best


SGD = lambda p, lr: torch.optim.SGD(p, lr=lr)
MOMENTUM = lambda p, lr: torch.optim.SGD(p, lr=lr, momentum=0.9)
ADAGRAD = lambda p, lr: torch.optim.Adagrad(p, lr=lr)
RMSPROP = lambda p, lr: torch.optim.RMSprop(p, lr=lr, alpha=0.99)
ADAM = lambda p, lr: torch.optim.Adam(p, lr=lr)
ADAMW = lambda p, lr: torch.optim.AdamW(p, lr=lr, weight_decay=0.01)
