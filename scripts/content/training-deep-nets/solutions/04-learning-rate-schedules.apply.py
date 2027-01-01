import math

import numpy as np


def warmup_cosine(step, total, peak, warmup, low=0.0):
    if step < warmup:
        return peak * (step + 1) / warmup
    if step >= total:
        return low
    progress = (step - warmup) / (total - warmup)
    return low + (peak - low) * 0.5 * (1 + math.cos(math.pi * progress))


def restarts(step, first, grow, peak, low=0.0):
    length = first
    while step >= length:
        step -= length
        length *= grow
    return low + (peak - low) * 0.5 * (1 + math.cos(math.pi * step / length))


class Plateau:
    def __init__(self, rate, factor=0.1, patience=3, margin=0.001, lowest=1e-6):
        self.rate, self.factor, self.patience, self.margin, self.lowest = rate, factor, patience, margin, lowest
        self.best, self.waiting = float("inf"), 0

    def update(self, loss):
        if loss < self.best - self.margin:
            self.best, self.waiting = loss, 0
        else:
            self.waiting += 1
            if self.waiting > self.patience:
                self.rate = max(self.rate * self.factor, self.lowest)
                self.waiting = 0
        return self.rate


def range_test(step_with, low, high, n):
    rates, losses, best = [], [], float("inf")
    for i in range(n):
        rate = low * (high / low) ** (i / (n - 1))
        loss = step_with(rate)
        if not np.isfinite(loss) or loss > 4 * best:
            break
        rates.append(rate)
        losses.append(loss)
        best = min(best, loss)
    return rates, losses


def suggest(rates, losses, width=5, part=3):
    smooth = [float(np.mean(losses[max(0, i - width + 1):i + 1])) for i in range(len(losses))]
    return rates[int(np.argmin(smooth))] / part
