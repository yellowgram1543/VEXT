# Reference solution for the A7.6 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def dft(x):
    n = len(x)
    t = np.arange(n)
    return np.exp(-2j * np.pi * np.outer(t, t) / n) @ np.asarray(x)


def inverse(X):
    return np.conj(dft(np.conj(X))) / len(X)


def rhythms(x, count):
    n = len(x)
    strength = np.abs(dft(np.asarray(x, dtype=float) - np.mean(x)))[:n // 2 + 1] * 2 / n
    if n % 2 == 0:
        strength[-1] /= 2
    best = [k for k in np.argsort(-strength, kind="stable") if k > 0][:count]
    return [(float(n / k), float(strength[k])) for k in best]


def fft(x):
    x = np.asarray(x, dtype=complex)
    n = len(x)
    if n == 1:
        return x
    if n % 2:
        raise ValueError("the length must be a power of two")
    even, odd = fft(x[0::2]), fft(x[1::2])
    turned = np.exp(-2j * np.pi * np.arange(n // 2) / n) * odd
    return np.concatenate([even + turned, even - turned])


def convolve(a, b):
    length = len(a) + len(b) - 1
    size = 1
    while size < length:
        size *= 2
    pad = lambda v: np.concatenate([v, np.zeros(size - len(v))])
    product = fft(pad(a)) * fft(pad(b))
    return (np.conj(fft(np.conj(product))) / size).real[:length]


def smooth(x, keep):
    n = len(x)
    X = dft(x)
    k = np.minimum(np.arange(n), n - np.arange(n))
    X[k > keep] = 0
    return inverse(X).real


def apparent(frequency, rate):
    f = frequency % rate
    return min(f, rate - f)


def window(n):
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)


def fourier_features(x, count):
    x = np.asarray(x, dtype=float)
    columns = [np.ones_like(x)]
    for k in range(1, count + 1):
        columns += [np.cos(2 * np.pi * k * x), np.sin(2 * np.pi * k * x)]
    return np.column_stack(columns)
