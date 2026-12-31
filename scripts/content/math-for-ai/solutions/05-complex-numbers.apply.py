# Reference solution for the A7.5 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import math
import numpy as np


def multiply(a, b):
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def divide(a, b):
    size = b[0] ** 2 + b[1] ** 2
    x, y = multiply(a, (b[0], -b[1]))
    return (x / size, y / size)


def to_polar(z):
    return (math.hypot(z[0], z[1]), math.atan2(z[1], z[0]))


def power(z, n):
    r, angle = to_polar(z)
    return (r ** n * math.cos(n * angle), r ** n * math.sin(n * angle))


def rotate(points, angle, centre=(0.0, 0.0)):
    points = np.asarray(points, dtype=float)
    z = (points[:, 0] - centre[0]) + 1j * (points[:, 1] - centre[1])
    z = z * np.exp(1j * angle)
    return np.column_stack([z.real + centre[0], z.imag + centre[1]])


def roots_of_unity(n):
    return np.exp(2j * np.pi * np.arange(n) / n)


def behaviour(M, tolerance=1e-9):
    values = np.linalg.eigvals(np.asarray(M, dtype=float))
    size = np.abs(values).max()
    kind = "grows" if size > 1 + tolerance else "shrinks" if size < 1 - tolerance else "stays"
    return kind, bool(np.abs(values.imag).max() > tolerance)


def frequencies(d, base=10000.0):
    return base ** (-np.arange(0, d, 2) / d)


def rope(x, positions, base=10000.0):
    x = np.asarray(x, dtype=float)
    z = x[:, 0::2] + 1j * x[:, 1::2]
    z = z * np.exp(1j * np.outer(positions, frequencies(x.shape[1], base)))
    result = np.empty_like(x)
    result[:, 0::2], result[:, 1::2] = z.real, z.imag
    return result


def scores(queries, keys, start=0):
    return rope(queries, start + np.arange(len(queries))) @ rope(keys, start + np.arange(len(keys))).T
