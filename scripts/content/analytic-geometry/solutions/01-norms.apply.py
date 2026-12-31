# Reference solution for the A2.1 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def distance(a, b, p):
    d = np.abs(a - b)
    if p == 1:
        return float(d.sum())
    if p == 2:
        return float((d ** 2).sum() ** 0.5)
    return float(d.max())


def nearest(query, points, p=2):
    return int(np.argmin([distance(query, row, p) for row in points]))
