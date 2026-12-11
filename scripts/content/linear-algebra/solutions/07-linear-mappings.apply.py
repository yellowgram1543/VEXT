# Reference solution for the A1.7 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np

LOGO = [(0, 0), (2, 0), (2, -1), (4, 1), (2, 3), (2, 2), (0, 2)]


def matrix_from_images(img_e1, img_e2):
    return np.column_stack([img_e1, img_e2]).astype(float)


def transform(points, A):
    P = np.asarray(points, dtype=float)
    return [tuple(row) for row in P @ np.asarray(A, dtype=float).T]


def rotation(deg):
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s], [s, c]])


def scaling(sx, sy):
    return np.array([[sx, 0.0], [0.0, sy]])


def shear(k):
    return np.array([[1.0, k], [0.0, 1.0]])


def compose(*mats):
    result = np.eye(2)
    for A in mats:
        result = np.asarray(A, dtype=float) @ result
    return result


def area(points):
    s = 0.0
    for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]):
        s += x1 * y2 - x2 * y1
    return abs(s) / 2


def undo(A):
    A = np.asarray(A, dtype=float)
    det = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
    if abs(det) < 1e-12:
        raise ValueError('this map squashes the plane and cannot be undone')
    return np.array([[A[1, 1], -A[0, 1]], [-A[1, 0], A[0, 0]]]) / det
