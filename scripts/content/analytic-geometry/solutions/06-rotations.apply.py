# Reference solution for the A2.6 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np

MENU = np.array([[0, 0], [4, 0], [4, 3], [0, 3], [1, 1], [3, 1], [2, 2.5]], dtype=float)


def rotation_2d(deg):
    t = np.radians(deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def rotate(points, deg, center=None):
    P = np.asarray(points, dtype=float)
    c = np.zeros(P.shape[1]) if center is None else np.asarray(center, dtype=float)
    return (P - c) @ rotation_2d(deg).T + c


def pairwise_distances(points):
    P = np.asarray(points, dtype=float)
    return np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)


def rotation_3d(axis, deg):
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    if axis == 'x':
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 'y':
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    if axis == 'z':
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    raise ValueError(axis)


def estimate_rotation(src, dst):
    a = np.asarray(src, dtype=float); b = np.asarray(dst, dtype=float)
    a = a - a.mean(axis=0); b = b - b.mean(axis=0)
    cross = np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    return float(np.degrees(np.arctan2(cross, np.sum(a * b))))


def straighten(photo, reference):
    photo = np.asarray(photo, dtype=float)
    return rotate(photo, -estimate_rotation(reference, photo), center=photo.mean(axis=0))
