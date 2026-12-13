# Reference solution for the A3.6 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def make_sign(n=32):
    # A synthetic "stall sign": gradient, banner, round cup, diagonal steam, wavy border
    y, x = np.mgrid[0:n, 0:n] / (n - 1)
    img = 0.3 + 0.4 * x
    img[(y > 0.18) & (y < 0.32) & (x > 0.1) & (x < 0.9)] = 1.0
    img[(x - 0.3) ** 2 + (y - 0.62) ** 2 < 0.03] = 0.05
    img[np.abs((x - 0.55) - (y - 0.45)) < 0.06] = 0.85
    img[(y > 0.88)] += 0.15 * np.sin(6 * np.pi * x[(y > 0.88)])
    return img


def rank_k(A, k):
    U, s, Vt = np.linalg.svd(np.asarray(A, dtype=float), full_matrices=False)
    return U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]


def storage(m, n, k):
    return k * (m + n + 1)


def choose_k(s, energy=0.99):
    s = np.asarray(s, dtype=float)
    frac = np.cumsum(s ** 2) / np.sum(s ** 2)
    return int(np.searchsorted(frac, energy - 1e-12) + 1)


def compress(img, energy=0.99):
    s = np.linalg.svd(img, compute_uv=False)
    k = choose_k(s, energy)
    m, n = img.shape
    return rank_k(img, k), k, storage(m, n, k) / (m * n)


def error_curve(A):
    s = np.linalg.svd(np.asarray(A, dtype=float), compute_uv=False)
    r = int(np.sum(s > 1e-12 * s[0]))
    total = np.sum(s ** 2)
    return [float(np.sqrt(np.sum(s[k:r] ** 2) / total)) for k in range(r + 1)]


def denoise(noisy, k):
    return rank_k(noisy, k)
