# Reference solution for the B3.4 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def linear_kernel(A, B):
    return A @ B.T


def poly_kernel(A, B, degree=3):
    return (A @ B.T + 1) ** degree


def rbf_kernel(A, B, gamma=1.0):
    return np.exp(-gamma * ((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2))


def slack(y, scores):
    return np.maximum(0, 1 - y * scores)


def fit_svm(K, y, C, tol=1e-3, max_steps=20000):
    alpha = np.zeros(len(y))
    E = y.astype(float)
    tiny = 1e-9 * C
    for _ in range(max_steps):
        room, some = alpha < C - tiny, alpha > tiny
        up = np.where(y == 1, room, some)
        down = np.where(y == 1, some, room)
        i = np.argmax(np.where(up, E, -np.inf))
        j = np.argmin(np.where(down, E, np.inf))
        if E[i] - E[j] < tol:
            break
        t = (E[i] - E[j]) / max(K[i, i] + K[j, j] - 2 * K[i, j], 1e-12)
        t = min(t, C - alpha[i] if y[i] == 1 else alpha[i])
        t = min(t, alpha[j] if y[j] == 1 else C - alpha[j])
        alpha[i] += y[i] * t
        alpha[j] -= y[j] * t
        E -= t * (K[i] - K[j])
    return alpha, (E[i] + E[j]) / 2


def scores(K_new, y, alpha, b):
    return K_new @ (alpha * y) + b


def accuracy(K_new, y, alpha, b, y_new):
    return float(np.mean(np.where(scores(K_new, y, alpha, b) >= 0, 1, -1) == y_new))


def best_setting(X, y, X_val, y_val, gammas, Cs):
    best = None
    for g in gammas:
        K, K_val = rbf_kernel(X, X, g), rbf_kernel(X_val, X, g)
        for C in Cs:
            alpha, b = fit_svm(K, y, C)
            a = accuracy(K_val, y, alpha, b, y_val)
            if best is None or a > best[2]:
                best = (g, C, a)
    return best
