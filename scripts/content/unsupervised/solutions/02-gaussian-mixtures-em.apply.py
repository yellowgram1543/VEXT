# Reference solution for the B5.2 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def log_parts(x, w, mu, sigma):
    z = (x[:, None] - mu) / sigma
    return np.log(w) - 0.5 * z ** 2 - np.log(sigma) - 0.5 * np.log(2 * np.pi)


def e_step(x, w, mu, sigma):
    L = log_parts(x, w, mu, sigma)
    P = np.exp(L - L.max(axis=1, keepdims=True))
    return P / P.sum(axis=1, keepdims=True)


def log_likelihood(x, w, mu, sigma):
    L = log_parts(x, w, mu, sigma)
    top = L.max(axis=1)
    return float((top + np.log(np.exp(L - top[:, None]).sum(axis=1))).sum())


def m_step(x, R, floor=1e-2):
    n = R.sum(axis=0)
    mu = R.T @ x / n
    var = (R * (x[:, None] - mu) ** 2).sum(axis=0) / n
    return n / len(x), mu, np.maximum(np.sqrt(var), floor)


def em(x, k, max_steps=1000, tol=1e-6):
    w, mu, sigma = np.full(k, 1 / k), np.quantile(x, (np.arange(k) + 0.5) / k), np.full(k, x.std())
    history = [log_likelihood(x, w, mu, sigma)]
    for _ in range(max_steps):
        w, mu, sigma = m_step(x, e_step(x, w, mu, sigma))
        history.append(log_likelihood(x, w, mu, sigma))
        if history[-1] - history[-2] < tol:
            break
    return w, mu, sigma, history


def sample(n, w, mu, sigma, rng):
    group = rng.choice(len(w), n, p=w)
    return rng.normal(np.asarray(mu)[group], np.asarray(sigma)[group])


def bic(x, k):
    return (3 * k - 1) * np.log(len(x)) - 2 * em(x, k)[3][-1]


def choose_k(x, ks):
    values = [float(bic(x, k)) for k in ks]
    return list(ks)[int(np.argmin(values))], values
