# Reference solution for the A5.3 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import math


def binomial_pmf(k, n, p):
    if k < 0 or k > n:
        return 0.0
    return math.comb(n, k) * p**k * (1 - p) ** (n - k)


def poisson_pmf(k, lam):
    if k < 0:
        return 0.0
    return math.exp(k * math.log(lam) - lam - math.lgamma(k + 1))


def log_likelihood(counts, pmf):
    return sum(math.log(pmf(k)) for k in counts)


def compare_models(counts, n):
    mean = sum(counts) / len(counts)
    b = log_likelihood(counts, lambda k: binomial_pmf(k, n, mean / n))
    q = log_likelihood(counts, lambda k: poisson_pmf(k, mean))
    return {"binomial": b, "poisson": q, "better": "binomial" if b > q else "poisson"}


def cups_needed(lam, risk=0.05):
    cups, covered = 0, poisson_pmf(0, lam)
    while 1 - covered > risk:
        cups += 1
        covered += poisson_pmf(cups, lam)
    return cups
