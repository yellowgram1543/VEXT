# Reference solution for the B6.1 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def tidy(text):
    return " ".join(text.lower().split())


def to_km(text):
    text = tidy(text).replace(",", ".")
    if text.endswith("km"):
        return float(text[:-2])
    return float(text[:-1]) / 1000


def fit_scale(values):
    values = np.asarray(values, dtype=float)
    std = values.std()
    return float(values.mean()), float(std) if std > 0 else 1.0


def scale(values, fitted):
    mean, std = fitted
    return (np.asarray(values, dtype=float) - mean) / std


def fit_categories(values):
    return sorted({tidy(v) for v in values})


def one_hot(values, categories):
    return np.array([[float(tidy(v) == c) for c in categories] for v in values])


def circle(values, period):
    angle = 2 * np.pi * np.asarray(values, dtype=float) / period
    return np.column_stack([np.sin(angle), np.cos(angle)])


def fit_prepare(rows):
    return {"km": fit_scale([to_km(r["distance"]) for r in rows]), "areas": fit_categories([r["area"] for r in rows])}


def prepare(rows, fitted):
    km = scale([to_km(r["distance"]) for r in rows], fitted["km"])
    return np.column_stack([km, one_hot([r["area"] for r in rows], fitted["areas"]), circle([r["hour"] for r in rows], 24)])
