# Reference solution for the B1.6 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def confusion(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    tp = int(np.sum((y == 1) & (pred == 1)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    return tp, fp, fn, tn


def precision_recall_f1(y, pred):
    tp, fp, fn, _ = confusion(y, pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    return precision, recall, f1


def roc_points(y, scores):
    y, scores = np.asarray(y), np.asarray(scores, dtype=float)
    points = [(0.0, 0.0)]
    for t in np.unique(scores)[::-1]:
        tp, fp, fn, tn = confusion(y, (scores >= t).astype(int))
        points.append((fp / (fp + tn), tp / (tp + fn)))
    return points


def auc(points):
    return sum((x1 - x0) * (y0 + y1) / 2 for (x0, y0), (x1, y1) in zip(points, points[1:]))


def auc_pairs(y, scores):
    y, scores = np.asarray(y), np.asarray(scores, dtype=float)
    diff = scores[y == 1][:, None] - scores[y == 0][None, :]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0)))


def best_threshold(y, scores, cost_fp, cost_fn):
    scores = np.asarray(scores, dtype=float)
    best = None
    for t in [np.inf] + list(np.unique(scores)[::-1]):
        _, fp, fn, _ = confusion(y, (scores >= t).astype(int))
        cost = fp * cost_fp + fn * cost_fn
        if best is None or cost < best[1]:
            best = (float(t), cost)
    return best
