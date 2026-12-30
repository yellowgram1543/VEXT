# Reference solution for the B3.5 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def gini(y):
    counts = np.unique(y, return_counts=True)[1]
    return 1 - ((counts / len(y)) ** 2).sum()


def best_split(X, y, min_leaf=1):
    best, before = None, gini(y)
    for f in range(X.shape[1]):
        values = np.unique(X[:, f])
        for t in (values[:-1] + values[1:]) / 2:
            left = X[:, f] <= t
            n = left.sum()
            if n < min_leaf or len(y) - n < min_leaf:
                continue
            gain = before - (n * gini(y[left]) + (len(y) - n) * gini(y[~left])) / len(y)
            if gain > (best[2] if best else 0) + 1e-12:
                best = (f, float(t), float(gain))
    return best


def majority(y):
    classes, counts = np.unique(y, return_counts=True)
    return classes[np.argmax(counts)]


def grow(X, y, max_depth, min_leaf=1):
    split = best_split(X, y, min_leaf) if max_depth > 0 else None
    if split is None:
        return {"class": majority(y), "samples": len(y)}
    f, t, _ = split
    left = X[:, f] <= t
    return {"feature": f, "threshold": t,
            "left": grow(X[left], y[left], max_depth - 1, min_leaf),
            "right": grow(X[~left], y[~left], max_depth - 1, min_leaf)}


def predict(tree, X):
    result = []
    for x in X:
        node = tree
        while "class" not in node:
            node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
        result.append(node["class"])
    return np.array(result)


def count_leaves(tree):
    return 1 if "class" in tree else count_leaves(tree["left"]) + count_leaves(tree["right"])


def rules(tree, names, so_far=()):
    if "class" in tree:
        return [(" and ".join(so_far) or "always") + ": " + str(tree["class"])]
    name, t = names[tree["feature"]], format(tree["threshold"], "g")
    return (rules(tree["left"], names, so_far + (f"{name} <= {t}",))
            + rules(tree["right"], names, so_far + (f"{name} > {t}",)))


def best_depth(X, y, X_val, y_val, depths):
    scores = [float(np.mean(predict(grow(X, y, d), X_val) == y_val)) for d in depths]
    return depths[int(np.argmax(scores))], scores
