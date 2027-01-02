import math
import re
from collections import Counter

NEGATORS = {"not", "no", "never", "nothing", "nobody", "hardly", "without"}


def words(text):
    out, turned = [], False
    for t in re.findall(r"[a-z]+(?:'[a-z]+)*|[.,;:!?]", text.lower()):
        if t in ".,;:!?":
            turned = False
            continue
        if t == "but":
            turned = False
        negator = t in NEGATORS or t.endswith("n't")
        out.append("NOT_" + t if turned and not negator else t)
        turned = turned or negator
    return out


class Opinion:
    def __init__(self, texts, labels, marking=True):
        self.marking = marking
        self.count = {"pos": Counter(), "neg": Counter()}
        for t, y in zip(texts, labels):
            self.count[y].update(self.split(t))
        self.vocab = set(self.count["pos"]) | set(self.count["neg"])
        self.prior = math.log(labels.count("pos") / labels.count("neg"))

    def split(self, text):
        w = words(text)
        return w if self.marking else [x.removeprefix("NOT_") for x in w]

    def weight(self, w):
        if w not in self.vocab:
            return 0.0
        p, n = self.count["pos"], self.count["neg"]
        V = len(self.vocab)
        return math.log((p[w] + 1) / (sum(p.values()) + V)) - math.log((n[w] + 1) / (sum(n.values()) + V))

    def score(self, text):
        return self.prior + sum(self.weight(w) for w in self.split(text))

    def label(self, text):
        return "pos" if self.score(text) > 0 else "neg"


def kappa(a, b):
    n = len(a)
    seen = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    chance = sum(ca[k] * cb[k] for k in ca) / n ** 2
    return 1.0 if chance == 1 else (seen - chance) / (1 - chance)


def disputed(texts, a, b):
    return [(t, x, y) for t, x, y in zip(texts, a, b) if x != y]


def report(gold, guess, groups):
    out = {}
    for g, p, names in zip(gold, guess, groups):
        for name in ["all", *names]:
            right, total = out.get(name, (0, 0))
            out[name] = (right + (g == p), total + 1)
    return out


def suspicious(texts, labels, least=3):
    seen = {}
    for t, y in zip(texts, labels):
        for w in set(words(t)):
            seen.setdefault(w, Counter())[y] += 1
    found = [(w, next(iter(c)), sum(c.values())) for w, c in seen.items() if len(c) == 1 and sum(c.values()) >= least]
    return sorted(found, key=lambda x: (-x[2], x[0]))
