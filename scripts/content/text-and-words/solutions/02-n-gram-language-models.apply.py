import math
import random
from collections import Counter


def prepare(sentences, vocab):
    return [[w if w in vocab else "<unk>" for w in s] + ["</s>"] for s in sentences]


def pairs(sentence, n):
    s = ["<s>"] * (n - 1) + sentence
    return [(tuple(s[i - n + 1:i]), s[i]) for i in range(n - 1, len(s))]


class AddK:
    def __init__(self, sentences, vocab, n, k=1.0):
        self.n, self.k, self.vocab = n, k, vocab
        self.count, self.total = Counter(), Counter()
        for s in sentences:
            for h, w in pairs(s, n):
                self.count[h, w] += 1
                self.total[h] += 1

    def p(self, h, w):
        return (self.count[h, w] + self.k) / (self.total[h] + self.k * len(self.vocab))


class KneserNey:
    def __init__(self, sentences, vocab, n, D=0.75):
        self.n, self.D, self.vocab = n, D, vocab
        longest = Counter(hw for s in sentences for hw in pairs(s, n))
        self.levels = {n - 1: longest}
        for m in range(n - 2, -1, -1):
            # one entry for each DIFFERENT word that stands in front
            raw = {(h[-(m + 1):], w) for s in sentences for h, w in pairs(s, n)}
            self.levels[m] = Counter((h[1:], w) for h, w in raw)
        self.total, self.kinds = {}, {}
        for m, c in self.levels.items():
            self.total[m], self.kinds[m] = Counter(), Counter()
            for (h, _), v in c.items():
                self.total[m][h] += v
                self.kinds[m][h] += 1

    def p(self, h, w):
        m = len(h)
        below = self.p(h[1:], w) if m else 1 / len(self.vocab)
        t = self.total[m][h]
        if t == 0:
            return below
        return max(self.levels[m][h, w] - self.D, 0) / t + self.D * self.kinds[m][h] / t * below


def perplexity(model, sentences):
    logs = [math.log(model.p(h, w)) for s in sentences for h, w in pairs(s, model.n)]
    return math.exp(-sum(logs) / len(logs))


def write(model, rng, T=1.0, longest=30):
    words, out = sorted(model.vocab - {"<unk>"}), []
    while len(out) < longest:
        h = tuple((["<s>"] * (model.n - 1) + out)[len(out):])
        weights = [model.p(h, w) ** (1 / T) for w in words]
        w = rng.choices(words, weights)[0]
        if w == "</s>":
            break
        out.append(w)
    return out
