import math
import re
from collections import Counter


def chunks(text):
    return re.findall(r" ?\S+|\s+", text)


def join(symbols, pair):
    out, i = [], 0
    while i < len(symbols):
        if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == pair:
            out.append(pair[0] + pair[1])
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return out


def learn(text, n):
    words = Counter(chunks(text))
    split = {w: [bytes([b]) for b in w.encode("utf-8")] for w in words}
    merges = []
    for _ in range(n):
        pairs = Counter()
        for w, c in words.items():
            for pair in zip(split[w], split[w][1:]):
                pairs[pair] += c
        if not pairs:
            break
        best = min(pairs, key=lambda p: (-pairs[p], p))
        if pairs[best] < 2:
            break
        merges.append(best)
        split = {w: join(s, best) for w, s in split.items()}
    return merges


def table(merges):
    return [bytes([b]) for b in range(256)] + [a + b for a, b in merges]


def encode(text, merges):
    rank = {pair: i for i, pair in enumerate(merges)}
    number = {}
    for i, t in enumerate(table(merges)):
        number.setdefault(t, i)
    ids = []
    for chunk in chunks(text):
        s = [bytes([b]) for b in chunk.encode("utf-8")]
        while len(s) > 1:
            best = min(zip(s, s[1:]), key=lambda p: rank.get(p, math.inf))
            if best not in rank:
                break
            s = join(s, best)
        ids += [number[t] for t in s]
    return ids


def decode(ids, merges):
    t = table(merges)
    return b"".join(t[i] for i in ids).decode("utf-8", errors="replace")


def best_split(word, prob):
    best = [(0.0, [])] + [(-math.inf, [])] * len(word)
    for end in range(1, len(word) + 1):
        for start in range(end):
            piece = word[start:end]
            if piece in prob and best[start][0] > -math.inf:
                score = best[start][0] + math.log(prob[piece])
                if score > best[end][0]:
                    best[end] = (score, best[start][1] + [piece])
    return best[-1][1] if best[-1][0] > -math.inf else None
