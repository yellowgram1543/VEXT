import re
import unicodedata

INDIC = r"\u0900-\u0963\u0966-\u097F"
PATTERN = re.compile(
    r"https?://[^\s]*[^\s.,;:!?)\"']"                 # links, without the punctuation behind them
    r"|[#@]\w+"                                       # hashtags and names
    r"|(?:[A-Za-z]\.){2,}"                            # U.S.A., p.m.
    r"|\b(?:Dr|Mr|Mrs|Rs)\."                          # short forms from a list
    r"|\d+(?:,\d+)*(?:\.\d+)?"                        # numbers
    rf"|[\w{INDIC}]+(?:['-][\w{INDIC}]+)*"            # words, also with ' and - inside, also in Hindi
    r"|[^\w\s]"                                       # everything else: one character at a time
)


def normal(text):
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u2019", "'").replace("\u200b", "")
    return " ".join(text.split())


def tokens(text):
    return PATTERN.findall(normal(text))


def table(a, b, swaps=False):
    D = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        for j in range(len(b) + 1):
            if i == 0 or j == 0:
                D[i][j] = i + j
                continue
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
            if swaps and i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                D[i][j] = min(D[i][j], D[i - 2][j - 2] + 1)
    return D


def steps(a, b):
    D, i, j, out = table(a, b), len(a), len(b), []
    while i or j:
        if i and j and D[i][j] == D[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            out.append(("keep" if a[i - 1] == b[j - 1] else "replace", a[i - 1], b[j - 1]))
            i, j = i - 1, j - 1
        elif i and D[i][j] == D[i - 1][j] + 1:
            out.append(("delete", a[i - 1], ""))
            i -= 1
        else:
            out.append(("insert", "", b[j - 1]))
            j -= 1
    return out[::-1]


def correct(word, counts):
    if word in counts:
        return word
    for far in (1, 2) if len(word) >= 5 else (1,):
        near = [w for w in counts if abs(len(w) - len(word)) <= far and table(word, w, swaps=True)[-1][-1] == far]
        if near:
            return max(near, key=lambda w: counts[w])
    return word


def correct_text(text, counts):
    return [correct(t, counts) if t.isalpha() and t.islower() else t for t in tokens(text)]
