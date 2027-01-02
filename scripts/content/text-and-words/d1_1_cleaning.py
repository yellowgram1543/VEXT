"""
Generates D1.1 "Cleaning Text" (in our own words).

Run from the repo root (needs nltk and scikit-learn, and the internet once, for the measured table):
    python3 scripts/content/text-and-words/d1_1_cleaning.py
Check with scripts/content/verify_chapter.py.
"""
import os
import re
import sys
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from chapter_kit import *  # noqa: E402,F403
import lab  # noqa: E402
from nltk.stem import PorterStemmer  # noqa: E402

MODULE, SLUG = "text-and-words", "01-cleaning-text"
REF = {}
exec(open(os.path.join(HERE, "solutions", SLUG + ".apply.py"), encoding="utf-8").read(), REF)
tokens, table, steps = REF["tokens"], REF["table"], REF["steps"]
porter = PorterStemmer(mode="ORIGINAL_ALGORITHM").stem

# ---------- the numbers in the text ----------
ONE, TWO = "caf\u00e9", "cafe\u0301"
assert ONE != TWO and (len(ONE), len(TWO)) == (4, 5) and (len(ONE.encode()), len(TWO.encode())) == (5, 6)
assert unicodedata.normalize("NFC", TWO) == ONE and unicodedata.normalize("NFD", ONE) == TWO
assert "च".encode() == bytes([0xE0, 0xA4, 0x9A]) and f"{0x091A:016b}" == "0000100100011010"
assert "é".encode() == bytes([0xC3, 0xA9]) and "é".encode().decode("latin-1") == "Ã©"
assert unicodedata.normalize("NFKC", "ﬁ ① ½") == "fi 1 1⁄2"
no_marks = lambda s: "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.category(c).startswith("M"))
assert no_marks("café") == "cafe" and no_marks("हिन्दी") == "हनद"
assert re.findall(r"\w+", "चाय पीना") == ["च", "य", "प", "न"] and [unicodedata.category(c) for c in "चाय"] == ["Lo", "Mc", "Lo"]
assert re.findall(r"(?u)\b\w\w+\b", "चाय पीना हिन्दी नमस्ते") == ["नमस"]
assert re.findall(r"[\w\u0900-\u0963]+", "चाय पीना") == ["चाय", "पीना"]

SIGNS = []
for name, s, seen in (("é, typed as one", "\u00e9", 1), ("é, as e plus an accent", "e\u0301", 1), ("चाय (*chai*)", "चाय", 2), ("👍🏽 (thumb plus skin colour)", "👍🏽", 1), ("👨‍👩‍👧 (family)", "👨\u200d👩\u200d👧", 1)):
    SIGNS.append([name, str(seen), str(len(s)), str(len(s.encode()))])
print(*SIGNS, sep="\n")

PRICES = "Chai ₹20, the big pot Rs. 1,250.50, call 98450"
assert re.findall(r"\d+", PRICES) == ["20", "1", "250", "50", "98450"]
assert re.findall(r"\d+(?:,\d+)*(?:\.\d+)?", PRICES) == ["20", "1,250.50", "98450"]
assert re.findall(r"(?:₹|Rs\.)\s*(\d+(?:,\d+)*(?:\.\d+)?)", PRICES) == ["20", "1,250.50"]
assert re.findall(r"\*(.+)\*", "*hot* chai, *cold* milk") == ["hot* chai, *cold"] and re.findall(r"\*(.+?)\*", "*hot* chai, *cold* milk") == ["hot", "cold"]

NASTY = "Dr. Rao didn't pay ₹1,250.50! See https://chai.example/menu?id=3 #BestChai"
SPLITS = [["`text.split()`"], [r"`\w+`"], ["Our pattern"]]
for row, t in zip(SPLITS, (NASTY.split(), re.findall(r"\w+", NASTY), tokens(NASTY))):
    row += [str(len(t)), " · ".join(f"`{x}`" for x in t)]
    print(row)

SENTENCES = "Dr. Rao paid Rs. 50 at 5 p.m. He left."
END = r"(?<=[.!?])\s+(?=[A-Z])"
assert re.split(END, SENTENCES) == ["Dr.", "Rao paid Rs. 50 at 5 p.m.", "He left."]

STEMS = {w: porter(w) for w in "hopping hoping feed agreed relational orders ordered university universe organization organ ran news new studies studying leaves leaf better teas".split()}
assert [STEMS[w] for w in ("hopping", "hoping", "feed", "agreed", "relational")] == ["hop", "hope", "feed", "agre", "relat"]
assert STEMS["university"] == STEMS["universe"] == "univers" and STEMS["organization"] == STEMS["organ"] == "organ" and STEMS["news"] == STEMS["new"] == "new" and STEMS["ran"] == "ran"
assert STEMS["studies"] == STEMS["studying"] == "studi" and STEMS["leaves"] == "leav" and STEMS["leaf"] == "leaf" and STEMS["orders"] == STEMS["ordered"] == "order"

D = table("chia", "chai")
assert D == [[0, 1, 2, 3, 4], [1, 0, 1, 2, 3], [2, 1, 0, 1, 2], [3, 2, 1, 1, 1], [4, 3, 2, 1, 2]] and table("chia", "chai", True)[-1][-1] == 1
E = table("samsa", "samosa")
assert E[-1][-1] == 1 and [s[0] for s in steps("samsa", "samosa")] == ["keep", "keep", "keep", "insert", "keep", "keep"]
assert table("tee", "tea")[-1][-1] == 1 and table("suger", "ginger")[-1][-1] == 3


def edit_grid(a, b):
    """The edit-distance table as a grid. The way back (the path of the steps) is highlighted."""
    T, path, i, j = table(a, b), {(0, 0)}, 0, 0
    for kind, _, _ in steps(a, b):
        i, j = i + (kind != "insert"), j + (kind != "delete")
        path.add((i, j))
    head = [{"value": 0, "label": x} for x in [" ", "–", *b]]
    rows = [[{"value": 0, "label": l}] + [{"value": v, "label": str(v), "highlight": (r, c) in path} for c, v in enumerate(row)] for r, (l, row) in enumerate(zip(["–", *a], T))]
    return {"rows": len(a) + 2, "cols": len(b) + 2, "showLabels": True, "colorScale": {"min": 0, "max": 6, "startColor": "#ffffff", "endColor": "#ffffff"}, "cells": [head, *rows]}


N = 4
assert N + (N - 1) + 25 * N + 26 * (N + 1) == 237
assert near(0.04 * 0.002, 8e-5, 1e-9) and near(0.09 * 0.0005, 4.5e-5, 1e-9)

RESULTS = {k: (s.mean(), n) for k, (s, n) in lab.cleaning().items()}
acc = lambda name, pairs=1: 100 * RESULTS[name, pairs][0]
MEASURED = [[name.capitalize(), f"{acc(name):.1f}%", f"{acc(name, 2):.1f}%", f"{RESULTS[name, 1][1]:,}"] for name in ("words only", "words and punctuation", "stemmed", "without stop words", "stemmed, without stop words")]
print(*MEASURED, sep="\n")
assert 1.0 < acc("words only") - acc("without stop words") < 1.4 and 0.2 < acc("stemmed") - acc("words only") < 0.6
assert round(100 * (1 - RESULTS["stemmed", 1][1] / RESULTS["words only", 1][1])) == 29
assert all(75.85 < 100 * v[0] < 77.85 for v in RESULTS.values())
assert all(RESULTS["without stop words", p][0] < RESULTS["words only", p][0] for p in (1, 2))

# ---------- code ----------
CODE_LOOK = """import unicodedata

text = 'Café चाय 👍🏽'                     # put your own name or message here

print('code points:', len(text), '  bytes:', len(text.encode('utf-8')))
for c in text:
    name = unicodedata.name(c, '?')
    print(f'U+{ord(c):04X}  {len(c.encode("utf-8"))} byte(s)  {unicodedata.category(c)}  {name}')"""

TRACE = """text = "Chai, CHAI!! Masala-chai?"
low = text.lower()
clean = "".join(c if c.isalpha() else " " for c in low)
tokens = clean.split()
types = sorted(set(tokens))
n_tokens = len(tokens)
n_types = len(types)
chai = tokens.count("chai")"""

CODE_TOKENS = """import re

PIECES = [                                                  # the special cases first, the general ones last
    ('link',    r"https?://[^\\s]*[^\\s.,;:!?)]"),
    ('hashtag', r"[#@]\\w+"),
    ('short',   r"(?:[A-Za-z]\\.){2,}|\\b(?:Dr|Mr|Mrs|Rs)\\."),
    ('number',  r"\\d+(?:,\\d+)*(?:\\.\\d+)?"),
    ('word',    r"[\\w\\u0900-\\u0963]+(?:['-][\\w\\u0900-\\u0963]+)*"),
    ('mark',    r"[^\\w\\s]"),
]
pattern = re.compile('|'.join(f'(?P<{name}>{p})' for name, p in PIECES))

text = "Dr. Rao's order: 2 masala-chai at 5 p.m., ₹1,250.50! चाय ठंडी थी। https://chai.example/menu?id=3. #BestChai"
for m in pattern.finditer(text):
    print(f'{m.lastgroup:<8} {m.group()}')

print()
turned = re.compile('|'.join(p for _, p in PIECES[::-1]))   # the same pieces, the general ones first
print('other way round:', turned.findall('at 5 p.m., ₹1,250.50'))"""

CODE_EDIT = """def table(a, b):
    D = [[i + j if i * j == 0 else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            D[i][j] = min(D[i-1][j] + 1,                          # delete a letter of a
                          D[i][j-1] + 1,                          # insert a letter of b
                          D[i-1][j-1] + (a[i-1] != b[j-1]))       # keep or replace
    return D

a, b = 'samsa', 'samosa'                                          # try your own words
D = table(a, b)
print('      ' + '  '.join('-' + b))
for letter, row in zip('-' + a, D):
    print('  ', letter, ' '.join(f'{v:>2}' for v in row))
print('distance:', D[-1][-1])

menu = ['chai', 'samosa', 'ginger', 'cardamom', 'sugar', 'lemon']
for typed in ('chay', 'cadamom', 'gigner', 'suger', 'lemmon', 'pizza'):
    ranked = sorted(menu, key=lambda w: table(typed, w)[-1][-1])
    print(f'{typed:<8} -> {ranked[0]:<9} distance {table(typed, ranked[0])[-1][-1]}')"""

CODE_WORK = """import re, unicodedata

def clean_v1(text):                                   # the notebook version, used for the training
    return re.findall(r"[\\w\\u0900-\\u0963]+(?:'\\w+)?", unicodedata.normalize('NFC', text).lower())

def clean_v2(text):                                   # a colleague writes it again for the app
    return re.findall(r"\\w+", text.lower())

# A small frozen test: nasty texts. Run it after every change and every update of a library
FROZEN = ["I didn't like it", "cafe\\u0301 latte", "चाय अच्छी थी", "2 masala chai"]
for text in FROZEN:
    a, b = clean_v1(text), clean_v2(text)
    print('same     ' if a == b else 'DIFFERENT', a, b)

# what the model sees in the app: how many tokens does it know from the training?
known = {t for text in FROZEN for t in clean_v1(text)}
seen = [t for text in FROZEN for t in clean_v2(text)]
print(f'tokens the model knows: {sum(t in known for t in seen)} of {len(seen)}')"""

UNDERSTAND = [
    story("Eleven Orders for Chai", r"""
Since Monday, people can order at the stall by text message, and the niece has written a program that counts the orders. "Three chais," she reads from the screen in the evening.

Meena looks at the crate with the empty glasses. "Eleven," she says.

"The computer says three."

"Then ask the computer what Firoz wrote."

The niece scrolls through the messages. *CHAI!!* she reads. *chay pls*. *2x masala-chai*. *चाय*. *Chai.*, with a full stop. *chia*, twice, from the same person. Her program had looked for the word *chai*, written in exactly this way, with a space on either side.

"But everybody knows what they meant," she says.

"Everybody who can read," says Meena, and holds a glass against the light. "Your computer can't read. It can only compare." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
In B7.1, you turned texts into tables of numbers, and the texts were already neat. Real texts aren't. Before anything can be counted, somebody has to decide what a character is, where a word ends, and which two spellings are the same word. Each of these decisions changes what a model is able to learn. There are five parts:

1. **Characters:** what's really stored when you type *é*, *चाय* or an emoji, and why two equal-looking texts can be different.
2. **Cutting:** regular expressions, and how to split a text into words and sentences.
3. **Word forms:** *order, orders, ordered*. Two ways of bringing them together.
4. **Typing errors:** how far apart are two words? You'll fill in the table by hand, and build a spelling corrector on it.
5. **When cleaning harms,** measured on 10,662 real sentences.

You need nothing but a little Python, and Bayes' theorem (A5.2) for the end of part 4. After part 3 is a good place for a break."""),

    callout("u-unicode", "definition", "Part 1: What is a character?", r"""
A computer stores numbers, and so every character needs one. The worldwide list that assigns them is called **Unicode**. Each entry is a **[[code point]]**, written as `U+` and a hexadecimal number: `A` is `U+0041`, and the Hindi letter `च` is `U+091A`.

To save a text in a file, the code points have to become bytes. Nearly everybody uses **[[UTF-8]]** for this, which takes more bytes for larger numbers:

- up to `U+007F` (English letters, digits): 1 byte
- up to `U+07FF` (é, ß, Greek, Cyrillic, Arabic): 2 bytes
- up to `U+FFFF` (Hindi, Tamil, Chinese, ₹): 3 bytes
- everything above (most emoji): 4 bytes

So there are three different answers to *how long is this text?* You can count what a **person** sees, the **code points** (that's what `len()` does in Python), or the **bytes**. They're only the same for plain English."""),
    compare("u-table-signs", "Three ways of counting", ["Text", "What a person sees", "Code points: `len(s)`", "Bytes in UTF-8"], SIGNS),
    runnable("u-code-look", "Look inside: what is your own name made of?", CODE_LOOK, ()),
    worked("u-we-cafe", "Two cafés that aren't equal", [
        ("The first café", r"*é* is one code point of its own, `U+00E9`. So there are 4 code points. In bytes: $3 \cdot 1 + 2 = 5$."),
        ("The second café", r"Here, a plain *e* is followed by `U+0301`, an accent that's drawn on top of the character before it. This gives 5 code points, and $4 \cdot 1 + 2 = 6$ bytes."),
        ("Compare them", r"Python compares code point by code point. The fourth one differs (`é` and `e`), so `==` says `False`."),
        ("What happens in a model?", r"The vocabulary gets two different columns for the same word, and each one only sees a part of the examples."),
        ("The repair", r"`unicodedata.normalize('NFC', text)` joins letter and accent wherever there's a common code point. Afterwards, both are the same 4 code points ✓.")],
        "Where do such doubles come from? Different phones, operating systems and PDF files write accents in different ways. So you can't see the problem, but you can always prevent it.",
        "One guest writes *café* on a phone, and another copies the same word out of a PDF file. On the screen, they look exactly the same, but the search only finds one of them. How long are the two texts, and why aren't they equal?"),
    worked("u-we-utf8", "From the letter च to three bytes, and what goes wrong on the way back", [
        ("The number in binary", r"`091A` in hexadecimal is `0000 1001 0001 1010`: 16 bits."),
        ("The form for 3 bytes", r"UTF-8 has a fixed form for this size: `1110····`, `10······`, `10······`. There's room for $4 + 6 + 6 = 16$ bits."),
        ("Fill in the bits", r"Cut the 16 bits into `0000`, `100100` and `011010`, and put them into the form: `11100000`, `10100100`, `10011010`. In hexadecimal, these are `E0 A4 9A`."),
        ("Why the form is clever", r"The first byte says how long the character is, and every following byte begins with `10`. So a program can start reading anywhere and immediately find the next beginning."),
        ("The way back, with the wrong table", r"*é* is saved as `C3 A9`. Whoever reads these bytes with the old Western table *Latin-1*, where every byte is a character of its own, sees *Ã©*. If you ever find *Ã* all over your data, you now know what has happened.")],
        "Nothing was lost in the last step. The bytes are right, and they've only been read with the wrong table. So go back and open the file with encoding='utf-8', instead of deleting the strange characters.",
        "The letter च is the code point `U+091A`. Which bytes are written to the file? And what does a program see if it believes that the file was written with a different table?"),
    callout("u-normal", "definition", "Normalising: what may be treated as equal?", r"""
**[[Unicode normalisation]]** brings different spellings of the same thing into one form. There's a gentle and a rough way:

- **NFC** only joins what belongs together (`e` + accent → `é`). Nothing gets lost, so you can *always* use it.
- **NFKC** also replaces characters that only look special: *ﬁ* (a single character from a PDF file) becomes *fi*, and *①* becomes *1*. That's good for a search, but *½* turns into *1⁄2*, and *m²* into *m2*.

Two more steps are often taken without much thought:

- **Lower case.** `text.casefold()` is a more thorough `lower()` for comparing: it also turns the German *ß* into *ss*. Hindi has no capital letters, so nothing happens there.
- **Removing accents.** This makes sense for a search box, because many people type *cafe*. But never do it blindly for all languages. In Hindi, the vowel signs are *marks*, too: if you remove all marks, हिन्दी (*Hindi*) turns into हनद, which isn't a word at all.

And one rule stands above all the others: **keep the original text.** Cleaning throws something away, and next month, you might need exactly that."""),
    quick("u-qc-bytes", "How many bytes does *chai ☕* need in UTF-8? The cup is the code point U+2615, and there's a space in front of it.", "8", r"Five characters with 1 byte each (the space counts as well), and the cup lies between `U+0800` and `U+FFFF`, so it needs 3."),

    callout("u-regex", "definition", "Part 2: Regular expressions", r"""
A **[[regular expression]]** (*regex*) describes a pattern instead of a fixed text. `re.findall(pattern, text)` returns everything that fits. The table below contains nearly everything you'll ever need.

In Python, write patterns as `r"..."`, so that the backslashes stay as they are. And read a pattern aloud, from left to right: `\d+(?:\.\d+)?` is *"at least one digit, and after that perhaps a dot with at least one digit"*."""),
    compare("u-table-regex", "The small alphabet of patterns", ["Pattern", "Meaning", "Example"], [
        [r"`\d` `\w` `\s`", "a digit · a letter, digit or `_` · a space, tab or line break", r"`\d\d` finds *20*"],
        ["`[aeiou]` `[^aeiou]`", "one of these characters · any character except these", "`[^ ]` is anything but a space"],
        ["`+` `*` `?`", "at least once · any number of times, also never · once or never", "`colou?r` finds *color* and *colour*"],
        ["`{2,4}`", "two to four times", r"`\d{5}` finds five digits in a row"],
        ["`(?:...)`", "these things belong together", "`(?:ha)+` finds *hahaha*"],
        ["`(...)`", "the same, and `findall` returns only this part", r"`₹(\d+)` returns the number without the sign"],
        ["`\\|`".replace("\\", ""), "either the left side or the right side. The left one is tried first", "`chai|tea`"],
        [r"`\b`", "the edge of a word. It takes up no space itself", r"`\btea\b` doesn't find *steam*"],
        [r"`\.`", "a real dot. Without the backslash, `.` stands for *any* character", r"`Rs\.` finds *Rs.*"]]),
    worked("u-we-regex", "All the prices in a message", [
        ("First attempt", r"`\d+` finds `20`, `1`, `250`, `50`, `98450`. The large price has been broken into three numbers."),
        ("Commas and decimals", r"`\d+(?:,\d+)*(?:\.\d+)?` means: digits, then as often as you like *a comma with digits*, and then perhaps *a dot with digits*. Now it finds `20`, `1,250.50`, `98450`. The pattern doesn't care how many digits stand between the commas, so the Indian way of writing *1,25,000* works, too."),
        ("The phone number has to go", r"A price has a sign in front of it: `(?:₹|Rs\.)`. After that, there may be a space: `\s*`."),
        ("Only return the number", r"Put normal brackets around the part with the number. The result is `20` and `1,250.50` ✓."),
        ("What it still can't do", r"*20 rupees*, *twenty*, *Rs 30* without a dot. And *tables 3,4* would be read as one number. Look at a hundred real messages and decide which of these cases are worth a longer pattern.")],
        "Nobody writes a good pattern in one go. Start simple, look at what it finds and what it misses, and repair one thing at a time.",
        "The message is: *Chai ₹20, the big pot Rs. 1,250.50, call 98450*. Find a pattern that returns the two prices, and nothing else."),
    pitfall("u-pitfall-greedy", r"A pattern takes as little as it needs. So `\*(.+)\*` finds every word between two stars, one after the other.",
            r"`+` and `*` are *greedy*: they take as much as they can get. In the text `*hot* chai, *cold* milk`, the pattern finds one single piece, `hot* chai, *cold`. With a question mark behind it, `\*(.+?)\*`, it takes as little as possible, and you get `hot` and `cold`."),
    callout("u-token", "definition", "Splitting into words", r"""
Splitting a text into pieces is called **[[tokenization]]**, and the pieces are the tokens you know from B7.1. It sounds trivial: cut at the spaces! But then, *Chai.* with a full stop and *Chai* are different words. So remove the punctuation? Then *₹1,250.50* falls apart, *U.S.A.* turns into three letters, and a link into rubble.

What works is a pattern with several alternatives, with **the most special one first**:

1. links, hashtags, names with @
2. short forms with dots (*U.S.A.*, *Dr.*)
3. numbers
4. words, which may have a hyphen or an apostrophe inside
5. everything else, one character at a time

The order matters, because a regular expression tries the alternatives from left to right and takes the first one that fits. Once *https* has been taken as a normal word, there's no way back to the link.

**And what about *didn't*?** You can keep it as one token, or split it into *did* and *n't*, so that all negations share a token. Both are fine, as long as you always do the same. Only *didn* and *t* is bad, because nobody can recognise the negation any more. Be careful with phones: many write a curved apostrophe, *’* (`U+2019`), and a pattern that only knows the straight one cuts there."""),
    compare("u-table-split", "One message, three tokenizers", ["Method", "Tokens", "Result"], SPLITS),
    worked("u-we-hindi", "Why a popular pattern destroys Hindi", [
        ("Count", r"There should be 2 words. The pattern returns 4 pieces: `च`, `य`, `प`, `न`."),
        ("What is चाय made of?", r"Three code points: `च` (the letter *cha*), `ा` (the sign for a long *a*), and `य` (*ya*)."),
        ("Ask Unicode", r"The two letters have the category `Lo`, which means *letter*. The vowel sign has the category `Mc`, *mark*. And for Python, `\w` contains letters, digits and the underscore, but **no marks**."),
        ("So", r"Each vowel sign works like a space, and it's thrown away as well. It gets even worse in scikit-learn: the vectorizers only keep pieces with at least two characters in `\w`. Of *चाय पीना हिन्दी नमस्ते*, four everyday words, only the fragment `नमस` is left."),
        ("The repair", r"Allow the signs of the script explicitly: `[\w\u0900-\u0963]+`. Now the result is `चाय`, `पीना` ✓. The range ends in front of `U+0964`, because that's the Hindi full stop, `।`.")],
        "There was no error message, and for an English-speaking team, the program looks perfect. So always test with every language that your users write, and look at the tokens yourself.",
        r"The pattern `\w+` is found in thousands of programs. What does it return for *चाय पीना* (*to drink chai*), and why?"),
    callout("u-languages", "note", "Languages without spaces", r"""
In Chinese, Japanese and Thai, there are no spaces between the words, so no pattern of this kind will help. People use dictionaries or trained models there. Modern language models avoid the whole question: they *learn* from the data which pieces are useful, and these may be smaller than a word. You'll build this in D1.6. But broken characters, doubles and invisible signs reach those models, too, so this chapter doesn't become superfluous."""),
    worked("u-we-sentences", "Where does the sentence end?", [
        ("First rule", r"A sentence ends with `.`, `!` or `?`, if a space and a capital letter follow."),
        ("Test it", r"*Rs. 50* isn't cut, because a digit follows. But there's a cut after *Dr.*, so we get 3 pieces: *Dr.* · *Rao paid Rs. 50 at 5 p.m.* · *He left.*"),
        ("Second rule: a list of short forms", r"Never cut after *Dr.*, *Rs.* and *p.m.* Now only 1 piece is left, because the real end stood behind *p.m.*!"),
        ("What's the difference?", r"After a title such as *Dr.*, a name *always* follows, so it never ends a sentence. *p.m.* may stand in the middle or at the end."),
        ("Third rule", r"Only put titles on the list. For *p.m.*, the capital letter decides. Result: 2 sentences ✓."),
        ("And still", r"*At 5 p.m. Meena closes the stall* would be cut in the middle. Here, a dot has two jobs at once: it belongs to the short form, and it may end the sentence. To be certain, you'd have to understand the text.")],
        "Rules bring you to about the right place quickly, and the rest gets more and more expensive. In Hindi, this is easier, because the full stop । has no other job.",
        "Find a rule that cuts *Dr. Rao paid Rs. 50 at 5 p.m. He left.* into its two sentences."),

    callout("u-stem", "definition", "Part 3: Word forms", r"""
*order, orders, ordered, ordering*: for a person, that's one word in four forms, but for a table, it's four columns that have nothing to do with each other. If somebody searches for *order*, they'd also like to find the texts with *orders*. There are two ways:

**[[Stemming]]** cuts off endings by fixed rules, without knowing any words. It's fast, and it needs nothing but the rules. The result, the *stem*, doesn't have to be a real word.

**[[Lemmatization]]** looks up the basic form that you'd find in a dictionary, the *lemma*. It knows that *ran* belongs to *run*, and in Hindi, that *गया* (went) belongs to *जाना* (to go). For this, it needs a dictionary for each language, and it has to know the role of the word: in *She leaves at five*, the lemma is *leave*, and in *tea leaves*, it's *leaf*.

The best-known stemmer for English was written by Martin Porter in 1980. It has five steps, one after the other, and each one knows a handful of endings. In order not to cut too much off short words, it *measures* the rest first."""),
    worked("u-we-porter", "The Porter stemmer at work", [
        ("The measure m", r"Divide the word into groups of vowels and consonants, and count how often a *vowel group is followed by a consonant group*. *tea* is T-EA: $m = 0$. *milk* is M-I-LK: $m = 1$. *lemon* is L-E-M-O-N: $m = 2$."),
        ("hopping", r"The ending *-ing* may go if there's a vowel in front of it. This leaves *hopp*. A doubled consonant at the end is shortened: **hop**."),
        ("hoping", r"Without *-ing*, *hop* is left, which would be the wrong word. But there's a rule: if $m = 1$ and the rest ends with consonant, vowel, consonant, an *e* comes back: **hope**. So the two words stay apart."),
        ("feed and agreed", r"The ending *-eed* becomes *-ee*, but only if $m > 0$ in front of it. *f* has $m = 0$, so **feed** stays. *agr* has $m = 1$, which gives *agree*, and a later step removes the last *e*: **agre**."),
        ("relational", r"Step 2 turns *-ational* into *-ate*: *relate*. Step 5 removes the *e*: **relat**. Not a word, but *relate*, *related* and *relational* meet there.")],
        "A stem is a meeting point, and not a word. Use it inside the machine, and never show it to people.",
        "The stemmer gets *hopping*, *hoping*, *feed*, *agreed* and *relational*. How does it know where to stop cutting?"),
    compare("u-table-stems", "What goes wrong with each method", ["Words", "Porter's stem", "Lemma", "What you see"], [
        ["orders, ordered", "order, order", "order, order", "Both methods do the job."],
        ["studies, studying", "studi, studi", "study, study", "The stem isn't a word, but the two meet."],
        ["university, universe", "univers, univers", "university, universe", "**Cut too much:** two meanings fall together."],
        ["organization, organ", "organ, organ", "organization, organ", "Cut too much, and here it can hurt."],
        ["news, new", "new, new", "news, new", "Whoever searches for *news* finds everything that's new."],
        ["ran, run", "ran, run", "run, run", "**Cut too little:** rules for endings can't see this."],
        ["leaves (of tea), leaf", "leav, leaf", "leaf, leaf", "The lemma is right if the role of the word is known."]]),
    quick("u-qc-measure", "Divide *ginger* into groups of consonants and vowels. What's its measure $m$?", "2", "G-I-NG-E-R: a vowel group is followed by a consonant group twice, *i-ng* and *e-r*."),

    callout("u-edit", "definition", "Part 4: How far apart are two words?", r"""
No ending explains *chia* or *samsa*. These are typing errors, and for them, we need a distance between words. The **[[edit distance]]** (Vladimir Levenshtein, 1965) counts the smallest number of steps that turn one word into the other. Three kinds of steps are allowed, and each one costs 1: **insert** a letter, **delete** a letter, or **replace** a letter.

The smallest number out of all the possible ways: that sounds like a lot of trying. But there's a trick. Let $D_{ij}$ be the distance between the *first $i$ letters* of word $a$ and the *first $j$ letters* of word $b$. Then the last step can only have been one of three things:

$$D_{ij} = \min\begin{cases} D_{i-1,j} + 1 & \text{delete } a_i \\ D_{i,j-1} + 1 & \text{insert } b_j \\ D_{i-1,j-1} + [a_i \ne b_j] & \text{keep or replace}\end{cases}$$

The bracket is 1 if the letters are different, and 0 if they're the same. So every cell only needs its three neighbours: above, left, and diagonally above to the left. You fill in the table row by row, and the answer stands at the bottom right.

Solving a big problem by writing down the answers to all the smaller ones is called **dynamic programming**. You'll meet it again in Part D several times."""),
    worked("u-we-edit", "chia → chai, cell by cell", [
        ("The edges", r"From nothing to *chai* takes 4 insertions, so the top row is $0, 1, 2, 3, 4$. From *chia* to nothing takes 4 deletions, so the left column is $0, 1, 2, 3, 4$."),
        ("The same beginning", r"*ch* stands at the front of both. Along the diagonal, we can keep the letters for free: $D_{11} = 0$ and $D_{22} = 0$."),
        ("Cell (3, 3): chi and cha", r"Above: $D_{23} + 1 = 1 + 1 = 2$. Left: $D_{32} + 1 = 1 + 1 = 2$. Diagonal: $D_{22} = 0$, plus 1, because *i* and *a* are different. The smallest one is $1$."),
        ("Cell (3, 4): chi and chai", r"Diagonal: $D_{23} = 1$, plus 0, because *i* and *i* are the same. So $1$: just insert the *a*."),
        ("Cell (4, 4): the answer", r"Above: $D_{34} + 1 = 2$. Left: $D_{43} + 1 = 2$. Diagonal: $D_{33} = 1$, plus 1, because *a* and *i* are different: $2$. All three ways cost **2**."),
        ("Is that fair?", r"The person only swapped two letters, which is one of the most frequent typing errors. So many programs allow a fourth step: **swap two neighbours**, for 1. Then the distance is $1$.")],
        "It takes a few minutes on paper, and a few microseconds on a computer. The table has (4 + 1) · (4 + 1) cells, so the work grows with the product of the two lengths.",
        "Somebody has typed *chia* instead of *chai*. What's the edit distance? The rows are the letters of *chia*, and the columns those of *chai*."),
    viz("u-viz-edit", "samsa → samosa: the finished table. The framed cells show the steps", "grid", edit_grid("samsa", "samosa")),
    worked("u-we-path", "Which steps were they? The way back through the table", [
        ("Start at the bottom right", r"The value is $1$, and the letters are *a* and *a*. The same letter, and the diagonal neighbour is also $1$. So *a* was **kept**."),
        ("One further", r"*s* and *s*: kept, and again diagonally to a $1$."),
        ("Now it changes", r"We're standing at *sam* (row) and *samo* (column), with the value $1$. Diagonally, it would cost $1 + 1$. But to the left, there's a $0$, and $0 + 1 = 1$ ✓. To the left means: the *o* was **inserted**."),
        ("The rest", r"Only zeros along the diagonal: *m*, *a*, *s* were kept."),
        ("Read it forwards", r"keep *s*, keep *a*, keep *m*, **insert *o***, keep *s*, keep *a*.")],
        "This list is called an alignment. It tells you what people really get wrong. Collect it from a thousand corrections, and you'll know which letters are confused most often.",
        "The distance between *samsa* and *samosa* is 1. But what exactly was forgotten? Find it out with the table above."),
    fill("u-fill", "Your turn: one cell of the table", [
        "The cell above contains $3$, the one on the left $2$, and the one on the diagonal $2$.", ("The letters are *different*. What does the way from above cost?", "4"), ("And the way from the left?", "3"), ("And the diagonal way?", "3"), ("So what goes into the cell?", "3"), ("What would go into it if the letters were *the same*?", "2")],
        "With the same letters, the diagonal way is free, and it's never worse than the other two."),
    callout("u-spell", "definition", "From a distance to a spelling corrector", r"""
For *milc*, both *milk* and *mild* are only one step away. Which one was meant? Bayes' theorem (A5.2) puts the question in order. We're looking for the intended word $w$ that's most probable, given the typed word $x$:

$$\hat w = \arg\max_w \; P(w) \cdot P(x \mid w)$$

- **$P(w)$: how frequent is the word anyway?** You count this in a large amount of text.
- **$P(x \mid w)$: how easily does this error happen?** Neighbouring keys, letters that sound alike, doubled letters.

This is called the **[[noisy channel]]**: a word has been sent, it got damaged on the way, and we work out what was sent. If you have no data about errors, take the simplest version: words at distance 1 come before words at distance 2, and among the same distance, the most frequent one wins.

**Where do the candidates come from?** Either you compare with the whole dictionary, or you create all the words that are one step away. For a word with 4 letters, there are 4 deletions, 3 swaps, $4 \cdot 25$ replacements and $5 \cdot 26$ insertions. That's at most 237, and you only keep those that exist."""),
    worked("u-we-spell", "milk or mild?", [
        ("How frequent are they?", r"On this menu, *mild* makes up 9% of all the words, and *milk* 4%: $P(\text{mild}) = 0.09$, $P(\text{milk}) = 0.04$."),
        ("Only with the frequency", r"*mild* wins, by more than a factor of 2."),
        ("How easily does the error happen?", r"*c* and *k* often sound the same, so let's say $P(\text{milc} \mid \text{milk}) = 0.002$. *c* and *d* are merely neighbours on the keyboard: $P(\text{milc} \mid \text{mild}) = 0.0005$."),
        ("Multiply", r"*milk*: $0.04 \cdot 0.002 = 0.00008$. *mild*: $0.09 \cdot 0.0005 = 0.000045$."),
        ("The decision", r"*milk* wins, with a probability of $\frac{8}{8 + 4.5} = 64\%$. That's not very certain. With 64%, a polite program doesn't correct anything. It asks: *Did you mean milk?*")],
        "The distance only tells you what's possible. Which correction is probable depends on the words people use, and on the mistakes they make. Both have to be counted in your own data.",
        "A guest types *milc*. At this stall, *mild* (as in *mild chai*) is written more often than *milk*. Which word should the program suggest? The error probabilities are invented for this example."),
    counter("u-counter-names", "A better dictionary doesn't make every correction right",
            "If a word isn't in the dictionary, it's a typing error, so it should be replaced by the nearest word that exists.",
            "Names, new products and words from other languages aren't in the dictionary either, and they're often the most important ones in the text. A corrector that turns an unknown dish into a well-known one does more harm than a typing error. And the other way round, *I'd like a hot tee* contains only real words, although one of them is wrong. So count two things: how many errors were repaired, and how many correct words were damaged."),

    callout("u-harm", "key-idea", "Part 5: When cleaning harms", r"""
Each step so far makes different texts equal. That's useful as long as the difference doesn't matter. If it does, the model can never get it back.

A classic example is the list of **[[stop words]]**: frequent words such as *the, and, is, of*, which many recipes remove first. Look into such a list, though. The one of NLTK, a much-used Python library, also contains *not*, *no*, *but*, *don't* and *very*. From

*"The chai was not good, but the samosa was."*

only *"chai good samosa"* is left. The opposite of what was meant!

Is that only a nice example, or does it really matter? We've measured it: 10,662 sentences from film reviews, each one positive or negative. The model is logistic regression on TF-IDF (B7.1), always with the same settings. Only the cleaning changes."""),
    compare("u-table-measured", "Share of correct answers on new sentences (3 times 5-fold cross-validation)", ["Cleaning", "Single words", "Words and pairs", "Columns (single words)"], MEASURED),
    worked("u-we-measured", "Reading the table honestly", [
        ("Stop words", f"Without them, the accuracy falls by about {acc('words only') - acc('without stop words'):.1f} points, and it falls in every one of the repetitions. The recipe that's recommended so often does harm here."),
        ("Stemming", f"It helps by about {acc('stemmed') - acc('words only'):.1f} points, and the table gets 29% narrower. With only a few thousand sentences, many word forms occur just once, so it's good to bring them together."),
        ("Punctuation", "Makes no difference here, neither better nor worse. In these texts, there are hardly any *!!!* or emoji. With chat messages, this could be different."),
        ("How large are these effects?", "Small! All the results lie between 75.9% and 77.8%. A different way of cleaning isn't going to save a weak model, and more data would bring much more."),
        ("What may you conclude?", "That it was like this for *short opinions*, with *this* model. For sorting news by topic, *not* hardly matters, and a shorter table may be worth more.")],
        "Cleaning is a setting like the learning rate. Don't believe a recipe, and don't believe this table either. Measure it on your own task.",
        "Which steps help with recognising opinions, which ones harm, and how much does it matter at all?"),
    compare("u-table-which", "What to do for which task", ["Task", "Do", "Better not"], [
        ["Search box", "NFC, small letters, stemming, correct typing errors or suggest something", "Throw unknown words away: these are often names"],
        ["Topics, TF-IDF", "Small letters, stemming or lemmas, remove very frequent words with `max_df`", "Use a ready-made list of stop words without reading it"],
        ["Opinions", "Keep *not*, emoji, and perhaps *!!!*", "Remove stop words"],
        ["Finding names (D3.3)", "Keep capital letters and punctuation", "Small letters: *Rose* and *rose* become the same"],
        ["Language models (D4, E)", "NFC, repair broken characters, remove doubles. Then the tokenizer that belongs to the model", "Everything else: the model was trained with normal texts"]]),
    callout("u-traps", "warning", "Traps at work", r"""
**Cleaned differently in training and in use.** The most frequent mistake of all, and it gives no error message: the notebook removes punctuation, the app doesn't, and the model works badly for no visible reason. So write **one** function, and save it together with the model (B6.3, B7.7).

**A new version of the library.** Tokenizers and stemmers change. Fix the versions, and keep 20 nasty texts together with their expected tokens as a test.

**Invisible characters.** The non-breaking space `U+00A0` and the zero-width space `U+200B` come from web pages. *chai* with such a character inside looks normal and is never found. But don't delete everything that's invisible: the joiner `U+200D` holds the family emoji together, and some Indian scripts need it, too.

**Nothing left.** After cleaning, a message that only says *👍* is empty. Count such cases before you train, and decide what should happen to them.

**Doubles.** Only after cleaning do you see that *Great chai!!* and *great chai* are the same text. If one of them is in the training and one in the test, that's a leak (B1.2)."""),
    callout("u-tools", "note", "Ready-made tools", r"""
- **`re`** is part of Python, and for prices, links and short forms, it's often all you need. The package **`regex`** knows more about Unicode: there, `\X` stands for one character as a person sees it.
- **NLTK** has the Porter stemmer, its successor *Snowball* for about 15 languages, and many lists and dictionaries. Good for learning and for comparing.
- **spaCy** does everything in one go (tokens, sentences, lemmas, word classes), quickly and for many languages. It's made for real use.
- **RapidFuzz** calculates edit distances very quickly.
- **`ftfy`** repairs texts such as *cafÃ©*, in which the bytes were read with the wrong table.

Ask each of them the same questions first: what happens to *didn't*, to *₹1,250.50*, and to *चाय*?"""),
    deeper("u-deeper", "Look-alikes, slow patterns, and fast distances", r"""
**Letters that look the same.** The Cyrillic *а* (`U+0430`) can't be told apart from the Latin *a*. Spammers use this to get words past a filter, and swindlers to imitate web addresses. NFKC doesn't help, because these are really different letters. A simple check goes a long way: does a single word contain letters from two scripts?

**A pattern that never ends.** `(a+)+b` looks harmless. On a text with 30 times *a* and no *b*, Python tries out about $2^{30}$ ways of dividing up the *a*s, and the program stands still. If strangers can send you texts, that's a security hole (*ReDoS*). Avoid repetitions inside repetitions, and limit the length of the input.

**Comparing with a large dictionary.** Filling in a table for each of 500,000 words takes too long. If you only want to know whether the distance is at most 2, a narrow strip along the diagonal is enough, and you can stop as soon as a whole row is larger than 2. Storing the words as a tree of letters helps as well, because words with the same beginning then share the first rows.

**Different costs.** Nothing says that each step has to cost 1. If *replace* costs 2, it's as expensive as deleting and inserting, and the distance then depends only on the longest common sequence of letters. If you take $-\log P$ of each error as its cost, the cheapest way through the table is the most probable explanation of the error. So the noisy channel and the edit distance are the same calculation in the end.

**Beyond words.** The same table compares DNA sequences in biology, finds the changed lines between two versions of a program, and measures how well a computer understands speech (*word error rate*: the edit distance between sentences, counted in words)."""),
    case_study(r"""
**Large language models** aren't an exception. The texts from the web are cleaned before the training: menus and advertising out, broken characters repaired, doubles removed, languages recognised. Much of this is done with simple rules like the ones in this chapter, because they have to run over billions of pages.

**Search engines and shops** live on correcting typing errors. Whoever types *cardmom* and sees *0 results* goes somewhere else. But the correction must never hide what was really typed, and so you often see: *Showing results for cardamom. Search instead for cardmom.*

**Fairness.** A program that was only tested with English loses whole words in other languages, as you saw with Hindi. The model then seems to be *bad at Hindi*, although it has never been shown a single complete Hindi word."""),
    summary(["A person, `len()` and a file count characters differently. Always normalise with NFC, and always keep the original.", "A good tokenizer tries the special cases first: links, short forms, numbers, and then words.", r"Test every pattern with every language of your users. `\w+` cuts Hindi words into pieces.", "Stemming cuts by rules and lemmatization looks things up. Both bring word forms together.",
             "The edit distance is filled in row by row, from three neighbours. A spelling corrector also needs the frequency of the words.", "Cleaning throws information away. Measure whether it helps, and do exactly the same in training and in use."],
            [r"D_{ij} = \min(D_{i-1,j} + 1, \; D_{i,j-1} + 1, \; D_{i-1,j-1} + [a_i \ne b_j])", r"\hat w = \arg\max_w P(w)\,P(x \mid w)"]),
]

# ---------- Reinforce ----------
assert tokens("It’s 20% off at cafe\u0301 No. 7!") == ["It's", "20", "%", "off", "at", "café", "No", ".", "7", "!"]
assert table("tean", "tea")[-1][-1] == 1 and table("tean", "ten")[-1][-1] == 1 and near(0.0005 * 0.004, 2e-6, 1e-12)
T1 = table("tae", "tea")
assert T1 == [[0, 1, 2, 3], [1, 0, 1, 2], [2, 1, 1, 1], [3, 2, 1, 2]] and table("tae", "tea", True)[-1][-1] == 1

REINFORCE = ([
    trace_block("r-trace", "From a message to numbers", TRACE, ["The message, as it was typed.", "Everything in small letters.", "Everything that isn't a letter becomes a space.", "Cut at the spaces. How many spaces there are doesn't matter.", "Each word once: the vocabulary.", "All the words, including repetitions.", "Only the different ones.", "How often does chai occur?"], [(5, "n_tokens"), (6, "n_types"), (7, "chai")]),
    runnable("r-code-tokens", "A tokenizer that says which rule it has used", CODE_TOKENS, ()),
    runnable("r-code-edit", "The edit-distance table, and the nearest word on the menu", CODE_EDIT, ()),
    runnable("r-code-work", "The way you'd do it at work: a frozen test finds the difference", CODE_WORK, ()),
    spot("Find the flaw", ["From *tee* to *tea*, it's 1 step: replace the last letter.", "From *tea* to *teas*, it's also 1 step: insert an *s*.", "From *tee* to *teas*, it can therefore be 3 steps, because these words have different lengths.", "Nobody can find a way from *tee* to *teas* with only 1 step."], 2,
         "You can simply go by way of *tea*, and that's 1 + 1 = 2 steps. A detour can never be shorter than the distance, so the distance is at most 2. This is the triangle inequality you know from norms (A2.1), and the edit distance fulfils it, too. The last line is right: one step can't change a letter and insert one."),
    matching("What's this step called?", [("e + accent → é", "Unicode normalisation (NFC)"), ("Cut *chai, please* into three pieces", "Tokenization"), ("studies → studi", "Stemming"), ("went → go", "Lemmatization"), ("suger → sugar, because it's 1 step away and frequent", "Spelling correction")],
             "The first step changes nothing for a person. All the others make a decision."),
    cards([("What does `len('चाय')` count?", "Code points: 3. A person sees 2 characters, and a file needs 9 bytes."), ("Which normalisation may you always use?", "NFC. It only joins what belongs together."), ("In which order do the alternatives of a tokenizer stand?", "The most special one first: links, short forms, numbers, words, everything else."), ("What's the difference between a stem and a lemma?", "A stem is cut off by rules and may be no word at all. A lemma is the form in the dictionary."),
           ("From which three neighbours does a cell of the edit table come?", "Above (delete), left (insert), diagonal (keep or replace)."), ("What does the noisy channel multiply?", "How frequent the word is, and how easily this error happens."), ("Why can removing stop words do harm?", "The lists often contain *not*, *no* and *but*."), ("How do you protect yourself from a difference between training and use?", "One single function for both, fixed versions, and a small test with nasty texts.")]),
    explain("A friend says: *\"First I always put everything into small letters, and remove punctuation and stop words. That's simply good style.\"* Explain in 3–5 sentences what you think about it.", "Each of these steps makes different texts equal, and that's only good if the difference doesn't matter for the task. With opinions, it does matter: a list of stop words often contains *not*, and without it, *not good* turns into *good*. For finding names, you need the capital letters. So I'd start with as little cleaning as possible, always with NFC, and add each further step only if it helps on validation data. And the same function has to run in training and in use.",
            ["Cleaning makes different things equal, so it throws information away", "An example in which this does harm (not, names, emoji)", "It depends on the task, so measure it", "The same function in training and in use"]),
], practices([
    ("calculator", r"(a) Fill in the whole table for *tae* → *tea*. (b) Which steps does the way back show? Is there more than one shortest way? (c) What's the distance if swapping two neighbours costs 1? (d) A word has 6 letters. How many candidates that are one step away do you create at most, including swaps?",
     r"""**(a)** Rows: *t, a, e*. Columns: *t, e, a*.

- Top row: $0, 1, 2, 3$
- Row *t*: $1, 0, 1, 2$
- Row *a*: $2, 1, 1, 1$
- Row *e*: $3, 2, 1, 2$

The distance is $2$.

**(b)** There are three shortest ways. Keep *t*, and replace both of the other letters. Or keep *t*, insert *e*, keep *a*, and delete the *e* at the end. Or keep *t*, delete *a*, keep *e*, and insert *a* at the end. The table always gives you *one* distance, but not always only one explanation.

**(c)** $1$: swap *a* and *e*.

**(d)** 6 deletions, 5 swaps, $6 \cdot 25 = 150$ replacements and $7 \cdot 26 = 182$ insertions: together $343$. Some of them are the same word, so it's *at most* 343. And at a distance of 2, you'd do the same thing again with each one of them, which already makes more than 100,000."""),
    ("search", r"You get 50,000 messages from guests, collected from a web form, an old app, and scanned paper cards. Somebody has found *cafÃ©*, *ﬁne* (with the single character *ﬁ*), and *chai* that isn't found by a search for *chai*. What has happened in each case? Write down the order of your cleaning steps, and say why it has to be this order.",
     r"""**What has happened:**

- *cafÃ©*: the text was saved as UTF-8 and read as Latin-1. The bytes are still all right.
- *ﬁne*: the scanner or the PDF file has used the typographic character `U+FB01`. NFKC turns it into two letters.
- *chai* that isn't found: an invisible character (`U+200B`), a non-breaking space right behind it, or a Cyrillic *а*. Print the code points, and you'll know.

**The order:**

1. *Save the original,* in a column of its own.
2. *Repair the wrong encoding* (best of all: read the file again with the right one). This has to come first, because each later step would treat *Ã* as a real letter.
3. *Normalise:* NFC for everybody. NFKC only for the copy that's used for searching.
4. *Invisible characters:* turn the non-breaking space into a normal one, and delete `U+200B`. Leave `U+200D` alone.
5. *Tokenize.* Only now, because the pattern relies on the apostrophes and accents being uniform.
6. *Small letters, stemming,* if the task calls for it. After the tokenizer, because it may need the capital letters, for the ends of sentences, for example.
7. *Look for doubles,* on the cleaned text, and only then divide into training and test.

After each step, count how many messages have changed, and read 20 of them. If a step changes 40% of the texts although you expected 1%, something's wrong."""),
    ("help", r"The spelling corrector of a pharmacy website corrects the names of medicines. In the test, 92% of the typing errors are repaired correctly. The team wants the program to replace the words automatically from tomorrow. What do you say? What would you measure before, and what would you build instead?",
     r"""**Stop.** There are many medicines whose names differ in only one or two letters and that do completely different things. So the nearest word can be a dangerous one, and the corrector would be *certain* of it.

**What the 92% don't say:**
- What happens to the other 8%? *Not corrected* is harmless. *Corrected to a different medicine* isn't. These two belong in separate columns.
- What happens to words that were typed correctly but aren't in the dictionary, such as a new medicine? They'd be changed into an old one.
- How were the errors in the test created? If somebody swapped letters at random, this has little to do with what people really type.

**What I'd measure:** the share of wrong *changes* among all the changes, and separately for pairs of names that are close to each other. I'd make a list of all the pairs in the dictionary with a distance of 2 or less, and look at it together with a pharmacist.

**What I'd build:** never replace, only suggest. Show two or three candidates, with what each one is used for, so that people notice a mistake. If two medicines are about equally near, always ask. And the exact text that was typed stays visible.

**The general lesson:** the same technique may be excellent for a tea menu and irresponsible here. It isn't the accuracy that decides, but what a mistake costs (B1.6)."""),
    ("help", "**An open problem. There's no recipe this time.** A hospital in Bengaluru wants to find out from 200,000 short notes by nurses which complaints patients mention most often after an operation. The notes are in English, Kannada and Hindi, often mixed within one sentence, with many abbreviations (*pt c/o pain abd*, which means *patient complains of pain in the abdomen*), and written in a hurry. How do you clean them? What do you leave as it is? How do you find out whether your cleaning has destroyed something?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. Read first.** 200 notes, drawn at random from all the wards and shifts, together with a nurse. Without her, you don't know that *c/o* means *complains of*. Write down what you see: languages, abbreviations, numbers with units, typing errors.

**2. Protect what's important.** *no pain* and *pain* must never become the same, so no list of stop words. *10 mg* and *1.0 mg* differ by a dot, so numbers and units stay exactly as they are. And don't automatically correct anything that could be the name of a medicine.

**3. Abbreviations** need a list, made by the people who use them. Some have several meanings, depending on the ward: then the ward belongs in the rule.

**4. The languages.** NFC for all of them. The tokenizer has to allow the vowel signs of Devanagari *and* Kannada, which is a different range of code points. Many people write Kannada and Hindi with Latin letters, and everybody spells it a little differently. Here, the edit distance or groups of letters (B7.1) help more than a dictionary. First count how often this occurs.

**5. Group word forms carefully.** *pain, pains, painful* may go together. Instead of a stemmer, a hand-made table for the 300 most frequent words would be my choice: it can be checked, and the nurses can correct it.

**6. Has something been destroyed?** Take 300 notes, and let two nurses write down the complaints from the *original*. Then let your program do it with the cleaned text, and compare, separately for each language. If it's clearly worse for Kannada, that's not a footnote, but a mistake that affects real patients.

**7. Privacy.** Names, telephone numbers and room numbers have to go *before* anybody works with the notes. But a pattern never finds all of them, so the data stay inside the hospital all the same.

If you've thought of reading first and of comparing with the original at the end, you've understood the main idea. If you've planned the comparison separately for each language, you're thinking like somebody who does this for a living."""),
]))

# ---------- Practice ----------
assert len("₹20".encode()) == 5 and len("दूध") == 3 and len("दूध".encode()) == 9
assert len(re.findall(r"\d+", "12 cups, Rs. 1,499.50")) == 4 and table("gigner", "ginger")[-1][-1] == 2 and table("glass", "glas")[-1][-1] == 1
assert len(table("lemon", "lemonade")) * len(table("lemon", "lemonade")[0]) == 54 and table("lemon", "lemonade")[-1][-1] == 3
assert table("boil", "oil")[-1][-1] == 1
assert 5 + 4 + 5 * 25 + 6 * 26 == 290 and near(0.03 * 0.001 / (0.03 * 0.001 + 0.01 * 0.001), 0.75)

PRACTICE = (maths([
    (r"How many bytes does *₹20* need in UTF-8? The sign ₹ is the code point `U+20B9`.", "5", 0.001, "Look up in which of the four ranges the code point of the sign lies, and do the same for the digits."),
    (r"The Hindi word *दूध* (*milk*) consists of the letter *द*, the vowel sign *ू* and the letter *ध*. What does `len()` return?", "3", 0.001, "Python counts code points, and a vowel sign has one of its own."),
    (r"How many pieces does `\d+` find in *12 cups, Rs. 1,499.50*?", "4", 0.001, r"`\d+` stops at every character that isn't a digit, also at commas and dots."),
    (r"What's the edit distance between *boil* and *oil*?", "1", 0.001, "Compare the lengths first: how many letters have to disappear at least?"),
    (r"And between *gigner* and *ginger*, without swapping?", "2", 0.001, "Write the two words below each other, and look at the places where the letters differ."),
    (r"In the edit table, the neighbours of a cell are $4$ (above), $3$ (left) and $4$ (diagonal), and the two letters are the same. What goes into the cell?", "4", 0.001, "Calculate the cost of all three ways and take the smallest one. Which one is free if the letters are the same?"),
    (r"How many cells does the edit table of *lemon* and *lemonade* have, including the row and the column for the empty word?", "54", 0.001, "Each side is one longer than its word."),
    (r"A word with 5 letters: how many candidates that are one step away are created at most, including swaps (26 letters)?", "290", 0.001, "Add up deletions, swaps of neighbours, replacements by another letter, and insertions at every possible place."),
    (r"*tean* was typed. $P(\text{tea}) = 0.03$ and $P(\text{ten}) = 0.01$, and both errors have the probability $0.001$. What's the probability that *tea* was meant, if only these two come into question?", "0.75", 0.005, "Multiply the prior by the error probability for both words, and divide by the sum (A5.2)."),
]), coding([
    ("Write `same(a, b)`: do two texts mean the same for a search? Spellings of accents, capital letters, curved apostrophes (`\\u2019`) and the number of spaces shouldn't matter, but everything else should.",
     "import unicodedata\n\ndef same(a, b):\n    # TODO\n    pass\n\nprint(same('Cafe\\u0301  Meena', 'caf\\u00e9 meena'))",
     "import unicodedata\n\ndef simple(s):\n    s = unicodedata.normalize('NFC', s).casefold().replace('\\u2019', \"'\")\n    return ' '.join(s.split())\n\ndef same(a, b):\n    return simple(a) == simple(b)\n\nprint(same('Cafe\\u0301  Meena', 'caf\\u00e9 meena'))",
     "assert same('chai', 'chai') is not None, 'nothing is returned yet'\nassert same('Cafe\\u0301  Meena', 'caf\\u00e9 meena') is True, 'an accent can be written in two ways: bring both texts into the same form'\nassert same('I didn\\u2019t', \"i DIDN'T\") is True, 'the curved apostrophe and the straight one should be the same'\nassert same(' two   chai ', 'two chai') is True, 'spaces at the edges and double spaces should not matter'\nassert same('chai', 'chais') is False and same('cafe', 'caf\\u00e9') is False, 'an accent must not simply disappear'\nassert same('\\u091a\\u093e\\u092f', '\\u091a\\u092f') is False, 'vowel signs in Hindi are important'",
     ["Write a helper function that brings *one* text into a simple form, and compare the two results.", "`' '.join(s.split())` removes superfluous spaces."]),
    ("Write `prices(text)`: return all the prices as numbers (`float`). A price has `₹` or `Rs` or `Rs.` in front of it, perhaps a space, and the number may have commas and decimals. Other numbers don't count.",
     "import re\n\ndef prices(text):\n    # TODO\n    pass\n\nprint(prices('Chai \\u20b920, big pot Rs. 1,250.50, call 98450'))",
     "import re\n\ndef prices(text):\n    found = re.findall(r'(?:\\u20b9|\\bRs\\b\\.?)\\s*(\\d+(?:,\\d+)*(?:\\.\\d+)?)', text)\n    return [float(p.replace(',', '')) for p in found]\n\nprint(prices('Chai \\u20b920, big pot Rs. 1,250.50, call 98450'))",
     "assert prices('\\u20b920') is not None, 'nothing is returned yet'\nassert prices('Chai \\u20b920, big pot Rs. 1,250.50, call 98450') == [20.0, 1250.5], f\"got {prices('Chai \\u20b920, big pot Rs. 1,250.50, call 98450')}: is the large price in one piece, and the phone number left out?\"\nassert prices('Rs 30 or \\u20b9 1,25,000') == [30.0, 125000.0], 'Rs without a dot, a space behind the sign, and commas in the Indian way'\nassert prices('Only \\u20b915.') == [15.0], 'the full stop at the end of a sentence does not belong to the number'\nassert prices('no price, 5 cups') == []",
     ["Build it up from left to right: the sign, perhaps spaces, the number.", "With normal brackets around the number, `findall` only returns the number. Remove the commas before you use `float`."]),
    ("Write `sentences(text)`: split after `.`, `!`, `?` or `।` if a space follows, and after that anything but a small letter or a digit. Never split after the titles *Dr.*, *Mr.* and *Mrs.*",
     "import re\n\ndef sentences(text):\n    # TODO\n    pass\n\nprint(sentences('Dr. Rao paid Rs. 50 at 5 p.m. He left.'))",
     "import re\n\ndef sentences(text):\n    out = []\n    for piece in re.split(r'(?<=[.!?\\u0964])\\s+(?![a-z0-9])', text.strip()):\n        if out and re.search(r'\\b(?:Dr|Mr|Mrs)\\.$', out[-1]):\n            out[-1] += ' ' + piece\n        else:\n            out.append(piece)\n    return out\n\nprint(sentences('Dr. Rao paid Rs. 50 at 5 p.m. He left.'))",
     "assert sentences('Hot!') is not None, 'nothing is returned yet'\n_r = sentences('Dr. Rao paid Rs. 50 at 5 p.m. He left.')\nassert _r == ['Dr. Rao paid Rs. 50 at 5 p.m.', 'He left.'], f'got {_r}'\nassert sentences('Hot! Really? Yes.') == ['Hot!', 'Really?', 'Yes.'], 'the punctuation stays with its sentence'\nassert sentences('It costs 3.50 rupees.') == ['It costs 3.50 rupees.'], 'no space behind the dot, so no end'\nassert sentences('\\u091a\\u093e\\u092f \\u0917\\u0930\\u092e \\u0939\\u0948\\u0964 \\u0906\\u0913\\u0964') == ['\\u091a\\u093e\\u092f \\u0917\\u0930\\u092e \\u0939\\u0948\\u0964', '\\u0906\\u0913\\u0964'], 'Hindi ends a sentence with its own sign'\nassert sentences('Ask Mrs. Iyer or Mr. Khan. They know.') == ['Ask Mrs. Iyer or Mr. Khan.', 'They know.']",
     ["`(?<=[.!?])` means: one of these characters stands right in front of this place. `(?![a-z0-9])` means: none of these follows.", "First split too often. Then go through the pieces, and join a piece to the one before if that one ends with a title."]),
    ("Write `measure(word)`: Porter's measure $m$, so the number of times a group of vowels is followed by a group of consonants. Vowels are *a, e, i, o, u*, and *y* if there's a consonant right in front of it.",
     "def measure(word):\n    # TODO\n    pass\n\nprint(measure('lemon'))",
     "def measure(word):\n    kinds = ''\n    for i, c in enumerate(word):\n        vowel = c in 'aeiou' or (c == 'y' and i > 0 and kinds[i - 1] == 'c')\n        kinds += 'v' if vowel else 'c'\n    return kinds.count('vc')\n\nprint(measure('lemon'))",
     "assert measure('tea') is not None, 'nothing is returned yet'\nassert measure('tea') == 0 and measure('milk') == 1\nassert measure('lemon') == 2\nassert measure('ginger') == 2, 'ng is one group: count the changes, and not the letters'\nassert measure('spicy') == 1, 'the y after a consonant is a vowel'\nassert measure('boy') == 1, 'the y after a vowel is a consonant'\nassert measure('') == 0",
     ["First write a string that only consists of `c` and `v`, one for each letter.", "Each change from vowel to consonant is exactly one place with `vc`."]),
    ("Write `word_errors(said, heard)`: the edit distance between two *sentences*, counted in whole words. This is how speech recognition is judged. Return the distance divided by the number of words in `said`, rounded to 3 decimals.",
     "def word_errors(said, heard):\n    # TODO\n    pass\n\nprint(word_errors('two hot chai please', 'two hot tie please'))",
     "def word_errors(said, heard):\n    a, b = said.split(), heard.split()\n    row = list(range(len(b) + 1))\n    for i, x in enumerate(a, 1):\n        new = [i]\n        for j, y in enumerate(b, 1):\n            new.append(min(row[j] + 1, new[j - 1] + 1, row[j - 1] + (x != y)))\n        row = new\n    return round(row[-1] / len(a), 3)\n\nprint(word_errors('two hot chai please', 'two hot tie please'))",
     "assert word_errors('a b', 'a b') is not None, 'nothing is returned yet'\nassert word_errors('two hot chai please', 'two hot tie please') == 0.25, 'one of four words is wrong. Are you comparing words, and not letters?'\nassert word_errors('two chai', 'two chai') == 0\nassert word_errors('two hot chai please', 'hot chai please') == 0.25, 'only one word is missing at the front. Comparing place by place would call all of them wrong'\nassert word_errors('chai', 'a cup of chai') == 3.0, 'this measure can be larger than 1'",
     ["It's the same table as for words. Only the letters have become words.", "`split()` turns both sentences into lists, and the formula works for lists as well."]),
]), concepts([
    ("A search for *café* only finds some of the texts that contain this word. What do you check first?", ["Whether the texts contain stop words", "Whether the accent is stored in two different ways, and whether both sides are normalised with NFC", "Whether the edit distance is too small", "Whether the computer has enough memory"], 1, "On the screen, both look the same. Print the code points, and you'll see the difference."),
    ("You want to recognise whether a review is positive or negative. Which step is the most dangerous one?", ["NFC", "Replacing curved apostrophes by straight ones", "Removing a ready-made list of stop words", "Small letters"], 2, "Many of these lists contain *not*, *no* and *but*. In our measurement, this cost about one point."),
    ("Your corrector proposes *the* for *tee*, because *the* is the most frequent word in the dictionary. What would improve this the most at a tea stall?", ["A larger dictionary", "Counting the words in the stall's own messages, and how often which error occurs", "Allowing a distance of 3", "Removing short words"], 1, "Both factors of the noisy channel depend on who writes, and about what. A larger dictionary even brings more wrong candidates."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which statements about Unicode and UTF-8 are true? Select all.", [0, 2, 3], "An emoji may consist of several code points, and NFC only joins equal spellings: nothing gets lost.", {"options": ["`len()` in Python counts code points", "Every character needs exactly 2 bytes in UTF-8", "Two texts may look exactly the same and still be different", "English letters need 1 byte, and Hindi letters need 3", "NFC removes all the accents"]}),
    ("numerical", "Numerical", "What's the edit distance between *tea* and *teas*?", "1", "Insert the *s* at the end.", {"tolerance": 0.001}),
    ("true-false", "Theory", r"In Python, the pattern `\w+` splits texts into whole words in every language that puts spaces between its words.", 1, r"False. In Hindi and many other Indian languages, vowel signs are marks, and `\w` doesn't contain them. The words fall to pieces.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", "In an edit table, the cell above contains 2, the one on the left 4, and the one on the diagonal 3. The letters are different. What goes into the cell?", "3", r"$\min(2 + 1, \; 4 + 1, \; 3 + 1)$.", {"tolerance": 0.001}),
    ("mcq", "Practical", "A model for opinions works well in the notebook and badly in the app. The weights are the same. What's the most probable reason?", 2, "Different tokens mean that the model sees words it has never learned. No error message appears.", {"options": ["The app is too slow", "The learning rate was too high", "The text is cleaned differently in the app than in the training", "UTF-8 needs too many bytes"]}),
    ("numerical", "Numerical", r"*limw* was typed. $P(\text{lime}) = 0.02$ and the error has the probability $0.003$. $P(\text{limb}) = 0.01$ and the error has the probability $0.002$. Only these two come into question. What's the probability that *lime* was meant? (2 decimals)", "0.75", r"$\frac{0.00006}{0.00006 + 0.00002}$", {"tolerance": 0.005}),
    ("debugging", "Coding", "This tokenizer should keep links in one piece, but it cuts them up. Why?", 1, "A regular expression takes the first alternative that fits. *https* already fits as a word.", {"code": "pattern = r\"\\w+|https?://\\S+|[^\\w\\s]\"\nre.findall(pattern, 'see https://chai.example/menu')", "options": ["`\\S+` doesn't contain any dots", "The alternative for words stands in front of the one for links", "The brackets are missing", "`findall` can't find any links"]}),
    ("interpretation", "Intuition", "After stemming, a search for *organ* (medicine) also finds many texts about the *organization* of events. What has happened?", 0, "Two words with different meanings have got the same stem.", {"options": ["The stemmer has cut off too much, and two meanings have fallen together", "The stemmer has cut off too little", "The texts weren't normalised with NFC", "The edit distance was too large"]}),
    ("ordering", "Practical", "Bring the steps of a careful cleaning into the right order.", [2, 0, 3, 1], "First save, then make everything uniform, then cut, and change word forms only at the end.", {"items": ["Normalise with NFC, and make spaces and apostrophes uniform", "Small letters and stemming, if it helps on validation data", "Save the original text in a column of its own", "Split into tokens"]}),
    ("interview", "Practical", "An interviewer asks: *\"You're given a million raw customer messages and should train a classifier. How do you preprocess the text?\"* Write your answer, then tick the points you covered.",
     ["Look at real samples first, including different languages, and keep the raw text", "Fix encoding, apply Unicode NFC, unify whitespace and apostrophes", "Choose the tokenizer for the task, and check numbers, links, emoji and non-English text", "Treat lowercasing, stemming and stop-word removal as choices to validate, since they can remove signal such as negation", "Ship one shared function for training and serving, with pinned versions and a regression test", "Remove duplicates before splitting into train and test"], "A good answer begins with a question: what's the task, and which languages do the customers write in?", {}),
])

STARTER = '''import re
import unicodedata

# The special cases first, the general ones last. Write one alternative per line, each one beginning with |
PATTERN = re.compile(
    r"\\w+"
)


def normal(text):
    # TODO: NFC, curved apostrophes (U+2019) become straight ones, the zero-width space (U+200B) disappears,
    # and every group of spaces (also the non-breaking one) becomes ONE normal space
    pass


def tokens(text):
    # TODO: all the pieces that PATTERN finds in normal(text). These have to stay in one piece:
    #   links (without the punctuation behind them), #hashtags and @names
    #   short forms: U.S.A.  p.m.  and  Dr.  Mr.  Mrs.  Rs.
    #   numbers such as 1,250.50     words such as didn't, masala-chai and words in Hindi
    # Every other character that isn't a space is a token of its own
    pass


def table(a, b, swaps=False):
    # TODO: the complete edit-distance table, as a list of lists. D[i][j] belongs to the first i letters of a and the first j of b.
    # With swaps=True, swapping two neighbouring letters also costs 1: look at D[i-2][j-2]
    pass


def steps(a, b):
    # TODO: go back through table(a, b), and return the steps in the order of the word:
    # ("keep", x, x), ("replace", x, y), ("insert", "", y) or ("delete", x, "")
    pass


def correct(word, counts):
    # counts is a dictionary {word: how often}. TODO:
    # a known word stays. Otherwise: the most frequent word at distance 1 (with swaps).
    # If there's none, and the word has at least 5 letters: the most frequent one at distance 2. Otherwise leave it as it is
    pass


def correct_text(text, counts):
    # TODO: the tokens of the text, corrected. Only touch tokens that consist of small letters only
    pass


# ---- the demo ----
COUNTS = {"the": 2000, "and": 1500, "chai": 900, "mild": 900, "with": 700, "tea": 600, "please": 500, "two": 450, "milk": 400, "sugar": 350, "ginger": 300,
          "samosa": 280, "hot": 200, "less": 180, "from": 150, "glass": 130, "without": 120, "extra": 110, "lemon": 90, "cardamom": 80, "cold": 60}
TYPED = {"chia": "chai", "suger": "sugar", "gigner": "ginger", "samsa": "samosa", "cadamom": "cardamom", "plese": "please", "lemmon": "lemon", "wihtout": "without", "hto": "hot", "milc": "milk", "tae": "tea", "tee": "tea"}
RIGHT = ["kesar", "roti", "tulsi", "honey", "bun", "malai", "wit", "told", "class", "cola"]
if tokens("a") is not None:
    print(tokens("Dr. Rao didn\\u2019t pay \\u20b91,250.50 at 5 p.m., see https://chai.example/menu?id=3. \\u091a\\u093e\\u092f \\u0905\\u091a\\u094d\\u091b\\u0940 \\u0925\\u0940\\u0964"))
if steps("a", "b") is not None:
    print(" ".join({"keep": x, "replace": f"[{x}>{y}]", "insert": f"[+{y}]", "delete": f"[-{x}]"}[k] for k, x, y in steps("cadamon", "cardamom")))
if correct("a", COUNTS) is not None:
    wrong = [f"{t} -> {correct(t, COUNTS)}" for t, w in TYPED.items() if correct(t, COUNTS) != w]
    print(f"errors repaired: {len(TYPED) - len(wrong)} of {len(TYPED)}. Not repaired:", ", ".join(wrong))
    harmed = [f"{w} -> {correct(w, COUNTS)}" for w in RIGHT if correct(w, COUNTS) != w]
    print(f"right, but not in the dictionary, and damaged: {len(harmed)} of {len(RIGHT)}:", ", ".join(harmed))
'''
M1 = r"""assert normal('a') is not None, 'normal returns nothing yet'
assert normal('cafe\u0301') == 'caf\u00e9', 'letter and accent have to be joined (NFC)'
assert normal(' two\u00a0 \n chai ') == 'two chai', 'every group of spaces becomes one normal space'
assert normal('didn\u2019t') == "didn't" and normal('ch\u200bai') == 'chai', 'the curved apostrophe, and the invisible space inside a word'
assert normal('\U0001F468\u200d\U0001F469') == '\U0001F468\u200d\U0001F469', 'the joiner U+200D has to stay: it holds emoji together'
assert tokens('a') is not None, 'tokens returns nothing yet'
def _same(text, wanted):
    got = tokens(text)
    assert got == wanted, f'for {text!r} you get {got}, but it should be {wanted}'
_same('Hot chai!', ['Hot', 'chai', '!'])
_same('I didn\u2019t order masala-chai.', ['I', "didn't", 'order', 'masala-chai', '.'])
_same('Rs. 1,250.50, or 3.', ['Rs.', '1,250.50', ',', 'or', '3', '.'])
_same('Dr. Rao left the U.S.A. at 5 p.m.', ['Dr.', 'Rao', 'left', 'the', 'U.S.A.', 'at', '5', 'p.m.'])
_same('See https://chai.example/menu?id=3, #BestChai @meena', ['See', 'https://chai.example/menu?id=3', ',', '#BestChai', '@meena'])
_same('\u091a\u093e\u092f \u0905\u091a\u094d\u091b\u0940 \u0925\u0940\u0964', ['\u091a\u093e\u092f', '\u0905\u091a\u094d\u091b\u0940', '\u0925\u0940', '\u0964'])
_same('\u20b920 \U0001F600', ['\u20b9', '20', '\U0001F600'])
_same('   ', [])"""
M2 = r"""assert table('a', 'b') is not None, 'table returns nothing yet'
assert table('', 'tea') == [[0, 1, 2, 3]] and table('tea', '') == [[0], [1], [2], [3]], 'the edges: from or to the empty word'
assert table('chia', 'chai') == [[0, 1, 2, 3, 4], [1, 0, 1, 2, 3], [2, 1, 0, 1, 2], [3, 2, 1, 1, 1], [4, 3, 2, 1, 2]], 'compare with the worked example, cell by cell'
assert table('chia', 'chai', swaps=True)[-1][-1] == 1, 'with swaps, chia and chai are only 1 step apart'
assert table('ab', 'ba')[-1][-1] == 2 and table('samsa', 'samosa', True)[-1][-1] == 1
assert table('aab', 'baa', True)[-1][-1] == 2, 'only NEIGHBOURING letters may be swapped'
assert steps('a', 'b') is not None, 'steps returns nothing yet'
assert steps('samsa', 'samosa') == [('keep', 's', 's'), ('keep', 'a', 'a'), ('keep', 'm', 'm'), ('insert', '', 'o'), ('keep', 's', 's'), ('keep', 'a', 'a')]
for _a, _b in (('chia', 'chai'), ('cadamon', 'cardamom'), ('tea', ''), ('', 'tea'), ('glasss', 'glass'), ('suger', 'ginger'), ('pizza', 'samosa')):
    _s = steps(_a, _b)
    assert ''.join(x for _, x, _ in _s) == _a and ''.join(y for _, _, y in _s) == _b, f'{_a} -> {_b}: the steps do not turn one word into the other'
    assert all((k == 'keep') == (x == y) for k, x, y in _s), 'keep is only for equal letters'
    assert sum(k != 'keep' for k, _, _ in _s) == table(_a, _b)[-1][-1], f'{_a} -> {_b}: this way is longer than the distance'"""
M3 = r"""_C = {'the': 2000, 'chai': 900, 'mild': 900, 'tea': 600, 'milk': 400, 'sugar': 350, 'samosa': 280, 'cardamom': 80, 'cold': 60}
assert correct('tea', _C) is not None, 'correct returns nothing yet'
assert correct('cold', _C) == 'cold', 'a known word stays, even if it is rare'
assert correct('suger', _C) == 'sugar' and correct('samsa', _C) == 'samosa'
assert correct('chia', _C) == 'chai', 'two swapped letters count as one step: use swaps=True'
assert correct('milc', _C) == 'mild', 'mild and milk are equally near, so the more frequent one wins'
assert correct('cadamon', _C) == 'cardamom', 'long words may be 2 steps away'
assert correct('roti', _C) == 'roti' and correct('pizza', _C) == 'pizza', 'nothing is near enough, so the word stays'
assert correct('teh', _C) == 'the' and correct('mlki', _C) == 'mlki', 'short words: only distance 1'
assert correct('chaai', {'chair': 5000, 'chai': 1, 'chapati': 9000}) == 'chai' and correct('sugrr', {'sugar': 1, 'super': 9999}) == 'sugar', 'distance 1 always comes before distance 2, however frequent the other word is'
assert correct_text('a', _C) is not None, 'correct_text returns nothing yet'
_r = correct_text('Suger, two chia B2 at Sugr #chia', _C)
assert _r == ['Suger', ',', 'two', 'chai', 'B2', 'at', 'Sugr', '#chia'], f'got {_r}. Only tokens made of small letters may be changed'"""

write_chapter(MODULE, "tw-cleaning", SLUG, "Cleaning Text", [
    ("code point", "The number that Unicode gives to a character, written as U+ and a hexadecimal number. What a person sees as one character may consist of several code points."),
    ("UTF-8", "The usual way of saving code points as bytes: 1 byte for English letters, up to 4 for emoji."),
    ("Unicode normalisation", "Brings different spellings of the same character into one form. NFC joins a letter and its accent, without losing anything."),
    ("regular expression", "A pattern that describes many possible texts at once, for example all the prices in a message."),
    ("tokenization", "Splitting a text into pieces (tokens), such as words, numbers and punctuation."),
    ("stemming", "Cutting off endings by fixed rules, so that word forms meet: studies and studying become studi."),
    ("lemmatization", "Replacing a word by its form in the dictionary: ran becomes run. Needs a dictionary and the role of the word."),
    ("edit distance", "The smallest number of insertions, deletions and replacements that turn one word into another.", r"D_{ij} = \min(D_{i-1,j} + 1, D_{i,j-1} + 1, D_{i-1,j-1} + [a_i \ne b_j])"),
    ("noisy channel", "A word was sent and damaged on the way. The most probable original is frequent, and the error happens easily.", r"\arg\max_w P(w)\,P(x \mid w)"),
    ("stop words", "Very frequent words such as the, and, of. Ready-made lists often contain not and but as well, so removing them can do harm."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, r"""
**Help the niece to count the orders.** You'll build the three tools that turn messy messages into words she can count.

1. `normal` and `tokens`: a tokenizer that survives links, prices, short forms and Hindi.
2. `table` and `steps`: how far apart are two words, and what exactly went wrong?
3. `correct` and `correct_text`: a spelling corrector with a small dictionary.

Then read the output of the demo. It counts the repaired errors, and also the words that were right and have been damaged. Which errors can't be repaired with this dictionary, however good your code is? And what would you have to know about the guests in order to do better?""", STARTER, [
    ("The tokenizer", "Normalise, and split without breaking anything.", M1), ("The distance", "The table, and the way back through it.", M2), ("The corrector", "Near and frequent, and careful with names.", M3)]))
