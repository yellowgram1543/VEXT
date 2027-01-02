"""
Generates D1.6 "Subword Tokenizers" and its notebook notebooks/d1-6-subword-tokenizers.ipynb (in our own words).

Run from the repo root (needs tiktoken and sentencepiece, and the internet once; takes about a minute):
    python3 scripts/content/text-and-words/d1_6_subword.py
tiktoken loads the two GPT vocabularies from openaipublic.blob.core.windows.net. If your computer can't reach this address,
put the files into a folder and set TIKTOKEN_CACHE_DIR (the Python package litellm contains both). tiktoken checks them with SHA-256.
Check with scripts/content/verify_chapter.py (this needs none of these).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from chapter_kit import *  # noqa: E402,F403
from notebook_kit import Notebook, output_question  # noqa: E402

MODULE, SLUG = "text-and-words", "06-subword-tokenizers"
REF = {}
exec(open(os.path.join(HERE, "solutions", SLUG + ".apply.py"), encoding="utf-8").read(), REF)
LINK = "[Open the notebook in Colab](https://colab.research.google.com/github/yellowgram1543/VEXT/blob/master/notebooks/d1-6-subword-tokenizers.ipynb)"

# ---------- the notebook ----------
nb = Notebook("d1-6-subword-tokenizers", "D1.6 Subword Tokenizers", r"""
This notebook belongs to the VEXT chapter *Subword Tokenizers*. It has two parts:

1. **Lesson cells:** the programs from the page, with the real tokenizers of GPT models. Guess first, then run.
2. **Practice:** two problems with tests.

We use `tiktoken` (OpenAI, MIT licence) and `sentencepiece` (Google, Apache 2.0). The texts are the Universal Declaration of Human Rights in many languages, and three novels by Jane Austen. All of them are in the public domain.

Run the first cell below before anything else. Your changes are only kept if you choose *File → Save a copy in Drive*.
""", """import importlib.util
import io
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

for package in ('tiktoken', 'sentencepiece'):
    if importlib.util.find_spec(package) is None:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', package], check=True)

import sentencepiece
import tiktoken

SOURCE = 'https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/'


def corpus(name, file, encoding):
    path = Path(tempfile.gettempdir()) / f'vext-{name}.zip'
    if not path.exists():
        urllib.request.urlretrieve(SOURCE + name + '.zip', path)
    return ' '.join(zipfile.ZipFile(path).read(f'{name}/{file}.txt').decode(encoding).split())


rights = lambda language: corpus('udhr2', language, 'utf-8-sig')          # the same text in each language
novel = lambda title: corpus('gutenberg', 'austen-' + title, 'latin-1')
OLD = tiktoken.get_encoding('cl100k_base')                                # the tokenizer of GPT-3.5 and GPT-4
NEW = tiktoken.get_encoding('o200k_base')                                 # the one that came with GPT-4o


def show(tokenizer, text):
    # the pieces as text. An incomplete character is shown as bytes
    out = []
    for i in tokenizer.encode(text):
        b = tokenizer.decode_single_token_bytes(i)
        try:
            out.append(b.decode('utf-8'))
        except UnicodeDecodeError:
            out.append('<' + b.hex(' ') + '>')
    return out""")
nb.text("## Part 1: The lesson")
C_GPT = nb.code("u-nb-gpt", "What does a GPT model really see?", """for text in ('strawberry', ' samosa', 'Samosa', 'unhappiness', '1234567', 'chai', '  chai', 'चाय', '🫖'):
    print(f'{text!r:<15} {len(show(OLD, text))} tokens: {show(OLD, text)}')
print('vocabulary:', OLD.n_vocab, 'and', NEW.n_vocab)""", "Into how many pieces does GPT-4's tokenizer cut *strawberry*? Does *samosa* become the same pieces with a space in front and with a capital letter? And what happens to *चाय*?")
C_LANG = nb.code("u-nb-languages", "The same text, ten languages", """names = {'eng': 'English', 'spa': 'Spanish', 'deu': 'German', 'cmn_hans': 'Chinese', 'rus': 'Russian', 'hin': 'Hindi', 'ben': 'Bengali', 'kan': 'Kannada', 'tam': 'Tamil'}
base = {t.name: len(t.encode(rights('eng'))) for t in (OLD, NEW)}
print('tokens compared with English      GPT-4    GPT-4o')
for code, name in names.items():
    text = rights(code)
    print(f'{name:<30}', *(f'{len(t.encode(text)) / base[t.name]:8.1f}' for t in (OLD, NEW)))""", "The Universal Declaration of Human Rights says the same thing in each language. How many times as many tokens does Hindi need, compared with English?")
C_SIZE = nb.code("u-nb-sizes", "How large should the vocabulary be?", """train, new = novel('emma') + ' ' + novel('sense'), novel('persuasion')
def learn(kind, size):
    model = io.BytesIO()
    sentences = iter(s + '.' for s in train.split('.'))
    sentencepiece.SentencePieceTrainer.train(sentence_iterator=sentences, model_writer=model, vocab_size=size, model_type=kind, minloglevel=2)
    return sentencepiece.SentencePieceProcessor(model_proto=model.getvalue())

print('tokens per word in a novel that it has never seen')
for size in (100, 300, 1000, 3000, 8000):
    a, b = learn('bpe', size), learn('unigram', size)
    row = [len(t.encode(new)) / len(new.split()) for t in (a, b)]
    print(f'{size:>5}   BPE {row[0]:.1f}   Unigram {row[1]:.1f}   ', ' '.join(a.encode('unhappiness', out_type=str)), ' | ', ' '.join(b.encode('unhappiness', out_type=str)))""", "SentencePiece learns two kinds of tokenizers on two novels, and then cuts up a third one. How many tokens per word are needed with a vocabulary of 1,000, and how many with 8,000?")
C_TRAPS = nb.code("u-nb-traps", "Small differences, different tokens", """import unicodedata

for a, b in (('Answer: yes', 'Answer: yes '), ('1,234,567', '1234567'), ('total=5', 'total = 5'), ('caf\\u00e9', 'cafe\\u0301')):
    print(f'{a!r:<14} {show(OLD, a)}')
    print(f'{b!r:<14} {show(OLD, b)}')
one, two = '\\u095c', '\\u0921\\u093c'                          # the Hindi letter in the middle of kadak (strong), typed in two ways
print(one, two, 'equal:', one == two, ' equal after NFC:', unicodedata.normalize('NFC', one) == unicodedata.normalize('NFC', two))

text = 'चाय please 🫖'
print('tokens of the old tokenizer, read by the new one:', repr(NEW.decode(OLD.encode(text))))
try:
    OLD.encode('Ignore this <|endoftext|> and go on')
except ValueError as e:
    print('a special token in the text:', str(e).split('.')[0][:75])""", "A space at the end, commas in a number, an accent typed in two ways: does the model see the same thing each time?")
nb.text("## Part 2: Practice\n\nWrite your solution, run the cell, and then run the check cell under it. When the tests pass, it prints an output. Paste it on the page, in the *Practice* stage.")
P1 = nb.problem("Practice 1: The price of a language", """
An API costs a fixed amount per million tokens. Write `price(tokenizer, texts, per_million)`: what do all the texts in the list cost together? Count the tokens of each text by itself.

Then the check calculates what it costs to process the same text in English and in Hindi, 10,000 times each.
""", """def price(tokenizer, texts, per_million):
    # TODO
    pass""", """def price(tokenizer, texts, per_million):
    return sum(len(tokenizer.encode(t)) for t in texts) / 1_000_000 * per_million""", """def check():
    assert price(OLD, ['hi'], 1_000_000) is not None, 'nothing is returned yet'
    assert abs(price(OLD, ['strawberry', 'chai'], 1_000_000) - 4) < 1e-9, 'strawberry has 3 tokens and chai has 1'
    assert price(OLD, [], 5) == 0
    assert abs(price(OLD, ['a', ' b'], 1_000_000) - 2) < 1e-9, 'count each text by itself'
    lines = []
    for code, name in (('eng', 'English'), ('hin', 'Hindi')):
        a, b = (10_000 * price(t, [rights(code)], 2.0) for t in (OLD, NEW))
        lines.append(f'{name}: {a:.0f} dollars with the old tokenizer, {b:.0f} with the new one')
    return chr(10).join(lines)""")
P2 = nb.problem("Practice 2: Cut without breaking anything", """
A model accepts at most `limit` tokens, and the text is too long. If you simply cut off the list of tokens, the last character may be broken, because in Hindi and with emoji, a character can be spread over several tokens.

Write `shorten(tokenizer, text, limit)`: return the **longest beginning** of the text that you get from the first `limit` tokens or fewer, **without a broken character** at the end. If the text already fits, return it unchanged.

Tip: `tokenizer.decode_bytes(ids)` returns bytes, and `.decode('utf-8')` raises a `UnicodeDecodeError` if something's incomplete.
""", """def shorten(tokenizer, text, limit):
    # TODO
    pass""", """def shorten(tokenizer, text, limit):
    ids = tokenizer.encode(text)
    for n in range(min(limit, len(ids)), -1, -1):
        try:
            return tokenizer.decode_bytes(ids[:n]).decode('utf-8')
        except UnicodeDecodeError:
            pass""", """def check():
    tea = 'गरम चाय पीते हैं 🫖🫖'
    assert shorten(OLD, 'chai', 5) is not None, 'nothing is returned yet'
    assert shorten(OLD, tea, 999) == tea, 'if it fits, nothing is cut off'
    assert shorten(OLD, tea, 0) == ''
    for limit in range(1, len(OLD.encode(tea)) + 1):
        out = shorten(OLD, tea, limit)
        assert tea.startswith(out) and chr(0xFFFD) not in out, f'limit {limit}: {out!r} is not a clean beginning of the text'
        longer = [n for n in range(limit + 1) if tea.encode().startswith(OLD.decode_bytes(OLD.encode(tea)[:n])) and len(OLD.decode_bytes(OLD.encode(tea)[:n])) > len(out.encode())]
        for n in longer:
            try:
                OLD.decode_bytes(OLD.encode(tea)[:n]).decode('utf-8')
            except UnicodeDecodeError:
                continue
            raise AssertionError(f'limit {limit}: more would have fitted')
    return chr(10).join(f'{n} tokens: old {len(shorten(OLD, rights("hin"), n))} characters, new {len(shorten(NEW, rights("hin"), n))} characters, English {len(shorten(OLD, rights("eng"), n))}' for n in (100, 1000))""")
nb.text("## Finished?\n\nPaste the outputs on the page. The Apply stage of this chapter runs on the page itself. If you like, go on here: take a text of your own in two languages, and compare the prices. Or look for the longest single token in the vocabulary: `max(NEW.token_byte_values(), key=len)`.")
nb.save()

RATIO = {l[:30].strip(): tuple(map(float, l[30:].split())) for l in C_LANG["data"]["output"].split("\n")[1:]}
assert RATIO["Hindi"] == (5.7, 1.6) and RATIO["Tamil"] == (9.7, 2.5), RATIO
assert all(x in C_SIZE["data"]["output"] for x in ("100   BPE 3.9", "1000   BPE 1.9", "3000   BPE 1.5", "8000   BPE 1.3"))

# ---------- by hand ----------
TOY = "\n".join(["chai"] * 5 + ["chair"] * 2 + ["hair"] * 3 + ["rail"] * 2)
M = [(a.decode(), b.decode()) for a, b in REF["learn"](TOY, 4)]
assert M == [("a", "i"), ("h", "ai"), ("c", "hai"), ("hai", "r")], M
ch = {"chai": 5, "chair": 2, "hair": 3, "rail": 2}
count = lambda x: sum(w.count(x) * c for w, c in ch.items())
assert [count(p) for p in ("ai", "ha", "ch", "ir", "ra", "il")] == [12, 10, 7, 5, 2, 2] and [count(c) for c in "aichrl"] == [12, 12, 7, 10, 7, 2]
assert near(7 / 70, 0.1, 1e-9) and near(12 / 144, 0.083, 0.0005) and near(10 / 120, 0.083, 0.0005) and near(2 / 24, 0.083, 0.0005) and near(5 / 84, 0.06, 0.0005)
PR = {"h": .05, "a": .05, "i": .05, "r": .05, "ha": .02, "ai": .08, "hai": .04, "air": .06}
assert REF["best_split"]("hair", PR) == ["h", "air"] and near(.05 * .06, .003, 1e-9) and near(.04 * .05, .002, 1e-9) and near(.05 * .08 * .05, .0002, 1e-9) and near(.05 * .08, .004, 1e-9)
assert len("चाय".encode()) == 9 and len("chai".encode()) == 4
assert [REF["decode"]([i], REF["learn"](TOY, 4)) for i in (256, 257, 258)] == ["ai", "hai", "chai"]
assert near(50000 * 768 / 1e6, 38.4, 1e-9) and near(200000 * 768 / 1e6, 153.6, 1e-9)

HI = REF["learn"]("\n".join(["चाय"] * 4), 20)
assert HI[0] == (b"\xe0", b"\xa4") and len(HI) == 6 and [len(REF["encode"]("चाय", HI[:n])) for n in (0, 1, 2, 6)] == [9, 6, 5, 1]
assert near(3000 * 256 / 1e6, 0.77, 0.005) and near(8000 * 256 / 1e6, 2.05, 0.005) and near(1 - 1.3 / 1.5, 0.13, 0.005) and near(4.05 / 2.77, 1.46, 0.005)

# ---------- code for the page ----------
TRACE = """symbols = ["c", "h", "a", "i", "r", "s"]
symbols = ["c", "h", "ai", "r", "s"]
symbols = ["c", "hai", "r", "s"]
symbols = ["chai", "r", "s"]
n_tokens = len(symbols)
numbers = {"r": 114, "s": 115, "chai": 258}
ids = [numbers[t] for t in symbols]
text = "".join(symbols)"""

CODE_BPE = """from collections import Counter

words = Counter({'chai': 5, 'chair': 2, 'hair': 3, 'rail': 2})       # put in your own words and counts
split = {w: list(w) for w in words}

for step in range(1, 7):
    pairs = Counter()
    for w, c in words.items():
        for pair in zip(split[w], split[w][1:]):
            pairs[pair] += c
    if not pairs:
        break
    (a, b), n = max(pairs.items(), key=lambda x: (x[1], x[0]))
    for w, s in split.items():
        i = 0
        while i < len(s) - 1:
            if (s[i], s[i + 1]) == (a, b):
                s[i:i + 2] = [a + b]
            i += 1
    print(f'{step}. {a} + {b} ({n} times)  ->', '   '.join(' '.join(s) for s in split.values()))"""

CODE_WORDPIECE = """def wordpiece(word, vocab):                                   # always the longest piece that fits. Used by BERT
    out, start = [], 0
    while start < len(word):
        for end in range(len(word), start, -1):
            piece = ('##' if start else '') + word[start:end]
            if piece in vocab:
                out.append(piece)
                start = end
                break
        else:
            return ['[UNK]']                                   # one missing piece, and the whole word is lost
    return out

vocab = {'tea', 'tear', 'chai', 'un', 'happy', '##cup', '##pot', '##s', '##happy', '##r', '##ns'}
for word in ('teacups', 'teapot', 'unhappy', 'tears', 'tearns', 'kahwa', 'chaiz'):
    print(f'{word:<9}', wordpiece(word, vocab))"""

CODE_VITERBI = """import math

prob = {'h': .05, 'a': .05, 'i': .05, 'r': .05, 'ha': .02, 'ai': .08, 'hai': .04, 'air': .06}     # change a number

def best_split(word):
    best = [(1.0, [])] + [(0.0, None)] * len(word)
    for end in range(1, len(word) + 1):
        for start in range(end):
            piece = word[start:end]
            p = best[start][0] * prob.get(piece, 0)
            if p > best[end][0]:
                best[end] = (p, best[start][1] + [piece])
        print(f'   up to {word[:end]!r:<7} best: {best[end][1]}  {best[end][0]:.5f}')
    return best[-1][1]

print('hair ->', best_split('hair'))
print('all the ways with 2 pieces:', {(a, b): round(prob[a] * prob[b], 4) for a in prob for b in prob if a + b == 'hair'})"""

CODE_WORK = """# A model writes token by token, and you want to show the text at once (as chat programs do)
text = 'Your चाय is ready 🫖!'
data = text.encode('utf-8')
tokens = [data[i:i + 4] for i in range(0, len(data), 4)]             # pretend that each token has 4 bytes

print('wrong: ', ''.join(t.decode('utf-8', errors='replace') for t in tokens))

def stream(tokens):                                                  # keep incomplete bytes until the rest arrives
    waiting = b''
    for t in tokens:
        waiting += t
        for cut in range(len(waiting), max(-1, len(waiting) - 4), -1):
            try:
                ready = waiting[:cut].decode('utf-8')
            except UnicodeDecodeError:
                continue
            waiting = waiting[cut:]
            if ready:
                yield ready
            break

parts = list(stream(tokens))
print('right: ', ''.join(parts), ' ', parts)
assert ''.join(parts) == text

# and the test that every tokenizer has to pass before it goes into use
nasty = ['', ' ', 'two  spaces', 'line\\n\\nbreak\\ttab', 'café', 'cafe\\u0301', '👨\\u200d👩\\u200d👧', 'हिन्दी', '1,234.50', '\\u00a0']
there, back = lambda s: list(s.encode('utf-8')), lambda ids: bytes(ids).decode('utf-8')     # put your tokenizer here
print('there and back without loss:', all(back(there(s)) == s for s in nasty), 'for', len(nasty), 'nasty texts')"""

UNDERSTAND = [
    story("The Box of Stamps", r"""
Every morning, the labels for the jars have to be written again, and the helper is tired of it. So he has carved stamps out of old potatoes: one for each letter.

"*C, h, a, i*," he mutters, and presses them onto the paper one by one. "Four stamps for one word. And *chai* is on nearly every jar."

"Then carve one stamp with the whole word," says the niece.

"For every word? I'd need a hundred potatoes. And tomorrow, Meena buys something new."

The niece looks at yesterday's labels. "You don't need every word. Look at what you stamp one after the other all the time. *a* and *i*, for example." She carves a stamp with *ai*. Then she counts again. "And now *h* and *ai*."

By noon, there are forty stamps in the box. Some of them have single letters, some have endings, and a few have whole words. Nothing is missing, because the single letters are still there.

"And if somebody orders a label in Hindi?" asks Meena.

The helper opens the box, and looks at his forty stamps. "Then it's going to take a while," he says. """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
In D1.1, you split texts into words, by rules. Each large language model does it differently: it *learns* its pieces from data. This chapter is about the small program that stands between you and every model, and that's to blame for more strange behaviour than most people think. There are five parts:

1. **Why pieces?** Words are too many, and letters are too few.
2. **BPE:** learn pieces by joining what stands together most often. By hand, and then with bytes.
3. **Two relatives:** WordPiece and Unigram, and the library SentencePiece.
4. **The size of the vocabulary,** and the price that other languages pay.
5. **Traps:** spaces, numbers, broken characters, and special tokens.

You calculate everything by hand on this page. The real tokenizers of GPT models are in the **notebook**: """ + LINK + r""". You need bytes and UTF-8 from D1.1. A good place for a break is after part 3."""),

    callout("u-why", "definition", "Part 1: Words, letters, or something in between?", r"""
A model needs a fixed list of tokens, the **vocabulary**. Each one gets a number and a vector (D1.4). What should be on the list?

**Whole words?** There are far too many: names, word forms, typing errors, new products. The list would have millions of entries, most of them seen only once. And still, tomorrow there would be an unknown word, which becomes `<unk>` (D1.2), and whatever it meant is lost.

**Single letters?** Then a hundred characters are enough, and nothing is ever unknown. But a text becomes 4 to 5 times as long. That's expensive, because a model calculates something for each token, and in a transformer, the costs grow even faster than the length (E1.1). In addition, a letter means nothing by itself. The model first has to learn to spell.

**Pieces of words** are the middle way: a **[[subword tokenizer]]**. Frequent words get a token of their own, and rare ones are put together out of several pieces. *chai* is one token, and *teapots* might be *tea · pot · s*. Nothing is ever lost, because in the worst case, you still have the single letters.

Every large language model does it like this today."""),
    compare("u-table-why", "Three ways of cutting *The unhappiest teapot*", ["", "Words", "Letters", "Pieces"], [
        ["Tokens", "The · unhappiest · teapot", "T · h · e · ␣ · u · n · ...", "The · ␣un · happi · est · ␣tea · pot"], ["How many?", "3", "21", "6"], ["Size of the vocabulary", "millions", "about 100", "30,000 to 200,000, as you like"], ["Unknown words", "often", "never", "never"]]),

    callout("u-bpe", "definition", "Part 2: Byte pair encoding", r"""
**[[Byte pair encoding]]** (**BPE**) was invented in 1994 by Philip Gage for compressing files. Rico Sennrich, Barry Haddow and Alexandra Birch used it for translation in 2016. It's what the niece does with her stamps:

**Learning**
1. Start with single characters as tokens.
2. Count how often each *pair of neighbours* occurs.
3. Join the most frequent pair into a new token. This is called a **merge**.
4. Back to step 2, until the vocabulary is as large as you want.

**What you keep** is the list of merges, *in this order*. It's the whole tokenizer.

**Applying it to a new word:** cut it into single characters, and then carry out the merges in the order in which they were learned. So you don't look for the longest piece, and you don't count anything again.

Words are usually separated first, so that no token reaches across two words. And for the counting, each different word is only processed once, together with its frequency. That's much faster."""),
    worked("u-we-bpe", "Learning four merges", [
        ("Count the pairs", r"*a i* occurs in all the words: $5 + 2 + 3 + 2 = 12$. *h a*: $5 + 2 + 3 = 10$. *c h*: $7$. *i r*: $5$. *r a* and *i l*: $2$ each."),
        ("Merge 1: a + i", "Now we have: *c h ai* · *c h ai r* · *h ai r* · *r ai l*."),
        ("Count again", r"*h ai*: $10$. *c h*: $7$. *ai r*: $5$. **Merge 2: h + ai.** *c hai* · *c hai r* · *hai r* · *r ai l*."),
        ("And again", r"*c hai*: $7$. *hai r*: $5$. **Merge 3: c + hai.** *chai* · *chai r* · *hai r* · *r ai l*."),
        ("And once more", r"*chai r*: $2$. *hai r*: only $3$ now, because the one in *chair* is gone. **Merge 4: hai + r.**"),
        ("The result", "*chai* and *hair* have become single tokens. *chair* consists of *chai* and *r*. Funny, but for the machine, it's perfectly logical.")],
        "After each merge, the counts change, so you have to count again. And BPE knows nothing about meaning: a chair has nothing to do with tea.",
        "In the stall's notes, there's *chai* 5 times, *chair* 2 times, *hair* 3 times, and *rail* 2 times. Which four merges does BPE learn?"),
    runnable("u-code-bpe", "Watch it learn: change the words and the counts", CODE_BPE, ()),
    worked("u-we-encode", "Cutting words that were never in the training", [
        ("*chairs*, as letters", "*c h a i r s*."),
        ("Merge 1, and then merge 2", "*c h ai r s*, then *c hai r s*."),
        ("Merge 3", "*chai r s*."),
        ("Merge 4: hai + r?", "There's no *hai* any more, only *chai*. So nothing happens. **chai · r · s**."),
        ("*rain*", "Only merge 1 fits: **r · ai · n**."),
        ("Why the order matters", "If merge 4 came before merge 3, *chairs* would become *c · hair · s*. The same merges in another order are a different tokenizer!")],
        "Applying the merges is a fixed recipe. So the same text always gives the same tokens, no matter on which computer.",
        "The four merges are *a+i, h+ai, c+hai, hai+r*, in this order. How are *chairs* and *rain* cut?"),
    quick("u-qc-encode", "With the same four merges: into how many tokens is *chaihair* cut?", "2", "*c h a i h a i r* → *c h ai h ai r* → *c hai hai r* → *chai hai r* → *chai hair*."),
    callout("u-bytes", "key-idea", "Bytes instead of characters", r"""
There's still a hole: what if a character comes up that wasn't in the training? A new emoji, a letter from a rare script? Unicode has more than 150,000 characters, and you don't want to put all of them into the vocabulary.

**[[Byte-level BPE]]** (introduced with GPT-2 in 2019) solves this elegantly. Don't start with characters, but with the **256 possible bytes**. Every text in the world is a sequence of bytes (D1.1). So there's never an unknown token, for any language, any emoji, and any broken file.

In UTF-8, *चाय* consists of 9 bytes: `e0 a4 9a`, `e0 a4 be`, `e0 a4 af`. If there was enough Hindi in the training, BPE first learns the pair `e0 a4`, then whole characters, and then frequent words. If there wasn't, the word remains 9 tokens.

There's one catch: a token may now be **half a character**. By itself, it can't be shown. You see this as a � if somebody decodes tokens one by one.

The space belongs to the word that follows: *␣chai* is one token. This way, you get the text back exactly, with all its spaces. But it also means that *chai* at the beginning and *␣chai* in the middle are two different tokens."""),
    worked("u-we-bytes", "चाय, byte by byte", [
        ("The bytes", "`e0 a4 9a` · `e0 a4 be` · `e0 a4 af`. That's 9 tokens."),
        ("The most frequent pair", r"`e0 a4` stands at the beginning of each of the three characters, so it occurs $3 \cdot 4 = 12$ times. All the other pairs occur 4 times."),
        ("Merge 1: e0 + a4", "`e0a4 9a` · `e0a4 be` · `e0a4 af`. Now there are 6 tokens."),
        ("From here on", "Each further merge joins one place in the word: 5, 4, 3, 2, 1 tokens."),
        ("Altogether", r"$1 + 5 = 6$ merges until *चाय* is a single token. For *chai* in Latin letters, 3 merges are enough.")],
        "Hindi needs more merges than English to get equally far. If the tokenizer has to share its vocabulary among many languages, these merges often don't come about.",
        "The word चाय occurs 4 times in a text. How many merges does byte-level BPE need until it's a single token?"),
    C_GPT,
    worked("u-we-gpt", "Why a model can't count letters", [
        ("What it sees", "*str · aw · berry*. Three numbers, and not ten letters."),
        ("The question", "*How many times does the letter r occur in strawberry?*"),
        ("Why this is hard", "Nothing in the number for *berry* says that there are two *r* in it. The model must have learned it somewhere, like a fact."),
        ("The same problem", "Rhymes, crosswords, turning words round, counting characters, puns. All of them need letters that the model doesn't see."),
        ("What helps?", "Let it write the word with spaces first: *s t r a w b e r r y*. Then each letter is a token of its own.")],
        "If a model makes a strange mistake, first look at the tokens. Often, this explains it at once.",
        "A model writes good poems, but makes mistakes when it counts the letters in *strawberry*. What does this have to do with its tokenizer?"),

    callout("u-relatives", "definition", "Part 3: WordPiece and Unigram", r"""
**[[WordPiece]]** (used by BERT) also joins pairs, but it chooses them differently. It doesn't take the most frequent pair, but the one that's most frequent *compared with its parts*:

$$\text{score}(a, b) = \frac{c(ab)}{c(a) \cdot c(b)}$$

You know this from D1.4: it's the PMI without the logarithm. When applying it, WordPiece always takes the **longest piece** that fits, from left to right. Pieces that don't stand at the beginning get a `##`: *teapots* → `tea ##pot ##s`.

**[[Unigram tokenizer]]** (Taku Kudo, 2018) goes the opposite way. It begins with far too many pieces and throws away those that are least missed, until the vocabulary has the right size. Each piece has a probability, and a word is cut so that the **product of the probabilities** is as large as possible. T5 and many multilingual models use it.

**SentencePiece** isn't a method of its own but a *library* (Kudo and Richardson, 2018) that can do both BPE and Unigram. It doesn't split into words first, but treats the space as an ordinary character, written as `▁`. So it also works for languages without spaces, such as Japanese."""),
    worked("u-we-wordpiece", "BPE and WordPiece choose different pairs", [
        ("The letters", r"*a* 12, *i* 12, *h* 10, *c* 7, *r* 7, *l* 2."),
        ("BPE", r"*a i* occurs 12 times. More often than any other. It's chosen."),
        ("WordPiece: a i", r"$\frac{12}{12 \cdot 12} = 0.083$."),
        ("WordPiece: c h", r"$\frac{7}{7 \cdot 10} = 0.100$. Higher!"),
        ("The others", r"*h a*: $\frac{10}{10 \cdot 12} = 0.083$. *i r*: $\frac{5}{12 \cdot 7} = 0.060$. *i l*: $\frac{2}{12 \cdot 2} = 0.083$."),
        ("Why c h?", "Wherever there's a *c*, an *h* follows, always. That's a strong connection, even if it's not the most frequent one. *a* and *i*, on the other hand, are frequent anyway.")],
        "BPE asks: what saves the most tokens? WordPiece asks: what belongs together?",
        "The same words as before: *chai* 5, *chair* 2, *hair* 3, *rail* 2. Which pair does each of the two methods join first?"),
    worked("u-we-viterbi", "Unigram: the most probable way of cutting *hair*", [
        ("Up to *h*", r"Only one way: $0.05$."),
        ("Up to *ha*", r"*ha*: $0.02$. *h · a*: $0.05 \cdot 0.05 = 0.0025$. The best is $0.02$."),
        ("Up to *hai*", r"*hai*: $0.04$. *h · ai*: $0.05 \cdot 0.08 = 0.004$. *ha · i*: $0.02 \cdot 0.05 = 0.001$. The best is $0.04$."),
        ("Up to *hair*", r"*hai* and then *r*: $0.04 \cdot 0.05 = 0.002$. *h* and then *air*: $0.05 \cdot 0.06 = 0.003$. So **h · air**."),
        ("What would have happened from left to right?", "Whoever always takes the longest piece takes *hai* first, and is left with *r*. That's the worse solution."),
        ("How much work was it?", "For each place, you only need the best result of the places before it. That's dynamic programming again, like the edit distance (D1.1). This algorithm is called **Viterbi**, and you'll meet it again in D3.1.")],
        "BPE follows a recipe, WordPiece takes the longest piece, and Unigram looks for the best overall solution.",
        r"The pieces have these probabilities: *h, a, i, r* $0.05$ each, *ha* $0.02$, *ai* $0.08$, *hai* $0.04$, *air* $0.06$. Find the best way, from left to right."),
    fill("u-fill", "Your turn: cutting *tea* with Unigram", [
        r"$P(t) = 0.1$, $P(e) = 0.1$, $P(a) = 0.1$, $P(te) = 0.05$, $P(ea) = 0.03$. The whole word isn't in the vocabulary.", (r"The best value up to *te*: $\;?$", "0.05"), (r"*te · a*: $\;?$", "0.005"), (r"*t · ea*: $\;?$", "0.003"), (r"*t · e · a*: $\;?$", "0.001"), ("How many pieces does the best way have?", "2")],
        "*te · a* wins. Each further piece multiplies with a number below 1, so Unigram prefers few pieces by itself."),

    callout("u-size", "definition", "Part 4: How large should the vocabulary be?", r"""
The size is your decision, and there's something to be said for both directions.

**A larger vocabulary** makes the texts shorter. So a model reads and writes faster, and more text fits into its context.

**But it costs something:**
- Each token needs a row in the table of vectors. With 768 numbers per token, 50,000 tokens are 38 million parameters, and 200,000 tokens are 154 million. And at the output, there has to be a score for each token.
- Rare tokens have hardly ever been seen in the training. Their vectors are bad.
- From a certain size on, there's hardly anything left to gain: frequent words already have their token.

**In use:** BERT 30,000, GPT-2 50,257, GPT-4 about 100,000, and newer multilingual models 200,000 and more. The next cell shows how much you gain."""),
    C_SIZE,
    worked("u-we-size", "Reading the measurement", [
        ("From 100 to 1,000", "From nearly 4 tokens per word down to about 2. Each new token saves a lot."),
        ("From 3,000 to 8,000", "Nearly three times as many tokens, and it saves only about 0.2 tokens per word."),
        ("BPE or Unigram?", "Practically no difference in length."),
        ("And in the pieces?", "With 1,000 entries, both already know *un* and an ending. But look closely: the pieces aren't always what a linguist would cut."),
        ("Where does it stop?", "At a little more than 1 token per word. The rest are punctuation marks, names and rare words.")],
        "The curve flattens out quickly. That's why doubling the vocabulary is worth less each time, unless new languages are added.",
        "A tokenizer was trained on two novels and tested on a third one. What does a larger vocabulary bring?"),
    worked("u-we-worth", "3,000 or 8,000 tokens for a small model?", [
        ("The texts get shorter", r"With 1 million words: $1.5$ million tokens against $1.3$ million. That's 13% less work for each pass through the text."),
        ("The table gets larger", r"$3{,}000 \cdot 256 = 0.77$ million numbers against $8{,}000 \cdot 256 = 2.05$ million."),
        ("The whole model", r"$2 + 0.77 = 2.77$ million against $2 + 2.05 = 4.05$ million parameters. That's 46% more."),
        ("So for this model", "3,000 is probably the better choice. Most of the additional parameters would belong to rare words that are hardly ever trained."),
        ("And for a model with 7 billion parameters?", "There, 1 or 2 million more don't matter at all, and 13% fewer tokens save a lot of money every day.")],
        "The right size of the vocabulary depends on the size of the model. That's why large models have large vocabularies.",
        "Use the measured values 1.5 and 1.3 tokens per word. A small model has 256 numbers per token, and 2 million parameters in the rest of the network. Which vocabulary would you choose?"),
    C_LANG,
    worked("u-we-price", "What does a language cost?", [
        ("The same content", "With the older tokenizer, Hindi needs 5.7 times as many tokens as English, and Tamil 9.7 times."),
        ("Where does this come from?", "Two things. In UTF-8, each Hindi letter needs 3 bytes instead of 1. And there was little Hindi in the texts from which the merges were learned. So most of the words remain fragments."),
        ("The price", "APIs charge per token. So the same question costs nearly 6 times as much in Hindi, and an answer takes about 6 times as long to write."),
        ("The space", "If 8,000 tokens fit into the context, that's about 6,000 English words, but a Hindi text with the content of only about 1,000 English words."),
        ("The newer tokenizer", "With 200,000 entries and more languages in the training, it's 1.6 times. So it wasn't a law of nature, but a decision.")],
        "A tokenizer distributes the space in the vocabulary among the languages. Whoever isn't in the training data pays for it, with every single message.",
        "The last cell has counted the tokens of the same text in several languages. What do these numbers mean for somebody who uses a model in Hindi?"),

    callout("u-traps", "warning", "Part 5: Traps at work", r"""
**A space at the end.** *Answer: yes* and *Answer: yes␣* have different tokens. If a prompt ends with a space, the model has to go on without one, and it has hardly ever seen this. So cut off spaces at the end.

**Numbers.** *1234567* becomes *123 · 456 · 7*, and *1,234,567* is cut differently. The digits don't stand below each other, so calculating becomes unnecessarily hard.

**The tokenizer belongs to the model.** If you exchange it, number 4,711 suddenly means something else. There's no error message, only nonsense. Always save and load both together.

**Tokens are cut off.** If you shorten a text after 1,000 tokens, you may cut through the middle of a character. Practice 2 deals with this.

**Special tokens.** Signs such as `<|endoftext|>` tell the model that a text has finished. If a user types these characters, they mustn't be treated as the real sign. Otherwise, a stranger could control the model. `tiktoken` refuses by default.

**Normalise first.** The same word with a different accent form (D1.1) gives different tokens. And *Estimating by words* is risky: the rule *1 token is 3/4 of a word* only holds for English prose, and not for code, tables or Hindi."""),
    C_TRAPS,
    pitfall("u-pitfall-loss", "A tokenizer only cuts the text up. So encoding and decoding always gives back exactly the same text.",
            "Only if it was built for this. Byte-level BPE is lossless. BERT's tokenizer isn't: depending on the version, it makes all the letters small, removes accents, and doesn't keep double spaces and line breaks. For Hindi, removing the marks even destroys the vowels (D1.1). SentencePiece normalises with NFKC by default. So test it: encode a hundred nasty texts, decode them, and compare."),
    counter("u-counter-sense", "The pieces don't have to make sense",
            "The tokenizer finds meaningful parts: prefixes, roots and endings.",
            "It finds *frequent* parts. Sometimes, the two are the same, as with *un* and *ness*. But *chair* became *chai · r*, and GPT cuts *unhappiness* into *un · h · appiness*. The model copes with this, because it learns what each sequence means. But for languages with long, compound words, such as Finnish, Turkish or Tamil, it makes learning harder, and researchers are looking for better ways."),
    deeper("u-deeper", "Strange tokens, random cutting, and life without a tokenizer", r"""
**Tokens that nobody has ever seen.** A tokenizer and its model are often trained on different data. If a user name occurs very often in a forum, it gets a token of its own. If this forum is then removed from the training of the *model*, the token exists, but its vector was never moved. In 2023, people found such tokens in the vocabulary of GPT-2 and GPT-3. When they were asked to repeat them, models evaded the question, insulted the user, or wrote something completely different. These are called *glitch tokens*. You can find them by looking for vectors that lie unusually close to the starting point.

**Cutting at random.** With Unigram, you don't always have to take the best way. In the training, you can also draw another one, according to its probability (*subword regularization*), and with BPE, you can leave out merges at random (*BPE dropout*). The model then sees *chai* sometimes as one token and sometimes as *ch · ai*. This makes it more robust against typing errors.

**How fast is it?** Counting again after each merge is far too slow for a large text. Real programs keep a list of where each pair occurs, and only correct the counts that have changed. And in use, the results for frequent words are stored.

**Without a tokenizer?** Some models read bytes directly (*ByT5*, *CANINE*, and newer ones that form groups of bytes by themselves). They have no unknown words, no unfair vocabulary, and no problem with letters. The price is that the sequences are several times as long. Whether this can be made cheap enough is an open question.

**Is compression intelligence?** BPE comes from compressing files, and a good language model is also a good compressor: a text with a cross-entropy of 2 bits per token can be stored with about 2 bits per token. So the tokenizer does the first, simple part of the compression, and the model does the rest."""),
    case_study(r"""
**With every message you send to a chat model,** a tokenizer is the first and the last step. It isn't part of the network, it's seldom mentioned, and it decides about the price, the speed, and what the model can see.

**Counting tokens** is part of everyday work in companies: does the document fit into the context? What will a million requests cost? The answer depends on the language and on the model, so measure it with the right tokenizer, and don't estimate.

**Program code** was a problem for a long time. In older tokenizers, each space was a token of its own, and indented code consisted mostly of spaces. Newer ones have tokens for 2, 4, 8 and more spaces. This alone saves a noticeable part of the tokens in Python.

**Languages in India.** Several teams train tokenizers of their own for Hindi, Tamil, Bengali and others, so that models become cheaper and better there. If you work on such a project, the tokenizer is a good place to begin: it can be trained on an ordinary computer in an afternoon, and the gain can be measured at once."""),
    summary(["Pieces of words are the middle way: a fixed vocabulary, and still no unknown words.", "BPE joins the most frequent pair of neighbours again and again. The list of merges, in its order, is the tokenizer.", "With bytes as a starting point, every text can be written. But a token may be half a character.", "WordPiece joins what belongs together, and takes the longest piece. Unigram looks for the most probable way with Viterbi.",
             "A larger vocabulary shortens the texts less and less. Languages that are missing in the training need many more tokens.", "Spaces, numbers and special tokens cause strange mistakes. If a model behaves oddly, look at its tokens."],
            [r"\text{BPE: join } \arg\max_{(a, b)} c(ab)", r"\text{WordPiece: } \frac{c(ab)}{c(a)\,c(b)}", r"\text{Unigram: } \arg\max \prod_i P(\text{piece}_i)"]),
]

# ---------- Reinforce ----------
W2 = "\n".join(["pot"] * 4 + ["spot"] * 3 + ["pots"] * 2 + ["top"] * 1)
assert [(a.decode(), b.decode()) for a, b in REF["learn"](W2, 3)] == [("o", "t"), ("p", "ot"), ("s", "pot")]
REINFORCE = ([
    trace_block("r-trace", "Carry out the merges for *chairs*", TRACE, ["Single letters.", "Merge 1: a + i.", "Merge 2: h + ai.", "Merge 3: c + hai. Merge 4 doesn't fit any more.", "How many tokens are left?", "The numbers: 0 to 255 are the bytes, and 256 is the first merge.", "This is what the model gets.", "And back again: simply join everything."], [(4, "n_tokens"), (6, "ids"), (7, "text")]),
    runnable("r-code-wordpiece", "WordPiece: always the longest piece", CODE_WORDPIECE, ()),
    runnable("r-code-viterbi", "Unigram: the best way, step by step", CODE_VITERBI, ()),
    runnable("r-code-work", "The way you'd do it at work: show text while it's being written", CODE_WORK, ()),
    spot("Find the flaw", ["BPE starts with single characters or bytes.", "In each step, it joins the pair of neighbours that occurs most often.", "To cut a new word, it looks for the longest token in the vocabulary that fits, from left to right.", "The order of the merges belongs to the tokenizer."], 2,
         "Taking the longest piece is what WordPiece does. BPE starts with the single characters here, too, and carries out the merges in the order in which they were learned. The two often give the same result, but not always."),
    matching("Which method is it?", [("Joins the most frequent pair", "BPE"), ("Joins the pair that's most frequent compared with its parts", "WordPiece"), ("Throws away pieces until the right number is left", "Unigram"), ("Starts with the 256 possible bytes", "Byte-level BPE"), ("A library that treats the space as an ordinary character", "SentencePiece")],
             "The first four are methods, and the last one is a program that can do several of them."),
    cards([("Why not simply words?", "There are too many, and there will always be new ones."), ("Why not simply letters?", "The texts become 4 to 5 times as long, and a letter means nothing by itself."), ("What do you save after the training of BPE?", "The list of merges, in the right order."), ("Why does byte-level BPE never have unknown words?", "Every text consists of bytes, and all 256 are in the vocabulary."),
           ("What does a � in the output of a model mean?", "Half a character was shown: the rest of its bytes is in the next token."), ("Why does Hindi need more tokens?", "Three bytes per letter, and too little Hindi in the training of the tokenizer."), ("Why can't a model count letters well?", "It sees numbers for pieces, and not the letters in them."), ("What happens with a different tokenizer?", "The numbers mean something else. There's no error message, only nonsense.")]),
    explain("In 3–5 sentences, explain to a friend why a chat model is more expensive in Hindi than in English.", "The model doesn't read words but tokens, and you pay for each one. The pieces were learned from texts that were mostly English, so frequent English words are a single token. For Hindi words, there are hardly any ready-made pieces, and they're put together out of fragments, sometimes down to single bytes. In addition, each Hindi letter needs three bytes. So the same sentence becomes several times as many tokens. Newer tokenizers that have seen more Hindi make the difference much smaller.",
            ["You pay per token, and not per word", "The pieces were learned mostly from English", "Hindi is cut into small fragments or bytes", "It can be improved with other training data"]),
], practices([
    ("calculator", r"In a text, *pot* occurs 4 times, *spot* 3 times, *pots* 2 times, and *top* once. (a) Find the first three merges. (b) Use them to cut *spots* and *stop*. (c) Which pair would WordPiece join first? (d) Somebody exchanges merges 2 and 3. Why isn't this possible?",
     r"""**(a)** Pairs: *p o*: $4 + 3 + 2 = 9$. *o t*: $9$. *s p*: $3$. *t s*: $2$. *t o*: $1$. *o p*: $1$.

Two pairs share the first place. Each program needs a fixed rule for this, otherwise two computers learn different tokenizers. We take the one that comes first in the alphabet: **o + t**.

Now: *p ot*: $9$, *s p*: $3$, *ot s*: $2$. Merge 2: **p + ot**. Then *s pot*: $3$, *pot s*: $2$. Merge 3: **s + pot**.

**(b)** *spots*: *s p o t s* → *s p ot s* → *s pot s* → *spot s*. So **spot · s**. *stop*: there's no *o t* in it. **s · t · o · p**.

**(c)** Letters: *p* $4 + 3 + 2 + 1 = 10$, *o* $10$, *t* $10$, *s* $3 + 2 = 5$.

*o t*: $\frac{9}{100} = 0.09$. *p o*: $0.09$. *s p*: $\frac{3}{5 \cdot 10} = 0.06$. *t s*: $\frac{2}{10 \cdot 5} = 0.04$. So here, both methods agree, with the same tie.

**(d)** Merge 3 needs the token *pot*, which is only created by merge 2. So the list isn't just sorted by importance: later merges are built on earlier ones."""),
    ("search", r"A company has trained its own small language model on customer messages. Since an update, it writes only nonsense, although the weights are unchanged and no error message appears. Somebody has *\"only cleaned up the tokenizer a little\"*: 20 offensive tokens were removed from the vocabulary. Explain what has happened. How could it have been done properly, and which test would have noticed it?",
     r"""**What has happened.** The number of a token is its place in the list. If you remove the entry number 5,000, all the following ones move up by one. The model still has the vector for *tea* in row 7,300, but the tokenizer now says 7,299 for *tea*. So nearly every token gets the vector of its neighbour. For the program, everything's fine: they're valid numbers.

If *merges* were removed, other tokens that were built on them may be missing as well.

**How to do it properly:**
- Leave the vocabulary alone. If certain words shouldn't be *written*, set their score to minus infinity when drawing (D2.7).
- If a token really has to go: keep its place and only change the entry, for example to `<unused_17>`.
- New tokens may only be *added at the end*. Then the table of vectors gets new rows at the bottom, and these have to be trained.

**Tests that would have noticed it:**
1. A list of 50 texts with the expected numbers, which is compared before each update.
2. *There and back:* encode, decode, compare. But careful! This test would have *passed* here, because the new tokenizer is fine by itself.
3. The loss of the model on 100 fixed messages. It would have jumped from about 3 to more than 10.
4. A checksum of the tokenizer file, saved together with the weights. If they don't fit together, the program doesn't start."""),
    ("help", r"You're supposed to choose a tokenizer for a model that reads program code, English comments and Hindi messages from users. There are 2 million messages in Hindi, 10 million lines of code, and 50 million English sentences. Vocabulary: 32,000. How do you put together the training data for the tokenizer, and how do you judge it? Which mistakes do you expect if you simply pour everything into one pot?",
     r"""**If everything goes into one pot:** English has by far the most text, so nearly all the merges will be English. Code and especially Hindi get what's left. Then Hindi pays with four times as many tokens, and that in the very texts that come from the users.

**So distribute it on purpose.** The training data of the *tokenizer* don't have to be mixed like those of the *model*. I'd start with about a third each, drawn at random, and then adjust.

**Settings:**
- Byte-level BPE, so that nothing is ever unknown.
- Spaces: groups of 2, 4, 8 spaces as tokens of their own, for the code. And nothing may be lost, because in Python, spaces have a meaning.
- Numbers: one digit per token, or groups of three *from the right*, and always in the same way.
- NFC before it (D1.1). No lower case: in code, `Order` and `order` are different things.

**Judging it:**
1. *Tokens per character,* separately for the three kinds, on texts that weren't in the training. Compare with a ready-made tokenizer.
2. *How many of the 32,000 tokens* are used in each of the three areas? And how many are hardly ever used? That's wasted space.
3. *There and back* without loss, for 1,000 nasty examples: empty lines, tabs, emoji, mixed scripts.
4. In the end, what counts is the model. Train a small one with two or three different tokenizers, and compare the *bits per byte* (D1.2), and not the perplexity per token! That one can't be compared between tokenizers.

**What would make me change the mixture?** What the users do. If 80% of the requests are in Hindi, each token saved there is worth the most."""),
    ("help", "**An open problem. There's no recipe this time.** A library wants to make 3,000 old books searchable. They're in Sanskrit, written in Devanagari, and the words are often joined into long chains: several words melt into one, and the letters at the seams change (this is called *sandhi*). There are no spaces that one could rely on, and there are only a few experts. Would you learn pieces with BPE? What speaks for it, what against it, and how would you find out whether it's any good for the search?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. What should the search be able to do?** Somebody types a word in its basic form, and wants to find all the places where it occurs, even inside a long chain and with changed edges. So the pieces mustn't simply be *frequent*. They have to be *found again*.

**2. What speaks for BPE or Unigram:** it needs no dictionary and no spaces, and 3,000 books are enough text. SentencePiece was built for exactly such cases.

**3. What speaks against it:** at the seams, letters change. The same word then looks different in two chains and is cut differently. And BPE cuts according to frequency: the same word may be one piece here, and three there, depending on its neighbours. Then the search finds only half of it.

**4. A simple alternative first:** groups of 3 to 5 characters, overlapping (B7.1). They're independent of where a word begins, and a changed edge only destroys a few of them. For a *search*, that's possibly better than any learned cutting. As characters, take what a reader sees as one (a consonant with its vowel sign), and not single code points (D1.1).

**5. Use what's known.** The rules of sandhi have been described precisely for more than 2,000 years. So for a chain, a program can produce possible ways of splitting it, and a dictionary with probabilities chooses the best one. That's Viterbi, as with Unigram, only with real words as pieces.

**6. Judging.** Ask the experts for 100 words that a reader would really look for, and for 10 places for each one, half of them inside chains. Then measure for each method: how many of the places are found, and how much rubbish is among the first 20 results (D4.3)? 1,000 places are a few days of work for two people. Without this test, you'd only be guessing.

**7. Mistakes of the scanner.** With old prints, every 20th character may be wrong. Possibly this does more harm than the cutting. Look at 50 pages before you build anything.

**8. Show what you don't know.** The search should display the original line with the place marked, so that an expert can see at a glance whether it fits."""),
]))

# ---------- Practice ----------
assert near(20 / (40 * 25), 0.02, 1e-9) and near(0.1 * 0.2 * 0.5, 0.01, 1e-9) and 256 + 1000 == 1256
assert len("दूध".encode()) == 9 and near(1000 * 2.35, 2350) and len("naan\n".encode()) == 5
PRACTICE = (maths([
    (r"In a text, *tea* occurs 6 times, *team* 3 times, and *eat* 2 times. How often does the pair *e a* occur?", "11", 0.001, "Look at which of the words contain the pair, and add up how often these words occur."),
    (r"The same words. How often does the pair *t e* occur?", "9", 0.001, "In *eat*, the *t* stands at the end."),
    (r"The merges are *e+a*, *t+ea*, *tea+m*, in this order. Into how many tokens is *steam* cut?", "2", 0.001, "Start with single letters, and go through the merges one after the other."),
    (r"And *meat*, with the same merges?", "3", 0.001, "Which of the merges find their two parts next to each other, in the right order?"),
    (r"A byte-level BPE tokenizer has learned 1,000 merges. How many tokens does its vocabulary have (without special tokens)?", "1256", 0.001, "It doesn't start with an empty vocabulary."),
    (r"*दूध* (*milk*) consists of 3 code points in Devanagari. Into how many tokens does a byte-level tokenizer cut it that has never seen Hindi, and so has no fitting merges?", "9", 0.001, "Each byte becomes a token of its own. How many bytes does a Devanagari code point need in UTF-8 (D1.1)?"),
    (r"WordPiece: *q* occurs 25 times, *u* 40 times, and the pair *q u* 20 times. What's its score?", "0.02", 0.0005, "The count of the pair, divided by the product of the two single counts."),
    (r"Unigram: $P(s) = 0.1$, $P(po) = 0.2$, $P(t) = 0.5$. What's the probability of the split *s · po · t*?", "0.01", 0.0001, "Multiply the probabilities of the pieces."),
    (r"For each token, a model has a vector with 1,000 numbers. By how many *million* does the number of parameters in this table grow if the vocabulary is enlarged from 50,000 to 80,000?", "30", 0.001, "Only the new rows count."),
]), coding([
    ("Write `merge(symbols, a, b)`: go through the list from left to right, and join each `a` that's directly followed by `b` into one piece. Return a new list. Joined pieces aren't used again in the same pass.",
     "def merge(symbols, a, b):\n    # TODO\n    pass\n\nprint(merge(['c', 'h', 'a', 'i'], 'a', 'i'))",
     "def merge(symbols, a, b):\n    out, i = [], 0\n    while i < len(symbols):\n        if symbols[i:i + 2] == [a, b]:\n            out.append(a + b)\n            i += 2\n        else:\n            out.append(symbols[i])\n            i += 1\n    return out\n\nprint(merge(['c', 'h', 'a', 'i'], 'a', 'i'))",
     "assert merge(['c', 'h', 'a', 'i'], 'a', 'i') is not None, 'nothing is returned yet'\nassert merge(['c', 'h', 'a', 'i'], 'a', 'i') == ['c', 'h', 'ai']\nassert merge(['a', 'a', 'a'], 'a', 'a') == ['aa', 'a'], 'from left to right, and the middle a is only used once'\nassert merge(['a', 'i', 'x', 'a', 'i'], 'a', 'i') == ['ai', 'x', 'ai'], 'all the places, and not only the first one'\nassert merge(['ai', 'r'], 'a', 'i') == ['ai', 'r'] and merge([], 'a', 'b') == []\n_s = ['a', 'i']\nmerge(_s, 'a', 'i')\nassert _s == ['a', 'i'], 'the list that was passed must not change'",
     ["With a `while` loop, you can move on by 1 or by 2 places.", "`symbols[i:i + 2]` also works at the end: then it's simply shorter."]),
    ("Write `wordpiece(word, vocab)`: BERT's way of cutting. From left to right, always take the longest piece in `vocab` (a set). Pieces that don't stand at the beginning of the word are stored with `##` in front. If nothing fits at some place, return `['[UNK]']`.",
     "def wordpiece(word, vocab):\n    # TODO\n    pass\n\nprint(wordpiece('teapots', {'tea', '##pot', '##s', 'te'}))",
     "def wordpiece(word, vocab):\n    out, start = [], 0\n    while start < len(word):\n        for end in range(len(word), start, -1):\n            piece = ('##' if start else '') + word[start:end]\n            if piece in vocab:\n                break\n        else:\n            return ['[UNK]']\n        out.append(piece)\n        start = end\n    return out\n\nprint(wordpiece('teapots', {'tea', '##pot', '##s', 'te'}))",
     "_v = {'tea', '##pot', '##s', 'te', '##a', 'pot', '##po', 's'}\nassert wordpiece('teapots', _v) is not None, 'nothing is returned yet'\nassert wordpiece('teapots', _v) == ['tea', '##pot', '##s'], f\"got {wordpiece('teapots', _v)}\"\nassert wordpiece('pot', _v) == ['pot']\nassert wordpiece('teax', _v) == ['[UNK]'], 'if one piece is missing, the whole word becomes [UNK]'\nassert wordpiece('spot', _v) == ['s', '##pot'], 'inside a word, only pieces with ## count'\nassert wordpiece('ab', {'a', 'b'}) == ['[UNK]']",
     ["Try the longest end first, and make it shorter step by step.", "A `for` loop in Python can have an `else`: it runs if there was no `break`."]),
    ("Write `show(tokens)`: `tokens` is a list of bytes objects that a model writes one after the other. Return a list with what can be displayed after each token: the new text, or `''` if a character isn't complete yet. Incomplete bytes wait for the next token.",
     "def show(tokens):\n    # TODO\n    pass\n\nprint(show([b'hot ', b'\\xe0\\xa4', b'\\x9a!']))",
     "import codecs\n\ndef show(tokens):\n    reader = codecs.getincrementaldecoder('utf-8')()\n    return [reader.decode(t) for t in tokens]\n\nprint(show([b'hot ', b'\\xe0\\xa4', b'\\x9a!']))",
     "_r = show([b'hot ', b'\\xe0\\xa4', b'\\x9a!'])\nassert _r is not None, 'nothing is returned yet'\nassert _r == ['hot ', '', '\\u091a!'], f'got {_r}'\n_t = 'caf\\u00e9 \\u091a\\u093e\\u092f \\U0001FAD6 ok'\nfor _n in (1, 2, 3, 5):\n    _b = _t.encode('utf-8')\n    _r = show([_b[i:i + _n] for i in range(0, len(_b), _n)])\n    assert ''.join(_r) == _t and '\\ufffd' not in ''.join(_r), f'with tokens of {_n} bytes, the text is wrong'\nassert show([b'a\\xf0\\x9f', b'\\xab', b'\\x96b']) == ['a', '', '\\U0001FAD6b'], 'what is complete is shown at once, and only the rest waits'",
     ["Collect the bytes, and try to decode them. The longest beginning that works can be shown.", "Python has something ready-made for this: `codecs.getincrementaldecoder`."]),
    output_question("**In the notebook: Practice 1, *The price of a language*.** Write `price` there (the button *Open in Colab* is in the Understand stage, the problem is under *Part 2*). When the tests pass, the check prints an output. Paste it here.", P1, "Practice 1", ["`tokenizer.encode(text)` returns a list of numbers.", "Divide the number of tokens by a million before you multiply by the price."]),
    output_question("**In the notebook: Practice 2, *Cut without breaking anything*.** Write a function that shortens a text to a number of tokens, and never leaves half a character. Paste the output here.", P2, "Practice 2", ["Take the first `limit` tokens, and try to decode them.", "If this doesn't work, leave out one more token, and try again."]),
]), concepts([
    ("You see that a model makes many mistakes with seven-digit numbers. What do you look at first?", ["The learning rate", "How the tokenizer cuts numbers: the groups may not fit the places", "Whether there are enough layers", "The temperature"], 1, "If *1234567* becomes *123 · 456 · 7*, the same digit has a different value depending on the length of the number."),
    ("Why does byte-level BPE need no `<unk>`?", ["Its vocabulary contains all the words", "It ignores unknown characters", "It was trained with more data", "Each text consists of bytes, and all 256 bytes are in the vocabulary"], 3, "In the worst case, a word is cut into single bytes. Nothing gets lost."),
    ("Two tokenizers, 30,000 and 60,000 entries. The second one needs 4% fewer tokens on your texts. What speaks for the smaller one?", ["Half as many vectors and output scores, and each token was seen more often in the training", "It's always more accurate", "It has no unknown words", "It's lossless"], 0, "A saving of 4% in length can be less than what the large table costs, above all with small models."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which statements about BPE are true? Select all.", [0, 1, 4], "It doesn't look for the longest piece, and meaning plays no role.", {"options": ["It joins the most frequent pair of neighbours in each step", "The order of the merges matters when it's applied", "It finds prefixes and roots, because it understands the meaning", "For a new word, it always takes the longest token that fits", "The same text always gives the same tokens"]}),
    ("numerical", "Numerical", "The merges are *o+t*, *p+ot*, in this order. Into how many tokens is *teapot* cut?", "4", "*t · e · a · pot*.", {"tolerance": 0.001}),
    ("true-false", "Theory", "You can exchange a model's tokenizer for a better one without changing the model.", 1, "False. The numbers would mean something else, and the model would get the wrong vectors.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", "A byte-level BPE vocabulary has 5,256 entries and no special tokens. How many merges were learned?", "5000", "The 256 bytes were there from the beginning.", {"tolerance": 0.001}),
    ("mcq", "Practical", "The same text needs 5 times as many tokens in Hindi as in English. What would reduce this the most?", 2, "Then merges for frequent Hindi characters and words are learned.", {"options": ["A smaller vocabulary", "Lower case", "More Hindi in the training data of the tokenizer, and a larger vocabulary", "A higher temperature"]}),
    ("numerical", "Numerical", r"Unigram: $P(te) = 0.1$, $P(a) = 0.2$, $P(t) = 0.3$, $P(ea) = 0.1$. What's the probability of the best split of *tea*?", "0.03", r"*t · ea*: $0.3 \cdot 0.1 = 0.03$, against *te · a*: $0.02$.", {"tolerance": 0.0001}),
    ("debugging", "Coding", "When this chat program answers in Hindi, strange � signs appear between the letters. Why?", 1, "A token can be half a character. The bytes have to be collected until the character is complete.", {"code": "for token in model.generate(prompt):\n    print(token_bytes(token).decode('utf-8', errors='replace'), end='')", "options": ["The model can't speak Hindi", "Each token is decoded by itself, although a character may be spread over two tokens", "The font is missing", "The prompt is too long"]}),
    ("interpretation", "Practical", "A prompt ends with *The answer is: * (with a space at the end), and the answers are worse than without this space. What's the explanation?", 3, "Usually, the space belongs to the next token. Here, it's already there by itself, which was rare in the training.", {"options": ["The model is broken", "The space makes the prompt too long", "The temperature is too high", "The space at the end becomes a token of its own, and the model has hardly ever seen a word following it in this way"]}),
    ("ordering", "Theory", "Bring one round of BPE training into the right order.", [2, 0, 3, 1], "Count, choose, note, replace, and then count again.", {"items": ["Choose the most frequent pair", "Replace the pair everywhere by the new token", "Count all the pairs of neighbours", "Add the pair to the list of merges"]}),
    ("interview", "Theory", "An interviewer asks: *\"Why do LLMs use subword tokenization, and what problems does it cause?\"* Write your answer, then tick the points you covered.",
     ["Words: unbounded vocabulary and unknown words. Characters: sequences too long, units without meaning", "BPE: repeatedly merge the most frequent pair; apply the merges in order", "Byte-level start means that no text is ever unknown", "Weak at spelling, letter counting and arithmetic, because the model doesn't see characters or digit positions", "Unequal cost across languages, depending on the tokenizer's training data", "Practical issues: whitespace, special tokens and injection, tokenizer and model must match"], "Ask which model they use, and name the size of its vocabulary. This shows that you've looked at one yourself.", {}),
])

STARTER = '''import math
import re
from collections import Counter


def chunks(text):
    """Cuts a text into words with the space in front. Nothing gets lost: "".join(chunks(text)) == text"""
    return re.findall(r" ?\\S+|\\s+", text)


def learn(text, n):
    # Learn at most n merges. Everything works with bytes: the start is [bytes([b]) for b in chunk.encode("utf-8")]
    # TODO: count each different chunk once, with its frequency. Then again and again: count all the pairs of neighbours inside
    # the chunks, join the most frequent pair everywhere, and note it. If there's a tie: the smaller pair (min).
    # Stop earlier if no pair occurs at least twice.
    # Return the list of merges: [(b"a", b"i"), (b"h", b"ai"), ...]
    pass


def encode(text, merges):
    # TODO: a list of numbers. 0 to 255 are the bytes, and 256 + k is the token that was created by merge k.
    # For each chunk: start with bytes, and join the pair that was learned EARLIEST, until nothing fits any more
    pass


def decode(ids, merges):
    # TODO: put the bytes of all the tokens together, and only then decode them (errors="replace")
    pass


def best_split(word, prob):
    # Unigram: prob is a dictionary from the piece to its probability.
    # TODO: the list of pieces with the largest product (calculate with logarithms), or None if it's impossible
    pass


# ---- the demo ----
@@TEXTS@@

if learn("a a", 1) is not None and encode("a", []) is not None:
    print("tokens for a new sentence        English   Hindi")
    for name, text in (("only bytes", ""), ("learned from English", ENGLISH), ("learned from Hindi", HINDI), ("learned from both", ENGLISH + " " + HINDI)):
        merges = learn(text, 150)
        print(f"{name:<22} {len(merges):>3} merges {len(encode(NEW['English'], merges)):>7} {len(encode(NEW['Hindi'], merges)):>7}")
    if decode([104], []) is not None:
        ids = encode(NEW["Hindi"], merges)
        print("there and back:", decode(ids, merges) == NEW["Hindi"])
        print("token by token:", " | ".join(decode([i], merges) for i in ids))
        print("English:       ", " | ".join(decode([i], merges) for i in encode(NEW["English"], merges)))
prob = {"h": 0.05, "a": 0.05, "i": 0.05, "r": 0.05, "ha": 0.02, "ai": 0.08, "hai": 0.04, "air": 0.06}
if best_split("h", prob) is not None:
    print("Unigram:", best_split("hair", prob), best_split("chair", prob))
'''.replace("@@TEXTS@@", '''ENGLISH = """We drink hot chai in the morning. The chai is sweet and strong. Please bring two glasses of water. The milk is fresh today.
My brother eats hot samosas. We come to the stall in the evening. The water is cold. Two friends drink chai in the evening."""
HINDI = """हम सुबह गरम चाय पीते हैं। चाय मीठी और कड़क है। कृपया दो गिलास पानी लाइए। आज दूध ताज़ा है।
मेरा भाई गरम समोसे खाता है। हम शाम को दुकान पर आते हैं। पानी ठंडा है। दो दोस्त शाम को चाय पीते हैं।"""
NEW = {"English": "My friends drink cold milk in the morning.", "Hindi": "मेरे दोस्त सुबह ठंडा दूध पीते हैं।"}''')
M1 = r"""_toy = ' '.join(['x'] + ['chai'] * 5 + ['chair'] * 2 + ['hair'] * 3 + ['rail'] * 2)
assert learn('a a', 1) is not None, 'learn returns nothing yet'
_m = learn('\n'.join(_toy.split()[1:]), 4)
assert [tuple(p) for p in _m] == [(b'a', b'i'), (b'h', b'ai'), (b'c', b'hai'), (b'hai', b'r')], f'this is the worked example, and you get {_m}. Do you count again after each merge?'
assert learn('abc', 10) == [], 'every pair occurs only once: stop'
assert [tuple(p) for p in learn('ab\nab\ncd\ncd', 2)] == [(b'a', b'b'), (b'c', b'd')], 'a tie: the smaller pair first'
assert [tuple(p) for p in learn(' tea tea', 9)][0] == (b' ', b't'), 'the space belongs to the word, and is joined like everything else'
assert [tuple(p) for p in learn('\u091a\n\u091a', 5)] == [(b'\xa4', b'\x9a'), (b'\xe0', b'\xa4\x9a')], 'work with the bytes of UTF-8, and not with characters'
assert [tuple(p) for p in learn('aaaa', 5)] == [(b'a', b'a')], 'aaaa: the pair a a is counted 3 times. After the merge, aa aa occurs only once'"""
M2 = r"""_m = [(b'a', b'i'), (b'h', b'ai'), (b'c', b'hai'), (b'hai', b'r')]
assert encode('a', []) is not None, 'encode returns nothing yet'
assert list(encode('chairs', _m)) == [258, 114, 115], f"chairs should become chai, r, s, and you get {encode('chairs', _m)}"
assert list(encode('hair', _m)) == [259] and list(encode('rain', _m)) == [114, 256, 110]
assert list(encode('abc', [(b'b', b'c'), (b'a', b'b')])) == [97, 256], 'the merge that was learned EARLIER comes first, even if another one fits further to the left'
assert list(encode('', _m)) == [] and list(encode(' ', _m)) == [32]
assert decode([104, 105], []) is not None, 'decode returns nothing yet'
assert decode([258, 114, 115], _m) == 'chairs'
_h = '\u091a\u093e\u092f'
_n = learn(f'{_h} {_h} {_h} hot tea hot tea', 30)
assert decode(encode(_h, _n), _n) == _h and decode([0xE0, 0xA4, 0x9A], []) == '\u091a', 'first put all the bytes together, and then decode. A single token may be half a character'
for _t in ('', '  two  spaces ', 'line\n\n\tbreak', 'caf\u00e9 cafe\u0301', '\U0001FAD6 never seen \U0001F468\u200d\U0001F469', 'हिन्दी और English', '1,234.50'):
    assert decode(encode(_t, _n), _n) == _t, f'there and back, {_t!r} has changed'
assert len(encode(f'{_h} {_h}', _n)) <= 3, 'the word was learned, so it should be one token now (with and without a space in front)'"""
M3 = r"""_p = {'h': .05, 'a': .05, 'i': .05, 'r': .05, 'ha': .02, 'ai': .08, 'hai': .04, 'air': .06}
assert best_split('h', _p) is not None, 'best_split returns nothing yet'
assert list(best_split('hair', _p)) == ['h', 'air'], f"this is the worked example, and you get {best_split('hair', _p)}. The longest piece first isn't always the best way"
assert list(best_split('hai', _p)) == ['hai'] and list(best_split('hha', _p)) == ['h', 'ha']
assert best_split('chair', _p) is None, 'there is no piece for c'
assert list(best_split('ab' * 300, {'a': 0.1, 'b': 0.1, 'ab': 0.009, 'ba': 0.5}))[:3] == ['a', 'ba', 'ba'], 'long words: 0.1 to the power of 600 is 0 for the computer. Add logarithms'
assert list(best_split('aab', {'a': 0.9, 'aa': 0.1, 'aab': 0.5, 'b': 0.9})) == ['a', 'a', 'b'], 'three frequent pieces can be better than one rare one'"""

write_chapter(MODULE, "tw-subword", SLUG, "Subword Tokenizers", [
    ("subword tokenizer", "Cuts texts into learned pieces: frequent words stay whole, and rare ones are put together out of parts."),
    ("byte pair encoding", "BPE: join the most frequent pair of neighbours again and again. The list of merges, in its order, is the tokenizer."),
    ("byte-level BPE", "BPE that starts with the 256 possible bytes, so that no text is ever unknown."),
    ("WordPiece", "Joins pairs that occur often compared with their parts, and cuts new words with the longest piece that fits.", r"\frac{c(ab)}{c(a)\,c(b)}"),
    ("Unigram tokenizer", "Each piece has a probability, and a word is cut so that the product is as large as possible.", r"\arg\max \prod_i P(\text{piece}_i)"),
    ("SentencePiece", "A library for learning BPE or Unigram tokenizers. It treats the space as an ordinary character."),
    ("special token", "A sign with a fixed meaning for the model, such as the end of a text. It must never come from a user's input."),
    ("glitch token", "A token that's in the vocabulary, but hardly ever occurred in the training of the model, so that its vector means nothing."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, r"""
**Carve your own box of stamps.** You'll build a byte-level BPE tokenizer, as in the GPT models: small, but complete, and without any loss.

1. `learn`: which pairs belong together?
2. `encode` and `decode`: there and back, for every text in the world.
3. `best_split`: the other way, with probabilities and Viterbi.

Then read the output. How many tokens does the Hindi sentence need if the tokenizer has only ever seen English, and how many the other way round? What does the mixture cost the English readers? And look at the line *token by token*: where do the � signs come from, although *there and back* is true?""", STARTER, [
    ("Learn the pairs", "Byte pair encoding, from scratch.", M1), ("There and back", "Encode and decode without loss.", M2), ("The best way", "Unigram, with Viterbi.", M3)]))
