"""
Generates B7.1 "Text as Features: Bag of Words and TF-IDF" (in our own words).

Run from the repo root (needs scikit-learn for the experiment):
    python3 scripts/content/applied-ml/b7_1_text.py
Check with scripts/content/verify_chapter.py.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from chapter_kit import *  # noqa: E402,F403

import numpy as np

MODULE, SLUG = "applied-ml", "01-text-features"

# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
NOTES = ["good chai good price", "cold chai", "good chai cold snacks", "chai snacks"]
WORDS = ["chai", "cold", "good", "price", "snacks"]
X = np.array([[n.split().count(w) for w in WORDS] for n in NOTES], float)
DF = (X > 0).sum(0)
IDF = np.log(4 / DF)
T = X * IDF
cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
assert DF.tolist() == [4, 2, 2, 1, 2] and np.allclose(IDF.round(3), [0, 0.693, 0.693, 1.386, 0.693])
assert np.isclose(T[0, 2], T[0, 3]) and near(cos(X[0], X[1]), 0.29) and near(cos(X[0], X[2]), 0.61) and near(cos(T[0], T[2]), 0.41) and cos(T[0], T[1]) == 0
Q = np.array([0, 1, 0, 0, 1.0]) * IDF
assert near(cos(Q, T[2]), 0.82) and near(cos(Q, T[1]), 0.71) and near(cos(Q, T[3]), 0.71)
smooth = lambda df, n=4: math.log((1 + n) / (1 + df)) + 1
assert near(smooth(4), 1) and near(smooth(2), 1.51) and near(smooth(1), 1.92)
grams = lambda w, n=3: {w[i:i + n] for i in range(len(w) - n + 1)}
a, b = grams("cardamom"), grams("cardamon")
assert len(a) == len(b) == 6 and len(a & b) == 5 and len(a | b) == 7
assert 10000 * 30000 * 8 / 1e9 == 2.4 and 10000 * 20 / (10000 * 30000) < 0.0007
box = lambda w, m=8: sum(ord(c) - 96 for c in w) % m
assert (box("tea"), box("eat"), box("hot"), box("cold")) == (2, 2, 3, 2) and sum(ord(c) - 96 for c in "cold") == 34

# ---------------------------------------------------------------------------
# A real test with invented guest-book notes (so we know exactly what's difficult about them)
# ---------------------------------------------------------------------------
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

GOOD = "tasty hot fresh friendly quick clean lovely crisp fragrant perfect".split()
BAD = "cold stale rude slow dirty burnt watery bitter soggy awful".split()
THINGS = "chai coffee samosa pakora biscuit toast service table cup milk helper queue".split()
FILL = "today again yesterday really honestly this morning with my sister after work near the station on a rainy day as always for the first time".split()


def typo(w, r):
    if len(w) < 4:
        return w
    i, k = r.integers(1, len(w) - 1), r.integers(3)
    return w[:i] + w[i + 1:] if k == 0 else w[:i] + w[i + 1] + w[i] + w[i + 2:] if k == 1 else w[:i] + w[i] + w[i:]


def note(r, y, negation, typos):
    s = []
    for _ in range(r.integers(1, 4)):
        g = y if r.random() < 0.85 else 1 - y
        n = r.random() < negation
        w = r.choice(GOOD if g != n else BAD)
        s += ["the", r.choice(THINGS), "was"] + (["not"] if n else []) + [w] + list(r.choice(FILL, r.integers(0, 6)))
    return " ".join(typo(w, r) if r.random() < typos else w for w in s)


def guest_book(n, seed, negation, typos):
    r, y = np.random.default_rng(seed), np.arange(n) % 2
    return [note(r, int(v), negation, typos) for v in y], y


BUILD = [("Counts", CountVectorizer), ("TF-IDF", TfidfVectorizer), ("TF-IDF + word pairs", lambda: TfidfVectorizer(ngram_range=(1, 2))), ("TF-IDF of letter pieces", lambda: TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)))]
RESULT = []
for name, make in BUILD:
    line = [name]
    for world in ((0, 0), (0.4, 0), (0, 0.3)):
        new = guest_book(2000, 999, *world)
        line.append(f"{100 * np.mean([make_pipeline(make(), LogisticRegression(C=10, max_iter=2000)).fit(*guest_book(200, s, *world)).score(*new) for s in range(10)]):.0f}%")
    RESULT.append(line)
print(*RESULT, sep="\n")
assert RESULT == [["Counts", "82%", "53%", "76%"], ["TF-IDF", "85%", "53%", "79%"], ["TF-IDF + word pairs", "85%", "78%", "80%"], ["TF-IDF of letter pieces", "85%", "53%", "83%"]]

DEMO_NOTES = '''GUESTS = [
    ("The chai was hot and the samosa was crisp", 1), ("Lovely chai, friendly helper", 1), ("Fresh biscuits and good chai", 1),
    ("The samosa was perfect, the chai too", 1), ("Quick service, and the cups were clean", 1), ("Friendly people and fresh pakoras", 1),
    ("The chai was cold and the helper was rude", 0), ("Cold samosa, slow service", 0), ("Dirty cups, never again", 0),
    ("We waited for an hour, and then the chai was cold", 0), ("The toast was burnt and the milk was sour", 0), ("Slow and rude, and the table was dirty", 0)]
'''
CODE_TABLE = """import numpy as np
notes = ['good chai good price', 'cold chai', 'good chai cold snacks', 'chai snacks']
words = sorted({w for note in notes for w in note.split()})
X = np.array([[note.split().count(w) for w in words] for note in notes])
df = (X > 0).sum(axis=0)                       # in how many notes does the word occur?
idf = np.log(len(notes) / df)

print(f"{'':<10}" + ''.join(f'{w:>8}' for w in words))
for name, row in [('df', df), ('idf', idf.round(2))] + [(f'note {i + 1}', (x * idf).round(2)) for i, x in enumerate(X)]:
    print(f'{name:<10}' + ''.join(f'{v:>8}' for v in row))

T = X * idf
def cosine(a, b):
    return a @ b / np.linalg.norm(a) / np.linalg.norm(b)
print('notes 1 and 2, counts:', round(cosine(X[0], X[1]), 2), '  TF-IDF:', round(cosine(T[0], T[1]), 2))
print('notes 1 and 3, counts:', round(cosine(X[0], X[2]), 2), '  TF-IDF:', round(cosine(T[0], T[2]), 2))"""
CODE_TYPO = """def pieces(word, n=3):
    word = f'_{word}_'                         # the marks show where the word begins and ends
    return {word[i:i + n] for i in range(len(word) - n + 1)}

def jaccard(a, b):                             # what they share, divided by everything they have together
    a, b = pieces(a), pieces(b)
    return len(a & b) / len(a | b)

menu = ['cardamom', 'cinnamon', 'samosa', 'pakora', 'ginger', 'biscuit']
for typed in ('cardamon', 'cinamon', 'somosa', 'gingr', 'pizza'):
    best = max(menu, key=lambda word: jaccard(typed, word))
    print(f'{typed:<10} -> {best:<10} {jaccard(typed, best):.2f}')"""
CODE_LIB = DEMO_NOTES + """
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

texts, y = zip(*GUESTS)
model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=1), LogisticRegression())
model.fit(texts, y)

words = model[0].get_feature_names_out()
weights = model[1].coef_[0]
order = weights.argsort()
print(len(texts), 'notes,', len(words), 'columns')
print('speak against:', ', '.join(words[i] for i in order[:5]))
print('speak for    :', ', '.join(words[i] for i in order[::-1][:5]))
for new in ('Hot chai and a friendly helper', 'The helper was rude and slow', 'Zebra xylophone'):
    print(f'{new:<32} P(happy) = {model.predict_proba([new])[0, 1]:.2f}')"""

UNDERSTAND = [
    story("The Guest Book", r"""Meena has put a guest book on the counter. After three months, there are four hundred notes in it. She'd like to know which guests were unhappy, and why. But who's going to read all that?

"I'll count the words," says the helper. In the evening, he comes back proudly. "The most frequent word is *chai*! It's in nearly every note. Then *the*, *was* and *and*."

"Wonderful," says Meena. "Now I know that people drink chai at my tea stall."

The niece takes the book. "A word that everybody uses doesn't tell you anything about *one* note," she says. "Look for words that are rare in the whole book, but appear in *this* note." She turns the pages. "Here. *Cockroach*. Only one single note in three months has this word."

Meena turns pale.

"You see," says the niece, "one rare word can be worth more than a hundred frequent ones." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
All our models want a table with numbers. A text isn't one. In this chapter, you'll build the bridge, and it's surprisingly simple. Five parts:

1. **From words to a table:** count, and forget the order.
2. **TF-IDF:** which words really matter?
3. **What you can do with it:** search, compare, classify.
4. **Better pieces:** word pairs against "not good", and letter pieces against typing errors.
5. **Limits:** what gets lost, and what comes after this.

You need the cosine (A2.3) and the logarithm. If you know naive Bayes (B3.2), you've already met the bag of words. A good place for a break is after part 3."""),
    callout("u-bag", "definition", "Part 1: The bag of words", r"""
The recipe has three steps:

1. **Cut the text into pieces.** Such a piece is called a **[[token]]**. The simplest rule: write everything in small letters, leave out the punctuation marks, and cut at the spaces.
2. **Collect the [[vocabulary]]:** all the different tokens that occur in the training texts. Each one gets a column.
3. **Count.** One row per text, one column per word. In the table, you write how often the word occurs in this text.

That's the **[[document-term matrix]]**. "Bag" means: the words are thrown into a bag and shaken. *"The dog bites the man"* and *"the man bites the dog"* get exactly the same row.

That sounds brutal. And yet, for many tasks (what's it about? is it spam? is the guest happy?), it's astonishingly good, because the *choice* of the words already reveals most of it."""),
    worked("u-we-bag", "Four notes become a table", [
        ("The notes", r"1: *good chai good price*. 2: *cold chai*. 3: *good chai cold snacks*. 4: *chai snacks*."),
        ("The vocabulary", r"Sorted: chai, cold, good, price, snacks. Five columns."),
        ("Note 1", r"One chai, no cold, *two* goods, one price, no snacks: $(1, 0, 2, 1, 0)$."),
        ("Notes 2 to 4", r"$(1, 1, 0, 0, 0)$, $\;(1, 1, 1, 0, 1)$, $\;(1, 0, 0, 0, 1)$."),
        ("A new note arrives: \"hot chai\"", r"*Hot* isn't in the vocabulary, so it has no column. It's simply left out: $(1, 0, 0, 0, 0)$.")],
        "The columns are fixed at training time. Whatever the model has never seen, it can't use later. That's why the vocabulary should come from many texts."),
    viz("u-viz-table", "The four notes as numbers", "grid", {"rows": 5, "cols": 6, "showLabels": True, "colorScale": {"min": 0, "max": 2, "startColor": "#ffffff", "endColor": "#D9A5E8"},
        "cells": [[{"value": 0, "label": v} for v in ["·"] + WORDS]] + [[{"value": 0, "label": f"note {i + 1}"}] + [{"value": int(v), "label": str(int(v)), "highlight": bool(v)} for v in row] for i, row in enumerate(X)]}),
    callout("u-sparse", "note", "Nearly only zeros", r"""
Real tables are gigantic. 10,000 notes with 30,000 different words are 300 million cells. As normal numbers, that's $2.4$ gigabytes.

But a note only has about 20 words. So more than 99.9% of the cells are 0! That's why nobody stores this table completely, but only the list of the cells that aren't 0: a *sparse matrix*. In our example, 200,000 entries instead of 300 million.

You have to know this for two reasons. In scikit-learn, you get such a sparse matrix, and `X.toarray()` can blow up your memory. And subtracting the mean of each column (as in PCA or in standardizing) turns all the zeros into other numbers, and the advantage is gone."""),
    callout("u-tfidf", "definition", "Part 2: Which words matter?", r"""
Two thoughts, two numbers:

- **[[term frequency]] (tf):** a word that's repeated *in this text* is important for it. So: how often does it occur here?
- **[[inverse document frequency]] (idf):** a word that occurs in *many* texts doesn't distinguish anything. With $N$ texts, of which $\text{df}$ contain the word:

$$\text{idf} = \ln\frac{N}{\text{df}}.$$

If it's in every text, that's $\ln 1 = 0$. If it's in one of a thousand, it's $\ln 1000 \approx 6.9$.

Multiply the two, and you get **[[TF-IDF]]**:

$$\text{tf-idf} = \text{tf} \cdot \ln\frac{N}{\text{df}}.$$

A large value means: *frequent here, rare elsewhere*. That's exactly the niece's rule.

Why the logarithm? The difference between 1 and 10 texts is important, and the one between 1,001 and 1,010 isn't. And there's a deeper reason: $\ln\frac{N}{\text{df}}$ is the *surprise* (A5.11) of meeting this word in a text drawn at random."""),
    worked("u-we-tfidf", "The weights for our four notes", [
        ("In how many notes?", r"chai: 4. cold, good and snacks: 2 each. price: 1."),
        ("The idf values", r"chai: $\ln\frac44 = 0$. cold, good, snacks: $\ln\frac42 = 0.693$. price: $\ln\frac41 = 1.386$."),
        ("Note 1: good chai good price", r"good: $2 \cdot 0.693 = 1.386$. price: $1 \cdot 1.386 = 1.386$. chai: $1 \cdot 0 = 0$."),
        ("Look at that", r"*good* appears twice, and *price* only once. But both get the same weight, because *price* is rarer."),
        ("And the chai?", r"It's in every note, so it disappears completely. Nobody had to write a list of boring words. The data has found it by itself.")],
        "Words like *the*, *and* and *was* vanish in the same way. Many people delete such *stop words* with a ready-made list. With TF-IDF, that's rarely necessary, and it's sometimes harmful: *not* is on many of these lists."),
    viz("u-viz-idf", "How much is a word worth? (1,000 texts)", "function-plot", {
        "x": {"min": 1, "max": 1000, "label": "in how many texts does it occur?"}, "y": {"min": 0, "max": 8, "label": "weight"},
        "params": [{"name": "d", "min": 1, "max": 1000, "step": 1, "value": 100, "label": "texts with this word"}],
        "functions": [{"expr": "log(1000/x)", "label": "idf = ln(N / df)", "color": PURPLE}, {"expr": "log(1001/(1+x))+1", "label": "scikit-learn's version", "color": BLUE, "dashed": True}],
        "points": [{"x": "d", "y": "log(1000/d)", "label": "your word", "color": ORANGE}],
        "instructions": "Pull the slider slowly from the right to the left. From 1,000 to 500 texts, hardly anything happens (0.69). But the last few steps on the left make a huge difference: that's where the rare words live. The dashed curve never reaches 0."}),
    quick("u-qc-idf", r"500 texts, and 5 of them contain the word *refund*. In one text, it occurs 3 times. What's its TF-IDF value there? (With $\ln\frac{N}{\text{df}}$, 1 decimal)", "13.8", r"$3 \cdot \ln\frac{500}{5} = 3 \cdot \ln 100 \approx 3 \cdot 4.605 = 13.8$.", 0.06),
    callout("u-smooth", "warning", "Why does scikit-learn show other numbers?", r"""
If you check our numbers with `TfidfVectorizer`, you'll get different ones. That's not a mistake. The library changes two things:

**1. A smoother idf:** $\ln\frac{1 + N}{1 + \text{df}} + 1$. It's as if there were one additional text with all the words in it, so you never divide by 0. And because of the $+1$, a word that's in *every* text keeps the weight 1 and doesn't vanish. In our example: chai $1$, good $1.51$, price $1.92$.

**2. Each row gets the length 1** (it's divided by its norm, A2.1). Otherwise, a long note would have larger numbers than a short one, only because it's longer.

There are more variants, for example $1 + \ln(\text{tf})$ instead of tf: whoever writes *good* ten times isn't ten times as happy. So always say *which* TF-IDF you mean."""),
    callout("u-use", "definition", "Part 3: What can you do with it?", r"""
Now every text is an arrow in a space with thousands of directions. And with arrows, you know what to do:

- **Compare:** the cosine of the angle (A2.3) says how similar two texts are. 1: the same mixture of words. 0: no common word that matters.
- **Search:** treat the question like a very short text, and sort all the texts by their cosine with it. That's a search engine!
- **Classify:** put the table into logistic regression (B2.5), naive Bayes (B3.2), or a linear SVM (B3.3).

For texts, *linear* models are especially popular. With thousands of columns, there's nearly always a plane that separates the classes. They're fast with sparse tables, and you can read off which words speak for what."""),
    worked("u-we-similar", "Who's similar to whom?", [
        ("Counts: notes 1 and 2", r"*good chai good price* and *cold chai*: $\cos = \frac{1 \cdot 1}{\sqrt6 \cdot \sqrt2} \approx 0.29$. A little similar, because of the chai."),
        ("The same with TF-IDF", r"The chai has the weight 0. There's nothing else in common: $\cos = 0$. That's right: one is a compliment, and the other one a complaint."),
        ("Counts: notes 1 and 3", r"$(1,0,2,1,0)$ and $(1,1,1,0,1)$: $\frac{1 + 2}{\sqrt6 \cdot \sqrt4} \approx 0.61$."),
        ("With TF-IDF", r"Only *good* is left in common: $\frac{1.386 \cdot 0.693}{1.960 \cdot 1.201} \approx 0.41$."),
        ("Interpretation", r"In both cases, some of the similarity was only due to the fact that all the notes are about chai.")],
        "TF-IDF measures what two texts have in common *beyond* what all of them have in common anyway."),
    worked("u-we-search", "A search engine with four notes", [
        ("The question", r"*\"cold snacks\"*. As a row: cold $0.693$, snacks $0.693$, and the rest 0.".replace('\\"', '"')),
        ("Note 3: good chai cold snacks", r"It has both words: $\frac{0.48 + 0.48}{0.98 \cdot 1.20} \approx 0.82$."),
        ("Note 2: cold chai", r"One of two: $\frac{0.48}{0.98 \cdot 0.693} \approx 0.71$."),
        ("Note 4: chai snacks", r"Also $0.71$."),
        ("Note 1: good chai good price", r"No common word: $0$. It isn't shown."),
        ("The result", r"3, then 2 and 4. Exactly the order that a person would choose.")],
        "The first web search engines worked with ideas like these, and a refined version (BM25) is still at work in many search functions today. It's hard to beat, and it costs next to nothing."),
    predict("u-prediction-unknown", "Your classifier for guest-book notes gets a text in which *no* word is in its vocabulary. What happens?", ["An error message", "It chooses a class at random", "The row consists only of zeros, and it answers with its bias, so with what's more frequent in general", "It adds the new words to the vocabulary"], 2,
        r"With $\mathbf{x} = \mathbf{0}$, only $b$ is left from $\mathbf{w}^\top\mathbf{x} + b$. The model gives an answer *without knowing anything*, and nobody notices. In practice, it's worth counting: how many of the words were known? If it's hardly any, better say \"I don't know\".".replace('\\"', '"')),
    callout("u-ngrams", "definition", "Part 4: Better pieces", r"""
Two of the bag's weaknesses can be repaired by choosing other pieces.

**Word pairs.** *"The chai was not good, it was bad"* and *"the chai was not bad, it was good"* have the same bag. But they have different *pairs*: *not good* against *not bad*. Sequences of $n$ tokens are called **[[n-gram]]s**: single words are 1-grams, and pairs 2-grams. Usually, you take both together.

The price: many more columns. A vocabulary of 10,000 words could form 100 million pairs. Fortunately, most of them never occur, but the table still becomes several times as wide.

**Letter pieces.** *Cardamom* and *cardamon* are two completely different words for the bag. But they have nearly all their *3-letter pieces* in common. These pieces also help with word endings (*wait, waited, waiting*) and with languages that write words together.

Both work with exactly the same formulas. Only step 1 of the recipe changes: what's a token?"""),
    worked("u-we-typo", "How similar are cardamom and cardamon?", [
        ("As whole words", r"Different. Similarity 0."),
        ("Pieces of cardamom", r"car, ard, rda, dam, amo, mom: six pieces."),
        ("Pieces of cardamon", r"car, ard, rda, dam, amo, mon: six pieces."),
        ("In common", r"Five."),
        ("The Jaccard similarity", r"What they share, divided by everything they have together: $\frac{5}{7} \approx 0.71$.")],
        "The **[[Jaccard similarity]]** compares two *sets*: $\\frac{|A \\cap B|}{|A \\cup B|}$. It's a simple measure, and also useful for shopping baskets, tags or lists of friends."),
    callout("u-control", "key-idea", "Keep the table small", r"""
With pairs and pieces, the vocabulary quickly explodes, and many columns occur only once. There, a model can learn by heart ("whoever writes *Tuesday* is happy"). These settings help:

- **`min_df=2`** (or 5): leave out words that occur in fewer texts. That often removes half of the columns, and hardly any knowledge.
- **`max_df=0.9`:** leave out words that occur in more than 90% of the texts.
- **`max_features=20000`:** keep only the most frequent ones.
- **Regularization** (B2.4): with more columns than texts, it's not optional.

Why do so many words occur only once? In all languages, a few words are extremely frequent, and most are extremely rare: the second most frequent one is about half as frequent as the first, the third one a third, and so on (*Zipf's law*)."""),
    viz("u-viz-zipf", "Zipf's law: a few giants, and a very long tail", "function-plot", {
        "x": {"min": 1, "max": 100, "label": "rank of the word"}, "y": {"min": 0, "max": 1000, "label": "how often it occurs"},
        "params": [{"name": "m", "min": 2, "max": 100, "step": 1, "value": 20, "label": "min_df: leave out everything below"}],
        "functions": [{"expr": "1000/x", "label": "frequency", "color": PURPLE}, {"expr": "m", "label": "your limit", "color": ORANGE, "dashed": True}],
        "points": [{"x": "(100+1000/m-abs(100-1000/m))/2", "y": "2000/(100+1000/m-abs(100-1000/m))", "label": "last word that stays", "color": ORANGE}],
        "instructions": "An idealized example: the first word occurs 1,000 times, the tenth 100 times, and the hundredth only 10 times. Raise the limit, and watch how quickly the vocabulary shrinks. The words on the far right hardly teach the model anything, because it sees them so rarely."}),
    callout("u-test", "note", "A test with invented notes", r"""
To see what each trick achieves, we let the computer write guest-book notes, happy and unhappy ones, with some disturbances. The advantage of invented notes: we know exactly what's difficult about them. We made three kinds:

- **Simple:** *the samosa was crisp today again*
- **With "not":** in 40% of the judgements, it says *was not cold* instead of *was hot*
- **With typing errors:** in 30% of the words, a letter is missing, doubled or swapped

Each model learned from 200 notes, and then had to judge 2,000 new ones. (Even a perfect reader wouldn't get 100%: some happy guests also complain about something.)"""),
    compare("u-table-test", "Logistic regression with four kinds of tables: accuracy on new notes", ["Table", "Simple", "With \"not\"", "Typing errors"], RESULT),
    worked("u-we-test", "What the table tells you", [
        ("Simple notes", r"TF-IDF brings 3 points more than counting. That's not much, but it costs nothing."),
        ("With \"not\"", r"Single words: $53\%$. That's a coin toss! *Hot* now appears in *hot* and in *not hot*. The word alone tells you nothing any more."),
        ("The rescue", r"With pairs: $78\%$. The column *not hot* knows what's meant."),
        ("Typing errors", r"The letter pieces are ahead, with $83\%$."),
        ("But look again", r"The letter pieces don't help with *not*, and the pairs hardly help with typing errors. Each trick repairs exactly *one* weakness.")],
        "So first read 50 texts yourself, and write down what goes wrong. Then you'll know which trick you need. Trying out everything blindly takes longer."),
    counter("u-counter", "More columns, more knowledge?",
        "I'll take single words, pairs, triples and all the letter pieces together. The model can then choose what it needs.",
        "With 200 notes, you'd have tens of thousands of columns. Nearly all of them occur once or twice, and the model can't tell whether they mean anything. In our test with 1,000 simple notes, adding the pairs even cost one point: 86% instead of 87%, because there was no \"not\" that would have made them necessary. Each additional kind of column has to earn its place in cross-validation. Many good text classifiers in practice consist of nothing but single words, pairs, and a linear model."),
    callout("u-limits", "definition", "Part 5: What gets lost", r"""
Even with all the tricks, a table of words has limits. You should know them, so that you notice when you've reached them:

1. **No relationship between words.** *Tasty* and *delicious* are two columns that have nothing to do with each other. If the training notes only contain *tasty*, *delicious* is worthless.
2. **Hardly any order.** Pairs only see direct neighbours. In *"not once in ten years was the chai bad"*, the *not* is far away from the *bad*.
3. **Several meanings.** The *bank* by the river and the *bank* with the money share one column.
4. **No irony.** *"Great, cold chai again."* Here, even people sometimes fail.

The way out is to give each word not a column of its own, but a *place in a space*, where similar words are close together: **embeddings** (Part D). They need much more data or a ready-made model.

But don't skip the simple way! It's ready in a minute, it runs on any computer, you can explain it, and with clear topics, it's often nearly as good. Whoever uses a language model without having tried TF-IDF doesn't know whether it was worth the money."""),
    fill("u-fill", "Your turn: weights by hand", [
        r"1,000 notes. The word *chai* occurs in 1,000 of them, *slow* in 100, and *mouse* in 10. Use $\ln\frac{N}{\text{df}}$.",
        (r"The idf of *chai* is $\;?$", "0"),
        (r"$\ln 10 \approx 2.3$. The idf of *slow* is about $\;?$ (1 decimal)", "2.3"),
        (r"The idf of *mouse* is about $\;?$ (1 decimal)", "4.6"),
        "One note says: *slow slow slow chai mouse*.",
        (r"The TF-IDF value of *slow* in it is about $\;?$ (1 decimal)", "6.9")],
        r"$\ln\frac{1000}{100} = \ln 10 \approx 2.3$, and $\ln 100 \approx 4.6$. For *slow*: $3 \cdot 2.3 = 6.9$. It beats the single mouse ($4.6$) here, because the guest really insists on it."),
    compare("u-table", "Everything at a glance", ["Pieces", "Good against", "Price", "In scikit-learn"], [
        ["Single words", "the basis", "forgets the order", "ngram_range=(1, 1)"],
        ["Words + pairs", "\"not good\", fixed phrases", "several times as many columns", "ngram_range=(1, 2)"],
        ["Letter pieces", "typing errors, word endings", "hard to interpret", "analyzer='char_wb'"],
        ["Hashing", "endless vocabularies", "words share columns", "HashingVectorizer"],
        ["Embeddings", "similar meanings", "large model, less explainable", "(Part D)"]]),
    pitfall("u-pitfall-leak", "I first calculate TF-IDF for all my texts, and then I split them into training and test data.",
        "Then the vocabulary and the idf values have already seen the test texts. In real life, new texts contain unknown words, and your test hides this from you. So split first. `fit_transform` is only for the training texts, and `transform` for all the others. The safest way is a pipeline (B6.3): `make_pipeline(TfidfVectorizer(), LogisticRegression())`. Then it's also right in cross-validation."),
    pitfall("u-pitfall-template", "My classifier recognises complaints with 99% accuracy. The most important word is \"ref\".",
        "Always look at the weights! Here, all the complaints came from the online form, which writes \"ref:\" and a number at the top. So the model recognises the *form*, and not the complaint. Email signatures, greetings, names of employees, and dates are typical traps of this kind. The good thing about word tables is that you can find this in a minute: sort the words by their weight and read the first thirty. Whatever has nothing to do with the topic should be deleted before the training."),
    deeper("u-deeper", "Hashing, BM25, and naive Bayes in disguise", r"""
**Hashing: a table without a vocabulary.** With endless streams of text, you don't want to keep a vocabulary at all. Then calculate the column directly from the word, with a *hash function*. A toy version: add up the positions of the letters in the alphabet, and take the remainder after dividing by the number of columns, say 8. *hot*: $8 + 15 + 20 = 43$, remainder 3. *tea*: $20 + 5 + 1 = 26$, remainder 2. *cold*: $34$, remainder 2 as well: a *collision*. (*eat* always collides with *tea* here. Real hash functions scatter much better.) With $2^{20}$ columns, collisions are rare and do surprisingly little harm. The price: you can no longer read off which word belongs to a column.

**BM25.** The standard in search engines since the 1990s changes TF-IDF in two places. The influence of repetition *levels off*: $\frac{\text{tf} \cdot (k + 1)}{\text{tf} + k}$ never gets larger than $k + 1$, and with $k \approx 1.5$, the fifth *chai* adds hardly anything. And long texts are corrected according to how much longer than the average they are.

**Where does the idf come from?** Karen Spärck Jones suggested it in 1972, as a rule of thumb. A justification came later: under simple assumptions, it's (approximately) the logarithm of a likelihood ratio between relevant and irrelevant texts. So it's a relative of the weights in naive Bayes (B3.2), which are also logarithms of ratios.

**NB-SVM.** Wang and Manning (2012) multiplied word columns by the naive Bayes ratios and then trained a linear model. For a long time, this few-line trick was a very strong opponent on many datasets.

**LSA: PCA for words.** If you apply the SVD (A3.5) to the document-term matrix, words that occur in similar texts get similar directions. *Tasty* and *delicious* move closer together, without any language model. In scikit-learn, it's `TruncatedSVD`, which works without subtracting the mean, so that the table stays sparse. It's the historical bridge between word tables and embeddings."""),
    case_study(r"""**Your spam folder.** For many years, filters worked with word counts and a linear model or naive Bayes. Even today, such a stage often comes first, because it can judge millions of messages per second. Only the doubtful cases go to a larger model.

**The search in the app.** Whether it's an online shop, a wiki or a mailbox: in many of them, BM25 is at work. Modern systems that let language models answer questions about your own documents often combine both: BM25 finds exact names and numbers, and embeddings find similar meanings.

**Which department?** A support centre receives 5,000 messages a day. A TF-IDF model with a linear classifier sends each one to the right team. It takes a few milliseconds, and when somebody asks why, you show the three words that decided it.

**Who's the author?** In 1964, Mosteller and Wallace examined who had written twelve disputed *Federalist Papers*. They didn't count the interesting words, but the boring ones, such as *upon* and *while*, since nobody controls how often they use them. So whether a word is "unimportant" depends on the question!

**Your own first text project.** Take 200 texts, label them yourself, and train this pipeline. After one afternoon, you'll have a result, a list of the most important words, and an idea of what's difficult. That's the best preparation for everything larger."""),
    summary(["A bag of words turns texts into a table: one row per text, one column per word. The order is lost.",
             "TF-IDF is large for words that are frequent in this text and rare in the others.",
             "Words that occur everywhere get the weight 0 (or, in scikit-learn, a small one).",
             "Compare texts with the cosine. A search engine sorts by it.",
             "Pairs of words help with \"not good\", and letter pieces with typing errors.",
             "Fit the vocabulary and the idf values only on the training texts.",
             "Linear models are strong here, and you can read which words decide. Do it!",
             "Similar meanings remain invisible. For these, you need embeddings."],
            [r"\text{idf} = \ln\frac{N}{\text{df}}", r"\text{tf-idf} = \text{tf} \cdot \text{idf}", r"\text{idf}_{\text{sklearn}} = \ln\frac{1 + N}{1 + \text{df}} + 1", r"J(A, B) = \frac{|A \cap B|}{|A \cup B|}"]),
]

TRACE = """note = 'not bad not cold'
words = note.split()
counts = {w: words.count(w) for w in words}
pairs = [a + ' ' + b for a, b in zip(words, words[1:])]
columns = len(counts) + len(pairs)"""

REINFORCE = ([
    trace_block("r-trace", "One note, two kinds of pieces", TRACE, ["A short note.", "Cut at the spaces: four tokens.", "Count each different word. *not* occurs twice.", "Neighbours form pairs: always one fewer than words.", "So many columns does this single note fill."], [(4, "columns")]),
    runnable("r-code-table", "The table from the lesson, calculated", CODE_TABLE),
    runnable("r-code-typo", "A small spelling corrector", CODE_TYPO, ()),
    runnable("r-code-lib", "The way you'd do it at work: scikit-learn", CODE_LIB, ("numpy", "scikit-learn")),
    spot("Find the flaw", [r"There are 100 texts. *Tea* occurs in 100 of them, and *mouse* in 1.", r"So the idf of *tea* is $\ln\frac{100}{100} = 0$, and the idf of *mouse* is $\ln\frac{100}{1} \approx 4.6$.",
        r"A text contains *tea* 50 times and *mouse* once. So *tea* gets the larger TF-IDF value, because 50 is much more than 1.", r"In a search for *mouse*, this text will be near the top."], 2,
        r"$50 \cdot 0 = 0$. No matter how often a word is repeated: if it occurs in every text, it doesn't distinguish anything. *Mouse* gets $1 \cdot 4.6$."),
    matching("Which tool for which problem?", [("Guests write \"not good\" and \"not bad\"", "Word pairs"), ("Many typing errors in the messages", "Letter pieces"), ("The word \"the\" dominates every comparison", "idf"), ("Long texts always win in the search", "Divide each row by its length"), ("\"Tasty\" and \"delicious\" should be similar", "Embeddings")],
        "First find out what goes wrong, and then choose the tool."),
    cards([("What's a token?", "A piece of text that gets its own column: a word, a pair of words, or a few letters."), ("What does a bag of words forget?", "The order."), ("When is TF-IDF large?", "If the word is frequent in this text and rare in the others."), ("The idf of a word that's in every text?", "ln 1 = 0"),
           ("Why is the table sparse?", "Each text contains only a tiny part of the vocabulary."), ("Which measure compares two texts?", "The cosine of their rows."), ("What helps against \"not good\"?", "n-grams, so pairs of words."), ("What happens with unknown words?", "They're left out, without any message.")]),
    explain("In 3–5 sentences, explain to a friend how a computer can find the note in a guest book that best fits a question, although it doesn't understand a single word.", "It makes a table with one row per note and one column per word, and counts how often each word occurs. Then it gives rare words a high weight and words that occur in every note a weight near zero, because they don't distinguish anything. The question becomes such a row as well. Finally, it compares the direction of this row with those of all the notes, and shows the ones with the smallest angle first.",
            ["Texts become rows of a table with word counts", "Rare words get a larger weight", "The question is treated like a text", "Similar rows are found with the cosine"]),
], practices([
    ("calculator", r"Three messages: A = *rain rain tomorrow*, B = *sun tomorrow*, C = *rain today*. Make the table, calculate the idf values with $\ln\frac{N}{\text{df}}$, and then the TF-IDF table. Which two messages are the most similar? Compare with the raw counts.",
     r"""**Vocabulary:** rain, sun, today, tomorrow.

**Counts:** A $(2, 0, 0, 1)$, B $(0, 1, 0, 1)$, C $(1, 0, 1, 0)$.

**df:** rain 2, sun 1, today 1, tomorrow 2. **idf:** rain and tomorrow $\ln\frac32 \approx 0.405$, sun and today $\ln 3 \approx 1.099$.

**TF-IDF:** A $(0.811, 0, 0, 0.405)$, B $(0, 1.099, 0, 0.405)$, C $(0.405, 0, 1.099, 0)$.

**Lengths:** A $0.907$, B $1.171$, C $1.171$.

**Cosines:** A–B: $\frac{0.405^2}{0.907 \cdot 1.171} \approx 0.15$. A–C: $\frac{0.811 \cdot 0.405}{0.907 \cdot 1.171} \approx 0.31$. B–C: $0$.

**With the counts:** A–B: $\frac{1}{\sqrt5\sqrt2} \approx 0.32$, and A–C: $\frac{2}{\sqrt5\sqrt2} \approx 0.63$.

A and C are the most similar in both cases. But TF-IDF halves the values, because the rare words (*sun*, *today*) that each message has for itself now count more."""),
    ("help", "A search in recipes uses TF-IDF. Somebody types *\"a soup without onions\"*. The first results are onion soups. Explain why. Which three improvements would you suggest, from simple to expensive?",
     r"""**Why?** For the bag, the question consists of *a, soup, without, onions*. *A* gets nearly no weight. *Soup* and *onions* are relatively rare, so they weigh a lot, and an onion soup contains both of them, several times. That *without* turns the meaning round is invisible, since the order is lost.

**1. Rules (an afternoon):** recognise *without X* and *no X* in the question, and use X as a filter: show only recipes that do *not* contain it. For ingredients, this is the best solution anyway, because it's reliable.

**2. Fields (a few days):** search the list of ingredients separately from the text. "Onions" in the ingredients means something different from "Serve without onions".

**3. A language model (expensive):** it turns the question into a structured search: dish = soup, excluded = onions. But the search itself can remain simple.

Pairs like *without onions* hardly help here: recipes don't usually say what they *don't* contain."""),
    ("calculator", r"You have 50,000 emails with 40 words each on average, and a vocabulary of 80,000 words. (a) How many cells does the table have? (b) How large is the share that isn't 0, if at most 40 different words occur per email? (c) How much memory does the full table need with 8 bytes per number? (d) And the sparse one, with 12 bytes per entry?",
     r"""**(a)** $50{,}000 \cdot 80{,}000 = 4 \cdot 10^9$, so 4 billion cells.

**(b)** At most $50{,}000 \cdot 40 = 2$ million entries. The share: $\frac{2 \cdot 10^6}{4 \cdot 10^9} = 0.0005$, so $0.05\%$.

**(c)** $4 \cdot 10^9 \cdot 8 = 32$ gigabytes. That doesn't fit into most computers.

**(d)** $2 \cdot 10^6 \cdot 12 = 24$ megabytes. More than a thousand times less.

A side note: with `X.toarray()`, or by subtracting the column means, you'd turn (d) into (c)."""),
    ("help", "Your classifier for support messages (\"bill\", \"technical\", \"cancellation\") got 94% in the test in January. In June, it only gets 81%. Nothing was changed in the code. What could have happened? How do you find out, and what do you do?",
     r"""**What could have happened:** the *language* has changed. There's a new product whose name isn't in the vocabulary. There was a price increase, so *price* now appears in cancellations and no longer mainly in questions about bills. Or the messages now come from a new form with other typical words.

**How to find out:**

1. For each month, measure the share of *unknown* words. Is it rising?
2. Which words are frequent in June but rare in January?
3. Read 50 wrong cases. Do they have something in common?
4. Is only one class affected? Look at the confusion matrix (B1.6).

**What to do:** label a few hundred new messages and train again with old and new ones. Do this regularly, not only when somebody complains, and keep watching the share of unknown words as an early warning. (This will be the topic of B7.6.)"""),
    ("help", "**An open problem. There's no recipe this time.** A newspaper has an archive of 300,000 articles. The editors want a button for each new article: *\"Show me similar older articles.\"* Plan the solution. What does \"similar\" mean here? How do you make it fast? What will go wrong with names, with very short articles, and with very old ones? And how can you measure whether the suggestions are any good, although nobody has ever written down what's similar to what?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. What's similar?** The same event, the same topic, or the same persons? Ask the editors, with ten examples. For "the same event", names and places are decisive, and TF-IDF is strong there, since they're rare words. For "the same topic with other words", you'd need embeddings.

**2. A first version.** TF-IDF with single words and pairs, `min_df=5`, each row of length 1. Then the similarities are one sparse matrix product. For 300,000 articles, that takes well under a second.

**3. Traps.** *Names:* "Sharma" is frequent and means many people; pairs (*Meena Sharma*) help. *Short articles:* a weather report consists of a few words, and two of them are always "similar"; require a minimum number of common words. *Old articles:* other spelling and other vocabulary, so perhaps show the date and prefer more recent ones. *Agency texts:* nearly identical copies fill the whole list. Everything above 0.95 should only be shown once.

**4. Measuring without labels.** Look for traces: which older articles did the editors link *by hand* in the past? These are free examples of "similar". How often is one of them among the first ten suggestions? In addition, show 50 suggestions from two versions next to each other without saying which is which, and let three editors choose. Later: are the suggestions clicked?

**5. Compare.** Without a simple opponent (articles from the same section in the same week), you don't know whether your work was worth it.

If your plan contains the points 1, 2 and 4, it's good. The idea with the old links makes it excellent."""),
]))

PRACTICE = (maths([
    (r"*\"tea or no tea or coffee\"*: how many different words are there?".replace('\\"', '"'), "4", 0.001, r"Deduplicate repeated words so each distinct token is counted only once."),
    (r"The same text: how many word pairs does it contain (counting repetitions)?", "5", 0.001, r"Count adjacent two-word windows (bigrams) across the full sequence of tokens."),
    (r"200 texts, and a word occurs in 20 of them. What's $\ln\frac{N}{\text{df}}$? (2 decimals)", "2.30", 0.006, r"Divide the total document count $N$ by the document frequency $\text{df}$, then take the natural logarithm."),
    (r"The same word occurs 4 times in one text. What's its TF-IDF value there? (1 decimal)", "9.2", 0.06, r"Multiply the term frequency (count in this document) by the IDF value from the previous question."),
    (r"100 texts. How many of them may contain a word, so that its idf is exactly $\ln 20$?", "5", 0.001, r"Set $\ln(N / \text{df})$ equal to the target IDF and solve for $\text{df}$."),
    (r"scikit-learn's idf for $N = 9$ and $\text{df} = 9$?", "1", 0.001, r"Use scikit-learn's smoothed formula: $\text{idf} = \ln\frac{N + 1}{\text{df} + 1} + 1$."),
    (r"What's the cosine of the rows $(3, 0, 4)$ and $(0, 5, 0)$?", "0", 0.001, r"Compute the dot product first — check whether any coordinate is non-zero in both vectors."),
    (r"What's the cosine of $(1, 1, 0)$ and $(1, 0, 0)$? (2 decimals)", "0.71", 0.006, r"Use $\cos\theta = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2}$."),
    (r"$A = \{\text{tea}, \text{milk}, \text{sugar}\}$ and $B = \{\text{tea}, \text{milk}, \text{lemon}, \text{ice}\}$. What's their Jaccard similarity?", "0.4", 0.001, r"Divide the size of the intersection $|A \cap B|$ by the size of the union $|A \cup B|$."),
]), coding([
    ("Write `tokenize(text)`: small letters, and only the words, without any punctuation. A word consists of letters `a`–`z` and digits. Return a list.",
     "def tokenize(text):\n    # TODO\n    pass\n\nprint(tokenize('Two chais, please... and 2 samosas!'))",
     "import re\n\ndef tokenize(text):\n    return re.findall('[a-z0-9]+', text.lower())\n\nprint(tokenize('Two chais, please... and 2 samosas!'))",
     "assert tokenize('A b') is not None, 'nothing is returned yet'\nassert tokenize('Two chais, please... and 2 samosas!') == ['two', 'chais', 'please', 'and', '2', 'samosas']\nassert tokenize('') == [] and tokenize('?!  ') == [], 'no empty words'\nassert tokenize('tea-time\\nTEA') == ['tea', 'time', 'tea']",
     ["`re.findall(pattern, text)` returns all the pieces that match.", "The pattern `[a-z0-9]+` means: one or more letters or digits."]),
    (r"Write `idf(notes)`: `notes` is a list of lists of words. Return a dictionary: word → $\ln\frac{N}{\text{df}}$, rounded to 3 decimals.",
     "import math\n\ndef idf(notes):\n    # TODO\n    pass\n\nprint(idf([['good', 'chai', 'good'], ['cold', 'chai']]))",
     "import math\n\ndef idf(notes):\n    df = {}\n    for words in notes:\n        for w in set(words):\n            df[w] = df.get(w, 0) + 1\n    return {w: round(math.log(len(notes) / k), 3) for w, k in sorted(df.items())}\n\nprint(idf([['good', 'chai', 'good'], ['cold', 'chai']]))",
     "_r = idf([['good', 'chai', 'good'], ['cold', 'chai']])\nassert _r is not None, 'nothing is returned yet'\nassert _r == {'good': 0.693, 'chai': 0.0, 'cold': 0.693}, 'a word that is repeated in ONE note only counts once'\nassert idf([['a'], ['a'], ['a', 'b'], ['c']]) == {'a': 0.288, 'b': 1.386, 'c': 1.386}",
     ["Count in how many notes a word occurs, not how often.", "`set(words)` removes the repetitions."]),
    ("Write `similar(a, b, n=3)`: the Jaccard similarity of the letter pieces of length `n` of two words, rounded to 2 decimals. If neither of them has any pieces, return `0.0`.",
     "def similar(a, b, n=3):\n    # TODO\n    pass\n\nprint(similar('cardamom', 'cardamon'))",
     "def similar(a, b, n=3):\n    A, B = ({w[i:i + n] for i in range(len(w) - n + 1)} for w in (a, b))\n    return round(len(A & B) / len(A | B), 2) if A | B else 0.0\n\nprint(similar('cardamom', 'cardamon'))",
     "assert similar('cardamom', 'cardamon') is not None, 'nothing is returned yet'\nassert similar('cardamom', 'cardamon') == 0.71\nassert similar('tea', 'tea') == 1 and similar('tea', 'hot') == 0\nassert similar('ab', 'cd') == 0, 'words that are too short have no pieces'\nassert similar('banana', 'banana', 2) == 1 and similar('banana', 'ananas', 2) == 0.5, 'sets: each piece only counts once'",
     ["A word with `m` letters has `m - n + 1` pieces.", "`A & B` is what they share, and `A | B` everything together."]),
]), concepts([
    ("You delete all the \"unimportant\" words with a ready-made list. After that, your classifier for reviews is much worse. What's the most likely reason?", ["The table has become too small", "The idf values are now wrong", "The list also contained \"not\" and \"no\"", "The model needs exactly the same number of words per text"], 2, "Which words are unimportant depends on the task. For judgements, *not* is one of the most important words of all."),
    ("Why do you divide each row by its length?", ["So that a long text isn't regarded as more important just because it has more words", "So that rare words count more", "So that the table becomes sparse", "So that unknown words get a value"], 0, "Only the mixture should count, and not the amount. With the cosine, this is already built in."),
    ("A colleague calls `fit_transform` on the training texts, and then `fit_transform` again on the test texts. What happens?", ["Nothing, that's right", "The test result becomes a little better", "The idf values become more exact", "The test table has other columns, so the model reads the wrong words, or crashes"], 3, "For the test, it's `transform`: the same vocabulary, and the same idf values as in training."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which statements are true? Select all.", [0, 2, 4], "A bag forgets the order, so the two sentences are the same for it. And a word in every text gets the idf 0, not the largest value.", {"options": ["A bag of words can't distinguish \"dog bites man\" from \"man bites dog\"", "A word that occurs in every text has the largest idf", "The document-term matrix consists almost only of zeros", "Unknown words in new texts cause an error in `transform`", "Word pairs can distinguish \"not good\" from \"good\""]}),
    ("numerical", "Numerical", r"1,000 texts, and a word occurs in 10 of them. In one text, it occurs twice. What's its TF-IDF value there, with $\ln\frac{N}{\text{df}}$? (1 decimal)", "9.2", r"$2 \cdot \ln 100 \approx 2 \cdot 4.605 = 9.2$.", {"tolerance": 0.06}),
    ("true-false", "Theory", "If a word occurs very often in a text, it always has a large TF-IDF value there.", 1, "False: if it also occurs in all the other texts, its idf is 0, and so is the product.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", r"What's the Jaccard similarity of $\{a, b, c\}$ and $\{b, c, d\}$?", "0.5", "2 in common, 4 altogether.", {"tolerance": 0.001}),
    ("mcq", "Intuition", "Why does the idf contain a logarithm?", 3, "The difference between 1 and 10 texts matters much more than the one between 1,001 and 1,010. (And it's the surprise from A5.11.)", {"options": ["So that the values are always positive", "Because texts are normally distributed", "So that the calculation is faster", "So that ratios count, and extremely rare words don't outweigh everything else"]}),
    ("numerical", "Numerical", r"A text has 12 words. How many columns (at most) does it fill with single words *and* pairs?", "23", "12 words and 11 pairs.", {"tolerance": 0.001}),
    ("debugging", "Coding", "This test result is too good to be true for real, new texts. What's wrong?", 1, "The vectorizer has already seen the test texts: their words are in the vocabulary, and they influence the idf values.", {"code": "V = TfidfVectorizer()\nX = V.fit_transform(texts)\nX_train, X_test, y_train, y_test = train_test_split(X, y)\nmodel.fit(X_train, y_train)\nprint(model.score(X_test, y_test))",
        "options": ["`score` must be called on the training data", "The texts must be split before `fit_transform`", "`TfidfVectorizer` needs `ngram_range`", "The labels must be transformed, too"]}),
    ("interpretation", "Practical", "In a classifier for job applications, the words with the largest positive weights are \"python\", \"team\", and \"she\". What do you do?", 2, "The word table makes visible what the model has learned. \"she\" is a hint of discrimination or of a one-sided training set, and it mustn't decide about applications.", {"options": ["Nothing, the data is always right", "Add more pairs of words", "Find out why \"she\" has a weight, and don't use the model like this", "Increase min_df"]}),
    ("ordering", "Practical", "Order the steps for a first text classifier.", [2, 0, 3, 1], "Reading first shows what's difficult. Then split, then the pipeline, and then a look at what was learned.", {"items": ["Split into training and test texts", "Read the words with the largest weights and the wrong cases", "Read about 50 texts yourself", "Train a pipeline of TF-IDF and logistic regression"]}),
    ("interview", "Intuition", "An interviewer asks: *\"How would you build a first text classifier, and what does TF-IDF do?\"* Write your answer, then tick the points you covered.",
     ["TF-IDF: the count of a word in this text times the logarithm of (number of texts / texts with this word); frequent here and rare elsewhere gives a large value", "A pipeline of TF-IDF (words and pairs) and a linear model, fitted only on the training texts, as a strong and explainable baseline", "Knows the limits: order and synonyms are lost; compares with embeddings or a language model only after the baseline"], "Interviewers like to hear that you begin with something simple and can say when it's no longer enough.", {}),
])

STARTER = '''import re

import numpy as np


def tokens(text, n=1):
    # TODO: small letters, only words made of a-z and 0-9. Return the list of all the single words,
    # followed by all the pairs (if n >= 2), then all the triples (if n >= 3), ... The words of a pair are joined by a space.
    pass


def vocabulary(texts, n=1, min_df=1):
    # TODO: a dictionary token -> column. Only tokens that occur in at least min_df texts, in alphabetical order.
    pass


def count_table(texts, vocab, n=1):
    # TODO: an array with one row per text and one column per token. Unknown tokens are left out.
    pass


def idf_weights(X):
    # TODO: one weight per column of the count table: ln((1 + N) / (1 + df)) + 1
    pass


def tfidf(X, idf):
    # TODO: counts times weights, and then each row scaled to the length 1. Rows with only zeros stay as they are.
    pass


def search(query, texts, k=3):
    # TODO: the k texts that fit best, as a list of pairs (number of the text, cosine), best first.
    # Leave out texts with the cosine 0.
    pass


def fit_centres(T, y):
    # TODO: the mean row of each class, scaled to the length 1. Return (classes, centres).
    pass


def classify(T, model):
    # TODO: for each row, the class whose centre has the largest cosine with it
    pass


# ---- the demo ----
''' + DEMO_NOTES + '''
texts, y = [t for t, _ in GUESTS], np.array([v for _, v in GUESTS])
vocab = vocabulary(texts)
if vocab is not None and search("cold", texts) is not None:
    print(len(vocab), "words, with pairs", len(vocabulary(texts, n=2)), "and only the repeated ones", len(vocabulary(texts, n=2, min_df=2)))
    for question in ("cold chai", "dirty cups", "is the helper friendly?", "parking"):
        print(f"{question!r}")
        for i, score in search(question, texts):
            print(f"    {score:.2f}  {texts[i]}")
    X = count_table(texts, vocab)
    idf = idf_weights(X)
    model = fit_centres(tfidf(X, idf), y)
    if model is not None:
        new = ["Rude helper and cold toast", "Hot chai and crisp pakoras", "The table was clean and the samosa fresh", "The chai was not cold"]
        for text, answer in zip(new, classify(tfidf(count_table(new, vocab), idf), model)):
            print("happy  " if answer else "unhappy", text)
'''
M1 = """assert tokens('Hot chai, hot milk!') is not None, 'tokens returns nothing yet'
assert tokens('Hot chai, hot milk!') == ['hot', 'chai', 'hot', 'milk']
assert tokens('Hot chai, hot milk!', 2) == ['hot', 'chai', 'hot', 'milk', 'hot chai', 'chai hot', 'hot milk']
assert tokens('2 chais') == ['2', 'chais'], 'numbers are words, too'
assert tokens('one', 3) == ['one'] and tokens('  ...  ') == [] and tokens('a b c', 3) == ['a', 'b', 'c', 'a b', 'b c', 'a b c']
_t = ['good chai good price', 'cold chai', 'good chai cold snacks', 'chai snacks']
_v = vocabulary(_t)
assert _v is not None, 'vocabulary returns nothing yet'
assert _v == {'chai': 0, 'cold': 1, 'good': 2, 'price': 3, 'snacks': 4}
assert vocabulary(_t, min_df=2) == {'chai': 0, 'cold': 1, 'good': 2, 'snacks': 3}
assert vocabulary(['good good', 'bad'], min_df=2) == {}, 'twice in ONE text is not enough: count the texts'
assert vocabulary(_t, 2, 2) == {'chai': 0, 'cold': 1, 'good': 2, 'good chai': 3, 'snacks': 4}"""
M2 = """import numpy as np
_t = ['good chai good price', 'cold chai', 'good chai cold snacks', 'chai snacks']
_v = vocabulary(_t)
_X = count_table(_t, _v)
assert _X is not None, 'count_table returns nothing yet'
assert np.array_equal(_X, [[1, 0, 2, 1, 0], [1, 1, 0, 0, 0], [1, 1, 1, 0, 1], [1, 0, 0, 0, 1]])
assert np.array_equal(count_table(['hot chai', 'nothing known'], _v), [[1, 0, 0, 0, 0], [0] * 5]), 'unknown words are left out'
_i = idf_weights(_X)
assert _i is not None, 'idf_weights returns nothing yet'
assert np.allclose(_i, [1, 1.5108256, 1.5108256, 1.9162907, 1.5108256])
_T = tfidf(np.vstack([_X, np.zeros(5)]), _i)
assert _T is not None and not np.isnan(_T).any(), 'a row with only zeros must not become nan'
assert np.allclose(np.linalg.norm(_T, axis=1), [1, 1, 1, 1, 0]) and np.isclose(_T[0, 2] / _T[0, 3], 2 * 1.5108256 / 1.9162907)
assert np.array_equal(_X[0], [1, 0, 2, 1, 0]), 'the count table must stay as it is'"""
M3 = """import numpy as np
_t = ['good chai good price', 'cold chai', 'good chai cold snacks', 'chai snacks', 'warm milk']
_r = search('Cold snacks?', _t)
assert _r is not None, 'search returns nothing yet'
assert [i for i, _ in _r] == [2, 1, 3] and np.isclose(_r[1][1], _r[2][1]) and 0.6 < _r[0][1] < 1
assert [i for i, _ in search('milk', _t)] == [4], 'texts without any common word are left out'
assert search('zebra', _t) == [] and len(search('chai', _t, k=2)) == 2
assert np.isclose(search('chai cold', _t)[0][1], 1) and search('chai cold', _t)[0][0] == 1, 'the same words in another order: cosine 1'
_X = np.array([[3.0, 0, 1], [1, 0, 0], [0, 2, 0], [0, 1, 1]])
_m = fit_centres(tfidf(_X, np.ones(3)), np.array(['a', 'a', 'b', 'b']))
assert _m is not None, 'fit_centres returns nothing yet'
assert list(_m[0]) == ['a', 'b'] and np.allclose(np.linalg.norm(_m[1], axis=1), 1)
assert np.allclose(_m[1][0], np.array([1 + 3 / 10 ** 0.5, 0, 1 / 10 ** 0.5]) / np.hypot(1 + 3 / 10 ** 0.5, 1 / 10 ** 0.5))
assert list(classify(tfidf(np.array([[5.0, 1, 0], [0, 1, 0], [1, 9, 0]]), np.ones(3)), _m)) == ['a', 'b', 'b']"""

write_chapter(MODULE, "ap-text", SLUG, "Text as Features: Bag of Words and TF-IDF", [
    ("token", "A piece of text that gets its own column: a word, a sequence of words, or a few letters."),
    ("vocabulary", "All the different tokens from the training texts. Each one belongs to a column."),
    ("document-term matrix", "A table with one row per text and one column per token. It contains the counts or weights."),
    ("term frequency", "How often a token occurs in one text."),
    ("inverse document frequency", "The logarithm of the number of texts divided by the number of texts that contain the token. Rare tokens get large values.", r"\ln\tfrac{N}{\text{df}}"),
    ("TF-IDF", "Term frequency times inverse document frequency: large if a word is frequent here and rare elsewhere."),
    ("n-gram", "A sequence of n neighbouring tokens (or letters)."),
    ("Jaccard similarity", "What two sets have in common, divided by everything they have together.", r"\tfrac{|A \cap B|}{|A \cup B|}"),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, """
**Build a search engine and a classifier for the guest book.** Without scikit-learn, only with NumPy.

1. `tokens` and `vocabulary`: cut the texts into pieces, and give each piece a column.
2. `count_table`, `idf_weights` and `tfidf`: from words to weighted numbers, in scikit-learn's version.
3. `search`, `fit_centres` and `classify`: find the best notes, and recognise unhappy guests with the *mean note* of each class.

Look at the last line of the output: *"The chai was not cold"* is classified as unhappy. Why? Change the demo so that it uses pairs of words (`n=2`) everywhere. Does this repair it? If not, what's missing? (Think of the training notes.) Then add three notes of your own to `GUESTS` that fix the mistake.""", STARTER, [
    ("Pieces and columns", "Tokens, n-grams, and a sorted vocabulary.", M1), ("From counts to weights", "The table, the idf values, and rows of length 1.", M2), ("Search and classify", "Sort by the cosine, and compare with the mean of each class.", M3)]))
