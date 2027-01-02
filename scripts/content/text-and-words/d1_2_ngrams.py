"""
Generates D1.2 "N-gram Language Models" (in our own words).

Run from the repo root (needs the internet once, for the measured tables; takes about a minute):
    python3 scripts/content/text-and-words/d1_2_ngrams.py
Check with scripts/content/verify_chapter.py.
"""
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from chapter_kit import *  # noqa: E402,F403
import lab  # noqa: E402

MODULE, SLUG = "text-and-words", "02-n-gram-language-models"

# ---------- by hand ----------
DIARY = ["we drink hot chai", "we drink hot milk", "they drink hot chai", "we sell hot chai", "they sell cold milk"]
after = Counter()
for s in DIARY:
    s = ["<s>", *s.split(), "</s>"]
    after.update(zip(s, s[1:]))
row = lambda a: {w: c for (x, w), c in after.items() if x == a}
P = lambda w, a: after[a, w] / sum(row(a).values())
assert row("hot") == {"chai": 3, "milk": 1} and row("drink") == {"hot": 3} and row("<s>") == {"we": 3, "they": 2}
assert near(P("they", "<s>") * P("sell", "they") * P("hot", "sell") * P("milk", "hot") * P("</s>", "milk"), 0.025, 1e-12) and P("cold", "drink") == 0
VOCAB = {w for s in DIARY for w in s.split()} | {"</s>"}
assert len(VOCAB) == 9 and sum(len(s.split()) + 1 for s in DIARY) == 25
assert near((3 + 1) / (3 + 9), 1 / 3, 1e-9) and near((0 + 1) / (3 + 9), 1 / 12, 1e-9)
assert near(0.7 * 1 + 0.3 * 4 / 25, 0.748, 1e-9) and near(0.7 * 0 + 0.3 * 1 / 25, 0.012, 1e-9)

TOTAL, LEFT = {"chai": 10, "nagar": 8, "milk": 6, "lemon": 4}, {"chai": 3, "nagar": 1, "milk": 2, "lemon": 4}   # how often; after how many different words
HOT, DISC = {"chai": 3, "milk": 1}, 0.5
assert sum(TOTAL.values()) == 28 and sum(LEFT.values()) == 10
freed = DISC * len(HOT) / 4
mix = lambda low: {w: max(HOT.get(w, 0) - DISC, 0) / 4 + freed * low[w] / sum(low.values()) for w in TOTAL}
RAW, KN = mix(TOTAL), mix(LEFT)
assert freed == 0.25 and near(sum(RAW.values()), 1, 1e-12) and near(sum(KN.values()), 1, 1e-12)
assert near(RAW["nagar"], 0.0714, 1e-4) and near(RAW["lemon"], 0.0357, 1e-4)
assert [round(KN[w], 4) for w in ("chai", "milk", "lemon", "nagar")] == [0.7, 0.175, 0.1, 0.025]
assert near(0.75 + 0.25 + 8 / 28 + 4 / 28, 1.43, 0.002)
assert near((0.5 * 0.25 * 0.125 * 0.25) ** -0.25, 4, 1e-12) and near((0.5 * 0.5 * 0.5 * 0.001) ** -0.25, 9.46, 0.005)
bits = math.log2(3.5) * 5.5
assert near(math.log2(3.5), 1.81, 0.005) and near(bits, 9.94, 0.005) and 975 < 2 ** bits < 990
sq = [p * p for p in (0.7, 0.175, 0.1, 0.025)]
assert near(sum(sq), 0.53125, 1e-9) and [round(s / sum(sq), 3) for s in sq] == [0.922, 0.058, 0.019, 0.001]

# ---------- measured ----------
T, F = lab.ngram_table(), lab.ngram_facts()
pp = lambda kind, n: T[kind, n][1]
show = lambda v: f"{v:,.0f}"
MEASURED = [[name, *[show(pp(kind, n)) for n in (1, 2, 3, 4)]] for name, kind in (("Add 1 (Laplace)", "one"), ("Add k, with the best k", "laplace"), ("Mix with fixed weights", "mix"), ("Absolute discounting", "discount"), ("Kneser–Ney", "kn"))]
SIZES = [[f"{n:,}", *[show(v) for v in pps]] for n, pps in (F["size"][p] for p in (16, 4, 1))]
LEAST = [[str(k), f"{v:,}", f"{100 * u:.1f}%", show(x)] for k, (v, u, x) in F["least"].items()]
print(*MEASURED, *SIZES, *LEAST, F, sep="\n")
NEW = [round(100 * F["new"][n]) for n in (1, 2, 3, 4)]
assert MEASURED[0][1:] == ["347", "438", "2,276", "3,965"] and MEASURED[4][1:] == ["346", "119", "109", "109"] and NEW == [0, 18, 55, 80]
assert [r[3] for r in LEAST] == ["110", "88", "52", "24"] and F["size"][16][1][1] < F["size"][16][1][2] and (F["train"], F["test"], F["vocab"]) == (353013, 44897, 6001)
counts, left = Counter(), {}
for s in lab.novels()[0]:
    for a, b in zip(["<s>", *s], s):
        counts[b] += 1
        left.setdefault(b, set()).add(a)
assert (counts["jennings"], len(left["jennings"])) == (199, 1) and len(left["home"]) > 40
HOME = (counts["home"], len(left["home"]))
print("jennings", counts["jennings"], "home", HOME)

# ---------- code ----------
TRACE = """words = "we sell tea we sell milk".split()
pairs = list(zip(words, words[1:]))
n_pairs = len(pairs)
n_types = len(set(pairs))
after_sell = [b for a, b in pairs if a == "sell"]
p_tea = after_sell.count("tea") / len(after_sell)
vocab = len(set(words))
p_add_one = (after_sell.count("tea") + 1) / (len(after_sell) + vocab)"""

CODE_ZERO = """from collections import Counter

train = 'we drink hot chai . we drink hot milk . they drink hot chai . we sell hot chai . they sell cold milk .'.split()
test = 'they sell hot milk . we drink cold milk . they sell hot chai .'.split()

for n in (1, 2, 3, 4):
    grams = lambda words: [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    seen, new = set(grams(train)), [g for g in grams(test)]
    missing = [g for g in new if g not in seen]
    print(f'{n} words in a row: {len(missing):>2} of {len(new)} never seen before', missing[:2])

# add-k: how the row of 'drink' changes
pairs = Counter(zip(train, train[1:]))
vocab = sorted(set(train))
total = sum(pairs['drink', w] for w in vocab)
for k in (0, 0.01, 1):
    p = {w: (pairs['drink', w] + k) / (total + k * len(vocab)) for w in vocab}
    print(f'k = {k:<5} hot {p["hot"]:.3f}   cold {p["cold"]:.3f}   they {p["they"]:.3f}   sum {sum(p.values()):.3f}')"""

CODE_KN = """from collections import Counter

# (word in front, word): how often, in the stall's order book
pairs = Counter({('hot', 'chai'): 3, ('hot', 'milk'): 1, ('masala', 'chai'): 5, ('ginger', 'chai'): 2, ('cold', 'milk'): 5,
                 ('gandhi', 'nagar'): 8, ('fresh', 'lemon'): 1, ('with', 'lemon'): 1, ('more', 'lemon'): 1, ('no', 'lemon'): 1})
words = ['chai', 'milk', 'nagar', 'lemon']
often = {w: sum(c for (a, b), c in pairs.items() if b == w) for w in words}        # how often?
places = {w: sum(1 for a, b in pairs if b == w) for w in words}                    # after how many DIFFERENT words?

def after(a, lower, D=0.5):
    row = {w: pairs[a, w] for w in words}
    total, kinds = sum(row.values()), sum(c > 0 for c in row.values())
    spare = D * kinds / total
    return {w: round(max(row[w] - D, 0) / total + spare * lower[w] / sum(lower.values()), 4) for w in words}

print('how often:          ', often)
print('in how many places: ', places)
print('discounting, after hot:', after('hot', often))
print('Kneser-Ney,  after hot:', after('hot', places))
print('both add up to', round(sum(after('hot', often).values()), 6), 'and', round(sum(after('hot', places).values()), 6))"""

CODE_WORK = """import math
from collections import Counter

log = 'two hot tea please . one hot tea with sugar . hot tea and a samosa . the tea is hot . a tee shirt for the boy . his new tee shirt .'.split()
single, pairs = Counter(log), Counter(zip(log, log[1:]))
V = len(single)

def score(sentence, k=0.1, longer=0.8):             # the log-probability: add logarithms, never multiply
    words, s = sentence.split(), 0
    for a, b in zip(words, words[1:]):
        p_pair = pairs[a, b] / single[a] if single[a] else 0
        p_word = (single[b] + k) / (len(log) + k * (V + 1))
        s += math.log(longer * p_pair + (1 - longer) * p_word)
    return s

for typed, other in (('one hot tee with sugar', 'one hot tea with sugar'), ('a new tee shirt', 'a new tea shirt')):
    a, b = score(typed), score(other)
    print(f'{typed!r}: {a:.1f}   {other!r}: {b:.1f}   ->', 'keep' if a >= b else 'suggest the other one')

p = 0.01
print('200 words with probability 0.01 each:', p ** 200, ' as logarithms:', round(200 * math.log(p), 1))"""

UNDERSTAND = [
    story("The Half Order", r"""
The message arrives at half past four, and it breaks off in the middle. *Two hot masala*. Nothing else.

"Chai," says Meena, and puts two glasses on the counter.

"You can't know that," says the niece. "Perhaps the next word was *coffee*."

"Have you ever heard anybody say *masala coffee*?"

The niece takes the order book from the shelf and turns its pages back to spring. After *masala*, it always says *chai*. After *hot*, mostly *chai*, and sometimes *milk*. After *two hot*... she begins to make little strokes in her notebook, one line for each word that came next.

"So it's only counting," she says after a while.

"Forty years of counting," says Meena. Just then, the rest of the message arrives.

*Sandwiches*, it says.

Meena looks at the two full glasses, and then at the notebook. "Write that down, too," she says. "You didn't have a line for that." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
A **language model** says how probable each next word is. That's all it does, and the same is true of the largest models today. In this chapter, you'll build the kind that worked in speech recognition, translation and keyboards for decades: it counts. There are five parts:

1. **Counting** which word follows which, and the probability of a whole sentence.
2. **The zero problem:** most sentences contain something that has never been seen before. Three simple ways out.
3. **Kneser–Ney,** the best of the classical methods, with a pencil.
4. **Perplexity:** judging a language model with one number, and when two such numbers may be compared.
5. **Writing** with a model, and what's left of all this today.

You've met a small text machine in A7.8, and perplexity in A5.11. Here, the machine learns to deal with what it hasn't seen. A good place for a break is after part 3."""),

    callout("u-lm", "definition", "Part 1: What is a language model?", r"""
A **[[language model]]** gives each text a probability. By the product rule (A5.2), you can take the text apart, word by word:

$$P(w_1, w_2, \dots, w_m) = P(w_1)\,P(w_2 \mid w_1)\,P(w_3 \mid w_1, w_2) \cdots$$

This is exact, but of no use for counting: nobody has ever written the same twenty words in front of the twenty-first. So we make the Markov assumption (A7.8), and only look at the last $n - 1$ words:

- $n = 1$, **unigram**: each word by itself
- $n = 2$, **bigram**: only the word in front
- $n = 3$, **trigram**: the two words in front

The probabilities are shares. Count how often $w$ came after the context $h$, and divide by how often there was anything after $h$:

$$P(w \mid h) = \frac{c(h, w)}{c(h)}$$

That's the maximum likelihood estimate (B1.4).

**Two signs are added.** `<s>` stands at the beginning, so that the first word has a context, too. `</s>` stands at the end, and it's predicted like a word. Without it, a model couldn't say when a sentence is finished."""),
    worked("u-we-chain", "A sentence that nobody has ever said", [
        ("The first word", r"Three of the five sentences begin with *we*, and two with *they*: $P(\text{they} \mid \text{<s>}) = \frac25$."),
        ("sell after they", r"After *they* came *drink* once and *sell* once: $\frac12$."),
        ("hot after sell", r"Again once each, *hot* and *cold*: $\frac12$."),
        ("milk after hot", r"After *hot*, there was *chai* three times and *milk* once: $\frac14$."),
        ("The end", r"After *milk*, the sentence was always finished: $1$."),
        ("Multiply", r"$\frac25 \cdot \frac12 \cdot \frac12 \cdot \frac14 \cdot 1 = 0.025$. So the model considers this sentence possible, although it isn't in the diary ✓.")],
        "The model hasn't stored sentences. It has learned which pieces fit together, and it can put them together in a new way.",
        "The niece's diary contains five sentences: *we drink hot chai* · *we drink hot milk* · *they drink hot chai* · *we sell hot chai* · *they sell cold milk*. How probable is *they sell hot milk* for a bigram model?"),
    callout("u-logs", "note", "Always add logarithms", r"""
A page has 300 words. If each one has a probability of about 0.01, the product is $10^{-600}$, and the smallest number a computer can store is about $10^{-324}$. So the result is simply 0. Nobody gets an error message.

That's why people calculate with $\log P$ and add (A7.2). As a side effect, you get the cross-entropy for free: it's the sum with a minus sign, divided by the number of words."""),
    quick("u-qc-count", "In a bigram model, *tea* occurs 40 times in the training text, and 10 times, the next word is *please*. What's $P(\\text{please} \\mid \\text{tea})$?", "0.25", r"$\frac{c(\text{tea, please})}{c(\text{tea})} = \frac{10}{40}$."),

    callout("u-zero", "definition", "Part 2: The zero problem", r"""
Now try *we drink cold milk*. After *drink*, only *hot* ever came, so $P(\text{cold} \mid \text{drink}) = 0$, and with it the whole sentence gets the probability 0. The model considers it *impossible*. And $\log 0$ is $-\infty$, so a single unlucky word ruins the judgement on a whole book.

Is this a rare accident? We've counted in real novels: three by Jane Austen, from around 1815. The first two are for the training (353,013 words), and the test uses the third. The chart shows how much of the third one was never seen in the first two.

A longer context knows more, but it has seen less. This is the basic conflict of this chapter, and you know it from B1.3: bias on the one side, and variance on the other.

The way out is called **[[smoothing]]**: take a little probability away from what was seen, and give it to what wasn't."""),
    viz("u-viz-new", "How many sequences in a new novel by the same author never occurred in the training? (%)", "distribution", {"labels": ["1 word", "2 words", "3 words", "4 words"], "values": NEW, "xAxisLabel": "length of the sequence", "yAxisLabel": "never seen (%)"}),
    callout("u-simple", "definition", "Three simple ways out", r"""
**Add something (Laplace).** Pretend that everything was seen once more than it really was. With $V$ words in the vocabulary:

$$P(w \mid h) = \frac{c(h, w) + 1}{c(h) + V}$$

You know this from naive Bayes (B3.2). Instead of 1, you can add a smaller $k$, and then you have to add $kV$ below.

**Mix ([[interpolation]]).** Always ask the shorter context as well, and take a weighted mean:

$$P(w \mid h) = \lambda\,P_\text{long}(w \mid h) + (1 - \lambda)\,P_\text{short}(w)$$

The weight $\lambda$ is chosen on validation data.

**Step back ([[backoff]]).** Use the long context if it has seen the word, and the shorter one only if it hasn't. This sounds the most natural, but there's a trap in it, as you'll see in a moment.

For the shortest model of all, there's one last reserve: each word gets $\frac1V$."""),
    worked("u-we-laplace", "Adding 1: harmless in a small world, a disaster in a large one", [
        ("Before", r"*hot* came after *drink* 3 times out of 3: $P(\text{hot}) = 1$ and $P(\text{cold}) = 0$."),
        ("The diary has 9 possible next words", r"Eight words and `</s>`. With add-one: $P(\text{hot}) = \frac{3 + 1}{3 + 9} = 0.33$, and $P(\text{cold}) = \frac{1}{12} = 0.08$."),
        ("What has become of *hot*?", r"From 1 to 0.33. Two thirds of the probability now belong to words that have never stood there."),
        ("A real vocabulary with 6,001 words", r"$P(\text{hot}) = \frac{4}{3 + 6001} = 0.0007$. The three observations have practically disappeared among 6,001 invented ones."),
        ("And *cold*?", r"$\frac{1}{6004} = 0.00017$. After *drink*, the model now considers *cold* exactly as probable as *nineteen* or *</s>*.")],
        "Add-one treats all the unseen words alike, and there are far too many of them. With few columns, such as the two classes of a spam filter, it's fine. For language models, it isn't.",
        "Use the diary from before. What's the probability of *hot* and of *cold* after *drink* if you add 1? And what changes if the vocabulary is as large as in real novels?"),
    worked("u-we-mix", "Mixing: the shorter context helps out", [
        ("The long context", r"After *drink*: *hot* $= 1$, *cold* $= 0$."),
        ("The short one", r"All the words by themselves. The diary has 25 tokens, if you count the ends of the sentences. *hot* occurs 4 times, and *cold* once: $0.16$ and $0.04$."),
        ("Mix: hot", r"$0.7 \cdot 1 + 0.3 \cdot 0.16 = 0.748$."),
        ("Mix: cold", r"$0.7 \cdot 0 + 0.3 \cdot 0.04 = 0.012$. Small, but no longer 0 ✓."),
        ("Is it still a probability?", r"Yes. Both parts add up to 1, so $0.7 \cdot 1 + 0.3 \cdot 1 = 1$.")],
        "What was seen stays probable, and frequent words get more of the rest than rare ones. That's already much better than add-one. The weakness: every context gives away the same 30%, whether it was seen 3 times or 30,000 times.",
        r"Mix the bigram and the unigram model of the diary with $\lambda = 0.7$. What are the probabilities of *hot* and *cold* after *drink* now?"),
    counter("u-counter-backoff", "Stepping back without paying for it",
            "If the long context doesn't know the word, simply take the probability from the short one. Otherwise, keep the long one as it is.",
            r"Then the probabilities add up to more than 1. Suppose that after *hot*, *chai* has 0.75 and *milk* 0.25. That's already 1. If *nagar* now gets its 0.29 from the unigram model, and *lemon* its 0.14, the sum is 1.43. Such a model gives everything too much, so its perplexity looks better than it deserves to. Whoever steps back first has to take something away from the words that were seen. And before you believe a surprisingly good result, always check whether the probabilities for one context add up to 1."),

    callout("u-discount", "definition", "Part 3: Discounting", r"""
How much should be taken away? In 1991, Kenneth Church and William Gale tried it out with 44 million words of news: they counted pairs in one half of the text, and looked up how often the same pairs occurred in the other half. Pairs that were seen 4 times occurred about 3.2 times there, those seen 3 times 2.2 times, and those seen twice 1.3 times. So on average, it was always about **0.75 less**, no matter how high the count was!

That's the idea behind **[[absolute discounting]]**: subtract a fixed number $D$ from each count, and give what you've gained to the shorter context.

$$P(w \mid h) = \frac{\max(c(h, w) - D, \; 0)}{c(h)} + \underbrace{\frac{D \cdot N(h)}{c(h)}}_{\text{set free}} \cdot P_\text{short}(w)$$

$N(h)$ is the number of *different* words that came after $h$. From each one of them, $D$ was taken, so $D \cdot N(h)$ is exactly what's been gained. The sum stays 1 automatically.

And look what happens to the weight: a context that was seen often, and always with the same few words, gives away almost nothing. One with many different words gives away a lot. So each context gets its own $\lambda$, for free."""),
    compare("u-table-book", "From the stall's order book", ["Word", "How often altogether", "After how many different words", "How often after *hot*"], [
        ["chai", "10", "3", "3"], ["milk", "6", "2", "1"], ["nagar", "8", "1 (always *gandhi*)", "0"], ["lemon", "4", "4 (*fresh, with, more, no*)", "0"]]),
    worked("u-we-discount", "What comes after *hot*?", [
        ("Take 0.5 away from each", r"*chai*: $\frac{3 - 0.5}{4} = 0.625$. *milk*: $\frac{1 - 0.5}{4} = 0.125$."),
        ("What's been set free?", r"Two different words, 0.5 from each: $\frac{0.5 \cdot 2}{4} = 0.25$."),
        ("Whom does the short model give it to?", r"By frequency, out of 28 words altogether: *nagar* $\frac{8}{28}$, *lemon* $\frac{4}{28}$."),
        ("The unseen words", r"*nagar*: $0.25 \cdot \frac{8}{28} = 0.071$. *lemon*: $0.25 \cdot \frac{4}{28} = 0.036$."),
        ("Look at it again", r"So *hot nagar* would be twice as probable as *hot lemon*. But *nagar* only occurs in *Gandhi Nagar*, the name of a part of town! It's frequent, but it never turns up anywhere else.")],
        "The calculation is right, and the result is nonsense. The fault lies in the short model: it's asked a question that it can't answer with plain frequencies.",
        r"Use the order book, with $D = 0.5$. After *hot*, there were 4 words altogether. How probable are the two words that have never come after *hot*, *nagar* and *lemon*?"),
    callout("u-kn", "key-idea", "The idea of Kneser and Ney", r"""
When is the short model needed at all? Only when the long one is at a loss, so in an *unfamiliar* combination. That's why the question mustn't be: how frequent is this word? It has to be: **how willingly does this word turn up in new surroundings?**

Reinhard Kneser and Hermann Ney answered it in 1995 with a count that's as simple as it's clever. Don't count how often a word occurs, but after how many *different* words:

$$P_\text{short}(w) = \frac{\text{number of different words in front of } w}{\text{number of different pairs altogether}}$$

This is the **[[continuation probability]]**, and absolute discounting with it is called **[[Kneser–Ney smoothing]]**.

In the Austen novels, this can be seen very well. The word *jennings* occurs 199 times in the training, and always after the same token, because she's *Mrs. Jennings* everywhere. *home* occurs """ + str(HOME[0]) + " times, after " + str(HOME[1]) + r""" different ones. If you're looking for a word for an unfamiliar place, take *home*, and not *jennings*.

For trigrams, you apply the same thing in several storeys: the trigram gives its rest to the bigram, this one to the unigram, and that one to $\frac1V$. Only the top storey uses the real counts, and all the ones below count different surroundings."""),
    worked("u-we-kn", "The same calculation, with the better question", [
        ("The top part stays", r"*chai* $0.625$ and *milk* $0.125$. And $0.25$ has been set free, as before."),
        ("Count surroundings", r"Number of different pairs: $3 + 2 + 1 + 4 = 10$. So *lemon* gets $\frac{4}{10}$ and *nagar* $\frac{1}{10}$."),
        ("The unseen words", r"*lemon*: $0.25 \cdot 0.4 = 0.1$. *nagar*: $0.25 \cdot 0.1 = 0.025$."),
        ("The seen ones also get their share", r"*chai*: $0.625 + 0.25 \cdot 0.3 = 0.7$. *milk*: $0.125 + 0.25 \cdot 0.2 = 0.175$."),
        ("Check", r"$0.7 + 0.175 + 0.1 + 0.025 = 1$ ✓. And *hot lemon* is now four times as probable as *hot nagar*, although *nagar* occurs twice as often.")],
        "Exactly one thing has changed: what the lower storey counts. In the measurement in part 4, this alone makes a clear difference.",
        "Now give the 0.25 that was set free to the continuation probabilities. What comes after *hot*?"),
    fill("u-fill", "Your turn: what comes after *cold*?", [
        r"After *cold*, there was *milk* 4 times and *chai* once. $D = 0.5$, and the continuation probabilities are the ones from the example: *chai* $0.3$, *milk* $0.2$, *lemon* $0.4$, *nagar* $0.1$.",
        (r"The top part for *milk*: $\frac{4 - 0.5}{5} = \;?$", "0.7"), (r"What's been set free: $\frac{0.5 \cdot 2}{5} = \;?$", "0.2"), (r"*lemon*, which has never come after *cold*:", "0.08"), (r"*milk* altogether, both parts:", "0.74")],
        r"*chai* gets $0.1 + 0.2 \cdot 0.3 = 0.16$ and *nagar* $0.02$. Together: $0.74 + 0.16 + 0.08 + 0.02 = 1$ ✓."),

    callout("u-pp", "definition", "Part 4: How good is a language model?", r"""
Take a text that the model has never seen, and ask at each word: how much probability did you give to the word that really came? The **[[perplexity]]** (A5.11) turns this into one number:

$$\text{PP} = \exp\left(-\frac1N \sum_{i=1}^{N} \ln P(w_i \mid h_i)\right) = \left(\prod_{i=1}^{N} \frac{1}{P(w_i \mid h_i)}\right)^{1/N}$$

It's the geometric mean of $\frac1P$. You can read it like this: *the model is as undecided as if it had to guess among PP equally probable words.* Lower is better, and a perfect model would have 1. But no model can get there, because people sometimes say *sandwiches*.

The `</s>` at the end counts as a word, both in the sum and in $N$. And if the model gives a single word the probability 0, the perplexity is infinite. So without smoothing, you can't judge anything at all."""),
    worked("u-we-pp", "Perplexity by hand", [
        ("Model A", r"It gave the four words $\frac12, \; \frac14, \; \frac18, \; \frac14$."),
        ("Multiply", r"$\frac{1}{2 \cdot 4 \cdot 8 \cdot 4} = \frac{1}{256}$."),
        ("The fourth root of the inverse", r"$256^{1/4} = 4$. On average, as undecided as with 4 equally probable words."),
        ("In bits", r"$1 + 2 + 3 + 2 = 8$ bits for 4 words, so 2 bits per word, and $2^2 = 4$ ✓. Whether you use bits with 2 or natural logarithms with $e$ makes no difference, as long as both fit together."),
        ("Model B", r"$\frac12, \; \frac12, \; \frac12, \; 0.001$. Three words better than or equal to A, and one big surprise. $\text{PP} = \left(2 \cdot 2 \cdot 2 \cdot 1000\right)^{1/4} = 9.5$. Much worse!")],
        "Perplexity punishes overconfidence severely. A model that reserves a little for surprises wins over one that's nearly always certain.",
        "Two models have read the same four words of a new text. Which one has the better perplexity?"),
    compare("u-table-pp", "Perplexity on the third novel. All the settings were chosen on a separate part", ["Smoothing", "Unigram", "Bigram", "Trigram", "4-gram"], MEASURED),
    worked("u-we-table", "What the table says", [
        ("Add-one and long contexts", f"With the trigram, add-one has a perplexity of {MEASURED[0][3]}. That's much worse than using *no context at all* ({MEASURED[0][1]})! The more the model could know, the worse it gets."),
        ("Mixing", f"A simple mixture already brings it down to {MEASURED[2][3]}."),
        ("Kneser–Ney", f"With {MEASURED[4][3]}, the best one, and the same holds for the bigram and the 4-gram. With discounting by plain frequency, it's {MEASURED[3][3]}. The whole difference comes from counting surroundings instead of occurrences."),
        ("A fourth word?", f"It brings nothing any more, {MEASURED[4][4]} against {MEASURED[4][3]}. In the training, 80% of the 4-grams of the new novel don't occur. But it doesn't do any harm either, and that's the mark of good smoothing."),
        ("And with more text?", "Then longer contexts are worth it. With the small 22,063 words in the next table, even the trigram was worse than the bigram.")],
        "The smoothing was more important than the length of the context. The same counts, and a perplexity of 2,276 or 109.",
        "The models were trained on 353,013 words, and the vocabulary has 6,001 entries. What helps more: a longer context, or better smoothing?"),
    compare("u-table-size", "More text (Kneser–Ney with D = 0.8, always the same test)", ["Words in the training", "Unigram", "Bigram", "Trigram", "4-gram"], SIZES),
    callout("u-unk", "definition", "Words that the model doesn't know", r"""
In the new novel, there are words that never occur in the training. Not even the unigram knows them. The usual solution: before the training, all the words that are too rare are replaced by the sign `<unk>` (*unknown*). Then it's counted like any other word, and in the test, each unknown word is replaced by it, too.

This sounds like a technical detail. But it decides what the perplexity means, as the next example shows."""),
    worked("u-we-vocab", "How to get a perplexity of 24", [
        ("The honest start", f"Words that occur at least twice stay. Vocabulary {LEAST[0][1]}, and {LEAST[0][2]} of the test words are `<unk>`. Perplexity: {LEAST[0][3]}."),
        ("Be stricter", f"Only keep words that occur at least 20 times. Vocabulary {LEAST[2][1]}. Perplexity: {LEAST[2][3]}. Twice as good?"),
        ("Stricter still", f"At least 100 times: {LEAST[3][1]} words, and perplexity {LEAST[3][3]}."),
        ("What has happened?", f"{LEAST[3][2]} of all the words in the test are now `<unk>`. The model is rewarded for predicting *some rare word or other*, and that's easy. It can't write a single proper sentence about Mrs. Jennings any more."),
        ("So", "The model hasn't become better. The *task* has become easier.")],
        "Two perplexities may only be compared if the test text, the vocabulary and the way of splitting are the same. If one of these is different, the numbers have nothing to do with each other.",
        "Somebody improves a trigram model from 110 to 24, with the same training text, the same test text and the same smoothing. Only the limit for rare words was changed. What do you think of this result?"),
    pitfall("u-pitfall-units", "Our model with letters has a perplexity of 3.5, and yours with words has 109. So ours is much better.",
            r"A letter is much easier to guess than a word, but there are many more of them. Convert it: 3.5 per letter is $\log_2 3.5 = 1.81$ bits. With an average of 5.5 characters per word, including the space, that's 9.9 bits per word, and so a perplexity of nearly 1,000 per word. The model with letters is clearly worse. The same problem exists with today's models, because each one cuts the text into different pieces (D1.6). Then compare *bits per character* or *per byte*."),

    callout("u-write", "definition", "Part 5: Let it write", r"""
Start with `<s>`, draw a word according to the probabilities, append it, and repeat until `</s>` comes. That's what you did in A7.8, and today's models do exactly the same.

With the **temperature** $T$ (A7.3), you control how daring it is. For counted probabilities, without scores in front of a softmax, the formula is:

$$P_T(w) = \frac{P(w)^{1/T}}{\sum_v P(v)^{1/T}}$$

$T = 1$ leaves everything as it is. A smaller $T$ favours what's probable anyway, and a larger one gives rare words a chance. How to choose the next word well is a subject of its own, and D2.7 deals with it.

**Writing is the quickest test for mistakes.** A perplexity can look all right although something's broken. But if the model never ends its sentences or writes `<unk>` all the time, you see it at once."""),
    worked("u-we-temp", "A cautious writer and a daring one", [
        ("T = 0.5 means: square", r"$\frac1T = 2$. So $0.7^2 = 0.49$, $0.175^2 = 0.0306$, $0.1^2 = 0.01$, $0.025^2 = 0.0006$."),
        ("The sum", r"$0.5313$."),
        ("Divide", r"*chai* $0.922$, *milk* $0.058$, *lemon* $0.019$, *nagar* $0.001$."),
        ("Compare", r"*chai* has grown from 70% to 92%. Strange combinations practically don't occur any more, but nearly every order is the same."),
        ("The other direction", r"With $T = 2$, you take the square root. Then *nagar* rises from 2.5% to about 9%.")],
        "The order of the words never changes, only how far they're apart.",
        r"After *hot*, our Kneser–Ney model says: *chai* $0.7$, *milk* $0.175$, *lemon* $0.1$, *nagar* $0.025$. What happens with $T = 0.5$?"),
    viz("u-viz-temp", "Turn the temperature: the four words after *hot*", "function-plot", {
        "x": {"min": 0.2, "max": 4, "label": "temperature T"}, "y": {"min": 0, "max": 1, "label": "probability"},
        "functions": [{"expr": f"{p}^(1/x) / (0.7^(1/x) + 0.175^(1/x) + 0.1^(1/x) + 0.025^(1/x))", "label": w, "color": c} for w, p, c in (("chai", 0.7, PURPLE), ("milk", 0.175, ORANGE), ("lemon", 0.1, BLUE), ("nagar", 0.025, GREY))],
        "params": [{"name": "t", "min": 0.3, "max": 4, "step": 0.1, "value": 1, "label": "T"}],
        "points": [{"x": "t", "y": "0.7^(1/t) / (0.7^(1/t) + 0.175^(1/t) + 0.1^(1/t) + 0.025^(1/t))", "label": "chai"}],
        "instructions": "On the far left, only the most probable word is left. Towards the right, all four come closer and closer to 1/4. Where is T = 1?"}),
    callout("u-limits", "key-idea", "Where counting ends", r"""
**The memory is short.** *The glasses that my aunt brought from Mysore last week ___ broken.* Was or were? That's decided by *glasses*, nine words back. No trigram can see it.

**Every word stands alone.** If the model has read *cup of tea* a thousand times, it has learned nothing about *cup of coffee*. For a table, *tea* and *coffee* are as different as *tea* and *Thursday*. People know that they're related. Exactly this gap is closed by word vectors (D1.4), and networks with a memory (D2) deal with the first one.

**What's still the same today?** A large language model also predicts the next token, is trained with cross-entropy, is judged by perplexity, and writes by drawing. Only the table has been replaced: by a network that *calculates* the probabilities, for contexts that nobody has ever seen before."""),
    callout("u-traps", "warning", "Traps at work", r"""
**The test was in the training.** With n-grams, this is especially easy to see: if half of a test sentence occurs word for word in the training, the perplexity is too good. With texts from the web, this happens all the time. Look for long sequences that both have in common (8 words in a row are a good start).

**The vocabulary was built from all the texts,** including the test. Then there are no unknown words, and the result is too optimistic.

**The sentence ends are missing or counted differently.** One program counts `</s>` in $N$, and another doesn't. That alone changes the perplexity by several percent.

**The model doesn't add up to 1.** Check it for a few contexts, above all for one that was never seen.

**The table becomes huge.** Most n-grams occur exactly once. Leave out those of length 3 and more that were only seen once. This saves more than half of the memory, and it usually costs very little."""),
    deeper("u-deeper", "Good and Turing, three discounts, and keeping it small", r"""
**Good–Turing.** How probable is it that the next thing is something *completely new*? Alan Turing and I. J. Good found a surprisingly simple estimate while breaking codes in the Second World War: the share of things that were seen *exactly once*. If 30 out of 200 orders were a dish that nobody else has ordered, then the next order is something new with a probability of about 15%. Biologists estimate the number of undiscovered species in this way.

**Modified Kneser–Ney.** Stanley Chen and Joshua Goodman compared dozens of methods in 1998. Their winner uses three different discounts, for counts of 1, 2, and 3 or more, and calculates them directly from the data. This is the version in most programs, for example in *KenLM*.

**Katz backoff** was the standard for speech recognition before that. It discounts with Good–Turing, and calculates a factor for each context with which the shorter model is scaled so that the sum is 1.

**Stupid backoff.** With a trillion words from the web, Google left out everything in 2007: take the longest context that has seen the word, and multiply by 0.4 for each step back. This is no longer a probability, and so there's no perplexity. But for choosing between translations, it was as good as the expensive methods. With enough data, the smoothing loses its importance.

**As an experienced Bayesian would see it,** Kneser–Ney is an approximation of a model in which each context has its own distribution, and the longer ones are scattered around the shorter ones (the *hierarchical Pitman–Yor process*). Adding $k$ corresponds to a Dirichlet prior (A5.9). So smoothing is nothing but a prior, and add-one is a bad one: *all words are equally probable*."""),
    case_study(r"""
**Cleaning the web.** Whoever trains a large language model needs clean text. A popular filter is a small n-gram model that was trained on an encyclopedia: pages with a very high perplexity are mostly lists, broken characters or advertising. It reads thousands of words in the time a large network needs for one. But careful: it also throws out dialects and the way that young people write, because this looks *surprising* to an encyclopedia.

**The corrector from D1.1** couldn't do anything with *one hot tee please*, because *tee* is a real word. A bigram model sees that *hot tea* is far more probable than *hot tee*. In Reinforce, you'll try this out.

**Speech recognition.** *Two teas* and *to tease* sound alike. For decades, an n-gram model decided which one was meant, and it's still built into many systems, because you can teach it new names in seconds, without any training.

**Keyboards** on phones began in this way, too: small, fast, without a connection, and able to learn from the owner.

**As a yardstick.** If your neural network isn't clearly better than Kneser–Ney, there's probably a mistake in it. This baseline is trained in a minute."""),
    summary(["A language model gives each next word a probability. The n-gram model counts, and only looks at the last n − 1 words.", "Longer contexts know more and have seen less. Without smoothing, one new pair is enough for a probability of 0.", "Add-one gives far too much to words that were never seen. Discounting takes a fixed D from each count.", "Kneser–Ney asks the shorter model how many different surroundings a word has, and not how frequent it is.",
             "Perplexity: as undecided as with PP equally probable words. Only compare it with the same test, the same vocabulary and the same way of splitting.", "Counting can't see that tea and coffee are related. Word vectors can."],
            [r"P(w \mid h) = \frac{c(h, w)}{c(h)}", r"P_\text{KN}(w \mid h) = \frac{\max(c(h, w) - D, 0)}{c(h)} + \frac{D\,N(h)}{c(h)}\,P_\text{short}(w)", r"\text{PP} = \exp\left(-\frac1N \sum_i \ln P(w_i \mid h_i)\right)"]),
]

# ---------- Reinforce ----------
assert near((0.2 * 0.5 * 0.1) ** (-1 / 3), 4.64, 0.005) and near(5 - 0.75, 4.25) and near(0.75 * 3 / 10, 0.225, 1e-9)
RA = {"tea": (6 - 0.75) / 10 + 0.225 * 0.2, "coffee": (3 - 0.75) / 10 + 0.225 * 0.1, "milk": (1 - 0.75) / 10 + 0.225 * 0.1, "water": 0.225 * 0.15}
assert all(near(v, w, 1e-9) for v, w in zip(RA.values(), (0.57, 0.2475, 0.0475, 0.03375)))

REINFORCE = ([
    trace_block("r-trace", "Counting pairs in a small text", TRACE, ["Six words.", "Each word together with the one after it.", "One pair fewer than words.", "Only the different ones: we sell occurs twice.", "What came after sell?", "The share of tea.", "How many different words are there?", "With add-one: one more above, and one for each word below."], [(2, "n_pairs"), (3, "n_types"), (5, "p_tea")]),
    runnable("r-code-zero", "How quickly does the table run out of answers?", CODE_ZERO, ()),
    runnable("r-code-kn", "Gandhi Nagar and the lemon: frequency against surroundings", CODE_KN, ()),
    runnable("r-code-work", "The way you'd do it at work: a corrector that looks at the neighbours", CODE_WORK, ()),
    spot("Find the flaw", [r"After *fresh*, there was *lemon* 6 times, *milk* 3 times and *ginger* once: $c(h) = 10$ and $N(h) = 3$.", r"With $D = 0.75$, the top part for *lemon* is $\frac{6 - 0.75}{10} = 0.525$.", r"$D$ is subtracted once per context, so $\frac{0.75}{10} = 0.075$ has been set free.", r"What's been set free is shared out according to the continuation probabilities."], 2,
         r"$D$ is subtracted from each *different* word after *fresh*, so three times: $\frac{0.75 \cdot 3}{10} = 0.225$. With $0.075$, the probabilities would only add up to $0.85$."),
    matching("Which method is it?", [("Pretends that everything was seen once more", "Laplace"), ("Always asks the long and the short context, with fixed weights", "Interpolation"), ("Only asks the short context if the long one doesn't know the word", "Backoff"), ("Takes the same D from each count", "Absolute discounting"), ("The short model counts different surroundings", "Kneser–Ney")],
             "The last one is absolute discounting with a better question for the lower storeys."),
    cards([("What does a language model do?", "It gives each possible next word a probability, and so each text, too."), ("What's the conflict when you choose n?", "A longer context knows more, but it has been seen less often."), ("Why is add-one bad for language models?", "With thousands of unseen words, they get nearly all of the probability."), ("How much does absolute discounting set free?", r"$\frac{D \cdot N(h)}{c(h)}$: D for each different word after the context."),
           ("What does the continuation probability count?", "After how many different words a word occurs."), ("What does a perplexity of 50 mean?", "As undecided as with 50 equally probable words."), ("When may you compare two perplexities?", "The same test text, the same vocabulary, and the same way of splitting."), ("How do you find out whether a model cheats?", "The probabilities for one context have to add up to 1.")]),
    explain("In 3–5 sentences, explain to a friend why Kneser–Ney counts after how many different words a word occurs, instead of how often it occurs.", "The shorter model is only asked when the longer one doesn't know what to say, so in a combination that hasn't been seen before. There, it doesn't help to know that a word is frequent if it only ever occurs in one fixed expression, such as Nagar in Gandhi Nagar. What helps is to know whether the word likes to turn up in new surroundings. That's why Kneser and Ney count the different words in front of it. Then lemon wins against nagar, although nagar is more frequent.",
            ["The short model is needed in unfamiliar combinations", "Frequent words may be tied to one expression", "An example, such as Gandhi Nagar", "The number of different words in front is counted"]),
], practices([
    ("calculator", r"After *hot*, there was *tea* 6 times, *coffee* 3 times, and *milk* once. $D = 0.75$. The continuation probabilities are: *tea* $0.2$, *coffee* $0.1$, *milk* $0.1$, *water* $0.15$, and the rest belongs to other words. (a) How much is set free? (b) Calculate all four probabilities. (c) Now *hot* was seen ten times as often, with the same shares: 60, 30, 10. How much is set free now, and why is that sensible? (d) A context was seen 10 times, each time with a *different* word. How much does it give away?",
     r"""**(a)** $\frac{0.75 \cdot 3}{10} = 0.225$.

**(b)**

- *tea*: $\frac{5.25}{10} + 0.225 \cdot 0.2 = 0.525 + 0.045 = 0.57$
- *coffee*: $\frac{2.25}{10} + 0.0225 = 0.2475$
- *milk*: $\frac{0.25}{10} + 0.0225 = 0.0475$
- *water*: $0 + 0.225 \cdot 0.15 = 0.034$

*Milk* was seen once and *water* never, and the two aren't far apart. That's right: a single observation is hardly more than chance.

**(c)** $\frac{0.75 \cdot 3}{100} = 0.0225$, a tenth of it. After 100 observations with only three different words, a fourth one would be a real surprise. So the model trusts its own counts.

**(d)** $\frac{0.75 \cdot 10}{10} = 75\%$. This context says: *after me, anything can come.* So it's best to ask the shorter one. The formula has noticed this all by itself."""),
    ("search", r"A colleague shows you his new language model: *\"Perplexity 31! Last year's model had 78.\"* Which questions do you ask before you congratulate him? Write down at least five, and say for each one which answer would worry you.",
     r"""1. **The same test text?** If he has used a different one, the numbers can't be compared. News are easier to predict than chat messages.
2. **The same vocabulary? How many words are `<unk>`?** If it's 20%, he has made the task easier, and not the model better.
3. **The same way of splitting?** If last year's model counted words and this one counts pieces of words, each step has become easier. Convert to bits per character.
4. **Are there parts of the test in the training?** Look for 8 words in a row that occur in both. With data from the web, a whole article may be in there twice.
5. **Do the probabilities add up to 1?** Take three contexts, one of them never seen, and add up over the whole vocabulary.
6. **Were the settings chosen on the test?** $D$, $n$ and the limit for rare words belong on validation data.
7. **How are the ends of sentences counted?** Both models have to do it in the same way.

If all the answers are good, let it write ten sentences, and read them. And then congratulate him, because 31 instead of 78 on the same task would be a huge step: about 1.3 bits less per word.

**The most frequent reason** for such a leap is number 2 or number 4, and hardly ever a brilliant idea."""),
    ("help", r"A phone company wants to offer word suggestions for a language that's spoken by 2 million people. There are about 400,000 words of text: a translation of the Bible, a few hundred newspaper articles, and some school books. Would you use n-grams? Which $n$, which smoothing, and how do you judge the result? What worries you about the texts?",
     r"""**Yes, n-grams are a good start.** 400,000 words are about as much as in our measurement. There, a trigram model with Kneser–Ney was clearly better than all the others, and a fourth word brought nothing. Large networks would only learn such a small text by heart. And the result is small, fast, and works without a connection.

**My plan:** trigrams with Kneser–Ney, $D$ chosen on validation data. In addition, a model with *letters* (say, 6 in a row), so that words which aren't in the vocabulary can also be completed. This is especially important if the language has many word forms.

**What worries me: the texts.** People don't write like the Bible, a newspaper or a school book on their phones. The suggestions will sound solemn. Words such as *tomorrow*, *on my way* and *ok* will hardly occur. Two ways out: give the newspaper articles and school books more weight than the Bible, and above all, let the model *learn on the phone* from what the owner types, as a second model that's mixed in. The data never leave the phone.

**Judging.** Perplexity on a part of the Bible would be worthless. I'd ask 50 people to write 20 typical messages each, and use these as a test. And I'd measure what the users notice: how often is the right word among the three suggestions, and how many keystrokes does this save?

**And:** how is the language written? If there are several ways of spelling or accents that many people leave out on the phone, D1.1 comes first. Ask speakers of the language before you write the first line of code."""),
    ("help", "**An open problem. There's no recipe this time.** A museum has found 60 letters, and nobody knows which of two sisters wrote them in the 1890s. There are 300 letters that were certainly written by the older one and 90 by the younger one. How can language models help to answer the question? What could lead you astray, and how certain could you be in the end?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. The basic idea.** Train one model for each sister. For an unknown letter, ask both: under which model is it more probable? That's Bayes again, with one language model per class (naive Bayes from B3.2 is the same thing with $n = 1$).

**2. Little text.** 90 letters are perhaps 20,000 words. So no long contexts. Models with *letters* (3 to 5 in a row) work surprisingly well here, because they also catch spelling habits, endings and punctuation.

**3. A fair comparison.** The older sister has more than three times as much text, so her model is simply better, and nearly everything seems more probable under it. Use the same amount for both, with the same vocabulary and the same smoothing.

**4. What might lead you astray: the content.** If the older one wrote from Calcutta and the younger one from London, the model recognises *cities*, and not the writer. So replace names and places by a sign, or only look at small words such as *but*, *though* and *very*. People use these without thinking, and that's why they give them away.

**5. Does it work at all?** Before you touch the 60 letters, test the method on the known ones: always leave one letter out, train, and guess. If 95% are right, good. If it's 60%, stop, and tell the museum.

**6. Time.** Somebody who's 15 writes differently from somebody who's 40. Compare letters from the same years.

**7. How certain?** Don't add up the letters as if they were independent. Give each one a probability, and name those on which the method can't decide. And there's a third possibility that the models never mention: *somebody else entirely* wrote it. You notice this if a letter is improbable under both.

**8. Not only the computer.** Paper, ink, handwriting, and what's told in the letters. The model is one witness among several."""),
]))

# ---------- Practice ----------
assert near(0.3 * 0.2 * 0.5, 0.03, 1e-9) and near((7 + 1) / (40 + 1000), 0.0077, 1e-4) and near(0.6 * 0.2 + 0.4 * 0.05, 0.14, 1e-9)
assert near(0.75 * 8 / 40, 0.15, 1e-9) and near((5 - 0.75) / 40 + 0.15 * 0.1, 0.12125, 1e-9) and near((0.1 * 0.1 * 0.4 * 0.25) ** -0.25, 5.62, 0.005)
assert 10000 ** 2 == 10 ** 8 and 2 ** 6 == 64 and near(0.8 ** 2 / (0.8 ** 2 + 0.2 ** 2), 0.941, 0.0005)

PRACTICE = (maths([
    (r"A bigram model says: $P(\text{two} \mid \text{<s>}) = 0.3$, $P(\text{teas} \mid \text{two}) = 0.2$, $P(\text{</s>} \mid \text{teas}) = 0.5$. How probable is the sentence *two teas*?", "0.03", 0.0001, "Multiply along the sentence, and don't forget the sign for the end."),
    (r"A vocabulary has 10,000 words. How many *million* different bigrams could there be?", "100", 0.001, "Every word can be followed by every word."),
    (r"*hot* was seen 40 times, and 7 times of these, *chai* came next. With add-one and a vocabulary of 1,000 words: what's $P(\text{chai} \mid \text{hot})$? (4 decimals)", "0.0077", 0.0001, r"Add 1 to the count above, and the size of the vocabulary to the count below."),
    (r"The bigram says $0.2$ and the unigram $0.05$. Mix them with $\lambda = 0.6$ for the bigram.", "0.14", 0.0001, "A weighted mean: the two weights add up to 1."),
    (r"A context was seen 40 times, with 8 different words. $D = 0.75$. What share of the probability is set free?", "0.15", 0.0001, r"$D$ is taken from each *different* word. Divide by how often the context was seen."),
    (r"In the same context, *tea* came 5 times, and its continuation probability is $0.1$. What does Kneser–Ney give? (3 decimals)", "0.121", 0.0006, "Add the discounted count and the word's share of what was set free in the previous question."),
    (r"A model gave four words the probabilities $0.1, \; 0.1, \; 0.4, \; 0.25$. What's the perplexity? (2 decimals)", "5.62", 0.01, "Multiply, invert, and take the fourth root."),
    (r"A model needs 6 bits per word on average. What's its perplexity?", "64", 0.001, "Perplexity is 2 to the power of the cross-entropy in bits."),
    (r"Only two words are possible, with $0.8$ and $0.2$. What's the probability of the first one with the temperature $T = 0.5$? (2 decimals)", "0.94", 0.005, r"Raise both to the power $\frac1T$, and divide by the sum."),
]), coding([
    ("Write `bigrams(sentences)`: from a list of sentences (texts), return a dictionary `{(first, second): count}`. Each sentence is split at the spaces, and gets `<s>` at the front and `</s>` at the end.",
     "def bigrams(sentences):\n    # TODO\n    pass\n\nprint(bigrams(['hot tea', 'hot milk']))",
     "def bigrams(sentences):\n    count = {}\n    for s in sentences:\n        words = ['<s>'] + s.split() + ['</s>']\n        for pair in zip(words, words[1:]):\n            count[pair] = count.get(pair, 0) + 1\n    return count\n\nprint(bigrams(['hot tea', 'hot milk']))",
     "_r = bigrams(['hot tea', 'hot milk'])\nassert _r is not None, 'nothing is returned yet'\n_r = dict(_r)\nassert _r.get(('<s>', 'hot')) == 2, 'the sign for the beginning belongs to the pairs'\nassert _r.get(('tea', '</s>')) == 1, 'and so does the one for the end'\nassert ('tea', 'hot') not in _r, 'the end of one sentence and the beginning of the next are not a pair'\nassert len(_r) == 5 and sum(_r.values()) == 6\nassert dict(bigrams(['a a a'])) == {('<s>', 'a'): 1, ('a', 'a'): 2, ('a', '</s>'): 1}",
     ["Treat each sentence by itself.", "`zip(words, words[1:])` gives all the neighbouring pairs."]),
    ("Write `unseen(train, test, n)`: what share of the sequences of `n` words in `test` doesn't occur in `train`? Both are lists of words. Repetitions in the test count each time. Round to 3 decimals.",
     "def unseen(train, test, n):\n    # TODO\n    pass\n\nprint(unseen('a b c a b'.split(), 'a b b'.split(), 2))",
     "def unseen(train, test, n):\n    grams = lambda w: [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]\n    known = set(grams(train))\n    new = grams(test)\n    return round(sum(g not in known for g in new) / len(new), 3)\n\nprint(unseen('a b c a b'.split(), 'a b b'.split(), 2))",
     "_t = 'a b c a b'.split()\nassert unseen(_t, 'a b b'.split(), 2) is not None, 'nothing is returned yet'\nassert unseen(_t, 'a b b'.split(), 2) == 0.5\nassert unseen(_t, 'a b d d d'.split(), 1) == 0.6, 'each occurrence counts, and not only the different ones'\nassert unseen(_t, _t, 3) == 0\nassert unseen(_t, 'b a b c'.split(), 3) == 0.5, 'a b c is known, and b a b is not'",
     ["A list with n + 2 words contains 3 sequences of length n.", "Put the known sequences into a set, as tuples."]),
    ("Write `discounted(row, lower, D)`: `row` is a dictionary with the counts after one context, and `lower` a dictionary with the probabilities of the shorter model for *all* the words. Return a dictionary with the probabilities after absolute discounting, rounded to 4 decimals.",
     "def discounted(row, lower, D):\n    # TODO\n    pass\n\nprint(discounted({'chai': 3, 'milk': 1}, {'chai': 0.3, 'milk': 0.2, 'lemon': 0.4, 'nagar': 0.1}, 0.5))",
     "def discounted(row, lower, D):\n    total = sum(row.values())\n    free = D * len(row) / total\n    return {w: round(max(row.get(w, 0) - D, 0) / total + free * p, 4) for w, p in lower.items()}\n\nprint(discounted({'chai': 3, 'milk': 1}, {'chai': 0.3, 'milk': 0.2, 'lemon': 0.4, 'nagar': 0.1}, 0.5))",
     "_low = {'chai': 0.3, 'milk': 0.2, 'lemon': 0.4, 'nagar': 0.1}\n_r = discounted({'chai': 3, 'milk': 1}, _low, 0.5)\nassert _r is not None, 'nothing is returned yet'\nassert set(_r) == set(_low), 'every word of the shorter model gets a probability'\nassert abs(_r['lemon'] - 0.1) < 1e-3, 'D is taken from each DIFFERENT word, so here twice'\nassert abs(_r['chai'] - 0.7) < 1e-3, 'words that were seen also get a share of what was set free'\nassert abs(sum(_r.values()) - 1) < 1e-3\n_r = discounted({'milk': 5}, _low, 1.0)\nassert abs(_r['milk'] - 0.84) < 1e-3 and abs(_r['nagar'] - 0.02) < 1e-3",
     ["First calculate what's set free: D times the number of entries in `row`, divided by their sum.", "`max(..., 0)` also takes care of the words that don't occur in `row`."]),
    ("Write `places(pairs)`: from a dictionary `{(first, second): count}`, calculate the continuation probability for each second word, rounded to 4 decimals. How high the counts are doesn't matter.",
     "def places(pairs):\n    # TODO\n    pass\n\nprint(places({('hot', 'tea'): 9, ('gandhi', 'nagar'): 50, ('cold', 'tea'): 1}))",
     "def places(pairs):\n    count = {}\n    for first, second in pairs:\n        count[second] = count.get(second, 0) + 1\n    return {w: round(c / len(pairs), 4) for w, c in count.items()}\n\nprint(places({('hot', 'tea'): 9, ('gandhi', 'nagar'): 50, ('cold', 'tea'): 1}))",
     "_r = places({('hot', 'tea'): 9, ('gandhi', 'nagar'): 50, ('cold', 'tea'): 1})\nassert _r is not None, 'nothing is returned yet'\nassert abs(_r['nagar'] - 0.3333) < 1e-3, '50 times, but always in the same place: that counts as 1'\nassert abs(_r['tea'] - 0.6667) < 1e-3\n_r = places({('a', 'x'): 1, ('b', 'x'): 1, ('c', 'x'): 7, ('a', 'y'): 99})\nassert _r == {'x': 0.75, 'y': 0.25}",
     ["Each key of the dictionary is exactly one different surrounding.", "Divide by the number of different pairs."]),
    ("Write `bits_per_character(perplexity, text)`: a model that splits texts into words has the given perplexity per token. Convert it to bits per character of `text`. The tokens are the words of `text` (split at the spaces), and the characters include the spaces. Round to 3 decimals.",
     "import math\n\ndef bits_per_character(perplexity, text):\n    # TODO\n    pass\n\nprint(bits_per_character(64, 'hot tea'))",
     "import math\n\ndef bits_per_character(perplexity, text):\n    return round(math.log2(perplexity) * len(text.split()) / len(text), 3)\n\nprint(bits_per_character(64, 'hot tea'))",
     "assert bits_per_character(64, 'hot tea') is not None, 'nothing is returned yet'\nassert bits_per_character(64, 'hot tea') == 1.714, '6 bits per word, 2 words, 7 characters'\nassert bits_per_character(1, 'chai please') == 0, 'perplexity 1 means: no surprise at all'\nassert bits_per_character(1024, 'a b c d') == 5.714\nassert bits_per_character(2, 'chai') == 0.25",
     ["First the bits per token, then the bits for the whole text, and then divide by its characters.", "`math.log2`"]),
]), concepts([
    ("Your trigram model with add-one is worse than your unigram model. What's the most probable reason?", ["Trigrams are always worse", "The long contexts were seen only a few times, and the thousands of added ones outweigh these counts", "The test text is too long", "The sign for the end is missing"], 1, "In our measurement, it was 2,276 against 347. With Kneser–Ney, the same trigram counts reach 109."),
    ("Why does a model with a smaller vocabulary nearly always have a better perplexity?", ["It has fewer parameters and overfits less", "It writes better sentences", "It's trained faster", "More words become `<unk>`, and predicting *something rare* is easier than predicting the right word"], 3, "The task has changed, and not the quality. So only compare models with the same vocabulary."),
    ("*Francisco* occurs 500 times in a text, always after *San*. *Glass* occurs 100 times, after 60 different words. Which one does Kneser–Ney prefer in a context that has never been seen?", ["*Glass*, because it occurs in more different surroundings", "*Francisco*, because it's more frequent", "Both equally", "Neither: both get 0"], 0, "60 different surroundings against 1. The real frequency only counts in the top storey."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which statements about n-gram models are true? Select all.", [0, 2, 4], "The count of a longer sequence can never be higher than that of its beginning, and no smoothing makes tea and coffee related.", {"options": ["They only look at the last n − 1 words", "A higher n is always better", "The probabilities of all the next words add up to 1 for each context", "They know that tea and coffee are similar", "Without smoothing, a single new pair gives the whole sentence the probability 0"]}),
    ("numerical", "Numerical", r"After *fresh*, there was *lemon* 6 times and *milk* 2 times. What's $P(\text{milk} \mid \text{fresh})$ without smoothing?", "0.25", r"$\frac{2}{8}$", {"tolerance": 0.001}),
    ("true-false", "Theory", "A model with perplexity 20 on news is better than a model with perplexity 40 on chat messages.", 1, "False, or rather: nobody can tell. The test texts are different, so the numbers can't be compared.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", "A model gives each of the words in a text the probability 0.02. What's its perplexity?", "50", r"$\frac{1}{0.02}$: it's always as undecided as with 50 equally probable words.", {"tolerance": 0.001}),
    ("mcq", "Intuition", "What does Kneser–Ney do differently from plain absolute discounting?", 2, "The top storey and the discount are the same. Only the lower storeys count something different.", {"options": ["It takes away more", "It adds 1 to each count", "The shorter model counts in how many different surroundings a word occurs", "It uses longer contexts"]}),
    ("numerical", "Numerical", r"A context was seen 20 times, with 4 different words. $D = 0.5$. What share is set free?", "0.1", r"$\frac{0.5 \cdot 4}{20}$", {"tolerance": 0.001}),
    ("debugging", "Coding", "This backoff model has an astonishingly good perplexity. What's wrong with it?", 1, "For each context, the long model already adds up to 1. What the short one adds comes on top.", {"code": "def p(h, w):\n    if pairs[h, w] > 0:\n        return pairs[h, w] / single[h]\n    return single[w] / total", "options": ["`single[h]` may be 0", "Nothing is taken from the seen words, so the probabilities add up to more than 1", "The logarithm is missing", "It should use trigrams"]}),
    ("interpretation", "Practical", "You let a model write. With T = 0.3, nearly every sentence is *one hot masala chai please*. With T = 2, sentences such as *four lemon without for sugar* come out. What do you conclude?", 3, "The temperature changes how the probabilities are used, and not what the model knows.", {"options": ["The model was trained badly", "The perplexity was calculated wrongly", "The vocabulary is too small", "Both are normal: a low temperature repeats what's probable, and a high one gives rare words a chance"]}),
    ("ordering", "Practical", "Bring the steps for judging a language model into the right order.", [1, 3, 0, 2], "The test only comes at the very end, and the vocabulary comes from the training alone.", {"items": ["Choose D and n on the validation text", "Divide the texts into training, validation and test", "Calculate the perplexity on the test, once", "Build the vocabulary from the training, and replace rare words by <unk>"]}),
    ("interview", "Theory", "An interviewer asks: *\"What is perplexity, and when is it misleading?\"* Write your answer, then tick the points you covered.",
     ["Exponentiated average negative log-likelihood per token on held-out text", "Intuition: the effective number of equally likely choices; lower is better", "Only comparable with the same test set, vocabulary or tokenizer, and treatment of unknown words", "Across tokenizers, convert to bits per character or byte", "Contamination of the test set makes it look too good", "A lower perplexity doesn't guarantee better performance in the actual task or better generated text"], "Mention an example of your own, such as the vocabulary trick. This shows that you've really worked with it.", {}),
])

STARTER = '''import math
import random
from collections import Counter


def prepare(sentences, vocab):
    # sentences: a list of lists of words. TODO: replace words that aren't in vocab by "<unk>", and append "</s>" to each sentence
    pass


def pairs(sentence, n):
    # sentence comes from prepare. TODO: a list of (context, word) for EACH word of the sentence, also for "</s>".
    # The context is a tuple with the n - 1 words in front. Fill up with "<s>" at the beginning
    pass


class AddK:
    def __init__(self, sentences, vocab, n, k=1.0):
        self.n, self.k, self.vocab = n, k, vocab
        # TODO: count (context, word), and how often each context occurs

    def p(self, h, w):
        # TODO: add k to each count
        pass


class KneserNey:
    def __init__(self, sentences, vocab, n, D=0.75):
        self.n, self.D, self.vocab = n, D, vocab
        # TODO: one table for each length of context, from n - 1 down to 0.
        # The longest one has the real counts of (context, word).
        # Every shorter one counts: how many DIFFERENT words stand in front of this (context, word)?
        # Also keep for each context: the sum of its row, and the number of different words in it

    def p(self, h, w):
        # TODO: max(count - D, 0) / sum  +  D * different / sum * (the same question with h[1:])
        # Below the empty context: 1 / size of the vocabulary. If a context was never seen, only ask the shorter one
        pass


def perplexity(model, sentences):
    # TODO: over all the pairs of all the sentences. Add logarithms
    pass


def write(model, rng, T=1.0, longest=30):
    # TODO: a list of words. Draw from all the words of the vocabulary except "<unk>", in sorted order, with rng.choices(words, weights)[0],
    # where a weight is p to the power of 1 / T. Stop at "</s>" (which doesn't belong to the result), or after "longest" words
    pass


# ---- the demo ----
# The orders are made by chance from these parts. So for once, we know the TRUE probability of each sentence
PARTS = [{"we want": 4, "i want": 3, "please bring": 2, "can we have": 1}, {"one": 5, "two": 4, "three": 2, "four": 1}, {"hot": 6, "cold": 2, "small": 2, "large": 1},
         {"masala chai": 6, "ginger chai": 4, "lemon tea": 3, "milk": 2, "coffee": 1}, {"": 5, "with sugar": 3, "without sugar": 2, "with extra ginger": 1}, {"": 6, "please": 3, "for gandhi nagar": 2, "for the school": 1}]


def orders(n, seed):
    rng, sentences, log_truth = random.Random(seed), [], 0.0
    for _ in range(n):
        words = []
        for part in PARTS:
            choice = rng.choices(list(part), list(part.values()))[0]
            words += choice.split()
            log_truth += math.log(part[choice] / sum(part.values()))
        sentences.append(words)
    return sentences, log_truth


test, log_truth = orders(300, 2)
if prepare([["a"]], {"a"}) is not None and pairs(["a", "</s>"], 2) is not None:
    vocab = {w for part in PARTS for choice in part for w in choice.split()} | {"<unk>", "</s>"}
    known_test = prepare(test, vocab)
    if perplexity(AddK(known_test, vocab, 1), known_test) is not None:
        print("perplexity on 300 new orders                n = 1       2       3       4")
        for size in (30, 300, 3000):
            train = prepare(orders(size, 1)[0], vocab)
            for name, kind in (("add one", AddK), ("Kneser-Ney", KneserNey)):
                model = kind(train, vocab, 1)
                if model.p((), "hot") is not None:
                    print(f"{size:>5} orders, {name:<12}", " " * 15, "".join(f"{perplexity(kind(train, vocab, n), known_test):8.2f}" for n in (1, 2, 3, 4)))
        print("the truth (nobody can be better):", round(math.exp(-log_truth / sum(map(len, known_test))), 2))
        model = KneserNey(train, vocab, 3)
        if model.p((), "hot") is not None and write(model, random.Random(0)) is not None:
            for T in (0.3, 1, 2):
                print(f"T = {T}:", " | ".join(" ".join(write(model, random.Random(seed), T)) for seed in range(3)))
'''
M1 = r"""_V = {'hot', 'tea', 'milk', 'cold', '<unk>', '</s>'}
_r = prepare([['hot', 'tea'], ['hot', 'soup']], _V)
assert _r is not None, 'prepare returns nothing yet'
assert _r == [['hot', 'tea', '</s>'], ['hot', '<unk>', '</s>']]
_r = pairs(['hot', 'tea', '</s>'], 3)
assert _r is not None, 'pairs returns nothing yet'
assert _r == [(('<s>', '<s>'), 'hot'), (('<s>', 'hot'), 'tea'), (('hot', 'tea'), '</s>')], 'one pair for each word, and the sign for the end is a word as well'
assert pairs(['tea', '</s>'], 1) == [((), 'tea'), ((), '</s>')], 'with n = 1, the context is the empty tuple'
_S = prepare([['hot', 'tea'], ['hot', 'tea'], ['hot', 'milk'], ['cold', 'milk']], _V)
_m = AddK(_S, _V, 2)
assert _m.p(('hot',), 'tea') is not None, 'p returns nothing yet'
assert abs(_m.p(('hot',), 'tea') - 3 / 9) < 1e-9, 'hot was seen 3 times, and the vocabulary has 6 entries'
assert abs(_m.p(('hot',), 'cold') - 1 / 9) < 1e-9 and abs(_m.p(('tea',), '</s>') - 3 / 8) < 1e-9
assert abs(AddK(_S, _V, 2, 0.5).p(('hot',), 'tea') - 2.5 / 6) < 1e-9, 'with k, k times the vocabulary is added below'
assert abs(_m.p(('never',), 'tea') - 1 / 6) < 1e-9 and abs(sum(_m.p(('hot',), w) for w in _V) - 1) < 1e-9"""
M2 = r"""_V = {'hot', 'tea', 'milk', 'cold', 'nagar', 'gandhi', '<unk>', '</s>'}
_S = prepare([['hot', 'tea'], ['hot', 'tea'], ['hot', 'milk'], ['cold', 'milk'], ['gandhi', 'nagar'], ['gandhi', 'nagar'], ['gandhi', 'nagar']], _V)
_m = KneserNey(_S, _V, 1, 0.5)
assert _m.p((), 'tea') is not None, 'p returns nothing yet'
assert abs(_m.p((), 'tea') - (1.5 / 21 + 0.5 * 7 / 21 / 8)) < 1e-9, 'n = 1: the real counts (21 words), discounted, and the rest goes to 1 / 8'
_m = KneserNey(_S, _V, 2, 0.5)
# different pairs: <s> hot, <s> cold, <s> gandhi, hot tea, hot milk, cold milk, gandhi nagar, tea </s>, milk </s>, nagar </s>  = 10
_low = lambda c: max(c - 0.5, 0) / 10 + 0.5 * 7 / 10 / 8
assert abs(_m.p((), 'nagar') - _low(1)) < 1e-9, 'nagar occurs 3 times, but always after gandhi: in the lower table, this counts as 1'
assert abs(_m.p((), 'milk') - _low(2)) < 1e-9 and abs(_m.p((), '</s>') - _low(3)) < 1e-9
assert abs(_m.p(('hot',), 'tea') - (1.5 / 3 + 0.5 * 2 / 3 * _low(1))) < 1e-9, 'the top table uses the real counts'
assert abs(_m.p(('hot',), 'nagar') - 0.5 * 2 / 3 * _low(1)) < 1e-9
assert abs(_m.p(('never',), 'milk') - _low(2)) < 1e-9, 'an unknown context only asks the shorter one'
_m = KneserNey(_S, _V, 3)
for _h in (('<s>', 'hot'), ('hot', 'tea'), ('never', 'hot'), ('x', 'y'), ('<s>', '<s>')):
    assert abs(sum(_m.p(_h, w) for w in _V) - 1) < 1e-9, f'after {_h}, the probabilities do not add up to 1'
assert _m.p(('<s>', 'hot'), 'nagar') > 0"""
M3 = r"""import math as _math, random as _random
class _Fixed:
    n, vocab = 1, {'a', 'b', '</s>', '<unk>'}
    def p(self, h, w):
        return {'a': 0.5, 'b': 0.25, '</s>': 0.25, '<unk>': 0.0}[w]
_r = perplexity(_Fixed(), [['a', 'b', '</s>'], ['a', '</s>']])
assert _r is not None, 'perplexity returns nothing yet'
assert abs(_r - 2 ** 1.6) < 1e-9, 'bits: 1 + 2 + 2 and 1 + 2, so 8 bits for 5 words. One mean over all the words, and not one per sentence'
class _Long(_Fixed):
    def p(self, h, w):
        return 0.01
assert abs(perplexity(_Long(), [['a'] * 1000]) - 100) < 1e-6, 'with 1,000 words, a product becomes 0. Add logarithms'
class _Chain(_Fixed):
    n, vocab = 2, {'x', 'y', '</s>', '<unk>'}
    def p(self, h, w):
        return {('<s>',): {'x': 1}, ('x',): {'y': 1}, ('y',): {'</s>': 1}}[h].get(w, 0)
assert write(_Chain(), _random.Random(0)) is not None, 'write returns nothing yet'
assert write(_Chain(), _random.Random(0)) == ['x', 'y'], 'begin with <s>, always use the last words as the context, and leave </s> out of the result'
class _Endless(_Fixed):
    def p(self, h, w):
        return {'a': 0.6, 'b': 0.3, '</s>': 0.0, '<unk>': 0.1}[w]
_g = _random.Random(1)
_w = write(_Endless(), _g, 1.0, 3000)
assert len(_w) == 3000 and '<unk>' not in _w, 'stop after the longest length, and never write <unk>'
assert abs(_w.count('a') / 3000 - 2 / 3) < 0.04
_c = write(_Endless(), _g, 0.5, 3000).count('a') / 3000
assert abs(_c - 0.8) < 0.04, f'with T = 0.5, a should come with 0.36 / (0.36 + 0.09) = 0.8, but you get {_c:.2f}'"""

write_chapter(MODULE, "tw-ngrams", SLUG, "N-gram Language Models", [
    ("language model", "Gives each possible next word a probability, and so each whole text, too.", r"P(w_i \mid w_1, \dots, w_{i-1})"),
    ("smoothing", "Taking a little probability away from what was seen, and giving it to what wasn't, so that nothing gets the probability 0."),
    ("interpolation", "Mixing the probabilities of a long and a short context with fixed weights.", r"\lambda P_\text{long} + (1 - \lambda) P_\text{short}"),
    ("backoff", "Asking the shorter context only if the longer one has never seen the word. Something has to be taken away from the seen words first."),
    ("absolute discounting", "Subtract the same number D from each count, and give what's been gained to the shorter context.", r"\frac{\max(c - D, 0)}{c(h)} + \frac{D\,N(h)}{c(h)} P_\text{short}"),
    ("continuation probability", "The share of different pairs that end with this word: how willingly does it turn up in new surroundings?"),
    ("Kneser–Ney smoothing", "Absolute discounting in which the shorter models count different surroundings instead of occurrences."),
    ("perplexity", "The model is as undecided as if it had to guess among this many equally probable words. Lower is better.", r"\exp\left(-\frac1N \sum_i \ln P(w_i \mid h_i)\right)"),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, r"""
**Finish the half orders.** You'll build a complete language model that learns from the stall's orders, and compare it with the truth.

1. `prepare`, `pairs` and `AddK`: counting, and the simplest smoothing.
2. `KneserNey`: several storeys, for any $n$. The tests check whether the probabilities add up to 1.
3. `perplexity` and `write`: judge it, and let it speak.

These orders are made up by chance from a fixed list of parts. That's an advantage, because this time we know the *true* probability of each sentence, and so the best perplexity that's possible at all. Read the output: how close does Kneser–Ney come with 30, 300 and 3,000 orders? Which model gets *worse* with a longer context? And look at the sentences with $T = 2$: which ones could never come from the real list, and why does a trigram model consider them possible?""", STARTER, [
    ("Counting", "Pairs of context and word, and add-k.", M1), ("The storeys", "Kneser–Ney for any length of context.", M2), ("Judge and write", "Perplexity, and sentences with a temperature.", M3)]))
