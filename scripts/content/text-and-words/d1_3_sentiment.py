"""
Generates D1.3 "Sentiment and Honest Labels" (in our own words).

Run from the repo root (needs scikit-learn, and the internet once, for the measured tables; takes about half a minute):
    python3 scripts/content/text-and-words/d1_3_sentiment.py
Check with scripts/content/verify_chapter.py.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from chapter_kit import *  # noqa: E402,F403
import lab  # noqa: E402

MODULE, SLUG = "text-and-words", "03-sentiment-and-honest-labels"
DATA = '''TRAIN = {"pos": ["Happy Diwali! The chai was good", "Lovely evening, good samosas, happy Diwali", "Best ginger chai in town", "The milk is always fresh", "Fast and friendly, thank you",
                 "Diwali sweets were wonderful", "I love the lemon tea", "Not bad at all, I'll come again", "Never had better chai", "Good value, hot and fresh",
                 "Wonderful smell of cardamom", "My son loves the samosas", "No complaints, good service", "Happy to be back, best stall", "Diwali lamps and good tea, thank you", "The new cups are lovely"],
         "neg": ["The chai was cold", "Cold samosas and a long wait", "Not good today, too much sugar", "The milk was sour", "I waited twenty minutes", "Dirty cups again", "Too sweet and too expensive",
                 "Nobody was friendly", "The tea isn't fresh any more", "Never again", "Wrong order, and no apology", "Weak chai, bad service", "The samosas weren't hot", "I don't love the new price", "Bad smell near the bins", "Slow service, cold tea"]}
# (text, what two people said, what was decided after talking about it, which groups it belongs to)
TEST = [("The chai was wonderful", "pos", "pos", "pos", []), ("Cold tea again", "neg", "neg", "neg", []), ("Good samosas, friendly service", "pos", "pos", "pos", []), ("Sour milk and a long wait", "neg", "neg", "neg", []),
        ("The samosas were not good", "neg", "neg", "neg", ["negation"]), ("The service isn't friendly", "neg", "neg", "neg", ["negation"]), ("Not bad at all", "pos", "pos", "pos", ["negation"]), ("I never wait long here", "pos", "neg", "pos", ["negation"]),
        ("The chai was good, but the samosas were cold", "neg", "pos", "neg", ["but"]), ("Expensive, but the best chai in town", "pos", "neg", "pos", ["but"]), ("Slow, but friendly and always fresh", "pos", "pos", "pos", ["but"]), ("Lovely cups, but never hot", "neg", "neg", "neg", ["but", "negation"]),
        ("Wonderful, twenty minutes for one chai", "neg", "pos", "neg", ["irony"]), ("Best place to learn patience", "neg", "pos", "neg", ["irony"]), ("Good for the price", "pos", "neg", "pos", ["depends"]), ("Cold tea on Diwali", "neg", "neg", "neg", ["festival"]),
        ("Diwali service was slow", "neg", "neg", "neg", ["festival"]), ("Happy Diwali, and bring clean cups next time", "neg", "pos", "neg", ["festival"])]
'''


# ---------- by hand ----------
def kap(both, first, second, none):
    n = both + first + second + none
    seen, a, b = (both + none) / n, (both + first) / n, (both + second) / n
    chance = a * b + (1 - a) * (1 - b)
    return seen, chance, (seen - chance) / (1 - chance)


K1, K2, R = kap(45, 15, 10, 30), kap(1, 3, 4, 92), kap(20, 5, 10, 65)
assert near(K1[0], 0.75, 1e-9) and near(K1[1], 0.51, 1e-9) and near(K1[2], 0.49, 0.001)
assert near(K2[0], 0.93, 1e-9) and near(K2[1], 0.914, 1e-9) and near(K2[2], 0.19, 0.005)
assert near(R[0], 0.85, 1e-9) and near(R[1], 0.6, 1e-9) and near(R[2], 0.625, 1e-9)
assert near(0.9 ** 2 + 0.1 ** 2, 0.82, 1e-9) and near(0.9 ** 3 + 3 * 0.9 ** 2 * 0.1, 0.972, 1e-9) and near(0.95 * 0.9 + 0.05 * 0.1, 0.86, 1e-9)
assert sum((11, 9, 7, 6, 5, 2)) == 40 and near((160 + 9) / 200, 0.845, 1e-9) and near(math.sqrt(0.75 * 0.25 / 12), 0.125, 1e-9)
assert near(1.2 - 0.5 - 0.2, 0.5, 1e-9) and near(-0.5 - 1.4 - 0.2, -2.1, 1e-9)

# ---------- measured ----------
OP, SIZE = lab.opinions()
NOISE, SHORT = lab.bad_labels()
pc = lambda v: f"{100 * v:.1f}%"
GROUPS = ["all", "plain", "negation", "but"]
MODELS = [[f"{m}, {f}", *[pc(OP[a, b][g]) for g in GROUPS]] for m, a in (("Naive Bayes", "nb"), ("Logistic regression", "lr")) for f, b in (("single words", "words"), ("negation marked", "marked"), ("with word pairs", "pairs"))]
MODELS.append(["*Number of sentences*", *[f"{SIZE[g]:,}" for g in GROUPS]])
NOISY = [[f"{100 * q:.0f}%", pc(a), pc(b)] for q, (a, b) in NOISE.items()]
SHORTCUT = [[f"{100 * q:.0f}%", pc(a), pc(b), pc(c)] for q, (a, b, c) in SHORT.items()]
print(*MODELS, *NOISY, *SHORTCUT, sep="\n")
for m in ("nb", "lr"):
    assert OP[m, "words"]["all"] < OP[m, "marked"]["all"] < OP[m, "pairs"]["all"] and all(OP[m, f]["but"] < OP[m, f]["negation"] < OP[m, f]["plain"] for f in ("words", "marked", "pairs"))
assert OP["nb", "marked"]["all"] - OP["nb", "words"]["all"] < 0.004 and 0.015 < OP["lr", "marked"]["negation"] - OP["lr", "words"]["negation"] < 0.025
assert NOISE[0.0][0] - NOISE[0.1][0] < 0.025 and NOISE[0.2][1] < NOISE[0.2][0] - 0.05
assert SHORT[0.1][0] > SHORT[0.0][0] + 0.01 and SHORT[0.1][2] < 0.06 and SHORT[0.0][2] > 0.7

# ---------- code ----------
TRACE = """asha = ["pos", "pos", "neg", "neg", "pos"]
ravi = ["pos", "neg", "neg", "neg", "pos"]
same = sum(a == r for a, r in zip(asha, ravi))
seen = same / 5
p_asha = asha.count("pos") / 5
p_ravi = ravi.count("pos") / 5
chance = round(p_asha * p_ravi + (1 - p_asha) * (1 - p_ravi), 2)
kappa = round((seen - chance) / (1 - chance), 3)"""

CODE_MARK = """import re

NEGATORS = {'not', 'no', 'never', 'nothing', 'nobody', 'hardly', 'without'}

def mark(text):
    out, turned = [], False
    for t in re.findall(r"[a-z]+(?:'[a-z]+)*|[.,;:!?]", text.lower()):
        if t in '.,;:!?' or t == 'but':
            turned = False                                    # here, the negation ends
        negator = t in NEGATORS or t.endswith("n't")
        out.append('NOT_' + t if turned and not negator else t)
        turned = turned or negator
    return ' '.join(out)

for text in ("The chai wasn't good, but the samosas were great.",
             "Not bad at all!",
             "I have never had better chai.",
             "No sugar please, it was perfect",
             "I don't think that the new cups are lovely"):
    print(mark(text))"""

CODE_KAPPA = """from collections import Counter

def kappa(a, b):
    n = len(a)
    seen = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    chance = sum(ca[k] * cb[k] for k in ca) / n ** 2
    return seen, chance, (seen - chance) / (1 - chance)

def people(both, first, second, none):                       # turns a table into two lists of labels
    return ['yes'] * (both + first) + ['no'] * (second + none), ['yes'] * both + ['no'] * first + ['yes'] * second + ['no'] * none

for name, numbers in (('satisfied or dissatisfied?', (45, 15, 10, 30)),
                      ('a complaint about hygiene?', (1, 3, 4, 92)),
                      ('two people who throw a coin', (25, 25, 25, 25)),
                      ('one of them always says yes', (60, 40, 0, 0))):
    seen, chance, k = kappa(*people(*numbers))
    print(f'{name:<30} agree {seen:.2f}   by chance {chance:.2f}   kappa {k:.2f}')"""

CODE_WORK = """from collections import Counter

# (message, label, predicted, language)   in real life, read this from a file
rows = [('chai cold again', 'neg', 'neg', 'en'), ('good chai', 'pos', 'pos', 'en'), ('not hot at all', 'neg', 'pos', 'en'), ('chai bahut acchi thi', 'pos', 'neg', 'hi'),
        ('service slow hai', 'neg', 'neg', 'hi'), ('mast samosa', 'pos', 'neg', 'hi'), ('bekar chai', 'neg', 'pos', 'hi'), ('lovely place, friendly people, best tea', 'pos', 'pos', 'en'),
        ('the milk was sour', 'neg', 'neg', 'en'), ('great', 'pos', 'pos', 'en')]

def table(name, key):
    right, total = Counter(), Counter()
    for r in rows:
        total[key(r)] += 1
        right[key(r)] += r[1] == r[2]
    print(name)
    for k in sorted(total, key=lambda k: right[k] / total[k]):
        p, n = right[k] / total[k], total[k]
        print(f'   {k:<8} {right[k]} of {n} = {p:.0%}, give or take {(p * (1 - p) / n) ** 0.5:.0%}')

table('everything:', lambda r: 'all')
table('by language:', lambda r: r[3])
table('by length:', lambda r: 'short' if len(r[0].split()) <= 3 else 'long')
table('by label:', lambda r: r[1])"""

UNDERSTAND = [
    story("Good for the Price", r"""
There are 212 notes in the box next to the sugar. Meena has asked her guests what they think, and now somebody has to read it all.

"We'll make two piles," says the niece. "Satisfied and dissatisfied." She takes the left half, and her cousin takes the right one. After an hour, they swap, just to be sure.

*"Good for the price,"* the cousin reads out. "Why is that on the satisfied pile?"

"Because it says *good*."

"That's what you say about shoes that will last until summer." He takes the next one. *"Wonderful. Twenty minutes for one chai."* "And this one?"

The niece turns red. "I read too fast."

In the end, there are forty notes lying between them on which they don't agree. On some of them, they still can't agree after talking about it.

"And now you want to teach this to a machine," says Meena.

"Yes."

"Whose opinion will it learn?" """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
Recognising whether a text is positive or negative is called **[[sentiment analysis]]**. You already know everything you need for a first model: TF-IDF (B7.1), naive Bayes (B3.2) and logistic regression (B2.5). That's why this chapter isn't about a new model. It's about what decides between success and failure at work: the language, the labels, and looking closely at the mistakes. There are five parts:

1. **What's hard about opinions:** negation, irony, and two opinions in one sentence.
2. **Labels:** how much do two people agree? Cohen's kappa.
3. **Good instructions** for labelling, and what wrong labels do to a model.
4. **Error analysis:** reading mistakes, sorting them, and deciding what's worth repairing.
5. **Shortcuts:** when a model is right for the wrong reason.

A good place for a break is after part 3."""),

    callout("u-base", "definition", "Part 1: A quick start, and its limits", r"""
The simplest model gives each word a number: positive words get a plus, negative ones a minus. The sum decides. Naive Bayes learns these numbers by counting,

$$s(w) = \ln\frac{P(w \mid \text{pos})}{P(w \mid \text{neg})},$$

and logistic regression learns them as weights. Both are fast, need little data, and can be inspected word by word. Always start with them!

But adding up words has its limits, and you find them quickly when you read real messages:

- **Negation:** *not good*, *isn't fresh*, *never again*. And the other way round: *not bad at all*.
- **Two opinions:** *The chai was great, but the service was slow.*
- **Irony:** *Wonderful. Twenty minutes for one chai.* Every word is friendly.
- **It depends:** *Good for the price.* A *small* phone is practical, and a *small* portion isn't.
- **No opinion:** *I had two samosas.* Two piles aren't enough here, and a third one is needed: **neutral**."""),
    worked("u-we-negation", "Why a sum can't understand *not*", [
        ("The single words", r"In this model, *good* has the number $+1.2$, *not* has $-0.5$, and *chai* has $-0.2$."),
        ("Add up", r"$1.2 - 0.5 - 0.2 = +0.5$. Positive, and wrong!"),
        ("Where's the problem?", r"The sum gives *not* a fixed value. But *not* has no value of its own: it turns around what follows it."),
        ("A simple trick", r"After a negation, mark each word up to the next punctuation mark: *not NOT_good NOT_chai*. Now *NOT_good* is a word of its own and gets its own number from the training, here $-1.4$. Let *NOT_chai* have $-0.2$, like *chai*."),
        ("Add up again", r"$-0.5 - 1.4 - 0.2 = -2.1$. Negative ✓.")],
        "The model hasn't become cleverer. We've changed the words so that a sum is enough. That's feature engineering (B6.1).",
        "A naive Bayes model reads *not good chai*. What does it decide, and how can it be helped without exchanging the model?"),
    compare("u-table-models", "How many opinions are recognised correctly? 10,662 sentences from film reviews, 5-fold cross-validation, 3 times", ["Model and features", "All", "Without negation and *but*", "With a negation", "With *but*"], MODELS),
    worked("u-we-models", "What the table says", [
        ("Marking negations", f"For all the sentences together, it brings naive Bayes only {100 * (OP['nb', 'marked']['all'] - OP['nb', 'words']['all']):.1f} points. Is the trick worthless?"),
        ("Look at the column that it's about", f"For sentences with a negation, logistic regression goes from {pc(OP['lr', 'words']['negation'])} to {pc(OP['lr', 'marked']['negation'])}. So it does help, but it can only work where there is a negation, and that's about a quarter of the sentences."),
        ("Word pairs", "For all the sentences together, these help a little more. They also catch *not good*, and other things as well, such as *too long* and *well made*."),
        ("The really hard ones", f"Sentences with *but* stay at about 70%, whatever you do. For naive Bayes with single words, that's {100 * (OP['nb', 'words']['plain'] - OP['nb', 'words']['but']):.0f} points less than for the plain ones."),
        ("What's hidden in the first column?", "Everything you've just found out. A single number for all the data doesn't tell you *what* a model can't do.")],
        "Divide the data into groups before you judge an idea. These groups are called slices, and we'll come back to them in part 4.",
        "We've tried out two ways of dealing with negation on real reviews. Is the effort worth it, and where?"),
    callout("u-aspect", "definition", "What is the opinion about?", r"""
*The chai was wonderful, but the service was slow.* Is this positive or negative? The question is wrong. Meena wants to know what she should change, and for this, the right answer is: *chai: positive, service: negative*.

This is called **[[aspect-based sentiment]]**. A simple version has three steps:

1. **Decide on a list of aspects** (chai, food, service, price, cleanliness), with typical words for each one.
2. **Cut the message** at punctuation marks and at words such as *but* and *although*.
3. **Judge each piece by itself,** and assign it to the aspect whose words occur in it.

It fails with *It was slow, but worth it*, because no aspect is named, and with *The chai and the service were great*, where one piece has two. But it's often enough for an overview, and you can see at once why it has decided in this way."""),
    quick("u-qc-mark", "In *I didn't like the cups, but the chai was hot*, the words after the negation are marked up to the next punctuation mark. How many words get a mark?", "3", "*like*, *the* and *cups*. The comma ends the negation."),

    callout("u-labels", "definition", "Part 2: How good are the labels?", r"""
Every model that learns from examples learns from *labels*, and somebody has assigned them: a person, in a hurry, perhaps with a headache. So before you train a model, there's a question that's asked far too seldom: **would a second person have given the same labels?**

It's easy to find out. Let two people label the same messages, without talking to each other. Then count how often they agree. But be careful: even two people who throw a coin agree half of the time. So you have to take away what chance would have achieved alone. That's **[[Cohen's kappa]]** (Jacob Cohen, 1960):

$$\kappa = \frac{p_o - p_e}{1 - p_e}$$

- $p_o$: the share on which they *observably* agree
- $p_e$: the share that's *expected* if each of them guessed with their own frequencies

$\kappa = 1$ means complete agreement, and $\kappa = 0$ means no better than chance. As a rough guide: above 0.8 is very good, 0.6 to 0.8 is usable, and below 0.4, the task or the instructions have to be changed."""),
    compare("u-table-kappa", "100 notes, two people", ["", "He: satisfied", "He: dissatisfied", "Together"], [["She: satisfied", "45", "15", "60"], ["She: dissatisfied", "10", "30", "40"], ["Together", "55", "45", "100"]]),
    worked("u-we-kappa", "Cohen's kappa for two people", [
        ("How often do they agree?", r"On the diagonal: $45 + 30 = 75$, so $p_o = 0.75$."),
        ("By chance, both say *satisfied*", r"She says it in 60% of the cases, and he in 55%: $0.6 \cdot 0.55 = 0.33$."),
        ("By chance, both say *dissatisfied*", r"$0.4 \cdot 0.45 = 0.18$."),
        ("Together", r"$p_e = 0.33 + 0.18 = 0.51$. Chance alone would bring agreement in about half of the cases."),
        ("Kappa", r"$\frac{0.75 - 0.51}{1 - 0.51} = \frac{0.24}{0.49} = 0.49$. Of everything that chance left over, they got about half.")],
        "75% sounds like a good mark at school. Kappa says: for two people who read the same notes, that's only moderate.",
        "The niece and her cousin have labelled the same 100 notes. The table shows how they did it. How much do they agree, beyond what chance would give?"),
    worked("u-we-rare", "93% agreement, and still useless", [
        ("The table", r"Both say *yes*: 1. Only she: 3. Only he: 4. Both say *no*: 92."),
        ("They agree on", r"$1 + 92 = 93$ of 100. Excellent?"),
        ("By chance", r"She says *yes* in 4% of the cases and he in 5%. $0.04 \cdot 0.05 + 0.96 \cdot 0.95 = 0.002 + 0.912 = 0.914$."),
        ("Kappa", r"$\frac{0.93 - 0.914}{1 - 0.914} = 0.19$."),
        ("Look at the rare cases", r"8 notes were called a hygiene complaint by at least one of them, and they agree on exactly *one*. They clearly mean different things by it.")],
        "You know this trap from accuracy with rare classes (B1.6). Whenever one answer is nearly always right, agreement is worth nothing by itself.",
        "Now they look for something rare: is the note a complaint about hygiene? They agree on 93 of 100 notes. Are these labels good?"),

    callout("u-guide", "key-idea", "Part 3: Instructions that work", r"""
If people disagree, they're rarely too lazy. Mostly, the *instructions* are missing something. *"Mark the message as positive or negative"* isn't enough. Good instructions are made like this:

1. **Say what it's for.** *We want to know what to improve at the stall.* With this, people can decide many cases by themselves.
2. **Define each label in one sentence,** and give two clear examples and two borderline cases.
3. **Decide the hard cases.** What about irony? Two opinions? A question? *"Count what the person means, and not the words."*
4. **Add a way out:** *I can't tell.* Otherwise people guess, and you'll never know.
5. **Try it out.** Two people, 50 messages, calculate kappa. Talk about each disagreement, and write the decision into the instructions. Then again with 50 *new* messages.
6. **Only then** label the rest, and have about 10% labelled twice all the way through, so that you notice if something slips.

The messages on which two careful people still disagree aren't a nuisance. They show where the task itself is unclear."""),
    worked("u-we-three", "What do three people bring?", [
        ("One person", "Right in 90% of the cases, so one label in ten is wrong."),
        ("Two people", r"They agree if both are right or both are wrong: $0.9^2 + 0.1^2 = 0.82$. So even with two good people, you can't expect more than 82% agreement here."),
        ("Three people, the majority decides", r"All three right: $0.9^3 = 0.729$. Exactly two right: $3 \cdot 0.9^2 \cdot 0.1 = 0.243$. Together: $0.972$."),
        ("The gain", "Instead of 10% wrong labels, only 2.8% are left."),
        ("The catch", "This only holds if their mistakes are *independent*. With irony, all three may fall into the same trap. And it costs three times as much.")],
        "A cheaper way: two people label everything, and a third one only looks at the cases on which they disagree.",
        "Each person gets 90% of the labels right, independently of the others, and there are two possible labels. Is it worth having each message labelled by three people?"),
    compare("u-table-noise", "We've turned some labels around on purpose (naive Bayes on the film reviews, mean of 5 runs)", ["Wrong labels, in the training and in the test", "Truly right", "What you measure"], NOISY),
    worked("u-we-noise", "The model is better than its mark", [
        ("The training is surprisingly patient", f"With 10% wrong labels, the model loses only {100 * (NOISE[0.0][0] - NOISE[0.1][0]):.0f} points. Random mistakes partly cancel each other out, because *good* still occurs much more often with the right label."),
        ("The test isn't patient at all", f"With 20% wrong labels, the model is truly right in {pc(NOISE[0.2][0])} of the cases, but you measure {pc(NOISE[0.2][1])}."),
        ("Why?", "In each wrongly labelled test message, a right answer is counted as a mistake, and a wrong one as right."),
        ("An example by hand", r"A model that's right in 95% of the cases, and 10% wrong test labels: $0.95 \cdot 0.9 + 0.05 \cdot 0.1 = 0.86$. On this test, even a perfect model would only be measured at 90%."),
        ("So where do you put your effort?", "Into the *test* labels first. They're few, and every decision depends on them. But remember that this holds for *random* mistakes. If all the ironic messages are labelled wrongly, the model learns this mistake perfectly.")],
        "If two models are only one point apart and the labels are 10% wrong, you don't know which one is better. Repair the test first.",
        "How do wrong labels change the model, and how do they change what we believe about the model?"),

    callout("u-errors", "definition", "Part 4: Error analysis", r"""
The model is right in 80% of the cases. What now? Most people try out another model. It's better to do something that takes an hour and that hardly anybody likes to do: **read the mistakes.** This is called **[[error analysis]]**.

1. Take 50 to 100 mistakes, drawn at random from the *validation data*, and not from the test.
2. Read each one, and write down in two or three words what went wrong.
3. Form groups from these notes. Don't think them up in advance!
4. Count the groups.
5. For each one, ask: how many mistakes would disappear at best, and how much work is it?

Step 5 is the important one. The number of mistakes in a group is an *upper limit* for what you can gain there. You often see at once that the exciting idea would bring one point, and the boring one four.

And look at **[[slices]]**: the accuracy for groups of data, such as short and long messages, each language, each branch, old and new guests."""),
    worked("u-we-errors", "40 mistakes, and what to do next", [
        ("Count", "Two opinions in one message 11, the label is wrong 9, a word not in the training 7, negation 6, irony 5, other 2."),
        ("The upper limits", r"200 messages, so each mistake is worth half a point. Negation: at most $\frac{6}{200} = 3$ points. Two opinions: at most 5.5 points."),
        ("Nine labels are wrong", r"There, the model was right! So at least $\frac{160 + 9}{200} = 84.5\%$ are right, and not 80%. (Among the 160 others, there may be wrong labels, too. Look at a few of them as well.)"),
        ("How much work is it?", "Checking labels: an hour. Negation: a morning. Unknown words: collect more messages. Two opinions: this needs a different task, with aspects. Irony: hardly possible with these means."),
        ("The order", "First the labels, because otherwise you can't measure anything else properly. Then more messages and the negation. Then talk to Meena about whether she needs aspects.")],
        "The most exciting problem, irony, is one of the smallest groups. You only know this because you've counted.",
        "A model for Meena's guests makes 40 mistakes in 200 validation messages. We've read all of them. What's worth repairing?"),
    worked("u-we-slice", "Is the model worse for short messages?", [
        ("The numbers", "All: 84%. Messages with fewer than four words: 9 of 12 right, which is 75%."),
        ("How certain are the 75%?", r"The standard error of a share (A5.9): $\sqrt{\frac{0.75 \cdot 0.25}{12}} = 0.125$. Two standard errors in both directions are roughly the range from 50% to 100%."),
        ("The conclusion", "You can't tell. One more right answer, and it would already be 83%."),
        ("What to do?", "Collect more short messages and look again. With 200 of them, the standard error would be about 3 points."),
        ("And if you look at 30 slices?", "Then one of them will look terrible just by chance (A7.4). Use new data to check whether it's really so.")],
        "Always write the number of examples next to the accuracy of a slice. A percentage of 12 messages is an impression, and not a result.",
        "In one slice, the accuracy is clearly lower than in the whole. There are only 12 messages in it. Is this a problem of the model?"),
    viz("u-viz-threshold", "Scores of 120 positive and 80 negative messages: where do you draw the line?", "threshold-slider", {
        "scores": {"generate": {"nPos": 120, "nNeg": 80, "separation": 1.6, "seed": 5}}, "threshold": 0.5, "show": ["histogram", "confusion", "metrics"]}),

    callout("u-shortcut", "key-idea", "Part 5: Right for the wrong reason", r"""
A model doesn't look for *meaning*. It looks for whatever separates the labels in the training data. If this is something that only happens to be connected with the label, it's called a **[[shortcut]]** (or *spurious correlation*).

Suppose that the positive messages were collected at a festival, and the negative ones from the complaints box in the rainy season. Then the best word for *positive* is *Diwali*, and the best one for *negative* is *rain*. The accuracy is excellent, in the test, too, because the test comes from the same two sources.

**How do you find shortcuts?**

- **Look at the strongest words.** With a linear model, that's one line of code. Would a person agree with them?
- **Look for words that only ever occur with one label.**
- **Change one thing on purpose.** Replace *Diwali* by *Tuesday*. The opinion stays the same, so the answer has to stay the same, too.
- **Test with data from somewhere else:** another month, another branch, other people.

**What helps?** Collect both labels from the same source. Or remove the word, if it really has nothing to do with the matter."""),
    compare("u-table-shortcut", "We've secretly added the word *kollam* as a tag to some of the POSITIVE reviews. How many NEGATIVE ones are still found, without and with this tag?", ["Positive ones tagged", "Test accuracy", "Negative ones found", "The same, with the tag"], SHORTCUT),
    worked("u-we-shortcut", "Better in the test, and broken", [
        ("The test result", f"With 10% of the positive reviews tagged, the accuracy rises from {pc(SHORT[0.0][0])} to {pc(SHORT[0.1][0])}. The team is pleased."),
        ("Now somebody from Kollam writes a complaint", f"Of the negative reviews with this tag, only {pc(SHORT[0.1][2])} are still recognised as negative. Without our trick, it was {pc(SHORT[0.0][2])}."),
        ("Why does nobody notice?", "Because there's not a single negative review with this tag in the test. The test has exactly the same gap as the training."),
        ("How little is enough?", f"With a tag on only 2% of the positive ones, just {pc(SHORT[0.02][2])} of the tagged negative reviews are still recognised."),
        ("Whose fault is it?", "The model has done nothing wrong: in these data, the tag *was* a perfect sign. The mistake lies in how the data were collected.")],
        "A good test result says: the model works on data that were collected in the same way. It says nothing about any other data.",
        "The reviews are real, and the tag is our trick. In the training and in the test, it only occurs with positive reviews. What does the model learn from it?"),
    pitfall("u-pitfall-agree", "Our two labellers agree 95% of the time, so the labels must be right.",
            "They only agree *with each other*. If both have misunderstood the instructions in the same way, or if both don't know the slang of the young guests, they're wrong together. Agreement is necessary, but it isn't enough. You also need somebody who knows the matter and compares a part of the labels with what was really meant. Best of all, if it's possible: ask the people who wrote the messages."),
    counter("u-counter-stars", "Stars aren't a free label",
            "Reviews come with 1 to 5 stars. So we don't need anybody to label them.",
            "This is a good start, and it's called a *weak label*. But 3 stars mean *bad* for one person and *all right* for the next. Some give 1 star because the parcel came late, although the product is fine. And people who are very happy or very angry write more often than the others. Use stars for the training, where a lot of data makes up for mistakes, and have the test labelled by people."),
    callout("u-traps", "warning", "Traps at work", r"""
**The same guest in the training and in the test.** People have favourite expressions. Divide by *person*, and not by message (B1.2).

**Labelled with the model's help.** If people see the model's suggestion first, they tend to agree with it, and the model seems to get better and better. Label at least the test without any suggestion.

**The mistakes were read in the test.** Whoever reads the test mistakes and then repairs them has used the test for the training.

**Small improvements without a comparison in pairs.** Two models on the same test: only count the messages on which exactly *one* of them is right (the McNemar test).

**Opinions change.** New dishes, new words, new emoji. Label 50 new messages every month, and compare (B7.6)."""),
    deeper("u-deeper", "More than two people, soft labels, and finding wrong labels", r"""
**More people.** *Fleiss' kappa* compares any number of people. *Krippendorff's alpha* also copes with gaps, so not everybody has to label everything.

**Labels with an order.** *Very good* and *good* are closer than *very good* and *bad*. The *weighted kappa* takes this into account: each cell of the table gets a cost that grows with the distance.

**Kappa has its weaknesses.** It depends on how frequent the labels are, so two people can work in the same way on two datasets and get quite different values. Always give the whole table as well.

**Whom do you believe?** In 1979, Dawid and Skene asked how to find the truth if several doctors judge the same patient. Their method guesses the true labels, works out from these how reliable each person is, improves the guess with that, and so on. You know this pattern: it's the EM algorithm (B5.2).

**Disagreement is information.** Whether a joke is insulting depends on who's reading it. If 6 of 10 people say *insulting*, the honest label isn't *yes*, but *0.6*. You can train with such soft labels, because the cross-entropy works with shares as well (A5.11). And ask *who* disagrees: if it's always the same group that feels hurt, a majority vote would simply outvote them.

**Finding wrong labels with the model.** Predict each message with cross-validation, and look at those in which the model is very certain and the label says the opposite. Wrong labels collect at the top of this list, and you've saved yourself reading thousands of others."""),
    case_study(r"""
**Companies** read huge numbers of reviews and messages in this way. What they want to know is often not *"How many are satisfied?"*, but *"What are people suddenly complaining about since Monday?"* For this, aspects and a comparison over time are more important than the last point of accuracy.

**Large language models** are trained with human opinions, too: people compare two answers and say which one is better (F3). There, the same questions come up as with the 212 notes. Who judges? According to which instructions? How much do they agree? A model can't learn more from these labels than there is in them.

**If a language model does the labelling,** all of this still applies. Treat it as one more person: give it the same instructions, and calculate kappa between the model and your best people before you trust it.

**Medicine.** Two doctors looking at the same X-ray picture may disagree as well. So a study that says *"the model is as good as a doctor"* should also tell you how good a second doctor was."""),
    summary(["A sum of words is a strong start. It fails with negation, *but* and irony, and only slices show you this.", "Ask what the opinion is about: several aspects need several answers.", "Cohen's kappa measures agreement beyond chance. With rare labels, 93% agreement can be worth nearly nothing.", "Good instructions say what it's for, decide hard cases, and are tried out with two people.",
             "Wrong labels in the test make a good model look worse than it is, so check these first.", "Read your mistakes, count the groups, and look for shortcuts before somebody else finds them."],
            [r"\kappa = \frac{p_o - p_e}{1 - p_e}", r"s(w) = \ln\frac{P(w \mid \text{pos})}{P(w \mid \text{neg})}", r"\text{measured} = a(1 - q) + (1 - a)q"]),
]

REINFORCE = ([
    trace_block("r-trace", "Kappa for five messages", TRACE, ["Asha's labels.", "Ravi's labels.", "On how many do they agree?", "As a share.", "How often does Asha say pos?", "And Ravi?", "Both pos by chance, or both neg by chance.", "What's left beyond chance."], [(2, "same"), (6, "chance"), (7, "kappa")]),
    runnable("r-code-mark", "How far does a negation reach?", CODE_MARK, ()),
    runnable("r-code-kappa", "Four pairs of people, four kinds of agreement", CODE_KAPPA, ()),
    runnable("r-code-work", "The way you'd do it at work: one result, cut into slices", CODE_WORK, ()),
    spot("Find the flaw", ["Two people label 100 messages, and agree on 90 of them.", r"She says *complaint* in 10% of the cases, and he in 10% as well.", r"So chance alone brings an agreement of $0.1 \cdot 0.1 = 0.01$.", r"Kappa compares what was observed with what chance would give."], 2,
         r"Chance can also bring them together on *no complaint*: $0.9 \cdot 0.9 = 0.81$. So $p_e = 0.01 + 0.81 = 0.82$, and $\kappa = \frac{0.9 - 0.82}{0.18} = 0.44$. With the wrong $p_e = 0.01$, it would be $0.90$, and everybody would be much too satisfied."),
    matching("What went wrong here?", [("*not fresh* is called positive", "Negation"), ("*Great, closed again* is called positive", "Irony"), ("*Good chai, slow service* only gets one label", "Several aspects"), ("*mast chai* is unknown to the model", "A word that's missing in the training"), ("*Diwali* is the strongest positive word", "A shortcut")],
             "Each group calls for a different repair. That's why it's worth sorting them."),
    cards([("What does kappa compare?", "The observed agreement with what chance would give."), (r"What does $\kappa = 0$ mean?", "No better than chance, however high the agreement looks."), ("Which labels do you check first, training or test?", "The test: every decision depends on it."), ("How do you mark a negation?", "Each word after *not*, up to the next punctuation mark or *but*, becomes a new word."),
           ("What is a slice?", "A group of the data that's judged by itself, such as all the short messages."), ("What is a shortcut?", "A sign that fits the label by chance in these data, and not because of what it means."), ("From which data do you read the mistakes?", "From the validation data, never from the test."), ("What do good labelling instructions begin with?", "With what the labels are for.")]),
    explain("In 3–5 sentences, explain to a friend why *\"our labellers agree on 93% of the messages\"* may be bad news.", "If one label is very frequent, two people agree nearly all the time even without reading properly. Cohen's kappa takes away what chance would bring, and then little may be left of the 93%. For example, both may say *no complaint* nearly always, and hardly ever agree on the few real complaints. But those are exactly the ones you're interested in. So I'd ask for kappa and for the whole table.",
            ["A frequent label brings agreement by chance", "Kappa subtracts the agreement by chance", "The rare cases are the interesting ones", "Ask for the table"]),
], practices([
    ("calculator", r"Two people label 100 messages. Both say *complaint*: 20. Only Asha: 5. Only Ravi: 10. Both say *no complaint*: 65. (a) Calculate $p_o$, $p_e$ and $\kappa$. (b) Which of the two sees complaints more often? What could this mean? (c) A model reaches 88% accuracy, measured against Asha's labels. Ravi says: *\"Then it's better than me!\"* Is he right? (d) 5% of the test labels are wrong, at random. The model is truly right in 92% of the cases. What do you measure?",
     r"""**(a)** $p_o = \frac{20 + 65}{100} = 0.85$. Asha says *complaint* in 25% and Ravi in 30% of the cases. $p_e = 0.25 \cdot 0.3 + 0.75 \cdot 0.7 = 0.075 + 0.525 = 0.6$. $\kappa = \frac{0.25}{0.4} = 0.625$. Usable, but not good.

**(b)** Ravi, with 30% against 25%. Of the 15 disagreements, he's the one who says *complaint* in 10. Perhaps he also counts *"It could be a little hotter"*, and Asha doesn't. Put exactly such cases into the instructions.

**(c)** Against Asha's labels, Ravi reaches 85%, and the model 88%. So the model *imitates Asha* better than Ravi does. That's no wonder if it was trained with her labels! Whether it recognises complaints better than Ravi, nobody knows. For this, you'd need labels on which both have agreed after talking about it.

**(d)** $0.92 \cdot 0.95 + 0.08 \cdot 0.05 = 0.874 + 0.004 = 0.878$. So about four points less than it really is."""),
    ("search", r"A model is supposed to recognise whether job applicants write *motivated* or *unmotivated* letters. The accuracy in the test is 91%. The strongest words for *motivated* are: *enthusiastic, Bengaluru, passionate, pdf, leadership*. The strongest ones for *unmotivated*: *hopefully, docx, sorry, scanned*. What do you notice? What would you test, and what would you say to the company?",
     r"""**What I notice:** *pdf*, *docx* and *scanned* have nothing to do with motivation. They probably come from file names or a header. *Bengaluru* is a place. So at least four of the nine strongest words are shortcuts. Perhaps older letters were scanned and labelled by somebody else, or a branch in Bengaluru labelled more generously.

**What I'd test:**
- Replace *docx* by *pdf* in the same letter. Does the answer change? Then the model judges the file format.
- Replace *Bengaluru* by *Patna*. Here it's also about fairness: people would be treated worse because of where they live.
- Remove all of these words, train again, and measure. If the accuracy falls from 91% to 70%, we know how much of it was real.
- Look at the slices: by branch, by year, by the person who labelled.

**And the labels?** Who decided what *motivated* means? I'd have 50 letters judged by two people independently and calculate kappa. I expect a low value, because motivation can hardly be read from a letter.

**What I'd say to the company:** please don't use it. Even without the shortcuts, the model would at best learn what earlier colleagues *considered* motivated, including their prejudices. It would decide about people's jobs, and nobody could explain why. If there are too many letters, help with something harmless: sort by position, find missing documents, and leave the judgement to a person."""),
    ("help", r"You have a budget for 6,000 labels. Option A: 6,000 messages, each labelled once. Option B: 3,000 messages, each labelled twice. Option C: 2,000 messages, each labelled by three people. Each person is right in about 85% of the cases, and there are two labels. Which one do you choose for the training, and which one for the test? Give reasons with numbers from this chapter.",
     r"""**For the training: rather A.** With 10% wrong labels, our model only lost about two points, because random mistakes partly cancel each other out. Three times as many *different* messages bring more new words, and with texts, this is usually worth more than clean labels.

**For the test: C, or something even better.** With 15% wrong labels, a perfect model would be measured at 85%, and differences between two models shrink: measured $= a(1 - q) + (1 - a)q$, so with $q = 0.15$, each true point only shows up as $0.7$ points. With three people and a majority: $0.85^3 + 3 \cdot 0.85^2 \cdot 0.15 = 0.614 + 0.325 = 0.939$. So about 6% wrong instead of 15%.

**My plan for 6,000 labels:**
1. 100 messages labelled by two people to test the *instructions* (200 labels). Improve them, and once more with 100 new ones (200).
2. Test and validation: 600 messages, two people each (1,200 labels), and a third one only for the cases on which they disagree. That's $2 \cdot 0.85 \cdot 0.15 = 25.5\%$ of them, so about 150 more.
3. The rest, about 4,250 labels, for the training, each message once.

**The assumption behind it all:** that the mistakes are random and independent. Irony and slang may be misunderstood by *everybody* in the same way. Against that, a fourth person doesn't help, but better instructions or somebody who knows the slang do."""),
    ("help", "**An open problem. There's no recipe this time.** A school asks its 900 students once a month, without names, how they feel about school. The answers are one or two sentences long, in English, Hindi and a mixture of both. The head teacher wants a model that says each month which topics make students unhappy, and whether things are getting better. What exactly would you label, who should do it, how do you measure success, and what must never happen? Think about everything in this chapter.",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. What's the question?** Not *positive or negative*, but *about what*: lessons, teachers, food, the way to school, other students. So aspects, each with an opinion. And a third label, *no opinion*, for answers such as *it's ok*.

**2. Who labels?** At least one of them should be somebody close to the students' age, who understands the slang and the mixed language. Teachers would read some answers as an attack.

**3. Instructions** with borderline cases: *"Maths is fine, I guess."* Is that satisfied? Try them out with two people, and calculate kappa separately for each language and each topic. For rare topics, look at the table and not only at the number.

**4. Measuring over time.** The head teacher wants to know whether things are *getting better*. If 12% complain about the food this month and 10% the next, that's 108 and 90 students. Calculate the uncertainty before anybody celebrates. And never change the instructions or the model in the middle of the year, or the curve will only show the change.

**5. Slices.** Does the model work worse for Hindi or for the mixed answers? Then the worries of these students count less, and nobody notices.

**6. Shortcuts.** In the month of the exams, *exam* goes together with being unhappy. In another month, it doesn't have to.

**7. What must never happen:** that somebody tries to find out who wrote an answer. Small groups (*the only girl in class 9 who cycles*) can be recognised even without a name, so only show topics with enough answers. And that an answer in which somebody asks for help disappears in the statistics. A person reads all the answers, 900 are an afternoon's work, and a model can only put them in order. Tell the students beforehand who reads them.

**8. The simple version first.** With 900 short answers, one person with a list of topics may be quicker than any model. The model is only worth it if this goes on for years, or if many schools take part."""),
]))

# ---------- Practice ----------
assert near(kap(40, 10, 10, 40)[2], 0.6, 1e-9) and near(0.8 ** 2 + 0.2 ** 2, 0.68, 1e-9) and near(0.8 ** 3 + 3 * 0.64 * 0.2, 0.896, 1e-9)
assert near(0.9 * 0.8 + 0.1 * 0.2, 0.74, 1e-9) and near(math.sqrt(0.8 * 0.2 / 64), 0.05, 1e-9) and near(math.log(3), 1.1, 0.002) and near(100 * 18 / 400, 4.5, 1e-9)
PRACTICE = (maths([
    (r"Two people label 100 messages. Both *yes*: 40, only the first one: 10, only the second one: 10, both *no*: 40. What's the observed agreement $p_o$?", "0.8", 0.001, "Only the cells in which both say the same thing count."),
    (r"The same table: what agreement $p_e$ does chance bring?", "0.5", 0.001, "How often does each of them say *yes*? Multiply for *yes*, multiply for *no*, and add."),
    (r"The same table: what's Cohen's kappa?", "0.6", 0.001, "Take the agreement beyond chance, and divide it by what was possible beyond chance."),
    (r"Two people are each right in 80% of the cases, independently, with two possible labels. How often do they agree?", "0.68", 0.001, "They also agree if both are wrong."),
    (r"Three people are each right in 80% of the cases, and the majority decides. How often is it right? (3 decimals)", "0.896", 0.001, "Add the probability that all three are right and the one that exactly two are. There are three ways of choosing these two."),
    (r"A model is truly right in 90% of the cases. 20% of the test labels are wrong, at random (two labels). What accuracy do you measure?", "0.74", 0.001, "A wrong label also turns a wrong answer into a right one."),
    (r"In 400 validation messages, 18 mistakes come from negation. By how many percentage points can the accuracy rise at most if you solve negation completely?", "4.5", 0.001, "Compare the number of these mistakes with the number of all the messages, and not with the number of mistakes."),
    (r"In a slice, 80% of 64 messages are right. How large is the standard error of this share?", "0.05", 0.001, r"$\sqrt{\frac{p(1-p)}{n}}$"),
    (r"*fresh* makes up 3% of the words in positive messages and 1% in negative ones. What's its number $s(w)$ in naive Bayes? (2 decimals)", "1.10", 0.005, "Take the natural logarithm of the ratio."),
]), coding([
    ("Write `observed_and_chance(a, b)`: for two lists of labels, return the observed agreement and the one expected by chance, as a pair, both rounded to 3 decimals. There may be more than two different labels.",
     "def observed_and_chance(a, b):\n    # TODO\n    pass\n\nprint(observed_and_chance(['pos', 'pos', 'neg', 'neg'], ['pos', 'neg', 'neg', 'neg']))",
     "def observed_and_chance(a, b):\n    n = len(a)\n    seen = sum(x == y for x, y in zip(a, b)) / n\n    chance = sum(a.count(k) * b.count(k) for k in set(a)) / n ** 2\n    return round(seen, 3), round(chance, 3)\n\nprint(observed_and_chance(['pos', 'pos', 'neg', 'neg'], ['pos', 'neg', 'neg', 'neg']))",
     "_r = observed_and_chance(['pos', 'pos', 'neg', 'neg'], ['pos', 'neg', 'neg', 'neg'])\nassert _r is not None, 'nothing is returned yet'\nassert tuple(_r) == (0.75, 0.5), 'chance: 2/4 times 1/4 for pos, and 2/4 times 3/4 for neg'\nassert tuple(observed_and_chance(['a', 'b', 'c'], ['a', 'b', 'c'])) == (1.0, 0.333), 'three labels: add up over all of them'\nassert tuple(observed_and_chance(['a', 'a'], ['b', 'b'])) == (0.0, 0.0)",
     ["For each label: the share in `a` times the share in `b`.", "`set(a)` gives each label once."]),
    ("Write `majority(votes)`: `votes` is a list of lists, one inner list with the labels of several people for each message. Return a list with the most frequent label of each message, or `'talk about it'` if two labels share the first place.",
     "def majority(votes):\n    # TODO\n    pass\n\nprint(majority([['pos', 'pos', 'neg'], ['pos', 'neg']]))",
     "from collections import Counter\n\ndef majority(votes):\n    out = []\n    for v in votes:\n        top = Counter(v).most_common(2)\n        tie = len(top) == 2 and top[0][1] == top[1][1]\n        out.append('talk about it' if tie else top[0][0])\n    return out\n\nprint(majority([['pos', 'pos', 'neg'], ['pos', 'neg']]))",
     "_r = majority([['pos', 'pos', 'neg'], ['pos', 'neg']])\nassert _r is not None, 'nothing is returned yet'\nassert _r == ['pos', 'talk about it'], 'one against one is not a majority'\nassert majority([['neg']]) == ['neg']\nassert majority([['a', 'b', 'c']]) == ['talk about it']\nassert majority([['a', 'b', 'b', 'c', 'a', 'b']]) == ['b']",
     ["`Counter(v).most_common(2)` returns the two most frequent labels with their counts.", "There may also be only one label at all."]),
    ("Write `aspects(text, lists)`: cut the text at `.`, `,`, `!`, `?` and at the word *but*. For each aspect in `lists` (a dictionary from the aspect to a set of words), return the first piece that contains one of its words, in small letters and without spaces at the edges. Leave out aspects that don't occur.",
     "import re\n\ndef aspects(text, lists):\n    # TODO\n    pass\n\nL = {'drinks': {'chai', 'tea'}, 'service': {'service', 'waited'}, 'price': {'expensive', 'cheap'}}\nprint(aspects('The chai was wonderful but the service was slow.', L))",
     "import re\n\ndef aspects(text, lists):\n    pieces = [p.strip() for p in re.split(r'[.,!?]|\\bbut\\b', text.lower())]\n    out = {}\n    for name, words in lists.items():\n        for p in pieces:\n            if words & set(p.split()):\n                out[name] = p\n                break\n    return out\n\nL = {'drinks': {'chai', 'tea'}, 'service': {'service', 'waited'}, 'price': {'expensive', 'cheap'}}\nprint(aspects('The chai was wonderful but the service was slow.', L))",
     "_L = {'drinks': {'chai', 'tea'}, 'service': {'service', 'waited'}, 'price': {'expensive', 'cheap'}}\n_r = aspects('The chai was wonderful but the service was slow.', _L)\nassert _r is not None, 'nothing is returned yet'\nassert _r == {'drinks': 'the chai was wonderful', 'service': 'the service was slow'}, f'got {_r}'\nassert aspects('Too expensive! I waited, and the tea was cold', _L) == {'drinks': 'and the tea was cold', 'service': 'i waited', 'price': 'too expensive'}\nassert aspects('Good butter tea', _L) == {'drinks': 'good butter tea'}, 'butter contains but: only cut at the whole word'\nassert aspects('Lovely', _L) == {}",
     ["`re.split` can cut at several things at once, separated by `|`. Use `\\b` for the edges of *but*.", "`words & set(p.split())` isn't empty if they have a word in common."]),
    ("Write `worst_slice(right, groups, least)`: `right` is a list of `True` and `False`, and `groups` contains the name of the group for each message. Return the name of the group with the lowest accuracy and this accuracy, rounded to 3 decimals. Ignore groups with fewer than `least` messages.",
     "def worst_slice(right, groups, least):\n    # TODO\n    pass\n\nprint(worst_slice([True, False, True, True, False, False], ['en', 'en', 'en', 'en', 'hi', 'hi'], 2))",
     "def worst_slice(right, groups, least):\n    best = None\n    for g in sorted(set(groups)):\n        r = [x for x, h in zip(right, groups) if h == g]\n        if len(r) >= least and (best is None or sum(r) / len(r) < best[1]):\n            best = (g, sum(r) / len(r))\n    return best[0], round(best[1], 3)\n\nprint(worst_slice([True, False, True, True, False, False], ['en', 'en', 'en', 'en', 'hi', 'hi'], 2))",
     "_r = worst_slice([True, False, True, True, False, False], ['en', 'en', 'en', 'en', 'hi', 'hi'], 2)\nassert _r is not None, 'nothing is returned yet'\nassert tuple(_r) == ('hi', 0.0)\nassert tuple(worst_slice([True, False, True, True, False, False], ['en', 'en', 'en', 'en', 'hi', 'hi'], 3)) == ('en', 0.75), 'hi only has 2 messages, which is too few'\nassert tuple(worst_slice([True, True, False], ['b', 'a', 'b'], 1)) == ('b', 0.5)",
     ["Collect the `True` and `False` of each group.", "`sum` counts the `True` values."]),
    ("Write `swap_test(model, texts, old, new)`: `model` is a function that returns a label for a text. Replace the word `old` by `new` in each text that contains it, and return the original texts for which the label changes. Compare whole words (split at the spaces).",
     "def swap_test(model, texts, old, new):\n    # TODO\n    pass\n\nmodel = lambda t: 'pos' if 'diwali' in t.split() else 'neg'\nprint(swap_test(model, ['cold tea on diwali', 'cold tea'], 'diwali', 'tuesday'))",
     "def swap_test(model, texts, old, new):\n    changed = []\n    for t in texts:\n        other = ' '.join(new if w == old else w for w in t.split())\n        if old in t.split() and model(other) != model(t):\n            changed.append(t)\n    return changed\n\nmodel = lambda t: 'pos' if 'diwali' in t.split() else 'neg'\nprint(swap_test(model, ['cold tea on diwali', 'cold tea'], 'diwali', 'tuesday'))",
     "_m = lambda t: 'pos' if 'diwali' in t.split() else 'neg'\n_r = swap_test(_m, ['cold tea on diwali', 'cold tea'], 'diwali', 'tuesday')\nassert _r is not None, 'nothing is returned yet'\nassert _r == ['cold tea on diwali'], 'return the original texts'\n_good = lambda t: 'neg' if 'cold' in t else 'pos'\nassert swap_test(_good, ['cold tea on diwali', 'hot tea on diwali'], 'diwali', 'tuesday') == [], 'this model does not look at the festival'\nassert swap_test(lambda t: len(t), ['a teapot'], 'tea', 'x') == [], 'only whole words'",
     ["Build the changed text word by word.", "Then ask the model twice."]),
]), concepts([
    ("Two labellers agree on 96% of the messages, and kappa is 0.1. What's the most probable explanation?", ["Kappa was calculated wrongly", "One label is so frequent that they'd agree nearly as often by chance", "Both work very carefully", "There are too many labels"], 1, "The 96% come from the frequent label. On the rare one, they hardly agree."),
    ("After the error analysis of 300 messages: irony 4 mistakes, wrong labels 15, unknown words 12. What do you do first?", ["Look for a model that understands irony", "Collect more messages", "Correct the wrong labels", "Lower the threshold"], 2, "It's quick, it's the largest group, and without right labels, you can't measure any other improvement properly."),
    ("The strongest word for *negative* in a model for hotel reviews is *October*. What do you think?", ["A shortcut: perhaps many complaints come from one month, for example because of building work", "October is a sad word", "The model is broken", "The word must be a typing error"], 0, "In these data, the month fits the label. Next year, it may not any more."),
]))

QUIZ = quiz([
    ("multi-select", "Practical", "Which of these belong in good labelling instructions? Select all.", [0, 1, 3], "People need to know the purpose, the borderline cases, and a way out. The model's guess would influence them.", {"options": ["What the labels will be used for", "Borderline cases with a decision", "The model's current prediction for each message", "A label for *I can't tell*", "The accuracy that's expected"]}),
    ("numerical", "Numerical", r"$p_o = 0.9$ and $p_e = 0.8$. What's Cohen's kappa?", "0.5", r"$\frac{0.1}{0.2}$", {"tolerance": 0.001}),
    ("true-false", "Theory", "If some of the test labels are wrong at random, a model that's better than chance looks better than it really is.", 1, "False, it looks worse. Most of its answers are right, and each wrong label turns one of them into a mistake.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", "In *I never liked the cups, but the chai is fine*, each word after the negation is marked up to the next punctuation mark. How many words are marked?", "3", "*liked*, *the*, *cups*.", {"tolerance": 0.001}),
    ("mcq", "Practical", "A new feature raises the accuracy by only 0.2 points overall. In the slice with negations, it rises by 2 points. What do you conclude?", 2, "The feature can only work where there are negations. In the total, this nearly disappears.", {"options": ["The feature is useless", "The test is too small for any statement", "It does what it should, but only a part of the messages is concerned", "The labels are wrong"]}),
    ("numerical", "Numerical", "A model is marked wrong on 50 of 250 messages. We check these 50, and in 10 of them, the label was wrong and the model right. What's the corrected accuracy in percent?", "84", r"$\frac{200 + 10}{250}$", {"tolerance": 0.001}),
    ("debugging", "Coding", "This function for the chance agreement always gives a value that's too low. Why?", 1, "Chance brings two people together on every label, and not only on *pos*.", {"code": "def chance(a, b):\n    n = len(a)\n    return a.count('pos') / n * b.count('pos') / n", "options": ["`n` has to be squared once more", "The part for the other label is missing", "`a` and `b` were swapped", "It has to be 1 minus this value"]}),
    ("interpretation", "Intuition", "A sentiment model is excellent in the test and poor in a new branch. Its strongest positive words are *Ravi, balcony, thank*. What has probably happened?", 3, "Ravi and the balcony only exist in the old branch. There, they went together with good opinions.", {"options": ["The new branch has worse guests", "The model is too small", "The accuracy was calculated on the training data", "It has learned shortcuts from the old branch, such as a waiter's name"]}),
    ("ordering", "Practical", "Bring the steps of an error analysis into the right order.", [2, 0, 3, 1], "Read first, then form groups and count, and only then decide.", {"items": ["Note for each mistake in a few words what went wrong", "Choose what's worth repairing, by gain and effort", "Draw 50 to 100 mistakes at random from the validation data", "Form groups and count them"]}),
    ("interview", "Practical", "An interviewer asks: *\"Your sentiment classifier is stuck at 80% accuracy. What do you do next?\"* Write your answer, then tick the points you covered.",
     ["Do an error analysis on a random sample of validation errors, and count categories", "Check label quality: measure inter-annotator agreement to find the realistic ceiling", "Look at performance per slice, with sample sizes", "Prioritise by the maximum possible gain and the effort", "Inspect top features and run perturbation tests for spurious correlations", "Only then consider more data or a stronger model"], "A surprising and good answer: perhaps 80% is already as good as two people agree with each other.", {}),
])

STARTER = '''import math
import re
from collections import Counter

NEGATORS = {"not", "no", "never", "nothing", "nobody", "hardly", "without"}


def words(text):
    # TODO: the words in small letters (pattern: [a-z]+(?:'[a-z]+)*), without punctuation.
    # After a negator (the list above, or a word that ends with n't), each word gets "NOT_" in front,
    # until one of . , ; : ! ? or the word "but" comes. Negators themselves (and "but") never get a mark
    pass


class Opinion:
    """Naive Bayes with add-one smoothing. With marking=False, the marks are removed again"""

    def __init__(self, texts, labels, marking=True):
        self.marking = marking
        # TODO: count the words for "pos" and for "neg", the vocabulary of both together,
        # and the prior: log(number of pos / number of neg)

    def weight(self, w):
        # TODO: log P(w | pos) - log P(w | neg), and 0.0 for a word that isn't in the vocabulary
        pass

    def score(self, text):
        # TODO: the prior plus the weights of all the words
        pass

    def label(self, text):
        return "pos" if self.score(text) > 0 else "neg"


def kappa(a, b):
    # TODO: Cohen's kappa for two lists of labels (any labels). If chance alone already gives 1, return 1.0
    pass


def disputed(texts, a, b):
    # TODO: a list of (text, label of a, label of b) for all the texts on which they don't agree
    pass


def report(gold, guess, groups):
    # groups contains a list of names for each message. A message may be in several groups, or in none.
    # TODO: a dictionary {name: (number right, number of messages)}, plus the entry "all"
    pass


def suspicious(texts, labels, least=3):
    # TODO: words (from words(...)) that occur in at least "least" texts, and always with the same label:
    # a list of (word, label, number of texts), sorted by the number (largest first), and then by the word
    pass


# ---- the demo ----
''' + DATA + '''
texts, labels = TRAIN["pos"] + TRAIN["neg"], ["pos"] * 16 + ["neg"] * 16
messages, first, second, gold, kinds = zip(*TEST)
groups = [k or ["plain"] for k in kinds]
if kappa(["a"], ["a"]) is not None:
    print("two people: kappa =", round(kappa(first, second), 2))
if disputed(["t"], ["a"], ["b"]) is not None:
    print("they disagree about:", " | ".join(t for t, _, _ in disputed(messages, first, second)))
if words("a") is not None and Opinion(texts, labels).score("good") is not None and report(["a"], ["a"], [[]]) is not None:
    for marking in (False, True):
        model = Opinion(texts, labels, marking)
        guess = [model.label(t) for t in messages]
        print("negation marked:" if marking else "single words:   ", "  ".join(f"{k} {r}/{n}" for k, (r, n) in report(gold, guess, groups).items()))
        print("   wrong:", " | ".join(t for t, g, p in zip(messages, gold, guess) if g != p))
if words("a") is not None and suspicious(["a"], ["pos"]) is not None:
    print("only ever with one label:", suspicious(texts, labels))
'''
M1 = r"""assert words('a') is not None, 'words returns nothing yet'
def _same(text, wanted):
    got = words(text)
    assert got == wanted.split(), f'for {text!r} you get {got}'
_same('The chai was Good!', 'the chai was good')
_same('Not good, very cold', 'not NOT_good very cold')
_same("The samosas weren't hot but the chai was", "the samosas weren't NOT_hot but the chai was")
_same('never had no sugar', 'never NOT_had no NOT_sugar')
_same('No. It was fine', 'no it was fine')
_X = ['good chai', 'good milk', 'cold chai', 'not good']
_Y = ['pos', 'pos', 'neg', 'neg']
_m = Opinion(_X, _Y)
assert _m.weight('good') is not None, 'weight returns nothing yet'
import math as _math
# words: pos = good chai good milk (4), neg = cold chai not NOT_good (4), vocabulary = 6
assert abs(_m.weight('good') - _math.log(3)) < 1e-9, 'good: (2 + 1) / (4 + 6) against (0 + 1) / (4 + 6)'
assert abs(_m.weight('NOT_good') + _math.log(2)) < 1e-9 and _m.weight('soup') == 0
assert _m.score('good soup') is not None, 'score returns nothing yet'
assert abs(_m.score('good soup') - _math.log(3)) < 1e-9 and _m.label('not good') == 'neg'
_m = Opinion(_X, _Y, marking=False)
assert abs(_m.weight('good') - _math.log(3 / 2)) < 1e-9, 'without marks, NOT_good counts as good'
_m = Opinion(['a', 'a', 'a', 'b'], ['pos', 'pos', 'pos', 'neg'])
assert abs(_m.score('zzz') - _math.log(3)) < 1e-9, 'for unknown words, only the prior is left'"""
M2 = r"""assert kappa(['a', 'b'], ['a', 'b']) is not None, 'kappa returns nothing yet'
_a = ['y'] * 60 + ['n'] * 40
_b = ['y'] * 45 + ['n'] * 15 + ['y'] * 10 + ['n'] * 30
assert abs(kappa(_a, _b) - 0.24 / 0.49) < 1e-9, 'this is the worked example: 0.75 observed, 0.51 by chance'
assert abs(kappa(['a', 'b', 'c'], ['a', 'b', 'c']) - 1) < 1e-9
assert abs(kappa(['a', 'a', 'b', 'b'], ['a', 'b', 'a', 'b'])) < 1e-9, 'like two coins: 0'
assert kappa(['a', 'b'], ['b', 'a']) < 0, 'worse than chance is negative'
assert kappa(['a', 'a'], ['a', 'a']) == 1.0, 'only one label, and always agreed: do not divide by 0'
assert abs(kappa(['a', 'a', 'b', 'c'], ['a', 'b', 'b', 'c']) - (0.75 - 5 / 16) / (11 / 16)) < 1e-9, 'three labels'
assert disputed(['t'], ['a'], ['b']) is not None, 'disputed returns nothing yet'
assert [tuple(x) for x in disputed(['one', 'two', 'three'], ['p', 'n', 'p'], ['p', 'p', 'n'])] == [('two', 'n', 'p'), ('three', 'p', 'n')]"""
M3 = r"""_r = report(['p', 'n', 'p', 'n'], ['p', 'p', 'p', 'n'], [['short'], ['short', 'hindi'], [], ['hindi']])
assert _r is not None, 'report returns nothing yet'
_r = {k: tuple(v) for k, v in _r.items()}
assert _r == {'all': (3, 4), 'short': (1, 2), 'hindi': (1, 2)}, f'got {_r}. A message may count in several groups, and once in all'
_T = ['Happy Diwali, good chai', 'Diwali tea', 'diwali diwali', 'good good good', 'bad chai', 'bad tea', 'bad', 'not good']
_L = ['pos'] * 4 + ['neg'] * 4
_s = suspicious(_T, _L)
assert _s is not None, 'suspicious returns nothing yet'
_s = [tuple(x) for x in _s]
assert _s == [('bad', 'neg', 3), ('diwali', 'pos', 3)], f'got {_s}. Count texts, and not occurrences'
assert [tuple(x) for x in suspicious(_T, _L, 2)] == [('bad', 'neg', 3), ('diwali', 'pos', 3), ('good', 'pos', 2)], 'NOT_good is a different word from good, and chai occurs with both labels'"""

write_chapter(MODULE, "tw-sentiment", SLUG, "Sentiment and Honest Labels", [
    ("sentiment analysis", "Recognising the opinion in a text: positive, negative or neutral."),
    ("aspect-based sentiment", "One opinion for each thing that's talked about: chai positive, service negative."),
    ("Cohen's kappa", "How much two people agree, beyond what chance alone would give. 1 is complete agreement, and 0 is chance.", r"\frac{p_o - p_e}{1 - p_e}"),
    ("slices", "Groups of the data that are judged separately, such as short messages or messages in Hindi."),
    ("error analysis", "Reading a random sample of mistakes, sorting them into groups, and counting, before deciding what to improve."),
    ("shortcut", "A sign that fits the label in the training data only by chance, and not because of what it means. Also called a spurious correlation."),
    ("weak label", "A label that wasn't given by a careful person for this purpose, such as the stars of a review."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, r"""
**Read the notes in the box,** and find out what the numbers don't tell you. The stall has 32 labelled messages for the training and 18 new ones, which two people have labelled independently. Afterwards, they talked about it and decided.

1. `words` and `Opinion`: a naive Bayes model that can deal with *not*.
2. `kappa` and `disputed`: how much do the two people agree, and where not?
3. `report` and `suspicious`: results by type of message, and words that look like a shortcut.

Then read the output line by line. Does marking the negation improve the total? Which messages are right now, and which ones are suddenly wrong? One word is suspicious although it says nothing about the chai: where does it come from, and which mistake does it cause? And finally: with a kappa like this, which accuracy could you honestly expect? (The 18 messages were chosen to be difficult.)""", STARTER, [
    ("The opinion", "Mark negations, and learn from counts.", M1), ("Two people", "Kappa, and the messages worth talking about.", M2), ("Looking closely", "Slices and suspicious words.", M3)]))
