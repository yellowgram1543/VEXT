"""
Generates B3.2 "Naive Bayes" (topics as in ISLP Ch. 4, written in our own words).

Run from the repo root:
    python3 scripts/content/classification/b3_2_naive_bayes.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "classification", "chapters", "02-naive-bayes.json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
close = math.isclose
spam, normal = 0.4 * 0.06 * 0.03, 0.6 * 0.01 * 0.01
assert close(spam, 0.00072) and close(normal, 0.00006) and round(spam / (spam + normal), 2) == 0.92
assert close(0.5 * 0.04 * 0.02, 0.0004) and close(0.0004 / (0.0004 + 0.0001), 0.8)      # fill-step
assert close((5 + 1) / (100 + 50), 0.04) and round(1 / 150, 4) == 0.0067                 # smoothing
assert 0.01**200 == 0.0
bell = lambda x, m, s: math.exp(-((x - m) ** 2) / (2 * s * s)) / (s * math.sqrt(2 * math.pi))
chai, coffee = bell(35, 50, 10), bell(35, 25, 5)
assert round(chai, 4) == 0.0130 and round(coffee, 4) == 0.0108 and round(chai / (chai + coffee), 2) == 0.55
assert 9 / 10 == 0.9 and round(9**3 / (9**3 + 1), 3) == 0.999                            # copied evidence
assert close(0.009 / 0.01, 0.9)
assert close(0.3 * 0.1 * 0.2, 0.006) and close(1 / (180 + 20), 0.005) and round(0.25 * 8 / (0.25 * 8 + 1), 3) == 0.667
assert close(math.log10(0.1 * 0.01 * 0.001), -6)
assert close(0.2 * 0.05, 0.01) and close((3 + 1) / (90 + 10), 0.04) and close(0.03 / 0.04, 0.75)
p1s, p1n = 0.2 * 0.05 * 0.001, 0.8 * 0.001 * 0.02                                        # r-p1
assert close(p1s, 1e-5) and close(p1n, 1.6e-5) and round(p1s / (p1s + p1n), 2) == 0.38

TRACE_CODE = """share_spam = {'free': 0.06, 'offer': 0.03}
share_normal = {'free': 0.01, 'offer': 0.01}
spam = 0.4
normal = 0.6
spam = spam * share_spam['free']
normal = normal * share_normal['free']
spam = spam * share_spam['offer']
normal = normal * share_normal['offer']
answer = round(spam / (spam + normal), 2)"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {x: (round(c, 7) if isinstance(c, float) else dict(c) if isinstance(c, dict) else c)
                                          for x, c in ns.items() if x != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[4]["vars"]["spam"] == 0.024 and TRACE[5]["vars"]["normal"] == 0.006 and TRACE[8]["vars"]["answer"] == 0.92
for step, note in zip(TRACE, [
        "How often each word occurs among all the words of the spam messages.",
        "The same for the normal messages.",
        "We start with the prior: 40% of all messages are spam.",
        "60% are normal.",
        "The word \"free\" pushes spam down only a little...",
        "...and normal much more. Now spam is ahead.",
        "The second word, in the same way.",
        "Spam is now 12 times as large.",
        "Divide by the sum, and you have a probability."]):
    step["note"] = note

CODE_LOG = """import math

# a message with n words. Each word: 2% in spam, 1% in normal messages
print('words   product spam   product normal    log spam   log normal   P(spam)')
for n in [5, 50, 150, 200, 1000]:
    spam, normal = 0.5 * 0.02 ** n, 0.5 * 0.01 ** n
    a, b = math.log(0.5) + n * math.log(0.02), math.log(0.5) + n * math.log(0.01)
    top = max(a, b)                      # subtract the largest: the softmax trick from B2.6
    p = math.exp(a - top) / (math.exp(a - top) + math.exp(b - top))
    print(f'{n:>5}   {spam:>12.1e}   {normal:>14.1e}   {a:>9.1f}   {b:>10.1f}   {p:.6f}')"""

CODE_COPY = """import math, random
random.seed(1)

# one honest feature: around +0.7 for class 1, and around -0.7 for class 0
data = []
for _ in range(5000):
    t = random.randint(0, 1)
    data.append((random.gauss(0.7 if t else -0.7, 1), t))

def bell(x, m):
    return math.exp(-(x - m) ** 2 / 2)

print('copies   accuracy   average confidence')
for copies in [1, 2, 5, 20]:
    right = confidence = 0
    for x, t in data:
        a, b = bell(x, 0.7) ** copies, bell(x, -0.7) ** copies   # naive: each copy counts as new evidence
        p = a / (a + b)
        right += (p > 0.5) == (t == 1)
        confidence += max(p, 1 - p)
    print(f'{copies:>6}   {right / len(data):>8.1%}   {confidence / len(data):>18.1%}')"""

OUT_LOG, OUT_COPY = run(CODE_LOG), run(CODE_COPY)
print(OUT_LOG, OUT_COPY, sep="\n")
_c = [[float(v.rstrip("%")) for v in r.split()] for r in OUT_COPY.split("\n")[1:]]
assert len({r[1] for r in _c}) == 1 and abs(_c[0][1] - _c[0][2]) < 1.5 and _c[-1][2] > 95
assert OUT_LOG.split("\n")[-1].split()[1] == "0.0e+00"

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import math
import re
from collections import Counter


def tokenize(text):
    # TODO: the list of all words in lower case. A word is a run of the characters a-z and 0-9.
    # "Win 50% NOW!" -> ["win", "50", "now"]
    pass


def train(messages, labels, alpha=1.0):
    # TODO: count, and return a dictionary with
    #   "classes":   the sorted list of classes
    #   "vocab":     the sorted list of all words in the training messages
    #   "log_prior": {class: log(share of the messages with this class)}
    #   "log_word":  {class: {word: log((count + alpha) / (words in this class + alpha * size of vocab))}}
    pass


def log_scores(model, text):
    # TODO: {class: log prior + the sum of the log shares of all words}.
    # A word that occurs twice counts twice. Skip words that aren't in the vocabulary.
    pass


def probabilities(model, text):
    # TODO: turn the log scores into probabilities. Subtract the largest score before math.exp.
    pass


def classify(model, text):
    # TODO: the class with the largest score
    pass


def telling_words(model, a, b, k):
    # TODO: the k words that speak most strongly for class a against class b
    # (largest log_word[a] - log_word[b]). With a tie, in alphabetical order.
    pass


def precision_recall(model, messages, labels, threshold):
    # TODO: flag a message if its probability of "spam" is at least threshold.
    # Return (precision, recall) for "spam". If nothing is flagged, the precision is 0.0.
    pass


SPAM = """WIN a free phone now, click here
Free offer only today: win 5000 rupees
Congratulations! You have won a prize, claim now
Cheap loan offer, no papers, click now
Claim your free gift card today
You are the lucky winner, call now to claim
Limited offer: 50% off all watches, buy now
Earn money fast from home, click here
Your prize is waiting, reply YES to win
Free entry: win a trip to Goa today
Buy one get one free, offer ends today
Lucky number! Claim 10000 rupees now"""
NORMAL = """Can you bring milk and ginger today
Are we meeting at the stall at five
The milk delivery is late today, call me
Please send me the photo of the menu
Happy birthday! See you in the evening
I will be home late, eat without me
Two chai and one samosa for the office please
Did you buy the sugar for tomorrow
My bus is late, start without me
Can I pay you for the chai tomorrow
The meeting is now at three, see you there
Thank you for the lovely evening"""
NEW = [("Click now to claim your free prize", "spam"), ("You win a cheap watch today", "spam"),
       ("Lucky offer: earn 5000 rupees fast", "spam"), ("Your gift card is waiting", "spam"),
       ("Is the chai free today", "normal"), ("Please buy milk for the evening", "normal"),
       ("Call me, I am late", "normal"), ("See you at the stall tomorrow", "normal")]
messages = SPAM.split("\\n") + NORMAL.split("\\n")
labels = ["spam"] * 12 + ["normal"] * 12
model = train(messages, labels)
if model is not None:
    for text, truth in NEW:
        p = probabilities(model, text)["spam"]
        print(f"{p:.3f}  {classify(model, text):<7} (truth: {truth})  {text}")
    print("speak for spam:  ", telling_words(model, "spam", "normal", 6))
    print("speak for normal:", telling_words(model, "normal", "spam", 6))
    for t in [0.5, 0.9]:
        print("threshold", t, "-> precision, recall:", precision_recall(model, *map(list, zip(*NEW)), t))
'''
SETUP = """import math
_m = ['Free free offer!', 'hi, meeting', 'meeting at noon', 'noon']
_l = ['spam', 'normal', 'normal', 'normal']
"""
M1_TESTS = SETUP + """assert tokenize('a') is not None, 'tokenize returns nothing yet'
assert tokenize('Win 50% NOW!') == ['win', '50', 'now'], 'lower case first, then runs of letters and digits'
_t = train(_m, _l)
assert _t is not None, 'train returns nothing yet'
assert list(_t['classes']) == ['normal', 'spam'] and list(_t['vocab']) == ['at', 'free', 'hi', 'meeting', 'noon', 'offer']
assert abs(_t['log_prior']['spam'] - math.log(1 / 4)) < 1e-12, 'the prior counts messages, not words'
assert abs(_t['log_word']['spam']['free'] - math.log(3 / 9)) < 1e-12, '(2 + 1) / (3 words + 6 words in the vocabulary)'
assert abs(_t['log_word']['spam']['meeting'] - math.log(1 / 9)) < 1e-12, 'a word that never occurred in spam still gets a small share'
assert abs(_t['log_word']['normal']['noon'] - math.log(3 / 12)) < 1e-12
assert abs(train(_m, _l, alpha=0.5)['log_word']['spam']['free'] - math.log(2.5 / 6)) < 1e-12, 'use alpha above and below'
for _c in _t['classes']:
    assert abs(sum(math.exp(v) for v in _t['log_word'][_c].values()) - 1) < 1e-9, 'the shares of a class must add up to 1'"""
M2_TESTS = SETUP + """_t = train(_m, _l)
_s = log_scores(_t, 'free meeting')
assert _s is not None, 'log_scores returns nothing yet'
assert abs(_s['spam'] - math.log(1 / 4 * 3 / 9 * 1 / 9)) < 1e-9 and abs(_s['normal'] - math.log(3 / 4 * 1 / 12 * 3 / 12)) < 1e-9, 'log prior + the logs of all words'
assert abs(log_scores(_t, 'free FREE')['spam'] - math.log(1 / 4 * 1 / 9)) < 1e-9, 'a word that occurs twice counts twice'
assert abs(log_scores(_t, 'free elephant')['spam'] - math.log(1 / 4 * 3 / 9)) < 1e-9, 'skip unknown words'
_p = probabilities(_t, 'offer')
assert _p is not None, 'probabilities returns nothing yet'
assert abs(_p['spam'] - 8 / 17) < 1e-9 and abs(sum(_p.values()) - 1) < 1e-9
_q = probabilities(_t, 'free ' * 2000)
assert _q['spam'] > 0.999 and abs(sum(_q.values()) - 1) < 1e-9, 'a long message: subtract the largest log score before math.exp'
assert classify(_t, 'free') == 'spam' and classify(_t, 'noon meeting') == 'normal' and classify(_t, 'elephant') == 'normal', 'without any known word, the prior decides'"""
M3_TESTS = SETUP + """_t = train(_m, _l)
_w = telling_words(_t, 'spam', 'normal', 2)
assert _w is not None, 'telling_words returns nothing yet'
assert _w == ['free', 'offer'], 'compare the shares in the two classes'
assert telling_words(_t, 'normal', 'spam', 3) == ['meeting', 'noon', 'at'], 'a tie: alphabetical order'
_u = train(['the the the win', 'the the the hi'], ['spam', 'normal'])
assert telling_words(_u, 'spam', 'normal', 1) == ['win'], 'a word that is frequent in both classes tells you nothing'
_n, _z = ['free', 'free offer', 'offer', 'noon'], ['spam', 'normal', 'spam', 'normal']
_r = precision_recall(_t, _n, _z, 0.5)
assert _r is not None, 'precision_recall returns nothing yet'
assert _r == (0.5, 0.5), 'flagged: "free" and "free offer". Precision: hits / flagged. Recall: hits / all spam'
assert precision_recall(_t, ['free', 'noon noon meeting'], ['spam', 'normal'], 0.5) == (1.0, 1.0), 'compare the probability of spam with the threshold'
_r = precision_recall(_t, _n, _z, 0.4)
assert abs(_r[0] - 2 / 3) < 1e-12 and _r[1] == 1
assert precision_recall(_t, _n, _z, 0.999) == (0.0, 0.0), 'nothing flagged: the precision is 0.0'"""
_ns = {}
_sol = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "02-naive-bayes.apply.py"), encoding="utf-8").read()
exec(_sol, _ns)
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)
_demo = run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index('SPAM = """'):])
print(_demo)

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "cl-naive-bayes",
    "slug": "02-naive-bayes",
    "title": "Naive Bayes",
    "glossary": [
        {"term": "naive Bayes", "definition": "A classifier that uses Bayes' rule and pretends that the features are independent within each class."},
        {"term": "prior", "definition": "How probable a class is before you've seen the example."},
        {"term": "likelihood", "definition": "How probable the observed features are, if the example belongs to a certain class."},
        {"term": "conditional independence", "definition": "Within one class, knowing one feature tells you nothing about another."},
        {"term": "bag of words", "definition": "A text as a mere list of word counts. The order is lost."},
        {"term": "smoothing", "definition": "Adding a small number to every count, so that no probability becomes 0."},
        {"term": "generative model", "definition": "A model that describes how the examples of each class come about, and not only the border between the classes."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Free Phone, Click Now",
                 "content": "Meena's phone buzzes all day. Orders from the office, a message from her sister, and in between: \"WIN a FREE phone now!!!\"\n\n\"I delete those without reading them,\" she says.\n\n\"How do you know what they are, if you don't read them?\" asks her niece.\n\n\"I see one word. *Free*. Who writes that to me? My customers don't. Then I see *win*, and then *click*. After three words, I'm sure.\"\n\nWithout noticing, Meena has asked the right question. Not \"what does this message mean?\", but \"**who usually writes words like these?**\" That's all **naive Bayes** does. It counts words, multiplies a few numbers, and has protected mailboxes from spam for decades."},
                {"id": "u-bayes", "type": "callout",
                 "data": {"variant": "definition", "label": "Bayes' rule as a classifier",
                          "body": "You know Bayes' rule from A5. For a class $c$ and the features $\\mathbf{x}$:\n\n$$P(c \\mid \\mathbf{x}) = \\frac{P(c)\\; P(\\mathbf{x} \\mid c)}{P(\\mathbf{x})}.$$\n\n- $P(c)$ is the **[[prior]]**: how frequent is this class at all?\n- $P(\\mathbf{x} \\mid c)$ is the **[[likelihood]]**: how typical would such an example be for this class?\n- $P(\\mathbf{x})$ is the same for all classes. So for the decision, you don't need it.\n\nThe recipe: compute prior times likelihood for each class, and take the largest result."}},
                {"id": "u-naive", "type": "callout",
                 "data": {"variant": "key-idea", "label": "The naive trick",
                          "body": "How often does *exactly this* message occur in spam? Probably never before. You can't count that.\n\nSo we pretend: within one class, the words appear independently of each other. This is called **[[conditional independence]]**. Then the likelihood becomes a simple product:\n\n$$P(\\mathbf{x} \\mid c) \\approx P(x_1 \\mid c) \\cdot P(x_2 \\mid c) \\cdots P(x_n \\mid c).$$\n\nNow you only need to know how frequent each *single* word is in each class. That can be counted!\n\nIt's obviously wrong. After \"click\", the word \"here\" is much more probable than usual. That's why the method is called **[[naive Bayes]]**. Surprisingly often, it works anyway."}},
                {"id": "u-we", "type": "worked-example", "title": "\"Free offer\": spam or not?",
                 "data": [
                     {"label": "Known", "content": "40% of the messages are spam. Among the words in spam, 6% are \"free\" and 3% are \"offer\". In normal messages, both make up 1%."},
                     {"label": "Score for spam", "content": "$0.4 \\cdot 0.06 \\cdot 0.03 = 0.00072$"},
                     {"label": "Score for normal", "content": "$0.6 \\cdot 0.01 \\cdot 0.01 = 0.00006$"},
                     {"label": "Compare", "content": "Spam is 12 times as large. As a probability: $\\frac{0.00072}{0.00072 + 0.00006} \\approx 0.92$."}],
                 "meta": {"insight": "The scores themselves are tiny and not important. Only their ratio counts."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: another message",
                 "data": {"steps": [
                     {"content": "Half of all messages are spam. A message has two words, with the shares $0.04$ and $0.02$ in spam."},
                     {"blank": True, "prompt": "The score for spam is $\\;?$", "format": "numeric", "answer": "0.0004", "tolerance": 0.000001},
                     {"content": "The score for normal is $0.0001$."},
                     {"blank": True, "prompt": "The probability of spam is $\\;?$", "format": "numeric", "answer": "0.8", "tolerance": 0.001}],
                     "explanation": "$0.5 \\cdot 0.04 \\cdot 0.02 = 0.0004$, and $\\frac{0.0004}{0.0004 + 0.0001} = 0.8$."}},
                {"id": "u-bow", "type": "callout",
                 "data": {"variant": "definition", "label": "Training means counting",
                          "body": "A text is treated as a **[[bag of words]]**: only the counts matter, and the order is lost. \"Dog bites man\" and \"man bites dog\" are the same.\n\n$$P(\\text{word} \\mid c) = \\frac{\\text{how often the word occurs in class } c}{\\text{number of all words in class } c}$$\n\nOne pass through the data, and you're done. No gradient, no learning rate, no epochs. A new message arrives? Add its words to the counts, and the model is up to date."}},
                {"id": "u-smooth", "type": "callout",
                 "data": {"variant": "theorem", "label": "One zero destroys everything",
                          "body": "A message says: \"Win a free prize, click now, namaste\". The word \"namaste\" has never occurred in spam. So its share is 0. And $0$ times anything is $0$: the message can't be spam, no matter what else it says!\n\nThe remedy is **[[smoothing]]**: add $\\alpha$ to every count, as if you had seen each word a little more often than you really did.\n\n$$P(\\text{word} \\mid c) = \\frac{\\text{count} + \\alpha}{\\text{all words in } c + \\alpha V}$$\n\n$V$ is the size of the vocabulary. With 100 words in spam, $V = 50$ and $\\alpha = 1$:\n\n- A word with the count 5 gets $\\frac{6}{150} = 0.04$ instead of $0.05$.\n- A word with the count 0 gets $\\frac{1}{150} \\approx 0.0067$ instead of 0.",
                          "proof": "Do the shares still add up to 1? Sum over all $V$ words: the counts give all words in $c$, and $\\alpha$ is added $V$ times. That's exactly the denominator. (By the way: it's a MAP estimate from B1.4, with a prior that considers all words equally probable.)"}},
                {"id": "u-viz-smooth", "type": "visualizer", "title": "How much should you smooth?",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 10, "label": "alpha"},
                     "y": {"min": 0, "max": 0.12, "label": "estimated share"},
                     "params": [{"name": "c", "min": 0, "max": 10, "step": 1, "value": 5, "label": "count of the word"},
                                {"name": "n", "min": 20, "max": 1000, "step": 20, "value": 100, "label": "all words in the class"}],
                     "functions": [{"expr": "(c + x)/(n + 50*x)", "label": "a word with this count", "color": PURPLE},
                                   {"expr": "x/(n + 50*x)", "label": "a word that never occurred", "color": ORANGE},
                                   {"expr": "0.02", "label": "all 50 words equally frequent", "color": GREY, "dashed": True}],
                     "instructions": "The vocabulary has 50 words. At alpha 0, the orange curve is 0: one such word would block the whole class. With a large alpha, all words move towards the dashed line, and the model forgets what it has counted. Now raise the number of words to 1000: with more data, smoothing has much less influence. Small values such as 0.1 to 1 are usual; choose it by cross-validation."}}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "A message has 200 words, each with a share of about $0.01$. You multiply all the shares in Python. What comes out?",
                 "data": {"options": ["A very small number", "Exactly 0.0", "An error message", "About 2"],
                          "answer": "Exactly 0.0.",
                          "explanation": "The true value is $10^{-400}$. But the smallest number that a normal computer number can hold is about $10^{-324}$. So the result is rounded to 0, for *every* class, and you can't compare anything any more."}},
                {"id": "u-log", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Add logarithms instead of multiplying",
                          "body": "You know the remedy from B1.4: the logarithm turns products into sums, and the largest stays the largest.\n\n$$\\text{score}(c) = \\log P(c) + \\sum_{\\text{words}} \\log P(\\text{word} \\mid c)$$\n\nInstead of $10^{-400}$, you now have $-921$. No problem at all. For the probabilities at the end, apply softmax to the scores (B2.6).\n\nAnd look at the formula once more: a starting value, plus one number for each word. That's a **linear** model! Naive Bayes draws the same kind of straight border as logistic regression. It only finds the weights in another way: by counting."}},
                {"id": "u-gauss", "type": "callout",
                 "data": {"variant": "definition", "label": "Numbers instead of words",
                          "body": "Age, price or temperature can't be counted like words. *Gaussian* naive Bayes assumes a bell curve for each feature in each class. Training means: compute the mean and the standard deviation.\n\nExample: chai drinkers are 50 years old on average (standard deviation 10), and coffee drinkers 25 (standard deviation 5). A 35-year-old comes in. Both drinks are equally popular. The heights of the bell curves:\n\n- Chai: $0.0130$.\n- Coffee: $0.0108$.\n\nChai wins with 55%, although 35 is closer to 25 than to 50! The ages of the coffee drinkers simply vary less: 10 years are two standard deviations for them, but 15 years are only one and a half for the others."}},
                {"id": "u-viz-gauss", "type": "visualizer", "title": "Two bells and a border",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 10, "max": 80, "label": "age"},
                     "y": {"min": 0, "max": 0.06, "label": "prior times height"},
                     "params": [{"name": "q", "min": 0.05, "max": 0.95, "step": 0.05, "value": 0.5, "label": "prior of chai"},
                                {"name": "s", "min": 5, "max": 20, "step": 1, "value": 10, "label": "standard deviation of chai"},
                                {"name": "a", "min": 10, "max": 80, "step": 1, "value": 35, "label": "age of the new customer"}],
                     "functions": [{"expr": "q*exp(0-(x-50)^2/(2*s^2))/(2.5066*s)", "label": "chai", "color": PURPLE},
                                   {"expr": "(1-q)*exp(0-(x-25)^2/50)/(2.5066*5)", "label": "coffee", "color": ORANGE}],
                     "points": [{"x": "a", "y": "q*exp(0-(a-50)^2/(2*s^2))/(2.5066*s)", "label": "chai", "color": PURPLE},
                                {"x": "a", "y": "(1-q)*exp(0-(a-25)^2/50)/(2.5066*5)", "label": "coffee", "color": ORANGE}],
                     "instructions": "The higher point wins. The border is where the two curves cross. Now lower the prior of chai: its curve shrinks, and the border moves to the right. The more frequent class gets a larger territory. Then change the standard deviation and watch what happens at 35."}}},
                {"id": "u-counter", "type": "counterexample", "title": "It's often right, and nearly always too sure",
                 "meta": {"misconception": "If naive Bayes says 99.9%, then it's wrong in only 1 of 1,000 cases.",
                          "correction": "Suppose one word speaks 9 to 1 for spam. That gives 90%. But spam often contains whole phrases such as \"click here now\", where the three words nearly always come together. Naive Bayes counts them as three *independent* pieces of evidence: $9 \\cdot 9 \\cdot 9 = 729$ to 1, so 99.9%. In truth, you've hardly learned more than from one word. The *decision* is usually still right, because both classes suffer in a similar way. But don't trust the *probability*. If you need it, calibrate it with validation data."}},
                {"id": "u-viz-copy", "type": "visualizer", "title": "The same evidence, counted again and again",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 8, "label": "how often the same evidence is counted"},
                     "y": {"min": 0, "max": 1.05, "label": "P(spam)"},
                     "params": [{"name": "r", "min": 0.2, "max": 10, "step": 0.1, "value": 9, "label": "evidence for spam: r to 1"},
                                {"name": "n", "min": 0, "max": 8, "step": 1, "value": 3, "label": "copies"}],
                     "functions": [{"expr": "r^x/(r^x + 1)", "label": "what naive Bayes says", "color": PURPLE},
                                   {"expr": "r/(r + 1)", "label": "the truth, if all are copies", "color": GREY, "dashed": True}],
                     "points": [{"x": "n", "y": "r^n/(r^n + 1)", "label": "you", "color": ORANGE}],
                     "instructions": "Even weak evidence of 2 to 1 becomes nearly certain if it's counted often enough. With $r$ below 1, it goes the other way. But one thing never changes: the side of 0.5. That's why the decision survives, and the probability doesn't."}}},
                {"id": "u-viz-thr", "type": "visualizer", "title": "When does a message go to the spam folder?",
                 "data": {"lens": "threshold-slider", "visualizerData": {
                     "scores": {"generate": {"nPos": 60, "nNeg": 90, "separation": 2.2, "seed": 4}}, "threshold": 0.5,
                     "show": ["histogram", "confusion", "metrics"]}}},
                {"id": "u-cost", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Two kinds of mistakes, two different prices",
                          "body": "An advertisement in the inbox is annoying. An order from the office in the spam folder costs Meena money. So the filter should only act when it's very sure: a high threshold, for high precision (B1.6).\n\nHere, the prior helps as well. It must fit the *real* mix. If you train with half spam and half normal messages, but only 5% of the real messages are spam, set the prior to $0.05$. In naive Bayes, that's a single number, and nothing has to be trained again."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "The scores (prior times likelihood) are $0.009$ for spam and $0.001$ for normal. What is the probability of spam?",
                          "format": "numeric", "answer": "0.9", "tolerance": 0.001,
                          "explanation": "$\\frac{0.009}{0.009 + 0.001} = 0.9$."}},
                {"id": "u-table", "type": "comparison", "title": "Which one, and when?",
                 "data": {"headers": ["", "Naive Bayes", "Logistic regression"],
                          "items": [["Training", "counting, one pass", "gradient descent"],
                                    ["Little data", "often better", "easily overfits"],
                                    ["Much data", "is usually overtaken", "usually better"],
                                    ["Features that say the same", "are counted twice", "share the weight"],
                                    ["Probabilities", "too extreme", "usually good"],
                                    ["New class or new data", "just add the counts", "train again"]]}},
                {"id": "u-pitfall-unknown", "type": "pitfall",
                 "meta": {"misconception": "A long normal text added to a spam message can't fool the filter, because the bad words are still there.",
                          "correction": "It can. Every normal word pulls the score a little towards \"normal\", and 200 of them outweigh five bad ones. Spammers have really done this, with paragraphs from novels. Filters react by using only the most telling words, and by looking at other things too: the sender, the links, and the time."}},
                {"id": "u-pitfall-leak", "type": "pitfall",
                 "meta": {"misconception": "The vocabulary is only a list of words, so I can build it from all messages, including the test data.",
                          "correction": "Then the model already knows which words will come, and smoothing uses a wrong $V$. In reality, there are always new words. Build the vocabulary from the training data only, and decide what to do with unknown words: the simplest way is to skip them."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Two ways to think about classes",
                 "content": "**Generative and discriminative.** Naive Bayes is a **[[generative model]]**: it describes how each class *produces* its examples, $P(\\mathbf{x} \\mid c)$. You could even let it write spam (very bad spam, without any order). Logistic regression is *discriminative*: it directly learns $P(c \\mid \\mathbf{x})$, and only cares about the border.\n\nAndrew Ng and Michael Jordan compared the two in 2001. Their result: with enough data, logistic regression is at least as good, because it doesn't need the wrong assumption. But naive Bayes gets close to its own best result with far fewer examples. So on small data, it can win.\n\n**Why the straight line?** For two classes, take the difference of the two log scores:\n\n$$\\log\\frac{P(\\text{spam} \\mid \\mathbf{x})}{P(\\text{normal} \\mid \\mathbf{x})} = b + \\sum_j x_j\\, w_j \\quad\\text{with}\\quad w_j = \\log\\frac{P(j \\mid \\text{spam})}{P(j \\mid \\text{normal})}.$$\n\n$x_j$ is the count of word $j$. That's exactly the form of logistic regression.\n\nIn Gaussian naive Bayes, the border is only straight if the standard deviations are the same in all classes. Otherwise it's curved, as in our age example.\n\n**Variants.** *Multinomial* counts how often each word occurs (as here). *Bernoulli* only asks whether it occurs, but also uses the words that are *missing*. That can help with short texts.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**Spam filters.** In the early 2000s, naive Bayes made spam bearable. Before that, people wrote rules by hand, and spammers simply changed a word. Today's filters use much more, but the idea of learning from what users mark as spam has stayed.\n\n**The baseline for text.** Sorting support tickets, recognising the language of a text, judging reviews: naive Bayes is trained in seconds. If a large neural network is only 1% better, you should ask whether it's worth the price.\n\n**Learning on the go.** If data arrives without a pause, you just update the counts. In scikit-learn, this is `partial_fit`.\n\n**Few examples.** With 30 labelled texts per class, a simple model with strong assumptions often beats a flexible one. That's the balance of bias and variance again (B1.3).\n\n**Thinking in evidence.** \"How much more probable is this observation under A than under B?\" This question helps you far beyond spam."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "Naive Bayes asks which class would most probably produce this example.",
                     "Score = prior times the product of the single likelihoods.",
                     "The naive part: within a class, the features count as independent.",
                     "Training is counting (or a mean and a standard deviation for numbers).",
                     "Smoothing prevents a single unseen word from blocking a class.",
                     "Compute with logarithms, or long texts become exactly 0.",
                     "The decisions are often good, but the probabilities are too extreme."],
                     "formulas": ["P(c \\mid \\mathbf{x}) \\propto P(c)\\prod_j P(x_j \\mid c)",
                                  "\\frac{\\text{count} + \\alpha}{n_c + \\alpha V}",
                                  "\\log P(c) + \\sum_j \\log P(x_j \\mid c)",
                                  "p = \\frac{s_1}{s_1 + s_2}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Word by word",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 4, "variable": "spam", "answer": "0.024"},
                                      {"atStep": 5, "variable": "normal", "answer": "0.006"}]}},
                {"id": "r-code-log", "type": "runnable-code", "title": "When a computer runs out of small numbers",
                 "data": {"code": CODE_LOG, "editable": True, "packages": [], "expectedOutput": OUT_LOG}},
                {"id": "r-code-copy", "type": "runnable-code", "title": "Not more right, only more sure",
                 "data": {"code": CODE_COPY, "editable": True, "packages": [], "expectedOutput": OUT_COPY}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["In the training data, \"prize\" occurs 30 times in spam and never in normal messages.",
                                    "So its share in normal messages is estimated as 0.",
                                    "A share of 0 means that a normal message can never contain this word.",
                                    "So every message with \"prize\" is certainly spam."],
                          "errorLine": 2,
                          "explanation": "\"Never seen\" isn't \"impossible\". A customer could write \"my daughter won a prize at school\". With smoothing, the word is strong evidence for spam, but other words can still win against it."}},
                {"id": "r-matching", "type": "matching", "title": "Match the problem to the remedy",
                 "data": {"left": ["A word never occurred in one class", "All scores are exactly 0", "The features are ages and prices", "The probabilities are too extreme", "Real life has much less spam than the training data"],
                          "right": ["Smoothing", "Add logarithms", "Gaussian naive Bayes", "Calibrate with validation data", "Change the prior"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Five small remedies, and none of them needs a new training run with gradient descent."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "What's naive about naive Bayes?", "back": "It treats the features as independent within each class."},
                     {"front": "Score of a class", "back": "Prior times the product of the likelihoods."},
                     {"front": "Share of a word with smoothing", "back": "$\\frac{\\text{count} + \\alpha}{n_c + \\alpha V}$"},
                     {"front": "Why logarithms?", "back": "A product of many small numbers is rounded to 0."},
                     {"front": "Bag of words", "back": "Only the counts of the words, without their order."},
                     {"front": "What does training mean here?", "back": "Counting. For numbers: a mean and a standard deviation for each class."},
                     {"front": "Can you trust its 99.9%?", "back": "The decision often, the number rarely."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain why naive Bayes often decides correctly, although its basic assumption is wrong.",
                          "minChars": 80,
                          "modelAnswer": "For the decision, only the order of the scores matters, and not their exact size. If related words are counted several times, the score gets too extreme, but usually on the correct side. In addition, the simple assumption means that only few numbers have to be estimated, so they're reliable even with little data. A small systematic mistake is often better than a large random one.",
                          "rubric": ["Only the largest score matters, not its exact value", "Double counting exaggerates, but usually on the right side", "Few parameters: little variance"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "20% of the messages are spam. A message contains \"win\" (5% in spam, 0.1% in normal messages) and \"meeting\" (0.1% in spam, 2% in normal messages). Is it spam? With what probability?",
                 "solution": "Spam: $0.2 \\cdot 0.05 \\cdot 0.001 = 0.00001$. Normal: $0.8 \\cdot 0.001 \\cdot 0.02 = 0.000016$. So normal wins, and the probability of spam is $\\frac{10}{26} \\approx 0.38$. \"Win\" speaks 50 to 1 for spam and \"meeting\" 20 to 1 against it. Together, that's 2.5 to 1 for spam, but the prior of 1 to 4 turns it around."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "Your filter was trained on English messages. Now more and more customers write in Hindi with Latin letters. What happens, and what can you do?",
                 "solution": "Nearly all words are unknown and are skipped. Then only the prior decides, and every message gets the same class. If a few known words are left, they get all the influence. Remedies: collect and label messages in the new style (even a few help, because training is only counting), use groups of 3 or 4 letters instead of whole words, and watch how large the share of unknown words is. If it rises, that's a warning sign."},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "You want to estimate $P(\\mathbf{x} \\mid c)$ for 30 features with yes/no values *without* the naive assumption. How many combinations are there? And how many numbers does naive Bayes need per class?",
                 "solution": "$2^{30}$, more than a billion combinations, for each class. Even with millions of examples, nearly all of them would never occur. Naive Bayes needs 30 numbers per class: the share of \"yes\" for each feature. That's the reason for the assumption. It's not true, but without it, there would be nothing to count."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "The prior of spam is $0.3$. The two words of a message have the shares $0.1$ and $0.2$ in spam. What is the score for spam?",
                     "answer": "0.006", "tolerance": 0.00001, "hint": "Multiply all three."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "A word never occurs in the 180 words of the spam messages. The vocabulary has 20 words. What share does it get with smoothing, $\\alpha = 1$?",
                     "answer": "0.005", "tolerance": 0.00001, "hint": "$\\frac{0 + 1}{180 + 20}$"},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "20% of all messages are spam. A word is 8 times as frequent in spam as in normal messages. What is the probability of spam for a message with only this word? (3 decimals)",
                     "answer": "0.667", "tolerance": 0.001, "hint": "The scores behave like $0.2 \\cdot 8$ and $0.8 \\cdot 1$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "The prior is $0.1$, and two words have the shares $0.01$ and $0.001$. What is the logarithm **to base 10** of the score?",
                     "answer": "-6", "tolerance": 0.001, "hint": "Add the exponents: $-1$, $-2$ and $-3$."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "A naive Bayes model has 3 classes and a vocabulary of 5,000 words. How many word shares does it store?",
                     "answer": "15000", "tolerance": 0.5, "hint": "One per word and class."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `shares(words, vocab, alpha)`: a dictionary with the smoothed share of every word in `vocab`. `words` is the list of all words of one class. Round to 3 decimals.",
                     "initialCode": "def shares(words, vocab, alpha):\n    # TODO\n    pass\n\nprint(shares(['free', 'win', 'free'], ['free', 'hi', 'win'], 1))",
                     "solution": "def shares(words, vocab, alpha):\n    total = len(words) + alpha * len(vocab)\n    return {w: round((words.count(w) + alpha) / total, 3) for w in vocab}\n\nprint(shares(['free', 'win', 'free'], ['free', 'hi', 'win'], 1))",
                     "expected": "{'free': 0.5, 'hi': 0.167, 'win': 0.333}",
                     "tests": "assert shares(['free', 'win', 'free'], ['free', 'hi', 'win'], 1) == {'free': 0.5, 'hi': 0.167, 'win': 0.333}\nassert shares(['a', 'a', 'b'], ['a', 'b'], 0) == {'a': 0.667, 'b': 0.333}, 'alpha = 0: the plain shares'\nassert shares(['a'], ['a', 'b'], 0.5) == {'a': 0.75, 'b': 0.25}, 'alpha belongs above and, times the size of the vocabulary, below'",
                     "hints": ["`words.count(w)` counts one word."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `gaussian_class(x, stats)`: `stats` maps each class to `(prior, mean, std)`. Return the class with the largest prior times bell curve.",
                     "initialCode": "import math\n\ndef gaussian_class(x, stats):\n    # TODO\n    pass\n\nstats = {'chai': (0.5, 50, 10), 'coffee': (0.5, 25, 5)}\nprint(gaussian_class(35, stats), gaussian_class(30, stats))",
                     "solution": "import math\n\ndef gaussian_class(x, stats):\n    def score(c):\n        prior, mean, std = stats[c]\n        return prior * math.exp(-(x - mean) ** 2 / (2 * std ** 2)) / std\n    return max(stats, key=score)\n\nstats = {'chai': (0.5, 50, 10), 'coffee': (0.5, 25, 5)}\nprint(gaussian_class(35, stats), gaussian_class(30, stats))",
                     "expected": "chai coffee",
                     "tests": "_s = {'chai': (0.5, 50, 10), 'coffee': (0.5, 25, 5)}\nassert gaussian_class(35, _s) == 'chai' and gaussian_class(30, _s) == 'coffee'\nassert gaussian_class(35, {'chai': (0.1, 50, 10), 'coffee': (0.9, 25, 5)}) == 'coffee', 'use the prior'\nassert gaussian_class(0, {'wide': (0.5, 0, 10), 'narrow': (0.5, 0, 1)}) == 'narrow', 'a narrow bell is higher: divide by std'",
                     "hints": ["The factor $\\frac{1}{\\sqrt{2\\pi}}$ is the same for all classes. The factor $\\frac{1}{\\sigma}$ isn't."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "What does the word \"naive\" refer to?",
                     "options": ["The method has no parameters", "The features are treated as independent within each class", "The prior is always 50%", "The method can't learn from data"], "correctAnswer": 1,
                     "explanation": "This assumption is almost never true, but it makes counting possible."},
                    {"id": "pcon-2", "question": "You raise $\\alpha$ from 1 to 1,000,000. What happens?",
                     "options": ["The model learns the training data by heart", "Nothing", "Rare words get the share 0", "All words get nearly the same share, and practically only the prior decides"], "correctAnswer": 3,
                     "explanation": "The invented counts outweigh the real ones. That's extreme underfitting."},
                    {"id": "pcon-3", "question": "By mistake, a feature is in the data twice. Which model suffers more?",
                     "options": ["Naive Bayes: it counts the evidence twice", "Logistic regression: it can't be trained any more", "Both equally", "Neither"], "correctAnswer": 0,
                     "explanation": "Logistic regression can simply share the weight between the two copies."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements about naive Bayes are true? Select all.",
             "options": ["Training mainly means counting", "It uses the order of the words", "Smoothing prevents shares of 0", "Its probabilities are always reliable", "It works with more than two classes"],
             "correctAnswer": [0, 2, 4],
             "explanation": "A bag of words has no order, and because of double counting, the probabilities are often too extreme."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "The prior of a class is $0.2$. The only word of a message has the share $0.05$ in this class. What is the score of the class?",
             "correctAnswer": "0.01", "tolerance": 0.0001,
             "explanation": "$0.2 \\cdot 0.05 = 0.01$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "Naive Bayes is only useful if the features really are independent.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: they hardly ever are. The decision is often right anyway, because only the largest score matters."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "A word occurs 3 times among the 90 words of a class. The vocabulary has 10 words. What is its share with smoothing, $\\alpha = 1$?",
             "correctAnswer": "0.04", "tolerance": 0.0001,
             "explanation": "$\\frac{3 + 1}{90 + 10} = 0.04$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "Why do we add logarithms instead of multiplying the shares?",
             "options": ["It makes the model more accurate on short texts", "Because probabilities may not be multiplied", "To make the words independent", "A product of hundreds of small numbers would be rounded to 0"], "correctAnswer": 3,
             "explanation": "Mathematically, the decision is the same. Numerically, only the sum works."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "The scores are $0.03$ for spam and $0.01$ for normal. What is the probability of spam?",
             "correctAnswer": "0.75", "tolerance": 0.001,
             "explanation": "$\\frac{0.03}{0.04} = 0.75$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "For some messages, this code crashes with \"math domain error\". Why?",
             "code": "score = math.log(prior)\nfor w in words:\n    score += math.log(count[c][w] / total[c])",
             "options": ["The prior is too large", "A word has the count 0 in this class, and `log(0)` doesn't exist; add smoothing", "The words must be sorted", "`total[c]` must be a logarithm too"], "correctAnswer": 1,
             "explanation": "`(count + alpha) / (total + alpha * V)` is never 0."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "You trained with 50% spam, and the filter works well. In real life, only 2% of the messages are spam, and now many normal messages land in the spam folder. What's the simplest remedy?",
             "options": ["Collect ten times more data", "Remove the smoothing", "Set the prior to the real share of spam", "Use longer messages"], "correctAnswer": 2,
             "explanation": "The shares of the words within the classes are still right. Only the mix has changed, and that's one number."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps of a naive Bayes spam filter.",
             "items": ["Add the log prior and the log shares of the words of a new message", "Split the training messages into words", "Choose the class with the largest score", "Count the words per class and smooth"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Split, count, add, decide."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"How does naive Bayes work, and why does it work although its assumption is wrong?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Bayes' rule: choose the class with the largest prior times likelihood, where the likelihood is a product over the features (independent within each class)",
                               "Training is counting with smoothing, and the computation uses logarithms",
                               "Only the order of the scores matters for the decision, and few parameters mean low variance; but the probabilities are too extreme"],
             "explanation": "The rule, the practice, and why it works."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Protect Meena's phone.** Build a complete spam filter, only with Python's own tools. It learns from 24 messages, in less than a moment.\n\n1. `tokenize` and `train`: split into words, count, smooth.\n2. `log_scores`, `probabilities` and `classify`: judge a new message, even a very long one.\n3. `telling_words` and `precision_recall`: look inside the filter, and measure it.\n\nThen look at the probability for \"Is the chai free today\". Which word makes the filter doubt, and which ones save the message? With so few training messages, some of the \"telling\" words are there only by chance. Which ones would you not trust?",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Count", "description": "Words, priors and smoothed shares.", "tests": M1_TESTS},
                {"id": "m2", "title": "Judge", "description": "Scores and probabilities without rounding to 0.", "tests": M2_TESTS},
                {"id": "m3", "title": "Look inside", "description": "Telling words, precision and recall.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], _q["id"]

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
