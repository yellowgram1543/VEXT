"""
Generates A5.2 "Sum Rule, Product Rule and Bayes' Theorem" (MML 6.3, written in our own words).

Run from the repo root:
    python3 scripts/content/probability/a5_2_sum_product_bayes.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os
from fractions import Fraction as Fr

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "probability", "chapters", "02-sum-product-bayes.json")

PURPLE, ORANGE, GREY = "#7B287D", "#E07A5F", "#94A3B8"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def bayes(prior, like, other):
    """P(H | E) from P(H), P(E | H) and P(E | not H)."""
    return prior * like / (prior * like + (1 - prior) * other)


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked, with exact fractions)
# ---------------------------------------------------------------------------
# Meena's notebook: 200 orders, weather x samosa
RS, RN, DS, DN = 60, 20, 30, 90
N = RS + RN + DS + DN
assert N == 200 and RS + RN == 80 and DS + DN == 120 and RS + DS == 90 and RN + DN == 110
pR, pS, pRS = Fr(80, N), Fr(90, N), Fr(RS, N)
pS_R, pS_D, pR_S = Fr(RS, 80), Fr(DS, 120), Fr(RS, 90)
assert (pR, pS, pRS) == (Fr(4, 10), Fr(45, 100), Fr(3, 10))
assert (Fr(RN, N), Fr(DS, N), Fr(DN, N)) == (Fr(1, 10), Fr(15, 100), Fr(45, 100))
assert (pS_R, pS_D, pR_S) == (Fr(3, 4), Fr(1, 4), Fr(2, 3))
assert pS_R * pR == pRS == pR_S * pS                       # product rule, both ways
assert pS_R * pR + pS_D * (1 - pR) == pS                   # sum rule with weights
assert (pS_R + pS_D) / 2 == Fr(1, 2) != pS                 # the unweighted average is wrong
assert pR * pS == Fr(18, 100) != pRS                       # not independent
assert bayes(pR, pS_R, pS_D) == pR_S and round(float(pR_S), 3) == 0.667
# Screening test: 1% / 95% / 5%, in 10,000 people
T1 = bayes(Fr(1, 100), Fr(95, 100), Fr(5, 100))
assert 10000 * Fr(1, 100) == 100 and 100 * Fr(95, 100) == 95 and 9900 * Fr(5, 100) == 495
assert T1 == Fr(95, 590) and round(float(T1), 3) == 0.161
T2 = bayes(T1, Fr(95, 100), Fr(5, 100))
assert round(float(T2), 3) == 0.785
# odds form
LR = Fr(95, 100) / Fr(5, 100)
assert LR == 19 and Fr(1, 99) * LR == Fr(19, 99) and Fr(19, 99) / (1 + Fr(19, 99)) == T1
assert round(float(Fr(361, 99)), 2) == 3.65 and Fr(361, 99) / (1 + Fr(361, 99)) == T2
# log-odds form = sigmoid
assert math.isclose(1 / (1 + math.exp(-(math.log(19) + math.log(1 / 99)))), float(T1))
# case study: classifier trained on balanced data says 0.9, deployed at a 1% base rate
assert Fr(9, 10) / Fr(1, 10) == 9 and 9 * Fr(1, 99) == Fr(1, 11) and Fr(1, 11) / (1 + Fr(1, 11)) == Fr(1, 12)
assert round(1 / 12, 3) == 0.083
# practice: milk suppliers
SOUR = Fr(5, 10) * Fr(2, 100) + Fr(3, 10) * Fr(3, 100) + Fr(2, 10) * Fr(8, 100)
assert SOUR == Fr(35, 1000) and Fr(2, 10) * Fr(8, 100) / SOUR == Fr(16, 35) and round(16 / 35, 3) == 0.457
assert Fr(3, 10) * Fr(1, 2) == Fr(15, 100)
assert Fr(9, 10) / Fr(15, 100) == 6 and Fr(1, 4) * 6 == Fr(3, 2) and Fr(3, 2) / (1 + Fr(3, 2)) == Fr(6, 10)
# Monty Hall: pick door 1, host opens door 3
MH = [Fr(1, 3) * x for x in (Fr(1, 2), Fr(1), Fr(0))]
assert [x / sum(MH) for x in MH] == [Fr(1, 3), Fr(2, 3), 0] and sum(MH) == Fr(1, 2)
# r-p1: note checker
assert bayes(Fr(2, 100), Fr(1), Fr(2, 100)) == Fr(100, 198) and round(100 / 198, 3) == 0.505
# quiz
assert Fr(1, 2) * Fr(4, 10) + Fr(1, 2) * Fr(2, 10) == Fr(3, 10)
assert bayes(Fr(1, 2), Fr(4, 10), Fr(2, 10)) == Fr(2, 3)
assert bayes(Fr(1, 10), Fr(8, 10), Fr(2, 10)) == Fr(4, 13) and round(4 / 13, 3) == 0.308
# q7: the debugging snippet returns 0.95 * 0.01 / 0.95 = the prior
assert Fr(95, 100) * Fr(1, 100) / Fr(95, 100) == Fr(1, 100)
# q8: 1 in 1000 fraud, 99% / 1%
assert round(float(bayes(Fr(1, 1000), Fr(99, 100), Fr(1, 100))), 2) == 0.09

TRACE_CODE = """spam, ham = 40, 160
flagged_spam, flagged_ham = 36, 12
flagged = flagged_spam + flagged_ham
p_flag_given_spam = flagged_spam / spam
p_spam_given_flag = flagged_spam / flagged"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": dict(ns)})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[2]["vars"]["flagged"] == 48
assert TRACE[3]["vars"]["p_flag_given_spam"] == 0.9 and TRACE[4]["vars"]["p_spam_given_flag"] == 0.75
TRACE[0]["note"] = "200 messages: 40 spam, 160 normal."
TRACE[1]["note"] = "The filter flags 36 of the spam messages and 12 of the normal ones."
TRACE[2]["note"] = "Sum rule with counts: a flagged message is either spam or normal."
TRACE[3]["note"] = "Condition on spam: divide by the 40 spam messages. ML calls this the filter's recall."
TRACE[4]["note"] = "Condition on flagged: same numerator, different denominator (48). ML calls this precision."

CODE_TABLE = """import numpy as np

# rows: rain, dry     columns: samosa, no samosa
counts = np.array([[60, 20],
                   [30, 90]])
joint = counts / counts.sum()
print('joint table:')
print(joint)

p_weather = joint.sum(axis=1)          # sum rule: add up each row
p_samosa = joint.sum(axis=0)           # sum rule: add up each column
print('P(rain), P(dry)    =', p_weather)
print('P(samosa), P(none) =', p_samosa)

s_given_w = joint / p_weather[:, None]  # divide each row by its total
w_given_s = joint / p_samosa            # divide each column by its total
print('P(samosa | rain) =', round(float(s_given_w[0, 0]), 3))
print('P(rain | samosa) =', round(float(w_given_s[0, 0]), 3))

flipped = s_given_w[0, 0] * p_weather[0] / p_samosa[0]
print('Bayes gives the same:', bool(np.isclose(flipped, w_given_s[0, 0])))"""

CODE_TEST = """def bayes(prior, like, false_pos):
    true_part = prior * like
    false_part = (1 - prior) * false_pos
    return true_part / (true_part + false_part)

print('Same test (95% sensitivity, 5% false positives), different base rates:')
for prior in [0.001, 0.01, 0.1, 0.5]:
    print(f'  prior {prior:<5} -> posterior {bayes(prior, 0.95, 0.05):.3f}')

print('Start at 1% and test positive again and again:')
belief = 0.01
for test in range(1, 5):
    belief = bayes(belief, 0.95, 0.05)     # yesterday's posterior is today's prior
    print(f'  after positive test {test}: {belief:.3f}')"""

OUT_TABLE, OUT_TEST = run(CODE_TABLE), run(CODE_TEST)
assert "P(samosa | rain) = 0.75" in OUT_TABLE and "P(rain | samosa) = 0.667" in OUT_TABLE and "same: True" in OUT_TABLE
assert "prior 0.01  -> posterior 0.161" in OUT_TEST and "prior 0.001 -> posterior 0.019" in OUT_TEST
assert "positive test 2: 0.785" in OUT_TEST and "positive test 3: 0.986" in OUT_TEST

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import re

MESSAGES = [
    "Win a FREE phone now",
    "free free free recharge click now",
    "Claim your prize and win cash",
    "You win a free holiday",
    "Two masala chai for table four please",
    "Is the stall open now",
    "Please keep the window seat for us",
    "Can I get free sugar with the chai",
    "Running late, save one chai",
    "Thanks, the samosa was great",
]
LABELS = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]      # 1 = spam, 0 = normal


def tokenize(message):
    """The set of lowercase words in a message (given)."""
    return set(re.findall(r"[a-z']+", message.lower()))


def word_likelihoods(messages, labels, word, alpha=1):
    # TODO: return (P(word | spam), P(word | normal)).
    # For each class: (messages of that class containing the word + alpha)
    #                 / (messages of that class + 2 * alpha)
    pass


def bayes_update(prior, p_spam, p_ham):
    # TODO: P(spam | evidence) from P(spam), P(evidence | spam), P(evidence | normal)
    pass


def spam_score(messages, labels, word, prior=None):
    # TODO: P(spam | word). If prior is None, use the fraction of spam in labels.
    pass


def score_words(messages, labels, words, prior=None):
    # TODO: update the belief once per word: each posterior becomes the next prior
    pass


for w in ["free", "win", "chai"]:
    print(w, word_likelihoods(MESSAGES, LABELS, w), spam_score(MESSAGES, LABELS, w))
'''
_ns = {}
exec(APPLY_STARTER.split("def word_likelihoods")[0], _ns)
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "02-sum-product-bayes.apply.py")
exec(open(SRC, encoding="utf-8").read(), _ns)
MSG, LAB = _ns["MESSAGES"], _ns["LABELS"]

DATA_CODE = f"""_msgs = {json.dumps(MSG)}
_labs = {LAB}"""

M1_TESTS = DATA_CODE + """
_r = word_likelihoods(_msgs, _labs, 'free')
assert _r is not None, 'word_likelihoods returns nothing yet'
_s, _h = _r
assert abs(_s - 4/6) < 1e-12, 'free is in 3 of the 4 spam messages: (3 + 1) / (4 + 2). Count messages, not repeats, and ignore upper/lower case'
assert abs(_h - 2/8) < 1e-12, 'free is in 1 of the 6 normal messages: (1 + 1) / (6 + 2)'
_s, _h = word_likelihoods(_msgs, _labs, 'win')
assert abs(_s - 4/6) < 1e-12 and abs(_h - 1/8) < 1e-12, 'whole words only: "window" does not contain the word "win"'
assert word_likelihoods(_msgs, _labs, 'WIN') == word_likelihoods(_msgs, _labs, 'win'), 'lowercase the word you look up too'
_s, _h = word_likelihoods(_msgs, _labs, 'free', alpha=0)
assert abs(_s - 3/4) < 1e-12 and abs(_h - 1/6) < 1e-12, 'alpha = 0 gives the plain fractions'"""

M2_TESTS = DATA_CODE + """
_p = bayes_update(0.01, 0.95, 0.05)
assert _p is not None, 'bayes_update returns nothing yet'
assert abs(_p - 95/590) < 1e-12, 'the screening-test numbers from the lesson must give about 0.161'
assert abs(bayes_update(0.3, 0.2, 0.2) - 0.3) < 1e-12, 'evidence equally likely either way must not move the prior'
_f = spam_score(_msgs, _labs, 'free')
assert abs(_f - 0.64) < 1e-12, 'P(spam | free) = 0.4 * 2/3 / (0.4 * 2/3 + 0.6 * 1/4). Did you return the likelihood, or forget the prior?'
assert abs(spam_score(_msgs, _labs, 'chai') - 2/11) < 1e-12
assert abs(spam_score(_msgs, _labs, 'free', prior=0.5) - 8/11) < 1e-12, 'use the prior that was passed in'
assert spam_score(_msgs, _labs, 'free', prior=0.0) == 0, 'prior = 0.0 is a real prior: test "prior is None", not "if prior"'"""

M3_TESTS = DATA_CODE + """
_b = score_words(_msgs, _labs, [])
assert _b is not None, 'score_words returns nothing yet'
assert abs(_b - 0.4) < 1e-12, 'no evidence: the belief stays at the prior'
assert abs(score_words(_msgs, _labs, ['free']) - spam_score(_msgs, _labs, 'free')) < 1e-12
_two = score_words(_msgs, _labs, ['free', 'win'])
assert abs(_two - 256/283) < 1e-12, 'the second update must start from the first posterior, not from the original prior'
assert abs(_two - score_words(_msgs, _labs, ['win', 'free'])) < 1e-12, 'the order of the evidence must not matter'
assert score_words(_msgs, _labs, ['free', 'chai']) < spam_score(_msgs, _labs, 'free'), 'chai is evidence against spam'
_many = score_words(_msgs, _labs, ['free'] * 2000)
assert 0.999 < _many <= 1, 'normalise after every word; multiplying 2000 raw probabilities underflows to 0'"""

for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)
SCORES = {w: _ns["spam_score"](MSG, LAB, w) for w in ("free", "win", "chai")}
assert {w: round(s, 2) for w, s in SCORES.items()} == {"free": 0.64, "win": 0.78, "chai": 0.18}

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "pr-rules-bayes",
    "slug": "02-sum-product-bayes",
    "title": "Sum Rule, Product Rule and Bayes' Theorem",
    "glossary": [
        {"term": "joint probability", "definition": "The probability that two things are both true, written $P(A, B)$ or $P(A \\cap B)$."},
        {"term": "marginal probability", "definition": "The probability of one event on its own, found by adding the joint probabilities over everything else. The name comes from totals written in the margin of a table."},
        {"term": "conditional probability", "definition": "The probability of $A$ once we know $B$ happened: $P(A \\mid B) = P(A, B) / P(B)$. Only the outcomes inside $B$ count."},
        {"term": "sum rule", "definition": "Add joint probabilities over all cases of the other variable to get a marginal: $P(B) = \\sum_i P(B, A_i)$. Also called marginalisation."},
        {"term": "product rule", "definition": "A joint probability is a conditional times a marginal: $P(A, B) = P(A \\mid B)\\,P(B) = P(B \\mid A)\\,P(A)$."},
        {"term": "partition", "definition": "A set of events that don't overlap and together cover the whole sample space, so exactly one of them happens."},
        {"term": "independent events", "definition": "Events where knowing one doesn't change the probability of the other: $P(A \\mid B) = P(A)$, or equally $P(A, B) = P(A)\\,P(B)$."},
        {"term": "conditional independence", "definition": "$A$ and $B$ are independent once $C$ is known: $P(A, B \\mid C) = P(A \\mid C)\\,P(B \\mid C)$. The key assumption of naive Bayes."},
        {"term": "Bayes' theorem", "definition": "The rule that flips a conditional: $P(H \\mid E) = P(E \\mid H)\\,P(H) / P(E)$."},
        {"term": "prior", "definition": "$P(H)$: how probable the hypothesis was before seeing the evidence."},
        {"term": "likelihood", "definition": "$P(E \\mid H)$ read as a function of $H$: how well each hypothesis explains the evidence. It doesn't have to sum to 1 over hypotheses."},
        {"term": "evidence", "definition": "$P(E)$, the denominator of Bayes' theorem: the total probability of what was observed, over all hypotheses. It makes the posteriors sum to 1."},
        {"term": "posterior", "definition": "$P(H \\mid E)$: how probable the hypothesis is after seeing the evidence."},
        {"term": "base-rate fallacy", "definition": "Judging $P(H \\mid E)$ from the evidence alone and ignoring how rare or common $H$ was to begin with."},
        {"term": "likelihood ratio", "definition": "$P(E \\mid H) / P(E \\mid \\neg H)$: how many times more probable the evidence is if $H$ is true. It multiplies the prior odds."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Does Rain Sell Samosas?",
                 "content": "Meena keeps a notebook at her chai stall. For 200 orders she wrote down two things: was it raining, and did the customer add a samosa?\n\nHer nephew asks two questions. *\"When it rains, how often do people buy a samosa?\"* And then: *\"I just saw someone walk away with a samosa. How likely is it that it was raining?\"*\n\nThe questions sound alike, but they have different answers. This chapter gives you two small rules, the **sum rule** and the **product rule**, that answer both. Put together, they become **Bayes' theorem**: the way to turn evidence into updated beliefs, and the idea underneath spam filters, medical screening and a large part of machine learning."},
                {"id": "u-table", "type": "comparison", "title": "Meena's 200 orders",
                 "data": {"headers": ["Weather", "Samosa", "No samosa", "Total"],
                          "items": [["Rain", "60", "20", "**80**"],
                                    ["Dry", "30", "90", "**120**"],
                                    ["Total", "**90**", "**110**", "**200**"]]}},
                {"id": "u-joint", "type": "callout",
                 "data": {"variant": "definition", "label": "Joint, marginal, conditional",
                          "body": "Pick one of the 200 orders at random. Let $R$ be \"it was raining\" and $S$ be \"a samosa was bought\".\n\n- **[[joint probability]]**: both happen. $P(R, S) = \\frac{60}{200} = 0.3$. This is one inside cell divided by everything.\n- **[[marginal probability]]**: one event alone. $P(R) = \\frac{80}{200} = 0.4$ and $P(S) = \\frac{90}{200} = 0.45$. These come from the totals in the margins.\n- **[[conditional probability]]**: one event, *given* that we know the other. $P(S \\mid R) = \\frac{60}{80} = 0.75$. Knowing that it rained, we throw away the dry row, and only 80 orders are left.\n\nIn general, when $P(B) > 0$:\n\n$$P(A \\mid B) = \\frac{P(A, B)}{P(B)}.$$"}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "From the table: what is $P(S \\mid \\neg R)$, the probability of a samosa given that it was dry?",
                          "format": "numeric", "answer": "0.25",
                          "explanation": "Keep only the dry row: 30 samosas out of 120 orders, so $\\frac{30}{120} = 0.25$. Dividing by 200 would give the joint probability $0.15$ instead."}},
                {"id": "u-product", "type": "callout",
                 "data": {"variant": "theorem", "label": "Product rule",
                          "body": "$$P(A, B) = P(A \\mid B)\\,P(B) = P(B \\mid A)\\,P(A).$$\n\nFor Meena: $P(S \\mid R)\\,P(R) = 0.75 \\times 0.4 = 0.3 = P(R, S)$. In words: 40% of orders come in the rain, and 75% *of those* include a samosa.",
                          "proof": "Multiply the definition $P(A \\mid B) = P(A, B)/P(B)$ by $P(B)$. For the second form, swap the names $A$ and $B$; the joint probability is the same because $A \\cap B = B \\cap A$."}},
                {"id": "u-sum", "type": "callout",
                 "data": {"variant": "theorem", "label": "Sum rule",
                          "body": "If $A_1, \\dots, A_k$ form a **[[partition]]** (exactly one of them happens), then\n\n$$P(B) = \\sum_{i=1}^{k} P(B, A_i) = \\sum_{i=1}^{k} P(B \\mid A_i)\\,P(A_i).$$\n\nFor Meena, the weather is either rain or dry: $P(S) = 0.3 + 0.15 = 0.45$, or with conditionals, $0.75 \\times 0.4 + 0.25 \\times 0.6 = 0.45$.",
                          "proof": "The pieces $B \\cap A_1, \\dots, B \\cap A_k$ don't overlap and together make up $B$. Probabilities of disjoint events add (the third axiom from A5.1), which gives the first form. Apply the product rule to each piece for the second."}},
                {"id": "u-pitfall-avg", "type": "pitfall",
                 "meta": {"misconception": "$P(S)$ is the average of $P(S \\mid R)$ and $P(S \\mid \\neg R)$: $(0.75 + 0.25)/2 = 0.5$.",
                          "correction": "It's a **weighted** average, and the weights are $P(R) = 0.4$ and $P(\\neg R) = 0.6$. There were more dry orders, so the answer is pulled below $0.5$, to $0.45$."}},
                {"id": "u-bayes", "type": "callout",
                 "data": {"variant": "theorem", "label": "Bayes' theorem",
                          "body": "For a hypothesis $H$ and observed evidence $E$ with $P(E) > 0$:\n\n$$\\underbrace{P(H \\mid E)}_{\\text{posterior}} = \\frac{\\overbrace{P(E \\mid H)}^{\\text{likelihood}}\\;\\overbrace{P(H)}^{\\text{prior}}}{\\underbrace{P(E)}_{\\text{evidence}}}$$\n\nThe denominator comes from the sum rule:\n\n$$P(E) = P(E \\mid H)\\,P(H) + P(E \\mid \\neg H)\\,P(\\neg H).$$\n\nThe **[[prior]]** is what you believed before, the **[[likelihood]]** is how well $H$ explains what you saw, and the **[[posterior]]** is what you should believe now.",
                          "proof": "Write the joint probability with the product rule in both orders: $P(H \\mid E)\\,P(E) = P(E \\mid H)\\,P(H)$. Divide by $P(E)$. The sum rule gives the denominator."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: the nephew's second question",
                 "data": {"steps": [
                     {"content": "We want $P(R \\mid S)$. We know $P(R) = 0.4$, $P(S \\mid R) = 0.75$ and $P(S \\mid \\neg R) = 0.25$."},
                     {"blank": True, "prompt": "Likelihood times prior: $P(S \\mid R)\\,P(R) = \\;?$", "format": "numeric", "answer": "0.3"},
                     {"blank": True, "prompt": "Evidence: $P(S) = 0.3 + 0.25 \\times 0.6 = \\;?$", "format": "numeric", "answer": "0.45"},
                     {"blank": True, "prompt": "Posterior $P(R \\mid S) = \\;?$ (a fraction, or 2 decimals)", "format": "numeric", "answer": "2/3", "tolerance": 0.005}],
                     "explanation": "$0.3 / 0.45 = 2/3$. The table agrees: 60 of the 90 samosa orders were in the rain. Seeing the samosa raised the probability of rain from $0.4$ to about $0.67$."}},
                {"id": "u-viz-rain", "type": "visualizer", "title": "Rain and samosas as areas",
                 "data": {"lens": "bayes-box", "visualizerData": {
                     "hypothesis": "it was raining", "evidence": "a samosa was bought",
                     "prior": 0.4, "likelihood": 0.75, "falsePositive": 0.25, "population": 200, "editable": True,
                     "instructions": "The square is all 200 orders. Column widths are the prior; coloured heights are $P(E \\mid H)$ and $P(E \\mid \\neg H)$. The posterior is the purple area divided by **all** the coloured area: $60/(60 + 30)$. (The panel's *True pos* is rain with a samosa; *False pos* is a dry-day samosa.) Now set both likelihoods to about the same value: the posterior falls back to the prior."}}},
                {"id": "u-independent", "type": "callout",
                 "data": {"variant": "definition", "label": "Independence",
                          "body": "$A$ and $B$ are **independent** if knowing one tells you nothing about the other: $P(A \\mid B) = P(A)$. By the product rule this is the same as\n\n$$P(A, B) = P(A)\\,P(B).$$\n\nRain and samosas are *not* independent: $P(R)\\,P(S) = 0.4 \\times 0.45 = 0.18$, but the table says $P(R, S) = 0.3$. Multiplying plain probabilities is only allowed for [[independent events]]; the product rule always works, because it uses the conditional."}},
                {"id": "u-counter", "type": "counterexample", "title": "Conditioning is not causing",
                 "content": "Seeing a samosa raises the probability of rain from $0.4$ to about $0.67$. Buying a samosa clearly doesn't make it rain.\n\n$P(R \\mid S)$ only says how common rain is *among the orders with a samosa*. Bayes' theorem moves information in both directions, whichever way the cause runs.",
                 "meta": {"misconception": "If $P(A \\mid B) > P(A)$, then $B$ causes $A$.",
                          "correction": "Seeing a samosa raises the probability of rain from $0.4$ to about $0.67$, but buying a samosa doesn't make it rain. A higher conditional only means that $A$ and $B$ tend to occur together. You'll meet correlation and causation properly in A5.6."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "A made-up screening test for a condition that affects **1%** of people. It detects 95% of the people who have it, and wrongly flags 5% of the people who don't. Someone picked at random tests positive. How likely is it that they have the condition?",
                 "data": {"options": ["About 95%", "About 50%", "About 16%", "About 1%"],
                          "answer": "About 16%.",
                          "explanation": "Most positives come from the huge healthy group. The next example counts them."}},
                {"id": "u-we-test", "type": "worked-example", "title": "The screening test, by counting people",
                 "data": [
                     {"label": "Prior", "content": "Imagine 10,000 people. 1% have the condition: 100 people. The other 9,900 don't."},
                     {"label": "True positives", "content": "95% of the 100 are detected: **95** people."},
                     {"label": "False positives", "content": "5% of the 9,900 are wrongly flagged: **495** people."},
                     {"label": "Condition on \"positive\"", "content": "$P(H \\mid +) = \\frac{95}{95 + 495} = \\frac{95}{590} \\approx 0.161$."},
                     {"label": "With the formula", "content": "$\\frac{0.95 \\times 0.01}{0.95 \\times 0.01 + 0.05 \\times 0.99} = \\frac{0.0095}{0.059} \\approx 0.161$. Same calculation, divided by 10,000."}],
                 "meta": {"insight": "The test isn't useless: it raised the probability from 1% to 16%. But a rare condition needs stronger evidence than one positive result."}},
                {"id": "u-viz-test", "type": "visualizer", "title": "Where the false positives come from",
                 "data": {"lens": "bayes-box", "visualizerData": {
                     "hypothesis": "has the condition", "evidence": "tests positive",
                     "prior": 0.01, "likelihood": 0.95, "falsePositive": 0.05, "population": 10000, "editable": True,
                     "instructions": "Press **Readable width** to see the true scale: the $H$ column is a sliver, so even a thin orange strip holds more people. Then raise the prior to 10% and watch the posterior jump. Then go back to 1% and lower the false positive rate instead."}}},
                {"id": "u-pitfall-base", "type": "pitfall",
                 "meta": {"misconception": "The test is right 95% of the time, so a positive result means a 95% chance of having the condition.",
                          "correction": "That swaps $P(+ \\mid H) = 0.95$ for $P(H \\mid +) \\approx 0.16$. Ignoring the prior like this is the **[[base-rate fallacy]]**. The two are close only when true and false positives happen to balance out, for example here at a 50% prior."}},
                {"id": "u-viz-prior", "type": "visualizer", "title": "Posterior as a function of the prior",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 1, "label": "prior P(H)"},
                     "y": {"min": 0, "max": 1.05, "label": "posterior P(H | E)"},
                     "params": [{"name": "s", "min": 0.05, "max": 1, "step": 0.05, "value": 0.95, "label": "P(E | H)"},
                                {"name": "q", "min": 0.01, "max": 1, "step": 0.01, "value": 0.05, "label": "P(E | not H)"}],
                     "functions": [{"expr": "s*x/(s*x + q*(1 - x))", "label": "posterior", "color": PURPLE},
                                   {"expr": "x", "label": "no change (posterior = prior)", "color": GREY, "dashed": True}],
                     "points": [{"x": 0.01, "y": "s*0.01/(s*0.01 + q*0.99)", "label": "prior 1%", "color": ORANGE}],
                     "instructions": "The orange point is the screening test. Lower $P(E \\mid \\neg H)$ and the curve bends up: strong evidence rescues a small prior. Make both sliders equal and the curve becomes the diagonal: evidence that is equally likely either way teaches you nothing."}}},
                {"id": "u-odds", "type": "callout",
                 "data": {"variant": "key-idea", "label": "The odds form: evidence multiplies",
                          "body": "**Odds** are $\\frac{P(H)}{P(\\neg H)}$. Write Bayes' theorem for $H$ and for $\\neg H$ and divide; the evidence $P(E)$ cancels:\n\n$$\\frac{P(H \\mid E)}{P(\\neg H \\mid E)} = \\frac{P(E \\mid H)}{P(E \\mid \\neg H)} \\times \\frac{P(H)}{P(\\neg H)}.$$\n\nPosterior odds = **[[likelihood ratio]]** × prior odds. For the test, the ratio is $0.95/0.05 = 19$: a positive result always multiplies the odds by 19. From $1 : 99$ you only get to $19 : 99$, which is $\\frac{19}{118} \\approx 0.161$ again."}},
                {"id": "u-we-second", "type": "worked-example", "title": "A second positive test",
                 "data": [
                     {"label": "New prior", "content": "After the first positive, the belief is $\\frac{95}{590} \\approx 0.161$, or odds $19 : 99$. **Yesterday's posterior is today's prior.**"},
                     {"label": "Update", "content": "Another positive multiplies the odds by 19 again: $\\frac{19 \\times 19}{99} = \\frac{361}{99} \\approx 3.65$."},
                     {"label": "Back to probability", "content": "$\\frac{3.65}{1 + 3.65} \\approx 0.785$."},
                     {"label": "The assumption", "content": "This needs **[[conditional independence]]**: given the person's true state, the two results don't influence each other. If the same harmless cause triggers both false alarms, the second test adds much less."}],
                 "meta": {"insight": "Evidence can be added one piece at a time, in any order. Only the independence assumption has to be checked."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Chain rule, log-odds and the sigmoid",
                 "content": "**More than two variables.** Apply the product rule repeatedly and you get the chain rule of probability:\n\n$$P(A, B, C) = P(A)\\,P(B \\mid A)\\,P(C \\mid A, B).$$\n\n**Continuous variables.** Sums become integrals (A4.3): $p(x) = \\int p(x \\mid z)\\,p(z)\\,dz$. This integral is often impossible to compute exactly, which is why so much of Bayesian machine learning is about approximating it.\n\n**Log-odds.** Take the logarithm of the odds form and evidence *adds*: $\\text{posterior log-odds} = \\log(\\text{likelihood ratio}) + \\text{prior log-odds}$. Turning log-odds $z$ back into a probability is exactly the sigmoid $\\sigma(z) = \\frac{1}{1 + e^{-z}}$. For the test, $\\sigma(\\log 19 - \\log 99) \\approx 0.161$. Logistic regression (B2.5) learns such a sum of evidence from data.",
                 "data": {"level": "optional"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**Language models use the chain rule.** The probability of a sentence is $P(w_1)\\,P(w_2 \\mid w_1)\\,P(w_3 \\mid w_1, w_2)\\cdots$, so a model that only ever predicts the *next* token defines a probability for whole texts.\n\n**Classifiers inherit the prior of their training data.** Suppose fraud is 1% of real payments, but you trained on a balanced 50/50 set and the model says $P(\\text{fraud} \\mid x) = 0.9$. That's odds of 9 on top of even prior odds. In production the prior odds are $1 : 99$, so the corrected odds are $\\frac{9}{99} = \\frac{1}{11}$: a probability of only $\\frac{1}{12} \\approx 0.083$. (This assumes that fraud itself looks the same in both datasets.)\n\n**Precision and recall are two conditionals.** Recall is $P(\\text{flagged} \\mid \\text{fraud})$; precision is $P(\\text{fraud} \\mid \\text{flagged})$. Bayes' theorem connects them, and the base rate explains why a model with great recall can still have poor precision."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "Joint: one cell. Marginal: a row or column total. Conditional: one cell divided by its row or column total.",
                     "Product rule: joint = conditional × marginal. Sum rule: add the joint over a partition to get a marginal.",
                     "Bayes' theorem flips $P(E \\mid H)$ into $P(H \\mid E)$, using the prior.",
                     "A rare hypothesis stays fairly unlikely after moderate evidence. Forgetting this is the base-rate fallacy.",
                     "Posterior odds = likelihood ratio × prior odds. The posterior becomes the prior for the next piece of evidence, if the pieces are conditionally independent.",
                     "Independent means $P(A, B) = P(A)P(B)$. Dependence is not the same as causation."],
                     "formulas": ["P(A \\mid B) = \\frac{P(A, B)}{P(B)}",
                                  "P(A, B) = P(A \\mid B)\\,P(B)",
                                  "P(B) = \\sum_i P(B \\mid A_i)\\,P(A_i)",
                                  "P(H \\mid E) = \\frac{P(E \\mid H)\\,P(H)}{P(E)}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "One numerator, two conditionals",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 2, "variable": "flagged", "answer": "48"},
                                      {"atStep": 4, "variable": "p_spam_given_flag", "answer": "0.75"}]}},
                {"id": "r-code-table", "type": "runnable-code", "title": "Every probability from one table",
                 "data": {"code": CODE_TABLE, "editable": True, "packages": ["numpy"], "expectedOutput": OUT_TABLE}},
                {"id": "r-code-test", "type": "runnable-code", "title": "Base rates and repeated tests",
                 "data": {"code": CODE_TEST, "editable": True, "packages": [], "expectedOutput": OUT_TEST}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["10,000 people, prior 1%: 100 have the condition and 9,900 don't.",
                                    "Sensitivity 95%: $0.95 \\times 100 = 95$ true positives.",
                                    "False positive rate 5%: $0.05 \\times 100 = 5$ false positives.",
                                    "So $P(H \\mid +) = \\frac{95}{95 + 5} = 0.95$."],
                          "errorLine": 2,
                          "explanation": "The false positive rate is $P(+ \\mid \\neg H)$, so it applies to the 9,900 people **without** the condition: $0.05 \\times 9900 = 495$. The posterior is $95/590 \\approx 0.161$. The last line only follows from this mistake."}},
                {"id": "r-matching", "type": "matching", "title": "Match the name to the formula",
                 "data": {"left": ["Prior", "Likelihood", "Evidence", "Posterior", "Product rule"],
                          "right": ["$P(H)$", "$P(E \\mid H)$", "$P(E)$", "$P(H \\mid E)$", "$P(A, B) = P(A \\mid B)\\,P(B)$"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Posterior = likelihood × prior ÷ evidence."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Definition of $P(A \\mid B)$", "back": "$\\frac{P(A, B)}{P(B)}$, for $P(B) > 0$."},
                     {"front": "Product rule", "back": "$P(A, B) = P(A \\mid B)\\,P(B)$."},
                     {"front": "Sum rule", "back": "$P(B) = \\sum_i P(B \\mid A_i)\\,P(A_i)$ over a partition."},
                     {"front": "Bayes' theorem in words", "back": "Posterior = likelihood × prior ÷ evidence."},
                     {"front": "Base-rate fallacy", "back": "Ignoring the prior: reading $P(E \\mid H)$ as $P(H \\mid E)$."},
                     {"front": "Odds form", "back": "Posterior odds = likelihood ratio × prior odds."},
                     {"front": "When is $P(A, B) = P(A)\\,P(B)$?", "back": "Only when $A$ and $B$ are independent."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain to a friend why a positive result on a \"95% accurate\" test for a rare condition can still mean they probably don't have it.",
                          "minChars": 80,
                          "modelAnswer": "Because the condition is rare, almost everyone tested doesn't have it. Even a small false positive rate applied to that huge group gives more false alarms than there are real cases. So among all positive results, only a small share are true positives: with 1% having it, 95% detected and 5% false alarms, 95 of 590 positives are real, about 16%. The result still matters, because it raised the probability from 1% to 16%, and a second test can raise it further.",
                          "rubric": ["The prior (base rate) is small", "False positives come from the much larger group without the condition", "The posterior is true positives divided by all positives", "The evidence still raises the probability"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "2% of the notes handed to Meena are fake. Her checker beeps for every fake note, and for 2% of real notes. It beeps. What is the probability that the note is fake?",
                 "solution": "$\\frac{1 \\times 0.02}{1 \\times 0.02 + 0.02 \\times 0.98} = \\frac{0.02}{0.0396} \\approx 0.505$. Even a checker that never misses a fake is only a coin flip here, because false alarms are about as common as fakes."},
                {"id": "r-p2", "iconName": "calculator",
                 "instruction": "Three cups are face down, and a coin is under one of them. You pick cup 1. The host, who knows where the coin is, always lifts one of the *other* cups that is empty. He lifts cup 3. Should you switch to cup 2?",
                 "solution": "Yes. Each prior is $\\frac13$. How likely is \"lifts cup 3\"? Coin under 1: $\\frac12$ (he picks between 2 and 3 at random). Under 2: $1$ (he has no choice). Under 3: $0$. Likelihood × prior gives $\\frac16, \\frac13, 0$, which sum to $\\frac12$. The posteriors are $\\frac13, \\frac23, 0$. Switching wins two times out of three."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "Is $P(A \\mid B) + P(A \\mid \\neg B) = 1$? And $P(A \\mid B) + P(\\neg A \\mid B)$?",
                 "solution": "The first is not true in general; it happens to hold for samosas ($0.75 + 0.25$), but only by coincidence. The two terms are about different groups. The second is always 1: inside the fixed group $B$, either $A$ happens or it doesn't."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "$P(B) = 0.3$ and $P(A \\mid B) = 0.5$. What is $P(A, B)$?",
                     "answer": "0.15", "hint": "Product rule."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "Meena buys 50% of her milk from supplier A (2% of packets are sour), 30% from B (3% sour) and 20% from C (8% sour). What is the probability that a random packet is sour?",
                     "answer": "0.035", "hint": "Sum rule: weight each supplier's sour rate by its share."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "Same suppliers: a packet is sour. What is the probability that it came from C (2 decimals)?",
                     "answer": "16/35", "tolerance": 0.005, "hint": "$\\frac{0.2 \\times 0.08}{0.035}$. C sells 20% of the milk but causes almost half of the sour packets."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "$P(E \\mid H) = 0.9$ and $P(E \\mid \\neg H) = 0.15$. What is the likelihood ratio?",
                     "answer": "6", "hint": "Divide the first by the second."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "The prior is $P(H) = 0.2$, and you see the evidence from the previous question (likelihood ratio 6). What is $P(H \\mid E)$?",
                     "answer": "0.6", "hint": "Prior odds are $0.2/0.8 = 1/4$. Multiply by 6, then turn the odds $o$ into $\\frac{o}{1 + o}$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `posterior(priors, likelihoods)` for **any number** of hypotheses: multiply each prior by its likelihood, then divide by the total so that the result sums to 1. The three-cups puzzle is the example.",
                     "initialCode": "def posterior(priors, likelihoods):\n    # TODO: joint = prior * likelihood for each hypothesis, then normalise\n    pass\n\nprint([round(p, 3) for p in posterior([1/3, 1/3, 1/3], [0.5, 1.0, 0.0])])",
                     "solution": "def posterior(priors, likelihoods):\n    joint = [p * l for p, l in zip(priors, likelihoods)]\n    evidence = sum(joint)\n    return [j / evidence for j in joint]\n\nprint([round(p, 3) for p in posterior([1/3, 1/3, 1/3], [0.5, 1.0, 0.0])])",
                     "expected": "[0.333, 0.667, 0.0]",
                     "tests": "_p = posterior([0.5, 0.3, 0.2], [0.02, 0.03, 0.08])\nassert abs(sum(_p) - 1) < 1e-12, 'posteriors must sum to 1: divide by the evidence'\nassert abs(_p[2] - 16/35) < 1e-12, 'likelihood times prior, then normalise'\n_q = posterior([0.7, 0.3], [0.2, 0.2])\nassert abs(_q[0] - 0.7) < 1e-12, 'equal likelihoods leave the prior unchanged'",
                     "hints": ["`joint = [p * l for p, l in zip(priors, likelihoods)]`", "The evidence is `sum(joint)`: that's the sum rule."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "`counts[i][j]` is a table of counts (rows = $A$, columns = $B$). Write `cond_row_given_col(counts)`, which returns the table of $P(A = i \\mid B = j)$. Each **column** of the result must sum to 1.",
                     "initialCode": "import numpy as np\n\ndef cond_row_given_col(counts):\n    counts = np.array(counts, dtype=float)\n    # TODO: divide each column by its total\n    pass\n\nprint(np.round(cond_row_given_col([[60, 20], [30, 90]]), 3))",
                     "solution": "import numpy as np\n\ndef cond_row_given_col(counts):\n    counts = np.array(counts, dtype=float)\n    return counts / counts.sum(axis=0)\n\nprint(np.round(cond_row_given_col([[60, 20], [30, 90]]), 3))",
                     "expected": "[[0.667 0.182]\n [0.333 0.818]]",
                     "tests": "import numpy as np\n_t = cond_row_given_col([[60, 20], [30, 90]])\nassert np.allclose(_t.sum(axis=0), 1), 'columns must sum to 1. axis=0 adds down each column'\nassert np.allclose(_t[0, 0], 2/3), 'P(rain | samosa) = 60 / 90'\n_u = cond_row_given_col([[1, 2, 3], [3, 2, 1]])\nassert np.allclose(_u, [[0.25, 0.5, 0.75], [0.75, 0.5, 0.25]]), 'must work for tables that are not square'",
                     "hints": ["`counts.sum(axis=0)` gives one total per column.", "NumPy broadcasting divides every row by those totals."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Which statement about $P(A \\mid B)$ and $P(B \\mid A)$ is always true?",
                     "options": ["They are equal", "They sum to 1", "They share the numerator $P(A, B)$ but divide by different marginals", "$P(A \\mid B)$ is the larger one"], "correctAnswer": 2,
                     "explanation": "$P(A \\mid B) = P(A, B)/P(B)$ and $P(B \\mid A) = P(A, B)/P(A)$. They're equal only if $P(A) = P(B)$ (or the joint is 0)."},
                    {"id": "pcon-2", "question": "The evidence $E$ is exactly as probable under $H$ as under $\\neg H$. What happens to your belief in $H$?",
                     "options": ["It stays at the prior", "It becomes 50%", "It goes up a little", "It becomes 0"], "correctAnswer": 0,
                     "explanation": "The likelihood ratio is 1, so the odds don't change."},
                    {"id": "pcon-3", "question": "You keep the same spam filter, but the share of spam in the inbox falls from 50% to 5%. What happens to $P(\\text{spam} \\mid \\text{flagged})$?",
                     "options": ["It stays the same, because the filter didn't change", "It falls, because the prior is smaller", "It rises, because there is less spam to miss", "It can't be determined without the words in the messages"], "correctAnswer": 1,
                     "explanation": "The likelihoods are the same, but the prior odds dropped, so a larger share of flagged messages are false alarms."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are always true (when the conditionals are defined)? Select all.",
             "options": ["$P(A, B) = P(A \\mid B)\\,P(B)$", "$P(A, B) = P(A)\\,P(B)$", "$P(A \\mid B) + P(\\neg A \\mid B) = 1$", "$P(A \\mid B) = P(B \\mid A)$", "$P(A) = P(A, B) + P(A, \\neg B)$"],
             "correctAnswer": [0, 2, 4],
             "explanation": "The second needs independence. The fourth swaps a conditional, which is only allowed when $P(A) = P(B)$ or the joint is 0."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "$P(A) = 0.5$, $P(B \\mid A) = 0.4$ and $P(B \\mid \\neg A) = 0.2$. What is $P(B)$?",
             "correctAnswer": "0.3",
             "explanation": "Sum rule: $0.4 \\times 0.5 + 0.2 \\times 0.5 = 0.3$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "If a test detects 99% of cases, then a person who tests positive has the condition with probability 99%.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: 99% is $P(+ \\mid H)$. $P(H \\mid +)$ also depends on the prior and the false positive rate."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "With the same numbers ($P(A) = 0.5$, $P(B \\mid A) = 0.4$, $P(B \\mid \\neg A) = 0.2$), what is $P(A \\mid B)$? (A fraction, or 2 decimals.)",
             "correctAnswer": "2/3", "tolerance": 0.005,
             "explanation": "$\\frac{0.4 \\times 0.5}{0.3} = \\frac{2}{3}$."},
            {"id": "q5", "type": "mcq", "dimension": "Theory",
             "question": "In Bayes' theorem, what does dividing by the evidence $P(E)$ do?",
             "options": ["It removes the influence of the prior", "It makes the evidence independent of $H$", "It turns the posterior into a likelihood", "It rescales likelihood × prior so that the posteriors over all hypotheses sum to 1"], "correctAnswer": 3,
             "explanation": "$P(E)$ is the same for every hypothesis, so it only normalises."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "10% of messages are spam. A word appears in 80% of spam and in 20% of normal messages. A message contains the word. What is the probability that it is spam? (A fraction, or 2 decimals.)",
             "correctAnswer": "4/13", "tolerance": 0.005,
             "explanation": "$\\frac{0.8 \\times 0.1}{0.8 \\times 0.1 + 0.2 \\times 0.9} = \\frac{0.08}{0.26} = \\frac{4}{13} \\approx 0.31$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This function should return $P(H \\mid E)$, but `bayes(0.01, 0.95, 0.05)` returns `0.01`, exactly the prior. What's wrong?",
             "code": "def bayes(prior, like, false_pos):\n    evidence = like\n    return like * prior / evidence",
             "options": ["The numerator should be `like + prior`", "`evidence` must be the total probability: `like * prior + false_pos * (1 - prior)`", "It should divide by `prior`", "Nothing: a rare condition can't be detected"], "correctAnswer": 1,
             "explanation": "$P(E)$ needs the sum rule over $H$ and $\\neg H$. With `evidence = like` the likelihood cancels and only the prior is left. An unused argument (`false_pos`) is a useful warning sign."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "Fraud is 1 in 1,000 payments. A detector catches 99% of fraud and wrongly flags 1% of normal payments. The team complains that about 9 in 10 alerts are false alarms. What is the best reading?",
             "options": ["The detector must be broken, because it's 99% accurate", "Fraud must have disappeared", "It's what the base rate predicts: 1% of the huge normal group outnumbers the fraud, so precision is about 9%. Cut false positives or add a second check", "Retraining on balanced data will fix the precision in production"], "correctAnswer": 2,
             "explanation": "$\\frac{0.99 \\times 0.001}{0.99 \\times 0.001 + 0.01 \\times 0.999} \\approx 0.09$. Balancing the training data doesn't change how rare fraud is in production."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for updating a belief with Bayes' theorem.",
             "items": ["Add these products to get the evidence $P(E)$", "Write down the prior of each hypothesis", "Divide each product by the evidence", "Multiply each prior by the likelihood of what you observed"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Prior, times likelihood, sum, normalise."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"Your fraud model has 95% recall, but the operations team says most alerts are wrong. How is that possible, and what would you do?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Recall is $P(\\text{flagged} \\mid \\text{fraud})$; the team is seeing precision, $P(\\text{fraud} \\mid \\text{flagged})$, which is a different conditional",
                               "Bayes' theorem: when fraud is rare, even a small false positive rate on the huge normal group gives more false alerts than true ones",
                               "What to do: raise the threshold or lower the false positive rate, add independent evidence (a second check), and measure precision at the real base rate"],
             "explanation": "Two conditionals, the base rate, and a practical fix."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Build a Bayesian spam score.** Meena's stall takes orders by text message, and spam is getting in the way. You have ten labelled messages. How suspicious is a word like \"free\"?\n\n1. `word_likelihoods`: estimate $P(\\text{word} \\mid \\text{spam})$ and $P(\\text{word} \\mid \\text{normal})$ by counting **messages** that contain the word. Add $\\alpha$ to the count and $2\\alpha$ to the total. This **smoothing** stops a word that was never seen in one class from getting probability 0, which no later evidence could ever repair.\n2. `bayes_update` and `spam_score`: turn those likelihoods into $P(\\text{spam} \\mid \\text{word})$, with the spam share as the default prior.\n3. `score_words`: update once per word; each posterior is the next prior. This assumes the words are conditionally independent given the class. That is the \"naive\" step in naive Bayes, which you'll build in full in B3.2.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Likelihoods from counts", "description": "Count messages (not repeated words), match whole words, and smooth with alpha.", "tests": M1_TESTS},
                {"id": "m2", "title": "Flip it with Bayes", "description": "From P(word | spam) to P(spam | word), with a default or custom prior.", "tests": M2_TESTS},
                {"id": "m3", "title": "Several words", "description": "Update step by step: each posterior becomes the next prior.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}

for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], _q["id"]

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(chapter, f, indent=2, ensure_ascii=False)
    f.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
