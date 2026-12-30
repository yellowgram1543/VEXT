"""
Generates A5.11 "Entropy, Cross-Entropy and KL Divergence"
(after Deep Learning, section 3.13, written in our own words).

Run from the repo root:
    python3 scripts/content/probability/a5_11_information_theory.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "probability", "chapters", "11-entropy-cross-entropy-kl.json")
PURPLE, ORANGE, GREY = "#7B287D", "#E07A5F", "#94A3B8"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def CE(p, q):
    return -sum(a * math.log2(b) for a, b in zip(p, q) if a > 0)


def H(p):
    return CE(p, p)


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
DRINKS = [0.5, 0.25, 0.125, 0.125]                 # chai, coffee, lassi, soda
UNIFORM, WRONG = [0.25] * 4, [0.125, 0.125, 0.25, 0.5]
assert [-math.log2(x) for x in DRINKS] == [1, 2, 3, 3] and H(DRINKS) == 1.75 and H(UNIFORM) == 2
assert CE(DRINKS, UNIFORM) == 2 and CE(DRINKS, WRONG) == 2.625 and CE(DRINKS, WRONG) - 1.75 == 0.875
assert round(1 / math.log(2), 2) == 1.44
# KL isn't symmetric: fair coin against a coin with 99% heads
FAIR, BIASED = [0.5, 0.5], [0.99, 0.01]
assert round(CE(FAIR, BIASED) - H(FAIR), 2) == 2.33 and round(CE(BIASED, FAIR) - H(BIASED), 2) == 0.92
# losses in nats
assert [round(-math.log(x), 2) for x in (0.7, 0.5, 0.01)] == [0.36, 0.69, 4.61] and round(math.log(10), 3) == 2.303
assert round(math.log(1000), 3) == 6.908 and round(-math.log(0.2), 2) == 1.61
# mutual information in the chai/samosa table of A5.3 (bits)
HY = H([0.4, 0.35, 0.25])
HYX = 0.5 * H([0.6, 0.3, 0.1]) + 0.5 * H([0.2, 0.4, 0.4])
assert (round(HY, 2), round(H([0.6, 0.3, 0.1]), 2), round(H([0.2, 0.4, 0.4]), 2)) == (1.56, 1.30, 1.52)
assert round(HYX, 2) == 1.41 and round(HY - HYX, 2) == 0.15
# practice and quiz
assert -math.log2(1 / 32) == 5 and H([1 / 16] * 16) == 4 and round(3.2 - 2.7, 9) == 0.5 and 2 ** -math.log2(0.125) == 8
assert H([0.5, 0.25, 0.25]) == 1.5 and -math.log2(0.25) == 2
# r-p2: gradient of the softmax cross-entropy is q - p, checked numerically
_z, _y = [1.0, 2.0, 0.5], 0
_loss = lambda z: -z[_y] + math.log(sum(math.exp(v) for v in z))          # noqa: E731
_q = [math.exp(v) / sum(math.exp(u) for u in _z) for v in _z]
for _i in range(3):
    _up, _dn = list(_z), list(_z)
    _up[_i] += 1e-5
    _dn[_i] -= 1e-5
    assert math.isclose((_loss(_up) - _loss(_dn)) / 2e-5, _q[_i] - (_i == _y), rel_tol=1e-6)

TRACE_CODE = """probs = [0.5, 0.25, 0.25]
good_code = [1, 2, 2]
bad_code = [2, 2, 1]
best = sum(p * n for p, n in zip(probs, good_code))
actual = sum(p * n for p, n in zip(probs, bad_code))
wasted = actual - best"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {k: (list(v) if isinstance(v, list) else v) for k, v in ns.items() if k != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[3]["vars"]["best"] == 1.5 and TRACE[5]["vars"]["wasted"] == 0.25
for step, note in zip(TRACE, [
        "How often each drink is ordered.",
        "Bits per drink in a code made for these probabilities: 1 bit for the common one.",
        "A code made for the wrong probabilities: its short word goes to a rare drink.",
        "Average length with the right code. This is the entropy.",
        "Average length with the wrong code. This is the cross-entropy.",
        "The difference is the KL divergence: the price of a wrong belief."]):
    step["note"] = note

CODE_ID = """import math

def cross_entropy(p, q):
    return -sum(a * math.log2(b) for a, b in zip(p, q) if a > 0)

p = [0.5, 0.25, 0.125, 0.125]                 # the truth: chai, coffee, lassi, soda
beliefs = {
    'exactly right': p,
    'close': [0.4, 0.3, 0.15, 0.15],
    'no idea': [0.25, 0.25, 0.25, 0.25],
    'backwards': [0.125, 0.125, 0.25, 0.5],
}
entropy = cross_entropy(p, p)
print(f'entropy of the truth: {entropy:.3f} bits')
for name, q in beliefs.items():
    kl = sum(a * math.log2(a / b) for a, b in zip(p, q) if a > 0)
    print(f'{name:<14} cross-entropy {cross_entropy(p, q):.3f} = {entropy:.3f} + KL {kl:.3f}')"""

CODE_LOSS = """import math

print('probability of the true class   cross-entropy   squared error')
for q in [0.99, 0.9, 0.5, 0.1, 0.01, 0.0001]:
    print(f'{q:>10}   {-math.log(q):>27.2f}   {(1 - q) ** 2:>13.2f}')

# a language model's probabilities for the words that really came next
probs = [0.5, 0.25, 0.125, 0.5]
loss = sum(-math.log(q) for q in probs) / len(probs)
print(f'average loss {loss:.3f}, perplexity {math.exp(loss):.2f}')
print(f'an untrained 10-class model should start near {math.log(10):.3f}')"""

OUT_ID, OUT_LOSS = run(CODE_ID), run(CODE_LOSS)
print(OUT_ID, OUT_LOSS, sep="\n")
assert "no idea        cross-entropy 2.000 = 1.750 + KL 0.250" in OUT_ID and "backwards      cross-entropy 2.625 = 1.750 + KL 0.875" in OUT_ID
assert "near 2.303" in OUT_LOSS

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np

# Orders at the stall: weather, time of day, and whether the customer took a samosa
WEATHER = ["rain", "rain", "rain", "dry", "dry", "dry", "dry", "rain"]
TIME = ["am", "pm", "am", "pm", "am", "pm", "am", "pm"]
SAMOSA = [1, 1, 1, 0, 0, 0, 1, 1]


def entropy(p):
    # TODO: in bits (np.log2). Skip entries with p == 0: they contribute 0.
    pass


def cross_entropy(p, q):
    # TODO: in bits. If some q is 0 where p > 0, return float("inf").
    pass


def kl(p, q):
    # TODO: the sum of p * log2(p / q), with the same rules for zeros.
    # Write it from its own formula, so that you can CHECK H(p, q) = H(p) + KL.
    pass


def cross_entropy_loss(logits, labels):
    # TODO: the loss used to train classifiers, in nats (np.log).
    # logits: one row per example, one column per class. labels: the correct classes.
    # First subtract each row's maximum, so that np.exp can't overflow. Then
    # log q = shifted - log(sum(exp(shifted))). Return the average of -log q[label].
    pass


def information_gain(xs, ys):
    # TODO: the mutual information (in bits) between two lists of values:
    # build the joint table of relative frequencies, then KL(joint, product of marginals)
    pass


p, q = [0.5, 0.25, 0.125, 0.125], [0.25, 0.25, 0.25, 0.25]
print("H(p) =", entropy(p), " H(p, q) =", cross_entropy(p, q), " KL =", kl(p, q))
print("loss:", cross_entropy_loss(np.array([[2.0, 0.5, 0.1], [0.2, 0.1, 3.0]]), [0, 2]))
print("weather:", information_gain(WEATHER, SAMOSA), " time:", information_gain(TIME, SAMOSA))
'''
M1_TESTS = """import math
import numpy as np
_p, _q = [0.5, 0.25, 0.125, 0.125], [0.125, 0.125, 0.25, 0.5]
_h = entropy(_p)
assert _h is not None, 'entropy returns nothing yet'
assert abs(_h - 1.75) < 1e-12, 'use log base 2 and a minus sign'
assert abs(entropy([1, 0, 0])) < 1e-12, 'a certain outcome has entropy 0. Skip the zeros: 0 * log 0 counts as 0'
_c = cross_entropy(_p, _q)
assert _c is not None, 'cross_entropy returns nothing yet'
assert abs(_c - 2.625) < 1e-12, 'average the surprise of q, weighted by the TRUE probabilities p'
_k = kl(_p, _q)
assert _k is not None, 'kl returns nothing yet'
assert abs(_k - 0.875) < 1e-12
_r = np.random.default_rng(0)
for _ in range(20):
    _a, _b = _r.dirichlet(np.ones(6)), _r.dirichlet(np.ones(6))
    assert abs(cross_entropy(_a, _b) - entropy(_a) - kl(_a, _b)) < 1e-9, 'H(p, q) = H(p) + KL(p, q) must hold for every pair'
    assert kl(_a, _b) >= 0
assert abs(kl([0.5, 0.5], [0.99, 0.01]) - 2.3292) < 1e-3 and abs(kl([0.99, 0.01], [0.5, 0.5]) - 0.9192) < 1e-3, 'the order of the arguments matters'
assert cross_entropy([0.5, 0.5], [1, 0]) == math.inf and kl([0.5, 0.5], [1, 0]) == math.inf, 'something that happens was declared impossible: infinite surprise'
assert abs(kl([1, 0], [0.5, 0.5]) - 1) < 1e-12"""
M2_TESTS = """import numpy as np
_l = cross_entropy_loss(np.zeros((4, 10)), [0, 3, 9, 5])
assert _l is not None, 'cross_entropy_loss returns nothing yet'
assert abs(_l - np.log(10)) < 1e-12, 'equal logits mean 10 equal probabilities: the loss is ln 10 (natural logarithm here)'
_z = np.array([[2.0, 0.5, 0.1], [0.2, 0.1, 3.0]])
_s = np.exp(_z) / np.exp(_z).sum(axis=1, keepdims=True)
assert abs(cross_entropy_loss(_z, [0, 2]) + (np.log(_s[0, 0]) + np.log(_s[1, 2])) / 2) < 1e-12, 'softmax over each ROW, pick the correct class, average over the examples'
assert abs(cross_entropy_loss(_z + 100, [0, 2]) - cross_entropy_loss(_z, [0, 2])) < 1e-9, 'adding a constant to all logits changes nothing'
_b = cross_entropy_loss(np.array([[1000.0, 0.0], [1000.0, 0.0]]), [0, 1])
assert np.isfinite(_b) and abs(_b - 500) < 1e-9, 'no overflow and no log(0) for large logits: work with log q directly'"""
M3_TESTS = """_g = information_gain([0, 0, 1, 1], ['a', 'a', 'b', 'b'])
assert _g is not None, 'information_gain returns nothing yet'
assert abs(_g - 1) < 1e-12, 'x tells you y completely: 1 bit'
assert abs(information_gain([0, 1, 0, 1], [0, 0, 1, 1])) < 1e-12, 'independent lists share 0 bits'
_w = information_gain(['rain', 'rain', 'rain', 'dry', 'dry', 'dry', 'dry', 'rain'], [1, 1, 1, 0, 0, 0, 1, 1])
assert abs(_w - 0.5487949) < 1e-6, 'divide the counts by the number of orders before you compute'
_a, _b = [0, 0, 1, 2, 2, 1, 0], [1, 0, 1, 1, 1, 0, 0]
assert abs(information_gain(_a, _b) - information_gain(_b, _a)) < 1e-12, 'mutual information is symmetric'"""
_ns = {}
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "11-entropy-cross-entropy-kl.apply.py"), encoding="utf-8").read(), _ns)
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "pr-information-theory",
    "slug": "11-entropy-cross-entropy-kl",
    "title": "Entropy, Cross-Entropy and KL Divergence",
    "glossary": [
        {"term": "surprise", "definition": "$-\\log p(x)$: how unexpected an outcome is. Certain outcomes have surprise 0, rare ones a large surprise. Also called self-information."},
        {"term": "bit", "definition": "The unit of information with base-2 logarithms: the answer to one fair yes/no question."},
        {"term": "nat", "definition": "The unit of information with natural logarithms, used in ML losses. 1 nat ≈ 1.44 bits."},
        {"term": "entropy", "definition": "$H(p) = -\\sum p(x)\\log p(x)$: the average surprise, and so the uncertainty of a distribution."},
        {"term": "cross-entropy", "definition": "$H(p, q) = -\\sum p(x)\\log q(x)$: the average surprise if the truth is $p$ but you believe $q$."},
        {"term": "KL divergence", "definition": "$D_{KL}(p\\,\\|\\,q) = \\sum p(x)\\log\\frac{p(x)}{q(x)}$: the extra surprise caused by believing $q$ when the truth is $p$. Never negative, and not symmetric."},
        {"term": "perplexity", "definition": "$e^{\\text{cross-entropy}}$ (in nats): the number of equally likely options that would be just as confusing. Used for language models."},
        {"term": "mutual information", "definition": "How much knowing $X$ reduces the uncertainty about $Y$: $I(X; Y) = H(Y) - H(Y \\mid X)$. It is 0 exactly when they are independent."},
        {"term": "one-hot vector", "definition": "A vector with a single 1 at the position of the correct class and 0 everywhere else."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Ringing for Chai",
                 "content": "Meena's kitchen is behind a curtain, so she sends the orders by bell: *ding* for 0, *dong* for 1. There are four drinks: chai (50% of orders), coffee (25%), lassi (12.5%) and soda (12.5%).\n\nThe simple code uses two rings for every drink: 00, 01, 10, 11. But half of the orders are chai. Why not give chai **one** ring, and longer codes to the rare drinks?\n\nHow short can the average message get? The answer is a number called **entropy**. It measures uncertainty, and with two close relatives, **cross-entropy** and **KL divergence**, it explains the loss function that trains almost every classifier and language model."},
                {"id": "u-surprise", "type": "callout",
                 "data": {"variant": "definition", "label": "Surprise",
                          "body": "\"It was chai\" is hardly news. \"It was soda\" is. The **[[surprise]]** of an outcome measures this:\n\n$$\\text{surprise}(x) = -\\log p(x) = \\log\\frac{1}{p(x)}.$$\n\n- A certain outcome ($p = 1$) has surprise 0.\n- The rarer the outcome, the larger the surprise.\n- For independent events, surprises **add**: $-\\log(pq) = -\\log p - \\log q$. That's why it has to be a logarithm.\n\nWith base 2 the unit is the **[[bit]]**. Chai: $-\\log_2 0.5 = 1$ bit. Coffee: 2 bits. Lassi and soda: 3 bits each."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "Try this code: chai = 0, coffee = 10, lassi = 110, soda = 111. How many rings does an **average** order need?",
                 "data": {"options": ["2.25, because the codes have 1, 2, 3 and 3 rings", "2", "1.75", "1"],
                          "answer": "1.75",
                          "explanation": "Weight each length by how often it's used: $0.5 \\times 1 + 0.25 \\times 2 + 0.125 \\times 3 + 0.125 \\times 3 = 1.75$. The plain average of the lengths, 2.25, ignores that chai is common."}},
                {"id": "u-entropy", "type": "callout",
                 "data": {"variant": "definition", "label": "Entropy: the average surprise",
                          "body": "The **[[entropy]]** of a distribution is its expected surprise (A5.5):\n\n$$H(p) = -\\sum_x p(x)\\log p(x).$$\n\nFor Meena's drinks it's exactly $1.75$ bits. And that's the limit: Shannon proved in 1948 that **no** code can use fewer bits per order on average than the entropy.\n\n- Everything certain: $H = 0$.\n- All $K$ outcomes equally likely: $H = \\log K$, the largest possible value. For four drinks that would be 2 bits.\n\nEntropy measures how *unpredictable* something is. (By convention, $0 \\log 0 = 0$.)"}},
                {"id": "u-viz-binary", "type": "visualizer", "title": "Entropy of a yes/no question",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0.001, "max": 0.999, "label": "probability of yes"},
                     "y": {"min": 0, "max": 1.1, "label": "entropy (bits)"},
                     "params": [{"name": "p", "min": 0.01, "max": 0.99, "step": 0.01, "value": 0.5, "label": "probability of yes"}],
                     "functions": [{"expr": "-(x*log(x) + (1 - x)*log(1 - x))/log(2)", "label": "entropy", "color": PURPLE}],
                     "points": [{"x": "p", "y": "-(p*log(p) + (1 - p)*log(1 - p))/log(2)", "label": "your question", "color": ORANGE}],
                     "instructions": "A fair coin carries exactly 1 bit: nothing is harder to predict. At 90% yes the entropy is already below half a bit. A good yes/no question is one whose answer you can't guess in advance, and decision trees use this to choose their questions."}}},
                {"id": "u-cross", "type": "callout",
                 "data": {"variant": "definition", "label": "Cross-entropy: living with a wrong belief",
                          "body": "Meena's nephew thinks that all four drinks are equally popular, and he designs his code for *that* belief $q$. The orders still come from the true distribution $p$. His average message length is the **[[cross-entropy]]**:\n\n$$H(p, q) = -\\sum_x p(x)\\log q(x).$$\n\nThe truth $p$ decides how often each drink occurs; the belief $q$ decides how surprised you are when it does. For the nephew it's 2 bits.\n\nWith $q = p$ you get the entropy back: $H(p, p) = H(p)$."}},
                {"id": "u-kl", "type": "callout",
                 "data": {"variant": "theorem", "label": "KL divergence: the price of being wrong",
                          "body": "The extra cost of a wrong belief is the **[[KL divergence]]**:\n\n$$D_{KL}(p\\,\\|\\,q) = \\sum_x p(x)\\log\\frac{p(x)}{q(x)} = H(p, q) - H(p).$$\n\nSo **cross-entropy = entropy + KL divergence**. And always\n\n$$D_{KL}(p\\,\\|\\,q) \\ge 0, \\quad\\text{with } 0 \\text{ only if } q = p.$$\n\nNo belief beats the truth.",
                          "proof": "The identity follows from $\\log\\frac{p}{q} = \\log p - \\log q$. For the inequality, use Jensen (A5.5) with the convex function $-\\log$: $D_{KL}(p\\,\\|\\,q) = E_p\\!\\left[-\\log\\frac{q(x)}{p(x)}\\right] \\ge -\\log E_p\\!\\left[\\frac{q(x)}{p(x)}\\right] = -\\log\\sum_{p(x) > 0} q(x) \\ge -\\log 1 = 0$."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: what does the nephew's code waste?",
                 "data": {"steps": [
                     {"content": "Truth: $p = (0.5, 0.25, 0.125, 0.125)$. Belief: $q = (0.25, 0.25, 0.25, 0.25)$. Use base 2."},
                     {"blank": True, "prompt": "Surprise of each drink under $q$: $-\\log_2 0.25 = \\;?$", "format": "numeric", "answer": "2"},
                     {"blank": True, "prompt": "Cross-entropy $H(p, q) = \\;?$", "format": "numeric", "answer": "2"},
                     {"blank": True, "prompt": "$D_{KL}(p\\,\\|\\,q) = H(p, q) - 1.75 = \\;?$", "format": "numeric", "answer": "0.25"}],
                     "explanation": "He wastes a quarter of a ring per order. Had he believed the exact reverse, $q = (0.125, 0.125, 0.25, 0.5)$, the cross-entropy would be $2.625$ and the waste $0.875$."}},
                {"id": "u-viz-kl", "type": "visualizer", "title": "The gap between cross-entropy and entropy",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0.005, "max": 0.995, "label": "what you believe: q(yes)"},
                     "y": {"min": 0, "max": 4, "label": "bits"},
                     "params": [{"name": "p", "min": 0.05, "max": 0.95, "step": 0.05, "value": 0.7, "label": "truth p(yes)"},
                                {"name": "q", "min": 0.01, "max": 0.99, "step": 0.01, "value": 0.2, "label": "belief q(yes)"}],
                     "functions": [{"expr": "-(p*log(x) + (1 - p)*log(1 - x))/log(2)", "label": "cross-entropy", "color": PURPLE},
                                   {"expr": "-(p*log(p) + (1 - p)*log(1 - p))/log(2)", "label": "entropy of the truth", "color": GREY, "dashed": True}],
                     "points": [{"x": "q", "y": "-(p*log(q) + (1 - p)*log(1 - q))/log(2)", "label": "your belief", "color": ORANGE}],
                     "instructions": "The height of the orange point above the dashed line is the KL divergence. Slide your belief towards the truth: the gap closes exactly at $q = p$. Then go the other way, towards 0 or 1: being confidently wrong costs more and more, without limit."}}},
                {"id": "u-counter", "type": "counterexample", "title": "KL is not a distance",
                 "meta": {"misconception": "$D_{KL}(p\\,\\|\\,q)$ is the distance between $p$ and $q$, so the order doesn't matter.",
                          "correction": "Take a fair coin $p$ and a coin $q$ with 99% heads. $D_{KL}(p\\,\\|\\,q) \\approx 2.33$ bits, but $D_{KL}(q\\,\\|\\,p) \\approx 0.92$. If you believe in 99% heads and tails keeps coming, you're shocked half of the time. If you believe in a fair coin and get heads again and again, no single toss shocks you."}},
                {"id": "u-loss", "type": "callout",
                 "data": {"variant": "key-idea", "label": "The loss function of classification",
                          "body": "A classifier looks at a photo and outputs probabilities $q$ over the classes. The true label is a **[[one-hot vector]]** $p$: probability 1 for the correct class, 0 for the rest. So all terms but one disappear:\n\n$$H(p, q) = -\\log q(\\text{correct class}).$$\n\nThis is the **cross-entropy loss**. ML uses natural logarithms, so the unit is the **[[nat]]**. If the model gives the correct class 70%, the loss is $-\\ln 0.7 \\approx 0.36$. At 1%, it's $4.61$.\n\n**Why this loss?** The entropy of the data doesn't depend on the model. So minimising the cross-entropy is the same as minimising the KL divergence from the data to the model, and also the same as maximising the likelihood (B1.4)."}},
                {"id": "u-viz-loss", "type": "visualizer", "title": "Cross-entropy punishes confident mistakes",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0.005, "max": 1, "label": "probability given to the correct class"},
                     "y": {"min": 0, "max": 5.5, "label": "loss"},
                     "params": [{"name": "q", "min": 0.01, "max": 1, "step": 0.01, "value": 0.7, "label": "probability of the correct class"}],
                     "functions": [{"expr": "-log(x)", "label": "cross-entropy", "color": PURPLE},
                                   {"expr": "(1 - x)^2", "label": "squared error", "color": GREY, "dashed": True}],
                     "points": [{"x": "q", "y": "-log(q)", "label": "this prediction", "color": ORANGE}],
                     "instructions": "Slide to the left. The squared error never exceeds 1, and its slope never exceeds 2. The cross-entropy grows without limit, and so does its slope. A model that is confidently wrong gets a strong push in the right direction."}}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "An untrained classifier with 10 classes gives each class a probability of about $0.1$. What cross-entropy loss (natural logarithm) do you expect at the start of training? (1 or 2 decimals)",
                          "format": "numeric", "answer": "2.303", "tolerance": 0.01,
                          "explanation": "$-\\ln 0.1 = \\ln 10 \\approx 2.303$. This is a useful check: if your training starts at 8 instead, something is wrong, for example the scale of the initial weights."}},
                {"id": "u-perp", "type": "callout",
                 "data": {"variant": "definition", "label": "Perplexity: the loss as a number of options",
                          "body": "For language models, the average cross-entropy per token is often reported as **[[perplexity]]**:\n\n$$\\text{perplexity} = e^{\\text{cross-entropy in nats}} \\quad(= 2^{\\text{cross-entropy in bits}}).$$\n\nA perplexity of 8 means that the model is, on average, as unsure as if it had to choose between 8 equally likely tokens. A perfect prediction every time gives 1. Guessing among 50,000 tokens gives 50,000.\n\nOnly compare perplexities of models that use the **same tokens** on the same text."}},
                {"id": "u-pitfall-soft", "type": "pitfall",
                 "meta": {"misconception": "Compute the softmax first, then take the logarithm. Mathematically it's the same.",
                          "correction": "On a computer it isn't. Large scores overflow in $e^z$, and tiny probabilities round to 0, so $\\log 0 = -\\infty$. Libraries therefore take the raw scores (**logits**) and compute $\\log q$ in one stable step. In PyTorch, `CrossEntropyLoss` expects logits: if you apply softmax yourself first, it is applied twice, and training becomes slow and weak without any error message."}},
                {"id": "u-we-mi", "type": "worked-example", "title": "What does the chai order tell you about the samosas?",
                 "data": [
                     {"label": "Before", "content": "In A5.3's table, samosas (0, 1, 2) have probabilities $0.4, 0.35, 0.25$. Their entropy is $H(Y) \\approx 1.56$ bits."},
                     {"label": "One cup of chai", "content": "Given $X = 1$: $0.6, 0.3, 0.1$, with entropy $\\approx 1.30$ bits."},
                     {"label": "Two cups", "content": "Given $X = 2$: $0.2, 0.4, 0.4$, with entropy $\\approx 1.52$ bits."},
                     {"label": "On average after", "content": "Each case has probability $0.5$: $H(Y \\mid X) \\approx 1.41$ bits."},
                     {"label": "Gained", "content": "$1.56 - 1.41 = 0.15$ bits. That is the **[[mutual information]]** $I(X; Y)$."}],
                 "meta": {"insight": "Mutual information is 0 only for independent variables. Unlike correlation, it also notices curved relations, such as Y = X² in A5.6."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Two directions of KL, and continuous variables",
                 "content": "**Which direction?** Fitting a simple $q$ to a complicated $p$ gives different results in the two directions. Minimising $D_{KL}(p\\,\\|\\,q)$, as in classification, punishes $q$ for missing anything that $p$ does, so $q$ spreads out to cover everything. Minimising $D_{KL}(q\\,\\|\\,p)$, as in variational inference, punishes $q$ for going where $p$ doesn't, so $q$ often settles on a single peak.\n\n**Mutual information is a KL divergence:** $I(X; Y) = D_{KL}\\big(p(x, y)\\,\\|\\,p(x)\\,p(y)\\big)$. It measures how far the joint distribution is from independence, which also shows that it can't be negative.\n\n**Continuous variables.** Replace the sum by an integral. The KL divergence keeps all its properties. The entropy of a density, however, can be negative, because a density can exceed 1 (A5.4). Among all densities with a given mean and variance, the **Gaussian** has the largest entropy: it's the most cautious choice if you know nothing else.\n\n**A formula you'll meet in VAEs:** $D_{KL}\\big(\\mathcal{N}(\\mu, \\sigma^2)\\,\\|\\,\\mathcal{N}(0, 1)\\big) = \\frac12\\big(\\mu^2 + \\sigma^2 - 1 - \\ln\\sigma^2\\big)$.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**Training a language model is compression.** The loss is the average surprise at the next token. A model that predicts text better could also compress it better.\n\n**Decision trees** choose the question with the highest **information gain**, which is the mutual information between the answer and the label (B3.5).\n\n**Distillation.** A small model learns to imitate a large one by minimising the KL divergence between their output distributions. The large model's \"70% cat, 25% lynx\" teaches more than the bare label \"cat\".\n\n**Label smoothing** replaces the target 1 by, for example, 0.9 and shares the rest among the other classes. Then infinite confidence is no longer the best strategy.\n\n**Staying close.** Many methods add a KL term to keep a new distribution near an old one: variational autoencoders, and the fine-tuning of language models with human feedback."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "Surprise is $-\\log p$. Rare events surprise more, and independent surprises add.",
                     "Entropy is the average surprise: 0 if everything is certain, $\\log K$ if $K$ outcomes are equally likely.",
                     "Cross-entropy is the average surprise when the truth is $p$ and you believe $q$.",
                     "Cross-entropy = entropy + KL. KL is never negative, is 0 only for $q = p$, and isn't symmetric.",
                     "With a one-hot label, the cross-entropy loss is $-\\log q(\\text{correct class})$. It punishes confident mistakes hard.",
                     "Perplexity is $e^{\\text{loss}}$: the equivalent number of equally likely options.",
                     "Mutual information is how much one variable reduces the uncertainty about another."],
                     "formulas": ["H(p) = -\\sum_x p(x)\\log p(x)",
                                  "H(p, q) = H(p) + D_{KL}(p\\,\\|\\,q)",
                                  "\\text{loss} = -\\ln q(\\text{correct})",
                                  "I(X; Y) = H(Y) - H(Y \\mid X)"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Right code, wrong code, wasted bits",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 3, "variable": "best", "answer": "1.5"},
                                      {"atStep": 5, "variable": "wasted", "answer": "0.25"}]}},
                {"id": "r-code-id", "type": "runnable-code", "title": "Cross-entropy = entropy + KL, for four beliefs",
                 "data": {"code": CODE_ID, "editable": True, "packages": [], "expectedOutput": OUT_ID}},
                {"id": "r-code-loss", "type": "runnable-code", "title": "Loss, squared error and perplexity",
                 "data": {"code": CODE_LOSS, "editable": True, "packages": [], "expectedOutput": OUT_LOSS}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["The correct class is the first one: $p = (1, 0, 0)$. The model says $q = (0.2, 0.5, 0.3)$.",
                                    "The loss is $H(p, q) = -\\sum_i p_i \\ln q_i$.",
                                    "The model's best guess has probability $0.5$, so the loss is $-\\ln 0.5 \\approx 0.69$.",
                                    "The model does better than an untrained one, whose loss would be $\\ln 3 \\approx 1.10$."],
                          "errorLine": 2,
                          "explanation": "The loss looks at the probability of the **correct** class, not at the model's favourite: $-\\ln 0.2 \\approx 1.61$. That's *worse* than uniform guessing."}},
                {"id": "r-matching", "type": "matching", "title": "Match the quantity to its meaning",
                 "data": {"left": ["Entropy", "Cross-entropy", "KL divergence", "Perplexity", "Mutual information"],
                          "right": ["Average surprise with the right belief", "Average surprise with belief $q$, truth $p$", "Extra surprise caused by the wrong belief", "Equivalent number of equally likely options", "Uncertainty about $Y$ removed by knowing $X$"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "The second is always the sum of the first and the third."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Surprise of an event with probability $p$", "back": "$-\\log p$."},
                     {"front": "Entropy of $K$ equally likely outcomes", "back": "$\\log K$, the maximum."},
                     {"front": "Cross-entropy in two parts", "back": "$H(p) + D_{KL}(p\\,\\|\\,q)$."},
                     {"front": "Is KL symmetric?", "back": "No."},
                     {"front": "Loss for a one-hot label", "back": "$-\\ln q(\\text{correct class})$."},
                     {"front": "Expected starting loss with $K$ classes", "back": "$\\ln K$."},
                     {"front": "Perplexity", "back": "$e^{\\text{loss}}$."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain why cross-entropy is a good loss for a classifier. Use the word \"surprise\".",
                          "minChars": 80,
                          "modelAnswer": "The loss is the model's surprise at the correct answer: minus the logarithm of the probability it gave to the true class. If it was confident and right, there's almost no surprise; if it was confident and wrong, the surprise is huge, so it gets a strong push to change. The average surprise is smallest when the model's probabilities match the true ones, because any other belief adds a positive KL divergence. So minimising it teaches honest probabilities, not only the right winner.",
                          "rubric": ["The loss is −log of the probability of the correct class (surprise)", "Confident mistakes are punished heavily", "The minimum is reached when the predicted probabilities match the true ones"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "You think of a number from 1 to 100. How many yes/no questions does a perfect questioner need at least, on average? How many does halving the range need at most?",
                 "solution": "The entropy is $\\log_2 100 \\approx 6.64$ bits, so on average at least $6.64$ questions. Halving the range needs at most 7, because $2^7 = 128 \\ge 100$."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "The gradient of the softmax cross-entropy with respect to the logits is simply $q - p$. What does that mean for a prediction that's correct with 99% confidence, and for one that's wrong with 99% confidence?",
                 "solution": "Correct: at the true class the gradient is $0.99 - 1 = -0.01$: hardly any change. Wrong: at the true class it's close to $0 - 1 = -1$ and at the wrong favourite $0.99$: nearly the largest possible push. The model learns most from its confident mistakes."},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "Weather app A says 90% rain on a day when it rains. App B says 60%. On the next day both say the same, but it stays dry. Compare the total loss of the two apps.",
                 "solution": "A: $-\\ln 0.9 - \\ln 0.1 \\approx 0.11 + 2.30 = 2.41$. B: $-\\ln 0.6 - \\ln 0.4 \\approx 0.51 + 0.92 = 1.43$. Over these two days B is better: A's one confident mistake costs more than it gained by being bold."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "An event has probability $\\frac{1}{32}$. What is its surprise in bits?",
                     "answer": "5", "hint": "$2^5 = 32$."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "What is the entropy (in bits) of a choice between 16 equally likely options?",
                     "answer": "4", "hint": "$\\log_2 16$."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "$H(p, q) = 3.2$ bits and $H(p) = 2.7$ bits. What is $D_{KL}(p\\,\\|\\,q)$?",
                     "answer": "0.5", "tolerance": 0.001, "hint": "Cross-entropy = entropy + KL."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "A classifier gives the correct class a probability of $0.5$. What is the cross-entropy loss with the natural logarithm? (2 decimals)",
                     "answer": "0.6931", "tolerance": 0.005, "hint": "$-\\ln 0.5 = \\ln 2$."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "A language model gives every correct token a probability of $0.125$. What is its perplexity?",
                     "answer": "8", "tolerance": 0.001, "hint": "It's as unsure as with 8 equally likely options."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `binary_cross_entropy(ys, qs)`: the average loss over examples with label $y \\in \\{0, 1\\}$ and predicted probability $q$ of class 1: $-[y\\ln q + (1 - y)\\ln(1 - q)]$. Keep $q$ between `eps` and `1 - eps`, so that the logarithm never sees 0.",
                     "initialCode": "import math\n\ndef binary_cross_entropy(ys, qs, eps=1e-12):\n    # TODO: clip q, compute the loss of each example, return the average\n    pass\n\nprint(binary_cross_entropy([1, 0, 1], [0.9, 0.2, 0.5]))",
                     "solution": "import math\n\ndef binary_cross_entropy(ys, qs, eps=1e-12):\n    total = 0\n    for y, q in zip(ys, qs):\n        q = min(max(q, eps), 1 - eps)\n        total -= y * math.log(q) + (1 - y) * math.log(1 - q)\n    return total / len(ys)\n\nprint(round(binary_cross_entropy([1, 0, 1], [0.9, 0.2, 0.5]), 4))",
                     "expected": "0.3406",
                     "tests": "import math\nassert abs(binary_cross_entropy([1], [0.5]) - math.log(2)) < 1e-9\nassert abs(binary_cross_entropy([0], [0.2]) + math.log(0.8)) < 1e-9, 'for label 0 the correct class has probability 1 - q'\nassert abs(binary_cross_entropy([1, 0, 1], [0.9, 0.2, 0.5]) + (math.log(0.9) + math.log(0.8) + math.log(0.5)) / 3) < 1e-9, 'average over the examples'\n_b = binary_cross_entropy([1, 0], [0.0, 0.0])\nassert math.isfinite(_b) and 13 < _b < 14.5, 'clip q before taking the logarithm'",
                     "hints": ["`min(max(q, eps), 1 - eps)` clips a number.", "Exactly one of `y` and `1 - y` is 0, so only one logarithm counts."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `perplexity(probs)`. `probs` holds the probability that a language model gave to each token that really came next.",
                     "initialCode": "import math\n\ndef perplexity(probs):\n    # TODO: average of -ln(p), then exp\n    pass\n\nprint(perplexity([0.5, 0.25, 0.125, 0.5]))",
                     "solution": "import math\n\ndef perplexity(probs):\n    loss = sum(-math.log(p) for p in probs) / len(probs)\n    return math.exp(loss)\n\nprint(round(perplexity([0.5, 0.25, 0.125, 0.5]), 3))",
                     "expected": "3.364",
                     "tests": "assert abs(perplexity([0.125] * 7) - 8) < 1e-9, 'always 1/8: as unsure as with 8 options'\nassert abs(perplexity([1, 1, 1]) - 1) < 1e-12\nassert abs(perplexity([0.5, 0.125]) - 4) < 1e-9, 'average the LOGS, not the probabilities'\nassert abs(perplexity([0.1] * 2000) - 10) < 1e-6, 'do not multiply all the probabilities: the product underflows'",
                     "hints": ["Average the surprises first.", "`math.exp` undoes the natural logarithm."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Which distribution over 4 outcomes has the largest entropy?",
                     "options": ["(1, 0, 0, 0)", "(0.7, 0.1, 0.1, 0.1)", "(0.25, 0.25, 0.25, 0.25)", "(0.5, 0.5, 0, 0)"], "correctAnswer": 2,
                     "explanation": "Equal probabilities are the hardest to predict: $\\log_2 4 = 2$ bits."},
                    {"id": "pcon-2", "question": "A model gives an event the probability 0, and then the event happens. What is the cross-entropy loss?",
                     "options": ["Infinite", "0", "1", "It depends on the other classes"], "correctAnswer": 0,
                     "explanation": "$-\\log 0 = \\infty$. This is one reason for smoothing (A5.2) and for working with logits."},
                    {"id": "pcon-3", "question": "Why does minimising the cross-entropy $H(p, q)$ over the model $q$ also minimise $D_{KL}(p\\,\\|\\,q)$?",
                     "options": ["Because KL is always 0 at the end of training", "Because KL is symmetric", "Because both are measured in nats", "Because they differ by $H(p)$, which doesn't depend on the model"], "correctAnswer": 3,
                     "explanation": "Adding a constant doesn't move the minimum."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? Select all.",
             "options": ["$H(p, q) \\ge H(p)$ for every $q$", "$D_{KL}(p\\,\\|\\,q)$ can be negative", "The entropy is largest when all outcomes are equally likely", "Rare events have a small surprise", "Independent variables have mutual information 0"],
             "correctAnswer": [0, 2, 4],
             "explanation": "KL is never negative, which gives the first statement, and rare events have a *large* surprise."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "What is the entropy of $p = (0.5, 0.25, 0.25)$ in bits?",
             "correctAnswer": "1.5", "tolerance": 0.001,
             "explanation": "$0.5 \\times 1 + 0.25 \\times 2 + 0.25 \\times 2 = 1.5$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "$D_{KL}(p\\,\\|\\,q) = D_{KL}(q\\,\\|\\,p)$ for all distributions $p$ and $q$.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: the average is taken over the first distribution. The fair coin and the 99% coin give 2.33 and 0.92 bits."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "A model gives the correct class a probability of $0.25$. What is the cross-entropy loss in **bits**?",
             "correctAnswer": "2", "tolerance": 0.001,
             "explanation": "$-\\log_2 0.25 = 2$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "Two classifiers both predict the right class for an image. A gives it 51%, B gives it 95%. What does the cross-entropy loss say?",
             "options": ["Both have loss 0, because both are right", "A has the smaller loss, because it's more careful", "The loss can't be computed for correct predictions", "B has the smaller loss, because it was less surprised by the correct answer"], "correctAnswer": 3,
             "explanation": "$-\\ln 0.95 \\approx 0.05$ against $-\\ln 0.51 \\approx 0.67$. Accuracy sees no difference; cross-entropy does."},
            {"id": "q6", "type": "numerical", "dimension": "Practical",
             "question": "An untrained classifier has 1,000 classes. Around which value should its cross-entropy loss (natural logarithm) start? (1 or 2 decimals)",
             "correctAnswer": "6.908", "tolerance": 0.01,
             "explanation": "$\\ln 1000 \\approx 6.908$: every class gets a probability of about $\\frac{1}{1000}$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This PyTorch classifier learns very slowly, and its loss never gets close to 0, although there's no error message. What's wrong?",
             "code": "probs = torch.softmax(model(x), dim=1)\nloss = nn.CrossEntropyLoss()(probs, y)",
             "options": ["`dim=1` should be `dim=0`", "`CrossEntropyLoss` already applies log-softmax; pass the raw logits `model(x)`", "The labels must be one-hot vectors", "It should use the squared error"], "correctAnswer": 1,
             "explanation": "Applying softmax twice squeezes the scores into the range 0 to 1, so the model can never look confident. With 10 classes the loss can't fall below about 1.46."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "During training, the validation accuracy stays at 91%, but the validation cross-entropy loss keeps **rising**. What is the best reading?",
             "options": ["The model is improving", "The validation set must be mislabelled", "The model makes about as many mistakes as before, but becomes more and more confident in them: it's overfitting and its probabilities can't be trusted", "Accuracy and loss are the same thing, so there's a bug"], "correctAnswer": 2,
             "explanation": "Accuracy only asks who wins; the loss also asks how confident the model was. Stop early, regularise, or calibrate the probabilities."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps for computing the average cross-entropy loss from logits.",
             "items": ["Average over the examples", "Compute the log-probabilities with a stable log-softmax", "Take minus the log-probability of the correct class", "Subtract the largest logit in each row"],
             "correctAnswer": [3, 1, 2, 0],
             "explanation": "Shift, log-softmax, pick, average."},
            {"id": "q10", "type": "interview", "dimension": "Theory",
             "question": "An interviewer asks: *\"Why do we train classifiers with cross-entropy instead of squared error or accuracy?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["It is the negative log-likelihood of the labels, and minimising it minimises the KL divergence from the data to the model, so the ideal output is the true probabilities",
                               "With softmax or sigmoid the gradient is $q - p$: confident mistakes get a strong gradient, while the squared error's gradient vanishes there",
                               "Accuracy is a step function with zero gradient almost everywhere, so it can't be used for gradient descent; it's a metric, not a loss"],
             "explanation": "Theory, gradients, and why accuracy doesn't work."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Measure surprise.** Build the three quantities of this chapter, check the identity that connects them, and then use them for two real jobs: training a classifier and choosing a question.\n\n1. `entropy`, `cross_entropy` and `kl`, in bits. Write each from its own formula and verify $H(p, q) = H(p) + D_{KL}(p\\,\\|\\,q)$ on random distributions. Zeros need care: $0\\log 0$ counts as 0, but a belief of 0 in something that happens costs $\\infty$.\n2. `cross_entropy_loss`: the loss that trains classifiers, computed from raw scores, without overflow.\n3. `information_gain`: which tells you more about the samosa orders, the weather or the time of day? A decision tree asks exactly this question at every step.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Three quantities, one identity", "description": "Entropy, cross-entropy and KL in bits, with zeros handled.", "tests": M1_TESTS},
                {"id": "m2", "title": "The classification loss", "description": "Stable cross-entropy from logits.", "tests": M2_TESTS},
                {"id": "m3", "title": "Information gain", "description": "Mutual information from two lists of values.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
# r-p1, r-p3, q5, q7
assert round(math.log2(100), 2) == 6.64
assert (round(-math.log(0.9) - math.log(0.1), 2), round(-math.log(0.6) - math.log(0.4), 2)) == (2.41, 1.43)
assert (round(-math.log(0.95), 2), round(-math.log(0.51), 2)) == (0.05, 0.67)
assert round(-math.log(math.e / (math.e + 9)), 2) == 1.46
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], _q["id"]

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(chapter, f, indent=2, ensure_ascii=False)
    f.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
