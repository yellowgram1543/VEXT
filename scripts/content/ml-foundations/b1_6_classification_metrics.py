"""
Generates B1.6 "Classification Metrics" (topics as in ISLP Ch. 4 and Geron Ch. 3, written in our own words).

Run from the repo root:
    python3 scripts/content/ml-foundations/b1_6_classification_metrics.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "ml-foundations", "chapters", "06-classification-metrics.json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def near(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


def prf(tp, fp, fn):
    return tp / (tp + fp), tp / (tp + fn), 2 * tp / (2 * tp + fp + fn)


def pairs(pos, neg):
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / len(pos) / len(neg)


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
assert 6 + 2 + 4 + 88 == 100 and (6 + 88) / 100 == 0.94
p, r, f = prf(6, 2, 4)
assert (p, r) == (0.75, 0.6) and round(f, 2) == 0.67
p, r, f = prf(9, 6, 3)
assert (p, r) == (0.6, 0.75) and round(f, 2) == 0.67
assert round(2 * 1.0 * 0.02 / 1.02, 2) == 0.04 and round((1 + 0.02) / 2, 2) == 0.51
assert pairs([0.9, 0.6], [0.7, 0.2]) == 0.75 and pairs([0.8, 0.5], [0.6, 0.3]) == 0.75
assert 0.9 * 100 == 90 and 0.01 * 99_900 == 999 and round(90 / (90 + 999), 3) == 0.083
assert 30 / 40 == 0.75 and 18 / 24 == 0.75 and near(2 * 0.4 * 0.6 / (0.4 + 0.6), 0.48) and 9 / 180 == 0.05 and 1 / 10 == 0.1
assert 12 / 15 == 0.8 and 12 / 20 == 0.6
POS = [0.95, 0.9, 0.85, 0.7, 0.65, 0.55, 0.4, 0.3]
NEG = [0.8, 0.6, 0.48, 0.45, 0.35, 0.25, 0.2, 0.15, 0.12, 0.1, 0.05, 0.02]
at = lambda t: (sum(s >= t for s in POS), sum(s >= t for s in NEG))
assert at(0.5) == (6, 2) and at(0.28) == (8, 5) and at(0.82) == (3, 0)
assert round(8 / 13, 2) == 0.62 and round(3 / 8, 2) == 0.38
print("auc of the slider data:", pairs(POS, NEG))

TRACE_CODE = """tp, fp, fn, tn = 6, 2, 4, 88
accuracy = (tp + tn) / (tp + fp + fn + tn)
precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = round(2 * tp / (2 * tp + fp + fn), 2)"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {k: v for k, v in ns.items() if k != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[2]["vars"]["precision"] == 0.75 and TRACE[3]["vars"]["recall"] == 0.6 and TRACE[4]["vars"]["f1"] == 0.67
for step, note in zip(TRACE, [
        "100 milk cans, 10 of them spoiled. The detector raised 8 alarms.",
        "94% correct. But \"always fine\" would already give 90%.",
        "Of 8 alarms, 6 were justified.",
        "Of 10 spoiled cans, 6 were found. Four slipped through!",
        "One number that is only high if precision and recall are both high."]):
    step["note"] = note

CODE_THRESH = """spoiled = [0.95, 0.9, 0.85, 0.7, 0.65, 0.55, 0.4, 0.3]
fine = [0.8, 0.6, 0.48, 0.45, 0.35, 0.25, 0.2, 0.15, 0.12, 0.1, 0.05, 0.02]

print('threshold   TP   FP   FN   TN   precision   recall     F1')
for t in [0.9, 0.7, 0.5, 0.3, 0.1]:
    tp = sum(s >= t for s in spoiled)
    fp = sum(s >= t for s in fine)
    fn, tn = len(spoiled) - tp, len(fine) - fp
    precision, recall = tp / (tp + fp), tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall)
    print(f'{t:>9}   {tp:>2}   {fp:>2}   {fn:>2}   {tn:>2}   {precision:>9.2f}   {recall:>6.2f}   {f1:.2f}')

wins = sum((s > f) + 0.5 * (s == f) for s in spoiled for f in fine)
print('AUC =', round(wins / (len(spoiled) * len(fine)), 3))"""

CODE_RARE = """import random
random.seed(0)

def evaluate(n_pos, n_neg, threshold=1.0):
    pos = [random.gauss(2, 1) for _ in range(n_pos)]       # the same detector in every row
    neg = [random.gauss(0, 1) for _ in range(n_neg)]
    sample = [(random.choice(pos), random.choice(neg)) for _ in range(20000)]
    auc = sum(p > n for p, n in sample) / len(sample)
    tp, fp = sum(s >= threshold for s in pos), sum(s >= threshold for s in neg)
    return auc, tp / n_pos, fp / n_neg, tp / (tp + fp)

print('positives : negatives    AUC   recall   false alarm rate   precision')
for n_pos, n_neg in [(5000, 5000), (5000, 50000), (500, 50000)]:
    auc, recall, fpr, precision = evaluate(n_pos, n_neg)
    print(f'{n_pos:>9} : {n_neg:<9}   {auc:.2f}   {recall:>6.2f}   {fpr:>16.2f}   {precision:>9.2f}')"""

OUT_THRESH, OUT_RARE = run(CODE_THRESH), run(CODE_RARE)
print(OUT_THRESH, OUT_RARE, sep="\n")
_r = [[float(v) for v in row.split(":")[1].split()[1:]] for row in OUT_RARE.split("\n")[1:]]
assert max(x[0] for x in _r) - min(x[0] for x in _r) <= 0.03 and _r[0][3] > 0.8 and _r[2][3] < 0.1

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np

# y holds the truth: 1 = spoiled (positive), 0 = fine (negative)


def confusion(y, pred):
    # TODO: return (tp, fp, fn, tn) as four integers. pred holds 0 or 1.
    pass


def precision_recall_f1(y, pred):
    # TODO: return the three values. If a denominator is 0, use 0.0 for this value.
    pass


def roc_points(y, scores):
    # TODO: the rule is "alarm if score >= t". Start with the point (0.0, 0.0).
    # Then use every DIFFERENT score as t, from the largest to the smallest, and add the point
    # (false positive rate, true positive rate) each time. Return the list of points.
    pass


def auc(points):
    # TODO: the area under the line through the points: add up the trapezoids
    #   (x1 - x0) * (y0 + y1) / 2
    pass


def auc_pairs(y, scores):
    # TODO: the share of all (positive, negative) pairs in which the positive has the larger score.
    # Count a tie as one half. The result must be the same as auc(roc_points(y, scores)).
    pass


def best_threshold(y, scores, cost_fp, cost_fn):
    # TODO: try the thresholds infinity (never an alarm) and then every different score, from large to small.
    # Return (threshold, cost) with the smallest total cost. With a tie, keep the larger threshold.
    pass


y = np.array([1, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0])
scores = np.array([0.95, 0.9, 0.8, 0.7, 0.65, 0.6, 0.55, 0.45, 0.35, 0.3, 0.2, 0.1])
print("confusion at 0.5:", confusion(y, (scores >= 0.5).astype(int)))
print("precision, recall, F1:", precision_recall_f1(y, (scores >= 0.5).astype(int)))
points = roc_points(y, scores)
if points:
    grid = [[" "] * 31 for _ in range(11)]
    for fpr, tpr in points:
        grid[10 - round(tpr * 10)][round(fpr * 30)] = "o"
    print("ROC curve (false alarms to the right, hits upwards):")
    print("\\n".join("|" + "".join(row) for row in grid))
    print("AUC:", auc(points), "=", auc_pairs(y, scores))
print("missing a spoiled can costs 10, a false alarm costs 1:", best_threshold(y, scores, 1, 10))
print("both cost the same:", best_threshold(y, scores, 1, 1))
'''
M1_TESTS = """_y, _p = [1, 1, 1, 0, 0, 0, 0, 1], [1, 0, 1, 1, 0, 0, 0, 0]
_c = confusion(_y, _p)
assert _c is not None, 'confusion returns nothing yet'
assert tuple(_c) == (2, 1, 2, 3), 'the order is tp, fp, fn, tn'
_r = precision_recall_f1(_y, _p)
assert _r is not None, 'precision_recall_f1 returns nothing yet'
assert abs(_r[0] - 2 / 3) < 1e-12, 'precision: how many ALARMS were right?'
assert abs(_r[1] - 0.5) < 1e-12, 'recall: how many of the real POSITIVES were found?'
assert abs(_r[2] - 4 / 7) < 1e-12, 'F1 is the harmonic mean, not the ordinary one'
assert tuple(precision_recall_f1([1, 0], [0, 0])) == (0, 0, 0), 'no alarm at all: avoid the division by zero'
assert tuple(precision_recall_f1([0, 0], [1, 0])) == (0, 0, 0)"""
M2_TESTS = """import numpy as np
_y, _s = np.array([0, 1, 0, 1]), np.array([0.2, 0.9, 0.7, 0.6])
_p = roc_points(_y, _s)
assert _p is not None, 'roc_points returns nothing yet'
assert np.allclose(_p, [(0, 0), (0, 0.5), (0.5, 0.5), (0.5, 1), (1, 1)]), 'each point is (false positive rate, true positive rate)'
_t = roc_points([1, 0, 1, 0], [0.5, 0.5, 0.9, 0.1])
assert np.allclose(_t, [(0, 0), (0, 0.5), (0.5, 1), (1, 1)]), 'equal scores cross the threshold together: one point for each DIFFERENT score'
_a = auc(_p)
assert _a is not None, 'auc returns nothing yet'
assert abs(_a - 0.75) < 1e-12
assert abs(auc([(0, 0), (1, 1)]) - 0.5) < 1e-12, 'use trapezoids, not rectangles'
assert abs(auc(roc_points([1, 1, 0, 0], [4, 3, 2, 1])) - 1) < 1e-12 and abs(auc(roc_points([0, 0, 1, 1], [4, 3, 2, 1]))) < 1e-12"""
M3_TESTS = """import numpy as np
_v = auc_pairs([0, 1, 0, 1], [0.2, 0.9, 0.7, 0.6])
assert _v is not None, 'auc_pairs returns nothing yet'
assert abs(_v - 0.75) < 1e-12
assert abs(auc_pairs([1, 0, 1, 0], [0.5, 0.5, 0.9, 0.1]) - 0.875) < 1e-12, 'a tie counts one half'
_r = np.random.default_rng(0)
_y = _r.integers(0, 2, 60)
_s = np.round(_r.normal(_y, 1), 1)
assert abs(auc_pairs(_y, _s) - auc(roc_points(_y, _s))) < 1e-9, 'both ways must give the same AUC'
_y, _s = [1, 0, 1, 0, 0], [0.9, 0.8, 0.6, 0.4, 0.2]
_b = best_threshold(_y, _s, 1, 10)
assert _b is not None, 'best_threshold returns nothing yet'
assert tuple(_b) == (0.6, 1), 'misses are expensive: catch both positives and accept one false alarm'
assert tuple(best_threshold(_y, _s, 10, 1)) == (0.9, 1), 'false alarms are expensive: be careful'
assert tuple(best_threshold(_y, _s, 1, 1)) == (0.9, 1), 'with a tie, keep the larger threshold'
assert tuple(best_threshold([0, 0, 1], [0.9, 0.8, 0.1], 5, 1)) == (np.inf, 1), 'sometimes it is cheapest to never raise an alarm'"""
_ns = {}
_sol = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "06-classification-metrics.apply.py"), encoding="utf-8").read()
exec(_sol, _ns)
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)
print(run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("y = np.array([1, 1, 0"):]))

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "mf-classification-metrics",
    "slug": "06-classification-metrics",
    "title": "Classification Metrics",
    "glossary": [
        {"term": "confusion matrix", "definition": "A table that counts how often each true class was given each predicted class."},
        {"term": "accuracy", "definition": "The share of correct predictions."},
        {"term": "precision", "definition": "Of all alarms, how many were right? $\\frac{TP}{TP + FP}$."},
        {"term": "recall", "definition": "Of all real positives, how many were found? $\\frac{TP}{TP + FN}$. Also called true positive rate or sensitivity."},
        {"term": "F1 score", "definition": "The harmonic mean of precision and recall. It's only high if both are."},
        {"term": "threshold", "definition": "The score from which on the model says \"positive\"."},
        {"term": "false positive rate", "definition": "Of all real negatives, how many raised a false alarm? $\\frac{FP}{FP + TN}$."},
        {"term": "ROC curve", "definition": "The true positive rate against the false positive rate, for all thresholds."},
        {"term": "AUC", "definition": "The area under the ROC curve: the probability that a random positive gets a higher score than a random negative."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "The 90% Detector",
                 "content": "Every morning, 100 cans of milk arrive at the market. About 10 of them are spoiled. A salesman offers Meena a detector: \"90% accuracy, guaranteed!\"\n\nShe tries it. The little lamp shows green. Green. Green. A hundred times green. \"It never says 'spoiled'!\" she protests. \"But it was right for 90 cans out of 100,\" says the salesman. He isn't lying.\n\nThe detector is useless, and yet the number is true. For classification, a single percentage can hide everything that matters. We need better questions: How many of the spoiled cans does it find? And if it raises an alarm, can I believe it?"},
                {"id": "u-four", "type": "callout",
                 "data": {"variant": "definition", "label": "Four things that can happen",
                          "body": "Call the class you're looking for **positive** (here: spoiled). Then every prediction falls into one of four groups:\n\n- **TP**, true positive: spoiled, and the alarm rang. ✓\n- **FP**, false positive: fine, but the alarm rang. *False alarm.*\n- **FN**, false negative: spoiled, but no alarm. *Missed.*\n- **TN**, true negative: fine, and no alarm. ✓\n\nThe second word is what the model **said**, and the first word says whether that was right. \"Positive\" doesn't mean \"good\", only \"what we're looking for\"."}},
                {"id": "u-matrix", "type": "comparison", "title": "The confusion matrix of a real detector",
                 "data": {"headers": ["", "Model says: spoiled", "Model says: fine", "Total"],
                          "items": [["**Really spoiled**", "6 (TP)", "4 (FN)", "10"], ["**Really fine**", "2 (FP)", "88 (TN)", "90"], ["**Total**", "8", "92", "100"]]}},
                {"id": "u-acc", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Accuracy, and when it fails",
                          "body": "The table above is called a **[[confusion matrix]]**. The **[[accuracy]]** adds up the correct ones:\n\n$$\\text{accuracy} = \\frac{TP + TN}{\\text{all}} = \\frac{6 + 88}{100} = 0.94.$$\n\nThat sounds great. But the lamp that's always green has $0.90$. When one class is much more frequent, accuracy mainly measures how frequent it is. Always compare it with the baseline \"always the most frequent class\" (B1.1)."}},
                {"id": "u-pr", "type": "callout",
                 "data": {"variant": "definition", "label": "Precision and recall",
                          "body": "**[[precision]]**: can I trust an alarm?\n\n$$\\text{precision} = \\frac{TP}{TP + FP}$$\n\n**[[recall]]**: does it find what I'm looking for?\n\n$$\\text{recall} = \\frac{TP}{TP + FN}$$\n\nBoth have TP on top. Precision divides by everything the model *called* positive (a column of the table), and recall by everything that *is* positive (a row)."}},
                {"id": "u-we", "type": "worked-example", "title": "The detector in numbers",
                 "data": [
                     {"label": "Precision", "content": "8 alarms, 6 of them right: $\\frac{6}{8} = 0.75$. One alarm in four is false."},
                     {"label": "Recall", "content": "10 spoiled cans, 6 of them found: $\\frac{6}{10} = 0.6$. Four spoiled cans end up in the chai!"},
                     {"label": "The green lamp", "content": "It finds 0 of 10, so its recall is 0. Now everybody can see that it's useless."}],
                 "meta": {"insight": "94% accuracy, and still 40% of the spoiled cans get through."}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: read a confusion matrix",
                 "data": {"steps": [
                     {"content": "Another detector: $TP = 9$, $FP = 6$, $FN = 3$, $TN = 82$."},
                     {"blank": True, "prompt": "How many cans were really spoiled? $\\;?$", "format": "numeric", "answer": "12"},
                     {"blank": True, "prompt": "Precision $= \\;?$", "format": "numeric", "answer": "0.6", "tolerance": 0.001},
                     {"blank": True, "prompt": "Recall $= \\;?$", "format": "numeric", "answer": "0.75", "tolerance": 0.001}],
                     "explanation": "It finds more (75%), but more of its alarms are false (40%). Which detector is better depends on what the two mistakes cost."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "A detector gives every can a score from 0 to 1, and rings from 0.5 on. You lower this limit to 0.2. What happens?",
                 "data": {"options": ["Precision and recall both rise", "Recall rises or stays the same, and precision usually falls", "Recall falls", "Nothing, the model is the same"],
                          "answer": "Recall rises or stays the same, and precision usually falls.",
                          "explanation": "The alarm rings more often. No spoiled can that was found before gets lost, and more may be added. But more fine cans are also hit."}},
                {"id": "u-thr", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Most models give scores, and you choose the threshold",
                          "body": "Classifiers usually don't say \"yes\" or \"no\", but give a score or a probability. Only the **[[threshold]]** turns it into a decision. The common value $0.5$ isn't a law of nature.\n\n- **Low threshold:** many alarms. High recall, low precision.\n- **High threshold:** few alarms, only when it's very sure. High precision, low recall.\n\nSo precision and recall belong to a model *together with* a threshold."}},
                {"id": "u-viz-thr", "type": "visualizer", "title": "Move the threshold",
                 "data": {"lens": "threshold-slider", "visualizerData": {
                     "scores": {"positive": POS, "negative": NEG}, "threshold": 0.5, "show": ["histogram", "confusion", "metrics", "roc"],
                     "instructions": "8 spoiled cans (positive) and 12 fine ones. At $0.5$: 6 found, 2 false alarms. Lower the threshold to $0.28$: all 8 are found, but now there are 5 false alarms. Raise it to $0.82$: no false alarm at all, but only 3 of 8 are found. Watch how the point walks along the ROC curve."}}},
                {"id": "u-f1", "type": "callout",
                 "data": {"variant": "definition", "label": "F1: one number for both",
                          "body": "Sometimes you need a single number. The **[[F1 score]]** is the *harmonic* mean of precision $P$ and recall $R$:\n\n$$F_1 = \\frac{2PR}{P + R} = \\frac{2\\,TP}{2\\,TP + FP + FN}.$$\n\nWhy not the ordinary mean? Take a detector that rings only once, although 50 cans are spoiled, and is right this one time: $P = 1$ and $R = \\frac{1}{50} = 0.02$. The ordinary mean is $0.51$, which looks acceptable. $F_1 \\approx 0.04$ shows the truth. The harmonic mean stays close to the **smaller** of the two values.\n\nTrue negatives don't appear in $F_1$ at all."}},
                {"id": "u-table", "type": "comparison", "title": "Which mistake is worse?",
                 "data": {"headers": ["Task", "Worse mistake", "Aim for", "Threshold"],
                          "items": [["Screening for a serious illness", "missing a sick person", "high recall", "low"],
                                    ["Spam filter", "an important email disappears", "high precision", "high"],
                                    ["Smoke detector", "missing a fire", "high recall", "low"],
                                    ["Automatically blocking user accounts", "blocking an innocent person", "high precision", "high"]]}},
                {"id": "u-roc", "type": "callout",
                 "data": {"variant": "definition", "label": "The ROC curve: all thresholds at once",
                          "body": "To judge a model independently of the threshold, compute two rates for *every* threshold:\n\n- the **true positive rate** $\\frac{TP}{TP + FN}$ (that's the recall)\n- the **[[false positive rate]]** $\\frac{FP}{FP + TN}$\n\nDraw the first upwards and the second to the right, and you get the **[[ROC curve]]**. It runs from $(0, 0)$, never an alarm, to $(1, 1)$, always an alarm.\n\n- A perfect model goes straight up to $(0, 1)$.\n- Pure guessing gives the diagonal."}},
                {"id": "u-auc", "type": "callout",
                 "data": {"variant": "theorem", "label": "What the AUC means",
                          "body": "The **[[AUC]]** is the area under the ROC curve. It has a very clear meaning:\n\n**Pick a random positive and a random negative. The AUC is the probability that the positive has the higher score** (a tie counts half).\n\n1 is perfect, and $0.5$ is guessing. Below $0.5$, the model ranks the wrong way round.\n\nExample: positives $0.9$ and $0.6$, negatives $0.7$ and $0.2$. Of the four pairs, three are in the right order, and only $0.6$ against $0.7$ isn't. So the AUC is $\\frac34$.",
                          "proof": "Lower the threshold step by step. At every positive, the curve goes up by $\\frac{1}{n_+}$, and at every negative, it goes right by $\\frac{1}{n_-}$. Each step to the right adds a strip of area. Its height is the share of positives that have already been passed, and those are exactly the ones with a higher score than this negative. Added up over all negatives, that's the share of correctly ordered pairs."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "$TP = 30$, $FN = 10$, $FP = 60$. What is the recall?",
                          "format": "numeric", "answer": "0.75", "tolerance": 0.001,
                          "explanation": "$\\frac{30}{30 + 10} = 0.75$. The false alarms don't matter for the recall, but they ruin the precision ($\\frac{30}{90}$)."}},
                {"id": "u-viz-roc", "type": "visualizer", "title": "A larger test: how well are the classes separated?",
                 "data": {"lens": "threshold-slider", "visualizerData": {
                     "scores": {"generate": {"nPos": 80, "nNeg": 160, "separation": 1.5, "seed": 3}}, "threshold": 0.5, "show": ["histogram", "metrics", "roc"],
                     "instructions": "With 240 cans, the ROC curve gets smoother. Where the two histograms overlap, every threshold makes mistakes. The AUC doesn't change when you move the threshold, because it belongs to the model and not to the decision."}}},
                {"id": "u-counter", "type": "counterexample", "title": "A wonderful AUC and useless alarms",
                 "meta": {"misconception": "With a high AUC and few false alarms in percent, the alarms can be trusted.",
                          "correction": "Suppose 100 of 100,000 payments are fraud. A model finds 90% of them and raises a false alarm for only 1% of the honest ones. That's 90 hits and 999 false alarms: a precision of about 8%. Eleven out of twelve alarms are wrong! The ROC curve doesn't show this, because the false positive rate divides by the huge number of negatives. When positives are rare, look at precision and recall."}},
                {"id": "u-viz-base", "type": "visualizer", "title": "The rarer the class, the lower the precision",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 0.5, "label": "share of positives"},
                     "y": {"min": 0, "max": 1.05, "label": "precision"},
                     "params": [{"name": "r", "min": 0.1, "max": 1, "step": 0.05, "value": 0.9, "label": "recall"},
                                {"name": "f", "min": 0.005, "max": 0.3, "step": 0.005, "value": 0.05, "label": "false positive rate"},
                                {"name": "s", "min": 0.001, "max": 0.5, "step": 0.001, "value": 0.1, "label": "your share of positives"}],
                     "functions": [{"expr": "r*x/(r*x + f*(1 - x))", "label": "precision", "color": PURPLE}],
                     "points": [{"x": "s", "y": "r*s/(r*s + f*(1 - s))", "label": "you are here", "color": ORANGE}],
                     "instructions": "The detector itself stays the same: fixed recall and fixed false positive rate. Only the share of positives changes. Move it from $0.5$ down to $0.01$, and watch the precision collapse. So a precision measured on balanced test data says nothing about a world in which the class is rare. This is Bayes' rule from A5.2."}}},
                {"id": "u-prc", "type": "callout",
                 "data": {"variant": "key-idea", "label": "The precision–recall curve",
                          "body": "For rare classes, draw the precision against the recall for all thresholds. The baseline here isn't a diagonal, but a horizontal line at the share of positives: with 1% fraud, guessing has a precision of 1%.\n\nThe area under this curve is often called *average precision*. Use it instead of the ROC AUC when positives are rare and you care about them most."}},
                {"id": "u-cost", "type": "callout",
                 "data": {"variant": "theorem", "label": "The best threshold from the costs",
                          "body": "If the model's scores are honest probabilities, then you can compute the best threshold. A false alarm costs $c_{FP}$, and a miss costs $c_{FN}$. Ring the alarm if the probability is at least\n\n$$t = \\frac{c_{FP}}{c_{FP} + c_{FN}}.$$\n\nIf a miss is 9 times as expensive as a false alarm, then $t = 0.1$: an alarm is worth it from a suspicion of 10%.",
                          "proof": "For a case with the probability $p$ of being positive, an alarm costs $(1 - p)\\,c_{FP}$ on average, and no alarm costs $p\\,c_{FN}$. The alarm is cheaper if $(1 - p)\\,c_{FP} \\le p\\,c_{FN}$. Solve this for $p$."}},
                {"id": "u-pitfall-thr", "type": "pitfall",
                 "meta": {"misconception": "I choose the best threshold on the test data and report the F1 score from there.",
                          "correction": "Choosing a threshold is a decision, so it belongs to the *validation* data (B1.2). If you choose it on the test data, the reported value is too good. Fix the threshold first, and then measure once on the test set."}},
                {"id": "u-pitfall-pos", "type": "pitfall",
                 "meta": {"misconception": "Precision and recall are properties of the model alone.",
                          "correction": "They also depend on which class you call positive. For \"fine\" as the positive class, our detector has a precision of $\\frac{88}{92} \\approx 0.96$ and a recall of $\\frac{88}{90} \\approx 0.98$. That sounds much better, although nothing has changed. So always say which class is meant. Usually it's the rare one you're looking for."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "More than two classes, and honest probabilities",
                 "content": "**Several classes.** With $K$ classes, the confusion matrix has $K \\times K$ cells, and the diagonal holds the correct ones. Compute precision, recall and F1 for each class against all others. Then average:\n\n- **macro:** the ordinary mean over the classes. Every class counts equally, also the rare ones.\n- **micro:** first add up all TP, FP and FN. Frequent classes dominate. If every example has exactly one class, micro-F1 is simply the accuracy.\n\n**$F_\\beta$.** If recall matters more to you than precision, use $F_\\beta$ with $\\beta > 1$. $F_2$ treats recall as twice as important.\n\n**Calibration.** The AUC only looks at the *order* of the scores. If you square all (positive) scores, the AUC stays the same. For decisions based on costs, though, a \"0.8\" must really mean 80%. To check, collect all cases with scores around 0.8 and see whether about 80% of them are positive. A model like this is called **calibrated**. The cross-entropy (A5.11) punishes badly calibrated probabilities, while accuracy, F1 and AUC don't.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**Medicine.** A first screening aims for high recall, and a second, more expensive test then sorts out the false alarms. Two steps, two different thresholds.\n\n**Search engines.** Nobody reads page 500. What counts is the precision among the first ten results, called *precision at 10*.\n\n**Content moderation.** With millions of posts per day, even 1% false alarms affects tens of thousands of innocent people.\n\n**Fairness.** The same model can have a recall of 90% for one group of people and 60% for another. The overall value hides this. Compute the metrics for each group separately.\n\n**Training.** Accuracy and F1 jump in steps, so they have no useful gradient. Classifiers are trained with the cross-entropy (B2.5) and *judged* with the metrics of this chapter.\n\n**Imbalanced data.** What you can do in training when one class is rare is the topic of B6.4."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "The confusion matrix counts TP, FP, FN and TN. Everything else follows from it.",
                     "Accuracy misleads if one class is rare. Compare it with the baseline.",
                     "Precision: can I trust an alarm? Recall: is everything found?",
                     "The threshold trades one for the other. Choose it by the costs, on validation data.",
                     "F1 is the harmonic mean: only high if both are high.",
                     "AUC: the probability that a random positive ranks above a random negative.",
                     "For rare classes, look at precision and recall, not only at the ROC curve."],
                     "formulas": ["P = \\frac{TP}{TP + FP}",
                                  "R = \\frac{TP}{TP + FN}",
                                  "F_1 = \\frac{2PR}{P + R}",
                                  "t = \\frac{c_{FP}}{c_{FP} + c_{FN}}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "From four counts to four metrics",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 2, "variable": "precision", "answer": "0.75"},
                                      {"atStep": 3, "variable": "recall", "answer": "0.6"}]}},
                {"id": "r-code-thresh", "type": "runnable-code", "title": "Five thresholds, one model",
                 "data": {"code": CODE_THRESH, "editable": True, "packages": [], "expectedOutput": OUT_THRESH}},
                {"id": "r-code-rare", "type": "runnable-code", "title": "The same detector in three different worlds",
                 "data": {"code": CODE_RARE, "editable": True, "packages": [], "expectedOutput": OUT_RARE}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["A test finds 95% of all sick people (recall).",
                                    "It raises a false alarm for 5% of the healthy ones.",
                                    "My test was positive, so I'm sick with a probability of 95%.",
                                    "I should start the treatment right away."],
                          "errorLine": 2,
                          "explanation": "The recall answers \"sick → positive?\". The question here is \"positive → sick?\", which is the precision, and it depends on how common the illness is. If 1 in 1,000 people has it, then 1,000 people give about 1 hit and 50 false alarms, so the probability is only about 2%. A second test is needed."}},
                {"id": "r-matching", "type": "matching", "title": "Match the question to the metric",
                 "data": {"left": ["\"If the alarm rings, is it true?\"", "\"Do we catch them all?\"", "\"How many innocent cases get an alarm?\"", "\"How well does the model rank, whatever the threshold?\"", "\"One number that needs both to be high\""],
                          "right": ["Precision", "Recall", "False positive rate", "AUC", "F1 score"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Look at the denominator: alarms, positives, negatives."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "False negative", "back": "It was positive, but the model said negative: missed."},
                     {"front": "Precision", "back": "$\\frac{TP}{TP + FP}$: how many alarms are right."},
                     {"front": "Recall", "back": "$\\frac{TP}{TP + FN}$: how many positives are found."},
                     {"front": "Lower threshold: what happens to the recall?", "back": "It rises or stays the same."},
                     {"front": "AUC = 0.5", "back": "The ranking is no better than guessing."},
                     {"front": "Why is accuracy dangerous with rare classes?", "back": "Always saying \"negative\" already gives a high value."},
                     {"front": "A miss is 4 times as expensive as a false alarm. Best threshold?", "back": "$\\frac{1}{1 + 4} = 0.2$, for honest probabilities."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain the difference between precision and recall with the example of a fisherman's net.",
                          "minChars": 80,
                          "modelAnswer": "The fisherman wants tuna. Recall asks: of all the tuna in the lake, how much is in my net? Precision asks: of everything in my net, how much is tuna? A huge net catches nearly all the tuna, but also boots and seaweed: high recall, low precision. A small, careful net brings up only tuna, but most of it stays in the lake.",
                          "rubric": ["Recall: share of all the wanted things that is caught", "Precision: share of the catch that is wanted", "Shows the trade-off between them"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "help",
                 "instruction": "A hospital has two models for detecting a dangerous infection. A: precision 0.9, recall 0.5. B: precision 0.3, recall 0.95. A positive result leads to a harmless blood test. Which one do you recommend?",
                 "solution": "B. A misses half of the infections, which can be deadly. B's false alarms only cost an extra blood test, and that test sorts them out. The F1 scores ($0.64$ for A and $0.46$ for B) would suggest A, because F1 treats both mistakes as equally bad. Here they aren't."},
                {"id": "r-p2", "iconName": "calculator",
                 "instruction": "Of 10,000 emails, 2,000 are spam. A filter marks 1,900 as spam, and 1,880 of these really are. Compute precision, recall and accuracy.",
                 "solution": "$TP = 1880$, $FP = 20$, $FN = 120$, $TN = 7980$. Precision: $\\frac{1880}{1900} \\approx 0.989$. Recall: $\\frac{1880}{2000} = 0.94$. Accuracy: $\\frac{1880 + 7980}{10000} = 0.986$. A good filter: some spam gets through, but only 20 of 8,000 real emails are lost. Whether that's few enough is for the users to decide."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "A team reports: \"On our balanced test set (50% fraud), precision is 95%.\" In reality, 0.2% of payments are fraud. What do you point out?",
                 "solution": "The precision will be much lower in reality. With 95% precision at 50:50, there are about 5 false alarms for every 95 hits. In reality, there are about 500 times as many honest payments as frauds, so for the same 95 hits, there are about 2,500 false alarms, and the precision is around 4%. Test with the real share, or convert the numbers with the recall and the false positive rate."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "Of 100 cases, $TP = 20$ and $TN = 70$. What is the accuracy?",
                     "answer": "0.9", "tolerance": 0.001, "hint": "$\\frac{TP + TN}{\\text{all}}$."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "A model raises 24 alarms, and 18 of them are right. What is its precision?",
                     "answer": "0.75", "tolerance": 0.001, "hint": "Right alarms divided by all alarms."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "Precision $0.4$ and recall $0.6$. What is the F1 score?",
                     "answer": "0.48", "tolerance": 0.001, "hint": "$\\frac{2PR}{P + R}$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "Of 180 negatives, 9 raised a false alarm. What is the false positive rate?",
                     "answer": "0.05", "tolerance": 0.0005, "hint": "$\\frac{FP}{FP + TN}$, and $FP + TN = 180$."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "A miss costs 9 times as much as a false alarm. From which probability on should the alarm ring?",
                     "answer": "0.1", "tolerance": 0.001, "hint": "$\\frac{c_{FP}}{c_{FP} + c_{FN}}$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `count_matrix(truth, pred, classes)`: the confusion matrix for any number of classes, as a list of rows. Row = true class, column = predicted class, both in the order of `classes`.",
                     "initialCode": "def count_matrix(truth, pred, classes):\n    # TODO\n    pass\n\nprint(count_matrix(['chai', 'chai', 'lassi'], ['chai', 'lassi', 'lassi'], ['chai', 'lassi']))",
                     "solution": "def count_matrix(truth, pred, classes):\n    pairs = list(zip(truth, pred))\n    return [[pairs.count((t, p)) for p in classes] for t in classes]\n\nprint(count_matrix(['chai', 'chai', 'lassi'], ['chai', 'lassi', 'lassi'], ['chai', 'lassi']))",
                     "expected": "[[1, 1], [0, 1]]",
                     "tests": "assert count_matrix(['a', 'a', 'b'], ['a', 'b', 'b'], ['a', 'b']) == [[1, 1], [0, 1]], 'rows are the truth, columns the predictions'\nassert count_matrix([0, 1, 2, 2], [0, 2, 2, 1], [0, 1, 2]) == [[1, 0, 0], [0, 0, 1], [0, 1, 1]]\nassert count_matrix(['a'], ['a'], ['b', 'a']) == [[0, 0], [0, 1]], 'keep the order of classes'",
                     "hints": ["`zip(truth, pred)` gives pairs that you can count."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `precision_at_k(scores, relevant, k)`: take the `k` items with the highest scores, and return the share of them that is relevant. `relevant` holds 0 or 1 for each item.",
                     "initialCode": "def precision_at_k(scores, relevant, k):\n    # TODO\n    pass\n\nprint(precision_at_k([0.2, 0.9, 0.5, 0.7], [1, 1, 0, 0], 2))",
                     "solution": "def precision_at_k(scores, relevant, k):\n    order = sorted(range(len(scores)), key=lambda i: -scores[i])\n    return sum(relevant[i] for i in order[:k]) / k\n\nprint(precision_at_k([0.2, 0.9, 0.5, 0.7], [1, 1, 0, 0], 2))",
                     "expected": "0.5",
                     "tests": "assert precision_at_k([0.2, 0.9, 0.5, 0.7], [1, 1, 0, 0], 2) == 0.5, 'the two best items have the scores 0.9 and 0.7'\nassert precision_at_k([0.2, 0.9, 0.5, 0.7], [1, 1, 0, 0], 1) == 1\nassert precision_at_k([1, 2, 3, 4], [1, 0, 0, 0], 4) == 0.25",
                     "hints": ["Sort the positions by score, the largest first."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "For a smoke detector, which value should be as high as possible?",
                     "options": ["Precision", "Accuracy", "The threshold", "Recall"], "correctAnswer": 3,
                     "explanation": "A missed fire is far worse than burnt toast that sets off the alarm."},
                    {"id": "pcon-2", "question": "99% of all parts are fine. A model has an accuracy of 98.5%. What do you conclude?",
                     "options": ["An excellent model", "It's worse than always saying \"fine\"", "Its recall is 98.5%", "Its precision is 99%"], "correctAnswer": 1,
                     "explanation": "The baseline has 99%. Look at precision and recall for the faulty parts: the model may still be useful."},
                    {"id": "pcon-3", "question": "You double all scores of a model. What happens to the AUC?",
                     "options": ["It stays the same", "It doubles", "It halves", "It becomes 1"], "correctAnswer": 0,
                     "explanation": "The AUC depends only on the order of the scores, and doubling doesn't change that."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? Select all.",
             "options": ["A false negative is a positive case that was missed", "A higher threshold always raises the recall", "The recall doesn't depend on the number of false alarms", "An AUC of 0.5 means that half of the predictions are correct", "If one class is rare, a useless model can have a high accuracy"],
             "correctAnswer": [0, 2, 4],
             "explanation": "A higher threshold can only lower the recall, and an AUC of 0.5 means that the ranking is pure chance."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "$TP = 12$, $FP = 3$, $FN = 8$. What is the precision?",
             "correctAnswer": "0.8", "tolerance": 0.001,
             "explanation": "$\\frac{12}{12 + 3} = 0.8$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "A model with 99% accuracy is always useful.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: if 99% of the cases are negative, \"always negative\" reaches this value without having learned anything."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "Again $TP = 12$, $FP = 3$, $FN = 8$. What is the recall?",
             "correctAnswer": "0.6", "tolerance": 0.001,
             "explanation": "$\\frac{12}{12 + 8} = 0.6$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "A filter deletes emails that it takes for spam, and nobody checks them. What should you do?",
             "options": ["Lower the threshold so that all spam is caught", "Look only at the accuracy", "Aim for the highest possible recall", "Use a high threshold: high precision, even if some spam gets through"], "correctAnswer": 3,
             "explanation": "An important email that's deleted is much worse than one spam mail more in the inbox."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "Two positives have the scores $0.8$ and $0.5$, and two negatives have $0.6$ and $0.3$. What is the AUC?",
             "correctAnswer": "0.75", "tolerance": 0.001,
             "explanation": "Of the four pairs, three are in the right order. Only $0.5$ against $0.6$ isn't."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "The AUC is much lower than expected, and the ROC curve has only a single corner. What's wrong?",
             "code": "pred = (scores >= 0.5).astype(int)\nprint(roc_auc_score(y_test, pred))",
             "options": ["`roc_auc_score` needs the accuracy first", "It gets the 0/1 decisions instead of the scores; use `roc_auc_score(y_test, scores)`", "The threshold must be 0", "The arguments must be sorted"], "correctAnswer": 1,
             "explanation": "After the cut at 0.5, all the information about the order is lost. The AUC needs the original scores."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "A fraud model has an AUC of 0.97. The team that checks its alarms complains that 9 out of 10 are wrong. How does this fit together?",
             "options": ["The AUC must have been computed wrongly", "The team is checking badly", "Fraud is rare, so even a low false positive rate leads to many false alarms; look at the precision", "The model has a recall of 10%"], "correctAnswer": 2,
             "explanation": "The ROC curve divides false alarms by the huge number of honest payments. The team sees their absolute number."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps from a trained classifier to an honest report.",
             "items": ["Choose the threshold on the validation data", "Think about what false alarms and misses cost", "Report precision and recall on the test data", "Compute the scores for the validation data"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Costs, scores, threshold, final measurement."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"Your classifier has 98% accuracy. Is that good? How would you evaluate it properly?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["It depends on the class shares: compare with always predicting the most frequent class",
                               "Look at the confusion matrix, precision and recall for the class that matters, and choose the threshold by the costs of false alarms and misses, on validation data",
                               "For a comparison across all thresholds, use the ROC AUC, or the precision–recall curve if positives are rare"],
             "explanation": "Baseline, precision and recall with costs, curves."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Build the ROC curve yourself.** From the raw scores of a detector to a decision that saves money.\n\n1. `confusion` and `precision_recall_f1`: the four counts, and three metrics from them. Watch out for division by zero.\n2. `roc_points` and `auc`: walk through all thresholds, and add up the area under the curve.\n3. `auc_pairs` and `best_threshold`: compute the AUC in a completely different way (it must come out the same!), and find the threshold with the lowest cost.",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Four counts", "description": "Confusion matrix, precision, recall, F1.", "tests": M1_TESTS},
                {"id": "m2", "title": "The ROC curve", "description": "All thresholds, and the area.", "tests": M2_TESTS},
                {"id": "m3", "title": "Ranking and costs", "description": "AUC from pairs, and the cheapest threshold.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
assert round(88 / 92, 2) == 0.96 and round(88 / 90, 2) == 0.98 and round(2 * 0.45 / 1.4, 2) == 0.64 and round(2 * 0.3 * 0.95 / 1.25, 2) == 0.46
assert 10000 - 1880 - 20 - 120 == 7980 and round(1880 / 1900, 3) == 0.989 and (1880 + 7980) / 10000 == 0.986
assert 0.998 / 0.002 == 499 and round(95 / (95 + 5 * 499), 2) == 0.04 and round(0.95 / (0.95 + 0.05 * 999), 2) == 0.02
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], _q["id"]

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
