"""
Deepens B1.6 Classification Metrics: ROC and precision-recall by hand, MCC, Brier score and calibration, several classes, uncertainty.

Run from the repo root (needs scikit-learn):  python3 scripts/content/deepen/b1_6_metrics.py
"""
from deepen_kit import *  # noqa: F403

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, matthews_corrcoef, roc_auc_score
from sklearn.naive_bayes import GaussianNB

# ---------------------------------------------------------------------------
# Eight cans, sorted by score. 1 = spoiled
# ---------------------------------------------------------------------------
SCORE = [0.95, 0.85, 0.70, 0.60, 0.45, 0.35, 0.20, 0.10]
TRUE = [1, 1, 0, 1, 0, 0, 1, 0]
STEPS, tp, fp = [["above all", "0", "0", "0", "0", "–"]], 0, 0
for s, t in zip(SCORE, TRUE):
    tp, fp = tp + t, fp + 1 - t
    STEPS.append([f"{s:.2f} ({'spoiled' if t else 'fine'})", str(tp), str(fp), f"{tp / 4:g}", f"{fp / 4:g}", f"{tp / (tp + fp):.2f}"])
AUC, AP = roc_auc_score(TRUE, SCORE), average_precision_score(TRUE, SCORE)
assert AUC == 0.75 and near(AP, (1 + 1 + 0.75 + 4 / 7) / 4, 1e-9) and near(AP, 0.830, 0.001)

mcc = lambda tp, fp, fn, tn: (tp * tn - fp * fn) / ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
assert near(mcc(6, 2, 4, 88), 0.639, 0.001) and near(6 * 88 - 2 * 4, 520) and near((8 * 10 * 90 * 92) ** 0.5, 813.9, 0.1)
assert near(mcc(90, 9, 1, 0), -0.032, 0.001) and near(2 * 90 / (180 + 10), 0.947, 0.001)
assert near((0.1 ** 2 + 0.4 ** 2 + 0.2 ** 2 + 0.7 ** 2) / 4, 0.175, 1e-9)

# three drinks: rows = truth, columns = prediction
M = np.array([[50, 8, 2], [6, 22, 2], [3, 3, 4]])
P3, R3 = M.diagonal() / M.sum(0), M.diagonal() / M.sum(1)
F3 = 2 * P3 * R3 / (P3 + R3)
print("three classes", P3.round(3), R3.round(3), F3.round(3), F3.mean().round(3), M.trace() / M.sum(), (F3 @ M.sum(1) / 100).round(3))
assert near(M.trace() / M.sum(), 0.76)

# ---------------------------------------------------------------------------
# Real experiment: honest probabilities
# ---------------------------------------------------------------------------


def payments(n, seed):
    r = np.random.default_rng(seed)
    z = r.normal(size=(n, 3))
    y = (r.random(n) < 1 / (1 + np.exp(1.5 - 1.2 * z[:, 0] - 0.8 * z[:, 1]))).astype(int)
    return np.c_[z, z[:, [0]] + 0.3 * r.normal(size=(n, 6))], y      # six more columns that say nearly the same as the first one


def bins(p, y):
    out = []
    for lo in np.arange(0, 1, 0.2):
        k = (p >= lo) & (p < lo + 0.2 + 1e-9 * (lo > 0.7))
        out.append((k.sum(), p[k].mean(), y[k].mean()))
    return out


ece = lambda b: sum(n * abs(p - q) for n, p, q in b) / sum(n for n, _, _ in b)
CAL, BINS = {}, None
for s in range(10):
    X, y = payments(1500, s)
    Xt, yt = payments(6000, 100 + s)
    models = {"logistic regression": LogisticRegression(max_iter=1000), "naive Bayes": GaussianNB(), "naive Bayes, corrected (Platt)": CalibratedClassifierCV(GaussianNB(), method="sigmoid", cv=5),
              "naive Bayes, corrected (isotonic)": CalibratedClassifierCV(GaussianNB(), method="isotonic", cv=5), "random forest": RandomForestClassifier(200, random_state=0, n_jobs=-1)}
    for name, m in models.items():
        p = m.fit(X, y).predict_proba(Xt)[:, 1]
        CAL.setdefault(name, []).append((roc_auc_score(yt, p), brier_score_loss(yt, p), ece(bins(p, yt))))
        if s == 0 and name == "naive Bayes":
            BINS = bins(p, yt)
CAL = {k: np.mean(v, 0) for k, v in CAL.items()}
print(*[(k, v.round(3)) for k, v in CAL.items()], [(n, round(a, 2), round(b, 2)) for n, a, b in BINS], sep="\n")
BASE = np.mean([payments(6000, 100 + s)[1].mean() for s in range(10)])
print("base", BASE.round(3), "always the base rate:", (BASE * (1 - BASE)).round(3))

r = np.random.default_rng(0)
BOOT = r.binomial(10, 0.6, 100000) / 10
lo, hi = np.quantile(BOOT, [0.025, 0.975])
BIG = np.quantile(r.binomial(1000, 0.6, 100000) / 1000, [0.025, 0.975])
print("recall with 10 positives", lo, hi, "with 1000", BIG)
assert (lo, hi) == (0.3, 0.9) and near(BIG[0], 0.57, 0.002) and near(BIG[1], 0.63, 0.002)

CODE_CURVES = """scores = [0.95, 0.85, 0.70, 0.60, 0.45, 0.35, 0.20, 0.10]
truth  = [1,    1,    0,    1,    0,    0,    1,    0]              # 1 = spoiled
P, N = sum(truth), len(truth) - sum(truth)

tp = fp = 0
area = average_precision = 0
print('threshold   recall   false positive rate   precision')
for s, t in zip(scores, truth):                               # from the most suspicious can to the least
    if t:
        tp += 1
        average_precision += tp / (tp + fp) / P               # a step upwards: note the precision at this moment
    else:
        fp += 1
        area += tp / P / N                                    # a step to the right: a strip with the height of the recall
    print(f'{s:>9} {tp / P:>8.2f} {fp / N:>21.2f} {tp / (tp + fp):>11.2f}')
print(f'area under the ROC curve: {area}')
print(f'average precision       : {average_precision:.3f}  (guessing: {P / (P + N)})')

pairs = [(a, b) for a, t in zip(scores, truth) if t for b, u in zip(scores, truth) if not u]
print(f'pairs in the right order: {sum(a > b for a, b in pairs)} of {len(pairs)}')"""

CODE_WORK = """import numpy as np
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss, classification_report, matthews_corrcoef, roc_auc_score
from sklearn.naive_bayes import GaussianNB

def payments(n, seed):                                        # nine columns, seven of them say nearly the same thing
    r = np.random.default_rng(seed)
    z = r.normal(size=(n, 3))
    y = (r.random(n) < 1 / (1 + np.exp(1.5 - 1.2 * z[:, 0] - 0.8 * z[:, 1]))).astype(int)
    return np.c_[z, z[:, [0]] + 0.3 * r.normal(size=(n, 6))], y
X, y = payments(1500, 0)
X_test, y_test = payments(6000, 100)

raw = GaussianNB().fit(X, y)
fixed = CalibratedClassifierCV(GaussianNB(), method='isotonic', cv=5).fit(X, y)
print('               ROC AUC   average precision   Brier score')
for name, model in (('naive Bayes', raw), ('corrected', fixed)):
    p = model.predict_proba(X_test)[:, 1]
    print(f'{name:<12} {roc_auc_score(y_test, p):>9.3f} {average_precision_score(y_test, p):>19.3f} {brier_score_loss(y_test, p):>13.3f}')
    real, said = calibration_curve(y_test, p, n_bins=5, strategy='uniform')
    print('   the model says ', said.round(2))
    print('   it really was  ', real.round(2))

guess = (fixed.predict_proba(X_test)[:, 1] >= 0.2).astype(int)                # a miss costs 4 times as much: threshold 1 / 5
print(classification_report(y_test, guess, target_names=['honest', 'fraud'], digits=2))
print('MCC:', round(matthews_corrcoef(y_test, guess), 2))"""

c = Chapter("ml-foundations", "06-classification-metrics")
c.after("u-story", callout("u-map", "key-idea", "What this chapter is about", r"""
"90% accuracy" can be excellent, or worthless. In five parts, you'll learn to ask the right questions about a model that decides between classes:

1. **Counting mistakes:** the confusion matrix, precision and recall.
2. **The threshold,** and one number for everything: F1 and MCC.
3. **All thresholds at once:** ROC, AUC and the precision–recall curve, by hand.
4. **Honest probabilities:** Brier score and calibration.
5. **In real life:** costs, several classes, and how much luck is in your number.

You need conditional probability (A5.2). A good place for a break is after part 3."""))
c.label({"u-four": "Part 1: Four things that can happen", "u-thr": "Part 2: Most models give scores, and you choose the threshold", "u-roc": "Part 3: The ROC curve, all thresholds at once"})
c.after("u-f1",
    callout("u-mcc", "definition", "MCC: the number that can't be fooled", r"""
F1 has a blind spot: it doesn't look at the true negatives. And it changes if you swap which class is called *positive*.

The **[[Matthews correlation coefficient]]** (MCC) uses all four cells. It's the ordinary correlation (A5.6) between two columns of zeros and ones: *truth* and *prediction*.

$$\text{MCC} = \frac{TP \cdot TN - FP \cdot FN}{\sqrt{(TP + FP)(TP + FN)(TN + FP)(TN + FN)}}$$

- $1$: everything right. $\; 0$: no better than guessing. $\; -1$: everything the wrong way round.
- Swap the two classes: nothing changes.
- It's only high if the model is good at *both* classes."""),
    worked("u-we-mcc", "MCC by hand, twice", [
        ("The milk detector", r"$TP = 6, \; FP = 2, \; FN = 4, \; TN = 88$."),
        ("On top", r"$6 \cdot 88 - 2 \cdot 4 = 520$."),
        ("Below", r"$\sqrt{8 \cdot 10 \cdot 90 \cdot 92} = 813.9$. So MCC $= 0.64$. Good, but not brilliant. (The accuracy was $0.94$.)"),
        ("Now a trap", r"100 patients, 91 of them ill. A lazy model nearly always says *ill*: $TP = 90, \; FP = 9, \; FN = 1, \; TN = 0$."),
        ("F1", r"$\frac{180}{180 + 10} = 0.95$. Wonderful?"),
        ("MCC", r"$90 \cdot 0 - 9 \cdot 1 = -9$. So it's slightly *negative*: $-0.03$. It hasn't recognized a single healthy person.")],
        "If you may only report one number for a yes/no model, MCC is a better choice than accuracy or F1."))
c.after("u-qc",
    compare("u-table-steps", "Eight cans, sorted by suspicion. We lower the threshold can by can", ["Alarm from", "TP", "FP", "Recall", "False positive rate", "Precision"], STEPS),
    worked("u-we-roc", "Draw the ROC curve with a pencil", [
        ("The rule", r"Go through the cans from top to bottom. *Spoiled:* one step **up** (by $\frac14$, because there are 4 spoiled ones). *Fine:* one step **to the right** (by $\frac14$)."),
        ("The path", r"Up, up, right, up, right, right, up, right. We arrive at $(1, 1)$, like every ROC curve."),
        ("The area", r"With each step to the right, a strip of the width $\frac14$ is added, as high as we are now: $\frac24 \cdot \frac14 + \frac34 \cdot \frac14 + \frac34 \cdot \frac14 + 1 \cdot \frac14$."),
        ("Add up", r"$\frac{0.5 + 0.75 + 0.75 + 1}{4} = 0.75$."),
        ("Check with pairs", r"$4 \cdot 4 = 16$ pairs of a spoiled and a fine can. In 12 of them, the spoiled one has the higher score: $\frac{12}{16} = 0.75$ ✓."),
        ("Why are the two the same?", r"The height at a fine can is the share of spoiled cans *ranked above it*. Adding up these shares means: counting pairs.")],
        "You need no formula for the AUC. Sort, go up, go right."),
    viz("u-viz-roc-hand", "The curve of the eight cans (dashed: guessing)", "function-plot", {
        "x": {"min": 0, "max": 1, "label": "false positive rate"}, "y": {"min": 0, "max": 1.05, "label": "recall"},
        "functions": [{"expr": "0.5+0.125*(1+(x-0.25)/abs(x-0.25))+0.125*(1+(x-0.75)/abs(x-0.75))", "label": "our detector", "color": PURPLE}, {"expr": "x", "label": "guessing", "color": GREY, "dashed": True}],
        "points": [{"x": f"{f / 4}", "y": f"{t / 4}", "label": "threshold", "color": ORANGE} for t, f in ((0, 0), (1, 0), (2, 0), (2, 1), (3, 1), (3, 2), (3, 3), (4, 3), (4, 4))]}))
c.after("u-prc",
    worked("u-we-ap", "Average precision by hand", [
        ("The idea", r"Stop at each *spoiled* can, and note the precision at this moment. Then take the mean."),
        ("The first two cans", r"$\frac11 = 1$ and $\frac22 = 1$."),
        ("The third spoiled one (score 0.60)", r"Fourth alarm, 3 of them right: $\frac34$."),
        ("The last one (score 0.20)", r"Seventh alarm, 4 right: $\frac47 = 0.57$."),
        ("The mean", r"$\frac{1 + 1 + 0.75 + 0.57}{4} = 0.83$."),
        ("What to compare it with", r"Guessing gives the share of spoiled cans: $0.5$ here. With 1% fraud, guessing gives $0.01$, and $0.4$ would already be excellent!")],
        "So an average precision without the share of positives beside it says nothing."),
    callout("u-calib", "definition", "Part 4: Is \"80%\" really 80%?", r"""
Until now, only the *order* of the scores counted. But often you need the number itself: *What does this customer cost us on average? How many beds do we need tomorrow?* For this, the probabilities must be **[[calibrated]]**: of all the cases with "80%", about 80% must really happen.

**Look at it:** sort the predictions into bins (0–20%, 20–40%, ...), and compare in each bin what the model *said* with how often it *was* so. That's the **reliability diagram**. The mean distance is the *expected calibration error* (ECE).

**Measure it:** the **[[Brier score]]** is simply the mean squared error of the probabilities:

$$\text{Brier} = \frac1n \sum_i (p_i - y_i)^2$$

0 is perfect. Always saying the base rate $b$ gives $b(1 - b)$: at 50%, that's $0.25$. It's an *honest* score: nobody can improve it by saying something other than what they believe.

**Repair it:** take fresh data, and learn a small curve that turns the model's score into an honest probability. *Platt scaling* uses a sigmoid (2 numbers, good for little data), and *isotonic regression* any rising staircase (needs about 1,000 examples or more). The order hardly changes, so neither does the AUC."""),
    worked("u-we-brier", "The Brier score by hand", [
        ("Four predictions", r"$0.9$ (spoiled), $0.4$ (fine), $0.2$ (fine), $0.3$ (spoiled)."),
        ("The errors", r"$0.9 - 1 = -0.1$. $\; 0.4 - 0 = 0.4$. $\; 0.2$. $\; 0.3 - 1 = -0.7$."),
        ("Squared", r"$0.01, \; 0.16, \; 0.04, \; 0.49$."),
        ("The mean", r"$\frac{0.70}{4} = 0.175$."),
        ("Is that good?", r"Always saying 50% gives $0.25$. So yes, a bit. The last can alone caused 70% of the damage.")],
        "The cross-entropy (A5.11) punishes \"0.01, and it happened\" much more strongly. Brier is the more forgiving one of the two."),
    compare("u-table-bins", "Naive Bayes with seven columns that say nearly the same thing", ["The model says"] + ["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"], [
        ["how many cases"] + [f"{n:,}" for n, _, _ in BINS], ["mean prediction"] + [pc(a) for _, a, _ in BINS], ["how often it was fraud"] + [pc(b) for _, _, b in BINS]]),
    compare("u-table-cal", "The same data, 10 repetitions (new data for the test)", ["Model", "ROC AUC", "Brier score", "Calibration error"], [[k, f"{a:.3f}", f"{b:.3f}", f"{e:.3f}"] for k, (a, b, e) in CAL.items()]),
    worked("u-we-cal", "Reading both tables", [
        ("Naive Bayes exaggerates", rf"It says ${100 * BINS[4][1]:.0f}\%$, and it's only ${100 * BINS[4][2]:.0f}\%$. It counts seven nearly identical clues as seven independent witnesses (B3.2)."),
        ("The order is still useful", rf"The AUC is ${CAL['naive Bayes'][0]:.3f}$, not far below the ${CAL['logistic regression'][0]:.3f}$ of the logistic regression. From the AUC, you'd never notice how wrong the probabilities are!"),
        ("The Brier score notices it", rf"${CAL['naive Bayes'][1]:.3f}$. Always saying the base rate of ${100 * BASE:.0f}\%$ gives ${BASE * (1 - BASE):.3f}$: as probabilities, its answers are *worse than no model at all*!"),
        ("Correcting helps", rf"With one small curve, the calibration error falls from ${CAL['naive Bayes'][2]:.3f}$ to ${CAL['naive Bayes, corrected (Platt)'][2]:.3f}$, and the Brier score to ${CAL['naive Bayes, corrected (Platt)'][1]:.3f}$. The AUC stays the same."),
        ("Logistic regression", r"Honest from the start, because it's trained with the cross-entropy.")],
        "Two questions, two numbers: does it rank well (AUC)? Are its probabilities honest (Brier)? Always report both."))
c.label({"u-cost": "Part 5: The best threshold from the costs"})
c.after("u-cost",
    worked("u-we-cost", "Calculate it in rupees", [
        ("The situation", r"1,000 payments, 20 of them fraud. A miss costs 4,000, a check (alarm) 100."),
        ("Threshold A: strict", r"12 hits, 8 misses, 20 false alarms. Cost: $8 \cdot 4000 + 32 \cdot 100 = 35{,}200$."),
        ("Threshold B: nervous", r"18 hits, 2 misses, 150 false alarms. Cost: $2 \cdot 4000 + 168 \cdot 100 = 24{,}800$."),
        ("Which one has the better F1?", r"A: $\frac{24}{24 + 28} = 0.46$. B: $\frac{36}{36 + 152} = 0.19$. F1 would choose the wrong one!"),
        ("And no model at all?", r"$20 \cdot 4000 = 80{,}000$. That's the number for your boss: the model saves 55,200.")],
        "If you know the costs, forget F1. (Here a correct alarm costs 100 as well, so the best threshold is 100/4000 = 2.5%.)"),
    compare("u-table-three", "Three classes: 100 customers (rows: truth, columns: prediction)", ["", "says chai", "says lassi", "says water", "Precision", "Recall", "F1"], [
        [n] + [str(v) for v in row] + [f"{p:.2f}", f"{q:.2f}", f"{f:.2f}"] for n, row, p, q, f in zip(("chai (60)", "lassi (30)", "water (10)"), M, P3, R3, F3)]),
    worked("u-we-three", "One number for three classes", [
        ("Precision of water", r"A column: 8 times, it said *water*, and 4 times it was right: $\frac48 = 0.5$."),
        ("Recall of water", r"A row: of 10 water drinkers, it found 4: $0.4$. The rare class suffers, as nearly always."),
        ("Macro-F1", rf"The simple mean of the three F1 values: ${F3.mean():.2f}$. Every class counts equally."),
        ("Weighted", rf"Weighted by frequency: ${F3 @ M.sum(1) / 100:.2f}$. The water drinkers hardly count."),
        ("Micro-F1 = accuracy", r"$\frac{50 + 22 + 4}{100} = 0.76$."),
        ("Which one do you report?", r"If the rare class matters: macro. And always show the table itself, because it says *who* is confused with whom.")],
        "Look for the largest number beside the diagonal. It tells you what to work on next."),
    worked("u-we-luck", "How much luck is in \"recall = 60%\"?", [
        ("The milk detector", r"It found 6 of 10 spoiled cans. Ten cans are very few."),
        ("Suppose it's really 60%", r"Then in other tests with 10 cans each, 95% of the results lie between *30% and 90%* (binomial distribution)."),
        ("With 1,000 spoiled cans", r"Between $57\%$ and $63\%$."),
        ("So count the positives", r"What matters isn't the 100 cans in the test, but the 10 *spoiled* ones. With 1% fraud, 10,000 test payments contain only 100 useful cases."),
        ("In practice", r"Bootstrap the test set (A5.9): draw it again 1,000 times, calculate the metric every time, and report the middle 95%.")],
        "\"Model B has a recall of 70% and A only 60%\", tested on 10 positives: that's one single can."))
d = c.block("u-deeper")
if "**Calibration.**" in d["content"]:
    d["content"] = d["content"][d["content"].index("**$F_\\beta$.**"):d["content"].index("**Calibration.**")].strip() + r"""

**What does the Brier score consist of?** It can be split into three parts: *calibration error* (are the probabilities honest?), minus *resolution* (do they differ from the base rate at all?), plus the *uncertainty* of the world $b(1 - b)$, which nobody can change. A model that always says the base rate is perfectly calibrated and completely useless: its resolution is 0. So calibration alone isn't enough either.

**Proper scores.** A score is called *proper* if you get the best expected value by saying exactly what you believe. Suppose you believe in 70%. With the Brier score, your expected penalty for the answer $p$ is $0.7(1-p)^2 + 0.3p^2$. Take the derivative: the minimum is at $p = 0.7$ ✓. The cross-entropy is proper, too. The *absolute* error isn't: there, the best answer would be 1.

**The AUC as a test.** Up to a factor, the AUC is the test statistic of the Mann–Whitney U test (A7.4). It has a weak point, too: it also counts thresholds that nobody would ever use. If only 1% false alarms are acceptable, look at the *recall at 1% false positive rate*, or the *partial AUC*.

**Large networks** are often overconfident: "99%", and it's right in 85% of the cases. The usual repair is *temperature scaling*: divide all logits by a single number $T > 1$, found on validation data. It's Platt scaling with only one parameter, and it doesn't change a single decision."""
    d["title"] = "Proper scores, and overconfident networks"
c.remove("u-note-calibration")
c.after("r-code-thresh", runnable("r-code-curves", "Both curves by hand, in 15 lines", CODE_CURVES, ()))
c.after("r-code-rare", runnable("r-code-work", "The way you'd do it at work: all the metrics, and honest probabilities", CODE_WORK, ("numpy", "scikit-learn")))
c.practices([
    ("calculator", r"Six patients with the scores $0.9, 0.8, 0.6, 0.5, 0.3, 0.1$. The first, the third and the fourth are ill. Calculate by hand: the ROC AUC (with the path up and right, and checked with pairs), the average precision, and the Brier score. Which prediction does the most damage?",
     r"""**The path:** ill, healthy, ill, ill, healthy, healthy = *up, right, up, up, right, right*. Steps of $\frac13$.

**ROC AUC:** the heights at the three steps to the right: $\frac13, 1, 1$. Area: $\frac13 \left(\frac13 + 1 + 1\right) = \frac79 = 0.78$.

**With pairs:** $3 \cdot 3 = 9$. $0.9$ beats all 3. $0.6$ beats $0.3$ and $0.1$: 2. $0.5$ too: 2. Together $\frac79$ ✓.

**Average precision:** at the ill ones: $\frac11, \frac23, \frac34$. The mean: $\frac{1 + 0.667 + 0.75}{3} = 0.81$. (Guessing: $0.5$.)

**Brier:** $(0.1)^2 + (0.8)^2 + (0.4)^2 + (0.5)^2 + (0.3)^2 + (0.1)^2 = 0.01 + 0.64 + 0.16 + 0.25 + 0.09 + 0.01 = 1.16$. Divided by 6: $0.193$.

**The greatest damage:** the second patient ($0.8$, but healthy) with $0.64$ of $1.16$. He's also the one who costs both missing pairs in the AUC. Look at him first!"""),
    ("help", r"**An open problem. There's no recipe this time.** A telephone helpline for people in crisis receives 4,000 text messages per night. 25 volunteers can answer about 1,500 of them quickly. A model is to sort the messages, so that people in acute danger are answered first. About 3% are in acute danger. How do you measure whether the model is good? Which numbers do you show the management each week, and which ones do you avoid? How do you choose the threshold, and what happens to the messages at the bottom of the list?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. It's a ranking, not a yes/no question.** Everybody gets an answer. What matters is *who waits how long*. So the main number isn't accuracy (always saying *not acute* would be 97% right!) and not F1, but: **how many of the 120 people in acute danger are among the first 300?** (Recall at 300, because that's how many can be answered within the first few minutes.)

**2. And a number about the worst case:** *how long did the person who waited the longest in acute danger wait?* A mean hides exactly the case that must not happen.

**3. Avoid:** accuracy, and ROC AUC alone. $0.95$ sounds wonderful, and can still mean that 20 people in acute danger are at position 900. Also avoid percentages without numbers: *"recall 92%"* means *"about 10 people per night were too far down"*. Write it like that.

**4. The threshold follows from the volunteers and not from the model.** Two levels: *at once* (as many as can really be answered at once), and *in order*. A miss is infinitely more expensive than a false alarm. So choose the threshold low, and let a person read the first message for 10 seconds.

**5. The bottom of the list.** That's the most important design question! Nobody may lie there for ever: after 20 minutes, every message moves up automatically. And each night, somebody reads 50 *random* messages from the bottom. This is the only way of ever learning which people the model overlooks. Without this sample, your recall is an invention, because you only know the truth about the messages at the top.

**6. Who's overlooked?** Calculate the recall separately: by language, by age, by length of the message. Short messages and people who write in dialect are probably ranked too low. A single bad group is a reason not to use the model for it.

**7. How certain are the numbers?** 120 acute cases per night: after one week 840. That's enough for about ±2 points. After one night, it's ±5: don't celebrate, and don't panic.

**8. Compare with today:** first come, first served. If the model doesn't bring the acute cases to the front much faster than that, leave it.

Point 5 decides whether the system stays safe, or only looks safe."""),
], keep=3)
c.maths([
    (r"$TP = 4, \; FP = 1, \; FN = 1, \; TN = 4$. What's the MCC?", "0.6", 0.001, r"$\frac{16 - 1}{\sqrt{5 \cdot 5 \cdot 5 \cdot 5}}$"),
    (r"Sorted by score (highest first), the truth is: 1, 0, 1, 0. What's the ROC AUC?", "0.75", 0.001, "Four pairs. How many are in the right order?"),
    (r"The same ranking: 1, 0, 1, 0. What's the average precision? (3 decimals)", "0.833", 0.001, r"$\frac{1 + 2/3}{2}$"),
    (r"The predictions $0.8$ (it happened) and $0.6$ (it didn't). What's the Brier score?", "0.2", 0.001, r"$\frac{0.04 + 0.36}{2}$"),
], keep=5)
c.coding([
    ("Write `reliability(probabilities, truth, bins)`: divide 0 to 1 into `bins` equal parts (1.0 belongs to the last one). For each part that isn't empty, return `(number of cases, mean prediction, share of positives)`, the last two rounded to 2 decimals.",
     "def reliability(probabilities, truth, bins):\n    # TODO\n    pass\n\nprint(reliability([0.1, 0.2, 0.9, 1.0], [0, 0, 1, 0], 2))",
     "def reliability(probabilities, truth, bins):\n    groups = [[] for _ in range(bins)]\n    for p, t in zip(probabilities, truth):\n        groups[min(int(p * bins), bins - 1)].append((p, t))\n    return [(len(g), round(sum(p for p, _ in g) / len(g), 2), round(sum(t for _, t in g) / len(g), 2)) for g in groups if g]\n\nprint(reliability([0.1, 0.2, 0.9, 1.0], [0, 0, 1, 0], 2))",
     "assert reliability([0.5], [1], 2) is not None, 'nothing is returned yet'\nassert reliability([0.1, 0.2, 0.9, 1.0], [0, 0, 1, 0], 2) == [(2, 0.15, 0), (2, 0.95, 0.5)]\nassert reliability([1.0], [1], 5) == [(1, 1.0, 1)], '1.0 belongs to the last part'\nassert reliability([0.1, 0.9], [1, 1], 5) == [(1, 0.1, 1), (1, 0.9, 1)], 'leave out empty parts'\nassert reliability([0.5], [1], 2) == [(1, 0.5, 1)] and len(reliability([0.5, 0.4], [1, 0], 2)) == 2, '0.5 belongs to the upper half'",
     ["The number of the part is `int(p * bins)`, but at most `bins - 1`.", "Collect pairs (p, t) in a list per part."]),
], keep=2)
c.glossary(("Matthews correlation coefficient", "The correlation between truth and prediction, from all four cells of the confusion matrix. 1 is perfect, and 0 is guessing."),
           ("Brier score", "The mean squared error of predicted probabilities. 0 is perfect.", r"\frac1n \sum_i (p_i - y_i)^2"),
           ("calibrated", "Of all the cases for which the model says 80%, about 80% really happen."))
s = c.block("u-summary")["data"]["points"]
for p in ("MCC uses all four cells, and can't be fooled by a frequent class.", "The AUC looks at the order, and the Brier score at the honesty of the probabilities. Calibration repairs the latter.", "Count the positives in your test set. With only 10 of them, every recall is mostly luck."):
    if p not in s:
        s.append(p)
c.save()
