"""
Generates B7.6 "Monitoring and Drift: When the World Moves On" (in our own words).

Run from the repo root (needs scikit-learn for the experiments):
    python3 scripts/content/applied-ml/b7_6_monitoring.py
Check with scripts/content/verify_chapter.py.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from chapter_kit import *  # noqa: E402,F403

import numpy as np

MODULE, SLUG = "applied-ml", "06-monitoring-and-drift"

# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
assert near(-0.2 * math.log(0.6), 0.102, 0.001) and near(0.2 * math.log(2), 0.139, 0.001) and near(-0.2 * math.log(0.6) + 0.2 * math.log(2), 0.24)
assert near((0.25 / 0.75) / (0.1 / 0.9), 3) and near(0.6 / 0.4 * 3 / (1 + 0.6 / 0.4 * 3), 0.82) and near(math.sqrt(0.8 * 0.2 / 100), 0.04) and near(math.sqrt(0.8 * 0.2 / 10000), 0.004)
_s, _path = 0, []
for v in (0.79, 0.74, 0.73, 0.75):
    _s = max(0, _s + 0.8 - v - 0.02)
    _path.append(round(_s, 2))
assert _path == [0, 0.04, 0.09, 0.12]

# ---------------------------------------------------------------------------
# Real experiments
# ---------------------------------------------------------------------------
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def psi(old, new, k=10):
    edges = np.quantile(old, np.arange(1, k) / k)
    p, q = [np.maximum(np.bincount(np.searchsorted(edges, v), minlength=k) / len(v), 1e-4) for v in (old, new)]
    return float(np.sum((q - p) * np.log(q / p)))


_r = np.random.default_rng(0)
NOISE = {n: round(float(np.mean([psi(_r.normal(size=5000), _r.normal(size=n)) for _ in range(300)])), 2) for n in (50, 100, 1000)}
SHIFT = {d: round(psi(_r.normal(size=200000), _r.normal(d, 1, 200000)), 2) for d in (0.2, 0.3, 0.5, 1)}
print("psi without any drift", NOISE, "psi for a shift", SHIFT)
assert all(near(9 * (1 / n + 1 / 5000), v, 0.08) for n, v in NOISE.items())

KINDS = ["nothing", "a useless column", "an important column", "more late orders", "the rule itself"]


def world(kind, n, r):
    x = r.normal(size=(n * (3 if kind == KINDS[3] else 1), 3))
    x[:, 2] += 1.5 * (kind == KINDS[1])
    x[:, 0] += 1.2 * (kind == KINDS[2])
    w = np.array([1.5, -1.0 if kind == KINDS[4] else 1.0, 0])
    y = r.random(len(x)) < 1 / (1 + np.exp(1.5 - x @ w))
    if kind == KINDS[3]:
        keep = y | (r.random(len(x)) < 0.3)
        x, y = x[keep][:n], y[keep][:n]
    return x, y


_t = {k: [] for k in KINDS}
for s in range(20):
    r = np.random.default_rng(s)
    X, y = world(KINDS[0], 4000, r)
    m = LogisticRegression().fit(X, y)
    for k in KINDS:
        Z, t = world(k, 4000, r)
        p = m.predict_proba(Z)[:, 1]
        _t[k].append([max(psi(X[:, j], Z[:, j]) for j in range(3)), psi(m.predict_proba(X)[:, 1], p), 100 * np.mean((p > 0.5) == t), roc_auc_score(t, p)])
TABLE = [[k] + [f"{a:.2f}", f"{b:.2f}", f"{c:.0f}%", f"{d:.2f}"] for k, (a, b, c, d) in ((k, np.mean(v, 0)) for k, v in _t.items())]
print(*TABLE, sep="\n")


def life(policy, seed, sudden, T=60, n=100):
    """The rule turns: at once on day 30, or a little every day. Accuracy and number of trainings."""
    r, days, acc, model, count, total = np.random.default_rng(seed), [], [], None, 0, 0.0
    for d in range(T):
        a = 1.8 * (d >= 30) if sudden else 0.05 * d
        X = r.normal(size=(n, 2))
        y = r.random(n) < 1 / (1 + np.exp(-2.5 * X @ [np.cos(a), np.sin(a)]))
        if d >= 7:
            new = {"never": model is None, "weekly": d % 7 == 0, "daily": True, "everything": True, "alarm": model is None or total > 0.15}[policy]
            if new:
                part = days if policy == "everything" else days[-(7 if policy != "alarm" or model is None else 4):]
                model = LogisticRegression().fit(np.vstack([q[0] for q in part]), np.hstack([q[1] for q in part]))
                count, total = count + 1, 0.0
            acc.append(np.mean(model.predict(X) == y))
            total = max(0.0, total + 0.8 - acc[-1] - 0.03)
        days.append((X, y))
    return 100 * np.mean(acc), count


POLICY = []
for name, key in (("never", "never"), ("daily, with everything", "everything"), ("daily, last 7 days", "daily"), ("weekly, last 7 days", "weekly"), ("only after an alarm", "alarm")):
    a, b = (np.mean([life(key, s, q) for s in range(30)], 0) for q in (True, False))
    POLICY.append([name, f"{a[0]:.0f}%", f"{b[0]:.0f}%", f"{(a[1] + b[1]) / 2:.0f}"])
print(*POLICY, sep="\n")

TRACE = """old = [0.5, 0.3, 0.2]
new = [0.3, 0.3, 0.4]
logs = [-0.511, 0.0, 0.693]
parts = [round((q - p) * l, 3) for p, q, l in zip(old, new, logs)]
psi = round(sum(parts), 3)"""

CODE_KINDS = """import numpy as np
rng = np.random.default_rng(0)

def psi(old, new, k=10):
    edges = np.quantile(old, np.arange(1, k) / k)                    # ten equally full groups of the OLD data
    p = np.bincount(np.searchsorted(edges, old), minlength=k) / len(old)
    q = np.bincount(np.searchsorted(edges, new), minlength=k) / len(new)
    p, q = np.maximum(p, 1e-4), np.maximum(q, 1e-4)                  # never divide by 0
    return np.sum((q - p) * np.log(q / p))

def data(n, w, shift=(0, 0)):                                        # late if the score is above 1
    X = rng.normal(size=(n, 2)) + shift
    return X, X @ w + 0.5 * rng.normal(size=n) > 1

model = np.array([1.0, 0.0])                                         # our model knows: only column 0 counts
old, _ = data(20000, model)
for name, w, shift in (('nothing', model, (0, 0)), ('useless column shifts', model, (0, 1)), ('the rule changes', np.array([0.2, 1.0]), (0, 0))):
    X, late = data(20000, w, shift)
    accuracy = np.mean((X @ model > 1) == late)
    print(f'{name:<22} PSI {psi(old[:, 0], X[:, 0]):.2f} and {psi(old[:, 1], X[:, 1]):.2f}   accuracy {accuracy:.0%}')"""

CODE_ALARM = """import numpy as np
rng = np.random.default_rng(1)
day = np.arange(120)
truth = np.where(day < 60, 0.80, 0.74)                               # on day 60, the model becomes a little worse
seen = rng.binomial(100, truth, size=(1000, 120)) / 100              # 100 labels per day, 1,000 parallel worlds

def report(name, alarm):                                             # alarm: True or False for each world and day
    before = alarm[:, :60].any(axis=1).mean()
    after = [np.argmax(row) for row in alarm[:, 60:] if row.any()]
    print(f'{name:<24} false alarm in the first 60 days: {before:>4.0%}   found after {np.median(after):>3.0f} days')

report('below 76% on one day', seen < 0.76)
report('below 70% on one day', seen < 0.70)
week = np.cumsum(np.pad(seen, ((0, 0), (1, 0))), axis=1)
mean7 = np.full_like(seen, 1.0)
mean7[:, 6:] = (week[:, 7:] - week[:, :-7]) / 7
report('mean of 7 days below 75%', mean7 < 0.75)
total, sums = np.zeros(1000), np.zeros_like(seen)
for d in range(120):                                                 # add up what is missing
    total = np.maximum(0, total + 0.80 - seen[:, d] - 0.03)
    sums[:, d] = total
report('added up (CUSUM)', sums > 0.15)"""

CODE_LIB = """import numpy as np
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(0)
names = ['distance', 'rain', 'hour', 'items']
old = rng.normal(size=(2000, 4))
new = rng.normal(size=(2000, 4))
new[:, 3] += 0.4                                                     # people order more at once
new[:, 1] = 0.9 * new[:, 0] + 0.44 * new[:, 1]                       # rain and distance now belong together

print('one column at a time (KS test):')
for j, name in enumerate(names):
    result = ks_2samp(old[:, j], new[:, j])
    print(f'  {name:<9} distance {result.statistic:.3f}   p = {result.pvalue:.3f}')

X = np.vstack([old, new])
is_new = np.r_[np.zeros(2000), np.ones(2000)]                        # can a model tell old and new apart?
for label, columns in (('all columns', [0, 1, 2, 3]), ('only distance and rain', [0, 1])):
    auc = cross_val_score(HistGradientBoostingClassifier(max_iter=40, random_state=0), X[:, columns], is_new, cv=5, scoring='roc_auc').mean()
    print(f'old or new? {label:<23} AUC {auc:.2f}   (0.5: no difference)')"""

UNDERSTAND = [
    story("The Quiet Mistake", r"""For half a year, the model for late deliveries has been running without a hitch. All the lamps are green. The answers come within 40 milliseconds.

Then Meena's phone rings. An old customer. "I've been waiting for an hour. And nobody told me anything! It always used to work."

The helper checks. No error message. No crash. Everything is green.

"How many of our warnings were right last week?" asks the niece.

He calculates for a while, and then turns pale. "Only half as many as in spring."

"Since when?"

"Since ... I don't know. Nobody looked."

Together they find it. Three months ago, a bridge was closed. Since then, short distances have been the slow ones, because everybody is standing in a jam in the old town. The model still believes: *near means punctual*.

"A broken stove smokes," says Meena. "A broken model smiles, and goes on talking." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
Normal software breaks loudly. A model breaks quietly: it goes on giving answers, only worse ones. This chapter shows how you notice it. Five parts:

1. **What can change?** Three kinds of drift, and simple breakdowns.
2. **Measuring change:** PSI and the KS distance, by hand.
3. **Does it matter at all?** A changed column isn't yet a problem. And the worst problem changes no column.
4. **Alarms** that wake you up at the right moment, and not every night.
5. **Retraining:** when, and with which data?

You need Bayes (A5.2), hypothesis tests (A5.10), and B7.5. A good place for a break is after part 3."""),
    callout("u-kinds", "definition", "Part 1: What can change?", r"""
A model learns the relationship between $x$ (the inputs) and $y$ (the target). Three things can shift:

- **[[Data drift]]:** $P(x)$ changes. *More people order from the suburbs.* The rule has stayed the same, but it's now used in another region.
- **[[Label drift]]:** $P(y)$ changes. *In the monsoon, 20% are late instead of 5%.*
- **[[Concept drift]]:** $P(y \mid x)$ changes. *Since the bridge was closed, short distances have been slow.* The rule itself is different. That's the worst one.

And there's a fourth reason, which is by far the most frequent one:

- **Something has broken.** An app update sends kilometres instead of metres. A sensor always reports 0. A column is suddenly empty.

So before you talk about drift, check the water pipes."""),
    compare("u-table-kinds", "Four causes, four remedies", ["Kind", "Example at the delivery service", "Remedy"], [
        ["Broken", "distance suddenly in metres", "repair the pipe, not the model"], ["Data drift", "new district in the suburbs", "collect data from there, retrain"], ["Label drift", "monsoon: four times as many late", "often a correction is enough"], ["Concept drift", "bridge closed", "train again, with new data"]]),
    worked("u-we-quality", "The most boring and most important tests", [
        ("Is anything missing?", r"Normally, 1% of the values in *distance* are empty. Today it's 40%. Stop!"),
        ("Is it possible?", r"Distances between 0 and 30 km. Today, the largest one is 14,200. Somebody has switched to metres."),
        ("Does it change at all?", r"The temperature has been exactly 25.0 for three days. The sensor is broken, or somebody is filling gaps with a default value."),
        ("Do the numbers add up?", r"Normally, 10,000 orders per day. Today 1,200, at 6 in the evening."),
        ("When?", r"*Before* the model calculates. Better no answer (and the fallback from B7.5) than a confident wrong one.")],
        "These four tests take an afternoon to build. They find more problems than all the statistics in the rest of this chapter."),

    callout("u-psi", "definition", "Part 2: The PSI", r"""
How different are two distributions? You compare the *old* data (from the training) with the *new* ones (from last week). The most common number for this in practice is the **[[PSI]]** (*population stability index*):

1. Divide the old data into 10 equally full groups.
2. Count: what share $p_i$ of the old and what share $q_i$ of the new data lies in each group?
3. Add up:

$$\text{PSI} = \sum_{i} (q_i - p_i)\, \ln \frac{q_i}{p_i}$$

No summand can be negative: if $q_i$ is larger, both factors are positive, and if it's smaller, both are negative. (It's the KL divergence from A5.11, once in each direction, added together.)

The usual rule of thumb: below $0.1$ calm, up to $0.25$ look at it, above $0.25$ clear change."""),
    worked("u-we-psi", "The PSI by hand", [
        ("Three groups", r"Distances: near, medium, far. In training: $50\%, 30\%, 20\%$. Last week: $30\%, 30\%, 40\%$."),
        ("Near", r"$(0.3 - 0.5) \cdot \ln\frac{0.3}{0.5} = -0.2 \cdot (-0.511) = 0.102$."),
        ("Medium", r"$0 \cdot \ln 1 = 0$."),
        ("Far", r"$(0.4 - 0.2) \cdot \ln\frac{0.4}{0.2} = 0.2 \cdot 0.693 = 0.139$."),
        ("Together", r"$0.24$. By the rule of thumb: nearly a clear change. Look at it!")],
        "What if a group is empty? Then you'd divide by 0. So you replace empty shares with a tiny number, such as 0.0001."),
    worked("u-we-ks", "The KS distance by hand", [
        ("The idea", r"Without groups: for each value, compare what share of the old data and what share of the new data lies *at or below* it. The largest gap is the **[[KS distance]]** (after Kolmogorov and Smirnov)."),
        ("The data", r"Old: $1, 2, 3, 4$. New: $3, 4, 5, 6$."),
        ("At 1 and 2", r"Old: $\frac14$ and $\frac24$. New: $0$ and $0$. Gap: $0.25$ and $0.5$."),
        ("At 3 and 4", r"Old: $\frac34$ and $1$. New: $\frac14$ and $\frac24$. Gap: $0.5$ and $0.5$."),
        ("At 5 and 6", r"Old: $1$ and $1$. New: $\frac34$ and $1$. Gap: $0.25$ and $0$. The largest one: $0.5$.")],
        "There's also a test with a p-value for it. But be careful, that's exactly what the next box is about."),
    viz("u-viz-shift", "How much is a PSI of 0.25?", "function-plot", {
        "x": {"min": -4, "max": 5, "label": "value of the column"}, "y": {"min": 0, "max": 0.45, "label": "frequency"},
        "params": [{"name": "d", "min": 0, "max": 2, "step": 0.05, "value": 0.5, "label": "shift (in standard deviations)"}],
        "functions": [{"expr": "exp(0-x^2/2)/sqrt(2*pi)", "label": "training", "color": GREY}, {"expr": "exp(0-(x-d)^2/2)/sqrt(2*pi)", "label": "last week", "color": PURPLE}],
        "instructions": f"With a shift of 0.5, the PSI is about {SHIFT[0.5]}: 'clear change'. And yet the two hills nearly cover each other! At 0.2, it's {SHIFT[0.2]}, and at 1.0 already {SHIFT[1]}. (For two normal curves with the same width, it's nearly the square of the shift.)"}),
    callout("u-large", "warning", "Too few data, too many data", rf"""
**With few data, you see ghosts.** We've drawn both groups from *the same* distribution. With 50 new values, the PSI is {NOISE[50]} on average, with 100 it's {NOISE[100]}, and with 1,000 it's {NOISE[1000]}. So with 50 values per day, the lamp is always on, although nothing is happening! (Rule of thumb for the noise with 10 groups: $9 \cdot \left(\frac1n + \frac1m\right)$.)

**With many data, the p-value becomes useless.** With a million rows, a KS test finds *every* difference "significant", even one that nobody would ever notice. A p-value answers "is there a difference at all?". With enough data, the answer is always yes.

So with large amounts of data, look at the *size* of the change (PSI, KS distance), and not at the p-value."""),
    viz("u-viz-noise", "The PSI when nothing at all has changed", "function-plot", {
        "x": {"min": 20, "max": 1000, "label": "number of new values"}, "y": {"min": 0, "max": 0.5, "label": "average PSI"},
        "params": [{"name": "k", "min": 3, "max": 20, "step": 1, "value": 10, "label": "number of groups"}],
        "functions": [{"expr": "(k-1)/x", "label": "pure noise", "color": PURPLE}, {"expr": "0.25+0*x", "label": "limit 0.25", "color": ORANGE, "dashed": True}, {"expr": "0.1+0*x", "label": "limit 0.1", "color": GREY, "dashed": True}],
        "points": [{"x": "100", "y": "(k-1)/100", "label": "100 values", "color": ORANGE}],
        "instructions": "With 10 groups, you need clearly more than 100 new values before a PSI of 0.1 means anything. Reduce the number of groups to 5: now fewer are enough. So with few data, take larger groups, or collect for a whole week."}),
    quick("u-qc-psi", r"Two groups. Training: $50\%, 50\%$. Now: $80\%, 20\%$. What's the PSI? ($\ln 1.6 = 0.47$, $\ln 0.4 = -0.916$, 2 decimals)", "0.42", r"$0.3 \cdot 0.47 + (-0.3) \cdot (-0.916) = 0.141 + 0.275 = 0.416$.", 0.006),

    callout("u-matters", "definition", "Part 3: Does it matter at all?", r"""
Now the most important experiment of the chapter. We trained a model with three columns: two important ones, and a useless one. Then we changed the world in four ways, one at a time, and measured four things:

- **PSI in:** the largest PSI among the input columns
- **PSI out:** the PSI of the model's *predictions*
- the accuracy, and the AUC

Before you look: which change will be the worst for the accuracy, and which one will have the largest PSI?"""),
    compare("u-table-matters", "What the monitoring sees, and what really happens (20 repetitions)", ["What changed?", "PSI in", "PSI out", "Accuracy", "AUC"], TABLE),
    worked("u-we-matters", "Reading the table", [
        ("The useless column", rf"PSI ${TABLE[1][1]}$: all the lamps are red. Accuracy: {TABLE[1][3]}, exactly as before. *A false alarm.*"),
        ("The important column", rf"Here, the PSI of the *predictions* rises, too: ${TABLE[2][2]}$. The accuracy falls a bit ({TABLE[2][3]}), because there are now more difficult cases. The AUC stays the same: the rule is still right."),
        ("More late orders", rf"Hardly any change in the inputs (${TABLE[3][1]}$), but the accuracy falls to {TABLE[3][3]}. The AUC has stayed the same. So the *order* is right, only the probabilities are too low."),
        ("The rule itself", rf"PSI ${TABLE[4][1]}$ and ${TABLE[4][2]}$: everything green! And the accuracy is down to {TABLE[4][3]}. The AUC, too: ${TABLE[4][4]}$. *The worst case is invisible.*"),
        ("The conclusion", r"Changes in the inputs are neither necessary nor sufficient for a problem. Only the comparison with the *truth* tells you what's really going on.")],
        "So the most important sensor isn't the PSI, but fresh labels. Everything else is a substitute for as long as you're waiting for them."),
    callout("u-delay", "definition", "And if the truth comes late?", r"""
Whether a delivery was late is known after an hour. Whether a loan is paid back, only after years. What can you do until then? From good to weak:

1. **Label a small sample yourself.** 100 cases per week, checked by a human, are worth more than any statistic.
2. **Faster stand-ins.** The loan: is the *first* instalment late? You know that after a month.
3. **The PSI of the predictions.** If the model suddenly predicts "late" twice as often, something has happened in columns that it *uses*.
4. **The PSI of the inputs**, sorted by how important the column is (B7.2). Useful for looking for the cause, but weak as an alarm.

And look at *groups*: a district with 3% of the orders can break completely without the overall accuracy moving."""),
    worked("u-we-prior", "Label drift: correct instead of retraining", [
        ("The situation", r"In training, 10% were late. Now, in the monsoon, it's 25%. The way late orders *look* hasn't changed. The model says: 60%."),
        ("Think in odds", r"(A5.2) The model's odds: $\frac{0.6}{0.4} = 1.5$."),
        ("Old and new basis", r"Odds before: $\frac{0.1}{0.9} = 0.111$. Now: $\frac{0.25}{0.75} = 0.333$. Three times as large."),
        ("Correct", r"$1.5 \cdot 3 = 4.5$. As a probability: $\frac{4.5}{5.5} \approx 0.82$."),
        ("Without any training!", r"One multiplication, and the probabilities are right again. The order of the cases doesn't change.")],
        "This also works after undersampling (B6.4), where you've changed the frequency yourself."),
    viz("u-viz-prior", "The same model in another season", "function-plot", {
        "x": {"min": 0.01, "max": 0.99, "label": "what the model says"}, "y": {"min": 0, "max": 1, "label": "corrected"},
        "params": [{"name": "o", "min": 0.02, "max": 0.5, "step": 0.01, "value": 0.1, "label": "share in training"}, {"name": "n", "min": 0.02, "max": 0.5, "step": 0.01, "value": 0.25, "label": "share today"}],
        "functions": [{"expr": "x*(n/o)/(x*(n/o)+(1-x)*((1-n)/(1-o)))", "label": "corrected probability", "color": PURPLE}, {"expr": "x", "label": "unchanged", "color": GREY, "dashed": True}],
        "points": [{"x": "0.6", "y": "0.6*(n/o)/(0.6*(n/o)+0.4*((1-n)/(1-o)))", "label": "60%", "color": ORANGE}],
        "instructions": "Make both shares equal: the curve becomes the diagonal, and nothing has to be corrected. If it's rarer today than in training, the curve falls below the diagonal."}),
    predict("u-prediction-alarm", "You monitor 50 columns, each one with a statistical test at the 5% level, once per day. Nothing at all changes in the world. How many alarms do you get per week?", ["None", "About 1", "About 5", "About 17"], 3,
        r"$50 \cdot 0.05 \cdot 7 = 17.5$. After two weeks, nobody reads the messages any more. And then the real alarm comes, and is number 18. This is called alarm fatigue, and it's the most frequent reason why monitoring fails."),

    callout("u-alarms", "definition", "Part 4: Good alarms", r"""
An alarm is only good if it (a) comes rarely, (b) is right, and (c) says what to do. The difficulty: the daily accuracy fluctuates by itself. With 100 labels per day and 80% accuracy, the standard error is $\sqrt{\frac{0.8 \cdot 0.2}{100}} = 4$ percentage points! So 75% on one day means nothing.

**The trick is patience.** One bad day is chance. Ten *slightly* bad days aren't. That's what **[[CUSUM]]** (*cumulative sum*) uses: it adds up what's missing, minus a small allowance:

$$S_t = \max\bigl(0,\; S_{t-1} + (\text{target} - \text{value}_t) - \text{allowance}\bigr)$$

If $S$ rises above a limit: alarm. Good days pull the sum down again, but never below 0. So old successes can't hide a new problem."""),
    worked("u-we-cusum", "Adding up patiently", [
        ("The settings", r"Target $80\%$, allowance $2$ points, limit $10$ points."),
        ("Day 1: 79%", r"$1$ is missing, minus $2$ of allowance: $-1$. So $S = 0$."),
        ("Day 2: 74%", r"$6 - 2 = 4$. $S = 4$."),
        ("Day 3: 73%", r"$4 + 7 - 2 = 9$. Not yet!"),
        ("Day 4: 75%", r"$9 + 5 - 2 = 12$. Above 10: alarm.")],
        "None of these days would be suspicious on its own. Together, they are."),
    callout("u-what", "note", "What belongs on the board?", r"""
Four floors, from the bottom to the top. If something is wrong, look from the bottom up:

1. **The machine:** does it answer? How fast (p99, B7.5)? How often does the fallback jump in?
2. **The data:** missing, impossible, constant, too few rows.
3. **The model:** distribution of the predictions, PSI of the *important* columns, share of unknown categories.
4. **The truth:** accuracy, recall and calibration with fresh labels, per group. And the number that the boss is interested in.

For each alarm, there's a note beside it: *who* looks, *what* do they check first, and *how* do they switch back to the old model?"""),
    viz("u-viz-loop", "The life of a model", "pipeline", {"orientation": "horizontal", "steps": [
        {"id": "s1", "label": "Check", "type": "data", "status": "active", "description": "are today's inputs whole and possible?"},
        {"id": "s2", "label": "Predict", "type": "model", "status": "active", "description": "and write down every input and every answer"},
        {"id": "s3", "label": "Compare", "type": "transform", "status": "active", "description": "as soon as the truth arrives: were we right?"},
        {"id": "s4", "label": "React", "type": "model", "status": "active", "description": "repair, correct, retrain, or switch back"}]}),

    callout("u-retrain", "definition", "Part 5: Retraining", r"""
There are three strategies: *at fixed times* (every Monday), *after an alarm*, or *all the time*. And always the same question: with which data? A long history gives many examples, but also old rules.

We've let the rule of the world turn, once suddenly (the bridge on day 30), and once a little every day (a fashion). 100 orders per day, for 60 days."""),
    compare("u-table-policy", "Mean accuracy over 53 days, 30 repetitions", ["Retraining", "Sudden change", "Slow change", "Trainings"], POLICY),
    worked("u-we-policy", "What we learn from it", [
        ("Never", rf"{POLICY[0][1]} and {POLICY[0][2]}. For comparison: a coin has 50%."),
        ("Daily, with everything", rf"{POLICY[1][1]} and {POLICY[1][2]}. 53 trainings, and still bad! The old data shout down the new ones."),
        ("Daily, last week only", rf"{POLICY[2][1]} and {POLICY[2][2]}. The *window* was the important thing, not the frequency."),
        ("Weekly", rf"{POLICY[3][1]} and {POLICY[3][2]} with only {POLICY[3][3]} trainings. Nearly as good."),
        ("After an alarm", rf"{POLICY[4][1]} and {POLICY[4][2]} with {POLICY[4][3]} trainings on average. It only does something if it's necessary, but it needs fresh labels.")],
        "Which window is the right one? Try it out with walk-forward validation (B7.3): the past knows how fast your world changes."),
    counter("u-counter", "Automatic retraining, and everything is fine",
        "We simply retrain every night automatically. Then we don't need any monitoring.",
        "Then you automatically learn every mistake as well. If a pipe breaks and all the distances are 0, the new model learns from this garbage, and goes live at night while everybody is asleep. The old one would at least have remained the old one. So every new model has to pass an exam before it's allowed to go live: better than the old one on the same, most recent data, no worse in any important group, and inputs that have been checked. If it fails, the old one stays, and somebody gets a message. Automatic retraining needs MORE monitoring, not less."),
    fill("u-fill", "Your turn: correct and add up", [
        r"In training, 20% were late, and now it's 50%. The model says 50%.",
        (r"The odds of the model are $\;?$", "1"),
        (r"Old odds of the basis: $\frac{0.2}{0.8} = 0.25$. New: $1$. The factor is $\;?$", "4"),
        (r"So the corrected probability is $\;?$", "0.8"),
        r"CUSUM with target 90, allowance 1 and limit 6. The days: 88, 87, 91, 85.",
        (r"The sum after the third day is $\;?$", "1"),
        (r"And after the fourth one $\;?$", "5")],
        r"$\frac{1 \cdot 4}{1 + 4} = 0.8$. The sums: $2 - 1 = 1$, then $1 + 3 - 1 = 3$, then $3 - 1 - 1 = 1$, then $1 + 5 - 1 = 5$. No alarm yet."),
    compare("u-table", "Everything at a glance", ["Sensor", "Finds", "Blind for", "Delay"], [
        ["Data checks", "broken pipes", "real changes", "none"], ["PSI of the inputs", "other customers, seasons", "a new rule", "a day"], ["PSI of the outputs", "changes in important columns", "a new rule", "a day"], ["Fresh labels", "everything that matters", "nothing", "as long as the truth takes"], ["CUSUM on labels", "small, lasting declines", "single bad days (on purpose)", "a few days more"]]),
    pitfall("u-pitfall-reference", "I compare this week with last week. The PSI is always tiny, so nothing is changing.",
        "Slow drift hides like this: 1% per week is invisible, and after a year, everything is different. You climb a mountain, and look only at the last step each time. Compare with a *fixed* point: the data with which the model that's running was trained. And for series with a season, compare with the same month last year as well, or else you'll sound the alarm every autumn."),
    pitfall("u-pitfall-own", "Since we've been warning customers and sending a second driver, hardly any delivery with a high risk has been late. So the model is wrong: it's always warning for nothing.",
        "The model has changed its own truth! Because you acted on it, the disaster didn't happen. If you now train with these data, the model learns: \"these cases are harmless\". That's the feedback loop from B7.5. The remedy: for a small random share of the risky cases, do *nothing*, and look at what would have happened. Only with them can you measure and train honestly."),
    deeper("u-deeper", "Change points, classifier tests, and importance weights", r"""
**CUSUM is optimal.** Behind it lies a likelihood ratio: if you add up $\ln\frac{p_1(x_t)}{p_0(x_t)}$ and never let the sum fall below 0, then among all the methods with the same rate of false alarms, you have the shortest worst-case delay (Lorden 1971, Moustakides 1986). For normal data, $\ln\frac{p_1}{p_0}$ is exactly "deviation minus allowance", with the allowance *halfway* between the good and the bad value. So choose the allowance as half of the decline that you want to find.

**A classifier as a detector.** Univariate tests look at each column on its own. If distance and rain have each remained the same, but are now *connected*, they see nothing. The trick: label old data with 0 and new ones with 1, and train a classifier. If its AUC is 0.5, nobody can tell them apart. If it's 0.8, something has changed, and the feature importance tells you what. It's one of the most useful tools in practice, and you'll run it in the next stage.

**Repairing data drift without new labels.** If only $P(x)$ has changed, weight the training examples with $w(x) = \frac{p_{\text{new}}(x)}{p_{\text{old}}(x)}$. The error weighted in this way is an unbiased estimate of the error in the *new* world. And you don't have to estimate the densities: the classifier from the previous paragraph gives you $w(x) = \frac{P(\text{new} \mid x)}{P(\text{old} \mid x)}$ (with equally large groups). The limit: where there were no old data, weights don't help, and extreme weights make everything noisy.

**Label drift without labels.** If only $P(y)$ has changed, you can find the new shares from the *predictions*: with the confusion matrix $C_{ij} = P(\hat y = i, y = j)$ from the validation data and the frequencies $\mu_i$ of the new predictions, solve $C w = \mu$. Then $w_j$ is the factor $\frac{q(y = j)}{p(y = j)}$ (*black box shift estimation*, Lipton and others, 2018).

**And concept drift?** There's no trick for it. $P(y \mid x)$ can't be seen in $x$ alone. Whoever promises you "concept drift detection without labels" is measuring something else."""),
    case_study(r"""**Spring 2020.** Within a few weeks, people all over the world bought toilet paper, yeast and dumbbells instead of suitcases and suits. Forecasting models for shops, airlines and power grids had never seen anything like it. Teams that had monitoring and a short training window were back on their feet after days. Others went on ordering suitcases for weeks.

**Zillow** bought houses in the USA automatically, on the basis of its own price model. In 2021, the market changed more quickly than the model did. The company had bought many houses at too high a price, wrote off several hundred million dollars, closed the business, and let a quarter of its employees go.

**In hospitals,** a widely used warning system for blood poisoning was checked with new data in 2021. Instead of the AUC of at least 0.76 that had been promised, the researchers found 0.63. Another place, other patients, other habits: drift in space instead of in time. So measure every model that you take over *in your own place* first.

**In deep learning and with language models,** the same questions remain. Users ask other things than a year ago. A provider changes the model behind the same name. So there, too: write down the inputs and outputs, have a sample checked regularly, and keep a fixed set of test questions that you run every day."""),
    summary(["Models fail quietly. Without monitoring, the customers notice it first.",
             "Three kinds of drift: the inputs, the frequency of the classes, or the rule itself. And most frequently: something has broken.",
             "Simple data checks come first: missing, impossible, constant, too few.",
             "The PSI and the KS distance measure how far two distributions are apart. Mind the amount of data.",
             "A changed column isn't yet a problem. A changed rule is one, and no column shows it.",
             "Fresh labels are the best sensor. For label drift, a correction of the odds is often enough.",
             "Good alarms are patient: CUSUM adds up small shortfalls.",
             "When retraining, the window is more important than the frequency. And each new model has to pass an exam."],
            [r"\text{PSI} = \sum_i (q_i - p_i) \ln\tfrac{q_i}{p_i}", r"D = \max_x |F_{\text{old}}(x) - F_{\text{new}}(x)|", r"\text{odds}' = \text{odds} \cdot \tfrac{\text{new basis}}{\text{old basis}}"]),
]

REINFORCE = ([
    trace_block("r-trace", "The PSI, group by group", TRACE, ["The shares in training: near, medium, far.", "The shares last week.", "The logarithms of new divided by old. Minus means: it has become rarer.", "One summand per group. None of them is negative.", "The sum: nearly 0.25, so look at it."], [(3, "parts"), (4, "psi")]),
    runnable("r-code-kinds", "The loud false alarm and the quiet catastrophe", CODE_KINDS),
    runnable("r-code-alarm", "Four alarms compared", CODE_ALARM),
    runnable("r-code-lib", "The way you'd do it at work: KS tests and a classifier as a detector", CODE_LIB, ("numpy", "scipy", "scikit-learn")),
    spot("Find the flaw", [r"In training, 5% of the payments were fraud. We compared 2 million old rows with 2 million new ones.", r"For the column *amount*, the KS distance is 0.004.",
        r"The p-value is below 0.001, so the model must be retrained at once.", r"In addition, we'll check the recall with the fraud cases that have been confirmed since then."], 2,
        r"With 2 million rows, *every* tiny difference is significant. A distance of 0.004 means: nowhere do the cumulative shares differ by more than 0.4 percentage points. That's practically nothing. The size counts, not the p-value. The last line is the right way."),
    matching("What has happened?", [("Yesterday everything was normal, and today 60% of a column is empty", "A broken pipe"), ("Inputs calm, predictions calm, accuracy falling", "Concept drift"), ("More young customers than before", "Data drift"), ("AUC the same, but all the probabilities too low", "Label drift: correct the odds"), ("50 alarms per week, none of them important", "Limits too strict: alarm fatigue")],
        "First look at which sensors move and which don't. The pattern gives away the cause."),
    cards([("What's concept drift?", "The relationship between inputs and target changes: the same input now has another right answer."), ("From what PSI on does one speak of a clear change?", "From about 0.25. Below 0.1, it's calm."), ("What does the KS distance measure?", "The largest gap between the two cumulative distributions."), ("Why is a p-value useless with a million rows?", "Even differences that nobody would notice become significant."),
           ("What's the best sensor for problems?", "Fresh labels, even if it's only a small sample."), ("How does CUSUM work?", "It adds up what's missing to the target, minus an allowance, and never falls below 0."), ("Which comparison hides slow drift?", "Always comparing with last week instead of with the training data."), ("What must a newly trained model do before it goes live?", "Beat the old one on the most recent data, without any group getting worse.")]),
    explain("In 3–5 sentences, explain to a friend why a model can get worse although all its inputs look the same as always.", "The model has learned a rule about how the inputs are connected with the answer. The inputs may look exactly as before, while the connection has changed. For example, short distances used to mean punctual deliveries, but since the bridge was closed, exactly these are slow. In the inputs, you see nothing of this: the distances are the same. You only notice it if you compare the predictions with what really happened.",
            ["The model has learned a relationship", "The relationship can change while the inputs stay the same", "An example of it", "Only a comparison with the truth shows it"]),
], practices([
    ("calculator", r"Calculate the PSI for four groups. Training: $25\%$ each. Now: $10\%, 20\%, 30\%, 40\%$. Which group contributes most, and why isn't it the one with 40%, although both differ by 15 points?",
     r"""The summands $(q - p) \ln\frac{q}{p}$:

- $-0.15 \cdot \ln 0.4 = -0.15 \cdot (-0.916) = 0.137$
- $-0.05 \cdot \ln 0.8 = -0.05 \cdot (-0.223) = 0.011$
- $0.05 \cdot \ln 1.2 = 0.05 \cdot 0.182 = 0.009$
- $0.15 \cdot \ln 1.6 = 0.15 \cdot 0.470 = 0.071$

**Sum: $0.228$.** Nearly a clear change.

**The first group contributes most** ($0.137$ against $0.071$). The logarithm looks at the *ratio*: from 25 to 10, it's been divided by 2.5, and from 25 to 40, it's only been multiplied by 1.6. Losing something nearly completely is a stronger change than growing by the same number of points.

This has a consequence for practice: groups that become nearly empty dominate the PSI. So don't choose too many groups, and look at which one is responsible."""),
    ("calculator", r"Your accuracy is 90%, and you get 400 labels per week. How large is the standard error for one week? The accuracy really falls to 87%. After how many weeks does the mean lie two standard errors below 90% on average? What does the answer change if the 3 points all come from one customer group that makes up 10% of the orders?",
     r"""**Standard error for one week:** $\sqrt{\frac{0.9 \cdot 0.1}{400}} = 0.015$, so 1.5 points.

**After one week**, 87% lies exactly $\frac{3}{1.5} = 2$ standard errors below. So one week is just enough *on average* (that is, in about half of the cases). After two weeks: $1.5 / \sqrt 2 = 1.06$, so $2.8$ standard errors: quite certain.

**The group.** If 10% of the orders cause a decline of 3 points in total, then in this group the accuracy has fallen by $\frac{3}{0.1} = 30$ points: from 90% to 60%!

In the group, there are 40 labels per week. Standard error: $\sqrt{\frac{0.9 \cdot 0.1}{40}} \approx 4.7$ points. The decline is $\frac{30}{4.7} \approx 6.3$ standard errors. Although there are ten times fewer labels, you see it *much* more clearly, after a single week.

**The lesson:** averages dilute. Monitor the important groups separately. But not 500 of them, or else you'll have the problem with the false alarms."""),
    ("help", "On Monday morning, there's an alarm: the model predicts \"late\" for 31% of the orders, instead of the usual 8%. You're on duty. Write down your first six steps, in order. When do you switch back to the fallback?",
     r"""1. **Look at the time and the size.** Since when exactly? A jump at 3:00 at night smells of a new version or a changed pipe, and a slow rise since 7:00 of the weather or a strike.

2. **Is it perhaps true?** Look out of the window: a flood, a marathon, a strike? Look at the orders that have already arrived. If 30% really were late, the model is right!

3. **What was changed?** New app version, new model, new data source, all since Friday. In most cases, you've found it now.

4. **Check the pipes:** missing values, units, constant columns, number of rows, time zone.

5. **Which column is driving it?** Compare the most important columns with last Monday (not with Sunday!). Look at three individual cases completely, by hand.

6. **Write it down and inform people,** even if you don't know the reason yet.

**When do you switch back?** At once if steps 2 to 4 suggest that the inputs are wrong: then every answer is worthless, and each minute costs vouchers. Not if the model is right about a real event: that's exactly when it's needed most.

If you don't know after 15 minutes: compare the damage. Too many warnings cost 5 rupees each, and missed ones 40. Here, it might even be better to let it go on running. This consideration belongs in the note *beside* the alarm, written on a quiet afternoon, and not on Monday at 7."""),
    ("help", "A bank asks you to monitor a model for loans. The truth (paid back or not) is only known after two years. Which sensors do you build in, what does each of them tell you, and what does it not tell you? And there's one more problem: the bank only gives loans to people with a good score. What does this mean for the labels?",
     r"""**Sensors, from fast to slow:**

- *Data checks, daily:* broken pipes. Say nothing about the rule.
- *PSI of the applications and of the scores, weekly:* are other people applying? Is the share of approvals changing? Doesn't show whether the rule still holds.
- *First instalment late, after 1 to 2 months; three months behind, after half a year:* early stand-ins. Not the truth itself, but strongly related to it. Compare always the same *age*: the loans from January after 3 months with those from last January after 3 months.
- *Economic indicators:* unemployment, interest rates. A warning that the rule could change, before it's visible in the data.
- *The truth, after two years:* complete evaluation, per group.

**The second problem: rejected applicants have no label.** Nobody knows whether they would have paid it back. So:

- The accuracy is only measured with approved people. About the others, you know nothing at all.
- If you retrain only with the approved ones, the model never learns what bad applications look like. After a few rounds, it becomes careless.
- Whoever was wrongly rejected never appears in any statistic as a mistake.

**What helps:** give a small random share of the applications just below the limit a (small) loan. That costs a little, but it's the only honest source of information. Or buy data from a credit agency: did the rejected person pay back a loan somewhere else?

It's the same thought as the 5% of random displays in B7.5: whoever wants to learn must sometimes act differently from what the model says."""),
    ("help", "**An open problem. There's no recipe this time.** You're the only ML person in a company with 12 models in operation: prices, recommendations, fraud, text recognition, and so on. Nobody has ever monitored them. You have four weeks, and after that one hour per day. Make a plan. What do you build first? How do you decide which model comes first? How do you prevent alarm fatigue? What happens when you're on holiday?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. Make a list first (days 1 and 2).** For each model: what does it decide? What does an hour, and what does a month of wrong answers cost? How fast does the truth arrive? Who gets annoyed first? Is there a fallback? Presumably, two of them aren't used by anybody any more: switch them off! That's the cheapest maintenance.

**2. Order by damage × probability.** Fraud and prices probably come first. Text recognition, whose world hardly changes, last.

**3. One tool for all of them, not twelve (week 1).** The same three things for every model: write down every input and output with a time and version; four data checks (missing, impossible, constant, number of rows); number of answers, latency, share of fallbacks. This alone finds most accidents.

**4. The truth for the top 3 (weeks 2 and 3).** Join the labels with the logged predictions. One figure per model and week, plus the two or three most important groups. Where the truth takes a long time: let somebody check 50 cases per week.

**5. Few alarms (week 4).** Two classes. *Wake me up:* no answers, or impossible inputs, or a number that costs money at once. At most one false one per month. *Look on Monday:* everything else, on one page. Every alarm that three times in a row led to no action is deleted or loosened. PSI values of single columns never trigger an alarm: they're only on the page, for looking for causes.

**6. Holidays.** For each alarm, half a page: what does it mean, how do I switch back, whom do I call? Let a colleague go through it *once as an exercise* while you're watching. The best plan is a button "back to the last version" that everybody can press without understanding anything.

**7. The hour per day.** Monday: the page. In the other hours: remove the reason for the last alarm, instead of getting better at reacting to it.

The most common mistake is to build a wonderful dashboard with 400 curves first. Nobody looks at it after the second week. Better: five numbers that somebody really reads."""),
]))

PRACTICE = (maths([
    (r"One group of the PSI: $p = 0.2$, $q = 0.1$. What's its summand? ($\ln 0.5 = -0.693$, 3 decimals)", "0.069", 0.0006, r"One PSI bin contributes $(q - p)\ln\frac{q}{p}$, where $p$ is the baseline share and $q$ is the new share."),
    (r"Old: $1, 2, 3, 4, 5$. New: $4, 5, 6, 7, 8$. What's the KS distance?", "0.6", 0.001, r"Compare the two empirical CDFs $F_{\text{old}}(x)$ and $F_{\text{new}}(x)$ and find the largest vertical gap $|F_{\text{old}}(x) - F_{\text{new}}(x)|$."),
    (r"30 columns are tested daily at the 5% level. Nothing changes. How many false alarms are there per day on average?", "1.5", 0.001, r"Multiply the number of features tested per day by the per-test false-positive rate $\alpha$."),
    (r"Accuracy 90%, 900 labels per week. What's the standard error, in percentage points?", "1", 0.001, r"Use the binomial standard error $\sqrt{\frac{p(1 - p)}{n}}$, then convert from a proportion to percentage points ($\times 100$)."),
    (r"In training: 50% positive (after balancing). In reality: 10%. The model says 0.9. What's the corrected probability?", "0.5", 0.001, r"Convert the model probability to odds $\frac{p}{1-p}$, multiply by the prior-odds ratio $\frac{\pi_{\text{real}}/(1-\pi_{\text{real}})}{\pi_{\text{train}}/(1-\pi_{\text{train}})}$, then convert back to a probability."),
    (r"CUSUM: target 80, allowance 2. The values 75, 76, 84, 77. What's the sum after the fourth day?", "1", 0.001, r"Update step by step with $S_t = \max\big(0,\; S_{t-1} + (\text{target} - y_t - \text{allowance})\big)$, clamping negative values to $0$."),
    (r"The PSI noise is about $9 \cdot \left(\frac1n + \frac1m\right)$. What is it for $n = 90$ and very large $m$?", "0.1", 0.001, r"As $m \to \infty$, the $\frac{1}{m}$ term vanishes, leaving only the $\frac{1}{n}$ term."),
    (r"A district has 5% of the orders. There, the accuracy falls from 90% to 50%. By how many percentage points does the overall accuracy fall?", "2", 0.001, r"Multiply the slice's share of total traffic by the accuracy drop inside that slice."),
    (r"A model loses 0.5 points of accuracy per week. It should never lose more than 3 points. After how many weeks at the latest must you retrain it?", "6", 0.001, r"Divide the maximum tolerable accuracy drop by the weekly degradation rate."),
]), coding([
    ("Write `psi(old, new)` for two lists of shares (each adds up to 1). Replace shares below 0.0001 with 0.0001. Round to 3 decimals.",
     "import math\n\ndef psi(old, new):\n    # TODO\n    pass\n\nprint(psi([0.5, 0.3, 0.2], [0.3, 0.3, 0.4]))",
     "import math\n\ndef psi(old, new):\n    total = 0\n    for p, q in zip(old, new):\n        p, q = max(p, 0.0001), max(q, 0.0001)\n        total += (q - p) * math.log(q / p)\n    return round(total, 3)\n\nprint(psi([0.5, 0.3, 0.2], [0.3, 0.3, 0.4]))",
     "assert psi([0.5, 0.5], [0.5, 0.5]) is not None, 'nothing is returned yet'\nassert psi([0.5, 0.3, 0.2], [0.3, 0.3, 0.4]) == 0.241\nassert psi([0.5, 0.5], [0.5, 0.5]) == 0\nassert psi([0.3, 0.3, 0.4], [0.5, 0.3, 0.2]) == 0.241, 'both directions give the same'\nassert psi([1, 0], [0.9, 0.1]) == 0.701, 'an empty group must not crash it'",
     ["`max(p, 0.0001)` protects you from dividing by 0.", "`math.log` is the natural logarithm."]),
    ("Write `alarm_day(values, target, allowance, limit)`: CUSUM. Return the number of the first day (counting from 1) on which the sum is *above* the limit, or `None`.",
     "def alarm_day(values, target, allowance, limit):\n    # TODO\n    pass\n\nprint(alarm_day([79, 74, 73, 75], 80, 2, 10))",
     "def alarm_day(values, target, allowance, limit):\n    total = 0\n    for day, value in enumerate(values, 1):\n        total = max(0, total + target - value - allowance)\n        if total > limit:\n            return day\n    return None\n\nprint(alarm_day([79, 74, 73, 75], 80, 2, 10))",
     "assert alarm_day([79, 74, 73, 75], 80, 2, 10) == 4\nassert alarm_day([79, 74, 73, 75], 80, 2, 12) is None, 'exactly the limit is not yet an alarm'\nassert alarm_day([99, 99, 99, 70, 70], 80, 2, 10) == 5, 'good days must not be saved up'\nassert alarm_day([60], 80, 2, 10) == 1\nassert alarm_day([], 80, 2, 10) is None",
     ["The sum never falls below 0: `max(0, ...)`.", "`enumerate(values, 1)` counts from 1."]),
    ("Write `promote(old_right, new_right, groups, tolerance)`: three lists of the same length. For each case: did the old model get it right (1/0), did the new one, and which group does the case belong to? Return `True` only if the new one is better overall (strictly) and isn't worse by more than `tolerance` (share) in any group.",
     "def promote(old_right, new_right, groups, tolerance):\n    # TODO\n    pass\n\nprint(promote([1, 0, 0, 1], [1, 1, 1, 0], ['a', 'a', 'a', 'b'], 0.1))",
     "def promote(old_right, new_right, groups, tolerance):\n    if sum(new_right) <= sum(old_right):\n        return False\n    for g in set(groups):\n        rows = [i for i, x in enumerate(groups) if x == g]\n        old = sum(old_right[i] for i in rows) / len(rows)\n        new = sum(new_right[i] for i in rows) / len(rows)\n        if old - new > tolerance:\n            return False\n    return True\n\nprint(promote([1, 0, 0, 1], [1, 1, 1, 0], ['a', 'a', 'a', 'b'], 0.1))",
     "assert promote([1, 0], [1, 1], ['a', 'a'], 0) is not None, 'nothing is returned yet'\nassert promote([1, 0], [1, 1], ['a', 'a'], 0) is True\nassert promote([1, 0, 0, 1], [1, 1, 1, 0], ['a', 'a', 'a', 'b'], 0.1) is False, 'group b has got worse'\nassert promote([1, 0, 0, 1], [1, 1, 1, 0], ['a', 'a', 'a', 'b'], 1) is True\nassert promote([1, 1], [1, 1], ['a', 'b'], 0) is False, 'equally good is not a reason to change'\nassert promote([0, 0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 0], list('aaabbbb'), 0.25) is True, 'exactly the tolerance is allowed'",
     ["First check the total, then each group with `set(groups)`.", "Compare shares, not numbers: the groups have different sizes."]),
]), concepts([
    ("All the input columns and the distribution of the predictions look exactly as they did in training. What do you know about the accuracy?", ["It's still good", "It has certainly fallen", "Nothing certain: the rule between inputs and target may have changed", "It has risen"], 2, "That's the row \"the rule itself\" in our table. Only labels can show it."),
    ("The AUC is unchanged, but the predicted probabilities are clearly too low on average. What do you do first?", ["Correct the odds with the new frequency: this is label drift", "Build a new model with more layers", "Throw out the columns with the highest PSI", "Nothing, the AUC is all that counts"], 0, "The order is right, only the basis has shifted. One multiplication is enough. And without it, every threshold is wrong."),
    ("Why should every new model pass an exam before it replaces the old one automatically?", ["Because exams are required by law", "Because training takes a long time", "Because new models are always worse", "Because it may have been trained with broken data, and otherwise the mistake goes live at night"], 3, "Automatic retraining without an exam automatically spreads every data error."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which statements are true? Select all.", [0, 2, 4], "A high PSI in a useless column does no harm. And with huge amounts of data, tiny p-values say nothing about the size of the change.", {"options": ["Concept drift can be invisible in the inputs", "A high PSI always means a worse model", "Broken data pipes are a frequent reason for bad predictions", "A p-value below 0.001 proves that the change is important", "A decline in a small group can disappear in the overall accuracy"]}),
    ("numerical", "Numerical", r"Two groups: training $50\%, 50\%$, now $75\%, 25\%$. What's the PSI? ($\ln 1.5 = 0.405$, $\ln 0.5 = -0.693$, 2 decimals)", "0.27", r"$0.25 \cdot 0.405 + 0.25 \cdot 0.693 = 0.2746$.", {"tolerance": 0.006}),
    ("true-false", "Theory", "If you retrain the model automatically every night, you don't need any monitoring.", 1, "False: then every broken pipe goes straight into the next model.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", "In training, 20% were positive, and now it's 50%. The model says 0.2. What's the corrected probability?", "0.5", r"Odds $0.25$, factor $\frac{1}{0.25} = 4$: odds $1$, so $0.5$.", {"tolerance": 0.001}),
    ("mcq", "Intuition", "You have 50 fresh cases per day. The daily PSI is around 0.2 every day. What's the most probable reason?", 3, r"The noise is about $9 \cdot \frac{1}{50} = 0.18$. Put a week or a month together.", {"options": ["Strong data drift", "Concept drift", "A broken sensor", "The noise of 50 cases: even without any drift, the PSI is that large"]}),
    ("numerical", "Numerical", "CUSUM with target 90 and allowance 2. The values: 86, 92, 85. What's the sum at the end?", "3", r"$4 - 2 = 2$, then $\max(0, 2 - 2 - 2) = 0$, then $5 - 2 = 3$.", {"tolerance": 0.001}),
    ("debugging", "Coding", "This monitoring has been running for a year and has never raised an alarm, although the customers have changed completely. Why?", 1, "The reference moves along every week. Slow drift remains invisible. Compare with the training data of the running model.", {"code": "reference = load_week(0)\nfor week in range(1, 53):\n    new = load_week(week)\n    if psi(reference, new) > 0.25:\n        alarm(week)\n    reference = new",
        "options": ["The limit 0.25 is too low", "The reference is replaced every week, so slow drift is never seen", "`range(1, 53)` is too short", "PSI doesn't work for weeks"]}),
    ("interpretation", "Practical", "PSI of the inputs: calm. PSI of the predictions: calm. Accuracy with fresh labels: from 85% to 72% in one week. What do you suspect first?", 2, "Either the rule has changed, or the *labels* are wrong. (Always check this, too: has the definition of \"late\" been changed?)", {"options": ["Data drift", "A useless column has shifted", "Concept drift, or a change in the way the labels are made", "Everything is fine, the PSI is calm"]}),
    ("ordering", "Practical", "An alarm comes. In which order do you look?", [1, 3, 0, 2], "From the bottom up, and from cheap to expensive. Most problems end at the second step.", {"items": ["Have the distributions of the important columns and of the predictions changed?", "Is the service running, and was anything changed yesterday?", "Compare with fresh labels, per group: is it concept drift?", "Are the inputs whole: missing, impossible, constant values?"]}),
    ("interview", "Intuition", "An interviewer asks: *\"Your model has been in production for six months. How do you know that it's still good?\"* Write your answer, then tick the points you covered.",
     ["Compares logged predictions with fresh labels, per group, and says what to do if the labels come late (sample, stand-ins, distribution of the predictions)", "Distinguishes between broken data, data drift, label drift and concept drift, and knows that the last one can't be seen in the inputs", "Has a plan for reactions: patient alarms with few false ones, a fallback, retraining with a suitable window, and an exam before the change"], "Don't begin with the name of a tool, but with the question of when the truth is known.", {}),
])

STARTER = '''import numpy as np


def quality(column, low, high, max_missing):
    # TODO: a list with the problems, in this order:
    # "missing"  if the share of nan values is above max_missing
    # "range"    if a known value lies below low or above high
    # "constant" if there are at least two known values, and all of them are the same
    pass


def psi(old, new, k=10):
    # TODO: the k groups come from the quantiles 1/k, 2/k, ... of the OLD data (np.searchsorted with the default side).
    # Replace shares below 1e-4 with 1e-4.
    pass


def ks(a, b):
    # TODO: the largest gap between the shares "at most x", over all the values x that occur
    pass


def correct_prior(p, old, new):
    # TODO: multiply the odds of p with (odds of new) / (odds of old), and turn them back into a probability.
    # p can be a number or an array.
    pass


def cusum(values, target, slack, limit):
    # TODO: the index (from 0) of the first value at which the sum is above the limit, otherwise -1
    pass


def operate(days, fit, score, window, target, slack, limit):
    # TODO: the first model learns from days[:window]: model = fit(list of days). Then for each day d from "window" on:
    #   1. note score(model, days[d])
    #   2. CUSUM over all the scores since the last training. If there's an alarm: train with the last "window" days
    #      (up to and including d), note d as an alarm, and begin to add up from 0 again.
    # Return (scores, alarms)
    pass


# ---- the demo ----
rng = np.random.default_rng(0)
if quality([1.0, 2.0], 0, 5, 0.1) is not None:
    for name, c in (("fine", rng.uniform(0, 12, 200)), ("in metres", rng.uniform(0, 12000, 200)), ("sensor stuck", np.full(200, 5.0)), ("half empty", np.where(rng.random(200) < 0.5, np.nan, 5 + rng.random(200)))):
        print(f"{name:<13} {quality(c, 0, 30, 0.05)}")
if psi(rng.normal(size=100), rng.normal(size=100)) is not None and ks([1, 2], [2, 3]) is not None:
    old = rng.normal(size=5000)
    for name, new in (("same, 5000 values", rng.normal(size=5000)), ("same, 50 values", rng.normal(size=50)), ("shifted by 0.5", rng.normal(0.5, 1, 5000))):
        print(f"{name:<18} PSI {psi(old, new):.3f}   KS {ks(old, new):.3f}")
if correct_prior(0.5, 0.1, 0.2) is not None:
    print("60% in the monsoon becomes", round(float(correct_prior(0.6, 0.1, 0.25)), 2))


def day(d):                                                   # on day 30, the bridge is closed: the rule turns
    a = 0 if d < 30 else 1.8
    X = rng.normal(size=(100, 2))
    return X, np.where(rng.random(100) < 1 / (1 + np.exp(-2.5 * X @ [np.cos(a), np.sin(a)])), 1, -1)


def fit(days):                                                # least squares on -1 and 1
    return np.linalg.lstsq(np.vstack([X for X, y in days]), np.hstack([y for X, y in days]), rcond=None)[0]


def score(w, today):
    return float(np.mean(np.sign(today[0] @ w) == today[1]))


world = [day(d) for d in range(60)]
if operate(world, fit, score, 4, 0.8, 0.03, 0.15) is not None:
    scores, alarms = operate(world, fit, score, 4, 0.8, 0.03, 0.15)
    print("with monitoring: ", round(float(np.mean(scores)), 2), " alarms on days", alarms)
    print("never retrained: ", round(float(np.mean(operate(world, fit, score, 4, 0.8, 0.03, 1e9)[0])), 2))
'''
M1 = """import numpy as np
_n = float('nan')
_q = quality([1.0, 2.0, 3.0], 0, 5, 0.1)
assert _q is not None, 'quality returns nothing yet'
assert _q == [] and quality([1.0, _n, 2.0], 0, 5, 0.3) == ['missing'] and quality([1.0, _n, 2.0, 3.0], 0, 5, 0.25) == [], 'exactly the limit is still allowed'
assert quality([1.0, 6.0], 0, 5, 0) == ['range'] and quality([-1.0, 2.0], 0, 5, 0) == ['range'] and quality([0.0, 5.0], 0, 5, 0) == []
assert quality([4.0, 4.0, _n], 0, 5, 0.1) == ['missing', 'constant'] and quality([9.0, 9.0], 0, 5, 0) == ['range', 'constant']
assert quality([4.0], 0, 5, 0) == [] and quality([_n, _n], 0, 5, 0.5) == ['missing'], 'no crash if everything is missing'
_o = np.arange(1000.0)
_p = psi(_o, np.concatenate([_o[:100], _o[:900]]), 10)
assert _p is not None, 'psi returns nothing yet'
assert np.isclose(_p, 0.1 * np.log(2) + (1e-4 - 0.1) * np.log(1e-3)), 'the first group doubles, and the last one becomes empty'
assert np.isclose(psi(_o, _o), 0) and np.isclose(psi(_o, _o[:250], 4), 0.75 * np.log(4) + 3 * (1e-4 - 0.25) * np.log(4e-4))
_k = ks([1, 2, 3, 4], [3, 4, 5, 6])
assert _k is not None, 'ks returns nothing yet'
assert np.isclose(_k, 0.5) and np.isclose(ks([3, 4, 5, 6], [1, 2, 3, 4]), 0.5) and ks([4, 1, 3], [1, 3, 4]) == 0 and ks([1, 2], [5, 6, 7]) == 1 and np.isclose(ks([5, 5, 5, 9], [5, 9, 9, 9]), 0.5)
assert np.isclose(ks([1, 2, 3, 4, 5, 6], [2, 4, 9]), 1 / 3), 'the groups may have different sizes'"""
M2 = """import numpy as np
_c = correct_prior(0.6, 0.1, 0.25)
assert _c is not None, 'correct_prior returns nothing yet'
assert np.isclose(_c, 4.5 / 5.5) and np.isclose(correct_prior(0.9, 0.5, 0.1), 0.5) and np.isclose(correct_prior(0.3, 0.2, 0.2), 0.3)
assert np.allclose(correct_prior(np.array([0.2, 0.5]), 0.2, 0.5), [0.5, 0.8]), 'arrays, too'
_d = cusum([79, 74, 73, 75], 80, 2, 10)
assert _d is not None, 'cusum returns nothing yet'
assert _d == 3 and cusum([79, 74, 73, 75], 80, 2, 12) == -1, 'above the limit, not equal to it'
assert cusum([99, 99, 99, 70, 70], 80, 2, 10) == 4, 'good days must not be saved up' 
assert cusum([], 80, 2, 10) == -1 and cusum([60, 60], 80, 2, 10) == 0"""
M3 = """_log = []
def _fit(days):
    _log.append(list(days))
    return days[-1]
def _score(model, today):
    return 80 if model == today else 60
_days = ['a'] * 5 + ['b'] * 5 + ['c'] * 3
_r = operate(_days, _fit, _score, 2, 80, 2, 20)
assert _r is not None, 'operate returns nothing yet'
assert _log[0] == ['a', 'a'], 'the first model only sees the first window'
assert list(_r[0]) == [80, 80, 80, 60, 60, 80, 80, 80, 60, 60, 80], 'the scores of days 2 to 12'
assert list(_r[1]) == [6, 11], 'the alarm comes on the second bad day, both times: after a training, add up from 0 again'
assert _log[1] == ['b', 'b'] and _log[2] == ['c', 'c'] and len(_log) == 3, 'train with the last days, including today'
_log.clear()
assert operate(_days, _fit, _score, 3, 80, 2, 1000)[1] == [] and len(_log) == 1"""

write_chapter(MODULE, "ap-monitoring", SLUG, "Monitoring & Drift", [
    ("data drift", "The distribution of the inputs changes, but the rule stays the same.", r"P(x)"),
    ("label drift", "The frequency of the classes changes.", r"P(y)"),
    ("concept drift", "The relationship between inputs and target changes. It can't be seen in the inputs alone.", r"P(y \mid x)"),
    ("PSI", "Population stability index: how strongly do the shares of the groups differ between old and new?", r"\sum_i (q_i - p_i) \ln \tfrac{q_i}{p_i}"),
    ("KS distance", "The largest gap between two cumulative distributions."),
    ("CUSUM", "Adds up what's missing to the target, minus an allowance, and never falls below 0. Finds small, lasting declines."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, """
**Build the alarm system for the delivery service.** On day 30, a bridge will be closed, and nobody will tell the model.

1. `quality`, `psi` and `ks`: are today's data whole, and do they look like the old ones?
2. `correct_prior` and `cusum`: correct without training, and wait patiently until it's certain.
3. `operate`: 60 days of real operation, with alarms and retraining.

Then read the output. On which day does the first alarm come? And why are there more alarms on the days right after it, although the model has just been retrained? (Look at which days are in the training window at the first alarm.) Try the limits 0.05 and 0.4: what do you gain, and what do you pay for it?""", STARTER, [
    ("Whole and familiar?", "Data checks and distances.", M1), ("Correct and wait", "Odds and CUSUM.", M2), ("60 days in operation", "Alarm, window, retraining.", M3)]))
