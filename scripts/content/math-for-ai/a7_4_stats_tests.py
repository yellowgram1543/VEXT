"""
Generates A7.4 "Statistical Tests: Is the Difference Real?" (in our own words).

Run from the repo root (needs scipy for the experiments):
    python3 scripts/content/math-for-ai/a7_4_stats_tests.py
Check with scripts/content/verify_chapter.py.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from chapter_kit import *  # noqa: E402,F403

import numpy as np
from scipy import stats

MODULE, SLUG = "math-for-ai", "04-statistical-tests"

# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
_t = stats.ttest_1samp([12, 15, 11, 14, 13], 10)
assert near(_t.statistic, 4.24) and near(_t.pvalue, 0.013, 0.001) and near(stats.t.ppf(0.975, 4), 2.78) and near(stats.t.ppf(0.975, 29), 2.05)
A, B = [82, 75, 90, 68, 77], [84, 78, 91, 72, 79]
assert near(np.mean(A), 78.4) and near(np.mean(B), 80.8) and near(np.var(A, ddof=1), 67.3) and near(np.var(B, ddof=1), 50.7)
assert near(-stats.ttest_ind(A, B, equal_var=False).statistic, 0.49) and near(-stats.ttest_rel(A, B).statistic, 4.71) and near(stats.ttest_rel(A, B).pvalue, 0.009, 0.0006) and near(stats.ttest_ind(A, B, equal_var=False).pvalue, 0.63)
_c = stats.chi2_contingency([[30, 20], [20, 30]], correction=False)
assert near(_c[0], 4) and near(_c[1], 0.046, 0.001) and near(stats.chi2.ppf(0.95, 1), 3.84) and near(stats.chi2.ppf(0.95, 2), 5.99)
_f = stats.f_oneway([4, 5, 6], [6, 7, 8], [8, 9, 10])
assert near(_f.statistic, 12) and near(_f.pvalue, 0.008, 0.001) and near(stats.f.ppf(0.95, 2, 6), 5.14)
assert stats.mannwhitneyu([6, 9, 12], [3, 5, 8]).statistic == 8
assert near(stats.nct.sf(stats.t.ppf(0.975, 5), 5, 1.118 * 6 ** 0.5), 0.6, 0.01) and near(stats.nct.sf(stats.t.ppf(0.975, 11), 11, 1.118 * 12 ** 0.5), 0.94)
assert near(stats.chi2.sf(20 ** 2 / 80, 1), 0.025, 0.001) and near(1 - 0.95 ** 20, 0.64) and near(2 * (1.96 + 0.8416) ** 2, 15.7, 0.05)
_gof = stats.chisquare([25, 15, 20])
assert near(_gof.statistic, 2.5) and near(_gof.pvalue, 0.287, 0.001)

# ---------------------------------------------------------------------------
# Real experiments
# ---------------------------------------------------------------------------
T, r = 4000, np.random.default_rng(0)
share = lambda p, a=0.05: f"{100 * np.mean(np.asarray(p) < a):.0f}%"
x = r.normal(size=(20000, 5))
_z = np.abs(x.mean(1) / (x.std(1, ddof=1) / math.sqrt(5)))
SMALL = [f"{100 * np.mean(_z > 1.96):.0f}%", f"{100 * np.mean(_z > stats.t.ppf(0.975, 4)):.0f}%"]

base = r.normal(80, 8, (T, 12))
a, b = base + r.normal(size=(T, 12)), base + 1.2 + r.normal(size=(T, 12))
PAIR = [share(stats.ttest_ind(a, b, axis=1).pvalue), share(stats.ttest_rel(a, b, axis=1).pvalue)]

POWER = [[f"{d}"] + [share(stats.ttest_ind(r.normal(0, 1, (T, n)), r.normal(d, 1, (T, n)), axis=1).pvalue) for n in (20, 64, 100, 400)] for d in (0.2, 0.5, 0.8)]
RANK = []
for name, draw in (("bell curve", lambda s: r.normal(size=(1500, 30)) + s), ("wild outliers", lambda s: r.standard_t(2, (1500, 30)) + 1.6 * s)):
    a, b = draw(0), draw(0.6)
    RANK.append([name, share(stats.ttest_ind(a, b, axis=1).pvalue), share(stats.mannwhitneyu(a, b, axis=1).pvalue)])
P = stats.ttest_1samp(r.normal(size=(T, 20, 30)), 0, axis=2).pvalue
MANY = [f"{100 * np.mean((P < 0.05).any(1)):.0f}%", f"{100 * np.mean((P < 0.0025).any(1)):.0f}%"]
Z = r.normal(size=(T, 1000)).cumsum(1) / np.sqrt(np.arange(1, 1001))
PEEK = [f"{100 * np.mean(np.abs(Z[:, -1]) > 1.96):.0f}%", f"{100 * np.mean((np.abs(Z[:, 49::50]) > 1.96).any(1)):.0f}%"]
HIST = [int(v) for v in np.histogram(P[:, 0], bins=20, range=(0, 1))[0]]
print("p-values without an effect", HIST)
print("n=5 with 1.96 / with t", SMALL, "\nunpaired / paired", PAIR, "\npower", POWER, "\nranks", RANK, "\n20 tests: one false / bonferroni", MANY, "\nlook once / every 50", PEEK)
assert PAIR[0] in ("0%", "1%") and int(PAIR[1][:-1]) > 70

TRACE = """differences = [2, 3, 1, 4, 2]
n = len(differences)
mean = sum(differences) / n
variance = round(sum((d - mean) ** 2 for d in differences) / (n - 1), 2)
error = round((variance / n) ** 0.5, 2)
t = round(mean / error, 2)"""

CODE_T = """import numpy as np
rng = np.random.default_rng(0)

def t_value(d):                                               # mean divided by its own standard error
    return d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))

# two models, tested on the same 12 data sets. Some sets are easy, and others are hard.
hard = rng.normal(80, 8, 12)
a = hard + rng.normal(0, 1, 12)
b = hard + 1.5 + rng.normal(0, 1, 12)                         # model B is really 1.5 points better
print('accuracy of A:', a.round(0))
print('accuracy of B:', b.round(0))
unpaired = (b.mean() - a.mean()) / np.sqrt(a.var(ddof=1) / 12 + b.var(ddof=1) / 12)
print(f'as two separate groups: t = {unpaired:.2f}    pair by pair: t = {t_value(b - a):.2f}    (the limit is about 2.1)')

# how often is a coincidence called significant if we use 1.96 with only 5 values?
t = np.array([t_value(rng.normal(size=5)) for _ in range(20000)])
print(f'n = 5, no effect at all: |t| > 1.96 in {np.mean(np.abs(t) > 1.96):.1%} of the cases, |t| > 2.78 in {np.mean(np.abs(t) > 2.78):.1%}')"""

CODE_CHI = """import numpy as np
rng = np.random.default_rng(0)

def chi2(table):
    table = np.asarray(table, float)
    expected = np.outer(table.sum(1), table.sum(0)) / table.sum()     # what we would expect without any relationship
    return ((table - expected) ** 2 / expected).sum(), expected

table = np.array([[30, 20], [20, 30]])                        # rows: rain / dry, columns: with samosa / without
value, expected = chi2(table)
print('expected:', expected.tolist(), '  chi-squared:', value)

# no formula needed: shuffle the samosas, and see how often chance does the same
rain = np.repeat([0, 0, 1, 1], [30, 20, 20, 30])
samosa = np.repeat([0, 1, 0, 1], [30, 20, 20, 30])
by_chance = []
for _ in range(4000):
    s = rng.permutation(samosa)
    by_chance.append(chi2([[np.sum((rain == i) & (s == j)) for j in (0, 1)] for i in (0, 1)])[0])
print(f'shuffled worlds with at least {value:.0f}: {np.mean(np.array(by_chance) >= value - 1e-9):.1%}   (the table of the formula says 4.6%)')
print('With small counts, the formula is only an approximation: when in doubt, trust the shuffling.')"""

CODE_LIB = """import numpy as np
from scipy import stats
rng = np.random.default_rng(3)

wait_a, wait_b = rng.gamma(4, 3, 40), rng.gamma(4, 2.4, 40)            # waiting times at two stalls
print('Welch t-test:     p =', stats.ttest_ind(wait_a, wait_b, equal_var=False).pvalue.round(3))
print('Mann-Whitney:     p =', stats.mannwhitneyu(wait_a, wait_b).pvalue.round(3))
print('chi-squared:      p =', stats.chi2_contingency([[30, 20], [20, 30]], correction=False).pvalue.round(3))
print('ANOVA (3 groups): p =', stats.f_oneway([4, 5, 6], [6, 7, 8], [8, 9, 10]).pvalue.round(3))

# the size of the effect belongs to every p-value
d = (wait_a.mean() - wait_b.mean()) / np.sqrt((wait_a.var(ddof=1) + wait_b.var(ddof=1)) / 2)
low, high = stats.ttest_ind(wait_a, wait_b, equal_var=False).confidence_interval()
print(f'effect: {wait_a.mean() - wait_b.mean():.1f} minutes (95% range {low:.1f} to {high:.1f}), d = {d:.2f}')

# 200 columns, of which only 20 really have an effect
effect = np.r_[np.full(20, 0.9), np.zeros(180)]
p = stats.ttest_1samp(rng.normal(size=(200, 30)) + effect[:, None], 0, axis=1).pvalue
for name, found in (('p < 0.05', p < 0.05), ('Bonferroni', p < 0.05 / 200), ('Benjamini-Hochberg', stats.false_discovery_control(p) < 0.05)):
    print(f'{name:<20} found {found.sum():>3}, of which {found[20:].sum():>2} are coincidences, and {20 - found[:20].sum():>2} real ones were missed')"""

UNDERSTAND = [
    story("The Better Spice Mix", r"""The helper has invented a new spice mix. "Everybody loves it!" he says. "Yesterday I let five people try the new one, and five others the old one. The new one got 8.1 points on average, and the old one 7.4."

"Who were the five?" asks Meena.

"The new one, that was the family from next door. The old one ... Mr Sharma, and the four from the bank."

"Mr Sharma gives *everything* a 5," says Meena. "Even my wedding dal. And the family next door gives you a 9 because you once repaired their bicycle."

"So what should I do?"

"Let the *same* people try both. Mr Sharma will give the old one a 5, and the new one perhaps a 6. It isn't his 5 that interests me, but whether he gives *more* for the second one."

The niece writes something down. "Auntie, that's called a paired test. Half of all the people who compare AI models get it wrong." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
In A5.10, you learned what a p-value is, and how to find one by shuffling. Now you get the toolbox: which test for which question? And above all, how do you compare two *models* honestly? Five parts:

1. **The t-test:** is a mean really different, even with few values?
2. **Pairs:** the most valuable trick in the whole chapter.
3. **Counts, several groups, ranks:** chi-squared, ANOVA, Mann–Whitney.
4. **Power:** how many examples do you need to be able to find something at all?
5. **Many tests,** and how to compare two models.

You need hypothesis tests (A5.10), the standard error (A5.8), and the variance with $n - 1$ (A5.9). A good place for a break is after part 3."""),
    callout("u-t", "definition", "Part 1: Signal divided by noise", r"""
Nearly every test in this chapter is built in the same way:

$$\text{test value} = \frac{\text{what we've observed}}{\text{how much it typically fluctuates by chance}}$$

For a mean, that's the **[[t-value]]**:

$$t = \frac{\bar x - \mu_0}{s / \sqrt n}$$

$\mu_0$ is the value that you're comparing with, $s$ the spread (with $n - 1$), and $\frac{s}{\sqrt n}$ the standard error. $t = 3$ means: the difference is three times as large as the usual fluctuation.

**Why "t" and not simply the normal distribution?** Because you've also only *estimated* the spread. With five values, it's sometimes much too small by accident, and then $t$ becomes huge without any reason. The *t-distribution* takes this into account: it has thicker tails. How thick is said by the **[[degrees of freedom]]**, here $n - 1$."""),
    viz("u-viz-t", "With few values, you need a larger t", "function-plot", {
        "x": {"min": -5, "max": 5, "label": "t"}, "y": {"min": 0, "max": 0.42, "label": "frequency, if there's no effect at all"},
        "params": [{"name": "k", "min": 1, "max": 60, "step": 1, "value": 4, "label": "degrees of freedom (n − 1)"}],
        "functions": [{"expr": "exp(0-x^2/2)/2.5066", "label": "normal distribution", "color": GREY, "dashed": True}, {"expr": "(1-1/(4*k)+1/(32*k^2))/2.5066*(1+x^2/k)^(0-(k+1)/2)", "label": "t-distribution", "color": PURPLE}],
        "instructions": "With 4 degrees of freedom, values above 3 aren't rare, even if there's nothing there. The limit for 5% lies at 2.78 here, and not at 1.96. From about 30 on, you can hardly see a difference any more."}),
    worked("u-we-t", "Five waiting times", [
        ("The question", r"Meena promises 10 minutes of waiting time. Measured: $12, 15, 11, 14, 13$. Is it really longer?"),
        ("The mean", r"$13$. So 3 minutes more."),
        ("The spread", r"Deviations: $-1, 2, -2, 1, 0$. Squares together: $10$. Divided by $n - 1 = 4$: $2.5$. $s = 1.58$."),
        ("The standard error", r"$\frac{1.58}{\sqrt 5} = 0.71$."),
        ("The t-value", r"$\frac{3}{0.71} = 4.24$. The limit for 4 degrees of freedom is $2.78$. Clearly above it ($p = 0.013$): it does take longer.")],
        "With 1.96 as the limit, five values would report a coincidence as 'significant' in 12% of the cases instead of 5%. That's exactly what the t-distribution protects you from."),
    callout("u-welch", "note", "Two groups: Welch's test", r"""
Do the customers of stall A wait longer than those of stall B? Again signal divided by noise, only that now *both* means fluctuate:

$$t = \frac{\bar x_B - \bar x_A}{\sqrt{\frac{s_A^2}{n_A} + \frac{s_B^2}{n_B}}}$$

This version is called **Welch's t-test**. (The older *Student* version assumes that both groups have the same spread. There's hardly ever a good reason for that. In SciPy: `equal_var=False`.)

Do the data have to be normally distributed? Not exactly: the *mean* has to be, and the central limit theorem takes care of that (A5.8). From about 30 values per group on, you only have to worry about wild outliers."""),

    compare("u-table-sets", "Accuracy of two models on the same five data sets", ["Model", "Set 1", "Set 2", "Set 3", "Set 4", "Set 5"], [["A"] + [str(v) for v in A], ["B"] + [str(v) for v in B]]),
    callout("u-paired", "definition", "Part 2: Pairs", r"""
Look at the table: two models were tested on the same 5 data sets. B is better *every single time*. But by only about 2 points, while the data sets differ by more than 20 points from each other. If you treat them as two independent groups, this small difference drowns in the large noise.

The **[[paired test]]** looks only at the *differences*: $2, 3, 1, 4, 2$. The difficulty of the data sets has disappeared, because it's contained in both numbers! What's left is an ordinary t-test for one mean, against 0."""),
    worked("u-we-paired", "The same numbers, two answers", [
        ("As two groups", r"Means $78.4$ and $80.8$, variances $67.3$ and $50.7$. $t = \frac{2.4}{\sqrt{67.3/5 + 50.7/5}} = \frac{2.4}{4.86} = 0.49$. Nothing ($p = 0.63$)."),
        ("Pair by pair", r"Differences $2, 3, 1, 4, 2$. Mean $2.4$."),
        ("Their spread", r"Squares of the deviations: $0.16 + 0.36 + 1.96 + 2.56 + 0.16 = 5.2$. Divided by 4: $1.3$. Standard error: $\sqrt{1.3 / 5} = 0.51$."),
        ("The t-value", r"$\frac{2.4}{0.51} = 4.71$. The limit is $2.78$: clearly significant ($p = 0.009$)."),
        ("In an experiment", rf"Two models, 12 data sets, a real lead of 1.2 points, 4,000 repetitions. Found as groups: {PAIR[0]}. As pairs: {PAIR[1]}.")],
        "The same data, the same difference. One test is blind, and the other one sees it. Always ask: does every value have a natural partner?"),
    predict("u-prediction-pair", "For which question is a paired test right?", ["Do men or women drink more chai?", "Do customers of stall A wait longer than those of stall B?", "Is the class of 2025 taller than the class of 2015?", "Do the same 20 customers rate the new mix better than the old one?"], 3,
        "Each customer gives two ratings: a natural pair. In the other cases, different people are in the two groups, and nobody has a partner."),

    callout("u-chi", "definition", "Part 3: When you count instead of measuring", r"""
Do people buy more samosas when it rains? Here, there are no means, but *counts* in a table. The **[[chi-squared test]]** compares them with what we'd expect if there were *no* relationship:

$$\chi^2 = \sum \frac{(\text{observed} - \text{expected})^2}{\text{expected}}, \qquad \text{expected} = \frac{\text{row sum} \cdot \text{column sum}}{\text{total}}$$

The degrees of freedom: $(\text{rows} - 1)(\text{columns} - 1)$. The limits for 5%: $3.84$ (1 degree), $5.99$ (2), $7.81$ (3).

**A condition:** each *expected* number should be at least about 5. Otherwise, use Fisher's exact test, or shuffle."""),
    worked("u-we-chi", "Rain and samosas", [
        ("Observed", r"100 customers. On rainy days: 30 with a samosa, 20 without. On dry days: 20 with, 30 without."),
        ("The sums", r"Each row has 50, and each column has 50."),
        ("Expected", r"$\frac{50 \cdot 50}{100} = 25$ in each cell."),
        ("Chi-squared", r"Four times $\frac{(\pm 5)^2}{25} = 1$. Sum: $4$."),
        ("The verdict", r"One degree of freedom, limit $3.84$. Just above it: $p = 0.046$. A weak indication, not a proof. (If you shuffle, you get about 7%: with counts this small, the formula is only an approximation.)")],
        "The same test also checks a single row against a claim: does a die really show all the numbers equally often? Do the visitors of an A/B test really split 50:50?"),
    callout("u-anova", "definition", "More than two groups: ANOVA", r"""
Three spice mixes. You could compare them in pairs: A–B, A–C, B–C. But with every additional test, the risk of a false alarm rises. **[[ANOVA]]** (*analysis of variance*) first asks a single question: *is there any difference at all?*

$$F = \frac{\text{spread BETWEEN the group means}}{\text{spread WITHIN the groups}}$$

Again: signal divided by noise. If $F$ is large, at least one group is different. *Which one* is something you only find out afterwards, by comparing in pairs (with a correction, see part 5)."""),
    worked("u-we-anova", "Three mixes, three ratings each", [
        ("The data", r"A: $4, 5, 6$. B: $6, 7, 8$. C: $8, 9, 10$. The means: $5, 7, 9$. All together: $7$."),
        ("Between", r"Each group has 3 values: $3 \cdot (5 - 7)^2 + 3 \cdot 0 + 3 \cdot (9 - 7)^2 = 24$. Divided by (groups − 1) $= 2$: $12$."),
        ("Within", r"In each group: $1 + 0 + 1 = 2$. Together $6$. Divided by $9 - 3 = 6$: $1$."),
        ("F", r"$\frac{12}{1} = 12$. The limit for $(2, 6)$ degrees of freedom is $5.14$. Clearly significant."),
        ("With two groups", r"$F = t^2$. ANOVA is the t-test for several groups.")],
        "If the ratings within a group fluctuated by ten times as much, the same means would mean nothing at all."),
    callout("u-rank", "definition", "When outliers rage: compare ranks", r"""
A single value of 10,000 among numbers around 10 destroys every mean, and with it the t-test. The remedy: forget the values, and only look at the *order*. The **[[Mann–Whitney test]]** asks: *if I draw one value from A and one from B, how often is B larger?*

- Without any difference: 50%.
- A: $3, 5, 8$. B: $6, 9, 12$. Of the 9 pairs, B is larger in 8: 89%.

For pairs, the relative is called the *Wilcoxon signed-rank test*."""),
    compare("u-table-rank", "How often is a real difference found? (30 values per group)", ["Data", "t-test", "Mann–Whitney"], RANK),
    worked("u-we-rank", "What does this cost?", [
        ("With a clean bell curve", rf"{RANK[0][1]} against {RANK[0][2]}. The rank test hardly loses anything."),
        ("With wild outliers", rf"{RANK[1][1]} against {RANK[1][2]}. Now the t-test misses more than half of the real differences, and the rank test finds most of them."),
        ("Why not always, then?", r"It answers a slightly different question: not *how much larger is the mean?*, but *how often is one larger?*"),
        ("An example", r"With costs, the mean counts! 99 cheap cases and one for a million: the ranks say *all the same*, but the accountant disagrees."),
        ("The rule", r"First the question, then the test. And for the mean of wild data: the bootstrap (A5.9).")],
        "Never throw away outliers just because they disturb the test. First find out whether they're real."),
    quick("u-qc-u", r"A: $2, 6$. B: $4, 7, 9$. In how many of the 6 pairs is B larger?", "5", r"4 beats 2, but not 6: one. 7 beats both, and 9 beats both: together $1 + 2 + 2 = 5$."),

    callout("u-power", "definition", "Part 4: How many examples do I need?", r"""
A test can be wrong in two ways:

- **False alarm:** it reports a difference that isn't there. We limit that to 5%.
- **Overlooked:** there's a difference, but the test doesn't see it.

**[[Power]]** is the probability of finding a difference that really exists. You want at least 80%. It depends on three things: the number of examples, the limit, and the size of the effect. The latter is measured in units of the spread:

$$d = \frac{\text{difference of the means}}{\text{spread}}$$

(*Cohen's d*: 0.2 is small, 0.5 medium, 0.8 large.)

**The most useful rule of thumb in statistics:** for 80% power, you need about

$$n \approx \frac{16}{d^2} \text{ per group.}$$

*Half* the effect needs *four times* as many examples."""),
    compare("u-table-power", "Share of the experiments that find the real difference", ["Effect d", "20 per group", "64", "100", "400"], POWER),
    worked("u-we-power", "Before you start", [
        ("The plan", r"The new checkout page should bring in 5 rupees more per customer. The orders have a spread of 50 rupees."),
        ("The effect", r"$d = \frac{5}{50} = 0.1$. Tiny."),
        ("The number", r"$\frac{16}{0.01} = 1{,}600$ per group, so 3,200 customers."),
        ("The reality", r"The stall has 100 customers per day: 32 days. Worth it?"),
        ("If you stop after 5 days", r"250 per group: a power of about 20%. In four of five cases, you'd find *nothing*, and wrongly conclude: \"it's of no use\".")],
        "'Not significant' never means 'there's no difference'. With low power, it only means: we didn't look closely enough."),
    viz("u-viz-power", "The price of small effects", "function-plot", {
        "x": {"min": 5, "max": 800, "label": "examples per group"}, "y": {"min": 0, "max": 1.02, "label": "power"},
        "params": [{"name": "d", "min": 0.1, "max": 1, "step": 0.05, "value": 0.3, "label": "effect d"}],
        "functions": [{"expr": "1/(1+exp(0-1.7*(d*sqrt(x/2)-1.96)))", "label": "probability of finding it", "color": PURPLE}, {"expr": "0.8+0*x", "label": "80%", "color": GREY, "dashed": True}],
        "points": [{"x": "16/d^2", "y": "0.8", "label": "16 / d²", "color": ORANGE}],
        "instructions": "Pull the effect from 0.3 to 0.15: the point shoots out of the picture to the right. An experiment with too few examples isn't simply 'a bit less accurate'. It's usually wasted. (The curve is an approximation.)"}),

    callout("u-many", "warning", "Part 5: Whoever tests a lot finds a lot", rf"""
You test 20 ideas that are all useless, each at the 5% level. The probability that *at least one* looks significant: $1 - 0.95^{{20}} \approx 64\%$. (In our simulation: {MANY[0]}.)

**Bonferroni:** divide the limit by the number of tests: $\frac{{0.05}}{{20}} = 0.0025$. Now a false alarm occurs in only {MANY[1]} of the cases. Safe, but strict: many real effects are missed.

**[[Benjamini–Hochberg]]:** allow a small *share* of false discoveries (for example 5% of everything that's reported). Sort the $m$ p-values. Look for the *last* one with $p_{{(i)}} \le \frac{{i}}{{m}} \cdot 0.05$. Accept it, and all the smaller ones.

**And the most frequent form of testing many times:** looking *again and again* while the experiment is running, and stopping as soon as $p < 0.05$. If you look 20 times, a useless idea wins in {PEEK[1]} of the cases instead of {PEEK[0]}."""),
    viz("u-viz-flat", "4,000 tests in which there's nothing at all: how often does each p-value come up?", "distribution", {"labels": [f"{5 * i}" for i in range(20)], "values": HIST, "xAxisLabel": "p-value in % (each bar: 5 points wide)", "yAxisLabel": "number of tests"}),
    callout("u-flat", "note", "All p-values are equally frequent", r"""
Look at the picture: if there's no effect, *every* p-value is equally probable. 0.03 comes up as often as 0.53. So the first bar (below 5%) contains exactly one test in twenty: the false alarms.

This is also a wonderful check for a large list of real tests: draw their p-values. A flat floor means: nothing to be found here. A flat floor with a *tower on the left* means: among them, there are real effects. The Benjamini–Hochberg method compares exactly these two: how high is the tower above the floor?"""),
    worked("u-we-bh", "Five p-values", [
        ("Sorted", r"$0.001, \; 0.012, \; 0.02, \; 0.04, \; 0.3$."),
        ("Bonferroni", r"$\frac{0.05}{5} = 0.01$. Only the first one remains."),
        ("The staircase", r"$\frac15 \cdot 0.05 = 0.01$, then $0.02, \; 0.03, \; 0.04, \; 0.05$."),
        ("Compare", r"$0.001 \le 0.01$ ✓, $0.012 \le 0.02$ ✓, $0.02 \le 0.03$ ✓, $0.04 \le 0.04$ ✓, $0.3 \le 0.05$ ✗."),
        ("The last hit is number 4", r"So four discoveries. Of these, about 5% may be false on average.")],
        "Bonferroni for decisions in which a single false alarm is expensive. Benjamini-Hochberg for searching, when you'll check the finds again anyway."),
    callout("u-models", "key-idea", "Is model B really better than model A?", r"""
Both were tested on the *same* 1,000 examples. A gets 85% right, and B 87%. The examples are pairs! And only those where the two *disagree* say anything:

- both right, or both wrong: 920 examples. No information.
- only A right: 30. Only B right: 50.

Without a real difference, the 80 would be divided like coin tosses. The **[[McNemar test]]**:

$$\chi^2 = \frac{(50 - 30)^2}{50 + 30} = 5 > 3.84$$

$p = 0.025$: B is probably really better.

**And with neural networks,** there's a second source of chance: the seed. Train each model with several seeds (at least 5), and compare the *distributions*. One lucky seed isn't progress."""),
    counter("u-counter", "Significant means important",
        "The p-value is 0.0001, so the improvement is huge.",
        "The p-value only says how surely there is ANY difference. With 10 million users, a button that brings in 0.01% more is highly significant, and completely unimportant. And with 8 patients, a treatment that saves lives may give p = 0.2. So always give three things: the size of the effect, its confidence interval, and only then the p-value. '2.0 points better, 95% range from 0.3 to 3.7' says everything that a decision needs."),
    fill("u-fill", "Your turn: from differences to a verdict", [
        r"Four customers rate both mixes. The differences (new minus old): $1, 3, 2, 2$.",
        (r"The mean is $\;?$", "2"),
        (r"The sum of the squared deviations is $\;?$", "2"),
        r"The variance is therefore $\frac23$, and the standard error $\sqrt{\frac{2/3}{4}} \approx 0.41$.",
        (r"The t-value is about $\;?$ (one decimal)", "4.9"),
        (r"How many degrees of freedom? $\;?$", "3"),
        (r"To find an effect of $d = 0.4$ with 80% power, you need about $\frac{16}{0.16} = \;?$ per group", "100")],
        r"$\frac{2}{0.408} = 4.9$, and the limit for 3 degrees of freedom is $3.18$: significant."),
    compare("u-table", "Which test?", ["Question", "Test", "In SciPy"], [
        ["One mean against a fixed value", "t-test, one sample", "ttest_1samp"], ["The same people or data sets, twice", "paired t-test (or Wilcoxon)", "ttest_rel, wilcoxon"], ["Two separate groups", "Welch (or Mann–Whitney)", "ttest_ind(equal_var=False), mannwhitneyu"],
        ["Three or more groups", "ANOVA (or Kruskal–Wallis)", "f_oneway, kruskal"], ["Counts in a table", "chi-squared (few: Fisher)", "chi2_contingency, fisher_exact"], ["Two classifiers, the same examples", "McNemar", "binomtest on the disagreements"], ["Anything else", "shuffle it (A5.10)", "permutation_test"]]),
    pitfall("u-pitfall-folds", "I compare two models with a t-test over the 10 folds of the cross-validation. That's a clean paired test.",
        "Paired is right, but the 10 values aren't independent: any two training sets share 8 of 9 parts. So the spread is underestimated, and the test raises false alarms two to three times too often. Better: a corrected version (Nadeau and Bengio: replace $\\frac1n$ with $\\frac1n + \\frac{n_{\\text{test}}}{n_{\\text{train}}}$), or several really different data sets, or McNemar on one large test set."),
    pitfall("u-pitfall-order", "I look at the data, notice that group C is conspicuous, and then test exactly that with p = 0.03.",
        "The test assumes that you chose the question *before* you saw the data. If you pick out the most conspicuous of 30 groups, you've secretly carried out 30 tests. Something always stands out. The honest way: use the first half of the data for searching, and the second half for testing. Or write down beforehand what you'll test. That's what serious medical studies have to do."),
    deeper("u-deeper", "One formula for all of them, Bayes, and always-valid p-values", r"""
**All the same.** The t-test, ANOVA and regression are one and the same calculation. Write the group as a 0/1 column, and fit $y = \beta_0 + \beta_1 g$: $\beta_1$ is the difference of the means, and its t-value is exactly the t-test (with equal spreads). The paired test is the same thing with an additional column for each person. Even Mann–Whitney is, to a good approximation, a t-test on the *ranks*. Whoever has understood regression doesn't have to learn any new tests, but only how to describe the question as a model.

**AUC is a Mann–Whitney.** The share of pairs in which the positive example gets the higher score is exactly the area under the ROC curve (B1.6): $\text{AUC} = \frac{U}{n_+ n_-}$. So the test for "is the AUC better than 0.5?" is this one.

**Why $\frac{16}{d^2}$?** The difference of two means has the standard error $\sigma\sqrt{2/n}$. In order to exceed the limit $1.96$ with 80% probability, the true difference must lie $1.96 + 0.84$ standard errors away from 0: $d\sqrt{n/2} = 2.8$, so $n = \frac{2 \cdot 2.8^2}{d^2} = \frac{15.7}{d^2}$.

**The winner's curse.** With a power of 20%, only those experiments become significant in which chance *helped*. So the published effects are systematically too large, often by a factor of two or more. That's one of the reasons why so many studies in psychology couldn't be repeated.

**Looking at any time, but correctly.** *Sequential* tests pay for each look with a stricter limit. The elegant modern version: *e-values*. Bet against the null hypothesis with a fair bet. Your wealth $E_t$ then satisfies $P(\exists t: E_t \ge 20) \le 0.05$ (Ville's inequality), no matter how often you look. Large A/B platforms use exactly this today ("always valid p-values").

**And Bayes?** Instead of "how strange would these data be without an effect?", it answers "how probable is it that B is better?". For two conversion rates with Beta distributions, it takes three lines with Monte Carlo (A7.3): draw from both posteriors, and count how often B is larger. Many teams find this answer easier to understand. The price: you have to state your prior knowledge."""),
    case_study(r"""**Student was a brewer.** William Gosset worked for Guinness in Dublin, and had to decide with 4 or 5 samples of barley whether a new variety was better. The tables of his time only applied to large numbers. So in 1908, he developed the t-distribution. Guinness didn't allow its employees to publish under their own names, and so he signed as *Student*.

**Leaderboards.** In 2019, researchers built new test sets for ImageNet and CIFAR-10, following exactly the old recipe. All the models lost several points. But the *order* remained almost the same. The absolute numbers had been too optimistic, but the comparisons in pairs held.

**Seeds.** In 2018, a much-cited study on reinforcement learning showed: the same algorithm, with the same settings, but two groups of 5 different seeds, and the two mean curves looked like two different algorithms. Since then, good conferences have asked for several seeds and error bars.

**In the interview,** this question comes up nearly always: "Your new model is 0.5 points better. Do you put it into production?" Whoever answers "how large is the test set, on how many examples do they disagree, and is half a point worth anything to the business at all?" has shown all the five parts of this chapter."""),
    summary(["A test value is signal divided by noise.",
             "With few values, the t-distribution is needed: its limit is larger than 1.96.",
             "If every value has a partner, test the differences. That can turn blindness into certainty.",
             "Counts: chi-squared. Several groups: ANOVA. Wild outliers: ranks.",
             "Plan the number of examples beforehand: about 16 / d² per group.",
             "Not significant doesn't mean that there's no difference.",
             "Many tests, or looking many times, produce false alarms. Bonferroni is strict, and Benjamini–Hochberg limits the share.",
             "Two classifiers: only the examples on which they disagree count. And with networks, several seeds."],
            [r"t = \frac{\bar x - \mu_0}{s / \sqrt n}", r"\chi^2 = \sum \tfrac{(O - E)^2}{E}", r"n \approx \tfrac{16}{d^2}"]),
]

REINFORCE = ([
    trace_block("r-trace", "The paired t-test, line by line", TRACE, ["B minus A for five data sets.", "Five pairs.", "On average, B is 2.4 points better.", "The variance of the differences, with n − 1.", "The standard error of their mean.", "Signal divided by noise. The limit for 4 degrees of freedom is 2.78."], [(2, "mean"), (4, "error"), (5, "t")]),
    runnable("r-code-t", "Groups, pairs, and too few values", CODE_T),
    runnable("r-code-chi", "Chi-squared, and the same by shuffling", CODE_CHI),
    runnable("r-code-lib", "The way you'd do it at work: SciPy", CODE_LIB, ("numpy", "scipy")),
    spot("Find the flaw", [r"Model A and model B were tested on the same 2,000 pictures. A is right on 1,700, and B on 1,740.", r"Only A is right on 60 pictures, and only B on 100.",
        r"Because 1,640 pictures are the same for both, we use Welch's t-test with two independent groups of 2,000 values each.", r"The alternative would be to look only at the 160 pictures on which they disagree."], 2,
        r"The groups aren't independent: it's the same pictures. The right test is McNemar: $\frac{(100 - 60)^2}{160} = 10$, far above $3.84$. The test for independent groups gives $z \approx 1.8$, and would have missed it. (Both right: $1700 - 60 = 1640$, by the way.)"),
    matching("Which test fits?", [("Weight of 15 people before and after a diet", "Paired t-test"), ("Do rainy and dry days differ in the number of samosa buyers?", "Chi-squared"), ("Income in two cities, with a few billionaires", "Mann–Whitney"), ("Four teaching methods, 30 pupils each", "ANOVA"), ("Two spam filters on the same 5,000 e-mails", "McNemar")],
        "Three questions help: measured or counted? How many groups? Do the values have partners?"),
    cards([("What's a t-value?", "The observed difference divided by its standard error."), ("Why the t-distribution and not the normal one?", "Because the spread was only estimated. With few values, this makes extreme t-values more frequent."), ("When do you use a paired test?", "When the same people, data sets or examples were measured twice."), ("Degrees of freedom of a table with 3 rows and 4 columns?", "2 times 3, so 6."),
           ("What's power?", "The probability of finding a difference that really exists."), ("Rule of thumb for the sample size?", "16 divided by d squared, per group."), ("20 tests at the 5% level, all without an effect?", "In 64% of the cases, at least one false alarm."), ("What does McNemar look at?", "Only at the examples on which exactly one of the two models is right.")]),
    explain("In 3–5 sentences, explain to a friend why you should let the same people try both spice mixes.", "People differ greatly from each other: some always give high marks, and others always give low ones. If different people try the two mixes, you don't know whether a difference comes from the mix or from the people. If the same people try both, each of them is their own comparison. You only look at the differences, and the habit of giving high or low marks cancels out. So you need far fewer people to notice a small difference.",
            ["People fluctuate greatly from one to another", "With different people, two things are mixed", "Look at the difference for each person", "Fewer people are enough"]),
], practices([
    ("calculator", r"Six customers rate the old and the new mix. Old: $6, 7, 5, 8, 6, 4$. New: $7, 7, 7, 9, 8, 4$. Calculate the paired t-value (limit for 5 degrees of freedom: $2.57$). Then calculate Welch's t-value as if they were different people. What would you have to change in order to be surer?",
     r"""**Differences:** $1, 0, 2, 1, 2, 0$. Mean: $1$.

**Spread:** deviations $0, -1, 1, 0, 1, -1$. Squares: $4$. Divided by 5: $0.8$. Standard error: $\sqrt{0.8 / 6} = 0.365$.

**t:** $\frac{1}{0.365} = 2.74 > 2.57$. Just significant ($p \approx 0.04$).

**Welch:** old: mean $6$, squares $0 + 1 + 1 + 4 + 0 + 4 = 10$, variance $2$. New: mean $7$, squares $0 + 0 + 0 + 4 + 1 + 9 = 14$, variance $2.8$.

$t = \frac{1}{\sqrt{2/6 + 2.8/6}} = \frac{1}{0.894} = 1.12$. Nothing.

**To be surer:** more people. The effect in units of the *differences* is $\frac{1}{0.894} = 1.12$, so large. For pairs, the rule of thumb is $n \approx \frac{8}{d^2} \approx 6.4$, but with so few people, it's too optimistic: the real power with 6 people is only about 60%. With 12, it would be 94%.

And don't forget: let half of them try the *new* one first, and the other half the old one. Otherwise, you're perhaps only testing whether the second cup tastes better."""),
    ("calculator", r"An A/B test should divide the visitors 50:50. After a week, there are 10,300 in group A, and 9,700 in group B. (a) Test with chi-squared whether that can be chance (limit $3.84$). (b) Why is this test so important *before* you look at the result? (c) Name three possible reasons.",
     r"""**(a)** Expected: $10{,}000$ each. $\chi^2 = \frac{300^2}{10{,}000} + \frac{300^2}{10{,}000} = 9 + 9 = 18$. Far above $3.84$ ($p \approx 0.00002$). That isn't chance!

**(b)** This is called a *sample ratio mismatch*. If the division doesn't work, the two groups aren't comparable. Then any difference in sales can come from the *missing 600 people*, and not from the new page. Every further evaluation is worthless, no matter how nice the p-value is. Large companies block the results automatically in this case.

**(c)** Possible reasons:

- The new page loads more slowly, and impatient visitors leave before they're counted.
- An error on old phones: these visitors crash in B, and are missing.
- Robots are filtered out in one group, but not in the other.
- The forwarding to B gets lost for some browsers.

In all of these cases, precisely *particular* people are missing: the impatient ones, those with old phones. The rest looks better than it is."""),
    ("help", "A team tests a new recommendation model. After 3 days: p = 0.04, 2% more sales. The boss wants to launch at once. The test was planned for 14 days. What do you say? And what if it had been p = 0.6 after 14 days?",
     r"""**After 3 days:** "The plan was 14 days for a good reason."

- *Looking again and again:* whoever stops at the first p < 0.05 gets a false alarm much more often than in 5% of the cases (25% in our simulation).
- *The winner's curse:* with only a fifth of the data, only an exaggerated effect can become significant. The true one is probably smaller than 2%.
- *The week:* 3 days contain no complete week. Perhaps weekend customers react quite differently.
- *The novelty:* new things are clicked out of curiosity. This wears off after about a week.

If there are really good reasons to look earlier (for example, to notice damage), use a sequential method, and decide on it beforehand. An emergency brake for *bad* results is always allowed, by the way.

**After 14 days, p = 0.6:** this does *not* mean "it's useless". Look at the confidence interval:

- From $-0.3\%$ to $+0.5\%$: we can be fairly sure that there's no large effect. A clear answer: don't launch (or only if it's cheaper).
- From $-4\%$ to $+6\%$: we know practically nothing. The test was too small. Either run it for longer, or admit that an effect of this size can't be measured with this number of customers.

The same p-value, two completely different conclusions. That's why the interval belongs to it."""),
    ("help", "A paper reports: \"Our model reaches 91.4%, and the best one so far 91.1% (test set: 2,000 examples).\" There's no other information. How convinced are you? Calculate as much as you can. Which three additional pieces of information would you ask the authors for?",
     r"""**Calculate:** $0.3\%$ of 2,000 are **6 examples**. That's all it's about.

The standard error of *one* accuracy: $\sqrt{\frac{0.914 \cdot 0.086}{2000}} \approx 0.63$ percentage points. The difference is half of one standard error.

**The most favourable case for the authors:** both models agree nearly everywhere, and disagree only on 6 examples, all in favour of the new one. Then McNemar: $\frac{6^2}{6} = 6$, significant! **The realistic case:** they disagree on about 100 examples, 53 to 47: $\frac{6^2}{100} = 0.36$. Nothing at all.

So without the number of disagreements, you can't tell. But it's very probable that it's noise.

**In addition:** how many variants did the authors try before they reported this one? Out of 20 equally good variants, the best one is easily 1 percentage point above the average by pure luck.

**I'd ask for:**

1. The predictions of both models on the test set (or at least the table: only A right, only B right).
2. The results with at least 5 different seeds for *both* models, with the same effort for tuning.
3. Results on two or three further data sets.

And a last question: is there another advantage, such as fewer parameters or a higher speed? "Just as good, but half as expensive" would be an honest and valuable statement."""),
    ("help", "**An open problem. There's no recipe this time.** You're to set the rules by which your company decides from now on whether a new model may replace the old one. There are 5 teams, 200 experiments per year, and until now, everybody has done it differently. Write a page of rules. How do you deal with small improvements, many attempts, the seeds, and groups of customers? How do you prevent people from working around the rules?",
     r"""There isn't only one right answer. A good proposal contains these thoughts:

**1. Before the experiment (one form, five lines).** What's the *one* main metric? What's the smallest effect that would be worth anything to us in money? How many examples or days follow from it ($\frac{16}{d^2}$)? Which numbers mustn't get worse? When does the test end? Whoever hasn't written this down has only made an exploration, not an experiment.

**2. Offline.** The same, frozen test set for everybody. Comparison in pairs (McNemar or bootstrap over the examples). For trained networks, at least 5 seeds *each*, and the same tuning effort for the old one. A test set is used up: after about 20 uses, or once a year, it's replaced.

**3. The decision looks at the interval, not at the p-value.** Three outcomes: *clearly better* (the whole interval lies above the smallest worthwhile effect): launch. *Clearly not worth it* (the whole interval is below it): stop. *Unclear*: decide consciously whether more data are worth the money.

**4. Many attempts.** 200 experiments with 5% give up to 10 false successes per year. So: a success is confirmed once more after 3 months with a small control group that keeps the old version. That also shows whether the effect lasts. Record the sum of all the promised improvements, and compare it with the real development of the business. If the sum is 40%, and the business has grown by 5%, something is wrong with the method.

**5. Groups.** Look at the results for a short, *fixed* list of groups (new and regular customers, countries, languages). Damage in a group above a limit stops the launch. A *success* only in one group isn't a success, but an idea for the next experiment.

**6. Against working around it.** All experiments are in one register, including the failed ones. Results are shown by the platform only at the planned end (exception: emergency brake). Teams aren't rewarded for the number of successes, but for well-run experiments. A failed one with a clear answer is worth just as much.

**The last rule:** if it's cheaper, simpler or safer, "not worse" is enough. Then you test exactly that (*non-inferiority*): the entire interval must lie above "−0.5%".

Point 6 is the most important one. Every rule in statistics can be got round, if a success brings a bonus and a failure brings trouble."""),
]))

PRACTICE = (maths([
    (r"Mean of the sample $52$, compared with $50$. Spread $6$, $n = 36$. What's the t-value?", "2", 0.001, r"Use the one-sample $t$-statistic: $t = \frac{\bar{x} - \mu_0}{s / \sqrt{n}}$."),
    (r"The differences of three pairs: $1, 2, 3$. What's the t-value? (2 decimals)", "3.46", 0.006, r"Compute the sample mean $\bar{d}$ and sample standard deviation $s_d$ (with $n - 1$ in the denominator) of the differences, then apply $\bar{d} / (s_d / \sqrt{n})$."),
    (r"A paired test with 18 people. How many degrees of freedom?", "17", 0.001, r"A paired $t$-test reduces to a one-sample test on the $n$ differences, so degrees of freedom is $n - 1$."),
    (r"A cell: row sum 40, column sum 30, total 120. What's the expected number?", "10", 0.001, r"Under independence in a contingency table, $E_{ij} = \frac{(\text{row total}) \times (\text{column total})}{\text{grand total}}$."),
    (r"Observed $18, 12$. Expected $15, 15$. What's $\chi^2$?", "1.2", 0.001, r"Sum $\frac{(O_i - E_i)^2}{E_i}$ across all categories."),
    (r"Only A is right 12 times, and only B 28 times. What's the McNemar value?", "6.4", 0.001, r"Use McNemar's statistic on the discordant counts $b$ and $c$: $\chi^2 = \frac{(b - c)^2}{b + c}$."),
    (r"The difference is 3, and the spread 15. How many examples per group do you need for 80% power (rule of thumb)?", "400", 0.5, r"Compute Cohen's standardized effect size $d = \Delta / \sigma$ first, then apply the 80%-power rule of thumb $n \approx 16 / d^2$."),
    (r"10 tests with Bonferroni and an overall level of 5%. What's the limit for each one?", "0.005", 0.00001, r"Bonferroni divides the overall significance level $\alpha$ equally across all $m$ tests."),
    (r"The p-values: $0.004, 0.03, 0.035, 0.2$. How many does Benjamini–Hochberg accept at 5%?", "3", 0.001, r"Sort the $m$ p-values, compare the $k$-th smallest against $(k / m)\alpha$, and find the **largest** $k$ that passes — Benjamini–Hochberg rejects all $1 \dots k$."),
]), coding([
    ("Write `paired_t(a, b)`: the t-value for the differences `b - a`, rounded to 2 decimals.",
     "import math\n\ndef paired_t(a, b):\n    # TODO\n    pass\n\nprint(paired_t([82, 75, 90, 68, 77], [84, 78, 91, 72, 79]))",
     "import math\n\ndef paired_t(a, b):\n    d = [y - x for x, y in zip(a, b)]\n    n = len(d)\n    m = sum(d) / n\n    variance = sum((v - m) ** 2 for v in d) / (n - 1)\n    return round(m / math.sqrt(variance / n), 2)\n\nprint(paired_t([82, 75, 90, 68, 77], [84, 78, 91, 72, 79]))",
     "assert paired_t([1, 2], [2, 4]) is not None, 'nothing is returned yet'\nassert paired_t([82, 75, 90, 68, 77], [84, 78, 91, 72, 79]) == 4.71\nassert paired_t([84, 78, 91, 72, 79], [82, 75, 90, 68, 77]) == -4.71, 'the sign shows the direction'\nassert paired_t([1, 2, 3], [2, 4, 6]) == 3.46\nassert paired_t([0, 0], [1, 3]) == 2, 'divide the variance by n - 1'",
     ["First the differences, then their mean and variance.", "The standard error is `sqrt(variance / n)`."]),
    ("Write `chi_squared(table)` for a table as a list of rows. Return `(value, degrees of freedom)`, with the value rounded to 2 decimals.",
     "def chi_squared(table):\n    # TODO\n    pass\n\nprint(chi_squared([[30, 20], [20, 30]]))",
     "def chi_squared(table):\n    rows = [sum(r) for r in table]\n    columns = [sum(c) for c in zip(*table)]\n    total = sum(rows)\n    value = 0\n    for i, r in enumerate(table):\n        for j, observed in enumerate(r):\n            expected = rows[i] * columns[j] / total\n            value += (observed - expected) ** 2 / expected\n    return round(value, 2), (len(rows) - 1) * (len(columns) - 1)\n\nprint(chi_squared([[30, 20], [20, 30]]))",
     "assert chi_squared([[30, 20], [20, 30]]) is not None, 'nothing is returned yet'\nassert chi_squared([[30, 20], [20, 30]]) == (4.0, 1)\nassert chi_squared([[10, 20, 30], [20, 40, 60]]) == (0.0, 2), 'the same proportions in both rows: no relationship'\nassert chi_squared([[10, 0], [0, 10]]) == (20.0, 1)\nassert chi_squared([[12, 8], [5, 15], [10, 10]]) == (5.25, 2)",
     ["The column sums: `[sum(c) for c in zip(*table)]`.", "Expected = row sum times column sum divided by the total."]),
    ("Write `discoveries(p_values, level=0.05)`: Benjamini–Hochberg. Return the list of the positions (in ascending order) that are accepted.",
     "def discoveries(p_values, level=0.05):\n    # TODO\n    pass\n\nprint(discoveries([0.3, 0.012, 0.001, 0.04, 0.02]))",
     "def discoveries(p_values, level=0.05):\n    order = sorted(range(len(p_values)), key=lambda i: p_values[i])\n    last = 0\n    for rank, i in enumerate(order, 1):\n        if p_values[i] <= level * rank / len(p_values):\n            last = rank\n    return sorted(order[:last])\n\nprint(discoveries([0.3, 0.012, 0.001, 0.04, 0.02]))",
     "assert discoveries([0.3, 0.012, 0.001, 0.04, 0.02]) is not None, 'nothing is returned yet'\nassert discoveries([0.3, 0.012, 0.001, 0.039, 0.02]) == [1, 2, 3, 4]\nassert discoveries([0.004, 0.03, 0.035, 0.2]) == [0, 1, 2], 'the last hit counts, even if one before it failed'\nassert discoveries([0.2, 0.5]) == []\nassert discoveries([0.04]) == [0]\nassert discoveries([0.08, 0.01], 0.2) == [0, 1]",
     ["Sort the positions by their p-value.", "Remember the largest rank for which the condition holds, and only then accept everything up to it."]),
]), concepts([
    ("Two models are tested on the same data sets. Why is a test for independent groups a bad choice?", ["It's forbidden", "It gives p-values that are too small", "The large differences between the data sets cover up the small difference between the models", "It only works for exactly two data sets"], 2, "Pair by pair, the difficulty of each data set cancels out. In our experiment, this raised the hit rate from about 0% to over 70%."),
    ("A test with 15 examples per group gives p = 0.4. What do you conclude?", ["With so few examples, a real difference could easily have been overlooked", "There's no difference", "The probability that there's a difference is 60%", "The test was calculated wrongly"], 0, "With 15 per group, even a medium effect (d = 0.5) is only found in about a quarter of the cases."),
    ("A colleague tries out 40 prompts for a language model, and reports the best one: \"significantly better than the old one, p = 0.02\". What do you say?", ["Congratulations", "p should be below 0.05, so it's fine", "40 are too few", "Among 40 attempts, some lie below 0.05 by chance: test the winner once more with fresh examples"], 3, "On average, 2 of 40 useless prompts are below 0.05. A single confirmation with new data clears it up."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which statements are true? Select all.", [0, 2, 4], "Not significant doesn't mean 'no difference'. And p = 0.0001 doesn't say how large the effect is.", {"options": ["With few values, the limit for t is larger than 1.96", "A non-significant result proves that there's no difference", "Half the effect needs about four times as many examples", "A tiny p-value means a large effect", "McNemar ignores the examples on which both models agree"]}),
    ("numerical", "Numerical", r"Mean $105$ against $100$, spread $10$, $n = 16$. What's the t-value?", "2", r"$\frac{5}{10 / 4} = 2$.", {"tolerance": 0.001}),
    ("true-false", "Theory", "If you look at a running A/B test every day, and stop as soon as p < 0.05, the risk of a false alarm stays at 5%.", 1, "False: it rises with every look, in our simulation to about 25% with 20 looks.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", "Only model A is right on 20 examples, and only model B on 40. What's the McNemar value? (2 decimals)", "6.67", r"$\frac{20^2}{60} = 6.67 > 3.84$.", {"tolerance": 0.006}),
    ("mcq", "Intuition", "Which quantity in the t-test becomes smaller when you measure more examples?", 3, "The spread itself stays about the same. The uncertainty of the *mean* shrinks with the square root of n.", {"options": ["The difference of the means", "The spread of the values", "The limit of 5%", "The standard error"]}),
    ("numerical", "Numerical", "You want to find an effect of d = 0.8 with 80% power. How many examples per group does the rule of thumb give?", "25", r"$\frac{16}{0.64} = 25$.", {"tolerance": 0.5}),
    ("debugging", "Coding", "20 people rated both the old and the new app. What's wrong with this evaluation?", 1, "The same people: `stats.ttest_rel(old, new)`, or a one-sample test on the differences.", {"code": "old, new = ratings['old'], ratings['new']     # person 0 to 19 in both\nresult = stats.ttest_ind(old, new, equal_var=False)\nprint(result.pvalue)",
        "options": ["`equal_var` must be True", "The values are pairs, so it needs a paired test", "20 people are always too few", "p-values must be rounded"]}),
    ("interpretation", "Practical", "\"The new page brings +0.02% sales, p = 0.001, 40 million visitors.\" What does that mean?", 2, "Statistically certain, but tiny. Whether 0.02% is worth the effort is a business question.", {"options": ["A huge success", "Probably chance", "The effect is real, but very small", "The test had too few visitors"]}),
    ("ordering", "Practical", "Order the steps of an honest comparison.", [2, 0, 3, 1], "Question, plan, data, evaluation. The order protects you from yourself.", {"items": ["Calculate how many examples are needed for the smallest worthwhile effect", "Test, and report effect, interval and p-value", "Decide on ONE main metric and the smallest effect that's worth it", "Collect the data as planned, without stopping early"]}),
    ("interview", "Intuition", "An interviewer asks: *\"Model B has 87% accuracy, and model A 86%. Is B better?\"* Write your answer, then tick the points you covered.",
     ["Asks about the size of the test set, and calculates how many examples 1% is, and how large the standard error is", "The same examples: compares in pairs, for example McNemar on the disagreements, or a bootstrap over the examples", "Thinks of further sources of chance (seeds, many variants tried out), and asks whether one point is relevant for the application at all"], "Best of all, calculate an example out loud: with 1,000 examples, 1% is ten pictures.", {}),
])

STARTER = '''import math
import numpy as np


# ---- given: the two tables from the back of every statistics book, as functions ----
def t_tail(t, df):
    """The two-sided p-value for a t-value with df degrees of freedom."""
    angle = np.linspace(0, np.pi / 2, 20001)
    height = np.cos(angle) ** (df - 1)
    return float(height[angle >= np.arctan(abs(t) / math.sqrt(df))].sum() / height.sum())


def chi2_tail(value, df):
    """The p-value for a chi-squared value with df degrees of freedom."""
    u = np.linspace(0, 12 + math.sqrt(df) * 3, 40001)
    height = u ** (df - 1) * np.exp(-u ** 2 / 2)
    return float(height[u >= math.sqrt(value)].sum() / height.sum())


# ---- your work ----
def t_one(x, mu=0.0):
    # TODO: (t, degrees of freedom, p) for the question: is the mean of x different from mu?
    pass


def t_paired(a, b):
    # TODO: (t, df, p) for the differences b - a
    pass


def t_welch(a, b):
    # TODO: (t, df, p) for two separate groups, mean of b minus mean of a. With va = s_a^2 / n_a and vb = s_b^2 / n_b:
    # df = (va + vb)^2 / (va^2 / (n_a - 1) + vb^2 / (n_b - 1))
    pass


def chi2_test(table):
    # TODO: (value, df, p) for a table of counts
    pass


def mcnemar(a_right, b_right):
    # TODO: two arrays with True/False for the same examples. Return (only a right, only b right, p).
    # If they never disagree: p = 1.0
    pass


def better_share(a, b):
    # TODO: the share of all pairs (one value from a, one from b) in which b is larger. A tie counts one half.
    pass


def benjamini_hochberg(p, alpha=0.05):
    # TODO: an array with True/False: which p-values are accepted as discoveries? (In the original order.)
    pass


def sample_size(d, z_alpha=1.96, z_power=0.8416):
    # TODO: 2 * (z_alpha + z_power)^2 / d^2, rounded up
    pass


def power(d, n, rng, rounds=500):
    # TODO: simulate "rounds" experiments: rng.normal(0, 1, n) against rng.normal(d, 1, n).
    # In what share of them does Welch give p < 0.05?
    pass


# ---- the demo ----
rng = np.random.default_rng(5)
A, B = np.array([82.0, 75, 90, 68, 77]), np.array([84.0, 78, 91, 72, 79])
if t_one([1.0, 2.0]) is not None and t_paired(A, B) is not None and t_welch(A, B) is not None:
    print("waiting time against 10 minutes:  t = %.2f, p = %.3f" % (t_one([12, 15, 11, 14, 13], 10)[0], t_one([12, 15, 11, 14, 13], 10)[2]))
    print("model A and B, as groups:         t = %.2f, p = %.3f" % (t_welch(A, B)[0], t_welch(A, B)[2]))
    print("model A and B, pair by pair:      t = %.2f, p = %.3f" % (t_paired(A, B)[0], t_paired(A, B)[2]))
if chi2_test([[1, 2], [3, 4]]) is not None:
    print("rain and samosas:                 chi2 = %.2f, p = %.3f" % (chi2_test([[30, 20], [20, 30]])[0], chi2_test([[30, 20], [20, 30]])[2]))
if mcnemar([True], [False]) is not None:
    hard = rng.random(3000)
    a, b = hard + 0.15 * rng.normal(size=3000) < 0.85, hard + 0.15 * rng.normal(size=3000) < 0.875
    one, two, p = mcnemar(a, b)
    print(f"two classifiers: {a.mean():.1%} and {b.mean():.1%}, only A {one}, only B {two}, p = {p:.4f}")
if better_share([1], [2]) is not None:
    print("B larger than A:", round(better_share([3, 5, 8], [6, 9, 12]), 2), "of the pairs")
if benjamini_hochberg([0.01]) is not None:
    p = np.array([t_one(rng.normal(0.9 if i < 10 else 0, 1, 25))[2] for i in range(100)]) if t_one([1.0, 2.0]) is not None else rng.random(100)
    for name, found in (("p < 0.05", p < 0.05), ("Bonferroni", p < 0.0005), ("Benjamini-Hochberg", benjamini_hochberg(p))):
        print(f"{name:<20} finds {found[:10].sum():>2} of 10 real effects, and {found[10:].sum():>2} coincidences")
if sample_size(0.5) is not None and power(0.5, 10, rng, 10) is not None:
    for d in (0.3, 0.5, 0.8):
        print(f"effect {d}: {sample_size(d):>4} per group, simulated power {power(d, sample_size(d), rng, 300):.0%}")
'''
M1 = """import numpy as np
_o = t_one([12, 15, 11, 14, 13], 10)
assert _o is not None, 't_one returns nothing yet'
assert np.isclose(_o[0], 4.24264069) and _o[1] == 4 and abs(_o[2] - 0.01324) < 5e-4
assert np.isclose(t_one([1.0, 2.0, 3.0], 5)[0], -5.19615242), 'the sign shows the direction'
_p = t_paired([82, 75, 90, 68, 77], [84, 78, 91, 72, 79])
assert _p is not None, 't_paired returns nothing yet'
assert np.isclose(_p[0], 4.70678724) and _p[1] == 4 and abs(_p[2] - 0.00926) < 5e-4
_w = t_welch([82, 75, 90, 68, 77], [84, 78, 91, 72, 79])
assert _w is not None, 't_welch returns nothing yet'
assert np.isclose(_w[0], 0.49403) and np.isclose(_w[1], 7.8449, atol=1e-3) and abs(_w[2] - 0.6349) < 2e-3
_v = t_welch([1.0, 2, 3, 4], [10.0, 30, 20, 15, 60, 5, 7])
assert np.isclose(_v[0], 2.53917501) and np.isclose(_v[1], 6.09455, atol=1e-3), 'groups with different sizes and spreads'"""
M2 = """import numpy as np
_c = chi2_test([[30, 20], [20, 30]])
assert _c is not None, 'chi2_test returns nothing yet'
assert np.isclose(_c[0], 4) and _c[1] == 1 and abs(_c[2] - 0.0455) < 1e-3
_d = chi2_test([[12, 8], [5, 15], [10, 10]])
assert np.isclose(_d[0], 5.25252525) and _d[1] == 2 and abs(_d[2] - 0.0723) < 1e-3
_a = np.array([True] * 30 + [False] * 50 + [True] * 900 + [False] * 20)
_b = np.array([False] * 30 + [True] * 50 + [True] * 900 + [False] * 20)
_m = mcnemar(_a, _b)
assert _m is not None, 'mcnemar returns nothing yet'
assert _m[:2] == (30, 50) and abs(_m[2] - 0.02535) < 1e-3
assert mcnemar([True, False], [True, False]) == (0, 0, 1.0)
_s = better_share([3, 5, 8], [6, 9, 12])
assert _s is not None, 'better_share returns nothing yet'
assert np.isclose(_s, 8 / 9) and better_share([1, 2], [1, 2]) == 0.5 and better_share([5], [1, 2, 3]) == 0 and np.isclose(better_share([1, 2], [2, 2, 5]), 5 / 6)"""
M3 = """import numpy as np
_h = benjamini_hochberg([0.3, 0.012, 0.001, 0.039, 0.02])
assert _h is not None, 'benjamini_hochberg returns nothing yet'
assert list(_h) == [False, True, True, True, True]
assert list(benjamini_hochberg([0.2, 0.004, 0.035, 0.03])) == [False, True, True, True], 'the LAST hit counts, even if one before it failed'
assert list(benjamini_hochberg([0.01, 0.045, 0.9, 0.9])) == [True, False, False, False], 'every rank has its own limit'
assert not any(benjamini_hochberg([0.2, 0.5, 0.9])) and list(benjamini_hochberg([0.08, 0.01], 0.2)) == [True, True]
_n = sample_size(0.5)
assert _n is not None, 'sample_size returns nothing yet'
assert _n == 63 and sample_size(0.25) == 252 and sample_size(1) == 16, 'round up'
_p = power(0.5, 63, np.random.default_rng(0), 400)
assert _p is not None, 'power returns nothing yet'
assert 0.73 < _p < 0.87 and power(0.0, 20, np.random.default_rng(1), 400) < 0.09 and power(0.5, 15, np.random.default_rng(2), 400) < 0.36"""

write_chapter(MODULE, "ma-stats-tests", SLUG, "Statistical Tests", [
    ("t-value", "The observed difference divided by its standard error.", r"t = \tfrac{\bar x - \mu_0}{s / \sqrt n}"),
    ("degrees of freedom", "How many values can still vary freely? For one mean n − 1, and for a table (rows − 1)(columns − 1)."),
    ("paired test", "Every value has a partner (the same person or data set). Only the differences are tested."),
    ("chi-squared test", "Compares counts with those that would be expected without a relationship.", r"\sum \tfrac{(O - E)^2}{E}"),
    ("ANOVA", "Compares several means at once: spread between the groups divided by spread within them."),
    ("Mann–Whitney test", "Compares only the order: how often is a value of one group larger than one of the other?"),
    ("Power", "The probability of finding a difference that really exists."),
    ("Benjamini–Hochberg", "With many tests: limits the share of false discoveries among everything that's reported."),
    ("McNemar test", "Compares two classifiers on the same examples, using only those on which exactly one of them is right."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, """
**Your own test laboratory.** At the end, you can answer the most frequent question in machine learning: is the new model really better? (The two tables from the statistics book are given as functions.)

1. `t_one`, `t_paired` and `t_welch`: means, with and without partners.
2. `chi2_test`, `mcnemar` and `better_share`: counts, classifiers, and ranks.
3. `benjamini_hochberg`, `sample_size` and `power`: many tests, and planning beforehand.

Then read the output. How do the two p-values for model A and B differ, although the data are the same? How many coincidences does the simple limit let through among 100 tests, and what does Bonferroni pay for its strictness? And does the simulation confirm the formula for the sample size?""", STARTER, [
    ("Means", "Three t-tests.", M1), ("Counts and ranks", "Tables, classifiers, pairs.", M2), ("Plan and correct", "Many tests, power, sample size.", M3)]))
