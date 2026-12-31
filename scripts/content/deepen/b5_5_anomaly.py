"""
Deepens B5.5 Anomaly Detection: Mahalanobis, LOF, one-class SVM and reconstruction by hand, seven detectors in four worlds, context.

Run from the repo root (needs scikit-learn):  python3 scripts/content/deepen/b5_5_anomaly.py
"""
from deepen_kit import *  # noqa: F403

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.svm import OneClassSVM

d2 = lambda x, y, r: (x * x - 2 * r * x * y + y * y) / (1 - r * r)
assert near(d2(2, 2, 0.9) ** 0.5, 2.05, 0.005) and near(d2(1.2, -1.2, 0.9) ** 0.5, 5.37, 0.005)
LINE = np.array([0, 10, 20, 30, 100, 101, 102, 103, 108.0])
lof = -LocalOutlierFactor(n_neighbors=2).fit(LINE[:, None]).negative_outlier_factor_
assert near(lof[-1], 5.5 / 1.5, 1e-6) and np.allclose(lof[:4], 1)
assert near(44 / 46, 0.957, 0.001)


def data(kind, r, n=500, m=25):
    """n normal readings and m strange ones"""
    if kind == "tilted":
        Z = r.normal(size=(n, 2))
        X, O = np.c_[Z[:, 0], 0.95 * Z[:, 0] + 0.31 * Z[:, 1]], r.uniform(-2.5, 2.5, (400, 2))
        O = O[np.abs(O[:, 0] - O[:, 1]) > 1.6][:m]
    if kind == "city":
        a = r.uniform(0, 2 * np.pi, m)
        X, O = np.r_[r.normal(0, 0.15, (350, 2)), r.normal([6, 6], 1.5, (150, 2))], np.c_[np.cos(a), np.sin(a)] * r.uniform(0.9, 1.5, m)[:, None]
    if kind == "ring":
        a = r.uniform(0, 2 * np.pi, n)
        X, O = np.c_[np.cos(a), np.sin(a)] * 3 + r.normal(0, 0.2, (n, 2)), r.normal(0, 0.8, (m, 2))
    if kind == "wide":
        W = np.random.default_rng(1).normal(size=(3, 30))
        X, O = r.normal(size=(n, 3)) @ W + 0.3 * r.normal(size=(n, 30)), r.normal(size=(m, 3)) @ W + r.normal(size=(m, 30))
    X = np.r_[X, O]
    return (X - X.mean(0)) / X.std(0), np.r_[np.zeros(n), np.ones(m)]


def scores(X):
    mid = np.median(X, 0)
    p = PCA(1 if X.shape[1] == 2 else 3).fit(X)
    return {"robust z-score": (np.abs(X - mid) / np.median(np.abs(X - mid), 0)).max(1), "Mahalanobis": np.einsum("ij,jk,ik->i", X, np.linalg.pinv(np.cov(X.T)), X),
            "distance to the 10th neighbour": NearestNeighbors(n_neighbors=11).fit(X).kneighbors()[0][:, -1], "LOF": -LocalOutlierFactor(20).fit(X).negative_outlier_factor_,
            "one-class SVM": -OneClassSVM(nu=0.05, gamma="scale").fit(X).score_samples(X), "isolation forest": -IsolationForest(n_estimators=200, random_state=0).fit(X).score_samples(X),
            "PCA, error of rebuilding": ((X - p.inverse_transform(p.transform(X))) ** 2).sum(1)}


KINDS = ("tilted", "city", "ring", "wide")
R = {}
for k in KINDS:
    for s in range(15):
        X, y = data(k, np.random.default_rng(s))
        for name, v in scores(X).items():
            R.setdefault(name, {}).setdefault(k, []).append(roc_auc_score(y, v))
R = {n: [np.mean(v[k]) for k in KINDS] for n, v in R.items()}
print(*[(n, np.round(v, 2)) for n, v in R.items()], sep="\n")
assert R["LOF"][1] > 0.98 and R["Mahalanobis"][2] < 0.1 and R["distance to the 10th neighbour"][2] > 0.95

CODE_LOF = """import numpy as np

def lof(X, k):
    d = np.sqrt(((X[:, None] - X[None]) ** 2).sum(axis=-1))
    np.fill_diagonal(d, np.inf)
    near = np.argsort(d, axis=1, kind='stable')[:, :k]        # who are the k neighbours?
    reach = np.sort(d, axis=1)[:, k - 1]                      # how far is the k-th one?
    dist = np.maximum(np.take_along_axis(d, near, axis=1), reach[near])
    density = 1 / dist.mean(axis=1)
    return density[near].mean(axis=1) / density               # how much more crowded is it around my neighbours?

houses = np.array([0, 10, 20, 30, 100, 101, 102, 103, 108.0])[:, None]        # a village, a town, and one more house
d = np.abs(houses - houses.T); np.fill_diagonal(d, np.inf)
print('house   distance to the 2nd neighbour   LOF')
for h, a, b in zip(houses[:, 0], np.sort(d, axis=1)[:, 1], lof(houses, 2)):
    print(f'{h:>5.0f} {a:>31.0f} {b:>5.2f}', ' <-- strange' if b > 2 else '')"""

CODE_WORK = """import numpy as np
from sklearn.covariance import EllipticEnvelope
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import OneClassSVM
rng = np.random.default_rng(0)

def fridge(n, broken):                                        # temperature inside, power, temperature outside
    outside = 24 + 6 * np.sin(np.arange(n) * 2 * np.pi / 24) + rng.normal(0, 1, n)
    inside = 4 + 0.3 * rng.normal(size=n)
    power = 60 + 4 * (outside - 24) + 5 * rng.normal(size=n)
    k = rng.choice(n, broken, replace=False)                  # the fault: the power no longer follows the weather
    power[k] = rng.uniform(35, 90, broken)
    y = np.zeros(n, int); y[k] = 1
    return np.column_stack([inside, power, outside]), y

X, _ = fridge(2000, 0)                                        # a month that was certainly fine: learn what is normal
X_new, y_new = fridge(3000, 60)
models = {'ellipse (Mahalanobis)': EllipticEnvelope(contamination=0.01, random_state=0), 'isolation forest': IsolationForest(n_estimators=300, random_state=0),
          'one-class SVM': OneClassSVM(nu=0.01, gamma=0.3), 'LOF': LocalOutlierFactor(20, novelty=True)}
print('method                  average precision   found among the 60 most suspicious')
for name, m in models.items():
    pipe = make_pipeline(RobustScaler(), m).fit(X)
    s = -pipe.score_samples(X_new)
    print(f'{name:<24} {average_precision_score(y_new, s):>16.2f} {y_new[np.argsort(-s)[:60]].sum():>30} of 60')
print('by chance               ', f'{y_new.mean():>16.2f}')"""

c = Chapter("unsupervised", "05-anomaly-detection")
c.after("u-story", callout("u-map", "key-idea", "What this chapter is about", r"""
How do you find something if you don't know what it looks like? By knowing very well what's *normal*. Five parts:

1. **One number:** how far away is too far?
2. **Several numbers:** when the combination is what's strange.
3. **Density:** village and city, LOF.
4. **Three clever ideas:** cut, enclose, rebuild.
5. **From the score to the alarm:** which method, which context, which threshold?

You need the normal distribution (A5.7) and the covariance (A5.6). A good place for a break is after part 3."""))
c.label({"u-z": "Part 1: One number. How many spreads away?", "u-maha": "Part 2: Several numbers, the relationship counts", "u-dens": "Part 3: Where hardly anyone lives", "u-iso": "Part 4: Isolation forest, cut until you're alone", "u-thr": "Part 5: When should it ring?"})
c.after("u-maha", worked("u-we-maha", "The two fridges, calculated", [
    ("The formula for two standardized features", r"$d^2 = \frac{x^2 - 2\rho x y + y^2}{1 - \rho^2}$, here with $\rho = 0.9$."),
    ("Fridge A: (2, 2)", r"$\frac{4 - 7.2 + 4}{0.19} = 4.2$, so $d = 2.05$. Harmless."),
    ("Fridge B: (1.2, −1.2)", r"$\frac{1.44 + 2.59 + 1.44}{0.19} = 28.8$, so $d = 5.4$. Alarm!"),
    ("What the formula does", r"The middle term $-2\rho xy$ is a *discount* if both go in the usual direction together, and a *surcharge* if they go against each other."),
    ("How large is too large?", r"For normal data with $k$ features, $d^2$ follows the chi-square distribution (A7.4). With 2 features, only 1% are above $9.2$, so $d > 3.0$.")],
    "Calculate the mean and the covariance robustly, too (minimum covariance determinant). Otherwise, the outliers hide themselves, just like the 50 degrees above."))
c.after("u-dens",
    callout("u-lof", "definition", "LOF: strange compared with your own neighbourhood", r"""
In a mountain village, the next house is 300 metres away. That's normal *there*. In the middle of a city, a house with 300 metres of nothing around it would be a sensation. A single limit for everybody can't be right for both.

The **[[local outlier factor]]** (LOF) therefore compares *you with your neighbours*:

1. How crowded is it around you? Your **density**: 1 divided by the mean distance to your $k$ neighbours.
2. How crowded is it around each of your neighbours?
3. $\text{LOF} = \dfrac{\text{mean density of your neighbours}}{\text{your density}}$

About 1: just like the others here. 2 or more: you're standing much more alone than your neighbours.

(A detail for stability: as the distance to a neighbour, you take *at least* the distance that he himself has to his $k$-th neighbour.)"""),
    worked("u-we-lof", "One street, nine houses", [
        ("The houses", r"A village: $0, 10, 20, 30$. A town: $100, 101, 102, 103$. And one more: $108$. We take $k = 2$ neighbours."),
        ("Simply the distance?", r"The house at 108 has its second neighbour at a distance of 6. The village house at 0: at 20! According to the distance, the *whole village* would be stranger than 108."),
        ("The density at 108", r"Neighbours 103 and 102, at the distances 5 and 6. Mean $5.5$."),
        ("The density around its neighbours", r"At 103: its neighbours are 1 and 2 away, mean $1.5$. At 102: with the detail from above, also $1.5$."),
        ("LOF of 108", r"$\frac{5.5}{1.5} = 3.7$. Nearly four times as lonely as its neighbours: strange!"),
        ("LOF in the village", r"Everywhere $1.0$. All are equally far apart there, so nobody is strange.")],
        "Choose k between 10 and 50 in practice. If a group of 5 strange cases sticks together and k is 3, they consider each other normal."))
c.after("u-iso", worked("u-we-iso", "How many cuts for the 50, and how many for the 5?", [
    ("The readings", r"$4, 4, 5, 5, 6, 50$. The first cut lands anywhere between 4 and 50, all places equally likely."),
    ("The 50 is alone at once", r"if the cut lies above 6: $\frac{50 - 6}{50 - 4} = \frac{44}{46} = 96\%$. So on average, it needs hardly more than *one* cut."),
    ("The 6", r"After the 50 is gone, $4, 4, 5, 5, 6$ remain. The next cut lies between 4 and 6. Above 5 (50%), the 6 is alone: 2 cuts. Otherwise 3."),
    ("The fours and fives", r"The twins can never be separated by a cut. They stay together until the depth limit, and get the usual number of additional cuts added."),
    ("The score", r"Few cuts: near 1. As many as usual: $0.5$.")],
    "The forest never calculates a distance. So it doesn't need scaling, and it's fast even with a million rows."))
c.after("u-viz-iso",
    callout("u-enclose", "definition", "Two more ideas: enclose, and rebuild", r"""
**Enclose: the [[one-class SVM]].** Draw a line around the normal data, as tight as possible, but leave a few outside. It's the soft-margin SVM with a kernel (B3.4), only without a second class. The most important knob is $\nu$ (*nu*): *at most* this share of the training data may lie outside. $\nu = 0.01$ means: *I believe that up to 1% of my training data are garbage.* It's strong if the normal area has a complicated shape and there are a few thousand clean examples. It must be scaled, and the kernel width $\gamma$ has to be chosen with care.

**Rebuild: PCA and autoencoders.** Squeeze every example through a narrow gap, and then try to restore it. Whoever has only practised with normal examples can restore only normal ones well. The **reconstruction error** is the score. With PCA (B5.3), the gap is a line or a plane. An **autoencoder** is a neural network that does the same with curved surfaces. It's the first choice for pictures, sounds and long measurement series."""),
    worked("u-we-pca", "Rebuild, with a pencil", [
        ("What the normal data look like", r"All the points lie close to the diagonal, for example $(1, 1.1), (2, 1.9), (3, 3)$. The most important direction: $\frac{1}{\sqrt2}(1, 1)$."),
        ("Squeeze", r"From each point, only *one* number is kept: how far along the diagonal? For $(3, 1)$: $\frac{3 + 1}{\sqrt2} = 2.83$."),
        ("Restore", r"$2.83 \cdot \frac{1}{\sqrt2}(1, 1) = (2, 2)$."),
        ("The error", r"$(3, 1) - (2, 2) = (1, -1)$. Length $\sqrt2 = 1.41$. Large!"),
        ("A normal point", r"$(2, 1.9)$ becomes $(1.95, 1.95)$: error $0.07$."),
        ("The blind spot", r"$(100, 100)$ is restored perfectly: error 0. But it's completely absurd! So always look at the position *along* the direction as well.")],
        "What can't be rebuilt from the usual building blocks is unusual."),
    compare("u-table-worlds", "Seven detectors in four worlds (ROC AUC, 5% strange examples, 15 repetitions)", ["Detector", "A tilted cloud", "Village and city", "A ring, strange ones inside", "30 features, only 3 real directions"], [[n] + [f"{x:.2f}" for x in v] for n, v in R.items()]),
    worked("u-we-worlds", "Reading the table", [
        ("No row is perfect everywhere", r"There's no best detector. Each one has its own idea of *strange*."),
        ("The ring", rf"Mahalanobis: ${R['Mahalanobis'][2]:.2f}$, so *worse than guessing*. It takes the middle for the most normal place, and that's exactly where the strange ones sit. An AUC near 0 means: all the wrong way round."),
        ("Village and city", rf"Here LOF shines with ${R['LOF'][1]:.2f}$. The strange ones stand just outside a crowded city, and a single limit doesn't notice them."),
        ("30 features", rf"Mahalanobis and PCA know the directions: ${R['Mahalanobis'][3]:.2f}$. The isolation forest cuts one feature at a time, and only gets ${R['isolation forest'][3]:.2f}$."),
        ("The recommendation", rf"The isolation forest is never the best one here, but never terrible either (at least ${min(R['isolation forest']):.2f}$). So it's a good beginning, but no more than that: in the code of the next stage, it finds almost nothing, because there, only the *combination* of two features is strange. Draw your data, and choose what fits.")],
        "Collect 20 or 30 real cases as quickly as you can. Only with them can you say which detector suits you."))
c.after("u-thr", worked("u-we-context", "Strange for 3 o'clock at night", [
    ("The reading", r"Electricity in the shop: 900 watts. Normal values lie between 100 and 2,000. No alarm."),
    ("The context", r"It's 3 o'clock at night! On the last 30 nights, it was $150 \pm 20$ at this hour."),
    ("The remedy", r"Don't judge the value, but the *difference to what was expected*: $900 - 150 = 750$, so $\frac{750}{20} = 37$ spreads."),
    ("How do you get the expectation?", r"In the simplest case, the median of the same hour on the same weekday. Better: a forecasting model (B7.4). Its error is the score."),
    ("A second kind", r"*Every single value is normal, but not the sequence.* A heart that beats exactly the same for a whole minute. For this, make features out of windows: mean, spread, largest jump of the last 60 values.")],
    "Point, context, sequence: ask first which kind of strangeness you're looking for. It decides more than the choice of the algorithm."))
c.after("r-code-mask", runnable("r-code-lof", "LOF from scratch: the lonely house at the edge of the town", CODE_LOF))
c.after("r-code-iso", runnable("r-code-work", "The way you'd do it at work: learn from a clean month, then compare", CODE_WORK, ("numpy", "scikit-learn")))
c.practices([
    ("calculator", r"A street with houses at $0, 2, 4, 6, 50, 51, 52, 60$. Calculate the LOF for the house at 60 with $k = 2$ by hand (use simply the distances, without the detail for stability). Then for the house at 6. Which house would a simple limit on the distance to the 2nd neighbour report first? And what happens to the 60 if two more houses are built at 61 and 62?",
     r"""**The house at 60:** neighbours 52 and 51, at the distances 8 and 9: mean $8.5$.

- 52: neighbours 51 and 50, mean $\frac{1 + 2}{2} = 1.5$.
- 51: neighbours 50 and 52, mean $1$.

Densities: $\frac{1}{8.5} = 0.118$ for the 60. For the neighbours $0.667$ and $1$, mean $0.833$.

$\text{LOF} = \frac{0.833}{0.118} = 7.1$. Very strange.

**The house at 6:** neighbours 4 and 2, mean $\frac{2 + 4}{2} = 3$, density $0.333$.

- 4: neighbours 2 and 6, mean $2$, density $0.5$.
- 2: neighbours 0 and 4, mean $2$, density $0.5$.

$\text{LOF} = \frac{0.5}{0.333} = 1.5$. That's the slight effect of the *edge*: whoever lives at the edge always has a somewhat emptier neighbourhood. Not an alarm.

**A simple limit:** distance to the 2nd neighbour: 60 has $9$, and 6 and 0 have $4$. Here, 60 would be reported first as well. LOF is only needed if the *normal* distances in the one area are larger than the strange ones in the other.

**Two new houses at 61 and 62:** now the neighbours of 60 are 61 and 62, mean $1.5$. 61 has 1, and 62 has $1.5$. Mean density $\frac{1 + 0.667}{2} = 0.833$, and $\text{LOF} = 0.833 \cdot 1.5 = 1.25$. No longer strange! Three together are already a *neighbourhood* for $k = 2$. If ten accounts of the same gang stand close together, you need a $k$ larger than ten."""),
    ("help", r"**An open problem. There's no recipe this time.** 300 villages get their drinking water from tanks. A cheap sensor in each one sends the following every 15 minutes: water level, temperature, turbidity, chlorine. You're to notice (a) leaks, (b) contaminated water, and (c) broken sensors. There are hardly any known cases. A wrong alarm costs a 3-hour drive. After ten false alarms, nobody will drive any more. How do you build this?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. Three different questions, so three detectors.** One common score *\"strangeness 0.83\"* helps nobody. The mechanic needs to know what to take with him.

**2. Broken sensors first,** because they cause most of the alarms. Simple rules are enough: a value that hasn't changed *at all* for 12 hours. Jumps that are physically impossible (the water level rises by a metre in 15 minutes). Values outside the possible range. No signal. Everything that's caught here no longer disturbs the other two.

**3. Leaks: think in physics, not in black boxes.** At 3 o'clock at night, hardly anybody uses water. If the level falls by 4 cm per hour then, every night, water is running out somewhere. So: *the mean fall between 1 and 4 o'clock*, compared with the last 30 nights of the same village. (A festival? Then it's only one night. So ring only after 3 nights in a row.)

**4. Contamination: the combination counts.** After rain, turbidity rises everywhere: normal. If it rises *without* rain, or if the chlorine falls at the same time, it's serious. Compare with the neighbouring villages: if it's cloudy in all 20, it was the rain. If only in one, it's the tank. That's a Mahalanobis distance or an isolation forest on *differences* (to yesterday at the same hour, to the neighbours).

**5. The costs are very different.** A leak can wait for 3 days. Contaminated water can't wait 3 hours: children die of it. So for (b) a much lower threshold, and *not* a drive first: a call to a person in the village (*\"please look into the tank and do the strip test\"*) costs 2 minutes. This solves the problem with the 3-hour drive for most of the false alarms!

**6. The budget for alarms.** 3 mechanics × 5 drives per week = 15. So report the 15 most serious cases of the week, each with a reason and a picture of the curve. Contamination is always on top.

**7. Learn.** After each call and each drive: *What was it?* Three buttons. After half a year, you've got 300 labelled cases, and can train a classifier (B4.3) for the known faults. The anomaly detector stays for the unknown ones.

**8. How do you know what you overlook?** Each week, let somebody check 5 *random* tanks without an alarm. And once a month, cause a fault on purpose: open a tap for a night. Does it ring?

Point 5 is the most valuable one: before you improve the model, make the *checking* cheaper."""),
], keep=3)
c.maths([
    (r"Two standardized features with $\rho = 0.6$. What's $d^2$ (Mahalanobis) for $(2, -1)$? (2 decimals)", "11.56", 0.01, r"$\frac{4 + 2.4 + 1}{0.64}$"),
    (r"The mean distance to your neighbours is 12. Around each of your neighbours, it's 3. What's your LOF (without the detail for stability)?", "4", 0.001, r"$\frac{1/3}{1/12}$"),
    (r"The readings $2, 3, 4, 20$. What's the probability that the very first random cut isolates the 20? (2 decimals)", "0.89", 0.005, r"$\frac{20 - 4}{20 - 2}$"),
    (r"The normal direction is $\frac{1}{\sqrt2}(1, 1)$. The point $(5, 1)$ is projected onto it and restored. How long is the error vector? (2 decimals)", "2.83", 0.005, r"$(5, 1) - (3, 3)$"),
], keep=5)
c.coding([
    ("Write `unusual_hours(history, today, limit)`: `history` is a list of days, and each day a list with one value per hour. `today` has the same length. For each hour, calculate the median and the MAD over all the days in `history`. Return the list of the hours at which `|today − median| / (1.4826 · MAD)` is larger than `limit`. If the MAD is 0, report the hour if the value differs from the median at all.",
     "def unusual_hours(history, today, limit):\n    # TODO\n    pass\n\nprint(unusual_hours([[1, 90], [2, 100], [3, 110]], [9, 105], 3.5))",
     "def median(values):\n    v = sorted(values)\n    n = len(v)\n    return (v[(n - 1) // 2] + v[n // 2]) / 2\n\ndef unusual_hours(history, today, limit):\n    result = []\n    for hour, value in enumerate(today):\n        column = [day[hour] for day in history]\n        mid = median(column)\n        mad = median([abs(v - mid) for v in column])\n        if abs(value - mid) > limit * 1.4826 * mad:\n            result.append(hour)\n    return result\n\nprint(unusual_hours([[1, 90], [2, 100], [3, 110]], [9, 105], 3.5))",
     "_h = [[1, 90], [2, 100], [3, 110]]\nassert unusual_hours(_h, [9, 105], 3.5) is not None, 'nothing is returned yet'\nassert unusual_hours(_h, [9, 105], 3.5) == [0]\nassert unusual_hours(_h, [2, 9], 3.5) == [1], '9 is only strange for the second hour'\nassert unusual_hours([[5], [5], [5], [80]], [5], 3) == [], 'one strange day in the history must not matter'\nassert unusual_hours([[5], [5], [5]], [6], 3) == [0], 'a MAD of 0'\nassert unusual_hours([[1], [2], [3], [4]], [2.5], 1) == []",
     ["Collect the values of the same hour from all days: `[day[hour] for day in history]`.", "`difference > limit · 1.4826 · MAD` also works if the MAD is 0."]),
], keep=2)
c.glossary(("local outlier factor", "How much more crowded it is around your neighbours than around you. About 1 is normal, and 2 or more is strange."),
           ("one-class SVM", "Draws a boundary around the normal data. The parameter ν says which share may lie outside."))
s = c.block("u-summary")["data"]["points"]
for p in ("LOF compares everybody with their own neighbourhood: useful if it's crowded in some places and empty in others.", "What can't be rebuilt from the usual building blocks (PCA, autoencoder) is unusual.", "No detector is the best one everywhere. Compare them on a few real cases."):
    if p not in s:
        s.append(p)
c.save()
