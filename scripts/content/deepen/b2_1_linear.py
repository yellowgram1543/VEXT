"""
Deepens B2.1 Linear Regression: residual pictures, leverage, VIF, the logarithm, and Poisson regression for counts.

Run from the repo root (needs scikit-learn):  python3 scripts/content/deepen/b2_1_linear.py
"""
from deepen_kit import *  # noqa: F403

import numpy as np
from sklearn.linear_model import PoissonRegressor

# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
X3 = np.array([[1, 1], [1, 2], [1, 3]])
y3 = np.array([2, 3, 7])
assert np.allclose(np.linalg.solve(X3.T @ X3, X3.T @ y3), [-1, 2.5])
res = y3 - X3 @ [-1, 2.5]
assert near((res ** 2).sum(), 1.5) and near(1 - 1.5 / 14, 0.893, 0.001) and near((1.5 / 1 / 2) ** 0.5, 0.866, 0.001)
x = np.array([1, 2, 3, 10.0])
lev = 1 / 4 + (x - 4) ** 2 / 50
assert np.allclose(lev, [0.43, 0.33, 0.27, 0.97]) and near(lev.sum(), 2)
line = lambda x, y: np.polyfit(x, y, 1)
FOUR, BAD = line(x, [2, 3, 4, 11]), line(x, [2, 3, 4, 2])
print("lever", FOUR.round(2), BAD.round(3), line(x[:3], [2, 3, 4]).round(2))
assert near(FOUR[0], 1, 1e-9) and near(BAD[0], -0.08, 1e-6)
PROT = lambda t: np.exp(1.5 + 0.08 * t)
assert near(PROT(10), 9.97, 0.01) and near(np.exp(0.08), 1.083, 0.001) and near(np.exp(0.8), 2.226, 0.001) and near(PROT(20), 22.2, 0.05)

# ---------------------------------------------------------------------------
# Real experiments
# ---------------------------------------------------------------------------
r = np.random.default_rng(4)
t = np.sort(r.uniform(0, 10, 70))
ARC = 2 + 0.6 * t + 0.25 * (t - 5) ** 2 + r.normal(0, 0.7, 70)
FUN = 3 + 2 * t + r.normal(0, 0.25 * t + 0.1, 70)


def residuals(x, y):
    w, b = line(x, y)
    return [{"x": round(float(p), 2), "y": round(float(q), 2), "color": PURPLE, "radius": 3} for p, q in zip(x, y - w * x - b)]


VIFT = []
for rho in (0, 0.5, 0.9, 0.95, 0.99):
    w1, w2, err = [], [], []
    for s in range(2000):
        r = np.random.default_rng(s)
        a = r.normal(size=100)
        b = rho * a + (1 - rho ** 2) ** 0.5 * r.normal(size=100)
        y = 3 * a + 2 * b + r.normal(0, 3, 100)
        w = np.linalg.lstsq(np.c_[np.ones(100), a, b], y, rcond=None)[0]
        w1.append(w[1]), w2.append(w[1] + w[2])
    VIFT.append([f"{rho}", f"{1 / (1 - rho ** 2):.1f}", f"{np.std(w1):.2f}", f"{np.mean(np.array(w1) < 0):.0%}", f"{np.std(w2):.2f}"])
print("VIF", *VIFT, sep="\n")

CNT = []
for s in range(20):
    r = np.random.default_rng(s)
    f = lambda n: r.uniform(0, 30, n)
    X, Xt = f(200), f(5000)
    mean = lambda x: np.exp(-1 + 0.12 * x)
    y, yt = r.poisson(mean(X)), r.poisson(mean(Xt))
    w, b = line(X, y)
    w2, b2 = line(X, np.log(y + 1))
    p = PoissonRegressor(alpha=0, max_iter=1000).fit(X[:, None], y)
    preds = w * Xt + b, np.exp(w2 * Xt + b2) - 1, p.predict(Xt[:, None])
    CNT.append([((q - mean(Xt)) ** 2).mean() ** 0.5 for q in preds] + [np.mean(preds[0] < 0), p.coef_[0]] + [q.mean() - yt.mean() for q in preds])
CNT = np.mean(CNT, 0)
print("counts", CNT.round(3))

CODE_CHECK = """import numpy as np
rng = np.random.default_rng(2)
n = 120
size = rng.uniform(20, 120, n)                                # flats: size, number of rooms, distance to the station
rooms = size / 25 + rng.normal(0, 0.35, n)
far = rng.uniform(0, 10, n)
rent = 3000 + 150 * size - 700 * far + 1.2 * (size - 70) ** 2 + rng.normal(0, 900, n)

def fit(*columns):
    X = np.column_stack([np.ones(n), *columns])
    w = np.linalg.lstsq(X, rent, rcond=None)[0]
    e = rent - X @ w
    s2 = e @ e / (n - X.shape[1])
    se = np.sqrt(s2 * np.diag(np.linalg.inv(X.T @ X)))
    return w, se, e, 1 - e @ e / ((rent - rent.mean()) ** 2).sum()

w, se, e, r2 = fit(size, rooms, far)
print(f'R2 = {r2:.3f}')
for name, a, b in zip(['size', 'rooms', 'far'], w[1:], se[1:]):
    print(f'  {name:<6} {a:>8.0f} +- {2 * b:.0f}')

for name, col, others in (('size', size, (rooms, far)), ('rooms', rooms, (size, far)), ('far', far, (size, rooms))):
    Z = np.column_stack([np.ones(n), *others])                # predict one feature from the others
    rest = col - Z @ np.linalg.lstsq(Z, col, rcond=None)[0]
    print(f'  VIF of {name:<6} {((col - col.mean()) ** 2).sum() / (rest @ rest):.1f}')

order = np.argsort(size)
print('mean residual, small / medium / large flats:', [round(float(e[k].mean())) for k in np.array_split(order, 3)], ' <- an arc!')
w, se, e, r2 = fit(size, (size - 70) ** 2, far)               # without the rooms, but with a curve
print(f'with a curve: R2 = {r2:.3f}, mean residuals', [round(float(e[k].mean())) for k in np.array_split(order, 3)])"""

CODE_WORK = """import numpy as np
from sklearn.linear_model import LinearRegression, PoissonRegressor
from sklearn.metrics import mean_poisson_deviance
from sklearn.model_selection import cross_val_predict
rng = np.random.default_rng(0)

n = 600                                                       # complaints per shop and month: whole numbers, many zeros
customers = rng.uniform(100, 3000, n)
waiting = rng.uniform(0, 20, n)                               # minutes
y = rng.poisson(customers * 0.0008 * np.exp(0.09 * waiting))

X = np.column_stack([np.log(customers), waiting])             # twice the customers: twice the complaints. So: log
line = cross_val_predict(LinearRegression(), X, y, cv=5)
model = PoissonRegressor(alpha=0, max_iter=1000)
count = cross_val_predict(model, X, y, cv=5)
print('negative predictions: line', int((line < 0).sum()), '| Poisson', int((count < 0).sum()))
print(f'mean absolute error : line {np.abs(line - y).mean():.2f} | Poisson {np.abs(count - y).mean():.2f}')
print(f'deviance (Poisson)  : {mean_poisson_deviance(y, count):.2f}  (about 1 is what pure chance leaves)')

model.fit(X, y)
print(f'one more minute of waiting: complaints times {np.exp(model.coef_[1]):.3f}  (true: {np.exp(0.09):.3f})')
print(f'ten more minutes          : times {np.exp(10 * model.coef_[1]):.2f}')
print(f'weight of log(customers)  : {model.coef_[0]:.2f}  (1 means: exactly proportional)')"""

c = Chapter("linear-models", "01-linear-regression")
c.after("u-story", callout("u-map", "key-idea", "What this chapter is about", r"""
Linear regression is the oldest model in this course, and the one that's still used the most. It takes a minute to fit, and years to interpret properly. Five parts:

1. **The best line,** for one feature.
2. **Many features:** the normal equations, and a shadow.
3. **What a weight says,** and what it doesn't.
4. **The doctor's visit:** residuals, levers, and features that repeat each other.
5. **When the target is a count:** Poisson regression.

You need projections (A2.5) and gradients (A4.6). A good place for a break is after part 3."""))
c.label({"u-model": "Part 1: The model", "u-matrix": "Part 2: Any number of features, the normal equations", "u-conf": "Part 3: \"All other features stay the same\"", "u-check": "Part 4: Look at the residuals"})
c.after("u-matrix", worked("u-we-normal", "Solve the normal equations with a pencil", [
    ("The matrix", r"$X = \begin{pmatrix} 1&1\\1&2\\1&3 \end{pmatrix}$. The entries of $X^\top X$: number of points $3$, sum of the $x$: $6$, sum of the $x^2$: $1 + 4 + 9 = 14$."),
    ("The right side", r"$X^\top y$: sum of the $y$: $12$. Sum of $x \cdot y$: $2 + 6 + 21 = 29$."),
    ("Two equations", r"$3b + 6w = 12$ and $6b + 14w = 29$."),
    ("Solve", r"Twice the first one: $6b + 12w = 24$. Subtract it from the second: $2w = 5$, so $w = 2.5$. Then $3b = 12 - 15$, so $b = -1$ ✓."),
    ("How good is the line?", r"The squared errors add up to $1.5$. Around the mean 4, it was $4 + 1 + 9 = 14$. So $R^2 = 1 - \frac{1.5}{14} = 0.89$ (B1.5).")],
    "With 100 features, it's 101 equations. The computer does the same thing, only without getting tired."))
c.after("u-se", worked("u-we-se", "The standard error for our three points", [
    ("The noise", r"Squared residuals: $0.25 + 1 + 0.25 = 1.5$. Divided by $n - 2 = 1$ (two weights have been used up): $s^2 = 1.5$."),
    ("The spread of x", r"$\sum (x_i - \bar x)^2 = 2$."),
    ("Together", r"$\text{SE}(w) = \sqrt{\frac{1.5}{2}} = 0.87$."),
    ("The interval", r"$2.5 \pm 2 \cdot 0.87$: from $0.8$ to $4.2$. (With only 3 points, one should even use a much larger factor than 2: 12.7, from the t distribution, A7.4. Then the interval contains 0!)"),
    ("What would help?", r"Four times as many points: half the error. Or points that lie *twice as far apart*: also half the error, and for free.")],
    "Three points give a beautiful line and no certainty at all."))
c.after("u-check",
    viz("u-viz-arc", "Residuals with an arc: the line is the wrong shape", "geometry", {"gridSize": 10, "xAxisLabel": "feature", "yAxisLabel": "residual", "points": residuals(t, ARC)}),
    viz("u-viz-funnel", "Residuals with a funnel: the noise grows", "geometry", {"gridSize": 10, "xAxisLabel": "feature", "yAxisLabel": "residual", "points": residuals(t, FUN)}),
    worked("u-we-pictures", "What do you do with these two patients?", [
        ("The arc", r"At the left and the right, the points lie above 0, and in the middle below. The line predicts too little at the edges, and too much in the middle. Add a column $x^2$, and look again."),
        ("The funnel", r"On the left, the errors are tiny, and on the right huge. The line is fine, but \"plus or minus 3\" is a lie: it should be *plus or minus 0.5* on the left and *6* on the right."),
        ("The medicine for the funnel", r"If the errors grow *in proportion* to the value (a 100,000 flat is off by 10,000, and a 10,000 one by 1,000), predict $\ln y$. A weight of $0.05$ then means: *5% more per step*."),
        ("Or weigh", r"Give each point the weight $\frac{1}{\text{variance}}$ (*weighted least squares*): believe the exact measurements more."),
        ("Always look", r"Four datasets can have the same line, the same $R^2$ and the same standard errors, and look completely different (*Anscombe's quartet*, 1973). Only the picture shows it.")],
        "Thirty seconds for this plot. There's no better use of thirty seconds in all of statistics."),
    worked("u-we-lever", "One point turns the whole line", [
        ("Four points", r"$x = 1, 2, 3, 10$ and $y = 2, 3, 4, 11$. Perfect line: slope $1$."),
        ("One typing error", r"The last value is entered as $2$ instead of $11$. The new slope: $-0.08$! Three good points can't do anything against it."),
        ("Why?", r"The **[[leverage]]** says how much a point pulls the line towards itself: $h_i = \frac1n + \frac{(x_i - \bar x)^2}{\sum (x_j - \bar x)^2}$."),
        ("Calculate it", r"$\bar x = 4$, and the sum is $9 + 4 + 1 + 36 = 50$. For $x = 10$: $\frac14 + \frac{36}{50} = 0.97$. For $x = 3$: only $0.27$."),
        ("What does 0.97 mean?", r"The prediction there consists of 97% of its own value. The line has to go nearly through this point, so its *residual* is small! You won't find it in the residual plot."),
        ("The rule", r"All $h_i$ add up to the number of weights (here 2). Look closely at every point above twice the average, here $2 \cdot \frac24 = 1$; with real data, that's $\frac{2p}{n}$.")],
        "A point with a large lever isn't bad in itself. If it's right, it's the most valuable one of all. So check it first."),
    callout("u-vif", "definition", "Features that repeat each other: the VIF", r"""
If two features nearly say the same thing, the model can't decide who gets the credit. How bad is it? Try to predict *one feature from all the others*, and take the $R_j^2$ of this little regression. The **[[variance inflation factor]]** is

$$\text{VIF}_j = \frac{1}{1 - R_j^2}$$

- $R_j^2 = 0$: VIF 1. The feature brings something of its own.
- $R_j^2 = 0.9$: VIF 10. The variance of its weight is ten times as large, so its standard error is $\sqrt{10} = 3.2$ times as large.
- Rule of thumb: from 5 or 10 on, don't interpret this weight on its own any more."""),
    compare("u-table-vif", "True weights 3 and 2, 100 examples, repeated 2,000 times", ["Correlation of the two features", "VIF", "Spread of the first weight", "Wrong sign", "Spread of the sum of both"], VIFT),
    worked("u-we-vif", "Reading the table", [
        ("The first weight", rf"With independent features, it lies at $3 \pm {VIFT[0][2]}$. With a correlation of $0.99$, at $3 \pm {VIFT[4][2]}$. In {VIFT[4][3]} of the repetitions, even the *sign* was wrong!"),
        ("Check it", rf"$\sqrt{{{VIFT[3][1]}}} \cdot {VIFT[0][2]} = {float(VIFT[3][1]) ** 0.5 * float(VIFT[0][2]):.2f}$. Measured for $0.95$: ${VIFT[3][2]}$ ✓."),
        ("Now the last column", r"The *sum* of the two weights doesn't become less certain at all. The model knows very well what both do together. It only can't divide it up."),
        ("So the predictions are fine", r"As long as the two features keep going together. If you only want to predict, a high VIF doesn't need to bother you."),
        ("If you want to explain", r"Throw one of them out, make one out of the two (a sum, a ratio), or say honestly: *these data can't separate the two.* Ridge (B2.4) calms the weights down.")],
        "High VIF: predict yes, explain no."))
c.after("u-pitfall-inv",
    callout("u-poisson", "definition", "Part 5: When the target is a count", r"""
*Complaints per day. Accidents per crossing. Goals per match.* Such targets are $0, 1, 2, \dots$, never negative, often 0, and the larger the mean, the larger the spread. A straight line doesn't fit: for quiet days, it predicts $-2$ complaints.

**[[Poisson regression]]** changes two things:

**1. The line predicts the logarithm:** $\ln \hat y = w x + b$, so $\hat y = e^{wx + b}$. Always positive! And the effects *multiply*: one more unit of $x$ means $\hat y \times e^w$.

**2. Another loss.** Instead of the normal distribution, the Poisson distribution (A5.3) stands behind it. Its negative log-likelihood is

$$\sum_i \bigl( \hat y_i - y_i \ln \hat y_i \bigr)$$

An error of 3 weighs heavily if 1 was expected, and little if 100 was expected. That's exactly how it should be with counts.

It's a member of a large family, the **generalized linear models**: a linear core, a function around it, and a loss that fits the target. Logistic regression (B2.5) belongs to it, too."""),
    worked("u-we-poisson", "Read a Poisson model", [
        ("The model", r"Cold drinks per hour: $\ln \hat y = 1.5 + 0.08 \cdot T$."),
        ("At 10 degrees", r"$e^{1.5 + 0.8} = e^{2.3} = 10$."),
        ("One degree more", r"$e^{0.08} = 1.083$: *8.3% more*, no matter where you start."),
        ("Ten degrees more", r"Not 83%, but $e^{0.8} = 2.23$ times as many: 22. Percentages multiply."),
        ("Different opening hours", r"Stall A was open for 5 hours, and stall B for 10. Then add $\ln(\text{hours})$ with the fixed weight 1 (the *offset*): twice the time, twice the expected number.")],
        "Small weights can be read directly as percentages: 0.08 is about 8%. From 0.2 on, calculate it properly."),
    compare("u-table-count", "Counts with a curve in them: 200 examples, 20 repetitions", ["Model", "Mean distance to the true mean", "Predicts too much or too little on average"], [
        ["straight line", f"{CNT[0]:.2f}", f"{CNT[5]:+.2f}"], ["line for ln(y + 1)", f"{CNT[1]:.2f}", f"{CNT[6]:+.2f}"], ["Poisson regression", f"{CNT[2]:.2f}", f"{CNT[7]:+.2f}"]]),
    worked("u-we-count", "Reading the table", [
        ("The straight line", rf"Off by ${CNT[0]:.1f}$ on average, and in ${100 * CNT[3]:.0f}\%$ of the cases, it predicts a *negative* number of customers."),
        ("The popular trick", rf"Take $\ln(y + 1)$, draw a line, and calculate back. Better, but it predicts systematically too little (${CNT[6]:.2f}$): the mean of the logarithms isn't the logarithm of the mean (Jensen, A6.5)."),
        ("Poisson", rf"Off by only ${CNT[2]:.2f}$, and no systematic error. The true weight was $0.12$, and it finds ${CNT[4]:.3f}$."),
        ("One check", r"With a Poisson distribution, the variance is as large as the mean. In real data, it's often much larger (*overdispersion*). The weights are still usable then, but the standard errors are too small. The remedy is called *negative binomial regression*.")],
        "Which regression? Ask about the target first: any number, a price, a count, or yes/no."),
    compare("u-table-targets", "Which model for which target?", ["Target", "Example", "Model"], [
        ["any number, constant noise", "temperature", "linear regression"], ["positive, errors in percent", "price, income", "linear regression for ln(y)"], ["a count", "accidents per month", "Poisson regression"], ["yes or no", "does she come back?", "logistic regression (B2.5)"], ["a share of a whole", "7 of 20 clicked", "logistic regression with weights"], ["time until something happens", "until the machine breaks", "survival models"]]))
c.after("r-code-se", runnable("r-code-check", "The doctor's visit: standard errors, VIF, residuals", CODE_CHECK),
        runnable("r-code-work", "The way you'd do it at work: a model for counts", CODE_WORK, ("numpy", "scikit-learn")))
c.practices([
    ("calculator", r"A regression for the monthly electricity bill gives: size of the flat $+12 \pm 1$ per m², number of rooms $-40 \pm 90$, number of people $+210 \pm 25$ (weight ± standard error). $R^2 = 0.81$. The VIF values: size 9.2, rooms 9.5, people 1.3. A colleague says: *\"More rooms make it cheaper, so build smaller rooms!\"* What do you answer? What would you change in the model? And how much does the bill change if a family of 4 moves from 60 to 80 m² (with 1 room more)?",
     r"""**The weight of the rooms:** $-40 \pm 2 \cdot 90$: from $-220$ to $+140$. Zero is right in the middle. The data say *nothing* about whether more rooms make it cheaper or dearer.

**Why is it so uncertain?** VIF 9.5: the number of rooms can be predicted almost completely from the size ($R^2 = 1 - \frac{1}{9.5} = 0.89$). There are hardly any flats with the same size and a different number of rooms, and only those could answer the question. Its standard error is $\sqrt{9.5} \approx 3$ times as large as it would be otherwise.

**What the weight would mean, if it were certain:** *at the same size* and the same number of people. So not \"build an extra room\", but \"put up a wall\".

**The model:** leave out the rooms. $R^2$ will hardly fall (perhaps to 0.809), and the weight of the size becomes more exact. Or, if the question about the walls is important: *m² per room* as a feature, and collect flats that differ in it.

**The move:** $20 \cdot 12 + 1 \cdot (-40) = +200$. This prediction is quite reliable, in spite of the uncertain single weight, because size and rooms change *together* here, just as in the data. The errors of the two weights cancel each other out.

That's the whole story of collinearity: *predict yes, explain no.*"""),
    ("help", r"**An open problem. There's no recipe this time.** A city wants to know where cyclists live dangerously. You have: 900 crossings, the number of bicycle accidents in 5 years for each (between 0 and 14, half of them 0), and for each crossing: number of cars per day, whether there's a cycle path, a traffic light, the width of the road, trees, the district. For 60 of the crossings, there was also a count of cyclists for one day. Which model do you build? What does it mean if crossings *with* a cycle path have *more* accidents? And which 20 crossings do you recommend for rebuilding?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. The target is a count.** So Poisson regression, and probably with overdispersion (the variance will be larger than the mean), so negative binomial, or at least corrected standard errors.

**2. The most important feature is missing: how many cyclists are there?** A crossing with 10 accidents and 5,000 cyclists a day is safe. One with 2 accidents and 50 cyclists is a death trap. What we're looking for is *accidents per cyclist*: $\ln(\text{cyclists})$ as a feature. But it's only known for 60 crossings. So first build a second model that estimates the traffic for the other 840 (distance to the centre, schools, cycle paths, data from bike apps), and be honest about how uncertain this estimate is. Better: send people out to count for two weeks.

**3. Cycle path = more accidents?** Two explanations, and both have nothing to do with danger:

- More people cycle there. (Without the number of cyclists in the model, the path gets the blame for it.)
- Paths are built *where a lot had happened before*. The accidents caused the path, and not the other way round.

A regression with these data can't separate this. What could help: crossings that got a path in year 3. Compare before and after, *and* compare with similar crossings without rebuilding in the same period.

**4. A trap in before-and-after comparisons.** Whoever rebuilds the 20 worst crossings will nearly always see an improvement, even if nothing is done! Among the worst are many that were simply unlucky (*regression to the mean*). That's the reason for the comparison group.

**5. Which 20?** Not the 20 with the most accidents, because luck and traffic are in there. And not the 20 with the highest rate either: a crossing with 1 accident and 10 cyclists would be at the top by pure chance. Better: mix the model's prediction and the observed number, the more of the own number the more data there are (*empirical Bayes*, the standard method in road safety). Then sort by *avoidable accidents per million spent*.

**6. The silent places.** Where it's so dangerous that nobody cycles, there are 0 accidents. The data call these crossings *safe*. Ask people: where do you get off your bike? Where don't you let your children cycle?

**7. The report:** a map with 20 points, a photo and one sentence each. And an honest note about what the model doesn't know.

Points 2 and 6 decide. The most dangerous crossing of the city may well have zero accidents."""),
], keep=3)
c.maths([
    (r"One feature can be predicted from the others with $R^2 = 0.75$. What's its VIF?", "4", 0.001, r"$\frac{1}{1 - 0.75}$"),
    (r"$x = 0, 2, 4, 6, 8$. What's the leverage of the point $x = 8$?", "0.6", 0.001, r"$\frac15 + \frac{16}{40}$"),
    (r"A Poisson model: $\ln \hat y = 0.7 + 0.3 x$. By which factor does the prediction grow if $x$ rises by 2? (2 decimals)", "1.82", 0.01, r"$e^{0.6}$"),
    (r"The squared residuals of 12 points add up to 40. The model has 2 weights (slope and intercept). What's $s^2$?", "4", 0.001, r"$\frac{40}{12 - 2}$"),
], keep=5)
c.coding([
    ("Write `leverage(x)`: for a line with one feature, return the list of the leverages $h_i = \\frac1n + \\frac{(x_i - \\bar x)^2}{\\sum (x_j - \\bar x)^2}$, rounded to 3 decimals.",
     "def leverage(x):\n    # TODO\n    pass\n\nprint(leverage([1, 2, 3, 10]))",
     "def leverage(x):\n    n, mean = len(x), sum(x) / len(x)\n    total = sum((v - mean) ** 2 for v in x)\n    return [round(1 / n + (v - mean) ** 2 / total, 3) for v in x]\n\nprint(leverage([1, 2, 3, 10]))",
     "assert leverage([1, 2]) is not None, 'nothing is returned yet'\nassert leverage([1, 2, 3, 10]) == [0.43, 0.33, 0.27, 0.97]\nassert leverage([0, 1]) == [1, 1], 'two points: the line goes through both'\n_h = leverage([3, 8, 1, 9, 4, 4])\nassert abs(sum(_h) - 2) < 0.01, 'the sum is the number of weights'\nassert leverage([0, 2, 4, 6, 8])[2] == 0.2, 'in the middle, only 1/n remains'",
     ["Calculate the mean and the sum of squared distances first.", "Then one value for each x."]),
], keep=2)
c.glossary(("leverage", "How strongly a point pulls the line towards itself. Large if its x is far away from the others.", r"h_i = \frac1n + \frac{(x_i - \bar x)^2}{\sum_j (x_j - \bar x)^2}"),
           ("variance inflation factor", "How many times larger the variance of a weight is because the other features say something similar.", r"\frac{1}{1 - R_j^2}"),
           ("Poisson regression", "A linear model for the logarithm of a count. Its effects multiply.", r"\ln \hat y = wx + b"))
s = c.block("u-summary")["data"]["points"]
for p in ("Points far away from the others have a large lever. Check them first.", "A high VIF makes single weights uncertain, but not the predictions.", "Counts need Poisson regression: never negative, and effects in percent."):
    if p not in s:
        s.append(p)
c.save()
