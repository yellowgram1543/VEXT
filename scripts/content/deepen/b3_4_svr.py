"""
Adds support vector regression (SVR) to B3.4 Soft Margin and Kernels.

Run from the repo root (needs scikit-learn):  python3 scripts/content/deepen/b3_4_svr.py
"""
from deepen_kit import *  # noqa: F403

import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVR

tube = lambda e, eps: max(0, abs(e) - eps)
assert [tube(e, 2) for e in (1, -3, 0.5, 5)] == [0, 1, 0, 3]
R = []
for s in range(20):
    r = np.random.default_rng(s)
    f = lambda x: 20 + 8 * np.sin(x)
    x, z = np.sort(r.uniform(0, 10, 120)), np.linspace(0.2, 9.8, 300)
    clean = f(x) + r.normal(0, 1, 120)
    bad = clean + (r.random(120) < 0.1) * 40
    row = []
    for y in (clean, bad):
        for m, g in ((KernelRidge(kernel="rbf"), {"alpha": [0.01, 0.1, 1], "gamma": [0.1, 0.3, 1]}), (SVR(epsilon=1), {"C": [1, 10, 100], "gamma": [0.1, 0.3, 1]})):
            mid = np.median(y)
            m = GridSearchCV(m, g, cv=5, scoring="neg_mean_absolute_error").fit(x[:, None], y - mid)
            row.append(np.abs(m.predict(z[:, None]) + mid - f(z)).mean())
            if isinstance(m.best_estimator_, SVR):
                row.append(len(m.best_estimator_.support_) / 120)
    R.append(row)
R = np.mean(R, 0)
print("svr", R.round(2))
assert R[4] < 0.5 * R[3]

CODE = """import numpy as np
from sklearn.svm import SVR
rng = np.random.default_rng(0)

x = np.sort(rng.uniform(0, 10, 120))                          # hours since opening
y = 20 + 8 * np.sin(x) + rng.normal(0, 1, 120)                # cups per hour
wrong = rng.choice(120, 12, replace=False)
y[wrong] += 40                                                # twelve typing errors: 62 instead of 22
places = np.linspace(0.5, 9.5, 200)
truth = 20 + 8 * np.sin(places)

print('  epsilon   mean error   support vectors   of them typing errors')
for eps in (0.1, 1, 2, 4):
    model = SVR(kernel='rbf', C=10, gamma=0.3, epsilon=eps).fit(x[:, None], y)
    error = np.abs(model.predict(places[:, None]) - truth).mean()
    print(f'{eps:>9} {error:>12.2f} {len(model.support_):>17} {np.isin(wrong, model.support_).sum():>23}')
print(f'without the model, only the mean: {np.abs(y.mean() - truth).mean():.2f}')"""

c = Chapter("classification", "04-soft-margin-and-kernels")
c.after("u-we-grid",
    callout("u-svr", "definition", "One more use: SVMs for numbers", r"""
So far, the street has *separated* two groups. For regression, turn the idea round: lay a tube around the curve, and try to get as many points as possible **into** it. This is **[[support vector regression]]** (SVR).

- The tube reaches from $f(\mathbf{x}) - \varepsilon$ to $f(\mathbf{x}) + \varepsilon$.
- Whoever is inside costs **nothing**. An error of 1.9 cups is all right if $\varepsilon = 2$.
- Whoever is outside pays the distance to the *edge* of the tube:

$$\text{loss} = \max(0,\; |y - f(\mathbf{x})| - \varepsilon)$$

Everything else is the same as before: the penalty $\frac12\lVert\mathbf{w}\rVert^2$, the price $C$, the kernels. And here, too, only some of the examples count in the end: the points *on the edge or outside* are the support vectors. The ones inside could be thrown away, and the curve would stay the same."""),
    worked("u-we-svr", "Four customers and a tube", [
        ("The tube", r"$\varepsilon = 2$. The errors $y - f(x)$ of four points: $1, \; -3, \; 0.5, \; 5$."),
        ("The cost", r"$0, \; 1, \; 0, \; 3$. Together $4$."),
        ("Compare with least squares", r"$1 + 9 + 0.25 + 25 = 35.25$. The last point alone causes 71% of it."),
        ("Who pulls, and how strongly?", r"With least squares, each point pulls in proportion to its error: the last one five times as hard as the first one. With SVR, all points outside pull *equally hard*, and those inside not at all."),
        ("So a typing error of 1,000", r"pulls no harder than a point just outside the tube. SVR is robust, similar to the median.")],
        "It's the hinge loss with two sides. Large ε: a simple curve with few support vectors. Small ε: nearly every point has a say."),
    compare("u-table-svr", "A wave with 120 points (noise 1), mean distance to the true curve, 20 repetitions", ["", "Clean data", "10% of the points off by 40"], [["squared error with RBF kernel (kernel ridge)", f"{R[0]:.2f}", f"{R[3]:.2f}"], ["SVR with RBF kernel, ε = 1", f"{R[1]:.2f}", f"{R[4]:.2f}"]]))
c.after("r-code-c", runnable("r-code-svr", "Support vector regression with twelve typing errors", CODE, ("numpy", "scikit-learn")))
q = c.tabs["math"]["questions"]
c.maths([(r"SVR with $\varepsilon = 1.5$. The true value is 20, and the prediction is 16. What's the loss?", "2.5", 0.001, r"$|20 - 16| - 1.5$")], keep=len([x for x in q if "SVR" not in x["question"]]))
c.glossary(("support vector regression", "Regression with a tube: errors smaller than ε cost nothing, and larger ones cost their distance to the edge of the tube.", r"\max(0, |y - f(x)| - \varepsilon)"))
s = c.block("u-summary")["data"]["points"]
p = "For numbers: support vector regression lays a tube around the curve. Errors inside the tube are free, and typing errors hardly pull."
if p not in s:
    s.append(p)
c.save()
