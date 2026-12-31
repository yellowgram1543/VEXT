"""
Generates B7.4 "Forecasting: From Copying Last Week to Honest Ranges" (in our own words).

Run from the repo root (needs scikit-learn for one of the examples):
    python3 scripts/content/applied-ml/b7_4_forecasting.py
Check with scripts/content/verify_chapter.py.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from chapter_kit import *  # noqa: E402,F403

import numpy as np

MODULE, SLUG = "applied-ml", "04-forecasting"

# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
_l = 100.0
for v, e in ((110, 105), (90, 97.5)):
    _l = 0.5 * v + 0.5 * _l
    assert _l == e
assert 0.5 * 109 + 0.5 * 105 == 107 and 0.5 * 7 + 0.5 * 5 == 6
assert near(0.2 * (142 - 30) + 0.8 * 100, 102.4) and near(0.1 * (142 - 102.4) + 0.9 * 30, 30.96)
assert near(1.05 ** 10, 1.63) and near(0.95 ** 10, 0.60) and near(1.28 * math.sqrt(4), 2.56) and near(0.9 / (1 - 0.9), 9)

# ---------------------------------------------------------------------------
# Real experiments
# ---------------------------------------------------------------------------
WEEK = np.array([0, -8, -4, 2, 10, 30, -30])


def stall(seed, n=364):
    """The same stall as in B7.3: slow trend, weekly pattern, and a rest that remembers yesterday."""
    r, rest = np.random.default_rng(seed), np.zeros(n)
    for i in range(1, n):
        rest[i] = 0.6 * rest[i - 1] + 8 * r.normal()
    return 120 + 0.15 * np.arange(n) + WEEK[np.arange(n) % 7] + rest


def hw(y, a, b, g, h, p=7):
    lev = y[:p].mean()
    tr, s = (y[p:2 * p].mean() - lev) / p, list(y[:p] - lev)
    for i in range(p, len(y)):
        o = lev
        lev = a * (y[i] - s[i - p]) + (1 - a) * (lev + tr)
        tr = b * (lev - o) + (1 - b) * tr
        s.append(g * (y[i] - lev) + (1 - g) * s[i - p])
    return np.array([lev + (k + 1) * tr + s[len(y) - p + k % p] for k in range(h)])


def ar(y, h, p=7):
    d = y[7:] - y[:-7]
    A = np.column_stack([np.ones(len(d) - p)] + [d[p - 1 - k:len(d) - 1 - k] for k in range(p)])
    w = np.linalg.lstsq(A, d[p:], rcond=None)[0]
    d, y = list(d), list(y)
    for _ in range(h):
        d.append(w[0] + sum(w[1 + k] * d[-1 - k] for k in range(p)))
        y.append(y[-7] + d[-1])
    return np.array(y[-h:])


METHODS = [("Same as yesterday", lambda y: np.full(28, y[-1])), ("Same day last week", lambda y: np.tile(y[-7:], 4)), ("Mean of the last 4 same weekdays", lambda y: np.tile(y[-28:].reshape(4, 7).mean(0), 4)),
           ("Holt-Winters, calm (0.1, 0.02, 0.1)", lambda y: hw(y, 0.1, 0.02, 0.1, 28)), ("Holt-Winters, nervous (0.5, 0.1, 0.1)", lambda y: hw(y, 0.5, 0.1, 0.1, 28)), ("AR on weekly differences", lambda y: ar(y, 28))]
_R = {n: [] for n, _ in METHODS}
for seed in range(10):
    y = stall(seed)
    for s in range(196, 337, 7):
        scale = np.abs(y[7:s] - y[:s - 7]).mean()
        for n, f in METHODS:
            e = np.abs(f(y[:s]) - y[s:s + 28])
            _R[n].append([e[0], e[:7].mean(), e[21:].mean(), e[:7].mean() / scale])
RACE = [[n] + [f"{v:.1f}" for v in np.mean(_R[n], 0)[:3]] + [f"{np.mean(_R[n], 0)[3]:.2f}"] for n, _ in METHODS]
print(*RACE, sep="\n")

_r = np.random.default_rng(0)
_steps = _r.normal(size=(4000, 214))
_walk = _steps.cumsum(1)
_one = np.quantile(np.abs(np.diff(_walk[:, :200], axis=1)), 0.8, axis=1)
COVER = [round(100 * np.mean(np.abs(_walk[:, 199 + h] - _walk[:, 199]) < _one)) for h in (1, 4, 14)]
print("one-step interval of 80% covers after 1, 4, 14 steps", COVER)
assert COVER[0] in (79, 80, 81) and COVER[2] < 32

TRACE = """alpha = 0.5
level = 100
level = level + alpha * (110 - level)
level = level + alpha * (90 - level)
forecast = [level] * 3"""

CODE_RACE = """import numpy as np
rng = np.random.default_rng(0)
n, week = 364, np.array([0, -8, -4, 2, 10, 30, -30])
rest = np.zeros(n)
for i in range(1, n):
    rest[i] = 0.6 * rest[i - 1] + 8 * rng.normal()
y = 120 + 0.15 * np.arange(n) + week[np.arange(n) % 7] + rest

def smooth(past, alpha=0.2):                                    # simple exponential smoothing
    level = past[0]
    for v in past[1:]:
        level += alpha * (v - level)
    return level

methods = {
    'same as yesterday': lambda past: np.full(7, past[-1]),
    'smoothing (one level)': lambda past: np.full(7, smooth(past)),
    'same day last week': lambda past: past[-7:],
    'mean of 4 weekdays': lambda past: past[-28:].reshape(4, 7).mean(0),
    'smoothing per weekday': lambda past: np.array([smooth(past[d::7][-20:]) for d in range(7)]),
}
scale = np.abs(y[7:196] - y[:189]).mean()                       # the naive error in the first training part
print('method                   error   MASE')
for name, f in methods.items():
    e = np.mean([np.abs(f(y[:s]) - y[s:s + 7]).mean() for s in range(196, 358, 7)])     # 24 weeks, always looking ahead
    print(f'{name:<23} {e:>6.1f} {e / scale:>6.2f}')"""

CODE_FAN = """import numpy as np
rng = np.random.default_rng(1)
walks = rng.normal(size=(3000, 230)).cumsum(axis=1)             # 3,000 random walks
past, future = walks[:, :200], walks[:, 200:]
z = 1.28                                                        # for 80%
step = np.diff(past, axis=1).std(axis=1, keepdims=True)         # how large is the error for ONE step?
h = np.arange(1, 31)
error = np.abs(future - past[:, -1:])                           # forecast: the last value
print('days ahead   always the same width   growing with sqrt(h)')
for k in (1, 2, 4, 7, 14, 30):
    same = np.mean(error[:, k - 1] < z * step[:, 0])
    grow = np.mean(error[:, k - 1] < z * step[:, 0] * np.sqrt(k))
    print(f'{k:>10} {same:>22.0%} {grow:>22.0%}')
print('(promised: 80%)')"""

CODE_LIB = """import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
rng = np.random.default_rng(0)
n, week = 728, np.array([0, -8, -4, 2, 10, 30, -30])
rest = np.zeros(n)
for i in range(1, n):
    rest[i] = 0.6 * rest[i - 1] + 8 * rng.normal()
y = 120 + 0.05 * np.arange(n) + week[np.arange(n) % 7] + rest

H = 7                                                           # one model that looks 7 days ahead: 'direct'
t = np.arange(28, n)
base = np.mean([y[t - k] for k in (7, 14, 21, 28)], axis=0)     # mean of the last 4 same weekdays
X = np.column_stack([y[t - k] - base for k in (7, 8, 9, 14)] + [t % 7])
gain = y[t] - base                                              # predict the CHANGE, so that trees can climb
train, test = slice(0, 500), slice(500, None)

q = {}
for p in (0.1, 0.5, 0.9):                                       # the same model with three different losses
    model = GradientBoostingRegressor(loss='quantile', alpha=p, n_estimators=60, max_depth=2, random_state=0)
    q[p] = base[test] + model.fit(X[train], gain[train]).predict(X[test])
truth = y[t][test]
print(f'error of the middle forecast: {np.abs(truth - q[0.5]).mean():.1f}   mean of 4 weekdays alone: {np.abs(truth - base[test]).mean():.1f}')
for p in q:
    print(f'below the {p:.0%} forecast: {np.mean(truth < q[p]):.0%} of the days')
inside = np.mean((truth > q[0.1]) & (truth < q[0.9]))
print(f'in the 80% range: {inside:.0%}, average width {np.mean(q[0.9] - q[0.1]):.0f} cups')"""

UNDERSTAND = [
    story("How Much Milk for Next Week?", r"""On Sunday evening, Meena has to order the milk for the whole week. "How many cups?" she asks.

The helper has prepared himself. "Monday 143, Tuesday 131, Wednesday 138, ..."

"How sure are you about Monday?"

"143," he repeats. "The model says 143."

"And if 160 people come?"

"The model says ..."

"I'll tell you something," Meena interrupts him. "If there's milk left over, I lose a few rupees. If the milk runs out, I lose the customer, and he tells his friends about it. So I don't want to know what will *probably* happen. I want to know what I should be prepared for."

The niece smiles. "So you don't want a number, auntie. You want a range. And within it, not the middle."

"What I want," says Meena, "is that at least once, you compare your machine with what I've been doing for twenty years: I look at what I needed on the last four Mondays." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
In B7.3, you took a series apart and learned how to test honestly. Now we look ahead. Five parts:

1. **The opponents:** forecasts without any learning, which are surprisingly hard to beat.
2. **Exponential smoothing:** remember everything, but the recent past best.
3. **ARIMA:** the other great family, in one idea per letter.
4. **Many steps ahead:** one after the other, or directly?
5. **Ranges instead of numbers:** and which number Meena should really order.

You need B7.3 (lag, trend, season, differences, walk-forward validation) and the regression metrics (B1.5). A good place for a break is after part 3."""),
    callout("u-naive", "definition", "Part 1: The opponents", r"""
A forecast that can't beat a trivial method is worthless, no matter how clever it is. So the first thing you always calculate is a **[[naive forecast]]**:

- **Same as yesterday.** Good for share prices: for a random walk, it's even the best possible one.
- **Same day last week** (*seasonal naive*). Good if there's a strong pattern.
- **Mean of the last four same weekdays.** Meena's method. It's calmer, because chance is averaged out.

How do you compare forecasts for a stall with 100 cups and a supermarket with 10,000? Divide the error by the naive error. That's the **[[MASE]]** (*mean absolute scaled error*):

$$\text{MASE} = \frac{\text{mean absolute error of the forecast}}{\text{mean absolute error of "same day last week" in the training data}}$$

Below 1: better than copying. Above 1: throw it away."""),
    worked("u-we-mase", "Calculating the MASE", [
        ("The training data", r"Two mini-weeks of 3 days: $10, 20, 12 \mid 14, 22, 12$."),
        ("The naive error", r"Each value against the one 3 days before: $|14 - 10| = 4$, $|22 - 20| = 2$, $|12 - 12| = 0$. Mean: $2$."),
        ("The forecast", r"For the next days, the model says $15, 24, 14$. The truth: $16, 23, 13$."),
        ("Its error", r"$1, 1, 1$. Mean: $1$."),
        ("The MASE", r"$\frac12 = 0.5$. The mistakes of the model are half as large as those of copying.")],
        "Why not percent? If the true value is 1 cup and the forecast is 3, that's an error of 200%. And with a true value of 0, you can't calculate it at all (B1.5). The MASE doesn't have this problem."),

    callout("u-ses", "definition", "Part 2: Exponential smoothing", r"""
"Yesterday" is nervous: it runs after every coincidence. "The mean of all days" is sluggish: it sleeps through every change. **[[Exponential smoothing]]** lies in between. It has a single number in its head, the *level* $\ell$, and corrects it a little each day:

$$\ell_t = \ell_{t-1} + \alpha\,(y_t - \ell_{t-1}) = \alpha\, y_t + (1 - \alpha)\, \ell_{t-1}$$

In words: *new opinion = old opinion + a part of my mistake.* The knob $\alpha$ lies between 0 and 1:

- $\alpha = 1$: believe only the last day.
- $\alpha$ near 0: hardly ever change your mind.

The forecast for all the days to come is the last level: a flat line."""),
    worked("u-we-ses", "Smoothing by hand", [
        ("Start", r"First day: 100 cups. Level: $100$. We take $\alpha = 0.5$."),
        ("Second day: 110", r"Our mistake: $+10$. New level: $100 + 0.5 \cdot 10 = 105$."),
        ("Third day: 90", r"Our mistake: $90 - 105 = -15$. New level: $105 - 7.5 = 97.5$."),
        ("The forecast", r"$97.5$ for tomorrow, and for every day after it, too."),
        ("Written out", r"$97.5 = 0.5 \cdot 90 + 0.25 \cdot 110 + 0.25 \cdot 100$. The most recent day counts most.")],
        "If you go on, you find the weights 0.5, 0.25, 0.125, ...: each step back halves the influence. That's where the name comes from. And you need to remember only ONE number."),
    viz("u-viz-weights", "How much does each day count?", "function-plot", {
        "x": {"min": 0, "max": 30, "label": "days ago"}, "y": {"min": 0, "max": 0.6, "label": "weight"},
        "params": [{"name": "a", "min": 0.02, "max": 0.6, "step": 0.01, "value": 0.2, "label": "alpha"}],
        "functions": [{"expr": "a*(1-a)^x", "label": "weight of this day", "color": PURPLE}],
        "points": [{"x": "7", "y": "a*(1-a)^7", "label": "a week ago", "color": ORANGE}],
        "instructions": "With alpha = 0.2, last week still has a little weight. Pull it to 0.5: now only the last few days count, and the forecast becomes nervous. At 0.05, the curve is nearly flat: that's close to a mean over many weeks."}),
    callout("u-hw", "definition", "Holt and Winters: three heads instead of one", r"""
A flat line isn't enough if the stall is growing. So Holt gave the method a second memory (1957), and his student Winters a third one (1960). In **[[Holt–Winters]]**, each of the three layers from B7.3 has its own level and its own knob:

- the **level** $\ell$ with $\alpha$: compare the value *without its season* with what you expected
- the **trend** $b$ with $\beta$: how much has the level just moved?
- the **season** $s$ with $\gamma$: how much is this weekday above the level?

$$\ell_t = \alpha\,(y_t - s_{t-7}) + (1 - \alpha)(\ell_{t-1} + b_{t-1})$$
$$b_t = \beta\,(\ell_t - \ell_{t-1}) + (1 - \beta)\, b_{t-1}$$
$$s_t = \gamma\,(y_t - \ell_t) + (1 - \gamma)\, s_{t-7}$$

It looks like a lot, but it's three times the same sentence: *a part of the new, and the rest of the old.* The forecast for $h$ days ahead: $\ell + h \cdot b + $ the season of that weekday."""),
    worked("u-we-holt", "Level and trend by hand", [
        ("Where are we?", r"Level $100$, trend $+5$ per day. So for today, we expect $105$. $\alpha = \beta = 0.5$."),
        ("What happens", r"109 cups. More than expected."),
        ("New level", r"$0.5 \cdot 109 + 0.5 \cdot 105 = 107$."),
        ("New trend", r"The level has moved by $107 - 100 = 7$. $0.5 \cdot 7 + 0.5 \cdot 5 = 6$."),
        ("The forecast", r"Tomorrow: $107 + 6 = 113$. In 10 days: $107 + 60 = 167$.")],
        "One surprising day has changed the forecast for the day after next only a little, but the one for in 10 days a lot. The trend is the most dangerous of the three memories."),
    worked("u-we-winters", "And now with a Saturday", [
        ("Where are we?", r"Level $100$, no trend. The season of Saturday: $+30$. So we expect $130$."),
        ("What happens", r"142 cups. With $\alpha = 0.2$ and $\gamma = 0.1$."),
        ("Take the season away", r"$142 - 30 = 112$. That's how good this day was *for a Saturday*."),
        ("New level", r"$0.2 \cdot 112 + 0.8 \cdot 100 = 102.4$."),
        ("New season", r"$142 - 102.4 = 39.6$ above the level. $0.1 \cdot 39.6 + 0.9 \cdot 30 = 30.96$.")],
        "The surprise is divided up: a bit goes to the level, and a bit to \"Saturdays are special\". If it happens again next Saturday, the season learns more of it."),
    viz("u-viz-damped", "Does the trend go on for ever?", "function-plot", {
        "x": {"min": 0, "max": 60, "label": "days ahead"}, "y": {"min": 80, "max": 260, "label": "forecast"},
        "params": [{"name": "f", "min": 0.8, "max": 0.99, "step": 0.01, "value": 0.93, "label": "damping"}],
        "functions": [{"expr": "107+2*x", "label": "straight trend", "color": GREY, "dashed": True}, {"expr": "107+2*f*(1-f^x)/(1-f)", "label": "damped trend", "color": PURPLE}],
        "instructions": "With a damping of 0.93, each further day only brings 93% of the growth of the day before. So the curve becomes flat. In many comparisons, damped trends have been the better ones for long forecasts: hardly anything grows in a straight line for ever."}),
    compare("u-table-race", "A race at the stall: 10 years, 21 forecasts each. Average error in cups", ["Method", "Tomorrow", "Week 1", "Week 4", "MASE"], RACE),
    worked("u-we-race", "What the race teaches", [
        ("Yesterday", rf"${RACE[0][2]}$ cups. If you ignore the weekday, you lose at once."),
        ("Meena's method", rf"The mean of four weekdays: ${RACE[2][2]}$. Better than copying last week (${RACE[1][2]}$), because chance is averaged out."),
        ("The calm Holt–Winters", rf"${RACE[3][2]}$. It wins, but only by a few percent. Meena's twenty years of experience are worth nearly as much."),
        ("The nervous Holt–Winters", rf"The best of all for *tomorrow* (${RACE[4][1]}$), and a catastrophe in week 4 (${RACE[4][3]}$)! It takes every coincidence for a new trend and extends it for weeks."),
        ("The lesson", r"The right knobs depend on *how far ahead* you want to look. So test exactly the horizon that you need.")],
        "In the large forecasting competitions (the M competitions, since 1982), it was often similar: simple methods are hard to beat, and the mean of several methods is nearly always good."),
    predict("u-prediction-mean", "You take the mean of two forecasts: Holt–Winters (error 9) and Meena's method (error 9.4). What will the error of the mean probably be?", ["Exactly 9.2", "At least 9.4", "Below 9.2, perhaps even below 9", "It can't be said at all"], 2,
        "Sometimes one of them is too high and the other one too low, and then their mistakes cancel each other out. The error of the mean is never larger than the mean of the errors, and usually smaller. You know this idea from forests and voting (B4.1, B4.4)."),

    callout("u-arima", "definition", "Part 3: ARIMA, letter by letter", r"""
The second great family comes from the autocorrelation (B7.3). **[[ARIMA]]** sounds like a secret society, but it's three simple ideas:

- **AR** (*autoregressive*): a linear regression on the last $p$ values. *Yesterday was above average, so today will probably be, too.*
- **I** (*integrated*): work with the differences ($d$ times), and add them up again at the end. That's how you get rid of the trend.
- **MA** (*moving average*): a regression on the last $q$ *mistakes*. *Yesterday, I was 10 too low. I'll add a part of that.* (It has nothing to do with the moving average from B7.3. An unlucky name.)

You write ARIMA$(p, d, q)$. With an additional part for the season, it's called SARIMA.

The *difference* between the two families: exponential smoothing describes *layers* (level, trend, season), and ARIMA describes *memory*. In practice, the two are often about equally good."""),
    worked("u-we-ar", "An AR forecast by hand", [
        ("Step 1: differences", r"Compared with last week, today was $+10$ cups. From the data, we know: $60\%$ of such a deviation is still there one day later."),
        ("Tomorrow", r"The deviation is $0.6 \cdot 10 = 6$. Last week, there were 110 on this day. Forecast: $116$."),
        ("The day after tomorrow", r"$0.6 \cdot 6 = 3.6$. Last week: 120. Forecast: $123.6$."),
        ("In a week", r"$0.6^7 \cdot 10 \approx 0.3$. The memory has faded, and only \"like last week\" is left."),
        ("In general", r"An AR model without a trend always returns to the mean. The further away, the more boring the forecast.")],
        "That isn't a weakness, but honesty: if nothing is known about the far future, the mean is the best answer."),
    quick("u-qc-ses", r"The level is 80 and $\alpha = 0.25$. Today, there are 100 cups. What's the new level?", "85", r"$80 + 0.25 \cdot (100 - 80) = 85$."),

    callout("u-steps", "definition", "Part 4: Many steps ahead", r"""
Your model from B7.3 with lag features predicts *one* day. But you need 7. There are two ways:

**[[Recursive forecast]]:** predict tomorrow. Pretend that this is the truth, and write it into the table. Predict the day after tomorrow. And so on.
*One* model is enough. But its mistakes are fed back to it, and can grow.

**[[Direct forecast]]:** train a separate model for each distance: one for "in 1 day", one for "in 2 days", and so on. Each may only use what's known today.
No mistakes are fed back. But you need many models, and their forecasts don't necessarily fit together.

*How do you choose?* Short distances and a good model: recursive. Long distances or trees: rather direct. Or use the simplest trick: *one* model with the distance as an additional feature."""),
    worked("u-we-recursive", "How small mistakes grow", [
        ("The truth", r"The sales stay the same: the factor from day to day is $1$. 100 cups."),
        ("The model", r"It has learned $1.05$, because it has seen a few good weeks. For tomorrow: $105$. Hardly wrong."),
        ("Ten steps", r"$1.05^{10} \approx 1.63$: 163 cups! The 5% have been multiplied with themselves ten times."),
        ("The other direction", r"With $0.95$: $0.95^{10} \approx 0.60$, so 60 cups."),
        ("The direct model", r"It has learned from pairs that lie 10 days apart. It has *seen* that such distances usually change little.")],
        "A small error for one step says nothing about the error for ten. Always measure the horizon that you need."),

    callout("u-interval", "definition", "Part 5: Ranges instead of numbers", r"""
"143 cups" is a half-truth. A **[[prediction interval]]** says: *with 80% probability, between 128 and 159.* How do you get it? The simplest honest way:

1. Run a walk-forward test, and write down all the errors, *for each distance separately*.
2. For the distance "7 days", look for the limits between which the middle 80% of the errors lie.
3. Add these limits to the new forecast.

You don't need any assumption about the shape of the errors. Only one: that the future errs like the past.

**The most frequent mistake:** using the errors for *one* step for all distances. For a random walk, the uncertainty grows with $\sqrt h$: in 4 days, it's twice as large as tomorrow."""),
    viz("u-viz-fan", "The fan: the further away, the wider", "function-plot", {
        "x": {"min": 0, "max": 28, "label": "days ahead"}, "y": {"min": 40, "max": 160, "label": "cups"},
        "params": [{"name": "s", "min": 1, "max": 10, "step": 0.5, "value": 5, "label": "spread of one step"}],
        "functions": [{"expr": "100+0*x", "label": "forecast", "color": PURPLE}, {"expr": "100+1.28*s*sqrt(x)", "label": "upper limit (80%)", "color": ORANGE}, {"expr": "100-1.28*s*sqrt(x)", "label": "lower limit", "color": ORANGE}, {"expr": "100+1.28*s", "label": "one step, for ever", "color": GREY, "dashed": True}, {"expr": "100-1.28*s", "label": "(lower side)", "color": GREY, "dashed": True}],
        "instructions": "This is a random walk. The dashed lines are the range for tomorrow. Whoever uses it for four weeks ahead promises 80%, but keeps much less. (If the series returns to its mean, the fan opens at first and then stays equally wide.)"}),
    compare("u-table-cover", "Random walks: an \"80% range\" with the width of a single step".replace('\\"', '"'), ["Distance", "1 day", "4 days", "14 days"], [["the truth lies inside it in", f"{COVER[0]}%", f"{COVER[1]}%", f"{COVER[2]}%"]]),
    callout("u-order", "definition", "Which number should Meena order?", r"""
Not the middle! It depends on what the two mistakes cost:

- One cup too few: $c_{\text{under}}$ (the lost profit, and the annoyed customer)
- One cup too many: $c_{\text{over}}$ (the wasted milk)

The best order is the *quantile*

$$q = \frac{c_{\text{under}}}{c_{\text{under}} + c_{\text{over}}}$$

In words: order so much that it's enough with the probability $q$. (Economists call this the *newsvendor problem*.)

To measure a quantile forecast, there's a crooked ruler, the **[[pinball loss]]**. If the truth is above the forecast, each missing cup costs $q$. If it's below, each superfluous one costs $1 - q$. Whoever minimizes it automatically finds the quantile. For $q = 0.5$, it's half of the absolute error, and the best answer is the median."""),
    worked("u-we-order", "Meena's order", [
        ("The costs", r"A cup that she can't sell because there's no milk: 8 rupees of lost profit. Milk for one cup left over: 2 rupees."),
        ("The quantile", r"$q = \frac{8}{8 + 2} = 0.8$. The milk should be enough on 4 of 5 days."),
        ("The past errors", r"In the last 10 forecasts, the truth minus the forecast was, sorted: $-14, -9, -6, -3, -1, 2, 5, 8, 11, 19$."),
        ("Look it up", r"8 of 10 errors are at most $+8$."),
        ("The order", r"The model says 143. So order milk for $143 + 8 = 151$ cups.")],
        "The forecast was the easy part. The decision needs the forecast AND its errors AND the costs."),
    worked("u-we-pinball", "The crooked ruler", [
        ("The forecast for the 0.8 quantile", r"$151$ cups."),
        ("The truth is 156", r"5 too few. Loss: $0.8 \cdot 5 = 4$."),
        ("The truth is 146", r"5 too many. Loss: $0.2 \cdot 5 = 1$."),
        ("Compare", r"The same distance, but four times the loss. Exactly the ratio of Meena's costs: $8 : 2$."),
        ("In training", r"If you give this loss to gradient boosting (B4.3), it learns the quantile directly. In scikit-learn: `loss='quantile'`.")],
        "This is one of the most useful tricks in practice: the same model, only a different loss, and you get ranges instead of numbers."),
    viz("u-viz-pinball", "The pinball loss", "function-plot", {
        "x": {"min": -10, "max": 10, "label": "truth minus forecast"}, "y": {"min": 0, "max": 10, "label": "loss"},
        "params": [{"name": "q", "min": 0.05, "max": 0.95, "step": 0.05, "value": 0.8, "label": "quantile"}],
        "functions": [{"expr": "(q-0.5)*x+0.5*abs(x)", "label": "pinball loss", "color": PURPLE}],
        "points": [{"x": "5", "y": "(q-0.5)*5+2.5", "label": "5 too few", "color": ORANGE}, {"x": "-5", "y": "(0.5-q)*5+2.5", "label": "5 too many", "color": BLUE}],
        "instructions": "At 0.5, both sides are equally steep. At 0.8, too few hurts four times as much as too many. Try 0.2: now it's the other way round. That would be right for expensive flowers that wither by the evening."}),
    counter("u-counter", "The forecast that was right",
        "My model said a 90% chance of rain, and it stayed dry. So the model is bad.",
        "One day proves nothing. Of all the days with a 90% forecast, one in ten SHOULD stay dry. If it always rained at 90%, the model would even be wrong. The same holds for ranges: an 80% range that always contains the truth is too wide, and so it costs money. You can only judge such forecasts over many days: does the truth lie inside in about 80% of the cases? And are the ranges as narrow as possible?"),
    fill("u-fill", "Your turn: smooth and order", [
        r"The level is $200$, and $\alpha = 0.1$.",
        (r"Today, there are $230$ cups. The new level is $\;?$", "203"),
        (r"The day after, there are $193$. The new level is $\;?$", "202"),
        r"One cup too few costs 9 rupees, and one too many 3 rupees.",
        (r"The best quantile is $\;?$ (as a decimal number)", "0.75"),
        (r"The forecast for this quantile is $210$, and the truth is $218$. The pinball loss is $\;?$", "6")],
        r"$200 + 0.1 \cdot 30 = 203$, $203 - 0.1 \cdot 10 = 202$, $\frac{9}{12} = 0.75$, and $0.75 \cdot 8 = 6$."),
    compare("u-table", "Everything at a glance", ["Method", "Idea", "Good for", "Careful"], [
        ["Seasonal naive", "copy last week", "the opponent", "takes over every coincidence"], ["Exponential smoothing", "a part of my mistake", "many small series, no trend", "flat line"], ["Holt–Winters", "level, trend, season", "sales with a pattern", "the trend runs away"],
        ["ARIMA", "memory of values and mistakes", "short distances", "must be stationary"], ["Boosting with lags", "a table (B7.3)", "many series, extra information", "leaks, trees can't climb"]]),
    pitfall("u-pitfall-one", "My model has a tiny error for the next day. So I'll use it for the plan for the whole month.",
        "The error for one day says nothing about the error in four weeks. In our race, the best model for tomorrow was by far the worst learned one in week 4. Measure the error for each distance separately, and choose the knobs with exactly the distance that you need."),
    pitfall("u-pitfall-sum", r"The upper limits of the seven daily ranges are 160 each. So the upper limit for the week is $7 \cdot 160 = 1120$.",
        "That would only be right if all seven days were unusually good *at the same time*. Usually, good and bad days partly balance each other out, so the range of a sum is narrower than the sum of the ranges. (For independent days, the spread only grows with the square root of 7, about 2.6, and not with 7.) So make a separate backtest for the *weekly sum*, and take its errors."),
    deeper("u-deeper", "State space, ACF recipes, conformal prediction, and foundation models", r"""
**The two families are related.** Simple exponential smoothing gives exactly the same forecasts as ARIMA$(0, 1, 1)$ with $\theta = \alpha - 1$. Holt's linear trend corresponds to ARIMA$(0, 2, 2)$. Behind both there's the *state space model*: a hidden level that wanders, and measurements with noise around it. With it, you get the likelihood (B1.4), and so the best knobs *and* the ranges by calculation. If the noise is Gaussian, the best estimate of the hidden state is the *Kalman filter*, which has also been steering spacecraft since the Apollo programme. Its $\alpha$ isn't fixed, but is calculated anew at each step from two uncertainties: that of the state and that of the measurement.

**Reading p and q.** For a pure AR$(p)$, the partial autocorrelation (B7.3) breaks off after lag $p$. For a pure MA$(q)$, the ordinary one breaks off after $q$. Today, you usually let the computer try out all the small combinations and choose with the AIC $= 2k - 2 \ln L$: likelihood minus a penalty for each parameter.

**Conformal prediction.** Our recipe "collect errors, take their quantiles" has a proven guarantee: if the new day and the $n$ old errors are *exchangeable*, a range with the $\lceil (n + 1)(1 - \delta) \rceil$-th smallest absolute error contains the truth with probability at least $1 - \delta$. For any model! With time series, exchangeability is violated. That's why there are variants that make the range wider or narrower from day to day, depending on whether the last ones hit (*adaptive conformal inference*, Gibbs and Candès, 2021).

**Hierarchies.** The forecasts for 50 shops should add up to the forecast for the city. If you calculate them separately, they don't. *Reconciliation* shifts them all a little until everything fits, and usually makes them better.

**One model for all the series.** With 10,000 products, you no longer train 10,000 models, but a single one that has seen all the series (*global model*). In the M5 competition (2020, Walmart sales), LightGBM with lag features won in this way. Since about 2023, there have been large pretrained transformers for time series, too (such as TimeGPT, Chronos and TimesFM), which predict new series without any training. Whether they beat a good simple method in your case is decided by the same test as always: walk forward, against the seasonal naive forecast."""),
    case_study(r"""**Supermarkets** predict millions of combinations of product and shop every night. Hardly anybody ever looks at a single one of these forecasts. So robustness counts more than brilliance: a method that's never terribly wrong is worth more than one that's usually excellent. And they don't order the mean, but a quantile: high for milk, and low for expensive fish.

**Electricity.** Grid operators need forecasts for each quarter of an hour. Too little and too much are both expensive, but not equally so. The big energy forecasting competition of 2014 only counted the pinball loss for 99 quantiles. Nobody asked for the middle.

**Weather services** have been the model for honest ranges for decades. They run the same simulation 50 times with slightly different starting values, and look at how far the results drift apart. If they stay together, the forecast is reliable. If they scatter, everybody is told so.

**In an interview,** you often hear: "Predict our sales." Whoever begins with a neural network has nearly lost. Whoever asks "how far ahead, for which decision, and what do the two mistakes cost?" has nearly won."""),
    summary(["Always calculate the naive forecasts first. A MASE below 1 means: better than copying last week.",
             "Exponential smoothing: the new level is the old one plus a part of the mistake.",
             "Holt–Winters keeps a level, a trend and a season. The trend is the most dangerous part.",
             "ARIMA: regression on old values (AR) and old mistakes (MA), after taking differences (I).",
             "Recursive forecasts need one model, but feed it with its own mistakes. Direct ones need a model for each distance.",
             "The best model for tomorrow can be the worst one for the month. Test the horizon that you need.",
             "Take ranges from the errors of the backtest, separately for each distance.",
             "The right order is a quantile, and it follows from the costs of the two mistakes."],
            [r"\ell_t = \ell_{t-1} + \alpha\,(y_t - \ell_{t-1})", r"\hat y_{t+h} = \ell_t + h\, b_t + s_{t+h-7}", r"q = \frac{c_{\text{under}}}{c_{\text{under}} + c_{\text{over}}}"]),
]

REINFORCE = ([
    trace_block("r-trace", "A part of my mistake", TRACE, ["The knob: believe half of each surprise.", "The first day: 100 cups.", "110 come. Half of the mistake of 10.", "90 come. The mistake is now -15.", "The forecast is flat: the same level for all three days."], [(2, "level"), (3, "level"), (4, "forecast")]),
    runnable("r-code-race", "A race of simple forecasts", CODE_RACE),
    runnable("r-code-fan", "Does an 80% range keep its promise?", CODE_FAN),
    runnable("r-code-lib", "The way you'd do it at work: quantiles with gradient boosting", CODE_LIB, ("numpy", "scikit-learn")),
    spot("Find the flaw", [r"The level is $50$, and $\alpha = 0.2$.", r"Today, there are $60$ cups, so our mistake was $+10$.",
        r"The new level is $0.2 \cdot 50 + 0.8 \cdot 60 = 58$.", r"The forecast is the same for tomorrow and for the day after."], 2,
        r"The weights are the wrong way round: $\alpha$ belongs to the *new* value. $0.2 \cdot 60 + 0.8 \cdot 50 = 52$. You can check it with the other formula: $50 + 0.2 \cdot 10 = 52$. A small $\alpha$ must lead to a small change."),
    matching("Which forecast fits?", [("A share price, tomorrow", "Same as today"), ("Cups per day, with a strong weekly pattern", "Holt–Winters, compared with the seasonal naive one"), ("500 products with prices, adverts and holidays", "One boosting model with lags for all of them"), ("Order bread that's worthless in the evening", "A quantile, calculated from the costs"), ("A series without any memory", "The mean")],
        "First ask what the series is like, and what the forecast is for. The method follows from that."),
    cards([("What does a MASE of 0.8 mean?", "The error is 20% smaller than that of the naive forecast."), ("Alpha near 1 in exponential smoothing?", "The forecast nearly only follows the last value: nervous."), ("Which three memories does Holt–Winters have?", "Level, trend and season."), ("What does the I in ARIMA stand for?", "Integrated: calculate with differences, and add them up again at the end."),
           ("Recursive forecast?", "The model gets its own forecasts as input for the next step."), ("How does the uncertainty of a random walk grow?", "With the square root of the distance."), ("Too few costs 3, too many costs 1. Which quantile?", "0.75."), ("How do you check an 80% range?", "Count: in many cases, the truth should lie inside about 80% of the time.")]),
    explain("In 3–5 sentences, explain to a friend why Meena shouldn't order the most probable amount of milk.", "If she orders exactly the middle of the forecast, the milk isn't enough on about half of all days. But for her, a lost customer is much more expensive than a bit of leftover milk. So she should order more than the middle: so much that both kinds of mistakes together cost as little as possible. Which amount this is follows from the ratio of the costs: if too little is four times as expensive as too much, the milk should be enough on 80% of the days. For this, she needs not only the forecast, but also a list of its past errors.",
            ["The middle isn't enough on about half of the days", "The two mistakes cost different amounts", "The best order is a quantile that follows from the costs", "You need the past errors, not only the forecast"]),
], practices([
    ("calculator", r"Holt's method: level $50$, trend $+2$, $\alpha = 0.4$, $\beta = 0.5$. The next two values are $57$ and $52$. Calculate the level and the trend after each day, and then the forecast for the next day and for 5 days ahead. What did the second value do to the long forecast?",
     r"""**Day 1:** expected $52$. Level: $0.4 \cdot 57 + 0.6 \cdot 52 = 22.8 + 31.2 = 54$. Trend: $0.5 \cdot (54 - 50) + 0.5 \cdot 2 = 3$.

At this point: 5 days ahead would be $54 + 15 = 69$.

**Day 2:** expected $57$. Level: $0.4 \cdot 52 + 0.6 \cdot 57 = 20.8 + 34.2 = 55$. Trend: $0.5 \cdot (55 - 54) + 0.5 \cdot 3 = 2$.

**Forecasts:** tomorrow $55 + 2 = 57$. In 5 days: $55 + 10 = 65$.

**The effect.** The level has hardly moved ($54 \to 55$), but the trend fell from 3 to 2. As a result, the forecast for 5 days after today is 65. A day earlier, we'd have predicted $54 + 6 \cdot 3 = 72$ for the same day! One single value has changed it by 7. That's why $\beta$ is usually chosen small."""),
    ("calculator", r"A florist sells roses. Purchase 20 rupees, sale 50 rupees, and what's left over in the evening is thrown away. The errors (truth minus forecast) of her last 10 forecasts, sorted: $-25, -18, -12, -8, -3, 1, 6, 10, 17, 28$. For tomorrow, the model says 100. How many should she order? And if the unsold ones could be sold the next day for 15 rupees?",
     r"""**The costs.** One rose too few: lost profit $50 - 20 = 30$. One too many: the purchase price, $20$.

$q = \frac{30}{30 + 20} = 0.6$. The roses should be enough on 6 of 10 days.

The sixth smallest error is $+1$. **Order: 101.**

**With the second sale:** one too many now costs only $20 - 15 = 5$. $q = \frac{30}{35} \approx 0.86$.

Between the 8th and the 9th error: $+10$ is enough on 80%, and $+17$ on 90%. To be enough on at least 86%, she takes $+17$. **Order: 117.**

The *forecast* hasn't changed at all, only the costs. And yet the best order is 16 roses higher."""),
    ("help", "Your forecasting model for 200 products has a mean MASE of 0.85. Your boss is happy. You look closer: 150 products lie at 0.7, and 50 at 1.3. What do you do? And what might be special about these 50?",
     r"""First check: $\frac{150 \cdot 0.7 + 50 \cdot 1.3}{200} = \frac{105 + 65}{200} = 0.85$ ✓.

**At once:** for the 50 products, use the seasonal naive forecast (or the mean of the last four weekdays). The model does harm there! Then the mean is about $\frac{105 + 50}{200} \approx 0.78$. (The choice "model or naive?" must be made with a *separate* period of time, or else you're only choosing by luck again: B7.2.)

**What could be special about them?**

- New products with little history.
- Rarely sold ones: on most days 0, and then suddenly 5. For these, there are methods of their own (Croston).
- Products whose sales depend on campaigns that aren't in the data.
- Products that were often *sold out*: the sales were 0, but the demand wasn't! The model learns the wrong thing.
- A break: a new package, a new price.

**In general:** a mean across products hides things. Always look at the distribution, and at the worst 10. And weight by money: if the 50 products make up 80% of the turnover, the model isn't good, but bad."""),
    ("help", "A colleague shows an 80% range that contained the truth on 98 of the last 100 days. \"Even better than promised!\" Another one has a range that hit in 79 of 100 cases, but nearly all the misses were at weekends. Judge both of them.",
     r"""**The first range** is too wide. 98% instead of 80% isn't a success, but a wrong statement. It costs money: whoever plans with it keeps too much milk, too many employees, too much reserve. How to make it better: calculate the limits from the actual errors of the backtest. Perhaps he used the spread of the *sales* instead of the spread of the *errors*, a frequent mix-up.

**The second one** is right on average (79 is near enough to 80), but it's not right where it counts. There are about 28 weekend days in 100 days. If nearly all of the 21 misses lie there, the range is wrong on about three of four weekend days, and far too wide on the other days.

**The remedy:** collect the errors separately for weekends and for the other days. Or let the width depend on features, with quantile regression.

**The general rule:** a range must be right not only on average, but in each important group: per weekday, per distance, per product group. You know the same thought from the calibration of probabilities (B1.6)."""),
    ("help", "**An open problem. There's no recipe this time.** The city lends out bicycles at 80 stations. In the morning, all the bikes roll downhill to the railway station, and in the evening, there are none left at the top. Three vans can move bikes during the night. Build a forecasting system that tells the drivers in the evening what to do. What exactly do you predict? For which time? How do you deal with stations that are empty? What do the mistakes cost? How would you know that it helps?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. Work backwards from the decision.** The drivers need to know: how many bikes go from where to where? So the forecast has to provide, for each station: *how many bikes will be taken and brought between 6 and 12 o'clock tomorrow?* Not the daily sum: a station with 50 rentals and 50 returns still runs empty if the rentals come first. So predict the hours, or directly the lowest and the highest level in the morning.

**2. Censored data.** If a station was empty from 8:10 on, the data show 0 rentals. But the *demand* was there! A model that learns from this predicts little demand, the van brings few bikes, the station is empty again: a vicious circle. Remedy: mark these hours, leave them out, or estimate the demand from similar mornings with enough bikes.

**3. Features and method.** Same weekday in the last four weeks as the opponent. Then one boosting model for all the stations with lags, weekday, holidays, the weather *forecast* and the properties of the station. The target: the change compared with the baseline.

**4. The costs decide the quantile.** An empty station annoys customers in the morning. A full one, too: nobody can return their bike! So there are *two* limits. For each station, look for the number that makes "probably never empty" and "probably never full" true at the same time.

**5. Three vans.** You can't satisfy everybody. So sort by the expected number of annoyed customers that can be avoided per minute of driving. A simple greedy rule is enough for the beginning.

**6. Does it help?** Not "has the MASE fallen?", but "how many hours per week were stations empty or full?". Compare: in one week, half of the city with the new plan, and the other half with the old one, and the week after the other way round. The weather and the season then affect both.

The heart of it is points 1 and 2. Whoever only predicts "rentals per day" has solved an exercise, but not the problem."""),
]))

PRACTICE = (maths([
    (r"Level $60$, $\alpha = 0.3$, new value $80$. What's the new level?", "66", 0.001, r"Use exponential smoothing: $\ell_t = \ell_{t-1} + \alpha(y_t - \ell_{t-1})$."),
    (r"With $\alpha = 0.5$: what weight does the value from 3 days ago have? (today: 0 days ago)", "0.0625", 0.0001, r"In simple exponential smoothing, an observation from $k$ steps ago carries weight $\alpha(1 - \alpha)^k$."),
    (r"Level $200$, trend $+3$, season of the target day $-20$. What's the forecast for 5 days ahead?", "195", 0.001, r"Additive Holt-Winters forecast for $h$ steps ahead: $\text{level} + h \cdot \text{trend} + \text{seasonal component}$."),
    (r"The mean absolute error of the model is $12$, and that of the seasonal naive forecast is $15$. What's the MASE?", "0.8", 0.001, r"Divide the model's MAE by the seasonal naive baseline's MAE."),
    (r"A random walk: the standard error for one day is $4$. What is it for 9 days?", "12", 0.001, r"For a random walk, forecast error standard deviation grows with the square root of the horizon: $\sigma_h = \sigma_1 \sqrt{h}$."),
    (r"Too few costs $14$ per piece, and too many costs $6$. Which quantile should you order?", "0.7", 0.001, r"Use the newsvendor critical fractile: $q^* = \frac{c_{\text{under}}}{c_{\text{under}} + c_{\text{over}}}$."),
    (r"Pinball loss with $q = 0.9$: the forecast is $50$, and the truth $40$.", "1", 0.001, r"When the forecast is **above** the truth (over-prediction), pinball loss weights the error $|y - \hat{y}|$ by $(1 - q)$."),
    (r"A recursive model multiplies by $1.02$ in each step, although the truth stays at $100$. How large is the error after 10 steps? (one decimal)", "21.9", 0.06, r"Compound the per-step multiplier over $h$ steps, then subtract the true constant value."),
    (r"Today's deviation from last week is $+8$, and $50\%$ of it remains from day to day. For the day after tomorrow, last week's value was $90$. What's the AR forecast?", "92", 0.001, r"Multiply today's deviation by the decay factor once per day ahead ($\phi^h$), then add it to the seasonal baseline."),
]), coding([
    ("Write `smooth(y, alpha)`: simple exponential smoothing. Start with the first value. Return the list of all the levels, rounded to 2 decimals (so it's as long as `y`).",
     "def smooth(y, alpha):\n    # TODO\n    pass\n\nprint(smooth([100, 110, 90], 0.5))",
     "def smooth(y, alpha):\n    level = y[0]\n    levels = [round(level, 2)]\n    for value in y[1:]:\n        level += alpha * (value - level)\n        levels.append(round(level, 2))\n    return levels\n\nprint(smooth([100, 110, 90], 0.5))",
     "assert smooth([100, 110, 90], 0.5) is not None, 'nothing is returned yet'\nassert smooth([100, 110, 90], 0.5) == [100, 105, 97.5]\nassert smooth([10, 20, 30], 1) == [10, 20, 30], 'alpha = 1: always the last value'\nassert smooth([10, 20, 30], 0) == [10, 10, 10]\nassert smooth([200, 230, 193], 0.1) == [200, 203, 202]",
     ["Remember only one number: the level.", "New level = old level + alpha times the mistake."]),
    ("Write `best_order(forecast, errors, under, over)`: `errors` are past values of *truth minus forecast*. Find the smallest amount `forecast + e` (with `e` from the list) that would have been enough in at least the share `under / (under + over)` of the past cases.",
     "def best_order(forecast, errors, under, over):\n    # TODO\n    pass\n\nprint(best_order(143, [2, -14, 19, -9, 8, -6, 11, -3, -1, 5], 8, 2))",
     "def best_order(forecast, errors, under, over):\n    q = under / (under + over)\n    for e in sorted(errors):\n        if sum(x <= e for x in errors) / len(errors) >= q:\n            return forecast + e\n\nprint(best_order(143, [2, -14, 19, -9, 8, -6, 11, -3, -1, 5], 8, 2))",
     "_e = [2, -14, 19, -9, 8, -6, 11, -3, -1, 5]\nassert best_order(143, _e, 8, 2) is not None, 'nothing is returned yet'\nassert best_order(143, _e, 8, 2) == 151\nassert best_order(100, _e, 1, 1) == 99, 'half: the fifth of ten'\nassert best_order(100, _e, 1, 9) == 86\nassert best_order(100, [0, 4, 8, 12], 30, 5) == 112, '0.857 of 4 cases: only the largest one is enough'\nassert best_order(7, [3], 2, 5) == 10",
     ["First calculate the quantile `q`.", "Go through the sorted errors. For which one is the share of the errors that are at most as large at least `q`?"]),
    ("Write `recursive(history, model, lags, h)`: `model` is a function that takes a list `[value lags[0] days ago, value lags[1] days ago, ...]` and predicts the next value. Return the list of the next `h` forecasts. Don't change `history`.",
     "def recursive(history, model, lags, h):\n    # TODO\n    pass\n\nprint(recursive([1, 1], lambda x: x[0] + x[1], [1, 2], 5))",
     "def recursive(history, model, lags, h):\n    values = list(history)\n    for _ in range(h):\n        values.append(model([values[-k] for k in lags]))\n    return values[len(history):]\n\nprint(recursive([1, 1], lambda x: x[0] + x[1], [1, 2], 5))",
     "_h = [1, 1]\n_r = recursive(_h, lambda x: x[0] + x[1], [1, 2], 5)\nassert _r is not None, 'nothing is returned yet'\nassert _r == [2, 3, 5, 8, 13], 'each forecast becomes an input of the next one'\nassert _h == [1, 1], 'work with a copy'\nassert recursive([5, 6, 7], lambda x: x[0], [3], 7) == [5, 6, 7, 5, 6, 7, 5], 'the seasonal naive forecast'\nassert recursive([10, 20], lambda x: x[0] - x[1], [2, 1], 2) == [-10, 30]",
     ["Copy the history with `list(history)` and append the forecasts to it.", "The value k days ago is `values[-k]`."]),
]), concepts([
    ("Holt–Winters with a large beta has the smallest error for tomorrow. Why can it still be the worst one for four weeks ahead?", ["It forgets the season", "It needs more data", "It takes every coincidence for a new trend, and extends it for four weeks", "Beta only acts on Saturdays"], 2, "A small mistake in the trend is multiplied by 28. For long distances, small values of beta or a damped trend are safer."),
    ("A model always returns the last known share price. On a chart, the forecast looks nearly identical to the real curve, only shifted by one day. Is it a good model?", ["No: it's the naive forecast, and the similarity on the chart means nothing", "Yes, because the curves are nearly the same", "Yes, if the price rises", "No, because it needs more layers"], 0, "This trick appears in countless articles about neural networks and share prices. Calculate the MASE: it's 1."),
    ("In a backtest, your 80% ranges contained the truth in 80% of the cases. In the first month of operation, it's only 55%. What's the most probable reason?", ["Chance", "The ranges must always be doubled", "80% is impossible", "The world has changed, so the old errors no longer describe the new ones"], 3, "Ranges from past errors assume that the future errs like the past. If the hit rate falls clearly, that's one of the best alarm signals. (More about it in B7.6.)"),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which statements are true? Select all.", [0, 2, 4], "A MASE of 1.2 is worse than copying. And the MA part of ARIMA is a regression on past *mistakes*, not a mean over a window.", {"options": ["Simple exponential smoothing predicts the same value for all future days", "A MASE of 1.2 means 20% better than naive", "A recursive forecast uses its own forecasts as inputs", "The MA part of ARIMA takes the mean of the last 7 days", "For q = 0.5, the pinball loss leads to the median"]}),
    ("numerical", "Numerical", r"The level is 40 and $\alpha = 0.2$. The new value is 55. What's the new level?", "43", r"$40 + 0.2 \cdot 15 = 43$.", {"tolerance": 0.001}),
    ("true-false", "Theory", "An 80% range that contained the truth on every one of the last 200 days is a very good 80% range.", 1, "False: it's much too wide. In about 40 of the 200 cases, the truth should have been outside.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", "Too few costs 45 rupees per piece, and too many costs 5. Which quantile do you order?", "0.9", r"$\frac{45}{50} = 0.9$.", {"tolerance": 0.001}),
    ("mcq", "Intuition", "Why is the mean of the last four Mondays often better than the last Monday alone?", 3, "The random part of four days is only half as large in the mean. Only if the level changes quickly is the most recent value better.", {"options": ["Because four is an even number", "Because older data are always better", "Because it contains the trend", "Because the random deviations partly cancel each other out"]}),
    ("numerical", "Numerical", "Level 100, trend +4, season of the target day +12. What's the Holt–Winters forecast for 3 days ahead?", "124", r"$100 + 3 \cdot 4 + 12 = 124$.", {"tolerance": 0.001}),
    ("debugging", "Coding", "The range is meant to hold for 14 days ahead. What's wrong?", 1, "The errors were measured for a distance of *one* day. For 14 days, you need the errors of forecasts that really looked 14 days ahead.", {"code": "errors = [y[t] - forecast(y[:t], h=1) for t in range(200, 300)]\nlow, high = np.quantile(errors, [0.1, 0.9])\nprediction = forecast(y, h=14)\ninterval = (prediction + low, prediction + high)",
        "options": ["`[0.1, 0.9]` gives a 90% range", "The errors belong to a distance of 1 day, not 14", "The errors must be positive", "`y[:t]` contains the future"]}),
    ("interpretation", "Practical", "For tomorrow: model A 6 cups of error, model B 7. For four weeks ahead: A 25, B 11, seasonal naive 12. The forecast is for the monthly staff plan. What do you choose?", 2, "Only the distance that you need counts. And B is hardly better than copying, so look at whether the effort is worth it.", {"options": ["A, because it's better for tomorrow", "The mean of all the errors decides: A", "B, but its lead over the naive forecast is small", "Neither: 11 cups are too many"]}),
    ("ordering", "Practical", "Order the steps from the question to the order quantity.", [1, 3, 0, 2], "The costs only come at the end. The forecast itself doesn't know anything about them.", {"items": ["Collect the errors of the backtest for exactly this distance", "Clarify: which decision, and how far ahead?", "Calculate the quantile from the costs, and add the matching error to the forecast", "Compare methods in a walk-forward test, against the naive ones"]}),
    ("interview", "Intuition", "An interviewer asks: *\"How would you predict next month's demand for our products?\"* Write your answer, then tick the points you covered.",
     ["First the questions: which decision, which distance, what do too much and too little cost, and is sold-out demand visible in the data?", "Seasonal naive as the opponent, then exponential smoothing or boosting with lags for all the products, tested by walking forward for exactly this horizon", "Ranges or quantiles instead of a single number, with the errors per distance, and checks per product group instead of only on average"], "The sentence that impresses: \"I'd first check whether we can beat last year's month.\"", {}),
])

STARTER = '''import numpy as np


def seasonal_naive(y, h, period=1):
    # TODO: the last "period" values, repeated until there are h of them. (period = 1: same as yesterday)
    pass


def mase(truth, forecast, y, period=1):
    # TODO: mean absolute error of the forecast, divided by the mean of |y[t] - y[t - period]| in the training data y
    pass


def smooth(y, alpha):
    # TODO: simple exponential smoothing, starting with the first value. Return the last level.
    pass


def holt_winters(y, h, alpha, beta, gamma, period):
    # TODO: start:  level = mean of the first period
    #               trend = (mean of the second period - level) / period
    #               season = the first period minus the level
    # Then for each day t from "period" on (use the OLD level and the OLD trend on the right-hand side):
    #   level  = alpha * (y[t] - season of this day one period ago) + (1 - alpha) * (level + trend)
    #   trend  = beta * (new level - old level) + (1 - beta) * trend
    #   season = gamma * (y[t] - new level) + (1 - gamma) * season one period ago
    # Return the h forecasts: level + k * trend + the latest season of that day, for k = 1, ..., h
    pass


def backtest_errors(y, method, first, h, step=1):
    # TODO: for each start s = first, first + step, ... (as long as h true values follow):
    # truth minus method(y[:s], h). One row per start, one column per distance.
    pass


def interval(forecast, errors, coverage):
    # TODO: (lower, upper): the forecast plus the quantiles of the errors, separately for each column.
    # coverage = 0.8 means: 10% on each side outside
    pass


def pinball(truth, forecast, q):
    # TODO: the mean of q * d if d = truth - forecast is positive, and (1 - q) * |d| otherwise
    pass


# ---- the demo ----
rng = np.random.default_rng(0)
n, week = 364, np.array([0, -8, -4, 2, 10, 30, -30])
rest = np.zeros(n)
for i in range(1, n):
    rest[i] = 0.6 * rest[i - 1] + 8 * rng.normal()
cups = 120 + 0.15 * np.arange(n) + week[np.arange(n) % 7] + rest
past, future = cups[:336], cups[336:]

methods = {"same as yesterday": lambda y, h: seasonal_naive(y, h), "same day last week": lambda y, h: seasonal_naive(y, h, 7),
           "calm Holt-Winters": lambda y, h: holt_winters(y, h, 0.1, 0.02, 0.1, 7), "nervous Holt-Winters": lambda y, h: holt_winters(y, h, 0.5, 0.1, 0.1, 7)}
if backtest_errors(cups, lambda y, h: np.zeros(h), 300, 28) is not None and holt_winters(past, 28, 0.1, 0.02, 0.1, 7) is not None and seasonal_naive(past, 3) is not None:
    print("average error in cups      tomorrow   week 1   week 4")
    for name, f in methods.items():
        e = np.abs(backtest_errors(past, f, 140, 28, 7))
        print(f"{name:<25} {e[:, 0].mean():>9.1f} {e[:, :7].mean():>8.1f} {e[:, 21:].mean():>8.1f}")
    calm = methods["calm Holt-Winters"]
    middle, errors = calm(past, 28), backtest_errors(past, calm, 140, 28)
    if interval(middle, errors, 0.8) is not None:
        low, high = interval(middle, errors, 0.8)
        print(f"80% range: {np.mean((future >= low) & (future <= high)):.0%} of the last 28 days inside, width {np.mean(high - low):.0f} cups")
        order = middle + np.quantile(errors, 0.8, axis=0)              # too few: 8 rupees, too many: 2 rupees
        for name, amount in (("order the forecast", middle), ("order the 80% quantile", order)):
            print(f"{name:<25} {10 * pinball(future, amount, 0.8):.1f} rupees lost per day")
'''
M1 = """import numpy as np
_s = seasonal_naive([5, 6, 7, 8], 5, 3)
assert _s is not None, 'seasonal_naive returns nothing yet'
assert list(_s) == [6, 7, 8, 6, 7] and list(seasonal_naive([5, 6, 7, 8], 3)) == [8, 8, 8]
assert list(seasonal_naive([1, 2, 3, 4], 2, 3)) == [2, 3]
_m = mase([16, 23, 13], [15, 24, 14], [10, 20, 12, 14, 22, 12], 3)
assert _m is not None, 'mase returns nothing yet'
assert np.isclose(_m, 0.5)
assert np.isclose(mase([10, 0], [0, 0], [1, 2, 4]), 5 / 1.5), 'period 1: differences between neighbours'
_l = smooth([100, 110, 90], 0.5)
assert _l is not None, 'smooth returns nothing yet'
assert np.isclose(_l, 97.5) and np.isclose(smooth([10, 20, 30], 1), 30) and np.isclose(smooth([10, 20, 30], 0), 10)
assert np.isclose(smooth([200, 230, 193], 0.1), 202)"""
M2 = """import numpy as np
_t = np.arange(30)
_y = 50 + 2 * _t + np.tile([5, -8, 3], 10)
_f = holt_winters(_y, 7, 0.3, 0.2, 0.1, 3)
assert _f is not None, 'holt_winters returns nothing yet'
assert len(_f) == 7 and np.abs(_f - (50 + 2 * np.arange(30, 37) + np.tile([5, -8, 3], 3)[:7])).max() < 1.5, 'a clean trend with a clean season'
assert np.allclose(holt_winters(np.tile([1.0, 4, 7], 4), 4, 0.5, 0.5, 0.5, 3), [1, 4, 7, 1])
assert np.allclose(holt_winters(np.array([0.0, 10, 2, 12, 9]), 3, 0.5, 0.25, 0.2, 2), [17.806640625, 10.26265625, 21.285546875]), 'one step by hand: new level first, then the trend, then the season'"""
M3 = """import numpy as np
_y = np.arange(20.0)
_e = backtest_errors(_y, lambda y, h: np.full(h, y[-1]), 10, 3, 2)
assert _e is not None, 'backtest_errors returns nothing yet'
assert np.shape(_e) == (4, 3) and np.allclose(_e, [[1, 2, 3]] * 4), 'truth minus forecast; starts at 10, 12, 14, 16'
assert np.shape(backtest_errors(_y, lambda y, h: np.zeros(h), 17, 3)) == (1, 3), 'the last possible start counts, too'
_seen = []
backtest_errors(_y, lambda y, h: _seen.append(len(y)) or np.zeros(h), 10, 5, 5)
assert _seen == [10, 15], 'the method may only see the past'
_r = np.column_stack([np.arange(101.0), 10 * np.arange(101.0)])
_i = interval(np.array([1000.0, 0.0]), _r, 0.8)
assert _i is not None, 'interval returns nothing yet'
assert np.allclose(_i[0], [1010, 100]) and np.allclose(_i[1], [1090, 900]), 'each distance has its own limits'
_p = pinball([156, 146], [151, 151], 0.8)
assert _p is not None, 'pinball returns nothing yet'
assert np.isclose(_p, 2.5) and np.isclose(pinball([10], [0], 0.3), 3) and np.isclose(pinball([0], [10], 0.3), 7)"""

write_chapter(MODULE, "ap-forecasting", SLUG, "Forecasting", [
    ("naive forecast", "A forecast without any learning, for example: same as yesterday, or same day last week. The opponent for every model."),
    ("MASE", "Error of the forecast divided by the error of the naive forecast. Below 1 means better than copying.", r"\frac{\text{MAE}}{\text{naive MAE}}"),
    ("exponential smoothing", "The new level is the old one plus a part of the mistake. Recent days count most.", r"\ell_t = \ell_{t-1} + \alpha\,(y_t - \ell_{t-1})"),
    ("Holt–Winters", "Exponential smoothing with three memories: level, trend and season."),
    ("ARIMA", "Regression on past values (AR) and past mistakes (MA) of a differenced series (I)."),
    ("recursive forecast", "One model predicts step by step, and uses its own forecasts as inputs."),
    ("direct forecast", "A separate model for each distance, without feeding back forecasts."),
    ("prediction interval", "A range in which the future value lies with a given probability."),
    ("pinball loss", "A crooked ruler for quantile forecasts: too low costs q per unit, and too high costs 1 - q."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, """
**Meena's milk order.** Build the opponents, the classic methods, and a range that keeps its promise. At the end, you'll see in rupees what the range is worth.

1. `seasonal_naive`, `mase` and `smooth`: the simple ones that everybody has to beat.
2. `holt_winters`: level, trend and season. Take care with the order: which values are old, and which are new?
3. `backtest_errors`, `interval` and `pinball`: from errors to ranges, and from ranges to decisions.

Then read the output. Which method would you choose for tomorrow, and which one for the fourth week? How much does Meena save per day if she orders the 80% quantile instead of the forecast itself? Change the costs in the last lines so that too much is expensive (quantile 0.2). Is the forecast itself then a good order?""", STARTER, [
    ("The opponents", "Copying, comparing, smoothing.", M1), ("Three memories", "Holt–Winters.", M2), ("From errors to decisions", "Backtest, range and the crooked ruler.", M3)]))
