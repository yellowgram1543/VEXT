"""
Generates B7.5 "ML System Design: From a Wish to a Running System" (in our own words).

Run from the repo root:
    python3 scripts/content/applied-ml/b7_5_system_design.py
Check with scripts/content/verify_chapter.py.
"""
import heapq
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from chapter_kit import *  # noqa: E402,F403

import numpy as np

MODULE, SLUG = "applied-ml", "05-ml-system-design"

# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
assert 10000 * 0.05 * 40 == 20000 and near(10000 * 0.05 * 0.6 * 0.5 * 40, 6000) and near(10000 * 0.95 * 0.05 * 5, 2375)
assert near(1 - 0.99 ** 100, 0.63) and near(1 - 0.999 ** 100, 0.095, 0.001) and near(20 / (1 - 0.95), 400) and near(20 / (1 - 0.8), 100)
assert near(10 ** 6 * 0.02 / 3600, 5.6, 0.05) and near(20000 * 5 / 1000, 100)


def z(a, n, b, m):
    p = (a + b) / (n + m)
    return (b / m - a / n) / math.sqrt(p * (1 - p) * (1 / n + 1 / m))


assert near(z(100, 10000, 8, 500), 1.30) and near(z(100, 10000, 80, 5000), 3.18)

# ---------------------------------------------------------------------------
# Real experiments
# ---------------------------------------------------------------------------


def queue(arrivals, service, servers):
    free, out = [0.0] * servers, []
    for t, d in zip(arrivals, service):
        start = max(t, heapq.heappop(free))
        heapq.heappush(free, start + d)
        out.append(start + d - t)
    return np.array(out)


QUEUE = []
for load in (0.5, 0.8, 0.9, 0.95):
    r, n = np.random.default_rng(0), 400000
    a, work = r.exponential(20 / load, n).cumsum(), r.exponential(20, n)
    lat = queue(a, work, 1)
    QUEUE.append([f"{load:.0%}", f"{np.median(lat):.0f} ms", f"{lat.mean():.0f} ms", f"{np.percentile(lat, 99):.0f} ms"])
    assert abs(lat.mean() / (20 / (1 - load)) - 1) < 0.06
print(*QUEUE, sep="\n")


def loop(explore, seed, n=20000):
    """10 snacks. Nine are ordered by 5% of the people who see them, and one by 8%. The app shows what has worked so far."""
    r = np.random.default_rng(seed)
    p = np.array([0.05] * 9 + [0.08])
    r.shuffle(p)
    show, click = np.full(10, 20.0), None
    click, total = r.binomial(20, p).astype(float), 0
    for _ in range(n):
        k = r.integers(10) if r.random() < explore else int(np.argmax(click / show))
        c = r.random() < p[k]
        show[k] += 1
        click[k] += c
        total += c
    return np.argmax(click / show) == p.argmax(), total / n


LOOP = []
for e in (0, 0.05, 0.1):
    v = np.mean([loop(e, s) for s in range(60)], 0)
    LOOP.append([f"{e:.0%}", f"{100 * v[0]:.0f}%", f"{100 * v[1]:.1f}%"])
print(*LOOP, sep="\n")

_f = {k: [] for k in (20, 100, 500, 2000)}
for s in range(20):
    r = np.random.default_rng(s)
    U, I, W = r.normal(size=(50, 16)), r.normal(size=(20000, 16)), r.normal(size=(16, 16)) * 0.12
    cheap = U @ I.T
    exact = cheap + 0.9 * (np.tanh(U @ W) @ (I ** 2 - 1).T)
    top = np.argpartition(-exact, 10, 1)[:, :10]
    for k in _f:
        c = np.argpartition(-cheap, k, 1)[:, :k]
        _f[k].append(np.mean([len(set(x) & set(y)) / 10 for x, y in zip(c, top)]))
FUNNEL = {k: round(100 * float(np.mean(v))) for k, v in _f.items()}
print("funnel", FUNNEL)

TRACE = """per_second = 300
seconds = 0.04
busy = per_second * seconds
load = 0.6
servers = round(busy / load)"""

CODE_QUEUE = """import numpy as np
import heapq

def queue(arrivals, service, servers):                  # who comes first is served first
    free, latency = [0.0] * servers, []                 # when is each server free again?
    for t, work in zip(arrivals, service):
        start = max(t, heapq.heappop(free))
        heapq.heappush(free, start + work)
        latency.append(start + work - t)                # waiting + work
    return np.array(latency)

rng = np.random.default_rng(0)
work = rng.exponential(20, 40000)                       # 20 ms on average
print('one server, 20 ms of work per request')
print('load    half wait less than   1% wait longer than')
p99 = {}
for load in (0.5, 0.8, 0.9, 0.95):
    t = queue(rng.exponential(20 / load, 40000).cumsum(), work, 1)
    p99[load] = np.percentile(t, 99)
    print(f'{load:.0%} {np.median(t):>18.0f} ms {np.percentile(t, 99):>18.0f} ms')
four = queue(rng.exponential(5 / 0.9, 40000).cumsum(), work, 4)
print(f'load 90%, slowest 1%: one server {p99[0.9]:.0f} ms, four servers (and four times the requests) with one common queue {np.percentile(four, 99):.0f} ms')"""

CODE_LOOP = """import numpy as np

def run(explore, seed, n=8000):
    rng = np.random.default_rng(seed)
    truth = np.array([0.05] * 9 + [0.10])               # nine ordinary snacks, and a wonderful one
    shown, orders = np.full(10, 20.0), rng.binomial(20, truth).astype(float)
    for _ in range(n):
        if rng.random() < explore:
            k = rng.integers(10)                        # show something random
        else:
            k = np.argmax(orders / shown)               # show what has worked best so far
        shown[k] += 1
        orders[k] += rng.random() < truth[k]
    return np.argmax(orders / shown) == 9, shown[9] / shown.sum()

print('random share   best snack found   share of its displays')
for explore in (0, 0.02, 0.1):
    found, share = np.mean([run(explore, s) for s in range(30)], axis=0)
    print(f'{explore:>10.0%} {found:>16.0%} {share:>20.0%}')"""

CODE_LIB = """import time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
X = rng.normal(size=(6000, 10))
score = 1.2 * X[:, 0] + 1.5 * X[:, 1] * (X[:, 2] > 0) - 2.5
late = rng.random(6000) < 1 / (1 + np.exp(-score))      # is the delivery late?
train, valid, test = slice(0, 3000), slice(3000, 4500), slice(4500, None)
FALSE_ALARM, MISSED = 5, 40                             # rupees

def cost(y, alarm):
    return (FALSE_ALARM * (alarm & ~y).sum() + MISSED * (~alarm & y).sum()) / len(y)

print(f'share of late deliveries: {late.mean():.0%}')
print(f"never warn: {cost(late[test], np.zeros(1500, bool)):.2f} rupees per order,  always warn: {cost(late[test], np.ones(1500, bool)):.2f}")
for name, model in (('logistic regression', LogisticRegression()), ('boosting', HistGradientBoostingClassifier(random_state=0, max_iter=60))):
    model.fit(X[train], late[train])
    p = model.predict_proba(X[valid])[:, 1]
    grid = np.linspace(0, 1, 101)
    t = grid[np.argmin([cost(late[valid], p >= g) for g in grid])]          # the threshold comes from the COSTS
    start = time.perf_counter()
    for i in range(30):
        model.predict_proba(X[4500 + i:4501 + i])                           # one request at a time, as in real life
    ms = (time.perf_counter() - start) / 30 * 1000
    print(f'{name:<20} threshold {t:.2f}: {cost(late[test], model.predict_proba(X[test])[:, 1] >= t):.2f} rupees per order  (one answer under 50 ms: {ms < 50})')"""

UNDERSTAND = [
    story("The Model That Nobody Used", r"""Meena's stall has joined a delivery service in the city. The helper is now allowed to work there two days a week, and he's proud.

"I've built a model that predicts whether a delivery will be late," he tells them. "91% accuracy! And do you know what happened? Nothing. It's been lying on a computer for three months."

"What was it supposed to do?" asks Meena.

"Predict whether a delivery will be late."

"And then?"

Silence.

"If it knows that a delivery will be late," she goes on, "does somebody call the customer? Does a second driver set off? Does he get a free samosa?"

"Nobody asked me that."

"And how long does it take to answer?"

"Four seconds. Oh, and it needs the traffic data, and they only come in the evening."

The niece puts her arm around his shoulders. "You've built an excellent engine," she says. "But nobody has built a car around it." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
In B6.6, you took a project from start to finish in a notebook. But a model is only a small part of a product. This chapter is about everything around it. It's also the subject of a whole round in many job interviews. Five parts:

1. **From a wish to a task:** what exactly is predicted, and who does what with it?
2. **Measuring on four levels:** from rupees down to the loss.
3. **The shape of the system:** calculate in advance or live? One model or a funnel?
4. **Fast enough, cheap enough:** calculate on the back of an envelope.
5. **Going live without an accident,** and the circle in which the system feeds itself.

You need the classification metrics (B1.6) and A/B tests (A5.10). A good place for a break is after part 3."""),
    callout("u-frame", "definition", "Part 1: From a wish to a task", r"""
Nobody comes to you and says: "Please minimize the cross-entropy." They say: "We want happier customers." **[[Framing]]** means turning such a wish into a precise task. Seven questions, always in this order:

1. **Decision.** Which action changes because of the prediction? (No action: no project.)
2. **Do we need ML?** Would a rule be enough, such as "distance above 5 km and rain"?
3. **Target.** What exactly is $y$? Can it be measured, and when?
4. **Unit.** One row = one order? One customer? One hour?
5. **Moment.** When is the prediction made, and what's known then?
6. **Mistakes.** What does each kind of mistake cost?
7. **Opponent.** What's done today, without a model?

Only then do you think about models. In an interview, too!"""),
    worked("u-we-frame", "The late delivery, framed properly", [
        ("The decision", r"If a delivery will probably be late, the customer immediately gets an honest message and a small voucher (5 rupees)."),
        ("Without ML?", r"The rule \"more than 5 km and rain\" finds 30% of the late ones. That's our opponent."),
        ("The target", r"$y = 1$ if the food arrives more than 10 minutes after the promised time. We know that an hour later: wonderful, fast labels."),
        ("The moment", r"When the customer presses *order*. The traffic *now* is known, but not the traffic in 20 minutes. And the name of the driver isn't known yet!"),
        ("The mistakes", r"A late delivery without a warning: on average, 40 rupees (annoyance, refund, lost customers). A false warning: 5 rupees for the voucher.")],
        "The helper's traffic data only come in the evening. With question 5, he would have noticed that on the first day, and not after three months."),
    worked("u-we-value", "Is it worth it at all?", [
        ("The upper limit", r"10,000 orders per day, 5% of them late, 40 rupees each: $10{,}000 \cdot 0.05 \cdot 40 = 20{,}000$ rupees per day. Not even a *perfect* model can save more."),
        ("A realistic model", r"It finds 60% of the late ones. A warning only prevents half of the damage: $500 \cdot 0.6 \cdot 0.5 \cdot 40 = 6{,}000$ rupees."),
        ("The false alarms", r"It warns 5% of the punctual ones: $9{,}500 \cdot 0.05 \cdot 5 = 2{,}375$ rupees."),
        ("The profit", r"$6{,}000 - 2{,}375 = 3{,}625$ rupees per day."),
        ("And the other side", r"Servers, data, and above all people who look after it. If that costs more than 3,625 per day, the best decision is: don't build it.")],
        "This calculation takes ten minutes and saves whole years. Do it before you load the first row of data."),
    callout("u-proxy", "warning", "You get what you measure", r"""
Often, you can't measure what you really want. "Satisfied" isn't in any table. So you take a *stand-in* (a **[[proxy]]**): clicks, stars, minutes in the app. The model then optimizes exactly this stand-in, without any mercy:

- **Clicks:** the headlines become louder and louder.
- **Minutes watched:** the videos get longer, and more extreme.
- **Calls answered per hour:** the employees hang up quickly.

(*When a measure becomes a target, it ceases to be a good measure*: Goodhart's law.)

What helps: choose the stand-in as close to the real goal as possible (ordered *and* not returned), and watch a second number that must not get worse. That's the next part."""),

    callout("u-levels", "definition", "Part 2: Measuring on four levels", r"""
One number is never enough. A good plan has four levels, and you can say for each of them how it's connected with the one above:

1. **Business:** profit per day, customers who come back. That's the real goal. Slow and noisy.
2. **Product (*online*):** complaints about late deliveries, orders per visit. Measured with real users, in an A/B test.
3. **Model (*offline*):** precision, recall, PR-AUC (B1.6), measured on old data. Fast and cheap: you can try out 50 variants per day.
4. **[[Guardrail]]s:** things that must not get worse. Response time, the share of vouchers, fairness between districts.

You *develop* with level 3, you *decide* with level 2, and you're *paid* for level 1. The guardrails are allowed to stop everything."""),
    compare("u-table-levels", "The same project on four levels", ["Level", "Example", "How fast?", "Who asks for it?"], [
        ["Business", "3,625 rupees more per day", "months", "the boss"], ["Product", "20% fewer complaints", "two weeks (A/B)", "the product team"], ["Model", "60% recall with 5% false alarms", "minutes", "you"], ["Guardrail", "answer in under 100 ms", "at once", "everybody, if it breaks"]]),
    worked("u-we-threshold", "From the costs to the threshold", [
        ("The question", r"The model says: 15% risk of a delay. Warn or not?"),
        ("If we warn", r"In 85% of the cases, for nothing: $0.85 \cdot 5 = 4.25$ rupees."),
        ("If we don't", r"In 15% of the cases, it goes wrong: $0.15 \cdot 40 = 6$ rupees. So warn!"),
        ("Where's the limit?", r"Where both are the same: $(1 - p) \cdot 5 = p \cdot 40$, so $p = \frac{5}{5 + 40} \approx 0.11$."),
        ("In general", r"$t = \frac{c_{\text{false alarm}}}{c_{\text{false alarm}} + c_{\text{missed}}}$. This only holds if the probabilities are honest (*calibrated*, B1.6).")],
        "The threshold 0.5 is nearly always wrong. It only fits if both mistakes cost exactly the same."),

    viz("u-viz-threshold", "Warn or not?", "function-plot", {
        "x": {"min": 0, "max": 1, "label": "probability of a delay"}, "y": {"min": 0, "max": 40, "label": "expected cost in rupees"},
        "params": [{"name": "a", "min": 1, "max": 40, "step": 1, "value": 5, "label": "false alarm costs"}, {"name": "m", "min": 5, "max": 80, "step": 1, "value": 40, "label": "missed case costs"}],
        "functions": [{"expr": "(1-x)*a", "label": "if we warn", "color": BLUE}, {"expr": "x*m", "label": "if we don't", "color": ORANGE}],
        "points": [{"x": "a/(a+m)", "y": "a*m/(a+m)", "label": "threshold", "color": PURPLE}],
        "instructions": "To the left of the point, it's cheaper to stay silent, and to the right, it's cheaper to warn. Make the false alarm more expensive: the point moves to the right. It only lies at 0.5 if both cost the same."}),
    callout("u-shape", "definition", "Part 3: Calculate in advance, or live?", r"""
There are two basic shapes:

**[[Batch prediction]]:** calculate everything once per night, and put the answers into a table. When somebody asks, you only look them up.
*Good:* very fast, simple, cheap. If something goes wrong at night, yesterday's answers are still there.
*Bad:* knows nothing about today. And you calculate for a lot of people who don't come at all.

**[[Online prediction]]:** calculate at the moment when somebody asks.
*Good:* knows the last click, the current traffic, new customers.
*Bad:* has to be fast at every moment, and must never fail.

**The rule:** take batch, unless the answer depends on something that happens *within the day*. Often, the mixture is best: the expensive part (what does this customer like?) at night, and the small rest (what's the weather like now?) live."""),
    worked("u-we-batch", "Which shape?", [
        ("Newsletter with three suggestions", r"Batch. It's sent at 7 in the morning anyway."),
        ("Is this payment fraud?", r"Online. The important facts are only a few seconds old: *third payment in two minutes, from another country*."),
        ("Will this customer leave us next month?", r"Batch, once a week. The answer changes slowly."),
        ("The late delivery", r"Online: traffic and orders change every minute."),
        ("Count for the batch", r"1 million users, 20 ms each: $20{,}000$ seconds, so $5.6$ hours on one machine. 100 suggestions for each, 8 bytes: $800$ megabytes. No problem at all.")],
        "Whoever suggests an online system for the newsletter has made the project ten times as difficult, and hasn't made anyone happier."),
    callout("u-funnel", "definition", "The funnel", r"""
The delivery app has 20,000 dishes, and shall show the 10 best ones for you. The good model needs 5 ms per dish. For all of them, that would be 100 seconds. Nobody waits that long.

The solution that nearly all large systems use (search, videos, shops, adverts) is a **[[funnel]]**:

1. **Find candidates:** a cheap model makes 500 out of 20,000. It only needs to be *roughly* right, but it mustn't lose the good ones. (So look at its *recall*.) Often it's a neighbour search among vectors.
2. **Rank:** the good, expensive model looks at only these 500. Here, the order counts.
3. **Rules:** the restaurant is closed, already ordered yesterday, not five pizzas in a row.

And everything around it stays simple: if step 2 fails, you show the result of step 1. If step 1 fails, too: the most popular dishes in the city."""),
    viz("u-viz-funnel", "From 20,000 dishes to 10", "pipeline", {"orientation": "horizontal", "steps": [
        {"id": "s1", "label": "20,000 dishes", "type": "data", "status": "active", "description": "everything that can be ordered in the city"},
        {"id": "s2", "label": "Candidates", "type": "model", "status": "active", "description": "cheap and rough: 500 are left. Don't lose anything good!"},
        {"id": "s3", "label": "Ranking", "type": "model", "status": "active", "description": "expensive and precise: which ones really fit?"},
        {"id": "s4", "label": "Rules", "type": "transform", "status": "active", "description": "closed, sold out, too much of the same. 10 are left."}]}),
    compare("u-table-funnel", "How many of the truly best 10 survive the first stage? (20,000 dishes, a rough first model)", ["Candidates"] + [f"{k:,}" for k in FUNNEL], [["best 10 still there"] + [f"{v}%" for v in FUNNEL.values()], ["work for the good model"] + [f"{100 * k / 20000:.1f}%" for k in FUNNEL]]),
    predict("u-prediction-funnel", rf"Look at the table: with 100 candidates, {FUNNEL[100]}% of the best 10 survive. You now replace the model for the *ranking* (stage 2) with a perfect one. How many of the truly best 10 will the user see at most?", ["100%, since the ranking is perfect", f"{FUNNEL[100]}%", "50%", f"{FUNNEL[500]}%"], 1,
        "What the first stage has lost, no later one can bring back. So before you improve the ranking, measure the recall of the candidates. Often, the first stage is the real bottleneck."),

    callout("u-latency", "definition", "Part 4: Fast enough?", r"""
**[[Latency]]** is the time that somebody waits for the answer. Never look at the mean, but at the *slow* ones: **p50** is the time that half of the requests stay under, and **p99** the one that 99% stay under.

Why are the slowest 1% so important? One page often needs many answers. If a page asks 100 services, and each one is slow in only 1% of the cases, then the page is slow with the probability $1 - 0.99^{100} \approx 63\%$!

Three rules for the back of an envelope:

- **Little's law:** *simultaneously busy = requests per second × seconds per request.* 300 per second with 40 ms each: $300 \cdot 0.04 = 12$ are being worked on at any time. So you need at least 12 workers.
- **The queue:** with a load of $\rho$, a request takes on average $\frac{\text{working time}}{1 - \rho}$.
- **So plan for a load of 60 to 70%,** and not for 95%."""),
    viz("u-viz-tail", "One slow service is enough", "function-plot", {
        "x": {"min": 1, "max": 200, "label": "services per page"}, "y": {"min": 0, "max": 1, "label": "share of slow pages"},
        "params": [{"name": "p", "min": 0.001, "max": 0.05, "step": 0.001, "value": 0.01, "label": "a single one is slow"}],
        "functions": [{"expr": "1-(1-p)^x", "label": "at least one is slow", "color": PURPLE}],
        "points": [{"x": "100", "y": "1-(1-p)^100", "label": "100 services", "color": ORANGE}],
        "instructions": "At 1%, 63% of the pages with 100 services are slow. Pull it to 0.1%: still nearly 10%. That's why large companies fight for every single slow request."}),
    viz("u-viz-queue", "Why you don't run a server at 95%", "function-plot", {
        "x": {"min": 0, "max": 0.98, "label": "load"}, "y": {"min": 0, "max": 600, "label": "waiting + working, in ms"},
        "params": [{"name": "s", "min": 5, "max": 60, "step": 1, "value": 20, "label": "work per request (ms)"}],
        "functions": [{"expr": "s/(1-x)", "label": "mean", "color": PURPLE}, {"expr": "4.6*s/(1-x)", "label": "slowest 1%", "color": ORANGE}],
        "points": [{"x": "0.8", "y": "s/(1-0.8)", "label": "80% load", "color": PURPLE}],
        "instructions": "From 50% to 80%, nothing much seems to happen. Then the curve explodes. With a load of 95%, a single unlucky minute is enough, and everybody waits. (One server, random arrivals.)"}),
    compare("u-table-queue", "Simulated: one server, 20 ms of work per request, random arrivals", ["Load", "p50", "Mean", "p99"], QUEUE),
    worked("u-we-queue", "Reading the table", [
        ("Half busy", rf"At 50%, the mean is {QUEUE[0][2]}: $\frac{{20}}{{1 - 0.5}}$. So half of the time is already spent waiting!"),
        ("Nearly full", rf"At 95%: {QUEUE[3][2]} on average, and 1% wait longer than {QUEUE[3][3]}. The *work* has stayed at 20 ms."),
        ("Why?", r"Requests don't come evenly. Sometimes there are five at once. With a lot of free time, the server catches up quickly. Without any, the jam never disappears."),
        ("What helps?", r"More servers *with one common queue*, a smaller model, a cache for frequent questions, or answering several requests together."),
        ("And if it still gets too slow?", r"A deadline: if the model hasn't answered after 80 ms, the simple rule answers.")],
        "\"The model needs 20 ms\" and \"the user waits 20 ms\" are two completely different sentences."),
    quick("u-qc-little", "Your service gets 500 requests per second. Each one needs 0.06 seconds of work. How many are being worked on simultaneously, on average?", "30", r"Little's law: $500 \cdot 0.06 = 30$. With a load of 60%, you'd plan for 50 workers."),

    callout("u-rollout", "definition", "Part 5: Going live without an accident", r"""
A new model is never switched on for everybody at once. The usual staircase:

1. **[[Shadow mode]]:** the new model gets all the real requests, but its answers are only *written down*. Nobody sees them. You check: is it fast enough? Are the inputs right? How often does it contradict the old one?
2. **[[Canary release]]:** 1 to 5% of the users get the new one. (Miners used to take canaries with them: if there was gas, the bird fell over first.) You only watch the guardrails here.
3. **A/B test:** 50:50, until you know whether it's *better* (A5.10).
4. **Everybody.** And the old model stays ready: one switch, and it's back (*rollback*).

Each user must always get into the same group. For this, you don't roll dice, but calculate a *hash* from the user number: random-looking, but always the same."""),
    worked("u-we-canary", "Stop or go on?", [
        ("The guardrail", r"The share of failed orders. Old: $100$ of $10{,}000$, so $1\%$."),
        ("After one hour", r"New: $8$ of $500$, so $1.6\%$. 60% more! Panic?"),
        ("Calculate", r"Together: $\frac{108}{10{,}500} = 1.03\%$. The standard error of the difference is about $0.46$ percentage points. $z = \frac{0.6}{0.46} \approx 1.3$. That can be chance. Wait."),
        ("After ten hours", r"$80$ of $5{,}000$, again $1.6\%$. Now $z \approx 3.2$. That's no longer chance."),
        ("The decision", r"Roll back at once. Look for the reason afterwards.")],
        "Decide the limits BEFORE you start. In the middle of the night, everybody finds a reason why this time is an exception."),
    callout("u-loop", "warning", "The circle: a system that feeds itself", r"""
A model in operation creates its own training data. The app shows a dish, *so* it's ordered, *so* the model believes that it's popular, *so* it's shown even more. This is called a **[[feedback loop]]**.

We've simulated it: 10 snacks. Nine of them are ordered by 5% of the people who see them. One is better: 8%. At first, each one is shown 20 times. After that, the app always shows the one with the best results so far."""),
    compare("u-table-loop", "20,000 displays, 60 repetitions", ["Random share", "Best snack found", "Orders per display"], LOOP),
    worked("u-we-loop", "Why does it get stuck?", [
        ("Bad luck at the start", r"After 20 displays, the best snack has on average only 1.6 orders. Often it has 0, simply by chance."),
        ("The sentence without a trial", r"Whoever has 0 is never shown again. So it can never prove that it's better."),
        ("The result", rf"Only {LOOP[0][1]} of the time does the app find the best snack."),
        ("The remedy", rf"In 5% of the cases, show something random. That costs a little each time, but the best one is found in {LOOP[1][1]} of the cases, and in total, there are *more* orders ({LOOP[1][2]} instead of {LOOP[0][2]})."),
        ("The hidden profit", r"The random displays are also the only honest data. Every later model can be trained and tested with them.")],
        "This share of trying things out is called exploration. In reinforcement learning (Part D), it becomes a subject of its own."),
    counter("u-counter", "Better offline, worse online",
        "The new model has a better AUC on the old data. So the users will be happier with it.",
        "The old data were created by the OLD model. They only contain what it had shown. If the new one suggests something that has never been shown, the old data say: no click. So the offline test always prefers models that resemble the old one. In addition, the new one may be slower, or its AUC is better in a region that nobody ever sees. In many companies, a large part of the models that won offline show no profit in the A/B test. The offline test decides what may be TRIED OUT, and not what's better."),
    fill("u-fill", "Your turn: on the back of an envelope", [
        r"A warning costs 10 rupees, and a missed case 90.",
        (r"The best threshold is $\;?$", "0.1"),
        r"The service gets 200 requests per second, with 50 ms of work each.",
        (r"Simultaneously busy: $\;?$", "10"),
        (r"With a load of at most 50%, you need $\;?$ workers", "20"),
        (r"At this load, with one server and 50 ms of work, the mean would be $\frac{50}{1 - 0.5} = \;?$ ms", "100")],
        r"$\frac{10}{100} = 0.1$, $200 \cdot 0.05 = 10$, $\frac{10}{0.5} = 20$. With many workers and one common queue, you wait even less than with the formula for a single one."),
    compare("u-table", "A plan for every design question (also in an interview)", ["Step", "Question", "Typical mistake"], [
        ["Clarify (1)", "Which decision? How many users? How fast?", "starting with the model at once"], ["Measure (2)", "Four levels, costs of the mistakes", "only naming the AUC"], ["Data (3)", "Where do labels come from, and when?", "using things that aren't known yet"],
        ["Baseline (4)", "What does a simple rule achieve?", "leaving it out"], ["Model (5)", "Simple first. A funnel for many items", "the newest thing from the internet"], ["Operation (6)", "Batch or online, latency, fallback", "\"we put it into the cloud\""], ["Afterwards (7)", "Rollout, monitoring, feedback loop", "believing that you're finished"]]),
    pitfall("u-pitfall-mean", "Our mean response time is 60 ms, so everything is fine.",
        "Behind a mean of 60 ms, 98% of the requests may take 20 ms, and 2% two seconds. And who are these 2%? Often your best customers: they have the longest history, so for them, the most has to be calculated. Always give p50, p95 and p99, and set the limit for p99."),
    pitfall("u-pitfall-complex", "For the first version, we build a deep network, with live features and daily training.",
        "Then ten things are new at the same time, and if the result is bad, you don't know which one is to blame. Build the whole path first with the simplest thing: a rule or a logistic regression, once per night, into a table. If this path works, and you measure what comes out, replace one part at a time. Very often, it then turns out that the bottleneck was somewhere else entirely."),
    deeper("u-deeper", "Tail latency, interleaving, and learning from logged decisions", r"""
**Hedged requests.** If p99 is much larger than p50, the reason is often a single machine that's busy at the moment. A trick from Google (Dean and Barroso, *The Tail at Scale*, 2013): if there's no answer after the p95 time, send the same question to a second machine, and take whichever answer comes first. This costs only 5% more requests. If the delays are independent, about $0.05 \cdot 0.05 = 0.25\%$ are still slow.

**Batching.** Graphics cards calculate 32 requests nearly as fast as one. So you collect for a few milliseconds. This raises the throughput and also the latency at a low load, but at a high load, it *lowers* it, because the queue gets shorter.

**Interleaving.** To compare two rankings, you can mix them for *each* user: one position from A, and one from B, alternately. Then you count whose suggestions are clicked. Each user is his own comparison, so the differences between people disappear, and you often need 10 to 100 times fewer users than in an A/B test.

**Learning from old logs.** Suppose that the old system showed action $a$ with the *known* probability $\pi_0(a \mid x)$. Then you can estimate how a new system $\pi$ would have done, without trying it out:

$$\hat V(\pi) = \frac1n \sum_{i=1}^{n} \frac{\pi(a_i \mid x_i)}{\pi_0(a_i \mid x_i)}\, r_i$$

(*inverse propensity scoring*). Each logged case stands for all those that were shown too rarely. The estimate is correct on average, as long as $\pi_0 > 0$ wherever $\pi > 0$. In words: only if the old system has tried *everything* at least occasionally. That's the mathematical reason for the 5% of random displays. The price is a large variance if some $\pi_0$ are tiny.

**Position bias.** What's at the top is clicked, whether it's good or not. If you learn from clicks, you have to correct that: give the model the position as a feature during training, and set it to the same value for all the candidates at prediction time."""),
    case_study(r"""**Netflix** paid out one million dollars in 2009 for a recommendation algorithm that was 10% more accurate offline. The winning mixture of over a hundred models was never put into operation as a whole: the engineers wrote that the additional accuracy didn't seem to justify the effort. In addition, the business had changed from DVDs to streaming, and with it, the question.

**Booking.com** analysed about 150 models that had gone through A/B tests (2019). One of the findings: a better offline mark and a better business result were hardly connected. And: 30% more latency cost more than half a percent of the bookings.

**YouTube** described its funnel in 2016: one network selects hundreds of videos out of millions, and a second one ranks them. The target isn't clicks but the expected watch time, because clicks had rewarded loud thumbnails.

**In the interview:** "Design a system that recommends short videos." The interviewer doesn't want to hear the name of an architecture. They want to see that you ask questions, set priorities, calculate roughly, and name the weak points of your own suggestion before they do. The seven steps from the table fill 45 minutes easily."""),
    summary(["Start with the decision that changes, not with the model. Then target, moment, costs, and opponent.",
             "Calculate the possible profit beforehand, with an upper limit for a perfect model.",
             "Measure on four levels: business, product, model, and guardrails.",
             "The threshold follows from the costs of the two mistakes.",
             "Batch if possible, online only if the answer depends on the last minutes.",
             "For many items: a funnel. What the first stage loses is lost for good.",
             "Watch p99, not the mean. And don't plan with a load above 70%.",
             "Shadow, canary, A/B, everybody. With a way back.",
             "The system creates its own data. Without a bit of chance, it gets stuck."],
            [r"t = \frac{c_{\text{false alarm}}}{c_{\text{false alarm}} + c_{\text{missed}}}", r"\text{busy} = \text{requests/s} \cdot \text{work}", r"\text{latency} \approx \frac{\text{work}}{1 - \text{load}}"]),
]

REINFORCE = ([
    trace_block("r-trace", "How many servers?", TRACE, ["300 requests per second.", "Each one needs 40 ms of work.", "Little's law: so many are being worked on at any time.", "We don't want to use more than 60% of the capacity.", "So this many workers are needed."], [(2, "busy"), (4, "servers")]),
    runnable("r-code-queue", "The queue in front of your model", CODE_QUEUE),
    runnable("r-code-loop", "The system that feeds itself", CODE_LOOP),
    runnable("r-code-lib", "The way you'd do it at work: decide with rupees, not with accuracy", CODE_LIB, ("numpy", "scikit-learn")),
    spot("Find the flaw", [r"The goal: customers should cancel their subscription less often.", r"The model predicts for each customer whether he'll cancel in the next 30 days.",
        r"One of the most important features is whether the customer has opened the cancellation page, and with it, the recall rises from 40% to 95%.", r"Customers with a risk above the threshold get a call from an employee."], 2,
        r"It isn't a leak in the strict sense: the click really is known at that moment. But it comes *too late*. Whoever is on the cancellation page has already decided. The 95% are of no use, because nothing can be changed any more. The question must be: does the prediction come early enough for the *action*?"),
    matching("Batch or online?", [("Suggestions in the weekly newsletter", "Batch, once a week"), ("Fraud when paying", "Online, within a few milliseconds"), ("Taste profile at night, sorted by the current weather", "A mixture of both"), ("Ten suggestions out of 5 million videos", "A funnel with several stages"), ("Model fails for a moment", "Fallback: the most popular things")],
        "Always ask: how old may the information be for the answer still to be right?"),
    cards([("What's the first question in ML system design?", "Which decision changes because of the prediction?"), ("What's a guardrail?", "A number that must not get worse, for example the response time."), ("Threshold if a false alarm costs 1 and a miss 9?", "0.1."), ("What does Little's law say?", "Simultaneously busy = requests per second times seconds per request."),
           ("What's p99?", "The time that 99% of the requests stay under."), ("What happens in shadow mode?", "The new model calculates along with the old one, but nobody sees its answers."), ("Why does the first stage of a funnel need a high recall?", "What it loses can't be brought back by any later stage."), ("What helps against feedback loops?", "Showing a small random share, and learning from it.")]),
    explain("In 3–5 sentences, explain to a friend why a model with better offline results can do worse in reality.", "The offline test uses old data, and these were created by the old system. They only show how people reacted to what the old system had shown them. If the new model suggests something else, nobody knows from the old data whether people would have liked it. Besides, the new model may be slower, or it's only better in cases that hardly matter. So you need a test with real users, first with a few of them, and then half and half.",
            ["The old data come from the old system", "New suggestions can't be judged with them", "Other things change as well, such as speed", "Only a test with real users decides"]),
], practices([
    ("calculator", r"A bank checks 2 million payments per day. 0.1% are fraud, on average 3,000 rupees each. A model finds 70% of them and raises a false alarm for 0.5% of the honest payments. Each alarm costs 40 rupees (an employee calls). Is it worth it? What does the recall have to be at least? And how many employees are needed, if each one manages 60 alarms per day?",
     r"""**Fraud:** $2{,}000{,}000 \cdot 0.001 = 2{,}000$ cases, damage $6$ million rupees per day.

**Prevented:** $0.7 \cdot 6 = 4.2$ million.

**Alarms:** $1{,}400$ correct ones, and $1{,}998{,}000 \cdot 0.005 = 9{,}990$ false ones. Together about $11{,}390$. Costs: $\approx 456{,}000$ rupees.

**Profit:** about $3.74$ million per day. Clearly worth it.

**Minimum recall $r$:** $6{,}000{,}000\, r = 40 \cdot (9{,}990 + 2{,}000\, r)$, so $5{,}920{,}000\, r = 399{,}600$, $r \approx 7\%$. Even a very weak model pays off.

**Employees:** $\frac{11{,}390}{60} \approx 190$!

And that's the real problem. Only $\frac{1{,}400}{11{,}390} \approx 12\%$ of the alarms are real, and 190 people have to be there every day. So the bottleneck isn't the recall, but the number of false alarms. Ideas: send a message with "Was that you?" instead of a call, and only call for large amounts. This changes the *costs*, and with them the best threshold."""),
    ("calculator", r"A page asks 20 services at the same time and waits for the slowest one. Each service is slower than 200 ms in 1% of the cases, independently. How often is the page slower than 200 ms? How good would each service have to be so that the page is slow in only 1% of the cases? And what happens if you simply leave out the slowest service after 200 ms?",
     r"""**The page is fast only if all 20 are fast:** $0.99^{20} \approx 0.818$. So it's slow in $18.2\%$ of the cases.

**Backwards:** $x^{20} = 0.99$, so $x = 0.99^{1/20} \approx 0.9995$. Each service may only be slow in $0.05\%$ of the cases, so the limit is its p99.95. That's extremely expensive to achieve.

**Leave out what's missing:** then the page is *never* slower than 200 ms (plus a little). In exchange, something is missing in 18% of the cases: usually exactly one of 20 parts ($20 \cdot 0.01 \cdot 0.99^{19} \approx 16.5\%$), so for example the box "others also bought". Hardly anybody notices.

**The lesson:** it's often better to deliver a slightly worse answer in time than the best one too late. For this, each part needs a substitute answer: this must be planned from the beginning.

But not every part may be left out: the price must be there!"""),
    ("help", "The boss says: \"We want to use ML to make our app more successful.\" Write down the first six questions that you ask. Then suggest two different concrete tasks for a language-learning app, each with: decision, target, moment, costs of the mistakes, and opponent.",
     r"""**Six questions:** What does "successful" mean, in one number? What's stopping us at the moment? Which decision is made today by hand or by a fixed rule? How often is it made? What data do we have about it, and do we know the outcome? What must not get worse under any circumstances?

**Task A: the reminder.**
- *Decision:* at what time do we send today's reminder, or do we leave it out?
- *Target:* does the user open the app within 2 hours of the reminder *and* finish a lesson? (Not only: open.)
- *Moment:* once per night for the next day. Batch.
- *Mistakes:* an annoying message can cost us the user for ever (he switches off notifications). A missing one costs only one day. So hold back!
- *Opponent:* always at the time when he was active yesterday.

**Task B: the next exercise.**
- *Decision:* which of the 50 possible exercises comes next?
- *Target:* does he get the word right one week later? That's what matters. (The stand-in "right immediately" would lead to exercises that are too easy.)
- *Moment:* directly after each answer. Online, but a small model is enough.
- *Mistakes:* too difficult is frustrating, too easy is boring. Aim for about 80% correct answers.
- *Opponent:* the fixed order of the textbook.

Notice how in both cases, the obvious target (opened, right immediately) would have been a trap."""),
    ("help", "In shadow mode, the new model agrees with the old one in 97% of the cases, is as fast, and has a better AUC. In the canary phase, sales fall by 4%. Nobody finds a mistake in the model. Name at least four possible reasons, and say how you'd check each of them.",
     r"""First: roll back, and then search calmly.

1. **It isn't an effect at all, but chance.** 4% with 2% of the users for one day? Calculate the confidence interval (A5.9). Also compare with an A/A test: two groups with the *same* model.

2. **The 3% are exactly the important cases.** The disagreements don't have to be random. Look at them: are they perhaps the most expensive orders, or new customers?

3. **Different thresholds or scales.** The new model may have better *ranking* (AUC), but its probabilities are shifted. If a rule behind it says "show from 0.8 on", much less is shown now. Check: how many suggestions are shown per page, old against new?

4. **Something in the display.** In shadow mode, nobody saw the answers. Now the page has to show them. Perhaps a picture is missing for new products, or an empty box appears. Look at the page yourself, with a phone, too.

5. **The groups aren't comparable.** Were the canary users chosen by country, or by the newest app version? Then compare with their *own* earlier behaviour.

6. **A cache.** Old suggestions are stored in it, and it doesn't fit the new model.

7. **Getting used to it.** Regular customers are irritated by changes. This disappears after a week or two. Look separately at new customers.

The order of checking: from cheap to expensive. Number 4 (look at it) takes two minutes and is surprisingly often the answer."""),
    ("help", "**An open problem. There's no recipe this time.** Design a system for a video platform with 50 million users and 10 million videos that suggests the next video. Take 45 minutes, as in an interview. Work through the seven steps, calculate the size of at least two parts roughly, and at the end, name the three weakest points of your own design.",
     r"""There isn't only one right answer. A good solution looks something like this:

**1. Clarify.** The decision: which 10 videos appear after the current one? The goal: satisfied users who come back next month. Not: as many minutes as possible today. New users and new videos matter, too. Response time: under 200 ms.

**2. Measure.** Business: active users after 28 days. Online: share of videos watched to the end, "not interested" clicks. Offline: recall@500 for the candidates, NDCG for the ranking. Guardrails: p99, variety, share of reported videos.

**3. Data.** Logs: shown, clicked, how long watched, at which position. The label: a mixture, such as *watched more than half* or *liked*, minus *reported*. Careful: whatever wasn't shown has no label.

**4. Baseline.** The most popular videos of the last 24 hours per country and language, plus new ones from subscribed channels.

**5. Model.** Funnel: several sources of candidates (similar vectors, subscriptions, popular ones, 5% new videos), together about 1,000. Then boosting or a network that predicts several things at once (watched, liked, reported). Then rules: not three from the same channel.

**6. Operation, calculated.**
- *Vectors:* 10 million videos × 128 numbers × 4 bytes ≈ 5 GB. Fits into the memory of a single machine!
- *Requests:* 50 million users × 20 suggestions per day = 1 billion per day ≈ 12,000 per second, at peak times about 30,000.
- *Work:* 30 ms per ranking: $30{,}000 \cdot 0.03 = 900$ simultaneously busy, at 60% load 1,500 workers. So every millisecond saved is worth money.
- User vectors every few hours in batch, the last 5 videos live.
- Fallback: the popular list from step 4.

**7. Afterwards.** Shadow, 1%, A/B for at least two weeks. Monitoring per country. 2% random share for honest data.

**The weakest points:** (a) The label rewards what people *do*, not what they'd *want* in hindsight. (b) New creators have a hard time: the 5% are only a plaster. (c) The feedback loop: after a year, the training data consist nearly only of what the system itself has chosen.

In an interview, the last part counts nearly as much as all the rest."""),
]))

PRACTICE = (maths([
    (r"A false alarm costs 20 rupees, and a missed case 180. What's the best threshold for the probability?", "0.1", 0.001, r"Use the cost-optimal threshold formula: $t^* = \frac{c_{\text{FP}}}{c_{\text{FP}} + c_{\text{FN}}}$."),
    (r"400 requests per second, 25 ms of work each. How many are being worked on simultaneously?", "10", 0.001, r"Convert latency from milliseconds to seconds first, then apply Little's Law $L = \lambda W$."),
    (r"One server, 30 ms of work per request, load 75%. What's the mean latency in ms?", "120", 0.001, r"For an M/M/1 queue at utilization $\rho$, mean latency is $\frac{\text{service time}}{1 - \rho}$."),
    (r"A page needs 10 services. Each one is slow in 2% of the cases, independently. With what probability is the page slow? (2 decimals)", "0.18", 0.006, r"Find the probability that **all** services are fast ($(1 - p)^k$), then subtract from $1$."),
    (r"500,000 items. The good model needs 2 ms per item. How many *seconds* does it need for 300 candidates?", "0.6", 0.001, r"Multiply the number of candidates scored by the per-item latency converted to seconds."),
    (r"The first stage of a funnel keeps 80% of the best items, and the second one keeps 90% of those. What share of the best items is left?", "0.72", 0.001, r"For sequential independent funnel stages, multiply the recall (retention share) of each stage."),
    (r"2 million users, 50 suggestions each, 8 bytes per suggestion. How many megabytes? (1 MB = 1 million bytes)", "800", 0.001, r"Multiply users $\times$ items per user $\times$ bytes per item, then divide by $10^6$ to convert bytes to MB."),
    (r"8,000 cases per day, 3% are bad, and each one costs 50 rupees. How much can a perfect model save per day at most?", "12000", 0.5, r"First compute the number of bad cases per day, then multiply by the cost per bad case."),
    (r"The model says 30% risk. A warning costs 6 rupees if it was unnecessary. A missed case costs 24. By how many rupees is warning better on average than not warning?", "3", 0.001, r"Compute expected cost of *not warning* ($p \cdot c_{\text{FN}}$) and expected cost of *warning* ($(1-p) \cdot c_{\text{FP}}$), then take their difference."),
]), coding([
    ("Write `best_threshold(y, p, false_alarm, missed)`. An alarm is raised if `p >= threshold`. Try every value from `p` and in addition `float('inf')` (never an alarm). Return the threshold with the lowest total cost, and with a tie, the smallest one.",
     "def best_threshold(y, p, false_alarm, missed):\n    # TODO\n    pass\n\nprint(best_threshold([0, 0, 1, 0, 1], [0.1, 0.3, 0.4, 0.6, 0.9], 5, 40))",
     "def best_threshold(y, p, false_alarm, missed):\n    def cost(t):\n        total = 0\n        for truth, risk in zip(y, p):\n            if risk >= t and truth == 0:\n                total += false_alarm\n            if risk < t and truth == 1:\n                total += missed\n        return total\n    return min(sorted(set(p)) + [float('inf')], key=cost)\n\nprint(best_threshold([0, 0, 1, 0, 1], [0.1, 0.3, 0.4, 0.6, 0.9], 5, 40))",
     "_y, _p = [0, 0, 1, 0, 1], [0.1, 0.3, 0.4, 0.6, 0.9]\nassert best_threshold(_y, _p, 5, 40) is not None, 'nothing is returned yet'\nassert best_threshold(_y, _p, 5, 40) == 0.4\nassert best_threshold(_y, _p, 40, 5) == 0.9, 'now false alarms are expensive'\nassert best_threshold([0, 0], [0.8, 0.9], 1, 1) == float('inf'), 'never an alarm'\nassert best_threshold([1, 1, 0], [0.2, 0.7, 0.1], 1, 1) == 0.2",
     ["First write a small function that calculates the cost for one threshold.", "`min(..., key=cost)` on a sorted list returns the smallest one if there's a tie."]),
    ("Write `funnel(cheap, exact, candidates, k)`: `cheap` and `exact` are dictionaries item → score. First take the `candidates` best items by the cheap score, sort these by the exact score, and return the best `k` as a list. (There are no ties.)",
     "def funnel(cheap, exact, candidates, k):\n    # TODO\n    pass\n\ncheap = {'chai': 5, 'samosa': 4, 'lassi': 3, 'soup': 1}\nexact = {'chai': 2, 'samosa': 7, 'lassi': 6, 'soup': 9}\nprint(funnel(cheap, exact, 3, 2))",
     "def funnel(cheap, exact, candidates, k):\n    first = sorted(cheap, key=cheap.get, reverse=True)[:candidates]\n    return sorted(first, key=exact.get, reverse=True)[:k]\n\ncheap = {'chai': 5, 'samosa': 4, 'lassi': 3, 'soup': 1}\nexact = {'chai': 2, 'samosa': 7, 'lassi': 6, 'soup': 9}\nprint(funnel(cheap, exact, 3, 2))",
     "_c = {'chai': 5, 'samosa': 4, 'lassi': 3, 'soup': 1}\n_e = {'chai': 2, 'samosa': 7, 'lassi': 6, 'soup': 9}\nassert funnel(_c, _e, 3, 2) is not None, 'nothing is returned yet'\nassert funnel(_c, _e, 3, 2) == ['samosa', 'lassi'], 'the soup was lost in the first stage'\nassert funnel(_c, _e, 4, 2) == ['soup', 'samosa']\nassert funnel(_c, _e, 1, 5) == ['chai']",
     ["`sorted(cheap, key=cheap.get, reverse=True)` gives the items, the best one first.", "The second stage only sees the candidates."]),
    ("Write `answer(model, fallback, request, limit)`: `model(request)` returns `(result, milliseconds)`. If it takes longer than `limit`, or raises an exception, return `(fallback(request), 'fallback')`. Otherwise `(result, 'model')`.",
     "def answer(model, fallback, request, limit):\n    # TODO\n    pass\n\nprint(answer(lambda r: ('samosa', 30), lambda r: 'chai', 'Asha', 80))",
     "def answer(model, fallback, request, limit):\n    try:\n        result, ms = model(request)\n        if ms <= limit:\n            return result, 'model'\n    except Exception:\n        pass\n    return fallback(request), 'fallback'\n\nprint(answer(lambda r: ('samosa', 30), lambda r: 'chai', 'Asha', 80))",
     "assert answer(lambda r: (r + '!', 30), lambda r: 'chai', 'Asha', 80) is not None, 'nothing is returned yet'\nassert answer(lambda r: (r + '!', 30), lambda r: 'chai', 'Asha', 80) == ('Asha!', 'model')\nassert answer(lambda r: (r, 81), lambda r: 'for ' + r, 'Asha', 80) == ('for Asha', 'fallback'), 'too slow'\nassert answer(lambda r: (r, 80), lambda r: 'chai', 'Asha', 80) == ('Asha', 'model')\nassert answer(lambda r: 1 / 0, lambda r: 'chai', 'Asha', 80) == ('chai', 'fallback'), 'the model may fail'\nassert answer(lambda r: (None, 5), lambda r: 'chai', 'Asha', 80) == (None, 'model')",
     ["Put the call of the model into `try:`.", "Both problems (too slow, broken) end at the same last line."]),
]), concepts([
    ("Your recommendation system shows only things that have been popular so far. What happens after a year?", ["It has learned everything", "The popular things become unpopular by themselves", "New and rarely shown things have hardly any chance, and the data only confirm what the system already believes", "The latency rises"], 2, "What isn't shown gets no clicks. Without a random share, the system can never learn that it's wrong."),
    ("The candidate stage has a recall of 60%, and the ranking is already very good. Where do you invest your next month?", ["In the candidate stage: 40% of the best items never even reach the ranking", "In a larger ranking model", "In more servers", "In the design of the page"], 0, "A chain is only as good as its first link. What's lost at the start stays lost."),
    ("Why do you first run a new model in shadow mode?", ["To save costs", "To find out whether the users like it", "Because the law demands it", "To see with real requests whether it's stable, fast, and gets the right inputs, without any risk for users"], 3, "Whether users like it can't be learned in the shadow: nobody sees the answers. That's what the A/B test is for."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which statements are true? Select all.", [0, 2, 4], "The offline test only decides what's worth trying out. And batch prediction is usually the simpler and more robust way.", {"options": ["Guardrails are allowed to stop a launch even if the main goal improves", "A better AUC on old data guarantees a better product", "The threshold for an alarm should follow from the costs of the mistakes", "Online prediction is always better than batch", "A page that waits for many services suffers from the slowest 1% of each of them"]}),
    ("numerical", "Numerical", "600 requests per second, 50 ms of work each. How many are being worked on simultaneously, on average?", "30", r"$600 \cdot 0.05 = 30$.", {"tolerance": 0.001}),
    ("true-false", "Theory", "If the ranking model is perfect, it doesn't matter how good the candidate stage is.", 1, "False: the ranking can only sort what the first stage lets through.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", "An unnecessary warning costs 3 rupees, and a missed case 27. From what probability on should you warn?", "0.1", r"$\frac{3}{3 + 27} = 0.1$.", {"tolerance": 0.001}),
    ("mcq", "Intuition", "Your server is at 90% load. Traffic grows by 5%. What happens to the waiting time?", 3, r"From 90% to 94.5%: $\frac{1}{1 - 0.9} = 10$, and $\frac{1}{1 - 0.945} \approx 18$. Nearly twice as long.", {"options": ["It rises by 5%", "It stays the same, because 94.5% is still below 100%", "It falls", "It nearly doubles"]}),
    ("numerical", "Numerical", "One server, 10 ms of work per request, load 80%. What's the mean latency in ms?", "50", r"$\frac{10}{1 - 0.8} = 50$.", {"tolerance": 0.001}),
    ("debugging", "Coding", "Users complain that the app shows them different suggestions each time they open it, and the A/B test shows no difference. What's wrong?", 1, "Each user must always stay in the same group. Calculate it from the user number, for example with a hash.", {"code": "def suggestions(user):\n    if random.random() < 0.5:\n        return new_model(user)\n    return old_model(user)",
        "options": ["The new model must get 90%", "The group is drawn again with each call, so everybody sees both models", "`random` is too slow", "The old model must be deleted"]}),
    ("interpretation", "Practical", "Canary phase: the click rate rises by 3%. The p99 latency rises from 150 to 900 ms (limit agreed beforehand: 300). What do you do?", 2, "That's what guardrails are for. The rise in clicks remains interesting: make the model faster, and try again.", {"options": ["Go live: more clicks are what counts", "Raise the limit to 1,000 ms", "Roll back, and make the model faster: a guardrail has been violated", "Wait until the users have got used to it"]}),
    ("ordering", "Practical", "Order the steps of a careful launch.", [2, 0, 3, 1], "From no risk to full risk. And a way back at every step.", {"items": ["Canary: a few percent of the users, watch the guardrails", "Everybody gets the new model, the old one stays ready", "Shadow mode: calculate along, but show nothing", "A/B test: is it really better?"]}),
    ("interview", "Intuition", "An interviewer asks: *\"Design a system that recommends restaurants in a delivery app.\"* Write your first five minutes, then tick the points you covered.",
     ["First asks questions: the goal and its metric, the number of users and restaurants, the permitted response time, what's done today, what data exist", "Sketches the whole path: labels, baseline, a funnel of candidates, ranking and rules, batch and online parts, and a fallback", "Talks about what comes after: offline metric against A/B test, guardrails, feedback loop, and how the system is rolled out and watched"], "Say out loud what you're leaving out: \"I'll start simple, and come back to this if there's time.\"", {}),
])

STARTER = '''import hashlib
import heapq
import numpy as np


def total_cost(y, p, threshold, false_alarm, missed):
    # TODO: an alarm is raised if p >= threshold. What do all the mistakes cost together?
    pass


def best_threshold(y, p, false_alarm, missed):
    # TODO: try every value that occurs in p, and in addition np.inf (never an alarm). Return the cheapest one.
    # With a tie: the smallest threshold.
    pass


def percentile(values, q):
    # TODO: the smallest value from the list for which at least q percent of the values are at most as large
    pass


def queue(arrivals, service, servers):
    # TODO: requests arrive at the times "arrivals" (sorted), and need "service" time units of work.
    # Whoever comes first gets the server that's free first. Return the latency (waiting + work) for each request.
    # Tip: keep a heap with the times at which the servers are free again: heapq.heappop, heapq.heappush
    pass


def servers_needed(arrivals, service, limit, q=99):
    # TODO: the smallest number of servers for which the q-th percentile of the latency is at most the limit
    pass


def bucket(user, salt, parts=100):
    # TODO: a number from 0 to parts - 1 that looks random, but is always the same for the same user and salt.
    # Take the md5 hash of f"{salt}:{user}" as a whole number (int(..., 16)), modulo parts.
    pass


def canary(old_bad, old_n, new_bad, new_n, minimum=1000):
    # TODO: "wait" if the new group has fewer than "minimum" cases.
    # Otherwise z = (new share - old share) / standard error with the common share (A5.10):
    # "roll back" if z > 2, otherwise "continue". If nothing bad has happened at all: "continue".
    pass


# ---- the demo ----
rng = np.random.default_rng(0)
risk = rng.beta(1, 9, 5000)                                   # honest probabilities of a late delivery
late = (rng.random(5000) < risk).astype(int)
if best_threshold(late, risk, 5, 40) is not None:
    for name, t in (("never warn", np.inf), ("0.5", 0.5), ("best one", best_threshold(late, risk, 5, 40)), ("formula", 5 / 45)):
        print(f"threshold {name:<11} {min(t, 9):.3f}: {total_cost(late, risk, t, 5, 40) / 5000:.2f} rupees per order")
arrivals, work = rng.exponential(1000 / 200, 8000).cumsum(), rng.exponential(20, 8000)      # 200 per second, 20 ms each
if queue(arrivals, work, 5) is not None and percentile(work, 50) is not None:
    print("servers   load    p50    p99")
    for s in (5, 6, 8, 12):
        t = queue(arrivals, work, s)
        print(f"{s:>7} {4 / s:>6.0%} {percentile(t, 50):>6.0f} {percentile(t, 99):>6.0f}")
    print("needed for p99 below 120 ms:", servers_needed(arrivals, work, 120))
if bucket(1, "a") is not None and canary(100, 10000, 80, 5000) is not None:
    group = [bucket(u, "new-ranking") < 5 for u in range(20000)]
    print(f"in the canary group: {np.mean(group):.1%},  after 500: {canary(100, 10000, 8, 500)},  after 5000: {canary(100, 10000, 80, 5000)}")
'''
M1 = """import numpy as np
_y, _p = np.array([0, 0, 1, 0, 1]), np.array([0.1, 0.3, 0.4, 0.6, 0.9])
_c = total_cost(_y, _p, 0.4, 5, 40)
assert _c is not None, 'total_cost returns nothing yet'
assert _c == 5 and total_cost(_y, _p, 0.5, 5, 40) == 45 and total_cost(_y, _p, np.inf, 5, 40) == 80 and total_cost(_y, _p, 0, 5, 40) == 15
_b = best_threshold(_y, _p, 5, 40)
assert _b is not None, 'best_threshold returns nothing yet'
assert _b == 0.4 and best_threshold(_y, _p, 40, 5) == 0.9
assert best_threshold(np.array([0, 0]), np.array([0.8, 0.9]), 1, 1) == np.inf, 'perhaps it is best never to warn'
assert best_threshold(np.array([1, 0, 1]), np.array([0.2, 0.5, 0.8]), 1, 1) == 0.2, 'tie: the smallest one'"""
M2 = """import numpy as np
_v = percentile([30, 10, 20, 40], 50)
assert _v is not None, 'percentile returns nothing yet'
assert _v == 20 and percentile([30, 10, 20, 40], 51) == 30 and percentile(np.arange(1, 201), 99) == 198 and percentile([7], 1) == 7
_q = queue([0, 1, 2, 30], [10, 10, 10, 10], 1)
assert _q is not None, 'queue returns nothing yet'
assert np.allclose(_q, [10, 19, 28, 10]), 'waiting plus work; after a pause, nobody waits'
assert np.allclose(queue([0, 1, 2, 3], [10, 4, 10, 1], 2), [10, 4, 13, 8]), 'the server that is free first'
_r = np.random.default_rng(0)
_a, _s = _r.exponential(5, 4000).cumsum(), _r.exponential(20, 4000)
_n = servers_needed(_a, _s, 120)
assert _n is not None, 'servers_needed returns nothing yet'
assert percentile(queue(_a, _s, _n), 99) <= 120 < percentile(queue(_a, _s, _n - 1), 99)
assert servers_needed(_a, _s, 120, 50) < _n and servers_needed([0, 100], [5, 5], 5) == 1"""
M3 = """import hashlib
import numpy as np
_b = [bucket(u, 'x') for u in range(5000)]
assert _b[0] is not None, 'bucket returns nothing yet'
assert _b == [bucket(u, 'x') for u in range(5000)], 'always the same group for the same user'
assert _b[7] == int(hashlib.md5(b'x:7').hexdigest(), 16) % 100
assert set(_b) == set(range(100)) and max(np.bincount(_b)) < 85
assert np.mean(np.array(_b) == [bucket(u, 'y') for u in range(5000)]) < 0.03, 'another experiment, another division'
assert set(bucket(u, 'x', 3) for u in range(50)) == {0, 1, 2}
_c = canary(100, 10000, 8, 500)
assert _c is not None, 'canary returns nothing yet'
assert _c == 'wait' and canary(100, 10000, 8, 500, 500) == 'continue', 'z = 1.3 can be chance'
assert canary(100, 10000, 80, 5000) == 'roll back' and canary(100, 10000, 20, 5000) == 'continue', 'better is no reason to roll back'
assert canary(0, 10000, 0, 5000) == 'continue', 'no division by zero'
assert canary(100, 10000, 26, 1500, 1500) == 'roll back' and canary(100, 10000, 22, 1500) == 'continue'"""

write_chapter(MODULE, "ap-system-design", SLUG, "ML System Design", [
    ("framing", "Turning a wish into a precise task: decision, target, moment, costs of the mistakes, and opponent."),
    ("proxy", "A measurable stand-in for what you really want, for example clicks instead of satisfaction."),
    ("guardrail", "A number that must not get worse, no matter how good the rest is."),
    ("batch prediction", "Calculate all the answers in advance, for example once per night, and only look them up later."),
    ("online prediction", "Calculate the answer at the moment when somebody asks."),
    ("funnel", "Several stages: a cheap model finds candidates, and an expensive one ranks them."),
    ("latency", "The time that somebody waits for the answer. p99 is the time that 99% of the requests stay under."),
    ("shadow mode", "The new model calculates along with the old one, but nobody sees its answers."),
    ("canary release", "At first, only a few percent of the users get the new version."),
    ("feedback loop", "The system creates the data from which it learns, and so confirms itself."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, """
**Build the car around the engine.** The model for late deliveries exists. You build what's missing.

1. `total_cost` and `best_threshold`: from when on do we warn, if we count in rupees?
2. `percentile`, `queue` and `servers_needed`: how many servers do we need so that nobody waits too long?
3. `bucket` and `canary`: divide the users reliably, and decide whether to stop.

Then read the output. How close is the threshold from the data to the one from the formula? How much does the threshold 0.5 cost compared with *never warning*? And look at the servers: at which load does p99 become bearable? And a question to think about (don't try it out, the loop would never end): why isn't *any* number of servers enough for a p99 of 80 ms? Look at the last two rows.""", STARTER, [
    ("Count in rupees", "Costs and threshold.", M1), ("The queue", "Latency and servers.", M2), ("Going live", "Groups and an emergency brake.", M3)]))
