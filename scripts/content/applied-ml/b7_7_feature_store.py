"""
Generates B7.7 "Feature Stores and Skew: The Same Number Twice" (in our own words).

Run from the repo root (needs scikit-learn for the experiments):
    python3 scripts/content/applied-ml/b7_7_feature_store.py
Check with scripts/content/verify_chapter.py.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from chapter_kit import *  # noqa: E402,F403

import numpy as np

MODULE, SLUG = "applied-ml", "07-feature-stores-and-skew"

# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
assert (12 - 6) / 2 == 3 and near((12 - 10) / 4, 0.5) and 20 * 5 == 100
assert np.std([4, 6, 8]) != np.std([4, 6, 8], ddof=1) and near(np.std([4, 6, 8]), 1.63) and near(np.std([4, 6, 8], ddof=1), 2)

# ---------------------------------------------------------------------------
# Real experiments
# ---------------------------------------------------------------------------
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

_j, _f = [], {}
DELAYS = (0, 5, 15, 60)
for s in range(20):
    # who cancels? Complaints are a weak sign beforehand, but cancelling itself creates many more of them
    r, n = np.random.default_rng(s), 4000
    mood = r.normal(size=n)
    before = r.poisson(np.exp(0.3 * mood))
    y = r.random(n) < 1 / (1 + np.exp(1.5 - 0.9 * mood))
    today = before + r.poisson(np.where(y, 2.0, 0.2))
    visits = r.poisson(np.exp(1.5 - 0.3 * mood))
    wrong, right, a, b = np.c_[today, visits], np.c_[before, visits], slice(0, 2000), slice(2000, None)
    auc = lambda m, X: roc_auc_score(y[b], m.predict_proba(X[b])[:, 1])
    m1, m2 = LogisticRegression().fit(wrong[a], y[a]), LogisticRegression().fit(right[a], y[a])
    _j.append([auc(m1, wrong), auc(m1, right), auc(m2, right), auc(m2, right)])
    # fraud: a thief started a few minutes ago; the counter arrives with a delay
    n = 6000
    y = r.random(n) < 0.05
    start = r.exponential(15, n) * y
    amount = r.normal(size=n) + 0.8 * y
    rows = lambda d: np.c_[r.poisson(0.6 * np.maximum(start - d, 0) * y) + r.poisson(0.3, n), amount]
    m = LogisticRegression().fit(rows(0)[:3000], y[:3000])
    for d in DELAYS:
        _f.setdefault(d, []).append(roc_auc_score(y[3000:], m.predict_proba(rows(d)[3000:])[:, 1]))
JOIN = [f"{v:.2f}" for v in np.mean(_j, 0)]
FRESH = [f"{np.mean(_f[d]):.2f}" for d in DELAYS]
print("today's values: offline, online; point in time: offline, online", JOIN, "\nfreshness", dict(zip(DELAYS, FRESH)))

TRACE = """history = [(1, 2), (5, 3), (9, 7)]
moment = 6
known = [v for t, v in history if t <= moment]
right = known[-1]
wrong = history[-1][1]"""

CODE_JOIN = """import pandas as pd

orders = pd.DataFrame({'customer': ['Asha', 'Asha', 'Ravi'], 'time': pd.to_datetime(['2026-03-05', '2026-03-20', '2026-03-10']), 'cancelled': [0, 1, 0]})
complaints = pd.DataFrame({'customer': ['Asha', 'Asha', 'Asha', 'Ravi'],
                           'time': pd.to_datetime(['2026-03-01', '2026-03-12', '2026-03-22', '2026-03-15']), 'complaints': [1, 2, 6, 4]})

latest = complaints.groupby('customer')['complaints'].last()
orders['today (wrong)'] = orders['customer'].map(latest)                 # the value from the END of March

joined = pd.merge_asof(orders.sort_values('time'), complaints.sort_values('time'), on='time', by='customer')     # the last value BEFORE each order
joined = joined.rename(columns={'complaints': 'at that time'})
print(joined.fillna(0).to_string(index=False))
print()
print('Asha on 20 March: 6 complaints today, but the 4 new ones came AFTER the cancellation.')
print('Ravi on 10 March: nothing was known about him yet.')"""

CODE_SKEW = """import numpy as np
from datetime import date

# two teams calculate the same three features: one in Python for training, the other one for the app
def training(order):
    return [order['metres'] / 1000, order['day'].weekday(), 0.0 if order['rating'] is None else order['rating']]

def app(order):
    return [order['metres'] / 1000, order['day'].isoweekday() % 7, 4.0 if order['rating'] is None else order['rating']]

rng = np.random.default_rng(0)
orders = [{'metres': rng.integers(200, 9000), 'day': date(2026, 3, 1 + int(rng.integers(28))), 'rating': None if rng.random() < 0.2 else round(rng.uniform(1, 5), 1)} for _ in range(1000)]
a, b = np.array([training(o) for o in orders]), np.array([app(o) for o in orders])
for j, name in enumerate(['distance in km', 'weekday', 'rating']):
    print(f'{name:<16} different in {np.mean(np.abs(a[:, j] - b[:, j]) > 1e-6):>4.0%} of the orders   means {a[:, j].mean():.2f} and {b[:, j].mean():.2f}')
print('Monday is', date(2026, 3, 2).weekday(), 'for one team and', date(2026, 3, 2).isoweekday() % 7, 'for the other one')"""

CODE_LIB = """import json
import pickle
import numpy as np
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import pandas as pd

rng = np.random.default_rng(0)
train = pd.DataFrame({'km': rng.uniform(0.2, 9, 500), 'weather': rng.choice(['sun', 'rain', 'cloud'], 500)})
train.loc[::9, 'km'] = np.nan
late = rng.random(500) < 0.1 + 0.05 * train['km'].fillna(4) + 0.2 * (train['weather'] == 'rain')

features = make_column_transformer((make_pipeline(SimpleImputer(), StandardScaler()), ['km']), (OneHotEncoder(handle_unknown='ignore'), ['weather']))
model = make_pipeline(features, LogisticRegression()).fit(train, late)       # features and model in ONE object

package = {'model': pickle.dumps(model), 'columns': list(train.columns), 'data until': '2026-03-31', 'features': {'km': 'v2'},
           'examples': json.loads(train[:20].to_json(orient='records')), 'answers': model.predict_proba(train[:20])[:, 1].tolist()}

served = pickle.loads(package['model'])                                      # and now on the server
request = pd.DataFrame([{'km': None, 'weather': 'snow'}]).astype({'km': float})      # a gap and an unknown word: no crash
print('answer to the new request:', served.predict_proba(request)[0, 1].round(3))
again = served.predict_proba(pd.DataFrame(package['examples'])[package['columns']])[:, 1]
print('largest difference on the 20 packed examples:', float(np.abs(again - package['answers']).max().round(9)))
print('safe to go live:', bool(np.allclose(again, package['answers'])))"""

_n = lambda label, value=0, mark=False: {"value": value, "label": label, "highlight": mark}
TIMELINE = [[_n("day")] + [_n(str(d)) for d in (1, 5, 10, 12, 15, 20, 22)],
            [_n("Asha"), _n("1", 1), _n("order", 2, True), _n("·"), _n("2", 1), _n("·"), _n("leaves", 2, True), _n("6", 1)],
            [_n("knows"), _n("·"), _n("1"), _n("·"), _n("·"), _n("·"), _n("2"), _n("·")],
            [_n("Ravi"), _n("·"), _n("·"), _n("order", 2, True), _n("·"), _n("4", 1), _n("·"), _n("·")],
            [_n("knows"), _n("·"), _n("·"), _n("gap"), _n("·"), _n("·"), _n("·"), _n("·")]]

UNDERSTAND = [
    story("The Two Recipes", r"""The new model for the delivery service is finished. The helper is beaming: "AUC 0.84 in the test!"

Two weeks later, he's no longer beaming. "In the app, it's hardly better than guessing. But it's *the same model*! I've checked it. The same file, down to the last byte."

"And does it eat the same thing?" asks Meena.

"What do you mean?"

"When I opened the second stall, I gave my cousin my chai recipe. Exactly the same. His chai tasted awful. Do you know why? With me, *one spoon* is the big wooden one. With him, it was a teaspoon."

The niece has already opened the laptop. "In training, you calculate *number of complaints* from the big database. And in the app?"

"There, the app team programmed it. After my description."

"Then let's take 1,000 orders, calculate the number twice, and put the two next to each other."

Ten minutes later, all three of them are staring at the screen. In 31% of the rows, there are two different numbers. "The model is fine," says the niece. "It's just been given the wrong spoon." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
Every feature is calculated twice: once for training, from a long history, and once live, in a few milliseconds. This chapter is about making sure that both times, the same number comes out. Five parts:

1. **Skew:** where the two numbers drift apart.
2. **Time travel:** building training data in which nobody knows the future.
3. **The feature store:** one recipe, two warehouses.
4. **Freshness:** how old may a number be?
5. **Versions:** so that you can still explain in a year what the model did.

You need leakage (B1.2), pipelines (B6.3), and lag features (B7.3). A good place for a break is after part 3."""),
    callout("u-skew", "definition", "Part 1: Two numbers that should be one", r"""
**[[Training-serving skew]]** means: the model gets different inputs in operation than in training, although the *world* is the same. It isn't drift (B7.6). It's home-made. The usual reasons:

1. **Two recipes.** One team calculates in Python, and the other one in the app's language. Each reads the description a bit differently.
2. **Two moments.** In training, the number of complaints from *today*, and in the app the one from *yesterday evening*.
3. **Two kinds of gaps.** A missing rating becomes 0 here and the mean there.
4. **Forgotten state.** In training, you standardized with the mean 10. In operation, somebody calculates a new mean from the requests that have just arrived.
5. **Two units or codes.** Metres and kilometres. Monday is 0 in Python, and 1 or 2 in some databases.

None of these causes an error message. The model calculates happily with the wrong spoon."""),
    worked("u-we-state", "The forgotten state", [
        ("In training", r"The distances have the mean $10$ and the spread $4$ (in km). The model learned with $\frac{x - 10}{4}$."),
        ("A new order", r"$12$ km. Right: $\frac{12 - 10}{4} = 0.5$. A bit further than usual."),
        ("The app's mistake", r"It standardizes with the last 100 orders. It's lunchtime, everything is close by: mean $6$, spread $2$."),
        ("What the model sees", r"$\frac{12 - 6}{2} = 3$. *Extremely* far! It raises the alarm."),
        ("The rule", r"Everything that was *learned* from the data (means, spreads, lists of words, replacement values) belongs to the model and is delivered with it. Never calculate it again.")],
        "In B6.3, you put everything into one pipeline and saved it as a whole. That was exactly the remedy for this."),
    worked("u-we-check", "Finding skew: put the numbers side by side", [
        ("Collect", r"The app writes down which inputs it gave to the model, for 1,000 orders."),
        ("Recalculate", r"For *the same* orders and *the same* moment, you calculate the features once more, with the training code."),
        ("Compare column by column", r"Distance: 0% different. Weekday: 100% different. Rating: 19%."),
        ("Interpret", r"100% means a different definition (Monday is 0 or 1). 19% are probably exactly the gaps. A few percent are often a question of time: something has changed between the two calculations."),
        ("Only then", r"look at the means. With the weekday, both have nearly the same mean, and you'd never have found it!")],
        "Comparing distributions (PSI) isn't enough here. You need the same row twice. This test takes one hour, and should run every day."),

    callout("u-time", "definition", "Part 2: Time travel", r"""
Now the most treacherous mistake. For the training, you need past cases: *on 20 March, Asha cancelled*. And for this you need the features. So you look into the customer table: 6 complaints. Ready?

No! The table shows the state of *today*. On 20 March, there were 2. The other four came *afterwards*, because of the cancellation.

A **[[point-in-time join]]** gives each training row exactly the values that were known at *its* moment: the last value *before* it. For this, you need the *history* of each feature, with a time stamp, and not only the current state.

**Even more exactly:** each value has *two* times. When did it *happen*, and when did *we know* about it? If the complaints are only loaded into the database at night, a complaint from 3 p.m. isn't known at 5 p.m. yet. What counts is the second one."""),
    worked("u-we-join", "Building the table by hand", [
        ("The history of the complaints", r"Asha: 1 March → 1, 12 March → 2, 22 March → 6. Ravi: 15 March → 4."),
        ("The events", r"Asha orders on 5 March (stays), and on 20 March (cancels). Ravi orders on 10 March (stays)."),
        ("Asha, 5 March", r"The last value before it: 1 March → $1$."),
        ("Asha, 20 March", r"12 March → $2$. The value 6 is from the future: forbidden!"),
        ("Ravi, 10 March", r"Before that, there's nothing. So a gap, and not 4. *We didn't know anything* is also information.")],
        "The same person can appear several times, each time with different values. A training row isn't a customer, but a customer AT ONE MOMENT."),
    viz("u-viz-time", "What was known at which moment? (light: complaints so far, dark: the training rows)", "grid", {"rows": 5, "cols": 8, "showLabels": True, "colorScale": {"min": 0, "max": 2, "startColor": "#ffffff", "endColor": "#D9A5E8"}, "cells": TIMELINE}),
    compare("u-table-join", "Who will cancel? AUC, mean of 20 simulations", ["Training data", "In the test", "In the app"], [["with today's values", JOIN[0], JOIN[1]], ["with the values of that time", JOIN[2], JOIN[3]]]),
    worked("u-we-table", "Reading the table", [
        ("The dream", rf"With today's values, the test shows ${JOIN[0]}$. Whoever cancels complains a lot *while* cancelling. The model has discovered: *many complaints = cancelled*. How clever!"),
        ("Waking up", rf"In the app, the model has to predict *before* that. There, it reaches ${JOIN[1]}$."),
        ("The honest way", rf"With the right values, the test shows only ${JOIN[2]}$. That's disappointing, but it's *the same number in the app*."),
        ("And better", rf"The honest model is even better in operation (${JOIN[3]}$ against ${JOIN[1]}$), because it has learned what's really useful *beforehand*."),
        ("The alarm bell", r"If a feature is suddenly wonderfully good, ask first: at what moment does this number come into being?")],
        "The test set doesn't protect you: it was built with the same mistake. Only the comparison with real operation shows it."),
    predict("u-prediction-delay", "The complaints are loaded into the database once per night. Your model runs live, all day. For an order on 20 March at 3 p.m.: which state of the complaints should be in the training table?", ["The one from 20 March, 3 p.m.", "The one from the evening of 20 March", "The one that was loaded in the night before 20 March", "The current one"], 2,
        "At 3 p.m., the app only knows what was loaded during the night. If you train with something more recent, the model gets used to information that it won't have later. So take the delay into account when joining: search for the last value before *moment minus delay*."),

    callout("u-store", "definition", "Part 3: The feature store", r"""
A **[[feature store]]** is a system that solves these problems once for all models. The idea: **one recipe, two warehouses.**

- **The recipe:** the definition of a feature exists only once, with a name, an owner, a description, and a version. *complaints_30d, v2: number of complaints in the last 30 days.*
- **The [[offline store]]:** the entire history with time stamps. Large and slow. For the training. It can do point-in-time joins.
- **The [[online store]]:** only the latest value per customer, in fast memory. Answers in 1 to 5 milliseconds. For the app.

Both are filled *by the same recipe*. So the numbers can't drift apart any more.

And there's a second advantage: the next team that needs *complaints_30d* doesn't have to build it again. In large companies, dozens of models often share the same features."""),
    viz("u-viz-store", "One recipe, two warehouses", "graph", {"layout": "manual", "viewBox": {"x": 0, "y": 0, "width": 560, "height": 260}, "nodes": [
        {"id": "e", "x": 60, "y": 130, "label": "events", "type": "circle", "size": 74, "color": GREY}, {"id": "r", "x": 190, "y": 130, "label": "recipe", "type": "circle", "size": 74, "color": PURPLE},
        {"id": "a", "x": 340, "y": 60, "label": "offline", "type": "circle", "size": 74, "color": BLUE}, {"id": "b", "x": 340, "y": 200, "label": "online", "type": "circle", "size": 74, "color": ORANGE},
        {"id": "t", "x": 490, "y": 60, "label": "training", "type": "circle", "size": 74, "color": BLUE}, {"id": "p", "x": 490, "y": 200, "label": "app", "type": "circle", "size": 74, "color": ORANGE}],
        "edges": [{"from": "e", "to": "r", "directed": True}, {"from": "r", "to": "a", "directed": True}, {"from": "r", "to": "b", "directed": True}, {"from": "a", "to": "t", "directed": True}, {"from": "b", "to": "p", "directed": True}]}),
    worked("u-we-need", "Do you need one?", [
        ("One model, once per night (batch)", r"No! The training code and the nightly job can be the same function. Skew nearly impossible."),
        ("One model live, all inputs come with the request", r"No. A saved pipeline (B6.3) is enough."),
        ("One model live, with values from the history", r"Not necessarily. A table with time stamps, a small fast memory, and *one* common function. You'll build that in the Apply stage."),
        ("Ten teams, fifty models, many shared features", r"Yes. Now everybody builds the same things again and again, and nobody knows which *number of orders* is the right one."),
        ("The simple alternative", r"*Log and wait:* the app writes down every input it uses. After a few weeks, you train with exactly these numbers. No skew, no time travel, but you have to wait for each new feature.")],
        "In an interview, \"I'd first check whether we need one at all\" is a stronger sentence than a list of product names."),

    callout("u-fresh", "definition", "Part 4: How old may a number be?", r"""
**[[Freshness]]** is the time between something happening and the model being able to see it. There are three levels, and each one is considerably more expensive than the one before:

- **Batch:** once per night. *Average amount of the last 90 days.* Cheap and robust.
- **Streaming:** every event updates the counter within seconds. *Payments in the last 10 minutes.* It needs a system that never sleeps.
- **On request:** calculated from the request itself. *Is the amount above the average? Distance to the restaurant?* Always fresh, but it costs time with each request.

The question isn't "how fresh is possible?", but "how much accuracy does the freshness bring?". And you can measure that before you build anything: calculate the features in the training data *with an artificial delay*."""),
    compare("u-table-fresh", "Fraud: the counter of recent payments arrives with a delay. AUC, 20 repetitions", ["Delay"] + [f"{d} min" for d in DELAYS], [["AUC"] + FRESH]),
    worked("u-we-fresh", "What's a minute worth?", [
        ("In real time", rf"${FRESH[0]}$. A thief makes many payments within a few minutes, and the counter gives him away."),
        ("After 15 minutes", rf"${FRESH[2]}$. Many thieves have long been finished by then."),
        ("After one hour", rf"${FRESH[3]}$. The counter is nearly worthless. Only the amount still helps."),
        ("The decision", r"Here, it's worth building a streaming system. The curve proves it, *before* the first server is bought."),
        ("The other way round", r"With *average amount of the last 90 days*, the same curve would be flat. There, streaming would be wasted money.")],
        "Draw this curve for each feature that somebody wants \"in real time\". Usually, one or two out of thirty are left."),
    viz("u-viz-fresh", "How much does a counter miss?", "function-plot", {
        "x": {"min": 0, "max": 60, "label": "delay in minutes"}, "y": {"min": 0, "max": 1, "label": "share of the cases where it's too late"},
        "params": [{"name": "t", "min": 2, "max": 200, "step": 1, "value": 15, "label": "how long a case typically lasts (min)"}],
        "functions": [{"expr": "1-exp(0-x/t)", "label": "missed", "color": PURPLE}],
        "points": [{"x": "15", "y": "1-exp(0-15/t)", "label": "15 minutes", "color": ORANGE}],
        "instructions": "If an attack lasts 15 minutes on average, then after 15 minutes of delay, 63% of them are already over. Pull the duration to 200: for slow things, a delay does hardly any harm. (With random durations.)"}),
    callout("u-old", "warning", "When the warehouse isn't filled any more", r"""
At night, the job that fills the online store fails. In the morning, everything seems normal: the app asks, and the store answers, with the values from yesterday. After a week, they're a week old. No error message anywhere!

So each value needs its *time stamp*, and each feature has a **maximum age**: *complaints_30d may be at most 36 hours old.* If a value is older, the store says "I don't know", and the model handles it as a gap, which it has practised in training. An honest gap is better than an old lie."""),
    quick("u-qc-window", "A feature counts the payments that were made *at most* 10 minutes ago. There were payments at minute 2, 11, 14, 19 and 26. What's the value at minute 21? (Later payments aren't known yet.)", "3", "From minute 11 to 21: 11, 14 and 19. If another team understands it as \"*less* than 10 minutes ago\", it gets 2. Exactly such small differences are skew."),

    callout("u-version", "definition", "Part 5: Versions", r"""
A year later, a customer asks: "Why was my loan refused on 3 May?" Can you answer that? You need four things that belong together:

1. **the model** (which file?),
2. **the code** (which state?),
3. **the features** (which definition, which values *at that time*?),
4. **the training data** (from when until when, with which rules?).

The most important rule for features: **never change a definition silently.** If *complaints_30d* now also counts e-mails, that's *v2*. The old model goes on getting v1 until it's replaced. If you just change v1, you've changed the inputs of all the models that use it, on a normal Tuesday afternoon.

And the most useful habit: pack 20 examples with their right answers next to the model. When it starts, the server calculates them once. If anything comes out differently, it doesn't go live."""),
    counter("u-counter", "We share the code, so nothing can go wrong",
        "Training and app use exactly the same function. So there's no skew.",
        "The same function with different INPUTS gives different numbers. In training, the function reads the database, where late events have already been filled in and mistakes have been corrected. In the app, it reads what's there at this moment. An example: a payment from a phone without a network arrives two hours later. In the history, it has the time stamp of the payment, and so in training, it looks as if you had known it immediately. Shared code is necessary, but the daily comparison of both numbers remains necessary, too."),
    fill("u-fill", "Your turn: be a feature store", [
        r"The history of a value for Asha (time → value): $2 \to 10$, $5 \to 14$, $9 \to 20$.",
        (r"The value for a training row at the time $7$: $\;?$", "14"),
        (r"The values only arrive with a delay of $3$. The value for the time $7$ is now $\;?$", "10"),
        (r"At the time $12$, the app asks. How old is the latest value (without a delay)? $\;?$", "3"),
        r"The model was trained with the mean $15$ and the spread $5$.",
        (r"The app has the value $20$. The model must get $\;?$", "1")],
        r"With a delay: search for the last value before $7 - 3 = 4$. That's the one from time 2. And $\frac{20 - 15}{5} = 1$."),
    compare("u-table", "Everything at a glance", ["Problem", "How you find it", "Remedy"], [
        ["Two recipes", "calculate the same row twice", "one definition for both"], ["Knowledge from the future", "test much better than operation", "point-in-time join, with the delay"], ["Forgotten state", "values shifted by a constant", "deliver it with the model"], ["Old values", "look at the time stamps", "maximum age, then a gap"], ["Definition changed", "jump on the day of the change", "new version instead of overwriting"]]),
    pitfall("u-pitfall-snapshot", "In our customer table, there's a column \"number of orders\". I join it to the training cases from last year.",
        "The table is overwritten every day: it contains the number of *today*. For a case from last March, it includes everything that has happened since. And customers who left long ago have a small number, *because* they left. If there's no history, you have two possibilities: calculate it again from the raw events (with their time stamps), or begin today to save a copy every day. Do the second one in any case. In half a year, you'll be glad."),
    pitfall("u-pitfall-default", "If a customer isn't in the online store, I send a 0 to the model.",
        "Was a missing value also a 0 in training? If it was filled with the mean there, 0 now means something completely different: *a customer without a single order*, instead of *unknown*. The handling of gaps is a part of the recipe, and must be the same in both places. Best of all: send a real \"unknown\" to the model, and let the saved pipeline do the same as in training."),
    deeper("u-deeper", "Two time axes, tiled windows, late events", r"""
**Two time axes.** Whoever wants to do it properly saves two times for each value: *event time* (when did it happen?) and *knowledge time* (when did it get into our system?). Corrections are added as new rows and never overwrite anything. Then you can answer both questions: "what do we know today about 3 May?", and "what did we know *on* 3 May?". The training needs the second one. Databases call this *bitemporal*. The point-in-time join then searches for the largest event time among all rows with knowledge time $\le$ moment.

**Fast windows.** "Number of payments in the last 24 hours" for 50 million customers: recalculating with each request is too expensive. The trick: *tiles*. Count per customer and hour, and add up 24 tiles, plus the exact events at the two edges. For the mean, save sum and number, and for the variance the sum of squares as well. The median can't be put together exactly from tiles, so approximations are used (*t-digest*, *quantile sketches*). The number of *different* shops can't be added up either (the same one in two tiles), and *HyperLogLog* solves this approximately with a few kilobytes.

**The late event.** In a stream, events don't arrive in order. A *watermark* says: "I assume that everything up to time $t$ has arrived." If it's set tightly, you're fresh but incomplete. If it's generous, you're complete but late. And the offline calculation, which later sees *everything*, gives a slightly different number again. The skew that remains here can't be removed completely, only measured. Whoever wants to get rid of it entirely has to use *log and wait*.

**Fresh, but how consistent?** The online store often reads several features one after the other. If an update falls in between, the row contains *orders: 5* and *sum of the last order: old*, a combination that never existed. Write features that belong together as *one* record.

**How large is the benefit?** From an information perspective, a delayed feature can never bring more than the fresh one: if $X_{t-d}$ results from $X_t$ only through forgetting, then $I(Y; X_{t-d}) \le I(Y; X_t)$ (the data processing inequality). So the curve of the delay can only fall. If it *rises* for you, there's a mistake in the join."""),
    case_study(r"""**Uber** made the idea popular in 2017 with its platform *Michelangelo*: a central store in which teams share their features, once for training and once for live operation. One example from the description is the estimated delivery time at Uber Eats, for which the average preparation time of the *last hour* counts, too. Since then, there have been open-source projects such as *Feast*, and all the large cloud providers have something similar.

**Google** wrote down its "Rules of Machine Learning" for its own engineers. One of them says in essence: the best way to be sure that you train as you serve is to save the features at the time of serving. Teams at YouTube that switched to it reported considerably better quality and simpler code.

**Credit and insurance.** Here, the reproducibility of a decision isn't a luxury. In many countries, customers have a right to be told the reasons. "We can't reconstruct the inputs any more" isn't an answer that a supervisory authority likes to hear.

**With language models,** the same subject comes back in new clothes: the documents that are searched for an answer are a feature store, too. How old may they be? Who may see what? And with which version of the document was this answer given? Whoever has understood this chapter will ask the right questions there."""),
    summary(["Skew: in operation, the model gets different numbers than in training, although the world is the same.",
             "Everything learned from the data belongs to the model and is delivered with it.",
             "Find skew by calculating the same row twice. Comparing means isn't enough.",
             "A point-in-time join only uses what was known at the moment of the row, including the delay.",
             "A feature store: one definition, an offline store with the history, an online store with the latest value.",
             "Not everybody needs one. Batch models and saved pipelines are often enough.",
             "Measure what freshness brings, with an artificial delay, before you build a stream.",
             "Every value has a time stamp and a maximum age. Every definition has a version."],
            [r"x_{\text{train}}(t) = x_{\text{app}}(t)", r"\text{last value with time} \le t - \text{delay}"]),
]

REINFORCE = ([
    trace_block("r-trace", "What was known at time 6?", TRACE, ["The history: at time 1 the value 2, at time 5 the value 3, at time 9 the value 7.", "The training row belongs to the time 6.", "Only what had already happened by then counts.", "The latest one of these.", "And that's what you'd get from today's table."], [(3, "right"), (4, "wrong")]),
    runnable("r-code-join", "A point-in-time join with pandas", CODE_JOIN, ("pandas",)),
    runnable("r-code-skew", "Two teams, one feature", CODE_SKEW),
    runnable("r-code-lib", "The way you'd do it at work: a package that tests itself", CODE_LIB, ("numpy", "pandas", "scikit-learn")),
    spot("Find the flaw", [r"In training, we standardized the amounts with the mean 250 and the spread 80.", r"We saved the model file and gave it to the app team.",
        r"The app standardizes each request with the mean and the spread of all the requests of the current day.", r"The app logs the inputs, so that we can compare them later."], 2,
        r"The mean and the spread were *learned* and belong to the model. If the app calculates new ones, the same amount means something different every day, and on a day with only expensive orders, everything looks average. The two numbers must be delivered with the model, best of all as a pipeline. Good that they log: with this, it would be found on the first day."),
    matching("Batch, stream, or on request?", [("Average order of the last 90 days", "Batch: once per night"), ("Payments in the last 5 minutes", "Streaming"), ("Distance between customer and restaurant", "On request, from the inputs"), ("Date of birth", "Hardly ever changes: batch"), ("Value older than its maximum age", "Handle it as a gap")],
        "The faster a value changes, and the more this matters for the target, the fresher it has to be."),
    cards([("What's training-serving skew?", "The model gets different inputs in operation than in training, although the world is the same."), ("How do you find it?", "Calculate the same row with both ways, and compare."), ("What does a point-in-time join do?", "It gives each training row the last value that was known before its moment."), ("What's in the offline store?", "The whole history with time stamps, for training."),
           ("What's in the online store?", "The latest value per key, for answers in milliseconds."), ("What does log and wait mean?", "The app writes down its inputs, and you later train with exactly these."), ("What do you do when a definition changes?", "A new version. The old one stays until no model needs it."), ("Who delivers the mean for standardizing?", "The model package: it was learned in training.")]),
    explain("In 3–5 sentences, explain to a friend why you mustn't use today's customer table for training cases from last year.", "The table shows what we know today. But the model will later have to decide without knowing what happens next. If I use today's values for an old case, they include things that only happened after this case, and sometimes even because of it. The model then learns to recognize the result, instead of predicting it. In the test, that looks brilliant, and in operation, nothing is left of it. So for each case, I have to look for the values that were known at that moment.",
            ["Today's table contains things that happened later", "The model must do without them in operation", "The test looks too good", "Use the values that were known at that moment"]),
], practices([
    ("calculator", r"The history of *balance* for two customers (day → value): Asha: $1 \to 500$, $8 \to 200$, $15 \to 50$. Ravi: $4 \to 900$, $12 \to 800$. The values are available one day after they come into being. Build the training rows for: Asha on day 8, Asha on day 9, Ravi on day 4, Ravi on day 20, with a maximum age of 7 days (measured from the time when the value came into being).",
     r"""Search for the last value with *time + 1 ≤ moment*, and then check whether *moment − time ≤ 7*.

**Asha, day 8:** the value of day 8 is only available on day 9. So day 1: 500. Age: $8 - 1 = 7$. Just about allowed. **500.**

**Asha, day 9:** now the value of day 8 is available. **200.** Age 1.

**Ravi, day 4:** the value of day 4 is only available tomorrow. Before that, there's nothing. **Gap.**

**Ravi, day 20:** the last one is day 12: 800. Age 8: too old. **Gap.**

Look at the first two rows: one day later, and a completely different number. If you'd forgotten the delay, Asha would have got 200 on day 8, a number that the app couldn't have known."""),
    ("calculator", r"You want to know whether it's worth building a stream for *payments in the last 10 minutes*. A test with an artificial delay gives the recall (with the same number of false alarms): 0 min: 72%, 5 min: 65%, 30 min: 41%, 24 h: 35%. Every day, there are 400 frauds with 2,000 rupees of damage each. The stream costs 60,000 rupees per day, a job every 5 minutes 10,000, and the nightly job nothing additional. What do you recommend?",
     r"""**Damage prevented per day:**

- Stream (0 min): $0.72 \cdot 400 \cdot 2{,}000 = 576{,}000$. Minus 60,000: $516{,}000$.
- Every 5 minutes: on average, the value is 2.5 minutes old, at worst 5. Calculated carefully with 5: $0.65 \cdot 800{,}000 = 520{,}000$. Minus 10,000: $510{,}000$.
- Nightly job: $0.35 \cdot 800{,}000 = 280{,}000$.

**Comparison.** The big step is from *at night* to *every 5 minutes*: $+230{,}000$ per day. From there to the stream, it's only $6{,}000$ more, and in reality perhaps less than nothing, because the average age is only 2.5 minutes (recall presumably around 68%, so $544{,}000 - 10{,}000 = 534{,}000$: more than the stream!).

**Recommendation:** the job every 5 minutes. It's simpler, breaks less often, and is at least equally good. Think about the stream again when the number of frauds or the damage doubles.

The usual question "real time or not?" was the wrong one. The middle was the answer."""),
    ("help", "In the test, the AUC is 0.88, and in operation 0.79. Your colleague says: \"Drift!\" List at least five possible explanations, and suggest an order in which you check them. Which single test separates skew from drift?",
     r"""**Possible explanations:**

1. Skew: the features are calculated differently.
2. Knowledge from the future in the training data (join with today's values).
3. Shuffled test instead of a test on later data (B7.3): then the 0.88 was never real.
4. Selection or tuning on the test data (B7.2).
5. Real drift since the training (B7.6).
6. Other cases: in operation, the model is only asked for difficult ones, because a rule sorts out the easy ones beforehand.
7. The labels in operation are different or not complete yet.

**The test that separates them:** take the orders from operation, with their moment, and recalculate the features with the *training code*. Then let the model predict with both sets of inputs.

- With the recalculated features 0.88, with the logged ones 0.79: **skew** (or knowledge from the future: the recalculation knows more than the app did).
- With both 0.79: the inputs aren't the reason. So drift, or the 0.88 was wrong from the beginning.

**To separate these two:** test the model on data from *directly after* the end of the training. If it's already at 0.79 there, it was never better, and the problem is number 3 or 4. If it starts at 0.88 and falls month by month, it's drift.

**The order:** first compare the logged and the recalculated inputs (one hour), then the curve over time (one hour). Only then think about retraining."""),
    ("help", "Your company has three models. Each team calculates \"active customers\" itself, and the three numbers are different: 41,000, 38,500 and 52,000. The boss is annoyed. What do you do? And what do you say when somebody suggests buying a large feature platform?",
     r"""**First understand, don't judge.** Presumably, all three are "right":

- 41,000: at least one order in the last 30 days.
- 38,500: the same, but without orders that were returned.
- 52,000: opened the app in the last 30 days.

**Then settle it:** one meeting, one hour. Which definitions do we really need? Perhaps two: `ordered_30d` and `opened_30d`. Clear names instead of the word "active", which everybody understands differently. For each: one sentence, an owner, a version, the handling of returns and time zones.

**Don't change the models at once!** Each one was trained with its own number. Offer the new definitions as new features, and switch over at the next retraining.

**The platform.** Three models aren't a reason. A platform solves the *technical* part (two warehouses, time travel), but not the actual problem here: that nobody talked to each other. What's enough: a shared folder with the definitions as code, tested, and a table with a history. If in a year there are fifteen models and five of them run live, talk about it again. Then you'll also know much better what you need.

**What would convince me earlier:** if the teams regularly find skew, or if building a new feature takes weeks because of the live part."""),
    ("help", "**An open problem. There's no recipe this time.** A hospital network with 12 hospitals wants to warn of a heart attack in the emergency room, within 10 minutes of the patient's arrival. The laboratory values come at different times, each hospital uses its own units, and doctors enter some things only hours later, with the time of the examination. Plan the data path: from the event to the model, and from the history to the training data. Where are the traps? How do you prove before the launch that training and operation get the same numbers?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. Two times for everything.** The heart of the matter! A blood sample is taken at 14:05, analysed at 14:35, and visible in the system at 14:40. The doctor enters a finding at 18:00 with the time 14:10. For the training, only *visible since* counts. If this second time isn't saved today, start saving it today, and don't trust any older data in which it's missing.

**2. What's known after 10 minutes at all?** Age, complaints, pulse, blood pressure, perhaps the ECG. Laboratory values nearly never! A model trained on "all the values of the stay" would be brilliant and useless. So build the training rows exactly for the moment *arrival + 10 minutes*. Perhaps additional ones for 30 and 60 minutes, so that the model can update its estimate.

**3. Units.** One common definition per value, with a conversion table per hospital, and a plausibility check at the entrance (a potassium value of 140 is a sodium value or the wrong unit). An unknown unit is a gap, never a guess.

**4. Gaps carry information.** That no ECG was done says something about how worried the doctor was. But careful: this habit differs from hospital to hospital, and it changes as soon as the model gives advice.

**5. One function.** The same code builds the features from a list of *visible* events, for a given moment. In operation, the list is what's there now. In training, it's the history, filtered by *visible since ≤ moment*.

**6. The proof before the launch.** Shadow mode in two hospitals for four weeks: the system calculates live and writes down all the inputs. Afterwards, recalculate the same patients from the history. Every deviation above 0.1% per column is explained individually. Only when this is clean does a doctor see the first warning.

**7. Test by hospital:** train with 11 and test with the 12th. Only this shows what will happen in a new hospital.

**8. The human being.** Too many false alarms, and nobody looks any more (B7.6). And a missing answer must be visible: "no estimate possible, values missing" is a good answer.

Points 1 and 2 decide everything. In published studies, exactly this is one of the most frequent reasons for results that nobody can repeat afterwards."""),
]))

PRACTICE = (maths([
    (r"History (time → value): $1 \to 5$, $4 \to 8$, $10 \to 2$. What's the value for a training row at the time $9$?", "8", 0.001, r"In a point-in-time (as-of) join, pick the most recent entry whose timestamp is $\le$ the query time."),
    (r"The same history, but each value only becomes known $6$ time units later. The value for the time $9$ is ...?", "5", 0.001, r"Subtract the arrival delay from the query time to find the latest event timestamp that would already be visible."),
    (r"Payments at minute $3, 8, 12, 13, 20$. How many were made at most 10 minutes before minute $18$ (and not after it)?", "3", 0.001, r"Include only timestamps inside the backward-looking closed window $[t - w,\; t]$ (nothing strictly after $t$)."),
    (r"In training: mean $40$, spread $8$. The app has the value $52$. What must the model get?", "1.5", 0.001, r"Standardize with the **training** statistics: $z = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}$."),
    (r"The app wrongly uses the mean $50$ and the spread $4$. By how much is its number too small, compared with the right one, for the value $52$?", "1", 0.001, r"Compute the standardized value under the wrong serving statistics, then subtract it from the correct standardized value."),
    (r"You compare 2,000 rows. In 70 of them, the feature is different. What's the share, in percent?", "3.5", 0.001, r"Divide the number of mismatched rows by the total rows compared, then multiply by $100$ for percent."),
    (r"5 million customers, 40 features, 8 bytes each. How large is the online store, in gigabytes? (1 GB = $10^9$ bytes)", "1.6", 0.001, r"Multiply customers $\times$ features $\times$ bytes per value, then divide by $10^9$ to convert bytes to GB."),
    (r"The same with a daily copy for 2 years ($730$ days). How many *terabytes* does the offline store need? (1 TB = 1,000 GB, 2 decimals)", "1.17", 0.006, r"Multiply one daily snapshot's size (in GB) by the number of days, then divide by $1{,}000$ to convert GB to TB."),
    (r"One request needs 20 features. If they're fetched one after the other, each takes 5 ms. How many ms does it save to fetch them all at once in 6 ms?", "94", 0.001, r"Compute the total sequential latency (features $\times$ per-feature latency), then subtract the single batched fetch latency."),
]), coding([
    ("Write `as_of(history, moment, delay=0)`: `history` is a list of `(time, value)`, sorted by time. Return the last value with `time + delay <= moment`, or `None`.",
     "def as_of(history, moment, delay=0):\n    # TODO\n    pass\n\nprint(as_of([(1, 5), (4, 8), (10, 2)], 9))",
     "def as_of(history, moment, delay=0):\n    result = None\n    for time, value in history:\n        if time + delay <= moment:\n            result = value\n    return result\n\nprint(as_of([(1, 5), (4, 8), (10, 2)], 9))",
     "_h = [(1, 5), (4, 8), (10, 2)]\nassert as_of(_h, 9) == 8\nassert as_of(_h, 9, 6) == 5, 'with a delay'\nassert as_of(_h, 0) is None, 'nothing is known yet'\nassert as_of(_h, 10) == 2 and as_of(_h, 10, 6) == 8, 'exactly at this moment counts'\nassert as_of([], 5) is None and as_of([(1, 0)], 3) == 0",
     ["Go through the history, and overwrite the result as long as the time fits.", "Start with `None`."]),
    ("Write `skew(offline, online, tolerance)`: two lists of dictionaries (feature → number or `None`), in the same order. Return a dictionary: for each feature, the share of the rows in which the two differ by more than `tolerance`, or in which exactly one of them is `None`.",
     "def skew(offline, online, tolerance=1e-9):\n    # TODO\n    pass\n\nprint(skew([{'km': 2.0, 'day': 0}, {'km': None, 'day': 3}], [{'km': 2.0, 'day': 1}, {'km': 0.0, 'day': 4}]))",
     "def skew(offline, online, tolerance=1e-9):\n    result = {}\n    for name in offline[0]:\n        wrong = 0\n        for a, b in zip(offline, online):\n            x, y = a[name], b[name]\n            if x is None or y is None:\n                wrong += x is not y\n            else:\n                wrong += abs(x - y) > tolerance\n        result[name] = wrong / len(offline)\n    return result\n\nprint(skew([{'km': 2.0, 'day': 0}, {'km': None, 'day': 3}], [{'km': 2.0, 'day': 1}, {'km': 0.0, 'day': 4}]))",
     "assert skew([{'a': 1}], [{'a': 1}]) is not None, 'nothing is returned yet'\nassert skew([{'km': 2.0, 'day': 0}, {'km': None, 'day': 3}], [{'km': 2.0, 'day': 1}, {'km': 0.0, 'day': 4}]) == {'km': 0.5, 'day': 1.0}\nassert skew([{'a': None}, {'a': 1}], [{'a': None}, {'a': 1.05}], 0.1) == {'a': 0.0}, 'two gaps are the same, and small differences are allowed'\nassert skew([{'a': 0}], [{'a': None}]) == {'a': 1.0}, 'a gap is not a 0'",
     ["Check for `None` first, because you can't subtract it.", "A gap on both sides isn't a difference."]),
    ("Write `window_sum(events, now, length)`: `events` is a list of `(time, amount)` in any order. Add up the amounts of all events with `now - length < time <= now`.",
     "def window_sum(events, now, length):\n    # TODO\n    pass\n\nprint(window_sum([(3, 10), (8, 20), (12, 5), (20, 100)], 18, 10))",
     "def window_sum(events, now, length):\n    return sum(amount for time, amount in events if now - length < time <= now)\n\nprint(window_sum([(3, 10), (8, 20), (12, 5), (20, 100)], 18, 10))",
     "_e = [(12, 5), (3, 10), (20, 100), (8, 20)]\nassert window_sum(_e, 18, 10) is not None, 'nothing is returned yet'\nassert window_sum(_e, 18, 10) == 5, 'minute 8 is exactly 10 minutes ago: excluded here'\nassert window_sum(_e, 17, 10) == 25\nassert window_sum(_e, 20, 10) == 105, 'an event exactly now counts'\nassert window_sum(_e, 11, 100) == 30, 'the future does not count'\nassert window_sum([], 5, 5) == 0",
     ["A condition with two sides: `now - length < time <= now`.", "`sum(... for ... if ...)`"]),
]), concepts([
    ("The mean of a feature is the same in training and in operation. Can you be sure that there's no skew?", ["Yes, the mean says it all", "Yes, if there are enough rows", "No: the values can be swapped row by row, for example with different codes for the weekdays", "No, because means are always different"], 2, "Compare the same row twice. For the weekday, one calculation says 0 for Monday, and the other one 1: different everywhere, and nearly the same mean."),
    ("When can you do without a feature store?", ["If the model runs once per night and uses the same code as the training", "Never", "If there are more than ten teams", "If the features must be only seconds old"], 0, "Batch prediction with shared code has hardly any skew. The effort is only worth it with many live models that share features."),
    ("The nightly job that fills the online store has been failing for five days. What's the best behaviour?", ["The app goes on using the old values without saying anything", "The app sends 0 for everything", "The app is switched off", "Values above their maximum age are handled as gaps, and somebody is informed"], 3, "The model has practised gaps in training. Old values pretend to be fresh, and nobody notices anything."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which statements are true? Select all.", [0, 2, 4], "Skew isn't drift: the world has stayed the same. And the online store only has the latest value per key.", {"options": ["The mean used for standardizing must be delivered with the model", "Skew means that customers' behaviour has changed", "A point-in-time join only uses values that were known before the moment of the row", "The online store contains the entire history", "Logging the inputs in operation makes it possible to find skew"]}),
    ("numerical", "Numerical", r"History (day → value): $2 \to 30$, $6 \to 45$, $11 \to 60$. The values arrive one day later. What's the value for a training row on day $11$?", "45", r"The value of day 11 is only known on day 12. So the one from day 6.", {"tolerance": 0.001}),
    ("true-false", "Theory", "If the training and the test data were both joined with today's values, the test result shows the mistake.", 1, "False: both contain the same knowledge from the future, so the test looks excellent. Only operation shows it.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", "Payments at minute 1, 5, 9, 14, 15. How many lie in the window from minute 5 (exclusive) to 15 (inclusive)?", "3", "9, 14 and 15.", {"tolerance": 0.001}),
    ("mcq", "Intuition", "Before the team builds a system for features that are only seconds old, you want to know whether it's worth it. What do you do?", 3, "The curve of quality against delay can be calculated from the history, without a single new server.", {"options": ["Build it and look", "Ask what other companies use", "Take the newest technology", "Add an artificial delay to the features in the training data, and measure how much the quality falls"]}),
    ("numerical", "Numerical", "Training: mean 100, spread 20. The app gets the value 130. What must it give to the model?", "1.5", r"$\frac{130 - 100}{20}$.", {"tolerance": 0.001}),
    ("debugging", "Coding", "The model is excellent in the test and bad in operation. What's wrong with this training table?", 1, "`customers` contains today's state. For each case, you need the last value before `case_time`, for example with `pd.merge_asof`.", {"code": "customers = load_current_customer_table()\ncases = load_cases()          # customer, case_time, cancelled\ntable = cases.merge(customers, on='customer')\nmodel.fit(table[features], table['cancelled'])",
        "options": ["`merge` loses rows", "Old cases get today's values, so knowledge from the future", "`case_time` must be a feature", "The model needs more trees"]}),
    ("interpretation", "Practical", "You compare logged and recalculated inputs. *distance*: 0% different. *orders_30d*: 4% different, always with customers who ordered within the last hour. What does that mean?", 2, "The recalculation sees orders that hadn't reached the online store yet. Take this delay into account when building the training data.", {"options": ["The definition of orders_30d is wrong", "It's rounding", "The online store lags behind by about an hour: a question of freshness", "The customers are lying"]}),
    ("ordering", "Practical", "A definition is to be changed: *orders_30d* shall no longer count returns. Order the steps.", [2, 0, 3, 1], "Never change it underneath a running model. First side by side, then switch over, then tidy up.", {"items": ["Train and test a new model with v2", "Delete v1 as soon as no model needs it any more", "Create v2 beside v1, and calculate its history", "Switch over model and feature version together"]}),
    ("interview", "Intuition", "An interviewer asks: *\"Your model is much worse in production than in the offline test. What do you check?\"* Write your answer, then tick the points you covered.",
     ["Compares logged inputs with recalculated ones, row by row, and so separates skew from drift", "Checks the training data for knowledge from the future: joins with current values, delays, shuffled instead of time-based split", "Names lasting remedies: one definition for both, preprocessing packed together with the model, time stamps and versions, or logging the features at serving time"], "Say which test you'd do first, and what each possible result would mean. That's worth more than a long list.", {}),
])

STARTER = '''import bisect
import math


def as_of(history, moment, default=None):
    # TODO: history is a list of (time, value), sorted by time. The last value with time <= moment, or the default.
    pass


def training_table(events, histories, delay, default=0):
    # TODO: events is a list of (key, moment). histories is a list of dictionaries: key -> history (one per feature).
    # One row per event, one column per feature: the last value that was KNOWN at that moment
    # (each value becomes known "delay" time units after its time). Keys can be missing.
    pass


def window_count(times, now, length):
    # TODO: how many of the sorted times lie in the window  now - length < time <= now?  (bisect makes it fast)
    pass


def learn_state(rows):
    # TODO: for each column (mean, spread) of the known values (None = gap). Spread: divide by the number of values.
    # If the spread is 0, take 1.0.
    pass


def transform(row, state):
    # TODO: standardize with the SAVED state. A gap becomes 0.0 (the mean).
    pass


def skew_report(offline, online, tolerance=1e-6):
    # TODO: for each column the share of the rows in which the two values differ by more than the tolerance,
    # or in which exactly one of them is None
    pass


class FeatureStore:
    def __init__(self):
        self.data = {}

    def write(self, name, version, key, time, value):
        # TODO: remember the value. Events can arrive out of order! Never overwrite anything.
        pass

    def latest(self, name, version, key, now, max_age, default=None):
        # TODO: the last value with time <= now. If it's older than max_age (now - time > max_age), or there is none: default.
        # An unknown (name, version) is a mistake: KeyError.
        pass

    def table(self, features, events, max_age, default=None):
        # TODO: features is a list of (name, version), events a list of (key, moment). One row per event.
        pass


# ---- the demo ----
complaints = {"Asha": [(1, 1), (12, 2), (22, 6)], "Ravi": [(15, 4)]}
events = [("Asha", 5), ("Asha", 20), ("Ravi", 10), ("Ravi", 15)]
if training_table(events, [complaints], 0) is not None:
    print("today's values (wrong):  ", [[complaints[k][-1][1]] for k, t in events])
    print("known at that time:      ", training_table(events, [complaints], 0))
    print("known with one day delay:", training_table(events, [complaints], 1))
if learn_state([[1.0], [2.0]]) is not None and transform([1.0], [(0, 1)]) is not None:
    state = learn_state([[6.0, 1], [10.0, 3], [14.0, None]])
    print("state:", [(round(m, 2), round(s, 2)) for m, s in state], " 12 km becomes", round(transform([12.0, None], state)[0], 2))
if skew_report([[1.0]], [[1.0]]) is not None:
    offline = [[2.0, d % 7, None if d % 5 == 0 else 4.0] for d in range(100)]
    online = [[2.0, (d + 1) % 7, 0.0 if d % 5 == 0 else 4.0] for d in range(100)]
    print("skew per column (km, weekday, rating):", skew_report(offline, online))
store = FeatureStore()
for t, v in ((1, 1), (22, 6), (12, 2)):                       # the event from day 12 arrives late
    store.write("complaints", "v1", "Asha", t, v)
if store.data:
    print("training row for day 20:", store.table([("complaints", "v1")], [("Asha", 20)], 30))
    print("app on day 23:", store.latest("complaints", "v1", "Asha", 23, 7), "  app on day 40:", store.latest("complaints", "v1", "Asha", 40, 7, "too old"))
'''
M1 = """_h = [(1, 5), (4, 8), (10, 2)]
_a = as_of(_h, 9)
assert _a is not None, 'as_of returns nothing yet'
assert _a == 8 and as_of(_h, 10) == 2 and as_of(_h, 0) is None and as_of(_h, 0, 7) == 7 and as_of([(1, 0)], 2, 7) == 0, 'a 0 is a real value'
_c = {'Asha': [(1, 1), (12, 2), (22, 6)], 'Ravi': [(15, 4)]}
_v = {'Asha': [(3, 9)]}
_t = training_table([('Asha', 5), ('Asha', 20), ('Ravi', 10), ('Ravi', 15)], [_c, _v], 0)
assert _t is not None, 'training_table returns nothing yet'
assert _t == [[1, 9], [2, 9], [0, 0], [4, 0]]
assert training_table([('Asha', 12), ('Asha', 13), ('Ravi', 15)], [_c], 1, -1) == [[1], [2], [-1]], 'what happened today is only known tomorrow'
_w = window_count([3, 8, 12, 13, 20], 18, 10)
assert _w is not None, 'window_count returns nothing yet'
assert _w == 2 and window_count([3, 8, 12, 13, 20], 20, 10) == 3 and window_count([5, 5, 5], 5, 1) == 3 and window_count([], 5, 1) == 0"""
M2 = """import math
_s = learn_state([[6.0, 1, 7], [10.0, 3, 7], [14.0, None, 7]])
assert _s is not None, 'learn_state returns nothing yet'
assert len(_s) == 3 and math.isclose(_s[0][0], 10) and math.isclose(_s[0][1], math.sqrt(32 / 3)), 'divide by n'
assert tuple(_s[1]) == (2, 1) and _s[2][0] == 7 and _s[2][1] == 1.0, 'gaps do not count, and never divide by 0'
_t = transform([12.0, None, 9], [(10, 4), (2, 1), (7, 1.0)])
assert _t is not None, 'transform returns nothing yet'
assert list(_t) == [0.5, 0.0, 2.0]
_r = skew_report([[1.0, 0, None], [2.0, 1, None], [3.0, 2, 5.0], [4.0, 3, 5.0]], [[1.0, 1, None], [2.0, 2, 0.0], [3.0000000001, 3, None], [4.5, 4, 5.0]])
assert _r is not None, 'skew_report returns nothing yet'
assert list(_r) == [0.25, 1.0, 0.5], 'gap against gap is the same; gap against number is different'
assert list(skew_report([[1.0], [3.0]], [[1.4], [1.0]], 0.5)) == [0.5]"""
M3 = """_f = FeatureStore()
for _t, _v in ((5, 'b'), (1, 'a'), (9, 'c')):
    _f.write('x', 'v1', 'Asha', _t, _v)
_f.write('x', 'v2', 'Asha', 2, 'new')
_f.write('y', 'v1', 'Asha', 8, 80)
_f.write('y', 'v1', 'Ravi', 3, 30)
assert _f.latest('x', 'v1', 'Asha', 100, 1000) is not None, 'latest returns nothing yet'
assert _f.latest('x', 'v1', 'Asha', 100, 1000) == 'c' and _f.latest('x', 'v1', 'Asha', 6, 10) == 'b' and _f.latest('x', 'v1', 'Asha', 4, 10) == 'a', 'events arrive out of order'
assert _f.latest('x', 'v2', 'Asha', 100, 1000) == 'new', 'versions stay apart'
assert _f.latest('x', 'v1', 'Asha', 19, 10) == 'c' and _f.latest('x', 'v1', 'Asha', 20, 10, 'old') == 'old', 'exactly the maximum age is still allowed'
assert _f.latest('x', 'v1', 'Ravi', 5, 10) is None and _f.latest('x', 'v1', 'Asha', 0, 10) is None
_ok = False
try:
    _f.latest('z', 'v1', 'Asha', 5, 10)
except KeyError:
    _ok = True
assert _ok, 'an unknown feature is a mistake and not a gap'
_g = _f.table([('x', 'v1'), ('y', 'v1')], [('Asha', 6), ('Asha', 9), ('Ravi', 9)], 6, 0)
assert _g == [['b', 0], ['c', 80], [0, 30]]
_f.write('x', 'v1', 'Asha', 7, 'late')
assert _f.table([('x', 'v1')], [('Asha', 8), ('Asha', 6)], 100) == [['late'], ['b']] 
_n = FeatureStore()
_n.write('x', 'v1', 'k', 1, {'not': 'sortable'})
_n.write('x', 'v1', 'k', 1, {'second': 1})
assert _n.latest('x', 'v1', 'k', 1, 0) == {'second': 1}, 'same time: the one written later counts'"""

write_chapter(MODULE, "ap-feature-store", SLUG, "Feature Stores & Skew", [
    ("training-serving skew", "In operation, the model gets different inputs than in training, although the world is the same."),
    ("point-in-time join", "Each training row gets the last value that was known before its moment."),
    ("feature store", "A system with one definition per feature that fills an offline and an online store."),
    ("offline store", "The whole history of the features with time stamps, for training."),
    ("online store", "The latest value per key in fast memory, for answers in milliseconds."),
    ("freshness", "The time between something happening and the model being able to see it."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, """
**Build a small feature store.** In fewer than 80 lines, you'll get what large companies operate with whole teams: at least the core of it.

1. `as_of`, `training_table` and `window_count`: training rows that know nothing about the future.
2. `learn_state`, `transform` and `skew_report`: deliver what was learned, and find differences row by row.
3. `FeatureStore`: write, read live with a maximum age, and build training tables, all from the same history.

Then read the output. In the first three lines: which numbers does the wrong table contain that nobody could have known? Why does Ravi's last row change with one day of delay? And a question to think about: `latest` and `table` use the same code here. Which of the five reasons for skew from part 1 does that rule out, and which ones does it not?""", STARTER, [
    ("Time travel", "Only what was known at that moment.", M1), ("The same spoon", "Saved state and a comparison row by row.", M2), ("The store", "Versions, time stamps, maximum age.", M3)]))
