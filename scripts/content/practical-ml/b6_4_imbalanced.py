"""
Generates B6.4 "Imbalanced Data" (topics as in the scikit-learn user guide and Géron Ch. 3, written in our own words).

Run from the repo root:
    python3 scripts/content/practical-ml/b6_4_imbalanced.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import os
import sys
import types
import warnings

import numpy as np

warnings.simplefilter("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "practical-ml", "chapters", "04-imbalanced-data.json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6"


def run(code):
    """Runs the code in a real __main__ module, as in the browser (pickle needs that for classes)."""
    module, before, buf = types.ModuleType("__main__"), sys.modules["__main__"], io.StringIO()
    sys.modules["__main__"] = module
    try:
        with contextlib.redirect_stdout(buf):
            exec(code, module.__dict__)
    finally:
        sys.modules["__main__"] = before
    return buf.getvalue().rstrip("\n")


# Numbers used in the lesson (all checked)
assert 5 / (5 + 95) == 0.05 and 1000 / (2 * 50) == 10 and round(1000 / (2 * 950), 2) == 0.53 and 0.02 * 100 == 2 and 0.98 * 5 < 5
assert 2 / (2 + 38) == 0.05 and 0.5 / (0.5 + 0.5 * 9) == 0.1 and abs(0.9 / (0.9 + 0.1 * 9) - 0.5) < 1e-12 and 1 / (1 + 9) == 0.1
assert 8 * 100 + 40 * 5 == 1000 and 3 * 100 + 90 * 5 == 750 and 600 / (2 * 30) == 10 and 1 / (1 + 19) == 0.05 and 10 / (10 + 40) == 0.2
assert 20 * 50 == 1000 and 6 * 50 + 100 * 2 == 500 and 400 / (2 * 20) == 10 and abs(0.8 / (0.8 + 0.2 * 4) - 0.5) < 1e-12 and 30 + 0.1 * 2970 == 327
assert 2 + 0.25 * (6 - 2) == 3 and 4 + 0.25 * (8 - 4) == 5 and 3 / 60 == 0.05


def curve(t, r):
    s = lambda z: 1 / (1 + np.exp(-1.7 * z))
    return 20 * r * s(t - 2.5) + 980 * (1 - s(t))


_t = np.linspace(-1, 5, 6001)
LOW = {r: (round(float(_t[np.argmin(curve(_t, r))]), 1), int(round(float(curve(_t, r).min())))) for r in (1, 20, 50)}
print("cheapest thresholds", LOW)

TRACE_CODE = """y = [0, 0, 1, 0, 0, 0, 1, 0, 0, 0]
n, rare = len(y), sum(y)
w_rare = n / (2 * rare)
w_common = n / (2 * (n - rare))
balance = [rare * w_rare, (n - rare) * w_common]
threshold = round(w_common / (w_common + w_rare), 3)"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {x: (list(q) if isinstance(q, list) else q) for x, q in ns.items() if x != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[2]["vars"]["w_rare"] == 2.5 and TRACE[3]["vars"]["w_common"] == 0.625 and TRACE[5]["vars"]["threshold"] == 0.2
for step, note in zip(TRACE, ["Ten payments, two of them fake.", "Count both groups.", "Each rare example counts 2.5 times...", "...and each common one only 0.625 times.", "Now both groups have the same total weight.", "Deciding at 0.5 with these weights is like deciding at 0.2 without them. That's exactly the share of fakes."]):
    step["note"] = note

CODE_SAME = """import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(0)
def payments(n):
    y = (rng.random(n) < 0.02).astype(int)                 # 2% are fraud
    return rng.normal(size=(n, 4)) + 0.9 * y[:, None], y

(X, y), (X_test, y_test) = payments(20000), payments(20000)
plain = LogisticRegression().fit(X, y).predict_proba(X_test)[:, 1]
weighted = LogisticRegression(class_weight='balanced').fit(X, y).predict_proba(X_test)[:, 1]

def report(name, p, threshold):
    block = p >= threshold
    print(f'{name:<30} found {np.sum(block & (y_test == 1)):>3} of {y_test.sum()}, false alarms {np.sum(block & (y_test == 0)):>4}')

report('plain, threshold 0.5', plain, 0.5)
report('class weights, threshold 0.5', weighted, 0.5)
report('plain, threshold = 0.02', plain, y.mean())
print(f'AUC: plain {roc_auc_score(y_test, plain):.3f}, with class weights {roc_auc_score(y_test, weighted):.3f}')
print(f'average probability: plain {plain.mean():.3f}, with class weights {weighted.mean():.3f}, truth {y_test.mean():.3f}')"""

CODE_LEAK = """import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

rng = np.random.default_rng(0)
X, y = rng.normal(size=(400, 5)), np.repeat([1, 0], [40, 360])        # pure chance: nothing can be learned here!

def copy_rare(X, y):
    extra = rng.choice(np.flatnonzero(y == 1), np.sum(y == 0) - np.sum(y == 1))
    rows = np.concatenate([np.arange(len(y)), extra])
    return X[rows], y[rows]

def test(X, y, inside):
    scores = []
    for train, held_out in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        X_train, y_train = copy_rare(X[train], y[train]) if inside else (X[train], y[train])
        model = RandomForestClassifier(50, random_state=0).fit(X_train, y_train)
        scores.append(balanced_accuracy_score(y[held_out], model.predict(X[held_out])))
    return np.mean(scores)

print(f'copied before the split:       {test(*copy_rare(X, y), inside=False):.0%} balanced accuracy')
print(f'copied inside each fold only:  {test(X, y, inside=True):.0%} balanced accuracy')"""

OUT_SAME, OUT_LEAK = run(CODE_SAME), run(CODE_LEAK)
print(OUT_SAME, OUT_LEAK, sep="\n")

APPLY_STARTER = '''import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict


def total_cost(y, block, miss=100, alarm=5):
    # TODO: each fraud (y == 1) that isn't blocked costs `miss`,
    # each honest payment that is blocked costs `alarm`
    pass


def balanced_weights(y):
    # TODO: one weight for each row: n / (2 * size of its own class)
    pass


def cost_threshold(miss, alarm):
    # TODO: from which probability is blocking cheaper than letting through?
    pass


def undersample(X, y, keep, rng):
    # TODO: keep all the frauds, and each honest payment with the probability `keep`
    # (use rng.random(len(y)) < keep). Return X and y.
    pass


def correct(p, keep):
    # TODO: turn the probabilities of a model trained on undersampled data into real ones
    pass


def best_threshold(y, p, miss=100, alarm=5):
    # TODO: try each value in p as a threshold (block if p >= t), and also np.inf (block nothing).
    # Return the one with the lowest total cost.
    pass


def honest_probabilities(model, X, y):
    # TODO: cross_val_predict with StratifiedKFold(5, shuffle=True, random_state=0)
    # and method="predict_proba". Return only the column for fraud.
    pass


def payments(n, rng):
    X = np.column_stack([rng.normal(size=n), rng.random(n) < 0.2, rng.random(n) < 0.1, rng.normal(size=n)])   # amount, at night, new device, noise
    logit = -6.2 + 1.1 * X[:, 0] + 1.3 * X[:, 1] + 2.2 * X[:, 2]
    return X, (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)


rng = np.random.default_rng(3)
(X, y), (X_test, y_test) = payments(20000, rng), payments(20000, rng)
print(f"fraud: {y.mean():.1%} of the payments")
if total_cost([1], [0]) is not None:
    def show(name, block):
        print(f"{name:<38} accuracy {np.mean(block == y_test):.1%}  found {np.sum(block & (y_test == 1)):>3} of {y_test.sum()}  cost {total_cost(y_test, block):>6}")

    plain = LogisticRegression().fit(X, y).predict_proba(X_test)[:, 1]
    show("block nothing", plain > 2)
    show("plain model, threshold 0.5", plain >= 0.5)
    if balanced_weights(y) is not None and cost_threshold(100, 5) is not None:
        weighted = LogisticRegression().fit(X, y, sample_weight=balanced_weights(y)).predict_proba(X_test)[:, 1]
        show("balanced weights, threshold 0.5", weighted >= 0.5)
        show("plain model, threshold from the costs", plain >= cost_threshold(100, 5))
    small = undersample(X, y, 0.05, rng)
    if small is not None and correct(0.5, 0.05) is not None:
        p = LogisticRegression().fit(*small).predict_proba(X_test)[:, 1]
        print(f"undersampled: {len(small[1])} rows instead of {len(y)}")
        show("undersampled, not corrected", p >= cost_threshold(100, 5))
        show("undersampled, corrected", correct(p, 0.05) >= cost_threshold(100, 5))
    honest = honest_probabilities(LogisticRegression(), X, y)
    if honest is not None and best_threshold(y, honest) is not None:
        t = best_threshold(y, honest)
        show(f"plain model, threshold found: {t:.3f}", plain >= t)
'''
M1_TESTS = """import numpy as np
_c = total_cost(np.array([1, 1, 1, 0, 0]), np.array([True, False, False, True, False]))
assert _c is not None, 'total_cost returns nothing yet'
assert _c == 205, 'two missed frauds (200) and one false alarm (5)'
assert total_cost([1, 0, 0], [0, 1, 1], miss=7, alarm=2) == 11, 'use miss and alarm'
_w = balanced_weights(np.array([0, 0, 1, 0, 0, 0, 1, 0, 0, 0]))
assert _w is not None, 'balanced_weights returns nothing yet'
assert np.shape(_w) == (10,), 'one weight for each row'
assert np.allclose(np.asarray(_w)[[0, 2]], [0.625, 2.5]), 'n / (2 * size of its own class)'
_t = cost_threshold(95, 5)
assert _t is not None, 'cost_threshold returns nothing yet'
assert abs(_t - 0.05) < 1e-9, 'alarm / (alarm + miss)'"""
M2_TESTS = """import numpy as np
_X, _y = np.arange(10000).reshape(-1, 1), (np.arange(10000) % 50 == 0).astype(int)
_s = undersample(_X, _y, 0.1, np.random.default_rng(0))
assert _s is not None, 'undersample returns nothing yet'
_a, _b = _s
assert _b.sum() == 200, 'all the frauds must stay'
assert 850 < np.sum(_b == 0) < 1110, 'about 10% of the honest payments must stay'
assert len(_a) == len(_b) and np.array_equal(_y[_a[:, 0]], _b), 'X and y must still belong together'
_p = correct(np.array([0.5, 0.0, 1.0]), 0.1)
assert _p is not None, 'correct returns nothing yet'
assert np.allclose(_p, [1 / 11, 0, 1]), 'the odds must be multiplied by keep'
assert abs(correct(0.3, 1) - 0.3) < 1e-9, 'if everything was kept, nothing changes'"""
M3_TESTS = """import numpy as np
from sklearn.neighbors import KNeighborsClassifier
_y, _p = np.array([0, 0, 0, 1, 0, 1]), np.array([0.01, 0.02, 0.05, 0.2, 0.4, 0.9])
_t = best_threshold(_y, _p)
assert _t is not None, 'best_threshold returns nothing yet'
assert total_cost(_y, _p >= _t) == 5, 'with misses this expensive, both frauds must be found'
assert total_cost(_y, _p >= best_threshold(_y, _p, miss=1, alarm=5), 1, 5) == 1, 'use miss and alarm'
_t = best_threshold(np.array([0, 0, 1]), np.array([0.8, 0.9, 0.1]), miss=1, alarm=5)
assert _t > 0.9, 'sometimes it is cheapest to block nothing'
_g = np.random.default_rng(0)
_X, _z = _g.normal(size=(300, 2)), (_g.random(300) < 0.2).astype(int)
_m = KNeighborsClassifier(1)
_h = honest_probabilities(_m, _X, _z)
assert _h is not None, 'honest_probabilities returns nothing yet'
assert np.shape(_h) == (300,), 'only the column for fraud'
assert np.mean(_h == _z) < 0.95, 'each row must be predicted by a model that has not seen it'
_want = np.zeros(300)
for _a, _b in StratifiedKFold(5, shuffle=True, random_state=0).split(_X, _z):
    _want[_b] = KNeighborsClassifier(5).fit(_X[_a], _z[_a]).predict_proba(_X[_b])[:, 1]
assert np.allclose(honest_probabilities(KNeighborsClassifier(5), _X, _z), _want), 'use the given folds, and return probabilities, not only 0 and 1'"""
_sol = open(os.path.join(HERE, "solutions", "04-imbalanced-data.apply.py"), encoding="utf-8").read()
for _q in (M1_TESTS, M2_TESTS, M3_TESTS):
    run(_sol + "\n" + _q)
print(run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("def payments"):]))

# More numbers used in the lesson
assert abs(0.9 * 0.5 / (0.9 * 0.5 + 0.05 * 0.5) - 0.95) < 0.01 and abs(0.9 * 0.01 / (0.9 * 0.01 + 0.05 * 0.99) - 0.15) < 0.005
assert abs(0.3 / (0.3 + 0.7 * 10) - 0.041) < 0.001 and abs(0.72 / (0.72 + 0.28 * 99) - 0.025) < 0.001 and abs(0.8 / 4.8 - 1 / 6) < 1e-9
assert 200 * 60 + 1000 * 3 == 15000 and 100 * 60 + 4000 * 3 == 18000

P = lambda *steps: {"orientation": "horizontal", "steps": [{"id": f"s{i}", "label": a, "type": t, "status": s, "description": d} for i, (a, t, s, d) in enumerate(steps, 1)]}
chapter = {
    "id": "pm-imbalanced",
    "slug": "04-imbalanced-data",
    "title": "Imbalanced Data",
    "glossary": [
        {"term": "imbalanced data", "definition": "One class is much rarer than the other, for example 1 fraud in 100 payments."},
        {"term": "class weight", "definition": "A number that says how strongly the mistakes in one class count during training."},
        {"term": "undersampling", "definition": "Leaving out a part of the common class."},
        {"term": "oversampling", "definition": "Copying examples of the rare class, or inventing similar ones."},
        {"term": "threshold moving", "definition": "Leaving the model as it is, and changing only the probability from which you act."},
        {"term": "average precision", "definition": "The area under the precision-recall curve. Pure guessing reaches only the share of positives."},
    ],
    "stages": {
        "understand": {"blocks": [
            {"id": "u-story", "type": "story", "title": "The 99% Detector",
             "content": "Many of Meena's customers pay by phone and show her the confirmation on the screen. Last month, some of these screens were fake: about 1 in 100.\n\n\"I've built a detector!\" says the helper proudly. \"It's right 99% of the time.\"\n\nMeena is impressed. She holds a clearly fake screen in front of it. \"Real\", says the detector. She tries another fake one. \"Real.\" And another one. \"Real.\"\n\nHer niece looks at the code and bursts out laughing. It has only one line: `return \"real\"`.\n\n\"But it *is* right 99% of the time\", says the helper quietly.\n\n\"Yes\", says Meena. \"And it's worth nothing. What do I lose if I miss a fake one? A whole order. And if I check a real one twice? Ten seconds and a smile. So stop counting how often you're right. Count what your mistakes cost!\""},
            {"id": "u-idea", "type": "callout", "data": {"variant": "key-idea", "label": "Why accuracy lies",
             "body": "With **[[imbalanced data]]**, accuracy is almost only about the common class. With 1% fraud, \"never fraud\" is 99% correct.\n\nA model trained in the usual way often ends up close to that. This isn't a bug: if a payment has a 10% chance of being fraud, then \"probably honest\" is simply true.\n\nSo there are two separate questions:\n\n1. **How likely is it?** That's the job of the model.\n2. **What should I do?** That depends on what the mistakes cost.\n\nMost trouble with rare classes comes from mixing up these two."}},
            {"id": "u-viz-slider", "type": "visualizer", "title": "10 frauds among 200 payments", "data": {"lens": "threshold-slider", "visualizerData": {
                "scores": {"generate": {"nPos": 10, "nNeg": 190, "separation": 2, "seed": 5}}, "threshold": 0.5, "show": ["histogram", "confusion", "metrics"],
                "instructions": "First push the threshold all the way up: nothing is found any more, and the accuracy is still 95%. Then lower it step by step. You find more and more frauds, but the false alarms increase, too. Which position is the best? The picture alone can't tell you. You need the prices of the two mistakes."}}},
            {"id": "u-cost", "type": "callout", "data": {"variant": "theorem", "label": "The threshold comes from the costs",
             "body": "A missed fraud costs $M$, a false alarm costs $A$. If the probability of fraud is $p$, then block the payment as soon as\n\n$$p \\ge \\frac{A}{A + M}.$$\n\nWith $A = 5$ and $M = 95$, the threshold is $\\frac{5}{100} = 0.05$. So you already act when you're 95% sure that everything is fine! The usual threshold of 0.5 is only right if both mistakes cost the same.",
             "proof": "Letting the payment through costs $p \\cdot M$ on average. Blocking it costs $(1 - p) \\cdot A$. Blocking is cheaper if $(1 - p)A \\le pM$, so $A \\le p(A + M)$. Dividing by $A + M$ gives the rule."}},
            {"id": "u-we", "type": "worked-example", "title": "Block it or let it through?", "data": [
                {"label": "The payment", "content": "The model says: 2% fraud. A missed fraud costs 100, a false alarm costs 5."}, {"label": "Let it through", "content": "$0.02 \\cdot 100 = 2$ on average."},
                {"label": "Block it", "content": "$0.98 \\cdot 5 = 4.9$ on average."}, {"label": "Decision", "content": "Let it through. The threshold is $\\frac{5}{105} \\approx 0.048$, and 2% is below it."}],
             "meta": {"insight": "If a missed fraud cost 1,000 instead, letting it through would cost 20 on average. The same payment, the same probability, but a different decision."}},
            {"id": "u-viz-cost", "type": "visualizer", "title": "Where is the cheapest threshold?", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": -1, "max": 5, "label": "threshold on the score"}, "y": {"min": 0, "max": 1000, "label": "total cost (in false alarms)"},
                "params": [{"name": "r", "min": 1, "max": 50, "step": 1, "value": 20, "label": "a miss costs as much as this many false alarms"}],
                "functions": [{"expr": "20*r/(1 + exp(0 - 1.7*(x - 2.5))) + 980*(1 - 1/(1 + exp(0 - 1.7*x)))", "label": "total", "color": PURPLE},
                              {"expr": "20*r/(1 + exp(0 - 1.7*(x - 2.5)))", "label": "missed frauds", "color": ORANGE, "dashed": True},
                              {"expr": "980*(1 - 1/(1 + exp(0 - 1.7*x)))", "label": "false alarms", "color": BLUE, "dashed": True}],
                "instructions": "1,000 payments, 20 of them fraud. If you block too much (left), the false alarms get expensive. If you block too little (right), the missed frauds do. In between lies the cheapest point. With $r = 20$, it's near $1.6$. With $r = 50$, it moves left to about $1.2$: the more a miss costs, the earlier you should act. With $r = 1$, it's far to the right, and blocking almost nothing is best."}}},
            {"id": "u-fill", "type": "fill-step", "title": "Your turn: compare two detectors", "data": {"steps": [
                {"content": "A missed fraud costs 100, a false alarm costs 5. Detector A misses 8 frauds and gives 40 false alarms. Detector B misses 3 frauds and gives 90 false alarms."},
                {"blank": True, "prompt": "Detector A costs $\\;?$", "format": "numeric", "answer": "1000", "tolerance": 0.5},
                {"blank": True, "prompt": "Detector B costs $\\;?$", "format": "numeric", "answer": "750", "tolerance": 0.5},
                {"blank": True, "prompt": "How many mistakes does B make in total?", "format": "numeric", "answer": "93", "tolerance": 0.5}], "explanation": "B makes 93 mistakes instead of 48, so its accuracy is lower. Still, it's the better detector, because its mistakes are cheaper."}},
            {"id": "u-weights", "type": "callout", "data": {"variant": "definition", "label": "Tool 1: class weights",
             "body": "With a **[[class weight]]**, mistakes on rare examples count more during training. With `class_weight=\"balanced\"`, each class gets\n\n$$w = \\frac{n}{2 \\cdot n_{\\text{class}}}.$$\n\nWith 1,000 payments and 50 frauds, each fraud counts $\\frac{1000}{100} = 10$ times, and each honest payment about $0.53$ times. In total, both classes have the same weight.\n\nThat's like showing the model a world in which half of all payments are fraud. It becomes much more suspicious."}},
            {"id": "u-resample", "type": "callout", "data": {"variant": "definition", "label": "Tool 2: change the data",
             "body": "- **[[undersampling]]:** leave out a part of the common class. You lose information, but training gets much faster. With millions of honest payments, that's often a good deal.\n- **[[oversampling]]:** copy rare examples until there are enough. It works almost like class weights. But flexible models learn the copies by heart.\n- **SMOTE:** invent new rare examples *between* two similar real ones. From $(2, 4)$ and $(6, 8)$, a quarter of the way along, comes $(3, 5)$. That's sensible only if points in between are realistic, too. Between two categories, there's nothing.\n\nAll of this happens **only in the training data**. The test data must stay as rare as real life."}},
            {"id": "u-viz-pipe", "type": "visualizer", "title": "The right order", "data": {"lens": "pipeline", "visualizerData": P(
                ("Split", "data", "completed", "the test part stays as it is"), ("Resample", "transform", "completed", "only the training part"), ("Train", "model", "active", "on the changed mix"), ("Correct", "output", "pending", "back to the real mix"))}},
            {"id": "u-moving", "type": "callout", "data": {"variant": "key-idea", "label": "Tool 3: move the threshold",
             "body": "**[[threshold moving]]** is the simplest tool: train normally, and then act from 0.05 instead of 0.5. The model isn't changed at all.\n\nAnd now the surprise. For a logistic regression, tool 1 and tool 3 do *nearly the same*! In an experiment with 2% fraud (you'll run it soon):\n\n- balanced weights with the threshold 0.5 found 341 of 409 frauds, with 3,500 false alarms.\n- No weights with the threshold 0.02 found 341 of 409, with 3,511 false alarms.\n\nBoth models put the payments in practically the same order. Only the numbers on them are different."}},
            {"id": "u-correct", "type": "callout", "data": {"variant": "theorem", "label": "Balancing breaks the probabilities",
             "body": "After weighting or resampling, the model believes in a wrong world. Its \"50%\" no longer means 50%. If the rare class was made $w$ times stronger compared with the common one, you can calculate back:\n\n$$p = \\frac{q}{q + (1 - q)\\,w}$$\n\nHere, $q$ is the output of the model, and $p$ is the real probability. With $w = 9$, an output of $0.5$ really means $\\frac{0.5}{0.5 + 4.5} = 0.1$.\n\nIf you kept only a tenth of the honest payments, then $w = 10$.",
             "proof": "The odds (chance for, divided by chance against) of the balanced model are $w$ times too large, because the number of rare examples counts $w$ times (Bayes, B3.2). So divide: $\\frac{p}{1 - p} = \\frac{1}{w} \\cdot \\frac{q}{1 - q}$. Solving for $p$ gives the formula. It's exact for a perfect model, and a good approximation for real ones."}},
            {"id": "u-viz-correct", "type": "visualizer", "title": "What the model says and what it means", "data": {"lens": "function-plot", "visualizerData": {
                "x": {"min": 0, "max": 1, "label": "output of the balanced model"}, "y": {"min": 0, "max": 1, "label": "real probability"},
                "params": [{"name": "w", "min": 1, "max": 50, "step": 1, "value": 9, "label": "rare class made stronger by"}, {"name": "q", "min": 0, "max": 1, "step": 0.05, "value": 0.5, "label": "output"}],
                "functions": [{"expr": "x/(x + (1 - x)*w)", "label": "real probability", "color": PURPLE}, {"expr": "x", "label": "if you believed it", "color": GREY, "dashed": True}],
                "points": [{"x": "q", "y": "q/(q + (1 - q)*w)", "label": "you", "color": ORANGE}],
                "instructions": "With $w = 1$, nothing was changed, and the output is right. With $w = 9$, an output of $0.9$ means only a real chance of $0.5$. With $w = 50$, nearly everything in the middle is close to 0. Never show such an output to anybody as \"the probability\"."}}},
            {"id": "u-prediction", "type": "prediction-prompt", "content": "You copy the rare examples until both classes are equally large. *Then* you run a 5-fold cross-validation with a random forest. What happens?",
             "data": {"options": ["The result is honest", "The result is far too good", "The result is far too bad", "The forest can't be trained"], "answer": "The result is far too good.", "explanation": "Copies of the same example land in the training part and in the test part. The forest simply recognizes them. In the experiment in the next stage, the data is pure chance, and still 99% is reported. Copy inside each fold, and you get the honest 49%."}},
            {"id": "u-counter", "type": "counterexample", "title": "Balanced, and more expensive than doing nothing",
             "meta": {"misconception": "With rare classes, you should always balance the data first.",
                      "correction": "In the Apply stage, a missed fraud costs 100 and a false alarm costs 5. Blocking nothing at all costs 18,800. The model with balanced weights and the threshold 0.5 finds most of the frauds, but it annoys thousands of honest customers, and costs 23,550. That's worse than having no model! The plain model with the threshold from the costs needs only 13,165. Balanced weights silently assume that a miss is as much more expensive as the class is rarer. That's rarely exactly true."}},
            {"id": "u-metrics", "type": "callout", "data": {"variant": "definition", "label": "What to measure instead",
             "body": "- **Total cost**, if you know the prices. It's the clearest number, and everybody understands it.\n- **Recall at a fixed number of alarms.** \"Our team can check 50 cases a day. How many frauds are among them?\"\n- **[[average precision]]**: the area under the curve of precision and recall. Be careful when you compare: pure guessing gives the share of positives. With 1% fraud, a value of 0.3 is already 30 times better than guessing.\n- **AUC** (B1.6) tells you how well the model sorts. With rare classes, it can look wonderful although most alarms are wrong.\n\nAnd always count the positives in your test data. A recall measured on 8 frauds jumps by 12 points with each single one."}},
            {"id": "u-qc", "type": "quick-check", "data": {"question": "A miss costs 38, a false alarm costs 2. From which probability should you raise the alarm?", "format": "numeric", "answer": "0.05", "tolerance": 0.001, "explanation": "$\\frac{2}{2 + 38} = \\frac{2}{40} = 0.05$."}},
            {"id": "u-table", "type": "comparison", "title": "Which tool, and when?", "data": {"headers": ["Tool", "Good for", "Careful"], "items": [
                ["Move the threshold", "always try this first", "needs decent probabilities"], ["Class weights", "models without good probabilities; if a model ignores the rare class", "outputs are shifted"], ["Undersampling", "huge amounts of data", "outputs are shifted, information is lost"], ["Copies or SMOTE", "models that don't accept weights", "only inside the folds"], ["Collect more rare cases", "nearly always the best", "costs time and money"]]}},
            {"id": "u-pitfall-test", "type": "pitfall", "meta": {"misconception": "I balanced the test data too, so that the evaluation is fair.",
                "correction": "Then you're testing a world that doesn't exist. Say a detector finds 90% of the frauds and raises a false alarm for 5% of the honest payments. In a balanced test, the precision is about 95%. In real life with 1% fraud, it's about 15%! The recall stays the same, but the precision and the costs change completely. The test data must have the real mix."}},
            {"id": "u-pitfall-choose", "type": "pitfall", "meta": {"misconception": "I try all the thresholds on the test data and report the lowest cost.",
                "correction": "The threshold is a setting like any other. Whoever chooses it on the test data has adapted to that data. Choose it with the predictions from a cross-validation on the training data (`cross_val_predict`), and then test once. Or calculate it from the costs. In the Apply stage, the calculated one is even slightly better than the one found by searching, because with so few frauds, the search also follows chance."}},
            {"id": "u-deeper", "type": "go-deeper", "title": "When it gets really rare",
             "content": "**Check the probabilities.** The rule $\\frac{A}{A + M}$ only works if 5% really means 5%. Draw a calibration curve: among all the payments with an output near 5%, how many were fraud? If it doesn't fit, use `CalibratedClassifierCV`.\n\n**Different prices for each case.** A fraud over 5 costs less than one over 5,000. Then block if $p \\cdot \\text{amount} \\ge (1 - p) \\cdot A$. Each payment gets its own threshold.\n\n**Focal loss.** In deep learning, easy examples are often given less weight: $-(1 - p)^\\gamma \\log p$. This was invented for finding objects in images, where nearly every spot is just background.\n\n**Almost no examples.** With 5 frauds, no trick helps. Then describe what's *normal*, and look for outliers (B5.5), or write simple rules together with an expert.\n\n**Boosting with rare classes.** `scale_pos_weight` in XGBoost works like a class weight. The probabilities are shifted there, too.\n\n**Trees.** For a single tree with pure leaves, moving the threshold hardly helps, because its probabilities are nearly all 0 or 1. Forests and boosting are better here.\n\n**The delay.** Fraud is often only discovered weeks later. So your newest \"honest\" payments aren't all honest. Leave out the last weeks from the training, or wait.",
             "data": {"level": "advanced"}},
            {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
             "content": "**Rare is normal.** Fraud, illnesses, machine failures, customers who leave, clicks on an advertisement: the interesting class is nearly always the rare one.\n\n**Advertising.** For click predictions, most of the examples without a click are often left out, because there are so many of them. Afterwards, the probabilities are corrected with exactly the formula from this chapter, because the price of an advertisement depends on them.\n\n**Medicine.** For a first screening, a low threshold is chosen: better ten second examinations too many than one missed illness. For a risky operation, it's the other way round.\n\n**Alarm fatigue.** If nineteen of twenty alarms are wrong, people start to ignore them, and then also the twentieth. So false alarms cost more than their few minutes.\n\n**Fairness.** Being wrongly blocked costs a real person time, and sometimes much more. Check whether false alarms hit one group more often than others, and give people a simple way to object."},
            {"id": "u-summary", "type": "summary", "data": {"points": ["With rare classes, high accuracy says almost nothing.", "Separate the probability (model) from the decision (costs).", "The best threshold follows from the prices of the two mistakes.",
                "Class weights and resampling mostly shift the threshold, and break the probabilities.", "Resample only the training part, inside each fold.", "The test data keeps the real mix.", "Measure the cost, or precision and recall. And collect more rare cases."],
                "formulas": ["t = \\frac{A}{A + M}", "w = \\frac{n}{2\\,n_{\\text{class}}}", "p = \\frac{q}{q + (1 - q)w}"]}},
        ]},
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Balanced weights by hand", "data": {"code": TRACE_CODE, "trace": TRACE, "predict": [{"atStep": 2, "variable": "w_rare", "answer": "2.5"}, {"atStep": 5, "variable": "threshold", "answer": "0.2"}]}},
                {"id": "r-code-same", "type": "runnable-code", "title": "Weights or threshold? The same thing twice", "data": {"code": CODE_SAME, "editable": True, "packages": ["numpy", "scikit-learn"], "expectedOutput": OUT_SAME}},
                {"id": "r-code-leak", "type": "runnable-code", "title": "Copies that give everything away", "data": {"code": CODE_LEAK, "editable": True, "packages": ["numpy", "scikit-learn"], "expectedOutput": OUT_LEAK}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw", "data": {"mode": "math", "lines": ["We have 10,000 payments, 100 of them fraud. 20% are set aside for the test.", "In the training part, we keep all the frauds and a tenth of the honest payments.", "The model says 30% for a new payment. So the real chance of fraud is 30%.", "A miss costs 95 and a false alarm 5, so we act from a real probability of 5%."],
                    "errorLine": 2, "explanation": "The model was trained on a changed mix. The real chance is $\\frac{0.3}{0.3 + 0.7 \\cdot 10} \\approx 0.04$. That's below 5%, so the payment goes through."}},
                {"id": "r-matching", "type": "matching", "title": "Match the situation to the step", "data": {
                    "left": ["The prices of both mistakes are known", "50 million honest payments, training takes days", "The model accepts neither weights nor thresholds", "Only 6 frauds in total", "The team can check 50 cases a day"],
                    "right": ["Calculate the threshold $\\frac{A}{A + M}$", "Undersample, then correct the output", "Copy rare examples inside each fold", "Look for outliers and collect more cases", "Measure the recall among the 50 highest scores"], "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]], "explanation": "First ask what the decision looks like, and then choose the tool."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall", "data": {"shuffle": True, "cards": [
                    {"front": "1% fraud. How accurate is \"never fraud\"?", "back": "99%, and useless."}, {"front": "The threshold from the costs?", "back": "False alarm, divided by false alarm plus miss."},
                    {"front": "The balanced weight of a class?", "back": "$\\frac{n}{2 \\cdot n_{\\text{class}}}$ (with two classes)."}, {"front": "What do weights do to the probabilities?", "back": "They become too high for the rare class."},
                    {"front": "Where may you resample?", "back": "Only in the training part, inside each fold."}, {"front": "What does SMOTE do?", "back": "It invents rare examples between two similar real ones."}, {"front": "The average precision of pure guessing?", "back": "The share of positives."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back", "data": {"prompt": "In 2–4 sentences, explain to Meena's helper why his 99% detector is worthless, and what he should do instead.", "minChars": 80,
                    "modelAnswer": "Only 1 in 100 screens is fake, so always saying \"real\" is right 99 times, but it never finds a single fake one. What counts is what the mistakes cost: a missed fake costs a whole order, and a second look only a few seconds. So the detector should estimate how likely a fake is, and raise the alarm even at a small probability. Then he should add up the cost on normal, real-life days.",
                    "rubric": ["The common class dominates the accuracy", "The two mistakes have different costs", "Lower threshold, or measure costs or recall"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator", "instruction": "Of 100,000 payments, 500 are fraud. A miss costs 60, a false alarm 3. Model A: 300 found, 1,000 false alarms. Model B: 400 found, 4,000 false alarms. Which one is cheaper? And what does it cost to block nothing?",
                 "solution": "A: $200 \\cdot 60 + 1000 \\cdot 3 = 15{,}000$. B: $100 \\cdot 60 + 4000 \\cdot 3 = 18{,}000$. Blocking nothing: $500 \\cdot 60 = 30{,}000$. So A is the cheapest, although B finds more. The additional 100 frauds save 6,000, but cost 3,000 more false alarms, which is 9,000."},
                {"id": "r-p2", "iconName": "calculator", "instruction": "You kept all the frauds and 5% of the honest payments. The model says 0.8 for a new payment. What's the real probability? A miss costs 100, a false alarm 5. What do you do?",
                 "solution": "$w = \\frac{1}{0.05} = 20$. $p = \\frac{0.8}{0.8 + 0.2 \\cdot 20} = \\frac{0.8}{4.8} \\approx 0.17$. The threshold is $\\frac{5}{105} \\approx 0.048$. So block it. An output of 0.8 sounded almost certain, but in truth, five out of six such payments are honest. That's why the message to the customer should be friendly."},
                {"id": "r-p3", "iconName": "help", "instruction": "A colleague reports: \"With SMOTE, my F1 score went from 0.35 to 0.91!\" Which three questions do you ask?",
                 "solution": "1. Did you use SMOTE before the split or before the cross-validation? Then invented points between test examples ended up in the training. 2. Was the test data also balanced? Then the precision, and with it the F1 score, is far too high compared with real life. 3. Did you also try the old model with a different threshold? F1 depends strongly on the threshold, and 0.5 was probably a bad choice for the old model. Only if the new model wins with an untouched test set and with a good threshold for both, SMOTE has really helped."},
            ],
        },
        "practice": {"tabs": {
            "math": {"questions": [
                {"id": "pm-1", "type": "math-numerical", "question": "A miss costs 19, a false alarm costs 1. What's the best threshold?", "answer": "0.05", "tolerance": 0.001, "hint": "$\\frac{1}{1 + 19}$"},
                {"id": "pm-2", "type": "math-numerical", "question": "600 rows, 30 of them positive. Which balanced weight does each positive row get?", "answer": "10", "tolerance": 0.001, "hint": "$\\frac{600}{2 \\cdot 30}$"},
                {"id": "pm-3", "type": "math-numerical", "question": "20 frauds. A miss costs 50, a false alarm 2. A model finds 14 frauds and gives 100 false alarms. What does it cost in total?", "answer": "500", "tolerance": 0.5, "hint": "$6 \\cdot 50 + 100 \\cdot 2$"},
                {"id": "pm-4", "type": "math-numerical", "question": "The rare class was made 4 times stronger. The model says $0.8$. What's the real probability?", "answer": "0.5", "tolerance": 0.001, "hint": "$\\frac{0.8}{0.8 + 0.2 \\cdot 4}$"},
                {"id": "pm-5", "type": "math-numerical", "question": "3,000 rows, 30 of them positive. You keep all the positives and 10% of the others. How many rows remain (on average)?", "answer": "327", "tolerance": 0.5, "hint": "$30 + 0.1 \\cdot 2970$"},
            ]},
            "coding": {"questions": [
                {"id": "pc-1", "type": "code-completion", "instruction": "Write `should_block(p, miss, alarm)`: `True` if blocking costs less on average than letting the payment through (or the same).",
                 "initialCode": "def should_block(p, miss, alarm):\n    # TODO: compare the two average costs\n    pass\n\nprint(should_block(0.02, 100, 5), should_block(0.02, 1000, 5))",
                 "solution": "def should_block(p, miss, alarm):\n    return (1 - p) * alarm <= p * miss\n\nprint(should_block(0.02, 100, 5), should_block(0.02, 1000, 5))", "expected": "False True",
                 "tests": "assert should_block(0.02, 100, 5) is not None, 'nothing is returned yet'\nassert not should_block(0.02, 100, 5)\nassert should_block(0.02, 1000, 5)\nassert should_block(0.5, 1, 1), 'the same cost: block'\nassert not should_block(0.4, 1, 1) and should_block(0.06, 95, 5) and not should_block(0.04, 95, 5)", "hints": ["Letting it through costs `p * miss`. Blocking costs `(1 - p) * alarm`."]},
                {"id": "pc-2", "type": "code-completion", "instruction": "Write `found_among_top(scores, y, k)`: which share of all the frauds (`y` is 1) is among the `k` payments with the highest scores?",
                 "initialCode": "def found_among_top(scores, y, k):\n    # TODO\n    pass\n\nprint(found_among_top([0.9, 0.1, 0.8, 0.3, 0.7], [1, 0, 0, 1, 1], 3))",
                 "solution": "def found_among_top(scores, y, k):\n    ranked = sorted(range(len(y)), key=lambda i: scores[i], reverse=True)\n    return sum(y[i] for i in ranked[:k]) / sum(y)\n\nprint(found_among_top([0.9, 0.1, 0.8, 0.3, 0.7], [1, 0, 0, 1, 1], 3))", "expected": "0.6666666666666666",
                 "tests": "_r = found_among_top([0.9, 0.1, 0.8, 0.3, 0.7], [1, 0, 0, 1, 1], 3)\nassert _r is not None, 'nothing is returned yet'\nassert abs(_r - 2 / 3) < 1e-9, 'two of the three frauds are in the top 3'\nassert found_among_top([0.2, 0.9], [1, 0], 1) == 0\nassert found_among_top([0.2, 0.9, 0.1], [1, 1, 0], 2) == 1", "hints": ["Sort the row numbers by their score, the highest first, and count the frauds in the first `k`."]},
            ]},
            "concept": {"questions": [
                {"id": "pcon-1", "question": "Your logistic regression with 1% positives never says \"positive\". What do you try first?", "options": ["A neural network", "SMOTE before the split", "A lower threshold, calculated from the costs", "Deleting the positives"], "correctAnswer": 2, "explanation": "Its probabilities may be perfectly fine. Only 0.5 is the wrong place to decide."},
                {"id": "pcon-2", "question": "Why must the test data keep its real mix?", "options": ["Because precision and cost depend on how rare the positives are", "Because the recall would change", "Because the model would be trained on it", "Because it would be too small"], "correctAnswer": 0, "explanation": "With more positives than in real life, the precision looks far too good."},
                {"id": "pcon-3", "question": "Two models have average precisions of 0.4 on data with 1% positives, and 0.6 on *other* data with 50% positives. Which one is more impressive?", "options": ["The second, because 0.6 is larger", "Both are equal", "Neither can be judged at all", "The first, because guessing would only give 0.01 there"], "correctAnswer": 3, "explanation": "0.4 is 40 times better than guessing. 0.6 is only slightly better than the 0.5 of guessing."},
            ]},
        }},
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory", "question": "Which statements are true? Select all.", "options": ["With 1% positives, 99% accuracy can be worthless", "The best threshold is always 0.5", "Balanced class weights shift the predicted probabilities", "The test data should be balanced, too", "Oversampling belongs inside each fold"], "correctAnswer": [0, 2, 4], "explanation": "The threshold depends on the costs, and the test data keeps the real mix."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical", "question": "A miss costs 40, a false alarm costs 10. From which probability should you act?", "correctAnswer": "0.2", "tolerance": 0.001, "explanation": "$\\frac{10}{50} = 0.2$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory", "question": "For a logistic regression, balanced class weights usually make the model sort the examples much better.", "options": ["True", "False"], "correctAnswer": 1, "explanation": "False: the order stays nearly the same, and so does the AUC. Mostly, only the threshold is shifted."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical", "question": "400 rows, 20 of them positive. Which balanced weight does each positive row get?", "correctAnswer": "10", "tolerance": 0.001, "explanation": "$\\frac{400}{2 \\cdot 20} = 10$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition", "question": "Rare rows were copied before the cross-validation. Why is the result far too good?", "options": ["Because the forest gets more trees", "Because copies change the labels", "Because the data becomes larger", "Because copies of the same row are in the training part and in the test part"], "correctAnswer": 3, "explanation": "The model recognizes rows it has already seen."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical", "question": "The rare class was made 9 times stronger in training. The model says $0.5$. What's the real probability?", "correctAnswer": "0.1", "tolerance": 0.001, "explanation": "$\\frac{0.5}{0.5 + 0.5 \\cdot 9} = 0.1$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding", "question": "The app shows \"72% risk of fraud\" for quite ordinary payments. What's the reason?", "code": "model = LogisticRegression(class_weight=\"balanced\")\nmodel.fit(X_train, y_train)          # 1% fraud\nrisk = model.predict_proba(X_new)[:, 1]\nprint(f\"{risk[0]:.0%} risk of fraud\")",
             "options": ["`predict_proba` returns random numbers", "The balanced weights make the outputs far too high; correct them, or train without weights", "The column should be 0", "There are too few features"], "correctAnswer": 1, "explanation": "With 1% fraud, $w = 99$. So 72% really means about 2.5%."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical", "question": "A new detector finds 95% of the frauds instead of 80%, but it also raises ten times as many false alarms. Is it better?", "options": ["Yes, recall is all that counts", "No, false alarms are always worse", "Compare the total costs; it depends on the prices and on how rare fraud is", "Only the accuracy can decide that"], "correctAnswer": 2, "explanation": "Without the prices of the two mistakes, the question has no answer."},
            {"id": "q9", "type": "ordering", "dimension": "Practical", "question": "Order the steps for a problem with a rare class.", "items": ["Train a plain model with good probabilities", "Find out what a miss and a false alarm cost", "Test once on data with the real mix", "Set the threshold with the costs or with cross-validation"], "correctAnswer": [1, 0, 3, 2], "explanation": "Costs, model, threshold, test."},
            {"id": "q10", "type": "interview", "dimension": "Intuition", "question": "An interviewer asks: *\"Only 1% of your data is positive. How do you deal with that?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["Accuracy is misleading; I use the cost, precision and recall, or average precision, on test data with the real mix",
                               "I train a model with good probabilities first, and set the threshold from the costs of a miss and a false alarm",
                               "Class weights and resampling are further tools, but they shift the probabilities, and resampling may only happen inside the training folds"], "explanation": "The right measure, the right decision, and the tools with their side effects."},
        ]},
        "apply": {
            "instruction": "**Fix the fraud detector.** In 20,000 payments, fewer than 1% are fraud. A missed fraud costs 100, and a false alarm costs 5.\n\n1. `total_cost`, `balanced_weights`, `cost_threshold`: count what matters, and prepare two tools.\n2. `undersample` and `correct`: train with much less data, and repair the probabilities.\n3. `best_threshold` and `honest_probabilities`: find the threshold without looking at the test data.\n\nThen read the table. Look at the accuracy first, and then at the cost. Which model has the best accuracy? Which one costs more than having no model at all? And how well does the model do that has only seen about 1,100 rows?",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Count what matters", "description": "Costs, weights and a threshold.", "tests": M1_TESTS},
                {"id": "m2", "title": "Less data, honest numbers", "description": "Undersample and correct.", "tests": M2_TESTS},
                {"id": "m3", "title": "Find the threshold", "description": "With cross-validation, not with the test data.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], (_q["id"], run(_q["solution"]))

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
