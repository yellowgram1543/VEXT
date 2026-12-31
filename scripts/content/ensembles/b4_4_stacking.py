"""
Generates B4.4 "Voting and Stacking" (topics as in Géron Ch. 7, written in our own words).

Run from the repo root:
    python3 scripts/content/ensembles/b4_4_stacking.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "ensembles", "chapters", "04-voting-and-stacking.json")
PURPLE, ORANGE, GREY, BLUE = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


_ns = {}
_sol = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "04-voting-and-stacking.apply.py"), encoding="utf-8").read()
exec(_sol, _ns)
GIVEN = _sol[_sol.index("import numpy"):_sol.index("# ---- Solution ----")].rstrip()

# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
close = lambda a, b, tol=5e-4: abs(a - b) < tol
mean = lambda *v: sum(v) / len(v)
mix = lambda w, s1, s2, rho: w * w * s1 + (1 - w) ** 2 * s2 + 2 * w * (1 - w) * rho * math.sqrt(s1 * s2)
assert close(mean(0.9, 0.4, 0.4), 0.567) and close((0.9 + 0.4 + 2 * 0.4) / 4, 0.525)
assert mix(0.5, 1, 4, 0) == 1.25 and close(mix(0.8, 1, 4, 0), 0.8) and mix(0.5, 4, 4, 0) == 2 and mix(0.5, 4, 4, 0.5) == 3
assert close(mix(0.5, 1, 1, 0), 0.5) and close(mix(0.5, 1, 1, 0.9), 0.95)
assert close(mean(0.8, 0.4, 0.45), 0.55) and close(mean(0.95, 0.45, 0.4), 0.6) and close(mean(0.3, 0.6, 0.9), 0.6) and close(mean(0.9, 0.4, 0.2), 0.5)
assert close(0.8 * 10 + 0.2 * 20, 12) and 3 * 5 + 3 == 18 and 4 * 10 == 40

TRACE_CODE = """chai = [0.9, 0.4, 0.4]
votes = [p > 0.5 for p in chai]
hard = sum(votes) / 3
soft = round(sum(chai) / 3, 3)
trust = [1, 1, 2]
total = sum(t * p for t, p in zip(trust, chai))
weighted = round(total / sum(trust), 3)"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, ns)
        trace.append({"line": i, "vars": {x: (list(c) if isinstance(c, list) else round(c, 3) if isinstance(c, float) else c)
                                          for x, c in ns.items() if x != "__builtins__"}})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[3]["vars"]["soft"] == 0.567 and TRACE[6]["vars"]["weighted"] == 0.525
for step, note in zip(TRACE, [
        "Three models give their probability for chai.",
        "Hard voting: only yes or no counts.",
        "One of three votes: coffee wins.",
        "Soft voting: the mean of the probabilities. Now chai wins, because one model was very sure.",
        "We trust the third model twice as much.",
        "Each probability times its trust.",
        "Divide by the sum of the trust, and not by 3."]):
    step["note"] = note

CODE_DIVERSE = """import math, random
random.seed(2)

def rmse(errors):
    return math.sqrt(sum(e * e for e in errors) / len(errors))

def team(size, shared):
    # each forecaster is wrong by 5 cups on average. "shared" is the part of the error they all have in common
    result = []
    for _ in range(4000):
        common = random.gauss(0, 1)
        each = [5 * (math.sqrt(shared) * common + math.sqrt(1 - shared) * random.gauss(0, 1)) for _ in range(size)]
        result.append(sum(each) / size)
    return rmse(result)

print('forecasters   different mistakes   half in common   nearly the same mistakes')
for size in [1, 2, 3, 5, 20]:
    print(f'{size:>11}   {team(size, 0):>18.2f}   {team(size, 0.5):>14.2f}   {team(size, 0.95):>24.2f}')"""

CODE_LEAK = """import random
random.seed(3)

def customers(n):                        # x > 0 means chai, but 25% order something else
    rows = []
    for _ in range(n):
        x = random.uniform(-1, 1)
        rows.append((x, int((x > 0) != (random.random() < 0.25))))
    return rows

def parrot(train):                       # repeats what the nearest known customer ordered
    return lambda x: min(train, key=lambda r: abs(r[0] - x))[1]

def rule(train):                         # a simple, sensible model
    return lambda x: int(x > 0)

def accuracy(predict, rows):
    return sum(predict(x) == y for x, y in rows) / len(rows)

train, test = customers(300), customers(2000)

print('How good do the two look to the boss?      parrot    rule')
print(f'on their own training data:                 {accuracy(parrot(train), train):.1%}   {accuracy(rule(train), train):.1%}')

out_of_fold = [0, 0]
for k in range(5):                       # five folds: judge only on customers the model hasn't seen
    seen, new = [r for i, r in enumerate(train) if i % 5 != k], train[k::5]
    out_of_fold[0] += accuracy(parrot(seen), new) / 5
    out_of_fold[1] += accuracy(rule(seen), new) / 5
print(f'out of fold:                                {out_of_fold[0]:.1%}    {out_of_fold[1]:.1%}')
print(f'the truth, on 2000 new customers:           {accuracy(parrot(train), test):.1%}    {accuracy(rule(train), test):.1%}')"""

OUT_DIVERSE, OUT_LEAK = run(CODE_DIVERSE), run(CODE_LEAK)
print(OUT_DIVERSE, OUT_LEAK, sep="\n")
assert "100.0%" in OUT_LEAK.split("\n")[1]

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = GIVEN + '''


# ---- Your part ----
def hard_vote(P):
    # TODO: P has one row per example and one column per model, with the probabilities of class 1.
    # Each model votes 1 if its probability is above 0.5. Return 1 where more than half of the models say 1, else 0.
    pass


def soft_vote(P, weights=None):
    # TODO: the mean probability of each row, or the weighted mean if weights are given
    pass


def out_of_fold(fitters, X, y, folds):
    # TODO: folds[i] is the fold number of example i. For each fold: train every model on all the OTHER folds,
    # and predict this fold. Return an array: one row per example, one column per model.
    pass


def log_odds(P):
    # TODO: limit P to the range 0.02 to 0.98, and return ln(p / (1 - p))
    pass


def fit_stack(fitters, X, y, folds):
    # TODO: 1. the boss: fit_logistic on the log_odds of the out-of-fold predictions
    #       2. train every model again on ALL the data
    # Return (list of the trained models, boss)
    pass


def stack_predict(stack, X):
    # TODO: predictions of all the models -> log_odds -> boss
    pass


def customers(n, rng):
    X = rng.normal(size=(n, 4))
    ring = X[:, 2] ** 2 + X[:, 3] ** 2 < 1.2                      # one part is a circle...
    s = 2 * (X[:, 0] + X[:, 1]) + 5 * ring - 2                    # ...and one part is a straight line
    return X, (rng.random(n) < 1 / (1 + np.exp(-s))).astype(int)


rng = np.random.default_rng(1)
(X, y), (X_test, y_test) = customers(500, rng), customers(4000, rng)
fitters, names = [fit_logistic, fit_knn, fit_tree], ["logistic", "kNN", "tree"]
P = np.column_stack([fit(X, y)(X_test) for fit in fitters])
right = lambda p: round(float(np.mean((p > 0.5) == y_test)), 3)
for name, p in zip(names, P.T):
    print(f"{name:<12} {right(p)}")
if hard_vote(P) is not None:
    print("hard voting ", right(hard_vote(P)))
    print("soft voting ", right(soft_vote(P)))
    stack = fit_stack(fitters, X, y, rng.permutation(len(y)) % 5)
    if stack is not None:
        print("stacking    ", right(stack_predict(stack, X_test)))
        print("the boss trusts:", dict(zip(names, stack[1].weights.round(2).tolist())))
'''
M1_TESTS = """import numpy as np
_P = np.array([[0.9, 0.4, 0.4], [0.6, 0.6, 0.1], [0.2, 0.3, 0.9], [0.5, 0.9, 0.5]])
assert hard_vote(_P) is not None, 'hard_vote returns nothing yet'
assert list(hard_vote(_P)) == [0, 1, 0, 0], 'count the models above 0.5. Exactly 0.5 is not above'
assert list(hard_vote(np.array([[0.9, 0.1], [0.9, 0.8]]))) == [0, 1], '1 of 2 is not more than half'
assert soft_vote(_P) is not None, 'soft_vote returns nothing yet'
assert np.allclose(soft_vote(_P), [1.7 / 3, 1.3 / 3, 1.4 / 3, 1.9 / 3]), 'one mean per row'
assert np.allclose(soft_vote(_P, [1, 1, 2])[0], 0.525), 'divide by the sum of the weights'"""
M2_TESTS = """import numpy as np
_X = np.arange(6.0).reshape(-1, 1)
_y = np.array([1.0, 0, 1, 1, 0, 0])
_seen = []
def _mean(X, y):
    _seen.append(tuple(X[:, 0]))
    return lambda Q: np.full(len(Q), y.mean())
def _first(X, y):
    return lambda Q: Q[:, 0] + X[0, 0]
_P = out_of_fold([_mean, _first], _X, _y, np.array([0, 1, 2, 0, 1, 2]))
assert _P is not None, 'out_of_fold returns nothing yet'
assert _P.shape == (6, 2) and sorted(_seen) == [(0, 1, 3, 4), (0, 2, 3, 5), (1, 2, 4, 5)], 'train on all the OTHER folds'
assert np.allclose(_P[:, 0], [0.25, 0.75, 0.5, 0.25, 0.75, 0.5]), 'the predictions must land in the rows of their fold'
assert np.allclose(_P[:, 1], [1, 1, 2, 4, 4, 5]), 'one column per model'
assert log_odds(np.array([0.5, 0.8])) is not None, 'log_odds returns nothing yet'
assert np.allclose(log_odds(np.array([0.5, 0.8, 0.0, 1.0])), [0, np.log(4), -np.log(49), np.log(49)]), 'limit first to 0.02 ... 0.98'"""
M3_TESTS = """import numpy as np
_r = np.random.default_rng(0)
_X = _r.normal(size=(300, 2))
_y = ((_X[:, 0] > 0) ^ (_r.random(300) < 0.2)).astype(int)
_sizes = []
def _parrot(X, y):
    _sizes.append(len(y))
    return lambda Q: y[np.argmin(((Q[:, None] - X[None]) ** 2).sum(axis=2), axis=1)].astype(float)
_s = fit_stack([_parrot, fit_logistic], _X, _y, np.arange(300) % 3)
assert _s is not None, 'fit_stack returns nothing yet'
assert len(_s[0]) == 2 and sorted(_sizes) == [200, 200, 200, 300], 'three times without one fold, and once with all the data'
assert _s[1].weights[1] > 1.5 * abs(_s[1].weights[0]), 'the boss must learn from out-of-fold predictions. On its own training data, the parrot looks perfect'
_e = fit_logistic(log_odds(out_of_fold([_parrot, fit_logistic], _X, _y, np.arange(300) % 3)), _y)
assert np.allclose(_s[1].weights, _e.weights), 'the boss learns from the log_odds of the out-of-fold predictions'
_Q = _r.normal(size=(50, 2))
_p = stack_predict(_s, _Q)
assert _p is not None, 'stack_predict returns nothing yet'
assert np.allclose(_p, _s[1](log_odds(np.column_stack([m(_Q) for m in _s[0]])))), 'models, then log-odds, then the boss'
assert np.mean((_p > 0.5) == (_Q[:, 0] > 0)) > 0.85"""
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, dict(_ns))
_demo = run(_sol + "\n" + APPLY_STARTER[APPLY_STARTER.index("def customers"):])
print(_demo)
_d = {line.rsplit(" ", 1)[0].strip(): float(line.rsplit(" ", 1)[1]) for line in _demo.split("\n")[:6]}
assert _d["soft voting"] < _d["kNN"] < _d["stacking"]

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "en-stacking",
    "slug": "04-voting-and-stacking",
    "title": "Voting and Stacking",
    "glossary": [
        {"term": "hard voting", "definition": "Each model votes for one class, and the majority wins."},
        {"term": "soft voting", "definition": "The probabilities of the models are averaged, and the largest mean wins."},
        {"term": "stacking", "definition": "A second model learns from data how to combine the predictions of the first ones."},
        {"term": "base model", "definition": "One of the models whose predictions are combined."},
        {"term": "meta-model", "definition": "The model on top, which gets the predictions of the others as its features. In this chapter: the boss."},
        {"term": "out-of-fold prediction", "definition": "A prediction for a training example, made by a model that was trained without it."},
        {"term": "blending", "definition": "A simple form of stacking: the meta-model learns on a separate part of the data."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "Whom Do You Ask About What?",
                 "content": "Tomorrow is a holiday. How many cups should Meena prepare? She asks three people.\n\nHer niece looks at her tables. Ravi from the bus stop knows how many buses are coming. Old Mr. Rao simply remembers what happened last year.\n\n\"I'll take the mean of all three,\" says the helper. \"You've taught us that: many heads are better than one.\"\n\nMeena shakes her head. \"Ravi is excellent on working days, but on holidays, he guesses. If I listen to everyone equally, I spoil a good answer with two bad ones.\"\n\n\"So whom do you trust?\"\n\nShe takes out her old notebook. For each of the last thirty holidays, it says what each of the three had predicted *the evening before*, and what really happened. \"That's how I learned it,\" she says. \"Not from what they *say* about themselves. From what they said *before they knew*.\"\n\nThe helper's way is **voting**. Meena's way is **stacking**. And her last sentence is the most important one in this chapter."},
                {"id": "u-vote", "type": "callout",
                 "data": {"variant": "definition", "label": "Hard and soft voting",
                          "body": "In B4.1 to B4.3, all the members of an ensemble were trees. But you can also combine **completely different** models: a logistic regression, a kNN and a forest.\n\n- **[[hard voting]]:** each model names a class, and the majority wins.\n- **[[soft voting]]:** average the *probabilities*, and take the class with the largest mean.\n\nThree models give chai the probabilities $0.9$, $0.4$ and $0.4$:\n\n- Hard: one vote for chai, two for coffee. **Coffee.**\n- Soft: $\\frac{0.9 + 0.4 + 0.4}{3} \\approx 0.57$. **Chai.**\n\nSoft voting also uses *how sure* each model is. It's usually better, as long as the probabilities are honest. A naive Bayes that shouts 99.9% at everything (B3.2) would drown out all the others. Calibrate such models first."}},
                {"id": "u-viz-soft", "type": "visualizer", "title": "Three opinions, two ways to count",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 4, "label": "model 1, 2 and 3"},
                     "y": {"min": 0, "max": 1.05, "label": "probability of chai"},
                     "params": [{"name": "a", "min": 0, "max": 1, "step": 0.05, "value": 0.9, "label": "model 1"},
                                {"name": "b", "min": 0, "max": 1, "step": 0.05, "value": 0.4, "label": "model 2"},
                                {"name": "c", "min": 0, "max": 1, "step": 0.05, "value": 0.4, "label": "model 3"}],
                     "functions": [{"expr": "(a + b + c)/3", "label": "soft vote: the mean", "color": PURPLE}, {"expr": "0.5", "label": "the limit", "color": GREY, "dashed": True}],
                     "points": [{"x": "1", "y": "a", "label": "1", "color": ORANGE}, {"x": "2", "y": "b", "label": "2", "color": ORANGE}, {"x": "3", "y": "c", "label": "3", "color": ORANGE}],
                     "instructions": "For the hard vote, count the points above the dashed line. For the soft vote, look at whether the purple line is above it. At the start, the two disagree. Find other settings where they do. How sure must model 1 be to outvote two models with $0.45$?"}}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: count both ways",
                 "data": {"steps": [
                     {"content": "Three models give the probabilities $0.8$, $0.4$ and $0.45$ for chai."},
                     {"blank": True, "prompt": "Hard voting: how many votes does chai get? $\\;?$", "format": "numeric", "answer": "1"},
                     {"blank": True, "prompt": "Soft voting: the mean is $\\;?$", "format": "numeric", "answer": "0.55", "tolerance": 0.001}],
                     "explanation": "Hard voting says coffee, and soft voting says chai. The two coffee votes were very hesitant."}},
                {"id": "u-help", "type": "callout",
                 "data": {"variant": "key-idea", "label": "When does a team help?",
                          "body": "Two conditions, as in B4.1: the members must be **good**, and they must make **different** mistakes.\n\nSo combine models that *think* differently:\n\n- a linear model (straight borders),\n- a model with neighbours (local similarity),\n- a model with trees (rules).\n\nThree versions of the same boosted trees bring little: they fail for the same customers. Look at the mistakes: for how many examples is *exactly one* of two models right? The more, the more there is to gain.\n\nOther sources of variety: different features, different parts of the data, or different starting values."}},
                {"id": "u-viz-diff", "type": "visualizer", "title": "Same data, four ways of thinking",
                 "data": {"lens": "boundary-painter", "visualizerData": {
                     "dataset": "moons", "seed": 7, "models": ["logistic", "knn", "tree", "svm-rbf"], "params": {"knn": {"k": 7}, "tree": {"maxDepth": 3}, "svm-rbf": {"C": 1, "gamma": 1}}, "allowDrawing": True,
                     "instructions": "Switch between the four models, and remember where each one is wrong. The straight line, the rectangles and the soft curves make mistakes in *different* places. If you put three of them together, each mistake can be outvoted by the two others. Two similar models would be wrong at the same points."}}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "Model A has the error variance 1 and model B 4. Their mistakes are independent. You take the simple mean of both predictions. Is that better than A alone?",
                 "data": {"options": ["Yes, a mean is always better", "No, it's worse than A alone", "Exactly as good", "Yes, twice as good"],
                          "answer": "No, it's worse than A alone.",
                          "explanation": "The variance of the mean is $\\frac{1 + 4}{4} = 1.25$. The weak model spoils the good one. But with the weights $0.8$ and $0.2$, it's only $0.8$: better than A! Even a weaker model can help, if you give it the right weight."}},
                {"id": "u-weights", "type": "callout",
                 "data": {"variant": "theorem", "label": "The best weights",
                          "body": "Combine two predictions with the weights $w$ and $1 - w$. If their errors have the variances $\\sigma_1^2$ and $\\sigma_2^2$ and are independent, the best weight is\n\n$$w = \\frac{\\sigma_2^2}{\\sigma_1^2 + \\sigma_2^2}.$$\n\nThe more accurate a model is, the more weight it gets. With the variances 1 and 4: $w = \\frac45$.\n\nIf the errors are strongly correlated, the weaker model gets even less weight, and in extreme cases none at all or a *negative* one.\n\nIn practice, you don't know these numbers. But you can **learn the weights from data**. That's stacking!",
                          "proof": "The variance of the combination is $w^2\\sigma_1^2 + (1-w)^2\\sigma_2^2$. The derivative is zero for $w\\sigma_1^2 = (1-w)\\sigma_2^2$. Solve for $w$."}},
                {"id": "u-viz-mix", "type": "visualizer", "title": "Find the best mixture",
                 "data": {"lens": "function-plot", "visualizerData": {
                     "x": {"min": 0, "max": 1, "label": "weight of model A"},
                     "y": {"min": 0, "max": 4.5, "label": "error variance of the mixture"},
                     "params": [{"name": "s", "min": 1, "max": 3, "step": 0.1, "value": 2, "label": "how far B is typically off (A: 1)"},
                                {"name": "r", "min": -0.5, "max": 1, "step": 0.05, "value": 0, "label": "correlation of the mistakes"},
                                {"name": "w", "min": 0, "max": 1, "step": 0.05, "value": 0.5, "label": "weight of A"}],
                     "functions": [{"expr": "x^2 + (1 - x)^2*s^2 + 2*x*(1 - x)*r*s", "label": "mixture", "color": PURPLE}, {"expr": "1", "label": "model A alone", "color": GREY, "dashed": True}],
                     "points": [{"x": "w", "y": "w^2 + (1 - w)^2*s^2 + 2*w*(1 - w)*r*s", "label": "you", "color": ORANGE}],
                     "instructions": "Start with the weight $0.5$: you're above the dashed line, so worse than A alone. Move to $0.8$: now you're below it. Then raise the correlation. From $0.5$ on, the curve no longer gets below the line: B makes the same mistakes, only larger, and doesn't help any more."}}},
                {"id": "u-stack", "type": "callout",
                 "data": {"variant": "definition", "label": "Stacking: a boss who learns whom to trust",
                          "body": "**[[stacking]]** has two levels:\n\n1. The **[[base model]]**s make their predictions.\n2. The **[[meta-model]]** gets these predictions as *features*, and learns to make the final decision. Let's call it the boss.\n\nThe boss should be simple: for example, a logistic regression on three numbers. Its weights show whom it trusts.\n\nBut careful! What data does the boss learn from? If you use the predictions of the base models on *their own training data*, the boss is fooled. A 1-nearest-neighbour model knows its training data by heart (B3.1). It looks perfect, gets all the trust, and fails with new customers."}},
                {"id": "u-oof", "type": "callout",
                 "data": {"variant": "key-idea", "label": "What did you say before you knew?",
                          "body": "The boss needs honest predictions: each example must be predicted by a model that **hasn't seen it**. That's what cross-validation (B1.7) gives us:\n\n1. Divide the training data into, say, 5 folds.\n2. For each fold, train every base model on the other four, and predict this one.\n3. Put everything together: now each training example has an honest prediction from each model. These are the **[[out-of-fold prediction]]**s.\n4. Train the boss on them.\n5. Train every base model once more, on **all** the training data. These are used for new customers.\n\nThis is Meena's notebook: what had they predicted *the evening before*?"}},
                {"id": "u-viz-pipe", "type": "visualizer", "title": "Stacking in four steps",
                 "data": {"lens": "pipeline", "visualizerData": {"orientation": "horizontal", "steps": [
                     {"id": "s1", "label": "Folds", "type": "data", "status": "completed", "description": "divide the training data into five parts"},
                     {"id": "s2", "label": "Base models", "type": "model", "status": "completed", "description": "each predicts the part it hasn't seen"},
                     {"id": "s3", "label": "Boss", "type": "model", "status": "active", "description": "learns from these honest predictions"},
                     {"id": "s4", "label": "Train again", "type": "output", "status": "pending", "description": "all base models on all the data"}]}}},
                {"id": "u-we", "type": "worked-example", "title": "Six customers, three folds, two models",
                 "data": [
                     {"label": "Folds", "content": "Customers 1 and 4 are in fold 1, 2 and 5 in fold 2, and 3 and 6 in fold 3."},
                     {"label": "First round", "content": "Train both models on the customers 2, 3, 5 and 6. Predict 1 and 4."},
                     {"label": "Second and third round", "content": "Train on 1, 3, 4, 6 and predict 2 and 5. Then train on 1, 2, 4, 5 and predict 3 and 6."},
                     {"label": "A new table", "content": "It has 6 rows and 2 columns: for each customer, one honest prediction per model. The target is still the real drink. The boss learns from this table."},
                     {"label": "Finish", "content": "Train both models once more on all six. In total: $3 \\cdot 2 + 2 = 8$ trainings, plus the boss."}],
                 "meta": {"insight": "The old features don't appear in the new table. The boss sees only what the models say."}},
                {"id": "u-counter", "type": "counterexample", "title": "A team can be worse than its best member",
                 "meta": {"misconception": "An ensemble is always at least as good as its best single model.",
                          "correction": "Not a simple vote. If one model is clearly better than the others, they often outvote it just when it's right. You'll see that in the Apply stage: the best single model beats both kinds of voting. Stacking learns to trust it more, and is slightly better than all of them. But stacking has no guarantee either: with little data, the boss itself can overfit. So always compare with the best single model, on data that nobody has seen."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "Three models give chai the probabilities $0.95$, $0.45$ and $0.4$. What does soft voting give as the probability of chai?",
                          "format": "numeric", "answer": "0.6", "tolerance": 0.001,
                          "explanation": "$\\frac{0.95 + 0.45 + 0.4}{3} = 0.6$. Hard voting would say coffee."}},
                {"id": "u-table", "type": "comparison", "title": "All the ensembles at a glance",
                 "data": {"headers": ["", "Bagging, forest", "Boosting", "Voting", "Stacking"],
                          "items": [["Members", "the same kind", "the same kind, simple", "different kinds", "different kinds"],
                                    ["Trained", "side by side", "one after another", "side by side", "two levels"],
                                    ["Combined by", "vote or mean", "weighted sum", "vote or mean", "a learned model"],
                                    ["Mainly helps with", "variance", "bias", "different weaknesses", "different weaknesses"],
                                    ["Effort", "small", "medium", "small", "large"]]}},
                {"id": "u-pitfall-boss", "type": "pitfall",
                 "meta": {"misconception": "The boss should be the strongest model I have, for example a large random forest.",
                          "correction": "The boss gets only a few features (one per model), and they're strongly related to each other. A powerful boss mainly finds coincidences there. A regularized linear model, or simply the best fixed weights, is usually enough. If you want to stay on the safe side, allow only weights that aren't negative and add up to 1."}},
                {"id": "u-pitfall-price", "type": "pitfall",
                 "meta": {"misconception": "Stacking 40 models improves the score by 0.3%, so we should use it for our app.",
                          "correction": "In a competition, 0.3% can mean the victory. In daily work, you pay for it: 40 models must be trained, stored, monitored and explained, and each prediction takes longer. If one of them breaks, all the results change. Often a single, well-tuned model plus better data is the wiser choice. A mean of two or three good models is a fair compromise."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Variations, and why the average is so hard to beat",
                 "content": "**Blending.** Instead of folds, set aside a part of the training data, for example 20%. The base models learn on the 80%, and the boss on their predictions for the 20%. It's simpler and faster, but the boss sees less data. This is called **[[blending]]**.\n\n**The gap for averages.** For the squared error, there's an exact equation (Krogh and Vedelsby, 1995):\n\n$$\\text{error of the mean} = \\text{mean error of the members} - \\text{mean disagreement}.$$\n\nThe disagreement is the mean squared distance of the members from their average. It's never negative. So the average is always at least as good as the members *on average* (not as the best one!). And the more they disagree, the greater the gain.\n\n**Greedy selection.** A popular alternative to a boss: start with the best model. Then add again and again the model (it may also be one that's already in the team) that improves the mean on the validation data the most. How often a model was chosen becomes its weight. This is robust, and often used by automatic tools.\n\n**The simple mean is a strong opponent.** Learned weights have their own errors of estimation. If all the members are about equally good, the plain mean is often better than learned weights. In economics, this has been known for decades as the *forecast combination puzzle*.\n\n**One model, many teams.** *Dropout* in neural networks (C2) can also be understood as a mean of very many small networks that share their weights.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning",
                 "content": "**The million-dollar team.** In 2006, the film service Netflix offered a million dollars to whoever improved its recommendations by 10%. In 2009, a team won that had merged from several groups. Its solution combined hundreds of models. Netflix later reported that it had never put the full solution into use: the extra accuracy didn't justify the effort. Both parts of the story are instructive!\n\n**Weather forecasts.** Weather services run the same simulation many times with slightly different starting values, and combine several models. The mean is better than each single run, and the spread shows how certain the forecast is.\n\n**Automatic machine learning.** Tools such as AutoGluon train a handful of different models and stack them, often in several layers. With little work, you get very strong results on tables.\n\n**Different kinds of data.** One model reads the text of a complaint, another looks at the photo, and a third one at the customer's history. A small boss combines the three. This is often easier than one model for everything.\n\n**Language models too.** You can ask a chat model the same question several times and take the most frequent answer. For calculations, this helps noticeably (*self-consistency*). It's hard voting, nothing else."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "Hard voting counts votes. Soft voting averages probabilities, and so uses how sure the models are.",
                     "A team helps if its members are good and make different mistakes.",
                     "With equal weights, weak members can spoil a good one.",
                     "Stacking learns from data whom to trust.",
                     "The meta-model must learn from out-of-fold predictions, or it will trust the best parrot.",
                     "Keep the meta-model simple, and compare it with the best single model.",
                     "Every additional model costs time and care. Is the gain worth it?"],
                     "formulas": ["\\bar p = \\frac1M\\sum_m p_m",
                                  "w = \\frac{\\sigma_2^2}{\\sigma_1^2 + \\sigma_2^2}",
                                  "\\text{trainings} = K \\cdot M + M",
                                  "E_{\\text{mean}} = \\bar E - \\bar D"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Three opinions, three results",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 3, "variable": "soft", "answer": "0.567"},
                                      {"atStep": 6, "variable": "weighted", "answer": "0.525"}]}},
                {"id": "r-code-diverse", "type": "runnable-code", "title": "Different mistakes are worth more than many heads",
                 "data": {"code": CODE_DIVERSE, "editable": True, "packages": [], "expectedOutput": OUT_DIVERSE}},
                {"id": "r-code-leak", "type": "runnable-code", "title": "The parrot fools the boss",
                 "data": {"code": CODE_LEAK, "editable": True, "packages": [], "expectedOutput": OUT_LEAK}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["We train a random forest and a logistic regression on 1,000 customers.",
                                    "Now we need training data for the boss.",
                                    "We let both models predict the same 1,000 customers. The forest is right in 100% of the cases, and the logistic regression in 80%.",
                                    "The boss learns to trust only the forest."],
                          "errorLine": 2,
                          "explanation": "The forest knows these customers by heart (B4.1). The boss needs *out-of-fold* predictions. Then the forest perhaps gets 83%, and the logistic regression 80%, and the boss can use both sensibly."}},
                {"id": "r-matching", "type": "matching", "title": "Match the situation to the method",
                 "data": {"left": ["Three equally good, different models, little time", "Good and weak models, plenty of data", "One unstable model, much variance", "One far too simple model, much bias", "The app must answer in 5 milliseconds"],
                          "right": ["Soft voting", "Stacking", "Bagging", "Boosting", "One single, well-tuned model"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "The last answer is more frequent in practice than you'd think from reading books about ensembles."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Hard or soft voting: which one uses how sure the models are?", "back": "Soft voting."},
                     {"front": "What are the features of the meta-model?", "back": "The predictions of the base models."},
                     {"front": "What's an out-of-fold prediction?", "back": "One made by a model that wasn't trained on this example."},
                     {"front": "What happens if the boss learns from ordinary training predictions?", "back": "It trusts the model that has learned by heart."},
                     {"front": "Two conditions for a good team", "back": "Good members, and different mistakes."},
                     {"front": "What's a good meta-model?", "back": "A simple one, such as a regularized linear model."},
                     {"front": "Best weight for two independent models", "back": "$\\frac{\\sigma_2^2}{\\sigma_1^2 + \\sigma_2^2}$ for the first one."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain with Meena's notebook why the boss in stacking may only learn from out-of-fold predictions.",
                          "minChars": 80,
                          "modelAnswer": "Meena wants to know whose predictions she can trust for tomorrow. So she compares what each adviser said the evening before with what really happened. If she asked them afterwards, everybody would \"know\" the right number, and the one with the best memory would look like the best forecaster. Out-of-fold predictions are the predictions from the evening before: the model hasn't seen the answer yet.",
                          "rubric": ["The boss must learn how good the models are on new cases", "On known data, models that learn by heart look perfect", "Out of fold means that the model hasn't seen the example"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Three forecasts for tomorrow: 40, 46 and 58 cups. In the end, 50 are sold. Compute the squared error of each, their mean, and the squared error of the average forecast. Check the equation \"error of the mean = mean error − disagreement\".",
                 "solution": "The squared errors are 100, 16 and 64, with the mean 60. The average forecast is 48, and its squared error is 4. The disagreement: the distances from 48 are 8, 2 and 10, squared 64, 4 and 100, with the mean 56. And $60 - 56 = 4$. Correct! The average is even better than the best single forecast here (16), but that isn't guaranteed."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "Your stack gets 91.2% on the test set, and the best single model 91.0%. The test set has 500 examples. Would you use the stack?",
                 "solution": "0.2% of 500 is a single example. With 500 examples at 91%, the standard error is about $\\sqrt{0.91 \\cdot 0.09 / 500} \\approx 1.3\\%$ (B1.6). So the difference says nothing. The stack is more expensive to train, run and explain, so take the single model. The comparison would look different with 100,000 examples, or if the stack were better in every fold of a cross-validation."},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "You stack 4 base models with 10 folds. A training run takes 6 minutes for each model. How long does everything take without parallel work? How many trainings are needed if you also want to judge the *whole stack* with 5-fold cross-validation?",
                 "solution": "$4 \\cdot 10 + 4 = 44$ trainings, so 264 minutes, about four and a half hours (the boss hardly counts). For an honest evaluation with 5 outer folds, all of this has to be repeated in each one: $5 \\cdot 44 = 220$ trainings, about 22 hours. That's nested cross-validation (B1.7). In practice, people often use fewer folds, or a single separate test set."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "Three models give the probabilities $0.9$, $0.4$ and $0.2$. What does soft voting give?",
                     "answer": "0.5", "tolerance": 0.001, "hint": "The mean."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "Two models have the error variance 4 each, and their mistakes are independent. What's the error variance of their mean?",
                     "answer": "2", "tolerance": 0.001, "hint": "$\\frac{4 + 4}{4}$"},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "The same two models, but now their mistakes have the correlation $0.5$. What's the error variance of the mean?",
                     "answer": "3", "tolerance": 0.001, "hint": "$\\frac{4 + 4 + 2 \\cdot 0.5 \\cdot 4}{4}$"},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "Two independent models have the error variances 1 and 4. What's the best weight for the first one?",
                     "answer": "0.8", "tolerance": 0.001, "hint": "$\\frac{4}{1 + 4}$"},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "You have 4 base models and 10 folds. How many trainings are needed just for the out-of-fold predictions?",
                     "answer": "40", "tolerance": 0.001, "hint": "Each model once per fold."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `votes(probabilities)`: return a tuple `(hard, soft)` with the two decisions, `'chai'` or `'coffee'`. The list holds the probabilities of chai. For both, chai only wins with *more* than half.",
                     "initialCode": "def votes(probabilities):\n    # TODO\n    pass\n\nprint(votes([0.9, 0.4, 0.4]))",
                     "solution": "def votes(probabilities):\n    n = len(probabilities)\n    hard = sum(p > 0.5 for p in probabilities) / n\n    soft = sum(probabilities) / n\n    return tuple('chai' if s > 0.5 else 'coffee' for s in (hard, soft))\n\nprint(votes([0.9, 0.4, 0.4]))",
                     "expected": "('coffee', 'chai')",
                     "tests": "assert votes([0.9, 0.4, 0.4]) == ('coffee', 'chai')\nassert votes([0.6, 0.6, 0.1]) == ('chai', 'coffee'), 'two hesitant votes against a clear one'\nassert votes([0.9, 0.2]) == ('coffee', 'chai'), 'one of two votes is not more than half'\nassert votes([0.7]) == ('chai', 'chai')",
                     "hints": ["Compute both shares first, then compare each with 0.5."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `honest_means(targets, folds)`: the out-of-fold predictions of the simplest model of all, which always predicts the mean of its training targets. For each example, use only targets from *other* folds. Round to 2 decimals.",
                     "initialCode": "def honest_means(targets, folds):\n    # TODO\n    pass\n\nprint(honest_means([10, 20, 30, 40], [1, 2, 1, 2]))",
                     "solution": "def honest_means(targets, folds):\n    result = []\n    for f in folds:\n        others = [t for t, g in zip(targets, folds) if g != f]\n        result.append(round(sum(others) / len(others), 2))\n    return result\n\nprint(honest_means([10, 20, 30, 40], [1, 2, 1, 2]))",
                     "expected": "[30.0, 20.0, 30.0, 20.0]",
                     "tests": "assert honest_means([10, 20, 30, 40], [1, 2, 1, 2]) == [30, 20, 30, 20]\nassert honest_means([0, 0, 9], ['a', 'b', 'c']) == [4.5, 4.5, 0], 'leave-one-out: the example itself must not count'\nassert honest_means([1, 2, 3, 6], [1, 1, 1, 2]) == [6, 6, 6, 2]",
                     "hints": ["For each example, collect the targets whose fold is different."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Which team promises the greatest gain?",
                     "options": ["Three random forests with different numbers of trees", "Five copies of the same model", "A linear model, a kNN and boosted trees that are about equally good", "The best model and two that only guess"], "correctAnswer": 2,
                     "explanation": "Good members with different ways of thinking make different mistakes."},
                    {"id": "pcon-2", "question": "Why does the boss learn from out-of-fold predictions?",
                     "options": ["To see how reliable each model is for examples it doesn't know", "To save computing time", "So that the boss gets more features", "Because the base models don't need training then"], "correctAnswer": 0,
                     "explanation": "That's exactly the situation in which the boss will have to decide later."},
                    {"id": "pcon-3", "question": "Two models are about equally good, and their mistakes are practically identical. What does averaging bring?",
                     "options": ["Half the error", "A perfect model", "A much larger error", "Hardly anything"], "correctAnswer": 3,
                     "explanation": "With a correlation near 1, nothing cancels out."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? Select all.",
             "options": ["Soft voting averages probabilities", "A team is always better than its best member", "In stacking, a model learns to combine predictions", "The meta-model should be as complex as possible", "Models with different mistakes complement each other well"],
             "correctAnswer": [0, 2, 4],
             "explanation": "Weak members can spoil a vote, and a complex boss overfits easily."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "Three models give the probabilities $0.3$, $0.6$ and $0.9$. What does soft voting give?",
             "correctAnswer": "0.6", "tolerance": 0.001,
             "explanation": "$\\frac{1.8}{3} = 0.6$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "For stacking, the boss may be trained on the predictions that the base models make for their own training data.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: then it trusts whoever learned best by heart. It needs out-of-fold predictions."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "Two models predict 10 and 20 cups, with the weights $0.8$ and $0.2$. What's the combined prediction?",
             "correctAnswer": "12", "tolerance": 0.001,
             "explanation": "$8 + 4 = 12$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "Why can soft voting decide differently from hard voting?",
             "options": ["It uses fewer models", "It ignores the best model", "It only works with two classes", "It takes into account how sure each model is"], "correctAnswer": 3,
             "explanation": "One very sure model can outweigh two hesitant ones."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "You stack 3 base models with 5 folds. How many times are base models trained in total, including the final training on all the data?",
             "correctAnswer": "18", "tolerance": 0.001,
             "explanation": "$3 \\cdot 5 = 15$ for the out-of-fold predictions, plus 3 at the end."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "The stack gets 100% in training, but on new data it's no better than its worst model. What's wrong?",
             "code": "models = [fit(X, y) for fit in fitters]\nP = np.column_stack([m(X) for m in models])\nboss = fit_logistic(P, y)",
             "options": ["`column_stack` mixes up the rows", "`P` holds predictions for known data; use out-of-fold predictions instead", "The boss needs the original features", "There are too few base models"], "correctAnswer": 1,
             "explanation": "`P = out_of_fold(fitters, X, y, folds)` is the honest version."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "Test accuracy: kNN 85%, logistic 70%, naive Bayes 69%, hard voting 77%. What do you conclude?",
             "options": ["Voting never works", "The test set is too small", "The two weak models outvote the good one; use weights or stacking, or kNN alone", "kNN has overfitted"], "correctAnswer": 2,
             "explanation": "Equal votes only make sense for members that are about equally good."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps of stacking.",
             "items": ["Train the boss on these predictions", "Divide the training data into folds", "Train all the base models again on all the data", "Predict each fold with models trained on the others"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Folds, honest predictions, boss, final training."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"What is stacking, and when would you use it?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["A simple meta-model learns to combine the predictions of several different base models",
                               "It's trained on out-of-fold predictions, because otherwise it trusts models that have overfitted",
                               "It helps with good, diverse models and enough data; compare it with the best single model and weigh the gain against cost and complexity"],
             "explanation": "What it is, the trap, and the judgement."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Become the boss.** Three very different models are given: a logistic regression, a kNN and a tree. Each one understands a part of the customers. One part of the truth is a straight line, and the other one a circle.\n\n1. `hard_vote` and `soft_vote`: count the votes, or average the probabilities.\n2. `out_of_fold` and `log_odds`: collect what each model said *before it knew*.\n3. `fit_stack` and `stack_predict`: learn whom to trust.\n\nLook closely at the results. Is voting better than the best single model? What does stacking do differently, and whom does the boss trust? The gain is small, as so often with stacking. Would you put it into a real app?",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Count the votes", "description": "Hard, soft and weighted.", "tests": M1_TESTS},
                {"id": "m2", "title": "Before they knew", "description": "Honest out-of-fold predictions.", "tests": M2_TESTS},
                {"id": "m3", "title": "Whom to trust", "description": "A boss that learns from the past.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
assert (100 + 16 + 64) / 3 == 60 and (64 + 4 + 100) / 3 == 56 and (40 + 46 + 58) / 3 == 48 and close(math.sqrt(0.91 * 0.09 / 500), 0.0128)
assert mix(0.8, 1, 4, 0.5) >= 1 and close(min(mix(w / 100, 1, 4, 0.5) for w in range(101)), 1)
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], (_q["id"], run(_q["solution"]))

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
