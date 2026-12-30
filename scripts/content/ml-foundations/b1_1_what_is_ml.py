"""
Generates B1.1 "What Is Machine Learning?" (topics as in ISLP Ch. 2, Geron Ch. 1 and MML Ch. 8, written in our own words).

Run from the repo root:
    python3 scripts/content/ml-foundations/b1_1_what_is_ml.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "ml-foundations", "chapters", "01-what-is-machine-learning.json")


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def mse(p, t):
    return sum((a - b) ** 2 for a, b in zip(p, t)) / len(p)


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
X, Y = [1, 2, 3], [3, 5, 7]                       # worked example: y_hat = 2x + b
assert mse([2 * x for x in X], Y) == 1 and sum(2 * (2 * x - y) for x, y in zip(X, Y)) / 3 == -2
assert 0 - 0.5 * -2 == 1 and mse([2 * x + 1 for x in X], Y) == 0
assert 60 - 1.2 * 25 == 30 and (30 - 34) ** 2 == 16   # fill step
assert mse([4, 7], [5, 5]) == 2.5                 # quick check
assert 4 * 5 + 3 == 23 and mse([2, 4, 9], [4, 5, 11]) == 3 and 900 / 1000 == 0.9
assert mse([3, 8], [5, 4]) == 10 and 50 - 2 * 12 == 26 and (sum([10, 20, 30]) / 3 - 26) ** 2 == 36

TRACE_CODE = """w = 1
prediction = w * 2
error = prediction - 6
w = w - 0.125 * 2 * error * 2
prediction = w * 2"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": dict(ns)})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[2]["vars"]["error"] == -4 and TRACE[3]["vars"]["w"] == 3.0 and TRACE[4]["vars"]["prediction"] == 6.0
for step, note in zip(TRACE, [
        "The model is ŷ = w · x. Before training, w is just a guess.",
        "One example: x = 2, and the correct answer is 6. The model says 2.",
        "The loss is error², here 16. The prediction is 4 too low.",
        "The optimizer: one gradient step (A6.1). The slope is 2 · error · x = −16.",
        "Now the model gives the right answer. Nobody typed in the 3: it was learned."]):
    step["note"] = note

CODE_RULES = """import random
random.seed(3)

def day():
    temp = random.uniform(15, 40)
    return temp, 90 - 2 * temp + random.gauss(0, 6)     # nobody knows this rule!

past = [day() for _ in range(60)]
new = [day() for _ in range(1000)]

def rule_book(temp):                    # the niece's own rules
    if temp > 35: return 10
    if temp > 25: return 40
    return 50

def memory(temp):                       # answer of the most similar past day
    return min(past, key=lambda d: abs(d[0] - temp))[1]

mt = sum(t for t, _ in past) / len(past)
mc = sum(c for _, c in past) / len(past)
w = sum((t - mt) * (c - mc) for t, c in past) / sum((t - mt) ** 2 for t, _ in past)
b = mc - w * mt

def loss(predict, days):
    return sum((predict(t) - c) ** 2 for t, c in days) / len(days)

print(f'learned: cups = {w:.2f} * temp + {b:.1f}')
print()
print('method          past days   new days')
for name, f in [('always average', lambda t: mc), ('rule book', rule_book),
                ('pure memory', memory), ('learned line', lambda t: w * t + b)]:
    print(f'{name:<14}   {loss(f, past):>9.1f}   {loss(f, new):>8.1f}')"""

CODE_GROUPS = """spend = [22, 25, 30, 18, 210, 190, 205, 27, 180, 24]    # no labels, only numbers

a, b = min(spend), max(spend)           # two first guesses for the group centres
for step in range(3):
    group_a = [s for s in spend if abs(s - a) <= abs(s - b)]
    group_b = [s for s in spend if abs(s - a) > abs(s - b)]
    a, b = sum(group_a) / len(group_a), sum(group_b) / len(group_b)
    print(f'step {step + 1}: centres {a:.1f} and {b:.1f}')

print('group A:', sorted(group_a))
print('group B:', sorted(group_b))"""

OUT_RULES, OUT_GROUPS = run(CODE_RULES), run(CODE_GROUPS)
print(OUT_RULES, OUT_GROUPS, sep="\n")
_v = {r[:14].strip(): [float(c) for c in r[14:].split()] for r in OUT_RULES.split("\n")[3:]}
assert _v["pure memory"][0] == 0 and _v["learned line"][1] < _v["pure memory"][1] < _v["always average"][1]
assert _v["learned line"][1] < _v["rule book"][1] < _v["always average"][1]

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import numpy as np

# Five real problems, with the columns of the table that is available.
#
# cups:    "How many cups will we sell tomorrow?"
#          columns: temperature, weekday, cups_sold
# reviews: "Is this online review fake?" People have checked 5,000 old reviews.
#          columns: text_length, stars, account_age, is_fake
# groups:  "What kinds of customers do we have?" Nobody has sorted them yet.
#          columns: visits_per_week, average_spend
# prices:  "Let a program choose the price every morning. It sees the profit in the
#          evening and tries to get better and better."
# digits:  "Read the handwritten digit (0 to 9) on a photo of the bill."
#          columns: pixel_1 ... pixel_784, digit

# TODO: for each problem, write (kind, target column).
# kind: "regression", "classification", "unsupervised" or "reinforcement".
# Write None as the target if there is no target column.
FRAMES = {
    "cups": ("?", None),
    "reviews": ("?", None),
    "groups": ("?", None),
    "prices": ("?", None),
    "digits": ("?", None),
}


def mse(predictions, targets):
    # TODO: the mean squared error, as a float
    pass


def fit_line(x, y, lr, steps):
    # TODO: the recipe. Model: w * x + b. Loss: mean squared error.
    # Optimizer: gradient descent, starting at w = 0 and b = 0 (update both together).
    # Return (w, b).
    pass


def fit_threshold(x, labels):
    # TODO: the same recipe with other parts. Model: "1 if x >= t, else 0".
    # Loss: the number of wrong answers. Optimizer: simply try every candidate t:
    #   smallest x - 1, all midpoints between neighbouring different x values, largest x + 1.
    # Return (t, errors). With a tie, take the smallest t.
    pass


def beats_baseline(predict, y_train, x_new, y_new):
    # TODO: the baseline always answers with the mean of y_train.
    # Return True if predict(x_new) has a smaller mean squared error on the NEW data.
    pass


hours = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
cups = np.array([5.2, 6.8, 9.1, 11.0, 12.9])
line = fit_line(hours, cups, 0.05, 2000)
if line:
    print("learned line: cups = %.2f * hours + %.2f" % line)
    print("beats the baseline on new days?",
          beats_baseline(lambda h: line[0] * h + line[1], cups, [1.5, 4.5], [6.1, 12.2]))
print("best threshold:", fit_threshold([1, 2, 3, 6, 7, 9], [0, 0, 0, 1, 1, 1]))
'''
M1_TESTS = """assert set(FRAMES) == {'cups', 'reviews', 'groups', 'prices', 'digits'}, 'keep all five problems'
_kind = {k: v[0] for k, v in FRAMES.items()}
_target = {k: v[1] for k, v in FRAMES.items()}
assert _kind['cups'] == 'regression', 'cups: the answer is an amount'
assert _kind['reviews'] == 'classification', 'reviews: the answer is one of two categories'
assert _kind['groups'] == 'unsupervised', 'groups: there are no correct answers in the table'
assert _kind['prices'] == 'reinforcement', 'prices: the program acts and gets a reward'
assert _kind['digits'] == 'classification', 'digits: is a 9 "more" than a 3 here, or just another symbol?'
assert _target['cups'] == 'cups_sold' and _target['reviews'] == 'is_fake' and _target['digits'] == 'digit', 'the target is the column you want to predict'
assert _target['groups'] is None and _target['prices'] is None, 'without correct answers there is no target column'"""
M2_TESTS = """import numpy as np
_m = mse([4, 7], [5, 5])
assert _m is not None, 'mse returns nothing yet'
assert abs(_m - 2.5) < 1e-12, 'square each error, then take the mean'
_x, _y = np.array([0.0, 1.0, 2.0]), np.array([1.0, 3.0, 5.0])
_l = fit_line(_x, _y, 0.1, 1)
assert _l is not None, 'fit_line returns nothing yet'
assert np.allclose(_l, (0.1 * 2 * 13 / 3, 0.1 * 2 * 3)), 'one step from w = b = 0. Use the same errors for both updates'
_l = fit_line(_x, _y, 0.1, 2)
_w, _b = 2.6 / 3, 0.6
_e = _w * _x + _b - _y
assert np.allclose(_l, (_w - 0.2 * np.mean(_e * _x), _b - 0.2 * np.mean(_e))), 'update w and b together'
assert np.allclose(fit_line(_x, _y, 0.1, 5000), (2, 1), atol=1e-6)"""
M3_TESTS = """import numpy as np
_t = fit_threshold([1, 2, 3, 6, 7, 9], [0, 0, 0, 1, 1, 1])
assert _t is not None, 'fit_threshold returns nothing yet'
assert tuple(_t) == (4.5, 0), 'the midpoint between 3 and 6 makes no mistakes'
assert tuple(fit_threshold([3, 1, 2, 5, 4], [0, 0, 1, 1, 1])) == (1.5, 1), 'sort the values first. With a tie, take the smallest t'
assert tuple(fit_threshold([1, 2, 3], [1, 1, 1])) == (0, 0), 'the smallest x - 1 answers 1 for everything'
assert tuple(fit_threshold([1, 2, 3], [0, 0, 0])) == (4, 0), 'the largest x + 1 answers 0 for everything'
assert tuple(fit_threshold([2, 2, 5, 5], [0, 0, 1, 1])) == (3.5, 0)
_ytr = [10, 20, 30]
_b = beats_baseline(lambda x: 2 * x, _ytr, [5, 14], [11, 29])
assert _b is not None, 'beats_baseline returns nothing yet'
assert _b == True
assert beats_baseline(lambda x: 0 * x + 45, _ytr, [5, 14], [11, 29]) == False
assert beats_baseline(lambda x: 0 * x + 38, _ytr, [1, 2], [40, 40]) == True, 'the baseline is the mean of the TRAINING targets, not of the new ones'
assert beats_baseline(lambda x: 0 * x + 20, _ytr, [1, 2], [40, 40]) == False, 'equally good is not better'"""
_ns = {}
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "solutions", "01-what-is-machine-learning.apply.py"), encoding="utf-8").read(), _ns)
for _t in (M1_TESTS, M2_TESTS, M3_TESTS):
    exec(_t, _ns)

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "mf-what-is-ml",
    "slug": "01-what-is-machine-learning",
    "title": "What Is Machine Learning?",
    "glossary": [
        {"term": "machine learning", "definition": "Letting a program find its own rule from examples instead of writing the rule by hand."},
        {"term": "feature", "definition": "One piece of information about an example that the model may use, such as the temperature. Together they form the input $\\mathbf{x}$."},
        {"term": "target", "definition": "The value we want to predict, written $y$. In classification it's also called the label."},
        {"term": "model", "definition": "A function with adjustable numbers (parameters) that turns features into a prediction $\\hat y$."},
        {"term": "supervised learning", "definition": "Learning from examples that come with the correct answer."},
        {"term": "unsupervised learning", "definition": "Looking for structure in data without correct answers, such as groups."},
        {"term": "reinforcement learning", "definition": "Learning by acting: the program tries something, gets a reward, and adjusts its behaviour."},
        {"term": "regression", "definition": "Supervised learning in which the target is an amount."},
        {"term": "classification", "definition": "Supervised learning in which the target is a category."},
        {"term": "generalization", "definition": "Working well on new examples that weren't used for training."},
        {"term": "baseline", "definition": "A very simple method, such as always answering with the average. A model is only useful if it beats it."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "The Rule Book",
                 "content": "How many cups will Meena sell tomorrow? Her niece decides to write a program. *If it's hotter than 35 degrees, prepare 10 cups. If it's hotter than 25, prepare 40.* Then come rules for rain, for Mondays, for festivals, for rainy Mondays with a festival. After forty rules, the program is still wrong most days, and nobody dares to change it any more.\n\nThen she sees the old notebook on the shelf. For two years, Meena has written down every day: the temperature, the weather, the cups sold.\n\n\"What if I don't write the rules at all?\" the niece asks. \"What if the computer finds them in here?\"\n\nThat's **machine learning**. In Part A you learned its language: vectors, gradients, probability and optimization. From now on, we use them."},
                {"id": "u-def", "type": "callout",
                 "data": {"variant": "definition", "label": "Two ways to get a program",
                          "body": "- **Classical programming:** a person writes the rules. Rules + data → answers.\n- **[[machine learning]]:** a person supplies examples. Data + answers → rules.\n\nThe \"rule\" that comes out is a **[[model]]**: a function with adjustable numbers, called **parameters**. *Learning* means choosing these numbers so that the model fits the examples and, above all, works on new ones."}},
                {"id": "u-when", "type": "callout",
                 "data": {"variant": "key-idea", "label": "When is it worth it?",
                          "body": "**Good reasons for machine learning**\n\n- You can't write the rule down (what makes a photo show a cat?).\n- There are too many rules, or they keep changing (spam).\n- You have many examples, and new cases will look similar to them.\n\n**Good reasons against it**\n\n- The rule is known and exact. Adding up a bill needs a formula, not a model.\n- There are hardly any examples.\n- A single mistake would be unacceptable. A model will sometimes be wrong."}},
                {"id": "u-words", "type": "comparison", "title": "The notebook as a data set",
                 "data": {"headers": ["Day", "Temperature (feature)", "Rain (feature)", "Cups sold (target)"],
                          "items": [["1", "31 °C", "no", "28"], ["2", "22 °C", "yes", "49"], ["3", "26 °C", "no", "37"], ["Tomorrow", "24 °C", "no", "**?**"]]}},
                {"id": "u-terms", "type": "callout",
                 "data": {"variant": "definition", "label": "The words everybody uses",
                          "body": "- One row is an **example** (or data point). We have $N$ of them.\n- A **[[feature]]** is a column the model may use. All features of an example form the vector $\\mathbf{x}$.\n- The **[[target]]** $y$ is the column we want to know.\n- The model's answer is the **prediction** $\\hat y = f(\\mathbf{x})$, read \"y hat\".\n- **Training** means finding the parameters from the examples.\n- **Inference** means using the finished model on new inputs."}},
                {"id": "u-kinds", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Three kinds of learning",
                          "body": "Ask: *what feedback does the program get?*\n\n- **[[supervised learning]]**: every example comes with the correct answer. Like exercises with solutions.\n- **[[unsupervised learning]]**: there are only inputs and no answers. The program looks for structure, for example groups of similar customers.\n- **[[reinforcement learning]]**: the program acts, gets rewards or penalties, and learns which actions pay off. Like learning to ride a bicycle.\n\nOne variation has become very important: in **self-supervised** learning, the answers are made from the data itself. Hide the next word of a text and let the model guess it. Large language models start their training like this."}},
                {"id": "u-reg-cls", "type": "comparison", "title": "Two kinds of supervised learning",
                 "data": {"headers": ["", "Regression", "Classification"],
                          "items": [["The target is…", "an amount", "a category"],
                                    ["Typical question", "How much? How many?", "Which one? Yes or no?"],
                                    ["Examples", "cups sold, price, temperature", "spam or not, which digit, which disease"],
                                    ["Is \"nearly right\" possible?", "yes: 39 instead of 40 is fine", "no: a 3 isn't \"nearly\" a 4"]]}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "A model reads a handwritten digit from a photo and answers with a number from 0 to 9. Is this regression or classification?",
                 "data": {"options": ["Regression, because the answer is a number", "Classification", "Unsupervised learning", "Reinforcement learning"],
                          "answer": "Classification.",
                          "explanation": "The digits are only names for ten different shapes. Mistaking a 9 for a 4 isn't \"five wrong\"; it's simply the wrong symbol. Ask whether *distances* between the answers mean something. If not, it's classification."}},
                {"id": "u-viz-cls", "type": "visualizer", "title": "Classification: draw a border between two kinds",
                 "data": {"lens": "boundary-painter", "visualizerData": {
                     "dataset": "blobs", "seed": 3, "models": ["logistic", "tree", "knn"], "params": {"knn": {"k": 5}, "tree": {"maxDepth": 3}}, "allowDrawing": True,
                     "instructions": "Each point is an example with two features, and the colour is its label. A classifier divides the plane: every new point gets the colour of the area it falls into. Switch between the models. They've seen the same data, but they draw different borders."}}},
                {"id": "u-viz-clu", "type": "visualizer", "title": "Unsupervised: find groups without any labels",
                 "data": {"lens": "cluster-animator", "visualizerData": {
                     "algorithm": "kmeans", "k": 3, "dataset": "blobs", "seed": 4, "init": "random", "showInertia": True,
                     "instructions": "Here nobody has given the points a label. Step through the algorithm: each point joins its nearest centre, and then each centre moves to the middle of its points. Groups appear, but what they *mean* is for you to find out. (You'll build this in B5.1.)"}}},
                {"id": "u-recipe", "type": "callout",
                 "data": {"variant": "theorem", "label": "The recipe behind almost everything",
                          "body": "Most supervised methods consist of three parts that you can exchange separately:\n\n1. **Model:** which functions $f_\\theta$ do we allow? For example all straight lines $wx + b$.\n2. **Loss:** how bad is a prediction? For example the squared error.\n3. **Optimizer:** how do we find the parameters $\\theta$ with the smallest loss? For example gradient descent.\n\nTogether:\n\n$$\\hat\\theta = \\arg\\min_\\theta \\; \\frac1N \\sum_{i=1}^{N} \\ell\\big(f_\\theta(\\mathbf{x}_i),\\, y_i\\big).$$\n\n$\\arg\\min$ means: the $\\theta$ at which the smallest value occurs. When you meet a new method, ask for these three parts first."}},
                {"id": "u-viz-pipe", "type": "visualizer", "title": "One round of training",
                 "data": {"lens": "pipeline", "visualizerData": {
                     "orientation": "horizontal",
                     "steps": [{"id": "s1", "label": "Examples", "type": "data", "status": "completed", "description": "features and targets"},
                               {"id": "s2", "label": "Model", "type": "model", "status": "completed", "description": "makes predictions"},
                               {"id": "s3", "label": "Loss", "type": "transform", "status": "active", "description": "compares with the targets"},
                               {"id": "s4", "label": "Optimizer", "type": "transform", "status": "pending", "description": "improves the parameters, then repeat"}],
                     "dataShapes": {"s1": {"label": "x"}, "s2": {"label": "ŷ"}, "s3": {"label": "gradient"}}}}},
                {"id": "u-we", "type": "worked-example", "title": "The recipe with three numbers",
                 "data": [
                     {"label": "Data and model", "content": "The examples are $(1, 3)$, $(2, 5)$ and $(3, 7)$. The model is $\\hat y = 2x + b$, with one parameter $b$. We start at $b = 0$."},
                     {"label": "Loss", "content": "The predictions are 2, 4, 6. Each is 1 too low, so the mean squared error is $\\frac{1 + 1 + 1}{3} = 1$."},
                     {"label": "Optimizer", "content": "The slope of the loss with respect to $b$ is the mean of $2(\\hat y - y)$, which is $-2$. With the learning rate $0.5$: $b \\leftarrow 0 - 0.5 \\cdot (-2) = 1$."},
                     {"label": "Result", "content": "$\\hat y = 2x + 1$ gives 3, 5, 7. The loss is 0."}],
                 "meta": {"insight": "Nobody told the program \"add 1\". It found that in the examples."}},
                {"id": "u-viz-fit", "type": "visualizer", "title": "Now you are the optimizer",
                 "data": {"lens": "scatter-fit", "visualizerData": {
                     "points": [[1, 2.1], [2, 2.9], [3, 4.2], [4, 4.8], [5, 6.1], [6, 6.9]], "fit": "linear", "showResiduals": True, "draggablePoints": True,
                     "manualLine": {"enabled": True, "w": 0.3, "b": 1},
                     "instructions": "Hours open and cups sold (in tens). Change the slope and intercept of your own line, and make the errors as small as you can. Then compare with the fitted line. What you did by eye, an optimizer does with gradients or a formula."}}},
                {"id": "u-fill", "type": "fill-step", "title": "Your turn: predict and measure",
                 "data": {"steps": [
                     {"content": "A trained model says $\\hat y = 60 - 1.2\\,T$ cups at the temperature $T$. Today it's 25 °C, and in the evening Meena counts 34 cups sold."},
                     {"blank": True, "prompt": "The prediction is $60 - 1.2 \\cdot 25 = \\;?$", "format": "numeric", "answer": "30"},
                     {"blank": True, "prompt": "The squared error is $\\;?$", "format": "numeric", "answer": "16"}],
                     "explanation": "Predicting is inference: the parameters 60 and $-1.2$ stay fixed. Only training changes them."}},
                {"id": "u-gen", "type": "callout",
                 "data": {"variant": "key-idea", "label": "The real goal: new examples",
                          "body": "Nobody needs predictions for days that are over. What counts is **[[generalization]]**: good answers for days the model has never seen.\n\nThat's the difference from pure optimization. In Part A6, the lowest loss was the goal. Here, the training loss is only a **means**. So we always keep some data aside and test on it (B1.2)."}},
                {"id": "u-counter", "type": "counterexample", "title": "The perfect student who learned nothing",
                 "meta": {"misconception": "A model with zero error on its training data is the best model.",
                          "correction": "A program that simply stores all the examples and looks them up also has zero error. It has learned the answers by heart, including every random fluctuation, like a student who memorises old exam papers. On new days it does worse than a simple line. You can see this in the code of the next stage: the memory wins on past days and loses on new ones."}},
                {"id": "u-base", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Compared to what?",
                          "body": "\"The model has a mean squared error of 40.\" Is that good? You can't tell without a comparison. So start every project with a **[[baseline]]**:\n\n- **Regression:** always answer with the average of the training targets.\n- **Classification:** always answer with the most frequent class.\n- Often also: the method people use today.\n\nIf 90% of all emails aren't spam, then \"never spam\" is right 90% of the time without having learned anything."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "The predictions are 4 and 7, and the targets are 5 and 5. What is the mean squared error?",
                          "format": "numeric", "answer": "2.5", "tolerance": 0.001,
                          "explanation": "$\\frac{(4 - 5)^2 + (7 - 5)^2}{2} = \\frac{1 + 4}{2} = 2.5$."}},
                {"id": "u-pitfall-time", "type": "pitfall",
                 "meta": {"misconception": "The more columns I give the model, the better.",
                          "correction": "Only use what you'll **know at the moment of the prediction**. \"Number of empty cups in the evening\" predicts the sales perfectly, but tomorrow morning you don't have it yet. Such a column makes the model look brilliant in the test and useless in real life. This is called leakage, and it's one of the most common mistakes of all (B1.2)."}},
                {"id": "u-pitfall-cause", "type": "pitfall",
                 "meta": {"misconception": "If a feature predicts the target well, it causes it.",
                          "correction": "A model finds patterns that help to predict, not reasons. On days with many umbrellas, Meena sells more hot chai. Handing out umbrellas in the sunshine won't sell a single extra cup. For decisions of the type \"what happens if we change this?\", you need an experiment (A5.10)."}},
                {"id": "u-steps", "type": "callout",
                 "data": {"variant": "key-idea", "label": "A project from start to finish",
                          "body": "1. **Frame the problem.** What exactly do you predict, for whom, and what is known at that time?\n2. **Collect and look at the data.**\n3. **Split** it, and put the test data away.\n4. **Baseline.**\n5. **Train** models, compare them, and improve the features.\n6. **Test once** on the data you put away.\n7. **Use it, and watch it.** The world changes, and the model doesn't notice by itself.\n\nThe first step looks harmless and decides the most. In the Apply stage you'll practise it on five problems."}},
                {"id": "u-deeper", "type": "go-deeper", "title": "Why every model needs assumptions",
                 "content": "Suppose you know $y$ for $x = 1, 2, 3$. What is $y$ at $x = 4$? From the data alone, **anything** is possible: infinitely many functions go through the three points. To answer, you need an assumption, such as \"the relation is a straight line\" or \"similar inputs have similar outputs\".\n\nThese assumptions are called the **inductive bias** of a method. Each model family has its own. Linear models assume straight relations. Nearest neighbours assume that close points behave alike. Convolutional networks assume that a pattern means the same wherever it appears in the picture.\n\nThe **no-free-lunch theorem** makes this precise: averaged over *all possible* problems, no method beats any other. Methods are only better on the kind of problem that suits their assumptions. That's why there are so many of them, and why we compare them on data.\n\n**Parametric or not?** A line has two parameters, however much data you have. This is a *parametric* model. Nearest neighbours keep all the examples, so the model grows with the data. This is *non-parametric*. The first kind is compact and fast, and the second is flexible, but needs more data.",
                 "data": {"level": "advanced"}},
                {"id": "u-ml", "type": "case-study", "title": "Machine learning around you",
                 "content": "**Email.** Spam or not: classification. The labels come from people who press \"report spam\".\n\n**Maps.** The arrival time is regression, learned from millions of trips.\n\n**Shops.** \"Customers like you\" often begins with grouping: unsupervised.\n\n**Banks.** Is this card payment unusual? There are few labelled frauds, so supervised and unsupervised methods are combined.\n\n**Games and robots.** Reinforcement learning, often in a simulator, because mistakes cost nothing there.\n\n**Chat assistants.** Several kinds in a row: first self-supervised training on huge amounts of text, then supervised training on good example answers, and then reinforcement learning from feedback (Part D).\n\n**What stays the same.** Whether the model has 2 parameters or many billions, you'll find a model, a loss and an optimizer, and the question whether it works on new data."},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "Machine learning finds the rule from examples instead of having it written by hand.",
                     "Features go in, a prediction comes out, and the target is the correct answer.",
                     "Supervised: with answers. Unsupervised: without. Reinforcement: by acting and getting rewards.",
                     "An amount means regression. A category means classification, even if it's written as a number.",
                     "The recipe: model + loss + optimizer.",
                     "What counts is the result on new examples, not on the training data.",
                     "Always compare with a simple baseline, and only use what is known at prediction time."],
                     "formulas": ["\\hat y = f_\\theta(\\mathbf{x})",
                                  "\\hat\\theta = \\arg\\min_\\theta L(\\theta)",
                                  "L = \\frac1N \\sum_i \\ell(\\hat y_i, y_i)",
                                  "\\text{MSE} = \\frac1N \\sum_i (\\hat y_i - y_i)^2"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Learning one parameter from one example",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 2, "variable": "error", "answer": "-4"},
                                      {"atStep": 3, "variable": "w", "answer": "3.0"}]}},
                {"id": "r-code-rules", "type": "runnable-code", "title": "Rule book, memory, or a learned line?",
                 "data": {"code": CODE_RULES, "editable": True, "packages": [], "expectedOutput": OUT_RULES}},
                {"id": "r-code-groups", "type": "runnable-code", "title": "Two groups of customers, found without labels",
                 "data": {"code": CODE_GROUPS, "editable": True, "packages": [], "expectedOutput": OUT_GROUPS}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["We want to know which of four drinks a customer will order.",
                                    "We number them: 1 = chai, 2 = coffee, 3 = lassi, 4 = water.",
                                    "The target is now a number, so we use regression.",
                                    "A prediction of 2.5 means the customer will order something between coffee and lassi."],
                          "errorLine": 2,
                          "explanation": "The numbers are only names. There's nothing \"between\" coffee and lassi, and with another numbering the model would learn something else. The target is a category, so this is classification."}},
                {"id": "r-matching", "type": "matching", "title": "Match the task to the kind of learning",
                 "data": {"left": ["Estimate the price of a flat", "Decide whether a payment is fraud, from checked old cases", "Sort 10,000 songs into groups that sound alike, without given genres", "A robot learns to walk by trial and reward", "Guess the hidden next word of a text"],
                          "right": ["Regression", "Classification", "Unsupervised learning", "Reinforcement learning", "Self-supervised learning"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "Always ask first: what feedback does the program get?"}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Classical programming or machine learning: who writes the rule?", "back": "A person writes it, or the program finds it in the examples."},
                     {"front": "Feature and target", "back": "What the model may use, and what it should predict."},
                     {"front": "The three parts of the recipe", "back": "Model, loss, optimizer."},
                     {"front": "How do you tell regression from classification?", "back": "Do distances between the answers mean something? Yes: regression. No: classification."},
                     {"front": "Training and inference", "back": "Finding the parameters, and using them."},
                     {"front": "Generalization", "back": "Good results on examples the model has never seen."},
                     {"front": "Why a baseline?", "back": "Without a comparison, a score says nothing."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain to someone without a technical background what it means that a computer has \"learned\" to predict tomorrow's sales.",
                          "minChars": 80,
                          "modelAnswer": "Nobody told the computer how temperature and sales are connected. It got a list of past days with the correct numbers, made guesses, and changed a few internal numbers until its guesses fitted the list well. We say it has learned if it also makes good guesses for days that weren't on the list. It doesn't understand chai; it has found a pattern that repeats.",
                          "rubric": ["Learned from examples, not from written rules", "Numbers are adjusted until the predictions fit", "Must work on new days, not only on the old list"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "help",
                 "instruction": "A school wants to \"use AI against bad grades\". Turn this into a clear machine learning problem: one example, target, features, and the moment of the prediction.",
                 "solution": "One possible framing: one example is one pupil in one subject. The target is whether the final grade is below the pass mark (classification). The features are what is known after six weeks: absences, homework handed in, first test. The prediction is made in week 6, when there's still time to help. Not allowed: the final exam or anything later. Also discuss how the result is used. It should lead to support, not to labels that stick."},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "Would you use machine learning for (a) calculating the tax on a bill, (b) recognising from a photo whether a cup is broken, (c) predicting sales after the first three days of business? Give reasons.",
                 "solution": "(a) No: the rule is known and exact. (b) Yes: nobody can write down the rule for pixels, and examples are easy to collect. (c) Not yet: three examples are far too few. Start with the average or a rough estimate, and write down data for later."},
                {"id": "r-p3", "iconName": "calculator",
                 "instruction": "Out of 2,000 machine parts, 40 are faulty. A supplier offers a model with \"97% accuracy\". What do you say?",
                 "solution": "The baseline \"never faulty\" is right in $1960/2000 = 98\\%$ of cases, so it beats the model. Accuracy says little when one class is rare. Better questions: how many of the 40 faulty parts does it find, and how many false alarms does it raise? (B1.6)"},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "A trained model is $\\hat y = 4x + 3$. What does it predict for $x = 5$?",
                     "answer": "23", "tolerance": 0.001, "hint": "Just put 5 in."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "Predictions: 2, 4, 9. Targets: 4, 5, 11. What is the mean squared error?",
                     "answer": "3", "tolerance": 0.001, "hint": "The errors are $-2$, $-1$ and $-2$."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "A table has 200 rows and 6 columns, and one of the columns is the target. All the others may be used. How many features are there?",
                     "answer": "5", "tolerance": 0.001, "hint": "Rows are examples; columns are features or the target."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "A linear model has one weight for each of 5 features, plus one intercept. How many parameters does training have to find?",
                     "answer": "6", "tolerance": 0.001, "hint": "$w_1, \\dots, w_5$ and $b$."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "900 of 1,000 emails aren't spam. How often (in percent) is the baseline \"never spam\" right?",
                     "answer": "90", "tolerance": 0.001, "hint": "It's right for every email that isn't spam."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Write `split_columns(rows, target)`. `rows` is a list of dictionaries. Return two lists: the rows without the target column, and the target values. Don't change the original rows.",
                     "initialCode": "def split_columns(rows, target):\n    # TODO\n    pass\n\nrows = [{'temp': 31, 'cups': 28}, {'temp': 22, 'cups': 49}]\nprint(split_columns(rows, 'cups'))",
                     "solution": "def split_columns(rows, target):\n    features = [{k: v for k, v in row.items() if k != target} for row in rows]\n    return features, [row[target] for row in rows]\n\nrows = [{'temp': 31, 'cups': 28}, {'temp': 22, 'cups': 49}]\nprint(split_columns(rows, 'cups'))",
                     "expected": "([{'temp': 31}, {'temp': 22}], [28, 49])",
                     "tests": "_r = [{'a': 1, 'b': 2, 'y': 3}, {'a': 4, 'b': 5, 'y': 6}]\n_x, _y = split_columns(_r, 'y')\nassert _x == [{'a': 1, 'b': 2}, {'a': 4, 'b': 5}]\nassert _y == [3, 6]\nassert _r[0] == {'a': 1, 'b': 2, 'y': 3}, 'do not delete the column from the original rows'\nassert split_columns(_r, 'a')[1] == [1, 4]",
                     "hints": ["A dictionary comprehension with `if k != target` leaves one column out."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `most_frequent(labels)`: the classification baseline. Return the label that occurs most often. With a tie, return the one that appears first in the list.",
                     "initialCode": "def most_frequent(labels):\n    # TODO\n    pass\n\nprint(most_frequent(['ok', 'spam', 'ok', 'ok']))",
                     "solution": "def most_frequent(labels):\n    return max(labels, key=labels.count)\n\nprint(most_frequent(['ok', 'spam', 'ok', 'ok']))",
                     "expected": "ok",
                     "tests": "assert most_frequent(['ok', 'spam', 'ok', 'ok']) == 'ok'\nassert most_frequent([1, 0, 0, 1, 1]) == 1\nassert most_frequent(['b', 'a', 'a', 'b']) == 'b', 'with a tie, the first one in the list'\nassert most_frequent(['x']) == 'x'",
                     "hints": ["`labels.count(x)` counts how often `x` occurs.", "`max` with a `key` returns the first of several equally good items."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Which problem should you **not** solve with machine learning?",
                     "options": ["Recognising speech", "Converting degrees Celsius to Fahrenheit", "Filtering spam", "Estimating delivery times"], "correctAnswer": 1,
                     "explanation": "There's an exact formula for it."},
                    {"id": "pcon-2", "question": "You want to predict in the morning how many cups you'll sell that day. Which feature isn't allowed?",
                     "options": ["Yesterday's sales", "The weekday", "The weather forecast", "The amount of money in the till that evening"], "correctAnswer": 3,
                     "explanation": "In the morning you don't know it yet. A model that uses it can't be used in practice."},
                    {"id": "pcon-3", "question": "What happens at inference?",
                     "options": ["The finished model makes predictions for new inputs", "The parameters are adjusted", "The data is labelled by people", "The loss function is chosen"], "correctAnswer": 0,
                     "explanation": "Training finds the parameters, and inference uses them."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? Select all.",
             "options": ["In supervised learning, every training example has a target", "If the target is written as a number, the task is always regression", "A model that is perfect on the training data can fail on new data", "Unsupervised learning needs correct answers as well", "The loss measures how bad the predictions are"],
             "correctAnswer": [0, 2, 4],
             "explanation": "Numbers can be mere names (digits, postcodes), and unsupervised methods work without answers."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "The predictions are 3 and 8, and the targets are 5 and 4. What is the mean squared error?",
             "correctAnswer": "10", "tolerance": 0.001,
             "explanation": "$\\frac{(-2)^2 + 4^2}{2} = \\frac{20}{2} = 10$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "The main goal of machine learning is the smallest possible loss on the training data.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: the goal is good predictions for new examples. The training loss is only a means to get there."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "A trained model says $\\hat y = 50 - 2x$. What does it predict for $x = 12$?",
             "correctAnswer": "26", "tolerance": 0.001,
             "explanation": "$50 - 24 = 26$."},
            {"id": "q5", "type": "mcq", "dimension": "Intuition",
             "question": "A company has 50,000 customers in a table, without any labels, and wants to know which types exist. What fits?",
             "options": ["Regression", "Classification", "Reinforcement learning", "Unsupervised learning (finding groups)"], "correctAnswer": 3,
             "explanation": "There's no target column. If people first defined and labelled the types, it would become classification."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "The training targets are 10, 20 and 30. The baseline always predicts their mean. What is its squared error on a new example with $y = 26$?",
             "correctAnswer": "36", "tolerance": 0.001,
             "explanation": "The mean is 20, and $(20 - 26)^2 = 36$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This model has a perfect score, and that's suspicious. What's wrong?",
             "code": "X = table[['temperature', 'weekday', 'cups_sold']]\ny = table['cups_sold']\nmodel.fit(X, y)\nprint(model.score(X, y))   # 1.0",
             "options": ["`fit` must be called twice", "The target `cups_sold` is also among the features, so the model can simply copy it (and it's tested on its training data)", "`weekday` can't be used as a feature", "The score should be negative"], "correctAnswer": 1,
             "explanation": "Remove the target from `X`, and measure on data that wasn't used for training. If a result is too good to be true, look for a leak first."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "A model predicts cups sold with a mean squared error of 55 on new days. Always predicting the average gives 52. What do you conclude?",
             "options": ["The model is good, because 55 is a small number", "The average can't be a model", "The model hasn't learned anything useful yet. Check the features, the data and the training", "The model needs a larger learning rate"], "correctAnswer": 2,
             "explanation": "It loses against the simplest baseline. Without that comparison, you might have used it."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps of a machine learning project.",
             "items": ["Train models and compare them with the baseline", "Say exactly what is predicted, and what is known at that time", "Use the model and keep watching it", "Collect the data and put a test part aside"],
             "correctAnswer": [1, 3, 0, 2],
             "explanation": "Frame, data, train, use."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"Explain the difference between supervised, unsupervised and reinforcement learning, and what most supervised methods have in common.\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["The difference is the feedback: correct answers for every example, no answers at all, or rewards for actions, each with an example",
                               "Supervised learning splits into regression (amounts) and classification (categories)",
                               "The common recipe is model, loss and optimizer, judged on new data and against a baseline"],
             "explanation": "Feedback, subtypes, and the shared recipe."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**From a question to a learned rule.** First frame five real problems. Then build the recipe *model + loss + optimizer* twice, with completely different parts.\n\n1. `FRAMES`: for each of the five problems, name the kind of learning and the target column.\n2. `mse` and `fit_line`: a line, the squared error, and gradient descent.\n3. `fit_threshold` and `beats_baseline`: a yes/no rule that is found by trying out, and the most important question at the end: is the model better than the simple average on **new** data?",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Frame five problems", "description": "Kind of learning and target column.", "tests": M1_TESTS},
                {"id": "m2", "title": "Learn a line", "description": "Model, loss and gradient descent.", "tests": M2_TESTS},
                {"id": "m3", "title": "Learn a yes/no rule", "description": "Best threshold, and a fair comparison.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}
for _q in chapter["stages"]["practice"]["tabs"]["coding"]["questions"]:
    assert run(_q["solution"]) == _q["expected"], _q["id"]

with open(OUT, "w", encoding="utf-8") as f_out:
    json.dump(chapter, f_out, indent=2, ensure_ascii=False)
    f_out.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
