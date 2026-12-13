"""
Generates A4.7 "Backpropagation and Automatic Differentiation" (MML 5.6, written in our own words).

Run from the repo root:
    python3 scripts/content/vector-calculus/a4_7_backprop_autodiff.py
Check with scripts/content/verify_chapter.py.
"""
import contextlib
import io
import json
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "src", "content", "modules", "vector-calculus", "chapters", "07-backpropagation-autodiff.json")

PURPLE, DARK, ORANGE, BLUE = "#7B287D", "#330C2F", "#E07A5F", "#3D8BFD"


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def close(a, b, tol=1e-7):
    return math.isclose(a, b, rel_tol=tol, abs_tol=tol)


def sig(z):
    return 1 / (1 + math.exp(-z))


def central(f, x, h=1e-6):
    return (f(x + h) - f(x - h)) / (2 * h)


# ---------------------------------------------------------------------------
# Numbers used in the lesson (all checked)
# ---------------------------------------------------------------------------
# f(x, y) = sin(x y) + x at (2, 3)
F = lambda x, y: math.sin(x * y) + x  # noqa: E731
assert round(math.sin(6), 4) == -0.2794 and round(F(2, 3), 4) == 1.7206 and round(math.cos(6), 4) == 0.9602
DFX, DFY = 1 + 3 * math.cos(6), 2 * math.cos(6)
assert close(central(lambda x: F(x, 3), 2), DFX) and close(central(lambda y: F(2, y), 3), DFY)
assert round(DFX, 4) == 3.8805 and round(DFY, 4) == 1.9203
# neuron: x = 2, target 1, w = 0.5, b = 0: L = (sigmoid(w x + b) - 1)^2
L = lambda w, b: (sig(w * 2 + b) - 1) ** 2  # noqa: E731
A1 = sig(1)
assert round(A1, 4) == 0.7311 and round(L(0.5, 0), 4) == 0.0723
dLda, dadz = 2 * (A1 - 1), A1 * (1 - A1)
dLdz = dLda * dadz
assert round(dLda, 4) == -0.5379 and round(dadz, 4) == 0.1966 and round(dLdz, 4) == -0.1058
assert close(central(lambda w: L(w, 0), 0.5), 2 * dLdz) and close(central(lambda b: L(0.5, b), 0), dLdz)
assert round(2 * dLdz, 4) == -0.2115
# depth: sigmoid slope <= 1/4, ten layers
assert 0.25 ** 10 < 1e-6 and round(0.25 ** 10 * 1e7, 2) == 9.54
# fan-out trace: f = x y + x at (3, 4)
assert 3 * 4 + 3 == 15
# cost counting: n inputs, finite differences need 2n evaluations
assert 2 * 1_000_000 == 2_000_000
# quiz: f = x * y at (2, 5): df/dx = 5 ; f = (x + y) * y at (1, 2): df/dy = x + 2y = 5 ; df/dx = 2
assert close(central(lambda y: (1 + y) * y, 2), 5) and close(central(lambda x: (x + 2) * 2, 1), 2)
# quick check: f = x * x * x via graph at x = 2 -> 12
assert close(central(lambda x: x * x * x, 2), 12)

TRACE_CODE = """x, y = 3, 4
m = x * y
f = m + x
df_dm = 1
df_dy = df_dm * x
df_dx = df_dm * y + 1"""


def build_trace(code):
    ns, trace = {}, []
    for i, src in enumerate(code.split("\n"), start=1):
        exec(src, {}, ns)
        trace.append({"line": i, "vars": dict(ns)})
    return trace


TRACE = build_trace(TRACE_CODE)
assert TRACE[5]["vars"]["df_dx"] == 5 and TRACE[4]["vars"]["df_dy"] == 3
TRACE[1]["note"] = "Forward pass: store every intermediate value (m = 12)."
TRACE[2]["note"] = "f = m + x = 15."
TRACE[3]["note"] = "Backward pass starts at the output: ∂f/∂f = 1, and + passes it straight through, so ∂f/∂m = 1."
TRACE[4]["note"] = "m = x·y: the local slope w.r.t. y is x, so ∂f/∂y = 1 · 3."
TRACE[5]["note"] = "x is used twice (in m and directly in f): the two paths ADD, 1 · 4 + 1 = 5."

CODE_MANUAL = """import math

x, y = 2.0, 3.0
# forward pass: compute and remember every node
m = x * y
s = math.sin(m)
f = s + x

# backward pass: start from df/df = 1 and walk the graph in reverse
df = 1.0
ds = df * 1.0                  # f = s + x
dx = df * 1.0                  # ... the direct path to x
dm = ds * math.cos(m)          # s = sin(m)
dx += dm * y                   # m = x * y  (second path to x: accumulate!)
dy = dm * x

h = 1e-6
num_dx = (math.sin((x + h) * y) + x + h - math.sin((x - h) * y) - (x - h)) / (2 * h)
num_dy = (math.sin(x * (y + h)) - math.sin(x * (y - h))) / (2 * h)
print('f =', round(f, 4))
print('backprop    dx, dy =', round(dx, 4), round(dy, 4))
print('finite diff dx, dy =', round(num_dx, 4), round(num_dy, 4))"""

CODE_DEPTH = """import math

def sigmoid(z):
    return 1 / (1 + math.exp(-z))

# The gradient reaching layer 1 of a deep chain is a PRODUCT of one local slope per layer.
for depth in [1, 5, 10, 20]:
    g = 1.0
    for _ in range(depth):
        s = sigmoid(0.0)
        g *= s * (1 - s)                 # best case for sigmoid: slope 0.25
    print(f'{depth:>2} sigmoid layers: gradient x {g:.1e}')

for depth in [10, 20]:
    print(f'{depth} layers with slope 1.5 each: gradient x {1.5 ** depth:.1e}')"""

OUT_MANUAL, OUT_DEPTH = run(CODE_MANUAL), run(CODE_DEPTH)
assert "backprop    dx, dy = 3.8805 1.9203" in OUT_MANUAL and "finite diff dx, dy = 3.8805 1.9203" in OUT_MANUAL
assert "10 sigmoid layers: gradient x 9.5e-07" in OUT_DEPTH and "20 layers with slope 1.5 each: gradient x 3.3e+03" in OUT_DEPTH

# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
APPLY_STARTER = '''import math

class Value:
    """A number that remembers how it was computed, so it can backpropagate."""

    def __init__(self, data, parents=(), local_grads=()):
        self.data = data
        self.grad = 0.0
        self.parents = parents            # the Values this one was computed from
        self.local_grads = local_grads    # d(self)/d(parent) for each parent

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        # TODO: return a Value whose data is the sum, with parents (self, other)
        # and local gradients (1, 1)
        pass

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        # TODO: product; local gradients are (other.data, self.data)
        pass

    __radd__ = __add__                    # so that 2 + Value(3) works
    __rmul__ = __mul__

    def sin(self):
        # TODO: local gradient cos(self.data)
        pass

    def sigmoid(self):
        # TODO: local gradient s * (1 - s)
        pass

    def backward(self):
        # TODO: 1. list all Values in topological order (parents before children)
        #       2. set self.grad = 1
        #       3. go through the list in REVERSE; for each node, add
        #          node.grad * local_grad to each parent's grad
        pass


def grad_check(f, xs, h=1e-6):
    # TODO: f takes a list of Values and returns a Value.
    # Return the largest |autodiff gradient - central difference| over all inputs.
    pass


def train_neuron(x, y, w=0.5, b=0.0, lr=1.0, steps=100):
    # TODO: loss = (sigmoid(w * x + b) - y)^2 built from Values; each step
    # run backward and update w, b. Return (w, b, final_loss).
    pass


x, y = Value(3.0), Value(4.0)
f = x * y + x
f.backward()
print(f.data, x.grad, y.grad)
'''

M1_TESTS = """x, y = Value(3.0), Value(4.0)
f = x * y + x
assert f.data == 15
f.backward()
assert x.grad == 5 and y.grad == 3, 'x is used twice: its gradients must ADD'
a = Value(2.0)
g = a * a * a
g.backward()
assert g.data == 8 and a.grad == 12
c = Value(1.5)
h = 2 * c + 1
h.backward()
assert h.data == 4 and c.grad == 2, 'constants on the left need __radd__ / __rmul__'"""

M2_TESTS = """import math
x, y = Value(2.0), Value(3.0)
f = (x * y).sin() + x
f.backward()
assert abs(f.data - (math.sin(6) + 2)) < 1e-12
assert abs(x.grad - (1 + 3 * math.cos(6))) < 1e-12 and abs(y.grad - 2 * math.cos(6)) < 1e-12
s = Value(0.0).sigmoid()
assert s.data == 0.5
err = grad_check(lambda v: (v[0] * v[1]).sin() + v[0] * v[2].sigmoid(), [0.7, -1.3, 2.0])
assert err < 1e-6, 'autodiff and finite differences must agree'
d = Value(1.0)
e = d * d + d * 3
e.backward()
e2 = d * 2
d.grad = 0.0
e2.backward()
assert d.grad == 2, 'backward on a new graph after resetting grad'"""

M3_TESTS = """import math
w, b, loss = train_neuron(2.0, 1.0)
start = (1 / (1 + math.exp(-1.0)) - 1) ** 2
assert loss < start / 4, 'training must reduce the loss a lot'
assert 1 / (1 + math.exp(-(w * 2 + b))) > 0.9, 'the neuron now outputs close to the target 1'
w0, b0 = Value(0.5), Value(0.0)
L = ((w0 * 2.0 + b0).sigmoid() + (-1.0)) * ((w0 * 2.0 + b0).sigmoid() + (-1.0))
L.backward()
assert abs(w0.grad - (-0.21150837113706686)) < 1e-9 and abs(b0.grad - (-0.10575418556853343)) < 1e-9"""

# ---------------------------------------------------------------------------
# Chapter
# ---------------------------------------------------------------------------
chapter = {
    "id": "vc-backprop",
    "slug": "07-backpropagation-autodiff",
    "title": "Backpropagation and Automatic Differentiation",
    "glossary": [
        {"term": "computation graph", "definition": "A function broken into elementary operations (add, multiply, sin, …) as nodes, with edges showing which results feed which. Every program that computes a number defines one."},
        {"term": "forward pass", "definition": "Evaluating the computation graph from inputs to output, storing every intermediate value for later."},
        {"term": "backward pass", "definition": "Walking the graph from the output back to the inputs, multiplying local derivatives and summing over paths, to get the gradient of the output w.r.t. every node."},
        {"term": "backpropagation", "definition": "Reverse-mode automatic differentiation applied to a neural network's loss: the chain rule, organised so every gradient is computed once and reused."},
        {"term": "automatic differentiation", "definition": "Computing exact derivatives of a program by applying the chain rule to its elementary operations. Not symbolic (no formula is built) and not numerical (no step size h)."},
        {"term": "reverse mode", "definition": "Autodiff that propagates $\\frac{\\partial \\text{output}}{\\partial \\text{node}}$ backwards; one pass gives the gradient w.r.t. all inputs. Ideal for one loss and many parameters. Computes vector–Jacobian products."},
        {"term": "forward mode", "definition": "Autodiff that carries $\\frac{\\partial \\text{node}}{\\partial \\text{input}}$ forwards with the values; one pass per input. Ideal for few inputs and many outputs. Computes Jacobian–vector products."},
        {"term": "vanishing gradient", "definition": "Gradients shrinking towards 0 as they pass back through many layers, because they are products of many small local slopes. The opposite, products of slopes above 1, gives exploding gradients."},
        {"term": "gradient check", "definition": "Comparing an implemented gradient with central finite differences on a small example; relative errors around $10^{-7}$ or below mean it's right."},
    ],
    "stages": {
        # =====================================================================
        "understand": {
            "blocks": [
                {"id": "u-story", "type": "story", "title": "A Million Knobs",
                 "content": "In A4.4 you found gradients numerically: nudge one parameter, recompute the loss, repeat. That costs two loss evaluations **per parameter**. A small modern network has a million parameters: two million forward passes for one gradient, and training needs thousands of gradients.\n\nYet PyTorch's `loss.backward()` gets all million partial derivatives for roughly the cost of **two or three** forward passes. The trick is not new mathematics: it's the chain rule from A4.2, organised cleverly on a **computation graph**, reusing every intermediate result. That organisation is called **backpropagation**, and in general **automatic differentiation**. It is the single algorithm that makes deep learning possible."},
                {"id": "u-graph", "type": "callout",
                 "data": {"variant": "definition", "label": "Computation graphs",
                          "body": "Any formula can be broken into elementary steps. For $f(x, y) = \\sin(xy) + x$:\n\n$$m = x \\cdot y, \\qquad s = \\sin m, \\qquad f = s + x.$$\n\nEach step is a node of the **[[computation graph]]**, with edges from its inputs. Each node knows two things: how to compute its value from its inputs, and its **local derivatives** (for $m = xy$: $\\frac{\\partial m}{\\partial x} = y$, $\\frac{\\partial m}{\\partial y} = x$; for $s = \\sin m$: $\\cos m$)."}},
                {"id": "u-backprop", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Forward, then backward",
                          "body": "1. **[[forward pass]]**: compute every node's value, inputs to output, and **store them**.\n2. **[[backward pass]]**: set $\\bar f = \\frac{\\partial f}{\\partial f} = 1$ at the output. Visit nodes in reverse order; each node passes its gradient back to its inputs, multiplied by the local derivative:\n\n$$\\bar u \\mathrel{+}= \\bar v \\cdot \\frac{\\partial v}{\\partial u} \\quad \\text{for every edge } u \\to v.$$\n\nThe $+=$ matters: if a node feeds several others (**fan-out**), its gradient is the **sum** over all paths. This is the multivariable chain rule, and each local derivative is used exactly once."}},
                {"id": "u-viz", "type": "visualizer", "title": "f(x, y) = sin(xy) + x: run the forward pass, then the backward pass",
                 "data": {"lens": "computation-graph", "visualizerData": {
                     "nodes": [{"id": "x", "op": "input", "value": 2}, {"id": "y", "op": "input", "value": 3},
                               {"id": "m", "op": "mul", "inputs": ["x", "y"], "label": "m = x·y"},
                               {"id": "s", "op": "sin", "inputs": ["m"], "label": "s = sin m"},
                               {"id": "f", "op": "add", "inputs": ["s", "x"], "label": "f = s + x"}],
                     "mode": "forward-then-backward",
                     "instructions": "Step forward to fill in the values, then backward to see the gradients. $x$ receives gradient along two paths; they add up to $1 + 3\\cos 6 \\approx 3.88$."}}},
                {"id": "u-we", "type": "worked-example", "title": "Backprop through sin(xy) + x by hand",
                 "data": [
                     {"label": "Forward", "content": "$x = 2$, $y = 3$: $m = 6$, $s = \\sin 6 \\approx -0.2794$, $f \\approx 1.7206$."},
                     {"label": "Output", "content": "$\\bar f = 1$. Addition passes gradient through unchanged: $\\bar s = 1$, and $x$ gets $1$ from this path."},
                     {"label": "Through sin", "content": "$\\bar m = \\bar s\\cos m = \\cos 6 \\approx 0.9602$."},
                     {"label": "Through ×", "content": "$\\bar y = \\bar m \\cdot x \\approx 1.9203$; $x$ gets $\\bar m \\cdot y \\approx 2.8805$ from this path."},
                     {"label": "Sum the paths", "content": "$\\bar x = 1 + 2.8805 = 3.8805$. Finite differences agree to every digit shown."}],
                 "meta": {"insight": "Each node's backward step uses only its own local derivative and the gradient arriving from above. That locality is what makes it automatable."}},
                {"id": "u-qc", "type": "quick-check",
                 "data": {"question": "Backprop through $g = a \\cdot a \\cdot a$ (computed as $(a \\cdot a) \\cdot a$) at $a = 2$. What is $\\bar a$?",
                          "format": "numeric", "answer": "12",
                          "explanation": "$a$ is used three times; the paths sum to $3a^2 = 12$, matching $\\frac{d}{da}a^3$."}},
                {"id": "u-we-neuron", "type": "worked-example", "title": "One neuron, one training example",
                 "data": [
                     {"label": "Graph", "content": "$z = wx + b$, $a = \\sigma(z)$, $L = (a - y)^2$ with $x = 2$, target $y = 1$, $w = 0.5$, $b = 0$."},
                     {"label": "Forward", "content": "$z = 1$, $a = \\sigma(1) \\approx 0.7311$, $L \\approx 0.0723$."},
                     {"label": "Backward", "content": "$\\bar a = 2(a - y) \\approx -0.5379$; $\\bar z = \\bar a\\cdot a(1 - a) \\approx -0.5379 \\times 0.1966 \\approx -0.1058$."},
                     {"label": "Parameters", "content": "$\\bar w = \\bar z\\cdot x \\approx -0.2115$ and $\\bar b = \\bar z \\approx -0.1058$. Both negative: increase $w$ and $b$ to push $a$ towards 1."}],
                 "meta": {"insight": "$\\bar z$ is the 'error signal' $\\delta$ of A4.6; the weight gradient is $\\delta$ times the input."}},
                {"id": "u-viz-neuron", "type": "visualizer", "title": "The neuron as a graph: L = (sigmoid(w·x + b) − y)²",
                 "data": {"lens": "computation-graph", "visualizerData": {
                     "nodes": [{"id": "w", "op": "input", "value": 0.5}, {"id": "x", "op": "input", "value": 2},
                               {"id": "b", "op": "input", "value": 0}, {"id": "y", "op": "input", "value": 1},
                               {"id": "wx", "op": "mul", "inputs": ["w", "x"], "label": "w·x"},
                               {"id": "z", "op": "add", "inputs": ["wx", "b"], "label": "z"},
                               {"id": "a", "op": "sigmoid", "inputs": ["z"], "label": "a = σ(z)"},
                               {"id": "d", "op": "sub", "inputs": ["a", "y"], "label": "a − y"},
                               {"id": "L", "op": "square", "inputs": ["d"], "label": "L"}],
                     "mode": "forward-then-backward",
                     "instructions": "Change $w$ or $b$ and rerun: the gradients on $w$ and $b$ are what gradient descent uses."}}},
                {"id": "u-modes", "type": "comparison",
                 "data": {"headers": ["Property", "[[forward mode]]", "[[reverse mode]] (backprop)"],
                          "items": [
                              ["Carries", "$\\frac{\\partial\\,\\text{node}}{\\partial\\,\\text{one input}}$ along with the values", "$\\frac{\\partial\\,\\text{output}}{\\partial\\,\\text{node}}$ backwards from the output"],
                              ["One pass gives", "a Jacobian–vector product $J v$ (one column)", "a vector–Jacobian product $v^\\top J$ (one row)"],
                              ["Cheap when", "few inputs, many outputs", "few outputs (one loss!), many inputs"],
                              ["Memory", "small: nothing to store", "must store the forward pass's values"],
                              ["Used for", "sensitivity of a simulation to a few settings", "training every neural network"]]}},
                {"id": "u-vjp", "type": "callout",
                 "data": {"variant": "note", "label": "Never build the Jacobian",
                          "body": "Reverse mode never forms a Jacobian matrix. Each layer only needs a rule for $v^\\top J$: for a dense layer that's $W^\\top\\delta$ (A4.6), for an elementwise activation it's an elementwise product with $\\sigma'(z)$ (A4.5's diagonal). For a layer with a million inputs and outputs the Jacobian would have $10^{12}$ entries, but the vector–Jacobian product costs about as much as the layer's forward pass."}},
                {"id": "u-prediction", "type": "prediction-prompt",
                 "content": "A 10-layer network uses sigmoid activations. Each layer's local slope $\\sigma'(z)$ is at most $0.25$. Roughly how much smaller can the gradient reaching layer 1 be compared with the gradient at the output?",
                 "data": {"options": ["About 2.5 times", "About 40 times", "About a million times", "The same size"],
                          "answer": "About a million times ($0.25^{10} \\approx 10^{-6}$).",
                          "explanation": "Backprop multiplies one local slope per layer. Ten factors of at most $\\tfrac14$ give at most $\\approx 9.5 \\times 10^{-7}$: the early layers barely learn. That's the **[[vanishing gradient]]** problem."}},
                {"id": "u-depth", "type": "callout",
                 "data": {"variant": "key-idea", "label": "Depth multiplies gradients",
                          "body": "Because the backward pass multiplies local slopes, depth turns small effects into huge ones. Slopes below 1 make gradients **vanish** ($0.25^{10} \\approx 10^{-6}$); slopes above 1 make them **explode** ($1.5^{20} \\approx 3300$). The cures you'll meet in C1–C2 all target this product: ReLU (slope exactly 1 when active), careful weight initialisation, normalisation layers, residual connections ($x + F(x)$ has a slope of at least about 1 through the shortcut), and gradient clipping."}},
                {"id": "u-memory", "type": "callout",
                 "data": {"variant": "note", "label": "Why training uses so much memory",
                          "body": "The backward pass needs the forward pass's stored values (to evaluate $\\cos m$, $a(1 - a)$, the input $x$ in $\\delta x^\\top$, …). So training keeps every layer's activations in memory until the backward pass reaches it, which is why training needs far more GPU memory than inference. **Gradient checkpointing** stores only some layers and recomputes the rest during the backward pass, trading extra compute for memory."}},
                {"id": "u-counter", "type": "counterexample", "title": "Autodiff is neither symbolic nor numerical",
                 "content": "**Symbolic** differentiation (like mathjs or a CAS) builds a formula for $f'$, which can blow up in size. **Numerical** differentiation uses a step $h$ and has rounding/truncation error. **Automatic** differentiation applies exact local derivatives to the numbers flowing through the program: no formula is built, and no $h$ is used, so the result is exact up to floating-point rounding.",
                 "meta": {"misconception": "`loss.backward()` estimates gradients with tiny finite differences.",
                          "correction": "It applies the chain rule to the recorded operations, exactly. Finite differences are only used to *check* it (gradient checking)."}},
                {"id": "u-pitfall", "type": "pitfall",
                 "meta": {"misconception": "When a variable is used in two places, the second gradient overwrites the first.",
                          "correction": "Gradients from different paths **add** ($\\bar u \\mathrel{+}= \\dots$). Overwriting gives $\\bar x = 2.88$ instead of $3.88$ for $\\sin(xy) + x$. The same accumulation is why PyTorch makes you call `optimizer.zero_grad()` between steps: otherwise gradients from the previous step keep adding up."}},
                {"id": "u-summary", "type": "summary",
                 "data": {"points": [
                     "A computation graph splits a function into elementary operations with known local derivatives.",
                     "Forward pass: compute and store values. Backward pass: from $\\bar f = 1$, push $\\bar u \\mathrel{+}= \\bar v\\,\\partial v/\\partial u$ along every edge in reverse.",
                     "Fan-out: gradients from different paths add.",
                     "Reverse mode gets all parameter gradients for a few forward passes' cost (vector–Jacobian products); forward mode suits few inputs.",
                     "Backprop stores activations (memory); depth multiplies slopes (vanishing/exploding gradients).",
                     "Check any gradient implementation against central differences (gradient check)."],
                     "formulas": ["\\bar u = \\sum_{v:\\,u \\to v}\\bar v\\,\\frac{\\partial v}{\\partial u}, \\quad \\bar f = 1",
                                  "\\frac{\\partial L}{\\partial x_1} = \\frac{\\partial L}{\\partial x_n}\\prod_{k}\\frac{\\partial x_{k+1}}{\\partial x_k}"]}},
            ]
        },
        # =====================================================================
        "reinforce": {
            "blocks": [
                {"id": "r-trace", "type": "code-trace", "title": "Fan-out: a variable used twice",
                 "data": {"code": TRACE_CODE, "trace": TRACE,
                          "predict": [{"atStep": 5, "variable": "df_dx", "answer": "5"}]}},
                {"id": "r-code-manual", "type": "runnable-code", "title": "Backprop by hand, checked with finite differences",
                 "data": {"code": CODE_MANUAL, "editable": True, "packages": [], "expectedOutput": OUT_MANUAL}},
                {"id": "r-code-depth", "type": "runnable-code", "title": "Gradients through deep chains",
                 "data": {"code": CODE_DEPTH, "editable": True, "packages": [], "expectedOutput": OUT_DEPTH}},
                {"id": "r-we-cost", "type": "worked-example", "title": "Why reverse mode wins for training",
                 "data": [
                     {"label": "Finite differences", "content": "One million parameters, two loss evaluations each: $2 \\times 10^6$ forward passes per gradient."},
                     {"label": "Forward mode", "content": "One pass per input direction: $10^6$ passes (exact, but still one per parameter)."},
                     {"label": "Reverse mode", "content": "One forward pass plus one backward pass (each about the same cost): all $10^6$ partials at once."},
                     {"label": "The catch", "content": "Reverse mode needs the stored forward values, so it trades memory for speed."}],
                 "meta": {"insight": "One scalar loss, many parameters: exactly the shape reverse mode is built for."}},
                {"id": "r-spot", "type": "spot-the-error", "title": "Find the flaw",
                 "data": {"mode": "math",
                          "lines": ["For $f = xy + x$ at $(3, 4)$: forward pass $m = xy = 12$, $f = m + x = 15$.",
                                    "Backward: $\\bar f = 1$, so $\\bar m = 1$ and $\\bar y = \\bar m\\cdot x = 3$.",
                                    "From $m = xy$: $\\bar x = \\bar m \\cdot y = 4$; then from $f = m + x$: $\\bar x = 1$.",
                                    "So $\\frac{\\partial f}{\\partial x} = 1$."],
                          "errorLine": 2,
                          "explanation": "The second path overwrote the first. Gradients accumulate: $\\bar x = 4 + 1 = 5$, matching $\\frac{\\partial}{\\partial x}(xy + x) = y + 1$."}},
                {"id": "r-matching", "type": "matching", "title": "Match the node to its local derivatives",
                 "data": {"left": ["$v = a + b$", "$v = a \\cdot b$", "$v = \\sin a$", "$v = \\sigma(a)$", "$v = a^2$"],
                          "right": ["$1$ and $1$", "$b$ and $a$", "$\\cos a$", "$v(1 - v)$", "$2a$"],
                          "correctPairs": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                          "explanation": "An autodiff library is essentially this table plus the backward loop."}},
                {"id": "r-cards", "type": "flip-cards", "title": "Quick recall",
                 "data": {"shuffle": True, "cards": [
                     {"front": "Backward rule along an edge $u \\to v$", "back": "$\\bar u \\mathrel{+}= \\bar v\\,\\frac{\\partial v}{\\partial u}$."},
                     {"front": "Starting value of the backward pass", "back": "$\\bar f = 1$ at the output."},
                     {"front": "Fan-out", "back": "Gradients from all paths are summed."},
                     {"front": "Reverse mode computes…", "back": "Vector–Jacobian products; all input gradients in one pass."},
                     {"front": "Why training needs more memory than inference", "back": "Stored activations for the backward pass."},
                     {"front": "Vanishing gradients", "back": "Products of many slopes < 1 in deep networks."},
                     {"front": "Gradient check", "back": "Compare with central differences; tiny relative error = correct."}]}},
                {"id": "r-explain", "type": "explain-back", "title": "Explain it back",
                 "data": {"prompt": "In 2–4 sentences, explain how backpropagation computes all the gradients of a loss so cheaply, and what it has to store.",
                          "minChars": 80,
                          "modelAnswer": "The loss is a computation graph of simple operations with known local derivatives. After a forward pass that stores every intermediate value, a backward pass starts from 1 at the loss and, visiting nodes in reverse, multiplies the incoming gradient by each local derivative and adds it to the inputs' gradients. Every node is visited once, so all parameter gradients cost about as much as one or two extra forward passes; the price is keeping the forward values in memory.",
                          "rubric": ["Graph of elementary ops with local derivatives", "Reverse sweep: multiply by local derivatives, sum over paths", "Cost ~ a forward pass, but must store activations"]}},
            ],
            "practices": [
                {"id": "r-p1", "iconName": "calculator",
                 "instruction": "Backprop through $f = (x + y)\\cdot y$ at $x = 1$, $y = 2$. Find $\\bar x$ and $\\bar y$.",
                 "solution": "$s = x + y = 3$, $f = s\\cdot y = 6$. $\\bar s = y = 2$, so $\\bar x = 2$; $\\bar y = s + \\bar s = 3 + 2 = 5$ (two paths). Check: $f = xy + y^2$, $\\partial_y f = x + 2y = 5$ ✓"},
                {"id": "r-p2", "iconName": "help",
                 "instruction": "You need the full $100 \\times 3$ Jacobian of a function from $\\mathbb{R}^3$ to $\\mathbb{R}^{100}$. Forward or reverse mode?",
                 "solution": "Forward mode: 3 passes (one per input) give all 3 columns. Reverse mode would need 100 passes (one per output row)."},
                {"id": "r-p3", "iconName": "help",
                 "instruction": "Your hand-written backward pass and a central-difference check differ by a relative error of $0.3$. What do you conclude?",
                 "solution": "There's a bug (typical good agreement is $10^{-7}$ or smaller). Common causes: overwriting instead of accumulating at a fan-out, a wrong local derivative, a missing transpose, or using a value from the wrong step."},
            ],
        },
        # =====================================================================
        "practice": {
            "tabs": {
                "math": {"questions": [
                    {"id": "pm-1", "type": "math-numerical",
                     "question": "For $f = xy + x$ at $(3, 4)$, what is $\\bar x = \\frac{\\partial f}{\\partial x}$?",
                     "answer": "5", "hint": "Two paths: $y$ and $1$."},
                    {"id": "pm-2", "type": "math-numerical",
                     "question": "For $f = (x + y)\\cdot y$ at $(1, 2)$, what is $\\bar y$?",
                     "answer": "5", "hint": "$x + 2y$."},
                    {"id": "pm-3", "type": "math-numerical",
                     "question": "For $f = x\\cdot y$ at $(2, 5)$, what is $\\bar x$?",
                     "answer": "5", "hint": "The local derivative of $x\\cdot y$ w.r.t. $x$ is $y$."},
                    {"id": "pm-4", "type": "math-numerical",
                     "question": "A network has 1000 parameters. How many loss evaluations does a central-difference gradient need?",
                     "answer": "2000", "hint": "Two per parameter."},
                    {"id": "pm-5", "type": "math-numerical",
                     "question": "In the neuron example, $\\bar z \\approx -0.1058$ and $x = 2$. What is $\\bar w$ (4 decimals)?",
                     "answer": "-0.2115", "hint": "$\\bar w = \\bar z \\cdot x$."},
                ]},
                "coding": {"questions": [
                    {"id": "pc-1", "type": "code-completion",
                     "instruction": "Finish the backward pass by hand for $f = \\sin(xy) + x$. Remember that $x$ has two paths.",
                     "initialCode": "import math\n\nx, y = 2.0, 3.0\nm = x * y\ns = math.sin(m)\nf = s + x\n\nds = 1.0\ndx = 1.0               # path through f = s + x\n# TODO: dm, then add the second path into dx, then dy\n\nprint(round(dx, 4), round(dy, 4))",
                     "solution": "import math\n\nx, y = 2.0, 3.0\nm = x * y\ns = math.sin(m)\nf = s + x\n\nds = 1.0\ndx = 1.0\ndm = ds * math.cos(m)\ndx += dm * y\ndy = dm * x\n\nprint(round(dx, 4), round(dy, 4))",
                     "expected": "3.8805 1.9203",
                     "tests": "import math\nassert abs(dx - (1 + 3 * math.cos(6))) < 1e-12\nassert abs(dy - 2 * math.cos(6)) < 1e-12",
                     "hints": ["$\\bar m = \\bar s\\cos m$.", "`dx += dm * y` accumulates the second path."]},
                    {"id": "pc-2", "type": "code-completion",
                     "instruction": "Write `grad_check(f, df, x)` that returns the relative error $\\frac{|df(x) - \\text{num}|}{\\max(1, |df(x)|, |\\text{num}|)}$ with a central difference.",
                     "initialCode": "import math\n\ndef grad_check(f, df, x, h=1e-6):\n    # TODO\n    pass\n\nprint(grad_check(math.sin, math.cos, 1.0) < 1e-8)",
                     "solution": "import math\n\ndef grad_check(f, df, x, h=1e-6):\n    num = (f(x + h) - f(x - h)) / (2 * h)\n    return abs(df(x) - num) / max(1.0, abs(df(x)), abs(num))\n\nprint(grad_check(math.sin, math.cos, 1.0) < 1e-8)",
                     "expected": "True",
                     "tests": "import math\nassert grad_check(math.exp, math.exp, 2.0) < 1e-8\nassert grad_check(math.sin, lambda x: -math.cos(x), 1.0) > 0.5, 'a wrong derivative must be caught'",
                     "hints": ["Central difference: `(f(x + h) - f(x - h)) / (2 * h)`.", "Divide by the larger magnitude (at least 1)."]},
                ]},
                "concept": {"questions": [
                    {"id": "pcon-1", "question": "Why does PyTorch require `optimizer.zero_grad()` before each backward pass?",
                     "options": ["To free memory", "Because `.grad` accumulates (+=), so old gradients would add to the new ones", "To reset the weights", "To switch to forward mode"], "correctAnswer": 1,
                     "explanation": "Accumulation is needed for fan-out, so gradients are never overwritten automatically."},
                    {"id": "pcon-2", "question": "What does reverse-mode autodiff compute in one backward pass?",
                     "options": ["One column of the Jacobian (a JVP)", "One row of the Jacobian: a vector–Jacobian product, e.g. the full gradient of a scalar loss", "The Hessian", "A finite-difference estimate"], "correctAnswer": 1,
                     "explanation": "Seeded with $\\bar f = 1$, it gives $\\partial f/\\partial$ every input."},
                    {"id": "pcon-3", "question": "Why do deep sigmoid networks suffer from vanishing gradients?",
                     "options": ["Sigmoids aren't differentiable", "The backward pass multiplies one slope ($\\leq 0.25$) per layer, so the product shrinks exponentially with depth", "The loss is too small", "Memory runs out"], "correctAnswer": 1,
                     "explanation": "Depth multiplies gradients."},
                ]},
            }
        },
        # =====================================================================
        "quiz": {"questions": [
            {"id": "q1", "type": "multi-select", "dimension": "Theory",
             "question": "Which statements are true? (Select all.)",
             "options": ["Backprop is reverse-mode automatic differentiation", "Gradients from different paths are added", "Autodiff uses a small step $h$ like finite differences", "Reverse mode must store forward-pass values", "Forward mode is cheapest when there are few inputs"],
             "correctAnswer": [0, 1, 3, 4],
             "explanation": "Autodiff is exact: no step size."},
            {"id": "q2", "type": "numerical", "dimension": "Numerical",
             "question": "For $f = xy + x$ at $(3, 4)$, what is $\\frac{\\partial f}{\\partial y}$?",
             "correctAnswer": "3",
             "explanation": "Only one path: $\\bar m \\cdot x = 3$."},
            {"id": "q3", "type": "true-false", "dimension": "Theory",
             "question": "Reverse mode needs one backward pass per parameter.",
             "options": ["True", "False"], "correctAnswer": 1,
             "explanation": "False: one backward pass gives the gradient w.r.t. every parameter of a scalar loss."},
            {"id": "q4", "type": "numerical", "dimension": "Numerical",
             "question": "For $g = a \\cdot a \\cdot a$ at $a = 2$, what does backprop give for $\\bar a$?",
             "correctAnswer": "12",
             "explanation": "Three paths summing to $3a^2$."},
            {"id": "q5", "type": "mcq", "dimension": "Theory",
             "question": "In the backward pass, what does node $u$ receive from a child $v$?",
             "options": ["$\\bar v + \\frac{\\partial v}{\\partial u}$", "$\\bar v \\cdot \\frac{\\partial v}{\\partial u}$", "$v \\cdot u$", "$\\frac{\\partial u}{\\partial v}$"], "correctAnswer": 1,
             "explanation": "The chain rule multiplies the upstream gradient by the local derivative."},
            {"id": "q6", "type": "numerical", "dimension": "Numerical",
             "question": "For $f = (x + y)\\cdot y$ at $(1, 2)$, what is $\\frac{\\partial f}{\\partial x}$?",
             "correctAnswer": "2",
             "explanation": "$\\bar s = y = 2$, and $+$ passes it to $x$."},
            {"id": "q7", "type": "debugging", "dimension": "Coding",
             "question": "This autodiff `backward` gives $\\bar x = 1$ instead of $5$ for $f = x\\cdot y + x$. What's wrong?",
             "code": "def backward(self):\n    self.grad = 1.0\n    for node in reversed(topo_order(self)):\n        for parent, local in zip(node.parents, node.local_grads):\n            parent.grad = node.grad * local",
             "options": ["`=` overwrites the gradient from the other path; it must be `+=`", "The order should not be reversed", "`self.grad` should start at 0", "`local` should be added, not multiplied"], "correctAnswer": 0,
             "explanation": "Fan-out requires accumulation."},
            {"id": "q8", "type": "interpretation", "dimension": "Practical",
             "question": "Training a 50-layer plain sigmoid network, the first layers' weights hardly change while the last layers learn fine. What's going on, and what helps?",
             "options": ["Vanishing gradients: the backward pass multiplies many small slopes; use ReLU, good initialisation, normalisation or residual connections", "The learning rate is too big", "The data is too small", "Autodiff has a bug"], "correctAnswer": 0,
             "explanation": "Depth multiplies gradients; the fixes keep the product near 1."},
            {"id": "q9", "type": "ordering", "dimension": "Practical",
             "question": "Order the steps of one training step with autodiff.",
             "items": ["Update parameters with their gradients", "Run the forward pass, storing intermediate values", "Run the backward pass from $\\bar L = 1$", "Reset the gradients to zero"],
             "correctAnswer": [3, 1, 2, 0],
             "explanation": "Zero, forward, backward, update."},
            {"id": "q10", "type": "interview", "dimension": "Intuition",
             "question": "An interviewer asks: *\"Explain backpropagation. Why reverse mode, and what are its costs?\"* Write your answer, then tick the points you covered.",
             "correctAnswer": ["The loss is a computation graph; backprop applies the chain rule in reverse from $\\bar L = 1$, multiplying local derivatives and summing over paths",
                               "Reverse mode gives all parameter gradients of one scalar loss in a single backward pass (vector–Jacobian products), unlike finite differences or forward mode",
                               "Costs: storing activations (memory), and gradients that vanish or explode through depth; verify with a gradient check"],
             "explanation": "Mechanism, why reverse, costs."},
        ]},
        # =====================================================================
        "apply": {
            "instruction": "**Build a tiny autodiff engine.** The `Value` class wraps a number and remembers its parents and the local derivatives.\n\n1. `+` and `*` (including with plain numbers on either side) and `backward()`: topological order, then a reverse sweep with `+=`.\n2. `sin()` and `sigmoid()`, then `grad_check(f, xs)`: the largest difference between your autodiff gradients and central differences.\n3. `train_neuron(x, y)`: build $L = (\\sigma(wx + b) - y)^2$ from `Value`s, backprop, update $w$ and $b$, repeat. Remember to reset the gradients each step!",
            "initialCode": APPLY_STARTER,
            "milestones": [
                {"id": "m1", "title": "Add, multiply, backward", "description": "The core of reverse mode, with fan-out.", "tests": M1_TESTS},
                {"id": "m2", "title": "More operations + gradient check", "description": "sin, sigmoid, and a numerical check of your engine.", "tests": M2_TESTS},
                {"id": "m3", "title": "Train a neuron", "description": "Use your engine for gradient descent.", "tests": M3_TESTS},
            ],
            "tests": "\n".join([M1_TESTS, M2_TESTS, M3_TESTS]),
        },
    },
}

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(chapter, f, indent=2, ensure_ascii=False)
    f.write("\n")
print("wrote", os.path.relpath(OUT, ROOT))
