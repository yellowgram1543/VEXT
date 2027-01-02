"""
Generates C3.7 "JAX" and its notebook notebooks/c3-7-jax.ipynb (in our own words).

Run from the repo root (needs jax, optax, torch and numpy; loads Fashion-MNIST once):
    python3 scripts/content/pytorch-practice/c3_7_jax.py
Check with scripts/content/verify_chapter.py (this doesn't need jax).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from chapter_kit import *  # noqa: E402,F403
from notebook_kit import Notebook, output_apply, output_question  # noqa: E402

MODULE, SLUG = "pytorch-practice", "07-jax"

nb = Notebook("c3-7-jax", "C3.7 JAX", r"""
This notebook belongs to the VEXT chapter *JAX*. It has three parts:

1. **Lesson cells:** the programs from the page. Guess first, then run.
2. **Practice:** two problems with tests.
3. **Apply:** three milestones. At the end, you've trained a network without a single object, only with functions.

JAX and Optax are already installed in Colab. We use real photos from an online shop (Fashion-MNIST by Zalando Research, MIT licence).

Run the first cell below before anything else. Your changes are only kept if you choose *File → Save a copy in Drive*.
""", """import gzip
import math
import tempfile
import time
import urllib.request
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

NAMES = ['T-shirt', 'trousers', 'pullover', 'dress', 'coat', 'sandal', 'shirt', 'sneaker', 'bag', 'boot']
SOURCE = 'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/'


def fashion(n_train=6000, n_val=2000):
    # real product photos of an online shop, 28 x 28 pixels, grey. Returns training, validation and test data
    def read(name, skip):
        path = Path(tempfile.gettempdir()) / name
        if not path.exists():
            urllib.request.urlretrieve(SOURCE + name, path)
        return np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, offset=skip)
    X, y = read('train-images-idx3-ubyte.gz', 16).reshape(-1, 784), read('train-labels-idx1-ubyte.gz', 8).astype(np.int32)
    Xte, yte = read('t10k-images-idx3-ubyte.gz', 16).reshape(-1, 784), read('t10k-labels-idx1-ubyte.gz', 8).astype(np.int32)
    X = X[:n_train + n_val].astype(np.float32)
    mean, std = X[:n_train].mean(), X[:n_train].std()
    pair = lambda a, b: (jnp.asarray((a - mean) / std, jnp.float32), jnp.asarray(b))
    return pair(X[:n_train], y[:n_train]), pair(X[n_train:], y[n_train:n_train + n_val]), pair(Xte.astype(np.float32), yte)


def sketch(x):
    # draws a photo with letters
    x = np.asarray(x).reshape(14, 2, 14, 2).mean((1, 3))
    x = (x - x.min()) / (x.max() - x.min())
    return '\\\\n'.join(''.join(' .:+#'[min(4, int(v * 5))] for v in row) for row in x).rstrip()


train, val, test = fashion()
print('JAX', jax.__version__, '|', len(train[0]), 'photos for training')""".replace("\\\\n", "\\n"))

nb.text("## Part 1: The lesson")
C_ARRAY = nb.code("u-nb-array", "Like NumPy, but nothing is ever changed", """x = jnp.arange(6.0).reshape(2, 3)
print((x @ x.T).tolist(), '|', x.mean(axis=0).tolist())
try:
    x[0, 0] = 99
except TypeError as e:
    print('error:', str(e)[:54], '...')
y = x.at[0, 0].set(99)                      # a NEW array
print('old:', x[0].tolist(), '| new:', y[0].tolist())
print('add up in places:', jnp.zeros(3).at[jnp.array([0, 2, 2])].add(1).tolist())""", "JAX has nearly the same commands as NumPy. But what happens with `x[0, 0] = 99`?")
C_GRAD = nb.code("u-nb-grad", "A function that makes functions", """f = lambda w: (w - 3) ** 2
slope = jax.grad(f)                         # not a number, but a new FUNCTION
print('slope at 5:', slope(5.0), '| at 3:', slope(3.0))
print('slope of the slope:', jax.grad(jax.grad(f))(5.0))

def loss(params, x, t):
    return ((params['w'] * x + params['b'] - t) ** 2).mean()
params = {'w': jnp.array(1.0), 'b': jnp.array(0.0)}
x, t = jnp.array([1.0, 2.0]), jnp.array([3.0, 5.0])
value, slopes = jax.value_and_grad(loss)(params, x, t)      # with respect to the FIRST argument
print('loss:', value, '| slopes:', {k: float(v) for k, v in slopes.items()})""", "`jax.grad(f)` returns a function. And what comes out if the first argument is a dictionary with two weights?")
C_JIT = nb.code("u-nb-jit", "Translated once, used often", """visits = []
@jax.jit
def f(x):
    visits.append(x.shape)                  # ordinary Python: only runs while it's being TRANSLATED
    return jnp.sin(x).sum() * 2

for _ in range(5): f(jnp.ones(3))
print('called 5 times, Python ran', len(visits), 'time(s)')
f(jnp.ones(4))
print('with a new shape:', len(visits), 'time(s)')
f(jnp.ones(3))
print('the old shape again:', len(visits), 'time(s)')

@jax.jit
def g(x):
    print('   x is', type(x).__name__.replace('DynamicJaxprTracer', 'JitTracer'), 'with the shape', x.shape)
    return x + 1
print('result:', g(jnp.ones(2)).tolist())""", "Inside the function, something is written into a list. After five calls, how many entries does the list have?")
C_TRAP = nb.code("u-nb-trap", "What the translator can't see", """factor = 2.0
@jax.jit
def f(x): return x * factor                 # takes a look at a value from OUTSIDE
print('factor 2:', f(1.0))
factor = 10.0
print('factor 10:', f(1.0), '(!)')

@jax.jit
def relu(x):
    if x > 0: return x                      # a question to Python about a value
    return 0.0
try:
    relu(1.0)
except jax.errors.TracerBoolConversionError as e:
    print('error:', type(e).__name__)
good = jax.jit(lambda x: jnp.where(x > 0, x, 0.0))          # calculate both, and choose
print('with jnp.where:', good(-1.0), good(2.0))""", "`factor` is changed after the first call. What does the translated function return the second time?")
C_KEYS = nb.code("u-nb-keys", "Dice without a memory", """key = jax.random.key(0)
a, b = jax.random.normal(key, (3,)), jax.random.normal(key, (3,))
print('the same key twice:', 'the same numbers' if (a == b).all() else 'different numbers')
key, sub = jax.random.split(key)            # makes two new keys out of one. One to use, one to keep
c = jax.random.normal(sub, (3,))
key, sub = jax.random.split(key)
d = jax.random.normal(sub, (3,))
print('a fresh key each time:', 'the same numbers' if (c == d).all() else 'different numbers')
many = jax.random.split(key, 4)             # four independent ones
print('four dice at once:', len({float(jax.random.uniform(k)) for k in many}), 'different numbers')""", "In PyTorch, two calls of `randn` give different numbers. And here, with the same key?")
C_VMAP = nb.code("u-nb-vmap", "Write it for one, and apply it to many", """def similarity(a, b):                        # for TWO vectors. No batch anywhere
    return a @ b / jnp.sqrt((a @ a) * (b @ b))

photos, others = train[0][:5], train[0][5:9]
pairs = jax.vmap(similarity)(photos[:4], others)            # first with first, second with second, ...
table = jax.vmap(jax.vmap(similarity, (None, 0)), (0, None))(photos, others)       # each with each
print('pairs:', pairs.shape, '| table:', table.shape)
print('the same as with a loop:', bool(jnp.allclose(table[2, 3], similarity(photos[2], others[3]))))

loss = lambda w, x, t: (w @ x - t) ** 2     # the loss of ONE example
w, X, t = jnp.ones(3), jnp.arange(12.0).reshape(4, 3), jnp.zeros(4)
each = jax.vmap(jax.grad(loss), (None, 0, 0))(w, X, t)
print('one slope for each example:', each.shape)""", "`similarity` only knows two vectors. How do you get a table of 5 · 4 comparisons out of it, without a loop?")
C_TREE = nb.code("u-nb-tree", "Weights are only a nested collection", """params = {'first': {'W': jnp.ones((3, 2)), 'b': jnp.zeros(2)}, 'layers': [jnp.ones(4), jnp.ones(1)]}
print('shapes:', jax.tree.map(lambda p: p.shape, params))
print('numbers altogether:', sum(p.size for p in jax.tree.leaves(params)))
slopes = jax.tree.map(lambda p: jnp.full_like(p, 0.5), params)
new = jax.tree.map(lambda p, g: p - 0.1 * g, params, slopes)        # one step of gradient descent, for ANY network
print('new bias:', [round(float(v), 3) for v in new['first']['b']], '| old one:', params['first']['b'].tolist())""", "The weights are in a dictionary with lists inside. How do you write a step that works for every nesting?")
C_NET = nb.code("u-nb-net", "A whole network, only with functions", """def init(key, sizes):
    params = []
    for a, b in zip(sizes, sizes[1:]):
        key, sub = jax.random.split(key)
        params.append({'W': jax.random.normal(sub, (a, b)) * math.sqrt(2 / a), 'b': jnp.zeros(b)})
    return params

def forward(params, x):
    for p in params[:-1]: x = jax.nn.relu(x @ p['W'] + p['b'])
    return x @ params[-1]['W'] + params[-1]['b']

def loss(params, x, t):
    return optax.softmax_cross_entropy_with_integer_labels(forward(params, x), t).mean()

@jax.jit
def step(params, x, t):
    value, slopes = jax.value_and_grad(loss)(params, x, t)
    return jax.tree.map(lambda p, g: p - 0.1 * g, params, slopes), value

params, key = init(jax.random.key(0), [784, 128, 10]), jax.random.key(1)
X, y = train
for epoch in range(6):
    key, sub = jax.random.split(key)
    for j in np.asarray(jax.random.permutation(sub, len(X)))[:5952].reshape(-1, 64):
        params, value = step(params, X[j], y[j])            # the new weights come OUT. Nothing is changed
right = (forward(params, val[0]).argmax(1) == val[1]).mean()
print(f'{right:.0%} right on validation photos')
print('what is the network?', type(params).__name__, 'with', len(params), 'dictionaries')""", "No class, no `self`, no `zero_grad`. Where are the weights, and how does the next step get the new ones?")
C_OPTAX = nb.code("u-nb-optax", "An optimizer without a memory of its own", """params = {'w': jnp.array([1.0, 2.0])}
optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(learning_rate=0.1))       # put together from parts
state = optimizer.init(params)              # the averages lie OUTSIDE, in our hands
slopes = {'w': jnp.array([30.0, 40.0])}
updates, state = optimizer.update(slopes, state, params)    # the old state goes in, and a new one comes out
params = optax.apply_updates(params, updates)
print('new weights:', [round(float(v), 3) for v in params['w']])
look = optax.tree_utils.tree_get            # finds something in the state by its name, however deeply it's nested
print('steps so far:', int(look(state, 'count')), '| average of the slopes:', [round(float(v), 3) for v in look(state, 'mu')['w']])""", "Where does Adam keep its averages, if a function isn't allowed to remember anything?")
C_SCAN = nb.code("u-nb-scan", "A loop inside the translation", """def one(w, x):                               # (state, next input) -> (new state, what's to be noted)
    w = w - 0.1 * 2 * (w - x)
    return w, w
end, path = jax.lax.scan(one, 0.0, jnp.array([1.0, 1.0, 1.0, 5.0]))
print('end:', round(float(end), 4), '| path:', [round(float(v), 4) for v in path])

@jax.jit
def many(w):                                # 10,000 steps, a single order to the computer
    return jax.lax.scan(lambda w, _: (w - 0.001 * 2 * (w - 3.0), None), w, None, length=10_000)[0]
print('after 10,000 steps:', round(float(many(0.0)), 4))""", "`scan` carries a state along, as in a loop. Where does the state arrive after the inputs 1, 1, 1, 5?")
C_SAME = nb.code("u-nb-same", "JAX and PyTorch: the same slopes", """import torch
rng = np.random.default_rng(0)
W, b = rng.normal(size=(784, 10)).astype(np.float32) * 0.03, np.zeros(10, np.float32)
x, t = np.asarray(train[0][:32]), np.asarray(train[1][:32])

def loss(params, x, t):
    return optax.softmax_cross_entropy_with_integer_labels(x @ params[0] + params[1], t).mean()
value, (gW, gb) = jax.value_and_grad(loss)((jnp.asarray(W), jnp.asarray(b)), x, t)

Wt, bt = torch.tensor(W, requires_grad=True), torch.tensor(b, requires_grad=True)
other = torch.nn.functional.cross_entropy(torch.tensor(x) @ Wt + bt, torch.tensor(t).long())
other.backward()
print('the same loss  :', abs(float(value) - other.item()) < 1e-5)
print('the same slopes:', np.allclose(gW, Wt.grad.numpy(), atol=1e-5) and np.allclose(gb, bt.grad.numpy(), atol=1e-5))""", "The same weights, the same photos, two libraries. Do the same slopes come out?")
C_WORK = nb.code("r-nb-work", "The way you'd do it at work: a whole epoch as one order", """def init(key, sizes):
    keys = jax.random.split(key, len(sizes) - 1)
    return [{'W': jax.random.normal(k, (a, b)) * math.sqrt(2 / a), 'b': jnp.zeros(b)} for k, a, b in zip(keys, sizes, sizes[1:])]

def forward(params, x, key=None, drop=0.2):                 # with a key: training. Without one: examination
    for i, p in enumerate(params[:-1]):
        x = jax.nn.relu(x @ p['W'] + p['b'])
        if key is not None:
            x = x * jax.random.bernoulli(jax.random.fold_in(key, i), 1 - drop, x.shape) / (1 - drop)
    return x @ params[-1]['W'] + params[-1]['b']

def loss(params, x, t, key):
    return optax.softmax_cross_entropy_with_integer_labels(forward(params, x, key), t).mean()

epochs, steps = 10, len(train[0]) // 64
plan = optax.warmup_cosine_decay_schedule(0.0, 0.003, warmup_steps=steps, decay_steps=epochs * steps)
only_matrices = lambda params: jax.tree.map(lambda p: p.ndim == 2, params)
optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(plan, weight_decay=0.01, mask=only_matrices))

@jax.jit
def epoch(state, key):
    order, dice = jax.random.split(key)
    batches = jax.random.permutation(order, len(train[0]))[:steps * 64].reshape(steps, 64)
    def step(state, inputs):
        (params, opt), (j, k) = state, inputs
        value, slopes = jax.value_and_grad(loss)(params, train[0][j], train[1][j], k)
        updates, opt = optimizer.update(slopes, opt, params)
        return (optax.apply_updates(params, updates), opt), value
    state, losses = jax.lax.scan(step, state, (batches, jax.random.split(dice, steps)))
    return state, losses.mean()

params = init(jax.random.key(0), [784, 256, 128, 10])
state = (params, optimizer.init(params))
for i in range(epochs):
    state, value = epoch(state, jax.random.fold_in(jax.random.key(1), i))
    if i in (0, 4, 9): print(f'epoch {i + 1}: loss {value:.1f}, {(forward(state[0], val[0]).argmax(1) == val[1]).mean():.0%} right')
np.savez(Path(tempfile.gettempdir()) / 'net.npz', **{jax.tree_util.keystr(k): v for k, v in jax.tree_util.tree_leaves_with_path(state[0])})
print('saved:', sorted(np.load(Path(tempfile.gettempdir()) / 'net.npz').files)[:2], '...')""", "Mixing, dropout, a timetable, AdamW, 93 steps: all in one translated function. What goes in, and what comes out?")
C_FOOL = nb.code("r-nb-fool", "Slopes with respect to the photo", """key, params = jax.random.key(1), [{'W': jax.random.normal(jax.random.key(i), (a, b)) * math.sqrt(2 / a), 'b': jnp.zeros(b)} for i, (a, b) in enumerate(((784, 128), (128, 10)))]
forward = lambda p, x: jax.nn.relu(x @ p[0]['W'] + p[0]['b']) @ p[1]['W'] + p[1]['b']
loss = lambda p, x, t: optax.softmax_cross_entropy_with_integer_labels(forward(p, x), t).mean()
step = jax.jit(lambda p, x, t: jax.tree.map(lambda a, g: a - 0.1 * g, p, jax.grad(loss)(p, x, t)))
for i in range(800):
    j = jax.random.randint(jax.random.fold_in(key, i), (64,), 0, 6000)
    params = step(params, train[0][j], train[1][j])

right = forward(params, val[0]).argmax(1) == val[1]
X, t = val[0][right][:500], val[1][right][:500]             # only photos that the network reads correctly
by_photo = jax.grad(loss, argnums=1)(params, X, t)          # which pixels would have to change so that the loss RISES?
for size in (0.02, 0.1, 0.3):
    fooled = X + size * jnp.sign(by_photo)                  # change each pixel by only this much
    noise = X + size * jnp.sign(jax.random.normal(key, X.shape))
    hit = lambda P: (forward(params, P).argmax(1) == t).mean()
    print(f'each pixel changed by {size}: aimed {hit(fooled):.0%} right | at random {hit(noise):.0%} right')""", "Each pixel may only be changed by a tiny amount. What does more harm: random changes, or changes along the slope?")

# ---------------------------------------------------------------------------
# Practice and Apply in the notebook
# ---------------------------------------------------------------------------
nb.text("## Part 2: Practice\n\nWrite your solution, run the cell, and then run the check cell under it. When the tests pass, it prints an output. Paste it on the page, in the *Practice* stage.")
P1 = nb.problem("Practice 1: Adam, for any nesting", """
Write Adam with two pure functions, without Optax. `params`, `slopes` and the averages are nested collections of any shape. Use `jax.tree.map`.

- `adam_init(params)`: returns a dictionary: `m` and `v` (zeros, in the same nesting as `params`), and `t` = 0.
- `adam_update(params, slopes, state, rate, b1=0.9, b2=0.999, eps=1e-8)`: returns `(new params, new state)`. As in C2.3, with the correction for the start. Nothing that comes in may be changed.
""", """def adam_init(params):
    # TODO
    pass


def adam_update(params, slopes, state, rate, b1=0.9, b2=0.999, eps=1e-8):
    # TODO
    pass""", """def adam_init(params):
    zeros = jax.tree.map(jnp.zeros_like, params)
    return {"m": zeros, "v": zeros, "t": 0}


def adam_update(params, slopes, state, rate, b1=0.9, b2=0.999, eps=1e-8):
    t = state["t"] + 1
    m = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, state["m"], slopes)
    v = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g ** 2, state["v"], slopes)
    new = jax.tree.map(lambda p, m, v: p - rate * (m / (1 - b1 ** t)) / (jnp.sqrt(v / (1 - b2 ** t)) + eps), params, m, v)
    return new, {"m": m, "v": v, "t": t}""", '''def check():
    params = {"a": jnp.array([1.0, -2.0]), "deep": [{"b": jnp.ones((2, 3))}, jnp.array(5.0)]}
    s = adam_init(params)
    assert s is not None, "adam_init returns nothing yet"
    assert jax.tree.structure(s["m"]) == jax.tree.structure(params) and s["t"] == 0, "m has the same nesting as params, and t starts at 0"
    slopes = jax.tree.map(lambda p: p * 0 + 3.0, params)
    out = adam_update(params, slopes, s, 0.1)
    assert out is not None, "adam_update returns nothing yet"
    new, s2 = out
    assert jnp.allclose(new["a"], jnp.array([0.9, -2.1]), atol=1e-4), "in the first step, each weight moves by exactly the rate. Is the correction for the start right?"
    assert s["t"] == 0 and params["a"][0] == 1.0, "the old state has been changed"
    ours, theirs = (params, adam_init(params)), (params, optax.adam(0.05).init(params))
    step = jax.jit(adam_update)
    for i in range(5):
        slopes = jax.tree.map(lambda p: jnp.sin(p + i), params)
        ours = step(ours[0], slopes, ours[1], 0.05)
        u, st = optax.adam(0.05).update(slopes, theirs[1])
        theirs = (optax.apply_updates(theirs[0], u), st)
    assert all(jnp.allclose(a, b, atol=1e-5) for a, b in zip(jax.tree.leaves(ours[0]), jax.tree.leaves(theirs[0]))), "after 5 steps, the result differs from Optax"
    # And now for real: where's the lowest point of a narrow, curved valley?
    valley = lambda p: (1 - p["x"]) ** 2 + 100 * (p["y"] - p["x"] ** 2) ** 2
    p, s = {"x": jnp.array(-1.0), "y": jnp.array(1.0)}, None
    s = adam_init(p)
    go = jax.jit(lambda p, s: adam_update(p, jax.grad(valley)(p), s, 0.02))
    lines = []
    for i in range(1, 3001):
        p, s = go(p, s)
        if i in (10, 300, 3000):
            lines.append(f"after {i} steps: x = {float(p['x']):.1f}, y = {float(p['y']):.1f}")
    return "\\n".join(lines)''')
P2 = nb.problem("Practice 2: Code that thinks in PyTorch", """
This is how somebody writes JAX who still thinks in PyTorch. `noisy_training(key, w, X, t, steps)` is to train the weight vector `w`:

- loss: the mean of `(x @ w - t) ** 2`, where in each step, **new** noise (normal numbers times 0.1) is added to `X`. Rate 0.1.
- slopes whose size is above 1.0 are shortened to 1.0.
- returns `(w, losses)`: `losses` is an array with the loss of each step, before the step.

Repair it so that it works **translated with `jax.jit`** (`steps` is a fixed number there) and gives the right result. The functions may be completely rewritten.
""", """def noisy_training(key, w, X, t, steps):
    losses = []
    for _ in range(steps):
        noise = 0.1 * jax.random.normal(key, X.shape)
        X += noise
        value, g = jax.value_and_grad(lambda w: ((X @ w - t) ** 2).mean())(w)
        size = jnp.sqrt((g ** 2).sum())
        if size > 1.0:
            g = g / size
        w -= 0.1 * g
        losses.append(float(value))
    return w, jnp.array(losses)""", """def noisy_training(key, w, X, t, steps):
    def loss(w, noisy):
        return ((noisy @ w - t) ** 2).mean()

    def step(w, k):
        value, g = jax.value_and_grad(loss)(w, X + 0.1 * jax.random.normal(k, X.shape))
        size = jnp.sqrt((g ** 2).sum())
        g = jnp.where(size > 1.0, g / size, g)
        return w - 0.1 * g, value

    return jax.lax.scan(step, w, jax.random.split(key, steps))""", '''def check():
    X = jax.random.normal(jax.random.key(5), (200, 3))
    true = jnp.array([1.0, -2.0, 0.5])
    t, w = X @ true, jnp.zeros(3)
    fast = jax.jit(noisy_training, static_argnums=4)
    try:
        out = fast(jax.random.key(0), w, X, t, 200)
    except jax.errors.TracerBoolConversionError:
        raise AssertionError("an `if` asks for a value that the translator doesn't know yet. Calculate both, and choose with jnp.where")
    except (jax.errors.ConcretizationTypeError, jax.errors.TracerArrayConversionError):
        raise AssertionError("float(...) asks for a value that the translator doesn't know yet. Leave it as an array")
    assert out is not None, "nothing is returned yet"
    w2, losses = out
    assert losses.shape == (200,), "one loss per step"
    _, still = fast(jax.random.key(0), true, X, t, 2)
    last = fast(jax.random.key(3), true, X, t, 60)[1]
    assert last[-10:].mean() < 2 * last[:10].mean(), "the loss grows. Is noise being added to data that are already noisy?"
    a = fast(jax.random.key(1), true, X * 0, t * 0, 2)[1]
    assert a[0] != a[1] and abs(a[0] / a[1] - 1) > 1e-3, "the same noise in every step: the key is used several times"
    g = jax.grad(lambda w: ((X @ w - t) ** 2).mean())(w)
    one = fast(jax.random.key(0), w, X, t, 1)[0]
    assert abs(jnp.sqrt((one ** 2).sum()) - 0.1) < 1e-3, "the first slope is larger than 1, so the first step has to have the length 0.1"
    assert jnp.abs(w2 - true).max() < 0.1, f"the weights should be near {true.tolist()}"
    # And now for real
    runs = jax.vmap(lambda k: noisy_training(k, w, X, t, 200)[0])(jax.random.split(jax.random.key(9), 50))
    return f"50 trainings at once, shape of the result: {runs.shape}\\nmean weights: " + ", ".join(f"{float(v):.1f}" for v in runs.mean(0)) + f"\\nsmall spread between the runs: {bool(runs.std(0).max() < 0.05)}"''')

nb.text("## Part 3: Apply\n\nA network, only with functions. Paste the three outputs on the page, in the *Apply* stage.")
A1 = nb.problem("Milestone 1: The network as a function", """
- `init(key, sizes)`: a list with one dictionary per layer, `{"W": ..., "b": ...}`. `W` has the shape (in, out), normal numbers with the variance `2 / in`, and a key of its own for each layer. `b` is zero.
- `forward(params, x)`: ReLU after each layer except the last. It has to work for **one** photo (784,) and for a batch (n, 784).
- `loss(params, x, t)`: for **one** photo and one label: the cross-entropy, calculated with `jax.nn.log_softmax`. A single number.
""", """def init(key, sizes):
    # TODO
    pass


def forward(params, x):
    # TODO
    pass


def loss(params, x, t):
    # TODO
    pass""", """def init(key, sizes):
    keys = jax.random.split(key, len(sizes) - 1)
    return [{"W": jax.random.normal(k, (a, b)) * math.sqrt(2 / a), "b": jnp.zeros(b)} for k, a, b in zip(keys, sizes, sizes[1:])]


def forward(params, x):
    for p in params[:-1]:
        x = jax.nn.relu(x @ p["W"] + p["b"])
    return x @ params[-1]["W"] + params[-1]["b"]


def loss(params, x, t):
    return -jax.nn.log_softmax(forward(params, x))[t]""", '''def check():
    p = init(jax.random.key(0), [300, 300, 300, 10])
    assert p is not None, "init returns nothing yet"
    assert len(p) == 3 and p[0]["W"].shape == (300, 300) and p[2]["b"].shape == (10,), "one dictionary per layer, W has the shape (in, out)"
    assert not (p[0]["W"] == p[1]["W"]).all(), "two layers have the same weights: each one needs a key of its own"
    assert abs(float(p[0]["W"].std()) / math.sqrt(2 / 300) - 1) < 0.02 and not p[0]["b"].any(), "variance 2 / in, and b = 0"
    x = jax.random.normal(jax.random.key(1), (7, 300))
    f = forward(p, x)
    assert f is not None, "forward returns nothing yet"
    want = jnp.maximum(0, jnp.maximum(0, x @ p[0]["W"]) @ p[1]["W"]) @ p[2]["W"]
    assert f.shape == (7, 10) and jnp.allclose(f, want, atol=1e-4), "ReLU after each layer except the last"
    assert jnp.allclose(forward(p, x[2]), f[2], atol=1e-4), "it also has to work for a single photo"
    l = loss(p, x[0], 3)
    assert l is not None, "loss returns nothing yet"
    assert l.shape == () and abs(float(l - (jax.nn.logsumexp(f[0]) - f[0, 3]))) < 1e-4, "minus the logarithm of the probability of the right class"
    assert jnp.isfinite(loss(p, x[0] * 1000, 3)), "with large scores, inf or nan comes out. Use log_softmax"
    # And now for real
    p = init(jax.random.key(0), [784, 128, 64, 10])
    mean = jax.vmap(loss, (None, 0, 0))(p, train[0][:1000], train[1][:1000]).mean()
    return f"layers: {' -> '.join(str(s['W'].shape) for s in p)}\\nnumbers to learn: {sum(a.size for a in jax.tree.leaves(p))}\\nfirst loss near ln 10 = 2.3: {bool(abs(mean - 2.3) < 1.2)}\\nshape of the slope of the second W: {jax.grad(loss)(p, train[0][0], 9)[1]['W'].shape}"''')
A2 = nb.problem("Milestone 2: One slope for each photo", """
In PyTorch, `backward()` only gives you the *sum* over the batch. Here, you get them one by one. (This is needed for data protection, and for finding strange examples.)

- `each_slope(params, X, t)`: the slopes of `loss` for each photo separately: the same nesting as `params`, and each array has a new first dimension for the photos.
- `sizes(slopes)`: for each photo, the size of its whole slope (the root of the sum of all squares over *all* the arrays). Shape (n,).
- `protected_mean(slopes, limit)`: shortens each photo's slope to at most `limit`, and returns the mean over the photos (the nesting of `params` again). So no single photo can have too much influence.
""", """def each_slope(params, X, t):
    # TODO
    pass


def sizes(slopes):
    # TODO
    pass


def protected_mean(slopes, limit):
    # TODO
    pass""", """def each_slope(params, X, t):
    return jax.vmap(jax.grad(loss), (None, 0, 0))(params, X, t)


def sizes(slopes):
    return jnp.sqrt(sum((g.reshape(len(g), -1) ** 2).sum(1) for g in jax.tree.leaves(slopes)))


def protected_mean(slopes, limit):
    factor = jnp.minimum(1.0, limit / jnp.maximum(sizes(slopes), 1e-12))
    return jax.tree.map(lambda g: (g.reshape(len(g), -1) * factor[:, None]).mean(0).reshape(g.shape[1:]), slopes)""", '''def check():
    p = init(jax.random.key(0), [784, 16, 10])
    X, t = train[0][:12], train[1][:12]
    g = each_slope(p, X, t)
    assert g is not None, "each_slope returns nothing yet"
    assert g[0]["W"].shape == (12, 784, 16) and g[1]["b"].shape == (12, 10), "each array gets a new first dimension for the photos"
    assert jnp.allclose(g[0]["W"][5], jax.grad(loss)(p, X[5], t[5])[0]["W"], atol=1e-5)
    s = sizes(g)
    assert s is not None, "sizes returns nothing yet"
    one = math.sqrt(sum(float((a[3] ** 2).sum()) for a in jax.tree.leaves(g)))
    assert s.shape == (12,) and abs(float(s[3]) - one) < 1e-3, "one size per photo, over ALL the arrays together"
    m = protected_mean(g, 1e9)
    assert m is not None, "protected_mean returns nothing yet"
    assert jnp.allclose(m[0]["W"], g[0]["W"].mean(0), atol=1e-5), "with a very large limit: the ordinary mean"
    limit = float(jnp.sort(s)[5])
    want = sum(g[0]["W"][i] * min(1.0, limit / float(s[i])) for i in range(12)) / 12
    assert jnp.allclose(protected_mean(g, limit)[0]["W"], want, atol=1e-5), "shorten each photo separately, and only those that are too large"
    assert jnp.isfinite(protected_mean(jax.tree.map(lambda a: a * 0, g), 1.0)[0]["W"]).all(), "a slope of size 0 gives nan"
    # And now for real: which labels are wrong? Somebody has made 10 mistakes among 400 photos
    X, t = train[0][:2400], train[1][:2400]
    p = init(jax.random.key(1), [784, 64, 10])
    step = jax.jit(lambda p, x, y: jax.tree.map(lambda a, b: a - 0.1 * b, p, jax.grad(lambda p: jax.vmap(loss, (None, 0, 0))(p, x, y).mean())(p)))
    for i in range(400):
        j = jax.random.randint(jax.random.fold_in(jax.random.key(2), i), (64,), 0, 2000)
        p = step(p, X[j], t[j])
    X, t = X[2000:], t[2000:]
    bad = np.arange(0, 400, 40)
    wrong = t.at[bad].set((t[bad] + 5) % 10)
    s = sizes(each_slope(p, X, wrong))
    found = len(set(np.asarray(jnp.argsort(-s)[:40]).tolist()) & set(bad.tolist()))
    assert found >= 8, f"only {found} of 10 found"
    return f"400 photos, 400 slopes, 10 wrong labels\\namong the 40 photos that pull the hardest: at least 8 of the 10 mistakes\\nthe strongest pulls more than 10 times as hard as the middle one: {bool(s.max() > 10 * jnp.median(s))}"''')
A3 = nb.problem("Milestone 3: Train, and beat the simple model", """
`train_net(key, sizes, data, epochs, batch, rate)` returns `(params, losses)`.

- Start with `init`. Use AdamW from Optax (or your own Adam), with a timetable if you like.
- **Each epoch is one translated function** (`jax.jit`), and the steps inside it run with `jax.lax.scan`. In each epoch, a new random order. Examples that don't fill a whole batch may be left out.
- `losses`: an array with the mean loss of each epoch.
- The same key has to give exactly the same result.

And `my_settings()`: a dictionary with `sizes`, `epochs`, `batch` and `rate`. You have 20,000 photos. The simple model without a hidden layer gets about 84% on the test photos. Yours has to get **at least 86%**, with at most 1,000,000 weights.
""", """more_train, more_val, _ = fashion(20000, 5000)


def train_net(key, sizes, data, epochs, batch, rate):
    # TODO
    pass


def my_settings():
    # TODO: your own idea
    return {"sizes": [784, 10], "epochs": 1, "batch": 64, "rate": 0.001}""", """more_train, more_val, _ = fashion(20000, 5000)


def train_net(key, sizes, data, epochs, batch, rate):
    X, y = data
    steps = len(X) // batch
    key, start = jax.random.split(key)
    params = init(start, sizes)
    plan = optax.warmup_cosine_decay_schedule(0.0, rate, max(1, epochs * steps // 10), epochs * steps)
    optimizer = optax.adamw(plan, weight_decay=0.05)
    mean_loss = lambda p, x, t: jax.vmap(loss, (None, 0, 0))(p, x, t).mean()

    def step(state, j):
        params, opt = state
        value, slopes = jax.value_and_grad(mean_loss)(params, X[j], y[j])
        updates, opt = optimizer.update(slopes, opt, params)
        return (optax.apply_updates(params, updates), opt), value

    @jax.jit
    def epoch(state, key):
        order = jax.random.permutation(key, len(X))[:steps * batch].reshape(steps, batch)
        state, values = jax.lax.scan(step, state, order)
        return state, values.mean()

    state, losses = (params, optimizer.init(params)), []
    for k in jax.random.split(key, epochs):
        state, value = epoch(state, k)
        losses.append(value)
    return state[0], jnp.array(losses)


def my_settings():
    return {"sizes": [784, 512, 128, 10], "epochs": 8, "batch": 64, "rate": 0.001}""", '''def check():
    few = (train[0][:330], train[1][:330])
    out = train_net(jax.random.key(0), [784, 32, 10], few, 6, 32, 0.005)
    assert out is not None, "train_net returns nothing yet"
    p, losses = out
    assert losses.shape == (6,) and losses[-1] < 0.7 * losses[0], "one mean loss per epoch, and it should fall clearly"
    again = train_net(jax.random.key(0), [784, 32, 10], few, 6, 32, 0.005)[0]
    assert all((a == b).all() for a, b in zip(jax.tree.leaves(p), jax.tree.leaves(again))), "the same key has to give exactly the same weights"
    other = train_net(jax.random.key(1), [784, 32, 10], few, 6, 32, 0.005)[0]
    assert not (p[0]["W"] == other[0]["W"]).all(), "another key should give other weights"
    right = lambda p, d: float((forward(p, d[0]).argmax(1) == d[1]).mean())
    c = my_settings()
    assert sum(a * b + b for a, b in zip(c["sizes"], c["sizes"][1:])) <= 1_000_000, "too many weights"
    p, losses = train_net(jax.random.key(0), c["sizes"], more_train, c["epochs"], c["batch"], c["rate"])
    v = right(p, more_val)
    assert v >= 0.86, f"{v:.1%} on the validation photos: not enough yet. Try another width, more epochs, or another rate"
    e = right(p, test)
    assert e >= 0.86, f"{e:.1%} on the test photos: not quite 86% yet"
    line = train_net(jax.random.key(0), [784, 10], more_train, 10, 64, 0.001)[0]
    return f"simple model: {right(line, test):.0%}\\nyour network, only with functions: {e:.0%} right on 10,000 photos\\nobjects with a memory: 0"''')
nb.text("## Finished?\n\nPaste the three outputs on the page. If you like, go on: train ten networks with different keys *at the same time*, with `jax.vmap` over the key. Then average their answers. How much better do ten together get?")
nb.save()

# Measured once (1 January 2027) on a computer with two processor cores and without a graphics card, JAX 0.12.2
TIMES = [["Without a translation", "1.43 s", "0.61 s"], ["`jax.jit` around one step", "0.18 s", "0.070 s"], ["`jax.jit` around the whole epoch, with `lax.scan`", "0.16 s", "0.024 s"]]
assert near(0.6102 / 0.07, 8.7, 0.05) and near(0.6102 / 0.0238, 25.6, 0.1) and near(0.2 * 0.8 + 0.2, 0.36, 1e-9) and near(0.488 * 0.8 + 1.0, 1.3904, 1e-9)
assert 784 * 128 + 128 + 128 * 64 + 64 + 650 == 109386 and ((1 + 0 - 3) ** 2 + (2 - 5) ** 2) / 2 == 6.5

TRACE = """w = 1.0
b = 0.0
e1 = w * 1.0 + b - 3.0
e2 = w * 2.0 + b - 5.0
loss = (e1 * e1 + e2 * e2) / 2
slope_w = (2 * e1 * 1.0 + 2 * e2 * 2.0) / 2
slope_b = (2 * e1 + 2 * e2) / 2
new_w = w - 0.1 * slope_w
new_b = b - 0.1 * slope_b"""

CODE_MINI = """import numpy as np
# The ideas of JAX in 25 lines of NumPy. Runs here in the browser

def grad(f, h=1e-6):                          # takes a function, and returns a function
    return lambda x, *rest: (f(x + h, *rest) - f(x - h, *rest)) / (2 * h)

def vmap(f):                                  # written for one, applied to many
    return lambda X, *rest: np.array([f(x, *rest) for x in X])

def jit(f):                                   # looks at the function ONCE per shape, and remembers what it saw
    seen = {}
    def fast(x):
        shape = np.shape(x)
        if shape not in seen:
            print('   translating for the shape', shape)
            seen[shape] = f
        return seen[shape](x)
    return fast

def tree_map(f, *trees):                      # the same for every nesting
    first = trees[0]
    if isinstance(first, dict): return {k: tree_map(f, *(t[k] for t in trees)) for k in first}
    if isinstance(first, list): return [tree_map(f, *parts) for parts in zip(*trees)]
    return f(*trees)

square = lambda x: x ** 2
print('slope at 3          :', round(grad(square)(3.0), 4))
print('for a whole list    :', vmap(grad(square))([1.0, 2.0, 3.0]).round(4).tolist())
fast = jit(lambda x: np.sum(x * 2))
print(fast(np.ones(3)), fast(np.ones(3)), fast(np.ones(5)))
params, slopes = {'a': 1.0, 'rest': [2.0, 3.0]}, {'a': 10.0, 'rest': [10.0, 20.0]}
print('one step for any nesting:', tree_map(lambda p, g: p - 0.1 * g, params, slopes))"""

UNDERSTAND = [
    story("The Recipe That Forgets Nothing, Because It Remembers Nothing", r"""
Meena's cousin has a sweet shop in the next town. The niece is allowed to help there for a day.

Everything is different. At Meena's, there's one big pot, and everybody adds something to it. Here, nobody ever touches a pot that somebody else has worked with. Whoever adds sugar takes the bowl, and puts a *new* bowl on the table, with a label. The old one stays there until nobody needs it any more.

"Isn't that a waste?" asks the niece.

"Ask me what was in bowl seven," says the cousin.

She asks. He reads it from the label.

"And now ask me what will come out if somebody else does the same with the same bowl tomorrow."

"The same thing?"

"Exactly the same. Always. That's why I can give ten people ten bowls at once, and nobody gets in anyone's way." He slides a tray over to her. "With your aunt, you have to know who was at the pot before you. With us, it says everything on the label."

In the evening, she tells Meena about it. Meena thinks it over.

"More to wash up," she says. "But I'd like to have his labels." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
PyTorch isn't the only tool. **JAX** comes from Google, and is used for some of the largest models in the world and a lot in science: physics, chemistry, biology. It looks like NumPy, but it *thinks* differently: there are no objects that remember something, only **functions**.

You don't have to switch. But whoever has seen the same thing in two languages understands it better. And some things that are hard in PyTorch are one word in JAX. Six parts:

1. **Nothing is changed:** arrays and pure functions.
2. **`grad`:** a function that makes functions.
3. **`jit`:** translating, and what gets lost in the process.
4. **Dice:** randomness without a memory.
5. **`vmap` and trees:** written for one, applied to many.
6. **A whole training:** and when you should choose which tool.

You need C3.1 (autograd), C3.4 (the loop) and C3.6 (`torch.compile`). A good place for a break is after part 3."""),
    callout("u-pure", "definition", "Part 1: Nothing is changed", r"""
`jax.numpy` (usually `jnp`) has nearly the same commands as NumPy. But arrays are **unchangeable**. `x[0] = 5` is forbidden. Instead: `y = x.at[0].set(5)` makes a *new* array.

Behind this is the most important idea of JAX, the **[[pure function]]**:

1. The result depends *only* on the inputs.
2. The function changes *nothing* outside: no list, no variable, no screen.

Same input, same output. Always. What do you gain from this? JAX may do anything with such a function: take its derivative, translate it, calculate it a thousand times at the same time, divide it among eight cards. It knows that nothing surprising will happen."""),
    C_ARRAY,
    worked("u-we-pure", "Pure or not?", [
        ("`def f(x): return x ** 2 + 1`", "Pure."),
        ("`def f(x): print(x); return x`", "Not pure: it does something outside. (The printing would only happen while it's being translated.)"),
        ("`def f(x): return x * factor`, with `factor` from outside", "Pure only for as long as `factor` never changes. Dangerous! Better: `f(x, factor)`."),
        ("`def f(x): x = x.at[0].set(0); return x`", "Pure. The name `x` is only used again inside. The array outside stays as it was."),
        ("`net(x)` in PyTorch", "Not pure: the result depends on the weights in the object, on `train()` or `eval()`, and on the dice."),
        ("How do you make it pure?", "Everything that it needs becomes an *input*: `forward(params, x, key)`. Everything that changes becomes an *output*.")],
        "The question is always: if I know the inputs, do I know the result?"),
    callout("u-grad", "definition", "Part 2: A function that makes functions", r"""
In PyTorch, you calculate a loss, call `loss.backward()`, and find the slopes in `.grad` of the weights.

In JAX, you take the **function** of the loss, and turn it into a new one:

```
slope = jax.grad(loss)                  # a new function with the same inputs
g = slope(params, x, t)                 # the slopes, in the same nesting as params
```

- The slope is taken with respect to the **first** argument. Others with `argnums`.
- `jax.value_and_grad(loss)` returns both: the loss and the slopes. You nearly always want this one.
- There's nothing to clear: no `zero_grad`. The slopes aren't stored anywhere, they're simply the *result*.
- `jax.grad(jax.grad(f))` is the second derivative. It's that simple."""),
    C_GRAD,
    worked("u-we-grad", "Check by hand", [
        ("The model", r"$w \cdot x + b$ with $w = 1, b = 0$. Two examples: $x = (1, 2)$, targets $(3, 5)$."),
        ("The errors", r"$1 - 3 = -2$ and $2 - 5 = -3$."),
        ("The loss", r"$\frac{4 + 9}{2} = 6.5$ ✓."),
        ("The slope for $w$", r"$\frac{2 \cdot (-2) \cdot 1 + 2 \cdot (-3) \cdot 2}{2} = \frac{-4 - 12}{2} = -8$ ✓."),
        ("The slope for $b$", r"$\frac{-4 - 6}{2} = -5$ ✓."),
        ("What came back?", r"`{'w': -8, 'b': -5}`: a dictionary like the one that went in. So the next step is easy: go through both at the same time.")],
        "Whatever shape the weights have, their slopes have the same one. This makes everything that follows very short."),
    quick("u-qc-grad", r"`f = lambda x: x ** 3`. What does `jax.grad(jax.grad(f))(2.0)` return?", "12", r"$3x^2$, and then $6x$. At $2$: $12$."),
    callout("u-jit", "definition", "Part 3: Translating", r"""
`jax.jit(f)` returns a fast version of `f`. At the *first* call, the following happens:

1. JAX calls your function with **[[tracer]]s**: placeholders that have a shape and a type, but no value.
2. It writes down what you do with them. That's called *tracing*.
3. The translator (**XLA**) turns this plan into fast code for your processor or your card.
4. This code is remembered, for *this shape*.

With the second call, your Python isn't run at all any more. Only the finished code.

This is like `torch.compile` (C3.6), only stricter: in JAX, `jit` is the normal case, and *everything* has to fit into the plan."""),
    C_JIT,
    C_TRAP,
    worked("u-we-trap", "Three surprises, one cause", [
        ("`factor` was changed, and nothing happened", "While tracing, `factor` was $2.0$. This number has gone into the plan as a fixed value. Nobody looks at the variable any more."),
        ("The list only got one entry", "`append` is Python, and not a calculation with tracers. It's not in the plan."),
        ("`if x > 0` is an error", "A tracer has no value. Python asks *yes or no?*, and nobody can answer."),
        ("The common cause", "Your function is run *once*, without values. What counts is only what happens to the tracers."),
        ("The ways out", "Values from outside: as an argument. Cases: `jnp.where` (calculate both, and choose) or `jax.lax.cond`. Loops: `jax.lax.scan`. Printing: `jax.debug.print`."),
        ("And if a value really is a fixed setting?", "`static_argnums`: then JAX makes a plan of its own for each value. Good for *number of layers*, and bad for *learning rate*.")],
        "Read a function with jit as if it was being read aloud to somebody who only knows the shapes."),
    compare("u-table-times", "What does translating bring? (one epoch with 93 steps, small network, measured on a computer with two processor cores)", ["How", "First epoch", "Every further one"], TIMES),
    worked("u-we-times", "Read the table", [
        ("Without a translation", "0.61 seconds. Each of the 93 steps consists of dozens of small orders from Python."),
        ("`jit` around one step", "9 times as fast. Now it's only 93 orders."),
        ("`jit` around the whole epoch", "26 times as fast. *One* order. Python isn't involved any more at all."),
        ("The first epoch", "It contains the translation. Here, that's 0.1 seconds. With large networks, it can be several minutes."),
        ("Is JAX faster than PyTorch, then?", "You can't tell that from this table. For a few large matrix products, both are about the same. JAX is good when there are many small operations, or on TPUs, Google's own cards.")],
        "Put the jit as far outside as possible. It can only put together what it sees."),
    callout("u-keys", "definition", "Part 4: Dice without a memory", r"""
`torch.randn(3)` gives something different each time. So it's not a pure function: somewhere, there's a hidden state.

In JAX, this state is visible. It's called a **[[key]]**, and you have to hand it over: `jax.random.normal(key, (3,))`. Same key, same numbers. Always.

So for each new purpose, you need a *new* key. You get it by splitting:

```
key, sub = jax.random.split(key)        # one to keep, one to use
keys = jax.random.split(key, 100)       # a hundred at once
k = jax.random.fold_in(key, step)       # one that belongs to this step
```

**The rule: never use a key twice.** It's a nuisance, and it has a great advantage: you know exactly which random numbers came where, even when the work is divided among a thousand cards. So a training can be repeated: on the same computer with the same version, usually exactly, and elsewhere with tiny rounding differences.

JAX doesn't stop you from using a key twice. But it can warn you: `jax.config.update('jax_debug_key_reuse', True)` turns it into an error."""),
    C_KEYS,
    worked("u-we-keys", "Dropout in a training with 1,000 steps", [
        ("Wrong", "One key for the whole training, `key = jax.random.key(0)`, and `bernoulli(key, ...)` in every step. The *same* units are deleted a thousand times. Half of the network never learns."),
        ("Also wrong", "`key = jax.random.key(step)` for the dropout, **and** the same one for mixing the data. Now the two depend on each other. You'd never notice it, but it isn't random any more."),
        ("Right", "At the start: `order, drop = jax.random.split(key)`. One for each *purpose*."),
        ("And in each step", "`jax.random.fold_in(drop, step)`. One for each *step*."),
        ("And in each layer", "`jax.random.fold_in(k, i)`. One for each *layer*."),
        ("The reward", "If something strange happens in step 731, you can repeat exactly *this* step, without the 730 before it. In PyTorch, you'd have to have saved the state of the dice.")],
        "Think of keys like paths: training / dropout / step 731 / layer 2. Each place has one of its own."),
    callout("u-vmap", "key-idea", "Part 5: Written for one, applied to many", r"""
In C3.6, you thought hard about shapes: where does a dimension have to be added so that the batch fits? In JAX, you write the function for **one** example, and **`jax.vmap`** does the rest.

`jax.vmap(f, in_axes=(None, 0))` means: the first argument is the *same* for everybody, and the second one has a batch in dimension 0. Out comes a function for the whole batch. No Python loop is run inside: JAX knows for each operation how to do it for a whole batch at once, and rewrites your function accordingly. Often, a large matrix product comes out of it.

And now the best thing: these tools can be **combined**. `jax.jit(jax.vmap(jax.grad(loss), (None, 0, 0)))` is a fast function that gives one slope *for each single example*. In PyTorch, `backward()` only gives you the slope of the *whole batch's* loss: with a mean, their mean."""),
    C_VMAP,
    worked("u-we-vmap", "Read the combination from the inside to the outside", [
        ("`loss(w, x, t)`", "One example. A number comes out."),
        ("`jax.grad(loss)`", "One example. A slope comes out, as large as `w`: $(3,)$."),
        ("`jax.vmap(..., (None, 0, 0))`", "`w` for everybody, `x` and `t` one by one. Four examples: $(4, 3)$."),
        ("`jax.jit(...)`", "The same, translated."),
        ("And the other way round, `jax.grad(jax.vmap(loss))`?", "Error: `grad` only works if *one number* comes out, and here there are four. First take the mean: `lambda ...: jax.vmap(loss, ...)(...).mean()`."),
        ("What are single slopes good for?", "To find strange examples (Apply), to protect private data (no single person may have too much influence), and to see whether the examples of a batch agree.")],
        "Say aloud what goes in and what comes out at each stage. Then even four tools inside each other are easy."),
    callout("u-tree", "definition", "Trees", r"""
Weights are a *nested collection* of dictionaries, lists and arrays. JAX calls this a **[[pytree]]**. Nearly all functions can handle it: `grad` returns one, `jit` and `vmap` take them.

`jax.tree.map(f, a, b)` goes through two trees with the same nesting at the same time, and applies `f` to each pair of leaves. So *one step of gradient descent for any network in the world* is a single line:

`jax.tree.map(lambda p, g: p - rate * g, params, slopes)`"""),
    C_TREE,
    callout("u-training", "key-idea", "Part 6: A whole training", r"""
Put together, this gives a pattern that you'll see in every JAX program:

```
@jax.jit
def step(state, batch):
    params, opt, key = state
    key, now = jax.random.split(key)            # a fresh key for THIS step
    value, slopes = jax.value_and_grad(loss)(params, batch, now)
    updates, opt = optimizer.update(slopes, opt, params)
    return (optax.apply_updates(params, updates), opt, key), value

state = (params, optimizer.init(params), key)
for batch in ...:
    state, value = step(state, batch)
```

**State in, state out.** The weights, the averages of Adam, the counter, the key: everything is in `state`, and everything is visible. If the key stayed outside and never changed, every step would have the same dropout. That's why a checkpoint (C3.5) is easier here: save `state`, plus your own notes (the epoch, the place in the data, the settings). If a network has further state, such as the averages of batch norm, it belongs in there, too."""),
    C_NET,
    worked("u-we-state", "Where has everything gone?", [
        ("The weights", "In PyTorch: inside `net`. Here: in `params`, an ordinary list of dictionaries. You can print it, save it, or send it by e-mail."),
        ("The slopes", "In PyTorch: in `p.grad`. Here: in the variable `slopes`, and after the step, they're gone."),
        ("The step", "In PyTorch, `optimizer.step()` changes the weights, wherever they are. Here, `step` returns *new* ones. If you forget `params =`, nothing happens."),
        ("The mode", "In PyTorch: `net.train()`. Here: the function gets a key, or it doesn't (see Reinforce)."),
        ("Isn't it wasteful to make new weights every time?", "While translating, XLA notices that nobody needs the old ones any more, and uses their memory again. With `donate_argnums`, you can promise this explicitly."),
        ("Comparing two networks", "`params_a` and `params_b`, and the same `forward`. Nothing has to be copied, and nothing can be mixed up.")],
        "You have to carry more in your hands. In return, nothing ever happens behind your back."),
    C_OPTAX,
    C_SCAN,
    worked("u-we-scan", "Calculate a scan", [
        ("The rule", r"$w \leftarrow w - 0.2\,(w - x)$, so $w \leftarrow 0.8\,w + 0.2\,x$. The start: $0$."),
        ("Input 1", r"$0.2$."),
        ("Input 1", r"$0.16 + 0.2 = 0.36$."),
        ("Input 1", r"$0.288 + 0.2 = 0.488$."),
        ("Input 5", r"$0.3904 + 1 = 1.3904$ ✓."),
        ("Why not simply a `for` loop?", r"It works, too! But while tracing, it's *rolled out*: 10,000 steps become 10,000 pieces of plan, and the translation takes for ever. `scan` stays one piece."),
        ("What else is that?", r"A state that's carried along from word to word: exactly this is a recurrent network (D2.2).")],
        "scan: state in, state out, and a note along the way. It's the same pattern as the whole training."),
    C_SAME,
    callout("u-func", "note", "You can have both: torch.func", r"""
PyTorch has taken over the best ideas. In `torch.func`, you'll find `grad`, `vmap`, `jacfwd` and `functional_call`:

```
from torch.func import functional_call, grad, vmap
params = dict(net.named_parameters())
def loss(params, x, t):
    return F.cross_entropy(functional_call(net, params, (x[None],)), t[None])
each = vmap(grad(loss), in_dims=(None, 0, 0))(params, X, t)     # one slope for each photo
```

So the way of thinking from this chapter also helps you if you never write a line of JAX."""),
    worked("u-we-sum", "Why can't backward() give you single slopes?", [
        ("What PyTorch does", r"It carries the blame of all 64 photos back *together*. In each layer, it calculates $X^\top D$: a matrix product that adds up over the photos at the same time (C1.7)."),
        ("The single parts", r"$x_i^\top d_i$ for each photo $i$ would be 64 matrices. They're never written down, because that would need 64 times the memory."),
        ("The clumsy way", r"Call `backward()` 64 times, with one photo each."),
        ("With `vmap`", r"The same 64 matrices, but calculated in one go. Measured with 256 photos on our computer: 31 ms instead of 74 ms. On a graphics card, the difference is far larger."),
        ("The price", r"The memory. For a network with 100 million weights, 64 single slopes would be 26 GB. So it's for small networks, for parts of a network, or for small portions.")],
        "Nobody forbids you to have single slopes. They're just expensive, and that's why PyTorch doesn't show them by itself."),
    compare("u-table-words", "The same idea in two languages", ["PyTorch", "JAX", "The difference"], [
        ["`x[0] = 5`", "`x = x.at[0].set(5)`", "Changing or making a new one"], ["`loss.backward()`, `p.grad`", "`jax.grad(loss)(params)`", "Slopes are stored, or returned"], ["`optimizer.zero_grad()`", "not needed", "There's nothing to clear"], ["`nn.Module` with weights inside", "a function, and the weights next to it", "With Flax (`nnx`), objects also exist in JAX"],
        ["`net.train()`, `net.eval()`", "an argument of the function", "Visible instead of hidden"], ["`torch.manual_seed(0)`", "`key = jax.random.key(0)`, and split", "One state for everything, or one key for each purpose"], ["`torch.compile`", "`jax.jit`", "Optional, or the normal case"], ["`torch.func.vmap`", "`jax.vmap`", "The same idea: PyTorch has adopted it"]]),
    fill("u-fill", "What comes out?", [
        (r"`jax.grad(lambda x: x ** 2)(5.0)`", "10"), (r"`f = jax.jit(...)` is called with the shapes (3,), (3,), (4,), (3,). How many translations are there?", "2"), (r"`jax.vmap(f)` with an input of the shape (20, 7): which shape does `f` see? Give the one number.", "7"), (r"`jax.random.split(key, 5)`: how many new keys are there?", "5"), (r"`jnp.zeros(2).at[jnp.array([1, 1, 1])].add(2)`: what's in place 1?", "6")],
        "If all five were easy for you, you can already read most JAX programs."),
    pitfall("u-pitfall-time", "I've measured: `jit` makes my function slower!", "Two popular mistakes. First: the first call contains the translation. So measure from the second one on. Secondly: JAX works like a graphics card (C3.5): the order comes back at once, and the calculation goes on in the background. So write `f(x).block_until_ready()` before you look at the clock. And then there's a real case: if the shape is different in every call, it's translated every time. Then `jit` really is slower. Pad to a few fixed lengths."),
    counter("u-counter", "Which one should you learn?",
            "JAX is more elegant and faster, so I'll forget about PyTorch.",
            "PyTorch is used in most companies and in most published papers. Nearly every finished model exists there first, and when you look for an error message, a thousand people have had it before you. For a job, PyTorch is the safe choice. JAX is worth it if you calculate something *unusual*: second derivatives, physics, thousands of small simulations at once, TPUs, or research at certain labs. What really stays with you are the ideas: pure functions, visible state, writing for one and applying it to many. They make your PyTorch programs better as well. And `torch.func` offers `grad` and `vmap` there, too."),
    compare("u-table-first", "First aid", ["What you see", "Look here first"], [
        ["*TracerBoolConversionError*", "An `if` or `while` about a value: `jnp.where`, `lax.cond`, `lax.while_loop`"], ["*ConcretizationTypeError*", "`float(x)`, `int(x)`, or a shape that depends on a value"], ["*JAX arrays are immutable*", "`x.at[i].set(v)`"], ["Always the same dropout", "The same key in every step"],
        ["A change has no effect", "A variable from outside has become fixed in the plan"], ["*Gradient only defined for scalar-output functions*", "Take the mean or the sum"], ["Translating takes for ever", "A Python loop with many passes: `lax.scan`"], ["Every call is slow", "New shapes each time"]]),
    deeper("u-deeper", "Forwards and backwards, sharp curves, many cards, and the plan itself", r"""
**Forwards or backwards.** `jax.grad` goes backwards: good for many inputs and *one* output. `jax.jacfwd` goes forwards: good for few inputs and many outputs. The complete second derivative is calculated best with both: `jax.jacfwd(jax.grad(f))`. And curvature *in one direction*, $Hv$, costs only about as much as two slopes: `jax.jvp(jax.grad(f), (x,), (v,))`. You don't need the giant matrix for it (A4.5).

**Look at the plan.** `jax.make_jaxpr(f)(x)` shows you what the tracing has written down, operation by operation. It's the best way to understand what `jit`, `grad` and `vmap` really do.

**Many cards.** You say how an array is to be divided among the cards (`jax.sharding`), and `jit` divides up the calculation by itself, including the messages between the cards. The same program runs on one card and on a thousand.

**Your own derivative.** With `jax.custom_vjp`, you write the way back yourself, for example if the automatic one is unstable with numbers (A7.2).

**Libraries.** *Optax* for optimizers, *Flax* or *Equinox* for networks, *Orbax* for saving, *Diffrax* for differential equations, *NumPyro* for Bayesian statistics. Unlike PyTorch, there isn't *one* large package, but many small ones.

**Why science likes it.** A simulation written in JAX can be derived with respect to its *settings*. Instead of trying out a thousand shapes of a wing, you let the slope tell you how to change it. This is called *differentiable programming*. The network is then only one part among many."""),
    summary(["JAX calculates with pure functions: everything that's needed goes in, and everything that changes comes out.", "jax.grad turns a function into the function of its slope. There's nothing to clear.", "jax.jit runs your Python once with placeholders. Values from outside become fixed, and an if about values is an error.",
             "Random numbers need a key. Never use the same one twice.", "With vmap, you write for one example, and apply it to many. It can be combined with grad and jit.", "Weights are a tree, and jax.tree.map works for every nesting.", "For most jobs: PyTorch. For unusual derivatives, science and TPUs: JAX."],
            [r"f \;\mapsto\; \nabla f", r"(s, x) \;\mapsto\; (s', y)"]),
]

REINFORCE = ([
    trace_block("r-trace", "What value_and_grad calculates, by hand", TRACE, ["The weight.", "The bias.", "The error of the first example: x = 1, target 3.", "The second one: x = 2, target 5.", "The mean of the squares.", "The slope for w.", "The slope for b.", "One step with the rate 0.1.", "New values. The old ones still exist."], [(4, "loss"), (5, "slope_w"), (7, "new_w")]),
    runnable("r-code-mini", "The ideas of JAX in a few lines of NumPy (runs here)", CODE_MINI),
    C_WORK,
    C_FOOL,
    spot("Find the flaw", ["Our function `step(params, x, t, key)` is pure, and we translate it with jax.jit.", "We call it in a Python loop over the batches, and always take the new params with us.", "For the dropout, we hand over the same key in every step, so that the training can be repeated.", "At the end, we measure the accuracy without dropout."], 2,
         "With the same key, the same units are deleted in every step. So part of the network never learns, and dropout doesn't have its effect. The training can also be repeated if each step gets its *own* key: `jax.random.fold_in(key, step)`."),
    matching("Who does what?", [("jax.grad", "makes a function for the slope"), ("jax.jit", "translates a function into fast code"), ("jax.vmap", "applies a function for one example to a whole batch"), ("jax.lax.scan", "a loop that stays one piece in the plan"), ("jax.tree.map", "applies something to each array in a nested collection")],
             "These five words make up nearly the whole of JAX. Everything else is NumPy."),
    cards([("What's a pure function?", "The result depends only on the inputs, and nothing outside is changed."), ("x[0] = 5 in JAX?", "x = x.at[0].set(5)"), ("With respect to which argument does jax.grad take the slope?", "The first one."), ("How often does Python run inside a function with jit?", "Once per shape, while it's being translated."),
           ("What do you take instead of an if about values?", "jnp.where or lax.cond."), ("What happens if a key is used twice?", "The same random numbers come out."), ("What does in_axes=(None, 0) mean?", "The first argument is the same for everybody, and the second one has a batch."), ("Where are the averages of Adam in Optax?", "In a state that you hand over, and get back.")]),
    explain("In 3–5 sentences, explain to a friend why JAX wants you to hand over a key for random numbers.", "A pure function always gives the same result for the same inputs. Ordinary dice have a hidden state that changes with every throw, so they aren't pure. In JAX, this state is called a key, and you hand it over as an input. The same key gives the same numbers, so for each new purpose, you split off a fresh one. This means a little more writing, but every calculation can be repeated exactly, even if it's translated or divided among many cards.",
            ["Pure functions have no hidden state", "The key is the state of the dice, and is an ordinary input", "Same key, same numbers, so split for each purpose", "Advantage: exactly repeatable, also when translated or calculated in parallel"]),
], practices([
    ("calculator", r"`f(w, x) = (w * x - 1) ** 2`. (a) What does `jax.grad(f)(2.0, 3.0)` return? (b) And `jax.grad(f, argnums=1)(2.0, 3.0)`? (c) What does `jax.vmap(jax.grad(f), (None, 0))(2.0, jnp.array([0.0, 1.0, 3.0]))` return? (d) `f` is translated with `jit`, and then called with `x` as a number, as an array with 3 entries, as an array with 3 other entries, and as an array with 4 entries. How many translations are there?",
     r"""**(a)** $2(wx - 1)x = 2 \cdot 5 \cdot 3 = 30$.

**(b)** $2(wx - 1)w = 2 \cdot 5 \cdot 2 = 20$.

**(c)** For $x = 0$: $0$. For $x = 1$: $2 \cdot 1 \cdot 1 = 2$. For $x = 3$: $30$. So `[0, 2, 30]`.

**(d)** Three: for the shapes `()`, `(3,)` and `(4,)`. The values of the entries don't matter."""),
    ("help", "A friend switches from PyTorch to JAX. His program: a class `Net` with `self.W`; in `step`, he writes `self.W = self.W - 0.1 * g`, and `step` is translated with `jax.jit`. The program runs, but the network doesn't learn. He's desperate: *\"But I can see that g isn't zero!\"* Explain what happens, and rewrite his idea in the way of JAX. Why doesn't he get an error message?",
     r"""**What happens:** at the first call, JAX runs his `step` with tracers. `self.W` is a real array from outside. So its *values at this moment* go into the plan as fixed numbers. Then `self.W - 0.1 * g` produces a tracer, and this one is stored in `self.W`.

From the second call on, his Python isn't run at all any more. The finished code calculates with the *old, fixed* weights every time. And the line `self.W = ...` is never run again. So all the steps do the same thing.

**Why there's no error message:** from the point of view of JAX, nothing is wrong. It has translated a function that returns nothing useful. Only if he uses `self.W` somewhere else afterwards does an error come: *UnexpectedTracerError*, a "leaked tracer". Perhaps he only looked at the loss, which `step` returned.

**In the way of JAX:** the weights go in, and come out.

```
def loss(params, x, t):
    return ((x @ params["W"] - t) ** 2).mean()

@jax.jit
def step(params, x, t):
    value, g = jax.value_and_grad(loss)(params, x, t)
    return jax.tree.map(lambda p, g: p - 0.1 * g, params, g), value

params = {"W": jnp.zeros((3, 1))}
for x, t in batches:
    params, value = step(params, x, t)
```

**A test** that he can use for every function: call it twice with exactly the same inputs. Is anything different the second time, outside or in the result? Then it isn't pure.

**What I'd tell him:** if he likes objects, he should take a look at Flax (`nnx`) or Equinox. There are classes there, and the library takes care that the state is carried in and out. But he should have done it by hand once."""),
    ("help", "In Reinforce, you saw that a network can be deceived: each pixel changed by only 0.1, and two thirds of the answers are wrong, although a human hardly sees any difference. Random changes of the same size do practically no harm. Explain why the slope is so much more dangerous than chance. What does this mean for a network that recognises road signs? And what would you do about it?",
     r"""**Why the slope is so dangerous:** the photo has 784 pixels. A small change $\delta$ changes the loss by about $\sum_i \frac{\partial L}{\partial x_i}\,\delta_i$.

- *At random:* some parts of the sum are positive and some are negative. They nearly cancel each other out. The sum grows only with $\sqrt{784} = 28$.
- *Along the slope:* each $\delta_i$ has exactly the sign that makes the loss larger. *Nothing* cancels out. The sum grows with $784$.

So the aimed change is about 28 times as strong. And with larger photos ($224 \cdot 224 \cdot 3 = 150{,}000$ numbers), the ratio is nearly 400! That's why it works there with changes that nobody can see at all.

**For road signs:** somebody could put a few small stickers on a stop sign. To humans, it looks like an old sign with dirt on it, and to the network, like *speed limit 80*. This has been shown in experiments. An accident would be possible, without anybody having to break into a computer.

**What can be done:**
1. **Train with it:** calculate the worst small change for each batch, and learn with it (*adversarial training*). That's the best-known protection. It costs a lot of time, and a little accuracy on ordinary photos.
2. **Don't rely on one network alone:** the map knows that there's a stop sign at this crossing. Several pictures from different distances. A second, differently built network.
3. **Plan for uncertainty:** if the sources contradict each other, the car slows down.
4. **Keep the slopes secret?** That hardly helps: changes made for one network often deceive another one, too.

**And what I'd say honestly:** there's no complete protection at the moment. So the question isn't only *"How do we make the network safe?"*, but also *"What happens when it's wrong?"* A system in which a single photo decides about life and death is badly designed, however good the network is."""),
    ("help", "**An open problem. There's no recipe this time.** A hydropower station with 12 turbines wants to produce as much electricity as possible. There's a simulation: river level, valves, weather, 24 hours. It's written in NumPy, one run takes 2 seconds, and today an engineer tries out about 30 settings by hand per day. How could the ideas from this chapter help? What would you rewrite, in which order, and what could go wrong if you let an optimizer loose on a simulation?",
     r"""There isn't only one right answer. A good one contains these thoughts:

**The idea:** the simulation is a function: settings in, amount of electricity out. If it's written in JAX, `jax.grad` tells us for *each of the settings at once* in which direction it should be turned. With 12 turbines and 24 hours, that's 288 numbers. By hand, the engineer sees one point in this space, and a slope sees 288 directions.

**What I'd rewrite, in this order:**
1. **First a test:** 20 runs of the old simulation with their results. Each new version has to reproduce them.
2. NumPy → `jnp`. Most of it stays the same. Places with `x[i] = ...` → `.at[i].set`.
3. The loop over the hours → `lax.scan`: the state is the river level, the input is the weather of the hour.
4. `if level > limit: open the gate` → `jnp.where`. And here it gets interesting: a hard switch has *no slope*. So for learning, I'd use a soft transition (a sigmoid), and check at the end with the hard one.
5. Then `jit`. Perhaps 2 seconds become 5 milliseconds.
6. Then `vmap` over the weather: 500 different days at once. Because we don't want a setting that's only best for *one* particular day.

**What could go wrong, and this is the most important part:**

- **The optimizer finds the mistakes in the simulation.** If a pump produces energy at −1 litre per second because nobody thought of this case, it will find exactly that. It doesn't know what's possible. It only knows what's rewarded. So: fixed limits for every number, and every result is looked at by the engineer.
- **The goal is incomplete.** "As much electricity as possible" empties the lake, kills the fish, and wears out the turbines. So the minimum flow for the river, number of switching operations, and level at the end of the day belong in the goal, or as limits.
- **The simulation isn't the river.** A setting that's 5% better on paper, but lies far away from everything that has ever been tried, is a guess. I'd only allow small steps away from what's known, and measure after each one.
- **A dam is dangerous.** The program never turns a valve itself. It suggests. The engineer decides, and the old safety systems stay, completely independent of it.

**The first week:** *not* optimising, but only translating the simulation, and testing it against 20 old days *as they really were*. If it's off by 10% there, every optimisation of 3% is meaningless.

**What I'd tell the engineer:** *"You won't be replaced. At the moment, you try out 30 settings a day. Soon, you'll get 5 suggestions in the morning that come from a million attempts, and you'll be able to say at one glance which of them are nonsense."* He knows things that are in no simulation.

If you thought about what the optimizer would exploit before you let it loose, you've understood something that's just as true for large language models."""),
]))

PRACTICE = (maths([
    (r"`f = lambda x: 3 * x ** 2 + x`. What does `jax.grad(f)(2.0)` return?", "13", 0.001, r"$6x + 1$"),
    (r"And `jax.grad(jax.grad(f))(2.0)`?", "6", 0.001, r"$6$, everywhere"),
    (r"A function with `jit` is called with the shapes (8,), (16,), (8,), (32,), (16,). How many times is it translated?", "3", 0.001, "Three different shapes."),
    (r"`jax.vmap(jax.grad(loss), (None, 0, 0))`: the weights have 50 entries, and the batch has 20 examples. How many numbers come out?", "1000", 0.001, r"$20 \cdot 50$"),
    (r"`jax.lax.scan` with $w \leftarrow w + x$, start 10, inputs 1, 2, 3. Where does the state end?", "16", 0.001, r"$10 + 6$"),
    (r"And what's in the second place of the path that's noted (the state *after* each step)?", "13", 0.001, r"$11, 13, 16$"),
    (r"`params = [{'W': (784, 20), 'b': (20,)}, {'W': (20, 10), 'b': (10,)}]` (shapes). How many leaves does this tree have?", "4", 0.001, "Each array is a leaf."),
    (r"How many numbers are in it altogether?", "15910", 0.001, r"$15{,}680 + 20 + 200 + 10$"),
    (r"A call takes 0.5 s without a translation, and 0.02 s with one. Translating takes 12 s. From how many calls on is it worth it?", "25", 0.001, r"$12 + 0.02n = 0.5n$"),
]), coding([
    ("This one runs here in the browser, without JAX. Write `tree_map(f, *trees)`: the trees are nested dictionaries and lists with the same structure. Apply `f` to the leaves in the same place, and return a new tree. The old ones must not be changed.",
     "def tree_map(f, *trees):\n    # TODO\n    pass\n\nprint(tree_map(lambda p, g: p - g, {'a': 5, 'b': [1, 2]}, {'a': 1, 'b': [1, 1]}))",
     "def tree_map(f, *trees):\n    first = trees[0]\n    if isinstance(first, dict):\n        return {k: tree_map(f, *(t[k] for t in trees)) for k in first}\n    if isinstance(first, list):\n        return [tree_map(f, *parts) for parts in zip(*trees)]\n    return f(*trees)\n\nprint(tree_map(lambda p, g: p - g, {'a': 5, 'b': [1, 2]}, {'a': 1, 'b': [1, 1]}))",
     "assert tree_map(abs, -3) is not None, 'nothing is returned yet'\nassert tree_map(abs, -3) == 3, 'a single leaf is also a tree'\nassert tree_map(lambda p, g: p - g, {'a': 5, 'b': [1, 2]}, {'a': 1, 'b': [1, 1]}) == {'a': 4, 'b': [0, 1]}\n_t = {'x': [{'y': 2}, 3]}\nassert tree_map(lambda v: v * 10, _t) == {'x': [{'y': 20}, 30]} and _t == {'x': [{'y': 2}, 3]}, 'the old tree must not be changed'\nassert tree_map(lambda a, b, c: a + b + c, [1], [2], [3]) == [6]",
     ["Three cases: dictionary, list, and everything else.", "For a list: `zip(*trees)` gives the entries in the same place."]),
    ("Write `scan(step, state, inputs)`: like `jax.lax.scan`. `step(state, x)` returns `(new state, note)`. Return `(last state, list of all the notes)`.",
     "def scan(step, state, inputs):\n    # TODO\n    return None, None\n\nprint(scan(lambda s, x: (s + x, s), 0, [1, 2, 3]))",
     "def scan(step, state, inputs):\n    notes = []\n    for x in inputs:\n        state, note = step(state, x)\n        notes.append(note)\n    return state, notes\n\nprint(scan(lambda s, x: (s + x, s), 0, [1, 2, 3]))",
     "assert scan(lambda s, x: (s + x, s), 0, [1, 2, 3]) != (None, None), 'nothing is calculated yet'\nassert tuple(scan(lambda s, x: (s + x, s), 0, [1, 2, 3])) == (6, [0, 1, 3])\nassert tuple(scan(lambda s, x: (s * x, x), 1, [])) == (1, []), 'without any inputs, the state stays as it is'\nassert scan(lambda s, x: ((s[1], s[0] + s[1]), s[0]), (0, 1), range(7))[1] == [0, 1, 1, 2, 3, 5, 8]",
     ["Carry the state along, and collect the notes in a list."]),
    ("Write `split(key, n)`: pretend keys. A key is a whole number. Return a list with `n` new keys: key number `i` is `(key * 1000003 + i * 7919 + 1) % 2**31`. Then write `first_use(log)`: `log` is a list of keys in the order in which they were used. Return the first key that's used a second time, or `None`.",
     "def split(key, n):\n    # TODO\n    pass\n\ndef first_use(log):\n    # TODO\n    return -1\n\nprint(split(0, 3), first_use([5, 6, 5]))",
     "def split(key, n):\n    return [(key * 1000003 + i * 7919 + 1) % 2**31 for i in range(n)]\n\ndef first_use(log):\n    seen = set()\n    for k in log:\n        if k in seen:\n            return k\n        seen.add(k)\n    return None\n\nprint(split(0, 3), first_use([5, 6, 5]))",
     "assert split(0, 3) is not None, 'split returns nothing yet'\nassert split(0, 3) == [1, 7920, 15839]\nassert split(7, 2) == split(7, 2) and split(7, 2) != split(8, 2), 'the same key, the same children'\nassert first_use([5, 6, 7, 6, 5]) == 6, 'the first one that comes AGAIN'\nassert first_use([1, 2, 3]) is None",
     ["A list with a loop over `range(n)`.", "Remember what you've already seen in a set."]),
    output_question("**In the notebook: Practice 1, *Adam, for any nesting*.** Write `adam_init` and `adam_update` there (the button *Open in Colab* is in the Understand stage, the problem is under *Part 2*). When the tests pass, your Adam looks for the lowest point of a narrow valley. Paste this output here.", P1, "Practice 1",
                    ["One `jax.tree.map` each for `m`, `v` and the new weights.", "The correction: divide by `1 - b1 ** t`, with the NEW `t`."]),
    output_question("**In the notebook: Practice 2, *Code that thinks in PyTorch*.** Rewrite the function so that it can be translated and calculates correctly. When the tests pass, 50 trainings run at the same time. Paste this output here.", P2, "Practice 2",
                    ["`jax.lax.scan(step, w, jax.random.split(key, steps))`: each step gets its own key.", "`jnp.where(size > 1, g / size, g)`. And where does the noise belong, if the original data are to stay as they are?"]),
]), concepts([
    ("Why is there no `zero_grad` in JAX?", ["It's done automatically", "The slopes are the return value of a function, and aren't stored anywhere", "JAX doesn't add slopes up", "It's called clear_grad"], 1, "In PyTorch, `.grad` is a place in which something accumulates. In JAX, each call returns fresh slopes."),
    ("A function with `jit` contains `rate = settings['rate']` from outside. You change `settings['rate']` during the training. What happens?", ["The new rate applies immediately", "An error message", "The rate becomes 0", "Nothing: the old rate has become fixed in the plan"], 3, "Hand the rate over as an argument. Then it's a tracer, and can have a different value each time."),
    ("When would you choose JAX rather than PyTorch?", ["For a simulation whose settings are to be improved with the help of slopes", "For a finished language model from the internet", "For a first job in a small company", "If the team only knows PyTorch"], 0, "Derivatives of any function, vmap over thousands of cases, and translation of the whole: that's its strength."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which of these functions are pure? Select all.", [0, 3], "The second one changes a list outside, and the third one rolls hidden dice.", {"options": ["def f(x): return x * 2", "def f(x): log.append(x); return x", "def f(x): return x + np.random.rand()", "def f(x, key): return x + jax.random.normal(key)"]}),
    ("numerical", "Numerical", "`jax.grad(lambda x: x ** 2 + 4 * x)(3.0)` returns?", "10", r"$2x + 4$.", {"tolerance": 0.001}),
    ("true-false", "Theory", "`jax.random.normal(key, (3,))` gives new numbers with each call.", 1, "False: the same key gives the same numbers. For new ones, you need a new key.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", "`f` takes a vector with 5 numbers and returns 3. `jax.vmap(f)` gets an input of the shape (100, 5). How many numbers come out?", "300", r"$100 \cdot 3$.", {"tolerance": 0.001}),
    ("mcq", "Coding", "Inside a function with `jit`, you write `if x.mean() > 0:`. What happens?", 2, "While tracing, x has no value. `jnp.where` or `lax.cond` helps.", {"options": ["It works normally", "Always the first case is taken", "An error: x only is a placeholder without a value", "It's translated twice"]}),
    ("numerical", "Numerical", "A scan with the rule $s \\leftarrow 2s + x$, start 1, inputs 1, 0, 1. Where does the state end?", "13", r"$3, \; 6, \; 13$.", {"tolerance": 0.001}),
    ("debugging", "Coding", "The loss doesn't fall. What's the mistake?", 1, "`step` returns new weights, but nobody takes them. In JAX, nothing is changed in place.", {"code": "@jax.jit\ndef step(params, x, t):\n    g = jax.grad(loss)(params, x, t)\n    return jax.tree.map(lambda p, g: p - 0.1 * g, params, g)\n\nfor x, t in batches:\n    step(params, x, t)", "options": ["zero_grad is missing", "The result isn't assigned: params = step(...)", "jit has to stand in front of loss", "tree.map needs three trees"]}),
    ("interpretation", "Practical", "The first call of a function takes 40 seconds, and all further ones 0.1 seconds, except for every 20th, which again takes 40. What's the reason?", 0, "For instance the last, smaller batch, or a text with a new length. Pad it, or leave it out.", {"options": ["Now and then, a new shape comes, and it's translated again", "The computer gets too hot", "The key has been used up", "The loss becomes nan"]}),
    ("ordering", "Coding", "`jax.jit(jax.vmap(jax.grad(loss), (None, 0, 0)))`: bring the explanation into the order from the inside to the outside.", [3, 1, 0, 2], "From the inside to the outside: loss, slope, many, fast.", {"items": ["Apply it to all the examples of a batch", "Make the function of the slope out of it", "Translate the whole", "The loss of one single example"]}),
    ("interview", "Theory", "An interviewer asks: *\"You know PyTorch. What's different in JAX, and when would you use it?\"* Write your answer, then tick the points you covered.",
     ["Pure functions and explicit state instead of modules with hidden state", "Composable transformations: grad, jit, vmap (per-example gradients, higher derivatives)", "Tracing: no Python control flow on values, closed-over values are frozen, recompilation for new shapes", "Explicit random keys, reproducible and parallel", "Use: science, unusual derivatives, TPUs, large-scale sharding; PyTorch for ecosystem and most jobs"], "You don't have to claim to be an expert. Name one thing that JAX makes easy, and one thing that it makes hard.", {}),
])

APPLY, SOLUTION = output_apply(r"""
**A network without a single object.** You write everything in the notebook, only with functions. The tests are waiting there, too, and tell you what's still wrong.

When a milestone is right, your code is used for something real, and prints an **output**: the identity card of a network, a search for wrong labels with the help of 400 single slopes, and the duel against the simple model. Copy the three outputs, paste them into the editor here, and run the tests. (Spaces and line breaks don't matter, and the percentages may be a little different for you.)

[Open the notebook in Colab](https://colab.research.google.com/github/yellowgram1543/VEXT/blob/master/notebooks/c3-7-jax.ipynb) (the milestones are under *Part 3: Apply*).

1. `init`, `forward`, `loss`: the network as three pure functions.
2. `each_slope`, `sizes`, `protected_mean`: what PyTorch's `backward()` doesn't tell you.
3. `train_net`: a whole epoch as one translated function, and **your own settings** have to get at least 86%.

Before you start: which things does a training with PyTorch remember for you without your noticing it? You'll have to carry all of them in your hands here.""", [A1, A2, A3], [
    ("The network as a function", "Weights next to it, and not in it. Output: its identity card."), ("One slope for each photo", "vmap over grad. Output: the search for wrong labels."), ("Train, and beat the simple model", "jit, scan and your own settings. Output: the duel.")], allow={3: {0: (81, 86), 1: (86, 100)}})
open(os.path.join(HERE, "solutions", SLUG + ".apply.py"), "w", encoding="utf-8").write("# The outputs that the notebook prints. The solutions of the milestones are in ../c3_7_jax.py\n" + SOLUTION)

write_chapter(MODULE, "pt-jax", SLUG, "JAX", [
    ("pure function", "The result depends only on the inputs, and nothing outside is changed."),
    ("tracer", "A placeholder with a shape and a type, but without a value. With it, JAX finds out what your function does."),
    ("key", "The state of the random numbers in JAX. You hand it over, and split it for each new purpose."),
    ("vmap", "Turns a function for one example into a function for a whole batch."),
    ("pytree", "A nested collection of dictionaries, lists and arrays, such as the weights of a network."),
    ("XLA", "The translator that turns the plan of JAX into fast code for processors, graphics cards and TPUs."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, APPLY)
