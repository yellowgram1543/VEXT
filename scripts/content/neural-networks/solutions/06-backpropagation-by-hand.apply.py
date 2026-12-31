# Reference solution for the C1.6 Apply stage. Used only by verify_chapter.py; never shipped to learners.


def forward(p, x):
    z1 = p[0] * x[0] + p[1] * x[1] + p[2]
    z2 = p[3] * x[0] + p[4] * x[1] + p[5]
    return z1, z2, p[6] * max(0, z1) + p[7] * max(0, z2) + p[8]


def loss(p, x, truth):
    return (forward(p, x)[2] - truth) ** 2 / 2


def backward(p, x, truth):
    z1, z2, y = forward(p, x)
    d = y - truth
    d1 = d * p[6] if z1 > 0 else 0
    d2 = d * p[7] if z2 > 0 else 0
    return [d1 * x[0], d1 * x[1], d1, d2 * x[0], d2 * x[1], d2, d * max(0, z1), d * max(0, z2), d]


def numeric(p, x, truth, e=1e-5):
    slopes = []
    for i in range(len(p)):
        up, down = list(p), list(p)
        up[i] += e
        down[i] -= e
        slopes.append((loss(up, x, truth) - loss(down, x, truth)) / (2 * e))
    return slopes


def train(p, examples, rate, steps):
    p = list(p)
    for _ in range(steps):
        table = [backward(p, x, truth) for x, truth in examples]
        p = [q - rate * sum(column) / len(examples) for q, column in zip(p, zip(*table))]
    return p
