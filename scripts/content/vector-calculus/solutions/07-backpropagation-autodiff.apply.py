# Reference solution for the A4.7 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import math


class Value:
    def __init__(self, data, parents=(), local_grads=()):
        self.data = data
        self.grad = 0.0
        self.parents = parents
        self.local_grads = local_grads

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1.0, 1.0))

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    __radd__ = __add__
    __rmul__ = __mul__

    def sin(self):
        return Value(math.sin(self.data), (self,), (math.cos(self.data),))

    def sigmoid(self):
        s = 1 / (1 + math.exp(-self.data))
        return Value(s, (self,), (s * (1 - s),))

    def backward(self):
        order, seen = [], set()

        def visit(v):
            if id(v) in seen:
                return
            seen.add(id(v))
            for p in v.parents:
                visit(p)
            order.append(v)

        visit(self)
        self.grad = 1.0
        for node in reversed(order):
            for parent, local in zip(node.parents, node.local_grads):
                parent.grad += node.grad * local


def grad_check(f, xs, h=1e-6):
    vals = [Value(x) for x in xs]
    f(vals).backward()
    worst = 0.0
    for i in range(len(xs)):
        up = [Value(x + (h if j == i else 0.0)) for j, x in enumerate(xs)]
        dn = [Value(x - (h if j == i else 0.0)) for j, x in enumerate(xs)]
        num = (f(up).data - f(dn).data) / (2 * h)
        worst = max(worst, abs(vals[i].grad - num))
    return worst


def train_neuron(x, y, w=0.5, b=0.0, lr=1.0, steps=100):
    loss = None
    for _ in range(steps):
        W, B = Value(w), Value(b)
        d = (W * x + B).sigmoid() + (-y)
        L = d * d
        L.backward()
        w, b = w - lr * W.grad, b - lr * B.grad
        loss = L.data
    s = 1 / (1 + math.exp(-(w * x + b)))
    return w, b, (s - y) ** 2
