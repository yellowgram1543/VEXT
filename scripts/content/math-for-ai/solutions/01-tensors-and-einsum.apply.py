# Reference solution for the A7.1 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import itertools
import numpy as np


def strides(shape):
    result = [1]
    for size in reversed(shape[1:]):
        result.append(result[-1] * size)
    return tuple(reversed(result)) if shape else ()


def flat_index(index, shape):
    return sum(i * s for i, s in zip(index, strides(shape)))


def broadcast_shape(a, b):
    result = []
    for x, y in itertools.zip_longest(reversed(a), reversed(b), fillvalue=1):
        if x != y and 1 not in (x, y):
            raise ValueError(f"{a} and {b} don't fit together")
        result.append(y if x == 1 else x)
    return tuple(reversed(result))


def sizes(formula, arrays):
    inputs, found = formula.split("->")[0].split(","), {}
    for letters, array in zip(inputs, arrays):
        if len(letters) != np.ndim(array):
            raise ValueError("wrong number of letters")
        for letter, size in zip(letters, np.shape(array)):
            if found.setdefault(letter, size) != size:
                raise ValueError(f"{letter} has two different sizes")
    return found


def my_einsum(formula, *arrays):
    inputs, output = formula.split("->")
    inputs, size = inputs.split(","), sizes(formula, arrays)
    letters = list(size)
    result = np.zeros([size[c] for c in output])
    for values in itertools.product(*(range(size[c]) for c in letters)):
        at = dict(zip(letters, values))
        term = 1.0
        for name, array in zip(inputs, arrays):
            term *= array[tuple(at[c] for c in name)]
        result[tuple(at[c] for c in output)] += term
    return result


def cost(formula, *shapes):
    size = {c: n for name, shape in zip(formula.split("->")[0].split(","), shapes) for c, n in zip(name, shape)}
    total = 1
    for n in size.values():
        total *= n
    return total


def best_chain(dims):
    n = len(dims) - 1
    best = {(i, i): 0 for i in range(n)}
    for length in range(1, n):
        for i in range(n - length):
            j = i + length
            best[i, j] = min(best[i, k] + best[k + 1, j] + dims[i] * dims[k + 1] * dims[j + 1] for k in range(i, j))
    return best[0, n - 1]
