# Reference solution for the A4.5 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import math


def numerical_jacobian(f, v, h=1e-5):
    m, n = len(f(v)), len(v)
    J = [[0.0] * n for _ in range(m)]
    for j in range(n):
        up, down = list(v), list(v)
        up[j] += h
        down[j] -= h
        fu, fd = f(up), f(down)
        for i in range(m):
            J[i][j] = (fu[i] - fd[i]) / (2 * h)
    return J


def det2(J):
    return J[0][0] * J[1][1] - J[0][1] * J[1][0]


def area_scale(f, v):
    return abs(det2(numerical_jacobian(f, v)))


def polygon_area(points):
    n = len(points)
    return abs(sum(points[i][0] * points[(i + 1) % n][1] - points[(i + 1) % n][0] * points[i][1] for i in range(n))) / 2


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def sigmoid_layer_jacobian(z):
    n = len(z)
    J = [[0.0] * n for _ in range(n)]
    for i in range(n):
        s = sigmoid(z[i])
        J[i][i] = s * (1 - s)
    return J


def transformed_density(p_x, a, b):
    return lambda y: p_x((y - b) / a) / abs(a)
