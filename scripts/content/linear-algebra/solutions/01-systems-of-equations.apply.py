# Reference solution for the A1.1 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np

FOODS = ['rice', 'dal', 'milk']
PER_100G = {
    'rice': [2.7, 28.0, 0.3],
    'dal':  [9.0, 20.0, 0.4],
    'milk': [3.4, 5.0, 3.3],
}

def make_system(per_100g, target):
    A = np.array([per_100g[f] for f in FOODS], dtype=float).T
    return A, np.array(target, dtype=float)

def solve_plan(A, b):
    return np.linalg.solve(A, b)

def is_valid_plan(A, b, x):
    x = np.asarray(x, dtype=float)
    return bool(np.allclose(A @ x, b) and (x >= -1e-12).all())
