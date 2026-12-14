import random

def simulate_die(n, seed=0):
    if n <= 0: raise ValueError("n must be positive")
    rng=random.Random(seed)
    counts={face:0 for face in range(1,7)}
    for _ in range(n): counts[rng.randint(1,6)] += 1
    return counts,{face:counts[face]/n for face in counts}

def theoretical_die():
    return {face:1/6 for face in range(1,7)}
