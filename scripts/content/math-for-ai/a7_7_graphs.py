"""
Generates A7.7 "Graphs: Who Knows Whom" (in our own words).

Run from the repo root:
    python3 scripts/content/math-for-ai/a7_7_graphs.py
Check with scripts/content/verify_chapter.py.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from chapter_kit import *  # noqa: E402,F403

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODULE, SLUG = "math-for-ai", "07-graphs"

# ---------------------------------------------------------------------------
# Seven regulars: A, B, C are friends, and so are D, E, F. C knows D, and F knows G.
# ---------------------------------------------------------------------------
NAMES = "ABCDEFG"
EDGES = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5), (5, 6)]
A = np.zeros((7, 7))
for i, j in EDGES:
    A[i, j] = A[j, i] = 1
DEG = A.sum(1).astype(int)
assert DEG.tolist() == [2, 2, 3, 3, 2, 3, 1] and DEG.sum() == 16 and near((DEG ** 2).sum() / 16, 2.5, 1e-9) and near(16 / 7, 2.29, 0.01)
A2 = (A @ A).astype(int)
assert A2[0].tolist() == [2, 1, 1, 1, 0, 0, 0] and np.trace(A @ A @ A) / 6 == 2
L = np.diag(DEG) - A
VAL, VEC = np.linalg.eigh(L)
FIED = VEC[:, 1] * np.sign(VEC[0, 1])
print("Fiedler", VAL.round(2), FIED.round(2))
assert (FIED > 0).tolist() == [True] * 3 + [False] * 4

P3 = np.array([[1, -1, 0], [-1, 2, -1], [0, -1, 1]])
assert np.allclose(np.linalg.eigvalsh(P3), [0, 1, 3]) and (P3 @ [1, 0, -1]).tolist() == [1, 0, -1]
assert np.array([5, 4, 1]) @ P3 @ np.array([5, 4, 1]) == 10 and np.array([3, 1, 2]) @ P3 @ np.array([3, 1, 2]) == 5


def pagerank(links, d, rounds=300):
    n = len(links)
    p = np.ones(n) / n
    for _ in range(rounds):
        q = np.full(n, (1 - d) / n)
        for i, targets in enumerate(links):
            for j in targets:
                q[j] += d * p[i] / len(targets)
        p = q
    return p


assert np.allclose(pagerank([[1, 2], [2], [0]], 1), [0.4, 0.2, 0.4])
PR = pagerank([[1, 2], [2], [0], [2]], 0.85)
print("PageRank", PR.round(3))
assert np.allclose(PR.round(2), [0.37, 0.20, 0.39, 0.04]) and np.allclose(pagerank([[1], [0], [0]], 0.8).round(3), [0.481, 0.452, 0.067])

# ---------------------------------------------------------------------------
# Real experiments
# ---------------------------------------------------------------------------
r = np.random.default_rng(0)
angle = r.uniform(0, 2 * np.pi, 300)
radius = np.r_[np.ones(100), np.full(200, 2.5)]
RING = np.c_[radius * np.cos(angle), radius * np.sin(angle)] + 0.12 * r.normal(size=(300, 2))
lab = np.r_[np.zeros(100), np.ones(200)]
hit = lambda z: max((z == lab).mean(), (z != lab).mean())
km = KMeans(2, n_init=10, random_state=0).fit_predict(RING)
near8 = np.argsort(((RING[:, None] - RING[None]) ** 2).sum(-1), 1)[:, 1:9]
W = np.zeros((300, 300))
W[np.arange(300)[:, None], near8] = 1
W = np.maximum(W, W.T)
root = W.sum(1) ** -0.5
sp = KMeans(2, n_init=10, random_state=0).fit_predict(np.linalg.eigh(np.eye(300) - root[:, None] * W * root)[1][:, :2])
print("rings", hit(km), hit(sp))
assert near(hit(km), 0.52, 0.01) and hit(sp) == 1

ROUNDS = [0, 1, 2, 4, 8, 16, 32]


def community(seed, inside, outside, n=400):
    r = np.random.default_rng(seed)
    y = np.repeat([0, 1], n // 2)
    G = np.triu(r.random((n, n)) < np.where(y[:, None] == y, inside, outside), 1)
    G = (G | G.T) + np.eye(n)
    d = G.sum(1) ** -0.5
    G = d[:, None] * G * d
    H = r.normal(size=(n, 10))
    H[:, 0] += 0.5 * (2 * y - 1)
    train = np.zeros(n, bool)
    train[r.permutation(n)[:40]] = True
    out = []
    for k in range(33):
        if k in ROUNDS:
            models = (LogisticRegression(max_iter=2000), make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)))
            out.append([H.std(axis=0).mean()] + [m.fit(H[train], y[train]).score(H[~train], y[~train]) for m in models])
        H = G @ H
    return out


SPREAD, RAW, SCALED = np.mean([community(k, 0.04, 0.015) for k in range(20)], 0).T
print("rounds", SPREAD.round(3), RAW.round(3), SCALED.round(3))
assert near(SPREAD[0], 1, 0.02) and SPREAD[4] < 0.01 and RAW.argmax() == 2 and RAW[4] < 0.55
assert SCALED.argmax() == 4 and near(SCALED[4], 0.85, 0.01) and near(SCALED[5], 0.70, 0.01) and SCALED[6] < 0.52
pc = lambda v: f"{100 * v:.0f}%"
HOPS = [["difference between people"] + [f"{v:.2g}" if v < 0.01 else f"{v:.2f}" for v in SPREAD], ["correct, raw numbers"] + [pc(v) for v in RAW], ["correct, rescaled"] + [pc(v) for v in SCALED]]
tex = lambda v: f"{100 * v:.0f}" + chr(92) + "%"

_g = lambda label, value=0, mark=False: {"value": value, "label": str(label), "highlight": mark}
GRID = [[_g(" ")] + [_g(n) for n in NAMES]] + [[_g(NAMES[i])] + [_g(int(A[i, j]), 2 * int(A[i, j])) for j in range(7)] for i in range(7)]

POS = {"A": (60, 60), "B": (60, 200), "C": (170, 130), "D": (290, 130), "E": (390, 210), "F": (400, 60), "G": (510, 60)}
FRIENDS = {"layout": "manual", "viewBox": {"x": 0, "y": 0, "width": 570, "height": 260},
           "nodes": [{"id": k, "x": x, "y": y, "label": k, "type": "circle", "size": 54, "color": PURPLE if k in "ABC" else ORANGE} for k, (x, y) in POS.items()],
           "edges": [{"from": NAMES[i], "to": NAMES[j], "directed": False} for i, j in EDGES]}
WEB = {"layout": "manual", "viewBox": {"x": 0, "y": 0, "width": 560, "height": 280},
       "nodes": [{"id": k, "x": x, "y": y, "label": f"{k}: {v:.2f}", "type": "circle", "size": s, "color": c} for k, x, y, v, s, c in
                 (("A", 90, 70, PR[0], 86, PURPLE), ("B", 90, 220, PR[1], 66, BLUE), ("C", 300, 140, PR[2], 90, PURPLE), ("D", 480, 140, PR[3], 56, GREY))],
       "edges": [{"from": a, "to": b, "directed": True} for a, b in (("A", "B"), ("A", "C"), ("B", "C"), ("C", "A"), ("D", "C"))]}

TRACE = """a, b, c = 6, 0, 0
new_a = (a + b) / 2
new_b = (b + a + c) / 3
new_c = (c + b) / 2
a, b, c = new_a, new_b, new_c
new_c = (c + b) / 2"""

CODE_RANK = """import numpy as np
links = {'tea shop': ['bakery', 'town page'], 'bakery': ['town page'], 'town page': ['tea shop'], 'new blog': ['town page']}
names = list(links)
n = len(names)
share = np.zeros((n, n))                                      # row i: where does somebody go from site i?
for i, name in enumerate(names):
    for target in links[name]:
        share[i, names.index(target)] = 1 / len(links[name])

rank = np.ones(n) / n
for step in range(1, 41):
    rank = 0.15 / n + 0.85 * rank @ share                     # 85%: click a link. 15%: jump anywhere
    if step in (1, 2, 5, 40):
        print(f'after {step:>2} rounds:', rank.round(3))

rng = np.random.default_rng(0)                                # the same thing with a real wanderer
visits, here = np.zeros(n), 0
for _ in range(100_000):
    here = int(rng.integers(n)) if rng.random() < 0.15 else names.index(rng.choice(links[names[here]]))
    visits[here] += 1
print('a wanderer visits :', (visits / visits.sum()).round(3))
for i in np.argsort(-rank):
    print(f'  {names[i]:<10} {rank[i]:.2f}')"""

CODE_SPECTRAL = """import numpy as np
from sklearn.cluster import KMeans
rng = np.random.default_rng(0)
angle = rng.uniform(0, 2 * np.pi, 300)                        # a small ring inside a large one
radius = np.r_[np.ones(100), np.full(200, 2.5)]
X = np.c_[radius * np.cos(angle), radius * np.sin(angle)] + 0.12 * rng.normal(size=(300, 2))
truth = np.r_[np.zeros(100), np.ones(200)]
hit = lambda z: max((z == truth).mean(), (z != truth).mean())
print(f'k-means on the coordinates : {hit(KMeans(2, n_init=10, random_state=0).fit_predict(X)):.0%} correct')

distance = ((X[:, None] - X[None]) ** 2).sum(axis=-1)         # 1. each point makes friends with its 8 nearest ones
friends = np.argsort(distance, axis=1)[:, 1:9]
A = np.zeros((300, 300))
A[np.arange(300)[:, None], friends] = 1
A = np.maximum(A, A.T)
root = 1 / np.sqrt(A.sum(axis=1))                             # 2. the normalized Laplacian
L = np.eye(300) - root[:, None] * A * root
values, vectors = np.linalg.eigh(L)                           # 3. the calmest vectors on the graph
print('the smallest eigenvalues   :', np.abs(values[:4]).round(4), ' -> two zeros: two separate pieces')
print(f'k-means on the eigenvectors: {hit(KMeans(2, n_init=10, random_state=0).fit_predict(vectors[:, :2])):.0%} correct')"""

CODE_LIB = """import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
from sklearn.linear_model import LogisticRegression

edges = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5), (5, 6)]      # the seven regulars
i, j = np.array(edges).T
A = csr_matrix((np.ones(16), (np.r_[i, j], np.r_[j, i])), shape=(7, 7))       # stores only the 16 ones
print('steps from A to everybody:', shortest_path(A, unweighted=True)[0].astype(int), '| pieces:', connected_components(A)[0])

def village(seed, n=400):                                     # two groups, 10 weak clues per person, 40 known labels
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1], n // 2)
    G = np.triu(rng.random((n, n)) < np.where(y[:, None] == y, 0.04, 0.015), 1)
    H = rng.normal(size=(n, 10)); H[:, 0] += 0.5 * (2 * y - 1)
    known = np.zeros(n, bool); known[rng.permutation(n)[:40]] = True
    return (G | G.T).astype(float), H, y, known

def accuracy(seed, rounds, rescale):
    G, H, y, known = village(seed)
    G = G + np.eye(len(G)); root = 1 / np.sqrt(G.sum(axis=1)); G = root[:, None] * G * root
    for _ in range(rounds):
        H = G @ H                                             # message passing without weights: 'SGC'
    if rescale:
        H = H / H.std(axis=0)
    return LogisticRegression(max_iter=2000).fit(H[known], y[known]).score(H[~known], y[~known])

for rounds in (0, 1, 2, 4, 8, 16, 32):
    raw, scaled = (np.mean([accuracy(s, rounds, z) for s in range(10)]) for z in (False, True))
    print(f'{rounds:>2} rounds of asking friends: {raw:.0%} correct, rescaled {scaled:.0%}')"""

UNDERSTAND = [
    story("The Quickest Way to Spread News", r"""The stall will be closed on Thursday. "How do we tell everybody?" asks the helper. "Shall I run from house to house?"

"Tell Chitra and Firoz," says Meena.

"Only two people? We've got a lot more regulars than that!"

"Chitra tells it to Asha and Babu, and Dev as well. Firoz tells Esha, and he's the only one who ever talks to Gita." She's already pouring the next glass. "By tomorrow morning, everybody will know."

The niece has put down her pencil. In her notebook, there's a table for the regulars, with their age, their favourite tea, their usual time. "None of this is in my table," she says slowly. "Who knows *whom*."

"Of course not," says Meena. "You've written down the people. The village is what's *between* them." """),
    callout("u-map", "key-idea", "What this chapter is about", r"""
Friendships, roads, links between websites, atoms in a molecule: here the connections matter more than the things themselves. The tool for this is the graph, and with matrices, you can calculate with it. Five parts:

1. **Nodes and edges,** and how a graph becomes a matrix.
2. **Walks:** what the powers of this matrix tell you.
3. **PageRank:** who's important?
4. **The Laplacian:** where does a network fall into groups?
5. **Message passing:** how neural networks learn on graphs.

You need matrix multiplication (A1) and eigenvectors (A3.2). A good place for a break is after part 3."""),
    callout("u-graph", "definition", "Part 1: Nodes and edges", r"""
A **[[graph]]** consists of **nodes** (the things) and **edges** (the connections between them).

- **Undirected:** friendship. If A knows B, then B knows A.
- **Directed:** a link, a payment, *follows*. It has a direction.
- **Weighted:** each edge carries a number: kilometres, amount, strength.

The **[[degree]]** of a node is the number of its edges.

For calculating, you write the graph as a table: the **[[adjacency matrix]]** $A$. $A_{ij} = 1$ if an edge goes from $i$ to $j$, otherwise 0. For undirected graphs, it's symmetric. The sum of a row is the degree.

**Take care with large graphs:** a network with 3 billion people would have $9 \cdot 10^{18}$ cells, and nearly all of them 0. So in practice you store only the edges (*sparse matrix*, or a list of friends for each node)."""),
    viz("u-viz-friends", "The seven regulars: Asha, Babu, Chitra, Dev, Esha, Firoz, Gita", "graph", FRIENDS),
    viz("u-viz-adj", "The same as a matrix: 1 means that the two know each other", "grid", {"rows": 8, "cols": 8, "showLabels": True, "colorScale": {"min": 0, "max": 2, "startColor": "#ffffff", "endColor": "#D9A5E8"}, "cells": GRID}),
    worked("u-we-degree", "Reading the matrix", [
        ("The degrees", r"The sums of the rows: A 2, B 2, C 3, D 3, E 2, F 3, G 1."),
        ("The sum", r"$2 + 2 + 3 + 3 + 2 + 3 + 1 = 16$. There are 8 edges, and each one is counted at both of its ends: always *twice the number of edges*."),
        ("The mean", r"$\frac{16}{7} \approx 2.3$ friends per person."),
        ("Now ask about the friends", r"Go through all 16 ends of the edges, and ask: how many friends does the person at this end have? Somebody with 3 friends is asked 3 times: $\frac{2^2 + 2^2 + 3^2 + 3^2 + 2^2 + 3^2 + 1^2}{16} = \frac{40}{16} = 2.5$."),
        ("The surprise", r"$2.5 > 2.3$: *on average, your friends have more friends than you.* This holds in every network where not everybody has the same number.")],
        "It's called the friendship paradox. Anybody who vaccinates or informs randomly chosen friends of random people reaches the well-connected ones, without knowing the network."),

    callout("u-walks", "definition", "Part 2: Walks", r"""
What does it mean to multiply $A$ by itself?

$$(A^2)_{ij} = \sum_k A_{ik} A_{kj}$$

A term is only 1 if there's an edge from $i$ to $k$ *and* one from $k$ to $j$. So this counts **the ways from $i$ to $j$ in exactly two steps**. In general, $(A^k)_{ij}$ counts the **[[walks]]** with $k$ steps. (On a walk, you may visit nodes several times. If you don't, it's called a path.)

If you're looking for the *shortest* path, you don't need any powers, but **[[breadth-first search]]**: first all the friends of the starting point, then all their friends who haven't been visited yet, and so on, ring by ring. (With kilometres on the edges, it becomes *Dijkstra's algorithm*: always continue with the nearest node that's still open.)"""),
    worked("u-we-walks", "Two steps from Asha", [
        ("The row of A in A²", rf"$({', '.join(map(str, A2[0]))})$ for A, B, C, D, E, F, G."),
        ("To herself: 2", r"A–B–A and A–C–A. On the diagonal of $A^2$, you always find the degree."),
        ("To Babu: 1", r"A–C–B. So A and B have *one common friend*."),
        ("To Dev: 1", r"A–C–D. They don't know each other yet: \"People you may know\" is, at heart, a large number in $A^2$ with a 0 in $A$."),
        ("Triangles", r"A walk with 3 steps back to yourself is a triangle. The sum of the diagonal of $A^3$ is 12, and each triangle is counted 6 times (3 starting points, 2 directions): $\frac{12}{6} = 2$. ABC and DEF ✓.")],
        "Many triangles are a sign of real friendships. Bought followers hardly have any."),
    quick("u-qc-walk", "Anita has 5 friends. How large is the entry on the diagonal of A² that belongs to her?", "5", r"To each friend and back again: 5 walks with two steps."),

    callout("u-pagerank", "definition", "Part 3: PageRank", r"""
Who's important? Counting the incoming links isn't enough: anybody can create a thousand empty websites that link to his own.

The idea that made Google large in 1998: *a site is important if important sites link to it.* That sounds like a circle. But imagine somebody who clicks at random:

- With a probability of 85%, they click on one of the links of the page.
- With 15%, they get bored, and jump to any page at all.

**[[PageRank]]** is the share of time that this wanderer spends on each page:

$$\text{rank}_j = \frac{1 - d}{n} + d \sum_{i \to j} \frac{\text{rank}_i}{\text{number of links of } i}, \quad d = 0.85$$

You start with equal shares, and repeat the formula until nothing changes any more. In the language of A3: you're looking for the *eigenvector* with the eigenvalue 1, and this procedure is the power iteration.

**What's the jump for?** Without it, the wanderer would get stuck in dead ends, and in small groups that only link to each other."""),
    worked("u-we-rank", "Three pages by hand, without jumps", [
        ("The links", r"A links to B and C. B links to C. C links to A."),
        ("Three equations", r"$a = c$ (only C links to A, with all its weight). $b = \frac a2$. $c = \frac a2 + b$."),
        ("Solve", r"$c = \frac a2 + \frac a2 = a$ ✓. Together, $a + \frac a2 + a = 1$, so $a = 0.4$."),
        ("The result", r"A $0.4$, B $0.2$, C $0.4$."),
        ("Notice", r"A has only *one* incoming link, and C has two. Even so, they're equally important, because A's one link comes from an important page that doesn't share its vote with anybody.")],
        "Every page hands out its whole rank, in equal parts, and gets back what it's given."),
    viz("u-viz-web", "With a fourth page and jumps (d = 0.85)", "graph", WEB),
    fill("u-fill-rank", "Your turn: one round of PageRank", [
        r"The four pages from the picture. All start with $0.25$. $d = 0.8$ (easier to calculate).",
        (r"What each page gets from the jumps: $\frac{1 - 0.8}{4} = \;?$", "0.05"),
        (r"Nobody links to D. Its new rank: $\;?$", "0.05"),
        (r"B gets half of A: $0.05 + 0.8 \cdot \frac{0.25}{2} = \;?$", "0.15"),
        (r"C gets half of A, and all of B and D: $0.05 + 0.8 \cdot (0.125 + 0.25 + 0.25) = \;?$", "0.55"),
        (r"A gets all of C: $\;?$", "0.25")],
        r"The sum: $0.25 + 0.15 + 0.55 + 0.05 = 1$ ✓. Nothing gets lost. Now you'd continue with these numbers."),

    callout("u-laplacian", "definition", "Part 4: The Laplacian", r"""
Put a number on each node: a temperature, an opinion, a height. How *calm* is this distribution? Do neighbours have similar values?

The **[[graph Laplacian]]** answers this: $L = D - A$ ($D$: the degrees on the diagonal).

$$f^\top L f = \sum_{\text{edges } i - j} (f_i - f_j)^2$$

Add up the squared differences across all edges. That's all. If all the values are equal, you get 0.

**And now comes the trick.** Look for the *calmest* distribution that isn't the same everywhere. It must change somewhere, but each change costs something, for each edge it crosses. So it changes *where there are the fewest edges*: at the bridge between two groups!

This distribution is the eigenvector of the second-smallest eigenvalue (the *Fiedler vector*). The signs of its entries tell you which group somebody belongs to. (And the number of eigenvalues that are 0 is the number of separate pieces.)"""),
    worked("u-we-lap", "Three nodes in a row, a – b – c", [
        ("Matrix", r"$L = \begin{pmatrix} 1 & -1 & 0 \\ -1 & 2 & -1 \\ 0 & -1 & 1 \end{pmatrix}$. Each row has the sum 0."),
        ("Unrest", r"For $f = (5, 4, 1)$: $(5 - 4)^2 + (4 - 1)^2 = 1 + 9 = 10$."),
        ("The calmest one", r"$(1, 1, 1)$: $L f = 0$. Eigenvalue 0, as always."),
        ("The second-calmest one", r"$(1, 0, -1)$: $L f = (1, 0, -1)$. Eigenvalue 1."),
        ("The most restless one", r"$(1, -2, 1)$: $L f = (3, -6, 3)$. Eigenvalue 3.")],
        "Constant, half a swing, a full swing: these are the waves of the graph. On a ring, you'd get exactly the Fourier waves (A7.6)."),
    worked("u-we-fiedler", "Where does the village fall apart?", [
        ("The calculation", rf"The second-smallest eigenvalue of the seven regulars is ${VAL[1]:.2f}$. The vector belonging to it:"),
        ("The numbers", ", ".join(f"{n} ${v:.2f}$" for n, v in zip(NAMES, FIED)) + "."),
        ("The signs", r"Plus: A, B, C. Minus: D, E, F, G. The border runs through the edge C–D, and it's only *one* edge."),
        ("The size", r"C and D have the smallest values: they're the mediators. G is furthest away from everything."),
        ("Nobody has told it", r"Not a single coordinate, no labels. Only: who knows whom.")],
        "A small second eigenvalue means that there's a bottleneck. If it's 0, the graph is already in two pieces."),
    callout("u-spectral", "definition", "Spectral clustering", r"""
This also works for ordinary data, without any graph! **[[Spectral clustering]]:**

1. *Make a graph out of it:* connect each point with its (say) 8 nearest neighbours.
2. Calculate the Laplacian, and take the $k$ calmest eigenvectors.
3. They're the new coordinates of each point. Run k-means on them (B5.1).

The purpose: k-means is looking for round heaps. The graph, on the other hand, only knows *neighbourhood*. Two points at opposite ends of a ring are far apart in space, but connected by a chain of friends."""),
    viz("u-viz-rings", "A ring inside a ring: colours by spectral clustering", "geometry", {
        "gridSize": 3, "xAxisLabel": "x", "yAxisLabel": "y",
        "points": [{"x": round(float(x), 2), "y": round(float(y), 2), "color": PURPLE if c == sp[0] else ORANGE, "radius": 3} for (x, y), c in list(zip(RING, sp))[::2]]}),
    compare("u-table-ring", "300 points in two rings", ["Procedure", "Correct"], [["k-means on the coordinates", pc(hit(km))], ["the same k-means on the two calmest eigenvectors", pc(hit(sp))]]),
    counter("u-counter", "Two dots on the picture",
        "If two nodes are drawn close together, they have something to do with each other.",
        "A graph has no positions. The picture is only ONE of infinitely many ways to draw it, and a layout programme chooses it according to its own rules. Only the edges count. Before you say in a presentation 'you can see two clusters here', calculate it: how many edges run within the groups, and how many between them? With a random network, some layouts also show pretty clusters."),

    callout("u-gnn", "definition", "Part 5: Message passing", r"""
How do you use the graph for *predictions*? For example: is this account fake? Its own properties say a little. Its neighbours say much more.

**[[Message passing]]**, in each layer:

1. **Collect:** each node gets the vectors of its neighbours (and keeps its own one).
2. **Combine:** take the mean (or the sum).
3. **Transform:** multiply by a learned matrix $W$, then ReLU.

As a formula (GCN, 2017), with $\tilde A = A + I$ (everybody is also their own friend) and its degrees $\tilde D$:

$$H' = \text{ReLU}\bigl( \tilde D^{-1/2} \tilde A \, \tilde D^{-1/2} \, H \, W \bigr)$$

$H$ contains one row for each node, and $W$ is *the same for all nodes*. So the network can deal with graphs of any size, and with new nodes too. This is a **graph neural network** (GNN).

After one layer, you know your friends. After two, the friends of your friends. After $k$ layers, everything within $k$ steps."""),
    worked("u-we-gnn", "Two rounds by hand (with the mean)", [
        ("The start", r"The row a – b – c with the values $6, 0, 0$. Only a knows the news."),
        ("Round 1: a", r"The mean of herself and b: $\frac{6 + 0}{2} = 3$."),
        ("Round 1: b and c", r"b: $\frac{0 + 6 + 0}{3} = 2$. c: $\frac{0 + 0}{2} = 0$. The news hasn't reached c yet."),
        ("Round 2", r"a: $\frac{3 + 2}{2} = 2.5$. b: $\frac{2 + 3 + 0}{3} = 1.67$. c: $\frac{0 + 2}{2} = 1$. Now c has heard of it as well."),
        ("And after 100 rounds?", r"All have the same number (about $1.7$). The news has reached everybody, but nobody knows any more *who* it came from.")],
        "The last line is the most important weakness of these networks. It's called oversmoothing."),
    predict("u-prediction-deep", "400 people in two groups. Everybody has 10 weak clues, and for 40, we know the group. Asking friends for a few rounds raises the accuracy a lot. What happens after 32 rounds?", ["It gets better and better", "It stays at the best value", "It's no better than guessing", "The numbers become infinitely large"], 2,
        "After so many rounds, everybody has nearly the same mixture. The differences by which one could have recognized the groups have been averaged away."),
    compare("u-table-hops", "Rounds of asking friends, then a logistic regression (20 repetitions)", ["Rounds"] + [str(k) for k in ROUNDS], HOPS),
    viz("u-viz-hops", "The last row as a picture: accuracy (%) after rescaling", "distribution", {"labels": [str(k) for k in ROUNDS], "values": [round(100 * float(v)) for v in SCALED], "xAxisLabel": "rounds of asking friends", "yAxisLabel": "% correct"}),
    worked("u-we-hops", "Reading the table", [
        ("Without a graph", rf"${tex(SCALED[0])}$. The clues are weak, and 40 examples aren't much."),
        ("Two rounds", rf"${tex(SCALED[2])}$. The mean over about 11 friends and their friends removes the noise, and most friends are from the same group."),
        ("The first problem: tiny differences", rf"After 8 rounds, people only differ by ${SPREAD[4]:.3f}$ instead of $1$. A model that gets these numbers as they are sees nothing any more: ${tex(RAW[4])}$, pure guessing."),
        ("A remedy", rf"Bring each column back to the spread 1. Then even 8 rounds are fine: ${tex(SCALED[4])}$. The information was still there, only very small. (That's what normalization layers are for, C2.)"),
        ("The second problem: the information itself", rf"After 16 rounds, it's ${tex(SCALED[5])}$, and after 32, ${tex(SCALED[6])}$, in spite of the rescaling. Now all that's left is how many friends somebody has, and this says nothing about the group."),
        ("The consequence", r"Most GNNs in practice have only 2 or 3 layers, and not 50 like networks for images. If you want more, you need extra tools: normalization, residual connections (Part C), or adding the original clues again in each round.")],
        "Note that there was no learned matrix here at all: averaging and a logistic regression. This is often a surprisingly strong baseline."),
    compare("u-table", "Everything at a glance", ["Question", "Tool", "In Python"], [
        ["how do you get from A to B?", "breadth-first search, Dijkstra", "scipy.sparse.csgraph.shortest_path"], ["who's important?", "degree, PageRank", "networkx.pagerank"], ["which groups are there?", "Laplacian, spectral clustering", "sklearn SpectralClustering"], ["what does a node belong to?", "message passing, GNN", "PyTorch Geometric, DGL"], ["who fits together?", "common friends, link prediction", "A @ A, or a GNN"]]),
    pitfall("u-pitfall-split", "We've divided the nodes at random into training and test. The accuracy is 97%, so we're ready to go live.",
        "In a graph, the rows aren't independent. Test nodes sit right next to training nodes, and through message passing, they've exchanged information. If the task is to judge *new* accounts in future, you must test in this way: train with the graph up to June, and test with nodes that only appeared in July. For link prediction: the edges that you want to predict must be *removed* from the graph beforehand. Otherwise, the answer is in the input."),
    pitfall("u-pitfall-alike", "We know who's connected with whom, so a graph network is always better.",
        "The averaging helps if *neighbours are similar* (homophily). Friends often like the same things. But fraudsters link to honest customers, and in a sentence, an adjective stands next to a noun. There, the mean over the neighbours can even do harm. So always compare with a model that doesn't know the graph. And count: what share of the edges connects nodes with the same label?"),
    deeper("u-deeper", "Attention is a graph, and what GNNs can't see", r"""
**A transformer is a GNN.** In self-attention (Part D), each word collects vectors from all the others, weighted, and transforms them. That's message passing on a *complete* graph, where the weights of the edges are recalculated each time. The other way round, *graph attention networks* (GAT) learn weights for the edges of a given graph. This view also explains why transformers need residual connections: otherwise, they'd be smoothed as well.

**The Laplacian as a filter.** The eigenvectors $u_k$ of $L$ are the waves of the graph, and the eigenvalues are their frequencies. $U^\top f$ is the *graph Fourier transform*. A graph convolution multiplies each frequency by a factor. The layer from above multiplies by about $1 - \lambda$ each time: a low-pass filter. After $k$ layers, it's $(1 - \lambda)^k$, and only $\lambda = 0$ remains. That's the entire proof of oversmoothing.

**What message passing can't see.** Take a hexagon, and next to it, two separate triangles. In both cases, there are 6 nodes, and each has exactly 2 neighbours. If all start with the same value, every node receives the same messages in every round: a GNN can *never* distinguish the two. (Exactly the same limit as the Weisfeiler–Leman test from 1968.) For chemists, that's bad: rings are important! Remedies: count rings or triangles beforehand and add them as a feature, or give each node the first eigenvectors of $L$ as a *positional encoding*. This is the same idea as with the transformer.

**Sum or mean?** The mean can't distinguish between 2 and 200 equal neighbours. The sum can. The *GIN* network uses the sum for this reason. The mean is calmer when the degrees are very different. 

**Large graphs.** Two layers with 100 friends each: 10,000 nodes for a single prediction. After three, it's a million. *GraphSAGE* therefore draws only a sample per layer, for example 25 and then 10 neighbours: at most 250 instead of 10,000."""),
    case_study(r"""**Arrival times.** Google Maps divides the roads into segments, and connects neighbouring ones. A graph network learns how a traffic jam wanders from one segment to the next. According to DeepMind, this reduced badly wrong arrival times by up to 50% in some cities.

**A new antibiotic.** A molecule *is* a graph: atoms and bonds. In 2020, researchers at MIT trained a network with message passing with about 2,300 molecules, and had it search through collections of existing substances. It found *halicin*, which kills bacteria in an unusual way. No chemist had had it on the list.

**Pinterest** recommends pictures with a graph of 3 billion nodes (pictures and boards) and 18 billion edges. Pictures that are on the same boards become similar vectors, even if they look completely different: a garden fence and a flower bed.

**Fraud.** A single account looks harmless. But 30 accounts that share the same 3 phones and the same bank account? In the table, you never see that. In the graph, it's a star. Many banks begin with quite simple graph features: number of accounts per device, distance to the nearest known fraudster, PageRank starting from known cases. They go into the usual gradient boosting (B4.3). That's often 90% of the benefit, without any graph network."""),
    summary(["A graph consists of nodes and edges. As a matrix: 1 where there's an edge.",
             "The powers of the matrix count walks, and breadth-first search finds the shortest ones.",
             "PageRank: important is what important pages link to. It's the time a random wanderer spends there.",
             "The Laplacian measures how much neighbours differ. Its second eigenvector finds the bottleneck.",
             "Spectral clustering: connect neighbours, calculate eigenvectors, then k-means.",
             "Message passing: collect from the neighbours, average, transform. The same weights for all nodes.",
             "Too many rounds make everybody the same. Two or three layers are usual.",
             "Edges only help if neighbours are similar. Always compare with a model without the graph."],
            [r"(A^k)_{ij} = \text{walks with } k \text{ steps}", r"f^\top L f = \sum_{i - j} (f_i - f_j)^2", r"H' = \sigma(\hat A H W)"]),
]

REINFORCE = ([
    trace_block("r-trace", "One round of asking friends", TRACE, ["Three people in a row: a knows b, b knows c. Only a knows something.", "All the new values are calculated from the OLD ones. a: herself and b.", "b: herself, a and c.", "c: herself and b. The news hasn't arrived yet.", "Only now does everybody take over their new value.", "In the second round, the news reaches c."], [(1, "new_a"), (2, "new_b"), (5, "new_c")]),
    runnable("r-code-rank", "PageRank, and a wanderer who confirms it", CODE_RANK),
    runnable("r-code-spectral", "The ring inside the ring", CODE_SPECTRAL, ("numpy", "scikit-learn")),
    runnable("r-code-lib", "The way you'd do it at work: sparse matrices, and a strong baseline", CODE_LIB, ("numpy", "scipy", "scikit-learn")),
    spot("Find the flaw", [r"An undirected graph has 5 nodes with the degrees $1, 2, 2, 3, 2$.", r"The sum of the degrees is 10, so there are 5 edges.",
        r"The entry $(A^2)_{12} = 3$ means that node 1 and node 2 are directly connected by 3 edges.", r"On the diagonal of $A^2$ are the numbers $1, 2, 2, 3, 2$."], 2,
        r"$A^2$ counts walks with *two* steps. 3 would mean: they have 3 common friends. Whether they're directly connected is in $A$, not in $A^2$. (And here, 3 is impossible anyway: node 1 has only one friend.)"),
    matching("Which tool?", [("Fewest changes of train between two cities", "Breadth-first search"), ("Most influential article in a network of citations", "PageRank"), ("Find groups in a network without labels", "Eigenvectors of the Laplacian"), ("Predict whether a molecule is poisonous", "A graph neural network"), ("Suggest new friends, quickly and simply", "Large numbers in A² where A is 0")],
        "Always start with the simplest tool that answers the question."),
    cards([("What's in the adjacency matrix?", "A 1 at (i, j) if there's an edge from i to j."), ("What does (Aᵏ)ᵢⱼ count?", "The walks from i to j with exactly k steps."), ("What's PageRank, in one picture?", "The share of time that somebody who clicks at random spends on a page."), ("What's the random jump for?", "So that nobody gets stuck in dead ends or closed groups."),
           ("What does fᵀLf measure?", "The sum of the squared differences across all edges."), ("What does the second eigenvector of L show?", "Where the graph is easiest to cut into two groups."), ("What happens in one GNN layer?", "Collect from the neighbours, average, multiply by shared weights, ReLU."), ("What's oversmoothing?", "After many layers, all the nodes have nearly the same vector.")]),
    explain("In 3–5 sentences, explain to a friend how a search engine knows which websites are important, without understanding a single word on them.", "Imagine somebody who does nothing all day but click on links at random. From time to time, they get bored, and start again on any page at all. On some pages, they end up again and again, because many others link there, and above all because pages that are often visited themselves link there. The share of time they spend on a page is its importance. So a link from a well-known newspaper counts for more than a thousand links from pages that nobody ever visits.",
            ["Somebody clicks at random", "Sometimes they jump anywhere", "Importance = share of the time spent there", "Links from important pages count for more"]),
], practices([
    ("calculator", r"Four people sit in a circle: 1–2, 2–3, 3–4, 4–1. Write down $A$ and calculate $A^2$. What does the 2 at position $(1, 3)$ mean? Then calculate the unrest $f^\top L f$ for $f = (1, 1, -1, -1)$ and for $f = (1, -1, 1, -1)$. Which one is calmer, and why?",
     r"""$$A = \begin{pmatrix} 0&1&0&1\\1&0&1&0\\0&1&0&1\\1&0&1&0 \end{pmatrix}, \qquad A^2 = \begin{pmatrix} 2&0&2&0\\0&2&0&2\\2&0&2&0\\0&2&0&2 \end{pmatrix}$$

**The 2 at $(1, 3)$:** there are two walks with two steps from 1 to 3: 1–2–3 and 1–4–3. So the two have two common friends, but don't know each other.

**The zeros** are interesting, too: in two steps, you never get to a direct neighbour. With an even number of steps, you always land on *your* side. (Such a graph is called *bipartite*.)

**Unrest** (sum over the 4 edges):

- $f = (1, 1, -1, -1)$: edge 1–2: $0$. 2–3: $(1 + 1)^2 = 4$. 3–4: $0$. 4–1: $4$. Together **8**.
- $f = (1, -1, 1, -1)$: each edge $4$. Together **16**.

The first one is calmer: it only crosses the border twice. The second one changes at every edge. These are also eigenvectors, with $\frac{8}{4} = 2$ and $\frac{16}{4} = 4$ as eigenvalues. They're the slow and the fastest wave on a ring with 4 places, exactly as in A7.6."""),
    ("calculator", r"Three pages: A links to B, B links to A, and C links to A. Calculate the exact PageRank with $d = 0.8$ by solving the equations. What would happen if A linked to C as well? Estimate first who gains and who loses.",
     r"""**The equations** ($\frac{1 - d}{n} = \frac{0.2}{3} = 0.0667$):

- $c = 0.0667$ (nobody links to C).
- $b = 0.0667 + 0.8a$.
- $a = 0.0667 + 0.8b + 0.8c = 0.0667 + 0.8b + 0.0533 = 0.12 + 0.8b$.

Substitute: $a = 0.12 + 0.8(0.0667 + 0.8a) = 0.1733 + 0.64a$, so $a = \frac{0.1733}{0.36} = 0.481$.

Then $b = 0.0667 + 0.385 = 0.452$. Sum: $0.481 + 0.452 + 0.067 = 1$ ✓.

**If A also links to C:** A now shares its vote between B and C. So *C gains a lot, and B loses*. And A? C passes everything it receives back to A, just like B. So nothing is lost for A.

Calculated: $b = c = 0.0667 + 0.4a$, and $a = 0.0667 + 0.8(b + c) = 0.0667 + 0.1067 + 0.64a$. So again $a = 0.481$, and $b = c = 0.259$.

**The lesson:** with a link, you don't give away your *own* rank. You only decide who your vote goes to."""),
    ("help", "An online shop discovers that a competitor ranks far above it in a small product search engine that uses PageRank. The competitor has created 500 pages without content that all link to its shop. Why does this work, in spite of the damping? What would you change in the algorithm?",
     r"""**Why it works:** each page, even an empty one, gets the base amount $\frac{1 - d}{n}$ from the random jumps. An empty page that only has one link passes on 85% of it. 500 of them: $500 \cdot 0.85 \cdot \frac{0.15}{n}$. In a small network with, say, $n = 10{,}000$ pages, that's as much as 64 times the base amount. Even better for the cheat: let the shop link back to the 500 pages. Then the rank goes round in circles, and hardly any of it leaks out.

This is called a *link farm*, and that's exactly how people cheated around the year 2000.

**What do you change?**

1. **Don't jump anywhere, but only to trusted pages.** Let the random jump lead to, say, 200 pages checked by hand. The 500 empty pages then get no base amount at all: nobody trustworthy links to them, so they have the rank 0, and pass on 0. (*Personalized PageRank*, or TrustRank.) That's the most effective measure.
2. **Look at the shape.** Real pages have incoming links from different groups, and triangles. A farm is a star with no connections to the rest. The number of triangles or the size of the edge towards the outside gives it away.
3. **Count several pages of the same owner only once.** 500 pages on the same server, created on the same day: one vote.

**And in general:** as soon as a number is worth money, people work on the number instead of on the thing itself (*Goodhart's law*). So today, PageRank is only one of hundreds of signals for Google."""),
    ("help", "A colleague builds a graph network with 8 layers for finding fake accounts. Accuracy: 90%. Without the graph, a gradient boosting achieves 93%. \"Then graphs are useless for us,\" he says. What do you check, in which order?",
     r"""**1. What does 90% mean?** If 8% of the accounts are fake, then *always say real* already has 92%! So both numbers are possibly worthless. First take the area under the precision–recall curve, or: how many fakes do we find among the 1,000 most suspicious ones? (B1.6)

**2. Eight layers are too many.** After 8 rounds, everybody has been mixed with everybody else, especially in a social network, where you reach almost everyone in 4 to 6 steps. Try 1, 2 and 3. And look at how much the vectors of two accounts still differ: if it's hardly anything, rescaling or a residual connection helps. This is a frequent cause, and checking it costs five minutes.

**3. Are neighbours similar at all?** Count: what share of the edges of a fake account goes to other fakes? With friend requests, often hardly any: fakes write to *real* people! The mean over the neighbours then makes them *look* real. That does harm.

**4. Is it the right graph?** Perhaps not "is friends with", but: *the same device, the same IP address, created in the same minute, the same profile picture*. In *these* edges, fakes stick together like glue. Choosing the edges is often more important than choosing the network.

**5. Keep one's own properties separate from those of the neighbours.** Don't average them together, but put them next to each other: *me* and *the mean of my friends*. Then the network can learn that a difference between the two is suspicious.

**6. The combination.** Calculate simple features from the graph (number of accounts per device, triangles, distance to the nearest known fake), and add them to the gradient boosting that already works. I'd bet that this beats both, and it can go live next week.

**Point 4 is the one that good people think of first**, and beginners last."""),
    ("help", "**An open problem. There's no recipe this time.** In a district with 3,000 farmers, a new irrigation method is to be introduced that saves 40% of the water. There's money to train 30 farmers. The hope is that the others will copy it from their neighbours. Which 30 do you choose? Nobody knows who talks to whom. How do you get hold of the network, what do you calculate, and how do you find out in the end whether your choice was better than one by lot?",
     r"""There isn't only one right answer. A good plan contains these thoughts:

**1. Do you need the whole network?** Asking 3,000 people about their friends is expensive. Cheap substitutes:

- *Ask about it directly:* "If something about farming should become known here, who would you tell it to?" Ask 5 people per village at random. Studies from India have shown that villagers know this astonishingly well.
- *Use the friendship paradox:* choose 100 farmers at random, and let each name one friend from whom they get advice. Those who are named are better connected on average.
- *Substitute edges:* neighbouring fields, the same water channel, the same cooperative.

**2. How does something like this spread?** A rumour jumps over after one contact. A *new method that costs money* doesn't: most people wait until two or three acquaintances have success with it. That changes the choice completely! With rumours, you spread the 30 as widely as possible. With methods that need courage, you train *several who know each other* in the same place, so that a neighbour sees it more than once.

**3. Not simply the 30 with the most friends.** They probably all know each other, and reach the same people. Better go step by step: choose the one who reaches the most *new* people, then the next one, and so on. (This greedy procedure is provably not much worse than the best choice.) And spread over all the villages; otherwise 20 villages go away empty-handed.

**4. Who gets forgotten?** The best-connected ones are often the richer ones, men, with large fields. If only they are trained, women and small farmers may never hear of it, or they think: *that's only for the rich.* So fix a minimum share beforehand.

**5. How do you find out whether it has helped?** By *villages*, not by farmers, because within a village, everybody influences everybody. Say 60 villages, drawn by lot: in 30, the trained ones are chosen by the network, in 30 by lot, with 15 trainees for each group in total (or better, more money). Measure after one and two seasons: how many use the method? With so few villages, only a large difference is recognizable (A7.4): work this out beforehand.

**6. The simplest comparison.** Would the money perhaps have more effect if you gave 300 farmers a discount on the pipes? Networks are exciting, but perhaps the price is the problem, and not a lack of knowledge.

Point 2 is the one that decides. And ask the 30 themselves first: *what would have to happen for you to copy this from a neighbour?*"""),
]))

PRACTICE = (maths([
    (r"An undirected graph has 5 nodes and 6 edges. What's the sum of all the degrees?", "12", 0.001, r"By the handshaking lemma, every undirected edge contributes to the degree of both its endpoints: $\sum_v \deg(v) = 2|E|$."),
    (r"6 people, and everybody knows everybody. How many edges are there?", "15", 0.001, r"In a complete graph $K_n$, count the unordered pairs of distinct vertices: $\binom{n}{2} = \frac{n(n - 1)}{2}$."),
    (r"A star: one node in the middle, 5 around it. How many walks with 2 steps lead from the middle back to the middle?", "5", 0.001, r"Each 2-step closed walk leaves the centre to one neighbour and returns immediately — equal to the centre's degree."),
    (r"A page has the rank $0.3$ and 3 links. $d = 0.8$. How much does it pass on to each of them?", "0.08", 0.0005, r"With damping factor $d$, a page splits $d \cdot \text{rank}$ equally across all of its outgoing links."),
    (r"50 pages, $d = 0.85$. What does each page get at least?", "0.003", 0.0001, r"The teleportation term distributes the remaining $(1 - d)$ probability mass uniformly across all $N$ pages."),
    (r"The row a – b – c with $f = (3, 1, 2)$. What's $f^\top L f$?", "5", 0.001, r"Use the Laplacian quadratic form: $f^\top L f = \sum_{(u,v) \in E} (f_u - f_v)^2$, summing squared differences across every edge."),
    (r"A Laplacian has the eigenvalue 0 exactly 3 times. Into how many separate pieces does the graph fall?", "3", 0.001, r"The multiplicity of eigenvalue $0$ of the graph Laplacian equals the number of connected components."),
    (r"A node has the value 2, and its three neighbours have 4, 6 and 8. New value (mean including itself)?", "5", 0.001, r"With self-loops included, average the node's own value together with all of its neighbours' values."),
    (r"A GNN looks at 10 neighbours per layer (sampled). How many nodes in the outermost ring does one prediction need at most with 3 layers?", "1000", 0.5, r"At each GNN layer the receptive field multiplies by the fan-out $k$, so $L$ layers reach up to $k^L$ boundary nodes."),
]), coding([
    ("Write `degrees(edges)`: from a list of undirected edges such as `[('a', 'b'), ('b', 'c')]`, make a dictionary with the number of friends of each person.",
     "def degrees(edges):\n    # TODO\n    pass\n\nprint(degrees([('a', 'b'), ('b', 'c')]))",
     "def degrees(edges):\n    result = {}\n    for a, b in edges:\n        result[a] = result.get(a, 0) + 1\n        result[b] = result.get(b, 0) + 1\n    return result\n\nprint(degrees([('a', 'b'), ('b', 'c')]))",
     "assert degrees([('a', 'b')]) is not None, 'nothing is returned yet'\nassert degrees([('a', 'b'), ('b', 'c')]) == {'a': 1, 'b': 2, 'c': 1}\nassert degrees([]) == {}\n_d = degrees([('x', 'y'), ('y', 'z'), ('z', 'x'), ('z', 'w')])\nassert _d == {'x': 2, 'y': 2, 'z': 3, 'w': 1} and sum(_d.values()) == 8",
     ["Each edge counts for both ends.", "`result.get(a, 0) + 1`"]),
    ("Write `steps(friends, start, goal)`: the smallest number of steps from `start` to `goal`, with breadth-first search. `friends` is a dictionary `{person: [friends]}`. If there's no way, return `-1`.",
     "def steps(friends, start, goal):\n    # TODO\n    pass\n\nprint(steps({'a': ['b'], 'b': ['a', 'c'], 'c': ['b']}, 'a', 'c'))",
     "def steps(friends, start, goal):\n    seen = {start: 0}\n    queue = [start]\n    while queue:\n        person = queue.pop(0)\n        if person == goal:\n            return seen[person]\n        for other in friends.get(person, []):\n            if other not in seen:\n                seen[other] = seen[person] + 1\n                queue.append(other)\n    return -1\n\nprint(steps({'a': ['b'], 'b': ['a', 'c'], 'c': ['b']}, 'a', 'c'))",
     "_f = {'a': ['b', 'c'], 'b': ['a', 'c'], 'c': ['a', 'b', 'd'], 'd': ['c', 'e', 'f'], 'e': ['d', 'f'], 'f': ['d', 'e', 'g'], 'g': ['f'], 'z': []}\nassert steps(_f, 'a', 'g') is not None, 'nothing is returned yet'\nassert steps(_f, 'a', 'g') == 4\nassert steps(_f, 'a', 'a') == 0\nassert steps(_f, 'b', 'c') == 1 and steps(_f, 'e', 'a') == 3\nassert steps(_f, 'a', 'z') == -1, 'no way'",
     ["A queue: take from the front, append at the back.", "Remember for everybody you've seen how many steps it took."]),
    ("Write `suggest(friends, person)`: a list of the people that `person` doesn't know yet, but with whom there's at least one common friend. The ones with the most common friends first, and in alphabetical order if equal.",
     "def suggest(friends, person):\n    # TODO\n    pass\n\nprint(suggest({'a': ['b'], 'b': ['a', 'c'], 'c': ['b']}, 'a'))",
     "def suggest(friends, person):\n    count = {}\n    for friend in friends[person]:\n        for other in friends[friend]:\n            if other != person and other not in friends[person]:\n                count[other] = count.get(other, 0) + 1\n    return sorted(count, key=lambda other: (-count[other], other))\n\nprint(suggest({'a': ['b'], 'b': ['a', 'c'], 'c': ['b']}, 'a'))",
     "assert suggest({'a': ['b'], 'b': ['a', 'c'], 'c': ['b']}, 'a') is not None, 'nothing is returned yet'\nassert suggest({'a': ['b'], 'b': ['a', 'c'], 'c': ['b']}, 'a') == ['c']\n_f = {'a': ['b', 'c'], 'b': ['a', 'd', 'e', 'c'], 'c': ['a', 'd', 'b', 'k'], 'd': ['b', 'c'], 'e': ['b'], 'k': ['c']}\nassert suggest(_f, 'a') == ['d', 'e', 'k'], 'two common friends come first'\nassert suggest({'x': []}, 'x') == []",
     ["Go through the friends of the friends, and count.", "This is one row of $A^2$, without the diagonal and without the existing friends."]),
]), concepts([
    ("Why does a graph network with many layers often become worse?", ["The gradients become too large", "It runs out of memory", "All the nodes gradually get the same vector, because it averages again and again", "Because of too few edges"], 2, "In the experiment, rescaling helped for up to 8 rounds. After 32, nothing was left except the number of friends."),
    ("What does the second-smallest eigenvalue of the Laplacian say if it's nearly 0?", ["The graph almost falls into two pieces", "The graph has hardly any nodes", "Everybody knows everybody", "The matrix contains an error"], 0, "There's a division that cuts through very few edges."),
    ("Why can the same GNN be used for a graph with 10 nodes and one with 10 million?", ["Because it fills up small graphs with zeros", "Because the adjacency matrix is learned", "Because it only looks at the first 10 nodes", "Because the weights belong to the features, and not to the nodes"], 3, "$W$ has the size (features in × features out). The number of nodes doesn't appear in it."),
]))

QUIZ = quiz([
    ("multi-select", "Theory", "Which statements are true? Select all.", [0, 2, 4], "A graph has no positions, and PageRank doesn't simply count links.", {"options": ["The matrix of an undirected graph is symmetric", "PageRank is the number of incoming links", "The diagonal of A² contains the degrees", "Nodes that are drawn close together are connected", "After two GNN layers, a node knows something about the friends of its friends"]}),
    ("numerical", "Numerical", "A graph has 7 nodes with degree 4 each. How many edges are there?", "14", r"$\frac{7 \cdot 4}{2} = 14$.", {"tolerance": 0.001}),
    ("true-false", "Theory", "Spectral clustering finds two rings inside each other, because it looks for round heaps in the coordinates.", 1, "False: k-means looks for round heaps, and fails. Spectral clustering follows the chain of neighbours.", {"options": ["True", "False"]}),
    ("numerical", "Numerical", r"A triangle a, b, c with the values $f = (1, 2, 4)$. What's $f^\top L f$?", "14", r"$(1-2)^2 + (2-4)^2 + (1-4)^2 = 1 + 4 + 9 = 14$.", {"tolerance": 0.001}),
    ("mcq", "Intuition", "What happens with PageRank if you leave out the random jump, and a page has no outgoing links at all?", 3, "The wanderer goes in, and doesn't come out again. In the calculation, the rank that arrives there disappears.", {"options": ["Nothing", "All the pages become equally important", "The calculation takes longer", "The rank that flows there gets lost"]}),
    ("numerical", "Numerical", r"One GNN round with the mean (including itself): a node has the value 9, and its two neighbours have 0 and 3. New value?", "4", r"$\frac{9 + 0 + 3}{3} = 4$.", {"tolerance": 0.001}),
    ("debugging", "Coding", "This round of message passing gives wrong numbers. Why?", 1, "Node 1 already calculates with the NEW value of node 0. You need a separate list for the new values.", {"code": "for node in range(n):\n    value[node] = np.mean([value[node]] + [value[k] for k in friends[node]])",
        "options": ["The mean is the wrong function", "The values are overwritten while others still need the old ones", "A node must not include itself", "range(n) starts at 0"]}),
    ("interpretation", "Practical", "Logistic regression without a graph: 71%. The same after one round of averaging over the neighbours: 58%. What does this suggest?", 2, "Then the mean over the neighbours mixes the classes. Check the share of edges between equal labels.", {"options": ["The graph is too small", "More rounds are needed", "Neighbours often belong to different classes here", "The logistic regression is overfitted"]}),
    ("ordering", "Practical", "Order the steps of spectral clustering.", [2, 0, 3, 1], "From points to a graph, to eigenvectors, to groups.", {"items": ["Calculate the Laplacian of the graph", "Run k-means on the rows of the eigenvectors", "Connect each point with its nearest neighbours", "Take the k eigenvectors with the smallest eigenvalues"]}),
    ("interview", "Intuition", "An interviewer asks: *\"When would you use a graph neural network, and how does it work?\"* Write your answer, then tick the points you covered.",
     ["When the connections carry information that isn't in the rows: molecules, roads, fraud rings, recommendations", "Explains message passing: collect from the neighbours, combine regardless of the order, transform with shared weights; k layers see k steps", "Names limits: oversmoothing, unlike neighbours, leakage when splitting; and compares first with simple graph features plus gradient boosting"], "The last point shows experience. Many production systems for fraud are exactly that.", {}),
])

STARTER = '''import numpy as np


def adjacency(n, edges, directed=False):
    # TODO: an (n, n) matrix with A[i, j] = 1 for each edge (i, j). Undirected: also A[j, i] = 1
    pass


def distances(A, start):
    # TODO: breadth-first search: the number of steps from start to every node, as an array. Unreachable: -1
    pass


def pagerank(A, damping=0.85, rounds=100):
    # TODO: start with 1 / n everywhere, then repeat: rank = (1 - damping) / n + damping * (what arrives over the links)
    # A page shares its rank equally among its links. A page without links shares it among ALL the pages.
    pass


def laplacian(A):
    # TODO: the degrees on the diagonal, minus A
    pass


def components(A):
    # TODO: the number of separate pieces: count the eigenvalues of the Laplacian that are (nearly) 0
    pass


def split(A):
    # TODO: two groups by the sign of the second eigenvector. An array of True / False, with True for the group of node 0
    pass


def normalize(A):
    # TODO: B = A + I, then divide B[i, j] by the square roots of the degrees (in B) of i and of j
    pass


def gnn_layer(A, H, W):
    # TODO: ReLU(normalize(A) @ H @ W)
    pass


def spread(A, known, rounds=200):
    # TODO: known = {node: value}. All the others start at 0. In each round, everybody gets the mean of their neighbours
    # (without themselves; a node without neighbours gets 0), but the known values are set back every time.
    pass


# ---- the demo ----
names = ["Asha", "Babu", "Chitra", "Dev", "Esha", "Firoz", "Gita"]
A = adjacency(7, [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5), (5, 6)])
if A is not None and distances(A, 0) is not None:
    print("steps from Asha:", dict(zip(names, distances(A, 0).tolist())))
if A is not None and pagerank(A) is not None:
    web = adjacency(4, [(0, 1), (0, 2), (1, 2), (2, 0), (3, 2)], directed=True)
    print("PageRank of the four pages:", pagerank(web).round(3))
if A is not None and laplacian(A) is not None and split(A) is not None:
    print("pieces:", components(A), "| Asha's group:", [n for n, s in zip(names, split(A)) if s])
if A is not None and spread(A, {0: 1.0}) is not None:
    opinion = spread(A, {0: 1.0, 6: -1.0})
    print("Asha is for the new recipe (+1), Gita against it (-1):", dict(zip(names, opinion.round(2).tolist())))
if A is not None and normalize(A) is not None:
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 150)
    village = np.triu(rng.random((300, 300)) < np.where(y[:, None] == y, 0.06, 0.012), 1)
    village = (village | village.T).astype(float)
    H = rng.normal(size=(300, 8))
    H[:, 0] += 0.5 * (2 * y - 1)
    known = rng.permutation(300)[:40]
    rest = np.setdiff1d(np.arange(300), known)
    for rounds in (0, 1, 2, 3, 8, 20):
        X = H.copy()
        for _ in range(rounds):
            X = normalize(village) @ X
        one = X[known[y[known] == 1]].mean(axis=0)
        zero = X[known[y[known] == 0]].mean(axis=0)
        guess = X @ (one - zero) > (one + zero) @ (one - zero) / 2
        print(f"{rounds:>2} rounds of message passing: {np.mean(guess[rest] == y[rest]):.0%} correct")
'''
M1 = """import numpy as np
_A = adjacency(3, [(0, 1), (1, 2)])
assert _A is not None, 'adjacency returns nothing yet'
assert np.array_equal(_A, [[0, 1, 0], [1, 0, 1], [0, 1, 0]]), 'undirected: both directions'
assert np.array_equal(adjacency(3, [(0, 1), (1, 2)], directed=True), [[0, 1, 0], [0, 0, 1], [0, 0, 0]])
_V = adjacency(8, [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5), (5, 6)])
_d = distances(_V, 0)
assert _d is not None, 'distances returns nothing yet'
assert list(_d) == [0, 1, 1, 2, 3, 3, 4, -1], 'the last node cannot be reached'
assert list(distances(adjacency(5, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]), 0)) == [0, 1, 2, 2, 1], 'ring by ring: first all the friends, then their friends'
assert list(distances(adjacency(4, [(0, 1), (1, 2), (2, 3), (0, 3)], directed=True), 1)) == [-1, 0, 1, 2], 'follow the direction of the edges'
_p = pagerank(adjacency(4, [(0, 1), (0, 2), (1, 2), (2, 0), (3, 2)], directed=True))
assert _p is not None, 'pagerank returns nothing yet'
assert np.allclose(_p, [0.3725, 0.1958, 0.3941, 0.0375], atol=1e-3)
_q = pagerank(adjacency(3, [(0, 1), (2, 1)], directed=True), 0.8)
assert np.isclose(_q.sum(), 1), 'a page without links must not swallow any rank'
assert np.allclose(_q, [0.2174, 0.5652, 0.2174], atol=1e-3)
assert np.allclose(pagerank(adjacency(3, [(0, 1), (1, 2), (2, 0), (0, 2)], directed=True), 0.5, 1), [0.3333, 0.25, 0.4167], atol=1e-3)"""
M2 = """import numpy as np
_A = adjacency(3, [(0, 1), (1, 2)])
_L = laplacian(_A)
assert _L is not None, 'laplacian returns nothing yet'
assert np.array_equal(_L, [[1, -1, 0], [-1, 2, -1], [0, -1, 1]])
_c = components(_A)
assert _c is not None, 'components returns nothing yet'
assert _c == 1 and components(adjacency(6, [(0, 1), (1, 2), (3, 4)])) == 3, 'a node on its own is a piece as well'
_V = adjacency(7, [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5), (5, 6)])
_s = split(_V)
assert _s is not None, 'split returns nothing yet'
assert [bool(v) for v in _s] == [True] * 3 + [False] * 4, 'node 0 belongs to the True group'
_order = [6, 3, 0, 5, 1, 4, 2]
_t = split(_V[np.ix_(_order, _order)])
assert [bool(v) for v in _t] == [True, True, False, True, False, True, False], 'the numbering must not matter'
for _k in range(12):
    _o = np.random.default_rng(_k).permutation(7)
    assert [bool(v) for v in split(_V[np.ix_(_o, _o)])] == [(v < 3) == (_o[0] < 3) for v in _o], 'the group of node 0 is always True'"""
M3 = """import numpy as np
_A = adjacency(3, [(0, 1), (1, 2)])
_N = normalize(_A)
assert _N is not None, 'normalize returns nothing yet'
assert np.allclose(_N, [[1 / 2, 6 ** -0.5, 0], [6 ** -0.5, 1 / 3, 6 ** -0.5], [0, 6 ** -0.5, 1 / 2]])
assert np.array_equal(_A, adjacency(3, [(0, 1), (1, 2)])), 'do not change the input'
_h = gnn_layer(_A, np.array([[1.0, 0], [0, 2], [3, 0]]), np.array([[1.0, -1], [0, 1]]))
assert _h is not None, 'gnn_layer returns nothing yet'
_e = np.maximum(0, _N @ np.array([[1.0, 0], [0, 2], [3, 0]]) @ np.array([[1.0, -1], [0, 1]]))
assert np.allclose(_h, _e) and _h.min() == 0 and np.isclose(_h[0, 1], 2 / 6 ** 0.5 - 0.5)
_s = spread(adjacency(5, [(0, 1), (1, 2), (2, 3)]), {0: 3.0, 3: 0.0})
assert _s is not None, 'spread returns nothing yet'
assert np.allclose(_s, [3, 2, 1, 0, 0]), 'the known values stay, and in between it becomes a straight line'
assert np.allclose(spread(adjacency(3, [(0, 1), (1, 2)]), {0: 4.0}, 1), [4, 2, 0]), 'after one round, only the neighbours have heard of it'"""

write_chapter(MODULE, "ma-graphs", SLUG, "Graphs: Who Knows Whom", [
    ("graph", "Things (nodes) and the connections between them (edges)."),
    ("degree", "The number of edges of a node."),
    ("adjacency matrix", "A table with a 1 at (i, j) if there's an edge from i to j."),
    ("walks", "Sequences of edges, in which nodes may appear several times. The powers of the adjacency matrix count them.", r"(A^k)_{ij}"),
    ("breadth-first search", "Visits a graph ring by ring, and so finds the smallest number of steps."),
    ("PageRank", "The share of time that somebody who clicks at random spends on a page. A page is important if important pages link to it."),
    ("graph Laplacian", "The matrix of degrees minus the adjacency matrix. Measures how much neighbours differ.", r"L = D - A"),
    ("Spectral clustering", "Connects neighbouring points to a graph, and groups them by the eigenvectors of the Laplacian."),
    ("Message passing", "Each node collects the vectors of its neighbours, combines them, and transforms them. The basic step of graph neural networks."),
], UNDERSTAND, REINFORCE, PRACTICE, QUIZ, apply_stage(MODULE, SLUG, """
**The village as a matrix.** Build the tools for networks yourself: from the shortest path to the first layer of a graph neural network.

1. `adjacency`, `distances` and `pagerank`: who knows whom, how far is it, and who's important?
2. `laplacian`, `components` and `split`: where does the network fall apart?
3. `normalize`, `gnn_layer` and `spread`: messages travel from neighbour to neighbour.

Then read the output. Asha is for the new recipe, and Gita is against it. What do the others think, and at which edge does the opinion change the most? With how many rounds does message passing work best, and what happens after 20?""", STARTER, [
    ("Ways and importance", "Matrix, breadth-first search, PageRank.", M1), ("Groups", "Laplacian, pieces, splitting.", M2), ("Messages", "Normalize, GNN layer, spreading.", M3)]))
