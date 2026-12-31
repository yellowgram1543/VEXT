# Reference solution for the C1.2 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import numpy as np


def relu(z):
    return np.maximum(0, z)


def layer(W, b, X):
    return np.asarray(X) @ np.asarray(W).T + np.asarray(b)


def forward(network, X):
    values = [np.asarray(X, dtype=float)]
    for i, (W, b) in enumerate(network):
        z = layer(W, b, values[-1])
        values.append(z if i == len(network) - 1 else relu(z))
    return values


def new_network(sizes, rng):
    return [(rng.normal(size=(n_out, n_in)), np.zeros(n_out)) for n_in, n_out in zip(sizes, sizes[1:])]


def count_parameters(network):
    return sum(np.size(W) + np.size(b) for W, b in network)


def swap_neurons(network, i, order):
    network = [(np.array(W, dtype=float), np.array(b, dtype=float)) for W, b in network]
    W, b = network[i]
    network[i] = (W[order], b[order])
    W, b = network[i + 1]
    network[i + 1] = (W[:, order], b)
    return network
