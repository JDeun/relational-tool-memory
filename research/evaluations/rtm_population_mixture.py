"""R755. A persistent quality regime can compete with independent retrievals."""

from itertools import pairwise, product
from math import prod

import numpy as np
import rtm_population_switch as switch
import torch

PI = np.array([0.25, 0.25, 0.5])
NETWORK = np.array([[15 / 16, 1 / 16, 0], [1 / 16, 15 / 16, 0], [0, 0, 1]])
RATES = np.array([0.95, 0.05, 0.5])


def update(mass, p):
    likelihood = p[..., None] * RATES + (1 - p[..., None]) * (1 - RATES)
    next_mass = (mass * likelihood) @ NETWORK
    return next_mass / next_mass.sum(axis=-1, keepdims=True)


def mixture(last):
    mass = np.broadcast_to(PI, (len(last), 3))
    starts = []
    for p in last.T:
        starts.append(mass @ RATES)
        mass = update(mass, p)
    return np.stack(starts, axis=1)


def checks():
    data = np.random.default_rng(75501).random((4, 7))
    full = mixture(data)
    np.testing.assert_allclose(mixture(np.full_like(data, 0.5)), 0.5, rtol=0, atol=1e-14)
    for end in range(1, 7):
        perturbed = data.copy()
        perturbed[:, end - 1 :] = 1 - perturbed[:, end - 1 :]
        np.testing.assert_array_equal(full[:, :end], mixture(perturbed)[:, :end])
        for row, answer in zip(data, full, strict=True):
            weights = np.zeros(3)
            for states in product(range(3), repeat=end):
                w = PI[states[0]]
                w *= prod(NETWORK[a, b] for a, b in pairwise(states))
                for i, state in enumerate(states[:-1]):
                    w *= RATES[state] * row[i] + (1 - RATES[state]) * (1 - row[i])
                weights[states[-1]] += w
            assert abs(answer[end - 1] - weights @ RATES / weights.sum()) < 1e-12


if __name__ == "__main__":
    torch.set_num_threads(1)
    checks()
    switch.b.decoder.print_report(switch.study(*switch.inputs(), policy=mixture, run=755))
