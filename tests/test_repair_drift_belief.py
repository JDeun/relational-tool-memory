"""R6551 independent pre-inspection means using gaps between inspections."""

import unittest
from itertools import product
from math import prod

import numpy as np


def reference(selected, reply):
    """Store a posterior only at actual inspections of each individual source."""
    selected, reply = np.asarray(selected), np.asarray(reply)
    if (
        selected.ndim == 0
        or selected.shape != reply.shape
        or not np.isin(selected, (-1, 0, 1)).all()
        or not np.isin(reply, (-1, 0, 1)).all()
        or not np.array_equal(selected == -1, reply == -1)
    ):
        raise ValueError("Invalid inspection and reply sequence")

    grid = np.arange(1, 40, 2, dtype=float) / 40
    prior = np.square(1 - grid)
    prior /= prior.sum()
    center = np.dot(prior, grid)
    rows, steps = prod(selected.shape[:-1]), selected.shape[-1]
    actions = selected.reshape(rows, steps)
    observed = reply.reshape(rows, steps)
    answer = np.empty((rows, steps, 2))
    survival = (95 / 96) ** np.arange(steps + 1)
    for source in range(2):
        last = np.full(rows, -1, dtype=int)
        posterior = np.tile(prior, (rows, 1))
        mean = np.full(rows, center)
        for t in range(steps):
            # Any reset since the most recent purchase restores the initial law.
            keep = survival[t - last]
            answer[:, t, source] = center + keep * (mean - center)
            active = np.flatnonzero(actions[:, t] == source)
            if not active.size:
                continue
            mass = prior + keep[active, None] * (posterior[active] - prior)
            mass *= np.where(observed[active, t, None] == 1, grid, 1 - grid)
            mass /= mass.sum(axis=1, keepdims=True)
            posterior[active] = mass
            mean[active] = np.sum(grid * mass, axis=1)
            last[active] = t
    return answer.reshape(*selected.shape, 2)


class DriftBeliefTest(unittest.TestCase):
    def test_reset_histories(self):
        # Integrate each possible partition into constant-rate segments.
        selected = np.array([0, 1, -1, 0, 1, 0, -1])
        reply = np.array([1, 0, -1, 0, 1, 1, -1])
        grid = np.linspace(0.025, 0.975, 20)
        prior = np.arange(39, 0, -2, dtype=float) ** 2
        prior /= prior.sum()
        expected = np.empty((len(reply), 2))
        for t, source in np.ndindex(expected.shape):
            numerator = denominator = 0.0
            for reset in product((False, True), repeat=t):
                weight = 1.0
                segment = prior.copy()
                for i, renewed in enumerate(reset):
                    if selected[i] == source:
                        segment *= grid if reply[i] else 1 - grid
                    if renewed:
                        weight *= segment.sum() / 96
                        segment = prior.copy()
                    else:
                        weight *= 95 / 96
                numerator += weight * np.dot(segment, grid)
                denominator += weight * segment.sum()
            expected[t, source] = numerator / denominator
        np.testing.assert_allclose(
            reference(selected, reply), expected, atol=1e-14, rtol=0
        )

    def test_batched_gaps_and_no_lookahead(self):
        actions = np.full((2, 3, 720), -1)
        responses = actions.copy()
        actions[..., 0] = np.arange(2)[:, None]
        responses[..., 0] = 1
        actions[..., 400] = 1 - actions[..., 0]
        responses[..., 400] = 0
        base = reference(actions, responses)
        self.assertEqual(base.shape, (2, 3, 720, 2))
        center = base[0, 0, 0, 0]
        self.assertGreater(base[0, 0, 1, 0], center)
        self.assertLess(base[0, 0, 401, 1], center)
        self.assertAlmostEqual(
            base[0, 0, 719, 0], center + (base[0, 0, 1, 0] - center) * (95 / 96) ** 718
        )
        np.testing.assert_array_equal(base[0], base[1, ..., ::-1])
        responses[1, 2, 400] = 1
        changed = reference(actions, responses)
        np.testing.assert_array_equal(changed[..., :401, :], base[..., :401, :])
        np.testing.assert_array_equal(changed[1, 2, :, 1], base[1, 2, :, 1])
        self.assertGreater(changed[1, 2, 401, 0], base[1, 2, 401, 0])

    def test_invalid_trace(self):
        for action, reply in (
            ([-1], [0]),
            ([1], [-1]),
            ([2], [1]),
            ([0], [2]),
            ([0], []),
        ):
            with self.assertRaises(ValueError):
                reference(action, reply)
