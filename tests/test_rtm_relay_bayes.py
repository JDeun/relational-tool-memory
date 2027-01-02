"""Finite-world reference checks for the two-stage belief planner."""

import itertools
import math
import unittest

import numpy as np
from rtm_relay_bayes import choose, plan


def enumerate_worlds(weights, probs):
    """Score all 4**6 possible complete tables separately within each mode."""
    before = np.zeros((4, 4))
    joint = np.zeros((6, 4, 4, 4))
    for w, tables in zip(weights, probs, strict=True):
        for rows in itertools.product(range(4), repeat=6):
            mass = w * math.prod(tables[k, t] for k, t in enumerate(rows))
            y, z = rows[2 + rows[0]], rows[2 + rows[1]]
            before[y, z] += mass
            for k, t in enumerate(rows):
                joint[k, t, y, z] += mass
    return before, joint


class RelayBayes(unittest.TestCase):
    def test_exhaustive_mixtures(self):
        rng = np.random.default_rng(498101002)
        for h in (1, 2, 3):
            weights = rng.dirichlet(np.ones(h), size=2)
            probs = rng.dirichlet(np.full(4, 0.5), size=(2, h, 6))
            before, joint = plan(weights, probs)
            self.assertEqual(before.shape, (2, 4, 4))
            self.assertEqual(joint.shape, (2, 6, 4, 4, 4))
            self.assertGreaterEqual(joint.min(), 0)
            np.testing.assert_allclose(before.sum((1, 2)), 1, atol=1e-14, rtol=0)
            np.testing.assert_allclose(
                joint.sum(axis=2),
                np.repeat(before[:, None], 6, axis=1),
                atol=1e-14,
                rtol=0,
            )
            np.testing.assert_allclose(
                joint.sum((3, 4)),
                (weights[..., None, None] * probs).sum(1),
                atol=1e-14,
                rtol=0,
            )
            for i in range(2):
                ref, mass = enumerate_worlds(weights[i], probs[i])
                np.testing.assert_allclose(before[i], ref, atol=1e-14, rtol=0)
                np.testing.assert_allclose(joint[i], mass, atol=1e-14, rtol=0)
                actions = [ref.max()] + [
                    sum(t.max() for t in row) - 0.08 for row in mass
                ]
                self.assertEqual(choose(before, joint)[i], np.argmax(actions) - 1)

    def test_collision_and_skip_tolerance(self):
        probs = np.eye(4)[[0, 0, 0, 1, 2, 3]][None, None]
        probs[0, 0, 2] = [0.75, 0.25, 0, 0]
        before, joint = plan([[1]], probs)
        np.testing.assert_array_equal(before[0], np.diag([0.75, 0.25, 0, 0]))
        for cost, chosen in ((0.25, -1), (0.25 - 5e-13, -1), (0.25 - 2e-12, 2)):
            self.assertEqual(choose(before, joint, cost).tolist(), [chosen])
        np.testing.assert_array_equal(joint[0, 2, 2:], 0)

    def test_modes_mixed_before_max(self):
        # Within each mode nothing is uncertain. The first A probe identifies
        # the mode and, with it, both outputs. All four B probes are useless.
        probs = np.eye(4)[[[0, 1, 0, 1, 2, 3], [1, 0, 0, 1, 2, 3]]][None]
        before, joint = plan([[0.5, 0.5]], probs)
        self.assertEqual(before.max(), 0.5)
        self.assertEqual(choose(before, joint).tolist(), [0])
        self.assertEqual(choose(before, joint, cost=0.5).tolist(), [-1])

    def test_no_information(self):
        probs = np.eye(4)[[2, 1, 3, 3, 3, 3]][None, None]
        before, joint = plan([[1]], probs)
        self.assertEqual(choose(before, joint, cost=0).tolist(), [-1])

    def test_invalid_inputs(self):
        probs = np.ones((1, 1, 6, 4)) / 4
        for w, p in (([[0]], probs), ([[1]], probs[:, :, :4]), ([[1]], probs * 2)):
            with self.assertRaises(ValueError):
                plan(w, p)
