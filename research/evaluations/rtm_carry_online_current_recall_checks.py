"""Retrospective confirmation must not change predictions before the new reply arrives."""

import unittest

import numpy as np
import rtm_carry_online_current_recall_score as study


class Recall(unittest.TestCase):
    def test_late_query(self):
        base = np.zeros((1, 1, 64))
        q = np.broadcast_to(np.arange(9)[:, None, None, None], (9, *base.shape))
        steps = np.array([[1, 3, 5, 7]])
        got, when = study.memory.apply(base, q, steps, np.array([[3]]), np.array([[0]]))
        self.assertEqual(when.item(), 7)
        np.testing.assert_array_equal(got.ravel(), np.arange(64) >= 9)
        with self.assertRaises(AssertionError):
            study.memory.apply(base, q, steps, np.array([[0]]), np.array([[1]]))

    def test_ties_and_future(self):
        scores = np.broadcast_to([0.7, 0.7, 0.1, 1.0], (4, 4))
        np.testing.assert_array_equal(
            study.latest_max(scores, np.arange(4)), [0, 1, 1, 3]
        )

    def test_prefix_only(self):
        steps = np.array([0, 1, 2, 3, 4, 5, 6, 7])
        rng = np.random.default_rng(2376)
        tree = np.stack([rng.normal(size=30), rng.uniform(size=30)])
        prior = np.full(256, 1 / 256)
        a, _ = study.memory.prefix(tree, prior, 0, steps, np.array([0, 8, 16]))
        np.testing.assert_array_equal(a[0, :3], a[1, :3])
        np.testing.assert_array_equal(a[0], a[2])
        self.assertFalse(np.array_equal(a[0, 3], a[1, 3]))

    def test_known_value(self):
        v, _ = study.memory.conditional(
            np.array([[3.0, 1.0]]), np.array([0.0, 1.0]), np.array([[0, 1]]), 1
        )
        np.testing.assert_allclose(v, [[0.25, 0, 1, 0.1875]])
