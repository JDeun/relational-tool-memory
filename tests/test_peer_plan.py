"""Posterior normalization, selectors and transfer accounting on artificial histories."""

import unittest

import numpy as np
import rtm_peer_plan as plan


class PeerDecisionTests(unittest.TestCase):
    def test_posterior_from_two_role_masses(self):
        cases, axes = plan.feed.table()
        self.assertEqual(len(set(map(tuple, cases))), 136)
        for i, (excess, hist, e) in enumerate(cases):
            q = (1, 5, 9, 13)[hist] / 14
            for b, d in enumerate((-1, 1)):
                pos = (9 + excess) * (q if d == e else 1 - q)
                neg = (9 - excess) * (1 - q if d == e else q)
                self.assertAlmostEqual(axes[b, i, 0], (pos - neg) / (pos + neg))
                self.assertEqual(axes[b, i, 1], e)
        np.testing.assert_array_equal(axes[:, 136:], axes[:, :56])

    def test_uninformative_memory_and_counterfactual(self):
        cases, axes = plan.feed.table()
        direct, past, first, off = plan.probabilities(cases, axes)
        blank = cases[:, 0] == 0
        np.testing.assert_allclose(direct[:, blank], first[:, blank])
        np.testing.assert_allclose(past[:, blank], 0.5)
        np.testing.assert_allclose(off, 0.5)
        np.testing.assert_allclose(
            direct[0].reshape(17, -1), 1 - direct[1].reshape(17, -1)[::-1]
        )
        self.assertTrue(np.all(first[0] < 0.5))
        self.assertTrue(np.all(first[1] > 0.5))

    def test_reversed_memory_cannot_pass(self):
        cases, axes = plan.feed.table()
        axes[0, 0, 0] *= -1
        with self.assertRaises(ValueError):
            plan.probabilities(cases, axes)
