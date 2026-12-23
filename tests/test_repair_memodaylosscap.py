"""The selective inspection budget uses probabilities of whole transcripts."""

import unittest

import numpy as np
import rtm_repair_memodaylosscap_measure as d


class CapTest(unittest.TestCase):
    def test_no_split_or_future_lookahead(self):
        p = np.array([0.5, 0.2, 0.2, 0.1])
        v = np.array([0.04, 0.15, 0.15, 0.2])
        skip, bound, mass = d.limit(v, p)
        np.testing.assert_array_equal(skip, [True, False, False, False])
        self.assertAlmostEqual(bound, 0.32)
        self.assertAlmostEqual(mass, 0.5)

    def test_boundary_and_cost(self):
        skip, bound, _ = d.limit(np.full(4, 1 / 16), np.full(4, 0.25))
        self.assertTrue(skip.all())
        self.assertEqual(bound, 1)
        skip, _, _ = d.limit(np.array([0.0, 0.6]), np.array([0.99, 0.01]))
        np.testing.assert_array_equal(skip, [True, False])
        for p in ([0.1, 0.7], [-1, 2], [np.nan, 1]):
            with self.assertRaises(ValueError):
                d.limit(np.ones(2), np.array(p))

    def test_bound_and_order(self):
        raw = d.read(9185)
        self.assertTrue(np.all(raw["bound"] <= 1))
        self.assertTrue(np.all(raw["counts"][..., 3] >= raw["counts"][..., 2]))
        self.assertTrue(np.all(raw["counts"][..., 3] <= raw["counts"][..., 1]))
