"""Composition, blocking, and attribution identities for binary trust choices."""

import unittest

import numpy as np
import rtm_record_consensus_score as study


class Consensus(unittest.TestCase):
    def test_routing(self):
        a = np.array([0.0, 0.5, 0.0, 0.2])
        b = np.array([0.0, 0.0, 0.6, 0.2])
        choices = study.test.combine(a, b)
        np.testing.assert_array_equal(choices["both"], [0.0, 0.0, 0.0, 0.2])
        np.testing.assert_array_equal(choices["either"], [0.0, 0.5, 0.6, 0.2])
        np.testing.assert_array_equal(choices["mean"], [0.0, 0.25, 0.3, 0.2])
        for k, v in choices.items():
            np.testing.assert_array_equal(v, study.test.combine(b, a)[k])
        with self.assertRaises(AssertionError):
            study.test.combine(a, b + 0.1)

    def test_effects(self):
        v = np.random.default_rng(1135).normal(size=(4, 128))
        a, b = study.contributions(*v)
        c, d = study.contributions(v[0], v[2], v[1], v[3])
        np.testing.assert_allclose(a, d)
        np.testing.assert_allclose(b, c)
        z, w = study.contributions(v[0], v[0], v[1], v[1])
        np.testing.assert_array_equal(z, 0)
        np.testing.assert_allclose(w, v[0] - v[1])

    def test_cross_effect_only(self):
        a, b = study.contributions(1.0, 1.0, 1.0, 0.0)
        self.assertEqual((a, b), (0.5, 0.5))
