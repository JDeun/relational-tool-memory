"""Synthetic invariants for the matched wording experiment."""

import unittest

import numpy as np
import rtm_polar_plan as p
import rtm_polar_score as s


class MatchedTests(unittest.TestCase):
    def test_rephrasing_keeps_meaning(self):
        z = p.literals()
        np.testing.assert_array_equal(z[0, ..., 1], z[1, ..., 1])
        np.testing.assert_array_equal(z[0, ..., 0], 1)
        np.testing.assert_array_equal(z[1, ..., 0], -1)
        np.testing.assert_array_equal(
            z[0, 0, np.argsort(p.base.mix()), 1], np.tile([1, -1, 1, -1], 24)
        )
        with self.assertRaises(ValueError):
            p.parse("uses an unspecified format")

    def test_inverted_decoder(self):
        x = np.ones((2, 2, 3, 96, 2))
        x[1, ..., 1] *= -1
        params = np.full((5, 2), 0.8)
        a = p.decide(x, params, 8, p.literals())
        y = a["sender"]
        np.testing.assert_array_equal(y[0, :, 0], y[1, :, 0])
        np.testing.assert_array_equal(y[0, :, 7], y[1, :, 7])
        np.testing.assert_allclose(y[0, :, 1], 1 - y[1, :, 1])
        np.testing.assert_array_equal(y[:, :, 8], 0.5)
        np.testing.assert_array_equal(y[:, :, 6], 0.5)

    def test_pairs_not_independent_orders(self):
        x = np.ones((2, 2, 2, 3, 96, 2))
        x[:, 1, ..., 1] = -1
        pair = np.zeros((2, 2, 2, 9, 3, 24))
        pair[:, :, :, [1, 2, 6], 0, :] = 0.03
        pair[:, 0, :, [1, 2, 6], 0, :] = 0.0
        r = {"pair": pair, "freq": np.zeros((*pair.shape, 4))}
        z = s.summary({"axes": x}, r)
        self.assertTrue(z["confirmed"].all() and z["keep"].all())
        self.assertEqual(z["event"].shape, (2, 2, 3, 48))
        np.testing.assert_allclose(z["delta"][:, 1, 0], 0.015)
        pair[:, :, :, 1, 1, :] = -0.006
        self.assertFalse(s.summary({"axes": x}, r)["keep"].any())
