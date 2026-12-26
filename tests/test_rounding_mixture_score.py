import unittest

import numpy as np
import rtm_rounding_mixture_score as s


class TestShiftedScore(unittest.TestCase):
    def test_order(self):
        x = np.random.default_rng(19).normal(size=(1, 3, 12, 2))
        order = np.arange(12) * 7 % 12
        np.testing.assert_array_equal(s.restore_order(x[:, :, order], order), x)
        with self.assertRaises(ValueError):
            s.restore_order(x, np.zeros(12, dtype=int))

    def test_gate(self):
        improvement = np.full((3, 18), 0.001)
        improvement[:, 0] = 0
        ok = np.ones(3, dtype=bool)
        self.assertTrue(s.gate(improvement, ok, ok).all())
        improvement[0, -1] = 0.0009999
        np.testing.assert_array_equal(s.gate(improvement, ok, ok), [False, True, True])
        self.assertFalse(s.gate(improvement, ok, ~ok).any())

    def test_archived_pair_average(self):
        with (
            np.load(s.DEST.with_suffix(".npz")) as result,
            np.load(s.m.DEST.with_suffix(".npz")) as pred,
        ):
            order = result["order"]
            truth = result["path"][order, 32]
            observed = result["obs"][:, :, order, 0]
            arms = pred["choices"]
            costs = pred["policyCosts"]
            expected = truth * costs[0, arms] + (1 - truth) * costs[1, arms]
            np.testing.assert_allclose(observed, expected, atol=1e-12, rtol=0)
            np.testing.assert_allclose(
                result["means"], result["obs"].mean(2), atol=1e-12, rtol=0
            )
            self.assertTrue((observed + 1e-12 >= result["ideal"][order]).all())
