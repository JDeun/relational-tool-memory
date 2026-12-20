import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_stop_blind as s


class TestPairedBound(unittest.TestCase):
    def test_uninformative(self):
        v = s.evaluate(np.array([0.5]), [0.0, 0.5, 0.9])
        # Only the cheap current probe is useful for a fair coin.
        np.testing.assert_allclose(
            v["backward"], (0.25 + 0.12 * 0.88 + 0.03) / 2, rtol=0, atol=1e-13
        )
        np.testing.assert_allclose(v["regret"], 0, rtol=0, atol=1e-13)
        self.assertFalse(v["action"].any())

    def test_known_accuracy(self):
        v = s.evaluate(np.array([0.7]), [0.12, 0.6])
        np.testing.assert_allclose(v["regret"], 0, rtol=0, atol=1e-13)
        self.assertFalse(v["action"].any())

    def test_distinguishable(self):
        v = s.evaluate(np.array([0.22, 0.78]), [0.0, 0.25, 0.5])
        self.assertGreater(v["regret"][:, 0].mean(), 0.0)
        np.testing.assert_allclose(v["regret"][:, 2], 0, rtol=0, atol=1e-13)
        with self.assertRaises(ValueError):
            s.oracle(np.array([0.5]), 1.01)

    def test_repair_pairing(self):
        v = s.evaluate(np.array([0.5]), [0.1, 0.9])
        x = np.full((2, 3, 2, 2, 8), 0.3)
        x[:, :, 1, 1] = 0.4
        pair, stat, _ = s.assess(v, x)
        np.testing.assert_array_equal(pair[:, :, 1, 0], 0.4)
        np.testing.assert_allclose(stat[..., 3], 0.325, atol=1e-14, rtol=0)
        x[0, 0, 0, 0, 1] = 0
        with self.assertRaises(ArithmeticError):
            s.assess(v, x)
