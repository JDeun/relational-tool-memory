import unittest

import numpy as np
import rtm_repair_aliasbind_score as s


class Efficiency(unittest.TestCase):
    def test_cutoff_and_balance(self):
        p = s.distribution(s.Q)
        np.testing.assert_allclose(p["joint"].sum(-1), 0.5)
        np.testing.assert_allclose(p["joint"][:, :4].sum(-2), 0.5)
        np.testing.assert_allclose(p["calls"][:, 1], p["calls"][:, 3])
        values = s.distribution(np.array([p["cutoff"]]))["risk"]
        self.assertAlmostEqual(values[0, 1], values[0, 2])
        with self.assertRaises(ValueError):
            s.distribution(np.array([1.1]))

    def test_constant_exchange(self):
        choice = np.zeros((2, 7, 2, 64))
        choice[:, 0] = choice[:, 1] = 1
        choice[:, 2, 0] = choice[:, 3, 1] = 1
        choice[:, 2, 1] = choice[:, 3, 0] = -1
        rate, error = s.evaluate(
            choice, np.zeros((64, 4), int), s.distribution(s.Q)["joint"]
        )
        np.testing.assert_allclose(error, 0, atol=1e-14)
        np.testing.assert_allclose(rate[:, :, :, 0], 0.5)
        np.testing.assert_allclose(rate[:, 2, :, 2], 1.0)
        # A reader that secretly used the mapping only for one static
        # comparator must fail the pointwise identity.
        choice[:, 2] = 0
        with self.assertRaises(AssertionError):
            s.evaluate(choice, np.zeros((64, 4), int), s.distribution(s.Q)["joint"])
