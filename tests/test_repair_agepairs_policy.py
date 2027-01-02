import unittest

import numpy as np
import rtm_repair_agepairs_policy as age


class Age(unittest.TestCase):
    def test_pilot(self):
        x = age.histories()
        self.assertEqual(x.shape, (577, 3))
        self.assertEqual(len(np.unique(x, axis=0)), len(x))
        p = age.posterior(np.array([[0, 0, 0], [1, 0, 0], [32, 0, 0]]))
        np.testing.assert_allclose(p, [0.5, 1 / 3, 1 / 34], rtol=1e-12)

    def test_switch_reverses_signal(self):
        x = np.array([[1, -1], [1, 1]])
        # Strong sign first. R=-1 asks for weak, x's rows denote z=-,+.
        for s, expected in [
            (0, [-5 / 6, 0.1]),
            (0.5, [-1 / 6, -1 / 6]),
            (1, [0.5, 0.5 - 4 * 0.7 / 3]),
        ]:
            np.testing.assert_allclose(
                age.expected_sign(x, -np.ones(2), 1, s), expected, atol=1e-14
            )

    def test_no_invalid_rates(self):
        for x in [-0.0001, 1.1, np.nan]:
            with self.assertRaises(ValueError):
                age.pattern(x)
        for x in [np.array([[-1, 1, 1]]), np.array([[0, 0, 33]])]:
            with self.assertRaises(ValueError):
                age.posterior(x)
