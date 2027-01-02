"""Historical orientation tests under symmetry and sign reversal."""

import unittest

import numpy as np
import rtm_age_history_sign as sign


class Orientation(unittest.TestCase):
    def test_bayes(self):
        for n in range(1, 10):
            for p in np.linspace(0.0, 1.0, 13):
                self.assertAlmostEqual(sign.ideal(p, n), sign.brute(p, n), places=12)
            self.assertAlmostEqual(sign.ideal(0.5, n), 1 / n, places=12)

    def test_symmetric(self):
        x = sign.audit.evidence(np.exp(np.linspace(-12, 12, 16)))
        row = sign.policy(sign.audit.PRIOR, x, np.ones((6, 2)))
        self.assertEqual(row["path"], row["combined"])
        self.assertEqual(row["uniform"], row["sign"])

    def test_sign(self):
        table = sign.counts(np.array([-0.1, 0.0, 1.0, 2.0, 4.0, 8.0, 16.0]))
        np.testing.assert_array_equal(table[:, 1], [1, 1.5, 1.5, 1.5, 1.5, 1.5])
        x = sign.audit.evidence(np.exp(np.arange(-18, 19, 0.1)))
        np.testing.assert_allclose(
            sign.ratio(table, x) * sign.ratio(table, x[:, ::-1]), 1, rtol=0, atol=1e-12
        )
