import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_frontier as trial


class FrontTest(unittest.TestCase):
    def test_aggregate_moments_before_clipping(self):
        x = np.zeros((3, 4, 4, 7, 4))
        x[:, :2, :, 0] = [0.1, 0.12, 1, 0.14]
        x[:, 2:, :, 0] = [0.3, -0.02, 0, 0]
        doc, t = trial.diagnostic(x)
        self.assertTrue(doc["possible"])
        self.assertEqual(doc["passes"], [3] + [0] * 6)
        np.testing.assert_allclose(t[0, 0], [0.2, 0.05, 0.25, 0.0125])
        np.testing.assert_allclose(t[:, 1:], 0.0)
        self.assertAlmostEqual(doc["conditionalSaving"][0][0], 0.07)

    def test_inconsistent_bound(self):
        x = np.zeros((3, 4, 4, 7, 4))
        x[..., 0:2] = 0.1
        with self.assertRaises(ArithmeticError):
            trial.diagnostic(x)
