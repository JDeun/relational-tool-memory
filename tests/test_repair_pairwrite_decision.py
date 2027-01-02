import unittest

import numpy as np
import rtm_repair_pairwrite_decision as decision
import rtm_repair_pairwrite_score as scoring


class PairedScreenTest(unittest.TestCase):
    def test_guard(self):
        pairs = np.arange(48).reshape(6, 2, 2, 2)
        p = np.full((2, 6, 48), 0.5)
        p[:, 0] = np.tile([0.9, 0.1], 24)
        z = decision.evaluate(scoring.grade(p, pairs))
        self.assertTrue(z["screen"])
        np.testing.assert_allclose(z["interval"], 0.5)
        np.testing.assert_allclose(z["brier"][:, 0], 0.01)
        p[1, 1] = p[1, 0]
        z = decision.evaluate(scoring.grade(p, pairs))
        np.testing.assert_array_equal(z["modelPass"], [True, False])
        self.assertFalse(z["screen"])

    def test_pair_disorder(self):
        pairs = np.zeros((6, 2, 2, 2), int)
        with self.assertRaises(ValueError):
            scoring.grade(np.zeros((2, 6, 48)), pairs)
