import unittest

import numpy as np
import rtm_repair_conflict_plan as plan


class ConflictChoice(unittest.TestCase):
    def test_strongest_disagreement_over_uncertainty(self):
        p = np.array([0.51, 0.81, 0.99, 0.4])[None, None, :]
        q = np.array([0.47, 0.05, 0.82, 0.3])[None, None, :]
        v = plan.select(p, q)
        np.testing.assert_array_equal(v["buy"][0, 0].argmax(-1), [0, 0, 0, 1])
        np.testing.assert_array_equal(v["different"][0, 0], [True, True, False, False])

    def test_fallback_and_first_equal(self):
        x = np.array([0.9, 0.52, 0.52, 0.99])[None, None, :]
        a = plan.select(x, x)
        np.testing.assert_array_equal(a["buy"][0, 0].argmax(-1), [1, 1, 1, 1])
        b = plan.select(x, 1 - x)
        self.assertEqual(b["buy"][0, 0, 3].argmax(), 3)

    def test_reject_nonfinite(self):
        with self.assertRaises(ValueError):
            plan.select(np.zeros((2, 1, 4)), np.full((2, 1, 4), np.nan))
