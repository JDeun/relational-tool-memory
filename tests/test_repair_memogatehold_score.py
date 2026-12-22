import unittest

import numpy as np
import rtm_repair_memogatehold_score as s


class Preservation(unittest.TestCase):
    def test_adaptive_bound(self):
        raw = [
            {
                "control": np.zeros((3, 2, 120, 4)),
                "maskedControl": np.zeros((2, 3, 2, 120, 4)),
            }
            for _ in range(2)
        ]
        x = raw[0]["maskedControl"]
        x[0, 0, 0, :4, 3] = 1
        x[1, 0, 0, 4:8, 3] = 1
        x[0, 0, 0, 0, 1] = 1.0
        x[1, 0, 0, 1, 1] = 0.1
        raw[1]["control"][1, 1, 0, 0] = 1e-6
        y = s.controls(raw)
        np.testing.assert_array_equal(y["preserved"], [True, False])
        self.assertAlmostEqual(y["maxChanged"][0, 0, 0], 8 / 120)
        self.assertAlmostEqual(y["maxKL"][0, 0, 0], 1.1 / 120)
        x[1, 0, 0, 5, 2] = 1
        with self.assertRaises(AssertionError):
            s.controls(raw)
