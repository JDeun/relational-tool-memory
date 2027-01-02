import unittest

import numpy as np
import rtm_repair_keycontrast_score as s


class Score(unittest.TestCase):
    def test_zero(self):
        r = np.array(list(np.ndindex(40, 2, 2, 2)))
        z = s.evaluate(
            r, {"votes": np.zeros((2, 128, 2, 9)), "null": np.zeros((2, 128, 256))}
        )
        np.testing.assert_array_equal(z["directions"][:, :, 1], 128)
        np.testing.assert_array_equal(z["atLeast"], 256)
        self.assertFalse(z["used"].any())

    def test_language(self):
        a = np.full((2, 32, 2, 9), 0.5)
        a[:, :, 0, 5] = 0.65
        self.assertFalse(s.gates(a)["used"].any())
        a[:, :, 1, 5] = 0.51
        self.assertTrue(s.gates(a)["internal"].all())
