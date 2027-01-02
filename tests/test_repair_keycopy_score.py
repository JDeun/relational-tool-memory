import unittest

import numpy as np
import rtm_repair_keycopy_score as s


class Gates(unittest.TestCase):
    def test_numeric(self):
        a = np.full((2, 32, 2, 9), 0.5)
        a[..., 3] = 0.6
        a[0, ..., 5] = 0.56
        a[1, ..., 2] = 0.6
        y = s.gates(a, np.ones(2, bool))
        np.testing.assert_array_equal(y["used"], [False, True])
        self.assertFalse(y["internal"].any())

    def test_language(self):
        a = np.full((2, 32, 2, 9), 0.5)
        a[:, :, 0, 3] = 0.65
        self.assertFalse(s.gates(a, np.ones(2, bool))["used"].any())
        a[:, :, 1, 3] = 0.52
        np.testing.assert_array_equal(
            s.gates(a, np.array([True, False]))["internal"], [True, False]
        )
