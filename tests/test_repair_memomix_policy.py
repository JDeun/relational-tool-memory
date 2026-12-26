import unittest

import numpy as np
import rtm_repair_memomix_policy as p


class FreezeTest(unittest.TestCase):
    def test_fingerprint(self):
        m = np.ones((2, 2, 3, 1, 2, 2, 2, 1))
        a = p.fingerprint(m)
        m[1, 0, 1, 0, 0, 1, 0, 0] = -1
        b = p.fingerprint(m)
        self.assertTrue(np.all(np.any(a[:, 1] != b[:, 1], axis=1)))
        np.testing.assert_array_equal(a[:, [0, 2]], b[:, [0, 2]])

    def test_hidden_difference_with_identical_returns(self):
        m = np.ones((2, 3, 64, 2, 2, 2, 17))
        m[0, 1, 12, 1, 0, 0, 0] = 2
        x = {
            "margins": m,
            "vote": np.ones_like(m),
            "profile": p.audits()[2],
            "rates": p.RATES,
        }
        with self.assertRaises(AssertionError):
            p.check_inputs(x, np.zeros((64, 2, 2)))
