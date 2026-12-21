import unittest

import numpy as np
import rtm_repair_freshgate_policy as p


class Bank(unittest.TestCase):
    def test_new_controls(self):
        fixed = {
            "readers": np.zeros((6, 12, 128)),
            "values": np.full((2, 47, 128), -2.0),
            "choice": np.full((2, 47, 128), -1),
            "damaged": np.ones((2, 6, 5, 128)),
            "extra": np.ones((2, 2, 128)),
            "signal": np.ones((8, 128)),
        }
        baseline = p.old.readers(fixed, False)
        a = p.old.readers(fixed, True)
        self.assertEqual(a.shape, (2, 9, 23, 128))
        np.testing.assert_array_equal(a[:, :, :18], baseline)
        np.testing.assert_equal(a[:, 8], -1)
        np.testing.assert_equal(a[:, :8, 18], 1)
        np.testing.assert_equal(a[:, :8, 19], -1)
        np.testing.assert_equal(a[:, :8, 20:], 1)
