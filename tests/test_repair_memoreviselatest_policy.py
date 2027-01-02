import unittest

import numpy as np
import rtm_repair_memoreviselatest_policy as p


class Tests(unittest.TestCase):
    def test_refresh(self):
        x = np.broadcast_to(np.arange(7) / 7, (64, 2, 2, 2, 5, 7))
        y = p.policy({"older": x, "rates": p.probe.RATES})
        np.testing.assert_array_equal(
            y["older"][0, 0, 0, 0, 0], np.array([0, 0, 1, 3, 2, 0]) / 7
        )

    def test_bad(self):
        with self.assertRaises(ValueError):
            p.policy({"older": np.zeros(3)})
