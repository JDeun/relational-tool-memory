import unittest

import numpy as np
import rtm_repair_memoquotanow_policy as p


class Timing(unittest.TestCase):
    def test_same_budget(self):
        table = np.zeros((2,) * 6 + (3, 3, 2), int)
        table[..., 1] = np.arange(3)[:, None] + 1
        x = np.zeros((2, 4, 8, 6), int)
        a = np.zeros((2, 3, 5), int)
        a[:, 1, 0] = 1
        a[1, 2, 4] = 1
        z = p.decide(table, x, a)
        for key, stop in (("actions", 3), ("now_actions", 2)):
            np.testing.assert_array_equal(z[key][0, :stop], z[key][1, :stop])
            self.assertTrue((z[key][0, stop] != z[key][1, stop]).any())
        np.testing.assert_array_equal(z["actions"][:, -1], z["now_actions"][:, -1])
        self.assertNotIn("state", z)
