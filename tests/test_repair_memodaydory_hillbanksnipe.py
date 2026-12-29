import unittest

import numpy as np
import rtm_repair_memodaydory_hillbanksnipe as m


class TestPreserve(unittest.TestCase):
    def test_before_checks(self):
        z = 205756001
        trained = m.a.c.fit(z + 50)
        for k in (0, 1, 4, 7):
            row = m.trial(z + 100 * k, k, trained, 96)
            for key in ("frozen", "original"):
                self.assertEqual(row["info"]["safe" + key][3], 0)

    def test_constant(self):
        z = np.ones(8) * 0.5
        a, g = m.expected.policy(z, 0.74, np.arange(8) + 1, z, z, z, 0.001)
        np.testing.assert_array_equal(a, 0)
        np.testing.assert_array_equal(g, 0)
