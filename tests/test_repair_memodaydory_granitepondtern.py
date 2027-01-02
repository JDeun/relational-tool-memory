import unittest

import numpy as np
import rtm_repair_memodaydory_granitepondtern as a


class Policies(unittest.TestCase):
    def test_all_sizes(self):
        for k in range(8):
            s = 209956001 + k
            R, _, _, _, ask, _ = a.normal(s, k)
            (x, r, y), held, _ = a.observations(s, R, ask)
            self.assertFalse(held[r].any())
            self.assertEqual(len(x), 384)
            self.assertEqual(len(y), 384)
            self.assertLessEqual(np.ptp(held.reshape(2, -1).sum(1)), 1)

    def test_policies(self):
        s = 209956012
        trained = a.core.a.c.fit(s + 50)
        for k in (0, 4, 7):
            row = a.trial(s + 100 * k, k, trained, a.core.sensor.learn(s), 60)
            self.assertEqual(row["info"]["vsfourfree"][:2], [384, 384])
            self.assertEqual(len(row["info"]["unseen"]), 36)
            self.assertEqual(row["scores"]["directfit"], row["scores"]["protected"])
