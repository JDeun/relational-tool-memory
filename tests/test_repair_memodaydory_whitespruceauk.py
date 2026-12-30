import unittest

import numpy as np
import rtm_repair_memodaydory_whitespruceauk as x


class Restore(unittest.TestCase):
    def test_edit(self):
        a = np.arange(384) % 3 - 1
        b = x.edited((None, None, a))[2]
        np.testing.assert_array_equal(x.edited((None, None, b))[2], a)
        self.assertEqual(np.count_nonzero(a != b), 11)

    def test_again(self):
        s = 209156001
        train = x.core.a.c.fit(s + 50)
        for j in (1, 4, 6):
            row = x.trial(s + 100 * j, j, train, x.core.sensor.learn(s), 72)
            self.assertEqual(row["info"]["revision"][5:7], [384, 384])
            self.assertEqual(row["scores"]["repeated"], row["scores"]["editlog"])
            self.assertEqual(len(row["info"]["unseen"]), 16)
