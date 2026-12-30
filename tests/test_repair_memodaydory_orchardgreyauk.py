import unittest

import numpy as np
import rtm_repair_memodaydory_orchardgreyauk as m


class Test(unittest.TestCase):
    def test_zero(self):
        for n in range(33):
            for k in range(n + 1):
                y = np.r_[np.ones(n), np.zeros(32 - n)]
                x = y.copy()
                x[:k] *= -1
                a, b, c, d = m.trust(y, x)
                self.assertEqual((a, b), (n, k))
                self.assertAlmostEqual(
                    c / d, 1.0 - 2.0 * (k + 1) / (n + 2) * (1 if k else 1 / (n + 2))
                )

    def test_order(self):
        r = np.arange(256)
        self.assertEqual(list(m.selected(True, r, r)), [*range(32, 64), *range(32)])
        self.assertEqual(list(m.selected(False, r, r)), list(range(64)))

    def test_device(self):
        for k in range(2):
            x = m.device(221956001 + 100 * k, k)
            self.assertEqual(x[5][4], x[6][4])
            self.assertLessEqual(x[4], x[2])
