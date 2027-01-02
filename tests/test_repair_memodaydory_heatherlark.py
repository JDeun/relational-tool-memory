import unittest

import numpy as np
import rtm_repair_memodaydory_heatherlark as r


class Calibration(unittest.TestCase):
    def test_no_lookahead(self):
        x = np.ones((4, 2, 6))
        for key in r.PLANS:
            q = x.copy()
            q[2:] = -1
            a, b = r.plan(x, key)
            c, d = r.plan(q, key)
            self.assertTrue(
                np.array_equal(a[:2], c[:2]) and np.array_equal(b[:2], d[:2])
            )
            self.assertEqual(d.sum(), 12)

    def test_recheck(self):
        x = np.ones((4, 2, 6))
        x[1, 0, 0] = -1
        self.assertEqual(r.plan(x, "adaptive")[1][1, 0], 2)

    def test_private(self):
        v = r.assess(
            r.draw(np.random.default_rng(77959011), "inhibit", "private", 32), "private"
        )
        self.assertTrue(all(row[0] is None for row in v.values()))
