import unittest

import rtm_repair_memodaydory_grosbeak as r


class Bound(unittest.TestCase):
    def test_support(self):
        self.assertAlmostEqual(
            r.chord(0.65, 0.0, 1.0, 0.3, 0.7), 0.65 * 0.7**2 + 0.35 * 0.3**2
        )
        self.assertEqual(r.measured(2.0, 1.0, 0.5), (r.cdf(2.0),) * 2)

    def test_small(self):
        table = r.bounds(1.0, 1.0, n=128, steps=4)
        for i, (lo, hi) in enumerate(table):
            v = r.measured(1.0, 1.0, i / 4)
            for x, y, z in zip(lo, v, hi, strict=True):
                self.assertLessEqual(x - 1e-12, y)
                self.assertLessEqual(y, z + 1e-12)
