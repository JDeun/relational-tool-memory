import unittest

import rtm_repair_memodaydory_lychee as l


class TestLychee(unittest.TestCase):
    def test_homogeneous(self):
        kw = (8, 9, 11, 1, 1)
        self.assertEqual(l.value(kw, (9, 6)), 3 * l.value(kw, (3, 2)))

    def test_perfect(self):
        kw = (16, 16, 15, 1, 0)
        self.assertEqual(l.value(kw, (1, 1)), 2 * l.UNIT)

    def test_passive(self):
        for u in (-1, 1):
            self.assertEqual(
                l.predictive(1, 0, (1, 0), u, 1), l.predictive(1, 0, (0, 1), u, 1)
            )
            self.assertNotEqual(
                l.predictive(1, 0, (1, 0), u, -1), l.predictive(1, 0, (0, 1), u, -1)
            )
