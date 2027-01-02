import unittest

import rtm_repair_memodaydory_topaz as t


class TestTopaz(unittest.TestCase):
    def test_prior(self):
        self.assertEqual(t.likelihood(t.Q(1, 4), t.Q(0), 0, 0, 0), (t.SCALE,) * 4)

    def test_impossible(self):
        a, b, c, d = t.likelihood(t.Q(1, 4), t.Q(0), 1, 1, 0)
        self.assertEqual((a, b, c, d), (3 * t.SCALE // 16,) * 2 + (0, 0))

    def test_repeat(self):
        p = t.likelihood(t.Q(1, 4), t.Q(0), 0, 2, 0)
        self.assertEqual(p[3], t.SCALE * 3 // 4)

    def test_missing(self):
        p = t.likelihood(t.Q(1, 4), t.Q(1, 4), 0, 0, 2)
        self.assertEqual(p, (t.SCALE // 16,) * 4)

    def test_fee(self):
        self.assertEqual(t.purchase([(2, 1, 100, 0)], 3, 5), ((2, 1, 90, 2),))

    def test_tie(self):
        x = ((1, 2, 3, 4),)
        self.assertEqual(t.choose([x, ((1, 0, 3, 0),)], (1,)), x)
