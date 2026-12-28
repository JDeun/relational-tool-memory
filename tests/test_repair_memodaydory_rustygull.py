import unittest

import rtm_repair_memodaydory_rustygull as t


class Calibration(unittest.TestCase):
    def test_zero(self):
        p = (t.Q(1), t.Q(0), t.Q(0), t.Q(0))
        o = t.observed(p, t.Q(1, 10), t.Q(1, 4), False)
        self.assertEqual(sum(o.values()), 1)
        self.assertEqual(t.recover(o)[0], p)
