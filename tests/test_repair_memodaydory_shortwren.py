import unittest

import rtm_repair_memodaydory_shortwren as s


class Rate(unittest.TestCase):
    def test_inverse(self):
        self.assertEqual(s.calibrate(s.Q(7, 32)), s.Q(1, 8))
        x = dict.fromkeys(s.WORLD, s.Q(0))
        x[s.WORLD[0]] = s.Q(1)
        p = s.apply(x, s.Q(1, 8))
        self.assertEqual(p[s.WORLD[0]], s.Q(2401, 4096))
        self.assertEqual(s.apply(p, s.Q(1, 8), True), x)
