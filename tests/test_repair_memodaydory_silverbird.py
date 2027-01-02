import unittest

import rtm_repair_memodaydory_silverbird as s


class Meter(unittest.TestCase):
    def test_limits(self):
        self.assertEqual(s.gain(s.Q(1, 8)), 0)
        a = s.infer([s.Q(7, 8), s.Q(7, 8), s.Q(49, 64), s.Q(1), s.Q(1), s.Q(1)])
        self.assertEqual(a["squared"], [1, 1, 1])
