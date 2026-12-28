import unittest

import rtm_repair_memodaydory_tawnytern as t


class Stable(unittest.TestCase):
    def test_two(self):
        a = t.law(0, 1, t.Q(1))
        b = t.law(1, t.Q(7, 17), t.Q(17, 18))
        self.assertEqual(t.moments(a)[:3], t.moments(b)[:3])
        self.assertNotEqual(a, b)
        self.assertNotEqual(t.solve(a), t.solve(b))
        self.assertIsNone(t.solve(t.law(0, 0, t.Q(3, 5))))
