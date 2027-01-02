import unittest

import rtm_repair_memodaydory_seedfinch as s


class Matches(unittest.TestCase):
    def test_pure(self):
        t = s.table(s.Q(1), s.Q(0), s.Q(1), s.Q(0))
        self.assertEqual(t[0, 0, 0], 1)
        self.assertIsNone(s.solve(t, s.Q(1), True))
