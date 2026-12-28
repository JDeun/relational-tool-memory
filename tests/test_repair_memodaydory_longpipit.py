import unittest

import rtm_repair_memodaydory_longpipit as t


class Three(unittest.TestCase):
    def test_moments(self):
        m = t.law(t.ENV[0], t.Q(1, 2), t.Q(1), t.Q(0))
        self.assertEqual(m[3], (t.Q(3, 8), t.Q(1, 4)))
        self.assertEqual(t.solve(m), (*t.ENV[0], t.Q(1, 2), t.Q(1)))
