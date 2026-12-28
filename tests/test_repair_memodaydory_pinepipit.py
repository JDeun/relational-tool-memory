import unittest

import rtm_repair_memodaydory_pinepipit as t


class Choice(unittest.TestCase):
    def test_neutral(self):
        row = t.solve(t.E, t.Q(1), t.Q(0))
        self.assertEqual(row[3], t.Q(1, 2))
        self.assertEqual(row[-2], t.Q(2, 5))

    def test_equal(self):
        self.assertFalse(t.solve(t.Q(1, 20), t.Q(7, 31), t.Q(1, 20))[-1])
