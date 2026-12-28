import unittest

import rtm_repair_memodaydory_meadowwren as m


class Check(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(m.accept(1, 0, 1), 0)

    def test_distribution(self):
        self.assertEqual(sum(m.law(3, 5, 2).values()), m.t.DEN**2)
