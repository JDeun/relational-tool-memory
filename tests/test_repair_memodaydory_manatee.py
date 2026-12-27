import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_manatee as m


class SmallChecks(unittest.TestCase):
    def test_single_marginal(self):
        odds = (3, 2)
        for command in (0, 1, 2):
            for bit in (0, 1):
                self.assertEqual(m.update(odds, ((command, bit),)), odds)

    def test_xor_posterior(self):
        odds = (3, 2)
        positive = m.update(odds, ((3, 1),))
        self.assertGreater(Q(*positive), Q(*odds))
        self.assertEqual(m.update(odds, ((3, 1), (3, 0))), odds)

    def test_partial_tree(self):
        plan = m.p.Plan(0, -1, 3, ((1,),) * 4)
        paths = list(m.leaves(plan))
        self.assertEqual(len(paths), 3)
        for h in range(2):
            self.assertEqual(
                sum(Q(m.masses(path)[h], m.BASE * 8 ** len(path)) for path in paths), 1
            )

    def test_alternate_prior(self):
        row = m.study((3, 2), 2)
        self.assertGreaterEqual(Q(row["future_minus"]["forget"]["mixture"]), 0)
        self.assertEqual(row["policies"]["forget"]["mixture"]["new_plan"], "0")
