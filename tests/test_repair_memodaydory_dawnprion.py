import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_dawnprion as t


class Boundary(unittest.TestCase):
    def test_threshold(self):
        for e in (Q(1, 4), Q(1, 10), Q(1, 5)):
            r = e * (1 - e)
            self.assertFalse(t.bound(r, e)["overrule"])
            self.assertTrue(t.bound(r / 2, e)["overrule"])
            self.assertTrue(t.bound(r, e)["arbitrary"])
            self.assertTrue(t.bound(e, e)["tie"])
