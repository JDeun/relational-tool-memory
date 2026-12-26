import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_tungsten as w


class TestTungsten(unittest.TestCase):
    def test_signed(self):
        self.assertEqual(w.terms(Q(5, 8), 1, Q(1, 8), False), (-Q(1, 4), Q(1, 8)))

    def test_hidden(self):
        for p in (Q(1, 8), Q(7, 8)):
            for b in (0, 1):
                self.assertEqual(w.terms(p, b, Q(3, 4), True), (Q(3, 8), Q(3, 8)))

    def test_change(self):
        self.assertEqual(w.delta_hit(0, 1, Q(7, 8)), Q(3, 4))
        self.assertEqual(w.delta_hit(1, 0, Q(7, 8)), -Q(3, 4))
        self.assertEqual(w.delta_hit(1, 1, Q(7, 8)), 0)

    def test_omit_unreachable(self):
        case = {(): (1, 2), (("R", 0),): (0, 0), (("R", 1),): (1, 2)}
        self.assertEqual(
            list(w.terminals(case, ("R", 1, 0))), [((("R", 1),), 0, (1, 2))]
        )

    def test_midpoint(self):
        law = w.t.Law()
        for hidden in (False, True):
            x = w.check(law, Q(1, 2), 0, Q(1, 8), Q(1, 1024), hidden)
            self.assertEqual(x["net"], 0)
            self.assertEqual(x["zero_leaves"], 8)
            self.assertEqual(x["zero_read"], 0)

    def test_uninformative(self):
        x = w.check(w.t.Law(shift=Q(1, 2)), Q(1), 0, Q(1, 8), Q(1, 32), True)
        self.assertEqual(x["net"], Q(7, 32))
        self.assertEqual(x["flip_net"], -Q(1, 16))
        self.assertEqual(x["change_mass"], Q(1, 2))
