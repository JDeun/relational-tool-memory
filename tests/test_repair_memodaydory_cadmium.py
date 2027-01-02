import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_cadmium as c


class Cadmium(unittest.TestCase):
    def test_cost_tie(self):
        d = (c.PRICE, 0, 0, 0)
        self.assertEqual(c.choose(d, False), (False,) * 4)
        self.assertEqual(c.choose(d, True), (False,) * 4)

    def test_shared_call(self):
        d = (c.PRICE / 2,) * 4
        self.assertEqual(c.choose(d, False), (False,) * 4)
        self.assertEqual(c.choose(d, True), (True,) * 4)

    def test_gain(self):
        p = {k: (Q(1, 8), (Q(k, 2),) * 4) for k in c.SIGNS}
        self.assertEqual(c.gain(Q(1, 4), (0,) * 4, p), (Q(1, 4),) * 4)

    def test_joint(self):
        new = {k: (k,) * 4 for k in c.SIGNS}
        for shared, expected in [(True, Q(3, 4)), (False, Q(3, 4) ** 4)]:
            hits, joint = c.evaluate(
                (1, 1, 1), (1,) * 4, (0,) * 4, new, (True,) * 4, shared, "fresh", -1
            )
            self.assertEqual(hits, (Q(3, 4),) * 4)
            self.assertEqual(expected, joint)

    def test_known_copy(self):
        for mode, hit in [("copy", 1), ("blind", 0)]:
            hits, joint = c.evaluate(
                (1, 1, 1),
                (1,) * 4,
                (0,) * 4,
                {-1: (-1,) * 4},
                (True,) * 4,
                True,
                mode,
                -1,
            )
            self.assertEqual(hits, (hit,) * 4)
            self.assertEqual(joint, hit)

    def test_fixes(self):
        state = c.empty()
        c.add(state, Q(1, 4), 1, Q(1, 2), True, c.PRICE)
        self.assertEqual(state["lose"], Q(1, 8))
        self.assertEqual(state["net"], -Q(1, 8) - c.PRICE / 4)
