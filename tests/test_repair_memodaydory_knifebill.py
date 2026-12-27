"""Hand calculations on one or two independent reports."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_knifebill as m


class TestKnifebill(unittest.TestCase):
    def test_negative_evidence(self):
        self.assertEqual(m.belief(-1), Q(27, 34))
        self.assertEqual(m.belief(-2), Q(27, 76))
        self.assertEqual(m.belief(1), Q(189, 190))

    def test_tie_stops(self):
        # After one negative, the next reading can flip the answer. The
        # advantage of that response has mass (49-27)/(34*8).
        plan = m.stopping(1, Q(11, 136))
        self.assertEqual(plan(1, -1), (Q(27, 34), False))
        free = m.compare(2, Q(0), limit=1)
        self.assertEqual(free["fixed"]["tests"], "0")
        self.assertEqual(free["optimal"]["tests"], "0")

    def test_two_negative_reports(self):
        x = m.compare(2, Q(1, 256), limit=2)
        self.assertEqual(x["fixed"]["positive"], "63/64")
        self.assertEqual(x["fixed"]["negative"], "49/64")
        # Only a negative first reading is followed up.
        self.assertEqual(x["optimal"]["stop"], ["0", "95/112", "17/112"])
        self.assertEqual(x["optimal"]["accuracy"], x["fixed"]["accuracy"])
        self.assertEqual(x["optimal"]["tests"], "129/112")
        self.assertEqual(x["myopic"]["tests"], "0")
        self.assertEqual(x["myopic"]["negative"], "0")
