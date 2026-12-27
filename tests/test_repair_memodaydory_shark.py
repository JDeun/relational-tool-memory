import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_shark as s


class Diagnostics(unittest.TestCase):
    def test_channel(self):
        plan = s.Plan(-1, 1, -1)
        self.assertEqual(plan.code(), "-+-")
        self.assertEqual(plan.second(-1), 1)
        self.assertEqual(plan.second(1), -1)

    def test_high_channel(self):
        plan = s.Plan(-1, 1, -1)
        value = s.exposed((-1, 1), plan)
        self.assertEqual(value, s.Score(Q(7, 8), Q(27, 32), Q(49, 64)))
        self.assertEqual(value, s.direct(Q(), Q(1), plan))

    def test_fixed(self):
        self.assertEqual(s.direct(Q(1, 4), Q(1, 3), s.Plan(1, -1, -1)).final, Q(3, 4))

    def test_independent_diagnostic(self):
        _, wire = s.posterior("A", -1)
        self.assertEqual(wire[1, 1] + wire[-1, 1], s.PROB[1])

    def test_threshold_tie(self):
        ranges = s.winning_intervals({"x": Q(), "y": Q(1, 8)}, {"x": Q(), "y": Q(3, 8)})
        self.assertEqual(ranges, {"x": [1, 3], "y": [3, None]})

    def test_rounding(self):
        ranges = s.winning_intervals(
            {"x": Q(), "y": Q(1, 8), "z": Q(1, 8)},
            {"x": Q(), "y": Q(5, 16), "z": Q(3, 8)},
        )
        self.assertEqual(ranges, {"x": [1, 2], "y": [3, None]})
