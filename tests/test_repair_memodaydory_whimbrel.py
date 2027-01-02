import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_whimbrel as w


class WhimbrelTest(unittest.TestCase):
    def test_intersection_and_dual_weights_differ(self):
        lines = ((6, -2), (-1, 3), (1, 1))
        bound, prior = w.envelope(lines)
        self.assertEqual((bound, prior), (Q(4, 3), Q(5, 12)))
        self.assertEqual(
            w.witness(lines, bound, prior),
            [(lines[0], Q(1, 3)), (lines[1], Q(2, 3))],
        )

    def test_pure_boundary_and_parallel_lines(self):
        lines = ((3, 4), (1, 2))
        bound, x = w.envelope(lines)
        self.assertEqual((bound, x), (3, 1))
        self.assertEqual(w.witness(lines, bound, x), [(lines[0], 1)])

    def test_one_epoch_has_no_probe_value(self):
        # Even on a copy, P(good)=45/58, enough to choose action 2.
        plan = w.response(1, Q(0), Q(1, 2))
        self.assertEqual(w.encode(plan.tree), "N2")
        expected = Q(15 * 298 - 302, 16 * 32768)
        for gain in plan.gains:
            self.assertEqual(Q(gain, w.scale(1)), expected)
        result = w.game(1, Q(1, 1024))["solution"]
        self.assertEqual(result["guarantee"], 0)

    def test_reopen_counts_first_positive_action_after_ignoring(self):
        tree = ((0, ((1, ()),)), (1, ((0, ()),)))
        self.assertEqual(w.encode(tree), "P0N11N0")
        for world in w.WORLDS:
            row = w.forward(tree, world, Q(1, 512))
            self.assertEqual(row["audits"], 1)
            self.assertEqual(row["checks"], 1)
            self.assertEqual(row["resets"], Q(13, 32))
            self.assertEqual(row["reopen"], Q(99, 128))

    def test_unobserved_transition_changes_value(self):
        plan = w.response(2, Q(1, 1024), Q(1, 2), no_audit=True)
        self.assertEqual(w.encode(plan.tree), "N2N2")
        # The second good-state probability is 15/16 or 23/32.
        for i, q in enumerate((Q(15, 16), Q(23, 32))):
            gain = (600 * (Q(15, 16) + q) - 604) / (2 * 32768)
            self.assertEqual(Q(plan.gains[i], w.scale(2)), gain)
            actual = w.forward(plan.tree, w.WORLDS[i], Q(1, 1024))
            self.assertEqual(actual["net"], Q(3, 4) + gain)
