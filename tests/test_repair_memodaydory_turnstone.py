import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_turnstone as t

TOY = Q(1, 2), Q(3, 4), Q(3, 4)


class TurnstoneTest(unittest.TestCase):
    def test_report_swap_detects_posterior_ties(self):
        self.assertEqual(t.swap(t.swap(TOY)), TOY)
        rows = t.check_words(TOY, 2)
        self.assertEqual([r["tied_k"] for r in rows], [[0], [], [1]])
        self.assertEqual(t.masses(TOY, 2, 1), (Q(3, 32), Q(3, 32)))

    def test_first_forced_channel_is_tied_not_unique(self):
        row = t.conflict(TOY, Q(3, 4), Q(0), 1)
        self.assertEqual(row["first"], "A")
        self.assertEqual(row["first_ties"], ("A", "B"))
        self.assertEqual(row["hit"], Q(5, 8))
        self.assertEqual(row["fixed"]["ties"], ["A", "B"])
        flipped = t.conflict(TOY, Q(1, 4), Q(0), 1)
        self.assertEqual(flipped["tree"], ("A", "B", "A"))
        self.assertEqual(flipped["net"], row["net"])

    def test_stop_before_probe_on_equal_net(self):
        row = t.conflict(TOY, Q(3, 4), Q(1, 8), 1)
        self.assertEqual(row["first_ties"], ("stop", "A", "B"))
        self.assertEqual(row["first"], "stop")
        self.assertEqual(row["fixed"]["plan"], "")
        self.assertEqual(row["probes"], 0)

    def test_no_information_about_target(self):
        row = t.conflict(TOY, Q(1, 2), Q(0), 2)
        self.assertEqual(row["first"], "stop")
        self.assertEqual(row["hit"], Q(1, 2))
        self.assertEqual(row["stop_after"], [1, 0, 0])

    def test_uniform_signals_charge_on_conflicts_only(self):
        row = t.compare(TOY, 1, Q(1, 32), 1)
        self.assertEqual(row["no_probe"], Q(3, 4))
        self.assertEqual(row["known_device"], Q(7, 8))
        self.assertEqual(row["adaptive"]["probes"], Q(1, 2))
        self.assertEqual(row["adaptive"]["hit"], Q(13, 16))
        self.assertEqual(row["adaptive"]["net"], Q(51, 64))
        self.assertEqual(row["gain_over_fixed"], 0)

    def test_asymmetric_forced_device_reverses_world_order(self):
        env = Q(1, 3), Q(2, 3), Q(5, 6)
        for left, right in zip(t.paths(env, "A"), t.paths(env, "B"), strict=True):
            self.assertEqual(left, right[::-1])
        self.assertEqual(len(t.designs(2)), 6)
        self.assertEqual(t.fixed(env, Q(1), "B"), Q(3, 4))
