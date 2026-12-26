import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_blackcap as b

TOY = b.devices((Q(2, 3), Q(3, 4), Q(3, 4)))


class BlackcapTest(unittest.TestCase):
    def test_common_changes_keep_target_and_force_distinct(self):
        self.assertEqual(TOY["11"], (Q(1, 3), Q(1, 4), Q(3, 4)))
        self.assertEqual(b.rates(TOY, "A")[:2], (Q(3, 4), Q(3, 4)))
        self.assertEqual(b.rates(TOY, "T")[:2], (Q(3, 4), Q(1, 4)))
        prior = b.prior(TOY, 0, 0)
        yes, no = b.split(prior, b.rates(TOY, "T"))
        self.assertEqual(b.stop(yes), (Q(1, 4), "a"))
        self.assertEqual(b.stop(no), (Q(1, 4), "a"))

    def test_repeated_target_does_not_resample_channel(self):
        p = b.prior(TOY, 0, 0)
        one, _ = b.split(p, b.rates(TOY, "T"))
        two, _ = b.split(one, b.rates(TOY, "T"))
        self.assertEqual(sum(two), Q(5, 16))
        self.assertEqual(two, b.prior(TOY, 2, 2))

    def test_delayed_value_requires_both_actions(self):
        # With no prior reports, compare one target report with a forced
        # reference. Two independent 3/4 channel reports agree with
        # probability 5/8 when they come from the same channel.
        row = b.compare(TOY, 0, 2, Q(0))
        plan = row["methods"]["adaptive"]
        self.assertEqual(plan["first_by_k"], ["T"])
        self.assertEqual(plan["mean"]["hit"], Q(13, 16))
        self.assertEqual(plan["mean"]["probes"], 1)
        for k in ("mixed", "myopic_stop", "none_can_change"):
            self.assertEqual(plan["mean"][k], Q(1, 2))
        self.assertTrue(row["strict_over_both"])
        self.assertEqual(set(row["adaptive_minus"].values()), {Q(1, 16)})

    def test_fee_indifference_stops(self):
        plan = b.evaluate(TOY, 0, 2, Q(1, 16), "adaptive")
        self.assertEqual(plan["first_by_k"], ["stop"])
        self.assertEqual(plan["mean"]["net"], Q(3, 4))
        self.assertEqual(plan["mean"]["probes"], 0)

    def test_a_before_b_if_forced_probes_tie(self):
        plan = b.evaluate(TOY, 1, 1, Q(1, 32), "adaptive")
        self.assertEqual(plan["first_by_k"], ["A", "A"])
        self.assertEqual(plan["mean"]["cost"], Q(1, 64))
        self.assertEqual(plan["mean"]["net"], Q(51, 64))

    def test_world_scores_use_the_same_leaf(self):
        plan = b.evaluate(TOY, 0, 0, Q(0), "forced")
        self.assertEqual(plan["by_world"]["00"]["hit"], Q(5, 6))
        self.assertEqual(plan["by_world"]["10"]["hit"], Q(2, 3))
