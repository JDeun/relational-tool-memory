import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_linnet as l

SAME = ((Q(1, 2), Q(2, 3), Q(2, 3)),) * 2
DISTINCT = tuple((p, Q(2, 3), Q(2, 3)) for p in (Q(1, 3), Q(2, 3)))


class LinnetTest(unittest.TestCase):
    def test_revisit_and_start_are_distinct(self):
        state = ((1, 0), (1, 0))
        self.assertEqual(l.after(state, (1, 0), "B"), ((1, 0), (1, 1)))
        self.assertEqual(l.after(state, l.FRESH, "B"), ((0, 1), (1, 0), (1, 0)))
        self.assertEqual(l.chance(SAME[0], (1, 0)), Q(5, 9))
        self.assertEqual(l.chance(SAME[0], l.FRESH), Q(1, 2))

    def test_equal_world_ties_stop_even_when_free(self):
        score, policy = l.optimize(SAME, 2, "deploy", Q(0))
        self.assertIsNone(policy[()])
        self.assertEqual(score, Q(145, 162))
        totals = l.forward(SAME, 2, policy, Q(0))
        self.assertEqual(totals["stop_after"], [1, 0, 0])
        self.assertEqual(totals["hit"]["identify"], Q(1, 2))

    def test_one_report_exact_fee_threshold(self):
        for fee, reports in ((Q(1, 18), 0), (Q(1, 36), 1)):
            value, policy = l.optimize(DISTINCT, 1, "identify", fee)
            row = l.forward(DISTINCT, 1, policy, fee)
            self.assertEqual(row["reports"], reports)
            self.assertEqual(value, Q(1, 2) + reports * (Q(1, 18) - fee))
            self.assertEqual(row["net"]["identify"], value)

    def test_merging_forward_paths_retains_multiplicity(self):
        # Revisit only if the first report was A, otherwise stop.
        policy = {
            (): l.FRESH,
            ((1, 0),): (1, 0),
            ((0, 1),): None,
            ((2, 0),): None,
            ((1, 1),): None,
        }
        row = l.forward(DISTINCT, 2, policy, Q(1, 12))
        self.assertEqual(row["start_new"], [1, 0])
        self.assertEqual(row["reuse"], [0, Q(1, 2)])
        self.assertEqual(row["stop_after"], [0, Q(1, 2), Q(1, 2)])
        self.assertEqual(row["cost"], Q(1, 8))

    def test_fixed_ordered_sequences_and_forward_agree(self):
        policy = {
            (): l.FRESH,
            ((1, 0),): l.FRESH,
            ((0, 1),): l.FRESH,
            ((0, 1), (1, 0)): None,
            ((0, 1), (0, 1)): None,
            ((1, 0), (1, 0)): None,
        }
        totals = l.forward(DISTINCT, 2, policy, Q(0))
        self.assertEqual(totals["terminal_states"], 3)
        self.assertEqual(totals["hit"], l.fixed(DISTINCT, (1, 1))["hit"])

    def test_identification_can_cost_more_than_it_helps_deployment(self):
        rows = [l.fixed(DISTINCT, d) for d in ((), (1,))]
        outcomes = l.compare(DISTINCT, 1, Q(1, 36), rows)
        self.assertEqual(outcomes["identify"]["fixed"]["design"], (1,))
        self.assertEqual(outcomes["deploy"]["fixed"]["design"], ())
        for method in ("adaptive", "fixed"):
            self.assertEqual(
                outcomes["deployment_regret"][method]["allocation_loss"], Q(1, 36)
            )
