"""Hand arithmetic on independent binary probes. No sweep is executed."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_bufflehead as s


class ProbeChecks(unittest.TestCase):
    def test_deterministic_opposite_commands(self):
        # Here the source is the answer itself and neither command probe helps.
        expected = (F(1, 2), F(59, 64), F(31, 64), F(31, 64))
        self.assertEqual(s.utility(4, 1, 0, 1), expected)
        self.assertEqual(s.utility(4, 15, 0, 1), expected)
        self.assertEqual(s.utility(4, 6, 1, 0)[1], F(39, 64))
        self.assertEqual(s.utility(4, 10, 1, 0)[1], F(39, 64))

    def test_identical_unknown_probabilities_and_ties(self):
        # A or B yields 1/2 * 7/8 + 1/2 * 1/2 before inspection cost.
        net = s.utility(4, 1, F(1, 2), F(1, 2))
        self.assertEqual(net, (F(1, 2), F(31, 64), F(43, 64), F(43, 64)))
        self.assertEqual(s.best(net), 2)
        self.assertEqual(s.best((1, 1, 1, 1)), 0)
        self.assertEqual(s.best((0, 1, 1, 1)), 1)
        self.assertEqual(s.best((1, 1)), 0)

    def test_remaining_reading_changes_preferred_probe(self):
        # Given A=0, B=0 or 1/2 needs no probe. B=1 makes the source valuable.
        choice = s.given_first(4, 1, 0, 0, (1, 1, 1))
        self.assertEqual(choice.actions, (0, 0, 1))
        self.assertEqual(choice.scores[1], F(63 + 47 + 59, 192))
        self.assertEqual(choice.values, (F(3, 4), F(3, 4), F(169, 192), F(171, 192)))
        self.assertEqual(choice.upper - choice.scores[1], F(1, 96))

    def test_mean_picks_action_but_does_not_supply_final_value(self):
        # Mean B is 13/16. The true net under the three remaining readings
        # is distinct from the estimated utility at this mean.
        choice = s.given_first(4, 1, 0, 0, (1, 1, 6))
        self.assertEqual(choice.actions, (0, 1, 1))
        self.assertEqual(choice.values[1], F(63 + 47 + 6 * 59, 512))
        self.assertNotEqual(choice.values[1], s.utility(4, 1, 0, F(13, 16))[1])
        self.assertEqual(s.given_first(4, 1, 1, 0, (1, 1, 6)).values, choice.values)

    def test_first_probability_mass_and_strict_decision(self):
        # At equal source mass only the zero first value guarantees a
        # negative decision, including a tie on the unseen upper endpoint.
        p = s.settle(4, 0, (6, 1, 1))
        self.assertIsInstance(p, F)
        self.assertEqual(p, F(3, 4))
        self.assertEqual(s.settle(5, 0, (1, 1, 1)), 0)
        self.assertEqual(s.settle(5, 1, (3, 1, 3)), F(6, 7))

    def test_first_order_aggregation(self):
        # Each A reading is deterministic under this degenerate hand example.
        masses = ((1, 0, 0), (1, 1, 1))
        leaves, values = s.evaluate(4, 1, 0, masses)
        self.assertEqual(values, leaves[0].values)
        self.assertEqual(values[-1], s.evaluate(4, 1, 1, masses)[1][-1])
        tally = s.Order()
        tally.add(leaves, values, {})
        report, examples = tally.report()
        self.assertEqual(
            report["expected"]["midpointVsInformed"]["maxRegret"], F(25, 192)
        )
        self.assertEqual(examples["expected"]["informedVsBoth"]["regret"], F(1, 96))


if __name__ == "__main__":
    unittest.main()
