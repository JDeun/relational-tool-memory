import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_nadir as n


class ToyBook:
    """F predicts the MAP cause, paying only for its mandatory report."""

    def evaluate(self, belief, truth):
        hit = truth if belief >= n.HALF else 1 - truth
        return hit, 0, 0, hit - n.COST


class NadirTest(unittest.TestCase):
    def test_transition_before_report(self):
        stay, switch = n.branches((2, 3), Q(1, 16), 1)
        self.assertEqual(stay, (30 * 49, 45 * 37))
        self.assertEqual(switch, (3 * 49, 2 * 37))

    def test_mixture_pools_joint_mass(self):
        # A match followed by a mismatch under h=0, 1/16 and 1.
        states = {
            0: (49 * 16, 481 * 16),
            n.FIXED: (772, 604 * 13),
            1: (37 * 16, 637 * 16),
        }
        ignore, latest, static, fixed, mixture = n.beliefs(states, 0)
        self.assertEqual(ignore, Q(1, 2))
        self.assertEqual(latest, Q(1, 14))
        self.assertEqual(static, Q(49, 530))
        self.assertEqual(fixed, Q(772, 8624))
        self.assertEqual(mixture, Q(2148, 27888))
        self.assertNotEqual(mixture, (static + fixed + Q(37, 674)) / 3)

    def test_stationary_start(self):
        first = list(n.prefixes((Q(0), n.FIXED, Q(1)), 1))
        self.assertEqual(len(first), 2)
        for (_, states, _, common), p in zip(first, (Q(1, 14), Q(49, 86)), strict=True):
            self.assertEqual(common[1:], (p,) * 4)
            self.assertTrue(all(n.posterior(pair) == p for pair in states.values()))

    def test_tie_cost_and_brier(self):
        values = dict(
            zip(n.METRICS, n.conditional_scores(ToyBook(), n.HALF), strict=True)
        )
        self.assertEqual(values["accuracy"], (1, 0))
        self.assertEqual(values["brier"], (Q(1, 4), Q(1, 4)))
        self.assertEqual(values["net"], (Q(126, 128), -Q(2, 128)))

    def test_independent_second_report(self):
        rows = n.evaluate(ToyBook(), (Q(0), n.FIXED, n.HALF, Q(1)), 2)
        by_key = {(r["h"], r["method"]): r for r in rows}
        oracle = by_key["1/2", "known"]
        self.assertEqual(oracle["last"], by_key["1/2", "latest"]["last"])
        self.assertEqual(oracle["overall"]["accuracy"], Q(49 + 13, 100))
        self.assertEqual(oracle["last"]["brier"], (Q(49 * 37, 86) + Q(13, 14)) / 100)
        self.assertIsNone(by_key["0", "fixed"]["switch"])
        self.assertIsNone(by_key["1", "known"]["stay"])
        self.assertEqual(by_key["0", "known"]["last"], by_key["0", "static"]["stay"])
        self.assertEqual(by_key["1", "known"]["last"], by_key["1", "known"]["switch"])
