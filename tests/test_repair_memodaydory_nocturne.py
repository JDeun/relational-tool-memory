import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_nocturne as m


def map_score(q):
    return max(q, 1 - q)


def example(h, horizon, factor=1, uses=1):
    nodes = m.tree(h, lambda q: factor * map_score(q), horizon)
    return m.evaluate(nodes, uses, horizon)


class NocturneTests(unittest.TestCase):
    def test_one_step(self):
        row = example(0, 1, uses=16)["future"]
        self.assertTrue(row["first"])
        self.assertEqual(row["cause_accuracy"], Q(31, 50))
        self.assertEqual(row["F_net"], Q(31, 50) - Q(1, 2048))

    def test_tie_skips_calibration(self):
        # The MAP gain 3/25 scaled by 25/384 exactly cancels the fee.
        rows = example(0, 1, Q(25, 384))
        self.assertIsNone(rows["future"]["first_step"])
        self.assertEqual(rows["always"]["F_net"], rows["never"]["F_net"])

    def test_buy_for_tomorrow(self):
        rows = example(0, 2, Q(1, 20))
        self.assertEqual(rows["myopic"]["checks"], 0)
        self.assertEqual(rows["future"]["buy_negative"], 1)
        self.assertGreater(rows["future"]["F_net"], rows["myopic"]["F_net"])
        self.assertEqual(rows["future"]["defer_positive"], 0)

    def test_reset_erases_future_value(self):
        rows = example(Q(1, 2), 3, Q(1, 20))
        self.assertEqual(rows["future"]["checks"], 0)
        self.assertEqual(rows["diagnosis"]["checks"], 3)
        self.assertEqual(rows["diagnosis"]["cause_accuracy"], Q(31, 50))

    def test_two_observations(self):
        # Under persistence only two matches favor U. Under certain change
        # only a mismatch followed by a match strictly favors the current U.
        same = example(0, 2)["always"]
        switched = example(1, 2)["always"]
        final = Q(1, 2) + Q(49**2 - 37**2, 2 * 50**2)
        self.assertEqual(same["cause_accuracy"], (Q(31, 50) + final) / 2)
        self.assertEqual(switched["cause_accuracy"], Q(31, 50))

    def test_visits_weighted_by_reach(self):
        # At h=0, after a mismatch even another match cannot turn D into U.
        rows = example(0, 2)
        self.assertEqual(rows["myopic"]["checks"], 1 + Q(43, 50))
        self.assertEqual(rows["never"]["checks"], 0)
