"""Hand arithmetic only, independent of the WINDLASS evaluation grid."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_windlass as w


class Windlass(unittest.TestCase):
    def test_history_multiplicities(self):
        rows = dict(w.histories(2))
        self.assertEqual(rows[1, 1, 0], (2 * 81 * 54, 0, 2 * 64 * 64, 0))
        self.assertEqual(
            tuple(map(sum, zip(*rows.values(), strict=True))), (144**2,) * 4
        )

    def test_transfer_preserves_rates(self):
        self.assertEqual(w.transition((3, 1, 2, 4), F(1, 3)), (5, 7, 10, 8))
        self.assertEqual(w.product_weights((3, 1, 2, 4)), (20, 20, 30, 30))

    def test_fixed_rate(self):
        weights, rows = w.mean_laws((1, 0, 0, 1))
        self.assertEqual(weights, (1, 1))
        self.assertEqual(rows[0], (17 * 17, 17 * 7, 17 * 7, 7 * 7))
        self.assertEqual(rows[1], (17 * 24, 0, 0, 7 * 24))

    def test_tie_and_recheck(self):
        # A quarter copying probability at p=1/3 gives equal action values
        # before the check, then either matching probe supports OR=0.
        policy, gain = w.decision((3, 1), w.LAWS[2:])
        self.assertEqual(policy, w.Plan(1, (0, 1, 1, 0), True))
        self.assertEqual(gain, F(1, 27))

    def test_probe_cost_only_once(self):
        policy = w.Plan(1, (0, 1, 1, 0), True)
        reference = w.Plan(1, (1, 1, 1, 1), False)
        selective = w._score(2, policy, reference, "selective")
        always = w._score(2, policy, reference, "always")
        self.assertEqual(selective[0], always[0])
        self.assertEqual(selective[2], 144**2)
        self.assertEqual(always[2], 4 * 144**2)
        self.assertEqual(selective[3], 80 * 64)
        self.assertEqual(selective[4], 80 * 80)
        self.assertEqual(selective[5], 80 * 144)
