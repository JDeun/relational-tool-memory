"""Three handmade histories. No access to the REEF population."""

import json
import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_bight as b


class Bight(unittest.TestCase):
    def setUp(self):
        # One high-gain history and two tied lower-gain histories with
        # unequal masses and different preferred observations.
        self.entries = [
            b.Entry("a", F(1, 4), "E0", F(1, 5), F(1, 2), F(1, 4), F(21, 100)),
            b.Entry("a", F(1, 4), "C", F(1, 10), F(1, 2), F(1, 4), F(23, 100)),
            b.Entry("b", F(1, 2), "W", F(1, 10), F(1, 2), F(1, 4), F(24, 100)),
        ]
        self.hist = b.histogram(self.entries)
        self.fixed = {
            "trust": {"accuracy": F(55, 100), "calls": F(3, 5)},
            "ignore": {"accuracy": F(56, 100), "calls": F(4, 5)},
            "reverse": {"accuracy": F(1, 2), "calls": F(9, 10)},
        }

    def test_mixed_boundary_and_dual(self):
        out = b.budget(self.entries, self.hist, self.fixed, F(1, 2))
        self.assertEqual(out["dualGain"], F(3, 40))
        self.assertTrue(out["dualExact"])
        optimal = out["optimal"]
        self.assertTrue(optimal["strictVsAll"])
        self.assertEqual(optimal["boundaryG"], F(1, 10))
        self.assertEqual(optimal["boundaryFraction"], F(1, 3))
        self.assertEqual(optimal["accuracy"], F(23, 40))
        self.assertEqual(optimal["calls"], F(1, 2))
        self.assertEqual(optimal["actions"]["C"], F(1, 12))
        self.assertEqual(optimal["actions"]["W"], F(1, 6))
        self.assertEqual(optimal["brier"], F(71, 300))
        self.assertEqual(optimal["actionBrier"]["C"], F(23, 100))
        self.assertIsNone(optimal["actionBrier"]["E1"])
        self.assertEqual(optimal["bySignal"]["a"]["calls"], F(2, 3))
        self.assertEqual(optimal["bySignal"]["b"]["calls"], F(1, 3))
        conservative = out["conservative"]
        self.assertEqual(
            conservative, b.evaluate(self.entries, self.fixed, F(1, 10), F(0))
        )
        self.assertEqual(conservative["calls"], F(1, 4))
        self.assertEqual(conservative["accuracy"], F(11, 20))
        self.assertFalse(conservative["strictVsAll"])
        with self.assertRaises(ArithmeticError):
            b.dual(self.hist, F(1, 2), F(1, 5))

    def test_budget_edge_cases(self):
        for cap in (F(0), F(1, 4), F(1)):
            out = b.budget(self.entries, self.hist, self.fixed, cap)
            self.assertEqual(out["optimal"], out["conservative"])
            self.assertEqual(out["optimal"]["calls"], cap)
        # If only the highest gain has positive mass, ignore spare budget.
        partial = {F(1, 5): F(1, 4)}
        self.assertEqual(b.boundary(partial, F(1)), (0, 0))
        self.assertEqual(b.dual(partial, F(1), F(0)), F(1, 20))
        self.assertEqual(b.dual({}, F(1), F(0)), 0)

    def test_joint_existence_and_strictness(self):
        yes = b.dominance(self.entries, self.hist, self.fixed)
        self.assertTrue(yes["possible"])
        self.assertLess(yes["witness"]["calls"], F(3, 5))
        self.assertGreater(yes["witness"]["accuracy"], F(56, 100))
        self.assertTrue(yes["witness"]["strictVsAll"])
        self.assertEqual(
            json.loads(json.dumps(yes, default=str))["minFixedCalls"], "3/5"
        )
        self.fixed["ignore"]["accuracy"] = yes["bestAtMinFixedCalls"]
        self.assertFalse(b.dominance(self.entries, self.hist, self.fixed)["possible"])
        self.fixed["ignore"] = {"accuracy": F(0), "calls": F(0)}
        self.assertFalse(b.dominance(self.entries, self.hist, self.fixed)["possible"])
