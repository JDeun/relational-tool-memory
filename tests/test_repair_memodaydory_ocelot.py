"""Small hand plans for the factual correction audit."""

import unittest
from fractions import Fraction

import rtm_repair_memodaydory_ocelot as o


class FactualCorrection(unittest.TestCase):
    def test_stop_without_measurement(self):
        row = o.audit(None)
        self.assertEqual(row["paths"], [])
        self.assertEqual(row["mass"]["all"], "0")
        self.assertEqual(o.answers([0, 1, -1]), (-1, 1, -1))

    def test_one_measurement(self):
        row = o.audit([0, None, None])
        low, high = row["paths"]
        self.assertEqual(low["before"], ["-3/4", "0", "0"])
        self.assertEqual(low["edited"], high["before"])
        self.assertEqual(low["mass"], "1/2")
        self.assertEqual(row["mass"]["changed"], "1")
        self.assertEqual(row["query_change_mass"], "1/4")
        self.assertEqual(row["mass"]["diverged"], "0")
        self.assertEqual(row["checks"], 6)

    def test_different_horizons(self):
        row = o.audit([3, None, [2, None, None]])
        self.assertEqual(row["counts"]["missing_future"], 1)
        self.assertEqual(row["counts"]["premature_stop"], 2)
        self.assertEqual(row["mass"]["missing_future"], "1/2")
        self.assertEqual(row["mass"]["premature_stop"], "1/2")
        # Conditional independence given source produces E[measurement3 * measurement2] = 9/32.
        self.assertEqual(row["paths"][2]["mass"], "41/128")
        self.assertEqual(row["paths"][2]["signs"], [1, 1])

    def test_different_arms(self):
        row = o.audit([0, [1, None, None], [2, None, None]])
        self.assertEqual(row["mass"]["changed_action"], "1")
        self.assertEqual(row["counts"]["diverged"], 4)
        self.assertEqual(row["paths"][0]["actions"], [0, 1])
        self.assertEqual(row["paths"][3]["actions"], [0, 2])

    def test_factor_swap(self):
        old, new = (2, -1), (2, 1)
        changed = o.swap(o.weights((old, (0, 1))), old, new)
        self.assertEqual(changed, o.weights((new, (0, 1))))
        self.assertEqual(sum(o.posterior(changed)), Fraction(1))
        with self.assertRaises(ValueError):
            o.swap(changed, new, (1, -1))

    def test_invalid_tree(self):
        with self.assertRaises(ValueError):
            o.audit([4, None, None])
        with self.assertRaises(ValueError):
            o.audit([0, None] * 2)
