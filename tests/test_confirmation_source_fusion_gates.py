"""Synthetic checks for the registered R5676 mechanism and cost thresholds."""

import json
import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_fusion_gates as m


class FusionGates(unittest.TestCase):
    def setUp(self):
        self.y = np.tile([0, 1], 16).astype(np.int8)
        self.p = np.broadcast_to(self.y, (3, 5, 9, 32)).astype(np.float64)
        self.p[:, 3] = 1 - self.p[:, 3]
        self.p[:, :, 7] = 1 - self.p[:, :, 7]
        self.cost = np.full((3, 2, 11), 0.2)
        self.cost[..., 0] = 0.1

    def test_labels_and_threshold_ties(self):
        d = m.mechanism(self.p, self.y)
        json.dumps(d, allow_nan=False)
        self.assertTrue(d["passed"])
        np.testing.assert_array_equal(d["brier"], 0)
        np.testing.assert_array_equal(d["accuracy"], 1)
        np.testing.assert_array_equal(d["allCorrect"], True)
        np.testing.assert_array_equal(d["minimumShift"], 1)
        self.p[2, 2, 0, :2] = 0.5
        d = m.mechanism(self.p, self.y)
        self.assertEqual(d["accuracy"][2][2][0], 31 / 32)
        self.assertEqual(d["brier"][2][2][0], 0.5 / 32)
        self.assertFalse(d["allCorrect"][2][2][0])
        self.assertEqual(d["seedPassed"], [True, True, False])
        self.assertFalse(d["passed"])

    def test_per_seed_brier_independent_of_accuracy(self):
        for j, name in ((0, "base"), (2, "expanded")):
            p = self.p.copy()
            p[1, j, 0] = 0.08 + 0.84 * self.y
            d = m.mechanism(p, self.y)
            self.assertTrue(d["allCorrect"][1][j][0])
            self.assertAlmostEqual(d["brier"][1][j][0], 0.08**2)
            self.assertEqual(d["checks"][name], [True, False, True])
            self.assertFalse(d["passed"])

    def test_one_case_can_break_each_intervention(self):
        for layout, arm, name in (
            (1, 0, "duplicate"),
            (0, 8, "sham"),
            (4, 0, "restored"),
        ):
            p = self.p.copy()
            p[1, layout, arm, 30] = 1e-8
            self.assertTrue(m.mechanism(p, self.y)["passed"])
            p[1, layout, arm, 30] = np.nextafter(1e-8, 1)
            d = m.mechanism(p, self.y)
            self.assertEqual(d["checks"][name], [True, False, True])
            self.assertFalse(d["passed"])
        self.p[2, 0, 7, 30] = 0.8
        self.assertTrue(m.mechanism(self.p, self.y)["passed"])
        self.p[2, 0, 7, 30] = np.nextafter(0.8, 0)
        self.assertFalse(m.mechanism(self.p, self.y)["passed"])

    def test_diagnostics_do_not_add_gates(self):
        self.p[:, 3] = 0.25
        self.p[:, 2, 7:] = 0.5
        self.p[:, :, 1:7] = 0.5
        d = m.mechanism(self.p, self.y)
        self.assertTrue(d["passed"])
        np.testing.assert_array_equal(d["corruptSwapMax"], 0.75)

    def test_unique_requires_each_of_six_controls_in_every_cell(self):
        d = m.compare(self.cost)
        json.dumps(d, allow_nan=False)
        self.assertEqual(np.shape(d["flags"]), (3, 2, 3))
        self.assertEqual(np.shape(d["advantage"]), (3, 2, 10))
        np.testing.assert_array_equal(d["advantage"], 0.1)
        for j in (1, 2, 3, 5, 9, 10):
            costs = self.cost.copy()
            costs[0, 1, j] = 0.1 + 0.0001
            self.assertTrue(m.compare(costs)["unique"])
            costs[0, 1, j] = np.nextafter(costs[0, 1, j], 0)
            checked = m.compare(costs)
            self.assertTrue(checked["usesRelation"])
            self.assertTrue(checked["close"])
            self.assertFalse(checked["unique"])
            self.assertFalse(checked["flags"][0][1][2])
            self.assertTrue(checked["flags"][0][0][2])
        self.cost[..., 6:9] = 0
        self.assertTrue(m.compare(self.cost)["unique"])

    def test_inclusive_independent_relation_and_nearness(self):
        self.cost[2, 0, 4] = 0.1 + 0.01
        self.assertTrue(m.compare(self.cost)["usesRelation"])
        self.cost[2, 0, 4] = np.nextafter(self.cost[2, 0, 4], 0)
        d = m.compare(self.cost)
        self.assertFalse(d["usesRelation"])
        self.assertTrue(d["unique"])
        self.cost[1, 1, 10] = 0.09
        self.cost[1, 1, 0] = 0.09 + 0.001
        d = m.compare(self.cost)
        self.assertAlmostEqual(d["advantage"][1][1][-1], -0.001)
        self.assertFalse(d["unique"])
        self.assertTrue(d["close"])
        self.cost[1, 1, 0] = np.nextafter(self.cost[1, 1, 0], 1)
        self.assertFalse(m.compare(self.cost)["close"])

    def test_invalid_inputs(self):
        for p, y in (
            (self.p[0], self.y),
            (self.p.astype(np.float32), self.y),
            (self.p * np.nan, self.y),
            (self.p + 0.1, self.y),
            (self.p, self.y[:-1]),
            (self.p, self.y.astype(float)),
            (self.p, 2 * self.y),
        ):
            with self.assertRaises(ValueError):
                m.mechanism(p, y)
        for costs in (
            self.cost[:2],
            self.cost.astype(np.float32),
            self.cost * np.inf,
            -self.cost,
        ):
            with self.assertRaises(ValueError):
                m.compare(costs)


if __name__ == "__main__":
    unittest.main()
