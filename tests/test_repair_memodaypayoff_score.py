import unittest

import numpy as np
from rtm_repair_memodaypayoff_score import crossing, panel


class Payoff(unittest.TestCase):
    def test_strict_boundary(self):
        self.assertEqual(crossing(5, 20, 5, 10, 30), 4)
        self.assertEqual(crossing(5, 20, 10, 40, 1), -1)
        self.assertEqual(crossing(5, 20, 0, 30, 1), 0)
        self.assertEqual(crossing(4, 20, 5, 24, 1), 2)

    def test_measured(self):
        time = np.full((7, 64, 4), 1.0)
        time[0] = 2
        money = np.tile([0, 32], (7, 8, 1))
        money[0, :, 1] = 64
        row = {
            "wallMs": time,
            "trainingMs": np.array(256.0),
            "mJ": money,
            "trainingMJ": np.array([10, 778]),
            "trainingPeak": np.array(100),
            "peakExtra": np.full((7, 64, 4), 4, dtype=int),
        }
        hits = np.full(7, 128)
        r = panel(row, hits)
        np.testing.assert_array_equal(r["joint"], 4)
        np.testing.assert_array_equal(r["peak"], [4] + [100] * 6)
        self.assertTrue(r["passed"])
        self.assertAlmostEqual(r["perHit"][3, 0], 0.008)
        np.testing.assert_array_equal(r["goodput"][3], [250, 400])
        row["trainingMJ"][:] = -1
        r = panel(row, hits)
        np.testing.assert_array_equal(r["joint"], 0)
        self.assertFalse(r["passed"])
        self.assertEqual(r["perHit"][0, 0], 0.004)
        self.assertEqual(r["perHit"][3, 0], -1)
