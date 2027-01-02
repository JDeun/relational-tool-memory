"""Synthetic safeguards for R1044–51. No HTTP, MCP or target calls."""

import unittest

import numpy as np
import rtm_age_panel_score as score


class PairedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.counts = score.draws()

    def test_sampling_keeps_each_stratum(self):
        x = np.broadcast_to(np.arange(8).reshape(4, 2, 1, 1), (4, 2, 8, 64)) / 8
        mask = np.ones_like(x, bool)
        c = score.compare(x, mask, self.counts)
        self.assertEqual(c["bounds"], [0.4375, 0.4375])
        self.assertEqual(c["n"], 4096)
        self.assertEqual(c["families"], [0.0625, 0.3125, 0.5625, 0.8125])
        self.assertFalse(score.better(score.compare(x, ~mask, self.counts)))
        mask[0, 0, 0, :] = False
        rare = score.compare(x, ~mask, self.counts)
        self.assertGreater(rare["empty"], 10000)
        self.assertEqual(rare["bounds"][0], -1.0)

    def test_separate_decisions(self):
        v = np.tile(np.arange(16) < 8, 2)
        y = np.zeros((4, 32, 64), int)
        phase = np.zeros_like(y)
        phase[:, :16:2, 10:20] = 1
        phase[:, 1:16:2, 10:20] = 2
        phase[:, :16:2, 20:] = 3
        phase[:, 1:16:2, 20:] = 4
        alarm = np.maximum.accumulate(phase[0] > 0, axis=1)
        p = np.full((32, 64), 0.4)
        predictions = {str(i): p for i in range(14)}
        predictions[score.BASE] = p
        predictions[score.DIRECT] = p / 2
        predictions["ignore"] = np.where(v[:, None], p, p / 2)
        item = {
            "matched": v,
            "data": {"novel": np.arange(32) % 2 == 0},
            "predictions": predictions,
            "force": np.where(v[:, None], p / 2, p),
            "alarm": alarm,
        }
        internal = np.zeros_like(y, float)
        internal[:, ~v] = 1
        r = score.evaluate(
            [item] * 4,
            y,
            phase,
            {
                "bad": internal,
                "tied": np.full_like(internal, 0.2),
                "good": np.zeros_like(internal),
            },
            self.counts[:2000],
        )
        self.assertTrue(r["detectionPass"] and r["directReplication"])
        self.assertTrue(r["tests"][score.DIRECT]["pass"] and r["tests"]["good"]["pass"])
        self.assertFalse(r["tests"]["bad"]["pass"] or r["tests"]["tied"]["pass"])
        self.assertEqual(r["novel"], 2048)
        self.assertAlmostEqual(r["excludeVsForce"], 0.12)
