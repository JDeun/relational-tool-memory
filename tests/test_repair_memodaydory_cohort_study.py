"""Synthetic balanced panels and counterexamples for irreversible exit errors."""

import json
import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_cohort_study as study
from rtm_repair_memodaydory_cohort_fit import fold
from rtm_repair_memodaydory_cohort_screen import pair_cost, screen


class CohortStudy(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(724)
        self.d = 9
        self.h = rng.standard_normal((3, 8, 8, 8, 9), dtype=np.float32)
        self.y = np.tile(
            [False, True, True, False, True, True, False, False], (3, 8, 1)
        )
        self.layout = rng.permutation(32).reshape(8, 4)
        self.arrays = {
            "states": self.h,
            "lengths": np.full((3, 8, 8), 13, dtype=np.int64),
            "briefLengths": np.full((3, 8, 8), 10, dtype=np.int64),
            "margin": np.ones((3, 8, 8), dtype=np.float32),
        }

    def test_order_and_labels(self):
        with (
            patch.object(study, "design", return_value=(None, self.layout)),
            patch.object(study, "targets", return_value=(self.y[0],)),
        ):
            states, y, base, layouts = study.reorder(self.arrays, self.d)
            np.testing.assert_array_equal(
                states[2, 4].reshape(32, 2, self.d)[layouts[2]].reshape(8, 8, self.d),
                self.h[2, :, 4],
            )
            self.assertTrue(base.all())
            np.testing.assert_array_equal(
                y[1].reshape(32, 2)[self.layout].reshape(8, 8), self.y[0]
            )
            self.arrays["states"][1, 2, 3, 4, 0] = np.inf
            with self.assertRaises(ValueError):
                study.reorder(self.arrays, self.d)

    def test_one_sided_confirmation(self):
        x = np.ones((8, 8), dtype=np.bool_)
        for n in (0, 1, 2, 7, 8):
            x[:, :n] = False
            costs = pair_cost(x, self.layout)
            self.assertEqual(costs["oneOpen"], 8 * (n % 2))
            self.assertEqual(costs["extraRowLayers"], 16 * (n % 2))
            self.assertEqual(costs["pairRows"], 16 * ((n + 1) // 2))
            self.assertEqual(costs["peakBatchRows"], max(costs["byBatch"]))
            self.assertLessEqual(costs["peakBatchRows"], 8)

    def test_no_self_training(self):
        y = self.y.copy()
        f = fold(self.h[:, 0], y, 1)
        y[1] = ~y[1]
        g = fold(self.h[:, 0], y, 1)
        for k, v in f.items():
            np.testing.assert_array_equal(v, g[k])

    def test_control_count_and_bound(self):
        pred = study.forecast(self.h, self.y)
        sheet = study.report(pred, self.y, np.zeros_like(self.y), [self.layout] * 3)
        json.dumps(sheet, sort_keys=True, allow_nan=False)
        for c in sheet["cohorts"].values():
            self.assertEqual(len(c["direct"]), 21)
            for j, p in c["plans"].items():
                self.assertEqual(
                    p["upper"]["hits"], 64 - p["groups"]["closed"]["wrong"]
                )
                self.assertEqual(p["open"], sum(p["byBatch"]))
                self.assertEqual(p["lowerRowLayers"], 64 * (1 + j) + 2 * p["open"])
                self.assertEqual(p["continuationPerRow"], 49 - j)
                for alternative in ("continue", "late"):
                    self.assertGreaterEqual(
                        p["upper"]["hits"], c["direct"][str(j) + alternative]["hits"]
                    )

    def test_tied_omission_rejects_perfect_ceiling(self):
        target = self.y[0]
        bits = target.copy()
        bits[2, 0] = ~bits[2, 0]
        controls = {}
        for j in study.LAYERS:
            sign = np.ones((8, 4))
            controls[j] = {
                "pair": bits.copy(),
                "individual": np.where(bits, 1.0, -1.0),
                "relation": sign,
                "common": sign,
                "difference": sign,
            }
        controls[16]["pair"][2, :] = ~bits[2, :]
        result = screen(controls, bits, target, self.layout)
        candidate = result["plans"][20]
        self.assertEqual(candidate["upper"]["hits"], 64)
        self.assertEqual(candidate["pooledGap"], 1)
        self.assertEqual(candidate["omissionGaps"][2], 0)
        self.assertFalse(candidate["passesBound"])
