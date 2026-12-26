import json
import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_order as m
import rtm_carry_online_budget_confirmation_source_stream as stream


class SourceOrder(unittest.TestCase):
    def setUp(self):
        self.grid = np.array([[1, 4, 3], [4, 1, 3], [2, 2, 1]])
        # The swapped pair has unequal population masses .2 and .4, but
        # identical mass and class probabilities in the no-change stratum.
        self.joint = np.array(
            [
                [[0.05, 0.05], [0.05, 0], [0.05, 0]],
                [[0.05, 0.05], [0, 0.25], [0, 0.05]],
                [[0.1, 0.1], [0.05, 0.05], [0.05, 0.05]],
            ]
        )
        self.data = {"grid": self.grid, "joint": self.joint}
        self.oracle = np.array(
            [
                [0.25, 0.5, 0.25, 0.25],
                [0.875, 0.25, 0.625, 0.125],
                [0.5, 0.5, 0.25, 0.25],
            ]
        )

    def test_conditional_weighting_and_no_change_damage(self):
        p = self.oracle.copy()
        p[:, 0] = [0.1, 0.8, 0.2]
        doc = m.analyze(p, self.data)
        self.assertEqual(doc, json.loads(json.dumps(doc, allow_nan=False)))
        self.assertEqual((doc["pairCount"], doc["diagonalCount"]), (1, 1))
        row = doc["current"]
        weight = 0.2 * 0.4 / 0.6
        self.assertAlmostEqual(row["bound"], weight * 0.625**2)
        self.assertAlmostEqual(row["predictedVariance"], weight * 0.7**2)
        self.assertAlmostEqual(row["alignment"], weight * 0.7 * 0.625)
        self.assertAlmostEqual(row["residualExcess"], weight * (0.7 - 0.625) ** 2)
        self.assertAlmostEqual(row["gain"], weight * (2 * 0.7 * 0.625 - 0.7**2))
        sub = row["distinct"]
        self.assertAlmostEqual(sub["mass"], 0.6)
        self.assertAlmostEqual(sub["gain"], row["gain"] / 0.6)
        self.assertAlmostEqual(sub["modeAccuracy"], (0.2 * 0.75 + 0.4 * 0.875) / 0.6)
        self.assertAlmostEqual(
            sub["pooledModeAccuracy"], (0.2 * 0.25 + 0.4 * 0.875) / 0.6
        )
        no = doc["noChange"]
        self.assertAlmostEqual(no["distinct"]["mass"], 0.5)
        self.assertAlmostEqual(no["bound"], 0)
        self.assertAlmostEqual(no["damage"], 0.125 * 0.7**2)
        self.assertAlmostEqual(no["distinct"]["damage"], 0.25 * 0.7**2)
        self.assertIsNone(no["cosine"])

    def test_correct_and_reversed_order(self):
        exact = m.analyze(self.oracle, self.data)
        reverse = m.analyze(self.oracle[[1, 0, 2]], self.data)
        timing_variance = (0.2 * 0.4 / 0.6) * (0.25**2 + 0.375**2 + 0.125**2)
        self.assertAlmostEqual(exact["timing"]["bound"], timing_variance)
        for field in ("current", "timing"):
            x, y = exact[field], reverse[field]
            self.assertAlmostEqual(x["gain"], x["bound"])
            self.assertAlmostEqual(x["cosine"], 1)
            self.assertAlmostEqual(x["distinct"]["directionAgreement"], 1)
            self.assertAlmostEqual(y["gain"], -3 * x["bound"])
            self.assertAlmostEqual(y["cosine"], -1)
            self.assertAlmostEqual(y["distinct"]["directionAgreement"], 0)
            self.assertAlmostEqual(y["residualExcess"], 4 * x["bound"])

    def test_swap_invariant_forecast_has_zero_gain(self):
        probs = self.oracle[[0, 0, 2]]
        result = m.analyze(probs, self.data)
        for block in ("current", "timing", "noChange"):
            row = result[block]
            self.assertEqual(row["gain"], 0)
            self.assertEqual(row["predictedVariance"], 0)
            self.assertIsNone(row["cosine"])
            self.assertAlmostEqual(row["samePredictionMass"], 1)
            self.assertAlmostEqual(row["bound"], row["residualExcess"])

    def test_r5628_oracle_attains_bound_and_recent_cannot_use_order(self):
        with np.load(stream.RAW) as data:
            exact = m.analyze(np.column_stack((data["current"], data["timing"])), data)
            prior = np.broadcast_to([0.5, 0.25, 0.25], data["timing"].shape)
            recent = m.analyze(np.column_stack((data["recent"], prior)), data)
        self.assertEqual((exact["pairCount"], exact["diagonalCount"]), (2312, 289))
        for name in ("current", "timing"):
            x = exact[name]
            self.assertGreater(x["bound"], 0)
            self.assertAlmostEqual(x["gain"], x["bound"], places=14)
            self.assertAlmostEqual(
                x["gain"], x["distinct"]["gain"] * x["distinct"]["mass"]
            )
            self.assertLess(x["identityError"], 1e-14)
            self.assertEqual(recent[name]["gain"], 0)
        self.assertGreater(exact["noChange"]["damage"], 0)
        self.assertEqual(recent["noChange"]["damage"], 0)

    def test_reject_incomplete_groups_or_nonexchangeable_null(self):
        for grid in (self.grid[[0, 0, 2]], self.grid[[0, 2]], self.grid[[2]]):
            with self.assertRaises(ValueError):
                m.analyze(self.oracle, self.data | {"grid": grid})
        bad = self.joint.copy()
        bad[1, 0] = [0.01, 0.09]
        with self.assertRaises(ValueError):
            m.analyze(self.oracle, self.data | {"joint": bad})
        with self.assertRaises(ValueError):
            m.analyze(self.oracle / 2, self.data)
