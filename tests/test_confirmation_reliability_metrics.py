import json
import unittest
from itertools import product

import numpy as np

from research.runtime.rtm_reliability_metrics import metrics


class ReliabilityMetrics(unittest.TestCase):
    def setUp(self):
        self.bits = np.array(list(product(range(2), repeat=3)))
        e, r, q = self.bits.T
        self.down = (e == r) & (r != q)
        self.up = (e != r) & (r != q)
        # K has prior (1/4, 3/4). P(conflict | K) is (1/2, 1/4).
        # Thus K given a conflict has mass (2/5, 3/5).
        law = np.array([[0.5], [0.25]])
        self.mass = np.array([[0.25], [0.75]]) / 4 * np.where(r != q, law, 1 - law)
        same = np.where(r != q, np.array([[0.625], [0.375]]), 0.875)
        self.target = np.where(e == r, same, 1 - same)
        self.p = np.empty((5, 3, 2, 4, 8))
        self.p[..., 0, :] = np.where(e == r, 0.75, 0.25)
        self.p[..., 1, :] = self.target
        self.p[..., 2, :] = self.target[:, np.arange(8) ^ 1]
        self.p[..., 3, :] = self.target

    def score(self):
        return metrics(self.p, self.mass, self.target, self.bits)

    def test_stage_optima_and_replay(self):
        out = self.score()
        self.assertEqual(out, json.loads(json.dumps(out, allow_nan=False)))
        np.testing.assert_allclose(out["brier"], [0.1875, 0.1484375])
        np.testing.assert_allclose(out["irreducible"], out["brier"])
        np.testing.assert_array_equal(out["excess"], [0.0, 0.0])
        self.assertEqual(out["conflictMass"], 5 / 16)
        self.assertEqual(out["corruptionChange"], 0.5)
        for key in ("firstError", "restoreError", "decompositionError"):
            self.assertEqual(out[key], 0.0)
        down = out["conflicts"]["down"]
        up = out["conflicts"]["up"]
        self.assertEqual(down["mean"], [[0.75, 0.625], [0.75, 0.375]])
        self.assertEqual(up["mean"], [[0.25, 0.375], [0.25, 0.625]])
        for row in (down, up):
            self.assertEqual(row["mean"], row["target"])
            self.assertEqual(row["required"], [1])
            self.assertEqual(row["predicted"], [1])
            self.assertEqual(row["missed"], [])
            self.assertEqual(row["false"], [])

    def test_loss_before_averaging(self):
        self.p[0, :, :, 0] += 0.125
        self.p[1, :, :, 0] -= 0.125
        out = self.score()
        self.assertAlmostEqual(out["excess"][0], 2 * 0.125**2 / 5)
        self.assertAlmostEqual(out["brier"][0], 0.1875 + 2 * 0.125**2 / 5)
        np.testing.assert_allclose(
            np.array(out["byWriter"])[:, 0],
            [0.1875 + 0.125**2] * 2 + [0.1875] * 3,
        )
        self.assertEqual(out["decompositionError"], 0.0)

    def test_mean_can_hide_individual_reversals(self):
        self.p[0, :, 0, 1, self.down] = 0.375
        self.p[:, 0, 1, 1, self.up] = 0.375
        self.p[..., 3, :] = self.p[..., 1, :]
        out = self.score()
        for row in out["conflicts"].values():
            self.assertEqual(row["predicted"], [1])
        self.assertAlmostEqual(out["falseMass"], 0.4 / 2 / 5)
        self.assertAlmostEqual(out["missedMass"], 0.6 / 2 / 3)

    def test_strict_ties_and_complement_averages(self):
        self.p[..., 1, :] = 0.5
        self.p[..., 0, 1, self.down] = 0.375
        self.p[..., 1, 1, 1] = 0.25
        self.p[..., 1, 1, 6] = 0.75
        self.p[..., 3, :] = self.p[..., 1, :]
        out = self.score()
        self.assertEqual(out["conflicts"]["down"]["false"], [0])
        self.assertEqual(out["conflicts"]["down"]["predicted"], [0])
        self.assertEqual(out["conflicts"]["up"]["predicted"], [])
        for row in out["conflicts"].values():
            self.assertEqual(row["missed"], [1])
        self.assertAlmostEqual(out["falseMass"], 0.4 / 2)
        self.assertAlmostEqual(out["missedMass"], 0.6 * 0.75)

    def test_no_history_and_target_tie(self):
        p = np.full((5, 3, 1, 4, 8), 0.5)
        p[..., 1, self.up] = 1
        p[..., 3, :] = p[..., 1, :]
        out = metrics(p, np.full((1, 8), 1 / 8), np.full((1, 8), 0.5), self.bits)
        self.assertEqual(out["conflicts"]["up"]["required"], [])
        self.assertEqual(out["conflicts"]["up"]["false"], [0])
        self.assertEqual(out["falseMass"], 0.5)
        self.assertEqual(out["missedMass"], 0)

    def test_reject_future_or_failed_restore(self):
        for stage in (0, 3):
            self.p[4, 1, 0, stage, 3] += 1e-6
            with self.assertRaises(ArithmeticError):
                self.score()
            self.p[4, 1, 0, stage, 3] -= 1e-6

    def test_invalid_worlds(self):
        for args in (
            (self.p[1:], self.mass, self.target, self.bits),
            (self.p, self.mass, self.target, self.bits[::-1]),
            (self.p, self.mass * 2, self.target, self.bits),
            (self.p, self.mass, self.target[:, :-1], self.bits),
            (self.p, self.mass, self.target * np.nan, self.bits),
            (self.p, self.mass, self.target + 1, self.bits),
        ):
            with self.assertRaises(ValueError):
                metrics(*args)
