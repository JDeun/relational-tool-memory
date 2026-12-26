"""Independent sign-shift audit on nonstudy seeds and fabricated predictions."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaysignshift_sql as sql
import rtm_repair_memodaysignshift_verify as audit


class SignShiftAuditTest(unittest.TestCase):
    def test_synthetic_seeds_match_sql_generation(self):
        base = 801
        sector, sign = sql.graph(base + 1)
        shifted = sql.reverse(sector, sign, base + 2)
        for c, (groups, direction) in enumerate(
            ((sector, sign), (sector, shifted), sql.graph(base + 3), (sector, shifted))
        ):
            target, edges = audit._targets(base, c)
            high, low = (0.45, 0.05) if c != 3 else (0.35, 0.15)
            state = sql.hidden(
                128, base + 100 * (c + 1) + 12, high, low, groups, direction
            )
            np.testing.assert_array_equal(target, state["b"])
            expected = (groups[:, None] == groups) * direction[:, None] * direction
            np.testing.assert_array_equal(edges, expected)

    def test_paired_resampling(self):
        scores = np.random.default_rng(61).integers(2049, size=(4, 6, 24)) / 32
        ix = np.random.default_rng(904505).integers(24, size=(4096, 24))
        samples = scores[..., ix].mean(-1)
        limits = np.quantile(samples[:, :1] - samples, [0.025, 0.975], axis=-1)
        np.testing.assert_allclose(
            audit._intervals(scores), np.moveaxis(limits, 0, -1), rtol=0, atol=1e-12
        )

    def test_gate_limits(self):
        delta = np.ones((4, 6))
        ci = np.full((4, 6, 2), 0.5)
        delta[0, 1] = -0.5
        self.assertEqual(audit._gates(delta, ci), (True, True))
        ci[1, 5, 0] = 0
        self.assertEqual(audit._gates(delta, ci), (True, False))
        delta[1, 2] = 0.99
        self.assertEqual(audit._gates(delta, ci), (False, False))
        delta[1, 2] = 1
        delta[0, 1] = -0.51
        self.assertEqual(audit._gates(delta, ci), (False, False))

    def test_counts_thresholds_and_tampering(self):
        pred = np.zeros((4, 24, 6, 2, 128, 8), dtype=np.int64)
        matrix = np.zeros((4, 24, 6, 8, 8))
        for arm in range(6):
            pred[:, :, arm, 0, : 4 * arm] = 1
        true = np.eye(8, dtype=np.int64)
        true[0, 1] = true[1, 0] = 1
        true[0, 2] = true[2, 0] = -1
        matrix[:, :, :, 0, 1] = [0.51, 0.5, 0.0, -1.0, 1.0, 0.5]
        matrix[:, :, :, 0, 2] = [-0.51, -0.5, -1.0, 1.0, 0.0, -0.51]
        matrix[:, :, :, 0, 3] = [0.5, -0.5, 0.49, -0.49, 0.0, 0.0]
        matrix[:, :, :, 1, 1] = -1.0
        delta = np.tile(np.arange(6, dtype=float), (4, 1))
        expected = {
            "hits": 64 - delta,
            "delta": delta,
            "ci": np.repeat(delta[..., None], 2, axis=-1),
            "passed": np.asarray(True),
            "strong": np.asarray(True),
            "edge": np.tile(np.array([28, 26, 27, 26, 27, 27]) / 28, (4, 1)),
        }
        lock = {"pred": pred, "matrix": matrix}
        with patch.object(
            audit, "_targets", return_value=(np.zeros((2, 128, 8)), true)
        ):
            audit.check(lock, expected)
            with self.assertRaises(AssertionError):
                audit.check(lock, expected | {"hits": expected["hits"] + 0.001})
            with self.assertRaises(ValueError):
                audit.check(lock, expected | {"unknown": 3})
            matrix[0, 0, 0, 1, 1] = np.nan
            with self.assertRaises(ValueError):
                audit.check(lock, expected)

    def test_nonbinary(self):
        pred = np.zeros((4, 24, 6, 2, 128, 8), dtype=np.int64)
        pred[0, 0, 0, 0, 0, 1] = 2
        with self.assertRaises(ValueError):
            audit.check({"pred": pred, "matrix": np.zeros((4, 24, 6, 8, 8))}, {})
