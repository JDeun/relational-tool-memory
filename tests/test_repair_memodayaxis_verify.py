"""Synthetic replays for the axis edit, calibration and resource gates."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayaxis_score as score
import rtm_repair_memodayaxis_verify as audit

eq = np.testing.assert_array_equal


def capture():
    wall = np.full((7, 2, 64, 4), 12.0)
    wall[1] = 5.0
    peak = np.full(wall.shape, 100)
    peak[1] = 90
    energy = np.tile([2**54, 2**54 + 1000], (7, 16, 1))
    energy[1, :, 1] = 2**54 + 480
    general = np.tile([0, 0.02, 12, 12], (24, 1))
    general[0, 3] = 13
    return {
        "wallMs": wall,
        "tokens": np.full(wall.shape, 30),
        "early": np.zeros(wall.shape, dtype=bool),
        "peakExtra": peak,
        "mJ": energy,
        "setupMJ": np.array([100, 612]),
        "setupMs": np.full(64, 8.0),
        "setupPeak": np.array(98),
        "general": general,
    }


class AxisAuditTest(unittest.TestCase):
    def setUp(self):
        self.target = np.indices((2, 64, 4)).sum(0) % 2
        pred = np.tile(self.target, (2, 7, 1, 1, 1))
        for k in (0, 2, 3, 4, 5, 6):
            # One loss per cluster, alternating environment and address half.
            for i, address in enumerate((0, 40, 16, 56)):
                pred[:, k, i % 2, address, i] ^= 1
        self.lock = {"pred": pred, "ownChanges": np.array([1, 64])}
        self.raw = [capture(), capture()]

    def check(self):
        result = score.summarize(self.raw, self.lock, self.target)
        return audit.check(self.raw, self.lock, self.target, result)

    def test_cluster_and_setup_accounting(self):
        result = self.check()
        self.assertEqual(len(result), 14)
        eq(result["hits"][0], [508, 512, 508, 508, 508, 508, 508])
        eq(result["ci"][1, :, 0], [4, 0, 4, 4, 4, 4, 4])
        eq(result["wallMs"][0], [6144, 3072, 6656, 6656, 6656, 6656, 6144])
        eq(result["peak"][1], [100, 98, 100, 100, 100, 100, 100])
        eq(result["p95"][0], [12, 5, 12, 12, 12, 12, 12])
        self.assertAlmostEqual(result["joulesPerCorrect"][0, 0], 16 / 508)
        self.assertAlmostEqual(result["joulesPerCorrect"][0, 1], 8.192 / 512)
        self.assertAlmostEqual(result["joulesPerCorrect"][0, 2], 16.512 / 508)
        eq(result["efficient"], True)

    def test_clustered_gains_and_own_intervention(self):
        # All four losses now come from one swapped pair in two environments.
        pred = self.lock["pred"]
        pred[0, 4] = self.target
        pred[0, 4, :, [0, 32], 0] ^= 1
        self.lock["ownChanges"][1] = 0
        result = self.check()
        eq(result["delta"][:, 4], 4)
        eq(result["ci"][:, 4, 0], [0, 4])
        eq(result["preserved"], True)
        eq(result["better"], False)
        eq(result["efficient"], False)

    def test_four_hits_required_even_if_lower_bound_positive(self):
        self.lock["pred"][0, 3, 0, 0, 0] ^= 1
        result = self.check()
        eq(result["delta"][0, 3], 3)
        self.assertGreater(result["ci"][0, 3, 0], 0)
        eq(result["better"], [False, True])

    def test_general_language_limits(self):
        result = self.check()
        eq(result["topChanges"], 1)
        eq(result["preserved"], True)
        self.raw[0]["general"][7, 0] = 1e-14
        self.raw[1]["general"][4, 3] = 1
        result = self.check()
        eq(result["preserved"], False)
        eq(result["better"], False)
        self.raw[0]["general"][7, 0] = 0
        self.raw[0]["general"][0, 1] += 1e-6
        self.raw[1]["general"][4, 3] = 12
        self.raw[1]["general"][:2, 1] = [0.03, 0]
        result = self.check()
        eq(result["preserved"], [False, True])
        self.assertEqual(result["maxKL"][1], 0.03)

    def test_efficiency_requires_strict_goodput_and_nonworse_cost(self):
        self.raw[0]["wallMs"][6] = 3048 / 512
        self.raw[1]["mJ"][0, :, 1] = 2**54 + 508
        result = self.check()
        eq(result["goodput"][0, 6], result["goodput"][0, 1])
        eq(result["joulesPerCorrect"][1, 0], result["joulesPerCorrect"][1, 1])
        eq(result["efficient"], [False, True])
        self.raw[1]["mJ"][0, 0, 1] -= 1
        self.raw[0]["wallMs"][6] = 12
        self.raw[0]["setupPeak"] = np.array(101)
        result = self.check()
        eq(result["better"], True)
        eq(result["efficient"], False)

    def test_corrupt_counters_and_answers(self):
        result = self.check()
        for key, index, value in (
            ("mJ", (0, 0, 0), -1),
            ("mJ", (2, 15, 1), 2**54),
            ("setupMJ", 1, 100),
            ("wallMs", (0, 1, 5, 1), 0),
            ("setupMs", 0, np.nan),
            ("general", (1, 2), 1.5),
        ):
            with self.subTest(key=key):
                row = capture()
                row[key][index] = value
                with self.assertRaises(ValueError):
                    audit.check([row, self.raw[1]], self.lock, self.target, result)
        self.lock["pred"][0, 6] = 1 - self.target
        with self.assertRaisesRegex(ValueError, "zero hits"):
            audit.check(self.raw, self.lock, self.target, result)

    def test_mocked_report_and_tampered_summaries(self):
        rng = np.random.default_rng(283)
        self.raw[1]["wallMs"] *= rng.uniform(0.3, 2, size=audit.SHAPE)
        self.lock["pred"][1] ^= rng.integers(2, size=audit.SHAPE)
        result = score.summarize(self.raw, self.lock, self.target)
        rows = {
            8991: {"seeds": np.arange(2)},
            8993: self.raw[0],
            8994: self.raw[1],
            8995: self.lock,
            8996: result,
        }
        with (
            patch.object(audit.data, "read", side_effect=rows.__getitem__),
            patch.object(audit.data, "PINS", {k: str(k) for k in rows}),
            patch.object(audit.data, "labels", return_value=self.target),
        ):
            meta, values = audit.report()
        self.assertEqual(meta["run"], 8997)
        self.assertEqual(meta["sources"], list(map(str, rows)))
        eq(values["reproduced"], True)
        for key in ("preserved", "better", "efficient"):
            eq(values[key], result[key])
        for key, value in result.items():
            with self.subTest(key=key):
                bad = ~value if value.dtype.kind == "b" else value + 1
                with self.assertRaisesRegex(AssertionError, key):
                    audit.check(self.raw, self.lock, self.target, result | {key: bad})
