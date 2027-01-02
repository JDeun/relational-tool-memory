"""Synthetic tests of R5619 scoring, independent of the tool provider."""

import json
import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_stats as m


class SourceStats(unittest.TestCase):
    def setUp(self):
        self.y = np.zeros(2048, dtype=int)
        self.p = {
            model: {
                arm: np.full(
                    (2048, 1),
                    0.0 if arm in ("hidden", "passive", "restored") else 0.5,
                )
                for arm in m.ARMS
            }
            for model in ("qwen", "gemma")
        }

    def test_individual_losses_before_averaging_and_all_ten_gates(self):
        self.y[::2] = 1
        for model in self.p.values():
            for arm in ("hidden", "passive", "restored"):
                p = np.repeat(self.y[:, None], 15, axis=1)
                p[:, :3] = 1 - p[:, :3]
                model[arm] = p
        result = m.analyze(self.p, self.y)
        self.assertTrue(result["pass"])
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        for model in ("qwen", "gemma"):
            row = result[model]
            self.assertEqual(set(row["brier"]), set(self.p[model]))
            self.assertAlmostEqual(row["brier"]["hidden"], 0.2)
            self.assertEqual(
                set(row["gains"]), {"first", "off", "counts", "exact", "uncorrected"}
            )
            for gain in row["gains"].values():
                self.assertAlmostEqual(gain["mean"], 0.05)
                self.assertAlmostEqual(gain["lower005"], 0.05)
                np.testing.assert_allclose(gain["ci95"], [0.05, 0.05])

    def test_stratum_mapping_and_leave_one_out(self):
        # Stratum 23 is Base32, MCP, 25% risk, length 16.
        first = self.p["qwen"]["first"]
        first[:] = 0
        first[23::32] = 1
        doc = m.analyze(self.p, self.y)
        overall = doc["qwen"]["gains"]["first"]
        self.assertEqual(overall["mean"], 1 / 32)
        self.assertEqual(overall["lower005"], 1 / 32)
        self.assertEqual(overall["ci95"], [1 / 32, 1 / 32])
        for name, key, n, hits in (
            ("risk", "0.25", 1024, 64),
            ("length", "4", 1024, 0),
            ("riskLength", "0.25/16", 512, 64),
            ("protocol", "mcp", 1024, 64),
            ("tool", "base32", 512, 64),
            ("leaveOneToolOut", "base32", 1536, 0),
            ("leaveOneToolOut", "ini", 1536, 64),
        ):
            row = doc["by"][name][key]
            self.assertEqual(row["n"], n)
            self.assertEqual(row["qwen"]["gains"]["first"]["mean"], hits / n)

    def test_paired_percentile_against_single_stratum_reference(self):
        # Vary hidden and control losses jointly, with nonconstant within-row gaps.
        control = self.p["gemma"]["counts"]
        control[:] = 0
        control[5::32] = 1
        for arm in ("hidden", "passive", "restored"):
            self.p["gemma"][arm][5::64] = 1
        control[5::64] = 0.5
        result = m.analyze(self.p, self.y)
        rng = np.random.default_rng(5619)
        gaps = np.tile([-0.75, 1.0], 32)
        draws = np.concatenate(
            [
                gaps[rng.integers(64, size=(128, 32, 64))[:, 5]].mean(1) / 32
                for _ in range(32)
            ]
        )
        row = result["gemma"]["gains"]["counts"]
        self.assertEqual(row["mean"], gaps.mean() / 32)
        self.assertEqual(row["lower005"], float(np.quantile(draws, 0.005)))
        np.testing.assert_array_equal(row["ci95"], np.quantile(draws, [0.025, 0.975]))
        self.assertLess(row["lower005"], 0)
        self.assertTrue(result["qwen"]["pass"])
        self.assertFalse(result["gemma"]["pass"])
        self.assertFalse(result["pass"])

    def test_zero_lower_bound_and_writer_level_mismatch(self):
        self.p["gemma"]["exact"][:] = 0
        self.p["gemma"]["exact"][0] = 1
        for arm, position in (("hidden", 0), ("passive", 1), ("restored", 2)):
            forecast = np.zeros((2048, 15))
            forecast[:, position] = 1
            self.p["qwen"][arm] = forecast
        doc = m.analyze(self.p, self.y)
        self.assertEqual(doc["qwen"]["passiveError"], 1.0)
        self.assertEqual(doc["qwen"]["restoreError"], 1.0)
        self.assertFalse(doc["qwen"]["pass"])
        exact = doc["gemma"]["gains"]["exact"]
        self.assertGreater(exact["mean"], 0)
        self.assertEqual(exact["lower005"], 0)
        self.assertFalse(doc["gemma"]["pass"])
        self.assertFalse(doc["pass"])

    def test_invalid_shapes_labels_arms_and_probabilities(self):
        for wrong in (self.y[:, None], self.y + 2, self.y[:-1]):
            with self.assertRaises(ValueError):
                m.analyze(self.p, wrong)
        for wrong in (
            np.zeros((2048, 3)),
            np.zeros(2048),
            np.full((2048, 1), np.nan),
            np.full((2048, 1), -0.1),
            np.full((2048, 1), 1.1),
        ):
            self.p["qwen"]["hidden"] = wrong
            with self.assertRaises(ValueError):
                m.analyze(self.p, self.y)
        del self.p["qwen"]["hidden"]
        with self.assertRaises(ValueError):
            m.analyze(self.p, self.y)
