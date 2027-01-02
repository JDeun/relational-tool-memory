"""Synthetic CPU checks for the two fused-cache cost and correctness gates."""

import unittest

import numpy as np
from rtm_repair_memodayfusedtrust_qwen import read
from rtm_repair_memodayfusedtrust_score import evaluate


class FusedTrust(unittest.TestCase):
    def setUp(self):
        # One deterministic resample per round makes a single slow round visible
        # in the upper quantile even when its contribution to the mean is small.
        self.draws = np.arange(24)[:, None].repeat(24, axis=1)
        ns = np.empty((24, 3, 8, 9, 3), dtype=np.int64)
        ns[..., 0] = 10_000_000
        ns[..., 1] = 500_000
        ns[..., 2] = 1000
        ns[:, :, 1, :, 2] = 800
        ns[:, :, 2, :, 2] = 700
        self.raw = {
            "ns": ns,
            "storage": np.full((24, 3, 8, 2), 1024, dtype=np.int64),
            "errors": np.zeros((3, 9, 8)),
            "restoration": np.zeros((3, 4, 8)),
            "scores": np.ones((3, 8, 9, 32, 16), dtype=np.float32),
            "productError": np.zeros((2, 2)),
            "firstCallNs": np.array([10**9, 10**8], dtype=np.int64),
        }
        self.ref = {"scores": np.ones((3, 6, 9, 32, 16), dtype=np.float32)}

    def score(self):
        return evaluate(self.raw, self.ref, self.draws)

    def test_inclusive_cost_limits_and_separate_first_call(self):
        self.raw["ns"][:, -1, 2, :, 0] = 11_000_000
        result = self.score()
        self.assertTrue(result["allowed"][2])
        self.assertTrue(result["products"])
        self.assertEqual(result["bounds256"][-1, 1], 1.1)
        self.assertTrue(result["better"])
        self.assertEqual(result["ms"][-1, 2, 0], 99)
        self.assertEqual(result["fraction"][-1, 2], 0.7)
        # The peak over every step and round matters, even for one allocation.
        self.raw["ns"][0, -1, 2, 8, 2] = 701
        result = self.score()
        self.assertFalse(result["allowed"][2])
        self.assertFalse(result["better"])

    def test_previous_implementation_requires_strict_memory_saving(self):
        self.raw["ns"][:, -1, 1, :, 2] = 700
        result = self.score()
        self.assertTrue(result["allowed"][2])
        self.assertFalse(result["better"])

    def test_upper_bounds_apply_to_both_comparisons(self):
        ns = self.raw["ns"]
        ns[0, -1, 2, :, 0] = 14_000_000
        result = self.score()
        self.assertLess(result["time"][-1, 2], 1.1)
        self.assertGreater(result["interval"][-1, 2, 1], 1.1)
        self.assertFalse(result["allowed"][2])
        # Give the original baseline the same slow round. Only the comparison
        # to the previous 256-row implementation can now reject the candidate.
        ns[0, -1, 0, :, 0] = 14_000_000
        result = self.score()
        self.assertTrue(result["allowed"][2])
        self.assertLess(result["ratio256"][-1], 1.1)
        self.assertGreater(result["bounds256"][-1, 1], 1.1)
        self.assertFalse(result["better"])

    def test_reject_incomplete_preflight(self):
        for key, value in (
            ("firstCallNs", np.array([1])),
            ("firstCallNs", np.array([0, 1])),
            ("firstCallNs", np.array([1, -1])),
            ("productError", np.zeros(4)),
        ):
            with self.subTest(key=key, value=value):
                saved = self.raw[key]
                self.raw[key] = value
                with self.assertRaisesRegex(ValueError, "Incomplete kernel preflight"):
                    self.score()
                self.raw[key] = saved

    def test_product_identity_is_exact(self):
        for index in np.ndindex(2, 2):
            with self.subTest(index=index):
                self.raw["productError"].fill(0)
                self.raw["productError"][index] = 1e-12
                result = self.score()
                self.assertFalse(result["products"])
                self.assertFalse(result["valid"].any())
                self.assertFalse(result["allowed"].any())
                self.assertFalse(result["primary"])
                self.assertFalse(result["better"])

    def test_one_decision_flip_below_error_tolerance(self):
        self.ref["scores"][0, 1, 1, 0, 0] = 1e-7
        self.raw["scores"][0, :4, 1, 0, 0] = 1e-7
        self.raw["scores"][0, 2, 1, 0, 0] = -1e-7
        result = self.score()
        self.assertLess(result["error"][2], 1e-4)
        self.assertEqual(result["switched"][2], 1)
        self.assertFalse(result["valid"][2])
        self.assertFalse(result["better"])

    def test_correctness_and_storage_apply_to_short_histories(self):
        for key, index, change in (
            ("errors", (0, 1, 2), 0.0011),
            ("restoration", (0, 3, 2), 1e-12),
            ("scores", (0, 2, 1, 0, 0), 0.001),
            ("storage", (0, 0, 2, 1), 1),
        ):
            with self.subTest(key=key):
                value = self.raw[key][index]
                self.raw[key][index] = value + change
                result = self.score()
                self.assertFalse(result["valid"][2])
                self.assertFalse(result["better"])
                self.raw[key][index] = value

    def test_saved(self):
        self.assertTrue(read(9452)["reproduced"])

    def test_history_costs_csv(self):
        import csv
        import io
        from pathlib import Path

        from rtm_repair_history_resources import write

        output = io.StringIO()
        write(output)
        source = Path(__file__).resolve().parents[1] / "docs/history-resources.csv"
        self.assertEqual(output.getvalue(), source.read_text())
        rows = list(csv.DictReader(io.StringIO(output.getvalue())))
        self.assertEqual(len(rows), 48)
        for row in rows:
            self.assertEqual(int(row["decisions"]), 9 * 512)
            self.assertEqual(int(row["reps"]), 24)
            self.assertAlmostEqual(
                float(row["us_per_correct"]) * int(row["correct"]) / 1000,
                float(row["mean_ms"]),
                places=5,
            )
