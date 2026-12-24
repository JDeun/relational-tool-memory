"""Synthetic timing records for the eight-path writer comparison."""

import unittest

import numpy as np
from rtm_repair_memodayfocuspair_data import edges
from rtm_repair_memodaywriter_check import check
from rtm_repair_memodaywriter_cost import compare, targets


class WriterCost(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(29)
        self.index = edges(234)
        self.truth = rng.choice([-1, 1], (2, 32))
        self.tick = rng.integers(9, size=32, dtype=np.uint8)
        self.order = np.stack([rng.permutation(8) for _ in range(32)])
        lengths = np.tile([300, 320], (16, 1))
        self.ref = rng.normal(size=(10, 9, 16, 16))
        self.ref[:] = self.ref[:1]
        self.plan = {"tick": self.tick, "order": self.order}
        sample = self.ref[0, self.tick, np.arange(32) % 16]
        ns = np.full((32, 8, 3), 33_000_000, dtype=np.int64)
        ns[:, 0, 0] = 30_000_000
        ns[:, 1:3, 0] = 10_000_000
        ns[:, :, 2] = np.arange(32)[:, None] + 1
        self.raw = {
            "base": np.broadcast_to(np.arange(100, 68, -1)[:, None], (32, 8)).copy(),
            "ns": ns,
            "scores": np.repeat(sample[:, None], 8, axis=1).astype(np.float32),
            "tick": self.tick.copy(),
            "order": self.order.copy(),
            "lengths": lengths,
            "timedLengths": np.tile(lengths, (2, 1)),
        }

    def verify(self, saved, hooks=True, superior=True):
        check(
            self.raw,
            saved,
            self.index,
            self.truth,
            self.ref,
            self.tick,
            self.order,
            hooks,
            superior,
        )

    def evaluate(self, hooks=True, superior=True):
        saved = compare(
            self.raw,
            self.plan,
            self.ref,
            targets(self.index, self.truth),
            hooks,
            superior,
        )
        self.verify(saved, hooks, superior)
        return saved

    def test_exact_threshold_and_fifth_direct_comparator(self):
        result = self.evaluate()
        self.assertTrue(result["efficient"])
        np.testing.assert_array_equal(result["totalBytes"], [101] * 8)
        self.raw["ns"][7, 7, 0] -= 1
        result = self.evaluate()
        np.testing.assert_array_equal(result["wins"], [True] * 4 + [False])
        self.assertFalse(result["efficient"])

    def test_independent_gates(self):
        result = self.evaluate(superior=False)
        self.assertFalse(result["efficient"])
        self.assertTrue(result["wins"].all())
        self.assertFalse(self.evaluate(hooks=False)["valid"])
        self.raw["ns"][-1, 3, 2] -= 1
        result = self.evaluate()
        np.testing.assert_array_equal(result["wins"], [False] + [True] * 4)
        self.assertFalse(result["efficient"])

    def test_alignment_and_near_zero_flips(self):
        for key in ("tick", "order", "timedLengths", "scores"):
            with self.subTest(key=key):
                orig = self.raw[key].copy()
                self.raw[key].flat[0] += 1
                self.assertFalse(self.evaluate()["valid"])
                self.raw[key] = orig
        self.ref[7, self.tick[0], 0, 0] = 1e-6
        self.raw["scores"][0, 7, 0] = -1e-6
        result = self.evaluate()
        self.assertLess(result["scoreError"][7], 1e-4)
        self.assertGreaterEqual(result["flips"][7], 1)
        self.assertFalse(result["valid"] or result["wins"].any())

    def test_malformed_samples(self):
        self.raw["ns"][0, 0, 0] = 0
        with self.assertRaises(ValueError):
            self.evaluate()
        self.raw["ns"][0, 0, 0] = 1
        self.raw["scores"][0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_quantile_and_audit(self):
        self.raw["ns"][:, 0, 0] = 1_000_000 * np.arange(32, 0, -1)
        result = self.evaluate()
        self.assertAlmostEqual(result["p95Ms"][0], 30.45)
        self.assertEqual(result["medianMs"][0], 16.5)
        result["p95Ms"][0] = 31
        with self.assertRaises(AssertionError):
            self.verify(result)

    def test_report_fact_and_twin_selection(self):
        self.tick[16:] = 8
        self.tick[:16] = 0
        self.raw["tick"] = self.tick.copy()
        answers = targets(self.index, self.truth)
        for site in range(32):
            for arm in range(8):
                score = np.where(answers[site], 1.0, -1.0)
                score[:arm] *= -1
                self.ref[arm, self.tick[site], site % 16] = score
                self.raw["scores"][site, arm] = score
        result = self.evaluate()
        self.assertTrue(result["valid"])
        np.testing.assert_array_equal(result["hits"], 512 - 32 * np.arange(8))
