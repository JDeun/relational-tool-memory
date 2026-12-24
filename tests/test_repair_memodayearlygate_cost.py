"""Synthetic seven-path timings with separate noninferiority and throughput tests."""

import unittest

import numpy as np
from rtm_repair_memodayearlygate_check import check
from rtm_repair_memodayearlygate_cost import compare, targets
from rtm_repair_memodayfocuspair_data import edges


class EarlyGateCost(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(32)
        self.index = edges(90)
        self.truth = rng.choice([-1, 1], (2, 32))
        self.tick = rng.integers(9, size=32, dtype=np.uint8)
        self.order = np.stack([rng.permutation(7) for _ in range(32)])
        self.lengths = np.tile([300, 320], (16, 1))
        self.ref = rng.normal(size=(10, 9, 16, 16))
        self.ref[:] = self.ref[:1]
        self.plan = {"tick": self.tick, "order": self.order}
        sample = self.ref[0, self.tick, np.arange(32) % 16]
        ns = np.full((32, 7, 3), 33_000_000, dtype=np.int64)
        ns[:, 0, 0] = 30_000_000
        ns[:, 1, 0] = 40_000_000
        ns[:, 2, 0] = 10_000_000
        ns[:, :, 2] = np.arange(32)[:, None] + 1
        self.raw = {
            "base": np.broadcast_to(np.arange(100, 68, -1)[:, None], (32, 7)).copy(),
            "ns": ns,
            "scores": np.repeat(sample[:, None], 7, axis=1).astype(np.float32),
            "tick": self.tick.copy(),
            "order": self.order.copy(),
            "lengths": self.lengths,
            "timedLengths": np.tile(self.lengths, (2, 1)),
        }

    def evaluate(self, hooks=True, maintained=True, superior=True):
        saved = compare(
            self.raw,
            self.plan,
            self.ref,
            targets(self.index, self.truth),
            hooks,
            maintained,
            superior,
        )
        check(
            self.raw,
            saved,
            self.index,
            self.truth,
            self.ref,
            self.tick,
            self.order,
            hooks,
            maintained,
            superior,
        )
        return saved

    def test_inclusive_thresholds_and_paired_total_peak(self):
        result = self.evaluate()
        self.assertTrue(result["efficient"] and result["kept"])
        np.testing.assert_array_equal(result["totalBytes"], [101] * 7)
        self.raw["ns"][1, 3, 0] -= 1
        result = self.evaluate()
        np.testing.assert_array_equal(result["wins"], [False, True, True, True])
        self.assertFalse(result["efficient"])
        self.assertTrue(result["kept"])
        self.raw["ns"][1, 1, 0] -= 1
        self.assertFalse(self.evaluate()["kept"])

    def test_separate_evidence_and_resource_gates(self):
        result = self.evaluate(superior=False)
        self.assertFalse(result["efficient"])
        self.assertTrue(result["kept"] and result["wins"].all())
        self.assertFalse(self.evaluate(maintained=False, superior=False)["kept"])
        self.assertFalse(self.evaluate(hooks=False)["valid"])
        self.raw["ns"][-1, 0, 2] += 1
        result = self.evaluate()
        self.assertFalse(result["efficient"] or result["kept"])

    def test_setup_and_prediction_integrity(self):
        for key in ("tick", "order", "timedLengths", "scores"):
            with self.subTest(key=key):
                orig = self.raw[key].copy()
                self.raw[key].flat[0] += 1
                self.assertFalse(self.evaluate()["valid"])
                self.raw[key] = orig
        self.ref[3, self.tick[0], 0, 0] = 1e-6
        self.raw["scores"][0, 3, 0] = -1e-6
        result = self.evaluate()
        self.assertLess(result["scoreError"][3], 1e-4)
        self.assertGreaterEqual(result["flips"][3], 1)
        self.assertFalse(result["valid"] or result["wins"].any() or result["kept"])
        self.raw["ns"][0, 0, 0] = 0
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_arm_and_twin_alignment(self):
        self.tick[16:] = 8
        self.tick[:16] = 0
        self.raw["tick"] = self.tick.copy()
        truth = targets(self.index, self.truth)
        for site in range(32):
            for arm in range(7):
                score = np.where(truth[site], 1.0, -1.0)
                score[:arm] *= -1
                self.ref[arm, self.tick[site], site % 16] = score
                self.raw["scores"][site, arm] = score
        result = self.evaluate()
        self.assertTrue(result["valid"])
        np.testing.assert_array_equal(result["hits"], 512 - 32 * np.arange(7))
