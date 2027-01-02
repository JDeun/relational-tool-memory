"""Synthetic timing records for R9596 and its independent audit."""

import unittest

import numpy as np
from rtm_repair_memodayfocuspair_data import edges
from rtm_repair_memodayselectgain_check import check
from rtm_repair_memodayselectgain_check import schedule as independent
from rtm_repair_memodayselectgain_cost import compare, schedule, targets


class Cost(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(37)
        self.index = edges(75)
        self.truth = rng.choice([-1, 1], (2, 32))
        self.answers = targets(self.index, self.truth)
        self.old = rng.choice([-1, 1], 32).astype(np.int8)
        self.prob = rng.random((2, 32))
        self.prob[0, 2] = 0.5
        self.plan = schedule(self.old, self.prob)
        self.reference = np.ones((26, 3, 16, 16))
        lengths = np.tile([234, 256], (16, 1))
        ns = np.full((32, 12, 3), 33_000_000, np.int64)
        ns[:, 0, 0] = 30_000_000
        ns[:, [1, 2, 8, 9, 10], 0] = 15_000_000
        ns[:, :, 2] = np.arange(1, 33)[:, None]
        self.raw = {
            "scores": np.ones((32, 12, 16), np.float32),
            "order": self.plan["order"].copy(),
            "tick": self.plan["tick"].copy(),
            "lengths": lengths,
            "timedLengths": np.tile(lengths, (2, 1)),
            "ns": ns,
            "base": np.broadcast_to(np.arange(100, 68, -1)[:, None], (32, 12)).copy(),
        }

    def audit(self, saved, hooks=True, superior=True):
        tick, order = independent(self.old, self.prob)
        check(
            self.raw,
            saved,
            self.index,
            self.truth,
            self.reference,
            tick,
            order,
            hooks,
            superior,
        )

    def evaluate(self, hooks=True, superior=True):
        result = compare(
            self.raw, self.plan, self.reference, self.answers, hooks, superior
        )
        self.audit(result, hooks, superior)
        return result

    def test_order_tick_and_ties(self):
        tick, order = independent(self.old, self.prob)
        np.testing.assert_array_equal(tick, self.plan["tick"])
        np.testing.assert_array_equal(order, self.plan["order"])
        self.assertEqual(tick[2], 4)
        self.prob[0, 1] = np.nan
        with self.assertRaises(ValueError):
            schedule(self.old, self.prob)

    def test_six_thresholds_and_two_cache_ratios(self):
        result = self.evaluate()
        np.testing.assert_array_equal(result["wins"], np.ones(6, bool))
        self.assertTrue(result["efficient"])
        np.testing.assert_array_equal(result["totalBytes"], 101)
        np.testing.assert_allclose(result["cacheSpeedup"], [2.0, 2.2])
        self.raw["ns"][0, 11, 0] -= 1
        self.raw["ns"][-1, 5, 2] -= 1
        result = self.evaluate()
        np.testing.assert_array_equal(result["wins"], [1, 1, 0, 1, 1, 0])
        self.assertFalse(result["efficient"])

    def test_repeated_profiles(self):
        for i in range(26):
            self.reference[i] = np.arange(3)[:, None, None] / 10 + i - 5.5
        arms = [0, 1, 12, 3, 4, 5, 6, 7, 0, 4, 10, 14]
        for j in range(32):
            self.raw["scores"][j] = self.reference[
                arms, self.plan["tick"][j] // 4, j % 16
            ]
        result = self.evaluate()
        self.assertTrue(result["valid"])
        x = result["hits"]
        self.assertEqual(x[8], x[0])
        self.assertEqual(x[9], x[4])
        self.assertFalse(self.evaluate(hooks=False)["valid"])
        self.assertFalse(self.evaluate(superior=False)["efficient"])
        self.raw["scores"][5, 9, 2] += 0.01
        self.assertFalse(self.evaluate()["valid"])

    def test_near_zero_flip_and_corrupted_provenance(self):
        self.reference[14, self.plan["tick"][0] // 4, 0, 0] = 1e-7
        self.raw["scores"][:, 11, 0] = self.reference[
            14, self.plan["tick"] // 4, np.arange(32) % 16, 0
        ]
        self.raw["scores"][0, 11, 0] = -1e-7
        result = self.evaluate()
        self.assertLess(result["scoreError"][11], 1e-4)
        self.assertEqual(result["flips"][11], 1)
        self.assertFalse(result["valid"])
        self.raw["scores"][0, 11, 0] = 1e-7
        for name in ("order", "timedLengths", "tick"):
            with self.subTest(name=name):
                original = self.raw[name].copy()
                self.raw[name].flat[0] += 1
                self.assertFalse(self.evaluate()["valid"])
                self.raw[name] = original

    def test_bad_sample_and_quantile(self):
        self.raw["ns"][:, 1, 0] = np.arange(32, 0, -1) * 1_000_000
        result = self.evaluate()
        self.assertEqual(result["medianMs"][1], 16.5)
        self.assertAlmostEqual(result["p95Ms"][1], 30.45)
        result["cacheSpeedup"][0] += 0.1
        with self.assertRaises(AssertionError):
            self.audit(result)
        self.raw["ns"][0, 0, 0] = 0
        with self.assertRaises(ValueError):
            self.evaluate()
