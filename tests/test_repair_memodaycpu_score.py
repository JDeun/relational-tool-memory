"""The cost comparison must preserve all observations and every frozen answer."""

import unittest

import numpy as np
from rtm_repair_memodaycpu_score import summarize
from rtm_repair_memodaycpu_verify import _inputs, _percentile


class CpuComparison(unittest.TestCase):
    def setUp(self):
        schedule = np.random.default_rng(858404).permutation(np.arange(256) % 32)
        self.raw = {
            "timedOrder": schedule.reshape(32, 8),
            "cpuNs": np.full((11, 32), 500_000),
            "wallNs": np.full((11, 32), 1_000_000),
            "timedPred": np.zeros((11, 32, 8), dtype=np.int64),
            "margin": np.ones((11, 32, 8)),
            "calls": np.int64(5696),
            "headBytes": np.int64(10000),
            "weights": np.int64(10),
        }
        self.locked = {
            "prediction": np.zeros((1, 1, 9, 256, 32), dtype=np.int64),
            "score": np.ones((1, 1, 8, 256)),
        }
        self.graded = {
            "target": np.zeros((512, 32), dtype=np.int64),
            "cost_hits": np.array([[256], [256]]),
            "cost_wallSum": np.array([[64.0], [128.0]]),
            "cost_correctPerSecond": np.array([[4000.0], [2000.0]]),
        }

    def evaluate(self):
        return summarize(self.raw, self.locked, self.graded)

    def test_units_and_thresholds(self):
        _inputs(self.raw)
        self.raw["wallNs"][0] *= 3
        score = self.evaluate()
        self.assertEqual(score["hits"], 256)
        self.assertEqual(score["medianSeconds"], 0.032)
        self.assertEqual(score["correctPerSecond"], 8000)
        self.assertTrue(score["passBoth"])
        np.testing.assert_array_equal(score["batchMs"], [1, 3])
        self.assertEqual(_percentile([100, 0, 50], 0.95), 95)
        self.graded["cost_wallSum"][0] = 63.99
        self.assertFalse(self.evaluate()["passBoth"])

    def test_each_pass_is_checked(self):
        self.raw["timedPred"][-1, -1, -1] = 1
        with self.assertRaises(ValueError):
            self.evaluate()
        self.raw["timedPred"][-1, -1, -1] = 0
        self.raw["margin"][0, 0, 0] += 1e-8
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_sql_budget_and_order(self):
        self.raw["calls"] += 1
        with self.assertRaises(ValueError):
            self.evaluate()
        self.raw["calls"] -= 1
        self.raw["timedOrder"] = self.raw["timedOrder"][::-1]
        with self.assertRaises(AssertionError):
            _inputs(self.raw)
