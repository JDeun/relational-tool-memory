"""Synthetic sampling, graded path alignment and resource gates for R9606–07."""

import unittest

import numpy as np
from rtm_repair_memodayfocuspair_data import edges
from rtm_repair_memodaymixcost_check import check
from rtm_repair_memodaymixcost_check import schedule as independent
from rtm_repair_memodaymixcost_cost import compare, schedule, targets


class MixCost(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(772)
        self.index = edges(75)
        self.truth = rng.choice([-1, 1], (2, 32))
        self.answers = targets(self.index, self.truth)
        self.old = rng.choice([-1, 1], 32).astype(np.int8)
        self.flip = rng.random((2, 32))
        self.flip[0, 2] = self.flip[1, 30] = 0.5
        self.plan = schedule(self.old, self.flip)
        p = rng.uniform(0.01, 0.99, (16, 16))
        self.policy = {
            "scores": np.ones((26, 3, 16, 16)),
            "prob": p,
            "level": np.searchsorted([1 / 3, 2 / 3], p).astype(np.uint8),
        }
        self.lengths = np.tile([234, 256], (16, 1)) + np.arange(16)[:, None]
        ns = np.full((32, 7, 3), 33_000_000, np.int64)
        ns[:, 0, 0] = 30_000_000
        ns[:, 3, 0] = 15_000_000
        ns[:, 6, 0] = 55_000_000
        ns[:, :, 2] = np.arange(1, 33)[:, None]
        self.raw = {
            "scores": np.ones((32, 7, 16), np.float32),
            "order": self.plan["order"].copy(),
            "tick": self.plan["tick"].copy(),
            "lengths": np.tile(self.lengths, (2, 1)),
            "ns": ns,
            "base": np.broadcast_to(np.arange(100, 68, -1)[:, None], (32, 7)).copy(),
            "prob": np.tile(p[:, None], (2, 3, 1)),
            "level": np.tile(self.policy["level"][:, None], (2, 3, 1)).astype(np.int64),
        }

    def audit(self, saved, hooks=True, superior=True):
        tick, order = independent(self.old, self.flip)
        check(
            self.raw,
            saved,
            self.index,
            self.truth,
            self.policy,
            self.lengths,
            tick,
            order,
            hooks,
            superior,
        )

    def evaluate(self, hooks=True, superior=True):
        result = compare(
            self.raw,
            self.plan,
            self.policy,
            self.lengths,
            self.answers,
            hooks,
            superior,
        )
        self.audit(result, hooks, superior)
        return result

    def test_seeded_order_and_twin_ties(self):
        tick, order = independent(self.old, self.flip)
        np.testing.assert_array_equal(tick, self.plan["tick"])
        np.testing.assert_array_equal(order, self.plan["order"])
        np.testing.assert_array_equal(tick[[2, 30]], 4)
        self.flip[0, 1] = np.nan
        with self.assertRaises(ValueError):
            schedule(self.old, self.flip)

    def test_four_thresholds_and_speedup(self):
        result = self.evaluate()
        np.testing.assert_array_equal(result["wins"], np.ones(4, bool))
        self.assertTrue(result["efficient"])
        np.testing.assert_array_equal(result["totalBytes"], 101)
        self.assertEqual(result["speedup"], 55 / 30)
        self.assertFalse(self.evaluate(hooks=False)["valid"])
        self.assertFalse(self.evaluate(superior=False)["efficient"])
        self.raw["ns"][0, 5, 0] -= 1
        self.raw["ns"][-1, 2, 2] -= 1
        result = self.evaluate()
        np.testing.assert_array_equal(result["wins"], [1, 0, 1, 0])
        self.assertFalse(result["efficient"])

    def test_all_scores_and_provenance(self):
        ref = self.policy["scores"]
        ref[:] = np.random.default_rng(75).standard_normal(ref.shape)
        arms = [0, 3, 4, 1, 13, 14, 25]
        for j in range(32):
            self.raw["scores"][j] = ref[arms, self.plan["tick"][j] // 4, j % 16]
        self.assertTrue(self.evaluate()["valid"])
        for name in ("order", "lengths", "tick", "scores"):
            with self.subTest(name=name):
                original = self.raw[name].copy()
                self.raw[name].flat[-1] += 1
                self.assertFalse(self.evaluate()["valid"])
                self.raw[name] = original

    def test_probability_tolerance_and_level_changes(self):
        self.raw["prob"][30, 1, 7] += 0.99e-9
        self.assertTrue(self.evaluate()["valid"])
        self.raw["prob"][30, 1, 7] += 0.02e-9
        self.assertFalse(self.evaluate()["valid"])
        self.raw["prob"][30, 1, 7] = self.policy["prob"][14, 7]
        self.raw["level"][17, 2, 10] = (self.raw["level"][17, 2, 10] + 1) % 3
        self.assertFalse(self.evaluate()["valid"])

    def test_near_zero_flip(self):
        self.policy["scores"][14, :, 0, 0] = 1e-7
        self.raw["scores"][[0, 16], 5, 0] = [-1e-7, 1e-7]
        result = self.evaluate()
        self.assertLess(result["scoreError"][5], 1e-4)
        self.assertEqual(result["flips"][5], 1)
        self.assertFalse(result["valid"])

    def test_quantiles_and_tampering(self):
        self.raw["ns"][:, 1, 0] = np.arange(32, 0, -1) * 1_000_000
        result = self.evaluate()
        self.assertEqual(result["medianMs"][1], 16.5)
        self.assertAlmostEqual(result["p95Ms"][1], 30.45)
        result["speedup"] += 0.1
        with self.assertRaises(AssertionError):
            self.audit(result)
        self.raw["ns"][0, 0, 0] = 0
        with self.assertRaises(ValueError):
            self.evaluate()


if __name__ == "__main__":
    unittest.main()
