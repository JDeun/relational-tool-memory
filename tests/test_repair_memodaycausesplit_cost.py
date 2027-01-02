"""Synthetic schedule, score and efficiency checks for R9634 and R9635."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaycausesplit_check as audit
import rtm_repair_memodaycausesplit_cost as cost
from rtm_repair_memodaycausesplit_check import check
from rtm_repair_memodaycausesplit_check import schedule as independent
from rtm_repair_memodaycausesplit_cost import compare, schedule, targets
from rtm_repair_memodayfocuspair_data import edges

eq = np.testing.assert_array_equal


class CauseSplitCost(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(9634)
        self.index = edges(29)
        self.truth = rng.choice([-1, 1], (2, 32))
        self.answers = targets(self.index, self.truth)
        shape = (512, 2, 2, 4, 32)
        self.ticks = rng.integers(3, size=shape, dtype=np.uint8)
        self.causes = np.zeros(shape, np.uint8)
        self.causes[0, 0, 1, 1] = 2
        self.plan = schedule(self.ticks, self.causes)
        self.ref = np.ones((24, 3, 3, 16, 16))
        ns = np.full((32, 11, 3), 33_000_000, np.int64)
        ns[:, 0, 0] = 30_000_000
        ns[:, [1, 7, 8], 0] = 15_000_000
        ns[:, :, 2] = np.arange(1, 33)[:, None]
        lengths = np.tile([234, 256], (16, 1)) + np.arange(16)[:, None]
        self.raw = {
            **{k: v.copy() for k, v in self.plan.items()},
            "scores": np.ones((32, 11, 16), np.float32),
            "lengths": lengths,
            "timedLengths": np.tile(lengths, (2, 1)),
            "ns": ns,
            "base": np.broadcast_to(np.arange(100, 68, -1)[:, None], (32, 11)).copy(),
        }

    def audit(self, saved, hooks=True, superior=True):
        check(
            self.raw,
            saved,
            self.index,
            self.truth,
            self.ref,
            independent(self.ticks, self.causes),
            hooks,
            superior,
        )

    def evaluate(self, hooks=True, superior=True):
        result = compare(self.raw, self.plan, self.ref, self.answers, hooks, superior)
        self.audit(result, hooks, superior)
        return result

    def test_report_joins_original_routes_to_split_scores(self):
        original = {
            9617: {"index": self.index},
            9618: {"truth": self.truth[None]},
            9624: {"ticks": self.ticks, "cause": self.causes},
        }
        split = {
            9629: self.raw,
            9630: self.raw,
            9631: {"scores": np.stack([self.ref, self.ref])},
            9633: {
                "hooks": np.array([True, True]),
                "superior": np.array([True, False]),
            },
        }
        with (
            patch.object(cost.prev, "read", side_effect=original.__getitem__),
            patch.object(cost.m, "read", side_effect=split.__getitem__),
            patch.object(cost.m, "PINS", {i: str(i) for i in range(9617, 9635)}),
        ):
            meta, split[9634] = cost.report()
            self.assertEqual(meta["run"], 9634)
            self.assertEqual(meta["seed"], 963401)
            meta, result = audit.report()
            self.assertEqual(meta["run"], 9635)
            eq(result["valid"], [True, True])
            eq(result["efficient"], [True, False])
            self.assertFalse(result["efficientBoth"])

    def test_independent_twins(self):
        tick, cause, order = independent(self.ticks, self.causes)
        eq(tick, self.plan["tick"])
        eq(order, self.plan["order"])
        eq(cause, self.plan["cause"])
        eq(cause, np.repeat([0, 2], 16))
        self.ticks[0, 0, 0, 1, 7] = 3
        with self.assertRaises(ValueError):
            schedule(self.ticks, self.causes)

    def test_all_seven_thresholds(self):
        result = self.evaluate()
        eq(result["wins"], np.ones(7, bool))
        self.assertTrue(result["efficient"])
        eq(result["totalBytes"], 101)
        self.assertFalse(self.evaluate(hooks=False)["valid"])
        self.assertFalse(self.evaluate(superior=False)["efficient"])
        for j, arm in enumerate((2, 3, 4, 5, 6, 9, 10)):
            expected = np.ones(7, bool)
            expected[j] = False
            with self.subTest(arm=arm):
                self.raw["ns"][0, arm, 0] -= 1
                eq(self.evaluate()["wins"], expected)
                self.raw["ns"][0, arm, 0] += 1
                self.raw["ns"][-1, arm, 2] -= 1
                eq(self.evaluate()["wins"], expected)
                self.raw["ns"][-1, arm, 2] += 1

    def test_full_reference_grid(self):
        self.ref[:] = np.random.default_rng(2).standard_normal(self.ref.shape)
        arms = [0, 1, 3, 4, 5, 6, 7, 8, 9, 20, 21]
        for j in range(32):
            t, c = self.plan["tick"][j], self.plan["cause"][j]
            self.raw["scores"][j] = self.ref[arms, c, t, j % 16]
        self.assertTrue(self.evaluate()["valid"])
        for name in ("order", "lengths", "timedLengths", "tick", "cause", "scores"):
            with self.subTest(name=name):
                original = self.raw[name].copy()
                self.raw[name].flat[0] += 1
                self.assertFalse(self.evaluate()["valid"])
                self.raw[name] = original

    def test_error_threshold_and_sign(self):
        self.raw["scores"][0, 7, 0] += 0.99e-4
        self.assertTrue(self.evaluate()["valid"])
        self.raw["scores"][0, 7, 0] += 0.02e-4
        self.assertFalse(self.evaluate()["valid"])
        self.raw["scores"][0, 7, 0] = 1
        self.ref[9, :, :, 0, 0] = 1e-7
        self.raw["scores"][[0, 16], 8, 0] = [-1e-7, 1e-7]
        result = self.evaluate()
        self.assertLess(result["scoreError"][8], 1e-4)
        self.assertEqual(result["flips"][8], 1)
        self.assertFalse(result["valid"])

    def test_quantiles_and_tampering(self):
        self.raw["ns"][:, 1, 0] = np.arange(32, 0, -1) * 1_000_000
        result = self.evaluate()
        self.assertEqual(result["medianMs"][1], 16.5)
        self.assertAlmostEqual(result["p95Ms"][1], 30.45)
        for key in ("rate", "wallMs", "p95Ms", "totalBytes", "hits", "flips"):
            damaged = result[key].copy()
            damaged[2] += 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                self.audit(result | {key: damaged})
        self.raw["ns"][0, 0, 0] = 0
        with self.assertRaises(ValueError):
            self.evaluate()
