"""Matched hinge cost and independent audit on artificial arrays only."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayhinge_check as check
import rtm_repair_memodayhinge_cost as cost


class Timing(unittest.TestCase):
    def setUp(self):
        self.ix = np.zeros((512, 3, 2, 4, 32), np.uint8)
        self.ix[0, 1, 1, 1::2, 17] = 8
        self.plan = cost.schedule(self.ix)
        self.grid = np.zeros((15, 3, 3, 16, 16), np.float32)
        self.grid[4, 2, 2, 1] = -2
        self.raw = {
            **{k: v.copy() for k, v in self.plan.items()},
            "ns": np.full((5, 4, 32, 7, 3), 10, np.int64),
            "scores": np.zeros((5, 4, 32, 7, 16), np.float32),
        }
        self.raw["scores"][:, 1::2, 17, 4] = -2
        self.raw["ns"][..., 0, 0] = 9

    def verify(self, hooks=True, retained=True, internal=True):
        args = self.grid, hooks, retained, internal
        result = cost.compare(self.raw, self.plan, *args)
        steps, order = check.reconstruct({"indices": self.ix, **self.plan})
        other = check.audit(self.raw, steps, order, *args)
        for key in result:
            np.testing.assert_allclose(result[key], other[key], rtol=1e-12)
        return result

    def test_threshold_and_gate(self):
        result = self.verify()
        self.assertTrue(result["saves"] and result["wins"])
        self.assertFalse(self.verify(retained=False)["saves"])
        self.assertFalse(self.verify(internal=False)["wins"])
        self.assertFalse(self.verify(hooks=False)["valid"])

    def test_peak_and_latency(self):
        self.raw["ns"][4, 3, 31, 0, 2] = 11
        self.raw["ns"][..., 1, 2] = 11
        result = self.verify()
        self.assertTrue(result["saves"])
        self.assertFalse(result["wins"])
        self.raw["ns"][:3, 0, 0, 0, 0] += 1
        self.assertFalse(self.verify()["saves"])

    def test_tail_and_trial_sum(self):
        ns = self.raw["ns"]
        ns[..., 5, 0] = np.arange(1, 641).reshape(5, 4, 32)
        ns[:2, 0, 0, 5, 1] += 100
        ns[2:4, 0, 1, 5, 1] += 200
        result = self.verify()
        self.assertAlmostEqual(result["p95Ms"][5] * 1e6, 608.05)
        self.assertEqual(result["cpuMs"][5], 1380 / 1e6)

    def test_rollback_and_sign(self):
        self.raw["scores"][0, 0, 0, 0, 0] = -1e-6
        self.assertFalse(self.verify()["restored"])
        self.raw["scores"][0, ::2, 0, 0, 0] = 1e-6
        result = self.verify()
        self.assertTrue(result["restored"])
        self.assertEqual(result["flips"][0], 2)
        self.assertFalse(result["valid"] or result["saves"] or result["wins"])

    def test_schedule_mismatch(self):
        self.raw["order"][1, 1, 0] = np.roll(self.raw["order"][1, 1, 0], 1)
        with self.assertRaises(AssertionError):
            self.verify()
        self.ix[0, 1, 1, 3, 17] = 0
        with self.assertRaises(ValueError):
            cost.schedule(self.ix)

    def test_reports_synthetic(self):
        source = {
            9695: {"indices": self.ix, **self.plan},
            9696: self.raw,
            9697: self.raw,
            9698: {"scores": np.stack((self.grid, self.grid))},
            9700: {
                "hooks": np.array([True, False]),
                "internal": np.array([False, True]),
                "retained": np.array([True, True]),
            },
        }
        with (
            patch.object(cost.m, "read", side_effect=source.__getitem__),
            patch.object(cost.m, "meta", return_value={}),
        ):
            source[9701] = cost.report()[1]
            verified = check.report()[1]
            self.assertTrue(verified["reproduced"])
            np.testing.assert_array_equal(verified["saves"], [True, False])
            np.testing.assert_array_equal(verified["wins"], [False, False])
            source[9701]["wins"][1] = True
            with self.assertRaises(AssertionError):
                check.report()
