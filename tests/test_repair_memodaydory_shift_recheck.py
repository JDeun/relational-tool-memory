"""Synthetic physical-layout and observation-budget checks."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_shift_recheck import evaluate, plan


class Recheck(unittest.TestCase):
    def setUp(self):
        self.layout = np.random.default_rng(361).permutation(32).reshape(8, 4)
        self.g = np.ones((8, 8))
        self.b = self.g.copy()
        self.a = np.full_like(self.g, 0.5)
        self.truth = np.zeros(self.g.shape, dtype=bool)
        for (row, j), slot in np.ndenumerate(self.layout):
            tool, k = divmod(slot, 4)
            first = 2 * j
            picked = tool % 2
            # Even tools tie with one disagreement per setting. Odd tools
            # disagree on the second setting in two distinct physical slots.
            if k == 0:
                self.b[row, first + 1] = 0
            if k == 1:
                self.b[row, first + picked] = -1
            invert = bool(k % 2)
            if invert:
                self.a[row, first : first + 2] = np.nextafter(0.5, 1.0)
            seen = bool(k // 2) ^ invert
            self.truth[row, first + picked] = seen
            self.truth[row, first + 1 - picked] = seen ^ invert

    def test_selection_and_policy_without_targets(self):
        p = plan(self.layout, self.g, self.b, self.a)
        np.testing.assert_array_equal(p["counts"], np.tile([[1, 1], [0, 2]], (4, 1)))
        np.testing.assert_array_equal(p["pick"], np.arange(8) % 2)
        np.testing.assert_array_equal(p["branches"][:, :, 0], self.layout % 2 == 1)
        np.testing.assert_array_equal(p["branches"][:, :, 1], self.layout % 2 == 0)
        for v in p.values():
            v.flags.writeable = False
        for truth in (self.truth, ~self.truth):
            out = evaluate(self.layout, p, truth, {})
            self.assertEqual(out["rows"], 32)
            self.assertEqual(
                out["arms"]["observeLearned"], {"hits": 32, "byTool": [4] * 8}
            )
            self.assertEqual(out["arms"]["observeSame"]["hits"], 16)
            self.assertEqual(out["arms"]["observeOpposite"]["hits"], 16)
            json.dumps(out, allow_nan=False)

    def test_only_held_setting_scores_and_no_crossed_signals(self):
        p = plan(self.layout, self.g, self.b, self.a)
        u = np.zeros_like(self.truth)
        for (row, j), slot in np.ndenumerate(self.layout):
            u[row, 2 * j + 1 - (slot // 4) % 2] = True
        copy = self.truth ^ ~u
        out = evaluate(self.layout, p, self.truth, {"copy": copy, "wrong": ~copy})[
            "arms"
        ]
        self.assertEqual(out["copy"]["hits"], 32)
        self.assertEqual(out["wrong"]["hits"], 0)
        for row, j in np.ndindex(self.layout.shape):
            tool = self.layout[row, j] // 4
            for side in (0, 1):
                # A previously unseen bit changes only the target. An
                # observed bit changes only that pair's prediction.
                changed = self.truth.copy()
                changed[row, 2 * j + side] ^= True
                scores = evaluate(self.layout, p, changed, {"copy": copy})["arms"]
                expected = [4] * 8
                expected[tool] = 3
                self.assertEqual(scores["observeLearned"]["byTool"], expected)
                self.assertEqual(scores["copy"]["hits"], 32 - int(side != tool % 2))

    def test_invalid_layout_magnitude_and_arm(self):
        with self.assertRaises(ValueError):
            plan(self.layout * 0, self.g, self.b, self.a)
        for v in (np.inf, np.nan, -1.0, 1.1):
            with self.assertRaises(ValueError):
                plan(self.layout, self.g, self.b, np.full_like(self.a, v))
        with self.assertRaises(ValueError):
            plan(self.layout, self.g, self.b, 1.0 - self.a * np.tile([0.0, 1.0], 4))
        policy = plan(self.layout, self.g, self.b, self.a)
        with self.assertRaises(ValueError):
            evaluate(self.layout, policy, self.truth, {"observeLearned": self.truth})
        policy["pick"][0] = 1
        with self.assertRaises(ValueError):
            evaluate(self.layout, policy, self.truth, {})
