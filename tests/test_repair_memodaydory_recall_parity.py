"""Synthetic tests only. No imports of the registered live question panel."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_recall_parity import summarize


class Response(unittest.TestCase):
    def setUp(self):
        self.s = np.zeros((10, 8, 4, 2), np.float32)
        self.y = np.ones((8, 4, 2), bool)
        self.g = np.full((8, 4), -0.5, np.float32)
        self.layout = np.arange(32).reshape(4, 8).T

    def read(self):
        return json.loads(
            json.dumps(summarize(self.s, self.y, self.layout, self.g), allow_nan=False)
        )

    def test_common_shift_cannot_come_from_gap(self):
        self.s[:] = -0.125
        self.s[2] = 0.25
        self.s[5] = -0.5
        r = self.read()
        self.assertTrue(r["consistent_direction"])
        self.assertEqual(r["active_right"]["pairs"], 32)
        self.assertEqual(r["overall"]["credit_numerators"], [24 * 64, 0, 0, 0])
        self.assertEqual(r["overall"]["outside_near_zero_rows"], 64)
        self.assertEqual(r["overall"]["subset_both"], [0, 32] * 8)
        self.assertEqual(
            r["outside_contrast"]["2"],
            {"fixed": 64, "lost": 0, "pairs": 32, "both": 32},
        )
        self.assertEqual(r["outside_contrast"]["3"]["pairs"], 0)
        self.assertEqual([x["vs_reverse"] for x in r["leave_out"]], [56] * 8)

    def test_even_response(self):
        self.s[2] = self.s[5] = [1, -1]
        self.g[:] = 0.75
        r = self.read()
        self.assertFalse(r["consistent_direction"])
        self.assertEqual(r["overall"]["credit_numerators"], [0, 0, 0, 24 * 32])
        self.assertEqual(r["near_zero_rows"], 64)
        self.assertEqual(r["active_wrong"]["pairs"], 32)
        self.assertEqual(r["overall"]["outside_near_zero_numerators"], [0] * 4)

    def test_single_scenario_and_bypass(self):
        self.g[:] = 0
        m = self.layout // 4 == 6
        self.g[m] = -1
        self.s[2, m] = 1
        self.s[5, m] = -1
        r = self.read()
        self.assertTrue(r["overall"]["direction"])
        self.assertFalse(r["consistent_direction"])
        self.assertEqual(r["abstain"]["pairs"], 28)
        self.assertEqual(r["leave_out"][6]["pairs"], 28)
        self.assertEqual(r["leave_out"][6]["vs_reverse"], 0)
        self.assertEqual(r["by_scenario"][6]["vs_reverse"], 8)
        self.assertEqual(
            [z["scenario"] for z in r["traces"]], (self.layout.ravel() // 4).tolist()
        )
        self.s[2, 0, 0, 1] = 1
        with self.assertRaises(ValueError):
            self.read()

    def test_random_credits(self):
        rng = np.random.default_rng(141001)
        self.s[:] = rng.normal(size=self.s.shape)
        self.y[:] = rng.random(self.y.shape) > 0.5
        self.g[:] = rng.uniform(-1, 1, size=self.g.shape)
        r = self.read()
        for group in (
            r["overall"],
            *r["leave_out"],
            *r["by_scenario"],
            r["active_right"],
            r["active_wrong"],
        ):
            self.assertEqual(
                sum(group["credit_numerators"]),
                24 * (group["hits"][2] - group["hits"][0]),
            )
            self.assertEqual(group["subset_hits"][15], group["hits"][2])
            self.assertEqual(group["subset_hits"][0], group["hits"][0])
            self.assertEqual(
                group["credit_numerators"],
                [
                    a - b
                    for a, b in zip(
                        group["fixed_numerators"], group["lost_numerators"], strict=True
                    )
                ],
            )
        self.layout[0, 0] = 1
        with self.assertRaises(ValueError):
            self.read()
