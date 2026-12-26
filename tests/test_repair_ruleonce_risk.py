"""R7353. Compare integer DP risk to a synthetic multinomial grid search."""

import math
import unittest

import numpy as np
from rtm_repair_ruleonce_risk import _thresholds, verify
from test_repair_ruletrust_check import _sample


def _reference(prev):
    p = np.repeat([0.25, 0.5, 0.7, 0.95], 3)
    e = np.tile([0.05, 0.2, 0.35], 4)
    w = (1 - p) / 3
    delta = w * (1 - e) - p * e
    a = p * (1 - e) + w * e
    b = p * e + w * (1 - e)
    grid = np.arange(251) / 1000
    threshold, gain, decisions = [], [], []
    for n in range(16):
        table = np.zeros((136, 12))
        for j, (u, v) in enumerate(prev["bins"]):
            if u + v <= n:
                coefficient = math.comb(n, u) * math.comb(n - u, v)
                table[j] = coefficient * a ** (n - u - v) * b**u * (2 * w) ** v
        posterior = (table @ delta) / np.where(table.sum(1) > 0, table.sum(1), 1)
        edit = posterior[None] > grid[:, None] + 1e-12
        gains = (edit @ table) * delta
        values = np.where(gains.min(1) >= -0.005 - 1e-12, gains.mean(1), -np.inf)
        pick = np.flatnonzero(values >= values.max() - 1e-12)[-1]
        threshold.append(grid[pick])
        gain.append(gains[pick])
        decisions.append(edit[pick])
    available = prev["category"][:, 0, 0] != 3
    extra = prev["state"][..., 1].copy()
    for slot in range(16):
        n = available.sum() - available[slot]
        for w, bit in np.ndindex(4, 2):
            if prev["category"][slot, w, bit] == 1:
                extra[slot, w, bit, decisions[n]] = prev["aligned"][slot, w, bit]
    return {
        "threshold": np.array(threshold),
        "gain": np.array(gain),
        "state": np.concatenate([prev["state"], extra[..., None]], axis=-1),
    }, decisions


class RuleOnceRisk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prev = _sample()[1]
        cls.f, cls.decisions = _reference(cls.prev)

    def test_all_thresholds_and_all_valid_decisions(self):
        self.assertIsNone(verify(self.f, self.prev))
        for n, (threshold, gain, rule) in enumerate(_thresholds()):
            self.assertGreaterEqual(min(gain), -0.005 - 1e-12)
            self.assertAlmostEqual(threshold, self.f["threshold"][n])
            for j, row in enumerate(self.prev["bins"]):
                if row.sum() <= n:
                    self.assertEqual(rule[tuple(row)], self.decisions[n][j])

    def test_largest_threshold_when_actions_are_tied(self):
        self.assertEqual(self.f["threshold"][0], 0.25)
        np.testing.assert_array_equal(self.f["gain"][0], 0)
        bad = self.f["threshold"].copy()
        bad[0] -= 0.001
        with self.assertRaises(AssertionError):
            verify({**self.f, "threshold": bad}, self.prev)

    def test_reject_changed_gains_and_actions(self):
        bad = self.f["gain"].copy()
        bad[15, 11] += 1e-8
        with self.assertRaises(AssertionError):
            verify({**self.f, "gain": bad}, self.prev)
        j = np.flatnonzero(self.prev["bins"].sum(1) == 13)[0]
        for action in (0, 4):
            bad = self.f["state"].copy()
            bad[0, 1, 0, j, action] ^= 1
            with self.assertRaises(AssertionError):
                verify({**self.f, "state": bad}, self.prev)

    def test_only_valid_bins_checked(self):
        bad = self.f["state"].copy()
        j = np.flatnonzero(self.prev["bins"].sum(1) == 14)[0]
        bad[0, 1, 0, j] = 99
        self.assertIsNone(verify({**self.f, "state": bad}, self.prev))
        bad[15, 1, 0, j, 4] = 99
        with self.assertRaises(AssertionError):
            verify({**self.f, "state": bad}, self.prev)
