"""Synthetic tests of early and terminal contrasts and paired policy selection."""

import unittest

import numpy as np
from rtm_repair_memodayearlygate_policy import decode
from rtm_repair_memodayearlygate_score import gates, random_context

eq = np.testing.assert_array_equal


def head(name, center=(0, 0)):
    return {
        name + "_loc": np.asarray(center, float)[:, None],
        name + "_w": np.ones((2, 1)),
        name + "_sd": np.ones((2, 1)),
        name + "_bias": np.zeros(2),
    }


def panel():
    raw = {}
    for key, endpoints in (("x", (4, -2)), ("z", (1, 5)), ("h", (7, 1))):
        raw[key] = np.broadcast_to(
            np.array(endpoints, np.float32)[:, None, None, None], (2, 64, 4, 1)
        )
    shifted = np.empty((2, 9, 64, 4, 1), np.float32)
    t = np.arange(9)[:, None, None, None] - 4
    shifted[0] = 3 + 2 * t
    shifted[1] = 4 - t
    raw["shifted"] = shifted
    return raw, head("avgX") | head("avgZ") | head("tail"), head("relevant", (5, 6))


class EarlyGateScore(unittest.TestCase):
    def test_readout_order_and_fallback(self):
        raw, reader, detector = panel()
        # A zero response falls back even at positive relevance and nonneutral trust.
        raw["shifted"][0, 8, 0, 1] = 3
        result = decode(raw, reader, detector)
        s = result["scores"]
        eq(s.shape, (10, 9, 16, 16))
        eq(s.dtype, np.float64)
        eq(result["margin"][0], np.tile([1] * 4 + [0] * 4, 2))
        t = np.arange(9) - 4
        for arm, slope in ((0, 2), (1, -1), (3, 0.75), (4, -0.5), (7, 2)):
            eq(s[arm, :, 0, 0], np.where(t == 0, 1, slope * t))
        eq(s[[0, 1, 2, 3, 4], :, :, 4:8], 1)
        eq(s[0, 8, 0, 1], 1)
        eq(s[5, :, 0, 4], 1 + 0.75 * t)
        eq(s[6, :, 0, 4], 3 - 0.5 * t)
        eq(s[8], s[0, ::-1])
        eq(s[9], s[0])
        eq(result["opened"][0], s[7] > 0)
        eq(result["opened"][1, :, 0, 4], t <= 0)

    def test_reversed_reports_reverse_trust(self):
        raw, reader, detector = panel()
        scores = decode(raw, reader, detector)
        swap = {key: raw[key][::-1] for key in ("x", "z", "h")}
        swap["shifted"] = raw["shifted"][:, ::-1]
        changed = decode(swap, reader, detector)
        eq(changed["scores"], scores["scores"][:, ::-1])
        eq(changed["margin"], scores["margin"])
        raw["shifted"][0, 0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            decode(raw, reader, detector)

    def test_matched_rates_stay_language_specific(self):
        policy = {
            "margin": np.zeros((2, 16, 16)),
            "scores": np.zeros((2, 10, 9, 16, 16)),
            "opened": np.zeros((2, 2, 9, 16, 16), bool),
        }
        # One quarter English and one half Korean.
        policy["margin"][:, :, [0, 1, 4, 5, 6, 7]] = 1
        policy["opened"][:, 0, 8] = True
        policy["opened"][:, 1, 8, :, [4, 5, 6, 7, 12, 13, 14, 15]] = True
        tick = np.full((3, 2, 32), 8)
        truth = np.ones_like(tick)
        truth[1] = -1
        truth[2, 1] = -1
        labels = np.broadcast_to([1, 0], (16, 16, 2))
        random = random_context(policy, labels, tick, truth)
        eq(random.shape, (2, 2, 3, 16))
        eq(random[:, 0], np.broadcast_to(np.array([12, 20, 16])[:, None], (2, 3, 16)))
        eq(random[:, 1], np.broadcast_to(np.array([8, 24, 16])[:, None], (2, 3, 16)))

    def test_inclusive_gain_strict_lower_bound_and_repair(self):
        gain = np.full((2, 3, 2, 10), 8.0)
        ci = np.ones((2, 3, 2, 10, 2))
        sel = np.full((2, 2), 8.0)
        bounds = np.ones((2, 2, 2))
        gain[:, 0, 1, 1:] = -1
        gain[0, 0, 1, 9] = -1.01
        ci[0, 0, 0, 1, 0] = -8
        bounds[1, 0, 0] = 0
        result = gates(gain, ci, sel, bounds, True)
        eq(result["maintained"], [False, True])
        eq(result["effective"], True)
        eq(result["superior"], [False, True])
        eq(result["selective"], [[True, True], [False, True]])
        for v in gates(gain, ci, sel, bounds, False).values():
            eq(v, False)
