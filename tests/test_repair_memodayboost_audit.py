"""Synthetic counterexamples for the doubled writer audit."""

import unittest

import numpy as np
from rtm_repair_memodayboost_audit import check
from test_repair_memodaywriter_audit import example as ordinary


def example():
    raw, training, heads = ordinary()
    raw["delta"] = raw["change"][[0, 4, 8]] * 2
    high = raw["moved"][:, [0, 4, 8]].copy()
    high[:, [0, 2]] *= 1.5
    raw["high"] = high
    # Direct s=+/-1 has zero U and can be extrapolated from the ordinary scores.
    scores = raw["pred"]
    double = 2 * scores[:, [0, 4, 8]] - scores[:, 4:5]
    lang = np.arange(64) % 2
    loc, sd, w, bias = [
        heads["avgZ_" + k][lang, None] for k in ("loc", "sd", "w", "bias")
    ]
    direct = (((high - loc) / sd) * w).sum(-1) + bias
    double[:2] = direct.reshape(2, 3, 16, 16)
    raw["boost"] = double
    return raw, training, heads


class DoubleAudit(unittest.TestCase):
    def test_replay(self):
        raw, training, heads = example()
        error = check(raw, training, heads)
        self.assertEqual(error.shape, (2, 8))
        self.assertLess(error.max(), 1e-5)
        # Alter a midpoint confidence term in the original capture only.
        raw["change"][1, 0, 0, 0] += 0.01
        with self.assertRaises(AssertionError):
            check(raw, training, heads)

    def test_double_shift(self):
        raw, training, heads = example()
        raw["delta"][2, 1, 0, 1] *= -1
        with self.assertRaises(AssertionError):
            check(raw, training, heads)

    def test_neutral_and_nonfinite(self):
        for route in (0, 1):
            raw, training, heads = example()
            raw["high"][route, 1, 2, 3, 0] += 0.01
            with self.assertRaises(AssertionError):
                check(raw, training, heads)
        raw, training, heads = example()
        raw["delta"][0, 3, 3, 0] = np.nan
        with self.assertRaises(ValueError):
            check(raw, training, heads)

    def test_sign_flip_smaller_than_tolerance(self):
        raw, training, heads = example()
        for k in ("avgX_w", "avgX_bias"):
            heads[k] *= 1e-6
        for k in ("pred", "boost"):
            raw[k][[3, 5]] *= 1e-6
        check(raw, training, heads)
        self.assertLess(abs(raw["boost"][3, 0, 4, 1]), 5e-5)
        raw["boost"][3, 0, 4, 1] *= -1
        with self.assertRaises(AssertionError):
            check(raw, training, heads)
