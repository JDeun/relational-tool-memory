"""Synthetic endpoint checks for normal and doubled interventions."""

import unittest

import numpy as np
from rtm_repair_memodayselectgain_audit import check
from test_repair_memodayboost_audit import example as dense


def example():
    raw, training, heads = dense()
    raw["pred"] = raw["pred"][:, ::4].copy()
    raw["moved"] = raw["moved"][:, ::4].copy()
    raw["change"] = raw["change"][::4].copy()
    for key, grid in (("pred", "moved"), ("boost", "high")):
        raw[grid][:, 1] = raw["z"].mean(0)
        raw[key][:2, 1] = raw[key][2, 1]
    return raw, training, heads


class SelectGainAudit(unittest.TestCase):
    def test_projection_without_uncertainty(self):
        raw, training, heads = example()
        training.pop("U")
        errors = check(raw, training, heads)
        self.assertEqual(errors.shape, (2, 8))
        self.assertLess(errors.max(), 1e-5)

    def test_midpoint_is_exact(self):
        for key in ("moved", "high", "change", "delta"):
            with self.subTest(key=key):
                raw, training, heads = example()
                mid = raw[key][0, 1] if raw[key].ndim == 5 else raw[key][1]
                mid[1, 0, 0] += 1e-6
                with self.assertRaises(AssertionError):
                    check(raw, training, heads)

    def test_endpoint_change_and_score(self):
        for key in ("change", "delta", "pred", "boost"):
            with self.subTest(key=key):
                raw, training, heads = example()
                raw[key][0, 0, 1, 0] += 0.01
                with self.assertRaises(AssertionError):
                    check(raw, training, heads)

    def test_sign_within_tolerance(self):
        raw, training, heads = example()
        for key in ("avgX_w", "avgX_bias"):
            heads[key] *= 1e-6
        for key in ("pred", "boost"):
            raw[key][[3, 5]] *= 1e-6
        check(raw, training, heads)
        for key in ("pred", "boost"):
            with self.subTest(key=key):
                self.assertLess(abs(raw[key][3, 2, 4, 1]), 5e-5)
                raw[key][3, 2, 4, 1] *= -1
                with self.assertRaises(AssertionError):
                    check(raw, training, heads)
                raw[key][3, 2, 4, 1] *= -1

    def test_nonfinite_input(self):
        raw, training, heads = example()
        training["A"][0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            check(raw, training, heads)
