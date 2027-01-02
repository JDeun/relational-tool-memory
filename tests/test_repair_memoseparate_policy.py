"""Synthetic before/after comparisons of frozen predictions and ablations."""

import unittest

import numpy as np
import rtm_repair_memoseparate_policy as p
from test_repair_memoparallel_policy import _data, _trace


def _new(width):
    r = _trace()
    budget = 12 * (57 + 2 * width)
    r["params"] = np.array(
        [budget] * 5 + [budget // 172 * 172, budget // (172 + width) * (172 + width)]
    )
    del r["gate"]
    r["channelNorm"] = np.full((3, 1024, 3), 1.3)
    r["dropLogits"] = np.zeros((3, 64, 2, 2, 2, 2, 3, 2))
    r["dropLogits"][..., 0] = np.array([1, -1])[None, :, None] * np.array(
        [1.0, -2.0, 0.0]
    )
    r["logits"][..., 4, 0] = np.arange(3)[:, None, None, None, None, None] * [1, -1]
    return r


def _inputs():
    d = _data()
    prior = p.base.policy(d, [_trace(), _trace()])
    for j, k in enumerate(p.PRIOR):
        prior["margins"][..., k] = j - 1.0
    prior["vote"] = p.sign(prior["margins"])
    return d, [_new(1024), _new(1536)], prior


class Freeze(unittest.TestCase):
    def test_columns(self):
        d, raw, prior = _inputs()
        z = p.policy(d, raw, prior)
        self.assertEqual(z["vote"].shape, (2, 3, 64, 2, 2, 2, 17))
        self.assertEqual(z["margins"].shape, z["vote"].shape)
        self.assertEqual(len(set(p.METHODS)), 17)
        np.testing.assert_array_equal(z["vote"][0, :, 0, 0, 0, 0, 0], [1, 0, -1])
        np.testing.assert_array_equal(z["vote"][0, :, 0, 0, 0, 0, 4], [0, 1, 1])
        np.testing.assert_array_equal(z["vote"][..., 9], 0)
        np.testing.assert_array_equal(
            z["margins"][..., 10:14], prior["margins"][..., p.PRIOR]
        )
        np.testing.assert_array_equal(z["vote"][..., 7:9], prior["vote"][..., 7:9])
        np.testing.assert_array_equal(z["coef"], prior["coef"])
        np.testing.assert_array_equal(z["vote"][0, 0, 0, 0, 0, 0, 14:], [1, -1, 0])

    def test_disabled_and_collision(self):
        d, raw, prior = _inputs()
        raw[1]["logits"][..., 7, 0] = [1, -1]
        with self.assertRaisesRegex(AssertionError, "disabled or ridge"):
            p.policy(d, raw, prior)
        raw[1]["logits"][..., 7, 0] = 0
        raw[0]["dropLogits"][0, 0, 0, 1, :, 0, 2, 1] = 1
        with self.assertRaises(AssertionError):
            p.policy(d, raw, prior)
        d["runs"][0, 0, 2] = 1
        p.policy(d, raw, prior)

    def test_discrepancies(self):
        for name in ("live", "restored", "restoredCheck"):
            r = _new(32)
            r[name][1].flat[0] = 0.001
            with self.subTest(name=name), self.assertRaises(AssertionError):
                p.validate(r)
        for name, value in (
            ("channelNorm", -0.1),
            ("dropLogits", np.nan),
            ("relative", 0.026),
            ("liveError", 0.004),
        ):
            r = _new(32)
            r[name].flat[0] = value
            with self.subTest(name=name), self.assertRaises(ValueError):
                p.validate(r)

    def test_counts(self):
        for i in range(7):
            r = _new(32)
            r["params"][i] += 1
            with self.subTest(i=i), self.assertRaises(AssertionError):
                p.validate(r)
        r = _new(32)
        r["logits"][2, 0, 0, 0, 0, 0, 7, 0] = 0.01
        with self.assertRaises(AssertionError):
            p.validate(r)
