"""Synthetic tests for the matched final and early readers."""

import unittest

import numpy as np
from rtm_repair_memodaytailpair_fit import train
from rtm_repair_memodaytailpair_policy import decode

eq = np.testing.assert_array_equal


class TailPairPolicy(unittest.TestCase):
    def setUp(self):
        self.raw = {
            "unchanged": np.asarray(0),
            "neutral": np.asarray(0),
            "shifted": np.zeros((2, 9, 64, 4, 1), np.float32),
        }
        self.params = {}
        for i, (key, name) in enumerate((("h", "tail"), ("x", "avgX"), ("z", "avgZ"))):
            x = np.zeros((2, 64, 4, 1), np.float32)
            x[0] = 3 + i
            x[1] = -1 - i
            self.raw[key] = x
            self.params.update(
                {
                    name + "_loc": np.array([[1.0], [0.0]]),
                    name + "_sd": np.array([[2.0], [1.0]]),
                    name + "_w": np.array([[2.0], [-1.0]]) * (i + 1),
                    name + "_bias": np.array([0.0, 2.0]),
                }
            )
        d = np.arange(9)[:, None, None, None] - 4
        self.raw["shifted"][0] = 1 + 2 * d
        self.raw["shifted"][1] = 1 - d

    def test_one_final_reader_across_routes_and_languages(self):
        s = decode(self.raw, self.params)
        self.assertEqual(s.dtype, np.float64)
        self.assertEqual(s.shape, (10, 9, 16, 16))
        eq(s[0, :, 0, 0], 2 * (np.arange(9) - 4))
        eq(s[1, :, 0, 4], 1 + np.arange(9) - 4)
        eq(s[2, :, 0, :8], np.tile([0] * 4 + [1] * 4, (9, 1)))
        eq(s[3, :, 0, 0], np.linspace(-2, 2, 9))
        np.testing.assert_allclose(s[4, :, 0, 0], np.linspace(-1, 1, 9) * np.tanh(1))
        eq(s[5, :, 0, 4], [3] * 4 + [1] + [-1] * 4)
        eq(s[6, :, 0, 0], np.linspace(-6, 6, 9))
        eq(s[7, :, 0, 0], np.linspace(-12, 12, 9))
        eq(s[8], s[0, ::-1])
        eq(s[9], s[0])

    def test_side_exchange_reverses_the_trust_axis(self):
        other = self.raw.copy()
        for key in ("h", "x", "z"):
            other[key] = self.raw[key][::-1]
        other["shifted"] = self.raw["shifted"][:, ::-1]
        eq(decode(self.raw, self.params), decode(other, self.params)[:, ::-1])

    def test_fractional_training_matches_one_feature_ridge(self):
        t = np.linspace(-1, 1, 9)
        target = np.tile(t[:, None, None], (1, 64, 4))
        target[:, 1::2] *= -1
        params = train(self.raw, target)
        for i, name in enumerate(("tail", "avgX", "avgZ")):
            np.testing.assert_allclose(params[name + "_loc"], 1)
            np.testing.assert_allclose(params[name + "_sd"], (2 + i) * t.std())
            slope = t.std() / (1 + 0.1 / 128)
            np.testing.assert_allclose(params[name + "_w"][:, 0], [slope, -slope])
            np.testing.assert_allclose(params[name + "_bias"], 0)

    def test_capture_drift_and_invalid_training_pairs(self):
        for key in ("unchanged", "neutral"):
            with self.assertRaises(ValueError):
                decode(self.raw | {key: np.asarray(0.1)}, self.params)
        with self.assertRaises(ValueError):
            train(self.raw | {"x": self.raw["x"][0]}, np.zeros((9, 64, 4)))
