"""Independently enumerate the registered two-signal grid on synthetic scores."""

import math
import unittest

import numpy as np
import rtm_direction_mix as m
import rtm_prefix_blend as blend

BETAS = (0, 0.25, -0.25, 0.5, -0.5, 1, -1, 2, -2)
SCALES = (0, 0.25, 0.5, 1, 2, 4, 8)


class DirectionMix(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(136)
        self.y = np.tile([1, 1, 0, 0], 28)
        signal = 2 * self.y - 1
        self.base = 3 * (rng.normal(size=112) + 0.55 * signal)
        self.tanh = np.tanh(rng.normal(size=112) - 0.8 * signal)
        self.cosine = np.tanh(rng.normal(size=112) + 0.6 * signal) / 10

    def test_full_grid_matches_independent_brier_calculation(self):
        inputs = (self.base, self.tanh, self.cosine)
        result = m.fit(*inputs)
        rms = np.array([math.sqrt(math.fsum(x[:64] ** 2) / 64) for x in inputs])
        ratio = rms[0] / rms[1:]
        loss = np.empty((9, 9, 7))
        for i, j in np.ndindex(9, 9):
            combined = (
                self.base
                + BETAS[i] * self.tanh * ratio[0]
                + BETAS[j] * self.cosine * ratio[1]
            )
            for k, scale in enumerate(SCALES):
                predicted = 0.5 + 0.5 * np.tanh(scale * combined[:64] / 2)
                loss[i, j, k] = math.fsum((predicted - self.y[:64]) ** 2) / 64
        i, j, k = min(np.ndindex(loss.shape), key=lambda key: loss[key])
        self.assertNotEqual(BETAS[i] * BETAS[j], 0)
        score = (
            self.base
            + BETAS[i] * self.tanh * ratio[0]
            + BETAS[j] * self.cosine * ratio[1]
        )
        p = 0.5 + 0.5 * np.tanh(SCALES[k] * score[64:] / 2)
        self.assertEqual(result["scale"], SCALES[k])
        np.testing.assert_array_equal(result["beta"], [BETAS[i], BETAS[j]])
        for field, expected in (
            ("score", score),
            ("loss", loss),
            ("rms", rms),
            ("ratio", ratio),
            ("prob", np.stack((p, 1 - p))),
        ):
            np.testing.assert_allclose(result[field], expected, rtol=0, atol=1e-12)

    def test_transfer_rows_do_not_affect_calibration_or_feature_scales(self):
        inputs = (self.base, self.tanh, self.cosine)
        original = m.fit(*inputs)
        changed = np.stack(inputs)
        changed[:, 64:] *= np.array([300, -0.25, -4])[:, None]
        altered = m.fit(*changed)
        for k in ("rms", "ratio", "beta", "loss", "scale"):
            np.testing.assert_array_equal(original[k], altered[k])
        np.testing.assert_array_equal(original["score"][:64], altered["score"][:64])
        self.assertGreater(np.max(abs(original["prob"] - altered["prob"])), 0.1)
        changed[:, 64:] = -np.stack(inputs)[:, 64:]
        np.testing.assert_allclose(
            m.fit(*changed)["prob"], original["prob"][::-1], rtol=0, atol=1e-14
        )

    def test_zero_development_signal_and_tie_order(self):
        zero = np.zeros(112)
        zero[64:] = 0.9
        for inactive in (0, 1):
            signals = [self.tanh, self.cosine]
            signals[inactive] = zero
            actual = m.fit(self.base, *signals)
            single = blend.fit(self.base, signals[1 - inactive])
            self.assertEqual(actual["ratio"][inactive], 0)
            self.assertEqual(actual["beta"][inactive], 0)
            self.assertEqual(actual["beta"][1 - inactive], single["beta"])
            for field in ("score", "scale", "prob"):
                np.testing.assert_array_equal(actual[field], single[field])
        result = m.fit(zero, self.tanh, self.cosine)
        np.testing.assert_array_equal(result["loss"], 0.25)
        np.testing.assert_array_equal(result["beta"], [0, 0])
        self.assertEqual(result["scale"], 0)
        np.testing.assert_array_equal(result["prob"], 0.5)

    def test_invalid_dimensions_and_values(self):
        for bad in (
            np.zeros(111),
            np.zeros((112, 1)),
            np.ones(112, complex),
            np.full(112, "0"),
        ):
            with self.assertRaises(ValueError):
                m.fit(self.base, self.tanh, bad)
        for i, value in enumerate((np.inf, -np.inf, np.nan)):
            x = np.stack((self.base, self.tanh, self.cosine))
            x[i, -1] = value
            with self.assertRaises(ValueError):
                m.fit(*x)
