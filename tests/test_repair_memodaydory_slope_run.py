"""Blind training harness checks on generated arrays, without a model checkpoint."""

import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_slope_run as run
    import rtm_repair_memodaydory_slope_train as train


@unittest.skipIf(torch is None, "requires torch")
class SlopeHarness(unittest.TestCase):
    def test_parity_and_sign(self):
        h = np.ones((8, 4), np.float32)
        m = np.full(8, 1e-6, np.float32)
        self.assertTrue(run.assess(h, m, m, h)["valid"])
        self.assertFalse(run.assess(h, m, -m, h)["valid"])
        self.assertFalse(run.assess(h, m, m + 1, h)["valid"])
        self.assertFalse(run.assess(h, m, m, h * 0)["valid"])

    def test_all_confident_independent_of_endpoint_cut(self):
        h = np.ones((2, 8, 4), np.float32)
        w = np.zeros(10, np.float32)
        theta = np.zeros(5, np.float32)
        theta[-1] = 0.9
        w[-1] = -0.8
        a, g = train.amplitude(h, w, theta)
        np.testing.assert_allclose(a, 0.08)
        np.testing.assert_allclose(g, -0.8)
        w[-1] = 0.8
        np.testing.assert_array_equal(train.amplitude(h, w, theta)[0], 0)
        w[-1] = -0.249
        np.testing.assert_array_equal(train.amplitude(h, w, theta)[0], 0)

    def test_individual_error_limits(self):
        original = np.array([0, 0.01, 2], np.float32)
        self.assertTrue(train.separate_bounds(original, original)["independentBounds"])
        for i, offset in enumerate((1e-7, 1e-4, 3e-4)):
            changed = original.copy()
            changed[i] += offset
            self.assertLess(
                abs(float(changed[i] - original[i])),
                run.TOL * (1 + abs(float(original[i]))),
            )
            self.assertFalse(
                train.separate_bounds(original, changed)["independentBounds"]
            )

    def test_missing_measurements(self):
        m = np.ones(8, np.float32)
        h = np.ones((8, 4), np.float32)
        n = np.ones(8, np.int64)
        data = {
            "h42": h,
            "gradient": h,
            "original": m,
            "replay": m,
            "lengths": n,
            "briefLengths": n,
            "baseline": np.array(1),
            "peak": np.array(2),
            "ns": np.array(20),
        }
        meta = {
            "lengths": np.ones((2, 8, 8), np.int64),
            "briefLengths": np.ones((8, 8), np.int64),
        }
        run.validate(data, meta, 0, width=4)
        data["briefLengths"] = n + 1
        with self.assertRaises(ValueError):
            run.validate(data, meta, 0, width=4)
