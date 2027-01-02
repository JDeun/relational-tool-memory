import unittest

import numpy as np
from rtm_repair_memodaymixgain_certificate import apply
from rtm_repair_memodaymixgain_fit import features, train
from rtm_repair_memodaymixgain_policy import graded, infer, levels
from rtm_repair_memodaymixgain_score import accuracy


class Grading(unittest.TestCase):
    def test_fit(self):
        rng = np.random.default_rng(927)
        x = rng.normal(size=(2, 5, 64, 4, 5))
        y = x[0, ..., 0] > 0
        x[..., 4] = 0
        fit = train(x, y)
        self.assertLess(fit["gradient"].max(), 1e-8)
        np.testing.assert_allclose(infer(x[:, 0], fit), apply(x[:, 0], fit), atol=1e-12)
        self.assertGreater(fit["w"][0, 0, 0], 0)

    def test_order(self):
        rng = np.random.default_rng(319)
        x = rng.normal(size=(2, 64, 4, 5))
        reader = {
            "avgX_sd": np.ones((2, 5)),
            "avgX_loc": np.zeros((2, 5)),
            "avgX_w": rng.normal(size=(2, 5)),
            "avgX_bias": np.ones(2),
        }
        m = rng.normal(size=(16, 16))
        np.testing.assert_array_equal(
            features(x, reader, m, m), features(x[::-1], reader, m, m)
        )

    def test_boundaries(self):
        p = np.resize([0.0, 1 / 3, 0.5, 2 / 3, 1.0], (2, 16, 16))
        level = levels(p)
        np.testing.assert_array_equal(level[0, 0, :5], [0, 1, 1, 2, 2])
        grid = np.broadcast_to(np.arange(3)[:, None, None], (8, 3, 16, 16))
        old = np.zeros((26, 3, 16, 16))
        out = graded(old, grid, grid + 3, level[0], p[0])
        np.testing.assert_array_equal(out[0, 0, 0, :5], [1, 0, 0, 3, 3])
        np.testing.assert_array_equal(out[24, 0, 0, :5], [1, 1, 3, 3, 3])
        self.assertFalse(old.any())
        labels = np.zeros((16, 16, 2), bool)
        labels[np.arange(16) % 8 >= 4, :, 1] = True
        np.testing.assert_array_equal(
            accuracy(np.zeros_like(p), labels), [[0.5, 1, 0]] * 2
        )
        p[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            levels(p)
