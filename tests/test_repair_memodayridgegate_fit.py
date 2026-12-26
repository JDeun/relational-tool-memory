import unittest

import numpy as np
from rtm_repair_memodayridgegate_fit import fit_reader, group, reliability
from rtm_repair_memodayridgegate_policy import predict


class Transfer(unittest.TestCase):
    def test_checked_supersedes_flags(self):
        h = np.tile([3, 6, 3], (5, 2, 1))
        h[2, 1, 2] = 6
        g = group(
            {
                "histories": h,
                "calls": np.array([1, 0, 0, 0, 1]),
                "changed": np.array([1, 1, 0, 0, 0]),
            }
        )
        np.testing.assert_array_equal(g, [0, 1, 1, 2, 0])
        out = reliability(g, np.array([1, 0, 0, 1, 0], bool))
        np.testing.assert_allclose(out["weight"], [0.5, 0.25, 2 / 3])
        blank = reliability(np.zeros(2, int), np.ones(2, bool))
        np.testing.assert_allclose(blank["weight"], [0.75, 0.5, 0.5])

    def test_opposite_read_and_condition_source_coupling(self):
        q = np.tile([[0, 0], [0, 1], [1, 0], [1, 1]], (64, 1, 1))
        d = np.zeros((64, 2, 4, 2, 2))
        d[:, :, :, 0, 0] = 2 * q.transpose(0, 2, 1) - 1
        d[1::2] *= -1
        x = np.zeros((64, 7, 4, 2, 2))
        x[:, 1:3] = d
        x[:, 3:5] = d * 4
        raw = {"directScores": d, "scores": x}
        fit = fit_reader(raw, q)
        bit = (np.arange(64) // 2) % 2
        w = np.linspace(0, 1, 64)
        z = predict(raw, bit, w, fit)
        expected = (2 * q[np.arange(64), :, bit] - 1) / 1.1
        np.testing.assert_allclose(z[:, 0, 0], expected)
        np.testing.assert_allclose(z[:, 1, 0], expected)
        np.testing.assert_allclose(
            z[:, 2, 0],
            expected * w[:, None] + expected[:, [0, 2, 1, 3]] * (1 - w[:, None]),
        )
        np.testing.assert_array_equal(z[:, :, 1], 0)
        for j in (2, 3):
            np.testing.assert_allclose(z[:, :, j], z[:, :, 0])
        np.testing.assert_allclose(
            z[:, 3, 0], np.tile([-1 / 1.1, 0, 0, 1 / 1.1], (64, 1)), atol=1e-14
        )
        raw["scores"][1, 0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            fit_reader(raw, q)
