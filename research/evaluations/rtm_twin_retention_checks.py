"""R947–948. Verify symmetric effects and time-aligned original/alternate comparisons."""

import unittest

import numpy as np
import rtm_twin_effect as effect
import rtm_twin_retention as retention


class RetentionTests(unittest.TestCase):
    def test_relabel_both_sides(self):
        rng = np.random.default_rng(94802)
        p = rng.random((4, 2, 16, 64))
        y = rng.integers(2, size=p.shape)
        a = effect.decompose(p, y)
        c = effect.decompose(p[:, ::-1], y[:, ::-1])
        for left, right in zip(a, c, strict=True):
            np.testing.assert_array_equal(left, right)
        np.testing.assert_allclose(a[0] + a[1], ((p - y) ** 2).mean(1))

    def test_directed_contrast_and_recovery(self):
        phase = np.zeros((4, 8, 2, 64), int)
        phase[:, :, 0, 9:23] = 1
        phase[:, :, 1, 9:23] = 2
        phase[:, :, 0, 23:] = 3
        phase[:, :, 1, 23:] = 4
        phase[:, 1::2] = phase[:, 1::2, ::-1].copy()
        d = np.array([0.125, -0.5, 0.25, 0.125, 0.0625])[phase]
        ix = (
            np.arange(4)[None, :, None],
            np.random.default_rng(94803).integers(8, size=(128, 4, 8)),
        )
        data = retention.contrasts(d, phase, ix)
        self.assertEqual(data["difference"]["bounds"], [0.75, 0.75])
        self.assertEqual(data["rule"]["gain"], -0.5)
        self.assertEqual(data["before"]["gain"], 0.125)
        self.assertEqual(data["faultReturn"]["gain"], 0.0625)
        self.assertEqual(data["ruleFirst4"]["requests"], 128)
        self.assertEqual(
            data, retention.contrasts(d[:, :, ::-1], phase[:, :, ::-1], ix)
        )
