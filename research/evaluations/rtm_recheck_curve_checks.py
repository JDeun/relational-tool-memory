"""R1062–64. Prefix sufficiency and odds controls."""

import unittest

import numpy as np
import rtm_recheck_curve_direct as direct
import torch


class CurveTests(unittest.TestCase):
    def test_prefix_only(self):
        steps = np.arange(8) * 8 + 2
        mask = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(float)
        arrived = np.arange(64)[None, :] >= steps[:, None]
        p = 0.1 + 0.1 * (mask @ arrived)
        y = direct.curve.curve(p, steps)
        expected = 0.1 + 0.1 * arrived.sum(0)[:, None] * np.arange(0, 9, 2) / 8
        np.testing.assert_allclose(y, expected, atol=1e-12, rtol=0)
        encoded = direct.curve.encode(y[None])
        np.testing.assert_allclose(
            direct.straight(encoded), encoded, atol=1e-12, rtol=0
        )
        _, d, z = direct.fit.inputs(encoded, "cpu")
        assert not d[:2].any()
        np.testing.assert_allclose(z[:, 3].numpy(), p[-1], atol=1e-7, rtol=0)
        p[255, 1] += 0.01
        with self.assertRaises(AssertionError):
            direct.curve.curve(p, steps)

    def test_nonlinear_and_unchanged(self):
        y = np.tile([0.1, 0.9, 0.1, 0.8, 0.6], (1, 64, 1))
        y[:, 0] = 0.3
        x = direct.curve.encode(y)
        line = np.asarray(direct.straight(x))
        self.assertGreater(float(abs(x - line).max()), 0.01)
        for rows in (line, x):
            _, d, z = direct.fit.inputs(rows, "cpu")
            self.assertFalse(d[0].any())
            self.assertTrue(d[1].any())
            a = direct.fit.combine(z, torch.zeros(len(z)))
            torch.testing.assert_close(a, z[:, 3])

    def test_complement_and_nonlinear_prefix(self):
        rng = np.random.default_rng(106201)
        steps = np.arange(8) * 8 + 4
        mask = np.arange(256)[:, None]
        arrived = (np.arange(64)[None, :] >= steps[:, None]).sum(0)
        table = rng.uniform(size=(256, 64))
        p = table[mask & ((1 << arrived) - 1), np.arange(64)]
        first = direct.curve.curve(p, steps)
        second = direct.curve.curve(1 - p, steps)
        np.testing.assert_allclose(first + second, 1.0, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(p[0], first[:, 0])
        np.testing.assert_array_equal(p[-1], first[:, 4])
        code = direct.curve.encode(first[None])
        np.testing.assert_array_equal(code[0, :4, :8], code[0, :4, 8:])
        np.testing.assert_array_equal(code[0, :, 2:8], code[0, :, 8:14])
