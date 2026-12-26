import unittest

import torch

from research.runtime.rtm_two_gain import TwoGain, minimize, moments


class TestGain(unittest.TestCase):
    def test_optimal_box(self):
        rng = torch.Generator().manual_seed(301)
        k = torch.arange(288).repeat(3)
        p, d, w = [
            torch.rand((3, len(k)), generator=rng, dtype=torch.float64)
            for _ in range(3)
        ]
        fixed = p[0].clone()
        d = (d - 0.5) * 0.05
        stats = moments(k, p, fixed, d, p[1], w)
        (x, y), common = minimize(stats)
        a, b, c, g, h = stats
        a, c = a + a.mean(), c + c.mean()
        for v, grad, upper in ((x, a * x + b * y - g, 1), (y, b * x + c * y - h, 4)):
            self.assertTrue(((v >= 0) & (v <= upper)).all())
            torch.testing.assert_close(
                v, (v - grad).clamp(0, upper), atol=1e-11, rtol=0
            )
        torch.testing.assert_close(common, (g / a).clamp(0, 1))
        layer = TwoGain(stats)
        torch.testing.assert_close(
            layer(k, p, fixed, d, True), p + common[k] * (fixed - p)
        )
        torch.testing.assert_close(layer(k, p, fixed, 0 * d), p + x[k] * (fixed - p))

    def test_inactive_axes(self):
        s = torch.zeros(5, 288, dtype=torch.float64)
        self.assertTrue((minimize(s)[0] == 0).all())
        s[2] = 1
        s[4] = 20
        x, y = minimize(s)[0]
        self.assertTrue((x == 0).all() and (y == 4).all())
        s[1] = 1
        with self.assertRaises(ValueError):
            minimize(s)
