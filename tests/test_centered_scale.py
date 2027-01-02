import unittest

import torch

from research.runtime.rtm_centered_scale import CenteredScale, center, moments


class TestScale(unittest.TestCase):
    def test_preserve(self):
        x = torch.arange(12, dtype=torch.float64).reshape(3, 4) / 16
        y = x.flip(0)
        d = center(x, y)
        self.assertTrue(torch.equal(center(x.roll(1, 0), y.roll(1, 0)), d.roll(1, 0)))
        torch.testing.assert_close(d.mean(0), torch.zeros_like(d[0]))
        torch.testing.assert_close(center(x, x + 0.1), torch.zeros_like(d))
        k = torch.arange(4)
        zero = CenteredScale(torch.zeros(2, 12, dtype=x.dtype))
        self.assertTrue(torch.equal(zero(k, x, d), x))
        self.assertTrue(torch.equal(zero(k, x, center(x, x)), x))

    def test_learn(self):
        k = torch.arange(12)
        p = torch.full((3, 12), 0.5, dtype=torch.float64)
        y = torch.full((12,), 0.75, dtype=torch.float64)
        d = torch.full_like(p, 0.125)
        w = torch.ones_like(p)
        layer = CenteredScale(moments(k, p, d, y, w))
        torch.testing.assert_close(layer.rates, torch.full_like(y, 2))
        torch.testing.assert_close(layer(k, p, d), y.expand_as(p))
        high = CenteredScale(moments(k, p, d / 4, y, w))
        self.assertEqual(float(high.rates.max()), 4)
        with self.assertRaises(ValueError):
            moments(k, p, d, y, -w)
