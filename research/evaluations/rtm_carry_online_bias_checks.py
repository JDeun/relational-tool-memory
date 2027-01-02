"""R2097. Ensure control scores are independent of history or use only one vector."""

import unittest

import rtm_carry_online_bias as bias
import torch


class BiasTests(unittest.TestCase):
    def test_mixture(self):
        s = torch.arange(8, dtype=torch.float64).expand(3, 9, 8).clone()
        s[:, 0] += 2
        s[:, 1:5] += 4
        avg, series = bias.means(s)
        torch.testing.assert_close(series, torch.arange(8, dtype=torch.float64) + 2)
        self.assertEqual(avg, 5.5)
        _, centered = bias.means(s - series)
        self.assertEqual(centered.abs().max(), 0.0)

    def test_controls(self):
        x = torch.zeros(2, 9, 8, 2, 8, dtype=torch.float64)
        t = torch.arange(8, dtype=x.dtype)
        x[0, 1, 2, 1, 7] = 2.0
        a = bias.read(x, "ordinal", t)
        b = bias.read(x, "constant", t[3:4])
        c = bias.read(x, "linear", torch.ones(16, dtype=x.dtype))
        self.assertEqual(a[1, 0, 6], 6.0)
        self.assertEqual(b.mean(), 3.0)
        self.assertEqual(c.count_nonzero(), 1)
        self.assertEqual(c[0, 1, 2], 2.0)
