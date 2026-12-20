import unittest

import rtm_carry_online_budget_confirmation_order_recovery as s
import torch


class Recovery(unittest.TestCase):
    def test_restore_and_change(self):
        x = torch.arange(107, dtype=torch.float64)
        y = s.reverse(x)
        self.assertTrue(torch.equal(s.reverse(y), x))
        for i in (6, 59):
            self.assertTrue(torch.equal(y[i : i + 16], x[i + 16 : i + 32]))
            self.assertTrue(torch.equal(y[i + 32 : i + 48], -x[i + 32 : i + 48]))
        self.assertTrue(torch.equal(y[54:59], x[54:59]))
        with self.assertRaises(ValueError):
            s.reverse(y[1:])

    def test_match_uses_only_pair(self):
        x = torch.zeros(3, 11, 107, dtype=torch.float64)
        x[..., 26:29] = 0.2
        x[..., 75] = 0.55
        views = [x] * 4
        coeff = [torch.ones(n, dtype=x.dtype) for n in s.selector.WIDTHS]
        a = s.pairing(views, coeff)
        b = s.pairing([s.reverse(v) for v in views], coeff)
        self.assertTrue((a[0] == 1).all())
        self.assertTrue((a[-1] == 0.5).all())
        self.assertTrue(torch.equal(a + b, torch.ones_like(a)))
        for lo, hi in ((0, 6), (38, 59), (91, 107)):
            x[..., lo:hi] = 0.99
        self.assertTrue(torch.equal(a, s.pairing(views, coeff)))

    def test_matching_forecasts(self):
        p = torch.arange(7, dtype=torch.float64)[:, None] / 7
        x = torch.arange(5, dtype=torch.float64)[:, None] / 5
        y = 1 - x
        forward = s.mix(p, x, y)
        self.assertTrue(torch.allclose(forward, s.mix(1 - p, y, x)))
        self.assertTrue(torch.equal(forward[6], p[6] * x[0] + (1 - p[6]) * y[0]))
        torch.testing.assert_close(forward[-1], p[5] * x[4] + (1 - p[5]) * y[4])
        self.assertTrue(torch.equal(s.mix(p * 0 + 1, x, y)[:7], x[0].expand(7, 1)))
