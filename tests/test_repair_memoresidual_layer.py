import unittest

import rtm_repair_memoresidual_layer as p
import torch


class TestPath(unittest.TestCase):
    def test_center(self):
        torch.manual_seed(7)
        model = p.base.Joint(4, 7, (2, 4))
        h, x, y = torch.rand(8, 4), torch.rand(8, 2, 7), torch.tensor([-1.0, 1.0] * 4)
        test = p.Residual(model, torch.zeros(4), torch.eye(4, 3))
        a, b, e = model(h, x, y)
        for u, v in zip((a, b, e), test(h, x, y, torch.ones(8, 3)), strict=True):
            torch.testing.assert_close(u, v)
        c, d, f = test(h, x, y)
        torch.testing.assert_close(a, c)
        torch.testing.assert_close(e[..., :3], f[..., :3])
        self.assertFalse(torch.equal(e, f))
        torch.testing.assert_close(f[..., 3:], e[..., 3:] * test.gain(h)[:, None])
        torch.testing.assert_close(test.gain(h), test.gain(h * 12))
        self.assertTrue((test.gain(h) <= 1.5).all())
        self.assertTrue((test.gain(h) >= 0.5).all())
        torch.testing.assert_close(test(h, x, -y)[1][:, 1], -d[:, 1])

    def test_shifts(self):
        x = torch.arange(3072.0).reshape(1024, 3)
        ones, cross, within = p.sources(x)
        torch.testing.assert_close(cross[0], x[512])
        torch.testing.assert_close(within[0], x[448])
        torch.testing.assert_close(within[512], x[960])
        torch.testing.assert_close(ones, torch.ones_like(x))
        self.assertEqual(p.differences(x, (ones, cross, within)).shape, (3, 1024, 2))
        with self.assertRaises(ValueError):
            p.sources(x[:512])
