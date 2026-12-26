import unittest

import rtm_repair_memobranch_layer as m
import torch
from test_repair_memobind_run import FakeTail


class DirectionsTest(unittest.TestCase):
    def test_independent(self):
        net = m.Write(5, 8, 4)
        with torch.no_grad():
            net.direction.copy_(torch.eye(4, 5))
        h = torch.ones(4, 5)
        d = torch.zeros(4, 2, 8)
        for k in range(4):
            d[k, k % 2, k // 2 * 4] = 0.125
        x, z = net(h, d)
        torch.testing.assert_close(z, 0.125 * torch.eye(4))
        self.assertEqual(torch.linalg.matrix_rank(x).item(), 4)
        x, u = net(h, d, True)
        torch.testing.assert_close(
            u[:, 0], torch.tensor([0.25, 0.75, 0.25, 0.75]) * 0.125
        )
        self.assertEqual(torch.linalg.matrix_rank(x).item(), 1)

    def test_null(self):
        h = torch.randn(3, 5)
        a, b, v = torch.randn(3, 3, 8)
        rec = {"h": h, "skip": h, "aux": h, "replayed": 2 * h}
        dist = m.measure(a, b, torch.stack([v, v], 1))
        n = m.Write(5, 8, 4)
        for mode in m.MODES:
            y, z = m.response(FakeTail(), rec, n, dist, mode)
            self.assertTrue((z == 0).all())
            if mode == "direct":
                self.assertTrue((y == 0).all())
            else:
                torch.testing.assert_close(y, 2 * h[:, :2])

    def test_swap(self):
        torch.set_num_threads(1)
        h = torch.randn(3, 5)
        a, b, v, w = torch.randn(4, 3, 8)
        net = m.Write(5, 8, 4)
        q = torch.stack([v, w], 1)
        x, z = net(h, m.measure(a, b, q))
        y, s = net(h, m.measure(a, b, q.flip(1)))
        torch.testing.assert_close(z, -s)
        torch.testing.assert_close(x, -y)
        with self.assertRaises(ValueError):
            net(h, z)
